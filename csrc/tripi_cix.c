#define _GNU_SOURCE
#include "tripi_cix.h"
#include "tripi_cpu_topo.h"
#include "tripi_paths.h"
#include "tripi_vk_common.h"

#include <arm_neon.h>
#include <limits.h>
#include <linux/futex.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

static void cix_vk_log(TriPiVkStatus st, VkResult vr, const char *op, int line) {
    fprintf(stderr, "[tripi_hetero] VK ERR %s (VkResult=%d) in %s at line %d\n",
            tripi_vk_status_str(st), (int)vr, op, line);
}
#define VK_CHECK_RET(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { cix_vk_log(TRIPI_VK_ERR_VK_CALL, _r, #x, __LINE__); return -1; } } while (0)

static inline double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline void line_clean(const volatile void *p) { __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory"); }
static inline void line_inval(const volatile void *p) { __asm__ volatile("dc civac, %0" :: "r"(p) : "memory"); }
static inline void dsb_sy(void) { __asm__ volatile("dsb sy" ::: "memory"); }

void tripi_inval(void *ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return;
    uintptr_t start = (uintptr_t)ptr;
    if (nbytes - 1u > UINTPTR_MAX - start) return;
    uintptr_t p = start & ~(uintptr_t)63u;
    uintptr_t end_line = (start + (nbytes - 1u)) & ~(uintptr_t)63u;
    for (;;) {
        line_inval((const void *)p);
        if (p == end_line) break;
        p += 64u;
    }
    dsb_sy();
}

void tripi_clean(void *ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return;
    uintptr_t start = (uintptr_t)ptr;
    if (nbytes - 1u > UINTPTR_MAX - start) return;
    uintptr_t p = start & ~(uintptr_t)63u;
    uintptr_t end_line = (start + (nbytes - 1u)) & ~(uintptr_t)63u;
    for (;;) {
        line_clean((const void *)p);
        if (p == end_line) break;
        p += 64u;
    }
    dsb_sy();
}

void tripi_stage_q8_rows(float * restrict dst_f32, const uint8_t * restrict src_q8_base,
                         const int32_t * restrict toks, int m, int K_full, int K_use, float scale) {
    const size_t row_bytes = (size_t)(K_full / 32) * 34;
    const int nb_use = K_use / 32;
    const float32x4_t vsc = vdupq_n_f32(scale);
    for (int r = 0; r < m; r++) {
        const uint8_t *sr = src_q8_base + (size_t)toks[r] * row_bytes;
        float *dr = dst_f32 + (size_t)r * (size_t)K_full;
        for (int b = 0; b < nb_use; b++) {
            const uint8_t *blk = sr + (size_t)b * 34;
            __fp16 dh;
            memcpy(&dh, blk, 2);
            const float32x4_t vd = vdupq_n_f32((float)dh);
            const int8x16_t q0 = vld1q_s8((const int8_t *)(blk + 2));
            const int8x16_t q1 = vld1q_s8((const int8_t *)(blk + 18));
            const int16x8_t q0l = vmovl_s8(vget_low_s8(q0));
            const int16x8_t q0h = vmovl_s8(vget_high_s8(q0));
            const int16x8_t q1l = vmovl_s8(vget_low_s8(q1));
            const int16x8_t q1h = vmovl_s8(vget_high_s8(q1));
            float *out = dr + (size_t)b * 32;
            vst1q_f32(out +  0, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0l))),  vd), vsc));
            vst1q_f32(out +  4, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0l))), vd), vsc));
            vst1q_f32(out +  8, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0h))),  vd), vsc));
            vst1q_f32(out + 12, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0h))), vd), vsc));
            vst1q_f32(out + 16, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1l))),  vd), vsc));
            vst1q_f32(out + 20, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1l))), vd), vsc));
            vst1q_f32(out + 24, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1h))),  vd), vsc));
            vst1q_f32(out + 28, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1h))), vd), vsc));
        }
    }
    dsb_sy();
}

void tripi_gather_aux_f32(float * restrict dst_f32, const uintptr_t * restrict buf_vas, int n_bufs,
                          int H, const int32_t * restrict rows, int n_rows) {
    const size_t row_bytes = (size_t)H * sizeof(float);
    for (int bi = 0; bi < n_bufs; bi++) {
        const uint8_t *base = (const uint8_t *)buf_vas[bi];
        for (int ri = 0; ri < n_rows; ri++) {
            const uint8_t *p = base + (size_t)rows[ri] * row_bytes;
            uintptr_t a = (uintptr_t)p & ~(uintptr_t)63;
            uintptr_t e = ((uintptr_t)p + row_bytes + 63) & ~(uintptr_t)63;
            for (; a < e; a += 64) line_inval((const void *)a);
        }
    }
    dsb_sy();
    const size_t dst_stride = (size_t)n_bufs * (size_t)H;
    for (int ri = 0; ri < n_rows; ri++) {
        const size_t sr_off = (size_t)rows[ri] * (size_t)H;
        float *dr = dst_f32 + (size_t)ri * dst_stride;
        for (int bi = 0; bi < n_bufs; bi++) {
            const float *sb = (const float *)buf_vas[bi] + sr_off;
            memcpy(dr + (size_t)bi * (size_t)H, sb, row_bytes);
        }
    }
}

static inline int kv_slot_index(int t, int ring, int sink) {
    if (!ring) return t;
    if (sink > 0) {
        if (t < sink) return t;
        int ring_rec = ring - sink;
        return sink + ((t - sink) % ring_rec);
    }
    return t % ring;
}

void tripi_kv_compact_f16_sinks(const uintptr_t *k_vas, const uintptr_t *v_vas,
                                const int32_t *row_bytes, const int32_t *rings,
                                const int32_t *sinks, int n_layers,
                                int pos, const int32_t *path, int path_len) {
    // Batched-barrier zero-copy FP16 KV compaction (~35 us vs 296 us):
    // Pass 1: issue all dc civac invalidates on source rows -> single dsb sy!
    for (int l = 0; l < n_layers; l++) {
        uint8_t *kc = (uint8_t *)k_vas[l], *vc = (uint8_t *)v_vas[l];
        size_t rb = (size_t)row_bytes[l];
        int ring = rings[l];
        int sink = sinks ? sinks[l] : 0;
        for (int s = 1; s < path_len; s++) {
            int src_off = path[s];
            if (src_off == s) continue;
            int sr = kv_slot_index(pos + src_off, ring, sink);
            uint8_t *ks = kc + (size_t)sr * rb;
            for (size_t off = 0; off < rb; off += 64) line_inval(ks + off);
            if (vc && vc != kc) {
                uint8_t *vs = vc + (size_t)sr * rb;
                for (size_t off = 0; off < rb; off += 64) line_inval(vs + off);
            }
        }
    }
    dsb_sy();
    // Pass 2: memcpy ascending (path[s] > s ALWAYS) + issue all dc cvac cleans -> single dsb sy!
    for (int l = 0; l < n_layers; l++) {
        uint8_t *kc = (uint8_t *)k_vas[l], *vc = (uint8_t *)v_vas[l];
        size_t rb = (size_t)row_bytes[l];
        int ring = rings[l];
        int sink = sinks ? sinks[l] : 0;
        for (int s = 1; s < path_len; s++) {
            int src_off = path[s];
            if (src_off == s) continue;
            int sr = kv_slot_index(pos + src_off, ring, sink);
            int dr = kv_slot_index(pos + s,       ring, sink);
            uint8_t *ks = kc + (size_t)sr * rb, *kd = kc + (size_t)dr * rb;
            memcpy(kd, ks, rb);
            for (size_t off = 0; off < rb; off += 64) line_clean(kd + off);
            if (vc && vc != kc) {
                uint8_t *vs = vc + (size_t)sr * rb, *vd = vc + (size_t)dr * rb;
                memcpy(vd, vs, rb);
                for (size_t off = 0; off < rb; off += 64) line_clean(vd + off);
            }
        }
    }
    dsb_sy();
}

void tripi_kv_compact_f16(const uintptr_t *k_vas, const uintptr_t *v_vas,
                         const int32_t *row_bytes, const int32_t *rings, int n_layers,
                         int pos, const int32_t *path, int path_len) {
    tripi_kv_compact_f16_sinks(k_vas, v_vas, row_bytes, rings, NULL, n_layers, pos, path, path_len);
}

void tripi_kv_rebase_rope_f16(uintptr_t k_va, uintptr_t v_va, int nkv, int hd,
                              int ring, int sink, int pos, int keep_recent,
                              const float *cos_neg, const float *sin_neg) {
    if (keep_recent <= 0 || pos <= sink + keep_recent) return;
    __fp16 *kc = (__fp16 *)k_va;
    __fp16 *vc = (__fp16 *)v_va;
    int row_elems = nkv * hd;
    size_t rb = (size_t)row_elems * sizeof(__fp16);
    int half = hd / 2;
    int t_start = pos - keep_recent;

    // Staging copy in RAM so arbitrary ring permutation is 100% overlap-safe
    __fp16 *tmp_k = (__fp16 *)malloc((size_t)keep_recent * rb);
    __fp16 *tmp_v = (vc && vc != kc) ? (__fp16 *)malloc((size_t)keep_recent * rb) : NULL;
    if (!tmp_k || (vc && vc != kc && !tmp_v)) {
        free(tmp_k); free(tmp_v);
        return;
    }

    // Invalidate all source rows in one pass
    for (int i = 0; i < keep_recent; i++) {
        int sr = kv_slot_index(t_start + i, ring, sink);
        uint8_t *ks = (uint8_t *)(kc + (size_t)sr * row_elems);
        for (size_t off = 0; off < rb; off += 64) line_inval(ks + off);
        if (tmp_v) {
            uint8_t *vs = (uint8_t *)(vc + (size_t)sr * row_elems);
            for (size_t off = 0; off < rb; off += 64) line_inval(vs + off);
        }
    }
    dsb_sy();

    // Un-rotate each recent K vector by -shift (cos_neg[j] = cos(-shift*w_j), sin_neg[j] = sin(-shift*w_j))
    for (int i = 0; i < keep_recent; i++) {
        int sr = kv_slot_index(t_start + i, ring, sink);
        const __fp16 *ks = kc + (size_t)sr * row_elems;
        __fp16 *kd = tmp_k + (size_t)i * row_elems;
        for (int h = 0; h < nkv; h++) {
            const __fp16 *kh = ks + h * hd;
            __fp16 *dh = kd + h * hd;
            for (int j = 0; j < half; j++) {
                float a = (float)kh[j];
                float b = (float)kh[half + j];
                float c = cos_neg[j];
                float s = sin_neg[j];
                dh[j]        = (__fp16)(a * c - b * s);
                dh[half + j] = (__fp16)(b * c + a * s);
            }
        }
        if (tmp_v) {
            memcpy(tmp_v + (size_t)i * row_elems, vc + (size_t)sr * row_elems, rb);
        }
    }

    // Write rebased rows into destination logical slots [sink .. sink + keep_recent) & clean caches
    for (int i = 0; i < keep_recent; i++) {
        int dr = kv_slot_index(sink + i, ring, sink);
        __fp16 *kd = kc + (size_t)dr * row_elems;
        memcpy(kd, tmp_k + (size_t)i * row_elems, rb);
        for (size_t off = 0; off < rb; off += 64) line_clean((uint8_t *)kd + off);
        if (tmp_v) {
            __fp16 *vd = vc + (size_t)dr * row_elems;
            memcpy(vd, tmp_v + (size_t)i * row_elems, rb);
            for (size_t off = 0; off < rb; off += 64) line_clean((uint8_t *)vd + off);
        }
    }
    dsb_sy();
    free(tmp_k);
    free(tmp_v);
}

void tripi_pack_i8mm(const int8_t *wq_src, int N, int K, int8_t *wq_dst) {
    int nb = K / 32;
    int N_even = (N + 1) & ~1;
    for (int r = 0; r < N_even; r += 2) {
        const int8_t *w0 = wq_src + (size_t)r * K;
        const int8_t *w1 = (r + 1 < N) ? (wq_src + (size_t)(r + 1) * K) : NULL;
        int8_t *dst = wq_dst + (size_t)(r / 2) * nb * 64;
        for (int b = 0; b < nb; b++) {
            for (int c = 0; c < 4; c++) {
                memcpy(dst + b * 64 + c * 16 + 0, w0 + b * 32 + c * 8, 8);
                if (w1) memcpy(dst + b * 64 + c * 16 + 8, w1 + b * 32 + c * 8, 8);
                else    memset(dst + b * 64 + c * 16 + 8, 0, 8);
            }
        }
    }
}

void tripi_pack_i8mm4(const int8_t *wq_src, const uint16_t *ws_src, int N, int K, uint8_t *dst) {
    int nb = K / 32;
    int n_b2 = nb / 2;
    int n_q = N / 4;
    for (int q = 0; q < n_q; q++) {
        int r = q * 4;
        const int8_t *w0 = wq_src + (size_t)(r + 0) * K;
        const int8_t *w1 = wq_src + (size_t)(r + 1) * K;
        const int8_t *w2 = wq_src + (size_t)(r + 2) * K;
        const int8_t *w3 = wq_src + (size_t)(r + 3) * K;
        const uint16_t *s0 = ws_src + (size_t)(r + 0) * nb;
        const uint16_t *s1 = ws_src + (size_t)(r + 1) * nb;
        const uint16_t *s2 = ws_src + (size_t)(r + 2) * nb;
        const uint16_t *s3 = ws_src + (size_t)(r + 3) * nb;
        for (int b2 = 0; b2 < n_b2; b2++) {
            uint8_t *p = dst + ((size_t)q * n_b2 + b2) * 272;
            int ba = b2 * 2, bb = ba + 1;
            for (int c = 0; c < 4; c++) {
                memcpy(p +   0 + c * 16 + 0, w0 + ba * 32 + c * 8, 8);
                memcpy(p +   0 + c * 16 + 8, w1 + ba * 32 + c * 8, 8);
                memcpy(p +  64 + c * 16 + 0, w2 + ba * 32 + c * 8, 8);
                memcpy(p +  64 + c * 16 + 8, w3 + ba * 32 + c * 8, 8);
                memcpy(p + 128 + c * 16 + 0, w0 + bb * 32 + c * 8, 8);
                memcpy(p + 128 + c * 16 + 8, w1 + bb * 32 + c * 8, 8);
                memcpy(p + 192 + c * 16 + 0, w2 + bb * 32 + c * 8, 8);
                memcpy(p + 192 + c * 16 + 8, w3 + bb * 32 + c * 8, 8);
            }
            uint16_t *sp = (uint16_t *)(p + 256);
            sp[0] = s0[ba]; sp[1] = s1[ba]; sp[2] = s2[ba]; sp[3] = s3[ba];
            sp[4] = s0[bb]; sp[5] = s1[bb]; sp[6] = s2[bb]; sp[7] = s3[bb];
        }
    }
}

void tripi_pack_q4_g128(const uint8_t *u_src, const uint16_t *s_src, int N, int K, uint8_t *dst) {
    int n_g128 = K / 128;
    int n_g256 = K / 256;
    int n_q = N / 4;
    for (int q = 0; q < n_q; q++) {
        int r = q * 4;
        const uint8_t *u0 = u_src + (size_t)(r + 0) * K;
        const uint8_t *u1 = u_src + (size_t)(r + 1) * K;
        const uint8_t *u2 = u_src + (size_t)(r + 2) * K;
        const uint8_t *u3 = u_src + (size_t)(r + 3) * K;
        const uint16_t *s0 = s_src + (size_t)(r + 0) * n_g128;
        const uint16_t *s1 = s_src + (size_t)(r + 1) * n_g128;
        const uint16_t *s2 = s_src + (size_t)(r + 2) * n_g128;
        const uint16_t *s3 = s_src + (size_t)(r + 3) * n_g128;
        for (int g2 = 0; g2 < n_g256; g2++) {
            uint8_t *p = dst + ((size_t)q * n_g256 + g2) * 528;
            // 4 pairs of 32-elem blocks: (0,1),(2,3) in ga=2*g2; (4,5),(6,7) in gb=2*g2+1
            for (int bp = 0; bp < 4; bp++) {
                int be = g2 * 8 + bp * 2;
                int bo = be + 1;
                uint8_t *dst_bp = p + bp * 128;
                for (int c = 0; c < 4; c++) {
                    for (int j = 0; j < 8; j++) {
                        // Pair 0 (r, r+1): low nibble = be, high nibble = bo
                        dst_bp[0  + c * 16 + 0 + j] = (uint8_t)((u0[be * 32 + c * 8 + j] & 15) | ((u0[bo * 32 + c * 8 + j] & 15) << 4));
                        dst_bp[0  + c * 16 + 8 + j] = (uint8_t)((u1[be * 32 + c * 8 + j] & 15) | ((u1[bo * 32 + c * 8 + j] & 15) << 4));
                        // Pair 1 (r+2, r+3)
                        dst_bp[64 + c * 16 + 0 + j] = (uint8_t)((u2[be * 32 + c * 8 + j] & 15) | ((u2[bo * 32 + c * 8 + j] & 15) << 4));
                        dst_bp[64 + c * 16 + 8 + j] = (uint8_t)((u3[be * 32 + c * 8 + j] & 15) | ((u3[bo * 32 + c * 8 + j] & 15) << 4));
                    }
                }
            }
            uint16_t *sp = (uint16_t *)(p + 512);
            int ga = g2 * 2, gb = ga + 1;
            sp[0] = s0[ga]; sp[1] = s1[ga]; sp[2] = s2[ga]; sp[3] = s3[ga];
            sp[4] = s0[gb]; sp[5] = s1[gb]; sp[6] = s2[gb]; sp[7] = s3[gb];
        }
    }
}

void tripi_pack_q4_g32(const uint8_t *u_src, const uint16_t *a_src, const uint16_t *b_src, int N, int K, uint8_t *dst) {
    int nb = K / 32;
    int n_b2 = K / 64;
    int n_q = N / 4;
    for (int q = 0; q < n_q; q++) {
        int r = q * 4;
        const uint8_t *u0 = u_src + (size_t)(r + 0) * K;
        const uint8_t *u1 = u_src + (size_t)(r + 1) * K;
        const uint8_t *u2 = u_src + (size_t)(r + 2) * K;
        const uint8_t *u3 = u_src + (size_t)(r + 3) * K;
        const uint16_t *a0 = a_src + (size_t)(r + 0) * nb;
        const uint16_t *a1 = a_src + (size_t)(r + 1) * nb;
        const uint16_t *a2 = a_src + (size_t)(r + 2) * nb;
        const uint16_t *a3 = a_src + (size_t)(r + 3) * nb;
        const uint16_t *b0 = b_src + (size_t)(r + 0) * nb;
        const uint16_t *b1 = b_src + (size_t)(r + 1) * nb;
        const uint16_t *b2_ = b_src + (size_t)(r + 2) * nb;
        const uint16_t *b3 = b_src + (size_t)(r + 3) * nb;
        for (int b2 = 0; b2 < n_b2; b2++) {
            int be = b2 * 2, bo = be + 1;
            uint8_t *p = dst + ((size_t)q * n_b2 + b2) * 160;
            for (int c = 0; c < 4; c++) {
                for (int j = 0; j < 8; j++) {
                    p[0  + c * 16 + 0 + j] = (uint8_t)((u0[be * 32 + c * 8 + j] & 15) | ((u0[bo * 32 + c * 8 + j] & 15) << 4));
                    p[0  + c * 16 + 8 + j] = (uint8_t)((u1[be * 32 + c * 8 + j] & 15) | ((u1[bo * 32 + c * 8 + j] & 15) << 4));
                    p[64 + c * 16 + 0 + j] = (uint8_t)((u2[be * 32 + c * 8 + j] & 15) | ((u2[bo * 32 + c * 8 + j] & 15) << 4));
                    p[64 + c * 16 + 8 + j] = (uint8_t)((u3[be * 32 + c * 8 + j] & 15) | ((u3[bo * 32 + c * 8 + j] & 15) << 4));
                }
            }
            uint16_t *ap = (uint16_t *)(p + 128);
            ap[0] = a0[be]; ap[1] = a1[be]; ap[2] = a2[be]; ap[3] = a3[be];
            ap[4] = a0[bo]; ap[5] = a1[bo]; ap[6] = a2[bo]; ap[7] = a3[bo];
            uint16_t *bp = (uint16_t *)(p + 144);
            bp[0] = b0[be]; bp[1] = b1[be]; bp[2] = b2_[be]; bp[3] = b3[be];
            bp[4] = b0[bo]; bp[5] = b1[bo]; bp[6] = b2_[bo]; bp[7] = b3[bo];
        }
    }
}

static void pack_q4_g128_from_q8_range(const int8_t *wq_src, const uint16_t *ws_src,
                                       const float *s_col, const float *h_diag,
                                       int q0, int q1, int K, uint8_t *dst, int use_gsq) {
    int nb = K / 32;
    int n_g256 = K / 256;
    const float alphas5[5] = { 1.00f, 0.92f, 0.84f, 0.76f, 0.68f };
    const float alphas9[9] = { 1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f, 0.72f, 0.68f };
    const float *alphas = (use_gsq == 2) ? alphas9 : alphas5;
    int n_al = (use_gsq == 2) ? 9 : 5;
    const float32x4_t vmin7 = vdupq_n_f32(-7.0f), vmax7 = vdupq_n_f32(7.0f);
    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        uint8_t u_row[4][256];
        uint16_t s_row[4][2];
        for (int g2 = 0; g2 < n_g256; g2++) {
            for (int rr = 0; rr < 4; rr++) {
                const int8_t *wr = wq_src + (size_t)(r + rr) * K;
                const __fp16 *sr = (const __fp16 *)ws_src + (size_t)(r + rr) * nb;
                for (int gh = 0; gh < 2; gh++) {
                    int g = g2 * 2 + gh;
                    int k0 = g * 128;
                    float wf[128] __attribute__((aligned(16)));
                    float amax = 0.0f;
                    for (int sb = 0; sb < 4; sb++) {
                        float sc = (float)sr[g * 4 + sb];
                        const int8_t *wb = wr + (g * 4 + sb) * 32;
                        for (int j = 0; j < 32; j++) {
                            float v = (float)wb[j] * sc;
                            if (s_col) v *= s_col[k0 + sb * 32 + j];
                            wf[sb * 32 + j] = v;
                            float av = fabsf(v);
                            if (av > amax) amax = av;
                        }
                    }
                    __fp16 best_sh = (__fp16)(amax / 7.0f + 1e-12f);
                    if (use_gsq && amax > 0.0f) {
                        float best_err = 1e38f;
                        const float *hw = h_diag ? (h_diag + k0) : NULL;
                        for (int ai = 0; ai < n_al; ai++) {
                            __fp16 sh = (__fp16)(amax * alphas[ai] / 7.0f + 1e-12f);
                            float sf = (float)sh;
                            float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                            float32x4_t vinv = vdupq_n_f32(inv), vsf = vdupq_n_f32(sf), verr = vdupq_n_f32(0.0f);
                            if (hw) {
                                for (int j = 0; j < 128; j += 4) {
                                    float32x4_t wv = vld1q_f32(wf + j);
                                    float32x4_t qv = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(wv, vinv)), vmin7), vmax7);
                                    float32x4_t df = vfmsq_f32(wv, qv, vsf);
                                    verr = vfmaq_f32(verr, vmulq_f32(df, df), vld1q_f32(hw + j));
                                }
                            } else {
                                for (int j = 0; j < 128; j += 4) {
                                    float32x4_t wv = vld1q_f32(wf + j);
                                    float32x4_t qv = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(wv, vinv)), vmin7), vmax7);
                                    float32x4_t df = vfmsq_f32(wv, qv, vsf);
                                    verr = vfmaq_f32(verr, df, df);
                                }
                            }
                            float err = vaddvq_f32(verr);
                            if (err < best_err) { best_err = err; best_sh = sh; }
                        }
                    }
                    float sf = (float)best_sh;
                    float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                    union { __fp16 h; uint16_t u; } hu; hu.h = best_sh;
                    s_row[rr][gh] = hu.u;
                    for (int j = 0; j < 128; j++) {
                        int qi = (int)lrintf(wf[j] * inv);
                        if (qi > 7) qi = 7; else if (qi < -7) qi = -7;
                        u_row[rr][gh * 128 + j] = (uint8_t)(qi + 8);
                    }
                }
            }
            uint8_t *p = dst + ((size_t)q * n_g256 + g2) * 528;
            for (int bp = 0; bp < 4; bp++) {
                int be = bp * 2, bo = be + 1;
                uint8_t *dst_bp = p + bp * 128;
                for (int c = 0; c < 4; c++) {
                    for (int j = 0; j < 8; j++) {
                        dst_bp[0  + c * 16 + 0 + j] = (uint8_t)((u_row[0][be * 32 + c * 8 + j] & 15) | ((u_row[0][bo * 32 + c * 8 + j] & 15) << 4));
                        dst_bp[0  + c * 16 + 8 + j] = (uint8_t)((u_row[1][be * 32 + c * 8 + j] & 15) | ((u_row[1][bo * 32 + c * 8 + j] & 15) << 4));
                        dst_bp[64 + c * 16 + 0 + j] = (uint8_t)((u_row[2][be * 32 + c * 8 + j] & 15) | ((u_row[2][bo * 32 + c * 8 + j] & 15) << 4));
                        dst_bp[64 + c * 16 + 8 + j] = (uint8_t)((u_row[3][be * 32 + c * 8 + j] & 15) | ((u_row[3][bo * 32 + c * 8 + j] & 15) << 4));
                    }
                }
            }
            uint16_t *sp = (uint16_t *)(p + 512);
            sp[0] = s_row[0][0]; sp[1] = s_row[1][0]; sp[2] = s_row[2][0]; sp[3] = s_row[3][0];
            sp[4] = s_row[0][1]; sp[5] = s_row[1][1]; sp[6] = s_row[2][1]; sp[7] = s_row[3][1];
        }
    }
}

static void pack_q4_g128_from_q8_impl(const int8_t *wq_src, const uint16_t *ws_src,
                                      const float *s_col, const float *h_diag,
                                      int N, int K, uint8_t *dst, int use_gsq);

void tripi_pack_q4_g128_from_q8(const int8_t *wq_src, const uint16_t *ws_src, int N, int K, uint8_t *dst) {
    pack_q4_g128_from_q8_impl(wq_src, ws_src, NULL, NULL, N, K, dst, 0);
}

void tripi_pack_q4_g128_gsq_from_q8(const int8_t *wq_src, const uint16_t *ws_src, int N, int K, uint8_t *dst) {
    pack_q4_g128_from_q8_impl(wq_src, ws_src, NULL, NULL, N, K, dst, 1);
}

void tripi_pack_q4_g128_hgsq_from_q8(const int8_t *wq_src, const uint16_t *ws_src,
                                    const float *s_col, const float *h_diag, int N, int K, uint8_t *dst) {
    pack_q4_g128_from_q8_impl(wq_src, ws_src, s_col, h_diag, N, K, dst, 2);
}

// Pack Q8_0 weights into ARMv9.2 Q2_TERN_g128 (2.125 bpw, 272 bytes per 4 rows x 256 K):
// Exact Hessian-weighted optimal deadzone ternary {-1,0,+1} -> u = t + 1 in {0,1,2} (4 weights/byte!).
void tripi_pack_q2_tern_from_q8(const int8_t *wq_src, const uint16_t *ws_src,
                               const float *s_col, const float *h_diag, int N, int K, uint8_t *dst) {
    int nb = K / 32, n_g256 = K / 256, n_quad = N / 4;
    static const float taus[7] = { 0.50f, 0.62f, 0.72f, 0.82f, 0.92f, 1.04f, 1.18f };
    for (int q = 0; q < n_quad; q++) {
        for (int g2 = 0; g2 < n_g256; g2++) {
            uint8_t u_row[4][256];
            uint16_t s_row[4][2];
            for (int rr = 0; rr < 4; rr++) {
                int r = q * 4 + rr;
                const int8_t *wr = wq_src + (size_t)r * K;
                const __fp16 *sr = (const __fp16 *)ws_src + (size_t)r * nb;
                for (int gh = 0; gh < 2; gh++) {
                    int g = g2 * 2 + gh;
                    int k0 = g * 128;
                    float wf[128] __attribute__((aligned(16)));
                    float abs_sum = 0.0f;
                    for (int sb = 0; sb < 4; sb++) {
                        float sc = (float)sr[g * 4 + sb];
                        const int8_t *wb = wr + (g * 4 + sb) * 32;
                        for (int j = 0; j < 32; j++) {
                            float v = (float)wb[j] * sc;
                            if (s_col) v *= s_col[k0 + sb * 32 + j];
                            wf[sb * 32 + j] = v;
                            abs_sum += fabsf(v);
                        }
                    }
                    float am = abs_sum * (1.0f / 128.0f) + 1e-12f;
                    const float *hw = h_diag ? (h_diag + k0) : NULL;
                    float best_err = 1e38f;
                    __fp16 best_sh = (__fp16)0.0f;
                    float best_thr = am * 0.72f;
                    for (int ti = 0; ti < 7; ti++) {
                        float thr = am * taus[ti];
                        float num = 0.0f, den = 0.0f;
                        for (int j = 0; j < 128; j++) {
                            float v = wf[j];
                            float av = fabsf(v);
                            if (av >= thr) {
                                float h = hw ? hw[j] : 1.0f;
                                num += h * av;
                                den += h;
                            }
                        }
                        __fp16 sh = (__fp16)(den > 1e-12f ? (num / den) : 0.0f);
                        float sf = (float)sh;
                        float err = 0.0f;
                        for (int j = 0; j < 128; j++) {
                            float v = wf[j];
                            float av = fabsf(v);
                            float tv = (av >= thr) ? (v > 0.0f ? sf : -sf) : 0.0f;
                            float df = v - tv;
                            err += (hw ? hw[j] : 1.0f) * df * df;
                        }
                        if (err < best_err) { best_err = err; best_sh = sh; best_thr = thr; }
                    }
                    union { __fp16 h; uint16_t u; } hu; hu.h = best_sh;
                    s_row[rr][gh] = hu.u;
                    for (int j = 0; j < 128; j++) {
                        float v = wf[j];
                        int ti = (fabsf(v) >= best_thr) ? (v > 0.0f ? 1 : -1) : 0;
                        u_row[rr][gh * 128 + j] = (uint8_t)(ti + 1); // {0, 1, 2}
                    }
                }
            }
            uint8_t *p = dst + ((size_t)q * n_g256 + g2) * 272;
            for (int gh = 0; gh < 2; gh++) {
                uint8_t *ph = p + gh * 128;
                int b0 = gh * 4;
                for (int c = 0; c < 4; c++) {
                    for (int j = 0; j < 8; j++) {
                        int k0 = (b0 + 0) * 32 + c * 8 + j;
                        int k1 = (b0 + 1) * 32 + c * 8 + j;
                        int k2 = (b0 + 2) * 32 + c * 8 + j;
                        int k3 = (b0 + 3) * 32 + c * 8 + j;
                        ph[0  + c * 16 + 0 + j] = (uint8_t)(u_row[0][k0] | (u_row[0][k1] << 2) | (u_row[0][k2] << 4) | (u_row[0][k3] << 6));
                        ph[0  + c * 16 + 8 + j] = (uint8_t)(u_row[1][k0] | (u_row[1][k1] << 2) | (u_row[1][k2] << 4) | (u_row[1][k3] << 6));
                        ph[64 + c * 16 + 0 + j] = (uint8_t)(u_row[2][k0] | (u_row[2][k1] << 2) | (u_row[2][k2] << 4) | (u_row[2][k3] << 6));
                        ph[64 + c * 16 + 8 + j] = (uint8_t)(u_row[3][k0] | (u_row[3][k1] << 2) | (u_row[3][k2] << 4) | (u_row[3][k3] << 6));
                    }
                }
            }
            uint16_t *sp = (uint16_t *)(p + 256);
            sp[0] = s_row[0][0]; sp[1] = s_row[1][0]; sp[2] = s_row[2][0]; sp[3] = s_row[3][0];
            sp[4] = s_row[0][1]; sp[5] = s_row[1][1]; sp[6] = s_row[2][1]; sp[7] = s_row[3][1];
        }
    }
}

// =========================================================================
// Vulkan helper structures
// =========================================================================
typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *map;
    size_t sz;
} VBuf;

typedef struct {
    VkShaderModule sm;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    VkDescriptorSet ds;
} VPipe;

// =========================================================================
// Global Engine State
// =========================================================================
#define MAX_THREADS 12
#define MAX_K_CHAIN 16384

enum {
    JOB_NONE = 0,
    JOB_HEAD = 1,
    JOB_CHAIN_FFN = 2,
    JOB_MTP_HEAD = 3,
    JOB_MTP_CHAIN = 4,
    JOB_BENCH_STEP = 5,
    JOB_PACK_Q4 = 6,
    JOB_DFLASH2 = 7,
    JOB_LOGITS_Q8_FP32 = 8,
    JOB_TOPK_Q8_FP32 = 9,
    JOB_ZAYA_DRAFT = 10,
    JOB_LOGITS_Q4K_FP32 = 11,
    JOB_TOPK_Q4K_FP32 = 12,
    JOB_LOGITS_Q6K_FP32 = 13,
    JOB_TOPK_Q6K_FP32 = 14,
    JOB_STOP = -1
};

typedef struct {
    int32_t id;
    float   val;
} CixTopkCand;

typedef struct {
    int tid;
    int cpu_id;
    // Head reduction outputs (supports M = 1..12!)
    float   head_val[12];
    int32_t head_id[12];
    // MTP reduction outputs
    float   mtp_max;
    int32_t mtp_id;
    double  mtp_sum;
    // Fused top-k per-worker candidate heap (W2)
    CixTopkCand tk_heap[256];
    int         tk_n;
} WorkerState;

static struct {
    // Worker pool (clock-weighted prefix sums for heterogeneous Cortex-A720 clusters: 2.6 / 2.2 GHz!)
    int pool_ready;
    int nt;
    double w_pref[MAX_THREADS + 1];
    double w_pref_m[4][MAX_THREADS + 1];
    double worker_comp_acc[MAX_THREADS];
    pthread_t threads[MAX_THREADS];
    WorkerState ws[MAX_THREADS];
    volatile int job_gen;
    volatile int job_type;
    volatile int job_done;
    /* R1: active per-instance DFlash2/ZAYA TLS contexts propagated to CIX workers */
    void *active_df_ctx;
    void *active_zd_ctx;

    // Dedicated 4x Cortex-A520 (cpu1..4) work-stealing & async helper pool (0 overhead on A720 chain!)
    int nt_a520;
    int a520_head_mode; // 0=7x A720 static, 1=11-core (7x A720 + 4x A520) work-stealing, 2=7x A720 work-stealing
    pthread_t a520_threads[4];
    WorkerState ws_a520[4];
    volatile int a520_gen;
    volatile int a520_job;
    volatile int a520_done;
    volatile uint32_t head_next_q;
    uint64_t head_a520_quads;
    uint64_t head_a720_quads;

    // Vulkan Mali-G720 Shared + Head state
    int vk_ready;
    int use_gpu;
    int gpu_head_q4;    // 0=Q8_0, 1=Q4_g32 affine (exact Q4_K!)
    int head_K, head_nb;
    uint32_t gpu_buf_off, gpu_buf_N, gpu_max_nsg;
    TriPiHeadSplit splits[13];
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue q;
    uint32_t qf;
    VkCommandPool pool;
    VkDescriptorPool dpool;
    VBuf b_wq, b_ws, b_xq, b_xs, b_omax, b_oid, b_fmax, b_fid, b_hflag;
    VPipe pipe_m1, pipe_m4, pipe_m8, pipe_red, pipe_hnop;
    VkCommandBuffer cbs[13];
    VkFence fence;
    double gpu_t0, gpu_last_ms;

    // Vulkan Mali-G720 3-Way In-Chain FFN Co-Execution state
    int use_gpu_chain;
    int gc_use_fence;   // 0=coherent flag spin (~57us), 1=vkGetFenceStatus spin (~87us)
    int gc_use_ws48;    // 1=use 1x-DRAM weight-stationary (16,6) shader on M==48
    VBuf gc_wq, gc_ws, gc_xq, gc_xs, gc_part, gc_out, gc_flag;
    VPipe gc_pipe_gu, gc_pipe_dn, gc_pipe_gu_ws48, gc_pipe_dn_ws48, gc_pipe_skred, gc_pipe_nop;
    VkFence gc_fence;
    size_t gc_wq_cursor_uvec4;
    size_t gc_ws_cursor_f16;
    struct { uint32_t wq_off; uint32_t ws_off; int32_t N_slot; int32_t K; } gc_slots[256];
    int gc_nslots;
    struct {
        uint64_t sig;
        int n_steps;
        VkCommandBuffer *cbs;
    } gc_cb_cache[32];
    int gc_cb_ncache;
    VkCommandBuffer *gc_cur_cbs;
    volatile int chain_gpu_ready;
    volatile int chain_scat_done;
    // Dedicated Cortex-A520 (cpu1) Vulkan submit + flag-poll helper (frees A720 Worker 0 from vkQueueSubmit!)
    int use_a520_vk;
    int vk_thr_ready;
    pthread_t vk_thread;
    volatile int vk_chain_active; // 0=futex sleep, 1=active chain spin, -1=exit
    volatile int vk_step_gen;
    volatile int vk_step_idx;
    double vk_sub_ms_acc;

    // CPU Head state
    int use_cpu_head;
    int cpu_head_fmt;   // 0=Q8_i8mm4, 1=Q4_g128, 2=Q4_g32
    int cpu_head_borrowed; // 1 = zero-copy mmap borrowed from Python; skip free() on shutdown!
    uint32_t cpu_buf_off, cpu_buf_N;
    int8_t  *cpu_head_wq_flat;
    uint8_t *cpu_head_w4;
    __fp16  *cpu_head_ws;
    int8_t  *cpu_head_xq_flat;
    int8_t  *cpu_head_xq_i8mm;
    float   *cpu_head_xs;
    float   *cpu_head_xs_vec;
    float   *cpu_head_xs_us;
    float   *cpu_head_xsum_us;
    float   *head_h_norm;
    size_t   head_h_norm_cap;
    int      head_cur_M;
    double   cpu_head_t0, cpu_head_last_ms;

    // In-chain FFN co-execution state
    const TriPiChainStep *chain_steps;
    int                  chain_nsteps;
    volatile int32_t    *chain_req;
    volatile int32_t    *chain_ack;
    int                  chain_nreq;
    volatile int         chain_step_idx;
    volatile int         chain_step_gen;
    volatile int         chain_cancel;
    volatile int         chain_gpu_err;
    volatile int         gc_faulted;
    volatile int         gpu_head_faulted;
    int                  chain_aborted;
    volatile int         chain_copy_done;
    volatile int         chain_comp_done;
    int8_t              *chain_xq_i8mm; // [4 mpairs, MAX_K/32, 4, 16]
    float               *chain_xs;      // [8 rows, MAX_K/32]
    float               *chain_xs_vec;  // [4 mpairs, MAX_K/32, 4] pre-packed {xm0,xm0,xm1,xm1}
    float               *chain_xs_us;   // [4 mpairs, MAX_K/32, 4] pre-packed {xm0,xm1,xm0,xm1} for usmmla
    float               *chain_xsum_us; // [4 mpairs, MAX_K/32, 4] pre-packed {sum0,sum1,sum0,sum1} float sums for usmmla (-8*sum or b*sum)
    uint8_t             *chain_blk_skip;// [MAX_K/64] 1 if all M rows in block-pair b2 have amax < dn_sparse_thresh
    float                dn_sparse_thresh;
    int                  qblk_small, qblk_large;
    int                  m48_fused8, m12_fused8, fast_prep, q4g32_fused8;
    // Dynamic atomic work-stealing & optional 3x Cortex-A520 (cpu2..4) chain_prep_a helpers
    int                  a520_prep_mode; // 0=static 7x A720, 1=dynamic 7x A720, 2=dynamic 7x A720 + 3x A520 (cpu2..4)
    int                  prep_a520_ready;
    int                  prep_a520_in_chain;
    pthread_t            prep_a520_threads[3];
    int                  prep_a520_cpus[3];
    volatile int         prep_a520_epoch;  // monotonic wake epoch (-1 = exit)
    volatile int         prep_a520_gen;
    volatile int         prep_a520_step;
    volatile int         prep_a520_done;
    volatile int         prep_a520_exited;
    volatile int         chain_prep_next_g;
    uint64_t             dn_blks_total, dn_blks_skipped;
    TriPiChainStats       chain_stats;

    // CPU MTP Drafter Head state (Q8: 71.3 MB or Q4_g64: 35.6 MB [262144 x 256], M=1!)
    int      use_mtp;
    int      mtp_q4;
    int      mtp_vocab, mtp_K, mtp_nb, mtp_row_bytes;
    uint8_t *mtp_w_packed;
    int32_t *mtp_vocab_ids;
    int      mtp_hot_N;
    float    mtp_t2_thresh;
    int      mtp_run_base, mtp_run_n;
    float    mtp_t1_max;
    int32_t  mtp_t1_id;
    double   mtp_t1_sum;
    int      mtp_need_cold;
    uint64_t mtp_t2_scans, mtp_t2_total;
    int8_t   mtp_xq[1024]  __attribute__((aligned(64)));
    float    mtp_xs[32]    __attribute__((aligned(64)));
    int8_t   mtp_xq4[1024] __attribute__((aligned(64)));
    float    mtp_xs4[16]   __attribute__((aligned(64)));
    float    mtp_xoff4[16] __attribute__((aligned(64)));
    double   mtp_t0, mtp_last_ms;

    // 100% Native C/NEON Full 4-Layer MTP Drafter state
    int      use_mtp_full;
    int      mf_vocab, mf_H, mf_H_out, mf_NH, mf_FF, mf_W_swa, mf_tmax;
    float    mf_eps;
    const int8_t   *mf_emb_wq;
    const uint16_t *mf_emb_ws;
    int8_t  *mf_pre_wq,  *mf_post_wq;
    __fp16  *mf_pre_ws,  *mf_post_ws;
    float   *mf_w_out;
    float   *mf_cs_loc, *mf_cs_glo;
    struct {
        int hd, is_swa;
        int8_t *q_wq, *o_wq, *gu_wq, *dn_wq;
        __fp16 *q_ws, *o_ws, *gu_ws, *dn_ws;
        float  *w_in, *qnw, *w_ffn, *wv_attn, *wv_ffw;
    } mf_L[4];
    // Cached KV buffers + scratch for chain
    float   *mf_k_loc, *mf_v_loc, *mf_k_glo, *mf_v_glo;
    float    mf_din[4096]    __attribute__((aligned(64)));
    float    mf_x[512]       __attribute__((aligned(64)));
    float    mf_x1[512]      __attribute__((aligned(64)));
    float    mf_q[4096]      __attribute__((aligned(64)));
    float    mf_o_attn[4096] __attribute__((aligned(64)));
    float    mf_yo[512]      __attribute__((aligned(64)));
    float    mf_gu[8192]     __attribute__((aligned(64)));
    float    mf_act[4096]    __attribute__((aligned(64)));
    float    mf_ydn[512]     __attribute__((aligned(64)));
    float    mf_h_cur[2048]  __attribute__((aligned(64)));
    float    mf_h_next[2048] __attribute__((aligned(64)));
    int8_t   mf_xq[4096]     __attribute__((aligned(64)));
    float    mf_xs[128]      __attribute__((aligned(64)));
    // Chain call parameters & sense-reversing barrier
    volatile int mf_bar_cnt, mf_bar_sense;
    int32_t  mf_cur_tok, mf_pos_P, mf_kmax, mf_ring_loc, mf_n_out, mf_stop;
    int32_t  mf_lo_loc, mf_T_loc, mf_T_glo;
    float    mf_tau;
    const void *mf_kc_loc_va, *mf_vc_loc_va, *mf_kc_glo_va, *mf_vc_glo_va;
    int32_t  mf_kv_is_f16;
    int32_t *mf_out_toks;
    float   *mf_out_probs;
    double   mf_kv_ms, mf_body_ms, mf_head_ms;

    // Parallel Q4_g128 / GSQ weight packing job args
    const int8_t   *pk_wq;
    const uint16_t *pk_ws;
    const float    *pk_scol;
    const float    *pk_hdiag;
    uint8_t        *pk_dst;
    int             pk_N, pk_K, pk_use_gsq;

    // Parallel Q8_0 x FP32 full-vocab logits job args (F1) & fused top-k args (W2)
    const uint8_t  *lq8_emb;
    const float    *lq8_hn;
    float          *lq8_out;
    int             lq8_V, lq8_H;
    int             tk_k;
    float           tk_rp;
    int32_t         tk_rec[64];
    int             tk_n_rec;
} S;

/* S2: Persistent process-lifetime GPU fault quarantine latch (survives memset(&S, 0, sizeof(S)))
 * and cross-DSO notification hook into TriPiDeviceLease. Bit values match TriPiLeaseDeviceDomain. */
typedef void (*CixFaultNotifyFn)(uint32_t dom_mask, int reason, const char *detail);
#define CIX_DEV_GPU_HEAD_BIT   (1u << 2)
#define CIX_DEV_GPU_SHARED_BIT (1u << 3)
#define CIX_DEV_GPU_CHAIN_BIT  (1u << 4)
#define CIX_DEV_GPU_AUX_BIT    (1u << 6)
#define CIX_DEV_GPU_ALL_BITS   (CIX_DEV_GPU_HEAD_BIT | CIX_DEV_GPU_SHARED_BIT | \
                                CIX_DEV_GPU_CHAIN_BIT | CIX_DEV_GPU_AUX_BIT)
#define CIX_FAULT_GPU_CHAIN_TO  1
#define CIX_FAULT_GPU_HEAD_TO   2
#define CIX_FAULT_GPU_SHARED_TO 3

static volatile uint32_t  g_cix_fault_mask = 0u;
static volatile uintptr_t g_cix_fault_cb   = 0u;

__attribute__((visibility("default")))
void tripi_cix_set_fault_callback(CixFaultNotifyFn cb) {
    uintptr_t raw = 0u;
    memcpy(&raw, &cb, sizeof(cb));
    __atomic_store_n(&g_cix_fault_cb, raw, __ATOMIC_RELEASE);
}

__attribute__((visibility("default")))
uint32_t tripi_cix_fault_mask(void) {
    return __atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE);
}

static void cix_record_gpu_fault(uint32_t dom_mask, int reason, const char *detail) {
    __atomic_fetch_or(&g_cix_fault_mask, dom_mask, __ATOMIC_ACQ_REL);
    uintptr_t raw = __atomic_load_n(&g_cix_fault_cb, __ATOMIC_ACQUIRE);
    CixFaultNotifyFn cb = NULL;
    memcpy(&cb, &raw, sizeof(cb));
    if (cb) cb(dom_mask, reason, detail);
}

/* Leaf mutex synchronizing all Vulkan S.q, S.pool, S.dpool, vkDeviceWaitIdle, and
 * ensure_vk_init() operations across tripi_cix.c and tripi_gpu_v4.inc.
 * Strict lock hierarchy: g_cix_pool_mu -> g_shb_mu -> g_vk_q_mu (never invert). */
static pthread_mutex_t g_vk_q_mu = PTHREAD_MUTEX_INITIALIZER;

// =========================================================================
// Vulkan helpers (R8 TriPiVkCommon error propagation, zero library abort())
// =========================================================================
static void free_vbuf(VBuf *b) {
    if (!b) return;
    if (S.dev) {
        if (b->mem) {
            if (b->map) vkUnmapMemory(S.dev, b->mem);
            vkFreeMemory(S.dev, b->mem, NULL);
        }
        if (b->buf) vkDestroyBuffer(S.dev, b->buf, NULL);
    }
    memset(b, 0, sizeof(*b));
}

static void free_vpipe(VPipe *p) {
    if (!p) return;
    if (S.dev) {
        if (p->ds && S.dpool) {
            pthread_mutex_lock(&g_vk_q_mu);
            vkFreeDescriptorSets(S.dev, S.dpool, 1, &p->ds);
            pthread_mutex_unlock(&g_vk_q_mu);
        }
        if (p->pipe) vkDestroyPipeline(S.dev, p->pipe, NULL);
        if (p->sm)   vkDestroyShaderModule(S.dev, p->sm, NULL);
        if (p->pl)   vkDestroyPipelineLayout(S.dev, p->pl, NULL);
        if (p->dsl)  vkDestroyDescriptorSetLayout(S.dev, p->dsl, NULL);
    }
    memset(p, 0, sizeof(*p));
}

static TriPiVkStatus mk_vbuf(size_t sz, VBuf *out, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (!out || sz == 0 || !S.dev) {
        if (err) {
            err->code = TRIPI_VK_ERR_INVALID_ARG;
            snprintf(err->msg, sizeof(err->msg), "mk_vbuf: invalid args (sz=%zu)", sz);
        }
        return TRIPI_VK_ERR_INVALID_ARG;
    }
    VBuf b = {0};
    b.sz = sz;
    VkBufferCreateInfo bi = { .sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size=sz, .usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    VkResult vr = vkCreateBuffer(S.dev, &bi, NULL, &b.buf);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateBuffer", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_VK_CALL; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreateBuffer(%zu) failed (%d)", sz, (int)vr); }
        return TRIPI_VK_ERR_VK_CALL;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(S.dev, b.buf, &req);
    VkMemoryAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize=req.size, .memoryTypeIndex=1 };
    vr = vkAllocateMemory(S.dev, &ai, NULL, &b.mem);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_OOM, vr, "vkAllocateMemory", __LINE__);
        free_vbuf(&b);
        if (err) { err->code = TRIPI_VK_ERR_OOM; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkAllocateMemory(%zu) failed (%d)", (size_t)req.size, (int)vr); }
        return TRIPI_VK_ERR_OOM;
    }
    vr = vkBindBufferMemory(S.dev, b.buf, b.mem, 0);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkBindBufferMemory", __LINE__);
        free_vbuf(&b);
        if (err) { err->code = TRIPI_VK_ERR_VK_CALL; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkBindBufferMemory failed (%d)", (int)vr); }
        return TRIPI_VK_ERR_VK_CALL;
    }
    vr = vkMapMemory(S.dev, b.mem, 0, sz, 0, &b.map);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_MAP_FAILED, vr, "vkMapMemory", __LINE__);
        free_vbuf(&b);
        if (err) { err->code = TRIPI_VK_ERR_MAP_FAILED; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkMapMemory(%zu) failed (%d)", sz, (int)vr); }
        return TRIPI_VK_ERR_MAP_FAILED;
    }
    *out = b;
    return TRIPI_VK_OK;
}

static TriPiVkStatus mk_vpipe(const char *spv_path, int n_bind, VBuf **arr, uint32_t pc_bytes,
                              VPipe *out, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (!out || !spv_path || n_bind < 0 || n_bind > 8 || !S.dev) {
        if (err) {
            err->code = TRIPI_VK_ERR_INVALID_ARG;
            snprintf(err->msg, sizeof(err->msg), "mk_vpipe: invalid args");
        }
        return TRIPI_VK_ERR_INVALID_ARG;
    }
    uint32_t *code = NULL;
    size_t len = 0;
    TriPiVkStatus st = tripi_vk_load_spv_file(spv_path, &code, &len, err);
    if (st != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] SPIR-V load failed (%s): %s\n",
                tripi_vk_status_str(st), err ? err->msg : spv_path);
        return st;
    }

    VPipe p = {0};
    VkDescriptorSetLayoutBinding bs[8] = {0};
    for (int i = 0; i < n_bind; i++) {
        bs[i].binding = (uint32_t)i; bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bs[i].descriptorCount = 1; bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount=(uint32_t)n_bind, .pBindings=bs };
    VkResult vr = vkCreateDescriptorSetLayout(S.dev, &dci, NULL, &p.dsl);
    if (vr != VK_SUCCESS) {
        free(code);
        cix_vk_log(TRIPI_VK_ERR_PIPELINE, vr, "vkCreateDescriptorSetLayout", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_PIPELINE; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreateDescriptorSetLayout failed (%d)", (int)vr); }
        return TRIPI_VK_ERR_PIPELINE;
    }
    VkPushConstantRange pcr = { .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT, .offset=0, .size=pc_bytes };
    VkPipelineLayoutCreateInfo lci = { .sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount=1, .pSetLayouts=&p.dsl, .pushConstantRangeCount=1, .pPushConstantRanges=&pcr };
    vr = vkCreatePipelineLayout(S.dev, &lci, NULL, &p.pl);
    if (vr != VK_SUCCESS) {
        free(code);
        free_vpipe(&p);
        cix_vk_log(TRIPI_VK_ERR_PIPELINE, vr, "vkCreatePipelineLayout", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_PIPELINE; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreatePipelineLayout failed (%d)", (int)vr); }
        return TRIPI_VK_ERR_PIPELINE;
    }

    VkShaderModuleCreateInfo smci = { .sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize=len, .pCode=code };
    vr = vkCreateShaderModule(S.dev, &smci, NULL, &p.sm);
    free(code);
    if (vr != VK_SUCCESS) {
        free_vpipe(&p);
        cix_vk_log(TRIPI_VK_ERR_PIPELINE, vr, "vkCreateShaderModule", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_PIPELINE; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreateShaderModule(%s) failed (%d)", spv_path, (int)vr); }
        return TRIPI_VK_ERR_PIPELINE;
    }

    VkComputePipelineCreateInfo pci = { .sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage=VK_SHADER_STAGE_COMPUTE_BIT, .module=p.sm, .pName="main" },
        .layout = p.pl };
    vr = vkCreateComputePipelines(S.dev, VK_NULL_HANDLE, 1, &pci, NULL, &p.pipe);
    if (vr != VK_SUCCESS) {
        free_vpipe(&p);
        cix_vk_log(TRIPI_VK_ERR_PIPELINE, vr, "vkCreateComputePipelines", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_PIPELINE; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreateComputePipelines(%s) failed (%d)", spv_path, (int)vr); }
        return TRIPI_VK_ERR_PIPELINE;
    }

    VkDescriptorSetAllocateInfo dsai = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool=S.dpool, .descriptorSetCount=1, .pSetLayouts=&p.dsl };
    pthread_mutex_lock(&g_vk_q_mu);
    vr = vkAllocateDescriptorSets(S.dev, &dsai, &p.ds);
    pthread_mutex_unlock(&g_vk_q_mu);
    if (vr != VK_SUCCESS) {
        free_vpipe(&p);
        cix_vk_log(TRIPI_VK_ERR_PIPELINE, vr, "vkAllocateDescriptorSets", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_PIPELINE; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkAllocateDescriptorSets failed (%d)", (int)vr); }
        return TRIPI_VK_ERR_PIPELINE;
    }

    VkDescriptorBufferInfo bis[8]; VkWriteDescriptorSet ws[8] = {0};
    for (int i = 0; i < n_bind; i++) {
        bis[i] = (VkDescriptorBufferInfo){ .buffer=arr[i]->buf, .offset=0, .range=arr[i]->sz };
        ws[i] = (VkWriteDescriptorSet){ .sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet=p.ds, .dstBinding=(uint32_t)i, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&bis[i] };
    }
    vkUpdateDescriptorSets(S.dev, (uint32_t)n_bind, ws, 0, NULL);
    *out = p;
    return TRIPI_VK_OK;
}

static int ensure_vk_init(void) {
    if (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u) {
        fprintf(stderr,
                "[tripi_cix] refusing Vulkan init: GPU is quarantined after prior timeout/fault (mask=0x%x)\n",
                (unsigned)__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE));
        return -1;
    }
    pthread_mutex_lock(&g_vk_q_mu);
    if (S.vk_ready) {
        pthread_mutex_unlock(&g_vk_q_mu);
        return 0;
    }
    VkApplicationInfo app = { .sType=VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion=VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo=&app };
    VkResult vr = vkCreateInstance(&ici, NULL, &S.inst);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateInstance", __LINE__);
        S.inst = VK_NULL_HANDLE;
        pthread_mutex_unlock(&g_vk_q_mu);
        return -1;
    }
    uint32_t nd = 0;
    vr = vkEnumeratePhysicalDevices(S.inst, &nd, NULL);
    if (vr != VK_SUCCESS || nd == 0) {
        cix_vk_log(TRIPI_VK_ERR_NO_DEVICE, vr, "vkEnumeratePhysicalDevices", __LINE__);
        vkDestroyInstance(S.inst, NULL);
        S.inst = VK_NULL_HANDLE;
        pthread_mutex_unlock(&g_vk_q_mu);
        return -2;
    }
    if (nd > 8) nd = 8;
    VkPhysicalDevice devs[8];
    vr = vkEnumeratePhysicalDevices(S.inst, &nd, devs);
    if (vr != VK_SUCCESS || nd == 0) {
        cix_vk_log(TRIPI_VK_ERR_NO_DEVICE, vr, "vkEnumeratePhysicalDevices", __LINE__);
        vkDestroyInstance(S.inst, NULL);
        S.inst = VK_NULL_HANDLE;
        pthread_mutex_unlock(&g_vk_q_mu);
        return -2;
    }
    S.phys = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { S.phys = devs[i]; break; }
    }
    if (!S.phys) {
        cix_vk_log(TRIPI_VK_ERR_NO_DEVICE, VK_SUCCESS, "integrated GPU lookup", __LINE__);
        vkDestroyInstance(S.inst, NULL);
        S.inst = VK_NULL_HANDLE;
        pthread_mutex_unlock(&g_vk_q_mu);
        return -2;
    }
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(S.phys, &nq, NULL);
    if (nq > 8) nq = 8;
    VkQueueFamilyProperties qps[8]; vkGetPhysicalDeviceQueueFamilyProperties(S.phys, &nq, qps);
    int found_q = 0;
    for (uint32_t i = 0; i < nq; i++) if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { S.qf = i; found_q = 1; break; }
    if (!found_q) {
        cix_vk_log(TRIPI_VK_ERR_NO_QUEUE, VK_SUCCESS, "compute queue lookup", __LINE__);
        vkDestroyInstance(S.inst, NULL);
        S.inst = VK_NULL_HANDLE;
        S.phys = VK_NULL_HANDLE;
        pthread_mutex_unlock(&g_vk_q_mu);
        return -2;
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex=S.qf, .queueCount=1, .pQueuePriorities=&prio };
    VkPhysicalDeviceVulkan13Features qf13 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features qf12 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext=&qf13 };
    VkPhysicalDeviceVulkan11Features qf11 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext=&qf12 };
    VkPhysicalDeviceFeatures2 qf2 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext=&qf11 };
    vkGetPhysicalDeviceFeatures2(S.phys, &qf2);

    VkPhysicalDeviceVulkan13Features f13 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .shaderIntegerDotProduct=qf13.shaderIntegerDotProduct };
    VkPhysicalDeviceVulkan12Features f12 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext=&f13, .shaderFloat16=qf12.shaderFloat16, .shaderInt8=qf12.shaderInt8, .storageBuffer8BitAccess=qf12.storageBuffer8BitAccess };
    VkPhysicalDeviceVulkan11Features f11 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext=&f12, .storageBuffer16BitAccess=qf11.storageBuffer16BitAccess };
    VkPhysicalDeviceFeatures2 f2 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext=&f11 };
    VkDeviceCreateInfo dci = { .sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext=&f2, .queueCreateInfoCount=1, .pQueueCreateInfos=&qci };
    vr = vkCreateDevice(S.phys, &dci, NULL, &S.dev);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateDevice", __LINE__);
        vkDestroyInstance(S.inst, NULL);
        S.inst = VK_NULL_HANDLE;
        S.phys = VK_NULL_HANDLE;
        pthread_mutex_unlock(&g_vk_q_mu);
        return -1;
    }
    vkGetDeviceQueue(S.dev, S.qf, 0, &S.q);
    VkCommandPoolCreateInfo cpci = { .sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex=S.qf, .flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
    vr = vkCreateCommandPool(S.dev, &cpci, NULL, &S.pool);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateCommandPool", __LINE__);
        vkDestroyDevice(S.dev, NULL);
        vkDestroyInstance(S.inst, NULL);
        S.dev = VK_NULL_HANDLE; S.inst = VK_NULL_HANDLE; S.phys = VK_NULL_HANDLE;
        pthread_mutex_unlock(&g_vk_q_mu);
        return -1;
    }
    VkDescriptorPoolSize dps = { .type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=256 };
    VkDescriptorPoolCreateInfo dpci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .flags=VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, .maxSets=64, .poolSizeCount=1, .pPoolSizes=&dps };
    vr = vkCreateDescriptorPool(S.dev, &dpci, NULL, &S.dpool);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateDescriptorPool", __LINE__);
        vkDestroyCommandPool(S.dev, S.pool, NULL);
        vkDestroyDevice(S.dev, NULL);
        vkDestroyInstance(S.inst, NULL);
        S.pool = VK_NULL_HANDLE; S.dev = VK_NULL_HANDLE; S.inst = VK_NULL_HANDLE; S.phys = VK_NULL_HANDLE;
        pthread_mutex_unlock(&g_vk_q_mu);
        return -1;
    }
    S.vk_ready = 1;
    pthread_mutex_unlock(&g_vk_q_mu);
    return 0;
}

// =========================================================================
// WORKER KERNEL 1: Adaptive CPU LM Head (M=1 SDOT, M=2..8 vectorized i8mm)
// =========================================================================
static inline __attribute__((always_inline)) void head_i8mm4_T(
    WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int nb, int M, const int MPAIRS
) {
    int n_b2 = nb / 2;
    for (uint32_t q = q0; q < q1; q++) {
        uint32_t r = q * 4;
        if (r >= r_end) break;
        const uint8_t *wp = S.cpu_head_w4 + (size_t)q * n_b2 * 272;
        float32x4_t vf0[6] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
        float32x4_t vf1[6] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272;
            __builtin_prefetch(p + 544, 0, 0);
            __builtin_prefetch(p + 672, 0, 0);

            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
            float32x4_t s_a = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t s_b = vcvt_f32_f16(vget_high_f16(vs16));
            float32x4_t vw0a = vcombine_f32(vget_low_f32(s_a),  vget_low_f32(s_a));
            float32x4_t vw1a = vcombine_f32(vget_high_f32(s_a), vget_high_f32(s_a));
            float32x4_t vw0b = vcombine_f32(vget_low_f32(s_b),  vget_low_f32(s_b));
            float32x4_t vw1b = vcombine_f32(vget_high_f32(s_b), vget_high_f32(s_b));

            int ba = b2 * 2, bb = ba + 1;
            int8x16_t wa0 = vld1q_s8((const int8_t *)(p +   0));
            int8x16_t wa1 = vld1q_s8((const int8_t *)(p +  16));
            int8x16_t wa2 = vld1q_s8((const int8_t *)(p +  32));
            int8x16_t wa3 = vld1q_s8((const int8_t *)(p +  48));
            int8x16_t wb0 = vld1q_s8((const int8_t *)(p +  64));
            int8x16_t wb1 = vld1q_s8((const int8_t *)(p +  80));
            int8x16_t wb2 = vld1q_s8((const int8_t *)(p +  96));
            int8x16_t wb3 = vld1q_s8((const int8_t *)(p + 112));

            #pragma GCC unroll 4
            for (int mp = 0; mp < MPAIRS; mp++) {
                const int8_t *xp = S.cpu_head_xq_i8mm + ((size_t)mp * nb + ba) * 64;
                int8x16_t x0 = vld1q_s8(xp +  0), x1 = vld1q_s8(xp + 16);
                int8x16_t x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
                int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, wa0), x1, wa1), x2, wa2), x3, wa3);
                int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, wb0), x1, wb1), x2, wb2), x3, wb3);
                float32x4_t vx = vld1q_f32(S.cpu_head_xs_vec + ((size_t)mp * nb + ba) * 4);
                vf0[mp] = vfmaq_f32(vf0[mp], vcvtq_f32_s32(a0), vmulq_f32(vw0a, vx));
                vf1[mp] = vfmaq_f32(vf1[mp], vcvtq_f32_s32(a1), vmulq_f32(vw1a, vx));
            }

            wa0 = vld1q_s8((const int8_t *)(p + 128));
            wa1 = vld1q_s8((const int8_t *)(p + 144));
            wa2 = vld1q_s8((const int8_t *)(p + 160));
            wa3 = vld1q_s8((const int8_t *)(p + 176));
            wb0 = vld1q_s8((const int8_t *)(p + 192));
            wb1 = vld1q_s8((const int8_t *)(p + 208));
            wb2 = vld1q_s8((const int8_t *)(p + 224));
            wb3 = vld1q_s8((const int8_t *)(p + 240));

            #pragma GCC unroll 4
            for (int mp = 0; mp < MPAIRS; mp++) {
                const int8_t *xp = S.cpu_head_xq_i8mm + ((size_t)mp * nb + bb) * 64;
                int8x16_t x0 = vld1q_s8(xp +  0), x1 = vld1q_s8(xp + 16);
                int8x16_t x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
                int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, wa0), x1, wa1), x2, wa2), x3, wa3);
                int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, wb0), x1, wb1), x2, wb2), x3, wb3);
                float32x4_t vx = vld1q_f32(S.cpu_head_xs_vec + ((size_t)mp * nb + bb) * 4);
                vf0[mp] = vfmaq_f32(vf0[mp], vcvtq_f32_s32(a0), vmulq_f32(vw0b, vx));
                vf1[mp] = vfmaq_f32(vf1[mp], vcvtq_f32_s32(a1), vmulq_f32(vw1b, vx));
            }
        }
        int32_t id0 = (int32_t)(S.cpu_buf_off + r);
        #pragma GCC unroll 4
        for (int mp = 0; mp < MPAIRS; mp++) {
            float v0[4], v1[4];
            vst1q_f32(v0, vf0[mp]);
            vst1q_f32(v1, vf1[mp]);
            int m0 = mp * 2, m1 = m0 + 1;
            if (v0[0] > w->head_val[m0]) { w->head_val[m0] = v0[0]; w->head_id[m0] = id0 + 0; }
            if (r + 1 < r_end && v0[1] > w->head_val[m0]) { w->head_val[m0] = v0[1]; w->head_id[m0] = id0 + 1; }
            if (r + 2 < r_end && v1[0] > w->head_val[m0]) { w->head_val[m0] = v1[0]; w->head_id[m0] = id0 + 2; }
            if (r + 3 < r_end && v1[1] > w->head_val[m0]) { w->head_val[m0] = v1[1]; w->head_id[m0] = id0 + 3; }
            if (m1 < M) {
                if (v0[2] > w->head_val[m1]) { w->head_val[m1] = v0[2]; w->head_id[m1] = id0 + 0; }
                if (r + 1 < r_end && v0[3] > w->head_val[m1]) { w->head_val[m1] = v0[3]; w->head_id[m1] = id0 + 1; }
                if (r + 2 < r_end && v1[2] > w->head_val[m1]) { w->head_val[m1] = v1[2]; w->head_id[m1] = id0 + 2; }
                if (r + 3 < r_end && v1[3] > w->head_val[m1]) { w->head_val[m1] = v1[3]; w->head_id[m1] = id0 + 3; }
            }
        }
    }
}

// Zero-spill per-128-block ARMv9.2 USMMLA Q4_g128 LM head kernel (only ~19 live NEON regs -> 0 spills!):
static inline __attribute__((always_inline)) void head_q4_g128_T(
    WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M, const int MPAIRS
) {
    int nb = K / 32, n_g128 = K / 128, n_g256 = K / 256;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);

    for (uint32_t q = q0; q < q1; q++) {
        uint32_t r = q * 4;
        if (r >= r_end) break;
        const uint8_t *wp = S.cpu_head_w4 + (size_t)q * n_g256 * 528;

        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0), vf0_4 = vdupq_n_f32(0), vf0_5 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0), vf1_4 = vdupq_n_f32(0), vf1_5 = vdupq_n_f32(0);

        for (int g2 = 0; g2 < n_g256; g2++) {
            const uint8_t *p = wp + (size_t)g2 * 528;
            __builtin_prefetch(p + 528, 0, 0);
            __builtin_prefetch(p + 656, 0, 0);
            __builtin_prefetch(p + 784, 0, 0);
            __builtin_prefetch(p + 912, 0, 0);

            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 512));
            float32x4_t s_a = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t s_b = vcvt_f32_f16(vget_high_f16(vs16));

            for (int gh = 0; gh < 2; gh++) {
                __asm__ volatile("" : "+r"(gh));
                int g = g2 * 2 + gh;
                float32x4_t sc4 = (gh == 0) ? s_a : s_b;
                float32x4_t vw0 = vzip1q_f32(sc4, sc4);
                float32x4_t vw1 = vzip2q_f32(sc4, sc4);
                const uint8_t *ph = p + gh * 256;
                int b_base = g * 4;

                if (MPAIRS <= 4) {
                    // Cross-column activation-reuse fused N=4 microkernel:
                    // Loads every activation vector ONCE across BOTH column pairs [0,1] and [2,3] (24/32 NEON regs -> 0 spills)!
                    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                    int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                    for (int sub = 0; sub < 2; sub++) {
                        __asm__ volatile("" : "+r"(sub));
                        const uint8_t *pb0 = ph + sub * 128;
                        const uint8_t *pb1 = pb0 + 64;
                        int be = b_base + sub * 2;
                        const int8_t *x0 = S.cpu_head_xq_i8mm + ((size_t)0 * nb + be) * 64;
                        const int8_t *x1 = S.cpu_head_xq_i8mm + ((size_t)1 * nb + be) * 64;
                        const int8_t *x2 = S.cpu_head_xq_i8mm + ((size_t)2 * nb + be) * 64;
                        const int8_t *x3 = S.cpu_head_xq_i8mm + ((size_t)3 * nb + be) * 64;
                        for (int c = 0; c < 4; c++) {
                            uint8x16_t rv0 = vld1q_u8(pb0 + c * 16);
                            uint8x16_t rv1 = vld1q_u8(pb1 + c * 16);
                            uint8x16_t ul0 = vandq_u8(rv0, vmask);
                            uint8x16_t ul1 = vandq_u8(rv1, vmask);
                            int8x16_t xv = vld1q_s8(x0 + c * 16);
                            a0 = vusmmlaq_s32(a0, ul0, xv); b0 = vusmmlaq_s32(b0, ul1, xv);
                            if (MPAIRS >= 2) { xv = vld1q_s8(x1 + c * 16); a1 = vusmmlaq_s32(a1, ul0, xv); b1 = vusmmlaq_s32(b1, ul1, xv); }
                            if (MPAIRS >= 3) { xv = vld1q_s8(x2 + c * 16); a2 = vusmmlaq_s32(a2, ul0, xv); b2 = vusmmlaq_s32(b2, ul1, xv); }
                            if (MPAIRS >= 4) { xv = vld1q_s8(x3 + c * 16); a3 = vusmmlaq_s32(a3, ul0, xv); b3 = vusmmlaq_s32(b3, ul1, xv); }
                            uint8x16_t uh0 = vshrq_n_u8(rv0, 4);
                            uint8x16_t uh1 = vshrq_n_u8(rv1, 4);
                            xv = vld1q_s8(x0 + 64 + c * 16);
                            a0 = vusmmlaq_s32(a0, uh0, xv); b0 = vusmmlaq_s32(b0, uh1, xv);
                            if (MPAIRS >= 2) { xv = vld1q_s8(x1 + 64 + c * 16); a1 = vusmmlaq_s32(a1, uh0, xv); b1 = vusmmlaq_s32(b1, uh1, xv); }
                            if (MPAIRS >= 3) { xv = vld1q_s8(x2 + 64 + c * 16); a2 = vusmmlaq_s32(a2, uh0, xv); b2 = vusmmlaq_s32(b2, uh1, xv); }
                            if (MPAIRS >= 4) { xv = vld1q_s8(x3 + 64 + c * 16); a3 = vusmmlaq_s32(a3, uh0, xv); b3 = vusmmlaq_s32(b3, uh1, xv); }
                        }
                    }
                    #define H_FUSED_SC(I, A, B, VF0, VF1) do { \
                        float32x4_t xsm = vld1q_f32(S.cpu_head_xsum_us + ((size_t)(I) * n_g128 + g) * 4); \
                        float32x4_t xsc = vld1q_f32(S.cpu_head_xs_us   + ((size_t)(I) * n_g128 + g) * 4); \
                        (VF0) = vfmaq_f32((VF0), vfmaq_f32(xsm, vcvtq_f32_s32((A)), xsc), vw0); \
                        (VF1) = vfmaq_f32((VF1), vfmaq_f32(xsm, vcvtq_f32_s32((B)), xsc), vw1); \
                    } while (0)
                    H_FUSED_SC(0, a0, b0, vf0_0, vf1_0);
                    if (MPAIRS >= 2) H_FUSED_SC(1, a1, b1, vf0_1, vf1_1);
                    if (MPAIRS >= 3) H_FUSED_SC(2, a2, b2, vf0_2, vf1_2);
                    if (MPAIRS >= 4) H_FUSED_SC(3, a3, b3, vf0_3, vf1_3);
                    #undef H_FUSED_SC
                } else {
                    #define H_USM_PAIR(VF0, VF1, VF2, VF3, VF4, VF5, POFF, VW) do { \
                        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0), a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0); \
                        for (int sub = 0; sub < 2; sub++) { \
                            __asm__ volatile("" : "+r"(sub)); \
                            const uint8_t *pb = ph + sub * 128 + (POFF); \
                            int be = b_base + sub * 2; \
                            const int8_t *x0 = S.cpu_head_xq_i8mm + ((size_t)0 * nb + be) * 64; \
                            const int8_t *x1 = S.cpu_head_xq_i8mm + ((size_t)1 * nb + be) * 64; \
                            const int8_t *x2 = S.cpu_head_xq_i8mm + ((size_t)2 * nb + be) * 64; \
                            const int8_t *x3 = S.cpu_head_xq_i8mm + ((size_t)3 * nb + be) * 64; \
                            const int8_t *x4 = S.cpu_head_xq_i8mm + ((size_t)4 * nb + be) * 64; \
                            const int8_t *x5 = S.cpu_head_xq_i8mm + ((size_t)5 * nb + be) * 64; \
                            for (int c = 0; c < 4; c++) { \
                                uint8x16_t rv = vld1q_u8(pb + c * 16); \
                                uint8x16_t ul = vandq_u8(rv, vmask); \
                                a0 = vusmmlaq_s32(a0, ul, vld1q_s8(x0 + c * 16)); \
                                a1 = vusmmlaq_s32(a1, ul, vld1q_s8(x1 + c * 16)); \
                                a2 = vusmmlaq_s32(a2, ul, vld1q_s8(x2 + c * 16)); \
                                a3 = vusmmlaq_s32(a3, ul, vld1q_s8(x3 + c * 16)); \
                                if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, ul, vld1q_s8(x4 + c * 16)); \
                                if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, ul, vld1q_s8(x5 + c * 16)); \
                                uint8x16_t uh = vshrq_n_u8(rv, 4); \
                                a0 = vusmmlaq_s32(a0, uh, vld1q_s8(x0 + 64 + c * 16)); \
                                a1 = vusmmlaq_s32(a1, uh, vld1q_s8(x1 + 64 + c * 16)); \
                                a2 = vusmmlaq_s32(a2, uh, vld1q_s8(x2 + 64 + c * 16)); \
                                a3 = vusmmlaq_s32(a3, uh, vld1q_s8(x3 + 64 + c * 16)); \
                                if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, uh, vld1q_s8(x4 + 64 + c * 16)); \
                                if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, uh, vld1q_s8(x5 + 64 + c * 16)); \
                            } \
                        } \
                        VF0 = vfmaq_f32(VF0, vfmaq_f32(vld1q_f32(S.cpu_head_xsum_us + ((size_t)0 * n_g128 + g) * 4), vcvtq_f32_s32(a0), vld1q_f32(S.cpu_head_xs_us + ((size_t)0 * n_g128 + g) * 4)), (VW)); \
                        VF1 = vfmaq_f32(VF1, vfmaq_f32(vld1q_f32(S.cpu_head_xsum_us + ((size_t)1 * n_g128 + g) * 4), vcvtq_f32_s32(a1), vld1q_f32(S.cpu_head_xs_us + ((size_t)1 * n_g128 + g) * 4)), (VW)); \
                        VF2 = vfmaq_f32(VF2, vfmaq_f32(vld1q_f32(S.cpu_head_xsum_us + ((size_t)2 * n_g128 + g) * 4), vcvtq_f32_s32(a2), vld1q_f32(S.cpu_head_xs_us + ((size_t)2 * n_g128 + g) * 4)), (VW)); \
                        VF3 = vfmaq_f32(VF3, vfmaq_f32(vld1q_f32(S.cpu_head_xsum_us + ((size_t)3 * n_g128 + g) * 4), vcvtq_f32_s32(a3), vld1q_f32(S.cpu_head_xs_us + ((size_t)3 * n_g128 + g) * 4)), (VW)); \
                        if (MPAIRS >= 5) VF4 = vfmaq_f32(VF4, vfmaq_f32(vld1q_f32(S.cpu_head_xsum_us + ((size_t)4 * n_g128 + g) * 4), vcvtq_f32_s32(a4), vld1q_f32(S.cpu_head_xs_us + ((size_t)4 * n_g128 + g) * 4)), (VW)); \
                        if (MPAIRS >= 6) VF5 = vfmaq_f32(VF5, vfmaq_f32(vld1q_f32(S.cpu_head_xsum_us + ((size_t)5 * n_g128 + g) * 4), vcvtq_f32_s32(a5), vld1q_f32(S.cpu_head_xs_us + ((size_t)5 * n_g128 + g) * 4)), (VW)); \
                    } while (0)
                    H_USM_PAIR(vf0_0, vf0_1, vf0_2, vf0_3, vf0_4, vf0_5,  0, vw0);
                    H_USM_PAIR(vf1_0, vf1_1, vf1_2, vf1_3, vf1_4, vf1_5, 64, vw1);
                    #undef H_USM_PAIR
                }
            }
        }

        int32_t id0 = (int32_t)(S.cpu_buf_off + r);
        // usmmla lane layout: vf0 = {w0.m0, w0.m1, w1.m0, w1.m1}, vf1 = {w2.m0, w2.m1, w3.m0, w3.m1}
        #define UPD_HEAD_MP(VF0, VF1, MP) do { \
            float v0[4], v1[4]; \
            vst1q_f32(v0, (VF0)); vst1q_f32(v1, (VF1)); \
            int m0 = (MP) * 2, m1 = m0 + 1; \
            if (v0[0] > w->head_val[m0]) { w->head_val[m0] = v0[0]; w->head_id[m0] = id0 + 0; } \
            if (r + 1 < r_end && v0[2] > w->head_val[m0]) { w->head_val[m0] = v0[2]; w->head_id[m0] = id0 + 1; } \
            if (r + 2 < r_end && v1[0] > w->head_val[m0]) { w->head_val[m0] = v1[0]; w->head_id[m0] = id0 + 2; } \
            if (r + 3 < r_end && v1[2] > w->head_val[m0]) { w->head_val[m0] = v1[2]; w->head_id[m0] = id0 + 3; } \
            if (m1 < M) { \
                if (v0[1] > w->head_val[m1]) { w->head_val[m1] = v0[1]; w->head_id[m1] = id0 + 0; } \
                if (r + 1 < r_end && v0[3] > w->head_val[m1]) { w->head_val[m1] = v0[3]; w->head_id[m1] = id0 + 1; } \
                if (r + 2 < r_end && v1[1] > w->head_val[m1]) { w->head_val[m1] = v1[1]; w->head_id[m1] = id0 + 2; } \
                if (r + 3 < r_end && v1[3] > w->head_val[m1]) { w->head_val[m1] = v1[3]; w->head_id[m1] = id0 + 3; } \
            } \
        } while (0)
        UPD_HEAD_MP(vf0_0, vf1_0, 0);
        if (MPAIRS >= 2) UPD_HEAD_MP(vf0_1, vf1_1, 1);
        if (MPAIRS >= 3) UPD_HEAD_MP(vf0_2, vf1_2, 2);
        if (MPAIRS >= 4) UPD_HEAD_MP(vf0_3, vf1_3, 3);
        if (MPAIRS >= 5) UPD_HEAD_MP(vf0_4, vf1_4, 4);
        if (MPAIRS >= 6) UPD_HEAD_MP(vf0_5, vf1_5, 5);
        #undef UPD_HEAD_MP
    }
}

static __attribute__((noinline)) void head_q4_m1(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(w, q0, q1, r_end, K, M, 1); }
static __attribute__((noinline)) void head_q4_m2(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(w, q0, q1, r_end, K, M, 2); }
static __attribute__((noinline)) void head_q4_m3(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(w, q0, q1, r_end, K, M, 3); }
static __attribute__((noinline)) void head_q4_m4(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(w, q0, q1, r_end, K, M, 4); }
static __attribute__((noinline)) void head_q4_m5(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(w, q0, q1, r_end, K, M, 5); }
static __attribute__((noinline)) void head_q4_m6(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(w, q0, q1, r_end, K, M, 6); }

// Zero-spill per-32 affine (w = a*u + b, exact Unsloth Q4_K / NPU q4m!) ARMv9.2 USMMLA LM head kernel
static inline __attribute__((always_inline)) void head_q4_g32_T(
    WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M, const int MPAIRS
) {
    int nb = K / 32, n_b2 = K / 64;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);

    for (uint32_t q = q0; q < q1; q++) {
        uint32_t r = q * 4;
        if (r >= r_end) break;
        const uint8_t *wp = S.cpu_head_w4 + (size_t)q * n_b2 * 160;

        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0), vf0_4 = vdupq_n_f32(0), vf0_5 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0), vf1_4 = vdupq_n_f32(0), vf1_5 = vdupq_n_f32(0);

        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160;
            __builtin_prefetch(p + 320, 0, 0);
            __builtin_prefetch(p + 448, 0, 0);

            if (MPAIRS <= 4) {
                // 0-spill Cross-Column Activation-Reuse Q4_g32 USMMLA (Iter 181: speeds up RCO-v5 LM head!)
                for (int hi = 0; hi < 2; hi++) {
                    __asm__ volatile("" : "+r"(hi));
                    int blk = b2 * 2 + hi;
                    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                    int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2v = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                    const int8_t *x0 = S.cpu_head_xq_i8mm + ((size_t)0 * nb + blk) * 64;
                    const int8_t *x1 = S.cpu_head_xq_i8mm + ((size_t)1 * nb + blk) * 64;
                    const int8_t *x2 = S.cpu_head_xq_i8mm + ((size_t)2 * nb + blk) * 64;
                    const int8_t *x3 = S.cpu_head_xq_i8mm + ((size_t)3 * nb + blk) * 64;
                    for (int c = 0; c < 4; c++) {
                        uint8x16_t rv0 = vld1q_u8(p +  0 + c * 16);
                        uint8x16_t rv1 = vld1q_u8(p + 64 + c * 16);
                        uint8x16_t u0 = hi ? vshrq_n_u8(rv0, 4) : vandq_u8(rv0, vmask);
                        uint8x16_t u1 = hi ? vshrq_n_u8(rv1, 4) : vandq_u8(rv1, vmask);
                        int8x16_t xv = vld1q_s8(x0 + c * 16);
                        a0 = vusmmlaq_s32(a0, u0, xv); b0 = vusmmlaq_s32(b0, u1, xv);
                        if (MPAIRS >= 2) { xv = vld1q_s8(x1 + c * 16); a1 = vusmmlaq_s32(a1, u0, xv); b1 = vusmmlaq_s32(b1, u1, xv); }
                        if (MPAIRS >= 3) { xv = vld1q_s8(x2 + c * 16); a2 = vusmmlaq_s32(a2, u0, xv); b2v = vusmmlaq_s32(b2v, u1, xv); }
                        if (MPAIRS >= 4) { xv = vld1q_s8(x3 + c * 16); a3 = vusmmlaq_s32(a3, u0, xv); b3 = vusmmlaq_s32(b3, u1, xv); }
                    }
                    float32x4_t av = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 128 + hi * 8)));
                    float32x4_t bv = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 144 + hi * 8)));
                    float32x4_t va0 = vzip1q_f32(av, av), vb0 = vzip1q_f32(bv, bv);
                    float32x4_t va1 = vzip2q_f32(av, av), vb1 = vzip2q_f32(bv, bv);
                    #define HG32_SC(I, A, B, VF0, VF1) do { \
                        float32x4_t xsc = vld1q_f32(S.cpu_head_xs_us   + ((size_t)(I) * nb + blk) * 4); \
                        float32x4_t xsm = vld1q_f32(S.cpu_head_xsum_us + ((size_t)(I) * nb + blk) * 4); \
                        (VF0) = vfmaq_f32((VF0), vcvtq_f32_s32((A)), vmulq_f32(va0, xsc)); \
                        (VF0) = vfmaq_f32((VF0), vb0, xsm); \
                        (VF1) = vfmaq_f32((VF1), vcvtq_f32_s32((B)), vmulq_f32(va1, xsc)); \
                        (VF1) = vfmaq_f32((VF1), vb1, xsm); \
                    } while (0)
                    HG32_SC(0, a0, b0, vf0_0, vf1_0);
                    if (MPAIRS >= 2) HG32_SC(1, a1, b1, vf0_1, vf1_1);
                    if (MPAIRS >= 3) HG32_SC(2, a2, b2v, vf0_2, vf1_2);
                    if (MPAIRS >= 4) HG32_SC(3, a3, b3, vf0_3, vf1_3);
                    #undef HG32_SC
                }
            } else {
                for (int hi = 0; hi < 2; hi++) {
                    __asm__ volatile("" : "+r"(hi));
                    int blk = b2 * 2 + hi;
                    float32x4_t av = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 128 + hi * 8)));
                    float32x4_t bv = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 144 + hi * 8)));
                    float32x4_t va0 = vzip1q_f32(av, av), vb0 = vzip1q_f32(bv, bv);
                    float32x4_t va1 = vzip2q_f32(av, av), vb1 = vzip2q_f32(bv, bv);
                    #define HG32_PAIR_HI(VF0, VF1, VF2, VF3, VF4, VF5, PB, VA, VB) do { \
                        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0), a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0); \
                        const int8_t *x0 = S.cpu_head_xq_i8mm + ((size_t)0 * nb + blk) * 64; \
                        const int8_t *x1 = S.cpu_head_xq_i8mm + ((size_t)1 * nb + blk) * 64; \
                        const int8_t *x2 = S.cpu_head_xq_i8mm + ((size_t)2 * nb + blk) * 64; \
                        const int8_t *x3 = S.cpu_head_xq_i8mm + ((size_t)3 * nb + blk) * 64; \
                        const int8_t *x4 = S.cpu_head_xq_i8mm + ((size_t)4 * nb + blk) * 64; \
                        const int8_t *x5 = S.cpu_head_xq_i8mm + ((size_t)5 * nb + blk) * 64; \
                        for (int c = 0; c < 4; c++) { \
                            uint8x16_t rv = vld1q_u8((PB) + c * 16); \
                            uint8x16_t uv = hi ? vshrq_n_u8(rv, 4) : vandq_u8(rv, vmask); \
                            a0 = vusmmlaq_s32(a0, uv, vld1q_s8(x0 + c * 16)); \
                            a1 = vusmmlaq_s32(a1, uv, vld1q_s8(x1 + c * 16)); \
                            a2 = vusmmlaq_s32(a2, uv, vld1q_s8(x2 + c * 16)); \
                            a3 = vusmmlaq_s32(a3, uv, vld1q_s8(x3 + c * 16)); \
                            if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, uv, vld1q_s8(x4 + c * 16)); \
                            if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, uv, vld1q_s8(x5 + c * 16)); \
                        } \
                        VF0 = vfmaq_f32(VF0, vcvtq_f32_s32(a0), vmulq_f32((VA), vld1q_f32(S.cpu_head_xs_us + ((size_t)0 * nb + blk) * 4))); \
                        VF0 = vfmaq_f32(VF0, (VB), vld1q_f32(S.cpu_head_xsum_us + ((size_t)0 * nb + blk) * 4)); \
                        VF1 = vfmaq_f32(VF1, vcvtq_f32_s32(a1), vmulq_f32((VA), vld1q_f32(S.cpu_head_xs_us + ((size_t)1 * nb + blk) * 4))); \
                        VF1 = vfmaq_f32(VF1, (VB), vld1q_f32(S.cpu_head_xsum_us + ((size_t)1 * nb + blk) * 4)); \
                        VF2 = vfmaq_f32(VF2, vcvtq_f32_s32(a2), vmulq_f32((VA), vld1q_f32(S.cpu_head_xs_us + ((size_t)2 * nb + blk) * 4))); \
                        VF2 = vfmaq_f32(VF2, (VB), vld1q_f32(S.cpu_head_xsum_us + ((size_t)2 * nb + blk) * 4)); \
                        VF3 = vfmaq_f32(VF3, vcvtq_f32_s32(a3), vmulq_f32((VA), vld1q_f32(S.cpu_head_xs_us + ((size_t)3 * nb + blk) * 4))); \
                        VF3 = vfmaq_f32(VF3, (VB), vld1q_f32(S.cpu_head_xsum_us + ((size_t)3 * nb + blk) * 4)); \
                        if (MPAIRS >= 5) { \
                            VF4 = vfmaq_f32(VF4, vcvtq_f32_s32(a4), vmulq_f32((VA), vld1q_f32(S.cpu_head_xs_us + ((size_t)4 * nb + blk) * 4))); \
                            VF4 = vfmaq_f32(VF4, (VB), vld1q_f32(S.cpu_head_xsum_us + ((size_t)4 * nb + blk) * 4)); \
                        } \
                        if (MPAIRS >= 6) { \
                            VF5 = vfmaq_f32(VF5, vcvtq_f32_s32(a5), vmulq_f32((VA), vld1q_f32(S.cpu_head_xs_us + ((size_t)5 * nb + blk) * 4))); \
                            VF5 = vfmaq_f32(VF5, (VB), vld1q_f32(S.cpu_head_xsum_us + ((size_t)5 * nb + blk) * 4)); \
                        } \
                    } while (0)
                    HG32_PAIR_HI(vf0_0, vf0_1, vf0_2, vf0_3, vf0_4, vf0_5, p +  0, va0, vb0);
                    HG32_PAIR_HI(vf1_0, vf1_1, vf1_2, vf1_3, vf1_4, vf1_5, p + 64, va1, vb1);
                    #undef HG32_PAIR_HI
                }
            }
        }

        int32_t id0 = (int32_t)(S.cpu_buf_off + r);
        #define UPD_HEAD_MP(VF0, VF1, MP) do { \
            float v0[4], v1[4]; \
            vst1q_f32(v0, (VF0)); vst1q_f32(v1, (VF1)); \
            int m0 = (MP) * 2, m1 = m0 + 1; \
            if (v0[0] > w->head_val[m0]) { w->head_val[m0] = v0[0]; w->head_id[m0] = id0 + 0; } \
            if (r + 1 < r_end && v0[2] > w->head_val[m0]) { w->head_val[m0] = v0[2]; w->head_id[m0] = id0 + 1; } \
            if (r + 2 < r_end && v1[0] > w->head_val[m0]) { w->head_val[m0] = v1[0]; w->head_id[m0] = id0 + 2; } \
            if (r + 3 < r_end && v1[2] > w->head_val[m0]) { w->head_val[m0] = v1[2]; w->head_id[m0] = id0 + 3; } \
            if (m1 < M) { \
                if (v0[1] > w->head_val[m1]) { w->head_val[m1] = v0[1]; w->head_id[m1] = id0 + 0; } \
                if (r + 1 < r_end && v0[3] > w->head_val[m1]) { w->head_val[m1] = v0[3]; w->head_id[m1] = id0 + 1; } \
                if (r + 2 < r_end && v1[1] > w->head_val[m1]) { w->head_val[m1] = v1[1]; w->head_id[m1] = id0 + 2; } \
                if (r + 3 < r_end && v1[3] > w->head_val[m1]) { w->head_val[m1] = v1[3]; w->head_id[m1] = id0 + 3; } \
            } \
        } while (0)
        UPD_HEAD_MP(vf0_0, vf1_0, 0);
        if (MPAIRS >= 2) UPD_HEAD_MP(vf0_1, vf1_1, 1);
        if (MPAIRS >= 3) UPD_HEAD_MP(vf0_2, vf1_2, 2);
        if (MPAIRS >= 4) UPD_HEAD_MP(vf0_3, vf1_3, 3);
        if (MPAIRS >= 5) UPD_HEAD_MP(vf0_4, vf1_4, 4);
        if (MPAIRS >= 6) UPD_HEAD_MP(vf0_5, vf1_5, 5);
        #undef UPD_HEAD_MP
    }
}

static __attribute__((noinline)) void head_q4_g32_m1(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(w, q0, q1, r_end, K, M, 1); }
static __attribute__((noinline)) void head_q4_g32_m2(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(w, q0, q1, r_end, K, M, 2); }
static __attribute__((noinline)) void head_q4_g32_m3(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(w, q0, q1, r_end, K, M, 3); }
static __attribute__((noinline)) void head_q4_g32_m4(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(w, q0, q1, r_end, K, M, 4); }
static __attribute__((noinline)) void head_q4_g32_m5(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(w, q0, q1, r_end, K, M, 5); }
static __attribute__((noinline)) void head_q4_g32_m6(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(w, q0, q1, r_end, K, M, 6); }

static inline void head_run_quads_range(WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int nb, int M) {
    if (q0 >= q1 || q0 * 4 >= r_end) return;
    int mpairs = (M + 1) / 2;
    if (S.cpu_head_fmt == 2) {
        if (mpairs == 6)      head_q4_g32_m6(w, q0, q1, r_end, K, M);
        else if (mpairs == 5) head_q4_g32_m5(w, q0, q1, r_end, K, M);
        else if (mpairs == 4) head_q4_g32_m4(w, q0, q1, r_end, K, M);
        else if (mpairs == 2) head_q4_g32_m2(w, q0, q1, r_end, K, M);
        else if (mpairs == 1) head_q4_g32_m1(w, q0, q1, r_end, K, M);
        else                  head_q4_g32_m3(w, q0, q1, r_end, K, M);
    } else if (S.cpu_head_fmt == 1) {
        if (mpairs == 6)      head_q4_m6(w, q0, q1, r_end, K, M);
        else if (mpairs == 5) head_q4_m5(w, q0, q1, r_end, K, M);
        else if (mpairs == 4) head_q4_m4(w, q0, q1, r_end, K, M);
        else if (mpairs == 2) head_q4_m2(w, q0, q1, r_end, K, M);
        else if (mpairs == 1) head_q4_m1(w, q0, q1, r_end, K, M);
        else                  head_q4_m3(w, q0, q1, r_end, K, M);
    } else {
        if (mpairs == 6)      head_i8mm4_T(w, q0, q1, r_end, nb, M, 6);
        else if (mpairs == 5) head_i8mm4_T(w, q0, q1, r_end, nb, M, 5);
        else if (mpairs == 4) head_i8mm4_T(w, q0, q1, r_end, nb, M, 4);
        else if (mpairs == 2) head_i8mm4_T(w, q0, q1, r_end, nb, M, 2);
        else if (mpairs == 1) head_i8mm4_T(w, q0, q1, r_end, nb, M, 1);
        else                  head_i8mm4_T(w, q0, q1, r_end, nb, M, 3);
    }
}

static inline void head_run_q8_m1_range(WorkerState *w, uint32_t r0, uint32_t r1, int K, int nb) {
    const int8_t *xr = S.cpu_head_xq_flat;
    const float *xsr = S.cpu_head_xs;
    float bv = w->head_val[0]; int32_t bi = w->head_id[0];
    for (uint32_t r = r0; r < r1; r++) {
        const int8_t *wr = S.cpu_head_wq_flat + (size_t)r * K;
        const __fp16 *sr = S.cpu_head_ws + (size_t)r * nb;
        __builtin_prefetch(wr + K, 0, 0);
        float32x4_t vacc = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b += 4) {
            int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + (b+0)*32), vld1q_s8(xr + (b+0)*32)), vld1q_s8(wr + (b+0)*32 + 16), vld1q_s8(xr + (b+0)*32 + 16));
            int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + (b+1)*32), vld1q_s8(xr + (b+1)*32)), vld1q_s8(wr + (b+1)*32 + 16), vld1q_s8(xr + (b+1)*32 + 16));
            int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + (b+2)*32), vld1q_s8(xr + (b+2)*32)), vld1q_s8(wr + (b+2)*32 + 16), vld1q_s8(xr + (b+2)*32 + 16));
            int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + (b+3)*32), vld1q_s8(xr + (b+3)*32)), vld1q_s8(wr + (b+3)*32 + 16), vld1q_s8(xr + (b+3)*32 + 16));
            int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            float32x4_t ws4 = vcvt_f32_f16(vld1_f16(sr + b));
            float32x4_t xs4 = vld1q_f32(xsr + b);
            vacc = vfmaq_f32(vacc, vcvtq_f32_s32(sum4), vmulq_f32(ws4, xs4));
        }
        float acc = vaddvq_f32(vacc);
        if (acc > bv) { bv = acc; bi = (int32_t)(S.cpu_buf_off + r); }
    }
    w->head_val[0] = bv; w->head_id[0] = bi;
}

static void worker_run_head(WorkerState *w, int is_a520) {
    int M = S.head_cur_M;
    const TriPiHeadSplit *sp = &S.splits[M];
    for (int m = 0; m < M; m++) { w->head_val[m] = -3.4e38f; w->head_id[m] = -1; }
    if (!S.use_cpu_head || sp->cpu_N == 0) return;

    uint32_t local_off = sp->cpu_row_off - S.cpu_buf_off;
    uint32_t total_N   = sp->cpu_N;
    uint32_t r_end     = local_off + total_N;
    int K = S.head_K, nb = S.head_nb;

    if (S.a520_head_mode != 0) {
        // Lock-free atomic work-stealing across 7x A720 (+ 4x A520 when mode==1): zero straggling!
        if (S.cpu_head_fmt == 0 && M == 1) {
            const uint32_t RCHUNK = 256;
            while (1) {
                uint32_t r0 = __atomic_fetch_add(&S.head_next_q, RCHUNK, __ATOMIC_RELAXED);
                if (r0 >= r_end) break;
                uint32_t r1 = (r0 + RCHUNK < r_end) ? (r0 + RCHUNK) : r_end;
                head_run_q8_m1_range(w, r0, r1, K, nb);
                if (is_a520) __atomic_fetch_add(&S.head_a520_quads, (r1 - r0) / 4, __ATOMIC_RELAXED);
                else         __atomic_fetch_add(&S.head_a720_quads, (r1 - r0) / 4, __ATOMIC_RELAXED);
            }
            return;
        }
        uint32_t q_base = local_off / 4;
        uint32_t q_end  = q_base + (total_N + 3) / 4;
        const uint32_t QCHUNK = 64; // 256 vocab rows (~20us on A720, ~60us on A520)
        while (1) {
            uint32_t q0 = __atomic_fetch_add(&S.head_next_q, QCHUNK, __ATOMIC_RELAXED);
            if (q0 >= q_end) break;
            uint32_t q1 = (q0 + QCHUNK < q_end) ? (q0 + QCHUNK) : q_end;
            head_run_quads_range(w, q0, q1, r_end, K, nb, M);
            if (is_a520) __atomic_fetch_add(&S.head_a520_quads, q1 - q0, __ATOMIC_RELAXED);
            else         __atomic_fetch_add(&S.head_a720_quads, q1 - q0, __ATOMIC_RELAXED);
        }
        return;
    }

    if (S.cpu_head_fmt == 0 && M == 1) {
        uint32_t r0 = local_off + (uint32_t)(total_N * S.w_pref[w->tid] + 0.5);
        uint32_t r1 = local_off + (uint32_t)(total_N * S.w_pref[w->tid + 1] + 0.5);
        if (r0 >= r_end) return;
        if (r1 > r_end) r1 = r_end;
        head_run_q8_m1_range(w, r0, r1, K, nb);
    } else {
        uint32_t q_base = local_off / 4;
        uint32_t n_quads = (total_N + 3) / 4;
        uint32_t q0 = q_base + (uint32_t)(n_quads * S.w_pref[w->tid] + 0.5);
        uint32_t q1 = q_base + (uint32_t)(n_quads * S.w_pref[w->tid + 1] + 0.5);
        head_run_quads_range(w, q0, q1, r_end, K, nb, M);
    }
}

// =========================================================================
// WORKER KERNEL 2: In-Chain NPU <-> CPU FFN Co-Execution (Q8_0, M=1..8)
// =========================================================================
static inline void chain_quant_g128_rb_fast(
    const __fp16 *am_rb, int rb, int g, int n_g128, int K, int nb, int do_gpu,
    int8_t *xq_i8mm, float *xs_us, float *xsum_us, int8_t *gpu_xq, float *gpu_xs
) {
    int mp_base = rb * 6;
    float16x8_t mx01[3] = { vdupq_n_f16(0), vdupq_n_f16(0), vdupq_n_f16(0) };
    float16x8_t mx23[3] = { vdupq_n_f16(0), vdupq_n_f16(0), vdupq_n_f16(0) };
    for (int q = 0; q < 32; q++) {
        const __fp16 *pq = am_rb + (size_t)q * 48;
        mx01[0] = vmaxq_f16(mx01[0], vabsq_f16(vld1q_f16(pq +  0)));
        mx23[0] = vmaxq_f16(mx23[0], vabsq_f16(vld1q_f16(pq +  8)));
        mx01[1] = vmaxq_f16(mx01[1], vabsq_f16(vld1q_f16(pq + 16)));
        mx23[1] = vmaxq_f16(mx23[1], vabsq_f16(vld1q_f16(pq + 24)));
        mx01[2] = vmaxq_f16(mx01[2], vabsq_f16(vld1q_f16(pq + 32)));
        mx23[2] = vmaxq_f16(mx23[2], vabsq_f16(vld1q_f16(pq + 40)));
    }
    for (int rq = 0; rq < 3; rq++) {
        float scs[4];
        scs[0] = vmaxvq_f32(vcvt_f32_f16(vget_low_f16(mx01[rq])))  / 127.0f;
        scs[1] = vmaxvq_f32(vcvt_f32_f16(vget_high_f16(mx01[rq]))) / 127.0f;
        scs[2] = vmaxvq_f32(vcvt_f32_f16(vget_low_f16(mx23[rq])))  / 127.0f;
        scs[3] = vmaxvq_f32(vcvt_f32_f16(vget_high_f16(mx23[rq]))) / 127.0f;
        for (int pair = 0; pair < 2; pair++) {
            float sc0 = scs[pair * 2], sc1 = scs[pair * 2 + 1];
            float32x4_t vi0 = vdupq_n_f32(sc0 > 0.0f ? (1.0f / sc0) : 0.0f);
            float32x4_t vi1 = vdupq_n_f32(sc1 > 0.0f ? (1.0f / sc1) : 0.0f);
            int mp_g = mp_base + rq * 2 + pair;
            int m0_g = rb * 12 + rq * 4 + pair * 2;
            int8_t *gx0 = do_gpu ? (gpu_xq + (size_t)m0_g * K + (size_t)g * 128) : NULL;
            int8_t *gx1 = do_gpu ? (gpu_xq + (size_t)(m0_g + 1) * K + (size_t)g * 128) : NULL;
            int32_t s0 = 0, s1 = 0;
            const __fp16 *pr_base = am_rb + (size_t)rq * 16 + pair * 8;
            for (int sb = 0; sb < 4; sb++) {
                int b = g * 4 + sb;
                int8_t *dst = xq_i8mm + ((size_t)mp_g * nb + b) * 64;
                for (int c = 0; c < 4; c++) {
                    int q0 = sb * 8 + c * 2;
                    const __fp16 *pa = pr_base + (size_t)q0 * 48;
                    float16x8_t ha = vld1q_f16(pa), hb = vld1q_f16(pa + 48);
                    int32x4_t i0a = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(ha)), vi0));
                    int32x4_t i0b = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(hb)), vi0));
                    int8x8_t q_0 = vqmovn_s16(vcombine_s16(vqmovn_s32(i0a), vqmovn_s32(i0b)));
                    int32x4_t i1a = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(ha)), vi1));
                    int32x4_t i1b = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(hb)), vi1));
                    int8x8_t q_1 = vqmovn_s16(vcombine_s16(vqmovn_s32(i1a), vqmovn_s32(i1b)));
                    vst1q_s8(dst + c * 16, vcombine_s8(q_0, q_1));
                    s0 += vaddlv_s8(q_0);
                    s1 += vaddlv_s8(q_1);
                    if (do_gpu) {
                        vst1_s8(gx0 + sb * 32 + c * 8, q_0);
                        vst1_s8(gx1 + sb * 32 + c * 8, q_1);
                    }
                }
            }
            float sum0 = (float)s0 * sc0, sum1 = (float)s1 * sc1;
            float *xu = xs_us + ((size_t)mp_g * n_g128 + g) * 4;
            xu[0] = sc0; xu[1] = sc1; xu[2] = sc0; xu[3] = sc1;
            float *xsm = xsum_us + ((size_t)mp_g * n_g128 + g) * 4;
            xsm[0] = -8.0f * sum0; xsm[1] = -8.0f * sum1; xsm[2] = -8.0f * sum0; xsm[3] = -8.0f * sum1;
            if (do_gpu) {
                float *gxs0 = gpu_xs + ((size_t)m0_g * n_g128 + g) * 2;
                gxs0[0] = sc0; gxs0[1] = -8.0f * sum0;
                float *gxs1 = gpu_xs + ((size_t)(m0_g + 1) * n_g128 + g) * 2;
                gxs1[0] = sc1; gxs1[1] = -8.0f * sum1;
            }
        }
    }
}

static inline void chain_prep_a_g128_one(const TriPiChainStep *st, int g, int nrb, int n_g128, int K, int nb) {
    size_t sl_bytes = (size_t)nrb * 3072;
    const uint8_t *src = (const uint8_t *)st->a_mir + (size_t)g * sl_bytes;
    tripi_inval((void *)src, sl_bytes);
    uint16_t local_a[6144] __attribute__((aligned(64)));
    uint8_t *dst_u8 = (uint8_t *)local_a;
    for (size_t off = 0; off < sl_bytes; off += 64) {
        uint8x16_t v0 = vld1q_u8(src + off +  0), v1 = vld1q_u8(src + off + 16);
        uint8x16_t v2 = vld1q_u8(src + off + 32), v3 = vld1q_u8(src + off + 48);
        vst1q_u8(dst_u8 + off +  0, v0); vst1q_u8(dst_u8 + off + 16, v1);
        vst1q_u8(dst_u8 + off + 32, v2); vst1q_u8(dst_u8 + off + 48, v3);
    }
    int do_gpu = (st->gpu_N > 0 && S.use_gpu_chain);
    for (int rb = 0; rb < nrb; rb++) {
        const __fp16 *am_rb = (const __fp16 *)local_a + (size_t)rb * 1536;
        chain_quant_g128_rb_fast(
            am_rb, rb, g, n_g128, K, nb, do_gpu,
            S.chain_xq_i8mm, S.chain_xs_us, S.chain_xsum_us,
            (int8_t *)S.gc_xq.map, (float *)S.gc_xs.map
        );
    }
}

// Unpack compact fp16 A mirror [K/128][32 kq][rt][4 rows][4 k] -> Q8_1 i8mm X
// Uses 64B NEON burst loads from uncached NPU DDR into a cached L1 buffer + NEON fp16->fp32!
static void chain_prep_a(const TriPiChainStep *st, int tid, int nt) {
    int K = st->K, nb = K / 32, M = st->M, rt = st->rt;
    int mpairs = (M + 1) / 2;

    if (M >= 24 && (M % 12) == 0) {
        int nrb = M / 12;
        if (st->fmt == 0) {
            // Q8 (ks=8) full-layout A: [nb = K/32][nrb][8 kq][3 rt][16 halves] (768 B per (b, rb))!
            int b0 = (nb * tid) / nt;
            int b1 = (nb * (tid + 1)) / nt;
            if (b0 >= b1) return;
            size_t blk_bytes = (size_t)nrb * 768;
            size_t byte_off = (size_t)b0 * blk_bytes;
            size_t byte_len = (size_t)(b1 - b0) * blk_bytes;
            const uint8_t *src_base = (const uint8_t *)st->a_mir + byte_off;
            tripi_inval((void *)src_base, byte_len);

            uint16_t local_a[1536] __attribute__((aligned(64))); // 3 KB fits nrb<=4 in L1!
            uint8_t *dst_u8 = (uint8_t *)local_a;
            for (int b = b0; b < b1; b++) {
                const uint8_t *src = src_base + (size_t)(b - b0) * blk_bytes;
                for (size_t off = 0; off < blk_bytes; off += 64) {
                    uint8x16_t v0 = vld1q_u8(src + off +  0), v1 = vld1q_u8(src + off + 16);
                    uint8x16_t v2 = vld1q_u8(src + off + 32), v3 = vld1q_u8(src + off + 48);
                    vst1q_u8(dst_u8 + off +  0, v0); vst1q_u8(dst_u8 + off + 16, v1);
                    vst1q_u8(dst_u8 + off + 32, v2); vst1q_u8(dst_u8 + off + 48, v3);
                }
                for (int rb = 0; rb < nrb; rb++) {
                    const __fp16 *am_rb = (const __fp16 *)local_a + (size_t)rb * 384;
                    int mp_base = rb * 6;
                    float row_f[12][32] __attribute__((aligned(16)));
                    for (int q = 0; q < 8; q++) {
                        for (int rq = 0; rq < 3; rq++) {
                            const __fp16 *p = am_rb + ((size_t)q * 3 + rq) * 16;
                            int rbase = rq * 4;
                            for (int r = 0; r < 4; r++) {
                                vst1q_f32(&row_f[rbase + r][q * 4], vcvt_f32_f16(vld1_f16(p + r * 4)));
                            }
                        }
                    }
                    int8_t row_q[12][32] __attribute__((aligned(16)));
                    for (int m = 0; m < 12; m++) {
                        float32x4_t vmax = vdupq_n_f32(0.0f);
                        for (int j = 0; j < 32; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(&row_f[m][j])));
                        float sc = vmaxvq_f32(vmax) / 127.0f;
                        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                        S.chain_xs[(size_t)(rb * 12 + m) * nb + b] = sc;
                        float32x4_t vinv = vdupq_n_f32(inv);
                        for (int j = 0; j < 32; j += 8) {
                            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 0]), vinv));
                            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 4]), vinv));
                            vst1_s8(&row_q[m][j], vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))));
                        }
                    }
                    for (int mp = 0; mp < 6; mp++) {
                        int mp_g = mp_base + mp;
                        int8_t *dst = S.chain_xq_i8mm + ((size_t)mp_g * nb + b) * 64;
                        const int8_t *x0 = row_q[mp * 2], *x1 = row_q[mp * 2 + 1];
                        for (int c = 0; c < 4; c++) {
                            vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                            vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
                        }
                        float xm0 = S.chain_xs[(size_t)(rb * 12 + mp * 2) * nb + b];
                        float xm1 = S.chain_xs[(size_t)(rb * 12 + mp * 2 + 1) * nb + b];
                        float *xv = S.chain_xs_vec + ((size_t)mp_g * nb + b) * 4;
                        xv[0] = xm0; xv[1] = xm0; xv[2] = xm1; xv[3] = xm1;
                    }
                }
            }
            return;
        }
        // Full-layout A (ks=32: q4t / q4m): [n_g128][nrb][32 kq][3 rt][16 halves] (3072 B per (slice, rb))!
        int n_g128 = K / 128;
        if (S.a520_prep_mode >= 1 && (st->fmt == 1 || st->fmt == 3) && S.fast_prep) {
            while (1) {
                int g = __atomic_fetch_add(&S.chain_prep_next_g, 1, __ATOMIC_RELAXED);
                if (g >= n_g128) break;
                chain_prep_a_g128_one(st, g, nrb, n_g128, K, nb);
            }
            return;
        }
        int g0 = (n_g128 * tid) / nt;
        int g1 = (n_g128 * (tid + 1)) / nt;
        if (g0 >= g1) return;

        size_t sl_bytes = (size_t)nrb * 3072;
        size_t byte_off = (size_t)g0 * sl_bytes;
        size_t byte_len = (size_t)(g1 - g0) * sl_bytes;
        const uint8_t *src_base = (const uint8_t *)st->a_mir + byte_off;
        tripi_inval((void *)src_base, byte_len);

        uint16_t local_a[6144] __attribute__((aligned(64))); // 12 KB fits nrb<=4 (M<=48) in L1!
        uint8_t *dst_u8 = (uint8_t *)local_a;

        for (int g = g0; g < g1; g++) {
            const uint8_t *src = src_base + (size_t)(g - g0) * sl_bytes;
            for (size_t off = 0; off < sl_bytes; off += 64) {
                uint8x16_t v0 = vld1q_u8(src + off +  0), v1 = vld1q_u8(src + off + 16);
                uint8x16_t v2 = vld1q_u8(src + off + 32), v3 = vld1q_u8(src + off + 48);
                vst1q_u8(dst_u8 + off +  0, v0); vst1q_u8(dst_u8 + off + 16, v1);
                vst1q_u8(dst_u8 + off + 32, v2); vst1q_u8(dst_u8 + off + 48, v3);
            }
            for (int rb = 0; rb < nrb; rb++) {
                const __fp16 *am_rb = (const __fp16 *)local_a + (size_t)rb * 1536;
                int mp_base = rb * 6;
                if ((st->fmt == 1 || st->fmt == 3) && S.fast_prep) {
                    int do_gpu = (st->gpu_N > 0 && S.use_gpu_chain);
                    chain_quant_g128_rb_fast(
                        am_rb, rb, g, n_g128, K, nb, do_gpu,
                        S.chain_xq_i8mm, S.chain_xs_us, S.chain_xsum_us,
                        (int8_t *)S.gc_xq.map, (float *)S.gc_xs.map
                    );
                } else if (st->fmt == 1 || st->fmt == 3) {
                    float row_f[12][128] __attribute__((aligned(16)));
                    for (int q = 0; q < 32; q++) {
                        for (int rq = 0; rq < 3; rq++) {
                            const __fp16 *p = am_rb + ((size_t)q * 3 + rq) * 16;
                            int rbase = rq * 4;
                            for (int r = 0; r < 4; r++) {
                                vst1q_f32(&row_f[rbase + r][q * 4], vcvt_f32_f16(vld1_f16(p + r * 4)));
                            }
                        }
                    }
                    int8_t row_q[12][128] __attribute__((aligned(16)));
                    float sc_g[12], sum_g[12];
                    for (int m = 0; m < 12; m++) {
                        float32x4_t vmax = vdupq_n_f32(0.0f);
                        for (int j = 0; j < 128; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(&row_f[m][j])));
                        float sc = vmaxvq_f32(vmax) / 127.0f;
                        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                        sc_g[m] = sc;
                        float32x4_t vinv = vdupq_n_f32(inv);
                        int32_t s_acc = 0;
                        for (int j = 0; j < 128; j += 16) {
                            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j +  0]), vinv));
                            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j +  4]), vinv));
                            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j +  8]), vinv));
                            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 12]), vinv));
                            int8x16_t q16 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                                        vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
                            vst1q_s8(&row_q[m][j], q16);
                            s_acc += vaddlvq_s8(q16);
                        }
                        sum_g[m] = (float)s_acc * sc;
                        if (st->gpu_N > 0 && S.use_gpu_chain) {
                            int m_g = rb * 12 + m;
                            memcpy((int8_t *)S.gc_xq.map + (size_t)m_g * K + (size_t)g * 128, row_q[m], 128);
                            float *gxs = (float *)S.gc_xs.map + ((size_t)m_g * n_g128 + g) * 2;
                            gxs[0] = sc;
                            gxs[1] = -8.0f * sum_g[m];
                        }
                    }
                    for (int mp = 0; mp < 6; mp++) {
                        int mp_g = mp_base + mp;
                        for (int sb = 0; sb < 4; sb++) {
                            int b = g * 4 + sb;
                            int8_t *dst = S.chain_xq_i8mm + ((size_t)mp_g * nb + b) * 64;
                            const int8_t *x0 = row_q[mp * 2] + sb * 32;
                            const int8_t *x1 = row_q[mp * 2 + 1] + sb * 32;
                            for (int c = 0; c < 4; c++) {
                                vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                                vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
                            }
                        }
                        float xm0 = sc_g[mp * 2], xm1 = sc_g[mp * 2 + 1];
                        float *xu = S.chain_xs_us + ((size_t)mp_g * n_g128 + g) * 4;
                        xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                        float xs0 = -8.0f * sum_g[mp * 2], xs1 = -8.0f * sum_g[mp * 2 + 1];
                        float *xsm = S.chain_xsum_us + ((size_t)mp_g * n_g128 + g) * 4;
                        xsm[0] = xs0; xsm[1] = xs1; xsm[2] = xs0; xsm[3] = xs1;
                    }
                } else {
                    for (int sb = 0; sb < 4; sb++) {
                        int b = g * 4 + sb;
                        float row_f[12][32] __attribute__((aligned(16)));
                        for (int q = 0; q < 8; q++) {
                            int kq = sb * 8 + q;
                            for (int rq = 0; rq < 3; rq++) {
                                const __fp16 *p = am_rb + ((size_t)kq * 3 + rq) * 16;
                                int rbase = rq * 4;
                                for (int r = 0; r < 4; r++) {
                                    vst1q_f32(&row_f[rbase + r][q * 4], vcvt_f32_f16(vld1_f16(p + r * 4)));
                                }
                            }
                        }
                        int8_t row_q[12][32] __attribute__((aligned(16)));
                        for (int m = 0; m < 12; m++) {
                            float32x4_t vmax = vdupq_n_f32(0.0f);
                            for (int j = 0; j < 32; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(&row_f[m][j])));
                            float sc = vmaxvq_f32(vmax) / 127.0f;
                            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                            S.chain_xs[(size_t)(rb * 12 + m) * nb + b] = sc;
                            float32x4_t vinv = vdupq_n_f32(inv);
                            for (int j = 0; j < 32; j += 8) {
                                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 0]), vinv));
                                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 4]), vinv));
                                vst1_s8(&row_q[m][j], vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))));
                            }
                        }
                        for (int mp = 0; mp < 6; mp++) {
                            int mp_g = mp_base + mp;
                            int8_t *dst = S.chain_xq_i8mm + ((size_t)mp_g * nb + b) * 64;
                            const int8_t *x0 = row_q[mp * 2], *x1 = row_q[mp * 2 + 1];
                            for (int c = 0; c < 4; c++) {
                                vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                                vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
                            }
                            float xm0 = S.chain_xs[(size_t)(rb * 12 + mp * 2) * nb + b];
                            float xm1 = S.chain_xs[(size_t)(rb * 12 + mp * 2 + 1) * nb + b];
                            float *xv = S.chain_xs_vec + ((size_t)mp_g * nb + b) * 4;
                            xv[0] = xm0; xv[1] = xm0; xv[2] = xm1; xv[3] = xm1;
                            float *xu = S.chain_xs_us + ((size_t)mp_g * nb + b) * 4;
                            xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                            int32_t s0_i = vaddlvq_s8(vld1q_s8(x0)) + vaddlvq_s8(vld1q_s8(x0 + 16));
                            int32_t s1_i = vaddlvq_s8(vld1q_s8(x1)) + vaddlvq_s8(vld1q_s8(x1 + 16));
                            float xs0 = (float)s0_i * xm0, xs1 = (float)s1_i * xm1;
                            float *xsm = S.chain_xsum_us + ((size_t)mp_g * nb + b) * 4;
                            xsm[0] = xs0; xsm[1] = xs1; xsm[2] = xs0; xsm[3] = xs1;
                        }
                    }
                }
            }
        }
        return;
    }

    if (st->fmt == 1 || st->fmt == 3) {
        // Per-128 Q8_g128 activation quant (matches Q4_g128 and Q2_TERN_g128 weights!)
        int n_g128 = K / 128;
        int g0 = (n_g128 * tid) / nt;
        int g1 = (n_g128 * (tid + 1)) / nt;
        if (g0 >= g1) return;

        size_t byte_off = (size_t)g0 * 1024 * rt;
        size_t byte_len = (size_t)(g1 - g0) * 1024 * rt;
        const uint8_t *src = (const uint8_t *)st->a_mir + byte_off;
        tripi_inval((void *)src, byte_len);

        uint16_t local_a[49152] __attribute__((aligned(64)));
        uint8_t *dst_u8 = (uint8_t *)local_a;
        for (size_t off = 0; off < byte_len; off += 64) {
            uint8x16_t v0 = vld1q_u8(src + off +  0), v1 = vld1q_u8(src + off + 16);
            uint8x16_t v2 = vld1q_u8(src + off + 32), v3 = vld1q_u8(src + off + 48);
            vst1q_u8(dst_u8 + off +  0, v0); vst1q_u8(dst_u8 + off + 16, v1);
            vst1q_u8(dst_u8 + off + 32, v2); vst1q_u8(dst_u8 + off + 48, v3);
        }

        const __fp16 *am = (const __fp16 *)local_a;
        if (S.fast_prep) {
            int do_gpu = (st->gpu_N > 0 && S.use_gpu_chain);
            int q_stride = rt * 16;
            for (int g = g0; g < g1; g++) {
                const __fp16 *ag = am + (size_t)(g - g0) * 32 * q_stride;
                float16x8_t mx01[3] = { vdupq_n_f16(0), vdupq_n_f16(0), vdupq_n_f16(0) };
                float16x8_t mx23[3] = { vdupq_n_f16(0), vdupq_n_f16(0), vdupq_n_f16(0) };
                for (int q = 0; q < 32; q++) {
                    const __fp16 *pq = ag + (size_t)q * q_stride;
                    for (int rq = 0; rq < rt; rq++) {
                        mx01[rq] = vmaxq_f16(mx01[rq], vabsq_f16(vld1q_f16(pq + rq * 16 + 0)));
                        mx23[rq] = vmaxq_f16(mx23[rq], vabsq_f16(vld1q_f16(pq + rq * 16 + 8)));
                    }
                }
                for (int mp = 0; mp < mpairs; mp++) {
                    int rq = mp >> 1, pair = mp & 1;
                    int m0 = mp * 2, m1 = m0 + 1;
                    float16x8_t mv = (pair == 0) ? mx01[rq] : mx23[rq];
                    float sc0 = (m0 < M) ? (vmaxvq_f32(vcvt_f32_f16(vget_low_f16(mv)))  / 127.0f) : 0.0f;
                    float sc1 = (m1 < M) ? (vmaxvq_f32(vcvt_f32_f16(vget_high_f16(mv))) / 127.0f) : 0.0f;
                    float32x4_t vi0 = vdupq_n_f32(sc0 > 0.0f ? (1.0f / sc0) : 0.0f);
                    float32x4_t vi1 = vdupq_n_f32(sc1 > 0.0f ? (1.0f / sc1) : 0.0f);
                    int8_t *gx0 = (do_gpu && m0 < M) ? ((int8_t *)S.gc_xq.map + (size_t)m0 * K + (size_t)g * 128) : NULL;
                    int8_t *gx1 = (do_gpu && m1 < M) ? ((int8_t *)S.gc_xq.map + (size_t)m1 * K + (size_t)g * 128) : NULL;
                    int32_t s0 = 0, s1 = 0;
                    const __fp16 *pr_base = ag + (size_t)rq * 16 + pair * 8;
                    for (int sb = 0; sb < 4; sb++) {
                        int b = g * 4 + sb;
                        int8_t *dst = S.chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
                        for (int c = 0; c < 4; c++) {
                            int q0 = sb * 8 + c * 2;
                            const __fp16 *pa = pr_base + (size_t)q0 * q_stride;
                            float16x8_t ha = vld1q_f16(pa), hb = vld1q_f16(pa + q_stride);
                            int8x8_t q_0 = vdup_n_s8(0), q_1 = vdup_n_s8(0);
                            if (m0 < M) {
                                int32x4_t i0a = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(ha)), vi0));
                                int32x4_t i0b = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(hb)), vi0));
                                q_0 = vqmovn_s16(vcombine_s16(vqmovn_s32(i0a), vqmovn_s32(i0b)));
                                s0 += vaddlv_s8(q_0);
                                if (gx0) vst1_s8(gx0 + sb * 32 + c * 8, q_0);
                            }
                            if (m1 < M) {
                                int32x4_t i1a = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(ha)), vi1));
                                int32x4_t i1b = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(hb)), vi1));
                                q_1 = vqmovn_s16(vcombine_s16(vqmovn_s32(i1a), vqmovn_s32(i1b)));
                                s1 += vaddlv_s8(q_1);
                                if (gx1) vst1_s8(gx1 + sb * 32 + c * 8, q_1);
                            }
                            vst1q_s8(dst + c * 16, vcombine_s8(q_0, q_1));
                        }
                    }
                    float sum0 = (float)s0 * sc0, sum1 = (float)s1 * sc1;
                    float *xu = S.chain_xs_us + ((size_t)mp * n_g128 + g) * 4;
                    xu[0] = sc0; xu[1] = sc1; xu[2] = sc0; xu[3] = sc1;
                    float *xsm = S.chain_xsum_us + ((size_t)mp * n_g128 + g) * 4;
                    xsm[0] = -8.0f * sum0; xsm[1] = -8.0f * sum1; xsm[2] = -8.0f * sum0; xsm[3] = -8.0f * sum1;
                    if (gx0) { float *gxs = (float *)S.gc_xs.map + ((size_t)m0 * n_g128 + g) * 2; gxs[0] = sc0; gxs[1] = -8.0f * sum0; }
                    if (gx1) { float *gxs = (float *)S.gc_xs.map + ((size_t)m1 * n_g128 + g) * 2; gxs[0] = sc1; gxs[1] = -8.0f * sum1; }
                }
            }
            return;
        }
        for (int g = g0; g < g1; g++) {
            int local_kq_base = (g - g0) * 32;
            float row_f[12][128] __attribute__((aligned(16)));
            for (int q = 0; q < 32; q++) {
                int kq = local_kq_base + q;
                for (int rq = 0; rq < rt; rq++) {
                    const __fp16 *p = am + ((size_t)kq * rt + rq) * 16;
                    int rbase = rq * 4;
                    for (int r = 0; r < 4; r++) {
                        int rr = rbase + r;
                        if (rr < M) vst1q_f32(&row_f[rr][q * 4], vcvt_f32_f16(vld1_f16(p + r * 4)));
                    }
                }
            }
            int8_t row_q[12][128] __attribute__((aligned(16)));
            float sc_g[12] = {0}, sum_g[12] = {0};
            for (int m = 0; m < M; m++) {
                float32x4_t vmax = vdupq_n_f32(0.0f);
                for (int j = 0; j < 128; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(&row_f[m][j])));
                float sc = vmaxvq_f32(vmax) / 127.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                sc_g[m] = sc;
                float32x4_t vinv = vdupq_n_f32(inv);
                int32_t s_acc = 0;
                for (int j = 0; j < 128; j += 16) {
                    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j +  0]), vinv));
                    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j +  4]), vinv));
                    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j +  8]), vinv));
                    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 12]), vinv));
                    int8x16_t q16 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                                vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
                    vst1q_s8(&row_q[m][j], q16);
                    s_acc += vaddlvq_s8(q16);
                }
                sum_g[m] = (float)s_acc * sc;
                if (st->gpu_N > 0 && S.use_gpu_chain) {
                    memcpy((int8_t *)S.gc_xq.map + (size_t)m * K + (size_t)g * 128, row_q[m], 128);
                    float *gxs = (float *)S.gc_xs.map + ((size_t)m * n_g128 + g) * 2;
                    gxs[0] = sc;
                    gxs[1] = -8.0f * sum_g[m];
                }
            }
            for (int m = M; m < mpairs * 2; m++) memset(row_q[m], 0, 128);
            for (int mp = 0; mp < mpairs; mp++) {
                for (int sb = 0; sb < 4; sb++) {
                    int b = g * 4 + sb;
                    int8_t *dst = S.chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
                    const int8_t *x0 = row_q[mp * 2] + sb * 32;
                    const int8_t *x1 = row_q[mp * 2 + 1] + sb * 32;
                    for (int c = 0; c < 4; c++) {
                        vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                        vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
                    }
                }
                float xm0 = sc_g[mp * 2], xm1 = sc_g[mp * 2 + 1];
                float *xu = S.chain_xs_us + ((size_t)mp * n_g128 + g) * 4;
                xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                float xs0 = -8.0f * sum_g[mp * 2], xs1 = -8.0f * sum_g[mp * 2 + 1];
                float *xsm = S.chain_xsum_us + ((size_t)mp * n_g128 + g) * 4;
                xsm[0] = xs0; xsm[1] = xs1; xsm[2] = xs0; xsm[3] = xs1;
            }
        }
        return;
    }

    int b0 = (nb * tid) / nt;
    int b1 = (nb * (tid + 1)) / nt;
    if (b0 >= b1) return;

    // Burst-copy this worker's slice of uncached NPU DDR mirror into cached stack/L1 buffer (<= 32 KB)
    size_t byte_off = (size_t)b0 * 256 * rt;
    size_t byte_len = (size_t)(b1 - b0) * 256 * rt;
    const uint8_t *src = (const uint8_t *)st->a_mir + byte_off;
    tripi_inval((void *)src, byte_len);

    uint16_t local_a[49152] __attribute__((aligned(64))); // 96 KB stack buffer (handles nt>=3 at K=12288, rt=3)
    uint8_t *dst_u8 = (uint8_t *)local_a;
    for (size_t off = 0; off < byte_len; off += 64) {
        uint8x16_t v0 = vld1q_u8(src + off +  0);
        uint8x16_t v1 = vld1q_u8(src + off + 16);
        uint8x16_t v2 = vld1q_u8(src + off + 32);
        uint8x16_t v3 = vld1q_u8(src + off + 48);
        vst1q_u8(dst_u8 + off +  0, v0);
        vst1q_u8(dst_u8 + off + 16, v1);
        vst1q_u8(dst_u8 + off + 32, v2);
        vst1q_u8(dst_u8 + off + 48, v3);
    }

    const __fp16 *am = (const __fp16 *)local_a;
    for (int b = b0; b < b1; b++) {
        int local_kq_base = (b - b0) * 8;
        float row_f[12][32] __attribute__((aligned(16)));
        for (int q = 0; q < 8; q++) {
            int kq = local_kq_base + q;
            for (int rq = 0; rq < rt; rq++) {
                const __fp16 *p = am + ((size_t)kq * rt + rq) * 16;
                int rbase = rq * 4;
                for (int r = 0; r < 4; r++) {
                    int rr = rbase + r;
                    if (rr < M) {
                        float32x4_t vf = vcvt_f32_f16(vld1_f16(p + r * 4));
                        vst1q_f32(&row_f[rr][q * 4], vf);
                    }
                }
            }
        }
        int8_t row_q[12][32] __attribute__((aligned(16)));
        for (int m = 0; m < M; m++) {
            float32x4_t vmax = vdupq_n_f32(0.0f);
            for (int j = 0; j < 32; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(&row_f[m][j])));
            float amax = vmaxvq_f32(vmax);
            float sc = amax / 127.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            S.chain_xs[(size_t)m * nb + b] = sc;
            float32x4_t vinv = vdupq_n_f32(inv);
            for (int j = 0; j < 32; j += 8) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 0]), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 4]), vinv));
                int16x8_t i16 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int8x8_t  i8  = vqmovn_s16(i16);
                vst1_s8(&row_q[m][j], i8);
            }
        }
        for (int m = M; m < mpairs * 2; m++) {
            S.chain_xs[(size_t)m * nb + b] = 0.0f;
            memset(row_q[m], 0, 32);
        }
        for (int mp = 0; mp < mpairs; mp++) {
            int8_t *dst = S.chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
            const int8_t *x0 = row_q[mp * 2];
            const int8_t *x1 = row_q[mp * 2 + 1];
            for (int c = 0; c < 4; c++) {
                vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
            }
            float xm0 = S.chain_xs[(size_t)(mp * 2) * nb + b];
            float xm1 = S.chain_xs[(size_t)(mp * 2 + 1) * nb + b];
            float *xv = S.chain_xs_vec + ((size_t)mp * nb + b) * 4;
            xv[0] = xm0; xv[1] = xm0; xv[2] = xm1; xv[3] = xm1;
            float *xu = S.chain_xs_us + ((size_t)mp * nb + b) * 4;
            xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
            // Exact float sum of quantized x block (sum(x_q) * sc) for zero-sub usmmla!
            int32_t s0_i = vaddlvq_s8(vld1q_s8(x0)) + vaddlvq_s8(vld1q_s8(x0 + 16));
            int32_t s1_i = vaddlvq_s8(vld1q_s8(x1)) + vaddlvq_s8(vld1q_s8(x1 + 16));
            float xs0 = (float)s0_i * xm0, xs1 = (float)s1_i * xm1;
            float *xsm = S.chain_xsum_us + ((size_t)mp * nb + b) * 4;
            xsm[0] = xs0; xsm[1] = xs1; xsm[2] = xs0; xsm[3] = xs1;
        }
    }
}

static inline __attribute__((always_inline)) void chain_comp_step_T(
    const TriPiChainStep *st, int q0, int q1, const int MPAIRS, int mp_off, int ct_rb_off
) {
    int K = st->K, nb = K / 32, n_b2 = nb / 2, rt = st->rt;
    const uint8_t *w_base = (const uint8_t *)st->wq_i8mm;
    float *ct = st->ct;
    int n0 = st->n0, gstride = st->gstride;

    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_b2 * 272;

        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0), vf0_4 = vdupq_n_f32(0), vf0_5 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0), vf1_4 = vdupq_n_f32(0), vf1_5 = vdupq_n_f32(0);

        // Cross-Column Activation-Reuse Q8_0 SMMLA (Iter 182): loads x[mp] & xs_vec ONCE across BOTH col pairs!
        #define Q8_MP(I, BI, VW0, VW1, VF0, VF1) do { \
            const int8_t *xp = S.chain_xq_i8mm + ((size_t)(mp_off + (I)) * nb + (BI)) * 64; \
            int8x16_t x0 = vld1q_s8(xp +  0), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48); \
            int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, u0), x1, u1), x2, u2), x3, u3); \
            int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, v0), x1, v1), x2, v2), x3, v3); \
            float32x4_t xs = vld1q_f32(S.chain_xs_vec + ((size_t)(mp_off + (I)) * nb + (BI)) * 4); \
            (VF0) = vfmaq_f32((VF0), vcvtq_f32_s32(a0), vmulq_f32((VW0), xs)); \
            (VF1) = vfmaq_f32((VF1), vcvtq_f32_s32(a1), vmulq_f32((VW1), xs)); \
        } while (0)
        #define Q8_DUAL_BLK(PW0, PW1, BI, VW0, VW1) do { \
            const int8_t *w0 = (const int8_t *)(PW0), *w1 = (const int8_t *)(PW1); \
            int8x16_t u0 = vld1q_s8(w0 +  0), u1 = vld1q_s8(w0 + 16), u2 = vld1q_s8(w0 + 32), u3 = vld1q_s8(w0 + 48); \
            int8x16_t v0 = vld1q_s8(w1 +  0), v1 = vld1q_s8(w1 + 16), v2 = vld1q_s8(w1 + 32), v3 = vld1q_s8(w1 + 48); \
            Q8_MP(0, (BI), (VW0), (VW1), vf0_0, vf1_0); \
            if (MPAIRS >= 2) Q8_MP(1, (BI), (VW0), (VW1), vf0_1, vf1_1); \
            if (MPAIRS >= 3) Q8_MP(2, (BI), (VW0), (VW1), vf0_2, vf1_2); \
            if (MPAIRS >= 4) Q8_MP(3, (BI), (VW0), (VW1), vf0_3, vf1_3); \
            if (MPAIRS >= 5) Q8_MP(4, (BI), (VW0), (VW1), vf0_4, vf1_4); \
            if (MPAIRS >= 6) Q8_MP(5, (BI), (VW0), (VW1), vf0_5, vf1_5); \
        } while (0)

        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272;
            __builtin_prefetch(p + 544, 0, 0);
            __builtin_prefetch(p + 672, 0, 0);

            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
            float32x4_t s_a = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t s_b = vcvt_f32_f16(vget_high_f16(vs16));
            int ba = b2 * 2, bb = ba + 1;

            Q8_DUAL_BLK(p +   0, p +  64, ba, vcombine_f32(vget_low_f32(s_a), vget_low_f32(s_a)), vcombine_f32(vget_high_f32(s_a), vget_high_f32(s_a)));
            Q8_DUAL_BLK(p + 128, p + 192, bb, vcombine_f32(vget_low_f32(s_b), vget_low_f32(s_b)), vcombine_f32(vget_high_f32(s_b), vget_high_f32(s_b)));
        }
        #undef Q8_DUAL_BLK
        #undef Q8_MP

        int col = n0 + r;
        float *f = ct + (size_t)(col / 48) * gstride + ct_rb_off + ((col % 48) / 16) * 192 + ((col % 16) / 4) * 16;
        vst1q_f32(f +  0, vcombine_f32(vget_low_f32(vf0_0),  vget_low_f32(vf1_0)));
        vst1q_f32(f +  4, vcombine_f32(vget_high_f32(vf0_0), vget_high_f32(vf1_0)));
        vst1q_f32(f +  8, vcombine_f32(vget_low_f32(vf0_1),  vget_low_f32(vf1_1)));
        vst1q_f32(f + 12, vcombine_f32(vget_high_f32(vf0_1), vget_high_f32(vf1_1)));
        line_clean(f);
        if (rt >= 2) {
            float *f2 = f + 64;
            vst1q_f32(f2 +  0, vcombine_f32(vget_low_f32(vf0_2),  vget_low_f32(vf1_2)));
            vst1q_f32(f2 +  4, vcombine_f32(vget_high_f32(vf0_2), vget_high_f32(vf1_2)));
            vst1q_f32(f2 +  8, vcombine_f32(vget_low_f32(vf0_3),  vget_low_f32(vf1_3)));
            vst1q_f32(f2 + 12, vcombine_f32(vget_high_f32(vf0_3), vget_high_f32(vf1_3)));
            line_clean(f2);
        }
        if (rt >= 3) {
            float *f3 = f + 128;
            vst1q_f32(f3 +  0, vcombine_f32(vget_low_f32(vf0_4),  vget_low_f32(vf1_4)));
            vst1q_f32(f3 +  4, vcombine_f32(vget_high_f32(vf0_4), vget_high_f32(vf1_4)));
            vst1q_f32(f3 +  8, vcombine_f32(vget_low_f32(vf0_5),  vget_low_f32(vf1_5)));
            vst1q_f32(f3 + 12, vcombine_f32(vget_high_f32(vf0_5), vget_high_f32(vf1_5)));
            line_clean(f3);
        }
    }
}

// Zero-spill per-128-block ARMv9.2 USMMLA Q4_g128 chain kernel (~19 live NEON regs -> 0 spills!):
static inline __attribute__((always_inline)) void chain_comp_step_q4_g128_T(
    const TriPiChainStep *st, int q0, int q1, const int MPAIRS, int mp_off, int ct_rb_off
) {
    int K = st->K, nb = K / 32, n_g128 = K / 128, n_g256 = K / 256, rt = st->rt;
    const uint8_t *w_base = (const uint8_t *)st->wq_i8mm;
    float *ct = st->ct;
    int n0 = st->n0, gstride = st->gstride;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);

    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_g256 * 528;

        // usmmla layout: vf0_m = {w0.xm0, w0.xm1, w1.xm0, w1.xm1}
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0), vf0_4 = vdupq_n_f32(0), vf0_5 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0), vf1_4 = vdupq_n_f32(0), vf1_5 = vdupq_n_f32(0);

        for (int g2 = 0; g2 < n_g256; g2++) {
            const uint8_t *p = wp + (size_t)g2 * 528;
            __builtin_prefetch(p + 528, 0, 0);
            __builtin_prefetch(p + 656, 0, 0);
            __builtin_prefetch(p + 784, 0, 0);
            __builtin_prefetch(p + 912, 0, 0);

            if (MPAIRS <= 4) {
                for (int gh = 0; gh < 2; gh++) {
                    __asm__ volatile("" : "+r"(gh));
                    int g = g2 * 2 + gh;
                    const uint8_t *ph = p + gh * 256;
                    int b_base = g * 4;
                    // Cross-column activation-reuse fused N=4 microkernel:
                    // Loads scales AFTER sub=0..1 -> 22/32 NEON regs, literally 0 stack spills!
                    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                    int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                    for (int sub = 0; sub < 2; sub++) {
                        __asm__ volatile("" : "+r"(sub));
                        const uint8_t *pb0 = ph + sub * 128;
                        const uint8_t *pb1 = pb0 + 64;
                        int be = b_base + sub * 2;
                        const int8_t *x0 = S.chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64;
                        const int8_t *x1 = S.chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64;
                        const int8_t *x2 = S.chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + be) * 64;
                        const int8_t *x3 = S.chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + be) * 64;
                        for (int c = 0; c < 4; c++) {
                            uint8x16_t rv0 = vld1q_u8(pb0 + c * 16);
                            uint8x16_t rv1 = vld1q_u8(pb1 + c * 16);
                            uint8x16_t ul0 = vandq_u8(rv0, vmask);
                            uint8x16_t ul1 = vandq_u8(rv1, vmask);
                            int8x16_t xv = vld1q_s8(x0 + c * 16);
                            a0 = vusmmlaq_s32(a0, ul0, xv); b0 = vusmmlaq_s32(b0, ul1, xv);
                            if (MPAIRS >= 2) { xv = vld1q_s8(x1 + c * 16); a1 = vusmmlaq_s32(a1, ul0, xv); b1 = vusmmlaq_s32(b1, ul1, xv); }
                            if (MPAIRS >= 3) { xv = vld1q_s8(x2 + c * 16); a2 = vusmmlaq_s32(a2, ul0, xv); b2 = vusmmlaq_s32(b2, ul1, xv); }
                            if (MPAIRS >= 4) { xv = vld1q_s8(x3 + c * 16); a3 = vusmmlaq_s32(a3, ul0, xv); b3 = vusmmlaq_s32(b3, ul1, xv); }
                            uint8x16_t uh0 = vshrq_n_u8(rv0, 4);
                            uint8x16_t uh1 = vshrq_n_u8(rv1, 4);
                            xv = vld1q_s8(x0 + 64 + c * 16);
                            a0 = vusmmlaq_s32(a0, uh0, xv); b0 = vusmmlaq_s32(b0, uh1, xv);
                            if (MPAIRS >= 2) { xv = vld1q_s8(x1 + 64 + c * 16); a1 = vusmmlaq_s32(a1, uh0, xv); b1 = vusmmlaq_s32(b1, uh1, xv); }
                            if (MPAIRS >= 3) { xv = vld1q_s8(x2 + 64 + c * 16); a2 = vusmmlaq_s32(a2, uh0, xv); b2 = vusmmlaq_s32(b2, uh1, xv); }
                            if (MPAIRS >= 4) { xv = vld1q_s8(x3 + 64 + c * 16); a3 = vusmmlaq_s32(a3, uh0, xv); b3 = vusmmlaq_s32(b3, uh1, xv); }
                        }
                    }
                    float32x4_t sc4 = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 512 + gh * 8)));
                    float32x4_t vw0 = vzip1q_f32(sc4, sc4);
                    float32x4_t vw1 = vzip2q_f32(sc4, sc4);
                    #define C_FUSED_SC(I, A, B, VF0, VF1) do { \
                        float32x4_t xsm = vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
                        float32x4_t xsc = vld1q_f32(S.chain_xs_us   + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
                        (VF0) = vfmaq_f32((VF0), vfmaq_f32(xsm, vcvtq_f32_s32((A)), xsc), vw0); \
                        (VF1) = vfmaq_f32((VF1), vfmaq_f32(xsm, vcvtq_f32_s32((B)), xsc), vw1); \
                    } while (0)
                    C_FUSED_SC(0, a0, b0, vf0_0, vf1_0);
                    if (MPAIRS >= 2) C_FUSED_SC(1, a1, b1, vf0_1, vf1_1);
                    if (MPAIRS >= 3) C_FUSED_SC(2, a2, b2, vf0_2, vf1_2);
                    if (MPAIRS >= 4) C_FUSED_SC(3, a3, b3, vf0_3, vf1_3);
                    #undef C_FUSED_SC
                }
            } else {
                float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 512));
                float32x4_t s_a = vcvt_f32_f16(vget_low_f16(vs16));
                float32x4_t s_b = vcvt_f32_f16(vget_high_f16(vs16));
                for (int gh = 0; gh < 2; gh++) {
                    __asm__ volatile("" : "+r"(gh));
                    int g = g2 * 2 + gh;
                    float32x4_t sc4 = (gh == 0) ? s_a : s_b;
                    float32x4_t vw0 = vzip1q_f32(sc4, sc4);
                    float32x4_t vw1 = vzip2q_f32(sc4, sc4);
                    const uint8_t *ph = p + gh * 256;
                    int b_base = g * 4;
                    #define C_USM_PAIR(VF0, VF1, VF2, VF3, VF4, VF5, POFF, VW) do { \
                        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0), a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0); \
                        for (int sub = 0; sub < 2; sub++) { \
                            __asm__ volatile("" : "+r"(sub)); \
                            const uint8_t *pb = ph + sub * 128 + (POFF); \
                            int be = b_base + sub * 2; \
                            const int8_t *x0 = S.chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64; \
                            const int8_t *x1 = S.chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64; \
                            const int8_t *x2 = S.chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + be) * 64; \
                            const int8_t *x3 = S.chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + be) * 64; \
                            const int8_t *x4 = S.chain_xq_i8mm + ((size_t)(mp_off + 4) * nb + be) * 64; \
                            const int8_t *x5 = S.chain_xq_i8mm + ((size_t)(mp_off + 5) * nb + be) * 64; \
                            for (int c = 0; c < 4; c++) { \
                                uint8x16_t rv = vld1q_u8(pb + c * 16); \
                                uint8x16_t ul = vandq_u8(rv, vmask); \
                                a0 = vusmmlaq_s32(a0, ul, vld1q_s8(x0 + c * 16)); \
                                a1 = vusmmlaq_s32(a1, ul, vld1q_s8(x1 + c * 16)); \
                                a2 = vusmmlaq_s32(a2, ul, vld1q_s8(x2 + c * 16)); \
                                a3 = vusmmlaq_s32(a3, ul, vld1q_s8(x3 + c * 16)); \
                                if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, ul, vld1q_s8(x4 + c * 16)); \
                                if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, ul, vld1q_s8(x5 + c * 16)); \
                                uint8x16_t uh = vshrq_n_u8(rv, 4); \
                                a0 = vusmmlaq_s32(a0, uh, vld1q_s8(x0 + 64 + c * 16)); \
                                a1 = vusmmlaq_s32(a1, uh, vld1q_s8(x1 + 64 + c * 16)); \
                                a2 = vusmmlaq_s32(a2, uh, vld1q_s8(x2 + 64 + c * 16)); \
                                a3 = vusmmlaq_s32(a3, uh, vld1q_s8(x3 + 64 + c * 16)); \
                                if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, uh, vld1q_s8(x4 + 64 + c * 16)); \
                                if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, uh, vld1q_s8(x5 + 64 + c * 16)); \
                            } \
                        } \
                        VF0 = vfmaq_f32(VF0, vfmaq_f32(vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4), vcvtq_f32_s32(a0), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4)), (VW)); \
                        VF1 = vfmaq_f32(VF1, vfmaq_f32(vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4), vcvtq_f32_s32(a1), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4)), (VW)); \
                        VF2 = vfmaq_f32(VF2, vfmaq_f32(vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4), vcvtq_f32_s32(a2), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4)), (VW)); \
                        VF3 = vfmaq_f32(VF3, vfmaq_f32(vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4), vcvtq_f32_s32(a3), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4)), (VW)); \
                        if (MPAIRS >= 5) VF4 = vfmaq_f32(VF4, vfmaq_f32(vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 4) * n_g128 + g) * 4), vcvtq_f32_s32(a4), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 4) * n_g128 + g) * 4)), (VW)); \
                        if (MPAIRS >= 6) VF5 = vfmaq_f32(VF5, vfmaq_f32(vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 5) * n_g128 + g) * 4), vcvtq_f32_s32(a5), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 5) * n_g128 + g) * 4)), (VW)); \
                    } while (0)
                    C_USM_PAIR(vf0_0, vf0_1, vf0_2, vf0_3, vf0_4, vf0_5,  0, vw0);
                    C_USM_PAIR(vf1_0, vf1_1, vf1_2, vf1_3, vf1_4, vf1_5, 64, vw1);
                    #undef C_USM_PAIR
                }
            }
        }

        // Direct zero-transpose NEON store via vuzp1/vuzp2: {w0.m0, w1.m0, w2.m0, w3.m0} & {w0.m1, w1.m1, w2.m1, w3.m1}!
        int col = n0 + r;
        float *f = ct + (size_t)(col / 48) * gstride + ct_rb_off + ((col % 48) / 16) * 192 + ((col % 16) / 4) * 16;
        vst1q_f32(f +  0, vuzp1q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  4, vuzp2q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  8, vuzp1q_f32(vf0_1, vf1_1));
        vst1q_f32(f + 12, vuzp2q_f32(vf0_1, vf1_1));
        line_clean(f);
        if (rt >= 2) {
            float *f2 = f + 64;
            vst1q_f32(f2 +  0, vuzp1q_f32(vf0_2, vf1_2));
            vst1q_f32(f2 +  4, vuzp2q_f32(vf0_2, vf1_2));
            vst1q_f32(f2 +  8, vuzp1q_f32(vf0_3, vf1_3));
            vst1q_f32(f2 + 12, vuzp2q_f32(vf0_3, vf1_3));
            line_clean(f2);
        }
        if (rt >= 3) {
            float *f3 = f + 128;
            vst1q_f32(f3 +  0, vuzp1q_f32(vf0_4, vf1_4));
            vst1q_f32(f3 +  4, vuzp2q_f32(vf0_4, vf1_4));
            vst1q_f32(f3 +  8, vuzp1q_f32(vf0_5, vf1_5));
            vst1q_f32(f3 + 12, vuzp2q_f32(vf0_5, vf1_5));
            line_clean(f3);
        }
    }
}

// Zero-spill per-32 affine (w = a*u + b, exact Unsloth Q4_K / NPU q4m!) ARMv9.2 USMMLA chain kernel
static inline __attribute__((always_inline)) void chain_comp_step_q4_g32_T(
    const TriPiChainStep *st, int q0, int q1, const int MPAIRS, int mp_off, int ct_rb_off
) {
    int K = st->K, nb = K / 32, n_b2 = K / 64, rt = st->rt;
    const uint8_t *w_base = (const uint8_t *)st->wq_i8mm;
    float *ct = st->ct;
    int n0 = st->n0, gstride = st->gstride;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);

    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_b2 * 160;

        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0), vf0_4 = vdupq_n_f32(0), vf0_5 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0), vf1_4 = vdupq_n_f32(0), vf1_5 = vdupq_n_f32(0);

        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160;
            __builtin_prefetch(p + 320, 0, 0);
            __builtin_prefetch(p + 448, 0, 0);

            if (MPAIRS <= 4) {
                // 0-spill Cross-Column Activation-Reuse Q4_g32 USMMLA (Iter 181: speeds up RCO-v5 0.023 KL!)
                for (int hi = 0; hi < 2; hi++) {
                    __asm__ volatile("" : "+r"(hi));
                    int blk = b2 * 2 + hi;
                    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                    int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2v = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                    const int8_t *x0 = S.chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64;
                    const int8_t *x1 = S.chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64;
                    const int8_t *x2 = S.chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + blk) * 64;
                    const int8_t *x3 = S.chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + blk) * 64;
                    for (int c = 0; c < 4; c++) {
                        uint8x16_t rv0 = vld1q_u8(p +  0 + c * 16);
                        uint8x16_t rv1 = vld1q_u8(p + 64 + c * 16);
                        uint8x16_t u0 = hi ? vshrq_n_u8(rv0, 4) : vandq_u8(rv0, vmask);
                        uint8x16_t u1 = hi ? vshrq_n_u8(rv1, 4) : vandq_u8(rv1, vmask);
                        int8x16_t xv = vld1q_s8(x0 + c * 16);
                        a0 = vusmmlaq_s32(a0, u0, xv); b0 = vusmmlaq_s32(b0, u1, xv);
                        if (MPAIRS >= 2) { xv = vld1q_s8(x1 + c * 16); a1 = vusmmlaq_s32(a1, u0, xv); b1 = vusmmlaq_s32(b1, u1, xv); }
                        if (MPAIRS >= 3) { xv = vld1q_s8(x2 + c * 16); a2 = vusmmlaq_s32(a2, u0, xv); b2v = vusmmlaq_s32(b2v, u1, xv); }
                        if (MPAIRS >= 4) { xv = vld1q_s8(x3 + c * 16); a3 = vusmmlaq_s32(a3, u0, xv); b3 = vusmmlaq_s32(b3, u1, xv); }
                    }
                    float32x4_t av = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 128 + hi * 8)));
                    float32x4_t bv = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 144 + hi * 8)));
                    float32x4_t va0 = vzip1q_f32(av, av), vb0 = vzip1q_f32(bv, bv);
                    float32x4_t va1 = vzip2q_f32(av, av), vb1 = vzip2q_f32(bv, bv);
                    #define CG32_SC(I, A, B, VF0, VF1) do { \
                        float32x4_t xsc = vld1q_f32(S.chain_xs_us   + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
                        float32x4_t xsm = vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
                        (VF0) = vfmaq_f32((VF0), vcvtq_f32_s32((A)), vmulq_f32(va0, xsc)); \
                        (VF0) = vfmaq_f32((VF0), vb0, xsm); \
                        (VF1) = vfmaq_f32((VF1), vcvtq_f32_s32((B)), vmulq_f32(va1, xsc)); \
                        (VF1) = vfmaq_f32((VF1), vb1, xsm); \
                    } while (0)
                    CG32_SC(0, a0, b0, vf0_0, vf1_0);
                    if (MPAIRS >= 2) CG32_SC(1, a1, b1, vf0_1, vf1_1);
                    if (MPAIRS >= 3) CG32_SC(2, a2, b2v, vf0_2, vf1_2);
                    if (MPAIRS >= 4) CG32_SC(3, a3, b3, vf0_3, vf1_3);
                    #undef CG32_SC
                }
            } else {
                for (int hi = 0; hi < 2; hi++) {
                    __asm__ volatile("" : "+r"(hi));
                    int blk = b2 * 2 + hi;
                    float32x4_t av = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 128 + hi * 8)));
                    float32x4_t bv = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 144 + hi * 8)));
                    float32x4_t va0 = vzip1q_f32(av, av), vb0 = vzip1q_f32(bv, bv);
                    float32x4_t va1 = vzip2q_f32(av, av), vb1 = vzip2q_f32(bv, bv);
                    #define CG32_PAIR_HI(VF0, VF1, VF2, VF3, VF4, VF5, PB, VA, VB) do { \
                        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0), a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0); \
                        const int8_t *x0 = S.chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64; \
                        const int8_t *x1 = S.chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64; \
                        const int8_t *x2 = S.chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + blk) * 64; \
                        const int8_t *x3 = S.chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + blk) * 64; \
                        const int8_t *x4 = S.chain_xq_i8mm + ((size_t)(mp_off + 4) * nb + blk) * 64; \
                        const int8_t *x5 = S.chain_xq_i8mm + ((size_t)(mp_off + 5) * nb + blk) * 64; \
                        for (int c = 0; c < 4; c++) { \
                            uint8x16_t rv = vld1q_u8((PB) + c * 16); \
                            uint8x16_t uv = hi ? vshrq_n_u8(rv, 4) : vandq_u8(rv, vmask); \
                            a0 = vusmmlaq_s32(a0, uv, vld1q_s8(x0 + c * 16)); \
                            a1 = vusmmlaq_s32(a1, uv, vld1q_s8(x1 + c * 16)); \
                            a2 = vusmmlaq_s32(a2, uv, vld1q_s8(x2 + c * 16)); \
                            a3 = vusmmlaq_s32(a3, uv, vld1q_s8(x3 + c * 16)); \
                            if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, uv, vld1q_s8(x4 + c * 16)); \
                            if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, uv, vld1q_s8(x5 + c * 16)); \
                        } \
                        VF0 = vfmaq_f32(VF0, vcvtq_f32_s32(a0), vmulq_f32((VA), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 0) * nb + blk) * 4))); \
                        VF0 = vfmaq_f32(VF0, (VB), vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 0) * nb + blk) * 4)); \
                        VF1 = vfmaq_f32(VF1, vcvtq_f32_s32(a1), vmulq_f32((VA), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 1) * nb + blk) * 4))); \
                        VF1 = vfmaq_f32(VF1, (VB), vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 1) * nb + blk) * 4)); \
                        VF2 = vfmaq_f32(VF2, vcvtq_f32_s32(a2), vmulq_f32((VA), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 2) * nb + blk) * 4))); \
                        VF2 = vfmaq_f32(VF2, (VB), vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 2) * nb + blk) * 4)); \
                        VF3 = vfmaq_f32(VF3, vcvtq_f32_s32(a3), vmulq_f32((VA), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 3) * nb + blk) * 4))); \
                        VF3 = vfmaq_f32(VF3, (VB), vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 3) * nb + blk) * 4)); \
                        if (MPAIRS >= 5) { \
                            VF4 = vfmaq_f32(VF4, vcvtq_f32_s32(a4), vmulq_f32((VA), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 4) * nb + blk) * 4))); \
                            VF4 = vfmaq_f32(VF4, (VB), vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 4) * nb + blk) * 4)); \
                        } \
                        if (MPAIRS >= 6) { \
                            VF5 = vfmaq_f32(VF5, vcvtq_f32_s32(a5), vmulq_f32((VA), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 5) * nb + blk) * 4))); \
                            VF5 = vfmaq_f32(VF5, (VB), vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 5) * nb + blk) * 4)); \
                        } \
                    } while (0)
                    CG32_PAIR_HI(vf0_0, vf0_1, vf0_2, vf0_3, vf0_4, vf0_5, p +  0, va0, vb0);
                    CG32_PAIR_HI(vf1_0, vf1_1, vf1_2, vf1_3, vf1_4, vf1_5, p + 64, va1, vb1);
                    #undef CG32_PAIR_HI
                }
            }
        }

        int col = n0 + r;
        float *f = ct + (size_t)(col / 48) * gstride + ct_rb_off + ((col % 48) / 16) * 192 + ((col % 16) / 4) * 16;
        vst1q_f32(f +  0, vuzp1q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  4, vuzp2q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  8, vuzp1q_f32(vf0_1, vf1_1));
        vst1q_f32(f + 12, vuzp2q_f32(vf0_1, vf1_1));
        line_clean(f);
        if (rt >= 2) {
            float *f2 = f + 64;
            vst1q_f32(f2 +  0, vuzp1q_f32(vf0_2, vf1_2));
            vst1q_f32(f2 +  4, vuzp2q_f32(vf0_2, vf1_2));
            vst1q_f32(f2 +  8, vuzp1q_f32(vf0_3, vf1_3));
            vst1q_f32(f2 + 12, vuzp2q_f32(vf0_3, vf1_3));
            line_clean(f2);
        }
        if (rt >= 3) {
            float *f3 = f + 128;
            vst1q_f32(f3 +  0, vuzp1q_f32(vf0_4, vf1_4));
            vst1q_f32(f3 +  4, vuzp2q_f32(vf0_4, vf1_4));
            vst1q_f32(f3 +  8, vuzp1q_f32(vf0_5, vf1_5));
            vst1q_f32(f3 + 12, vuzp2q_f32(vf0_5, vf1_5));
            line_clean(f3);
        }
    }
}

static __attribute__((noinline)) void chain_q8_m1(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(st, q0, q1, 1, 0, 0); }
static __attribute__((noinline)) void chain_q8_m2(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(st, q0, q1, 2, 0, 0); }
static __attribute__((noinline)) void chain_q8_m3(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(st, q0, q1, 3, 0, 0); }
static __attribute__((noinline)) void chain_q8_m4(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(st, q0, q1, 4, 0, 0); }
static __attribute__((noinline)) void chain_q8_m5(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(st, q0, q1, 5, 0, 0); }
static __attribute__((noinline)) void chain_q8_m6(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(st, q0, q1, 6, 0, 0); }
static __attribute__((noinline)) void chain_q8_m6_rb(const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_rb_off) { chain_comp_step_T(st, q0, q1, 6, mp_off, ct_rb_off); }
static __attribute__((noinline)) void chain_q4_m1(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(st, q0, q1, 1, 0, 0); }
static __attribute__((noinline)) void chain_q4_m2(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(st, q0, q1, 2, 0, 0); }
static __attribute__((noinline)) void chain_q4_m3(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(st, q0, q1, 3, 0, 0); }
static __attribute__((noinline)) void chain_q4_m4(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(st, q0, q1, 4, 0, 0); }
static __attribute__((noinline)) void chain_q4_m5(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(st, q0, q1, 5, 0, 0); }
static __attribute__((noinline)) void chain_q4_m6(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(st, q0, q1, 6, 0, 0); }
static __attribute__((noinline)) void chain_q4_m6_rb(const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_rb_off) { chain_comp_step_q4_g128_T(st, q0, q1, 6, mp_off, ct_rb_off); }
static __attribute__((noinline)) void chain_q4_m2_off(const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_off) {
    int K = st->K, nb = K / 32, n_g128 = K / 128, n_g256 = K / 256;
    const uint8_t *w_base = (const uint8_t *)st->wq_i8mm;
    float *ct = st->ct;
    int n0 = st->n0, gstride = st->gstride;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_g256 * 528;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0);
        for (int g2 = 0; g2 < n_g256; g2++) {
            const uint8_t *p = wp + (size_t)g2 * 528;
            __builtin_prefetch(p + 528, 0, 0);
            __builtin_prefetch(p + 784, 0, 0);
            for (int gh = 0; gh < 2; gh++) {
                __asm__ volatile("" : "+r"(gh));
                int g = g2 * 2 + gh;
                const uint8_t *ph = p + gh * 256;
                int b_base = g * 4;
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
                for (int sub = 0; sub < 2; sub++) {
                    __asm__ volatile("" : "+r"(sub));
                    const uint8_t *pb0 = ph + sub * 128, *pb1 = pb0 + 64;
                    int be = b_base + sub * 2;
                    const int8_t *x0 = S.chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64;
                    const int8_t *x1 = S.chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64;
                    for (int c = 0; c < 4; c++) {
                        uint8x16_t rv0 = vld1q_u8(pb0 + c * 16), rv1 = vld1q_u8(pb1 + c * 16);
                        uint8x16_t ul0 = vandq_u8(rv0, vmask), ul1 = vandq_u8(rv1, vmask);
                        int8x16_t xv = vld1q_s8(x0 + c * 16);
                        a0 = vusmmlaq_s32(a0, ul0, xv); b0 = vusmmlaq_s32(b0, ul1, xv);
                        xv = vld1q_s8(x1 + c * 16);
                        a1 = vusmmlaq_s32(a1, ul0, xv); b1 = vusmmlaq_s32(b1, ul1, xv);
                        uint8x16_t uh0 = vshrq_n_u8(rv0, 4), uh1 = vshrq_n_u8(rv1, 4);
                        xv = vld1q_s8(x0 + 64 + c * 16);
                        a0 = vusmmlaq_s32(a0, uh0, xv); b0 = vusmmlaq_s32(b0, uh1, xv);
                        xv = vld1q_s8(x1 + 64 + c * 16);
                        a1 = vusmmlaq_s32(a1, uh0, xv); b1 = vusmmlaq_s32(b1, uh1, xv);
                    }
                }
                float32x4_t sc4 = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 512 + gh * 8)));
                float32x4_t vw0 = vzip1q_f32(sc4, sc4), vw1 = vzip2q_f32(sc4, sc4);
                float32x4_t xsm0 = vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4);
                float32x4_t xsc0 = vld1q_f32(S.chain_xs_us   + ((size_t)(mp_off + 0) * n_g128 + g) * 4);
                vf0_0 = vfmaq_f32(vf0_0, vfmaq_f32(xsm0, vcvtq_f32_s32(a0), xsc0), vw0);
                vf1_0 = vfmaq_f32(vf1_0, vfmaq_f32(xsm0, vcvtq_f32_s32(b0), xsc0), vw1);
                float32x4_t xsm1 = vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4);
                float32x4_t xsc1 = vld1q_f32(S.chain_xs_us   + ((size_t)(mp_off + 1) * n_g128 + g) * 4);
                vf0_1 = vfmaq_f32(vf0_1, vfmaq_f32(xsm1, vcvtq_f32_s32(a1), xsc1), vw0);
                vf1_1 = vfmaq_f32(vf1_1, vfmaq_f32(xsm1, vcvtq_f32_s32(b1), xsc1), vw1);
            }
        }
        int col = n0 + r;
        float *f = ct + (size_t)(col / 48) * gstride + ct_off + ((col % 48) / 16) * 192 + ((col % 16) / 4) * 16;
        vst1q_f32(f +  0, vuzp1q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  4, vuzp2q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  8, vuzp1q_f32(vf0_1, vf1_1));
        vst1q_f32(f + 12, vuzp2q_f32(vf0_1, vf1_1));
        line_clean(f);
    }
}
static __attribute__((noinline)) void chain_q4_m4_rb2(const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_off0, int ct_off1) {
    // Zero-spill M=8 x N=4 cross-column fused kernel writing two arbitrary 4-row C-tile slices (M=12, 24, 48!)
    int K = st->K, nb = K / 32, n_g128 = K / 128, n_g256 = K / 256;
    const uint8_t *w_base = (const uint8_t *)st->wq_i8mm;
    float *ct = st->ct;
    int n0 = st->n0, gstride = st->gstride;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_g256 * 528;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int g2 = 0; g2 < n_g256; g2++) {
            const uint8_t *p = wp + (size_t)g2 * 528;
            __builtin_prefetch(p + 528, 0, 0);
            __builtin_prefetch(p + 656, 0, 0);
            __builtin_prefetch(p + 784, 0, 0);
            __builtin_prefetch(p + 912, 0, 0);
            for (int gh = 0; gh < 2; gh++) {
                __asm__ volatile("" : "+r"(gh));
                int g = g2 * 2 + gh;
                const uint8_t *ph = p + gh * 256;
                int b_base = g * 4;
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                for (int sub = 0; sub < 2; sub++) {
                    __asm__ volatile("" : "+r"(sub));
                    const uint8_t *pb0 = ph + sub * 128, *pb1 = pb0 + 64;
                    int be = b_base + sub * 2;
                    const int8_t *x0 = S.chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64;
                    const int8_t *x1 = S.chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64;
                    const int8_t *x2 = S.chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + be) * 64;
                    const int8_t *x3 = S.chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + be) * 64;
                    for (int c = 0; c < 4; c++) {
                        uint8x16_t rv0 = vld1q_u8(pb0 + c * 16), rv1 = vld1q_u8(pb1 + c * 16);
                        uint8x16_t ul0 = vandq_u8(rv0, vmask), ul1 = vandq_u8(rv1, vmask);
                        int8x16_t xv = vld1q_s8(x0 + c * 16);
                        a0 = vusmmlaq_s32(a0, ul0, xv); b0 = vusmmlaq_s32(b0, ul1, xv);
                        xv = vld1q_s8(x1 + c * 16);
                        a1 = vusmmlaq_s32(a1, ul0, xv); b1 = vusmmlaq_s32(b1, ul1, xv);
                        xv = vld1q_s8(x2 + c * 16);
                        a2 = vusmmlaq_s32(a2, ul0, xv); b2 = vusmmlaq_s32(b2, ul1, xv);
                        xv = vld1q_s8(x3 + c * 16);
                        a3 = vusmmlaq_s32(a3, ul0, xv); b3 = vusmmlaq_s32(b3, ul1, xv);
                        uint8x16_t uh0 = vshrq_n_u8(rv0, 4), uh1 = vshrq_n_u8(rv1, 4);
                        xv = vld1q_s8(x0 + 64 + c * 16);
                        a0 = vusmmlaq_s32(a0, uh0, xv); b0 = vusmmlaq_s32(b0, uh1, xv);
                        xv = vld1q_s8(x1 + 64 + c * 16);
                        a1 = vusmmlaq_s32(a1, uh0, xv); b1 = vusmmlaq_s32(b1, uh1, xv);
                        xv = vld1q_s8(x2 + 64 + c * 16);
                        a2 = vusmmlaq_s32(a2, uh0, xv); b2 = vusmmlaq_s32(b2, uh1, xv);
                        xv = vld1q_s8(x3 + 64 + c * 16);
                        a3 = vusmmlaq_s32(a3, uh0, xv); b3 = vusmmlaq_s32(b3, uh1, xv);
                    }
                }
                float32x4_t sc4 = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 512 + gh * 8)));
                float32x4_t vw0 = vzip1q_f32(sc4, sc4), vw1 = vzip2q_f32(sc4, sc4);
                #define RB2_SC(I, A, B, VF0, VF1) do { \
                    float32x4_t xsm = vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
                    float32x4_t xsc = vld1q_f32(S.chain_xs_us   + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
                    (VF0) = vfmaq_f32((VF0), vfmaq_f32(xsm, vcvtq_f32_s32((A)), xsc), vw0); \
                    (VF1) = vfmaq_f32((VF1), vfmaq_f32(xsm, vcvtq_f32_s32((B)), xsc), vw1); \
                } while (0)
                RB2_SC(0, a0, b0, vf0_0, vf1_0);
                RB2_SC(1, a1, b1, vf0_1, vf1_1);
                RB2_SC(2, a2, b2, vf0_2, vf1_2);
                RB2_SC(3, a3, b3, vf0_3, vf1_3);
                #undef RB2_SC
            }
        }
        int col = n0 + r;
        float *fb = ct + (size_t)(col / 48) * gstride + ((col % 48) / 16) * 192 + ((col % 16) / 4) * 16;
        float *f0 = fb + ct_off0;
        vst1q_f32(f0 +  0, vuzp1q_f32(vf0_0, vf1_0));
        vst1q_f32(f0 +  4, vuzp2q_f32(vf0_0, vf1_0));
        vst1q_f32(f0 +  8, vuzp1q_f32(vf0_1, vf1_1));
        vst1q_f32(f0 + 12, vuzp2q_f32(vf0_1, vf1_1));
        line_clean(f0);
        float *f1 = fb + ct_off1;
        vst1q_f32(f1 +  0, vuzp1q_f32(vf0_2, vf1_2));
        vst1q_f32(f1 +  4, vuzp2q_f32(vf0_2, vf1_2));
        vst1q_f32(f1 +  8, vuzp1q_f32(vf0_3, vf1_3));
        vst1q_f32(f1 + 12, vuzp2q_f32(vf0_3, vf1_3));
        line_clean(f1);
    }
}
// Native ARMv9.2 USMMLA Q2_TERN_g128 (2.125 bpw, 4 weights/byte, 272 B/quad/256K):
// 1 weight load feeds 4 contiguous K sub-blocks (128 K elements!); 0.125 * xsum_us = -1 * sum(x)!
static inline __attribute__((always_inline)) void chain_comp_step_q2_tern_T(
    const TriPiChainStep *st, int q0, int q1, const int MPAIRS, int mp_off, int ct_rb_off
) {
    int K = st->K, nb = K / 32, n_g128 = K / 128, n_g256 = K / 256, rt = st->rt;
    const uint8_t *w_base = (const uint8_t *)st->wq_i8mm;
    float *ct = st->ct;
    int n0 = st->n0, gstride = st->gstride;
    const uint8x16_t vmask3 = vdupq_n_u8(0x03);
    const float32x4_t veighth = vdupq_n_f32(0.125f);

    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_g256 * 272;

        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0), vf0_4 = vdupq_n_f32(0), vf0_5 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0), vf1_4 = vdupq_n_f32(0), vf1_5 = vdupq_n_f32(0);

        for (int g2 = 0; g2 < n_g256; g2++) {
            const uint8_t *p = wp + (size_t)g2 * 272;
            __builtin_prefetch(p + 272, 0, 0);
            __builtin_prefetch(p + 400, 0, 0);
            __builtin_prefetch(p + 544, 0, 0);

            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
            float32x4_t s_a = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t s_b = vcvt_f32_f16(vget_high_f16(vs16));

            for (int gh = 0; gh < 2; gh++) {
                __asm__ volatile("" : "+r"(gh));
                int g = g2 * 2 + gh;
                float32x4_t sc4 = (gh == 0) ? s_a : s_b;
                float32x4_t vw0 = vzip1q_f32(sc4, sc4);
                float32x4_t vw1 = vzip2q_f32(sc4, sc4);
                const uint8_t *ph = p + gh * 128;
                int b_base = g * 4;

                #define C_Q2_PAIR(VF0, VF1, VF2, VF3, VF4, VF5, POFF, VW) do { \
                    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0), a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0); \
                    const uint8_t *pb = ph + (POFF); \
                    const int8_t *x0 = S.chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + b_base) * 64; \
                    const int8_t *x1 = S.chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + b_base) * 64; \
                    const int8_t *x2 = S.chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + b_base) * 64; \
                    const int8_t *x3 = S.chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + b_base) * 64; \
                    const int8_t *x4 = S.chain_xq_i8mm + ((size_t)(mp_off + 4) * nb + b_base) * 64; \
                    const int8_t *x5 = S.chain_xq_i8mm + ((size_t)(mp_off + 5) * nb + b_base) * 64; \
                    for (int c = 0; c < 4; c++) { \
                        uint8x16_t rv = vld1q_u8(pb + c * 16); \
                        uint8x16_t u0 = vandq_u8(rv, vmask3); \
                        a0 = vusmmlaq_s32(a0, u0, vld1q_s8(x0 + c * 16)); \
                        if (MPAIRS >= 2) a1 = vusmmlaq_s32(a1, u0, vld1q_s8(x1 + c * 16)); \
                        if (MPAIRS >= 3) a2 = vusmmlaq_s32(a2, u0, vld1q_s8(x2 + c * 16)); \
                        if (MPAIRS >= 4) a3 = vusmmlaq_s32(a3, u0, vld1q_s8(x3 + c * 16)); \
                        if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, u0, vld1q_s8(x4 + c * 16)); \
                        if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, u0, vld1q_s8(x5 + c * 16)); \
                        uint8x16_t u1 = vandq_u8(vshrq_n_u8(rv, 2), vmask3); \
                        a0 = vusmmlaq_s32(a0, u1, vld1q_s8(x0 + 64 + c * 16)); \
                        if (MPAIRS >= 2) a1 = vusmmlaq_s32(a1, u1, vld1q_s8(x1 + 64 + c * 16)); \
                        if (MPAIRS >= 3) a2 = vusmmlaq_s32(a2, u1, vld1q_s8(x2 + 64 + c * 16)); \
                        if (MPAIRS >= 4) a3 = vusmmlaq_s32(a3, u1, vld1q_s8(x3 + 64 + c * 16)); \
                        if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, u1, vld1q_s8(x4 + 64 + c * 16)); \
                        if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, u1, vld1q_s8(x5 + 64 + c * 16)); \
                        uint8x16_t u2 = vandq_u8(vshrq_n_u8(rv, 4), vmask3); \
                        a0 = vusmmlaq_s32(a0, u2, vld1q_s8(x0 + 128 + c * 16)); \
                        if (MPAIRS >= 2) a1 = vusmmlaq_s32(a1, u2, vld1q_s8(x1 + 128 + c * 16)); \
                        if (MPAIRS >= 3) a2 = vusmmlaq_s32(a2, u2, vld1q_s8(x2 + 128 + c * 16)); \
                        if (MPAIRS >= 4) a3 = vusmmlaq_s32(a3, u2, vld1q_s8(x3 + 128 + c * 16)); \
                        if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, u2, vld1q_s8(x4 + 128 + c * 16)); \
                        if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, u2, vld1q_s8(x5 + 128 + c * 16)); \
                        uint8x16_t u3 = vshrq_n_u8(rv, 6); \
                        a0 = vusmmlaq_s32(a0, u3, vld1q_s8(x0 + 192 + c * 16)); \
                        if (MPAIRS >= 2) a1 = vusmmlaq_s32(a1, u3, vld1q_s8(x1 + 192 + c * 16)); \
                        if (MPAIRS >= 3) a2 = vusmmlaq_s32(a2, u3, vld1q_s8(x2 + 192 + c * 16)); \
                        if (MPAIRS >= 4) a3 = vusmmlaq_s32(a3, u3, vld1q_s8(x3 + 192 + c * 16)); \
                        if (MPAIRS >= 5) a4 = vusmmlaq_s32(a4, u3, vld1q_s8(x4 + 192 + c * 16)); \
                        if (MPAIRS >= 6) a5 = vusmmlaq_s32(a5, u3, vld1q_s8(x5 + 192 + c * 16)); \
                    } \
                    VF0 = vfmaq_f32(VF0, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4)), vcvtq_f32_s32(a0), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 2) VF1 = vfmaq_f32(VF1, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4)), vcvtq_f32_s32(a1), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 3) VF2 = vfmaq_f32(VF2, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4)), vcvtq_f32_s32(a2), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 4) VF3 = vfmaq_f32(VF3, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4)), vcvtq_f32_s32(a3), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 5) VF4 = vfmaq_f32(VF4, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 4) * n_g128 + g) * 4)), vcvtq_f32_s32(a4), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 4) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 6) VF5 = vfmaq_f32(VF5, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 5) * n_g128 + g) * 4)), vcvtq_f32_s32(a5), vld1q_f32(S.chain_xs_us + ((size_t)(mp_off + 5) * n_g128 + g) * 4)), (VW)); \
                } while (0)

                C_Q2_PAIR(vf0_0, vf0_1, vf0_2, vf0_3, vf0_4, vf0_5,  0, vw0);
                C_Q2_PAIR(vf1_0, vf1_1, vf1_2, vf1_3, vf1_4, vf1_5, 64, vw1);
                #undef C_Q2_PAIR
            }
        }

        int col = n0 + r;
        float *f = ct + (size_t)(col / 48) * gstride + ct_rb_off + ((col % 48) / 16) * 192 + ((col % 16) / 4) * 16;
        vst1q_f32(f +  0, vuzp1q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  4, vuzp2q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  8, vuzp1q_f32(vf0_1, vf1_1));
        vst1q_f32(f + 12, vuzp2q_f32(vf0_1, vf1_1));
        line_clean(f);
        if (rt >= 2) {
            float *f2 = f + 64;
            vst1q_f32(f2 +  0, vuzp1q_f32(vf0_2, vf1_2));
            vst1q_f32(f2 +  4, vuzp2q_f32(vf0_2, vf1_2));
            vst1q_f32(f2 +  8, vuzp1q_f32(vf0_3, vf1_3));
            vst1q_f32(f2 + 12, vuzp2q_f32(vf0_3, vf1_3));
            line_clean(f2);
        }
        if (rt >= 3) {
            float *f3 = f + 128;
            vst1q_f32(f3 +  0, vuzp1q_f32(vf0_4, vf1_4));
            vst1q_f32(f3 +  4, vuzp2q_f32(vf0_4, vf1_4));
            vst1q_f32(f3 +  8, vuzp1q_f32(vf0_5, vf1_5));
            vst1q_f32(f3 + 12, vuzp2q_f32(vf0_5, vf1_5));
            line_clean(f3);
        }
    }
}

static __attribute__((noinline)) void chain_q2_m1(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(st, q0, q1, 1, 0, 0); }
static __attribute__((noinline)) void chain_q2_m2(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(st, q0, q1, 2, 0, 0); }
static __attribute__((noinline)) void chain_q2_m3(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(st, q0, q1, 3, 0, 0); }
static __attribute__((noinline)) void chain_q2_m4(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(st, q0, q1, 4, 0, 0); }
static __attribute__((noinline)) void chain_q2_m5(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(st, q0, q1, 5, 0, 0); }
static __attribute__((noinline)) void chain_q2_m6(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(st, q0, q1, 6, 0, 0); }
static __attribute__((noinline)) void chain_q2_m6_rb(const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_rb_off) { chain_comp_step_q2_tern_T(st, q0, q1, 6, mp_off, ct_rb_off); }

static __attribute__((noinline)) void chain_q4_g32_m1(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(st, q0, q1, 1, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m2(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(st, q0, q1, 2, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m3(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(st, q0, q1, 3, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m4(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(st, q0, q1, 4, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m5(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(st, q0, q1, 5, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m6(const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(st, q0, q1, 6, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m2_off(const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_off) {
    int K = st->K, nb = K / 32, n_b2 = K / 64;
    const uint8_t *w_base = (const uint8_t *)st->wq_i8mm;
    float *ct = st->ct;
    int n0 = st->n0, gstride = st->gstride;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_b2 * 160;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160;
            __builtin_prefetch(p + 320, 0, 0);
            __builtin_prefetch(p + 448, 0, 0);
            for (int hi = 0; hi < 2; hi++) {
                __asm__ volatile("" : "+r"(hi));
                int blk = b2 * 2 + hi;
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
                const int8_t *x0 = S.chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64;
                const int8_t *x1 = S.chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64;
                for (int c = 0; c < 4; c++) {
                    uint8x16_t rv0 = vld1q_u8(p +  0 + c * 16);
                    uint8x16_t rv1 = vld1q_u8(p + 64 + c * 16);
                    uint8x16_t u0 = hi ? vshrq_n_u8(rv0, 4) : vandq_u8(rv0, vmask);
                    uint8x16_t u1 = hi ? vshrq_n_u8(rv1, 4) : vandq_u8(rv1, vmask);
                    int8x16_t xv = vld1q_s8(x0 + c * 16);
                    a0 = vusmmlaq_s32(a0, u0, xv); b0 = vusmmlaq_s32(b0, u1, xv);
                    xv = vld1q_s8(x1 + c * 16);
                    a1 = vusmmlaq_s32(a1, u0, xv); b1 = vusmmlaq_s32(b1, u1, xv);
                }
                float32x4_t av = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 128 + hi * 8)));
                float32x4_t bv = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 144 + hi * 8)));
                float32x4_t va0 = vzip1q_f32(av, av), vb0 = vzip1q_f32(bv, bv);
                float32x4_t va1 = vzip2q_f32(av, av), vb1 = vzip2q_f32(bv, bv);
                float32x4_t xsc0 = vld1q_f32(S.chain_xs_us   + ((size_t)(mp_off + 0) * nb + blk) * 4);
                float32x4_t xsm0 = vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 0) * nb + blk) * 4);
                vf0_0 = vfmaq_f32(vf0_0, vcvtq_f32_s32(a0), vmulq_f32(va0, xsc0));
                vf0_0 = vfmaq_f32(vf0_0, vb0, xsm0);
                vf1_0 = vfmaq_f32(vf1_0, vcvtq_f32_s32(b0), vmulq_f32(va1, xsc0));
                vf1_0 = vfmaq_f32(vf1_0, vb1, xsm0);
                float32x4_t xsc1 = vld1q_f32(S.chain_xs_us   + ((size_t)(mp_off + 1) * nb + blk) * 4);
                float32x4_t xsm1 = vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + 1) * nb + blk) * 4);
                vf0_1 = vfmaq_f32(vf0_1, vcvtq_f32_s32(a1), vmulq_f32(va0, xsc1));
                vf0_1 = vfmaq_f32(vf0_1, vb0, xsm1);
                vf1_1 = vfmaq_f32(vf1_1, vcvtq_f32_s32(b1), vmulq_f32(va1, xsc1));
                vf1_1 = vfmaq_f32(vf1_1, vb1, xsm1);
            }
        }
        int col = n0 + r;
        float *f = ct + (size_t)(col / 48) * gstride + ct_off + ((col % 48) / 16) * 192 + ((col % 16) / 4) * 16;
        vst1q_f32(f +  0, vuzp1q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  4, vuzp2q_f32(vf0_0, vf1_0));
        vst1q_f32(f +  8, vuzp1q_f32(vf0_1, vf1_1));
        vst1q_f32(f + 12, vuzp2q_f32(vf0_1, vf1_1));
        line_clean(f);
    }
}

static __attribute__((noinline)) void chain_q4_g32_m4_rb2(const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_off0, int ct_off1) {
    // Iter 188: Zero-spill M=8 x N=4 cross-column Q4_g32 affine kernel for RCO-v5 (0.023 KL) M=12/24/48!
    int K = st->K, nb = K / 32, n_b2 = K / 64;
    const uint8_t *w_base = (const uint8_t *)st->wq_i8mm;
    float *ct = st->ct;
    int n0 = st->n0, gstride = st->gstride;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_b2 * 160;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160;
            __builtin_prefetch(p + 320, 0, 0);
            __builtin_prefetch(p + 448, 0, 0);
            for (int hi = 0; hi < 2; hi++) {
                __asm__ volatile("" : "+r"(hi));
                int blk = b2 * 2 + hi;
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2v = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                const int8_t *x0 = S.chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64;
                const int8_t *x1 = S.chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64;
                const int8_t *x2 = S.chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + blk) * 64;
                const int8_t *x3 = S.chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + blk) * 64;
                for (int c = 0; c < 4; c++) {
                    uint8x16_t rv0 = vld1q_u8(p +  0 + c * 16);
                    uint8x16_t rv1 = vld1q_u8(p + 64 + c * 16);
                    uint8x16_t u0 = hi ? vshrq_n_u8(rv0, 4) : vandq_u8(rv0, vmask);
                    uint8x16_t u1 = hi ? vshrq_n_u8(rv1, 4) : vandq_u8(rv1, vmask);
                    int8x16_t xv = vld1q_s8(x0 + c * 16);
                    a0 = vusmmlaq_s32(a0, u0, xv); b0 = vusmmlaq_s32(b0, u1, xv);
                    xv = vld1q_s8(x1 + c * 16);
                    a1 = vusmmlaq_s32(a1, u0, xv); b1 = vusmmlaq_s32(b1, u1, xv);
                    xv = vld1q_s8(x2 + c * 16);
                    a2 = vusmmlaq_s32(a2, u0, xv); b2v = vusmmlaq_s32(b2v, u1, xv);
                    xv = vld1q_s8(x3 + c * 16);
                    a3 = vusmmlaq_s32(a3, u0, xv); b3 = vusmmlaq_s32(b3, u1, xv);
                }
                float32x4_t av = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 128 + hi * 8)));
                float32x4_t bv = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 144 + hi * 8)));
                float32x4_t va0 = vzip1q_f32(av, av), vb0 = vzip1q_f32(bv, bv);
                float32x4_t va1 = vzip2q_f32(av, av), vb1 = vzip2q_f32(bv, bv);
                #define CG32_RB2(I, A, B, VF0, VF1) do { \
                    float32x4_t xsc = vld1q_f32(S.chain_xs_us   + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
                    float32x4_t xsm = vld1q_f32(S.chain_xsum_us + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
                    (VF0) = vfmaq_f32((VF0), vcvtq_f32_s32((A)), vmulq_f32(va0, xsc)); \
                    (VF0) = vfmaq_f32((VF0), vb0, xsm); \
                    (VF1) = vfmaq_f32((VF1), vcvtq_f32_s32((B)), vmulq_f32(va1, xsc)); \
                    (VF1) = vfmaq_f32((VF1), vb1, xsm); \
                } while (0)
                CG32_RB2(0, a0, b0, vf0_0, vf1_0);
                CG32_RB2(1, a1, b1, vf0_1, vf1_1);
                CG32_RB2(2, a2, b2v, vf0_2, vf1_2);
                CG32_RB2(3, a3, b3, vf0_3, vf1_3);
                #undef CG32_RB2
            }
        }
        int col = n0 + r;
        float *fb = ct + (size_t)(col / 48) * gstride + ((col % 48) / 16) * 192 + ((col % 16) / 4) * 16;
        float *f0 = fb + ct_off0;
        vst1q_f32(f0 +  0, vuzp1q_f32(vf0_0, vf1_0));
        vst1q_f32(f0 +  4, vuzp2q_f32(vf0_0, vf1_0));
        vst1q_f32(f0 +  8, vuzp1q_f32(vf0_1, vf1_1));
        vst1q_f32(f0 + 12, vuzp2q_f32(vf0_1, vf1_1));
        line_clean(f0);
        float *f1 = fb + ct_off1;
        vst1q_f32(f1 +  0, vuzp1q_f32(vf0_2, vf1_2));
        vst1q_f32(f1 +  4, vuzp2q_f32(vf0_2, vf1_2));
        vst1q_f32(f1 +  8, vuzp1q_f32(vf0_3, vf1_3));
        vst1q_f32(f1 + 12, vuzp2q_f32(vf0_3, vf1_3));
        line_clean(f1);
    }
}

static __attribute__((noinline)) void chain_q4_g32_m6_rb(const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_rb_off) { chain_comp_step_q4_g32_T(st, q0, q1, 6, mp_off, ct_rb_off); }

// Compute 4 columns at a time with ARMv9 i8mm (fmt=0 Q8_i8mm4, fmt=1 Q4_g128, fmt=2 Q4_g32 affine)!
static void chain_comp_step(const TriPiChainStep *st, int tid, int nt) {
    int mpairs = (st->M + 1) / 2;
    int n_quads = st->N_cpu / 4;
    int gb = (st->M <= 2) ? 0 : (st->M <= 6) ? 1 : (st->M <= 12) ? 2 : 3;
    const double *wp = S.w_pref_m[gb];
    int q0 = (int)(n_quads * wp[tid] + 0.5);
    int q1 = (int)(n_quads * wp[tid + 1] + 0.5);
    if (q0 >= q1) return;

    if (st->M >= 24 && (st->M % 12) == 0) {
        // L2-tiled multi-row-block co-exec (M=24, 48): keeps ~200 KB weight tile L2-resident across all row blocks!
        int qblk = (st->K >= 6144) ? S.qblk_large : S.qblk_small;
        if (st->fmt == 1 && S.m48_fused8 && (st->M % 8) == 0) {
            int n8 = st->M / 8;
            for (int qb = q0; qb < q1; qb += qblk) {
                int qe = (qb + qblk < q1) ? (qb + qblk) : q1;
                for (int p8 = 0; p8 < n8; p8++) {
                    int s0 = p8 * 2, s1 = s0 + 1;
                    int ct0 = (s0 / 3) * 576 + (s0 % 3) * 64;
                    int ct1 = (s1 / 3) * 576 + (s1 % 3) * 64;
                    chain_q4_m4_rb2(st, qb, qe, p8 * 4, ct0, ct1);
                }
            }
            dsb_sy();
            return;
        }
        if (st->fmt == 2 && S.q4g32_fused8 && (st->M % 8) == 0) {
            int n8 = st->M / 8;
            for (int qb = q0; qb < q1; qb += qblk) {
                int qe = (qb + qblk < q1) ? (qb + qblk) : q1;
                for (int p8 = 0; p8 < n8; p8++) {
                    int s0 = p8 * 2, s1 = s0 + 1;
                    int ct0 = (s0 / 3) * 576 + (s0 % 3) * 64;
                    int ct1 = (s1 / 3) * 576 + (s1 % 3) * 64;
                    chain_q4_g32_m4_rb2(st, qb, qe, p8 * 4, ct0, ct1);
                }
            }
            dsb_sy();
            return;
        }
        int nrb = st->M / 12;
        for (int qb = q0; qb < q1; qb += qblk) {
            int qe = (qb + qblk < q1) ? (qb + qblk) : q1;
            for (int rb = 0; rb < nrb; rb++) {
                int mp_off = rb * 6;
                int ct_off = rb * 576;
                if (st->fmt == 3)      chain_q2_m6_rb(st, qb, qe, mp_off, ct_off);
                else if (st->fmt == 2) chain_q4_g32_m6_rb(st, qb, qe, mp_off, ct_off);
                else if (st->fmt == 1) chain_q4_m6_rb(st, qb, qe, mp_off, ct_off);
                else                   chain_q8_m6_rb(st, qb, qe, mp_off, ct_off);
            }
        }
        dsb_sy();
        return;
    }

    if (st->fmt == 3) {
        if (mpairs == 6)      chain_q2_m6(st, q0, q1);
        else if (mpairs == 5) chain_q2_m5(st, q0, q1);
        else if (mpairs == 4) chain_q2_m4(st, q0, q1);
        else if (mpairs == 2) chain_q2_m2(st, q0, q1);
        else if (mpairs == 1) chain_q2_m1(st, q0, q1);
        else                  chain_q2_m3(st, q0, q1);
    } else if (st->fmt == 2) {
        if (mpairs == 6) {
            if (S.q4g32_fused8) {
                int qblk = (st->K >= 6144) ? S.qblk_large : S.qblk_small;
                for (int qb = q0; qb < q1; qb += qblk) {
                    int qe = (qb + qblk < q1) ? (qb + qblk) : q1;
                    chain_q4_g32_m4_rb2(st, qb, qe, 0, 0, 64);
                    chain_q4_g32_m2_off(st, qb, qe, 4, 128);
                }
            } else {
                chain_q4_g32_m6(st, q0, q1);
            }
        }
        else if (mpairs == 5) chain_q4_g32_m5(st, q0, q1);
        else if (mpairs == 4) chain_q4_g32_m4(st, q0, q1);
        else if (mpairs == 2) chain_q4_g32_m2(st, q0, q1);
        else if (mpairs == 1) chain_q4_g32_m1(st, q0, q1);
        else                  chain_q4_g32_m3(st, q0, q1);
    } else if (st->fmt == 1) {
        if (mpairs == 6) {
            if (S.m12_fused8) {
                int qblk = (st->K >= 6144) ? S.qblk_large : S.qblk_small;
                for (int qb = q0; qb < q1; qb += qblk) {
                    int qe = (qb + qblk < q1) ? (qb + qblk) : q1;
                    chain_q4_m4_rb2(st, qb, qe, 0, 0, 64);
                    chain_q4_m2_off(st, qb, qe, 4, 128);
                }
            } else {
                chain_q4_m6(st, q0, q1);
            }
        }
        else if (mpairs == 5) chain_q4_m5(st, q0, q1);
        else if (mpairs == 4) chain_q4_m4(st, q0, q1);
        else if (mpairs == 2) chain_q4_m2(st, q0, q1);
        else if (mpairs == 1) chain_q4_m1(st, q0, q1);
        else                  chain_q4_m3(st, q0, q1);
    } else {
        if (mpairs == 6)      chain_q8_m6(st, q0, q1);
        else if (mpairs == 5) chain_q8_m5(st, q0, q1);
        else if (mpairs == 4) chain_q8_m4(st, q0, q1);
        else if (mpairs == 2) chain_q8_m2(st, q0, q1);
        else if (mpairs == 1) chain_q8_m1(st, q0, q1);
        else                  chain_q8_m3(st, q0, q1);
    }
    dsb_sy();
}

// NEON-vectorized 7-way parallel 64B-burst linear copy from GPU C-tile coherent output -> NPU DDR ct!
// Both gu (direct C-tile) and dn (GPU Split-K reduced -> C-tile) output exact NPU C-tile layout!
static void chain_gpu_scatter_ct(const TriPiChainStep *st, int tid, int nt) {
    int ng_gpu = st->gpu_N / 48;
    int grp0 = st->gpu_n0 / 48;
    int gstride = st->gstride;
    int M = st->M;
    int full_ct = (M >= 12 && (M % 12) == 0);
    const uint8_t *src_base = (const uint8_t *)S.gc_out.map;
    uint8_t *dst_base = (uint8_t *)st->ct;

    if (full_ct) {
        // Partition contiguous C-tile by 64B cache line so ALL 7 A720 cores help on 2-group down proj!
        size_t total_lines = ((size_t)ng_gpu * (size_t)gstride * 4) / 64;
        size_t l0 = (total_lines * (size_t)tid) / (size_t)nt;
        size_t l1 = (total_lines * (size_t)(tid + 1)) / (size_t)nt;
        if (l0 >= l1) return;
        size_t off0 = l0 * 64;
        size_t nbytes = (l1 - l0) * 64;
        const uint8_t *src = src_base + off0;
        uint8_t *dst = dst_base + (size_t)grp0 * (size_t)gstride * 4 + off0;
        for (size_t off = 0; off < nbytes; off += 64) {
            uint8x16_t v0 = vld1q_u8(src + off +  0), v1 = vld1q_u8(src + off + 16);
            uint8x16_t v2 = vld1q_u8(src + off + 32), v3 = vld1q_u8(src + off + 48);
            vst1q_u8(dst + off +  0, v0); vst1q_u8(dst + off + 16, v1);
            vst1q_u8(dst + off + 32, v2); vst1q_u8(dst + off + 48, v3);
            line_clean(dst + off);
        }
    } else {
        int g0 = (ng_gpu * tid) / nt;
        int g1 = (ng_gpu * (tid + 1)) / nt;
        if (g0 >= g1) return;
        // M < 12: copy only active rt*64 floats per s3 slice (256B*rt per slice, contiguous!)
        size_t slice_bytes = (size_t)st->rt * 256;
        for (int gl = g0; gl < g1; gl++) {
            const uint8_t *sg = src_base + (size_t)gl * (size_t)gstride * 4;
            uint8_t *dg = dst_base + (size_t)(grp0 + gl) * (size_t)gstride * 4;
            for (int s3 = 0; s3 < 3; s3++) {
                const uint8_t *ss = sg + (size_t)s3 * 768;
                uint8_t *ds = dg + (size_t)s3 * 768;
                for (size_t off = 0; off < slice_bytes; off += 64) {
                    uint8x16_t v0 = vld1q_u8(ss + off +  0), v1 = vld1q_u8(ss + off + 16);
                    uint8x16_t v2 = vld1q_u8(ss + off + 32), v3 = vld1q_u8(ss + off + 48);
                    vst1q_u8(ds + off +  0, v0); vst1q_u8(ds + off + 16, v1);
                    vst1q_u8(ds + off + 32, v2); vst1q_u8(ds + off + 48, v3);
                    line_clean(ds + off);
                }
            }
        }
    }
    dsb_sy();
}

static void worker_run_chain(WorkerState *w) {
    int tid = w->tid, nt = S.nt;
    double my_comp_ms = 0.0;
    if (tid == 0) {
        S.chain_stats = (TriPiChainStats){0};
        for (int i = 0; i < MAX_THREADS; i++) S.worker_comp_acc[i] = 0.0;
        for (int s = 0; s < S.chain_nsteps; s++) {
            // 1. Poll pending NPU REQ lines (pending-TEC bitmap avoids re-invalidating ready TECs + throttles clock checks!)
            double tw0 = now_s();
            int nreq = S.chain_nreq;
            volatile int32_t *req = S.chain_req;
            int ok = 0;
            uint32_t pending = (nreq >= 32) ? 0xFFFFFFFFu : ((nreq <= 0) ? 0u : ((1u << nreq) - 1u));
            uint32_t spins = 0;
            while (pending) {
                uint32_t mask = pending;
                while (mask) {
                    int i = __builtin_ctz(mask);
                    mask &= (mask - 1u);
                    line_inval((const void *)(req + i * 16));
                }
                dsb_sy();
                mask = pending;
                while (mask) {
                    int i = __builtin_ctz(mask);
                    mask &= (mask - 1u);
                    if (req[i * 16] == 1) pending &= ~(1u << i);
                }
                if (!pending) { ok = 1; break; }
                if (__atomic_load_n(&S.chain_cancel, __ATOMIC_ACQUIRE)) { ok = 0; break; }
                if ((++spins & 63u) == 0u) {
                    if (now_s() - tw0 > 15.0) { ok = 0; break; }
                }
            }
            if (nreq <= 0) ok = 1;
            if (!ok) {
                S.chain_stats.err = s + 1;
                if (S.prep_a520_in_chain) {
                    S.prep_a520_step = -1;
                    __atomic_fetch_add(&S.prep_a520_gen, 1, __ATOMIC_RELEASE);
                    while (__atomic_load_n(&S.prep_a520_exited, __ATOMIC_ACQUIRE) < 3) {}
                    S.prep_a520_in_chain = 0;
                }
                if (S.use_a520_vk && S.vk_thr_ready && S.gc_cur_cbs != NULL) {
                    S.vk_step_idx = -1;
                    __atomic_fetch_add(&S.vk_step_gen, 1, __ATOMIC_RELEASE);
                    while (__atomic_load_n(&S.vk_chain_active, __ATOMIC_ACQUIRE) > 0) {}
                }
                S.chain_step_idx = -1;
                __atomic_fetch_add(&S.chain_step_gen, 1, __ATOMIC_RELEASE);
                return;
            }
            // Clear REQ lines in DDR before next step
            for (int i = 0; i < nreq; i++) {
                req[i * 16] = 0;
                line_clean((const void *)(req + i * 16));
            }
            dsb_sy();
            double tw1 = now_s();
            double d_wait = (tw1 - tw0) * 1e3;
            S.chain_stats.wait_ms += d_wait;
            int knd = S.chain_steps[s].kind & 3;
            S.chain_stats.kind_wait_ms[knd] += d_wait;

            /* P0-4: If a previous step (or prior chain) hit a GPU error/timeout, drain
             * remaining NPU doorbells without touching GPU resources so the NPU graph
             * finishes cleanly instead of hanging until timeout. */
            if (__atomic_load_n(&S.gc_faulted, __ATOMIC_ACQUIRE)) {
                __atomic_store_n(&S.chain_gpu_err, 1, __ATOMIC_RELEASE);
                if (S.chain_stats.err == 0) S.chain_stats.err = -(s + 1);
            }
            if (__atomic_load_n(&S.chain_gpu_err, __ATOMIC_ACQUIRE)) {
                S.chain_ack[0] = 1;
                line_clean((const void *)S.chain_ack);
                dsb_sy();
                S.chain_stats.steps_done = s + 1;
                continue;
            }

            // 2. Dispatch step s to all workers
            S.chain_step_idx = s;
            __atomic_store_n(&S.chain_prep_next_g, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&S.chain_copy_done, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&S.chain_comp_done, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&S.chain_gpu_ready, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&S.chain_scat_done, 0, __ATOMIC_RELAXED);
            if (S.prep_a520_in_chain) {
                __atomic_store_n(&S.prep_a520_done, 0, __ATOMIC_RELAXED);
                S.prep_a520_step = s;
                __atomic_fetch_add(&S.prep_a520_gen, 1, __ATOMIC_RELEASE);
            }
            __atomic_fetch_add(&S.chain_step_gen, 1, __ATOMIC_RELEASE);

            const TriPiChainStep *st = &S.chain_steps[s];
            int use_gc = (st->gpu_N > 0 && S.use_gpu_chain && S.gc_cur_cbs && S.gc_cur_cbs[s] != VK_NULL_HANDLE);
            chain_prep_a(st, 0, nt);
            __atomic_fetch_add(&S.chain_copy_done, 1, __ATOMIC_RELEASE);
            while (__atomic_load_n(&S.chain_copy_done, __ATOMIC_ACQUIRE) < nt) {}
            if (S.prep_a520_in_chain) {
                while (__atomic_load_n(&S.prep_a520_done, __ATOMIC_ACQUIRE) < 3) {}
            }
            if (st->kind == 3 && S.dn_sparse_thresh > 0.0f) {
                int nb = st->K / 32, nb2 = nb / 2, M = st->M;
                float thr = S.dn_sparse_thresh / 127.0f;
                for (int b2 = 0; b2 < nb2; b2++) {
                    int ba = b2 * 2, bb = ba + 1;
                    float mx = 0.0f;
                    for (int m = 0; m < M; m++) {
                        float s0 = S.chain_xs[(size_t)m * nb + ba];
                        float s1 = S.chain_xs[(size_t)m * nb + bb];
                        if (s0 > mx) mx = s0;
                        if (s1 > mx) mx = s1;
                    }
                    uint8_t sk = (mx < thr) ? 1 : 0;
                    S.chain_blk_skip[b2] = sk;
                    S.dn_blks_skipped += sk;
                }
                S.dn_blks_total += nb2;
            }
            double tc0 = now_s();
            S.chain_stats.copy_ms += (tc0 - tw1) * 1e3;

            double t_sub0 = tc0;
            if (use_gc) {
                if (S.use_a520_vk && S.vk_thr_ready) {
                    // Hand off Vulkan submit + flag-poll to dedicated cpu1 (A520) -> Worker 0 starts GEMM immediately!
                    dsb_sy();
                    S.vk_step_idx = s;
                    __atomic_fetch_add(&S.vk_step_gen, 1, __ATOMIC_RELEASE);
                } else {
                    // Flush all 7 cores' writes to HOST_COHERENT gc_xq/gc_xs and launch Mali-G720 (~16 us!)
                    volatile uint32_t *gflag = (volatile uint32_t *)S.gc_flag.map;
                    *gflag = 0;
                    dsb_sy();
                    VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&S.gc_cur_cbs[s] };
                    pthread_mutex_lock(&g_vk_q_mu);
                    VkResult svr = vkQueueSubmit(S.q, 1, &sbi, S.gc_use_fence ? S.gc_fence : VK_NULL_HANDLE);
                    pthread_mutex_unlock(&g_vk_q_mu);
                    if (svr != VK_SUCCESS) {
                        cix_vk_log(TRIPI_VK_ERR_VK_CALL, svr, "vkQueueSubmit(chain)", __LINE__);
                        __atomic_store_n(&S.gc_faulted, 1, __ATOMIC_RELEASE);
                        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, "vkQueueSubmit(chain) error");
                        __atomic_store_n(&S.chain_gpu_err, 1, __ATOMIC_RELEASE);
                        if (S.chain_stats.err == 0) S.chain_stats.err = -(s + 1);
                        __atomic_store_n(&S.chain_gpu_ready, 1, __ATOMIC_RELEASE);
                    }
                    t_sub0 = now_s();
                    S.chain_stats.gpu_submit_ms += (t_sub0 - tc0) * 1e3;
                }
            }

            chain_comp_step(st, 0, nt);
            __atomic_fetch_add(&S.chain_comp_done, 1, __ATOMIC_RELEASE);
            double t_cpu_end = now_s();
            double d_my = (t_cpu_end - t_sub0) * 1e3;
            S.chain_stats.cpu_only_ms += d_my;
            my_comp_ms += d_my;

            if (use_gc) {
                double tgw0 = t_cpu_end;
                if (S.use_a520_vk && S.vk_thr_ready) {
                    while (__atomic_load_n(&S.chain_gpu_ready, __ATOMIC_ACQUIRE) == 0) {}
                } else if (!__atomic_load_n(&S.chain_gpu_err, __ATOMIC_ACQUIRE)) {
                    if (S.gc_use_fence) {
                        VkResult fvr;
                        uint32_t fspins = 0;
                        double tf0 = now_s();
                        while ((fvr = vkGetFenceStatus(S.dev, S.gc_fence)) == VK_NOT_READY) {
                            if ((++fspins & 4095u) == 0u && (now_s() - tf0) > 4.0) {
                                fvr = VK_TIMEOUT;
                                break;
                            }
                        }
                        if (fvr != VK_SUCCESS) {
                            cix_vk_log(TRIPI_VK_ERR_VK_CALL, fvr, "vkGetFenceStatus(chain)", __LINE__);
                            __atomic_store_n(&S.gc_faulted, 1, __ATOMIC_RELEASE);
                            cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, "vkGetFenceStatus(chain) timeout/error");
                            __atomic_store_n(&S.chain_gpu_err, 1, __ATOMIC_RELEASE);
                        } else {
                            VkResult rvr = vkResetFences(S.dev, 1, &S.gc_fence);
                            if (rvr != VK_SUCCESS) {
                                cix_vk_log(TRIPI_VK_ERR_VK_CALL, rvr, "vkResetFences(chain)", __LINE__);
                                __atomic_store_n(&S.gc_faulted, 1, __ATOMIC_RELEASE);
                                cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, "vkResetFences(chain) error");
                                __atomic_store_n(&S.chain_gpu_err, 1, __ATOMIC_RELEASE);
                            }
                        }
                    } else {
                        volatile uint32_t *gflag = (volatile uint32_t *)S.gc_flag.map;
                        uint32_t want = (uint32_t)(s + 1);
                        uint32_t fspins = 0;
                        double tf0 = now_s();
                        while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != want) {
                            if ((++fspins & 4095u) == 0u && (now_s() - tf0) > 4.0) {
                                cix_vk_log(TRIPI_VK_ERR_VK_CALL, VK_TIMEOUT, "gpu_flag_wait(chain)", __LINE__);
                                __atomic_store_n(&S.gc_faulted, 1, __ATOMIC_RELEASE);
                                cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, "gpu_flag_wait(chain) timeout");
                                __atomic_store_n(&S.chain_gpu_err, 1, __ATOMIC_RELEASE);
                                break;
                            }
                        }
                    }
                    __atomic_store_n(&S.chain_gpu_ready, 1, __ATOMIC_RELEASE);
                }
                double tgw1 = now_s();
                S.chain_stats.gpu_wait_ms += (tgw1 - tgw0) * 1e3;
                S.chain_stats.gpu_steps += 1;

                if (__atomic_load_n(&S.chain_gpu_err, __ATOMIC_ACQUIRE)) {
                    if (S.chain_stats.err == 0) S.chain_stats.err = -(s + 1);
                } else {
                    chain_gpu_scatter_ct(st, 0, nt);
                }
                __atomic_fetch_add(&S.chain_scat_done, 1, __ATOMIC_RELEASE);
                while (__atomic_load_n(&S.chain_scat_done, __ATOMIC_ACQUIRE) < nt) {}
                while (__atomic_load_n(&S.chain_comp_done, __ATOMIC_ACQUIRE) < nt) {}
                S.chain_stats.gpu_scatter_ms += (now_s() - tgw1) * 1e3;
            } else {
                while (__atomic_load_n(&S.chain_comp_done, __ATOMIC_ACQUIRE) < nt) {}
            }
            double tc1 = now_s();
            double d_comp = (tc1 - tc0) * 1e3;
            S.chain_stats.comp_ms += d_comp;
            S.chain_stats.kind_comp_ms[knd] += d_comp;

            // 3. Ring NPU ACK doorbell in DDR!
            S.chain_ack[0] = 1;
            line_clean((const void *)S.chain_ack);
            dsb_sy();
            S.chain_stats.steps_done = s + 1;
        }
        // Signal chain end to helper threads (and put dedicated cpu1 A520 Vulkan thread back to futex sleep!)
        if (S.prep_a520_in_chain) {
            S.prep_a520_step = -1;
            __atomic_fetch_add(&S.prep_a520_gen, 1, __ATOMIC_RELEASE);
            while (__atomic_load_n(&S.prep_a520_exited, __ATOMIC_ACQUIRE) < 3) {}
            S.prep_a520_in_chain = 0;
        }
        if (S.use_a520_vk && S.vk_thr_ready && S.gc_cur_cbs != NULL) {
            S.vk_step_idx = -1;
            __atomic_fetch_add(&S.vk_step_gen, 1, __ATOMIC_RELEASE);
            while (__atomic_load_n(&S.vk_chain_active, __ATOMIC_ACQUIRE) != 0) {}
            S.chain_stats.gpu_submit_ms = S.vk_sub_ms_acc;
        }
        S.worker_comp_acc[0] = my_comp_ms;
        S.chain_step_idx = -1;
        __atomic_fetch_add(&S.chain_step_gen, 1, __ATOMIC_RELEASE);
        for (int i = 0; i < nt && i < 8; i++) S.chain_stats.worker_comp_ms[i] = S.worker_comp_acc[i];
    } else {
        int last_sg = 0;
        while (1) {
            int sg;
            while ((sg = __atomic_load_n(&S.chain_step_gen, __ATOMIC_ACQUIRE)) == last_sg) {}
            last_sg = sg;
            int s = S.chain_step_idx;
            if (s < 0) return;
            const TriPiChainStep *st = &S.chain_steps[s];
            int use_gc = (st->gpu_N > 0 && S.use_gpu_chain && S.gc_cur_cbs && S.gc_cur_cbs[s] != VK_NULL_HANDLE);
            chain_prep_a(st, tid, nt);
            __atomic_fetch_add(&S.chain_copy_done, 1, __ATOMIC_RELEASE);
            while (__atomic_load_n(&S.chain_copy_done, __ATOMIC_ACQUIRE) < nt) {}
            double t_wc0 = now_s();
            chain_comp_step(st, tid, nt);
            my_comp_ms += (now_s() - t_wc0) * 1e3;
            S.worker_comp_acc[tid] = my_comp_ms;
            __atomic_fetch_add(&S.chain_comp_done, 1, __ATOMIC_RELEASE);
            if (use_gc) {
                while (__atomic_load_n(&S.chain_gpu_ready, __ATOMIC_ACQUIRE) == 0) {}
                if (!__atomic_load_n(&S.chain_gpu_err, __ATOMIC_ACQUIRE)) {
                    chain_gpu_scatter_ct(st, tid, nt);
                }
                __atomic_fetch_add(&S.chain_scat_done, 1, __ATOMIC_RELEASE);
            }
        }
    }
}

// =========================================================================
// WORKER KERNEL 3: CPU-Offloaded MTP Drafter Head (71.3 MB [262144 x 256])
// =========================================================================
static void worker_run_mtp_head_range(WorkerState *w, int r_base, int n_rows) {
    int K = S.mtp_K, nb = S.mtp_nb, rb = S.mtp_row_bytes;
    int r0 = r_base + (int)(n_rows * S.w_pref[w->tid] + 0.5);
    int r1 = r_base + (int)(n_rows * S.w_pref[w->tid + 1] + 0.5);
    const int8_t *xr = S.mtp_xq;
    const float *xsr = S.mtp_xs;

    float bv = -3.4e38f;
    int32_t bi = 0;
    double sum_e = 0.0;

    if (S.mtp_q4 && nb == 8) {
        // 4-bit Q4_g64 USDOT path (35.6 MB = 2x smaller! All 16 X vecs + scales/offsets resident in regs!)
        const int8_t *xq4 = S.mtp_xq4;
        int8x16_t x0  = vld1q_s8(xq4 +   0), x1  = vld1q_s8(xq4 +  16);
        int8x16_t x2  = vld1q_s8(xq4 +  32), x3  = vld1q_s8(xq4 +  48);
        int8x16_t x4  = vld1q_s8(xq4 +  64), x5  = vld1q_s8(xq4 +  80);
        int8x16_t x6  = vld1q_s8(xq4 +  96), x7  = vld1q_s8(xq4 + 112);
        int8x16_t x8  = vld1q_s8(xq4 + 128), x9  = vld1q_s8(xq4 + 144);
        int8x16_t x10 = vld1q_s8(xq4 + 160), x11 = vld1q_s8(xq4 + 176);
        int8x16_t x12 = vld1q_s8(xq4 + 192), x13 = vld1q_s8(xq4 + 208);
        int8x16_t x14 = vld1q_s8(xq4 + 224), x15 = vld1q_s8(xq4 + 240);
        const uint8x16_t vmask = vdupq_n_u8(0x0F);
        float32x4_t vxm  = vld1q_f32(S.mtp_xs4);
        float32x4_t vxof = vld1q_f32(S.mtp_xoff4);

        for (int r = r0; r < r1; r++) {
            const uint8_t *p = S.mtp_w_packed + (size_t)r * 136;
            __builtin_prefetch(p + 544, 0, 0);
            __builtin_prefetch(p + 672, 0, 0);

            uint8x16_t b0 = vld1q_u8(p +   0), b1 = vld1q_u8(p +  16);
            uint8x16_t b2 = vld1q_u8(p +  32), b3 = vld1q_u8(p +  48);
            int32x4_t s0 = vusdotq_s32(vusdotq_s32(vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), vandq_u8(b0, vmask), x0), vandq_u8(b1, vmask), x1), vandq_u8(b2, vmask), x2), vandq_u8(b3, vmask), x3);
            int32x4_t s2 = vusdotq_s32(vusdotq_s32(vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), vshrq_n_u8(b0, 4), x8),  vshrq_n_u8(b1, 4), x9),  vshrq_n_u8(b2, 4), x10), vshrq_n_u8(b3, 4), x11);

            uint8x16_t b4 = vld1q_u8(p +  64), b5 = vld1q_u8(p +  80);
            uint8x16_t b6 = vld1q_u8(p +  96), b7 = vld1q_u8(p + 112);
            int32x4_t s1 = vusdotq_s32(vusdotq_s32(vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), vandq_u8(b4, vmask), x4), vandq_u8(b5, vmask), x5), vandq_u8(b6, vmask), x6), vandq_u8(b7, vmask), x7);
            int32x4_t s3 = vusdotq_s32(vusdotq_s32(vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), vshrq_n_u8(b4, 4), x12), vshrq_n_u8(b5, 4), x13), vshrq_n_u8(b6, 4), x14), vshrq_n_u8(b7, 4), x15);

            int32x4_t q4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            float32x4_t ws4 = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 128)));
            float acc = vaddvq_f32(vmulq_f32(vfmaq_f32(vxof, vcvtq_f32_s32(q4), vxm), ws4));

            if (__builtin_expect(acc > bv, 0)) {
                if (sum_e > 0.0) {
                    float d = bv - acc;
                    sum_e = (d > -20.0f) ? (sum_e * (double)expf(d)) : 0.0;
                }
                bv = acc; bi = r;
                sum_e += 1.0;
            } else {
                float d = acc - bv;
                if (__builtin_expect(d > -16.0f, 0)) sum_e += (double)expf(d);
            }
        }
    } else if (nb == 8) {
        // Fast specialized K=256 path: keep ALL 16 X vectors + 2 scale vectors resident in NEON registers!
        int8x16_t x0  = vld1q_s8(xr +   0), x1  = vld1q_s8(xr +  16);
        int8x16_t x2  = vld1q_s8(xr +  32), x3  = vld1q_s8(xr +  48);
        int8x16_t x4  = vld1q_s8(xr +  64), x5  = vld1q_s8(xr +  80);
        int8x16_t x6  = vld1q_s8(xr +  96), x7  = vld1q_s8(xr + 112);
        int8x16_t x8  = vld1q_s8(xr + 128), x9  = vld1q_s8(xr + 144);
        int8x16_t x10 = vld1q_s8(xr + 160), x11 = vld1q_s8(xr + 176);
        int8x16_t x12 = vld1q_s8(xr + 192), x13 = vld1q_s8(xr + 208);
        int8x16_t x14 = vld1q_s8(xr + 224), x15 = vld1q_s8(xr + 240);
        float32x4_t vx0 = vld1q_f32(xsr + 0);
        float32x4_t vx1 = vld1q_f32(xsr + 4);

        for (int r = r0; r < r1; r++) {
            const uint8_t *p = S.mtp_w_packed + (size_t)r * 272;
            __builtin_prefetch(p + 1088, 0, 0);
            __builtin_prefetch(p + 1216, 0, 0);
            const int8_t *wr = (const int8_t *)p;
            float16x8_t ws16 = vld1q_f16((const __fp16 *)(p + 256));

            int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr +   0), x0),  vld1q_s8(wr +  16), x1);
            int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr +  32), x2),  vld1q_s8(wr +  48), x3);
            int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr +  64), x4),  vld1q_s8(wr +  80), x5);
            int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr +  96), x6),  vld1q_s8(wr + 112), x7);
            int32x4_t q0 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            float32x4_t accv = vmulq_f32(vcvtq_f32_s32(q0), vmulq_f32(vcvt_f32_f16(vget_low_f16(ws16)), vx0));

            int32x4_t s4 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + 128), x8),  vld1q_s8(wr + 144), x9);
            int32x4_t s5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + 160), x10), vld1q_s8(wr + 176), x11);
            int32x4_t s6 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + 192), x12), vld1q_s8(wr + 208), x13);
            int32x4_t s7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + 224), x14), vld1q_s8(wr + 240), x15);
            int32x4_t q1 = vpaddq_s32(vpaddq_s32(s4, s5), vpaddq_s32(s6, s7));
            accv = vfmaq_f32(accv, vcvtq_f32_s32(q1), vmulq_f32(vcvt_f32_f16(vget_high_f16(ws16)), vx1));

            float acc = vaddvq_f32(accv);
            if (__builtin_expect(acc > bv, 0)) {
                if (sum_e > 0.0) {
                    float d = bv - acc;
                    sum_e = (d > -20.0f) ? (sum_e * (double)expf(d)) : 0.0;
                }
                bv = acc; bi = r;
                sum_e += 1.0;
            } else {
                float d = acc - bv;
                if (__builtin_expect(d > -16.0f, 0)) sum_e += (double)expf(d);
            }
        }
    } else {
        for (int r = r0; r < r1; r++) {
            const uint8_t *p = S.mtp_w_packed + (size_t)r * rb;
            const int8_t *wr = (const int8_t *)p;
            const __fp16 *sr = (const __fp16 *)(p + K);
            float32x4_t vacc = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; b += 4) {
                int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + (b+0)*32), vld1q_s8(xr + (b+0)*32)), vld1q_s8(wr + (b+0)*32 + 16), vld1q_s8(xr + (b+0)*32 + 16));
                int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + (b+1)*32), vld1q_s8(xr + (b+1)*32)), vld1q_s8(wr + (b+1)*32 + 16), vld1q_s8(xr + (b+1)*32 + 16));
                int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + (b+2)*32), vld1q_s8(xr + (b+2)*32)), vld1q_s8(wr + (b+2)*32 + 16), vld1q_s8(xr + (b+2)*32 + 16));
                int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + (b+3)*32), vld1q_s8(xr + (b+3)*32)), vld1q_s8(wr + (b+3)*32 + 16), vld1q_s8(xr + (b+3)*32 + 16));
                int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                vacc = vfmaq_f32(vacc, vcvtq_f32_s32(sum4), vmulq_f32(vcvt_f32_f16(vld1_f16(sr + b)), vld1q_f32(xsr + b)));
            }
            float acc = vaddvq_f32(vacc);
            if (__builtin_expect(acc > bv, 0)) {
                if (sum_e > 0.0) {
                    float d = bv - acc;
                    sum_e = (d > -20.0f) ? (sum_e * (double)expf(d)) : 0.0;
                }
                bv = acc; bi = r;
                sum_e += 1.0;
            } else {
                float d = acc - bv;
                if (__builtin_expect(d > -16.0f, 0)) sum_e += (double)expf(d);
            }
        }
    }
    w->mtp_max = bv;
    w->mtp_id  = bi;
    w->mtp_sum = sum_e;
}

static void worker_run_mtp_head(WorkerState *w) {
    int base = S.mtp_run_base;
    int n = (S.mtp_run_n > 0) ? S.mtp_run_n : S.mtp_vocab;
    worker_run_mtp_head_range(w, base, n);
}

// =========================================================================
// WORKER KERNEL 4: 100% Native C/NEON 4-Layer MTP Speculative Drafter Chain
// =========================================================================
static inline void mf_barrier(int *local_sense) {
    int s = !(*local_sense);
    *local_sense = s;
    if (__atomic_add_fetch(&S.mf_bar_cnt, 1, __ATOMIC_ACQ_REL) == S.nt) {
        __atomic_store_n(&S.mf_bar_cnt, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&S.mf_bar_sense, s, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&S.mf_bar_sense, __ATOMIC_ACQUIRE) != s) {}
    }
}

static inline void mf_quant_q8_g64(const float *x, int K, int8_t *xq, float *xs, float *xoff) {
    int ng = K / 64;
    for (int g = 0; g < ng; g++) {
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int j = 0; j < 64; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + g * 64 + j)));
        float sc = vmaxvq_f32(vmax) / 127.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        xs[g] = sc;
        float32x4_t vinv = vdupq_n_f32(inv);
        int32_t s_acc = 0;
        for (int j = 0; j < 64; j += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + g * 64 + j +  0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + g * 64 + j +  4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + g * 64 + j +  8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + g * 64 + j + 12), vinv));
            int8x16_t q16 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                        vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
            vst1q_s8(xq + g * 64 + j, q16);
            s_acc += vaddlvq_s8(q16);
        }
        xoff[g] = -8.0f * (float)s_acc * sc;
    }
}

static inline void mf_quant_q8(const float *x, int K, int8_t *xq, float *xs) {
    int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + b * 32 + j)));
        float amax = vmaxvq_f32(vmax);
        float sc = amax / 127.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        xs[b] = sc;
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int j = 0; j < 32; j += 8) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + b * 32 + j + 0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + b * 32 + j + 4), vinv));
            vst1_s8(xq + b * 32 + j, vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))));
        }
    }
}

static inline void mf_rms_norm(const float *x, const float *w, int n, float eps, float *out) {
    float32x4_t s = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) { float32x4_t v = vld1q_f32(x + i); s = vfmaq_f32(s, v, v); }
    float inv = 1.0f / sqrtf(vaddvq_f32(s) / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    if (w) {
        for (int i = 0; i < n; i += 4) vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    } else {
        for (int i = 0; i < n; i += 4) vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vinv));
    }
}

static inline void mf_gemv_q8(const int8_t *wq, const __fp16 *ws, const int8_t *xq, const float *xs,
                              int N, int K, float *y, int tid) {
    int nb = K / 32;
    int r0 = (int)(N * S.w_pref[tid] + 0.5);
    int r1 = (int)(N * S.w_pref[tid + 1] + 0.5);
    for (int r = r0; r < r1; r++) {
        const int8_t *wr = wq + (size_t)r * K;
        const __fp16 *sr = ws + (size_t)r * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            int32x4_t s = vdupq_n_s32(0);
            s = vdotq_s32(s, vld1q_s8(wr + b * 32),      vld1q_s8(xq + b * 32));
            s = vdotq_s32(s, vld1q_s8(wr + b * 32 + 16), vld1q_s8(xq + b * 32 + 16));
            acc += (float)vaddvq_s32(s) * ((float)sr[b] * xs[b]);
        }
        y[r] = acc;
    }
}

static inline void mf_burst_copy_f32(const float *src, float *dst, int n_floats) {
    size_t nb = (size_t)n_floats * 4;
    tripi_inval((void *)src, nb);
    const uint8_t *s = (const uint8_t *)src;
    uint8_t *d = (uint8_t *)dst;
    for (size_t off = 0; off < nb; off += 64) {
        uint8x16_t v0 = vld1q_u8(s + off +  0);
        uint8x16_t v1 = vld1q_u8(s + off + 16);
        uint8x16_t v2 = vld1q_u8(s + off + 32);
        uint8x16_t v3 = vld1q_u8(s + off + 48);
        vst1q_u8(d + off +  0, v0);
        vst1q_u8(d + off + 16, v1);
        vst1q_u8(d + off + 32, v2);
        vst1q_u8(d + off + 48, v3);
    }
}

static inline void mf_burst_copy_f16_to_f32(const uint16_t *src, float *dst, int n_elems) {
    size_t nb = (size_t)n_elems * 2;
    tripi_inval((void *)src, nb);
    uint16_t tmp[512] __attribute__((aligned(64)));
    const uint8_t *s = (const uint8_t *)src;
    uint8_t *d = (uint8_t *)tmp;
    for (size_t off = 0; off < nb; off += 64) {
        uint8x16_t v0 = vld1q_u8(s + off +  0), v1 = vld1q_u8(s + off + 16);
        uint8x16_t v2 = vld1q_u8(s + off + 32), v3 = vld1q_u8(s + off + 48);
        vst1q_u8(d + off +  0, v0); vst1q_u8(d + off + 16, v1);
        vst1q_u8(d + off + 32, v2); vst1q_u8(d + off + 48, v3);
    }
    const __fp16 *h = (const __fp16 *)tmp;
    for (int i = 0; i < n_elems; i += 8) {
        float16x8_t vh = vld1q_f16(h + i);
        vst1q_f32(dst + i + 0, vcvt_f32_f16(vget_low_f16(vh)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(vh)));
    }
}

static void worker_run_mtp_full_chain(WorkerState *w) {
    int tid = w->tid, nt = S.nt;
    int ls = S.mf_bar_sense;
    double t_kv0 = (tid == 0) ? now_s() : 0.0;

    // 1. Collaboratively burst-copy active target KV rows (L13 local ring + L14 global) ONCE for the entire draft chain!
    int T_loc = S.mf_T_loc, lo_loc = S.mf_lo_loc, ring = S.mf_ring_loc, T_glo = S.mf_T_glo;
    if (S.mf_kv_is_f16) {
        const uint16_t *kl = (const uint16_t *)S.mf_kc_loc_va, *vl = (const uint16_t *)S.mf_vc_loc_va;
        const uint16_t *kg = (const uint16_t *)S.mf_kc_glo_va, *vg = (const uint16_t *)S.mf_vc_glo_va;
        for (int j = tid; j < T_loc; j += nt) {
            int r = (lo_loc + j) % ring;
            mf_burst_copy_f16_to_f32(kl + (size_t)r * 256, S.mf_k_loc + (size_t)j * 256, 256);
            mf_burst_copy_f16_to_f32(vl + (size_t)r * 256, S.mf_v_loc + (size_t)j * 256, 256);
        }
        for (int j = tid; j < T_glo; j += nt) {
            mf_burst_copy_f16_to_f32(kg + (size_t)j * 512, S.mf_k_glo + (size_t)j * 512, 512);
            mf_burst_copy_f16_to_f32(vg + (size_t)j * 512, S.mf_v_glo + (size_t)j * 512, 512);
        }
    } else {
        const float *kl = (const float *)S.mf_kc_loc_va, *vl = (const float *)S.mf_vc_loc_va;
        const float *kg = (const float *)S.mf_kc_glo_va, *vg = (const float *)S.mf_vc_glo_va;
        for (int j = tid; j < T_loc; j += nt) {
            int r = (lo_loc + j) % ring;
            mf_burst_copy_f32(kl + (size_t)r * 256, S.mf_k_loc + (size_t)j * 256, 256);
            mf_burst_copy_f32(vl + (size_t)r * 256, S.mf_v_loc + (size_t)j * 256, 256);
        }
        for (int j = tid; j < T_glo; j += nt) {
            mf_burst_copy_f32(kg + (size_t)j * 512, S.mf_k_glo + (size_t)j * 512, 512);
            mf_burst_copy_f32(vg + (size_t)j * 512, S.mf_v_glo + (size_t)j * 512, 512);
        }
    }
    mf_barrier(&ls);
    if (tid == 0) {
        S.mf_kv_ms = (now_s() - t_kv0) * 1e3;
        S.mf_body_ms = 0.0;
        S.mf_head_ms = 0.0;
    }

    int H = S.mf_H, H_out = S.mf_H_out, FF = S.mf_FF, P = S.mf_pos_P;
    float eps = S.mf_eps;
    float sqH = sqrtf((float)H_out);

    for (int step = 0; step < S.mf_kmax; step++) {
        double ts0 = (tid == 0) ? now_s() : 0.0;

        // Build din = [embed_target(cur_tok) * sqrt(H_out) | h_cur] and quantize
        if (tid == 0) {
            int tok = S.mf_cur_tok;
            const int8_t *eq = S.mf_emb_wq + (size_t)tok * H_out;
            const __fp16 *es = (const __fp16 *)S.mf_emb_ws + (size_t)tok * (H_out / 32);
            for (int b = 0; b < H_out / 32; b++) {
                float sc = (float)es[b] * sqH;
                for (int j = 0; j < 32; j++) S.mf_din[b * 32 + j] = (float)eq[b * 32 + j] * sc;
            }
            memcpy(S.mf_din + H_out, S.mf_h_cur, (size_t)H_out * 4);
            mf_quant_q8(S.mf_din, 2 * H_out, S.mf_xq, S.mf_xs);
        }
        mf_barrier(&ls);

        // pre: [256, 3072]
        mf_gemv_q8(S.mf_pre_wq, S.mf_pre_ws, S.mf_xq, S.mf_xs, H, 2 * H_out, S.mf_x, tid);
        mf_barrier(&ls);

        // 4 MTP layers
        for (int l = 0; l < 4; l++) {
            int hd = S.mf_L[l].hd;
            int qn = S.mf_NH * hd;
            if (tid == 0) {
                float tmp[512];
                mf_rms_norm(S.mf_x, S.mf_L[l].w_in, H, eps, tmp);
                mf_quant_q8(tmp, H, S.mf_xq, S.mf_xs);
            }
            mf_barrier(&ls);

            mf_gemv_q8(S.mf_L[l].q_wq, S.mf_L[l].q_ws, S.mf_xq, S.mf_xs, qn, H, S.mf_q, tid);
            mf_barrier(&ls);

            // 4 attention heads in parallel (tid 0..3)
            if (tid < S.mf_NH) {
                float qh[512] __attribute__((aligned(16)));
                mf_rms_norm(S.mf_q + tid * hd, S.mf_L[l].qnw, hd, eps, qh);
                const float *cs = (S.mf_L[l].is_swa ? S.mf_cs_loc : S.mf_cs_glo) + (size_t)P * hd;
                int half = hd / 2;
                for (int j = 0; j < half; j += 4) {
                    float32x4_t a = vld1q_f32(qh + j), b = vld1q_f32(qh + half + j);
                    float32x4_t c = vld1q_f32(cs + j), s = vld1q_f32(cs + half + j);
                    vst1q_f32(qh + j,        vfmsq_f32(vmulq_f32(a, c), b, s));
                    vst1q_f32(qh + half + j, vfmaq_f32(vmulq_f32(b, c), a, s));
                }
                int T = S.mf_L[l].is_swa ? T_loc : T_glo;
                const float *Kc = S.mf_L[l].is_swa ? S.mf_k_loc : S.mf_k_glo;
                const float *Vc = S.mf_L[l].is_swa ? S.mf_v_loc : S.mf_v_glo;
                float *oh = S.mf_o_attn + tid * hd;
                memset(oh, 0, (size_t)hd * 4);
                float mx = -3.4e38f, sm = 0.0f;
                for (int t = 0; t < T; t++) {
                    const float *kt = Kc + (size_t)t * hd;
                    float32x4_t d0 = vdupq_n_f32(0), d1 = vdupq_n_f32(0);
                    for (int j = 0; j < hd; j += 8) {
                        d0 = vfmaq_f32(d0, vld1q_f32(qh + j),     vld1q_f32(kt + j));
                        d1 = vfmaq_f32(d1, vld1q_f32(qh + j + 4), vld1q_f32(kt + j + 4));
                    }
                    float sc = vaddvq_f32(vaddq_f32(d0, d1)); // Gemma 4 scale = 1.0!
                    float alpha, wv;
                    if (sc > mx) {
                        alpha = (sm > 0.0f) ? expf(mx - sc) : 0.0f;
                        mx = sc;
                        sm = sm * alpha + 1.0f;
                        wv = 1.0f;
                    } else {
                        alpha = 1.0f;
                        wv = expf(sc - mx);
                        sm += wv;
                    }
                    const float *vt = Vc + (size_t)t * hd;
                    float32x4_t va = vdupq_n_f32(alpha), vw = vdupq_n_f32(wv);
                    if (alpha == 1.0f) {
                        for (int j = 0; j < hd; j += 4) vst1q_f32(oh + j, vfmaq_f32(vld1q_f32(oh + j), vld1q_f32(vt + j), vw));
                    } else {
                        for (int j = 0; j < hd; j += 4) vst1q_f32(oh + j, vfmaq_f32(vmulq_f32(vld1q_f32(oh + j), va), vld1q_f32(vt + j), vw));
                    }
                }
                float inv_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                float32x4_t vis = vdupq_n_f32(inv_sm);
                for (int j = 0; j < hd; j += 4) vst1q_f32(oh + j, vmulq_f32(vld1q_f32(oh + j), vis));
            }
            mf_barrier(&ls);

            if (tid == 0) mf_quant_q8(S.mf_o_attn, qn, S.mf_xq, S.mf_xs);
            mf_barrier(&ls);

            mf_gemv_q8(S.mf_L[l].o_wq, S.mf_L[l].o_ws, S.mf_xq, S.mf_xs, H, qn, S.mf_yo, tid);
            mf_barrier(&ls);

            if (tid == 0) {
                float tmp[512];
                mf_rms_norm(S.mf_yo, S.mf_L[l].wv_attn, H, eps, tmp);
                float sc = S.mf_L[l].wv_attn[H];
                for (int i = 0; i < H; i++) S.mf_x1[i] = (S.mf_x[i] + tmp[i]) * sc;
                mf_rms_norm(S.mf_x1, S.mf_L[l].w_ffn, H, eps, tmp);
                mf_quant_q8(tmp, H, S.mf_xq, S.mf_xs);
            }
            mf_barrier(&ls);

            mf_gemv_q8(S.mf_L[l].gu_wq, S.mf_L[l].gu_ws, S.mf_xq, S.mf_xs, 2 * FF, H, S.mf_gu, tid);
            mf_barrier(&ls);

            // GeGLU across workers
            int g0 = (FF * tid) / nt, g1 = (FF * (tid + 1)) / nt;
            for (int i = g0; i < g1; i++) {
                float g = S.mf_gu[i], u = S.mf_gu[FF + i];
                float z = g + 0.044715f * g * g * g;
                S.mf_act[i] = (g / (1.0f + expf(-1.5957691216057308f * z))) * u;
            }
            mf_barrier(&ls);

            if (tid == 0) mf_quant_q8(S.mf_act, FF, S.mf_xq, S.mf_xs);
            mf_barrier(&ls);

            mf_gemv_q8(S.mf_L[l].dn_wq, S.mf_L[l].dn_ws, S.mf_xq, S.mf_xs, H, FF, S.mf_ydn, tid);
            mf_barrier(&ls);

            if (tid == 0) {
                float tmp[512];
                mf_rms_norm(S.mf_ydn, S.mf_L[l].wv_ffw, H, eps, tmp);
                float sc = S.mf_L[l].wv_ffw[H];
                for (int i = 0; i < H; i++) S.mf_x[i] = (S.mf_x1[i] + tmp[i]) * sc;
            }
            mf_barrier(&ls);
        }

        // Final norm -> hn (in mtp_xq/mtp_xs for post + mtp_xq4 for Q4_g64 head!)
        if (tid == 0) {
            float hn[512];
            mf_rms_norm(S.mf_x, S.mf_w_out, H, eps, hn);
            mf_quant_q8(hn, H, S.mtp_xq, S.mtp_xs);
            if (S.mtp_q4) mf_quant_q8_g64(hn, H, S.mtp_xq4, S.mtp_xs4, S.mtp_xoff4);
        }
        mf_barrier(&ls);

        // post: [1536, 256] -> h_next
        mf_gemv_q8(S.mf_post_wq, S.mf_post_ws, S.mtp_xq, S.mtp_xs, H_out, H, S.mf_h_next, tid);
        double th0 = (tid == 0) ? now_s() : 0.0;
        if (tid == 0) S.mf_body_ms += (th0 - ts0) * 1e3;

        // Magnitude-inspired 2-tier lossless Q8 head: Tier 1 Hot (~0.44 ms) -> exact Tier 2 Cold fallback!
        int hot_n = (S.mtp_hot_N > 0 && S.mtp_hot_N < S.mtp_vocab) ? S.mtp_hot_N : S.mtp_vocab;
        worker_run_mtp_head_range(w, 0, hot_n);
        mf_barrier(&ls);

        if (tid == 0) {
            float gmax = -3.4e38f; int32_t gid = 0;
            for (int t = 0; t < nt; t++) {
                if (S.ws[t].mtp_max > gmax) { gmax = S.ws[t].mtp_max; gid = S.ws[t].mtp_id; }
            }
            double gsum = 0.0;
            for (int t = 0; t < nt; t++) {
                float d = S.ws[t].mtp_max - gmax;
                if (d > -20.0f) gsum += S.ws[t].mtp_sum * (double)expf(d);
            }
            float prob = (gsum > 0.0) ? (float)(1.0 / gsum) : 1.0f;
            S.mtp_t1_max = gmax; S.mtp_t1_id = gid; S.mtp_t1_sum = gsum;
            S.mtp_t2_total++;
            int need_cold = (hot_n < S.mtp_vocab && prob < S.mtp_t2_thresh) ? 1 : 0;
            S.mtp_need_cold = need_cold;
            if (need_cold) {
                S.mtp_t2_scans++;
            } else {
                S.mf_head_ms += (now_s() - th0) * 1e3;
                int32_t real_id = S.mtp_vocab_ids ? S.mtp_vocab_ids[gid] : gid;
                S.mf_out_toks[step]  = real_id;
                S.mf_out_probs[step] = prob;
                S.mf_n_out = step + 1;
                S.mf_cur_tok = real_id;
                memcpy(S.mf_h_cur, S.mf_h_next, (size_t)H_out * 4);
                if (prob < S.mf_tau) S.mf_stop = 1;
            }
        }
        mf_barrier(&ls);
        if (S.mtp_need_cold) {
            worker_run_mtp_head_range(w, hot_n, S.mtp_vocab - hot_n);
            mf_barrier(&ls);
            if (tid == 0) {
                S.mf_head_ms += (now_s() - th0) * 1e3;
                float gmax = S.mtp_t1_max; int32_t gid = S.mtp_t1_id;
                for (int t = 0; t < nt; t++) {
                    if (S.ws[t].mtp_max > gmax) { gmax = S.ws[t].mtp_max; gid = S.ws[t].mtp_id; }
                }
                double gsum = 0.0;
                {
                    float d = S.mtp_t1_max - gmax;
                    if (d > -20.0f) gsum += S.mtp_t1_sum * (double)expf(d);
                }
                for (int t = 0; t < nt; t++) {
                    float d = S.ws[t].mtp_max - gmax;
                    if (d > -20.0f) gsum += S.ws[t].mtp_sum * (double)expf(d);
                }
                float prob = (gsum > 0.0) ? (float)(1.0 / gsum) : 1.0f;
                int32_t real_id = S.mtp_vocab_ids ? S.mtp_vocab_ids[gid] : gid;
                S.mf_out_toks[step]  = real_id;
                S.mf_out_probs[step] = prob;
                S.mf_n_out = step + 1;
                S.mf_cur_tok = real_id;
                memcpy(S.mf_h_cur, S.mf_h_next, (size_t)H_out * 4);
                if (prob < S.mf_tau) S.mf_stop = 1;
            }
            mf_barrier(&ls);
        }
        if (S.mf_stop) break;
    }
}

static void worker_run_dflash2(WorkerState *w);
static void tripi_dflash2_free(void);
static void worker_run_zaya_draft(WorkerState *w);
void        tripi_zaya_draft_free(void);

static inline float q8_0_f16_scale(const uint8_t *blk) {
    uint16_t sh;
    memcpy(&sh, blk, 2);
    __fp16 hf;
    memcpy(&hf, &sh, 2);
    return (float)hf;
}

static inline float32x4_t q8_0_block_dot_f32x4(const uint8_t *blk,
                                               float32x4_t x0, float32x4_t x1, float32x4_t x2, float32x4_t x3,
                                               float32x4_t x4, float32x4_t x5, float32x4_t x6, float32x4_t x7) {
    const int8_t *qs = (const int8_t *)(blk + 2);
    int8x16_t q0 = vld1q_s8(qs);
    int8x16_t q1 = vld1q_s8(qs + 16);
    int16x8_t h0 = vmovl_s8(vget_low_s8(q0));
    int16x8_t h1 = vmovl_s8(vget_high_s8(q0));
    int16x8_t h2 = vmovl_s8(vget_low_s8(q1));
    int16x8_t h3 = vmovl_s8(vget_high_s8(q1));
    float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  x0);
    float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), x1);
    s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  x2);
    s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), x3);
    s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h2))),  x4);
    s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h2))), x5);
    s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h3))),  x6);
    s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h3))), x7);
    return vaddq_f32(s0, s1);
}

static void q8_0_fp32_logits_range(const uint8_t *emb, const float *hn, int v0, int v1, int H, float *out) {
    const int nb = H / 32;
    const size_t row_bytes = (size_t)nb * 34u;
    int v = v0;
    for (; v + 4 <= v1; v += 4) {
        const uint8_t *r0 = emb + (size_t)(v + 0) * row_bytes;
        const uint8_t *r1 = emb + (size_t)(v + 1) * row_bytes;
        const uint8_t *r2 = emb + (size_t)(v + 2) * row_bytes;
        const uint8_t *r3 = emb + (size_t)(v + 3) * row_bytes;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            const size_t boff = (size_t)b * 34u;
            if (b + 4 < nb) {
                __builtin_prefetch(r0 + boff + 136u, 0, 0);
                __builtin_prefetch(r1 + boff + 136u, 0, 0);
                __builtin_prefetch(r2 + boff + 136u, 0, 0);
                __builtin_prefetch(r3 + boff + 136u, 0, 0);
            }
            const float *xb = hn + (size_t)b * 32u;
            float32x4_t x0 = vld1q_f32(xb +  0), x1 = vld1q_f32(xb +  4);
            float32x4_t x2 = vld1q_f32(xb +  8), x3 = vld1q_f32(xb + 12);
            float32x4_t x4 = vld1q_f32(xb + 16), x5 = vld1q_f32(xb + 20);
            float32x4_t x6 = vld1q_f32(xb + 24), x7 = vld1q_f32(xb + 28);
            const uint8_t *b0 = r0 + boff, *b1 = r1 + boff, *b2 = r2 + boff, *b3 = r3 + boff;
            a0 = vfmaq_n_f32(a0, q8_0_block_dot_f32x4(b0, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b0));
            a1 = vfmaq_n_f32(a1, q8_0_block_dot_f32x4(b1, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b1));
            a2 = vfmaq_n_f32(a2, q8_0_block_dot_f32x4(b2, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b2));
            a3 = vfmaq_n_f32(a3, q8_0_block_dot_f32x4(b3, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b3));
        }
        out[v + 0] = vaddvq_f32(a0);
        out[v + 1] = vaddvq_f32(a1);
        out[v + 2] = vaddvq_f32(a2);
        out[v + 3] = vaddvq_f32(a3);
    }
    for (; v < v1; v++) {
        const uint8_t *r0 = emb + (size_t)v * row_bytes;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            const float *xb = hn + (size_t)b * 32u;
            float32x4_t x0 = vld1q_f32(xb +  0), x1 = vld1q_f32(xb +  4);
            float32x4_t x2 = vld1q_f32(xb +  8), x3 = vld1q_f32(xb + 12);
            float32x4_t x4 = vld1q_f32(xb + 16), x5 = vld1q_f32(xb + 20);
            float32x4_t x6 = vld1q_f32(xb + 24), x7 = vld1q_f32(xb + 28);
            const uint8_t *b0 = r0 + (size_t)b * 34u;
            a0 = vfmaq_n_f32(a0, q8_0_block_dot_f32x4(b0, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b0));
        }
        out[v] = vaddvq_f32(a0);
    }
}

static inline int cix_cand_worse(CixTopkCand a, CixTopkCand b) {
    int na = isnan(a.val), nb = isnan(b.val);
    if (na != nb) return na;
    if (na) return a.id > b.id;
    return (a.val < b.val) || (a.val == b.val && a.id > b.id);
}

static int cix_cand_cmp_desc(const void *pa, const void *pb) {
    CixTopkCand a = *(const CixTopkCand *)pa;
    CixTopkCand b = *(const CixTopkCand *)pb;
    if (cix_cand_worse(a, b)) return 1;
    if (cix_cand_worse(b, a)) return -1;
    return 0;
}

static inline void cix_topk_push(CixTopkCand *heap, int *n_io, int k, int32_t id, float val) {
    CixTopkCand c = { id, val };
    int n = *n_io;
    if (n < k) {
        int idx = n++;
        heap[idx] = c;
        while (idx > 0) {
            int p = (idx - 1) >> 1;
            if (!cix_cand_worse(heap[idx], heap[p])) break;
            CixTopkCand tmp = heap[p]; heap[p] = heap[idx]; heap[idx] = tmp;
            idx = p;
        }
        *n_io = n;
        return;
    }
    if (!cix_cand_worse(heap[0], c)) return;
    heap[0] = c;
    int idx = 0;
    for (;;) {
        int l = (idx << 1) + 1;
        if (l >= n) break;
        int w = l;
        int r = l + 1;
        if (r < n && cix_cand_worse(heap[r], heap[l])) w = r;
        if (!cix_cand_worse(heap[w], heap[idx])) break;
        CixTopkCand tmp = heap[idx]; heap[idx] = heap[w]; heap[w] = tmp;
        idx = w;
    }
}

static int q8_0_fp32_topk_range(const uint8_t *emb, const float *hn, int v0, int v1, int H,
                                int k, float rp, const int32_t *rec, int n_rec,
                                CixTopkCand *heap) {
    const int nb = H / 32;
    const size_t row_bytes = (size_t)nb * 34u;
    int rp_cur = 0;
    while (rp_cur < n_rec && rec[rp_cur] < v0) rp_cur++;
    int n_heap = 0;
    int v = v0;
    for (; v + 4 <= v1; v += 4) {
        const uint8_t *r0 = emb + (size_t)(v + 0) * row_bytes;
        const uint8_t *r1 = emb + (size_t)(v + 1) * row_bytes;
        const uint8_t *r2 = emb + (size_t)(v + 2) * row_bytes;
        const uint8_t *r3 = emb + (size_t)(v + 3) * row_bytes;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            const size_t boff = (size_t)b * 34u;
            if (b + 4 < nb) {
                __builtin_prefetch(r0 + boff + 136u, 0, 0);
                __builtin_prefetch(r1 + boff + 136u, 0, 0);
                __builtin_prefetch(r2 + boff + 136u, 0, 0);
                __builtin_prefetch(r3 + boff + 136u, 0, 0);
            }
            const float *xb = hn + (size_t)b * 32u;
            float32x4_t x0 = vld1q_f32(xb +  0), x1 = vld1q_f32(xb +  4);
            float32x4_t x2 = vld1q_f32(xb +  8), x3 = vld1q_f32(xb + 12);
            float32x4_t x4 = vld1q_f32(xb + 16), x5 = vld1q_f32(xb + 20);
            float32x4_t x6 = vld1q_f32(xb + 24), x7 = vld1q_f32(xb + 28);
            const uint8_t *b0 = r0 + boff, *b1 = r1 + boff, *b2 = r2 + boff, *b3 = r3 + boff;
            a0 = vfmaq_n_f32(a0, q8_0_block_dot_f32x4(b0, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b0));
            a1 = vfmaq_n_f32(a1, q8_0_block_dot_f32x4(b1, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b1));
            a2 = vfmaq_n_f32(a2, q8_0_block_dot_f32x4(b2, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b2));
            a3 = vfmaq_n_f32(a3, q8_0_block_dot_f32x4(b3, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b3));
        }
        float vals[4] = { vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3) };
        if (__builtin_expect(rp_cur < n_rec && v + 3 >= rec[rp_cur], 0)) {
            for (int j = 0; j < 4; j++) {
                if (rp_cur < n_rec && v + j == rec[rp_cur]) {
                    vals[j] = (vals[j] > 0.0f) ? (vals[j] / rp) : (vals[j] * rp);
                    rp_cur++;
                }
            }
        }
        for (int j = 0; j < 4; j++) {
            cix_topk_push(heap, &n_heap, k, v + j, vals[j]);
        }
    }
    for (; v < v1; v++) {
        const uint8_t *r0 = emb + (size_t)v * row_bytes;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            const float *xb = hn + (size_t)b * 32u;
            float32x4_t x0 = vld1q_f32(xb +  0), x1 = vld1q_f32(xb +  4);
            float32x4_t x2 = vld1q_f32(xb +  8), x3 = vld1q_f32(xb + 12);
            float32x4_t x4 = vld1q_f32(xb + 16), x5 = vld1q_f32(xb + 20);
            float32x4_t x6 = vld1q_f32(xb + 24), x7 = vld1q_f32(xb + 28);
            const uint8_t *b0 = r0 + (size_t)b * 34u;
            a0 = vfmaq_n_f32(a0, q8_0_block_dot_f32x4(b0, x0, x1, x2, x3, x4, x5, x6, x7), q8_0_f16_scale(b0));
        }
        float val = vaddvq_f32(a0);
        if (__builtin_expect(rp_cur < n_rec && v == rec[rp_cur], 0)) {
            val = (val > 0.0f) ? (val / rp) : (val * rp);
            rp_cur++;
        }
        cix_topk_push(heap, &n_heap, k, v, val);
    }
    return n_heap;
}

static inline void cix_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

static inline float q4_k_row_dot_f32(const uint8_t *row, const float *hn, int nb, size_t block_bytes) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * block_bytes;
        if (b + 2 < nb) {
            __builtin_prefetch(blk + 2u * block_bytes, 0, 0);
        }
        const float d    = q8_0_f16_scale(blk);
        const float dmin = q8_0_f16_scale(blk + 2);
        const uint8_t *scales = blk + 4;
        const uint8_t *qs     = blk + 16;
        const float *xb       = hn + (size_t)b * 256u;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            cix_get_scale_min_k4(is + 0, scales, &sc0, &m0);
            cix_get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            const float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            const uint8x8_t mask_lo = vdup_n_u8(0x0Fu);
            float32x4_t vs1 = vdupq_n_f32(0.0f), vx1 = vdupq_n_f32(0.0f);
            float32x4_t vs2 = vdupq_n_f32(0.0f), vx2 = vdupq_n_f32(0.0f);
            for (int l = 0; l < 32; l += 8) {
                uint8x8_t q8 = vld1_u8(qs + l);
                uint16x8_t qlo16 = vmovl_u8(vand_u8(q8, mask_lo));
                uint16x8_t qhi16 = vmovl_u8(vshr_n_u8(q8, 4));
                float32x4_t x0a = vld1q_f32(xb + j + l);
                float32x4_t x0b = vld1q_f32(xb + j + l + 4);
                float32x4_t x1a = vld1q_f32(xb + j + 32 + l);
                float32x4_t x1b = vld1q_f32(xb + j + 32 + l + 4);
                vs1 = vfmaq_f32(vs1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(qlo16))),  x0a);
                vs1 = vfmaq_f32(vs1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(qlo16))), x0b);
                vx1 = vaddq_f32(vx1, vaddq_f32(x0a, x0b));
                vs2 = vfmaq_f32(vs2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(qhi16))),  x1a);
                vs2 = vfmaq_f32(vs2, vcvtq_f32_u32(vmovl_u16(vget_high_u16(qhi16))), x1b);
                vx2 = vaddq_f32(vx2, vaddq_f32(x1a, x1b));
            }
            acc += d1 * vaddvq_f32(vs1) - min1 * vaddvq_f32(vx1)
                 + d2 * vaddvq_f32(vs2) - min2 * vaddvq_f32(vx2);
            qs += 32;
            is += 2;
        }
    }
    return acc;
}

static void q4_k_fp32_logits_range(const uint8_t *emb, const float *hn, int v0, int v1, int H, float *out) {
    const int nb = H / 256;
    const size_t block_bytes = 144u;
    const size_t row_bytes = (size_t)nb * block_bytes;
    for (int v = v0; v < v1; v++) {
        out[v] = q4_k_row_dot_f32(emb + (size_t)v * row_bytes, hn, nb, block_bytes);
    }
}

static int q4_k_fp32_topk_range(const uint8_t *emb, const float *hn, int v0, int v1, int H,
                                int k, float rp, const int32_t *rec, int n_rec,
                                CixTopkCand *heap) {
    const int nb = H / 256;
    const size_t block_bytes = 144u;
    const size_t row_bytes = (size_t)nb * block_bytes;
    int rp_cur = 0;
    while (rp_cur < n_rec && rec[rp_cur] < v0) rp_cur++;
    int n_heap = 0;
    for (int v = v0; v < v1; v++) {
        float val = q4_k_row_dot_f32(emb + (size_t)v * row_bytes, hn, nb, block_bytes);
        if (__builtin_expect(rp_cur < n_rec && v == rec[rp_cur], 0)) {
            val = (val > 0.0f) ? (val / rp) : (val * rp);
            rp_cur++;
        }
        cix_topk_push(heap, &n_heap, k, v, val);
    }
    return n_heap;
}

static inline float q6_k_row_dot_f32(const uint8_t *row, const float *hn, int nb) {
    const size_t block_bytes = 210u;
    const uint8x8_t mask_0f = vdup_n_u8(0x0Fu);
    const uint8x8_t mask_03 = vdup_n_u8(0x03u);
    const int16x8_t v32     = vdupq_n_s16(32);
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * block_bytes;
        if (b + 2 < nb) {
            __builtin_prefetch(blk + 2u * block_bytes, 0, 0);
        }
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t  *sc = (const int8_t *)(blk + 192);
        const float d     = q8_0_f16_scale(blk + 208);
        const float *xb   = hn + (size_t)b * 256u;
        float blk_acc = 0.0f;
        for (int n = 0; n < 2; n++) {
            const uint8_t *qln = ql + n * 64;
            const uint8_t *qhn = qh + n * 32;
            const int8_t  *scn = sc + n * 8;
            const float   *xn  = xb + n * 128;
            for (int is = 0; is < 2; is++) {
                float32x4_t vs1 = vdupq_n_f32(0.0f);
                float32x4_t vs2 = vdupq_n_f32(0.0f);
                float32x4_t vs3 = vdupq_n_f32(0.0f);
                float32x4_t vs4 = vdupq_n_f32(0.0f);
                for (int l = is * 16; l < is * 16 + 16; l += 8) {
                    uint8x8_t la = vld1_u8(qln + l);
                    uint8x8_t lb = vld1_u8(qln + l + 32);
                    uint8x8_t h  = vld1_u8(qhn + l);
                    int16x8_t q1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(
                        vorr_u8(vand_u8(la, mask_0f), vshl_n_u8(vand_u8(h, mask_03), 4)))), v32);
                    int16x8_t q2 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(
                        vorr_u8(vand_u8(lb, mask_0f), vshl_n_u8(vand_u8(vshr_n_u8(h, 2), mask_03), 4)))), v32);
                    int16x8_t q3 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(
                        vorr_u8(vshr_n_u8(la, 4), vshl_n_u8(vand_u8(vshr_n_u8(h, 4), mask_03), 4)))), v32);
                    int16x8_t q4 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(
                        vorr_u8(vshr_n_u8(lb, 4), vshl_n_u8(vshr_n_u8(h, 6), 4)))), v32);
                    vs1 = vfmaq_f32(vs1, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))),  vld1q_f32(xn + l +  0));
                    vs1 = vfmaq_f32(vs1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1))), vld1q_f32(xn + l +  4));
                    vs2 = vfmaq_f32(vs2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))),  vld1q_f32(xn + l + 32));
                    vs2 = vfmaq_f32(vs2, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2))), vld1q_f32(xn + l + 36));
                    vs3 = vfmaq_f32(vs3, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))),  vld1q_f32(xn + l + 64));
                    vs3 = vfmaq_f32(vs3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3))), vld1q_f32(xn + l + 68));
                    vs4 = vfmaq_f32(vs4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q4))),  vld1q_f32(xn + l + 96));
                    vs4 = vfmaq_f32(vs4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q4))), vld1q_f32(xn + l + 100));
                }
                blk_acc += (float)scn[is + 0] * vaddvq_f32(vs1)
                         + (float)scn[is + 2] * vaddvq_f32(vs2)
                         + (float)scn[is + 4] * vaddvq_f32(vs3)
                         + (float)scn[is + 6] * vaddvq_f32(vs4);
            }
        }
        acc += d * blk_acc;
    }
    return acc;
}

static void q6_k_fp32_logits_range(const uint8_t *emb, const float *hn, int v0, int v1, int H, float *out) {
    const int nb = H / 256;
    const size_t row_bytes = (size_t)nb * 210u;
    for (int v = v0; v < v1; v++) {
        out[v] = q6_k_row_dot_f32(emb + (size_t)v * row_bytes, hn, nb);
    }
}

static int q6_k_fp32_topk_range(const uint8_t *emb, const float *hn, int v0, int v1, int H,
                                int k, float rp, const int32_t *rec, int n_rec,
                                CixTopkCand *heap) {
    const int nb = H / 256;
    const size_t row_bytes = (size_t)nb * 210u;
    int rp_cur = 0;
    while (rp_cur < n_rec && rec[rp_cur] < v0) rp_cur++;
    int n_heap = 0;
    for (int v = v0; v < v1; v++) {
        float val = q6_k_row_dot_f32(emb + (size_t)v * row_bytes, hn, nb);
        if (__builtin_expect(rp_cur < n_rec && v == rec[rp_cur], 0)) {
            val = (val > 0.0f) ? (val / rp) : (val * rp);
            rp_cur++;
        }
        cix_topk_push(heap, &n_heap, k, v, val);
    }
    return n_heap;
}

// =========================================================================
// Unified Persistent Worker Loop (0% idle CPU via futex!)
// =========================================================================
static void *pool_worker_fn(void *arg) {
    WorkerState *w = (WorkerState *)arg;
    if (w->cpu_id >= 0 && w->cpu_id < CPU_SETSIZE) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(w->cpu_id, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }

    int last = 0;
    while (1) {
        int cur;
        while ((cur = __atomic_load_n(&S.job_gen, __ATOMIC_ACQUIRE)) == last) {
            syscall(SYS_futex, &S.job_gen, FUTEX_WAIT_PRIVATE, last, NULL, NULL, 0);
        }
        last = cur;
        int jt = __atomic_load_n(&S.job_type, __ATOMIC_ACQUIRE);
        if (jt == JOB_STOP) return NULL;
        else if (jt == JOB_HEAD)      worker_run_head(w, 0);
        else if (jt == JOB_CHAIN_FFN) worker_run_chain(w);
        else if (jt == JOB_MTP_HEAD)   worker_run_mtp_head(w);
        else if (jt == JOB_MTP_CHAIN)  worker_run_mtp_full_chain(w);
        else if (jt == JOB_BENCH_STEP) chain_comp_step(S.chain_steps, w->tid, S.nt);
        else if (jt == JOB_PACK_Q4) {
            int n_q = S.pk_N / 4;
            int q0 = (int)(n_q * S.w_pref[w->tid] + 0.5);
            int q1 = (int)(n_q * S.w_pref[w->tid + 1] + 0.5);
            if (q0 < q1) pack_q4_g128_from_q8_range(S.pk_wq, S.pk_ws, S.pk_scol, S.pk_hdiag, q0, q1, S.pk_K, S.pk_dst, S.pk_use_gsq);
        }
        else if (jt == JOB_DFLASH2) {
            void *prev_df = tripi_cix_dflash2_ctx_bind(S.active_df_ctx);
            worker_run_dflash2(w);
            (void)tripi_cix_dflash2_ctx_bind(prev_df);
        }
        else if (jt == JOB_ZAYA_DRAFT) {
            void *prev_zd = tripi_cix_zaya_ctx_bind(S.active_zd_ctx);
            worker_run_zaya_draft(w);
            (void)tripi_cix_zaya_ctx_bind(prev_zd);
        }
        else if (jt == JOB_LOGITS_Q8_FP32) {
            int r0 = (int)(S.lq8_V * S.w_pref[w->tid] + 0.5);
            int r1 = (int)(S.lq8_V * S.w_pref[w->tid + 1] + 0.5);
            if (w->tid == S.nt - 1) r1 = S.lq8_V;
            if (r0 < r1) q8_0_fp32_logits_range(S.lq8_emb, S.lq8_hn, r0, r1, S.lq8_H, S.lq8_out);
        }
        else if (jt == JOB_TOPK_Q8_FP32) {
            int r0 = (int)(S.lq8_V * S.w_pref[w->tid] + 0.5);
            int r1 = (int)(S.lq8_V * S.w_pref[w->tid + 1] + 0.5);
            if (w->tid == S.nt - 1) r1 = S.lq8_V;
            w->tk_n = (r0 < r1)
                    ? q8_0_fp32_topk_range(S.lq8_emb, S.lq8_hn, r0, r1, S.lq8_H,
                                           S.tk_k, S.tk_rp, S.tk_rec, S.tk_n_rec, w->tk_heap)
                    : 0;
        }
        else if (jt == JOB_LOGITS_Q4K_FP32) {
            int r0 = (int)(S.lq8_V * S.w_pref[w->tid] + 0.5);
            int r1 = (int)(S.lq8_V * S.w_pref[w->tid + 1] + 0.5);
            if (w->tid == S.nt - 1) r1 = S.lq8_V;
            if (r0 < r1) q4_k_fp32_logits_range(S.lq8_emb, S.lq8_hn, r0, r1, S.lq8_H, S.lq8_out);
        }
        else if (jt == JOB_TOPK_Q4K_FP32) {
            int r0 = (int)(S.lq8_V * S.w_pref[w->tid] + 0.5);
            int r1 = (int)(S.lq8_V * S.w_pref[w->tid + 1] + 0.5);
            if (w->tid == S.nt - 1) r1 = S.lq8_V;
            w->tk_n = (r0 < r1)
                    ? q4_k_fp32_topk_range(S.lq8_emb, S.lq8_hn, r0, r1, S.lq8_H,
                                           S.tk_k, S.tk_rp, S.tk_rec, S.tk_n_rec, w->tk_heap)
                    : 0;
        }
        else if (jt == JOB_LOGITS_Q6K_FP32) {
            int r0 = (int)(S.lq8_V * S.w_pref[w->tid] + 0.5);
            int r1 = (int)(S.lq8_V * S.w_pref[w->tid + 1] + 0.5);
            if (w->tid == S.nt - 1) r1 = S.lq8_V;
            if (r0 < r1) q6_k_fp32_logits_range(S.lq8_emb, S.lq8_hn, r0, r1, S.lq8_H, S.lq8_out);
        }
        else if (jt == JOB_TOPK_Q6K_FP32) {
            int r0 = (int)(S.lq8_V * S.w_pref[w->tid] + 0.5);
            int r1 = (int)(S.lq8_V * S.w_pref[w->tid + 1] + 0.5);
            if (w->tid == S.nt - 1) r1 = S.lq8_V;
            w->tk_n = (r0 < r1)
                    ? q6_k_fp32_topk_range(S.lq8_emb, S.lq8_hn, r0, r1, S.lq8_H,
                                           S.tk_k, S.tk_rp, S.tk_rec, S.tk_n_rec, w->tk_heap)
                    : 0;
        }

        int done = __atomic_add_fetch(&S.job_done, 1, __ATOMIC_RELEASE);
        if (done == S.nt) {
            if (jt == JOB_HEAD)     S.cpu_head_last_ms = (now_s() - S.cpu_head_t0) * 1e3;
            else if (jt == JOB_MTP_HEAD) S.mtp_last_ms = (now_s() - S.mtp_t0) * 1e3;
            syscall(SYS_futex, &S.job_done, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        }
    }
}

static void *prep_a520_worker_fn(void *arg) {
    int cid = *(int *)arg;
    if (cid >= 0 && cid < CPU_SETSIZE) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cid, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
    int last_ep = 0;
    while (1) {
        int ep;
        while ((ep = __atomic_load_n(&S.prep_a520_epoch, __ATOMIC_ACQUIRE)) == last_ep) {
            syscall(SYS_futex, &S.prep_a520_epoch, FUTEX_WAIT_PRIVATE, last_ep, NULL, NULL, 0);
        }
        if (ep < 0) return NULL;
        last_ep = ep;
        int last_pg = 0;
        while (1) {
            int pg;
            while ((pg = __atomic_load_n(&S.prep_a520_gen, __ATOMIC_ACQUIRE)) == last_pg) {}
            last_pg = pg;
            int s = S.prep_a520_step;
            if (s < 0) break;
            const TriPiChainStep *st = &S.chain_steps[s];
            int K = st->K, nb = K / 32, nrb = st->M / 12, n_g128 = K / 128;
            while (1) {
                int g = __atomic_fetch_add(&S.chain_prep_next_g, 1, __ATOMIC_RELAXED);
                if (g >= n_g128) break;
                chain_prep_a_g128_one(st, g, nrb, n_g128, K, nb);
            }
            __atomic_fetch_add(&S.prep_a520_done, 1, __ATOMIC_RELEASE);
        }
        __atomic_fetch_add(&S.prep_a520_exited, 1, __ATOMIC_RELEASE);
    }
}

static void *a520_worker_fn(void *arg) {
    WorkerState *w = (WorkerState *)arg;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(w->cpu_id, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

    int last = 0;
    while (1) {
        int cur;
        while ((cur = __atomic_load_n(&S.a520_gen, __ATOMIC_ACQUIRE)) == last) {
            syscall(SYS_futex, &S.a520_gen, FUTEX_WAIT_PRIVATE, last, NULL, NULL, 0);
        }
        last = cur;
        int jt = __atomic_load_n(&S.a520_job, __ATOMIC_ACQUIRE);
        if (jt == JOB_STOP) return NULL;
        else if (jt == JOB_HEAD) worker_run_head(w, 1);

        int done = __atomic_add_fetch(&S.a520_done, 1, __ATOMIC_RELEASE);
        if (done == S.nt_a520) {
            syscall(SYS_futex, &S.a520_done, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        }
    }
}

static void dispatch_a520(int job_type) {
    if (S.nt_a520 <= 0) return;
    __atomic_store_n(&S.a520_job, job_type, __ATOMIC_RELAXED);
    __atomic_store_n(&S.a520_done, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&S.a520_gen, 1, __ATOMIC_RELEASE);
    syscall(SYS_futex, &S.a520_gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}

static void wait_a520(void) {
    if (S.nt_a520 <= 0) return;
    int cur;
    while ((cur = __atomic_load_n(&S.a520_done, __ATOMIC_ACQUIRE)) < S.nt_a520) {
        syscall(SYS_futex, &S.a520_done, FUTEX_WAIT_PRIVATE, cur, NULL, NULL, 0);
    }
}

static pthread_mutex_t g_cix_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static volatile int    g_vk_shutdown_deferred = 0;

static void *tripi_cix_dflash2_ctx_current(void);
static void *tripi_cix_zaya_ctx_current(void);

static void dispatch_pool(int job_type) {
    S.active_df_ctx = tripi_cix_dflash2_ctx_current();
    S.active_zd_ctx = tripi_cix_zaya_ctx_current();
    __atomic_store_n(&S.job_type, job_type, __ATOMIC_RELAXED);
    __atomic_store_n(&S.job_done, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&S.job_gen, 1, __ATOMIC_RELEASE);
    syscall(SYS_futex, &S.job_gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}

static void wait_pool(void) {
    int cur;
    while ((cur = __atomic_load_n(&S.job_done, __ATOMIC_ACQUIRE)) < S.nt) {
        syscall(SYS_futex, &S.job_done, FUTEX_WAIT_PRIVATE, cur, NULL, NULL, 0);
    }
}

static void pack_q4_g128_from_q8_impl(const int8_t *wq_src, const uint16_t *ws_src,
                                      const float *s_col, const float *h_diag,
                                      int N, int K, uint8_t *dst, int use_gsq) {
    if (N >= 256) {
        pthread_mutex_lock(&g_cix_pool_mu);
        if (S.pool_ready) {
            S.pk_wq = wq_src; S.pk_ws = ws_src; S.pk_scol = s_col; S.pk_hdiag = h_diag;
            S.pk_dst = dst; S.pk_N = N; S.pk_K = K; S.pk_use_gsq = use_gsq;
            dispatch_pool(JOB_PACK_Q4);
            wait_pool();
            pthread_mutex_unlock(&g_cix_pool_mu);
            return;
        }
        pthread_mutex_unlock(&g_cix_pool_mu);
    }
    pack_q4_g128_from_q8_range(wq_src, ws_src, s_col, h_diag, 0, N / 4, K, dst, use_gsq);
}

void tripi_q8_0_fp32_logits(const uint8_t *emb_q8_0, const float *hn, int V, int H, float *out_logits) {
    if (!emb_q8_0 || !hn || !out_logits || V <= 0 || H <= 0 || (H & 31) != 0) return;
    if (V >= 256) {
        pthread_mutex_lock(&g_cix_pool_mu);
        if (S.pool_ready) {
            S.lq8_emb = emb_q8_0;
            S.lq8_hn  = hn;
            S.lq8_out = out_logits;
            S.lq8_V   = V;
            S.lq8_H   = H;
            dispatch_pool(JOB_LOGITS_Q8_FP32);
            wait_pool();
            pthread_mutex_unlock(&g_cix_pool_mu);
            return;
        }
        pthread_mutex_unlock(&g_cix_pool_mu);
    }
    q8_0_fp32_logits_range(emb_q8_0, hn, 0, V, H, out_logits);
}

int tripi_q8_0_fp32_topk(const uint8_t *emb_q8_0, const float *hn, int V, int H,
                         int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                         int32_t *out_ids, float *out_vals) {
    if (!emb_q8_0 || !hn || !out_ids || !out_vals || V <= 0 || H <= 0 || (H & 31) != 0 ||
        top_k < 1 || top_k > 256) {
        return -1;
    }
    int k = (top_k < V) ? top_k : V;
    int32_t rec_sorted[64];
    int n_rec = 0;
    float rp = (repeat_penalty > 1.0001f) ? repeat_penalty : 1.0f;
    if (rp > 1.0001f && recent_ids && n_recent > 0) {
        int look = (n_recent > 64) ? 64 : n_recent;
        int32_t tmp[64];
        for (int i = 0; i < look; i++) tmp[i] = recent_ids[n_recent - look + i];
        for (int i = 1; i < look; i++) {
            int32_t x = tmp[i];
            int j = i - 1;
            while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
            tmp[j + 1] = x;
        }
        for (int i = 0; i < look; i++) {
            if (tmp[i] >= 0 && tmp[i] < V && (n_rec == 0 || tmp[i] != rec_sorted[n_rec - 1])) {
                rec_sorted[n_rec++] = tmp[i];
            }
        }
    }

    if (V >= 256) {
        pthread_mutex_lock(&g_cix_pool_mu);
        if (S.pool_ready) {
            S.lq8_emb  = emb_q8_0;
            S.lq8_hn   = hn;
            S.lq8_out  = NULL;
            S.lq8_V    = V;
            S.lq8_H    = H;
            S.tk_k     = k;
            S.tk_rp    = rp;
            S.tk_n_rec = n_rec;
            if (n_rec > 0) memcpy(S.tk_rec, rec_sorted, (size_t)n_rec * sizeof(int32_t));
            dispatch_pool(JOB_TOPK_Q8_FP32);
            wait_pool();

            CixTopkCand merged[MAX_THREADS * 256];
            int n_merged = 0;
            for (int t = 0; t < S.nt; t++) {
                int wn = S.ws[t].tk_n;
                if (wn > 0) {
                    memcpy(merged + n_merged, S.ws[t].tk_heap, (size_t)wn * sizeof(CixTopkCand));
                    n_merged += wn;
                }
            }
            pthread_mutex_unlock(&g_cix_pool_mu);
            qsort(merged, (size_t)n_merged, sizeof(CixTopkCand), cix_cand_cmp_desc);
            int n_ret = (k < n_merged) ? k : n_merged;
            for (int i = 0; i < n_ret; i++) {
                out_ids[i]  = merged[i].id;
                out_vals[i] = merged[i].val;
            }
            return n_ret;
        }
        pthread_mutex_unlock(&g_cix_pool_mu);
    }

    CixTopkCand heap[256];
    int n_got = q8_0_fp32_topk_range(emb_q8_0, hn, 0, V, H, k, rp, rec_sorted, n_rec, heap);
    qsort(heap, (size_t)n_got, sizeof(CixTopkCand), cix_cand_cmp_desc);
    for (int i = 0; i < n_got; i++) {
        out_ids[i]  = heap[i].id;
        out_vals[i] = heap[i].val;
    }
    return n_got;
}

void tripi_q4_k_fp32_logits(const uint8_t *emb_q4_k, const float *hn, int V, int H, float *out_logits) {
    if (!emb_q4_k || !hn || !out_logits || V <= 0 || H <= 0 || (H & 255) != 0) return;
    if (V >= 256) {
        pthread_mutex_lock(&g_cix_pool_mu);
        if (S.pool_ready) {
            S.lq8_emb = emb_q4_k;
            S.lq8_hn  = hn;
            S.lq8_out = out_logits;
            S.lq8_V   = V;
            S.lq8_H   = H;
            dispatch_pool(JOB_LOGITS_Q4K_FP32);
            wait_pool();
            pthread_mutex_unlock(&g_cix_pool_mu);
            return;
        }
        pthread_mutex_unlock(&g_cix_pool_mu);
    }
    q4_k_fp32_logits_range(emb_q4_k, hn, 0, V, H, out_logits);
}

int tripi_q4_k_fp32_topk(const uint8_t *emb_q4_k, const float *hn, int V, int H,
                         int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                         int32_t *out_ids, float *out_vals) {
    if (!emb_q4_k || !hn || !out_ids || !out_vals || V <= 0 || H <= 0 || (H & 255) != 0 ||
        top_k < 1 || top_k > 256) {
        return -1;
    }
    int k = (top_k < V) ? top_k : V;
    int32_t rec_sorted[64];
    int n_rec = 0;
    float rp = (repeat_penalty > 1.0001f) ? repeat_penalty : 1.0f;
    if (rp > 1.0001f && recent_ids && n_recent > 0) {
        int look = (n_recent > 64) ? 64 : n_recent;
        int32_t tmp[64];
        for (int i = 0; i < look; i++) tmp[i] = recent_ids[n_recent - look + i];
        for (int i = 1; i < look; i++) {
            int32_t x = tmp[i];
            int j = i - 1;
            while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
            tmp[j + 1] = x;
        }
        for (int i = 0; i < look; i++) {
            if (tmp[i] >= 0 && tmp[i] < V && (n_rec == 0 || tmp[i] != rec_sorted[n_rec - 1])) {
                rec_sorted[n_rec++] = tmp[i];
            }
        }
    }

    if (V >= 256) {
        pthread_mutex_lock(&g_cix_pool_mu);
        if (S.pool_ready) {
            S.lq8_emb  = emb_q4_k;
            S.lq8_hn   = hn;
            S.lq8_out  = NULL;
            S.lq8_V    = V;
            S.lq8_H    = H;
            S.tk_k     = k;
            S.tk_rp    = rp;
            S.tk_n_rec = n_rec;
            if (n_rec > 0) memcpy(S.tk_rec, rec_sorted, (size_t)n_rec * sizeof(int32_t));
            dispatch_pool(JOB_TOPK_Q4K_FP32);
            wait_pool();

            CixTopkCand merged[MAX_THREADS * 256];
            int n_merged = 0;
            for (int t = 0; t < S.nt; t++) {
                int wn = S.ws[t].tk_n;
                if (wn > 0) {
                    memcpy(merged + n_merged, S.ws[t].tk_heap, (size_t)wn * sizeof(CixTopkCand));
                    n_merged += wn;
                }
            }
            pthread_mutex_unlock(&g_cix_pool_mu);
            qsort(merged, (size_t)n_merged, sizeof(CixTopkCand), cix_cand_cmp_desc);
            int n_ret = (k < n_merged) ? k : n_merged;
            for (int i = 0; i < n_ret; i++) {
                out_ids[i]  = merged[i].id;
                out_vals[i] = merged[i].val;
            }
            return n_ret;
        }
        pthread_mutex_unlock(&g_cix_pool_mu);
    }

    CixTopkCand heap[256];
    int n_got = q4_k_fp32_topk_range(emb_q4_k, hn, 0, V, H, k, rp, rec_sorted, n_rec, heap);
    qsort(heap, (size_t)n_got, sizeof(CixTopkCand), cix_cand_cmp_desc);
    for (int i = 0; i < n_got; i++) {
        out_ids[i]  = heap[i].id;
        out_vals[i] = heap[i].val;
    }
    return n_got;
}

void tripi_q6_k_fp32_logits(const uint8_t *emb_q6_k, const float *hn, int V, int H, float *out_logits) {
    if (!emb_q6_k || !hn || !out_logits || V <= 0 || H <= 0 || (H & 255) != 0) return;
    if (V >= 256) {
        pthread_mutex_lock(&g_cix_pool_mu);
        if (S.pool_ready) {
            S.lq8_emb = emb_q6_k;
            S.lq8_hn  = hn;
            S.lq8_out = out_logits;
            S.lq8_V   = V;
            S.lq8_H   = H;
            dispatch_pool(JOB_LOGITS_Q6K_FP32);
            wait_pool();
            pthread_mutex_unlock(&g_cix_pool_mu);
            return;
        }
        pthread_mutex_unlock(&g_cix_pool_mu);
    }
    q6_k_fp32_logits_range(emb_q6_k, hn, 0, V, H, out_logits);
}

int tripi_q6_k_fp32_topk(const uint8_t *emb_q6_k, const float *hn, int V, int H,
                         int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                         int32_t *out_ids, float *out_vals) {
    if (!emb_q6_k || !hn || !out_ids || !out_vals || V <= 0 || H <= 0 || (H & 255) != 0 ||
        top_k < 1 || top_k > 256) {
        return -1;
    }
    int k = (top_k < V) ? top_k : V;
    int32_t rec_sorted[64];
    int n_rec = 0;
    float rp = (repeat_penalty > 1.0001f) ? repeat_penalty : 1.0f;
    if (rp > 1.0001f && recent_ids && n_recent > 0) {
        int look = (n_recent > 64) ? 64 : n_recent;
        int32_t tmp[64];
        for (int i = 0; i < look; i++) tmp[i] = recent_ids[n_recent - look + i];
        for (int i = 1; i < look; i++) {
            int32_t x = tmp[i];
            int j = i - 1;
            while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
            tmp[j + 1] = x;
        }
        for (int i = 0; i < look; i++) {
            if (tmp[i] >= 0 && tmp[i] < V && (n_rec == 0 || tmp[i] != rec_sorted[n_rec - 1])) {
                rec_sorted[n_rec++] = tmp[i];
            }
        }
    }

    if (V >= 256) {
        pthread_mutex_lock(&g_cix_pool_mu);
        if (S.pool_ready) {
            S.lq8_emb  = emb_q6_k;
            S.lq8_hn   = hn;
            S.lq8_out  = NULL;
            S.lq8_V    = V;
            S.lq8_H    = H;
            S.tk_k     = k;
            S.tk_rp    = rp;
            S.tk_n_rec = n_rec;
            if (n_rec > 0) memcpy(S.tk_rec, rec_sorted, (size_t)n_rec * sizeof(int32_t));
            dispatch_pool(JOB_TOPK_Q6K_FP32);
            wait_pool();

            CixTopkCand merged[MAX_THREADS * 256];
            int n_merged = 0;
            for (int t = 0; t < S.nt; t++) {
                int wn = S.ws[t].tk_n;
                if (wn > 0) {
                    memcpy(merged + n_merged, S.ws[t].tk_heap, (size_t)wn * sizeof(CixTopkCand));
                    n_merged += wn;
                }
            }
            pthread_mutex_unlock(&g_cix_pool_mu);
            qsort(merged, (size_t)n_merged, sizeof(CixTopkCand), cix_cand_cmp_desc);
            int n_ret = (k < n_merged) ? k : n_merged;
            for (int i = 0; i < n_ret; i++) {
                out_ids[i]  = merged[i].id;
                out_vals[i] = merged[i].val;
            }
            return n_ret;
        }
        pthread_mutex_unlock(&g_cix_pool_mu);
    }

    CixTopkCand heap[256];
    int n_got = q6_k_fp32_topk_range(emb_q6_k, hn, 0, V, H, k, rp, rec_sorted, n_rec, heap);
    qsort(heap, (size_t)n_got, sizeof(CixTopkCand), cix_cand_cmp_desc);
    for (int i = 0; i < n_got; i++) {
        out_ids[i]  = heap[i].id;
        out_vals[i] = heap[i].val;
    }
    return n_got;
}

// =========================================================================
// Public API
// =========================================================================
static double read_cpu_max_mhz(int cpu) {
    // Prefer scaling_max_freq so boost OPPs (2.2-2.6 GHz when cpufreq/boost=1) are weighted accurately!
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq", cpu);
    FILE *f = fopen(path, "r");
    if (!f) {
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
        f = fopen(path, "r");
    }
    double mhz = 1800.0;
    if (f) {
        long khz = 1800000;
        if (fscanf(f, "%ld", &khz) == 1) mhz = (double)khz / 1000.0;
        fclose(f);
    }
    // Measured CIX P1 Sky1 cluster efficiency adjustment (Iter 167: 3-active-core big cluster delivers ~2.6% more/MHz than 4-core mid cluster!)
    const TriPiCpuTopo *tp = tripi_cpu_topo();
    const int legacy_layout = !tp->valid || tp->dt_layout;
    if (legacy_layout && cpu >= 9 && cpu <= 11) {
        mhz *= 1.026;
    } else if (legacy_layout && cpu >= 5 && cpu <= 8) {
        mhz *= 0.978;
    }
    // Cortex-A520 efficiency cluster (cpu1..4 on CIX P1 Sky1): scale weight vs Cortex-A720
    if (tripi_topo_cpu_is_little(cpu)) {
        const char *env = getenv("TRIPI_A520_SCALE");
        double fac = env ? atof(env) : 0.40;
        mhz *= fac;
    }
    return mhz;
}

static int tripi_init_pool_locked(int n_threads, const int *cpu_ids) {
    if (S.pool_ready) return 0;
    /* S is static zero-initialized (and zeroed by tripi_shutdown); preserve any
     * already-initialized Vulkan / GPU-head / drafter state when initializing the pool lazily. */
    S.job_gen = 0;
    S.job_type = 0;
    S.job_done = 0;
    S.a520_gen = 0;
    S.a520_job = 0;
    S.a520_done = 0;
    S.nt_a520 = 0;
    S.prep_a520_ready = 0;
    S.dn_blks_skipped = 0;
    S.dn_blks_total = 0;
    S.head_a520_quads = 0;
    S.head_a720_quads = 0;
    static const int legacy_cpus[7] = { 9, 10, 11, 5, 6, 7, 8 };
    static const int legacy_extra[5] = { 0, 1, 2, 3, 4 };
    const int n_def = (int)(sizeof(legacy_cpus) / sizeof(legacy_cpus[0]));
    const int n_extra = (int)(sizeof(legacy_extra) / sizeof(legacy_extra[0]));
    const TriPiCpuTopo *topo = tripi_cpu_topo();
    const int *def_cpus = topo->valid ? topo->workers : legacy_cpus;
    if (n_threads <= 0) n_threads = 7;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    S.nt = n_threads;

    int created_main = 0;
    int created_a520 = 0;
    int created_prep = 0;

    S.chain_xq_i8mm  = aligned_alloc(64, 24 * (MAX_K_CHAIN / 32) * 64);
    S.chain_xs       = aligned_alloc(64, 48 * (MAX_K_CHAIN / 32) * 4);
    S.chain_xs_vec   = aligned_alloc(64, 24 * (MAX_K_CHAIN / 32) * 16);
    S.chain_xs_us    = aligned_alloc(64, 24 * (MAX_K_CHAIN / 32) * 16);
    S.chain_xsum_us  = aligned_alloc(64, 24 * (MAX_K_CHAIN / 32) * 16);
    S.chain_blk_skip = aligned_alloc(64, (MAX_K_CHAIN / 64 + 63) & ~63ULL);
    if (!S.chain_xq_i8mm || !S.chain_xs || !S.chain_xs_vec ||
        !S.chain_xs_us || !S.chain_xsum_us || !S.chain_blk_skip) {
        fprintf(stderr, "[tripi_cix] tripi_init_pool: aligned_alloc failed\n");
        goto fail;
    }
    const char *sp_env = getenv("TRIPI_DN_SPARSE_THRESH");
    S.dn_sparse_thresh = sp_env ? (float)atof(sp_env) : 0.0f;
    const char *qbs = getenv("TRIPI_QBLK_SMALL");
    const char *qbl = getenv("TRIPI_QBLK_LARGE");
    S.qblk_small = qbs ? atoi(qbs) : 32;
    S.qblk_large = qbl ? atoi(qbl) : 8;
    const char *f48 = getenv("TRIPI_M48_FUSED8");
    const char *f12 = getenv("TRIPI_M12_FUSED8");
    S.m48_fused8 = f48 ? atoi(f48) : 1;
    S.m12_fused8 = f12 ? atoi(f12) : 1;
    const char *fp = getenv("TRIPI_FAST_PREP");
    S.fast_prep = fp ? atoi(fp) : 1;
    const char *q32f = getenv("TRIPI_Q4G32_FUSED8");
    S.q4g32_fused8 = q32f ? atoi(q32f) : 1;
    const char *ap = getenv("TRIPI_A520_PREP");
    S.a520_prep_mode = ap ? atoi(ap) : 1;

    // Compute clock-weighted prefix sums so 1.9 / 1.8 / 1.6 GHz A720 clusters finish simultaneously!
    double tot_w = 0.0, cw[MAX_THREADS];
    for (int i = 0; i < S.nt; i++) {
        int cid;
        if (cpu_ids) {
            cid = cpu_ids[i];
        } else if (i < n_def) {
            cid = def_cpus[i];
        } else if (topo->valid) {
            int ex = i - n_def;
            if (ex == 0) {
                cid = topo->host;
            } else if (topo->n_little > 0) {
                cid = topo->little[(ex - 1) % topo->n_little];
            } else {
                cid = def_cpus[i % n_def];
            }
        } else {
            int ex = i - n_def;
            cid = legacy_extra[ex % n_extra];
        }
        S.ws[i].tid = i;
        S.ws[i].cpu_id = cid;
        cw[i] = read_cpu_max_mhz(cid);
        if (cw[i] <= 0.0) cw[i] = 1000.0;
        tot_w += cw[i];
    }
    S.w_pref[0] = 0.0;
    double acc = 0.0;
    for (int i = 0; i < S.nt; i++) {
        acc += cw[i];
        S.w_pref[i + 1] = acc / tot_w;
    }
    S.w_pref[S.nt] = 1.0;
    for (int gb = 0; gb < 4; gb++) {
        for (int i = 0; i <= S.nt; i++) S.w_pref_m[gb][i] = S.w_pref[i];
    }
    // C3: Measured equal-finish per-geometry worker weights on boosted CIX P1 7x A720 {9,10,11,5,6,7,8}
    // Cuts worker finish spread from 1.73-5.04 ms down to 0.36-0.85 ms across M=1,4,8,12,24,48!
    const char *mw_env = getenv("TRIPI_MEASURED_WEIGHTS");
    if ((!mw_env || atoi(mw_env) != 0) && S.nt == 7 && cw[0] > 2100.0 && (!topo->valid || topo->dt_layout)) {
        int is_def7 = 1;
        for (int i = 0; i < 7; i++) {
            if (S.ws[i].cpu_id != def_cpus[i]) { is_def7 = 0; break; }
        }
        if (is_def7) {
            static const double measured_w[4][7] = {
                { 0.1550, 0.1533, 0.1480, 0.1336, 0.1338, 0.1375, 0.1388 }, // b0: M<=2 (M=1)
                { 0.1574, 0.1555, 0.1492, 0.1307, 0.1318, 0.1375, 0.1379 }, // b1: M<=6 (M=4)
                { 0.1537, 0.1550, 0.1530, 0.1341, 0.1341, 0.1349, 0.1352 }, // b2: M<=12 (M=8,12)
                { 0.1508, 0.1516, 0.1562, 0.1378, 0.1381, 0.1336, 0.1319 }, // b3: M>=24 (M=24,48)
            };
            for (int gb = 0; gb < 4; gb++) {
                double s_w = 0.0, a_w = 0.0;
                for (int i = 0; i < 7; i++) s_w += measured_w[gb][i];
                S.w_pref_m[gb][0] = 0.0;
                for (int i = 0; i < 7; i++) {
                    a_w += measured_w[gb][i];
                    S.w_pref_m[gb][i + 1] = a_w / s_w;
                }
                S.w_pref_m[gb][7] = 1.0;
            }
        }
    }

    for (int i = 0; i < S.nt; i++) {
        if (pthread_create(&S.threads[i], NULL, pool_worker_fn, &S.ws[i]) != 0) {
            fprintf(stderr, "[tripi_cix] pthread_create(pool_worker %d/%d) failed\n", i, S.nt);
            goto fail;
        }
        created_main++;
    }
    const char *a520_env = getenv("TRIPI_A520_HEAD");
    S.a520_head_mode = a520_env ? atoi(a520_env) : 0;
    int a520_cpus[4] = { 1, 2, 3, 4 };
    if (topo->valid && topo->n_little > 0) {
        for (int i = 0; i < 4; i++) a520_cpus[i] = topo->little[i < topo->n_little ? i : topo->n_little - 1];
    }
    if (S.a520_head_mode == 1) {
        S.nt_a520 = 4;
        for (int i = 0; i < S.nt_a520; i++) {
            S.ws_a520[i].tid = i;
            S.ws_a520[i].cpu_id = a520_cpus[i];
            if (pthread_create(&S.a520_threads[i], NULL, a520_worker_fn, &S.ws_a520[i]) != 0) {
                fprintf(stderr, "[tripi_cix] pthread_create(a520_worker %d/%d) failed\n", i, S.nt_a520);
                goto fail;
            }
            created_a520++;
        }
    }
    if (S.a520_prep_mode == 2) {
        int pcpus[3] = { 2, 3, 4 };
        if (topo->valid && topo->n_little > 0) {
            for (int i = 0; i < 3; i++) pcpus[i] = topo->little[(i + 1) < topo->n_little ? i + 1 : topo->n_little - 1];
        }
        S.prep_a520_epoch = 0;
        for (int i = 0; i < 3; i++) {
            S.prep_a520_cpus[i] = pcpus[i];
            if (pthread_create(&S.prep_a520_threads[i], NULL, prep_a520_worker_fn, &S.prep_a520_cpus[i]) != 0) {
                fprintf(stderr, "[tripi_cix] pthread_create(prep_a520_worker %d/3) failed\n", i);
                goto fail;
            }
            created_prep++;
        }
        S.prep_a520_ready = 1;
    }
    S.pool_ready = 1;
    return 0;

fail:
    if (created_prep > 0) {
        __atomic_store_n(&S.prep_a520_epoch, -1, __ATOMIC_RELEASE);
        syscall(SYS_futex, &S.prep_a520_epoch, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        for (int i = 0; i < created_prep; i++) pthread_join(S.prep_a520_threads[i], NULL);
        S.prep_a520_ready = 0;
        S.prep_a520_epoch = 0;
    }
    if (created_a520 > 0) {
        S.nt_a520 = created_a520;
        dispatch_a520(JOB_STOP);
        for (int i = 0; i < created_a520; i++) pthread_join(S.a520_threads[i], NULL);
    }
    S.nt_a520 = 0;
    if (created_main > 0) {
        dispatch_pool(JOB_STOP);
        for (int i = 0; i < created_main; i++) pthread_join(S.threads[i], NULL);
    }
    free(S.chain_xq_i8mm);  S.chain_xq_i8mm  = NULL;
    free(S.chain_xs);       S.chain_xs       = NULL;
    free(S.chain_xs_vec);   S.chain_xs_vec   = NULL;
    free(S.chain_xs_us);    S.chain_xs_us    = NULL;
    free(S.chain_xsum_us);  S.chain_xsum_us  = NULL;
    free(S.chain_blk_skip); S.chain_blk_skip = NULL;
    S.nt = 0;
    S.pool_ready = 0;
    S.job_gen = 0; S.job_type = 0; S.job_done = 0;
    S.a520_gen = 0; S.a520_job = 0; S.a520_done = 0;
    return -1;
}

int tripi_init_pool(int n_threads, const int *cpu_ids) {
    pthread_mutex_lock(&g_cix_pool_mu);
    int rc = tripi_init_pool_locked(n_threads, cpu_ids);
    pthread_mutex_unlock(&g_cix_pool_mu);
    return rc;
}

void tripi_set_worker_weights(int geo_bucket, const double *weights) {
    if (!weights) return;
    pthread_mutex_lock(&g_cix_pool_mu);
    if (!S.pool_ready) {
        pthread_mutex_unlock(&g_cix_pool_mu);
        return;
    }
    double tot = 0.0;
    for (int i = 0; i < S.nt; i++) tot += (weights[i] > 1e-6 ? weights[i] : 1e-6);
    double pref[MAX_THREADS + 1];
    pref[0] = 0.0;
    double acc = 0.0;
    for (int i = 0; i < S.nt; i++) {
        acc += (weights[i] > 1e-6 ? weights[i] : 1e-6);
        pref[i + 1] = acc / tot;
    }
    pref[S.nt] = 1.0;
    if (geo_bucket < 0) {
        for (int i = 0; i <= S.nt; i++) S.w_pref[i] = pref[i];
        for (int gb = 0; gb < 4; gb++)
            for (int i = 0; i <= S.nt; i++) S.w_pref_m[gb][i] = pref[i];
    } else if (geo_bucket < 4) {
        for (int i = 0; i <= S.nt; i++) S.w_pref_m[geo_bucket][i] = pref[i];
    }
    pthread_mutex_unlock(&g_cix_pool_mu);
}

int tripi_head_init(const char *spv_dir, int K,
                   uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                   const int8_t *gpu_wq_src, const uint16_t *gpu_ws_src,
                   uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                   const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                   const TriPiHeadSplit splits[13]) {
    return tripi_head_init_fmt(spv_dir, K, gpu_buf_off, gpu_buf_N, gpu_wq_src, gpu_ws_src,
                              cpu_buf_off, cpu_buf_N, cpu_wq_src, cpu_ws_src, splits, 0);
}

static int init_gpu_head(const char *spv_dir, int K,
                         uint32_t gpu_buf_off, uint32_t gpu_buf_N, int is_q4,
                         const void *w0, const void *w1, const void *w2) {
    if (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) & CIX_DEV_GPU_HEAD_BIT) {
        fprintf(stderr, "[tripi_cix] refusing GPU head init: GPU is quarantined after prior timeout/fault\n");
        return -1;
    }
    char spv_buf[1024];
    spv_dir = tripi_resolve_spv_dir(spv_dir, spv_buf, sizeof(spv_buf));
    if (!spv_dir) return -1;
    S.use_gpu = 1;
    S.gpu_head_q4 = is_q4;
    S.gpu_buf_off = gpu_buf_off;
    S.gpu_buf_N   = gpu_buf_N;
    if (is_q4 == 2) {
        S.gpu_max_nsg = (gpu_buf_N + 31) / 32;
    } else {
        uint32_t max_wg = (gpu_buf_N + 127) / 128;
        S.gpu_max_nsg = max_wg * 8;
    }

    for (int m = 1; m <= 12; m++) S.cbs[m] = VK_NULL_HANDLE;
    if (is_q4 != 2) {
        for (int m = 9; m <= 12; m++) {
            if (S.splits[m].gpu_N > 0) {
                fprintf(stderr, "[tripi_cix] legacy GPU head (is_q4=%d) does not support M=%d (max M=8)\n", is_q4, m);
                return -1;
            }
        }
    }

    int rc = ensure_vk_init();
    if (rc != 0) return rc;

    TriPiVkError vk_err;
    if (is_q4 == 2) {
        // Valhall subgroupBroadcast Q4_g128 LM Head + coherent flag spin (M=1..12!)
        int n_g128 = K / 128, n_g256 = K / 256;
        uint32_t n_quad = (gpu_buf_N + 3) & ~3u;
        if (mk_vbuf((size_t)n_quad * (K / 2),       &S.b_wq,    &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)n_quad * n_g128 * 2,    &S.b_ws,    &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)12 * K,                 &S.b_xq,    &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)12 * n_g128 * 8,        &S.b_xs,    &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)12 * S.gpu_max_nsg * 4, &S.b_omax,  &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)12 * S.gpu_max_nsg * 4, &S.b_oid,   &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(64,                             &S.b_fmax,  &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(64,                             &S.b_fid,   &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(64,                             &S.b_hflag, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] head Q4_g128 buffer alloc failed: %s\n", vk_err.msg);
            return -1;
        }
        *(uint32_t *)S.b_hflag.map = 0;

        // Unpack exact CPU-packed Q4_g128 (w0 = [n_quad/4, K/256, 528B]) -> coalesced Valhall layout!
        // Loop g2 outer and q inner so writes to Vulkan WC memory stay linear per slice.
        const uint8_t *w_packed = (const uint8_t *)w0;
        uint8_t  *wq_dst = (uint8_t  *)S.b_wq.map;
        uint16_t *ws_dst = (uint16_t *)S.b_ws.map;
        for (int g2 = 0; g2 < n_g256; g2++) {
            int ga = g2 * 2, gb = ga + 1;
            uint16_t *wsa = ws_dst + (size_t)ga * n_quad;
            uint16_t *wsb = ws_dst + (size_t)gb * n_quad;
            for (uint32_t q = 0; q < n_quad / 4; q++) {
                uint32_t n_loc = q * 4;
                const uint8_t *p = w_packed + ((size_t)q * n_g256 + g2) * 528;
                const uint16_t *sp = (const uint16_t *)(p + 512);
                for (int rr = 0; rr < 4; rr++) {
                    wsa[n_loc + rr] = sp[rr];
                    wsb[n_loc + rr] = sp[4 + rr];
                }
            }
            for (int bp = 0; bp < 4; bp++) {
                int g = g2 * 2 + (bp >> 1);
                int s_e = (bp & 1) * 2, s_o = s_e + 1;
                uint8_t *wq_e_base = wq_dst + (size_t)(g * 4 + s_e) * n_quad * 16;
                uint8_t *wq_o_base = wq_dst + (size_t)(g * 4 + s_o) * n_quad * 16;
                for (uint32_t q = 0; q < n_quad / 4; q++) {
                    uint32_t n_loc = q * 4;
                    const uint8_t *src_bp = w_packed + ((size_t)q * n_g256 + g2) * 528 + bp * 128;
                    for (int rr = 0; rr < 4; rr++) {
                        int pair_off = (rr >= 2) ? 64 : 0;
                        int rip_off  = (rr & 1)  ? 8  : 0;
                        uint8_t u_e[32], u_o[32];
                        for (int c = 0; c < 4; c++) {
                            const uint8_t *sc = src_bp + pair_off + c * 16 + rip_off;
                            for (int j = 0; j < 8; j++) {
                                uint8_t b = sc[j];
                                u_e[c * 8 + j] = b & 0x0F;
                                u_o[c * 8 + j] = b >> 4;
                            }
                        }
                        uint8_t *de  = wq_e_base + (size_t)(n_loc + rr) * 16;
                        uint8_t *do_ = wq_o_base + (size_t)(n_loc + rr) * 16;
                        for (int j = 0; j < 16; j++) {
                            de[j]  = (uint8_t)(u_e[j] | (u_e[16 + j] << 4));
                            do_[j] = (uint8_t)(u_o[j] | (u_o[16 + j] << 4));
                        }
                    }
                }
            }
        }

        char p8[1280], pr[1280], pn[1280];
        snprintf(p8, sizeof(p8), "%s/valhall_head_q4_g128_m8.spv", spv_dir);
        snprintf(pr, sizeof(pr), "%s/valhall_head_reduce.spv",     spv_dir);
        snprintf(pn, sizeof(pn), "%s/valhall_nop.spv",             spv_dir);
        VBuf *gb[6] = { &S.b_wq, &S.b_ws, &S.b_xq, &S.b_xs, &S.b_omax, &S.b_oid };
        VBuf *rb[4] = { &S.b_omax, &S.b_oid, &S.b_fmax, &S.b_fid };
        VBuf *nb_a[1] = { &S.b_hflag };
        if (mk_vpipe(p8, 6, gb,   24, &S.pipe_m8,   &vk_err) != TRIPI_VK_OK ||
            mk_vpipe(pr, 4, rb,    8, &S.pipe_red,  &vk_err) != TRIPI_VK_OK ||
            mk_vpipe(pn, 1, nb_a,  4, &S.pipe_hnop, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] head Q4_g128 pipeline init failed: %s\n", vk_err.msg);
            return -1;
        }

        VkFenceCreateInfo fci = { .sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VK_CHECK_RET(vkCreateFence(S.dev, &fci, NULL, &S.fence));

        for (int m = 1; m <= 12; m++) {
            const TriPiHeadSplit *sp = &S.splits[m];
            if (sp->gpu_N == 0) continue;
            uint32_t slice_off = sp->gpu_row_off - gpu_buf_off;
            uint32_t n_sg = (sp->gpu_N + 31) / 32;

            VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool=S.pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
            pthread_mutex_lock(&g_vk_q_mu);
            VkResult cbvr = vkAllocateCommandBuffers(S.dev, &ai, &S.cbs[m]);
            if (cbvr != VK_SUCCESS) {
                pthread_mutex_unlock(&g_vk_q_mu);
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkAllocateCommandBuffers(head_q4)", __LINE__);
                return -1;
            }
            VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            cbvr = vkBeginCommandBuffer(S.cbs[m], &bi);
            if (cbvr != VK_SUCCESS) {
                vkFreeCommandBuffers(S.dev, S.pool, 1, &S.cbs[m]);
                S.cbs[m] = VK_NULL_HANDLE;
                pthread_mutex_unlock(&g_vk_q_mu);
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkBeginCommandBuffer(head_q4)", __LINE__);
                return -1;
            }

            vkCmdBindPipeline(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, S.pipe_m8.pipe);
            vkCmdBindDescriptorSets(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, S.pipe_m8.pl, 0, 1, &S.pipe_m8.ds, 0, NULL);
            uint32_t pc[6] = { n_quad, (uint32_t)K, sp->gpu_row_off, (uint32_t)m, slice_off, sp->gpu_N };
            vkCmdPushConstants(S.cbs[m], S.pipe_m8.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, pc);
            vkCmdDispatch(S.cbs[m], n_sg, (uint32_t)((m + 7) / 8), 1);

            VkMemoryBarrier mb = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_SHADER_READ_BIT };
            vkCmdPipelineBarrier(S.cbs[m], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, NULL, 0, NULL);

            vkCmdBindPipeline(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, S.pipe_red.pipe);
            vkCmdBindDescriptorSets(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, S.pipe_red.pl, 0, 1, &S.pipe_red.ds, 0, NULL);
            uint32_t pcr[2] = { n_sg, (uint32_t)m };
            vkCmdPushConstants(S.cbs[m], S.pipe_red.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pcr);
            vkCmdDispatch(S.cbs[m], (uint32_t)m, 1, 1);

            VkMemoryBarrier mb2 = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask=VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
            vkCmdPipelineBarrier(S.cbs[m], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb2, 0, NULL, 0, NULL);

            vkCmdBindPipeline(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, S.pipe_hnop.pipe);
            vkCmdBindDescriptorSets(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, S.pipe_hnop.pl, 0, 1, &S.pipe_hnop.ds, 0, NULL);
            uint32_t seq = 77u;
            vkCmdPushConstants(S.cbs[m], S.pipe_hnop.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &seq);
            vkCmdDispatch(S.cbs[m], 1, 1, 1);

            VkMemoryBarrier mb3 = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_HOST_READ_BIT };
            vkCmdPipelineBarrier(S.cbs[m], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb3, 0, NULL, 0, NULL);
            cbvr = vkEndCommandBuffer(S.cbs[m]);
            if (cbvr != VK_SUCCESS) {
                vkFreeCommandBuffers(S.dev, S.pool, 1, &S.cbs[m]);
                S.cbs[m] = VK_NULL_HANDLE;
                pthread_mutex_unlock(&g_vk_q_mu);
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkEndCommandBuffer(head_q4)", __LINE__);
                return -1;
            }
            pthread_mutex_unlock(&g_vk_q_mu);
        }
        return 0;
    }

    if (is_q4) {
        if (mk_vbuf((size_t)gpu_buf_N * (K / 2),       &S.b_wq, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)gpu_buf_N * S.head_nb * 4, &S.b_ws, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)8 * K,                     &S.b_xq, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)8 * S.head_nb * 8,         &S.b_xs, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] head Q4 buffer alloc failed: %s\n", vk_err.msg);
            return -1;
        }
        uint8_t *dwq = (uint8_t *)S.b_wq.map;
        uint16_t *dws = (uint16_t *)S.b_ws.map;
        const uint8_t *su = (const uint8_t *)w0;
        const uint16_t *sa = (const uint16_t *)w1;
        const uint16_t *sb = (const uint16_t *)w2;
        for (int b = 0; b < S.head_nb; b++) {
            uint8_t *dwq_b = dwq + (size_t)b * gpu_buf_N * 16;
            uint16_t *dws_b = dws + (size_t)b * gpu_buf_N * 2;
            for (uint32_t r = 0; r < gpu_buf_N; r++) {
                const uint8_t *ub = su + (size_t)r * K + b * 32;
                uint8_t *dst = dwq_b + (size_t)r * 16;
                for (int j = 0; j < 16; j++) dst[j] = (uint8_t)((ub[j] & 15) | ((ub[16 + j] & 15) << 4));
                dws_b[(size_t)r * 2 + 0] = sa[(size_t)r * S.head_nb + b];
                dws_b[(size_t)r * 2 + 1] = sb[(size_t)r * S.head_nb + b];
            }
        }
    } else {
        if (mk_vbuf((size_t)gpu_buf_N * K,             &S.b_wq, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)gpu_buf_N * S.head_nb * 2, &S.b_ws, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)8 * K,                     &S.b_xq, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf((size_t)8 * S.head_nb * 4,         &S.b_xs, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] head Q8 buffer alloc failed: %s\n", vk_err.msg);
            return -1;
        }
        int8_t *dwq = (int8_t *)S.b_wq.map;
        uint16_t *dws = (uint16_t *)S.b_ws.map;
        const int8_t *gpu_wq_src = (const int8_t *)w0;
        const uint16_t *gpu_ws_src = (const uint16_t *)w1;
        int n_v4 = K / 16;
        /* Sequential writes into Vulkan write-combine memory avoid 4 MB strided WC flushes. */
        for (int v = 0; v < n_v4; v++) {
            int8_t *dv = dwq + (size_t)v * gpu_buf_N * 16;
            const int8_t *sv = gpu_wq_src + (size_t)v * 16;
            for (uint32_t r = 0; r < gpu_buf_N; r++) {
                memcpy(dv + (size_t)r * 16, sv + (size_t)r * K, 16);
            }
        }
        for (int b = 0; b < S.head_nb; b++) {
            uint16_t *db = dws + (size_t)b * gpu_buf_N;
            const uint16_t *sb = gpu_ws_src + b;
            for (uint32_t r = 0; r < gpu_buf_N; r++) {
                db[r] = sb[(size_t)r * S.head_nb];
            }
        }
    }
    if (mk_vbuf((size_t)8 * S.gpu_max_nsg * 4, &S.b_omax, &vk_err) != TRIPI_VK_OK ||
        mk_vbuf((size_t)8 * S.gpu_max_nsg * 4, &S.b_oid,  &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(64,                            &S.b_fmax, &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(64,                            &S.b_fid,  &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] head output buffer alloc failed: %s\n", vk_err.msg);
        return -1;
    }

    char p1[1280], p4[1280], p8[1280], pr[1280];
    const char *pfx = is_q4 ? "valhall_head_q4" : "valhall_head";
    snprintf(p1, sizeof(p1), "%s/%s_m1.spv", spv_dir, pfx);
    snprintf(p4, sizeof(p4), "%s/%s_m4.spv", spv_dir, pfx);
    snprintf(p8, sizeof(p8), "%s/%s_m8.spv", spv_dir, pfx);
    snprintf(pr, sizeof(pr), "%s/valhall_head_reduce.spv", spv_dir);
    VBuf *gb[6] = { &S.b_wq, &S.b_ws, &S.b_xq, &S.b_xs, &S.b_omax, &S.b_oid };
    VBuf *rb[4] = { &S.b_omax, &S.b_oid, &S.b_fmax, &S.b_fid };
    if (mk_vpipe(p1, 6, gb, 24, &S.pipe_m1,  &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(p4, 6, gb, 24, &S.pipe_m4,  &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(p8, 6, gb, 24, &S.pipe_m8,  &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(pr, 4, rb,  8, &S.pipe_red, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] head pipeline init failed: %s\n", vk_err.msg);
        return -1;
    }

    VkFenceCreateInfo fci = { .sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK_RET(vkCreateFence(S.dev, &fci, NULL, &S.fence));

    for (int m = 1; m <= 8; m++) {
        const TriPiHeadSplit *sp = &S.splits[m];
        if (sp->gpu_N == 0) continue;
        uint32_t slice_off = sp->gpu_row_off - gpu_buf_off;
        uint32_t wg = (sp->gpu_N + 127) / 128;
        uint32_t n_sg = wg * 8;

        VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool=S.pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
        pthread_mutex_lock(&g_vk_q_mu);
        VkResult cbvr = vkAllocateCommandBuffers(S.dev, &ai, &S.cbs[m]);
        if (cbvr != VK_SUCCESS) {
            pthread_mutex_unlock(&g_vk_q_mu);
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkAllocateCommandBuffers(head)", __LINE__);
            return -1;
        }
        VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        cbvr = vkBeginCommandBuffer(S.cbs[m], &bi);
        if (cbvr != VK_SUCCESS) {
            vkFreeCommandBuffers(S.dev, S.pool, 1, &S.cbs[m]);
            S.cbs[m] = VK_NULL_HANDLE;
            pthread_mutex_unlock(&g_vk_q_mu);
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkBeginCommandBuffer(head)", __LINE__);
            return -1;
        }

        VPipe *vp = (m == 1) ? &S.pipe_m1 : (m <= 4 ? &S.pipe_m4 : &S.pipe_m8);
        vkCmdBindPipeline(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, vp->pipe);
        vkCmdBindDescriptorSets(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, vp->pl, 0, 1, &vp->ds, 0, NULL);
        uint32_t pc[6] = { gpu_buf_N, (uint32_t)K, sp->gpu_row_off, (uint32_t)m, slice_off, sp->gpu_N };
        vkCmdPushConstants(S.cbs[m], vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, pc);
        vkCmdDispatch(S.cbs[m], wg, 1, 1);

        VkMemoryBarrier mb = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier(S.cbs[m], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);

        vkCmdBindPipeline(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, S.pipe_red.pipe);
        vkCmdBindDescriptorSets(S.cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, S.pipe_red.pl, 0, 1, &S.pipe_red.ds, 0, NULL);
        uint32_t pcr[2] = { n_sg, (uint32_t)m };
        vkCmdPushConstants(S.cbs[m], S.pipe_red.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pcr);
        vkCmdDispatch(S.cbs[m], (uint32_t)m, 1, 1);
        cbvr = vkEndCommandBuffer(S.cbs[m]);
        if (cbvr != VK_SUCCESS) {
            vkFreeCommandBuffers(S.dev, S.pool, 1, &S.cbs[m]);
            S.cbs[m] = VK_NULL_HANDLE;
            pthread_mutex_unlock(&g_vk_q_mu);
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkEndCommandBuffer(head)", __LINE__);
            return -1;
        }
        pthread_mutex_unlock(&g_vk_q_mu);
    }
    return 0;
}

int tripi_head_init_fmt(const char *spv_dir, int K,
                       uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                       const int8_t *gpu_wq_src, const uint16_t *gpu_ws_src,
                       uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                       const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                       const TriPiHeadSplit splits[13], int cpu_fmt) {
    if (!S.pool_ready && cpu_buf_N > 0 && tripi_init_pool(7, NULL) != 0) return -1;
    S.head_K = K;
    S.head_nb = K / 32;
    S.cpu_head_fmt = cpu_fmt;
    memcpy(S.splits, splits, 13 * sizeof(TriPiHeadSplit));

    if (gpu_buf_N > 0) {
        int rc = init_gpu_head(spv_dir, K, gpu_buf_off, gpu_buf_N, 0, gpu_wq_src, gpu_ws_src, NULL);
        if (rc != 0) return rc;
    }

    if (cpu_buf_N > 0) {
        S.use_cpu_head = 1;
        S.cpu_buf_off = cpu_buf_off;
        S.cpu_buf_N   = cpu_buf_N;
        uint32_t n_quad = (cpu_buf_N + 3) & ~3u;
        S.cpu_head_xq_flat = aligned_alloc(64, 12 * K);
        S.cpu_head_xq_i8mm = aligned_alloc(64, 6 * S.head_nb * 64);
        S.cpu_head_xs      = aligned_alloc(64, 12 * S.head_nb * 4);
        S.cpu_head_xs_vec  = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xs_us   = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xsum_us = aligned_alloc(64, 6 * S.head_nb * 16);

        if (cpu_fmt == 1 || cpu_fmt == 3) {
            int use_gsq = (cpu_fmt == 3);
            S.cpu_head_fmt = 1;
            S.cpu_head_w4 = aligned_alloc(64, ((size_t)(n_quad / 4) * (K / 256) * 528 + 63) & ~63ULL);
            if (n_quad == cpu_buf_N) {
                pack_q4_g128_from_q8_impl(cpu_wq_src, cpu_ws_src, NULL, NULL, (int)n_quad, K, S.cpu_head_w4, use_gsq);
            } else {
                int8_t *twq = aligned_alloc(64, ((size_t)n_quad * K + 63) & ~63ULL);
                uint16_t *tws = aligned_alloc(64, ((size_t)n_quad * S.head_nb * 2 + 63) & ~63ULL);
                memcpy(twq, cpu_wq_src, (size_t)cpu_buf_N * K);
                memcpy(tws, cpu_ws_src, (size_t)cpu_buf_N * S.head_nb * 2);
                memset(twq + (size_t)cpu_buf_N * K, 0, (size_t)(n_quad - cpu_buf_N) * K);
                memset(tws + (size_t)cpu_buf_N * S.head_nb, 0, (size_t)(n_quad - cpu_buf_N) * S.head_nb * 2);
                pack_q4_g128_from_q8_impl(twq, tws, NULL, NULL, (int)n_quad, K, S.cpu_head_w4, use_gsq);
                free(twq); free(tws);
            }
        } else {
            S.cpu_head_wq_flat = aligned_alloc(64, ((size_t)n_quad * K + 63) & ~63ULL);
            S.cpu_head_w4      = aligned_alloc(64, ((size_t)(n_quad / 4) * (S.head_nb / 2) * 272 + 63) & ~63ULL);
            S.cpu_head_ws      = aligned_alloc(64, ((size_t)n_quad * S.head_nb * 2 + 63) & ~63ULL);
            memcpy(S.cpu_head_wq_flat, cpu_wq_src, (size_t)cpu_buf_N * K);
            memcpy(S.cpu_head_ws, cpu_ws_src, (size_t)cpu_buf_N * S.head_nb * 2);
            if (n_quad > cpu_buf_N) {
                memset(S.cpu_head_wq_flat + (size_t)cpu_buf_N * K, 0, (size_t)(n_quad - cpu_buf_N) * K);
                memset(S.cpu_head_ws + (size_t)cpu_buf_N * S.head_nb, 0, (size_t)(n_quad - cpu_buf_N) * S.head_nb * 2);
            }
            tripi_pack_i8mm4(S.cpu_head_wq_flat, (const uint16_t *)S.cpu_head_ws, (int)n_quad, K, S.cpu_head_w4);
        }
    }
    return 0;
}

int tripi_head_init_q4_g32(const char *spv_dir, int K,
                          uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                          const uint8_t *gpu_u_src, const uint16_t *gpu_a_src, const uint16_t *gpu_b_src,
                          uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                          const uint8_t *cpu_u_src, const uint16_t *cpu_a_src, const uint16_t *cpu_b_src,
                          const TriPiHeadSplit splits[13]) {
    if (!S.pool_ready && cpu_buf_N > 0 && tripi_init_pool(7, NULL) != 0) return -1;
    S.head_K = K;
    S.head_nb = K / 32;
    S.cpu_head_fmt = 2;
    memcpy(S.splits, splits, 13 * sizeof(TriPiHeadSplit));
    if (gpu_buf_N > 0) {
        int rc = init_gpu_head(spv_dir, K, gpu_buf_off, gpu_buf_N, 1, gpu_u_src, gpu_a_src, gpu_b_src);
        if (rc != 0) return rc;
    }
    if (cpu_buf_N > 0) {
        S.use_cpu_head = 1;
        S.cpu_head_fmt = 2;
        S.cpu_buf_off = cpu_buf_off;
        S.cpu_buf_N   = cpu_buf_N;
        uint32_t n_quad = (cpu_buf_N + 3) & ~3u;
        S.cpu_head_xq_flat = aligned_alloc(64, 12 * K);
        S.cpu_head_xq_i8mm = aligned_alloc(64, 6 * S.head_nb * 64);
        S.cpu_head_xs      = aligned_alloc(64, 12 * S.head_nb * 4);
        S.cpu_head_xs_vec  = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xs_us   = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xsum_us = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_w4      = aligned_alloc(64, ((size_t)(n_quad / 4) * (K / 64) * 160 + 63) & ~63ULL);
        if (n_quad == cpu_buf_N) {
            tripi_pack_q4_g32(cpu_u_src, cpu_a_src, cpu_b_src, (int)n_quad, K, S.cpu_head_w4);
        } else {
            uint8_t *tu = aligned_alloc(64, ((size_t)n_quad * K + 63) & ~63ULL);
            uint16_t *ta = aligned_alloc(64, ((size_t)n_quad * S.head_nb * 2 + 63) & ~63ULL);
            uint16_t *tb = aligned_alloc(64, ((size_t)n_quad * S.head_nb * 2 + 63) & ~63ULL);
            memcpy(tu, cpu_u_src, (size_t)cpu_buf_N * K);
            memcpy(ta, cpu_a_src, (size_t)cpu_buf_N * S.head_nb * 2);
            memcpy(tb, cpu_b_src, (size_t)cpu_buf_N * S.head_nb * 2);
            memset(tu + (size_t)cpu_buf_N * K, 0, (size_t)(n_quad - cpu_buf_N) * K);
            memset(ta + (size_t)cpu_buf_N * S.head_nb, 0, (size_t)(n_quad - cpu_buf_N) * S.head_nb * 2);
            memset(tb + (size_t)cpu_buf_N * S.head_nb, 0, (size_t)(n_quad - cpu_buf_N) * S.head_nb * 2);
            tripi_pack_q4_g32(tu, ta, tb, (int)n_quad, K, S.cpu_head_w4);
            free(tu); free(ta); free(tb);
        }
    }
    return 0;
}

int tripi_head_init_q4_hgsq(const char *spv_dir, int K,
                           uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                           const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                           const float *s_col, const float *h_diag,
                           const TriPiHeadSplit splits[13]) {
    (void)spv_dir;
    if (!S.pool_ready && cpu_buf_N > 0 && tripi_init_pool(7, NULL) != 0) return -1;
    S.head_K = K;
    S.head_nb = K / 32;
    S.cpu_head_fmt = 1;
    memcpy(S.splits, splits, 13 * sizeof(TriPiHeadSplit));
    if (cpu_buf_N > 0) {
        S.use_cpu_head = 1;
        S.cpu_buf_off = cpu_buf_off;
        S.cpu_buf_N   = cpu_buf_N;
        uint32_t n_quad = (cpu_buf_N + 3) & ~3u;
        S.cpu_head_xq_flat = aligned_alloc(64, 12 * K);
        S.cpu_head_xq_i8mm = aligned_alloc(64, 6 * S.head_nb * 64);
        S.cpu_head_xs      = aligned_alloc(64, 12 * S.head_nb * 4);
        S.cpu_head_xs_vec  = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xs_us   = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xsum_us = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_w4      = aligned_alloc(64, ((size_t)(n_quad / 4) * (K / 256) * 528 + 63) & ~63ULL);
        pack_q4_g128_from_q8_impl(cpu_wq_src, cpu_ws_src, s_col, h_diag, (int)n_quad, K, S.cpu_head_w4, 2);
    }
    return 0;
}

int tripi_head_init_q4_g128_3way(const char *spv_dir, int K,
                                uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                                const int8_t *gpu_wq_src, const uint16_t *gpu_ws_src,
                                uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                                const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                                const float *s_col, const float *h_diag, int gsq_mode,
                                const TriPiHeadSplit splits[13]) {
    if (!S.pool_ready && cpu_buf_N > 0 && tripi_init_pool(7, NULL) != 0) return -1;
    S.head_K = K;
    S.head_nb = K / 32;
    S.cpu_head_fmt = 1;
    memcpy(S.splits, splits, 13 * sizeof(TriPiHeadSplit));

    if (gpu_buf_N > 0) {
        uint32_t gn_quad = (gpu_buf_N + 3) & ~3u;
        uint8_t *tmp_w4 = aligned_alloc(64, ((size_t)(gn_quad / 4) * (K / 256) * 528 + 63) & ~63ULL);
        if (gn_quad == gpu_buf_N) {
            pack_q4_g128_from_q8_impl(gpu_wq_src, gpu_ws_src, s_col, h_diag, (int)gn_quad, K, tmp_w4, gsq_mode);
        } else {
            int8_t *twq = aligned_alloc(64, ((size_t)gn_quad * K + 63) & ~63ULL);
            uint16_t *tws = aligned_alloc(64, ((size_t)gn_quad * S.head_nb * 2 + 63) & ~63ULL);
            memcpy(twq, gpu_wq_src, (size_t)gpu_buf_N * K);
            memcpy(tws, gpu_ws_src, (size_t)gpu_buf_N * S.head_nb * 2);
            memset(twq + (size_t)gpu_buf_N * K, 0, (size_t)(gn_quad - gpu_buf_N) * K);
            memset(tws + (size_t)gpu_buf_N * S.head_nb, 0, (size_t)(gn_quad - gpu_buf_N) * S.head_nb * 2);
            pack_q4_g128_from_q8_impl(twq, tws, s_col, h_diag, (int)gn_quad, K, tmp_w4, gsq_mode);
            free(twq); free(tws);
        }
        int rc = init_gpu_head(spv_dir, K, gpu_buf_off, gpu_buf_N, 2, tmp_w4, NULL, NULL);
        free(tmp_w4);
        if (rc != 0) return rc;
    }

    if (cpu_buf_N > 0) {
        S.use_cpu_head = 1;
        S.cpu_buf_off = cpu_buf_off;
        S.cpu_buf_N   = cpu_buf_N;
        uint32_t n_quad = (cpu_buf_N + 3) & ~3u;
        S.cpu_head_xq_flat = aligned_alloc(64, 12 * K);
        S.cpu_head_xq_i8mm = aligned_alloc(64, 6 * S.head_nb * 64);
        S.cpu_head_xs      = aligned_alloc(64, 12 * S.head_nb * 4);
        S.cpu_head_xs_vec  = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xs_us   = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xsum_us = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_w4      = aligned_alloc(64, ((size_t)(n_quad / 4) * (K / 256) * 528 + 63) & ~63ULL);
        if (n_quad == cpu_buf_N) {
            pack_q4_g128_from_q8_impl(cpu_wq_src, cpu_ws_src, s_col, h_diag, (int)n_quad, K, S.cpu_head_w4, gsq_mode);
        } else {
            int8_t *twq = aligned_alloc(64, ((size_t)n_quad * K + 63) & ~63ULL);
            uint16_t *tws = aligned_alloc(64, ((size_t)n_quad * S.head_nb * 2 + 63) & ~63ULL);
            memcpy(twq, cpu_wq_src, (size_t)cpu_buf_N * K);
            memcpy(tws, cpu_ws_src, (size_t)cpu_buf_N * S.head_nb * 2);
            memset(twq + (size_t)cpu_buf_N * K, 0, (size_t)(n_quad - cpu_buf_N) * K);
            memset(tws + (size_t)cpu_buf_N * S.head_nb, 0, (size_t)(n_quad - cpu_buf_N) * S.head_nb * 2);
            pack_q4_g128_from_q8_impl(twq, tws, s_col, h_diag, (int)n_quad, K, S.cpu_head_w4, gsq_mode);
            free(twq); free(tws);
        }
    }
    return 0;
}

int tripi_head_init_prepacked(const char *spv_dir, int K, int cpu_fmt, int gpu_fmt,
                             uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                             const void *gpu_p0, const void *gpu_p1, const void *gpu_p2,
                             uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                             const uint8_t *cpu_w4_prepacked,
                             const int8_t *cpu_wq_flat_opt, const uint16_t *cpu_ws_opt,
                             const TriPiHeadSplit splits[13]) {
    if (!S.pool_ready && cpu_buf_N > 0 && tripi_init_pool(7, NULL) != 0) return -1;
    S.head_K = K;
    S.head_nb = K / 32;
    S.cpu_head_fmt = cpu_fmt;
    memcpy(S.splits, splits, 13 * sizeof(TriPiHeadSplit));

    if (gpu_buf_N > 0) {
        int rc = init_gpu_head(spv_dir, K, gpu_buf_off, gpu_buf_N, gpu_fmt, gpu_p0, gpu_p1, gpu_p2);
        if (rc != 0) return rc;
    }

    if (cpu_buf_N > 0) {
        S.use_cpu_head = 1;
        S.cpu_head_borrowed = 1;
        S.cpu_buf_off = cpu_buf_off;
        S.cpu_buf_N   = cpu_buf_N;
        S.cpu_head_xq_flat = aligned_alloc(64, 12 * K);
        S.cpu_head_xq_i8mm = aligned_alloc(64, 6 * S.head_nb * 64);
        S.cpu_head_xs      = aligned_alloc(64, 12 * S.head_nb * 4);
        S.cpu_head_xs_vec  = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xs_us   = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_xsum_us = aligned_alloc(64, 6 * S.head_nb * 16);
        S.cpu_head_w4      = (uint8_t *)cpu_w4_prepacked;
        S.cpu_head_wq_flat = (int8_t *)cpu_wq_flat_opt;
        S.cpu_head_ws      = (__fp16 *)cpu_ws_opt;
    }
    return 0;
}

static __thread int g_tls_head_locked = 0;
static __thread int g_tls_head_M = 0;
static __thread int g_tls_head_run_cpu = 0;
static __thread int g_tls_head_run_gpu = 0;
static __thread int g_tls_head_gpu_err = 0;

void tripi_head_launch(const float *h_raw, const float *w_out, float eps, int M) {
    pthread_mutex_lock(&g_cix_pool_mu);
    int K = S.head_K, nb = S.head_nb;
    if (M < 1 || M > 12 || K <= 0 || K > 8192 || (K & 31) != 0 || nb <= 0 || nb > 256 || !h_raw) {
        fprintf(stderr, "[tripi_cix] tripi_head_launch rejected invalid M=%d K=%d nb=%d\n", M, K, nb);
        g_tls_head_locked = g_tls_head_M = g_tls_head_run_cpu = g_tls_head_run_gpu = g_tls_head_gpu_err = 0;
        pthread_mutex_unlock(&g_cix_pool_mu);
        return;
    }
    const TriPiHeadSplit *sp = &S.splits[M];
    int run_gpu = S.use_gpu && sp->gpu_N > 0 && S.cbs[M] != VK_NULL_HANDLE;
    int run_cpu = S.use_cpu_head && sp->cpu_N > 0;
    if (run_gpu && (__atomic_load_n(&S.gpu_head_faulted, __ATOMIC_ACQUIRE) ||
                    (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) & CIX_DEV_GPU_HEAD_BIT))) {
        /* P0-4: GPU head is quarantined after a prior timeout/wait error. Never
         * overwrite potentially live GPU input buffers; keep g_cix_pool_mu held
         * until tripi_head_wait() signals full CPU fallback and unlocks. */
        g_tls_head_locked  = 1;
        g_tls_head_M       = M;
        g_tls_head_run_cpu = 0;
        g_tls_head_run_gpu = 0;
        g_tls_head_gpu_err = 1;
        return;
    }
    if (!run_gpu && !run_cpu) {
        g_tls_head_locked = g_tls_head_M = g_tls_head_run_cpu = g_tls_head_run_gpu = g_tls_head_gpu_err = 0;
        pthread_mutex_unlock(&g_cix_pool_mu);
        return;
    }

    size_t need_floats = (size_t)M * (size_t)K;
    if (!S.head_h_norm || S.head_h_norm_cap < need_floats) {
        size_t alloc_floats = (size_t)12 * (size_t)K;
        if (alloc_floats < need_floats) alloc_floats = need_floats;
        size_t alloc_bytes = ((alloc_floats * sizeof(float)) + 63u) & ~(size_t)63u;
        float *nbuf = (float *)aligned_alloc(64, alloc_bytes);
        if (!nbuf) {
            fprintf(stderr, "[tripi_cix] tripi_head_launch OOM allocating %zu bytes for h_norm\n", alloc_bytes);
            g_tls_head_locked  = 1;
            g_tls_head_M       = M;
            g_tls_head_run_cpu = 0;
            g_tls_head_run_gpu = 0;
            g_tls_head_gpu_err = 1;
            return;
        }
        free(S.head_h_norm);
        S.head_h_norm = nbuf;
        S.head_h_norm_cap = alloc_bytes / sizeof(float);
    }
    float *h_norm = S.head_h_norm;
    int8_t *gxq = run_gpu ? (int8_t *)S.b_xq.map : NULL;
    float  *gxs = run_gpu ? (float *)S.b_xs.map  : NULL;
    float   tmp_xs[256] __attribute__((aligned(64)));
    int gpu_legacy = run_gpu && S.gpu_head_q4 != 2;
    for (int m = 0; m < M; m++) {
        float *hn = h_norm + (size_t)m * K;
        if (w_out) mf_rms_norm(h_raw + (size_t)m * K, w_out, K, eps, hn);
        else       memcpy(hn, h_raw + (size_t)m * K, (size_t)K * sizeof(float));
        if (gpu_legacy || (run_cpu && S.cpu_head_fmt != 1)) {
            int8_t *cq = (run_cpu && S.cpu_head_fmt != 1) ? (S.cpu_head_xq_flat + (size_t)m * K) : (gxq + (size_t)m * K);
            float  *cs = (run_cpu && S.cpu_head_fmt != 1) ? (S.cpu_head_xs + (size_t)m * nb)     : tmp_xs;
            mf_quant_q8(hn, K, cq, cs);
            if (gpu_legacy) {
                if (run_cpu && S.cpu_head_fmt != 1) memcpy(gxq + (size_t)m * K, cq, (size_t)K);
                if (S.gpu_head_q4 == 1) {
                    float *gd = gxs + (size_t)m * nb * 2;
                    for (int b = 0; b < nb; b++) {
                        int32_t si = vaddlvq_s8(vld1q_s8(cq + b * 32)) + vaddlvq_s8(vld1q_s8(cq + b * 32 + 16));
                        gd[b * 2 + 0] = cs[b];
                        gd[b * 2 + 1] = (float)si * cs[b];
                    }
                } else {
                    memcpy(gxs + (size_t)m * nb, cs, (size_t)nb * 4);
                }
            }
        }
    }
    if (gpu_legacy && M > 1) {
        int pad_to = (M <= 4) ? 4 : 8;
        size_t xs_row_bytes = (size_t)nb * (S.gpu_head_q4 ? 8 : 4);
        for (int m = M; m < pad_to; m++) {
            memcpy(gxq + (size_t)m * K, gxq, K);
            memcpy((uint8_t *)gxs + (size_t)m * xs_row_bytes, gxs, xs_row_bytes);
        }
    }
    if ((run_cpu && S.cpu_head_fmt == 1) || (run_gpu && S.gpu_head_q4 == 2)) {
        int n_g128 = K / 128;
        int mpairs = (M + 1) / 2;
        float sc_g[12][64], sum_g[12][64];
        memset(sc_g, 0, sizeof(sc_g));
        memset(sum_g, 0, sizeof(sum_g));
        for (int m = 0; m < M; m++) {
            const float *hn = h_norm + (size_t)m * K;
            int8_t *xq = run_cpu ? (S.cpu_head_xq_flat + (size_t)m * K) : (gxq + (size_t)m * K);
            for (int g = 0; g < n_g128; g++) {
                float32x4_t vmax = vdupq_n_f32(0.0f);
                for (int j = 0; j < 128; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(hn + g * 128 + j)));
                float sc = vmaxvq_f32(vmax) / 127.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                sc_g[m][g] = sc;
                float32x4_t vinv = vdupq_n_f32(inv);
                int32_t s_acc = 0;
                for (int j = 0; j < 128; j += 16) {
                    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hn + g * 128 + j +  0), vinv));
                    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hn + g * 128 + j +  4), vinv));
                    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hn + g * 128 + j +  8), vinv));
                    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hn + g * 128 + j + 12), vinv));
                    int8x16_t q16 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                                vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
                    vst1q_s8(xq + g * 128 + j, q16);
                    s_acc += vaddlvq_s8(q16);
                }
                sum_g[m][g] = (float)s_acc * sc;
                if (run_gpu && S.gpu_head_q4 == 2) {
                    if (run_cpu) memcpy(gxq + (size_t)m * K + (size_t)g * 128, xq + g * 128, 128);
                    float *gd = gxs + ((size_t)m * n_g128 + g) * 2;
                    gd[0] = sc;
                    gd[1] = -8.0f * sum_g[m][g];
                }
            }
        }
        if (run_cpu) {
            for (int mp = 0; mp < mpairs; mp++) {
                int m0 = mp * 2, m1 = m0 + 1;
                const int8_t *x0 = S.cpu_head_xq_flat + (size_t)m0 * K;
                const int8_t *x1 = (m1 < M) ? (S.cpu_head_xq_flat + (size_t)m1 * K) : NULL;
                int8_t *dst = S.cpu_head_xq_i8mm + (size_t)mp * nb * 64;
                for (int b = 0; b < nb; b++) {
                    for (int c = 0; c < 4; c++) {
                        vst1_s8(dst + b * 64 + c * 16 + 0, vld1_s8(x0 + b * 32 + c * 8));
                        if (x1) vst1_s8(dst + b * 64 + c * 16 + 8, vld1_s8(x1 + b * 32 + c * 8));
                        else    vst1_s8(dst + b * 64 + c * 16 + 8, vdup_n_s8(0));
                    }
                }
                for (int g = 0; g < n_g128; g++) {
                    float xm0 = sc_g[m0][g], xm1 = (m1 < M) ? sc_g[m1][g] : 0.0f;
                    float *xu = S.cpu_head_xs_us + ((size_t)mp * n_g128 + g) * 4;
                    xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                    float xs0 = -8.0f * sum_g[m0][g], xs1 = (m1 < M) ? (-8.0f * sum_g[m1][g]) : 0.0f;
                    float *xsm = S.cpu_head_xsum_us + ((size_t)mp * n_g128 + g) * 4;
                    xsm[0] = xs0; xsm[1] = xs1; xsm[2] = xs0; xsm[3] = xs1;
                }
            }
        }
    } else if (run_cpu && (M > 1 || S.cpu_head_fmt == 2)) {
        if (M < 12) memset(S.cpu_head_xs + (size_t)M * nb, 0, (size_t)(12 - M) * nb * 4);
        int mpairs = (M + 1) / 2;
        for (int mp = 0; mp < mpairs; mp++) {
            int m0 = mp * 2, m1 = m0 + 1;
            const int8_t *x0 = S.cpu_head_xq_flat + (size_t)m0 * K;
            const int8_t *x1 = (m1 < M) ? (S.cpu_head_xq_flat + (size_t)m1 * K) : NULL;
            int8_t *dst = S.cpu_head_xq_i8mm + (size_t)mp * nb * 64;
            for (int b = 0; b < nb; b++) {
                for (int c = 0; c < 4; c++) {
                    vst1_s8(dst + b * 64 + c * 16 + 0, vld1_s8(x0 + b * 32 + c * 8));
                    if (x1) vst1_s8(dst + b * 64 + c * 16 + 8, vld1_s8(x1 + b * 32 + c * 8));
                    else    vst1_s8(dst + b * 64 + c * 16 + 8, vdup_n_s8(0));
                }
                float xm0 = S.cpu_head_xs[(size_t)m0 * nb + b];
                float xm1 = (m1 < M) ? S.cpu_head_xs[(size_t)m1 * nb + b] : 0.0f;
                float *xv = S.cpu_head_xs_vec + ((size_t)mp * nb + b) * 4;
                xv[0] = xm0; xv[1] = xm0; xv[2] = xm1; xv[3] = xm1;
                if (S.cpu_head_fmt == 2) {
                    float *xu = S.cpu_head_xs_us + ((size_t)mp * nb + b) * 4;
                    xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                    int32_t s0_i = vaddlvq_s8(vld1q_s8(x0 + b * 32)) + vaddlvq_s8(vld1q_s8(x0 + b * 32 + 16));
                    int32_t s1_i = x1 ? (vaddlvq_s8(vld1q_s8(x1 + b * 32)) + vaddlvq_s8(vld1q_s8(x1 + b * 32 + 16))) : 0;
                    float *xsm = S.cpu_head_xsum_us + ((size_t)mp * nb + b) * 4;
                    xsm[0] = (float)s0_i * xm0; xsm[1] = (float)s1_i * xm1; xsm[2] = xsm[0]; xsm[3] = xsm[1];
                }
            }
        }
    }

    int gpu_submit_err = 0;
    if (run_gpu) {
        S.gpu_t0 = now_s();
        VkSubmitInfo si = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&S.cbs[M] };
        if (S.gpu_head_q4 == 2) {
            *(volatile uint32_t *)S.b_hflag.map = 0;
            dsb_sy();
            pthread_mutex_lock(&g_vk_q_mu);
            VkResult svr = vkQueueSubmit(S.q, 1, &si, VK_NULL_HANDLE);
            pthread_mutex_unlock(&g_vk_q_mu);
            if (svr != VK_SUCCESS) {
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, svr, "vkQueueSubmit(head_q4)", __LINE__);
                __atomic_store_n(&S.gpu_head_faulted, 1, __ATOMIC_RELEASE);
                cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_HEAD_TO, "vkQueueSubmit(head_q4) error");
                run_gpu = 0;
                run_cpu = 0;
                gpu_submit_err = 1;
            }
        } else {
            pthread_mutex_lock(&g_vk_q_mu);
            VkResult svr = vkQueueSubmit(S.q, 1, &si, S.fence);
            pthread_mutex_unlock(&g_vk_q_mu);
            if (svr != VK_SUCCESS) {
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, svr, "vkQueueSubmit(head)", __LINE__);
                __atomic_store_n(&S.gpu_head_faulted, 1, __ATOMIC_RELEASE);
                cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_HEAD_TO, "vkQueueSubmit(head) error");
                run_gpu = 0;
                run_cpu = 0;
                gpu_submit_err = 1;
            }
        }
    }
    if (run_cpu) {
        S.cpu_head_t0 = now_s();
        S.head_cur_M = M;
        if (S.a520_head_mode != 0) {
            uint32_t local_off = sp->cpu_row_off - S.cpu_buf_off;
            uint32_t init_idx = (S.cpu_head_fmt == 0 && M == 1) ? local_off : (local_off / 4);
            __atomic_store_n(&S.head_next_q, init_idx, __ATOMIC_RELEASE);
        }
        if (S.a520_head_mode == 1 && S.nt_a520 > 0) dispatch_a520(JOB_HEAD);
        dispatch_pool(JOB_HEAD);
    }
    /* Keep g_cix_pool_mu held across CPU, GPU-only, and hybrid launches until tripi_head_wait(). */
    g_tls_head_locked  = 1;
    g_tls_head_M       = M;
    g_tls_head_run_cpu = run_cpu;
    g_tls_head_run_gpu = run_gpu;
    g_tls_head_gpu_err = gpu_submit_err;
}

void tripi_head_wait(int M, float *gpu_max, int32_t *gpu_id, float *cpu_max, int32_t *cpu_id,
                    double *out_gpu_ms, double *out_cpu_ms) {
    if (!g_tls_head_locked) {
        if (M >= 1 && M <= 12 && gpu_max && gpu_id && cpu_max && cpu_id) {
            for (int m = 0; m < M; m++) {
                gpu_max[m] = -3.4e38f; gpu_id[m] = -1;
                cpu_max[m] = -3.4e38f; cpu_id[m] = -1;
            }
        }
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        if (out_cpu_ms) *out_cpu_ms = 0.0;
        return;
    }
    int launched_M = g_tls_head_M;
    int run_cpu    = g_tls_head_run_cpu;
    int run_gpu    = g_tls_head_run_gpu;
    int write_out  = (M == launched_M && M >= 1 && M <= 12 && gpu_max && gpu_id && cpu_max && cpu_id);
    if (write_out) {
        for (int m = 0; m < M; m++) {
            gpu_max[m] = -3.4e38f; gpu_id[m] = -1;
            cpu_max[m] = -3.4e38f; cpu_id[m] = -1;
        }
    }
    S.gpu_last_ms = 0.0;
    if (run_cpu) {
        wait_pool();
        if (S.a520_head_mode == 1 && S.nt_a520 > 0) {
            wait_a520();
            double tot_ms = (now_s() - S.cpu_head_t0) * 1e3;
            if (tot_ms > S.cpu_head_last_ms) S.cpu_head_last_ms = tot_ms;
        }
        if (write_out) {
            for (int t = 0; t < S.nt; t++) {
                for (int m = 0; m < M; m++) {
                    if (S.ws[t].head_val[m] > cpu_max[m]) {
                        cpu_max[m] = S.ws[t].head_val[m];
                        cpu_id[m]  = S.ws[t].head_id[m];
                    }
                }
            }
            if (S.a520_head_mode == 1) {
                for (int t = 0; t < S.nt_a520; t++) {
                    for (int m = 0; m < M; m++) {
                        if (S.ws_a520[t].head_val[m] > cpu_max[m]) {
                            cpu_max[m] = S.ws_a520[t].head_val[m];
                            cpu_id[m]  = S.ws_a520[t].head_id[m];
                        }
                    }
                }
            }
        }
    } else {
        S.cpu_head_last_ms = 0.0;
    }
    int gpu_wait_err = g_tls_head_gpu_err;
    if (run_gpu) {
        if (S.gpu_head_q4 == 2) {
            volatile uint32_t *gflag = (volatile uint32_t *)S.b_hflag.map;
            uint32_t fspins = 0;
            double tf0 = now_s();
            while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77u) {
                if ((++fspins & 4095u) == 0u && (now_s() - tf0) > 5.0) {
                    cix_vk_log(TRIPI_VK_ERR_VK_CALL, VK_TIMEOUT, "gpu_flag_wait(head)", __LINE__);
                    __atomic_store_n(&S.gpu_head_faulted, 1, __ATOMIC_RELEASE);
                    cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_HEAD_TO, "gpu_flag_wait(head) 5.0s timeout");
                    gpu_wait_err = 1;
                    break;
                }
            }
        } else {
            VkResult wvr = vkWaitForFences(S.dev, 1, &S.fence, VK_TRUE, 5000000000ULL);
            if (wvr != VK_SUCCESS) {
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, wvr, "vkWaitForFences(head)", __LINE__);
                __atomic_store_n(&S.gpu_head_faulted, 1, __ATOMIC_RELEASE);
                cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_HEAD_TO, "vkWaitForFences(head) 5.0s timeout/error");
                gpu_wait_err = 1;
            } else {
                VkResult rvr = vkResetFences(S.dev, 1, &S.fence);
                if (rvr != VK_SUCCESS) {
                    cix_vk_log(TRIPI_VK_ERR_VK_CALL, rvr, "vkResetFences(head)", __LINE__);
                    __atomic_store_n(&S.gpu_head_faulted, 1, __ATOMIC_RELEASE);
                    cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_HEAD_TO, "vkResetFences(head) error");
                    gpu_wait_err = 1;
                }
            }
        }
        S.gpu_last_ms = (now_s() - S.gpu_t0) * 1e3;
        if (write_out && !gpu_wait_err) {
            const float *fv = (const float *)S.b_fmax.map;
            const uint32_t *fi = (const uint32_t *)S.b_fid.map;
            for (int m = 0; m < M; m++) { gpu_max[m] = fv[m]; gpu_id[m] = (int32_t)fi[m]; }
        }
    }
    if (gpu_wait_err && write_out) {
        /* Never publish partial CPU-slice or stale GPU results when GPU head failed. */
        for (int m = 0; m < M; m++) {
            gpu_max[m] = -3.4e38f; gpu_id[m] = -1;
            cpu_max[m] = -3.4e38f; cpu_id[m] = -1;
        }
    }
    if (out_gpu_ms) *out_gpu_ms = S.gpu_last_ms;
    if (out_cpu_ms) *out_cpu_ms = S.cpu_head_last_ms;
    g_tls_head_locked = g_tls_head_M = g_tls_head_run_cpu = g_tls_head_run_gpu = g_tls_head_gpu_err = 0;
    pthread_mutex_unlock(&g_cix_pool_mu);
}

static void *vk_a520_worker_fn(void *arg) {
    (void)arg;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(tripi_cpu_topo()->valid ? tripi_cpu_topo()->vk : 1, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    while (1) {
        int act;
        while ((act = __atomic_load_n(&S.vk_chain_active, __ATOMIC_ACQUIRE)) == 0) {
            syscall(SYS_futex, &S.vk_chain_active, FUTEX_WAIT_PRIVATE, 0, NULL, NULL, 0);
        }
        if (act < 0) return NULL;
        int last_vg = 0;
        while (1) {
            int vg;
            while ((vg = __atomic_load_n(&S.vk_step_gen, __ATOMIC_ACQUIRE)) == last_vg) {
                if (__atomic_load_n(&S.vk_chain_active, __ATOMIC_ACQUIRE) < 0) return NULL;
            }
            if (__atomic_load_n(&S.vk_chain_active, __ATOMIC_ACQUIRE) < 0) return NULL;
            last_vg = vg;
            int s = S.vk_step_idx;
            if (s < 0) break;
            double ts0 = now_s();
            volatile uint32_t *gflag = (volatile uint32_t *)S.gc_flag.map;
            *gflag = 0;
            dsb_sy();
            VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&S.gc_cur_cbs[s] };
            pthread_mutex_lock(&g_vk_q_mu);
            VkResult svr = vkQueueSubmit(S.q, 1, &sbi, S.gc_use_fence ? S.gc_fence : VK_NULL_HANDLE);
            pthread_mutex_unlock(&g_vk_q_mu);
            S.vk_sub_ms_acc += (now_s() - ts0) * 1e3;
            if (svr != VK_SUCCESS) {
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, svr, "vkQueueSubmit(a520)", __LINE__);
                __atomic_store_n(&S.gc_faulted, 1, __ATOMIC_RELEASE);
                cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, "vkQueueSubmit(a520) error");
                __atomic_store_n(&S.chain_gpu_err, 1, __ATOMIC_RELEASE);
            } else if (S.gc_use_fence) {
                VkResult fvr;
                uint32_t fspins = 0;
                double tf0 = now_s();
                while ((fvr = vkGetFenceStatus(S.dev, S.gc_fence)) == VK_NOT_READY) {
                    if ((++fspins & 4095u) == 0u && (now_s() - tf0) > 4.0) {
                        fvr = VK_TIMEOUT;
                        break;
                    }
                }
                if (fvr != VK_SUCCESS) {
                    cix_vk_log(TRIPI_VK_ERR_VK_CALL, fvr, "vkGetFenceStatus(a520)", __LINE__);
                    __atomic_store_n(&S.gc_faulted, 1, __ATOMIC_RELEASE);
                    cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, "vkGetFenceStatus(a520) 4.0s timeout/error");
                    __atomic_store_n(&S.chain_gpu_err, 1, __ATOMIC_RELEASE);
                } else {
                    VkResult rvr = vkResetFences(S.dev, 1, &S.gc_fence);
                    if (rvr != VK_SUCCESS) {
                        cix_vk_log(TRIPI_VK_ERR_VK_CALL, rvr, "vkResetFences(a520)", __LINE__);
                        __atomic_store_n(&S.gc_faulted, 1, __ATOMIC_RELEASE);
                        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, "vkResetFences(a520) error");
                        __atomic_store_n(&S.chain_gpu_err, 1, __ATOMIC_RELEASE);
                    }
                }
            } else {
                uint32_t want = (uint32_t)(s + 1);
                uint32_t fspins = 0;
                double tf0 = now_s();
                while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != want) {
                    if ((++fspins & 4095u) == 0u && (now_s() - tf0) > 4.0) {
                        cix_vk_log(TRIPI_VK_ERR_VK_CALL, VK_TIMEOUT, "gpu_flag_wait(a520)", __LINE__);
                        __atomic_store_n(&S.gc_faulted, 1, __ATOMIC_RELEASE);
                        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, "gpu_flag_wait(a520) 4.0s timeout");
                        __atomic_store_n(&S.chain_gpu_err, 1, __ATOMIC_RELEASE);
                        break;
                    }
                }
            }
            __atomic_store_n(&S.chain_gpu_ready, 1, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&S.vk_chain_active, 0, __ATOMIC_RELEASE);
    }
}

int tripi_gpu_chain_init(const char *spv_dir, size_t total_wq_bytes, size_t total_ws_bytes,
                        int max_M, int max_out_floats) {
    if (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) & CIX_DEV_GPU_CHAIN_BIT) {
        fprintf(stderr, "[tripi_hetero] refusing GPU chain init: GPU is quarantined after prior timeout/fault\n");
        return -1;
    }
    char spv_buf[1024];
    spv_dir = tripi_resolve_spv_dir(spv_dir, spv_buf, sizeof(spv_buf));
    if (!spv_dir) return -1;
    if (!S.pool_ready && tripi_init_pool(7, NULL) != 0) return -1;
    int rc = ensure_vk_init();
    if (rc != 0) return rc;

    const char *wenv = getenv("TRIPI_GPU_WAIT");
    S.gc_use_fence = (wenv && strcmp(wenv, "fence") == 0) ? 1 : 0;
    const char *wsenv = getenv("TRIPI_GPU_WS48");
    S.gc_use_ws48 = (wsenv && atoi(wsenv) != 0) ? 1 : 0;

    TriPiVkError vk_err;
    if (mk_vbuf(total_wq_bytes,                     &S.gc_wq,   &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(total_ws_bytes,                     &S.gc_ws,   &vk_err) != TRIPI_VK_OK ||
        mk_vbuf((size_t)max_M * 12288,              &S.gc_xq,   &vk_err) != TRIPI_VK_OK ||
        mk_vbuf((size_t)max_M * 96 * 8,             &S.gc_xs,   &vk_err) != TRIPI_VK_OK ||
        mk_vbuf((size_t)8 * (size_t)max_M * 768 * 4,&S.gc_part, &vk_err) != TRIPI_VK_OK ||
        mk_vbuf((size_t)max_out_floats * 4,         &S.gc_out,  &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(64,                                 &S.gc_flag, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] gpu chain buffer alloc failed: %s\n", vk_err.msg);
        return -1;
    }
    *(uint32_t *)S.gc_flag.map = 0;

    char p_gu[1280], p_dn[1280], p_guw[1280], p_dnw[1280], p_red[1280], p_nop[1280];
    snprintf(p_gu,  sizeof(p_gu),  "%s/valhall_chain_q4_gu.spv",      spv_dir);
    snprintf(p_dn,  sizeof(p_dn),  "%s/valhall_chain_q4_dn.spv",      spv_dir);
    snprintf(p_guw, sizeof(p_guw), "%s/valhall_chain_q4_gu_ws48.spv", spv_dir);
    snprintf(p_dnw, sizeof(p_dnw), "%s/valhall_chain_q4_dn_ws48.spv", spv_dir);
    snprintf(p_red, sizeof(p_red), "%s/valhall_chain_sk_red.spv",     spv_dir);
    snprintf(p_nop, sizeof(p_nop), "%s/valhall_nop.spv",              spv_dir);
    VBuf *arr_gu[5]  = { &S.gc_wq, &S.gc_ws, &S.gc_xq, &S.gc_xs, &S.gc_out };
    VBuf *arr_dn[5]  = { &S.gc_wq, &S.gc_ws, &S.gc_xq, &S.gc_xs, &S.gc_part };
    VBuf *arr_red[2] = { &S.gc_part, &S.gc_out };
    VBuf *arr_n[1]   = { &S.gc_flag };
    if (mk_vpipe(p_gu, 5, arr_gu, 32, &S.gc_pipe_gu, &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(p_dn, 5, arr_dn, 32, &S.gc_pipe_dn, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] gpu chain pipeline init failed: %s\n", vk_err.msg);
        return -1;
    }
    if (S.gc_use_ws48) {
        if (mk_vpipe(p_guw, 5, arr_gu, 32, &S.gc_pipe_gu_ws48, &vk_err) != TRIPI_VK_OK ||
            mk_vpipe(p_dnw, 5, arr_dn, 32, &S.gc_pipe_dn_ws48, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] gpu chain ws48 pipeline init failed: %s\n", vk_err.msg);
            return -1;
        }
    } else {
        memset(&S.gc_pipe_gu_ws48, 0, sizeof(S.gc_pipe_gu_ws48));
        memset(&S.gc_pipe_dn_ws48, 0, sizeof(S.gc_pipe_dn_ws48));
    }
    if (mk_vpipe(p_red, 2, arr_red, 16, &S.gc_pipe_skred, &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(p_nop, 1, arr_n,    4, &S.gc_pipe_nop,   &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] gpu chain aux pipeline init failed: %s\n", vk_err.msg);
        return -1;
    }

    VkFenceCreateInfo fci = { .sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK_RET(vkCreateFence(S.dev, &fci, NULL, &S.gc_fence));

    S.gc_wq_cursor_uvec4 = 0;
    S.gc_ws_cursor_f16   = 0;
    S.gc_nslots          = 0;
    S.gc_cb_ncache       = 0;
    S.use_gpu_chain      = 1;
    const char *avk = getenv("TRIPI_A520_VULKAN");
    S.use_a520_vk = avk ? (atoi(avk) != 0) : 1;
    if (S.use_a520_vk && !S.vk_thr_ready) {
        S.vk_chain_active = 0;
        S.vk_step_gen = 0;
        S.vk_step_idx = -1;
        if (pthread_create(&S.vk_thread, NULL, vk_a520_worker_fn, NULL) != 0) {
            fprintf(stderr, "[tripi_hetero] pthread_create(vk_a520_worker) failed; falling back to inline GPU submit\n");
            S.use_a520_vk = 0;
            S.vk_thr_ready = 0;
        } else {
            S.vk_thr_ready = 1;
        }
    }
    return 0;
}

int tripi_gpu_chain_add_slot(const uint8_t *w_packed_q4_g128, int w_packed_col_off, int N_slot, int K) {
    if (!S.use_gpu_chain || S.gc_nslots >= 256 || (w_packed_col_off & 3) || (N_slot & 3) || (K & 255)) return -1;
    size_t wq_uvec4 = ((size_t)N_slot * (size_t)K) / 32;
    size_t ws_f16   = (size_t)N_slot * (size_t)(K / 128);
    if ((S.gc_wq_cursor_uvec4 + wq_uvec4) * 16 > S.gc_wq.sz) return -2;
    if ((S.gc_ws_cursor_f16   + ws_f16)   * 2  > S.gc_ws.sz) return -3;

    int slot_id = S.gc_nslots++;
    S.gc_slots[slot_id].wq_off = (uint32_t)S.gc_wq_cursor_uvec4;
    S.gc_slots[slot_id].ws_off = (uint32_t)S.gc_ws_cursor_f16;
    S.gc_slots[slot_id].N_slot = N_slot;
    S.gc_slots[slot_id].K      = K;

    uint8_t  *wq_dst = (uint8_t  *)S.gc_wq.map + S.gc_wq_cursor_uvec4 * 16;
    uint16_t *ws_dst = (uint16_t *)S.gc_ws.map + S.gc_ws_cursor_f16;

    int n_g256 = K / 256;
    int q0 = w_packed_col_off / 4;
    int n_q = N_slot / 4;
    for (int g2 = 0; g2 < n_g256; g2++) {
        int ga = g2 * 2, gb = ga + 1;
        uint16_t *wsa = ws_dst + (size_t)ga * N_slot;
        uint16_t *wsb = ws_dst + (size_t)gb * N_slot;
        for (int ql = 0; ql < n_q; ql++) {
            int q = q0 + ql;
            int n_loc = ql * 4;
            const uint8_t *p = w_packed_q4_g128 + ((size_t)q * n_g256 + g2) * 528;
            const uint16_t *sp = (const uint16_t *)(p + 512);
            for (int rr = 0; rr < 4; rr++) {
                wsa[n_loc + rr] = sp[rr];
                wsb[n_loc + rr] = sp[4 + rr];
            }
        }
        for (int bp = 0; bp < 4; bp++) {
            int g = g2 * 2 + (bp >> 1);
            int s_e = (bp & 1) * 2;
            int s_o = s_e + 1;
            uint8_t *wq_e_base = wq_dst + (size_t)(g * 4 + s_e) * N_slot * 16;
            uint8_t *wq_o_base = wq_dst + (size_t)(g * 4 + s_o) * N_slot * 16;
            for (int ql = 0; ql < n_q; ql++) {
                int q = q0 + ql;
                int n_loc = ql * 4;
                const uint8_t *src_bp = w_packed_q4_g128 + ((size_t)q * n_g256 + g2) * 528 + bp * 128;
                for (int rr = 0; rr < 4; rr++) {
                    int pair_off = (rr >= 2) ? 64 : 0;
                    int rip_off  = (rr & 1)  ? 8  : 0;
                    uint8_t u_e[32], u_o[32];
                    for (int c = 0; c < 4; c++) {
                        const uint8_t *sc = src_bp + pair_off + c * 16 + rip_off;
                        for (int j = 0; j < 8; j++) {
                            uint8_t b = sc[j];
                            u_e[c * 8 + j] = b & 0x0F;
                            u_o[c * 8 + j] = b >> 4;
                        }
                    }
                    uint8_t *de  = wq_e_base + (size_t)(n_loc + rr) * 16;
                    uint8_t *do_ = wq_o_base + (size_t)(n_loc + rr) * 16;
                    for (int j = 0; j < 16; j++) {
                        de[j]  = (uint8_t)(u_e[j] | (u_e[16 + j] << 4));
                        do_[j] = (uint8_t)(u_o[j] | (u_o[16 + j] << 4));
                    }
                }
            }
        }
    }

    S.gc_wq_cursor_uvec4 += wq_uvec4;
    S.gc_ws_cursor_f16   += ws_f16;
    return slot_id;
}

static VkCommandBuffer *gc_get_or_record_cbs(const TriPiChainStep *steps, int n_steps) {
    uint64_t sig = 14695981039346656037ULL ^ (uint64_t)n_steps;
    int has_any = 0;
    for (int s = 0; s < n_steps; s++) {
        const TriPiChainStep *st = &steps[s];
        if (st->gpu_N > 0 && st->gpu_slot >= 0) {
            has_any = 1;
            uint64_t v = ((uint64_t)(uint32_t)s << 48)
                       ^ ((uint64_t)(uint32_t)st->gpu_slot << 36)
                       ^ ((uint64_t)(uint32_t)st->gpu_N << 20)
                       ^ ((uint64_t)(uint32_t)st->gpu_col_off << 8)
                       ^ ((uint64_t)(uint32_t)st->M << 2)
                       ^ (uint64_t)(uint32_t)st->gpu_sk;
            sig = (sig ^ v) * 1099511628211ULL;
        }
    }
    if (!has_any) return NULL;
    for (int i = 0; i < S.gc_cb_ncache; i++) {
        if (S.gc_cb_cache[i].sig == sig && S.gc_cb_cache[i].n_steps == n_steps) {
            return S.gc_cb_cache[i].cbs;
        }
    }
    if (S.gc_cb_ncache >= 32) return NULL;

    VkCommandBuffer *cbs = calloc((size_t)n_steps, sizeof(VkCommandBuffer));
    if (!cbs) return NULL;
    pthread_mutex_lock(&g_vk_q_mu);
    for (int s = 0; s < n_steps; s++) {
        const TriPiChainStep *st = &steps[s];
        if (st->gpu_N <= 0 || st->gpu_slot < 0) continue;
        int sl = st->gpu_slot;
        uint32_t N_run = (uint32_t)st->gpu_N;
        uint32_t K = (uint32_t)st->K;
        uint32_t M = (uint32_t)st->M;
        uint32_t SK = (st->gpu_sk > 1) ? (uint32_t)st->gpu_sk : 1u;
        int is_dn = (st->kind == 3 || SK > 1u);
        int use_ws = (S.gc_use_ws48 && M == 48u);
        VPipe *vp = is_dn ? (use_ws ? &S.gc_pipe_dn_ws48 : &S.gc_pipe_dn)
                          : (use_ws ? &S.gc_pipe_gu_ws48 : &S.gc_pipe_gu);

        VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool=S.pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
        VkResult cbvr = vkAllocateCommandBuffers(S.dev, &ai, &cbs[s]);
        if (cbvr != VK_SUCCESS) {
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkAllocateCommandBuffers(chain)", __LINE__);
            for (int k = 0; k < s; k++) if (cbs[k]) vkFreeCommandBuffers(S.dev, S.pool, 1, &cbs[k]);
            pthread_mutex_unlock(&g_vk_q_mu);
            free(cbs);
            return NULL;
        }
        VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        cbvr = vkBeginCommandBuffer(cbs[s], &bi);
        if (cbvr != VK_SUCCESS) {
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkBeginCommandBuffer(chain)", __LINE__);
            for (int k = 0; k <= s; k++) if (cbs[k]) vkFreeCommandBuffers(S.dev, S.pool, 1, &cbs[k]);
            pthread_mutex_unlock(&g_vk_q_mu);
            free(cbs);
            return NULL;
        }

        vkCmdBindPipeline(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, vp->pipe);
        vkCmdBindDescriptorSets(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, vp->pl, 0, 1, &vp->ds, 0, NULL);
        uint32_t pc[8] = {
            S.gc_slots[sl].wq_off, S.gc_slots[sl].ws_off,
            (uint32_t)S.gc_slots[sl].N_slot, N_run, K, M,
            is_dn ? SK : (uint32_t)st->gstride, (uint32_t)st->gpu_col_off
        };
        vkCmdPushConstants(cbs[s], vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
        vkCmdDispatch(cbs[s], (N_run + 31u) / 32u, use_ws ? 1u : ((M + 7u) / 8u), is_dn ? SK : 1u);

        if (is_dn) {
            VkMemoryBarrier mbr = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_SHADER_READ_BIT };
            vkCmdPipelineBarrier(cbs[s], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbr, 0, NULL, 0, NULL);
            vkCmdBindPipeline(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, S.gc_pipe_skred.pipe);
            vkCmdBindDescriptorSets(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, S.gc_pipe_skred.pl, 0, 1, &S.gc_pipe_skred.ds, 0, NULL);
            uint32_t pcr[4] = { N_run, M, SK, (uint32_t)st->gstride };
            vkCmdPushConstants(cbs[s], S.gc_pipe_skred.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pcr);
            vkCmdDispatch(cbs[s], (M * N_run + 127u) / 128u, 1, 1);
        }

        if (!S.gc_use_fence) {
            VkMemoryBarrier mb1 = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask=VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
            vkCmdPipelineBarrier(cbs[s], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                0, 1, &mb1, 0, NULL, 0, NULL);

            vkCmdBindPipeline(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, S.gc_pipe_nop.pipe);
            vkCmdBindDescriptorSets(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, S.gc_pipe_nop.pl, 0, 1, &S.gc_pipe_nop.ds, 0, NULL);
            uint32_t seq = (uint32_t)(s + 1);
            vkCmdPushConstants(cbs[s], S.gc_pipe_nop.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &seq);
            vkCmdDispatch(cbs[s], 1, 1, 1);

            VkMemoryBarrier mb2 = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_HOST_READ_BIT };
            vkCmdPipelineBarrier(cbs[s], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb2, 0, NULL, 0, NULL);
        }
        cbvr = vkEndCommandBuffer(cbs[s]);
        if (cbvr != VK_SUCCESS) {
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkEndCommandBuffer(chain)", __LINE__);
            for (int k = 0; k <= s; k++) if (cbs[k]) vkFreeCommandBuffers(S.dev, S.pool, 1, &cbs[k]);
            pthread_mutex_unlock(&g_vk_q_mu);
            free(cbs);
            return NULL;
        }
    }
    pthread_mutex_unlock(&g_vk_q_mu);
    int idx = S.gc_cb_ncache++;
    S.gc_cb_cache[idx].sig     = sig;
    S.gc_cb_cache[idx].n_steps = n_steps;
    S.gc_cb_cache[idx].cbs     = cbs;
    return cbs;
}

int tripi_chain_arm(const TriPiChainStep *steps, int n_steps,
                    volatile int32_t *req_lines, volatile int32_t *ack_word, int n_req_lines) {
    pthread_mutex_lock(&g_cix_pool_mu);
    S.chain_steps    = steps;
    S.chain_nsteps   = n_steps;
    S.chain_req      = req_lines;
    S.chain_ack      = ack_word;
    S.chain_nreq     = n_req_lines;
    S.chain_step_idx = -1;
    __atomic_store_n(&S.chain_cancel, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&S.chain_gpu_err, 0, __ATOMIC_RELEASE);
    S.chain_aborted  = 0;
    int need_gpu = 0;
    for (int i = 0; i < n_steps; i++) {
        if (steps[i].gpu_N > 0 && steps[i].gpu_slot >= 0) { need_gpu = 1; break; }
    }
    S.gc_cur_cbs     = S.use_gpu_chain ? gc_get_or_record_cbs(steps, n_steps) : NULL;
    if (need_gpu && S.gc_cur_cbs == NULL) {
        fprintf(stderr, "[tripi_hetero] chain rejected: mandatory GPU command buffer recording failed\n");
        S.chain_stats = (TriPiChainStats){0};
        S.chain_stats.err = -1;
        pthread_mutex_unlock(&g_cix_pool_mu);
        return -1;
    }
    S.prep_a520_in_chain = 0;
    if (S.a520_prep_mode == 2 && S.prep_a520_ready && n_steps > 0 && S.fast_prep &&
        steps[0].M >= 24 && (steps[0].M % 12) == 0 && (steps[0].fmt == 1 || steps[0].fmt == 3)) {
        int all_ok = 1;
        for (int i = 0; i < n_steps; i++) {
            if (steps[i].M < 24 || (steps[i].M % 12) != 0 || (steps[i].fmt != 1 && steps[i].fmt != 3)) { all_ok = 0; break; }
        }
        if (all_ok) {
            S.prep_a520_in_chain = 1;
            S.prep_a520_gen = 0;
            S.prep_a520_step = -1;
            S.prep_a520_exited = 0;
            __atomic_fetch_add(&S.prep_a520_epoch, 1, __ATOMIC_RELEASE);
            syscall(SYS_futex, &S.prep_a520_epoch, FUTEX_WAKE_PRIVATE, 3, NULL, NULL, 0);
        }
    }
    if (S.use_a520_vk && S.vk_thr_ready && S.gc_cur_cbs != NULL) {
        while (__atomic_load_n(&S.vk_chain_active, __ATOMIC_ACQUIRE) != 0) {}
        S.vk_step_gen = 0;
        S.vk_step_idx = -1;
        S.vk_sub_ms_acc = 0.0;
        __atomic_store_n(&S.vk_chain_active, 1, __ATOMIC_RELEASE);
        syscall(SYS_futex, &S.vk_chain_active, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
    }
    __atomic_store_n(&S.chain_step_gen, 0, __ATOMIC_RELEASE);
    dispatch_pool(JOB_CHAIN_FFN);
    return 0;
}

void tripi_chain_cancel(void) {
    if (S.chain_aborted) {
        S.chain_aborted = 0;
        pthread_mutex_unlock(&g_cix_pool_mu);
        return;
    }
    __atomic_store_n(&S.chain_cancel, 1, __ATOMIC_RELEASE);
    wait_pool();
    __atomic_store_n(&S.chain_cancel, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_cix_pool_mu);
}

int tripi_chain_wait(TriPiChainStats *out_stats) {
    if (S.chain_aborted) {
        TriPiChainStats st_copy = S.chain_stats;
        S.chain_aborted = 0;
        pthread_mutex_unlock(&g_cix_pool_mu);
        if (out_stats) *out_stats = st_copy;
        return st_copy.err;
    }
    wait_pool();
    TriPiChainStats st_copy = S.chain_stats;
    pthread_mutex_unlock(&g_cix_pool_mu);
    if (out_stats) *out_stats = st_copy;
    return st_copy.err;
}

int tripi_mtp_head_init(int vocab, int K, const int8_t *wq_src, const uint16_t *ws_src) {
    if (!S.pool_ready && tripi_init_pool(7, NULL) != 0) return -1;
    S.use_mtp = 1;
    S.mtp_vocab = vocab;
    S.mtp_K = K;
    S.mtp_nb = K / 32;
    S.mtp_hot_N = vocab;
    S.mtp_t2_thresh = 0.0f;
    S.mtp_run_base = 0;
    S.mtp_run_n = vocab;
    S.mtp_t2_scans = 0;
    S.mtp_t2_total = 0;
    free(S.mtp_vocab_ids);
    S.mtp_vocab_ids = NULL;
    free(S.mtp_w_packed);
    S.mtp_w_packed = NULL;
    const char *q4_env = getenv("TRIPI_MTP_HEAD_Q4");
    S.mtp_q4 = ((q4_env && atoi(q4_env) != 0) && K == 256) ? 1 : 0;

    if (S.mtp_q4) {
        S.mtp_row_bytes = 136; // 128B nibbles + 8B (4 fp16 scales for g=64) = 35.6 MB!
        size_t sz = ((size_t)vocab * 136 + 63) & ~63ULL;
        S.mtp_w_packed = aligned_alloc(64, sz);
        for (int r = 0; r < vocab; r++) {
            const int8_t *wr = wq_src + (size_t)r * 256;
            const __fp16 *sr = (const __fp16 *)ws_src + (size_t)r * 8;
            uint8_t u[256];
            uint8_t *dst = S.mtp_w_packed + (size_t)r * 136;
            __fp16 *sp = (__fp16 *)(dst + 128);
            for (int g = 0; g < 4; g++) {
                float wf[64], amax = 0.0f;
                for (int sb = 0; sb < 2; sb++) {
                    float sc = (float)sr[g * 2 + sb];
                    const int8_t *wb = wr + (g * 2 + sb) * 32;
                    for (int j = 0; j < 32; j++) {
                        float v = (float)wb[j] * sc;
                        wf[sb * 32 + j] = v;
                        float av = fabsf(v);
                        if (av > amax) amax = av;
                    }
                }
                __fp16 sh = (__fp16)(amax / 7.0f + 1e-12f);
                float sf = (float)sh;
                float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                sp[g] = sh;
                for (int j = 0; j < 64; j++) {
                    int qi = (int)lrintf(wf[j] * inv);
                    if (qi > 7) qi = 7; else if (qi < -7) qi = -7;
                    u[g * 64 + j] = (uint8_t)(qi + 8);
                }
            }
            for (int j = 0; j < 64; j++) {
                dst[j]      = (uint8_t)((u[j] & 15) | ((u[128 + j] & 15) << 4));
                dst[64 + j] = (uint8_t)((u[64 + j] & 15) | ((u[192 + j] & 15) << 4));
            }
        }
        return 0;
    }

    S.mtp_row_bytes = K + S.mtp_nb * 2;
    size_t sz = ((size_t)vocab * S.mtp_row_bytes + 63) & ~63ULL;
    S.mtp_w_packed = aligned_alloc(64, sz);
    for (int r = 0; r < vocab; r++) {
        uint8_t *dst = S.mtp_w_packed + (size_t)r * S.mtp_row_bytes;
        memcpy(dst, wq_src + (size_t)r * K, (size_t)K);
        memcpy(dst + K, ws_src + (size_t)r * S.mtp_nb, (size_t)S.mtp_nb * 2);
    }
    return 0;
}

int tripi_mtp_head_set_tier2(int hot_N, const int32_t *perm_ids, float prob_thresh,
                            uint64_t *out_cold_scans, uint64_t *out_total) {
    if (out_cold_scans) *out_cold_scans = S.mtp_t2_scans;
    if (out_total)      *out_total      = S.mtp_t2_total;
    if (hot_N < 0) return 0; // query-only mode
    if (!S.use_mtp || !S.mtp_w_packed) return -1;
    int V = S.mtp_vocab, rb = S.mtp_row_bytes;
    if (perm_ids != NULL) {
        size_t sz = ((size_t)V * (size_t)rb + 63) & ~63ULL;
        uint8_t *nw = aligned_alloc(64, sz);
        int32_t *ni = aligned_alloc(64, (((size_t)V * 4) + 63) & ~63ULL);
        if (!nw || !ni) { free(nw); free(ni); return -2; }
        for (int i = 0; i < V; i++) {
            int src_r = perm_ids[i];
            if (src_r < 0 || src_r >= V) src_r = 0;
            ni[i] = src_r;
            memcpy(nw + (size_t)i * rb, S.mtp_w_packed + (size_t)src_r * rb, (size_t)rb);
        }
        free(S.mtp_w_packed);
        free(S.mtp_vocab_ids);
        S.mtp_w_packed = nw;
        S.mtp_vocab_ids = ni;
    }
    S.mtp_hot_N = (hot_N > 0 && hot_N <= V) ? hot_N : V;
    S.mtp_t2_thresh = prob_thresh;
    S.mtp_t2_scans = 0;
    S.mtp_t2_total = 0;
    return 0;
}

void tripi_mtp_head_run(const float *x_raw, const float *w_out, float eps,
                       int32_t *out_id, float *out_prob, double *out_ms) {
    pthread_mutex_lock(&g_cix_pool_mu);
    S.mtp_t0 = now_s();
    int K = S.mtp_K;
    float hn[1024];
    mf_rms_norm(x_raw, w_out, K, eps, hn);
    if (S.mtp_q4) mf_quant_q8_g64(hn, K, S.mtp_xq4, S.mtp_xs4, S.mtp_xoff4);
    else          mf_quant_q8(hn, K, S.mtp_xq, S.mtp_xs);

    int hot_n = (S.mtp_hot_N > 0 && S.mtp_hot_N < S.mtp_vocab) ? S.mtp_hot_N : S.mtp_vocab;
    S.mtp_run_base = 0;
    S.mtp_run_n = hot_n;
    dispatch_pool(JOB_MTP_HEAD);
    wait_pool();

    float gmax = -3.4e38f;
    int32_t gid = 0;
    for (int t = 0; t < S.nt; t++) {
        if (S.ws[t].mtp_max > gmax) { gmax = S.ws[t].mtp_max; gid = S.ws[t].mtp_id; }
    }
    double gsum = 0.0;
    for (int t = 0; t < S.nt; t++) {
        float d = S.ws[t].mtp_max - gmax;
        if (d > -20.0f) gsum += S.ws[t].mtp_sum * (double)expf(d);
    }
    float prob = (gsum > 0.0) ? (float)(1.0 / gsum) : 1.0f;
    S.mtp_t2_total++;
    if (hot_n < S.mtp_vocab && prob < S.mtp_t2_thresh) {
        S.mtp_t2_scans++;
        float t1_max = gmax; int32_t t1_id = gid; double t1_sum = gsum;
        S.mtp_run_base = hot_n;
        S.mtp_run_n = S.mtp_vocab - hot_n;
        dispatch_pool(JOB_MTP_HEAD);
        wait_pool();
        gmax = t1_max; gid = t1_id;
        for (int t = 0; t < S.nt; t++) {
            if (S.ws[t].mtp_max > gmax) { gmax = S.ws[t].mtp_max; gid = S.ws[t].mtp_id; }
        }
        gsum = 0.0;
        {
            float d = t1_max - gmax;
            if (d > -20.0f) gsum += t1_sum * (double)expf(d);
        }
        for (int t = 0; t < S.nt; t++) {
            float d = S.ws[t].mtp_max - gmax;
            if (d > -20.0f) gsum += S.ws[t].mtp_sum * (double)expf(d);
        }
        prob = (gsum > 0.0) ? (float)(1.0 / gsum) : 1.0f;
    }
    *out_id   = S.mtp_vocab_ids ? S.mtp_vocab_ids[gid] : gid;
    *out_prob = prob;
    if (out_ms) *out_ms = (now_s() - S.mtp_t0) * 1e3;
    pthread_mutex_unlock(&g_cix_pool_mu);
}

static void *alloc_copy64(const void *src, size_t nbytes) {
    if (!src || nbytes == 0) return NULL;
    void *p = aligned_alloc(64, (nbytes + 63u) & ~63ULL);
    if (!p) return NULL;
    memcpy(p, src, nbytes);
    return p;
}

int tripi_mtp_full_init(int vocab, int H, int H_out, int NH, int FF, int W_swa, float eps,
                       const int8_t *emb_wq, const uint16_t *emb_ws,
                       const int8_t *pre_wq, const uint16_t *pre_ws,
                       const int8_t *post_wq, const uint16_t *post_ws,
                       const int8_t *head_wq, const uint16_t *head_ws,
                       const float *w_out,
                       const TriPiMtpLayer layers[4],
                       const float *cs_loc, const float *cs_glo, int tmax) {
    if (!S.pool_ready && tripi_init_pool(7, NULL) != 0) return -1;
    if (tripi_mtp_head_init(vocab, H, head_wq, head_ws) != 0) return -1;

    S.use_mtp_full = 0;
    S.mf_vocab = vocab; S.mf_H = H; S.mf_H_out = H_out; S.mf_NH = NH;
    S.mf_FF = FF; S.mf_W_swa = W_swa; S.mf_eps = eps; S.mf_tmax = tmax;
    S.mf_emb_wq = emb_wq;
    S.mf_emb_ws = emb_ws;

    int oom = 0;
    S.mf_pre_wq  = alloc_copy64(pre_wq,  (size_t)H * (2 * H_out));
    S.mf_pre_ws  = alloc_copy64(pre_ws,  (size_t)H * (2 * H_out / 32) * 2);
    S.mf_post_wq = alloc_copy64(post_wq, (size_t)H_out * H);
    S.mf_post_ws = alloc_copy64(post_ws, (size_t)H_out * (H / 32) * 2);
    S.mf_w_out   = alloc_copy64(w_out,   (size_t)H * 4);
    S.mf_cs_loc  = alloc_copy64(cs_loc,  (size_t)tmax * 256 * 4);
    S.mf_cs_glo  = alloc_copy64(cs_glo,  (size_t)tmax * 512 * 4);
    if (!S.mf_pre_wq || !S.mf_pre_ws || !S.mf_post_wq || !S.mf_post_ws ||
        !S.mf_w_out || !S.mf_cs_loc || !S.mf_cs_glo) oom = 1;

    memset(S.mf_L, 0, sizeof(S.mf_L));
    for (int l = 0; l < 4 && !oom; l++) {
        int hd = layers[l].hd, qn = NH * hd;
        S.mf_L[l].hd = hd; S.mf_L[l].is_swa = layers[l].is_swa;
        S.mf_L[l].q_wq  = alloc_copy64(layers[l].q_wq,  (size_t)qn * H);
        S.mf_L[l].q_ws  = alloc_copy64(layers[l].q_ws,  (size_t)qn * (H / 32) * 2);
        S.mf_L[l].o_wq  = alloc_copy64(layers[l].o_wq,  (size_t)H * qn);
        S.mf_L[l].o_ws  = alloc_copy64(layers[l].o_ws,  (size_t)H * (qn / 32) * 2);
        S.mf_L[l].gu_wq = alloc_copy64(layers[l].gu_wq, (size_t)(2 * FF) * H);
        S.mf_L[l].gu_ws = alloc_copy64(layers[l].gu_ws, (size_t)(2 * FF) * (H / 32) * 2);
        S.mf_L[l].dn_wq = alloc_copy64(layers[l].dn_wq, (size_t)H * FF);
        S.mf_L[l].dn_ws = alloc_copy64(layers[l].dn_ws, (size_t)H * (FF / 32) * 2);
        S.mf_L[l].w_in    = alloc_copy64(layers[l].w_in,    (size_t)H * 4);
        S.mf_L[l].qnw     = alloc_copy64(layers[l].qnw,     (size_t)hd * 4);
        S.mf_L[l].w_ffn   = alloc_copy64(layers[l].w_ffn,   (size_t)H * 4);
        S.mf_L[l].wv_attn = alloc_copy64(layers[l].wv_attn, (size_t)(H + 1) * 4);
        S.mf_L[l].wv_ffw  = alloc_copy64(layers[l].wv_ffw,  (size_t)(H + 1) * 4);
        if (!S.mf_L[l].q_wq || !S.mf_L[l].q_ws || !S.mf_L[l].o_wq || !S.mf_L[l].o_ws ||
            !S.mf_L[l].gu_wq || !S.mf_L[l].gu_ws || !S.mf_L[l].dn_wq || !S.mf_L[l].dn_ws ||
            !S.mf_L[l].w_in || !S.mf_L[l].qnw || !S.mf_L[l].w_ffn ||
            !S.mf_L[l].wv_attn || !S.mf_L[l].wv_ffw) {
            oom = 1;
        }
    }

    S.mf_k_loc = oom ? NULL : aligned_alloc(64, (size_t)(W_swa + 32) * 256 * 4);
    S.mf_v_loc = oom ? NULL : aligned_alloc(64, (size_t)(W_swa + 32) * 256 * 4);
    S.mf_k_glo = oom ? NULL : aligned_alloc(64, (size_t)tmax * 512 * 4);
    S.mf_v_glo = oom ? NULL : aligned_alloc(64, (size_t)tmax * 512 * 4);
    if (!S.mf_k_loc || !S.mf_v_loc || !S.mf_k_glo || !S.mf_v_glo) oom = 1;

    if (oom) {
        free(S.mf_pre_wq); free(S.mf_pre_ws); free(S.mf_post_wq); free(S.mf_post_ws);
        free(S.mf_w_out); free(S.mf_cs_loc); free(S.mf_cs_glo);
        S.mf_pre_wq = NULL; S.mf_pre_ws = NULL; S.mf_post_wq = NULL; S.mf_post_ws = NULL;
        S.mf_w_out = NULL; S.mf_cs_loc = NULL; S.mf_cs_glo = NULL;
        for (int l = 0; l < 4; l++) {
            free(S.mf_L[l].q_wq); free(S.mf_L[l].q_ws); free(S.mf_L[l].o_wq); free(S.mf_L[l].o_ws);
            free(S.mf_L[l].gu_wq); free(S.mf_L[l].gu_ws); free(S.mf_L[l].dn_wq); free(S.mf_L[l].dn_ws);
            free(S.mf_L[l].w_in); free(S.mf_L[l].qnw); free(S.mf_L[l].w_ffn);
            free(S.mf_L[l].wv_attn); free(S.mf_L[l].wv_ffw);
        }
        memset(S.mf_L, 0, sizeof(S.mf_L));
        free(S.mf_k_loc); free(S.mf_v_loc); free(S.mf_k_glo); free(S.mf_v_glo);
        S.mf_k_loc = NULL; S.mf_v_loc = NULL; S.mf_k_glo = NULL; S.mf_v_glo = NULL;
        S.use_mtp_full = 0;
        return -1;
    }
    S.use_mtp_full = 1;
    return 0;
}

int tripi_mtp_full_chain(int32_t start_tok, const float *h_init, int pos_P, int kmax, float tau,
                        const void *kc_loc_va, const void *vc_loc_va, int ring_loc,
                        const void *kc_glo_va, const void *vc_glo_va, int kv_is_f16,
                        int32_t *out_toks, float *out_probs,
                        double *out_kv_ms, double *out_body_ms, double *out_head_ms) {
    pthread_mutex_lock(&g_cix_pool_mu);
    S.mf_cur_tok   = start_tok;
    memcpy(S.mf_h_cur, h_init, (size_t)S.mf_H_out * 4);
    S.mf_pos_P     = pos_P;
    S.mf_kmax      = kmax;
    S.mf_tau       = tau;
    S.mf_kc_loc_va = kc_loc_va;
    S.mf_vc_loc_va = vc_loc_va;
    S.mf_ring_loc  = ring_loc;
    S.mf_kc_glo_va = kc_glo_va;
    S.mf_vc_glo_va = vc_glo_va;
    S.mf_kv_is_f16 = kv_is_f16;
    S.mf_out_toks  = out_toks;
    S.mf_out_probs = out_probs;
    S.mf_n_out     = 0;
    S.mf_stop      = 0;
    int lo_loc     = pos_P - (S.mf_W_swa - 1);
    if (lo_loc < 0) lo_loc = 0;
    S.mf_lo_loc    = lo_loc;
    S.mf_T_loc     = pos_P - lo_loc;
    S.mf_T_glo     = pos_P;
    S.mf_bar_cnt   = 0;
    S.mf_bar_sense = 0;

    dispatch_pool(JOB_MTP_CHAIN);
    wait_pool();

    int n_out_copy = S.mf_n_out;
    if (out_kv_ms)   *out_kv_ms   = S.mf_kv_ms;
    if (out_body_ms) *out_body_ms = S.mf_body_ms;
    if (out_head_ms) *out_head_ms = S.mf_head_ms;
    pthread_mutex_unlock(&g_cix_pool_mu);
    return n_out_copy;
}

double tripi_bench_gemm(const uint8_t *w_packed, int fmt, int N, int K, int M,
                       const float *x_f32, float *out_f32, int reps) {
    int nb = K / 32, mpairs = (M + 1) / 2, rt = (M <= 4) ? 1 : 2;
    int ng = (N + 47) / 48, gstride = 1152;
    float *ct = aligned_alloc(64, (size_t)ng * gstride * 4);
    if (!ct) return -1.0;
    memset(ct, 0, (size_t)ng * gstride * 4);

    pthread_mutex_lock(&g_cix_pool_mu);
    if (!S.pool_ready && tripi_init_pool_locked(7, NULL) != 0) {
        pthread_mutex_unlock(&g_cix_pool_mu);
        free(ct);
        return -1.0;
    }
    // Quantize x_f32 [M, K] into S.chain_xq_i8mm + S.chain_xs_vec / S.chain_xs_us
    int8_t xq[8][MAX_K_CHAIN];
    memset(xq, 0, sizeof(xq));
    memset(S.chain_xs, 0, (size_t)8 * nb * 4);
    if (fmt == 1) {
        int n_g128 = K / 128;
        float sc_g[8][128], sum_g[8][128];
        memset(sc_g, 0, sizeof(sc_g)); memset(sum_g, 0, sizeof(sum_g));
        for (int m = 0; m < M; m++) {
            const float *xr = x_f32 + (size_t)m * K;
            for (int g = 0; g < n_g128; g++) {
                float32x4_t vmax = vdupq_n_f32(0.0f);
                for (int j = 0; j < 128; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xr + g * 128 + j)));
                float sc = vmaxvq_f32(vmax) / 127.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                sc_g[m][g] = sc;
                float32x4_t vinv = vdupq_n_f32(inv);
                int32_t s_acc = 0;
                for (int j = 0; j < 128; j += 16) {
                    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + g * 128 + j +  0), vinv));
                    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + g * 128 + j +  4), vinv));
                    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + g * 128 + j +  8), vinv));
                    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + g * 128 + j + 12), vinv));
                    int8x16_t q16 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                                vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
                    vst1q_s8(&xq[m][g * 128 + j], q16);
                    s_acc += vaddlvq_s8(q16);
                }
                sum_g[m][g] = (float)s_acc * sc;
            }
        }
        for (int mp = 0; mp < mpairs; mp++) {
            for (int b = 0; b < nb; b++) {
                int8_t *dst = S.chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
                for (int c = 0; c < 4; c++) {
                    memcpy(dst + c * 16 + 0, xq[mp * 2] + b * 32 + c * 8, 8);
                    memcpy(dst + c * 16 + 8, xq[mp * 2 + 1] + b * 32 + c * 8, 8);
                }
            }
            for (int g = 0; g < n_g128; g++) {
                float *xu = S.chain_xs_us + ((size_t)mp * n_g128 + g) * 4;
                xu[0] = sc_g[mp * 2][g]; xu[1] = sc_g[mp * 2 + 1][g]; xu[2] = xu[0]; xu[3] = xu[1];
                float *xsm = S.chain_xsum_us + ((size_t)mp * n_g128 + g) * 4;
                xsm[0] = -8.0f * sum_g[mp * 2][g]; xsm[1] = -8.0f * sum_g[mp * 2 + 1][g]; xsm[2] = xsm[0]; xsm[3] = xsm[1];
            }
        }
    } else {
        for (int m = 0; m < M; m++) mf_quant_q8(x_f32 + (size_t)m * K, K, xq[m], S.chain_xs + (size_t)m * nb);
        for (int b = 0; b < nb; b++) {
            for (int mp = 0; mp < mpairs; mp++) {
                int8_t *dst = S.chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
                for (int c = 0; c < 4; c++) {
                    memcpy(dst + c * 16 + 0, xq[mp * 2] + b * 32 + c * 8, 8);
                    memcpy(dst + c * 16 + 8, xq[mp * 2 + 1] + b * 32 + c * 8, 8);
                }
                float *xv = S.chain_xs_vec + ((size_t)mp * nb + b) * 4;
                xv[0] = S.chain_xs[(size_t)(mp * 2) * nb + b];
                xv[1] = xv[0];
                xv[2] = S.chain_xs[(size_t)(mp * 2 + 1) * nb + b];
                xv[3] = xv[2];
                if (fmt == 2) {
                    float *xu = S.chain_xs_us + ((size_t)mp * nb + b) * 4;
                    xu[0] = xv[0]; xu[1] = xv[2]; xu[2] = xv[0]; xu[3] = xv[2];
                    const int8_t *x0 = xq[mp * 2] + b * 32, *x1 = xq[mp * 2 + 1] + b * 32;
                    int32_t s0_i = vaddlvq_s8(vld1q_s8(x0)) + vaddlvq_s8(vld1q_s8(x0 + 16));
                    int32_t s1_i = vaddlvq_s8(vld1q_s8(x1)) + vaddlvq_s8(vld1q_s8(x1 + 16));
                    float *xsm = S.chain_xsum_us + ((size_t)mp * nb + b) * 4;
                    xsm[0] = (float)s0_i * xv[0]; xsm[1] = (float)s1_i * xv[2]; xsm[2] = xsm[0]; xsm[3] = xsm[1];
                }
            }
        }
    }

    TriPiChainStep st = { (const int8_t *)w_packed, NULL, NULL, ct, K, 0, N, gstride, M, rt, 2, fmt, -1, 0, 0, 0, 1 };
    S.chain_steps = &st;
    // Warmup
    dispatch_pool(JOB_BENCH_STEP); wait_pool();
    double t0 = now_s();
    for (int i = 0; i < reps; i++) { dispatch_pool(JOB_BENCH_STEP); wait_pool(); }
    double dt_ms = (now_s() - t0) * 1e3 / (double)reps;
    pthread_mutex_unlock(&g_cix_pool_mu);

    // Unpack ct -> out_f32 [M, N]
    for (int col = 0; col < N; col++) {
        float *f = ct + (size_t)(col / 48) * gstride + ((col % 48) / 16) * 192 + ((col % 16) / 4) * 16;
        int c4 = col % 4;
        for (int m = 0; m < M; m++) {
            int rq = m / 4, rm = m % 4;
            out_f32[(size_t)m * N + col] = f[rq * 64 + rm * 4 + c4];
        }
    }
    free(ct);
    return dt_ms;
}

#include "tripi_dflash2.inc"
#include "tripi_gpu_v4.inc"

void tripi_shutdown(void) {
    /* P0-2: Atomically check-and-defer under g_shb_mu so no TOCTOU race can lose
     * a deferred shutdown or allow a new bank claim mid-teardown. */
    if (tripi_gpu_shared_bank_begin_shutdown() != 0) {
        return;
    }
    pthread_mutex_lock(&g_cix_pool_mu);
    tripi_dflash2_free();
    tripi_zaya_draft_free();
    if (S.pool_ready) {
        if (S.prep_a520_ready) {
            __atomic_store_n(&S.prep_a520_epoch, -1, __ATOMIC_RELEASE);
            syscall(SYS_futex, &S.prep_a520_epoch, FUTEX_WAKE_PRIVATE, 3, NULL, NULL, 0);
            for (int i = 0; i < 3; i++) pthread_join(S.prep_a520_threads[i], NULL);
            S.prep_a520_ready = 0;
        }
        if (S.vk_thr_ready) {
            S.vk_step_idx = -1;
            __atomic_store_n(&S.vk_chain_active, -1, __ATOMIC_RELEASE);
            __atomic_fetch_add(&S.vk_step_gen, 1, __ATOMIC_RELEASE);
            syscall(SYS_futex, &S.vk_chain_active, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
            pthread_join(S.vk_thread, NULL);
            S.vk_thr_ready = 0;
        }
        if (S.nt_a520 > 0) {
            dispatch_a520(JOB_STOP);
            for (int i = 0; i < S.nt_a520; i++) pthread_join(S.a520_threads[i], NULL);
            if (S.head_a520_quads + S.head_a720_quads > 0) {
                fprintf(stderr, "[tripi_hetero] 11-core HEAD work-stealing: 4x A520 stole %llu / %llu quads (%.1f%%)\n",
                        (unsigned long long)S.head_a520_quads,
                        (unsigned long long)(S.head_a520_quads + S.head_a720_quads),
                        100.0 * (double)S.head_a520_quads / (double)(S.head_a520_quads + S.head_a720_quads));
            }
        }
        dispatch_pool(JOB_STOP);
        for (int i = 0; i < S.nt; i++) pthread_join(S.threads[i], NULL);
        if (S.dn_blks_total > 0) {
            fprintf(stderr, "[tripi_hetero] Magnitude GeGLU dn block sparsity (thresh=%.3f): skipped %llu / %llu (%.1f%%)\n",
                    S.dn_sparse_thresh, (unsigned long long)S.dn_blks_skipped, (unsigned long long)S.dn_blks_total,
                    100.0 * (double)S.dn_blks_skipped / (double)S.dn_blks_total);
        }
        free(S.chain_xq_i8mm); free(S.chain_xs); free(S.chain_xs_vec); free(S.chain_xs_us); free(S.chain_xsum_us); free(S.chain_blk_skip);
    }
    free(S.head_h_norm);
    S.head_h_norm = NULL;
    S.head_h_norm_cap = 0;
    if (S.use_cpu_head) {
        if (!S.cpu_head_borrowed) {
            free(S.cpu_head_wq_flat); free(S.cpu_head_w4); free(S.cpu_head_ws);
        }
        free(S.cpu_head_xq_flat); free(S.cpu_head_xq_i8mm); free(S.cpu_head_xs); free(S.cpu_head_xs_vec);
        free(S.cpu_head_xs_us); free(S.cpu_head_xsum_us);
    }
    if (S.use_mtp) {
        free(S.mtp_w_packed);
        free(S.mtp_vocab_ids);
    }
    if (S.use_mtp_full) {
        free(S.mf_pre_wq); free(S.mf_pre_ws); free(S.mf_post_wq); free(S.mf_post_ws);
        free(S.mf_w_out); free(S.mf_cs_loc); free(S.mf_cs_glo);
        for (int l = 0; l < 4; l++) {
            free(S.mf_L[l].q_wq); free(S.mf_L[l].q_ws); free(S.mf_L[l].o_wq); free(S.mf_L[l].o_ws);
            free(S.mf_L[l].gu_wq); free(S.mf_L[l].gu_ws); free(S.mf_L[l].dn_wq); free(S.mf_L[l].dn_ws);
            free(S.mf_L[l].w_in); free(S.mf_L[l].qnw); free(S.mf_L[l].w_ffn);
            free(S.mf_L[l].wv_attn); free(S.mf_L[l].wv_ffw);
        }
        free(S.mf_k_loc); free(S.mf_v_loc); free(S.mf_k_glo); free(S.mf_v_glo);
    }
    if (S.vk_ready) {
        pthread_mutex_lock(&g_shb_mu);
        int shb_faulted = G_SHB.faulted;
        pthread_mutex_unlock(&g_shb_mu);
        int v4_faulted = shb_faulted ||
                         __atomic_load_n(&G_ATTN.faulted, __ATOMIC_ACQUIRE) ||
                         __atomic_load_n(&G_SH.faulted, __ATOMIC_ACQUIRE) ||
                         __atomic_load_n(&G_ANIMA_ATTN.faulted, __ATOMIC_ACQUIRE);
        if (v4_faulted) {
            cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO,
                                 "tripi_gpu_v4 subsystem faulted prior to shutdown");
        }
        int gpu_wedged = __atomic_load_n(&S.gc_faulted, __ATOMIC_ACQUIRE) ||
                         __atomic_load_n(&S.gpu_head_faulted, __ATOMIC_ACQUIRE) ||
                         v4_faulted ||
                         (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u);
        if (gpu_wedged) {
            /* S2 safety: never call vkDeviceWaitIdle() or free potentially live GPU buffers
             * after a GPU timeout/fault (including tripi_gpu_v4 shared/attn/anima faults).
             * Keep g_cix_fault_mask permanently latched so no subsequent engine can reacquire
             * uncertain hardware resources. */
            fprintf(stderr,
                    "[tripi_cix] skipping Vulkan teardown while GPU is quarantined (fault_mask=0x%x)\n",
                    (unsigned)__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE));
            if (S.use_gpu_chain) {
                for (int c = 0; c < S.gc_cb_ncache; c++) free(S.gc_cb_cache[c].cbs);
            }
        } else {
            tripi_gpu_attn_free();
            tripi_gpu_anima_attn_free();
            tripi_gpu_shared_free();
            tripi_gpu_shared_bank_free();
            pthread_mutex_lock(&g_vk_q_mu);
            vkDeviceWaitIdle(S.dev);
            if (S.use_gpu) {
                if (S.fence) vkDestroyFence(S.dev, S.fence, NULL);
                VPipe *ps[5] = { &S.pipe_m1, &S.pipe_m4, &S.pipe_m8, &S.pipe_red, &S.pipe_hnop };
                for (int i = 0; i < 5; i++) {
                    if (ps[i]->pipe) vkDestroyPipeline(S.dev, ps[i]->pipe, NULL);
                    if (ps[i]->pl)   vkDestroyPipelineLayout(S.dev, ps[i]->pl, NULL);
                    if (ps[i]->dsl)  vkDestroyDescriptorSetLayout(S.dev, ps[i]->dsl, NULL);
                    if (ps[i]->sm)   vkDestroyShaderModule(S.dev, ps[i]->sm, NULL);
                }
                VBuf *bs[9] = { &S.b_wq, &S.b_ws, &S.b_xq, &S.b_xs, &S.b_omax, &S.b_oid, &S.b_fmax, &S.b_fid, &S.b_hflag };
                for (int i = 0; i < 9; i++) {
                    if (!bs[i]->mem && !bs[i]->buf) continue;
                    if (bs[i]->mem && bs[i]->map) vkUnmapMemory(S.dev, bs[i]->mem);
                    if (bs[i]->buf) vkDestroyBuffer(S.dev, bs[i]->buf, NULL);
                    if (bs[i]->mem) vkFreeMemory(S.dev, bs[i]->mem, NULL);
                }
            }
            if (S.use_gpu_chain) {
                for (int c = 0; c < S.gc_cb_ncache; c++) free(S.gc_cb_cache[c].cbs);
                if (S.gc_fence) vkDestroyFence(S.dev, S.gc_fence, NULL);
                VPipe *gps[6] = { &S.gc_pipe_gu, &S.gc_pipe_dn, &S.gc_pipe_gu_ws48, &S.gc_pipe_dn_ws48, &S.gc_pipe_skred, &S.gc_pipe_nop };
                for (int i = 0; i < 6; i++) {
                    if (gps[i]->pipe) vkDestroyPipeline(S.dev, gps[i]->pipe, NULL);
                    if (gps[i]->pl)   vkDestroyPipelineLayout(S.dev, gps[i]->pl, NULL);
                    if (gps[i]->dsl)  vkDestroyDescriptorSetLayout(S.dev, gps[i]->dsl, NULL);
                    if (gps[i]->sm)   vkDestroyShaderModule(S.dev, gps[i]->sm, NULL);
                }
                VBuf *gbs[7] = { &S.gc_wq, &S.gc_ws, &S.gc_xq, &S.gc_xs, &S.gc_part, &S.gc_out, &S.gc_flag };
                for (int i = 0; i < 7; i++) {
                    if (!gbs[i]->mem && !gbs[i]->buf) continue;
                    if (gbs[i]->mem && gbs[i]->map) vkUnmapMemory(S.dev, gbs[i]->mem);
                    if (gbs[i]->buf) vkDestroyBuffer(S.dev, gbs[i]->buf, NULL);
                    if (gbs[i]->mem) vkFreeMemory(S.dev, gbs[i]->mem, NULL);
                }
            }
            if (S.dpool) vkDestroyDescriptorPool(S.dev, S.dpool, NULL);
            if (S.pool)  vkDestroyCommandPool(S.dev, S.pool, NULL);
            vkDestroyDevice(S.dev, NULL);
            vkDestroyInstance(S.inst, NULL);
            S.vk_ready = 0;
            S.dpool = VK_NULL_HANDLE;
            S.pool  = VK_NULL_HANDLE;
            S.q     = VK_NULL_HANDLE;
            S.dev   = VK_NULL_HANDLE;
            S.inst  = VK_NULL_HANDLE;
            pthread_mutex_unlock(&g_vk_q_mu);
        }
    }
    memset(&S, 0, sizeof(S));
    pthread_mutex_unlock(&g_cix_pool_mu);
    tripi_gpu_shared_bank_end_shutdown();
}
