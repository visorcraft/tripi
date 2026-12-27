#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include "tripi_cix.h"
#include "tripi_cpu_topo.h"
#include "tripi_executor.h"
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
// Vulkan helper structures (backed by explicit TriPiVkContext)
// =========================================================================
typedef struct {
    TriPiVkBuffer  vk;
    VkBuffer       buf;
    VkDeviceMemory mem;
    void          *map;
    size_t         sz;
} VBuf;

typedef struct {
    TriPiVkPipeline       vk;
    VkShaderModule        sm;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pl;
    VkPipeline            pipe;
    VkDescriptorSet       ds;
} VPipe;

#define G_SHB_MAX_LAYERS 96

typedef struct {
    int      ready;
    int      faulted;
    uint32_t NH, NKV, HD, max_ctx, max_M, kv_fmt, tile_len, max_tiles;
    VBuf     b_q, b_k, b_v, b_ks, b_vs, b_pm, b_pl, b_po, b_out;
    VPipe    p_part, p_merge;
    VkCommandBuffer cb;
    VkFence  fence;
} TriPiGpuAttnState;

typedef struct {
    int      ready;
    int      faulted;
    uint32_t H, FF, max_M;
    VBuf     b_wgq, b_wgs, b_wuq, b_wus, b_wdq, b_wds;
    VBuf     b_xq, b_xs, b_og, b_ou, b_mq, b_ms, b_rscale, b_out;
    VPipe    p_gu, p_sw, p_dn;
    VkCommandBuffer cb;
    VkFence  fence;
} TriPiGpuSharedState;

typedef struct {
    int              ready;
    int              in_flight;
    int              faulted;        /* 1 = quarantined after fence timeout/error; never reuse/free in-flight buffers */
    uint64_t         owner_token;    /* non-zero while actively owned by an engine */
    uint32_t         n_layers, H, FF, max_M;
    size_t           str_wq_gu, str_ws_gu, str_wq_dn, str_ws_dn;
    VBuf             b_wgq, b_wgs, b_wuq, b_wus, b_wdq, b_wds;
    VBuf             b_xq, b_xs, b_og, b_ou, b_mq, b_ms, b_rscale, b_out;
    VPipe            p_gu, p_sw, p_dn;
    VkDescriptorPool dpool;
    VkDescriptorSet  ds_gu[G_SHB_MAX_LAYERS];
    VkDescriptorSet  ds_dn[G_SHB_MAX_LAYERS];
    float           *gate_inp[G_SHB_MAX_LAYERS];
    uint8_t          layer_set[G_SHB_MAX_LAYERS];
    VkCommandBuffer  cb;
    VkFence          fence;
} TriPiGpuSharedBankState;

typedef struct {
    int      ready;
    int      faulted;
    int      in_flight;
    uint32_t NH, HD, max_M;
    VBuf     b_q, b_k, b_v, b_out;
    VPipe    p_attn;
    VkCommandBuffer cb;
    VkFence  fence;
} TriPiGpuAnimaAttnState;

// =========================================================================
// Explicit Per-Instance CIX Engine Context (zero file-scope singletons!)
// =========================================================================
#define MAX_THREADS 12
#define MAX_K_CHAIN 16384

enum {
    ASYNC_JOB_NONE  = 0,
    ASYNC_JOB_HEAD  = 1,
    ASYNC_JOB_CHAIN = 2,
    ASYNC_JOB_STOP  = -1
};

enum {
    A520_JOB_NONE = 0,
    A520_JOB_HEAD = 1,
    A520_JOB_STOP = -1
};

typedef struct {
    int32_t id;
    float   val;
} CixTopkCand;

typedef struct WorkerState {
    TriPiCixCtx *owner;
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

typedef struct {
    TriPiCixCtx *ctx;
    int          cpu_id;
} PrepA520Arg;

typedef struct DFlash2State   DFlash2State;
typedef struct ZayaDraftState ZayaDraftState;

struct TriPiCixCtx {
    /* Strict lock hierarchy:
     * g_default_cix_mu -> ctx->pool_mu -> {ctx->shb_mu, ctx->attn_mu, ctx->sh_mu, ctx->anima_mu} ->
     * ctx->vk_init_mu -> ctx->vk->queue_mu -> ctx->vk->state_mu */
    pthread_mutex_t pool_mu;
    pthread_mutex_t shb_mu;
    pthread_mutex_t attn_mu;
    pthread_mutex_t sh_mu;
    pthread_mutex_t anima_mu;
    pthread_mutex_t vk_init_mu;

    // Shared TriPiExecutor work-stealing pool + clock-weighted partition tables
    int             pool_ready;
    int             nt;
    int             cpu_ids[MAX_THREADS];
    TriPiExecutor  *exec;
    double          w_pref[MAX_THREADS + 1];
    double          w_pref_m[4][MAX_THREADS + 1];
    double          worker_comp_acc[MAX_THREADS];
    WorkerState     ws[MAX_THREADS];

    // Single persistent async driver thread (pinned to cpu_ids[0]) for async head_launch & chain_arm
    int             async_ready;
    pthread_t       async_thread;
    volatile int    async_gen;
    volatile int    async_job;
    volatile int    async_done;

    // Dedicated 4x Cortex-A520 (cpu1..4) work-stealing & async helper pool (0 overhead on A720 chain!)
    int             nt_a520;
    int             a520_head_mode; // 0=7x A720 static, 1=11-core (7x A720 + 4x A520) work-stealing, 2=7x A720 work-stealing
    pthread_t       a520_threads[4];
    WorkerState     ws_a520[4];
    volatile int    a520_gen;
    volatile int    a520_job;
    volatile int    a520_done;
    volatile uint32_t head_next_q;
    uint64_t        head_a520_quads;
    uint64_t        head_a720_quads;

    // Owned TriPiVkContext handle + cached native handles (Mali-G720)
    int                  vk_ready;
    TriPiVkContext      *vk;
    TriPiVkNativeHandles vkh;
    int                  vk_shutdown_deferred;
    int                  vk_shutting_down;

    // Vulkan Mali-G720 Head state
    int                  use_gpu;
    int                  gpu_head_q4;    // 0=Q8_0, 1=Q4_g32 affine, 2=Q4_g128 Valhall subgroupBroadcast
    int                  head_K, head_nb;
    uint32_t             gpu_buf_off, gpu_buf_N, gpu_max_nsg;
    TriPiHeadSplit       splits[13];
    VBuf                 b_wq, b_ws, b_xq, b_xs, b_omax, b_oid, b_fmax, b_fid, b_hflag;
    VPipe                pipe_m1, pipe_m4, pipe_m8, pipe_red, pipe_hnop;
    VkCommandBuffer      cbs[13];
    VkFence              fence;
    double               gpu_t0, gpu_last_ms;

    // Vulkan Mali-G720 3-Way In-Chain FFN Co-Execution state
    int                  use_gpu_chain;
    int                  gc_use_fence;   // 0=coherent flag spin (~57us), 1=vkGetFenceStatus spin (~87us)
    int                  gc_use_ws48;    // 1=use 1x-DRAM weight-stationary (16,6) shader on M==48
    VBuf                 gc_wq, gc_ws, gc_xq, gc_xs, gc_part, gc_out, gc_flag;
    VPipe                gc_pipe_gu, gc_pipe_dn, gc_pipe_gu_ws48, gc_pipe_dn_ws48, gc_pipe_skred, gc_pipe_nop;
    VkFence              gc_fence;
    size_t               gc_wq_cursor_uvec4;
    size_t               gc_ws_cursor_f16;
    struct { uint32_t wq_off; uint32_t ws_off; int32_t N_slot; int32_t K; } gc_slots[256];
    int                  gc_nslots;
    struct {
        uint64_t         sig;
        int              n_steps;
        VkCommandBuffer *cbs;
    } gc_cb_cache[32];
    int                  gc_cb_ncache;
    VkCommandBuffer     *gc_cur_cbs;
    volatile int         chain_gpu_ready;
    // Dedicated Cortex-A520 (cpu1) Vulkan submit + flag-poll helper (frees A720 Worker 0 from vkQueueSubmit!)
    int                  use_a520_vk;
    int                  vk_thr_ready;
    pthread_t            vk_thread;
    volatile int         vk_chain_active; // 0=futex sleep, 1=active chain spin, -1=exit
    volatile int         vk_step_gen;
    volatile int         vk_step_idx;
    double               vk_sub_ms_acc;

    // Vulkan v4 subsystems (formerly file-scope G_ATTN / G_SH / G_SHB / G_ANIMA_ATTN)
    TriPiGpuAttnState       gpu_attn;
    TriPiGpuSharedState     gpu_sh;
    TriPiGpuSharedBankState gpu_shb;
    TriPiGpuAnimaAttnState  gpu_anima;

    // Owned default DFlash2 / ZAYA drafter states (lazy heap-allocated; TLS contexts override when bound)
    DFlash2State        *default_df;
    ZayaDraftState      *default_zd;

    // CPU Head state
    int                  use_cpu_head;
    int                  cpu_head_fmt;      // 0=Q8_i8mm4, 1=Q4_g128, 2=Q4_g32
    int                  cpu_head_borrowed; // 1 = zero-copy mmap borrowed; skip free() on shutdown!
    uint32_t             cpu_buf_off, cpu_buf_N;
    int8_t              *cpu_head_wq_flat;
    uint8_t             *cpu_head_w4;
    __fp16              *cpu_head_ws;
    int8_t              *cpu_head_xq_flat;
    int8_t              *cpu_head_xq_i8mm;
    float               *cpu_head_xs;
    float               *cpu_head_xs_vec;
    float               *cpu_head_xs_us;
    float               *cpu_head_xsum_us;
    float               *head_h_norm;
    size_t               head_h_norm_cap;
    int                  head_cur_M;
    double               cpu_head_t0, cpu_head_last_ms;

    // In-chain FFN co-execution state
    const TriPiChainStep *chain_steps;
    int                  chain_nsteps;
    volatile int32_t    *chain_req;
    volatile int32_t    *chain_ack;
    int                  chain_nreq;
    volatile int         chain_cancel;
    volatile int         chain_gpu_err;
    volatile int         gc_faulted;
    volatile int         gpu_head_faulted;
    int                  chain_aborted;
    int8_t              *chain_xq_i8mm; // [24 mpairs, MAX_K/32, 4, 16]
    float               *chain_xs;      // [48 rows, MAX_K/32]
    float               *chain_xs_vec;  // [24 mpairs, MAX_K/32, 4]
    float               *chain_xs_us;   // [24 mpairs, MAX_K/32, 4]
    float               *chain_xsum_us; // [24 mpairs, MAX_K/32, 4]
    uint8_t             *chain_blk_skip;// [MAX_K/64]
    float                dn_sparse_thresh;
    int                  qblk_small, qblk_large;
    int                  m48_fused8, m12_fused8, fast_prep, q4g32_fused8;
    // Dynamic atomic work-stealing & optional 3x Cortex-A520 (cpu2..4) chain_prep_a helpers
    int                  a520_prep_mode; // 0=static 7x A720, 1=dynamic 7x A720, 2=dynamic 7x A720 + 3x A520 (cpu2..4)
    int                  prep_a520_ready;
    int                  prep_a520_in_chain;
    pthread_t            prep_a520_threads[3];
    PrepA520Arg          prep_a520_args[3];
    volatile int         prep_a520_epoch;  // monotonic wake epoch (-1 = exit)
    volatile int         prep_a520_gen;
    volatile int         prep_a520_step;
    volatile int         prep_a520_done;
    volatile int         prep_a520_exited;
    volatile int         chain_prep_next_g;
    uint64_t             dn_blks_total, dn_blks_skipped;
    TriPiChainStats      chain_stats;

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
    // Chain call parameters (barrier-free via TriPiExecutor)
    int32_t  mf_cur_tok, mf_pos_P, mf_kmax, mf_ring_loc, mf_n_out, mf_stop;
    int32_t  mf_lo_loc, mf_T_loc, mf_T_glo;
    float    mf_tau;
    const void *mf_kc_loc_va, *mf_vc_loc_va, *mf_kc_glo_va, *mf_vc_glo_va;
    int32_t  mf_kv_is_f16;
    int32_t *mf_out_toks;
    float   *mf_out_probs;
    double   mf_kv_ms, mf_body_ms, mf_head_ms;
};

/* Legacy API default context pointer (heap-allocated on demand, freed cleanly on tripi_shutdown).
 * Zero file-scope mutable Vulkan or worker-pool structs! */
static pthread_mutex_t g_default_cix_mu = PTHREAD_MUTEX_INITIALIZER;
static TriPiCixCtx    *g_default_cix    = NULL;

static TriPiCixCtx *tripi_cix_ctx_create_raw(void) {
    void *p = NULL;
    if (posix_memalign(&p, 64, sizeof(TriPiCixCtx)) != 0 || !p) return NULL;
    memset(p, 0, sizeof(TriPiCixCtx));
    TriPiCixCtx *ctx = (TriPiCixCtx *)p;
    if (pthread_mutex_init(&ctx->pool_mu, NULL) != 0) {
        free(ctx);
        return NULL;
    }
    if (pthread_mutex_init(&ctx->shb_mu, NULL) != 0) {
        pthread_mutex_destroy(&ctx->pool_mu);
        free(ctx);
        return NULL;
    }
    if (pthread_mutex_init(&ctx->attn_mu, NULL) != 0) {
        pthread_mutex_destroy(&ctx->shb_mu);
        pthread_mutex_destroy(&ctx->pool_mu);
        free(ctx);
        return NULL;
    }
    if (pthread_mutex_init(&ctx->sh_mu, NULL) != 0) {
        pthread_mutex_destroy(&ctx->attn_mu);
        pthread_mutex_destroy(&ctx->shb_mu);
        pthread_mutex_destroy(&ctx->pool_mu);
        free(ctx);
        return NULL;
    }
    if (pthread_mutex_init(&ctx->anima_mu, NULL) != 0) {
        pthread_mutex_destroy(&ctx->sh_mu);
        pthread_mutex_destroy(&ctx->attn_mu);
        pthread_mutex_destroy(&ctx->shb_mu);
        pthread_mutex_destroy(&ctx->pool_mu);
        free(ctx);
        return NULL;
    }
    if (pthread_mutex_init(&ctx->vk_init_mu, NULL) != 0) {
        pthread_mutex_destroy(&ctx->anima_mu);
        pthread_mutex_destroy(&ctx->sh_mu);
        pthread_mutex_destroy(&ctx->attn_mu);
        pthread_mutex_destroy(&ctx->shb_mu);
        pthread_mutex_destroy(&ctx->pool_mu);
        free(ctx);
        return NULL;
    }
    ctx->nt = 1;
    ctx->w_pref[0] = 0.0;
    ctx->w_pref[1] = 1.0;
    for (int gb = 0; gb < 4; gb++) {
        ctx->w_pref_m[gb][0] = 0.0;
        ctx->w_pref_m[gb][1] = 1.0;
    }
    ctx->async_done = 1;
    return ctx;
}

static TriPiCixCtx *cix_default_ctx_get_or_create(void) {
    pthread_mutex_lock(&g_default_cix_mu);
    if (!g_default_cix) {
        g_default_cix = tripi_cix_ctx_create_raw();
    }
    TriPiCixCtx *ctx = g_default_cix;
    pthread_mutex_unlock(&g_default_cix_mu);
    return ctx;
}

static TriPiCixCtx *cix_default_ctx_peek(void) {
    pthread_mutex_lock(&g_default_cix_mu);
    TriPiCixCtx *ctx = g_default_cix;
    pthread_mutex_unlock(&g_default_cix_mu);
    return ctx;
}

static inline int cix_exec_nt(const TriPiCixCtx *ctx) {
    if (!ctx || !ctx->exec || ctx->nt <= 1) return 1;
    int act = tripi_executor_get_active_threads(ctx->exec);
    int sp  = tripi_executor_get_spawned_threads(ctx->exec);
    if (sp < act) act = sp;
    if (act <= 1) return 1;
    return (act < ctx->nt) ? act : ctx->nt;
}

static inline void cix_caller_pin_enter(const TriPiCixCtx *ctx, TriPiExecAffGuard *guard) {
    if (!guard) return;
    memset(guard, 0, sizeof(*guard));
    if (!ctx || !ctx->pool_ready || !ctx->exec || ctx->nt <= 1) return;
    int cid = ctx->cpu_ids[0];
    if (cid < 0 || cid >= CPU_SETSIZE) return;
    (void)tripi_executor_aff_guard_enter(cid, guard);
}

static inline void cix_caller_pin_leave(TriPiExecAffGuard *guard) {
    if (!guard) return;
    (void)tripi_executor_aff_guard_leave(guard);
}

static inline void cix_exec_destroy_preserve_aff(TriPiCixCtx *ctx) {
    if (!ctx || !ctx->exec) return;
    /* ctx->exec runs with pin_caller=false (caller pinning is strictly scoped via
     * cix_caller_pin_enter/leave); preserve the caller's live affinity mask across
     * tripi_executor_destroy() so teardown never clobbers a sibling TriPiRuntime pin
     * or restores a stale pre-destroy snapshot. */
    cpu_set_t cur_aff;
    CPU_ZERO(&cur_aff);
    int have_aff = (pthread_getaffinity_np(pthread_self(), sizeof(cur_aff), &cur_aff) == 0);
    tripi_executor_destroy(ctx->exec);
    ctx->exec = NULL;
    if (have_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(cur_aff), &cur_aff);
}

static inline void cix_exec_dispatch(TriPiCixCtx *ctx, TriPiExecTaskFn fn, void *arg) {
    if (cix_exec_nt(ctx) > 1) {
        tripi_executor_dispatch(ctx->exec, fn, arg);
    } else {
        fn(0, 1, arg);
    }
}

/* S2: Persistent process-lifetime GPU fault quarantine latch (survives context destroy/re-init)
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

static void cix_vk_fault_bridge(void *user, uint32_t dom_mask, int reason, const char *detail) {
    (void)user;
    cix_record_gpu_fault(dom_mask ? dom_mask : CIX_DEV_GPU_ALL_BITS, reason, detail);
}

static void cix_record_ctx_gpu_fault(TriPiCixCtx *ctx, uint32_t dom_mask, int reason,
                                     int32_t vk_result, const char *detail) {
    if (ctx && ctx->vk) {
        /* Records atomic fault latch on ctx->vk AND invokes cix_vk_fault_bridge -> cix_record_gpu_fault */
        tripi_vk_ctx_record_fault(ctx->vk, dom_mask, reason, vk_result, detail);
    } else {
        cix_record_gpu_fault(dom_mask, reason, detail);
    }
}

int tripi_cix_ctx_is_gpu_faulted(const TriPiCixCtx *ctx) {
    if (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u) return 1;
    if (!ctx) return 0;
    if (__atomic_load_n(&ctx->gc_faulted, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&ctx->gpu_head_faulted, __ATOMIC_ACQUIRE)) return 1;
    if (ctx->vk && tripi_vk_ctx_is_faulted(ctx->vk)) return 1;
    if (__atomic_load_n(&ctx->gpu_attn.faulted, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&ctx->gpu_sh.faulted, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&ctx->gpu_anima.faulted, __ATOMIC_ACQUIRE)) return 1;
    return 0;
}

// =========================================================================
// Vulkan helpers backed by explicit TriPiVkContext (zero library abort())
// =========================================================================
static void free_vbuf(TriPiCixCtx *ctx, VBuf *b) {
    if (!b) return;
    if (ctx && ctx->vk && (b->vk.handle_buf || b->vk.handle_mem)) {
        tripi_vk_buf_destroy(ctx->vk, &b->vk);
    }
    memset(b, 0, sizeof(*b));
}

static void free_vpipe(TriPiCixCtx *ctx, VPipe *p) {
    if (!p) return;
    if (ctx && ctx->vk && (p->vk.handle_pipe || p->vk.handle_sm || p->vk.handle_pl ||
                           p->vk.handle_dsl || p->vk.handle_ds)) {
        tripi_vk_pipe_destroy(ctx->vk, &p->vk);
    }
    memset(p, 0, sizeof(*p));
}

static TriPiVkStatus mk_vbuf(TriPiCixCtx *ctx, size_t sz, VBuf *out, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (!ctx || !ctx->vk || !out || sz == 0) {
        if (err) {
            err->code = TRIPI_VK_ERR_INVALID_ARG;
            snprintf(err->msg, sizeof(err->msg), "mk_vbuf: invalid args (sz=%zu)", sz);
        }
        return TRIPI_VK_ERR_INVALID_ARG;
    }
    VBuf b = {0};
    TriPiVkStatus st = tripi_vk_buf_create(ctx->vk, sz, &b.vk, err);
    if (st != TRIPI_VK_OK) {
        cix_vk_log(st, (VkResult)(err ? err->vk_result : 0), "tripi_vk_buf_create", __LINE__);
        return st;
    }
    b.buf = (VkBuffer)b.vk.handle_buf;
    b.mem = (VkDeviceMemory)b.vk.handle_mem;
    b.map = b.vk.mapped;
    b.sz  = b.vk.size_bytes;
    *out = b;
    return TRIPI_VK_OK;
}

static TriPiVkStatus mk_vpipe(TriPiCixCtx *ctx, const char *spv_path, int n_bind, VBuf **arr,
                              uint32_t pc_bytes, VPipe *out, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (!ctx || !ctx->vk || !out || !spv_path || n_bind < 0 || n_bind > 8) {
        if (err) {
            err->code = TRIPI_VK_ERR_INVALID_ARG;
            snprintf(err->msg, sizeof(err->msg), "mk_vpipe: invalid args");
        }
        return TRIPI_VK_ERR_INVALID_ARG;
    }
    const TriPiVkBuffer *vk_arr[8] = {0};
    if (arr) {
        for (int i = 0; i < n_bind; i++) {
            if (!arr[i]) {
                if (err) {
                    err->code = TRIPI_VK_ERR_INVALID_ARG;
                    snprintf(err->msg, sizeof(err->msg), "mk_vpipe: null binding %d", i);
                }
                return TRIPI_VK_ERR_INVALID_ARG;
            }
            vk_arr[i] = &arr[i]->vk;
        }
    }
    VPipe p = {0};
    TriPiVkStatus st = tripi_vk_pipe_create_from_file(ctx->vk, spv_path, n_bind,
                                                      arr ? vk_arr : NULL,
                                                      pc_bytes, &p.vk, err);
    if (st != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] pipeline create failed (%s): %s\n",
                tripi_vk_status_str(st), err ? err->msg : spv_path);
        return st;
    }
    p.dsl  = (VkDescriptorSetLayout)p.vk.handle_dsl;
    p.pl   = (VkPipelineLayout)p.vk.handle_pl;
    p.sm   = (VkShaderModule)p.vk.handle_sm;
    p.pipe = (VkPipeline)p.vk.handle_pipe;
    p.ds   = (VkDescriptorSet)p.vk.handle_ds;
    *out = p;
    return TRIPI_VK_OK;
}

static int ensure_vk_init(TriPiCixCtx *ctx) {
    if (!ctx) return -1;
    if (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u ||
        (ctx->vk && tripi_vk_ctx_is_faulted(ctx->vk))) {
        fprintf(stderr,
                "[tripi_cix] refusing Vulkan init: GPU is quarantined after prior timeout/fault (mask=0x%x)\n",
                (unsigned)__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE));
        return -1;
    }
    pthread_mutex_lock(&ctx->vk_init_mu);
    if (ctx->vk_ready) {
        pthread_mutex_unlock(&ctx->vk_init_mu);
        return 0;
    }
    TriPiVkContextConfig cfg = {
        .prefer_integrated       = true,
        .ledger                  = NULL,
        .ops                     = NULL,
        .require_integrated      = true,
        .enable_v13_features     = true,
        .require_shader_dot_prod = false,
        .descriptor_max_sets     = 64u,
        .descriptor_count        = 256u,
        .fault_cb                = cix_vk_fault_bridge,
        .fault_cb_user           = ctx,
        .fault_domain_mask       = CIX_DEV_GPU_ALL_BITS,
    };
    TriPiVkError err;
    TriPiVkStatus st = tripi_vk_ctx_create(&cfg, &ctx->vk, &err);
    if (st != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] VK init failed (%s): %s\n",
                tripi_vk_status_str(st), err.msg);
        ctx->vk = NULL;
        pthread_mutex_unlock(&ctx->vk_init_mu);
        return (st == TRIPI_VK_ERR_NO_DEVICE || st == TRIPI_VK_ERR_NO_QUEUE) ? -2 : -1;
    }
    if (tripi_vk_ctx_native_handles(ctx->vk, &ctx->vkh) != TRIPI_VK_OK) {
        tripi_vk_ctx_destroy(ctx->vk);
        ctx->vk = NULL;
        pthread_mutex_unlock(&ctx->vk_init_mu);
        return -1;
    }
    ctx->vk_ready = 1;
    pthread_mutex_unlock(&ctx->vk_init_mu);
    return 0;
}

// =========================================================================
// WORKER KERNEL 1: Adaptive CPU LM Head (M=1 SDOT, M=2..8 vectorized i8mm)
// =========================================================================
static inline __attribute__((always_inline)) void head_i8mm4_T(
    TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int nb, int M, const int MPAIRS
) {
    int n_b2 = nb / 2;
    for (uint32_t q = q0; q < q1; q++) {
        uint32_t r = q * 4;
        if (r >= r_end) break;
        const uint8_t *wp = ctx->cpu_head_w4 + (size_t)q * n_b2 * 272;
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
                const int8_t *xp = ctx->cpu_head_xq_i8mm + ((size_t)mp * nb + ba) * 64;
                int8x16_t x0 = vld1q_s8(xp +  0), x1 = vld1q_s8(xp + 16);
                int8x16_t x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
                int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, wa0), x1, wa1), x2, wa2), x3, wa3);
                int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, wb0), x1, wb1), x2, wb2), x3, wb3);
                float32x4_t vx = vld1q_f32(ctx->cpu_head_xs_vec + ((size_t)mp * nb + ba) * 4);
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
                const int8_t *xp = ctx->cpu_head_xq_i8mm + ((size_t)mp * nb + bb) * 64;
                int8x16_t x0 = vld1q_s8(xp +  0), x1 = vld1q_s8(xp + 16);
                int8x16_t x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
                int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, wa0), x1, wa1), x2, wa2), x3, wa3);
                int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, wb0), x1, wb1), x2, wb2), x3, wb3);
                float32x4_t vx = vld1q_f32(ctx->cpu_head_xs_vec + ((size_t)mp * nb + bb) * 4);
                vf0[mp] = vfmaq_f32(vf0[mp], vcvtq_f32_s32(a0), vmulq_f32(vw0b, vx));
                vf1[mp] = vfmaq_f32(vf1[mp], vcvtq_f32_s32(a1), vmulq_f32(vw1b, vx));
            }
        }
        int32_t id0 = (int32_t)(ctx->cpu_buf_off + r);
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
    TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M, const int MPAIRS
) {
    int nb = K / 32, n_g128 = K / 128, n_g256 = K / 256;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);

    for (uint32_t q = q0; q < q1; q++) {
        uint32_t r = q * 4;
        if (r >= r_end) break;
        const uint8_t *wp = ctx->cpu_head_w4 + (size_t)q * n_g256 * 528;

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
                        const int8_t *x0 = ctx->cpu_head_xq_i8mm + ((size_t)0 * nb + be) * 64;
                        const int8_t *x1 = ctx->cpu_head_xq_i8mm + ((size_t)1 * nb + be) * 64;
                        const int8_t *x2 = ctx->cpu_head_xq_i8mm + ((size_t)2 * nb + be) * 64;
                        const int8_t *x3 = ctx->cpu_head_xq_i8mm + ((size_t)3 * nb + be) * 64;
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
                        float32x4_t xsm = vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)(I) * n_g128 + g) * 4); \
                        float32x4_t xsc = vld1q_f32(ctx->cpu_head_xs_us   + ((size_t)(I) * n_g128 + g) * 4); \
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
                            const int8_t *x0 = ctx->cpu_head_xq_i8mm + ((size_t)0 * nb + be) * 64; \
                            const int8_t *x1 = ctx->cpu_head_xq_i8mm + ((size_t)1 * nb + be) * 64; \
                            const int8_t *x2 = ctx->cpu_head_xq_i8mm + ((size_t)2 * nb + be) * 64; \
                            const int8_t *x3 = ctx->cpu_head_xq_i8mm + ((size_t)3 * nb + be) * 64; \
                            const int8_t *x4 = ctx->cpu_head_xq_i8mm + ((size_t)4 * nb + be) * 64; \
                            const int8_t *x5 = ctx->cpu_head_xq_i8mm + ((size_t)5 * nb + be) * 64; \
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
                        VF0 = vfmaq_f32(VF0, vfmaq_f32(vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)0 * n_g128 + g) * 4), vcvtq_f32_s32(a0), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)0 * n_g128 + g) * 4)), (VW)); \
                        VF1 = vfmaq_f32(VF1, vfmaq_f32(vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)1 * n_g128 + g) * 4), vcvtq_f32_s32(a1), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)1 * n_g128 + g) * 4)), (VW)); \
                        VF2 = vfmaq_f32(VF2, vfmaq_f32(vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)2 * n_g128 + g) * 4), vcvtq_f32_s32(a2), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)2 * n_g128 + g) * 4)), (VW)); \
                        VF3 = vfmaq_f32(VF3, vfmaq_f32(vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)3 * n_g128 + g) * 4), vcvtq_f32_s32(a3), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)3 * n_g128 + g) * 4)), (VW)); \
                        if (MPAIRS >= 5) VF4 = vfmaq_f32(VF4, vfmaq_f32(vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)4 * n_g128 + g) * 4), vcvtq_f32_s32(a4), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)4 * n_g128 + g) * 4)), (VW)); \
                        if (MPAIRS >= 6) VF5 = vfmaq_f32(VF5, vfmaq_f32(vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)5 * n_g128 + g) * 4), vcvtq_f32_s32(a5), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)5 * n_g128 + g) * 4)), (VW)); \
                    } while (0)
                    H_USM_PAIR(vf0_0, vf0_1, vf0_2, vf0_3, vf0_4, vf0_5,  0, vw0);
                    H_USM_PAIR(vf1_0, vf1_1, vf1_2, vf1_3, vf1_4, vf1_5, 64, vw1);
                    #undef H_USM_PAIR
                }
            }
        }

        int32_t id0 = (int32_t)(ctx->cpu_buf_off + r);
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

static __attribute__((noinline)) void head_q4_m1(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(ctx, w, q0, q1, r_end, K, M, 1); }
static __attribute__((noinline)) void head_q4_m2(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(ctx, w, q0, q1, r_end, K, M, 2); }
static __attribute__((noinline)) void head_q4_m3(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(ctx, w, q0, q1, r_end, K, M, 3); }
static __attribute__((noinline)) void head_q4_m4(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(ctx, w, q0, q1, r_end, K, M, 4); }
static __attribute__((noinline)) void head_q4_m5(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(ctx, w, q0, q1, r_end, K, M, 5); }
static __attribute__((noinline)) void head_q4_m6(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g128_T(ctx, w, q0, q1, r_end, K, M, 6); }

// Zero-spill per-32 affine (w = a*u + b, exact Unsloth Q4_K / NPU q4m!) ARMv9.2 USMMLA LM head kernel
static inline __attribute__((always_inline)) void head_q4_g32_T(
    TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M, const int MPAIRS
) {
    int nb = K / 32, n_b2 = K / 64;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);

    for (uint32_t q = q0; q < q1; q++) {
        uint32_t r = q * 4;
        if (r >= r_end) break;
        const uint8_t *wp = ctx->cpu_head_w4 + (size_t)q * n_b2 * 160;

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
                    const int8_t *x0 = ctx->cpu_head_xq_i8mm + ((size_t)0 * nb + blk) * 64;
                    const int8_t *x1 = ctx->cpu_head_xq_i8mm + ((size_t)1 * nb + blk) * 64;
                    const int8_t *x2 = ctx->cpu_head_xq_i8mm + ((size_t)2 * nb + blk) * 64;
                    const int8_t *x3 = ctx->cpu_head_xq_i8mm + ((size_t)3 * nb + blk) * 64;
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
                        float32x4_t xsc = vld1q_f32(ctx->cpu_head_xs_us   + ((size_t)(I) * nb + blk) * 4); \
                        float32x4_t xsm = vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)(I) * nb + blk) * 4); \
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
                        const int8_t *x0 = ctx->cpu_head_xq_i8mm + ((size_t)0 * nb + blk) * 64; \
                        const int8_t *x1 = ctx->cpu_head_xq_i8mm + ((size_t)1 * nb + blk) * 64; \
                        const int8_t *x2 = ctx->cpu_head_xq_i8mm + ((size_t)2 * nb + blk) * 64; \
                        const int8_t *x3 = ctx->cpu_head_xq_i8mm + ((size_t)3 * nb + blk) * 64; \
                        const int8_t *x4 = ctx->cpu_head_xq_i8mm + ((size_t)4 * nb + blk) * 64; \
                        const int8_t *x5 = ctx->cpu_head_xq_i8mm + ((size_t)5 * nb + blk) * 64; \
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
                        VF0 = vfmaq_f32(VF0, vcvtq_f32_s32(a0), vmulq_f32((VA), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)0 * nb + blk) * 4))); \
                        VF0 = vfmaq_f32(VF0, (VB), vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)0 * nb + blk) * 4)); \
                        VF1 = vfmaq_f32(VF1, vcvtq_f32_s32(a1), vmulq_f32((VA), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)1 * nb + blk) * 4))); \
                        VF1 = vfmaq_f32(VF1, (VB), vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)1 * nb + blk) * 4)); \
                        VF2 = vfmaq_f32(VF2, vcvtq_f32_s32(a2), vmulq_f32((VA), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)2 * nb + blk) * 4))); \
                        VF2 = vfmaq_f32(VF2, (VB), vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)2 * nb + blk) * 4)); \
                        VF3 = vfmaq_f32(VF3, vcvtq_f32_s32(a3), vmulq_f32((VA), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)3 * nb + blk) * 4))); \
                        VF3 = vfmaq_f32(VF3, (VB), vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)3 * nb + blk) * 4)); \
                        if (MPAIRS >= 5) { \
                            VF4 = vfmaq_f32(VF4, vcvtq_f32_s32(a4), vmulq_f32((VA), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)4 * nb + blk) * 4))); \
                            VF4 = vfmaq_f32(VF4, (VB), vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)4 * nb + blk) * 4)); \
                        } \
                        if (MPAIRS >= 6) { \
                            VF5 = vfmaq_f32(VF5, vcvtq_f32_s32(a5), vmulq_f32((VA), vld1q_f32(ctx->cpu_head_xs_us + ((size_t)5 * nb + blk) * 4))); \
                            VF5 = vfmaq_f32(VF5, (VB), vld1q_f32(ctx->cpu_head_xsum_us + ((size_t)5 * nb + blk) * 4)); \
                        } \
                    } while (0)
                    HG32_PAIR_HI(vf0_0, vf0_1, vf0_2, vf0_3, vf0_4, vf0_5, p +  0, va0, vb0);
                    HG32_PAIR_HI(vf1_0, vf1_1, vf1_2, vf1_3, vf1_4, vf1_5, p + 64, va1, vb1);
                    #undef HG32_PAIR_HI
                }
            }
        }

        int32_t id0 = (int32_t)(ctx->cpu_buf_off + r);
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

static __attribute__((noinline)) void head_q4_g32_m1(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(ctx, w, q0, q1, r_end, K, M, 1); }
static __attribute__((noinline)) void head_q4_g32_m2(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(ctx, w, q0, q1, r_end, K, M, 2); }
static __attribute__((noinline)) void head_q4_g32_m3(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(ctx, w, q0, q1, r_end, K, M, 3); }
static __attribute__((noinline)) void head_q4_g32_m4(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(ctx, w, q0, q1, r_end, K, M, 4); }
static __attribute__((noinline)) void head_q4_g32_m5(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(ctx, w, q0, q1, r_end, K, M, 5); }
static __attribute__((noinline)) void head_q4_g32_m6(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int M) { head_q4_g32_T(ctx, w, q0, q1, r_end, K, M, 6); }

static inline void head_run_quads_range(TriPiCixCtx *ctx, WorkerState *w, uint32_t q0, uint32_t q1, uint32_t r_end, int K, int nb, int M) {
    if (q0 >= q1 || q0 * 4 >= r_end) return;
    int mpairs = (M + 1) / 2;
    if (ctx->cpu_head_fmt == 2) {
        if (mpairs == 6)      head_q4_g32_m6(ctx, w, q0, q1, r_end, K, M);
        else if (mpairs == 5) head_q4_g32_m5(ctx, w, q0, q1, r_end, K, M);
        else if (mpairs == 4) head_q4_g32_m4(ctx, w, q0, q1, r_end, K, M);
        else if (mpairs == 2) head_q4_g32_m2(ctx, w, q0, q1, r_end, K, M);
        else if (mpairs == 1) head_q4_g32_m1(ctx, w, q0, q1, r_end, K, M);
        else                  head_q4_g32_m3(ctx, w, q0, q1, r_end, K, M);
    } else if (ctx->cpu_head_fmt == 1) {
        if (mpairs == 6)      head_q4_m6(ctx, w, q0, q1, r_end, K, M);
        else if (mpairs == 5) head_q4_m5(ctx, w, q0, q1, r_end, K, M);
        else if (mpairs == 4) head_q4_m4(ctx, w, q0, q1, r_end, K, M);
        else if (mpairs == 2) head_q4_m2(ctx, w, q0, q1, r_end, K, M);
        else if (mpairs == 1) head_q4_m1(ctx, w, q0, q1, r_end, K, M);
        else                  head_q4_m3(ctx, w, q0, q1, r_end, K, M);
    } else {
        if (mpairs == 6)      head_i8mm4_T(ctx, w, q0, q1, r_end, nb, M, 6);
        else if (mpairs == 5) head_i8mm4_T(ctx, w, q0, q1, r_end, nb, M, 5);
        else if (mpairs == 4) head_i8mm4_T(ctx, w, q0, q1, r_end, nb, M, 4);
        else if (mpairs == 2) head_i8mm4_T(ctx, w, q0, q1, r_end, nb, M, 2);
        else if (mpairs == 1) head_i8mm4_T(ctx, w, q0, q1, r_end, nb, M, 1);
        else                  head_i8mm4_T(ctx, w, q0, q1, r_end, nb, M, 3);
    }
}

static inline void head_run_q8_m1_range(TriPiCixCtx *ctx, WorkerState *w, uint32_t r0, uint32_t r1, int K, int nb) {
    const int8_t *xr = ctx->cpu_head_xq_flat;
    const float *xsr = ctx->cpu_head_xs;
    float bv = w->head_val[0]; int32_t bi = w->head_id[0];
    for (uint32_t r = r0; r < r1; r++) {
        const int8_t *wr = ctx->cpu_head_wq_flat + (size_t)r * K;
        const __fp16 *sr = ctx->cpu_head_ws + (size_t)r * nb;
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
        if (acc > bv) { bv = acc; bi = (int32_t)(ctx->cpu_buf_off + r); }
    }
    w->head_val[0] = bv; w->head_id[0] = bi;
}

static void worker_run_head(TriPiCixCtx *ctx, WorkerState *w, int nt, int is_a520) {
    int M = ctx->head_cur_M;
    const TriPiHeadSplit *sp = &ctx->splits[M];
    for (int m = 0; m < M; m++) { w->head_val[m] = -3.4e38f; w->head_id[m] = -1; }
    if (!ctx->use_cpu_head || sp->cpu_N == 0) return;

    uint32_t local_off = sp->cpu_row_off - ctx->cpu_buf_off;
    uint32_t total_N   = sp->cpu_N;
    uint32_t r_end     = local_off + total_N;
    int K = ctx->head_K, nb = ctx->head_nb;

    if (ctx->a520_head_mode != 0) {
        // Lock-free atomic work-stealing across 7x A720 (+ 4x A520 when mode==1): zero straggling!
        if (ctx->cpu_head_fmt == 0 && M == 1) {
            const uint32_t RCHUNK = 256;
            while (1) {
                uint32_t r0 = __atomic_fetch_add(&ctx->head_next_q, RCHUNK, __ATOMIC_RELAXED);
                if (r0 >= r_end) break;
                uint32_t r1 = (r0 + RCHUNK < r_end) ? (r0 + RCHUNK) : r_end;
                head_run_q8_m1_range(ctx, w, r0, r1, K, nb);
                if (is_a520) __atomic_fetch_add(&ctx->head_a520_quads, (r1 - r0) / 4, __ATOMIC_RELAXED);
                else         __atomic_fetch_add(&ctx->head_a720_quads, (r1 - r0) / 4, __ATOMIC_RELAXED);
            }
            return;
        }
        uint32_t q_base = local_off / 4;
        uint32_t q_end  = q_base + (total_N + 3) / 4;
        const uint32_t QCHUNK = 64; // 256 vocab rows (~20us on A720, ~60us on A520)
        while (1) {
            uint32_t q0 = __atomic_fetch_add(&ctx->head_next_q, QCHUNK, __ATOMIC_RELAXED);
            if (q0 >= q_end) break;
            uint32_t q1 = (q0 + QCHUNK < q_end) ? (q0 + QCHUNK) : q_end;
            head_run_quads_range(ctx, w, q0, q1, r_end, K, nb, M);
            if (is_a520) __atomic_fetch_add(&ctx->head_a520_quads, q1 - q0, __ATOMIC_RELAXED);
            else         __atomic_fetch_add(&ctx->head_a720_quads, q1 - q0, __ATOMIC_RELAXED);
        }
        return;
    }

    if (ctx->cpu_head_fmt == 0 && M == 1) {
        uint32_t r0 = local_off + ((nt <= 1) ? 0u : (uint32_t)(total_N * ctx->w_pref[w->tid] + 0.5));
        uint32_t r1 = local_off + ((nt <= 1) ? total_N : (uint32_t)(total_N * ctx->w_pref[w->tid + 1] + 0.5));
        if (r0 >= r_end) return;
        if (r1 > r_end) r1 = r_end;
        head_run_q8_m1_range(ctx, w, r0, r1, K, nb);
    } else {
        uint32_t q_base = local_off / 4;
        uint32_t n_quads = (total_N + 3) / 4;
        uint32_t q0 = q_base + ((nt <= 1) ? 0u : (uint32_t)(n_quads * ctx->w_pref[w->tid] + 0.5));
        uint32_t q1 = q_base + ((nt <= 1) ? n_quads : (uint32_t)(n_quads * ctx->w_pref[w->tid + 1] + 0.5));
        head_run_quads_range(ctx, w, q0, q1, r_end, K, nb, M);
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

static inline void chain_prep_a_g128_one(TriPiCixCtx *ctx, const TriPiChainStep *st, int g, int nrb, int n_g128, int K, int nb) {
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
    int do_gpu = (st->gpu_N > 0 && ctx->use_gpu_chain);
    for (int rb = 0; rb < nrb; rb++) {
        const __fp16 *am_rb = (const __fp16 *)local_a + (size_t)rb * 1536;
        chain_quant_g128_rb_fast(
            am_rb, rb, g, n_g128, K, nb, do_gpu,
            ctx->chain_xq_i8mm, ctx->chain_xs_us, ctx->chain_xsum_us,
            (int8_t *)ctx->gc_xq.map, (float *)ctx->gc_xs.map
        );
    }
}

// Unpack compact fp16 A mirror [K/128][32 kq][rt][4 rows][4 k] -> Q8_1 i8mm X
// Uses 64B NEON burst loads from uncached NPU DDR into a cached L1 buffer + NEON fp16->fp32!
static void chain_prep_a(TriPiCixCtx *ctx, const TriPiChainStep *st, int tid, int nt) {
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
                        ctx->chain_xs[(size_t)(rb * 12 + m) * nb + b] = sc;
                        float32x4_t vinv = vdupq_n_f32(inv);
                        for (int j = 0; j < 32; j += 8) {
                            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 0]), vinv));
                            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 4]), vinv));
                            vst1_s8(&row_q[m][j], vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))));
                        }
                    }
                    for (int mp = 0; mp < 6; mp++) {
                        int mp_g = mp_base + mp;
                        int8_t *dst = ctx->chain_xq_i8mm + ((size_t)mp_g * nb + b) * 64;
                        const int8_t *x0 = row_q[mp * 2], *x1 = row_q[mp * 2 + 1];
                        for (int c = 0; c < 4; c++) {
                            vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                            vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
                        }
                        float xm0 = ctx->chain_xs[(size_t)(rb * 12 + mp * 2) * nb + b];
                        float xm1 = ctx->chain_xs[(size_t)(rb * 12 + mp * 2 + 1) * nb + b];
                        float *xv = ctx->chain_xs_vec + ((size_t)mp_g * nb + b) * 4;
                        xv[0] = xm0; xv[1] = xm0; xv[2] = xm1; xv[3] = xm1;
                    }
                }
            }
            return;
        }
        // Full-layout A (ks=32: q4t / q4m): [n_g128][nrb][32 kq][3 rt][16 halves] (3072 B per (slice, rb))!
        int n_g128 = K / 128;
        if (ctx->a520_prep_mode >= 1 && (st->fmt == 1 || st->fmt == 3) && ctx->fast_prep) {
            while (1) {
                int g = __atomic_fetch_add(&ctx->chain_prep_next_g, 1, __ATOMIC_RELAXED);
                if (g >= n_g128) break;
                chain_prep_a_g128_one(ctx, st, g, nrb, n_g128, K, nb);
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
                if ((st->fmt == 1 || st->fmt == 3) && ctx->fast_prep) {
                    int do_gpu = (st->gpu_N > 0 && ctx->use_gpu_chain);
                    chain_quant_g128_rb_fast(
                        am_rb, rb, g, n_g128, K, nb, do_gpu,
                        ctx->chain_xq_i8mm, ctx->chain_xs_us, ctx->chain_xsum_us,
                        (int8_t *)ctx->gc_xq.map, (float *)ctx->gc_xs.map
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
                        if (st->gpu_N > 0 && ctx->use_gpu_chain) {
                            int m_g = rb * 12 + m;
                            memcpy((int8_t *)ctx->gc_xq.map + (size_t)m_g * K + (size_t)g * 128, row_q[m], 128);
                            float *gxs = (float *)ctx->gc_xs.map + ((size_t)m_g * n_g128 + g) * 2;
                            gxs[0] = sc;
                            gxs[1] = -8.0f * sum_g[m];
                        }
                    }
                    for (int mp = 0; mp < 6; mp++) {
                        int mp_g = mp_base + mp;
                        for (int sb = 0; sb < 4; sb++) {
                            int b = g * 4 + sb;
                            int8_t *dst = ctx->chain_xq_i8mm + ((size_t)mp_g * nb + b) * 64;
                            const int8_t *x0 = row_q[mp * 2] + sb * 32;
                            const int8_t *x1 = row_q[mp * 2 + 1] + sb * 32;
                            for (int c = 0; c < 4; c++) {
                                vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                                vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
                            }
                        }
                        float xm0 = sc_g[mp * 2], xm1 = sc_g[mp * 2 + 1];
                        float *xu = ctx->chain_xs_us + ((size_t)mp_g * n_g128 + g) * 4;
                        xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                        float xs0 = -8.0f * sum_g[mp * 2], xs1 = -8.0f * sum_g[mp * 2 + 1];
                        float *xsm = ctx->chain_xsum_us + ((size_t)mp_g * n_g128 + g) * 4;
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
                            ctx->chain_xs[(size_t)(rb * 12 + m) * nb + b] = sc;
                            float32x4_t vinv = vdupq_n_f32(inv);
                            for (int j = 0; j < 32; j += 8) {
                                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 0]), vinv));
                                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&row_f[m][j + 4]), vinv));
                                vst1_s8(&row_q[m][j], vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))));
                            }
                        }
                        for (int mp = 0; mp < 6; mp++) {
                            int mp_g = mp_base + mp;
                            int8_t *dst = ctx->chain_xq_i8mm + ((size_t)mp_g * nb + b) * 64;
                            const int8_t *x0 = row_q[mp * 2], *x1 = row_q[mp * 2 + 1];
                            for (int c = 0; c < 4; c++) {
                                vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                                vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
                            }
                            float xm0 = ctx->chain_xs[(size_t)(rb * 12 + mp * 2) * nb + b];
                            float xm1 = ctx->chain_xs[(size_t)(rb * 12 + mp * 2 + 1) * nb + b];
                            float *xv = ctx->chain_xs_vec + ((size_t)mp_g * nb + b) * 4;
                            xv[0] = xm0; xv[1] = xm0; xv[2] = xm1; xv[3] = xm1;
                            float *xu = ctx->chain_xs_us + ((size_t)mp_g * nb + b) * 4;
                            xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                            int32_t s0_i = vaddlvq_s8(vld1q_s8(x0)) + vaddlvq_s8(vld1q_s8(x0 + 16));
                            int32_t s1_i = vaddlvq_s8(vld1q_s8(x1)) + vaddlvq_s8(vld1q_s8(x1 + 16));
                            float xs0 = (float)s0_i * xm0, xs1 = (float)s1_i * xm1;
                            float *xsm = ctx->chain_xsum_us + ((size_t)mp_g * nb + b) * 4;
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
        if (ctx->fast_prep) {
            int do_gpu = (st->gpu_N > 0 && ctx->use_gpu_chain);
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
                    int8_t *gx0 = (do_gpu && m0 < M) ? ((int8_t *)ctx->gc_xq.map + (size_t)m0 * K + (size_t)g * 128) : NULL;
                    int8_t *gx1 = (do_gpu && m1 < M) ? ((int8_t *)ctx->gc_xq.map + (size_t)m1 * K + (size_t)g * 128) : NULL;
                    int32_t s0 = 0, s1 = 0;
                    const __fp16 *pr_base = ag + (size_t)rq * 16 + pair * 8;
                    for (int sb = 0; sb < 4; sb++) {
                        int b = g * 4 + sb;
                        int8_t *dst = ctx->chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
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
                    float *xu = ctx->chain_xs_us + ((size_t)mp * n_g128 + g) * 4;
                    xu[0] = sc0; xu[1] = sc1; xu[2] = sc0; xu[3] = sc1;
                    float *xsm = ctx->chain_xsum_us + ((size_t)mp * n_g128 + g) * 4;
                    xsm[0] = -8.0f * sum0; xsm[1] = -8.0f * sum1; xsm[2] = -8.0f * sum0; xsm[3] = -8.0f * sum1;
                    if (gx0) { float *gxs = (float *)ctx->gc_xs.map + ((size_t)m0 * n_g128 + g) * 2; gxs[0] = sc0; gxs[1] = -8.0f * sum0; }
                    if (gx1) { float *gxs = (float *)ctx->gc_xs.map + ((size_t)m1 * n_g128 + g) * 2; gxs[0] = sc1; gxs[1] = -8.0f * sum1; }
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
                if (st->gpu_N > 0 && ctx->use_gpu_chain) {
                    memcpy((int8_t *)ctx->gc_xq.map + (size_t)m * K + (size_t)g * 128, row_q[m], 128);
                    float *gxs = (float *)ctx->gc_xs.map + ((size_t)m * n_g128 + g) * 2;
                    gxs[0] = sc;
                    gxs[1] = -8.0f * sum_g[m];
                }
            }
            for (int m = M; m < mpairs * 2; m++) memset(row_q[m], 0, 128);
            for (int mp = 0; mp < mpairs; mp++) {
                for (int sb = 0; sb < 4; sb++) {
                    int b = g * 4 + sb;
                    int8_t *dst = ctx->chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
                    const int8_t *x0 = row_q[mp * 2] + sb * 32;
                    const int8_t *x1 = row_q[mp * 2 + 1] + sb * 32;
                    for (int c = 0; c < 4; c++) {
                        vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                        vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
                    }
                }
                float xm0 = sc_g[mp * 2], xm1 = sc_g[mp * 2 + 1];
                float *xu = ctx->chain_xs_us + ((size_t)mp * n_g128 + g) * 4;
                xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                float xs0 = -8.0f * sum_g[mp * 2], xs1 = -8.0f * sum_g[mp * 2 + 1];
                float *xsm = ctx->chain_xsum_us + ((size_t)mp * n_g128 + g) * 4;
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
            ctx->chain_xs[(size_t)m * nb + b] = sc;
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
            ctx->chain_xs[(size_t)m * nb + b] = 0.0f;
            memset(row_q[m], 0, 32);
        }
        for (int mp = 0; mp < mpairs; mp++) {
            int8_t *dst = ctx->chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
            const int8_t *x0 = row_q[mp * 2];
            const int8_t *x1 = row_q[mp * 2 + 1];
            for (int c = 0; c < 4; c++) {
                vst1_s8(dst + c * 16 + 0, vld1_s8(x0 + c * 8));
                vst1_s8(dst + c * 16 + 8, vld1_s8(x1 + c * 8));
            }
            float xm0 = ctx->chain_xs[(size_t)(mp * 2) * nb + b];
            float xm1 = ctx->chain_xs[(size_t)(mp * 2 + 1) * nb + b];
            float *xv = ctx->chain_xs_vec + ((size_t)mp * nb + b) * 4;
            xv[0] = xm0; xv[1] = xm0; xv[2] = xm1; xv[3] = xm1;
            float *xu = ctx->chain_xs_us + ((size_t)mp * nb + b) * 4;
            xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
            // Exact float sum of quantized x block (sum(x_q) * sc) for zero-sub usmmla!
            int32_t s0_i = vaddlvq_s8(vld1q_s8(x0)) + vaddlvq_s8(vld1q_s8(x0 + 16));
            int32_t s1_i = vaddlvq_s8(vld1q_s8(x1)) + vaddlvq_s8(vld1q_s8(x1 + 16));
            float xs0 = (float)s0_i * xm0, xs1 = (float)s1_i * xm1;
            float *xsm = ctx->chain_xsum_us + ((size_t)mp * nb + b) * 4;
            xsm[0] = xs0; xsm[1] = xs1; xsm[2] = xs0; xsm[3] = xs1;
        }
    }
}

static inline __attribute__((always_inline)) void chain_comp_step_T(
    TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, const int MPAIRS, int mp_off, int ct_rb_off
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
            const int8_t *xp = ctx->chain_xq_i8mm + ((size_t)(mp_off + (I)) * nb + (BI)) * 64; \
            int8x16_t x0 = vld1q_s8(xp +  0), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48); \
            int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, u0), x1, u1), x2, u2), x3, u3); \
            int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, v0), x1, v1), x2, v2), x3, v3); \
            float32x4_t xs = vld1q_f32(ctx->chain_xs_vec + ((size_t)(mp_off + (I)) * nb + (BI)) * 4); \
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
    TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, const int MPAIRS, int mp_off, int ct_rb_off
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
                        const int8_t *x0 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64;
                        const int8_t *x1 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64;
                        const int8_t *x2 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + be) * 64;
                        const int8_t *x3 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + be) * 64;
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
                        float32x4_t xsm = vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
                        float32x4_t xsc = vld1q_f32(ctx->chain_xs_us   + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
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
                            const int8_t *x0 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64; \
                            const int8_t *x1 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64; \
                            const int8_t *x2 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + be) * 64; \
                            const int8_t *x3 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + be) * 64; \
                            const int8_t *x4 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 4) * nb + be) * 64; \
                            const int8_t *x5 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 5) * nb + be) * 64; \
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
                        VF0 = vfmaq_f32(VF0, vfmaq_f32(vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4), vcvtq_f32_s32(a0), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4)), (VW)); \
                        VF1 = vfmaq_f32(VF1, vfmaq_f32(vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4), vcvtq_f32_s32(a1), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4)), (VW)); \
                        VF2 = vfmaq_f32(VF2, vfmaq_f32(vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4), vcvtq_f32_s32(a2), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4)), (VW)); \
                        VF3 = vfmaq_f32(VF3, vfmaq_f32(vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4), vcvtq_f32_s32(a3), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4)), (VW)); \
                        if (MPAIRS >= 5) VF4 = vfmaq_f32(VF4, vfmaq_f32(vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 4) * n_g128 + g) * 4), vcvtq_f32_s32(a4), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 4) * n_g128 + g) * 4)), (VW)); \
                        if (MPAIRS >= 6) VF5 = vfmaq_f32(VF5, vfmaq_f32(vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 5) * n_g128 + g) * 4), vcvtq_f32_s32(a5), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 5) * n_g128 + g) * 4)), (VW)); \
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
    TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, const int MPAIRS, int mp_off, int ct_rb_off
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
                    const int8_t *x0 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64;
                    const int8_t *x1 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64;
                    const int8_t *x2 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + blk) * 64;
                    const int8_t *x3 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + blk) * 64;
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
                        float32x4_t xsc = vld1q_f32(ctx->chain_xs_us   + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
                        float32x4_t xsm = vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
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
                        const int8_t *x0 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64; \
                        const int8_t *x1 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64; \
                        const int8_t *x2 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + blk) * 64; \
                        const int8_t *x3 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + blk) * 64; \
                        const int8_t *x4 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 4) * nb + blk) * 64; \
                        const int8_t *x5 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 5) * nb + blk) * 64; \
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
                        VF0 = vfmaq_f32(VF0, vcvtq_f32_s32(a0), vmulq_f32((VA), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 0) * nb + blk) * 4))); \
                        VF0 = vfmaq_f32(VF0, (VB), vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 0) * nb + blk) * 4)); \
                        VF1 = vfmaq_f32(VF1, vcvtq_f32_s32(a1), vmulq_f32((VA), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 1) * nb + blk) * 4))); \
                        VF1 = vfmaq_f32(VF1, (VB), vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 1) * nb + blk) * 4)); \
                        VF2 = vfmaq_f32(VF2, vcvtq_f32_s32(a2), vmulq_f32((VA), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 2) * nb + blk) * 4))); \
                        VF2 = vfmaq_f32(VF2, (VB), vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 2) * nb + blk) * 4)); \
                        VF3 = vfmaq_f32(VF3, vcvtq_f32_s32(a3), vmulq_f32((VA), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 3) * nb + blk) * 4))); \
                        VF3 = vfmaq_f32(VF3, (VB), vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 3) * nb + blk) * 4)); \
                        if (MPAIRS >= 5) { \
                            VF4 = vfmaq_f32(VF4, vcvtq_f32_s32(a4), vmulq_f32((VA), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 4) * nb + blk) * 4))); \
                            VF4 = vfmaq_f32(VF4, (VB), vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 4) * nb + blk) * 4)); \
                        } \
                        if (MPAIRS >= 6) { \
                            VF5 = vfmaq_f32(VF5, vcvtq_f32_s32(a5), vmulq_f32((VA), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 5) * nb + blk) * 4))); \
                            VF5 = vfmaq_f32(VF5, (VB), vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 5) * nb + blk) * 4)); \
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

static __attribute__((noinline)) void chain_q8_m1(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(ctx, st, q0, q1, 1, 0, 0); }
static __attribute__((noinline)) void chain_q8_m2(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(ctx, st, q0, q1, 2, 0, 0); }
static __attribute__((noinline)) void chain_q8_m3(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(ctx, st, q0, q1, 3, 0, 0); }
static __attribute__((noinline)) void chain_q8_m4(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(ctx, st, q0, q1, 4, 0, 0); }
static __attribute__((noinline)) void chain_q8_m5(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(ctx, st, q0, q1, 5, 0, 0); }
static __attribute__((noinline)) void chain_q8_m6(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_T(ctx, st, q0, q1, 6, 0, 0); }
static __attribute__((noinline)) void chain_q8_m6_rb(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_rb_off) { chain_comp_step_T(ctx, st, q0, q1, 6, mp_off, ct_rb_off); }
static __attribute__((noinline)) void chain_q4_m1(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(ctx, st, q0, q1, 1, 0, 0); }
static __attribute__((noinline)) void chain_q4_m2(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(ctx, st, q0, q1, 2, 0, 0); }
static __attribute__((noinline)) void chain_q4_m3(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(ctx, st, q0, q1, 3, 0, 0); }
static __attribute__((noinline)) void chain_q4_m4(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(ctx, st, q0, q1, 4, 0, 0); }
static __attribute__((noinline)) void chain_q4_m5(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(ctx, st, q0, q1, 5, 0, 0); }
static __attribute__((noinline)) void chain_q4_m6(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g128_T(ctx, st, q0, q1, 6, 0, 0); }
static __attribute__((noinline)) void chain_q4_m6_rb(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_rb_off) { chain_comp_step_q4_g128_T(ctx, st, q0, q1, 6, mp_off, ct_rb_off); }
static __attribute__((noinline)) void chain_q4_m2_off(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_off) {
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
                    const int8_t *x0 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64;
                    const int8_t *x1 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64;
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
                float32x4_t xsm0 = vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4);
                float32x4_t xsc0 = vld1q_f32(ctx->chain_xs_us   + ((size_t)(mp_off + 0) * n_g128 + g) * 4);
                vf0_0 = vfmaq_f32(vf0_0, vfmaq_f32(xsm0, vcvtq_f32_s32(a0), xsc0), vw0);
                vf1_0 = vfmaq_f32(vf1_0, vfmaq_f32(xsm0, vcvtq_f32_s32(b0), xsc0), vw1);
                float32x4_t xsm1 = vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4);
                float32x4_t xsc1 = vld1q_f32(ctx->chain_xs_us   + ((size_t)(mp_off + 1) * n_g128 + g) * 4);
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
static __attribute__((noinline)) void chain_q4_m4_rb2(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_off0, int ct_off1) {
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
                    const int8_t *x0 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64;
                    const int8_t *x1 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64;
                    const int8_t *x2 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + be) * 64;
                    const int8_t *x3 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + be) * 64;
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
                    float32x4_t xsm = vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
                    float32x4_t xsc = vld1q_f32(ctx->chain_xs_us   + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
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
    TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, const int MPAIRS, int mp_off, int ct_rb_off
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
                    const int8_t *x0 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + b_base) * 64; \
                    const int8_t *x1 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + b_base) * 64; \
                    const int8_t *x2 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + b_base) * 64; \
                    const int8_t *x3 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + b_base) * 64; \
                    const int8_t *x4 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 4) * nb + b_base) * 64; \
                    const int8_t *x5 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 5) * nb + b_base) * 64; \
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
                    VF0 = vfmaq_f32(VF0, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4)), vcvtq_f32_s32(a0), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 2) VF1 = vfmaq_f32(VF1, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4)), vcvtq_f32_s32(a1), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 3) VF2 = vfmaq_f32(VF2, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4)), vcvtq_f32_s32(a2), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 4) VF3 = vfmaq_f32(VF3, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4)), vcvtq_f32_s32(a3), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 5) VF4 = vfmaq_f32(VF4, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 4) * n_g128 + g) * 4)), vcvtq_f32_s32(a4), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 4) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 6) VF5 = vfmaq_f32(VF5, vfmaq_f32(vmulq_f32(veighth, vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 5) * n_g128 + g) * 4)), vcvtq_f32_s32(a5), vld1q_f32(ctx->chain_xs_us + ((size_t)(mp_off + 5) * n_g128 + g) * 4)), (VW)); \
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

static __attribute__((noinline)) void chain_q2_m1(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(ctx, st, q0, q1, 1, 0, 0); }
static __attribute__((noinline)) void chain_q2_m2(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(ctx, st, q0, q1, 2, 0, 0); }
static __attribute__((noinline)) void chain_q2_m3(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(ctx, st, q0, q1, 3, 0, 0); }
static __attribute__((noinline)) void chain_q2_m4(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(ctx, st, q0, q1, 4, 0, 0); }
static __attribute__((noinline)) void chain_q2_m5(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(ctx, st, q0, q1, 5, 0, 0); }
static __attribute__((noinline)) void chain_q2_m6(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q2_tern_T(ctx, st, q0, q1, 6, 0, 0); }
static __attribute__((noinline)) void chain_q2_m6_rb(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_rb_off) { chain_comp_step_q2_tern_T(ctx, st, q0, q1, 6, mp_off, ct_rb_off); }

static __attribute__((noinline)) void chain_q4_g32_m1(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(ctx, st, q0, q1, 1, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m2(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(ctx, st, q0, q1, 2, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m3(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(ctx, st, q0, q1, 3, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m4(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(ctx, st, q0, q1, 4, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m5(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(ctx, st, q0, q1, 5, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m6(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1) { chain_comp_step_q4_g32_T(ctx, st, q0, q1, 6, 0, 0); }
static __attribute__((noinline)) void chain_q4_g32_m2_off(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_off) {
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
                const int8_t *x0 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64;
                const int8_t *x1 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64;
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
                float32x4_t xsc0 = vld1q_f32(ctx->chain_xs_us   + ((size_t)(mp_off + 0) * nb + blk) * 4);
                float32x4_t xsm0 = vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 0) * nb + blk) * 4);
                vf0_0 = vfmaq_f32(vf0_0, vcvtq_f32_s32(a0), vmulq_f32(va0, xsc0));
                vf0_0 = vfmaq_f32(vf0_0, vb0, xsm0);
                vf1_0 = vfmaq_f32(vf1_0, vcvtq_f32_s32(b0), vmulq_f32(va1, xsc0));
                vf1_0 = vfmaq_f32(vf1_0, vb1, xsm0);
                float32x4_t xsc1 = vld1q_f32(ctx->chain_xs_us   + ((size_t)(mp_off + 1) * nb + blk) * 4);
                float32x4_t xsm1 = vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + 1) * nb + blk) * 4);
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

static __attribute__((noinline)) void chain_q4_g32_m4_rb2(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_off0, int ct_off1) {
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
                const int8_t *x0 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64;
                const int8_t *x1 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64;
                const int8_t *x2 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 2) * nb + blk) * 64;
                const int8_t *x3 = ctx->chain_xq_i8mm + ((size_t)(mp_off + 3) * nb + blk) * 64;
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
                    float32x4_t xsc = vld1q_f32(ctx->chain_xs_us   + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
                    float32x4_t xsm = vld1q_f32(ctx->chain_xsum_us + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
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

static __attribute__((noinline)) void chain_q4_g32_m6_rb(TriPiCixCtx *ctx, const TriPiChainStep *st, int q0, int q1, int mp_off, int ct_rb_off) { chain_comp_step_q4_g32_T(ctx, st, q0, q1, 6, mp_off, ct_rb_off); }

// Compute 4 columns at a time with ARMv9 i8mm (fmt=0 Q8_i8mm4, fmt=1 Q4_g128, fmt=2 Q4_g32 affine)!
static void chain_comp_step(TriPiCixCtx *ctx, const TriPiChainStep *st, int tid, int nt) {
    int mpairs = (st->M + 1) / 2;
    int n_quads = st->N_cpu / 4;
    int gb = (st->M <= 2) ? 0 : (st->M <= 6) ? 1 : (st->M <= 12) ? 2 : 3;
    const double *wp = ctx->w_pref_m[gb];
    int q0 = (nt <= 1) ? 0 : (int)(n_quads * wp[tid] + 0.5);
    int q1 = (nt <= 1) ? n_quads : (int)(n_quads * wp[tid + 1] + 0.5);
    if (q0 >= q1) return;

    if (st->M >= 24 && (st->M % 12) == 0) {
        // L2-tiled multi-row-block co-exec (M=24, 48): keeps ~200 KB weight tile L2-resident across all row blocks!
        int qblk = (st->K >= 6144) ? ctx->qblk_large : ctx->qblk_small;
        if (st->fmt == 1 && ctx->m48_fused8 && (st->M % 8) == 0) {
            int n8 = st->M / 8;
            for (int qb = q0; qb < q1; qb += qblk) {
                int qe = (qb + qblk < q1) ? (qb + qblk) : q1;
                for (int p8 = 0; p8 < n8; p8++) {
                    int s0 = p8 * 2, s1 = s0 + 1;
                    int ct0 = (s0 / 3) * 576 + (s0 % 3) * 64;
                    int ct1 = (s1 / 3) * 576 + (s1 % 3) * 64;
                    chain_q4_m4_rb2(ctx, st, qb, qe, p8 * 4, ct0, ct1);
                }
            }
            dsb_sy();
            return;
        }
        if (st->fmt == 2 && ctx->q4g32_fused8 && (st->M % 8) == 0) {
            int n8 = st->M / 8;
            for (int qb = q0; qb < q1; qb += qblk) {
                int qe = (qb + qblk < q1) ? (qb + qblk) : q1;
                for (int p8 = 0; p8 < n8; p8++) {
                    int s0 = p8 * 2, s1 = s0 + 1;
                    int ct0 = (s0 / 3) * 576 + (s0 % 3) * 64;
                    int ct1 = (s1 / 3) * 576 + (s1 % 3) * 64;
                    chain_q4_g32_m4_rb2(ctx, st, qb, qe, p8 * 4, ct0, ct1);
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
                if (st->fmt == 3)      chain_q2_m6_rb(ctx, st, qb, qe, mp_off, ct_off);
                else if (st->fmt == 2) chain_q4_g32_m6_rb(ctx, st, qb, qe, mp_off, ct_off);
                else if (st->fmt == 1) chain_q4_m6_rb(ctx, st, qb, qe, mp_off, ct_off);
                else                   chain_q8_m6_rb(ctx, st, qb, qe, mp_off, ct_off);
            }
        }
        dsb_sy();
        return;
    }

    if (st->fmt == 3) {
        if (mpairs == 6)      chain_q2_m6(ctx, st, q0, q1);
        else if (mpairs == 5) chain_q2_m5(ctx, st, q0, q1);
        else if (mpairs == 4) chain_q2_m4(ctx, st, q0, q1);
        else if (mpairs == 2) chain_q2_m2(ctx, st, q0, q1);
        else if (mpairs == 1) chain_q2_m1(ctx, st, q0, q1);
        else                  chain_q2_m3(ctx, st, q0, q1);
    } else if (st->fmt == 2) {
        if (mpairs == 6) {
            if (ctx->q4g32_fused8) {
                int qblk = (st->K >= 6144) ? ctx->qblk_large : ctx->qblk_small;
                for (int qb = q0; qb < q1; qb += qblk) {
                    int qe = (qb + qblk < q1) ? (qb + qblk) : q1;
                    chain_q4_g32_m4_rb2(ctx, st, qb, qe, 0, 0, 64);
                    chain_q4_g32_m2_off(ctx, st, qb, qe, 4, 128);
                }
            } else {
                chain_q4_g32_m6(ctx, st, q0, q1);
            }
        }
        else if (mpairs == 5) chain_q4_g32_m5(ctx, st, q0, q1);
        else if (mpairs == 4) chain_q4_g32_m4(ctx, st, q0, q1);
        else if (mpairs == 2) chain_q4_g32_m2(ctx, st, q0, q1);
        else if (mpairs == 1) chain_q4_g32_m1(ctx, st, q0, q1);
        else                  chain_q4_g32_m3(ctx, st, q0, q1);
    } else if (st->fmt == 1) {
        if (mpairs == 6) {
            if (ctx->m12_fused8) {
                int qblk = (st->K >= 6144) ? ctx->qblk_large : ctx->qblk_small;
                for (int qb = q0; qb < q1; qb += qblk) {
                    int qe = (qb + qblk < q1) ? (qb + qblk) : q1;
                    chain_q4_m4_rb2(ctx, st, qb, qe, 0, 0, 64);
                    chain_q4_m2_off(ctx, st, qb, qe, 4, 128);
                }
            } else {
                chain_q4_m6(ctx, st, q0, q1);
            }
        }
        else if (mpairs == 5) chain_q4_m5(ctx, st, q0, q1);
        else if (mpairs == 4) chain_q4_m4(ctx, st, q0, q1);
        else if (mpairs == 2) chain_q4_m2(ctx, st, q0, q1);
        else if (mpairs == 1) chain_q4_m1(ctx, st, q0, q1);
        else                  chain_q4_m3(ctx, st, q0, q1);
    } else {
        if (mpairs == 6)      chain_q8_m6(ctx, st, q0, q1);
        else if (mpairs == 5) chain_q8_m5(ctx, st, q0, q1);
        else if (mpairs == 4) chain_q8_m4(ctx, st, q0, q1);
        else if (mpairs == 2) chain_q8_m2(ctx, st, q0, q1);
        else if (mpairs == 1) chain_q8_m1(ctx, st, q0, q1);
        else                  chain_q8_m3(ctx, st, q0, q1);
    }
    dsb_sy();
}

// NEON-vectorized 7-way parallel 64B-burst linear copy from GPU C-tile coherent output -> NPU DDR ct!
// Both gu (direct C-tile) and dn (GPU Split-K reduced -> C-tile) output exact NPU C-tile layout!
static void chain_gpu_scatter_ct(TriPiCixCtx *ctx, const TriPiChainStep *st, int tid, int nt) {
    int ng_gpu = st->gpu_N / 48;
    int grp0 = st->gpu_n0 / 48;
    int gstride = st->gstride;
    int M = st->M;
    int full_ct = (M >= 12 && (M % 12) == 0);
    const uint8_t *src_base = (const uint8_t *)ctx->gc_out.map;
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

typedef struct {
    TriPiCixCtx          *ctx;
    const TriPiChainStep *st;
} CixChainStepArg;

static void cix_task_chain_prep_a(int tid, int nt, void *arg) {
    const CixChainStepArg *a = (const CixChainStepArg *)arg;
    chain_prep_a(a->ctx, a->st, tid, nt);
}

static void cix_task_chain_comp(int tid, int nt, void *arg) {
    const CixChainStepArg *a = (const CixChainStepArg *)arg;
    double t0 = now_s();
    chain_comp_step(a->ctx, a->st, tid, nt);
    a->ctx->worker_comp_acc[tid] += (now_s() - t0) * 1e3;
}

static void cix_task_chain_scatter(int tid, int nt, void *arg) {
    const CixChainStepArg *a = (const CixChainStepArg *)arg;
    chain_gpu_scatter_ct(a->ctx, a->st, tid, nt);
}

static void driver_run_chain(TriPiCixCtx *ctx) {
    const int nt = cix_exec_nt(ctx);
    ctx->chain_stats = (TriPiChainStats){0};
    for (int i = 0; i < MAX_THREADS; i++) ctx->worker_comp_acc[i] = 0.0;

    for (int s = 0; s < ctx->chain_nsteps; s++) {
        // 1. Poll pending NPU REQ lines (pending-TEC bitmap avoids re-invalidating ready TECs + throttles clock checks!)
        double tw0 = now_s();
        int nreq = ctx->chain_nreq;
        volatile int32_t *req = ctx->chain_req;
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
            if (__atomic_load_n(&ctx->chain_cancel, __ATOMIC_ACQUIRE)) { ok = 0; break; }
            if ((++spins & 63u) == 0u) {
                if (now_s() - tw0 > 15.0) { ok = 0; break; }
            }
        }
        if (nreq <= 0) ok = 1;
        if (!ok) {
            ctx->chain_stats.err = s + 1;
            if (ctx->prep_a520_in_chain) {
                ctx->prep_a520_step = -1;
                __atomic_fetch_add(&ctx->prep_a520_gen, 1, __ATOMIC_RELEASE);
                while (__atomic_load_n(&ctx->prep_a520_exited, __ATOMIC_ACQUIRE) < 3) {}
                ctx->prep_a520_in_chain = 0;
            }
            if (ctx->use_a520_vk && ctx->vk_thr_ready && ctx->gc_cur_cbs != NULL) {
                ctx->vk_step_idx = -1;
                __atomic_fetch_add(&ctx->vk_step_gen, 1, __ATOMIC_RELEASE);
                while (__atomic_load_n(&ctx->vk_chain_active, __ATOMIC_ACQUIRE) > 0) {}
            }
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
        ctx->chain_stats.wait_ms += d_wait;
        int knd = ctx->chain_steps[s].kind & 3;
        ctx->chain_stats.kind_wait_ms[knd] += d_wait;

        /* P0-4: If a previous step (or prior chain) hit a GPU error/timeout, drain
         * remaining NPU doorbells without touching GPU resources so the NPU graph
         * finishes cleanly instead of hanging until timeout. */
        if (__atomic_load_n(&ctx->gc_faulted, __ATOMIC_ACQUIRE) ||
            (ctx->vk && tripi_vk_ctx_is_faulted(ctx->vk))) {
            __atomic_store_n(&ctx->chain_gpu_err, 1, __ATOMIC_RELEASE);
            if (ctx->chain_stats.err == 0) ctx->chain_stats.err = -(s + 1);
        }
        if (__atomic_load_n(&ctx->chain_gpu_err, __ATOMIC_ACQUIRE)) {
            ctx->chain_ack[0] = 1;
            line_clean((const void *)ctx->chain_ack);
            dsb_sy();
            ctx->chain_stats.steps_done = s + 1;
            continue;
        }

        // 2. Phase A: parallel A-mirror unpack + quantize across TriPiExecutor (+ optional A520 helpers)
        const TriPiChainStep *st = &ctx->chain_steps[s];
        int use_gc = (st->gpu_N > 0 && ctx->use_gpu_chain && ctx->gc_cur_cbs && ctx->gc_cur_cbs[s] != VK_NULL_HANDLE);
        __atomic_store_n(&ctx->chain_prep_next_g, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&ctx->chain_gpu_ready, 0, __ATOMIC_RELAXED);
        if (ctx->prep_a520_in_chain) {
            __atomic_store_n(&ctx->prep_a520_done, 0, __ATOMIC_RELAXED);
            ctx->prep_a520_step = s;
            __atomic_fetch_add(&ctx->prep_a520_gen, 1, __ATOMIC_RELEASE);
        }

        CixChainStepArg step_arg = { ctx, st };
        cix_exec_dispatch(ctx, cix_task_chain_prep_a, &step_arg);
        if (ctx->prep_a520_in_chain) {
            while (__atomic_load_n(&ctx->prep_a520_done, __ATOMIC_ACQUIRE) < 3) {}
        }
        if (st->kind == 3 && ctx->dn_sparse_thresh > 0.0f) {
            int nb = st->K / 32, nb2 = nb / 2, M = st->M;
            float thr = ctx->dn_sparse_thresh / 127.0f;
            for (int b2 = 0; b2 < nb2; b2++) {
                int ba = b2 * 2, bb = ba + 1;
                float mx = 0.0f;
                for (int m = 0; m < M; m++) {
                    float s0 = ctx->chain_xs[(size_t)m * nb + ba];
                    float s1 = ctx->chain_xs[(size_t)m * nb + bb];
                    if (s0 > mx) mx = s0;
                    if (s1 > mx) mx = s1;
                }
                uint8_t sk = (mx < thr) ? 1 : 0;
                ctx->chain_blk_skip[b2] = sk;
                ctx->dn_blks_skipped += sk;
            }
            ctx->dn_blks_total += nb2;
        }
        double tc0 = now_s();
        ctx->chain_stats.copy_ms += (tc0 - tw1) * 1e3;

        // 3. Launch Mali-G720 GPU step concurrently with CPU GEMM
        double t_sub0 = tc0;
        if (use_gc) {
            if (ctx->use_a520_vk && ctx->vk_thr_ready) {
                dsb_sy();
                ctx->vk_step_idx = s;
                __atomic_fetch_add(&ctx->vk_step_gen, 1, __ATOMIC_RELEASE);
            } else {
                volatile uint32_t *gflag = (volatile uint32_t *)ctx->gc_flag.map;
                *gflag = 0;
                dsb_sy();
                TriPiVkError serr;
                VkFence sfence = ctx->gc_use_fence ? ctx->gc_fence : VK_NULL_HANDLE;
                if (tripi_vk_ctx_submit_async_native(ctx->vk, ctx->gc_cur_cbs[s], sfence,
                                                     CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO,
                                                     &serr) != TRIPI_VK_OK) {
                    cix_vk_log(serr.code, (VkResult)serr.vk_result, "vkQueueSubmit(chain)", __LINE__);
                    __atomic_store_n(&ctx->gc_faulted, 1, __ATOMIC_RELEASE);
                    __atomic_store_n(&ctx->chain_gpu_err, 1, __ATOMIC_RELEASE);
                    if (ctx->chain_stats.err == 0) ctx->chain_stats.err = -(s + 1);
                    __atomic_store_n(&ctx->chain_gpu_ready, 1, __ATOMIC_RELEASE);
                }
                t_sub0 = now_s();
                ctx->chain_stats.gpu_submit_ms += (t_sub0 - tc0) * 1e3;
            }
        }

        // 4. Phase B: parallel CPU GEMM across TriPiExecutor
        cix_exec_dispatch(ctx, cix_task_chain_comp, &step_arg);
        double t_cpu_end = now_s();
        ctx->chain_stats.cpu_only_ms += (t_cpu_end - t_sub0) * 1e3;

        // 5. Bounded GPU wait (4.0 s, strictly < 10 s NPU deadline) + Phase C: scatter C-tile
        if (use_gc) {
            double tgw0 = t_cpu_end;
            if (ctx->use_a520_vk && ctx->vk_thr_ready) {
                while (__atomic_load_n(&ctx->chain_gpu_ready, __ATOMIC_ACQUIRE) == 0) {}
            } else if (!__atomic_load_n(&ctx->chain_gpu_err, __ATOMIC_ACQUIRE)) {
                if (ctx->gc_use_fence) {
                    TriPiVkError werr;
                    if (tripi_vk_ctx_wait_fence_native(ctx->vk, ctx->gc_fence, 4000000000ULL, true,
                                                       CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO,
                                                       &werr) != TRIPI_VK_OK) {
                        cix_vk_log(werr.code, (VkResult)werr.vk_result, "vkGetFenceStatus(chain)", __LINE__);
                        __atomic_store_n(&ctx->gc_faulted, 1, __ATOMIC_RELEASE);
                        __atomic_store_n(&ctx->chain_gpu_err, 1, __ATOMIC_RELEASE);
                    }
                } else {
                    volatile uint32_t *gflag = (volatile uint32_t *)ctx->gc_flag.map;
                    uint32_t want = (uint32_t)(s + 1);
                    uint32_t fspins = 0;
                    double tf0 = now_s();
                    while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != want) {
                        if ((++fspins & 4095u) == 0u && (now_s() - tf0) > 4.0) {
                            cix_vk_log(TRIPI_VK_ERR_TIMEOUT, VK_TIMEOUT, "gpu_flag_wait(chain)", __LINE__);
                            __atomic_store_n(&ctx->gc_faulted, 1, __ATOMIC_RELEASE);
                            cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO,
                                                     (int32_t)VK_TIMEOUT, "gpu_flag_wait(chain) timeout");
                            __atomic_store_n(&ctx->chain_gpu_err, 1, __ATOMIC_RELEASE);
                            break;
                        }
                    }
                }
                __atomic_store_n(&ctx->chain_gpu_ready, 1, __ATOMIC_RELEASE);
            }
            double tgw1 = now_s();
            ctx->chain_stats.gpu_wait_ms += (tgw1 - tgw0) * 1e3;
            ctx->chain_stats.gpu_steps += 1;

            if (__atomic_load_n(&ctx->chain_gpu_err, __ATOMIC_ACQUIRE)) {
                if (ctx->chain_stats.err == 0) ctx->chain_stats.err = -(s + 1);
            } else {
                cix_exec_dispatch(ctx, cix_task_chain_scatter, &step_arg);
            }
            ctx->chain_stats.gpu_scatter_ms += (now_s() - tgw1) * 1e3;
        }
        double tc1 = now_s();
        double d_comp = (tc1 - tc0) * 1e3;
        ctx->chain_stats.comp_ms += d_comp;
        ctx->chain_stats.kind_comp_ms[knd] += d_comp;

        // 6. Ring NPU ACK doorbell in DDR!
        ctx->chain_ack[0] = 1;
        line_clean((const void *)ctx->chain_ack);
        dsb_sy();
        ctx->chain_stats.steps_done = s + 1;
    }

    // Signal chain end to helper threads (and put dedicated cpu1 A520 Vulkan thread back to futex sleep!)
    if (ctx->prep_a520_in_chain) {
        ctx->prep_a520_step = -1;
        __atomic_fetch_add(&ctx->prep_a520_gen, 1, __ATOMIC_RELEASE);
        while (__atomic_load_n(&ctx->prep_a520_exited, __ATOMIC_ACQUIRE) < 3) {}
        ctx->prep_a520_in_chain = 0;
    }
    if (ctx->use_a520_vk && ctx->vk_thr_ready && ctx->gc_cur_cbs != NULL) {
        ctx->vk_step_idx = -1;
        __atomic_fetch_add(&ctx->vk_step_gen, 1, __ATOMIC_RELEASE);
        while (__atomic_load_n(&ctx->vk_chain_active, __ATOMIC_ACQUIRE) != 0) {}
        ctx->chain_stats.gpu_submit_ms = ctx->vk_sub_ms_acc;
    }
    for (int i = 0; i < nt && i < 8; i++) ctx->chain_stats.worker_comp_ms[i] = ctx->worker_comp_acc[i];
}

// =========================================================================
// WORKER KERNEL 3: CPU-Offloaded MTP Drafter Head (71.3 MB [262144 x 256])
// =========================================================================
static void worker_run_mtp_head_range(TriPiCixCtx *ctx, WorkerState *w, int nt, int r_base, int n_rows) {
    int K = ctx->mtp_K, nb = ctx->mtp_nb, rb = ctx->mtp_row_bytes;
    int r0 = r_base + ((nt <= 1) ? 0 : (int)(n_rows * ctx->w_pref[w->tid] + 0.5));
    int r1 = r_base + ((nt <= 1) ? n_rows : (int)(n_rows * ctx->w_pref[w->tid + 1] + 0.5));
    const int8_t *xr = ctx->mtp_xq;
    const float *xsr = ctx->mtp_xs;

    float bv = -3.4e38f;
    int32_t bi = 0;
    double sum_e = 0.0;

    if (ctx->mtp_q4 && nb == 8) {
        const int8_t *xq4 = ctx->mtp_xq4;
        int8x16_t x0  = vld1q_s8(xq4 +   0), x1  = vld1q_s8(xq4 +  16);
        int8x16_t x2  = vld1q_s8(xq4 +  32), x3  = vld1q_s8(xq4 +  48);
        int8x16_t x4  = vld1q_s8(xq4 +  64), x5  = vld1q_s8(xq4 +  80);
        int8x16_t x6  = vld1q_s8(xq4 +  96), x7  = vld1q_s8(xq4 + 112);
        int8x16_t x8  = vld1q_s8(xq4 + 128), x9  = vld1q_s8(xq4 + 144);
        int8x16_t x10 = vld1q_s8(xq4 + 160), x11 = vld1q_s8(xq4 + 176);
        int8x16_t x12 = vld1q_s8(xq4 + 192), x13 = vld1q_s8(xq4 + 208);
        int8x16_t x14 = vld1q_s8(xq4 + 224), x15 = vld1q_s8(xq4 + 240);
        const uint8x16_t vmask = vdupq_n_u8(0x0F);
        float32x4_t vxm  = vld1q_f32(ctx->mtp_xs4);
        float32x4_t vxof = vld1q_f32(ctx->mtp_xoff4);

        for (int r = r0; r < r1; r++) {
            const uint8_t *p = ctx->mtp_w_packed + (size_t)r * 136;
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
            const uint8_t *p = ctx->mtp_w_packed + (size_t)r * 272;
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
            const uint8_t *p = ctx->mtp_w_packed + (size_t)r * rb;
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

typedef struct {
    TriPiCixCtx *ctx;
    int r_base;
    int n_rows;
} CixMtpHeadArg;

static void cix_task_mtp_head(int tid, int nt, void *arg) {
    const CixMtpHeadArg *a = (const CixMtpHeadArg *)arg;
    a->ctx->ws[tid].tid = tid;
    worker_run_mtp_head_range(a->ctx, &a->ctx->ws[tid], nt, a->r_base, a->n_rows);
}

// =========================================================================
// WORKER KERNEL 4: 100% Native C/NEON 4-Layer MTP Speculative Drafter Chain
// =========================================================================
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

static inline void mf_gemv_q8(const TriPiCixCtx *ctx,
                              const int8_t *wq, const __fp16 *ws, const int8_t *xq, const float *xs,
                              int N, int K, float *y, int tid, int nt) {
    int nb = K / 32;
    int r0 = (nt <= 1) ? 0 : (int)(N * ctx->w_pref[tid] + 0.5);
    int r1 = (nt <= 1) ? N : (int)(N * ctx->w_pref[tid + 1] + 0.5);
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

static void mf_task_copy_kv(int tid, int nt, void *arg) {
    TriPiCixCtx *ctx = (TriPiCixCtx *)arg;
    int T_loc = ctx->mf_T_loc, lo_loc = ctx->mf_lo_loc, ring = ctx->mf_ring_loc, T_glo = ctx->mf_T_glo;
    if (ctx->mf_kv_is_f16) {
        const uint16_t *kl = (const uint16_t *)ctx->mf_kc_loc_va, *vl = (const uint16_t *)ctx->mf_vc_loc_va;
        const uint16_t *kg = (const uint16_t *)ctx->mf_kc_glo_va, *vg = (const uint16_t *)ctx->mf_vc_glo_va;
        for (int j = tid; j < T_loc; j += nt) {
            int r = (lo_loc + j) % ring;
            mf_burst_copy_f16_to_f32(kl + (size_t)r * 256, ctx->mf_k_loc + (size_t)j * 256, 256);
            mf_burst_copy_f16_to_f32(vl + (size_t)r * 256, ctx->mf_v_loc + (size_t)j * 256, 256);
        }
        for (int j = tid; j < T_glo; j += nt) {
            mf_burst_copy_f16_to_f32(kg + (size_t)j * 512, ctx->mf_k_glo + (size_t)j * 512, 512);
            mf_burst_copy_f16_to_f32(vg + (size_t)j * 512, ctx->mf_v_glo + (size_t)j * 512, 512);
        }
    } else {
        const float *kl = (const float *)ctx->mf_kc_loc_va, *vl = (const float *)ctx->mf_vc_loc_va;
        const float *kg = (const float *)ctx->mf_kc_glo_va, *vg = (const float *)ctx->mf_vc_glo_va;
        for (int j = tid; j < T_loc; j += nt) {
            int r = (lo_loc + j) % ring;
            mf_burst_copy_f32(kl + (size_t)r * 256, ctx->mf_k_loc + (size_t)j * 256, 256);
            mf_burst_copy_f32(vl + (size_t)r * 256, ctx->mf_v_loc + (size_t)j * 256, 256);
        }
        for (int j = tid; j < T_glo; j += nt) {
            mf_burst_copy_f32(kg + (size_t)j * 512, ctx->mf_k_glo + (size_t)j * 512, 512);
            mf_burst_copy_f32(vg + (size_t)j * 512, ctx->mf_v_glo + (size_t)j * 512, 512);
        }
    }
}

typedef struct {
    const TriPiCixCtx *ctx;
    const int8_t  *wq;
    const __fp16  *ws;
    const int8_t  *xq;
    const float   *xs;
    int N, K;
    float *y;
} MfGemvTaskArg;

static void mf_task_gemv(int tid, int nt, void *arg) {
    const MfGemvTaskArg *a = (const MfGemvTaskArg *)arg;
    mf_gemv_q8(a->ctx, a->wq, a->ws, a->xq, a->xs, a->N, a->K, a->y, tid, nt);
}

typedef struct {
    TriPiCixCtx *ctx;
    int l;
} MfLayerArg;

static void mf_task_attn(int tid, int nt, void *arg) {
    const MfLayerArg *a = (const MfLayerArg *)arg;
    TriPiCixCtx *ctx = a->ctx;
    int l = a->l;
    int hd = ctx->mf_L[l].hd;
    int P = ctx->mf_pos_P;
    float eps = ctx->mf_eps;
    int T = ctx->mf_L[l].is_swa ? ctx->mf_T_loc : ctx->mf_T_glo;
    const float *Kc = ctx->mf_L[l].is_swa ? ctx->mf_k_loc : ctx->mf_k_glo;
    const float *Vc = ctx->mf_L[l].is_swa ? ctx->mf_v_loc : ctx->mf_v_glo;
    const float *cs = (ctx->mf_L[l].is_swa ? ctx->mf_cs_loc : ctx->mf_cs_glo) + (size_t)P * hd;
    int half = hd / 2;
    for (int h = tid; h < ctx->mf_NH; h += nt) {
        float qh[512] __attribute__((aligned(16)));
        mf_rms_norm(ctx->mf_q + h * hd, ctx->mf_L[l].qnw, hd, eps, qh);
        for (int j = 0; j < half; j += 4) {
            float32x4_t av = vld1q_f32(qh + j), bv = vld1q_f32(qh + half + j);
            float32x4_t cv = vld1q_f32(cs + j), sv = vld1q_f32(cs + half + j);
            vst1q_f32(qh + j,        vfmsq_f32(vmulq_f32(av, cv), bv, sv));
            vst1q_f32(qh + half + j, vfmaq_f32(vmulq_f32(bv, cv), av, sv));
        }
        float *oh = ctx->mf_o_attn + h * hd;
        memset(oh, 0, (size_t)hd * 4);
        float mx = -3.4e38f, sm = 0.0f;
        for (int t = 0; t < T; t++) {
            const float *kt = Kc + (size_t)t * hd;
            float32x4_t d0 = vdupq_n_f32(0), d1 = vdupq_n_f32(0);
            for (int j = 0; j < hd; j += 8) {
                d0 = vfmaq_f32(d0, vld1q_f32(qh + j),     vld1q_f32(kt + j));
                d1 = vfmaq_f32(d1, vld1q_f32(qh + j + 4), vld1q_f32(kt + j + 4));
            }
            float sc = vaddvq_f32(vaddq_f32(d0, d1));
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
}

static void mf_task_geglu(int tid, int nt, void *arg) {
    TriPiCixCtx *ctx = (TriPiCixCtx *)arg;
    int FF = ctx->mf_FF;
    int g0 = (FF * tid) / nt, g1 = (FF * (tid + 1)) / nt;
    for (int i = g0; i < g1; i++) {
        float g = ctx->mf_gu[i], u = ctx->mf_gu[FF + i];
        float z = g + 0.044715f * g * g * g;
        ctx->mf_act[i] = (g / (1.0f + expf(-1.5957691216057308f * z))) * u;
    }
}

static void driver_run_mtp_full_chain(TriPiCixCtx *ctx) {
    const int nt = cix_exec_nt(ctx);
    double t_kv0 = now_s();
    cix_exec_dispatch(ctx, mf_task_copy_kv, ctx);
    ctx->mf_kv_ms   = (now_s() - t_kv0) * 1e3;
    ctx->mf_body_ms = 0.0;
    ctx->mf_head_ms = 0.0;

    int H = ctx->mf_H, H_out = ctx->mf_H_out, FF = ctx->mf_FF;
    float eps = ctx->mf_eps;
    float sqH = sqrtf((float)H_out);

    for (int step = 0; step < ctx->mf_kmax; step++) {
        double ts0 = now_s();

        // Build din = [embed_target(cur_tok) * sqrt(H_out) | h_cur] and quantize
        {
            int tok = ctx->mf_cur_tok;
            const int8_t *eq = ctx->mf_emb_wq + (size_t)tok * H_out;
            const __fp16 *es = (const __fp16 *)ctx->mf_emb_ws + (size_t)tok * (H_out / 32);
            for (int b = 0; b < H_out / 32; b++) {
                float sc = (float)es[b] * sqH;
                for (int j = 0; j < 32; j++) ctx->mf_din[b * 32 + j] = (float)eq[b * 32 + j] * sc;
            }
            memcpy(ctx->mf_din + H_out, ctx->mf_h_cur, (size_t)H_out * 4);
            mf_quant_q8(ctx->mf_din, 2 * H_out, ctx->mf_xq, ctx->mf_xs);
        }

        // pre: [H, 2*H_out]
        {
            MfGemvTaskArg ga = { ctx, ctx->mf_pre_wq, ctx->mf_pre_ws, ctx->mf_xq, ctx->mf_xs, H, 2 * H_out, ctx->mf_x };
            cix_exec_dispatch(ctx, mf_task_gemv, &ga);
        }

        // 4 MTP layers
        for (int l = 0; l < 4; l++) {
            int hd = ctx->mf_L[l].hd;
            int qn = ctx->mf_NH * hd;
            {
                float tmp[512];
                mf_rms_norm(ctx->mf_x, ctx->mf_L[l].w_in, H, eps, tmp);
                mf_quant_q8(tmp, H, ctx->mf_xq, ctx->mf_xs);
            }
            {
                MfGemvTaskArg ga = { ctx, ctx->mf_L[l].q_wq, ctx->mf_L[l].q_ws, ctx->mf_xq, ctx->mf_xs, qn, H, ctx->mf_q };
                cix_exec_dispatch(ctx, mf_task_gemv, &ga);
            }
            {
                MfLayerArg la = { ctx, l };
                cix_exec_dispatch(ctx, mf_task_attn, &la);
            }
            mf_quant_q8(ctx->mf_o_attn, qn, ctx->mf_xq, ctx->mf_xs);
            {
                MfGemvTaskArg ga = { ctx, ctx->mf_L[l].o_wq, ctx->mf_L[l].o_ws, ctx->mf_xq, ctx->mf_xs, H, qn, ctx->mf_yo };
                cix_exec_dispatch(ctx, mf_task_gemv, &ga);
            }
            {
                float tmp[512];
                mf_rms_norm(ctx->mf_yo, ctx->mf_L[l].wv_attn, H, eps, tmp);
                float sc = ctx->mf_L[l].wv_attn[H];
                for (int i = 0; i < H; i++) ctx->mf_x1[i] = (ctx->mf_x[i] + tmp[i]) * sc;
                mf_rms_norm(ctx->mf_x1, ctx->mf_L[l].w_ffn, H, eps, tmp);
                mf_quant_q8(tmp, H, ctx->mf_xq, ctx->mf_xs);
            }
            {
                MfGemvTaskArg ga = { ctx, ctx->mf_L[l].gu_wq, ctx->mf_L[l].gu_ws, ctx->mf_xq, ctx->mf_xs, 2 * FF, H, ctx->mf_gu };
                cix_exec_dispatch(ctx, mf_task_gemv, &ga);
            }
            cix_exec_dispatch(ctx, mf_task_geglu, ctx);
            mf_quant_q8(ctx->mf_act, FF, ctx->mf_xq, ctx->mf_xs);
            {
                MfGemvTaskArg ga = { ctx, ctx->mf_L[l].dn_wq, ctx->mf_L[l].dn_ws, ctx->mf_xq, ctx->mf_xs, H, FF, ctx->mf_ydn };
                cix_exec_dispatch(ctx, mf_task_gemv, &ga);
            }
            {
                float tmp[512];
                mf_rms_norm(ctx->mf_ydn, ctx->mf_L[l].wv_ffw, H, eps, tmp);
                float sc = ctx->mf_L[l].wv_ffw[H];
                for (int i = 0; i < H; i++) ctx->mf_x[i] = (ctx->mf_x1[i] + tmp[i]) * sc;
            }
        }

        // Final norm -> hn
        {
            float hn[512];
            mf_rms_norm(ctx->mf_x, ctx->mf_w_out, H, eps, hn);
            mf_quant_q8(hn, H, ctx->mtp_xq, ctx->mtp_xs);
            if (ctx->mtp_q4) mf_quant_q8_g64(hn, H, ctx->mtp_xq4, ctx->mtp_xs4, ctx->mtp_xoff4);
        }

        // post: [H_out, H] -> h_next
        {
            MfGemvTaskArg ga = { ctx, ctx->mf_post_wq, ctx->mf_post_ws, ctx->mtp_xq, ctx->mtp_xs, H_out, H, ctx->mf_h_next };
            cix_exec_dispatch(ctx, mf_task_gemv, &ga);
        }
        double th0 = now_s();
        ctx->mf_body_ms += (th0 - ts0) * 1e3;

        // 2-tier lossless Q8 head: Tier 1 Hot -> exact Tier 2 Cold fallback!
        int hot_n = (ctx->mtp_hot_N > 0 && ctx->mtp_hot_N < ctx->mtp_vocab) ? ctx->mtp_hot_N : ctx->mtp_vocab;
        {
            CixMtpHeadArg ha = { ctx, 0, hot_n };
            cix_exec_dispatch(ctx, cix_task_mtp_head, &ha);
        }
        float gmax = -3.4e38f; int32_t gid = 0;
        for (int t = 0; t < nt; t++) {
            if (ctx->ws[t].mtp_max > gmax) { gmax = ctx->ws[t].mtp_max; gid = ctx->ws[t].mtp_id; }
        }
        double gsum = 0.0;
        for (int t = 0; t < nt; t++) {
            float d = ctx->ws[t].mtp_max - gmax;
            if (d > -20.0f) gsum += ctx->ws[t].mtp_sum * (double)expf(d);
        }
        float prob = (gsum > 0.0) ? (float)(1.0 / gsum) : 1.0f;
        ctx->mtp_t2_total++;
        if (hot_n < ctx->mtp_vocab && prob < ctx->mtp_t2_thresh) {
            ctx->mtp_t2_scans++;
            float t1_max = gmax; int32_t t1_id = gid; double t1_sum = gsum;
            CixMtpHeadArg ha2 = { ctx, hot_n, ctx->mtp_vocab - hot_n };
            cix_exec_dispatch(ctx, cix_task_mtp_head, &ha2);
            gmax = t1_max; gid = t1_id;
            for (int t = 0; t < nt; t++) {
                if (ctx->ws[t].mtp_max > gmax) { gmax = ctx->ws[t].mtp_max; gid = ctx->ws[t].mtp_id; }
            }
            gsum = 0.0;
            {
                float d = t1_max - gmax;
                if (d > -20.0f) gsum += t1_sum * (double)expf(d);
            }
            for (int t = 0; t < nt; t++) {
                float d = ctx->ws[t].mtp_max - gmax;
                if (d > -20.0f) gsum += ctx->ws[t].mtp_sum * (double)expf(d);
            }
            prob = (gsum > 0.0) ? (float)(1.0 / gsum) : 1.0f;
        }
        ctx->mf_head_ms += (now_s() - th0) * 1e3;
        int32_t real_id = ctx->mtp_vocab_ids ? ctx->mtp_vocab_ids[gid] : gid;
        ctx->mf_out_toks[step]  = real_id;
        ctx->mf_out_probs[step] = prob;
        ctx->mf_n_out = step + 1;
        ctx->mf_cur_tok = real_id;
        memcpy(ctx->mf_h_cur, ctx->mf_h_next, (size_t)H_out * 4);
        if (prob < ctx->mf_tau) break;
    }
}

static void tripi_dflash2_free_ctx(TriPiCixCtx *ctx);
static void tripi_zaya_draft_free_ctx(TriPiCixCtx *ctx);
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
// Async Driver (for NPU-overlapped head_launch & chain_arm) + A520 Helpers
// =========================================================================
static void cix_task_head(int tid, int nt, void *arg) {
    TriPiCixCtx *ctx = (TriPiCixCtx *)arg;
    ctx->ws[tid].tid = tid;
    worker_run_head(ctx, &ctx->ws[tid], nt, 0);
}

static void driver_run_head(TriPiCixCtx *ctx) {
    cix_exec_dispatch(ctx, cix_task_head, ctx);
    ctx->cpu_head_last_ms = (now_s() - ctx->cpu_head_t0) * 1e3;
}

static void *cix_async_driver_fn(void *arg) {
    TriPiCixCtx *ctx = (TriPiCixCtx *)arg;
    int cid = ctx->cpu_ids[0];
    if (cid >= 0 && cid < CPU_SETSIZE) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cid, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
    int last = 0;
    while (1) {
        int cur;
        while ((cur = __atomic_load_n(&ctx->async_gen, __ATOMIC_ACQUIRE)) == last) {
            syscall(SYS_futex, &ctx->async_gen, FUTEX_WAIT_PRIVATE, last, NULL, NULL, 0);
        }
        last = cur;
        int jt = __atomic_load_n(&ctx->async_job, __ATOMIC_ACQUIRE);
        if (jt == ASYNC_JOB_STOP) return NULL;
        else if (jt == ASYNC_JOB_HEAD)  driver_run_head(ctx);
        else if (jt == ASYNC_JOB_CHAIN) driver_run_chain(ctx);

        __atomic_store_n(&ctx->async_done, 1, __ATOMIC_RELEASE);
        syscall(SYS_futex, &ctx->async_done, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
    }
}

static void dispatch_async(TriPiCixCtx *ctx, int job) {
    if (!ctx->async_ready) {
        TriPiExecAffGuard aff_guard;
        cix_caller_pin_enter(ctx, &aff_guard);
        if (job == ASYNC_JOB_HEAD)       driver_run_head(ctx);
        else if (job == ASYNC_JOB_CHAIN) driver_run_chain(ctx);
        cix_caller_pin_leave(&aff_guard);
        __atomic_store_n(&ctx->async_done, 1, __ATOMIC_RELEASE);
        return;
    }
    __atomic_store_n(&ctx->async_job, job, __ATOMIC_RELAXED);
    __atomic_store_n(&ctx->async_done, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&ctx->async_gen, 1, __ATOMIC_RELEASE);
    syscall(SYS_futex, &ctx->async_gen, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
}

static void wait_async(TriPiCixCtx *ctx) {
    while (__atomic_load_n(&ctx->async_done, __ATOMIC_ACQUIRE) == 0) {
        syscall(SYS_futex, &ctx->async_done, FUTEX_WAIT_PRIVATE, 0, NULL, NULL, 0);
    }
}

static void *prep_a520_worker_fn(void *arg) {
    PrepA520Arg *pa = (PrepA520Arg *)arg;
    TriPiCixCtx *ctx = pa->ctx;
    int cid = pa->cpu_id;
    if (cid >= 0 && cid < CPU_SETSIZE) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cid, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
    int last_ep = 0;
    while (1) {
        int ep;
        while ((ep = __atomic_load_n(&ctx->prep_a520_epoch, __ATOMIC_ACQUIRE)) == last_ep) {
            syscall(SYS_futex, &ctx->prep_a520_epoch, FUTEX_WAIT_PRIVATE, last_ep, NULL, NULL, 0);
        }
        if (ep < 0) return NULL;
        last_ep = ep;
        int last_pg = 0;
        while (1) {
            int pg;
            while ((pg = __atomic_load_n(&ctx->prep_a520_gen, __ATOMIC_ACQUIRE)) == last_pg) {}
            last_pg = pg;
            int s = ctx->prep_a520_step;
            if (s < 0) break;
            const TriPiChainStep *st = &ctx->chain_steps[s];
            int K = st->K, nb = K / 32, nrb = st->M / 12, n_g128 = K / 128;
            while (1) {
                int g = __atomic_fetch_add(&ctx->chain_prep_next_g, 1, __ATOMIC_RELAXED);
                if (g >= n_g128) break;
                chain_prep_a_g128_one(ctx, st, g, nrb, n_g128, K, nb);
            }
            __atomic_fetch_add(&ctx->prep_a520_done, 1, __ATOMIC_RELEASE);
        }
        __atomic_fetch_add(&ctx->prep_a520_exited, 1, __ATOMIC_RELEASE);
    }
}

static void *a520_worker_fn(void *arg) {
    WorkerState *w = (WorkerState *)arg;
    TriPiCixCtx *ctx = w->owner;
    if (w->cpu_id >= 0 && w->cpu_id < CPU_SETSIZE) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(w->cpu_id, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }

    int last = 0;
    while (1) {
        int cur;
        while ((cur = __atomic_load_n(&ctx->a520_gen, __ATOMIC_ACQUIRE)) == last) {
            syscall(SYS_futex, &ctx->a520_gen, FUTEX_WAIT_PRIVATE, last, NULL, NULL, 0);
        }
        last = cur;
        int jt = __atomic_load_n(&ctx->a520_job, __ATOMIC_ACQUIRE);
        if (jt == A520_JOB_STOP) return NULL;
        else if (jt == A520_JOB_HEAD) worker_run_head(ctx, w, ctx->nt_a520, 1);

        int done = __atomic_add_fetch(&ctx->a520_done, 1, __ATOMIC_RELEASE);
        if (done == ctx->nt_a520) {
            syscall(SYS_futex, &ctx->a520_done, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        }
    }
}

static void dispatch_a520(TriPiCixCtx *ctx, int job_type) {
    if (!ctx || ctx->nt_a520 <= 0) return;
    __atomic_store_n(&ctx->a520_job, job_type, __ATOMIC_RELAXED);
    __atomic_store_n(&ctx->a520_done, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&ctx->a520_gen, 1, __ATOMIC_RELEASE);
    syscall(SYS_futex, &ctx->a520_gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}

static void wait_a520(TriPiCixCtx *ctx) {
    if (!ctx || ctx->nt_a520 <= 0) return;
    int cur;
    while ((cur = __atomic_load_n(&ctx->a520_done, __ATOMIC_ACQUIRE)) < ctx->nt_a520) {
        syscall(SYS_futex, &ctx->a520_done, FUTEX_WAIT_PRIVATE, cur, NULL, NULL, 0);
    }
}

typedef struct {
    const TriPiCixCtx *ctx;
    const int8_t   *wq;
    const uint16_t *ws;
    const float    *scol;
    const float    *hdiag;
    uint8_t        *dst;
    int             N, K, use_gsq;
} CixPackQ4Arg;

static void cix_task_pack_q4(int tid, int nt, void *arg) {
    const CixPackQ4Arg *a = (const CixPackQ4Arg *)arg;
    int n_q = a->N / 4;
    int q0 = (nt <= 1) ? 0 : (int)(n_q * a->ctx->w_pref[tid] + 0.5);
    int q1 = (nt <= 1) ? n_q : (int)(n_q * a->ctx->w_pref[tid + 1] + 0.5);
    if (q0 < q1) pack_q4_g128_from_q8_range(a->wq, a->ws, a->scol, a->hdiag, q0, q1, a->K, a->dst, a->use_gsq);
}

static void pack_q4_g128_from_q8_ctx(TriPiCixCtx *ctx,
                                     const int8_t *wq_src, const uint16_t *ws_src,
                                     const float *s_col, const float *h_diag,
                                     int N, int K, uint8_t *dst, int use_gsq) {
    if (N >= 256 && ctx) {
        pthread_mutex_lock(&ctx->pool_mu);
        if (ctx->pool_ready) {
            CixPackQ4Arg pa = { ctx, wq_src, ws_src, s_col, h_diag, dst, N, K, use_gsq };
            TriPiExecAffGuard aff_guard;
            cix_caller_pin_enter(ctx, &aff_guard);
            cix_exec_dispatch(ctx, cix_task_pack_q4, &pa);
            cix_caller_pin_leave(&aff_guard);
            pthread_mutex_unlock(&ctx->pool_mu);
            return;
        }
        pthread_mutex_unlock(&ctx->pool_mu);
    }
    pack_q4_g128_from_q8_range(wq_src, ws_src, s_col, h_diag, 0, N / 4, K, dst, use_gsq);
}

static void pack_q4_g128_from_q8_impl(const int8_t *wq_src, const uint16_t *ws_src,
                                      const float *s_col, const float *h_diag,
                                      int N, int K, uint8_t *dst, int use_gsq) {
    pack_q4_g128_from_q8_ctx(cix_default_ctx_peek(), wq_src, ws_src, s_col, h_diag, N, K, dst, use_gsq);
}

typedef struct {
    TriPiCixCtx   *ctx;
    const uint8_t *emb;
    const float   *hn;
    float         *out;
    int            V, H, fmt; /* 0=Q8_0, 1=Q4_K, 2=Q6_K */
    int            tk_k;
    float          tk_rp;
    const int32_t *tk_rec;
    int            tk_n_rec;
} CixLogitsTopkArg;

static void cix_task_logits_fp32(int tid, int nt, void *arg) {
    const CixLogitsTopkArg *a = (const CixLogitsTopkArg *)arg;
    int r0 = (nt <= 1) ? 0 : (int)(a->V * a->ctx->w_pref[tid] + 0.5);
    int r1 = (tid == nt - 1) ? a->V : (int)(a->V * a->ctx->w_pref[tid + 1] + 0.5);
    if (r0 >= r1) return;
    if (a->fmt == 0)      q8_0_fp32_logits_range(a->emb, a->hn, r0, r1, a->H, a->out);
    else if (a->fmt == 1) q4_k_fp32_logits_range(a->emb, a->hn, r0, r1, a->H, a->out);
    else                  q6_k_fp32_logits_range(a->emb, a->hn, r0, r1, a->H, a->out);
}

static void cix_task_topk_fp32(int tid, int nt, void *arg) {
    const CixLogitsTopkArg *a = (const CixLogitsTopkArg *)arg;
    int r0 = (nt <= 1) ? 0 : (int)(a->V * a->ctx->w_pref[tid] + 0.5);
    int r1 = (tid == nt - 1) ? a->V : (int)(a->V * a->ctx->w_pref[tid + 1] + 0.5);
    WorkerState *w = &a->ctx->ws[tid];
    if (r0 >= r1) {
        w->tk_n = 0;
        return;
    }
    if (a->fmt == 0) {
        w->tk_n = q8_0_fp32_topk_range(a->emb, a->hn, r0, r1, a->H, a->tk_k, a->tk_rp, a->tk_rec, a->tk_n_rec, w->tk_heap);
    } else if (a->fmt == 1) {
        w->tk_n = q4_k_fp32_topk_range(a->emb, a->hn, r0, r1, a->H, a->tk_k, a->tk_rp, a->tk_rec, a->tk_n_rec, w->tk_heap);
    } else {
        w->tk_n = q6_k_fp32_topk_range(a->emb, a->hn, r0, r1, a->H, a->tk_k, a->tk_rp, a->tk_rec, a->tk_n_rec, w->tk_heap);
    }
}

static void cix_fp32_logits_common(TriPiCixCtx *ctx, const uint8_t *emb, const float *hn,
                                   int V, int H, float *out_logits, int fmt) {
    int align_mask = (fmt == 0) ? 31 : 255;
    if (!emb || !hn || !out_logits || V <= 0 || H <= 0 || (H & align_mask) != 0) return;
    if (V >= 256 && ctx) {
        pthread_mutex_lock(&ctx->pool_mu);
        if (ctx->pool_ready) {
            CixLogitsTopkArg la = { ctx, emb, hn, out_logits, V, H, fmt, 0, 1.0f, NULL, 0 };
            TriPiExecAffGuard aff_guard;
            cix_caller_pin_enter(ctx, &aff_guard);
            cix_exec_dispatch(ctx, cix_task_logits_fp32, &la);
            cix_caller_pin_leave(&aff_guard);
            pthread_mutex_unlock(&ctx->pool_mu);
            return;
        }
        pthread_mutex_unlock(&ctx->pool_mu);
    }
    if (fmt == 0)      q8_0_fp32_logits_range(emb, hn, 0, V, H, out_logits);
    else if (fmt == 1) q4_k_fp32_logits_range(emb, hn, 0, V, H, out_logits);
    else               q6_k_fp32_logits_range(emb, hn, 0, V, H, out_logits);
}

static int cix_fp32_topk_common(TriPiCixCtx *ctx, const uint8_t *emb, const float *hn,
                                int V, int H, int top_k, float repeat_penalty,
                                const int32_t *recent_ids, int n_recent,
                                int32_t *out_ids, float *out_vals, int fmt) {
    int align_mask = (fmt == 0) ? 31 : 255;
    if (!emb || !hn || !out_ids || !out_vals || V <= 0 || H <= 0 || (H & align_mask) != 0 ||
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

    if (V >= 256 && ctx) {
        pthread_mutex_lock(&ctx->pool_mu);
        if (ctx->pool_ready) {
            CixLogitsTopkArg ta = { ctx, emb, hn, NULL, V, H, fmt, k, rp, rec_sorted, n_rec };
            int nt = cix_exec_nt(ctx);
            TriPiExecAffGuard aff_guard;
            cix_caller_pin_enter(ctx, &aff_guard);
            cix_exec_dispatch(ctx, cix_task_topk_fp32, &ta);
            cix_caller_pin_leave(&aff_guard);

            CixTopkCand merged[MAX_THREADS * 256];
            int n_merged = 0;
            for (int t = 0; t < nt; t++) {
                int wn = ctx->ws[t].tk_n;
                if (wn > 0) {
                    memcpy(merged + n_merged, ctx->ws[t].tk_heap, (size_t)wn * sizeof(CixTopkCand));
                    n_merged += wn;
                }
            }
            pthread_mutex_unlock(&ctx->pool_mu);
            qsort(merged, (size_t)n_merged, sizeof(CixTopkCand), cix_cand_cmp_desc);
            int n_ret = (k < n_merged) ? k : n_merged;
            for (int i = 0; i < n_ret; i++) {
                out_ids[i]  = merged[i].id;
                out_vals[i] = merged[i].val;
            }
            return n_ret;
        }
        pthread_mutex_unlock(&ctx->pool_mu);
    }

    CixTopkCand heap[256];
    int n_got;
    if (fmt == 0)      n_got = q8_0_fp32_topk_range(emb, hn, 0, V, H, k, rp, rec_sorted, n_rec, heap);
    else if (fmt == 1) n_got = q4_k_fp32_topk_range(emb, hn, 0, V, H, k, rp, rec_sorted, n_rec, heap);
    else               n_got = q6_k_fp32_topk_range(emb, hn, 0, V, H, k, rp, rec_sorted, n_rec, heap);
    qsort(heap, (size_t)n_got, sizeof(CixTopkCand), cix_cand_cmp_desc);
    for (int i = 0; i < n_got; i++) {
        out_ids[i]  = heap[i].id;
        out_vals[i] = heap[i].val;
    }
    return n_got;
}

void tripi_cix_ctx_q8_0_fp32_logits(TriPiCixCtx *ctx, const uint8_t *emb_q8_0, const float *hn, int V, int H, float *out_logits) {
    cix_fp32_logits_common(ctx, emb_q8_0, hn, V, H, out_logits, 0);
}
void tripi_q8_0_fp32_logits(const uint8_t *emb_q8_0, const float *hn, int V, int H, float *out_logits) {
    cix_fp32_logits_common(cix_default_ctx_peek(), emb_q8_0, hn, V, H, out_logits, 0);
}
int tripi_cix_ctx_q8_0_fp32_topk(TriPiCixCtx *ctx, const uint8_t *emb_q8_0, const float *hn, int V, int H,
                                 int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                                 int32_t *out_ids, float *out_vals) {
    return cix_fp32_topk_common(ctx, emb_q8_0, hn, V, H, top_k, repeat_penalty, recent_ids, n_recent, out_ids, out_vals, 0);
}
int tripi_q8_0_fp32_topk(const uint8_t *emb_q8_0, const float *hn, int V, int H,
                         int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                         int32_t *out_ids, float *out_vals) {
    return cix_fp32_topk_common(cix_default_ctx_peek(), emb_q8_0, hn, V, H, top_k, repeat_penalty, recent_ids, n_recent, out_ids, out_vals, 0);
}

void tripi_cix_ctx_q4_k_fp32_logits(TriPiCixCtx *ctx, const uint8_t *emb_q4_k, const float *hn, int V, int H, float *out_logits) {
    cix_fp32_logits_common(ctx, emb_q4_k, hn, V, H, out_logits, 1);
}
void tripi_q4_k_fp32_logits(const uint8_t *emb_q4_k, const float *hn, int V, int H, float *out_logits) {
    cix_fp32_logits_common(cix_default_ctx_peek(), emb_q4_k, hn, V, H, out_logits, 1);
}
int tripi_cix_ctx_q4_k_fp32_topk(TriPiCixCtx *ctx, const uint8_t *emb_q4_k, const float *hn, int V, int H,
                                 int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                                 int32_t *out_ids, float *out_vals) {
    return cix_fp32_topk_common(ctx, emb_q4_k, hn, V, H, top_k, repeat_penalty, recent_ids, n_recent, out_ids, out_vals, 1);
}
int tripi_q4_k_fp32_topk(const uint8_t *emb_q4_k, const float *hn, int V, int H,
                         int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                         int32_t *out_ids, float *out_vals) {
    return cix_fp32_topk_common(cix_default_ctx_peek(), emb_q4_k, hn, V, H, top_k, repeat_penalty, recent_ids, n_recent, out_ids, out_vals, 1);
}

void tripi_cix_ctx_q6_k_fp32_logits(TriPiCixCtx *ctx, const uint8_t *emb_q6_k, const float *hn, int V, int H, float *out_logits) {
    cix_fp32_logits_common(ctx, emb_q6_k, hn, V, H, out_logits, 2);
}
void tripi_q6_k_fp32_logits(const uint8_t *emb_q6_k, const float *hn, int V, int H, float *out_logits) {
    cix_fp32_logits_common(cix_default_ctx_peek(), emb_q6_k, hn, V, H, out_logits, 2);
}
int tripi_cix_ctx_q6_k_fp32_topk(TriPiCixCtx *ctx, const uint8_t *emb_q6_k, const float *hn, int V, int H,
                                 int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                                 int32_t *out_ids, float *out_vals) {
    return cix_fp32_topk_common(ctx, emb_q6_k, hn, V, H, top_k, repeat_penalty, recent_ids, n_recent, out_ids, out_vals, 2);
}
int tripi_q6_k_fp32_topk(const uint8_t *emb_q6_k, const float *hn, int V, int H,
                         int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                         int32_t *out_ids, float *out_vals) {
    return cix_fp32_topk_common(cix_default_ctx_peek(), emb_q6_k, hn, V, H, top_k, repeat_penalty, recent_ids, n_recent, out_ids, out_vals, 2);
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

static int tripi_cix_ctx_init_pool_locked(TriPiCixCtx *ctx, int n_threads, const int *cpu_ids) {
    if (!ctx) return -1;
    if (ctx->pool_ready) return 0;

    ctx->async_gen = 0;
    ctx->async_job = ASYNC_JOB_NONE;
    ctx->async_done = 1;
    ctx->async_ready = 0;
    ctx->a520_gen = 0;
    ctx->a520_job = A520_JOB_NONE;
    ctx->a520_done = 0;
    ctx->nt_a520 = 0;
    ctx->prep_a520_ready = 0;
    ctx->dn_blks_skipped = 0;
    ctx->dn_blks_total = 0;
    ctx->head_a520_quads = 0;
    ctx->head_a720_quads = 0;

    static const int legacy_cpus[7] = { 9, 10, 11, 5, 6, 7, 8 };
    static const int legacy_extra[5] = { 0, 1, 2, 3, 4 };
    const int n_def = (int)(sizeof(legacy_cpus) / sizeof(legacy_cpus[0]));
    const int n_extra = (int)(sizeof(legacy_extra) / sizeof(legacy_extra[0]));
    const TriPiCpuTopo *topo = tripi_cpu_topo();
    const int *def_cpus = topo->valid ? topo->workers : legacy_cpus;
    if (n_threads <= 0) n_threads = 7;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    ctx->nt = n_threads;

    int created_a520 = 0;
    int created_prep = 0;

    ctx->chain_xq_i8mm  = aligned_alloc(64, 24 * (MAX_K_CHAIN / 32) * 64);
    ctx->chain_xs       = aligned_alloc(64, 48 * (MAX_K_CHAIN / 32) * 4);
    ctx->chain_xs_vec   = aligned_alloc(64, 24 * (MAX_K_CHAIN / 32) * 16);
    ctx->chain_xs_us    = aligned_alloc(64, 24 * (MAX_K_CHAIN / 32) * 16);
    ctx->chain_xsum_us  = aligned_alloc(64, 24 * (MAX_K_CHAIN / 32) * 16);
    ctx->chain_blk_skip = aligned_alloc(64, (MAX_K_CHAIN / 64 + 63) & ~63ULL);
    if (!ctx->chain_xq_i8mm || !ctx->chain_xs || !ctx->chain_xs_vec ||
        !ctx->chain_xs_us || !ctx->chain_xsum_us || !ctx->chain_blk_skip) {
        fprintf(stderr, "[tripi_cix] tripi_init_pool: aligned_alloc failed\n");
        goto fail;
    }
    const char *sp_env = getenv("TRIPI_DN_SPARSE_THRESH");
    ctx->dn_sparse_thresh = sp_env ? (float)atof(sp_env) : 0.0f;
    const char *qbs = getenv("TRIPI_QBLK_SMALL");
    const char *qbl = getenv("TRIPI_QBLK_LARGE");
    ctx->qblk_small = qbs ? atoi(qbs) : 32;
    ctx->qblk_large = qbl ? atoi(qbl) : 8;
    const char *f48 = getenv("TRIPI_M48_FUSED8");
    const char *f12 = getenv("TRIPI_M12_FUSED8");
    ctx->m48_fused8 = f48 ? atoi(f48) : 1;
    ctx->m12_fused8 = f12 ? atoi(f12) : 1;
    const char *fp = getenv("TRIPI_FAST_PREP");
    ctx->fast_prep = fp ? atoi(fp) : 1;
    const char *q32f = getenv("TRIPI_Q4G32_FUSED8");
    ctx->q4g32_fused8 = q32f ? atoi(q32f) : 1;
    const char *ap = getenv("TRIPI_A520_PREP");
    ctx->a520_prep_mode = ap ? atoi(ap) : 1;

    // Compute clock-weighted prefix sums so heterogeneous Cortex-A720 clusters finish simultaneously!
    double tot_w = 0.0, cw[MAX_THREADS];
    for (int i = 0; i < ctx->nt; i++) {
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
        ctx->cpu_ids[i]   = cid;
        ctx->ws[i].owner  = ctx;
        ctx->ws[i].tid    = i;
        ctx->ws[i].cpu_id = cid;
        cw[i] = read_cpu_max_mhz(cid);
        if (cw[i] <= 0.0) cw[i] = 1000.0;
        tot_w += cw[i];
    }
    ctx->w_pref[0] = 0.0;
    double acc = 0.0;
    for (int i = 0; i < ctx->nt; i++) {
        acc += cw[i];
        ctx->w_pref[i + 1] = acc / tot_w;
    }
    ctx->w_pref[ctx->nt] = 1.0;
    for (int gb = 0; gb < 4; gb++) {
        for (int i = 0; i <= ctx->nt; i++) ctx->w_pref_m[gb][i] = ctx->w_pref[i];
    }
    // C3: Measured equal-finish per-geometry worker weights on boosted CIX P1 7x A720 {9,10,11,5,6,7,8}
    const char *mw_env = getenv("TRIPI_MEASURED_WEIGHTS");
    if ((!mw_env || atoi(mw_env) != 0) && ctx->nt == 7 && cw[0] > 2100.0 && (!topo->valid || topo->dt_layout)) {
        int is_def7 = 1;
        for (int i = 0; i < 7; i++) {
            if (ctx->ws[i].cpu_id != def_cpus[i]) { is_def7 = 0; break; }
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
                ctx->w_pref_m[gb][0] = 0.0;
                for (int i = 0; i < 7; i++) {
                    a_w += measured_w[gb][i];
                    ctx->w_pref_m[gb][i + 1] = a_w / s_w;
                }
                ctx->w_pref_m[gb][7] = 1.0;
            }
        }
    }

    // Create shared TriPiExecutor (spawns nt - 1 workers on cpu_ids[1..nt-1]; slice 0 runs on caller / async_driver)
    {
        TriPiExecutorConfig ecfg = {
            .n_threads  = ctx->nt,
            .cpu_ids    = ctx->cpu_ids,
            .weights    = cw,
            .pin_caller = false,
            .spin_limit = 400000u,
        };
        ctx->exec = tripi_executor_create(&ecfg);
        if (!ctx->exec) {
            fprintf(stderr, "[tripi_cix] tripi_executor_create(%d) failed\n", ctx->nt);
            goto fail;
        }
    }

    // Single persistent async driver thread pinned to cpu_ids[0] for NPU-overlapped head_launch & chain_arm
    if (pthread_create(&ctx->async_thread, NULL, cix_async_driver_fn, ctx) != 0) {
        fprintf(stderr, "[tripi_cix] pthread_create(async_driver) failed\n");
        goto fail;
    }
    ctx->async_ready = 1;

    const char *a520_env = getenv("TRIPI_A520_HEAD");
    ctx->a520_head_mode = a520_env ? atoi(a520_env) : 0;
    int a520_cpus[4] = { 1, 2, 3, 4 };
    if (topo->valid && topo->n_little > 0) {
        for (int i = 0; i < 4; i++) a520_cpus[i] = topo->little[i < topo->n_little ? i : topo->n_little - 1];
    }
    if (ctx->a520_head_mode == 1) {
        ctx->nt_a520 = 4;
        for (int i = 0; i < ctx->nt_a520; i++) {
            ctx->ws_a520[i].owner  = ctx;
            ctx->ws_a520[i].tid    = i;
            ctx->ws_a520[i].cpu_id = a520_cpus[i];
            if (pthread_create(&ctx->a520_threads[i], NULL, a520_worker_fn, &ctx->ws_a520[i]) != 0) {
                fprintf(stderr, "[tripi_cix] pthread_create(a520_worker %d/%d) failed\n", i, ctx->nt_a520);
                goto fail;
            }
            created_a520++;
        }
    }
    if (ctx->a520_prep_mode == 2) {
        int pcpus[3] = { 2, 3, 4 };
        if (topo->valid && topo->n_little > 0) {
            for (int i = 0; i < 3; i++) pcpus[i] = topo->little[(i + 1) < topo->n_little ? i + 1 : topo->n_little - 1];
        }
        ctx->prep_a520_epoch = 0;
        for (int i = 0; i < 3; i++) {
            ctx->prep_a520_args[i].ctx    = ctx;
            ctx->prep_a520_args[i].cpu_id = pcpus[i];
            if (pthread_create(&ctx->prep_a520_threads[i], NULL, prep_a520_worker_fn, &ctx->prep_a520_args[i]) != 0) {
                fprintf(stderr, "[tripi_cix] pthread_create(prep_a520_worker %d/3) failed\n", i);
                goto fail;
            }
            created_prep++;
        }
        ctx->prep_a520_ready = 1;
    }
    ctx->pool_ready = 1;
    return 0;

fail:
    if (created_prep > 0) {
        __atomic_store_n(&ctx->prep_a520_epoch, -1, __ATOMIC_RELEASE);
        syscall(SYS_futex, &ctx->prep_a520_epoch, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        for (int i = 0; i < created_prep; i++) pthread_join(ctx->prep_a520_threads[i], NULL);
        ctx->prep_a520_ready = 0;
        ctx->prep_a520_epoch = 0;
    }
    if (created_a520 > 0) {
        ctx->nt_a520 = created_a520;
        dispatch_a520(ctx, A520_JOB_STOP);
        for (int i = 0; i < created_a520; i++) pthread_join(ctx->a520_threads[i], NULL);
    }
    ctx->nt_a520 = 0;
    if (ctx->async_ready) {
        dispatch_async(ctx, ASYNC_JOB_STOP);
        pthread_join(ctx->async_thread, NULL);
        ctx->async_ready = 0;
    }
    if (ctx->exec) {
        cix_exec_destroy_preserve_aff(ctx);
    }
    free(ctx->chain_xq_i8mm);  ctx->chain_xq_i8mm  = NULL;
    free(ctx->chain_xs);       ctx->chain_xs       = NULL;
    free(ctx->chain_xs_vec);   ctx->chain_xs_vec   = NULL;
    free(ctx->chain_xs_us);    ctx->chain_xs_us    = NULL;
    free(ctx->chain_xsum_us);  ctx->chain_xsum_us  = NULL;
    free(ctx->chain_blk_skip); ctx->chain_blk_skip = NULL;
    ctx->nt = 1;
    ctx->pool_ready = 0;
    ctx->async_gen = 0; ctx->async_job = ASYNC_JOB_NONE; ctx->async_done = 1;
    ctx->a520_gen = 0; ctx->a520_job = A520_JOB_NONE; ctx->a520_done = 0;
    return -1;
}

int tripi_cix_ctx_init_pool(TriPiCixCtx *ctx, int n_threads, const int *cpu_ids) {
    if (!ctx) return -1;
    pthread_mutex_lock(&ctx->pool_mu);
    int rc = tripi_cix_ctx_init_pool_locked(ctx, n_threads, cpu_ids);
    pthread_mutex_unlock(&ctx->pool_mu);
    return rc;
}

int tripi_init_pool(int n_threads, const int *cpu_ids) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    if (!ctx) return -1;
    return tripi_cix_ctx_init_pool(ctx, n_threads, cpu_ids);
}

void tripi_cix_ctx_set_worker_weights(TriPiCixCtx *ctx, int geo_bucket, const double *weights) {
    if (!ctx || !weights) return;
    pthread_mutex_lock(&ctx->pool_mu);
    if (!ctx->pool_ready) {
        pthread_mutex_unlock(&ctx->pool_mu);
        return;
    }
    double tot = 0.0;
    for (int i = 0; i < ctx->nt; i++) tot += (weights[i] > 1e-6 ? weights[i] : 1e-6);
    double pref[MAX_THREADS + 1];
    pref[0] = 0.0;
    double acc = 0.0;
    for (int i = 0; i < ctx->nt; i++) {
        acc += (weights[i] > 1e-6 ? weights[i] : 1e-6);
        pref[i + 1] = acc / tot;
    }
    pref[ctx->nt] = 1.0;
    if (geo_bucket < 0) {
        for (int i = 0; i <= ctx->nt; i++) ctx->w_pref[i] = pref[i];
        for (int gb = 0; gb < 4; gb++)
            for (int i = 0; i <= ctx->nt; i++) ctx->w_pref_m[gb][i] = pref[i];
    } else if (geo_bucket < 4) {
        for (int i = 0; i <= ctx->nt; i++) ctx->w_pref_m[geo_bucket][i] = pref[i];
    }
    pthread_mutex_unlock(&ctx->pool_mu);
}

void tripi_set_worker_weights(int geo_bucket, const double *weights) {
    tripi_cix_ctx_set_worker_weights(cix_default_ctx_peek(), geo_bucket, weights);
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

static void cix_free_gpu_head_resources(TriPiCixCtx *ctx) {
    if (!ctx) return;
    ctx->use_gpu = 0;
    if (__atomic_load_n(&ctx->gpu_head_faulted, __ATOMIC_ACQUIRE) ||
        (ctx->vk && tripi_vk_ctx_is_faulted(ctx->vk)) ||
        ((__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) & CIX_DEV_GPU_HEAD_BIT) != 0u)) {
        /* Preserve timeout quarantine: never free Vulkan resources that may still be live. */
        return;
    }
    if (ctx->vk_ready && ctx->vkh.dev) {
        tripi_vk_ctx_lock_queue(ctx->vk);
        for (int m = 1; m <= 12; m++) {
            if (ctx->cbs[m] != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(ctx->vkh.dev, ctx->vkh.cpool, 1, &ctx->cbs[m]);
                ctx->cbs[m] = VK_NULL_HANDLE;
            }
        }
        tripi_vk_ctx_unlock_queue(ctx->vk);
        if (ctx->fence != VK_NULL_HANDLE) {
            vkDestroyFence(ctx->vkh.dev, ctx->fence, NULL);
            ctx->fence = VK_NULL_HANDLE;
        }
        VPipe *ps[5] = { &ctx->pipe_m1, &ctx->pipe_m4, &ctx->pipe_m8, &ctx->pipe_red, &ctx->pipe_hnop };
        for (int i = 0; i < 5; i++) free_vpipe(ctx, ps[i]);
        VBuf *bs[9] = { &ctx->b_wq, &ctx->b_ws, &ctx->b_xq, &ctx->b_xs, &ctx->b_omax, &ctx->b_oid, &ctx->b_fmax, &ctx->b_fid, &ctx->b_hflag };
        for (int i = 0; i < 9; i++) free_vbuf(ctx, bs[i]);
    }
}

static void cix_free_cpu_head_buffers(TriPiCixCtx *ctx) {
    if (!ctx) return;
    if (!ctx->cpu_head_borrowed) {
        free(ctx->cpu_head_wq_flat);
        free(ctx->cpu_head_w4);
        free(ctx->cpu_head_ws);
    }
    ctx->cpu_head_wq_flat = NULL;
    ctx->cpu_head_w4      = NULL;
    ctx->cpu_head_ws      = NULL;
    free(ctx->cpu_head_xq_flat); ctx->cpu_head_xq_flat = NULL;
    free(ctx->cpu_head_xq_i8mm); ctx->cpu_head_xq_i8mm = NULL;
    free(ctx->cpu_head_xs);      ctx->cpu_head_xs      = NULL;
    free(ctx->cpu_head_xs_vec);  ctx->cpu_head_xs_vec  = NULL;
    free(ctx->cpu_head_xs_us);   ctx->cpu_head_xs_us   = NULL;
    free(ctx->cpu_head_xsum_us); ctx->cpu_head_xsum_us = NULL;
    ctx->use_cpu_head = 0;
    ctx->cpu_head_borrowed = 0;
    ctx->cpu_buf_off = 0;
    ctx->cpu_buf_N   = 0;
}

static inline size_t cix_align64(size_t n) {
    if (n == 0u) return 64u;
    return (n + 63u) & ~(size_t)63u;
}

static int cix_alloc_cpu_head_scratch(TriPiCixCtx *ctx, int K) {
    ctx->cpu_head_xq_flat = aligned_alloc(64, cix_align64((size_t)12 * (size_t)K));
    ctx->cpu_head_xq_i8mm = aligned_alloc(64, cix_align64((size_t)6 * (size_t)ctx->head_nb * 64u));
    ctx->cpu_head_xs      = aligned_alloc(64, cix_align64((size_t)12 * (size_t)ctx->head_nb * 4u));
    ctx->cpu_head_xs_vec  = aligned_alloc(64, cix_align64((size_t)6 * (size_t)ctx->head_nb * 16u));
    ctx->cpu_head_xs_us   = aligned_alloc(64, cix_align64((size_t)6 * (size_t)ctx->head_nb * 16u));
    ctx->cpu_head_xsum_us = aligned_alloc(64, cix_align64((size_t)6 * (size_t)ctx->head_nb * 16u));
    if (!ctx->cpu_head_xq_flat || !ctx->cpu_head_xq_i8mm || !ctx->cpu_head_xs ||
        !ctx->cpu_head_xs_vec || !ctx->cpu_head_xs_us || !ctx->cpu_head_xsum_us) {
        cix_free_cpu_head_buffers(ctx);
        return -1;
    }
    return 0;
}

static int init_gpu_head(TriPiCixCtx *ctx, const char *spv_dir, int K,
                         uint32_t gpu_buf_off, uint32_t gpu_buf_N, int is_q4,
                         const void *w0, const void *w1, const void *w2) {
    if (!ctx) return -1;
    if ((__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) & CIX_DEV_GPU_HEAD_BIT) ||
        __atomic_load_n(&ctx->gpu_head_faulted, __ATOMIC_ACQUIRE) ||
        (ctx->vk && tripi_vk_ctx_is_faulted(ctx->vk))) {
        fprintf(stderr, "[tripi_cix] refusing GPU head init: GPU is quarantined after prior timeout/fault\n");
        return -1;
    }
    char spv_buf[1024];
    spv_dir = tripi_resolve_spv_dir(spv_dir, spv_buf, sizeof(spv_buf));
    if (!spv_dir) return -1;

    if (ctx->use_gpu) {
        if (ctx->vk_ready && ctx->vkh.dev) {
            tripi_vk_ctx_lock_queue(ctx->vk);
            vkDeviceWaitIdle(ctx->vkh.dev);
            tripi_vk_ctx_unlock_queue(ctx->vk);
        }
        cix_free_gpu_head_resources(ctx);
    }

    ctx->use_gpu = 0;
    ctx->gpu_head_q4 = is_q4;
    ctx->gpu_buf_off = gpu_buf_off;
    ctx->gpu_buf_N   = gpu_buf_N;
    if (is_q4 == 2) {
        ctx->gpu_max_nsg = (gpu_buf_N + 31) / 32;
    } else {
        uint32_t max_wg = (gpu_buf_N + 127) / 128;
        ctx->gpu_max_nsg = max_wg * 8;
    }

    for (int m = 1; m <= 12; m++) ctx->cbs[m] = VK_NULL_HANDLE;
    if (is_q4 != 2) {
        for (int m = 9; m <= 12; m++) {
            if (ctx->splits[m].gpu_N > 0) {
                fprintf(stderr, "[tripi_cix] legacy GPU head (is_q4=%d) does not support M=%d (max M=8)\n", is_q4, m);
                return -1;
            }
        }
    }

    int rc = ensure_vk_init(ctx);
    if (rc != 0) return rc;

    TriPiVkError vk_err;
    if (is_q4 == 2) {
        int n_g128 = K / 128, n_g256 = K / 256;
        uint32_t n_quad = (gpu_buf_N + 3) & ~3u;
        if (mk_vbuf(ctx, (size_t)n_quad * (K / 2),         &ctx->b_wq,    &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)n_quad * n_g128 * 2,      &ctx->b_ws,    &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)12 * K,                   &ctx->b_xq,    &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)12 * n_g128 * 8,          &ctx->b_xs,    &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)12 * ctx->gpu_max_nsg * 4,&ctx->b_omax,  &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)12 * ctx->gpu_max_nsg * 4,&ctx->b_oid,   &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, 64,                               &ctx->b_fmax,  &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, 64,                               &ctx->b_fid,   &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, 64,                               &ctx->b_hflag, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] head Q4_g128 buffer alloc failed: %s\n", vk_err.msg);
            goto fail;
        }
        *(uint32_t *)ctx->b_hflag.map = 0;

        const uint8_t *w_packed = (const uint8_t *)w0;
        uint8_t  *wq_dst = (uint8_t  *)ctx->b_wq.map;
        uint16_t *ws_dst = (uint16_t *)ctx->b_ws.map;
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
        VBuf *gb[6] = { &ctx->b_wq, &ctx->b_ws, &ctx->b_xq, &ctx->b_xs, &ctx->b_omax, &ctx->b_oid };
        VBuf *rb[4] = { &ctx->b_omax, &ctx->b_oid, &ctx->b_fmax, &ctx->b_fid };
        VBuf *nb_a[1] = { &ctx->b_hflag };
        if (mk_vpipe(ctx, p8, 6, gb,   24, &ctx->pipe_m8,   &vk_err) != TRIPI_VK_OK ||
            mk_vpipe(ctx, pr, 4, rb,    8, &ctx->pipe_red,  &vk_err) != TRIPI_VK_OK ||
            mk_vpipe(ctx, pn, 1, nb_a,  4, &ctx->pipe_hnop, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] head Q4_g128 pipeline init failed: %s\n", vk_err.msg);
            goto fail;
        }

        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VkResult fvr = vkCreateFence(ctx->vkh.dev, &fci, NULL, &ctx->fence);
        if (fvr != VK_SUCCESS) {
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, fvr, "vkCreateFence(head_q4)", __LINE__);
            goto fail;
        }

        for (int m = 1; m <= 12; m++) {
            const TriPiHeadSplit *sp = &ctx->splits[m];
            if (sp->gpu_N == 0) continue;
            uint32_t slice_off = sp->gpu_row_off - gpu_buf_off;
            uint32_t n_sg = (sp->gpu_N + 31) / 32;

            VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = ctx->vkh.cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
            tripi_vk_ctx_lock_queue(ctx->vk);
            VkResult cbvr = vkAllocateCommandBuffers(ctx->vkh.dev, &ai, &ctx->cbs[m]);
            if (cbvr != VK_SUCCESS) {
                tripi_vk_ctx_unlock_queue(ctx->vk);
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkAllocateCommandBuffers(head_q4)", __LINE__);
                goto fail;
            }
            VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            cbvr = vkBeginCommandBuffer(ctx->cbs[m], &bi);
            if (cbvr != VK_SUCCESS) {
                vkFreeCommandBuffers(ctx->vkh.dev, ctx->vkh.cpool, 1, &ctx->cbs[m]);
                ctx->cbs[m] = VK_NULL_HANDLE;
                tripi_vk_ctx_unlock_queue(ctx->vk);
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkBeginCommandBuffer(head_q4)", __LINE__);
                goto fail;
            }

            vkCmdBindPipeline(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_m8.pipe);
            vkCmdBindDescriptorSets(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_m8.pl, 0, 1, &ctx->pipe_m8.ds, 0, NULL);
            uint32_t pc[6] = { n_quad, (uint32_t)K, sp->gpu_row_off, (uint32_t)m, slice_off, sp->gpu_N };
            vkCmdPushConstants(ctx->cbs[m], ctx->pipe_m8.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, pc);
            vkCmdDispatch(ctx->cbs[m], n_sg, (uint32_t)((m + 7) / 8), 1);

            VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
            vkCmdPipelineBarrier(ctx->cbs[m], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, NULL, 0, NULL);

            vkCmdBindPipeline(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_red.pipe);
            vkCmdBindDescriptorSets(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_red.pl, 0, 1, &ctx->pipe_red.ds, 0, NULL);
            uint32_t pcr[2] = { n_sg, (uint32_t)m };
            vkCmdPushConstants(ctx->cbs[m], ctx->pipe_red.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pcr);
            vkCmdDispatch(ctx->cbs[m], (uint32_t)m, 1, 1);

            VkMemoryBarrier mb2 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
            vkCmdPipelineBarrier(ctx->cbs[m], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb2, 0, NULL, 0, NULL);

            vkCmdBindPipeline(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_hnop.pipe);
            vkCmdBindDescriptorSets(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_hnop.pl, 0, 1, &ctx->pipe_hnop.ds, 0, NULL);
            uint32_t seq = 77u;
            vkCmdPushConstants(ctx->cbs[m], ctx->pipe_hnop.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &seq);
            vkCmdDispatch(ctx->cbs[m], 1, 1, 1);

            VkMemoryBarrier mb3 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
            vkCmdPipelineBarrier(ctx->cbs[m], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb3, 0, NULL, 0, NULL);
            cbvr = vkEndCommandBuffer(ctx->cbs[m]);
            if (cbvr != VK_SUCCESS) {
                vkFreeCommandBuffers(ctx->vkh.dev, ctx->vkh.cpool, 1, &ctx->cbs[m]);
                ctx->cbs[m] = VK_NULL_HANDLE;
                tripi_vk_ctx_unlock_queue(ctx->vk);
                cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkEndCommandBuffer(head_q4)", __LINE__);
                goto fail;
            }
            tripi_vk_ctx_unlock_queue(ctx->vk);
        }
        ctx->use_gpu = 1;
        return 0;
    }

    if (is_q4) {
        if (mk_vbuf(ctx, (size_t)gpu_buf_N * (K / 2),          &ctx->b_wq, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)gpu_buf_N * ctx->head_nb * 4, &ctx->b_ws, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)8 * K,                        &ctx->b_xq, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)8 * ctx->head_nb * 8,         &ctx->b_xs, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] head Q4 buffer alloc failed: %s\n", vk_err.msg);
            goto fail;
        }
        uint8_t *dwq = (uint8_t *)ctx->b_wq.map;
        uint16_t *dws = (uint16_t *)ctx->b_ws.map;
        const uint8_t *su = (const uint8_t *)w0;
        const uint16_t *sa = (const uint16_t *)w1;
        const uint16_t *sb = (const uint16_t *)w2;
        for (int b = 0; b < ctx->head_nb; b++) {
            uint8_t *dwq_b = dwq + (size_t)b * gpu_buf_N * 16;
            uint16_t *dws_b = dws + (size_t)b * gpu_buf_N * 2;
            for (uint32_t r = 0; r < gpu_buf_N; r++) {
                const uint8_t *ub = su + (size_t)r * K + b * 32;
                uint8_t *dst = dwq_b + (size_t)r * 16;
                for (int j = 0; j < 16; j++) dst[j] = (uint8_t)((ub[j] & 15) | ((ub[16 + j] & 15) << 4));
                dws_b[(size_t)r * 2 + 0] = sa[(size_t)r * ctx->head_nb + b];
                dws_b[(size_t)r * 2 + 1] = sb[(size_t)r * ctx->head_nb + b];
            }
        }
    } else {
        if (mk_vbuf(ctx, (size_t)gpu_buf_N * K,                &ctx->b_wq, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)gpu_buf_N * ctx->head_nb * 2, &ctx->b_ws, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)8 * K,                        &ctx->b_xq, &vk_err) != TRIPI_VK_OK ||
            mk_vbuf(ctx, (size_t)8 * ctx->head_nb * 4,         &ctx->b_xs, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] head Q8 buffer alloc failed: %s\n", vk_err.msg);
            goto fail;
        }
        int8_t *dwq = (int8_t *)ctx->b_wq.map;
        uint16_t *dws = (uint16_t *)ctx->b_ws.map;
        const int8_t *gpu_wq_src = (const int8_t *)w0;
        const uint16_t *gpu_ws_src = (const uint16_t *)w1;
        int n_v4 = K / 16;
        for (int v = 0; v < n_v4; v++) {
            int8_t *dv = dwq + (size_t)v * gpu_buf_N * 16;
            const int8_t *sv = gpu_wq_src + (size_t)v * 16;
            for (uint32_t r = 0; r < gpu_buf_N; r++) {
                memcpy(dv + (size_t)r * 16, sv + (size_t)r * K, 16);
            }
        }
        for (int b = 0; b < ctx->head_nb; b++) {
            uint16_t *db = dws + (size_t)b * gpu_buf_N;
            const uint16_t *sb = gpu_ws_src + b;
            for (uint32_t r = 0; r < gpu_buf_N; r++) {
                db[r] = sb[(size_t)r * ctx->head_nb];
            }
        }
    }
    if (mk_vbuf(ctx, (size_t)8 * ctx->gpu_max_nsg * 4, &ctx->b_omax, &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(ctx, (size_t)8 * ctx->gpu_max_nsg * 4, &ctx->b_oid,  &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(ctx, 64,                               &ctx->b_fmax, &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(ctx, 64,                               &ctx->b_fid,  &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] head output buffer alloc failed: %s\n", vk_err.msg);
        goto fail;
    }

    char p1[1280], p4[1280], p8[1280], pr[1280];
    const char *pfx = is_q4 ? "valhall_head_q4" : "valhall_head";
    snprintf(p1, sizeof(p1), "%s/%s_m1.spv", spv_dir, pfx);
    snprintf(p4, sizeof(p4), "%s/%s_m4.spv", spv_dir, pfx);
    snprintf(p8, sizeof(p8), "%s/%s_m8.spv", spv_dir, pfx);
    snprintf(pr, sizeof(pr), "%s/valhall_head_reduce.spv", spv_dir);
    VBuf *gb[6] = { &ctx->b_wq, &ctx->b_ws, &ctx->b_xq, &ctx->b_xs, &ctx->b_omax, &ctx->b_oid };
    VBuf *rb[4] = { &ctx->b_omax, &ctx->b_oid, &ctx->b_fmax, &ctx->b_fid };
    if (mk_vpipe(ctx, p1, 6, gb, 24, &ctx->pipe_m1,  &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(ctx, p4, 6, gb, 24, &ctx->pipe_m4,  &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(ctx, p8, 6, gb, 24, &ctx->pipe_m8,  &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(ctx, pr, 4, rb,  8, &ctx->pipe_red, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] head pipeline init failed: %s\n", vk_err.msg);
        goto fail;
    }

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkResult fvr = vkCreateFence(ctx->vkh.dev, &fci, NULL, &ctx->fence);
    if (fvr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, fvr, "vkCreateFence(head)", __LINE__);
        goto fail;
    }

    for (int m = 1; m <= 8; m++) {
        const TriPiHeadSplit *sp = &ctx->splits[m];
        if (sp->gpu_N == 0) continue;
        uint32_t slice_off = sp->gpu_row_off - gpu_buf_off;
        uint32_t wg = (sp->gpu_N + 127) / 128;
        uint32_t n_sg = wg * 8;

        VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = ctx->vkh.cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
        tripi_vk_ctx_lock_queue(ctx->vk);
        VkResult cbvr = vkAllocateCommandBuffers(ctx->vkh.dev, &ai, &ctx->cbs[m]);
        if (cbvr != VK_SUCCESS) {
            tripi_vk_ctx_unlock_queue(ctx->vk);
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkAllocateCommandBuffers(head)", __LINE__);
            goto fail;
        }
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        cbvr = vkBeginCommandBuffer(ctx->cbs[m], &bi);
        if (cbvr != VK_SUCCESS) {
            vkFreeCommandBuffers(ctx->vkh.dev, ctx->vkh.cpool, 1, &ctx->cbs[m]);
            ctx->cbs[m] = VK_NULL_HANDLE;
            tripi_vk_ctx_unlock_queue(ctx->vk);
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkBeginCommandBuffer(head)", __LINE__);
            goto fail;
        }

        VPipe *vp = (m == 1) ? &ctx->pipe_m1 : (m <= 4 ? &ctx->pipe_m4 : &ctx->pipe_m8);
        vkCmdBindPipeline(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, vp->pipe);
        vkCmdBindDescriptorSets(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, vp->pl, 0, 1, &vp->ds, 0, NULL);
        uint32_t pc[6] = { gpu_buf_N, (uint32_t)K, sp->gpu_row_off, (uint32_t)m, slice_off, sp->gpu_N };
        vkCmdPushConstants(ctx->cbs[m], vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, pc);
        vkCmdDispatch(ctx->cbs[m], wg, 1, 1);

        VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier(ctx->cbs[m], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);

        vkCmdBindPipeline(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_red.pipe);
        vkCmdBindDescriptorSets(ctx->cbs[m], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_red.pl, 0, 1, &ctx->pipe_red.ds, 0, NULL);
        uint32_t pcr[2] = { n_sg, (uint32_t)m };
        vkCmdPushConstants(ctx->cbs[m], ctx->pipe_red.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pcr);
        vkCmdDispatch(ctx->cbs[m], (uint32_t)m, 1, 1);
        cbvr = vkEndCommandBuffer(ctx->cbs[m]);
        if (cbvr != VK_SUCCESS) {
            vkFreeCommandBuffers(ctx->vkh.dev, ctx->vkh.cpool, 1, &ctx->cbs[m]);
            ctx->cbs[m] = VK_NULL_HANDLE;
            tripi_vk_ctx_unlock_queue(ctx->vk);
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkEndCommandBuffer(head)", __LINE__);
            goto fail;
        }
        tripi_vk_ctx_unlock_queue(ctx->vk);
    }
    ctx->use_gpu = 1;
    return 0;

fail:
    cix_free_gpu_head_resources(ctx);
    return -1;
}

int tripi_head_init_fmt(const char *spv_dir, int K,
                       uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                       const int8_t *gpu_wq_src, const uint16_t *gpu_ws_src,
                       uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                       const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                       const TriPiHeadSplit splits[13], int cpu_fmt) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    if (!ctx) return -1;
    if (!ctx->pool_ready && cpu_buf_N > 0 && tripi_cix_ctx_init_pool(ctx, 7, NULL) != 0) return -1;
    ctx->head_K = K;
    ctx->head_nb = K / 32;
    ctx->cpu_head_fmt = cpu_fmt;
    memcpy(ctx->splits, splits, 13 * sizeof(TriPiHeadSplit));

    if (gpu_buf_N > 0) {
        int rc = init_gpu_head(ctx, spv_dir, K, gpu_buf_off, gpu_buf_N, 0, gpu_wq_src, gpu_ws_src, NULL);
        if (rc != 0) return rc;
    }

    if (cpu_buf_N > 0) {
        cix_free_cpu_head_buffers(ctx);
        uint32_t n_quad = (cpu_buf_N + 3) & ~3u;
        if (cix_alloc_cpu_head_scratch(ctx, K) != 0) {
            if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
            return -1;
        }
        ctx->cpu_buf_off = cpu_buf_off;
        ctx->cpu_buf_N   = cpu_buf_N;

        if (cpu_fmt == 1 || cpu_fmt == 3) {
            int use_gsq = (cpu_fmt == 3);
            ctx->cpu_head_fmt = 1;
            ctx->cpu_head_w4 = aligned_alloc(64, cix_align64((size_t)(n_quad / 4) * (K / 256) * 528));
            if (!ctx->cpu_head_w4) {
                cix_free_cpu_head_buffers(ctx);
                if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
                return -1;
            }
            if (n_quad == cpu_buf_N) {
                pack_q4_g128_from_q8_ctx(ctx, cpu_wq_src, cpu_ws_src, NULL, NULL, (int)n_quad, K, ctx->cpu_head_w4, use_gsq);
            } else {
                int8_t *twq = aligned_alloc(64, cix_align64((size_t)n_quad * K));
                uint16_t *tws = aligned_alloc(64, cix_align64((size_t)n_quad * ctx->head_nb * 2));
                if (!twq || !tws) {
                    free(twq); free(tws);
                    cix_free_cpu_head_buffers(ctx);
                    if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
                    return -1;
                }
                memcpy(twq, cpu_wq_src, (size_t)cpu_buf_N * K);
                memcpy(tws, cpu_ws_src, (size_t)cpu_buf_N * ctx->head_nb * 2);
                memset(twq + (size_t)cpu_buf_N * K, 0, (size_t)(n_quad - cpu_buf_N) * K);
                memset(tws + (size_t)cpu_buf_N * ctx->head_nb, 0, (size_t)(n_quad - cpu_buf_N) * ctx->head_nb * 2);
                pack_q4_g128_from_q8_ctx(ctx, twq, tws, NULL, NULL, (int)n_quad, K, ctx->cpu_head_w4, use_gsq);
                free(twq); free(tws);
            }
        } else {
            ctx->cpu_head_wq_flat = aligned_alloc(64, cix_align64((size_t)n_quad * K));
            ctx->cpu_head_w4      = aligned_alloc(64, cix_align64((size_t)(n_quad / 4) * (ctx->head_nb / 2) * 272));
            ctx->cpu_head_ws      = aligned_alloc(64, cix_align64((size_t)n_quad * ctx->head_nb * 2));
            if (!ctx->cpu_head_wq_flat || !ctx->cpu_head_w4 || !ctx->cpu_head_ws) {
                cix_free_cpu_head_buffers(ctx);
                if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
                return -1;
            }
            memcpy(ctx->cpu_head_wq_flat, cpu_wq_src, (size_t)cpu_buf_N * K);
            memcpy(ctx->cpu_head_ws, cpu_ws_src, (size_t)cpu_buf_N * ctx->head_nb * 2);
            if (n_quad > cpu_buf_N) {
                memset(ctx->cpu_head_wq_flat + (size_t)cpu_buf_N * K, 0, (size_t)(n_quad - cpu_buf_N) * K);
                memset(ctx->cpu_head_ws + (size_t)cpu_buf_N * ctx->head_nb, 0, (size_t)(n_quad - cpu_buf_N) * ctx->head_nb * 2);
            }
            tripi_pack_i8mm4(ctx->cpu_head_wq_flat, (const uint16_t *)ctx->cpu_head_ws, (int)n_quad, K, ctx->cpu_head_w4);
        }
        ctx->use_cpu_head = 1;
    }
    return 0;
}

int tripi_head_init_q4_g32(const char *spv_dir, int K,
                          uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                          const uint8_t *gpu_u_src, const uint16_t *gpu_a_src, const uint16_t *gpu_b_src,
                          uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                          const uint8_t *cpu_u_src, const uint16_t *cpu_a_src, const uint16_t *cpu_b_src,
                          const TriPiHeadSplit splits[13]) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    if (!ctx) return -1;
    if (!ctx->pool_ready && cpu_buf_N > 0 && tripi_cix_ctx_init_pool(ctx, 7, NULL) != 0) return -1;
    ctx->head_K = K;
    ctx->head_nb = K / 32;
    ctx->cpu_head_fmt = 2;
    memcpy(ctx->splits, splits, 13 * sizeof(TriPiHeadSplit));
    if (gpu_buf_N > 0) {
        int rc = init_gpu_head(ctx, spv_dir, K, gpu_buf_off, gpu_buf_N, 1, gpu_u_src, gpu_a_src, gpu_b_src);
        if (rc != 0) return rc;
    }
    if (cpu_buf_N > 0) {
        cix_free_cpu_head_buffers(ctx);
        uint32_t n_quad = (cpu_buf_N + 3) & ~3u;
        if (cix_alloc_cpu_head_scratch(ctx, K) != 0) {
            if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
            return -1;
        }
        ctx->cpu_head_fmt = 2;
        ctx->cpu_buf_off = cpu_buf_off;
        ctx->cpu_buf_N   = cpu_buf_N;
        ctx->cpu_head_w4 = aligned_alloc(64, cix_align64((size_t)(n_quad / 4) * (K / 64) * 160));
        if (!ctx->cpu_head_w4) {
            cix_free_cpu_head_buffers(ctx);
            if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
            return -1;
        }
        if (n_quad == cpu_buf_N) {
            tripi_pack_q4_g32(cpu_u_src, cpu_a_src, cpu_b_src, (int)n_quad, K, ctx->cpu_head_w4);
        } else {
            uint8_t *tu = aligned_alloc(64, cix_align64((size_t)n_quad * K));
            uint16_t *ta = aligned_alloc(64, cix_align64((size_t)n_quad * ctx->head_nb * 2));
            uint16_t *tb = aligned_alloc(64, cix_align64((size_t)n_quad * ctx->head_nb * 2));
            if (!tu || !ta || !tb) {
                free(tu); free(ta); free(tb);
                cix_free_cpu_head_buffers(ctx);
                if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
                return -1;
            }
            memcpy(tu, cpu_u_src, (size_t)cpu_buf_N * K);
            memcpy(ta, cpu_a_src, (size_t)cpu_buf_N * ctx->head_nb * 2);
            memcpy(tb, cpu_b_src, (size_t)cpu_buf_N * ctx->head_nb * 2);
            memset(tu + (size_t)cpu_buf_N * K, 0, (size_t)(n_quad - cpu_buf_N) * K);
            memset(ta + (size_t)cpu_buf_N * ctx->head_nb, 0, (size_t)(n_quad - cpu_buf_N) * ctx->head_nb * 2);
            memset(tb + (size_t)cpu_buf_N * ctx->head_nb, 0, (size_t)(n_quad - cpu_buf_N) * ctx->head_nb * 2);
            tripi_pack_q4_g32(tu, ta, tb, (int)n_quad, K, ctx->cpu_head_w4);
            free(tu); free(ta); free(tb);
        }
        ctx->use_cpu_head = 1;
    }
    return 0;
}

int tripi_head_init_q4_hgsq(const char *spv_dir, int K,
                           uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                           const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                           const float *s_col, const float *h_diag,
                           const TriPiHeadSplit splits[13]) {
    (void)spv_dir;
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    if (!ctx) return -1;
    if (!ctx->pool_ready && cpu_buf_N > 0 && tripi_cix_ctx_init_pool(ctx, 7, NULL) != 0) return -1;
    ctx->head_K = K;
    ctx->head_nb = K / 32;
    ctx->cpu_head_fmt = 1;
    memcpy(ctx->splits, splits, 13 * sizeof(TriPiHeadSplit));
    if (cpu_buf_N > 0) {
        cix_free_cpu_head_buffers(ctx);
        uint32_t n_quad = (cpu_buf_N + 3) & ~3u;
        if (cix_alloc_cpu_head_scratch(ctx, K) != 0) return -1;
        ctx->cpu_buf_off = cpu_buf_off;
        ctx->cpu_buf_N   = cpu_buf_N;
        ctx->cpu_head_w4 = aligned_alloc(64, cix_align64((size_t)(n_quad / 4) * (K / 256) * 528));
        if (!ctx->cpu_head_w4) {
            cix_free_cpu_head_buffers(ctx);
            return -1;
        }
        pack_q4_g128_from_q8_ctx(ctx, cpu_wq_src, cpu_ws_src, s_col, h_diag, (int)n_quad, K, ctx->cpu_head_w4, 2);
        ctx->use_cpu_head = 1;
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
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    if (!ctx) return -1;
    if (!ctx->pool_ready && cpu_buf_N > 0 && tripi_cix_ctx_init_pool(ctx, 7, NULL) != 0) return -1;
    ctx->head_K = K;
    ctx->head_nb = K / 32;
    ctx->cpu_head_fmt = 1;
    memcpy(ctx->splits, splits, 13 * sizeof(TriPiHeadSplit));

    if (gpu_buf_N > 0) {
        uint32_t gn_quad = (gpu_buf_N + 3) & ~3u;
        uint8_t *tmp_w4 = aligned_alloc(64, cix_align64((size_t)(gn_quad / 4) * (K / 256) * 528));
        if (!tmp_w4) return -1;
        if (gn_quad == gpu_buf_N) {
            pack_q4_g128_from_q8_ctx(ctx, gpu_wq_src, gpu_ws_src, s_col, h_diag, (int)gn_quad, K, tmp_w4, gsq_mode);
        } else {
            int8_t *twq = aligned_alloc(64, cix_align64((size_t)gn_quad * K));
            uint16_t *tws = aligned_alloc(64, cix_align64((size_t)gn_quad * ctx->head_nb * 2));
            if (!twq || !tws) {
                free(twq); free(tws); free(tmp_w4);
                return -1;
            }
            memcpy(twq, gpu_wq_src, (size_t)gpu_buf_N * K);
            memcpy(tws, gpu_ws_src, (size_t)gpu_buf_N * ctx->head_nb * 2);
            memset(twq + (size_t)gpu_buf_N * K, 0, (size_t)(gn_quad - gpu_buf_N) * K);
            memset(tws + (size_t)gpu_buf_N * ctx->head_nb, 0, (size_t)(gn_quad - gpu_buf_N) * ctx->head_nb * 2);
            pack_q4_g128_from_q8_ctx(ctx, twq, tws, s_col, h_diag, (int)gn_quad, K, tmp_w4, gsq_mode);
            free(twq); free(tws);
        }
        int rc = init_gpu_head(ctx, spv_dir, K, gpu_buf_off, gpu_buf_N, 2, tmp_w4, NULL, NULL);
        free(tmp_w4);
        if (rc != 0) return rc;
    }

    if (cpu_buf_N > 0) {
        cix_free_cpu_head_buffers(ctx);
        uint32_t n_quad = (cpu_buf_N + 3) & ~3u;
        if (cix_alloc_cpu_head_scratch(ctx, K) != 0) {
            if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
            return -1;
        }
        ctx->cpu_buf_off = cpu_buf_off;
        ctx->cpu_buf_N   = cpu_buf_N;
        ctx->cpu_head_w4 = aligned_alloc(64, cix_align64((size_t)(n_quad / 4) * (K / 256) * 528));
        if (!ctx->cpu_head_w4) {
            cix_free_cpu_head_buffers(ctx);
            if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
            return -1;
        }
        if (n_quad == cpu_buf_N) {
            pack_q4_g128_from_q8_ctx(ctx, cpu_wq_src, cpu_ws_src, s_col, h_diag, (int)n_quad, K, ctx->cpu_head_w4, gsq_mode);
        } else {
            int8_t *twq = aligned_alloc(64, cix_align64((size_t)n_quad * K));
            uint16_t *tws = aligned_alloc(64, cix_align64((size_t)n_quad * ctx->head_nb * 2));
            if (!twq || !tws) {
                free(twq); free(tws);
                cix_free_cpu_head_buffers(ctx);
                if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
                return -1;
            }
            memcpy(twq, cpu_wq_src, (size_t)cpu_buf_N * K);
            memcpy(tws, cpu_ws_src, (size_t)cpu_buf_N * ctx->head_nb * 2);
            memset(twq + (size_t)cpu_buf_N * K, 0, (size_t)(n_quad - cpu_buf_N) * K);
            memset(tws + (size_t)cpu_buf_N * ctx->head_nb, 0, (size_t)(n_quad - cpu_buf_N) * ctx->head_nb * 2);
            pack_q4_g128_from_q8_ctx(ctx, twq, tws, s_col, h_diag, (int)n_quad, K, ctx->cpu_head_w4, gsq_mode);
            free(twq); free(tws);
        }
        ctx->use_cpu_head = 1;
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
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    if (!ctx) return -1;
    if (!ctx->pool_ready && cpu_buf_N > 0 && tripi_cix_ctx_init_pool(ctx, 7, NULL) != 0) return -1;
    ctx->head_K = K;
    ctx->head_nb = K / 32;
    ctx->cpu_head_fmt = cpu_fmt;
    memcpy(ctx->splits, splits, 13 * sizeof(TriPiHeadSplit));

    if (gpu_buf_N > 0) {
        int rc = init_gpu_head(ctx, spv_dir, K, gpu_buf_off, gpu_buf_N, gpu_fmt, gpu_p0, gpu_p1, gpu_p2);
        if (rc != 0) return rc;
    }

    if (cpu_buf_N > 0) {
        cix_free_cpu_head_buffers(ctx);
        if (cix_alloc_cpu_head_scratch(ctx, K) != 0) {
            if (gpu_buf_N > 0) cix_free_gpu_head_resources(ctx);
            return -1;
        }
        ctx->cpu_head_borrowed = 1;
        ctx->cpu_buf_off = cpu_buf_off;
        ctx->cpu_buf_N   = cpu_buf_N;
        ctx->cpu_head_w4      = (uint8_t *)cpu_w4_prepacked;
        ctx->cpu_head_wq_flat = (int8_t *)cpu_wq_flat_opt;
        ctx->cpu_head_ws      = (__fp16 *)cpu_ws_opt;
        ctx->use_cpu_head = 1;
    }
    return 0;
}

static _Thread_local TriPiCixCtx *g_tls_head_ctx = NULL;
static _Thread_local int g_tls_head_locked = 0;
static _Thread_local int g_tls_head_M = 0;
static _Thread_local int g_tls_head_run_cpu = 0;
static _Thread_local int g_tls_head_run_gpu = 0;
static _Thread_local int g_tls_head_gpu_err = 0;

void tripi_cix_ctx_head_launch(TriPiCixCtx *ctx, const float *h_raw, const float *w_out, float eps, int M) {
    if (!ctx) {
        g_tls_head_ctx = NULL;
        g_tls_head_locked = g_tls_head_M = g_tls_head_run_cpu = g_tls_head_run_gpu = g_tls_head_gpu_err = 0;
        return;
    }
    pthread_mutex_lock(&ctx->pool_mu);
    int K = ctx->head_K, nb = ctx->head_nb;
    if (M < 1 || M > 12 || K <= 0 || K > 8192 || (K & 31) != 0 || nb <= 0 || nb > 256 || !h_raw) {
        fprintf(stderr, "[tripi_cix] tripi_head_launch rejected invalid M=%d K=%d nb=%d\n", M, K, nb);
        g_tls_head_ctx = NULL;
        g_tls_head_locked = g_tls_head_M = g_tls_head_run_cpu = g_tls_head_run_gpu = g_tls_head_gpu_err = 0;
        pthread_mutex_unlock(&ctx->pool_mu);
        return;
    }
    const TriPiHeadSplit *sp = &ctx->splits[M];
    int run_gpu = ctx->use_gpu && sp->gpu_N > 0 && ctx->cbs[M] != VK_NULL_HANDLE;
    int run_cpu = ctx->use_cpu_head && sp->cpu_N > 0;
    if (run_gpu && (__atomic_load_n(&ctx->gpu_head_faulted, __ATOMIC_ACQUIRE) ||
                    (ctx->vk && tripi_vk_ctx_is_faulted(ctx->vk)) ||
                    (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) & CIX_DEV_GPU_HEAD_BIT))) {
        /* P0-4: GPU head is quarantined after a prior timeout/wait error. Never
         * overwrite potentially live GPU input buffers; keep ctx->pool_mu held
         * until tripi_head_wait() signals full CPU fallback and unlocks. */
        g_tls_head_ctx     = ctx;
        g_tls_head_locked  = 1;
        g_tls_head_M       = M;
        g_tls_head_run_cpu = 0;
        g_tls_head_run_gpu = 0;
        g_tls_head_gpu_err = 1;
        return;
    }
    if (!run_gpu && !run_cpu) {
        g_tls_head_ctx = NULL;
        g_tls_head_locked = g_tls_head_M = g_tls_head_run_cpu = g_tls_head_run_gpu = g_tls_head_gpu_err = 0;
        pthread_mutex_unlock(&ctx->pool_mu);
        return;
    }

    size_t need_floats = (size_t)M * (size_t)K;
    if (!ctx->head_h_norm || ctx->head_h_norm_cap < need_floats) {
        size_t alloc_floats = (size_t)12 * (size_t)K;
        if (alloc_floats < need_floats) alloc_floats = need_floats;
        size_t alloc_bytes = ((alloc_floats * sizeof(float)) + 63u) & ~(size_t)63u;
        float *nbuf = (float *)aligned_alloc(64, alloc_bytes);
        if (!nbuf) {
            fprintf(stderr, "[tripi_cix] tripi_head_launch OOM allocating %zu bytes for h_norm\n", alloc_bytes);
            g_tls_head_ctx     = ctx;
            g_tls_head_locked  = 1;
            g_tls_head_M       = M;
            g_tls_head_run_cpu = 0;
            g_tls_head_run_gpu = 0;
            g_tls_head_gpu_err = 1;
            return;
        }
        free(ctx->head_h_norm);
        ctx->head_h_norm = nbuf;
        ctx->head_h_norm_cap = alloc_bytes / sizeof(float);
    }
    float *h_norm = ctx->head_h_norm;
    int8_t *gxq = run_gpu ? (int8_t *)ctx->b_xq.map : NULL;
    float  *gxs = run_gpu ? (float *)ctx->b_xs.map  : NULL;
    float   tmp_xs[256] __attribute__((aligned(64)));
    int gpu_legacy = run_gpu && ctx->gpu_head_q4 != 2;
    for (int m = 0; m < M; m++) {
        float *hn = h_norm + (size_t)m * K;
        if (w_out) mf_rms_norm(h_raw + (size_t)m * K, w_out, K, eps, hn);
        else       memcpy(hn, h_raw + (size_t)m * K, (size_t)K * sizeof(float));
        if (gpu_legacy || (run_cpu && ctx->cpu_head_fmt != 1)) {
            int8_t *cq = (run_cpu && ctx->cpu_head_fmt != 1) ? (ctx->cpu_head_xq_flat + (size_t)m * K) : (gxq + (size_t)m * K);
            float  *cs = (run_cpu && ctx->cpu_head_fmt != 1) ? (ctx->cpu_head_xs + (size_t)m * nb)     : tmp_xs;
            mf_quant_q8(hn, K, cq, cs);
            if (gpu_legacy) {
                if (run_cpu && ctx->cpu_head_fmt != 1) memcpy(gxq + (size_t)m * K, cq, (size_t)K);
                if (ctx->gpu_head_q4 == 1) {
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
        size_t xs_row_bytes = (size_t)nb * (ctx->gpu_head_q4 ? 8 : 4);
        for (int m = M; m < pad_to; m++) {
            memcpy(gxq + (size_t)m * K, gxq, K);
            memcpy((uint8_t *)gxs + (size_t)m * xs_row_bytes, gxs, xs_row_bytes);
        }
    }
    if ((run_cpu && ctx->cpu_head_fmt == 1) || (run_gpu && ctx->gpu_head_q4 == 2)) {
        int n_g128 = K / 128;
        int mpairs = (M + 1) / 2;
        float sc_g[12][64], sum_g[12][64];
        memset(sc_g, 0, sizeof(sc_g));
        memset(sum_g, 0, sizeof(sum_g));
        for (int m = 0; m < M; m++) {
            const float *hn = h_norm + (size_t)m * K;
            int8_t *xq = run_cpu ? (ctx->cpu_head_xq_flat + (size_t)m * K) : (gxq + (size_t)m * K);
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
                if (run_gpu && ctx->gpu_head_q4 == 2) {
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
                const int8_t *x0 = ctx->cpu_head_xq_flat + (size_t)m0 * K;
                const int8_t *x1 = (m1 < M) ? (ctx->cpu_head_xq_flat + (size_t)m1 * K) : NULL;
                int8_t *dst = ctx->cpu_head_xq_i8mm + (size_t)mp * nb * 64;
                for (int b = 0; b < nb; b++) {
                    for (int c = 0; c < 4; c++) {
                        vst1_s8(dst + b * 64 + c * 16 + 0, vld1_s8(x0 + b * 32 + c * 8));
                        if (x1) vst1_s8(dst + b * 64 + c * 16 + 8, vld1_s8(x1 + b * 32 + c * 8));
                        else    vst1_s8(dst + b * 64 + c * 16 + 8, vdup_n_s8(0));
                    }
                }
                for (int g = 0; g < n_g128; g++) {
                    float xm0 = sc_g[m0][g], xm1 = (m1 < M) ? sc_g[m1][g] : 0.0f;
                    float *xu = ctx->cpu_head_xs_us + ((size_t)mp * n_g128 + g) * 4;
                    xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                    float xs0 = -8.0f * sum_g[m0][g], xs1 = (m1 < M) ? (-8.0f * sum_g[m1][g]) : 0.0f;
                    float *xsm = ctx->cpu_head_xsum_us + ((size_t)mp * n_g128 + g) * 4;
                    xsm[0] = xs0; xsm[1] = xs1; xsm[2] = xs0; xsm[3] = xs1;
                }
            }
        }
    } else if (run_cpu && (M > 1 || ctx->cpu_head_fmt == 2)) {
        if (M < 12) memset(ctx->cpu_head_xs + (size_t)M * nb, 0, (size_t)(12 - M) * nb * 4);
        int mpairs = (M + 1) / 2;
        for (int mp = 0; mp < mpairs; mp++) {
            int m0 = mp * 2, m1 = m0 + 1;
            const int8_t *x0 = ctx->cpu_head_xq_flat + (size_t)m0 * K;
            const int8_t *x1 = (m1 < M) ? (ctx->cpu_head_xq_flat + (size_t)m1 * K) : NULL;
            int8_t *dst = ctx->cpu_head_xq_i8mm + (size_t)mp * nb * 64;
            for (int b = 0; b < nb; b++) {
                for (int c = 0; c < 4; c++) {
                    vst1_s8(dst + b * 64 + c * 16 + 0, vld1_s8(x0 + b * 32 + c * 8));
                    if (x1) vst1_s8(dst + b * 64 + c * 16 + 8, vld1_s8(x1 + b * 32 + c * 8));
                    else    vst1_s8(dst + b * 64 + c * 16 + 8, vdup_n_s8(0));
                }
                float xm0 = ctx->cpu_head_xs[(size_t)m0 * nb + b];
                float xm1 = (m1 < M) ? ctx->cpu_head_xs[(size_t)m1 * nb + b] : 0.0f;
                float *xv = ctx->cpu_head_xs_vec + ((size_t)mp * nb + b) * 4;
                xv[0] = xm0; xv[1] = xm0; xv[2] = xm1; xv[3] = xm1;
                if (ctx->cpu_head_fmt == 2) {
                    float *xu = ctx->cpu_head_xs_us + ((size_t)mp * nb + b) * 4;
                    xu[0] = xm0; xu[1] = xm1; xu[2] = xm0; xu[3] = xm1;
                    int32_t s0_i = vaddlvq_s8(vld1q_s8(x0 + b * 32)) + vaddlvq_s8(vld1q_s8(x0 + b * 32 + 16));
                    int32_t s1_i = x1 ? (vaddlvq_s8(vld1q_s8(x1 + b * 32)) + vaddlvq_s8(vld1q_s8(x1 + b * 32 + 16))) : 0;
                    float *xsm = ctx->cpu_head_xsum_us + ((size_t)mp * nb + b) * 4;
                    xsm[0] = (float)s0_i * xm0; xsm[1] = (float)s1_i * xm1; xsm[2] = xsm[0]; xsm[3] = xsm[1];
                }
            }
        }
    }

    int gpu_submit_err = 0;
    if (run_gpu) {
        ctx->gpu_t0 = now_s();
        if (ctx->gpu_head_q4 == 2) {
            *(volatile uint32_t *)ctx->b_hflag.map = 0;
            dsb_sy();
            TriPiVkError serr;
            if (tripi_vk_ctx_submit_async_native(ctx->vk, ctx->cbs[M], VK_NULL_HANDLE,
                                                 CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_HEAD_TO,
                                                 &serr) != TRIPI_VK_OK) {
                cix_vk_log(serr.code, (VkResult)serr.vk_result, "vkQueueSubmit(head_q4)", __LINE__);
                __atomic_store_n(&ctx->gpu_head_faulted, 1, __ATOMIC_RELEASE);
                run_gpu = 0;
                run_cpu = 0;
                gpu_submit_err = 1;
            }
        } else {
            TriPiVkError serr;
            if (tripi_vk_ctx_submit_async_native(ctx->vk, ctx->cbs[M], ctx->fence,
                                                 CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_HEAD_TO,
                                                 &serr) != TRIPI_VK_OK) {
                cix_vk_log(serr.code, (VkResult)serr.vk_result, "vkQueueSubmit(head)", __LINE__);
                __atomic_store_n(&ctx->gpu_head_faulted, 1, __ATOMIC_RELEASE);
                run_gpu = 0;
                run_cpu = 0;
                gpu_submit_err = 1;
            }
        }
    }
    if (run_cpu) {
        ctx->cpu_head_t0 = now_s();
        ctx->head_cur_M = M;
        if (ctx->a520_head_mode != 0) {
            uint32_t local_off = sp->cpu_row_off - ctx->cpu_buf_off;
            uint32_t init_idx = (ctx->cpu_head_fmt == 0 && M == 1) ? local_off : (local_off / 4);
            __atomic_store_n(&ctx->head_next_q, init_idx, __ATOMIC_RELEASE);
        }
        if (ctx->a520_head_mode == 1 && ctx->nt_a520 > 0) dispatch_a520(ctx, A520_JOB_HEAD);
        dispatch_async(ctx, ASYNC_JOB_HEAD);
    }
    /* Keep ctx->pool_mu held across CPU, GPU-only, and hybrid launches until head_wait(). */
    g_tls_head_ctx     = ctx;
    g_tls_head_locked  = 1;
    g_tls_head_M       = M;
    g_tls_head_run_cpu = run_cpu;
    g_tls_head_run_gpu = run_gpu;
    g_tls_head_gpu_err = gpu_submit_err;
}

void tripi_head_launch(const float *h_raw, const float *w_out, float eps, int M) {
    tripi_cix_ctx_head_launch(cix_default_ctx_peek(), h_raw, w_out, eps, M);
}

void tripi_cix_ctx_head_wait(TriPiCixCtx *ctx, int M, float *gpu_max, int32_t *gpu_id,
                             float *cpu_max, int32_t *cpu_id,
                             double *out_gpu_ms, double *out_cpu_ms) {
    if (!g_tls_head_locked || !ctx || g_tls_head_ctx != ctx) {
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
    ctx->gpu_last_ms = 0.0;
    if (run_cpu) {
        int nt = cix_exec_nt(ctx);
        wait_async(ctx);
        if (ctx->a520_head_mode == 1 && ctx->nt_a520 > 0) {
            wait_a520(ctx);
            double tot_ms = (now_s() - ctx->cpu_head_t0) * 1e3;
            if (tot_ms > ctx->cpu_head_last_ms) ctx->cpu_head_last_ms = tot_ms;
        }
        if (write_out) {
            for (int t = 0; t < nt; t++) {
                for (int m = 0; m < M; m++) {
                    if (ctx->ws[t].head_val[m] > cpu_max[m]) {
                        cpu_max[m] = ctx->ws[t].head_val[m];
                        cpu_id[m]  = ctx->ws[t].head_id[m];
                    }
                }
            }
            if (ctx->a520_head_mode == 1) {
                for (int t = 0; t < ctx->nt_a520; t++) {
                    for (int m = 0; m < M; m++) {
                        if (ctx->ws_a520[t].head_val[m] > cpu_max[m]) {
                            cpu_max[m] = ctx->ws_a520[t].head_val[m];
                            cpu_id[m]  = ctx->ws_a520[t].head_id[m];
                        }
                    }
                }
            }
        }
    } else {
        ctx->cpu_head_last_ms = 0.0;
    }
    int gpu_wait_err = g_tls_head_gpu_err;
    if (run_gpu) {
        if (ctx->gpu_head_q4 == 2) {
            volatile uint32_t *gflag = (volatile uint32_t *)ctx->b_hflag.map;
            uint32_t fspins = 0;
            double tf0 = now_s();
            while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77u) {
                if ((++fspins & 4095u) == 0u && (now_s() - tf0) > 5.0) {
                    cix_vk_log(TRIPI_VK_ERR_TIMEOUT, VK_TIMEOUT, "gpu_flag_wait(head)", __LINE__);
                    __atomic_store_n(&ctx->gpu_head_faulted, 1, __ATOMIC_RELEASE);
                    cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_HEAD_TO,
                                             (int32_t)VK_TIMEOUT, "gpu_flag_wait(head) 5.0s timeout");
                    gpu_wait_err = 1;
                    break;
                }
            }
        } else {
            TriPiVkError werr;
            if (tripi_vk_ctx_wait_fence_native(ctx->vk, ctx->fence, 5000000000ULL, false,
                                               CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_HEAD_TO,
                                               &werr) != TRIPI_VK_OK) {
                cix_vk_log(werr.code, (VkResult)werr.vk_result, "vkWaitForFences(head)", __LINE__);
                __atomic_store_n(&ctx->gpu_head_faulted, 1, __ATOMIC_RELEASE);
                gpu_wait_err = 1;
            }
        }
        ctx->gpu_last_ms = (now_s() - ctx->gpu_t0) * 1e3;
        if (write_out && !gpu_wait_err) {
            const float *fv = (const float *)ctx->b_fmax.map;
            const uint32_t *fi = (const uint32_t *)ctx->b_fid.map;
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
    if (out_gpu_ms) *out_gpu_ms = ctx->gpu_last_ms;
    if (out_cpu_ms) *out_cpu_ms = ctx->cpu_head_last_ms;
    g_tls_head_ctx = NULL;
    g_tls_head_locked = g_tls_head_M = g_tls_head_run_cpu = g_tls_head_run_gpu = g_tls_head_gpu_err = 0;
    pthread_mutex_unlock(&ctx->pool_mu);
}

void tripi_head_wait(int M, float *gpu_max, int32_t *gpu_id, float *cpu_max, int32_t *cpu_id,
                    double *out_gpu_ms, double *out_cpu_ms) {
    TriPiCixCtx *ctx = g_tls_head_ctx ? g_tls_head_ctx : cix_default_ctx_peek();
    tripi_cix_ctx_head_wait(ctx, M, gpu_max, gpu_id, cpu_max, cpu_id, out_gpu_ms, out_cpu_ms);
}

static void *vk_a520_worker_fn(void *arg) {
    TriPiCixCtx *ctx = (TriPiCixCtx *)arg;
    int vk_cpu = tripi_cpu_topo()->valid ? tripi_cpu_topo()->vk : 1;
    if (vk_cpu >= 0 && vk_cpu < CPU_SETSIZE) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(vk_cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
    while (1) {
        int act;
        while ((act = __atomic_load_n(&ctx->vk_chain_active, __ATOMIC_ACQUIRE)) == 0) {
            syscall(SYS_futex, &ctx->vk_chain_active, FUTEX_WAIT_PRIVATE, 0, NULL, NULL, 0);
        }
        if (act < 0) return NULL;
        int last_vg = 0;
        while (1) {
            int vg;
            while ((vg = __atomic_load_n(&ctx->vk_step_gen, __ATOMIC_ACQUIRE)) == last_vg) {
                if (__atomic_load_n(&ctx->vk_chain_active, __ATOMIC_ACQUIRE) < 0) return NULL;
            }
            if (__atomic_load_n(&ctx->vk_chain_active, __ATOMIC_ACQUIRE) < 0) return NULL;
            last_vg = vg;
            int s = ctx->vk_step_idx;
            if (s < 0) break;
            double ts0 = now_s();
            volatile uint32_t *gflag = (volatile uint32_t *)ctx->gc_flag.map;
            *gflag = 0;
            dsb_sy();
            if (ctx->gc_use_fence) {
                TriPiVkError serr;
                TriPiVkStatus sst = tripi_vk_ctx_submit_async_native(
                    ctx->vk, ctx->gc_cur_cbs[s], ctx->gc_fence,
                    CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, &serr);
                ctx->vk_sub_ms_acc += (now_s() - ts0) * 1e3;
                if (sst != TRIPI_VK_OK) {
                    cix_vk_log(serr.code, (VkResult)serr.vk_result, "vkQueueSubmit(a520)", __LINE__);
                    __atomic_store_n(&ctx->gc_faulted, 1, __ATOMIC_RELEASE);
                    __atomic_store_n(&ctx->chain_gpu_err, 1, __ATOMIC_RELEASE);
                } else {
                    TriPiVkError werr;
                    if (tripi_vk_ctx_wait_fence_native(ctx->vk, ctx->gc_fence, 4000000000ULL, true,
                                                       CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO,
                                                       &werr) != TRIPI_VK_OK) {
                        cix_vk_log(werr.code, (VkResult)werr.vk_result, "vkGetFenceStatus(a520)", __LINE__);
                        __atomic_store_n(&ctx->gc_faulted, 1, __ATOMIC_RELEASE);
                        __atomic_store_n(&ctx->chain_gpu_err, 1, __ATOMIC_RELEASE);
                    }
                }
            } else {
                TriPiVkError serr;
                TriPiVkStatus sst = tripi_vk_ctx_submit_async_native(
                    ctx->vk, ctx->gc_cur_cbs[s], VK_NULL_HANDLE,
                    CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO, &serr);
                ctx->vk_sub_ms_acc += (now_s() - ts0) * 1e3;
                if (sst != TRIPI_VK_OK) {
                    cix_vk_log(serr.code, (VkResult)serr.vk_result, "vkQueueSubmit(a520)", __LINE__);
                    __atomic_store_n(&ctx->gc_faulted, 1, __ATOMIC_RELEASE);
                    __atomic_store_n(&ctx->chain_gpu_err, 1, __ATOMIC_RELEASE);
                } else {
                    uint32_t want = (uint32_t)(s + 1);
                    uint32_t fspins = 0;
                    double tf0 = now_s();
                    while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != want) {
                        if ((++fspins & 4095u) == 0u && (now_s() - tf0) > 4.0) {
                            cix_vk_log(TRIPI_VK_ERR_TIMEOUT, VK_TIMEOUT, "gpu_flag_wait(a520)", __LINE__);
                            __atomic_store_n(&ctx->gc_faulted, 1, __ATOMIC_RELEASE);
                            cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_CHAIN_TO,
                                                     (int32_t)VK_TIMEOUT, "gpu_flag_wait(a520) 4.0s timeout");
                            __atomic_store_n(&ctx->chain_gpu_err, 1, __ATOMIC_RELEASE);
                            break;
                        }
                    }
                }
            }
            __atomic_store_n(&ctx->chain_gpu_ready, 1, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&ctx->vk_chain_active, 0, __ATOMIC_RELEASE);
    }
}

int tripi_gpu_chain_init(const char *spv_dir, size_t total_wq_bytes, size_t total_ws_bytes,
                        int max_M, int max_out_floats) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    if (!ctx) return -1;
    if ((__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) & CIX_DEV_GPU_CHAIN_BIT) ||
        (ctx->vk && tripi_vk_ctx_is_faulted(ctx->vk))) {
        fprintf(stderr, "[tripi_hetero] refusing GPU chain init: GPU is quarantined after prior timeout/fault\n");
        return -1;
    }
    char spv_buf[1024];
    spv_dir = tripi_resolve_spv_dir(spv_dir, spv_buf, sizeof(spv_buf));
    if (!spv_dir) return -1;
    if (!ctx->pool_ready && tripi_cix_ctx_init_pool(ctx, 7, NULL) != 0) return -1;
    int rc = ensure_vk_init(ctx);
    if (rc != 0) return rc;

    const char *wenv = getenv("TRIPI_GPU_WAIT");
    ctx->gc_use_fence = (wenv && strcmp(wenv, "fence") == 0) ? 1 : 0;
    const char *wsenv = getenv("TRIPI_GPU_WS48");
    ctx->gc_use_ws48 = (wsenv && atoi(wsenv) != 0) ? 1 : 0;

    TriPiVkError vk_err;
    if (mk_vbuf(ctx, total_wq_bytes,                     &ctx->gc_wq,   &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(ctx, total_ws_bytes,                     &ctx->gc_ws,   &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(ctx, (size_t)max_M * 12288,              &ctx->gc_xq,   &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(ctx, (size_t)max_M * 96 * 8,             &ctx->gc_xs,   &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(ctx, (size_t)8 * (size_t)max_M * 768 * 4,&ctx->gc_part, &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(ctx, (size_t)max_out_floats * 4,         &ctx->gc_out,  &vk_err) != TRIPI_VK_OK ||
        mk_vbuf(ctx, 64,                                 &ctx->gc_flag, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] gpu chain buffer alloc failed: %s\n", vk_err.msg);
        return -1;
    }
    *(uint32_t *)ctx->gc_flag.map = 0;

    char p_gu[1280], p_dn[1280], p_guw[1280], p_dnw[1280], p_red[1280], p_nop[1280];
    snprintf(p_gu,  sizeof(p_gu),  "%s/valhall_chain_q4_gu.spv",      spv_dir);
    snprintf(p_dn,  sizeof(p_dn),  "%s/valhall_chain_q4_dn.spv",      spv_dir);
    snprintf(p_guw, sizeof(p_guw), "%s/valhall_chain_q4_gu_ws48.spv", spv_dir);
    snprintf(p_dnw, sizeof(p_dnw), "%s/valhall_chain_q4_dn_ws48.spv", spv_dir);
    snprintf(p_red, sizeof(p_red), "%s/valhall_chain_sk_red.spv",     spv_dir);
    snprintf(p_nop, sizeof(p_nop), "%s/valhall_nop.spv",              spv_dir);
    VBuf *arr_gu[5]  = { &ctx->gc_wq, &ctx->gc_ws, &ctx->gc_xq, &ctx->gc_xs, &ctx->gc_out };
    VBuf *arr_dn[5]  = { &ctx->gc_wq, &ctx->gc_ws, &ctx->gc_xq, &ctx->gc_xs, &ctx->gc_part };
    VBuf *arr_red[2] = { &ctx->gc_part, &ctx->gc_out };
    VBuf *arr_n[1]   = { &ctx->gc_flag };
    if (mk_vpipe(ctx, p_gu, 5, arr_gu, 32, &ctx->gc_pipe_gu, &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(ctx, p_dn, 5, arr_dn, 32, &ctx->gc_pipe_dn, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] gpu chain pipeline init failed: %s\n", vk_err.msg);
        return -1;
    }
    if (ctx->gc_use_ws48) {
        if (mk_vpipe(ctx, p_guw, 5, arr_gu, 32, &ctx->gc_pipe_gu_ws48, &vk_err) != TRIPI_VK_OK ||
            mk_vpipe(ctx, p_dnw, 5, arr_dn, 32, &ctx->gc_pipe_dn_ws48, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_hetero] gpu chain ws48 pipeline init failed: %s\n", vk_err.msg);
            return -1;
        }
    } else {
        memset(&ctx->gc_pipe_gu_ws48, 0, sizeof(ctx->gc_pipe_gu_ws48));
        memset(&ctx->gc_pipe_dn_ws48, 0, sizeof(ctx->gc_pipe_dn_ws48));
    }
    if (mk_vpipe(ctx, p_red, 2, arr_red, 16, &ctx->gc_pipe_skred, &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(ctx, p_nop, 1, arr_n,    4, &ctx->gc_pipe_nop,   &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_hetero] gpu chain aux pipeline init failed: %s\n", vk_err.msg);
        return -1;
    }

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK_RET(vkCreateFence(ctx->vkh.dev, &fci, NULL, &ctx->gc_fence));

    ctx->gc_wq_cursor_uvec4 = 0;
    ctx->gc_ws_cursor_f16   = 0;
    ctx->gc_nslots          = 0;
    ctx->gc_cb_ncache       = 0;
    ctx->use_gpu_chain      = 1;
    const char *avk = getenv("TRIPI_A520_VULKAN");
    ctx->use_a520_vk = avk ? (atoi(avk) != 0) : 1;
    if (ctx->use_a520_vk && !ctx->vk_thr_ready) {
        ctx->vk_chain_active = 0;
        ctx->vk_step_gen = 0;
        ctx->vk_step_idx = -1;
        if (pthread_create(&ctx->vk_thread, NULL, vk_a520_worker_fn, ctx) != 0) {
            fprintf(stderr, "[tripi_hetero] pthread_create(vk_a520_worker) failed; falling back to inline GPU submit\n");
            ctx->use_a520_vk = 0;
            ctx->vk_thr_ready = 0;
        } else {
            ctx->vk_thr_ready = 1;
        }
    }
    return 0;
}

int tripi_gpu_chain_add_slot(const uint8_t *w_packed_q4_g128, int w_packed_col_off, int N_slot, int K) {
    TriPiCixCtx *ctx = cix_default_ctx_peek();
    if (!ctx || !ctx->use_gpu_chain || ctx->gc_nslots >= 256 || (w_packed_col_off & 3) || (N_slot & 3) || (K & 255)) return -1;
    size_t wq_uvec4 = ((size_t)N_slot * (size_t)K) / 32;
    size_t ws_f16   = (size_t)N_slot * (size_t)(K / 128);
    if ((ctx->gc_wq_cursor_uvec4 + wq_uvec4) * 16 > ctx->gc_wq.sz) return -2;
    if ((ctx->gc_ws_cursor_f16   + ws_f16)   * 2  > ctx->gc_ws.sz) return -3;

    int slot_id = ctx->gc_nslots++;
    ctx->gc_slots[slot_id].wq_off = (uint32_t)ctx->gc_wq_cursor_uvec4;
    ctx->gc_slots[slot_id].ws_off = (uint32_t)ctx->gc_ws_cursor_f16;
    ctx->gc_slots[slot_id].N_slot = N_slot;
    ctx->gc_slots[slot_id].K      = K;

    uint8_t  *wq_dst = (uint8_t  *)ctx->gc_wq.map + ctx->gc_wq_cursor_uvec4 * 16;
    uint16_t *ws_dst = (uint16_t *)ctx->gc_ws.map + ctx->gc_ws_cursor_f16;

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

    ctx->gc_wq_cursor_uvec4 += wq_uvec4;
    ctx->gc_ws_cursor_f16   += ws_f16;
    return slot_id;
}

static VkCommandBuffer *gc_get_or_record_cbs(TriPiCixCtx *ctx, const TriPiChainStep *steps, int n_steps) {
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
    for (int i = 0; i < ctx->gc_cb_ncache; i++) {
        if (ctx->gc_cb_cache[i].sig == sig && ctx->gc_cb_cache[i].n_steps == n_steps) {
            return ctx->gc_cb_cache[i].cbs;
        }
    }
    if (ctx->gc_cb_ncache >= 32) return NULL;

    VkCommandBuffer *cbs = calloc((size_t)n_steps, sizeof(VkCommandBuffer));
    if (!cbs) return NULL;
    tripi_vk_ctx_lock_queue(ctx->vk);
    for (int s = 0; s < n_steps; s++) {
        const TriPiChainStep *st = &steps[s];
        if (st->gpu_N <= 0 || st->gpu_slot < 0) continue;
        int sl = st->gpu_slot;
        uint32_t N_run = (uint32_t)st->gpu_N;
        uint32_t K = (uint32_t)st->K;
        uint32_t M = (uint32_t)st->M;
        uint32_t SK = (st->gpu_sk > 1) ? (uint32_t)st->gpu_sk : 1u;
        int is_dn = (st->kind == 3 || SK > 1u);
        int use_ws = (ctx->gc_use_ws48 && M == 48u);
        VPipe *vp = is_dn ? (use_ws ? &ctx->gc_pipe_dn_ws48 : &ctx->gc_pipe_dn)
                          : (use_ws ? &ctx->gc_pipe_gu_ws48 : &ctx->gc_pipe_gu);

        VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = ctx->vkh.cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
        VkResult cbvr = vkAllocateCommandBuffers(ctx->vkh.dev, &ai, &cbs[s]);
        if (cbvr != VK_SUCCESS) {
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkAllocateCommandBuffers(chain)", __LINE__);
            for (int k = 0; k < s; k++) if (cbs[k]) vkFreeCommandBuffers(ctx->vkh.dev, ctx->vkh.cpool, 1, &cbs[k]);
            tripi_vk_ctx_unlock_queue(ctx->vk);
            free(cbs);
            return NULL;
        }
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        cbvr = vkBeginCommandBuffer(cbs[s], &bi);
        if (cbvr != VK_SUCCESS) {
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkBeginCommandBuffer(chain)", __LINE__);
            for (int k = 0; k <= s; k++) if (cbs[k]) vkFreeCommandBuffers(ctx->vkh.dev, ctx->vkh.cpool, 1, &cbs[k]);
            tripi_vk_ctx_unlock_queue(ctx->vk);
            free(cbs);
            return NULL;
        }

        vkCmdBindPipeline(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, vp->pipe);
        vkCmdBindDescriptorSets(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, vp->pl, 0, 1, &vp->ds, 0, NULL);
        uint32_t pc[8] = {
            ctx->gc_slots[sl].wq_off, ctx->gc_slots[sl].ws_off,
            (uint32_t)ctx->gc_slots[sl].N_slot, N_run, K, M,
            is_dn ? SK : (uint32_t)st->gstride, (uint32_t)st->gpu_col_off
        };
        vkCmdPushConstants(cbs[s], vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
        vkCmdDispatch(cbs[s], (N_run + 31u) / 32u, use_ws ? 1u : ((M + 7u) / 8u), is_dn ? SK : 1u);

        if (is_dn) {
            VkMemoryBarrier mbr = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
            vkCmdPipelineBarrier(cbs[s], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbr, 0, NULL, 0, NULL);
            vkCmdBindPipeline(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gc_pipe_skred.pipe);
            vkCmdBindDescriptorSets(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gc_pipe_skred.pl, 0, 1, &ctx->gc_pipe_skred.ds, 0, NULL);
            uint32_t pcr[4] = { N_run, M, SK, (uint32_t)st->gstride };
            vkCmdPushConstants(cbs[s], ctx->gc_pipe_skred.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pcr);
            vkCmdDispatch(cbs[s], (M * N_run + 127u) / 128u, 1, 1);
        }

        if (!ctx->gc_use_fence) {
            VkMemoryBarrier mb1 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
            vkCmdPipelineBarrier(cbs[s], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                0, 1, &mb1, 0, NULL, 0, NULL);

            vkCmdBindPipeline(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gc_pipe_nop.pipe);
            vkCmdBindDescriptorSets(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gc_pipe_nop.pl, 0, 1, &ctx->gc_pipe_nop.ds, 0, NULL);
            uint32_t seq = (uint32_t)(s + 1);
            vkCmdPushConstants(cbs[s], ctx->gc_pipe_nop.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &seq);
            vkCmdDispatch(cbs[s], 1, 1, 1);

            VkMemoryBarrier mb2 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
            vkCmdPipelineBarrier(cbs[s], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb2, 0, NULL, 0, NULL);
        }
        cbvr = vkEndCommandBuffer(cbs[s]);
        if (cbvr != VK_SUCCESS) {
            cix_vk_log(TRIPI_VK_ERR_VK_CALL, cbvr, "vkEndCommandBuffer(chain)", __LINE__);
            for (int k = 0; k <= s; k++) if (cbs[k]) vkFreeCommandBuffers(ctx->vkh.dev, ctx->vkh.cpool, 1, &cbs[k]);
            tripi_vk_ctx_unlock_queue(ctx->vk);
            free(cbs);
            return NULL;
        }
    }
    tripi_vk_ctx_unlock_queue(ctx->vk);
    int idx = ctx->gc_cb_ncache++;
    ctx->gc_cb_cache[idx].sig     = sig;
    ctx->gc_cb_cache[idx].n_steps = n_steps;
    ctx->gc_cb_cache[idx].cbs     = cbs;
    return cbs;
}

static _Thread_local TriPiCixCtx *g_tls_chain_ctx = NULL;

int tripi_cix_ctx_chain_arm(TriPiCixCtx *ctx, const TriPiChainStep *steps, int n_steps,
                            volatile int32_t *req_lines, volatile int32_t *ack_word, int n_req_lines) {
    if (!ctx) return -1;
    pthread_mutex_lock(&ctx->pool_mu);
    ctx->chain_steps   = steps;
    ctx->chain_nsteps  = n_steps;
    ctx->chain_req     = req_lines;
    ctx->chain_ack     = ack_word;
    ctx->chain_nreq    = n_req_lines;
    __atomic_store_n(&ctx->chain_cancel, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&ctx->chain_gpu_err, 0, __ATOMIC_RELEASE);
    ctx->chain_aborted = 0;
    int need_gpu = 0;
    for (int i = 0; i < n_steps; i++) {
        if (steps[i].gpu_N > 0 && steps[i].gpu_slot >= 0) { need_gpu = 1; break; }
    }
    ctx->gc_cur_cbs = ctx->use_gpu_chain ? gc_get_or_record_cbs(ctx, steps, n_steps) : NULL;
    if (need_gpu && ctx->gc_cur_cbs == NULL) {
        fprintf(stderr, "[tripi_hetero] chain rejected: mandatory GPU command buffer recording failed\n");
        ctx->chain_stats = (TriPiChainStats){0};
        ctx->chain_stats.err = -1;
        pthread_mutex_unlock(&ctx->pool_mu);
        return -1;
    }
    ctx->prep_a520_in_chain = 0;
    if (ctx->a520_prep_mode == 2 && ctx->prep_a520_ready && n_steps > 0 && ctx->fast_prep &&
        steps[0].M >= 24 && (steps[0].M % 12) == 0 && (steps[0].fmt == 1 || steps[0].fmt == 3)) {
        int all_ok = 1;
        for (int i = 0; i < n_steps; i++) {
            if (steps[i].M < 24 || (steps[i].M % 12) != 0 || (steps[i].fmt != 1 && steps[i].fmt != 3)) { all_ok = 0; break; }
        }
        if (all_ok) {
            ctx->prep_a520_in_chain = 1;
            ctx->prep_a520_gen = 0;
            ctx->prep_a520_step = -1;
            ctx->prep_a520_exited = 0;
            __atomic_fetch_add(&ctx->prep_a520_epoch, 1, __ATOMIC_RELEASE);
            syscall(SYS_futex, &ctx->prep_a520_epoch, FUTEX_WAKE_PRIVATE, 3, NULL, NULL, 0);
        }
    }
    if (ctx->use_a520_vk && ctx->vk_thr_ready && ctx->gc_cur_cbs != NULL) {
        while (__atomic_load_n(&ctx->vk_chain_active, __ATOMIC_ACQUIRE) != 0) {}
        ctx->vk_step_gen = 0;
        ctx->vk_step_idx = -1;
        ctx->vk_sub_ms_acc = 0.0;
        __atomic_store_n(&ctx->vk_chain_active, 1, __ATOMIC_RELEASE);
        syscall(SYS_futex, &ctx->vk_chain_active, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
    }
    g_tls_chain_ctx = ctx;
    dispatch_async(ctx, ASYNC_JOB_CHAIN);
    return 0;
}

int tripi_chain_arm(const TriPiChainStep *steps, int n_steps,
                    volatile int32_t *req_lines, volatile int32_t *ack_word, int n_req_lines) {
    return tripi_cix_ctx_chain_arm(cix_default_ctx_peek(), steps, n_steps, req_lines, ack_word, n_req_lines);
}

void tripi_cix_ctx_chain_cancel(TriPiCixCtx *ctx) {
    if (!ctx || g_tls_chain_ctx != ctx) return;
    if (ctx->chain_aborted) {
        ctx->chain_aborted = 0;
        g_tls_chain_ctx = NULL;
        pthread_mutex_unlock(&ctx->pool_mu);
        return;
    }
    __atomic_store_n(&ctx->chain_cancel, 1, __ATOMIC_RELEASE);
    wait_async(ctx);
    __atomic_store_n(&ctx->chain_cancel, 0, __ATOMIC_RELEASE);
    g_tls_chain_ctx = NULL;
    pthread_mutex_unlock(&ctx->pool_mu);
}

void tripi_chain_cancel(void) {
    TriPiCixCtx *ctx = g_tls_chain_ctx ? g_tls_chain_ctx : cix_default_ctx_peek();
    tripi_cix_ctx_chain_cancel(ctx);
}

int tripi_cix_ctx_chain_wait(TriPiCixCtx *ctx, TriPiChainStats *out_stats) {
    if (!ctx || g_tls_chain_ctx != ctx) {
        if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
        return -1;
    }
    if (ctx->chain_aborted) {
        TriPiChainStats st_copy = ctx->chain_stats;
        ctx->chain_aborted = 0;
        g_tls_chain_ctx = NULL;
        pthread_mutex_unlock(&ctx->pool_mu);
        if (out_stats) *out_stats = st_copy;
        return st_copy.err;
    }
    wait_async(ctx);
    TriPiChainStats st_copy = ctx->chain_stats;
    g_tls_chain_ctx = NULL;
    pthread_mutex_unlock(&ctx->pool_mu);
    if (out_stats) *out_stats = st_copy;
    return st_copy.err;
}

int tripi_chain_wait(TriPiChainStats *out_stats) {
    TriPiCixCtx *ctx = g_tls_chain_ctx ? g_tls_chain_ctx : cix_default_ctx_peek();
    return tripi_cix_ctx_chain_wait(ctx, out_stats);
}

static int cix_mtp_head_init(TriPiCixCtx *ctx, int vocab, int K, const int8_t *wq_src, const uint16_t *ws_src) {
    if (!ctx || vocab <= 0 || K <= 0 || (K % 32) != 0 || !wq_src || !ws_src) return -1;
    if (!ctx->pool_ready && tripi_cix_ctx_init_pool(ctx, 7, NULL) != 0) return -1;
    ctx->use_mtp = 0;
    ctx->mtp_vocab = vocab;
    ctx->mtp_K = K;
    ctx->mtp_nb = K / 32;
    ctx->mtp_hot_N = vocab;
    ctx->mtp_t2_thresh = 0.0f;
    ctx->mtp_run_base = 0;
    ctx->mtp_run_n = vocab;
    ctx->mtp_t2_scans = 0;
    ctx->mtp_t2_total = 0;
    free(ctx->mtp_vocab_ids);
    ctx->mtp_vocab_ids = NULL;
    free(ctx->mtp_w_packed);
    ctx->mtp_w_packed = NULL;
    const char *q4_env = getenv("TRIPI_MTP_HEAD_Q4");
    ctx->mtp_q4 = ((q4_env && atoi(q4_env) != 0) && K == 256) ? 1 : 0;

    if (ctx->mtp_q4) {
        ctx->mtp_row_bytes = 136;
        size_t sz = cix_align64((size_t)vocab * 136u);
        ctx->mtp_w_packed = aligned_alloc(64, sz);
        if (!ctx->mtp_w_packed) return -1;
        for (int r = 0; r < vocab; r++) {
            const int8_t *wr = wq_src + (size_t)r * 256;
            const __fp16 *sr = (const __fp16 *)ws_src + (size_t)r * 8;
            uint8_t u[256];
            uint8_t *dst = ctx->mtp_w_packed + (size_t)r * 136;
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
        ctx->use_mtp = 1;
        return 0;
    }

    ctx->mtp_row_bytes = K + ctx->mtp_nb * 2;
    size_t sz = cix_align64((size_t)vocab * (size_t)ctx->mtp_row_bytes);
    ctx->mtp_w_packed = aligned_alloc(64, sz);
    if (!ctx->mtp_w_packed) return -1;
    for (int r = 0; r < vocab; r++) {
        uint8_t *dst = ctx->mtp_w_packed + (size_t)r * ctx->mtp_row_bytes;
        memcpy(dst, wq_src + (size_t)r * K, (size_t)K);
        memcpy(dst + K, ws_src + (size_t)r * ctx->mtp_nb, (size_t)ctx->mtp_nb * 2);
    }
    ctx->use_mtp = 1;
    return 0;
}

int tripi_mtp_head_init(int vocab, int K, const int8_t *wq_src, const uint16_t *ws_src) {
    return cix_mtp_head_init(cix_default_ctx_get_or_create(), vocab, K, wq_src, ws_src);
}

int tripi_mtp_head_set_tier2(int hot_N, const int32_t *perm_ids, float prob_thresh,
                            uint64_t *out_cold_scans, uint64_t *out_total) {
    TriPiCixCtx *ctx = cix_default_ctx_peek();
    if (!ctx) {
        if (out_cold_scans) *out_cold_scans = 0;
        if (out_total)      *out_total      = 0;
        return (hot_N < 0) ? 0 : -1;
    }
    if (out_cold_scans) *out_cold_scans = ctx->mtp_t2_scans;
    if (out_total)      *out_total      = ctx->mtp_t2_total;
    if (hot_N < 0) return 0;
    if (!ctx->use_mtp || !ctx->mtp_w_packed) return -1;
    int V = ctx->mtp_vocab, rb = ctx->mtp_row_bytes;
    if (perm_ids != NULL) {
        size_t sz = ((size_t)V * (size_t)rb + 63) & ~63ULL;
        uint8_t *nw = aligned_alloc(64, sz);
        int32_t *ni = aligned_alloc(64, (((size_t)V * 4) + 63) & ~63ULL);
        if (!nw || !ni) { free(nw); free(ni); return -2; }
        for (int i = 0; i < V; i++) {
            int src_r = perm_ids[i];
            if (src_r < 0 || src_r >= V) src_r = 0;
            ni[i] = src_r;
            memcpy(nw + (size_t)i * rb, ctx->mtp_w_packed + (size_t)src_r * rb, (size_t)rb);
        }
        free(ctx->mtp_w_packed);
        free(ctx->mtp_vocab_ids);
        ctx->mtp_w_packed = nw;
        ctx->mtp_vocab_ids = ni;
    }
    ctx->mtp_hot_N = (hot_N > 0 && hot_N <= V) ? hot_N : V;
    ctx->mtp_t2_thresh = prob_thresh;
    ctx->mtp_t2_scans = 0;
    ctx->mtp_t2_total = 0;
    return 0;
}

void tripi_mtp_head_run(const float *x_raw, const float *w_out, float eps,
                       int32_t *out_id, float *out_prob, double *out_ms) {
    TriPiCixCtx *ctx = cix_default_ctx_peek();
    if (!ctx || !ctx->use_mtp) return;
    pthread_mutex_lock(&ctx->pool_mu);
    const int nt = cix_exec_nt(ctx);
    TriPiExecAffGuard aff_guard;
    cix_caller_pin_enter(ctx, &aff_guard);
    ctx->mtp_t0 = now_s();
    int K = ctx->mtp_K;
    float hn[1024];
    mf_rms_norm(x_raw, w_out, K, eps, hn);
    if (ctx->mtp_q4) mf_quant_q8_g64(hn, K, ctx->mtp_xq4, ctx->mtp_xs4, ctx->mtp_xoff4);
    else             mf_quant_q8(hn, K, ctx->mtp_xq, ctx->mtp_xs);

    int hot_n = (ctx->mtp_hot_N > 0 && ctx->mtp_hot_N < ctx->mtp_vocab) ? ctx->mtp_hot_N : ctx->mtp_vocab;
    {
        CixMtpHeadArg ha = { ctx, 0, hot_n };
        cix_exec_dispatch(ctx, cix_task_mtp_head, &ha);
    }

    float gmax = -3.4e38f;
    int32_t gid = 0;
    for (int t = 0; t < nt; t++) {
        if (ctx->ws[t].mtp_max > gmax) { gmax = ctx->ws[t].mtp_max; gid = ctx->ws[t].mtp_id; }
    }
    double gsum = 0.0;
    for (int t = 0; t < nt; t++) {
        float d = ctx->ws[t].mtp_max - gmax;
        if (d > -20.0f) gsum += ctx->ws[t].mtp_sum * (double)expf(d);
    }
    float prob = (gsum > 0.0) ? (float)(1.0 / gsum) : 1.0f;
    ctx->mtp_t2_total++;
    if (hot_n < ctx->mtp_vocab && prob < ctx->mtp_t2_thresh) {
        ctx->mtp_t2_scans++;
        float t1_max = gmax; int32_t t1_id = gid; double t1_sum = gsum;
        CixMtpHeadArg ha2 = { ctx, hot_n, ctx->mtp_vocab - hot_n };
        cix_exec_dispatch(ctx, cix_task_mtp_head, &ha2);
        gmax = t1_max; gid = t1_id;
        for (int t = 0; t < nt; t++) {
            if (ctx->ws[t].mtp_max > gmax) { gmax = ctx->ws[t].mtp_max; gid = ctx->ws[t].mtp_id; }
        }
        gsum = 0.0;
        {
            float d = t1_max - gmax;
            if (d > -20.0f) gsum += t1_sum * (double)expf(d);
        }
        for (int t = 0; t < nt; t++) {
            float d = ctx->ws[t].mtp_max - gmax;
            if (d > -20.0f) gsum += ctx->ws[t].mtp_sum * (double)expf(d);
        }
        prob = (gsum > 0.0) ? (float)(1.0 / gsum) : 1.0f;
    }
    *out_id   = ctx->mtp_vocab_ids ? ctx->mtp_vocab_ids[gid] : gid;
    *out_prob = prob;
    ctx->mtp_last_ms = (now_s() - ctx->mtp_t0) * 1e3;
    if (out_ms) *out_ms = ctx->mtp_last_ms;
    cix_caller_pin_leave(&aff_guard);
    pthread_mutex_unlock(&ctx->pool_mu);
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
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    if (!ctx) return -1;
    if (!ctx->pool_ready && tripi_cix_ctx_init_pool(ctx, 7, NULL) != 0) return -1;
    if (cix_mtp_head_init(ctx, vocab, H, head_wq, head_ws) != 0) return -1;

    ctx->use_mtp_full = 0;
    ctx->mf_vocab = vocab; ctx->mf_H = H; ctx->mf_H_out = H_out; ctx->mf_NH = NH;
    ctx->mf_FF = FF; ctx->mf_W_swa = W_swa; ctx->mf_eps = eps; ctx->mf_tmax = tmax;
    ctx->mf_emb_wq = emb_wq;
    ctx->mf_emb_ws = emb_ws;

    int oom = 0;
    ctx->mf_pre_wq  = alloc_copy64(pre_wq,  (size_t)H * (2 * H_out));
    ctx->mf_pre_ws  = alloc_copy64(pre_ws,  (size_t)H * (2 * H_out / 32) * 2);
    ctx->mf_post_wq = alloc_copy64(post_wq, (size_t)H_out * H);
    ctx->mf_post_ws = alloc_copy64(post_ws, (size_t)H_out * (H / 32) * 2);
    ctx->mf_w_out   = alloc_copy64(w_out,   (size_t)H * 4);
    ctx->mf_cs_loc  = alloc_copy64(cs_loc,  (size_t)tmax * 256 * 4);
    ctx->mf_cs_glo  = alloc_copy64(cs_glo,  (size_t)tmax * 512 * 4);
    if (!ctx->mf_pre_wq || !ctx->mf_pre_ws || !ctx->mf_post_wq || !ctx->mf_post_ws ||
        !ctx->mf_w_out || !ctx->mf_cs_loc || !ctx->mf_cs_glo) oom = 1;

    memset(ctx->mf_L, 0, sizeof(ctx->mf_L));
    for (int l = 0; l < 4 && !oom; l++) {
        int hd = layers[l].hd, qn = NH * hd;
        ctx->mf_L[l].hd = hd; ctx->mf_L[l].is_swa = layers[l].is_swa;
        ctx->mf_L[l].q_wq  = alloc_copy64(layers[l].q_wq,  (size_t)qn * H);
        ctx->mf_L[l].q_ws  = alloc_copy64(layers[l].q_ws,  (size_t)qn * (H / 32) * 2);
        ctx->mf_L[l].o_wq  = alloc_copy64(layers[l].o_wq,  (size_t)H * qn);
        ctx->mf_L[l].o_ws  = alloc_copy64(layers[l].o_ws,  (size_t)H * (qn / 32) * 2);
        ctx->mf_L[l].gu_wq = alloc_copy64(layers[l].gu_wq, (size_t)(2 * FF) * H);
        ctx->mf_L[l].gu_ws = alloc_copy64(layers[l].gu_ws, (size_t)(2 * FF) * (H / 32) * 2);
        ctx->mf_L[l].dn_wq = alloc_copy64(layers[l].dn_wq, (size_t)H * FF);
        ctx->mf_L[l].dn_ws = alloc_copy64(layers[l].dn_ws, (size_t)H * (FF / 32) * 2);
        ctx->mf_L[l].w_in    = alloc_copy64(layers[l].w_in,    (size_t)H * 4);
        ctx->mf_L[l].qnw     = alloc_copy64(layers[l].qnw,     (size_t)hd * 4);
        ctx->mf_L[l].w_ffn   = alloc_copy64(layers[l].w_ffn,   (size_t)H * 4);
        ctx->mf_L[l].wv_attn = alloc_copy64(layers[l].wv_attn, (size_t)(H + 1) * 4);
        ctx->mf_L[l].wv_ffw  = alloc_copy64(layers[l].wv_ffw,  (size_t)(H + 1) * 4);
        if (!ctx->mf_L[l].q_wq || !ctx->mf_L[l].q_ws || !ctx->mf_L[l].o_wq || !ctx->mf_L[l].o_ws ||
            !ctx->mf_L[l].gu_wq || !ctx->mf_L[l].gu_ws || !ctx->mf_L[l].dn_wq || !ctx->mf_L[l].dn_ws ||
            !ctx->mf_L[l].w_in || !ctx->mf_L[l].qnw || !ctx->mf_L[l].w_ffn ||
            !ctx->mf_L[l].wv_attn || !ctx->mf_L[l].wv_ffw) {
            oom = 1;
        }
    }

    ctx->mf_k_loc = oom ? NULL : aligned_alloc(64, (size_t)(W_swa + 32) * 256 * 4);
    ctx->mf_v_loc = oom ? NULL : aligned_alloc(64, (size_t)(W_swa + 32) * 256 * 4);
    ctx->mf_k_glo = oom ? NULL : aligned_alloc(64, (size_t)tmax * 512 * 4);
    ctx->mf_v_glo = oom ? NULL : aligned_alloc(64, (size_t)tmax * 512 * 4);
    if (!ctx->mf_k_loc || !ctx->mf_v_loc || !ctx->mf_k_glo || !ctx->mf_v_glo) oom = 1;

    if (oom) {
        free(ctx->mf_pre_wq); free(ctx->mf_pre_ws); free(ctx->mf_post_wq); free(ctx->mf_post_ws);
        free(ctx->mf_w_out); free(ctx->mf_cs_loc); free(ctx->mf_cs_glo);
        ctx->mf_pre_wq = NULL; ctx->mf_pre_ws = NULL; ctx->mf_post_wq = NULL; ctx->mf_post_ws = NULL;
        ctx->mf_w_out = NULL; ctx->mf_cs_loc = NULL; ctx->mf_cs_glo = NULL;
        for (int l = 0; l < 4; l++) {
            free(ctx->mf_L[l].q_wq); free(ctx->mf_L[l].q_ws); free(ctx->mf_L[l].o_wq); free(ctx->mf_L[l].o_ws);
            free(ctx->mf_L[l].gu_wq); free(ctx->mf_L[l].gu_ws); free(ctx->mf_L[l].dn_wq); free(ctx->mf_L[l].dn_ws);
            free(ctx->mf_L[l].w_in); free(ctx->mf_L[l].qnw); free(ctx->mf_L[l].w_ffn);
            free(ctx->mf_L[l].wv_attn); free(ctx->mf_L[l].wv_ffw);
        }
        memset(ctx->mf_L, 0, sizeof(ctx->mf_L));
        free(ctx->mf_k_loc); free(ctx->mf_v_loc); free(ctx->mf_k_glo); free(ctx->mf_v_glo);
        ctx->mf_k_loc = NULL; ctx->mf_v_loc = NULL; ctx->mf_k_glo = NULL; ctx->mf_v_glo = NULL;
        ctx->use_mtp_full = 0;
        return -1;
    }
    ctx->use_mtp_full = 1;
    return 0;
}

int tripi_mtp_full_chain(int32_t start_tok, const float *h_init, int pos_P, int kmax, float tau,
                        const void *kc_loc_va, const void *vc_loc_va, int ring_loc,
                        const void *kc_glo_va, const void *vc_glo_va, int kv_is_f16,
                        int32_t *out_toks, float *out_probs,
                        double *out_kv_ms, double *out_body_ms, double *out_head_ms) {
    TriPiCixCtx *ctx = cix_default_ctx_peek();
    if (!ctx || !ctx->use_mtp_full) return 0;
    pthread_mutex_lock(&ctx->pool_mu);
    ctx->mf_cur_tok   = start_tok;
    memcpy(ctx->mf_h_cur, h_init, (size_t)ctx->mf_H_out * 4);
    ctx->mf_pos_P     = pos_P;
    ctx->mf_kmax      = kmax;
    ctx->mf_tau       = tau;
    ctx->mf_kc_loc_va = kc_loc_va;
    ctx->mf_vc_loc_va = vc_loc_va;
    ctx->mf_ring_loc  = ring_loc;
    ctx->mf_kc_glo_va = kc_glo_va;
    ctx->mf_vc_glo_va = vc_glo_va;
    ctx->mf_kv_is_f16 = kv_is_f16;
    ctx->mf_out_toks  = out_toks;
    ctx->mf_out_probs = out_probs;
    ctx->mf_n_out     = 0;
    ctx->mf_stop      = 0;
    int lo_loc        = pos_P - (ctx->mf_W_swa - 1);
    if (lo_loc < 0) lo_loc = 0;
    ctx->mf_lo_loc    = lo_loc;
    ctx->mf_T_loc     = pos_P - lo_loc;
    ctx->mf_T_glo     = pos_P;

    TriPiExecAffGuard aff_guard;
    cix_caller_pin_enter(ctx, &aff_guard);
    driver_run_mtp_full_chain(ctx);
    cix_caller_pin_leave(&aff_guard);

    int n_out_copy = ctx->mf_n_out;
    if (out_kv_ms)   *out_kv_ms   = ctx->mf_kv_ms;
    if (out_body_ms) *out_body_ms = ctx->mf_body_ms;
    if (out_head_ms) *out_head_ms = ctx->mf_head_ms;
    pthread_mutex_unlock(&ctx->pool_mu);
    return n_out_copy;
}

double tripi_cix_ctx_bench_gemm(TriPiCixCtx *ctx, const uint8_t *w_packed, int fmt, int N, int K, int M,
                                const float *x_f32, float *out_f32, int reps) {
    if (!ctx) return -1.0;
    int nb = K / 32, mpairs = (M + 1) / 2, rt = (M <= 4) ? 1 : 2;
    int ng = (N + 47) / 48, gstride = 1152;
    float *ct = aligned_alloc(64, (size_t)ng * gstride * 4);
    if (!ct) return -1.0;
    memset(ct, 0, (size_t)ng * gstride * 4);

    pthread_mutex_lock(&ctx->pool_mu);
    if (!ctx->pool_ready && tripi_cix_ctx_init_pool_locked(ctx, 7, NULL) != 0) {
        pthread_mutex_unlock(&ctx->pool_mu);
        free(ct);
        return -1.0;
    }
    int8_t xq[8][MAX_K_CHAIN];
    memset(xq, 0, sizeof(xq));
    memset(ctx->chain_xs, 0, (size_t)8 * nb * 4);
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
                int8_t *dst = ctx->chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
                for (int c = 0; c < 4; c++) {
                    memcpy(dst + c * 16 + 0, xq[mp * 2] + b * 32 + c * 8, 8);
                    memcpy(dst + c * 16 + 8, xq[mp * 2 + 1] + b * 32 + c * 8, 8);
                }
            }
            for (int g = 0; g < n_g128; g++) {
                float *xu = ctx->chain_xs_us + ((size_t)mp * n_g128 + g) * 4;
                xu[0] = sc_g[mp * 2][g]; xu[1] = sc_g[mp * 2 + 1][g]; xu[2] = xu[0]; xu[3] = xu[1];
                float *xsm = ctx->chain_xsum_us + ((size_t)mp * n_g128 + g) * 4;
                xsm[0] = -8.0f * sum_g[mp * 2][g]; xsm[1] = -8.0f * sum_g[mp * 2 + 1][g]; xsm[2] = xsm[0]; xsm[3] = xsm[1];
            }
        }
    } else {
        for (int m = 0; m < M; m++) mf_quant_q8(x_f32 + (size_t)m * K, K, xq[m], ctx->chain_xs + (size_t)m * nb);
        for (int b = 0; b < nb; b++) {
            for (int mp = 0; mp < mpairs; mp++) {
                int8_t *dst = ctx->chain_xq_i8mm + ((size_t)mp * nb + b) * 64;
                for (int c = 0; c < 4; c++) {
                    memcpy(dst + c * 16 + 0, xq[mp * 2] + b * 32 + c * 8, 8);
                    memcpy(dst + c * 16 + 8, xq[mp * 2 + 1] + b * 32 + c * 8, 8);
                }
                float *xv = ctx->chain_xs_vec + ((size_t)mp * nb + b) * 4;
                xv[0] = ctx->chain_xs[(size_t)(mp * 2) * nb + b];
                xv[1] = xv[0];
                xv[2] = ctx->chain_xs[(size_t)(mp * 2 + 1) * nb + b];
                xv[3] = xv[2];
                if (fmt == 2) {
                    float *xu = ctx->chain_xs_us + ((size_t)mp * nb + b) * 4;
                    xu[0] = xv[0]; xu[1] = xv[2]; xu[2] = xv[0]; xu[3] = xv[2];
                    const int8_t *x0 = xq[mp * 2] + b * 32, *x1 = xq[mp * 2 + 1] + b * 32;
                    int32_t s0_i = vaddlvq_s8(vld1q_s8(x0)) + vaddlvq_s8(vld1q_s8(x0 + 16));
                    int32_t s1_i = vaddlvq_s8(vld1q_s8(x1)) + vaddlvq_s8(vld1q_s8(x1 + 16));
                    float *xsm = ctx->chain_xsum_us + ((size_t)mp * nb + b) * 4;
                    xsm[0] = (float)s0_i * xv[0]; xsm[1] = (float)s1_i * xv[2]; xsm[2] = xsm[0]; xsm[3] = xsm[1];
                }
            }
        }
    }

    TriPiChainStep st = { (const int8_t *)w_packed, NULL, NULL, ct, K, 0, N, gstride, M, rt, 2, fmt, -1, 0, 0, 0, 1 };
    CixChainStepArg step_arg = { ctx, &st };
    TriPiExecAffGuard aff_guard;
    cix_caller_pin_enter(ctx, &aff_guard);
    cix_exec_dispatch(ctx, cix_task_chain_comp, &step_arg);
    double t0 = now_s();
    for (int i = 0; i < reps; i++) cix_exec_dispatch(ctx, cix_task_chain_comp, &step_arg);
    double dt_ms = (now_s() - t0) * 1e3 / (double)reps;
    cix_caller_pin_leave(&aff_guard);
    pthread_mutex_unlock(&ctx->pool_mu);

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

double tripi_bench_gemm(const uint8_t *w_packed, int fmt, int N, int K, int M,
                       const float *x_f32, float *out_f32, int reps) {
    return tripi_cix_ctx_bench_gemm(cix_default_ctx_get_or_create(), w_packed, fmt, N, K, M, x_f32, out_f32, reps);
}

#include "tripi_dflash2.inc"
#include "tripi_gpu_v4.inc"

static void cix_ctx_destroy_after_shb_begin(TriPiCixCtx *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->pool_mu);
    tripi_dflash2_free_ctx(ctx);
    tripi_zaya_draft_free_ctx(ctx);

    if (ctx->pool_ready) {
        if (ctx->prep_a520_ready) {
            __atomic_store_n(&ctx->prep_a520_epoch, -1, __ATOMIC_RELEASE);
            syscall(SYS_futex, &ctx->prep_a520_epoch, FUTEX_WAKE_PRIVATE, 3, NULL, NULL, 0);
            for (int i = 0; i < 3; i++) pthread_join(ctx->prep_a520_threads[i], NULL);
            ctx->prep_a520_ready = 0;
        }
        if (ctx->vk_thr_ready) {
            ctx->vk_step_idx = -1;
            __atomic_store_n(&ctx->vk_chain_active, -1, __ATOMIC_RELEASE);
            __atomic_fetch_add(&ctx->vk_step_gen, 1, __ATOMIC_RELEASE);
            syscall(SYS_futex, &ctx->vk_chain_active, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
            pthread_join(ctx->vk_thread, NULL);
            ctx->vk_thr_ready = 0;
        }
        if (ctx->nt_a520 > 0) {
            dispatch_a520(ctx, A520_JOB_STOP);
            for (int i = 0; i < ctx->nt_a520; i++) pthread_join(ctx->a520_threads[i], NULL);
            if (ctx->head_a520_quads + ctx->head_a720_quads > 0) {
                fprintf(stderr, "[tripi_hetero] 11-core HEAD work-stealing: 4x A520 stole %llu / %llu quads (%.1f%%)\n",
                        (unsigned long long)ctx->head_a520_quads,
                        (unsigned long long)(ctx->head_a520_quads + ctx->head_a720_quads),
                        100.0 * (double)ctx->head_a520_quads / (double)(ctx->head_a520_quads + ctx->head_a720_quads));
            }
            ctx->nt_a520 = 0;
        }
        if (ctx->async_ready) {
            dispatch_async(ctx, ASYNC_JOB_STOP);
            pthread_join(ctx->async_thread, NULL);
            ctx->async_ready = 0;
        }
        if (ctx->exec) {
            cix_exec_destroy_preserve_aff(ctx);
        }
        if (ctx->dn_blks_total > 0) {
            fprintf(stderr, "[tripi_hetero] Magnitude GeGLU dn block sparsity (thresh=%.3f): skipped %llu / %llu (%.1f%%)\n",
                    ctx->dn_sparse_thresh, (unsigned long long)ctx->dn_blks_skipped, (unsigned long long)ctx->dn_blks_total,
                    100.0 * (double)ctx->dn_blks_skipped / (double)ctx->dn_blks_total);
        }
        free(ctx->chain_xq_i8mm); free(ctx->chain_xs); free(ctx->chain_xs_vec);
        free(ctx->chain_xs_us); free(ctx->chain_xsum_us); free(ctx->chain_blk_skip);
        ctx->pool_ready = 0;
    }
    free(ctx->head_h_norm);
    ctx->head_h_norm = NULL;
    ctx->head_h_norm_cap = 0;
    if (ctx->use_cpu_head) {
        if (!ctx->cpu_head_borrowed) {
            free(ctx->cpu_head_wq_flat); free(ctx->cpu_head_w4); free(ctx->cpu_head_ws);
        }
        free(ctx->cpu_head_xq_flat); free(ctx->cpu_head_xq_i8mm); free(ctx->cpu_head_xs); free(ctx->cpu_head_xs_vec);
        free(ctx->cpu_head_xs_us); free(ctx->cpu_head_xsum_us);
    }
    if (ctx->use_mtp) {
        free(ctx->mtp_w_packed);
        free(ctx->mtp_vocab_ids);
    }
    if (ctx->use_mtp_full) {
        free(ctx->mf_pre_wq); free(ctx->mf_pre_ws); free(ctx->mf_post_wq); free(ctx->mf_post_ws);
        free(ctx->mf_w_out); free(ctx->mf_cs_loc); free(ctx->mf_cs_glo);
        for (int l = 0; l < 4; l++) {
            free(ctx->mf_L[l].q_wq); free(ctx->mf_L[l].q_ws); free(ctx->mf_L[l].o_wq); free(ctx->mf_L[l].o_ws);
            free(ctx->mf_L[l].gu_wq); free(ctx->mf_L[l].gu_ws); free(ctx->mf_L[l].dn_wq); free(ctx->mf_L[l].dn_ws);
            free(ctx->mf_L[l].w_in); free(ctx->mf_L[l].qnw); free(ctx->mf_L[l].w_ffn);
            free(ctx->mf_L[l].wv_attn); free(ctx->mf_L[l].wv_ffw);
        }
        free(ctx->mf_k_loc); free(ctx->mf_v_loc); free(ctx->mf_k_glo); free(ctx->mf_v_glo);
    }
    if (ctx->vk_ready && ctx->vk) {
        pthread_mutex_lock(&ctx->shb_mu);
        int shb_faulted = ctx->gpu_shb.faulted;
        pthread_mutex_unlock(&ctx->shb_mu);
        int v4_faulted = shb_faulted ||
                         __atomic_load_n(&ctx->gpu_attn.faulted, __ATOMIC_ACQUIRE) ||
                         __atomic_load_n(&ctx->gpu_sh.faulted, __ATOMIC_ACQUIRE) ||
                         __atomic_load_n(&ctx->gpu_anima.faulted, __ATOMIC_ACQUIRE);
        if (v4_faulted) {
            cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, 0,
                                     "tripi_gpu_v4 subsystem faulted prior to shutdown");
        }
        int gpu_wedged = __atomic_load_n(&ctx->gc_faulted, __ATOMIC_ACQUIRE) ||
                         __atomic_load_n(&ctx->gpu_head_faulted, __ATOMIC_ACQUIRE) ||
                         v4_faulted ||
                         tripi_vk_ctx_is_faulted(ctx->vk) ||
                         (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u);
        if (gpu_wedged) {
            /* S2 safety: never call vkDeviceWaitIdle() or free potentially live GPU buffers
             * after a GPU timeout/fault. Latch ctx->vk faulted so tripi_vk_ctx_destroy() skips
             * Vulkan teardown while freeing the host TriPiVkContext struct cleanly. */
            if (!tripi_vk_ctx_is_faulted(ctx->vk)) {
                tripi_vk_ctx_record_fault(ctx->vk, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, 0,
                                          "quarantined prior to teardown");
            }
            fprintf(stderr,
                    "[tripi_cix] skipping Vulkan teardown while GPU is quarantined (fault_mask=0x%x)\n",
                    (unsigned)__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE));
            if (ctx->use_gpu_chain) {
                for (int c = 0; c < ctx->gc_cb_ncache; c++) free(ctx->gc_cb_cache[c].cbs);
            }
            for (uint32_t l = 0; l < G_SHB_MAX_LAYERS; l++) {
                free(ctx->gpu_shb.gate_inp[l]);
                ctx->gpu_shb.gate_inp[l] = NULL;
            }
            tripi_vk_ctx_destroy(ctx->vk);
            ctx->vk = NULL;
            ctx->vk_ready = 0;
        } else {
            cix_gpu_attn_free(ctx);
            cix_gpu_anima_attn_free(ctx);
            cix_gpu_shared_free(ctx);
            cix_gpu_shared_bank_free(ctx);
            tripi_vk_ctx_lock_queue(ctx->vk);
            vkDeviceWaitIdle(ctx->vkh.dev);
            tripi_vk_ctx_unlock_queue(ctx->vk);
            if (ctx->use_gpu) {
                if (ctx->fence) {
                    vkDestroyFence(ctx->vkh.dev, ctx->fence, NULL);
                    ctx->fence = VK_NULL_HANDLE;
                }
                VPipe *ps[5] = { &ctx->pipe_m1, &ctx->pipe_m4, &ctx->pipe_m8, &ctx->pipe_red, &ctx->pipe_hnop };
                for (int i = 0; i < 5; i++) free_vpipe(ctx, ps[i]);
                VBuf *bs[9] = { &ctx->b_wq, &ctx->b_ws, &ctx->b_xq, &ctx->b_xs, &ctx->b_omax, &ctx->b_oid, &ctx->b_fmax, &ctx->b_fid, &ctx->b_hflag };
                for (int i = 0; i < 9; i++) free_vbuf(ctx, bs[i]);
            }
            if (ctx->use_gpu_chain) {
                for (int c = 0; c < ctx->gc_cb_ncache; c++) free(ctx->gc_cb_cache[c].cbs);
                if (ctx->gc_fence) {
                    vkDestroyFence(ctx->vkh.dev, ctx->gc_fence, NULL);
                    ctx->gc_fence = VK_NULL_HANDLE;
                }
                VPipe *gps[6] = { &ctx->gc_pipe_gu, &ctx->gc_pipe_dn, &ctx->gc_pipe_gu_ws48, &ctx->gc_pipe_dn_ws48, &ctx->gc_pipe_skred, &ctx->gc_pipe_nop };
                for (int i = 0; i < 6; i++) free_vpipe(ctx, gps[i]);
                VBuf *gbs[7] = { &ctx->gc_wq, &ctx->gc_ws, &ctx->gc_xq, &ctx->gc_xs, &ctx->gc_part, &ctx->gc_out, &ctx->gc_flag };
                for (int i = 0; i < 7; i++) free_vbuf(ctx, gbs[i]);
            }
            tripi_vk_ctx_destroy(ctx->vk);
            ctx->vk = NULL;
            ctx->vk_ready = 0;
        }
    }
    pthread_mutex_unlock(&ctx->pool_mu);
    tripi_gpu_shared_bank_end_shutdown(ctx);
    pthread_mutex_destroy(&ctx->vk_init_mu);
    pthread_mutex_destroy(&ctx->anima_mu);
    pthread_mutex_destroy(&ctx->sh_mu);
    pthread_mutex_destroy(&ctx->attn_mu);
    pthread_mutex_destroy(&ctx->shb_mu);
    pthread_mutex_destroy(&ctx->pool_mu);
    free(ctx);
}

TriPiCixCtx *tripi_cix_ctx_create(int n_threads, const int *cpu_ids) {
    TriPiCixCtx *ctx = tripi_cix_ctx_create_raw();
    if (!ctx) return NULL;
    if (n_threads > 0) {
        if (tripi_cix_ctx_init_pool(ctx, n_threads, cpu_ids) != 0) {
            tripi_cix_ctx_destroy(ctx);
            return NULL;
        }
    }
    return ctx;
}

void tripi_cix_ctx_destroy(TriPiCixCtx *ctx) {
    if (!ctx) return;
    if (tripi_gpu_shared_bank_begin_shutdown(ctx) != 0) {
        return;
    }
    cix_ctx_destroy_after_shb_begin(ctx);
}

void tripi_shutdown(void) {
    /* P0-2: Atomically check-and-defer under g_default_cix_mu -> ctx->shb_mu so no
     * TOCTOU race can lose a deferred shutdown or allow a new bank claim mid-teardown. */
    pthread_mutex_lock(&g_default_cix_mu);
    TriPiCixCtx *ctx = g_default_cix;
    if (!ctx) {
        pthread_mutex_unlock(&g_default_cix_mu);
        return;
    }
    if (tripi_gpu_shared_bank_begin_shutdown(ctx) != 0) {
        pthread_mutex_unlock(&g_default_cix_mu);
        return;
    }
    g_default_cix = NULL;
    pthread_mutex_unlock(&g_default_cix_mu);
    cix_ctx_destroy_after_shb_begin(ctx);
}
