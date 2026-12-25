// =========================================================================
// 100% Native C/NEON/ARMv9.2 USMMLA DFlash2 Block-Diffusion Speculative Drafter
// Shares TriPi's persistent 7-thread Cortex-A720 worker pool (0 extra threads,
// 1 single futex wakeup per 7-token draft block!).
//
// Supports 3 weight formats for the 5-layer body + fc + head:
//   fmt = 0 : Q8_i8mm4 (8.5 bpw, lossless Q8_0)
//   fmt = 1 : Q4_g128  (4.125 bpw, ~92 MB body -> ~3.5 ms M=8!)
//   fmt = 2 : Q4_g32   (5.0 bpw, exact lossless Q4_K -> ~4.5 ms M=8!)
// =========================================================================

#define DF_MAX_NL   8
#define DF_MAX_H    8192
#define DF_MAX_FF   20480
#define DF_MAX_K    32768
#define DF_MAX_B    16
#define DF_MAX_TOPK 32
#define DF_MAX_RANK 512

typedef struct {
    int   active;
    int   is_dspark, n_aux, swa_causal, sample_from_anchor, mk_fmt;
    int   nl, H, FF, NH, NKV, HD, B, conv_g, rank, topk, W_swa, tmax;
    int   body_fmt;     // 0=Q8_i8mm4, 1=Q4_g128, 2=Q4_g32
    int   head_fmt;     // 0=Q8_i8mm4, 1=Q4_g128, 2=Q4_g32
    int   head_N;       // number of rows in draft head (262144 full or e.g. 66036 hot-vocab!)
    int32_t *head_ids;  // NULL if identity 0..head_N-1, else mapping [head_N] -> global vocab ID
    int32_t mask_id;
    float eps, emb_scale;
    int   is_swa[DF_MAX_NL];

    // Weights (packed for ARMv9.2 i8mm / usmmla)
    uint8_t *fc_w;         // [H, 4*H]
    float   *enc_norm;     // [H]
    float   *out_norm;     // [H]
    uint8_t *head_w;       // [head_N, H]
    uint8_t *sel_hid_w;    // [rank, H] (always Q8_i8mm4 for zero overhead, 0.4 MB)

    // Raw Q8_0 target embeddings (borrowed pointer from target GGUF, 0 extra RAM)
    const int8_t   *emb_wq;
    const uint16_t *emb_ws;
    float           emb_mask[DF_MAX_H] __attribute__((aligned(64)));

    // Raw Q8_0 CandidateSelector codebooks [vocab, rank] (borrowed/copied)
    int             has_selector;
    const int8_t   *sel_pred_wq;
    const uint16_t *sel_pred_ws;
    const int8_t   *sel_succ_wq;
    const uint16_t *sel_succ_ws;

    // DSpark MarkovHead (W1 raw Q8 [262144, rank] + W2 packed OR raw Q8 for exact Cauchy-Schwarz pruning!) + ConfidenceHead
    const int8_t   *mk_w1_wq;
    const uint16_t *mk_w1_ws;
    uint8_t        *mk_w2_w;
    const int8_t   *mk_w2_wq;
    const uint16_t *mk_w2_ws;
    float          *mk_w2_norm;    // [head_N] exact L2 norm of each W2 row (128 KB, fits in L2!)
    float          *mk_w2_blk_max_norm; // [mk_n_blk] coarse 64-row block max W2 norm (2 KB, L1!)
    float          *dspark_blk_max_bl;  // [B, mk_n_blk] coarse 64-row block max unary logit (16 KB, L1!)
    int             mk_n_blk;           // head_N / 64
    int8_t          unary_valid[DF_MAX_B];
    int32_t         unary_topi[DF_MAX_B][MAX_THREADS][4];
    float          *conf_w;
    float           conf_b;
    float          *dspark_logits; // [B, head_N] (e.g. 8 x 32000 = 1.0 MB)
    float           mk_pe[DF_MAX_RANK] __attribute__((aligned(64)));
    float           mk_pe_sc[DF_MAX_RANK / 32] __attribute__((aligned(16)));
    const int8_t   *mk_pe_q8;
    float           mk_pe_norm;
    int32_t         mk_seed_id;
    float           mk_seed_val;
    float           mk_best_v[MAX_THREADS];
    int32_t         mk_best_i[MAX_THREADS];
    float           mk_topv[MAX_THREADS][4];
    int32_t         mk_topi[MAX_THREADS][4];
    float           mk_seed_k_val;
    int32_t         mk_prev_tok;

    // Dynamic Best-First Markov Tree state (max_nodes <= 12)
    int             tree_max_nodes, tree_k;
    float           tree_tau, tree_conf_pow;
    volatile int    tree_n_nodes, tree_exp_node, tree_exp_bi;
    int32_t        *out_tree_parent;
    int32_t        *out_tree_depth;
    uint32_t       *out_tree_masks;
    float           last_tree_cf[12];
    float           last_tree_m01[12];
    float           last_tree_gap[12];
    int32_t         last_tree_rank[12];
    int32_t         last_tree_side[12];
    float           last_tree_mkd[12];
    float           last_tree_uagree[12];
    float           last_tree_ent[12];
    float           last_tree_carry[12];
    int32_t         carry_toks[DF_MAX_B];
    float           carry_alpha;
    int32_t         tree_cal_on;
    float           tree_cal_w0[6];
    float           tree_cal_ws[6];
    float           tree_lt_w0[10];
    float           tree_lt_ws[10];

    struct {
        float   *attn_norm, *ffn_norm, *q_norm, *k_norm;
        float   *attn_conv_base; // [2, 2, H]
        float   *ffn_conv_base;  // [2, 2, H]
        uint8_t *attn_conv_w;    // [384, H]
        uint8_t *ffn_conv_w;     // [384, H]
        uint8_t *qkv_w;          // [NH*HD + 2*NKV*HD, H] = [2560, 1536]
        uint8_t *o_w;            // [H, NH*HD]
        uint8_t *gu_w;           // [2*FF, H]
        uint8_t *dn_w;           // [H, FF]
    } L[DF_MAX_NL];

    // Precomputed RoPE tables [tmax + 16, HD]
    float *rope_cos;
    float *rope_sin;

    // Persistent target-context KV cache in native ARMv9 FP16 [NL][tmax + 16][NKV * HD] (2x smaller, 2x less KV BW!)
    __fp16 *k_cache[DF_MAX_NL];
    __fp16 *v_cache[DF_MAX_NL];
    int     ctx_len;
    // Multi-slot KV cache bank (O(1) pointer swap for B=1..8 continuous batched DFlash2/DSpark!)
#define DF_MAX_SLOTS 8
    int     cur_slot;
    int     slot_alloc[DF_MAX_SLOTS];
    int     slot_ctx_len[DF_MAX_SLOTS];
    int32_t slot_carry_toks[DF_MAX_SLOTS][DF_MAX_B];
    float   slot_carry_alpha[DF_MAX_SLOTS];
    __fp16 *slot_k_cache[DF_MAX_SLOTS][DF_MAX_NL];
    __fp16 *slot_v_cache[DF_MAX_SLOTS][DF_MAX_NL];

    // Scratch buffers (64B aligned, allocated once)
    float  *x_buf;      // [B, H]
    float  *h_buf;      // [B, H]
    float  *h2_buf;     // [B, H]
    float  *conv_k;     // [B, 384]
    float  *qkv_buf;    // [B, 2560]
    float  *attn_buf;   // [B, H]
    float  *gu_buf;     // [B, 2*FF]
    float  *act_buf;    // [B, FF]
    float  *fc_buf;     // [B, H]
    float  *kv_tmp;     // [B, 2*NKV*HD]
    float  *proj_h;     // [B, rank]
    float  *attn_scores; // [MAX_THREADS, 3, tmax + B + 32] dynamic scratch (safe for 4K-32K+!)
    int     attn_scores_stride;

    // Quantized activation scratch for df_gemm (M <= 8, K <= 6144)
    int8_t *xq_i8mm;    // [4 mpairs, 6144/32, 64]
    float  *xs_vec;     // [4 mpairs, 6144/32, 4]
    float  *xs_us;      // [4 mpairs, 6144/32, 4]
    float  *xsum_us;    // [4 mpairs, 6144/32, 4]

    // Per-worker top-K buffers for 7 draft rows + 2-tier Hot/Cold state
    float   w_topv[MAX_THREADS][DF_MAX_B][DF_MAX_TOPK];
    int32_t w_topi[MAX_THREADS][DF_MAX_B][DF_MAX_TOPK];
    float   tier1_v[DF_MAX_B][DF_MAX_TOPK];
    int32_t tier1_i[DF_MAX_B][DF_MAX_TOPK];
    int     head_hot_N;       // 0 = single-tier full scan; >0 = Tier 1 [0..head_hot_N), Tier 2 [head_hot_N..head_N)
    float   tier2_thresh;     // rows with Tier-1 top1_prob < tier2_thresh trigger selective Tier-2 cold scan
    int     cold_map[DF_MAX_B];
    int     n_cold;
    uint64_t tier2_rows_scanned, tier2_rows_total;

    // Call parameters & sense-reversing barrier
    volatile int bar_cnt, bar_sense;
    int          job_mode;      // 0 = append_ctx only, 1 = append_ctx + draft_block
    const float *in_aux;        // [in_n_aux, 4*H]
    int          in_n_aux;
    int          in_ctx_pos0;
    int32_t      in_anchor_tok;
    int          in_anchor_pos;
    int          in_n_draft;
    int          in_B_run;
    int          in_use_selector;
    int32_t     *out_toks;      // [n_draft]
    int32_t     *out_unary;     // [n_draft]
    float       *out_probs;     // [n_draft]
    double       t_ctx_ms, t_body_ms, t_head_ms, t_sel_ms;
} DFlash2State;

static DFlash2State g_default_DF;
static _Thread_local DFlash2State *g_cur_DF = &g_default_DF;
#define DF (*g_cur_DF)

static void tripi_dflash2_free(void);

static void *tripi_cix_dflash2_ctx_current(void) {
    return (g_cur_DF == &g_default_DF) ? NULL : (void *)g_cur_DF;
}
void *tripi_cix_dflash2_ctx_create(void) {
    void *p = NULL;
    if (posix_memalign(&p, 64, sizeof(DFlash2State)) != 0 || !p) return NULL;
    memset(p, 0, sizeof(DFlash2State));
    return p;
}
void *tripi_cix_dflash2_ctx_bind(void *ctx) {
    void *prev = (g_cur_DF == &g_default_DF) ? NULL : (void *)g_cur_DF;
    g_cur_DF = ctx ? (DFlash2State *)ctx : &g_default_DF;
    return prev;
}
void tripi_cix_dflash2_ctx_destroy(void *ctx) {
    if (!ctx) return;
    void *prev = tripi_cix_dflash2_ctx_bind(ctx);
    tripi_dflash2_free();
    tripi_cix_dflash2_ctx_bind(prev == ctx ? NULL : prev);
    free(ctx);
}

static inline void df_barrier(int *local_sense) {
    *local_sense ^= 1;
    int s = *local_sense;
    if (__atomic_add_fetch(&DF.bar_cnt, 1, __ATOMIC_ACQ_REL) == S.nt) {
        __atomic_store_n(&DF.bar_cnt, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&DF.bar_sense, s, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&DF.bar_sense, __ATOMIC_ACQUIRE) != s) {
            __asm__ volatile("yield" ::: "memory");
        }
    }
}

static inline void df_rms_norm_row(const float *x, const float *w, int K, float eps, float *y) {
    float32x4_t vss0 = vdupq_n_f32(0), vss1 = vdupq_n_f32(0);
    for (int i = 0; i < K; i += 8) {
        float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4);
        vss0 = vfmaq_f32(vss0, a, a);
        vss1 = vfmaq_f32(vss1, b, b);
    }
    float ss = vaddvq_f32(vaddq_f32(vss0, vss1));
    float inv = 1.0f / sqrtf(ss / (float)K + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < K; i += 4) {
        vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    }
}

static inline void df_res_add_rms_norm_row(float *x, const float *h, const float *w, int K, float eps, float *y) {
    float32x4_t vss0 = vdupq_n_f32(0), vss1 = vdupq_n_f32(0);
    for (int i = 0; i < K; i += 8) {
        float32x4_t a = vaddq_f32(vld1q_f32(x + i),     vld1q_f32(h + i));
        float32x4_t b = vaddq_f32(vld1q_f32(x + i + 4), vld1q_f32(h + i + 4));
        vst1q_f32(x + i,     a);
        vst1q_f32(x + i + 4, b);
        vss0 = vfmaq_f32(vss0, a, a);
        vss1 = vfmaq_f32(vss1, b, b);
    }
    float ss = vaddvq_f32(vaddq_f32(vss0, vss1));
    float inv = 1.0f / sqrtf(ss / (float)K + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < K; i += 4) {
        vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    }
}

static inline void df_dequant_q8_row(const int8_t *wq, const uint16_t *ws, int row, int K, float scale, float *out) {
    int nb = K / 32;
    const int8_t *qr = wq + (size_t)row * K;
    const __fp16 *sr = (const __fp16 *)ws + (size_t)row * nb;
    for (int b = 0; b < nb; b++) {
        float sc = (float)sr[b] * scale;
        float32x4_t vsc = vdupq_n_f32(sc);
        const int8_t *qb = qr + b * 32;
        for (int j = 0; j < 32; j += 16) {
            int8x16_t q8 = vld1q_s8(qb + j);
            int16x8_t qlo = vmovl_s8(vget_low_s8(q8));
            int16x8_t qhi = vmovl_s8(vget_high_s8(q8));
            vst1q_f32(out + b * 32 + j +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))),  vsc));
            vst1q_f32(out + b * 32 + j +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vsc));
            vst1q_f32(out + b * 32 + j +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))),  vsc));
            vst1q_f32(out + b * 32 + j + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vsc));
        }
    }
}

static inline float32x4_t df_fast_expf4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.3762626647949f)), vdupq_n_f32(-87.3365447505531f));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r  = vfmsq_f32(x, fx, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(1.428606765330187045e-6f));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(8.3333333333e-3f), r, vdupq_n_f32(1.3888888889e-3f));
    p = vfmaq_f32(vdupq_n_f32(4.1666666667e-2f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.6666666667e-1f), r, p);
    p = vfmaq_f32(vdupq_n_f32(5.0000000000e-1f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    int32x4_t emm0 = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(emm0, 23)));
}

static inline void df_quant_q4_g128_pair_block(
    const float *xr0, const float *xr1, int mp, int g, int nb, int n_g128
) {
    int8_t q0[128] __attribute__((aligned(16)));
    int8_t q1[128] __attribute__((aligned(16)));
    float sc0 = 0.0f, sum0 = 0.0f, sc1 = 0.0f, sum1 = 0.0f;
    {
        float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < 128; j += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xr0 + j)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xr0 + j + 4)));
        }
        sc0 = vmaxvq_f32(vmaxq_f32(vmax0, vmax1)) / 127.0f;
        float inv = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
        float32x4_t vinv = vdupq_n_f32(inv);
        int32_t sa = 0;
        for (int j = 0; j < 128; j += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr0 + j +  0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr0 + j +  4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr0 + j +  8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr0 + j + 12), vinv));
            int8x16_t q16 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                        vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
            vst1q_s8(q0 + j, q16);
            sa += vaddlvq_s8(q16);
        }
        sum0 = (float)sa * sc0 * (-8.0f);
    }
    if (xr1) {
        float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < 128; j += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xr1 + j)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xr1 + j + 4)));
        }
        sc1 = vmaxvq_f32(vmaxq_f32(vmax0, vmax1)) / 127.0f;
        float inv = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
        float32x4_t vinv = vdupq_n_f32(inv);
        int32_t sa = 0;
        for (int j = 0; j < 128; j += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr1 + j +  0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr1 + j +  4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr1 + j +  8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr1 + j + 12), vinv));
            int8x16_t q16 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                        vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
            vst1q_s8(q1 + j, q16);
            sa += vaddlvq_s8(q16);
        }
        sum1 = (float)sa * sc1 * (-8.0f);
    } else {
        memset(q1, 0, 128);
    }
    for (int sb = 0; sb < 4; sb++) {
        int b = g * 4 + sb;
        int8_t *dst = DF.xq_i8mm + ((size_t)mp * nb + b) * 64;
        for (int c = 0; c < 4; c++) {
            vst1_s8(dst + c * 16 + 0, vld1_s8(q0 + sb * 32 + c * 8));
            vst1_s8(dst + c * 16 + 8, vld1_s8(q1 + sb * 32 + c * 8));
        }
    }
    float *xu  = DF.xs_us   + ((size_t)mp * n_g128 + g) * 4;
    float *xsm = DF.xsum_us + ((size_t)mp * n_g128 + g) * 4;
    xu[0]  = sc0;  xu[1]  = sc1;  xu[2]  = sc0;  xu[3]  = sc1;
    xsm[0] = sum0; xsm[1] = sum1; xsm[2] = sum0; xsm[3] = sum1;
}

// Quantize x_f32 [M, K] into DF.xq_i8mm / DF.xs_vec / DF.xs_us / DF.xsum_us (all 7 threads for Q4_g128!)
static void df_quant_x_parallel(const float *x_f32, int M, int K, int fmt, int tid, int nt) {
    int nb = K / 32;
    int mpairs = (M + 1) / 2;

    if (fmt == 1) {
        int n_g128 = K / 128;
        int total_jobs = mpairs * n_g128;
        for (int job = tid; job < total_jobs; job += nt) {
            int mp = job / n_g128;
            int g  = job % n_g128;
            int m0 = mp * 2, m1 = m0 + 1;
            const float *xr0 = x_f32 + (size_t)m0 * K + g * 128;
            const float *xr1 = (m1 < M) ? (x_f32 + (size_t)m1 * K + g * 128) : NULL;
            df_quant_q4_g128_pair_block(xr0, xr1, mp, g, nb, n_g128);
        }
        return;
    }

    // fmt == 0 (Q8_i8mm4) or fmt == 2 (Q4_g32 affine): per-32 Q8 activations (supports K up to DF_MAX_K!)
    int8_t row0[DF_MAX_K] __attribute__((aligned(16)));
    int8_t row1[DF_MAX_K] __attribute__((aligned(16)));
    float sc0[DF_MAX_K / 32], sc1[DF_MAX_K / 32];
    for (int mp = tid; mp < mpairs; mp += nt) {
        int m0 = mp * 2, m1 = m0 + 1;
        mf_quant_q8(x_f32 + (size_t)m0 * K, K, row0, sc0);
        if (m1 < M) mf_quant_q8(x_f32 + (size_t)m1 * K, K, row1, sc1);
        else { memset(row1, 0, (size_t)K); memset(sc1, 0, (size_t)nb * 4); }

        for (int b = 0; b < nb; b++) {
            int8_t *dst = DF.xq_i8mm + ((size_t)mp * nb + b) * 64;
            for (int c = 0; c < 4; c++) {
                vst1_s8(dst + c * 16 + 0, vld1_s8(row0 + b * 32 + c * 8));
                vst1_s8(dst + c * 16 + 8, vld1_s8(row1 + b * 32 + c * 8));
            }
            float *xv = DF.xs_vec + ((size_t)mp * nb + b) * 4;
            xv[0] = sc0[b]; xv[1] = sc0[b]; xv[2] = sc1[b]; xv[3] = sc1[b];
            if (fmt == 2) {
                float *xu = DF.xs_us + ((size_t)mp * nb + b) * 4;
                xu[0] = sc0[b]; xu[1] = sc1[b]; xu[2] = sc0[b]; xu[3] = sc1[b];
                int32_t s0 = vaddlvq_s8(vld1q_s8(row0 + b * 32)) + vaddlvq_s8(vld1q_s8(row0 + b * 32 + 16));
                int32_t s1 = vaddlvq_s8(vld1q_s8(row1 + b * 32)) + vaddlvq_s8(vld1q_s8(row1 + b * 32 + 16));
                float *xsm = DF.xsum_us + ((size_t)mp * nb + b) * 4;
                xsm[0] = (float)s0 * sc0[b]; xsm[1] = (float)s1 * sc1[b];
                xsm[2] = xsm[0];             xsm[3] = xsm[1];
            }
        }
    }
}

// =========================================================================
// Generic Row-Major ARMv9.2 GEMM kernels (y[M][N], M <= 8) for Q8_i8mm4 / Q4_g128 / Q4_g32
// =========================================================================
static inline __attribute__((always_inline)) void df_gemm_q4_g128_T(
    const uint8_t *w_base, int N, int K, int M, float *y, int q0, int q1, int mp_off, const int MPAIRS
) {
    int nb = K / 32, n_g128 = K / 128, n_g256 = K / 256;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);

    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_g256 * 528;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);

        for (int g2 = 0; g2 < n_g256; g2++) {
            const uint8_t *p = wp + (size_t)g2 * 528;
            __builtin_prefetch(p + 528, 0, 0);
            __builtin_prefetch(p + 784, 0, 0);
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

                // Cross-column activation-reuse fused N=4 microkernel (MPAIRS <= 4 -> 24/32 NEON regs, 0 spills!)
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                for (int sub = 0; sub < 2; sub++) {
                    __asm__ volatile("" : "+r"(sub));
                    const uint8_t *pb0 = ph + sub * 128;
                    const uint8_t *pb1 = pb0 + 64;
                    int be = b_base + sub * 2;
                    const int8_t *xe0 = DF.xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64;
                    const int8_t *xe1 = DF.xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64;
                    const int8_t *xe2 = DF.xq_i8mm + ((size_t)(mp_off + 2) * nb + be) * 64;
                    const int8_t *xe3 = DF.xq_i8mm + ((size_t)(mp_off + 3) * nb + be) * 64;
                    for (int c = 0; c < 4; c++) {
                        uint8x16_t rv0 = vld1q_u8(pb0 + c * 16);
                        uint8x16_t rv1 = vld1q_u8(pb1 + c * 16);
                        uint8x16_t ul0 = vandq_u8(rv0, vmask);
                        uint8x16_t ul1 = vandq_u8(rv1, vmask);
                        int8x16_t xv = vld1q_s8(xe0 + c * 16);
                        a0 = vusmmlaq_s32(a0, ul0, xv); b0 = vusmmlaq_s32(b0, ul1, xv);
                        if (MPAIRS >= 2) { xv = vld1q_s8(xe1 + c * 16); a1 = vusmmlaq_s32(a1, ul0, xv); b1 = vusmmlaq_s32(b1, ul1, xv); }
                        if (MPAIRS >= 3) { xv = vld1q_s8(xe2 + c * 16); a2 = vusmmlaq_s32(a2, ul0, xv); b2 = vusmmlaq_s32(b2, ul1, xv); }
                        if (MPAIRS >= 4) { xv = vld1q_s8(xe3 + c * 16); a3 = vusmmlaq_s32(a3, ul0, xv); b3 = vusmmlaq_s32(b3, ul1, xv); }
                        uint8x16_t uh0 = vshrq_n_u8(rv0, 4);
                        uint8x16_t uh1 = vshrq_n_u8(rv1, 4);
                        xv = vld1q_s8(xe0 + 64 + c * 16);
                        a0 = vusmmlaq_s32(a0, uh0, xv); b0 = vusmmlaq_s32(b0, uh1, xv);
                        if (MPAIRS >= 2) { xv = vld1q_s8(xe1 + 64 + c * 16); a1 = vusmmlaq_s32(a1, uh0, xv); b1 = vusmmlaq_s32(b1, uh1, xv); }
                        if (MPAIRS >= 3) { xv = vld1q_s8(xe2 + 64 + c * 16); a2 = vusmmlaq_s32(a2, uh0, xv); b2 = vusmmlaq_s32(b2, uh1, xv); }
                        if (MPAIRS >= 4) { xv = vld1q_s8(xe3 + 64 + c * 16); a3 = vusmmlaq_s32(a3, uh0, xv); b3 = vusmmlaq_s32(b3, uh1, xv); }
                    }
                }
                #define DF_FUSED_SC(I, A, B, VF0, VF1) do { \
                    float32x4_t xsm = vld1q_f32(DF.xsum_us + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
                    float32x4_t xsc = vld1q_f32(DF.xs_us   + ((size_t)(mp_off + (I)) * n_g128 + g) * 4); \
                    (VF0) = vfmaq_f32((VF0), vfmaq_f32(xsm, vcvtq_f32_s32((A)), xsc), vw0); \
                    (VF1) = vfmaq_f32((VF1), vfmaq_f32(xsm, vcvtq_f32_s32((B)), xsc), vw1); \
                } while (0)
                DF_FUSED_SC(0, a0, b0, vf0_0, vf1_0);
                if (MPAIRS >= 2) DF_FUSED_SC(1, a1, b1, vf0_1, vf1_1);
                if (MPAIRS >= 3) DF_FUSED_SC(2, a2, b2, vf0_2, vf1_2);
                if (MPAIRS >= 4) DF_FUSED_SC(3, a3, b3, vf0_3, vf1_3);
                #undef DF_FUSED_SC
            }
        }
        // vuzp1 -> {w0.m0, w1.m0, w2.m0, w3.m0}, vuzp2 -> {w0.m1, w1.m1, w2.m1, w3.m1}
        vst1q_f32(y + (size_t)0 * N + r, vuzp1q_f32(vf0_0, vf1_0));
        if (M > 1) vst1q_f32(y + (size_t)1 * N + r, vuzp2q_f32(vf0_0, vf1_0));
        if (MPAIRS >= 2) {
            if (M > 2) vst1q_f32(y + (size_t)2 * N + r, vuzp1q_f32(vf0_1, vf1_1));
            if (M > 3) vst1q_f32(y + (size_t)3 * N + r, vuzp2q_f32(vf0_1, vf1_1));
        }
        if (MPAIRS >= 3) {
            if (M > 4) vst1q_f32(y + (size_t)4 * N + r, vuzp1q_f32(vf0_2, vf1_2));
            if (M > 5) vst1q_f32(y + (size_t)5 * N + r, vuzp2q_f32(vf0_2, vf1_2));
        }
        if (MPAIRS >= 4) {
            if (M > 6) vst1q_f32(y + (size_t)6 * N + r, vuzp1q_f32(vf0_3, vf1_3));
            if (M > 7) vst1q_f32(y + (size_t)7 * N + r, vuzp2q_f32(vf0_3, vf1_3));
        }
    }
}

static inline __attribute__((always_inline)) void df_gemm_q4_g32_T(
    const uint8_t *w_base, int N, int K, int M, float *y, int q0, int q1, int mp_off, const int MPAIRS
) {
    int nb = K / 32, n_b2 = K / 64;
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

            // 0-spill Cross-Column Activation-Reuse Q4_g32 USMMLA (Iter 181):
            // Processes even block `be` (lo nibbles) then odd block `bo` (hi nibbles) across BOTH col pairs
            // [0,1] & [2,3] simultaneously - loads x0..x3, xs_us, and xsum_us ONCE (2x fewer loads, 0 spills!).
            for (int hi = 0; hi < 2; hi++) {
                __asm__ volatile("" : "+r"(hi));
                int blk = b2 * 2 + hi;
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2v = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
                const int8_t *x0 = DF.xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64;
                const int8_t *x1 = DF.xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64;
                const int8_t *x2 = DF.xq_i8mm + ((size_t)(mp_off + 2) * nb + blk) * 64;
                const int8_t *x3 = DF.xq_i8mm + ((size_t)(mp_off + 3) * nb + blk) * 64;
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
                #define DF_G32_SC(I, A, B, VF0, VF1) do { \
                    float32x4_t xsc = vld1q_f32(DF.xs_us   + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
                    float32x4_t xsm = vld1q_f32(DF.xsum_us + ((size_t)(mp_off + (I)) * nb + blk) * 4); \
                    (VF0) = vfmaq_f32((VF0), vcvtq_f32_s32((A)), vmulq_f32(va0, xsc)); \
                    (VF0) = vfmaq_f32((VF0), vb0, xsm); \
                    (VF1) = vfmaq_f32((VF1), vcvtq_f32_s32((B)), vmulq_f32(va1, xsc)); \
                    (VF1) = vfmaq_f32((VF1), vb1, xsm); \
                } while (0)
                DF_G32_SC(0, a0, b0, vf0_0, vf1_0);
                if (MPAIRS >= 2) DF_G32_SC(1, a1, b1, vf0_1, vf1_1);
                if (MPAIRS >= 3) DF_G32_SC(2, a2, b2v, vf0_2, vf1_2);
                if (MPAIRS >= 4) DF_G32_SC(3, a3, b3, vf0_3, vf1_3);
                #undef DF_G32_SC
            }
        }
        vst1q_f32(y + (size_t)0 * N + r, vuzp1q_f32(vf0_0, vf1_0));
        if (M > 1) vst1q_f32(y + (size_t)1 * N + r, vuzp2q_f32(vf0_0, vf1_0));
        if (MPAIRS >= 2) {
            if (M > 2) vst1q_f32(y + (size_t)2 * N + r, vuzp1q_f32(vf0_1, vf1_1));
            if (M > 3) vst1q_f32(y + (size_t)3 * N + r, vuzp2q_f32(vf0_1, vf1_1));
        }
        if (MPAIRS >= 3) {
            if (M > 4) vst1q_f32(y + (size_t)4 * N + r, vuzp1q_f32(vf0_2, vf1_2));
            if (M > 5) vst1q_f32(y + (size_t)5 * N + r, vuzp2q_f32(vf0_2, vf1_2));
        }
        if (MPAIRS >= 4) {
            if (M > 6) vst1q_f32(y + (size_t)6 * N + r, vuzp1q_f32(vf0_3, vf1_3));
            if (M > 7) vst1q_f32(y + (size_t)7 * N + r, vuzp2q_f32(vf0_3, vf1_3));
        }
    }
}

static inline __attribute__((always_inline)) void df_gemm_q8_T(
    const uint8_t *w_base, int N, int K, int M, float *y, int q0, int q1, int mp_off, const int MPAIRS
) {
    int nb = K / 32, n_b2 = nb / 2;
    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_b2 * 272;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);

        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272;
            __builtin_prefetch(p + 544, 0, 0);
            int ba = b2 * 2, bb = ba + 1;
            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
            float32x4_t sa = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t sb = vcvt_f32_f16(vget_high_f16(vs16));
            float32x4_t sa0 = vcombine_f32(vget_low_f32(sa),  vget_low_f32(sa));
            float32x4_t sa1 = vcombine_f32(vget_high_f32(sa), vget_high_f32(sa));
            float32x4_t sb0 = vcombine_f32(vget_low_f32(sb),  vget_low_f32(sb));
            float32x4_t sb1 = vcombine_f32(vget_high_f32(sb), vget_high_f32(sb));

            #define DF_Q8_BLK(BI, PW0, PW1, S0, S1) do { \
                const int8_t *w0 = (const int8_t *)(PW0), *w1 = (const int8_t *)(PW1); \
                int8x16_t u0=vld1q_s8(w0+0), u1=vld1q_s8(w0+16), u2=vld1q_s8(w0+32), u3=vld1q_s8(w0+48); \
                int8x16_t v0=vld1q_s8(w1+0), v1=vld1q_s8(w1+16), v2=vld1q_s8(w1+32), v3=vld1q_s8(w1+48); \
                for (int mp = 0; mp < MPAIRS; mp++) { \
                    const int8_t *x = DF.xq_i8mm + ((size_t)(mp_off + mp) * nb + (BI)) * 64; \
                    int8x16_t x0=vld1q_s8(x+0), x1=vld1q_s8(x+16), x2=vld1q_s8(x+32), x3=vld1q_s8(x+48); \
                    int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, u0), x1, u1), x2, u2), x3, u3); \
                    int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, v0), x1, v1), x2, v2), x3, v3); \
                    float32x4_t xs = vld1q_f32(DF.xs_vec + ((size_t)(mp_off + mp) * nb + (BI)) * 4); \
                    if (mp == 0) { vf0_0 = vfmaq_f32(vf0_0, vcvtq_f32_s32(a0), vmulq_f32(xs, (S0))); vf1_0 = vfmaq_f32(vf1_0, vcvtq_f32_s32(a1), vmulq_f32(xs, (S1))); } \
                    else if (mp == 1) { vf0_1 = vfmaq_f32(vf0_1, vcvtq_f32_s32(a0), vmulq_f32(xs, (S0))); vf1_1 = vfmaq_f32(vf1_1, vcvtq_f32_s32(a1), vmulq_f32(xs, (S1))); } \
                    else if (mp == 2) { vf0_2 = vfmaq_f32(vf0_2, vcvtq_f32_s32(a0), vmulq_f32(xs, (S0))); vf1_2 = vfmaq_f32(vf1_2, vcvtq_f32_s32(a1), vmulq_f32(xs, (S1))); } \
                    else              { vf0_3 = vfmaq_f32(vf0_3, vcvtq_f32_s32(a0), vmulq_f32(xs, (S0))); vf1_3 = vfmaq_f32(vf1_3, vcvtq_f32_s32(a1), vmulq_f32(xs, (S1))); } \
                } \
            } while (0)
            DF_Q8_BLK(ba, p +   0, p +  64, sa0, sa1);
            DF_Q8_BLK(bb, p + 128, p + 192, sb0, sb1);
            #undef DF_Q8_BLK
        }
        // vmmla lane layout: vf0 = {m0.w0, m0.w1, m1.w0, m1.w1}, vf1 = {m0.w2, m0.w3, m1.w2, m1.w3}
        vst1q_f32(y + (size_t)0 * N + r, vcombine_f32(vget_low_f32(vf0_0),  vget_low_f32(vf1_0)));
        if (M > 1) vst1q_f32(y + (size_t)1 * N + r, vcombine_f32(vget_high_f32(vf0_0), vget_high_f32(vf1_0)));
        if (MPAIRS >= 2) {
            if (M > 2) vst1q_f32(y + (size_t)2 * N + r, vcombine_f32(vget_low_f32(vf0_1),  vget_low_f32(vf1_1)));
            if (M > 3) vst1q_f32(y + (size_t)3 * N + r, vcombine_f32(vget_high_f32(vf0_1), vget_high_f32(vf1_1)));
        }
        if (MPAIRS >= 3) {
            if (M > 4) vst1q_f32(y + (size_t)4 * N + r, vcombine_f32(vget_low_f32(vf0_2),  vget_low_f32(vf1_2)));
            if (M > 5) vst1q_f32(y + (size_t)5 * N + r, vcombine_f32(vget_high_f32(vf0_2), vget_high_f32(vf1_2)));
        }
        if (MPAIRS >= 4) {
            if (M > 6) vst1q_f32(y + (size_t)6 * N + r, vcombine_f32(vget_low_f32(vf0_3),  vget_low_f32(vf1_3)));
            if (M > 7) vst1q_f32(y + (size_t)7 * N + r, vcombine_f32(vget_high_f32(vf0_3), vget_high_f32(vf1_3)));
        }
    }
}

static __attribute__((noinline)) void df_q4_m1(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q4_g128_T(w, N, K, M, y, q0, q1, mp_off, 1); }
static __attribute__((noinline)) void df_q4_m2(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q4_g128_T(w, N, K, M, y, q0, q1, mp_off, 2); }
static __attribute__((noinline)) void df_q4_m3(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q4_g128_T(w, N, K, M, y, q0, q1, mp_off, 3); }
static __attribute__((noinline)) void df_q4_m4(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q4_g128_T(w, N, K, M, y, q0, q1, mp_off, 4); }
static __attribute__((noinline)) void df_g32_m1(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q4_g32_T(w, N, K, M, y, q0, q1, mp_off, 1); }
static __attribute__((noinline)) void df_g32_m2(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q4_g32_T(w, N, K, M, y, q0, q1, mp_off, 2); }
static __attribute__((noinline)) void df_g32_m3(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q4_g32_T(w, N, K, M, y, q0, q1, mp_off, 3); }
static __attribute__((noinline)) void df_g32_m4(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q4_g32_T(w, N, K, M, y, q0, q1, mp_off, 4); }
static __attribute__((noinline)) void df_q8_m1(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q8_T(w, N, K, M, y, q0, q1, mp_off, 1); }
static __attribute__((noinline)) void df_q8_m2(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q8_T(w, N, K, M, y, q0, q1, mp_off, 2); }
static __attribute__((noinline)) void df_q8_m3(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q8_T(w, N, K, M, y, q0, q1, mp_off, 3); }
static __attribute__((noinline)) void df_q8_m4(const uint8_t *w, int N, int K, int M, float *y, int q0, int q1, int mp_off) { df_gemm_q8_T(w, N, K, M, y, q0, q1, mp_off, 4); }

static inline void df_gemm_range(const uint8_t *w, int fmt, int N, int K, int M, float *y, int q0, int q1) {
    if (q0 >= q1) return;
    for (int m_off = 0; m_off < M; m_off += 8) {
        int mc = (M - m_off < 8) ? (M - m_off) : 8;
        int mp_off = m_off >> 1;
        float *ym = y + (size_t)m_off * N;
        int mp = (mc + 1) / 2;
        if (fmt == 1) {
            if (mp == 4)      df_q4_m4(w, N, K, mc, ym, q0, q1, mp_off);
            else if (mp == 2) df_q4_m2(w, N, K, mc, ym, q0, q1, mp_off);
            else if (mp == 1) df_q4_m1(w, N, K, mc, ym, q0, q1, mp_off);
            else              df_q4_m3(w, N, K, mc, ym, q0, q1, mp_off);
        } else if (fmt == 2) {
            if (mp == 4)      df_g32_m4(w, N, K, mc, ym, q0, q1, mp_off);
            else if (mp == 2) df_g32_m2(w, N, K, mc, ym, q0, q1, mp_off);
            else if (mp == 1) df_g32_m1(w, N, K, mc, ym, q0, q1, mp_off);
            else              df_g32_m3(w, N, K, mc, ym, q0, q1, mp_off);
        } else {
            if (mp == 4)      df_q8_m4(w, N, K, mc, ym, q0, q1, mp_off);
            else if (mp == 2) df_q8_m2(w, N, K, mc, ym, q0, q1, mp_off);
            else if (mp == 1) df_q8_m1(w, N, K, mc, ym, q0, q1, mp_off);
            else              df_q8_m3(w, N, K, mc, ym, q0, q1, mp_off);
        }
    }
}

static void df_gemm_run(const uint8_t *w, int fmt, int N, int K, int M, float *y, int tid) {
    int n_q = N / 4;
    int q0 = (int)(n_q * S.w_pref[tid] + 0.5);
    int q1 = (int)(n_q * S.w_pref[tid + 1] + 0.5);
    df_gemm_range(w, fmt, N, K, M, y, q0, q1);
}

// Top-K insertion helper (branch-predicted skip 99.95% of rows!)
static inline void topk_maybe_insert(float *tv, int32_t *ti, int K, float val, int32_t id) {
    if (__builtin_expect(val <= tv[K - 1], 1)) return;
    int pos = K - 1;
    while (pos > 0 && val > tv[pos - 1]) {
        tv[pos] = tv[pos - 1];
        ti[pos] = ti[pos - 1];
        pos--;
    }
    tv[pos] = val;
    ti[pos] = id;
}

// Fast Top-K LM Head for DFlash2 over quad range [q_lo, q_hi) (templated MPAIRS = 1, 2, 3, 4; tiled for M <= 16!)
static inline __attribute__((always_inline)) void df_head_topk_q4_g128_range_T(
    int tid, int q_lo, int q_hi, int M, int K, int topk, int m_off, const int MPAIRS
) {
    int nb = K / 32, n_g128 = K / 128, n_g256 = K / 256;
    int mp_off = m_off >> 1;
    int n_q = q_hi - q_lo;
    int q0 = q_lo + (int)(n_q * S.w_pref[tid] + 0.5);
    int q1 = q_lo + (int)(n_q * S.w_pref[tid + 1] + 0.5);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    const int32_t *hids = DF.head_ids;

    for (int m = 0; m < M; m++) {
        for (int k = 0; k < topk; k++) { DF.w_topv[tid][m_off + m][k] = -3.4e38f; DF.w_topi[tid][m_off + m][k] = -1; }
    }
    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = DF.head_w + (size_t)q * n_g256 * 528;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int g2 = 0; g2 < n_g256; g2++) {
            const uint8_t *p = wp + (size_t)g2 * 528;
            __builtin_prefetch(p + 528, 0, 0);
            __builtin_prefetch(p + 784, 0, 0);
            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 512));
            float32x4_t s_a = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t s_b = vcvt_f32_f16(vget_high_f16(vs16));
            for (int gh = 0; gh < 2; gh++) {
                __asm__ volatile("" : "+r"(gh));
                int g = g2 * 2 + gh;
                float32x4_t sc4 = (gh == 0) ? s_a : s_b;
                float32x4_t vw0 = vzip1q_f32(sc4, sc4), vw1 = vzip2q_f32(sc4, sc4);
                const uint8_t *ph = p + gh * 256;
                int b_base = g * 4;
                #define DFH_PAIR(VF0, VF1, VF2, VF3, POFF, VW) do { \
                    int32x4_t a0=vdupq_n_s32(0), a1=vdupq_n_s32(0), a2=vdupq_n_s32(0), a3=vdupq_n_s32(0); \
                    for (int sub = 0; sub < 2; sub++) { \
                        __asm__ volatile("" : "+r"(sub)); \
                        const uint8_t *pb = ph + sub * 128 + (POFF); \
                        int be = b_base + sub * 2; \
                        const int8_t *xe0 = DF.xq_i8mm + ((size_t)(mp_off + 0) * nb + be) * 64; \
                        const int8_t *xe1 = DF.xq_i8mm + ((size_t)(mp_off + 1) * nb + be) * 64; \
                        const int8_t *xe2 = DF.xq_i8mm + ((size_t)(mp_off + 2) * nb + be) * 64; \
                        const int8_t *xe3 = DF.xq_i8mm + ((size_t)(mp_off + 3) * nb + be) * 64; \
                        for (int c = 0; c < 4; c++) { \
                            uint8x16_t rv = vld1q_u8(pb + c * 16); \
                            uint8x16_t ulo = vandq_u8(rv, vmask); \
                            uint8x16_t uhi = vshrq_n_u8(rv, 4); \
                            a0 = vusmmlaq_s32(a0, ulo, vld1q_s8(xe0 + c * 16)); \
                            a0 = vusmmlaq_s32(a0, uhi, vld1q_s8(xe0 + 64 + c * 16)); \
                            if (MPAIRS >= 2) { \
                                a1 = vusmmlaq_s32(a1, ulo, vld1q_s8(xe1 + c * 16)); \
                                a1 = vusmmlaq_s32(a1, uhi, vld1q_s8(xe1 + 64 + c * 16)); \
                            } \
                            if (MPAIRS >= 3) { \
                                a2 = vusmmlaq_s32(a2, ulo, vld1q_s8(xe2 + c * 16)); \
                                a2 = vusmmlaq_s32(a2, uhi, vld1q_s8(xe2 + 64 + c * 16)); \
                            } \
                            if (MPAIRS >= 4) { \
                                a3 = vusmmlaq_s32(a3, ulo, vld1q_s8(xe3 + c * 16)); \
                                a3 = vusmmlaq_s32(a3, uhi, vld1q_s8(xe3 + 64 + c * 16)); \
                            } \
                        } \
                    } \
                    VF0 = vfmaq_f32(VF0, vfmaq_f32(vld1q_f32(DF.xsum_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4), vcvtq_f32_s32(a0), vld1q_f32(DF.xs_us + ((size_t)(mp_off + 0) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 2) VF1 = vfmaq_f32(VF1, vfmaq_f32(vld1q_f32(DF.xsum_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4), vcvtq_f32_s32(a1), vld1q_f32(DF.xs_us + ((size_t)(mp_off + 1) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 3) VF2 = vfmaq_f32(VF2, vfmaq_f32(vld1q_f32(DF.xsum_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4), vcvtq_f32_s32(a2), vld1q_f32(DF.xs_us + ((size_t)(mp_off + 2) * n_g128 + g) * 4)), (VW)); \
                    if (MPAIRS >= 4) VF3 = vfmaq_f32(VF3, vfmaq_f32(vld1q_f32(DF.xsum_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4), vcvtq_f32_s32(a3), vld1q_f32(DF.xs_us + ((size_t)(mp_off + 3) * n_g128 + g) * 4)), (VW)); \
                } while (0)
                DFH_PAIR(vf0_0, vf0_1, vf0_2, vf0_3,  0, vw0);
                DFH_PAIR(vf1_0, vf1_1, vf1_2, vf1_3, 64, vw1);
                #undef DFH_PAIR
            }
        }
        int32_t id0 = hids ? hids[r + 0] : (r + 0);
        int32_t id1 = hids ? hids[r + 1] : (r + 1);
        int32_t id2 = hids ? hids[r + 2] : (r + 2);
        int32_t id3 = hids ? hids[r + 3] : (r + 3);
        #define UPD_TK(VF0, VF1, MP) do { \
            float v0[4], v1[4]; vst1q_f32(v0, (VF0)); vst1q_f32(v1, (VF1)); \
            int m0 = (MP) * 2, m1 = m0 + 1; \
            if (m0 < M) { \
                int gm0 = m_off + m0; \
                topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v0[0], id0); \
                topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v0[2], id1); \
                topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v1[0], id2); \
                topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v1[2], id3); \
            } \
            if (m1 < M) { \
                int gm1 = m_off + m1; \
                topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v0[1], id0); \
                topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v0[3], id1); \
                topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v1[1], id2); \
                topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v1[3], id3); \
            } \
        } while (0)
        UPD_TK(vf0_0, vf1_0, 0);
        if (MPAIRS >= 2) UPD_TK(vf0_1, vf1_1, 1);
        if (MPAIRS >= 3) UPD_TK(vf0_2, vf1_2, 2);
        if (MPAIRS >= 4) UPD_TK(vf0_3, vf1_3, 3);
        #undef UPD_TK
    }
}

static __attribute__((noinline)) void df_head_topk_q4_g128_m1(int tid, int q0, int q1, int M, int K, int topk, int m_off) { df_head_topk_q4_g128_range_T(tid, q0, q1, M, K, topk, m_off, 1); }
static __attribute__((noinline)) void df_head_topk_q4_g128_m2(int tid, int q0, int q1, int M, int K, int topk, int m_off) { df_head_topk_q4_g128_range_T(tid, q0, q1, M, K, topk, m_off, 2); }
static __attribute__((noinline)) void df_head_topk_q4_g128_m3(int tid, int q0, int q1, int M, int K, int topk, int m_off) { df_head_topk_q4_g128_range_T(tid, q0, q1, M, K, topk, m_off, 3); }
static __attribute__((noinline)) void df_head_topk_q4_g128_m4(int tid, int q0, int q1, int M, int K, int topk, int m_off) { df_head_topk_q4_g128_range_T(tid, q0, q1, M, K, topk, m_off, 4); }

static void df_head_topk_q4_g128_range(int tid, int q0, int q1, int M, int K, int topk) {
    for (int m_off = 0; m_off < M; m_off += 8) {
        int mc = (M - m_off < 8) ? (M - m_off) : 8;
        int mp = (mc + 1) / 2;
        if (mp == 1)      df_head_topk_q4_g128_m1(tid, q0, q1, mc, K, topk, m_off);
        else if (mp == 2) df_head_topk_q4_g128_m2(tid, q0, q1, mc, K, topk, m_off);
        else if (mp == 3) df_head_topk_q4_g128_m3(tid, q0, q1, mc, K, topk, m_off);
        else              df_head_topk_q4_g128_m4(tid, q0, q1, mc, K, topk, m_off);
    }
}

static void df_head_topk_q4_g32(int tid, int M, int K, int topk) {
    int nb = K / 32, n_b2 = K / 64;
    int n_q = DF.head_N / 4;
    int q0 = (int)(n_q * S.w_pref[tid] + 0.5);
    int q1 = (int)(n_q * S.w_pref[tid + 1] + 0.5);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    const int32_t *hids = DF.head_ids;

    for (int m_off = 0; m_off < M; m_off += 8) {
        int mc = (M - m_off < 8) ? (M - m_off) : 8;
        int mp_cnt = (mc + 1) / 2;
        int mp_off = m_off >> 1;
        for (int m = 0; m < mc; m++) {
            for (int k = 0; k < topk; k++) { DF.w_topv[tid][m_off + m][k] = -3.4e38f; DF.w_topi[tid][m_off + m][k] = -1; }
        }
        for (int q = q0; q < q1; q++) {
            int r = q * 4;
            const uint8_t *wp = DF.head_w + (size_t)q * n_b2 * 160;
            float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
            float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
            for (int b2 = 0; b2 < n_b2; b2++) {
                const uint8_t *p = wp + (size_t)b2 * 160;
                __builtin_prefetch(p + 320, 0, 0);
                __builtin_prefetch(p + 448, 0, 0);
                for (int hi = 0; hi < 2; hi++) {
                    __asm__ volatile("" : "+r"(hi));
                    int blk = b2 * 2 + hi;
                    float32x4_t av = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 128 + hi * 8)));
                    float32x4_t bv = vcvt_f32_f16(vld1_f16((const __fp16 *)(p + 144 + hi * 8)));
                    float32x4_t va0 = vzip1q_f32(av, av), vb0 = vzip1q_f32(bv, bv);
                    float32x4_t va1 = vzip2q_f32(av, av), vb1 = vzip2q_f32(bv, bv);
                    #define DFH32_PAIR(VF0, VF1, VF2, VF3, PB, VA, VB) do { \
                        int32x4_t a0=vdupq_n_s32(0), a1=vdupq_n_s32(0), a2=vdupq_n_s32(0), a3=vdupq_n_s32(0); \
                        const int8_t *x0 = DF.xq_i8mm + ((size_t)(mp_off + 0) * nb + blk) * 64; \
                        const int8_t *x1 = (mp_cnt >= 2) ? (DF.xq_i8mm + ((size_t)(mp_off + 1) * nb + blk) * 64) : x0; \
                        const int8_t *x2 = (mp_cnt >= 3) ? (DF.xq_i8mm + ((size_t)(mp_off + 2) * nb + blk) * 64) : x0; \
                        const int8_t *x3 = (mp_cnt >= 4) ? (DF.xq_i8mm + ((size_t)(mp_off + 3) * nb + blk) * 64) : x0; \
                        for (int c = 0; c < 4; c++) { \
                            uint8x16_t rv = vld1q_u8((PB) + c * 16); \
                            uint8x16_t uv = hi ? vshrq_n_u8(rv, 4) : vandq_u8(rv, vmask); \
                            a0 = vusmmlaq_s32(a0, uv, vld1q_s8(x0 + c * 16)); \
                            if (mp_cnt >= 2) a1 = vusmmlaq_s32(a1, uv, vld1q_s8(x1 + c * 16)); \
                            if (mp_cnt >= 3) a2 = vusmmlaq_s32(a2, uv, vld1q_s8(x2 + c * 16)); \
                            if (mp_cnt >= 4) a3 = vusmmlaq_s32(a3, uv, vld1q_s8(x3 + c * 16)); \
                        } \
                        VF0 = vfmaq_f32(VF0, vcvtq_f32_s32(a0), vmulq_f32((VA), vld1q_f32(DF.xs_us + ((size_t)(mp_off + 0) * nb + blk) * 4))); \
                        VF0 = vfmaq_f32(VF0, (VB), vld1q_f32(DF.xsum_us + ((size_t)(mp_off + 0) * nb + blk) * 4)); \
                        if (mp_cnt >= 2) { \
                            VF1 = vfmaq_f32(VF1, vcvtq_f32_s32(a1), vmulq_f32((VA), vld1q_f32(DF.xs_us + ((size_t)(mp_off + 1) * nb + blk) * 4))); \
                            VF1 = vfmaq_f32(VF1, (VB), vld1q_f32(DF.xsum_us + ((size_t)(mp_off + 1) * nb + blk) * 4)); \
                        } \
                        if (mp_cnt >= 3) { \
                            VF2 = vfmaq_f32(VF2, vcvtq_f32_s32(a2), vmulq_f32((VA), vld1q_f32(DF.xs_us + ((size_t)(mp_off + 2) * nb + blk) * 4))); \
                            VF2 = vfmaq_f32(VF2, (VB), vld1q_f32(DF.xsum_us + ((size_t)(mp_off + 2) * nb + blk) * 4)); \
                        } \
                        if (mp_cnt >= 4) { \
                            VF3 = vfmaq_f32(VF3, vcvtq_f32_s32(a3), vmulq_f32((VA), vld1q_f32(DF.xs_us + ((size_t)(mp_off + 3) * nb + blk) * 4))); \
                            VF3 = vfmaq_f32(VF3, (VB), vld1q_f32(DF.xsum_us + ((size_t)(mp_off + 3) * nb + blk) * 4)); \
                        } \
                    } while (0)
                    DFH32_PAIR(vf0_0, vf0_1, vf0_2, vf0_3, p +  0, va0, vb0);
                    DFH32_PAIR(vf1_0, vf1_1, vf1_2, vf1_3, p + 64, va1, vb1);
                    #undef DFH32_PAIR
                }
            }
            int32_t id0 = hids ? hids[r + 0] : (r + 0);
            int32_t id1 = hids ? hids[r + 1] : (r + 1);
            int32_t id2 = hids ? hids[r + 2] : (r + 2);
            int32_t id3 = hids ? hids[r + 3] : (r + 3);
            #define UPD_TK32(VF0, VF1, MP) do { \
                float v0[4], v1[4]; vst1q_f32(v0, (VF0)); vst1q_f32(v1, (VF1)); \
                int m0 = (MP) * 2, m1 = m0 + 1; \
                if (m0 < mc) { \
                    int gm0 = m_off + m0; \
                    topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v0[0], id0); \
                    topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v0[2], id1); \
                    topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v1[0], id2); \
                    topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v1[2], id3); \
                } \
                if (m1 < mc) { \
                    int gm1 = m_off + m1; \
                    topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v0[1], id0); \
                    topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v0[3], id1); \
                    topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v1[1], id2); \
                    topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v1[3], id3); \
                } \
            } while (0)
            UPD_TK32(vf0_0, vf1_0, 0);
            if (mp_cnt >= 2) UPD_TK32(vf0_1, vf1_1, 1);
            if (mp_cnt >= 3) UPD_TK32(vf0_2, vf1_2, 2);
            if (mp_cnt >= 4) UPD_TK32(vf0_3, vf1_3, 3);
            #undef UPD_TK32
        }
    }
}

static void df_head_topk_q8(int tid, int M, int K, int topk) {
    int nb = K / 32, n_b2 = nb / 2;
    int n_q = DF.head_N / 4;
    int q0 = (int)(n_q * S.w_pref[tid] + 0.5);
    int q1 = (int)(n_q * S.w_pref[tid + 1] + 0.5);
    const int32_t *hids = DF.head_ids;

    for (int m_off = 0; m_off < M; m_off += 8) {
        int mc = (M - m_off < 8) ? (M - m_off) : 8;
        int mp_cnt = (mc + 1) / 2;
        int mp_off = m_off >> 1;
        for (int m = 0; m < mc; m++) {
            for (int k = 0; k < topk; k++) { DF.w_topv[tid][m_off + m][k] = -3.4e38f; DF.w_topi[tid][m_off + m][k] = -1; }
        }
        for (int q = q0; q < q1; q++) {
            int r = q * 4;
            const uint8_t *wp = DF.head_w + (size_t)q * n_b2 * 272;
            float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
            float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
            for (int b2 = 0; b2 < n_b2; b2++) {
                const uint8_t *p = wp + (size_t)b2 * 272;
                __builtin_prefetch(p + 544, 0, 0);
                int ba = b2 * 2, bb = ba + 1;
                float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
                float32x4_t sa = vcvt_f32_f16(vget_low_f16(vs16));
                float32x4_t sb = vcvt_f32_f16(vget_high_f16(vs16));
                float32x4_t sa0 = vcombine_f32(vget_low_f32(sa),  vget_low_f32(sa));
                float32x4_t sa1 = vcombine_f32(vget_high_f32(sa), vget_high_f32(sa));
                float32x4_t sb0 = vcombine_f32(vget_low_f32(sb),  vget_low_f32(sb));
                float32x4_t sb1 = vcombine_f32(vget_high_f32(sb), vget_high_f32(sb));
                #define DFHQ8_BLK(BI, PW0, PW1, S0, S1) do { \
                    const int8_t *w0 = (const int8_t *)(PW0), *w1 = (const int8_t *)(PW1); \
                    int8x16_t u0=vld1q_s8(w0+0), u1=vld1q_s8(w0+16), u2=vld1q_s8(w0+32), u3=vld1q_s8(w0+48); \
                    int8x16_t v0=vld1q_s8(w1+0), v1=vld1q_s8(w1+16), v2=vld1q_s8(w1+32), v3=vld1q_s8(w1+48); \
                    for (int mp = 0; mp < mp_cnt; mp++) { \
                        const int8_t *x = DF.xq_i8mm + ((size_t)(mp_off + mp) * nb + (BI)) * 64; \
                        int8x16_t x0=vld1q_s8(x+0), x1=vld1q_s8(x+16), x2=vld1q_s8(x+32), x3=vld1q_s8(x+48); \
                        int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, u0), x1, u1), x2, u2), x3, u3); \
                        int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, v0), x1, v1), x2, v2), x3, v3); \
                        float32x4_t xs = vld1q_f32(DF.xs_vec + ((size_t)(mp_off + mp) * nb + (BI)) * 4); \
                        if (mp == 0) { vf0_0 = vfmaq_f32(vf0_0, vcvtq_f32_s32(a0), vmulq_f32(xs, (S0))); vf1_0 = vfmaq_f32(vf1_0, vcvtq_f32_s32(a1), vmulq_f32(xs, (S1))); } \
                        else if (mp == 1) { vf0_1 = vfmaq_f32(vf0_1, vcvtq_f32_s32(a0), vmulq_f32(xs, (S0))); vf1_1 = vfmaq_f32(vf1_1, vcvtq_f32_s32(a1), vmulq_f32(xs, (S1))); } \
                        else if (mp == 2) { vf0_2 = vfmaq_f32(vf0_2, vcvtq_f32_s32(a0), vmulq_f32(xs, (S0))); vf1_2 = vfmaq_f32(vf1_2, vcvtq_f32_s32(a1), vmulq_f32(xs, (S1))); } \
                        else              { vf0_3 = vfmaq_f32(vf0_3, vcvtq_f32_s32(a0), vmulq_f32(xs, (S0))); vf1_3 = vfmaq_f32(vf1_3, vcvtq_f32_s32(a1), vmulq_f32(xs, (S1))); } \
                    } \
                } while (0)
                DFHQ8_BLK(ba, p +   0, p +  64, sa0, sa1);
                DFHQ8_BLK(bb, p + 128, p + 192, sb0, sb1);
                #undef DFHQ8_BLK
            }
            int32_t id0 = hids ? hids[r + 0] : (r + 0);
            int32_t id1 = hids ? hids[r + 1] : (r + 1);
            int32_t id2 = hids ? hids[r + 2] : (r + 2);
            int32_t id3 = hids ? hids[r + 3] : (r + 3);
            #define UPD_TK8(VF0, VF1, MP) do { \
                float v0[4], v1[4]; vst1q_f32(v0, (VF0)); vst1q_f32(v1, (VF1)); \
                int m0 = (MP) * 2, m1 = m0 + 1; \
                if (m0 < mc) { \
                    int gm0 = m_off + m0; \
                    topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v0[0], id0); \
                    topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v0[1], id1); \
                    topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v1[0], id2); \
                    topk_maybe_insert(DF.w_topv[tid][gm0], DF.w_topi[tid][gm0], topk, v1[1], id3); \
                } \
                if (m1 < mc) { \
                    int gm1 = m_off + m1; \
                    topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v0[2], id0); \
                    topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v0[3], id1); \
                    topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v1[2], id2); \
                    topk_maybe_insert(DF.w_topv[tid][gm1], DF.w_topi[tid][gm1], topk, v1[3], id3); \
                } \
            } while (0)
            UPD_TK8(vf0_0, vf1_0, 0);
            if (mp_cnt >= 2) UPD_TK8(vf0_1, vf1_1, 1);
            if (mp_cnt >= 3) UPD_TK8(vf0_2, vf1_2, 2);
            if (mp_cnt >= 4) UPD_TK8(vf0_3, vf1_3, 3);
            #undef UPD_TK8
        }
    }
}

static inline void df_apply_rope_head(float *x, const float *cos_p, const float *sin_p, int HD) {
    int half = HD / 2;
    for (int j = 0; j < half; j += 4) {
        float32x4_t a = vld1q_f32(x + j), b = vld1q_f32(x + half + j);
        float32x4_t c = vld1q_f32(cos_p + j), s = vld1q_f32(sin_p + j);
        vst1q_f32(x + j,        vfmsq_f32(vmulq_f32(a, c), b, s));
        vst1q_f32(x + half + j, vfmaq_f32(vmulq_f32(b, c), a, s));
    }
}

// Block-local 2-tap grouped dynamic causal conv (parallel across B rows!)
static void df_grouped_conv(const float *x, const float *kern, const float *base,
                            int io, int B, int H, int G, float *y, int tid, int nt) {
    int ng = H / G;
    const float *b0 = base + (size_t)(io * 2 + 0) * H;
    const float *b1 = base + (size_t)(io * 2 + 1) * H;
    for (int b = tid; b < B; b += nt) {
        const float *xb = x + (size_t)b * H;
        const float *xp = (b > 0) ? (x + (size_t)(b - 1) * H) : NULL;
        const float *d0 = kern + (size_t)b * (4 * ng) + (size_t)(io * 2 + 0) * ng;
        const float *d1 = kern + (size_t)b * (4 * ng) + (size_t)(io * 2 + 1) * ng;
        float *yb = y + (size_t)b * H;
        for (int g = 0; g < ng; g++) {
            float32x4_t vd0 = vdupq_n_f32(d0[g]);
            int c0 = g * G;
            if (xp) {
                float32x4_t vd1 = vdupq_n_f32(d1[g]);
                for (int j = 0; j < G; j += 4) {
                    int c = c0 + j;
                    float32x4_t v = vmulq_f32(vld1q_f32(xb + c), vaddq_f32(vld1q_f32(b0 + c), vd0));
                    v = vfmaq_f32(v, vld1q_f32(xp + c), vaddq_f32(vld1q_f32(b1 + c), vd1));
                    vst1q_f32(yb + c, v);
                }
            } else {
                for (int j = 0; j < G; j += 4) {
                    int c = c0 + j;
                    vst1q_f32(yb + c, vmulq_f32(vld1q_f32(xb + c), vaddq_f32(vld1q_f32(b0 + c), vd0)));
                }
            }
        }
    }
}

// Fused conv_finish + residual add directly into y_accum [B, H] (parallel across B * 4 chunks -> 32 jobs on 7 threads!)
static void df_grouped_conv_add(const float *x, const float *kern, const float *base,
                                int io, int B, int H, int G, float *y_accum, int tid, int nt) {
    int ng = H / G;
    const float *b0 = base + (size_t)(io * 2 + 0) * H;
    const float *b1 = base + (size_t)(io * 2 + 1) * H;
    int chunks_per_row = 4;
    int g_per_chunk = ng / chunks_per_row;
    int total_jobs = B * chunks_per_row;
    for (int job = tid; job < total_jobs; job += nt) {
        int b = job / chunks_per_row;
        int ch = job % chunks_per_row;
        int g0 = ch * g_per_chunk;
        int g1 = g0 + g_per_chunk;
        const float *xb = x + (size_t)b * H;
        const float *xp = (b > 0) ? (x + (size_t)(b - 1) * H) : NULL;
        const float *d0 = kern + (size_t)b * (4 * ng) + (size_t)(io * 2 + 0) * ng;
        const float *d1 = kern + (size_t)b * (4 * ng) + (size_t)(io * 2 + 1) * ng;
        float *yb = y_accum + (size_t)b * H;
        for (int g = g0; g < g1; g++) {
            float32x4_t vd0 = vdupq_n_f32(d0[g]);
            int c0 = g * G;
            if (xp) {
                float32x4_t vd1 = vdupq_n_f32(d1[g]);
                for (int j = 0; j < G; j += 4) {
                    int c = c0 + j;
                    float32x4_t v = vmulq_f32(vld1q_f32(xb + c), vaddq_f32(vld1q_f32(b0 + c), vd0));
                    v = vfmaq_f32(v, vld1q_f32(xp + c), vaddq_f32(vld1q_f32(b1 + c), vd1));
                    vst1q_f32(yb + c, vaddq_f32(vld1q_f32(yb + c), v));
                }
            } else {
                for (int j = 0; j < G; j += 4) {
                    int c = c0 + j;
                    float32x4_t v = vmulq_f32(vld1q_f32(xb + c), vaddq_f32(vld1q_f32(b0 + c), vd0));
                    vst1q_f32(yb + c, vaddq_f32(vld1q_f32(yb + c), v));
                }
            }
        }
    }
}

// Fused conv_prep (io=0) + Q4_g128 quantization across ALL 7 threads (0 h2_buf traffic, 0 extra barrier!)
static void df_conv_prep_quant_q4_g128(const float *x, const float *kern, const float *base,
                                       int B, int H, int G, int tid, int nt) {
    int ng = H / G, nb = H / 32, n_g128 = H / 128, mpairs = (B + 1) / 2;
    int g_per_128 = 128 / G;
    const float *b0 = base;
    const float *b1 = base + H;
    int total_jobs = mpairs * n_g128;
    float tmp0[128] __attribute__((aligned(16)));
    float tmp1[128] __attribute__((aligned(16)));
    for (int job = tid; job < total_jobs; job += nt) {
        int mp = job / n_g128;
        int g128 = job % n_g128;
        int m0 = mp * 2, m1 = m0 + 1;
        int cg0 = g128 * g_per_128;
        // Row m0
        {
            const float *xb = x + (size_t)m0 * H;
            const float *xp = (m0 > 0) ? (x + (size_t)(m0 - 1) * H) : NULL;
            const float *d0 = kern + (size_t)m0 * (4 * ng);
            const float *d1 = d0 + ng;
            for (int k = 0; k < g_per_128; k++) {
                int cg = cg0 + k, c0 = cg * G;
                float32x4_t vd0 = vdupq_n_f32(d0[cg]);
                if (xp) {
                    float32x4_t vd1 = vdupq_n_f32(d1[cg]);
                    for (int j = 0; j < G; j += 4) {
                        int c = c0 + j;
                        float32x4_t v = vmulq_f32(vld1q_f32(xb + c), vaddq_f32(vld1q_f32(b0 + c), vd0));
                        v = vfmaq_f32(v, vld1q_f32(xp + c), vaddq_f32(vld1q_f32(b1 + c), vd1));
                        vst1q_f32(tmp0 + k * G + j, v);
                    }
                } else {
                    for (int j = 0; j < G; j += 4) {
                        int c = c0 + j;
                        vst1q_f32(tmp0 + k * G + j, vmulq_f32(vld1q_f32(xb + c), vaddq_f32(vld1q_f32(b0 + c), vd0)));
                    }
                }
            }
        }
        // Row m1
        const float *p1 = NULL;
        if (m1 < B) {
            const float *xb = x + (size_t)m1 * H;
            const float *xp = x + (size_t)(m1 - 1) * H;
            const float *d0 = kern + (size_t)m1 * (4 * ng);
            const float *d1 = d0 + ng;
            for (int k = 0; k < g_per_128; k++) {
                int cg = cg0 + k, c0 = cg * G;
                float32x4_t vd0 = vdupq_n_f32(d0[cg]);
                float32x4_t vd1 = vdupq_n_f32(d1[cg]);
                for (int j = 0; j < G; j += 4) {
                    int c = c0 + j;
                    float32x4_t v = vmulq_f32(vld1q_f32(xb + c), vaddq_f32(vld1q_f32(b0 + c), vd0));
                    v = vfmaq_f32(v, vld1q_f32(xp + c), vaddq_f32(vld1q_f32(b1 + c), vd1));
                    vst1q_f32(tmp1 + k * G + j, v);
                }
            }
            p1 = tmp1;
        }
        df_quant_q4_g128_pair_block(tmp0, p1, mp, g128, nb, n_g128);
    }
}

// Fused NEON 4-wide SiLU(g)*u + Q4_g128 quantization across ALL 7 threads (0 act_buf traffic, 0 scalar expf!)
static void df_silu_quant_q4_g128(const float *gu, int B, int FF, int tid, int nt) {
    int nb = FF / 32, n_g128 = FF / 128, mpairs = (B + 1) / 2;
    int total_jobs = mpairs * n_g128;
    const float32x4_t vone = vdupq_n_f32(1.0f);
    float tmp0[128] __attribute__((aligned(16)));
    float tmp1[128] __attribute__((aligned(16)));
    for (int job = tid; job < total_jobs; job += nt) {
        int mp = job / n_g128;
        int g128 = job % n_g128;
        int m0 = mp * 2, m1 = m0 + 1;
        int off = g128 * 128;
        const float *g0 = gu + (size_t)m0 * (2 * FF) + off;
        const float *u0 = g0 + FF;
        for (int j = 0; j < 128; j += 4) {
            float32x4_t gv = vld1q_f32(g0 + j);
            float32x4_t uv = vld1q_f32(u0 + j);
            float32x4_t sig = vdivq_f32(gv, vaddq_f32(vone, df_fast_expf4(vnegq_f32(gv))));
            vst1q_f32(tmp0 + j, vmulq_f32(sig, uv));
        }
        const float *p1 = NULL;
        if (m1 < B) {
            const float *g1 = gu + (size_t)m1 * (2 * FF) + off;
            const float *u1 = g1 + FF;
            for (int j = 0; j < 128; j += 4) {
                float32x4_t gv = vld1q_f32(g1 + j);
                float32x4_t uv = vld1q_f32(u1 + j);
                float32x4_t sig = vdivq_f32(gv, vaddq_f32(vone, df_fast_expf4(vnegq_f32(gv))));
                vst1q_f32(tmp1 + j, vmulq_f32(sig, uv));
            }
            p1 = tmp1;
        }
        df_quant_q4_g128_pair_block(tmp0, p1, mp, g128, nb, n_g128);
    }
}

// DSpark fused M=1 Markov bias + base_logits argmax over [q0, q1) (Q4_g128: 4.1 MB -> ~0.055 ms/pos!)
static void df_dspark_markov_argmax_q4_g128(int tid, const float *base_logits, int N, int K) {
    int n_g256 = K / 256;
    int n_q = N / 4;
    int q0 = (int)(n_q * S.w_pref[tid] + 0.5);
    int q1 = (int)(n_q * S.w_pref[tid + 1] + 0.5);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    float bv = -3.4e38f;
    int32_t bi = 0;

    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = DF.mk_w2_w + (size_t)q * n_g256 * 528;
        float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0);
        for (int g2 = 0; g2 < n_g256; g2++) {
            const uint8_t *p = wp + (size_t)g2 * 528;
            __builtin_prefetch(p + 528, 0, 0);
            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 512));
            float32x4_t s_a = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t s_b = vcvt_f32_f16(vget_high_f16(vs16));
            for (int gh = 0; gh < 2; gh++) {
                __asm__ volatile("" : "+r"(gh));
                int g = g2 * 2 + gh;
                float32x4_t sc4 = (gh == 0) ? s_a : s_b;
                float32x4_t vw0 = vzip1q_f32(sc4, sc4), vw1 = vzip2q_f32(sc4, sc4);
                const uint8_t *ph = p + gh * 256;
                int b_base = g * 4;
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                for (int sub = 0; sub < 2; sub++) {
                    __asm__ volatile("" : "+r"(sub));
                    const uint8_t *pb0 = ph + sub * 128;
                    const uint8_t *pb1 = pb0 + 64;
                    int be = b_base + sub * 2, bo = be + 1;
                    const int8_t *xe = DF.xq_i8mm + (size_t)be * 64;
                    const int8_t *xo = DF.xq_i8mm + (size_t)bo * 64;
                    for (int c = 0; c < 4; c++) {
                        int8x16_t vx_e = vld1q_s8(xe + c * 16);
                        int8x16_t vx_o = vld1q_s8(xo + c * 16);
                        uint8x16_t r0 = vld1q_u8(pb0 + c * 16);
                        uint8x16_t r1 = vld1q_u8(pb1 + c * 16);
                        a0 = vusmmlaq_s32(a0, vandq_u8(r0, vmask), vx_e);
                        a0 = vusmmlaq_s32(a0, vshrq_n_u8(r0, 4),   vx_o);
                        a1 = vusmmlaq_s32(a1, vandq_u8(r1, vmask), vx_e);
                        a1 = vusmmlaq_s32(a1, vshrq_n_u8(r1, 4),   vx_o);
                    }
                }
                float32x4_t xs  = vld1q_f32(DF.xs_us   + (size_t)g * 4);
                float32x4_t xsm = vld1q_f32(DF.xsum_us + (size_t)g * 4);
                vf0 = vfmaq_f32(vf0, vfmaq_f32(xsm, vcvtq_f32_s32(a0), xs), vw0);
                vf1 = vfmaq_f32(vf1, vfmaq_f32(xsm, vcvtq_f32_s32(a1), xs), vw1);
            }
        }
        float32x4_t tot = vaddq_f32(vld1q_f32(base_logits + r), vuzp1q_f32(vf0, vf1));
        float tv[4]; vst1q_f32(tv, tot);
        if (tv[0] > bv) { bv = tv[0]; bi = r + 0; }
        if (tv[1] > bv) { bv = tv[1]; bi = r + 1; }
        if (tv[2] > bv) { bv = tv[2]; bi = r + 2; }
        if (tv[3] > bv) { bv = tv[3]; bi = r + 3; }
    }
    DF.mk_best_v[tid] = bv;
    DF.mk_best_i[tid] = bi;
}

static void df_dspark_markov_argmax_q8(int tid, const float *base_logits, int N, int K) {
    int nb = K / 32, n_b2 = nb / 2;
    int n_q = N / 4;
    int q0 = (int)(n_q * S.w_pref[tid] + 0.5);
    int q1 = (int)(n_q * S.w_pref[tid + 1] + 0.5);
    float bv = -3.4e38f;
    int32_t bi = 0;

    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        const uint8_t *wp = DF.mk_w2_w + (size_t)q * n_b2 * 272;
        float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272;
            __builtin_prefetch(p + 544, 0, 0);
            int ba = b2 * 2, bb = ba + 1;
            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
            float32x4_t sa = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t sb = vcvt_f32_f16(vget_high_f16(vs16));
            float32x4_t sa0 = vcombine_f32(vget_low_f32(sa),  vget_low_f32(sa));
            float32x4_t sa1 = vcombine_f32(vget_high_f32(sa), vget_high_f32(sa));
            float32x4_t sb0 = vcombine_f32(vget_low_f32(sb),  vget_low_f32(sb));
            float32x4_t sb1 = vcombine_f32(vget_high_f32(sb), vget_high_f32(sb));
            #define DMQ8(BI, PW0, PW1, S0, S1) do { \
                const int8_t *w0 = (const int8_t *)(PW0), *w1 = (const int8_t *)(PW1); \
                const int8_t *x = DF.xq_i8mm + (size_t)(BI) * 64; \
                int8x16_t x0=vld1q_s8(x+0), x1=vld1q_s8(x+16), x2=vld1q_s8(x+32), x3=vld1q_s8(x+48); \
                int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, vld1q_s8(w0+0)), x1, vld1q_s8(w0+16)), x2, vld1q_s8(w0+32)), x3, vld1q_s8(w0+48)); \
                int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, vld1q_s8(w1+0)), x1, vld1q_s8(w1+16)), x2, vld1q_s8(w1+32)), x3, vld1q_s8(w1+48)); \
                float32x4_t xs = vld1q_f32(DF.xs_vec + (size_t)(BI) * 4); \
                vf0 = vfmaq_f32(vf0, vcvtq_f32_s32(a0), vmulq_f32(xs, (S0))); \
                vf1 = vfmaq_f32(vf1, vcvtq_f32_s32(a1), vmulq_f32(xs, (S1))); \
            } while (0)
            DMQ8(ba, p +   0, p +  64, sa0, sa1);
            DMQ8(bb, p + 128, p + 192, sb0, sb1);
            #undef DMQ8
        }
        float32x4_t tot = vaddq_f32(vld1q_f32(base_logits + r), vcombine_f32(vget_low_f32(vf0), vget_low_f32(vf1)));
        float tv[4]; vst1q_f32(tv, tot);
        if (tv[0] > bv) { bv = tv[0]; bi = r + 0; }
        if (tv[1] > bv) { bv = tv[1]; bi = r + 1; }
        if (tv[2] > bv) { bv = tv[2]; bi = r + 2; }
        if (tv[3] > bv) { bv = tv[3]; bi = r + 3; }
    }
    DF.mk_best_v[tid] = bv;
    DF.mk_best_i[tid] = bi;
}

// Exact zero-dequant NEON SDOT dot(q8_row1[K], q8_row2[K]): 16 vdotq_s32 ops for K=256 (~6x faster!)
static inline float df_dot_q8_q8(const int8_t *q1, const float *s1_f32, const int8_t *wq2, const uint16_t *ws2, int row2, int K) {
    int nb = K / 32;
    const int8_t *q2 = wq2 + (size_t)row2 * K;
    const __fp16 *s2 = (const __fp16 *)ws2 + (size_t)row2 * nb;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b += 4) {
        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q1 + (b+0)*32), vld1q_s8(q2 + (b+0)*32)), vld1q_s8(q1 + (b+0)*32 + 16), vld1q_s8(q2 + (b+0)*32 + 16));
        int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q1 + (b+1)*32), vld1q_s8(q2 + (b+1)*32)), vld1q_s8(q1 + (b+1)*32 + 16), vld1q_s8(q2 + (b+1)*32 + 16));
        int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q1 + (b+2)*32), vld1q_s8(q2 + (b+2)*32)), vld1q_s8(q1 + (b+2)*32 + 16), vld1q_s8(q2 + (b+2)*32 + 16));
        int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q1 + (b+3)*32), vld1q_s8(q2 + (b+3)*32)), vld1q_s8(q1 + (b+3)*32 + 16), vld1q_s8(q2 + (b+3)*32 + 16));
        int32x4_t sum4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        float32x4_t sc = vmulq_f32(vld1q_f32(s1_f32 + b), vcvt_f32_f16(vld1_f16(s2 + b)));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), sc);
    }
    return vaddvq_f32(acc);
}

static inline void df_prep_mk_pe(int32_t prev_tok, int K) {
    int nb = K / 32;
    const int8_t *q1 = DF.mk_w1_wq + (size_t)prev_tok * K;
    const __fp16 *s1 = (const __fp16 *)DF.mk_w1_ws + (size_t)prev_tok * nb;
    DF.mk_pe_q8 = q1;
    for (int b = 0; b < nb; b++) DF.mk_pe_sc[b] = (float)s1[b];
    float n2 = df_dot_q8_q8(q1, DF.mk_pe_sc, DF.mk_w1_wq, DF.mk_w1_ws, prev_tok, K);
    DF.mk_pe_norm = sqrtf(n2 > 0.0f ? n2 : 0.0f) * 1.0005f;
}

static inline float df_dspark_conf(int bi, int32_t prev_tok) {
    if (!DF.conf_w) return 0.5f;
    df_dequant_q8_row(DF.mk_w1_wq, DF.mk_w1_ws, prev_tok, DF.rank, 1.0f, DF.mk_pe);
    const float *hb = DF.h_buf + (size_t)(bi + (DF.sample_from_anchor ? 0 : 1)) * DF.H;
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    for (int j = 0; j < DF.H; j += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(hb + j),     vld1q_f32(DF.conf_w + j));
        a1 = vfmaq_f32(a1, vld1q_f32(hb + j + 4), vld1q_f32(DF.conf_w + j + 4));
    }
    for (int j = 0; j < DF.rank; j += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(DF.mk_pe + j),     vld1q_f32(DF.conf_w + DF.H + j));
        a1 = vfmaq_f32(a1, vld1q_f32(DF.mk_pe + j + 4), vld1q_f32(DF.conf_w + DF.H + j + 4));
    }
    float cf = vaddvq_f32(vaddq_f32(a0, a1)) + DF.conf_b;
    if (cf > 40.0f) cf = 40.0f; else if (cf < -40.0f) cf = -40.0f;
    return 1.0f / (1.0f + expf(-cf));
}

// 100% Mathematically Exact Cauchy-Schwarz Pruned Markov Argmax (zero-dequant SDOT!):
static void df_dspark_markov_argmax_pruned(int tid, const float *bl, int N, int K, float pe_norm, float seed_v, int32_t seed_i) {
    int n_q = N / 4;
    int q0 = (int)(n_q * S.w_pref[tid] + 0.5);
    int q1 = (int)(n_q * S.w_pref[tid + 1] + 0.5);
    const float *wn = DF.mk_w2_norm;
    const float32x4_t vpn = vdupq_n_f32(pe_norm);
    const int8_t *q1p = DF.mk_pe_q8;
    const float *s1p = DF.mk_pe_sc;
    float bv = seed_v;
    int32_t bi = seed_i;

    for (int q = q0; q < q1; q++) {
        int r = q * 4;
        float32x4_t vbl = vld1q_f32(bl + r);
        float32x4_t vub = vfmaq_f32(vbl, vpn, vld1q_f32(wn + r));
        if (__builtin_expect(vmaxvq_f32(vub) <= bv, 1)) continue;
        float ub[4]; vst1q_f32(ub, vub);
        for (int k = 0; k < 4; k++) {
            if (ub[k] > bv) {
                float val = bl[r + k] + df_dot_q8_q8(q1p, s1p, DF.mk_w2_wq, DF.mk_w2_ws, r + k, K);
                if (val > bv) { bv = val; bi = r + k; }
            }
        }
    }
    DF.mk_best_v[tid] = bv;
    DF.mk_best_i[tid] = bi;
}

// 100% Mathematically Exact 2-Level Coarse (64-row) + Fine (4-row) Cauchy-Schwarz Pruned Top-K (K <= 4) Markov Search!
static void df_dspark_markov_topk_pruned(int tid, const float *bl, const float *blk_bl, int N, int K, int topk, float pe_norm, float seed_k_val) {
    int nt = S.nt;
    int n_blk = DF.mk_n_blk;
    int b0 = (int)(n_blk * S.w_pref[tid] + 0.5);
    int b1 = (int)(n_blk * S.w_pref[tid + 1] + 0.5);
    const float *wn = DF.mk_w2_norm;
    const float *blk_wn = DF.mk_w2_blk_max_norm;
    const float32x4_t vpn = vdupq_n_f32(pe_norm);
    const int8_t *q1p = DF.mk_pe_q8;
    const float *s1p = DF.mk_pe_sc;
    float tv[4]; int32_t ti[4];
    for (int j = 0; j < topk; j++) { tv[j] = -3.4e38f; ti[j] = -1; }
    float thresh = seed_k_val;

    for (int blk = b0; blk < b1; blk++) {
        // Conservative coarse 64-row Cauchy-Schwarz upper bound: skips ~95%+ of 32K vocab in 1 FMA!
        if (__builtin_expect(blk_bl[blk] + pe_norm * blk_wn[blk] <= thresh, 1)) continue;
        int q_end = (blk + 1) * 16;
        for (int q = blk * 16; q < q_end; q++) {
            int r = q * 4;
            float32x4_t vbl = vld1q_f32(bl + r);
            float32x4_t vub = vfmaq_f32(vbl, vpn, vld1q_f32(wn + r));
            if (__builtin_expect(vmaxvq_f32(vub) <= thresh, 1)) continue;
            float ub[4]; vst1q_f32(ub, vub);
            for (int k = 0; k < 4; k++) {
                if (ub[k] > thresh) {
                    float val = bl[r + k] + df_dot_q8_q8(q1p, s1p, DF.mk_w2_wq, DF.mk_w2_ws, r + k, K);
                    if (val > tv[topk - 1]) {
                        topk_maybe_insert(tv, ti, topk, val, r + k);
                        if (tv[topk - 1] > thresh) thresh = tv[topk - 1];
                    }
                }
            }
        }
    }
    if (tid == nt - 1) {
        int q_tot = N / 4;
        for (int q = n_blk * 16; q < q_tot; q++) {
            int r = q * 4;
            float32x4_t vbl = vld1q_f32(bl + r);
            float32x4_t vub = vfmaq_f32(vbl, vpn, vld1q_f32(wn + r));
            if (__builtin_expect(vmaxvq_f32(vub) <= thresh, 1)) continue;
            float ub[4]; vst1q_f32(ub, vub);
            for (int k = 0; k < 4; k++) {
                if (ub[k] > thresh) {
                    float val = bl[r + k] + df_dot_q8_q8(q1p, s1p, DF.mk_w2_wq, DF.mk_w2_ws, r + k, K);
                    if (val > tv[topk - 1]) {
                        topk_maybe_insert(tv, ti, topk, val, r + k);
                        if (tv[topk - 1] > thresh) thresh = tv[topk - 1];
                    }
                }
            }
        }
    }
    for (int j = 0; j < topk; j++) { DF.mk_topv[tid][j] = tv[j]; DF.mk_topi[tid][j] = ti[j]; }
}

static size_t df_row_bytes_for_4(int K, int fmt) {
    if (fmt == 1) return (size_t)(K / 256) * 528;
    if (fmt == 2) return (size_t)(K / 64)  * 160;
    return (size_t)(K / 64) * 272;
}

static void worker_run_dflash2(WorkerState *w) {
    int tid = w->tid, nt = S.nt, ls = 0;
    int H = DF.H, FF = DF.FF, NH = DF.NH, NKV = DF.NKV, HD = DF.HD, B = DF.B, G = DF.conv_g;
    int bfmt = DF.body_fmt;
    int kv_dim = NKV * HD, q_dim = NH * HD, qkv_dim = q_dim + 2 * kv_dim;
    size_t kv_w_off = (size_t)(q_dim / 4) * df_row_bytes_for_4(H, bfmt);

    double t0 = (tid == 0) ? now_s() : 0.0;

    // -----------------------------------------------------------------
    // STAGE 1: Append newly committed target aux hidden states to KV cache
    // -----------------------------------------------------------------
    if (DF.in_n_aux > 0) {
        int aux_dim = DF.n_aux * H;
        int done = 0;
        while (done < DF.in_n_aux) {
            int ch = DF.in_n_aux - done;
            if (ch > B) ch = B;
            int pos0 = DF.in_ctx_pos0 + done;
            const float *aux_ptr = DF.in_aux + (size_t)done * aux_dim;

            // fc: [ch, n_aux*H] -> [ch, H]
            df_quant_x_parallel(aux_ptr, ch, aux_dim, bfmt, tid, nt);
            df_barrier(&ls);
            df_gemm_run(DF.fc_w, bfmt, H, aux_dim, ch, DF.fc_buf, tid);
            df_barrier(&ls);

            // enc.output_norm on ch rows
            for (int r = tid; r < ch; r += nt) {
                df_rms_norm_row(DF.fc_buf + (size_t)r * H, DF.enc_norm, H, DF.eps, DF.h_buf + (size_t)r * H);
            }
            df_barrier(&ls);

            // Quantize enc_out [ch, H] ONCE for all 5 layers' K,V projections!
            df_quant_x_parallel(DF.h_buf, ch, H, bfmt, tid, nt);
            df_barrier(&ls);

            for (int l = 0; l < DF.nl; l++) {
                // Project K,V together using tail slice of qkv_w ([1024, 1536])!
                df_gemm_run(DF.L[l].qkv_w + kv_w_off, bfmt, 2 * kv_dim, H, ch, DF.kv_tmp, tid);
                df_barrier(&ls);

                // k_norm + RoPE + store into persistent FP16 k_cache[l][pos0..pos0+ch], v_cache[l][pos0..pos0+ch]
                float k_tmp[DF_MAX_H] __attribute__((aligned(16)));
                for (int r = tid; r < ch; r += nt) {
                    int p = pos0 + r;
                    const float *src_k = DF.kv_tmp + (size_t)r * (2 * kv_dim);
                    const float *src_v = src_k + kv_dim;
                    __fp16 *dst_k = DF.k_cache[l] + (size_t)p * kv_dim;
                    __fp16 *dst_v = DF.v_cache[l] + (size_t)p * kv_dim;
                    const float *cp = DF.rope_cos + (size_t)p * HD;
                    const float *sp = DF.rope_sin + (size_t)p * HD;
                    for (int kh = 0; kh < NKV; kh++) {
                        df_rms_norm_row(src_k + kh * HD, DF.L[l].k_norm, HD, DF.eps, k_tmp);
                        df_apply_rope_head(k_tmp, cp, sp, HD);
                        for (int j = 0; j < HD; j += 8) {
                            vst1q_f16(dst_k + kh * HD + j, vcombine_f16(vcvt_f16_f32(vld1q_f32(k_tmp + j)), vcvt_f16_f32(vld1q_f32(k_tmp + j + 4))));
                        }
                    }
                    for (int j = 0; j < kv_dim; j += 8) {
                        vst1q_f16(dst_v + j, vcombine_f16(vcvt_f16_f32(vld1q_f32(src_v + j)), vcvt_f16_f32(vld1q_f32(src_v + j + 4))));
                    }
                }
                df_barrier(&ls);
            }
            done += ch;
        }
        if (tid == 0) DF.ctx_len = DF.in_ctx_pos0 + DF.in_n_aux;
        df_barrier(&ls);
    }

    double t1 = (tid == 0) ? now_s() : 0.0;
    if (tid == 0) DF.t_ctx_ms = (t1 - t0) * 1e3;
    if (DF.job_mode == 0) return;

    // -----------------------------------------------------------------
    // STAGE 2: 5-Layer Parallel Block-Diffusion Forward Pass (M = B_run <= 16)
    // -----------------------------------------------------------------
    int B_run = (DF.in_B_run > 0 && DF.in_B_run <= B) ? DF.in_B_run : B;
    if (DF.is_dspark) {
        // S5: Parallel Stage-2 embed dequant + L0 input_layernorm in ONE pass (deletes 1 barrier!)
        for (int b = tid; b < B_run; b += nt) {
            float *xb = DF.x_buf + (size_t)b * H;
            if (b == 0) {
                df_dequant_q8_row(DF.emb_wq, DF.emb_ws, DF.in_anchor_tok, H, DF.emb_scale, xb);
            } else {
                int32_t ctok = DF.carry_toks[b - 1];
                if (DF.carry_alpha > 1e-4f && ctok >= 0 && ctok < 262144) {
                    df_dequant_q8_row(DF.emb_wq, DF.emb_ws, ctok, H, DF.emb_scale, xb);
                    float a = DF.carry_alpha, ia = 1.0f - a;
                    for (int j = 0; j < H; j++) xb[j] = ia * DF.emb_mask[j] + a * xb[j];
                } else {
                    memcpy(xb, DF.emb_mask, (size_t)H * 4);
                }
            }
            df_rms_norm_row(xb, DF.L[0].attn_norm, H, DF.eps, DF.h_buf + (size_t)b * H);
        }
        df_barrier(&ls);
    } else {
        if (tid == 0) {
            df_dequant_q8_row(DF.emb_wq, DF.emb_ws, DF.in_anchor_tok, H, DF.emb_scale, DF.x_buf);
            for (int b = 1; b < B_run; b++) {
                int32_t ctok = DF.carry_toks[b - 1];
                if (DF.carry_alpha > 1e-4f && ctok >= 0 && ctok < 262144) {
                    df_dequant_q8_row(DF.emb_wq, DF.emb_ws, ctok, H, DF.emb_scale, DF.x_buf + (size_t)b * H);
                    float a = DF.carry_alpha, ia = 1.0f - a;
                    float *xb = DF.x_buf + (size_t)b * H;
                    for (int j = 0; j < H; j++) xb[j] = ia * DF.emb_mask[j] + a * xb[j];
                } else {
                    memcpy(DF.x_buf + (size_t)b * H, DF.emb_mask, (size_t)H * 4);
                }
            }
        }
        df_barrier(&ls);
    }

    int ctx_len = DF.ctx_len;
    int anchor_pos = DF.in_anchor_pos;
    int n_rep = NH / NKV;
    float attn_scale = 1.0f / sqrtf((float)HD);

    for (int l = 0; l < DF.nl; l++) {
        // 1. input_layernorm (already fused into previous layer's residual add / Stage-2 entry when DF.is_dspark!)
        if (!DF.is_dspark) {
            for (int b = tid; b < B_run; b += nt) {
                df_rms_norm_row(DF.x_buf + (size_t)b * H, DF.L[l].attn_norm, H, DF.eps, DF.h_buf + (size_t)b * H);
            }
            df_barrier(&ls);
        }

        // 2. attn_conv.prepare (DFlash2 only) + 3. Fused QKV [B_run, H] -> [B_run, qkv_dim]
        if (DF.is_dspark) {
            df_quant_x_parallel(DF.h_buf, B_run, H, bfmt, tid, nt);
            df_barrier(&ls);
        } else {
            df_quant_x_parallel(DF.h_buf, B_run, H, bfmt, tid, nt);
            df_barrier(&ls);
            df_gemm_run(DF.L[l].attn_conv_w, bfmt, 4 * (H / G), H, B_run, DF.conv_k, tid);
            df_barrier(&ls);
            if (bfmt == 1) {
                df_conv_prep_quant_q4_g128(DF.h_buf, DF.conv_k, DF.L[l].attn_conv_base, B_run, H, G, tid, nt);
                df_barrier(&ls);
            } else {
                df_grouped_conv(DF.h_buf, DF.conv_k, DF.L[l].attn_conv_base, 0, B_run, H, G, DF.h2_buf, tid, nt);
                df_barrier(&ls);
                df_quant_x_parallel(DF.h2_buf, B_run, H, bfmt, tid, nt);
                df_barrier(&ls);
            }
        }
        df_gemm_run(DF.L[l].qkv_w, bfmt, qkv_dim, H, B_run, DF.qkv_buf, tid);
        df_barrier(&ls);

        // 4. Q norm+RoPE in-place + K norm+RoPE + V store into FP16 cache tail [ctx_len .. ctx_len + B_run)
        {
            float k_tmp[DF_MAX_H] __attribute__((aligned(16)));
            for (int b = tid; b < B_run; b += nt) {
                int p = anchor_pos + b;
                float *row = DF.qkv_buf + (size_t)b * qkv_dim;
                float *qr = row;
                const float *kr = row + q_dim;
                const float *vr = kr + kv_dim;
                const float *cp = DF.rope_cos + (size_t)p * HD;
                const float *sp = DF.rope_sin + (size_t)p * HD;
                for (int qh = 0; qh < NH; qh++) {
                    df_rms_norm_row(qr + qh * HD, DF.L[l].q_norm, HD, DF.eps, qr + qh * HD);
                    df_apply_rope_head(qr + qh * HD, cp, sp, HD);
                }
                __fp16 *dk = DF.k_cache[l] + (size_t)(ctx_len + b) * kv_dim;
                __fp16 *dv = DF.v_cache[l] + (size_t)(ctx_len + b) * kv_dim;
                for (int kh = 0; kh < NKV; kh++) {
                    df_rms_norm_row(kr + kh * HD, DF.L[l].k_norm, HD, DF.eps, k_tmp);
                    df_apply_rope_head(k_tmp, cp, sp, HD);
                    for (int j = 0; j < HD; j += 8) {
                        vst1q_f16(dk + kh * HD + j, vcombine_f16(vcvt_f16_f32(vld1q_f32(k_tmp + j)), vcvt_f16_f32(vld1q_f32(k_tmp + j + 4))));
                    }
                }
                for (int j = 0; j < kv_dim; j += 8) {
                    vst1q_f16(dv + j, vcombine_f16(vcvt_f16_f32(vld1q_f32(vr + j)), vcvt_f16_f32(vld1q_f32(vr + j + 4))));
                }
            }
        }
        df_barrier(&ls);

        // 5. GQA-Grouped Attention over [lo .. t_end): 3 query heads per KV head share ONE K[t] and V[t] load (3x less KV BW!)
        int T_tot = ctx_len + B_run;
        int swa_w = DF.is_swa[l] ? DF.W_swa : 0;
        int n_jobs = NKV * B_run;
        for (int idx = tid; idx < n_jobs; idx += nt) {
            int b = idx / NKV;
            int kh = idx % NKV;
            int qh0 = kh * n_rep;
            int lo = 0;
            if (swa_w > 0) {
                int qpos = anchor_pos + b;
                int wlo = qpos - swa_w + 1;
                if (wlo > 0) lo = wlo;
                if (lo > ctx_len) lo = ctx_len;
            }
            int t_end = (swa_w > 0 && DF.swa_causal) ? (ctx_len + b + 1) : T_tot;
            int len = t_end - lo;

            if (n_rep == 3) {
                const float *qv0 = DF.qkv_buf + (size_t)b * qkv_dim + (qh0 + 0) * HD;
                const float *qv1 = qv0 + HD;
                const float *qv2 = qv1 + HD;
                float *ov0 = DF.attn_buf + (size_t)b * q_dim + (qh0 + 0) * HD;
                float *ov1 = ov0 + HD;
                float *ov2 = ov1 + HD;
                float *sc_base = DF.attn_scores + (size_t)tid * 3 * DF.attn_scores_stride;
                float *sc0 = sc_base;
                float *sc1 = sc_base + DF.attn_scores_stride;
                float *sc2 = sc_base + 2 * DF.attn_scores_stride;
                float mx0 = -3.4e38f, mx1 = -3.4e38f, mx2 = -3.4e38f;
                for (int t = lo; t < t_end; t++) {
                    const __fp16 *kt = DF.k_cache[l] + (size_t)t * kv_dim + kh * HD;
                    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
                    float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0), b2 = vdupq_n_f32(0);
                    for (int j = 0; j < HD; j += 8) {
                        float16x8_t kh8 = vld1q_f16(kt + j);
                        float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kh8));
                        float32x4_t k1 = vcvt_f32_f16(vget_high_f16(kh8));
                        a0 = vfmaq_f32(a0, vld1q_f32(qv0 + j + 0), k0);
                        b0 = vfmaq_f32(b0, vld1q_f32(qv0 + j + 4), k1);
                        a1 = vfmaq_f32(a1, vld1q_f32(qv1 + j + 0), k0);
                        b1 = vfmaq_f32(b1, vld1q_f32(qv1 + j + 4), k1);
                        a2 = vfmaq_f32(a2, vld1q_f32(qv2 + j + 0), k0);
                        b2 = vfmaq_f32(b2, vld1q_f32(qv2 + j + 4), k1);
                    }
                    float s0 = vaddvq_f32(vaddq_f32(a0, b0)) * attn_scale;
                    float s1 = vaddvq_f32(vaddq_f32(a1, b1)) * attn_scale;
                    float s2 = vaddvq_f32(vaddq_f32(a2, b2)) * attn_scale;
                    sc0[t - lo] = s0; if (s0 > mx0) mx0 = s0;
                    sc1[t - lo] = s1; if (s1 > mx1) mx1 = s1;
                    sc2[t - lo] = s2; if (s2 > mx2) mx2 = s2;
                }
                float *scs[3] = {sc0, sc1, sc2};
                float mxs[3] = {mx0, mx1, mx2};
                float invs[3];
                for (int r = 0; r < 3; r++) {
                    float *sc = scs[r];
                    float32x4_t vmx = vdupq_n_f32(mxs[r]), vsm = vdupq_n_f32(0.0f);
                    int i = 0;
                    for (; i + 4 <= len; i += 4) {
                        float32x4_t ev = df_fast_expf4(vsubq_f32(vld1q_f32(sc + i), vmx));
                        vst1q_f32(sc + i, ev);
                        vsm = vaddq_f32(vsm, ev);
                    }
                    float sm = vaddvq_f32(vsm);
                    for (; i < len; i++) { float e = expf(sc[i] - mxs[r]); sc[i] = e; sm += e; }
                    invs[r] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                }
                memset(ov0, 0, (size_t)HD * 4);
                memset(ov1, 0, (size_t)HD * 4);
                memset(ov2, 0, (size_t)HD * 4);
                for (int i = 0; i < len; i++) {
                    float w0 = sc0[i] * invs[0], w1 = sc1[i] * invs[1], w2 = sc2[i] * invs[2];
                    if (w0 < 1e-7f && w1 < 1e-7f && w2 < 1e-7f) continue;
                    float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
                    const __fp16 *vt = DF.v_cache[l] + (size_t)(lo + i) * kv_dim + kh * HD;
                    for (int j = 0; j < HD; j += 8) {
                        float16x8_t vh8 = vld1q_f16(vt + j);
                        float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh8));
                        float32x4_t v1 = vcvt_f32_f16(vget_high_f16(vh8));
                        vst1q_f32(ov0 + j + 0, vfmaq_f32(vld1q_f32(ov0 + j + 0), v0, vw0));
                        vst1q_f32(ov0 + j + 4, vfmaq_f32(vld1q_f32(ov0 + j + 4), v1, vw0));
                        vst1q_f32(ov1 + j + 0, vfmaq_f32(vld1q_f32(ov1 + j + 0), v0, vw1));
                        vst1q_f32(ov1 + j + 4, vfmaq_f32(vld1q_f32(ov1 + j + 4), v1, vw1));
                        vst1q_f32(ov2 + j + 0, vfmaq_f32(vld1q_f32(ov2 + j + 0), v0, vw2));
                        vst1q_f32(ov2 + j + 4, vfmaq_f32(vld1q_f32(ov2 + j + 4), v1, vw2));
                    }
                }
            } else {
                for (int r = 0; r < n_rep; r++) {
                    int qh = qh0 + r;
                    const float *qv = DF.qkv_buf + (size_t)b * qkv_dim + qh * HD;
                    float *ov = DF.attn_buf + (size_t)b * q_dim + qh * HD;
                    float *scores = DF.attn_scores + (size_t)tid * 3 * DF.attn_scores_stride;
                    float mx = -3.4e38f;
                    for (int t = lo; t < t_end; t++) {
                        const __fp16 *kt = DF.k_cache[l] + (size_t)t * kv_dim + kh * HD;
                        float32x4_t d0 = vdupq_n_f32(0), d1 = vdupq_n_f32(0);
                        for (int j = 0; j < HD; j += 8) {
                            float16x8_t kh8 = vld1q_f16(kt + j);
                            d0 = vfmaq_f32(d0, vld1q_f32(qv + j + 0), vcvt_f32_f16(vget_low_f16(kh8)));
                            d1 = vfmaq_f32(d1, vld1q_f32(qv + j + 4), vcvt_f32_f16(vget_high_f16(kh8)));
                        }
                        float sc = vaddvq_f32(vaddq_f32(d0, d1)) * attn_scale;
                        scores[t - lo] = sc;
                        if (sc > mx) mx = sc;
                    }
                    float sm = 0.0f;
                    float32x4_t vmx = vdupq_n_f32(mx), vsm = vdupq_n_f32(0.0f);
                    int i = 0;
                    for (; i + 4 <= len; i += 4) {
                        float32x4_t ev = df_fast_expf4(vsubq_f32(vld1q_f32(scores + i), vmx));
                        vst1q_f32(scores + i, ev);
                        vsm = vaddq_f32(vsm, ev);
                    }
                    sm = vaddvq_f32(vsm);
                    for (; i < len; i++) { float e = expf(scores[i] - mx); scores[i] = e; sm += e; }
                    float inv_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                    memset(ov, 0, (size_t)HD * 4);
                    for (int i2 = 0; i2 < len; i2++) {
                        float wv = scores[i2] * inv_sm;
                        if (wv < 1e-7f) continue;
                        float32x4_t vw = vdupq_n_f32(wv);
                        const __fp16 *vt = DF.v_cache[l] + (size_t)(lo + i2) * kv_dim + kh * HD;
                        for (int j = 0; j < HD; j += 8) {
                            float16x8_t vh8 = vld1q_f16(vt + j);
                            vst1q_f32(ov + j + 0, vfmaq_f32(vld1q_f32(ov + j + 0), vcvt_f32_f16(vget_low_f16(vh8)), vw));
                            vst1q_f32(ov + j + 4, vfmaq_f32(vld1q_f32(ov + j + 4), vcvt_f32_f16(vget_high_f16(vh8)), vw));
                        }
                    }
                }
            }
        }
        df_barrier(&ls);

        // 6. o_proj -> h_buf -> residual add (+ attn_conv.finish for DFlash2)
        df_quant_x_parallel(DF.attn_buf, B_run, q_dim, bfmt, tid, nt);
        df_barrier(&ls);
        df_gemm_run(DF.L[l].o_w, bfmt, H, q_dim, B_run, DF.h_buf, tid);
        df_barrier(&ls);
        if (DF.is_dspark) {
            // S5: Fused residual add + post_attention_layernorm in ONE pass (deletes 1 barrier + 1 full L2 scan per layer!)
            for (int b = tid; b < B_run; b += nt) {
                df_res_add_rms_norm_row(DF.x_buf + (size_t)b * H, DF.h_buf + (size_t)b * H, DF.L[l].ffn_norm, H, DF.eps, DF.h_buf + (size_t)b * H);
            }
            df_barrier(&ls);
            df_quant_x_parallel(DF.h_buf, B_run, H, bfmt, tid, nt);
            df_barrier(&ls);
        } else {
            df_grouped_conv_add(DF.h_buf, DF.conv_k, DF.L[l].attn_conv_base, 1, B_run, H, G, DF.x_buf, tid, nt);
            df_barrier(&ls);

            // 7. post_attention_layernorm -> ffn_conv.prepare
            for (int b = tid; b < B_run; b += nt) {
                df_rms_norm_row(DF.x_buf + (size_t)b * H, DF.L[l].ffn_norm, H, DF.eps, DF.h_buf + (size_t)b * H);
            }
            df_barrier(&ls);
            df_quant_x_parallel(DF.h_buf, B_run, H, bfmt, tid, nt);
            df_barrier(&ls);
            df_gemm_run(DF.L[l].ffn_conv_w, bfmt, 4 * (H / G), H, B_run, DF.conv_k, tid);
            df_barrier(&ls);
            if (bfmt == 1) {
                df_conv_prep_quant_q4_g128(DF.h_buf, DF.conv_k, DF.L[l].ffn_conv_base, B_run, H, G, tid, nt);
                df_barrier(&ls);
            } else {
                df_grouped_conv(DF.h_buf, DF.conv_k, DF.L[l].ffn_conv_base, 0, B_run, H, G, DF.h2_buf, tid, nt);
                df_barrier(&ls);
                df_quant_x_parallel(DF.h2_buf, B_run, H, bfmt, tid, nt);
                df_barrier(&ls);
            }
        }

        // 8. Fused Gate+Up -> Fused NEON SiLU(gate)*up + quant -> Down -> residual
        df_gemm_run(DF.L[l].gu_w, bfmt, 2 * FF, H, B_run, DF.gu_buf, tid);
        df_barrier(&ls);

        if (bfmt == 1) {
            df_silu_quant_q4_g128(DF.gu_buf, B_run, FF, tid, nt);
            df_barrier(&ls);
        } else {
            const float32x4_t vone = vdupq_n_f32(1.0f);
            for (int b = tid; b < B_run; b += nt) {
                const float *g = DF.gu_buf + (size_t)b * (2 * FF);
                const float *u = g + FF;
                float *a = DF.act_buf + (size_t)b * FF;
                for (int j = 0; j < FF; j += 4) {
                    float32x4_t gv = vld1q_f32(g + j);
                    vst1q_f32(a + j, vmulq_f32(vdivq_f32(gv, vaddq_f32(vone, df_fast_expf4(vnegq_f32(gv)))), vld1q_f32(u + j)));
                }
            }
            df_barrier(&ls);
            df_quant_x_parallel(DF.act_buf, B_run, FF, bfmt, tid, nt);
            df_barrier(&ls);
        }
        df_gemm_run(DF.L[l].dn_w, bfmt, H, FF, B_run, DF.h_buf, tid);
        df_barrier(&ls);

        if (DF.is_dspark) {
            // S5: Fused FFN residual add + next layer's input_layernorm (or final output_norm on last layer!)
            if (l + 1 < DF.nl) {
                for (int b = tid; b < B_run; b += nt) {
                    df_res_add_rms_norm_row(DF.x_buf + (size_t)b * H, DF.h_buf + (size_t)b * H, DF.L[l + 1].attn_norm, H, DF.eps, DF.h_buf + (size_t)b * H);
                }
            } else {
                int row_off_f = DF.sample_from_anchor ? 0 : 1;
                int max_d_f = B_run - row_off_f;
                int n_draft_f = (DF.in_n_draft > 0 && DF.in_n_draft <= max_d_f) ? DF.in_n_draft : max_d_f;
                for (int b = tid; b < n_draft_f; b += nt) {
                    int sr = b + row_off_f;
                    df_res_add_rms_norm_row(DF.x_buf + (size_t)sr * H, DF.h_buf + (size_t)sr * H, DF.out_norm, H, DF.eps, DF.h_buf + (size_t)sr * H);
                }
            }
        } else {
            df_grouped_conv_add(DF.h_buf, DF.conv_k, DF.L[l].ffn_conv_base, 1, B_run, H, G, DF.x_buf, tid, nt);
        }
        df_barrier(&ls);
    }

    // Final output_norm: already fused into final layer residual when DF.is_dspark!
    int row_off = DF.sample_from_anchor ? 0 : 1;
    int max_d = B_run - row_off;
    int n_draft = (DF.in_n_draft > 0 && DF.in_n_draft <= max_d) ? DF.in_n_draft : max_d;
    if (!DF.is_dspark) {
        for (int b = tid; b < n_draft; b += nt) {
            df_rms_norm_row(DF.x_buf + (size_t)(b + row_off) * H, DF.out_norm, H, DF.eps, DF.h_buf + (size_t)b * H);
        }
        df_barrier(&ls);
    }

    double t2 = (tid == 0) ? now_s() : 0.0;
    if (tid == 0) DF.t_body_ms = (t2 - t1) * 1e3;

    // -----------------------------------------------------------------
    // DSPARK STAGE 3 + 4: Native 32K Draft Head + Sequential Markov + ConfidenceHead!
    // -----------------------------------------------------------------
    if (DF.is_dspark) {
        df_quant_x_parallel(DF.h_buf + (size_t)row_off * H, n_draft, H, DF.head_fmt, tid, nt);
        df_barrier(&ls);
        int fuse_head_tree = (DF.job_mode == 2 && DF.mk_w2_wq && DF.mk_w2_norm && DF.mk_w1_wq && DF.mk_n_blk > 0);
        if (fuse_head_tree) {
            // S6: Compute 64-row block GEMM + immediate L1-hot 64-row block max & per-worker unary top-K across all depths!
            // Eliminates second 896 KB DRAM/L2 scan of dspark_logits AND eliminates 7 barriers inside tree loop!
            int tk_f = DF.tree_k;
            if (tk_f < 1) tk_f = 1; else if (tk_f > 4) tk_f = 4;
            int n_blk = DF.mk_n_blk;
            int b0 = (int)(n_blk * S.w_pref[tid] + 0.5);
            int b1 = (int)(n_blk * S.w_pref[tid + 1] + 0.5);
            float utv[DF_MAX_B][4];
            int32_t uti[DF_MAX_B][4];
            for (int bi = 0; bi < n_draft; bi++) {
                for (int j = 0; j < tk_f; j++) { utv[bi][j] = -3.4e38f; uti[bi][j] = -1; }
            }
            for (int blk = b0; blk < b1; blk++) {
                df_gemm_range(DF.head_w, DF.head_fmt, DF.head_N, H, n_draft, DF.dspark_logits, blk * 16, (blk + 1) * 16);
                for (int bi = 0; bi < n_draft; bi++) {
                    const float *bl = DF.dspark_logits + (size_t)bi * DF.head_N;
                    const float *bp = bl + blk * 64;
                    float32x4_t m0 = vmaxq_f32(vld1q_f32(bp +  0), vld1q_f32(bp +  4));
                    float32x4_t m1 = vmaxq_f32(vld1q_f32(bp +  8), vld1q_f32(bp + 12));
                    float32x4_t m2 = vmaxq_f32(vld1q_f32(bp + 16), vld1q_f32(bp + 20));
                    float32x4_t m3 = vmaxq_f32(vld1q_f32(bp + 24), vld1q_f32(bp + 28));
                    float32x4_t m4 = vmaxq_f32(vld1q_f32(bp + 32), vld1q_f32(bp + 36));
                    float32x4_t m5 = vmaxq_f32(vld1q_f32(bp + 40), vld1q_f32(bp + 44));
                    float32x4_t m6 = vmaxq_f32(vld1q_f32(bp + 48), vld1q_f32(bp + 52));
                    float32x4_t m7 = vmaxq_f32(vld1q_f32(bp + 56), vld1q_f32(bp + 60));
                    m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
                    m4 = vmaxq_f32(vmaxq_f32(m4, m5), vmaxq_f32(m6, m7));
                    float bmax = vmaxvq_f32(vmaxq_f32(m0, m4));
                    DF.dspark_blk_max_bl[(size_t)bi * n_blk + blk] = bmax;
                    if (__builtin_expect(bmax > utv[bi][tk_f - 1], 0)) {
                        int r0 = blk * 64, r1 = r0 + 64;
                        for (int r = r0; r < r1; r++) {
                            if (bl[r] > utv[bi][tk_f - 1]) topk_maybe_insert(utv[bi], uti[bi], tk_f, bl[r], r);
                        }
                    }
                }
            }
            if (tid == nt - 1 && n_blk * 16 < DF.head_N / 4) {
                df_gemm_range(DF.head_w, DF.head_fmt, DF.head_N, H, n_draft, DF.dspark_logits, n_blk * 16, DF.head_N / 4);
                for (int bi = 0; bi < n_draft; bi++) {
                    const float *bl = DF.dspark_logits + (size_t)bi * DF.head_N;
                    for (int r = n_blk * 64; r < DF.head_N; r++) {
                        if (bl[r] > utv[bi][tk_f - 1]) topk_maybe_insert(utv[bi], uti[bi], tk_f, bl[r], r);
                    }
                }
            }
            for (int bi = 0; bi < n_draft; bi++) {
                for (int j = 0; j < tk_f; j++) DF.unary_topi[bi][tid][j] = uti[bi][j];
            }
        } else {
            df_gemm_run(DF.head_w, DF.head_fmt, DF.head_N, H, n_draft, DF.dspark_logits, tid);
        }
        df_barrier(&ls);

        double t3 = (tid == 0) ? now_s() : 0.0;
        if (tid == 0) {
            DF.t_head_ms = (t3 - t2) * 1e3;
            DF.mk_prev_tok = DF.in_anchor_tok;
        }
        df_barrier(&ls);

        if (DF.job_mode == 2 && DF.mk_w2_wq && DF.mk_w2_norm && DF.mk_w1_wq) {
            // Dynamic Best-First Markov Speculative Tree (Sequoia / EAGLE-2 / LiteTree on parallel Block-Diffusion DSpark!)
            typedef struct {
                int32_t tok; int32_t parent; int32_t depth; float prob;
                float cf; float m01; float gap; int32_t rank; int32_t side;
                float mkd; float uagree; float ent; float carry;
            } TreeCand;
            static TreeCand pq[64];
            static int pq_n;
            int max_nodes = DF.tree_max_nodes;
            if (max_nodes > 12) max_nodes = 12;
            int tk = DF.tree_k;
            if (tk < 1) tk = 1; else if (tk > 4) tk = 4;

            if (tid == 0) {
                DF.out_toks[0]         = DF.in_anchor_tok;
                DF.out_tree_parent[0]  = -1;
                DF.out_tree_depth[0]   = 0;
                DF.out_probs[0]        = 1.0f;
                DF.out_tree_masks[0]   = 1u;
                DF.last_tree_cf[0]     = 1.0f;
                DF.last_tree_m01[0]    = 12.0f;
                DF.last_tree_gap[0]    = 0.0f;
                DF.last_tree_rank[0]   = 0;
                DF.last_tree_side[0]   = 0;
                DF.last_tree_mkd[0]    = 0.0f;
                DF.last_tree_uagree[0] = 1.0f;
                DF.last_tree_ent[0]    = 0.0f;
                DF.last_tree_carry[0]  = 0.0f;
                DF.tree_n_nodes       = 1;
                DF.tree_exp_node      = 0;
                DF.tree_exp_bi        = 0;
                pq_n                  = 0;
                for (int bi = 0; bi < DF_MAX_B; bi++) DF.unary_valid[bi] = (fuse_head_tree && bi < n_draft) ? 1 : 0;
            }
            df_barrier(&ls);

            while (1) {
                int cur_n = __atomic_load_n(&DF.tree_n_nodes, __ATOMIC_ACQUIRE);
                if (cur_n >= max_nodes) break;
                int exp_n = __atomic_load_n(&DF.tree_exp_node, __ATOMIC_ACQUIRE);
                int bi    = __atomic_load_n(&DF.tree_exp_bi,   __ATOMIC_ACQUIRE);
                df_barrier(&ls);
                if (exp_n >= 0) {
                    const float *bl = DF.dspark_logits + (size_t)bi * DF.head_N;
                    float *blk_bl = DF.dspark_blk_max_bl + (size_t)bi * DF.mk_n_blk;
                    if (!DF.unary_valid[bi]) {
                        // First expansion at depth `bi`: single NEON pass builds BOTH cached unary top-K AND 64-row block maxes!
                        int n_blk = DF.mk_n_blk;
                        int b0 = (int)(n_blk * S.w_pref[tid] + 0.5);
                        int b1 = (int)(n_blk * S.w_pref[tid + 1] + 0.5);
                        float utv[4]; int32_t uti[4];
                        for (int j = 0; j < tk; j++) { utv[j] = -3.4e38f; uti[j] = -1; }
                        for (int blk = b0; blk < b1; blk++) {
                            const float *bp = bl + blk * 64;
                            float32x4_t m0 = vmaxq_f32(vld1q_f32(bp +  0), vld1q_f32(bp +  4));
                            float32x4_t m1 = vmaxq_f32(vld1q_f32(bp +  8), vld1q_f32(bp + 12));
                            float32x4_t m2 = vmaxq_f32(vld1q_f32(bp + 16), vld1q_f32(bp + 20));
                            float32x4_t m3 = vmaxq_f32(vld1q_f32(bp + 24), vld1q_f32(bp + 28));
                            float32x4_t m4 = vmaxq_f32(vld1q_f32(bp + 32), vld1q_f32(bp + 36));
                            float32x4_t m5 = vmaxq_f32(vld1q_f32(bp + 40), vld1q_f32(bp + 44));
                            float32x4_t m6 = vmaxq_f32(vld1q_f32(bp + 48), vld1q_f32(bp + 52));
                            float32x4_t m7 = vmaxq_f32(vld1q_f32(bp + 56), vld1q_f32(bp + 60));
                            m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
                            m4 = vmaxq_f32(vmaxq_f32(m4, m5), vmaxq_f32(m6, m7));
                            float bmax = vmaxvq_f32(vmaxq_f32(m0, m4));
                            blk_bl[blk] = bmax;
                            if (__builtin_expect(bmax > utv[tk - 1], 0)) {
                                int r0 = blk * 64, r1 = r0 + 64;
                                for (int r = r0; r < r1; r++) {
                                    if (bl[r] > utv[tk - 1]) topk_maybe_insert(utv, uti, tk, bl[r], r);
                                }
                            }
                        }
                        if (tid == nt - 1) {
                            for (int r = n_blk * 64; r < DF.head_N; r++) {
                                if (bl[r] > utv[tk - 1]) topk_maybe_insert(utv, uti, tk, bl[r], r);
                            }
                        }
                        for (int j = 0; j < tk; j++) DF.unary_topi[bi][tid][j] = uti[j];
                        if (tid == 0) df_prep_mk_pe(DF.out_toks[exp_n], DF.rank);
                        df_barrier(&ls);
                        if (tid == 0) DF.unary_valid[bi] = 1;
                    } else {
                        // Cached depth `bi`: zero unary scan, zero extra barrier!
                        if (tid == 0) df_prep_mk_pe(DF.out_toks[exp_n], DF.rank);
                    }

                    if (tid == 0) {
                        // Tight top-K lower bound from all 7*tk cached unary seeds
                        float stv[4]; int32_t sti[4];
                        for (int j = 0; j < tk; j++) { stv[j] = -3.4e38f; sti[j] = -1; }
                        for (int t = 0; t < nt; t++) {
                            for (int j = 0; j < tk; j++) {
                                int32_t cid = DF.unary_topi[bi][t][j];
                                if (cid < 0) continue;
                                float v = bl[cid] + df_dot_q8_q8(DF.mk_pe_q8, DF.mk_pe_sc, DF.mk_w2_wq, DF.mk_w2_ws, cid, DF.rank);
                                topk_maybe_insert(stv, sti, tk, v, cid);
                            }
                        }
                        DF.mk_seed_k_val = stv[tk - 1] - 1e-4f;
                    }
                    df_barrier(&ls);

                    df_dspark_markov_topk_pruned(tid, bl, blk_bl, DF.head_N, DF.rank, tk, DF.mk_pe_norm, DF.mk_seed_k_val);
                    df_barrier(&ls);

                    if (tid == 0) {
                        float mv[4]; int32_t mi[4];
                        for (int j = 0; j < tk; j++) { mv[j] = -3.4e38f; mi[j] = -1; }
                        for (int t = 0; t < nt; t++) {
                            for (int j = 0; j < tk; j++) {
                                int32_t cid = DF.mk_topi[t][j];
                                if (cid < 0) continue;
                                int dup = 0;
                                for (int u = 0; u < tk; u++) if (mi[u] == cid) { dup = 1; break; }
                                if (!dup) topk_maybe_insert(mv, mi, tk, DF.mk_topv[t][j], cid);
                            }
                        }
                        float cf = df_dspark_conf(bi, DF.out_toks[exp_n]);
                        int nc = 0;
                        while (nc < tk && mi[nc] >= 0) nc++;
                        // LiteTree zero-cost candidate features: unary argmax agreement, Markov bigram delta, local entropy, prediction carry!
                        int32_t u_top0 = -1;
                        float u_topv = -3.4e38f;
                        for (int t = 0; t < nt; t++) {
                            int32_t uid = DF.unary_topi[bi][t][0];
                            if (uid >= 0 && bl[uid] > u_topv) { u_topv = bl[uid]; u_top0 = uid; }
                        }
                        float m01 = (nc > 1) ? (mv[0] - mv[1]) : 12.0f;
                        if (m01 < 0.0f) m01 = 0.0f; else if (m01 > 12.0f) m01 = 12.0f;
                        float ent_sum = 0.0f;
                        float mkd_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float ua_arr[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
                        float ch_arr[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
                        int32_t ctok_bi = (bi < DF_MAX_B) ? DF.carry_toks[bi] : -1;
                        for (int j = 0; j < nc; j++) {
                            float d_e = mv[j] - mv[0];
                            ent_sum += (d_e > -30.0f) ? expf(d_e) : 0.0f;
                            float md = mv[j] - bl[mi[j]];
                            if (md < -12.0f) md = -12.0f; else if (md > 12.0f) md = 12.0f;
                            mkd_arr[j] = md;
                            ua_arr[j] = (mi[j] == u_top0) ? 1.0f : 0.0f;
                            int32_t gtok_j = DF.head_ids ? DF.head_ids[mi[j]] : mi[j];
                            ch_arr[j] = (ctok_bi >= 0 && gtok_j == ctok_bi) ? 1.0f : 0.0f;
                        }
                        float loc_ent = (ent_sum > 1.0f) ? logf(ent_sum) : 0.0f;
                        int par_side = (exp_n > 0) ? DF.last_tree_side[exp_n] : 0;
                        float par_cf = (exp_n > 0) ? DF.last_tree_cf[exp_n] : 1.0f;
                        float pk[4]; float sib_sum = 0.0f;
                        if (DF.tree_cal_on == 3 || DF.tree_cal_on == 4) {
                            // Track 2B LiteTree 10-feature candidate rescorer (parent-conditioned hidden + bigram + carry!)
                            // mode 3: full learned (w0_lt, ws_lt); mode 4: learned w0_lt + monotonic Boltzmann siblings!
                            float cf_c = (cf < 1e-4f) ? 1e-4f : ((cf > 0.9999f) ? 0.9999f : cf);
                            float lcf = logf(cf_c / (1.0f - cf_c));
                            const float *w0 = DF.tree_lt_w0, *ws = DF.tree_lt_ws;
                            float z0 = w0[0] + w0[1] * lcf + w0[2] * m01 + w0[3] * mkd_arr[0]
                                     + w0[4] * ua_arr[0] + w0[5] * loc_ent + w0[6] * ch_arr[0]
                                     + w0[7] * (float)bi + w0[8] * (float)par_side + w0[9] * par_cf;
                            if (z0 < -20.0f) z0 = -20.0f; else if (z0 > 20.0f) z0 = 20.0f;
                            float p0 = 1.0f / (1.0f + expf(-z0));
                            if (p0 > 0.99f) p0 = 0.99f;
                            pk[0] = p0;
                            if (DF.tree_cal_on == 4) {
                                float inv_tau = 1.0f / (DF.tree_tau > 0.05f ? DF.tree_tau : 1.0f);
                                for (int j = 1; j < nc; j++) {
                                    float d = (mv[j] - mv[0]) * inv_tau;
                                    if (d < -30.0f) d = -30.0f;
                                    pk[j] = p0 * expf(d);
                                    sib_sum += pk[j];
                                }
                                float sib_cap = (1.0f - p0) * 0.85f;
                                if (sib_sum > sib_cap && sib_sum > 1e-9f) {
                                    float sc = sib_cap / sib_sum;
                                    for (int j = 1; j < nc; j++) pk[j] *= sc;
                                }
                            } else {
                                for (int j = 1; j < nc; j++) {
                                    float gap = mv[j] - mv[0];
                                    if (gap < -12.0f) gap = -12.0f; else if (gap > 0.0f) gap = 0.0f;
                                    float zs = ws[0] + ws[1] * lcf + ws[2] * gap + ws[3] * mkd_arr[j]
                                             + ws[4] * ua_arr[j] + ws[5] * loc_ent + ws[6] * ch_arr[j]
                                             + ws[7] * (float)bi + ws[8] * (float)par_side + ws[9] * (float)j;
                                    if (zs < -20.0f) zs = -20.0f; else if (zs > 20.0f) zs = 20.0f;
                                    pk[j] = 1.0f / (1.0f + expf(-zs));
                                    sib_sum += pk[j];
                                }
                                float sib_cap = (1.0f - p0) * 0.90f;
                                if (sib_sum > sib_cap && sib_sum > 1e-9f) {
                                    float sc = sib_cap / sib_sum;
                                    for (int j = 1; j < nc; j++) pk[j] *= sc;
                                }
                            }
                        } else if (DF.tree_cal_on) {
                            // Acceptance-trained calibrated logistic conditional probability model
                            // tree_cal_on == 1: full (w0, ws); tree_cal_on == 2: monotonic calibrated p0 (w0) + monotonic Boltzmann siblings!
                            float cf_c = (cf < 1e-4f) ? 1e-4f : ((cf > 0.9999f) ? 0.9999f : cf);
                            float lcf = logf(cf_c / (1.0f - cf_c));
                            const float *w0 = DF.tree_cal_w0, *ws = DF.tree_cal_ws;
                            float z0 = w0[0] + w0[1] * lcf + w0[2] * m01 + w0[3] * (float)bi + w0[4] * (float)par_side + w0[5] * par_cf;
                            if (z0 < -20.0f) z0 = -20.0f; else if (z0 > 20.0f) z0 = 20.0f;
                            float p0 = 1.0f / (1.0f + expf(-z0));
                            if (p0 > 0.99f) p0 = 0.99f;
                            pk[0] = p0;
                            if (DF.tree_cal_on == 2) {
                                float inv_tau = 1.0f / (DF.tree_tau > 0.05f ? DF.tree_tau : 1.0f);
                                for (int j = 1; j < nc; j++) {
                                    float d = (mv[j] - mv[0]) * inv_tau;
                                    if (d < -30.0f) d = -30.0f;
                                    pk[j] = p0 * expf(d);
                                    sib_sum += pk[j];
                                }
                                float sib_cap = (1.0f - p0) * 0.85f;
                                if (sib_sum > sib_cap && sib_sum > 1e-9f) {
                                    float sc = sib_cap / sib_sum;
                                    for (int j = 1; j < nc; j++) pk[j] *= sc;
                                }
                            } else {
                                for (int j = 1; j < nc; j++) {
                                    float gap = mv[j] - mv[0];
                                    if (gap < -12.0f) gap = -12.0f; else if (gap > 0.0f) gap = 0.0f;
                                    float zs = ws[0] + ws[1] * lcf + ws[2] * gap + ws[3] * (float)bi + ws[4] * (float)par_side + ws[5] * (float)j;
                                    if (zs < -20.0f) zs = -20.0f; else if (zs > 20.0f) zs = 20.0f;
                                    pk[j] = 1.0f / (1.0f + expf(-zs));
                                    sib_sum += pk[j];
                                }
                                float sib_cap = (1.0f - p0) * 0.92f;
                                if (sib_sum > sib_cap && sib_sum > 1e-9f) {
                                    float sc = sib_cap / sib_sum;
                                    for (int j = 1; j < nc; j++) pk[j] *= sc;
                                }
                            }
                        } else {
                            float p0 = powf(cf > 1e-4f ? cf : 1e-4f, DF.tree_conf_pow);
                            if (p0 > 0.99f) p0 = 0.99f;
                            float inv_tau = 1.0f / (DF.tree_tau > 0.05f ? DF.tree_tau : 1.0f);
                            for (int j = 0; j < nc; j++) {
                                if (j == 0) {
                                    pk[0] = p0;
                                } else {
                                    float d = (mv[j] - mv[0]) * inv_tau;
                                    if (d < -30.0f) d = -30.0f;
                                    pk[j] = p0 * expf(d);
                                    sib_sum += pk[j];
                                }
                            }
                            float sib_cap = (1.0f - p0) * 0.85f;
                            if (sib_sum > sib_cap && sib_sum > 1e-9f) {
                                float sc = sib_cap / sib_sum;
                                for (int j = 1; j < nc; j++) pk[j] *= sc;
                            }
                        }
                        float par_p = DF.out_probs[exp_n];
                        for (int j = 0; j < nc && pq_n < 64; j++) {
                            int32_t gtok = DF.head_ids ? DF.head_ids[mi[j]] : mi[j];
                            float gap_j = (j == 0) ? 0.0f : (mv[j] - mv[0]);
                            pq[pq_n++] = (TreeCand){
                                gtok, exp_n, bi + 1, par_p * pk[j], cf, m01, gap_j, j,
                                (par_side || j > 0) ? 1 : 0, mkd_arr[j], ua_arr[j], loc_ent, ch_arr[j]
                            };
                        }
                    }
                }
                if (tid == 0) {
                    if (pq_n <= 0) {
                        // Safe deterministic fill if PQ exhausts before max_nodes (zero stale entries!)
                        while (DF.tree_n_nodes < max_nodes) {
                            int ni = DF.tree_n_nodes++;
                            DF.out_toks[ni]        = DF.out_toks[0];
                            DF.out_tree_parent[ni] = 0;
                            DF.out_tree_depth[ni]  = 1;
                            DF.out_probs[ni]       = 0.0f;
                            DF.out_tree_masks[ni]  = 1u | (1u << ni);
                            DF.last_tree_cf[ni]     = 0.0f;
                            DF.last_tree_m01[ni]    = 0.0f;
                            DF.last_tree_gap[ni]    = -12.0f;
                            DF.last_tree_rank[ni]   = 3;
                            DF.last_tree_side[ni]   = 1;
                            DF.last_tree_mkd[ni]    = 0.0f;
                            DF.last_tree_uagree[ni] = 0.0f;
                            DF.last_tree_ent[ni]    = 0.0f;
                            DF.last_tree_carry[ni]  = 0.0f;
                        }
                        DF.tree_exp_node = -1;
                    } else {
                        int best_j = 0;
                        for (int j = 1; j < pq_n; j++) if (pq[j].prob > pq[best_j].prob) best_j = j;
                        TreeCand c = pq[best_j];
                        pq[best_j] = pq[--pq_n];
                        int ni = DF.tree_n_nodes++;
                        DF.out_toks[ni]        = c.tok;
                        DF.out_tree_parent[ni] = c.parent;
                        DF.out_tree_depth[ni]  = c.depth;
                        DF.out_probs[ni]       = c.prob;
                        DF.out_tree_masks[ni]  = DF.out_tree_masks[c.parent] | (1u << ni);
                        DF.last_tree_cf[ni]     = c.cf;
                        DF.last_tree_m01[ni]    = c.m01;
                        DF.last_tree_gap[ni]    = c.gap;
                        DF.last_tree_rank[ni]   = c.rank;
                        DF.last_tree_side[ni]   = c.side;
                        DF.last_tree_mkd[ni]    = c.mkd;
                        DF.last_tree_uagree[ni] = c.uagree;
                        DF.last_tree_ent[ni]    = c.ent;
                        DF.last_tree_carry[ni]  = c.carry;
                        if (DF.tree_n_nodes < max_nodes && c.depth < n_draft && c.prob > 0.015f) {
                            DF.tree_exp_node = ni;
                            DF.tree_exp_bi   = c.depth;
                        } else {
                            DF.tree_exp_node = -1;
                        }
                    }
                }
                df_barrier(&ls);
            }
            if (tid == 0) DF.t_sel_ms = (now_s() - t3) * 1e3;
            return;
        }

        for (int bi = 0; bi < n_draft; bi++) {
            const float *bl = DF.dspark_logits + (size_t)bi * DF.head_N;
            if (DF.in_use_selector && DF.mk_w2_wq && DF.mk_w2_norm && DF.mk_w1_wq) {
                // Exact Cauchy-Schwarz Pruned Markov Head (zero-dequant SDOT!):
                int r0 = (int)(DF.head_N * S.w_pref[tid] + 0.5);
                int r1 = (int)(DF.head_N * S.w_pref[tid + 1] + 0.5);
                float ubv = -3.4e38f; int32_t ubi = r0;
                for (int r = r0; r < r1; r++) { if (bl[r] > ubv) { ubv = bl[r]; ubi = r; } }
                DF.mk_best_v[tid] = ubv; DF.mk_best_i[tid] = ubi;
                if (tid == 0) df_prep_mk_pe(DF.mk_prev_tok, DF.rank);
                df_barrier(&ls);
                if (tid == 0) {
                    float sv = -3.4e38f; int32_t si = 0;
                    for (int t = 0; t < nt; t++) {
                        int32_t cid = DF.mk_best_i[t];
                        float v = bl[cid] + df_dot_q8_q8(DF.mk_pe_q8, DF.mk_pe_sc, DF.mk_w2_wq, DF.mk_w2_ws, cid, DF.rank);
                        if (v > sv) { sv = v; si = cid; }
                    }
                    DF.mk_seed_val = sv;
                    DF.mk_seed_id  = si;
                }
                df_barrier(&ls);
                df_dspark_markov_argmax_pruned(tid, bl, DF.head_N, DF.rank, DF.mk_pe_norm, DF.mk_seed_val, DF.mk_seed_id);
                df_barrier(&ls);
            } else if (DF.in_use_selector && DF.mk_w2_w && DF.mk_w1_wq) {
                if (tid == 0) {
                    df_dequant_q8_row(DF.mk_w1_wq, DF.mk_w1_ws, DF.mk_prev_tok, DF.rank, 1.0f, DF.mk_pe);
                }
                df_barrier(&ls);
                df_quant_x_parallel(DF.mk_pe, 1, DF.rank, DF.mk_fmt, tid, nt);
                df_barrier(&ls);
                if (DF.mk_fmt == 1) df_dspark_markov_argmax_q4_g128(tid, bl, DF.head_N, DF.rank);
                else                df_dspark_markov_argmax_q8(tid, bl, DF.head_N, DF.rank);
                df_barrier(&ls);
            } else {
                // Unary argmax fallback (without Markov bias)
                int r0 = (int)(DF.head_N * S.w_pref[tid] + 0.5);
                int r1 = (int)(DF.head_N * S.w_pref[tid + 1] + 0.5);
                float bv = -3.4e38f; int32_t bid = 0;
                for (int r = r0; r < r1; r++) { if (bl[r] > bv) { bv = bl[r]; bid = r; } }
                DF.mk_best_v[tid] = bv; DF.mk_best_i[tid] = bid;
                df_barrier(&ls);
            }
            if (tid == 0) {
                float bv = -3.4e38f; int32_t did = 0;
                for (int t = 0; t < nt; t++) {
                    if (DF.mk_best_v[t] > bv) { bv = DF.mk_best_v[t]; did = DF.mk_best_i[t]; }
                }
                int32_t tid_out = DF.head_ids ? DF.head_ids[did] : did;
                DF.out_toks[bi] = tid_out;
                if (DF.out_unary) DF.out_unary[bi] = tid_out;
                if (DF.out_probs) {
                    DF.out_probs[bi] = df_dspark_conf(bi, DF.mk_prev_tok);
                }
                DF.mk_prev_tok = tid_out;
            }
            df_barrier(&ls);
        }
        if (tid == 0) DF.t_sel_ms = (now_s() - t3) * 1e3;
        return;
    }

    // -----------------------------------------------------------------
    // STAGE 3: Draft LM Head Top-16 on n_draft rows (1-tier or 2-tier Hot->Selective Cold!)
    // -----------------------------------------------------------------
    df_quant_x_parallel(DF.h_buf, n_draft, H, DF.head_fmt, tid, nt);
    df_barrier(&ls);

    int topk = (DF.in_use_selector && DF.has_selector) ? DF.topk : 1;
    int use_2tier = (DF.head_fmt == 1 && DF.head_hot_N > 0 && DF.head_hot_N < DF.head_N);
    if (use_2tier) {
        // Tier 1: Hot band [0 .. head_hot_N) across all n_draft rows (~1.7 ms!)
        df_head_topk_q4_g128_range(tid, 0, DF.head_hot_N / 4, n_draft, H, topk);
        df_barrier(&ls);

        if (tid == 0) {
            DF.n_cold = 0;
            for (int i = 0; i < n_draft; i++) {
                float *mv = DF.tier1_v[i]; int32_t *mi = DF.tier1_i[i];
                for (int k = 0; k < topk; k++) { mv[k] = -3.4e38f; mi[k] = -1; }
                for (int t = 0; t < nt; t++) {
                    for (int k = 0; k < topk; k++) {
                        if (DF.w_topi[t][i][k] >= 0) topk_maybe_insert(mv, mi, topk, DF.w_topv[t][i][k], DF.w_topi[t][i][k]);
                    }
                }
                float sm = 0.0f;
                for (int k = 0; k < topk && mi[k] >= 0; k++) sm += expf(mv[k] - mv[0]);
                float p1 = (sm > 0.0f) ? (1.0f / sm) : 1.0f;
                DF.tier2_rows_total++;
                if (p1 < DF.tier2_thresh) {
                    memcpy(DF.h2_buf + (size_t)DF.n_cold * H, DF.h_buf + (size_t)i * H, (size_t)H * 4);
                    DF.cold_map[DF.n_cold++] = i;
                    DF.tier2_rows_scanned++;
                }
            }
        }
        df_barrier(&ls);

        if (DF.n_cold > 0) {
            // Tier 2: Scan Cold tail ONLY for the DF.n_cold uncertain rows (usually 0..2 -> m1 76.5 GB/s!)
            df_quant_x_parallel(DF.h2_buf, DF.n_cold, H, DF.head_fmt, tid, nt);
            df_barrier(&ls);
            df_head_topk_q4_g128_range(tid, DF.head_hot_N / 4, DF.head_N / 4, DF.n_cold, H, topk);
            df_barrier(&ls);
            if (tid == 0) {
                for (int ci = 0; ci < DF.n_cold; ci++) {
                    int row = DF.cold_map[ci];
                    for (int t = 0; t < nt; t++) {
                        for (int k = 0; k < topk; k++) {
                            if (DF.w_topi[t][ci][k] >= 0) topk_maybe_insert(DF.tier1_v[row], DF.tier1_i[row], topk, DF.w_topv[t][ci][k], DF.w_topi[t][ci][k]);
                        }
                    }
                }
            }
            df_barrier(&ls);
        }
    } else {
        if (DF.head_fmt == 1)      df_head_topk_q4_g128_range(tid, 0, DF.head_N / 4, n_draft, H, topk);
        else if (DF.head_fmt == 2) df_head_topk_q4_g32(tid, n_draft, H, topk);
        else                       df_head_topk_q8(tid, n_draft, H, topk);
        df_barrier(&ls);
    }

    double t3 = (tid == 0) ? now_s() : 0.0;
    if (tid == 0) DF.t_head_ms = (t3 - t2) * 1e3;

    // -----------------------------------------------------------------
    // STAGE 4: CandidateSelector (merge top-16 + bilinear greedy path)
    // -----------------------------------------------------------------
    if (DF.in_use_selector && DF.has_selector) {
        // Project DF.h_buf [n_draft, H] -> DF.proj_h [n_draft, rank] using Q8_i8mm4 sel_hid_w
        if (DF.head_fmt != 0 || use_2tier) {
            df_quant_x_parallel(DF.h_buf, n_draft, H, 0, tid, nt);
            df_barrier(&ls);
        }
        df_gemm_run(DF.sel_hid_w, 0, DF.rank, H, n_draft, DF.proj_h, tid);
        df_barrier(&ls);
    }

    if (tid == 0) {
        int32_t prev_tok = DF.in_anchor_tok;
        float pred_v[DF_MAX_RANK] __attribute__((aligned(16)));
        float succ_v[DF_MAX_RANK] __attribute__((aligned(16)));
        float ctx_v[DF_MAX_RANK]  __attribute__((aligned(16)));

        for (int i = 0; i < n_draft; i++) {
            float   mv_local[DF_MAX_TOPK];
            int32_t mi_local[DF_MAX_TOPK];
            float *mv = use_2tier ? DF.tier1_v[i] : mv_local;
            int32_t *mi = use_2tier ? DF.tier1_i[i] : mi_local;
            if (!use_2tier) {
                for (int k = 0; k < topk; k++) { mv[k] = -3.4e38f; mi[k] = -1; }
                for (int t = 0; t < nt; t++) {
                    for (int k = 0; k < topk; k++) {
                        if (DF.w_topi[t][i][k] >= 0) topk_maybe_insert(mv, mi, topk, DF.w_topv[t][i][k], DF.w_topi[t][i][k]);
                    }
                }
            }
            if (DF.out_unary) DF.out_unary[i] = mi[0];

            if (!DF.in_use_selector || !DF.has_selector) {
                DF.out_toks[i] = mi[0];
                if (DF.out_probs) {
                    float sm = 0.0f;
                    for (int k = 0; k < topk && mi[k] >= 0; k++) sm += expf(mv[k] - mv[0]);
                    DF.out_probs[i] = (sm > 0.0f) ? (1.0f / sm) : 1.0f;
                }
                prev_tok = mi[0];
                continue;
            }

            df_dequant_q8_row(DF.sel_pred_wq, DF.sel_pred_ws, prev_tok, DF.rank, 1.0f, pred_v);
            const float *ph = DF.proj_h + (size_t)i * DF.rank;
            for (int j = 0; j < DF.rank; j += 4) {
                vst1q_f32(ctx_v + j, vmulq_f32(vld1q_f32(pred_v + j), vld1q_f32(ph + j)));
            }
            float scs[DF_MAX_TOPK];
            float best_sc = -3.4e38f;
            int32_t best_id = mi[0];
            int n_cand = 0;
            for (int k = 0; k < topk; k++) {
                int32_t cid = mi[k];
                if (cid < 0) break;
                df_dequant_q8_row(DF.sel_succ_wq, DF.sel_succ_ws, cid, DF.rank, 1.0f, succ_v);
                float32x4_t acc = vdupq_n_f32(0);
                for (int j = 0; j < DF.rank; j += 4) {
                    acc = vfmaq_f32(acc, vld1q_f32(ctx_v + j), vld1q_f32(succ_v + j));
                }
                float sc = mv[k] + vaddvq_f32(acc);
                scs[n_cand++] = sc;
                if (sc > best_sc) { best_sc = sc; best_id = cid; }
            }
            if (DF.out_probs) {
                float sm = 0.0f;
                for (int k = 0; k < n_cand; k++) sm += expf(scs[k] - best_sc);
                DF.out_probs[i] = (sm > 0.0f) ? (1.0f / sm) : 1.0f;
            }
            DF.out_toks[i] = best_id;
            prev_tok = best_id;
        }
        DF.t_sel_ms = (now_s() - t3) * 1e3;
    }
}

// =========================================================================
// Public C API for DFlash2
// =========================================================================
uint32_t tripi_cix_abi_version(void) {
    return 0x00010001u; /* Major 1 (compatible with TRIPI_BACKEND_BIND_ABI_VERSION), Minor 1 (DFlash2 B=16) */
}

int tripi_dflash2_max_block_size(void) {
    return DF_MAX_B;
}

static int df_validate_common_dims(
    int nl, int H, int FF, int NH, int NKV, int HD, int B, int eff_n_aux,
    int tmax, int mask_id, int body_fmt, int head_fmt, int head_N,
    const int32_t *is_swa, const uint8_t *fc_w, const float *enc_norm,
    const float *out_norm, const uint8_t *head_w,
    const int8_t *emb_wq, const uint16_t *emb_ws, const TriPiDFlash2Layer *layers
) {
    if (!is_swa || !fc_w || !enc_norm || !out_norm || !head_w || !emb_wq || !emb_ws || !layers) return -1;
    if (nl <= 0 || nl > DF_MAX_NL || B <= 0 || B > DF_MAX_B || tmax <= 0 || mask_id < 0) return -1;
    if (body_fmt < 0 || body_fmt > 2 || head_fmt < 0 || head_fmt > 2) return -1;
    if (H <= 0 || H > DF_MAX_H || FF <= 0 || FF > DF_MAX_FF) return -1;
    if (NH <= 0 || NKV <= 0 || (NH % NKV) != 0 || HD <= 0 || (HD % 8) != 0 || HD > DF_MAX_H) return -1;
    if (eff_n_aux <= 0 || eff_n_aux > 16) return -1;
    if ((size_t)eff_n_aux * (size_t)H > (size_t)DF_MAX_K) return -1;
    if ((size_t)NH * (size_t)HD > (size_t)DF_MAX_K || FF > DF_MAX_K) return -1;
    const int b_align = (body_fmt == 1) ? 256 : 64;
    const int h_align = (head_fmt == 1) ? 256 : 64;
    if ((H % b_align) != 0 || (((size_t)eff_n_aux * (size_t)H) % (size_t)b_align) != 0 ||
        (FF % b_align) != 0 || (((size_t)NH * (size_t)HD) % (size_t)b_align) != 0) return -1;
    if ((H % h_align) != 0 || head_N <= 0 || (head_N % 4) != 0) return -1;
    if (((NH * HD + 2 * NKV * HD) % 4) != 0) return -1;
    return 0;
}

int tripi_dflash2_init_ex(
    int nl, int H, int FF, int NH, int NKV, int HD, int B, int conv_g,
    int n_aux, int swa_causal,
    int rank, int topk, int W_swa, int tmax, int mask_id, float eps, float rope_theta,
    float emb_scale, int body_fmt, int head_fmt, int head_N, const int32_t *head_ids,
    const int32_t *is_swa,
    const uint8_t *fc_w, const float *enc_norm, const float *out_norm,
    const uint8_t *head_w, const uint8_t *sel_hid_w,
    const int8_t *emb_wq, const uint16_t *emb_ws,
    const int8_t *sel_pred_wq, const uint16_t *sel_pred_ws,
    const int8_t *sel_succ_wq, const uint16_t *sel_succ_ws,
    const TriPiDFlash2Layer *layers
) {
    const int eff_n_aux = (n_aux > 0 ? n_aux : 4);
    const int has_sel = (sel_hid_w && sel_pred_wq && sel_pred_ws && sel_succ_wq && sel_succ_ws) ? 1 : 0;
    if (df_validate_common_dims(nl, H, FF, NH, NKV, HD, B, eff_n_aux, tmax, mask_id,
                                body_fmt, head_fmt, head_N, is_swa, fc_w, enc_norm,
                                out_norm, head_w, emb_wq, emb_ws, layers) != 0) return -1;
    if (conv_g <= 0 || (H % conv_g) != 0) return -1;
    if (topk <= 0 || topk > DF_MAX_TOPK) return -1;
    if (has_sel && (rank <= 0 || rank > DF_MAX_RANK || (rank % 4) != 0)) return -1;
    if (!has_sel && (rank < 0 || rank > DF_MAX_RANK)) return -1;
    if (!S.pool_ready && tripi_init_pool(7, NULL) != 0) return -1;
    if (DF.active) tripi_dflash2_free();
    memset(&DF, 0, sizeof(DF));
    DF.active = 1;
    DF.is_dspark = 0; DF.n_aux = eff_n_aux; DF.swa_causal = swa_causal; DF.sample_from_anchor = 0;
    DF.nl = nl; DF.H = H; DF.FF = FF; DF.NH = NH; DF.NKV = NKV; DF.HD = HD;
    DF.B = B; DF.conv_g = conv_g; DF.rank = rank; DF.topk = topk;
    DF.W_swa = W_swa; DF.tmax = tmax; DF.mask_id = mask_id;
    DF.eps = eps; DF.emb_scale = emb_scale;
    DF.body_fmt = body_fmt; DF.head_fmt = head_fmt; DF.head_N = head_N;
    DF.cur_slot = 0;
    DF.slot_alloc[0] = 1;
    DF.slot_ctx_len[0] = 0;

    int oom = 0;
    if (head_ids) {
        DF.head_ids = alloc_copy64(head_ids, (size_t)head_N * 4);
        if (!DF.head_ids) oom = 1;
    }

    size_t r4_H  = df_row_bytes_for_4(H,  body_fmt);
    size_t r4_aux = df_row_bytes_for_4(DF.n_aux * H, body_fmt);
    size_t r4_FF = df_row_bytes_for_4(FF, body_fmt);
    size_t r4_hH = df_row_bytes_for_4(H,  head_fmt);

    DF.fc_w      = alloc_copy64(fc_w, (size_t)(H / 4) * r4_aux);
    DF.enc_norm  = alloc_copy64(enc_norm, (size_t)H * 4);
    DF.out_norm  = alloc_copy64(out_norm, (size_t)H * 4);
    DF.head_w    = alloc_copy64(head_w, (size_t)(head_N / 4) * r4_hH);
    if (!DF.fc_w || !DF.enc_norm || !DF.out_norm || !DF.head_w) oom = 1;
    if (has_sel) {
        DF.sel_hid_w = alloc_copy64(sel_hid_w, (size_t)(rank / 4) * df_row_bytes_for_4(H, 0));
        if (!DF.sel_hid_w) oom = 1;
    }

    DF.emb_wq = emb_wq; DF.emb_ws = emb_ws;
    df_dequant_q8_row(emb_wq, emb_ws, mask_id, H, emb_scale, DF.emb_mask);

    DF.has_selector = has_sel;
    DF.sel_pred_wq = sel_pred_wq; DF.sel_pred_ws = sel_pred_ws;
    DF.sel_succ_wq = sel_succ_wq; DF.sel_succ_ws = sel_succ_ws;

    int qkv_dim = NH * HD + 2 * NKV * HD;
    int conv_out = 4 * (H / conv_g);
    for (int l = 0; l < nl && !oom; l++) {
        DF.is_swa[l] = is_swa[l];
        DF.L[l].attn_norm      = alloc_copy64(layers[l].attn_norm,      (size_t)H * 4);
        DF.L[l].ffn_norm       = alloc_copy64(layers[l].ffn_norm,       (size_t)H * 4);
        DF.L[l].q_norm         = alloc_copy64(layers[l].q_norm,         (size_t)HD * 4);
        DF.L[l].k_norm         = alloc_copy64(layers[l].k_norm,         (size_t)HD * 4);
        DF.L[l].attn_conv_base = alloc_copy64(layers[l].attn_conv_base, (size_t)4 * H * 4);
        DF.L[l].ffn_conv_base  = alloc_copy64(layers[l].ffn_conv_base,  (size_t)4 * H * 4);
        DF.L[l].attn_conv_w    = alloc_copy64(layers[l].attn_conv_w,    (size_t)(conv_out / 4) * r4_H);
        DF.L[l].ffn_conv_w     = alloc_copy64(layers[l].ffn_conv_w,     (size_t)(conv_out / 4) * r4_H);
        DF.L[l].qkv_w          = alloc_copy64(layers[l].qkv_w,          (size_t)(qkv_dim / 4) * r4_H);
        DF.L[l].o_w            = alloc_copy64(layers[l].o_w,            (size_t)(H / 4) * df_row_bytes_for_4(NH * HD, body_fmt));
        DF.L[l].gu_w           = alloc_copy64(layers[l].gu_w,           (size_t)((2 * FF) / 4) * r4_H);
        DF.L[l].dn_w           = alloc_copy64(layers[l].dn_w,           (size_t)(H / 4) * r4_FF);

        DF.k_cache[l] = aligned_alloc(64, ((size_t)(tmax + B + 16) * NKV * HD * 2 + 63) & ~63ULL);
        DF.v_cache[l] = aligned_alloc(64, ((size_t)(tmax + B + 16) * NKV * HD * 2 + 63) & ~63ULL);
        DF.slot_k_cache[0][l] = DF.k_cache[l];
        DF.slot_v_cache[0][l] = DF.v_cache[l];
        if (!DF.L[l].attn_norm || !DF.L[l].ffn_norm || !DF.L[l].q_norm || !DF.L[l].k_norm ||
            !DF.L[l].attn_conv_base || !DF.L[l].ffn_conv_base ||
            !DF.L[l].attn_conv_w || !DF.L[l].ffn_conv_w ||
            !DF.L[l].qkv_w || !DF.L[l].o_w || !DF.L[l].gu_w || !DF.L[l].dn_w ||
            !DF.k_cache[l] || !DF.v_cache[l]) {
            oom = 1;
        }
    }

    // Precompute RoPE cos/sin [tmax + B + 16, HD]
    int n_pos = tmax + B + 16;
    DF.rope_cos = oom ? NULL : aligned_alloc(64, ((size_t)n_pos * HD * 4 + 63) & ~63ULL);
    DF.rope_sin = oom ? NULL : aligned_alloc(64, ((size_t)n_pos * HD * 4 + 63) & ~63ULL);
    if (!DF.rope_cos || !DF.rope_sin) {
        oom = 1;
    } else {
        int half = HD / 2;
        for (int p = 0; p < n_pos; p++) {
            for (int j = 0; j < half; j++) {
                double inv = 1.0 / pow((double)rope_theta, (double)(2 * j) / (double)HD);
                double ang = (double)p * inv;
                float c = (float)cos(ang), s = (float)sin(ang);
                DF.rope_cos[(size_t)p * HD + j] = c;
                DF.rope_cos[(size_t)p * HD + half + j] = c;
                DF.rope_sin[(size_t)p * HD + j] = s;
                DF.rope_sin[(size_t)p * HD + half + j] = s;
            }
        }
    }

    if (!oom) {
        DF.x_buf    = aligned_alloc(64, ((size_t)B * H * 4 + 63) & ~63ULL);
        DF.h_buf    = aligned_alloc(64, ((size_t)B * H * 4 + 63) & ~63ULL);
        DF.h2_buf   = aligned_alloc(64, ((size_t)B * H * 4 + 63) & ~63ULL);
        DF.conv_k   = aligned_alloc(64, ((size_t)B * conv_out * 4 + 63) & ~63ULL);
        DF.qkv_buf  = aligned_alloc(64, ((size_t)B * qkv_dim * 4 + 63) & ~63ULL);
        DF.attn_buf = aligned_alloc(64, ((size_t)B * NH * HD * 4 + 63) & ~63ULL);
        DF.gu_buf   = aligned_alloc(64, ((size_t)B * 2 * FF * 4 + 63) & ~63ULL);
        DF.act_buf  = aligned_alloc(64, ((size_t)B * FF * 4 + 63) & ~63ULL);
        DF.fc_buf   = aligned_alloc(64, ((size_t)B * H * 4 + 63) & ~63ULL);
        DF.kv_tmp   = aligned_alloc(64, ((size_t)B * 2 * NKV * HD * 4 + 63) & ~63ULL);
        DF.proj_h   = aligned_alloc(64, ((size_t)B * (rank > 0 ? rank : 1) * 4 + 63) & ~63ULL);
        DF.attn_scores_stride = tmax + B + 32;
        DF.attn_scores = aligned_alloc(64, ((size_t)MAX_THREADS * 3 * DF.attn_scores_stride * 4 + 63) & ~63ULL);

        int max_k = DF.n_aux * H;
        if (FF > max_k) max_k = FF;
        if (NH * HD > max_k) max_k = NH * HD;
        int max_nb = max_k / 32;
        int max_mpairs = ((B + 7) / 8) * 4;
        if (max_mpairs < 4) max_mpairs = 4;
        DF.xq_i8mm  = aligned_alloc(64, (size_t)max_mpairs * max_nb * 64);
        DF.xs_vec   = aligned_alloc(64, (size_t)max_mpairs * max_nb * 16);
        DF.xs_us    = aligned_alloc(64, (size_t)max_mpairs * max_nb * 16);
        DF.xsum_us  = aligned_alloc(64, (size_t)max_mpairs * max_nb * 16);
        if (!DF.x_buf || !DF.h_buf || !DF.h2_buf || !DF.conv_k || !DF.qkv_buf ||
            !DF.attn_buf || !DF.gu_buf || !DF.act_buf || !DF.fc_buf || !DF.kv_tmp ||
            !DF.proj_h || !DF.attn_scores ||
            !DF.xq_i8mm || !DF.xs_vec || !DF.xs_us || !DF.xsum_us) {
            oom = 1;
        } else {
            memset(DF.xq_i8mm, 0, (size_t)max_mpairs * max_nb * 64);
            memset(DF.xs_vec,  0, (size_t)max_mpairs * max_nb * 16);
            memset(DF.xs_us,   0, (size_t)max_mpairs * max_nb * 16);
            memset(DF.xsum_us, 0, (size_t)max_mpairs * max_nb * 16);
        }
    }
    if (oom) {
        tripi_dflash2_free();
        return -1;
    }
    return 0;
}

int tripi_dflash2_init(
    int nl, int H, int FF, int NH, int NKV, int HD, int B, int conv_g,
    int rank, int topk, int W_swa, int tmax, int mask_id, float eps, float rope_theta,
    float emb_scale, int body_fmt, int head_fmt, int head_N, const int32_t *head_ids,
    const int32_t *is_swa,
    const uint8_t *fc_w, const float *enc_norm, const float *out_norm,
    const uint8_t *head_w, const uint8_t *sel_hid_w,
    const int8_t *emb_wq, const uint16_t *emb_ws,
    const int8_t *sel_pred_wq, const uint16_t *sel_pred_ws,
    const int8_t *sel_succ_wq, const uint16_t *sel_succ_ws,
    const TriPiDFlash2Layer *layers
) {
    return tripi_dflash2_init_ex(
        nl, H, FF, NH, NKV, HD, B, conv_g, 4, 0,
        rank, topk, W_swa, tmax, mask_id, eps, rope_theta,
        emb_scale, body_fmt, head_fmt, head_N, head_ids, is_swa,
        fc_w, enc_norm, out_norm, head_w, sel_hid_w,
        emb_wq, emb_ws, sel_pred_wq, sel_pred_ws, sel_succ_wq, sel_succ_ws, layers
    );
}

int tripi_dspark_init(
    int nl, int H, int FF, int NH, int NKV, int HD, int B, int n_aux,
    int rank, int W_swa, int tmax, int mask_id, int swa_causal, int sample_from_anchor,
    float eps, float rope_theta, float emb_scale,
    int body_fmt, int head_fmt, int mk_fmt, int head_N, const int32_t *d2t,
    const int32_t *is_swa,
    const uint8_t *fc_w, const float *enc_norm, const float *out_norm,
    const uint8_t *head_w,
    const int8_t *emb_wq, const uint16_t *emb_ws,
    const int8_t *mk_w1_wq, const uint16_t *mk_w1_ws,
    const uint8_t *mk_w2_w,
    const int8_t *mk_w2_wq, const uint16_t *mk_w2_ws,
    const float *conf_w, float conf_b,
    const TriPiDFlash2Layer *layers
) {
    if (df_validate_common_dims(nl, H, FF, NH, NKV, HD, B, n_aux, tmax, mask_id,
                                body_fmt, head_fmt, head_N, is_swa, fc_w, enc_norm,
                                out_norm, head_w, emb_wq, emb_ws, layers) != 0) return -1;
    if (rank < 0 || rank > DF_MAX_RANK || (rank > 0 && (rank % 4) != 0)) return -1;
    if (!S.pool_ready && tripi_init_pool(7, NULL) != 0) return -1;
    if (DF.active) tripi_dflash2_free();
    memset(&DF, 0, sizeof(DF));
    DF.active = 1;
    DF.is_dspark = 1; DF.n_aux = n_aux; DF.swa_causal = swa_causal; DF.sample_from_anchor = sample_from_anchor;
    DF.nl = nl; DF.H = H; DF.FF = FF; DF.NH = NH; DF.NKV = NKV; DF.HD = HD;
    DF.B = B; DF.conv_g = 16; DF.rank = rank; DF.topk = 1;
    DF.W_swa = W_swa; DF.tmax = tmax; DF.mask_id = mask_id;
    DF.eps = eps; DF.emb_scale = emb_scale;
    DF.body_fmt = body_fmt; DF.head_fmt = head_fmt; DF.mk_fmt = mk_fmt; DF.head_N = head_N;
    DF.cur_slot = 0;
    DF.slot_alloc[0] = 1;
    DF.slot_ctx_len[0] = 0;
    {
        const char *tc_env = getenv("TRIPI_TREE_CAL");
        DF.tree_cal_on = tc_env ? atoi(tc_env) : 4;
        const float def_w0[6] = { -0.45f, 0.72f, 0.25f, 0.0f, -0.10f, 0.0f };
        const float def_lt_w0[10] = { -0.10859f, 0.68371f, 0.31672f, -0.02253f, 0.05695f, -0.58301f, 0.27507f, 0.00739f, -0.04222f, -0.18076f };
        const float def_lt_ws[10] = { -2.14743f, 0.53366f, 0.55553f, 0.13417f, 0.02825f, -0.04470f, 0.05854f, -0.00247f, 0.0f, 0.20248f };
        for (int i = 0; i < 6; i++) { DF.tree_cal_w0[i] = def_w0[i]; DF.tree_cal_ws[i] = 0.0f; }
        for (int i = 0; i < 10; i++) { DF.tree_lt_w0[i] = def_lt_w0[i]; DF.tree_lt_ws[i] = def_lt_ws[i]; }
        for (int i = 0; i < DF_MAX_B; i++) DF.carry_toks[i] = -1;
        const char *ca_env = getenv("TRIPI_CARRY_ALPHA");
        DF.carry_alpha = ca_env ? (float)atof(ca_env) : 0.30f;
    }
    int oom = 0;
    if (d2t) {
        DF.head_ids = alloc_copy64(d2t, (size_t)head_N * 4);
        if (!DF.head_ids) oom = 1;
    }

    size_t r4_H    = df_row_bytes_for_4(H, body_fmt);
    size_t r4_aux  = df_row_bytes_for_4(n_aux * H, body_fmt);
    size_t r4_FF   = df_row_bytes_for_4(FF, body_fmt);
    size_t r4_hH   = df_row_bytes_for_4(H, head_fmt);

    DF.fc_w     = alloc_copy64(fc_w, (size_t)(H / 4) * r4_aux);
    DF.enc_norm = alloc_copy64(enc_norm, (size_t)H * 4);
    DF.out_norm = alloc_copy64(out_norm, (size_t)H * 4);
    DF.head_w   = alloc_copy64(head_w, (size_t)(head_N / 4) * r4_hH);
    if (!DF.fc_w || !DF.enc_norm || !DF.out_norm || !DF.head_w) oom = 1;

    DF.emb_wq = emb_wq; DF.emb_ws = emb_ws;
    df_dequant_q8_row(emb_wq, emb_ws, mask_id, H, emb_scale, DF.emb_mask);

    DF.mk_w1_wq = mk_w1_wq; DF.mk_w1_ws = mk_w1_ws;
    if (!oom && mk_w2_w && rank > 0) {
        DF.mk_w2_w = alloc_copy64(mk_w2_w, (size_t)(head_N / 4) * df_row_bytes_for_4(rank, mk_fmt));
        if (!DF.mk_w2_w) oom = 1;
    }
    if (!oom && mk_w2_wq && mk_w2_ws && rank > 0) {
        DF.mk_w2_wq = mk_w2_wq; DF.mk_w2_ws = mk_w2_ws;
        DF.mk_w2_norm = aligned_alloc(64, ((size_t)head_N * 4 + 63) & ~63ULL);
        DF.mk_n_blk = head_N / 64;
        DF.mk_w2_blk_max_norm = aligned_alloc(64, ((size_t)(DF.mk_n_blk > 0 ? DF.mk_n_blk : 1) * 4 + 63) & ~63ULL);
        if (!DF.mk_w2_norm || !DF.mk_w2_blk_max_norm) {
            oom = 1;
        } else {
            float tmp[DF_MAX_RANK] __attribute__((aligned(16)));
            for (int r = 0; r < head_N; r++) {
                df_dequant_q8_row(mk_w2_wq, mk_w2_ws, r, rank, 1.0f, tmp);
                float32x4_t n2 = vdupq_n_f32(0.0f);
                for (int j = 0; j < rank; j += 4) { float32x4_t v = vld1q_f32(tmp + j); n2 = vfmaq_f32(n2, v, v); }
                DF.mk_w2_norm[r] = sqrtf(vaddvq_f32(n2));
            }
            for (int blk = 0; blk < DF.mk_n_blk; blk++) {
                float bmax = 0.0f;
                for (int k = 0; k < 64; k++) {
                    float v = DF.mk_w2_norm[blk * 64 + k];
                    if (v > bmax) bmax = v;
                }
                DF.mk_w2_blk_max_norm[blk] = bmax;
            }
        }
    }
    if (!oom && conf_w) {
        DF.conf_w = alloc_copy64(conf_w, (size_t)(H + rank) * 4);
        DF.conf_b = conf_b;
        if (!DF.conf_w) oom = 1;
    }

    int qkv_dim = NH * HD + 2 * NKV * HD;
    for (int l = 0; l < nl && !oom; l++) {
        DF.is_swa[l] = is_swa[l];
        DF.L[l].attn_norm = alloc_copy64(layers[l].attn_norm, (size_t)H * 4);
        DF.L[l].ffn_norm  = alloc_copy64(layers[l].ffn_norm,  (size_t)H * 4);
        DF.L[l].q_norm    = alloc_copy64(layers[l].q_norm,    (size_t)HD * 4);
        DF.L[l].k_norm    = alloc_copy64(layers[l].k_norm,    (size_t)HD * 4);
        DF.L[l].qkv_w     = alloc_copy64(layers[l].qkv_w,     (size_t)(qkv_dim / 4) * r4_H);
        DF.L[l].o_w       = alloc_copy64(layers[l].o_w,       (size_t)(H / 4) * df_row_bytes_for_4(NH * HD, body_fmt));
        DF.L[l].gu_w      = alloc_copy64(layers[l].gu_w,      (size_t)((2 * FF) / 4) * r4_H);
        DF.L[l].dn_w      = alloc_copy64(layers[l].dn_w,      (size_t)(H / 4) * r4_FF);

        DF.k_cache[l] = aligned_alloc(64, ((size_t)(tmax + B + 16) * NKV * HD * 2 + 63) & ~63ULL);
        DF.v_cache[l] = aligned_alloc(64, ((size_t)(tmax + B + 16) * NKV * HD * 2 + 63) & ~63ULL);
        DF.slot_k_cache[0][l] = DF.k_cache[l];
        DF.slot_v_cache[0][l] = DF.v_cache[l];
        if (!DF.L[l].attn_norm || !DF.L[l].ffn_norm || !DF.L[l].q_norm || !DF.L[l].k_norm ||
            !DF.L[l].qkv_w || !DF.L[l].o_w || !DF.L[l].gu_w || !DF.L[l].dn_w ||
            !DF.k_cache[l] || !DF.v_cache[l]) {
            oom = 1;
        }
    }

    int n_pos = tmax + B + 16;
    DF.rope_cos = oom ? NULL : aligned_alloc(64, ((size_t)n_pos * HD * 4 + 63) & ~63ULL);
    DF.rope_sin = oom ? NULL : aligned_alloc(64, ((size_t)n_pos * HD * 4 + 63) & ~63ULL);
    if (!DF.rope_cos || !DF.rope_sin) {
        oom = 1;
    } else {
        int half = HD / 2;
        for (int p = 0; p < n_pos; p++) {
            for (int j = 0; j < half; j++) {
                double inv = 1.0 / pow((double)rope_theta, (double)(2 * j) / (double)HD);
                double ang = (double)p * inv;
                float c = (float)cos(ang), s = (float)sin(ang);
                DF.rope_cos[(size_t)p * HD + j] = c;
                DF.rope_cos[(size_t)p * HD + half + j] = c;
                DF.rope_sin[(size_t)p * HD + j] = s;
                DF.rope_sin[(size_t)p * HD + half + j] = s;
            }
        }
    }

    if (!oom) {
        DF.x_buf         = aligned_alloc(64, ((size_t)B * H * 4 + 63) & ~63ULL);
        DF.h_buf         = aligned_alloc(64, ((size_t)B * H * 4 + 63) & ~63ULL);
        DF.h2_buf        = aligned_alloc(64, ((size_t)B * H * 4 + 63) & ~63ULL);
        DF.qkv_buf       = aligned_alloc(64, ((size_t)B * qkv_dim * 4 + 63) & ~63ULL);
        DF.attn_buf      = aligned_alloc(64, ((size_t)B * NH * HD * 4 + 63) & ~63ULL);
        DF.gu_buf        = aligned_alloc(64, ((size_t)B * 2 * FF * 4 + 63) & ~63ULL);
        DF.act_buf       = aligned_alloc(64, ((size_t)B * FF * 4 + 63) & ~63ULL);
        DF.fc_buf        = aligned_alloc(64, ((size_t)B * H * 4 + 63) & ~63ULL);
        DF.kv_tmp        = aligned_alloc(64, ((size_t)B * 2 * NKV * HD * 4 + 63) & ~63ULL);
        DF.dspark_logits = aligned_alloc(64, ((size_t)B * head_N * 4 + 63) & ~63ULL);
        DF.dspark_blk_max_bl = aligned_alloc(64, ((size_t)B * (DF.mk_n_blk > 0 ? DF.mk_n_blk : 1) * 4 + 63) & ~63ULL);
        DF.attn_scores_stride = tmax + B + 32;
        DF.attn_scores = aligned_alloc(64, ((size_t)MAX_THREADS * 3 * DF.attn_scores_stride * 4 + 63) & ~63ULL);

        int max_k = n_aux * H;
        if (FF > max_k) max_k = FF;
        if (NH * HD > max_k) max_k = NH * HD;
        int max_nb = max_k / 32;
        int max_mpairs = ((B + 7) / 8) * 4;
        if (max_mpairs < 4) max_mpairs = 4;
        DF.xq_i8mm  = aligned_alloc(64, (size_t)max_mpairs * max_nb * 64);
        DF.xs_vec   = aligned_alloc(64, (size_t)max_mpairs * max_nb * 16);
        DF.xs_us    = aligned_alloc(64, (size_t)max_mpairs * max_nb * 16);
        DF.xsum_us  = aligned_alloc(64, (size_t)max_mpairs * max_nb * 16);
        if (!DF.x_buf || !DF.h_buf || !DF.h2_buf || !DF.qkv_buf || !DF.attn_buf ||
            !DF.gu_buf || !DF.act_buf || !DF.fc_buf || !DF.kv_tmp ||
            !DF.dspark_logits || !DF.dspark_blk_max_bl || !DF.attn_scores ||
            !DF.xq_i8mm || !DF.xs_vec || !DF.xs_us || !DF.xsum_us) {
            oom = 1;
        } else {
            memset(DF.xq_i8mm, 0, (size_t)max_mpairs * max_nb * 64);
            memset(DF.xs_vec,  0, (size_t)max_mpairs * max_nb * 16);
            memset(DF.xs_us,   0, (size_t)max_mpairs * max_nb * 16);
            memset(DF.xsum_us, 0, (size_t)max_mpairs * max_nb * 16);
        }
    }
    if (oom) {
        tripi_dflash2_free();
        return -1;
    }
    return 0;
}

int tripi_dflash2_select_slot_checked(int slot_id) {
    if (!DF.active || slot_id < 0 || slot_id >= DF_MAX_SLOTS) return -1;
    if (slot_id == DF.cur_slot) return 0;
    DF.slot_ctx_len[DF.cur_slot] = DF.ctx_len;
    for (int i = 0; i < DF_MAX_B; i++) DF.slot_carry_toks[DF.cur_slot][i] = DF.carry_toks[i];
    DF.slot_carry_alpha[DF.cur_slot] = DF.carry_alpha;
    if (!DF.slot_alloc[slot_id]) {
        const size_t sz = ((size_t)(DF.tmax + DF.B + 16) * (size_t)DF.NKV * (size_t)DF.HD * 2 + 63) & ~63ULL;
        int ok = 1;
        for (int l = 0; l < DF.nl; l++) {
            DF.slot_k_cache[slot_id][l] = aligned_alloc(64, sz);
            DF.slot_v_cache[slot_id][l] = aligned_alloc(64, sz);
            if (!DF.slot_k_cache[slot_id][l] || !DF.slot_v_cache[slot_id][l]) { ok = 0; break; }
        }
        if (!ok) {
            for (int l = 0; l < DF.nl; l++) {
                free(DF.slot_k_cache[slot_id][l]); DF.slot_k_cache[slot_id][l] = NULL;
                free(DF.slot_v_cache[slot_id][l]); DF.slot_v_cache[slot_id][l] = NULL;
            }
            return -1;
        }
        DF.slot_alloc[slot_id] = 1;
        DF.slot_ctx_len[slot_id] = 0;
        for (int i = 0; i < DF_MAX_B; i++) DF.slot_carry_toks[slot_id][i] = -1;
        DF.slot_carry_alpha[slot_id] = 0.0f;
    }
    for (int l = 0; l < DF.nl; l++) {
        DF.k_cache[l] = DF.slot_k_cache[slot_id][l];
        DF.v_cache[l] = DF.slot_v_cache[slot_id][l];
    }
    DF.ctx_len = DF.slot_ctx_len[slot_id];
    for (int i = 0; i < DF_MAX_B; i++) DF.carry_toks[i] = DF.slot_carry_toks[slot_id][i];
    DF.carry_alpha = DF.slot_carry_alpha[slot_id];
    DF.cur_slot = slot_id;
    return 0;
}

void tripi_dflash2_select_slot(int slot_id) {
    (void)tripi_dflash2_select_slot_checked(slot_id);
}

void tripi_dflash2_reset(void) {
    DF.ctx_len = 0;
    DF.slot_ctx_len[DF.cur_slot] = 0;
    DF.tier2_rows_scanned = 0;
    DF.tier2_rows_total = 0;
    for (int i = 0; i < DF_MAX_B; i++) DF.carry_toks[i] = -1;
    DF.carry_alpha = 0.0f;
}

void tripi_dflash2_set_ctx_len(int n) {
    if (n < 0) n = 0;
    if (n > DF.tmax) n = DF.tmax;
    DF.ctx_len = n;
}

int tripi_dflash2_get_ctx_len(void) {
    return DF.ctx_len;
}

void tripi_dflash2_set_tier2(int hot_N, float prob_thresh, uint64_t *out_scanned, uint64_t *out_total) {
    if (out_scanned) *out_scanned = DF.tier2_rows_scanned;
    if (out_total)   *out_total   = DF.tier2_rows_total;
    if (hot_N >= 0) DF.head_hot_N = hot_N;
    if (prob_thresh >= 0.0f) DF.tier2_thresh = prob_thresh;
}

void tripi_dflash2_step(
    const float *aux_new, int n_new_aux, int ctx_pos0,
    int32_t anchor_tok, int anchor_pos, int n_draft, int do_draft, int use_selector,
    int32_t *out_toks, int32_t *out_unary, float *out_probs,
    double *out_ctx_ms, double *out_body_ms, double *out_head_ms, double *out_sel_ms
) {
    pthread_mutex_lock(&g_cix_pool_mu);
    DF.in_aux          = aux_new;
    DF.in_n_aux        = n_new_aux;
    DF.in_ctx_pos0     = ctx_pos0;
    DF.in_anchor_tok   = anchor_tok;
    DF.in_anchor_pos   = anchor_pos;
    DF.in_n_draft      = n_draft;
    {
        int b_run = DF.B;
        const char *tb_env = getenv("TRIPI_DFLASH_TRUNC_BLOCK");
        if (!DF.is_dspark && tb_env && atoi(tb_env) > 0 && n_draft > 0 && n_draft + 1 < b_run) {
            b_run = n_draft + 1;
        }
        DF.in_B_run = b_run;
    }
    DF.job_mode        = do_draft ? 1 : 0;
    DF.in_use_selector = use_selector;
    DF.out_toks        = out_toks;
    DF.out_unary       = out_unary;
    DF.out_probs       = out_probs;
    DF.bar_cnt         = 0;
    DF.bar_sense       = 0;
    DF.t_ctx_ms = DF.t_body_ms = DF.t_head_ms = DF.t_sel_ms = 0.0;

    dispatch_pool(JOB_DFLASH2);
    wait_pool();

    if (out_ctx_ms)  *out_ctx_ms  = DF.t_ctx_ms;
    if (out_body_ms) *out_body_ms = DF.t_body_ms;
    if (out_head_ms) *out_head_ms = DF.t_head_ms;
    if (out_sel_ms)  *out_sel_ms  = DF.t_sel_ms;
    pthread_mutex_unlock(&g_cix_pool_mu);
}

void tripi_dspark_step_tree(
    const float *aux_new, int n_new_aux, int ctx_pos0,
    int32_t anchor_tok, int anchor_pos,
    int max_nodes, int branch_k, float tree_tau, float conf_pow,
    int32_t *out_toks, int32_t *out_parent, int32_t *out_depth,
    float *out_cum_prob, uint32_t *out_masks,
    double *out_ctx_ms, double *out_body_ms, double *out_head_ms, double *out_sel_ms
) {
    pthread_mutex_lock(&g_cix_pool_mu);
    DF.in_aux          = aux_new;
    DF.in_n_aux        = n_new_aux;
    DF.in_ctx_pos0     = ctx_pos0;
    DF.in_anchor_tok   = anchor_tok;
    DF.in_anchor_pos   = anchor_pos;
    DF.in_n_draft      = (max_nodes > 1 && max_nodes - 1 < DF.B) ? (max_nodes - 1) : DF.B;
    DF.in_B_run        = DF.B;
    DF.job_mode        = 2;
    DF.in_use_selector = 1;
    DF.tree_max_nodes  = max_nodes;
    DF.tree_k          = branch_k;
    DF.tree_tau        = tree_tau;
    DF.tree_conf_pow   = conf_pow;
    DF.out_toks        = out_toks;
    DF.out_tree_parent = out_parent;
    DF.out_tree_depth  = out_depth;
    DF.out_probs       = out_cum_prob;
    DF.out_tree_masks  = out_masks;
    DF.bar_cnt         = 0;
    DF.bar_sense       = 0;
    DF.t_ctx_ms = DF.t_body_ms = DF.t_head_ms = DF.t_sel_ms = 0.0;

    dispatch_pool(JOB_DFLASH2);
    wait_pool();

    if (out_ctx_ms)  *out_ctx_ms  = DF.t_ctx_ms;
    if (out_body_ms) *out_body_ms = DF.t_body_ms;
    if (out_head_ms) *out_head_ms = DF.t_head_ms;
    if (out_sel_ms)  *out_sel_ms  = DF.t_sel_ms;
    pthread_mutex_unlock(&g_cix_pool_mu);
}

void tripi_dspark_last_tree_feats(float *cf, float *m01, float *gap, int32_t *rank, int32_t *side) {
    for (int i = 0; i < 12; i++) {
        if (cf)   cf[i]   = DF.last_tree_cf[i];
        if (m01)  m01[i]  = DF.last_tree_m01[i];
        if (gap)  gap[i]  = DF.last_tree_gap[i];
        if (rank) rank[i] = DF.last_tree_rank[i];
        if (side) side[i] = DF.last_tree_side[i];
    }
}

void tripi_dspark_last_litetree_feats(float *mkd, float *uagree, float *ent, float *carry) {
    for (int i = 0; i < 12; i++) {
        if (mkd)    mkd[i]    = DF.last_tree_mkd[i];
        if (uagree) uagree[i] = DF.last_tree_uagree[i];
        if (ent)    ent[i]    = DF.last_tree_ent[i];
        if (carry)  carry[i]  = DF.last_tree_carry[i];
    }
}

void tripi_dspark_set_tree_cal(int enable, const float *w0, const float *ws) {
    DF.tree_cal_on = enable;
    if (w0) for (int i = 0; i < 6; i++) DF.tree_cal_w0[i] = w0[i];
    if (ws) for (int i = 0; i < 6; i++) DF.tree_cal_ws[i] = ws[i];
}

void tripi_dspark_set_litetree(int mode, const float *w0_10, const float *ws_10) {
    DF.tree_cal_on = mode;
    if (w0_10) for (int i = 0; i < 10; i++) DF.tree_lt_w0[i] = w0_10[i];
    if (ws_10) for (int i = 0; i < 10; i++) DF.tree_lt_ws[i] = ws_10[i];
}

void tripi_dspark_set_carry(const int32_t *carry_toks, int n_carry, float carry_alpha) {
    for (int i = 0; i < DF_MAX_B; i++) DF.carry_toks[i] = -1;
    if (carry_toks) {
        int lim = n_carry < DF_MAX_B ? n_carry : DF_MAX_B;
        for (int i = 0; i < lim; i++) DF.carry_toks[i] = carry_toks[i];
    }
    DF.carry_alpha = carry_alpha;
}

static void tripi_dflash2_free(void) {
    if (!DF.active) return;
    free(DF.head_ids); free(DF.fc_w); free(DF.enc_norm); free(DF.out_norm);
    free(DF.head_w); free(DF.sel_hid_w); free(DF.mk_w2_w); free(DF.mk_w2_norm); free(DF.mk_w2_blk_max_norm); free(DF.conf_w); free(DF.dspark_logits); free(DF.dspark_blk_max_bl);
    for (int l = 0; l < DF.nl; l++) {
        free(DF.L[l].attn_norm); free(DF.L[l].ffn_norm); free(DF.L[l].q_norm); free(DF.L[l].k_norm);
        free(DF.L[l].attn_conv_base); free(DF.L[l].ffn_conv_base);
        free(DF.L[l].attn_conv_w); free(DF.L[l].ffn_conv_w);
        free(DF.L[l].qkv_w); free(DF.L[l].o_w); free(DF.L[l].gu_w); free(DF.L[l].dn_w);
    }
    for (int s = 0; s < DF_MAX_SLOTS; s++) {
        if (!DF.slot_alloc[s]) continue;
        for (int l = 0; l < DF.nl; l++) {
            free(DF.slot_k_cache[s][l]);
            free(DF.slot_v_cache[s][l]);
        }
    }
    free(DF.rope_cos); free(DF.rope_sin);
    free(DF.x_buf); free(DF.h_buf); free(DF.h2_buf); free(DF.conv_k); free(DF.qkv_buf);
    free(DF.attn_buf); free(DF.gu_buf); free(DF.act_buf); free(DF.fc_buf); free(DF.kv_tmp); free(DF.proj_h); free(DF.attn_scores);
    free(DF.xq_i8mm); free(DF.xs_vec); free(DF.xs_us); free(DF.xsum_us);
    memset(&DF, 0, sizeof(DF));
}

// =========================================================================
// ZAYA1.5 single_forward Diffusion Draft Head + Rank-256 Markov Head
// Shares TriPi's 7-thread Cortex-A720 worker pool (Q4_g128/Q8 USMMLA +
// exact Cauchy-Schwarz pruned zero-dequant NEON SDOT Markov decoding).
// =========================================================================
typedef struct {
    int            active;
    int            H, rank, w1_vocab, head_fmt, head_N;
    int32_t       *head_ids;
    uint8_t       *head_w;
    const int8_t  *mk_w1_wq;
    const uint16_t *mk_w1_ws;
    const int8_t  *mk_w2_wq;
    const uint16_t *mk_w2_ws;
    float         *mk_w2_norm;
    float         *base_logits;   // [8, head_N]
    float         *tmp_logits;    // [head_N] for stochastic softmax
    int8_t        *xq_i8mm;       // [4, H/32, 64]
    float         *xs_vec;        // [4, H/32, 4]
    float         *xs_us;         // [4, H/32, 4]
    float         *xsum_us;       // [4, H/32, 4]

    volatile int   bar_cnt, bar_sense;
    const float   *in_h;
    int            in_n_draft;
    int32_t        prev_tok;
    float          temp;
    float          draft_temp_scale;
    uint64_t      *rng_state;
    int32_t       *out_toks;
    float         *out_q_probs;
    double         t_head_ms, t_mk_ms;

    const int8_t  *pe_q8;
    float          pe_sc[DF_MAX_RANK / 32] __attribute__((aligned(16)));
    float          pe_norm;
    float          seed_v;
    int32_t        seed_i;
    float          best_v[MAX_THREADS];
    int32_t        best_i[MAX_THREADS];
    float          part_max[MAX_THREADS];
    double         part_sum[MAX_THREADS];
    float          g_max;
} ZayaDraftState;

static ZayaDraftState g_default_ZD;
static _Thread_local ZayaDraftState *g_cur_ZD = &g_default_ZD;
#define ZD (*g_cur_ZD)

static void *tripi_cix_zaya_ctx_current(void) {
    return (g_cur_ZD == &g_default_ZD) ? NULL : (void *)g_cur_ZD;
}
void *tripi_cix_zaya_ctx_create(void) {
    void *p = NULL;
    if (posix_memalign(&p, 64, sizeof(ZayaDraftState)) != 0 || !p) return NULL;
    memset(p, 0, sizeof(ZayaDraftState));
    return p;
}
void *tripi_cix_zaya_ctx_bind(void *ctx) {
    void *prev = (g_cur_ZD == &g_default_ZD) ? NULL : (void *)g_cur_ZD;
    g_cur_ZD = ctx ? (ZayaDraftState *)ctx : &g_default_ZD;
    return prev;
}
void tripi_cix_zaya_ctx_destroy(void *ctx) {
    if (!ctx) return;
    void *prev = tripi_cix_zaya_ctx_bind(ctx);
    tripi_zaya_draft_free();
    tripi_cix_zaya_ctx_bind(prev == ctx ? NULL : prev);
    free(ctx);
}

static inline void zd_barrier(int *local_sense) {
    *local_sense ^= 1;
    int s = *local_sense;
    if (__atomic_add_fetch(&ZD.bar_cnt, 1, __ATOMIC_ACQ_REL) == S.nt) {
        __atomic_store_n(&ZD.bar_cnt, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&ZD.bar_sense, s, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&ZD.bar_sense, __ATOMIC_ACQUIRE) != s) {
            __asm__ volatile("yield" ::: "memory");
        }
    }
}

static inline uint64_t zd_xorshift64(uint64_t *st) {
    uint64_t x = *st ? *st : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static void worker_run_zaya_draft(WorkerState *w) {
    int tid = w->tid, nt = S.nt, ls = 0;
    int H = ZD.H, rank = ZD.rank, N = ZD.head_N, M = ZD.in_n_draft;
    if (M <= 0 || M > 8 || N <= 0) return;

    double t0 = (tid == 0) ? now_s() : 0.0;
    df_quant_x_parallel(ZD.in_h, M, H, ZD.head_fmt, tid, nt);
    zd_barrier(&ls);
    df_gemm_run(ZD.head_w, ZD.head_fmt, N, H, M, ZD.base_logits, tid);
    zd_barrier(&ls);

    double t1 = (tid == 0) ? now_s() : 0.0;
    if (tid == 0) ZD.t_head_ms = (t1 - t0) * 1e3;

    int has_mk = (ZD.mk_w1_wq && ZD.mk_w1_ws && ZD.mk_w2_wq && ZD.mk_w2_ws && ZD.mk_w2_norm && rank > 0);
    int r0 = (int)(N * S.w_pref[tid] + 0.5);
    int r1 = (int)(N * S.w_pref[tid + 1] + 0.5);
    if (tid == nt - 1) r1 = N;
    int n_q = N / 4;
    int q0 = (int)(n_q * S.w_pref[tid] + 0.5);
    int q1 = (int)(n_q * S.w_pref[tid + 1] + 0.5);
    if (tid == nt - 1) q1 = n_q;

    for (int bi = 0; bi < M; bi++) {
        const float *bl = ZD.base_logits + (size_t)bi * N;
        if (tid == 0 && has_mk) {
            int32_t pt = ZD.prev_tok;
            if (pt < 0 || pt >= ZD.w1_vocab) pt = 0;
            int nb = rank / 32;
            const int8_t *q1p = ZD.mk_w1_wq + (size_t)pt * rank;
            const __fp16 *s1p = (const __fp16 *)ZD.mk_w1_ws + (size_t)pt * nb;
            ZD.pe_q8 = q1p;
            for (int b = 0; b < nb; b++) ZD.pe_sc[b] = (float)s1p[b];
            float n2 = df_dot_q8_q8(q1p, ZD.pe_sc, ZD.mk_w1_wq, ZD.mk_w1_ws, pt, rank);
            ZD.pe_norm = sqrtf(n2 > 0.0f ? n2 : 0.0f) * 1.0005f;
        }

        if (ZD.temp <= 0.0f) {
            /* Exact greedy argmax with Cauchy-Schwarz pruned Markov SDOT */
            float ubv = -3.4e38f;
            int32_t ubi = r0;
            for (int r = r0; r < r1; r++) {
                if (bl[r] > ubv) { ubv = bl[r]; ubi = r; }
            }
            ZD.best_v[tid] = ubv;
            ZD.best_i[tid] = ubi;
            zd_barrier(&ls);

            if (has_mk) {
                if (tid == 0) {
                    float sv = -3.4e38f;
                    int32_t si = 0;
                    for (int t = 0; t < nt; t++) {
                        int32_t cid = ZD.best_i[t];
                        float v = bl[cid] + df_dot_q8_q8(ZD.pe_q8, ZD.pe_sc, ZD.mk_w2_wq, ZD.mk_w2_ws, cid, rank);
                        if (v > sv) { sv = v; si = cid; }
                    }
                    ZD.seed_v = sv;
                    ZD.seed_i = si;
                }
                zd_barrier(&ls);

                const float *wn = ZD.mk_w2_norm;
                const float32x4_t vpn = vdupq_n_f32(ZD.pe_norm);
                const int8_t *q1p = ZD.pe_q8;
                const float *s1p = ZD.pe_sc;
                float bv = ZD.seed_v;
                int32_t bid = ZD.seed_i;
                for (int q = q0; q < q1; q++) {
                    int r = q * 4;
                    float32x4_t vbl = vld1q_f32(bl + r);
                    float32x4_t vub = vfmaq_f32(vbl, vpn, vld1q_f32(wn + r));
                    if (__builtin_expect(vmaxvq_f32(vub) <= bv, 1)) continue;
                    float ub[4];
                    vst1q_f32(ub, vub);
                    for (int k = 0; k < 4; k++) {
                        if (ub[k] > bv) {
                            float val = bl[r + k] + df_dot_q8_q8(q1p, s1p, ZD.mk_w2_wq, ZD.mk_w2_ws, r + k, rank);
                            if (val > bv) { bv = val; bid = r + k; }
                        }
                    }
                }
                ZD.best_v[tid] = bv;
                ZD.best_i[tid] = bid;
                zd_barrier(&ls);
            }

            if (tid == 0) {
                float bv = -3.4e38f;
                int32_t did = 0;
                for (int t = 0; t < nt; t++) {
                    if (ZD.best_v[t] > bv) { bv = ZD.best_v[t]; did = ZD.best_i[t]; }
                }
                int32_t gtok = ZD.head_ids ? ZD.head_ids[did] : did;
                ZD.out_toks[bi] = gtok;
                if (ZD.out_q_probs) ZD.out_q_probs[bi] = 1.0f;
                ZD.prev_tok = gtok;
            }
            zd_barrier(&ls);
        } else {
            /* Exact stochastic sampling from calibrated q_i = softmax((base + markov) / (T * scale)) */
            zd_barrier(&ls);
            float inv_t = 1.0f / (ZD.temp * (ZD.draft_temp_scale > 1e-4f ? ZD.draft_temp_scale : 1.0f));
            float mx = -3.4e38f;
            const int8_t *q1p = ZD.pe_q8;
            const float *s1p = ZD.pe_sc;
            for (int r = r0; r < r1; r++) {
                float v = bl[r];
                if (has_mk) v += df_dot_q8_q8(q1p, s1p, ZD.mk_w2_wq, ZD.mk_w2_ws, r, rank);
                v *= inv_t;
                ZD.tmp_logits[r] = v;
                if (v > mx) mx = v;
            }
            ZD.part_max[tid] = mx;
            zd_barrier(&ls);

            if (tid == 0) {
                float gm = -3.4e38f;
                for (int t = 0; t < nt; t++) if (ZD.part_max[t] > gm) gm = ZD.part_max[t];
                ZD.g_max = gm;
            }
            zd_barrier(&ls);

            float gm = ZD.g_max;
            float32x4_t vgm = vdupq_n_f32(gm);
            double lsum = 0.0;
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                float32x4_t ev = df_fast_expf4(vsubq_f32(vld1q_f32(ZD.tmp_logits + r), vgm));
                vst1q_f32(ZD.tmp_logits + r, ev);
                lsum += (double)vaddvq_f32(ev);
            }
            for (; r < r1; r++) {
                float ev = expf(ZD.tmp_logits[r] - gm);
                ZD.tmp_logits[r] = ev;
                lsum += (double)ev;
            }
            ZD.part_sum[tid] = lsum;
            zd_barrier(&ls);

            if (tid == 0) {
                double tot = 0.0;
                for (int t = 0; t < nt; t++) tot += ZD.part_sum[t];
                double u = ((double)(zd_xorshift64(ZD.rng_state) >> 11) * (1.0 / 9007199254740992.0)) * tot;
                int win_t = nt - 1;
                double acc = 0.0;
                for (int t = 0; t < nt; t++) {
                    if (acc + ZD.part_sum[t] >= u) { win_t = t; break; }
                    acc += ZD.part_sum[t];
                }
                int wr0 = (int)(N * S.w_pref[win_t] + 0.5);
                int wr1 = (win_t == nt - 1) ? N : (int)(N * S.w_pref[win_t + 1] + 0.5);
                int32_t picked = (wr1 > wr0) ? (wr1 - 1) : 0;
                for (int i = wr0; i < wr1; i++) {
                    acc += (double)ZD.tmp_logits[i];
                    if (acc >= u) { picked = i; break; }
                }
                int32_t gtok = ZD.head_ids ? ZD.head_ids[picked] : picked;
                ZD.out_toks[bi] = gtok;
                if (ZD.out_q_probs) {
                    ZD.out_q_probs[bi] = (tot > 0.0) ? (float)((double)ZD.tmp_logits[picked] / tot) : 0.0f;
                }
                ZD.prev_tok = gtok;
            }
            zd_barrier(&ls);
        }
    }

    if (tid == 0) ZD.t_mk_ms = (now_s() - t1) * 1e3;
}

int tripi_zaya_draft_init(
    int H, int rank, int w1_vocab, int head_fmt, int head_N, const int32_t *head_ids,
    const uint8_t *head_w,
    const int8_t *mk_w1_wq, const uint16_t *mk_w1_ws,
    const int8_t *mk_w2_wq, const uint16_t *mk_w2_ws
) {
    if (!S.pool_ready && tripi_init_pool(7, NULL) != 0) return -1;
    if (ZD.active) tripi_zaya_draft_free();
    memset(&ZD, 0, sizeof(ZD));
    if (H <= 0 || H > DF_MAX_H || head_N <= 0 || (head_N & 3) != 0 || !head_w ||
        head_fmt < 0 || head_fmt > 2 || rank < 0 || rank > DF_MAX_RANK ||
        (rank > 0 && (rank & 3) != 0)) return -1;
    const int h_align = (head_fmt == 1) ? 256 : 64;
    if ((H % h_align) != 0) return -1;

    ZD.active   = 1;
    ZD.H        = H;
    ZD.rank     = rank;
    ZD.w1_vocab = w1_vocab;
    ZD.head_fmt = head_fmt;
    ZD.head_N   = head_N;
    if (head_ids) {
        ZD.head_ids = alloc_copy64(head_ids, (size_t)head_N * sizeof(int32_t));
        if (!ZD.head_ids) { tripi_zaya_draft_free(); return -1; }
    }
    size_t r4_hH = df_row_bytes_for_4(H, head_fmt);
    ZD.head_w = alloc_copy64(head_w, (size_t)(head_N / 4) * r4_hH);
    ZD.mk_w1_wq = mk_w1_wq;
    ZD.mk_w1_ws = mk_w1_ws;
    ZD.mk_w2_wq = mk_w2_wq;
    ZD.mk_w2_ws = mk_w2_ws;

    if (mk_w2_wq && mk_w2_ws && rank > 0) {
        ZD.mk_w2_norm = aligned_alloc(64, ((size_t)head_N * 4u + 63u) & ~63ULL);
        if (!ZD.mk_w2_norm) { tripi_zaya_draft_free(); return -1; }
        float tmp[DF_MAX_RANK] __attribute__((aligned(16)));
        for (int r = 0; r < head_N; r++) {
            df_dequant_q8_row(mk_w2_wq, mk_w2_ws, r, rank, 1.0f, tmp);
            float32x4_t n2 = vdupq_n_f32(0.0f);
            for (int j = 0; j < rank; j += 4) {
                float32x4_t v = vld1q_f32(tmp + j);
                n2 = vfmaq_f32(n2, v, v);
            }
            ZD.mk_w2_norm[r] = sqrtf(vaddvq_f32(n2));
        }
    }

    ZD.base_logits = aligned_alloc(64, ((size_t)8 * (size_t)head_N * 4u + 63u) & ~63ULL);
    ZD.tmp_logits  = aligned_alloc(64, ((size_t)head_N * 4u + 63u) & ~63ULL);
    int nb = H / 32;
    ZD.xq_i8mm = aligned_alloc(64, (size_t)4 * (size_t)nb * 64u);
    ZD.xs_vec  = aligned_alloc(64, (size_t)4 * (size_t)nb * 16u);
    ZD.xs_us   = aligned_alloc(64, (size_t)4 * (size_t)nb * 16u);
    ZD.xsum_us = aligned_alloc(64, (size_t)4 * (size_t)nb * 16u);
    if (!ZD.head_w || !ZD.base_logits || !ZD.tmp_logits || !ZD.xq_i8mm || !ZD.xs_vec || !ZD.xs_us || !ZD.xsum_us) {
        tripi_zaya_draft_free();
        return -1;
    }
    return 0;
}

void tripi_zaya_draft_step(
    const float *h_canvas, int n_draft, int32_t prev_tok,
    float temp, float draft_temp_scale, uint64_t *rng_state,
    int32_t *out_toks, float *out_q_probs,
    double *out_head_ms, double *out_mk_ms
) {
    if (!h_canvas || !out_toks || n_draft <= 0) return;
    if (n_draft > 8) n_draft = 8;
    uint64_t local_rng = 0x123456789abcdef0ULL;
    pthread_mutex_lock(&g_cix_pool_mu);
    if (!ZD.active) {
        pthread_mutex_unlock(&g_cix_pool_mu);
        return;
    }
    ZD.in_h             = h_canvas;
    ZD.in_n_draft       = n_draft;
    ZD.prev_tok         = prev_tok;
    ZD.temp             = temp;
    ZD.draft_temp_scale = draft_temp_scale;
    ZD.rng_state        = rng_state ? rng_state : &local_rng;
    ZD.out_toks         = out_toks;
    ZD.out_q_probs      = out_q_probs;
    ZD.bar_cnt          = 0;
    ZD.bar_sense        = 0;
    ZD.t_head_ms = ZD.t_mk_ms = 0.0;

    int8_t *sv_xq  = DF.xq_i8mm;
    float  *sv_xv  = DF.xs_vec;
    float  *sv_xu  = DF.xs_us;
    float  *sv_xsm = DF.xsum_us;
    DF.xq_i8mm = ZD.xq_i8mm;
    DF.xs_vec  = ZD.xs_vec;
    DF.xs_us   = ZD.xs_us;
    DF.xsum_us = ZD.xsum_us;

    dispatch_pool(JOB_ZAYA_DRAFT);
    wait_pool();

    DF.xq_i8mm = sv_xq;
    DF.xs_vec  = sv_xv;
    DF.xs_us   = sv_xu;
    DF.xsum_us = sv_xsm;

    if (out_head_ms) *out_head_ms = ZD.t_head_ms;
    if (out_mk_ms)   *out_mk_ms   = ZD.t_mk_ms;
    pthread_mutex_unlock(&g_cix_pool_mu);
}

void tripi_zaya_draft_free(void) {
    if (!ZD.active) return;
    free(ZD.head_ids);
    free(ZD.head_w);
    free(ZD.mk_w2_norm);
    free(ZD.base_logits);
    free(ZD.tmp_logits);
    free(ZD.xq_i8mm);
    free(ZD.xs_vec);
    free(ZD.xs_us);
    free(ZD.xsum_us);
    memset(&ZD, 0, sizeof(ZD));
}
