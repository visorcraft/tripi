/*
 * tripi_v4_moe_internal.h - Shared internal handle, scratch, and cross-unit
 *                           helpers for TriPiV4Moe (tripi_v4_moe.c,
 *                           tripi_v4_gdn.c, tripi_v4_spec.c).
 *
 * ZERO file-scope mutable globals, ZERO TLS bindings, ZERO abort()/exit().
 * Compiles cleanly with -Wall -Wextra -Werror on BOTH AArch64 Cortex-A720
 * and x86_64 hosts.
 */
#ifndef TRIPI_V4_MOE_INTERNAL_H
#define TRIPI_V4_MOE_INTERNAL_H

#include "tripi_v4_kernels.h"
#include "tripi_anon_kv.h"
#include "tripi_spec_moe_mask.h"
#include "tripi_moe_prune.h"
#include "tripi_kv_page.h"

#include <stdio.h>

#define TRIPI_V4_MOE_SPEC_MAX_M        64
#define TRIPI_V4_MOE_SM_MAX_SLOTS      256
#define TRIPI_V4_MOE_SM_MAX_PAIRS      192
#define TRIPI_V4_MOE_LOOPRES_MAX_LOOPS 16
#define TRIPI_V4_MOE_LOOPRES_MAX_BANK  256
#define TRIPI_V4_MOE_LOOPRES_DEF_CAP   64
#define TRIPI_V4_MOE_MAX_SLOTS         16
#define TRIPI_V4_MOE_MAX_BATCH         8

#define TRIPI_V4_KV_PAGE_MODE_OFF      0
#define TRIPI_V4_KV_PAGE_MODE_SHADOW   1
#define TRIPI_V4_KV_PAGE_MODE_SPARSE   2

/* Continuous batching per-slot isolated KV/GDN/ShortConv state */
typedef struct {
    int        allocated;
    int        kv_cap;
    int        n_pos;
    int        has_spec;
    int        gdn_spec_active;
    int        gdn_spec_written;
    int        mrope_active;
    int        mrope_delta;
    int        mrope_sec[3];
    uint8_t  **k_cache;        /* [nl] (is_conv == 0; FP16 or Q8_0 matching m->kv_type) */
    uint8_t  **v_cache;        /* [nl] */
    size_t    *kv_map_bytes;   /* [nl] page-rounded anon mmap length for k_cache[l]/v_cache[l] */
    float    **conv_state;     /* [nl] (is_conv == 1 or 2) */
    float    **gdn_state;      /* [nl] (is_conv == 2) */
    float    **conv_snap;      /* [nl] */
    float    **gdn_snap;       /* [nl] */
    float    **spec_conv_in;   /* [nl][16 * (gdn_c or 3*H)] */
    float    **spec_gdn_qkv;   /* [nl][16 * gdn_c] */
    float    **spec_gdn_alpha; /* [nl][16 * NV] */
    float    **spec_gdn_beta;  /* [nl][16 * NV] */
} TriPiV4MoeSlot;

/* Native 1-layer MTP drafter state */
typedef struct {
    int               active;
    TriPiV4MoeMtpSpec spec;
    uint16_t         *k_cache; /* [tmax, NKV * HD] FP16 */
    uint16_t         *v_cache; /* [tmax, NKV * HD] FP16 */
    size_t            kv_map_bytes;
    float            *eh_in;   /* [max_pf, 2 * H] */
    float            *x;       /* [max_pf, H] */
    float            *e_tmp;   /* [H] */
    float            *h_last;  /* [H] */
    float            *h_rot;   /* [H] */
} TriPiV4MoeMtp;

/* Wave 7B strictly opt-in KV-page scoring state (default OFF) */
typedef struct {
    int               mode;                /* 0=off, 1=shadow, 2=sparse */
    int               model_eligible;      /* 1 iff homogeneous pure-GQA full-attn model */
    int               approx_state;        /* 1 once any sparse attention step ran */
    float             budget;              /* [0.10, 1.00], default 0.20 */
    int               stride;              /* scored-layer stride, default 6 */
    uint32_t          pin_sink;            /* default 4 */
    uint32_t          pin_recent;          /* default 8 */
    uint32_t          log_every;           /* shadow log cadence, default 64 */
    int               n_layers;            /* allocated per-layer table length (= m->spec.nl) */
    uint32_t          kv_gen;              /* monotonic generation (never 0) */
    uint32_t         *layer_gen;           /* [n_layers] */
    int              *layer_hw;            /* [n_layers] committed KV high-water token count */
    uint32_t         *layer_cap_pages;     /* [n_layers] */
    float           **summaries;           /* [n_layers][cap_pages * 2 * NKV * HD] */
    TriPiKvPageMeta **page_meta;           /* [n_layers][cap_pages] */
    float            *q_pool_buf;          /* [NKV * HD] */
    float            *scores_buf;          /* [scratch_pages] */
    uint32_t         *active_pages;        /* [scratch_pages] */
    uint32_t         *own_pages;           /* [scratch_pages] */
    uint32_t          scratch_pages;
    uint32_t          active_n_pages;
    uint32_t          active_seq_len;
    int               active_scored_layer;
    uint64_t          score_calls;
    double            sum_score_us;
    double            max_score_us;
    uint64_t          shadow_steps;
    uint64_t          shadow_evals;
    double            sum_min_mass;
    double            sum_p5_mass;
    double            sum_med_mass;
    float             worst_min_mass;
    uint64_t          overlap_evals;
    double            sum_jaccard;
    double            sum_recall;
    float             min_jaccard;
    uint64_t          sparse_calls;
} TriPiV4MoeKvPage;

/* Explicit handle-based MoE / ShortConv / GDN / LoopRes / ZAYA / Glimmer engine */
struct TriPiV4Moe {
    TriPiRuntime             *rt;
    TriPiV4ActBuf             abuf;
    TriPiV4FlashDecodeScratch fd;

    int              active;
    TriPiV4MoeSpec   spec;
    TriPiV4MoeLayer *layers;

    /* Primary KV caches & bounded-KV ring layout */
    uint8_t        **k_cache;
    uint8_t        **v_cache;
    size_t          *kv_map_bytes;  /* [nl_mem] page-rounded anon mmap length per KV layer */
    int              kv_type;       /* 0 = FP16, 1 = Q8_0 */
    int              kv_phys_cap;   /* physical rows for non-SWA full-attn layers */
    int              kv_ring_cap;   /* 0 = linear, >0 = bounded ring capacity */
    int              kv_ring_sinks; /* permanent sink anchors in [0..kv_ring_sinks) */

    /* Recurrent mixer states & scratch */
    float          **conv_state;    /* [nl_mem] ShortConv / GDN conv / ZAYA CCA state */
    float          **gdn_state;     /* [nl_mem][NV * DK * DV] */
    float           *conv_in;       /* [max_pf, 3 * H] */
    float           *conv_mid;      /* [max_pf, H] */
    float           *gdn_qkv;       /* [max_pf, 2*NK*DK + NV*DV] */
    float           *gdn_z;         /* [max_pf, max(NV*DV, NH*HD)] */
    float           *gdn_alpha;     /* [max_pf, NV] */
    float           *gdn_beta;      /* [max_pf, NV] */
    float           *gdn_out;       /* [max_pf, NV*DV] */
    float           *qg_buf;        /* [max_pf, 2*NH*HD] */
    float           *dense_gate;    /* [max_pf, max_dense_ff] */
    float           *dense_up;      /* [max_pf, max_dense_ff] */
    float           *rope_cos;
    float           *rope_sin;
    float           *rope_cos_swa;
    float           *rope_sin_swa;

    int              max_pf;
    float           *x_buf;         /* [max_pf, H] */
    float           *h_buf;         /* [max_pf, H] */
    float           *q_buf;         /* [max_pf, NH*HD] */
    float           *k_buf;         /* [max_pf, NKV*HD] */
    float           *v_buf;         /* [max_pf, NKV*HD] */
    float           *attn_buf;      /* [max_pf, NH*HD] */
    float           *o_buf;         /* [max_pf, H] */
    float           *moe_out;       /* [max_pf, H] */
    float           *router_in;     /* [max_pf, H] */
    float           *router_logits; /* [max_pf, NE (+1 for ZAYA)] */
    uint16_t       **router_bf16;   /* [nl] lossless BF16 router weights when low16==0 */

    /* Pre-allocated MoE & NPU prep scratch */
    TriPiQ8KBlock         *m_q8k;
    TriPiQ80Block         *m_q80;
    float                 *thr_acc;
    float                 *moe_thr_out;
    int32_t               *moe_exp_tok;
    float                 *moe_exp_wt;
    int32_t               *npu_etok;
    int32_t               *npu_ek;
    float                 *npu_ewt;
    int32_t               *batch_top_ids;
    float                 *batch_top_wts;
    size_t                 top_buf_cap;
    int                    sm_max_ff;
    int                    max_dense_ff;
    float                 *sm_mid_f32;
    float                 *sm_slot_out;
    TriPiQ8KBlock         *sm_mid_q8k;
    TriPiQ80Block         *sm_mid_q80;
    int8_t                *sm_xq_h;
    float                 *sm_xs_h;
    float                 *sm_xm_h;
    int8_t                *sm_xq_f;
    float                 *sm_xs_f;
    float                 *sm_xm_f;
    TriPiV4MoeBatchScratch batch_scratch;
    float                 *tmp_h_buf;
    float                 *tmp_h2_buf;

    /* Per-instance M=1 MoE dynamic scratch */
    float                 *mid_f32_buf;
    TriPiQ8KBlock         *mid_q8k_buf;
    TriPiQ80Block         *mid_q80_buf;
    int                    mid_cap_ff;
    int                    mid_q8k_stride;
    int                    mid_q80_stride;

    /* Routing / WYN / SoloSpec / Bounded-KV / Aux / Speculative Rollback */
    int                    topk_override;
    int                    wyn_mode;
    float                  global_alpha;
    int                    shared_block_routing;
    int                    skip_stride;
    int                    kv_window;
    int                    kv_sinks;
    TriPiV4MoeProf         prof;
    int32_t                aux_layers[16];
    int                    n_aux;
    float                 *aux_buf;
    float                **conv_snap;
    float                **gdn_snap;
    int                    gdn_spec_active;
    int                    gdn_spec_written;
    int                    in_verify;
    int                    next_verify_keep_rows;
    int                    spec_keep_rows;
    int                    spec_exact_replay;
    int                    spec_capture;
    int                    spec_cap;
    float                **spec_conv_in;
    float                **spec_gdn_qkv;
    float                **spec_gdn_alpha;
    float                **spec_gdn_beta;

    /* Optional Mali-G720 GPU shared-expert hooks */
    TriPiV4GpuShexpSubmitFn  gpu_sh_submit;
    TriPiV4GpuShexpWaitAddFn gpu_sh_wait_add;
    int                      gpu_sh_min_m;
    int                      gpu_sh_max_m;

    /* PrismML Hadamard activation rotation state */
    int                    hdmd_block_size;
    int                    hdmd_gdn_v_grouped;
    uint32_t               hdmd_global_mask;
    uint32_t              *hdmd_layer_masks;
    int                    hdmd_n_signs;
    int32_t                hdmd_sign_w[16];
    float                 *hdmd_sign_p[16];
    float                 *hdmd_buf;

    /* SoloSpec per-layer LoRA + custom attention/RoPE/GDN-tree masks */
    int                    ss_lora_active;
    int                    ss_lora_nl;
    int                    ss_lora_rank;
    int                    ss_lora_wo_k;
    int                    ss_lora_fmt;
    float                  ss_lora_scale;
    const uint8_t        **ss_lora_a;
    const uint8_t        **ss_lora_b;
    int                    ss_lora_row0;
    int                    ss_lora_row1;
    float                 *ss_lora_mid;
    float                 *ss_lora_out;
    int                    ss_attn_mode;
    int                    ss_n_rows;
    int                    ss_has_pos_ids;
    int                    ss_has_gdn_parents;
    uint8_t                ss_block_mask[TRIPI_V4_MOE_SPEC_MAX_M * TRIPI_V4_MOE_SPEC_MAX_M];
    int32_t                ss_pos_ids[TRIPI_V4_MOE_SPEC_MAX_M];
    int32_t                ss_gdn_parents[TRIPI_V4_MOE_SPEC_MAX_M];

    /* LoopRes recurrent-depth routing state */
    int                    nl_mem;
    int                    last_chunk_n;
    int                    loopres_active;
    TriPiV4LoopResSpec     loopres_spec;
    int                    loopres_num_sb;
    int                    loopres_num_sites;
    int                    loopres_num_pass_slots;
    int                    loopres_num_key_ids;
    int                    loopres_num_rel_slots;
    int                    loopres_num_bank;
    int                    loopres_bank_cap;
    float                **loopres_bank_v;
    float                **loopres_bank_kn;
    int32_t               *loopres_bank_n;
    float                 *loopres_q_buf;
    float                 *loopres_hc_norm;
    float                 *loopres_q_mid;

    /* LFM3 7-tap ShortConv + SWA ring + ZAYA1.5 CCA & EDA router state */
    int                    shortconv_k_state;
    int                    swa_ring_cap;
    int                    cca_qk_dim;
    int                    cca_v_half;
    int                    cca_state_floats;
    float                 *cca_qk_raw;
    float                 *cca_dw_out;
    float                 *cca_grp_out;
    float                 *cca_v_tmp;         /* [cca_v_half] dynamic scratch */
    uint16_t             **cca_grp_f16;
    float                 *zaya_router_state;
    float                 *zaya_router_tmp1;
    float                 *zaya_router_tmp2;
    int                    zaya_canvas_start;
    int                    zaya_canvas_rows;
    int                    zaya_anchor_row;
    float                **zaya_spec_qk;
    float                **zaya_spec_vdel;

    /* General-purpose runtime PEFT/GGUF LoRA adapter */
    TriPiV4LoraRuntime     lora;

    /* Wave 7B opt-in KV-page scoring state (default OFF) */
    TriPiV4MoeKvPage       kv_page;

    /* NVMe tiered weight store, policy, tracer & transition table */
    TriPiStreamStore      *stream_store;
    TriPiStreamPolicy     *stream_policy;
    int                    stream_prefetch_mode;
    int                    stream_prefill_bypass;

    /* Optional Canvas M-RoPE (MiniCPM-V-4.7 interleaved 3D position_ids + rope_delta) */
    int                    mrope_active;
    int                    mrope_n_pos;
    int                    mrope_delta;
    int                    mrope_sec[3];
    int                    default_mrope_sec[3];
    int                    has_default_mrope_sec;
    int32_t               *mrope_pos;          /* [3 * mrope_n_pos] (T, H, W) */
    int                    stream_last_err;
    FILE                  *trace_fp;
    int32_t                pf_pred_ids[128][32];
    int32_t                pf_pred_cnt[128];
    uint64_t               pf_pred_total;
    uint64_t               pf_pred_hits;
    uint64_t               pf_actual_total;
    TriPiV4TransitionEntry *trans_table;
    int                    trans_nl;
    int                    trans_ne;
    int                    trans_k;
    uint16_t               trans_min_prob_q15;

    /* Per-instance parsed env knobs (zero static mutable caches!) */
    int                    env_npu_nc_maint;
    int                    env_gdn_overlap;
    int                    env_gdn_tile;
    int                    env_gdn_wy;
    int                    env_sm_det_reduce;
    int                    env_early_route_pf;
    int                    env_sm_packed;
    int                    env_sm_fused_single;
    int                    env_moe_lpt;
    int                    env_pq48_block;
    int                    env_pq48_fuse_sw;

    /* Continuous batching slots & native 1-layer MTP drafter */
    TriPiV4MoeSlot         slots[TRIPI_V4_MOE_MAX_SLOTS];
    TriPiV4MoeMtp          mtp;

    /* Recorded prefix token history for MHSP hybrid-state capture/restore */
    int32_t               *mhsp_tok_hist;
    int                    mhsp_tok_cap;
    int                    mhsp_n_pos;
    int                    mhsp_has_embeds;
    int                    mhsp_has_mrope;

    /* MongrelKV injected-prefix tracking (sliding-window layers skip [0, kv_min_pos)) */
    int                    kv_min_pos;
    int                    kv_seq_pos;
    char                   mkkv_model_fp[65];
};

/* ============================================================================
 * Small Inline Helpers (Explicit Handle-Based)
 * ============================================================================ */

static inline int v4_moe_nl_mem(const TriPiV4Moe *m) {
    return (m->nl_mem > 0) ? m->nl_mem : m->spec.nl;
}

static inline int v4_moe_layer_has_kv(int is_conv) {
    return (is_conv == 0 || is_conv == 3);
}

static inline int v4_moe_layer_kv_cap(const TriPiV4Moe *m, const TriPiV4MoeLayer *L) {
    if (L->is_swa) return (m->swa_ring_cap > 0) ? m->swa_ring_cap : m->spec.tmax;
    return m->kv_phys_cap;
}

static inline int v4_moe_layer_rcap(const TriPiV4Moe *m, const TriPiV4MoeLayer *L) {
    return L->is_swa ? m->swa_ring_cap : m->kv_ring_cap;
}

static inline int v4_moe_layer_rsinks(const TriPiV4Moe *m, const TriPiV4MoeLayer *L) {
    return L->is_swa ? 0 : m->kv_ring_sinks;
}

static inline int v4_moe_phys_layer(const TriPiV4Moe *m, int il_mem) {
    if (il_mem < m->spec.nl) return il_mem;
    if (m->loopres_active && il_mem < m->nl_mem) {
        const int core_len = m->loopres_spec.loop_end - m->loopres_spec.loop_start;
        return m->loopres_spec.loop_start + ((il_mem - m->spec.nl) % core_len);
    }
    if (m->spec.num_loops > 1 && il_mem < m->nl_mem) {
        return il_mem % m->spec.nl;
    }
    return il_mem;
}

static inline int v4_moe_loopres_mem_layer(const TriPiV4Moe *m, int il, int pass_idx) {
    if (pass_idx <= 1 || !m->loopres_active) return il;
    const int core_len = m->loopres_spec.loop_end - m->loopres_spec.loop_start;
    return m->spec.nl + (pass_idx - 2) * core_len + (il - m->loopres_spec.loop_start);
}

static inline int v4_moe_active_topk(const TriPiV4Moe *m) {
    if (m->topk_override > 0 && m->topk_override <= m->spec.NE && m->topk_override <= 32) {
        return m->topk_override;
    }
    return m->spec.TOPK;
}

static inline int v4_moe_ss_rope_pos(const TriPiV4Moe *m, int pos0, int t) {
    return (m->ss_has_pos_ids && t < m->ss_n_rows) ? (pos0 + m->ss_pos_ids[t]) : (pos0 + t);
}

static inline int v4_moe_kv_page_is_approx(const TriPiV4Moe *m) {
    return (m && m->active && m->kv_page.approx_state != 0) ? 1 : 0;
}

static inline int v4_moe_layer_kv_min_pos(const TriPiV4Moe *m, const TriPiV4MoeLayer *L) {
    if (!m || !L || !L->is_swa) return 0;
    return (m->kv_min_pos > 0) ? m->kv_min_pos : 0;
}

static inline int v4_moe_layer_has_ffn_gu_lora(const TriPiV4Moe *m, int layer) {
    return (v4_lora_rt_has(&m->lora, layer, TRIPI_LORA_FFN_GATE) ||
            v4_lora_rt_has(&m->lora, layer, TRIPI_LORA_FFN_UP) ||
            v4_lora_rt_has(&m->lora, layer, TRIPI_LORA_FFN_GATE_UP));
}

static inline int v4_moe_layer_has_shexp_lora(const TriPiV4Moe *m, int layer) {
    return (v4_lora_rt_has(&m->lora, layer, TRIPI_LORA_SHEXP_GATE) ||
            v4_lora_rt_has(&m->lora, layer, TRIPI_LORA_SHEXP_UP) ||
            v4_lora_rt_has(&m->lora, layer, TRIPI_LORA_SHEXP_DOWN));
}

static inline void v4_moe_apply_lora_slot(
    TriPiV4Moe *m, int layer, int slot_idx, const float *x, int K, int n, float *dst, int dst_stride
) {
    v4_lora_rt_apply(m->rt, &m->abuf, &m->lora, layer, slot_idx, x, K, n, dst, dst_stride);
}

static inline int v4_moe_fmt_uses_f32(int fmt) {
    return (fmt == TRIPI_GGML_F32 || fmt == TRIPI_GGML_F16 || fmt == TRIPI_GGML_BF16);
}

static inline int v4_moe_fmt_uses_q80(int fmt, int K) {
    return (fmt == TRIPI_GGML_IQ4_NL || fmt == TRIPI_GGML_Q8_0 ||
            fmt == TRIPI_GGML_Q5_0 || fmt == TRIPI_GGML_MXFP4 ||
            ((fmt == TRIPI_GGML_Q4_0 || fmt == TRIPI_GGML_Q2_0) && (K & 255) != 0));
}

static inline void v4_moe_dc_civac_range(const void *ptr, size_t nbytes) {
#if defined(__aarch64__)
    if (!ptr || nbytes == 0) return;
    uintptr_t a = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = ((uintptr_t)ptr + nbytes + 63u) & ~(uintptr_t)63u;
    for (uintptr_t p0 = a; p0 < end; p0 += 64u) {
        __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
    }
#else
    (void)ptr;
    (void)nbytes;
#endif
}

static inline void v4_moe_dc_cvac_range(const void *ptr, size_t nbytes) {
#if defined(__aarch64__)
    if (!ptr || nbytes == 0) return;
    uintptr_t a = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = ((uintptr_t)ptr + nbytes + 63u) & ~(uintptr_t)63u;
    for (uintptr_t p0 = a; p0 < end; p0 += 64u) {
        __asm__ volatile("dc cvac, %0" :: "r"(p0) : "memory");
    }
#else
    (void)ptr;
    (void)nbytes;
#endif
}

static inline void v4_moe_dsb_sy(void) {
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#endif
}

/* ============================================================================
 * Cross-Unit Internal Function Prototypes (Hidden Linkage)
 * ============================================================================ */

/* From tripi_v4_gdn.c: Hadamard, ShortConv, GDN, ZAYA CCA/EDA, LoopRes */
const float *v4_moe_int_hdmd_find_signs(const TriPiV4Moe *m, int K);
uint32_t     v4_moe_int_hdmd_layer_mask(const TriPiV4Moe *m, int layer);
void         v4_moe_int_hdmd_transform_batch(
    TriPiV4Moe *m, const float *src, float *dst, int n, int K, int gdn_hd, int gdn_nk, int gdn_rep
);
void         v4_moe_int_hdmd_transform_slice_batch(
    TriPiV4Moe *m, const float *src, float *dst, int n, int k_off, int k_len, int K_full
);
void         v4_moe_int_hdmd_inverse_row(const TriPiV4Moe *m, float *x, int K);
const float *v4_moe_int_hdmd_prep_head_row(TriPiV4Moe *m, const float *h_in, float *tmp_buf, int H);

void v4_moe_int_shortconv_run(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int l_w, int l, int n, int pos0
);
void v4_moe_int_gdn_run_conv_silu(TriPiV4Moe *m, const TriPiV4MoeLayer *L, int layer, int n, int gdn_c);
void v4_moe_int_gdn_l2norm_qk(
    float *qkv, int n, int NK, int DK, int gdn_c, float eps, float *kq_out_opt
);
void v4_moe_int_gdn_l2norm_qk_parallel(
    TriPiRuntime *rt, float *qkv, int n, int NK, int DK, int gdn_c, float eps, float *kq_out_opt
);
void v4_moe_int_gdn_gate_parallel(TriPiV4Moe *m, float *out, const float *z, int count);
void v4_moe_int_gdn_run_recurrence_impl(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int layer, int n,
    int NK, int NV, int DK, int DV, int gdn_c, int defer_gate, const float *kq_all
);
void v4_moe_int_gdn_run_recurrence(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int layer, int n,
    int NK, int NV, int DK, int DV, int gdn_c
);
void v4_moe_int_gdn_run_recurrence_slot(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int layer, int n,
    int NK, int NV, int DK, int DV, int gdn_c,
    const float *S_in, float *S_out,
    const float *qkv, const float *z_all, const float *alpha, const float *beta, float *out_all
);
void v4_moe_int_gdn_replay_state(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, float *S_base, int n,
    int NK, int NV, int DK, int DV, int gdn_c,
    const float *qkv, const float *alpha, const float *beta, const int32_t *node_path_opt
);

void v4_moe_int_zaya_cca_run(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int l_w, int l, int n, int pos0
);
void v4_moe_int_zaya_route_tokens(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, int li, const float *x_in,
    int n, int32_t *top_ids, float *top_wts
);
void v4_moe_int_zaya_apply_res_scale_in(TriPiV4Moe *m, int n);

void v4_moe_int_loopres_free_buffers(TriPiV4Moe *m);
void v4_moe_int_shrink_virtual_states(TriPiV4Moe *m);

/* From tripi_v4_moe.c: KV-page, routing, M=1 experts, chunk forward */
void v4_moe_int_kv_page_invalidate_layer(TriPiV4Moe *m, int l);
void v4_moe_int_kv_page_invalidate_all(TriPiV4Moe *m);
void v4_moe_int_kv_page_note_kv_write(TriPiV4Moe *m, int l, int pos0, int n);
void v4_moe_int_kv_page_run_attn(
    TriPiV4Moe *m, int l, int l_w, const TriPiV4MoeLayer *L, int n,
    const TriPiV4AttnParams *ap, int ss_mode
);
void v4_moe_int_route_tokens(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L, const float *x_in,
    int n, int32_t *top_ids, float *top_wts
);
int  v4_moe_int_run_m1_experts(
    TriPiV4Moe *m, const TriPiV4MoeLayer *L,
    const int32_t *top_ids, const float *top_wts, int topk
);
void v4_moe_int_reduce_m1_acc(float *dst, const float *thr_acc, int topk, int H);
void v4_moe_int_forward_chunk_ex(
    TriPiV4Moe *m, const int32_t *ids, const float *embeds_opt, int n, int pos0
);

/* From tripi_v4_spec.c: SoloSpec LoRA & spec capture/snapshot lifecycle */
void v4_moe_int_free_spec_and_snap(TriPiV4Moe *m, int n_slots);
int  v4_moe_int_ensure_spec_capture(TriPiV4Moe *m, int M_tok);
void v4_moe_int_apply_solospec_lora(
    TriPiV4Moe *m, int layer, const float *o_in, int wo_k, int n, float *dst, int dst_stride
);

#endif /* TRIPI_V4_MOE_INTERNAL_H */
