/*
 * tripi_v4_families.h - Explicit Handle-Based Model Family, Attention, Packer,
 *                       and Stochastic Verification APIs for libtripi_v4.
 *
 * NOTE: Intentionally NOT included by tripi_v4.h so tripi_v4.h remains 100%
 * standalone for PUB_HDRS. Every stateful operation takes an explicit
 * TriPiRuntime * or family handle (TriPiV4Dense *, TriPiV4Moe *, TriPiV4Q4 *,
 * TriPiV4GptOss *, TriPiV4Eagle3 *) as its first parameter — ZERO globals,
 * ZERO TLS bindings, ZERO singleton pools.
 */
#ifndef TRIPI_V4_FAMILIES_H
#define TRIPI_V4_FAMILIES_H

#include <stddef.h>
#include <stdint.h>

#include "tripi_v4.h"
#include "tripi_lora_types.h"
#include "tripi_stream.h"
#include "tripi_stream_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

/* ----------------------------------------------------------------------------
 * Prepacked Weight Format Codes (extending GGML 0..39, 42, 142):
 *   100 = prepacked Q8_i8mm4 (272 B / 4x64, SMMLA)
 *   102 = prepacked Q4_g32   (160 B / 4x64, USMMLA, lossless Q4_K)
 *   104 = prepacked Q3K_FAST (464 B / 4x256, 4-row interleaved Q3_K)
 *   106 = prepacked IQ1M_FAST(304 B / 4x256, 4-row interleaved IQ1_M)
 * ---------------------------------------------------------------------------- */
#define TRIPI_V4_FMT_Q8_I8MM4   100
#define TRIPI_V4_FMT_Q4_G32     102
#define TRIPI_V4_FMT_Q3K_FAST   104
#define TRIPI_V4_FMT_IQ1M_FAST  106

/* PrismML Hadamard Activation Rotation Bitmasks */
#define TRIPI_V4_HDMD_WQ     (1u << 0)
#define TRIPI_V4_HDMD_WK     (1u << 1)
#define TRIPI_V4_HDMD_WV     (1u << 2)
#define TRIPI_V4_HDMD_WO     (1u << 3)
#define TRIPI_V4_HDMD_GATE   (1u << 4)
#define TRIPI_V4_HDMD_UP     (1u << 5)
#define TRIPI_V4_HDMD_DOWN   (1u << 6)
#define TRIPI_V4_HDMD_OUTPUT (1u << 7)
#define TRIPI_V4_HDMD_EMBD   (1u << 8)

/* Opaque Explicit Family Handles */
typedef struct TriPiV4Dense   TriPiV4Dense;
typedef struct TriPiV4Moe     TriPiV4Moe;
typedef struct TriPiV4Q4      TriPiV4Q4;
typedef struct TriPiV4GptOss  TriPiV4GptOss;
typedef struct TriPiV4Eagle3  TriPiV4Eagle3;

/* Shared Telemetry, Offload, Routing & Streaming Descriptors */
typedef struct {
    int32_t distinct_npu_experts;
    int32_t npu_assignments;
    int32_t s_run;
    int32_t s_bucket;
    float   assignment_utilization;
} TriPiV4NpuPrepTelemetry;

typedef struct {
    uint64_t layers_exec;
    uint64_t tokens_exec;
    uint64_t unique_experts_sum;
    uint64_t expert_bytes_sum;
    uint64_t calls;
    uint64_t commit_full_accept;
    uint64_t commit_fast_replay;
    uint64_t commit_full_fallback;
    double   verify_body_s;
    double   verify_head_s;
} TriPiV4MoeProf;

typedef struct {
    uint16_t expert_id;
    uint16_t prob_q15;
} TriPiV4TransitionEntry;

/* Optional async Mali-G720 Shared-Expert offload hooks (zero link-time Vulkan coupling) */
typedef int (*TriPiV4GpuShexpSubmitFn)(int layer, const float *h_in, int M);
typedef int (*TriPiV4GpuShexpWaitAddFn)(int M, float *out_accum);

/* ============================================================================
 * 1. Weight Packers, Row Dequantizers, BF16 Linear, FWHT, NPU Cache & Verify
 *    (TriPiV4Pack & TriPiV4StochasticVerify)
 * ============================================================================ */

/* Stateless weight layout packers */
void tripi_v4_pack_q4k_to_q4g32(const uint8_t *q4k_src, int N, int K, uint8_t *dst);
void tripi_v4_pack_q5k_to_q8i8mm4(const uint8_t *q5k_src, int N, int K, uint8_t *dst);
void tripi_v4_pack_q6k_to_q8i8mm4(const uint8_t *q6k_src, int N, int K, uint8_t *dst);
void tripi_v4_pack_q8_0_to_q8i8mm4(const uint8_t *q8_src, int N, int K, uint8_t *dst);
void tripi_v4_pack_ggml_to_q8i8mm4(const uint8_t *src, int ggml_type, int N, int K, uint8_t *dst);
void tripi_v4_pack_q3k_to_q3kfast(const uint8_t *q3k_src, int N, int K, uint8_t *dst);
void tripi_v4_pack_iq1m_to_iq1mfast(const uint8_t *iq1m_src, int N, int K, uint8_t *dst);

/* Runtime-parameterized linear / quant / row conversion / FWHT / NPU cache helpers */
void   tripi_v4_bf16_linear(TriPiRuntime *rt, const uint16_t *w_bf16, int N, int K, int M, const float *x, float *y);
double tripi_v4_test_matvec(TriPiRuntime *rt, const uint8_t *w, int w_fmt, int N, int K, const float *x, float *y, int reps);
double tripi_v4_test_matmul(TriPiRuntime *rt, const uint8_t *w, int w_fmt, int N, int K, int M, const float *x, float *y, int reps);

int  tripi_v4_row_type_supported(int ggml_type, int K);
void tripi_v4_dequant_rows_f32(
    TriPiRuntime *rt, const uint8_t *src, int type,
    const int32_t *row_ids, int n_rows, int K, float *out_f32
);
int  tripi_v4_dequant_rows_to_q8(
    TriPiRuntime *rt, const uint8_t *src, int type,
    const int32_t *row_ids, int n_rows, int K, int8_t *out_q, uint16_t *out_d
);
int  tripi_v4_dequant_rows_to_q8_f32s(
    TriPiRuntime *rt, const uint8_t *src, int type,
    const int32_t *row_ids, int n_rows, int K, int8_t *out_q, float *out_d
);
int  tripi_v4_bf16_to_q8(
    TriPiRuntime *rt, const uint16_t *src,
    const int32_t *row_ids, int n_rows, int K, int8_t *out_q, uint16_t *out_d
);
void tripi_v4_fwht_rows_f32(
    TriPiRuntime *rt, float *x, int n_rows, int K, int block_size, const float *signs_opt
);

/* Zhouyi V3 NPU DDR <-> Cortex-A720 cache-coherent bridge (safe no-op on non-ARM64 hosts) */
void tripi_v4_npu_inval(TriPiRuntime *rt, void *ptr, size_t nbytes);
void tripi_v4_npu_clean(TriPiRuntime *rt, void *ptr, size_t nbytes);
void tripi_v4_npu_add_f32(TriPiRuntime *rt, float *npu_va, const float *cpu_src, int n_elems);

/* Vectorized Batched Stochastic Speculative Verify (oMLX PR #6203 C/NEON analog) */
int tripi_v4_verify_stochastic_batch_f16(
    TriPiRuntime   *rt,
    int B, int V, int K_stride, int K_max, int Q_width,
    const uint16_t *logits_f16,
    const int32_t  *k_draft,
    const int32_t  *draft_toks,
    const int32_t  *draft_q_ids_opt,
    const float    *draft_q_probs_opt,
    const float    *temps,
    const int32_t  *top_ks,
    const float    *top_ps,
    uint64_t       *rng_states,
    int32_t        *out_n_accepted,
    int32_t        *out_bonus_tok
);
int tripi_v4_verify_stochastic_batch_f32(
    TriPiRuntime   *rt,
    int B, int V, int K_stride, int K_max, int Q_width,
    const float    *logits_f32,
    const int32_t  *k_draft,
    const int32_t  *draft_toks,
    const int32_t  *draft_q_ids_opt,
    const float    *draft_q_probs_opt,
    const float    *temps,
    const int32_t  *top_ks,
    const float    *top_ps,
    uint64_t       *rng_states,
    int32_t        *out_n_accepted,
    int32_t        *out_bonus_tok
);

/* ============================================================================
 * 2. Attention & Flash-Decode (TriPiV4Attn)
 * ============================================================================ */

typedef struct TriPiV4AttnParams {
    const float   *q_all;         /* [M, q_stride ? q_stride : NH * HD] */
    const void    *k_cache;       /* [cap, NKV, k_head_bytes] */
    const void    *v_cache;       /* [cap, NKV, v_head_bytes] */
    float         *out_all;       /* [M, NH * HD] */
    int            NH;
    int            NKV;
    int            HD;
    int            M;
    int            pos0;
    int            swa_window;
    float          scale;
    int            kv_sinks;      /* permanent sink prefix [0..kv_sinks) when SWA active */
    int            q_stride;      /* 0 => NH * HD contiguous; >0 => strided Q row */
    int            attn_mode;     /* 0 = causal, 1 = all-visible [0..pos0+M), 2 = custom block_mask */
    const uint8_t *block_mask;    /* [M * bm_stride] when attn_mode == 2 */
    int            bm_stride;
    int            kv_type;       /* TriPiKvFormat for K (0=F16, 1=Q8_0, 2=Q4_0, 3=HAD4, 4=HAD3) */
    int            v_kv_type;     /* <0 => same as kv_type; else TriPiKvFormat for V (supports K8V4_HAD!) */
    int            kv_ring_cap;   /* 0 = linear, >0 = physically bounded ring capacity */
    int            kv_ring_sinks; /* permanent sink prefix preserved in [0..kv_ring_sinks) */
    int            kv_min_pos;    /* skip KV positions < kv_min_pos; 0 = attend from position 0 */
} TriPiV4AttnParams;

int tripi_v4_attn_f16_run(
    TriPiRuntime *rt,
    const float *q_all, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_all, int NH, int NKV, int HD, int M, int pos0,
    int swa_window, float scale, int kv_sinks, int q_stride
);
int tripi_v4_attn_f16_run_masked(
    TriPiRuntime *rt,
    const float *q_all, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_all, int NH, int NKV, int HD, int M, int pos0,
    int swa_window, float scale, int kv_sinks, int q_stride,
    int attn_mode, const uint8_t *block_mask
);
int tripi_v4_attn_run(TriPiRuntime *rt, const TriPiV4AttnParams *params);
int tripi_v4_attn_run_ws(TriPiRuntime *rt, TriPiWorkspace *ws, const TriPiV4AttnParams *params);
int tripi_v4_attn_run_m1_paged(
    TriPiRuntime *rt, const TriPiV4AttnParams *params,
    const uint32_t *selected_full_pages, uint32_t n_selected_full
);

/* ============================================================================
 * 3. Family 1: Dense GQA Transformer (ERNIE-4.5-0.3B, Llama, Qwen2/3 Dense)
 * ============================================================================ */

typedef struct {
    const float   *attn_norm;   /* [H] */
    const float   *ffn_norm;    /* [H] */
    const float   *q_norm;      /* [HD] or NULL */
    const float   *k_norm;      /* [HD] or NULL */

    /* Decode weights (native GGUF or prepacked) */
    const uint8_t *wq, *wk, *wv, *wo;
    int32_t        tq, tk, tv, to;
    const uint8_t *wgate, *wup, *wdown;
    int32_t        tgate, tup, tdown;

    /* Optional prefill-optimized USMMLA/SMMLA weights (NULL = use decode weights) */
    const uint8_t *wqkv_pf;     /* fused [NH*HD + 2*NKV*HD, H] */
    int32_t        tqkv_pf;
    const uint8_t *wo_pf;
    int32_t        to_pf;
    const uint8_t *wgu_pf;      /* fused [2*FF, H] */
    int32_t        tgu_pf;
    const uint8_t *wdown_pf;
    int32_t        tdown_pf;
} TriPiV4DenseLayer;

typedef struct {
    int32_t nl, H, NH, NKV, HD, FF, vocab, tmax;
    int32_t rope_type;          /* 0 = NORM (interleaved pairs), 1 = NEOX (split-half) */
    float   eps;
    float   rope_theta;
    const uint8_t *tok_embd;
    int32_t        tok_embd_type;
    const float   *out_norm;
    const uint8_t *output_w;
    int32_t        output_type;
    const uint8_t *output_w_pf;
    int32_t        output_pf_type;
    const TriPiV4DenseLayer *layers;
} TriPiV4DenseSpec;

int     tripi_v4_dense_create(TriPiRuntime *rt, const TriPiV4DenseSpec *spec, TriPiV4Dense **out);
void    tripi_v4_dense_destroy(TriPiV4Dense *d);
int     tripi_v4_dense_set_lora(TriPiV4Dense *d, const TriPiLoraSpec *spec);
int     tripi_v4_dense_set_lora_scale(TriPiV4Dense *d, float scale_mult);
void    tripi_v4_dense_reset_kv(TriPiV4Dense *d);
int32_t tripi_v4_dense_prefill(TriPiV4Dense *d, const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head);
int32_t tripi_v4_dense_prefill_embeds(
    TriPiV4Dense *d, const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_opt, int do_head
);
int32_t tripi_v4_dense_step(
    TriPiV4Dense *d, int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val
);
void    tripi_v4_dense_body_step(TriPiV4Dense *d, int32_t tok, int pos, float *out_x_raw, float *out_h_norm);
void    tripi_v4_dense_head_slice(
    TriPiV4Dense *d, const float *h_normed, int r0, int r1, float *out_val, int32_t *out_id
);
void    tripi_v4_dense_logits(TriPiV4Dense *d, const float *h_normed, float *out_logits);

/* ============================================================================
 * 4. Family 2: MoE / ShortConv / GDN / LoopRes / Relay / Loop / ZAYA / Glimmer
 * ============================================================================ */

typedef struct {
    const float   *attn_norm;
    const float   *ffn_norm;
    const float   *post_attn_norm;
    const float   *post_ffw_norm;
    const float   *q_norm;
    const float   *k_norm;
    const float   *router_w;
    const float   *router_bias;

    /* Attention OR ShortConv OR Gated DeltaNet OR Zaya CCA mixer weights */
    int32_t        is_conv;       /* 0 = GQA, 1 = ShortConv, 2 = GDN, 3 = Zaya CCA */
    const uint8_t *wq, *wk, *wv, *wo;
    int32_t        tq, tk, tv, to;
    const uint8_t *wq_pf, *wk_pf, *wv_pf, *wo_pf;
    int32_t        tq_pf, tk_pf, tv_pf, to_pf;
    const uint8_t *wattn_gate;
    int32_t        tattn_gate;
    const uint8_t *wattn_gate_pf;
    int32_t        tattn_gate_pf;
    const float   *conv_w;

    /* Zaya1.5 CCA + Residual Scaling + Nonlinear Cross-Layer EDA Router */
    const float   *cca_conv_dw_b;
    const float   *cca_conv_grp_w;
    const float   *cca_conv_grp_b;
    const float   *cca_temp;
    const float   *attn_res_hs;
    const float   *attn_res_s;
    const float   *attn_res_b;
    const float   *ffn_res_hs;
    const float   *ffn_res_s;
    const float   *ffn_res_b;
    const float   *router_inp_b;
    const float   *router_eda;
    const float   *router_norm;
    const float   *router_fc1_w;
    const float   *router_fc1_b;
    const float   *router_fc2_w;
    const float   *router_fc2_b;
    const float   *router_out_w;

    /* Gated DeltaNet extra parameters (is_conv == 2) */
    const uint8_t *ssm_alpha_w;
    const uint8_t *ssm_beta_w;
    int32_t        t_alpha, t_beta;
    const float   *ssm_a;
    const float   *ssm_dt_bias;
    const float   *ssm_norm;

    /* Dense FFN OR MoE experts */
    int32_t        is_dense_ffn;
    const uint8_t *wgate_exps;
    const uint8_t *wup_exps;
    const uint8_t *wdown_exps;
    int32_t        tgate, tup, tdown;
    uint64_t       gate_stride, up_stride, down_stride;
    const uint8_t *wgate_pf_exps;
    const uint8_t *wup_pf_exps;
    const uint8_t *wdown_pf_exps;
    int32_t        tgate_pf, tup_pf, tdown_pf;
    uint64_t       gate_pf_stride, up_pf_stride, down_pf_stride;

    /* Optional Gated Shared Expert */
    int32_t        shexp_ff;
    const float   *shexp_gate_inp;
    const uint8_t *wshexp_gate, *wshexp_up, *wshexp_down;
    int32_t        tshexp_gate, tshexp_up, tshexp_down;
    const uint8_t *wshexp_gate_pf, *wshexp_up_pf, *wshexp_down_pf;
    int32_t        tshexp_gate_pf, tshexp_up_pf, tshexp_down_pf;

    int32_t        is_swa;
    int32_t        use_rope;
    int32_t        ff_exp;
} TriPiV4MoeLayer;

typedef struct {
    int32_t nl, H, NH, NKV, HD, NE, TOPK, FF, vocab, tmax;
    int32_t rope_type;
    int32_t pre_attn_router;
    int32_t act_type;             /* 0 = SiLU (SwiGLU), 1 = ReLU */
    int32_t norm_topk_prob;
    int32_t router_func;          /* 0 = softmax, 1 = sigmoid */
    int32_t swa_window;
    int32_t rope_dim;
    int32_t attn_q_gated;         /* 0=std, 1=Qwen3.5/Quokka, 2=MiniCPM5, 3=LFM3 */
    int32_t gdn_nk, gdn_nv, gdn_dk, gdn_dv, gdn_dconv;
    int32_t shortconv_l_cache;
    int32_t relay_after_layer;
    int32_t num_loops;
    int32_t skip_loop_final_norm;
    int32_t router_type;          /* 0 = linear, 1 = Zaya1.5 EDA router */
    int32_t router_hidden;
    float   eps;
    float   rope_theta;
    float   rope_theta_swa;
    float   expert_weights_scale;
    const float   *rope_freq_factors;
    const uint8_t *relay_w;
    int32_t        relay_type;
    const float   *relay_b;
    const float   *res_scale_in_w;
    const float   *res_scale_in_b;
    const uint8_t *tok_embd;
    int32_t        tok_embd_type;
    const float   *out_norm;
    const uint8_t *output_w;
    int32_t        output_type;
    const TriPiV4MoeLayer *layers;
    int32_t        embd_rms_norm;
    float          post_norm_eps;
    float          logit_scale;
    float          final_logit_softcapping;
} TriPiV4MoeSpec;

typedef struct {
    int32_t num_loops;
    int32_t max_loops;
    int32_t loop_start;
    int32_t loop_end;
    int32_t window;
    int32_t include_prelude;
    int32_t query_rank;
    int32_t exit_attn;
    int32_t num_heads;
    int32_t granularity_loop;
    const float *norm_key;
    const float *norm_query;
    const float *k_loop;
    const float *w_pseudo;
    const float *rel_bias;
    const float *a_q;
    const float *b_q;
} TriPiV4LoopResSpec;

typedef struct {
    int32_t active;
    int32_t num_loops;
    int32_t max_loops;
    int32_t loop_start;
    int32_t loop_end;
    int32_t num_sb;
    int32_t window;
    int32_t include_prelude;
    int32_t query_rank;
    int32_t exit_attn;
    int32_t num_heads;
    int32_t granularity_loop;
    int32_t nl_mem;
    int32_t bank_cap;
} TriPiV4LoopResInfo;

typedef struct {
    const float   *enorm;
    const float   *hnorm;
    const uint8_t *eh_proj;
    int32_t        t_eh_proj;
    const float   *attn_norm;
    const float   *ffn_norm;
    const float   *q_norm;
    const float   *k_norm;
    const float   *shared_head_norm;
    const uint8_t *wq, *wk, *wv, *wo;
    int32_t        tq, tk, tv, to;
    const uint8_t *wgate, *wup, *wdown;
    int32_t        tgate, tup, tdown;
    int32_t        ff;
    const uint8_t *head_w_opt;
    int32_t        head_type_opt;
    int32_t        head_use_hdmd;
} TriPiV4MoeMtpSpec;

int     tripi_v4_moe_create(TriPiRuntime *rt, const TriPiV4MoeSpec *spec, TriPiV4Moe **out);
int     tripi_v4_moe_create_kv(
    TriPiRuntime *rt, const TriPiV4MoeSpec *spec,
    int kv_type, int kv_window, int kv_sinks, TriPiV4Moe **out
);
void    tripi_v4_moe_destroy(TriPiV4Moe *m);
void    tripi_v4_moe_reset_kv(TriPiV4Moe *m);
int     tripi_v4_moe_set_mrope(TriPiV4Moe *m, const int32_t *pos_3xn, int n_pos, int rope_delta, const int32_t sec[3]);
void    tripi_v4_moe_clear_mrope(TriPiV4Moe *m);
int     tripi_v4_moe_set_lora(TriPiV4Moe *m, const TriPiLoraSpec *spec);
int     tripi_v4_moe_set_lora_scale(TriPiV4Moe *m, float scale_mult);

int32_t tripi_v4_moe_prefill(TriPiV4Moe *m, const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head);
int32_t tripi_v4_moe_prefill_embeds(
    TriPiV4Moe *m, const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_opt, int do_head
);
int     tripi_v4_moe_prefill_all_h(TriPiV4Moe *m, const int32_t *ids, int n, int pos0, float *out_all_h);
int32_t tripi_v4_moe_step(
    TriPiV4Moe *m, int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val
);
void    tripi_v4_moe_body_step(TriPiV4Moe *m, int32_t tok, int pos, float *out_x_raw, float *out_h_norm);
void    tripi_v4_moe_run_experts_batch(
    TriPiV4Moe *m, int layer, const float *m_in, int n_tok,
    const int32_t *top_ids, const float *top_wts,
    int exp_lo, int exp_hi, float *out_accum
);
void    tripi_v4_moe_head_slice(
    TriPiV4Moe *m, const float *h_normed, int r0, int r1, float *out_val, int32_t *out_id
);
void    tripi_v4_moe_head_batch_slice(
    TriPiV4Moe *m, const float *h_all, int M_tok, int r0, int r1, float *out_vals, int32_t *out_ids
);
void    tripi_v4_moe_prep_head_rows(TriPiV4Moe *m, const float *h_normed, int M_tok, float *out_h_rot);
void    tripi_v4_moe_head_batch_topk(
    TriPiV4Moe *m, const float *h_all, int M_tok, int K, int mask_id,
    int32_t *out_ids, float *out_logp, float *out_lse_opt
);
void    tripi_v4_moe_head_batch_argmax(TriPiV4Moe *m, const float *h_all, int M_tok, int32_t *out_ids);
void    tripi_v4_moe_head_batch_logits_f16(TriPiV4Moe *m, const float *h_all, int M_tok, uint16_t *out_logits_f16);
void    tripi_v4_moe_logits(TriPiV4Moe *m, const float *h_normed, float *out_logits);

void    tripi_v4_moe_set_kv_f16(TriPiV4Moe *m, int layer, int pos0, int n, const uint16_t *k_f16, const uint16_t *v_f16);
void    tripi_v4_moe_get_kv_f16(TriPiV4Moe *m, int layer, int pos0, int n, uint16_t *k_f16, uint16_t *v_f16);
int     tripi_v4_moe_set_kv_f16_checked(TriPiV4Moe *m, int layer, int pos0, int n, const uint16_t *k_f16, const uint16_t *v_f16);
int     tripi_v4_moe_get_kv_f16_checked(TriPiV4Moe *m, int layer, int pos0, int n, uint16_t *k_f16, uint16_t *v_f16);
void    tripi_v4_moe_import_npu_kv_f32(TriPiV4Moe *m, int layer, int pos0, int n, const float *k_va, const float *v_va);

typedef struct {
    int32_t injected_tokens;
    int32_t n_layers_written;
    double  dequant_ms;
    double  inject_ms;
} TriPiV4MoeMkkvInjectStats;

struct TriPiMkkvHydratedPage;

int     tripi_v4_moe_set_mkkv_model_fp(TriPiV4Moe *m, const char *model_fp);
const char *tripi_v4_moe_mkkv_model_fp(const TriPiV4Moe *m);
int     tripi_v4_moe_kv_min_pos(const TriPiV4Moe *m);
int     tripi_v4_moe_seq_pos(const TriPiV4Moe *m);
int     tripi_v4_moe_capture_mkkv_v2(
    TriPiV4Moe *m, uint8_t scope_id, const uint8_t *layer_quants_v2, int32_t n_tokens,
    uint8_t **out_blob, size_t *out_len, char *err, size_t err_cap
);
int     tripi_v4_moe_inject_mkkv_v2(
    TriPiV4Moe *m, const uint8_t *blob, size_t blob_len, int32_t pos_offset,
    const char *model_fp, TriPiV4MoeMkkvInjectStats *out_stats, char *err, size_t err_cap
);
int     tripi_v4_moe_inject_mkkv_v2_ex(
    TriPiV4Moe *m, const uint8_t *blob, size_t blob_len, int32_t pos_offset,
    int64_t captured_token_origin, const char *model_fp,
    TriPiV4MoeMkkvInjectStats *out_stats, char *err, size_t err_cap
);
int     tripi_v4_moe_inject_mkkv_hydrated(
    TriPiV4Moe *m, const struct TriPiMkkvHydratedPage *hp, int32_t pos_offset,
    TriPiV4MoeMkkvInjectStats *out_stats, char *err, size_t err_cap
);

int     tripi_v4_moe_hybrid_prep(
    TriPiV4Moe *m, int layer, int n, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    const float *x1_va, const float *rlog_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts, float *out_h_norm
);
void    tripi_v4_moe_embed_batch(TriPiV4Moe *m, const int32_t *ids, int n);
void    tripi_v4_moe_embed_override(TriPiV4Moe *m, const float *embeds, int n);
int     tripi_v4_moe_cpu_attn_prep_npu(
    TriPiV4Moe *m, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    float *npu_x1_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
);
int     tripi_v4_moe_cpu_layer_prep_npu(
    TriPiV4Moe *m, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    int copy_normed, float *npu_in_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
);
int     tripi_v4_moe_cpu_layer_prep_npu_ex(
    TriPiV4Moe *m, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    int copy_normed, const int32_t *s_ladder, int n_ladder,
    float *npu_in_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts,
    TriPiV4NpuPrepTelemetry *tel_out
);
void    tripi_v4_moe_run_cpu_exps_cur(
    TriPiV4Moe *m, int layer, int n, const int32_t *top_ids, const float *top_wts, int exp_lo, int exp_hi
);
void    tripi_v4_moe_merge_npu_xb(TriPiV4Moe *m, int n, const float *npu_xb_va);
void    tripi_v4_moe_merge_npu_delta(TriPiV4Moe *m, int n, const float *npu_delta_va);
void    tripi_v4_moe_merge_npu_delta_layer(TriPiV4Moe *m, int layer, int n, const float *npu_delta_va);
void    tripi_v4_moe_merge_npu_delta_folded(TriPiV4Moe *m, int n, int g_fold, const float *npu_delta_va);
void    tripi_v4_moe_get_last_x(TriPiV4Moe *m, int n, float *out_x_raw, float *out_h_norm);
void    tripi_v4_moe_apply_relay_if_needed(TriPiV4Moe *m, int l_w, int n);
void    tripi_v4_moe_apply_inter_loop_norm(TriPiV4Moe *m, int n);
int     tripi_v4_moe_num_loops(const TriPiV4Moe *m);
int     tripi_v4_moe_skip_loop_final_norm(const TriPiV4Moe *m);
void    tripi_v4_moe_set_zaya_canvas(TriPiV4Moe *m, int canvas_start, int canvas_rows, int anchor_row);
void    tripi_v4_moe_zaya_commit_cca(TriPiV4Moe *m, int n_acc);

void     tripi_v4_moe_set_routing(
    TriPiV4Moe *m, int topk_override, int wyn_mode, float global_alpha,
    int shared_block_routing, int skip_stride
);
void     tripi_v4_moe_set_bounded_kv(TriPiV4Moe *m, int window, int sinks);
int      tripi_v4_moe_configure_kv(TriPiV4Moe *m, int kv_type, int window, int sinks);
int      tripi_v4_moe_get_kv_type(const TriPiV4Moe *m);
uint64_t tripi_v4_moe_get_kv_bytes(const TriPiV4Moe *m);

void    tripi_v4_moe_reset_prof(TriPiV4Moe *m);
void    tripi_v4_moe_get_prof(const TriPiV4Moe *m, TriPiV4MoeProf *out);

void    tripi_v4_moe_set_aux_layers(TriPiV4Moe *m, const int32_t *layer_ids, int n_aux);
int     tripi_v4_moe_get_aux(const TriPiV4Moe *m, float *out_aux, int n_rows);
void    tripi_v4_moe_set_next_verify_keep_rows(TriPiV4Moe *m, int keep_rows);
void    tripi_v4_moe_verify_batch(
    TriPiV4Moe *m, const int32_t *ids, int M_tok, int pos0,
    int32_t *out_argmax, float *out_h_norm_opt
);
void    tripi_v4_moe_snapshot_state(TriPiV4Moe *m);
void    tripi_v4_moe_restore_state(TriPiV4Moe *m);
void    tripi_v4_moe_commit_spec_state(
    TriPiV4Moe *m, const int32_t *accepted_ids, int pos0, int n_acc, int M_verified
);
int     tripi_v4_moe_set_solospec_lora(
    TriPiV4Moe *m, int nl, int rank, int wo_k, float scale, int fmt,
    const uint8_t *const *lora_a, const uint8_t *const *lora_b
);
void    tripi_v4_moe_set_solospec_lora_rows(TriPiV4Moe *m, int row0, int row1);
int     tripi_v4_moe_set_solospec_mask(
    TriPiV4Moe *m, int attn_mode, int n_rows,
    const uint8_t *block_mask, const int32_t *pos_ids, const int32_t *gdn_parents
);
void    tripi_v4_moe_commit_spec_path(TriPiV4Moe *m, const int32_t *node_path, int pos0, int path_len);

void    tripi_v4_moe_set_hadamard(
    TriPiV4Moe *m, int block_size, int gdn_v_grouped, uint32_t global_mask,
    const uint32_t *layer_masks, int nl,
    int n_sign_widths, const int32_t *sign_widths, const float *const *sign_ptrs
);

/* 3-Way Cooperative Dense FFN Hooks (Qwen3.8-27B & Ternary-Bonsai-2.5-27B) */
int     tripi_v4_moe_set_spec_capture(TriPiV4Moe *m, int enable, int M_tok);
void    tripi_v4_moe_dense_attn_prep(TriPiV4Moe *m, int layer, int n, int pos0, float *npu_hin_va, float *gpu_hin_opt);
void    tripi_v4_moe_dense_attn_start(TriPiV4Moe *m, int layer, int n, int pos0, float *npu_hin_va);
void    tripi_v4_moe_dense_attn_cpu(TriPiV4Moe *m, int layer, int n, int pos0, int attn_npu);
void    tripi_v4_moe_dense_attn_finish_prep(
    TriPiV4Moe *m, int layer, int n, int pos0, int attn_npu, const float *npu_aout_va, float *npu_hin_va
);
void    tripi_v4_moe_dense_attn_finish_pre_wo(
    TriPiV4Moe *m, int layer, int n, int pos0, int attn_npu, const float *npu_aout_va, float *npu_hin_va
);
void    tripi_v4_moe_dense_attn_wo_cpu(TriPiV4Moe *m, int layer, int n, int wo_npu);
void    tripi_v4_moe_dense_attn_wo_merge_prep(
    TriPiV4Moe *m, int layer, int n, int wo_npu, const float *npu_wo_va, float *npu_hin_va
);
void    tripi_v4_moe_dense_ffn_slice(TriPiV4Moe *m, int layer, int n, int ff_lo, int ff_hi);
void    tripi_v4_moe_dense_merge(TriPiV4Moe *m, int n, const float *npu_dout_va, const float *gpu_dout_opt);
void    tripi_v4_moe_dense_merge_layer(TriPiV4Moe *m, int layer, int n, const float *npu_dout_va, const float *gpu_dout_opt);
void    tripi_v4_moe_capture_final_aux(TriPiV4Moe *m, int n);
void    tripi_v4_moe_capture_aux_at(TriPiV4Moe *m, int aux_id, int n);
void    tripi_v4_moe_get_all_h_norm(TriPiV4Moe *m, int n, float *out_h_norm);

/* LoopRes Recurrent-Depth Routing */
int     tripi_v4_moe_set_loopres(TriPiV4Moe *m, const TriPiV4LoopResSpec *spec);
void    tripi_v4_moe_get_loopres_info(const TriPiV4Moe *m, TriPiV4LoopResInfo *out);
int     tripi_v4_moe_loopres_store_bank(TriPiV4Moe *m, int slot, int n);
int     tripi_v4_moe_loopres_route(TriPiV4Moe *m, int pass_idx, int site_idx, int n);

/* Native 1-Layer MTP Drafter */
int     tripi_v4_moe_mtp_init(TriPiV4Moe *m, const TriPiV4MoeMtpSpec *spec);
void    tripi_v4_moe_mtp_free(TriPiV4Moe *m);
void    tripi_v4_moe_mtp_reset_kv(TriPiV4Moe *m);
int32_t tripi_v4_moe_mtp_step(
    TriPiV4Moe *m, const int32_t *toks, const float *h_in, int n, int pos0, int do_head, float *out_h_opt
);
void    tripi_v4_moe_mtp_append_kv(TriPiV4Moe *m, const int32_t *toks, const float *h_in, int n, int pos0);

/* Continuous Batched B=1..8 Multi-Slot MoE Decode, Prefill & Rollback */
void    tripi_v4_moe_slot_free_all(TriPiV4Moe *m);
int     tripi_v4_moe_slot_ensure(TriPiV4Moe *m, int slot_id, int min_cap, int need_spec);
int     tripi_v4_moe_slot_reset(TriPiV4Moe *m, int slot_id);
int     tripi_v4_moe_slot_copy(TriPiV4Moe *m, int dst_slot, int src_slot);
int     tripi_v4_moe_slot_save(TriPiV4Moe *m, int slot_id, int n_pos);
int     tripi_v4_moe_slot_get_pos(const TriPiV4Moe *m, int slot_id);
size_t  tripi_v4_moe_slot_serialized_size(const TriPiV4Moe *m, int slot_id);
int     tripi_v4_moe_slot_serialize(const TriPiV4Moe *m, int slot_id, void *buf, size_t buf_cap, size_t *out_bytes);
int     tripi_v4_moe_slot_deserialize(TriPiV4Moe *m, int slot_id, const void *buf, size_t len, int *out_n_pos);
int     tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *slot_ids);
int     tripi_v4_moe_batch_commit(
    TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s,
    const int32_t *n_accs, const int32_t *m_vers
);
int     tripi_v4_moe_batch_forward(
    TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax_opt, float *out_h_final_opt
);
int     tripi_v4_moe_batch_begin(
    TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify
);
void    tripi_v4_moe_batch_attn_prep(
    TriPiV4Moe *m, int layer, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    int is_verify, float *npu_hin_va
);
void    tripi_v4_moe_batch_end(
    TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    int is_verify, int emit_all_h, float *out_h_final_opt, int32_t *out_argmax_opt
);

/* GPU Shared-Expert & NVMe Tiered Streaming Hooks */
void    tripi_v4_moe_set_gpu_shexp(
    TriPiV4Moe *m, TriPiV4GpuShexpSubmitFn submit_fn, TriPiV4GpuShexpWaitAddFn wait_add_fn, int min_m, int max_m
);
void    tripi_v4_moe_set_stream_store(TriPiV4Moe *m, TriPiStreamStore *store, int prefetch_mode, int prefill_bypass);
int     tripi_v4_moe_set_transition_table(
    TriPiV4Moe *m, const TriPiV4TransitionEntry *entries,
    int n_layers, int n_experts, int top_k, uint16_t min_prob_q15
);
int     tripi_v4_moe_get_last_error(const TriPiV4Moe *m);
void    tripi_v4_moe_clear_error(TriPiV4Moe *m);
int     tripi_v4_moe_set_trace(TriPiV4Moe *m, const char *path);
void    tripi_v4_moe_get_prefetch_stats(
    const TriPiV4Moe *m, uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total
);
void    tripi_v4_moe_reset_prefetch_stats(TriPiV4Moe *m);
void    tripi_v4_moe_get_policy_stats(const TriPiV4Moe *m, TriPiStreamPolicyStats *out);

/* ============================================================================
 * 5. Family 3: Qwen4-35B-A3B (qwen4exp) — 4-Stream HC + PLE + GDN + QSA + MTP
 * ============================================================================ */

typedef struct {
    const float   *hc_attn_norm;
    const uint8_t *hc_attn_di;
    const uint8_t *hc_attn_down;
    const uint8_t *hc_attn_inject;
    const uint8_t *hc_attn_up;
    int32_t        t_hc_attn_di, t_hc_attn_down, t_hc_attn_inject, t_hc_attn_up;

    const float   *hc_ffn_norm;
    const uint8_t *hc_ffn_di;
    const uint8_t *hc_ffn_down;
    const uint8_t *hc_ffn_inject;
    const uint8_t *hc_ffn_up;
    int32_t        t_hc_ffn_di, t_hc_ffn_down, t_hc_ffn_inject, t_hc_ffn_up;

    const uint8_t *hc_attn_di_pf, *hc_attn_up_pf;
    const uint8_t *hc_ffn_di_pf,  *hc_ffn_up_pf;
    int32_t        t_hc_attn_di_pf, t_hc_attn_up_pf, t_hc_ffn_di_pf, t_hc_ffn_up_pf;

    int32_t        is_recr;
    int32_t        is_ple;

    /* GDN weights (is_recr == 1) */
    const uint8_t *wqkv_z;
    const uint8_t *wqkv, *wz;
    const uint8_t *wba;
    const uint8_t *wbeta, *walpha;
    const uint8_t *ssm_out;
    int32_t        t_qkv_z, t_qkv, t_z, t_ba, t_beta, t_alpha, t_ssm_out;
    const uint8_t *wqkv_z_pf, *ssm_out_pf;
    int32_t        t_qkv_z_pf, t_ssm_out_pf;
    const float   *conv_w;
    const float   *ssm_a;
    const float   *ssm_dt_bias;
    const float   *ssm_norm;

    /* QSA Gated Full Attention weights (is_recr == 0) */
    const uint8_t *wq, *wk, *wv, *wo;
    int32_t        tq, tk, tv, to;
    const uint8_t *wq_pf, *wk_pf, *wv_pf, *wo_pf;
    int32_t        tq_pf, tk_pf, tv_pf, to_pf;
    const float   *q_norm, *k_norm;
    const uint8_t *idx_q_w, *idx_k_w;
    int32_t        t_idx_q, t_idx_k;
    const float   *idx_q_norm, *idx_k_norm;
    int32_t        qsa_kpool;

    /* Layer-1 PLE weights (is_ple == 1) */
    const uint8_t *ple_key_w, *ple_val_w;
    int32_t        t_ple_key, t_ple_val;
    const float   *ple_norm_key, *ple_norm_query, *ple_norm_conv;
    const float   *ple_conv_w;

    /* 256-Expert MoE + Gated Shared Expert */
    const float   *router_w;
    const uint8_t *wgate_exps, *wup_exps, *wdown_exps;
    int32_t        tgate, tup, tdown;
    uint64_t       gate_stride, up_stride, down_stride;
    int32_t        shexp_ff;
    const float   *shexp_gate_inp;
    const uint8_t *wshexp_gate, *wshexp_up, *wshexp_down;
    int32_t        tshexp_gate, tshexp_up, tshexp_down;
    const uint8_t *wshexp_gate_pf, *wshexp_up_pf, *wshexp_down_pf;
    int32_t        tshexp_gate_pf, tshexp_up_pf, tshexp_down_pf;
} TriPiV4Q4Layer;

typedef struct {
    int32_t nl, has_mtp;
    int32_t H, HC, HC_LR;
    int32_t NH, NKV, HD, rope_dim;
    int32_t NE, TOPK, FF, vocab, tmax;
    int32_t gdn_nk, gdn_nv, gdn_dk, gdn_dv, gdn_dconv;
    int32_t idx_nh, idx_hd, idx_top_k, idx_kpool;
    float   eps, rope_theta;

    int32_t  ple_fd;
    uint64_t ple_file_off;
    int32_t  ple_type;
    uint32_t ple_row_bytes;
    uint64_t ple_n_rows;
    int32_t  ple_head_dim, ple_ngram, ple_hpn, ple_conv_k, ple_eos_id;
    float    ple_scale;
    uint64_t ple_mult[4];
    uint32_t ple_offsets[32];
    uint32_t ple_vocabs[32];

    const uint8_t *tok_embd;
    int32_t        tok_embd_type;
    const float   *hc_head_norm;
    const uint8_t *hc_head_down;
    const uint8_t *hc_head_up;
    int32_t        t_hc_head_down, t_hc_head_up;
    const uint8_t *output_w;
    int32_t        output_type;

    const uint8_t *mtp_eh_proj;
    int32_t        t_mtp_eh_proj;
    const float   *mtp_enorm;
    const float   *mtp_hnorm;
    const float   *mtp_hc_head_norm;
    const uint8_t *mtp_hc_head_down;
    const uint8_t *mtp_hc_head_up;
    int32_t        t_mtp_hc_head_down, t_mtp_hc_head_up;

    const TriPiV4Q4Layer *layers;
} TriPiV4Q4Spec;

int     tripi_v4_q4_create(TriPiRuntime *rt, const TriPiV4Q4Spec *spec, TriPiV4Q4 **out);
int     tripi_v4_q4_create_kv(TriPiRuntime *rt, const TriPiV4Q4Spec *spec, int kv_type, TriPiV4Q4 **out);
void    tripi_v4_q4_destroy(TriPiV4Q4 *q4);
void    tripi_v4_q4_reset_kv(TriPiV4Q4 *q4);
int     tripi_v4_q4_set_lora(TriPiV4Q4 *q4, const TriPiLoraSpec *spec);
int     tripi_v4_q4_set_lora_scale(TriPiV4Q4 *q4, float scale_mult);

int32_t tripi_v4_q4_prefill(TriPiV4Q4 *q4, const int32_t *ids, int n, int pos0, float *out_h_final_opt, int do_head);
int32_t tripi_v4_q4_prefill_embeds(
    TriPiV4Q4 *q4, const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_final_opt, int do_head
);
int32_t tripi_v4_q4_step(
    TriPiV4Q4 *q4, int32_t tok, int pos, float *out_h_final_opt, int head_r0, int head_r1, float *out_best_val
);
void    tripi_v4_q4_body_step(TriPiV4Q4 *q4, int32_t tok, int pos, float *out_h_final, float *out_h_nextn_opt);
void    tripi_v4_q4_head_slice(
    TriPiV4Q4 *q4, const float *h_final, int r0, int r1, float *out_val, int32_t *out_id
);
void    tripi_v4_q4_head_batch_slice(
    TriPiV4Q4 *q4, const float *h_all, int M_tok, int r0, int r1, float *out_vals, int32_t *out_ids
);
void    tripi_v4_q4_head_batch_logits_f16(TriPiV4Q4 *q4, const float *h_all, int M_tok, uint16_t *out_logits_f16);
void    tripi_v4_q4_head_batch_argmax(TriPiV4Q4 *q4, const float *h_all, int M_tok, int32_t *out_ids);
void    tripi_v4_q4_logits(TriPiV4Q4 *q4, const float *h_final, float *out_logits);
void    tripi_v4_q4_get_h_nextn(const TriPiV4Q4 *q4, int row, float *out_8192);

void    tripi_v4_q4_set_routing(TriPiV4Q4 *q4, int topk_override, int wyn_mode, float global_alpha);
void    tripi_v4_q4_set_aux_layers(TriPiV4Q4 *q4, const int32_t *layer_ids, int n_aux);
int     tripi_v4_q4_get_aux(const TriPiV4Q4 *q4, float *out_aux, int n_rows);
void    tripi_v4_q4_set_next_verify_keep_rows(TriPiV4Q4 *q4, int keep_rows);
void    tripi_v4_q4_verify_batch(
    TriPiV4Q4 *q4, const int32_t *ids, int M_tok, int pos0, int32_t *out_argmax, float *out_h_final_opt
);
void    tripi_v4_q4_snapshot_state(TriPiV4Q4 *q4);
void    tripi_v4_q4_restore_state(TriPiV4Q4 *q4);
void    tripi_v4_q4_commit_spec_state(
    TriPiV4Q4 *q4, const int32_t *accepted_ids, int pos0, int n_acc, int M_verified
);

void    tripi_v4_q4_mtp_reset(TriPiV4Q4 *q4);
void    tripi_v4_q4_mtp_feed_batch(TriPiV4Q4 *q4, const int32_t *toks, const float *h_nextn_rows, int n, int pos0);
int32_t tripi_v4_q4_mtp_step(
    TriPiV4Q4 *q4, int32_t tok, int pos, const float *h_in_8192, float *out_h_next_8192,
    float *out_h_final_opt, int head_r0, int head_r1, float *out_best_val
);
int32_t tripi_v4_q4_mtp_step_ex(
    TriPiV4Q4 *q4, int32_t tok, int pos, const float *h_in_8192, float *out_h_next_8192,
    float *out_h_final_opt, int head_r0, int head_r1, float *out_best_val, float *out_margin
);

void    tripi_v4_q4_embed_batch(TriPiV4Q4 *q4, const int32_t *ids, int n, int pos0);
void    tripi_v4_q4_embed_override(TriPiV4Q4 *q4, const int32_t *ids, const float *embeds, int n, int pos0);
int     tripi_v4_q4_cpu_layer_prep_npu(
    TriPiV4Q4 *q4, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    float *npu_hin_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
);
int     tripi_v4_q4_cpu_layer_prep_npu_ex(
    TriPiV4Q4 *q4, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    const int32_t *s_ladder, int n_ladder,
    float *npu_hin_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts,
    TriPiV4NpuPrepTelemetry *tel_out
);
int     tripi_v4_q4_load_ttrans(TriPiV4Q4 *q4, const char *path, const char *expected_fp_opt);
void    tripi_v4_q4_run_cpu_exps_cur(
    TriPiV4Q4 *q4, int layer, int n, const int32_t *top_ids, const float *top_wts, int exp_lo, int exp_hi
);
void    tripi_v4_q4_merge_npu_delta(TriPiV4Q4 *q4, int n, const float *npu_delta_va);
void    tripi_v4_q4_finish_chunk_head(TriPiV4Q4 *q4, int n, float *out_h_final, float *out_h_nextn_opt);

int     tripi_v4_q4_slot_save(TriPiV4Q4 *q4, int slot_id, int n_pos, const float *last_h_nextn_opt);
int     tripi_v4_q4_slot_load(TriPiV4Q4 *q4, int slot_id, int *out_n_pos, float *out_last_h_nextn_opt);
void    tripi_v4_q4_slot_free_all(TriPiV4Q4 *q4);
int     tripi_v4_q4_slot_ensure(TriPiV4Q4 *q4, int slot_id, int min_cap, int need_spec);
int     tripi_v4_q4_slot_reset(TriPiV4Q4 *q4, int slot_id);
int     tripi_v4_q4_slot_copy(TriPiV4Q4 *q4, int dst_slot, int src_slot);
int     tripi_v4_q4_slot_get_pos(const TriPiV4Q4 *q4, int slot_id);
int     tripi_v4_q4_slot_get_last_h(const TriPiV4Q4 *q4, int slot_id, float *out_8192);
size_t  tripi_v4_q4_slot_serialized_size(const TriPiV4Q4 *q4, int slot_id);
int     tripi_v4_q4_slot_serialize(const TriPiV4Q4 *q4, int slot_id, void *buf, size_t buf_cap, size_t *out_bytes);
int     tripi_v4_q4_slot_deserialize(TriPiV4Q4 *q4, int slot_id, const void *buf, size_t len, int *out_n_pos);

size_t  tripi_v4_q4_slot_mhsp_size(const TriPiV4Q4 *q4, int slot_id);
int     tripi_v4_q4_slot_mhsp_serialize(
    const TriPiV4Q4 *q4, int slot_id,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt, const uint8_t *prefix_sha_opt,
    void *buf, size_t buf_cap, size_t *out_bytes
);
int     tripi_v4_q4_slot_mhsp_restore(
    TriPiV4Q4 *q4, int slot_id, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    uint8_t *out_prefix_sha_opt, int *out_n_pos
);
int     tripi_v4_q4_slot_mhsp_restore_qsa_only(
    TriPiV4Q4 *q4, int slot_id, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    uint8_t *out_prefix_sha_opt, int *out_n_pos
);
int     tripi_v4_q4_mhsp_validate(
    const TriPiV4Q4 *q4, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt, char *err, size_t err_cap
);

int     tripi_v4_q4_batch_snapshot(TriPiV4Q4 *q4, int B, const int32_t *slot_ids);
int     tripi_v4_q4_batch_forward(
    TriPiV4Q4 *q4, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax_opt, float *out_h_final_opt, float *out_h_nextn_opt
);
int     tripi_v4_q4_batch_commit(
    TriPiV4Q4 *q4, int B, const int32_t *slot_ids, const int32_t *pos0s,
    const int32_t *n_accs, const int32_t *m_vers
);
int     tripi_v4_q4_batch_mtp_step(
    TriPiV4Q4 *q4, int B, const int32_t *slot_ids, const int32_t *pos_arr, const int32_t *toks,
    const float *h_in_all, float *out_h_next_all, float *out_h_final_opt,
    int head_r0, int head_r1, int32_t *out_ids, float *out_vals
);
int     tripi_v4_q4_batch_mtp_feed(
    TriPiV4Q4 *q4, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_toks, const float *flat_h_nextn_opt
);

int      tripi_v4_q4_configure_kv(TriPiV4Q4 *q4, int kv_type);
int      tripi_v4_q4_get_kv_type(const TriPiV4Q4 *q4);
uint64_t tripi_v4_q4_get_kv_bytes(const TriPiV4Q4 *q4);

void    tripi_v4_q4_set_gpu_shexp(
    TriPiV4Q4 *q4, TriPiV4GpuShexpSubmitFn submit_fn, TriPiV4GpuShexpWaitAddFn wait_add_fn, int min_m, int max_m
);
void    tripi_v4_q4_set_stream_store(TriPiV4Q4 *q4, TriPiStreamStore *store, int prefetch_mode, int prefill_bypass);
void    tripi_v4_q4_set_ple_store(TriPiV4Q4 *q4, TriPiStreamStore *store);
int     tripi_v4_q4_get_last_error(const TriPiV4Q4 *q4);
void    tripi_v4_q4_clear_error(TriPiV4Q4 *q4);
int     tripi_v4_q4_set_trace(TriPiV4Q4 *q4, const char *path);
void    tripi_v4_q4_get_prefetch_stats(
    const TriPiV4Q4 *q4, uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total
);
void    tripi_v4_q4_reset_prefetch_stats(TriPiV4Q4 *q4);
void    tripi_v4_q4_get_policy_stats(const TriPiV4Q4 *q4, TriPiStreamPolicyStats *out);

/* ============================================================================
 * 6. Family 4 & 5: GPT-OSS (MXFP4 + SWA + Sinks + YaRN) & Eagle3 Drafter
 * ============================================================================ */

typedef struct {
    const float   *attn_norm;
    const float   *post_attn_norm;
    const uint8_t *wq;
    const float   *bq;
    const uint8_t *wk;
    const float   *bk;
    const uint8_t *wv;
    const float   *bv;
    const uint8_t *wo;
    const float   *bo;
    const float   *attn_sinks;
    const float   *router_w;
    const float   *router_b;
    int32_t        tq, tk, tv, to;
    int32_t        tgate, tup, tdown;
    int32_t        is_swa;
    const uint8_t *wgate_exps;
    const uint8_t *wup_exps;
    const uint8_t *wdown_exps;
    const float   *bgate_exps;
    const float   *bup_exps;
    const float   *bdown_exps;
    size_t         gate_stride, up_stride, down_stride;
} TriPiV4GptOssLayer;

typedef struct {
    int32_t nl, H, NH, NKV, HD, NE, TOPK, FF, vocab, tmax, swa_window;
    float   eps;
    float   rope_theta;
    float   rope_factor;
    int32_t rope_orig_ctx;
    float   yarn_beta_fast;
    float   yarn_beta_slow;
    float   yarn_attn_factor;
    float   yarn_log_mul;
    const uint8_t *tok_embd;
    int32_t        tok_embd_type;
    const float   *output_norm;
    const uint8_t *output_w;
    int32_t        output_type;
    int32_t        tap_layers[3];
    const TriPiV4GptOssLayer *layers;
} TriPiV4GptOssSpec;

int     tripi_v4_gptoss_create(TriPiRuntime *rt, const TriPiV4GptOssSpec *spec, TriPiV4GptOss **out);
void    tripi_v4_gptoss_destroy(TriPiV4GptOss *go);
void    tripi_v4_gptoss_reset_kv(TriPiV4GptOss *go);
int     tripi_v4_gptoss_set_lora(TriPiV4GptOss *go, const TriPiLoraSpec *spec);
int     tripi_v4_gptoss_set_lora_scale(TriPiV4GptOss *go, float scale_mult);
void    tripi_v4_gptoss_set_stream_store(
    TriPiV4GptOss *go, TriPiStreamStore *store, int prefetch_mode, int prefill_bypass
);
int     tripi_v4_gptoss_set_transition_table(
    TriPiV4GptOss *go, const TriPiV4TransitionEntry *entries,
    int n_layers, int n_experts, int top_k, uint16_t min_prob_q15
);
int     tripi_v4_gptoss_get_last_error(const TriPiV4GptOss *go);
void    tripi_v4_gptoss_clear_error(TriPiV4GptOss *go);
int     tripi_v4_gptoss_set_trace(TriPiV4GptOss *go, const char *path);
void    tripi_v4_gptoss_get_prefetch_stats(
    const TriPiV4GptOss *go, uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total
);
void    tripi_v4_gptoss_reset_prefetch_stats(TriPiV4GptOss *go);
void    tripi_v4_gptoss_get_policy_stats(const TriPiV4GptOss *go, TriPiStreamPolicyStats *out);
void    tripi_v4_gptoss_set_prefetch_lookahead(TriPiV4GptOss *go, int max_lookahead);
int32_t tripi_v4_gptoss_prefill(
    TriPiV4GptOss *go, const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head
);
int32_t tripi_v4_gptoss_step(
    TriPiV4GptOss *go, int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val
);
void    tripi_v4_gptoss_logits(TriPiV4GptOss *go, const float *h_final, float *out_logits);
void    tripi_v4_gptoss_verify_batch(
    TriPiV4GptOss *go, const int32_t *ids, int M_tok, int pos0, int32_t *out_argmax, float *out_h_opt
);
int     tripi_v4_gptoss_get_eagle3_feats(const TriPiV4GptOss *go, int row, float *out_3h);

typedef struct {
    int32_t H, H_in_enc, FF, NH, NKV, HD, vocab, tmax;
    int32_t norm_before_fc;
    int32_t norm_before_residual;
    float   eps;
    float   rope_theta;
    float   rope_factor;
    int32_t rope_orig_ctx;
    float   yarn_beta_fast;
    float   yarn_beta_slow;
    float   yarn_attn_factor;
    float   yarn_log_mul;
    const uint8_t *tok_embd;
    int32_t        tok_embd_type;
    const float   *enc_norm;
    const uint8_t *fc_w;
    int32_t        t_fc;
    const float   *attn_norm;
    const float   *attn_norm_2;
    const uint8_t *wq, *wk, *wv, *wo;
    int32_t        tq, tk, tv, to;
    const float   *ffn_norm;
    const uint8_t *wgate, *wup, *wdown;
    int32_t        tgate, tup, tdown;
    const float   *output_norm;
    const uint8_t *output_w;
    int32_t        t_output;
} TriPiV4Eagle3Spec;

int     tripi_v4_eagle3_create(TriPiRuntime *rt, const TriPiV4Eagle3Spec *spec, TriPiV4Eagle3 **out);
void    tripi_v4_eagle3_destroy(TriPiV4Eagle3 *e3);
void    tripi_v4_eagle3_reset_kv(TriPiV4Eagle3 *e3);
void    tripi_v4_eagle3_encode(TriPiV4Eagle3 *e3, const float *feats_3h, int M, float *out_g);
void    tripi_v4_eagle3_feed_batch(TriPiV4Eagle3 *e3, const int32_t *toks, const float *g_rows, int M, int pos0);
int32_t tripi_v4_eagle3_step(
    TriPiV4Eagle3 *e3, int32_t tok, int pos, const float *g_in, float *out_h_next,
    int head_r0, int head_r1, float *out_best_val
);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_V4_FAMILIES_H */
