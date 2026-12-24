#ifndef TRIPI_V2_H
#define TRIPI_V2_H

#include <stdint.h>
#include <stddef.h>
#include "tripi_lora_types.h"
#include "tripi_stream.h"
#include "tripi_stream_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

#define TRIPI_V2_ABI_VERSION 0x00040000u

uint32_t tripi_v2_abi_version(void);
static inline int tripi_v2_check_abi_expected(uint32_t expected, uint32_t *out_got) {
    uint32_t got = tripi_v2_abi_version();
    if (out_got) *out_got = got;
    return (got == expected) ? 0 : -1;
}
static inline int tripi_v2_check_abi(uint32_t *out_got, uint32_t *out_expected) {
    if (out_expected) *out_expected = TRIPI_V2_ABI_VERSION;
    return tripi_v2_check_abi_expected(TRIPI_V2_ABI_VERSION, out_got);
}
int      tripi_v2_attn_f16_run(
    const float *q_all, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_all, int NH, int NKV, int HD, int M, int pos0,
    int swa_window, float scale, int kv_sinks, int q_stride
);
int      tripi_v2_attn_f16_run_masked(
    const float *q_all, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_all, int NH, int NKV, int HD, int M, int pos0,
    int swa_window, float scale, int kv_sinks, int q_stride,
    int attn_mode, const uint8_t *block_mask
);
void     tripi_v2_bf16_linear(const uint16_t *w_bf16, int N, int K, int M, const float *x, float *y);

// ============================================================================
// TriPi v2 Multi-Architecture Native Silicon Runtime (Cortex-A720 USMMLA/SDOT
// + Hybrid Zhouyi V3 NPU / Mali-G720 Split Hooks)
// ============================================================================

// Pool management (supports 1..8 Cortex-A720 threads with clock-weighted splits)
int  tripi_v2_init_pool(int n_threads, const int *cpu_ids);
int  tripi_v2_set_active_threads(int n_active);
int  tripi_v2_get_active_threads(void);
int  tripi_v2_get_spawned_threads(void);
void tripi_v2_pin_caller(void);
void tripi_v2_restore_caller_affinity(void);
void tripi_v2_shutdown(void);

// Pack exact Q4_K [N, K] -> Q4_g32 USMMLA layout [N/4, K/64, 160B] (lossless!)
void tripi_v2_pack_q4k_to_q4g32(const uint8_t *q4k_src, int N, int K, uint8_t *dst);
// Pack exact Q5_K / Q6_K / Q8_0 / generic GGML [N, K] -> Q8_i8mm4 SMMLA layout [N/4, K/64, 272B]
void tripi_v2_pack_q5k_to_q8i8mm4(const uint8_t *q5k_src, int N, int K, uint8_t *dst);
void tripi_v2_pack_q6k_to_q8i8mm4(const uint8_t *q6k_src, int N, int K, uint8_t *dst);
void tripi_v2_pack_q8_0_to_q8i8mm4(const uint8_t *q8_src, int N, int K, uint8_t *dst);
void tripi_v2_pack_ggml_to_q8i8mm4(const uint8_t *src, int ggml_type, int N, int K, uint8_t *dst);
// Pack lossless Q3_K [N, K] -> 4-row interleaved compact Q3K_FAST [N/4, K/256, 464B] (pre-expanded signed scales + ~hmask + fp32 d!)
void tripi_v2_pack_q3k_to_q3kfast(const uint8_t *q3k_src, int N, int K, uint8_t *dst);
// Pack lossless IQ1_M [N, K] -> 4-row interleaved compact IQ1M_FAST [N/4, K/256, 304B] (2-bit u=g+1 + delta mask + packed 12b scales + fp16 d!)
void tripi_v2_pack_iq1m_to_iq1mfast(const uint8_t *iq1m_src, int N, int K, uint8_t *dst);

// Standalone quant dot/GEMM verification helper (verifies Q4_K, Q6_K, Q8_0, Q3_K, IQ4_NL, Q4_g32, Q8_i8mm4)
double tripi_v2_test_matvec(const uint8_t *w, int w_fmt, int N, int K, const float *x, float *y, int reps);
double tripi_v2_test_matmul(const uint8_t *w, int w_fmt, int N, int K, int M, const float *x, float *y, int reps);

// ----------------------------------------------------------------------------
// Weight format codes for TriPi v2 layers:
//   0..39 = raw GGUF ggml_type (8=Q8_0, 11=Q3_K, 12=Q4_K, 14=Q6_K, 20=IQ4_NL)
//   100   = prepacked Q8_i8mm4 (272 B / 4x64, SMMLA)
//   102   = prepacked Q4_g32   (160 B / 4x64, USMMLA, lossless Q4_K)
// ----------------------------------------------------------------------------
#define TRIPI_FMT_Q8_I8MM4  100
#define TRIPI_FMT_Q4_G32    102
#define TRIPI_FMT_Q3K_FAST  104
#define TRIPI_FMT_IQ1M_FAST 106

// ============================================================================
// Architecture 1: Dense GQA Transformer (ERNIE-4.5-0.3B, Llama, Qwen2/3 Dense)
// ============================================================================
typedef struct {
    const float   *attn_norm;   // [H]
    const float   *ffn_norm;    // [H]
    const float   *q_norm;      // [HD] or NULL
    const float   *k_norm;      // [HD] or NULL

    // Decode weights (native GGUF or prepacked)
    const uint8_t *wq, *wk, *wv, *wo;
    int32_t        tq, tk, tv, to;
    const uint8_t *wgate, *wup, *wdown;
    int32_t        tgate, tup, tdown;

    // Optional prefill-optimized USMMLA/SMMLA weights (NULL = use decode weights)
    const uint8_t *wqkv_pf;     // fused [NH*HD + 2*NKV*HD, H]
    int32_t        tqkv_pf;
    const uint8_t *wo_pf;
    int32_t        to_pf;
    const uint8_t *wgu_pf;      // fused [2*FF, H]
    int32_t        tgu_pf;
    const uint8_t *wdown_pf;
    int32_t        tdown_pf;
} TriPiDenseLayer;

typedef struct {
    int32_t nl, H, NH, NKV, HD, FF, vocab, tmax;
    int32_t rope_type;          // 0 = NORM (interleaved pairs: ERNIE-4.5/Llama), 1 = NEOX (split-half: Qwen)
    float   eps;
    float   rope_theta;
    const uint8_t *tok_embd;
    int32_t        tok_embd_type;
    const float   *out_norm;
    const uint8_t *output_w;    // decode LM head (native Q6_K/Q8_0/Q4_K or prepacked)
    int32_t        output_type;
    const uint8_t *output_w_pf; // optional prepacked LM head
    int32_t        output_pf_type;
    const TriPiDenseLayer *layers;
} TriPiDenseSpec;

typedef struct TriPiV2DenseCtx TriPiV2DenseCtx;
TriPiV2DenseCtx *tripi_v2_dense_ctx_create(void);
void             tripi_v2_dense_ctx_destroy(TriPiV2DenseCtx *ctx);
TriPiV2DenseCtx *tripi_v2_dense_ctx_bind(TriPiV2DenseCtx *ctx);

typedef struct TriPiV2MoeCtx TriPiV2MoeCtx;
TriPiV2MoeCtx *tripi_v2_moe_ctx_create(void);
void           tripi_v2_moe_ctx_destroy(TriPiV2MoeCtx *ctx);
TriPiV2MoeCtx *tripi_v2_moe_ctx_bind(TriPiV2MoeCtx *ctx);

typedef struct TriPiV2Q4Ctx TriPiV2Q4Ctx;
TriPiV2Q4Ctx *tripi_v2_q4_ctx_create(void);
void          tripi_v2_q4_ctx_destroy(TriPiV2Q4Ctx *ctx);
TriPiV2Q4Ctx *tripi_v2_q4_ctx_bind(TriPiV2Q4Ctx *ctx);

typedef struct TriPiV2GptOssCtx TriPiV2GptOssCtx;
TriPiV2GptOssCtx *tripi_v2_gptoss_ctx_create(void);
void              tripi_v2_gptoss_ctx_destroy(TriPiV2GptOssCtx *ctx);
TriPiV2GptOssCtx *tripi_v2_gptoss_ctx_bind(TriPiV2GptOssCtx *ctx);

int     tripi_v2_dense_init(const TriPiDenseSpec *spec);
int     tripi_v2_dense_set_lora(const TriPiLoraSpec *spec);
int     tripi_v2_dense_set_lora_scale(float scale_mult);
void    tripi_v2_dense_free(void);
void    tripi_v2_dense_reset_kv(void);
// Full prefill of n tokens at pos0 -> returns argmax token id (or writes normed last hidden to out_h if non-NULL)
int32_t tripi_v2_dense_prefill(const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head);
int32_t tripi_v2_dense_prefill_embeds(const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_opt, int do_head);
// Single-token M=1 decode at pos -> returns argmax token id (optionally running only [head_r0, head_r1) for NPU/GPU split!)
int32_t tripi_v2_dense_step(int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val);
// Body-only M=1 step returning BOTH raw x_last (for GPU/NPU head norm) AND normed h_last (for CPU head slice)
void    tripi_v2_dense_body_step(int32_t tok, int pos, float *out_x_raw, float *out_h_norm);
// Compute LM head slice [r0, r1) on already-normed h[H] -> writes best (val, id)
void    tripi_v2_dense_head_slice(const float *h_normed, int r0, int r1, float *out_val, int32_t *out_id);
// Copy out full logits [vocab] for exact numerical parity verification
void    tripi_v2_dense_logits(const float *h_normed, float *out_logits);

// ============================================================================
// Architecture 2: Standard MoE Transformer (Qwen3-30B-A3B, SmallThinker-21BA3B)
// ============================================================================
typedef struct {
    const float   *attn_norm;     // [H]
    const float   *ffn_norm;      // [H]
    const float   *post_attn_norm; // [H] optional sandwich post-mixer RMSNorm (LFM3)
    const float   *post_ffw_norm;  // [H] optional sandwich post-FFN RMSNorm (LFM3)
    const float   *q_norm;        // [HD] or NULL
    const float   *k_norm;        // [HD] or NULL
    const float   *router_w;      // [NE, H] (or [router_hidden, H] when router_type==1) float32 (NULL if is_dense_ffn)
    const float   *router_bias;   // [NE] (or [NE+1] when router_type==1) float32 or NULL

    // Attention OR ShortConv OR Gated DeltaNet OR Zaya CCA mixer weights
    int32_t        is_conv;       // 0 = GQA attention, 1 = LFM2/LFM3 ShortConv, 2 = Qwen3.5/Quokka GDN, 3 = Zaya CCA
    const uint8_t *wq, *wk, *wv, *wo; // if is_conv==1: wq=in_proj, wo=out_proj; if ==2: wq=attn_qkv, wk=attn_gate, wo=ssm_out
    int32_t        tq, tk, tv, to;
    const uint8_t *wq_pf, *wk_pf, *wv_pf, *wo_pf;
    int32_t        tq_pf, tk_pf, tv_pf, to_pf;
    const uint8_t *wattn_gate;    // [NH*HD, H] when attn_q_gated==2 (MiniCPM5 MoE) or [NH, H] when attn_q_gated==3 (LFM3)
    int32_t        tattn_gate;
    const uint8_t *wattn_gate_pf;
    int32_t        tattn_gate_pf;
    const float   *conv_w;        // [dconv, C] transposed conv tap weights (tap j * C + d) if is_conv >= 1

    // Zaya1.5 CCA + Residual Scaling + Nonlinear Cross-Layer EDA Router (NULL if unused)
    const float   *cca_conv_dw_b;  // [(NH+NKV)*HD] F32 depthwise conv bias
    const float   *cca_conv_grp_w; // [2, NH+NKV, HD, HD] F32 grouped conv weights
    const float   *cca_conv_grp_b; // [(NH+NKV)*HD] F32 grouped conv bias
    const float   *cca_temp;       // [NKV] F32 per-KV-head L2-norm key temperature
    const float   *attn_res_hs;    // [H] F32 post-attn hidden scale
    const float   *attn_res_s;     // [H] F32 post-attn residual scale
    const float   *attn_res_b;     // [H] F32 post-attn pre-folded bias
    const float   *ffn_res_hs;     // [H] F32 post-FFN hidden scale
    const float   *ffn_res_s;      // [H] F32 post-FFN residual scale
    const float   *ffn_res_b;      // [H] F32 post-FFN pre-folded bias
    const float   *router_inp_b;   // [router_hidden] F32 ffn_gate_inp.bias
    const float   *router_eda;     // [router_hidden] F32 ffn_router_eda.weight (NULL at L0)
    const float   *router_norm;    // [router_hidden] F32 ffn_router_norm.weight
    const float   *router_fc1_w;   // [router_hidden, router_hidden] F32
    const float   *router_fc1_b;   // [router_hidden] F32
    const float   *router_fc2_w;   // [router_hidden, router_hidden] F32
    const float   *router_fc2_b;   // [router_hidden] F32
    const float   *router_out_w;   // [NE + 1, router_hidden] F32 (last row = skip expert)

    // Qwen3.5 Gated DeltaNet extra parameters (NULL if is_conv != 2)
    const uint8_t *ssm_alpha_w;   // [NV, H]
    const uint8_t *ssm_beta_w;    // [NV, H]
    int32_t        t_alpha, t_beta;
    const float   *ssm_a;         // [NV] (-exp(A_log) directly from GGUF)
    const float   *ssm_dt_bias;   // [NV]
    const float   *ssm_norm;      // [DV]

    // Dense FFN OR MoE experts (decode: min-bandwidth native GGUF; optional *_pf: prepacked USMMLA/SMMLA for M>1)
    int32_t        is_dense_ffn;  // 0 = MoE, 1 = dense SwiGLU (LFM2 layers 0,1)
    const uint8_t *wgate_exps;    // if is_dense_ffn: dense ffn_gate [ff_exp, H]
    const uint8_t *wup_exps;      // if is_dense_ffn: dense ffn_up   [ff_exp, H]
    const uint8_t *wdown_exps;    // if is_dense_ffn: dense ffn_down [H, ff_exp]
    int32_t        tgate, tup, tdown;
    uint64_t       gate_stride, up_stride, down_stride;
    const uint8_t *wgate_pf_exps; // optional prepacked Q4_g32/Q8_i8mm4 for M>1 prefill (NULL = use decode weights)
    const uint8_t *wup_pf_exps;
    const uint8_t *wdown_pf_exps;
    int32_t        tgate_pf, tup_pf, tdown_pf;
    uint64_t       gate_pf_stride, up_pf_stride, down_pf_stride;

    // Optional Gated Shared Expert (Qwen3.5: sigmoid(h . shexp_gate_inp) * down(silu(gate(h)) * up(h)))
    int32_t        shexp_ff;      // 0 = none, 512 = Qwen3.5
    const float   *shexp_gate_inp; // [H] F32
    const uint8_t *wshexp_gate, *wshexp_up, *wshexp_down;
    int32_t        tshexp_gate, tshexp_up, tshexp_down;
    const uint8_t *wshexp_gate_pf, *wshexp_up_pf, *wshexp_down_pf;
    int32_t        tshexp_gate_pf, tshexp_up_pf, tshexp_down_pf;

    int32_t        is_swa;        // 1 if sliding-window attention layer (SmallThinker)
    int32_t        use_rope;      // 1 = apply RoPE, 0 = NoPE layer
    int32_t        ff_exp;        // expert FFN width (or dense FFN width if is_dense_ffn)
} TriPiMoeLayer;

typedef struct {
    int32_t nl, H, NH, NKV, HD, NE, TOPK, FF, vocab, tmax;
    int32_t rope_type;            // 0 = NORM, 1 = NEOX
    int32_t pre_attn_router;      // 0 = Qwen3 (post-attn on ffn_norm), 1 = SmallThinker (pre-attn on inpL)
    int32_t act_type;             // 0 = SiLU (SwiGLU), 1 = ReLU (SmallThinker)
    int32_t norm_topk_prob;       // 1 = renormalize top-k weights to sum=1 (Qwen3), 0 = raw softmax
    int32_t router_func;          // 0 = softmax, 1 = sigmoid
    int32_t swa_window;           // 0 = none, 4096 = SmallThinker
    int32_t rope_dim;             // 0 = full HD, 64 = Qwen3.5 partial RoPE
    int32_t attn_q_gated;         // 0 = standard Q, 1 = Qwen3.5/Quokka interleaved [Q|gate], 2 = [NH*HD, H] gate (MiniCPM5), 3 = [NH, H] per-head scalar gate (LFM3)
    int32_t gdn_nk, gdn_nv, gdn_dk, gdn_dv, gdn_dconv; // Qwen3.5/Quokka Gated DeltaNet dims (0 if unused)
    int32_t shortconv_l_cache;    // 0 or 3 = LFM2 3-tap ShortConv, 7 = LFM3 7-tap ShortConv
    int32_t relay_after_layer;    // layer index after which affine Relay runs (active iff relay_w != NULL)
    int32_t num_loops;            // 0 or 1 = standard single pass, >= 2 = full-model recurrent loop (Nanbeige4.3-3B)
    int32_t skip_loop_final_norm; // 0 = apply out_norm between loops when num_loops > 1, 1 = skip
    int32_t router_type;          // 0 = standard linear router, 1 = Zaya1.5 nonlinear EDA router (+ skip expert)
    int32_t router_hidden;        // router MLP hidden dim (256 for Zaya1.5)
    float   eps;
    float   rope_theta;
    float   rope_theta_swa;
    float   expert_weights_scale; // 0.0f or 1.0f = unscaled; e.g. 3.66f for MiniCPM5 MoE
    const float   *rope_freq_factors; // optional [HD/2] F32 full-attn RoPE freq divisors (LFM3 rope_freqs.weight)
    const uint8_t *relay_w;       // optional [H, H] affine Relay weight (Matilda Quokka 1, F32)
    int32_t        relay_type;
    const float   *relay_b;       // optional [H] F32 affine Relay bias
    const float   *res_scale_in_w; // optional [H] F32 input residual scale weight (Zaya1.5)
    const float   *res_scale_in_b; // optional [H] F32 input residual scale bias (Zaya1.5)
    const uint8_t *tok_embd;
    int32_t        tok_embd_type;
    const float   *out_norm;
    const uint8_t *output_w;
    int32_t        output_type;
    const TriPiMoeLayer *layers;
    int32_t        embd_rms_norm;           // 1 = unit-weight RMSNorm on token embeddings before layer 0 (Muse Glimmer)
    float          post_norm_eps;           // 0.0f = use eps, >0.0f = eps for post_attn_norm / post_ffw_norm (e.g. 1e-8f)
    float          logit_scale;             // 0.0f or 1.0f = unscaled, else multiply logits by logit_scale
    float          final_logit_softcapping; // 0.0f = off, else cap * tanh(logit / cap)
} TriPiMoeSpec;

int     tripi_v2_moe_init(const TriPiMoeSpec *spec);
void    tripi_v2_moe_free(void);
void    tripi_v2_moe_reset_kv(void);
int     tripi_v2_moe_set_lora(const TriPiLoraSpec *spec);
int     tripi_v2_moe_set_lora_scale(float scale_mult);
// Full token-grouped prefill of n tokens at pos0
int32_t tripi_v2_moe_prefill(const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head);
int32_t tripi_v2_moe_prefill_embeds(const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_opt, int do_head);
int     tripi_v2_moe_prefill_all_h(const int32_t *ids, int n, int pos0, float *out_all_h);
// Single-token lock-free M=1 decode at pos (with optional head slice [head_r0, head_r1))
int32_t tripi_v2_moe_step(int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val);
// Body-only M=1 step returning BOTH raw x_last (for Mali-G720 GPU head) AND normed h_last (for CPU head)
void    tripi_v2_moe_body_step(int32_t tok, int pos, float *out_x_raw, float *out_h_norm);
// Execute ONLY a subset of experts [exp_start..exp_end) for a batch of tokens (for NPU+CPU hybrid co-execution!)
void    tripi_v2_moe_run_experts_batch(
    int layer, const float *m_in, int n_tok,
    const int32_t *top_ids, const float *top_wts,
    int exp_lo, int exp_hi, float *out_accum
);
// Compute LM head slice [r0, r1) on normed h[H] (M=1 and M=1..12 batch!)
void    tripi_v2_moe_head_slice(const float *h_normed, int r0, int r1, float *out_val, int32_t *out_id);
void    tripi_v2_moe_head_batch_slice(const float *h_all, int M_tok, int r0, int r1, float *out_vals, int32_t *out_ids);
void    tripi_v2_moe_prep_head_rows(const float *h_normed, int M_tok, float *out_h_rot);
// Single-pass streaming top-K + exact log-softmax across full vocab (mask_id >= 0 excluded as -inf)
void    tripi_v2_moe_head_batch_topk(
    const float *h_all, int M_tok, int K, int mask_id,
    int32_t *out_ids, float *out_logp, float *out_lse_opt
);
// Copy out full logits [vocab] for exact parity checking
void    tripi_v2_moe_logits(const float *h_normed, float *out_logits);
// Copy K,V cache pointer for layer (so NPU prefill can hand KV directly to CPU+NPU decode zero-copy!)
void    tripi_v2_moe_set_kv_f16(int layer, int pos0, int n, const uint16_t *k_f16, const uint16_t *v_f16);
void    tripi_v2_moe_get_kv_f16(int layer, int pos0, int n, uint16_t *k_f16, uint16_t *v_f16);
// Zero-copy Zhouyi V3 NPU DDR <-> Cortex-A720 cache-coherent bridge for true 3-way heterogeneous MoE!
void    tripi_v2_npu_inval(void *ptr, size_t nbytes);
void    tripi_v2_npu_clean(void *ptr, size_t nbytes);
void    tripi_v2_npu_add_f32(float *npu_va, const float *cpu_src, int n_elems);
void    tripi_v2_moe_import_npu_kv_f32(int layer, int pos0, int n, const float *k_va, const float *v_va);
// Route NPU rlog [n, NE] -> pack NPU slots for e < split_e directly into NPU VAs + rmsnorm(x1) -> h_norm for CPU [split_e, NE)!
int     tripi_v2_moe_hybrid_prep(
    int layer, int n, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    const float *x1_va, const float *rlog_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts, float *out_h_norm
);
// CPU-Attention/GDN + Concurrent NPU/CPU Expert-Split Pipeline (Qwen3-30B-A3B & Qwen3.5-35B-A3B!)
void    tripi_v2_moe_embed_batch(const int32_t *ids, int n);
void    tripi_v2_moe_embed_override(const float *embeds, int n);
int     tripi_v2_moe_cpu_attn_prep_npu(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    float *npu_x1_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
);
typedef struct {
    int32_t distinct_npu_experts;
    int32_t npu_assignments;
    int32_t s_run;
    int32_t s_bucket;
    float   assignment_utilization;
} TriPiNpuPrepTelemetry;

int     tripi_v2_moe_cpu_layer_prep_npu(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    int copy_normed, float *npu_in_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
);
int     tripi_v2_moe_cpu_layer_prep_npu_ex(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    int copy_normed, const int32_t *s_ladder, int n_ladder,
    float *npu_in_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts,
    TriPiNpuPrepTelemetry *tel_out
);
void    tripi_v2_moe_run_cpu_exps_cur(int layer, int n, const int32_t *top_ids, const float *top_wts, int exp_lo, int exp_hi);
void    tripi_v2_moe_merge_npu_xb(int n, const float *npu_xb_va);
void    tripi_v2_moe_merge_npu_delta(int n, const float *npu_delta_va);
void    tripi_v2_moe_merge_npu_delta_layer(int layer, int n, const float *npu_delta_va);
void    tripi_v2_moe_merge_npu_delta_folded(int n, int g_fold, const float *npu_delta_va);
void    tripi_v2_moe_get_last_x(int n, float *out_x_raw, float *out_h_norm);
void    tripi_v2_moe_apply_relay_if_needed(int l_w, int n);
void    tripi_v2_moe_apply_inter_loop_norm(int n);
int     tripi_v2_moe_num_loops(void);
int     tripi_v2_moe_skip_loop_final_norm(void);
void    tripi_v2_moe_set_zaya_canvas(int canvas_start, int canvas_rows, int anchor_row);
void    tripi_v2_moe_zaya_commit_cca(int n_acc);

// Track 2A / Watch Your Norms (EMNLP 2026 Eq. 4 token_alpha & Eq. 3 global_alpha) / SoloSpec MoE Controls
//   topk_override: 0 = model default (k_train), else active r (e.g. 4, 6, 16)
//   wyn_mode: 0 = off, 1 = token_alpha (Eq. 4), 2 = global_alpha (Eq. 3)
//   shared_block_routing: 0 = standard per-token routing, 1 = SoloSpec block-shared union routing across M tokens
//   skip_stride: 0 = all layers, >= 2 = draft-only skip MoE FFN when (layer % skip_stride) == 1
void    tripi_v2_moe_set_routing(int topk_override, int wyn_mode, float global_alpha,
                                 int shared_block_routing, int skip_stride);

// Track 1 Phase 4 Bounded-KV + Q8_0 KV Cache extensions for v2 MoE GQA layers (0 = exact full KV, kv_type: 0=F16, 1=Q8_0)
void    tripi_v2_moe_set_bounded_kv(int window, int sinks);
void    tripi_v2_moe_set_next_kv_config(int kv_type, int window, int sinks);
int     tripi_v2_moe_configure_kv(int kv_type, int window, int sinks);
int     tripi_v2_moe_get_kv_type(void);
uint64_t tripi_v2_moe_get_kv_bytes(void);

// Track 2A Unique-Expert Union & DRAM Bandwidth Instrumentation (M=1..16)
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
} TriPiMoeProf;
void    tripi_v2_moe_reset_prof(void);
void    tripi_v2_moe_get_prof(TriPiMoeProf *out);

// Multi-Row Exact Verification + Aux Hidden State Capture + Lossless GDN/ShortConv Rollback
// (Powers PLD + Official DSpark / DFlash / DFlash2 on Qwen3-30B-A3B & Qwen3.5-35B-A3B!)
void    tripi_v2_moe_set_aux_layers(const int32_t *layer_ids, int n_aux);
int     tripi_v2_moe_get_aux(float *out_aux, int n_rows);
void    tripi_v2_moe_set_next_verify_keep_rows(int keep_rows);
void    tripi_v2_moe_verify_batch(const int32_t *ids, int M_tok, int pos0,
                                  int32_t *out_argmax, float *out_h_norm_opt);
// Snapshot recurrent GDN/ShortConv state before speculative verify, and commit exact prefix [0..n_acc)!
void    tripi_v2_moe_snapshot_state(void);
void    tripi_v2_moe_restore_state(void);
// Replay ONLY n_acc tokens of recurrent GDN/Conv state from snapshot (or fast restore+replay)
void    tripi_v2_moe_commit_spec_state(const int32_t *accepted_ids, int pos0, int n_acc, int M_verified);
// SoloSpec: per-layer LoRA on o_proj/out_proj, custom attention/RoPE/GDN-tree masks, and path-based commit
int     tripi_v2_moe_set_solospec_lora(
    int nl, int rank, int wo_k, float scale, int fmt,
    const uint8_t *const *lora_a, const uint8_t *const *lora_b
);
void    tripi_v2_moe_set_solospec_lora_rows(int row0, int row1);
int     tripi_v2_moe_set_solospec_mask(
    int attn_mode, int n_rows,
    const uint8_t *block_mask, const int32_t *pos_ids, const int32_t *gdn_parents
);
void    tripi_v2_moe_commit_spec_path(const int32_t *node_path, int pos0, int path_len);

// Fast 8-core NEON dequant/quant utilities (powers zero-RAM drafter & 256E NPU packing!)
int     tripi_v2_row_type_supported(int ggml_type, int K);
void    tripi_v2_dequant_rows_f32(const uint8_t *src, int type, const int32_t *row_ids, int n_rows, int K, float *out_f32);
int     tripi_v2_dequant_rows_to_q8(const uint8_t *src, int type, const int32_t *row_ids, int n_rows, int K, int8_t *out_q, uint16_t *out_d);
int     tripi_v2_dequant_rows_to_q8_f32s(const uint8_t *src, int type, const int32_t *row_ids, int n_rows, int K, int8_t *out_q, float *out_d);
int     tripi_v2_bf16_to_q8(const uint16_t *src, const int32_t *row_ids, int n_rows, int K, int8_t *out_q, uint16_t *out_d);

// Exact PrismML Hadamard Activation Rotation (Ternary-Bonsai-2.5-27B PQ2_0 / Q2_0!)
#define TRIPI_HDMD_WQ     (1u << 0)
#define TRIPI_HDMD_WK     (1u << 1)
#define TRIPI_HDMD_WV     (1u << 2)
#define TRIPI_HDMD_WO     (1u << 3)
#define TRIPI_HDMD_GATE   (1u << 4)
#define TRIPI_HDMD_UP     (1u << 5)
#define TRIPI_HDMD_DOWN   (1u << 6)
#define TRIPI_HDMD_OUTPUT (1u << 7)
#define TRIPI_HDMD_EMBD   (1u << 8)
void    tripi_v2_moe_set_hadamard(
    int block_size, int gdn_v_grouped, uint32_t global_mask,
    const uint32_t *layer_masks, int nl,
    int n_sign_widths, const int32_t *sign_widths, const float *const *sign_ptrs
);
void    tripi_v2_fwht_rows_f32(float *x, int n_rows, int K, int block_size, const float *signs_opt);

// 3-Way Cooperative Dense FFN Hooks (Qwen3.8-27B & Ternary-Bonsai-2.5-27B: NPU + Mali-G720 GPU + 7x A720!)
int     tripi_v2_moe_set_spec_capture(int enable, int M_tok);
void    tripi_v2_moe_dense_attn_prep(int layer, int n, int pos0, float *npu_hin_va, float *gpu_hin_opt);
void    tripi_v2_moe_dense_attn_start(int layer, int n, int pos0, float *npu_hin_va);
void    tripi_v2_moe_dense_attn_cpu(int layer, int n, int pos0, int attn_npu);
void    tripi_v2_moe_dense_attn_finish_prep(int layer, int n, int pos0, int attn_npu, const float *npu_aout_va, float *npu_hin_va);
void    tripi_v2_moe_dense_attn_finish_pre_wo(int layer, int n, int pos0, int attn_npu, const float *npu_aout_va, float *npu_hin_va);
void    tripi_v2_moe_dense_attn_wo_cpu(int layer, int n, int wo_npu);
void    tripi_v2_moe_dense_attn_wo_merge_prep(int layer, int n, int wo_npu, const float *npu_wo_va, float *npu_hin_va);
void    tripi_v2_moe_dense_ffn_slice(int layer, int n, int ff_lo, int ff_hi);
void    tripi_v2_moe_dense_merge(int n, const float *npu_dout_va, const float *gpu_dout_opt);
void    tripi_v2_moe_dense_merge_layer(int layer, int n, const float *npu_dout_va, const float *gpu_dout_opt);
void    tripi_v2_moe_capture_final_aux(int n);
void    tripi_v2_moe_capture_aux_at(int aux_id, int n);
void    tripi_v2_moe_get_all_h_norm(int n, float *out_h_norm);

// LoopRes Recurrent-Depth Routing (Sabi-Noema-1.5 / arXiv:2611.31094, A_FULL virtual slots)
typedef struct {
    int32_t num_loops;        // R >= 2 (0 or 1 = disabled)
    int32_t max_loops;        // >= num_loops
    int32_t loop_start;       // inclusive physical layer index (e.g. 16)
    int32_t loop_end;         // exclusive physical layer index (e.g. 48; (loop_end - loop_start) % 4 == 0)
    int32_t window;           // W (0 = unbounded, else previous W completed loops)
    int32_t include_prelude;  // 1 = include h_pre anchor (bank slot 0)
    int32_t query_rank;       // low-rank token query dim (0 = pseudo-query only, e.g. 128)
    int32_t exit_attn;        // 1 = apply exit LoopRes route after final superblock of pass r == R
    int32_t num_heads;        // multi-head depth attention heads (H % num_heads == 0, e.g. 8)
    int32_t granularity_loop; // 0 = "superblock" (4-layer blocks), 1 = "loop"
    // Borrowed FP32 weight pointers (must outlive tripi_v2_moe_free())
    const float *norm_key;    // [H] (pre-added 1.0 + weight)
    const float *norm_query;  // [H] or NULL if query_rank == 0
    const float *k_loop;      // [1 + max_loops * num_sb, H]
    const float *w_pseudo;    // [max(1, max_loops - 1), num_sites, H]
    const float *rel_bias;    // [num_sites, num_heads, 1 + max_loops * num_sb]
    const float *a_q;         // [num_sites, query_rank, H] or NULL if query_rank == 0
    const float *b_q;         // [num_sites, H, query_rank] or NULL if query_rank == 0
} TriPiLoopResSpec;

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
    int32_t nl_mem;           // physical nl + (num_loops - 1) * (loop_end - loop_start)
    int32_t bank_cap;         // allocated chunk token capacity in LoopRes bank
} TriPiLoopResInfo;

int     tripi_v2_moe_set_loopres(const TriPiLoopResSpec *spec);
void    tripi_v2_moe_get_loopres_info(TriPiLoopResInfo *out);
int     tripi_v2_moe_loopres_store_bank(int slot, int n);
int     tripi_v2_moe_loopres_route(int pass_idx, int site_idx, int n);

// Native 1-Layer Qwen3.5 / Qwen3.8 / Ternary-Bonsai-2.5 MTP Drafter (100% lossless!)
typedef struct {
    const float   *enorm;            // [H]
    const float   *hnorm;            // [H]
    const uint8_t *eh_proj;          // [H, 2*H]
    int32_t        t_eh_proj;
    const float   *attn_norm;        // [H]
    const float   *ffn_norm;         // [H]
    const float   *q_norm;           // [HD]
    const float   *k_norm;           // [HD]
    const float   *shared_head_norm; // [H] (optional, falls back to M.spec.out_norm)
    const uint8_t *wq, *wk, *wv, *wo;
    int32_t        tq, tk, tv, to;
    const uint8_t *wgate, *wup, *wdown;
    int32_t        tgate, tup, tdown;
    int32_t        ff;
    // Optional fast draft head override (e.g., standalone Q3_K MTP output.weight; NULL -> share target output.weight)
    const uint8_t *head_w_opt;
    int32_t        head_type_opt;
    int32_t        head_use_hdmd;    // 1 if head_w_opt (or shared target output.weight) is Hadamard-folded
} TriPiMoeMtpSpec;
int     tripi_v2_moe_mtp_init(const TriPiMoeMtpSpec *spec);
void    tripi_v2_moe_mtp_free(void);
void    tripi_v2_moe_mtp_reset_kv(void);
// Advance MTP KV cache by n tokens (toks[n], h_in[n, H]) starting at pos0; returns argmax for last token (if do_head), writes post-shared_head_norm h_out[H] if non-NULL.
int32_t tripi_v2_moe_mtp_step(const int32_t *toks, const float *h_in, int n, int pos0, int do_head, float *out_h_opt);
// KV-only MTP cache append/refresh (skips unused Q, attention, O-proj, SwiGLU FFN, and head - byte-identical KV!).
void    tripi_v2_moe_mtp_append_kv(const int32_t *toks, const float *h_in, int n, int pos0);

// Continuous Batched B=1..8 Multi-Slot MoE Decode, Prefill & Rollback APIs (tripi_moe_batch.inc)
void    tripi_v2_moe_slot_free_all(void);
int     tripi_v2_moe_slot_ensure(int slot_id, int min_cap, int need_spec);
int     tripi_v2_moe_slot_reset(int slot_id);
int     tripi_v2_moe_slot_copy(int dst_slot, int src_slot);
int     tripi_v2_moe_slot_save(int slot_id, int n_pos);
int     tripi_v2_moe_slot_get_pos(int slot_id);
size_t  tripi_v2_moe_slot_serialized_size(int slot_id);
int     tripi_v2_moe_slot_serialize(int slot_id, void *buf, size_t buf_cap, size_t *out_bytes);
int     tripi_v2_moe_slot_deserialize(int slot_id, const void *buf, size_t len, int *out_n_pos);
void    tripi_v2_moe_head_batch_argmax(const float *h_all, int M_tok, int32_t *out_ids);
int     tripi_v2_moe_batch_snapshot(int B, const int32_t *slot_ids);
int     tripi_v2_moe_batch_commit(
    int B, const int32_t *slot_ids, const int32_t *pos0s,
    const int32_t *n_accs, const int32_t *m_vers
);
int     tripi_v2_moe_batch_forward(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax_opt, float *out_h_final_opt
);
int     tripi_v2_moe_batch_begin(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify
);
void    tripi_v2_moe_batch_attn_prep(
    int layer, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    int is_verify, float *npu_hin_va
);
void    tripi_v2_moe_batch_end(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    int is_verify, int emit_all_h, float *out_h_final_opt, int32_t *out_argmax_opt
);
void    tripi_v2_moe_head_batch_logits_f16(const float *h_all, int M_tok, uint16_t *out_logits_f16);

// ============================================================================
// Architecture 3: Qwen4-35B-A3B (qwen4exp) - 4-Stream Hyper-Connections +
// Streaming 3-Gram PLE + Sigmoid-Gated DeltaNet + QSA Sparse Attention +
// 256E MoE + Gated Shared Expert + Native MTP (blk.40) + Zhouyi V3 NPU Split!
// ============================================================================
typedef struct {
    // Hyper-Connections (pre-attention & pre-FFN)
    const float   *hc_attn_norm;       // [HC * H] F32
    const uint8_t *hc_attn_di;         // merged [HC_LR + HC, HC * H] (or NULL if separate)
    const uint8_t *hc_attn_down;       // separate [HC_LR, HC * H]
    const uint8_t *hc_attn_inject;     // separate [HC, HC * H]
    const uint8_t *hc_attn_up;         // [HC * H, HC_LR]
    int32_t        t_hc_attn_di, t_hc_attn_down, t_hc_attn_inject, t_hc_attn_up;

    const float   *hc_ffn_norm;        // [HC * H] F32
    const uint8_t *hc_ffn_di;          // merged [HC_LR + HC, HC * H] (or NULL if separate)
    const uint8_t *hc_ffn_down;        // separate [HC_LR, HC * H]
    const uint8_t *hc_ffn_inject;      // separate [HC, HC * H]
    const uint8_t *hc_ffn_up;          // [HC * H, HC_LR]
    int32_t        t_hc_ffn_di, t_hc_ffn_down, t_hc_ffn_inject, t_hc_ffn_up;

    // Optional prefill-packed USMMLA/SMMLA HC weights
    const uint8_t *hc_attn_di_pf, *hc_attn_up_pf;
    const uint8_t *hc_ffn_di_pf,  *hc_ffn_up_pf;
    int32_t        t_hc_attn_di_pf, t_hc_attn_up_pf, t_hc_ffn_di_pf, t_hc_ffn_up_pf;

    // Layer type flags
    int32_t        is_recr;            // 1 = GDN (sigmoid gate), 0 = QSA Gated Full Attention
    int32_t        is_ple;             // 1 = Layer-1 Streaming 3-Gram PLE

    // GDN weights (is_recr == 1)
    const uint8_t *wqkv_z;             // merged [12288, H] (or NULL if separate wqkv + wz)
    const uint8_t *wqkv, *wz;          // separate [8192, H], [4096, H]
    const uint8_t *wba;                // merged [64, H] (beta 0..32, alpha 32..64)
    const uint8_t *wbeta, *walpha;     // separate [32, H], [32, H]
    const uint8_t *ssm_out;            // [H, 4096]
    int32_t        t_qkv_z, t_qkv, t_z, t_ba, t_beta, t_alpha, t_ssm_out;
    const uint8_t *wqkv_z_pf, *ssm_out_pf;
    int32_t        t_qkv_z_pf, t_ssm_out_pf;
    const float   *conv_w;             // [4, 8192] tap-major F32
    const float   *ssm_a;              // [32] F32
    const float   *ssm_dt_bias;        // [32] F32
    const float   *ssm_norm;           // [128] F32

    // QSA Gated Full Attention weights (is_recr == 0)
    const uint8_t *wq, *wk, *wv, *wo;  // wq=[2*NH*HD, H], wk/wv=[NKV*HD, H], wo=[H, NH*HD]
    int32_t        tq, tk, tv, to;
    const uint8_t *wq_pf, *wk_pf, *wv_pf, *wo_pf;
    int32_t        tq_pf, tk_pf, tv_pf, to_pf;
    const float   *q_norm, *k_norm;    // [HD] F32
    const uint8_t *idx_q_w, *idx_k_w;  // [IDX_NH*IDX_HD, H], [IDX_HD, H] (BF16)
    int32_t        t_idx_q, t_idx_k;
    const float   *idx_q_norm, *idx_k_norm; // [IDX_HD] F32
    int32_t        qsa_kpool;          // 4 (or 0 for dense)

    // Layer-1 PLE weights (is_ple == 1)
    const uint8_t *ple_key_w, *ple_val_w; // [HC*H, H], [H, H] (BF16)
    int32_t        t_ple_key, t_ple_val;
    const float   *ple_norm_key, *ple_norm_query, *ple_norm_conv; // [HC*H] F32
    const float   *ple_conv_w;         // [4, HC*H] tap-major F32 (converted from F16!)

    // 256-Expert MoE + Gated Shared Expert
    const float   *router_w;           // [NE, H] F32
    const uint8_t *wgate_exps, *wup_exps, *wdown_exps;
    int32_t        tgate, tup, tdown;
    uint64_t       gate_stride, up_stride, down_stride;
    int32_t        shexp_ff;
    const float   *shexp_gate_inp;     // [H] F32
    const uint8_t *wshexp_gate, *wshexp_up, *wshexp_down;
    int32_t        tshexp_gate, tshexp_up, tshexp_down;
    const uint8_t *wshexp_gate_pf, *wshexp_up_pf, *wshexp_down_pf;
    int32_t        tshexp_gate_pf, tshexp_up_pf, tshexp_down_pf;
} TriPiQ4Layer;

typedef struct {
    int32_t nl, has_mtp;               // nl=40 trunk layers, has_mtp=1 if blk.40 loaded
    int32_t H, HC, HC_LR;              // 2048, 4, 256
    int32_t NH, NKV, HD, rope_dim;     // 16, 2, 256, 64
    int32_t NE, TOPK, FF, vocab, tmax; // 256, 8, 512, 248320, 4096
    int32_t gdn_nk, gdn_nv, gdn_dk, gdn_dv, gdn_dconv; // 16, 32, 128, 128, 4
    int32_t idx_nh, idx_hd, idx_top_k, idx_kpool;      // 4, 128, 2048, 4
    float   eps, rope_theta;

    // Streaming 3-gram PLE file descriptor & hash metadata (0 RAM!)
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

    // Globals
    const uint8_t *tok_embd;
    int32_t        tok_embd_type;
    const float   *hc_head_norm;       // [HC * H] F32
    const uint8_t *hc_head_down;       // [HC_LR, HC * H]
    const uint8_t *hc_head_up;         // [HC * H, HC_LR]
    int32_t        t_hc_head_down, t_hc_head_up;
    const uint8_t *output_w;           // [vocab, H]
    int32_t        output_type;

    // Native MTP (blk.40) weights (valid when has_mtp == 1)
    const uint8_t *mtp_eh_proj;        // [H, 2 * H]
    int32_t        t_mtp_eh_proj;
    const float   *mtp_enorm;          // [H] F32
    const float   *mtp_hnorm;          // [HC * H] F32 (single 8192-wide RMSNorm!)
    const float   *mtp_hc_head_norm;   // [HC * H] F32
    const uint8_t *mtp_hc_head_down;   // [HC_LR, HC * H]
    const uint8_t *mtp_hc_head_up;     // [HC * H, HC_LR]
    int32_t        t_mtp_hc_head_down, t_mtp_hc_head_up;

    const TriPiQ4Layer *layers;        // length = nl + has_mtp
} TriPiQ4Spec;

int     tripi_v2_q4_init(const TriPiQ4Spec *spec);
int     tripi_v2_q4_set_lora(const TriPiLoraSpec *spec);
int     tripi_v2_q4_set_lora_scale(float scale_mult);
void    tripi_v2_q4_free(void);
void    tripi_v2_q4_reset_kv(void);
int32_t tripi_v2_q4_prefill(const int32_t *ids, int n, int pos0, float *out_h_final_opt, int do_head);
int32_t tripi_v2_q4_prefill_embeds(const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_final_opt, int do_head);
int32_t tripi_v2_q4_step(int32_t tok, int pos, float *out_h_final_opt, int head_r0, int head_r1, float *out_best_val);
void    tripi_v2_q4_body_step(int32_t tok, int pos, float *out_h_final, float *out_h_nextn_opt);
void    tripi_v2_q4_head_slice(const float *h_final, int r0, int r1, float *out_val, int32_t *out_id);
void    tripi_v2_q4_head_batch_slice(const float *h_all, int M_tok, int r0, int r1, float *out_vals, int32_t *out_ids);
void    tripi_v2_q4_logits(const float *h_final, float *out_logits);
void    tripi_v2_q4_get_h_nextn(int row, float *out_8192);

// Multi-row verification + DFlash2 aux stream-mean capture + lossless GDN/PLE rollback
void    tripi_v2_q4_set_routing(int topk_override, int wyn_mode, float global_alpha);
void    tripi_v2_q4_set_aux_layers(const int32_t *layer_ids, int n_aux);
int     tripi_v2_q4_get_aux(float *out_aux, int n_rows);
void    tripi_v2_q4_set_next_verify_keep_rows(int keep_rows);
void    tripi_v2_q4_verify_batch(const int32_t *ids, int M_tok, int pos0, int32_t *out_argmax, float *out_h_final_opt);
void    tripi_v2_q4_snapshot_state(void);
void    tripi_v2_q4_restore_state(void);
void    tripi_v2_q4_commit_spec_state(const int32_t *accepted_ids, int pos0, int n_acc, int M_verified);

// Native MTP (blk.40) speculative drafter API (shares output.weight, independent KV/QSA cache!)
void    tripi_v2_q4_mtp_reset(void);
void    tripi_v2_q4_mtp_feed_batch(const int32_t *toks, const float *h_nextn_rows, int n, int pos0);
int32_t tripi_v2_q4_mtp_step(int32_t tok, int pos, const float *h_in_8192, float *out_h_next_8192,
                             float *out_h_final_opt, int head_r0, int head_r1, float *out_best_val);
int32_t tripi_v2_q4_mtp_step_ex(int32_t tok, int pos, const float *h_in_8192, float *out_h_next_8192,
                                float *out_h_final_opt, int head_r0, int head_r1,
                                float *out_best_val, float *out_margin);

// Zhouyi V3 NPU 3-Way Heterogeneous Partial-Expert Prefill Bridge (matches TriPiNpuMoeExpertsEngine!)
void    tripi_v2_q4_embed_batch(const int32_t *ids, int n, int pos0);
void    tripi_v2_q4_embed_override(const int32_t *ids, const float *embeds, int n, int pos0);
int     tripi_v2_q4_cpu_layer_prep_npu(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    float *npu_hin_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
);
int     tripi_v2_q4_cpu_layer_prep_npu_ex(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    const int32_t *s_ladder, int n_ladder,
    float *npu_hin_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts,
    TriPiNpuPrepTelemetry *tel_out
);
int     tripi_v2_q4_load_ttrans(const char *path, const char *expected_fp_opt);
void    tripi_v2_q4_run_cpu_exps_cur(int layer, int n, const int32_t *top_ids, const float *top_wts, int exp_lo, int exp_hi);
void    tripi_v2_q4_merge_npu_delta(int n, const float *npu_delta_va);
void    tripi_v2_q4_finish_chunk_head(int n, float *out_h_final, float *out_h_nextn_opt);

// Per-session exact prefix state cache (KV + QSA Indexer + GDN + Conv + PLE-Conv + tok_hist + last_h_nextn)
int     tripi_v2_q4_slot_save(int slot_id, int n_pos, const float *last_h_nextn_opt);
int     tripi_v2_q4_slot_load(int slot_id, int *out_n_pos, float *out_last_h_nextn_opt);
void    tripi_v2_q4_slot_free_all(void);

// Continuous Batched B=1..8 Multi-Slot Qwen4 Decode, Delta Prefill, MTP & Rollback APIs
int     tripi_v2_q4_slot_ensure(int slot_id, int min_cap, int need_spec);
int     tripi_v2_q4_slot_reset(int slot_id);
int     tripi_v2_q4_slot_copy(int dst_slot, int src_slot);
int     tripi_v2_q4_slot_get_pos(int slot_id);
int     tripi_v2_q4_slot_get_last_h(int slot_id, float *out_8192);
size_t  tripi_v2_q4_slot_serialized_size(int slot_id);
int     tripi_v2_q4_slot_serialize(int slot_id, void *buf, size_t buf_cap, size_t *out_bytes);
int     tripi_v2_q4_slot_deserialize(int slot_id, const void *buf, size_t len, int *out_n_pos);

// Qwen4 `MHSP` v1 hybrid-state page wrappers (pure-C codec lives in tripi_qwen4_mhsp.c)
size_t  tripi_v2_q4_slot_mhsp_size(int slot_id);
int     tripi_v2_q4_slot_mhsp_serialize(int slot_id,
                                        const uint8_t *model_fp,
                                        const uint8_t *tokenizer_fp,
                                        const uint8_t *adapter_fp_opt,
                                        const uint8_t *prefix_sha_opt,
                                        void *buf, size_t buf_cap, size_t *out_bytes);
int     tripi_v2_q4_slot_mhsp_restore(int slot_id, const void *page, size_t len,
                                      const uint8_t *model_fp, const uint8_t *tokenizer_fp,
                                      uint8_t *out_prefix_sha_opt, int *out_n_pos);
int     tripi_v2_q4_slot_mhsp_restore_qsa_only(int slot_id, const void *page, size_t len,
                                               const uint8_t *model_fp, const uint8_t *tokenizer_fp,
                                               uint8_t *out_prefix_sha_opt, int *out_n_pos);
int     tripi_v2_q4_mhsp_validate(const void *page, size_t len,
                                  const uint8_t *model_fp, const uint8_t *tokenizer_fp,
                                  const uint8_t *adapter_fp_opt,
                                  char *err, size_t err_cap);
int     tripi_v2_q4_batch_snapshot(int B, const int32_t *slot_ids);
int     tripi_v2_q4_batch_forward(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax_opt, float *out_h_final_opt, float *out_h_nextn_opt
);
int     tripi_v2_q4_batch_commit(
    int B, const int32_t *slot_ids, const int32_t *pos0s,
    const int32_t *n_accs, const int32_t *m_vers
);
int     tripi_v2_q4_batch_mtp_step(
    int B, const int32_t *slot_ids, const int32_t *pos_arr, const int32_t *toks,
    const float *h_in_all, float *out_h_next_all, float *out_h_final_opt,
    int head_r0, int head_r1, int32_t *out_ids, float *out_vals
);
int     tripi_v2_q4_batch_mtp_feed(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_toks, const float *flat_h_nextn_opt
);
void    tripi_v2_q4_head_batch_logits_f16(const float *h_all, int M_tok, uint16_t *out_logits_f16);
void    tripi_v2_q4_head_batch_argmax(const float *h_all, int M_tok, int32_t *out_ids);
void    tripi_v2_q4_set_next_kv_config(int kv_type);
int     tripi_v2_q4_configure_kv(int kv_type);
int     tripi_v2_q4_get_kv_type(void);
uint64_t tripi_v2_q4_get_kv_bytes(void);

// Vectorized 8-Core NEON Batched Stochastic Speculative Verify (C/NEON analog of oMLX PR #6203!)
// Supports per-request temperature, top_k (1..64 or 0 for exact wide top-p), top_p, and sparse Q_width draft support.
// draft_q_ids_opt/draft_q_probs_opt: [B, K_max, Q_width] (NULL or Q_width<=0 => greedy point-mass q(draft_tok)=1).
int     tripi_v2_verify_stochastic_batch_f16(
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
int     tripi_v2_verify_stochastic_batch_f32(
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

// Optional async Mali-G720 Shared-Expert offload hooks (zero link-time Vulkan coupling)
typedef int (*TriPiGpuShexpSubmitFn)(int layer, const float *h_in, int M);
typedef int (*TriPiGpuShexpWaitAddFn)(int M, float *out_accum);
void    tripi_v2_moe_set_gpu_shexp(TriPiGpuShexpSubmitFn submit_fn, TriPiGpuShexpWaitAddFn wait_add_fn, int min_m, int max_m);
void    tripi_v2_q4_set_gpu_shexp(TriPiGpuShexpSubmitFn submit_fn, TriPiGpuShexpWaitAddFn wait_add_fn, int min_m, int max_m);

// NVMe Tiered Weight Store & Phase 0 Routing Tracer hooks
void    tripi_v2_q4_set_stream_store(TriPiStreamStore *store, int prefetch_mode, int prefill_bypass);
void    tripi_v2_q4_set_ple_store(TriPiStreamStore *store);
int     tripi_v2_q4_get_last_error(void);
void    tripi_v2_q4_clear_error(void);
int     tripi_v2_q4_set_trace(const char *path);
void    tripi_v2_q4_get_prefetch_stats(uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total);
void    tripi_v2_q4_reset_prefetch_stats(void);
void    tripi_v2_q4_get_policy_stats(TriPiStreamPolicyStats *out);

typedef struct {
    uint16_t expert_id;
    uint16_t prob_q15;
} TriPiTransitionEntry;

void    tripi_v2_moe_set_stream_store(TriPiStreamStore *store, int prefetch_mode, int prefill_bypass);
int     tripi_v2_moe_set_transition_table(
            const TriPiTransitionEntry *entries, int n_layers, int n_experts, int top_k, uint16_t min_prob_q15);
int     tripi_v2_moe_get_last_error(void);
void    tripi_v2_moe_clear_error(void);
int     tripi_v2_moe_set_trace(const char *path);
void    tripi_v2_moe_get_prefetch_stats(uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total);
void    tripi_v2_moe_reset_prefetch_stats(void);
void    tripi_v2_moe_get_policy_stats(TriPiStreamPolicyStats *out);

// ============================================================================
// Native gpt-oss (OpenAI MoE: MXFP4 + SWA/Full + Attn Sinks + YaRN + Biases)
// + Native Eagle3 Speculative Drafter (1-layer Q8_0)
// ============================================================================
typedef struct {
    const float   *attn_norm;      // [H] F32
    const float   *post_attn_norm; // [H] F32
    const uint8_t *wq;             // [NH*HD, H]
    const float   *bq;             // [NH*HD] F32
    const uint8_t *wk;             // [NKV*HD, H]
    const float   *bk;             // [NKV*HD] F32
    const uint8_t *wv;             // [NKV*HD, H]
    const float   *bv;             // [NKV*HD] F32
    const uint8_t *wo;             // [H, NH*HD]
    const float   *bo;             // [H] F32
    const float   *attn_sinks;     // [NH] F32
    const float   *router_w;       // [NE, H] F32
    const float   *router_b;       // [NE] F32
    int32_t        tq, tk, tv, to;
    int32_t        tgate, tup, tdown;
    int32_t        is_swa;         // 1 = SWA window, 0 = full causal
    // Optional resident pointers (NULL in NVMe streaming mode)
    const uint8_t *wgate_exps;
    const uint8_t *wup_exps;
    const uint8_t *wdown_exps;
    const float   *bgate_exps;
    const float   *bup_exps;
    const float   *bdown_exps;
    size_t         gate_stride, up_stride, down_stride;
} TriPiGptOssLayer;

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
    int32_t        tap_layers[3];  // Eagle3 tapped layers (e.g. 24, 30, 36); -1 disables
    const TriPiGptOssLayer *layers;
} TriPiGptOssSpec;

int     tripi_v2_gptoss_init(const TriPiGptOssSpec *spec);
int     tripi_v2_gptoss_set_lora(const TriPiLoraSpec *spec);
int     tripi_v2_gptoss_set_lora_scale(float scale_mult);
void    tripi_v2_gptoss_free(void);
void    tripi_v2_gptoss_reset_kv(void);
void    tripi_v2_gptoss_set_stream_store(TriPiStreamStore *store, int prefetch_mode, int prefill_bypass);
int     tripi_v2_gptoss_set_transition_table(
            const TriPiTransitionEntry *entries, int n_layers, int n_experts, int top_k, uint16_t min_prob_q15);
int     tripi_v2_gptoss_get_last_error(void);
void    tripi_v2_gptoss_clear_error(void);
int     tripi_v2_gptoss_set_trace(const char *path);
void    tripi_v2_gptoss_get_prefetch_stats(uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total);
void    tripi_v2_gptoss_reset_prefetch_stats(void);
void    tripi_v2_gptoss_get_policy_stats(TriPiStreamPolicyStats *out);
void    tripi_v2_gptoss_set_prefetch_lookahead(int max_lookahead);
int32_t tripi_v2_gptoss_prefill(const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head);
int32_t tripi_v2_gptoss_step(int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val);
void    tripi_v2_gptoss_logits(const float *h_final, float *out_logits);
void    tripi_v2_gptoss_verify_batch(const int32_t *ids, int M_tok, int pos0, int32_t *out_argmax, float *out_h_opt);
int     tripi_v2_gptoss_get_eagle3_feats(int row, float *out_3h);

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
    const uint8_t *tok_embd;      // shared from target model if Eagle3 has no own tok_embd
    int32_t        tok_embd_type;
    const float   *enc_norm;      // [H_in_enc] F32 (if norm_before_fc)
    const uint8_t *fc_w;          // [H, H_in_enc]
    int32_t        t_fc;
    const float   *attn_norm;     // [H] F32 (token embd norm)
    const float   *attn_norm_2;   // [H] F32 (hidden g norm)
    const uint8_t *wq, *wk, *wv, *wo;
    int32_t        tq, tk, tv, to;
    const float   *ffn_norm;      // [H] F32
    const uint8_t *wgate, *wup, *wdown;
    int32_t        tgate, tup, tdown;
    const float   *output_norm;   // [H] F32
    const uint8_t *output_w;      // [vocab, H]
    int32_t        t_output;
} TriPiEagle3Spec;

int     tripi_v2_eagle3_init(const TriPiEagle3Spec *spec);
void    tripi_v2_eagle3_free(void);
void    tripi_v2_eagle3_reset_kv(void);
void    tripi_v2_eagle3_encode(const float *feats_3h, int M, float *out_g);
void    tripi_v2_eagle3_feed_batch(const int32_t *toks, const float *g_rows, int M, int pos0);
int32_t tripi_v2_eagle3_step(int32_t tok, int pos, const float *g_in, float *out_h_next,
                             int head_r0, int head_r1, float *out_best_val);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif // TRIPI_V2_H
