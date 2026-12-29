/*
 * tripi_nemotron_h.h - Native C11 support for NVIDIA Nemotron-H MoE
 * (nvidia/Nemotron-Labs-Cascade-3-30B-A3B, general.architecture = nemotron_h_moe).
 *
 * Hybrid 52-layer architecture:
 *   - 23 Mamba-2 SSM layers ('M'): causal conv1d + selective scan + grouped gated RMSNorm
 *   - 23 Sparse MoE layers  ('E'): 128 routed experts (top-6, ReLU2, sigmoid + e_score_correction_bias)
 *                                  + 1 shared expert (ReLU2, non-gated)
 *   -  6 GQA Attention layers ('*'): 32 Q heads, 2 KV heads, head_dim=128, partial RoPE (rope_dim=84)
 *
 * Verified against Cha0tikdxv/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M-GGUF tensor layout.
 */
#ifndef TRIPI_NEMOTRON_H_H
#define TRIPI_NEMOTRON_H_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_gguf.h"
#include "tripi_hybrid_cache.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_NH_MAX_LAYERS 128
#define TRIPI_NH_MAX_TOOL_PARAMS 16
#define TRIPI_NH_MAX_TOOL_CALLS  8

/* Hybrid layer types in nemotron_h_moe */
typedef enum {
    TRIPI_NH_LAYER_MAMBA2 = 0, /* 'M' - Mamba-2 SSM block */
    TRIPI_NH_LAYER_MOE    = 1, /* 'E' - Sparse ReLU2 MoE + shared expert block */
    TRIPI_NH_LAYER_ATTN   = 2, /* '*' - Partial-RoPE GQA attention block (no FFN) */
} TriPiNemotronHLayerType;

/* KV cache storage precision for the Attention ('*') layers */
typedef enum {
    TRIPI_NH_KV_F16  = 0, /* IEEE 754 binary16 (default) */
    TRIPI_NH_KV_Q8_0 = 1, /* Symmetric block-32 Q8_0 quantization */
    TRIPI_NH_KV_F32  = 2, /* Full FP32 (reference / highest precision) */
} TriPiNemotronHKvType;

typedef struct {
    int32_t n_layers;
    int32_t hidden_size;
    int32_t vocab_size;
    int32_t max_context;
    float   rms_norm_eps;

    /* GQA Attention parameters ('*' layers) */
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t rope_dim;
    float   rope_theta;

    /* Mamba-2 SSM parameters ('M' layers) */
    int32_t ssm_conv_kernel;
    int32_t ssm_state_size;
    int32_t ssm_n_groups;
    int32_t ssm_inner_size;
    int32_t ssm_n_heads;      /* nemotron_h_moe.ssm.time_step_rank */
    int32_t ssm_head_dim;     /* ssm_inner_size / ssm_n_heads */
    float   ssm_dt_min;       /* <= 0 disables lower clamp beyond softplus */
    float   ssm_dt_max;       /* <= 0 disables upper clamp */

    /* Sparse MoE parameters ('E' layers) */
    int32_t n_experts;
    int32_t n_experts_used;
    int32_t moe_ff_size;
    int32_t shared_ff_size;
    int32_t n_shared_experts;
    bool    norm_topk_prob;
    float   routed_scaling_factor;

    /* Per-layer hybrid pattern */
    TriPiNemotronHLayerType layer_types[TRIPI_NH_MAX_LAYERS];
    int32_t n_mamba_layers;
    int32_t n_moe_layers;
    int32_t n_attn_layers;
} TriPiNemotronHConfig;

typedef struct {
    int32_t              max_seq_len; /* 0 -> default 8192 */
    int32_t              n_threads;   /* <= 1 -> single-threaded */
    TriPiNemotronHKvType kv_type;     /* default TRIPI_NH_KV_F16 */
    int32_t              chunk_size;  /* prefill chunk size; 0 -> default 128 */
} TriPiNemotronHOpts;

typedef struct {
    uint64_t tokens_prefilled;
    uint64_t tokens_decoded;
    double   prefill_s;
    double   decode_s;
    size_t   ssm_state_bytes;
    size_t   kv_cache_bytes;
} TriPiNemotronHStats;

typedef struct TriPiNemotronH      TriPiNemotronH;
typedef struct TriPiNemotronHState TriPiNemotronHState;

/* Populate default config for nvidia/Nemotron-Labs-Cascade-3-30B-A3B. */
void tripi_nh_config_cascade3_default(TriPiNemotronHConfig *cfg);

/* Auto-detect per-layer types ('M', 'E', '*') from GGUF arrays and/or hybrid_override_pattern.
 * Priority: pattern_opt (if non-NULL and length == n_layers), else kv_heads[i] > 0 -> '*',
 * ff_lens[i] > 0 -> 'E', otherwise -> 'M'. Returns 0 on success, <0 on invalid input. */
int tripi_nh_detect_layer_types(
    const int32_t *ff_lens,
    const int32_t *kv_heads,
    int32_t n_layers,
    const char *pattern_opt,
    TriPiNemotronHLayerType *out_types
);

/* Extract TriPiNemotronHConfig from an open GGUF file (architecture == "nemotron_h_moe"). */
int tripi_nh_config_from_gguf(
    const TriPiGguf *g,
    TriPiNemotronHConfig *cfg,
    char *err_buf,
    size_t err_cap
);

/* Open a GGUF-backed Nemotron-H MoE model for native CPU inference. */
TriPiNemotronH *tripi_nh_open_gguf(
    const TriPiGguf *g,
    const TriPiNemotronHOpts *opts,
    char *err_buf,
    size_t err_cap
);

/* Create a self-contained synthetic FP32 Nemotron-H MoE model with deterministic
 * seeded weights (for unit tests and prefill/decode parity verification). */
TriPiNemotronH *tripi_nh_create_synthetic(
    const TriPiNemotronHConfig *cfg,
    const TriPiNemotronHOpts *opts,
    uint64_t seed,
    char *err_buf,
    size_t err_cap
);

void tripi_nh_close(TriPiNemotronH *m);

const TriPiNemotronHConfig *tripi_nh_config(const TriPiNemotronH *m);
void    tripi_nh_stats(const TriPiNemotronH *m, TriPiNemotronHStats *out);
int32_t tripi_nh_pos(const TriPiNemotronH *m);

/* Reset all Mamba-2 conv/SSM states and Attention KV caches to position 0. */
void tripi_nh_reset(TriPiNemotronH *m);

/* Save / restore full recurrent + KV cache state (checkpointing). */
TriPiNemotronHState *tripi_nh_state_save(const TriPiNemotronH *m);
int  tripi_nh_state_restore(TriPiNemotronH *m, const TriPiNemotronHState *st);
void tripi_nh_state_free(TriPiNemotronHState *st);

/* ============================================================================
 * CHSP v1 self-describing hybrid-state page codec (Cascade family)
 * ============================================================================
 *
 * Wire format: 152-byte little-endian common envelope (magic "CHSP", version 1,
 * flags 0, header_bytes, payload_bytes, n_pos, tmax, four 32-byte fingerprints)
 * followed by the family header (13 u32 geometry fields, kv_type u8,
 * last_hidden_valid u8, position_contract_len u16, layer_pattern_len u16, then
 * those two byte strings) and the payload (per Mamba layer conv then SSM FP32,
 * per attention layer K then V in kv_type, then last_hidden FP32).
 *
 * Every length is bounds-checked before a copy and every rejection fails closed.
 */

/* Total CHSP byte length for the model's current position (v1 FP32), or 0 when the page
 * cannot be produced (no position, F32 KV, Q8_0 with head_dim % 32 != 0, or a
 * contract/pattern length above the u16 field). Capacity query only. */
size_t tripi_nh_chsp_size(const TriPiNemotronH *m,
                          size_t position_contract_len,
                          size_t layer_pattern_len);

#if defined(__GNUC__) || defined(__clang__)
#define TRIPI_NH_CHSP_EXPORT __attribute__((visibility("default")))
#else
#define TRIPI_NH_CHSP_EXPORT
#endif

/* Capacity-only CHSP byte length with explicit recurrent quantization mode
 * (0=v1 FP32, 1=v2 Int8Group32, 2=v2 Bf16). Computes required output buffer
 * capacity from geometry without quantizing SSM values; finite FP32 states that
 * overflow the v2 codec range (Int8Group32 scale overflow or BF16 overflow) still
 * return a non-zero capacity here and fail closed during tripi_nh_chsp_serialize_ex(). */
TRIPI_NH_CHSP_EXPORT
size_t tripi_nh_chsp_size_ex(const TriPiNemotronH *m,
                             int recurrent_quant,
                             size_t position_contract_len,
                             size_t layer_pattern_len);

/* Serialize the live state at m->pos into out_buf (v1 FP32). adapter_fp may be NULL
 * (all-zero adapter fingerprint). Returns 0 on success and writes *out_len;
 * returns <0, sets *out_len = 0, leaves the model untouched, and leaves out_buf
 * contents unspecified on any fail-closed condition. */
int tripi_nh_chsp_serialize(const TriPiNemotronH *m,
                            const uint8_t model_fp[32],
                            const uint8_t tok_fp[32],
                            const uint8_t adapter_fp[32],
                            const uint8_t prefix_sha[32],
                            const char *position_contract,
                            const char *layer_pattern,
                            uint8_t *out_buf,
                            size_t out_cap,
                            size_t *out_len);

/* Serialize the live state at m->pos with explicit recurrent quantization mode
 * (0=v1 FP32, 1=v2 Int8Group32, 2=v2 Bf16). Fails closed on any guard violation
 * or v2 codec overflow (Int8Group32 scale overflow for |x| >= 8,321,040.0f;
 * BF16 overflow for |x| >= 3.3961775e38f). On error, writes a diagnostic into err
 * (when non-NULL), sets *out_len = 0, leaves the model untouched, and leaves
 * out_buf contents unspecified (caller must not consume out_buf on error). */
TRIPI_NH_CHSP_EXPORT
int tripi_nh_chsp_serialize_ex(const TriPiNemotronH *m,
                               int recurrent_quant,
                               const uint8_t model_fp[32],
                               const uint8_t tok_fp[32],
                               const uint8_t adapter_fp[32],
                               const uint8_t prefix_sha[32],
                               const char *position_contract,
                               const char *layer_pattern,
                               uint8_t *out_buf,
                               size_t out_cap,
                               size_t *out_len,
                               char *err,
                               size_t err_cap);

/* Opt-in v2 recurrent quantization capture helpers on TriPiEngine (preserving
 * tripi_engine_nh_chsp_size / tripi_engine_nh_chsp_serialize v1 FP32 defaults). */
struct TriPiEngine;

TRIPI_NH_CHSP_EXPORT
size_t tripi_nh_chsp_layer_pattern(const TriPiNemotronH *m, char *out, size_t cap);

TRIPI_NH_CHSP_EXPORT
size_t tripi_engine_nh_chsp_layer_pattern(const struct TriPiEngine *eng, char *out, size_t cap);

TRIPI_NH_CHSP_EXPORT
size_t tripi_engine_nh_chsp_size_ex(const struct TriPiEngine *eng,
                                    TriPiHybridRecurrentQuant rq,
                                    size_t position_contract_len,
                                    size_t layer_pattern_len);

TRIPI_NH_CHSP_EXPORT
int tripi_engine_nh_chsp_serialize_ex(const struct TriPiEngine *eng,
                                      TriPiHybridRecurrentQuant rq,
                                      const uint8_t model_fp[32],
                                      const uint8_t tok_fp[32],
                                      const uint8_t adapter_fp[32],
                                      const uint8_t prefix_sha[32],
                                      const char *position_contract,
                                      const char *layer_pattern,
                                      uint8_t *out_buf,
                                      size_t out_cap,
                                      size_t *out_len,
                                      char *err,
                                      size_t err_cap);

/* Pure validation of a CHSP page against this model: envelope, page tmax (which must
 * equal the served max_seq_len), model / tokenizer / adapter fingerprints, served
 * geometry, derived section lengths, and FP32 finiteness. Mutates nothing.
 * expected_adapter_fp may be NULL to skip the adapter check.
 * Returns 0 when the page is acceptable, <0 with a message in err otherwise. */
int tripi_nh_chsp_validate(const TriPiNemotronH *m,
                           const uint8_t *buf,
                           size_t len,
                           const uint8_t expected_model_fp[32],
                           const uint8_t expected_tok_fp[32],
                           const uint8_t expected_adapter_fp[32],
                           char *err,
                           size_t err_cap);

/* Validate a CHSP page against this model and the expected fingerprints, then
 * restore Mamba conv/SSM, attention K/V, last_hidden, pos, and last_hidden_valid.
 * expected_adapter_fp may be NULL to skip the adapter check.
 * Returns 0 on success, <0 with a message in err on any fail-closed condition. */
int tripi_nh_chsp_restore(TriPiNemotronH *m,
                          const uint8_t *buf,
                          size_t len,
                          const uint8_t expected_model_fp[32],
                          const uint8_t expected_tok_fp[32],
                          const uint8_t expected_adapter_fp[32],
                          char *err,
                          size_t err_cap);

/* Same validation and attention/last_hidden restore as tripi_nh_chsp_restore,
 * but Mamba conv and SSM state are zeroed before the attention KV is written so
 * no stale recurrent state can leak into an attention-only ablation. */
int tripi_nh_chsp_restore_attn_only(TriPiNemotronH *m,
                                    const uint8_t *buf,
                                    size_t len,
                                    const uint8_t expected_model_fp[32],
                                    const uint8_t expected_tok_fp[32],
                                    const uint8_t expected_adapter_fp[32],
                                    char *err,
                                    size_t err_cap);

/* Prefill n_tokens starting from current position.
 * If out_logits_opt != NULL, writes [vocab_size] FP32 logits for the last token.
 * If out_argmax_opt != NULL, writes the argmax token ID for the last token. */
int tripi_nh_prefill(
    TriPiNemotronH *m,
    const int32_t *tokens,
    int32_t n_tokens,
    float *out_logits_opt,
    int32_t *out_argmax_opt
);

/* Single-token M=1 decode step. */
int tripi_nh_decode_step(
    TriPiNemotronH *m,
    int32_t token,
    float *out_logits_opt,
    int32_t *out_argmax_opt
);

/* Return pointer to [hidden_size] final pre-norm hidden state from the most recent
 * prefill/decode_step, or NULL if no forward pass has run since open/reset. */
const float *tripi_nh_last_hidden(const TriPiNemotronH *m);

/* Project a caller-supplied pre-norm hidden state h [hidden_size] through
 * output_norm + output.weight into out_logits [vocab_size]. Returns 0 on success. */
int tripi_nh_logits_from_hidden(
    TriPiNemotronH *m,
    const float *h,
    float *out_logits
);

/* Return GGUF tensor name used for the LM head ("output.weight" or "token_embd.weight"). */
const char *tripi_nh_output_tensor_name(const TriPiNemotronH *m);

/* Apply final output_norm RMSNorm to h [hidden_size] -> out_norm [hidden_size]. */
int tripi_nh_normalize_output(
    const TriPiNemotronH *m,
    const float *h,
    float *out_norm
);

/* Evaluate LM head over vocabulary slice [r0, r1) on already-normalized h_norm [hidden_size],
 * writing the best logit and global token ID (deterministic lowest-ID tie-breaking). Zero malloc. */
int tripi_nh_head_slice(
    TriPiNemotronH *m,
    const float *h_norm,
    int32_t r0,
    int32_t r1,
    float *out_best_val,
    int32_t *out_best_id
);

/* ============================================================================
 * Exported low-level math kernels (also directly unit-tested)
 * ============================================================================ */

void tripi_nh_rms_norm(
    float *out,
    const float *x,
    const float *w,
    int32_t n,
    float eps
);

/* Cascade-3 K-quant row dots. Production path is SIMD on NEON/SSE2 hosts.
 * The scalar entry is the independent reference used by host parity tests. */
float tripi_nh_dot_kquant_row(const uint8_t *row, int32_t ggml_type, const float *x, int32_t n);
float tripi_nh_dot_kquant_row_scalar(const uint8_t *row, int32_t ggml_type, const float *x, int32_t n);

/* Quantized-activation (Q8_K / Q8_0) ARMv9.2 SDOT row dot & 4-row dot entrypoints + scalar ref. */
float tripi_nh_dot_quant_act_row(const uint8_t *row, int32_t ggml_type, const float *x, int32_t n);
float tripi_nh_dot_quant_act_row_scalar(const uint8_t *row, int32_t ggml_type, const float *x, int32_t n);
void  tripi_nh_dot_quant_act_4rows(const uint8_t *rows_base, size_t row_bytes, int32_t ggml_type,
                                   const float *x, int32_t n, float out4[4]);

/* Grouped gated RMSNorm (MambaRMSNormGated with norm_before_gate = false):
 *   g_i = y_i * silu(z_i), then per-group RMSNorm over (inner_size / n_groups) * w_i. */
void tripi_nh_gated_rms_norm_grouped(
    float *out,
    const float *y,
    const float *z,
    const float *w,
    int32_t inner_size,
    int32_t n_groups,
    float eps
);

/* Causal 1D depthwise conv step + SiLU activation.
 * conv_state layout: [(d_conv - 1), conv_dim] (oldest row first, updated in place).
 * conv_w layout:     [conv_dim, d_conv] (GGUF blk.l.ssm_conv1d.weight [ne0=d_conv, ne1=conv_dim]).
 * conv_b layout:     [conv_dim] (may be NULL). */
void tripi_nh_mamba2_conv1d_step(
    float *xbc_out,
    float *conv_state,
    const float *xbc_in,
    const float *conv_w,
    const float *conv_b,
    int32_t conv_dim,
    int32_t d_conv
);

/* Mamba-2 selective scan single-step recurrence across all heads.
 * ssm_state layout: [n_heads, head_dim, state_size] (updated in place).
 * ssm_a layout:     [n_heads] (stored as negative A = -exp(A_log), per llama.cpp GGUF).
 * ssm_d layout:     [n_heads] (skip connection D).
 * dt_bias layout:   [n_heads] (may be NULL). */
void tripi_nh_mamba2_ssm_step(
    float *y_out,
    float *ssm_state,
    const float *x,
    const float *B,
    const float *C,
    const float *dt_raw,
    const float *dt_bias,
    const float *ssm_a,
    const float *ssm_d,
    int32_t n_heads,
    int32_t head_dim,
    int32_t state_size,
    int32_t n_groups,
    float dt_min,
    float dt_max
);

/* Sigmoid MoE router with e_score_correction_bias, top-k selection, optional
 * norm_topk_prob (w /= sum(w) + 1e-20), and routed_scaling_factor. */
void tripi_nh_moe_route_sigmoid(
    const float *logits,
    const float *e_score_bias,
    int32_t n_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float scaling_factor,
    int32_t *out_indices,
    float *out_weights
);

/* Squared ReLU in-place: x[i] = max(0, x[i])^2 */
void tripi_nh_relu2_inplace(float *x, int32_t n);

/* Partial NeoX (split-half) RoPE applied to first rope_dim of each head;
 * dimensions [rope_dim .. head_dim) remain untouched. */
void tripi_nh_apply_partial_rope(
    float *vec,
    int32_t n_heads,
    int32_t head_dim,
    int32_t rope_dim,
    int32_t pos,
    float rope_theta
);

/* Reference FP32 GQA attention step for a single query position over [0 .. seq_len-1].
 * q: [n_heads, head_dim], k_cache/v_cache: [seq_len, n_kv_heads, head_dim], out: [n_heads, head_dim]. */
void tripi_nh_gqa_attn_step(
    float *out,
    const float *q,
    const float *k_cache,
    const float *v_cache,
    int32_t seq_len,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim
);

/* ============================================================================
 * Cascade-3 Chat Template, <think>, and <tool_call> XML Parser Helpers
 * ============================================================================ */

typedef struct {
    const char *role;    /* "system", "user", "assistant", "tool" */
    const char *content;
} TriPiNhChatMsg;

typedef struct {
    char name[128];
    char value[1024];
} TriPiNhToolParam;

typedef struct {
    char             function_name[128];
    TriPiNhToolParam params[TRIPI_NH_MAX_TOOL_PARAMS];
    int32_t          n_params;
} TriPiNhToolCall;

typedef struct {
    char           *thinking;
    size_t          thinking_len;
    char           *content;
    size_t          content_len;
    TriPiNhToolCall tool_calls[TRIPI_NH_MAX_TOOL_CALLS];
    int32_t         n_tool_calls;
    bool            has_unclosed_think;
    bool            has_unclosed_tool_call;
} TriPiNhParsedResponse;

/* Format Cascade-3 chat prompt using <|im_start|>/<|im_end|> markers.
 * Returns number of bytes written (excluding NUL), or <0 if buffer too small / error. */
int tripi_nh_format_chat(
    const TriPiNhChatMsg *msgs,
    int32_t n_msgs,
    const char *tools_xml_opt,
    bool enable_thinking,
    bool add_generation_prompt,
    char *out_buf,
    size_t out_cap
);

/* Parse assistant output containing optional <think>...</think> and
 * <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call> blocks. */
int  tripi_nh_parse_response(const char *text, TriPiNhParsedResponse *out);
void tripi_nh_parsed_response_free(TriPiNhParsedResponse *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_NEMOTRON_H_H */
