// TriPi v4 Universal CIX P1 Engine - Explicit Ownership, Composable Layer Blocks,
// Quantized KV Cache, Continuous Batching, MLA, and Tree Verification Public ABI.
#ifndef TRIPI_V4_H
#define TRIPI_V4_H

#include <stddef.h>
#include <stdint.h>

#include "tripi_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

#define TRIPI_V4_ABI_VERSION 0x00040000u
#define TRIPI_V4_MAX_THREADS 8
#define TRIPI_V4_MAX_BATCH   16
#define TRIPI_V4_MAX_EXPERTS 512
#define TRIPI_V4_MAX_TOPK    32
#define TRIPI_V4_MAX_TREE    16
#define TRIPI_V4_MAX_K       20480

typedef struct TriPiRuntime   TriPiRuntime;
typedef struct TriPiModel     TriPiModel;
typedef struct TriPiWorkspace TriPiWorkspace;
typedef struct TriPiSequence  TriPiSequence;
typedef struct TriPiSnapshot  TriPiSnapshot;

typedef enum {
    TRIPI_OK           =  0,
    TRIPI_EINVAL       = -1,
    TRIPI_ENOMEM       = -2,
    TRIPI_EUNSUPPORTED = -3,
    TRIPI_ECAPACITY    = -4,
    TRIPI_EDEVICE      = -5,
    TRIPI_ESTATE       = -6
} TriPiStatus;

typedef enum {
    TRIPI_ATTN_GQA       = 0,
    TRIPI_ATTN_SWA       = 1,
    TRIPI_ATTN_GATED_GQA = 2,
    TRIPI_ATTN_GDN       = 3,
    TRIPI_ATTN_SHORTCONV = 4,
    TRIPI_ATTN_QSA       = 5,
    TRIPI_ATTN_MLA       = 6
} TriPiAttentionKind;

typedef enum {
    TRIPI_FFN_DENSE      = 0,
    TRIPI_FFN_MOE        = 1,
    TRIPI_FFN_MOE_SHARED = 2
} TriPiFfnKind;

typedef enum {
    TRIPI_ACT_SILU = 0,
    TRIPI_ACT_RELU = 1,
    TRIPI_ACT_GELU = 2
} TriPiActivation;

// Layer feature flags
#define TRIPI_LAYER_FLAG_USE_ROPE        (1u << 0)
#define TRIPI_LAYER_FLAG_PRE_ATTN_ROUTER (1u << 1)
#define TRIPI_LAYER_FLAG_NORM_TOPK_PROB  (1u << 2)
#define TRIPI_LAYER_FLAG_ROUTER_SIGMOID  (1u << 3)
#define TRIPI_LAYER_FLAG_HAS_PLE         (1u << 4)
#define TRIPI_LAYER_FLAG_HAS_QKV_BIAS    (1u << 5)

// Runtime configuration & live telemetry
typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t worker_count;
    int32_t  cpu_ids[TRIPI_V4_MAX_THREADS];
    uint64_t ram_limit_bytes;
    uint64_t cma_limit_bytes;
} TriPiRuntimeConfig;

typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t worker_count;
    uint32_t live_models;
    uint32_t live_workspaces;
    uint32_t live_sequences;
    uint32_t live_snapshots;
    uint64_t ram_used_bytes;
    uint64_t ram_peak_bytes;
    uint64_t ram_limit_bytes;
    uint64_t cma_used_bytes;
    uint64_t cma_limit_bytes;
} TriPiRuntimeStats;

// Typed attention weights
typedef struct {
    const float   *attn_norm;   // [H]
    const float   *q_norm;      // [HD] optional
    const float   *k_norm;      // [HD] optional
    const uint8_t *wq;
    const uint8_t *wk;
    const uint8_t *wv;
    const uint8_t *wo;
    const float   *bq;          // optional biases
    const float   *bk;
    const float   *bv;
    int32_t        tq, tk, tv, to;
    // Optional prefill/packed weights
    const uint8_t *wqkv_pf;
    const uint8_t *wo_pf;
    int32_t        tqkv_pf, to_pf;
    // Optional ShortConv / GDN weights
    const uint8_t *conv_in_w;   // ShortConv [3*H, H] or GDN qkv [C, H]
    const uint8_t *conv_out_w;  // ShortConv [H, H] or GDN out [H, NV*DV]
    const float   *conv_w;      // ShortConv [H, 3] or GDN [C, dconv]
    const uint8_t *gdn_z_w;     // [NV*DV, H]
    const uint8_t *gdn_alpha_w; // [NV, H]
    const uint8_t *gdn_beta_w;  // [NV, H]
    const float   *gdn_a_neg;   // [NV]
    const float   *gdn_dt_bias; // [NV]
    const float   *gdn_norm_w;  // [DV]
    int32_t        t_conv_in, t_conv_out, t_gdn_z, t_gdn_alpha, t_gdn_beta;
} TriPiAttnWeights;

// Typed FFN / MoE weights
typedef struct {
    const float   *ffn_norm;      // [H]
    const float   *router_w;      // [NE, H] F32 (NULL for dense)
    const float   *router_bias;   // [NE] optional (LFM2)
    const uint8_t *wgate;         // dense [FF, H] or stacked experts [NE, FF, H]
    const uint8_t *wup;           // dense [FF, H] or stacked experts [NE, FF, H]
    const uint8_t *wdown;         // dense [H, FF] or stacked experts [NE, H, FF]
    int32_t        tgate, tup, tdown;
    uint64_t       gate_stride;   // per-expert byte stride
    uint64_t       up_stride;
    uint64_t       down_stride;
    // Optional shared expert
    const uint8_t *wshexp_gate;
    const uint8_t *wshexp_up;
    const uint8_t *wshexp_down;
    const float   *shexp_gate_inp; // [H] optional sigmoid gate
    int32_t        tshexp_gate, tshexp_up, tshexp_down;
    uint32_t       shexp_ff;
} TriPiFfnWeights;

// Phase 10.1 Multi-Head Latent Attention (MLA) descriptor
typedef struct {
    uint32_t q_lora_rank;
    uint32_t kv_lora_rank;
    uint32_t qk_nope_dim;
    uint32_t qk_rope_dim;
    uint32_t value_dim;
    uint32_t heads;
    float    scale;
    float    eps;

    const float   *q_a_norm;    // [q_lora_rank] optional
    const float   *kv_a_norm;   // [kv_lora_rank] optional
    const float   *q_a;         // [q_lora_rank, H] F32 or quantized (when t_qa == 0 F32)
    const float   *q_b;         // [heads * (qk_nope_dim + qk_rope_dim), q_lora_rank]
    const float   *kv_a;        // [kv_lora_rank + qk_rope_dim, H]
    const float   *kv_b;        // [heads * (qk_nope_dim + value_dim), kv_lora_rank]
    const float   *output;      // [H, heads * value_dim]
} TriPiMlaDesc;

// Phase 5.1 Composable Layer Descriptor
typedef struct {
    uint32_t           attention;   // TriPiAttentionKind
    uint32_t           ffn;         // TriPiFfnKind
    uint32_t           activation;  // TriPiActivation

    uint32_t           hidden;
    uint32_t           heads;
    uint32_t           kv_heads;
    uint32_t           head_dim;
    uint32_t           ff_dim;
    uint32_t           experts;
    uint32_t           topk;
    uint32_t           swa_window;
    uint32_t           flags;

    const TriPiAttnWeights *attention_weights;
    const TriPiFfnWeights  *ffn_weights;
    const void             *extension; // optional TriPiMlaDesc / GDN / QSA / Hadamard ext
} TriPiLayerDesc;

// Immutable Model Specification passed to tripi_model_create
typedef struct {
    uint32_t              abi_version;
    uint32_t              struct_size;
    uint32_t              n_layers;
    uint32_t              hidden;
    uint32_t              vocab;
    uint32_t              max_context;
    uint32_t              rope_dim;
    uint32_t              rope_type;      // 0 = NORM (interleaved), 1 = NEOX (split-half)
    float                 rope_theta;
    float                 rope_theta_swa;
    float                 eps;
    uint32_t              gdn_nk;
    uint32_t              gdn_nv;
    uint32_t              gdn_dk;
    uint32_t              gdn_dv;
    uint32_t              gdn_dconv;
    const uint8_t        *tok_embd;
    int32_t               tok_embd_type;
    const float          *out_norm;
    const uint8_t        *output_w;
    int32_t               output_type;
    const TriPiLayerDesc *layers;
} TriPiModelSpec;

// Phase 6.4 Explicit Continuous-Batch Descriptor
typedef struct {
    uint32_t         batch_size;
    TriPiSequence  **sequences;
    const int32_t   *positions;
    const int32_t   *lengths;
    const int32_t   *token_offsets;
    const int32_t   *tokens;
    const float     *embedding_override;
    uint32_t         flags; // bit 0: is_verify, bit 1: capture_hidden
} TriPiBatch;

// Phase 10.4 Generalized Speculative Verification Tree
typedef struct {
    uint32_t count;
    int32_t  token[TRIPI_V4_MAX_TREE];
    int16_t  parent[TRIPI_V4_MAX_TREE];
    uint16_t depth[TRIPI_V4_MAX_TREE];
    uint16_t ancestor_mask[TRIPI_V4_MAX_TREE];
} TriPiVerifyTree;

// Phase 9.6 Unified Mali-G720 GPU Job Descriptor
typedef struct {
    uint32_t operation;  // 0=head, 1=attn_partial, 2=attn_merge, 3=shared_expert, 4=dense_proj
    uint32_t batch;
    uint32_t query_rows;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t context;
    uint32_t first_head;
    uint32_t head_count;
    uint32_t kv_format;
} TriPiGpuJob;

// --- Runtime Lifecycle ---
uint32_t tripi_v4_abi_version(void);
int      tripi_runtime_create(const TriPiRuntimeConfig *cfg, TriPiRuntime **out);
void     tripi_runtime_destroy(TriPiRuntime *rt);
int      tripi_runtime_stats(const TriPiRuntime *rt, TriPiRuntimeStats *out);
int      tripi_runtime_set_active_threads(TriPiRuntime *rt, int n_active);
int      tripi_runtime_get_active_threads(const TriPiRuntime *rt);
int      tripi_runtime_get_spawned_threads(const TriPiRuntime *rt);
void     tripi_runtime_pin_caller(TriPiRuntime *rt);
void     tripi_runtime_restore_caller_affinity(TriPiRuntime *rt);

// --- Model Lifecycle ---
int      tripi_model_create(TriPiRuntime *rt, const TriPiModelSpec *spec, TriPiModel **out);
void     tripi_model_destroy(TriPiModel *model);

// --- Workspace Lifecycle ---
int      tripi_workspace_create(TriPiModel *model, uint32_t max_tokens, TriPiWorkspace **out);
void     tripi_workspace_destroy(TriPiWorkspace *ws);

// --- Sequence & Snapshot Lifecycle ---
int      tripi_sequence_create_ex(
    TriPiModel *model, uint32_t capacity,
    TriPiKvFormat k_fmt, TriPiKvFormat v_fmt,
    TriPiSequence **out
);
int      tripi_sequence_create(TriPiModel *model, uint32_t capacity, TriPiSequence **out);
void     tripi_sequence_destroy(TriPiSequence *seq);
int      tripi_sequence_reset(TriPiSequence *seq);
uint32_t tripi_sequence_get_pos(const TriPiSequence *seq);
uint64_t tripi_sequence_bytes(const TriPiSequence *seq);
int      tripi_sequence_copy(TriPiSequence *dst, const TriPiSequence *src);
int      tripi_sequence_set_bounded_kv(TriPiSequence *seq, uint32_t window, uint32_t sinks);
int      tripi_sequence_snapshot(TriPiSequence *seq, TriPiSnapshot **out);
int      tripi_sequence_restore(TriPiSequence *seq, const TriPiSnapshot *snapshot);
int      tripi_sequence_commit(TriPiSequence *seq, TriPiSnapshot *snapshot, uint32_t accepted_inputs);
void     tripi_snapshot_destroy(TriPiSnapshot *snapshot);
uint64_t tripi_snapshot_bytes(const TriPiSnapshot *snapshot);

// --- Unified Forward, Logits & Tree Verification ---
int      tripi_model_forward_batch(
    TriPiModel *model, TriPiWorkspace *ws, const TriPiBatch *batch,
    int32_t *out_argmax_opt, float *out_h_final_opt
);
int      tripi_model_head_logits_f32(
    TriPiModel *model, const float *h_all, uint32_t n_rows, float *out_logits_f32
);
int      tripi_model_head_logits_f16(
    TriPiModel *model, const float *h_all, uint32_t n_rows, uint16_t *out_logits_f16
);
int      tripi_model_verify_tree(
    TriPiModel *model, TriPiWorkspace *ws, TriPiSequence *seq,
    const TriPiVerifyTree *tree, int32_t *out_argmax, float *out_h_opt
);
int      tripi_sequence_compact_tree(
    TriPiSequence *seq, uint32_t base_pos,
    const int32_t *accepted_nodes, uint32_t n_accepted
);

// --- Direct Standalone Kernels (KV, MLA, MXFP4/FP8 Validation) ---
int      tripi_v4_kv_attention(
    const TriPiKvCache *kv, const float *q_all, float *out_all,
    uint32_t NH, uint32_t M, uint32_t pos0, float scale, int32_t q_stride
);
int      tripi_v4_kv_attention_rt(
    TriPiRuntime *rt, const TriPiKvCache *kv, const float *q_all, float *out_all,
    uint32_t NH, uint32_t M, uint32_t pos0, float scale, int32_t q_stride
);
int      tripi_v4_mla_forward(
    const TriPiMlaDesc *desc, const float *x_in,
    float *c_kv_cache, float *k_pe_cache,
    const float *rope_cos, const float *rope_sin,
    uint32_t M, uint32_t pos0, uint32_t absorbed_decode, float *out_y
);
int      tripi_v4_mxfp4_dequant_row(const uint8_t *src, int K, float *dst);
float    tripi_v4_mxfp4_dot_f32(const uint8_t *src, const float *x, int K);
int      tripi_v4_fp8_e4m3_dequant(const uint8_t *src, int n, float scale, float *dst);
int      tripi_v4_fp8_e5m2_dequant(const uint8_t *src, int n, float scale, float *dst);
int      tripi_v4_verify_tree_validate(const TriPiVerifyTree *tree);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif // TRIPI_V4_H
