#ifndef TRIPI_CIX_H
#define TRIPI_CIX_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

// Per-geometry adaptive 3-way LM head split specification (M = 1..8)
typedef struct {
    uint32_t gpu_row_off; // global token ID where GPU slice starts
    uint32_t gpu_N;       // number of rows GPU computes (0 = GPU disabled for this M)
    uint32_t cpu_row_off; // global token ID where CPU slice starts
    uint32_t cpu_N;       // number of rows CPU computes (0 = CPU disabled for this M)
} TriPiHeadSplit;

// One in-chain NPU + CPU (+ optional Mali-G720 GPU) FFN/linear step (executed on hardware REQ/ACK doorbell)
typedef struct {
    const int8_t  *wq_i8mm; // packed [N_cpu/2, K/32, 4, 16]
    const uint16_t *ws16;   // fp16 scales [N_cpu, K/32]
    const uint16_t *a_mir;  // NPU DDR mirror of compact fp16 A
    float          *ct;     // NPU DDR C-tile output buffer
    int32_t K;              // input dimension (multiple of 128)
    int32_t n0;             // first output column computed by CPU (multiple of 48)
    int32_t N_cpu;          // number of output columns computed by CPU (multiple of 4)
    int32_t gstride;        // float stride per 48-col group in ct (1152 for nrb=2, ns=3)
    int32_t M;              // real rows (1..48)
    int32_t rt;             // compact A row-quads (1 for M<=4, 2 for M=5..8, 3 for M>=9)
    int32_t kind;           // 0=qkv/q, 1=o, 2=gu, 3=dn (for profiling breakdown)
    int32_t fmt;            // 0=Q8_i8mm4 (272B/64K), 1=Q4_g128 (528B/256K), 2=Q4_g32 (144B/64K)
    int32_t gpu_slot;       // -1 = CPU-only; >=0 = registered GPU weight slot
    int32_t gpu_n0;         // global output column where GPU slice starts (= n0 + N_cpu, multiple of 48)
    int32_t gpu_N;          // number of output columns computed by GPU (multiple of 48; 0 = GPU off)
    int32_t gpu_col_off;    // column offset inside registered GPU slot
    int32_t gpu_sk;         // Split-K factor for GPU (1 for gu, 8 for dn)
} TriPiChainStep;

typedef struct {
    double wait_ms;
    double copy_ms;
    double comp_ms;
    double kind_wait_ms[4];
    double kind_comp_ms[4];
    double gpu_wait_ms;
    double gpu_scatter_ms;
    double gpu_submit_ms;
    double cpu_only_ms;
    double worker_comp_ms[8];
    int32_t steps_done;
    int32_t gpu_steps;
    int32_t err;
} TriPiChainStats;

// Pool & global lifecycle (pins workers to big Cortex-A720 cores avoiding NPU host CPUs)
int  tripi_init_pool(int n_threads, const int *cpu_ids);
void tripi_set_worker_weights(int geo_bucket, const double *weights);
void tripi_shutdown(void);

// Explicit per-instance CIX compute & Vulkan handle (owns TriPiVkContext + TriPiExecutor).
typedef struct TriPiCixCtx TriPiCixCtx;
TriPiCixCtx *tripi_cix_ctx_create(int n_threads, const int *cpu_ids);
void         tripi_cix_ctx_destroy(TriPiCixCtx *ctx);
int          tripi_cix_ctx_init_pool(TriPiCixCtx *ctx, int n_threads, const int *cpu_ids);
void         tripi_cix_ctx_set_worker_weights(TriPiCixCtx *ctx, int geo_bucket, const double *weights);
int          tripi_cix_ctx_is_gpu_faulted(const TriPiCixCtx *ctx);
void         tripi_cix_ctx_head_launch(TriPiCixCtx *ctx, const float *h_raw, const float *w_out,
                                       float eps, int M);
void         tripi_cix_ctx_head_wait(TriPiCixCtx *ctx, int M,
                                     float *gpu_max, int32_t *gpu_id,
                                     float *cpu_max, int32_t *cpu_id,
                                     double *out_gpu_ms, double *out_cpu_ms);
int          tripi_cix_ctx_chain_arm(TriPiCixCtx *ctx, const TriPiChainStep *steps, int n_steps,
                                     volatile int32_t *req_lines, volatile int32_t *ack_word,
                                     int n_req_lines);
void         tripi_cix_ctx_chain_cancel(TriPiCixCtx *ctx);
int          tripi_cix_ctx_chain_wait(TriPiCixCtx *ctx, TriPiChainStats *out_stats);
double       tripi_cix_ctx_bench_gemm(TriPiCixCtx *ctx, const uint8_t *w_packed, int fmt,
                                      int N, int K, int M, const float *x_f32, float *out_f32, int reps);
void         tripi_cix_ctx_q8_0_fp32_logits(TriPiCixCtx *ctx, const uint8_t *emb_q8_0, const float *hn,
                                            int V, int H, float *out_logits);
int          tripi_cix_ctx_q8_0_fp32_topk(TriPiCixCtx *ctx, const uint8_t *emb_q8_0, const float *hn,
                                          int V, int H, int top_k, float repeat_penalty,
                                          const int32_t *recent_ids, int n_recent,
                                          int32_t *out_ids, float *out_vals);
void         tripi_cix_ctx_q4_k_fp32_logits(TriPiCixCtx *ctx, const uint8_t *emb_q4_k, const float *hn,
                                            int V, int H, float *out_logits);
int          tripi_cix_ctx_q4_k_fp32_topk(TriPiCixCtx *ctx, const uint8_t *emb_q4_k, const float *hn,
                                          int V, int H, int top_k, float repeat_penalty,
                                          const int32_t *recent_ids, int n_recent,
                                          int32_t *out_ids, float *out_vals);
void         tripi_cix_ctx_q6_k_fp32_logits(TriPiCixCtx *ctx, const uint8_t *emb_q6_k, const float *hn,
                                            int V, int H, float *out_logits);
int          tripi_cix_ctx_q6_k_fp32_topk(TriPiCixCtx *ctx, const uint8_t *emb_q6_k, const float *hn,
                                          int V, int H, int top_k, float repeat_penalty,
                                          const int32_t *recent_ids, int n_recent,
                                          int32_t *out_ids, float *out_vals);

// Zero-copy ARM64 cache maintenance for direct NPU DDR buffer access
void tripi_inval(void *ptr, size_t nbytes);
void tripi_clean(void *ptr, size_t nbytes);
// Fast NEON Q8_0 row dequant + scale directly into NPU DDR (with row stride K_full, writing only K_use cols!)
void tripi_stage_q8_rows(float *dst_f32, const uint8_t *src_q8_base,
                         const int32_t *toks, int m, int K_full, int K_use, float scale);
// Batched-barrier zero-copy gather of auxiliary hidden rows [n_rows, n_bufs * H] directly from NPU DDR!
void tripi_gather_aux_f32(float *dst_f32, const uintptr_t *buf_vas, int n_bufs,
                          int H, const int32_t *rows, int n_rows);
// Zero-copy FP16 KV-cache compaction for speculative tree side-branch wins (~25 us!)
void tripi_kv_compact_f16(const uintptr_t *k_vas, const uintptr_t *v_vas,
                         const int32_t *row_bytes, const int32_t *rings, int n_layers,
                         int pos, const int32_t *path, int path_len);
// Sink-aware FP16 KV-cache compaction (preserves permanent anchor slots [0..sinks[l]))
void tripi_kv_compact_f16_sinks(const uintptr_t *k_vas, const uintptr_t *v_vas,
                                const int32_t *row_bytes, const int32_t *rings,
                                const int32_t *sinks, int n_layers,
                                int pos, const int32_t *path, int path_len);
// Zero-copy RoPE position rebasing for bounded global/local FP16 KV rings (enables 1M+ streaming in <25 MiB!)
// Un-rotates active recent keys [pos - keep_recent .. pos) by -shift and relocates [keep_recent] K/V rows
// cleanly to logical slots [sink .. sink + keep_recent), preserving permanent anchor rows [0 .. sink).
void tripi_kv_rebase_rope_f16(uintptr_t k_va, uintptr_t v_va, int nkv, int hd,
                              int ring, int sink, int pos, int keep_recent,
                              const float *cos_neg, const float *sin_neg);

// Pack raw Q8_0 [N, K] int8 + [N, K/32] fp16 into unified i8mm layout [N_even/2, K/32, 4, 16]
void tripi_pack_i8mm(const int8_t *wq_src, int N, int K, int8_t *wq_dst);
// Pack raw Q8_0 [N, K] int8 + [N, K/32] fp16 into single-stream 4-col interleaved layout [N/4, K/64, 272B]
void tripi_pack_i8mm4(const int8_t *wq_src, const uint16_t *ws_src, int N, int K, uint8_t *dst);
// Quantize Q8_0 [N, K] -> Q4_g128 (4.125 bpw, matching NPU q4t) single-stream layout [N/4, K/256, 528B]
void tripi_pack_q4_g128_from_q8(const int8_t *wq_src, const uint16_t *ws_src, int N, int K, uint8_t *dst);
// Same with per-block GSQ MSE-optimal scale clipping (alpha in {1.00, 0.92, 0.84, 0.76, 0.68}, 0 runtime cost!)
void tripi_pack_q4_g128_gsq_from_q8(const int8_t *wq_src, const uint16_t *ws_src, int N, int K, uint8_t *dst);
// Full Hessian-weighted GSQ + SmoothQuant channel-scaled Q4_g128 packer (s_col and/or h_diag may be NULL!)
void tripi_pack_q4_g128_hgsq_from_q8(const int8_t *wq_src, const uint16_t *ws_src,
                                    const float *s_col, const float *h_diag, int N, int K, uint8_t *dst);
void tripi_pack_q2_tern_from_q8(const int8_t *wq_src, const uint16_t *ws_src,
                               const float *s_col, const float *h_diag, int N, int K, uint8_t *dst);
// Pack raw Q4_g128 u=[N,K] uint8 (q+8 in 1..15) + s=[N,K/128] fp16 -> [N/4, K/256, 528B]
void tripi_pack_q4_g128(const uint8_t *u_src, const uint16_t *s_src, int N, int K, uint8_t *dst);
// Pack raw Q4_g32 affine (exact Q4_K / Q4_0!): u=[N,K] uint8 (0..15), a=[N,K/32] fp16, b=[N,K/32] fp16 -> [N/4, K/64, 160B]
void tripi_pack_q4_g32(const uint8_t *u_src, const uint16_t *a_src, const uint16_t *b_src, int N, int K, uint8_t *dst);
// Standalone benchmark/verification helper for Q4_g128 / Q4_g32 vs Q8_i8mm4 on the 7-thread worker pool
double tripi_bench_gemm(const uint8_t *w_packed, int fmt, int N, int K, int M,
                       const float *x_f32, float *out_f32, int reps);

// Adaptive 3-way LM Head (Mali-G720 GPU + Cortex-A720 CPU; NPU runs concurrently via tinygrad)
int  tripi_head_init(const char *spv_dir, int K,
                    uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                    const int8_t *gpu_wq_src, const uint16_t *gpu_ws_src,
                    uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                    const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                    const TriPiHeadSplit splits[13]); // indices 1..12
int  tripi_head_init_fmt(const char *spv_dir, int K,
                        uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                        const int8_t *gpu_wq_src, const uint16_t *gpu_ws_src,
                        uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                        const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                        const TriPiHeadSplit splits[13], int cpu_fmt); // cpu_fmt: 0=Q8_i8mm4, 1=Q4_g128
int  tripi_head_init_q4_g32(const char *spv_dir, int K,
                           uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                           const uint8_t *gpu_u_src, const uint16_t *gpu_a_src, const uint16_t *gpu_b_src,
                           uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                           const uint8_t *cpu_u_src, const uint16_t *cpu_a_src, const uint16_t *cpu_b_src,
                           const TriPiHeadSplit splits[13]);
int  tripi_head_init_q4_hgsq(const char *spv_dir, int K,
                            uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                            const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                            const float *s_col, const float *h_diag,
                            const TriPiHeadSplit splits[13]);
int  tripi_head_init_q4_g128_3way(const char *spv_dir, int K,
                                 uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                                 const int8_t *gpu_wq_src, const uint16_t *gpu_ws_src,
                                 uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                                 const int8_t *cpu_wq_src, const uint16_t *cpu_ws_src,
                                 const float *s_col, const float *h_diag, int gsq_mode,
                                 const TriPiHeadSplit splits[13]);
int  tripi_head_init_prepacked(const char *spv_dir, int K, int cpu_fmt, int gpu_fmt,
                              uint32_t gpu_buf_off, uint32_t gpu_buf_N,
                              const void *gpu_p0, const void *gpu_p1, const void *gpu_p2,
                              uint32_t cpu_buf_off, uint32_t cpu_buf_N,
                              const uint8_t *cpu_w4_prepacked,
                              const int8_t *cpu_wq_flat_opt, const uint16_t *cpu_ws_opt,
                              const TriPiHeadSplit splits[13]);
void tripi_head_launch(const float *h_raw, const float *w_out, float eps, int M);
void tripi_head_wait(int M, float *gpu_max, int32_t *gpu_id, float *cpu_max, int32_t *cpu_id,
                    double *out_gpu_ms, double *out_cpu_ms);

// In-chain NPU <-> CPU (+ Mali-G720 GPU) hardware doorbell orchestrator (gu + dn across all 35 layers, M=1..48)
int  tripi_gpu_chain_init(const char *spv_dir, size_t total_wq_bytes, size_t total_ws_bytes,
                         int max_M, int max_out_floats);
int  tripi_gpu_chain_add_slot(const uint8_t *w_packed_q4_g128, int w_packed_col_off, int N_slot, int K);
int tripi_chain_arm(const TriPiChainStep *steps, int n_steps,
                    volatile int32_t *req_lines, volatile int32_t *ack_word, int n_req_lines);
void tripi_chain_cancel(void);
int  tripi_chain_wait(TriPiChainStats *out_stats);

// CPU-offloaded MTP Speculative Drafter Head (71.3 MB [262144 x 256], M=1 -> ~1.75 ms + exact softmax!)
int  tripi_mtp_head_init(int vocab, int K, const int8_t *wq_src, const uint16_t *ws_src);
int  tripi_mtp_head_set_tier2(int hot_N, const int32_t *perm_ids, float prob_thresh,
                             uint64_t *out_cold_scans, uint64_t *out_total);
void tripi_mtp_head_run(const float *x_raw, const float *w_out, float eps,
                       int32_t *out_id, float *out_prob, double *out_ms);

// 100% Native C/NEON Full 4-Layer MTP Speculative Drafter (0 NPU launches, ~1.7 ms/draft!)
typedef struct {
    int32_t hd;        // 256 (local D0..D2) or 512 (global D3)
    int32_t is_swa;    // 1 = local SWA (W=512, ring), 0 = global
    const int8_t   *q_wq,  *o_wq,  *gu_wq, *dn_wq;
    const uint16_t *q_ws,  *o_ws,  *gu_ws, *dn_ws;
    const float    *w_in,  *qnw,   *w_ffn, *wv_attn, *wv_ffw;
} TriPiMtpLayer;

int  tripi_mtp_full_init(int vocab, int H, int H_out, int NH, int FF, int W_swa, float eps,
                        const int8_t *emb_wq, const uint16_t *emb_ws,
                        const int8_t *pre_wq, const uint16_t *pre_ws,
                        const int8_t *post_wq, const uint16_t *post_ws,
                        const int8_t *head_wq, const uint16_t *head_ws,
                        const float *w_out,
                        const TriPiMtpLayer layers[4],
                        const float *cs_loc, const float *cs_glo, int tmax);

int  tripi_mtp_full_chain(int32_t start_tok, const float *h_init, int pos_P, int kmax, float tau,
                         const void *kc_loc_va, const void *vc_loc_va, int ring_loc,
                         const void *kc_glo_va, const void *vc_glo_va, int kv_is_f16,
                         int32_t *out_toks, float *out_probs,
                         double *out_kv_ms, double *out_body_ms, double *out_head_ms);

// 100% Native C/NEON/ARMv9.2 USMMLA DFlash2 Block-Diffusion Speculative Drafter
typedef struct {
    const float   *attn_norm, *ffn_norm, *q_norm, *k_norm;
    const float   *attn_conv_base, *ffn_conv_base;
    const uint8_t *attn_conv_w, *ffn_conv_w;
    const uint8_t *qkv_w, *o_w, *gu_w, *dn_w;
} TriPiDFlash2Layer;

int  tripi_dflash2_init(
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
);
int  tripi_dflash2_init_ex(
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
);
int  tripi_dspark_init(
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
);
uint32_t tripi_cix_abi_version(void);
int      tripi_dflash2_max_block_size(void);
int      tripi_dflash2_select_slot_checked(int slot_id);
void     tripi_dflash2_select_slot(int slot_id);
void tripi_dflash2_reset(void);
void tripi_dflash2_set_ctx_len(int n);
int  tripi_dflash2_get_ctx_len(void);
void tripi_dflash2_set_tier2(int hot_N, float prob_thresh, uint64_t *out_scanned, uint64_t *out_total);
void tripi_dflash2_step(
    const float *aux_new, int n_new_aux, int ctx_pos0,
    int32_t anchor_tok, int anchor_pos, int n_draft, int do_draft, int use_selector,
    int32_t *out_toks, int32_t *out_unary, float *out_probs,
    double *out_ctx_ms, double *out_body_ms, double *out_head_ms, double *out_sel_ms
);
void tripi_dspark_step_tree(
    const float *aux_new, int n_new_aux, int ctx_pos0,
    int32_t anchor_tok, int anchor_pos,
    int max_nodes, int branch_k, float tree_tau, float conf_pow,
    int32_t *out_toks, int32_t *out_parent, int32_t *out_depth,
    float *out_cum_prob, uint32_t *out_masks,
    double *out_ctx_ms, double *out_body_ms, double *out_head_ms, double *out_sel_ms
);
void tripi_dspark_last_tree_feats(float *cf, float *m01, float *gap, int32_t *rank, int32_t *side);
void tripi_dspark_last_litetree_feats(float *mkd, float *uagree, float *ent, float *carry);
void tripi_dspark_set_tree_cal(int enable, const float *w0, const float *ws);
void tripi_dspark_set_litetree(int mode, const float *w0_10, const float *ws_10);
void tripi_dspark_set_carry(const int32_t *carry_toks, int n_carry, float carry_alpha);

/* ZAYA1.5 single_forward diffusion draft head + rank-256 Markov head */
int  tripi_zaya_draft_init(
    int H, int rank, int w1_vocab, int head_fmt, int head_N, const int32_t *head_ids,
    const uint8_t *head_w,
    const int8_t *mk_w1_wq, const uint16_t *mk_w1_ws,
    const int8_t *mk_w2_wq, const uint16_t *mk_w2_ws
);
void tripi_zaya_draft_step(
    const float *h_canvas, int n_draft, int32_t prev_tok,
    float temp, float draft_temp_scale, uint64_t *rng_state,
    int32_t *out_toks, float *out_q_probs,
    double *out_head_ms, double *out_mk_ms
);
void tripi_zaya_draft_free(void);

/* R1: per-instance DFlash2 / ZAYA drafter context management (NULL = legacy default) */
void *tripi_cix_dflash2_ctx_create(void);
void *tripi_cix_dflash2_ctx_bind(void *ctx);
void  tripi_cix_dflash2_ctx_destroy(void *ctx);
void *tripi_cix_zaya_ctx_create(void);
void *tripi_cix_zaya_ctx_bind(void *ctx);
void  tripi_cix_zaya_ctx_destroy(void *ctx);

// Phase 9: Mali-G720 Runtime Capability Discovery + Cooperative Attention & Shared-Expert Offload
typedef struct {
    char     device_name[128];
    uint32_t api_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t subgroup_size;
    uint32_t subgroup_ops;
    uint32_t has_fp16;
    uint32_t has_int8;
    uint32_t has_storage_16bit;
    uint32_t has_storage_8bit;
    uint32_t has_dot_product;
    uint32_t dot_4x8_signed_accel;
    uint32_t has_timestamps;
    uint32_t has_dmabuf;
    uint32_t max_storage_buffer_range;
    uint32_t min_storage_offset_align;
    uint32_t max_wg_invocations;
    uint64_t coherent_heap_bytes;
} TriPiGpuCaps;

int  tripi_cix_ctx_gpu_query_caps(TriPiCixCtx *ctx, TriPiGpuCaps *out);
int  tripi_cix_ctx_gpu_shared_bank_init_owned(
    TriPiCixCtx *ctx, const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M,
    uint64_t *out_token
);
int  tripi_cix_ctx_gpu_shared_bank_submit(TriPiCixCtx *ctx, int layer, const float *h_in, int M);
int  tripi_cix_ctx_gpu_shared_bank_wait_add(TriPiCixCtx *ctx, int M, float *out_accum);
void tripi_cix_ctx_gpu_shared_bank_free_owned(TriPiCixCtx *ctx, uint64_t owner_token);

int  tripi_gpu_query_caps(TriPiGpuCaps *out);
int  tripi_gpu_attn_init(
    const char *spv_dir, uint32_t NH, uint32_t NKV, uint32_t HD,
    uint32_t max_ctx, uint32_t max_M, uint32_t kv_fmt, uint32_t tile_len
);
int  tripi_gpu_attn_write_kv(uint32_t pos, const float *k_f32, const float *v_f32);
int  tripi_gpu_attn_run(
    const float *q_all, uint32_t M, uint32_t pos0,
    uint32_t first_head, uint32_t head_count,
    float scale, float *out_all, double *out_ms
);
void tripi_gpu_attn_free(void);

int  tripi_gpu_shared_init(
    const char *spv_dir, uint32_t H, uint32_t FF, uint32_t max_M,
    const int8_t *wg_q, const uint16_t *wg_s,
    const int8_t *wu_q, const uint16_t *wu_s,
    const int8_t *wd_q, const uint16_t *wd_s
);
int  tripi_gpu_shared_init_f32s(
    const char *spv_dir, uint32_t H, uint32_t FF, uint32_t max_M,
    const int8_t *wg_q, const float *wg_s,
    const int8_t *wu_q, const float *wu_s,
    const int8_t *wd_q, const float *wd_s
);
int  tripi_gpu_shared_run(
    const float *x_in, const float *row_scale_opt, uint32_t M,
    float *out_y, double *out_ms
);
void tripi_gpu_shared_free(void);

// Multi-layer async Mali-G720 Shared-Expert Bank (overlapped with CPU+NPU routed experts)
int  tripi_gpu_shared_bank_init(
    const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M
);
/* P0-3: Atomic init + monotonic non-zero owner assignment under a single lock. */
int  tripi_gpu_shared_bank_init_owned(
    const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M,
    uint64_t *out_token
);
int  tripi_gpu_shared_bank_set_layer(
    uint32_t layer,
    const int8_t *wg_q, const uint16_t *wg_s,
    const int8_t *wu_q, const uint16_t *wu_s,
    const int8_t *wd_q, const uint16_t *wd_s,
    const float *gate_inp_opt
);
int  tripi_gpu_shared_bank_set_layer_f32s(
    uint32_t layer,
    const int8_t *wg_q, const float *wg_s,
    const int8_t *wu_q, const float *wu_s,
    const int8_t *wd_q, const float *wd_s,
    const float *gate_inp_opt
);
int  tripi_gpu_shared_bank_submit(int layer, const float *h_in, int M);
int  tripi_gpu_shared_bank_wait_add(int M, float *out_accum);
uint64_t tripi_gpu_shared_bank_owner(void);
uint64_t tripi_gpu_shared_bank_claim_owner(void);
void tripi_gpu_shared_bank_free_owned(uint64_t owner_token);
void tripi_gpu_shared_bank_free(void);

// Parallel 7x A720 NEON FP32-activation Q8_0 full-vocab logits (F1: exact FP32 activation math).
// Threading contract: single-submitter / non-reentrant on the shared libtripi_cix worker pool.
void tripi_q8_0_fp32_logits(const uint8_t *emb_q8_0, const float *hn, int V, int H, float *out_logits);
// Parallel 7x A720 fused Q8_0 x FP32 top-k selection (W2: exact FP32 math + repeat penalty, 1 <= top_k <= 256).
// Threading contract: single-submitter / non-reentrant on the shared libtripi_cix worker pool.
int  tripi_q8_0_fp32_topk(const uint8_t *emb_q8_0, const float *hn, int V, int H,
                          int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                          int32_t *out_ids, float *out_vals);
// Parallel 7x A720 direct GGUF Q4_K (type 12) x FP32 full-vocab logits & top-k selection.
// Avoids materializing FP32 weight tiles. Threading contract: single-submitter on shared worker pool.
void tripi_q4_k_fp32_logits(const uint8_t *emb_q4_k, const float *hn, int V, int H, float *out_logits);
int  tripi_q4_k_fp32_topk(const uint8_t *emb_q4_k, const float *hn, int V, int H,
                          int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                          int32_t *out_ids, float *out_vals);
// Parallel 7x A720 direct GGUF Q6_K (type 14) x FP32 full-vocab logits & top-k selection.
// Avoids materializing FP32 weight tiles. Threading contract: single-submitter on shared worker pool.
void tripi_q6_k_fp32_logits(const uint8_t *emb_q6_k, const float *hn, int V, int H, float *out_logits);
int  tripi_q6_k_fp32_topk(const uint8_t *emb_q6_k, const float *hn, int V, int H,
                          int top_k, float repeat_penalty, const int32_t *recent_ids, int n_recent,
                          int32_t *out_ids, float *out_vals);

// Mali-G720 Bidirectional FP16 Flash-Attention for Anima DiT (NH=16, HD=128, zero O(M^2) buffer)
int  tripi_gpu_anima_attn_init(const char *spv_dir, uint32_t NH, uint32_t HD, uint32_t max_M);
int  tripi_gpu_anima_attn_run(
    const float *q_f32, const float *k_f32, const float *v_f32,
    uint32_t M, float scale, float *out_f32, double *out_ms
);
int  tripi_gpu_anima_attn_submit(
    const float *q_f32, const float *k_f32, const float *v_f32,
    uint32_t M, uint32_t first_head, uint32_t head_count, float scale
);
int  tripi_gpu_anima_attn_wait(
    float *out_f32, uint32_t M, uint32_t first_head, uint32_t head_count
);
void tripi_gpu_anima_attn_free(void);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif // TRIPI_CIX_H
