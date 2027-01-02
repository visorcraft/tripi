// ============================================================================
// TriPi v4 Qwen4-35B-A3B (qwen4exp) Explicit Handle-Based Engine
//
// Features (100% explicit TriPiV4Q4 handle, ZERO globals, ZERO TLS bindings):
//   - 4-Stream Hyper-Connections (HC) with fused NEON RMSNorm + SiLU + Sigmoid
//   - Layer-1 Zero-RAM Streaming 3-Gram PLE via pread()/TriPiStreamStore + dilated Conv1D
//   - Sigmoid-Gated DeltaNet (GDN) layers + lossless cached-projection rollback
//   - QSA Gated Sparse Attention (BF16 Indexer, kpool=4, top_k=2048, per-handle FD)
//   - 256E/512E MoE (Q4_K/Q5_K/Q6_K/IQ*/Q8_0/F32) + Gated Shared Expert + GPU hooks
//   - Watch Your Norms (Eq. 3/4) + DFlash2 stream-mean aux capture + LoRA
//   - Native MTP (blk.40) Speculative Drafter + MHSP v1 Hybrid-State Page Codec
//   - Continuous Batched B=1..8 Multi-Slot Engine + Zhouyi V3 NPU Prefill Bridge
//   - Dual-platform: ARMv9.2 NEON/USMMLA/SMMLA/SDOT/FP16 + portable C11 scalar
// ============================================================================
#define _GNU_SOURCE

#include "tripi_v4_internal.h"
#include "tripi_v4_families.h"
#include "tripi_v4_kernels.h"
#include "tripi_anon_kv.h"
#include "tripi_qwen4_mhsp.h"
#include "tripi_spec_moe_mask.h"
#include "tripi_moe_prune.h"

#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define Q4_IDX_RAW_RING  64
#define Q4_IDX_RAW_MASK  (Q4_IDX_RAW_RING - 1)
#define Q4_SM_MAX_SLOTS  1024
#define Q4_SM_MAX_PAIRS  512
#define Q4_MAX_SLOTS     16
#define Q4_MAX_BATCH     8

typedef struct {
    int       valid;
    int       n_pos;
    int       mtp_pos;
    int       kv_cap;
    int       n_all;
    int       has_spec;
    int       gdn_spec_active;
    int       gdn_spec_written;
    uint8_t **k_cache;
    uint8_t **v_cache;
    size_t    kv_map_bytes;
    float   **idx_k_raw;
    float   **idx_k_pool;
    float   **conv_state;
    float   **gdn_state;
    float    *ple_conv_state;
    int32_t  *tok_hist;
    float    *last_h_nextn;
    // Lazy speculative rollback buffers (allocated ONLY on live decode slots with need_spec=1)
    float   **conv_snap;
    float   **gdn_snap;
    float    *ple_conv_snap;
    float   **spec_conv_in;
    float   **spec_gdn_qkv;
    float   **spec_gdn_alpha;
    float   **spec_gdn_beta;
    float    *spec_ple_norm;
    float    *spec_h_nextn;
} Q4StateSlot;

struct TriPiV4Q4 {
    TriPiRuntime              *rt;
    TriPiV4ActBuf              abuf;
    TriPiV4FlashDecodeScratch  fd;

    int                        active;
    TriPiV4Q4Spec              spec;
    TriPiV4Q4Layer            *layers;        // length = nl + has_mtp
    int                        max_pf;        // max tokens per chunk (512)
    int                        kv_type;       // 0 = FP16, 1 = Q8_0

    // Per-handle cached runtime knobs (read once at create; zero file-scope mutable globals)
    int                        det_reduce;
    int                        fused_single;
    int                        moe_lpt;
    int                        gdn_tile_rows;
    int                        gdn_wy;

    // Persistent KV + QSA Indexer caches (allocated for QSA layers in [0..nl + has_mtp))
    uint8_t                  **k_cache;       // [l] -> [tmax, NKV * kv_head_bytes]
    uint8_t                  **v_cache;       // [l] -> [tmax, NKV * kv_head_bytes]
    size_t                     kv_map_bytes;  // page-rounded anon mmap size per KV tensor
    float                    **idx_k_raw;     // [l] -> [Q4_IDX_RAW_RING, IDX_HD]
    float                    **idx_k_pool;    // [l] -> [tmax / kpool + 2, IDX_HD]

    // Persistent GDN recurrent states (allocated for is_recr layers in [0..nl))
    float                    **conv_state;    // [l] -> [gdn_dconv - 1, gdn_c]
    float                    **gdn_state;     // [l] -> [NV, DV, DK]
    float                    **conv_snap;
    float                    **gdn_snap;
    float                    **spec_conv_in;   // [l] -> [16, gdn_c]
    float                    **spec_gdn_qkv;   // [l] -> [16, gdn_c]
    float                    **spec_gdn_alpha; // [l] -> [16, NV]
    float                    **spec_gdn_beta;  // [l] -> [16, NV]
    int                       *gdn_layers;     // [nl] list of recurrent layer indices
    int                        n_gdn_layers;
    int                        spec_capture;
    int                        gdn_spec_active;
    int                        gdn_spec_written;
    int                        in_verify;
    int                        next_verify_keep_rows;
    int                        spec_keep_rows;
    int                        spec_exact_replay;

    // Persistent Layer-1 PLE dilated conv state + token history
    float                     *ple_conv_state; // [(ple_conv_k - 1) * ple_ngram, HC * H]
    float                     *ple_conv_snap;
    float                     *spec_ple_norm;  // [16, HC * H]
    int32_t                   *tok_hist;       // [tmax]

    // Shared partial RoPE tables
    float                     *rope_cos;       // [tmax, rope_dim / 2]
    float                     *rope_sin;

    // 64B-aligned scratch buffers
    float                     *X_buf;          // [max_pf, HC * H]
    float                     *N_buf;          // [max_pf, HC * H]
    float                     *hc_u;           // [max_pf, HC_LR + HC]
    float                     *hc_lo;          // [max_pf, HC_LR]
    float                     *hc_gate;        // [max_pf, HC * H]
    float                     *hc_inj;         // [max_pf, HC]
    float                     *hc_inj_tmp;     // [max_pf, HC]
    float                     *h_buf;          // [max_pf, H]
    float                     *o_buf;          // [max_pf, H]
    float                     *moe_out;        // [max_pf, H]
    float                     *router_logits;  // [max_pf, NE]
    uint16_t                 **router_bf16;    // [nl + has_mtp] lossless BF16 router weights
    float                     *moe_thr_out;    // [TRIPI_V4_MAX_THREADS, max_pf, H]
    int32_t                   *moe_exp_tok;    // [max_pf * 64]
    float                     *moe_exp_wt;     // [max_pf * 64]
    int32_t                   *rank_to_slot;   // [128 * 32]
    TriPiQ8KBlock             *moe_x_q8k;      // [max_pf, (H + 255) / 256]
    TriPiQ80Block             *moe_x_q80;      // [max_pf, (H + 31) / 32]

    // PLE scratch
    float                     *ple_emb;        // [max_pf, H]
    float                     *ple_key;        // [max_pf, HC * H]
    float                     *ple_val;        // [max_pf, H]
    float                     *ple_gated;      // [max_pf, HC * H]
    float                     *ple_normed;     // [max_pf, HC * H]
    float                     *ple_qnorm;      // [max_pf, HC * H]

    // Attention + QSA + GDN scratch
    float                     *qg_buf;         // [max_pf, 2 * NH * HD]
    float                     *q_buf;          // [max_pf, NH * HD]
    float                     *k_buf;          // [max_pf, NKV * HD]
    float                     *v_buf;          // [max_pf, NKV * HD]
    float                     *attn_buf;       // [max_pf, NH * HD]
    float                     *attn_gate;      // [max_pf, NH * HD]
    float                     *idx_q_buf;      // [max_pf, IDX_NH * IDX_HD]
    float                     *idx_k_buf;      // [max_pf, IDX_HD]

    float                     *gdn_qkvz;       // [max_pf, gdn_c + gdn_z]
    float                     *gdn_qkv;        // [max_pf, gdn_c]
    float                     *gdn_z;          // [max_pf, gdn_z]
    float                     *gdn_ba;         // [max_pf, 2 * NV]
    float                     *gdn_alpha;      // [max_pf, NV]
    float                     *gdn_beta;       // [max_pf, NV]
    float                     *gdn_out;        // [max_pf, gdn_z]

    // MoE + Shared Expert + LoRA + MTP scratch
    float                     *sh_gate;        // [max_pf, max_sh_ff]
    float                     *sh_up;          // [max_pf, max_sh_ff]
    TriPiV4LoraRuntime         lora;
    float                     *thr_acc;        // [Q4_SM_MAX_SLOTS, H]
    float                     *mtp_X;          // [max_pf, HC * H]
    float                     *mtp_eh_in;      // [max_pf * HC, 2 * H]

    // Small-M (M=1..128) fine-grained MoE preallocated scratch
    float                     *sm_mid_f32;     // [Q4_SM_MAX_SLOTS, FF]
    TriPiQ8KBlock             *sm_mid_q8k;     // [Q4_SM_MAX_SLOTS, (FF + 255) / 256]
    TriPiQ80Block             *sm_mid_q80;     // [Q4_SM_MAX_SLOTS, (FF + 31) / 32]
    int8_t                    *sm_xq_h;        // [Q4_SM_MAX_PAIRS, 2 * H]
    float                     *sm_xs_h;        // [Q4_SM_MAX_PAIRS, ((H + 31) / 32) * 4]
    float                     *sm_xm_h;        // [Q4_SM_MAX_PAIRS, ((H + 31) / 32) * 4]
    int8_t                    *sm_xq_f;        // [Q4_SM_MAX_PAIRS, 2 * FF]
    float                     *sm_xs_f;        // [Q4_SM_MAX_PAIRS, ((FF + 31) / 32) * 4]
    float                     *sm_xm_f;        // [Q4_SM_MAX_PAIRS, ((FF + 31) / 32) * 4]

    // Routing / Watch Your Norms / Aux capture / GPU shared expert
    int                        topk_override;
    int                        wyn_mode;       // 0=off, 1=token_alpha (Eq. 4), 2=global_alpha (Eq. 3)
    float                      global_alpha;
    int                        n_aux;
    int32_t                    aux_layers[16];
    float                     *aux_buf;        // [max_pf, 16, H]
    int                        last_n;
    TriPiV4GpuShexpSubmitFn    gpu_sh_submit;
    TriPiV4GpuShexpWaitAddFn   gpu_sh_wait_add;
    int                        gpu_sh_min_m;
    int                        gpu_sh_max_m;

    // Tiered NVMe Weight Store, fail-closed error state, & routing trace/prefetch
    TriPiStreamStore          *stream_store;
    TriPiStreamPolicy         *stream_policy;
    TriPiStreamStore          *ple_store;
    int                        stream_prefetch_mode;  // 0=off, 1=early_router, 2=stat_markov_ple, 3=both, 4=trans
    int                        stream_prefill_bypass;
    int                        last_io_error;
    FILE                      *trace_fp;
    int32_t                   *prev_top_ids;          // [nl * 32]
    int32_t                   *prev_top_valid;        // [nl]
    uint64_t                   pf_pred_total;
    uint64_t                   pf_pred_hits;
    uint64_t                   pf_actual_total;
    int32_t                   *last_pred_ids;         // [nl * 32]
    int32_t                   *last_pred_cnt;         // [nl]
    int32_t                   *ple_route_ids;         // [nl * 4096 * 16]
    uint32_t                  *ple_route_tag;         // [nl * 4096]
    uint16_t                  *ple_route_cnt;         // [nl * 4096]
    uint64_t                   cur_ple_h3;
    int32_t                   *top_ids_buf;           // [max_pf * 32]
    float                     *top_wts_buf;           // [max_pf * 32]
    int32_t                   *npu_etok;              // [max_pf * 32]
    int32_t                   *npu_ek;                // [max_pf * 32]
    float                     *npu_ewt;               // [max_pf * 32]
    int16_t                   *trans_top;             // [nl * NE * 4]
    int                        trans_loaded_file;
    TriPiExpertView           *sm_views;              // lazy [512] heap buffer for stream mode
    TriPiExpertView           *views_by_e;            // lazy [512] heap buffer for stream mode

    // Pre-allocated QSA indexer scratch
    int32_t                   *qsa_sel_cells;         // [max_pf, qsa_max_sel]
    int32_t                   *qsa_sel_cnt;           // [max_pf]
    float                     *qsa_scores;            // [qsa_scores_cap]
    float                     *qsa_h_vals;            // [TRIPI_V4_MAX_THREADS, qsa_max_pools]
    int32_t                   *qsa_h_ids;             // [TRIPI_V4_MAX_THREADS, qsa_max_pools]
    float                     *qsa_m1_sc;             // [TRIPI_V4_MAX_THREADS, 8, qsa_m1_sc_cap]
    int                        qsa_m1_sc_cap;
    int                        qsa_max_sel;
    int                        qsa_max_pools;
    int                        qsa_scores_cap;

    // Dynamically sized 64B-aligned per-thread MoE batch scratch + scalar scratch
    TriPiV4MoeBatchScratch     batch_scratch;
    float                     *h_final_tmp;           // [H]
    float                     *mtp_e_tmp;             // [H]
    float                     *mtp_e_nrm;             // [H]
    float                     *mtp_h_nrm;             // [HC * H]

    // Per-instance continuous batching / prefix cache slots (zero globals/TLS)
    Q4StateSlot                slots[Q4_MAX_SLOTS];
};

// ----------------------------------------------------------------------------
// Portable Math, Env, Format & Alignment Helpers
// ----------------------------------------------------------------------------
static inline int q4_active_nt(const TriPiV4Q4 *q4) {
    int nt = (q4 && q4->rt) ? tripi_runtime_get_active_threads(q4->rt) : 1;
    return (nt > 0) ? nt : 1;
}

static inline float q4_dot_f32_1row(const float * restrict a, const float * restrict b, int n) {
#if defined(__aarch64__)
    return tripi_dot_f32_1row(a, b, n);
#else
    float acc = 0.0f;
    for (int i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
#endif
}

static inline int q4_active_topk(const TriPiV4Q4 *q4) {
    int k = (q4->topk_override > 0 && q4->topk_override <= q4->spec.NE && q4->topk_override <= 32)
          ? q4->topk_override : q4->spec.TOPK;
    return k;
}

static inline int q4_use_pf(int n, const uint8_t *pf, int t_pf) {
    (void)t_pf;
    // Reserve prefill-packed weights strictly for prefill (n >= 16) so small-M
    // speculative verification stays 100% weight-identical to M=1 decode!
    return (pf != NULL && n >= 16);
}

static inline int q4_spec_layer_kpool(const TriPiV4Q4Spec *s, const TriPiV4Q4Layer *layers, int n_all, int l) {
    if (layers && l >= 0 && l < n_all && layers[l].qsa_kpool > 0) return layers[l].qsa_kpool;
    return (s && s->idx_kpool > 0) ? s->idx_kpool : 4;
}

static inline int q4_layer_pool_stride(const TriPiV4Q4 *q4, int l) {
    const int n_all = q4->spec.nl + (q4->spec.has_mtp ? 1 : 0);
    return q4_spec_layer_kpool(&q4->spec, q4->layers, n_all, l);
}

static inline int q4_fmt_uses_f32(int fmt) {
    return (fmt == TRIPI_GGML_F32 || fmt == TRIPI_GGML_F16 || fmt == TRIPI_GGML_BF16);
}

static inline int q4_fmt_uses_q80(int fmt, int K) {
    return (fmt == TRIPI_GGML_IQ4_NL || fmt == TRIPI_GGML_Q8_0 ||
            fmt == TRIPI_GGML_Q5_0   || fmt == TRIPI_GGML_MXFP4 ||
            ((fmt == TRIPI_GGML_Q2_0 || fmt == TRIPI_GGML_Q4_0) && (K & 255) != 0));
}

static inline int q4_fmt_uses_q8k(int fmt, int K) {
    return (!q4_fmt_uses_f32(fmt) && !q4_fmt_uses_q80(fmt, K));
}

static inline int q4_m1_preq_mode(int fmt, int K) {
    if ((K & 255) != 0) return 0;
    if (fmt == TRIPI_GGML_F32 || fmt == TRIPI_GGML_F16 || fmt == TRIPI_GGML_BF16 ||
        fmt == TRIPI_V4_FMT_Q4_G32 || fmt == TRIPI_V4_FMT_Q8_I8MM4 ||
        fmt == TRIPI_V4_FMT_IQ1M_FAST ||
        fmt == TRIPI_GGML_PQ2_0 || fmt == TRIPI_GGML_Q2_0) {
        return 0;
    }
    if (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || fmt == TRIPI_GGML_Q6_K ||
        fmt == TRIPI_GGML_Q2_K || fmt == TRIPI_GGML_Q3_K || fmt == TRIPI_V4_FMT_Q3K_FAST ||
        fmt == TRIPI_GGML_IQ2_XXS || fmt == TRIPI_GGML_IQ2_XS ||
        fmt == TRIPI_GGML_IQ3_XXS || fmt == TRIPI_GGML_IQ3_S || fmt == TRIPI_GGML_IQ2_S ||
        fmt == TRIPI_GGML_IQ4_XS || fmt == TRIPI_GGML_IQ1_M || fmt == TRIPI_GGML_Q4_0) {
        return 1;
    }
    return 2;
}

static inline int q4_pick_ladder_bucket(const int32_t *s_ladder, int n_ladder, int s_run, int SMAX) {
    if (!s_ladder || n_ladder <= 0) return SMAX;
    for (int i = 0; i < n_ladder; i++) {
        if (s_ladder[i] >= s_run && s_ladder[i] <= SMAX) return s_ladder[i];
    }
    return -1;
}

static uint16_t *q4_try_pack_exact_bf16(const float *src, size_t n_elems) {
    if (!src || n_elems == 0) return NULL;
    for (size_t i = 0; i < n_elems; i++) {
        uint32_t u = 0;
        memcpy(&u, &src[i], sizeof(u));
        if ((u & 0xFFFFu) != 0u) return NULL;
    }
    uint16_t *dst = (uint16_t *)v4_aligned_alloc(n_elems * sizeof(uint16_t));
    if (!dst) return NULL;
    for (size_t i = 0; i < n_elems; i++) {
        uint32_t u = 0;
        memcpy(&u, &src[i], sizeof(u));
        dst[i] = (uint16_t)(u >> 16);
    }
    return dst;
}

static int q4_pread_exact(int fd, void *buf, size_t n, off_t off) {
    if (fd < 0) return -1;
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, off + (off_t)got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int q4_validate_batch_slots(int B, const int32_t *sids) {
    return v4_validate_batch_slots(B, Q4_MAX_BATCH, Q4_MAX_SLOTS, sids);
}

// ----------------------------------------------------------------------------
// GPU Shared-Expert & NVMe Tiered Stream Store / Trace / Prefetch APIs
// ----------------------------------------------------------------------------
void tripi_v4_q4_set_gpu_shexp(
    TriPiV4Q4 *q4, TriPiV4GpuShexpSubmitFn submit_fn, TriPiV4GpuShexpWaitAddFn wait_add_fn,
    int min_m, int max_m
) {
    if (!q4) return;
    q4->gpu_sh_submit   = submit_fn;
    q4->gpu_sh_wait_add = wait_add_fn;
    q4->gpu_sh_min_m    = (min_m > 0) ? min_m : 1;
    q4->gpu_sh_max_m    = (max_m > 0) ? max_m : 512;
}

void tripi_v4_q4_set_stream_store(
    TriPiV4Q4 *q4, TriPiStreamStore *store, int prefetch_mode, int prefill_bypass
) {
    if (!q4) return;
    q4->stream_store          = store;
    q4->stream_prefetch_mode  = prefetch_mode;
    q4->stream_prefill_bypass = prefill_bypass;
    if (q4->stream_policy) {
        tripi_stream_policy_destroy(q4->stream_policy);
        q4->stream_policy = NULL;
    }
    if (store && q4->active) {
        if (!q4->sm_views) {
            q4->sm_views = (TriPiExpertView *)calloc(512u, sizeof(TriPiExpertView));
        }
        if (!q4->views_by_e) {
            q4->views_by_e = (TriPiExpertView *)calloc(512u, sizeof(TriPiExpertView));
        }
        if (q4->spec.nl > 0 && q4->spec.NE > 0) {
            TriPiStreamStats st;
            tripi_stream_get_stats(store, &st);
            uint32_t exp_b = (st.arena_slots > 0 && st.arena_bytes > 0)
                ? (uint32_t)(st.arena_bytes / (uint64_t)st.arena_slots)
                : (2u * 1024u * 1024u);
            TriPiStreamPolicyConfig pcfg;
            tripi_stream_policy_config_default(
                &pcfg, TRIPI_STREAM_MODEL_QWEN4, q4->spec.nl, q4->spec.NE, q4->spec.TOPK, exp_b
            );
            tripi_stream_policy_apply_env(&pcfg);
            q4->stream_policy = tripi_stream_policy_create(&pcfg);
        }
    }
    if (q4->active && q4->spec.nl > 0 && prefetch_mode >= 2 && !q4->ple_route_ids) {
        size_t nl = (size_t)q4->spec.nl;
        int32_t  *ids = (int32_t  *)calloc(nl * 4096u * 16u, sizeof(int32_t));
        uint32_t *tag = (uint32_t *)calloc(nl * 4096u, sizeof(uint32_t));
        uint16_t *cnt = (uint16_t *)calloc(nl * 4096u, sizeof(uint16_t));
        if (ids && tag && cnt) {
            q4->ple_route_ids = ids;
            q4->ple_route_tag = tag;
            q4->ple_route_cnt = cnt;
        } else {
            free(ids); free(tag); free(cnt);
        }
    }
    if (q4->active && q4->spec.nl > 0 && q4->spec.NE > 0 && prefetch_mode == 4 && !q4->trans_top) {
        size_t n_ent = (size_t)q4->spec.nl * (size_t)q4->spec.NE * 4u;
        q4->trans_top = (int16_t *)malloc(n_ent * sizeof(int16_t));
        if (q4->trans_top) {
            for (size_t i = 0; i < n_ent; i++) q4->trans_top[i] = -1;
        }
    }
}

typedef struct __attribute__((packed)) {
    char     magic[8];      /* "TTRANS01" */
    uint32_t version;       /* 1 */
    uint32_t nl;
    uint32_t ne;
    uint32_t k_per_exp;     /* 4 */
    char     model_fp[65];
    uint8_t  pad[7];
} Q4TtransHeader;

int tripi_v4_q4_load_ttrans(TriPiV4Q4 *q4, const char *path, const char *expected_fp_opt) {
    if (!q4 || !q4->active || !path || !path[0]) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    Q4TtransHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return -1; }
    if (memcmp(hdr.magic, "TTRANS01", 8) != 0 || hdr.version != 1u ||
        (int)hdr.nl != q4->spec.nl || (int)hdr.ne != q4->spec.NE || hdr.k_per_exp != 4u) {
        fclose(fp);
        return -2;
    }
    if (expected_fp_opt && expected_fp_opt[0] && strncmp(hdr.model_fp, expected_fp_opt, 64) != 0) {
        fclose(fp);
        return -3;
    }
    size_t n_ent = (size_t)q4->spec.nl * (size_t)q4->spec.NE * 4u;
    int16_t *buf = (int16_t *)malloc(n_ent * sizeof(int16_t));
    if (!buf) { fclose(fp); return -4; }
    if (fread(buf, sizeof(int16_t), n_ent, fp) != n_ent) {
        free(buf);
        fclose(fp);
        return -5;
    }
    fclose(fp);
    for (size_t i = 0; i < n_ent; i++) {
        if (buf[i] < -1 || buf[i] >= q4->spec.NE) buf[i] = -1;
    }
    free(q4->trans_top);
    q4->trans_top = buf;
    q4->trans_loaded_file = 1;
    return 0;
}

void tripi_v4_q4_set_ple_store(TriPiV4Q4 *q4, TriPiStreamStore *store) {
    if (!q4) return;
    q4->ple_store = store;
}

int tripi_v4_q4_get_last_error(const TriPiV4Q4 *q4) {
    return q4 ? q4->last_io_error : -1;
}

void tripi_v4_q4_clear_error(TriPiV4Q4 *q4) {
    if (q4) q4->last_io_error = 0;
}

int tripi_v4_q4_set_trace(TriPiV4Q4 *q4, const char *path) {
    if (!q4) return -1;
    if (q4->trace_fp) { fclose(q4->trace_fp); q4->trace_fp = NULL; }
    if (!path || !path[0]) return 0;
    q4->trace_fp = fopen(path, "wb");
    return q4->trace_fp ? 0 : -1;
}

void tripi_v4_q4_get_prefetch_stats(
    const TriPiV4Q4 *q4, uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total
) {
    if (!q4) {
        if (pred_total) *pred_total = 0;
        if (pred_hits) *pred_hits = 0;
        if (actual_total) *actual_total = 0;
        return;
    }
    if (q4->stream_policy) {
        TriPiStreamPolicyStats ps;
        tripi_stream_policy_get_stats(q4->stream_policy, &ps);
        if (pred_total) *pred_total = ps.pred_total;
        if (pred_hits) *pred_hits = ps.pred_hits;
        if (actual_total) *actual_total = ps.actual_total;
        return;
    }
    if (pred_total) *pred_total = q4->pf_pred_total;
    if (pred_hits) *pred_hits = q4->pf_pred_hits;
    if (actual_total) *actual_total = q4->pf_actual_total;
}

void tripi_v4_q4_get_policy_stats(const TriPiV4Q4 *q4, TriPiStreamPolicyStats *out) {
    if (!out) return;
    if (q4 && q4->stream_policy) {
        if (q4->stream_store) {
            TriPiStreamStats ss;
            tripi_stream_get_stats(q4->stream_store, &ss);
            tripi_stream_policy_sync_stats(q4->stream_policy, &ss, -1.0);
        }
        tripi_stream_policy_get_stats(q4->stream_policy, out);
    } else {
        memset(out, 0, sizeof(*out));
    }
}

void tripi_v4_q4_reset_prefetch_stats(TriPiV4Q4 *q4) {
    if (!q4) return;
    q4->pf_pred_total   = 0;
    q4->pf_pred_hits    = 0;
    q4->pf_actual_total = 0;
    if (q4->last_pred_cnt && q4->spec.nl > 0) {
        memset(q4->last_pred_cnt, 0, (size_t)q4->spec.nl * sizeof(int32_t));
    }
    if (q4->prev_top_valid && q4->spec.nl > 0) {
        memset(q4->prev_top_valid, 0, (size_t)q4->spec.nl * sizeof(int32_t));
    }
    if (q4->stream_policy) tripi_stream_policy_reset_stats(q4->stream_policy);
    if (q4->stream_store)  tripi_stream_reset_stall_window(q4->stream_store);
}

// ----------------------------------------------------------------------------
// Hyper-Connections: Mix ([T, HC, H] -> h[T, H] + inj[T, HC]) & Combine
// ----------------------------------------------------------------------------
typedef struct {
    TriPiV4ActBuf *abuf;
    const float   *X;
    const float   *norm_w;
    float         *N;
    int            n, HC, H;
    float          eps;
    int            quant_mode; // 0=none, 1=quant into abuf->q8k (n==1), 2=quant into abuf->q80[0] (n==1)
} Q4HcNormCtx;

static void q4_hc_norm_task(int tid, int nt, void *p) {
    Q4HcNormCtx *c = (Q4HcNormCtx *)p;
    const int total = c->n * c->HC;
    if (total <= nt) {
        for (int idx = tid; idx < total; idx += nt) {
            int t = idx / c->HC;
            int s = idx % c->HC;
            const size_t off = ((size_t)t * (size_t)c->HC + (size_t)s) * (size_t)c->H;
            float *dst = c->N + off;
            v4_rmsnorm(c->X + off, c->norm_w + (size_t)s * (size_t)c->H, c->H, c->eps, dst);
            if (c->quant_mode == 1) {
                tripi_quant_row_q8_k(dst, c->H, c->abuf->q8k + (size_t)s * (size_t)(c->H / 256));
            } else if (c->quant_mode == 2) {
                tripi_quant_row_q8_0(dst, c->H, c->abuf->q80[0] + (size_t)s * (size_t)(c->H / 32));
            }
        }
        return;
    }
    int i0 = (total * tid) / nt;
    int i1 = (total * (tid + 1)) / nt;
    for (int idx = i0; idx < i1; idx++) {
        int t = idx / c->HC;
        int s = idx % c->HC;
        const size_t off = ((size_t)t * (size_t)c->HC + (size_t)s) * (size_t)c->H;
        float *dst = c->N + off;
        v4_rmsnorm(c->X + off, c->norm_w + (size_t)s * (size_t)c->H, c->H, c->eps, dst);
        if (c->quant_mode == 1) {
            tripi_quant_row_q8_k(dst, c->H, c->abuf->q8k + (size_t)s * (size_t)(c->H / 256));
        } else if (c->quant_mode == 2) {
            tripi_quant_row_q8_0(dst, c->H, c->abuf->q80[0] + (size_t)s * (size_t)(c->H / 32));
        }
    }
}

typedef struct {
    const TriPiRuntime  *rt;
    const TriPiV4ActBuf *abuf;
    const uint8_t       *w_up;
    int                  t_up, D, LR, HC, H;
    const float         *N;
    float               *gate;
    float               *mixed;
} Q4HcUpGateMixCtx;

static void q4_hc_up_gatemix_task(int tid, int nt, void *p) {
    Q4HcUpGateMixCtx *c = (Q4HcUpGateMixCtx *)p;
    const int H = c->H, HC = c->HC, D = c->D, LR = c->LR;
    int j0, j1;
    tripi_v4_split_range_nt(c->rt, tid, nt, H, 4, &j0, &j1);
    if (j0 >= j1) return;
    for (int s = 0; s < HC; s++) {
        v4_matvec_rows_s(c->abuf, c->w_up, c->t_up, D, LR, c->gate, s * H + j0, s * H + j1, 0);
    }
    const float inv_hc = 1.0f / (float)HC;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_hc);
    for (int j = j0; j < j1; j += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int s = 0; s < HC; s++) {
            const size_t off = (size_t)s * (size_t)H + (size_t)j;
            float32x4_t g   = vld1q_f32(c->gate + off);
            float32x4_t sig = tripi_sigmoid_f32x4(g);
            acc = vfmaq_f32(acc, vld1q_f32(c->N + off), sig);
        }
        vst1q_f32(c->mixed + j, vmulq_f32(acc, vinv));
    }
#else
    for (int j = j0; j < j1; j++) {
        float acc = 0.0f;
        for (int s = 0; s < HC; s++) {
            const size_t off = (size_t)s * (size_t)H + (size_t)j;
            acc += c->N[off] * tripi_sigmoid_f32(c->gate[off]);
        }
        c->mixed[j] = acc * inv_hc;
    }
#endif
}

typedef struct {
    Q4HcNormCtx a;
    Q4HcNormCtx b;
} Q4HcNorm2Ctx;

static void q4_hc_norm2_task(int tid, int nt, void *p) {
    Q4HcNorm2Ctx *c = (Q4HcNorm2Ctx *)p;
    const int na = c->a.n * c->a.HC;
    const int nb = c->b.n * c->b.HC;
    const int total = na + nb;
    int i0 = (total * tid) / nt;
    int i1 = (total * (tid + 1)) / nt;
    for (int idx = i0; idx < i1; idx++) {
        if (idx < na) {
            int t = idx / c->a.HC;
            int s = idx % c->a.HC;
            const size_t off = ((size_t)t * (size_t)c->a.HC + (size_t)s) * (size_t)c->a.H;
            v4_rmsnorm(c->a.X + off, c->a.norm_w + (size_t)s * (size_t)c->a.H, c->a.H, c->a.eps, c->a.N + off);
        } else {
            int j = idx - na;
            int t = j / c->b.HC;
            int s = j % c->b.HC;
            const size_t off = ((size_t)t * (size_t)c->b.HC + (size_t)s) * (size_t)c->b.H;
            v4_rmsnorm(c->b.X + off, c->b.norm_w + (size_t)s * (size_t)c->b.H, c->b.H, c->b.eps, c->b.N + off);
        }
    }
}

typedef struct {
    const float *N;
    const float *gate;
    float       *mixed;
    int          n, HC, H;
} Q4HcGateMixCtx;

static void q4_hc_gatemix_task(int tid, int nt, void *p) {
    Q4HcGateMixCtx *c = (Q4HcGateMixCtx *)p;
    const int H = c->H, HC = c->HC, D = HC * H;
    const float inv_hc = 1.0f / (float)HC;
    const int nq = H / 4;
    const int total = c->n * nq;
    const int idx0 = (total * tid) / nt;
    const int idx1 = (total * (tid + 1)) / nt;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_hc);
    for (int idx = idx0; idx < idx1; idx++) {
        const int t = idx / nq;
        const int j = (idx % nq) * 4;
        const float *Nt = c->N    + (size_t)t * (size_t)D;
        const float *Gt = c->gate + (size_t)t * (size_t)D;
        float       *Mt = c->mixed + (size_t)t * (size_t)H;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int s = 0; s < HC; s++) {
            const size_t off = (size_t)s * (size_t)H + (size_t)j;
            float32x4_t g   = vld1q_f32(Gt + off);
            float32x4_t sig = tripi_sigmoid_f32x4(g);
            acc = vfmaq_f32(acc, vld1q_f32(Nt + off), sig);
        }
        vst1q_f32(Mt + j, vmulq_f32(acc, vinv));
    }
#else
    for (int idx = idx0; idx < idx1; idx++) {
        const int t = idx / nq;
        const int j0 = (idx % nq) * 4;
        const float *Nt = c->N    + (size_t)t * (size_t)D;
        const float *Gt = c->gate + (size_t)t * (size_t)D;
        float       *Mt = c->mixed + (size_t)t * (size_t)H;
        for (int j = j0; j < j0 + 4; j++) {
            float acc = 0.0f;
            for (int s = 0; s < HC; s++) {
                const size_t off = (size_t)s * (size_t)H + (size_t)j;
                acc += Nt[off] * tripi_sigmoid_f32(Gt[off]);
            }
            Mt[j] = acc * inv_hc;
        }
    }
#endif
}

typedef struct {
    const float *hc_u;
    float       *hc_lo;
    float       *out_inj;
    int          n, LR, HC, u_stride, has_inject;
    float        inv_hc;
} Q4HcActCtx;

static void q4_hc_act_task(int tid, int nt, void *p) {
    Q4HcActCtx *c = (Q4HcActCtx *)p;
    const int LR = c->LR, HC = c->HC, u_stride = c->u_stride;
    const float inv_hc = c->inv_hc;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_hc);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t two  = vdupq_n_f32(2.0f);
#endif
    for (int t = t0; t < t1; t++) {
        const float *us = c->hc_u + (size_t)t * (size_t)u_stride;
        if (c->has_inject && c->out_inj) {
            float *idst = c->out_inj + (size_t)t * (size_t)HC;
#if defined(__aarch64__)
            if (HC == 4) {
                float32x4_t v = vmulq_f32(vld1q_f32(us + LR), vinv);
                vst1q_f32(idst, vdivq_f32(two, vaddq_f32(one, tripi_fast_exp_f32x4(vnegq_f32(v)))));
            } else
#endif
            {
                for (int s = 0; s < HC; s++) {
                    float v = us[LR + s] * inv_hc;
                    idst[s] = 2.0f / (1.0f + expf(-v));
                }
            }
        }
        float *lo_dst = c->hc_lo + (size_t)t * (size_t)LR;
        int j = 0;
#if defined(__aarch64__)
        for (; j + 4 <= LR; j += 4) {
            float32x4_t v = vmulq_f32(vld1q_f32(us + j), vinv);
            vst1q_f32(lo_dst + j, tripi_silu_f32x4(v));
        }
#endif
        for (; j < LR; j++) {
            float v = us[j] * inv_hc;
            lo_dst[j] = v / (1.0f + expf(-v));
        }
    }
}

static void q4_hc_mix(
    TriPiV4Q4 *q4,
    const float *X, int n,
    const float *norm_w,
    const uint8_t *w_di, int t_di,
    const uint8_t *w_down, int t_down,
    const uint8_t *w_inj, int t_inj,
    const uint8_t *w_up, int t_up,
    int has_inject,
    float *out_mixed, float *out_inj
) {
    const int H = q4->spec.H, HC = q4->spec.HC, LR = q4->spec.HC_LR, D = HC * H;
    const float inv_hc = 1.0f / (float)HC;
    const int nt = q4_active_nt(q4);

    const int preq_di = (n == 1 && has_inject && w_di) ? q4_m1_preq_mode(t_di, H) : 0;

    // 1. Per-stream RMSNorm(X, norm_w) -> q4->N_buf [n, HC*H] (+ fused L1 Q8_K/Q8_0 quant at n==1)
    Q4HcNormCtx nc = { &q4->abuf, X, norm_w, q4->N_buf, n, HC, H, q4->spec.eps, preq_di };
    if (n * HC >= 4 && nt > 1) tripi_v4_parallel(q4->rt, q4_hc_norm_task, &nc);
    else                       q4_hc_norm_task(0, 1, &nc);

    // 2. Low-rank down + optional inject projection
    const int u_stride = LR + (has_inject ? HC : 0);
    if (has_inject && w_di) {
        if (preq_di != 0) {
            q4->abuf.x_f32 = q4->N_buf;
            TriPiV4LinCtx lc = { q4->rt, &q4->abuf, w_di, q4->hc_u, t_di, LR + HC, D, 1, u_stride, 0 };
            tripi_v4_parallel(q4->rt, v4_lin_task, &lc);
        } else {
            v4_linear_batch(q4->rt, &q4->abuf, w_di, t_di, LR + HC, D, n, q4->N_buf, q4->hc_u, u_stride);
        }
    } else {
        v4_linear_batch(q4->rt, &q4->abuf, w_down, t_down, LR, D, n, q4->N_buf, q4->hc_u, u_stride);
        if (has_inject && w_inj) {
            float *inj_tmp = (n <= q4->max_pf && q4->hc_inj_tmp)
                ? q4->hc_inj_tmp
                : (float *)v4_aligned_alloc((size_t)n * (size_t)HC * sizeof(float));
            if (!inj_tmp) { q4->last_io_error = -ENOMEM; return; }
            v4_linear_batch(q4->rt, &q4->abuf, w_inj, t_inj, HC, D, n, q4->N_buf, inj_tmp, HC);
            for (int t = 0; t < n; t++) {
                for (int s = 0; s < HC; s++) {
                    q4->hc_u[(size_t)t * (size_t)u_stride + LR + s] = inj_tmp[(size_t)t * (size_t)HC + (size_t)s];
                }
            }
            if (inj_tmp != q4->hc_inj_tmp) free(inj_tmp);
        }
    }

    // 3. Scale by 1/HC, SiLU(lo) -> q4->hc_lo [n, LR], and inject = 2 * sigmoid(u_inj)
    Q4HcActCtx ac = { q4->hc_u, q4->hc_lo, out_inj, n, LR, HC, u_stride, has_inject, inv_hc };
    if (n >= 4 && nt > 1) tripi_v4_parallel(q4->rt, q4_hc_act_task, &ac);
    else                  q4_hc_act_task(0, 1, &ac);

    // 4+5. Fused Up projection + GateMix at n==1
    if (n == 1 && (H & 3) == 0) {
        v4_quant_act_for_fmt(q4->rt, &q4->abuf, q4->hc_lo, 1, LR, t_up);
        Q4HcUpGateMixCtx ugc = { q4->rt, &q4->abuf, w_up, t_up, D, LR, HC, H, q4->N_buf, q4->hc_gate, out_mixed };
        if (nt > 1) tripi_v4_parallel(q4->rt, q4_hc_up_gatemix_task, &ugc);
        else        q4_hc_up_gatemix_task(0, 1, &ugc);
    } else {
        v4_linear_batch(q4->rt, &q4->abuf, w_up, t_up, D, LR, n, q4->hc_lo, q4->hc_gate, D);
        Q4HcGateMixCtx mc = { q4->N_buf, q4->hc_gate, out_mixed, n, HC, H };
        if (nt > 1) tripi_v4_parallel(q4->rt, q4_hc_gatemix_task, &mc);
        else        q4_hc_gatemix_task(0, 1, &mc);
    }
}

typedef struct {
    float       *X;
    const float *y;
    const float *inj;
    int          n, HC, H;
} Q4HcCombCtx;

static void q4_hc_comb_task(int tid, int nt, void *p) {
    Q4HcCombCtx *c = (Q4HcCombCtx *)p;
    const int H = c->H, HC = c->HC, D = HC * H;
    const int total = c->n * HC;
    const int i0 = (total * tid) / nt;
    const int i1 = (total * (tid + 1)) / nt;
    for (int idx = i0; idx < i1; idx++) {
        const int t = idx / HC;
        const int s = idx % HC;
        float       *Xs = c->X + (size_t)t * (size_t)D + (size_t)s * (size_t)H;
        const float *yt = c->y + (size_t)t * (size_t)H;
        const float  w  = c->inj[(size_t)t * (size_t)HC + (size_t)s];
        int j = 0;
#if defined(__aarch64__)
        float32x4_t vw = vdupq_n_f32(w);
        for (; j + 4 <= H; j += 4) {
            vst1q_f32(Xs + j, vfmaq_f32(vld1q_f32(Xs + j), vld1q_f32(yt + j), vw));
        }
#endif
        for (; j < H; j++) Xs[j] += yt[j] * w;
    }
}

static inline void q4_hc_combine(TriPiV4Q4 *q4, float *X, const float *y, const float *inj, int n) {
    Q4HcCombCtx cc = { X, y, inj, n, q4->spec.HC, q4->spec.H };
    if (n >= 2 && q4_active_nt(q4) > 1) tripi_v4_parallel(q4->rt, q4_hc_comb_task, &cc);
    else                                q4_hc_comb_task(0, 1, &cc);
}

// ----------------------------------------------------------------------------
// Layer-1 Zero-RAM Streaming 3-Gram PLE (pread() / TriPiStreamStore + dilated Conv1D)
// ----------------------------------------------------------------------------
typedef struct {
    const TriPiV4Q4Spec *spec;
    const uint32_t      *rows; // [n * n_heads]
    float               *emb;  // [n, n_heads * head_dim]
    int                  n, n_heads, head_dim;
    _Atomic int          io_err;
} Q4PleReadCtx;

typedef struct {
    const uint8_t *raw_all;
    float         *emb;
    int            total_rows;
    int            head_dim;
    int            ple_type;
    size_t         rb;
    float          sc;
} Q4PleDeqCtx;

static void q4_ple_deq_task(int tid, int nt, void *p) {
    Q4PleDeqCtx *c = (Q4PleDeqCtx *)p;
    int i0 = (c->total_rows * tid) / nt;
    int i1 = (c->total_rows * (tid + 1)) / nt;
    for (int idx = i0; idx < i1; idx++) {
        float *dst = c->emb + (size_t)idx * (size_t)c->head_dim;
        tripi_dequant_row(c->raw_all + (size_t)idx * c->rb, c->ple_type, c->head_dim, dst);
        if (c->sc != 1.0f) {
            for (int j = 0; j < c->head_dim; j++) dst[j] *= c->sc;
        }
    }
}

static void q4_ple_read_task(int tid, int nt, void *p) {
    Q4PleReadCtx *c = (Q4PleReadCtx *)p;
    const TriPiV4Q4Spec *s = c->spec;
    const int total = c->n * c->n_heads;
    int i0 = (total * tid) / nt;
    int i1 = (total * (tid + 1)) / nt;
    const size_t rb = (size_t)s->ple_row_bytes;
    uint8_t stack_raw[512];
    uint8_t *raw = (rb <= sizeof(stack_raw)) ? stack_raw : (uint8_t *)malloc(rb);
    if (!raw) {
        atomic_store(&c->io_err, -ENOMEM);
        return;
    }
    const float sc = s->ple_scale;
    for (int idx = i0; idx < i1; idx++) {
        uint32_t row_id = c->rows[idx];
        off_t off = (off_t)s->ple_file_off + (off_t)row_id * (off_t)rb;
        float *dst = c->emb + (size_t)idx * (size_t)c->head_dim;
        if (q4_pread_exact(s->ple_fd, raw, rb, off) == 0) {
            tripi_dequant_row(raw, s->ple_type, c->head_dim, dst);
            if (sc != 1.0f) {
                for (int j = 0; j < c->head_dim; j++) dst[j] *= sc;
            }
        } else {
            atomic_store(&c->io_err, -EIO);
            break;
        }
    }
    if (raw != stack_raw) free(raw);
}

typedef struct {
    const float *conv_w;     // [K, D]
    float       *conv_state; // [(K-1)*dil, D]
    const float *normed;     // [n, D]
    const float *gated;      // [n, D]
    float       *X;          // [n, D] in-place: X += gated + silu(conv)
    int          n, D, dil, K;
} Q4PleConvCtx;

static void q4_ple_conv_task(int tid, int nt, void *p) {
    Q4PleConvCtx *c = (Q4PleConvCtx *)p;
    const int D = c->D, n = c->n, dil = c->dil, K = c->K;
    const int hist = (K - 1) * dil;
    const int nq = D / 4;
    const int d0 = ((nq * tid) / nt) * 4;
    const int d1 = (tid == nt - 1) ? D : (((nq * (tid + 1)) / nt) * 4);
    if (d0 >= d1) return;

    if (K == 4 && dil == 3 && ((d1 - d0) & 3) == 0) {
        const float *w0 = c->conv_w;
        const float *w1 = c->conv_w + (size_t)D;
        const float *w2 = c->conv_w + (size_t)2 * (size_t)D;
        const float *w3 = c->conv_w + (size_t)3 * (size_t)D;
        for (int t = 0; t < n; t++) {
            const float *zt = c->normed + (size_t)t * (size_t)D;
            const float *gt = c->gated  + (size_t)t * (size_t)D;
            float       *Xt = c->X      + (size_t)t * (size_t)D;
            float *s0 = c->conv_state;
            float *s3 = c->conv_state + (size_t)3 * (size_t)D;
            float *s6 = c->conv_state + (size_t)6 * (size_t)D;
#if defined(__aarch64__)
            for (int d = d0; d < d1; d += 4) {
                float32x4_t zcur = vld1q_f32(zt + d);
                float32x4_t u = vfmaq_f32(
                    vfmaq_f32(
                        vfmaq_f32(vmulq_f32(vld1q_f32(s0 + d), vld1q_f32(w0 + d)),
                                  vld1q_f32(s3 + d), vld1q_f32(w1 + d)),
                        vld1q_f32(s6 + d), vld1q_f32(w2 + d)),
                    zcur, vld1q_f32(w3 + d));
                float32x4_t add = vaddq_f32(vld1q_f32(gt + d), tripi_silu_f32x4(u));
                vst1q_f32(Xt + d, vaddq_f32(vld1q_f32(Xt + d), add));
                for (int r = 0; r < hist - 1; r++) {
                    vst1q_f32(c->conv_state + (size_t)r * (size_t)D + d,
                              vld1q_f32(c->conv_state + (size_t)(r + 1) * (size_t)D + d));
                }
                vst1q_f32(c->conv_state + (size_t)(hist - 1) * (size_t)D + d, zcur);
            }
#else
            for (int d = d0; d < d1; d++) {
                float zcur = zt[d];
                float u = s0[d] * w0[d] + s3[d] * w1[d] + s6[d] * w2[d] + zcur * w3[d];
                Xt[d] += gt[d] + tripi_silu_f32(u);
                for (int r = 0; r < hist - 1; r++) {
                    c->conv_state[(size_t)r * (size_t)D + d] = c->conv_state[(size_t)(r + 1) * (size_t)D + d];
                }
                c->conv_state[(size_t)(hist - 1) * (size_t)D + d] = zcur;
            }
#endif
        }
        return;
    }

    // General K >= 2, dil >= 1 fallback
    for (int t = 0; t < n; t++) {
        const float *zt = c->normed + (size_t)t * (size_t)D;
        const float *gt = c->gated  + (size_t)t * (size_t)D;
        float       *Xt = c->X      + (size_t)t * (size_t)D;
        for (int d = d0; d < d1; d++) {
            float zcur = zt[d];
            float u = zcur * c->conv_w[(size_t)(K - 1) * (size_t)D + d];
            for (int k = 0; k < K - 1; k++) {
                u += c->conv_state[(size_t)(k * dil) * (size_t)D + d] * c->conv_w[(size_t)k * (size_t)D + d];
            }
            Xt[d] += gt[d] + tripi_silu_f32(u);
            for (int r = 0; r < hist - 1; r++) {
                c->conv_state[(size_t)r * (size_t)D + d] = c->conv_state[(size_t)(r + 1) * (size_t)D + d];
            }
            if (hist > 0) c->conv_state[(size_t)(hist - 1) * (size_t)D + d] = zcur;
        }
    }
}

typedef struct {
    const float *val;
    const float *key;
    const float *qnorm;
    float       *gated;
    int          n, HC, H;
    float        inv_sqrt_h;
} Q4PleGateCtx;

static void q4_ple_gate_task(int tid, int nt, void *p) {
    Q4PleGateCtx *c = (Q4PleGateCtx *)p;
    const int H = c->H, HC = c->HC;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    for (int t = t0; t < t1; t++) {
        const float *vt = c->val + (size_t)t * (size_t)H;
        for (int st = 0; st < HC; st++) {
            const size_t off = ((size_t)t * (size_t)HC + (size_t)st) * (size_t)H;
            const float *kt = c->key   + off;
            const float *qt = c->qnorm + off;
            float dot = 0.0f;
            int j = 0;
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; j + 8 <= H; j += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(kt + j),     vld1q_f32(qt + j));
                a1 = vfmaq_f32(a1, vld1q_f32(kt + j + 4), vld1q_f32(qt + j + 4));
            }
            for (; j + 4 <= H; j += 4) {
                a0 = vfmaq_f32(a0, vld1q_f32(kt + j), vld1q_f32(qt + j));
            }
            dot = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; j < H; j++) dot += kt[j] * qt[j];
            float ds = dot * c->inv_sqrt_h;
            float sgn = (ds > 0.0f) ? 1.0f : ((ds < 0.0f) ? -1.0f : 0.0f);
            float mag = sqrtf(fabsf(ds) > 1e-6f ? fabsf(ds) : 1e-6f);
            float g = 1.0f / (1.0f + expf(-(sgn * mag)));
            float *dst = c->gated + off;
            int k = 0;
#if defined(__aarch64__)
            float32x4_t vg = vdupq_n_f32(g);
            for (; k + 4 <= H; k += 4) {
                vst1q_f32(dst + k, vmulq_f32(vld1q_f32(vt + k), vg));
            }
#endif
            for (; k < H; k++) dst[k] = vt[k] * g;
        }
    }
}

static void q4_ple_apply(TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, float *X, int n, int pos0) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int H = s->H, HC = s->HC, D = HC * H;
    const int n_gram = s->ple_ngram;         // 3
    const int per_g  = s->ple_hpn;           // 8
    const int n_h    = (n_gram - 1) * per_g; // 16
    const int64_t eos = (int64_t)s->ple_eos_id;
    const int nt = q4_active_nt(q4);

    if (n_h <= 0 || n_h > 32 || n_gram < 2 || n_gram > 4) {
        q4->last_io_error = -EINVAL;
        return;
    }

    if (pos0 == 0) {
        memset(q4->ple_conv_state, 0, (size_t)(s->ple_conv_k - 1) * (size_t)n_gram * (size_t)D * sizeof(float));
    }

    // 1. Exact 64-bit XOR n-gram hashes with EOS window reset
    uint32_t rows_stack[1024];
    int n_rows_tot = n * n_h;
    uint32_t *rows = (n_rows_tot <= 1024) ? rows_stack : (uint32_t *)malloc((size_t)n_rows_tot * sizeof(uint32_t));
    if (!rows) { q4->last_io_error = -ENOMEM; return; }
    for (int t = 0; t < n; t++) {
        const int p = pos0 + t;
        uint64_t ctx[4];
        ctx[0] = (uint64_t)(uint32_t)q4->tok_hist[p];
        int cut = 0;
        for (int j = 1; j < n_gram; j++) {
            int64_t prev_t = (p - j >= 0) ? (int64_t)q4->tok_hist[p - j] : -1;
            if (cut || prev_t < 0 || prev_t == eos) {
                cut = 1;
                ctx[j] = (uint64_t)eos;
            } else {
                ctx[j] = (uint64_t)prev_t;
            }
        }
        uint64_t mixed = ctx[0] * s->ple_mult[0];
        for (int ng = 2; ng <= n_gram; ng++) {
            mixed ^= ctx[ng - 1] * s->ple_mult[ng - 1];
            const int base = (ng - 2) * per_g;
            for (int g = 0; g < per_g; g++) {
                const int hi = base + g;
                uint32_t vcap = s->ple_vocabs[hi];
                rows[(size_t)t * (size_t)n_h + (size_t)hi] =
                    s->ple_offsets[hi] + (vcap > 0u ? (uint32_t)(mixed % (uint64_t)vcap) : 0u);
            }
        }
        if (t == n - 1) q4->cur_ple_h3 = mixed;
    }

    // 2. Zero-RAM streaming PLE read + dequant into q4->ple_emb [n, H] (fail-closed)
    TriPiStreamStore *pstore = q4->ple_store ? q4->ple_store : q4->stream_store;
    if (pstore) {
        const int total_rows = n * n_h;
        const size_t rb = (size_t)s->ple_row_bytes;
        const size_t need_bytes = (size_t)total_rows * rb;
        uint8_t stack_raw[8192];
        uint8_t *raw_all = (need_bytes <= sizeof(stack_raw)) ? stack_raw : (uint8_t *)malloc(need_bytes);
        if (!raw_all) {
            q4->last_io_error = -ENOMEM;
            if (rows != rows_stack) free(rows);
            return;
        }
        (void)tripi_stream_ple_prefetch_chunk(pstore, rows, total_rows);
        int frc = tripi_stream_ple_fetch_raw(pstore, rows, total_rows, raw_all);
        if (frc == 0) {
            Q4PleDeqCtx dc = { raw_all, q4->ple_emb, total_rows, s->ple_head_dim, s->ple_type, rb, s->ple_scale };
            if (total_rows >= 64 && nt > 1) tripi_v4_parallel(q4->rt, q4_ple_deq_task, &dc);
            else                            q4_ple_deq_task(0, 1, &dc);
        } else if (frc == -EINVAL) {
            Q4PleReadCtx rc = { s, rows, q4->ple_emb, n, n_h, s->ple_head_dim, 0 };
            if (n * n_h >= 16 && nt > 1) tripi_v4_parallel(q4->rt, q4_ple_read_task, &rc);
            else                         q4_ple_read_task(0, 1, &rc);
            int rerr = atomic_load(&rc.io_err);
            if (rerr != 0) q4->last_io_error = rerr;
        } else {
            q4->last_io_error = frc;
        }
        if (raw_all != stack_raw) free(raw_all);
    } else {
        Q4PleReadCtx rc = { s, rows, q4->ple_emb, n, n_h, s->ple_head_dim, 0 };
        if (n * n_h >= 16 && nt > 1) tripi_v4_parallel(q4->rt, q4_ple_read_task, &rc);
        else                         q4_ple_read_task(0, 1, &rc);
        int rerr = atomic_load(&rc.io_err);
        if (rerr != 0) q4->last_io_error = rerr;
    }
    if (rows != rows_stack) free(rows);
    if (q4->last_io_error != 0) return;

    // 3. Key/Value projections
    v4_linear_batch(q4->rt, &q4->abuf, L->ple_key_w, L->t_ple_key, D, H, n, q4->ple_emb, q4->ple_key, D);
    v4_linear_batch(q4->rt, &q4->abuf, L->ple_val_w, L->t_ple_val, H, H, n, q4->ple_emb, q4->ple_val, H);

    // 4. Grouped RMSNorm on key and X (query) fused into one parallel region
    {
        Q4HcNormCtx kc = { &q4->abuf, q4->ple_key, L->ple_norm_key,   q4->ple_key,   n, HC, H, s->eps, 0 };
        Q4HcNormCtx qc = { &q4->abuf, X,           L->ple_norm_query, q4->ple_qnorm, n, HC, H, s->eps, 0 };
        if (n * HC >= 4 && nt > 1) {
            Q4HcNorm2Ctx n2 = { kc, qc };
            tripi_v4_parallel(q4->rt, q4_hc_norm2_task, &n2);
        } else {
            q4_hc_norm_task(0, 1, &kc);
            q4_hc_norm_task(0, 1, &qc);
        }
    }

    // 5. Parallel signed-sqrt sigmoid gate per stream -> gated = val * gate
    {
        Q4PleGateCtx gc = { q4->ple_val, q4->ple_key, q4->ple_qnorm, q4->ple_gated, n, HC, H, 1.0f / sqrtf((float)H) };
        if (n >= 8 && nt > 1) tripi_v4_parallel(q4->rt, q4_ple_gate_task, &gc);
        else                  q4_ple_gate_task(0, 1, &gc);
    }

    // 6. Grouped RMSNorm(gated, ple_norm_conv) -> q4->ple_normed
    {
        Q4HcNormCtx cc = { &q4->abuf, q4->ple_gated, L->ple_norm_conv, q4->ple_normed, n, HC, H, s->eps, 0 };
        if (n * HC >= 4 && nt > 1) tripi_v4_parallel(q4->rt, q4_hc_norm_task, &cc);
        else                       q4_hc_norm_task(0, 1, &cc);
    }
    if (q4->spec_capture && n <= 16 && q4->spec_ple_norm) {
        memcpy(q4->spec_ple_norm, q4->ple_normed, (size_t)n * (size_t)D * sizeof(float));
    }

    // 7. Dilated causal depthwise Conv1D + SiLU + X += gated + conv_out
    Q4PleConvCtx pcc = { L->ple_conv_w, q4->ple_conv_state, q4->ple_normed, q4->ple_gated, X, n, D, n_gram, s->ple_conv_k };
    if (nt > 1) tripi_v4_parallel(q4->rt, q4_ple_conv_task, &pcc);
    else        q4_ple_conv_task(0, 1, &pcc);
}

// ----------------------------------------------------------------------------
// Qwen4 Sigmoid-Gated DeltaNet Recurrence (RMSNorm(o) * sigmoid(z))
// ----------------------------------------------------------------------------
typedef struct {
    const float *conv_w;     // [dconv, C]
    float       *conv_state; // [dconv - 1, C]
    float       *qkv;        // [n, C] in-place
    int          n, C, dconv;
} Q4GdnConvGenCtx;

static void q4_gdn_conv_silu_gen_task(int tid, int nt, void *p) {
    Q4GdnConvGenCtx *c = (Q4GdnConvGenCtx *)p;
    const int C = c->C, n = c->n, K = c->dconv, hist = K - 1;
    const int d0 = (C * tid) / nt;
    const int d1 = (C * (tid + 1)) / nt;
    if (d0 >= d1) return;
    for (int t = 0; t < n; t++) {
        float *xt = c->qkv + (size_t)t * (size_t)C;
        for (int d = d0; d < d1; d++) {
            float xcur = xt[d];
            float y = xcur * c->conv_w[(size_t)hist * (size_t)C + (size_t)d];
            for (int r = 0; r < hist; r++) {
                y += c->conv_state[(size_t)r * (size_t)C + (size_t)d] * c->conv_w[(size_t)r * (size_t)C + (size_t)d];
            }
            for (int r = 0; r < hist - 1; r++) {
                c->conv_state[(size_t)r * (size_t)C + (size_t)d] = c->conv_state[(size_t)(r + 1) * (size_t)C + (size_t)d];
            }
            if (hist > 0) c->conv_state[(size_t)(hist - 1) * (size_t)C + (size_t)d] = xcur;
            xt[d] = tripi_silu_f32(y);
        }
    }
}

static inline void q4_gdn_run_conv_silu(
    TriPiV4Q4 *q4, const float *conv_w, float *conv_state, float *qkv, int n, int gdn_c
) {
    const int nt = q4_active_nt(q4);
    if (q4->spec.gdn_dconv == 4 && (gdn_c & 3) == 0) {
        TriPiV4GdnConvCtx cc = { conv_w, conv_state, qkv, n, gdn_c };
        if (n >= 2 && nt > 1) tripi_v4_parallel(q4->rt, v4_gdn_conv_silu_task, &cc);
        else                  v4_gdn_conv_silu_task(0, 1, &cc);
    } else {
        Q4GdnConvGenCtx gc = { conv_w, conv_state, qkv, n, gdn_c, q4->spec.gdn_dconv };
        if (n >= 2 && nt > 1) tripi_v4_parallel(q4->rt, q4_gdn_conv_silu_gen_task, &gc);
        else                  q4_gdn_conv_silu_gen_task(0, 1, &gc);
    }
}

typedef struct {
    const TriPiV4Q4Layer *L;
    int                   layer, n, NK, NV, DK, DV, C, row_tile, use_wy;
    float                 eps;
    const float          *S_in;
    float                *S_out;
    const float          *qkv;
    const float          *z_all;
    const float          *alpha;
    const float          *beta;
    const float          *kq_all;
    float                *out_all;
    _Atomic int           next_hv;
} Q4GdnRecCtx;

static inline void q4_gdn_head_run_tiled(
    const TriPiV4Q4Layer *L, int hv, int hk, int off, int n,
    int NK, int NV, int DK, int DV, int C, float eps, int row_tile,
    const float *S_in0, float *S_out,
    const float *qkv, const float *z_all, const float *alpha, const float *beta,
    const float *kq_all, float *out_all
) {
    const float scale = 1.0f / sqrtf((float)DK);
    const float a_val = L->ssm_a[hv];
    const float dt_b  = L->ssm_dt_bias[hv];
    const int rtile = (row_tile >= 2 && (row_tile & 1) == 0 && n > 1 && (DV & 1) == 0) ? row_tile : 0;

    if (rtile > 0) {
        float decay_t[64], beta_t[64], kq_t[64];
        for (int t0 = 0; t0 < n; t0 += 64) {
            const int tb = (t0 + 64 <= n) ? 64 : (n - t0);
            for (int tt = 0; tt < tb; tt++) {
                const int gt = off + t0 + tt;
                const size_t ix = (size_t)gt * (size_t)NV + (size_t)hv;
                const float alp = alpha[ix] + dt_b;
                const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
                decay_t[tt] = expf(a_val * sp);
                beta_t[tt]  = 1.0f / (1.0f + expf(-beta[ix]));
                if (kq_all) {
                    kq_t[tt] = kq_all[(size_t)gt * (size_t)NK + (size_t)hk];
                } else {
                    const float *q = qkv + (size_t)gt * (size_t)C + (size_t)hk * (size_t)DK;
                    const float *k = qkv + (size_t)gt * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                    kq_t[tt] = v4_gdn_kq(k, q, DK);
                }
            }
            for (int j0 = 0; j0 < DV; j0 += rtile) {
                const int j1 = (j0 + rtile < DV) ? (j0 + rtile) : DV;
                for (int tt = 0; tt < tb; tt++) {
                    const int gt = off + t0 + tt;
                    const float *S_rd  = (t0 == 0 && tt == 0) ? S_in0 : S_out;
                    const float decay  = decay_t[tt];
                    const float beta_v = beta_t[tt];
                    const float kq     = kq_t[tt];
                    const float *q = qkv + (size_t)gt * (size_t)C + (size_t)hk * (size_t)DK;
                    const float *k = qkv + (size_t)gt * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                    const float *v = qkv + (size_t)gt * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
                    float *out_h   = out_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
#if defined(__aarch64__)
                    const float32x4_t vdec = vdupq_n_f32(decay);
                    int j = j0;
                    for (; j + 4 <= j1; j += 4) {
                        const float *sr0 = S_rd  + (size_t)j * (size_t)DK;
                        const float *sr1 = sr0   + (size_t)DK;
                        const float *sr2 = sr1   + (size_t)DK;
                        const float *sr3 = sr2   + (size_t)DK;
                        float       *sw0 = S_out + (size_t)j * (size_t)DK;
                        float       *sw1 = sw0   + (size_t)DK;
                        float       *sw2 = sw1   + (size_t)DK;
                        float       *sw3 = sw2   + (size_t)DK;
                        float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                        float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                        float32x4_t sk2 = vdupq_n_f32(0.0f), sq2 = vdupq_n_f32(0.0f);
                        float32x4_t sk3 = vdupq_n_f32(0.0f), sq3 = vdupq_n_f32(0.0f);
                        int i = 0;
                        for (; i + 4 <= DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            float32x4_t vq = vld1q_f32(q + i);
                            float32x4_t s0 = vld1q_f32(sr0 + i);
                            float32x4_t s1 = vld1q_f32(sr1 + i);
                            float32x4_t s2 = vld1q_f32(sr2 + i);
                            float32x4_t s3 = vld1q_f32(sr3 + i);
                            sk0 = vfmaq_f32(sk0, s0, vk); sq0 = vfmaq_f32(sq0, s0, vq);
                            sk1 = vfmaq_f32(sk1, s1, vk); sq1 = vfmaq_f32(sq1, s1, vq);
                            sk2 = vfmaq_f32(sk2, s2, vk); sq2 = vfmaq_f32(sq2, s2, vq);
                            sk3 = vfmaq_f32(sk3, s3, vk); sq3 = vfmaq_f32(sq3, s3, vq);
                        }
                        float sk0_s = vaddvq_f32(sk0), sq0_s = vaddvq_f32(sq0);
                        float sk1_s = vaddvq_f32(sk1), sq1_s = vaddvq_f32(sq1);
                        float sk2_s = vaddvq_f32(sk2), sq2_s = vaddvq_f32(sq2);
                        float sk3_s = vaddvq_f32(sk3), sq3_s = vaddvq_f32(sq3);
                        for (; i < DK; i++) {
                            sk0_s += sr0[i] * k[i]; sq0_s += sr0[i] * q[i];
                            sk1_s += sr1[i] * k[i]; sq1_s += sr1[i] * q[i];
                            sk2_s += sr2[i] * k[i]; sq2_s += sr2[i] * q[i];
                            sk3_s += sr3[i] * k[i]; sq3_s += sr3[i] * q[i];
                        }
                        const float d0 = (v[j]     - decay * sk0_s) * beta_v;
                        const float d1 = (v[j + 1] - decay * sk1_s) * beta_v;
                        const float d2 = (v[j + 2] - decay * sk2_s) * beta_v;
                        const float d3 = (v[j + 3] - decay * sk3_s) * beta_v;
                        out_h[j]     = (decay * sq0_s + d0 * kq) * scale;
                        out_h[j + 1] = (decay * sq1_s + d1 * kq) * scale;
                        out_h[j + 2] = (decay * sq2_s + d2 * kq) * scale;
                        out_h[j + 3] = (decay * sq3_s + d3 * kq) * scale;
                        const float32x4_t vd0 = vdupq_n_f32(d0);
                        const float32x4_t vd1 = vdupq_n_f32(d1);
                        const float32x4_t vd2 = vdupq_n_f32(d2);
                        const float32x4_t vd3 = vdupq_n_f32(d3);
                        i = 0;
                        for (; i + 4 <= DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                            vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                            vst1q_f32(sw2 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr2 + i), vdec), vd2, vk));
                            vst1q_f32(sw3 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr3 + i), vdec), vd3, vk));
                        }
                        for (; i < DK; i++) {
                            sw0[i] = sr0[i] * decay + d0 * k[i];
                            sw1[i] = sr1[i] * decay + d1 * k[i];
                            sw2[i] = sr2[i] * decay + d2 * k[i];
                            sw3[i] = sr3[i] * decay + d3 * k[i];
                        }
                    }
                    for (; j + 2 <= j1; j += 2) {
                        const float *sr0 = S_rd  + (size_t)j * (size_t)DK;
                        const float *sr1 = sr0   + (size_t)DK;
                        float       *sw0 = S_out + (size_t)j * (size_t)DK;
                        float       *sw1 = sw0   + (size_t)DK;
                        float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                        float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                        int i = 0;
                        for (; i + 4 <= DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            float32x4_t vq = vld1q_f32(q + i);
                            float32x4_t s0 = vld1q_f32(sr0 + i);
                            float32x4_t s1 = vld1q_f32(sr1 + i);
                            sk0 = vfmaq_f32(sk0, s0, vk); sq0 = vfmaq_f32(sq0, s0, vq);
                            sk1 = vfmaq_f32(sk1, s1, vk); sq1 = vfmaq_f32(sq1, s1, vq);
                        }
                        float sk0_s = vaddvq_f32(sk0), sq0_s = vaddvq_f32(sq0);
                        float sk1_s = vaddvq_f32(sk1), sq1_s = vaddvq_f32(sq1);
                        for (; i < DK; i++) {
                            sk0_s += sr0[i] * k[i]; sq0_s += sr0[i] * q[i];
                            sk1_s += sr1[i] * k[i]; sq1_s += sr1[i] * q[i];
                        }
                        const float d0 = (v[j]     - decay * sk0_s) * beta_v;
                        const float d1 = (v[j + 1] - decay * sk1_s) * beta_v;
                        out_h[j]     = (decay * sq0_s + d0 * kq) * scale;
                        out_h[j + 1] = (decay * sq1_s + d1 * kq) * scale;
                        const float32x4_t vd0 = vdupq_n_f32(d0);
                        const float32x4_t vd1 = vdupq_n_f32(d1);
                        i = 0;
                        for (; i + 4 <= DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                            vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                        }
                        for (; i < DK; i++) {
                            sw0[i] = sr0[i] * decay + d0 * k[i];
                            sw1[i] = sr1[i] * decay + d1 * k[i];
                        }
                    }
                    for (; j < j1; j++) {
                        const float *sr = S_rd  + (size_t)j * (size_t)DK;
                        float       *sw = S_out + (size_t)j * (size_t)DK;
                        float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                        int i = 0;
                        for (; i + 4 <= DK; i += 4) {
                            float32x4_t s0 = vld1q_f32(sr + i);
                            sk0 = vfmaq_f32(sk0, s0, vld1q_f32(k + i));
                            sq0 = vfmaq_f32(sq0, s0, vld1q_f32(q + i));
                        }
                        float sk_s = vaddvq_f32(sk0), sq_s = vaddvq_f32(sq0);
                        for (; i < DK; i++) { sk_s += sr[i] * k[i]; sq_s += sr[i] * q[i]; }
                        const float dj = (v[j] - decay * sk_s) * beta_v;
                        out_h[j] = (decay * sq_s + dj * kq) * scale;
                        const float32x4_t vdj = vdupq_n_f32(dj);
                        i = 0;
                        for (; i + 4 <= DK; i += 4) {
                            vst1q_f32(sw + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr + i), vdec), vdj, vld1q_f32(k + i)));
                        }
                        for (; i < DK; i++) sw[i] = sr[i] * decay + dj * k[i];
                    }
#else
                    for (int j = j0; j < j1; j += 2) {
                        const float *sr0 = S_rd  + (size_t)j * (size_t)DK;
                        const float *sr1 = sr0   + (size_t)DK;
                        float       *sw0 = S_out + (size_t)j * (size_t)DK;
                        float       *sw1 = sw0   + (size_t)DK;
                        float sk0_s = 0.0f, sq0_s = 0.0f, sk1_s = 0.0f, sq1_s = 0.0f;
                        for (int i = 0; i < DK; i++) {
                            sk0_s += sr0[i] * k[i]; sq0_s += sr0[i] * q[i];
                            sk1_s += sr1[i] * k[i]; sq1_s += sr1[i] * q[i];
                        }
                        const float d0 = (v[j]     - decay * sk0_s) * beta_v;
                        const float d1 = (v[j + 1] - decay * sk1_s) * beta_v;
                        out_h[j]     = (decay * sq0_s + d0 * kq) * scale;
                        out_h[j + 1] = (decay * sq1_s + d1 * kq) * scale;
                        for (int i = 0; i < DK; i++) {
                            sw0[i] = sr0[i] * decay + d0 * k[i];
                            sw1[i] = sr1[i] * decay + d1 * k[i];
                        }
                    }
#endif
                }
            }
            for (int tt = 0; tt < tb; tt++) {
                const int gt = off + t0 + tt;
                const float *z = z_all   + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                float *out_h   = out_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                v4_rmsnorm(out_h, L->ssm_norm, DV, eps, out_h);
                int j = 0;
#if defined(__aarch64__)
                for (; j + 4 <= DV; j += 4) {
                    float32x4_t vz = vld1q_f32(z + j);
                    vst1q_f32(out_h + j, vmulq_f32(vld1q_f32(out_h + j), tripi_sigmoid_f32x4(vz)));
                }
#endif
                for (; j < DV; j++) out_h[j] *= tripi_sigmoid_f32(z[j]);
            }
        }
        return;
    }

    float o_tmp_stk[256] __attribute__((aligned(64)));
    float *o_tmp = (DV <= 256) ? o_tmp_stk : (float *)v4_aligned_alloc((size_t)DV * sizeof(float));
    if (!o_tmp) return;

    for (int t = 0; t < n; t++) {
        const int gt = off + t;
        const float *S_rd = (t == 0) ? S_in0 : S_out;
        const float alp = alpha[(size_t)gt * (size_t)NV + (size_t)hv] + dt_b;
        const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
        const float decay  = expf(a_val * sp);
        const float beta_v = 1.0f / (1.0f + expf(-beta[(size_t)gt * (size_t)NV + (size_t)hv]));

        const float *q = qkv   + (size_t)gt * (size_t)C + (size_t)hk * (size_t)DK;
        const float *k = qkv   + (size_t)gt * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
        const float *v = qkv   + (size_t)gt * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
        const float *z = z_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
        float *out_h   = out_all + (size_t)gt * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;

        const float kq = kq_all ? kq_all[(size_t)gt * (size_t)NK + (size_t)hk] : v4_gdn_kq(k, q, DK);
        int j = 0;
#if defined(__aarch64__)
        const float32x4_t vdec = vdupq_n_f32(decay);
        for (; j + 2 <= DV; j += 2) {
            const float *sr0 = S_rd  + (size_t)j * (size_t)DK;
            const float *sr1 = sr0   + (size_t)DK;
            float       *sw0 = S_out + (size_t)j * (size_t)DK;
            float       *sw1 = sw0   + (size_t)DK;
            float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
            float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 4 <= DK; i += 4) {
                float32x4_t vk = vld1q_f32(k + i);
                float32x4_t vq = vld1q_f32(q + i);
                float32x4_t s0 = vld1q_f32(sr0 + i);
                float32x4_t s1 = vld1q_f32(sr1 + i);
                sk0 = vfmaq_f32(sk0, s0, vk); sq0 = vfmaq_f32(sq0, s0, vq);
                sk1 = vfmaq_f32(sk1, s1, vk); sq1 = vfmaq_f32(sq1, s1, vq);
            }
            float sk0_s = vaddvq_f32(sk0), sq0_s = vaddvq_f32(sq0);
            float sk1_s = vaddvq_f32(sk1), sq1_s = vaddvq_f32(sq1);
            for (; i < DK; i++) {
                sk0_s += sr0[i] * k[i]; sq0_s += sr0[i] * q[i];
                sk1_s += sr1[i] * k[i]; sq1_s += sr1[i] * q[i];
            }
            const float d0 = (v[j]     - decay * sk0_s) * beta_v;
            const float d1 = (v[j + 1] - decay * sk1_s) * beta_v;
            o_tmp[j]     = (decay * sq0_s + d0 * kq) * scale;
            o_tmp[j + 1] = (decay * sq1_s + d1 * kq) * scale;
            const float32x4_t vd0 = vdupq_n_f32(d0);
            const float32x4_t vd1 = vdupq_n_f32(d1);
            i = 0;
            for (; i + 4 <= DK; i += 4) {
                float32x4_t vk = vld1q_f32(k + i);
                vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
            }
            for (; i < DK; i++) {
                sw0[i] = sr0[i] * decay + d0 * k[i];
                sw1[i] = sr1[i] * decay + d1 * k[i];
            }
        }
#endif
        for (; j < DV; j++) {
            const float *sr = S_rd  + (size_t)j * (size_t)DK;
            float       *sw = S_out + (size_t)j * (size_t)DK;
            float sk = 0.0f, sq = 0.0f;
            for (int i = 0; i < DK; i++) { sk += sr[i] * k[i]; sq += sr[i] * q[i]; }
            const float dj = (v[j] - decay * sk) * beta_v;
            o_tmp[j] = (decay * sq + dj * kq) * scale;
            for (int i = 0; i < DK; i++) sw[i] = sr[i] * decay + dj * k[i];
        }

        // Qwen4 GDN Gated RMSNorm: RMSNorm(o, ssm_norm, eps) * SIGMOID(z) (NOT SiLU!)
        v4_rmsnorm(o_tmp, L->ssm_norm, DV, eps, out_h);
        int dj = 0;
#if defined(__aarch64__)
        for (; dj + 4 <= DV; dj += 4) {
            float32x4_t vz = vld1q_f32(z + dj);
            vst1q_f32(out_h + dj, vmulq_f32(vld1q_f32(out_h + dj), tripi_sigmoid_f32x4(vz)));
        }
#endif
        for (; dj < DV; dj++) out_h[dj] *= tripi_sigmoid_f32(z[dj]);
    }
    if (o_tmp != o_tmp_stk) free(o_tmp);
}

static void q4_gdn_recurrence_task(int tid, int nt, void *p) {
    Q4GdnRecCtx *c = (Q4GdnRecCtx *)p;
    const int NV = c->NV, NK = c->NK, DK = c->DK, DV = c->DV;
    const int try_wy = (c->use_wy && c->n >= 16 && DK >= 4 && DV >= 4 && (DK & 3) == 0 && (DV & 3) == 0);
    float *wy_scratch = try_wy
        ? (float *)v4_aligned_alloc(v4_gdn_wy_scratch_floats(DK, DV) * sizeof(float))
        : NULL;
    (void)tid; (void)nt;
    while (1) {
        int hv = atomic_fetch_add_explicit(&c->next_hv, 1, memory_order_relaxed);
        if (hv >= NV) break;
        const int hk = hv % NK;
        const float *S_in0 = c->S_in + (size_t)hv * (size_t)DV * (size_t)DK;
        float       *S_out = c->S_out + (size_t)hv * (size_t)DV * (size_t)DK;
        if (wy_scratch && v4_gdn_wy_run_head(
                hv, hk, 0, c->n, NK, NV, DK, DV, c->C,
                c->L->ssm_a[hv], c->L->ssm_dt_bias[hv], c->L->ssm_norm, c->eps, 2,
                S_in0, S_out, c->qkv, c->z_all, c->alpha, c->beta, c->kq_all, c->out_all,
                wy_scratch)) {
            continue;
        }
        q4_gdn_head_run_tiled(
            c->L, hv, hk, 0, c->n, NK, NV, DK, DV, c->C, c->eps, c->row_tile,
            S_in0, S_out, c->qkv, c->z_all, c->alpha, c->beta, c->kq_all, c->out_all
        );
    }
    free(wy_scratch);
}

typedef struct {
    const float *qkvz;
    float       *qkv;
    float       *z;
    int          n, gdn_c, gdn_z;
} Q4GdnSplitCtx;

static void q4_gdn_split_task(int tid, int nt, void *p) {
    Q4GdnSplitCtx *c = (Q4GdnSplitCtx *)p;
    const int gdn_c = c->gdn_c, gdn_z = c->gdn_z, stride = gdn_c + gdn_z;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    for (int tok = t0; tok < t1; tok++) {
        const float *src = c->qkvz + (size_t)tok * (size_t)stride;
        memcpy(c->qkv + (size_t)tok * (size_t)gdn_c, src,         (size_t)gdn_c * sizeof(float));
        memcpy(c->z   + (size_t)tok * (size_t)gdn_z, src + gdn_c, (size_t)gdn_z * sizeof(float));
    }
}

typedef struct {
    float *qkv;
    float *kq_all; // optional [n, NK] shared k.q precompute
    int    n, gdn_c, NK, DK;
    float  eps;
} Q4GdnL2Ctx;

static void q4_gdn_l2norm_task(int tid, int nt, void *p) {
    Q4GdnL2Ctx *c = (Q4GdnL2Ctx *)p;
    const int gdn_c = c->gdn_c, NK = c->NK, DK = c->DK;
    const float eps = c->eps;
    const int total = c->n * NK;
    const int i0 = (total * tid) / nt;
    const int i1 = (total * (tid + 1)) / nt;
    for (int idx = i0; idx < i1; idx++) {
        const int tok = idx / NK;
        const int hk  = idx % NK;
        float *qt = c->qkv + (size_t)tok * (size_t)gdn_c;
        float *kt = qt + (size_t)NK * (size_t)DK;
        float *qh = qt + (size_t)hk * (size_t)DK;
        float *kh = kt + (size_t)hk * (size_t)DK;
        float sq_s = 0.0f, sk_s = 0.0f;
        int i = 0;
#if defined(__aarch64__)
        float32x4_t sq = vdupq_n_f32(0.0f), sk = vdupq_n_f32(0.0f);
        for (; i + 4 <= DK; i += 4) {
            float32x4_t vq = vld1q_f32(qh + i), vk = vld1q_f32(kh + i);
            sq = vfmaq_f32(sq, vq, vq); sk = vfmaq_f32(sk, vk, vk);
        }
        sq_s = vaddvq_f32(sq); sk_s = vaddvq_f32(sk);
#endif
        for (; i < DK; i++) { sq_s += qh[i] * qh[i]; sk_s += kh[i] * kh[i]; }
        const float iq_s = 1.0f / sqrtf(sq_s + eps);
        const float ik_s = 1.0f / sqrtf(sk_s + eps);
        float kq_s = 0.0f;
        i = 0;
#if defined(__aarch64__)
        float32x4_t iq = vdupq_n_f32(iq_s), ik = vdupq_n_f32(ik_s);
        float32x4_t kq0 = vdupq_n_f32(0.0f), kq1 = vdupq_n_f32(0.0f);
        for (; i + 8 <= DK; i += 8) {
            float32x4_t q0 = vmulq_f32(vld1q_f32(qh + i),     iq);
            float32x4_t k0 = vmulq_f32(vld1q_f32(kh + i),     ik);
            float32x4_t q1 = vmulq_f32(vld1q_f32(qh + i + 4), iq);
            float32x4_t k1 = vmulq_f32(vld1q_f32(kh + i + 4), ik);
            vst1q_f32(qh + i,     q0); vst1q_f32(kh + i,     k0);
            vst1q_f32(qh + i + 4, q1); vst1q_f32(kh + i + 4, k1);
            if (c->kq_all) {
                kq0 = vfmaq_f32(kq0, k0, q0);
                kq1 = vfmaq_f32(kq1, k1, q1);
            }
        }
        for (; i + 4 <= DK; i += 4) {
            float32x4_t q0 = vmulq_f32(vld1q_f32(qh + i), iq);
            float32x4_t k0 = vmulq_f32(vld1q_f32(kh + i), ik);
            vst1q_f32(qh + i, q0); vst1q_f32(kh + i, k0);
            if (c->kq_all) kq0 = vfmaq_f32(kq0, k0, q0);
        }
        if (c->kq_all) kq_s = vaddvq_f32(vaddq_f32(kq0, kq1));
#endif
        for (; i < DK; i++) {
            float qv = qh[i] * iq_s;
            float kv = kh[i] * ik_s;
            qh[i] = qv; kh[i] = kv;
            if (c->kq_all) kq_s += kv * qv;
        }
        if (c->kq_all) c->kq_all[idx] = kq_s;
    }
}

static void q4_run_gdn_layer(
    TriPiV4Q4 *q4, int l, const TriPiV4Q4Layer *L, const float *h_in, int n, int pos0, float *out_y
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int H = s->H, NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV;
    const int gdn_z = NV * DV;
    const int nt = q4_active_nt(q4);

    if (pos0 == 0) {
        memset(q4->conv_state[l], 0, (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float));
        memset(q4->gdn_state[l],  0, (size_t)NV * (size_t)DK * (size_t)DV * sizeof(float));
    }

    if (L->wqkv_z) {
        const int use_pf = q4_use_pf(n, L->wqkv_z_pf, L->t_qkv_z_pf);
        const uint8_t *w = use_pf ? L->wqkv_z_pf : L->wqkv_z;
        const int      t = use_pf ? L->t_qkv_z_pf : L->t_qkv_z;
        v4_linear_batch(q4->rt, &q4->abuf, w, t, gdn_c + gdn_z, H, n, h_in, q4->gdn_qkvz, gdn_c + gdn_z);
        Q4GdnSplitCtx sc = { q4->gdn_qkvz, q4->gdn_qkv, q4->gdn_z, n, gdn_c, gdn_z };
        if (n >= 8 && nt > 1) tripi_v4_parallel(q4->rt, q4_gdn_split_task, &sc);
        else                  q4_gdn_split_task(0, 1, &sc);
    } else {
        v4_linear_batch(q4->rt, &q4->abuf, L->wqkv, L->t_qkv, gdn_c, H, n, h_in, q4->gdn_qkv, gdn_c);
        v4_linear_batch(q4->rt, &q4->abuf, L->wz,   L->t_z,   gdn_z, H, n, h_in, q4->gdn_z,   gdn_z);
    }

    if (L->wba) {
        v4_linear_batch(q4->rt, &q4->abuf, L->wba, L->t_ba, 2 * NV, H, n, h_in, q4->gdn_ba, 2 * NV);
        for (int tok = 0; tok < n; tok++) {
            const float *src = q4->gdn_ba + (size_t)tok * (size_t)(2 * NV);
            memcpy(q4->gdn_beta  + (size_t)tok * (size_t)NV, src,      (size_t)NV * sizeof(float));
            memcpy(q4->gdn_alpha + (size_t)tok * (size_t)NV, src + NV, (size_t)NV * sizeof(float));
        }
    } else {
        v4_linear_batch(q4->rt, &q4->abuf, L->wbeta,  L->t_beta,  NV, H, n, h_in, q4->gdn_beta,  NV);
        v4_linear_batch(q4->rt, &q4->abuf, L->walpha, L->t_alpha, NV, H, n, h_in, q4->gdn_alpha, NV);
    }
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_Q,         h_in, H, n, q4->gdn_qkv,   gdn_c);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_K,         h_in, H, n, q4->gdn_z,     gdn_z);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_ATTN_GATE, h_in, H, n, q4->gdn_z,     gdn_z);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_ALPHA,     h_in, H, n, q4->gdn_alpha, NV);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_BETA,      h_in, H, n, q4->gdn_beta,  NV);

    if (q4->spec_capture && n <= 16 && q4->spec_conv_in && q4->spec_conv_in[l]) {
        memcpy(q4->spec_conv_in[l], q4->gdn_qkv, (size_t)n * (size_t)gdn_c * sizeof(float));
    }

    q4_gdn_run_conv_silu(q4, L->conv_w, q4->conv_state[l], q4->gdn_qkv, n, gdn_c);

    // Parallel L2-normalize Q and K per head + shared k.q precompute into dead q4->gdn_ba ([n, NK])
    float *kq_shared = (q4->gdn_ba && NK <= 2 * NV) ? q4->gdn_ba : NULL;
    {
        Q4GdnL2Ctx l2c = { q4->gdn_qkv, kq_shared, n, gdn_c, NK, DK, s->eps };
        if (n >= 2 && nt > 1) tripi_v4_parallel(q4->rt, q4_gdn_l2norm_task, &l2c);
        else                  q4_gdn_l2norm_task(0, 1, &l2c);
    }

    if (q4->spec_capture && n <= 16 && q4->spec_gdn_qkv && q4->spec_gdn_qkv[l]) {
        memcpy(q4->spec_gdn_qkv[l],   q4->gdn_qkv,   (size_t)n * (size_t)gdn_c * sizeof(float));
        memcpy(q4->spec_gdn_alpha[l], q4->gdn_alpha, (size_t)n * (size_t)NV    * sizeof(float));
        memcpy(q4->spec_gdn_beta[l],  q4->gdn_beta,  (size_t)n * (size_t)NV    * sizeof(float));
    }

    Q4GdnRecCtx rc;
    rc.L = L; rc.layer = l; rc.n = n; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.row_tile = q4->gdn_tile_rows;
    rc.use_wy   = q4->gdn_wy;
    rc.eps = s->eps; rc.qkv = q4->gdn_qkv; rc.z_all = q4->gdn_z; rc.alpha = q4->gdn_alpha; rc.beta = q4->gdn_beta;
    rc.kq_all = kq_shared; rc.out_all = q4->gdn_out;
    if (q4->gdn_spec_active && q4->in_verify && q4->gdn_snap && q4->gdn_snap[l]) {
        rc.S_in  = q4->gdn_state[l];
        rc.S_out = q4->gdn_snap[l];
        q4->gdn_spec_written = 1;
    } else {
        if (!q4->in_verify) { q4->gdn_spec_active = 0; q4->gdn_spec_written = 0; }
        rc.S_in  = q4->gdn_state[l];
        rc.S_out = q4->gdn_state[l];
    }
    atomic_store(&rc.next_hv, 0);
    tripi_v4_parallel(q4->rt, q4_gdn_recurrence_task, &rc);

    const int use_pf_o = q4_use_pf(n, L->ssm_out_pf, L->t_ssm_out_pf);
    const uint8_t *wo = use_pf_o ? L->ssm_out_pf : L->ssm_out;
    const int      to = use_pf_o ? L->t_ssm_out_pf : L->t_ssm_out;
    v4_linear_batch(q4->rt, &q4->abuf, wo, to, H, gdn_z, n, q4->gdn_out, out_y, H);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_O, q4->gdn_out, gdn_z, n, out_y, H);
}

// ----------------------------------------------------------------------------
// QSA Gated Full Attention + Exact BF16 Indexer (kpool=4, top_k=2048)
// ----------------------------------------------------------------------------
typedef struct {
    const float   *q_all;      // [n, NH, HD]
    const void    *k_cache;    // [tmax, NKV, kv_head_bytes] (FP16 or Q8_0)
    const void    *v_cache;    // [tmax, NKV, kv_head_bytes] (FP16 or Q8_0)
    const int32_t *sel_cells;  // [n, max_sel]
    const int32_t *sel_cnt;    // [n]
    float         *out;        // [n, NH, HD]
    int            NH, NKV, HD, n, max_sel;
    float          scale;
    int            kv_type;    // 0 = FP16, 1 = Q8_0
} Q4SparseAttnCtx;

static void q4_sparse_attn_task(int tid, int nt, void *p) {
    Q4SparseAttnCtx *c = (Q4SparseAttnCtx *)p;
    if (c->max_sel <= 0 || c->n <= 0 || c->NH <= 0 || c->NKV <= 0) return;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, gqa = NH / NKV;
    const int kv_type = c->kv_type;
    const size_t kv_hb = v4_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const int total = c->n * NH;
    float sc_stack[2560] __attribute__((aligned(64)));
    float *sc = (c->max_sel <= 2560) ? sc_stack : (float *)malloc((size_t)c->max_sel * sizeof(float));
    if (!sc) return;
    for (int job = tid; job < total; job += nt) {
        int t = job / NH, h = job % NH, kvh = h / gqa;
        const float *qh = c->q_all + ((size_t)t * (size_t)NH + (size_t)h) * (size_t)HD;
        const int32_t *cells = c->sel_cells + (size_t)t * (size_t)c->max_sel;
        int cnt = c->sel_cnt[t];
        if (cnt > c->max_sel) cnt = c->max_sel;
        float *oh = c->out + ((size_t)t * (size_t)NH + (size_t)h) * (size_t)HD;
        memset(oh, 0, (size_t)HD * sizeof(float));
        if (cnt <= 0) continue;
        float mx = -1e30f;
        if (kv_type == TRIPI_KV_F16) {
            for (int i = 0; i < cnt; i++) {
                const uint16_t *kh = (const uint16_t *)(k_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb);
                float v = v4_dot_f32_f16(qh, kh, HD) * c->scale;
                sc[i] = v;
                if (v > mx) mx = v;
            }
        } else {
            for (int i = 0; i < cnt; i++) {
                const uint8_t *kh = k_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb;
                float v = v4_dot_f32_q8_0(qh, kh, HD) * c->scale;
                sc[i] = v;
                if (v > mx) mx = v;
            }
        }
        float sm = 0.0f;
        for (int i = 0; i < cnt; i++) { sc[i] = expf(sc[i] - mx); sm += sc[i]; }
        float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        if (kv_type == TRIPI_KV_F16) {
            for (int i = 0; i < cnt; i++) {
                const float w = sc[i] * inv;
                if (w < 1e-12f) continue;
                const uint16_t *vh = (const uint16_t *)(v_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb);
                v4_axpy_f32_f16(oh, vh, w, HD);
            }
        } else {
            for (int i = 0; i < cnt; i++) {
                const float w = sc[i] * inv;
                if (w < 1e-12f) continue;
                const uint8_t *vh = v_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb;
                v4_axpy_f32_q8_0(oh, vh, w, HD);
            }
        }
    }
    if (sc != sc_stack) free(sc);
}

typedef struct {
    const Q4SparseAttnCtx      *sac;
    TriPiV4FlashDecodeScratch  *fd;
    float                      *sc_full_all; // [TRIPI_V4_MAX_THREADS, 8, sc_full_cap] heap scratch
    int                         sc_full_cap;
    int                         G;
    int                         splits;
    int                         cnt;
} Q4SparseM1GqaCtx;

static void q4_sparse_attn_m1_gqa_task(int tid, int nt, void *p) {
    const Q4SparseM1GqaCtx *gc = (const Q4SparseM1GqaCtx *)p;
    const Q4SparseAttnCtx *c = gc->sac;
    TriPiV4FlashDecodeScratch *fd = gc->fd;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, gqa = NH / NKV;
    const int G = gc->G, splits = gc->splits, cnt = gc->cnt;
    const int kv_type = c->kv_type;
    const size_t kv_hb = v4_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const int32_t *cells = c->sel_cells;
    const float scale = c->scale;
    const int n_groups = NH / G;
    const int total_jobs = n_groups * splits;
    float scores[8][TRIPI_V4_FD_TILE] __attribute__((aligned(64)));

    for (int job = tid; job < total_jobs; job += nt) {
        const int grp  = job / splits;
        const int sp   = job % splits;
        const int h0   = grp * G;
        const int kvh  = h0 / gqa;
        const int c_lo = (cnt * sp) / splits;
        const int c_hi = (cnt * (sp + 1)) / splits;

        const float *qs[8];
        float *os[8];
        for (int g = 0; g < G; g++) {
            int h = h0 + g;
            qs[g] = c->q_all + (size_t)h * (size_t)HD;
            os[g] = (splits == 1)
                ? (c->out + (size_t)h * (size_t)HD)
                : (fd->o + ((size_t)sp * (size_t)NH + (size_t)h) * (size_t)HD);
            memset(os[g], 0, (size_t)HD * sizeof(float));
        }
        if (c_lo >= c_hi) {
            if (splits > 1) {
                for (int g = 0; g < G; g++) {
                    fd->m[(size_t)sp * (size_t)NH + (size_t)(h0 + g)] = -1e30f;
                    fd->l[(size_t)sp * (size_t)NH + (size_t)(h0 + g)] = 0.0f;
                }
            }
            continue;
        }
        if (splits == 1 && gc->sc_full_all && cnt <= gc->sc_full_cap && tid < TRIPI_V4_MAX_THREADS) {
            const size_t cap = (size_t)gc->sc_full_cap;
            float *sc_full = gc->sc_full_all + (size_t)tid * 8u * cap;
            float mx[8];
            for (int g = 0; g < G; g++) mx[g] = -1e30f;
            for (int i = 0; i < cnt; i++) {
                const uint8_t *kh_raw = k_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb;
                float ds[8];
                if (kv_type == TRIPI_KV_Q8_0) {
                    if (G == 4)      v4_dot4_f32_q8_0(qs[0], qs[1], qs[2], qs[3], kh_raw, HD, ds);
                    else if (G == 2) v4_dot2_f32_q8_0(qs[0], qs[1], kh_raw, HD, ds);
                    else             v4_dot8_f32_q8_0(qs, kh_raw, HD, ds);
                } else {
                    v4_dotG_f32_f16(qs, G, (const uint16_t *)kh_raw, HD, ds);
                }
                for (int g = 0; g < G; g++) {
                    float v = ds[g] * scale;
                    sc_full[(size_t)g * cap + (size_t)i] = v;
                    if (v > mx[g]) mx[g] = v;
                }
            }
            float inv[8];
            for (int g = 0; g < G; g++) {
                float sm = 0.0f;
                float *sg = sc_full + (size_t)g * cap;
                for (int i = 0; i < cnt; i++) {
                    float e = expf(sg[i] - mx[g]);
                    sg[i] = e;
                    sm += e;
                }
                inv[g] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
            }
            for (int i = 0; i < cnt; i++) {
                float ws[8];
                int any_active = 0;
                for (int g = 0; g < G; g++) {
                    ws[g] = sc_full[(size_t)g * cap + (size_t)i] * inv[g];
                    if (ws[g] >= 1e-12f) any_active = 1;
                }
                if (!any_active) continue;
                const uint8_t *vh_raw = v_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb;
                if (kv_type == TRIPI_KV_Q8_0) v4_axpyG_f32_q8_0(os, ws, G, vh_raw, HD);
                else                          v4_axpyG_f32_f16(os, ws, G, (const uint16_t *)vh_raw, HD);
            }
            continue;
        }
        float m_run[8], l_run[8];
        for (int g = 0; g < G; g++) { m_run[g] = -1e30f; l_run[g] = 0.0f; }
        for (int kb = c_lo; kb < c_hi; kb += TRIPI_V4_FD_TILE) {
            const int ke = (kb + TRIPI_V4_FD_TILE < c_hi) ? (kb + TRIPI_V4_FD_TILE) : c_hi;
            const int tlen = ke - kb;
            float tmx[8];
            for (int g = 0; g < G; g++) tmx[g] = -1e30f;
            for (int i = 0; i < tlen; i++) {
                const uint8_t *kh_raw = k_base + (size_t)cells[kb + i] * kv_rb + (size_t)kvh * kv_hb;
                float ds[8];
                if (kv_type == TRIPI_KV_Q8_0) {
                    if (G == 4)      v4_dot4_f32_q8_0(qs[0], qs[1], qs[2], qs[3], kh_raw, HD, ds);
                    else if (G == 2) v4_dot2_f32_q8_0(qs[0], qs[1], kh_raw, HD, ds);
                    else             v4_dot8_f32_q8_0(qs, kh_raw, HD, ds);
                } else {
                    v4_dotG_f32_f16(qs, G, (const uint16_t *)kh_raw, HD, ds);
                }
                for (int g = 0; g < G; g++) {
                    float v = ds[g] * scale;
                    scores[g][i] = v;
                    if (v > tmx[g]) tmx[g] = v;
                }
            }
            for (int g = 0; g < G; g++) {
                const float new_m = (tmx[g] > m_run[g]) ? tmx[g] : m_run[g];
                if (l_run[g] > 0.0f && new_m > m_run[g]) {
                    const float alpha = expf(m_run[g] - new_m);
                    l_run[g] *= alpha;
                    v4_scale_f32_vec(os[g], alpha, HD);
                }
                float tsum = 0.0f;
                for (int i = 0; i < tlen; i++) {
                    float e = expf(scores[g][i] - new_m);
                    scores[g][i] = e;
                    tsum += e;
                }
                m_run[g] = new_m;
                l_run[g] += tsum;
            }
            for (int i2 = 0; i2 < tlen; i2++) {
                float ws[8];
                int any_active = 0;
                for (int g = 0; g < G; g++) {
                    ws[g] = scores[g][i2];
                    if (ws[g] >= 1e-12f) any_active = 1;
                }
                if (!any_active) continue;
                const uint8_t *vh_raw = v_base + (size_t)cells[kb + i2] * kv_rb + (size_t)kvh * kv_hb;
                if (kv_type == TRIPI_KV_Q8_0) v4_axpyG_f32_q8_0(os, ws, G, vh_raw, HD);
                else                          v4_axpyG_f32_f16(os, ws, G, (const uint16_t *)vh_raw, HD);
            }
        }
        if (splits == 1) {
            for (int g = 0; g < G; g++) {
                const float inv = (l_run[g] > 0.0f) ? (1.0f / l_run[g]) : 0.0f;
                v4_scale_f32_vec(os[g], inv, HD);
            }
        } else {
            for (int g = 0; g < G; g++) {
                fd->m[(size_t)sp * (size_t)NH + (size_t)(h0 + g)] = m_run[g];
                fd->l[(size_t)sp * (size_t)NH + (size_t)(h0 + g)] = l_run[g];
            }
        }
    }
}

static inline void q4_run_sparse_attn(TriPiV4Q4 *q4, Q4SparseAttnCtx *sac) {
    const int gqa = (sac->NKV > 0) ? (sac->NH / sac->NKV) : 1;
    if (sac->n == 1 && gqa >= 2 && sac->max_sel > 0 &&
        sac->NH <= TRIPI_V4_FD_MAX_NH && sac->HD <= TRIPI_V4_FD_MAX_HD && (sac->HD & 7) == 0) {
        int cnt = sac->sel_cnt[0];
        if (cnt > sac->max_sel) cnt = sac->max_sel;
        if (cnt > 0) {
            const int nt = q4_active_nt(q4);
            int G = 1, splits = 1;
            if ((gqa % 8) == 0 && cnt >= 512) {
                G = 8;
                int ng = sac->NH / 8;
                splits = (ng < nt) ? ((nt + ng - 1) / ng) : 1;
                if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
            } else if ((gqa % 4) == 0) {
                G = 4;
                int ng = sac->NH / 4;
                if (ng < nt && cnt >= 512) {
                    splits = (nt + ng - 1) / ng;
                    if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
                }
            } else if ((gqa % 2) == 0) {
                G = 2;
                int ng = sac->NH / 2;
                if (ng < nt && cnt >= 512) {
                    splits = (nt + ng - 1) / ng;
                    if (splits > TRIPI_V4_FD_MAX_SPLITS) splits = TRIPI_V4_FD_MAX_SPLITS;
                }
            }
            if (G >= 2 && (sac->NH / G) * splits < nt) {
                if ((gqa % 2) == 0 && (sac->NH / 2) >= nt) { G = 2; splits = 1; }
                else { G = 1; splits = 1; }
            }
            if (G >= 2 && (splits == 1 || cnt >= splits * 128)) {
                if (splits == 1 || tripi_v4_fd_scratch_ensure(&q4->fd, splits, sac->NH, sac->HD) == TRIPI_OK) {
                    Q4SparseM1GqaCtx gc = { sac, &q4->fd, q4->qsa_m1_sc, q4->qsa_m1_sc_cap, G, splits, cnt };
                    if (nt > 1) tripi_v4_parallel(q4->rt, q4_sparse_attn_m1_gqa_task, &gc);
                    else        q4_sparse_attn_m1_gqa_task(0, 1, &gc);
                    if (splits > 1) {
                        tripi_v4_fd_merge_heads(&q4->fd, sac->out, sac->NH, sac->HD, splits);
                    }
                    return;
                }
            }
        }
    }
    tripi_v4_parallel(q4->rt, q4_sparse_attn_task, sac);
}

// Min-heap helper for O(n_pool log K) top-K block selection
static inline void q4_heap_sift_down(float *vals, int32_t *ids, int k, int idx) {
    while (1) {
        int l = 2 * idx + 1, r = l + 1, sm = idx;
        if (l < k && vals[l] < vals[sm]) sm = l;
        if (r < k && vals[r] < vals[sm]) sm = r;
        if (sm == idx) break;
        float tv = vals[idx]; vals[idx] = vals[sm]; vals[sm] = tv;
        int32_t ti = ids[idx]; ids[idx] = ids[sm]; ids[sm] = ti;
        idx = sm;
    }
}

static inline float q4_qsa_block_score(const float *iq, const float *pk, int idx_nh, int idx_hd, float idx_scale) {
    float score = 0.0f;
    int ih = 0;
#if defined(__aarch64__)
    for (; ih + 4 <= idx_nh; ih += 4) {
        const float *q0 = iq + (size_t)(ih + 0) * (size_t)idx_hd;
        const float *q1 = iq + (size_t)(ih + 1) * (size_t)idx_hd;
        const float *q2 = iq + (size_t)(ih + 2) * (size_t)idx_hd;
        const float *q3 = iq + (size_t)(ih + 3) * (size_t)idx_hd;
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 8 <= idx_hd; d += 8) {
            float32x4_t k0 = vld1q_f32(pk + d);
            float32x4_t k1 = vld1q_f32(pk + d + 4);
            a00 = vfmaq_f32(a00, vld1q_f32(q0 + d), k0); a01 = vfmaq_f32(a01, vld1q_f32(q0 + d + 4), k1);
            a10 = vfmaq_f32(a10, vld1q_f32(q1 + d), k0); a11 = vfmaq_f32(a11, vld1q_f32(q1 + d + 4), k1);
            a20 = vfmaq_f32(a20, vld1q_f32(q2 + d), k0); a21 = vfmaq_f32(a21, vld1q_f32(q2 + d + 4), k1);
            a30 = vfmaq_f32(a30, vld1q_f32(q3 + d), k0); a31 = vfmaq_f32(a31, vld1q_f32(q3 + d + 4), k1);
        }
        float d0 = vaddvq_f32(vaddq_f32(a00, a01));
        float d1 = vaddvq_f32(vaddq_f32(a10, a11));
        float d2 = vaddvq_f32(vaddq_f32(a20, a21));
        float d3 = vaddvq_f32(vaddq_f32(a30, a31));
        for (; d < idx_hd; d++) {
            float kv = pk[d];
            d0 += q0[d] * kv; d1 += q1[d] * kv; d2 += q2[d] * kv; d3 += q3[d] * kv;
        }
        if (d0 > 0.0f) score += d0;
        if (d1 > 0.0f) score += d1;
        if (d2 > 0.0f) score += d2;
        if (d3 > 0.0f) score += d3;
    }
    for (; ih < idx_nh; ih++) {
        const float *iqh = iq + (size_t)ih * (size_t)idx_hd;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 8 <= idx_hd; d += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(iqh + d),     vld1q_f32(pk + d));
            a1 = vfmaq_f32(a1, vld1q_f32(iqh + d + 4), vld1q_f32(pk + d + 4));
        }
        float dot = vaddvq_f32(vaddq_f32(a0, a1));
        for (; d < idx_hd; d++) dot += iqh[d] * pk[d];
        if (dot > 0.0f) score += dot;
    }
#else
    for (; ih < idx_nh; ih++) {
        const float *iqh = iq + (size_t)ih * (size_t)idx_hd;
        float dot = 0.0f;
        for (int d = 0; d < idx_hd; d++) dot += iqh[d] * pk[d];
        if (dot > 0.0f) score += dot;
    }
#endif
    return score * idx_scale;
}

typedef struct {
    const float *iq;
    const float *k_pool;
    float       *scores;
    int          n_pool, idx_nh, idx_hd;
    float        idx_scale;
} Q4QsaScoreCtx;

static void q4_qsa_score_task(int tid, int nt, void *p) {
    const Q4QsaScoreCtx *c = (const Q4QsaScoreCtx *)p;
    const int n_pool = c->n_pool, idx_nh = c->idx_nh, idx_hd = c->idx_hd;
    const float idx_scale = c->idx_scale;
    const int b0 = (n_pool * tid) / nt;
    const int b1 = (n_pool * (tid + 1)) / nt;
    for (int b = b0; b < b1; b++) {
        const float *pk = c->k_pool + (size_t)b * (size_t)idx_hd;
        if (b + 4 < b1) __builtin_prefetch(pk + (size_t)4 * (size_t)idx_hd, 0, 1);
        c->scores[b] = q4_qsa_block_score(c->iq, pk, idx_nh, idx_hd, idx_scale);
    }
}

typedef struct {
    const TriPiV4Q4Layer *L;
    const float          *rope_cos;
    const float          *rope_sin;
    float                *iq_base;
    const float          *k_pool;
    int32_t              *sel_cells;
    int32_t              *sel_cnt;
    float                *h_vals_all;
    int32_t              *h_ids_all;
    int                   n, pos0, kpool, max_pools, max_sel, idx_nh, idx_hd, rope_dim;
    float                 eps, idx_scale;
} Q4QsaSelectBatchCtx;

static void q4_qsa_select_batch_task(int tid, int nt, void *p) {
    Q4QsaSelectBatchCtx *c = (Q4QsaSelectBatchCtx *)p;
    const int kpool = c->kpool, max_pools = c->max_pools, max_sel = c->max_sel;
    const int idx_nh = c->idx_nh, idx_hd = c->idx_hd;
    float   *h_vals = c->h_vals_all + (size_t)tid * (size_t)max_pools;
    int32_t *h_ids  = c->h_ids_all  + (size_t)tid * (size_t)max_pools;
    for (int t = tid; t < c->n; t += nt) {
        const int p_pos = c->pos0 + t;
        const int n_vis = p_pos + 1;
        const int n_pool = n_vis / kpool;
        int32_t *out_c = c->sel_cells + (size_t)t * (size_t)max_sel;
        if (n_pool <= max_pools) {
            for (int i = 0; i < n_vis; i++) out_c[i] = i;
            c->sel_cnt[t] = n_vis;
            continue;
        }
        float *iq = c->iq_base + (size_t)t * (size_t)(idx_nh * idx_hd);
        for (int ih = 0; ih < idx_nh; ih++) {
            v4_rmsnorm(iq + (size_t)ih * (size_t)idx_hd, c->L->idx_q_norm, idx_hd, c->eps,
                       iq + (size_t)ih * (size_t)idx_hd);
        }
        v4_rope_apply_partial(iq, idx_nh, idx_hd, c->rope_dim, p_pos, 1, c->rope_cos, c->rope_sin);
        int hsz = 0;
        for (int b = 0; b < n_pool; b++) {
            const float *pk = c->k_pool + (size_t)b * (size_t)idx_hd;
            if (b + 4 < n_pool) __builtin_prefetch(pk + (size_t)4 * (size_t)idx_hd, 0, 1);
            float score = q4_qsa_block_score(iq, pk, idx_nh, idx_hd, c->idx_scale);
            if (hsz < max_pools) {
                h_vals[hsz] = score; h_ids[hsz] = b; hsz++;
                if (hsz == max_pools) {
                    for (int k = max_pools / 2 - 1; k >= 0; k--) q4_heap_sift_down(h_vals, h_ids, max_pools, k);
                }
            } else if (score > h_vals[0]) {
                h_vals[0] = score; h_ids[0] = b;
                q4_heap_sift_down(h_vals, h_ids, max_pools, 0);
            }
        }
        int cnt = 0;
        for (int k = 0; k < max_pools; k++) {
            const int b0 = h_ids[k] * kpool;
            for (int m = 0; m < kpool; m++) out_c[cnt++] = b0 + m;
        }
        for (int c_i = n_pool * kpool; c_i < n_vis; c_i++) out_c[cnt++] = c_i;
        c->sel_cnt[t] = cnt;
    }
}

static void q4_qsa_select_cells(
    TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, float *iq_base, const float *k_pool,
    int n, int pos0, int kpool, int max_pools, int max_sel,
    int32_t *sel_cells, int32_t *sel_cnt
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int idx_nh = s->idx_nh, idx_hd = s->idx_hd;
    const float idx_scale = 1.0f / sqrtf((float)idx_hd);
    const int nt = q4_active_nt(q4);

    if (n >= 2 && nt > 1 && q4->qsa_h_vals && q4->qsa_h_ids && max_pools <= q4->qsa_max_pools) {
        Q4QsaSelectBatchCtx bc = {
            L, q4->rope_cos, q4->rope_sin, iq_base, k_pool, sel_cells, sel_cnt, q4->qsa_h_vals, q4->qsa_h_ids,
            n, pos0, kpool, max_pools, max_sel, idx_nh, idx_hd, s->rope_dim, s->eps, idx_scale
        };
        tripi_v4_parallel(q4->rt, q4_qsa_select_batch_task, &bc);
        return;
    }

    const int use_scratch_h = (q4->qsa_h_vals && q4->qsa_h_ids && max_pools <= q4->qsa_max_pools);
    float   *h_vals = use_scratch_h ? q4->qsa_h_vals : (float   *)malloc((size_t)(max_pools > 0 ? max_pools : 1) * sizeof(float));
    int32_t *h_ids  = use_scratch_h ? q4->qsa_h_ids  : (int32_t *)malloc((size_t)(max_pools > 0 ? max_pools : 1) * sizeof(int32_t));
    if (!h_vals || !h_ids) {
        if (!use_scratch_h) { free(h_vals); free(h_ids); }
        for (int t = 0; t < n; t++) sel_cnt[t] = 0;
        q4->last_io_error = -ENOMEM;
        return;
    }

    for (int t = 0; t < n; t++) {
        const int p = pos0 + t;
        const int n_vis = p + 1;
        const int n_pool = n_vis / kpool;
        int32_t *out_c = sel_cells + (size_t)t * (size_t)max_sel;
        if (n_pool <= max_pools) {
            for (int i = 0; i < n_vis; i++) out_c[i] = i;
            sel_cnt[t] = n_vis;
            continue;
        }
        float *iq = iq_base + (size_t)t * (size_t)(idx_nh * idx_hd);
        for (int ih = 0; ih < idx_nh; ih++) {
            v4_rmsnorm(iq + (size_t)ih * (size_t)idx_hd, L->idx_q_norm, idx_hd, s->eps,
                       iq + (size_t)ih * (size_t)idx_hd);
        }
        v4_rope_apply_partial(iq, idx_nh, idx_hd, s->rope_dim, p, 1, q4->rope_cos, q4->rope_sin);

        int hsz = 0;
        if (n_pool >= 512 && nt > 1 && q4->qsa_scores && n_pool <= q4->qsa_scores_cap) {
            Q4QsaScoreCtx sc = { iq, k_pool, q4->qsa_scores, n_pool, idx_nh, idx_hd, idx_scale };
            tripi_v4_parallel(q4->rt, q4_qsa_score_task, &sc);
            for (int b = 0; b < n_pool; b++) {
                float score = q4->qsa_scores[b];
                if (hsz < max_pools) {
                    h_vals[hsz] = score; h_ids[hsz] = b; hsz++;
                    if (hsz == max_pools) {
                        for (int k = max_pools / 2 - 1; k >= 0; k--) q4_heap_sift_down(h_vals, h_ids, max_pools, k);
                    }
                } else if (score > h_vals[0]) {
                    h_vals[0] = score; h_ids[0] = b;
                    q4_heap_sift_down(h_vals, h_ids, max_pools, 0);
                }
            }
        } else {
            for (int b = 0; b < n_pool; b++) {
                const float *pk = k_pool + (size_t)b * (size_t)idx_hd;
                float score = q4_qsa_block_score(iq, pk, idx_nh, idx_hd, idx_scale);
                if (hsz < max_pools) {
                    h_vals[hsz] = score; h_ids[hsz] = b; hsz++;
                    if (hsz == max_pools) {
                        for (int k = max_pools / 2 - 1; k >= 0; k--) q4_heap_sift_down(h_vals, h_ids, max_pools, k);
                    }
                } else if (score > h_vals[0]) {
                    h_vals[0] = score; h_ids[0] = b;
                    q4_heap_sift_down(h_vals, h_ids, max_pools, 0);
                }
            }
        }
        int cnt = 0;
        for (int k = 0; k < max_pools; k++) {
            const int b0 = h_ids[k] * kpool;
            for (int m = 0; m < kpool; m++) out_c[cnt++] = b0 + m;
        }
        for (int c_i = n_pool * kpool; c_i < n_vis; c_i++) out_c[cnt++] = c_i;
        sel_cnt[t] = cnt;
    }

    if (!use_scratch_h) { free(h_vals); free(h_ids); }
}

typedef struct {
    TriPiV4Q4            *q4;
    const TriPiV4Q4Layer *L;
    int                   layer, n, pos0, NH, NKV, HD, rope_dim;
    float                 eps;
} Q4QsaPrepCtx;

static void q4_qsa_prep_task(int tid, int nt, void *p) {
    Q4QsaPrepCtx *c = (Q4QsaPrepCtx *)p;
    TriPiV4Q4 *q4 = c->q4;
    const TriPiV4Q4Layer *L = c->L;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    for (int t = t0; t < t1; t++) {
        const float *qg = q4->qg_buf + (size_t)t * (size_t)(2 * q_dim);
        float *qt = q4->q_buf     + (size_t)t * (size_t)q_dim;
        float *gt = q4->attn_gate + (size_t)t * (size_t)q_dim;
        float *kt = q4->k_buf     + (size_t)t * (size_t)kv_dim;
        float *vt = q4->v_buf     + (size_t)t * (size_t)kv_dim;
        for (int h = 0; h < NH; h++) {
            memcpy(qt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD),      (size_t)HD * sizeof(float));
            memcpy(gt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD) + HD, (size_t)HD * sizeof(float));
            v4_rmsnorm(qt + (size_t)h * (size_t)HD, L->q_norm, HD, c->eps, qt + (size_t)h * (size_t)HD);
        }
        for (int h = 0; h < NKV; h++) {
            v4_rmsnorm(kt + (size_t)h * (size_t)HD, L->k_norm, HD, c->eps, kt + (size_t)h * (size_t)HD);
        }
        v4_rope_apply_partial(qt, NH,  HD, c->rope_dim, c->pos0 + t, 1, q4->rope_cos, q4->rope_sin);
        v4_rope_apply_partial(kt, NKV, HD, c->rope_dim, c->pos0 + t, 1, q4->rope_cos, q4->rope_sin);
        v4_kv_store_row(q4->k_cache[c->layer], q4->v_cache[c->layer], c->pos0 + t, kt, vt, NKV, HD, q4->kv_type);
    }
}

typedef struct {
    float       *attn_buf;
    const float *attn_gate;
    int          tot;
} Q4QsaOutGateCtx;

static void q4_qsa_outgate_task(int tid, int nt, void *p) {
    Q4QsaOutGateCtx *c = (Q4QsaOutGateCtx *)p;
    const int nq = c->tot / 4;
    const int i0 = ((nq * tid) / nt) * 4;
    const int i1 = (tid == nt - 1) ? c->tot : (((nq * (tid + 1)) / nt) * 4);
    int i = i0;
#if defined(__aarch64__)
    for (; i + 4 <= i1; i += 4) {
        float32x4_t g = vld1q_f32(c->attn_gate + i);
        vst1q_f32(c->attn_buf + i, vmulq_f32(vld1q_f32(c->attn_buf + i), tripi_sigmoid_f32x4(g)));
    }
#endif
    for (; i < i1; i++) c->attn_buf[i] *= tripi_sigmoid_f32(c->attn_gate[i]);
}

static inline void q4_qsa_pool_update(
    const TriPiV4Q4 *q4, const TriPiV4Q4Layer *L,
    float *idx_raw, float *idx_pool, const float *idx_k_buf,
    int n, int pos0, int off, int idx_hd, int kpool
) {
    float mean_k_stk[256] __attribute__((aligned(64)));
    float *mean_k = (idx_hd <= 256) ? mean_k_stk : (float *)v4_aligned_alloc((size_t)idx_hd * sizeof(float));
    if (!mean_k) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    const float inv_kp = 1.0f / (float)kpool;
    for (int t = 0; t < n; t++) {
        const int p = pos0 + t;
        memcpy(idx_raw + (size_t)(p & Q4_IDX_RAW_MASK) * (size_t)idx_hd,
               idx_k_buf + (size_t)(off + t) * (size_t)idx_hd,
               (size_t)idx_hd * sizeof(float));
        if ((p + 1) % kpool == 0) {
            const int blk = p / kpool;
            const int p0 = blk * kpool;
            memset(mean_k, 0, (size_t)idx_hd * sizeof(float));
            for (int m = 0; m < kpool; m++) {
                const float *rm = idx_raw + (size_t)((p0 + m) & Q4_IDX_RAW_MASK) * (size_t)idx_hd;
                int d = 0;
#if defined(__aarch64__)
                for (; d + 4 <= idx_hd; d += 4) {
                    vst1q_f32(mean_k + d, vaddq_f32(vld1q_f32(mean_k + d), vld1q_f32(rm + d)));
                }
#endif
                for (; d < idx_hd; d++) mean_k[d] += rm[d];
            }
            for (int d = 0; d < idx_hd; d++) mean_k[d] *= inv_kp;
            float *dst = idx_pool + (size_t)blk * (size_t)idx_hd;
            v4_rmsnorm(mean_k, L->idx_k_norm, idx_hd, s->eps, dst);
            // Rotate pooled block key to its FIRST member's position p0 = kpool * blk!
            v4_rope_apply_partial(dst, 1, idx_hd, s->rope_dim, p0, 1, q4->rope_cos, q4->rope_sin);
        }
    }
    if (mean_k != mean_k_stk) free(mean_k);
}

static void q4_run_qsa_kv_only(
    TriPiV4Q4 *q4, int l, const TriPiV4Q4Layer *L, const float *h_in, int n, int pos0
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int H = s->H, NKV = s->NKV, HD = s->HD;
    const int kv_dim = NKV * HD;
    const int idx_hd = s->idx_hd, kpool = L->qsa_kpool;

    // 1. Update QSA indexer raw keys & completed kpool-token pooled keys
    if (kpool > 0 && idx_hd > 0 && L->idx_k_w && q4->idx_k_raw[l]) {
        v4_linear_batch(q4->rt, &q4->abuf, L->idx_k_w, L->t_idx_k, idx_hd, H, n, h_in, q4->idx_k_buf, idx_hd);
        q4_qsa_pool_update(q4, L, q4->idx_k_raw[l], q4->idx_k_pool[l], q4->idx_k_buf, n, pos0, 0, idx_hd, kpool);
    }

    // 2. K/V projections ONLY
    const uint8_t *wk = q4_use_pf(n, L->wk_pf, L->tk_pf) ? L->wk_pf : L->wk;
    const int      tk = q4_use_pf(n, L->wk_pf, L->tk_pf) ? L->tk_pf : L->tk;
    const uint8_t *wv = q4_use_pf(n, L->wv_pf, L->tv_pf) ? L->wv_pf : L->wv;
    const int      tv = q4_use_pf(n, L->wv_pf, L->tv_pf) ? L->tv_pf : L->tv;
    v4_linear_batch(q4->rt, &q4->abuf, wk, tk, kv_dim, H, n, h_in, q4->k_buf, kv_dim);
    v4_linear_batch(q4->rt, &q4->abuf, wv, tv, kv_dim, H, n, h_in, q4->v_buf, kv_dim);
    for (int t = 0; t < n; t++) {
        float *kt = q4->k_buf + (size_t)t * (size_t)kv_dim;
        float *vt = q4->v_buf + (size_t)t * (size_t)kv_dim;
        for (int h = 0; h < NKV; h++) {
            v4_rmsnorm(kt + (size_t)h * (size_t)HD, L->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
        }
        v4_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + t, 1, q4->rope_cos, q4->rope_sin);
        v4_kv_store_row(q4->k_cache[l], q4->v_cache[l], pos0 + t, kt, vt, NKV, HD, q4->kv_type);
    }
}

static void q4_run_qsa_layer(
    TriPiV4Q4 *q4, int l, const TriPiV4Q4Layer *L, const float *h_in, int n, int pos0, float *out_y
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int idx_nh = s->idx_nh, idx_hd = s->idx_hd, kpool = L->qsa_kpool;
    const int nt = q4_active_nt(q4);

    // 1. Update QSA indexer raw keys & newly completed kpool-token pooled keys
    const int need_sparse = (kpool > 0 && idx_hd > 0 && idx_nh > 0 && s->idx_top_k >= kpool &&
                             L->idx_k_w && L->idx_q_w && (pos0 + n) > (s->idx_top_k + kpool - 1));
    if (kpool > 0 && idx_hd > 0 && L->idx_k_w && q4->idx_k_raw[l]) {
        v4_linear_batch(q4->rt, &q4->abuf, L->idx_k_w, L->t_idx_k, idx_hd, H, n, h_in, q4->idx_k_buf, idx_hd);
        q4_qsa_pool_update(q4, L, q4->idx_k_raw[l], q4->idx_k_pool[l], q4->idx_k_buf, n, pos0, 0, idx_hd, kpool);
    }

    // 2. Main Gated GQA Q/K/V projections
    const uint8_t *wq = q4_use_pf(n, L->wq_pf, L->tq_pf) ? L->wq_pf : L->wq;
    const int      tq = q4_use_pf(n, L->wq_pf, L->tq_pf) ? L->tq_pf : L->tq;
    const uint8_t *wk = q4_use_pf(n, L->wk_pf, L->tk_pf) ? L->wk_pf : L->wk;
    const int      tk = q4_use_pf(n, L->wk_pf, L->tk_pf) ? L->tk_pf : L->tk;
    const uint8_t *wv = q4_use_pf(n, L->wv_pf, L->tv_pf) ? L->wv_pf : L->wv;
    const int      tv = q4_use_pf(n, L->wv_pf, L->tv_pf) ? L->tv_pf : L->tv;
    const uint8_t *wo = q4_use_pf(n, L->wo_pf, L->to_pf) ? L->wo_pf : L->wo;
    const int      to = q4_use_pf(n, L->wo_pf, L->to_pf) ? L->to_pf : L->to;

    v4_linear_batch(q4->rt, &q4->abuf, wq, tq, 2 * q_dim, H, n, h_in, q4->qg_buf, 2 * q_dim);
    v4_linear_batch(q4->rt, &q4->abuf, wk, tk, kv_dim,    H, n, h_in, q4->k_buf,  kv_dim);
    v4_linear_batch(q4->rt, &q4->abuf, wv, tv, kv_dim,    H, n, h_in, q4->v_buf,  kv_dim);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_Q, h_in, H, n, q4->qg_buf, 2 * q_dim);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_K, h_in, H, n, q4->k_buf,  kv_dim);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_V, h_in, H, n, q4->v_buf,  kv_dim);

    {
        Q4QsaPrepCtx pc = { q4, L, l, n, pos0, NH, NKV, HD, s->rope_dim, s->eps };
        if (n >= 4 && nt > 1) tripi_v4_parallel(q4->rt, q4_qsa_prep_task, &pc);
        else                  q4_qsa_prep_task(0, 1, &pc);
    }

    // 3. Attention: exact dense path when visible <= top_k + kpool - 1, sparse indexer selection otherwise
    if (!need_sparse) {
        TriPiV4AttnParams ap;
        memset(&ap, 0, sizeof(ap));
        ap.q_all     = q4->q_buf;
        ap.k_cache   = q4->k_cache[l];
        ap.v_cache   = q4->v_cache[l];
        ap.out_all   = q4->attn_buf;
        ap.NH        = NH;
        ap.NKV       = NKV;
        ap.HD        = HD;
        ap.M         = n;
        ap.pos0      = pos0;
        ap.scale     = 1.0f / sqrtf((float)HD);
        ap.kv_type   = q4->kv_type;
        ap.v_kv_type = q4->kv_type;
        tripi_v4_attn_exec(q4->rt, &q4->fd, &ap);
    } else {
        v4_linear_batch(q4->rt, &q4->abuf, L->idx_q_w, L->t_idx_q, idx_nh * idx_hd, H, n, h_in, q4->idx_q_buf, idx_nh * idx_hd);
        const int max_pools = s->idx_top_k / kpool;
        const int max_sel   = s->idx_top_k + kpool;
        const int use_scratch_sel = (q4->qsa_sel_cells && q4->qsa_sel_cnt && n <= q4->max_pf && max_sel <= q4->qsa_max_sel);
        int32_t *sel_cells = use_scratch_sel ? q4->qsa_sel_cells : (int32_t *)malloc((size_t)n * (size_t)max_sel * sizeof(int32_t));
        int32_t *sel_cnt   = use_scratch_sel ? q4->qsa_sel_cnt   : (int32_t *)malloc((size_t)n * sizeof(int32_t));
        if (!sel_cells || !sel_cnt) {
            if (!use_scratch_sel) { free(sel_cells); free(sel_cnt); }
            q4->last_io_error = -ENOMEM;
            return;
        }

        q4_qsa_select_cells(q4, L, q4->idx_q_buf, q4->idx_k_pool[l], n, pos0, kpool, max_pools, max_sel, sel_cells, sel_cnt);

        Q4SparseAttnCtx sac = {
            q4->q_buf, q4->k_cache[l], q4->v_cache[l], sel_cells, sel_cnt, q4->attn_buf,
            NH, NKV, HD, n, max_sel, 1.0f / sqrtf((float)HD), q4->kv_type
        };
        q4_run_sparse_attn(q4, &sac);
        if (!use_scratch_sel) { free(sel_cells); free(sel_cnt); }
    }

    // 4. Parallel sigmoid output gate + Wo projection
    {
        Q4QsaOutGateCtx ogc = { q4->attn_buf, q4->attn_gate, n * q_dim };
        if (n >= 4 && nt > 1) tripi_v4_parallel(q4->rt, q4_qsa_outgate_task, &ogc);
        else                  q4_qsa_outgate_task(0, 1, &ogc);
    }
    v4_linear_batch(q4->rt, &q4->abuf, wo, to, H, q_dim, n, q4->attn_buf, out_y, H);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_O, q4->attn_buf, q_dim, n, out_y, H);
}

// ----------------------------------------------------------------------------
// 256E MoE Router (Parallel GEMM + Softmax/TopK/Watch Your Norms Eq. 3 & 4)
// ----------------------------------------------------------------------------
typedef struct {
    const float *logits_all;
    int32_t     *top_ids;
    float       *top_wts;
    int          n, NE, K_TRAIN, TOPK, wyn_mode;
    float        global_alpha;
} Q4RoutePostCtx;

static void q4_route_post_task(int tid, int nt, void *p) {
    Q4RoutePostCtx *c = (Q4RoutePostCtx *)p;
    const int NE = c->NE, K_TRAIN = c->K_TRAIN, TOPK = c->TOPK;
    const int need_k = (c->wyn_mode == 1 && K_TRAIN > TOPK) ? K_TRAIN : TOPK;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    float probs[512];
    for (int t = t0; t < t1; t++) {
        const float *logits = c->logits_all + (size_t)t * (size_t)NE;
        float mx = -1e30f;
        for (int e = 0; e < NE; e++) if (logits[e] > mx) mx = logits[e];
        float sm = 0.0f;
        for (int e = 0; e < NE; e++) { probs[e] = expf(logits[e] - mx); sm += probs[e]; }
        float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        for (int e = 0; e < NE; e++) probs[e] *= inv;

        int32_t idx_k[64];
        float   val_k[64];
        for (int k = 0; k < need_k; k++) { idx_k[k] = -1; val_k[k] = -1e30f; }
        for (int e = 0; e < NE; e++) {
            float v = probs[e];
            if (v > val_k[need_k - 1]) {
                int pos = need_k - 1;
                while (pos > 0 && v > val_k[pos - 1]) {
                    val_k[pos] = val_k[pos - 1];
                    idx_k[pos] = idx_k[pos - 1];
                    pos--;
                }
                val_k[pos] = v;
                idx_k[pos] = e;
            }
        }
        float s_act = 0.0f;
        for (int k = 0; k < TOPK; k++) s_act += val_k[k];
        float mult = 1.0f / (s_act > 0.0f ? s_act : 1.0f);
        if (c->wyn_mode == 1 && TOPK != K_TRAIN) {
            float s_tr = 0.0f, sq_tr = 0.0f, sq_act = 0.0f;
            for (int k = 0; k < K_TRAIN; k++) { s_tr += val_k[k]; sq_tr += val_k[k] * val_k[k]; }
            for (int k = 0; k < TOPK; k++)    { sq_act += val_k[k] * val_k[k]; }
            float n_tr  = sq_tr  / (s_tr  * s_tr  + 1e-12f);
            float n_act = sq_act / (s_act * s_act + 1e-12f);
            float alpha = sqrtf(n_tr / (n_act + 1e-12f));
            mult *= alpha;
        } else if (c->wyn_mode == 2 && c->global_alpha > 0.0f) {
            mult *= c->global_alpha;
        }
        int32_t *ti = c->top_ids + (size_t)t * (size_t)TOPK;
        float   *tw = c->top_wts + (size_t)t * (size_t)TOPK;
        for (int k = 0; k < TOPK; k++) { ti[k] = idx_k[k]; tw[k] = val_k[k] * mult; }
    }
}

static void q4_route_tokens(
    TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, const float *h_in, int n, int32_t *top_ids, float *top_wts
) {
    const int H = q4->spec.H, NE = q4->spec.NE, K_TRAIN = q4->spec.TOPK, TOPK = q4_active_topk(q4);
    const int n_all = q4->spec.nl + (q4->spec.has_mtp ? 1 : 0);
    const int li = (int)(L - q4->layers);
    const uint16_t *w_bf16 = (q4->router_bf16 && li >= 0 && li < n_all) ? q4->router_bf16[li] : NULL;
    if (w_bf16) {
        v4_linear_batch(q4->rt, &q4->abuf, (const uint8_t *)w_bf16, TRIPI_GGML_BF16, NE, H, n, h_in, q4->router_logits, NE);
    } else {
        v4_linear_batch(q4->rt, &q4->abuf, (const uint8_t *)L->router_w, TRIPI_GGML_F32, NE, H, n, h_in, q4->router_logits, NE);
    }
    Q4RoutePostCtx rc = { q4->router_logits, top_ids, top_wts, n, NE, K_TRAIN, TOPK, q4->wyn_mode, q4->global_alpha };
    if (n >= 4 && q4_active_nt(q4) > 1) tripi_v4_parallel(q4->rt, q4_route_post_task, &rc);
    else                                q4_route_post_task(0, 1, &rc);
}

static inline void q4_dot_4rows_dispatch(
    const uint8_t *w, int fmt, size_t rb, int K,
    const float *x_f32, const TriPiQ8KBlock *q8k, const TriPiQ80Block *q80, float out4[4]
) {
    v4_dot_4rows_quant(w, w + rb, w + 2 * rb, w + 3 * rb, fmt, K, x_f32, q8k, q80, out4);
}

static inline void q4_usmmla_2rows_dispatch_m16(
    const uint8_t *w0, const uint8_t *w1, int fmt, int K, int mc,
    const int8_t *xq, const float *xs, const float *xm, float o0[16], float o1[16]
) {
    if (fmt == TRIPI_GGML_Q4_K) v4_q4k_usmmla_2rows_m16(w0, w1, K, mc, xq, xs, xm, o0, o1);
    else                        v4_q5k_usmmla_2rows_m16(w0, w1, K, mc, xq, xs, xm, o0, o1);
}

typedef struct {
    const float   *slot_out;
    const int32_t *rank_to_slot;
    float         *out_accum;
    int            n_tok, H, topk;
} Q4MoeSlotReduceCtx;

static void q4_moe_slot_reduce_task(int tid, int nt, void *p) {
    const Q4MoeSlotReduceCtx *c = (const Q4MoeSlotReduceCtx *)p;
    const int H = c->H, topk = c->topk;
    const int n16 = H / 16;
    int h0, h1;
    if (n16 >= nt) {
        h0 = ((n16 * tid) / nt) * 16;
        h1 = (tid == nt - 1) ? H : (((n16 * (tid + 1)) / nt) * 16);
    } else {
        const int n4 = H / 4;
        h0 = ((n4 * tid) / nt) * 4;
        h1 = (tid == nt - 1) ? H : (((n4 * (tid + 1)) / nt) * 4);
    }
    if (h0 >= h1) return;
    for (int t = 0; t < c->n_tok; t++) {
        const int32_t *r2s = c->rank_to_slot + (size_t)t * (size_t)topk;
        float *dst = c->out_accum + (size_t)t * (size_t)H;
        int h = h0;
#if defined(__aarch64__)
        for (; h + 4 <= h1; h += 4) {
            float32x4_t acc = vld1q_f32(dst + h);
            for (int k = 0; k < topk; k++) {
                const int ps = r2s[k];
                if (ps >= 0) acc = vaddq_f32(acc, vld1q_f32(c->slot_out + (size_t)ps * (size_t)H + h));
            }
            vst1q_f32(dst + h, acc);
        }
#endif
        for (; h < h1; h++) {
            float acc = dst[h];
            for (int k = 0; k < topk; k++) {
                const int ps = r2s[k];
                if (ps >= 0) acc += c->slot_out[(size_t)ps * (size_t)H + h];
            }
            dst[h] = acc;
        }
    }
}

typedef struct {
    TriPiV4Q4             *q4;
    const TriPiV4Q4Layer  *L;
    const float           *h_in;
    const int32_t         *top_ids;
    const float           *top_wts;
    const TriPiExpertView *views;
    const int             *active_ks;
    int                    n_active;
    int                    n_exp, phase, hit_filter;
    float                 *mid_f32;
    TriPiQ8KBlock         *mid_q8k;
    TriPiQ80Block         *mid_q80;
    _Atomic int            next_job;
} Q4MoeM1Ctx;

static void q4_moe_m1_task(int tid, int nt, void *p) {
    Q4MoeM1Ctx *c = (Q4MoeM1Ctx *)p;
    TriPiV4Q4 *q4 = c->q4;
    const TriPiV4Q4Layer *L = c->L;
    const int H = q4->spec.H, FF = q4->spec.FF;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);
    const int use_active = (c->hit_filter == 3 && c->active_ks != NULL);
    const int n_exps = use_active ? c->n_active : c->n_exp;
    const int target_chunks = (n_exps <= 1) ? 8 : ((n_exps == 2) ? 6 : 4);
    const int nb_ff = (FF + 255) / 256, nb32_ff = (FF + 31) / 32;
    (void)tid; (void)nt;
    if (n_exps <= 0) return;

    if (c->phase == 0) {
        const int down_f32 = q4_fmt_uses_f32(L->tdown);
        const int down_q80 = q4_fmt_uses_q80(L->tdown, FF);
        const int qblk = down_q80 ? 32 : 256;
        const int can_fuse = (!down_f32) && (FF >= qblk) && ((FF % qblk) == 0);
        int n_chunks = can_fuse ? ((FF / qblk < target_chunks) ? (FF / qblk) : target_chunks) : target_chunks;
        if (n_chunks < 1) n_chunks = 1;
        const int nq_ff = FF / 4, total = n_exps * n_chunks;
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total) break;
            int idx = job / n_chunks, h = job % n_chunks;
            int k = use_active ? c->active_ks[idx] : idx;
            int e = c->top_ids[k];
            if (!use_active && c->views && c->hit_filter != 0) {
                int is_hit = c->views[k].was_hit ? 1 : 0;
                if ((c->hit_filter == 1 && !is_hit) || (c->hit_filter == 2 && is_hit)) continue;
            }
            int r0, r1;
            if (can_fuse) {
                int nb_tot = FF / qblk;
                r0 = ((nb_tot * h) / n_chunks) * qblk;
                r1 = ((nb_tot * (h + 1)) / n_chunks) * qblk;
            } else {
                r0 = (nq_ff * h / n_chunks) * 4;
                r1 = (h == n_chunks - 1) ? FF : ((nq_ff * (h + 1) / n_chunks) * 4);
            }
            const uint8_t *wg = c->views ? c->views[k].gate : (L->wgate_exps + (size_t)e * (size_t)L->gate_stride);
            const uint8_t *wu = c->views ? c->views[k].up   : (L->wup_exps   + (size_t)e * (size_t)L->up_stride);
            float *mid = c->mid_f32 + (size_t)k * (size_t)FF;
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                float g4[4], u4[4];
                q4_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, c->h_in, q4->abuf.q8k, q4->abuf.q80[0], g4);
                q4_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, c->h_in, q4->abuf.q8k, q4->abuf.q80[0], u4);
#if defined(__aarch64__)
                float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                vst1q_f32(mid + r, vmulq_f32(tripi_silu_f32x4(vg), vu));
#else
                for (int j = 0; j < 4; j++) mid[r + j] = tripi_silu_f32(g4[j]) * u4[j];
#endif
            }
            for (; r < r1; r++) {
                float gv = v4_dot_1row_quant(wg + (size_t)r * rb_g, L->tgate, H, c->h_in, q4->abuf.q8k, q4->abuf.q80[0]);
                float uv = v4_dot_1row_quant(wu + (size_t)r * rb_u, L->tup,   H, c->h_in, q4->abuf.q8k, q4->abuf.q80[0]);
                mid[r] = tripi_silu_f32(gv) * uv;
            }
            if (can_fuse && r1 > r0) {
                if (down_q80) tripi_quant_row_q8_0(mid + r0, r1 - r0, c->mid_q80 + (size_t)k * (size_t)nb32_ff + (size_t)(r0 / 32));
                else          tripi_quant_row_q8_k(mid + r0, r1 - r0, c->mid_q8k + (size_t)k * (size_t)nb_ff   + (size_t)(r0 / 256));
            }
        }
    } else {
        // Deterministic disjoint per-expert reduction into q4->thr_acc[k * H]
        const int nq_h = H / 4;
        int n_chunks = (nq_h < target_chunks) ? nq_h : target_chunks;
        if (n_chunks < 1) n_chunks = 1;
        const int total = n_exps * n_chunks;
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total) break;
            int idx = job / n_chunks, h = job % n_chunks;
            int k = use_active ? c->active_ks[idx] : idx;
            int e = c->top_ids[k];
            if (!use_active && c->views && c->hit_filter != 0) {
                int is_hit = c->views[k].was_hit ? 1 : 0;
                if ((c->hit_filter == 1 && !is_hit) || (c->hit_filter == 2 && is_hit)) continue;
            }
            float wt = c->top_wts[k];
            int r0 = (nq_h * h / n_chunks) * 4;
            int r1 = (h == n_chunks - 1) ? H : ((nq_h * (h + 1) / n_chunks) * 4);
            const uint8_t *wd = c->views ? c->views[k].down : (L->wdown_exps + (size_t)e * (size_t)L->down_stride);
            const float         *mf  = c->mid_f32 + (size_t)k * (size_t)FF;
            const TriPiQ8KBlock *mq  = c->mid_q8k + (size_t)k * (size_t)nb_ff;
            const TriPiQ80Block *mq0 = c->mid_q80 + (size_t)k * (size_t)nb32_ff;
            float *dst = q4->thr_acc + (size_t)k * (size_t)H;
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                float d4[4];
                q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mf, mq, mq0, d4);
                dst[r + 0] = wt * d4[0]; dst[r + 1] = wt * d4[1];
                dst[r + 2] = wt * d4[2]; dst[r + 3] = wt * d4[3];
            }
            for (; r < r1; r++) {
                dst[r] = wt * v4_dot_1row_quant(wd + (size_t)r * rb_d, L->tdown, FF, mf, mq, mq0);
            }
        }
    }
}

typedef struct {
    TriPiV4Q4   *q4;
    const float *h_in;
    int          n, H, need_q8k, need_q80;
} Q4MoePreqCtx;

static void q4_moe_preq_task(int tid, int nt, void *p) {
    Q4MoePreqCtx *c = (Q4MoePreqCtx *)p;
    const int nb_H = (c->H + 255) / 256, nb32_H = (c->H + 31) / 32;
    for (int t = tid; t < c->n; t += nt) {
        const float *xt = c->h_in + (size_t)t * (size_t)c->H;
        if (c->need_q8k) tripi_quant_row_q8_k(xt, c->H, c->q4->moe_x_q8k + (size_t)t * (size_t)nb_H);
        if (c->need_q80) tripi_quant_row_q8_0(xt, c->H, c->q4->moe_x_q80 + (size_t)t * (size_t)nb32_H);
    }
}

typedef struct {
    TriPiV4Q4             *q4;
    const TriPiV4Q4Layer  *L;
    const int32_t         *exp_off;
    const int32_t         *exp_tok;
    const float           *exp_wt;
    const int32_t         *act_exps;
    const TriPiExpertView *views_by_e;
    int                    n_act, exp_lo, exp_hi, n_tok;
    const float           *m_in;
    float                 *thr_out;
    float                 *slot_out;
    _Atomic int            next_e;
    int                    det_static;
} Q4MoeBatchCtx;

static void q4_moe_batch_task(int tid, int nt, void *p) {
    Q4MoeBatchCtx *c = (Q4MoeBatchCtx *)p;
    TriPiV4Q4 *q4 = c->q4;
    const TriPiV4Q4Layer *L = c->L;
    const int H = q4->spec.H, FF = q4->spec.FF;
    const int nb_H = (H + 255) / 256, nb32_H = (H + 31) / 32;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);
    const int gu_usmmla    = ((L->tgate == TRIPI_GGML_Q4_K || L->tgate == TRIPI_GGML_Q5_K) &&
                              (L->tup   == TRIPI_GGML_Q4_K || L->tup   == TRIPI_GGML_Q5_K) &&
                              (FF & 1) == 0 && (H & 255) == 0);
    const int gu_iq_smmla  = (!gu_usmmla &&
                              tripi_fmt_has_iq_smmla(L->tgate) && tripi_fmt_has_iq_smmla(L->tup) &&
                              (FF & 1) == 0 && (H & 255) == 0);
    const int gu_iq4nl_m16 = (!gu_usmmla && !gu_iq_smmla && L->tgate == TRIPI_GGML_IQ4_NL &&
                              L->tup == TRIPI_GGML_IQ4_NL && (FF & 1) == 0 && (H & 31) == 0);
    const int dn_usmmla    = ((L->tdown == TRIPI_GGML_Q4_K || L->tdown == TRIPI_GGML_Q5_K) &&
                              (H & 1) == 0 && (FF & 255) == 0);
    const int dn_iq_smmla  = (!dn_usmmla && tripi_fmt_has_iq_smmla(L->tdown) && (H & 1) == 0 && (FF & 255) == 0);
    const int dn_iq4nl_m16 = (!dn_usmmla && !dn_iq_smmla && L->tdown == TRIPI_GGML_IQ4_NL &&
                              (H & 1) == 0 && (FF & 31) == 0);
    const int need_f32_gu  = (gu_usmmla || q4_fmt_uses_f32(L->tgate) || q4_fmt_uses_f32(L->tup));
    const int need_q80_gu  = (!gu_usmmla && !gu_iq_smmla &&
                              (q4_fmt_uses_q80(L->tgate, H) || q4_fmt_uses_q80(L->tup, H) ||
                               L->tgate == TRIPI_GGML_Q2_0 || L->tup == TRIPI_GGML_Q2_0 ||
                               L->tgate == TRIPI_GGML_Q4_0 || L->tup == TRIPI_GGML_Q4_0));
    const int need_q8k_gu  = (!gu_usmmla && (gu_iq_smmla || q4_fmt_uses_q8k(L->tgate, H) || q4_fmt_uses_q8k(L->tup, H)));
    const int need_f32_dn  = q4_fmt_uses_f32(L->tdown);
    const int need_q80_dn  = (!dn_usmmla && !dn_iq_smmla &&
                              (q4_fmt_uses_q80(L->tdown, FF) || L->tdown == TRIPI_GGML_Q2_0 || L->tdown == TRIPI_GGML_Q4_0));
    const int need_q8k_dn  = (!dn_usmmla && !dn_iq_smmla && !need_f32_dn && !need_q80_dn);
    const int step_m       = ((gu_iq_smmla || gu_usmmla || gu_iq4nl_m16) && (dn_iq_smmla || dn_usmmla || dn_iq4nl_m16)) ? 16 : 8;
    const int det          = (c->slot_out != NULL);
    float *my_out = det ? NULL : (c->thr_out + (size_t)tid * (size_t)c->n_tok * (size_t)H);
    if (!det) memset(my_out, 0, (size_t)c->n_tok * (size_t)H * sizeof(float));

    const TriPiV4MoeBatchScratch *bs = &q4->batch_scratch;
    uint8_t *tbase = (uint8_t *)bs->slab + (size_t)tid * bs->per_thr_bytes;
    const int x8_stride  = bs->x8_stride;
    const int m8_stride  = bs->m8_stride;
    const int x80_stride = bs->x80_stride;
    const int m80_stride = bs->m80_stride;
    TriPiQ8KBlock *x8       = (TriPiQ8KBlock *)(tbase + bs->off_x8);
    TriPiQ80Block *x80      = (TriPiQ80Block *)(tbase + bs->off_x80);
    TriPiQ8KBlock *m8       = (TriPiQ8KBlock *)(tbase + bs->off_m8);
    TriPiQ80Block *m80      = (TriPiQ80Block *)(tbase + bs->off_m80);
    float         *x_f32_16 = (float         *)(tbase + bs->off_x_f32);
    float         *gate_b   = (float         *)(tbase + bs->off_gate_b);
    float         *up_b     = (float         *)(tbase + bs->off_up_b);
    float         *mid8     = (float         *)(tbase + bs->off_mid8);
    int8_t        *xq_h     = (int8_t        *)(tbase + bs->off_xq_h);
    float         *xs_h     = (float         *)(tbase + bs->off_xs_h);
    float         *xm_h     = (float         *)(tbase + bs->off_xm_h);
    int8_t        *xq_f     = (int8_t        *)(tbase + bs->off_xq_f);
    float         *xs_f     = (float         *)(tbase + bs->off_xs_f);
    float         *xm_f     = (float         *)(tbase + bs->off_xm_f);

    int local_step = 0;
    while (1) {
        int idx_e;
        if (c->det_static) {
            int blk = local_step++;
            int lane = (blk & 1) ? (nt - 1 - tid) : tid;
            idx_e = blk * nt + lane;
        } else {
            idx_e = atomic_fetch_add_explicit(&c->next_e, 1, memory_order_relaxed);
        }
        int e;
        if (c->act_exps) {
            if (idx_e >= c->n_act) break;
            e = c->act_exps[idx_e];
        } else {
            if (c->det_static) idx_e += c->exp_lo;
            if (idx_e >= c->exp_hi) break;
            e = idx_e;
        }
        int a = c->exp_off[e], b = c->exp_off[e + 1];
        if (a == b) continue;
        const uint8_t *wg = c->views_by_e ? c->views_by_e[e].gate : (L->wgate_exps + (size_t)e * (size_t)L->gate_stride);
        const uint8_t *wu = c->views_by_e ? c->views_by_e[e].up   : (L->wup_exps   + (size_t)e * (size_t)L->up_stride);
        const uint8_t *wd = c->views_by_e ? c->views_by_e[e].down : (L->wdown_exps + (size_t)e * (size_t)L->down_stride);

        for (int i0 = a; i0 < b; i0 += step_m) {
            int mc = (b - i0 < step_m) ? (b - i0) : step_m;
            if (mc == 1 && (FF & 3) == 0 && (H & 3) == 0) {
                int tok0 = c->exp_tok[i0];
                float wt0 = c->exp_wt[i0];
                const float         *xf_0  = c->m_in + (size_t)tok0 * (size_t)H;
                const TriPiQ8KBlock *x8_0  = q4->moe_x_q8k + (size_t)tok0 * (size_t)nb_H;
                const TriPiQ80Block *x80_0 = q4->moe_x_q80 + (size_t)tok0 * (size_t)nb32_H;
                float *mt = mid8;
                for (int r = 0; r < FF; r += 4) {
                    float g4[4], u4[4];
                    q4_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, xf_0, x8_0, x80_0, g4);
                    q4_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, xf_0, x8_0, x80_0, u4);
#if defined(__aarch64__)
                    float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                    vst1q_f32(mt + r, vmulq_f32(tripi_silu_f32x4(vg), vu));
#else
                    for (int j = 0; j < 4; j++) mt[r + j] = tripi_silu_f32(g4[j]) * u4[j];
#endif
                }
                if (q4_fmt_uses_q80(L->tdown, FF))      tripi_quant_row_q8_0(mt, FF, m80);
                else if (q4_fmt_uses_q8k(L->tdown, FF)) tripi_quant_row_q8_k(mt, FF, m8);
                float *dst = det ? (c->slot_out + (size_t)i0 * (size_t)H) : (my_out + (size_t)tok0 * (size_t)H);
#if defined(__aarch64__)
                float32x4_t vw = vdupq_n_f32(wt0);
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mt, m8, m80, d4);
                    if (det) vst1q_f32(dst + r, vmulq_f32(vld1q_f32(d4), vw));
                    else     vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(d4), vw));
                }
#else
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mt, m8, m80, d4);
                    for (int j = 0; j < 4; j++) {
                        if (det) dst[r + j] = d4[j] * wt0;
                        else     dst[r + j] += d4[j] * wt0;
                    }
                }
#endif
                continue;
            }
            int32_t toks[16];
            float   wts[16];
            for (int t = 0; t < mc; t++) {
                toks[t] = c->exp_tok[i0 + t];
                wts[t]  = c->exp_wt[i0 + t];
                if (need_f32_gu) memcpy(x_f32_16 + (size_t)t * (size_t)H,          c->m_in + (size_t)toks[t] * (size_t)H, (size_t)H * sizeof(float));
                if (need_q8k_gu) memcpy(x8  + (size_t)t * (size_t)x8_stride,  q4->moe_x_q8k + (size_t)toks[t] * (size_t)nb_H,   (size_t)nb_H   * sizeof(TriPiQ8KBlock));
                if (need_q80_gu) memcpy(x80 + (size_t)t * (size_t)x80_stride, q4->moe_x_q80 + (size_t)toks[t] * (size_t)nb32_H, (size_t)nb32_H * sizeof(TriPiQ80Block));
            }
            if (gu_usmmla) {
                v4_quant_q4k_usmmla_acts(x_f32_16, mc, H, xq_h, xs_h, xm_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    q4_usmmla_2rows_dispatch_m16(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, L->tgate, H, mc, xq_h, xs_h, xm_h, g0, g1);
                    q4_usmmla_2rows_dispatch_m16(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, L->tup,   H, mc, xq_h, xs_h, xm_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * (size_t)FF + r]     = g0[t]; gate_b[(size_t)t * (size_t)FF + r + 1] = g1[t];
                        up_b[(size_t)t * (size_t)FF + r]       = u0[t]; up_b[(size_t)t * (size_t)FF + r + 1]   = u1[t];
                    }
                }
            } else if (gu_iq_smmla) {
                v4_pack_q8k_smmla_m16(x8, x8_stride, H / 256, mc, xq_h, xs_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    v4_iq_smmla_2rows_dispatch(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, L->tgate, H / 256, mc, xq_h, xs_h, g0, g1);
                    v4_iq_smmla_2rows_dispatch(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, L->tup,   H / 256, mc, xq_h, xs_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * (size_t)FF + r]     = g0[t]; gate_b[(size_t)t * (size_t)FF + r + 1] = g1[t];
                        up_b[(size_t)t * (size_t)FF + r]       = u0[t]; up_b[(size_t)t * (size_t)FF + r + 1]   = u1[t];
                    }
                }
            } else if (gu_iq4nl_m16) {
                v4_pack_q80_smmla_m8(x80, x80_stride, H / 32, mc, xq_h, xs_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    v4_iq4nl_smmla_2rows_m16(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, H / 32, mc, xq_h, xs_h, g0, g1);
                    v4_iq4nl_smmla_2rows_m16(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, H / 32, mc, xq_h, xs_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * (size_t)FF + r]     = g0[t]; gate_b[(size_t)t * (size_t)FF + r + 1] = g1[t];
                        up_b[(size_t)t * (size_t)FF + r]       = u0[t]; up_b[(size_t)t * (size_t)FF + r + 1]   = u1[t];
                    }
                }
            } else {
                for (int r = 0; r < FF; r++) {
                    float g8[8], u8[8];
                    v4_gemm_1row_m8_quant(wg + (size_t)r * rb_g, L->tgate, H, mc, x_f32_16, x8, x8_stride, x80, x80_stride, g8);
                    v4_gemm_1row_m8_quant(wu + (size_t)r * rb_u, L->tup,   H, mc, x_f32_16, x8, x8_stride, x80, x80_stride, u8);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * (size_t)FF + r] = g8[t];
                        up_b[(size_t)t * (size_t)FF + r]   = u8[t];
                    }
                }
            }
            for (int t = 0; t < mc; t++) {
                const float *gt = gate_b + (size_t)t * (size_t)FF;
                const float *ut = up_b   + (size_t)t * (size_t)FF;
                float       *mt = mid8   + (size_t)t * (size_t)FF;
                int r = 0;
#if defined(__aarch64__)
                for (; r + 4 <= FF; r += 4) {
                    float32x4_t g = vld1q_f32(gt + r);
                    vst1q_f32(mt + r, vmulq_f32(tripi_silu_f32x4(g), vld1q_f32(ut + r)));
                }
#endif
                for (; r < FF; r++) mt[r] = tripi_silu_f32(gt[r]) * ut[r];
            }
            if (dn_usmmla && mc > 1) {
                v4_quant_q4k_usmmla_acts(mid8, mc, FF, xq_f, xs_f, xm_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    q4_usmmla_2rows_dispatch_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF, mc, xq_f, xs_f, xm_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        if (det) {
                            float *dst = c->slot_out + (size_t)(i0 + t) * (size_t)H;
                            dst[r]     = wts[t] * d0[t];
                            dst[r + 1] = wts[t] * d1[t];
                        } else {
                            my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                            my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                        }
                    }
                }
            } else if (dn_iq_smmla) {
                for (int t = 0; t < mc; t++) tripi_quant_row_q8_k(mid8 + (size_t)t * (size_t)FF, FF, m8 + (size_t)t * (size_t)m8_stride);
                v4_pack_q8k_smmla_m16(m8, m8_stride, FF / 256, mc, xq_f, xs_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    v4_iq_smmla_2rows_dispatch(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF / 256, mc, xq_f, xs_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        if (det) {
                            float *dst = c->slot_out + (size_t)(i0 + t) * (size_t)H;
                            dst[r]     = wts[t] * d0[t];
                            dst[r + 1] = wts[t] * d1[t];
                        } else {
                            my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                            my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                        }
                    }
                }
            } else if (dn_iq4nl_m16) {
                for (int t = 0; t < mc; t++) tripi_quant_row_q8_0(mid8 + (size_t)t * (size_t)FF, FF, m80 + (size_t)t * (size_t)m80_stride);
                v4_pack_q80_smmla_m8(m80, m80_stride, FF / 32, mc, xq_f, xs_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    v4_iq4nl_smmla_2rows_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, FF / 32, mc, xq_f, xs_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        if (det) {
                            float *dst = c->slot_out + (size_t)(i0 + t) * (size_t)H;
                            dst[r]     = wts[t] * d0[t];
                            dst[r + 1] = wts[t] * d1[t];
                        } else {
                            my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                            my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                        }
                    }
                }
            } else {
                for (int t = 0; t < mc; t++) {
                    if (need_q80_dn)      tripi_quant_row_q8_0(mid8 + (size_t)t * (size_t)FF, FF, m80 + (size_t)t * (size_t)m80_stride);
                    else if (need_q8k_dn) tripi_quant_row_q8_k(mid8 + (size_t)t * (size_t)FF, FF, m8  + (size_t)t * (size_t)m8_stride);
                }
                for (int r = 0; r < H; r++) {
                    float d8[8];
                    v4_gemm_1row_m8_quant(wd + (size_t)r * rb_d, L->tdown, FF, mc, mid8, m8, m8_stride, m80, m80_stride, d8);
                    for (int t = 0; t < mc; t++) {
                        if (det) c->slot_out[(size_t)(i0 + t) * (size_t)H + r] = wts[t] * d8[t];
                        else     my_out[(size_t)toks[t] * (size_t)H + r]      += wts[t] * d8[t];
                    }
                }
            }
        }
    }
}

typedef struct {
    const float *thr_out;
    float       *out_accum;
    int          n_elems, n_thr;
} Q4MoeReduceCtx;

static void q4_moe_reduce_task(int tid, int nt, void *p) {
    Q4MoeReduceCtx *c = (Q4MoeReduceCtx *)p;
    const int nq = c->n_elems / 4;
    const int i0 = ((nq * tid) / nt) * 4;
    const int i1 = (tid == nt - 1) ? c->n_elems : (((nq * (tid + 1)) / nt) * 4);
    int i = i0;
#if defined(__aarch64__)
    for (; i + 4 <= i1; i += 4) {
        float32x4_t acc = vld1q_f32(c->out_accum + i);
        for (int t = 0; t < c->n_thr; t++) {
            acc = vaddq_f32(acc, vld1q_f32(c->thr_out + (size_t)t * (size_t)c->n_elems + i));
        }
        vst1q_f32(c->out_accum + i, acc);
    }
#endif
    for (; i < i1; i++) {
        float acc = c->out_accum[i];
        for (int t = 0; t < c->n_thr; t++) acc += c->thr_out[(size_t)t * (size_t)c->n_elems + i];
        c->out_accum[i] = acc;
    }
}

typedef struct {
    TriPiV4Q4             *q4;
    const TriPiV4Q4Layer  *L;
    const float           *h_in;
    const int32_t         *exp_tok;
    const float           *exp_wt;
    const int32_t         *act_e;
    const int32_t         *act_a;
    const int32_t         *act_mc;
    const int32_t         *act_mp_off;
    const TriPiExpertView *views_by_e;
    int                    n_act, n_multi, n_tok, phase;
    int                    gu_usmmla, gu_iq_smmla, gu_iq4nl_smmla;
    int                    dn_usmmla, dn_iq_smmla, dn_iq4nl_smmla, need_q80_dn;
    int                    fused_single, det_reduce;
    float                 *thr_out;
    float                 *slot_out;
    _Atomic int            next_job;
} Q4MoeSmCtx;

static void q4_moe_sm_task(int tid, int nt, void *p) {
    Q4MoeSmCtx *c = (Q4MoeSmCtx *)p;
    TriPiV4Q4 *q4 = c->q4;
    const TriPiV4Q4Layer *L = c->L;
    const int H = q4->spec.H, FF = q4->spec.FF;
    const int nb_H = (H + 255) / 256, nb32_H = (H + 31) / 32;
    const int nb_ff = (FF + 255) / 256, nb32_ff = (FF + 31) / 32;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);

    if (c->phase == 0) {
        const int n_work = c->fused_single ? c->n_multi : c->n_act;
        if (n_work <= 0) return;
        const int n_chunks = (FF >= 256) ? 4 : 2;
        const int nq_ff = FF / 4;
        const int total_jobs = n_work * n_chunks;
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total_jobs) break;
            int ae = job / n_chunks, ch = job % n_chunks;
            int e  = c->act_e[ae], a = c->act_a[ae], mc = c->act_mc[ae];
            int r0 = (nq_ff * ch / n_chunks) * 4, r1 = (nq_ff * (ch + 1) / n_chunks) * 4;
            const uint8_t *wg = c->views_by_e ? c->views_by_e[e].gate : (L->wgate_exps + (size_t)e * (size_t)L->gate_stride);
            const uint8_t *wu = c->views_by_e ? c->views_by_e[e].up   : (L->wup_exps   + (size_t)e * (size_t)L->up_stride);
            if (mc == 1) {
                int tok0 = c->exp_tok[a];
                const float         *xf_0  = c->h_in + (size_t)tok0 * (size_t)H;
                const TriPiQ8KBlock *x8_0  = q4->moe_x_q8k + (size_t)tok0 * (size_t)nb_H;
                const TriPiQ80Block *x80_0 = q4->moe_x_q80 + (size_t)tok0 * (size_t)nb32_H;
                float *mid = q4->sm_mid_f32 + (size_t)a * (size_t)FF;
                for (int r = r0; r < r1; r += 4) {
                    float g4[4], u4[4];
                    q4_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, xf_0, x8_0, x80_0, g4);
                    q4_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, xf_0, x8_0, x80_0, u4);
#if defined(__aarch64__)
                    float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                    vst1q_f32(mid + r, vmulq_f32(tripi_silu_f32x4(vg), vu));
#else
                    for (int j = 0; j < 4; j++) mid[r + j] = tripi_silu_f32(g4[j]) * u4[j];
#endif
                }
            } else if (c->gu_usmmla) {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = q4->sm_xq_h + (size_t)mp_off * 2u * (size_t)H;
                const float  *xs = q4->sm_xs_h + (size_t)mp_off * (size_t)nb32_H * 4u;
                const float  *xm = q4->sm_xm_h + (size_t)mp_off * (size_t)nb32_H * 4u;
                for (int r = r0; r < r1; r += 4) {
                    float ga0[16], ga1[16], gb0[16], gb1[16];
                    float ua0[16], ua1[16], ub0[16], ub1[16];
                    q4_usmmla_2rows_dispatch_m16(wg + (size_t)r * rb_g,       wg + (size_t)(r + 1) * rb_g, L->tgate, H, mc, xq, xs, xm, ga0, ga1);
                    q4_usmmla_2rows_dispatch_m16(wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, L->tgate, H, mc, xq, xs, xm, gb0, gb1);
                    q4_usmmla_2rows_dispatch_m16(wu + (size_t)r * rb_u,       wu + (size_t)(r + 1) * rb_u, L->tup,   H, mc, xq, xs, xm, ua0, ua1);
                    q4_usmmla_2rows_dispatch_m16(wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, L->tup,   H, mc, xq, xs, xm, ub0, ub1);
                    for (int t = 0; t < mc; t++) {
                        float g4[4] = { ga0[t], ga1[t], gb0[t], gb1[t] };
                        float u4[4] = { ua0[t], ua1[t], ub0[t], ub1[t] };
                        float *dst = q4->sm_mid_f32 + (size_t)(a + t) * (size_t)FF + r;
#if defined(__aarch64__)
                        vst1q_f32(dst, vmulq_f32(tripi_silu_f32x4(vld1q_f32(g4)), vld1q_f32(u4)));
#else
                        for (int j = 0; j < 4; j++) dst[j] = tripi_silu_f32(g4[j]) * u4[j];
#endif
                    }
                }
            } else if (c->gu_iq_smmla) {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = q4->sm_xq_h + (size_t)mp_off * 2u * (size_t)H;
                const float  *xs = q4->sm_xs_h + (size_t)mp_off * (size_t)nb_H * 4u;
                for (int r = r0; r < r1; r += 4) {
                    float ga0[16], ga1[16], gb0[16], gb1[16];
                    float ua0[16], ua1[16], ub0[16], ub1[16];
                    v4_iq_smmla_2rows_dispatch(wg + (size_t)r * rb_g,       wg + (size_t)(r + 1) * rb_g, L->tgate, H / 256, mc, xq, xs, ga0, ga1);
                    v4_iq_smmla_2rows_dispatch(wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, L->tgate, H / 256, mc, xq, xs, gb0, gb1);
                    v4_iq_smmla_2rows_dispatch(wu + (size_t)r * rb_u,       wu + (size_t)(r + 1) * rb_u, L->tup,   H / 256, mc, xq, xs, ua0, ua1);
                    v4_iq_smmla_2rows_dispatch(wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, L->tup,   H / 256, mc, xq, xs, ub0, ub1);
                    for (int t = 0; t < mc; t++) {
                        float g4[4] = { ga0[t], ga1[t], gb0[t], gb1[t] };
                        float u4[4] = { ua0[t], ua1[t], ub0[t], ub1[t] };
                        float *dst = q4->sm_mid_f32 + (size_t)(a + t) * (size_t)FF + r;
#if defined(__aarch64__)
                        vst1q_f32(dst, vmulq_f32(tripi_silu_f32x4(vld1q_f32(g4)), vld1q_f32(u4)));
#else
                        for (int j = 0; j < 4; j++) dst[j] = tripi_silu_f32(g4[j]) * u4[j];
#endif
                    }
                }
            } else {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = q4->sm_xq_h + (size_t)mp_off * 2u * (size_t)H;
                const float  *xs = q4->sm_xs_h + (size_t)mp_off * (size_t)nb32_H * 4u;
                for (int r = r0; r < r1; r += 4) {
                    float ga0[16], ga1[16], gb0[16], gb1[16];
                    float ua0[16], ua1[16], ub0[16], ub1[16];
                    v4_iq4nl_smmla_2rows_m16(wg + (size_t)r * rb_g,       wg + (size_t)(r + 1) * rb_g, H / 32, mc, xq, xs, ga0, ga1);
                    v4_iq4nl_smmla_2rows_m16(wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, H / 32, mc, xq, xs, gb0, gb1);
                    v4_iq4nl_smmla_2rows_m16(wu + (size_t)r * rb_u,       wu + (size_t)(r + 1) * rb_u, H / 32, mc, xq, xs, ua0, ua1);
                    v4_iq4nl_smmla_2rows_m16(wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, H / 32, mc, xq, xs, ub0, ub1);
                    for (int t = 0; t < mc; t++) {
                        float g4[4] = { ga0[t], ga1[t], gb0[t], gb1[t] };
                        float u4[4] = { ua0[t], ua1[t], ub0[t], ub1[t] };
                        float *dst = q4->sm_mid_f32 + (size_t)(a + t) * (size_t)FF + r;
#if defined(__aarch64__)
                        vst1q_f32(dst, vmulq_f32(tripi_silu_f32x4(vld1q_f32(g4)), vld1q_f32(u4)));
#else
                        for (int j = 0; j < 4; j++) dst[j] = tripi_silu_f32(g4[j]) * u4[j];
#endif
                    }
                }
            }
        }
    } else if (c->phase == 1) {
        const int n_work = c->fused_single ? c->n_multi : c->n_act;
        for (int ae = tid; ae < n_work; ae += nt) {
            int a = c->act_a[ae], mc = c->act_mc[ae];
            if (mc == 1) {
                if (c->need_q80_dn) tripi_quant_row_q8_0(q4->sm_mid_f32 + (size_t)a * (size_t)FF, FF, q4->sm_mid_q80 + (size_t)a * (size_t)nb32_ff);
                else                tripi_quant_row_q8_k(q4->sm_mid_f32 + (size_t)a * (size_t)FF, FF, q4->sm_mid_q8k + (size_t)a * (size_t)nb_ff);
            } else {
                int mp_off = c->act_mp_off[ae];
                if (c->dn_usmmla) {
                    v4_quant_q4k_usmmla_acts(
                        q4->sm_mid_f32 + (size_t)a * (size_t)FF, mc, FF,
                        q4->sm_xq_f + (size_t)mp_off * 2u * (size_t)FF,
                        q4->sm_xs_f + (size_t)mp_off * (size_t)nb32_ff * 4u,
                        q4->sm_xm_f + (size_t)mp_off * (size_t)nb32_ff * 4u
                    );
                } else if (c->dn_iq_smmla) {
                    for (int t = 0; t < mc; t++) {
                        tripi_quant_row_q8_k(q4->sm_mid_f32 + (size_t)(a + t) * (size_t)FF, FF, q4->sm_mid_q8k + (size_t)(a + t) * (size_t)nb_ff);
                    }
                    v4_pack_q8k_smmla_m16(
                        q4->sm_mid_q8k + (size_t)a * (size_t)nb_ff, nb_ff, FF / 256, mc,
                        q4->sm_xq_f + (size_t)mp_off * 2u * (size_t)FF,
                        q4->sm_xs_f + (size_t)mp_off * (size_t)nb_ff * 4u
                    );
                } else {
                    for (int t = 0; t < mc; t++) {
                        tripi_quant_row_q8_0(q4->sm_mid_f32 + (size_t)(a + t) * (size_t)FF, FF, q4->sm_mid_q80 + (size_t)(a + t) * (size_t)nb32_ff);
                    }
                    v4_pack_q80_smmla_m8(
                        q4->sm_mid_q80 + (size_t)a * (size_t)nb32_ff, nb32_ff, FF / 32, mc,
                        q4->sm_xq_f + (size_t)mp_off * 2u * (size_t)FF,
                        q4->sm_xs_f + (size_t)mp_off * (size_t)nb32_ff * 4u
                    );
                }
            }
        }
    } else {
        const int n_chunks = 4;
        const int nq_h = H / 4;
        const int multi_jobs = c->fused_single ? (c->n_multi * n_chunks) : (c->n_act * n_chunks);
        const int total_jobs = c->fused_single ? (multi_jobs + (c->n_act - c->n_multi)) : multi_jobs;
        const int det = c->det_reduce;
        float *my_out = det ? NULL : (c->thr_out + (size_t)tid * (size_t)c->n_tok * (size_t)H);
        if (!det) memset(my_out, 0, (size_t)c->n_tok * (size_t)H * sizeof(float));
        const TriPiV4MoeBatchScratch *bs = &q4->batch_scratch;
        uint8_t *tbase = (uint8_t *)bs->slab + (size_t)tid * bs->per_thr_bytes;
        float         *mid_s = (float         *)(tbase + bs->off_mid8);
        TriPiQ8KBlock *mq_s  = (TriPiQ8KBlock *)(tbase + bs->off_m8);
        TriPiQ80Block *mq0_s = (TriPiQ80Block *)(tbase + bs->off_m80);
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total_jobs) break;
            if (c->fused_single && job >= multi_jobs) {
                int ae = c->n_multi + (job - multi_jobs);
                int e  = c->act_e[ae], a = c->act_a[ae];
                int tok0 = c->exp_tok[a];
                float wt0 = c->exp_wt[a];
                const uint8_t *wg = c->views_by_e ? c->views_by_e[e].gate : (L->wgate_exps + (size_t)e * (size_t)L->gate_stride);
                const uint8_t *wu = c->views_by_e ? c->views_by_e[e].up   : (L->wup_exps   + (size_t)e * (size_t)L->up_stride);
                const uint8_t *wd = c->views_by_e ? c->views_by_e[e].down : (L->wdown_exps + (size_t)e * (size_t)L->down_stride);
                const float         *xf_0  = c->h_in + (size_t)tok0 * (size_t)H;
                const TriPiQ8KBlock *x8_0  = q4->moe_x_q8k + (size_t)tok0 * (size_t)nb_H;
                const TriPiQ80Block *x80_0 = q4->moe_x_q80 + (size_t)tok0 * (size_t)nb32_H;
                for (int r = 0; r < FF; r += 4) {
                    float g4[4], u4[4];
                    q4_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, xf_0, x8_0, x80_0, g4);
                    q4_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, xf_0, x8_0, x80_0, u4);
#if defined(__aarch64__)
                    vst1q_f32(mid_s + r, vmulq_f32(tripi_silu_f32x4(vld1q_f32(g4)), vld1q_f32(u4)));
#else
                    for (int j = 0; j < 4; j++) mid_s[r + j] = tripi_silu_f32(g4[j]) * u4[j];
#endif
                }
                if (c->need_q80_dn) tripi_quant_row_q8_0(mid_s, FF, mq0_s);
                else                tripi_quant_row_q8_k(mid_s, FF, mq_s);
                float *dst = det ? (c->slot_out + (size_t)a * (size_t)H) : (my_out + (size_t)tok0 * (size_t)H);
#if defined(__aarch64__)
                float32x4_t vw = vdupq_n_f32(wt0);
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mid_s, mq_s, mq0_s, d4);
                    if (det) vst1q_f32(dst + r, vmulq_f32(vld1q_f32(d4), vw));
                    else     vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(d4), vw));
                }
#else
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mid_s, mq_s, mq0_s, d4);
                    for (int j = 0; j < 4; j++) {
                        if (det) dst[r + j] = d4[j] * wt0;
                        else     dst[r + j] += d4[j] * wt0;
                    }
                }
#endif
                continue;
            }
            int ae = job / n_chunks, ch = job % n_chunks;
            int e  = c->act_e[ae], a = c->act_a[ae], mc = c->act_mc[ae];
            int r0 = (nq_h * ch / n_chunks) * 4, r1 = (nq_h * (ch + 1) / n_chunks) * 4;
            const uint8_t *wd = c->views_by_e ? c->views_by_e[e].down : (L->wdown_exps + (size_t)e * (size_t)L->down_stride);
            if (mc == 1) {
                int tok0 = c->exp_tok[a];
                float wt0 = c->exp_wt[a];
                const float         *mf  = q4->sm_mid_f32 + (size_t)a * (size_t)FF;
                const TriPiQ8KBlock *mq  = q4->sm_mid_q8k + (size_t)a * (size_t)nb_ff;
                const TriPiQ80Block *mq0 = q4->sm_mid_q80 + (size_t)a * (size_t)nb32_ff;
                float *dst = det ? (c->slot_out + (size_t)a * (size_t)H) : (my_out + (size_t)tok0 * (size_t)H);
#if defined(__aarch64__)
                float32x4_t vw = vdupq_n_f32(wt0);
                for (int r = r0; r < r1; r += 4) {
                    float d4[4];
                    q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mf, mq, mq0, d4);
                    if (det) vst1q_f32(dst + r, vmulq_f32(vld1q_f32(d4), vw));
                    else     vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(d4), vw));
                }
#else
                for (int r = r0; r < r1; r += 4) {
                    float d4[4];
                    q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mf, mq, mq0, d4);
                    for (int j = 0; j < 4; j++) {
                        if (det) dst[r + j] = d4[j] * wt0;
                        else     dst[r + j] += d4[j] * wt0;
                    }
                }
#endif
            } else {
                int mp_off = c->act_mp_off[ae];
                const int32_t *toks = c->exp_tok + a;
                const float   *wts  = c->exp_wt  + a;
                const int8_t  *xq   = q4->sm_xq_f + (size_t)mp_off * 2u * (size_t)FF;
                if (c->dn_usmmla) {
                    const float *xs = q4->sm_xs_f + (size_t)mp_off * (size_t)nb32_ff * 4u;
                    const float *xm = q4->sm_xm_f + (size_t)mp_off * (size_t)nb32_ff * 4u;
                    for (int r = r0; r < r1; r += 2) {
                        float d0[16], d1[16];
                        q4_usmmla_2rows_dispatch_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF, mc, xq, xs, xm, d0, d1);
                        if (det) {
                            for (int t = 0; t < mc; t++) {
                                float *dst = c->slot_out + (size_t)(a + t) * (size_t)H;
                                dst[r]     = wts[t] * d0[t];
                                dst[r + 1] = wts[t] * d1[t];
                            }
                        } else {
                            for (int t = 0; t < mc; t++) {
                                my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                                my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                            }
                        }
                    }
                } else if (c->dn_iq_smmla) {
                    const float *xs = q4->sm_xs_f + (size_t)mp_off * (size_t)nb_ff * 4u;
                    for (int r = r0; r < r1; r += 2) {
                        float d0[16], d1[16];
                        v4_iq_smmla_2rows_dispatch(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF / 256, mc, xq, xs, d0, d1);
                        if (det) {
                            for (int t = 0; t < mc; t++) {
                                float *dst = c->slot_out + (size_t)(a + t) * (size_t)H;
                                dst[r]     = wts[t] * d0[t];
                                dst[r + 1] = wts[t] * d1[t];
                            }
                        } else {
                            for (int t = 0; t < mc; t++) {
                                my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                                my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                            }
                        }
                    }
                } else {
                    const float *xs = q4->sm_xs_f + (size_t)mp_off * (size_t)nb32_ff * 4u;
                    for (int r = r0; r < r1; r += 2) {
                        float d0[16], d1[16];
                        v4_iq4nl_smmla_2rows_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, FF / 32, mc, xq, xs, d0, d1);
                        if (det) {
                            for (int t = 0; t < mc; t++) {
                                float *dst = c->slot_out + (size_t)(a + t) * (size_t)H;
                                dst[r]     = wts[t] * d0[t];
                                dst[r + 1] = wts[t] * d1[t];
                            }
                        } else {
                            for (int t = 0; t < mc; t++) {
                                my_out[(size_t)toks[t] * (size_t)H + r]     += wts[t] * d0[t];
                                my_out[(size_t)toks[t] * (size_t)H + r + 1] += wts[t] * d1[t];
                            }
                        }
                    }
                }
            }
        }
    }
}

static void q4_compute_shared_expert(TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, const float *h_in, int n);
static void q4_accum_shared_expert(TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, const float *h_in, int n, float *out_accum);
static void q4_add_shared_expert(TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, const float *h_in, int n, float *out_accum);

static void q4_run_moe_experts_ex(
    TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, const float *h_in, int n,
    const int32_t *top_ids, const float *top_wts,
    int exp_lo, int exp_hi, float *out_accum, int overlap_shexp
) {
    const int H = q4->spec.H, NE = q4->spec.NE, FF = q4->spec.FF, TOPK = q4_active_topk(q4);
    const int li = (int)(L - q4->layers);
    const int use_stream = (q4->stream_store != NULL && li >= 0 && li < q4->spec.nl);
    const int nt = q4_active_nt(q4);

    if (n == 1 && exp_lo == 0 && exp_hi == NE && TOPK <= Q4_SM_MAX_SLOTS) {
        const int nb_ff = (FF + 255) / 256, nb32_ff = (FF + 31) / 32;
        const int gu_need_q80 = (q4_fmt_uses_q80(L->tgate, H) || q4_fmt_uses_q80(L->tup, H));
        const int gu_need_q8k = (q4_fmt_uses_q8k(L->tgate, H) || q4_fmt_uses_q8k(L->tup, H));

        TriPiExpertView views[32];
        int n_hits = TOPK;
        if (use_stream) {
            (void)tripi_stream_expire_prefetch(q4->stream_store, li, top_ids, TOPK);
            int brc = tripi_stream_begin_batch(q4->stream_store, li, top_ids, TOPK, 0, views, &n_hits);
            if (brc != 0) {
                q4->last_io_error = brc;
                return;
            }
        }

        // Overlap shared expert GEMMs (pinned in RAM -> q4->o_buf) with in-flight NVMe expert reads
        int shexp_computed = 0;
        if (overlap_shexp && use_stream && n_hits < TOPK) {
            q4_compute_shared_expert(q4, L, h_in, 1);
            shexp_computed = 1;
            overlap_shexp = 0;
        }

        // Quantize h_in AFTER q4_compute_shared_expert (which uses v4_linear_batch -> q4->abuf)
        if (gu_need_q80) tripi_quant_row_q8_0(h_in, H, q4->abuf.q80[0]);
        if (gu_need_q8k) tripi_quant_row_q8_k(h_in, H, q4->abuf.q8k);

        Q4MoeM1Ctx mc;
        mc.q4 = q4; mc.L = L; mc.h_in = h_in; mc.top_ids = top_ids; mc.top_wts = top_wts;
        mc.views = use_stream ? views : NULL;
        mc.active_ks = NULL;
        mc.n_active = 0;
        mc.n_exp = TOPK;
        mc.mid_f32 = q4->sm_mid_f32; mc.mid_q8k = q4->sm_mid_q8k; mc.mid_q80 = q4->sm_mid_q80;

        const int down_f32 = q4_fmt_uses_f32(L->tdown);
        const int down_q80 = q4_fmt_uses_q80(L->tdown, FF);
        const int down_q8k = q4_fmt_uses_q8k(L->tdown, FF);
        const int qblk = down_q80 ? 32 : 256;
        const int can_fuse = (!down_f32) && (FF >= qblk) && ((FF % qblk) == 0);

        if (use_stream && n_hits < TOPK) {
            uint8_t consumed[32] = {0};
            int n_done = 0;
            if (n_hits > 0) {
                int hit_ks[32];
                int nh = 0;
                for (int k = 0; k < TOPK; k++) {
                    if (views[k].was_hit) hit_ks[nh++] = k;
                }
                mc.active_ks = hit_ks;
                mc.n_active  = nh;
                mc.hit_filter = 3;
                mc.phase = 0; atomic_store(&mc.next_job, 0);
                tripi_v4_parallel(q4->rt, q4_moe_m1_task, &mc);
                if (!can_fuse && !down_f32) {
                    for (int j = 0; j < nh; j++) {
                        int k = hit_ks[j];
                        if (down_q80)      tripi_quant_row_q8_0(q4->sm_mid_f32 + (size_t)k * (size_t)FF, FF, q4->sm_mid_q80 + (size_t)k * (size_t)nb32_ff);
                        else if (down_q8k) tripi_quant_row_q8_k(q4->sm_mid_f32 + (size_t)k * (size_t)FF, FF, q4->sm_mid_q8k + (size_t)k * (size_t)nb_ff);
                    }
                }
                mc.phase = 1; atomic_store(&mc.next_job, 0);
                tripi_v4_parallel(q4->rt, q4_moe_m1_task, &mc);
                for (int j = 0; j < nh; j++) {
                    consumed[hit_ks[j]] = 1;
                    n_done++;
                }
            }
            while (n_done < TOPK) {
                uint8_t rmask[32] = {0};
                int n_ready = 0;
                int wrc = tripi_stream_wait_ready(q4->stream_store, views, consumed, TOPK, rmask, &n_ready);
                if (wrc < 0) {
                    q4->last_io_error = wrc;
                    (void)tripi_stream_wait_batch(q4->stream_store, views, TOPK);
                    tripi_stream_release_batch(q4->stream_store, views, TOPK);
                    return;
                }
                if (wrc > 0 || n_ready <= 0) break;
                int wave_ks[32];
                int nw = 0;
                for (int k = 0; k < TOPK; k++) {
                    if (rmask[k]) wave_ks[nw++] = k;
                }
                mc.active_ks = wave_ks;
                mc.n_active  = nw;
                mc.hit_filter = 3;
                mc.phase = 0; atomic_store(&mc.next_job, 0);
                tripi_v4_parallel(q4->rt, q4_moe_m1_task, &mc);
                if (!can_fuse && !down_f32) {
                    for (int j = 0; j < nw; j++) {
                        int k = wave_ks[j];
                        if (down_q80)      tripi_quant_row_q8_0(q4->sm_mid_f32 + (size_t)k * (size_t)FF, FF, q4->sm_mid_q80 + (size_t)k * (size_t)nb32_ff);
                        else if (down_q8k) tripi_quant_row_q8_k(q4->sm_mid_f32 + (size_t)k * (size_t)FF, FF, q4->sm_mid_q8k + (size_t)k * (size_t)nb_ff);
                    }
                }
                mc.phase = 1; atomic_store(&mc.next_job, 0);
                tripi_v4_parallel(q4->rt, q4_moe_m1_task, &mc);
                for (int j = 0; j < nw; j++) {
                    consumed[wave_ks[j]] = 1;
                    n_done++;
                }
            }
        } else {
            if (use_stream) {
                int wrc = tripi_stream_wait_batch(q4->stream_store, views, TOPK);
                if (wrc != 0) {
                    q4->last_io_error = wrc;
                    tripi_stream_release_batch(q4->stream_store, views, TOPK);
                    return;
                }
            }
            mc.hit_filter = 0;
            mc.phase = 0; atomic_store(&mc.next_job, 0);
            tripi_v4_parallel(q4->rt, q4_moe_m1_task, &mc);
            if (!can_fuse && !down_f32) {
                for (int k = 0; k < TOPK; k++) {
                    if (down_q80)      tripi_quant_row_q8_0(q4->sm_mid_f32 + (size_t)k * (size_t)FF, FF, q4->sm_mid_q80 + (size_t)k * (size_t)nb32_ff);
                    else if (down_q8k) tripi_quant_row_q8_k(q4->sm_mid_f32 + (size_t)k * (size_t)FF, FF, q4->sm_mid_q8k + (size_t)k * (size_t)nb_ff);
                }
            }
            mc.phase = 1; atomic_store(&mc.next_job, 0);
            tripi_v4_parallel(q4->rt, q4_moe_m1_task, &mc);
        }

        if (use_stream) tripi_stream_release_batch(q4->stream_store, views, TOPK);

        // Strict deterministic router-rank reduction
        for (int k = 0; k < TOPK; k++) {
            v4_add_vec_f32(out_accum, q4->thr_acc + (size_t)k * (size_t)H, H);
        }
        if (shexp_computed)     q4_accum_shared_expert(q4, L, h_in, 1, out_accum);
        else if (overlap_shexp) q4_add_shared_expert(q4, L, h_in, 1, out_accum);
        return;
    }

    int32_t counts[512] = {0}, exp_off[513], cur[512];
    for (int i = 0; i < n * TOPK; i++) {
        int e = top_ids[i];
        if (e >= exp_lo && e < exp_hi) counts[e]++;
    }
    exp_off[0] = 0;
    for (int e = 0; e < NE; e++) exp_off[e + 1] = exp_off[e] + counts[e];
    const int total = exp_off[NE];
    if (total == 0) {
        if (overlap_shexp) q4_add_shared_expert(q4, L, h_in, n, out_accum);
        return;
    }

    // Pre-quantize input activations ONCE in parallel
    {
        const int need_q80_gu = (q4_fmt_uses_q80(L->tgate, H) || q4_fmt_uses_q80(L->tup, H) ||
                                 L->tgate == TRIPI_GGML_Q2_0 || L->tup == TRIPI_GGML_Q2_0 ||
                                 L->tgate == TRIPI_GGML_Q4_0 || L->tup == TRIPI_GGML_Q4_0);
        const int need_q8k_gu = (q4_fmt_uses_q8k(L->tgate, H) || q4_fmt_uses_q8k(L->tup, H));
        if (need_q80_gu || need_q8k_gu) {
            Q4MoePreqCtx pq = { q4, h_in, n, H, need_q8k_gu, need_q80_gu };
            if (n >= 4 && nt > 1) tripi_v4_parallel(q4->rt, q4_moe_preq_task, &pq);
            else                  q4_moe_preq_task(0, 1, &pq);
        }
    }

    int32_t *exp_tok = q4->moe_exp_tok;
    float   *exp_wt  = q4->moe_exp_wt;
    int32_t *rank_to_slot = q4->rank_to_slot;
    const int track_r2s = (n <= 128 && TOPK <= 32 && rank_to_slot != NULL);
    if (track_r2s) {
        for (int i = 0; i < n * TOPK; i++) rank_to_slot[i] = -1;
    }
    memcpy(cur, exp_off, (size_t)NE * sizeof(int32_t));
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = top_ids[t * TOPK + k];
            if (e >= exp_lo && e < exp_hi) {
                int pos = cur[e]++;
                exp_tok[pos] = t; exp_wt[pos] = top_wts[t * TOPK + k];
                if (track_r2s) rank_to_slot[t * TOPK + k] = pos;
            }
        }
    }
    float *thr_out = q4->moe_thr_out;
    if (v4_moe_batch_scratch_ensure(&q4->batch_scratch, H, FF) != 0) {
        q4->last_io_error = -ENOMEM;
        return;
    }

    // Fine-grained small-M (2..128) MoE scheduler
    {
        const int gu_usmmla      = ((L->tgate == TRIPI_GGML_Q4_K || L->tgate == TRIPI_GGML_Q5_K) &&
                                    (L->tup   == TRIPI_GGML_Q4_K || L->tup   == TRIPI_GGML_Q5_K) &&
                                    (FF & 3) == 0 && (H & 255) == 0);
        const int gu_iq_smmla    = (!gu_usmmla &&
                                    tripi_fmt_has_iq_smmla(L->tgate) && tripi_fmt_has_iq_smmla(L->tup) &&
                                    (FF & 3) == 0 && (H & 255) == 0);
        const int gu_iq4nl_smmla = (!gu_usmmla && !gu_iq_smmla && L->tgate == TRIPI_GGML_IQ4_NL &&
                                    L->tup == TRIPI_GGML_IQ4_NL && (FF & 3) == 0 && (H & 31) == 0);
        const int dn_usmmla      = ((L->tdown == TRIPI_GGML_Q4_K || L->tdown == TRIPI_GGML_Q5_K) &&
                                    (H & 3) == 0 && (FF & 255) == 0);
        const int dn_iq_smmla    = (!dn_usmmla && tripi_fmt_has_iq_smmla(L->tdown) && (H & 3) == 0 && (FF & 255) == 0);
        const int dn_iq4nl_smmla = (!dn_usmmla && !dn_iq_smmla && L->tdown == TRIPI_GGML_IQ4_NL &&
                                    (H & 3) == 0 && (FF & 31) == 0);
        const int sm_mc_cap      = 16;
        if (n >= 2 && n <= 128 && total <= Q4_SM_MAX_SLOTS &&
            (gu_usmmla || gu_iq_smmla || gu_iq4nl_smmla) &&
            (dn_usmmla || dn_iq_smmla || dn_iq4nl_smmla)) {
            int32_t act_e[512], act_a[512], act_mc[512], act_mp_off[512];
            int n_act = 0, n_multi = 0, mp_sum = 0, max_mc = 0;
            for (int e = exp_lo; e < exp_hi; e++) {
                int mc = exp_off[e + 1] - exp_off[e];
                if (mc >= 2 && n_act < 512) {
                    act_e[n_act] = e; act_a[n_act] = exp_off[e]; act_mc[n_act] = mc; act_mp_off[n_act] = 0;
                    if (mc > max_mc) max_mc = mc;
                    n_act++; n_multi++;
                }
            }
            for (int i = 1; i < n_multi; i++) {
                int ke = act_e[i], ka = act_a[i], km = act_mc[i], j = i - 1;
                while (j >= 0 && act_mc[j] < km) {
                    act_e[j + 1] = act_e[j]; act_a[j + 1] = act_a[j]; act_mc[j + 1] = act_mc[j];
                    j--;
                }
                act_e[j + 1] = ke; act_a[j + 1] = ka; act_mc[j + 1] = km;
            }
            for (int i = 0; i < n_multi; i++) {
                act_mp_off[i] = mp_sum;
                mp_sum += (act_mc[i] + 1) / 2;
            }
            for (int e = exp_lo; e < exp_hi; e++) {
                int mc = exp_off[e + 1] - exp_off[e];
                if (mc == 1 && n_act < 512) {
                    act_e[n_act] = e; act_a[n_act] = exp_off[e]; act_mc[n_act] = 1; act_mp_off[n_act] = 0;
                    n_act++;
                }
            }
            TriPiStreamStats st_info;
            int can_sm_stream = !use_stream;
            int sm_bypass = 0;
            if (use_stream) {
                tripi_stream_get_stats(q4->stream_store, &st_info);
                sm_bypass = (n >= 16) ? q4->stream_prefill_bypass : 0;
                int sm_cap = sm_bypass ? st_info.staging_slots : st_info.arena_slots;
                can_sm_stream = (q4->sm_views != NULL && q4->views_by_e != NULL) &&
                                (st_info.active_backend == TRIPI_STREAM_IO_MMAP_MADVISE ||
                                 (sm_cap > 4 && n_act <= sm_cap - 4));
            }
            if (can_sm_stream && n_act > 0 && mp_sum <= Q4_SM_MAX_PAIRS && max_mc <= sm_mc_cap) {
                TriPiExpertView *sm_views   = q4->sm_views;
                TriPiExpertView *views_by_e = q4->views_by_e;
                int shexp_computed = 0;
                if (use_stream) {
                    int brc = tripi_stream_begin_batch(q4->stream_store, li, act_e, n_act, sm_bypass, sm_views, NULL);
                    if (brc != 0) { q4->last_io_error = brc; return; }
                    if (overlap_shexp) {
                        q4_compute_shared_expert(q4, L, h_in, n);
                        shexp_computed = 1;
                        overlap_shexp = 0;
                    }
                }
                const int nb_H = (H + 255) / 256, nb32_H = (H + 31) / 32;
                if (n_multi > 0) {
                    const TriPiV4MoeBatchScratch *bs = &q4->batch_scratch;
                    uint8_t *tbase0 = (uint8_t *)bs->slab;
                    if (gu_usmmla) {
                        float *xf = (float *)(tbase0 + bs->off_x_f32);
                        for (int ae = 0; ae < n_multi; ae++) {
                            int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                            for (int t = 0; t < mc; t++) {
                                memcpy(xf + (size_t)t * (size_t)H, h_in + (size_t)exp_tok[a + t] * (size_t)H, (size_t)H * sizeof(float));
                            }
                            v4_quant_q4k_usmmla_acts(
                                xf, mc, H,
                                q4->sm_xq_h + (size_t)mp_off * 2u * (size_t)H,
                                q4->sm_xs_h + (size_t)mp_off * (size_t)nb32_H * 4u,
                                q4->sm_xm_h + (size_t)mp_off * (size_t)nb32_H * 4u
                            );
                        }
                    } else if (gu_iq_smmla) {
                        TriPiQ8KBlock *lx8 = (TriPiQ8KBlock *)(tbase0 + bs->off_x8);
                        const int x8_st = bs->x8_stride;
                        for (int ae = 0; ae < n_multi; ae++) {
                            int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                            for (int t = 0; t < mc; t++) {
                                memcpy(lx8 + (size_t)t * (size_t)x8_st, q4->moe_x_q8k + (size_t)exp_tok[a + t] * (size_t)nb_H, (size_t)nb_H * sizeof(TriPiQ8KBlock));
                            }
                            v4_pack_q8k_smmla_m16(lx8, x8_st, H / 256, mc,
                                                  q4->sm_xq_h + (size_t)mp_off * 2u * (size_t)H,
                                                  q4->sm_xs_h + (size_t)mp_off * (size_t)nb_H * 4u);
                        }
                    } else {
                        TriPiQ80Block *lx80 = (TriPiQ80Block *)(tbase0 + bs->off_x80);
                        const int x80_st = bs->x80_stride;
                        for (int ae = 0; ae < n_multi; ae++) {
                            int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                            for (int t = 0; t < mc; t++) {
                                memcpy(lx80 + (size_t)t * (size_t)x80_st, q4->moe_x_q80 + (size_t)exp_tok[a + t] * (size_t)nb32_H, (size_t)nb32_H * sizeof(TriPiQ80Block));
                            }
                            v4_pack_q80_smmla_m8(lx80, x80_st, H / 32, mc,
                                                 q4->sm_xq_h + (size_t)mp_off * 2u * (size_t)H,
                                                 q4->sm_xs_h + (size_t)mp_off * (size_t)nb32_H * 4u);
                        }
                    }
                }
                if (use_stream) {
                    int wrc = tripi_stream_wait_batch(q4->stream_store, sm_views, n_act);
                    if (wrc != 0) {
                        q4->last_io_error = wrc;
                        tripi_stream_release_batch(q4->stream_store, sm_views, n_act);
                        return;
                    }
                    for (int i = 0; i < n_act; i++) views_by_e[act_e[i]] = sm_views[i];
                }
                const int fused_single = (q4->fused_single && (n_act - n_multi) >= nt);
                Q4MoeSmCtx sc;
                sc.q4 = q4; sc.L = L; sc.h_in = h_in; sc.exp_tok = exp_tok; sc.exp_wt = exp_wt;
                sc.act_e = act_e; sc.act_a = act_a; sc.act_mc = act_mc; sc.act_mp_off = act_mp_off;
                sc.views_by_e = use_stream ? views_by_e : NULL;
                sc.n_act = n_act; sc.n_multi = n_multi; sc.n_tok = n;
                sc.gu_usmmla = gu_usmmla; sc.gu_iq_smmla = gu_iq_smmla; sc.gu_iq4nl_smmla = gu_iq4nl_smmla;
                sc.dn_usmmla = dn_usmmla; sc.dn_iq_smmla = dn_iq_smmla; sc.dn_iq4nl_smmla = dn_iq4nl_smmla;
                sc.need_q80_dn = q4_fmt_uses_q80(L->tdown, FF);
                sc.fused_single = fused_single;
                const int use_det = (q4->det_reduce && track_r2s && q4->thr_acc != NULL);
                sc.det_reduce = use_det;
                sc.thr_out = thr_out;
                sc.slot_out = q4->thr_acc;
                if (!fused_single || n_multi > 0) {
                    sc.phase = 0; atomic_store(&sc.next_job, 0);
                    tripi_v4_parallel(q4->rt, q4_moe_sm_task, &sc);
                    sc.phase = 1;
                    tripi_v4_parallel(q4->rt, q4_moe_sm_task, &sc);
                }
                sc.phase = 2; atomic_store(&sc.next_job, 0);
                int nt_sm = tripi_v4_parallel_nt(q4->rt, q4_moe_sm_task, &sc);
                if (use_stream) tripi_stream_release_batch(q4->stream_store, sm_views, n_act);
                if (use_det) {
                    Q4MoeSlotReduceCtx rc = { q4->thr_acc, rank_to_slot, out_accum, n, H, TOPK };
                    if (n * H >= 2048 && nt_sm > 1) tripi_v4_parallel(q4->rt, q4_moe_slot_reduce_task, &rc);
                    else                            q4_moe_slot_reduce_task(0, 1, &rc);
                } else {
                    for (int tid = 0; tid < nt_sm; tid++) {
                        v4_add_vec_f32(out_accum, thr_out + (size_t)tid * (size_t)n * (size_t)H, n * H);
                    }
                }
                if (shexp_computed)     q4_accum_shared_expert(q4, L, h_in, n, out_accum);
                else if (overlap_shexp) q4_add_shared_expert(q4, L, h_in, n, out_accum);
                return;
            }
        }
    }

    // Route-count-aware LPT expert scheduling (or double-buffered waves when streaming)
    int32_t act_exps[512];
    int n_act = 0;
    for (int e = exp_lo; e < exp_hi; e++) {
        if (exp_off[e + 1] > exp_off[e]) act_exps[n_act++] = e;
    }

    const int batch_det = (q4->det_reduce && track_r2s && total <= Q4_SM_MAX_SLOTS && q4->thr_acc != NULL);

    if (use_stream) {
        if (!q4->views_by_e) { q4->last_io_error = -ENOMEM; return; }
        TriPiStreamStats st_info;
        tripi_stream_get_stats(q4->stream_store, &st_info);
        int bypass = (n >= 16) ? q4->stream_prefill_bypass : 0;
        int cap = bypass ? st_info.staging_slots : st_info.arena_slots;
        int wave_w = (cap >= 4) ? (cap / 2) : 1;
        if (st_info.active_backend == TRIPI_STREAM_IO_MMAP_MADVISE) wave_w = n_act;
        if (wave_w > 32) wave_w = 32;
        if (wave_w < 1) wave_w = 1;

        TriPiExpertView wviews[2][32];
        TriPiExpertView *views_by_e = q4->views_by_e;
        int cur_buf = 0;
        int first_n = (n_act < wave_w) ? n_act : wave_w;
        int brc = tripi_stream_begin_batch(q4->stream_store, li, act_exps, first_n, bypass, wviews[cur_buf], NULL);
        if (brc != 0) { q4->last_io_error = brc; return; }
        int shexp_computed = 0;
        if (overlap_shexp) {
            q4_compute_shared_expert(q4, L, h_in, n);
            shexp_computed = 1;
            overlap_shexp = 0;
        }
        for (int off = 0; off < n_act; off += wave_w) {
            int wn = (n_act - off < wave_w) ? (n_act - off) : wave_w;
            int next_off = off + wave_w;
            int next_n = (next_off < n_act) ? ((n_act - next_off < wave_w) ? (n_act - next_off) : wave_w) : 0;
            int next_buf = cur_buf ^ 1;
            if (next_n > 0) {
                int nbrc = tripi_stream_begin_batch(q4->stream_store, li, act_exps + next_off, next_n, bypass, wviews[next_buf], NULL);
                if (nbrc != 0) {
                    q4->last_io_error = nbrc;
                    tripi_stream_release_batch(q4->stream_store, wviews[cur_buf], wn);
                    return;
                }
            }
            int wrc = tripi_stream_wait_batch(q4->stream_store, wviews[cur_buf], wn);
            if (wrc != 0) {
                q4->last_io_error = wrc;
                tripi_stream_release_batch(q4->stream_store, wviews[cur_buf], wn);
                if (next_n > 0) {
                    (void)tripi_stream_wait_batch(q4->stream_store, wviews[next_buf], next_n);
                    tripi_stream_release_batch(q4->stream_store, wviews[next_buf], next_n);
                }
                return;
            }
            for (int i = 0; i < wn; i++) views_by_e[act_exps[off + i]] = wviews[cur_buf][i];

            Q4MoeBatchCtx bc;
            bc.q4 = q4; bc.L = L; bc.exp_off = exp_off; bc.exp_tok = exp_tok; bc.exp_wt = exp_wt;
            bc.act_exps = act_exps + off; bc.n_act = wn; bc.views_by_e = views_by_e;
            bc.exp_lo = exp_lo; bc.exp_hi = exp_hi; bc.n_tok = n; bc.m_in = h_in; bc.thr_out = thr_out;
            bc.slot_out = batch_det ? q4->thr_acc : NULL;
            bc.det_static = (!batch_det && q4->det_reduce) ? 1 : 0;
            atomic_store(&bc.next_e, 0);
            int nt_wave = tripi_v4_parallel_nt(q4->rt, q4_moe_batch_task, &bc);

            if (!batch_det) {
                if (n >= 16 && nt_wave > 1) {
                    Q4MoeReduceCtx rdc = { thr_out, out_accum, n * H, nt_wave };
                    tripi_v4_parallel(q4->rt, q4_moe_reduce_task, &rdc);
                } else {
                    for (int tid = 0; tid < nt_wave; tid++) {
                        v4_add_vec_f32(out_accum, thr_out + (size_t)tid * (size_t)n * (size_t)H, n * H);
                    }
                }
            }
            tripi_stream_release_batch(q4->stream_store, wviews[cur_buf], wn);
            cur_buf = next_buf;
        }
        if (batch_det) {
            Q4MoeSlotReduceCtx rc = { q4->thr_acc, rank_to_slot, out_accum, n, H, TOPK };
            if (n * H >= 2048 && nt > 1) tripi_v4_parallel(q4->rt, q4_moe_slot_reduce_task, &rc);
            else                         q4_moe_slot_reduce_task(0, 1, &rc);
        }
        if (shexp_computed) q4_accum_shared_expert(q4, L, h_in, n, out_accum);
        return;
    }

    if (q4->moe_lpt) {
        for (int i = 1; i < n_act; i++) {
            int ke = act_exps[i];
            int kc = exp_off[ke + 1] - exp_off[ke];
            int j = i - 1;
            while (j >= 0 && (exp_off[act_exps[j] + 1] - exp_off[act_exps[j]]) < kc) {
                act_exps[j + 1] = act_exps[j];
                j--;
            }
            act_exps[j + 1] = ke;
        }
    }

    Q4MoeBatchCtx bc;
    bc.q4 = q4; bc.L = L; bc.exp_off = exp_off; bc.exp_tok = exp_tok; bc.exp_wt = exp_wt;
    bc.act_exps = act_exps; bc.n_act = n_act; bc.views_by_e = NULL;
    bc.exp_lo = exp_lo; bc.exp_hi = exp_hi; bc.n_tok = n; bc.m_in = h_in; bc.thr_out = thr_out;
    bc.slot_out = batch_det ? q4->thr_acc : NULL;
    bc.det_static = (!batch_det && q4->det_reduce) ? 1 : 0;
    atomic_store(&bc.next_e, 0);
    int nt_batch = tripi_v4_parallel_nt(q4->rt, q4_moe_batch_task, &bc);

    if (batch_det) {
        Q4MoeSlotReduceCtx rc = { q4->thr_acc, rank_to_slot, out_accum, n, H, TOPK };
        if (n * H >= 2048 && nt_batch > 1) tripi_v4_parallel(q4->rt, q4_moe_slot_reduce_task, &rc);
        else                               q4_moe_slot_reduce_task(0, 1, &rc);
    } else if (n >= 16 && nt_batch > 1) {
        Q4MoeReduceCtx rdc = { thr_out, out_accum, n * H, nt_batch };
        tripi_v4_parallel(q4->rt, q4_moe_reduce_task, &rdc);
    } else {
        for (int tid = 0; tid < nt_batch; tid++) {
            v4_add_vec_f32(out_accum, thr_out + (size_t)tid * (size_t)n * (size_t)H, n * H);
        }
    }
    if (overlap_shexp) q4_add_shared_expert(q4, L, h_in, n, out_accum);
}

static void q4_run_moe_experts(
    TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, const float *h_in, int n,
    const int32_t *top_ids, const float *top_wts,
    int exp_lo, int exp_hi, float *out_accum
) {
    q4_run_moe_experts_ex(q4, L, h_in, n, top_ids, top_wts, exp_lo, exp_hi, out_accum, 0);
}

typedef struct {
    const float *shexp_gate_inp;
    const float *h_in;
    const float *o_buf;
    float       *out_accum;
    int          n, H;
} Q4ShexpAccCtx;

static void q4_shexp_acc_task(int tid, int nt, void *p) {
    Q4ShexpAccCtx *c = (Q4ShexpAccCtx *)p;
    const int H = c->H;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    for (int t = t0; t < t1; t++) {
        const float *ht = c->h_in + (size_t)t * (size_t)H;
        float sg = 1.0f;
        if (c->shexp_gate_inp) {
            float dot = q4_dot_f32_1row(c->shexp_gate_inp, ht, H);
            sg = 1.0f / (1.0f + expf(-dot));
        }
        v4_add_vec_scaled_f32(c->out_accum + (size_t)t * (size_t)H, c->o_buf + (size_t)t * (size_t)H, H, sg);
    }
}

static void q4_compute_shared_expert(TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, const float *h_in, int n) {
    if (L->shexp_ff <= 0) return;
    const int H = q4->spec.H, sff = L->shexp_ff;
    const uint8_t *wg = q4_use_pf(n, L->wshexp_gate_pf, L->tshexp_gate_pf) ? L->wshexp_gate_pf : L->wshexp_gate;
    const int      tg = q4_use_pf(n, L->wshexp_gate_pf, L->tshexp_gate_pf) ? L->tshexp_gate_pf : L->tshexp_gate;
    const uint8_t *wu = q4_use_pf(n, L->wshexp_up_pf,   L->tshexp_up_pf)   ? L->wshexp_up_pf   : L->wshexp_up;
    const int      tu = q4_use_pf(n, L->wshexp_up_pf,   L->tshexp_up_pf)   ? L->tshexp_up_pf   : L->tshexp_up;
    const uint8_t *wd = q4_use_pf(n, L->wshexp_down_pf, L->tshexp_down_pf) ? L->wshexp_down_pf : L->wshexp_down;
    const int      td = q4_use_pf(n, L->wshexp_down_pf, L->tshexp_down_pf) ? L->tshexp_down_pf : L->tshexp_down;
    const int l_idx = (q4->layers && L >= q4->layers) ? (int)(L - q4->layers) : -1;
    v4_linear_batch(q4->rt, &q4->abuf, wg, tg, sff, H, n, h_in, q4->sh_gate, sff);
    v4_linear_batch(q4->rt, &q4->abuf, wu, tu, sff, H, n, h_in, q4->sh_up,   sff);
    if (l_idx >= 0 && l_idx < q4->spec.nl) {
        v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l_idx, TRIPI_LORA_SHEXP_GATE, h_in, H, n, q4->sh_gate, sff);
        v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l_idx, TRIPI_LORA_SHEXP_UP,   h_in, H, n, q4->sh_up,   sff);
    }
    v4_swiglu_batch(q4->rt, NULL, q4->sh_gate, q4->sh_up, q4->sh_gate, n, sff, 0);
    v4_linear_batch(q4->rt, &q4->abuf, wd, td, H, sff, n, q4->sh_gate, q4->o_buf, H);
    if (l_idx >= 0 && l_idx < q4->spec.nl) {
        v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l_idx, TRIPI_LORA_SHEXP_DOWN, q4->sh_gate, sff, n, q4->o_buf, H);
    }
}

static void q4_accum_shared_expert(TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, const float *h_in, int n, float *out_accum) {
    if (L->shexp_ff <= 0) return;
    Q4ShexpAccCtx ac = { L->shexp_gate_inp, h_in, q4->o_buf, out_accum, n, q4->spec.H };
    if (n >= 8 && q4_active_nt(q4) > 1) tripi_v4_parallel(q4->rt, q4_shexp_acc_task, &ac);
    else                                q4_shexp_acc_task(0, 1, &ac);
}

static void q4_add_shared_expert(TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, const float *h_in, int n, float *out_accum) {
    if (L->shexp_ff <= 0) return;
    q4_compute_shared_expert(q4, L, h_in, n);
    q4_accum_shared_expert(q4, L, h_in, n, out_accum);
}

// ----------------------------------------------------------------------------
// Trunk Forward Chunk (prefill, M=1 step, multi-row verify)
// ----------------------------------------------------------------------------
static void q4_forward_chunk_ex(TriPiV4Q4 *q4, const int32_t *ids, const float *embeds_opt, int n, int pos0) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk(q4);
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    // 1. Token embedding (or multimodal override) -> replicate into HC streams + record tok_hist
    for (int t = 0; t < n; t++) {
        if (pos0 + t < s->tmax) q4->tok_hist[pos0 + t] = ids ? ids[t] : 0;
        float *x0 = q4->X_buf + (size_t)t * (size_t)D;
        if (embeds_opt) {
            memcpy(x0, embeds_opt + (size_t)t * (size_t)H, (size_t)H * sizeof(float));
        } else {
            tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H, x0);
        }
        for (int st = 1; st < HC; st++) {
            memcpy(x0 + (size_t)st * (size_t)H, x0, (size_t)H * sizeof(float));
        }
    }

    int32_t *top_ids = q4->top_ids_buf;
    float   *top_wts = q4->top_wts_buf;
    if (!top_ids || !top_wts || n * TOPK > q4->max_pf * 32) { q4->last_io_error = -ENOMEM; return; }

    for (int l = 0; l < s->nl; l++) {
        // Optional DFlash2 aux capture: exact stream_mean(X) at layer input l
        if (q4->n_aux > 0 && q4->aux_buf) {
            for (int ai = 0; ai < q4->n_aux; ai++) {
                if (q4->aux_layers[ai] == l) {
                    const float inv_hc = 1.0f / (float)HC;
                    for (int t = 0; t < n; t++) {
                        const float *Xt = q4->X_buf + (size_t)t * (size_t)D;
                        float *dst = q4->aux_buf + ((size_t)t * (size_t)q4->n_aux + (size_t)ai) * (size_t)H;
                        for (int j = 0; j < H; j++) {
                            float sm = Xt[j];
                            for (int st = 1; st < HC; st++) sm += Xt[(size_t)st * (size_t)H + (size_t)j];
                            dst[j] = sm * inv_hc;
                        }
                    }
                }
            }
        }

        const TriPiV4Q4Layer *L = &q4->layers[l];

        // Layer-1 PLE
        if (L->is_ple) {
            q4_ple_apply(q4, L, q4->X_buf, n, pos0);
            if (q4->last_io_error != 0) break;
        }

        // Pre-attention HC mix
        const uint8_t *adi = q4_use_pf(n, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->hc_attn_di_pf : L->hc_attn_di;
        const int     tadi = q4_use_pf(n, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->t_hc_attn_di_pf : L->t_hc_attn_di;
        const uint8_t *aup = q4_use_pf(n, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->hc_attn_up_pf : L->hc_attn_up;
        const int     taup = q4_use_pf(n, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->t_hc_attn_up_pf : L->t_hc_attn_up;
        q4_hc_mix(q4, q4->X_buf, n, L->hc_attn_norm, adi, tadi, L->hc_attn_down, L->t_hc_attn_down,
                  L->hc_attn_inject, L->t_hc_attn_inject, aup, taup, 1, q4->h_buf, q4->hc_inj);
        if (q4->last_io_error != 0) break;

        // Token mixer (GDN or QSA Full Attention)
        if (L->is_recr) q4_run_gdn_layer(q4, l, L, q4->h_buf, n, pos0, q4->o_buf);
        else            q4_run_qsa_layer(q4, l, L, q4->h_buf, n, pos0, q4->o_buf);
        if (q4->last_io_error != 0) break;

        // Post-attention HC combine
        q4_hc_combine(q4, q4->X_buf, q4->o_buf, q4->hc_inj, n);

        // Pre-FFN HC mix
        const uint8_t *fdi = q4_use_pf(n, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->hc_ffn_di_pf : L->hc_ffn_di;
        const int     tfdi = q4_use_pf(n, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->t_hc_ffn_di_pf : L->t_hc_ffn_di;
        const uint8_t *fup = q4_use_pf(n, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->hc_ffn_up_pf : L->hc_ffn_up;
        const int     tfup = q4_use_pf(n, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->t_hc_ffn_up_pf : L->t_hc_ffn_up;
        q4_hc_mix(q4, q4->X_buf, n, L->hc_ffn_norm, fdi, tfdi, L->hc_ffn_down, L->t_hc_ffn_down,
                  L->hc_ffn_inject, L->t_hc_ffn_inject, fup, tfup, 1, q4->h_buf, q4->hc_inj);
        if (q4->last_io_error != 0) break;

        // 256E/512E MoE + Gated Shared Expert
        q4_route_tokens(q4, L, q4->h_buf, n, top_ids, top_wts);

        if (q4->stream_policy && n == 1 && !q4->in_verify) {
            TriPiRouteEvent rev = { l, pos0, TOPK, 1, top_ids, top_wts, q4->cur_ple_h3 };
            tripi_stream_policy_observe_route(q4->stream_policy, &rev);
        }

        if (q4->stream_store && q4->stream_prefetch_mode > 0 && n == 1 && !q4->in_verify && q4->last_pred_cnt) {
            int pc = q4->last_pred_cnt[l];
            if (pc > 0) {
                const int32_t *pids = q4->last_pred_ids + (size_t)l * 32u;
                q4->pf_pred_total += (uint64_t)pc;
                q4->pf_actual_total += (uint64_t)TOPK;
                for (int pi = 0; pi < pc; pi++) {
                    for (int k = 0; k < TOPK; k++) {
                        if (pids[pi] == top_ids[k]) { q4->pf_pred_hits++; break; }
                    }
                }
                q4->last_pred_cnt[l] = 0;
            }
        }

        if (q4->trace_fp && l < s->nl && !q4->spec_exact_replay) {
            int trace_n = (q4->in_verify && q4->spec_keep_rows >= 2 && q4->spec_keep_rows < n)
                        ? q4->spec_keep_rows : n;
            int32_t early_next[32];
            int have_early = 0;
            if (l + 1 < s->nl && trace_n <= 8) {
                int32_t tmp_ids[8 * 32];
                float   tmp_wts[8 * 32];
                q4_route_tokens(q4, &q4->layers[l + 1], q4->h_buf, trace_n, tmp_ids, tmp_wts);
                for (int t = 0; t < trace_n; t++) {
                    int32_t rec_hdr[4] = { l, pos0 + t, (pos0 + t < s->tmax) ? q4->tok_hist[pos0 + t] : -1, TOPK };
                    uint64_t h3 = q4->cur_ple_h3;
                    fwrite(rec_hdr, sizeof(int32_t), 4, q4->trace_fp);
                    fwrite(&h3, sizeof(uint64_t), 1, q4->trace_fp);
                    fwrite(top_ids + (size_t)t * (size_t)TOPK, sizeof(int32_t), (size_t)TOPK, q4->trace_fp);
                    fwrite(tmp_ids + (size_t)t * (size_t)TOPK, sizeof(int32_t), (size_t)TOPK, q4->trace_fp);
                }
                have_early = 1;
            }
            if (!have_early) {
                for (int k = 0; k < TOPK && k < 32; k++) early_next[k] = -1;
                for (int t = 0; t < trace_n; t++) {
                    int32_t rec_hdr[4] = { l, pos0 + t, (pos0 + t < s->tmax) ? q4->tok_hist[pos0 + t] : -1, TOPK };
                    uint64_t h3 = q4->cur_ple_h3;
                    fwrite(rec_hdr, sizeof(int32_t), 4, q4->trace_fp);
                    fwrite(&h3, sizeof(uint64_t), 1, q4->trace_fp);
                    fwrite(top_ids + (size_t)t * (size_t)TOPK, sizeof(int32_t), (size_t)TOPK, q4->trace_fp);
                    fwrite(early_next, sizeof(int32_t), (size_t)TOPK, q4->trace_fp);
                }
            }
        }

        if (q4->prev_top_ids && n == 1 && !q4->in_verify) {
            if (q4->trans_top && !q4->trans_loaded_file && l > 0 && q4->prev_top_valid[l - 1]) {
                const int32_t *prev_l = q4->prev_top_ids + (size_t)(l - 1) * 32u;
                int e_prev = prev_l[0];
                if (e_prev >= 0 && e_prev < s->NE) {
                    int16_t *dst_t = q4->trans_top + ((size_t)(l - 1) * (size_t)s->NE + (size_t)e_prev) * 4u;
                    for (int k = 0; k < 4 && k < TOPK; k++) dst_t[k] = (int16_t)top_ids[k];
                }
            }
            memcpy(q4->prev_top_ids + (size_t)l * 32u, top_ids, (size_t)TOPK * sizeof(int32_t));
            q4->prev_top_valid[l] = 1;
            if (q4->ple_route_ids && l >= 1 && TOPK <= 16) {
                uint32_t slot = (uint32_t)(q4->cur_ple_h3 & 4095u);
                uint32_t tag  = (uint32_t)(q4->cur_ple_h3 >> 12);
                size_t idx = (size_t)l * 4096u + slot;
                q4->ple_route_tag[idx] = tag;
                q4->ple_route_cnt[idx] = (uint16_t)TOPK;
                memcpy(q4->ple_route_ids + idx * 16u, top_ids, (size_t)TOPK * sizeof(int32_t));
            }
        }

        if (q4->in_verify && q4->spec_keep_rows >= 2 && q4->spec_keep_rows < n) {
            (void)tripi_spec_moe_skip_tail_strided(n, TOPK, TOPK, q4->spec_keep_rows, top_ids, top_wts);
        }
        if (q4->in_verify && q4->stream_store != NULL && n >= 2 &&
            tripi_spec_moe_prune_allowed(q4->spec_keep_rows,
                                         tripi_spec_moe_mask_enabled() || tripi_spec_moe_mask_mtp_enabled(),
                                         q4->spec_exact_replay) &&
            tripi_moe_prune_mode_from_env() != TRIPI_MOE_PRUNE_OFF) {
            TriPiMoePruneConfig pcfg = tripi_moe_prune_config_from_env(TOPK);
            (void)tripi_moe_prune_strided(n, TOPK, TOPK, s->NE, top_ids, top_wts, &pcfg, NULL);
        }

        int q4_sh_lora = (v4_lora_rt_has(&q4->lora, l, TRIPI_LORA_SHEXP_GATE) ||
                          v4_lora_rt_has(&q4->lora, l, TRIPI_LORA_SHEXP_UP) ||
                          v4_lora_rt_has(&q4->lora, l, TRIPI_LORA_SHEXP_DOWN));
        int gpu_sh = (q4->gpu_sh_submit && q4->gpu_sh_wait_add && L->shexp_ff > 0 && !q4_sh_lora &&
                      n >= q4->gpu_sh_min_m && n <= q4->gpu_sh_max_m &&
                      q4->gpu_sh_submit(l, q4->h_buf, n) == 0);
        memset(q4->moe_out, 0, (size_t)n * (size_t)H * sizeof(float));
        if (!gpu_sh && q4->stream_store != NULL) {
            q4_run_moe_experts_ex(q4, L, q4->h_buf, n, top_ids, top_wts, 0, s->NE, q4->moe_out, 1);
        } else {
            q4_run_moe_experts_ex(q4, L, q4->h_buf, n, top_ids, top_wts, 0, s->NE, q4->moe_out, 0);
            if (gpu_sh) {
                if (q4->gpu_sh_wait_add(n, q4->moe_out) != 0) {
                    fprintf(stderr, "tripi_v4_qwen4: GPU shared-expert wait failed; disabling GPU shared-expert and falling back to CPU\n");
                    q4->gpu_sh_submit   = NULL;
                    q4->gpu_sh_wait_add = NULL;
                    q4_add_shared_expert(q4, L, q4->h_buf, n, q4->moe_out);
                }
            } else {
                q4_add_shared_expert(q4, L, q4->h_buf, n, q4->moe_out);
            }
        }
        if (q4->last_io_error != 0) break;

        // Post-FFN HC combine
        q4_hc_combine(q4, q4->X_buf, q4->moe_out, q4->hc_inj, n);

        // Next-layer speculative expert prefetch
        if (q4->stream_store && q4->stream_prefetch_mode > 0 && n == 1 && !q4->in_verify && l + 1 < s->nl) {
            int32_t pred[32];
            int n_pred = 0;
            if (q4->stream_prefetch_mode == 1 || q4->stream_prefetch_mode == 3) {
                int32_t e_ids[32];
                float   e_wts[32];
                q4_route_tokens(q4, &q4->layers[l + 1], q4->h_buf, 1, e_ids, e_wts);
                for (int k = 0; k < TOPK && n_pred < 32; k++) pred[n_pred++] = e_ids[k];
            }
            if (q4->stream_prefetch_mode == 2 || q4->stream_prefetch_mode == 3) {
                const int32_t *src_p = NULL;
                int src_n = 0;
                if (q4->ple_route_ids && l + 1 >= 1) {
                    uint32_t slot = (uint32_t)(q4->cur_ple_h3 & 4095u);
                    uint32_t tag  = (uint32_t)(q4->cur_ple_h3 >> 12);
                    size_t idx = (size_t)(l + 1) * 4096u + slot;
                    if (q4->ple_route_cnt[idx] > 0 && q4->ple_route_tag[idx] == tag) {
                        src_p = q4->ple_route_ids + idx * 16u;
                        src_n = q4->ple_route_cnt[idx];
                    }
                }
                if (!src_p && q4->prev_top_valid && q4->prev_top_valid[l + 1]) {
                    src_p = q4->prev_top_ids + (size_t)(l + 1) * 32u;
                    src_n = TOPK;
                }
                for (int k = 0; k < src_n && n_pred < 32; k++) {
                    int dup = 0;
                    for (int j = 0; j < n_pred; j++) if (pred[j] == src_p[k]) { dup = 1; break; }
                    if (!dup) pred[n_pred++] = src_p[k];
                }
            }
            if (q4->stream_prefetch_mode == 4 && q4->trans_top) {
                for (int k = 0; k < TOPK && n_pred < 16; k++) {
                    int e = top_ids[k];
                    if (e < 0 || e >= s->NE) continue;
                    const int16_t *trow = q4->trans_top + ((size_t)l * (size_t)s->NE + (size_t)e) * 4u;
                    for (int m = 0; m < 4 && n_pred < 16; m++) {
                        int pe = trow[m];
                        if (pe < 0 || pe >= s->NE) continue;
                        int dup = 0;
                        for (int j = 0; j < n_pred; j++) if (pred[j] == pe) { dup = 1; break; }
                        if (!dup) pred[n_pred++] = pe;
                    }
                }
            }
            if (n_pred > 0 && q4->stream_policy) {
                TriPiStreamStats ss;
                tripi_stream_get_stats(q4->stream_store, &ss);
                tripi_stream_policy_sync_stats(q4->stream_policy, &ss, tripi_stream_recent_io_stall_frac(q4->stream_store));
                TriPiPrefetchCandidate cands[32], adm[32];
                float base_p = (q4->stream_prefetch_mode == 1) ? 0.78f
                             : (q4->stream_prefetch_mode == 4 ? 0.55f : 0.62f);
                int nc = 0;
                for (int pi = 0; pi < n_pred; pi++) {
                    if (tripi_stream_is_resident(q4->stream_store, l + 1, pred[pi])) continue;
                    cands[nc].target_layer   = l + 1;
                    cands[nc].expert_id      = pred[pi];
                    cands[nc].lookahead_dist = 1;
                    cands[nc].est_prob       = base_p;
                    nc++;
                }
                int na = (nc > 0) ? tripi_stream_policy_admit(q4->stream_policy, cands, nc, adm, 32) : 0;
                if (na > 0) {
                    int32_t adm_ids[32];
                    for (int pi = 0; pi < na; pi++) adm_ids[pi] = adm[pi].expert_id;
                    if (q4->last_pred_ids) {
                        memcpy(q4->last_pred_ids + (size_t)(l + 1) * 32u, adm_ids, (size_t)na * sizeof(int32_t));
                        q4->last_pred_cnt[l + 1] = na;
                    }
                    tripi_stream_prefetch(q4->stream_store, l + 1, adm_ids, na, 1);
                } else if (q4->last_pred_cnt) {
                    q4->last_pred_cnt[l + 1] = 0;
                }
            } else if (n_pred > 0) {
                if (q4->last_pred_ids) {
                    memcpy(q4->last_pred_ids + (size_t)(l + 1) * 32u, pred, (size_t)n_pred * sizeof(int32_t));
                    q4->last_pred_cnt[l + 1] = n_pred;
                }
                tripi_stream_prefetch(q4->stream_store, l + 1, pred, n_pred, 1);
            }
        }
    }

    q4->last_n = n;
}

static inline void q4_forward_chunk(TriPiV4Q4 *q4, const int32_t *ids, int n, int pos0) {
    q4_forward_chunk_ex(q4, ids, NULL, n, pos0);
}

static inline void q4_collapse_head_rows(TriPiV4Q4 *q4, const float *X_rows, int n, float *out_h_final) {
    const TriPiV4Q4Spec *s = &q4->spec;
    q4_hc_mix(q4, X_rows, n, s->hc_head_norm, NULL, 0, s->hc_head_down, s->t_hc_head_down,
              NULL, 0, s->hc_head_up, s->t_hc_head_up, 0, out_h_final, NULL);
}


// ----------------------------------------------------------------------------
// Public Qwen4 Lifecycle, KV Config & LoRA APIs
// ----------------------------------------------------------------------------
int tripi_v4_q4_get_kv_type(const TriPiV4Q4 *q4) {
    return (q4 && q4->active) ? q4->kv_type : -1;
}

uint64_t tripi_v4_q4_get_kv_bytes(const TriPiV4Q4 *q4) {
    if (!q4 || !q4->active) return 0;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, q4->kv_type);
    const size_t idx_raw_bytes = (size_t)Q4_IDX_RAW_RING * (size_t)s->idx_hd * sizeof(float);
    uint64_t total = 0;
    for (int l = 0; l < n_all; l++) {
        if (q4->k_cache[l] && q4->v_cache[l]) {
            total += (uint64_t)s->tmax * (uint64_t)kv_rb * 2ULL;
        }
        if (q4->idx_k_raw[l]) total += (uint64_t)idx_raw_bytes;
        if (q4->idx_k_pool[l]) {
            const int kp_div = q4_spec_layer_kpool(s, q4->layers, n_all, l);
            const size_t idx_pool_bytes = (size_t)(s->tmax / kp_div + 2) * (size_t)s->idx_hd * sizeof(float);
            total += (uint64_t)idx_pool_bytes;
        }
    }
    return total;
}

int tripi_v4_q4_configure_kv(TriPiV4Q4 *q4, int kv_type) {
    if (kv_type != 0 && kv_type != 1) return -2;
    if (!q4 || !q4->active) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (kv_type == 1 && (s->HD % 32) != 0) return -3;
    if (kv_type == q4->kv_type) return 0;
    tripi_v4_q4_slot_free_all(q4);
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, kv_type);
    const size_t kv_bytes = (size_t)s->tmax * kv_rb;
    uint8_t **new_k = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
    uint8_t **new_v = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
    if (!new_k || !new_v) {
        free(new_k);
        free(new_v);
        return -4;
    }
    size_t new_mb = 0u;
    for (int l = 0; l < n_all; l++) {
        if (!q4->k_cache[l]) continue;
        size_t mb_k = 0u, mb_v = 0u;
        uint8_t *nk = (uint8_t *)tripi_anon_kv_alloc(kv_bytes, &mb_k);
        uint8_t *nv = (uint8_t *)tripi_anon_kv_alloc(kv_bytes, &mb_v);
        if (!nk || !nv) {
            tripi_anon_kv_free(nk, mb_k);
            tripi_anon_kv_free(nv, mb_v);
            for (int j = 0; j < l; j++) {
                tripi_anon_kv_free(new_k[j], new_mb);
                tripi_anon_kv_free(new_v[j], new_mb);
            }
            free(new_k);
            free(new_v);
            return -4;
        }
        new_mb = mb_k;
        new_k[l] = nk;
        new_v[l] = nv;
    }
    const size_t old_mb = q4->kv_map_bytes;
    for (int l = 0; l < n_all; l++) {
        if (!q4->k_cache[l]) continue;
        tripi_anon_kv_free(q4->k_cache[l], old_mb);
        tripi_anon_kv_free(q4->v_cache[l], old_mb);
        q4->k_cache[l] = new_k[l];
        q4->v_cache[l] = new_v[l];
    }
    free(new_k);
    free(new_v);
    q4->kv_map_bytes = new_mb;
    q4->kv_type = kv_type;
    return 0;
}

static void q4_free_partial(TriPiV4Q4 *q4) {
    if (!q4) return;
    tripi_v4_q4_slot_free_all(q4);
    const int n_all = q4->spec.nl + (q4->spec.has_mtp ? 1 : 0);
    for (int l = 0; l < n_all; l++) {
        if (q4->k_cache)        tripi_anon_kv_free(q4->k_cache[l], q4->kv_map_bytes);
        if (q4->v_cache)        tripi_anon_kv_free(q4->v_cache[l], q4->kv_map_bytes);
        if (q4->idx_k_raw)      free(q4->idx_k_raw[l]);
        if (q4->idx_k_pool)     free(q4->idx_k_pool[l]);
        if (q4->conv_state)     free(q4->conv_state[l]);
        if (q4->gdn_state)      free(q4->gdn_state[l]);
        if (q4->conv_snap)      free(q4->conv_snap[l]);
        if (q4->gdn_snap)       free(q4->gdn_snap[l]);
        if (q4->spec_conv_in)   free(q4->spec_conv_in[l]);
        if (q4->spec_gdn_qkv)   free(q4->spec_gdn_qkv[l]);
        if (q4->spec_gdn_alpha) free(q4->spec_gdn_alpha[l]);
        if (q4->spec_gdn_beta)  free(q4->spec_gdn_beta[l]);
        if (q4->router_bf16)    free(q4->router_bf16[l]);
    }
    free(q4->k_cache); free(q4->v_cache); free(q4->idx_k_raw); free(q4->idx_k_pool);
    free(q4->conv_state); free(q4->gdn_state); free(q4->conv_snap); free(q4->gdn_snap);
    free(q4->spec_conv_in); free(q4->spec_gdn_qkv); free(q4->spec_gdn_alpha); free(q4->spec_gdn_beta);
    free(q4->gdn_layers); free(q4->router_bf16);
    free(q4->ple_conv_state); free(q4->ple_conv_snap); free(q4->spec_ple_norm); free(q4->tok_hist);
    free(q4->rope_cos); free(q4->rope_sin);
    free(q4->X_buf); free(q4->N_buf); free(q4->hc_u); free(q4->hc_lo);
    free(q4->hc_gate); free(q4->hc_inj); free(q4->hc_inj_tmp);
    free(q4->h_buf); free(q4->o_buf); free(q4->moe_out);
    free(q4->router_logits); free(q4->moe_thr_out); free(q4->moe_exp_tok); free(q4->moe_exp_wt);
    free(q4->rank_to_slot); free(q4->moe_x_q8k); free(q4->moe_x_q80);
    free(q4->ple_emb); free(q4->ple_key); free(q4->ple_val);
    free(q4->ple_gated); free(q4->ple_normed); free(q4->ple_qnorm);
    free(q4->qg_buf); free(q4->q_buf); free(q4->k_buf); free(q4->v_buf);
    free(q4->attn_buf); free(q4->attn_gate); free(q4->idx_q_buf); free(q4->idx_k_buf);
    free(q4->gdn_qkvz); free(q4->gdn_qkv); free(q4->gdn_z); free(q4->gdn_ba);
    free(q4->gdn_alpha); free(q4->gdn_beta); free(q4->gdn_out);
    free(q4->sh_gate); free(q4->sh_up); free(q4->thr_acc); free(q4->mtp_X); free(q4->mtp_eh_in);
    free(q4->sm_mid_f32); free(q4->sm_mid_q8k); free(q4->sm_mid_q80);
    free(q4->sm_xq_h); free(q4->sm_xs_h); free(q4->sm_xm_h);
    free(q4->sm_xq_f); free(q4->sm_xs_f); free(q4->sm_xm_f);
    free(q4->prev_top_ids); free(q4->prev_top_valid); free(q4->last_pred_ids); free(q4->last_pred_cnt);
    free(q4->ple_route_ids); free(q4->ple_route_tag); free(q4->ple_route_cnt);
    free(q4->top_ids_buf); free(q4->top_wts_buf);
    free(q4->npu_etok); free(q4->npu_ek); free(q4->npu_ewt); free(q4->trans_top);
    free(q4->sm_views); free(q4->views_by_e);
    free(q4->qsa_sel_cells); free(q4->qsa_sel_cnt); free(q4->qsa_scores);
    free(q4->qsa_h_vals); free(q4->qsa_h_ids); free(q4->qsa_m1_sc);
    v4_moe_batch_scratch_free(&q4->batch_scratch);
    tripi_v4_fd_scratch_free(&q4->fd);
    free(q4->h_final_tmp); free(q4->mtp_e_tmp); free(q4->mtp_e_nrm); free(q4->mtp_h_nrm);
    if (q4->stream_policy) { tripi_stream_policy_destroy(q4->stream_policy); q4->stream_policy = NULL; }
    if (q4->trace_fp) { fclose(q4->trace_fp); q4->trace_fp = NULL; }
    v4_lora_rt_free(&q4->lora);
    free(q4->aux_buf);
    free(q4->layers);
    memset(q4, 0, sizeof(*q4));
}

int tripi_v4_q4_create_kv(TriPiRuntime *rt, const TriPiV4Q4Spec *spec, int kv_type, TriPiV4Q4 **out) {
    if (out) *out = NULL;
    if (!rt || !spec || !spec->layers || !out) return -1;
    if (kv_type != 0 && kv_type != 1) return -2;
    if (spec->nl <= 0 || spec->H <= 0 || spec->H > TRIPI_V4_MAX_K || (spec->H & 3) != 0) return -1;
    if (spec->HC <= 0 || spec->HC > 16 || (int64_t)spec->HC * (int64_t)spec->H > TRIPI_V4_MAX_K ||
        spec->HC_LR < 0 || spec->HC_LR > TRIPI_V4_MAX_K) return -1;
    if (spec->NE <= 0 || spec->NE > 512 || spec->TOPK <= 0 || spec->TOPK > 32 || spec->TOPK > spec->NE) return -1;
    if (spec->NH <= 0 || spec->NKV <= 0 || (spec->NH % spec->NKV) != 0 ||
        spec->HD <= 0 || (spec->HD & 7) != 0) return -1;
    if (kv_type == 1 && (spec->HD % 32) != 0) return -3;
    if (spec->NH > TRIPI_V4_MAX_K / spec->HD) return -1;
    if (spec->FF <= 0 || spec->FF > TRIPI_V4_MAX_K || spec->tmax <= 0 || spec->vocab <= 0) return -1;
    if (spec->rope_dim < 2 || (spec->rope_dim & 1) != 0 || spec->rope_dim > spec->HD) return -1;
    if (spec->ple_conv_k < 2 || spec->ple_ngram <= 0 || spec->ple_ngram > 4) return -1;
    if (spec->idx_kpool < 0 || spec->idx_kpool > Q4_IDX_RAW_RING) return -1;

    const int n_all = spec->nl + (spec->has_mtp ? 1 : 0);
    int has_recr = 0, has_attn = 0, has_ple = 0, has_qsa_idx = 0;
    for (int l = 0; l < n_all; l++) {
        if (spec->layers[l].is_recr) has_recr = 1;
        else has_attn = 1;
        if (spec->layers[l].is_ple) has_ple = 1;
        if (spec->layers[l].shexp_ff < 0 || spec->layers[l].shexp_ff > TRIPI_V4_MAX_K) return -1;
        if (spec->layers[l].qsa_kpool < 0 || spec->layers[l].qsa_kpool > Q4_IDX_RAW_RING) return -1;
        if (!spec->layers[l].is_recr && spec->layers[l].qsa_kpool > 0 && spec->layers[l].idx_k_w) has_qsa_idx = 1;
    }
    if (has_ple) {
        if (spec->ple_ngram < 2 || spec->ple_hpn <= 0 || (spec->ple_ngram - 1) * spec->ple_hpn > 32 ||
            spec->ple_head_dim <= 0 || spec->ple_row_bytes <= 0) return -1;
    }
    if (has_recr) {
        if (spec->gdn_dconv < 2) return -1;
        if (spec->gdn_nk <= 0 || spec->gdn_nv <= 0 || spec->gdn_dk <= 0 || spec->gdn_dv <= 0) return -1;
        int64_t gc64 = 2LL * (int64_t)spec->gdn_nk * (int64_t)spec->gdn_dk +
                       (int64_t)spec->gdn_nv * (int64_t)spec->gdn_dv;
        int64_t gz64 = (int64_t)spec->gdn_nv * (int64_t)spec->gdn_dv;
        if (gc64 <= 0 || gc64 > TRIPI_V4_MAX_K || gz64 <= 0 || gz64 > TRIPI_V4_MAX_K) return -1;
    } else if (spec->gdn_dconv < 1) {
        return -1;
    }
    if (has_attn && (spec->idx_hd < 0 || spec->idx_nh < 0)) return -1;
    if (has_qsa_idx && (spec->idx_hd <= 0 || spec->rope_dim > spec->idx_hd)) return -1;

    TriPiV4Q4 *q4 = (TriPiV4Q4 *)v4_aligned_calloc(sizeof(TriPiV4Q4));
    if (!q4) return -1;

    q4->rt     = rt;
    q4->spec   = *spec;
    q4->max_pf = 512;
    q4->kv_type = kv_type;

    // Cache env knobs once per handle (zero mutable globals)
    {
        const char *e;
        e = getenv("TRIPI_SM_DET_REDUCE");
        q4->det_reduce = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
        e = getenv("TRIPI_SM_FUSED_SINGLE");
        q4->fused_single = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
        e = getenv("TRIPI_MOE_LPT");
        q4->moe_lpt = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
        e = getenv("TRIPI_GDN_TILE");
        int gtile = (e && e[0]) ? atoi(e) : 0;
        if (gtile < 0) gtile = 0;
        if (gtile > 64) gtile = 64;
        if (gtile > 0 && (gtile & 1)) gtile &= ~1;
        q4->gdn_tile_rows = gtile;
        e = getenv("TRIPI_GDN_WY");
        q4->gdn_wy = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }

    q4->layers = (TriPiV4Q4Layer *)malloc((size_t)n_all * sizeof(TriPiV4Q4Layer));
    q4->gdn_layers = (int *)calloc((size_t)spec->nl, sizeof(int));
    if (!q4->layers || !q4->gdn_layers) goto fail;
    memcpy(q4->layers, spec->layers, (size_t)n_all * sizeof(TriPiV4Q4Layer));
    q4->spec.layers = q4->layers;
    q4->n_gdn_layers = 0;
    for (int l = 0; l < spec->nl; l++) {
        if (q4->layers[l].is_recr) q4->gdn_layers[q4->n_gdn_layers++] = l;
    }

    const int H = spec->H, HC = spec->HC, D = HC * H, LR = spec->HC_LR;
    const int NH = spec->NH, NKV = spec->NKV, HD = spec->HD, tmax = spec->tmax;
    const int NK = spec->gdn_nk, NV = spec->gdn_nv, DK = spec->gdn_dk, DV = spec->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV, gdn_z = NV * DV;
    const int idx_nh = spec->idx_nh, idx_hd = spec->idx_hd;
    const size_t kv_rb = v4_kv_row_bytes(NKV, HD, q4->kv_type);

    if (tripi_v4_fd_scratch_init(&q4->fd, TRIPI_V4_FD_MAX_SPLITS, NH, HD) != TRIPI_OK) goto fail;

    q4->k_cache        = (uint8_t  **)calloc((size_t)n_all, sizeof(uint8_t  *));
    q4->v_cache        = (uint8_t  **)calloc((size_t)n_all, sizeof(uint8_t  *));
    q4->idx_k_raw      = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->idx_k_pool     = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->conv_state     = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->gdn_state      = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->conv_snap      = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->gdn_snap       = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->spec_conv_in   = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->spec_gdn_qkv   = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->spec_gdn_alpha = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->spec_gdn_beta  = (float    **)calloc((size_t)n_all, sizeof(float    *));
    q4->router_bf16    = (uint16_t **)calloc((size_t)n_all, sizeof(uint16_t *));
    if (!q4->k_cache || !q4->v_cache || !q4->idx_k_raw || !q4->idx_k_pool ||
        !q4->conv_state || !q4->gdn_state || !q4->conv_snap || !q4->gdn_snap ||
        !q4->spec_conv_in || !q4->spec_gdn_qkv || !q4->spec_gdn_alpha || !q4->spec_gdn_beta ||
        !q4->router_bf16) {
        goto fail;
    }

    for (int l = 0; l < n_all; l++) {
        if (q4->layers[l].router_w && spec->NE > 0) {
            q4->router_bf16[l] = q4_try_pack_exact_bf16(q4->layers[l].router_w, (size_t)spec->NE * (size_t)H);
        }
        if (q4->layers[l].is_recr) {
            const size_t conv_bytes = (size_t)(spec->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
            const size_t gdn_bytes  = (size_t)NV * (size_t)DK * (size_t)DV * sizeof(float);
            q4->conv_state[l]     = (float *)v4_aligned_calloc(conv_bytes);
            q4->gdn_state[l]      = (float *)v4_aligned_calloc(gdn_bytes);
            q4->conv_snap[l]      = (float *)v4_aligned_calloc(conv_bytes);
            q4->gdn_snap[l]       = (float *)v4_aligned_calloc(gdn_bytes);
            q4->spec_conv_in[l]   = (float *)v4_aligned_calloc((size_t)16 * (size_t)gdn_c * sizeof(float));
            q4->spec_gdn_qkv[l]   = (float *)v4_aligned_calloc((size_t)16 * (size_t)gdn_c * sizeof(float));
            q4->spec_gdn_alpha[l] = (float *)v4_aligned_calloc((size_t)16 * (size_t)NV    * sizeof(float));
            q4->spec_gdn_beta[l]  = (float *)v4_aligned_calloc((size_t)16 * (size_t)NV    * sizeof(float));
            if (!q4->conv_state[l] || !q4->gdn_state[l] || !q4->conv_snap[l] || !q4->gdn_snap[l] ||
                !q4->spec_conv_in[l] || !q4->spec_gdn_qkv[l] || !q4->spec_gdn_alpha[l] || !q4->spec_gdn_beta[l]) {
                goto fail;
            }
        } else {
            const int kp_div = q4_spec_layer_kpool(spec, q4->layers, n_all, l);
            const size_t kv_bytes   = (size_t)tmax * kv_rb;
            const size_t raw_bytes  = (size_t)Q4_IDX_RAW_RING * (size_t)idx_hd * sizeof(float);
            const size_t pool_bytes = (size_t)(tmax / kp_div + 2) * (size_t)idx_hd * sizeof(float);
            size_t mb_k = 0u, mb_v = 0u;
            q4->k_cache[l]    = (uint8_t *)tripi_anon_kv_alloc(kv_bytes, &mb_k);
            q4->v_cache[l]    = (uint8_t *)tripi_anon_kv_alloc(kv_bytes, &mb_v);
            {
                size_t mb = mb_k ? mb_k : mb_v;
                if (mb > 0u) q4->kv_map_bytes = mb;
            }
            q4->idx_k_raw[l]  = (float   *)v4_aligned_alloc(raw_bytes > 0 ? raw_bytes : 64u);
            q4->idx_k_pool[l] = (float   *)v4_aligned_alloc(pool_bytes > 0 ? pool_bytes : 64u);
            if (!q4->k_cache[l] || !q4->v_cache[l] || !q4->idx_k_raw[l] || !q4->idx_k_pool[l]) {
                goto fail;
            }
            memset(q4->idx_k_raw[l],  0, raw_bytes > 0 ? raw_bytes : 64u);
            memset(q4->idx_k_pool[l], 0, pool_bytes > 0 ? pool_bytes : 64u);
        }
    }

    const int ple_hist = (spec->ple_conv_k - 1) * spec->ple_ngram;
    q4->ple_conv_state = (float   *)v4_aligned_calloc((size_t)ple_hist * (size_t)D * sizeof(float));
    q4->ple_conv_snap  = (float   *)v4_aligned_calloc((size_t)ple_hist * (size_t)D * sizeof(float));
    q4->spec_ple_norm  = (float   *)v4_aligned_calloc((size_t)16 * (size_t)D * sizeof(float));
    q4->tok_hist       = (int32_t *)v4_aligned_alloc((size_t)tmax * sizeof(int32_t));

    const int half = spec->rope_dim / 2;
    q4->rope_cos = (float *)v4_aligned_alloc((size_t)tmax * (size_t)half * sizeof(float));
    q4->rope_sin = (float *)v4_aligned_alloc((size_t)tmax * (size_t)half * sizeof(float));
    if (!q4->ple_conv_state || !q4->ple_conv_snap || !q4->spec_ple_norm || !q4->tok_hist ||
        !q4->rope_cos || !q4->rope_sin) {
        goto fail;
    }
    v4_build_rope_table(tmax, spec->rope_dim, spec->rope_theta, q4->rope_cos, q4->rope_sin);

    const size_t nb256_h = (size_t)((H + 255) / 256);
    const size_t nb32_h  = (size_t)((H + 31) / 32);
    q4->X_buf         = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)D * sizeof(float));
    q4->N_buf         = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)D * sizeof(float));
    q4->hc_u          = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)(LR + HC) * sizeof(float));
    q4->hc_lo         = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)(LR > 0 ? LR : 1) * sizeof(float));
    q4->hc_gate       = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)D * sizeof(float));
    q4->hc_inj        = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)HC * sizeof(float));
    q4->hc_inj_tmp    = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)HC * sizeof(float));
    q4->h_buf         = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)H * sizeof(float));
    q4->o_buf         = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)H * sizeof(float));
    q4->moe_out       = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)H * sizeof(float));
    q4->router_logits = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)spec->NE * sizeof(float));
    q4->moe_thr_out   = (float *)v4_aligned_alloc((size_t)TRIPI_V4_MAX_THREADS * (size_t)q4->max_pf * (size_t)H * sizeof(float));
    q4->moe_exp_tok   = (int32_t *)v4_aligned_alloc((size_t)q4->max_pf * 64u * sizeof(int32_t));
    q4->moe_exp_wt    = (float *)v4_aligned_alloc((size_t)q4->max_pf * 64u * sizeof(float));
    q4->rank_to_slot  = (int32_t *)v4_aligned_alloc(128u * 32u * sizeof(int32_t));
    q4->moe_x_q8k     = (TriPiQ8KBlock *)v4_aligned_alloc((size_t)q4->max_pf * nb256_h * sizeof(TriPiQ8KBlock));
    q4->moe_x_q80     = (TriPiQ80Block *)v4_aligned_alloc((size_t)q4->max_pf * nb32_h * sizeof(TriPiQ80Block));

    q4->ple_emb    = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)H * sizeof(float));
    q4->ple_key    = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)D * sizeof(float));
    q4->ple_val    = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)H * sizeof(float));
    q4->ple_gated  = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)D * sizeof(float));
    q4->ple_normed = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)D * sizeof(float));
    q4->ple_qnorm  = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)D * sizeof(float));

    q4->qg_buf    = (float *)v4_aligned_alloc((size_t)q4->max_pf * 2u * (size_t)NH * (size_t)HD * sizeof(float));
    q4->q_buf     = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    q4->k_buf     = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    q4->v_buf     = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    q4->attn_buf  = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    q4->attn_gate = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    q4->idx_q_buf = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)(idx_nh > 0 ? idx_nh : 1) * (size_t)(idx_hd > 0 ? idx_hd : 1) * sizeof(float));
    q4->idx_k_buf = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)(idx_hd > 0 ? idx_hd : 1) * sizeof(float));

    q4->gdn_qkvz  = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)((gdn_c + gdn_z) > 0 ? (gdn_c + gdn_z) : 1) * sizeof(float));
    q4->gdn_qkv   = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)(gdn_c > 0 ? gdn_c : 1) * sizeof(float));
    q4->gdn_z     = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)(gdn_z > 0 ? gdn_z : 1) * sizeof(float));
    q4->gdn_ba    = (float *)v4_aligned_alloc((size_t)q4->max_pf * 2u * (size_t)(NV > 0 ? NV : 1) * sizeof(float));
    q4->gdn_alpha = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)(NV > 0 ? NV : 1) * sizeof(float));
    q4->gdn_beta  = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)(NV > 0 ? NV : 1) * sizeof(float));
    q4->gdn_out   = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)(gdn_z > 0 ? gdn_z : 1) * sizeof(float));

    int max_sh_ff = spec->FF;
    for (int l = 0; l < n_all; l++) {
        if (spec->layers[l].shexp_ff > max_sh_ff) max_sh_ff = spec->layers[l].shexp_ff;
    }
    q4->sh_gate   = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)max_sh_ff * sizeof(float));
    q4->sh_up     = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)max_sh_ff * sizeof(float));
    q4->thr_acc   = (float *)v4_aligned_alloc((size_t)Q4_SM_MAX_SLOTS * (size_t)H * sizeof(float));
    q4->mtp_X     = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)D * sizeof(float));
    q4->mtp_eh_in = (float *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)HC * 2u * (size_t)H * sizeof(float));

    const size_t nb_ff_s   = (size_t)((spec->FF + 255) / 256);
    const size_t nb32_ff_s = (size_t)((spec->FF + 31) / 32);
    const size_t nb32_h_s  = (size_t)((H + 31) / 32);
    q4->sm_mid_f32 = (float *)v4_aligned_alloc((size_t)Q4_SM_MAX_SLOTS * (size_t)spec->FF * sizeof(float));
    q4->sm_mid_q8k = (TriPiQ8KBlock *)v4_aligned_alloc((size_t)Q4_SM_MAX_SLOTS * nb_ff_s * sizeof(TriPiQ8KBlock));
    q4->sm_mid_q80 = (TriPiQ80Block *)v4_aligned_alloc((size_t)Q4_SM_MAX_SLOTS * nb32_ff_s * sizeof(TriPiQ80Block));
    q4->sm_xq_h    = (int8_t *)v4_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * 2u * (size_t)H * sizeof(int8_t));
    q4->sm_xs_h    = (float *)v4_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * nb32_h_s * 4u * sizeof(float));
    q4->sm_xm_h    = (float *)v4_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * nb32_h_s * 4u * sizeof(float));
    q4->sm_xq_f    = (int8_t *)v4_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * 2u * (size_t)spec->FF * sizeof(int8_t));
    q4->sm_xs_f    = (float *)v4_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * nb32_ff_s * 4u * sizeof(float));
    q4->sm_xm_f    = (float *)v4_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * nb32_ff_s * 4u * sizeof(float));

    q4->prev_top_ids   = (int32_t *)calloc((size_t)spec->nl * 32u, sizeof(int32_t));
    q4->prev_top_valid = (int32_t *)calloc((size_t)spec->nl, sizeof(int32_t));
    q4->last_pred_ids  = (int32_t *)calloc((size_t)spec->nl * 32u, sizeof(int32_t));
    q4->last_pred_cnt  = (int32_t *)calloc((size_t)spec->nl, sizeof(int32_t));
    q4->top_ids_buf    = (int32_t *)v4_aligned_alloc((size_t)q4->max_pf * 32u * sizeof(int32_t));
    q4->top_wts_buf    = (float   *)v4_aligned_alloc((size_t)q4->max_pf * 32u * sizeof(float));
    q4->npu_etok       = (int32_t *)v4_aligned_alloc((size_t)q4->max_pf * 32u * sizeof(int32_t));
    q4->npu_ek         = (int32_t *)v4_aligned_alloc((size_t)q4->max_pf * 32u * sizeof(int32_t));
    q4->npu_ewt        = (float   *)v4_aligned_alloc((size_t)q4->max_pf * 32u * sizeof(float));
    q4->h_final_tmp    = (float   *)v4_aligned_alloc((size_t)H * sizeof(float));
    q4->mtp_e_tmp      = (float   *)v4_aligned_alloc((size_t)H * sizeof(float));
    q4->mtp_e_nrm      = (float   *)v4_aligned_alloc((size_t)H * sizeof(float));
    q4->mtp_h_nrm      = (float   *)v4_aligned_alloc((size_t)D * sizeof(float));

    if (!q4->X_buf || !q4->N_buf || !q4->hc_u || !q4->hc_lo || !q4->hc_gate || !q4->hc_inj || !q4->hc_inj_tmp ||
        !q4->h_buf || !q4->o_buf || !q4->moe_out || !q4->router_logits || !q4->moe_thr_out ||
        !q4->moe_exp_tok || !q4->moe_exp_wt || !q4->rank_to_slot || !q4->moe_x_q8k || !q4->moe_x_q80 ||
        !q4->ple_emb || !q4->ple_key || !q4->ple_val || !q4->ple_gated || !q4->ple_normed || !q4->ple_qnorm ||
        !q4->qg_buf || !q4->q_buf || !q4->k_buf || !q4->v_buf || !q4->attn_buf || !q4->attn_gate ||
        !q4->idx_q_buf || !q4->idx_k_buf ||
        !q4->gdn_qkvz || !q4->gdn_qkv || !q4->gdn_z || !q4->gdn_ba || !q4->gdn_alpha || !q4->gdn_beta || !q4->gdn_out ||
        !q4->sh_gate || !q4->sh_up || !q4->thr_acc || !q4->mtp_X || !q4->mtp_eh_in ||
        !q4->sm_mid_f32 || !q4->sm_mid_q8k || !q4->sm_mid_q80 ||
        !q4->sm_xq_h || !q4->sm_xs_h || !q4->sm_xm_h || !q4->sm_xq_f || !q4->sm_xs_f || !q4->sm_xm_f ||
        !q4->prev_top_ids || !q4->prev_top_valid || !q4->last_pred_ids || !q4->last_pred_cnt ||
        !q4->top_ids_buf || !q4->top_wts_buf || !q4->npu_etok || !q4->npu_ek || !q4->npu_ewt ||
        !q4->h_final_tmp || !q4->mtp_e_tmp || !q4->mtp_e_nrm || !q4->mtp_h_nrm) {
        goto fail;
    }

    {
        int max_kpool = 0, min_kpool = 0;
        for (int l = 0; l < n_all; l++) {
            int kp = spec->layers[l].qsa_kpool;
            if (kp > max_kpool) max_kpool = kp;
            if (kp > 0 && (min_kpool == 0 || kp < min_kpool)) min_kpool = kp;
        }
        if (max_kpool > 0 && min_kpool > 0 && spec->idx_top_k > 0) {
            q4->qsa_max_sel    = spec->idx_top_k + max_kpool;
            q4->qsa_max_pools  = spec->idx_top_k / min_kpool;
            q4->qsa_scores_cap = (tmax / min_kpool) + 4;
            q4->qsa_m1_sc_cap  = (q4->qsa_max_sel < 2560) ? q4->qsa_max_sel : 2560;
            q4->qsa_sel_cells  = (int32_t *)v4_aligned_alloc((size_t)q4->max_pf * (size_t)q4->qsa_max_sel * sizeof(int32_t));
            q4->qsa_sel_cnt    = (int32_t *)v4_aligned_alloc((size_t)q4->max_pf * sizeof(int32_t));
            q4->qsa_scores     = (float   *)v4_aligned_alloc((size_t)q4->qsa_scores_cap * sizeof(float));
            q4->qsa_h_vals     = (float   *)v4_aligned_alloc((size_t)TRIPI_V4_MAX_THREADS * (size_t)(q4->qsa_max_pools > 0 ? q4->qsa_max_pools : 1) * sizeof(float));
            q4->qsa_h_ids      = (int32_t *)v4_aligned_alloc((size_t)TRIPI_V4_MAX_THREADS * (size_t)(q4->qsa_max_pools > 0 ? q4->qsa_max_pools : 1) * sizeof(int32_t));
            q4->qsa_m1_sc      = (float   *)v4_aligned_alloc((size_t)TRIPI_V4_MAX_THREADS * 8u * (size_t)q4->qsa_m1_sc_cap * sizeof(float));
            if (!q4->qsa_sel_cells || !q4->qsa_sel_cnt || !q4->qsa_scores ||
                !q4->qsa_h_vals || !q4->qsa_h_ids || !q4->qsa_m1_sc) {
                goto fail;
            }
        }
    }

    q4->active = 1;
    tripi_v4_q4_reset_kv(q4);
    *out = q4;
    return 0;

fail:
    q4_free_partial(q4);
    free(q4);
    return -1;
}

int tripi_v4_q4_create(TriPiRuntime *rt, const TriPiV4Q4Spec *spec, TriPiV4Q4 **out) {
    return tripi_v4_q4_create_kv(rt, spec, TRIPI_KV_F16, out);
}

void tripi_v4_q4_destroy(TriPiV4Q4 *q4) {
    if (!q4) return;
    q4_free_partial(q4);
    free(q4);
}

int tripi_v4_q4_set_lora(TriPiV4Q4 *q4, const TriPiLoraSpec *spec) {
    if (!q4 || !q4->active) return -1;
    if (!spec || spec->nl <= 0 || !spec->layers) { v4_lora_rt_free(&q4->lora); return 0; }
    if (spec->nl > q4->spec.nl) return -1;
    const TriPiV4Q4Spec *qs = &q4->spec;
    const int q_dim  = qs->NH * qs->HD, kv_dim = qs->NKV * qs->HD;
    const int gdn_c  = 2 * qs->gdn_nk * qs->gdn_dk + qs->gdn_nv * qs->gdn_dv;
    const int gdn_z  = qs->gdn_nv * qs->gdn_dv;
    for (int l = 0; l < spec->nl; l++) {
        const TriPiV4Q4Layer *ql = &q4->layers[l];
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            const TriPiLoraMatrix *lm = &spec->layers[l].slot[s];
            if (lm->rank <= 0) continue;
            int exp_in = 0, exp_out = 0;
            switch (s) {
                case TRIPI_LORA_Q:
                    exp_in  = qs->H;
                    exp_out = ql->is_recr ? gdn_c : (2 * q_dim);
                    break;
                case TRIPI_LORA_K:
                    exp_in  = qs->H;
                    exp_out = ql->is_recr ? gdn_z : kv_dim;
                    break;
                case TRIPI_LORA_ATTN_GATE:
                    if (!ql->is_recr) return -1;
                    exp_in  = qs->H;
                    exp_out = gdn_z;
                    break;
                case TRIPI_LORA_V:
                    if (ql->is_recr) return -1;
                    exp_in  = qs->H;
                    exp_out = kv_dim;
                    break;
                case TRIPI_LORA_O:
                    exp_in  = ql->is_recr ? gdn_z : q_dim;
                    exp_out = qs->H;
                    break;
                case TRIPI_LORA_ALPHA:
                case TRIPI_LORA_BETA:
                    if (!ql->is_recr) return -1;
                    exp_in  = qs->H;
                    exp_out = qs->gdn_nv;
                    break;
                case TRIPI_LORA_SHEXP_GATE:
                case TRIPI_LORA_SHEXP_UP:
                    if (ql->shexp_ff <= 0) return -1;
                    exp_in  = qs->H;
                    exp_out = ql->shexp_ff;
                    break;
                case TRIPI_LORA_SHEXP_DOWN:
                    if (ql->shexp_ff <= 0) return -1;
                    exp_in  = ql->shexp_ff;
                    exp_out = qs->H;
                    break;
                default:
                    return -1;
            }
            if (exp_in <= 0 || exp_out <= 0 || lm->in_dim != exp_in || lm->out_dim != exp_out) {
                return -1;
            }
        }
    }
    return v4_lora_rt_init(&q4->lora, spec, q4->spec.nl);
}

int tripi_v4_q4_set_lora_scale(TriPiV4Q4 *q4, float scale_mult) {
    if (!q4 || !q4->active) return -1;
    return v4_lora_rt_set_scale(&q4->lora, scale_mult);
}

void tripi_v4_q4_reset_kv(TriPiV4Q4 *q4) {
    if (!q4 || !q4->active) return;
    q4->gdn_spec_active       = 0;
    q4->gdn_spec_written      = 0;
    q4->in_verify             = 0;
    q4->spec_capture          = 0;
    q4->next_verify_keep_rows = 0;
    q4->spec_keep_rows        = 0;
    q4->spec_exact_replay     = 0;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    for (int l = 0; l < n_all; l++) {
        if (q4->k_cache[l])    tripi_anon_kv_dontneed(q4->k_cache[l], q4->kv_map_bytes);
        if (q4->v_cache[l])    tripi_anon_kv_dontneed(q4->v_cache[l], q4->kv_map_bytes);
        if (q4->conv_state[l]) memset(q4->conv_state[l], 0, conv_sz);
        if (q4->gdn_state[l])  memset(q4->gdn_state[l],  0, gdn_sz);
        if (q4->conv_snap[l])  memset(q4->conv_snap[l],  0, conv_sz);
        if (q4->gdn_snap[l])   memset(q4->gdn_snap[l],   0, gdn_sz);
        if (q4->idx_k_raw[l] && s->idx_hd > 0) {
            memset(q4->idx_k_raw[l], 0, (size_t)Q4_IDX_RAW_RING * (size_t)s->idx_hd * sizeof(float));
        }
    }
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    const size_t ple_sz = (size_t)ple_hist * (size_t)s->HC * (size_t)s->H * sizeof(float);
    memset(q4->ple_conv_state, 0, ple_sz);
    memset(q4->ple_conv_snap,  0, ple_sz);
    memset(q4->spec_ple_norm,  0, (size_t)16 * (size_t)s->HC * (size_t)s->H * sizeof(float));
    for (int i = 0; i < s->tmax; i++) q4->tok_hist[i] = -1;
}

// ----------------------------------------------------------------------------
// Public Qwen4 Inference & Head APIs
// ----------------------------------------------------------------------------
int32_t tripi_v4_q4_prefill_embeds(
    TriPiV4Q4 *q4, const int32_t *ids, const float *embeds, int n, int pos0,
    float *out_h_final_opt, int do_head
) {
    if (!q4 || !q4->active) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (n <= 0 || pos0 < 0 || n > s->tmax - pos0 || (!embeds && !ids)) {
        q4->last_io_error = -2;
        return -1;
    }
    if (!embeds) {
        for (int i = 0; i < n; i++) {
            if (ids[i] < 0 || ids[i] >= s->vocab) {
                q4->last_io_error = -2;
                return -1;
            }
        }
    }
    q4->last_io_error = 0;
    int done = 0, last_cur = 0;
    while (done < n) {
        int cur = (n - done > q4->max_pf) ? q4->max_pf : (n - done);
        q4_forward_chunk_ex(q4, ids ? (ids + done) : NULL,
                            embeds ? (embeds + (size_t)done * (size_t)s->H) : NULL,
                            cur, pos0 + done);
        if (q4->last_io_error != 0) return -1;
        done += cur;
        last_cur = cur;
    }
    float *h_final = q4->h_final_tmp;
    const float *x_last = q4->X_buf + (size_t)(last_cur - 1) * (size_t)(s->HC * s->H);
    q4_collapse_head_rows(q4, x_last, 1, h_final);
    if (out_h_final_opt) memcpy(out_h_final_opt, h_final, (size_t)s->H * sizeof(float));
    if (!do_head) return -1;
    return v4_run_head_slice(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, s->H, h_final, 0, s->vocab, NULL, NULL);
}

int32_t tripi_v4_q4_prefill(
    TriPiV4Q4 *q4, const int32_t *ids, int n, int pos0, float *out_h_final_opt, int do_head
) {
    return tripi_v4_q4_prefill_embeds(q4, ids, NULL, n, pos0, out_h_final_opt, do_head);
}

int32_t tripi_v4_q4_step(
    TriPiV4Q4 *q4, int32_t tok, int pos, float *out_h_final_opt, int head_r0, int head_r1, float *out_best_val
) {
    if (!q4 || !q4->active) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (tok < 0 || tok >= s->vocab || pos < 0 || pos >= s->tmax) {
        q4->last_io_error = -2;
        return -1;
    }
    q4->last_io_error = 0;
    q4_forward_chunk(q4, &tok, 1, pos);
    if (q4->last_io_error != 0) return -1;
    float *h_final = q4->h_final_tmp;
    q4_collapse_head_rows(q4, q4->X_buf, 1, h_final);
    if (out_h_final_opt) memcpy(out_h_final_opt, h_final, (size_t)s->H * sizeof(float));
    if (head_r1 < 0) return -1;
    return v4_run_head_slice(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, s->H,
                             h_final, head_r0, head_r1, out_best_val, NULL);
}

void tripi_v4_q4_body_step(TriPiV4Q4 *q4, int32_t tok, int pos, float *out_h_final, float *out_h_nextn_opt) {
    if (!q4 || !q4->active) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (tok < 0 || tok >= s->vocab || pos < 0 || pos >= s->tmax) {
        q4->last_io_error = -2;
        return;
    }
    q4->last_io_error = 0;
    q4_forward_chunk(q4, &tok, 1, pos);
    if (q4->last_io_error != 0) return;
    if (out_h_nextn_opt) memcpy(out_h_nextn_opt, q4->X_buf, (size_t)s->HC * (size_t)s->H * sizeof(float));
    if (out_h_final) q4_collapse_head_rows(q4, q4->X_buf, 1, out_h_final);
}

void tripi_v4_q4_head_slice(
    TriPiV4Q4 *q4, const float *h_final, int r0, int r1, float *out_val, int32_t *out_id
) {
    if (!q4 || !q4->active || !h_final || !out_id) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    *out_id = v4_run_head_slice(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, s->H,
                                h_final, r0, r1, out_val, NULL);
}

void tripi_v4_q4_head_batch_slice(
    TriPiV4Q4 *q4, const float *h_all, int M_tok, int r0, int r1, float *out_vals, int32_t *out_ids
) {
    if (!q4 || !q4->active || !h_all || M_tok <= 0) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    v4_run_head_batch_argmax_slice(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, s->H,
                                   h_all, M_tok, r0, r1, out_vals, out_ids);
}

void tripi_v4_q4_head_batch_logits_f16(
    TriPiV4Q4 *q4, const float *h_all, int M_tok, uint16_t *out_logits_f16
) {
    if (!q4 || !q4->active || M_tok <= 0 || !h_all || !out_logits_f16) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    v4_run_head_batch_logits_f16(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, s->H,
                                 h_all, M_tok, out_logits_f16);
}

void tripi_v4_q4_head_batch_argmax(TriPiV4Q4 *q4, const float *h_all, int M_tok, int32_t *out_ids) {
    if (!q4 || !q4->active || M_tok <= 0 || !h_all || !out_ids) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    v4_run_head_batch_argmax(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, s->H,
                             h_all, M_tok, out_ids);
}

void tripi_v4_q4_logits(TriPiV4Q4 *q4, const float *h_final, float *out_logits) {
    if (!q4 || !q4->active || !h_final || !out_logits) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    v4_run_head_slice(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, s->H,
                      h_final, 0, s->vocab, NULL, out_logits);
}

void tripi_v4_q4_get_h_nextn(const TriPiV4Q4 *q4, int row, float *out_8192) {
    if (!q4 || !q4->active || !out_8192) return;
    if (row < 0) row = q4->last_n - 1;
    if (row < 0) row = 0;
    if (row >= q4->max_pf) row = q4->max_pf - 1;
    const size_t D = (size_t)q4->spec.HC * (size_t)q4->spec.H;
    memcpy(out_8192, q4->X_buf + (size_t)row * D, D * sizeof(float));
}

// ----------------------------------------------------------------------------
// Speculative Verification + Watch Your Norms + Aux Capture + Lossless Rollback
// ----------------------------------------------------------------------------
void tripi_v4_q4_set_routing(TriPiV4Q4 *q4, int topk_override, int wyn_mode, float global_alpha) {
    if (!q4) return;
    q4->topk_override = topk_override;
    q4->wyn_mode      = wyn_mode;
    q4->global_alpha  = global_alpha;
}

void tripi_v4_q4_set_aux_layers(TriPiV4Q4 *q4, const int32_t *layer_ids, int n_aux) {
    if (!q4 || !q4->active) return;
    if (n_aux < 0) n_aux = 0;
    if (n_aux > 16) n_aux = 16;
    if (n_aux > 0 && !layer_ids) return;
    q4->n_aux = n_aux;
    for (int i = 0; i < n_aux; i++) q4->aux_layers[i] = layer_ids[i];
    if (n_aux > 0 && !q4->aux_buf) {
        q4->aux_buf = (float *)v4_aligned_alloc((size_t)q4->max_pf * 16u * (size_t)q4->spec.H * sizeof(float));
        if (!q4->aux_buf) { q4->n_aux = 0; q4->last_io_error = -ENOMEM; }
    }
}

int tripi_v4_q4_get_aux(const TriPiV4Q4 *q4, float *out_aux, int n_rows) {
    if (!q4 || !q4->active || q4->n_aux <= 0 || !q4->aux_buf || !out_aux || n_rows <= 0) return 0;
    if (n_rows > q4->max_pf) n_rows = q4->max_pf;
    memcpy(out_aux, q4->aux_buf, (size_t)n_rows * (size_t)q4->n_aux * (size_t)q4->spec.H * sizeof(float));
    return n_rows;
}

void tripi_v4_q4_set_next_verify_keep_rows(TriPiV4Q4 *q4, int keep_rows) {
    if (!q4 || !q4->active) return;
    if (keep_rows >= 2) {
        q4->next_verify_keep_rows = keep_rows;
    } else if (keep_rows < 0) {
        q4->next_verify_keep_rows = TRIPI_SPEC_MOE_KEEP_EXACT_REPLAY;
    } else {
        q4->next_verify_keep_rows = 0;
    }
}

void tripi_v4_q4_verify_batch(
    TriPiV4Q4 *q4, const int32_t *ids, int M_tok, int pos0, int32_t *out_argmax, float *out_h_final_opt
) {
    if (!q4 || !q4->active) {
        if (out_argmax && M_tok > 0) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    const TriPiV4Q4Spec *s = &q4->spec;
    int req_keep = q4->next_verify_keep_rows;
    q4->next_verify_keep_rows = 0;
    if (!ids || M_tok <= 0 || M_tok > 16 || pos0 < 0 || M_tok > s->tmax - pos0) {
        q4->last_io_error     = -2;
        q4->spec_keep_rows    = 0;
        q4->spec_exact_replay = 0;
        if (out_argmax && M_tok > 0) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    for (int i = 0; i < M_tok; i++) {
        if (ids[i] < 0 || ids[i] >= s->vocab) {
            q4->last_io_error     = -2;
            q4->spec_keep_rows    = 0;
            q4->spec_exact_replay = 0;
            if (out_argmax) {
                for (int j = 0; j < M_tok; j++) out_argmax[j] = -1;
            }
            return;
        }
    }
    q4->last_io_error     = 0;
    q4->spec_capture      = 1;
    q4->in_verify         = 1;
    q4->spec_exact_replay = (req_keep < 0) ? 1 : 0;
    q4->spec_keep_rows    = (s->NE > 0 && req_keep >= 2 && req_keep < M_tok) ? req_keep : 0;
    q4_forward_chunk(q4, ids, M_tok, pos0);
    q4->spec_keep_rows    = 0;
    q4->spec_exact_replay = 0;
    q4->in_verify         = 0;
    q4->spec_capture      = 0;
    if (q4->last_io_error != 0) {
        if (out_argmax) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    float *h_all = (float *)v4_aligned_alloc((size_t)M_tok * (size_t)s->H * sizeof(float));
    if (!h_all) {
        q4->last_io_error = -12;
        if (out_argmax) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    q4_collapse_head_rows(q4, q4->X_buf, M_tok, h_all);
    if (out_h_final_opt) memcpy(out_h_final_opt, h_all, (size_t)M_tok * (size_t)s->H * sizeof(float));
    if (out_argmax) {
        v4_run_head_batch_argmax(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, s->H, h_all, M_tok, out_argmax);
    }
    free(h_all);
}

void tripi_v4_q4_snapshot_state(TriPiV4Q4 *q4) {
    if (!q4 || !q4->active) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    for (int l = 0; l < s->nl; l++) {
        if (q4->conv_state[l] && q4->conv_snap[l]) {
            // Zero-copy GDN double-buffering: keep gdn_state immutable during verify!
            memcpy(q4->conv_snap[l], q4->conv_state[l], (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float));
        }
    }
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    memcpy(q4->ple_conv_snap, q4->ple_conv_state, (size_t)ple_hist * (size_t)s->HC * (size_t)s->H * sizeof(float));
    q4->gdn_spec_active  = 1;
    q4->gdn_spec_written = 0;
}

void tripi_v4_q4_restore_state(TriPiV4Q4 *q4) {
    if (!q4 || !q4->active) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    for (int l = 0; l < s->nl; l++) {
        if (q4->conv_state[l] && q4->conv_snap[l]) {
            memcpy(q4->conv_state[l], q4->conv_snap[l], (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float));
            if (!q4->gdn_spec_active && q4->gdn_state[l] && q4->gdn_snap[l]) {
                memcpy(q4->gdn_state[l], q4->gdn_snap[l],
                       (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float));
            }
        }
    }
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    memcpy(q4->ple_conv_state, q4->ple_conv_snap, (size_t)ple_hist * (size_t)s->HC * (size_t)s->H * sizeof(float));
    q4->gdn_spec_written      = 0;
    q4->next_verify_keep_rows = 0;
    q4->spec_keep_rows        = 0;
    q4->spec_exact_replay     = 0;
}

typedef struct {
    TriPiV4Q4  *q4;
    int         n_acc, NK, NV, DK, DV, C;
    _Atomic int next_job;
    int         n_gdn;
    const int  *gdn_layers;
} Q4GdnReplayCtx;

static void q4_gdn_replay_task(int tid, int nt, void *p) {
    Q4GdnReplayCtx *c = (Q4GdnReplayCtx *)p;
    TriPiV4Q4 *q4 = c->q4;
    const int n = c->n_acc, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const int total = c->n_gdn * NV;
    (void)tid; (void)nt;
    while (1) {
        int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
        if (job >= total) break;
        int l  = c->gdn_layers[job / NV];
        int hv = job % NV;
        int hk = hv % NK;
        const TriPiV4Q4Layer *L = &q4->layers[l];
        float *S = q4->gdn_state[l] + (size_t)hv * (size_t)DV * (size_t)DK;
        const float a_val = L->ssm_a[hv], dt_b = L->ssm_dt_bias[hv];
        for (int t = 0; t < n; t++) {
            const float alp = q4->spec_gdn_alpha[l][(size_t)t * (size_t)NV + (size_t)hv] + dt_b;
            const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
            const float decay  = expf(a_val * sp);
            const float beta_v = 1.0f / (1.0f + expf(-q4->spec_gdn_beta[l][(size_t)t * (size_t)NV + (size_t)hv]));
            const float *k = q4->spec_gdn_qkv[l] + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
            const float *v = q4->spec_gdn_qkv[l] + (size_t)t * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
#if defined(__aarch64__)
            const float32x4_t vdec = vdupq_n_f32(decay);
#endif
            for (int j = 0; j < DV; j++) {
                float *sr = S + (size_t)j * (size_t)DK;
                float sk_s = 0.0f;
                int i = 0;
#if defined(__aarch64__)
                float32x4_t sk = vdupq_n_f32(0.0f);
                for (; i + 4 <= DK; i += 4) sk = vfmaq_f32(sk, vld1q_f32(sr + i), vld1q_f32(k + i));
                sk_s = vaddvq_f32(sk);
#endif
                for (; i < DK; i++) sk_s += sr[i] * k[i];
                const float delta = (v[j] - decay * sk_s) * beta_v;
                i = 0;
#if defined(__aarch64__)
                const float32x4_t vd = vdupq_n_f32(delta);
                for (; i + 4 <= DK; i += 4) {
                    vst1q_f32(sr + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr + i), vdec), vd, vld1q_f32(k + i)));
                }
#endif
                for (; i < DK; i++) sr[i] = sr[i] * decay + delta * k[i];
            }
        }
    }
}

void tripi_v4_q4_commit_spec_state(
    TriPiV4Q4 *q4, const int32_t *accepted_ids, int pos0, int n_acc, int M_verified
) {
    if (!q4 || !q4->active) return;
    (void)accepted_ids;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (n_acc >= M_verified) {
        if (q4->gdn_spec_active && q4->gdn_spec_written) {
            for (int l = 0; l < s->nl; l++) {
                if (q4->gdn_state[l] && q4->gdn_snap[l]) {
                    float *tmp = q4->gdn_state[l];
                    q4->gdn_state[l] = q4->gdn_snap[l];
                    q4->gdn_snap[l]  = tmp;
                }
            }
        }
        q4->gdn_spec_active  = 0;
        q4->gdn_spec_written = 0;
        return;
    }
    tripi_v4_q4_restore_state(q4);
    q4->gdn_spec_active  = 0;
    q4->gdn_spec_written = 0;
    for (int t = n_acc; t < M_verified; t++) {
        if (pos0 + t >= 0 && pos0 + t < s->tmax) q4->tok_hist[pos0 + t] = -1;
    }
    if (n_acc <= 0 || n_acc > 16) return;

    // 1. Replay PLE dilated conv state for exact n_acc tokens
    const int D = s->HC * s->H;
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    const size_t ple_sz = (size_t)ple_hist * (size_t)D * sizeof(float);
    if (n_acc >= ple_hist) {
        memcpy(q4->ple_conv_state, q4->spec_ple_norm + (size_t)(n_acc - ple_hist) * (size_t)D, ple_sz);
    } else {
        memmove(q4->ple_conv_state, q4->ple_conv_state + (size_t)n_acc * (size_t)D,
                (size_t)(ple_hist - n_acc) * (size_t)D * sizeof(float));
        memcpy(q4->ple_conv_state + (size_t)(ple_hist - n_acc) * (size_t)D,
               q4->spec_ple_norm, (size_t)n_acc * (size_t)D * sizeof(float));
    }

    // 2. Replay GDN conv state + S matrices across all recurrent layers using cached projections
    if (q4->n_gdn_layers <= 0) return;
    const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV;
    const int gdn_hist = s->gdn_dconv - 1;
    const size_t conv_sz = (size_t)gdn_hist * (size_t)gdn_c * sizeof(float);
    for (int gi = 0; gi < q4->n_gdn_layers; gi++) {
        int l = q4->gdn_layers[gi];
        if (n_acc >= gdn_hist) {
            memcpy(q4->conv_state[l], q4->spec_conv_in[l] + (size_t)(n_acc - gdn_hist) * (size_t)gdn_c, conv_sz);
        } else {
            memmove(q4->conv_state[l], q4->conv_state[l] + (size_t)n_acc * (size_t)gdn_c,
                    (size_t)(gdn_hist - n_acc) * (size_t)gdn_c * sizeof(float));
            memcpy(q4->conv_state[l] + (size_t)(gdn_hist - n_acc) * (size_t)gdn_c,
                   q4->spec_conv_in[l], (size_t)n_acc * (size_t)gdn_c * sizeof(float));
        }
    }
    Q4GdnReplayCtx rc;
    rc.q4 = q4; rc.n_acc = n_acc; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.n_gdn = q4->n_gdn_layers; rc.gdn_layers = q4->gdn_layers;
    atomic_store(&rc.next_job, 0);
    tripi_v4_parallel(q4->rt, q4_gdn_replay_task, &rc);
}

// ----------------------------------------------------------------------------
// Native Built-In MTP (blk.40) Speculative Drafter
// ----------------------------------------------------------------------------
void tripi_v4_q4_mtp_reset(TriPiV4Q4 *q4) {
    if (!q4 || !q4->active || !q4->spec.has_mtp) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int il = s->nl;
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, q4->kv_type);
    if (q4->k_cache && q4->k_cache[il]) memset(q4->k_cache[il], 0, (size_t)s->tmax * kv_rb);
    if (q4->v_cache && q4->v_cache[il]) memset(q4->v_cache[il], 0, (size_t)s->tmax * kv_rb);
    if (q4->idx_k_raw && q4->idx_k_raw[il] && s->idx_hd > 0) {
        memset(q4->idx_k_raw[il], 0, (size_t)Q4_IDX_RAW_RING * (size_t)s->idx_hd * sizeof(float));
    }
    if (q4->idx_k_pool && q4->idx_k_pool[il] && s->idx_hd > 0) {
        const int n_all = s->nl + (s->has_mtp ? 1 : 0);
        const int kp_div = q4_spec_layer_kpool(s, q4->layers, n_all, il);
        memset(q4->idx_k_pool[il], 0, (size_t)(s->tmax / kp_div + 2) * (size_t)s->idx_hd * sizeof(float));
    }
}

static void q4_mtp_forward_batch(
    TriPiV4Q4 *q4, const int32_t *toks, const float *h_in_rows, int n, int pos0, int kv_only
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int il = s->nl;
    const TriPiV4Q4Layer *L = &q4->layers[il];
    const int H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk(q4);
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    // 1. Build eh_in = [enorm(tok_embd) ; hnorm(h_in)_s] for all n * HC rows
    float *e_tmp = q4->mtp_e_tmp;
    float *e_nrm = q4->mtp_e_nrm;
    float *h_nrm = q4->mtp_h_nrm;
    for (int t = 0; t < n; t++) {
        tripi_dequant_row(s->tok_embd + (size_t)toks[t] * emb_rb, s->tok_embd_type, H, e_tmp);
        v4_rmsnorm(e_tmp, s->mtp_enorm, H, s->eps, e_nrm);
        v4_rmsnorm(h_in_rows + (size_t)t * (size_t)D, s->mtp_hnorm, D, s->eps, h_nrm);
        for (int st = 0; st < HC; st++) {
            float *dst = q4->mtp_eh_in + ((size_t)t * (size_t)HC + (size_t)st) * (size_t)(2 * H);
            memcpy(dst,     e_nrm,                  (size_t)H * sizeof(float));
            memcpy(dst + H, h_nrm + (size_t)st * (size_t)H, (size_t)H * sizeof(float));
        }
    }

    // 2. eh_proj: [n * HC, 2 * H] -> q4->mtp_X [n, HC * H]
    v4_linear_batch(q4->rt, &q4->abuf, s->mtp_eh_proj, s->t_mtp_eh_proj, H, 2 * H, n * HC, q4->mtp_eh_in, q4->mtp_X, H);

    // 3. blk.40 HC Attn + QSA Full Attention (or KV-only when priming/refreshing)
    q4_hc_mix(q4, q4->mtp_X, n, L->hc_attn_norm, L->hc_attn_di, L->t_hc_attn_di,
              L->hc_attn_down, L->t_hc_attn_down, L->hc_attn_inject, L->t_hc_attn_inject,
              L->hc_attn_up, L->t_hc_attn_up, 1, q4->h_buf, q4->hc_inj);
    if (q4->last_io_error != 0) return;
    if (kv_only) {
        q4_run_qsa_kv_only(q4, il, L, q4->h_buf, n, pos0);
        return;
    }
    q4_run_qsa_layer(q4, il, L, q4->h_buf, n, pos0, q4->o_buf);
    if (q4->last_io_error != 0) return;
    q4_hc_combine(q4, q4->mtp_X, q4->o_buf, q4->hc_inj, n);

    // 4. blk.40 HC FFN + MoE + Shared Expert + HC Combine
    q4_hc_mix(q4, q4->mtp_X, n, L->hc_ffn_norm, L->hc_ffn_di, L->t_hc_ffn_di,
              L->hc_ffn_down, L->t_hc_ffn_down, L->hc_ffn_inject, L->t_hc_ffn_inject,
              L->hc_ffn_up, L->t_hc_ffn_up, 1, q4->h_buf, q4->hc_inj);
    if (q4->last_io_error != 0) return;
    int32_t *top_ids = q4->top_ids_buf;
    float   *top_wts = q4->top_wts_buf;
    if (!top_ids || !top_wts || n * TOPK > q4->max_pf * 32) { q4->last_io_error = -ENOMEM; return; }
    q4_route_tokens(q4, L, q4->h_buf, n, top_ids, top_wts);
    memset(q4->moe_out, 0, (size_t)n * (size_t)H * sizeof(float));
    q4_run_moe_experts(q4, L, q4->h_buf, n, top_ids, top_wts, 0, s->NE, q4->moe_out);
    if (q4->last_io_error != 0) return;
    q4_add_shared_expert(q4, L, q4->h_buf, n, q4->moe_out);
    q4_hc_combine(q4, q4->mtp_X, q4->moe_out, q4->hc_inj, n);
}

void tripi_v4_q4_mtp_feed_batch(
    TriPiV4Q4 *q4, const int32_t *toks, const float *h_nextn_rows, int n, int pos0
) {
    if (!q4 || !q4->active || !q4->spec.has_mtp || !toks || n <= 0) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (pos0 < 0 || n > s->tmax - pos0) {
        q4->last_io_error = -2;
        return;
    }
    for (int i = 0; i < n; i++) {
        if (toks[i] < 0 || toks[i] >= s->vocab) {
            q4->last_io_error = -2;
            return;
        }
    }
    if (!h_nextn_rows && n > q4->max_pf) {
        q4->last_io_error = -2;
        return;
    }
    q4->last_io_error = 0;
    const float *src = h_nextn_rows ? h_nextn_rows : q4->X_buf;
    int done = 0;
    const int D = s->HC * s->H;
    while (done < n) {
        int cur = (n - done > 128) ? 128 : (n - done);
        q4_mtp_forward_batch(q4, toks + done, src + (size_t)done * (size_t)D, cur, pos0 + done, 1);
        if (q4->last_io_error != 0) return;
        done += cur;
    }
}

int32_t tripi_v4_q4_mtp_step_ex(
    TriPiV4Q4 *q4, int32_t tok, int pos, const float *h_in_8192,
    float *out_h_next_8192, float *out_h_final_opt,
    int head_r0, int head_r1, float *out_best_val, float *out_margin
) {
    if (out_best_val) *out_best_val = -3.4e38f;
    if (out_margin) *out_margin = NAN;
    if (!q4 || !q4->active || !q4->spec.has_mtp) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (tok < 0 || tok >= s->vocab || pos < 0 || pos >= s->tmax) {
        q4->last_io_error = -2;
        return -1;
    }
    q4->last_io_error = 0;
    const float *hin = h_in_8192 ? h_in_8192 : q4->X_buf;
    q4_mtp_forward_batch(q4, &tok, hin, 1, pos, 0);
    if (q4->last_io_error != 0) return -1;
    if (out_h_next_8192) memcpy(out_h_next_8192, q4->mtp_X, (size_t)s->HC * (size_t)s->H * sizeof(float));
    float *h_final = q4->h_final_tmp;
    q4_hc_mix(q4, q4->mtp_X, 1, s->mtp_hc_head_norm, NULL, 0, s->mtp_hc_head_down, s->t_mtp_hc_head_down,
              NULL, 0, s->mtp_hc_head_up, s->t_mtp_hc_head_up, 0, h_final, NULL);
    if (q4->last_io_error != 0) return -1;
    if (out_h_final_opt) memcpy(out_h_final_opt, h_final, (size_t)s->H * sizeof(float));
    if (head_r1 < 0) return -1;
    return v4_run_head_slice_ex(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, s->H,
                                h_final, head_r0, head_r1, out_best_val, out_margin, NULL);
}

int32_t tripi_v4_q4_mtp_step(
    TriPiV4Q4 *q4, int32_t tok, int pos, const float *h_in_8192,
    float *out_h_next_8192, float *out_h_final_opt,
    int head_r0, int head_r1, float *out_best_val
) {
    return tripi_v4_q4_mtp_step_ex(q4, tok, pos, h_in_8192, out_h_next_8192, out_h_final_opt,
                                   head_r0, head_r1, out_best_val, NULL);
}

// ----------------------------------------------------------------------------
// Zhouyi V3 NPU 3-Way Heterogeneous Partial-Expert Prefill Bridge for Qwen4
// ----------------------------------------------------------------------------
void tripi_v4_q4_embed_batch(TriPiV4Q4 *q4, const int32_t *ids, int n, int pos0) {
    if (!q4 || !q4->active || !ids || n <= 0 || n > q4->max_pf) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (pos0 < 0 || n > s->tmax - pos0) { q4->last_io_error = -2; return; }
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || ids[t] >= s->vocab) { q4->last_io_error = -2; return; }
    }
    const int H = s->H, HC = s->HC, D = HC * H;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    for (int t = 0; t < n; t++) {
        q4->tok_hist[pos0 + t] = ids[t];
        float *x0 = q4->X_buf + (size_t)t * (size_t)D;
        tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H, x0);
        for (int st = 1; st < HC; st++) memcpy(x0 + (size_t)st * (size_t)H, x0, (size_t)H * sizeof(float));
    }
    q4->last_n = n;
}

void tripi_v4_q4_embed_override(TriPiV4Q4 *q4, const int32_t *ids, const float *embeds, int n, int pos0) {
    if (!q4 || !q4->active || !embeds || n <= 0 || n > q4->max_pf) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (pos0 < 0 || n > s->tmax - pos0) { q4->last_io_error = -2; return; }
    const int H = s->H, HC = s->HC, D = HC * H;
    for (int t = 0; t < n; t++) {
        q4->tok_hist[pos0 + t] = ids ? ids[t] : 0;
        float *x0 = q4->X_buf + (size_t)t * (size_t)D;
        memcpy(x0, embeds + (size_t)t * (size_t)H, (size_t)H * sizeof(float));
        for (int st = 1; st < HC; st++) memcpy(x0 + (size_t)st * (size_t)H, x0, (size_t)H * sizeof(float));
    }
    q4->last_n = n;
}

typedef struct {
    float       *dst;
    const float *src;
    int          n, H;
} Q4HinCleanCtx;

static void q4_hin_clean_task(int tid, int nt, void *p) {
    Q4HinCleanCtx *c = (Q4HinCleanCtx *)p;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    if (t0 >= t1) return;
    size_t off = (size_t)t0 * (size_t)c->H;
    size_t nbytes = (size_t)(t1 - t0) * (size_t)c->H * sizeof(float);
    memcpy(c->dst + off, c->src + off, nbytes);
#if defined(__aarch64__)
    uintptr_t a = (uintptr_t)(c->dst + off) & ~(uintptr_t)63;
    uintptr_t end = ((uintptr_t)(c->dst + off) + nbytes + 63) & ~(uintptr_t)63;
    for (; a < end; a += 64) __asm__ volatile("dc cvac, %0" :: "r"(a) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
#endif
}

int tripi_v4_q4_cpu_layer_prep_npu_ex(
    TriPiV4Q4 *q4, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    const int32_t *s_ladder, int n_ladder,
    float *npu_hin_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts,
    TriPiV4NpuPrepTelemetry *tel_out
) {
    if (tel_out) memset(tel_out, 0, sizeof(*tel_out));
    if (!q4 || !q4->active || !out_top_ids || !out_top_wts) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (layer < 0 || layer >= s->nl || n <= 0 || n > q4->max_pf || pos0 < 0 || n > s->tmax - pos0) return -1;
    const TriPiV4Q4Layer *L = &q4->layers[layer];
    const int H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk(q4);

    // Optional DFlash2 aux stream-mean capture
    if (q4->n_aux > 0 && q4->aux_buf) {
        for (int ai = 0; ai < q4->n_aux; ai++) {
            if (q4->aux_layers[ai] == layer) {
                const float inv_hc = 1.0f / (float)HC;
                for (int t = 0; t < n; t++) {
                    const float *Xt = q4->X_buf + (size_t)t * (size_t)D;
                    float *dst = q4->aux_buf + ((size_t)t * (size_t)q4->n_aux + (size_t)ai) * (size_t)H;
                    for (int j = 0; j < H; j++) {
                        float sm = Xt[j];
                        for (int st = 1; st < HC; st++) sm += Xt[(size_t)st * (size_t)H + (size_t)j];
                        dst[j] = sm * inv_hc;
                    }
                }
            }
        }
    }

    if (L->is_ple) {
        q4_ple_apply(q4, L, q4->X_buf, n, pos0);
        if (q4->last_io_error != 0) return q4->last_io_error;
    }

    const uint8_t *adi = q4_use_pf(n, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->hc_attn_di_pf : L->hc_attn_di;
    const int     tadi = q4_use_pf(n, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->t_hc_attn_di_pf : L->t_hc_attn_di;
    const uint8_t *aup = q4_use_pf(n, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->hc_attn_up_pf : L->hc_attn_up;
    const int     taup = q4_use_pf(n, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->t_hc_attn_up_pf : L->t_hc_attn_up;
    q4_hc_mix(q4, q4->X_buf, n, L->hc_attn_norm, adi, tadi, L->hc_attn_down, L->t_hc_attn_down,
              L->hc_attn_inject, L->t_hc_attn_inject, aup, taup, 1, q4->h_buf, q4->hc_inj);
    if (q4->last_io_error != 0) return q4->last_io_error;

    if (L->is_recr) q4_run_gdn_layer(q4, layer, L, q4->h_buf, n, pos0, q4->o_buf);
    else            q4_run_qsa_layer(q4, layer, L, q4->h_buf, n, pos0, q4->o_buf);
    if (q4->last_io_error != 0) return q4->last_io_error;
    q4_hc_combine(q4, q4->X_buf, q4->o_buf, q4->hc_inj, n);

    const uint8_t *fdi = q4_use_pf(n, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->hc_ffn_di_pf : L->hc_ffn_di;
    const int     tfdi = q4_use_pf(n, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->t_hc_ffn_di_pf : L->t_hc_ffn_di;
    const uint8_t *fup = q4_use_pf(n, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->hc_ffn_up_pf : L->hc_ffn_up;
    const int     tfup = q4_use_pf(n, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->t_hc_ffn_up_pf : L->t_hc_ffn_up;
    q4_hc_mix(q4, q4->X_buf, n, L->hc_ffn_norm, fdi, tfdi, L->hc_ffn_down, L->t_hc_ffn_down,
              L->hc_ffn_inject, L->t_hc_ffn_inject, fup, tfup, 1, q4->h_buf, q4->hc_inj);
    if (q4->last_io_error != 0) return q4->last_io_error;

    q4_route_tokens(q4, L, q4->h_buf, n, out_top_ids, out_top_wts);
    if (split_e <= 0) return 0;
    if (split_e > s->NE || s->NE > 512 || ER <= 0 || SMAX < 0) return -1;

    int32_t counts[512] = {0}, off[513], cur[512];
    for (int i = 0; i < n * TOPK; i++) {
        int e = out_top_ids[i];
        if (e >= 0 && e < split_e) counts[e]++;
    }
    int req_slots = 0, distinct_e = 0, tot_npu = 0;
    for (int e = 0; e < split_e; e++) {
        if (counts[e] > 0) {
            distinct_e++;
            tot_npu += counts[e];
            req_slots += (counts[e] + ER - 1) / ER;
        }
    }
    int s_run = ((req_slots + 15) / 16) * 16;
    if (s_run < 16) s_run = 16;
    int s_bucket = q4_pick_ladder_bucket(s_ladder, n_ladder, s_run, SMAX);
    if (tel_out) {
        tel_out->distinct_npu_experts   = distinct_e;
        tel_out->npu_assignments        = tot_npu;
        tel_out->s_run                  = s_run;
        tel_out->s_bucket               = s_bucket;
        tel_out->assignment_utilization = (s_bucket > 0 && ER > 0)
                                        ? ((float)tot_npu / (float)(s_bucket * ER)) : 0.0f;
    }
    if (tot_npu == 0 || (n < 16 && tot_npu < 16)) {
        return 0; /* Break-even skip before DMA copy */
    }
    if (req_slots > SMAX || s_run > SMAX || s_bucket <= 0 || zero_row < 0) {
        return -(req_slots > s_run ? req_slots : s_run);
    }
    if (!npu_hin_va || !npu_tok_va || !npu_sg_va || !npu_sd_va || !npu_ent_va || !npu_wrow_va) return -1;

    {
        Q4HinCleanCtx hc = { npu_hin_va, q4->h_buf, n, H };
        if (n >= 8 && q4_active_nt(q4) > 1) tripi_v4_parallel(q4->rt, q4_hin_clean_task, &hc);
        else                                q4_hin_clean_task(0, 1, &hc);
    }

    off[0] = 0;
    for (int e = 0; e < split_e; e++) off[e + 1] = off[e] + counts[e];
    memcpy(cur, off, (size_t)split_e * sizeof(int32_t));
    int32_t *etok = q4->npu_etok;
    int32_t *ek   = q4->npu_ek;
    float   *ewt  = q4->npu_ewt;
    if (!etok || !ek || !ewt || tot_npu > q4->max_pf * 32) return -1;
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = out_top_ids[t * TOPK + k];
            if (e >= 0 && e < split_e) {
                int p = cur[e]++;
                etok[p] = t; ek[p] = k; ewt[p] = out_top_wts[t * TOPK + k];
            } else {
                npu_ent_va[t * TOPK + k] = zero_row;
            }
        }
    }
    int slot = 0;
    for (int e = 0; e < split_e; e++) {
        int a = off[e], b = off[e + 1];
        for (int i0 = a; i0 < b; i0 += ER) {
            int cnt = (b - i0 < ER) ? (b - i0) : ER;
            int32_t *st = npu_tok_va  + (size_t)slot * (size_t)ER;
            float   *sw = npu_wrow_va + (size_t)slot * (size_t)ER;
            for (int j = 0; j < cnt; j++) {
                int t = etok[i0 + j], k = ek[i0 + j];
                st[j] = t; sw[j] = ewt[i0 + j];
                npu_ent_va[t * TOPK + k] = slot * ER + j;
            }
            for (int j = cnt; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
            npu_sg_va[slot] = e * Sg;
            npu_sd_va[slot] = e * Sd;
            slot++;
        }
    }
    const int s_clean = (s_bucket > 0 && s_bucket <= SMAX) ? s_bucket : SMAX;
    for (int s2 = slot; s2 < s_clean; s2++) {
        int32_t *st = npu_tok_va  + (size_t)s2 * (size_t)ER;
        float   *sw = npu_wrow_va + (size_t)s2 * (size_t)ER;
        for (int j = 0; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
        npu_sg_va[s2] = 0; npu_sd_va[s2] = 0;
    }
    tripi_v4_npu_clean(q4->rt, npu_tok_va,  (size_t)s_clean * (size_t)ER * sizeof(int32_t));
    tripi_v4_npu_clean(q4->rt, npu_wrow_va, (size_t)s_clean * (size_t)ER * sizeof(float));
    tripi_v4_npu_clean(q4->rt, npu_sg_va,   (size_t)s_clean * sizeof(int32_t));
    tripi_v4_npu_clean(q4->rt, npu_sd_va,   (size_t)s_clean * sizeof(int32_t));
    tripi_v4_npu_clean(q4->rt, npu_ent_va,  (size_t)n * (size_t)TOPK * sizeof(int32_t));
    return s_run;
}

int tripi_v4_q4_cpu_layer_prep_npu(
    TriPiV4Q4 *q4, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    float *npu_hin_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
) {
    return tripi_v4_q4_cpu_layer_prep_npu_ex(
        q4, layer, n, pos0, split_e, ER, SMAX, Sg, Sd, zero_row,
        NULL, 0, npu_hin_va,
        npu_tok_va, npu_sg_va, npu_sd_va, npu_ent_va, npu_wrow_va,
        out_top_ids, out_top_wts, NULL
    );
}

void tripi_v4_q4_run_cpu_exps_cur(
    TriPiV4Q4 *q4, int layer, int n, const int32_t *top_ids, const float *top_wts, int exp_lo, int exp_hi
) {
    if (!q4 || !q4->active || layer < 0 || layer >= q4->spec.nl || n <= 0 || n > q4->max_pf) return;
    const TriPiV4Q4Layer *L = &q4->layers[layer];
    const int H = q4->spec.H;
    if (q4->stream_store != NULL || !L->wgate_exps || !L->wup_exps || !L->wdown_exps) {
        q4->last_io_error = -7;
        memset(q4->moe_out, 0, (size_t)n * (size_t)H * sizeof(float));
        return;
    }
    int q4_sh_lora = (v4_lora_rt_has(&q4->lora, layer, TRIPI_LORA_SHEXP_GATE) ||
                      v4_lora_rt_has(&q4->lora, layer, TRIPI_LORA_SHEXP_UP) ||
                      v4_lora_rt_has(&q4->lora, layer, TRIPI_LORA_SHEXP_DOWN));
    int gpu_sh = (q4->gpu_sh_submit && q4->gpu_sh_wait_add && L->shexp_ff > 0 && !q4_sh_lora &&
                  layer < q4->spec.nl && n >= q4->gpu_sh_min_m && n <= q4->gpu_sh_max_m &&
                  q4->gpu_sh_submit(layer, q4->h_buf, n) == 0);
    memset(q4->moe_out, 0, (size_t)n * (size_t)H * sizeof(float));
    if (exp_lo < exp_hi && top_ids && top_wts) {
        q4_run_moe_experts(q4, L, q4->h_buf, n, top_ids, top_wts, exp_lo, exp_hi, q4->moe_out);
    }
    if (gpu_sh) {
        if (q4->gpu_sh_wait_add(n, q4->moe_out) != 0) {
            fprintf(stderr, "tripi_v4_qwen4: GPU shared-expert wait failed; disabling GPU shared-expert and falling back to CPU\n");
            q4->gpu_sh_submit   = NULL;
            q4->gpu_sh_wait_add = NULL;
            q4_add_shared_expert(q4, L, q4->h_buf, n, q4->moe_out);
        }
    } else {
        q4_add_shared_expert(q4, L, q4->h_buf, n, q4->moe_out);
    }
}

typedef struct {
    float       *X;
    const float *moe_out;
    const float *npu_delta;
    const float *inj;
    int          n, HC, H;
} Q4MergeNpuCtx;

static void q4_merge_npu_task(int tid, int nt, void *p) {
    Q4MergeNpuCtx *c = (Q4MergeNpuCtx *)p;
    const int H = c->H, HC = c->HC, D = HC * H;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    if (t0 >= t1) return;
#if defined(__aarch64__)
    if (c->npu_delta) {
        const float *dp = c->npu_delta + (size_t)t0 * (size_t)H;
        size_t nbytes = (size_t)(t1 - t0) * (size_t)H * sizeof(float);
        uintptr_t a = (uintptr_t)dp & ~(uintptr_t)63;
        uintptr_t end = ((uintptr_t)dp + nbytes + 63) & ~(uintptr_t)63;
        for (; a < end; a += 64) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
    }
#endif
    for (int t = t0; t < t1; t++) {
        float *Xt = c->X + (size_t)t * (size_t)D;
        const float *mt = c->moe_out + (size_t)t * (size_t)H;
        const float *dt = c->npu_delta ? (c->npu_delta + (size_t)t * (size_t)H) : NULL;
        const float *it = c->inj + (size_t)t * (size_t)HC;
#if defined(__aarch64__)
        if (HC == 4 && dt) {
            float * restrict X0 = Xt + (size_t)0 * (size_t)H;
            float * restrict X1 = Xt + (size_t)1 * (size_t)H;
            float * restrict X2 = Xt + (size_t)2 * (size_t)H;
            float * restrict X3 = Xt + (size_t)3 * (size_t)H;
            float32x4_t w0 = vdupq_n_f32(it[0]), w1 = vdupq_n_f32(it[1]);
            float32x4_t w2 = vdupq_n_f32(it[2]), w3 = vdupq_n_f32(it[3]);
            int j = 0;
            for (; j + 16 <= H; j += 16) {
                float32x4x4_t d4 = vld1q_f32_x4(dt + j);
                float32x4x4_t m4 = vld1q_f32_x4(mt + j);
                float32x4x4_t y4;
                y4.val[0] = vaddq_f32(m4.val[0], d4.val[0]);
                y4.val[1] = vaddq_f32(m4.val[1], d4.val[1]);
                y4.val[2] = vaddq_f32(m4.val[2], d4.val[2]);
                y4.val[3] = vaddq_f32(m4.val[3], d4.val[3]);
                float32x4x4_t x0 = vld1q_f32_x4(X0 + j);
                x0.val[0] = vfmaq_f32(x0.val[0], y4.val[0], w0);
                x0.val[1] = vfmaq_f32(x0.val[1], y4.val[1], w0);
                x0.val[2] = vfmaq_f32(x0.val[2], y4.val[2], w0);
                x0.val[3] = vfmaq_f32(x0.val[3], y4.val[3], w0);
                vst1q_f32_x4(X0 + j, x0);
                float32x4x4_t x1 = vld1q_f32_x4(X1 + j);
                x1.val[0] = vfmaq_f32(x1.val[0], y4.val[0], w1);
                x1.val[1] = vfmaq_f32(x1.val[1], y4.val[1], w1);
                x1.val[2] = vfmaq_f32(x1.val[2], y4.val[2], w1);
                x1.val[3] = vfmaq_f32(x1.val[3], y4.val[3], w1);
                vst1q_f32_x4(X1 + j, x1);
                float32x4x4_t x2 = vld1q_f32_x4(X2 + j);
                x2.val[0] = vfmaq_f32(x2.val[0], y4.val[0], w2);
                x2.val[1] = vfmaq_f32(x2.val[1], y4.val[1], w2);
                x2.val[2] = vfmaq_f32(x2.val[2], y4.val[2], w2);
                x2.val[3] = vfmaq_f32(x2.val[3], y4.val[3], w2);
                vst1q_f32_x4(X2 + j, x2);
                float32x4x4_t x3 = vld1q_f32_x4(X3 + j);
                x3.val[0] = vfmaq_f32(x3.val[0], y4.val[0], w3);
                x3.val[1] = vfmaq_f32(x3.val[1], y4.val[1], w3);
                x3.val[2] = vfmaq_f32(x3.val[2], y4.val[2], w3);
                x3.val[3] = vfmaq_f32(x3.val[3], y4.val[3], w3);
                vst1q_f32_x4(X3 + j, x3);
            }
            for (; j + 4 <= H; j += 4) {
                float32x4_t y = vaddq_f32(vld1q_f32(mt + j), vld1q_f32(dt + j));
                vst1q_f32(X0 + j, vfmaq_f32(vld1q_f32(X0 + j), y, w0));
                vst1q_f32(X1 + j, vfmaq_f32(vld1q_f32(X1 + j), y, w1));
                vst1q_f32(X2 + j, vfmaq_f32(vld1q_f32(X2 + j), y, w2));
                vst1q_f32(X3 + j, vfmaq_f32(vld1q_f32(X3 + j), y, w3));
            }
            for (; j < H; j++) {
                float y = mt[j] + dt[j];
                X0[j] += y * it[0];
                X1[j] += y * it[1];
                X2[j] += y * it[2];
                X3[j] += y * it[3];
            }
        } else {
            for (int s = 0; s < HC; s++) {
                float * restrict Xs = Xt + (size_t)s * (size_t)H;
                float32x4_t vw = vdupq_n_f32(it[s]);
                int j = 0;
                if (dt) {
                    for (; j + 16 <= H; j += 16) {
                        float32x4x4_t d4 = vld1q_f32_x4(dt + j);
                        float32x4x4_t m4 = vld1q_f32_x4(mt + j);
                        float32x4x4_t xs = vld1q_f32_x4(Xs + j);
                        xs.val[0] = vfmaq_f32(xs.val[0], vaddq_f32(m4.val[0], d4.val[0]), vw);
                        xs.val[1] = vfmaq_f32(xs.val[1], vaddq_f32(m4.val[1], d4.val[1]), vw);
                        xs.val[2] = vfmaq_f32(xs.val[2], vaddq_f32(m4.val[2], d4.val[2]), vw);
                        xs.val[3] = vfmaq_f32(xs.val[3], vaddq_f32(m4.val[3], d4.val[3]), vw);
                        vst1q_f32_x4(Xs + j, xs);
                    }
                    for (; j + 4 <= H; j += 4) {
                        float32x4_t y = vaddq_f32(vld1q_f32(mt + j), vld1q_f32(dt + j));
                        vst1q_f32(Xs + j, vfmaq_f32(vld1q_f32(Xs + j), y, vw));
                    }
                    for (; j < H; j++) Xs[j] += (mt[j] + dt[j]) * it[s];
                } else {
                    for (; j + 16 <= H; j += 16) {
                        float32x4x4_t m4 = vld1q_f32_x4(mt + j);
                        float32x4x4_t xs = vld1q_f32_x4(Xs + j);
                        xs.val[0] = vfmaq_f32(xs.val[0], m4.val[0], vw);
                        xs.val[1] = vfmaq_f32(xs.val[1], m4.val[1], vw);
                        xs.val[2] = vfmaq_f32(xs.val[2], m4.val[2], vw);
                        xs.val[3] = vfmaq_f32(xs.val[3], m4.val[3], vw);
                        vst1q_f32_x4(Xs + j, xs);
                    }
                    for (; j + 4 <= H; j += 4) {
                        vst1q_f32(Xs + j, vfmaq_f32(vld1q_f32(Xs + j), vld1q_f32(mt + j), vw));
                    }
                    for (; j < H; j++) Xs[j] += mt[j] * it[s];
                }
            }
        }
#else
        for (int s = 0; s < HC; s++) {
            float *Xs = Xt + (size_t)s * (size_t)H;
            float w = it[s];
            for (int j = 0; j < H; j++) {
                float y = dt ? (mt[j] + dt[j]) : mt[j];
                Xs[j] += y * w;
            }
        }
#endif
    }
}

void tripi_v4_q4_merge_npu_delta(TriPiV4Q4 *q4, int n, const float *npu_delta_va) {
    if (!q4 || !q4->active || n <= 0 || n > q4->max_pf) return;
    Q4MergeNpuCtx mc = { q4->X_buf, q4->moe_out, npu_delta_va, q4->hc_inj, n, q4->spec.HC, q4->spec.H };
    if (n >= 8 && q4_active_nt(q4) > 1) tripi_v4_parallel(q4->rt, q4_merge_npu_task, &mc);
    else                                q4_merge_npu_task(0, 1, &mc);
}

void tripi_v4_q4_finish_chunk_head(TriPiV4Q4 *q4, int n, float *out_h_final, float *out_h_nextn_opt) {
    if (!q4 || !q4->active || n <= 0 || n > q4->max_pf) return;
    const TriPiV4Q4Spec *s = &q4->spec;
    const float *x_last = q4->X_buf + (size_t)(n - 1) * (size_t)(s->HC * s->H);
    if (out_h_nextn_opt) memcpy(out_h_nextn_opt, x_last, (size_t)s->HC * (size_t)s->H * sizeof(float));
    if (out_h_final) q4_collapse_head_rows(q4, x_last, 1, out_h_final);
}

// ----------------------------------------------------------------------------
// Per-Session Exact Prefix State Cache, Binary Serialization & MHSP v1 Codecs
// ----------------------------------------------------------------------------
static void q4_slot_free_spec(Q4StateSlot *sl) {
    for (int l = 0; l < sl->n_all; l++) {
        if (sl->conv_snap)      free(sl->conv_snap[l]);
        if (sl->gdn_snap)       free(sl->gdn_snap[l]);
        if (sl->spec_conv_in)   free(sl->spec_conv_in[l]);
        if (sl->spec_gdn_qkv)   free(sl->spec_gdn_qkv[l]);
        if (sl->spec_gdn_alpha) free(sl->spec_gdn_alpha[l]);
        if (sl->spec_gdn_beta)  free(sl->spec_gdn_beta[l]);
    }
    free(sl->conv_snap);      sl->conv_snap      = NULL;
    free(sl->gdn_snap);       sl->gdn_snap       = NULL;
    free(sl->spec_conv_in);   sl->spec_conv_in   = NULL;
    free(sl->spec_gdn_qkv);   sl->spec_gdn_qkv   = NULL;
    free(sl->spec_gdn_alpha); sl->spec_gdn_alpha = NULL;
    free(sl->spec_gdn_beta);  sl->spec_gdn_beta  = NULL;
    free(sl->ple_conv_snap);  sl->ple_conv_snap  = NULL;
    free(sl->spec_ple_norm);  sl->spec_ple_norm  = NULL;
    free(sl->spec_h_nextn);   sl->spec_h_nextn   = NULL;
    sl->has_spec = 0;
}

static void q4_slot_free_one(Q4StateSlot *sl) {
    if (!sl->valid && !sl->k_cache) return;
    for (int l = 0; l < sl->n_all; l++) {
        if (sl->k_cache)    tripi_anon_kv_free(sl->k_cache[l], sl->kv_map_bytes);
        if (sl->v_cache)    tripi_anon_kv_free(sl->v_cache[l], sl->kv_map_bytes);
        if (sl->idx_k_raw)  free(sl->idx_k_raw[l]);
        if (sl->idx_k_pool) free(sl->idx_k_pool[l]);
        if (sl->conv_state) free(sl->conv_state[l]);
        if (sl->gdn_state)  free(sl->gdn_state[l]);
    }
    free(sl->k_cache); free(sl->v_cache); free(sl->idx_k_raw); free(sl->idx_k_pool);
    free(sl->conv_state); free(sl->gdn_state);
    q4_slot_free_spec(sl);
    free(sl->ple_conv_state);
    free(sl->tok_hist); free(sl->last_h_nextn);
    memset(sl, 0, sizeof(*sl));
}

void tripi_v4_q4_slot_free_all(TriPiV4Q4 *q4) {
    if (!q4) return;
    for (int i = 0; i < Q4_MAX_SLOTS; i++) q4_slot_free_one(&q4->slots[i]);
}

static int q4_slot_ensure_internal(TriPiV4Q4 *q4, int slot_id, int min_cap, int need_spec) {
    if (!q4 || !q4->active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    if (min_cap < 0 || min_cap > s->tmax) return -2;
    const int n_all  = s->nl + (s->has_mtp ? 1 : 0);
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * (size_t)s->ple_ngram * (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * (size_t)s->H * sizeof(float);

    Q4StateSlot *sl = &q4->slots[slot_id];
    int need_cap = (min_cap < 512) ? 512 : ((min_cap + 511) & ~511);
    if (need_cap > s->tmax) need_cap = s->tmax;

    if (!sl->k_cache || sl->n_all != n_all) {
        q4_slot_free_one(sl);
        sl->n_all = n_all;
        sl->k_cache    = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
        sl->v_cache    = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
        sl->idx_k_raw  = (float   **)calloc((size_t)n_all, sizeof(float   *));
        sl->idx_k_pool = (float   **)calloc((size_t)n_all, sizeof(float   *));
        sl->conv_state = (float   **)calloc((size_t)n_all, sizeof(float   *));
        sl->gdn_state  = (float   **)calloc((size_t)n_all, sizeof(float   *));
        sl->ple_conv_state = (float *)v4_aligned_alloc(ple_sz);
        sl->last_h_nextn   = (float *)v4_aligned_alloc(hn_sz);
        if (!sl->k_cache || !sl->v_cache || !sl->idx_k_raw || !sl->idx_k_pool ||
            !sl->conv_state || !sl->gdn_state || !sl->ple_conv_state || !sl->last_h_nextn) {
            q4_slot_free_one(sl);
            return -3;
        }
        memset(sl->ple_conv_state, 0, ple_sz);
        memset(sl->last_h_nextn, 0, hn_sz);
        for (int l = 0; l < n_all; l++) {
            if (q4->conv_state[l]) {
                sl->conv_state[l] = (float *)v4_aligned_alloc(conv_sz);
                if (!sl->conv_state[l]) { q4_slot_free_one(sl); return -3; }
                memset(sl->conv_state[l], 0, conv_sz);
            }
            if (q4->gdn_state[l]) {
                sl->gdn_state[l] = (float *)v4_aligned_alloc(gdn_sz);
                if (!sl->gdn_state[l]) { q4_slot_free_one(sl); return -3; }
                memset(sl->gdn_state[l], 0, gdn_sz);
            }
        }
    }
    if (need_cap > sl->kv_cap) {
        const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, q4->kv_type);
        const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * (size_t)idx_hd * sizeof(float);
        const int keep_trunk = (sl->n_pos > 0 && sl->n_pos <= sl->kv_cap) ? sl->n_pos : 0;
        const int keep_mtp_raw = (sl->mtp_pos > sl->n_pos) ? sl->mtp_pos : sl->n_pos;
        const int keep_mtp = (keep_mtp_raw > 0 && keep_mtp_raw <= sl->kv_cap) ? keep_mtp_raw : keep_trunk;
        const size_t old_mb = sl->kv_map_bytes;
        uint8_t **new_k = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
        uint8_t **new_v = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
        float   **new_p = (float   **)calloc((size_t)n_all, sizeof(float   *));
        if (!new_k || !new_v || !new_p) {
            free(new_k); free(new_v); free(new_p);
            return -4;
        }
        size_t new_mb = old_mb;
        for (int l = 0; l < n_all; l++) {
            const int kp_div = q4_layer_pool_stride(q4, l);
            const int keep = (l >= s->nl) ? keep_mtp : keep_trunk;
            const int keep_pool = keep / kp_div;
            if (q4->k_cache[l]) {
                size_t mb_k = 0u, mb_v = 0u;
                uint8_t *nk = (uint8_t *)tripi_anon_kv_alloc((size_t)need_cap * kv_rb, &mb_k);
                uint8_t *nv = (uint8_t *)tripi_anon_kv_alloc((size_t)need_cap * kv_rb, &mb_v);
                if (!nk || !nv) {
                    tripi_anon_kv_free(nk, mb_k);
                    tripi_anon_kv_free(nv, mb_v);
                    for (int j = 0; j < l; j++) {
                        tripi_anon_kv_free(new_k[j], new_mb);
                        tripi_anon_kv_free(new_v[j], new_mb);
                        free(new_p[j]);
                    }
                    free(new_k); free(new_v); free(new_p);
                    return -4;
                }
                new_mb = mb_k;
                if (keep > 0 && sl->k_cache[l]) {
                    memcpy(nk, sl->k_cache[l], (size_t)keep * kv_rb);
                    memcpy(nv, sl->v_cache[l], (size_t)keep * kv_rb);
                }
                new_k[l] = nk;
                new_v[l] = nv;
            }
            if (q4->idx_k_raw[l]) {
                const size_t rb_alloc = (raw_ring_bytes > 0) ? raw_ring_bytes : 64u;
                if (!sl->idx_k_raw[l]) {
                    sl->idx_k_raw[l] = (float *)v4_aligned_alloc(rb_alloc);
                    if (!sl->idx_k_raw[l]) {
                        for (int j = 0; j <= l; j++) {
                            tripi_anon_kv_free(new_k[j], new_mb);
                            tripi_anon_kv_free(new_v[j], new_mb);
                            free(new_p[j]);
                        }
                        free(new_k); free(new_v); free(new_p);
                        return -4;
                    }
                    memset(sl->idx_k_raw[l], 0, rb_alloc);
                }
                const size_t pool_bytes = (size_t)(need_cap / kp_div + 2) * (size_t)idx_hd * sizeof(float);
                const size_t pool_alloc = (pool_bytes > 0) ? pool_bytes : 64u;
                float *np = (float *)v4_aligned_alloc(pool_alloc);
                if (!np) {
                    for (int j = 0; j <= l; j++) {
                        tripi_anon_kv_free(new_k[j], new_mb);
                        tripi_anon_kv_free(new_v[j], new_mb);
                        free(new_p[j]);
                    }
                    free(new_k); free(new_v); free(new_p);
                    return -4;
                }
                memset(np, 0, pool_alloc);
                if (keep_pool > 0 && idx_hd > 0 && sl->idx_k_pool[l]) {
                    memcpy(np, sl->idx_k_pool[l], (size_t)keep_pool * (size_t)idx_hd * sizeof(float));
                }
                new_p[l] = np;
            }
        }
        int32_t *nth = (int32_t *)v4_aligned_alloc((size_t)need_cap * sizeof(int32_t));
        if (!nth) {
            for (int j = 0; j < n_all; j++) {
                tripi_anon_kv_free(new_k[j], new_mb);
                tripi_anon_kv_free(new_v[j], new_mb);
                free(new_p[j]);
            }
            free(new_k); free(new_v); free(new_p);
            return -4;
        }
        if (keep_trunk > 0 && sl->tok_hist) memcpy(nth, sl->tok_hist, (size_t)keep_trunk * sizeof(int32_t));
        for (int i = keep_trunk; i < need_cap; i++) nth[i] = -1;
        for (int l = 0; l < n_all; l++) {
            if (new_k[l]) {
                tripi_anon_kv_free(sl->k_cache[l], old_mb);
                tripi_anon_kv_free(sl->v_cache[l], old_mb);
                sl->k_cache[l] = new_k[l];
                sl->v_cache[l] = new_v[l];
            }
            if (new_p[l]) {
                free(sl->idx_k_pool[l]);
                sl->idx_k_pool[l] = new_p[l];
            }
        }
        free(new_k); free(new_v); free(new_p);
        free(sl->tok_hist);
        sl->tok_hist = nth;
        sl->kv_cap = need_cap;
        sl->kv_map_bytes = new_mb;
    }
    if (need_spec && !sl->has_spec) {
        sl->conv_snap      = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->gdn_snap       = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->spec_conv_in   = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->spec_gdn_qkv   = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->spec_gdn_alpha = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->spec_gdn_beta  = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->ple_conv_snap  = (float  *)v4_aligned_calloc(ple_sz);
        sl->spec_ple_norm  = (float  *)v4_aligned_calloc((size_t)16 * (size_t)s->HC * (size_t)s->H * sizeof(float));
        sl->spec_h_nextn   = (float  *)v4_aligned_calloc((size_t)16 * (size_t)s->HC * (size_t)s->H * sizeof(float));
        if (!sl->conv_snap || !sl->gdn_snap || !sl->spec_conv_in || !sl->spec_gdn_qkv ||
            !sl->spec_gdn_alpha || !sl->spec_gdn_beta || !sl->ple_conv_snap ||
            !sl->spec_ple_norm || !sl->spec_h_nextn) {
            q4_slot_free_spec(sl);
            return -5;
        }
        for (int l = 0; l < n_all; l++) {
            if (q4->conv_state[l]) {
                sl->conv_snap[l]      = (float *)v4_aligned_calloc(conv_sz);
                sl->gdn_snap[l]       = (float *)v4_aligned_calloc(gdn_sz);
                sl->spec_conv_in[l]   = (float *)v4_aligned_calloc((size_t)16 * (size_t)gdn_c * sizeof(float));
                sl->spec_gdn_qkv[l]   = (float *)v4_aligned_calloc((size_t)16 * (size_t)gdn_c * sizeof(float));
                sl->spec_gdn_alpha[l] = (float *)v4_aligned_calloc((size_t)16 * (size_t)s->gdn_nv * sizeof(float));
                sl->spec_gdn_beta[l]  = (float *)v4_aligned_calloc((size_t)16 * (size_t)s->gdn_nv * sizeof(float));
                if (!sl->conv_snap[l] || !sl->gdn_snap[l] || !sl->spec_conv_in[l] ||
                    !sl->spec_gdn_qkv[l] || !sl->spec_gdn_alpha[l] || !sl->spec_gdn_beta[l]) {
                    q4_slot_free_spec(sl);
                    return -5;
                }
            }
        }
        sl->has_spec = 1;
    }
    sl->valid = 1;
    return 0;
}

int tripi_v4_q4_slot_ensure(TriPiV4Q4 *q4, int slot_id, int min_cap, int need_spec) {
    return q4_slot_ensure_internal(q4, slot_id, min_cap, need_spec);
}

int tripi_v4_q4_slot_reset(TriPiV4Q4 *q4, int slot_id) {
    if (!q4 || !q4->active) return -1;
    int init_cap = (q4->spec.tmax < 512) ? q4->spec.tmax : 512;
    if (q4_slot_ensure_internal(q4, slot_id, init_cap, 0) != 0) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    Q4StateSlot *sl = &q4->slots[slot_id];
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * (size_t)s->ple_ngram * (size_t)s->HC * (size_t)s->H * sizeof(float);
    for (int l = 0; l < sl->n_all; l++) {
        if (sl->k_cache[l])    tripi_anon_kv_dontneed(sl->k_cache[l], sl->kv_map_bytes);
        if (sl->v_cache[l])    tripi_anon_kv_dontneed(sl->v_cache[l], sl->kv_map_bytes);
        if (sl->conv_state[l]) memset(sl->conv_state[l], 0, conv_sz);
        if (sl->gdn_state[l])  memset(sl->gdn_state[l],  0, gdn_sz);
        if (sl->has_spec) {
            if (sl->conv_snap && sl->conv_snap[l]) memset(sl->conv_snap[l], 0, conv_sz);
            if (sl->gdn_snap  && sl->gdn_snap[l])  memset(sl->gdn_snap[l],  0, gdn_sz);
        }
        if (sl->idx_k_raw[l] && s->idx_hd > 0) {
            memset(sl->idx_k_raw[l], 0, (size_t)Q4_IDX_RAW_RING * (size_t)s->idx_hd * sizeof(float));
        }
    }
    memset(sl->ple_conv_state, 0, ple_sz);
    if (sl->has_spec) {
        if (sl->ple_conv_snap) memset(sl->ple_conv_snap, 0, ple_sz);
        if (sl->spec_ple_norm) memset(sl->spec_ple_norm, 0, (size_t)16 * (size_t)s->HC * (size_t)s->H * sizeof(float));
        if (sl->spec_h_nextn)  memset(sl->spec_h_nextn,  0, (size_t)16 * (size_t)s->HC * (size_t)s->H * sizeof(float));
    }
    memset(sl->last_h_nextn, 0, (size_t)s->HC * (size_t)s->H * sizeof(float));
    for (int i = 0; i < sl->kv_cap; i++) sl->tok_hist[i] = -1;
    sl->n_pos            = 0;
    sl->mtp_pos          = 0;
    sl->gdn_spec_active  = 0;
    sl->gdn_spec_written = 0;
    sl->valid            = 1;
    return 0;
}

int tripi_v4_q4_slot_copy(TriPiV4Q4 *q4, int dst_slot, int src_slot) {
    if (!q4 || !q4->active || dst_slot < 0 || dst_slot >= Q4_MAX_SLOTS ||
        src_slot < 0 || src_slot >= Q4_MAX_SLOTS) return -1;
    if (dst_slot == src_slot) return 0;
    Q4StateSlot *src = &q4->slots[src_slot];
    if (!src->valid) return -1;
    if (q4_slot_ensure_internal(q4, dst_slot, src->n_pos, 0) != 0) return -1;
    Q4StateSlot *dst = &q4->slots[dst_slot];
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all  = src->n_all;
    const int n_pos  = src->n_pos;
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * (size_t)s->ple_ngram * (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t kv_rb   = v4_kv_row_bytes(s->NKV, s->HD, q4->kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * (size_t)idx_hd * sizeof(float);

    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(q4, l);
        if (dst->k_cache[l] && src->k_cache[l] && n_pos > 0) {
            memcpy(dst->k_cache[l], src->k_cache[l], (size_t)n_pos * kv_rb);
            memcpy(dst->v_cache[l], src->v_cache[l], (size_t)n_pos * kv_rb);
        }
        if (dst->idx_k_raw[l] && src->idx_k_raw[l] && n_pos > 0 && idx_hd > 0) {
            memcpy(dst->idx_k_raw[l], src->idx_k_raw[l], raw_ring_bytes);
            if (n_pool > 0) {
                memcpy(dst->idx_k_pool[l], src->idx_k_pool[l], (size_t)n_pool * (size_t)idx_hd * sizeof(float));
            }
        }
        if (dst->conv_state[l] && src->conv_state[l]) memcpy(dst->conv_state[l], src->conv_state[l], conv_sz);
        if (dst->gdn_state[l]  && src->gdn_state[l])  memcpy(dst->gdn_state[l],  src->gdn_state[l],  gdn_sz);
    }
    memcpy(dst->ple_conv_state, src->ple_conv_state, ple_sz);
    if (n_pos > 0) memcpy(dst->tok_hist, src->tok_hist, (size_t)n_pos * sizeof(int32_t));
    for (int i = n_pos; i < dst->kv_cap; i++) dst->tok_hist[i] = -1;
    memcpy(dst->last_h_nextn, src->last_h_nextn, hn_sz);
    dst->n_pos            = n_pos;
    dst->mtp_pos          = n_pos;
    dst->gdn_spec_active  = 0;
    dst->gdn_spec_written = 0;
    dst->valid            = 1;
    return 0;
}

int tripi_v4_q4_slot_get_pos(const TriPiV4Q4 *q4, int slot_id) {
    if (!q4 || !q4->active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !q4->slots[slot_id].valid) return -1;
    return q4->slots[slot_id].n_pos;
}

int tripi_v4_q4_slot_get_last_h(const TriPiV4Q4 *q4, int slot_id, float *out_8192) {
    if (!q4 || !q4->active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS ||
        !q4->slots[slot_id].valid || !out_8192) return -1;
    memcpy(out_8192, q4->slots[slot_id].last_h_nextn, (size_t)q4->spec.HC * (size_t)q4->spec.H * sizeof(float));
    return 0;
}

static size_t q4_slot_blob_size_for_pos(const TriPiV4Q4 *q4, int n_pos) {
    if (!q4 || !q4->active || n_pos < 0 || n_pos > q4->spec.tmax) return 0;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all  = s->nl + (s->has_mtp ? 1 : 0);
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * (size_t)s->ple_ngram * (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t kv_rb   = v4_kv_row_bytes(s->NKV, s->HD, q4->kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * (size_t)idx_hd * sizeof(float);

    size_t total = 16u; /* int32_t header: { n_pos, n_all, kv_type, idx_hd } */
    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(q4, l);
        if (q4->k_cache[l] && n_pos > 0)    total += 2u * (size_t)n_pos * kv_rb;
        if (q4->idx_k_raw[l] && n_pos > 0)  total += raw_ring_bytes + (size_t)n_pool * (size_t)idx_hd * sizeof(float);
        if (q4->conv_state[l])              total += conv_sz;
        if (q4->gdn_state[l])               total += gdn_sz;
    }
    total += ple_sz + (size_t)n_pos * sizeof(int32_t) + hn_sz;
    return total;
}

size_t tripi_v4_q4_slot_serialized_size(const TriPiV4Q4 *q4, int slot_id) {
    if (!q4 || !q4->active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !q4->slots[slot_id].valid) return 0;
    return q4_slot_blob_size_for_pos(q4, q4->slots[slot_id].n_pos);
}

int tripi_v4_q4_slot_serialize(
    const TriPiV4Q4 *q4, int slot_id, void *buf, size_t buf_cap, size_t *out_bytes
) {
    if (out_bytes) *out_bytes = 0;
    if (!q4 || !q4->active || !buf || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !q4->slots[slot_id].valid) return -1;
    const Q4StateSlot *src = &q4->slots[slot_id];
    const int n_pos = src->n_pos;
    size_t need = q4_slot_blob_size_for_pos(q4, n_pos);
    if (need == 0 || buf_cap < need) return -2;

    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all  = s->nl + (s->has_mtp ? 1 : 0);
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * (size_t)s->ple_ngram * (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t kv_rb   = v4_kv_row_bytes(s->NKV, s->HD, q4->kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * (size_t)idx_hd * sizeof(float);

    uint8_t *p = (uint8_t *)buf;
    int32_t hdr[4] = { n_pos, n_all, q4->kv_type, idx_hd };
    memcpy(p, hdr, sizeof(hdr));
    p += sizeof(hdr);

    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(q4, l);
        if (q4->k_cache[l] && n_pos > 0) {
            memcpy(p, src->k_cache[l], (size_t)n_pos * kv_rb); p += (size_t)n_pos * kv_rb;
            memcpy(p, src->v_cache[l], (size_t)n_pos * kv_rb); p += (size_t)n_pos * kv_rb;
        }
        if (q4->idx_k_raw[l] && n_pos > 0 && idx_hd > 0) {
            memcpy(p, src->idx_k_raw[l], raw_ring_bytes); p += raw_ring_bytes;
            if (n_pool > 0) {
                memcpy(p, src->idx_k_pool[l], (size_t)n_pool * (size_t)idx_hd * sizeof(float));
                p += (size_t)n_pool * (size_t)idx_hd * sizeof(float);
            }
        }
        if (q4->conv_state[l]) { memcpy(p, src->conv_state[l], conv_sz); p += conv_sz; }
        if (q4->gdn_state[l])  { memcpy(p, src->gdn_state[l],  gdn_sz);  p += gdn_sz; }
    }
    memcpy(p, src->ple_conv_state, ple_sz); p += ple_sz;
    if (n_pos > 0) { memcpy(p, src->tok_hist, (size_t)n_pos * sizeof(int32_t)); p += (size_t)n_pos * sizeof(int32_t); }
    memcpy(p, src->last_h_nextn, hn_sz); p += hn_sz;
    if (out_bytes) *out_bytes = need;
    return 0;
}

int tripi_v4_q4_slot_deserialize(
    TriPiV4Q4 *q4, int slot_id, const void *buf, size_t len, int *out_n_pos
) {
    if (out_n_pos) *out_n_pos = 0;
    if (!q4 || !q4->active || !buf || len < 16u || slot_id < 0 || slot_id >= Q4_MAX_SLOTS) return -1;
    const uint8_t *p = (const uint8_t *)buf;
    int32_t hdr[4];
    memcpy(hdr, p, sizeof(hdr));
    p += sizeof(hdr);
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all_exp = s->nl + (s->has_mtp ? 1 : 0);
    const int n_pos = hdr[0], n_all = hdr[1], kv_type = hdr[2], idx_hd = hdr[3];
    if (n_pos < 0 || n_pos > s->tmax || n_all != n_all_exp || kv_type != q4->kv_type || idx_hd != s->idx_hd) return -2;
    size_t expect = q4_slot_blob_size_for_pos(q4, n_pos);
    if (expect == 0 || len != expect) return -3;
    if (q4_slot_ensure_internal(q4, slot_id, n_pos, 0) != 0) return -4;

    Q4StateSlot *dst = &q4->slots[slot_id];
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * (size_t)s->ple_ngram * (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t kv_rb   = v4_kv_row_bytes(s->NKV, s->HD, q4->kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * (size_t)idx_hd * sizeof(float);

    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(q4, l);
        if (q4->k_cache[l] && n_pos > 0) {
            memcpy(dst->k_cache[l], p, (size_t)n_pos * kv_rb); p += (size_t)n_pos * kv_rb;
            memcpy(dst->v_cache[l], p, (size_t)n_pos * kv_rb); p += (size_t)n_pos * kv_rb;
        }
        if (q4->idx_k_raw[l] && n_pos > 0 && idx_hd > 0) {
            memcpy(dst->idx_k_raw[l], p, raw_ring_bytes); p += raw_ring_bytes;
            if (n_pool > 0) {
                memcpy(dst->idx_k_pool[l], p, (size_t)n_pool * (size_t)idx_hd * sizeof(float));
                p += (size_t)n_pool * (size_t)idx_hd * sizeof(float);
            }
        }
        if (q4->conv_state[l]) { memcpy(dst->conv_state[l], p, conv_sz); p += conv_sz; }
        if (q4->gdn_state[l])  { memcpy(dst->gdn_state[l],  p, gdn_sz);  p += gdn_sz; }
    }
    memcpy(dst->ple_conv_state, p, ple_sz); p += ple_sz;
    if (n_pos > 0) { memcpy(dst->tok_hist, p, (size_t)n_pos * sizeof(int32_t)); p += (size_t)n_pos * sizeof(int32_t); }
    for (int i = n_pos; i < dst->kv_cap; i++) dst->tok_hist[i] = -1;
    memcpy(dst->last_h_nextn, p, hn_sz); p += hn_sz;
    dst->n_pos            = n_pos;
    dst->mtp_pos          = n_pos;
    dst->gdn_spec_active  = 0;
    dst->gdn_spec_written = 0;
    dst->valid            = 1;
    if (out_n_pos) *out_n_pos = n_pos;
    return 0;
}

// ----------------------------------------------------------------------------
// Qwen4 MHSP v1 Hybrid-State Page Wrappers (thin live-slot adapters)
// ----------------------------------------------------------------------------
static void q4_mhsp_geom_from_spec(const TriPiV4Q4 *q4, TriPiQ4MhspGeometry *g) {
    const TriPiV4Q4Spec *s = &q4->spec;
    memset(g, 0, sizeof(*g));
    uint32_t n_qsa = 0, n_gdn = 0, ple_idx = 0;
    int eff_kpool = s->idx_kpool;
    for (int l = 0; l < s->nl; l++) {
        if (q4->layers[l].is_recr) n_gdn++;
        else {
            n_qsa++;
            if (eff_kpool <= 0 && q4->layers[l].qsa_kpool > 0) eff_kpool = q4->layers[l].qsa_kpool;
        }
        if (q4->layers[l].is_ple) ple_idx = (uint32_t)l;
    }
    g->hidden     = (uint32_t)s->H;
    g->n_layers   = (uint32_t)s->nl;
    g->n_qsa      = n_qsa;
    g->n_gdn      = n_gdn;
    g->n_kv_heads = (uint32_t)s->NKV;
    g->head_dim   = (uint32_t)s->HD;
    g->idx_hd     = (uint32_t)s->idx_hd;
    g->idx_kpool  = (uint32_t)((eff_kpool > 0) ? eff_kpool : 4);
    g->ple_index  = ple_idx;
    g->hc         = (uint32_t)s->HC;
    g->gdn_nk     = (uint32_t)s->gdn_nk;
    g->gdn_nv     = (uint32_t)s->gdn_nv;
    g->gdn_dk     = (uint32_t)s->gdn_dk;
    g->gdn_dv     = (uint32_t)s->gdn_dv;
    g->gdn_dconv  = (uint32_t)s->gdn_dconv;
    g->ple_conv_k = (uint32_t)s->ple_conv_k;
    g->ple_ngram  = (uint32_t)s->ple_ngram;
    g->vocab      = (uint32_t)s->vocab;
    g->kv_type    = (uint8_t)q4->kv_type;
    g->has_mtp    = (uint8_t)(s->has_mtp ? 1 : 0);
}

static uint8_t q4_mhsp_layer_type(const TriPiV4Q4 *q4, int l) {
    if (l >= q4->spec.nl) return TRIPI_Q4_MHSP_LAYER_TYPE_MTP;
    return q4->layers[l].is_recr ? TRIPI_Q4_MHSP_LAYER_TYPE_GDN : TRIPI_Q4_MHSP_LAYER_TYPE_QSA;
}

static void q4_mhsp_view_from_slot(
    const TriPiV4Q4 *q4, TriPiQ4MhspView *v, TriPiQ4MhspLayer *layers,
    const Q4StateSlot *sl, int n_pos
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    memset(v, 0, sizeof(*v));
    q4_mhsp_geom_from_spec(q4, &v->geom);
    v->n_pos   = (uint32_t)n_pos;
    v->tmax    = (uint32_t)s->tmax;
    v->mtp_pos = (uint32_t)sl->mtp_pos;
    v->kv_cap  = (uint32_t)sl->kv_cap;
    v->n_rows  = (uint32_t)n_all;
    v->layers  = layers;
    for (int l = 0; l < n_all; l++) {
        TriPiQ4MhspLayer *L = &layers[l];
        memset(L, 0, sizeof(*L));
        L->layer_id    = (uint16_t)l;
        L->layer_type  = q4_mhsp_layer_type(q4, l);
        L->pool_stride = (uint32_t)q4_layer_pool_stride(q4, l);
        if (q4->k_cache[l] && sl->k_cache[l] && sl->v_cache[l] && n_pos > 0) {
            L->presence |= TRIPI_Q4_MHSP_PRESENCE_KV;
            L->k_bytes   = sl->k_cache[l];
            L->v_bytes   = sl->v_cache[l];
        }
        if (L->layer_type == TRIPI_Q4_MHSP_LAYER_TYPE_QSA && s->idx_hd > 0 &&
            q4->idx_k_raw[l] && sl->idx_k_raw[l] && sl->idx_k_pool[l] && n_pos > 0) {
            L->idx_ring    = sl->idx_k_raw[l];
            L->idx_pooled  = sl->idx_k_pool[l];
            if (q4->layers[l].idx_k_w != NULL) {
                L->presence |= TRIPI_Q4_MHSP_PRESENCE_INDEXER;
            }
        }
        if (q4->conv_state[l] && sl->conv_state[l]) {
            L->presence   |= TRIPI_Q4_MHSP_PRESENCE_CONV;
            L->conv_state  = sl->conv_state[l];
        }
        if (q4->gdn_state[l] && sl->gdn_state[l]) {
            L->presence  |= TRIPI_Q4_MHSP_PRESENCE_GDN;
            L->gdn_state  = sl->gdn_state[l];
        }
    }
    v->ple_conv     = sl->ple_conv_state;
    v->tok_hist     = sl->tok_hist;
    v->last_h_nextn = sl->last_h_nextn;
    if (sl->tok_hist && n_pos > 0) {
        tripi_hybrid_prefix_token_sha256(sl->tok_hist, (uint32_t)n_pos, v->prefix_token_sha256);
    }
}

size_t tripi_v4_q4_slot_mhsp_size_ex(
    const TriPiV4Q4 *q4, int slot_id, TriPiHybridRecurrentQuant rq
) {
    if (!q4 || !q4->active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !q4->slots[slot_id].valid) return 0;
    const Q4StateSlot *sl = &q4->slots[slot_id];
    const int n_all = q4->spec.nl + (q4->spec.has_mtp ? 1 : 0);
    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)n_all, sizeof(TriPiQ4MhspLayer));
    if (!layers) return 0;
    TriPiQ4MhspView v;
    q4_mhsp_view_from_slot(q4, &v, layers, sl, sl->n_pos);
    size_t need = tripi_q4_mhsp_size_ex(&v, rq, NULL, 0);
    free(layers);
    return need;
}

size_t tripi_v4_q4_slot_mhsp_size(const TriPiV4Q4 *q4, int slot_id) {
    return tripi_v4_q4_slot_mhsp_size_ex(q4, slot_id, TRIPI_HYBRID_RECURRENT_FP32);
}

int tripi_v4_q4_slot_mhsp_serialize_ex(
    const TriPiV4Q4 *q4, int slot_id, TriPiHybridRecurrentQuant rq,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt, const uint8_t *prefix_sha_opt,
    void *buf, size_t buf_cap, size_t *out_bytes,
    char *err, size_t err_cap
) {
    if (out_bytes) *out_bytes = 0;
    if (err && err_cap > 0u) err[0] = '\0';
    if (!q4 || !q4->active || !buf || !model_fp || !tokenizer_fp ||
        slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !q4->slots[slot_id].valid) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "qwen4 slot MHSP serialize: invalid argument or inactive slot");
        return -1;
    }
    const Q4StateSlot *src = &q4->slots[slot_id];
    if (src->mtp_pos != src->n_pos) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "qwen4 slot MHSP serialize: mtp_pos != n_pos");
        return -2; /* fail closed: partial MTP state */
    }
    const int n_all = q4->spec.nl + (q4->spec.has_mtp ? 1 : 0);
    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)n_all, sizeof(TriPiQ4MhspLayer));
    if (!layers) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "qwen4 slot MHSP serialize: out of memory");
        return -3;
    }
    TriPiQ4MhspView v;
    q4_mhsp_view_from_slot(q4, &v, layers, src, src->n_pos);
    memcpy(v.model_fingerprint, model_fp, TRIPI_SHA256_BYTES);
    memcpy(v.tokenizer_fingerprint, tokenizer_fp, TRIPI_SHA256_BYTES);
    if (adapter_fp_opt) memcpy(v.adapter_fingerprint, adapter_fp_opt, TRIPI_SHA256_BYTES);
    if (prefix_sha_opt) {
        memcpy(v.prefix_token_sha256, prefix_sha_opt, TRIPI_SHA256_BYTES);
    } else if (src->tok_hist && src->n_pos > 0) {
        tripi_hybrid_prefix_token_sha256(src->tok_hist, (uint32_t)src->n_pos, v.prefix_token_sha256);
    }
    int rc = tripi_q4_mhsp_serialize_ex(&v, rq, (uint8_t *)buf, buf_cap, out_bytes, err, err_cap);
    free(layers);
    return rc == 0 ? 0 : -4;
}

int tripi_v4_q4_slot_mhsp_serialize(
    const TriPiV4Q4 *q4, int slot_id,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt, const uint8_t *prefix_sha_opt,
    void *buf, size_t buf_cap, size_t *out_bytes
) {
    return tripi_v4_q4_slot_mhsp_serialize_ex(q4, slot_id, TRIPI_HYBRID_RECURRENT_FP32,
                                              model_fp, tokenizer_fp, adapter_fp_opt, prefix_sha_opt,
                                              buf, buf_cap, out_bytes, NULL, 0u);
}

static int q4_slot_mhsp_restore_common(
    TriPiV4Q4 *q4, int slot_id, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    uint8_t *out_prefix_sha_opt, int *out_n_pos, int qsa_only
) {
    if (out_n_pos) *out_n_pos = 0;
    if (!q4 || !q4->active || !page || !model_fp || !tokenizer_fp ||
        slot_id < 0 || slot_id >= Q4_MAX_SLOTS) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);

    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)n_all, sizeof(TriPiQ4MhspLayer));
    uint8_t *types = (uint8_t *)calloc((size_t)n_all, 1u);
    if (!layers || !types) { free(layers); free(types); return -2; }

    TriPiQ4MhspExpect expect;
    memset(&expect, 0, sizeof(expect));
    q4_mhsp_geom_from_spec(q4, &expect.geom);
    expect.tmax = (uint32_t)s->tmax;
    memcpy(expect.model_fingerprint, model_fp, TRIPI_SHA256_BYTES);
    memcpy(expect.tokenizer_fingerprint, tokenizer_fp, TRIPI_SHA256_BYTES);
    expect.check_adapter = 0;
    expect.check_mrope_sec = 1; /* Qwen4 does not support Canvas M-RoPE */
    for (int l = 0; l < n_all; l++) types[l] = q4_mhsp_layer_type(q4, l);
    expect.layer_types = types;

    char err[160];
    if (tripi_q4_mhsp_validate((const uint8_t *)page, len, &expect, err, sizeof(err)) != 0) {
        free(layers); free(types);
        return -3;
    }
    const uint8_t *p = (const uint8_t *)page;
    const uint32_t n_pos = (uint32_t)p[16] | ((uint32_t)p[17] << 8) |
                           ((uint32_t)p[18] << 16) | ((uint32_t)p[19] << 24);
    if (q4_slot_ensure_internal(q4, slot_id, (int)n_pos, 0) != 0) {
        free(layers); free(types);
        return -4;
    }

    Q4StateSlot *dst = &q4->slots[slot_id];
    TriPiQ4MhspView v;
    q4_mhsp_view_from_slot(q4, &v, layers, dst, (int)n_pos);
    int rc = qsa_only
             ? tripi_q4_mhsp_restore_qsa_only(p, len, &expect, &v, err, sizeof(err))
             : tripi_q4_mhsp_restore(p, len, &expect, &v, err, sizeof(err));
    if (rc != 0) {
        free(layers); free(types);
        return -5;
    }

    dst->n_pos   = (int)v.n_pos;
    dst->mtp_pos = (int)v.n_pos;
    for (int i = dst->n_pos; i < dst->kv_cap; i++) dst->tok_hist[i] = -1;
    dst->gdn_spec_active  = 0;
    dst->gdn_spec_written = 0;
    dst->valid = 1;
    if (out_prefix_sha_opt) memcpy(out_prefix_sha_opt, v.prefix_token_sha256, TRIPI_SHA256_BYTES);
    if (out_n_pos) *out_n_pos = dst->n_pos;
    free(layers); free(types);
    return 0;
}

int tripi_v4_q4_slot_mhsp_restore(
    TriPiV4Q4 *q4, int slot_id, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    uint8_t *out_prefix_sha_opt, int *out_n_pos
) {
    return q4_slot_mhsp_restore_common(q4, slot_id, page, len, model_fp, tokenizer_fp,
                                       out_prefix_sha_opt, out_n_pos, 0);
}

int tripi_v4_q4_slot_mhsp_restore_qsa_only(
    TriPiV4Q4 *q4, int slot_id, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    uint8_t *out_prefix_sha_opt, int *out_n_pos
) {
    return q4_slot_mhsp_restore_common(q4, slot_id, page, len, model_fp, tokenizer_fp,
                                       out_prefix_sha_opt, out_n_pos, 1);
}

int tripi_v4_q4_mhsp_validate(
    const TriPiV4Q4 *q4, const void *page, size_t len,
    const uint8_t *model_fp, const uint8_t *tokenizer_fp,
    const uint8_t *adapter_fp_opt, char *err, size_t err_cap
) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!page || !model_fp || !tokenizer_fp) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "qwen4 hybrid page validation: null argument");
        return -1;
    }
    if (!q4 || !q4->active) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "qwen4 model is not loaded");
        return -1;
    }
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    if (n_all <= 0) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "qwen4 served layer count is empty");
        return -1;
    }
    uint8_t *types = (uint8_t *)calloc((size_t)n_all, 1u);
    if (!types) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "out of memory validating the qwen4 page");
        return -2;
    }

    TriPiQ4MhspExpect expect;
    memset(&expect, 0, sizeof(expect));
    q4_mhsp_geom_from_spec(q4, &expect.geom);
    expect.tmax = (uint32_t)s->tmax;
    memcpy(expect.model_fingerprint, model_fp, TRIPI_SHA256_BYTES);
    memcpy(expect.tokenizer_fingerprint, tokenizer_fp, TRIPI_SHA256_BYTES);
    if (adapter_fp_opt) {
        memcpy(expect.adapter_fingerprint, adapter_fp_opt, TRIPI_SHA256_BYTES);
        expect.check_adapter = 1;
    }
    expect.check_mrope_sec = 1; /* Qwen4 does not support Canvas M-RoPE */
    for (int l = 0; l < n_all; l++) types[l] = q4_mhsp_layer_type(q4, l);
    expect.layer_types = types;

    int rc = tripi_q4_mhsp_validate((const uint8_t *)page, len, &expect, err, err_cap);
    free(types);
    return rc == 0 ? 0 : -3;
}

int tripi_v4_q4_slot_save(TriPiV4Q4 *q4, int slot_id, int n_pos, const float *last_h_nextn_opt) {
    if (!q4 || !q4->active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || n_pos < 0 || n_pos > q4->spec.tmax) return -1;
    if (q4_slot_ensure_internal(q4, slot_id, n_pos, 0) != 0) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all  = s->nl + (s->has_mtp ? 1 : 0);
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * (size_t)s->ple_ngram * (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * (size_t)s->H * sizeof(float);

    Q4StateSlot *sl = &q4->slots[slot_id];
    const size_t kv_rb = v4_kv_row_bytes(s->NKV, s->HD, q4->kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * (size_t)idx_hd * sizeof(float);
    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(q4, l);
        if (q4->k_cache[l] && n_pos > 0) {
            memcpy(sl->k_cache[l], q4->k_cache[l], (size_t)n_pos * kv_rb);
            memcpy(sl->v_cache[l], q4->v_cache[l], (size_t)n_pos * kv_rb);
        }
        if (q4->idx_k_raw[l] && n_pos > 0 && idx_hd > 0) {
            memcpy(sl->idx_k_raw[l], q4->idx_k_raw[l], raw_ring_bytes);
            if (n_pool > 0) {
                memcpy(sl->idx_k_pool[l], q4->idx_k_pool[l], (size_t)n_pool * (size_t)idx_hd * sizeof(float));
            }
        }
        if (q4->conv_state[l]) memcpy(sl->conv_state[l], q4->conv_state[l], conv_sz);
        if (q4->gdn_state[l])  memcpy(sl->gdn_state[l],  q4->gdn_state[l],  gdn_sz);
    }
    memcpy(sl->ple_conv_state, q4->ple_conv_state, ple_sz);
    if (n_pos > 0) memcpy(sl->tok_hist, q4->tok_hist, (size_t)n_pos * sizeof(int32_t));
    for (int i = n_pos; i < sl->kv_cap; i++) sl->tok_hist[i] = -1;
    if (last_h_nextn_opt) memcpy(sl->last_h_nextn, last_h_nextn_opt, hn_sz);
    else                  memset(sl->last_h_nextn, 0, hn_sz);
    sl->n_pos            = n_pos;
    sl->mtp_pos          = n_pos;
    sl->gdn_spec_active  = 0;
    sl->gdn_spec_written = 0;
    sl->valid            = 1;
    return 0;
}

int tripi_v4_q4_slot_load(TriPiV4Q4 *q4, int slot_id, int *out_n_pos, float *out_last_h_nextn_opt) {
    if (!q4 || !q4->active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS) return -1;
    Q4StateSlot *sl = &q4->slots[slot_id];
    if (!sl->valid) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int n_all  = sl->n_all;
    const int n_pos  = sl->n_pos;
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * (size_t)s->ple_ngram * (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * (size_t)s->H * sizeof(float);
    const size_t kv_rb   = v4_kv_row_bytes(s->NKV, s->HD, q4->kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * (size_t)idx_hd * sizeof(float);

    q4->gdn_spec_active       = 0;
    q4->gdn_spec_written      = 0;
    q4->in_verify             = 0;
    q4->spec_capture          = 0;
    q4->next_verify_keep_rows = 0;
    q4->spec_keep_rows        = 0;
    q4->spec_exact_replay     = 0;

    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(q4, l);
        if (q4->k_cache[l] && sl->k_cache[l] && n_pos > 0) {
            memcpy(q4->k_cache[l], sl->k_cache[l], (size_t)n_pos * kv_rb);
            memcpy(q4->v_cache[l], sl->v_cache[l], (size_t)n_pos * kv_rb);
        }
        if (q4->idx_k_raw[l] && sl->idx_k_raw[l] && n_pos > 0 && idx_hd > 0) {
            memcpy(q4->idx_k_raw[l], sl->idx_k_raw[l], raw_ring_bytes);
            if (n_pool > 0) {
                memcpy(q4->idx_k_pool[l], sl->idx_k_pool[l], (size_t)n_pool * (size_t)idx_hd * sizeof(float));
            }
        }
        if (q4->conv_state[l] && sl->conv_state[l]) memcpy(q4->conv_state[l], sl->conv_state[l], conv_sz);
        if (q4->gdn_state[l]  && sl->gdn_state[l])  memcpy(q4->gdn_state[l],  sl->gdn_state[l],  gdn_sz);
    }
    memcpy(q4->ple_conv_state, sl->ple_conv_state, ple_sz);
    if (n_pos > 0) memcpy(q4->tok_hist, sl->tok_hist, (size_t)n_pos * sizeof(int32_t));
    for (int i = n_pos; i < s->tmax; i++) q4->tok_hist[i] = -1;
    if (out_last_h_nextn_opt) memcpy(out_last_h_nextn_opt, sl->last_h_nextn, hn_sz);
    if (out_n_pos) *out_n_pos = n_pos;
    return 0;
}

// ----------------------------------------------------------------------------
// Multi-Slot Continuous Batched Layer Primitives (B=1..8 shared dense/MoE!)
// ----------------------------------------------------------------------------
static int q4_ple_apply_multi(
    TriPiV4Q4 *q4, const TriPiV4Q4Layer *L, float *X,
    int B, const int32_t *sids, const int32_t *pos0s, const int32_t *offs, const int32_t *lens,
    int total_n, int spec_capture
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int H = s->H, HC = s->HC, D = HC * H;
    const int n_gram = s->ple_ngram, per_g = s->ple_hpn;
    const int n_h = (n_gram - 1) * per_g;
    const int64_t eos = (int64_t)s->ple_eos_id;
    const int nt = q4_active_nt(q4);

    if (n_h <= 0 || n_h > 32 || n_gram < 2 || n_gram > 4) {
        q4->last_io_error = -EINVAL;
        return -EINVAL;
    }

    uint32_t *rows = (uint32_t *)malloc((size_t)total_n * (size_t)n_h * sizeof(uint32_t));
    if (!rows) {
        q4->last_io_error = -ENOMEM;
        return -ENOMEM;
    }
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[sids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        if (pos0 == 0) {
            memset(sl->ple_conv_state, 0, (size_t)(s->ple_conv_k - 1) * (size_t)n_gram * (size_t)D * sizeof(float));
        }
        for (int t = 0; t < n; t++) {
            const int p = pos0 + t;
            uint64_t ctx[4];
            ctx[0] = (uint64_t)(uint32_t)sl->tok_hist[p];
            int cut = 0;
            for (int j = 1; j < n_gram; j++) {
                int64_t prev_t = (p - j >= 0) ? (int64_t)sl->tok_hist[p - j] : -1;
                if (cut || prev_t < 0 || prev_t == eos) { cut = 1; ctx[j] = (uint64_t)eos; }
                else ctx[j] = (uint64_t)prev_t;
            }
            uint64_t mixed = ctx[0] * s->ple_mult[0];
            for (int ng = 2; ng <= n_gram; ng++) {
                mixed ^= ctx[ng - 1] * s->ple_mult[ng - 1];
                const int base = (ng - 2) * per_g;
                for (int g = 0; g < per_g; g++) {
                    const int hi = base + g;
                    uint32_t vcap = s->ple_vocabs[hi];
                    rows[(size_t)(off + t) * (size_t)n_h + (size_t)hi] =
                        s->ple_offsets[hi] + (vcap > 0u ? (uint32_t)(mixed % (uint64_t)vcap) : 0u);
                }
            }
        }
    }

    TriPiStreamStore *pstore = q4->ple_store ? q4->ple_store : q4->stream_store;
    if (pstore) {
        const int total_rows = total_n * n_h;
        const size_t rb = (size_t)s->ple_row_bytes;
        const size_t need_bytes = (size_t)total_rows * rb;
        uint8_t stack_raw[8192];
        uint8_t *raw_all = (need_bytes <= sizeof(stack_raw)) ? stack_raw : (uint8_t *)malloc(need_bytes);
        if (!raw_all) {
            q4->last_io_error = -ENOMEM;
            free(rows);
            return -ENOMEM;
        }
        (void)tripi_stream_ple_prefetch_chunk(pstore, rows, total_rows);
        int frc = tripi_stream_ple_fetch_raw(pstore, rows, total_rows, raw_all);
        if (frc == 0) {
            Q4PleDeqCtx dc = { raw_all, q4->ple_emb, total_rows, s->ple_head_dim, s->ple_type, rb, s->ple_scale };
            if (total_rows >= 64 && nt > 1) tripi_v4_parallel(q4->rt, q4_ple_deq_task, &dc);
            else                            q4_ple_deq_task(0, 1, &dc);
        } else if (frc == -EINVAL) {
            Q4PleReadCtx rc = { s, rows, q4->ple_emb, total_n, n_h, s->ple_head_dim, 0 };
            if (total_n * n_h >= 16 && nt > 1) tripi_v4_parallel(q4->rt, q4_ple_read_task, &rc);
            else                               q4_ple_read_task(0, 1, &rc);
            int rerr = atomic_load(&rc.io_err);
            if (rerr != 0) q4->last_io_error = rerr;
        } else {
            q4->last_io_error = frc;
        }
        if (raw_all != stack_raw) free(raw_all);
    } else {
        Q4PleReadCtx rc = { s, rows, q4->ple_emb, total_n, n_h, s->ple_head_dim, 0 };
        if (total_n * n_h >= 16 && nt > 1) tripi_v4_parallel(q4->rt, q4_ple_read_task, &rc);
        else                               q4_ple_read_task(0, 1, &rc);
        int rerr = atomic_load(&rc.io_err);
        if (rerr != 0) q4->last_io_error = rerr;
    }
    free(rows);
    if (q4->last_io_error != 0) return q4->last_io_error;

    v4_linear_batch(q4->rt, &q4->abuf, L->ple_key_w, L->t_ple_key, D, H, total_n, q4->ple_emb, q4->ple_key, D);
    v4_linear_batch(q4->rt, &q4->abuf, L->ple_val_w, L->t_ple_val, H, H, total_n, q4->ple_emb, q4->ple_val, H);
    {
        Q4HcNormCtx kc = { &q4->abuf, q4->ple_key, L->ple_norm_key,   q4->ple_key,   total_n, HC, H, s->eps, 0 };
        Q4HcNormCtx qc = { &q4->abuf, X,           L->ple_norm_query, q4->ple_qnorm, total_n, HC, H, s->eps, 0 };
        if (total_n * HC >= 4 && nt > 1) {
            Q4HcNorm2Ctx n2 = { kc, qc };
            tripi_v4_parallel(q4->rt, q4_hc_norm2_task, &n2);
        } else {
            q4_hc_norm_task(0, 1, &kc);
            q4_hc_norm_task(0, 1, &qc);
        }
    }
    {
        Q4PleGateCtx gc = { q4->ple_val, q4->ple_key, q4->ple_qnorm, q4->ple_gated, total_n, HC, H, 1.0f / sqrtf((float)H) };
        if (total_n >= 8 && nt > 1) tripi_v4_parallel(q4->rt, q4_ple_gate_task, &gc);
        else                        q4_ple_gate_task(0, 1, &gc);
    }
    {
        Q4HcNormCtx cc = { &q4->abuf, q4->ple_gated, L->ple_norm_conv, q4->ple_normed, total_n, HC, H, s->eps, 0 };
        if (total_n * HC >= 4 && nt > 1) tripi_v4_parallel(q4->rt, q4_hc_norm_task, &cc);
        else                             q4_hc_norm_task(0, 1, &cc);
    }

    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[sids[b]];
        const int n = lens[b], off = offs[b];
        if (spec_capture && sl->has_spec && n <= 16) {
            memcpy(sl->spec_ple_norm, q4->ple_normed + (size_t)off * (size_t)D, (size_t)n * (size_t)D * sizeof(float));
        }
        Q4PleConvCtx pcc = {
            L->ple_conv_w, sl->ple_conv_state,
            q4->ple_normed + (size_t)off * (size_t)D,
            q4->ple_gated  + (size_t)off * (size_t)D,
            X              + (size_t)off * (size_t)D,
            n, D, n_gram, s->ple_conv_k
        };
        if (nt > 1) tripi_v4_parallel(q4->rt, q4_ple_conv_task, &pcc);
        else        q4_ple_conv_task(0, 1, &pcc);
    }
    return 0;
}

typedef struct {
    const TriPiV4Q4Layer *L;
    int                   B, layer, NK, NV, DK, DV, C, row_tile, use_wy;
    float                 eps;
    const int32_t        *offs;
    const int32_t        *lens;
    const float          *S_in[Q4_MAX_BATCH];
    float                *S_out[Q4_MAX_BATCH];
    const float          *qkv;
    const float          *z_all;
    const float          *alpha;
    const float          *beta;
    const float          *kq_all;
    float                *out_all;
    _Atomic int           next_job;
} Q4GdnRecMultiCtx;

static void q4_gdn_recurrence_multi_task(int tid, int nt, void *p) {
    Q4GdnRecMultiCtx *c = (Q4GdnRecMultiCtx *)p;
    const int B = c->B, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV;
    const int total_jobs = B * NV;
    int any_long = 0;
    if (c->use_wy && DK >= 4 && DV >= 4 && (DK & 3) == 0 && (DV & 3) == 0) {
        for (int b = 0; b < B; b++) {
            if (c->lens[b] >= 16) { any_long = 1; break; }
        }
    }
    float *wy_scratch = any_long
        ? (float *)v4_aligned_alloc(v4_gdn_wy_scratch_floats(DK, DV) * sizeof(float))
        : NULL;
    (void)tid; (void)nt;
    while (1) {
        int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
        if (job >= total_jobs) break;
        const int b  = job / NV;
        const int hv = job % NV;
        const int hk = hv % NK;
        const float *S_in0 = c->S_in[b] + (size_t)hv * (size_t)DV * (size_t)DK;
        float       *S_out = c->S_out[b] + (size_t)hv * (size_t)DV * (size_t)DK;
        if (wy_scratch && c->lens[b] >= 16 && v4_gdn_wy_run_head(
                hv, hk, c->offs[b], c->lens[b], NK, NV, DK, DV, c->C,
                c->L->ssm_a[hv], c->L->ssm_dt_bias[hv], c->L->ssm_norm, c->eps, 2,
                S_in0, S_out, c->qkv, c->z_all, c->alpha, c->beta, c->kq_all, c->out_all,
                wy_scratch)) {
            continue;
        }
        q4_gdn_head_run_tiled(
            c->L, hv, hk, c->offs[b], c->lens[b], NK, NV, DK, DV, c->C, c->eps, c->row_tile,
            S_in0, S_out, c->qkv, c->z_all, c->alpha, c->beta, c->kq_all, c->out_all
        );
    }
    free(wy_scratch);
}

static void q4_run_gdn_layer_multi(
    TriPiV4Q4 *q4, int l, const TriPiV4Q4Layer *L, const float *h_in,
    int B, const int32_t *sids, const int32_t *pos0s, const int32_t *offs, const int32_t *lens,
    int total_n, int is_verify, int spec_capture, float *out_y
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int H = s->H, NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV, gdn_z = NV * DV;
    const int nt = q4_active_nt(q4);

    // 1. Batched projections across ALL total_n tokens (verify stays weight-identical to M=1)
    const int pf_m = is_verify ? 1 : total_n;
    if (L->wqkv_z) {
        const int use_pf = q4_use_pf(pf_m, L->wqkv_z_pf, L->t_qkv_z_pf);
        const uint8_t *w = use_pf ? L->wqkv_z_pf : L->wqkv_z;
        const int      t = use_pf ? L->t_qkv_z_pf : L->t_qkv_z;
        v4_linear_batch(q4->rt, &q4->abuf, w, t, gdn_c + gdn_z, H, total_n, h_in, q4->gdn_qkvz, gdn_c + gdn_z);
        Q4GdnSplitCtx sc = { q4->gdn_qkvz, q4->gdn_qkv, q4->gdn_z, total_n, gdn_c, gdn_z };
        if (total_n >= 8 && nt > 1) tripi_v4_parallel(q4->rt, q4_gdn_split_task, &sc);
        else                        q4_gdn_split_task(0, 1, &sc);
    } else {
        v4_linear_batch(q4->rt, &q4->abuf, L->wqkv, L->t_qkv, gdn_c, H, total_n, h_in, q4->gdn_qkv, gdn_c);
        v4_linear_batch(q4->rt, &q4->abuf, L->wz,   L->t_z,   gdn_z, H, total_n, h_in, q4->gdn_z,   gdn_z);
    }
    if (L->wba) {
        v4_linear_batch(q4->rt, &q4->abuf, L->wba, L->t_ba, 2 * NV, H, total_n, h_in, q4->gdn_ba, 2 * NV);
        for (int tok = 0; tok < total_n; tok++) {
            const float *src = q4->gdn_ba + (size_t)tok * (size_t)(2 * NV);
            memcpy(q4->gdn_beta  + (size_t)tok * (size_t)NV, src,      (size_t)NV * sizeof(float));
            memcpy(q4->gdn_alpha + (size_t)tok * (size_t)NV, src + NV, (size_t)NV * sizeof(float));
        }
    } else {
        v4_linear_batch(q4->rt, &q4->abuf, L->wbeta,  L->t_beta,  NV, H, total_n, h_in, q4->gdn_beta,  NV);
        v4_linear_batch(q4->rt, &q4->abuf, L->walpha, L->t_alpha, NV, H, total_n, h_in, q4->gdn_alpha, NV);
    }
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_Q,         h_in, H, total_n, q4->gdn_qkv,   gdn_c);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_K,         h_in, H, total_n, q4->gdn_z,     gdn_z);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_ATTN_GATE, h_in, H, total_n, q4->gdn_z,     gdn_z);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_ALPHA,     h_in, H, total_n, q4->gdn_alpha, NV);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_BETA,      h_in, H, total_n, q4->gdn_beta,  NV);

    // 2. Per-slot Conv1D + SiLU
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[sids[b]];
        const int off = offs[b], n = lens[b];
        if (pos0s[b] == 0) {
            memset(sl->conv_state[l], 0, (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float));
            memset(sl->gdn_state[l],  0, (size_t)NV * (size_t)DK * (size_t)DV * sizeof(float));
        }
        if (spec_capture && sl->has_spec && n <= 16) {
            memcpy(sl->spec_conv_in[l], q4->gdn_qkv + (size_t)off * (size_t)gdn_c, (size_t)n * (size_t)gdn_c * sizeof(float));
        }
        q4_gdn_run_conv_silu(q4, L->conv_w, sl->conv_state[l], q4->gdn_qkv + (size_t)off * (size_t)gdn_c, n, gdn_c);
    }

    // 3. Batched L2-norm across ALL total_n tokens + shared k.q precompute into dead q4->gdn_ba
    float *kq_shared = (q4->gdn_ba && NK <= 2 * NV) ? q4->gdn_ba : NULL;
    {
        Q4GdnL2Ctx l2c = { q4->gdn_qkv, kq_shared, total_n, gdn_c, NK, DK, s->eps };
        if (total_n >= 2 && nt > 1) tripi_v4_parallel(q4->rt, q4_gdn_l2norm_task, &l2c);
        else                        q4_gdn_l2norm_task(0, 1, &l2c);
    }

    // 4. Unified parallel multi-slot GDN recurrence across B * NV heads (zero-copy double buffering)
    Q4GdnRecMultiCtx rc;
    rc.L = L; rc.B = B; rc.layer = l; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.row_tile = q4->gdn_tile_rows;
    rc.use_wy   = q4->gdn_wy;
    rc.eps = s->eps; rc.offs = offs; rc.lens = lens;
    rc.qkv = q4->gdn_qkv; rc.z_all = q4->gdn_z; rc.alpha = q4->gdn_alpha; rc.beta = q4->gdn_beta;
    rc.kq_all = kq_shared; rc.out_all = q4->gdn_out;
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[sids[b]];
        const int off = offs[b], n = lens[b];
        if (spec_capture && sl->has_spec && n <= 16) {
            memcpy(sl->spec_gdn_qkv[l],   q4->gdn_qkv   + (size_t)off * (size_t)gdn_c, (size_t)n * (size_t)gdn_c * sizeof(float));
            memcpy(sl->spec_gdn_alpha[l], q4->gdn_alpha + (size_t)off * (size_t)NV,    (size_t)n * (size_t)NV    * sizeof(float));
            memcpy(sl->spec_gdn_beta[l],  q4->gdn_beta  + (size_t)off * (size_t)NV,    (size_t)n * (size_t)NV    * sizeof(float));
        }
        if (is_verify && sl->gdn_spec_active && sl->has_spec) {
            rc.S_in[b]  = sl->gdn_state[l];
            rc.S_out[b] = sl->gdn_snap[l];
            sl->gdn_spec_written = 1;
        } else {
            if (!is_verify) { sl->gdn_spec_active = 0; sl->gdn_spec_written = 0; }
            rc.S_in[b]  = sl->gdn_state[l];
            rc.S_out[b] = sl->gdn_state[l];
        }
    }
    atomic_store(&rc.next_job, 0);
    tripi_v4_parallel(q4->rt, q4_gdn_recurrence_multi_task, &rc);

    // 5. Batched ssm_out projection across ALL total_n tokens
    const int use_pf_o = q4_use_pf(pf_m, L->ssm_out_pf, L->t_ssm_out_pf);
    const uint8_t *wo = use_pf_o ? L->ssm_out_pf : L->ssm_out;
    const int      to = use_pf_o ? L->t_ssm_out_pf : L->t_ssm_out;
    v4_linear_batch(q4->rt, &q4->abuf, wo, to, H, gdn_z, total_n, q4->gdn_out, out_y, H);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_O, q4->gdn_out, gdn_z, total_n, out_y, H);
}

static void q4_run_qsa_kv_only_multi(
    TriPiV4Q4 *q4, int l, const TriPiV4Q4Layer *L, const float *h_in,
    int B, const int32_t *sids, const int32_t *pos0s, const int32_t *offs, const int32_t *lens, int total_n
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int H = s->H, NKV = s->NKV, HD = s->HD;
    const int kv_dim = NKV * HD, idx_hd = s->idx_hd, kpool = L->qsa_kpool;

    if (kpool > 0 && idx_hd > 0 && L->idx_k_w) {
        v4_linear_batch(q4->rt, &q4->abuf, L->idx_k_w, L->t_idx_k, idx_hd, H, total_n, h_in, q4->idx_k_buf, idx_hd);
        for (int b = 0; b < B; b++) {
            Q4StateSlot *sl = &q4->slots[sids[b]];
            if (!sl->idx_k_raw[l]) continue;
            q4_qsa_pool_update(q4, L, sl->idx_k_raw[l], sl->idx_k_pool[l], q4->idx_k_buf,
                               lens[b], pos0s[b], offs[b], idx_hd, kpool);
        }
    }

    const uint8_t *wk = q4_use_pf(total_n, L->wk_pf, L->tk_pf) ? L->wk_pf : L->wk;
    const int      tk = q4_use_pf(total_n, L->wk_pf, L->tk_pf) ? L->tk_pf : L->tk;
    const uint8_t *wv = q4_use_pf(total_n, L->wv_pf, L->tv_pf) ? L->wv_pf : L->wv;
    const int      tv = q4_use_pf(total_n, L->wv_pf, L->tv_pf) ? L->tv_pf : L->tv;
    v4_linear_batch(q4->rt, &q4->abuf, wk, tk, kv_dim, H, total_n, h_in, q4->k_buf, kv_dim);
    v4_linear_batch(q4->rt, &q4->abuf, wv, tv, kv_dim, H, total_n, h_in, q4->v_buf, kv_dim);
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[sids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        for (int t = 0; t < n; t++) {
            float *kt = q4->k_buf + (size_t)(off + t) * (size_t)kv_dim;
            float *vt = q4->v_buf + (size_t)(off + t) * (size_t)kv_dim;
            for (int h = 0; h < NKV; h++) {
                v4_rmsnorm(kt + (size_t)h * (size_t)HD, L->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
            }
            v4_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + t, 1, q4->rope_cos, q4->rope_sin);
            v4_kv_store_row(sl->k_cache[l], sl->v_cache[l], pos0 + t, kt, vt, NKV, HD, q4->kv_type);
        }
        if (l >= s->nl && pos0 + n > sl->mtp_pos) sl->mtp_pos = pos0 + n;
    }
}

static void q4_run_qsa_layer_multi(
    TriPiV4Q4 *q4, int l, const TriPiV4Q4Layer *L, const float *h_in,
    int B, const int32_t *sids, const int32_t *pos0s, const int32_t *offs, const int32_t *lens,
    int total_n, int is_verify, float *out_y
) {
    const TriPiV4Q4Spec *s = &q4->spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int idx_nh = s->idx_nh, idx_hd = s->idx_hd, kpool = L->qsa_kpool;
    const int pf_m = is_verify ? 1 : total_n;
    const int nt = q4_active_nt(q4);

    int any_sparse = 0;
    for (int b = 0; b < B; b++) {
        if (kpool > 0 && idx_hd > 0 && idx_nh > 0 && s->idx_top_k >= kpool &&
            L->idx_k_w && L->idx_q_w && (pos0s[b] + lens[b]) > (s->idx_top_k + kpool - 1)) {
            any_sparse = 1;
        }
    }

    // 1. Batched indexer raw keys + per-slot pooled key updates
    if (kpool > 0 && idx_hd > 0 && L->idx_k_w) {
        v4_linear_batch(q4->rt, &q4->abuf, L->idx_k_w, L->t_idx_k, idx_hd, H, total_n, h_in, q4->idx_k_buf, idx_hd);
        for (int b = 0; b < B; b++) {
            Q4StateSlot *sl = &q4->slots[sids[b]];
            if (!sl->idx_k_raw[l]) continue;
            q4_qsa_pool_update(q4, L, sl->idx_k_raw[l], sl->idx_k_pool[l], q4->idx_k_buf,
                               lens[b], pos0s[b], offs[b], idx_hd, kpool);
        }
    }

    // 2. Batched Q/K/V projections across ALL total_n tokens
    const uint8_t *wq = q4_use_pf(pf_m, L->wq_pf, L->tq_pf) ? L->wq_pf : L->wq;
    const int      tq = q4_use_pf(pf_m, L->wq_pf, L->tq_pf) ? L->tq_pf : L->tq;
    const uint8_t *wk = q4_use_pf(pf_m, L->wk_pf, L->tk_pf) ? L->wk_pf : L->wk;
    const int      tk = q4_use_pf(pf_m, L->wk_pf, L->tk_pf) ? L->tk_pf : L->tk;
    const uint8_t *wv = q4_use_pf(pf_m, L->wv_pf, L->tv_pf) ? L->wv_pf : L->wv;
    const int      tv = q4_use_pf(pf_m, L->wv_pf, L->tv_pf) ? L->tv_pf : L->tv;
    const uint8_t *wo = q4_use_pf(pf_m, L->wo_pf, L->to_pf) ? L->wo_pf : L->wo;
    const int      to = q4_use_pf(pf_m, L->wo_pf, L->to_pf) ? L->to_pf : L->to;

    v4_linear_batch(q4->rt, &q4->abuf, wq, tq, 2 * q_dim, H, total_n, h_in, q4->qg_buf, 2 * q_dim);
    v4_linear_batch(q4->rt, &q4->abuf, wk, tk, kv_dim,    H, total_n, h_in, q4->k_buf,  kv_dim);
    v4_linear_batch(q4->rt, &q4->abuf, wv, tv, kv_dim,    H, total_n, h_in, q4->v_buf,  kv_dim);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_Q, h_in, H, total_n, q4->qg_buf, 2 * q_dim);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_K, h_in, H, total_n, q4->k_buf,  kv_dim);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_V, h_in, H, total_n, q4->v_buf,  kv_dim);

    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[sids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        for (int t = 0; t < n; t++) {
            const int gt = off + t;
            const float *qg = q4->qg_buf + (size_t)gt * (size_t)(2 * q_dim);
            float *qt       = q4->q_buf     + (size_t)gt * (size_t)q_dim;
            float *gt_buf   = q4->attn_gate + (size_t)gt * (size_t)q_dim;
            float *kt       = q4->k_buf     + (size_t)gt * (size_t)kv_dim;
            float *vt       = q4->v_buf     + (size_t)gt * (size_t)kv_dim;
            for (int h = 0; h < NH; h++) {
                memcpy(qt     + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD),      (size_t)HD * sizeof(float));
                memcpy(gt_buf + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD) + HD, (size_t)HD * sizeof(float));
                v4_rmsnorm(qt + (size_t)h * (size_t)HD, L->q_norm, HD, s->eps, qt + (size_t)h * (size_t)HD);
            }
            for (int h = 0; h < NKV; h++) {
                v4_rmsnorm(kt + (size_t)h * (size_t)HD, L->k_norm, HD, s->eps, kt + (size_t)h * (size_t)HD);
            }
            v4_rope_apply_partial(qt, NH,  HD, s->rope_dim, pos0 + t, 1, q4->rope_cos, q4->rope_sin);
            v4_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + t, 1, q4->rope_cos, q4->rope_sin);
            v4_kv_store_row(sl->k_cache[l], sl->v_cache[l], pos0 + t, kt, vt, NKV, HD, q4->kv_type);
        }
        if (l >= s->nl && pos0 + n > sl->mtp_pos) sl->mtp_pos = pos0 + n;
    }

    // 3. Attention: exact dense path when visible <= top_k + kpool - 1, sparse indexer selection otherwise
    if (any_sparse) {
        v4_linear_batch(q4->rt, &q4->abuf, L->idx_q_w, L->t_idx_q, idx_nh * idx_hd, H, total_n, h_in, q4->idx_q_buf, idx_nh * idx_hd);
    }
    const int max_pools = (kpool > 0) ? (s->idx_top_k / kpool) : 0;
    const int max_sel   = s->idx_top_k + kpool;
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[sids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        if (!any_sparse || (pos0 + n) <= (s->idx_top_k + kpool - 1)) {
            TriPiV4AttnParams ap;
            memset(&ap, 0, sizeof(ap));
            ap.q_all     = q4->q_buf + (size_t)off * (size_t)q_dim;
            ap.k_cache   = sl->k_cache[l];
            ap.v_cache   = sl->v_cache[l];
            ap.out_all   = q4->attn_buf + (size_t)off * (size_t)q_dim;
            ap.NH        = NH;
            ap.NKV       = NKV;
            ap.HD        = HD;
            ap.M         = n;
            ap.pos0      = pos0;
            ap.scale     = 1.0f / sqrtf((float)HD);
            ap.kv_type   = q4->kv_type;
            ap.v_kv_type = q4->kv_type;
            tripi_v4_attn_exec(q4->rt, &q4->fd, &ap);
            continue;
        }
        const int use_scratch_sel = (q4->qsa_sel_cells && q4->qsa_sel_cnt && n <= q4->max_pf && max_sel <= q4->qsa_max_sel);
        int32_t *sel_cells = use_scratch_sel ? q4->qsa_sel_cells : (int32_t *)malloc((size_t)n * (size_t)max_sel * sizeof(int32_t));
        int32_t *sel_cnt   = use_scratch_sel ? q4->qsa_sel_cnt   : (int32_t *)malloc((size_t)n * sizeof(int32_t));
        if (!sel_cells || !sel_cnt) {
            if (!use_scratch_sel) { free(sel_cells); free(sel_cnt); }
            q4->last_io_error = -ENOMEM;
            return;
        }
        q4_qsa_select_cells(q4, L, q4->idx_q_buf + (size_t)off * (size_t)(idx_nh * idx_hd), sl->idx_k_pool[l],
                            n, pos0, kpool, max_pools, max_sel, sel_cells, sel_cnt);
        Q4SparseAttnCtx sac = {
            q4->q_buf + (size_t)off * (size_t)q_dim, sl->k_cache[l], sl->v_cache[l], sel_cells, sel_cnt,
            q4->attn_buf + (size_t)off * (size_t)q_dim, NH, NKV, HD, n, max_sel, 1.0f / sqrtf((float)HD), q4->kv_type
        };
        q4_run_sparse_attn(q4, &sac);
        if (!use_scratch_sel) { free(sel_cells); free(sel_cnt); }
    }

    // 4. Batched sigmoid output gate + Wo projection
    {
        Q4QsaOutGateCtx ogc = { q4->attn_buf, q4->attn_gate, total_n * q_dim };
        if (total_n >= 4 && nt > 1) tripi_v4_parallel(q4->rt, q4_qsa_outgate_task, &ogc);
        else                        q4_qsa_outgate_task(0, 1, &ogc);
    }
    v4_linear_batch(q4->rt, &q4->abuf, wo, to, H, q_dim, total_n, q4->attn_buf, out_y, H);
    v4_lora_rt_apply(q4->rt, &q4->abuf, &q4->lora, l, TRIPI_LORA_O, q4->attn_buf, q_dim, total_n, out_y, H);
}

int tripi_v4_q4_batch_snapshot(TriPiV4Q4 *q4, int B, const int32_t *slot_ids) {
    if (!q4 || !q4->active || q4_validate_batch_slots(B, slot_ids) != 0) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * (size_t)s->ple_ngram * (size_t)s->HC * (size_t)s->H * sizeof(float);
    const int init_cap = (s->tmax < 512) ? s->tmax : 512;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        int req_cap = (q4->slots[sid].kv_cap > 0 && q4->slots[sid].kv_cap <= s->tmax)
                    ? q4->slots[sid].kv_cap : init_cap;
        if (q4_slot_ensure_internal(q4, sid, req_cap, 1) != 0) return -2;
    }
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[slot_ids[b]];
        for (int l = 0; l < s->nl; l++) {
            if (sl->conv_state[l] && sl->conv_snap[l]) memcpy(sl->conv_snap[l], sl->conv_state[l], conv_sz);
        }
        memcpy(sl->ple_conv_snap, sl->ple_conv_state, ple_sz);
        sl->gdn_spec_active  = 1;
        sl->gdn_spec_written = 0;
    }
    return 0;
}

typedef struct {
    TriPiV4Q4  *q4;
    int         n_rep, n_gdn, NK, NV, DK, DV, C;
    int         rep_sids[Q4_MAX_BATCH];
    int         rep_nacc[Q4_MAX_BATCH];
    const int  *gdn_layers;
    _Atomic int next_job;
} Q4GdnReplayMultiCtx;

static void q4_gdn_replay_multi_task(int tid, int nt, void *p) {
    Q4GdnReplayMultiCtx *c = (Q4GdnReplayMultiCtx *)p;
    TriPiV4Q4 *q4 = c->q4;
    const int NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const int per_slot = c->n_gdn * NV;
    const int total = c->n_rep * per_slot;
    (void)tid; (void)nt;
    while (1) {
        int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
        if (job >= total) break;
        const int ri  = job / per_slot;
        const int rem = job % per_slot;
        const int l   = c->gdn_layers[rem / NV];
        const int hv  = rem % NV;
        const int hk  = hv % NK;
        const int n   = c->rep_nacc[ri];
        Q4StateSlot *sl = &q4->slots[c->rep_sids[ri]];
        const TriPiV4Q4Layer *L = &q4->layers[l];
        float *S = sl->gdn_state[l] + (size_t)hv * (size_t)DV * (size_t)DK;
        const float a_val = L->ssm_a[hv], dt_b = L->ssm_dt_bias[hv];
        for (int t = 0; t < n; t++) {
            const float alp = sl->spec_gdn_alpha[l][(size_t)t * (size_t)NV + (size_t)hv] + dt_b;
            const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
            const float decay  = expf(a_val * sp);
            const float beta_v = 1.0f / (1.0f + expf(-sl->spec_gdn_beta[l][(size_t)t * (size_t)NV + (size_t)hv]));
            const float *k = sl->spec_gdn_qkv[l] + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
            const float *v = sl->spec_gdn_qkv[l] + (size_t)t * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
#if defined(__aarch64__)
            const float32x4_t vdec = vdupq_n_f32(decay);
#endif
            for (int j = 0; j < DV; j++) {
                float *sr = S + (size_t)j * (size_t)DK;
                float sk_s = 0.0f;
                int i = 0;
#if defined(__aarch64__)
                float32x4_t sk = vdupq_n_f32(0.0f);
                for (; i + 4 <= DK; i += 4) sk = vfmaq_f32(sk, vld1q_f32(sr + i), vld1q_f32(k + i));
                sk_s = vaddvq_f32(sk);
#endif
                for (; i < DK; i++) sk_s += sr[i] * k[i];
                const float delta = (v[j] - decay * sk_s) * beta_v;
                i = 0;
#if defined(__aarch64__)
                const float32x4_t vd = vdupq_n_f32(delta);
                for (; i + 4 <= DK; i += 4) {
                    vst1q_f32(sr + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr + i), vdec), vd, vld1q_f32(k + i)));
                }
#endif
                for (; i < DK; i++) sr[i] = sr[i] * decay + delta * k[i];
            }
        }
    }
}

int tripi_v4_q4_batch_commit(
    TriPiV4Q4 *q4, int B, const int32_t *slot_ids, const int32_t *pos0s,
    const int32_t *n_accs, const int32_t *m_vers
) {
    if (!q4 || !q4->active || q4_validate_batch_slots(B, slot_ids) != 0 ||
        !pos0s || !n_accs || !m_vers) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int D = s->HC * s->H;
    const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV;
    const int gdn_hist = s->gdn_dconv - 1;
    const size_t conv_sz = (size_t)gdn_hist * (size_t)gdn_c * sizeof(float);
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    const size_t ple_sz = (size_t)ple_hist * (size_t)D * sizeof(float);

    for (int b = 0; b < B; b++) {
        if (!q4->slots[slot_ids[b]].valid) return -2;
        if (m_vers[b] < 1 || m_vers[b] > 16 || n_accs[b] < 0 || n_accs[b] > m_vers[b]) return -3;
        if (pos0s[b] < 0 || m_vers[b] > s->tmax - pos0s[b]) return -4;
    }

    Q4GdnReplayMultiCtx rc;
    rc.q4 = q4; rc.n_rep = 0; rc.n_gdn = q4->n_gdn_layers; rc.gdn_layers = q4->gdn_layers;
    rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;

    for (int b = 0; b < B; b++) {
        const int sid = slot_ids[b], pos0 = pos0s[b], n_acc = n_accs[b], m_ver = m_vers[b];
        Q4StateSlot *sl = &q4->slots[sid];
        if (n_acc > 0 && sl->has_spec && sl->spec_h_nextn) {
            memcpy(sl->last_h_nextn, sl->spec_h_nextn + (size_t)(n_acc - 1) * (size_t)D, (size_t)D * sizeof(float));
        }
        if (n_acc >= m_ver) {
            if (sl->gdn_spec_active && sl->gdn_spec_written && sl->has_spec) {
                for (int l = 0; l < s->nl; l++) {
                    if (sl->gdn_state[l] && sl->gdn_snap[l]) {
                        float *tmp = sl->gdn_state[l]; sl->gdn_state[l] = sl->gdn_snap[l]; sl->gdn_snap[l] = tmp;
                    }
                }
            }
            sl->gdn_spec_active  = 0;
            sl->gdn_spec_written = 0;
            sl->n_pos = pos0 + n_acc;
            continue;
        }
        for (int l = 0; l < s->nl; l++) {
            if (sl->conv_state[l] && sl->conv_snap && sl->conv_snap[l]) {
                memcpy(sl->conv_state[l], sl->conv_snap[l], conv_sz);
                if (!sl->gdn_spec_active && sl->gdn_snap && sl->gdn_snap[l]) {
                    memcpy(sl->gdn_state[l], sl->gdn_snap[l], (size_t)NV * (size_t)DK * (size_t)DV * sizeof(float));
                }
            }
        }
        if (sl->ple_conv_snap) memcpy(sl->ple_conv_state, sl->ple_conv_snap, ple_sz);
        sl->gdn_spec_active  = 0;
        sl->gdn_spec_written = 0;
        for (int t = n_acc; t < m_ver; t++) {
            if (pos0 + t < sl->kv_cap) sl->tok_hist[pos0 + t] = -1;
        }
        sl->n_pos = pos0 + n_acc;
        if (n_acc <= 0 || !sl->has_spec) continue;

        if (n_acc >= ple_hist) {
            memcpy(sl->ple_conv_state, sl->spec_ple_norm + (size_t)(n_acc - ple_hist) * (size_t)D, ple_sz);
        } else {
            memmove(sl->ple_conv_state, sl->ple_conv_state + (size_t)n_acc * (size_t)D,
                    (size_t)(ple_hist - n_acc) * (size_t)D * sizeof(float));
            memcpy(sl->ple_conv_state + (size_t)(ple_hist - n_acc) * (size_t)D,
                   sl->spec_ple_norm, (size_t)n_acc * (size_t)D * sizeof(float));
        }
        for (int gi = 0; gi < rc.n_gdn; gi++) {
            int l = rc.gdn_layers[gi];
            if (n_acc >= gdn_hist) {
                memcpy(sl->conv_state[l], sl->spec_conv_in[l] + (size_t)(n_acc - gdn_hist) * (size_t)gdn_c, conv_sz);
            } else {
                memmove(sl->conv_state[l], sl->conv_state[l] + (size_t)n_acc * (size_t)gdn_c,
                        (size_t)(gdn_hist - n_acc) * (size_t)gdn_c * sizeof(float));
                memcpy(sl->conv_state[l] + (size_t)(gdn_hist - n_acc) * (size_t)gdn_c,
                       sl->spec_conv_in[l], (size_t)n_acc * (size_t)gdn_c * sizeof(float));
            }
        }
        rc.rep_sids[rc.n_rep] = sid;
        rc.rep_nacc[rc.n_rep] = n_acc;
        rc.n_rep++;
    }
    if (rc.n_rep > 0 && rc.n_gdn > 0) {
        atomic_store(&rc.next_job, 0);
        tripi_v4_parallel(q4->rt, q4_gdn_replay_multi_task, &rc);
    }
    return 0;
}

int tripi_v4_q4_batch_forward(
    TriPiV4Q4 *q4, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax_opt, float *out_h_final_opt, float *out_h_nextn_opt
) {
    if (!q4 || !q4->active || q4_validate_batch_slots(B, slot_ids) != 0 ||
        !pos0s || !lens || !flat_ids) return -1;
    if (q4->stream_store != NULL) {
        q4->last_io_error = -7;
        return -7;
    }
    const TriPiV4Q4Spec *s = &q4->spec;
    for (int l = 0; l < s->nl; l++) {
        if (!q4->layers[l].wgate_exps || !q4->layers[l].wup_exps || !q4->layers[l].wdown_exps) {
            q4->last_io_error = -7;
            return -7;
        }
    }
    const int H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk(q4);
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    int32_t offs[Q4_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) {
        if (pos0s[b] < 0 || lens[b] <= 0 || lens[b] > s->tmax - pos0s[b]) return -2;
        if (is_verify && lens[b] > 16) return -3;
        int cap_req = pos0s[b] + lens[b] + 16;
        if (cap_req > s->tmax) cap_req = s->tmax;
        if (q4_slot_ensure_internal(q4, slot_ids[b], cap_req, is_verify ? 1 : 0) != 0) return -4;
        offs[b + 1] = offs[b] + lens[b];
    }
    const int total_n = offs[B];
    if (total_n <= 0 || total_n > q4->max_pf) return -5;
    for (int t = 0; t < total_n; t++) {
        if (flat_ids[t] < 0 || flat_ids[t] >= s->vocab) return -2;
    }

    q4->last_io_error = 0;

    // 1. Batched embeddings + per-slot tok_hist updates
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[slot_ids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        for (int t = 0; t < n; t++) {
            const int32_t tid_v = flat_ids[off + t];
            if (pos0 + t < sl->kv_cap) sl->tok_hist[pos0 + t] = tid_v;
            float *x0 = q4->X_buf + (size_t)(off + t) * (size_t)D;
            tripi_dequant_row(s->tok_embd + (size_t)tid_v * emb_rb, s->tok_embd_type, H, x0);
            for (int st = 1; st < HC; st++) memcpy(x0 + (size_t)st * (size_t)H, x0, (size_t)H * sizeof(float));
        }
    }

    int32_t *top_ids = q4->top_ids_buf;
    float   *top_wts = q4->top_wts_buf;
    if (!top_ids || !top_wts || total_n * TOPK > q4->max_pf * 32) return -6;

    const int spec_cap = is_verify ? 1 : 0;
    const int pf_m = is_verify ? 1 : total_n;
    for (int l = 0; l < s->nl; l++) {
        if (q4->n_aux > 0 && q4->aux_buf) {
            for (int ai = 0; ai < q4->n_aux; ai++) {
                if (q4->aux_layers[ai] == l) {
                    const float inv_hc = 1.0f / (float)HC;
                    for (int t = 0; t < total_n; t++) {
                        const float *Xt = q4->X_buf + (size_t)t * (size_t)D;
                        float *dst = q4->aux_buf + ((size_t)t * (size_t)q4->n_aux + (size_t)ai) * (size_t)H;
                        for (int j = 0; j < H; j++) {
                            float sm = Xt[j];
                            for (int st = 1; st < HC; st++) sm += Xt[(size_t)st * (size_t)H + (size_t)j];
                            dst[j] = sm * inv_hc;
                        }
                    }
                }
            }
        }
        const TriPiV4Q4Layer *L = &q4->layers[l];
        if (L->is_ple) {
            int ple_rc = q4_ple_apply_multi(q4, L, q4->X_buf, B, slot_ids, pos0s, offs, lens, total_n, spec_cap);
            if (ple_rc != 0) return ple_rc;
        }

        const uint8_t *adi = q4_use_pf(pf_m, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->hc_attn_di_pf : L->hc_attn_di;
        const int     tadi = q4_use_pf(pf_m, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->t_hc_attn_di_pf : L->t_hc_attn_di;
        const uint8_t *aup = q4_use_pf(pf_m, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->hc_attn_up_pf : L->hc_attn_up;
        const int     taup = q4_use_pf(pf_m, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->t_hc_attn_up_pf : L->t_hc_attn_up;
        q4_hc_mix(q4, q4->X_buf, total_n, L->hc_attn_norm, adi, tadi, L->hc_attn_down, L->t_hc_attn_down,
                  L->hc_attn_inject, L->t_hc_attn_inject, aup, taup, 1, q4->h_buf, q4->hc_inj);
        if (q4->last_io_error != 0) return q4->last_io_error;

        if (L->is_recr) q4_run_gdn_layer_multi(q4, l, L, q4->h_buf, B, slot_ids, pos0s, offs, lens, total_n, is_verify, spec_cap, q4->o_buf);
        else            q4_run_qsa_layer_multi(q4, l, L, q4->h_buf, B, slot_ids, pos0s, offs, lens, total_n, is_verify, q4->o_buf);
        if (q4->last_io_error != 0) return q4->last_io_error;

        q4_hc_combine(q4, q4->X_buf, q4->o_buf, q4->hc_inj, total_n);

        const uint8_t *fdi = q4_use_pf(pf_m, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->hc_ffn_di_pf : L->hc_ffn_di;
        const int     tfdi = q4_use_pf(pf_m, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->t_hc_ffn_di_pf : L->t_hc_ffn_di;
        const uint8_t *fup = q4_use_pf(pf_m, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->hc_ffn_up_pf : L->hc_ffn_up;
        const int     tfup = q4_use_pf(pf_m, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->t_hc_ffn_up_pf : L->t_hc_ffn_up;
        q4_hc_mix(q4, q4->X_buf, total_n, L->hc_ffn_norm, fdi, tfdi, L->hc_ffn_down, L->t_hc_ffn_down,
                  L->hc_ffn_inject, L->t_hc_ffn_inject, fup, tfup, 1, q4->h_buf, q4->hc_inj);
        if (q4->last_io_error != 0) return q4->last_io_error;

        q4_route_tokens(q4, L, q4->h_buf, total_n, top_ids, top_wts);
        int q4_sh_lora = (v4_lora_rt_has(&q4->lora, l, TRIPI_LORA_SHEXP_GATE) ||
                          v4_lora_rt_has(&q4->lora, l, TRIPI_LORA_SHEXP_UP) ||
                          v4_lora_rt_has(&q4->lora, l, TRIPI_LORA_SHEXP_DOWN));
        int gpu_sh = (q4->gpu_sh_submit && q4->gpu_sh_wait_add && L->shexp_ff > 0 && !q4_sh_lora &&
                      total_n >= q4->gpu_sh_min_m && total_n <= q4->gpu_sh_max_m &&
                      q4->gpu_sh_submit(l, q4->h_buf, total_n) == 0);
        memset(q4->moe_out, 0, (size_t)total_n * (size_t)H * sizeof(float));
        q4_run_moe_experts(q4, L, q4->h_buf, total_n, top_ids, top_wts, 0, s->NE, q4->moe_out);
        if (q4->last_io_error != 0) return q4->last_io_error;
        if (gpu_sh) {
            if (q4->gpu_sh_wait_add(total_n, q4->moe_out) != 0) {
                fprintf(stderr, "tripi_v4_qwen4: GPU shared-expert wait failed; disabling GPU shared-expert and falling back to CPU\n");
                q4->gpu_sh_submit   = NULL;
                q4->gpu_sh_wait_add = NULL;
                q4_add_shared_expert(q4, L, q4->h_buf, total_n, q4->moe_out);
            }
        } else {
            q4_add_shared_expert(q4, L, q4->h_buf, total_n, q4->moe_out);
        }
        q4_hc_combine(q4, q4->X_buf, q4->moe_out, q4->hc_inj, total_n);
    }

    q4->last_n = total_n;

    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &q4->slots[slot_ids[b]];
        const int off = offs[b], n = lens[b];
        if (!is_verify) {
            sl->n_pos = pos0s[b] + n;
            memcpy(sl->last_h_nextn, q4->X_buf + (size_t)(off + n - 1) * (size_t)D, (size_t)D * sizeof(float));
        } else if (sl->has_spec && sl->spec_h_nextn && n <= 16) {
            memcpy(sl->spec_h_nextn, q4->X_buf + (size_t)off * (size_t)D, (size_t)n * (size_t)D * sizeof(float));
        }
    }

    if (out_h_nextn_opt) memcpy(out_h_nextn_opt, q4->X_buf, (size_t)total_n * (size_t)D * sizeof(float));
    if (out_h_final_opt || out_argmax_opt) {
        if (!is_verify && !out_argmax_opt && out_h_final_opt) {
            float *x_last_b = (float *)v4_aligned_alloc((size_t)B * (size_t)D * sizeof(float));
            if (!x_last_b) return -5;
            for (int b = 0; b < B; b++) {
                memcpy(x_last_b + (size_t)b * (size_t)D, q4->X_buf + (size_t)(offs[b + 1] - 1) * (size_t)D,
                       (size_t)D * sizeof(float));
            }
            q4_collapse_head_rows(q4, x_last_b, B, out_h_final_opt);
            free(x_last_b);
        } else {
            float *h_all = out_h_final_opt ? out_h_final_opt : (float *)v4_aligned_alloc((size_t)total_n * (size_t)H * sizeof(float));
            if (!h_all) return -5;
            q4_collapse_head_rows(q4, q4->X_buf, total_n, h_all);
            if (out_argmax_opt) {
                v4_run_head_batch_argmax(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, H, h_all, total_n, out_argmax_opt);
            }
            if (!out_h_final_opt) free(h_all);
        }
    }
    return 0;
}

int tripi_v4_q4_batch_mtp_feed(
    TriPiV4Q4 *q4, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_toks, const float *flat_h_nextn_opt
) {
    if (!q4 || !q4->active || !q4->spec.has_mtp || q4_validate_batch_slots(B, slot_ids) != 0 ||
        !pos0s || !lens || !flat_toks) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int il = s->nl, H = s->H, HC = s->HC, D = HC * H;
    const TriPiV4Q4Layer *L = &q4->layers[il];
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    int32_t offs[Q4_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) {
        if (pos0s[b] < 0 || lens[b] <= 0 || lens[b] > s->tmax - pos0s[b]) return -2;
        int cap_req = pos0s[b] + lens[b] + 16;
        if (cap_req > s->tmax) cap_req = s->tmax;
        if (q4_slot_ensure_internal(q4, slot_ids[b], cap_req, 0) != 0) return -3;
        offs[b + 1] = offs[b] + lens[b];
    }
    const int total_n = offs[B];
    if (total_n <= 0 || total_n > q4->max_pf) return -4;
    for (int t = 0; t < total_n; t++) {
        if (flat_toks[t] < 0 || flat_toks[t] >= s->vocab) return -2;
    }
    q4->last_io_error = 0;
    const float *src_h = flat_h_nextn_opt ? flat_h_nextn_opt : q4->X_buf;

    float *e_tmp = q4->mtp_e_tmp;
    float *e_nrm = q4->mtp_e_nrm;
    float *h_nrm = q4->mtp_h_nrm;
    for (int t = 0; t < total_n; t++) {
        tripi_dequant_row(s->tok_embd + (size_t)flat_toks[t] * emb_rb, s->tok_embd_type, H, e_tmp);
        v4_rmsnorm(e_tmp, s->mtp_enorm, H, s->eps, e_nrm);
        v4_rmsnorm(src_h + (size_t)t * (size_t)D, s->mtp_hnorm, D, s->eps, h_nrm);
        for (int st = 0; st < HC; st++) {
            float *dst = q4->mtp_eh_in + ((size_t)t * (size_t)HC + (size_t)st) * (size_t)(2 * H);
            memcpy(dst,     e_nrm,                  (size_t)H * sizeof(float));
            memcpy(dst + H, h_nrm + (size_t)st * (size_t)H, (size_t)H * sizeof(float));
        }
    }
    v4_linear_batch(q4->rt, &q4->abuf, s->mtp_eh_proj, s->t_mtp_eh_proj, H, 2 * H, total_n * HC, q4->mtp_eh_in, q4->mtp_X, H);
    q4_hc_mix(q4, q4->mtp_X, total_n, L->hc_attn_norm, L->hc_attn_di, L->t_hc_attn_di,
              L->hc_attn_down, L->t_hc_attn_down, L->hc_attn_inject, L->t_hc_attn_inject,
              L->hc_attn_up, L->t_hc_attn_up, 1, q4->h_buf, q4->hc_inj);
    if (q4->last_io_error != 0) return q4->last_io_error;
    q4_run_qsa_kv_only_multi(q4, il, L, q4->h_buf, B, slot_ids, pos0s, offs, lens, total_n);
    return q4->last_io_error;
}

int tripi_v4_q4_batch_mtp_step(
    TriPiV4Q4 *q4, int B, const int32_t *slot_ids, const int32_t *pos_arr, const int32_t *toks,
    const float *h_in_all, float *out_h_next_all, float *out_h_final_opt,
    int head_r0, int head_r1, int32_t *out_ids, float *out_vals
) {
    if (!q4 || !q4->active || !q4->spec.has_mtp || q4_validate_batch_slots(B, slot_ids) != 0 ||
        !pos_arr || !toks || !h_in_all) return -1;
    const TriPiV4Q4Spec *s = &q4->spec;
    const int il = s->nl, H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk(q4);
    const TriPiV4Q4Layer *L = &q4->layers[il];
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    int32_t offs[Q4_MAX_BATCH + 1], lens[Q4_MAX_BATCH];
    for (int b = 0; b < B; b++) {
        if (pos_arr[b] < 0 || pos_arr[b] >= s->tmax || toks[b] < 0 || toks[b] >= s->vocab) return -2;
        int cap_req = pos_arr[b] + 32;
        if (cap_req > s->tmax) cap_req = s->tmax;
        if (q4_slot_ensure_internal(q4, slot_ids[b], cap_req, 0) != 0) return -3;
        offs[b] = b; lens[b] = 1;
    }
    offs[B] = B;
    q4->last_io_error = 0;

    float *e_tmp = q4->mtp_e_tmp;
    float *e_nrm = q4->mtp_e_nrm;
    float *h_nrm = q4->mtp_h_nrm;
    for (int b = 0; b < B; b++) {
        tripi_dequant_row(s->tok_embd + (size_t)toks[b] * emb_rb, s->tok_embd_type, H, e_tmp);
        v4_rmsnorm(e_tmp, s->mtp_enorm, H, s->eps, e_nrm);
        v4_rmsnorm(h_in_all + (size_t)b * (size_t)D, s->mtp_hnorm, D, s->eps, h_nrm);
        for (int st = 0; st < HC; st++) {
            float *dst = q4->mtp_eh_in + ((size_t)b * (size_t)HC + (size_t)st) * (size_t)(2 * H);
            memcpy(dst,     e_nrm,                  (size_t)H * sizeof(float));
            memcpy(dst + H, h_nrm + (size_t)st * (size_t)H, (size_t)H * sizeof(float));
        }
    }
    v4_linear_batch(q4->rt, &q4->abuf, s->mtp_eh_proj, s->t_mtp_eh_proj, H, 2 * H, B * HC, q4->mtp_eh_in, q4->mtp_X, H);
    q4_hc_mix(q4, q4->mtp_X, B, L->hc_attn_norm, L->hc_attn_di, L->t_hc_attn_di,
              L->hc_attn_down, L->t_hc_attn_down, L->hc_attn_inject, L->t_hc_attn_inject,
              L->hc_attn_up, L->t_hc_attn_up, 1, q4->h_buf, q4->hc_inj);
    if (q4->last_io_error != 0) return q4->last_io_error;
    q4_run_qsa_layer_multi(q4, il, L, q4->h_buf, B, slot_ids, pos_arr, offs, lens, B, 1, q4->o_buf);
    if (q4->last_io_error != 0) return q4->last_io_error;
    q4_hc_combine(q4, q4->mtp_X, q4->o_buf, q4->hc_inj, B);

    q4_hc_mix(q4, q4->mtp_X, B, L->hc_ffn_norm, L->hc_ffn_di, L->t_hc_ffn_di,
              L->hc_ffn_down, L->t_hc_ffn_down, L->hc_ffn_inject, L->t_hc_ffn_inject,
              L->hc_ffn_up, L->t_hc_ffn_up, 1, q4->h_buf, q4->hc_inj);
    if (q4->last_io_error != 0) return q4->last_io_error;
    int32_t *top_ids = q4->top_ids_buf;
    float   *top_wts = q4->top_wts_buf;
    if (!top_ids || !top_wts || B * TOPK > q4->max_pf * 32) return -4;
    q4_route_tokens(q4, L, q4->h_buf, B, top_ids, top_wts);
    memset(q4->moe_out, 0, (size_t)B * (size_t)H * sizeof(float));
    q4_run_moe_experts(q4, L, q4->h_buf, B, top_ids, top_wts, 0, s->NE, q4->moe_out);
    if (q4->last_io_error != 0) return q4->last_io_error;
    q4_add_shared_expert(q4, L, q4->h_buf, B, q4->moe_out);
    q4_hc_combine(q4, q4->mtp_X, q4->moe_out, q4->hc_inj, B);

    if (out_h_next_all) memcpy(out_h_next_all, q4->mtp_X, (size_t)B * (size_t)D * sizeof(float));
    float *h_fin = out_h_final_opt ? out_h_final_opt : q4->o_buf;
    q4_hc_mix(q4, q4->mtp_X, B, s->mtp_hc_head_norm, NULL, 0, s->mtp_hc_head_down, s->t_mtp_hc_head_down,
              NULL, 0, s->mtp_hc_head_up, s->t_mtp_hc_head_up, 0, h_fin, NULL);
    if (q4->last_io_error != 0) return q4->last_io_error;
    if (head_r1 >= 0 && out_ids) {
        v4_run_head_batch_argmax_slice(q4->rt, &q4->abuf, s->output_w, s->output_type, s->vocab, H,
                                       h_fin, B, head_r0, head_r1, out_vals, out_ids);
    }
    return 0;
}
