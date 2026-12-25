// ============================================================================
// TriPi Qwen4-35B-A3B (qwen4exp) Silicon-Native Engine
//
// Features:
//   - 4-Stream Hyper-Connections (HC) with fused NEON RMSNorm + SiLU + Sigmoid mix/combine
//   - Layer-1 Zero-RAM Streaming 3-Gram PLE via pread() + dilated (d=3, K=4) depthwise Conv1D
//   - 30 Sigmoid-Gated DeltaNet (GDN) layers + 1.5 ms lossless cached-projection rollback
//   - 10 QSA Gated Sparse Attention layers (BF16 Indexer, kpool=4, top_k=2048)
//   - 256-Expert MoE (IQ4_XS/IQ4_NL/IQ2_S/IQ3_XXS/Q4_K/Q5_K/Q6_K) + Gated Shared Expert
//   - Watch Your Norms (EMNLP 2026 Eq. 4 token_alpha) + DFlash2 stream-mean aux capture
//   - Native Built-in MTP (blk.40) Speculative Drafter + Zhouyi V3 NPU 3-Way Hetero Bridge!
// ============================================================================
#include <errno.h>
#include <unistd.h>

#define Q4_IDX_RAW_RING 64
#define Q4_IDX_RAW_MASK (Q4_IDX_RAW_RING - 1)

typedef struct {
    int            active;
    TriPiQ4Spec    spec;
    TriPiQ4Layer  *layers;        // length = nl + has_mtp
    int            max_pf;        // max tokens per chunk (512)
    int            kv_type;       // 0 = FP16, 1 = Q8_0

    // Persistent KV + QSA Indexer caches (allocated for QSA layers in [0..nl + has_mtp))
    uint8_t      **k_cache;       // [l] -> [tmax, NKV * kv_head_bytes] (FP16 or Q8_0)
    uint8_t      **v_cache;       // [l] -> [tmax, NKV * kv_head_bytes] (FP16 or Q8_0)
    float        **idx_k_raw;     // [l] -> [Q4_IDX_RAW_RING, IDX_HD] (compact 32 KiB ring!)
    float        **idx_k_pool;    // [l] -> [tmax / 4 + 1, IDX_HD]

    // Persistent GDN recurrent states (allocated for is_recr layers in [0..nl))
    float        **conv_state;    // [l] -> [3, gdn_c]
    float        **gdn_state;     // [l] -> [NV, DV, DK]
    float        **conv_snap;
    float        **gdn_snap;
    float        **spec_conv_in;   // [l] -> [16, gdn_c]
    float        **spec_gdn_qkv;   // [l] -> [16, gdn_c]
    float        **spec_gdn_alpha; // [l] -> [16, NV]
    float        **spec_gdn_beta;  // [l] -> [16, NV]
    int            spec_capture;
    int            gdn_spec_active;
    int            gdn_spec_written;
    int            in_verify;
    int            next_verify_keep_rows;
    int            spec_keep_rows;
    int            spec_exact_replay;

    // Persistent Layer-1 PLE dilated conv state ([9, HC * H]) + token history ([tmax])
    float         *ple_conv_state; // [9, 8192]
    float         *ple_conv_snap;  // [9, 8192]
    float         *spec_ple_norm;  // [16, 8192]
    int32_t       *tok_hist;       // [tmax]

    // Shared partial RoPE tables (rope_dim=64, theta=1e7 - works for BOTH HD=256 & IDX_HD=128!)
    float         *rope_cos;       // [tmax, rope_dim / 2]
    float         *rope_sin;

    // Scratch buffers (64B aligned)
    float         *X_buf;          // [max_pf, HC * H]
    float         *N_buf;          // [max_pf, HC * H]
    float         *hc_u;           // [max_pf, HC_LR + HC]
    float         *hc_lo;          // [max_pf, HC_LR]
    float         *hc_gate;        // [max_pf, HC * H]
    float         *hc_inj;         // [max_pf, HC]
    float         *h_buf;          // [max_pf, H]
    float         *o_buf;          // [max_pf, H]
    float         *moe_out;        // [max_pf, H]
    float         *router_logits;  // [max_pf, NE]
    uint16_t     **router_bf16;    // [nl + has_mtp] lossless BF16 router weights when low16==0!
    float         *moe_thr_out;    // [V2_MAX_THREADS, max_pf, H]
    int32_t       *moe_exp_tok;    // [max_pf * 64]
    float         *moe_exp_wt;     // [max_pf * 64]
    TriPiQ8KBlock *moe_x_q8k;      // [max_pf, H / 256]
    TriPiQ80Block *moe_x_q80;      // [max_pf, H / 32]

    // PLE scratch
    float         *ple_emb;        // [max_pf, H]
    float         *ple_key;        // [max_pf, HC * H]
    float         *ple_val;        // [max_pf, H]
    float         *ple_gated;      // [max_pf, HC * H]
    float         *ple_normed;     // [max_pf, HC * H]
    float         *ple_qnorm;      // [max_pf, HC * H]

    // Attention + QSA + GDN scratch
    float         *qg_buf;         // [max_pf, 2 * NH * HD]
    float         *q_buf;          // [max_pf, NH * HD]
    float         *k_buf;          // [max_pf, NKV * HD]
    float         *v_buf;          // [max_pf, NKV * HD]
    float         *attn_buf;       // [max_pf, NH * HD]
    float         *attn_gate;      // [max_pf, NH * HD]
    float         *idx_q_buf;      // [max_pf, IDX_NH * IDX_HD]
    float         *idx_k_buf;      // [max_pf, IDX_HD]

    float         *gdn_qkvz;       // [max_pf, gdn_c + gdn_z]
    float         *gdn_qkv;        // [max_pf, gdn_c]
    float         *gdn_z;          // [max_pf, gdn_z]
    float         *gdn_ba;         // [max_pf, 2 * NV]
    float         *gdn_alpha;      // [max_pf, NV]
    float         *gdn_beta;       // [max_pf, NV]
    float         *gdn_out;        // [max_pf, gdn_z]

#define Q4_SM_MAX_SLOTS 1024
#define Q4_SM_MAX_PAIRS 512

    // MoE + Shared Expert scratch
    float         *sh_gate;        // [max_pf, FF]
    float         *sh_up;          // [max_pf, FF]
    V2LoraRuntime  lora;
    float         *thr_acc;        // [V2_MAX_THREADS, H]
    float         *mtp_X;          // [max_pf, HC * H] (independent MTP residual buffer)
    float         *mtp_eh_in;      // [max_pf * HC, 2 * H]

    // Small-M (M=1..8) fine-grained MoE preallocated scratch (zero per-layer stack churn!)
    float         *sm_mid_f32;     // [Q4_SM_MAX_SLOTS, FF]
    TriPiQ8KBlock *sm_mid_q8k;     // [Q4_SM_MAX_SLOTS, FF / 256]
    TriPiQ80Block *sm_mid_q80;     // [Q4_SM_MAX_SLOTS, FF / 32]
    int8_t        *sm_xq_h;        // [Q4_SM_MAX_PAIRS, 2 * H]
    float         *sm_xs_h;        // [Q4_SM_MAX_PAIRS, (H / 32) * 4]
    float         *sm_xm_h;        // [Q4_SM_MAX_PAIRS, (H / 32) * 4]
    int8_t        *sm_xq_f;        // [Q4_SM_MAX_PAIRS, 2 * FF]
    float         *sm_xs_f;        // [Q4_SM_MAX_PAIRS, (FF / 32) * 4]
    float         *sm_xm_f;        // [Q4_SM_MAX_PAIRS, (FF / 32) * 4]

    // Routing / Watch Your Norms / Aux capture
    int            topk_override;
    int            wyn_mode;       // 0=off, 1=token_alpha (Eq. 4), 2=global_alpha (Eq. 3)
    float          global_alpha;
    int            n_aux;
    int32_t        aux_layers[16];
    float         *aux_buf;        // [max_pf, 16, H]
    int            last_n;
    TriPiGpuShexpSubmitFn  gpu_sh_submit;
    TriPiGpuShexpWaitAddFn gpu_sh_wait_add;
    int            gpu_sh_min_m;
    int            gpu_sh_max_m;

    // Tiered NVMe Weight Store, fail-closed error state, & Phase 0/2 routing trace/prefetch
    TriPiStreamStore  *stream_store;
    TriPiStreamPolicy *stream_policy;
    TriPiStreamStore  *ple_store;          // Optional dedicated PLE-only cache store (resident mode!)
    int            stream_prefetch_mode;  // 0=off, 1=early_router, 2=stat_markov_ple, 3=both
    int            stream_prefill_bypass; // 1=stream prefill through staging ring
    int            last_io_error;
    FILE          *trace_fp;
    // Online statistical & PLE-hash prefetch tables (Phase 2)
    int32_t       *prev_top_ids;          // [nl * 32] previous token's top_ids per layer
    int32_t       *prev_top_valid;        // [nl]
    uint64_t       pf_pred_total;
    uint64_t       pf_pred_hits;
    uint64_t       pf_actual_total;
    int32_t       *last_pred_ids;         // [nl * 32]
    int32_t       *last_pred_cnt;         // [nl]
    // Online PLE-trigram hash -> top-K routing cache (64K entries/layer -> ~20 MB for 48L)
    int32_t       *ple_route_ids;         // [nl * 4096 * 16] (top experts per (layer, h3 & 4095))
    uint32_t      *ple_route_tag;         // [nl * 4096]
    uint16_t      *ple_route_cnt;         // [nl * 4096]
    uint64_t       cur_ple_h3;
    // Pre-allocated zero-alloc hot-path scratch & transition-matrix prefetch_mode=4 (.ttrans / online)
    int32_t       *top_ids_buf;           // [max_pf * 32]
    float         *top_wts_buf;           // [max_pf * 32]
    int32_t       *npu_etok;              // [max_pf * 32]
    int32_t       *npu_ek;                // [max_pf * 32]
    float         *npu_ewt;               // [max_pf * 32]
    int16_t       *trans_top;             // [nl * NE * 4] layer l expert -> top-4 predicted layer l+1 experts
    int            trans_loaded_file;     // 1 if loaded from validated .ttrans file
    // Pre-allocated QSA indexer scratch (zero per-layer mallocs in F21)
    int32_t       *qsa_sel_cells;         // [max_pf, qsa_max_sel]
    int32_t       *qsa_sel_cnt;           // [max_pf]
    float         *qsa_scores;            // [qsa_scores_cap]
    float         *qsa_h_vals;            // [V2_MAX_THREADS, qsa_max_pools]
    int32_t       *qsa_h_ids;             // [V2_MAX_THREADS, qsa_max_pools]
    int            qsa_max_sel;
    int            qsa_max_pools;
    int            qsa_scores_cap;
    // Dynamically sized 64B-aligned per-thread MoE batch scratch + scalar scratch (zero large stacks!)
    V2MoeBatchScratch batch_scratch;
    float         *h_final_tmp;           // [H]
    float         *mtp_e_tmp;             // [H]
    float         *mtp_e_nrm;             // [H]
    float         *mtp_h_nrm;             // [HC * H]
} TriPiQ4State;

struct TriPiV2Q4Ctx {
    TriPiQ4State q4;
    V2ActBuf     act_buf;
    int          next_kv_type;
    void        *slots_buf; /* Q4StateSlot[Q4_MAX_SLOTS] */
};

static struct TriPiV2Q4Ctx g_default_q4_ctx;
static _Thread_local struct TriPiV2Q4Ctx *g_cur_q4_ctx = &g_default_q4_ctx;
#define Q4 (g_cur_q4_ctx->q4)
#define V2_Q4_NEXT_KV_TYPE (g_cur_q4_ctx->next_kv_type)

void tripi_v2_q4_set_gpu_shexp(TriPiGpuShexpSubmitFn submit_fn, TriPiGpuShexpWaitAddFn wait_add_fn, int min_m, int max_m) {
    Q4.gpu_sh_submit = submit_fn;
    Q4.gpu_sh_wait_add = wait_add_fn;
    Q4.gpu_sh_min_m = (min_m > 0) ? min_m : 1;
    Q4.gpu_sh_max_m = (max_m > 0) ? max_m : 512;
}

void tripi_v2_q4_set_stream_store(TriPiStreamStore *store, int prefetch_mode, int prefill_bypass) {
    Q4.stream_store = store;
    Q4.stream_prefetch_mode = prefetch_mode;
    Q4.stream_prefill_bypass = prefill_bypass;
    if (Q4.stream_policy) {
        tripi_stream_policy_destroy(Q4.stream_policy);
        Q4.stream_policy = NULL;
    }
    if (store && Q4.active && Q4.spec.nl > 0 && Q4.spec.NE > 0) {
        TriPiStreamStats st;
        tripi_stream_get_stats(store, &st);
        uint32_t exp_b = (st.arena_slots > 0 && st.arena_bytes > 0)
            ? (uint32_t)(st.arena_bytes / (uint64_t)st.arena_slots)
            : (2u * 1024u * 1024u);
        TriPiStreamPolicyConfig pcfg;
        tripi_stream_policy_config_default(
            &pcfg, TRIPI_STREAM_MODEL_QWEN4, Q4.spec.nl, Q4.spec.NE, Q4.spec.TOPK, exp_b
        );
        tripi_stream_policy_apply_env(&pcfg);
        Q4.stream_policy = tripi_stream_policy_create(&pcfg);
    }
    if (Q4.active && Q4.spec.nl > 0 && prefetch_mode >= 2 && !Q4.ple_route_ids) {
        size_t nl = (size_t)Q4.spec.nl;
        int32_t  *ids = (int32_t  *)calloc(nl * 4096u * 16u, sizeof(int32_t));
        uint32_t *tag = (uint32_t *)calloc(nl * 4096u, sizeof(uint32_t));
        uint16_t *cnt = (uint16_t *)calloc(nl * 4096u, sizeof(uint16_t));
        if (ids && tag && cnt) {
            Q4.ple_route_ids = ids;
            Q4.ple_route_tag = tag;
            Q4.ple_route_cnt = cnt;
        } else {
            free(ids); free(tag); free(cnt);
        }
    }
    if (Q4.active && Q4.spec.nl > 0 && Q4.spec.NE > 0 && prefetch_mode == 4 && !Q4.trans_top) {
        size_t n_ent = (size_t)Q4.spec.nl * (size_t)Q4.spec.NE * 4u;
        Q4.trans_top = (int16_t *)malloc(n_ent * sizeof(int16_t));
        if (Q4.trans_top) {
            for (size_t i = 0; i < n_ent; i++) Q4.trans_top[i] = -1;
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
} TriPiTtransHeader;

int tripi_v2_q4_load_ttrans(const char *path, const char *expected_fp_opt) {
    if (!Q4.active || !path || !path[0]) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    TriPiTtransHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return -1; }
    if (memcmp(hdr.magic, "TTRANS01", 8) != 0 || hdr.version != 1u ||
        (int)hdr.nl != Q4.spec.nl || (int)hdr.ne != Q4.spec.NE || hdr.k_per_exp != 4u) {
        fclose(fp);
        return -2;
    }
    if (expected_fp_opt && expected_fp_opt[0] && strncmp(hdr.model_fp, expected_fp_opt, 64) != 0) {
        fclose(fp);
        return -3;
    }
    size_t n_ent = (size_t)Q4.spec.nl * (size_t)Q4.spec.NE * 4u;
    int16_t *buf = (int16_t *)malloc(n_ent * sizeof(int16_t));
    if (!buf) { fclose(fp); return -4; }
    if (fread(buf, sizeof(int16_t), n_ent, fp) != n_ent) {
        free(buf);
        fclose(fp);
        return -5;
    }
    fclose(fp);
    for (size_t i = 0; i < n_ent; i++) {
        if (buf[i] < -1 || buf[i] >= Q4.spec.NE) buf[i] = -1;
    }
    free(Q4.trans_top);
    Q4.trans_top = buf;
    Q4.trans_loaded_file = 1;
    return 0;
}

void tripi_v2_q4_set_ple_store(TriPiStreamStore *store) {
    Q4.ple_store = store;
}

int tripi_v2_q4_get_last_error(void) { return Q4.last_io_error; }
void tripi_v2_q4_clear_error(void) { Q4.last_io_error = 0; }

int tripi_v2_q4_set_trace(const char *path) {
    if (Q4.trace_fp) { fclose(Q4.trace_fp); Q4.trace_fp = NULL; }
    if (!path || !path[0]) return 0;
    Q4.trace_fp = fopen(path, "wb");
    return Q4.trace_fp ? 0 : -1;
}

void tripi_v2_q4_get_prefetch_stats(uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total) {
    if (Q4.stream_policy) {
        TriPiStreamPolicyStats ps;
        tripi_stream_policy_get_stats(Q4.stream_policy, &ps);
        if (pred_total) *pred_total = ps.pred_total;
        if (pred_hits) *pred_hits = ps.pred_hits;
        if (actual_total) *actual_total = ps.actual_total;
        return;
    }
    if (pred_total) *pred_total = Q4.pf_pred_total;
    if (pred_hits) *pred_hits = Q4.pf_pred_hits;
    if (actual_total) *actual_total = Q4.pf_actual_total;
}

void tripi_v2_q4_get_policy_stats(TriPiStreamPolicyStats *out) {
    if (!out) return;
    if (Q4.stream_policy) {
        if (Q4.stream_store) {
            TriPiStreamStats ss;
            tripi_stream_get_stats(Q4.stream_store, &ss);
            tripi_stream_policy_sync_stats(Q4.stream_policy, &ss, -1.0);
        }
        tripi_stream_policy_get_stats(Q4.stream_policy, out);
    } else {
        memset(out, 0, sizeof(*out));
    }
}

void tripi_v2_q4_reset_prefetch_stats(void) {
    Q4.pf_pred_total = 0;
    Q4.pf_pred_hits = 0;
    Q4.pf_actual_total = 0;
    if (Q4.last_pred_cnt && Q4.spec.nl > 0) memset(Q4.last_pred_cnt, 0, (size_t)Q4.spec.nl * sizeof(int32_t));
    if (Q4.prev_top_valid && Q4.spec.nl > 0) memset(Q4.prev_top_valid, 0, (size_t)Q4.spec.nl * sizeof(int32_t));
    if (Q4.stream_policy) tripi_stream_policy_reset_stats(Q4.stream_policy);
    if (Q4.stream_store)  tripi_stream_reset_stall_window(Q4.stream_store);
}

static inline int q4_active_topk(void) {
    int k = (Q4.topk_override > 0 && Q4.topk_override <= Q4.spec.NE) ? Q4.topk_override : Q4.spec.TOPK;
    return k;
}

static inline int q4_use_pf(int n, const uint8_t *pf, int t_pf) {
    (void)t_pf;
    // Reserve prefill-packed weights (Q4_G32 / Q8_I8MM4) strictly for prefill (n >= 16)
    // so small-M speculative verification (n = 2..8) stays 100% weight-identical to M=1
    // raw weights and saves DRAM bandwidth on bandwidth-bound verify steps!
    return (pf != NULL && n >= 16);
}

static int q4_pread_exact(int fd, void *buf, size_t n, off_t off) {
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

// ----------------------------------------------------------------------------
// Hyper-Connections: Mix ([T, 4, H] -> h[T, H] + inj[T, 4]) & Combine
// ----------------------------------------------------------------------------
typedef struct {
    const float *X;
    const float *norm_w;
    float       *N;
    int          n, HC, H;
    float        eps;
    int          quant_mode; // 0=none, 1=quant into A_BUF.q8k (n==1), 2=quant into A_BUF.q80[0] (n==1)
} Q4HcNormCtx;

static void q4_hc_norm_task(int tid, int nt, void *p) {
    Q4HcNormCtx *c = (Q4HcNormCtx *)p;
    const int total = c->n * c->HC;
    if (total <= nt) {
        for (int idx = tid; idx < total; idx += nt) {
            int t = idx / c->HC;
            int s = idx % c->HC;
            const size_t off = ((size_t)t * c->HC + s) * c->H;
            float *dst = c->N + off;
            v2_rmsnorm(c->X + off, c->norm_w + (size_t)s * c->H, c->H, c->eps, dst);
            if (c->quant_mode == 1) {
                tripi_quant_row_q8_k(dst, c->H, A_BUF.q8k + (size_t)s * (c->H / 256));
            } else if (c->quant_mode == 2) {
                tripi_quant_row_q8_0(dst, c->H, A_BUF.q80[0] + (size_t)s * (c->H / 32));
            }
        }
        return;
    }
    int i0 = (total * tid) / nt;
    int i1 = (total * (tid + 1)) / nt;
    for (int idx = i0; idx < i1; idx++) {
        int t = idx / c->HC;
        int s = idx % c->HC;
        const size_t off = ((size_t)t * c->HC + s) * c->H;
        float *dst = c->N + off;
        v2_rmsnorm(c->X + off, c->norm_w + (size_t)s * c->H, c->H, c->eps, dst);
        if (c->quant_mode == 1) {
            tripi_quant_row_q8_k(dst, c->H, A_BUF.q8k + (size_t)s * (c->H / 256));
        } else if (c->quant_mode == 2) {
            tripi_quant_row_q8_0(dst, c->H, A_BUF.q80[0] + (size_t)s * (c->H / 32));
        }
    }
}

static inline int q4_m1_preq_mode(int fmt, int K) {
    if ((K & 255) != 0) return 0;
    if (fmt == TRIPI_GGML_F32 || fmt == TRIPI_GGML_F16 || fmt == TRIPI_GGML_BF16 ||
        fmt == TRIPI_FMT_Q4_G32 || fmt == TRIPI_FMT_Q8_I8MM4 ||
        fmt == TRIPI_GGML_PQ2_0 || fmt == TRIPI_GGML_Q2_0) {
        return 0;
    }
    if (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || fmt == TRIPI_GGML_Q6_K ||
        fmt == TRIPI_GGML_Q2_K || fmt == TRIPI_GGML_Q3_K || fmt == TRIPI_FMT_Q3K_FAST ||
        fmt == TRIPI_GGML_IQ2_XXS || fmt == TRIPI_GGML_IQ2_XS ||
        fmt == TRIPI_GGML_IQ3_XXS || fmt == TRIPI_GGML_IQ3_S || fmt == TRIPI_GGML_IQ2_S ||
        fmt == TRIPI_GGML_IQ4_XS || fmt == TRIPI_GGML_IQ1_M || fmt == TRIPI_GGML_Q4_0) {
        return 1;
    }
    return 2;
}

typedef struct {
    const uint8_t *w_up;
    int            t_up, D, LR, HC, H;
    const float   *N;
    float         *gate;
    float         *mixed;
} Q4HcUpGateMixCtx;

static void q4_hc_up_gatemix_task(int tid, int nt, void *p) {
    Q4HcUpGateMixCtx *c = (Q4HcUpGateMixCtx *)p;
    const int H = c->H, HC = c->HC, D = c->D, LR = c->LR;
    int j0, j1;
    v2_split_range(tid, nt, H, 4, &j0, &j1);
    if (j0 >= j1) return;
    for (int s = 0; s < HC; s++) {
        v2_matvec_rows_s(c->w_up, c->t_up, D, LR, c->gate, s * H + j0, s * H + j1, 0);
    }
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t vinv = vdupq_n_f32(1.0f / (float)HC);
    for (int j = j0; j < j1; j += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int s = 0; s < HC; s++) {
            const size_t off = (size_t)s * H + j;
            float32x4_t g = vld1q_f32(c->gate + off);
            float32x4_t sig = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
            acc = vfmaq_f32(acc, vld1q_f32(c->N + off), sig);
        }
        vst1q_f32(c->mixed + j, vmulq_f32(acc, vinv));
    }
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
            const size_t off = ((size_t)t * c->a.HC + s) * c->a.H;
            v2_rmsnorm(c->a.X + off, c->a.norm_w + (size_t)s * c->a.H, c->a.H, c->a.eps, c->a.N + off);
        } else {
            int j = idx - na;
            int t = j / c->b.HC;
            int s = j % c->b.HC;
            const size_t off = ((size_t)t * c->b.HC + s) * c->b.H;
            v2_rmsnorm(c->b.X + off, c->b.norm_w + (size_t)s * c->b.H, c->b.H, c->b.eps, c->b.N + off);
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
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t vinv = vdupq_n_f32(inv_hc);
    const int nq = H / 4;
    const int total = c->n * nq;
    const int idx0 = (total * tid) / nt;
    const int idx1 = (total * (tid + 1)) / nt;
    for (int idx = idx0; idx < idx1; idx++) {
        const int t = idx / nq;
        const int j = (idx % nq) * 4;
        const float *Nt = c->N + (size_t)t * D;
        const float *Gt = c->gate + (size_t)t * D;
        float *Mt = c->mixed + (size_t)t * H;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int s = 0; s < HC; s++) {
            const size_t off = (size_t)s * H + j;
            float32x4_t g = vld1q_f32(Gt + off);
            float32x4_t sig = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
            acc = vfmaq_f32(acc, vld1q_f32(Nt + off), sig);
        }
        vst1q_f32(Mt + j, vmulq_f32(acc, vinv));
    }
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
    const float32x4_t vinv = vdupq_n_f32(inv_hc);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    for (int t = t0; t < t1; t++) {
        const float *us = c->hc_u + (size_t)t * u_stride;
        if (c->has_inject && c->out_inj) {
            float *idst = c->out_inj + (size_t)t * HC;
            if (HC == 4) {
                float32x4_t v = vmulq_f32(vld1q_f32(us + LR), vinv);
                vst1q_f32(idst, vdivq_f32(vdupq_n_f32(2.0f), vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(v)))));
            } else {
                for (int s = 0; s < HC; s++) {
                    float v = us[LR + s] * inv_hc;
                    idst[s] = 2.0f / (1.0f + expf(-v));
                }
            }
        }
        float *lo_dst = c->hc_lo + (size_t)t * LR;
        int j = 0;
        for (; j + 4 <= LR; j += 4) {
            float32x4_t v = vmulq_f32(vld1q_f32(us + j), vinv);
            vst1q_f32(lo_dst + j, vdivq_f32(v, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(v)))));
        }
        for (; j < LR; j++) {
            float v = us[j] * inv_hc;
            lo_dst[j] = v / (1.0f + expf(-v));
        }
    }
}

static void q4_hc_mix(
    const float *X, int n,
    const float *norm_w,
    const uint8_t *w_di, int t_di,
    const uint8_t *w_down, int t_down,
    const uint8_t *w_inj, int t_inj,
    const uint8_t *w_up, int t_up,
    int has_inject,
    float *out_mixed, float *out_inj
) {
    const int H = Q4.spec.H, HC = Q4.spec.HC, LR = Q4.spec.HC_LR, D = HC * H;
    const float inv_hc = 1.0f / (float)HC;

    const int preq_di = (n == 1 && has_inject && w_di) ? q4_m1_preq_mode(t_di, H) : 0;

    // 1. Per-stream RMSNorm(X, norm_w) -> Q4.N_buf [n, 8192] (+ fused L1 Q8_K/Q8_0 quant at n==1!)
    Q4HcNormCtx nc = { X, norm_w, Q4.N_buf, n, HC, H, Q4.spec.eps, preq_di };
    if (n * HC >= 4 && P.nt > 1) v2_parallel(q4_hc_norm_task, &nc);
    else q4_hc_norm_task(0, 1, &nc);

    // 2. Low-rank down + optional inject projection
    const int u_stride = LR + (has_inject ? HC : 0);
    if (has_inject && w_di) {
        if (preq_di != 0) {
            A_BUF.x_f32 = Q4.N_buf;
            V2LinCtx lc = { w_di, NULL, Q4.hc_u, t_di, LR + HC, D, 1, u_stride, 0, 0 };
            v2_parallel(v2_lin_task, &lc);
        } else {
            v2_linear_batch(w_di, t_di, LR + HC, D, n, Q4.N_buf, Q4.hc_u, u_stride);
        }
    } else {
        v2_linear_batch(w_down, t_down, LR, D, n, Q4.N_buf, Q4.hc_u, u_stride);
        if (has_inject && w_inj) {
            float inj_stk[512 * 8];
            const size_t inj_elems = (size_t)n * (size_t)HC;
            float *inj_tmp = (inj_elems <= 512u * 8u)
                ? inj_stk
                : (float *)v2_aligned_alloc(inj_elems * sizeof(float));
            if (!inj_tmp) { Q4.last_io_error = -ENOMEM; return; }
            v2_linear_batch(w_inj, t_inj, HC, D, n, Q4.N_buf, inj_tmp, HC);
            for (int t = 0; t < n; t++) {
                for (int s = 0; s < HC; s++) Q4.hc_u[(size_t)t * u_stride + LR + s] = inj_tmp[(size_t)t * (size_t)HC + s];
            }
            if (inj_tmp != inj_stk) free(inj_tmp);
        }
    }

    // 3. Parallel NEON scale by 1/HC, SiLU(lo) -> Q4.hc_lo [n, LR], and inject = 2 * sigmoid(u_inj)
    Q4HcActCtx ac = { Q4.hc_u, Q4.hc_lo, out_inj, n, LR, HC, u_stride, has_inject, inv_hc };
    if (n >= 4 && P.nt > 1) v2_parallel(q4_hc_act_task, &ac);
    else q4_hc_act_task(0, 1, &ac);

    // 4+5. Fused Up projection + GateMix at n==1 (saves 80 barriers/tok + 5 MiB hc_gate L2 traffic!)
    if (n == 1 && (H & 3) == 0) {
        v2_quant_act_for_fmt(Q4.hc_lo, 1, LR, t_up);
        Q4HcUpGateMixCtx ugc = { w_up, t_up, D, LR, HC, H, Q4.N_buf, Q4.hc_gate, out_mixed };
        if (P.nt > 1) v2_parallel(q4_hc_up_gatemix_task, &ugc);
        else          q4_hc_up_gatemix_task(0, 1, &ugc);
    } else {
        v2_linear_batch(w_up, t_up, D, LR, n, Q4.hc_lo, Q4.hc_gate, D);
        Q4HcGateMixCtx mc = { Q4.N_buf, Q4.hc_gate, out_mixed, n, HC, H };
        if (P.nt > 1) v2_parallel(q4_hc_gatemix_task, &mc);
        else q4_hc_gatemix_task(0, 1, &mc);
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
        float *Xs = c->X + (size_t)t * D + (size_t)s * H;
        const float *yt = c->y + (size_t)t * H;
        float32x4_t vw = vdupq_n_f32(c->inj[(size_t)t * HC + s]);
        for (int j = 0; j < H; j += 4) {
            vst1q_f32(Xs + j, vfmaq_f32(vld1q_f32(Xs + j), vld1q_f32(yt + j), vw));
        }
    }
}

static inline void q4_hc_combine(float *X, const float *y, const float *inj, int n) {
    Q4HcCombCtx cc = { X, y, inj, n, Q4.spec.HC, Q4.spec.H };
    if (n >= 2 && P.nt > 1) v2_parallel(q4_hc_comb_task, &cc);
    else q4_hc_comb_task(0, 1, &cc);
}

// ----------------------------------------------------------------------------
// Layer-1 Zero-RAM Streaming 3-Gram PLE (pread() + dilated conv1d d=3, K=4)
// ----------------------------------------------------------------------------
typedef struct {
    const uint32_t *rows; // [n * n_heads]
    float          *emb;  // [n, n_heads * head_dim]
    int             n, n_heads, head_dim;
    _Atomic int     io_err;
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
        float *dst = c->emb + (size_t)idx * c->head_dim;
        tripi_dequant_row(c->raw_all + (size_t)idx * c->rb, c->ple_type, c->head_dim, dst);
        if (c->sc != 1.0f) {
            for (int j = 0; j < c->head_dim; j++) dst[j] *= c->sc;
        }
    }
}

static void q4_ple_read_task(int tid, int nt, void *p) {
    Q4PleReadCtx *c = (Q4PleReadCtx *)p;
    const TriPiQ4Spec *s = &Q4.spec;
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
        float *dst = c->emb + (size_t)idx * c->head_dim;
        if (q4_pread_exact(s->ple_fd, raw, rb, off) == 0) {
            tripi_dequant_row(raw, s->ple_type, c->head_dim, dst);
            if (sc != 1.0f) {
                for (int j = 0; j < c->head_dim; j++) dst[j] *= sc;
            }
        } else {
            // Fail-closed: record hard I/O error instead of silently zero-filling embeddings!
            atomic_store(&c->io_err, -EIO);
            break;
        }
    }
    if (raw != stack_raw) free(raw);
}

typedef struct {
    const float *conv_w;     // [4, D]
    float       *conv_state; // [9, D] (hist = (K-1)*dil = 9)
    const float *normed;     // [n, D]
    const float *gated;      // [n, D]
    float       *X;          // [n, D] in-place: X += gated + silu(conv)
    int          n, D, dil, K;
} Q4PleConvCtx;

static void q4_ple_conv_task(int tid, int nt, void *p) {
    Q4PleConvCtx *c = (Q4PleConvCtx *)p;
    const int D = c->D, n = c->n, dil = c->dil, K = c->K;
    const int hist = (K - 1) * dil; // 9
    const int nq = D / 4;
    const int d0 = ((nq * tid) / nt) * 4;
    const int d1 = ((nq * (tid + 1)) / nt) * 4;
    if (d0 >= d1) return;
    const float *w0 = c->conv_w;
    const float *w1 = c->conv_w + D;
    const float *w2 = c->conv_w + 2 * D;
    const float *w3 = c->conv_w + 3 * D;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int t = 0; t < n; t++) {
        const float *zt = c->normed + (size_t)t * D;
        const float *gt = c->gated  + (size_t)t * D;
        float       *Xt = c->X      + (size_t)t * D;
        // Dilated taps: t-9 -> state[0], t-6 -> state[3], t-3 -> state[6], t -> zt
        float *s0 = c->conv_state + (size_t)0 * D;
        float *s3 = c->conv_state + (size_t)3 * D;
        float *s6 = c->conv_state + (size_t)6 * D;
        for (int d = d0; d < d1; d += 4) {
            float32x4_t zcur = vld1q_f32(zt + d);
            float32x4_t u = vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(vmulq_f32(vld1q_f32(s0 + d), vld1q_f32(w0 + d)),
                              vld1q_f32(s3 + d), vld1q_f32(w1 + d)),
                    vld1q_f32(s6 + d), vld1q_f32(w2 + d)),
                zcur, vld1q_f32(w3 + d));
            float32x4_t su = vdivq_f32(u, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(u))));
            float32x4_t add = vaddq_f32(vld1q_f32(gt + d), su);
            vst1q_f32(Xt + d, vaddq_f32(vld1q_f32(Xt + d), add));
            // Shift state[0..hist-2] <- state[1..hist-1], state[hist-1] <- zcur
            for (int r = 0; r < hist - 1; r++) {
                vst1q_f32(c->conv_state + (size_t)r * D + d, vld1q_f32(c->conv_state + (size_t)(r + 1) * D + d));
            }
            vst1q_f32(c->conv_state + (size_t)(hist - 1) * D + d, zcur);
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
        const float *vt = c->val + (size_t)t * H;
        for (int st = 0; st < HC; st++) {
            const size_t off = ((size_t)t * HC + st) * H;
            const float *kt = c->key + off;
            const float *qt = c->qnorm + off;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (int j = 0; j < H; j += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(kt + j),     vld1q_f32(qt + j));
                a1 = vfmaq_f32(a1, vld1q_f32(kt + j + 4), vld1q_f32(qt + j + 4));
            }
            float ds = vaddvq_f32(vaddq_f32(a0, a1)) * c->inv_sqrt_h;
            float sgn = (ds > 0.0f) ? 1.0f : ((ds < 0.0f) ? -1.0f : 0.0f);
            float mag = sqrtf(fabsf(ds) > 1e-6f ? fabsf(ds) : 1e-6f);
            float g = 1.0f / (1.0f + expf(-(sgn * mag)));
            float32x4_t vg = vdupq_n_f32(g);
            float *dst = c->gated + off;
            for (int j = 0; j < H; j += 4) {
                vst1q_f32(dst + j, vmulq_f32(vld1q_f32(vt + j), vg));
            }
        }
    }
}

static void q4_ple_apply(const TriPiQ4Layer *L, float *X, int n, int pos0) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, HC = s->HC, D = HC * H;
    const int n_gram = s->ple_ngram;      // 3
    const int per_g  = s->ple_hpn;        // 8
    const int n_h    = (n_gram - 1) * per_g; // 16
    const int64_t eos = (int64_t)s->ple_eos_id;

    if (pos0 == 0) {
        memset(Q4.ple_conv_state, 0, (size_t)((s->ple_conv_k - 1) * n_gram) * D * sizeof(float));
    }

    // 1. Exact 64-bit XOR n-gram hashes with EOS window reset (qwen4exp.cpp:1461-1487)
    uint32_t rows_stack[1024];
    int n_rows_tot = n * n_h;
    uint32_t *rows = (n_rows_tot <= 1024) ? rows_stack : (uint32_t *)malloc((size_t)n_rows_tot * sizeof(uint32_t));
    if (!rows) { Q4.last_io_error = -ENOMEM; return; }
    for (int t = 0; t < n; t++) {
        const int p = pos0 + t;
        uint64_t ctx[4];
        ctx[0] = (uint64_t)(uint32_t)Q4.tok_hist[p];
        int cut = 0;
        for (int j = 1; j < n_gram; j++) {
            int64_t prev_t = (p - j >= 0) ? (int64_t)Q4.tok_hist[p - j] : -1;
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
                rows[(size_t)t * n_h + hi] = s->ple_offsets[hi] + (uint32_t)(mixed % (uint64_t)s->ple_vocabs[hi]);
            }
        }
        if (t == n - 1) Q4.cur_ple_h3 = mixed;
    }

    // 2. Zero-RAM streaming PLE read + dequant into Q4.ple_emb [n, H] (fail-closed!)
    TriPiStreamStore *pstore = Q4.ple_store ? Q4.ple_store : Q4.stream_store;
    if (pstore) {
        const int total_rows = n * n_h;
        const size_t rb = (size_t)s->ple_row_bytes;
        const size_t need_bytes = (size_t)total_rows * rb;
        uint8_t stack_raw[8192];
        uint8_t *raw_all = (need_bytes <= sizeof(stack_raw)) ? stack_raw : (uint8_t *)malloc(need_bytes);
        if (!raw_all) {
            Q4.last_io_error = -ENOMEM;
            if (rows != rows_stack) free(rows);
            return;
        }
        (void)tripi_stream_ple_prefetch_chunk(pstore, rows, total_rows);
        int frc = tripi_stream_ple_fetch_raw(pstore, rows, total_rows, raw_all);
        if (frc == 0) {
            Q4PleDeqCtx dc = { raw_all, Q4.ple_emb, total_rows, s->ple_head_dim, s->ple_type, rb, s->ple_scale };
            if (total_rows >= 64 && P.nt > 1) v2_parallel(q4_ple_deq_task, &dc);
            else q4_ple_deq_task(0, 1, &dc);
        } else {
            // Fallback to fail-closed pread only if PLE wasn't initialized on store
            if (frc == -EINVAL) {
                Q4PleReadCtx rc = { rows, Q4.ple_emb, n, n_h, s->ple_head_dim, 0 };
                if (n * n_h >= 16 && P.nt > 1) v2_parallel(q4_ple_read_task, &rc);
                else q4_ple_read_task(0, 1, &rc);
                int rerr = atomic_load(&rc.io_err);
                if (rerr != 0) Q4.last_io_error = rerr;
            } else {
                Q4.last_io_error = frc;
            }
        }
        if (raw_all != stack_raw) free(raw_all);
    } else {
        Q4PleReadCtx rc = { rows, Q4.ple_emb, n, n_h, s->ple_head_dim, 0 };
        if (n * n_h >= 16 && P.nt > 1) v2_parallel(q4_ple_read_task, &rc);
        else q4_ple_read_task(0, 1, &rc);
        int rerr = atomic_load(&rc.io_err);
        if (rerr != 0) Q4.last_io_error = rerr;
    }
    if (rows != rows_stack) free(rows);
    v2_linear_batch(L->ple_key_w, L->t_ple_key, D, H, n, Q4.ple_emb, Q4.ple_key, D);
    v2_linear_batch(L->ple_val_w, L->t_ple_val, H, H, n, Q4.ple_emb, Q4.ple_val, H);

    // 4. Grouped RMSNorm on key and X (query) fused into one parallel region
    {
        Q4HcNormCtx kc = { Q4.ple_key, L->ple_norm_key, Q4.ple_key, n, HC, H, s->eps, 0 };
        Q4HcNormCtx qc = { X,          L->ple_norm_query, Q4.ple_qnorm, n, HC, H, s->eps, 0 };
        if (n * HC >= 4 && P.nt > 1) {
            Q4HcNorm2Ctx n2 = { kc, qc };
            v2_parallel(q4_hc_norm2_task, &n2);
        } else {
            q4_hc_norm_task(0, 1, &kc);
            q4_hc_norm_task(0, 1, &qc);
        }
    }

    // 5. Parallel signed-sqrt sigmoid gate per stream -> gated = val * gate
    {
        Q4PleGateCtx gc = { Q4.ple_val, Q4.ple_key, Q4.ple_qnorm, Q4.ple_gated, n, HC, H, 1.0f / sqrtf((float)H) };
        if (n >= 8 && P.nt > 1) v2_parallel(q4_ple_gate_task, &gc);
        else q4_ple_gate_task(0, 1, &gc);
    }

    // 6. Grouped RMSNorm(gated, ple_norm_conv) -> Q4.ple_normed
    {
        Q4HcNormCtx cc = { Q4.ple_gated, L->ple_norm_conv, Q4.ple_normed, n, HC, H, s->eps, 0 };
        if (n * HC >= 4 && P.nt > 1) v2_parallel(q4_hc_norm_task, &cc);
        else q4_hc_norm_task(0, 1, &cc);
    }
    if (Q4.spec_capture && n <= 16 && Q4.spec_ple_norm) {
        memcpy(Q4.spec_ple_norm, Q4.ple_normed, (size_t)n * D * sizeof(float));
    }

    // 7. Dilated causal depthwise Conv1D (K=4, dilation=3) + SiLU + X += gated + conv_out
    Q4PleConvCtx pcc = { L->ple_conv_w, Q4.ple_conv_state, Q4.ple_normed, Q4.ple_gated, X, n, D, n_gram, s->ple_conv_k };
    if (P.nt > 1) v2_parallel(q4_ple_conv_task, &pcc);
    else q4_ple_conv_task(0, 1, &pcc);
}

// ----------------------------------------------------------------------------
// Qwen4 Sigmoid-Gated DeltaNet Recurrence (ONLY diff from Qwen3.5: sigmoid(z)!)
// ----------------------------------------------------------------------------
typedef struct {
    const TriPiQ4Layer *L;
    int                 layer, n, NK, NV, DK, DV, C, row_tile;
    float               eps;
    const float        *S_in;
    float              *S_out;
    const float        *qkv;
    const float        *z_all;
    const float        *alpha;
    const float        *beta;
    const float        *kq_all;
    float              *out_all;
    _Atomic int         next_hv;
} Q4GdnRecCtx;

static inline void q4_gdn_head_run_tiled(
    const TriPiQ4Layer *L, int hv, int hk, int off, int n,
    int NK, int NV, int DK, int DV, int C, float eps, int row_tile,
    const float *S_in0, float *S_out,
    const float *qkv, const float *z_all, const float *alpha, const float *beta,
    const float *kq_all, float *out_all
) {
    const float scale = 1.0f / sqrtf((float)DK);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float a_val = L->ssm_a[hv];
    const float dt_b  = L->ssm_dt_bias[hv];
    const int rtile = (row_tile > 0 && n > 1 && (DV & 1) == 0) ? row_tile : 0;

    if (rtile > 0) {
        float decay_t[64], beta_t[64], kq_t[64];
        for (int t0 = 0; t0 < n; t0 += 64) {
            const int tb = (t0 + 64 <= n) ? 64 : (n - t0);
            for (int tt = 0; tt < tb; tt++) {
                const int gt = off + t0 + tt;
                const size_t ix = (size_t)gt * NV + hv;
                const float alp = alpha[ix] + dt_b;
                const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
                decay_t[tt] = expf(a_val * sp);
                beta_t[tt]  = 1.0f / (1.0f + expf(-beta[ix]));
                if (kq_all) {
                    kq_t[tt] = kq_all[(size_t)gt * NK + hk];
                } else {
                    const float *q = qkv + (size_t)gt * C + (size_t)hk * DK;
                    const float *k = qkv + (size_t)gt * C + (size_t)(NK + hk) * DK;
                    kq_t[tt] = v2_gdn_kq(k, q, DK);
                }
            }
            // State-row tiled traversal: keep rtile rows (e.g. 32 * 128 * 4B = 16 KiB) hot in L1D across tb tokens!
            for (int j0 = 0; j0 < DV; j0 += rtile) {
                const int j1 = (j0 + rtile < DV) ? (j0 + rtile) : DV;
                for (int tt = 0; tt < tb; tt++) {
                    const int gt = off + t0 + tt;
                    const float *S_rd = (t0 == 0 && tt == 0) ? S_in0 : S_out;
                    const float decay  = decay_t[tt];
                    const float beta_v = beta_t[tt];
                    const float kq     = kq_t[tt];
                    const float32x4_t vdec = vdupq_n_f32(decay);
                    const float *q = qkv + (size_t)gt * C + (size_t)hk * DK;
                    const float *k = qkv + (size_t)gt * C + (size_t)(NK + hk) * DK;
                    const float *v = qkv + (size_t)gt * C + (size_t)(2 * NK * DK) + (size_t)hv * DV;
                    float *out_h   = out_all + (size_t)gt * (NV * DV) + (size_t)hv * DV;
                    for (int j = j0; j < j1; j += 2) {
                        const float *sr0 = S_rd  + (size_t)j * DK;
                        const float *sr1 = sr0   + DK;
                        float       *sw0 = S_out + (size_t)j * DK;
                        float       *sw1 = sw0   + DK;
                        float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                        float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            float32x4_t vq = vld1q_f32(q + i);
                            float32x4_t s0 = vld1q_f32(sr0 + i);
                            float32x4_t s1 = vld1q_f32(sr1 + i);
                            sk0 = vfmaq_f32(sk0, s0, vk); sq0 = vfmaq_f32(sq0, s0, vq);
                            sk1 = vfmaq_f32(sk1, s1, vk); sq1 = vfmaq_f32(sq1, s1, vq);
                        }
                        const float d0 = (v[j]     - decay * vaddvq_f32(sk0)) * beta_v;
                        const float d1 = (v[j + 1] - decay * vaddvq_f32(sk1)) * beta_v;
                        out_h[j]     = (decay * vaddvq_f32(sq0) + d0 * kq) * scale;
                        out_h[j + 1] = (decay * vaddvq_f32(sq1) + d1 * kq) * scale;
                        const float32x4_t vd0 = vdupq_n_f32(d0);
                        const float32x4_t vd1 = vdupq_n_f32(d1);
                        for (int i = 0; i < DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                            vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                        }
                    }
                }
            }
            for (int tt = 0; tt < tb; tt++) {
                const int gt = off + t0 + tt;
                const float *z = z_all + (size_t)gt * (NV * DV) + (size_t)hv * DV;
                float *out_h   = out_all + (size_t)gt * (NV * DV) + (size_t)hv * DV;
                // Qwen4 GDN Gated RMSNorm: RMSNorm(o, ssm_norm, eps) * SIGMOID(z)
                v2_rmsnorm(out_h, L->ssm_norm, DV, eps, out_h);
                for (int j = 0; j < DV; j += 4) {
                    float32x4_t vz = vld1q_f32(z + j);
                    float32x4_t sg = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vz))));
                    vst1q_f32(out_h + j, vmulq_f32(vld1q_f32(out_h + j), sg));
                }
            }
        }
        return;
    }

    float o_tmp[256] __attribute__((aligned(64)));
    for (int t = 0; t < n; t++) {
        const int gt = off + t;
        const float *S_rd = (t == 0) ? S_in0 : S_out;
        const float alp = alpha[(size_t)gt * NV + hv] + dt_b;
        const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
        const float decay  = expf(a_val * sp);
        const float beta_v = 1.0f / (1.0f + expf(-beta[(size_t)gt * NV + hv]));

        const float *q = qkv + (size_t)gt * C + (size_t)hk * DK;
        const float *k = qkv + (size_t)gt * C + (size_t)(NK + hk) * DK;
        const float *v = qkv + (size_t)gt * C + (size_t)(2 * NK * DK) + (size_t)hv * DV;
        const float *z = z_all + (size_t)gt * (NV * DV) + (size_t)hv * DV;
        float *out_h   = out_all + (size_t)gt * (NV * DV) + (size_t)hv * DV;

        const float kq = kq_all ? kq_all[(size_t)gt * NK + hk] : v2_gdn_kq(k, q, DK);
        const float32x4_t vdec = vdupq_n_f32(decay);

        for (int j = 0; j < DV; j += 2) {
            const float *sr0 = S_rd  + (size_t)j * DK;
            const float *sr1 = sr0   + DK;
            float       *sw0 = S_out + (size_t)j * DK;
            float       *sw1 = sw0   + DK;
            float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
            float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
            for (int i = 0; i < DK; i += 4) {
                float32x4_t vk = vld1q_f32(k + i);
                float32x4_t vq = vld1q_f32(q + i);
                float32x4_t s0 = vld1q_f32(sr0 + i);
                float32x4_t s1 = vld1q_f32(sr1 + i);
                sk0 = vfmaq_f32(sk0, s0, vk); sq0 = vfmaq_f32(sq0, s0, vq);
                sk1 = vfmaq_f32(sk1, s1, vk); sq1 = vfmaq_f32(sq1, s1, vq);
            }
            const float d0 = (v[j]     - decay * vaddvq_f32(sk0)) * beta_v;
            const float d1 = (v[j + 1] - decay * vaddvq_f32(sk1)) * beta_v;
            o_tmp[j]     = (decay * vaddvq_f32(sq0) + d0 * kq) * scale;
            o_tmp[j + 1] = (decay * vaddvq_f32(sq1) + d1 * kq) * scale;
            const float32x4_t vd0 = vdupq_n_f32(d0);
            const float32x4_t vd1 = vdupq_n_f32(d1);
            for (int i = 0; i < DK; i += 4) {
                float32x4_t vk = vld1q_f32(k + i);
                vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
            }
        }
        // Qwen4 GDN Gated RMSNorm: RMSNorm(o, ssm_norm, eps) * SIGMOID(z) (NOT SiLU!)
        v2_rmsnorm(o_tmp, L->ssm_norm, DV, eps, out_h);
        for (int j = 0; j < DV; j += 4) {
            float32x4_t vz = vld1q_f32(z + j);
            float32x4_t sg = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vz))));
            vst1q_f32(out_h + j, vmulq_f32(vld1q_f32(out_h + j), sg));
        }
    }
}

static void q4_gdn_recurrence_task(int tid, int nt, void *p) {
    Q4GdnRecCtx *c = (Q4GdnRecCtx *)p;
    const int NV = c->NV, NK = c->NK, DK = c->DK, DV = c->DV;
    (void)tid; (void)nt;
    while (1) {
        int hv = atomic_fetch_add_explicit(&c->next_hv, 1, memory_order_relaxed);
        if (hv >= NV) break;
        q4_gdn_head_run_tiled(
            c->L, hv, hv % NK, 0, c->n, NK, NV, DK, DV, c->C, c->eps, c->row_tile,
            c->S_in + (size_t)hv * DV * DK, c->S_out + (size_t)hv * DV * DK,
            c->qkv, c->z_all, c->alpha, c->beta, c->kq_all, c->out_all
        );
    }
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
        const float *src = c->qkvz + (size_t)tok * stride;
        memcpy(c->qkv + (size_t)tok * gdn_c, src,         (size_t)gdn_c * sizeof(float));
        memcpy(c->z   + (size_t)tok * gdn_z, src + gdn_c, (size_t)gdn_z * sizeof(float));
    }
}

typedef struct {
    float *qkv;
    float *kq_all; // optional [n, NK] shared k.q precompute (hot in L1 right after L2-norm!)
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
        float *qt = c->qkv + (size_t)tok * gdn_c;
        float *kt = qt + (size_t)NK * DK;
        float *qh = qt + (size_t)hk * DK;
        float *kh = kt + (size_t)hk * DK;
        float32x4_t sq = vdupq_n_f32(0.0f), sk = vdupq_n_f32(0.0f);
        for (int i = 0; i < DK; i += 4) {
            float32x4_t vq = vld1q_f32(qh + i), vk = vld1q_f32(kh + i);
            sq = vfmaq_f32(sq, vq, vq); sk = vfmaq_f32(sk, vk, vk);
        }
        float32x4_t iq = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sq) + eps));
        float32x4_t ik = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sk) + eps));
        float32x4_t kq0 = vdupq_n_f32(0.0f), kq1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < DK; i += 8) {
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
        if (c->kq_all) c->kq_all[idx] = vaddvq_f32(vaddq_f32(kq0, kq1));
    }
}

static void q4_run_gdn_layer(int l, const TriPiQ4Layer *L, const float *h_in, int n, int pos0, float *out_y) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV;
    const int gdn_z = NV * DV;
    if (pos0 == 0) {
        memset(Q4.conv_state[l], 0, (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float));
        memset(Q4.gdn_state[l],  0, (size_t)NV * DK * DV * sizeof(float));
    }

    if (L->wqkv_z) {
        const int use_pf = q4_use_pf(n, L->wqkv_z_pf, L->t_qkv_z_pf);
        const uint8_t *w = use_pf ? L->wqkv_z_pf : L->wqkv_z;
        const int      t = use_pf ? L->t_qkv_z_pf : L->t_qkv_z;
        v2_linear_batch(w, t, gdn_c + gdn_z, H, n, h_in, Q4.gdn_qkvz, gdn_c + gdn_z);
        Q4GdnSplitCtx sc = { Q4.gdn_qkvz, Q4.gdn_qkv, Q4.gdn_z, n, gdn_c, gdn_z };
        if (n >= 8 && P.nt > 1) v2_parallel(q4_gdn_split_task, &sc);
        else q4_gdn_split_task(0, 1, &sc);
    } else {
        v2_linear_batch(L->wqkv, L->t_qkv, gdn_c, H, n, h_in, Q4.gdn_qkv, gdn_c);
        v2_linear_batch(L->wz,   L->t_z,   gdn_z, H, n, h_in, Q4.gdn_z,   gdn_z);
    }

    if (L->wba) {
        v2_linear_batch(L->wba, L->t_ba, 2 * NV, H, n, h_in, Q4.gdn_ba, 2 * NV);
        for (int tok = 0; tok < n; tok++) {
            const float *src = Q4.gdn_ba + (size_t)tok * (2 * NV);
            memcpy(Q4.gdn_beta  + (size_t)tok * NV, src,      (size_t)NV * sizeof(float));
            memcpy(Q4.gdn_alpha + (size_t)tok * NV, src + NV, (size_t)NV * sizeof(float));
        }
    } else {
        v2_linear_batch(L->wbeta,  L->t_beta,  NV, H, n, h_in, Q4.gdn_beta,  NV);
        v2_linear_batch(L->walpha, L->t_alpha, NV, H, n, h_in, Q4.gdn_alpha, NV);
    }
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_Q,         h_in, H, n, Q4.gdn_qkv,   gdn_c);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_K,         h_in, H, n, Q4.gdn_z,     gdn_z);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_ATTN_GATE, h_in, H, n, Q4.gdn_z,     gdn_z);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_ALPHA,     h_in, H, n, Q4.gdn_alpha, NV);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_BETA,      h_in, H, n, Q4.gdn_beta,  NV);

    if (Q4.spec_capture && n <= 16 && Q4.spec_conv_in && Q4.spec_conv_in[l]) {
        memcpy(Q4.spec_conv_in[l], Q4.gdn_qkv, (size_t)n * gdn_c * sizeof(float));
    }

    V2GdnConvCtx cc = { L->conv_w, Q4.conv_state[l], Q4.gdn_qkv, n, gdn_c };
    if (n >= 2 && P.nt > 1) v2_parallel(v2_gdn_conv_silu_task, &cc);
    else v2_gdn_conv_silu_task(0, 1, &cc);

    // Parallel L2-normalize Q and K per head + shared k.q precompute into dead Q4.gdn_ba ([n, NK])!
    float *kq_shared = (Q4.gdn_ba && NK <= 2 * NV) ? Q4.gdn_ba : NULL;
    {
        Q4GdnL2Ctx l2c = { Q4.gdn_qkv, kq_shared, n, gdn_c, NK, DK, s->eps };
        if (n >= 2 && P.nt > 1) v2_parallel(q4_gdn_l2norm_task, &l2c);
        else q4_gdn_l2norm_task(0, 1, &l2c);
    }

    if (Q4.spec_capture && n <= 16 && Q4.spec_gdn_qkv && Q4.spec_gdn_qkv[l]) {
        memcpy(Q4.spec_gdn_qkv[l],   Q4.gdn_qkv,   (size_t)n * gdn_c * sizeof(float));
        memcpy(Q4.spec_gdn_alpha[l], Q4.gdn_alpha, (size_t)n * NV    * sizeof(float));
        memcpy(Q4.spec_gdn_beta[l],  Q4.gdn_beta,  (size_t)n * NV    * sizeof(float));
    }

    Q4GdnRecCtx rc;
    rc.L = L; rc.layer = l; rc.n = n; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.row_tile = v2_gdn_tile_rows();
    rc.eps = s->eps; rc.qkv = Q4.gdn_qkv; rc.z_all = Q4.gdn_z; rc.alpha = Q4.gdn_alpha; rc.beta = Q4.gdn_beta;
    rc.kq_all = kq_shared; rc.out_all = Q4.gdn_out;
    if (Q4.gdn_spec_active && Q4.in_verify && Q4.gdn_snap && Q4.gdn_snap[l]) {
        rc.S_in  = Q4.gdn_state[l];
        rc.S_out = Q4.gdn_snap[l];
        Q4.gdn_spec_written = 1;
    } else {
        if (!Q4.in_verify) { Q4.gdn_spec_active = 0; Q4.gdn_spec_written = 0; }
        rc.S_in  = Q4.gdn_state[l];
        rc.S_out = Q4.gdn_state[l];
    }
    atomic_store(&rc.next_hv, 0);
    v2_parallel(q4_gdn_recurrence_task, &rc);

    const int use_pf_o = q4_use_pf(n, L->ssm_out_pf, L->t_ssm_out_pf);
    const uint8_t *wo = use_pf_o ? L->ssm_out_pf : L->ssm_out;
    const int      to = use_pf_o ? L->t_ssm_out_pf : L->t_ssm_out;
    v2_linear_batch(wo, to, H, gdn_z, n, Q4.gdn_out, out_y, H);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_O, Q4.gdn_out, gdn_z, n, out_y, H);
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
    const size_t kv_hb = v2_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const int total = c->n * NH;
    float sc_stack[2560] __attribute__((aligned(64)));
    float *sc = (c->max_sel <= 2560) ? sc_stack : (float *)malloc((size_t)c->max_sel * sizeof(float));
    if (!sc) return;
    for (int job = tid; job < total; job += nt) {
        int t = job / NH, h = job % NH, kvh = h / gqa;
        const float *qh = c->q_all + ((size_t)t * NH + h) * HD;
        const int32_t *cells = c->sel_cells + (size_t)t * c->max_sel;
        int cnt = c->sel_cnt[t];
        if (cnt > c->max_sel) cnt = c->max_sel;
        float *oh = c->out + ((size_t)t * NH + h) * HD;
        memset(oh, 0, (size_t)HD * sizeof(float));
        if (cnt <= 0) continue;
        float mx = -1e30f;
        if (kv_type == 0) {
            for (int i = 0; i < cnt; i++) {
                const __fp16 *kh = (const __fp16 *)(k_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb);
                float v = v2_dot_f32_f16(qh, kh, HD) * c->scale;
                sc[i] = v;
                if (v > mx) mx = v;
            }
        } else {
            for (int i = 0; i < cnt; i++) {
                const uint8_t *kh = k_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb;
                float v = v2_dot_f32_q8_0(qh, kh, HD) * c->scale;
                sc[i] = v;
                if (v > mx) mx = v;
            }
        }
        float sm = 0.0f;
        for (int i = 0; i < cnt; i++) { sc[i] = expf(sc[i] - mx); sm += sc[i]; }
        float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        if (kv_type == 0) {
            for (int i = 0; i < cnt; i++) {
                const float w = sc[i] * inv;
                if (w < 1e-12f) continue;
                float32x4_t vw = vdupq_n_f32(w);
                const __fp16 *vh = (const __fp16 *)(v_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb);
                for (int d = 0; d < HD; d += 8) {
                    float16x8_t v8 = vld1q_f16(vh + d);
                    vst1q_f32(oh + d,     vfmaq_f32(vld1q_f32(oh + d),     vcvt_f32_f16(vget_low_f16(v8)),  vw));
                    vst1q_f32(oh + d + 4, vfmaq_f32(vld1q_f32(oh + d + 4), vcvt_f32_f16(vget_high_f16(v8)), vw));
                }
            }
        } else {
            for (int i = 0; i < cnt; i++) {
                const float w = sc[i] * inv;
                if (w < 1e-12f) continue;
                const uint8_t *vh = v_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb;
                v2_axpy_f32_q8_0(oh, vh, w, HD);
            }
        }
    }
    if (sc != sc_stack) free(sc);
}

typedef struct {
    const Q4SparseAttnCtx *sac;
    int                    G;
    int                    splits;
    int                    cnt;
} Q4SparseM1GqaCtx;

static void q4_sparse_attn_m1_gqa_task(int tid, int nt, void *p) {
    const Q4SparseM1GqaCtx *gc = (const Q4SparseM1GqaCtx *)p;
    const Q4SparseAttnCtx *c = gc->sac;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD, gqa = NH / NKV;
    const int G = gc->G, splits = gc->splits, cnt = gc->cnt;
    const int kv_type = c->kv_type;
    const size_t kv_hb = v2_kv_head_bytes(HD, kv_type);
    const size_t kv_rb = (size_t)NKV * kv_hb;
    const uint8_t *k_base = (const uint8_t *)c->k_cache;
    const uint8_t *v_base = (const uint8_t *)c->v_cache;
    const int32_t *cells = c->sel_cells;
    const float scale = c->scale;
    const int n_groups = NH / G;
    const int total_jobs = n_groups * splits;
    float scores[8][V2_F22_TILE] __attribute__((aligned(64)));

    for (int job = tid; job < total_jobs; job += nt) {
        const int grp = job / splits;
        const int sp  = job % splits;
        const int h0  = grp * G;
        const int kvh = h0 / gqa;
        const int c_lo = (cnt * sp) / splits;
        const int c_hi = (cnt * (sp + 1)) / splits;

        const float *qs[8];
        float *os[8];
        for (int g = 0; g < G; g++) {
            int h = h0 + g;
            qs[g] = c->q_all + (size_t)h * HD;
            os[g] = (splits == 1) ? (c->out + (size_t)h * HD) : (g_v2_fd_o + ((size_t)sp * NH + h) * HD);
            memset(os[g], 0, (size_t)HD * sizeof(float));
        }
        if (c_lo >= c_hi) {
            if (splits > 1) {
                for (int g = 0; g < G; g++) {
                    g_v2_fd_m[sp * NH + h0 + g] = -1e30f;
                    g_v2_fd_l[sp * NH + h0 + g] = 0.0f;
                }
            }
            continue;
        }
        if (splits == 1 && cnt <= 2560) {
            float sc_full[8][2560] __attribute__((aligned(64)));
            float mx[8];
            for (int g = 0; g < G; g++) mx[g] = -1e30f;
            for (int i = 0; i < cnt; i++) {
                const uint8_t *kh_raw = k_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb;
                float ds[8];
                if (kv_type == 1) {
                    if (G == 4)      v2_dot4_f32_q8_0(qs[0], qs[1], qs[2], qs[3], kh_raw, HD, ds);
                    else if (G == 2) v2_dot2_f32_q8_0(qs[0], qs[1], kh_raw, HD, ds);
                    else             v2_dot8_f32_q8_0(qs, kh_raw, HD, ds);
                } else {
                    v2_dotG_f32_f16(qs, G, (const __fp16 *)kh_raw, HD, ds);
                }
                for (int g = 0; g < G; g++) {
                    float v = ds[g] * scale;
                    sc_full[g][i] = v;
                    if (v > mx[g]) mx[g] = v;
                }
            }
            float inv[8];
            for (int g = 0; g < G; g++) {
                float sm = 0.0f;
                for (int i = 0; i < cnt; i++) {
                    float e = expf(sc_full[g][i] - mx[g]);
                    sc_full[g][i] = e;
                    sm += e;
                }
                inv[g] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
            }
            for (int i = 0; i < cnt; i++) {
                float ws[8];
                int any_active = 0;
                for (int g = 0; g < G; g++) {
                    ws[g] = sc_full[g][i] * inv[g];
                    if (ws[g] >= 1e-12f) any_active = 1;
                }
                if (!any_active) continue;
                const uint8_t *vh_raw = v_base + (size_t)cells[i] * kv_rb + (size_t)kvh * kv_hb;
                if (kv_type == 1) v2_axpyG_f32_q8_0(os, ws, G, vh_raw, HD);
                else              v2_axpyG_f32_f16(os, ws, G, (const __fp16 *)vh_raw, HD);
            }
            continue;
        }
        float m_run[8], l_run[8];
        for (int g = 0; g < G; g++) { m_run[g] = -1e30f; l_run[g] = 0.0f; }
        for (int kb = c_lo; kb < c_hi; kb += V2_F22_TILE) {
            const int ke = (kb + V2_F22_TILE < c_hi) ? (kb + V2_F22_TILE) : c_hi;
            const int tlen = ke - kb;
            float tmx[8];
            for (int g = 0; g < G; g++) tmx[g] = -1e30f;
            for (int i = 0; i < tlen; i++) {
                const uint8_t *kh_raw = k_base + (size_t)cells[kb + i] * kv_rb + (size_t)kvh * kv_hb;
                float ds[8];
                if (kv_type == 1) {
                    if (G == 4)      v2_dot4_f32_q8_0(qs[0], qs[1], qs[2], qs[3], kh_raw, HD, ds);
                    else if (G == 2) v2_dot2_f32_q8_0(qs[0], qs[1], kh_raw, HD, ds);
                    else             v2_dot8_f32_q8_0(qs, kh_raw, HD, ds);
                } else {
                    v2_dotG_f32_f16(qs, G, (const __fp16 *)kh_raw, HD, ds);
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
                    v2_scale_f32_vec(os[g], alpha, HD);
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
                if (kv_type == 1) v2_axpyG_f32_q8_0(os, ws, G, vh_raw, HD);
                else              v2_axpyG_f32_f16(os, ws, G, (const __fp16 *)vh_raw, HD);
            }
        }
        if (splits == 1) {
            for (int g = 0; g < G; g++) {
                const float inv = (l_run[g] > 0.0f) ? (1.0f / l_run[g]) : 0.0f;
                v2_scale_f32_vec(os[g], inv, HD);
            }
        } else {
            for (int g = 0; g < G; g++) {
                g_v2_fd_m[sp * NH + h0 + g] = m_run[g];
                g_v2_fd_l[sp * NH + h0 + g] = l_run[g];
            }
        }
    }
}

static inline void q4_run_sparse_attn(Q4SparseAttnCtx *sac) {
    const int gqa = (sac->NKV > 0) ? (sac->NH / sac->NKV) : 1;
    if (sac->n == 1 && gqa >= 2 && sac->max_sel > 0 &&
        sac->NH <= V2_FD_MAX_NH && sac->HD <= V2_FD_MAX_HD && (sac->HD & 7) == 0) {
        int cnt = sac->sel_cnt[0];
        if (cnt > sac->max_sel) cnt = sac->max_sel;
        if (cnt > 0) {
            const int nt = v2_pool_active_nt();
            int G = 1, splits = 1;
            if ((gqa % 8) == 0 && cnt >= 512) {
                G = 8;
                int ng = sac->NH / 8;
                splits = (ng < nt) ? ((nt + ng - 1) / ng) : 1;
                if (splits > V2_FD_MAX_SPLITS) splits = V2_FD_MAX_SPLITS;
            } else if ((gqa % 4) == 0) {
                G = 4;
                int ng = sac->NH / 4;
                if (ng < nt && cnt >= 512) {
                    splits = (nt + ng - 1) / ng;
                    if (splits > V2_FD_MAX_SPLITS) splits = V2_FD_MAX_SPLITS;
                }
            } else if ((gqa % 2) == 0) {
                G = 2;
                int ng = sac->NH / 2;
                if (ng < nt && cnt >= 512) {
                    splits = (nt + ng - 1) / ng;
                    if (splits > V2_FD_MAX_SPLITS) splits = V2_FD_MAX_SPLITS;
                }
            }
            if (G >= 2 && (sac->NH / G) * splits < nt) {
                if ((gqa % 2) == 0 && (sac->NH / 2) >= nt) { G = 2; splits = 1; }
                else { G = 1; splits = 1; }
            }
            if (G >= 2 && (splits == 1 || cnt >= splits * 128)) {
                Q4SparseM1GqaCtx gc = { sac, G, splits, cnt };
                if (splits > 1) v2_fd_lock();
                if (nt > 1) v2_parallel(q4_sparse_attn_m1_gqa_task, &gc);
                else q4_sparse_attn_m1_gqa_task(0, 1, &gc);
                if (splits > 1) {
                    v2_fd_merge_heads(sac->out, sac->NH, sac->HD, splits);
                    v2_fd_unlock();
                }
                return;
            }
        }
    }
    v2_parallel(q4_sparse_attn_task, sac);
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
    for (; ih + 4 <= idx_nh; ih += 4) {
        const float *q0 = iq + (size_t)(ih + 0) * idx_hd;
        const float *q1 = iq + (size_t)(ih + 1) * idx_hd;
        const float *q2 = iq + (size_t)(ih + 2) * idx_hd;
        const float *q3 = iq + (size_t)(ih + 3) * idx_hd;
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
        for (int d = 0; d < idx_hd; d += 8) {
            float32x4_t k0 = vld1q_f32(pk + d);
            float32x4_t k1 = vld1q_f32(pk + d + 4);
            a00 = vfmaq_f32(a00, vld1q_f32(q0 + d), k0); a01 = vfmaq_f32(a01, vld1q_f32(q0 + d + 4), k1);
            a10 = vfmaq_f32(a10, vld1q_f32(q1 + d), k0); a11 = vfmaq_f32(a11, vld1q_f32(q1 + d + 4), k1);
            a20 = vfmaq_f32(a20, vld1q_f32(q2 + d), k0); a21 = vfmaq_f32(a21, vld1q_f32(q2 + d + 4), k1);
            a30 = vfmaq_f32(a30, vld1q_f32(q3 + d), k0); a31 = vfmaq_f32(a31, vld1q_f32(q3 + d + 4), k1);
        }
        float d0 = vaddvq_f32(vaddq_f32(a00, a01)); if (d0 > 0.0f) score += d0;
        float d1 = vaddvq_f32(vaddq_f32(a10, a11)); if (d1 > 0.0f) score += d1;
        float d2 = vaddvq_f32(vaddq_f32(a20, a21)); if (d2 > 0.0f) score += d2;
        float d3 = vaddvq_f32(vaddq_f32(a30, a31)); if (d3 > 0.0f) score += d3;
    }
    for (; ih < idx_nh; ih++) {
        const float *iqh = iq + (size_t)ih * idx_hd;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (int d = 0; d < idx_hd; d += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(iqh + d),     vld1q_f32(pk + d));
            a1 = vfmaq_f32(a1, vld1q_f32(iqh + d + 4), vld1q_f32(pk + d + 4));
        }
        float dot = vaddvq_f32(vaddq_f32(a0, a1));
        if (dot > 0.0f) score += dot;
    }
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
        const float *pk = c->k_pool + (size_t)b * idx_hd;
        if (b + 4 < b1) __builtin_prefetch(pk + (size_t)4 * idx_hd, 0, 1);
        c->scores[b] = q4_qsa_block_score(c->iq, pk, idx_nh, idx_hd, idx_scale);
    }
}

typedef struct {
    const TriPiQ4Layer *L;
    float              *iq_base;
    const float        *k_pool;
    int32_t            *sel_cells;
    int32_t            *sel_cnt;
    float              *h_vals_all;
    int32_t            *h_ids_all;
    int                 n, pos0, kpool, max_pools, max_sel, idx_nh, idx_hd, rope_dim;
    float               eps, idx_scale;
} Q4QsaSelectBatchCtx;

static void q4_qsa_select_batch_task(int tid, int nt, void *p) {
    Q4QsaSelectBatchCtx *c = (Q4QsaSelectBatchCtx *)p;
    const int kpool = c->kpool, max_pools = c->max_pools, max_sel = c->max_sel;
    const int idx_nh = c->idx_nh, idx_hd = c->idx_hd;
    float   *h_vals = c->h_vals_all + (size_t)tid * max_pools;
    int32_t *h_ids  = c->h_ids_all  + (size_t)tid * max_pools;
    for (int t = tid; t < c->n; t += nt) {
        const int p_pos = c->pos0 + t;
        const int n_vis = p_pos + 1;
        const int n_pool = n_vis / kpool;
        int32_t *out_c = c->sel_cells + (size_t)t * max_sel;
        if (n_pool <= max_pools) {
            for (int i = 0; i < n_vis; i++) out_c[i] = i;
            c->sel_cnt[t] = n_vis;
            continue;
        }
        float *iq = c->iq_base + (size_t)t * (idx_nh * idx_hd);
        for (int ih = 0; ih < idx_nh; ih++) {
            v2_rmsnorm(iq + ih * idx_hd, c->L->idx_q_norm, idx_hd, c->eps, iq + ih * idx_hd);
        }
        v2_rope_apply_partial(iq, idx_nh, idx_hd, c->rope_dim, p_pos, 1, Q4.rope_cos, Q4.rope_sin);
        int hsz = 0;
        for (int b = 0; b < n_pool; b++) {
            const float *pk = c->k_pool + (size_t)b * idx_hd;
            if (b + 4 < n_pool) __builtin_prefetch(pk + (size_t)4 * idx_hd, 0, 1);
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
    const TriPiQ4Layer *L, float *iq_base, const float *k_pool,
    int n, int pos0, int kpool, int max_pools, int max_sel,
    int32_t *sel_cells, int32_t *sel_cnt
) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int idx_nh = s->idx_nh, idx_hd = s->idx_hd;
    const float idx_scale = 1.0f / sqrtf((float)idx_hd);

    if (n >= 2 && P.nt > 1 && Q4.qsa_h_vals && Q4.qsa_h_ids && max_pools <= Q4.qsa_max_pools) {
        Q4QsaSelectBatchCtx bc = {
            L, iq_base, k_pool, sel_cells, sel_cnt, Q4.qsa_h_vals, Q4.qsa_h_ids,
            n, pos0, kpool, max_pools, max_sel, idx_nh, idx_hd, s->rope_dim, s->eps, idx_scale
        };
        v2_parallel(q4_qsa_select_batch_task, &bc);
        return;
    }

    const int use_scratch_h = (Q4.qsa_h_vals && Q4.qsa_h_ids && max_pools <= Q4.qsa_max_pools);
    float   *h_vals = use_scratch_h ? Q4.qsa_h_vals : (float   *)malloc((size_t)max_pools * sizeof(float));
    int32_t *h_ids  = use_scratch_h ? Q4.qsa_h_ids  : (int32_t *)malloc((size_t)max_pools * sizeof(int32_t));

    for (int t = 0; t < n; t++) {
        const int p = pos0 + t;
        const int n_vis = p + 1;
        const int n_pool = n_vis / kpool;
        int32_t *out_c = sel_cells + (size_t)t * max_sel;
        if (n_pool <= max_pools) {
            for (int i = 0; i < n_vis; i++) out_c[i] = i;
            sel_cnt[t] = n_vis;
            continue;
        }
        float *iq = iq_base + (size_t)t * (idx_nh * idx_hd);
        for (int ih = 0; ih < idx_nh; ih++) {
            v2_rmsnorm(iq + ih * idx_hd, L->idx_q_norm, idx_hd, s->eps, iq + ih * idx_hd);
        }
        v2_rope_apply_partial(iq, idx_nh, idx_hd, s->rope_dim, p, 1, Q4.rope_cos, Q4.rope_sin);

        int hsz = 0;
        if (n_pool >= 512 && P.nt > 1 && Q4.qsa_scores && n_pool <= Q4.qsa_scores_cap) {
            Q4QsaScoreCtx sc = { iq, k_pool, Q4.qsa_scores, n_pool, idx_nh, idx_hd, idx_scale };
            v2_parallel(q4_qsa_score_task, &sc);
            for (int b = 0; b < n_pool; b++) {
                float score = Q4.qsa_scores[b];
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
                const float *pk = k_pool + (size_t)b * idx_hd;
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
    const TriPiQ4Layer *L;
    int                 layer, n, pos0, NH, NKV, HD, rope_dim;
    float               eps;
} Q4QsaPrepCtx;

static void q4_qsa_prep_task(int tid, int nt, void *p) {
    Q4QsaPrepCtx *c = (Q4QsaPrepCtx *)p;
    const TriPiQ4Layer *L = c->L;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    for (int t = t0; t < t1; t++) {
        const float *qg = Q4.qg_buf + (size_t)t * (2 * q_dim);
        float *qt = Q4.q_buf     + (size_t)t * q_dim;
        float *gt = Q4.attn_gate + (size_t)t * q_dim;
        float *kt = Q4.k_buf     + (size_t)t * kv_dim;
        float *vt = Q4.v_buf     + (size_t)t * kv_dim;
        for (int h = 0; h < NH; h++) {
            memcpy(qt + (size_t)h * HD, qg + (size_t)h * (2 * HD),      (size_t)HD * sizeof(float));
            memcpy(gt + (size_t)h * HD, qg + (size_t)h * (2 * HD) + HD, (size_t)HD * sizeof(float));
            v2_rmsnorm(qt + (size_t)h * HD, L->q_norm, HD, c->eps, qt + (size_t)h * HD);
        }
        for (int h = 0; h < NKV; h++) {
            v2_rmsnorm(kt + (size_t)h * HD, L->k_norm, HD, c->eps, kt + (size_t)h * HD);
        }
        v2_rope_apply_partial(qt, NH,  HD, c->rope_dim, c->pos0 + t, 1, Q4.rope_cos, Q4.rope_sin);
        v2_rope_apply_partial(kt, NKV, HD, c->rope_dim, c->pos0 + t, 1, Q4.rope_cos, Q4.rope_sin);
        v2_kv_store_row(Q4.k_cache[c->layer], Q4.v_cache[c->layer], c->pos0 + t, kt, vt, NKV, HD, Q4.kv_type);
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
    const int i1 = ((nq * (tid + 1)) / nt) * 4;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int i = i0; i < i1; i += 4) {
        float32x4_t g = vld1q_f32(c->attn_gate + i);
        float32x4_t sig = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
        vst1q_f32(c->attn_buf + i, vmulq_f32(vld1q_f32(c->attn_buf + i), sig));
    }
}

static void q4_run_qsa_kv_only(int l, const TriPiQ4Layer *L, const float *h_in, int n, int pos0) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, NKV = s->NKV, HD = s->HD;
    const int kv_dim = NKV * HD;
    const int idx_hd = s->idx_hd, kpool = L->qsa_kpool;

    // 1. Update QSA indexer raw keys (in 64-row ring!) & completed 4-token pooled keys
    if (kpool > 0 && L->idx_k_w && Q4.idx_k_raw[l]) {
        v2_linear_batch(L->idx_k_w, L->t_idx_k, idx_hd, H, n, h_in, Q4.idx_k_buf, idx_hd);
        for (int t = 0; t < n; t++) {
            const int p = pos0 + t;
            memcpy(Q4.idx_k_raw[l] + (size_t)(p & Q4_IDX_RAW_MASK) * idx_hd, Q4.idx_k_buf + (size_t)t * idx_hd, (size_t)idx_hd * sizeof(float));
            if ((p + 1) % kpool == 0) {
                const int b = p / kpool;
                const int p0 = b * kpool;
                float mean_k[256] __attribute__((aligned(64)));
                memset(mean_k, 0, (size_t)idx_hd * sizeof(float));
                for (int m = 0; m < kpool; m++) {
                    const float *rm = Q4.idx_k_raw[l] + (size_t)((p0 + m) & Q4_IDX_RAW_MASK) * idx_hd;
                    for (int d = 0; d < idx_hd; d += 4) {
                        vst1q_f32(mean_k + d, vaddq_f32(vld1q_f32(mean_k + d), vld1q_f32(rm + d)));
                    }
                }
                const float inv_kp = 1.0f / (float)kpool;
                for (int d = 0; d < idx_hd; d++) mean_k[d] *= inv_kp;
                float *dst = Q4.idx_k_pool[l] + (size_t)b * idx_hd;
                v2_rmsnorm(mean_k, L->idx_k_norm, idx_hd, s->eps, dst);
                v2_rope_apply_partial(dst, 1, idx_hd, s->rope_dim, p0, 1, Q4.rope_cos, Q4.rope_sin);
            }
        }
    }

    // 2. K/V projections ONLY (skip Wq, attention, Wo, and 256E MoE FFN!)
    const uint8_t *wk = q4_use_pf(n, L->wk_pf, L->tk_pf) ? L->wk_pf : L->wk;
    const int      tk = q4_use_pf(n, L->wk_pf, L->tk_pf) ? L->tk_pf : L->tk;
    const uint8_t *wv = q4_use_pf(n, L->wv_pf, L->tv_pf) ? L->wv_pf : L->wv;
    const int      tv = q4_use_pf(n, L->wv_pf, L->tv_pf) ? L->tv_pf : L->tv;
    v2_linear_batch(wk, tk, kv_dim, H, n, h_in, Q4.k_buf, kv_dim);
    v2_linear_batch(wv, tv, kv_dim, H, n, h_in, Q4.v_buf, kv_dim);
    for (int t = 0; t < n; t++) {
        float *kt = Q4.k_buf + (size_t)t * kv_dim;
        float *vt = Q4.v_buf + (size_t)t * kv_dim;
        for (int h = 0; h < NKV; h++) {
            v2_rmsnorm(kt + (size_t)h * HD, L->k_norm, HD, s->eps, kt + (size_t)h * HD);
        }
        v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + t, 1, Q4.rope_cos, Q4.rope_sin);
        v2_kv_store_row(Q4.k_cache[l], Q4.v_cache[l], pos0 + t, kt, vt, NKV, HD, Q4.kv_type);
    }
}

static void q4_run_qsa_layer(int l, const TriPiQ4Layer *L, const float *h_in, int n, int pos0, float *out_y) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int idx_nh = s->idx_nh, idx_hd = s->idx_hd, kpool = L->qsa_kpool;

    // 1. Always update QSA indexer raw keys (in 64-row ring!) & newly completed 4-token pooled keys
    const int need_sparse = (kpool > 0 && L->idx_k_w && L->idx_q_w && (pos0 + n) > (s->idx_top_k + kpool - 1));
    if (kpool > 0 && L->idx_k_w && Q4.idx_k_raw[l]) {
        v2_linear_batch(L->idx_k_w, L->t_idx_k, idx_hd, H, n, h_in, Q4.idx_k_buf, idx_hd);
        for (int t = 0; t < n; t++) {
            const int p = pos0 + t;
            memcpy(Q4.idx_k_raw[l] + (size_t)(p & Q4_IDX_RAW_MASK) * idx_hd, Q4.idx_k_buf + (size_t)t * idx_hd, (size_t)idx_hd * sizeof(float));
            if ((p + 1) % kpool == 0) {
                const int b = p / kpool;
                const int p0 = b * kpool;
                float mean_k[256] __attribute__((aligned(64)));
                memset(mean_k, 0, (size_t)idx_hd * sizeof(float));
                for (int m = 0; m < kpool; m++) {
                    const float *rm = Q4.idx_k_raw[l] + (size_t)((p0 + m) & Q4_IDX_RAW_MASK) * idx_hd;
                    for (int d = 0; d < idx_hd; d += 4) {
                        vst1q_f32(mean_k + d, vaddq_f32(vld1q_f32(mean_k + d), vld1q_f32(rm + d)));
                    }
                }
                const float inv_kp = 1.0f / (float)kpool;
                for (int d = 0; d < idx_hd; d++) mean_k[d] *= inv_kp;
                float *dst = Q4.idx_k_pool[l] + (size_t)b * idx_hd;
                v2_rmsnorm(mean_k, L->idx_k_norm, idx_hd, s->eps, dst);
                // Rotate pooled block key to its FIRST member's position p0 = 4*b!
                v2_rope_apply_partial(dst, 1, idx_hd, s->rope_dim, p0, 1, Q4.rope_cos, Q4.rope_sin);
            }
        }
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

    v2_linear_batch(wq, tq, 2 * q_dim, H, n, h_in, Q4.qg_buf, 2 * q_dim);
    v2_linear_batch(wk, tk, kv_dim,    H, n, h_in, Q4.k_buf,  kv_dim);
    v2_linear_batch(wv, tv, kv_dim,    H, n, h_in, Q4.v_buf,  kv_dim);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_Q, h_in, H, n, Q4.qg_buf, 2 * q_dim);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_K, h_in, H, n, Q4.k_buf,  kv_dim);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_V, h_in, H, n, Q4.v_buf,  kv_dim);

    {
        Q4QsaPrepCtx pc = { L, l, n, pos0, NH, NKV, HD, s->rope_dim, s->eps };
        if (n >= 4 && P.nt > 1) v2_parallel(q4_qsa_prep_task, &pc);
        else q4_qsa_prep_task(0, 1, &pc);
    }

    // 3. Attention: fast exact dense path when visible <= top_k + kpool - 1 (pos < 2052),
    //    exact QSA sparse indexer selection when pos >= 2052!
    if (!need_sparse) {
        V2AttnCtx ac = {
            Q4.q_buf, Q4.k_cache[l], Q4.v_cache[l], Q4.attn_buf,
            NH, NKV, HD, n, pos0, 0, 1.0f / sqrtf((float)HD), 0, 0, 0, NULL, 0,
            Q4.kv_type, 0, 0
        };
        v2_run_attn(&ac);
    } else {
        v2_linear_batch(L->idx_q_w, L->t_idx_q, idx_nh * idx_hd, H, n, h_in, Q4.idx_q_buf, idx_nh * idx_hd);
        const int max_pools = s->idx_top_k / kpool; // 512
        const int max_sel   = s->idx_top_k + kpool; // 2052
        const int use_scratch_sel = (Q4.qsa_sel_cells && Q4.qsa_sel_cnt && n <= Q4.max_pf && max_sel <= Q4.qsa_max_sel);
        int32_t *sel_cells = use_scratch_sel ? Q4.qsa_sel_cells : (int32_t *)malloc((size_t)n * (size_t)max_sel * sizeof(int32_t));
        int32_t *sel_cnt   = use_scratch_sel ? Q4.qsa_sel_cnt   : (int32_t *)malloc((size_t)n * sizeof(int32_t));
        if (!sel_cells || !sel_cnt) {
            if (!use_scratch_sel) { free(sel_cells); free(sel_cnt); }
            Q4.last_io_error = -ENOMEM;
            return;
        }

        q4_qsa_select_cells(L, Q4.idx_q_buf, Q4.idx_k_pool[l], n, pos0, kpool, max_pools, max_sel, sel_cells, sel_cnt);

        Q4SparseAttnCtx sac = {
            Q4.q_buf, Q4.k_cache[l], Q4.v_cache[l], sel_cells, sel_cnt, Q4.attn_buf,
            NH, NKV, HD, n, max_sel, 1.0f / sqrtf((float)HD), Q4.kv_type
        };
        q4_run_sparse_attn(&sac);
        if (!use_scratch_sel) { free(sel_cells); free(sel_cnt); }
    }

    // 4. Parallel sigmoid output gate + Wo projection
    {
        Q4QsaOutGateCtx ogc = { Q4.attn_buf, Q4.attn_gate, n * q_dim };
        if (n >= 4 && P.nt > 1) v2_parallel(q4_qsa_outgate_task, &ogc);
        else q4_qsa_outgate_task(0, 1, &ogc);
    }
    v2_linear_batch(wo, to, H, q_dim, n, Q4.attn_buf, out_y, H);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_O, Q4.attn_buf, q_dim, n, out_y, H);
}

// ----------------------------------------------------------------------------
// 256E MoE Router (Parallel 8-Core GEMM + Softmax/TopK/WYN Eq. 4)
// ----------------------------------------------------------------------------
typedef struct {
    const float *logits_all;
    int32_t     *top_ids;
    float       *top_wts;
    int          n, NE, K_TRAIN, TOPK;
} Q4RoutePostCtx;

static void q4_route_post_task(int tid, int nt, void *p) {
    Q4RoutePostCtx *c = (Q4RoutePostCtx *)p;
    const int NE = c->NE, K_TRAIN = c->K_TRAIN, TOPK = c->TOPK;
    const int need_k = (Q4.wyn_mode == 1 && K_TRAIN > TOPK) ? K_TRAIN : TOPK;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    float probs[512];
    for (int t = t0; t < t1; t++) {
        const float *logits = c->logits_all + (size_t)t * NE;
        float mx = -1e30f;
        for (int e = 0; e < NE; e++) if (logits[e] > mx) mx = logits[e];
        float sm = 0.0f;
        for (int e = 0; e < NE; e++) { probs[e] = expf(logits[e] - mx); sm += probs[e]; }
        float inv = 1.0f / sm;
        for (int e = 0; e < NE; e++) probs[e] *= inv;

        int32_t idx_k[64];
        float   val_k[64];
        for (int k = 0; k < need_k; k++) { idx_k[k] = -1; val_k[k] = -1e30f; }
        for (int e = 0; e < NE; e++) {
            float v = probs[e];
            if (v > val_k[need_k - 1]) {
                int pos = need_k - 1;
                while (pos > 0 && v > val_k[pos - 1]) { val_k[pos] = val_k[pos - 1]; idx_k[pos] = idx_k[pos - 1]; pos--; }
                val_k[pos] = v; idx_k[pos] = e;
            }
        }
        float s_act = 0.0f;
        for (int k = 0; k < TOPK; k++) s_act += val_k[k];
        float mult = 1.0f / (s_act > 0.0f ? s_act : 1.0f);
        if (Q4.wyn_mode == 1 && TOPK != K_TRAIN) {
            float s_tr = 0.0f, sq_tr = 0.0f, sq_act = 0.0f;
            for (int k = 0; k < K_TRAIN; k++) { s_tr += val_k[k]; sq_tr += val_k[k] * val_k[k]; }
            for (int k = 0; k < TOPK; k++)    { sq_act += val_k[k] * val_k[k]; }
            float n_tr  = sq_tr  / (s_tr  * s_tr  + 1e-12f);
            float n_act = sq_act / (s_act * s_act + 1e-12f);
            float alpha = sqrtf(n_tr / (n_act + 1e-12f));
            mult *= alpha;
        } else if (Q4.wyn_mode == 2 && Q4.global_alpha > 0.0f) {
            mult *= Q4.global_alpha;
        }
        int32_t *ti = c->top_ids + (size_t)t * TOPK;
        float   *tw = c->top_wts + (size_t)t * TOPK;
        for (int k = 0; k < TOPK; k++) { ti[k] = idx_k[k]; tw[k] = val_k[k] * mult; }
    }
}

static void q4_route_tokens(const TriPiQ4Layer *L, const float *h_in, int n, int32_t *top_ids, float *top_wts) {
    const int H = Q4.spec.H, NE = Q4.spec.NE, K_TRAIN = Q4.spec.TOPK, TOPK = q4_active_topk();
    const int n_all = Q4.spec.nl + (Q4.spec.has_mtp ? 1 : 0);
    const int li = (int)(L - Q4.layers);
    const uint16_t *w_bf16 = (Q4.router_bf16 && li >= 0 && li < n_all) ? Q4.router_bf16[li] : NULL;
    // 8-core BFMMLA (372 GFLOPS!) / lossless 0.5x-BW BF16xF32 matvec when router weights are exact BF16!
    if (w_bf16) {
        v2_linear_batch((const uint8_t *)w_bf16, TRIPI_GGML_BF16, NE, H, n, h_in, Q4.router_logits, NE);
    } else {
        v2_linear_batch((const uint8_t *)L->router_w, TRIPI_GGML_F32, NE, H, n, h_in, Q4.router_logits, NE);
    }
    Q4RoutePostCtx rc = { Q4.router_logits, top_ids, top_wts, n, NE, K_TRAIN, TOPK };
    if (n >= 4 && P.nt > 1) v2_parallel(q4_route_post_task, &rc);
    else q4_route_post_task(0, 1, &rc);
}

static inline int q4_fmt_uses_q80(int fmt, int K) {
    return (fmt == TRIPI_GGML_IQ4_NL || fmt == TRIPI_GGML_Q8_0 ||
            fmt == TRIPI_GGML_Q5_0   || fmt == TRIPI_GGML_MXFP4 ||
            ((fmt == TRIPI_GGML_Q2_0 || fmt == TRIPI_GGML_Q4_0) && (K & 255) != 0));
}

static inline void q4_dot_4rows_dispatch(
    const uint8_t *w, int fmt, size_t rb, int K,
    const TriPiQ8KBlock *q8k, const TriPiQ80Block *q80, float out4[4]
) {
    const uint8_t *w0 = w, *w1 = w + rb, *w2 = w + 2 * rb, *w3 = w + 3 * rb;
    const int nb256 = K / 256, nb32 = K / 32;
    if (fmt == TRIPI_GGML_Q4_K)         tripi_dot_q4k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q5_K)    tripi_dot_q5k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q6_K)    tripi_dot_q6k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q2_K)    tripi_dot_q2k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ4_XS)  tripi_dot_iq4xs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ3_XXS) tripi_dot_iq3xxs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ3_S)   tripi_dot_iq3s_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ2_S)   tripi_dot_iq2s_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ2_XS)  tripi_dot_iq2xs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ2_XXS) tripi_dot_iq2xxs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ1_M)   tripi_dot_iq1m_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q2_0) {
        if ((K & 255) == 0) tripi_dot_q2_0_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
        else                tripi_dot_q2_0_q80_4rows(w0, w1, w2, w3, q80, K / 64, out4);
    }
    else if (fmt == TRIPI_GGML_Q4_0) {
        if ((K & 255) == 0) tripi_dot_q4_0_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
        else                tripi_dot_q4_0_q80_4rows(w0, w1, w2, w3, q80, nb32, out4);
    }
    else if (fmt == TRIPI_GGML_Q5_0)    tripi_dot_q5_0_q80_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else if (fmt == TRIPI_GGML_MXFP4)   tripi_dot_mxfp4_q80_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else if (fmt == TRIPI_GGML_IQ4_NL)  tripi_dot_iq4nl_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else if (fmt == TRIPI_GGML_Q8_0)    tripi_dot_q8_0_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else                                tripi_dot_q3k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
}

static inline void q4_gemm_m8_dispatch(
    const uint8_t *w_row, int fmt, int K,
    const TriPiQ8KBlock *x8, int stride_q8k,
    const TriPiQ80Block *x80, int stride_q80,
    int mc, float out8[8]
) {
    const int nb256 = K / 256, nb32 = K / 32;
    if (fmt == TRIPI_GGML_Q4_K)         tripi_gemm_q4k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_Q5_K)    tripi_gemm_q5k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_Q6_K)    tripi_gemm_q6k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_Q2_K)    tripi_gemm_q2k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ4_XS)  tripi_gemm_iq4xs_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ3_XXS) tripi_gemm_iq3xxs_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ3_S)   tripi_gemm_iq3s_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ2_S)   tripi_gemm_iq2s_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ2_XS)  tripi_gemm_iq2xs_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ2_XXS) tripi_gemm_iq2xxs_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_IQ1_M)   tripi_gemm_iq1m_m8(w_row, x8, stride_q8k, nb256, mc, out8);
    else if (fmt == TRIPI_GGML_Q2_0)    tripi_gemm_q2_0_q80_m8(w_row, x80, stride_q80, K / 64, mc, out8);
    else if (fmt == TRIPI_GGML_Q4_0)    tripi_gemm_q4_0_q80_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else if (fmt == TRIPI_GGML_Q5_0)    tripi_gemm_q5_0_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else if (fmt == TRIPI_GGML_MXFP4)   tripi_gemm_mxfp4_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else if (fmt == TRIPI_GGML_IQ4_NL)  tripi_gemm_iq4nl_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else if (fmt == TRIPI_GGML_Q8_0)    tripi_gemm_q8_0_m8(w_row, x80, stride_q80, nb32, mc, out8);
    else                                tripi_gemm_q3k_m8(w_row, x8, stride_q8k, nb256, mc, out8);
}

typedef struct {
    const TriPiQ4Layer    *L;
    const int32_t         *top_ids;
    const float           *top_wts;
    const TriPiExpertView *views;      // optional [n_exp] streamed views
    const int             *active_ks;  // optional compacted rank indices [n_active] when hit_filter == 3
    int                    n_active;
    int                    n_exp, phase, hit_filter; // hit_filter: 0=all, 1=hits only, 2=misses only, 3=active_ks
    float                 *mid_f32;
    TriPiQ8KBlock         *mid_q8k;
    TriPiQ80Block         *mid_q80;
    _Atomic int            next_job;
} Q4MoeM1Ctx;

static void q4_moe_m1_task(int tid, int nt, void *p) {
    Q4MoeM1Ctx *c = (Q4MoeM1Ctx *)p;
    const TriPiQ4Layer *L = c->L;
    const int H = Q4.spec.H, FF = Q4.spec.FF;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const int use_active = (c->hit_filter == 3 && c->active_ks != NULL);
    const int n_exps = use_active ? c->n_active : c->n_exp;
    const int target_chunks = (n_exps <= 1) ? 8 : ((n_exps == 2) ? 6 : 4);
    (void)nt;
    if (n_exps <= 0) return;

    if (c->phase == 0) {
        const int down_q80 = q4_fmt_uses_q80(L->tdown, FF);
        const int qblk = down_q80 ? 32 : 256;
        const int can_fuse = (FF >= qblk) && ((FF % qblk) == 0);
        int n_chunks = can_fuse ? ((FF / qblk < target_chunks) ? (FF / qblk) : target_chunks) : target_chunks;
        if (n_chunks < 1) n_chunks = 1;
        const int nq_ff = FF / 4, total = n_exps * n_chunks;
        const int nb_ff = FF / 256, nb32_ff = FF / 32;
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
                r1 = (nq_ff * (h + 1) / n_chunks) * 4;
            }
            const uint8_t *wg = c->views ? c->views[k].gate : (L->wgate_exps + (size_t)e * L->gate_stride);
            const uint8_t *wu = c->views ? c->views[k].up   : (L->wup_exps   + (size_t)e * L->up_stride);
            float *mid = c->mid_f32 + (size_t)k * FF;
            for (int r = r0; r < r1; r += 4) {
                float g4[4], u4[4];
                q4_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, A_BUF.q8k, A_BUF.q80[0], g4);
                q4_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, A_BUF.q8k, A_BUF.q80[0], u4);
                float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                float32x4_t sv = vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg))));
                vst1q_f32(mid + r, vmulq_f32(sv, vu));
            }
            if (can_fuse && r1 > r0) {
                if (down_q80) tripi_quant_row_q8_0(mid + r0, r1 - r0, c->mid_q80 + (size_t)k * nb32_ff + r0 / 32);
                else          tripi_quant_row_q8_k(mid + r0, r1 - r0, c->mid_q8k + (size_t)k * nb_ff   + r0 / 256);
            }
        }
    } else {
        // Deterministic disjoint per-expert reduction into Q4.thr_acc[k * H] (0 memset, 100% bit-exact at nt=8!)
        const int nq_h = H / 4;
        int n_chunks = (nq_h < target_chunks) ? nq_h : target_chunks;
        if (n_chunks < 1) n_chunks = 1;
        const int total = n_exps * n_chunks;
        (void)tid;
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
            int r0 = (nq_h * h / n_chunks) * 4, r1 = (nq_h * (h + 1) / n_chunks) * 4;
            const uint8_t *wd = c->views ? c->views[k].down : (L->wdown_exps + (size_t)e * L->down_stride);
            const int nb_ff = FF / 256, nb32_ff = FF / 32;
            const TriPiQ8KBlock *mq  = c->mid_q8k + (size_t)k * nb_ff;
            const TriPiQ80Block *mq0 = c->mid_q80 + (size_t)k * nb32_ff;
            float *dst = Q4.thr_acc + (size_t)k * H;
            for (int r = r0; r < r1; r += 4) {
                float d4[4];
                q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mq, mq0, d4);
                dst[r + 0] = wt * d4[0]; dst[r + 1] = wt * d4[1];
                dst[r + 2] = wt * d4[2]; dst[r + 3] = wt * d4[3];
            }
        }
    }
}

typedef struct {
    const float *h_in;
    int          n, H, need_q8k, need_q80;
} Q4MoePreqCtx;

static void q4_moe_preq_task(int tid, int nt, void *p) {
    Q4MoePreqCtx *c = (Q4MoePreqCtx *)p;
    const int nb_H = c->H / 256, nb32_H = c->H / 32;
    for (int t = tid; t < c->n; t += nt) {
        const float *xt = c->h_in + (size_t)t * c->H;
        if (c->need_q8k) tripi_quant_row_q8_k(xt, c->H, Q4.moe_x_q8k + (size_t)t * nb_H);
        if (c->need_q80) tripi_quant_row_q8_0(xt, c->H, Q4.moe_x_q80 + (size_t)t * nb32_H);
    }
}

typedef struct {
    const TriPiQ4Layer    *L;
    const int32_t         *exp_off;
    const int32_t         *exp_tok;
    const float           *exp_wt;
    const int32_t         *act_exps;
    const TriPiExpertView *views_by_e; // optional [512] streamed views indexed by expert id
    int                    n_act, exp_lo, exp_hi, n_tok;
    const float           *m_in;
    float                 *thr_out;
    float                 *slot_out;   // optional [total, H] deterministic rank-order reduction
    _Atomic int            next_e;
    int                    det_static; // 1 = deterministic LPT snake assignment across threads
} Q4MoeBatchCtx;

static inline void q4_usmmla_2rows_dispatch_m16(
    const uint8_t *w0, const uint8_t *w1, int fmt, int K, int mc,
    const int8_t *xq, const float *xs, const float *xm, float o0[16], float o1[16]
) {
    if (fmt == TRIPI_GGML_Q4_K) v2_q4k_usmmla_2rows_m16(w0, w1, K, mc, xq, xs, xm, o0, o1);
    else                        v2_q5k_usmmla_2rows_m16(w0, w1, K, mc, xq, xs, xm, o0, o1);
}

static void q4_moe_batch_task(int tid, int nt, void *p) {
    Q4MoeBatchCtx *c = (Q4MoeBatchCtx *)p;
    const TriPiQ4Layer *L = c->L;
    const int H = Q4.spec.H, FF = Q4.spec.FF;
    const int nb_H = H / 256, nb32_H = H / 32;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);
    const int gu_usmmla    = ((L->tgate == TRIPI_GGML_Q4_K || L->tgate == TRIPI_GGML_Q5_K) &&
                              (L->tup   == TRIPI_GGML_Q4_K || L->tup   == TRIPI_GGML_Q5_K) &&
                              (FF & 1) == 0);
    const int gu_iq_smmla  = (!gu_usmmla &&
                              tripi_fmt_has_iq_smmla(L->tgate) && tripi_fmt_has_iq_smmla(L->tup) &&
                              (FF & 1) == 0 && (H & 255) == 0);
    const int gu_iq4nl_m16 = (!gu_usmmla && !gu_iq_smmla && L->tgate == TRIPI_GGML_IQ4_NL && L->tup == TRIPI_GGML_IQ4_NL && (FF & 1) == 0);
    const int dn_usmmla    = ((L->tdown == TRIPI_GGML_Q4_K || L->tdown == TRIPI_GGML_Q5_K) && (H & 1) == 0);
    const int dn_iq_smmla  = (!dn_usmmla && tripi_fmt_has_iq_smmla(L->tdown) && (H & 1) == 0 && (FF & 255) == 0);
    const int dn_iq4nl_m16 = (!dn_usmmla && !dn_iq_smmla && L->tdown == TRIPI_GGML_IQ4_NL && (H & 1) == 0);
    const int need_q80_gu  = (!gu_usmmla && !gu_iq_smmla && (q4_fmt_uses_q80(L->tgate, H) || q4_fmt_uses_q80(L->tup, H) || L->tgate == TRIPI_GGML_Q2_0 || L->tup == TRIPI_GGML_Q2_0 || L->tgate == TRIPI_GGML_Q4_0 || L->tup == TRIPI_GGML_Q4_0));
    const int need_q8k_gu  = (!gu_usmmla && (gu_iq_smmla || !q4_fmt_uses_q80(L->tgate, H) || !q4_fmt_uses_q80(L->tup, H)));
    const int need_q80_dn  = (!dn_usmmla && !dn_iq_smmla && (q4_fmt_uses_q80(L->tdown, FF) || L->tdown == TRIPI_GGML_Q2_0 || L->tdown == TRIPI_GGML_Q4_0));
    const int step_m       = ((gu_iq_smmla || gu_usmmla || gu_iq4nl_m16) && (dn_iq_smmla || dn_usmmla || dn_iq4nl_m16)) ? 16 : 8;
    const int det          = (c->slot_out != NULL);
    float *my_out = det ? NULL : (c->thr_out + (size_t)tid * c->n_tok * H);
    if (!det) memset(my_out, 0, (size_t)c->n_tok * H * sizeof(float));

    const V2MoeBatchScratch *bs = &Q4.batch_scratch;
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
    const float32x4_t one = vdupq_n_f32(1.0f);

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
        const uint8_t *wg = c->views_by_e ? c->views_by_e[e].gate : (L->wgate_exps + (size_t)e * L->gate_stride);
        const uint8_t *wu = c->views_by_e ? c->views_by_e[e].up   : (L->wup_exps   + (size_t)e * L->up_stride);
        const uint8_t *wd = c->views_by_e ? c->views_by_e[e].down : (L->wdown_exps + (size_t)e * L->down_stride);

        for (int i0 = a; i0 < b; i0 += step_m) {
            int mc = (b - i0 < step_m) ? (b - i0) : step_m;
            if (mc == 1 && (FF & 3) == 0 && (H & 3) == 0) {
                // Ultra-fast 4-row dot path for single-token experts (dominates M=2..8 speculative verify!)
                int tok0 = c->exp_tok[i0];
                float wt0 = c->exp_wt[i0];
                const TriPiQ8KBlock *x8_0  = Q4.moe_x_q8k + (size_t)tok0 * nb_H;
                const TriPiQ80Block *x80_0 = Q4.moe_x_q80 + (size_t)tok0 * nb32_H;
                float *mt = mid8;
                for (int r = 0; r < FF; r += 4) {
                    float g4[4], u4[4];
                    q4_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, x8_0, x80_0, g4);
                    q4_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, x8_0, x80_0, u4);
                    float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                    vst1q_f32(mt + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                }
                if (need_q80_dn) tripi_quant_row_q8_0(mt, FF, m80);
                else             tripi_quant_row_q8_k(mt, FF, m8);
                float *dst = det ? (c->slot_out + (size_t)i0 * H) : (my_out + (size_t)tok0 * H);
                float32x4_t vw = vdupq_n_f32(wt0);
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, m8, m80, d4);
                    if (det) vst1q_f32(dst + r, vmulq_f32(vld1q_f32(d4), vw));
                    else     vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(d4), vw));
                }
                continue;
            }
            int32_t toks[16];
            float   wts[16];
            for (int t = 0; t < mc; t++) {
                toks[t] = c->exp_tok[i0 + t];
                wts[t]  = c->exp_wt[i0 + t];
                if (gu_usmmla)   memcpy(x_f32_16 + (size_t)t * H, c->m_in + (size_t)toks[t] * H, (size_t)H * sizeof(float));
                if (need_q8k_gu) memcpy(x8  + (size_t)t * x8_stride,  Q4.moe_x_q8k + (size_t)toks[t] * nb_H,   (size_t)nb_H   * sizeof(TriPiQ8KBlock));
                if (need_q80_gu) memcpy(x80 + (size_t)t * x80_stride, Q4.moe_x_q80 + (size_t)toks[t] * nb32_H, (size_t)nb32_H * sizeof(TriPiQ80Block));
            }
            if (gu_usmmla) {
                v2_quant_q4k_usmmla_acts(x_f32_16, mc, H, xq_h, xs_h, xm_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    q4_usmmla_2rows_dispatch_m16(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, L->tgate, H, mc, xq_h, xs_h, xm_h, g0, g1);
                    q4_usmmla_2rows_dispatch_m16(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, L->tup,   H, mc, xq_h, xs_h, xm_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * FF + r]     = g0[t]; gate_b[(size_t)t * FF + r + 1] = g1[t];
                        up_b[(size_t)t * FF + r]       = u0[t]; up_b[(size_t)t * FF + r + 1]   = u1[t];
                    }
                }
            } else if (gu_iq_smmla) {
                tripi_pack_q8k_smmla_m16(x8, x8_stride, nb_H, mc, xq_h, xs_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    tripi_iq_smmla_2rows_dispatch(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, L->tgate, nb_H, mc, xq_h, xs_h, g0, g1);
                    tripi_iq_smmla_2rows_dispatch(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, L->tup,   nb_H, mc, xq_h, xs_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * FF + r]     = g0[t]; gate_b[(size_t)t * FF + r + 1] = g1[t];
                        up_b[(size_t)t * FF + r]       = u0[t]; up_b[(size_t)t * FF + r + 1]   = u1[t];
                    }
                }
            } else if (gu_iq4nl_m16) {
                tripi_pack_q80_smmla_m8(x80, x80_stride, nb32_H, mc, xq_h, xs_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    tripi_iq4nl_smmla_2rows_m16(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, nb32_H, mc, xq_h, xs_h, g0, g1);
                    tripi_iq4nl_smmla_2rows_m16(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, nb32_H, mc, xq_h, xs_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * FF + r]     = g0[t]; gate_b[(size_t)t * FF + r + 1] = g1[t];
                        up_b[(size_t)t * FF + r]       = u0[t]; up_b[(size_t)t * FF + r + 1]   = u1[t];
                    }
                }
            } else {
                for (int r = 0; r < FF; r++) {
                    float g8[8], u8[8];
                    q4_gemm_m8_dispatch(wg + (size_t)r * rb_g, L->tgate, H, x8, x8_stride, x80, x80_stride, mc, g8);
                    q4_gemm_m8_dispatch(wu + (size_t)r * rb_u, L->tup,   H, x8, x8_stride, x80, x80_stride, mc, u8);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * FF + r] = g8[t];
                        up_b[(size_t)t * FF + r]   = u8[t];
                    }
                }
            }
            for (int t = 0; t < mc; t++) {
                const float *gt = gate_b + (size_t)t * FF, *ut = up_b + (size_t)t * FF;
                float *mt = mid8 + (size_t)t * FF;
                for (int r = 0; r < FF; r += 4) {
                    float32x4_t g = vld1q_f32(gt + r);
                    vst1q_f32(mt + r, vmulq_f32(vdivq_f32(g, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g)))), vld1q_f32(ut + r)));
                }
            }
            if (dn_usmmla && mc > 1) {
                v2_quant_q4k_usmmla_acts(mid8, mc, FF, xq_f, xs_f, xm_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    q4_usmmla_2rows_dispatch_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF, mc, xq_f, xs_f, xm_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        if (det) {
                            float *dst = c->slot_out + (size_t)(i0 + t) * H;
                            dst[r]     = wts[t] * d0[t];
                            dst[r + 1] = wts[t] * d1[t];
                        } else {
                            my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                            my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                        }
                    }
                }
            } else if (dn_iq_smmla) {
                for (int t = 0; t < mc; t++) tripi_quant_row_q8_k(mid8 + (size_t)t * FF, FF, m8 + (size_t)t * m8_stride);
                tripi_pack_q8k_smmla_m16(m8, m8_stride, FF / 256, mc, xq_f, xs_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    tripi_iq_smmla_2rows_dispatch(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF / 256, mc, xq_f, xs_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        if (det) {
                            float *dst = c->slot_out + (size_t)(i0 + t) * H;
                            dst[r]     = wts[t] * d0[t];
                            dst[r + 1] = wts[t] * d1[t];
                        } else {
                            my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                            my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                        }
                    }
                }
            } else if (dn_iq4nl_m16) {
                for (int t = 0; t < mc; t++) tripi_quant_row_q8_0(mid8 + (size_t)t * FF, FF, m80 + (size_t)t * m80_stride);
                tripi_pack_q80_smmla_m8(m80, m80_stride, FF / 32, mc, xq_f, xs_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    tripi_iq4nl_smmla_2rows_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, FF / 32, mc, xq_f, xs_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        if (det) {
                            float *dst = c->slot_out + (size_t)(i0 + t) * H;
                            dst[r]     = wts[t] * d0[t];
                            dst[r + 1] = wts[t] * d1[t];
                        } else {
                            my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                            my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                        }
                    }
                }
            } else {
                for (int t = 0; t < mc; t++) {
                    if (need_q80_dn) tripi_quant_row_q8_0(mid8 + (size_t)t * FF, FF, m80 + (size_t)t * m80_stride);
                    else             tripi_quant_row_q8_k(mid8 + (size_t)t * FF, FF, m8  + (size_t)t * m8_stride);
                }
                for (int r = 0; r < H; r++) {
                    float d8[8];
                    q4_gemm_m8_dispatch(wd + (size_t)r * rb_d, L->tdown, FF, m8, m8_stride, m80, m80_stride, mc, d8);
                    for (int t = 0; t < mc; t++) {
                        if (det) c->slot_out[(size_t)(i0 + t) * H + r] = wts[t] * d8[t];
                        else     my_out[(size_t)toks[t] * H + r]      += wts[t] * d8[t];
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
    const int i1 = ((nq * (tid + 1)) / nt) * 4;
    for (int i = i0; i < i1; i += 4) {
        float32x4_t acc = vld1q_f32(c->out_accum + i);
        for (int t = 0; t < c->n_thr; t++) {
            acc = vaddq_f32(acc, vld1q_f32(c->thr_out + (size_t)t * c->n_elems + i));
        }
        vst1q_f32(c->out_accum + i, acc);
    }
}

typedef struct {
    const TriPiQ4Layer    *L;
    const int32_t         *exp_tok;
    const float           *exp_wt;
    const int32_t         *act_e;
    const int32_t         *act_a;
    const int32_t         *act_mc;
    const int32_t         *act_mp_off;
    const TriPiExpertView *views_by_e; // optional [512] streamed views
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
    const TriPiQ4Layer *L = c->L;
    const int H = Q4.spec.H, FF = Q4.spec.FF;
    const int nb_H = H / 256, nb32_H = H / 32, nb_ff = FF / 256, nb32_ff = FF / 32;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);
    const float32x4_t one = vdupq_n_f32(1.0f);

    if (c->phase == 0) {
        // Fine-grained Gate + Up + SiLU across 4 row chunks per active expert (zero tail imbalance!)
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
            const uint8_t *wg = c->views_by_e ? c->views_by_e[e].gate : (L->wgate_exps + (size_t)e * L->gate_stride);
            const uint8_t *wu = c->views_by_e ? c->views_by_e[e].up   : (L->wup_exps   + (size_t)e * L->up_stride);
            if (mc == 1) {
                int tok0 = c->exp_tok[a];
                const TriPiQ8KBlock *x8_0  = Q4.moe_x_q8k + (size_t)tok0 * nb_H;
                const TriPiQ80Block *x80_0 = Q4.moe_x_q80 + (size_t)tok0 * nb32_H;
                float *mid = Q4.sm_mid_f32 + (size_t)a * FF;
                for (int r = r0; r < r1; r += 4) {
                    float g4[4], u4[4];
                    q4_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, x8_0, x80_0, g4);
                    q4_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, x8_0, x80_0, u4);
                    float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                    vst1q_f32(mid + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                }
            } else if (c->gu_usmmla) {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = Q4.sm_xq_h + (size_t)mp_off * 2 * H;
                const float  *xs = Q4.sm_xs_h + (size_t)mp_off * nb32_H * 4;
                const float  *xm = Q4.sm_xm_h + (size_t)mp_off * nb32_H * 4;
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
                        float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                        vst1q_f32(Q4.sm_mid_f32 + (size_t)(a + t) * FF + r,
                                  vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                    }
                }
            } else if (c->gu_iq_smmla) {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = Q4.sm_xq_h + (size_t)mp_off * 2 * H;
                const float  *xs = Q4.sm_xs_h + (size_t)mp_off * nb_H * 4;
                for (int r = r0; r < r1; r += 4) {
                    float ga0[16], ga1[16], gb0[16], gb1[16];
                    float ua0[16], ua1[16], ub0[16], ub1[16];
                    tripi_iq_smmla_2rows_dispatch(wg + (size_t)r * rb_g,       wg + (size_t)(r + 1) * rb_g, L->tgate, nb_H, mc, xq, xs, ga0, ga1);
                    tripi_iq_smmla_2rows_dispatch(wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, L->tgate, nb_H, mc, xq, xs, gb0, gb1);
                    tripi_iq_smmla_2rows_dispatch(wu + (size_t)r * rb_u,       wu + (size_t)(r + 1) * rb_u, L->tup,   nb_H, mc, xq, xs, ua0, ua1);
                    tripi_iq_smmla_2rows_dispatch(wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, L->tup,   nb_H, mc, xq, xs, ub0, ub1);
                    for (int t = 0; t < mc; t++) {
                        float g4[4] = { ga0[t], ga1[t], gb0[t], gb1[t] };
                        float u4[4] = { ua0[t], ua1[t], ub0[t], ub1[t] };
                        float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                        vst1q_f32(Q4.sm_mid_f32 + (size_t)(a + t) * FF + r,
                                  vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                    }
                }
            } else {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = Q4.sm_xq_h + (size_t)mp_off * 2 * H;
                const float  *xs = Q4.sm_xs_h + (size_t)mp_off * nb32_H * 4;
                for (int r = r0; r < r1; r += 4) {
                    float ga0[16], ga1[16], gb0[16], gb1[16];
                    float ua0[16], ua1[16], ub0[16], ub1[16];
                    tripi_iq4nl_smmla_2rows_m16(wg + (size_t)r * rb_g,       wg + (size_t)(r + 1) * rb_g, nb32_H, mc, xq, xs, ga0, ga1);
                    tripi_iq4nl_smmla_2rows_m16(wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, nb32_H, mc, xq, xs, gb0, gb1);
                    tripi_iq4nl_smmla_2rows_m16(wu + (size_t)r * rb_u,       wu + (size_t)(r + 1) * rb_u, nb32_H, mc, xq, xs, ua0, ua1);
                    tripi_iq4nl_smmla_2rows_m16(wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, nb32_H, mc, xq, xs, ub0, ub1);
                    for (int t = 0; t < mc; t++) {
                        float g4[4] = { ga0[t], ga1[t], gb0[t], gb1[t] };
                        float u4[4] = { ua0[t], ua1[t], ub0[t], ub1[t] };
                        float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                        vst1q_f32(Q4.sm_mid_f32 + (size_t)(a + t) * FF + r,
                                  vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                    }
                }
            }
        }
    } else if (c->phase == 1) {
        // Parallel Mid-Quantization + SMMLA/USMMLA Down-Activation Packing across all 8 cores!
        const int n_work = c->fused_single ? c->n_multi : c->n_act;
        for (int ae = tid; ae < n_work; ae += nt) {
            int a = c->act_a[ae], mc = c->act_mc[ae];
            if (mc == 1) {
                if (c->need_q80_dn) tripi_quant_row_q8_0(Q4.sm_mid_f32 + (size_t)a * FF, FF, Q4.sm_mid_q80 + (size_t)a * nb32_ff);
                else                tripi_quant_row_q8_k(Q4.sm_mid_f32 + (size_t)a * FF, FF, Q4.sm_mid_q8k + (size_t)a * nb_ff);
            } else {
                int mp_off = c->act_mp_off[ae];
                if (c->dn_usmmla) {
                    v2_quant_q4k_usmmla_acts(
                        Q4.sm_mid_f32 + (size_t)a * FF, mc, FF,
                        Q4.sm_xq_f + (size_t)mp_off * 2 * FF,
                        Q4.sm_xs_f + (size_t)mp_off * nb32_ff * 4,
                        Q4.sm_xm_f + (size_t)mp_off * nb32_ff * 4
                    );
                } else if (c->dn_iq_smmla) {
                    for (int t = 0; t < mc; t++) {
                        tripi_quant_row_q8_k(Q4.sm_mid_f32 + (size_t)(a + t) * FF, FF, Q4.sm_mid_q8k + (size_t)(a + t) * nb_ff);
                    }
                    tripi_pack_q8k_smmla_m16(
                        Q4.sm_mid_q8k + (size_t)a * nb_ff, nb_ff, nb_ff, mc,
                        Q4.sm_xq_f + (size_t)mp_off * 2 * FF,
                        Q4.sm_xs_f + (size_t)mp_off * nb_ff * 4
                    );
                } else {
                    for (int t = 0; t < mc; t++) {
                        tripi_quant_row_q8_0(Q4.sm_mid_f32 + (size_t)(a + t) * FF, FF, Q4.sm_mid_q80 + (size_t)(a + t) * nb32_ff);
                    }
                    tripi_pack_q80_smmla_m8(
                        Q4.sm_mid_q80 + (size_t)a * nb32_ff, nb32_ff, nb32_ff, mc,
                        Q4.sm_xq_f + (size_t)mp_off * 2 * FF,
                        Q4.sm_xs_f + (size_t)mp_off * nb32_ff * 4
                    );
                }
            }
        }
    } else {
        // Fine-grained Down Projection for multi-token experts + fused L1-resident singletons!
        const int n_chunks = 4;
        const int nq_h = H / 4;
        const int multi_jobs = c->fused_single ? (c->n_multi * n_chunks) : (c->n_act * n_chunks);
        const int total_jobs = c->fused_single ? (multi_jobs + (c->n_act - c->n_multi)) : multi_jobs;
        const int det = c->det_reduce;
        float *my_out = det ? NULL : (c->thr_out + (size_t)tid * c->n_tok * H);
        if (!det) memset(my_out, 0, (size_t)c->n_tok * H * sizeof(float));
        const V2MoeBatchScratch *bs = &Q4.batch_scratch;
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
                const uint8_t *wg = c->views_by_e ? c->views_by_e[e].gate : (L->wgate_exps + (size_t)e * L->gate_stride);
                const uint8_t *wu = c->views_by_e ? c->views_by_e[e].up   : (L->wup_exps   + (size_t)e * L->up_stride);
                const uint8_t *wd = c->views_by_e ? c->views_by_e[e].down : (L->wdown_exps + (size_t)e * L->down_stride);
                const TriPiQ8KBlock *x8_0  = Q4.moe_x_q8k + (size_t)tok0 * nb_H;
                const TriPiQ80Block *x80_0 = Q4.moe_x_q80 + (size_t)tok0 * nb32_H;
                for (int r = 0; r < FF; r += 4) {
                    float g4[4], u4[4];
                    q4_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, x8_0, x80_0, g4);
                    q4_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, x8_0, x80_0, u4);
                    float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                    vst1q_f32(mid_s + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                }
                if (c->need_q80_dn) tripi_quant_row_q8_0(mid_s, FF, mq0_s);
                else                tripi_quant_row_q8_k(mid_s, FF, mq_s);
                float *dst = det ? (c->slot_out + (size_t)a * H) : (my_out + (size_t)tok0 * H);
                float32x4_t vw = vdupq_n_f32(wt0);
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mq_s, mq0_s, d4);
                    if (det) vst1q_f32(dst + r, vmulq_f32(vld1q_f32(d4), vw));
                    else     vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(d4), vw));
                }
                continue;
            }
            int ae = job / n_chunks, ch = job % n_chunks;
            int e  = c->act_e[ae], a = c->act_a[ae], mc = c->act_mc[ae];
            int r0 = (nq_h * ch / n_chunks) * 4, r1 = (nq_h * (ch + 1) / n_chunks) * 4;
            const uint8_t *wd = c->views_by_e ? c->views_by_e[e].down : (L->wdown_exps + (size_t)e * L->down_stride);
            if (mc == 1) {
                int tok0 = c->exp_tok[a];
                float wt0 = c->exp_wt[a];
                const TriPiQ8KBlock *mq  = Q4.sm_mid_q8k + (size_t)a * nb_ff;
                const TriPiQ80Block *mq0 = Q4.sm_mid_q80 + (size_t)a * nb32_ff;
                float *dst = det ? (c->slot_out + (size_t)a * H) : (my_out + (size_t)tok0 * H);
                float32x4_t vw = vdupq_n_f32(wt0);
                for (int r = r0; r < r1; r += 4) {
                    float d4[4];
                    q4_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mq, mq0, d4);
                    if (det) vst1q_f32(dst + r, vmulq_f32(vld1q_f32(d4), vw));
                    else     vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(d4), vw));
                }
            } else {
                int mp_off = c->act_mp_off[ae];
                const int32_t *toks = c->exp_tok + a;
                const float   *wts  = c->exp_wt  + a;
                const int8_t  *xq   = Q4.sm_xq_f + (size_t)mp_off * 2 * FF;
                if (c->dn_usmmla) {
                    const float *xs = Q4.sm_xs_f + (size_t)mp_off * nb32_ff * 4;
                    const float *xm = Q4.sm_xm_f + (size_t)mp_off * nb32_ff * 4;
                    for (int r = r0; r < r1; r += 2) {
                        float d0[16], d1[16];
                        q4_usmmla_2rows_dispatch_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF, mc, xq, xs, xm, d0, d1);
                        if (det) {
                            for (int t = 0; t < mc; t++) {
                                float *dst = c->slot_out + (size_t)(a + t) * H;
                                dst[r]     = wts[t] * d0[t];
                                dst[r + 1] = wts[t] * d1[t];
                            }
                        } else {
                            for (int t = 0; t < mc; t++) {
                                my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                                my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                            }
                        }
                    }
                } else if (c->dn_iq_smmla) {
                    const float *xs = Q4.sm_xs_f + (size_t)mp_off * nb_ff * 4;
                    for (int r = r0; r < r1; r += 2) {
                        float d0[16], d1[16];
                        tripi_iq_smmla_2rows_dispatch(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, nb_ff, mc, xq, xs, d0, d1);
                        if (det) {
                            for (int t = 0; t < mc; t++) {
                                float *dst = c->slot_out + (size_t)(a + t) * H;
                                dst[r]     = wts[t] * d0[t];
                                dst[r + 1] = wts[t] * d1[t];
                            }
                        } else {
                            for (int t = 0; t < mc; t++) {
                                my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                                my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                            }
                        }
                    }
                } else {
                    const float *xs = Q4.sm_xs_f + (size_t)mp_off * nb32_ff * 4;
                    for (int r = r0; r < r1; r += 2) {
                        float d0[16], d1[16];
                        tripi_iq4nl_smmla_2rows_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, nb32_ff, mc, xq, xs, d0, d1);
                        if (det) {
                            for (int t = 0; t < mc; t++) {
                                float *dst = c->slot_out + (size_t)(a + t) * H;
                                dst[r]     = wts[t] * d0[t];
                                dst[r + 1] = wts[t] * d1[t];
                            }
                        } else {
                            for (int t = 0; t < mc; t++) {
                                my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                                my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                            }
                        }
                    }
                }
            }
        }
    }
}

static void q4_compute_shared_expert(const TriPiQ4Layer *L, const float *h_in, int n);
static void q4_accum_shared_expert(const TriPiQ4Layer *L, const float *h_in, int n, float *out_accum);
static void q4_add_shared_expert(const TriPiQ4Layer *L, const float *h_in, int n, float *out_accum);

static void q4_run_moe_experts_ex(
    const TriPiQ4Layer *L, const float *h_in, int n,
    const int32_t *top_ids, const float *top_wts,
    int exp_lo, int exp_hi, float *out_accum, int overlap_shexp
) {
    const int H = Q4.spec.H, NE = Q4.spec.NE, FF = Q4.spec.FF, TOPK = q4_active_topk();
    const int li = (int)(L - Q4.layers);
    const int use_stream = (Q4.stream_store != NULL && li >= 0 && li < Q4.spec.nl);

    if (n == 1 && exp_lo == 0 && exp_hi == NE && TOPK <= Q4_SM_MAX_SLOTS) {
        const int nb_ff = FF / 256, nb32_ff = FF / 32;
        const int gu_need_q80 = (q4_fmt_uses_q80(L->tgate, H) || q4_fmt_uses_q80(L->tup, H));
        const int gu_need_q8k = (!q4_fmt_uses_q80(L->tgate, H) || !q4_fmt_uses_q80(L->tup, H));

        TriPiExpertView views[32];
        int n_hits = TOPK;
        if (use_stream) {
            (void)tripi_stream_expire_prefetch(Q4.stream_store, li, top_ids, TOPK);
            int brc = tripi_stream_begin_batch(Q4.stream_store, li, top_ids, TOPK, 0, views, &n_hits);
            if (brc != 0) {
                Q4.last_io_error = brc;
                return;
            }
        }

        // Overlap shared expert GEMMs (pinned in RAM -> Q4.o_buf) with in-flight NVMe expert reads!
        // Accumulate into out_accum AFTER routed experts so FP32 order is 100% bit-exact to resident mode.
        int shexp_computed = 0;
        if (overlap_shexp && use_stream && n_hits < TOPK) {
            q4_compute_shared_expert(L, h_in, 1);
            shexp_computed = 1;
            overlap_shexp = 0;
        }

        // Quantize h_in AFTER q4_compute_shared_expert (which uses v2_linear_batch -> A_BUF)!
        if (gu_need_q80) tripi_quant_row_q8_0(h_in, H, A_BUF.q80[0]);
        if (gu_need_q8k) tripi_quant_row_q8_k(h_in, H, A_BUF.q8k);

        Q4MoeM1Ctx mc;
        mc.L = L; mc.top_ids = top_ids; mc.top_wts = top_wts;
        mc.views = use_stream ? views : NULL;
        mc.active_ks = NULL;
        mc.n_active = 0;
        mc.n_exp = TOPK;
        mc.mid_f32 = Q4.sm_mid_f32; mc.mid_q8k = Q4.sm_mid_q8k; mc.mid_q80 = Q4.sm_mid_q80;

        const int down_q80 = q4_fmt_uses_q80(L->tdown, FF);
        const int qblk = down_q80 ? 32 : 256;
        const int can_fuse = (FF >= qblk) && ((FF % qblk) == 0);

        if (use_stream && n_hits < TOPK) {
            uint8_t consumed[32] = {0};
            int n_done = 0;
            if (n_hits > 0) {
                // Compute cache-hit routed experts FIRST (compacted, zero skipped jobs) while misses DMA!
                int hit_ks[32];
                int nh = 0;
                for (int k = 0; k < TOPK; k++) {
                    if (views[k].was_hit) hit_ks[nh++] = k;
                }
                mc.active_ks = hit_ks;
                mc.n_active  = nh;
                mc.hit_filter = 3;
                mc.phase = 0; atomic_store(&mc.next_job, 0);
                v2_parallel(q4_moe_m1_task, &mc);
                if (!can_fuse) {
                    for (int j = 0; j < nh; j++) {
                        int k = hit_ks[j];
                        if (down_q80) tripi_quant_row_q8_0(Q4.sm_mid_f32 + (size_t)k * FF, FF, Q4.sm_mid_q80 + (size_t)k * nb32_ff);
                        else          tripi_quant_row_q8_k(Q4.sm_mid_f32 + (size_t)k * FF, FF, Q4.sm_mid_q8k + (size_t)k * nb_ff);
                    }
                }
                mc.phase = 1; atomic_store(&mc.next_job, 0);
                v2_parallel(q4_moe_m1_task, &mc);
                for (int j = 0; j < nh; j++) {
                    consumed[hit_ks[j]] = 1;
                    n_done++;
                }
            }
            // Batched completion-driven execution: drain ALL currently ready missed experts in ONE wave!
            while (n_done < TOPK) {
                uint8_t rmask[32] = {0};
                int n_ready = 0;
                int wrc = tripi_stream_wait_ready(Q4.stream_store, views, consumed, TOPK, rmask, &n_ready);
                if (wrc < 0) {
                    Q4.last_io_error = wrc;
                    (void)tripi_stream_wait_batch(Q4.stream_store, views, TOPK);
                    tripi_stream_release_batch(Q4.stream_store, views, TOPK);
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
                v2_parallel(q4_moe_m1_task, &mc);
                if (!can_fuse) {
                    for (int j = 0; j < nw; j++) {
                        int k = wave_ks[j];
                        if (down_q80) tripi_quant_row_q8_0(Q4.sm_mid_f32 + (size_t)k * FF, FF, Q4.sm_mid_q80 + (size_t)k * nb32_ff);
                        else          tripi_quant_row_q8_k(Q4.sm_mid_f32 + (size_t)k * FF, FF, Q4.sm_mid_q8k + (size_t)k * nb_ff);
                    }
                }
                mc.phase = 1; atomic_store(&mc.next_job, 0);
                v2_parallel(q4_moe_m1_task, &mc);
                for (int j = 0; j < nw; j++) {
                    consumed[wave_ks[j]] = 1;
                    n_done++;
                }
            }
        } else {
            if (use_stream) {
                int wrc = tripi_stream_wait_batch(Q4.stream_store, views, TOPK);
                if (wrc != 0) {
                    Q4.last_io_error = wrc;
                    tripi_stream_release_batch(Q4.stream_store, views, TOPK);
                    return;
                }
            }
            mc.hit_filter = 0;
            mc.phase = 0; atomic_store(&mc.next_job, 0);
            v2_parallel(q4_moe_m1_task, &mc);
            if (!can_fuse) {
                for (int k = 0; k < TOPK; k++) {
                    if (down_q80) tripi_quant_row_q8_0(Q4.sm_mid_f32 + (size_t)k * FF, FF, Q4.sm_mid_q80 + (size_t)k * nb32_ff);
                    else          tripi_quant_row_q8_k(Q4.sm_mid_f32 + (size_t)k * FF, FF, Q4.sm_mid_q8k + (size_t)k * nb_ff);
                }
            }
            mc.phase = 1; atomic_store(&mc.next_job, 0);
            v2_parallel(q4_moe_m1_task, &mc);
        }

        if (use_stream) tripi_stream_release_batch(Q4.stream_store, views, TOPK);

        // Strict deterministic router-rank reduction (identical to resident execution!)
        for (int k = 0; k < TOPK; k++) {
            const float *src = Q4.thr_acc + (size_t)k * H;
            for (int i = 0; i < H; i += 4) vst1q_f32(out_accum + i, vaddq_f32(vld1q_f32(out_accum + i), vld1q_f32(src + i)));
        }
        if (shexp_computed)     q4_accum_shared_expert(L, h_in, 1, out_accum);
        else if (overlap_shexp) q4_add_shared_expert(L, h_in, 1, out_accum);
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
        if (overlap_shexp) q4_add_shared_expert(L, h_in, n, out_accum);
        return;
    }

    // Pre-quantize input activations ONCE in parallel (eliminates 8x redundant per-expert quant!)
    {
        const int need_q80_gu = (q4_fmt_uses_q80(L->tgate, H) || q4_fmt_uses_q80(L->tup, H) || L->tgate == TRIPI_GGML_Q2_0 || L->tup == TRIPI_GGML_Q2_0 || L->tgate == TRIPI_GGML_Q4_0 || L->tup == TRIPI_GGML_Q4_0);
        const int need_q8k_gu = (!q4_fmt_uses_q80(L->tgate, H) || !q4_fmt_uses_q80(L->tup, H));
        Q4MoePreqCtx pq = { h_in, n, H, need_q8k_gu, need_q80_gu };
        if (n >= 4 && P.nt > 1) v2_parallel(q4_moe_preq_task, &pq);
        else q4_moe_preq_task(0, 1, &pq);
    }

    int32_t *exp_tok = Q4.moe_exp_tok;
    float   *exp_wt  = Q4.moe_exp_wt;
    int32_t rank_to_slot[128 * 32];
    const int track_r2s = (n <= 128 && TOPK <= 32);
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
    float *thr_out = Q4.moe_thr_out;
    if (v2_moe_batch_scratch_ensure(&Q4.batch_scratch, H, FF) != 0) {
        Q4.last_io_error = -ENOMEM;
        return;
    }

    // Fine-grained small-M (2..32) MoE scheduler (also supports streaming with exact rank-order reduction!)
    {
        const int gu_usmmla      = ((L->tgate == TRIPI_GGML_Q4_K || L->tgate == TRIPI_GGML_Q5_K) &&
                                    (L->tup   == TRIPI_GGML_Q4_K || L->tup   == TRIPI_GGML_Q5_K) &&
                                    (FF & 3) == 0);
        const int gu_iq_smmla    = (!gu_usmmla &&
                                    tripi_fmt_has_iq_smmla(L->tgate) && tripi_fmt_has_iq_smmla(L->tup) &&
                                    (FF & 3) == 0 && (H & 255) == 0);
        const int gu_iq4nl_smmla = (!gu_usmmla && !gu_iq_smmla && L->tgate == TRIPI_GGML_IQ4_NL && L->tup == TRIPI_GGML_IQ4_NL && (FF & 3) == 0);
        const int dn_usmmla      = ((L->tdown == TRIPI_GGML_Q4_K || L->tdown == TRIPI_GGML_Q5_K) && (H & 3) == 0);
        const int dn_iq_smmla    = (!dn_usmmla && tripi_fmt_has_iq_smmla(L->tdown) && (H & 3) == 0 && (FF & 255) == 0);
        const int dn_iq4nl_smmla = (!dn_usmmla && !dn_iq_smmla && L->tdown == TRIPI_GGML_IQ4_NL && (H & 3) == 0);
        const int sm_mc_cap      = 16;
        if (n >= 2 && n <= 128 && total <= Q4_SM_MAX_SLOTS && (gu_usmmla || gu_iq_smmla || gu_iq4nl_smmla) && (dn_usmmla || dn_iq_smmla || dn_iq4nl_smmla)) {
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
                tripi_stream_get_stats(Q4.stream_store, &st_info);
                /* Match general Qwen4 streaming path: wide prefill batches (n >= 16) must bypass
                 * the decode arena into the staging ring when stream_prefill_bypass is enabled. */
                sm_bypass = (n >= 16) ? Q4.stream_prefill_bypass : 0;
                int sm_cap = sm_bypass ? st_info.staging_slots : st_info.arena_slots;
                can_sm_stream = (st_info.active_backend == TRIPI_STREAM_IO_MMAP_MADVISE ||
                                 (sm_cap > 4 && n_act <= sm_cap - 4));
            }
            if (can_sm_stream && n_act > 0 && mp_sum <= Q4_SM_MAX_PAIRS && max_mc <= sm_mc_cap) {
                TriPiExpertView sm_views[512];
                TriPiExpertView views_by_e[512];
                int shexp_computed = 0;
                if (use_stream) {
                    int brc = tripi_stream_begin_batch(Q4.stream_store, li, act_e, n_act, sm_bypass, sm_views, NULL);
                    if (brc != 0) { Q4.last_io_error = brc; return; }
                    if (overlap_shexp) {
                        q4_compute_shared_expert(L, h_in, n);
                        shexp_computed = 1;
                        overlap_shexp = 0;
                    }
                }
                const int nb_H = H / 256, nb32_H = H / 32;
                if (n_multi > 0) {
                    const V2MoeBatchScratch *bs = &Q4.batch_scratch;
                    uint8_t *tbase0 = (uint8_t *)bs->slab;
                    if (gu_usmmla) {
                        float *xf = (float *)(tbase0 + bs->off_x_f32);
                        for (int ae = 0; ae < n_multi; ae++) {
                            int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                            for (int t = 0; t < mc; t++) {
                                memcpy(xf + (size_t)t * H, h_in + (size_t)exp_tok[a + t] * H, (size_t)H * sizeof(float));
                            }
                            v2_quant_q4k_usmmla_acts(
                                xf, mc, H,
                                Q4.sm_xq_h + (size_t)mp_off * 2 * H,
                                Q4.sm_xs_h + (size_t)mp_off * nb32_H * 4,
                                Q4.sm_xm_h + (size_t)mp_off * nb32_H * 4
                            );
                        }
                    } else if (gu_iq_smmla) {
                        TriPiQ8KBlock *lx8 = (TriPiQ8KBlock *)(tbase0 + bs->off_x8);
                        const int x8_st = bs->x8_stride;
                        for (int ae = 0; ae < n_multi; ae++) {
                            int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                            for (int t = 0; t < mc; t++) {
                                memcpy(lx8 + (size_t)t * x8_st, Q4.moe_x_q8k + (size_t)exp_tok[a + t] * nb_H, (size_t)nb_H * sizeof(TriPiQ8KBlock));
                            }
                            tripi_pack_q8k_smmla_m16(lx8, x8_st, nb_H, mc, Q4.sm_xq_h + (size_t)mp_off * 2 * H, Q4.sm_xs_h + (size_t)mp_off * nb_H * 4);
                        }
                    } else {
                        TriPiQ80Block *lx80 = (TriPiQ80Block *)(tbase0 + bs->off_x80);
                        const int x80_st = bs->x80_stride;
                        for (int ae = 0; ae < n_multi; ae++) {
                            int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                            for (int t = 0; t < mc; t++) {
                                memcpy(lx80 + (size_t)t * x80_st, Q4.moe_x_q80 + (size_t)exp_tok[a + t] * nb32_H, (size_t)nb32_H * sizeof(TriPiQ80Block));
                            }
                            tripi_pack_q80_smmla_m8(lx80, x80_st, nb32_H, mc, Q4.sm_xq_h + (size_t)mp_off * 2 * H, Q4.sm_xs_h + (size_t)mp_off * nb32_H * 4);
                        }
                    }
                }
                if (use_stream) {
                    int wrc = tripi_stream_wait_batch(Q4.stream_store, sm_views, n_act);
                    if (wrc != 0) {
                        Q4.last_io_error = wrc;
                        tripi_stream_release_batch(Q4.stream_store, sm_views, n_act);
                        return;
                    }
                    for (int i = 0; i < n_act; i++) views_by_e[act_e[i]] = sm_views[i];
                }
                const int allow_fs = v2_sm_fused_single_enabled();
                const int fused_single = (allow_fs && (n_act - n_multi) >= v2_pool_active_nt());
                Q4MoeSmCtx sc;
                sc.L = L; sc.exp_tok = exp_tok; sc.exp_wt = exp_wt;
                sc.act_e = act_e; sc.act_a = act_a; sc.act_mc = act_mc; sc.act_mp_off = act_mp_off;
                sc.views_by_e = use_stream ? views_by_e : NULL;
                sc.n_act = n_act; sc.n_multi = n_multi; sc.n_tok = n;
                sc.gu_usmmla = gu_usmmla; sc.gu_iq_smmla = gu_iq_smmla; sc.gu_iq4nl_smmla = gu_iq4nl_smmla;
                sc.dn_usmmla = dn_usmmla; sc.dn_iq_smmla = dn_iq_smmla; sc.dn_iq4nl_smmla = dn_iq4nl_smmla;
                sc.need_q80_dn = q4_fmt_uses_q80(L->tdown, FF);
                sc.fused_single = fused_single;
                const int use_det = (v2_sm_det_reduce_enabled() && track_r2s && Q4.thr_acc != NULL);
                sc.det_reduce = use_det;
                sc.thr_out = thr_out;
                sc.slot_out = Q4.thr_acc;
                if (!fused_single || n_multi > 0) {
                    sc.phase = 0; atomic_store(&sc.next_job, 0);
                    v2_parallel(q4_moe_sm_task, &sc);
                    sc.phase = 1;
                    v2_parallel(q4_moe_sm_task, &sc);
                }
                sc.phase = 2; atomic_store(&sc.next_job, 0);
                int nt_sm = v2_parallel_nt(q4_moe_sm_task, &sc);
                if (use_stream) tripi_stream_release_batch(Q4.stream_store, sm_views, n_act);
                if (use_det) {
                    V2MoeSlotReduceCtx rc = { Q4.thr_acc, rank_to_slot, out_accum, n, H, TOPK };
                    if (n * H >= 2048 && nt_sm > 1) v2_parallel(v2_moe_slot_reduce_task, &rc);
                    else v2_moe_slot_reduce_task(0, 1, &rc);
                } else {
                    for (int tid = 0; tid < nt_sm; tid++) {
                        const float *src = thr_out + (size_t)tid * n * H;
                        for (int i = 0; i < n * H; i += 4) vst1q_f32(out_accum + i, vaddq_f32(vld1q_f32(out_accum + i), vld1q_f32(src + i)));
                    }
                }
                if (shexp_computed)     q4_accum_shared_expert(L, h_in, n, out_accum);
                else if (overlap_shexp) q4_add_shared_expert(L, h_in, n, out_accum);
                return;
            }
        }
    }

    // Route-count-aware LPT expert scheduling (or LBA-ordered double-buffered waves when streaming!)
    int32_t act_exps[512];
    int n_act = 0;
    for (int e = exp_lo; e < exp_hi; e++) {
        if (exp_off[e + 1] > exp_off[e]) act_exps[n_act++] = e;
    }

    const int batch_det = (v2_sm_det_reduce_enabled() && track_r2s && total <= Q4_SM_MAX_SLOTS && Q4.thr_acc != NULL);

    if (use_stream) {
        // Double-buffered wave streaming: keep wave w+1 DMAing on A520 while 8x A720 computes wave w!
        TriPiStreamStats st_info;
        tripi_stream_get_stats(Q4.stream_store, &st_info);
        int bypass = (n >= 16) ? Q4.stream_prefill_bypass : 0;
        int cap = bypass ? st_info.staging_slots : st_info.arena_slots;
        int wave_w = (cap >= 4) ? (cap / 2) : 1;
        if (st_info.active_backend == TRIPI_STREAM_IO_MMAP_MADVISE) wave_w = n_act;
        if (wave_w > 32) wave_w = 32;
        if (wave_w < 1) wave_w = 1;

        TriPiExpertView wviews[2][32];
        TriPiExpertView views_by_e[512];
        int cur_buf = 0;
        int first_n = (n_act < wave_w) ? n_act : wave_w;
        int brc = tripi_stream_begin_batch(Q4.stream_store, li, act_exps, first_n, bypass, wviews[cur_buf], NULL);
        if (brc != 0) { Q4.last_io_error = brc; return; }
        int shexp_computed = 0;
        if (overlap_shexp) {
            q4_compute_shared_expert(L, h_in, n);
            shexp_computed = 1;
            overlap_shexp = 0;
        }
        for (int off = 0; off < n_act; off += wave_w) {
            int wn = (n_act - off < wave_w) ? (n_act - off) : wave_w;
            int next_off = off + wave_w;
            int next_n = (next_off < n_act) ? ((n_act - next_off < wave_w) ? (n_act - next_off) : wave_w) : 0;
            int next_buf = cur_buf ^ 1;
            if (next_n > 0) {
                int nbrc = tripi_stream_begin_batch(Q4.stream_store, li, act_exps + next_off, next_n, bypass, wviews[next_buf], NULL);
                if (nbrc != 0) { Q4.last_io_error = nbrc; tripi_stream_release_batch(Q4.stream_store, wviews[cur_buf], wn); return; }
            }
            int wrc = tripi_stream_wait_batch(Q4.stream_store, wviews[cur_buf], wn);
            if (wrc != 0) {
                Q4.last_io_error = wrc;
                tripi_stream_release_batch(Q4.stream_store, wviews[cur_buf], wn);
                if (next_n > 0) {
                    tripi_stream_wait_batch(Q4.stream_store, wviews[next_buf], next_n);
                    tripi_stream_release_batch(Q4.stream_store, wviews[next_buf], next_n);
                }
                return;
            }
            for (int i = 0; i < wn; i++) views_by_e[act_exps[off + i]] = wviews[cur_buf][i];

            Q4MoeBatchCtx bc;
            bc.L = L; bc.exp_off = exp_off; bc.exp_tok = exp_tok; bc.exp_wt = exp_wt;
            bc.act_exps = act_exps + off; bc.n_act = wn; bc.views_by_e = views_by_e;
            bc.exp_lo = exp_lo; bc.exp_hi = exp_hi; bc.n_tok = n; bc.m_in = h_in; bc.thr_out = thr_out;
            bc.slot_out = batch_det ? Q4.thr_acc : NULL;
            bc.det_static = (!batch_det && v2_sm_det_reduce_enabled()) ? 1 : 0;
            atomic_store(&bc.next_e, 0);
            int nt_wave = v2_parallel_nt(q4_moe_batch_task, &bc);

            if (!batch_det) {
                if (n >= 16 && nt_wave > 1) {
                    Q4MoeReduceCtx rdc = { thr_out, out_accum, n * H, nt_wave };
                    v2_parallel(q4_moe_reduce_task, &rdc);
                } else {
                    for (int tid = 0; tid < nt_wave; tid++) {
                        const float *src = thr_out + (size_t)tid * n * H;
                        for (int i = 0; i < n * H; i += 4) vst1q_f32(out_accum + i, vaddq_f32(vld1q_f32(out_accum + i), vld1q_f32(src + i)));
                    }
                }
            }
            tripi_stream_release_batch(Q4.stream_store, wviews[cur_buf], wn);
            cur_buf = next_buf;
        }
        if (batch_det) {
            V2MoeSlotReduceCtx rc = { Q4.thr_acc, rank_to_slot, out_accum, n, H, TOPK };
            if (n * H >= 2048 && P.nt > 1) v2_parallel(v2_moe_slot_reduce_task, &rc);
            else v2_moe_slot_reduce_task(0, 1, &rc);
        }
        if (shexp_computed) q4_accum_shared_expert(L, h_in, n, out_accum);
        return;
    }

    if (v2_moe_lpt_enabled()) {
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
    bc.L = L; bc.exp_off = exp_off; bc.exp_tok = exp_tok; bc.exp_wt = exp_wt;
    bc.act_exps = act_exps; bc.n_act = n_act; bc.views_by_e = NULL;
    bc.exp_lo = exp_lo; bc.exp_hi = exp_hi; bc.n_tok = n; bc.m_in = h_in; bc.thr_out = thr_out;
    bc.slot_out = batch_det ? Q4.thr_acc : NULL;
    bc.det_static = (!batch_det && v2_sm_det_reduce_enabled()) ? 1 : 0;
    atomic_store(&bc.next_e, 0);
    int nt_batch = v2_parallel_nt(q4_moe_batch_task, &bc);

    if (batch_det) {
        V2MoeSlotReduceCtx rc = { Q4.thr_acc, rank_to_slot, out_accum, n, H, TOPK };
        if (n * H >= 2048 && nt_batch > 1) v2_parallel(v2_moe_slot_reduce_task, &rc);
        else v2_moe_slot_reduce_task(0, 1, &rc);
    } else if (n >= 16 && nt_batch > 1) {
        Q4MoeReduceCtx rdc = { thr_out, out_accum, n * H, nt_batch };
        v2_parallel(q4_moe_reduce_task, &rdc);
    } else {
        for (int tid = 0; tid < nt_batch; tid++) {
            const float *src = thr_out + (size_t)tid * n * H;
            for (int i = 0; i < n * H; i += 4) vst1q_f32(out_accum + i, vaddq_f32(vld1q_f32(out_accum + i), vld1q_f32(src + i)));
        }
    }
    if (overlap_shexp) q4_add_shared_expert(L, h_in, n, out_accum);
}

static void q4_run_moe_experts(
    const TriPiQ4Layer *L, const float *h_in, int n,
    const int32_t *top_ids, const float *top_wts,
    int exp_lo, int exp_hi, float *out_accum
) {
    q4_run_moe_experts_ex(L, h_in, n, top_ids, top_wts, exp_lo, exp_hi, out_accum, 0);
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
        const float *ht = c->h_in + (size_t)t * H;
        float sg = 1.0f;
        if (c->shexp_gate_inp) {
            float dot = tripi_dot_f32_1row(c->shexp_gate_inp, ht, H);
            sg = 1.0f / (1.0f + expf(-dot));
        }
        float32x4_t vsg = vdupq_n_f32(sg);
        float *mt = c->out_accum + (size_t)t * H;
        const float *ot = c->o_buf + (size_t)t * H;
        for (int i = 0; i < H; i += 4) vst1q_f32(mt + i, vfmaq_f32(vld1q_f32(mt + i), vld1q_f32(ot + i), vsg));
    }
}

static void q4_compute_shared_expert(const TriPiQ4Layer *L, const float *h_in, int n) {
    if (L->shexp_ff <= 0) return;
    const int H = Q4.spec.H, sff = L->shexp_ff;
    const uint8_t *wg = q4_use_pf(n, L->wshexp_gate_pf, L->tshexp_gate_pf) ? L->wshexp_gate_pf : L->wshexp_gate;
    const int      tg = q4_use_pf(n, L->wshexp_gate_pf, L->tshexp_gate_pf) ? L->tshexp_gate_pf : L->tshexp_gate;
    const uint8_t *wu = q4_use_pf(n, L->wshexp_up_pf,   L->tshexp_up_pf)   ? L->wshexp_up_pf   : L->wshexp_up;
    const int      tu = q4_use_pf(n, L->wshexp_up_pf,   L->tshexp_up_pf)   ? L->tshexp_up_pf   : L->tshexp_up;
    const uint8_t *wd = q4_use_pf(n, L->wshexp_down_pf, L->tshexp_down_pf) ? L->wshexp_down_pf : L->wshexp_down;
    const int      td = q4_use_pf(n, L->wshexp_down_pf, L->tshexp_down_pf) ? L->tshexp_down_pf : L->tshexp_down;
    const int l_idx = (Q4.layers && L >= Q4.layers) ? (int)(L - Q4.layers) : -1;
    v2_linear_batch(wg, tg, sff, H,   n, h_in,       Q4.sh_gate, sff);
    v2_linear_batch(wu, tu, sff, H,   n, h_in,       Q4.sh_up,   sff);
    if (l_idx >= 0 && l_idx < Q4.spec.nl) {
        v2_lora_rt_apply(&Q4.lora, l_idx, TRIPI_LORA_SHEXP_GATE, h_in, H, n, Q4.sh_gate, sff);
        v2_lora_rt_apply(&Q4.lora, l_idx, TRIPI_LORA_SHEXP_UP,   h_in, H, n, Q4.sh_up,   sff);
    }
    V2SwiGluCtx sc = { NULL, Q4.sh_gate, Q4.sh_up, Q4.sh_gate, n, sff, 0 };
    if (n == 1) v2_swiglu_task(0, 1, &sc);
    else        v2_parallel(v2_swiglu_task, &sc);
    v2_linear_batch(wd, td, H,   sff, n, Q4.sh_gate, Q4.o_buf,   H);
    if (l_idx >= 0 && l_idx < Q4.spec.nl) {
        v2_lora_rt_apply(&Q4.lora, l_idx, TRIPI_LORA_SHEXP_DOWN, Q4.sh_gate, sff, n, Q4.o_buf, H);
    }
}

static void q4_accum_shared_expert(const TriPiQ4Layer *L, const float *h_in, int n, float *out_accum) {
    if (L->shexp_ff <= 0) return;
    Q4ShexpAccCtx ac = { L->shexp_gate_inp, h_in, Q4.o_buf, out_accum, n, Q4.spec.H };
    if (n >= 8 && P.nt > 1) v2_parallel(q4_shexp_acc_task, &ac);
    else q4_shexp_acc_task(0, 1, &ac);
}

static void q4_add_shared_expert(const TriPiQ4Layer *L, const float *h_in, int n, float *out_accum) {
    if (L->shexp_ff <= 0) return;
    q4_compute_shared_expert(L, h_in, n);
    q4_accum_shared_expert(L, h_in, n, out_accum);
}

// ----------------------------------------------------------------------------
// Trunk Forward Chunk (prefill, M=1 step, multi-row verify)
// ----------------------------------------------------------------------------
static void q4_forward_chunk_ex(const int32_t *ids, const float *embeds_opt, int n, int pos0) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk();
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    // 1. Token embedding (or multimodal override) -> replicate identically into all HC=4 residual streams + record tok_hist
    for (int t = 0; t < n; t++) {
        if (pos0 + t < s->tmax) Q4.tok_hist[pos0 + t] = ids ? ids[t] : 0;
        float *x0 = Q4.X_buf + (size_t)t * D;
        if (embeds_opt) {
            memcpy(x0, embeds_opt + (size_t)t * H, (size_t)H * sizeof(float));
        } else {
            tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H, x0);
        }
        for (int st = 1; st < HC; st++) {
            memcpy(x0 + (size_t)st * H, x0, (size_t)H * sizeof(float));
        }
    }

    int32_t *top_ids = Q4.top_ids_buf;
    float   *top_wts = Q4.top_wts_buf;
    if (!top_ids || !top_wts || n * TOPK > Q4.max_pf * 32) { Q4.last_io_error = -ENOMEM; return; }

    for (int l = 0; l < s->nl; l++) {
        // Optional DFlash2 aux capture: exact stream_mean(X) at GGUF layer input l!
        if (Q4.n_aux > 0 && Q4.aux_buf) {
            for (int ai = 0; ai < Q4.n_aux; ai++) {
                if (Q4.aux_layers[ai] == l) {
                    const float inv_hc = 1.0f / (float)HC;
                    for (int t = 0; t < n; t++) {
                        const float *Xt = Q4.X_buf + (size_t)t * D;
                        float *dst = Q4.aux_buf + ((size_t)t * Q4.n_aux + ai) * H;
                        for (int j = 0; j < H; j++) {
                            float sm = Xt[j];
                            for (int st = 1; st < HC; st++) sm += Xt[(size_t)st * H + j];
                            dst[j] = sm * inv_hc;
                        }
                    }
                }
            }
        }

        const TriPiQ4Layer *L = &Q4.layers[l];

        // Layer-1 PLE
        if (L->is_ple) {
            q4_ple_apply(L, Q4.X_buf, n, pos0);
        }

        // Pre-attention HC mix
        const uint8_t *adi = q4_use_pf(n, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->hc_attn_di_pf : L->hc_attn_di;
        const int     tadi = q4_use_pf(n, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->t_hc_attn_di_pf : L->t_hc_attn_di;
        const uint8_t *aup = q4_use_pf(n, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->hc_attn_up_pf : L->hc_attn_up;
        const int     taup = q4_use_pf(n, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->t_hc_attn_up_pf : L->t_hc_attn_up;
        q4_hc_mix(Q4.X_buf, n, L->hc_attn_norm, adi, tadi, L->hc_attn_down, L->t_hc_attn_down,
                  L->hc_attn_inject, L->t_hc_attn_inject, aup, taup, 1, Q4.h_buf, Q4.hc_inj);

        // Token mixer (GDN or QSA Full Attention)
        if (L->is_recr) q4_run_gdn_layer(l, L, Q4.h_buf, n, pos0, Q4.o_buf);
        else            q4_run_qsa_layer(l, L, Q4.h_buf, n, pos0, Q4.o_buf);

        // Post-attention HC combine
        q4_hc_combine(Q4.X_buf, Q4.o_buf, Q4.hc_inj, n);

        // Pre-FFN HC mix
        const uint8_t *fdi = q4_use_pf(n, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->hc_ffn_di_pf : L->hc_ffn_di;
        const int     tfdi = q4_use_pf(n, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->t_hc_ffn_di_pf : L->t_hc_ffn_di;
        const uint8_t *fup = q4_use_pf(n, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->hc_ffn_up_pf : L->hc_ffn_up;
        const int     tfup = q4_use_pf(n, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->t_hc_ffn_up_pf : L->t_hc_ffn_up;
        q4_hc_mix(Q4.X_buf, n, L->hc_ffn_norm, fdi, tfdi, L->hc_ffn_down, L->t_hc_ffn_down,
                  L->hc_ffn_inject, L->t_hc_ffn_inject, fup, tfup, 1, Q4.h_buf, Q4.hc_inj);

        // 256E/512E MoE + Gated Shared Expert (optional async Mali-G720 GPU or NVMe-miss overlap!)
        q4_route_tokens(L, Q4.h_buf, n, top_ids, top_wts);

        // Publish routing event to shared observer/predictor (W10)
        // Exclude speculative verify/masked/replay passes from committed route telemetry.
        if (Q4.stream_policy && n == 1 && !Q4.in_verify) {
            TriPiRouteEvent rev = { l, pos0, TOPK, 1, top_ids, top_wts, Q4.cur_ple_h3 };
            tripi_stream_policy_observe_route(Q4.stream_policy, &rev);
        }

        // Score any prefetch predictions issued for layer l (decode / small-M)
        if (Q4.stream_store && Q4.stream_prefetch_mode > 0 && n == 1 && !Q4.in_verify && Q4.last_pred_cnt) {
            int pc = Q4.last_pred_cnt[l];
            if (pc > 0) {
                const int32_t *pids = Q4.last_pred_ids + (size_t)l * 32;
                Q4.pf_pred_total += (uint64_t)pc;
                Q4.pf_actual_total += (uint64_t)TOPK;
                for (int pi = 0; pi < pc; pi++) {
                    for (int k = 0; k < TOPK; k++) {
                        if (pids[pi] == top_ids[k]) { Q4.pf_pred_hits++; break; }
                    }
                }
                Q4.last_pred_cnt[l] = 0;
            }
        }

        // Phase 0 routing trace (read-only telemetry; computes early router[l+1] on h_buf without touching activations)
        // Never record masked tail rows or speculative replay passes as normal committed routes.
        if (Q4.trace_fp && l < s->nl && !Q4.spec_exact_replay) {
            int trace_n = (Q4.in_verify && Q4.spec_keep_rows >= 2 && Q4.spec_keep_rows < n)
                        ? Q4.spec_keep_rows : n;
            int32_t early_next[32];
            int have_early = 0;
            if (l + 1 < s->nl && trace_n <= 8) {
                int32_t tmp_ids[8 * 32];
                float   tmp_wts[8 * 32];
                q4_route_tokens(&Q4.layers[l + 1], Q4.h_buf, trace_n, tmp_ids, tmp_wts);
                for (int t = 0; t < trace_n; t++) {
                    int32_t rec_hdr[4] = { l, pos0 + t, (pos0 + t < s->tmax) ? Q4.tok_hist[pos0 + t] : -1, TOPK };
                    uint64_t h3 = Q4.cur_ple_h3;
                    fwrite(rec_hdr, sizeof(int32_t), 4, Q4.trace_fp);
                    fwrite(&h3, sizeof(uint64_t), 1, Q4.trace_fp);
                    fwrite(top_ids + (size_t)t * TOPK, sizeof(int32_t), (size_t)TOPK, Q4.trace_fp);
                    fwrite(tmp_ids + (size_t)t * TOPK, sizeof(int32_t), (size_t)TOPK, Q4.trace_fp);
                }
                have_early = 1;
            }
            if (!have_early) {
                for (int k = 0; k < TOPK && k < 32; k++) early_next[k] = -1;
                for (int t = 0; t < trace_n; t++) {
                    int32_t rec_hdr[4] = { l, pos0 + t, (pos0 + t < s->tmax) ? Q4.tok_hist[pos0 + t] : -1, TOPK };
                    uint64_t h3 = Q4.cur_ple_h3;
                    fwrite(rec_hdr, sizeof(int32_t), 4, Q4.trace_fp);
                    fwrite(&h3, sizeof(uint64_t), 1, Q4.trace_fp);
                    fwrite(top_ids + (size_t)t * TOPK, sizeof(int32_t), (size_t)TOPK, Q4.trace_fp);
                    fwrite(early_next, sizeof(int32_t), (size_t)TOPK, Q4.trace_fp);
                }
            }
        }

        // Update online previous-token, PLE-hash & layer-to-layer transition tables
        // Exclude speculative verify/masked/replay rows from polluting ple_route_tag / ple_route_ids.
        if (Q4.prev_top_ids && n == 1 && !Q4.in_verify) {
            if (Q4.trans_top && !Q4.trans_loaded_file && l > 0 && Q4.prev_top_valid[l - 1]) {
                const int32_t *prev_l = Q4.prev_top_ids + (size_t)(l - 1) * 32;
                int e_prev = prev_l[0];
                if (e_prev >= 0 && e_prev < s->NE) {
                    int16_t *dst_t = Q4.trans_top + ((size_t)(l - 1) * (size_t)s->NE + (size_t)e_prev) * 4u;
                    for (int k = 0; k < 4 && k < TOPK; k++) dst_t[k] = (int16_t)top_ids[k];
                }
            }
            memcpy(Q4.prev_top_ids + (size_t)l * 32, top_ids, (size_t)TOPK * sizeof(int32_t));
            Q4.prev_top_valid[l] = 1;
            if (Q4.ple_route_ids && l >= 1 && TOPK <= 16) {
                uint32_t slot = (uint32_t)(Q4.cur_ple_h3 & 4095u);
                uint32_t tag  = (uint32_t)(Q4.cur_ple_h3 >> 12);
                size_t idx = (size_t)l * 4096u + slot;
                Q4.ple_route_tag[idx] = tag;
                Q4.ple_route_cnt[idx] = (uint16_t)TOPK;
                memcpy(Q4.ple_route_ids + idx * 16u, top_ids, (size_t)TOPK * sizeof(int32_t));
            }
        }

        if (Q4.in_verify && Q4.spec_keep_rows >= 2 && Q4.spec_keep_rows < n) {
            (void)tripi_spec_moe_skip_tail_strided(n, TOPK, TOPK, Q4.spec_keep_rows, top_ids, top_wts);
        }
        if (Q4.in_verify && Q4.stream_store != NULL && n >= 2 &&
            tripi_spec_moe_prune_allowed(Q4.spec_keep_rows,
                                         tripi_spec_moe_mask_enabled() || tripi_spec_moe_mask_mtp_enabled(),
                                         Q4.spec_exact_replay) &&
            tripi_moe_prune_mode_from_env() != TRIPI_MOE_PRUNE_OFF) {
            TriPiMoePruneConfig pcfg = tripi_moe_prune_config_from_env(TOPK);
            (void)tripi_moe_prune_strided(n, TOPK, TOPK, s->NE, top_ids, top_wts, &pcfg, NULL);
        }

        int q4_sh_lora = (v2_lora_rt_has(&Q4.lora, l, TRIPI_LORA_SHEXP_GATE) ||
                          v2_lora_rt_has(&Q4.lora, l, TRIPI_LORA_SHEXP_UP) ||
                          v2_lora_rt_has(&Q4.lora, l, TRIPI_LORA_SHEXP_DOWN));
        int gpu_sh = (Q4.gpu_sh_submit && Q4.gpu_sh_wait_add && L->shexp_ff > 0 && !q4_sh_lora &&
                      n >= Q4.gpu_sh_min_m && n <= Q4.gpu_sh_max_m &&
                      Q4.gpu_sh_submit(l, Q4.h_buf, n) == 0);
        memset(Q4.moe_out, 0, (size_t)n * H * sizeof(float));
        if (!gpu_sh && Q4.stream_store != NULL) {
            // Overlap pinned shared expert with NVMe expert fetches!
            q4_run_moe_experts_ex(L, Q4.h_buf, n, top_ids, top_wts, 0, s->NE, Q4.moe_out, 1);
        } else {
            q4_run_moe_experts_ex(L, Q4.h_buf, n, top_ids, top_wts, 0, s->NE, Q4.moe_out, 0);
            if (gpu_sh) {
                if (Q4.gpu_sh_wait_add(n, Q4.moe_out) != 0) {
                    fprintf(stderr, "tripi_qwen4: GPU shared-expert wait failed; disabling GPU shared-expert and falling back to CPU\n");
                    Q4.gpu_sh_submit   = NULL;
                    Q4.gpu_sh_wait_add = NULL;
                    q4_add_shared_expert(L, Q4.h_buf, n, Q4.moe_out);
                }
            } else {
                q4_add_shared_expert(L, Q4.h_buf, n, Q4.moe_out);
            }
        }

        // Post-FFN HC combine
        q4_hc_combine(Q4.X_buf, Q4.moe_out, Q4.hc_inj, n);

        // Phase 2: Next-layer speculative expert prefetch (overlaps Layer l+1 attention/GDN!)
        if (Q4.stream_store && Q4.stream_prefetch_mode > 0 && n == 1 && !Q4.in_verify && l + 1 < s->nl) {
            int32_t pred[32];
            int n_pred = 0;
            if (Q4.stream_prefetch_mode == 1 || Q4.stream_prefetch_mode == 3) {
                // (a) Early router lookahead: run Layer l+1's exact router on Layer l's hidden state
                int32_t e_ids[32];
                float   e_wts[32];
                q4_route_tokens(&Q4.layers[l + 1], Q4.h_buf, 1, e_ids, e_wts);
                for (int k = 0; k < TOPK && n_pred < 32; k++) pred[n_pred++] = e_ids[k];
            }
            if (Q4.stream_prefetch_mode == 2 || Q4.stream_prefetch_mode == 3) {
                // (b) Statistical / PLE-trigram hash -> fallback to previous-token same-layer experts
                const int32_t *src_p = NULL;
                int src_n = 0;
                if (Q4.ple_route_ids && l + 1 >= 1) {
                    uint32_t slot = (uint32_t)(Q4.cur_ple_h3 & 4095u);
                    uint32_t tag  = (uint32_t)(Q4.cur_ple_h3 >> 12);
                    size_t idx = (size_t)(l + 1) * 4096u + slot;
                    if (Q4.ple_route_cnt[idx] > 0 && Q4.ple_route_tag[idx] == tag) {
                        src_p = Q4.ple_route_ids + idx * 16u;
                        src_n = Q4.ple_route_cnt[idx];
                    }
                }
                if (!src_p && Q4.prev_top_valid && Q4.prev_top_valid[l + 1]) {
                    src_p = Q4.prev_top_ids + (size_t)(l + 1) * 32;
                    src_n = TOPK;
                }
                for (int k = 0; k < src_n && n_pred < 32; k++) {
                    int dup = 0;
                    for (int j = 0; j < n_pred; j++) if (pred[j] == src_p[k]) { dup = 1; break; }
                    if (!dup) pred[n_pred++] = src_p[k];
                }
            }
            if (Q4.stream_prefetch_mode == 4 && Q4.trans_top) {
                // (c) Transition-matrix prefetch (.ttrans offline manifest or live online layer l->l+1 co-activation)
                for (int k = 0; k < TOPK && n_pred < 16; k++) {
                    int e = top_ids[k];
                    if (e < 0 || e >= s->NE) continue;
                    const int16_t *trow = Q4.trans_top + ((size_t)l * (size_t)s->NE + (size_t)e) * 4u;
                    for (int m = 0; m < 4 && n_pred < 16; m++) {
                        int pe = trow[m];
                        if (pe < 0 || pe >= s->NE) continue;
                        int dup = 0;
                        for (int j = 0; j < n_pred; j++) if (pred[j] == pe) { dup = 1; break; }
                        if (!dup) pred[n_pred++] = pe;
                    }
                }
            }
            if (n_pred > 0 && Q4.stream_policy) {
                TriPiStreamStats ss;
                tripi_stream_get_stats(Q4.stream_store, &ss);
                tripi_stream_policy_sync_stats(Q4.stream_policy, &ss, tripi_stream_recent_io_stall_frac(Q4.stream_store));
                TriPiPrefetchCandidate cands[32], adm[32];
                float base_p = (Q4.stream_prefetch_mode == 1) ? 0.78f
                             : (Q4.stream_prefetch_mode == 4 ? 0.55f : 0.62f);
                int nc = 0;
                for (int pi = 0; pi < n_pred; pi++) {
                    if (tripi_stream_is_resident(Q4.stream_store, l + 1, pred[pi])) continue;
                    cands[nc].target_layer   = l + 1;
                    cands[nc].expert_id      = pred[pi];
                    cands[nc].lookahead_dist = 1;
                    cands[nc].est_prob       = base_p;
                    nc++;
                }
                int na = (nc > 0) ? tripi_stream_policy_admit(Q4.stream_policy, cands, nc, adm, 32) : 0;
                if (na > 0) {
                    int32_t adm_ids[32];
                    for (int pi = 0; pi < na; pi++) adm_ids[pi] = adm[pi].expert_id;
                    if (Q4.last_pred_ids) {
                        memcpy(Q4.last_pred_ids + (size_t)(l + 1) * 32, adm_ids, (size_t)na * sizeof(int32_t));
                        Q4.last_pred_cnt[l + 1] = na;
                    }
                    tripi_stream_prefetch(Q4.stream_store, l + 1, adm_ids, na, 1);
                } else if (Q4.last_pred_cnt) {
                    Q4.last_pred_cnt[l + 1] = 0;
                }
            } else if (n_pred > 0) {
                if (Q4.last_pred_ids) {
                    memcpy(Q4.last_pred_ids + (size_t)(l + 1) * 32, pred, (size_t)n_pred * sizeof(int32_t));
                    Q4.last_pred_cnt[l + 1] = n_pred;
                }
                tripi_stream_prefetch(Q4.stream_store, l + 1, pred, n_pred, 1);
            }
        }
    }

    Q4.last_n = n;
}

static inline void q4_collapse_head_rows(const float *X_rows, int n, float *out_h_final) {
    const TriPiQ4Spec *s = &Q4.spec;
    q4_hc_mix(X_rows, n, s->hc_head_norm, NULL, 0, s->hc_head_down, s->t_hc_head_down,
              NULL, 0, s->hc_head_up, s->t_hc_head_up, 0, out_h_final, NULL);
}

// ----------------------------------------------------------------------------
// Public Qwen4 Lifecycle & Inference APIs
// ----------------------------------------------------------------------------
/* V2_Q4_NEXT_KV_TYPE moved into TriPiV2Q4Ctx (R1). */
void tripi_v2_q4_slot_free_all(void);

void tripi_v2_q4_set_next_kv_config(int kv_type) {
    V2_Q4_NEXT_KV_TYPE = (kv_type == 1) ? 1 : 0;
}

int tripi_v2_q4_get_kv_type(void) {
    return Q4.active ? Q4.kv_type : V2_Q4_NEXT_KV_TYPE;
}

static inline int q4_spec_layer_kpool(const TriPiQ4Spec *s, const TriPiQ4Layer *layers, int n_all, int l) {
    if (layers && l >= 0 && l < n_all && layers[l].qsa_kpool > 0) return layers[l].qsa_kpool;
    return (s && s->idx_kpool > 0) ? s->idx_kpool : 4;
}

uint64_t tripi_v2_q4_get_kv_bytes(void) {
    if (!Q4.active) return 0;
    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, Q4.kv_type);
    const size_t idx_raw_bytes = (size_t)Q4_IDX_RAW_RING * (size_t)s->idx_hd * sizeof(float);
    uint64_t total = 0;
    for (int l = 0; l < n_all; l++) {
        if (Q4.k_cache[l] && Q4.v_cache[l]) {
            total += (uint64_t)s->tmax * (uint64_t)kv_rb * 2ULL;
        }
        if (Q4.idx_k_raw[l])  total += (uint64_t)idx_raw_bytes;
        if (Q4.idx_k_pool[l]) {
            const int kp_div = q4_spec_layer_kpool(s, Q4.layers, n_all, l);
            const size_t idx_pool_bytes = (size_t)(s->tmax / kp_div + 2) * (size_t)s->idx_hd * sizeof(float);
            total += (uint64_t)idx_pool_bytes;
        }
    }
    return total;
}

int tripi_v2_q4_configure_kv(int kv_type) {
    if (kv_type != 0 && kv_type != 1) return -2;
    if (!Q4.active) {
        V2_Q4_NEXT_KV_TYPE = kv_type;
        return 0;
    }
    const TriPiQ4Spec *s = &Q4.spec;
    if (kv_type == 1 && (s->HD % 32) != 0) return -3;
    if (kv_type == Q4.kv_type) return 0;
    tripi_v2_q4_slot_free_all();
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, kv_type);
    const size_t kv_bytes = (size_t)s->tmax * kv_rb;
    uint8_t **new_k = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
    uint8_t **new_v = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
    if (!new_k || !new_v) {
        free(new_k);
        free(new_v);
        return -4;
    }
    for (int l = 0; l < n_all; l++) {
        if (!Q4.k_cache[l]) continue;
        uint8_t *nk = (uint8_t *)v2_aligned_alloc(kv_bytes);
        uint8_t *nv = (uint8_t *)v2_aligned_alloc(kv_bytes);
        if (!nk || !nv) {
            free(nk);
            free(nv);
            for (int j = 0; j < l; j++) {
                free(new_k[j]);
                free(new_v[j]);
            }
            free(new_k);
            free(new_v);
            return -4;
        }
        memset(nk, 0, kv_bytes);
        memset(nv, 0, kv_bytes);
        new_k[l] = nk;
        new_v[l] = nv;
    }
    for (int l = 0; l < n_all; l++) {
        if (!Q4.k_cache[l]) continue;
        free(Q4.k_cache[l]);
        free(Q4.v_cache[l]);
        Q4.k_cache[l] = new_k[l];
        Q4.v_cache[l] = new_v[l];
    }
    free(new_k);
    free(new_v);
    Q4.kv_type = kv_type;
    return 0;
}

void tripi_v2_q4_slot_free_all(void);

static void q4_free_partial(void) {
    tripi_v2_q4_slot_free_all();
    const int n_all = Q4.spec.nl + (Q4.spec.has_mtp ? 1 : 0);
    for (int l = 0; l < n_all; l++) {
        if (Q4.k_cache)        free(Q4.k_cache[l]);
        if (Q4.v_cache)        free(Q4.v_cache[l]);
        if (Q4.idx_k_raw)      free(Q4.idx_k_raw[l]);
        if (Q4.idx_k_pool)     free(Q4.idx_k_pool[l]);
        if (Q4.conv_state)     free(Q4.conv_state[l]);
        if (Q4.gdn_state)      free(Q4.gdn_state[l]);
        if (Q4.conv_snap)      free(Q4.conv_snap[l]);
        if (Q4.gdn_snap)       free(Q4.gdn_snap[l]);
        if (Q4.spec_conv_in)   free(Q4.spec_conv_in[l]);
        if (Q4.spec_gdn_qkv)   free(Q4.spec_gdn_qkv[l]);
        if (Q4.spec_gdn_alpha) free(Q4.spec_gdn_alpha[l]);
        if (Q4.spec_gdn_beta)  free(Q4.spec_gdn_beta[l]);
        if (Q4.router_bf16)    free(Q4.router_bf16[l]);
    }
    free(Q4.k_cache); free(Q4.v_cache); free(Q4.idx_k_raw); free(Q4.idx_k_pool);
    free(Q4.conv_state); free(Q4.gdn_state); free(Q4.conv_snap); free(Q4.gdn_snap);
    free(Q4.spec_conv_in); free(Q4.spec_gdn_qkv); free(Q4.spec_gdn_alpha); free(Q4.spec_gdn_beta); free(Q4.router_bf16);
    free(Q4.ple_conv_state); free(Q4.ple_conv_snap); free(Q4.spec_ple_norm); free(Q4.tok_hist);
    free(Q4.rope_cos); free(Q4.rope_sin);
    free(Q4.X_buf); free(Q4.N_buf); free(Q4.hc_u); free(Q4.hc_lo); free(Q4.hc_gate); free(Q4.hc_inj);
    free(Q4.h_buf); free(Q4.o_buf); free(Q4.moe_out);
    free(Q4.router_logits); free(Q4.moe_thr_out); free(Q4.moe_exp_tok); free(Q4.moe_exp_wt);
    free(Q4.moe_x_q8k); free(Q4.moe_x_q80);
    free(Q4.ple_emb); free(Q4.ple_key); free(Q4.ple_val); free(Q4.ple_gated); free(Q4.ple_normed); free(Q4.ple_qnorm);
    free(Q4.qg_buf); free(Q4.q_buf); free(Q4.k_buf); free(Q4.v_buf); free(Q4.attn_buf); free(Q4.attn_gate);
    free(Q4.idx_q_buf); free(Q4.idx_k_buf);
    free(Q4.gdn_qkvz); free(Q4.gdn_qkv); free(Q4.gdn_z); free(Q4.gdn_ba); free(Q4.gdn_alpha); free(Q4.gdn_beta); free(Q4.gdn_out);
    free(Q4.sh_gate); free(Q4.sh_up); free(Q4.thr_acc); free(Q4.mtp_X); free(Q4.mtp_eh_in);
    free(Q4.sm_mid_f32); free(Q4.sm_mid_q8k); free(Q4.sm_mid_q80);
    free(Q4.sm_xq_h); free(Q4.sm_xs_h); free(Q4.sm_xm_h); free(Q4.sm_xq_f); free(Q4.sm_xs_f); free(Q4.sm_xm_f);
    free(Q4.prev_top_ids); free(Q4.prev_top_valid); free(Q4.last_pred_ids); free(Q4.last_pred_cnt);
    free(Q4.ple_route_ids); free(Q4.ple_route_tag); free(Q4.ple_route_cnt);
    free(Q4.top_ids_buf); free(Q4.top_wts_buf);
    free(Q4.npu_etok); free(Q4.npu_ek); free(Q4.npu_ewt); free(Q4.trans_top);
    free(Q4.qsa_sel_cells); free(Q4.qsa_sel_cnt); free(Q4.qsa_scores);
    free(Q4.qsa_h_vals); free(Q4.qsa_h_ids);
    v2_moe_batch_scratch_free(&Q4.batch_scratch);
    free(Q4.h_final_tmp); free(Q4.mtp_e_tmp); free(Q4.mtp_e_nrm); free(Q4.mtp_h_nrm);
    if (Q4.stream_policy) { tripi_stream_policy_destroy(Q4.stream_policy); Q4.stream_policy = NULL; }
    if (Q4.trace_fp) fclose(Q4.trace_fp);
    v2_lora_rt_free(&Q4.lora);
    free(Q4.aux_buf); free(Q4.layers);
    memset(&Q4, 0, sizeof(Q4));
}

int tripi_v2_q4_init(const TriPiQ4Spec *spec) {
    if (!spec || !spec->layers) return -1;
    if (spec->nl <= 0 || spec->H <= 0 || spec->H > V2_MAX_K || (spec->H & 3) != 0) return -1;
    if (spec->HC <= 0 || spec->HC > 16 || (spec->HC * spec->H) > V2_MAX_K || spec->HC_LR < 0) return -1;
    if (spec->NE <= 0 || spec->NE > 512 || spec->TOPK <= 0 || spec->TOPK > 32 || spec->TOPK > spec->NE) return -1;
    if (spec->NH <= 0 || spec->NKV <= 0 || (spec->NH % spec->NKV) != 0 || spec->HD <= 0 || (spec->HD & 7) != 0) return -1;
    if (spec->NH > V2_MAX_K / spec->HD) return -1;
    if (spec->FF <= 0 || spec->FF > V2_MAX_K || spec->tmax <= 0 || spec->vocab <= 0) return -1;
    if (spec->rope_dim < 2 || (spec->rope_dim & 1) != 0 || spec->rope_dim > spec->HD) return -1;
    if (spec->ple_conv_k < 2 || spec->ple_ngram <= 0) return -1;
    const int n_all = spec->nl + (spec->has_mtp ? 1 : 0);
    int has_recr = 0, has_attn = 0;
    for (int l = 0; l < n_all; l++) {
        if (spec->layers[l].is_recr) has_recr = 1;
        else has_attn = 1;
        if (spec->layers[l].shexp_ff < 0 || spec->layers[l].shexp_ff > V2_MAX_K) return -1;
    }
    if (has_recr) {
        if (spec->gdn_dconv < 2) return -1;
        if (spec->gdn_nk <= 0 || spec->gdn_nv <= 0 || spec->gdn_dk <= 0 || spec->gdn_dv <= 0) return -1;
    } else if (spec->gdn_dconv < 1) {
        return -1;
    }
    if (has_attn && (spec->idx_hd < 0 || spec->idx_nh < 0)) return -1;

    if (Q4.active) tripi_v2_q4_free();
    memset(&Q4, 0, sizeof(Q4));
    Q4.spec = *spec;
    Q4.layers = (TriPiQ4Layer *)malloc((size_t)n_all * sizeof(TriPiQ4Layer));
    if (!Q4.layers) goto fail;
    memcpy(Q4.layers, spec->layers, (size_t)n_all * sizeof(TriPiQ4Layer));
    Q4.spec.layers = Q4.layers;
    Q4.max_pf = 512;
    Q4.kv_type = (V2_Q4_NEXT_KV_TYPE == 1 && (spec->HD % 32) == 0) ? 1 : 0;
    V2_Q4_NEXT_KV_TYPE = 0;

    const int H = spec->H, HC = spec->HC, D = HC * H, LR = spec->HC_LR;
    const int NH = spec->NH, NKV = spec->NKV, HD = spec->HD, tmax = spec->tmax;
    const int NK = spec->gdn_nk, NV = spec->gdn_nv, DK = spec->gdn_dk, DV = spec->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV, gdn_z = NV * DV;
    const int idx_nh = spec->idx_nh, idx_hd = spec->idx_hd;
    const size_t kv_rb = v2_kv_row_bytes(NKV, HD, Q4.kv_type);

    Q4.k_cache        = (uint8_t  **)calloc((size_t)n_all, sizeof(uint8_t  *));
    Q4.v_cache        = (uint8_t  **)calloc((size_t)n_all, sizeof(uint8_t  *));
    Q4.idx_k_raw      = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.idx_k_pool     = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.conv_state     = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.gdn_state      = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.conv_snap      = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.gdn_snap       = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.spec_conv_in   = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.spec_gdn_qkv   = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.spec_gdn_alpha = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.spec_gdn_beta  = (float    **)calloc((size_t)n_all, sizeof(float    *));
    Q4.router_bf16    = (uint16_t **)calloc((size_t)n_all, sizeof(uint16_t *));
    if (!Q4.k_cache || !Q4.v_cache || !Q4.idx_k_raw || !Q4.idx_k_pool ||
        !Q4.conv_state || !Q4.gdn_state || !Q4.conv_snap || !Q4.gdn_snap ||
        !Q4.spec_conv_in || !Q4.spec_gdn_qkv || !Q4.spec_gdn_alpha || !Q4.spec_gdn_beta ||
        !Q4.router_bf16) {
        goto fail;
    }

    for (int l = 0; l < n_all; l++) {
        if (Q4.layers[l].router_w && spec->NE > 0) {
            Q4.router_bf16[l] = v2_try_pack_exact_bf16(Q4.layers[l].router_w, (size_t)spec->NE * (size_t)H);
        }
        if (Q4.layers[l].is_recr) {
            const size_t conv_bytes = (size_t)(spec->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
            const size_t gdn_bytes  = (size_t)NV * (size_t)DK * (size_t)DV * sizeof(float);
            Q4.conv_state[l]     = (float *)v2_aligned_alloc(conv_bytes);
            Q4.gdn_state[l]      = (float *)v2_aligned_alloc(gdn_bytes);
            Q4.conv_snap[l]      = (float *)v2_aligned_alloc(conv_bytes);
            Q4.gdn_snap[l]       = (float *)v2_aligned_alloc(gdn_bytes);
            Q4.spec_conv_in[l]   = (float *)v2_aligned_alloc((size_t)16 * (size_t)gdn_c * sizeof(float));
            Q4.spec_gdn_qkv[l]   = (float *)v2_aligned_alloc((size_t)16 * (size_t)gdn_c * sizeof(float));
            Q4.spec_gdn_alpha[l] = (float *)v2_aligned_alloc((size_t)16 * (size_t)NV    * sizeof(float));
            Q4.spec_gdn_beta[l]  = (float *)v2_aligned_alloc((size_t)16 * (size_t)NV    * sizeof(float));
            if (!Q4.conv_state[l] || !Q4.gdn_state[l] || !Q4.conv_snap[l] || !Q4.gdn_snap[l] ||
                !Q4.spec_conv_in[l] || !Q4.spec_gdn_qkv[l] || !Q4.spec_gdn_alpha[l] || !Q4.spec_gdn_beta[l]) {
                goto fail;
            }
        } else {
            const int kp_div = q4_spec_layer_kpool(spec, Q4.layers, n_all, l);
            const size_t kv_bytes   = (size_t)tmax * kv_rb;
            const size_t raw_bytes  = (size_t)Q4_IDX_RAW_RING * (size_t)idx_hd * sizeof(float);
            const size_t pool_bytes = (size_t)(tmax / kp_div + 2) * (size_t)idx_hd * sizeof(float);
            Q4.k_cache[l]    = (uint8_t *)v2_aligned_alloc(kv_bytes);
            Q4.v_cache[l]    = (uint8_t *)v2_aligned_alloc(kv_bytes);
            Q4.idx_k_raw[l]  = (float   *)v2_aligned_alloc(raw_bytes);
            Q4.idx_k_pool[l] = (float   *)v2_aligned_alloc(pool_bytes);
            if (!Q4.k_cache[l] || !Q4.v_cache[l] || !Q4.idx_k_raw[l] || !Q4.idx_k_pool[l]) {
                goto fail;
            }
            memset(Q4.k_cache[l], 0, kv_bytes);
            memset(Q4.v_cache[l], 0, kv_bytes);
            if (raw_bytes > 0)  memset(Q4.idx_k_raw[l],  0, raw_bytes);
            if (pool_bytes > 0) memset(Q4.idx_k_pool[l], 0, pool_bytes);
        }
    }

    const int ple_hist = (spec->ple_conv_k - 1) * spec->ple_ngram; // 9
    Q4.ple_conv_state = (float   *)v2_aligned_alloc((size_t)ple_hist * (size_t)D * sizeof(float));
    Q4.ple_conv_snap  = (float   *)v2_aligned_alloc((size_t)ple_hist * (size_t)D * sizeof(float));
    Q4.spec_ple_norm  = (float   *)v2_aligned_alloc((size_t)16 * (size_t)D * sizeof(float));
    Q4.tok_hist       = (int32_t *)v2_aligned_alloc((size_t)tmax * sizeof(int32_t));

    const int half = spec->rope_dim / 2;
    Q4.rope_cos = (float *)v2_aligned_alloc((size_t)tmax * (size_t)half * sizeof(float));
    Q4.rope_sin = (float *)v2_aligned_alloc((size_t)tmax * (size_t)half * sizeof(float));
    if (!Q4.ple_conv_state || !Q4.ple_conv_snap || !Q4.spec_ple_norm || !Q4.tok_hist ||
        !Q4.rope_cos || !Q4.rope_sin) {
        goto fail;
    }
    v2_build_rope_table(tmax, spec->rope_dim, spec->rope_theta, Q4.rope_cos, Q4.rope_sin);

    const size_t nb256_h = (size_t)((H + 255) / 256);
    const size_t nb32_h  = (size_t)((H + 31) / 32);
    Q4.X_buf         = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)D * sizeof(float));
    Q4.N_buf         = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)D * sizeof(float));
    Q4.hc_u          = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)(LR + HC) * sizeof(float));
    Q4.hc_lo         = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)(LR > 0 ? LR : 1) * sizeof(float));
    Q4.hc_gate       = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)D * sizeof(float));
    Q4.hc_inj        = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)HC * sizeof(float));
    Q4.h_buf         = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)H * sizeof(float));
    Q4.o_buf         = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)H * sizeof(float));
    Q4.moe_out       = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)H * sizeof(float));
    Q4.router_logits = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)spec->NE * sizeof(float));
    Q4.moe_thr_out   = (float *)v2_aligned_alloc((size_t)V2_MAX_THREADS * (size_t)Q4.max_pf * (size_t)H * sizeof(float));
    Q4.moe_exp_tok   = (int32_t *)v2_aligned_alloc((size_t)Q4.max_pf * 64u * sizeof(int32_t));
    Q4.moe_exp_wt    = (float *)v2_aligned_alloc((size_t)Q4.max_pf * 64u * sizeof(float));
    Q4.moe_x_q8k     = (TriPiQ8KBlock *)v2_aligned_alloc((size_t)Q4.max_pf * nb256_h * sizeof(TriPiQ8KBlock));
    Q4.moe_x_q80     = (TriPiQ80Block *)v2_aligned_alloc((size_t)Q4.max_pf * nb32_h * sizeof(TriPiQ80Block));

    Q4.ple_emb    = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)H * sizeof(float));
    Q4.ple_key    = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)D * sizeof(float));
    Q4.ple_val    = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)H * sizeof(float));
    Q4.ple_gated  = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)D * sizeof(float));
    Q4.ple_normed = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)D * sizeof(float));
    Q4.ple_qnorm  = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)D * sizeof(float));

    Q4.qg_buf    = (float *)v2_aligned_alloc((size_t)Q4.max_pf * 2u * (size_t)NH * (size_t)HD * sizeof(float));
    Q4.q_buf     = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    Q4.k_buf     = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    Q4.v_buf     = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    Q4.attn_buf  = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    Q4.attn_gate = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    Q4.idx_q_buf = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)(idx_nh > 0 ? idx_nh : 1) * (size_t)(idx_hd > 0 ? idx_hd : 1) * sizeof(float));
    Q4.idx_k_buf = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)(idx_hd > 0 ? idx_hd : 1) * sizeof(float));

    Q4.gdn_qkvz  = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)((gdn_c + gdn_z) > 0 ? (gdn_c + gdn_z) : 1) * sizeof(float));
    Q4.gdn_qkv   = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)(gdn_c > 0 ? gdn_c : 1) * sizeof(float));
    Q4.gdn_z     = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)(gdn_z > 0 ? gdn_z : 1) * sizeof(float));
    Q4.gdn_ba    = (float *)v2_aligned_alloc((size_t)Q4.max_pf * 2u * (size_t)(NV > 0 ? NV : 1) * sizeof(float));
    Q4.gdn_alpha = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)(NV > 0 ? NV : 1) * sizeof(float));
    Q4.gdn_beta  = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)(NV > 0 ? NV : 1) * sizeof(float));
    Q4.gdn_out   = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)(gdn_z > 0 ? gdn_z : 1) * sizeof(float));

    int max_sh_ff = spec->FF;
    for (int l = 0; l < n_all; l++) {
        if (spec->layers[l].shexp_ff > max_sh_ff) max_sh_ff = spec->layers[l].shexp_ff;
    }
    Q4.sh_gate   = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)max_sh_ff * sizeof(float));
    Q4.sh_up     = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)max_sh_ff * sizeof(float));
    Q4.thr_acc   = (float *)v2_aligned_alloc((size_t)Q4_SM_MAX_SLOTS * (size_t)H * sizeof(float));
    Q4.mtp_X     = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)D * sizeof(float));
    Q4.mtp_eh_in = (float *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)HC * 2u * (size_t)H * sizeof(float));

    const size_t nb_ff_s   = (size_t)((spec->FF + 255) / 256);
    const size_t nb32_ff_s = (size_t)((spec->FF + 31) / 32);
    const size_t nb32_h_s  = (size_t)((H + 31) / 32);
    Q4.sm_mid_f32 = (float *)v2_aligned_alloc((size_t)Q4_SM_MAX_SLOTS * (size_t)spec->FF * sizeof(float));
    Q4.sm_mid_q8k = (TriPiQ8KBlock *)v2_aligned_alloc((size_t)Q4_SM_MAX_SLOTS * nb_ff_s * sizeof(TriPiQ8KBlock));
    Q4.sm_mid_q80 = (TriPiQ80Block *)v2_aligned_alloc((size_t)Q4_SM_MAX_SLOTS * nb32_ff_s * sizeof(TriPiQ80Block));
    Q4.sm_xq_h    = (int8_t *)v2_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * 2u * (size_t)H * sizeof(int8_t));
    Q4.sm_xs_h    = (float *)v2_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * nb32_h_s * 4u * sizeof(float));
    Q4.sm_xm_h    = (float *)v2_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * nb32_h_s * 4u * sizeof(float));
    Q4.sm_xq_f    = (int8_t *)v2_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * 2u * (size_t)spec->FF * sizeof(int8_t));
    Q4.sm_xs_f    = (float *)v2_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * nb32_ff_s * 4u * sizeof(float));
    Q4.sm_xm_f    = (float *)v2_aligned_alloc((size_t)Q4_SM_MAX_PAIRS * nb32_ff_s * 4u * sizeof(float));

    Q4.prev_top_ids   = (int32_t *)calloc((size_t)spec->nl * 32u, sizeof(int32_t));
    Q4.prev_top_valid = (int32_t *)calloc((size_t)spec->nl, sizeof(int32_t));
    Q4.last_pred_ids  = (int32_t *)calloc((size_t)spec->nl * 32u, sizeof(int32_t));
    Q4.last_pred_cnt  = (int32_t *)calloc((size_t)spec->nl, sizeof(int32_t));
    Q4.top_ids_buf    = (int32_t *)v2_aligned_alloc((size_t)Q4.max_pf * 32u * sizeof(int32_t));
    Q4.top_wts_buf    = (float   *)v2_aligned_alloc((size_t)Q4.max_pf * 32u * sizeof(float));
    Q4.npu_etok       = (int32_t *)v2_aligned_alloc((size_t)Q4.max_pf * 32u * sizeof(int32_t));
    Q4.npu_ek         = (int32_t *)v2_aligned_alloc((size_t)Q4.max_pf * 32u * sizeof(int32_t));
    Q4.npu_ewt        = (float   *)v2_aligned_alloc((size_t)Q4.max_pf * 32u * sizeof(float));
    Q4.h_final_tmp    = (float   *)v2_aligned_alloc((size_t)H * sizeof(float));
    Q4.mtp_e_tmp      = (float   *)v2_aligned_alloc((size_t)H * sizeof(float));
    Q4.mtp_e_nrm      = (float   *)v2_aligned_alloc((size_t)H * sizeof(float));
    Q4.mtp_h_nrm      = (float   *)v2_aligned_alloc((size_t)D * sizeof(float));

    if (!Q4.X_buf || !Q4.N_buf || !Q4.hc_u || !Q4.hc_lo || !Q4.hc_gate || !Q4.hc_inj ||
        !Q4.h_buf || !Q4.o_buf || !Q4.moe_out || !Q4.router_logits || !Q4.moe_thr_out ||
        !Q4.moe_exp_tok || !Q4.moe_exp_wt || !Q4.moe_x_q8k || !Q4.moe_x_q80 ||
        !Q4.ple_emb || !Q4.ple_key || !Q4.ple_val || !Q4.ple_gated || !Q4.ple_normed || !Q4.ple_qnorm ||
        !Q4.qg_buf || !Q4.q_buf || !Q4.k_buf || !Q4.v_buf || !Q4.attn_buf || !Q4.attn_gate ||
        !Q4.idx_q_buf || !Q4.idx_k_buf ||
        !Q4.gdn_qkvz || !Q4.gdn_qkv || !Q4.gdn_z || !Q4.gdn_ba || !Q4.gdn_alpha || !Q4.gdn_beta || !Q4.gdn_out ||
        !Q4.sh_gate || !Q4.sh_up || !Q4.thr_acc || !Q4.mtp_X || !Q4.mtp_eh_in ||
        !Q4.sm_mid_f32 || !Q4.sm_mid_q8k || !Q4.sm_mid_q80 ||
        !Q4.sm_xq_h || !Q4.sm_xs_h || !Q4.sm_xm_h || !Q4.sm_xq_f || !Q4.sm_xs_f || !Q4.sm_xm_f ||
        !Q4.prev_top_ids || !Q4.prev_top_valid || !Q4.last_pred_ids || !Q4.last_pred_cnt ||
        !Q4.top_ids_buf || !Q4.top_wts_buf || !Q4.npu_etok || !Q4.npu_ek || !Q4.npu_ewt ||
        !Q4.h_final_tmp || !Q4.mtp_e_tmp || !Q4.mtp_e_nrm || !Q4.mtp_h_nrm) {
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
            Q4.qsa_max_sel    = spec->idx_top_k + max_kpool;
            Q4.qsa_max_pools  = spec->idx_top_k / min_kpool;
            Q4.qsa_scores_cap = (tmax / min_kpool) + 4;
            Q4.qsa_sel_cells  = (int32_t *)v2_aligned_alloc((size_t)Q4.max_pf * (size_t)Q4.qsa_max_sel * sizeof(int32_t));
            Q4.qsa_sel_cnt    = (int32_t *)v2_aligned_alloc((size_t)Q4.max_pf * sizeof(int32_t));
            Q4.qsa_scores     = (float   *)v2_aligned_alloc((size_t)Q4.qsa_scores_cap * sizeof(float));
            Q4.qsa_h_vals     = (float   *)v2_aligned_alloc((size_t)V2_MAX_THREADS * (size_t)(Q4.qsa_max_pools > 0 ? Q4.qsa_max_pools : 1) * sizeof(float));
            Q4.qsa_h_ids      = (int32_t *)v2_aligned_alloc((size_t)V2_MAX_THREADS * (size_t)(Q4.qsa_max_pools > 0 ? Q4.qsa_max_pools : 1) * sizeof(int32_t));
            if (!Q4.qsa_sel_cells || !Q4.qsa_sel_cnt || !Q4.qsa_scores || !Q4.qsa_h_vals || !Q4.qsa_h_ids) {
                goto fail;
            }
        }
    }

    Q4.active = 1;
    tripi_v2_q4_reset_kv();
    return 0;

fail:
    q4_free_partial();
    return -1;
}

void tripi_v2_q4_free(void) {
    if (!Q4.active) return;
    q4_free_partial();
}

int tripi_v2_q4_set_lora(const TriPiLoraSpec *spec) {
    if (!Q4.active) return -1;
    if (!spec || spec->nl <= 0 || !spec->layers) { v2_lora_rt_free(&Q4.lora); return 0; }
    if (spec->nl > Q4.spec.nl) return -1;
    const TriPiQ4Spec *qs = &Q4.spec;
    const int q_dim  = qs->NH * qs->HD, kv_dim = qs->NKV * qs->HD;
    const int gdn_c  = 2 * qs->gdn_nk * qs->gdn_dk + qs->gdn_nv * qs->gdn_dv;
    const int gdn_z  = qs->gdn_nv * qs->gdn_dv;
    for (int l = 0; l < spec->nl; l++) {
        const TriPiQ4Layer *ql = &Q4.layers[l];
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
    return v2_lora_rt_init(&Q4.lora, spec, Q4.spec.nl);
}

int tripi_v2_q4_set_lora_scale(float scale_mult) {
    if (!Q4.active) return -1;
    return v2_lora_rt_set_scale(&Q4.lora, scale_mult);
}

void tripi_v2_q4_reset_kv(void) {
    if (!Q4.active) return;
    Q4.gdn_spec_active = 0;
    Q4.gdn_spec_written = 0;
    Q4.in_verify = 0;
    Q4.spec_capture = 0;
    Q4.next_verify_keep_rows = 0;
    Q4.spec_keep_rows = 0;
    Q4.spec_exact_replay = 0;
    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    for (int l = 0; l < n_all; l++) {
        if (Q4.conv_state[l]) memset(Q4.conv_state[l], 0, (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float));
        if (Q4.gdn_state[l])  memset(Q4.gdn_state[l],  0, (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float));
        if (Q4.idx_k_raw[l])  memset(Q4.idx_k_raw[l],  0, (size_t)Q4_IDX_RAW_RING * (size_t)s->idx_hd * sizeof(float));
    }
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    memset(Q4.ple_conv_state, 0, (size_t)ple_hist * s->HC * s->H * sizeof(float));
    for (int i = 0; i < s->tmax; i++) Q4.tok_hist[i] = -1;
}

static inline void q4_forward_chunk(const int32_t *ids, int n, int pos0) {
    q4_forward_chunk_ex(ids, NULL, n, pos0);
}

int32_t tripi_v2_q4_prefill_embeds(const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_final_opt, int do_head) {
    const TriPiQ4Spec *s = &Q4.spec;
    if (!Q4.active || n <= 0 || pos0 < 0 || pos0 + n > s->tmax) {
        Q4.last_io_error = -2;
        return -1;
    }
    Q4.last_io_error = 0;
    int done = 0, last_cur = 0;
    while (done < n) {
        int cur = (n - done > Q4.max_pf) ? Q4.max_pf : (n - done);
        q4_forward_chunk_ex(ids ? (ids + done) : NULL, embeds ? (embeds + (size_t)done * s->H) : NULL, cur, pos0 + done);
        done += cur;
        last_cur = cur;
    }
    float *h_final = Q4.h_final_tmp;
    const float *x_last = Q4.X_buf + (size_t)(last_cur - 1) * (s->HC * s->H);
    q4_collapse_head_rows(x_last, 1, h_final);
    if (out_h_final_opt) memcpy(out_h_final_opt, h_final, (size_t)s->H * sizeof(float));
    if (!do_head) return -1;
    return v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_final, 0, s->vocab, NULL, NULL);
}

int32_t tripi_v2_q4_prefill(const int32_t *ids, int n, int pos0, float *out_h_final_opt, int do_head) {
    return tripi_v2_q4_prefill_embeds(ids, NULL, n, pos0, out_h_final_opt, do_head);
}

int32_t tripi_v2_q4_step(int32_t tok, int pos, float *out_h_final_opt, int head_r0, int head_r1, float *out_best_val) {
    const TriPiQ4Spec *s = &Q4.spec;
    if (!Q4.active || pos < 0 || pos >= s->tmax) {
        Q4.last_io_error = -2;
        return -1;
    }
    Q4.last_io_error = 0;
    const uint64_t par0 = atomic_load_explicit(&g_v2_par_calls, memory_order_relaxed);
    q4_forward_chunk(&tok, 1, pos);
    float *h_final = Q4.h_final_tmp;
    q4_collapse_head_rows(Q4.X_buf, 1, h_final);
    if (out_h_final_opt) memcpy(out_h_final_opt, h_final, (size_t)s->H * sizeof(float));
    int32_t next_id = (head_r1 < 0) ? -1 : v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_final, head_r0, head_r1, out_best_val, NULL);
    if (v2_par_stats_enabled()) {
        static _Atomic int par_logged = 0;
        if (atomic_fetch_add_explicit(&par_logged, 1, memory_order_relaxed) < 3) {
            const uint64_t par1 = atomic_load_explicit(&g_v2_par_calls, memory_order_relaxed);
            fprintf(stderr, "[par-stats] q4_step pos=%d nt=%d nl=%d HC=%d LR=%d v2_parallel_calls=%llu\n",
                    pos, v2_pool_active_nt(), s->nl, s->HC, s->HC_LR, (unsigned long long)(par1 - par0));
        }
    }
    return next_id;
}

void tripi_v2_q4_body_step(int32_t tok, int pos, float *out_h_final, float *out_h_nextn_opt) {
    const TriPiQ4Spec *s = &Q4.spec;
    if (!Q4.active || pos < 0 || pos >= s->tmax) {
        Q4.last_io_error = -2;
        return;
    }
    Q4.last_io_error = 0;
    const uint64_t par0 = atomic_load_explicit(&g_v2_par_calls, memory_order_relaxed);
    q4_forward_chunk(&tok, 1, pos);
    if (v2_par_stats_enabled()) {
        static _Atomic int par_logged = 0;
        if (atomic_fetch_add_explicit(&par_logged, 1, memory_order_relaxed) < 3) {
            const uint64_t par1 = atomic_load_explicit(&g_v2_par_calls, memory_order_relaxed);
            fprintf(stderr, "[par-stats] q4_body_step pos=%d nt=%d nl=%d HC=%d LR=%d v2_parallel_calls=%llu\n",
                    pos, v2_pool_active_nt(), s->nl, s->HC, s->HC_LR, (unsigned long long)(par1 - par0));
        }
    }
    if (out_h_nextn_opt) memcpy(out_h_nextn_opt, Q4.X_buf, (size_t)s->HC * s->H * sizeof(float));
    if (out_h_final) q4_collapse_head_rows(Q4.X_buf, 1, out_h_final);
}

void tripi_v2_q4_head_slice(const float *h_final, int r0, int r1, float *out_val, int32_t *out_id) {
    const TriPiQ4Spec *s = &Q4.spec;
    *out_id = v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_final, r0, r1, out_val, NULL);
}

void tripi_v2_q4_head_batch_slice(const float *h_all, int M_tok, int r0, int r1, float *out_vals, int32_t *out_ids) {
    const TriPiQ4Spec *s = &Q4.spec;
    v2_run_head_batch_argmax_slice(s->output_w, s->output_type, s->vocab, s->H, h_all, M_tok, r0, r1, out_vals, out_ids);
}

void tripi_v2_q4_logits(const float *h_final, float *out_logits) {
    const TriPiQ4Spec *s = &Q4.spec;
    v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_final, 0, s->vocab, NULL, out_logits);
}

void tripi_v2_q4_get_h_nextn(int row, float *out_8192) {
    if (!Q4.active || !out_8192) return;
    if (row < 0) row = Q4.last_n - 1;
    if (row < 0) row = 0;
    memcpy(out_8192, Q4.X_buf + (size_t)row * (Q4.spec.HC * Q4.spec.H), (size_t)Q4.spec.HC * Q4.spec.H * sizeof(float));
}

// ----------------------------------------------------------------------------
// Speculative Verification + Watch Your Norms + Aux Capture + Lossless Rollback
// ----------------------------------------------------------------------------
void tripi_v2_q4_set_routing(int topk_override, int wyn_mode, float global_alpha) {
    Q4.topk_override = topk_override;
    Q4.wyn_mode = wyn_mode;
    Q4.global_alpha = global_alpha;
}

void tripi_v2_q4_set_aux_layers(const int32_t *layer_ids, int n_aux) {
    if (!Q4.active) return;
    if (n_aux < 0) n_aux = 0;
    if (n_aux > 16) n_aux = 16;
    Q4.n_aux = n_aux;
    for (int i = 0; i < n_aux; i++) Q4.aux_layers[i] = layer_ids[i];
    if (n_aux > 0 && !Q4.aux_buf) {
        Q4.aux_buf = (float *)v2_aligned_alloc((size_t)Q4.max_pf * 16 * Q4.spec.H * sizeof(float));
    }
}

int tripi_v2_q4_get_aux(float *out_aux, int n_rows) {
    if (!Q4.active || Q4.n_aux <= 0 || !Q4.aux_buf || n_rows <= 0) return 0;
    if (n_rows > Q4.max_pf) n_rows = Q4.max_pf;
    memcpy(out_aux, Q4.aux_buf, (size_t)n_rows * Q4.n_aux * Q4.spec.H * sizeof(float));
    return n_rows;
}

void tripi_v2_q4_set_next_verify_keep_rows(int keep_rows) {
    if (!Q4.active) return;
    if (keep_rows >= 2) {
        Q4.next_verify_keep_rows = keep_rows;
    } else if (keep_rows < 0) {
        Q4.next_verify_keep_rows = TRIPI_SPEC_MOE_KEEP_EXACT_REPLAY;
    } else {
        Q4.next_verify_keep_rows = 0;
    }
}

void tripi_v2_q4_verify_batch(const int32_t *ids, int M_tok, int pos0, int32_t *out_argmax, float *out_h_final_opt) {
    const TriPiQ4Spec *s = &Q4.spec;
    int req_keep = Q4.next_verify_keep_rows;
    Q4.next_verify_keep_rows = 0;
    if (!Q4.active || M_tok <= 0 || M_tok > 16 || pos0 < 0 || pos0 + M_tok > s->tmax) {
        Q4.last_io_error = -2;
        Q4.spec_keep_rows = 0;
        Q4.spec_exact_replay = 0;
        if (out_argmax && M_tok > 0) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    Q4.last_io_error = 0;
    Q4.spec_capture = 1;
    Q4.in_verify = 1;
    Q4.spec_exact_replay = (req_keep < 0) ? 1 : 0;
    Q4.spec_keep_rows = (s->NE > 0 && req_keep >= 2 && req_keep < M_tok) ? req_keep : 0;
    q4_forward_chunk(ids, M_tok, pos0);
    Q4.spec_keep_rows = 0;
    Q4.spec_exact_replay = 0;
    Q4.in_verify = 0;
    Q4.spec_capture = 0;
    if (Q4.last_io_error != 0) {
        if (out_argmax) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    float *h_all = (float *)v2_aligned_alloc((size_t)M_tok * s->H * sizeof(float));
    if (!h_all) {
        Q4.last_io_error = -12;
        if (out_argmax) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    q4_collapse_head_rows(Q4.X_buf, M_tok, h_all);
    if (out_h_final_opt) memcpy(out_h_final_opt, h_all, (size_t)M_tok * s->H * sizeof(float));
    if (out_argmax) {
        v2_run_head_batch_argmax(s->output_w, s->output_type, s->vocab, s->H, h_all, M_tok, out_argmax);
    }
    free(h_all);
}

void tripi_v2_q4_snapshot_state(void) {
    if (!Q4.active) return;
    const TriPiQ4Spec *s = &Q4.spec;
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    for (int l = 0; l < s->nl; l++) {
        if (Q4.conv_state[l] && Q4.conv_snap[l]) {
            // Zero-copy GDN double-buffering: keep gdn_state immutable during verify!
            memcpy(Q4.conv_snap[l], Q4.conv_state[l], (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float));
        }
    }
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    memcpy(Q4.ple_conv_snap, Q4.ple_conv_state, (size_t)ple_hist * s->HC * s->H * sizeof(float));
    Q4.gdn_spec_active = 1;
    Q4.gdn_spec_written = 0;
}

void tripi_v2_q4_restore_state(void) {
    if (!Q4.active) return;
    const TriPiQ4Spec *s = &Q4.spec;
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    for (int l = 0; l < s->nl; l++) {
        if (Q4.conv_state[l] && Q4.conv_snap[l]) {
            memcpy(Q4.conv_state[l], Q4.conv_snap[l], (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float));
            if (!Q4.gdn_spec_active) {
                memcpy(Q4.gdn_state[l], Q4.gdn_snap[l], (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float));
            }
        }
    }
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    memcpy(Q4.ple_conv_state, Q4.ple_conv_snap, (size_t)ple_hist * s->HC * s->H * sizeof(float));
    Q4.gdn_spec_written = 0;
    Q4.next_verify_keep_rows = 0;
    Q4.spec_keep_rows = 0;
    Q4.spec_exact_replay = 0;
}

typedef struct {
    int n_acc, NK, NV, DK, DV, C;
    _Atomic int next_job;
    int n_gdn;
    int gdn_layers[64];
} Q4GdnReplayCtx;

static void q4_gdn_replay_task(int tid, int nt, void *p) {
    Q4GdnReplayCtx *c = (Q4GdnReplayCtx *)p;
    const int n = c->n_acc, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const int total = c->n_gdn * NV;
    (void)tid; (void)nt;
    while (1) {
        int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
        if (job >= total) break;
        int l = c->gdn_layers[job / NV];
        int hv = job % NV;
        int hk = hv % NK;
        const TriPiQ4Layer *L = &Q4.layers[l];
        float *S = Q4.gdn_state[l] + (size_t)hv * DV * DK;
        const float a_val = L->ssm_a[hv], dt_b = L->ssm_dt_bias[hv];
        for (int t = 0; t < n; t++) {
            const float alp = Q4.spec_gdn_alpha[l][(size_t)t * NV + hv] + dt_b;
            const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
            const float decay  = expf(a_val * sp);
            const float beta_v = 1.0f / (1.0f + expf(-Q4.spec_gdn_beta[l][(size_t)t * NV + hv]));
            const float *k = Q4.spec_gdn_qkv[l] + (size_t)t * C + (size_t)(NK + hk) * DK;
            const float *v = Q4.spec_gdn_qkv[l] + (size_t)t * C + (size_t)(2 * NK * DK) + (size_t)hv * DV;
            const float32x4_t vdec = vdupq_n_f32(decay);
            for (int j = 0; j < DV; j++) {
                float *sr = S + (size_t)j * DK;
                float32x4_t sk = vdupq_n_f32(0.0f);
                for (int i = 0; i < DK; i += 4) sk = vfmaq_f32(sk, vld1q_f32(sr + i), vld1q_f32(k + i));
                const float delta = (v[j] - decay * vaddvq_f32(sk)) * beta_v;
                const float32x4_t vd = vdupq_n_f32(delta);
                for (int i = 0; i < DK; i += 4) {
                    vst1q_f32(sr + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr + i), vdec), vd, vld1q_f32(k + i)));
                }
            }
        }
    }
}

void tripi_v2_q4_commit_spec_state(const int32_t *accepted_ids, int pos0, int n_acc, int M_verified) {
    if (!Q4.active) return;
    (void)accepted_ids;
    const TriPiQ4Spec *s = &Q4.spec;
    if (n_acc >= M_verified) {
        if (Q4.gdn_spec_active && Q4.gdn_spec_written) {
            for (int l = 0; l < s->nl; l++) {
                if (Q4.gdn_state[l] && Q4.gdn_snap[l]) {
                    float *tmp = Q4.gdn_state[l];
                    Q4.gdn_state[l] = Q4.gdn_snap[l];
                    Q4.gdn_snap[l] = tmp;
                }
            }
        }
        Q4.gdn_spec_active = 0;
        Q4.gdn_spec_written = 0;
        return;
    }
    tripi_v2_q4_restore_state();
    Q4.gdn_spec_active = 0;
    Q4.gdn_spec_written = 0;
    // Clear rejected tail token history entries
    for (int t = n_acc; t < M_verified; t++) {
        if (pos0 + t < s->tmax) Q4.tok_hist[pos0 + t] = -1;
    }
    if (n_acc <= 0) return;

    // 1. Replay PLE dilated conv state ([9, 8192]) for exact n_acc tokens (~0.05 ms!)
    const int D = s->HC * s->H;
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    for (int t = 0; t < n_acc; t++) {
        memmove(Q4.ple_conv_state, Q4.ple_conv_state + D, (size_t)(ple_hist - 1) * D * sizeof(float));
        memcpy(Q4.ple_conv_state + (size_t)(ple_hist - 1) * D, Q4.spec_ple_norm + (size_t)t * D, (size_t)D * sizeof(float));
    }

    // 2. Replay GDN conv state + S matrices across all 30 GDN layers using cached projections (~1.5 ms!)
    const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV;
    Q4GdnReplayCtx rc;
    rc.n_acc = n_acc; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.n_gdn = 0;
    for (int l = 0; l < s->nl; l++) {
        if (Q4.layers[l].is_recr) {
            for (int t = 0; t < n_acc; t++) {
                memmove(Q4.conv_state[l], Q4.conv_state[l] + gdn_c, (size_t)2 * gdn_c * sizeof(float));
                memcpy(Q4.conv_state[l] + (size_t)2 * gdn_c, Q4.spec_conv_in[l] + (size_t)t * gdn_c, (size_t)gdn_c * sizeof(float));
            }
            rc.gdn_layers[rc.n_gdn++] = l;
        }
    }
    atomic_store(&rc.next_job, 0);
    v2_parallel(q4_gdn_replay_task, &rc);
}

// ----------------------------------------------------------------------------
// Native Built-In MTP (blk.40) Speculative Drafter (qwen4exp.cpp:591-684)
// ----------------------------------------------------------------------------
void tripi_v2_q4_mtp_reset(void) {
    if (!Q4.active || !Q4.spec.has_mtp) return;
    const TriPiQ4Spec *s = &Q4.spec;
    const int il = s->nl;
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, Q4.kv_type);
    if (Q4.k_cache && Q4.k_cache[il]) memset(Q4.k_cache[il], 0, (size_t)s->tmax * kv_rb);
    if (Q4.v_cache && Q4.v_cache[il]) memset(Q4.v_cache[il], 0, (size_t)s->tmax * kv_rb);
    if (Q4.idx_k_raw && Q4.idx_k_raw[il]) {
        memset(Q4.idx_k_raw[il], 0, (size_t)Q4_IDX_RAW_RING * (size_t)s->idx_hd * sizeof(float));
    }
    if (Q4.idx_k_pool && Q4.idx_k_pool[il]) {
        const int n_all = s->nl + (s->has_mtp ? 1 : 0);
        const int kp_div = q4_spec_layer_kpool(s, Q4.layers, n_all, il);
        memset(Q4.idx_k_pool[il], 0, (size_t)(s->tmax / kp_div + 2) * (size_t)s->idx_hd * sizeof(float));
    }
}

static void q4_mtp_forward_batch(const int32_t *toks, const float *h_in_rows, int n, int pos0, int kv_only) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int il = s->nl; // 40
    const TriPiQ4Layer *L = &Q4.layers[il];
    const int H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk();
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    // 1. Build eh_in = [enorm(tok_embd) ; hnorm(h_in)_s] for all n * HC rows
    float *e_tmp = Q4.mtp_e_tmp;
    float *e_nrm = Q4.mtp_e_nrm;
    float *h_nrm = Q4.mtp_h_nrm;
    for (int t = 0; t < n; t++) {
        tripi_dequant_row(s->tok_embd + (size_t)toks[t] * emb_rb, s->tok_embd_type, H, e_tmp);
        v2_rmsnorm(e_tmp, s->mtp_enorm, H, s->eps, e_nrm);
        // Single 8192-wide RMSNorm over the whole HC*H trunk residual (qwen4exp.cpp:330 & 643!)
        v2_rmsnorm(h_in_rows + (size_t)t * D, s->mtp_hnorm, D, s->eps, h_nrm);
        for (int st = 0; st < HC; st++) {
            float *dst = Q4.mtp_eh_in + ((size_t)t * HC + st) * (2 * H);
            memcpy(dst,     e_nrm,               (size_t)H * sizeof(float));
            memcpy(dst + H, h_nrm + (size_t)st * H, (size_t)H * sizeof(float));
        }
    }

    // 2. eh_proj: [n * HC, 2 * H] -> Q4.mtp_X [n, HC * H]
    v2_linear_batch(s->mtp_eh_proj, s->t_mtp_eh_proj, H, 2 * H, n * HC, Q4.mtp_eh_in, Q4.mtp_X, H);

    // 3. blk.40 HC Attn + QSA Full Attention (or KV-only when priming/refreshing!)
    q4_hc_mix(Q4.mtp_X, n, L->hc_attn_norm, L->hc_attn_di, L->t_hc_attn_di,
              L->hc_attn_down, L->t_hc_attn_down, L->hc_attn_inject, L->t_hc_attn_inject,
              L->hc_attn_up, L->t_hc_attn_up, 1, Q4.h_buf, Q4.hc_inj);
    if (kv_only) {
        q4_run_qsa_kv_only(il, L, Q4.h_buf, n, pos0);
        return;
    }
    q4_run_qsa_layer(il, L, Q4.h_buf, n, pos0, Q4.o_buf);
    q4_hc_combine(Q4.mtp_X, Q4.o_buf, Q4.hc_inj, n);

    // 4. blk.40 HC FFN + 256E MoE + Shared Expert + HC Combine
    q4_hc_mix(Q4.mtp_X, n, L->hc_ffn_norm, L->hc_ffn_di, L->t_hc_ffn_di,
              L->hc_ffn_down, L->t_hc_ffn_down, L->hc_ffn_inject, L->t_hc_ffn_inject,
              L->hc_ffn_up, L->t_hc_ffn_up, 1, Q4.h_buf, Q4.hc_inj);
    int32_t *top_ids = Q4.top_ids_buf;
    float   *top_wts = Q4.top_wts_buf;
    if (!top_ids || !top_wts || n * TOPK > Q4.max_pf * 32) { Q4.last_io_error = -ENOMEM; return; }
    q4_route_tokens(L, Q4.h_buf, n, top_ids, top_wts);
    memset(Q4.moe_out, 0, (size_t)n * H * sizeof(float));
    q4_run_moe_experts(L, Q4.h_buf, n, top_ids, top_wts, 0, s->NE, Q4.moe_out);
    q4_add_shared_expert(L, Q4.h_buf, n, Q4.moe_out);
    q4_hc_combine(Q4.mtp_X, Q4.moe_out, Q4.hc_inj, n);
}

void tripi_v2_q4_mtp_feed_batch(const int32_t *toks, const float *h_nextn_rows, int n, int pos0) {
    if (!Q4.active || !Q4.spec.has_mtp || n <= 0) return;
    const float *src = h_nextn_rows ? h_nextn_rows : Q4.X_buf;
    int done = 0;
    const int D = Q4.spec.HC * Q4.spec.H;
    while (done < n) {
        int cur = (n - done > 128) ? 128 : (n - done);
        q4_mtp_forward_batch(toks + done, src + (size_t)done * D, cur, pos0 + done, 1);
        done += cur;
    }
}

int32_t tripi_v2_q4_mtp_step_ex(
    int32_t tok, int pos, const float *h_in_8192,
    float *out_h_next_8192, float *out_h_final_opt,
    int head_r0, int head_r1, float *out_best_val, float *out_margin
) {
    if (out_best_val) *out_best_val = -3.4e38f;
    if (out_margin) *out_margin = NAN;
    if (!Q4.active || !Q4.spec.has_mtp) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    const float *hin = h_in_8192 ? h_in_8192 : Q4.X_buf;
    q4_mtp_forward_batch(&tok, hin, 1, pos, 0);
    if (out_h_next_8192) memcpy(out_h_next_8192, Q4.mtp_X, (size_t)s->HC * s->H * sizeof(float));
    float *h_final = Q4.h_final_tmp;
    q4_hc_mix(Q4.mtp_X, 1, s->mtp_hc_head_norm, NULL, 0, s->mtp_hc_head_down, s->t_mtp_hc_head_down,
              NULL, 0, s->mtp_hc_head_up, s->t_mtp_hc_head_up, 0, h_final, NULL);
    if (out_h_final_opt) memcpy(out_h_final_opt, h_final, (size_t)s->H * sizeof(float));
    if (head_r1 < 0) return -1;
    return v2_run_head_slice_ex(s->output_w, s->output_type, s->vocab, s->H, h_final, head_r0, head_r1, out_best_val, out_margin, NULL);
}

int32_t tripi_v2_q4_mtp_step(
    int32_t tok, int pos, const float *h_in_8192,
    float *out_h_next_8192, float *out_h_final_opt,
    int head_r0, int head_r1, float *out_best_val
) {
    return tripi_v2_q4_mtp_step_ex(tok, pos, h_in_8192, out_h_next_8192, out_h_final_opt, head_r0, head_r1, out_best_val, NULL);
}

// ----------------------------------------------------------------------------
// Zhouyi V3 NPU 3-Way Heterogeneous Partial-Expert Prefill Bridge for Qwen4!
// ----------------------------------------------------------------------------
void tripi_v2_q4_embed_batch(const int32_t *ids, int n, int pos0) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, HC = s->HC, D = HC * H;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    for (int t = 0; t < n; t++) {
        if (pos0 + t < s->tmax) Q4.tok_hist[pos0 + t] = ids[t];
        float *x0 = Q4.X_buf + (size_t)t * D;
        tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H, x0);
        for (int st = 1; st < HC; st++) memcpy(x0 + (size_t)st * H, x0, (size_t)H * sizeof(float));
    }
    Q4.last_n = n;
}

void tripi_v2_q4_embed_override(const int32_t *ids, const float *embeds, int n, int pos0) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, HC = s->HC, D = HC * H;
    for (int t = 0; t < n; t++) {
        if (pos0 + t < s->tmax) Q4.tok_hist[pos0 + t] = ids ? ids[t] : 0;
        float *x0 = Q4.X_buf + (size_t)t * D;
        memcpy(x0, embeds + (size_t)t * H, (size_t)H * sizeof(float));
        for (int st = 1; st < HC; st++) memcpy(x0 + (size_t)st * H, x0, (size_t)H * sizeof(float));
    }
    Q4.last_n = n;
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
    size_t off = (size_t)t0 * c->H;
    size_t nbytes = (size_t)(t1 - t0) * c->H * sizeof(float);
    memcpy(c->dst + off, c->src + off, nbytes);
    uintptr_t a = (uintptr_t)(c->dst + off) & ~(uintptr_t)63;
    uintptr_t end = ((uintptr_t)(c->dst + off) + nbytes + 63) & ~(uintptr_t)63;
    for (; a < end; a += 64) __asm__ volatile("dc cvac, %0" :: "r"(a) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

int tripi_v2_q4_cpu_layer_prep_npu_ex(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    const int32_t *s_ladder, int n_ladder,
    float *npu_hin_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts,
    TriPiNpuPrepTelemetry *tel_out
) {
    if (tel_out) memset(tel_out, 0, sizeof(*tel_out));
    const TriPiQ4Spec *s = &Q4.spec;
    const TriPiQ4Layer *L = &Q4.layers[layer];
    const int H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk();

    // Optional DFlash2 aux stream-mean capture
    if (Q4.n_aux > 0 && Q4.aux_buf) {
        for (int ai = 0; ai < Q4.n_aux; ai++) {
            if (Q4.aux_layers[ai] == layer) {
                const float inv_hc = 1.0f / (float)HC;
                for (int t = 0; t < n; t++) {
                    const float *Xt = Q4.X_buf + (size_t)t * D;
                    float *dst = Q4.aux_buf + ((size_t)t * Q4.n_aux + ai) * H;
                    for (int j = 0; j < H; j++) {
                        float sm = Xt[j];
                        for (int st = 1; st < HC; st++) sm += Xt[(size_t)st * H + j];
                        dst[j] = sm * inv_hc;
                    }
                }
            }
        }
    }

    if (L->is_ple) q4_ple_apply(L, Q4.X_buf, n, pos0);

    const uint8_t *adi = q4_use_pf(n, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->hc_attn_di_pf : L->hc_attn_di;
    const int     tadi = q4_use_pf(n, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->t_hc_attn_di_pf : L->t_hc_attn_di;
    const uint8_t *aup = q4_use_pf(n, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->hc_attn_up_pf : L->hc_attn_up;
    const int     taup = q4_use_pf(n, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->t_hc_attn_up_pf : L->t_hc_attn_up;
    q4_hc_mix(Q4.X_buf, n, L->hc_attn_norm, adi, tadi, L->hc_attn_down, L->t_hc_attn_down,
              L->hc_attn_inject, L->t_hc_attn_inject, aup, taup, 1, Q4.h_buf, Q4.hc_inj);

    if (L->is_recr) q4_run_gdn_layer(layer, L, Q4.h_buf, n, pos0, Q4.o_buf);
    else            q4_run_qsa_layer(layer, L, Q4.h_buf, n, pos0, Q4.o_buf);
    q4_hc_combine(Q4.X_buf, Q4.o_buf, Q4.hc_inj, n);

    // Pre-FFN HC mix -> Q4.h_buf (pre-normed MoE input!) & Q4.hc_inj (saved for merge!)
    const uint8_t *fdi = q4_use_pf(n, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->hc_ffn_di_pf : L->hc_ffn_di;
    const int     tfdi = q4_use_pf(n, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->t_hc_ffn_di_pf : L->t_hc_ffn_di;
    const uint8_t *fup = q4_use_pf(n, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->hc_ffn_up_pf : L->hc_ffn_up;
    const int     tfup = q4_use_pf(n, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->t_hc_ffn_up_pf : L->t_hc_ffn_up;
    q4_hc_mix(Q4.X_buf, n, L->hc_ffn_norm, fdi, tfdi, L->hc_ffn_down, L->t_hc_ffn_down,
              L->hc_ffn_inject, L->t_hc_ffn_inject, fup, tfup, 1, Q4.h_buf, Q4.hc_inj);

    q4_route_tokens(L, Q4.h_buf, n, out_top_ids, out_top_wts);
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
    int s_bucket = v2_pick_ladder_bucket(s_ladder, n_ladder, s_run, SMAX);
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

    // Copy pre-normed Q4.h_buf -> npu_hin_va + clean cache in parallel across A720 cores!
    {
        Q4HinCleanCtx hc = { npu_hin_va, Q4.h_buf, n, H };
        if (n >= 8 && P.nt > 1) v2_parallel(q4_hin_clean_task, &hc);
        else q4_hin_clean_task(0, 1, &hc);
    }

    off[0] = 0;
    for (int e = 0; e < split_e; e++) off[e + 1] = off[e] + counts[e];
    memcpy(cur, off, (size_t)split_e * sizeof(int32_t));
    int32_t *etok = Q4.npu_etok;
    int32_t *ek   = Q4.npu_ek;
    float   *ewt  = Q4.npu_ewt;
    if (!etok || !ek || !ewt || tot_npu > Q4.max_pf * 32) return -1;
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
            int32_t *st = npu_tok_va  + (size_t)slot * ER;
            float   *sw = npu_wrow_va + (size_t)slot * ER;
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
        int32_t *st = npu_tok_va  + (size_t)s2 * ER;
        float   *sw = npu_wrow_va + (size_t)s2 * ER;
        for (int j = 0; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
        npu_sg_va[s2] = 0; npu_sd_va[s2] = 0;
    }
    tripi_v2_npu_clean(npu_tok_va,  (size_t)s_clean * ER * sizeof(int32_t));
    tripi_v2_npu_clean(npu_wrow_va, (size_t)s_clean * ER * sizeof(float));
    tripi_v2_npu_clean(npu_sg_va,   (size_t)s_clean * sizeof(int32_t));
    tripi_v2_npu_clean(npu_sd_va,   (size_t)s_clean * sizeof(int32_t));
    tripi_v2_npu_clean(npu_ent_va,  (size_t)n * TOPK * sizeof(int32_t));
    return s_run;
}

int tripi_v2_q4_cpu_layer_prep_npu(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    float *npu_hin_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
) {
    return tripi_v2_q4_cpu_layer_prep_npu_ex(
        layer, n, pos0, split_e, ER, SMAX, Sg, Sd, zero_row,
        NULL, 0, npu_hin_va,
        npu_tok_va, npu_sg_va, npu_sd_va, npu_ent_va, npu_wrow_va,
        out_top_ids, out_top_wts, NULL
    );
}

void tripi_v2_q4_run_cpu_exps_cur(int layer, int n, const int32_t *top_ids, const float *top_wts, int exp_lo, int exp_hi) {
    const TriPiQ4Layer *L = &Q4.layers[layer];
    const int H = Q4.spec.H;
    if (Q4.stream_store != NULL || !L->wgate_exps || !L->wup_exps || !L->wdown_exps) {
        Q4.last_io_error = -7;
        memset(Q4.moe_out, 0, (size_t)n * H * sizeof(float));
        return;
    }
    int gpu_sh = (Q4.gpu_sh_submit && Q4.gpu_sh_wait_add && L->shexp_ff > 0 &&
                  layer < Q4.spec.nl && n >= Q4.gpu_sh_min_m && n <= Q4.gpu_sh_max_m &&
                  Q4.gpu_sh_submit(layer, Q4.h_buf, n) == 0);
    memset(Q4.moe_out, 0, (size_t)n * H * sizeof(float));
    if (exp_lo < exp_hi) {
        q4_run_moe_experts(L, Q4.h_buf, n, top_ids, top_wts, exp_lo, exp_hi, Q4.moe_out);
    }
    if (gpu_sh) {
        if (Q4.gpu_sh_wait_add(n, Q4.moe_out) != 0) {
            fprintf(stderr, "tripi_qwen4: GPU shared-expert wait failed; disabling GPU shared-expert and falling back to CPU\n");
            Q4.gpu_sh_submit   = NULL;
            Q4.gpu_sh_wait_add = NULL;
            q4_add_shared_expert(L, Q4.h_buf, n, Q4.moe_out);
        }
    } else {
        q4_add_shared_expert(L, Q4.h_buf, n, Q4.moe_out);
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
    if (c->npu_delta) {
        const float *dp = c->npu_delta + (size_t)t0 * H;
        size_t nbytes = (size_t)(t1 - t0) * H * sizeof(float);
        uintptr_t a = (uintptr_t)dp & ~(uintptr_t)63;
        uintptr_t end = ((uintptr_t)dp + nbytes + 63) & ~(uintptr_t)63;
        for (; a < end; a += 64) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
    }
    for (int t = t0; t < t1; t++) {
        float *Xt = c->X + (size_t)t * D;
        const float *mt = c->moe_out + (size_t)t * H;
        const float *dt = c->npu_delta ? (c->npu_delta + (size_t)t * H) : NULL;
        const float *it = c->inj + (size_t)t * HC;
        if (HC == 4 && dt) {
            float *X0 = Xt + (size_t)0 * H, *X1 = Xt + (size_t)1 * H;
            float *X2 = Xt + (size_t)2 * H, *X3 = Xt + (size_t)3 * H;
            float32x4_t w0 = vdupq_n_f32(it[0]), w1 = vdupq_n_f32(it[1]);
            float32x4_t w2 = vdupq_n_f32(it[2]), w3 = vdupq_n_f32(it[3]);
            for (int j = 0; j < H; j += 4) {
                float32x4_t y = vaddq_f32(vld1q_f32(mt + j), vld1q_f32(dt + j));
                vst1q_f32(X0 + j, vfmaq_f32(vld1q_f32(X0 + j), y, w0));
                vst1q_f32(X1 + j, vfmaq_f32(vld1q_f32(X1 + j), y, w1));
                vst1q_f32(X2 + j, vfmaq_f32(vld1q_f32(X2 + j), y, w2));
                vst1q_f32(X3 + j, vfmaq_f32(vld1q_f32(X3 + j), y, w3));
            }
        } else {
            for (int s = 0; s < HC; s++) {
                float *Xs = Xt + (size_t)s * H;
                float32x4_t vw = vdupq_n_f32(it[s]);
                for (int j = 0; j < H; j += 4) {
                    float32x4_t y = dt ? vaddq_f32(vld1q_f32(mt + j), vld1q_f32(dt + j)) : vld1q_f32(mt + j);
                    vst1q_f32(Xs + j, vfmaq_f32(vld1q_f32(Xs + j), y, vw));
                }
            }
        }
    }
}

void tripi_v2_q4_merge_npu_delta(int n, const float *npu_delta_va) {
    Q4MergeNpuCtx mc = { Q4.X_buf, Q4.moe_out, npu_delta_va, Q4.hc_inj, n, Q4.spec.HC, Q4.spec.H };
    if (n >= 8 && P.nt > 1) v2_parallel(q4_merge_npu_task, &mc);
    else q4_merge_npu_task(0, 1, &mc);
}

void tripi_v2_q4_finish_chunk_head(int n, float *out_h_final, float *out_h_nextn_opt) {
    const TriPiQ4Spec *s = &Q4.spec;
    const float *x_last = Q4.X_buf + (size_t)(n - 1) * (s->HC * s->H);
    if (out_h_nextn_opt) memcpy(out_h_nextn_opt, x_last, (size_t)s->HC * s->H * sizeof(float));
    if (out_h_final) q4_collapse_head_rows(x_last, 1, out_h_final);
}

// ----------------------------------------------------------------------------
// Per-Session Exact Prefix State Cache & Continuous Batched B=1..8 Multi-Slot Engine
// (16 Slots: 0..7 prefix cache snapshots, 8..15 active batched decode slots!)
// ----------------------------------------------------------------------------
#define Q4_MAX_SLOTS 16
#define Q4_MAX_BATCH 8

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
    float   **idx_k_raw;
    float   **idx_k_pool;
    float   **conv_state;
    float   **gdn_state;
    float    *ple_conv_state;
    int32_t  *tok_hist;
    float    *last_h_nextn;
    // Lazy speculative rollback buffers (allocated ONLY on live decode slots with need_spec=1!)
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

static Q4StateSlot g_default_q4_slots[Q4_MAX_SLOTS];
static _Thread_local Q4StateSlot *g_cur_q4_slots = g_default_q4_slots;
#define Q4_SLOTS (g_cur_q4_slots)

TriPiV2Q4Ctx *tripi_v2_q4_ctx_create(void) {
    TriPiV2Q4Ctx *ctx = (TriPiV2Q4Ctx *)v2_aligned_calloc(sizeof(TriPiV2Q4Ctx));
    if (!ctx) return NULL;
    ctx->slots_buf = calloc(Q4_MAX_SLOTS, sizeof(Q4StateSlot));
    if (!ctx->slots_buf) {
        free(ctx);
        return NULL;
    }
    return ctx;
}

TriPiV2Q4Ctx *tripi_v2_q4_ctx_bind(TriPiV2Q4Ctx *ctx) {
    TriPiV2Q4Ctx *prev = (g_cur_q4_ctx == &g_default_q4_ctx) ? NULL : g_cur_q4_ctx;
    g_cur_q4_ctx   = ctx ? ctx : &g_default_q4_ctx;
    g_cur_ABUF     = &g_cur_q4_ctx->act_buf;
    g_cur_q4_slots = (ctx && ctx->slots_buf) ? (Q4StateSlot *)ctx->slots_buf : g_default_q4_slots;
    return prev;
}

void tripi_v2_q4_ctx_destroy(TriPiV2Q4Ctx *ctx) {
    if (!ctx) return;
    V2ActBuf *prev_abuf = g_cur_ABUF;
    TriPiV2Q4Ctx *prev = tripi_v2_q4_ctx_bind(ctx);
    tripi_v2_q4_free();
    tripi_v2_q4_ctx_bind(prev == ctx ? NULL : prev);
    if (prev_abuf && prev_abuf != &ctx->act_buf) {
        g_cur_ABUF = prev_abuf;
    }
    free(ctx->slots_buf);
    free(ctx);
}

static void q4_slot_free_spec(Q4StateSlot *sl) {
    for (int l = 0; l < sl->n_all; l++) {
        if (sl->conv_snap)      free(sl->conv_snap[l]);
        if (sl->gdn_snap)       free(sl->gdn_snap[l]);
        if (sl->spec_conv_in)   free(sl->spec_conv_in[l]);
        if (sl->spec_gdn_qkv)   free(sl->spec_gdn_qkv[l]);
        if (sl->spec_gdn_alpha) free(sl->spec_gdn_alpha[l]);
        if (sl->spec_gdn_beta)  free(sl->spec_gdn_beta[l]);
    }
    free(sl->conv_snap);      sl->conv_snap = NULL;
    free(sl->gdn_snap);       sl->gdn_snap = NULL;
    free(sl->spec_conv_in);   sl->spec_conv_in = NULL;
    free(sl->spec_gdn_qkv);   sl->spec_gdn_qkv = NULL;
    free(sl->spec_gdn_alpha); sl->spec_gdn_alpha = NULL;
    free(sl->spec_gdn_beta);  sl->spec_gdn_beta = NULL;
    free(sl->ple_conv_snap);  sl->ple_conv_snap = NULL;
    free(sl->spec_ple_norm);  sl->spec_ple_norm = NULL;
    free(sl->spec_h_nextn);   sl->spec_h_nextn = NULL;
    sl->has_spec = 0;
}

static void q4_slot_free_one(Q4StateSlot *sl) {
    if (!sl->valid && !sl->k_cache) return;
    for (int l = 0; l < sl->n_all; l++) {
        if (sl->k_cache)        free(sl->k_cache[l]);
        if (sl->v_cache)        free(sl->v_cache[l]);
        if (sl->idx_k_raw)      free(sl->idx_k_raw[l]);
        if (sl->idx_k_pool)     free(sl->idx_k_pool[l]);
        if (sl->conv_state)     free(sl->conv_state[l]);
        if (sl->gdn_state)      free(sl->gdn_state[l]);
    }
    free(sl->k_cache); free(sl->v_cache); free(sl->idx_k_raw); free(sl->idx_k_pool);
    free(sl->conv_state); free(sl->gdn_state);
    q4_slot_free_spec(sl);
    free(sl->ple_conv_state);
    free(sl->tok_hist); free(sl->last_h_nextn);
    memset(sl, 0, sizeof(*sl));
}

void tripi_v2_q4_slot_free_all(void) {
    for (int i = 0; i < Q4_MAX_SLOTS; i++) q4_slot_free_one(&Q4_SLOTS[i]);
}

static inline int q4_slot_pool_stride(void) {
    return (Q4.spec.idx_kpool > 0) ? Q4.spec.idx_kpool : 4;
}

static inline int q4_layer_pool_stride(int l) {
    const int n_all = Q4.spec.nl + (Q4.spec.has_mtp ? 1 : 0);
    return q4_spec_layer_kpool(&Q4.spec, Q4.layers, n_all, l);
}

static int q4_validate_batch_slots(int B, const int32_t *sids) {
    return v2_validate_batch_slots(B, Q4_MAX_BATCH, Q4_MAX_SLOTS, sids);
}

static int q4_slot_ensure_internal(int slot_id, int min_cap, int need_spec) {
    if (!Q4.active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    if (min_cap > s->tmax) return -2;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * s->ple_ngram * s->HC * s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * s->H * sizeof(float);

    Q4StateSlot *sl = &Q4_SLOTS[slot_id];
    int need_cap = (min_cap < 512) ? 512 : ((min_cap + 511) & ~511);
    if (need_cap > s->tmax) need_cap = s->tmax;

    if (!sl->k_cache || sl->n_all != n_all) {
        q4_slot_free_one(sl);
        sl->n_all = n_all;
        sl->k_cache    = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
        sl->v_cache    = (uint8_t **)calloc((size_t)n_all, sizeof(uint8_t *));
        sl->idx_k_raw  = (float   **)calloc((size_t)n_all, sizeof(float   *));
        sl->idx_k_pool = (float   **)calloc((size_t)n_all, sizeof(float   *));
        sl->conv_state = (float  **)calloc((size_t)n_all, sizeof(float  *));
        sl->gdn_state  = (float  **)calloc((size_t)n_all, sizeof(float  *));
        sl->ple_conv_state = (float *)v2_aligned_alloc(ple_sz);
        sl->last_h_nextn   = (float *)v2_aligned_alloc(hn_sz);
        if (!sl->k_cache || !sl->v_cache || !sl->idx_k_raw || !sl->idx_k_pool ||
            !sl->conv_state || !sl->gdn_state || !sl->ple_conv_state || !sl->last_h_nextn) {
            q4_slot_free_one(sl);
            return -3;
        }
        memset(sl->ple_conv_state, 0, ple_sz);
        memset(sl->last_h_nextn, 0, hn_sz);
        for (int l = 0; l < n_all; l++) {
            if (Q4.conv_state[l]) {
                sl->conv_state[l] = (float *)v2_aligned_alloc(conv_sz);
                if (!sl->conv_state[l]) { q4_slot_free_one(sl); return -3; }
                memset(sl->conv_state[l], 0, conv_sz);
            }
            if (Q4.gdn_state[l]) {
                sl->gdn_state[l] = (float *)v2_aligned_alloc(gdn_sz);
                if (!sl->gdn_state[l]) { q4_slot_free_one(sl); return -3; }
                memset(sl->gdn_state[l], 0, gdn_sz);
            }
        }
    }
    if (need_cap > sl->kv_cap) {
        const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, Q4.kv_type);
        const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * idx_hd * sizeof(float);
        const int keep_trunk = (sl->n_pos > 0 && sl->n_pos <= sl->kv_cap) ? sl->n_pos : 0;
        const int keep_mtp_raw = (sl->mtp_pos > sl->n_pos) ? sl->mtp_pos : sl->n_pos;
        const int keep_mtp = (keep_mtp_raw > 0 && keep_mtp_raw <= sl->kv_cap) ? keep_mtp_raw : keep_trunk;
        for (int l = 0; l < n_all; l++) {
            const int kp_div = q4_layer_pool_stride(l);
            const int keep = (l >= s->nl) ? keep_mtp : keep_trunk;
            const int keep_pool = keep / kp_div;
            if (Q4.k_cache[l]) {
                uint8_t *nk = (uint8_t *)v2_aligned_alloc((size_t)need_cap * kv_rb);
                uint8_t *nv = (uint8_t *)v2_aligned_alloc((size_t)need_cap * kv_rb);
                if (!nk || !nv) { free(nk); free(nv); return -4; }
                memset(nk, 0, (size_t)need_cap * kv_rb);
                memset(nv, 0, (size_t)need_cap * kv_rb);
                if (keep > 0 && sl->k_cache[l]) {
                    memcpy(nk, sl->k_cache[l], (size_t)keep * kv_rb);
                    memcpy(nv, sl->v_cache[l], (size_t)keep * kv_rb);
                }
                free(sl->k_cache[l]); sl->k_cache[l] = nk;
                free(sl->v_cache[l]); sl->v_cache[l] = nv;
            }
            if (Q4.idx_k_raw[l]) {
                if (!sl->idx_k_raw[l]) {
                    sl->idx_k_raw[l] = (float *)v2_aligned_alloc(raw_ring_bytes);
                    if (!sl->idx_k_raw[l]) return -4;
                    memset(sl->idx_k_raw[l], 0, raw_ring_bytes);
                }
                const size_t pool_alloc = (size_t)(need_cap / kp_div + 2) * (size_t)idx_hd * sizeof(float);
                float *np = (float *)v2_aligned_alloc(pool_alloc);
                if (!np) return -4;
                memset(np, 0, pool_alloc);
                if (keep_pool > 0 && sl->idx_k_pool[l]) {
                    memcpy(np, sl->idx_k_pool[l], (size_t)keep_pool * (size_t)idx_hd * sizeof(float));
                }
                free(sl->idx_k_pool[l]); sl->idx_k_pool[l] = np;
            }
        }
        int32_t *nth = (int32_t *)v2_aligned_alloc((size_t)need_cap * sizeof(int32_t));
        if (!nth) return -4;
        if (keep_trunk > 0 && sl->tok_hist) memcpy(nth, sl->tok_hist, (size_t)keep_trunk * sizeof(int32_t));
        for (int i = keep_trunk; i < need_cap; i++) nth[i] = -1;
        free(sl->tok_hist);
        sl->tok_hist = nth;
        sl->kv_cap = need_cap;
    }
    if (need_spec && !sl->has_spec) {
        sl->conv_snap      = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->gdn_snap       = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->spec_conv_in   = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->spec_gdn_qkv   = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->spec_gdn_alpha = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->spec_gdn_beta  = (float **)calloc((size_t)n_all, sizeof(float *));
        sl->ple_conv_snap  = (float  *)v2_aligned_alloc(ple_sz);
        sl->spec_ple_norm  = (float  *)v2_aligned_alloc((size_t)16 * s->HC * s->H * sizeof(float));
        sl->spec_h_nextn   = (float  *)v2_aligned_alloc((size_t)16 * s->HC * s->H * sizeof(float));
        if (!sl->conv_snap || !sl->gdn_snap || !sl->spec_conv_in || !sl->spec_gdn_qkv ||
            !sl->spec_gdn_alpha || !sl->spec_gdn_beta || !sl->ple_conv_snap ||
            !sl->spec_ple_norm || !sl->spec_h_nextn) {
            q4_slot_free_spec(sl);
            return -5;
        }
        memset(sl->ple_conv_snap, 0, ple_sz);
        memset(sl->spec_h_nextn, 0, (size_t)16 * s->HC * s->H * sizeof(float));
        for (int l = 0; l < n_all; l++) {
            if (Q4.conv_state[l]) {
                sl->conv_snap[l]      = (float *)v2_aligned_alloc(conv_sz);
                sl->gdn_snap[l]       = (float *)v2_aligned_alloc(gdn_sz);
                sl->spec_conv_in[l]   = (float *)v2_aligned_alloc((size_t)16 * gdn_c * sizeof(float));
                sl->spec_gdn_qkv[l]   = (float *)v2_aligned_alloc((size_t)16 * gdn_c * sizeof(float));
                sl->spec_gdn_alpha[l] = (float *)v2_aligned_alloc((size_t)16 * s->gdn_nv * sizeof(float));
                sl->spec_gdn_beta[l]  = (float *)v2_aligned_alloc((size_t)16 * s->gdn_nv * sizeof(float));
                if (!sl->conv_snap[l] || !sl->gdn_snap[l] || !sl->spec_conv_in[l] ||
                    !sl->spec_gdn_qkv[l] || !sl->spec_gdn_alpha[l] || !sl->spec_gdn_beta[l]) {
                    q4_slot_free_spec(sl);
                    return -5;
                }
                memset(sl->gdn_snap[l], 0, gdn_sz);
            }
        }
        sl->has_spec = 1;
    }
    sl->valid = 1;
    return 0;
}

int tripi_v2_q4_slot_ensure(int slot_id, int min_cap, int need_spec) {
    return q4_slot_ensure_internal(slot_id, min_cap, need_spec);
}

int tripi_v2_q4_slot_reset(int slot_id) {
    if (q4_slot_ensure_internal(slot_id, 512, 0) != 0) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    Q4StateSlot *sl = &Q4_SLOTS[slot_id];
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * s->ple_ngram * s->HC * s->H * sizeof(float);
    for (int l = 0; l < sl->n_all; l++) {
        if (sl->conv_state[l]) memset(sl->conv_state[l], 0, conv_sz);
        if (sl->gdn_state[l])  memset(sl->gdn_state[l],  0, gdn_sz);
    }
    memset(sl->ple_conv_state, 0, ple_sz);
    memset(sl->last_h_nextn, 0, (size_t)s->HC * s->H * sizeof(float));
    for (int i = 0; i < sl->kv_cap; i++) sl->tok_hist[i] = -1;
    sl->n_pos = 0;
    sl->mtp_pos = 0;
    sl->gdn_spec_active = 0;
    sl->gdn_spec_written = 0;
    sl->valid = 1;
    return 0;
}

int tripi_v2_q4_slot_copy(int dst_slot, int src_slot) {
    if (!Q4.active || dst_slot < 0 || dst_slot >= Q4_MAX_SLOTS || src_slot < 0 || src_slot >= Q4_MAX_SLOTS) return -1;
    if (dst_slot == src_slot) return 0;
    Q4StateSlot *src = &Q4_SLOTS[src_slot];
    if (!src->valid) return -1;
    if (q4_slot_ensure_internal(dst_slot, src->n_pos, 0) != 0) return -1;
    Q4StateSlot *dst = &Q4_SLOTS[dst_slot];
    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all = src->n_all;
    const int n_pos = src->n_pos;
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * s->ple_ngram * s->HC * s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * s->H * sizeof(float);
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, Q4.kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * idx_hd * sizeof(float);

    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(l);
        if (dst->k_cache[l] && src->k_cache[l] && n_pos > 0) {
            memcpy(dst->k_cache[l], src->k_cache[l], (size_t)n_pos * kv_rb);
            memcpy(dst->v_cache[l], src->v_cache[l], (size_t)n_pos * kv_rb);
        }
        if (dst->idx_k_raw[l] && src->idx_k_raw[l] && n_pos > 0) {
            memcpy(dst->idx_k_raw[l], src->idx_k_raw[l], raw_ring_bytes);
            if (n_pool > 0) memcpy(dst->idx_k_pool[l], src->idx_k_pool[l], (size_t)n_pool * (size_t)idx_hd * sizeof(float));
        }
        if (dst->conv_state[l] && src->conv_state[l]) memcpy(dst->conv_state[l], src->conv_state[l], conv_sz);
        if (dst->gdn_state[l]  && src->gdn_state[l])  memcpy(dst->gdn_state[l],  src->gdn_state[l],  gdn_sz);
    }
    memcpy(dst->ple_conv_state, src->ple_conv_state, ple_sz);
    if (n_pos > 0) memcpy(dst->tok_hist, src->tok_hist, (size_t)n_pos * sizeof(int32_t));
    for (int i = n_pos; i < dst->kv_cap; i++) dst->tok_hist[i] = -1;
    memcpy(dst->last_h_nextn, src->last_h_nextn, hn_sz);
    dst->n_pos = n_pos;
    dst->mtp_pos = n_pos;
    dst->gdn_spec_active = 0;
    dst->gdn_spec_written = 0;
    dst->valid = 1;
    return 0;
}

int tripi_v2_q4_slot_get_pos(int slot_id) {
    if (slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !Q4_SLOTS[slot_id].valid) return -1;
    return Q4_SLOTS[slot_id].n_pos;
}

int tripi_v2_q4_slot_get_last_h(int slot_id, float *out_8192) {
    if (!Q4.active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !Q4_SLOTS[slot_id].valid || !out_8192) return -1;
    memcpy(out_8192, Q4_SLOTS[slot_id].last_h_nextn, (size_t)Q4.spec.HC * Q4.spec.H * sizeof(float));
    return 0;
}

static size_t q4_slot_blob_size_for_pos(int n_pos) {
    if (!Q4.active || n_pos < 0 || n_pos > Q4.spec.tmax) return 0;
    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all  = s->nl + (s->has_mtp ? 1 : 0);
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * s->ple_ngram * s->HC * s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * s->H * sizeof(float);
    const size_t kv_rb   = v2_kv_row_bytes(s->NKV, s->HD, Q4.kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * idx_hd * sizeof(float);

    size_t total = 16u; /* int32_t header: { n_pos, n_all, kv_type, idx_hd } */
    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(l);
        if (Q4.k_cache[l] && n_pos > 0)    total += 2u * (size_t)n_pos * kv_rb;
        if (Q4.idx_k_raw[l] && n_pos > 0)  total += raw_ring_bytes + (size_t)n_pool * (size_t)idx_hd * sizeof(float);
        if (Q4.conv_state[l])              total += conv_sz;
        if (Q4.gdn_state[l])               total += gdn_sz;
    }
    total += ple_sz + (size_t)n_pos * sizeof(int32_t) + hn_sz;
    return total;
}

size_t tripi_v2_q4_slot_serialized_size(int slot_id) {
    if (!Q4.active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !Q4_SLOTS[slot_id].valid) return 0;
    return q4_slot_blob_size_for_pos(Q4_SLOTS[slot_id].n_pos);
}

int tripi_v2_q4_slot_serialize(int slot_id, void *buf, size_t buf_cap, size_t *out_bytes) {
    if (out_bytes) *out_bytes = 0;
    if (!Q4.active || !buf || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !Q4_SLOTS[slot_id].valid) return -1;
    const Q4StateSlot *src = &Q4_SLOTS[slot_id];
    const int n_pos = src->n_pos;
    size_t need = q4_slot_blob_size_for_pos(n_pos);
    if (need == 0 || buf_cap < need) return -2;

    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all  = s->nl + (s->has_mtp ? 1 : 0);
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * s->ple_ngram * s->HC * s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * s->H * sizeof(float);
    const size_t kv_rb   = v2_kv_row_bytes(s->NKV, s->HD, Q4.kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * idx_hd * sizeof(float);

    uint8_t *p = (uint8_t *)buf;
    int32_t hdr[4] = { n_pos, n_all, Q4.kv_type, idx_hd };
    memcpy(p, hdr, sizeof(hdr));
    p += sizeof(hdr);

    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(l);
        if (Q4.k_cache[l] && n_pos > 0) {
            memcpy(p, src->k_cache[l], (size_t)n_pos * kv_rb); p += (size_t)n_pos * kv_rb;
            memcpy(p, src->v_cache[l], (size_t)n_pos * kv_rb); p += (size_t)n_pos * kv_rb;
        }
        if (Q4.idx_k_raw[l] && n_pos > 0) {
            memcpy(p, src->idx_k_raw[l], raw_ring_bytes); p += raw_ring_bytes;
            if (n_pool > 0) {
                memcpy(p, src->idx_k_pool[l], (size_t)n_pool * (size_t)idx_hd * sizeof(float));
                p += (size_t)n_pool * (size_t)idx_hd * sizeof(float);
            }
        }
        if (Q4.conv_state[l]) { memcpy(p, src->conv_state[l], conv_sz); p += conv_sz; }
        if (Q4.gdn_state[l])  { memcpy(p, src->gdn_state[l],  gdn_sz);  p += gdn_sz; }
    }
    memcpy(p, src->ple_conv_state, ple_sz); p += ple_sz;
    if (n_pos > 0) { memcpy(p, src->tok_hist, (size_t)n_pos * sizeof(int32_t)); p += (size_t)n_pos * sizeof(int32_t); }
    memcpy(p, src->last_h_nextn, hn_sz); p += hn_sz;
    if (out_bytes) *out_bytes = need;
    return 0;
}

int tripi_v2_q4_slot_deserialize(int slot_id, const void *buf, size_t len, int *out_n_pos) {
    if (out_n_pos) *out_n_pos = 0;
    if (!Q4.active || !buf || len < 16u || slot_id < 0 || slot_id >= Q4_MAX_SLOTS) return -1;
    const uint8_t *p = (const uint8_t *)buf;
    int32_t hdr[4];
    memcpy(hdr, p, sizeof(hdr));
    p += sizeof(hdr);
    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all_exp = s->nl + (s->has_mtp ? 1 : 0);
    const int n_pos = hdr[0], n_all = hdr[1], kv_type = hdr[2], idx_hd = hdr[3];
    if (n_pos < 0 || n_pos > s->tmax || n_all != n_all_exp || kv_type != Q4.kv_type || idx_hd != s->idx_hd) return -2;
    size_t expect = q4_slot_blob_size_for_pos(n_pos);
    if (expect == 0 || len != expect) return -3;
    if (q4_slot_ensure_internal(slot_id, n_pos, 0) != 0) return -4;

    Q4StateSlot *dst = &Q4_SLOTS[slot_id];
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * s->ple_ngram * s->HC * s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * s->H * sizeof(float);
    const size_t kv_rb   = v2_kv_row_bytes(s->NKV, s->HD, Q4.kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * idx_hd * sizeof(float);

    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(l);
        if (Q4.k_cache[l] && n_pos > 0) {
            memcpy(dst->k_cache[l], p, (size_t)n_pos * kv_rb); p += (size_t)n_pos * kv_rb;
            memcpy(dst->v_cache[l], p, (size_t)n_pos * kv_rb); p += (size_t)n_pos * kv_rb;
        }
        if (Q4.idx_k_raw[l] && n_pos > 0) {
            memcpy(dst->idx_k_raw[l], p, raw_ring_bytes); p += raw_ring_bytes;
            if (n_pool > 0) {
                memcpy(dst->idx_k_pool[l], p, (size_t)n_pool * (size_t)idx_hd * sizeof(float));
                p += (size_t)n_pool * (size_t)idx_hd * sizeof(float);
            }
        }
        if (Q4.conv_state[l]) { memcpy(dst->conv_state[l], p, conv_sz); p += conv_sz; }
        if (Q4.gdn_state[l])  { memcpy(dst->gdn_state[l],  p, gdn_sz);  p += gdn_sz; }
    }
    memcpy(dst->ple_conv_state, p, ple_sz); p += ple_sz;
    if (n_pos > 0) { memcpy(dst->tok_hist, p, (size_t)n_pos * sizeof(int32_t)); p += (size_t)n_pos * sizeof(int32_t); }
    for (int i = n_pos; i < dst->kv_cap; i++) dst->tok_hist[i] = -1;
    memcpy(dst->last_h_nextn, p, hn_sz); p += hn_sz;
    dst->n_pos = n_pos;
    dst->mtp_pos = n_pos;
    dst->gdn_spec_active = 0;
    dst->gdn_spec_written = 0;
    dst->valid = 1;
    if (out_n_pos) *out_n_pos = n_pos;
    return 0;
}

// ----------------------------------------------------------------------------
// Qwen4 `MHSP` v1 hybrid-state page wrappers (thin live-slot adapters).
// The codec itself is pure C in tripi_qwen4_mhsp.c; these wrappers only map a
// live slot to a codec view. Restore validates the whole page before any slot
// mutation, and capture fails closed when mtp_pos != n_pos.
// ----------------------------------------------------------------------------

#include "tripi_qwen4_mhsp.h"

static void q4_mhsp_geom_from_spec(TriPiQ4MhspGeometry *g) {
    const TriPiQ4Spec *s = &Q4.spec;
    memset(g, 0, sizeof(*g));
    uint32_t n_qsa = 0, n_gdn = 0;
    for (int l = 0; l < s->nl; l++) {
        if (Q4.layers[l].is_recr) n_gdn++; else n_qsa++;
    }
    g->hidden      = (uint32_t)s->H;
    g->n_layers    = (uint32_t)s->nl;
    g->n_qsa       = n_qsa;
    g->n_gdn       = n_gdn;
    g->n_kv_heads  = (uint32_t)s->NKV;
    g->head_dim    = (uint32_t)s->HD;
    g->idx_hd      = (uint32_t)s->idx_hd;
    g->idx_kpool   = (uint32_t)((s->idx_kpool > 0) ? s->idx_kpool : 4);
    g->ple_index   = 0u; /* streaming PLE table index is not part of the served geometry */
    g->hc          = (uint32_t)s->HC;
    g->gdn_nk      = (uint32_t)s->gdn_nk;
    g->gdn_nv      = (uint32_t)s->gdn_nv;
    g->gdn_dk      = (uint32_t)s->gdn_dk;
    g->gdn_dv      = (uint32_t)s->gdn_dv;
    g->gdn_dconv   = (uint32_t)s->gdn_dconv;
    g->ple_conv_k  = (uint32_t)s->ple_conv_k;
    g->ple_ngram   = (uint32_t)s->ple_ngram;
    g->vocab       = (uint32_t)s->vocab;
    g->kv_type     = (uint8_t)Q4.kv_type;
    g->has_mtp     = (uint8_t)(s->has_mtp ? 1 : 0);
}

static uint8_t q4_mhsp_layer_type(int l) {
    if (l >= Q4.spec.nl) return TRIPI_Q4_MHSP_LAYER_TYPE_MTP;
    return Q4.layers[l].is_recr ? TRIPI_Q4_MHSP_LAYER_TYPE_GDN : TRIPI_Q4_MHSP_LAYER_TYPE_QSA;
}

static void q4_mhsp_view_from_slot(TriPiQ4MhspView *v, TriPiQ4MhspLayer *layers,
                                   Q4StateSlot *sl, int n_pos) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    memset(v, 0, sizeof(*v));
    q4_mhsp_geom_from_spec(&v->geom);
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
        L->layer_type  = q4_mhsp_layer_type(l);
        L->pool_stride = (uint32_t)q4_layer_pool_stride(l);
        if (Q4.k_cache[l] && sl->k_cache[l] && sl->v_cache[l] && n_pos > 0) {
            L->presence |= TRIPI_Q4_MHSP_PRESENCE_KV;
            L->k_bytes   = sl->k_cache[l];
            L->v_bytes   = sl->v_cache[l];
        }
        if (Q4.idx_k_raw[l] && sl->idx_k_raw[l] && sl->idx_k_pool[l] && n_pos > 0) {
            L->presence   |= TRIPI_Q4_MHSP_PRESENCE_INDEXER;
            L->idx_ring    = sl->idx_k_raw[l];
            L->idx_pooled  = sl->idx_k_pool[l];
        }
        if (Q4.conv_state[l] && sl->conv_state[l]) {
            L->presence   |= TRIPI_Q4_MHSP_PRESENCE_CONV;
            L->conv_state  = sl->conv_state[l];
        }
        if (Q4.gdn_state[l] && sl->gdn_state[l]) {
            L->presence  |= TRIPI_Q4_MHSP_PRESENCE_GDN;
            L->gdn_state  = sl->gdn_state[l];
        }
    }
    v->ple_conv      = sl->ple_conv_state;
    v->tok_hist      = sl->tok_hist;
    v->last_h_nextn  = sl->last_h_nextn;
}

size_t tripi_v2_q4_slot_mhsp_size(int slot_id) {
    if (!Q4.active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !Q4_SLOTS[slot_id].valid) return 0;
    Q4StateSlot *sl = &Q4_SLOTS[slot_id];
    const int n_all = Q4.spec.nl + (Q4.spec.has_mtp ? 1 : 0);
    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)n_all, sizeof(TriPiQ4MhspLayer));
    if (!layers) return 0;
    TriPiQ4MhspView v;
    q4_mhsp_view_from_slot(&v, layers, sl, sl->n_pos);
    size_t need = tripi_q4_mhsp_size(&v, NULL, 0);
    free(layers);
    return need;
}

int tripi_v2_q4_slot_mhsp_serialize(int slot_id,
                                    const uint8_t *model_fp,
                                    const uint8_t *tokenizer_fp,
                                    const uint8_t *adapter_fp_opt,
                                    const uint8_t *prefix_sha_opt,
                                    void *buf, size_t buf_cap, size_t *out_bytes) {
    if (out_bytes) *out_bytes = 0;
    if (!Q4.active || !buf || !model_fp || !tokenizer_fp ||
        slot_id < 0 || slot_id >= Q4_MAX_SLOTS || !Q4_SLOTS[slot_id].valid) return -1;
    Q4StateSlot *src = &Q4_SLOTS[slot_id];
    if (src->mtp_pos != src->n_pos) return -2; /* fail closed: partial MTP state */
    const int n_all = Q4.spec.nl + (Q4.spec.has_mtp ? 1 : 0);
    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)n_all, sizeof(TriPiQ4MhspLayer));
    if (!layers) return -3;
    TriPiQ4MhspView v;
    q4_mhsp_view_from_slot(&v, layers, src, src->n_pos);
    memcpy(v.model_fingerprint, model_fp, TRIPI_SHA256_BYTES);
    memcpy(v.tokenizer_fingerprint, tokenizer_fp, TRIPI_SHA256_BYTES);
    if (adapter_fp_opt) memcpy(v.adapter_fingerprint, adapter_fp_opt, TRIPI_SHA256_BYTES);
    if (prefix_sha_opt) memcpy(v.prefix_token_sha256, prefix_sha_opt, TRIPI_SHA256_BYTES);
    char err[160];
    int rc = tripi_q4_mhsp_serialize(&v, (uint8_t *)buf, buf_cap, out_bytes, err, sizeof(err));
    free(layers);
    return rc == 0 ? 0 : -4;
}

static int q4_slot_mhsp_restore_common(int slot_id, const void *page, size_t len,
                                       const uint8_t *model_fp, const uint8_t *tokenizer_fp,
                                       uint8_t *out_prefix_sha_opt, int *out_n_pos,
                                       int qsa_only) {
    if (out_n_pos) *out_n_pos = 0;
    if (!Q4.active || !page || !model_fp || !tokenizer_fp ||
        slot_id < 0 || slot_id >= Q4_MAX_SLOTS) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);

    TriPiQ4MhspLayer *layers = (TriPiQ4MhspLayer *)calloc((size_t)n_all, sizeof(TriPiQ4MhspLayer));
    uint8_t *types = (uint8_t *)calloc((size_t)n_all, 1u);
    if (!layers || !types) { free(layers); free(types); return -2; }

    TriPiQ4MhspExpect expect;
    memset(&expect, 0, sizeof(expect));
    q4_mhsp_geom_from_spec(&expect.geom);
    expect.tmax = (uint32_t)s->tmax;
    memcpy(expect.model_fingerprint, model_fp, TRIPI_SHA256_BYTES);
    memcpy(expect.tokenizer_fingerprint, tokenizer_fp, TRIPI_SHA256_BYTES);
    expect.check_adapter = 0;
    for (int l = 0; l < n_all; l++) types[l] = q4_mhsp_layer_type(l);
    expect.layer_types = types;

    char err[160];
    /* Validate the whole page before touching the live slot. */
    if (tripi_q4_mhsp_validate((const uint8_t *)page, len, &expect, err, sizeof(err)) != 0) {
        free(layers); free(types);
        return -3;
    }
    const uint8_t *p = (const uint8_t *)page;
    const uint32_t n_pos = (uint32_t)p[16] | ((uint32_t)p[17] << 8) |
                           ((uint32_t)p[18] << 16) | ((uint32_t)p[19] << 24);
    if (q4_slot_ensure_internal(slot_id, (int)n_pos, 0) != 0) {
        free(layers); free(types);
        return -4;
    }

    Q4StateSlot *dst = &Q4_SLOTS[slot_id];
    TriPiQ4MhspView v;
    q4_mhsp_view_from_slot(&v, layers, dst, (int)n_pos);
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

int tripi_v2_q4_slot_mhsp_restore(int slot_id, const void *page, size_t len,
                                  const uint8_t *model_fp, const uint8_t *tokenizer_fp,
                                  uint8_t *out_prefix_sha_opt, int *out_n_pos) {
    return q4_slot_mhsp_restore_common(slot_id, page, len, model_fp, tokenizer_fp,
                                       out_prefix_sha_opt, out_n_pos, 0);
}

int tripi_v2_q4_slot_mhsp_restore_qsa_only(int slot_id, const void *page, size_t len,
                                           const uint8_t *model_fp, const uint8_t *tokenizer_fp,
                                           uint8_t *out_prefix_sha_opt, int *out_n_pos) {
    return q4_slot_mhsp_restore_common(slot_id, page, len, model_fp, tokenizer_fp,
                                       out_prefix_sha_opt, out_n_pos, 1);
}

/* Pure MHSP page validation against the served Qwen4 spec: geometry, page tmax,
 * model / tokenizer / adapter fingerprints, and every payload invariant. Never touches
 * a slot or live state, so it is safe on the control plane before a page is admitted.
 * adapter_fp_opt may be NULL to skip the adapter fingerprint check.
 * Returns 0 when the page is acceptable, <0 with a message in err otherwise. */
int tripi_v2_q4_mhsp_validate(const void *page, size_t len,
                              const uint8_t *model_fp, const uint8_t *tokenizer_fp,
                              const uint8_t *adapter_fp_opt,
                              char *err, size_t err_cap) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!page || !model_fp || !tokenizer_fp) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "qwen4 hybrid page validation: null argument");
        return -1;
    }
    if (!Q4.active) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "qwen4 model is not loaded");
        return -1;
    }
    const TriPiQ4Spec *s = &Q4.spec;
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
    q4_mhsp_geom_from_spec(&expect.geom);
    expect.tmax = (uint32_t)s->tmax;
    memcpy(expect.model_fingerprint, model_fp, TRIPI_SHA256_BYTES);
    memcpy(expect.tokenizer_fingerprint, tokenizer_fp, TRIPI_SHA256_BYTES);
    if (adapter_fp_opt) {
        memcpy(expect.adapter_fingerprint, adapter_fp_opt, TRIPI_SHA256_BYTES);
        expect.check_adapter = 1;
    }
    for (int l = 0; l < n_all; l++) types[l] = q4_mhsp_layer_type(l);
    expect.layer_types = types;

    int rc = tripi_q4_mhsp_validate((const uint8_t *)page, len, &expect, err, err_cap);
    free(types);
    return rc == 0 ? 0 : -3;
}

int tripi_v2_q4_slot_save(int slot_id, int n_pos, const float *last_h_nextn_opt) {
    if (!Q4.active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS || n_pos < 0 || n_pos > Q4.spec.tmax) return -1;
    if (q4_slot_ensure_internal(slot_id, n_pos, 0) != 0) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all = s->nl + (s->has_mtp ? 1 : 0);
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * s->ple_ngram * s->HC * s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * s->H * sizeof(float);

    Q4StateSlot *sl = &Q4_SLOTS[slot_id];
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, Q4.kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * idx_hd * sizeof(float);
    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(l);
        if (Q4.k_cache[l] && n_pos > 0) {
            memcpy(sl->k_cache[l], Q4.k_cache[l], (size_t)n_pos * kv_rb);
            memcpy(sl->v_cache[l], Q4.v_cache[l], (size_t)n_pos * kv_rb);
        }
        if (Q4.idx_k_raw[l] && n_pos > 0) {
            memcpy(sl->idx_k_raw[l], Q4.idx_k_raw[l], raw_ring_bytes);
            if (n_pool > 0) memcpy(sl->idx_k_pool[l], Q4.idx_k_pool[l], (size_t)n_pool * (size_t)idx_hd * sizeof(float));
        }
        if (Q4.conv_state[l]) memcpy(sl->conv_state[l], Q4.conv_state[l], conv_sz);
        if (Q4.gdn_state[l])  memcpy(sl->gdn_state[l],  Q4.gdn_state[l],  gdn_sz);
    }
    memcpy(sl->ple_conv_state, Q4.ple_conv_state, ple_sz);
    if (n_pos > 0) memcpy(sl->tok_hist, Q4.tok_hist, (size_t)n_pos * sizeof(int32_t));
    for (int i = n_pos; i < sl->kv_cap; i++) sl->tok_hist[i] = -1;
    if (last_h_nextn_opt) memcpy(sl->last_h_nextn, last_h_nextn_opt, hn_sz);
    else memset(sl->last_h_nextn, 0, hn_sz);
    sl->n_pos = n_pos;
    sl->mtp_pos = n_pos;
    sl->gdn_spec_active = 0;
    sl->gdn_spec_written = 0;
    sl->valid = 1;
    return 0;
}

int tripi_v2_q4_slot_load(int slot_id, int *out_n_pos, float *out_last_h_nextn_opt) {
    if (!Q4.active || slot_id < 0 || slot_id >= Q4_MAX_SLOTS) return -1;
    Q4StateSlot *sl = &Q4_SLOTS[slot_id];
    if (!sl->valid) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    const int n_all = sl->n_all;
    const int n_pos = sl->n_pos;
    const int idx_hd = s->idx_hd;
    const int gdn_c  = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t gdn_sz  = (size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float);
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * s->ple_ngram * s->HC * s->H * sizeof(float);
    const size_t hn_sz   = (size_t)s->HC * s->H * sizeof(float);
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, Q4.kv_type);
    const size_t raw_ring_bytes = (size_t)Q4_IDX_RAW_RING * idx_hd * sizeof(float);

    Q4.gdn_spec_active = 0;
    Q4.gdn_spec_written = 0;
    Q4.in_verify = 0;
    Q4.spec_capture = 0;
    Q4.next_verify_keep_rows = 0;
    Q4.spec_keep_rows = 0;
    Q4.spec_exact_replay = 0;

    for (int l = 0; l < n_all; l++) {
        const int n_pool = n_pos / q4_layer_pool_stride(l);
        if (Q4.k_cache[l] && sl->k_cache[l] && n_pos > 0) {
            memcpy(Q4.k_cache[l], sl->k_cache[l], (size_t)n_pos * kv_rb);
            memcpy(Q4.v_cache[l], sl->v_cache[l], (size_t)n_pos * kv_rb);
        }
        if (Q4.idx_k_raw[l] && sl->idx_k_raw[l] && n_pos > 0) {
            memcpy(Q4.idx_k_raw[l], sl->idx_k_raw[l], raw_ring_bytes);
            if (n_pool > 0) memcpy(Q4.idx_k_pool[l], sl->idx_k_pool[l], (size_t)n_pool * (size_t)idx_hd * sizeof(float));
        }
        if (Q4.conv_state[l] && sl->conv_state[l]) memcpy(Q4.conv_state[l], sl->conv_state[l], conv_sz);
        if (Q4.gdn_state[l]  && sl->gdn_state[l])  memcpy(Q4.gdn_state[l],  sl->gdn_state[l],  gdn_sz);
    }
    memcpy(Q4.ple_conv_state, sl->ple_conv_state, ple_sz);
    if (n_pos > 0) memcpy(Q4.tok_hist, sl->tok_hist, (size_t)n_pos * sizeof(int32_t));
    for (int i = n_pos; i < s->tmax; i++) Q4.tok_hist[i] = -1;
    if (out_last_h_nextn_opt) memcpy(out_last_h_nextn_opt, sl->last_h_nextn, hn_sz);
    if (out_n_pos) *out_n_pos = n_pos;
    return 0;
}

// ----------------------------------------------------------------------------
// Multi-Slot Continuous Batched Layer Primitives (B=1..8 shared dense/MoE!)
// ----------------------------------------------------------------------------
static int q4_ple_apply_multi(
    const TriPiQ4Layer *L, float *X,
    int B, const int32_t *sids, const int32_t *pos0s, const int32_t *offs, const int32_t *lens,
    int total_n, int spec_capture
) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, HC = s->HC, D = HC * H;
    const int n_gram = s->ple_ngram, per_g = s->ple_hpn;
    const int n_h = (n_gram - 1) * per_g;
    const int64_t eos = (int64_t)s->ple_eos_id;

    uint32_t *rows = (uint32_t *)malloc((size_t)total_n * n_h * sizeof(uint32_t));
    if (!rows) {
        Q4.last_io_error = -ENOMEM;
        return -ENOMEM;
    }
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &Q4_SLOTS[sids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        if (pos0 == 0) {
            memset(sl->ple_conv_state, 0, (size_t)((s->ple_conv_k - 1) * n_gram) * D * sizeof(float));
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
                    rows[(size_t)(off + t) * n_h + hi] = s->ple_offsets[hi] + (uint32_t)(mixed % (uint64_t)s->ple_vocabs[hi]);
                }
            }
        }
    }

    // Unified multi-slot PLE read: share bounded PLE cache, cross-request dedup & batched io_uring!
    TriPiStreamStore *pstore = Q4.ple_store ? Q4.ple_store : Q4.stream_store;
    if (pstore) {
        const int total_rows = total_n * n_h;
        const size_t rb = (size_t)s->ple_row_bytes;
        const size_t need_bytes = (size_t)total_rows * rb;
        uint8_t stack_raw[8192];
        uint8_t *raw_all = (need_bytes <= sizeof(stack_raw)) ? stack_raw : (uint8_t *)malloc(need_bytes);
        if (!raw_all) {
            Q4.last_io_error = -ENOMEM;
            free(rows);
            return -ENOMEM;
        }
        (void)tripi_stream_ple_prefetch_chunk(pstore, rows, total_rows);
        int frc = tripi_stream_ple_fetch_raw(pstore, rows, total_rows, raw_all);
        if (frc == 0) {
            Q4PleDeqCtx dc = { raw_all, Q4.ple_emb, total_rows, s->ple_head_dim, s->ple_type, rb, s->ple_scale };
            if (total_rows >= 64 && P.nt > 1) v2_parallel(q4_ple_deq_task, &dc);
            else q4_ple_deq_task(0, 1, &dc);
        } else if (frc == -EINVAL) {
            Q4PleReadCtx rc = { rows, Q4.ple_emb, total_n, n_h, s->ple_head_dim, 0 };
            if (total_n * n_h >= 16 && P.nt > 1) v2_parallel(q4_ple_read_task, &rc);
            else q4_ple_read_task(0, 1, &rc);
            int rerr = atomic_load(&rc.io_err);
            if (rerr != 0) Q4.last_io_error = rerr;
        } else {
            Q4.last_io_error = frc;
        }
        if (raw_all != stack_raw) free(raw_all);
    } else {
        Q4PleReadCtx rc = { rows, Q4.ple_emb, total_n, n_h, s->ple_head_dim, 0 };
        if (total_n * n_h >= 16 && P.nt > 1) v2_parallel(q4_ple_read_task, &rc);
        else q4_ple_read_task(0, 1, &rc);
        int rerr = atomic_load(&rc.io_err);
        if (rerr != 0) Q4.last_io_error = rerr;
    }
    free(rows);
    if (Q4.last_io_error != 0) return Q4.last_io_error;

    v2_linear_batch(L->ple_key_w, L->t_ple_key, D, H, total_n, Q4.ple_emb, Q4.ple_key, D);
    v2_linear_batch(L->ple_val_w, L->t_ple_val, H, H, total_n, Q4.ple_emb, Q4.ple_val, H);
    {
        Q4HcNormCtx kc = { Q4.ple_key, L->ple_norm_key,   Q4.ple_key,   total_n, HC, H, s->eps, 0 };
        Q4HcNormCtx qc = { X,          L->ple_norm_query, Q4.ple_qnorm, total_n, HC, H, s->eps, 0 };
        if (total_n * HC >= 4 && P.nt > 1) {
            Q4HcNorm2Ctx n2 = { kc, qc };
            v2_parallel(q4_hc_norm2_task, &n2);
        } else {
            q4_hc_norm_task(0, 1, &kc);
            q4_hc_norm_task(0, 1, &qc);
        }
    }
    {
        Q4PleGateCtx gc = { Q4.ple_val, Q4.ple_key, Q4.ple_qnorm, Q4.ple_gated, total_n, HC, H, 1.0f / sqrtf((float)H) };
        if (total_n >= 8 && P.nt > 1) v2_parallel(q4_ple_gate_task, &gc);
        else q4_ple_gate_task(0, 1, &gc);
    }
    {
        Q4HcNormCtx cc = { Q4.ple_gated, L->ple_norm_conv, Q4.ple_normed, total_n, HC, H, s->eps, 0 };
        if (total_n * HC >= 4 && P.nt > 1) v2_parallel(q4_hc_norm_task, &cc);
        else q4_hc_norm_task(0, 1, &cc);
    }

    // Per-slot dilated causal conv1d + optional spec capture
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &Q4_SLOTS[sids[b]];
        const int n = lens[b], off = offs[b];
        if (spec_capture && sl->has_spec && n <= 16) {
            memcpy(sl->spec_ple_norm, Q4.ple_normed + (size_t)off * D, (size_t)n * D * sizeof(float));
        }
        Q4PleConvCtx pcc = {
            L->ple_conv_w, sl->ple_conv_state,
            Q4.ple_normed + (size_t)off * D, Q4.ple_gated + (size_t)off * D, X + (size_t)off * D,
            n, D, n_gram, s->ple_conv_k
        };
        if (P.nt > 1) v2_parallel(q4_ple_conv_task, &pcc);
        else q4_ple_conv_task(0, 1, &pcc);
    }
    return 0;
}

typedef struct {
    const TriPiQ4Layer *L;
    int                 B, layer, NK, NV, DK, DV, C, row_tile;
    float               eps;
    const int32_t      *offs;
    const int32_t      *lens;
    const float        *S_in[Q4_MAX_BATCH];
    float              *S_out[Q4_MAX_BATCH];
    const float        *qkv;
    const float        *z_all;
    const float        *alpha;
    const float        *beta;
    const float        *kq_all;
    float              *out_all;
    _Atomic int         next_job;
} Q4GdnRecMultiCtx;

static void q4_gdn_recurrence_multi_task(int tid, int nt, void *p) {
    Q4GdnRecMultiCtx *c = (Q4GdnRecMultiCtx *)p;
    const int B = c->B, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV;
    const int total_jobs = B * NV;
    (void)tid; (void)nt;
    while (1) {
        int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
        if (job >= total_jobs) break;
        const int b  = job / NV;
        const int hv = job % NV;
        q4_gdn_head_run_tiled(
            c->L, hv, hv % NK, c->offs[b], c->lens[b], NK, NV, DK, DV, c->C, c->eps, c->row_tile,
            c->S_in[b] + (size_t)hv * DV * DK, c->S_out[b] + (size_t)hv * DV * DK,
            c->qkv, c->z_all, c->alpha, c->beta, c->kq_all, c->out_all
        );
    }
}

static void q4_run_gdn_layer_multi(
    int l, const TriPiQ4Layer *L, const float *h_in,
    int B, const int32_t *sids, const int32_t *pos0s, const int32_t *offs, const int32_t *lens,
    int total_n, int is_verify, int spec_capture, float *out_y
) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV, gdn_z = NV * DV;

    // 1. Batched projections across ALL total_n tokens (verify stays weight-identical to M=1!)
    const int pf_m = is_verify ? 1 : total_n;
    if (L->wqkv_z) {
        const int use_pf = q4_use_pf(pf_m, L->wqkv_z_pf, L->t_qkv_z_pf);
        const uint8_t *w = use_pf ? L->wqkv_z_pf : L->wqkv_z;
        const int      t = use_pf ? L->t_qkv_z_pf : L->t_qkv_z;
        v2_linear_batch(w, t, gdn_c + gdn_z, H, total_n, h_in, Q4.gdn_qkvz, gdn_c + gdn_z);
        Q4GdnSplitCtx sc = { Q4.gdn_qkvz, Q4.gdn_qkv, Q4.gdn_z, total_n, gdn_c, gdn_z };
        if (total_n >= 8 && P.nt > 1) v2_parallel(q4_gdn_split_task, &sc);
        else q4_gdn_split_task(0, 1, &sc);
    } else {
        v2_linear_batch(L->wqkv, L->t_qkv, gdn_c, H, total_n, h_in, Q4.gdn_qkv, gdn_c);
        v2_linear_batch(L->wz,   L->t_z,   gdn_z, H, total_n, h_in, Q4.gdn_z,   gdn_z);
    }
    if (L->wba) {
        v2_linear_batch(L->wba, L->t_ba, 2 * NV, H, total_n, h_in, Q4.gdn_ba, 2 * NV);
        for (int tok = 0; tok < total_n; tok++) {
            const float *src = Q4.gdn_ba + (size_t)tok * (2 * NV);
            memcpy(Q4.gdn_beta  + (size_t)tok * NV, src,      (size_t)NV * sizeof(float));
            memcpy(Q4.gdn_alpha + (size_t)tok * NV, src + NV, (size_t)NV * sizeof(float));
        }
    } else {
        v2_linear_batch(L->wbeta,  L->t_beta,  NV, H, total_n, h_in, Q4.gdn_beta,  NV);
        v2_linear_batch(L->walpha, L->t_alpha, NV, H, total_n, h_in, Q4.gdn_alpha, NV);
    }
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_Q,         h_in, H, total_n, Q4.gdn_qkv,   gdn_c);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_K,         h_in, H, total_n, Q4.gdn_z,     gdn_z);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_ATTN_GATE, h_in, H, total_n, Q4.gdn_z,     gdn_z);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_ALPHA,     h_in, H, total_n, Q4.gdn_alpha, NV);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_BETA,      h_in, H, total_n, Q4.gdn_beta,  NV);

    // 2. Per-slot Conv1D + SiLU
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &Q4_SLOTS[sids[b]];
        const int off = offs[b], n = lens[b];
        if (pos0s[b] == 0) {
            memset(sl->conv_state[l], 0, (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float));
            memset(sl->gdn_state[l],  0, (size_t)NV * DK * DV * sizeof(float));
        }
        if (spec_capture && sl->has_spec && n <= 16) {
            memcpy(sl->spec_conv_in[l], Q4.gdn_qkv + (size_t)off * gdn_c, (size_t)n * gdn_c * sizeof(float));
        }
        V2GdnConvCtx cc = { L->conv_w, sl->conv_state[l], Q4.gdn_qkv + (size_t)off * gdn_c, n, gdn_c };
        if (n >= 2 && P.nt > 1) v2_parallel(v2_gdn_conv_silu_task, &cc);
        else v2_gdn_conv_silu_task(0, 1, &cc);
    }

    // 3. Batched L2-norm across ALL total_n tokens + shared k.q precompute into dead Q4.gdn_ba!
    float *kq_shared = (Q4.gdn_ba && NK <= 2 * NV) ? Q4.gdn_ba : NULL;
    {
        Q4GdnL2Ctx l2c = { Q4.gdn_qkv, kq_shared, total_n, gdn_c, NK, DK, s->eps };
        if (total_n >= 2 && P.nt > 1) v2_parallel(q4_gdn_l2norm_task, &l2c);
        else q4_gdn_l2norm_task(0, 1, &l2c);
    }

    // 4. Unified parallel multi-slot GDN recurrence across B * NV heads (zero-copy double buffering!)
    Q4GdnRecMultiCtx rc;
    rc.L = L; rc.B = B; rc.layer = l; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.row_tile = v2_gdn_tile_rows();
    rc.eps = s->eps; rc.offs = offs; rc.lens = lens;
    rc.qkv = Q4.gdn_qkv; rc.z_all = Q4.gdn_z; rc.alpha = Q4.gdn_alpha; rc.beta = Q4.gdn_beta;
    rc.kq_all = kq_shared; rc.out_all = Q4.gdn_out;
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &Q4_SLOTS[sids[b]];
        const int off = offs[b], n = lens[b];
        if (spec_capture && sl->has_spec && n <= 16) {
            memcpy(sl->spec_gdn_qkv[l],   Q4.gdn_qkv   + (size_t)off * gdn_c, (size_t)n * gdn_c * sizeof(float));
            memcpy(sl->spec_gdn_alpha[l], Q4.gdn_alpha + (size_t)off * NV,    (size_t)n * NV    * sizeof(float));
            memcpy(sl->spec_gdn_beta[l],  Q4.gdn_beta  + (size_t)off * NV,    (size_t)n * NV    * sizeof(float));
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
    v2_parallel(q4_gdn_recurrence_multi_task, &rc);

    // 5. Batched ssm_out projection across ALL total_n tokens
    const int use_pf_o = q4_use_pf(pf_m, L->ssm_out_pf, L->t_ssm_out_pf);
    const uint8_t *wo = use_pf_o ? L->ssm_out_pf : L->ssm_out;
    const int      to = use_pf_o ? L->t_ssm_out_pf : L->t_ssm_out;
    v2_linear_batch(wo, to, H, gdn_z, total_n, Q4.gdn_out, out_y, H);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_O, Q4.gdn_out, gdn_z, total_n, out_y, H);
}

static void q4_run_qsa_kv_only_multi(
    int l, const TriPiQ4Layer *L, const float *h_in,
    int B, const int32_t *sids, const int32_t *pos0s, const int32_t *offs, const int32_t *lens, int total_n
) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, NKV = s->NKV, HD = s->HD;
    const int kv_dim = NKV * HD, idx_hd = s->idx_hd, kpool = L->qsa_kpool;

    if (kpool > 0 && L->idx_k_w) {
        v2_linear_batch(L->idx_k_w, L->t_idx_k, idx_hd, H, total_n, h_in, Q4.idx_k_buf, idx_hd);
        for (int b = 0; b < B; b++) {
            Q4StateSlot *sl = &Q4_SLOTS[sids[b]];
            if (!sl->idx_k_raw[l]) continue;
            const int pos0 = pos0s[b], n = lens[b], off = offs[b];
            for (int t = 0; t < n; t++) {
                const int p = pos0 + t;
                memcpy(sl->idx_k_raw[l] + (size_t)(p & Q4_IDX_RAW_MASK) * idx_hd, Q4.idx_k_buf + (size_t)(off + t) * idx_hd, (size_t)idx_hd * sizeof(float));
                if ((p + 1) % kpool == 0) {
                    const int blk = p / kpool, p0 = blk * kpool;
                    float mean_k[256] __attribute__((aligned(64)));
                    memset(mean_k, 0, (size_t)idx_hd * sizeof(float));
                    for (int m = 0; m < kpool; m++) {
                        const float *rm = sl->idx_k_raw[l] + (size_t)((p0 + m) & Q4_IDX_RAW_MASK) * idx_hd;
                        for (int d = 0; d < idx_hd; d += 4) vst1q_f32(mean_k + d, vaddq_f32(vld1q_f32(mean_k + d), vld1q_f32(rm + d)));
                    }
                    const float inv_kp = 1.0f / (float)kpool;
                    for (int d = 0; d < idx_hd; d++) mean_k[d] *= inv_kp;
                    float *dst = sl->idx_k_pool[l] + (size_t)blk * idx_hd;
                    v2_rmsnorm(mean_k, L->idx_k_norm, idx_hd, s->eps, dst);
                    v2_rope_apply_partial(dst, 1, idx_hd, s->rope_dim, p0, 1, Q4.rope_cos, Q4.rope_sin);
                }
            }
        }
    }

    const uint8_t *wk = q4_use_pf(total_n, L->wk_pf, L->tk_pf) ? L->wk_pf : L->wk;
    const int      tk = q4_use_pf(total_n, L->wk_pf, L->tk_pf) ? L->tk_pf : L->tk;
    const uint8_t *wv = q4_use_pf(total_n, L->wv_pf, L->tv_pf) ? L->wv_pf : L->wv;
    const int      tv = q4_use_pf(total_n, L->wv_pf, L->tv_pf) ? L->tv_pf : L->tv;
    v2_linear_batch(wk, tk, kv_dim, H, total_n, h_in, Q4.k_buf, kv_dim);
    v2_linear_batch(wv, tv, kv_dim, H, total_n, h_in, Q4.v_buf, kv_dim);
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &Q4_SLOTS[sids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        for (int t = 0; t < n; t++) {
            float *kt = Q4.k_buf + (size_t)(off + t) * kv_dim;
            float *vt = Q4.v_buf + (size_t)(off + t) * kv_dim;
            for (int h = 0; h < NKV; h++) v2_rmsnorm(kt + (size_t)h * HD, L->k_norm, HD, s->eps, kt + (size_t)h * HD);
            v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + t, 1, Q4.rope_cos, Q4.rope_sin);
            v2_kv_store_row(sl->k_cache[l], sl->v_cache[l], pos0 + t, kt, vt, NKV, HD, Q4.kv_type);
        }
        if (l >= s->nl && pos0 + n > sl->mtp_pos) sl->mtp_pos = pos0 + n;
    }
}

static void q4_run_qsa_layer_multi(
    int l, const TriPiQ4Layer *L, const float *h_in,
    int B, const int32_t *sids, const int32_t *pos0s, const int32_t *offs, const int32_t *lens,
    int total_n, int is_verify, float *out_y
) {
    const TriPiQ4Spec *s = &Q4.spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int idx_nh = s->idx_nh, idx_hd = s->idx_hd, kpool = L->qsa_kpool;
    const int pf_m = is_verify ? 1 : total_n;

    int any_sparse = 0;
    for (int b = 0; b < B; b++) {
        if (kpool > 0 && L->idx_k_w && L->idx_q_w && (pos0s[b] + lens[b]) > (s->idx_top_k + kpool - 1)) {
            any_sparse = 1;
        }
    }

    // 1. Batched indexer raw keys + per-slot pooled key updates
    if (kpool > 0 && L->idx_k_w) {
        v2_linear_batch(L->idx_k_w, L->t_idx_k, idx_hd, H, total_n, h_in, Q4.idx_k_buf, idx_hd);
        for (int b = 0; b < B; b++) {
            Q4StateSlot *sl = &Q4_SLOTS[sids[b]];
            if (!sl->idx_k_raw[l]) continue;
            const int pos0 = pos0s[b], n = lens[b], off = offs[b];
            for (int t = 0; t < n; t++) {
                const int p = pos0 + t;
                memcpy(sl->idx_k_raw[l] + (size_t)(p & Q4_IDX_RAW_MASK) * idx_hd, Q4.idx_k_buf + (size_t)(off + t) * idx_hd, (size_t)idx_hd * sizeof(float));
                if ((p + 1) % kpool == 0) {
                    const int blk = p / kpool, p0 = blk * kpool;
                    float mean_k[256] __attribute__((aligned(64)));
                    memset(mean_k, 0, (size_t)idx_hd * sizeof(float));
                    for (int m = 0; m < kpool; m++) {
                        const float *rm = sl->idx_k_raw[l] + (size_t)((p0 + m) & Q4_IDX_RAW_MASK) * idx_hd;
                        for (int d = 0; d < idx_hd; d += 4) vst1q_f32(mean_k + d, vaddq_f32(vld1q_f32(mean_k + d), vld1q_f32(rm + d)));
                    }
                    const float inv_kp = 1.0f / (float)kpool;
                    for (int d = 0; d < idx_hd; d++) mean_k[d] *= inv_kp;
                    float *dst = sl->idx_k_pool[l] + (size_t)blk * idx_hd;
                    v2_rmsnorm(mean_k, L->idx_k_norm, idx_hd, s->eps, dst);
                    v2_rope_apply_partial(dst, 1, idx_hd, s->rope_dim, p0, 1, Q4.rope_cos, Q4.rope_sin);
                }
            }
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

    v2_linear_batch(wq, tq, 2 * q_dim, H, total_n, h_in, Q4.qg_buf, 2 * q_dim);
    v2_linear_batch(wk, tk, kv_dim,    H, total_n, h_in, Q4.k_buf,  kv_dim);
    v2_linear_batch(wv, tv, kv_dim,    H, total_n, h_in, Q4.v_buf,  kv_dim);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_Q, h_in, H, total_n, Q4.qg_buf, 2 * q_dim);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_K, h_in, H, total_n, Q4.k_buf,  kv_dim);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_V, h_in, H, total_n, Q4.v_buf,  kv_dim);

    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &Q4_SLOTS[sids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        for (int t = 0; t < n; t++) {
            const int gt = off + t;
            const float *qg = Q4.qg_buf + (size_t)gt * (2 * q_dim);
            float *qt = Q4.q_buf     + (size_t)gt * q_dim;
            float *gt_buf = Q4.attn_gate + (size_t)gt * q_dim;
            float *kt = Q4.k_buf     + (size_t)gt * kv_dim;
            float *vt = Q4.v_buf     + (size_t)gt * kv_dim;
            for (int h = 0; h < NH; h++) {
                memcpy(qt     + (size_t)h * HD, qg + (size_t)h * (2 * HD),      (size_t)HD * sizeof(float));
                memcpy(gt_buf + (size_t)h * HD, qg + (size_t)h * (2 * HD) + HD, (size_t)HD * sizeof(float));
                v2_rmsnorm(qt + (size_t)h * HD, L->q_norm, HD, s->eps, qt + (size_t)h * HD);
            }
            for (int h = 0; h < NKV; h++) v2_rmsnorm(kt + (size_t)h * HD, L->k_norm, HD, s->eps, kt + (size_t)h * HD);
            v2_rope_apply_partial(qt, NH,  HD, s->rope_dim, pos0 + t, 1, Q4.rope_cos, Q4.rope_sin);
            v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + t, 1, Q4.rope_cos, Q4.rope_sin);
            v2_kv_store_row(sl->k_cache[l], sl->v_cache[l], pos0 + t, kt, vt, NKV, HD, Q4.kv_type);
        }
        if (l >= s->nl && pos0 + n > sl->mtp_pos) sl->mtp_pos = pos0 + n;
    }

    // 3. Attention: ALWAYS use exact 4-query tiled v2_attn_task for dense slots (fast KV reuse & identical to B=1!)
    if (any_sparse) {
        v2_linear_batch(L->idx_q_w, L->t_idx_q, idx_nh * idx_hd, H, total_n, h_in, Q4.idx_q_buf, idx_nh * idx_hd);
    }
    const int max_pools = (kpool > 0) ? (s->idx_top_k / kpool) : 0;
    const int max_sel   = s->idx_top_k + kpool;
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &Q4_SLOTS[sids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        if (!any_sparse || (pos0 + n) <= (s->idx_top_k + kpool - 1)) {
            V2AttnCtx ac = {
                Q4.q_buf + (size_t)off * q_dim, sl->k_cache[l], sl->v_cache[l], Q4.attn_buf + (size_t)off * q_dim,
                NH, NKV, HD, n, pos0, 0, 1.0f / sqrtf((float)HD), 0, 0, 0, NULL, 0,
                Q4.kv_type, 0, 0
            };
            v2_run_attn(&ac);
            continue;
        }
        const int use_scratch_sel = (Q4.qsa_sel_cells && Q4.qsa_sel_cnt && n <= Q4.max_pf && max_sel <= Q4.qsa_max_sel);
        int32_t *sel_cells = use_scratch_sel ? Q4.qsa_sel_cells : (int32_t *)malloc((size_t)n * (size_t)max_sel * sizeof(int32_t));
        int32_t *sel_cnt   = use_scratch_sel ? Q4.qsa_sel_cnt   : (int32_t *)malloc((size_t)n * sizeof(int32_t));
        if (!sel_cells || !sel_cnt) {
            if (!use_scratch_sel) { free(sel_cells); free(sel_cnt); }
            Q4.last_io_error = -ENOMEM;
            return;
        }
        q4_qsa_select_cells(L, Q4.idx_q_buf + (size_t)off * (idx_nh * idx_hd), sl->idx_k_pool[l],
                            n, pos0, kpool, max_pools, max_sel, sel_cells, sel_cnt);
        Q4SparseAttnCtx sac = {
            Q4.q_buf + (size_t)off * q_dim, sl->k_cache[l], sl->v_cache[l], sel_cells, sel_cnt,
            Q4.attn_buf + (size_t)off * q_dim, NH, NKV, HD, n, max_sel, 1.0f / sqrtf((float)HD), Q4.kv_type
        };
        q4_run_sparse_attn(&sac);
        if (!use_scratch_sel) { free(sel_cells); free(sel_cnt); }
    }

    // 4. Batched sigmoid output gate + Wo projection
    {
        Q4QsaOutGateCtx ogc = { Q4.attn_buf, Q4.attn_gate, total_n * q_dim };
        if (total_n >= 4 && P.nt > 1) v2_parallel(q4_qsa_outgate_task, &ogc);
        else q4_qsa_outgate_task(0, 1, &ogc);
    }
    v2_linear_batch(wo, to, H, q_dim, total_n, Q4.attn_buf, out_y, H);
    v2_lora_rt_apply(&Q4.lora, l, TRIPI_LORA_O, Q4.attn_buf, q_dim, total_n, out_y, H);
}

int tripi_v2_q4_batch_snapshot(int B, const int32_t *slot_ids) {
    if (!Q4.active || q4_validate_batch_slots(B, slot_ids) != 0) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    const int gdn_c = 2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv;
    const size_t conv_sz = (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float);
    const size_t ple_sz  = (size_t)(s->ple_conv_k - 1) * s->ple_ngram * s->HC * s->H * sizeof(float);
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (q4_slot_ensure_internal(sid, 512, 1) != 0) return -2;
        Q4StateSlot *sl = &Q4_SLOTS[sid];
        for (int l = 0; l < s->nl; l++) {
            if (sl->conv_state[l] && sl->conv_snap[l]) memcpy(sl->conv_snap[l], sl->conv_state[l], conv_sz);
        }
        memcpy(sl->ple_conv_snap, sl->ple_conv_state, ple_sz);
        sl->gdn_spec_active = 1;
        sl->gdn_spec_written = 0;
    }
    return 0;
}

typedef struct {
    int            n_rep, n_gdn, NK, NV, DK, DV, C;
    int            rep_sids[Q4_MAX_BATCH];
    int            rep_nacc[Q4_MAX_BATCH];
    int            gdn_layers[64];
    _Atomic int    next_job;
} Q4GdnReplayMultiCtx;

static void q4_gdn_replay_multi_task(int tid, int nt, void *p) {
    Q4GdnReplayMultiCtx *c = (Q4GdnReplayMultiCtx *)p;
    const int NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const int per_slot = c->n_gdn * NV;
    const int total = c->n_rep * per_slot;
    (void)tid; (void)nt;
    while (1) {
        int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
        if (job >= total) break;
        const int ri = job / per_slot;
        const int rem = job % per_slot;
        const int l = c->gdn_layers[rem / NV];
        const int hv = rem % NV;
        const int hk = hv % NK;
        const int n = c->rep_nacc[ri];
        Q4StateSlot *sl = &Q4_SLOTS[c->rep_sids[ri]];
        const TriPiQ4Layer *L = &Q4.layers[l];
        float *S = sl->gdn_state[l] + (size_t)hv * DV * DK;
        const float a_val = L->ssm_a[hv], dt_b = L->ssm_dt_bias[hv];
        for (int t = 0; t < n; t++) {
            const float alp = sl->spec_gdn_alpha[l][(size_t)t * NV + hv] + dt_b;
            const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
            const float decay  = expf(a_val * sp);
            const float beta_v = 1.0f / (1.0f + expf(-sl->spec_gdn_beta[l][(size_t)t * NV + hv]));
            const float *k = sl->spec_gdn_qkv[l] + (size_t)t * C + (size_t)(NK + hk) * DK;
            const float *v = sl->spec_gdn_qkv[l] + (size_t)t * C + (size_t)(2 * NK * DK) + (size_t)hv * DV;
            const float32x4_t vdec = vdupq_n_f32(decay);
            for (int j = 0; j < DV; j++) {
                float *sr = S + (size_t)j * DK;
                float32x4_t sk = vdupq_n_f32(0.0f);
                for (int i = 0; i < DK; i += 4) sk = vfmaq_f32(sk, vld1q_f32(sr + i), vld1q_f32(k + i));
                const float delta = (v[j] - decay * vaddvq_f32(sk)) * beta_v;
                const float32x4_t vd = vdupq_n_f32(delta);
                for (int i = 0; i < DK; i += 4) {
                    vst1q_f32(sr + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr + i), vdec), vd, vld1q_f32(k + i)));
                }
            }
        }
    }
}

int tripi_v2_q4_batch_commit(
    int B, const int32_t *slot_ids, const int32_t *pos0s,
    const int32_t *n_accs, const int32_t *m_vers
) {
    if (!Q4.active || q4_validate_batch_slots(B, slot_ids) != 0 || !pos0s || !n_accs || !m_vers) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    const int D = s->HC * s->H;
    const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = 2 * NK * DK + NV * DV;
    const int gdn_hist = s->gdn_dconv - 1;
    const size_t conv_sz = (size_t)gdn_hist * gdn_c * sizeof(float);
    const int ple_hist = (s->ple_conv_k - 1) * s->ple_ngram;
    const size_t ple_sz = (size_t)ple_hist * D * sizeof(float);

    for (int b = 0; b < B; b++) {
        if (!Q4_SLOTS[slot_ids[b]].valid) return -2;
        if (m_vers[b] < 1 || m_vers[b] > 16 || n_accs[b] < 0 || n_accs[b] > m_vers[b]) return -3;
        if (pos0s[b] < 0 || pos0s[b] + m_vers[b] > s->tmax) return -4;
    }

    Q4GdnReplayMultiCtx rc;
    rc.n_rep = 0; rc.n_gdn = 0; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    for (int l = 0; l < s->nl; l++) if (Q4.layers[l].is_recr) rc.gdn_layers[rc.n_gdn++] = l;

    for (int b = 0; b < B; b++) {
        const int sid = slot_ids[b], pos0 = pos0s[b], n_acc = n_accs[b], m_ver = m_vers[b];
        Q4StateSlot *sl = &Q4_SLOTS[sid];
        if (n_acc > 0 && sl->has_spec && sl->spec_h_nextn) {
            memcpy(sl->last_h_nextn, sl->spec_h_nextn + (size_t)(n_acc - 1) * D, (size_t)D * sizeof(float));
        }
        if (n_acc >= m_ver) {
            if (sl->gdn_spec_active && sl->gdn_spec_written && sl->has_spec) {
                for (int l = 0; l < s->nl; l++) {
                    if (sl->gdn_state[l] && sl->gdn_snap[l]) {
                        float *tmp = sl->gdn_state[l]; sl->gdn_state[l] = sl->gdn_snap[l]; sl->gdn_snap[l] = tmp;
                    }
                }
            }
            sl->gdn_spec_active = 0;
            sl->gdn_spec_written = 0;
            sl->n_pos = pos0 + n_acc;
            continue;
        }
        // Partial acceptance: restore conv & PLE snapshots (GDN state remained untouched thanks to double buffering!)
        for (int l = 0; l < s->nl; l++) {
            if (sl->conv_state[l] && sl->conv_snap && sl->conv_snap[l]) {
                memcpy(sl->conv_state[l], sl->conv_snap[l], conv_sz);
                if (!sl->gdn_spec_active && sl->gdn_snap && sl->gdn_snap[l]) {
                    memcpy(sl->gdn_state[l], sl->gdn_snap[l], (size_t)NV * DK * DV * sizeof(float));
                }
            }
        }
        if (sl->ple_conv_snap) memcpy(sl->ple_conv_state, sl->ple_conv_snap, ple_sz);
        sl->gdn_spec_active = 0;
        sl->gdn_spec_written = 0;
        for (int t = n_acc; t < m_ver; t++) {
            if (pos0 + t < sl->kv_cap) sl->tok_hist[pos0 + t] = -1;
        }
        sl->n_pos = pos0 + n_acc;
        if (n_acc <= 0 || !sl->has_spec) continue;

        // Single shift + tail copy for PLE dilated conv state
        if (n_acc >= ple_hist) {
            memcpy(sl->ple_conv_state, sl->spec_ple_norm + (size_t)(n_acc - ple_hist) * D, ple_sz);
        } else {
            memmove(sl->ple_conv_state, sl->ple_conv_state + (size_t)n_acc * D, (size_t)(ple_hist - n_acc) * D * sizeof(float));
            memcpy(sl->ple_conv_state + (size_t)(ple_hist - n_acc) * D, sl->spec_ple_norm, (size_t)n_acc * D * sizeof(float));
        }
        // Single shift + tail copy for GDN conv state + queue GDN S-matrix replay
        for (int gi = 0; gi < rc.n_gdn; gi++) {
            int l = rc.gdn_layers[gi];
            if (n_acc >= gdn_hist) {
                memcpy(sl->conv_state[l], sl->spec_conv_in[l] + (size_t)(n_acc - gdn_hist) * gdn_c, conv_sz);
            } else {
                memmove(sl->conv_state[l], sl->conv_state[l] + (size_t)n_acc * gdn_c, (size_t)(gdn_hist - n_acc) * gdn_c * sizeof(float));
                memcpy(sl->conv_state[l] + (size_t)(gdn_hist - n_acc) * gdn_c, sl->spec_conv_in[l], (size_t)n_acc * gdn_c * sizeof(float));
            }
        }
        rc.rep_sids[rc.n_rep] = sid;
        rc.rep_nacc[rc.n_rep] = n_acc;
        rc.n_rep++;
    }
    if (rc.n_rep > 0 && rc.n_gdn > 0) {
        atomic_store(&rc.next_job, 0);
        v2_parallel(q4_gdn_replay_multi_task, &rc);
    }
    return 0;
}

int tripi_v2_q4_batch_forward(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax_opt, float *out_h_final_opt, float *out_h_nextn_opt
) {
    if (!Q4.active || q4_validate_batch_slots(B, slot_ids) != 0 || !pos0s || !lens || !flat_ids) return -1;
    if (Q4.stream_store != NULL) {
        Q4.last_io_error = -7;
        return -7;
    }
    const TriPiQ4Spec *s = &Q4.spec;
    for (int l = 0; l < s->nl; l++) {
        if (!Q4.layers[l].wgate_exps || !Q4.layers[l].wup_exps || !Q4.layers[l].wdown_exps) {
            Q4.last_io_error = -7;
            return -7;
        }
    }
    const int H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk();
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    int32_t offs[Q4_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) {
        if (pos0s[b] < 0 || lens[b] <= 0 || pos0s[b] + lens[b] > s->tmax) return -2;
        if (is_verify && lens[b] > 16) return -3;
        int cap_req = pos0s[b] + lens[b] + 16;
        if (cap_req > s->tmax) cap_req = s->tmax;
        if (q4_slot_ensure_internal(slot_ids[b], cap_req, is_verify ? 1 : 0) != 0) return -4;
        offs[b + 1] = offs[b] + lens[b];
    }
    const int total_n = offs[B];
    if (total_n <= 0 || total_n > Q4.max_pf) return -5;

    // 1. Batched embeddings + per-slot tok_hist updates
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &Q4_SLOTS[slot_ids[b]];
        const int pos0 = pos0s[b], n = lens[b], off = offs[b];
        for (int t = 0; t < n; t++) {
            const int32_t tid_v = flat_ids[off + t];
            if (pos0 + t < sl->kv_cap) sl->tok_hist[pos0 + t] = tid_v;
            float *x0 = Q4.X_buf + (size_t)(off + t) * D;
            tripi_dequant_row(s->tok_embd + (size_t)tid_v * emb_rb, s->tok_embd_type, H, x0);
            for (int st = 1; st < HC; st++) memcpy(x0 + (size_t)st * H, x0, (size_t)H * sizeof(float));
        }
    }

    int32_t *top_ids = Q4.top_ids_buf;
    float   *top_wts = Q4.top_wts_buf;
    if (!top_ids || !top_wts || total_n * TOPK > Q4.max_pf * 32) return -6;

    const int spec_cap = is_verify ? 1 : 0;
    const int pf_m = is_verify ? 1 : total_n;
    for (int l = 0; l < s->nl; l++) {
        // Optional DFlash2 aux stream-mean capture across all total_n tokens
        if (Q4.n_aux > 0 && Q4.aux_buf) {
            for (int ai = 0; ai < Q4.n_aux; ai++) {
                if (Q4.aux_layers[ai] == l) {
                    const float inv_hc = 1.0f / (float)HC;
                    for (int t = 0; t < total_n; t++) {
                        const float *Xt = Q4.X_buf + (size_t)t * D;
                        float *dst = Q4.aux_buf + ((size_t)t * Q4.n_aux + ai) * H;
                        for (int j = 0; j < H; j++) {
                            float sm = Xt[j];
                            for (int st = 1; st < HC; st++) sm += Xt[(size_t)st * H + j];
                            dst[j] = sm * inv_hc;
                        }
                    }
                }
            }
        }
        const TriPiQ4Layer *L = &Q4.layers[l];
        if (L->is_ple) {
            int ple_rc = q4_ple_apply_multi(L, Q4.X_buf, B, slot_ids, pos0s, offs, lens, total_n, spec_cap);
            if (ple_rc != 0) return ple_rc;
        }

        const uint8_t *adi = q4_use_pf(pf_m, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->hc_attn_di_pf : L->hc_attn_di;
        const int     tadi = q4_use_pf(pf_m, L->hc_attn_di_pf, L->t_hc_attn_di_pf) ? L->t_hc_attn_di_pf : L->t_hc_attn_di;
        const uint8_t *aup = q4_use_pf(pf_m, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->hc_attn_up_pf : L->hc_attn_up;
        const int     taup = q4_use_pf(pf_m, L->hc_attn_up_pf, L->t_hc_attn_up_pf) ? L->t_hc_attn_up_pf : L->t_hc_attn_up;
        q4_hc_mix(Q4.X_buf, total_n, L->hc_attn_norm, adi, tadi, L->hc_attn_down, L->t_hc_attn_down,
                  L->hc_attn_inject, L->t_hc_attn_inject, aup, taup, 1, Q4.h_buf, Q4.hc_inj);

        if (L->is_recr) q4_run_gdn_layer_multi(l, L, Q4.h_buf, B, slot_ids, pos0s, offs, lens, total_n, is_verify, spec_cap, Q4.o_buf);
        else            q4_run_qsa_layer_multi(l, L, Q4.h_buf, B, slot_ids, pos0s, offs, lens, total_n, is_verify, Q4.o_buf);

        q4_hc_combine(Q4.X_buf, Q4.o_buf, Q4.hc_inj, total_n);

        const uint8_t *fdi = q4_use_pf(pf_m, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->hc_ffn_di_pf : L->hc_ffn_di;
        const int     tfdi = q4_use_pf(pf_m, L->hc_ffn_di_pf, L->t_hc_ffn_di_pf) ? L->t_hc_ffn_di_pf : L->t_hc_ffn_di;
        const uint8_t *fup = q4_use_pf(pf_m, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->hc_ffn_up_pf : L->hc_ffn_up;
        const int     tfup = q4_use_pf(pf_m, L->hc_ffn_up_pf, L->t_hc_ffn_up_pf) ? L->t_hc_ffn_up_pf : L->t_hc_ffn_up;
        q4_hc_mix(Q4.X_buf, total_n, L->hc_ffn_norm, fdi, tfdi, L->hc_ffn_down, L->t_hc_ffn_down,
                  L->hc_ffn_inject, L->t_hc_ffn_inject, fup, tfup, 1, Q4.h_buf, Q4.hc_inj);

        q4_route_tokens(L, Q4.h_buf, total_n, top_ids, top_wts);
        int gpu_sh = (Q4.gpu_sh_submit && Q4.gpu_sh_wait_add && L->shexp_ff > 0 &&
                      total_n >= Q4.gpu_sh_min_m && total_n <= Q4.gpu_sh_max_m &&
                      Q4.gpu_sh_submit(l, Q4.h_buf, total_n) == 0);
        memset(Q4.moe_out, 0, (size_t)total_n * H * sizeof(float));
        q4_run_moe_experts(L, Q4.h_buf, total_n, top_ids, top_wts, 0, s->NE, Q4.moe_out);
        if (gpu_sh) {
            if (Q4.gpu_sh_wait_add(total_n, Q4.moe_out) != 0) {
                fprintf(stderr, "tripi_qwen4: GPU shared-expert wait failed; disabling GPU shared-expert and falling back to CPU\n");
                Q4.gpu_sh_submit   = NULL;
                Q4.gpu_sh_wait_add = NULL;
                q4_add_shared_expert(L, Q4.h_buf, total_n, Q4.moe_out);
            }
        } else {
            q4_add_shared_expert(L, Q4.h_buf, total_n, Q4.moe_out);
        }
        q4_hc_combine(Q4.X_buf, Q4.moe_out, Q4.hc_inj, total_n);
    }

    Q4.last_n = total_n;

    // Update committed slot n_pos & last_h_nextn (or capture spec_h_nextn for commit!)
    for (int b = 0; b < B; b++) {
        Q4StateSlot *sl = &Q4_SLOTS[slot_ids[b]];
        const int off = offs[b], n = lens[b];
        if (!is_verify) {
            sl->n_pos = pos0s[b] + n;
            memcpy(sl->last_h_nextn, Q4.X_buf + (size_t)(off + n - 1) * D, (size_t)D * sizeof(float));
        } else if (sl->has_spec && sl->spec_h_nextn && n <= 16) {
            memcpy(sl->spec_h_nextn, Q4.X_buf + (size_t)off * D, (size_t)n * D * sizeof(float));
        }
    }

    if (out_h_nextn_opt) memcpy(out_h_nextn_opt, Q4.X_buf, (size_t)total_n * D * sizeof(float));
    if (out_h_final_opt || out_argmax_opt) {
        if (!is_verify && !out_argmax_opt && out_h_final_opt) {
            // For prefill with out_h_final_opt, collapse ONLY the final row of each sequence (B rows instead of total_n)!
            float *x_last_b = (float *)v2_aligned_alloc((size_t)B * (size_t)D * sizeof(float));
            if (!x_last_b) return -5;
            for (int b = 0; b < B; b++) {
                memcpy(x_last_b + (size_t)b * D, Q4.X_buf + (size_t)(offs[b + 1] - 1) * D, (size_t)D * sizeof(float));
            }
            q4_collapse_head_rows(x_last_b, B, out_h_final_opt);
            free(x_last_b);
        } else {
            float *h_all = out_h_final_opt ? out_h_final_opt : (float *)v2_aligned_alloc((size_t)total_n * (size_t)H * sizeof(float));
            if (!h_all) return -5;
            q4_collapse_head_rows(Q4.X_buf, total_n, h_all);
            if (out_argmax_opt) {
                v2_run_head_batch_argmax(s->output_w, s->output_type, s->vocab, H, h_all, total_n, out_argmax_opt);
            }
            if (!out_h_final_opt) free(h_all);
        }
    }
    return 0;
}

int tripi_v2_q4_batch_mtp_feed(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_toks, const float *flat_h_nextn_opt
) {
    if (!Q4.active || !Q4.spec.has_mtp || q4_validate_batch_slots(B, slot_ids) != 0 || !pos0s || !lens || !flat_toks) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    const int il = s->nl, H = s->H, HC = s->HC, D = HC * H;
    const TriPiQ4Layer *L = &Q4.layers[il];
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    int32_t offs[Q4_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) {
        if (pos0s[b] < 0 || lens[b] <= 0 || lens[b] > s->tmax - pos0s[b]) return -2;
        int cap_req = pos0s[b] + lens[b] + 16;
        if (cap_req > s->tmax) cap_req = s->tmax;
        if (q4_slot_ensure_internal(slot_ids[b], cap_req, 0) != 0) return -3;
        offs[b + 1] = offs[b] + lens[b];
    }
    const int total_n = offs[B];
    if (total_n <= 0 || total_n > Q4.max_pf) return -4;
    for (int t = 0; t < total_n; t++) {
        if (flat_toks[t] < 0 || flat_toks[t] >= s->vocab) return -2;
    }
    const float *src_h = flat_h_nextn_opt ? flat_h_nextn_opt : Q4.X_buf;

    float *e_tmp = Q4.mtp_e_tmp;
    float *e_nrm = Q4.mtp_e_nrm;
    float *h_nrm = Q4.mtp_h_nrm;
    for (int t = 0; t < total_n; t++) {
        tripi_dequant_row(s->tok_embd + (size_t)flat_toks[t] * emb_rb, s->tok_embd_type, H, e_tmp);
        v2_rmsnorm(e_tmp, s->mtp_enorm, H, s->eps, e_nrm);
        v2_rmsnorm(src_h + (size_t)t * D, s->mtp_hnorm, D, s->eps, h_nrm);
        for (int st = 0; st < HC; st++) {
            float *dst = Q4.mtp_eh_in + ((size_t)t * HC + st) * (2 * H);
            memcpy(dst,     e_nrm,                (size_t)H * sizeof(float));
            memcpy(dst + H, h_nrm + (size_t)st * H, (size_t)H * sizeof(float));
        }
    }
    v2_linear_batch(s->mtp_eh_proj, s->t_mtp_eh_proj, H, 2 * H, total_n * HC, Q4.mtp_eh_in, Q4.mtp_X, H);
    q4_hc_mix(Q4.mtp_X, total_n, L->hc_attn_norm, L->hc_attn_di, L->t_hc_attn_di,
              L->hc_attn_down, L->t_hc_attn_down, L->hc_attn_inject, L->t_hc_attn_inject,
              L->hc_attn_up, L->t_hc_attn_up, 1, Q4.h_buf, Q4.hc_inj);
    q4_run_qsa_kv_only_multi(il, L, Q4.h_buf, B, slot_ids, pos0s, offs, lens, total_n);
    return 0;
}

int tripi_v2_q4_batch_mtp_step(
    int B, const int32_t *slot_ids, const int32_t *pos_arr, const int32_t *toks,
    const float *h_in_all, float *out_h_next_all, float *out_h_final_opt,
    int head_r0, int head_r1, int32_t *out_ids, float *out_vals
) {
    if (!Q4.active || !Q4.spec.has_mtp || q4_validate_batch_slots(B, slot_ids) != 0 || !pos_arr || !toks || !h_in_all) return -1;
    const TriPiQ4Spec *s = &Q4.spec;
    const int il = s->nl, H = s->H, HC = s->HC, D = HC * H, TOPK = q4_active_topk();
    const TriPiQ4Layer *L = &Q4.layers[il];
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    int32_t offs[Q4_MAX_BATCH + 1], lens[Q4_MAX_BATCH];
    for (int b = 0; b < B; b++) {
        if (pos_arr[b] < 0 || pos_arr[b] >= s->tmax || toks[b] < 0 || toks[b] >= s->vocab) return -2;
        int cap_req = pos_arr[b] + 32;
        if (cap_req > s->tmax) cap_req = s->tmax;
        if (q4_slot_ensure_internal(slot_ids[b], cap_req, 0) != 0) return -3;
        offs[b] = b; lens[b] = 1;
    }
    offs[B] = B;

    float *e_tmp = Q4.mtp_e_tmp;
    float *e_nrm = Q4.mtp_e_nrm;
    float *h_nrm = Q4.mtp_h_nrm;
    for (int b = 0; b < B; b++) {
        tripi_dequant_row(s->tok_embd + (size_t)toks[b] * emb_rb, s->tok_embd_type, H, e_tmp);
        v2_rmsnorm(e_tmp, s->mtp_enorm, H, s->eps, e_nrm);
        v2_rmsnorm(h_in_all + (size_t)b * D, s->mtp_hnorm, D, s->eps, h_nrm);
        for (int st = 0; st < HC; st++) {
            float *dst = Q4.mtp_eh_in + ((size_t)b * HC + st) * (2 * H);
            memcpy(dst,     e_nrm,                (size_t)H * sizeof(float));
            memcpy(dst + H, h_nrm + (size_t)st * H, (size_t)H * sizeof(float));
        }
    }
    v2_linear_batch(s->mtp_eh_proj, s->t_mtp_eh_proj, H, 2 * H, B * HC, Q4.mtp_eh_in, Q4.mtp_X, H);
    q4_hc_mix(Q4.mtp_X, B, L->hc_attn_norm, L->hc_attn_di, L->t_hc_attn_di,
              L->hc_attn_down, L->t_hc_attn_down, L->hc_attn_inject, L->t_hc_attn_inject,
              L->hc_attn_up, L->t_hc_attn_up, 1, Q4.h_buf, Q4.hc_inj);
    q4_run_qsa_layer_multi(il, L, Q4.h_buf, B, slot_ids, pos_arr, offs, lens, B, 1, Q4.o_buf);
    q4_hc_combine(Q4.mtp_X, Q4.o_buf, Q4.hc_inj, B);

    q4_hc_mix(Q4.mtp_X, B, L->hc_ffn_norm, L->hc_ffn_di, L->t_hc_ffn_di,
              L->hc_ffn_down, L->t_hc_ffn_down, L->hc_ffn_inject, L->t_hc_ffn_inject,
              L->hc_ffn_up, L->t_hc_ffn_up, 1, Q4.h_buf, Q4.hc_inj);
    int32_t *top_ids = Q4.top_ids_buf;
    float   *top_wts = Q4.top_wts_buf;
    if (!top_ids || !top_wts || B * TOPK > Q4.max_pf * 32) return -4;
    q4_route_tokens(L, Q4.h_buf, B, top_ids, top_wts);
    memset(Q4.moe_out, 0, (size_t)B * H * sizeof(float));
    q4_run_moe_experts(L, Q4.h_buf, B, top_ids, top_wts, 0, s->NE, Q4.moe_out);
    q4_add_shared_expert(L, Q4.h_buf, B, Q4.moe_out);
    q4_hc_combine(Q4.mtp_X, Q4.moe_out, Q4.hc_inj, B);

    if (out_h_next_all) memcpy(out_h_next_all, Q4.mtp_X, (size_t)B * D * sizeof(float));
    float *h_fin = out_h_final_opt ? out_h_final_opt : Q4.o_buf;
    q4_hc_mix(Q4.mtp_X, B, s->mtp_hc_head_norm, NULL, 0, s->mtp_hc_head_down, s->t_mtp_hc_head_down,
              NULL, 0, s->mtp_hc_head_up, s->t_mtp_hc_head_up, 0, h_fin, NULL);
    if (head_r1 >= 0 && out_ids) {
        v2_run_head_batch_argmax_slice(s->output_w, s->output_type, s->vocab, H, h_fin, B, head_r0, head_r1, out_vals, out_ids);
    }
    return 0;
}

void tripi_v2_q4_head_batch_logits_f16(const float *h_all, int M_tok, uint16_t *out_logits_f16) {
    if (!Q4.active || M_tok <= 0 || !h_all || !out_logits_f16) return;
    const TriPiQ4Spec *s = &Q4.spec;
    v2_run_head_batch_logits_f16(s->output_w, s->output_type, s->vocab, s->H, h_all, M_tok, out_logits_f16);
}

void tripi_v2_q4_head_batch_argmax(const float *h_all, int M_tok, int32_t *out_ids) {
    if (!Q4.active || M_tok <= 0 || !h_all || !out_ids) return;
    const TriPiQ4Spec *s = &Q4.spec;
    v2_run_head_batch_argmax(s->output_w, s->output_type, s->vocab, s->H, h_all, M_tok, out_ids);
}
