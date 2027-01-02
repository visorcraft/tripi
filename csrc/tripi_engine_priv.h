/*
 * tripi_engine_priv.h - Private internal engine definitions shared across
 *                       tripi_engine_c.c, tripi_engine_backend.c,
 *                       tripi_engine_load.c, and tripi_generate.c.
 */
#ifndef TRIPI_ENGINE_PRIV_H
#define TRIPI_ENGINE_PRIV_H

#include "tripi_engine_c.h"
#include "tripi_backend_bind.h"
#include "tripi_device_lease.h"
#include "tripi_phase_stats.h"
#include "tripi_cix.h"
#include "tripi_dense27b.h"
#include "tripi_drafter.h"
#include "tripi_flung.h"
#include "tripi_gemma4.h"
#include "tripi_lora.h"
#include "tripi_nemotron_h.h"
#include "tripi_npu.h"
#include "tripi_pack_cache.h"
#include "tripi_pixel.h"
#include "tripi_spec_econ.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

typedef struct TriPiResolvedCfgNode {
    TriPiResolvedConfig          cfg;
    struct TriPiResolvedCfgNode *next;
} TriPiResolvedCfgNode;

#ifdef __cplusplus
extern "C" {
#endif

static inline double tripi_eng_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void *tripi_eng_aligned64_alloc(size_t nbytes) {
    void *p = NULL;
    size_t sz = ((nbytes + 63u) / 64u) * 64u;
    if (sz == 0) sz = 64;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

/* Dynamic ownership list for allocated weight/norm/packed buffers */
typedef struct {
    void **ptrs;
    size_t len;
    size_t cap;
} KeepList;

/* Optional Mali-G720 GPU LM-Head handle loaded dynamically from libtripi_cix.so */
typedef int  (*cix_init_pool_fn)(int, const int *);
typedef void (*cix_shutdown_fn)(void);
typedef int  (*cix_head_init_fn)(const char *, int, uint32_t, uint32_t,
                                 const int8_t *, const uint16_t *,
                                 uint32_t, uint32_t, const int8_t *, const uint16_t *,
                                 const TriPiHeadSplit[13]);
typedef int  (*cix_head_init_q4_fn)(const char *, int, uint32_t, uint32_t,
                                    const uint8_t *, const uint16_t *, const uint16_t *,
                                    uint32_t, uint32_t, const uint8_t *, const uint16_t *, const uint16_t *,
                                    const TriPiHeadSplit[13]);
typedef void (*cix_head_launch_fn)(const float *, const float *, float, int);
typedef void (*cix_head_wait_fn)(int, float *, int32_t *, float *, int32_t *, double *, double *);

typedef struct {
    void               *dl;
    cix_init_pool_fn    init_pool;
    cix_shutdown_fn     shutdown;
    cix_head_init_fn    head_init;
    cix_head_init_q4_fn head_init_q4;
    cix_head_launch_fn  head_launch;
    cix_head_wait_fn    head_wait;
    int32_t             gpu_row_off;
    int32_t             gpu_N;
    int32_t             cpu_r0;
    int32_t             cpu_r1;
    int32_t             K;
    int32_t             V;
    bool                active;
} GpuHeadState;

/* Optional Mali-G720 GPU M=1 Shared-Expert Bank loaded dynamically from libtripi_cix.so (W3a/W5b) */
typedef int      (*cix_shared_bank_init_fn)(const char *, uint32_t, uint32_t, uint32_t, uint32_t);
typedef int      (*cix_shared_bank_init_owned_fn)(const char *, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t *);
typedef int      (*cix_shared_bank_set_f32s_fn)(uint32_t, const int8_t *, const float *,
                                                const int8_t *, const float *,
                                                const int8_t *, const float *, const float *);
typedef int      (*cix_shared_bank_submit_fn)(int, const float *, int);
typedef int      (*cix_shared_bank_wait_add_fn)(int, float *);
typedef void     (*cix_shared_bank_free_fn)(void);
typedef uint64_t (*cix_shared_bank_owner_fn)(void);
typedef void     (*cix_shared_bank_free_owned_fn)(uint64_t);

typedef struct {
    void                         *dl;
    cix_shutdown_fn               cix_shutdown;
    cix_shared_bank_init_fn       bank_init;
    cix_shared_bank_init_owned_fn bank_init_owned;
    cix_shared_bank_set_f32s_fn   bank_set_layer_f32s;
    cix_shared_bank_submit_fn     bank_submit;
    cix_shared_bank_wait_add_fn   bank_wait_add;
    cix_shared_bank_free_fn       bank_free;
    cix_shared_bank_owner_fn      bank_owner;
    cix_shared_bank_free_owned_fn bank_free_owned;
    uint64_t                      owner_token;
    uint64_t                      lease_shb_token;
    bool                          active;
} GpuSharedState;

struct TriPiEngine {
    TriPiEngineConfig  cfg;
    TriPiEngineInfo    info;
    TriPiGguf         *gguf;
    TriPiGguf         *eagle3_gguf;
    TriPiGguf         *mtp_gguf;
    TriPiTokenizer    *tok;
    TriPiPld          *pld;
    TriPiStreamStore  *stream_store;
    TriPiStreamStore  *ple_store;
    int               *stream_fds;
    int                n_stream_fds;
    KeepList           keep;
    GpuHeadState       gpu_head;
    GpuSharedState     gpu_shared;
    TriPiNpuMoe       *npu_runner; /* Direct-C /dev/aipu Zhouyi V3 NPU runner */
    bool               npu_owned;
    TriPiDense27BRunner *dense27b_runner;
    bool               dense27b_lazy_pending;
    bool               dense27b_lazy_failed;
    char               dense27b_dir[1024];
    TriPiGemma4Runner *gemma4_runner;
    char               gemma4_dir[1024];
    bool               gemma4_logits_ready;
    TriPiFlung        *flung;
    TriPiPixelModel   *pixel_model;
    TriPiPixelState   *pixel_state;
    TriPiNemotronH    *nh_model;
    bool               nh_logits_ready;
    bool               is_synthetic;
    TriPiZayaHeads    *zaya_heads;
    char               zaya_heads_path[1024];
    float             *gpu_head_rot_buf; /* [16 * H] single-application Hadamard GPU head scratch */
    int32_t           *npu_top_ids;
    float             *npu_top_wts;
    int                dma_lat_fd;

    /* Persistent per-family model specs and scratch buffers */
    TriPiV4DenseSpec   dense_spec;
    TriPiV4MoeSpec     moe_spec;
    TriPiV4Q4Spec      q4_spec;
    TriPiV4GptOssSpec  go_spec;
    TriPiV4Eagle3Spec  e3_spec;

    float             *out_norm_ref; /* borrowed from keep */
    float              eps;
    int32_t            HC;
    int32_t            leading_dense;
    int32_t            model_nl;
    int32_t            n_expert_layers;
    int32_t           *layer_to_wbuf; /* [model_nl], -1 for dense layers */
    int32_t           *wbuf_to_layer; /* [n_expert_layers] */
    bool               hdmd_output;
    bool               mtp_has_own_head;
    int32_t            last_error;
    bool               owns_family_slot;
    TriPiModelFamily   owned_family;

    /* Per-request hardware telemetry accumulators */
    uint64_t           run_npu_fallbacks;
    uint64_t           run_gpu_head_dispatches;
    double             run_npu_exposed_wait_s;
    double             est_active_bytes_per_tok;
    double             drafter_bytes_per_pass;
    double             moe_exp_bytes_per_e;
    double             moe_exp_weights_per_e;
    uint64_t           gemma4_wbuf_bytes;

    /* Resolved planner state, model fingerprint, persistent pack cache & lazy NPU admission */
    char               model_fp[65];
    TriPiPackCache    *cpu_pack_cache;
    TriPiDrafter      *drafter;
    TriPiSoloSpecAdapter *solospec;
    TriPiResolvedPlan  plan;
    bool               npu_lazy_pending;
    bool               npu_lazy_failed;
    uint64_t           npu_needed_wbuf_bytes;
    uint64_t           npu_needed_dma_bytes;

    /* Reusable warm-path scratch buffers (zero steady-state heap allocations) */
    float             *h_buf;        /* [H] */
    float             *x_raw_buf;    /* [H] */
    float             *h_nextn_buf;  /* [HC * H] */
    float             *logits_buf;   /* [vocab] */
    int32_t           *gen_out_buf;
    int                gen_out_cap;
    double            *gen_itl_buf;
    int                gen_itl_cap;
    double            *gen_pass_ms_buf;
    double            *gen_pass_toks_buf;
    int                gen_pass_cap;
    float             *spec_h0;      /* [HC * H] */
    float             *spec_h1;      /* [HC * H] */
    float             *spec_h2;      /* [HC * H] */
    float             *spec_h3;      /* [H] */
    float             *spec_hall;    /* [17 * H] */
    TriPiLoraAdapter  *lora;         /* optional runtime PEFT LoRA adapter (must outlive tripi_v4_moe_destroy) */
    float              lora_scale_mult; /* active runtime LoRA scale multiplier (default 1.0f) */
    TriPiSpecGateStats spec_gate;    /* speculation auto-gate aggregate (W1); never reset per request */
    TriPiSpecEconPrior spec_prior;   /* per-engine persisted adaptive-k steady cost & weak acceptance prior */
    pthread_mutex_t    spec_prior_mu;/* protects spec_prior */
    TriPiGenPhaseStats last_phase_stats; /* per-phase ms/committed-tok telemetry from last generate */

    /* R7: model registry descriptor, coarse backend ops facade, and typed resolved config.
     * resolved_cfg is populated during init and never mutated afterward; runtime updates
     * publish deduplicated immutable snapshots via resolved_cfg_pub for race-free readers. */
    const TriPiArchDescriptor *arch_desc;
    const TriPiBackendOps     *ops;
    void                      *ops_ctx;
    TriPiResolvedConfig        resolved_cfg;
    _Atomic(const TriPiResolvedConfig *) resolved_cfg_pub;
    TriPiResolvedCfgNode      *resolved_cfg_nodes;

    /* Phase 3C: explicit handle-based libtripi_v4 runtime & family handles + CIX drafter contexts */
    TriPiRuntime              *v4_rt;
    TriPiV4Dense              *v4_dense;
    TriPiV4Moe                *v4_moe;
    TriPiV4Q4                 *v4_q4;
    TriPiV4GptOss             *v4_gptoss;
    TriPiV4Eagle3             *v4_eagle3;
    void                      *cix_dflash2_ctx;
    void                     *(*cix_df_bind)(void *);
    void                      (*cix_df_destroy)(void *);
    void                      *cix_zaya_ctx;
    void                     *(*cix_zd_bind)(void *);
    void                      (*cix_zd_destroy)(void *);

    /* W2: per-phase runtime placement policy (strictly separate from resource ownership) */
    int                        w2_pf_threads;     /* 0 = default (spawned) */
    int                        w2_dec_threads;    /* 0 = default (spawned) */
    int                        w2_pf_allow_npu;   /* -1 = default, 0 = force CPU, 1 = allow NPU */
    int                        w2_pf_allow_gpu;   /* -1 = default, 0 = force CPU head, 1 = allow GPU head */
    int                        w2_dec_allow_gpu;  /* -1 = default, 0 = force CPU head, 1 = allow GPU head */
    bool                       w2_gpu_user_explicit; /* caller passed explicit gpu_head_frac > 0 */

    /* Explicit per-phase thread overrides (CLI / catalog / API / env); take precedence over W2.
     * phase_thr_packed packs [0..15]=override_pf, [16..31]=override_dec, [32..39]=src_pf,
     * [40..47]=src_dec into a single atomic word for tear-free concurrent reads and writes. */
    int                        req_n_threads;        /* caller explicit cfg.n_threads (0 = auto) */
    int                        d27_base_coop_threads;/* immutable v4_rt cooperative baseline for lazy dense27b attach */
    _Atomic uint64_t           phase_thr_packed;
    pthread_mutex_t            phase_thr_mu;         /* serializes set_phase_threads + resolved_cfg_nodes */
    bool                       phase_thr_mu_init;

    /* S2: process-wide device lease, reservation mask, fault isolation & tracked TLS contexts */
    TriPiDeviceLease           dev_lease;
    uint32_t                   reserved_dev_mask;
    uint32_t                   mandatory_dev_mask;
    bool                       unreserved_cpu_only;
    bool                       gpu_head_faulted;
    TriPiBoundCtx              ctx_cix_df;
    TriPiBoundCtx              ctx_cix_zd;
};

static inline void tripi_eng_bind_ctx(const TriPiEngine *eng) {
    (void)tripi_engine_bind_context(eng);
}

static inline uint64_t tripi_eng_pack_phase_thr(int pf, int dec,
                                                TriPiCfgSource src_pf,
                                                TriPiCfgSource src_dec) {
    uint64_t u_pf  = (pf  > 0) ? ((uint64_t)(unsigned int)pf  & 0xFFFFULL) : 0ULL;
    uint64_t u_dec = (dec > 0) ? ((uint64_t)(unsigned int)dec & 0xFFFFULL) : 0ULL;
    uint64_t u_spf = ((uint64_t)(unsigned int)src_pf  & 0xFFULL);
    uint64_t u_sdc = ((uint64_t)(unsigned int)src_dec & 0xFFULL);
    return u_pf | (u_dec << 16) | (u_spf << 32) | (u_sdc << 40);
}

static inline void tripi_eng_unpack_phase_thr(uint64_t packed,
                                              int *out_pf, int *out_dec,
                                              TriPiCfgSource *out_src_pf,
                                              TriPiCfgSource *out_src_dec) {
    if (out_pf)      *out_pf      = (int)(packed & 0xFFFFULL);
    if (out_dec)     *out_dec     = (int)((packed >> 16) & 0xFFFFULL);
    if (out_src_pf)  *out_src_pf  = (TriPiCfgSource)((packed >> 32) & 0xFFULL);
    if (out_src_dec) *out_src_dec = (TriPiCfgSource)((packed >> 40) & 0xFFULL);
}

/* Core helpers (tripi_engine_c.c) */
void        tripi_eng_keep_add(KeepList *kl, void *p);
void        tripi_eng_keep_free_all(KeepList *kl);
const char *tripi_eng_keep_strdup(KeepList *kl, const char *s);

/* Backend policy, cache discovery & lazy initialization (tripi_engine_backend.c) */
bool tripi_eng_gpu_head_wants_q4(const TriPiGgufTensor *out_t, bool has_q4_fn);
int  tripi_eng_init_gpu_head(TriPiEngine *eng, const TriPiGgufTensor *out_t, float frac);
int  tripi_eng_init_gpu_shared(TriPiEngine *eng);
void tripi_eng_free_gpu_shared(TriPiEngine *eng);
bool tripi_eng_arch_supports_tnpu_moe(const char *arch);
int  tripi_eng_validate_npu_manifest(const TriPiEngine *eng, const char *npu_dir);
int  tripi_eng_attach_npu_internal(TriPiEngine *eng, TriPiNpuMoe *npu, bool take_ownership);
int  tripi_eng_validate_json_fingerprint(const TriPiEngine *eng, const char *npu_dir,
                                         const char *json_name, bool require_file);
bool tripi_eng_discover_gemma4_cache(const TriPiEngine *eng, char out_dir[1024]);
bool tripi_eng_discover_dense27b_cache(const TriPiEngine *eng, char out_dir[1024]);
bool tripi_eng_try_lazy_dense27b_init(TriPiEngine *eng);
bool tripi_eng_try_lazy_npu_init(TriPiEngine *eng);

/* Model family loaders (tripi_engine_load.c) */
bool tripi_eng_gguf_has_loopres_tensors(const TriPiGguf *g);
int  tripi_eng_load_dense_gqa(TriPiEngine *eng);
int  tripi_eng_load_moe_family(TriPiEngine *eng);
int  tripi_eng_load_qwen4(TriPiEngine *eng);
int  tripi_eng_load_gptoss(TriPiEngine *eng);
int  tripi_eng_load_nemotron_h(TriPiEngine *eng);
int  tripi_eng_load_ideogram4_diag(TriPiEngine *eng);

/* Nemotron-H MoE coarse backend ops (tripi_engine_c.c -> tripi_registry.c) */
void tripi_eng_nh_ops_destroy(void *ctx);
void tripi_eng_nh_ops_reset(void *ctx);

/* CHSP v1 hybrid-state wrappers (tripi_engine_c.c). Both require a loaded
 * Nemotron-H model; restore always clears nh_logits_ready so the next
 * prefill/decode recomputes logits from the restored state. */
size_t tripi_engine_nh_chsp_size(const struct TriPiEngine *eng,
                               size_t position_contract_len,
                               size_t layer_pattern_len);
int tripi_engine_nh_chsp_serialize(const struct TriPiEngine *eng,
                                const uint8_t model_fp[32],
                                const uint8_t tok_fp[32],
                                const uint8_t adapter_fp[32],
                                const uint8_t prefix_sha[32],
                                const char *position_contract,
                                const char *layer_pattern,
                                uint8_t *out_buf,
                                size_t out_cap,
                                size_t *out_len);
/* Pure page validation against the served model: envelope, page tmax, geometry,
 * model / tokenizer / adapter fingerprints, and every payload invariant.
 * Mutates nothing; expected_adapter_fp may be NULL to skip the adapter check. */
int tripi_engine_nh_chsp_validate(const struct TriPiEngine *eng,
                               const uint8_t *buf,
                               size_t len,
                               const uint8_t expected_model_fp[32],
                               const uint8_t expected_tok_fp[32],
                               const uint8_t expected_adapter_fp[32],
                               char *err,
                               size_t err_cap);
int tripi_engine_nh_chsp_restore(struct TriPiEngine *eng,
                              const uint8_t *buf,
                              size_t len,
                              const uint8_t expected_model_fp[32],
                              const uint8_t expected_tok_fp[32],
                              const uint8_t expected_adapter_fp[32],
                              char *err,
                              size_t err_cap);
int tripi_engine_nh_chsp_restore_attn_only(struct TriPiEngine *eng,
                                        const uint8_t *buf,
                                        size_t len,
                                        const uint8_t expected_model_fp[32],
                                        const uint8_t expected_tok_fp[32],
                                        const uint8_t expected_adapter_fp[32],
                                        char *err,
                                        size_t err_cap);
/* Qwen4 `MHSP` v1 hybrid-state wrappers (tripi_engine_c.c). Single-stream
 * Qwen4 prefill/decode runs against the LIVE Q4 state, so a page is staged into
 * the reserved hybrid scratch slot, copied into live state, and the scratch slot
 * is reset immediately. Every entry point fails closed. */
size_t tripi_engine_q4_mhsp_size(struct TriPiEngine *eng, int n_pos);
int tripi_engine_q4_mhsp_serialize(struct TriPiEngine *eng,
                                int n_pos,
                                const uint8_t model_fp[32],
                                const uint8_t tok_fp[32],
                                const uint8_t adapter_fp_opt[32],
                                const uint8_t prefix_sha_opt[32],
                                uint8_t *out_buf,
                                size_t out_cap,
                                size_t *out_len);
/* tripi_v4_q4_mhsp_validate is declared in tripi_v4_families.h and exported by libtripi_v4.so. */
int tripi_engine_q4_mhsp_validate(struct TriPiEngine *eng,
                              const uint8_t *buf,
                              size_t len,
                              const uint8_t expected_model_fp[32],
                              const uint8_t expected_tok_fp[32],
                              const uint8_t expected_adapter_fp[32],
                              char *err,
                              size_t err_cap);
int tripi_engine_q4_mhsp_restore(struct TriPiEngine *eng,
                              const uint8_t *buf,
                              size_t len,
                              const uint8_t expected_model_fp[32],
                              const uint8_t expected_tok_fp[32],
                              const uint8_t expected_adapter_fp[32],
                              int *out_n_pos,
                              char *err,
                              size_t err_cap);
int tripi_engine_q4_mhsp_restore_qsa_only(struct TriPiEngine *eng,
                                       const uint8_t *buf,
                                       size_t len,
                                       const uint8_t expected_model_fp[32],
                                       const uint8_t expected_tok_fp[32],
                                       const uint8_t expected_adapter_fp[32],
                                       int *out_n_pos,
                                       char *err,
                                       size_t err_cap);
void tripi_engine_q4_mhsp_reset_slot(struct TriPiEngine *eng);

/* Cascade (Nemotron-H) hybrid-state helpers used by the scheduler on every
 * hybrid-state request exit so no restored state can leak into the next turn. */
void   tripi_engine_nh_chsp_reset(struct TriPiEngine *eng);
int32_t tripi_engine_nh_chsp_pos(const struct TriPiEngine *eng);

int  tripi_eng_nh_ops_prefill(void *ctx, const int32_t *ids, const float *embeds_opt,
                              int n, int pos0, bool do_head, float *out_h, int32_t *out_tok);
int  tripi_eng_nh_ops_step(void *ctx, int32_t tok, int pos, float *out_h, int32_t *out_tok);
int  tripi_eng_nh_ops_body_step(void *ctx, int32_t tok, int pos, float *out_h);
int  tripi_eng_nh_ops_logits(void *ctx, const float *h, float *out_logits);

/* Internal head/verify/prefill/error helpers (tripi_engine_c.c -> tripi_generate.c) */
int32_t tripi_eng_run_q4_head(TriPiEngine *eng, const float *h_final);
int32_t tripi_eng_run_moe_head(TriPiEngine *eng, const float *x_raw, const float *h_norm);
void    tripi_eng_run_moe_head_batch(TriPiEngine *eng, const float *h_all, int m_ver, int32_t *out_ids);
int     tripi_eng_moe_verify_batch(TriPiEngine *eng, const int32_t *toks, int m_ver, int pos,
                                   int32_t *out_ids, float *out_h_all);
void    tripi_eng_clear_backend_err(TriPiEngine *eng);
int     tripi_eng_check_backend_err(TriPiEngine *eng);
void    tripi_eng_apply_phase_threads(TriPiEngine *eng, TriPiExecPhase phase);
void    tripi_eng_apply_dense27b_phase_threads_to(const TriPiEngine *eng, TriPiDense27BRunner *dr);
void    tripi_eng_sync_dense27b_phase_threads(TriPiEngine *eng);
void    tripi_eng_reset_kv_only(TriPiEngine *eng);
int     tripi_eng_prefill_moe_hetero_phase(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                           int n, int pos0, bool do_head, TriPiExecPhase phase,
                                           float *out_h, int32_t *out_tok);
int     tripi_eng_prefill_moe_hetero(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                     int n, int pos0, bool do_head, float *out_h, int32_t *out_tok);
int     tripi_eng_prefill_q4_hetero(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                    int n, int pos0, bool do_head, float *out_h, int32_t *out_tok);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ENGINE_PRIV_H */
