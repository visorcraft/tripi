/*
 * test_multi_instance.c - R1 multi-instance same-family isolation, R4b typed binding,
 *                         and S2 engine isolation, device lease, pre-attach rejection,
 *                         third-thread destroy, deferred shared-bank teardown,
 *                         unreserved CPU suppression, and quarantine tests.
 */
#define _GNU_SOURCE
#include "tripi_backend_bind.h"
#include "tripi_device_lease.h"
#include "tripi_engine_c.h"
#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_gguf.h"
#include "tripi_registry.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return -1; \
    } \
} while (0)

/* ============================================================================
 * Instrumented Mock v4 Backend Layer for Real tripi_engine_create() / destroy()
 * ============================================================================ */
struct TriPiRuntime {
    int id;
    int spawned_threads;
    _Atomic int active_threads;
    _Atomic int destroyed;
};

struct TriPiV4Dense {
    int id;
    int32_t bias;
    int32_t kv_hash;
    int32_t pos;
    _Atomic int freed;
};

struct TriPiV4Moe {
    int id;
    int32_t bias;
    int32_t kv_hash;
    int32_t pos;
    _Atomic int slot_frees;
    _Atomic int freed;
    _Atomic int destroyed;
};

struct TriPiV4Q4 {
    int id;
    _Atomic int slot_frees;
    _Atomic int freed;
};

static _Atomic int g_next_mock_ctx_id   = 1;
static _Atomic int g_fail_next_load     = 0;
static _Atomic int g_load_calls         = 0;
static _Atomic int g_gemma4_open_calls  = 0;
static _Atomic int g_npu_probe_calls     = 0;
static _Atomic int g_drafter_open_calls  = 0;
static _Atomic int g_drafter_open_succeed = 0;
static _Atomic int g_moe_set_aux_calls   = 0;
static _Atomic int g_zaya_open_calls     = 0;
static _Atomic int g_solospec_detaches   = 0;
static _Atomic int g_rt_creates          = 0;
static _Atomic int g_rt_active_threads   = 4;
static _Atomic int g_mock_moe_bias_next  = 3;
static _Atomic int g_obs_dense_pf_thr    = 0;
static _Atomic int g_obs_dense_step_thr  = 0;
static _Atomic int g_obs_moe_pf_thr      = 0;
static _Atomic int g_obs_moe_step_thr    = 0;
static _Atomic int g_obs_moe_bstep_thr   = 0;
static _Atomic int g_obs_moe_verify_thr  = 0;
static _Atomic int g_obs_moe_batch_thr   = 0;
static _Atomic int g_obs_moe_head_thr    = 0;
static _Atomic int g_obs_moe_hbatch_thr  = 0;
static _Atomic int g_obs_moe_hetero_thr  = 0;
static _Atomic int g_obs_d27_attn_thr    = 0;
static _Atomic int g_obs_d27_ffn_thr     = 0;
static _Atomic int g_obs_d27_batch_thr   = 0;
static _Atomic int g_obs_q4_pf_thr       = 0;
static _Atomic int g_obs_q4_step_thr     = 0;
static _Atomic int g_obs_q4_bstep_thr    = 0;
static _Atomic int g_obs_q4_batch_thr    = 0;
static _Atomic int g_mock_d27_enable     = 0;
static _Atomic int g_mock_npu_moe_enable = 0;

static void reset_mock_counters(void) {
    atomic_store(&g_fail_next_load, 0);
    atomic_store(&g_load_calls, 0);
    atomic_store(&g_gemma4_open_calls, 0);
    atomic_store(&g_npu_probe_calls, 0);
    atomic_store(&g_drafter_open_calls, 0);
    atomic_store(&g_moe_set_aux_calls, 0);
    atomic_store(&g_zaya_open_calls, 0);
    atomic_store(&g_solospec_detaches, 0);
}

uint32_t tripi_v4_abi_version(void) { return TRIPI_V4_ABI_VERSION; }
int tripi_runtime_create(const TriPiRuntimeConfig *cfg, TriPiRuntime **out) {
    if (!out) return TRIPI_EINVAL;
    TriPiRuntime *rt = (TriPiRuntime *)calloc(1, sizeof(*rt));
    if (!rt) return TRIPI_ENOMEM;
    rt->id = atomic_fetch_add(&g_next_mock_ctx_id, 1);
    int nt = (cfg && cfg->worker_count > 0) ? (int)cfg->worker_count : 1;
    rt->spawned_threads = nt;
    atomic_store(&rt->active_threads, nt);
    atomic_fetch_add(&g_rt_creates, 1);
    atomic_store(&g_rt_active_threads, nt);
    *out = rt;
    return TRIPI_OK;
}
void tripi_runtime_destroy(TriPiRuntime *rt) {
    if (!rt) return;
    atomic_store(&rt->destroyed, 1);
    free(rt);
}
int tripi_runtime_set_active_threads(TriPiRuntime *rt, int n_active) {
    int sp = rt ? rt->spawned_threads : 4;
    int nt = n_active > 0 ? n_active : 1;
    if (sp > 0 && nt > sp) nt = sp;
    if (rt) atomic_store(&rt->active_threads, nt);
    atomic_store(&g_rt_active_threads, nt);
    return nt;
}
int tripi_runtime_get_spawned_threads(const TriPiRuntime *rt) { return rt ? rt->spawned_threads : 4; }
int tripi_runtime_get_active_threads(const TriPiRuntime *rt) {
    return rt ? atomic_load(&rt->active_threads) : atomic_load(&g_rt_active_threads);
}
void tripi_runtime_pin_caller(TriPiRuntime *rt) { (void)rt; }
void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) { (void)rt; }
int  tripi_v4_row_type_supported(int ggml_type, int K) { (void)ggml_type; (void)K; return 1; }
int  tripi_v4_dequant_rows_to_q8(TriPiRuntime *rt, const uint8_t *src, int t, const int32_t *r, int nr, int K, int8_t *q, uint16_t *s) {
    (void)rt; (void)src; (void)t; (void)r; (void)nr; (void)K; (void)q; (void)s; return -1;
}
int  tripi_v4_dequant_rows_to_q8_f32s(TriPiRuntime *rt, const uint8_t *src, int t, const int32_t *r, int nr, int K, int8_t *q, float *s) {
    (void)rt; (void)src; (void)t; (void)r; (void)nr; (void)K; (void)q; (void)s; return -1;
}
void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int t, const int32_t *r, int nr, int K, float *out) {
    (void)rt; (void)src; (void)t; (void)r; (void)nr; (void)K; (void)out;
}
bool tripi_pixel_is_model_path(const char *path) { (void)path; return false; }
bool tripi_eng_gguf_has_loopres_tensors(const TriPiGguf *g) { (void)g; return false; }

static TriPiV4Dense *mock_v4_dense_create(void) {
    TriPiV4Dense *c = (TriPiV4Dense *)calloc(1, sizeof(*c));
    if (c) c->id = atomic_fetch_add(&g_next_mock_ctx_id, 1);
    return c;
}
void tripi_v4_dense_destroy(TriPiV4Dense *d) {
    if (!d) return;
    atomic_store(&d->freed, 1);
    free(d);
}
void tripi_v4_dense_reset_kv(TriPiV4Dense *d) {
    if (d) {
        d->kv_hash = d->bias;
        d->pos     = 0;
    }
}
int32_t tripi_v4_dense_prefill(TriPiV4Dense *d, const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head) {
    if (!d || !ids || n <= 0) return -1;
    atomic_store(&g_obs_dense_pf_thr, atomic_load(&g_rt_active_threads));
    if (pos0 == 0) d->kv_hash = d->bias;
    int32_t h = d->kv_hash;
    for (int i = 0; i < n; i++) h = (h * 11 + ids[i] + (pos0 + i + 1) * 3) & 31;
    d->kv_hash = h;
    d->pos     = pos0 + n;
    if (out_h_opt) out_h_opt[0] = (float)h;
    return do_head ? ((h + 5) & 31) : -1;
}
int32_t tripi_v4_dense_step(TriPiV4Dense *d, int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val) {
    (void)head_r0; (void)head_r1; (void)out_best_val;
    if (!d) return -1;
    atomic_store(&g_obs_dense_step_thr, atomic_load(&g_rt_active_threads));
    int32_t h = (d->kv_hash * 5 + tok + (pos + 1) * 7) & 31;
    d->kv_hash = h;
    d->pos     = pos + 1;
    if (out_h_opt) out_h_opt[0] = (float)h;
    return (h + 3) & 31;
}

static TriPiV4Moe *mock_v4_moe_create(void) {
    TriPiV4Moe *c = (TriPiV4Moe *)calloc(1, sizeof(*c));
    if (c) {
        c->id   = atomic_fetch_add(&g_next_mock_ctx_id, 1);
        c->bias = atomic_fetch_add(&g_mock_moe_bias_next, 7);
    }
    return c;
}
void tripi_v4_moe_destroy(TriPiV4Moe *m) {
    if (!m) return;
    atomic_store(&m->freed, 1);
    atomic_store(&m->destroyed, 1);
    free(m);
}
void tripi_v4_moe_mtp_free(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_clear_error(TriPiV4Moe *m) { (void)m; }
int  tripi_v4_moe_get_last_error(const TriPiV4Moe *m) { (void)m; return 0; }
void tripi_v4_moe_reset_kv(TriPiV4Moe *m) {
    if (m) {
        m->kv_hash = m->bias;
        m->pos     = 0;
    }
}
void tripi_v4_moe_slot_free_all(TriPiV4Moe *m) {
    if (m) {
        atomic_fetch_add(&m->slot_frees, 1);
    }
}
int32_t tripi_v4_moe_prefill(TriPiV4Moe *m, const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head) {
    if (!m || !ids || n <= 0) return -1;
    atomic_store(&g_obs_moe_pf_thr, atomic_load(&g_rt_active_threads));
    if (pos0 == 0) m->kv_hash = m->bias;
    int32_t h = m->kv_hash;
    for (int i = 0; i < n; i++) h = (h * 13 + ids[i] + (pos0 + i + 1) * 5) & 31;
    m->kv_hash = h;
    m->pos     = pos0 + n;
    if (out_h_opt) out_h_opt[0] = (float)h;
    return do_head ? ((h + 7) & 31) : -1;
}
int32_t tripi_v4_moe_step(TriPiV4Moe *m, int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val) {
    (void)head_r0; (void)head_r1; (void)out_best_val;
    if (!m) return -1;
    atomic_store(&g_obs_moe_step_thr, atomic_load(&g_rt_active_threads));
    int32_t h = (m->kv_hash * 7 + tok + (pos + 1) * 9) & 31;
    m->kv_hash = h;
    m->pos     = pos + 1;
    if (out_h_opt) out_h_opt[0] = (float)h;
    return (h + 1) & 31;
}
void tripi_v4_moe_body_step(TriPiV4Moe *m, int32_t tok, int pos, float *out_x_raw, float *out_h_norm) {
    if (!m) return;
    atomic_store(&g_obs_moe_bstep_thr, atomic_load(&g_rt_active_threads));
    int32_t h = (m->kv_hash * 7 + tok + (pos + 1) * 9) & 31;
    m->kv_hash = h;
    m->pos     = pos + 1;
    if (out_x_raw)  out_x_raw[0]  = (float)h;
    if (out_h_norm) out_h_norm[0] = (float)h;
}
void tripi_v4_moe_verify_batch(TriPiV4Moe *m, const int32_t *toks, int m_ver, int pos,
                               int32_t *out_ids, float *out_h_all) {
    if (!m || !toks || m_ver <= 0) return;
    atomic_store(&g_obs_moe_verify_thr, atomic_load(&g_rt_active_threads));
    for (int i = 0; i < m_ver; i++) {
        if (out_ids)   out_ids[i] = (toks[i] + pos + i + 1) & 31;
        if (out_h_all) out_h_all[i] = (float)(i + 1);
    }
}
int tripi_v4_moe_batch_forward(TriPiV4Moe *m, int B, const int *slot_ids, const int *pos0s,
                               const int *lens, const int32_t *flat_ids, int is_verify,
                               int32_t *out_argmax_opt, float *out_h_final_opt) {
    (void)slot_ids; (void)pos0s; (void)flat_ids; (void)is_verify; (void)out_h_final_opt;
    if (!m || B <= 0 || !lens) return -1;
    atomic_store(&g_obs_moe_batch_thr, atomic_load(&g_rt_active_threads));
    if (out_argmax_opt) {
        for (int b = 0; b < B; b++) out_argmax_opt[b] = (b + 1) & 31;
    }
    return 0;
}
static _Atomic int g_mock_gpu_head_launches = 0;
static _Atomic int g_mock_moe_batch_argmax  = 0;

static void mock_batch_gpu_head_launch(const float *h, const float *w, float eps, int M) {
    (void)h; (void)w; (void)eps; (void)M;
    atomic_fetch_add(&g_mock_gpu_head_launches, 1);
}
static void mock_batch_gpu_head_wait_fail(int M, float *gmax, int32_t *gid, float *cmax, int32_t *cid,
                                          double *gms, double *cms) {
    for (int i = 0; i < M; i++) { gmax[i] = -1e30f; gid[i] = -1; cmax[i] = -1e30f; cid[i] = -1; }
    if (gms) *gms = 0.0;
    if (cms) *cms = 0.0;
}

void tripi_v4_moe_head_slice(TriPiV4Moe *m, const float *h_normed, int r0, int r1, float *out_val, int32_t *out_id) {
    (void)m; (void)h_normed; (void)r0; (void)r1;
    atomic_store(&g_obs_moe_head_thr, atomic_load(&g_rt_active_threads));
    if (out_val) *out_val = 1.0f;
    if (out_id)  *out_id  = 5;
}
void tripi_v4_moe_head_batch_argmax(TriPiV4Moe *m, const float *h_rows, int M_tok, int32_t *out_ids) {
    (void)m; (void)h_rows;
    atomic_fetch_add(&g_mock_moe_batch_argmax, 1);
    for (int i = 0; i < M_tok; i++) out_ids[i] = (i + 7) & 31;
}
void tripi_v4_moe_head_batch_slice(TriPiV4Moe *m, const float *h_rows, int M_tok, int r0, int r1, float *out_vals, int32_t *out_ids) {
    (void)m; (void)h_rows; (void)r0; (void)r1;
    atomic_store(&g_obs_moe_hbatch_thr, atomic_load(&g_rt_active_threads));
    for (int i = 0; i < M_tok; i++) { out_vals[i] = 1.0f; out_ids[i] = (i + 7) & 31; }
}
int tripi_v4_moe_num_loops(const TriPiV4Moe *m) { (void)m; return 1; }
int tripi_v4_moe_skip_loop_final_norm(const TriPiV4Moe *m) { (void)m; return 0; }
void tripi_v4_moe_get_loopres_info(const TriPiV4Moe *m, TriPiV4LoopResInfo *out) {
    (void)m; if (out) memset(out, 0, sizeof(*out));
}
void tripi_v4_moe_embed_batch(TriPiV4Moe *m, const int32_t *ids, int n) { (void)m; (void)ids; (void)n; }
void tripi_v4_moe_embed_override(TriPiV4Moe *m, const float *embeds, int n) { (void)m; (void)embeds; (void)n; }
void tripi_v4_moe_dense_attn_prep(TriPiV4Moe *m, int layer, int n, int pos0, float *npu_hin_va, float *gpu_hin_opt) {
    (void)m; (void)layer; (void)n; (void)pos0; (void)npu_hin_va; (void)gpu_hin_opt;
    atomic_store(&g_obs_d27_attn_thr, atomic_load(&g_rt_active_threads));
}
void tripi_v4_moe_dense_ffn_slice(TriPiV4Moe *m, int layer, int n, int ff_lo, int ff_hi) {
    (void)m; (void)layer; (void)n; (void)ff_lo; (void)ff_hi;
    atomic_store(&g_obs_d27_ffn_thr, atomic_load(&g_rt_active_threads));
}
void tripi_v4_moe_dense_merge_layer(TriPiV4Moe *m, int layer, int n, const float *npu_dout_va, const float *gpu_dout_opt) {
    (void)m; (void)layer; (void)n; (void)npu_dout_va; (void)gpu_dout_opt;
}
void tripi_v4_moe_get_last_x(TriPiV4Moe *m, int n, float *out_x_raw, float *out_h_norm) {
    (void)m; (void)n;
    if (out_x_raw)  out_x_raw[0]  = 1.0f;
    if (out_h_norm) out_h_norm[0] = 1.0f;
}
void tripi_v4_moe_get_all_h_norm(TriPiV4Moe *m, int n, float *out_h) {
    (void)m;
    if (out_h && n > 0) memset(out_h, 0, (size_t)n * 32u * sizeof(float));
}
int tripi_v4_moe_set_spec_capture(TriPiV4Moe *m, int enable, int M_tok) {
    (void)m; (void)enable; (void)M_tok; return 0;
}
int tripi_v4_moe_batch_begin(TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s,
                             const int32_t *lens, const int32_t *flat_ids, int is_verify) {
    (void)m; (void)slot_ids; (void)pos0s; (void)flat_ids; (void)is_verify;
    if (B <= 0 || !lens) return -1;
    int total = 0;
    for (int b = 0; b < B; b++) total += lens[b];
    return total;
}
void tripi_v4_moe_batch_attn_prep(TriPiV4Moe *m, int layer, int B, const int32_t *slot_ids,
                                  const int32_t *pos0s, const int32_t *lens, int is_verify, float *npu_hin_va) {
    (void)m; (void)layer; (void)B; (void)slot_ids; (void)pos0s; (void)lens; (void)is_verify; (void)npu_hin_va;
    atomic_store(&g_obs_d27_batch_thr, atomic_load(&g_rt_active_threads));
}
void tripi_v4_moe_batch_end(TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s,
                            const int32_t *lens, int is_verify, int emit_all_h,
                            float *out_h_final_opt, int32_t *out_argmax_opt) {
    (void)m; (void)slot_ids; (void)pos0s; (void)lens; (void)is_verify; (void)emit_all_h; (void)out_h_final_opt;
    if (out_argmax_opt) {
        for (int b = 0; b < B; b++) out_argmax_opt[b] = (b + 2) & 31;
    }
}
int tripi_v4_moe_cpu_layer_prep_npu_ex(
    TriPiV4Moe *m, int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    int copy_normed, const int32_t *s_ladder, int n_ladder, float *npu_in_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va, int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts, TriPiV4NpuPrepTelemetry *tel_out) {
    (void)m; (void)layer; (void)n; (void)pos0; (void)split_e; (void)ER; (void)SMAX; (void)Sg; (void)Sd;
    (void)zero_row; (void)copy_normed; (void)s_ladder; (void)n_ladder; (void)npu_in_va; (void)npu_tok_va;
    (void)npu_sg_va; (void)npu_sd_va; (void)npu_ent_va; (void)npu_wrow_va; (void)out_top_ids; (void)out_top_wts;
    if (tel_out) memset(tel_out, 0, sizeof(*tel_out));
    return 0;
}
void tripi_v4_moe_run_cpu_exps_cur(TriPiV4Moe *m, int layer, int n, const int32_t *top_ids,
                                   const float *top_wts, int exp_lo, int exp_hi) {
    (void)m; (void)layer; (void)n; (void)top_ids; (void)top_wts; (void)exp_lo; (void)exp_hi;
    atomic_store(&g_obs_moe_hetero_thr, atomic_load(&g_rt_active_threads));
}

void tripi_v4_moe_set_gpu_shexp(TriPiV4Moe *m, TriPiV4GpuShexpSubmitFn submit_fn, TriPiV4GpuShexpWaitAddFn wait_add_fn, int min_m, int max_m) {
    (void)m; (void)submit_fn; (void)wait_add_fn; (void)min_m; (void)max_m;
}

int tripi_v4_moe_set_solospec_lora(TriPiV4Moe *m, int nl, int rank, int wo_k, float scale, int fmt,
                                   const uint8_t *const *lora_a, const uint8_t *const *lora_b) {
    (void)m; (void)nl; (void)wo_k; (void)scale; (void)fmt;
    if (rank == 0 && lora_a == NULL && lora_b == NULL) {
        atomic_fetch_add(&g_solospec_detaches, 1);
    }
    return 0;
}

static TriPiV4Q4 *mock_v4_q4_create(void) {
    TriPiV4Q4 *q = (TriPiV4Q4 *)calloc(1, sizeof(*q));
    if (q) q->id = atomic_fetch_add(&g_next_mock_ctx_id, 1);
    return q;
}
void tripi_v4_q4_destroy(TriPiV4Q4 *q) {
    if (!q) return;
    atomic_store(&q->freed, 1);
    free(q);
}
void tripi_v4_q4_clear_error(TriPiV4Q4 *q) { (void)q; }
int  tripi_v4_q4_get_last_error(const TriPiV4Q4 *q) { (void)q; return 0; }
void tripi_v4_q4_slot_free_all(TriPiV4Q4 *q) {
    if (q) atomic_fetch_add(&q->slot_frees, 1);
}
void tripi_v4_q4_set_gpu_shexp(TriPiV4Q4 *q, TriPiV4GpuShexpSubmitFn submit_fn, TriPiV4GpuShexpWaitAddFn wait_add_fn, int min_m, int max_m) {
    (void)q; (void)submit_fn; (void)wait_add_fn; (void)min_m; (void)max_m;
}
int32_t tripi_v4_q4_prefill(TriPiV4Q4 *q, const int32_t *ids, int n, int pos0, float *out_h_final_opt, int do_head) {
    (void)pos0;
    if (!q || !ids || n <= 0) return -1;
    atomic_store(&g_obs_q4_pf_thr, atomic_load(&g_rt_active_threads));
    if (out_h_final_opt) out_h_final_opt[0] = 1.0f;
    return do_head ? 3 : -1;
}
int32_t tripi_v4_q4_step(TriPiV4Q4 *q, int32_t tok, int pos, float *out_h_final_opt, int head_r0, int head_r1, float *out_best_val) {
    (void)tok; (void)pos; (void)head_r0; (void)head_r1; (void)out_best_val;
    if (!q) return -1;
    atomic_store(&g_obs_q4_step_thr, atomic_load(&g_rt_active_threads));
    if (out_h_final_opt) out_h_final_opt[0] = 2.0f;
    return 4;
}
void tripi_v4_q4_body_step(TriPiV4Q4 *q, int32_t tok, int pos, float *out_h_final, float *out_h_nextn_opt) {
    (void)tok; (void)pos; (void)out_h_nextn_opt;
    if (!q) return;
    atomic_store(&g_obs_q4_bstep_thr, atomic_load(&g_rt_active_threads));
    if (out_h_final) out_h_final[0] = 2.0f;
}
int tripi_v4_q4_batch_forward(TriPiV4Q4 *q, int B, const int32_t *slot_ids, const int32_t *pos0s,
                              const int32_t *lens, const int32_t *flat_ids, int is_verify,
                              int32_t *out_argmax_opt, float *out_h_final_opt, float *out_h_nextn_opt) {
    (void)slot_ids; (void)pos0s; (void)flat_ids; (void)is_verify; (void)out_h_final_opt; (void)out_h_nextn_opt;
    if (!q || B <= 0 || !lens) return -1;
    atomic_store(&g_obs_q4_batch_thr, atomic_load(&g_rt_active_threads));
    if (out_argmax_opt) {
        for (int b = 0; b < B; b++) out_argmax_opt[b] = (b + 4) & 31;
    }
    return 0;
}

struct TriPiDrafter {
    TriPiDrafterInfo info;
};

void tripi_v4_moe_set_aux_layers(TriPiV4Moe *m, const int32_t *layer_ids, int n_aux) {
    (void)m; (void)layer_ids;
    if (n_aux > 0) atomic_fetch_add(&g_moe_set_aux_calls, 1);
}

void tripi_solospec_close(TriPiSoloSpecAdapter *ss) { (void)ss; }
TriPiDrafter *tripi_drafter_open(const char *path, const TriPiGguf *g, const TriPiTokenizer *tok,
                                 const char *spv, int tmax, int u1, int u2, int hv,
                                 char *err, size_t err_cap) {
    (void)path; (void)g; (void)tok; (void)spv; (void)tmax; (void)u1; (void)u2; (void)hv;
    atomic_fetch_add(&g_drafter_open_calls, 1);
    if (atomic_load(&g_drafter_open_succeed) != 0) {
        TriPiDrafter *dr = (TriPiDrafter *)calloc(1, sizeof(*dr));
        if (dr) {
            dr->info.kind       = TRIPI_DRAFTER_DFLASH2;
            dr->info.nl         = 1;
            dr->info.H          = 32;
            dr->info.B          = 8;
            dr->info.n_aux      = 2;
            dr->info.pack_bytes = 4096u;
            dr->info.capture_layers[0] = 0;
            dr->info.capture_layers[1] = 1;
            return dr;
        }
    }
    if (err && err_cap) snprintf(err, err_cap, "mock drafter unavailable");
    return NULL;
}
void tripi_drafter_info(const TriPiDrafter *dr, TriPiDrafterInfo *out) {
    if (dr && out) *out = dr->info;
}
void tripi_drafter_close(TriPiDrafter *dr) { free(dr); }
TriPiZayaHeads *tripi_zaya_heads_open(const char *path, const TriPiTokenizer *tok, int vocab, int H,
                                      int qfmt, int hv, char *err, size_t err_cap) {
    (void)path; (void)tok; (void)vocab; (void)H; (void)qfmt; (void)hv;
    atomic_fetch_add(&g_zaya_open_calls, 1);
    if (err && err_cap) snprintf(err, err_cap, "mock zaya heads unavailable");
    return NULL;
}
void tripi_zaya_heads_close(TriPiZayaHeads *zh) { (void)zh; }
void tripi_lora_close(TriPiLoraAdapter *ad) { (void)ad; }
void tripi_pack_cache_close(TriPiPackCache *pc) { (void)pc; }
TriPiPackCache *tripi_pack_cache_open(const char *fp, const char *kind, const TriPiPackItemDesc *d, uint32_t n) {
    (void)fp; (void)kind; (void)d; (void)n; return NULL;
}
double tripi_pack_cache_madvise_ms(const TriPiPackCache *pc) { (void)pc; return 0.0; }
const uint8_t *tripi_pack_cache_ptr(const TriPiPackCache *pc, uint32_t i) { (void)pc; (void)i; return NULL; }
int tripi_pack_cache_save(const char *fp, const char *kind, const TriPiPackItemDesc *d, const uint8_t *const *p, uint32_t n) {
    (void)fp; (void)kind; (void)d; (void)p; (void)n; return -1;
}

int tripi_npu_g4_validate_file_v4(const char *dir, const char *name, TriPiG4BundleHeaderV4 *out, char *err, size_t cap) {
    (void)dir; (void)name; (void)out;
    atomic_fetch_add(&g_npu_probe_calls, 1);
    if (err && cap) snprintf(err, cap, "mock g4 bundle absent");
    return -1;
}
struct TriPiNpuDense27B {
    TriPiNpuDenseInfo info;
    float hin[8 * 32];
    float dout[3][8 * 32];
};

int tripi_npu_dense_validate_dir(const char *dir, TriPiDenseBundleHeader *out, char *err, size_t cap) {
    (void)dir;
    atomic_fetch_add(&g_npu_probe_calls, 1);
    if (atomic_load(&g_mock_d27_enable) != 0) {
        if (out) {
            memset(out, 0, sizeof(*out));
            out->nl  = 1;
            out->H   = 32;
            out->FF  = 64;
            out->fmt = TRIPI_NPU_DENSE_FMT_Q4T;
        }
        return 0;
    }
    if (err && cap) snprintf(err, cap, "mock dense27b bundle absent");
    return -1;
}
TriPiNpuDense27B *tripi_npu_dense_open(const char *npu_cache_dir, char *err_buf, size_t err_cap) {
    (void)npu_cache_dir;
    if (atomic_load(&g_mock_d27_enable) == 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "mock dense27b disabled");
        return NULL;
    }
    TriPiNpuDense27B *n = (TriPiNpuDense27B *)calloc(1u, sizeof(*n));
    if (!n) return NULL;
    n->info.nl       = 1;
    n->info.H        = 32;
    n->info.FF       = 64;
    n->info.ff_npu   = 32;
    n->info.fmt      = TRIPI_NPU_DENSE_FMT_Q4T;
    n->info.n_geoms  = 3;
    n->info.geoms[0] = 1;
    n->info.geoms[1] = 4;
    n->info.geoms[2] = 8;
    n->info.va_hin   = n->hin;
    n->info.va_dout[0] = n->dout[0];
    n->info.va_dout[1] = n->dout[1];
    n->info.va_dout[2] = n->dout[2];
    return n;
}
void tripi_npu_dense_close(TriPiNpuDense27B *npu) { free(npu); }
void tripi_npu_dense_info(const TriPiNpuDense27B *npu, TriPiNpuDenseInfo *out) {
    if (npu && out) *out = npu->info;
}
void tripi_npu_dense_stats(const TriPiNpuDense27B *npu, TriPiNpuMoeStats *out) {
    (void)npu; if (out) memset(out, 0, sizeof(*out));
}
void tripi_npu_dense_reset_stats(TriPiNpuDense27B *npu) { (void)npu; }
int  tripi_npu_dense_geom_index(const TriPiNpuDense27B *npu, int real_m) {
    if (!npu) return -1;
    for (int i = 0; i < npu->info.n_geoms; i++) {
        if (npu->info.geoms[i] == real_m) return i;
    }
    return -1;
}
int    tripi_npu_dense_is_quarantined(const TriPiNpuDense27B *npu) { (void)npu; return 0; }
int    tripi_npu_dense_last_error(const TriPiNpuDense27B *npu) { (void)npu; return 0; }
int    tripi_npu_dense_prefetch_async(TriPiNpuDense27B *npu, int layer) { (void)npu; (void)layer; return 0; }
int    tripi_npu_dense_submit_async(TriPiNpuDense27B *npu, int phase, int layer, int real_m) {
    (void)npu; (void)phase; (void)layer; (void)real_m; return 0;
}
double tripi_npu_dense_wait(TriPiNpuDense27B *npu) { (void)npu; return 0.001; }
int tripi_npu_validate_dir(const char *dir, TriPiNpuBundleHeader *out, char *err, size_t cap) {
    (void)dir; (void)out;
    atomic_fetch_add(&g_npu_probe_calls, 1);
    if (err && cap) snprintf(err, cap, "mock moe bundle absent");
    return -1;
}
TriPiNpuMoe *tripi_npu_moe_open(const char *dir, int split_e) {
    (void)dir; (void)split_e;
    atomic_fetch_add(&g_npu_probe_calls, 1);
    return NULL;
}
void tripi_npu_moe_close(TriPiNpuMoe *npu) { (void)npu; }
int  tripi_npu_moe_is_quarantined(const TriPiNpuMoe *npu) { (void)npu; return 0; }
void tripi_npu_moe_info(const TriPiNpuMoe *npu, TriPiNpuMoeInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (npu && atomic_load(&g_mock_npu_moe_enable) != 0) {
        out->nl      = 1;
        out->chunk_m = 32;
        out->split_e = 0;
        out->TOPK    = 2;
    }
}
void tripi_npu_moe_stats(const TriPiNpuMoe *npu, TriPiNpuMoeStats *out) { (void)npu; if (out) memset(out, 0, sizeof(*out)); }
TriPiGemma4Runner *tripi_gemma4_open(const char *dir, const TriPiGguf *g, const char *spv, bool allow_split, char *err, size_t cap) {
    (void)dir; (void)g; (void)spv; (void)allow_split;
    atomic_fetch_add(&g_gemma4_open_calls, 1);
    if (err && cap) snprintf(err, cap, "mock gemma4 open fail");
    return NULL;
}
void tripi_gemma4_close(TriPiGemma4Runner *r) { (void)r; }

int tripi_eng_load_dense_gqa(TriPiEngine *eng) {
    atomic_fetch_add(&g_load_calls, 1);
    if (atomic_exchange(&g_fail_next_load, 0) != 0) return -1;
    eng->v4_dense = mock_v4_dense_create();
    if (!eng->v4_dense) return -1;
    eng->v4_dense->bias = 5;
    eng->HC = 1;
    eng->info.family = TRIPI_FAMILY_DENSE;
    eng->info.nl = 1; eng->info.H = 16; eng->info.NH = 2; eng->info.NKV = 1;
    eng->info.HD = 8; eng->info.FF = 32; eng->info.vocab = 32; eng->info.tmax = eng->cfg.tmax;
    return 0;
}

int tripi_eng_load_moe_family(TriPiEngine *eng) {
    atomic_fetch_add(&g_load_calls, 1);
    if (atomic_exchange(&g_fail_next_load, 0) != 0) return -1;
    eng->v4_moe = mock_v4_moe_create();
    if (!eng->v4_moe) return -1;
    eng->HC = 1;
    eng->info.family = TRIPI_FAMILY_MOE;
    eng->info.nl = 1; eng->info.H = 32; eng->info.NH = 2; eng->info.NKV = 1;
    eng->info.HD = 16; eng->info.NE = (int)tripi_gguf_arch_i64(eng->gguf, "expert_count", 0);
    eng->info.TOPK = (int)tripi_gguf_arch_i64(eng->gguf, "expert_used_count", 0);
    eng->info.FF = 64; eng->info.vocab = 32; eng->info.tmax = eng->cfg.tmax;
    eng->info.can_batch = true;
    return 0;
}

int tripi_eng_load_qwen4(TriPiEngine *eng) {
    atomic_fetch_add(&g_load_calls, 1);
    if (atomic_exchange(&g_fail_next_load, 0) != 0) return -1;
    eng->v4_q4 = mock_v4_q4_create();
    if (!eng->v4_q4) return -1;
    eng->HC = 1;
    eng->info.family = TRIPI_FAMILY_QWEN4;
    eng->info.nl = 1; eng->info.H = 32; eng->info.NH = 2; eng->info.NKV = 1;
    eng->info.HD = 16; eng->info.NE = (int)tripi_gguf_arch_i64(eng->gguf, "expert_count", 8);
    eng->info.TOPK = (int)tripi_gguf_arch_i64(eng->gguf, "expert_used_count", 2);
    eng->info.FF = 64; eng->info.vocab = 32; eng->info.tmax = eng->cfg.tmax;
    eng->info.can_batch = true;
    return 0;
}

/* ============================================================================
 * Minimal GGUF v3 Fixture Writer (llama / qwen3moe / qwen35 / gemma4)
 * ============================================================================ */
static void w_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w_f32(FILE *f, float v)    { fwrite(&v, 4, 1, f); }
static void w_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void w_str(FILE *f, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    w_u64(f, l);
    if (l > 0) fwrite(s, 1, (size_t)l, f);
}
static void w_kv_str(FILE *f, const char *k, const char *v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_STRING); w_str(f, v);
}
static void w_kv_u32(FILE *f, const char *k, uint32_t v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_UINT32); w_u32(f, v);
}
static void w_kv_f32(FILE *f, const char *k, float v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_FLOAT32); w_f32(f, v);
}
static void w_kv_str_arr(FILE *f, const char *k, const char *const *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_STRING); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_str(f, vals[i]);
}
static void w_kv_f32_arr(FILE *f, const char *k, const float *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_FLOAT32); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_f32(f, vals[i]);
}

typedef struct {
    char     name[96];
    uint32_t ndims;
    uint64_t dims[2];
    int32_t  ggml_type;
    size_t   nbytes;
    uint64_t offset;
} FixTensor;

static void ft_add(FixTensor *arr, int *n, const char *name, uint32_t nd, uint64_t d0, uint64_t d1) {
    FixTensor *t = &arr[(*n)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = nd; t->dims[0] = d0; t->dims[1] = d1;
    t->ggml_type = 0; /* F32 */
    t->nbytes = (size_t)(d0 * (nd >= 2 ? d1 : 1u) * 4u);
}

static int write_fixture_gguf(const char *path, const char *arch, uint32_t H, uint32_t NH,
                              uint32_t NKV, uint32_t HD, uint32_t FF, uint32_t ne, uint32_t topk,
                              bool dense_blk_tensors) {
    static const char *const VOCAB[32] = {
        "<unk>","<s>","</s>","a","b","c","d","e","f","g","h","i","j","k","l","m",
        "n","o","p","q","r","s","t","u","v","w","x","y","z","0","1","2"
    };
    float scores[32];
    for (int i = 0; i < 32; i++) scores[i] = 0.0f;

    FixTensor ts[24];
    int nt = 0;
    ft_add(ts, &nt, "token_embd.weight", 2, H, 32);
    ft_add(ts, &nt, "output_norm.weight", 1, H, 1);
    ft_add(ts, &nt, "output.weight", 2, H, 32);
    if (strcmp(arch, "qwen4exp") == 0) {
        ft_add(ts, &nt, "per_layer_token_embd.weight", 2, H, 32);
        ft_add(ts, &nt, "output_hc_norm.weight", 1, H, 1);
        ft_add(ts, &nt, "output_hc_down.weight", 2, H, H);
        ft_add(ts, &nt, "output_hc_up.weight", 2, H, H);
    }
    if (dense_blk_tensors) {
        uint64_t qd = (uint64_t)NH * HD, kvd = (uint64_t)NKV * HD;
        ft_add(ts, &nt, "blk.0.attn_norm.weight", 1, H, 1);
        ft_add(ts, &nt, "blk.0.ffn_norm.weight", 1, H, 1);
        ft_add(ts, &nt, "blk.0.attn_q.weight", 2, H, qd);
        ft_add(ts, &nt, "blk.0.attn_k.weight", 2, H, kvd);
        ft_add(ts, &nt, "blk.0.attn_v.weight", 2, H, kvd);
        ft_add(ts, &nt, "blk.0.attn_output.weight", 2, qd, H);
        ft_add(ts, &nt, "blk.0.ffn_gate.weight", 2, H, FF);
        ft_add(ts, &nt, "blk.0.ffn_up.weight", 2, H, FF);
        ft_add(ts, &nt, "blk.0.ffn_down.weight", 2, FF, H);
    }

    uint64_t off = 0;
    for (int i = 0; i < nt; i++) {
        off = (off + 31u) & ~31ULL;
        ts[i].offset = off;
        off += ts[i].nbytes;
    }

    uint64_t n_kv = 13 + (ne > 0 ? 2 : 0);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("GGUF", 1, 4, f);
    w_u32(f, 3u);
    w_u64(f, (uint64_t)nt);
    w_u64(f, n_kv);

    char k[128];
    w_kv_str(f, "general.architecture", arch);
    snprintf(k, sizeof(k), "%s.block_count", arch);                   w_kv_u32(f, k, 1u);
    snprintf(k, sizeof(k), "%s.embedding_length", arch);              w_kv_u32(f, k, H);
    snprintf(k, sizeof(k), "%s.attention.head_count", arch);          w_kv_u32(f, k, NH);
    snprintf(k, sizeof(k), "%s.attention.head_count_kv", arch);       w_kv_u32(f, k, NKV);
    snprintf(k, sizeof(k), "%s.attention.key_length", arch);          w_kv_u32(f, k, HD);
    snprintf(k, sizeof(k), "%s.feed_forward_length", arch);           w_kv_u32(f, k, FF);
    snprintf(k, sizeof(k), "%s.attention.layer_norm_rms_epsilon", arch); w_kv_f32(f, k, 1e-5f);
    snprintf(k, sizeof(k), "%s.rope.freq_base", arch);                w_kv_f32(f, k, 10000.0f);
    if (ne > 0) {
        snprintf(k, sizeof(k), "%s.expert_count", arch);              w_kv_u32(f, k, ne);
        snprintf(k, sizeof(k), "%s.expert_used_count", arch);         w_kv_u32(f, k, topk);
    }
    w_kv_str(f, "tokenizer.ggml.model", "llama");
    w_kv_str_arr(f, "tokenizer.ggml.tokens", VOCAB, 32);
    w_kv_f32_arr(f, "tokenizer.ggml.scores", scores, 32);
    w_kv_u32(f, "tokenizer.ggml.bos_token_id", 1u);

    for (int i = 0; i < nt; i++) {
        w_str(f, ts[i].name);
        w_u32(f, ts[i].ndims);
        for (uint32_t d = 0; d < ts[i].ndims; d++) w_u64(f, ts[i].dims[d]);
        w_u32(f, (uint32_t)ts[i].ggml_type);
        w_u64(f, ts[i].offset);
    }
    long cur = ftell(f);
    long pad = ((cur + 31L) & ~31L) - cur;
    for (long p = 0; p < pad; p++) fputc(0, f);
    uint8_t *zeros = (uint8_t *)calloc(1, (size_t)off);
    if (!zeros) { fclose(f); return -1; }
    fwrite(zeros, 1, (size_t)off, f);
    free(zeros);
    fclose(f);
    return 0;
}

/* ============================================================================
 * Part 1: Original R1 Synthetic Multi-Instance + Spec Prior + R4b Binding Tests
 * ============================================================================ */
#define MI_H     8
#define MI_VOCAB 64

typedef struct {
    int32_t seed_bias;
    int32_t kv_hash;
    int32_t pos;
    int     resets;
    int     destroys;
    int    *destroy_order_log;
    int    *destroy_order_idx;
    int     id;
} MiInstance;

static void mi_destroy(void *ctx) {
    MiInstance *st = (MiInstance *)ctx;
    if (!st) return;
    st->destroys++;
    if (st->destroy_order_log && st->destroy_order_idx) {
        int idx = __atomic_fetch_add(st->destroy_order_idx, 1, __ATOMIC_SEQ_CST);
        st->destroy_order_log[idx] = st->id;
    }
}

static void mi_reset(void *ctx) {
    MiInstance *st = (MiInstance *)ctx;
    if (!st) return;
    st->kv_hash = st->seed_bias;
    st->pos     = 0;
    st->resets++;
}

static int mi_prefill(void *ctx, const int32_t *ids, const float *embeds_opt,
                      int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    (void)embeds_opt;
    MiInstance *st = (MiInstance *)ctx;
    if (!st || !ids || n <= 0) return TRIPI_OPS_ERR_INVAL;
    if (pos0 == 0) st->kv_hash = st->seed_bias;
    int32_t h = st->kv_hash;
    for (int i = 0; i < n; i++) {
        h = (h * 11 + ids[i] + (pos0 + i + 1) * 3) % MI_VOCAB;
        if (h < 0) h += MI_VOCAB;
    }
    st->kv_hash = h;
    st->pos     = pos0 + n;
    if (out_h) {
        for (int j = 0; j < MI_H; j++) out_h[j] = (float)(h + j);
    }
    if (out_tok) *out_tok = do_head ? ((h + 5) % MI_VOCAB) : -1;
    return TRIPI_OPS_OK;
}

static int mi_step(void *ctx, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    MiInstance *st = (MiInstance *)ctx;
    if (!st) return TRIPI_OPS_ERR_INVAL;
    int32_t h = (st->kv_hash * 5 + tok + (pos + 1) * 7) % MI_VOCAB;
    if (h < 0) h += MI_VOCAB;
    st->kv_hash = h;
    st->pos     = pos + 1;
    if (out_h) {
        for (int j = 0; j < MI_H; j++) out_h[j] = (float)(h + j);
    }
    if (out_tok) *out_tok = (h + 3) % MI_VOCAB;
    return TRIPI_OPS_OK;
}

static bool match_mi_dense(const TriPiArchProbe *p) {
    return (p && p->arch && strcmp(p->arch, "mi-dense") == 0);
}

static const TriPiArchDescriptor g_mi_dense_desc = {
    .name              = "mi-dense",
    .family            = TRIPI_FAMILY_DENSE,
    .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_SYNTHETIC,
    .supported_kv_mask = TRIPI_KV_FMT_F16 | TRIPI_KV_FMT_Q8_0,
    .default_kv_type   = 0,
    .drafter_caps      = TRIPI_DRAFT_CAP_NONE,
    .max_batch         = 1,
    .max_slots         = 1,
    .match             = match_mi_dense,
    .ops               = {
        .destroy = mi_destroy,
        .reset   = mi_reset,
        .prefill = mi_prefill,
        .step    = mi_step,
    },
};

static TriPiEngine *make_mi_engine(MiInstance *st, int id, int32_t bias,
                                   int *log, int *log_idx) {
    memset(st, 0, sizeof(*st));
    st->id                = id;
    st->seed_bias         = bias;
    st->kv_hash           = bias;
    st->destroy_order_log = log;
    st->destroy_order_idx = log_idx;

    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family = TRIPI_FAMILY_DENSE;
    snprintf(info.arch, sizeof(info.arch), "mi-dense");
    info.H     = MI_H;
    info.vocab = MI_VOCAB;
    info.tmax  = 256;
    return tripi_engine_create_synthetic(&g_mi_dense_desc, st, &info, NULL);
}

static int run_solo_reference(int32_t bias, const int32_t *prompt, int n_prompt,
                              int n_steps, int32_t *out_toks) {
    MiInstance st;
    TriPiEngine *eng = make_mi_engine(&st, 0, bias, NULL, NULL);
    CHECK(eng != NULL, "solo engine create");
    int32_t tok = -1;
    CHECK(tripi_engine_prefill_ex(eng, prompt, n_prompt, 0, true, NULL, &tok) == 0, "solo prefill");
    out_toks[0] = tok;
    for (int s = 0; s < n_steps; s++) {
        int32_t nt = -1;
        CHECK(tripi_engine_step_ex(eng, tok, n_prompt + s, NULL, &nt) == 0, "solo step");
        out_toks[1 + s] = nt;
        tok = nt;
    }
    tripi_engine_destroy(eng);
    return 0;
}

typedef struct {
    TriPiEngine   *eng;
    const int32_t *prompt;
    int            n_prompt;
    int            n_steps;
    const int32_t *expected;
    int            iters;
    _Atomic int   *started_flag;
    _Atomic int   *stop_flag;
    int            rc;
} ThreadArg;

static void *worker_thread_fn(void *arg) {
    ThreadArg *a = (ThreadArg *)arg;
    a->rc = 0;
    for (int it = 0; it < a->iters; it++) {
        if (it == 1 && a->started_flag) atomic_store(a->started_flag, 1);
        tripi_engine_reset(a->eng);
        int32_t tok = -1;
        if (tripi_engine_prefill_ex(a->eng, a->prompt, a->n_prompt, 0, true, NULL, &tok) != 0 ||
            tok != a->expected[0]) {
            a->rc = -1;
            return NULL;
        }
        for (int s = 0; s < a->n_steps; s++) {
            int32_t nt = -1;
            if (tripi_engine_step_ex(a->eng, tok, a->n_prompt + s, NULL, &nt) != 0 ||
                nt != a->expected[1 + s]) {
                a->rc = -2;
                return NULL;
            }
            tok = nt;
        }
        if (a->stop_flag && atomic_load(a->stop_flag) && it >= 25) break;
    }
    return NULL;
}

static int test_interleave_and_destroy_orders(void) {
    const int32_t promptA[3] = { 1, 4, 9 };
    const int32_t promptB[4] = { 7, 2, 13, 5 };
    int32_t refA[7], refB[7];
    CHECK(run_solo_reference(3, promptA, 3, 6, refA) == 0, "solo ref A");
    CHECK(run_solo_reference(17, promptB, 4, 6, refB) == 0, "solo ref B");

    for (int order = 0; order < 2; order++) {
        int dlog[2] = { -1, -1 };
        int didx = 0;
        MiInstance stA, stB;
        TriPiEngine *engA = make_mi_engine(&stA, 1, 3, dlog, &didx);
        TriPiEngine *engB = make_mi_engine(&stB, 2, 17, dlog, &didx);
        CHECK(engA != NULL && engB != NULL, "same-family simultaneous create (order=%d)", order);

        int32_t tokA = -1, tokB = -1;
        CHECK(tripi_engine_prefill_ex(engA, promptA, 3, 0, true, NULL, &tokA) == 0 && tokA == refA[0],
              "interleaved prefill A");
        CHECK(tripi_engine_prefill_ex(engB, promptB, 4, 0, true, NULL, &tokB) == 0 && tokB == refB[0],
              "interleaved prefill B");

        for (int s = 0; s < 3; s++) {
            int32_t nA = -1, nB = -1;
            CHECK(tripi_engine_step_ex(engA, tokA, 3 + s, NULL, &nA) == 0 && nA == refA[1 + s],
                  "interleaved step A[%d]", s);
            CHECK(tripi_engine_step_ex(engB, tokB, 4 + s, NULL, &nB) == 0 && nB == refB[1 + s],
                  "interleaved step B[%d]", s);
            tokA = nA;
            tokB = nB;
        }

        tripi_engine_reset(engA);
        CHECK(stA.resets == 1 && stB.resets == 0, "independent reset counts");
        CHECK(tripi_engine_prefill_ex(engA, promptA, 3, 0, true, NULL, &tokA) == 0 && tokA == refA[0],
              "re-prefill A after reset");
        for (int s = 0; s < 3; s++) {
            int32_t nA = -1, nB = -1;
            CHECK(tripi_engine_step_ex(engB, tokB, 4 + 3 + s, NULL, &nB) == 0 && nB == refB[1 + 3 + s],
                  "B unaffected after A reset [%d]", s);
            CHECK(tripi_engine_step_ex(engA, tokA, 3 + s, NULL, &nA) == 0 && nA == refA[1 + s],
                  "A fresh decode after reset [%d]", s);
            tokA = nA;
            tokB = nB;
        }

        if (order == 0) {
            tripi_engine_destroy(engA);
            tripi_engine_destroy(engB);
            CHECK(dlog[0] == 1 && dlog[1] == 2, "destroy order A-then-B");
        } else {
            tripi_engine_destroy(engB);
            tripi_engine_destroy(engA);
            CHECK(dlog[0] == 2 && dlog[1] == 1, "destroy order B-then-A");
        }
        CHECK(stA.destroys == 1 && stB.destroys == 1, "both destroyed exactly once");
    }

    {
        MiInstance stA, stB;
        TriPiEngine *engA = make_mi_engine(&stA, 10, 3, NULL, NULL);
        TriPiEngine *engB = make_mi_engine(&stB, 20, 17, NULL, NULL);
        CHECK(engA != NULL && engB != NULL, "concurrent create");

        ThreadArg argA = { engA, promptA, 3, 6, refA, 200, NULL, NULL, 0 };
        ThreadArg argB = { engB, promptB, 4, 6, refB, 200, NULL, NULL, 0 };
        pthread_t tA, tB;
        CHECK(pthread_create(&tA, NULL, worker_thread_fn, &argA) == 0, "spawn tA");
        CHECK(pthread_create(&tB, NULL, worker_thread_fn, &argB) == 0, "spawn tB");
        pthread_join(tA, NULL);
        pthread_join(tB, NULL);
        CHECK(argA.rc == 0 && argB.rc == 0, "concurrent execution parity (rcA=%d rcB=%d)", argA.rc, argB.rc);

        tripi_engine_destroy(engB);
        tripi_engine_destroy(engA);
    }
    return 0;
}

static int test_r4b_typed_binding_absence(void) {
    TriPiCixOps    cix;
    TriPiVisionOps vis;
    TriPiVpuOps    vpu;
    TriPiRecallOps rec;
    char err[256];

    err[0] = '\0';
    CHECK(tripi_bind_cix_ops("/nonexistent/tripi_r4b_dir", &cix, err, sizeof(err)) != 0,
          "absent libtripi_cix.so must fail cleanly");
    CHECK(err[0] != '\0' && cix.dl == NULL && cix.init_pool == NULL, "cix error & zeroed ops");

    err[0] = '\0';
    CHECK(tripi_bind_vision_ops("/nonexistent/tripi_r4b_dir", &vis, err, sizeof(err)) != 0,
          "absent libtripi_vision.so must fail cleanly");
    CHECK(err[0] != '\0' && vis.dl == NULL && vis.encode == NULL, "vision error & zeroed ops");

    err[0] = '\0';
    CHECK(tripi_bind_vpu_ops("/nonexistent/tripi_r4b_dir", &vpu, err, sizeof(err)) != 0,
          "absent libtripi_vpu.so must fail cleanly");
    CHECK(err[0] != '\0' && vpu.dl == NULL && vpu.open == NULL, "vpu error & zeroed ops");

    err[0] = '\0';
    CHECK(tripi_bind_recall_ops("/nonexistent/tripi_r4b_dir", &rec, err, sizeof(err)) != 0,
          "absent libtripi_recall.so must fail cleanly");
    CHECK(err[0] != '\0' && rec.dl == NULL && rec.init == NULL, "recall error & zeroed ops");
    return 0;
}

typedef struct {
    TriPiEngine *eng;
    bool         high_accept;
    int          iters;
    int          rc;
} PriorThreadArg;

static void *prior_worker_fn(void *arg) {
    PriorThreadArg *a = (PriorThreadArg *)arg;
    a->rc = 0;
    const int cands[] = { 0, 1, 2, 3 };
    const TriPiSpecEconPriorKey key = {
        .strategy_kind = 1, .backend_flags = 0x1u, .has_stream = 0,
        .draft_vocab = MI_VOCAB, .dec_threads = 4, .lora_active = 0
    };
    for (int it = 0; it < a->iters; it++) {
        TriPiSpecEcon econ;
        tripi_spec_econ_init_widths(&econ, cands, 4, 2);

        pthread_mutex_lock(&a->eng->spec_prior_mu);
        bool seeded = tripi_spec_econ_seed_from_prior(&econ, &a->eng->spec_prior, &key);
        pthread_mutex_unlock(&a->eng->spec_prior_mu);

        if (it > 0 && !seeded) { a->rc = -1; return NULL; }
        if (it > 0) {
            int expected_k = a->high_accept ? 3 : 0;
            if (tripi_spec_econ_active_k(&econ) != expected_k) { a->rc = -2; return NULL; }
        }

        for (int step = 0; step < 20; step++) {
            TriPiSpecPassKind pk = TRIPI_SPEC_PASS_STEADY;
            int k = tripi_spec_econ_select_k_ex(&econ, &pk);
            double ms;
            int tok, acc;
            if (a->high_accept) {
                ms  = (k == 0) ? 10.0 : (12.0 + 2.0 * (double)k);
                tok = k + 1;
                acc = k;
            } else {
                ms  = (k == 0) ? 10.0 : (16.0 + 4.0 * (double)k);
                tok = 1;
                acc = 0;
            }
            tripi_spec_econ_note_width_pass_ex(&econ, k, ms, tok, acc, pk);
        }

        int final_k = tripi_spec_econ_active_k(&econ);
        if (final_k != (a->high_accept ? 3 : 0)) { a->rc = -3; return NULL; }

        pthread_mutex_lock(&a->eng->spec_prior_mu);
        tripi_spec_econ_commit_to_prior(&a->eng->spec_prior, &key, &econ);
        pthread_mutex_unlock(&a->eng->spec_prior_mu);
    }
    return NULL;
}

static int test_concurrent_spec_prior_isolation(void) {
    MiInstance stA, stB;
    TriPiEngine *engA = make_mi_engine(&stA, 30, 5, NULL, NULL);
    TriPiEngine *engB = make_mi_engine(&stB, 40, 19, NULL, NULL);
    CHECK(engA != NULL && engB != NULL, "prior isolation create");

    PriorThreadArg argA = { engA, true,  100, 0 };
    PriorThreadArg argB = { engB, false, 100, 0 };
    pthread_t tA, tB;
    CHECK(pthread_create(&tA, NULL, prior_worker_fn, &argA) == 0, "spawn prior tA");
    CHECK(pthread_create(&tB, NULL, prior_worker_fn, &argB) == 0, "spawn prior tB");
    pthread_join(tA, NULL);
    pthread_join(tB, NULL);
    CHECK(argA.rc == 0 && argB.rc == 0,
          "concurrent opposing spec priors isolated (rcA=%d rcB=%d)", argA.rc, argB.rc);
    CHECK(engA->spec_prior.valid && engA->spec_prior.requests_committed == 100, "engA prior committed");
    CHECK(engB->spec_prior.valid && engB->spec_prior.requests_committed == 100, "engB prior committed");
    CHECK(engA->spec_prior.prior_hits > engB->spec_prior.prior_hits + 1.0,
          "opposing priors must not cross-contaminate (A=%.2f B=%.2f)",
          engA->spec_prior.prior_hits, engB->spec_prior.prior_hits);

    tripi_engine_destroy(engB);
    tripi_engine_destroy(engA);
    return 0;
}

/* ============================================================================
 * Part 2: S2 Engine Isolation, Device Lease, Teardown & Quarantine Suites
 * ============================================================================ */

typedef struct {
    TriPiEngine *victim;
    TriPiEngine *survivor;
    bool         bind_survivor_on_destroyer;
    int          rc;
} ThirdThreadDestroyArg;

static void *third_thread_destroy_fn(void *arg) {
    ThirdThreadDestroyArg *a = (ThirdThreadDestroyArg *)arg;
    a->rc = 0;
    TriPiV4Moe *surv_moe = a->survivor ? a->survivor->v4_moe : NULL;
    if (a->bind_survivor_on_destroyer && a->survivor) {
        if (tripi_engine_bind_context(a->survivor) != 0) { a->rc = -1; return NULL; }
    }
    /* Explicit slot cleanup on victim from THIRD thread must NOT touch survivor's slots! */
    tripi_engine_free_family_slots(a->victim);
    if (a->bind_survivor_on_destroyer && surv_moe) {
        if (atomic_load(&surv_moe->slot_frees) != 0) { a->rc = -4; return NULL; }
    }
    /* Destroy victim from THIRD thread: survivor's handle must remain intact! */
    tripi_engine_destroy(a->victim);
    if (a->bind_survivor_on_destroyer && surv_moe) {
        if (atomic_load(&surv_moe->destroyed) != 0) { a->rc = -5; return NULL; }
        tripi_engine_unbind_context(a->survivor);
    }
    return NULL;
}

static int run_moe_reference(TriPiEngine *eng, const int32_t *prompt, int n_prompt,
                             int n_steps, int32_t *out_toks) {
    tripi_engine_reset(eng);
    int32_t tok = -1;
    CHECK(tripi_engine_prefill_ex(eng, prompt, n_prompt, 0, true, NULL, &tok) == 0, "moe ref prefill");
    out_toks[0] = tok;
    for (int s = 0; s < n_steps; s++) {
        int32_t nt = -1;
        CHECK(tripi_engine_step_ex(eng, tok, n_prompt + s, NULL, &nt) == 0, "moe ref step");
        out_toks[1 + s] = nt;
        tok = nt;
    }
    return 0;
}

/* S2 Scenario (1): Destroy Engine A from a THIRD thread while same-family Engine B continues
 * producing bit-identical tokens (and verify tripi_engine_info has zero TLS side effect +
 * tripi_engine_free_family_slots works from a third thread), then reverse (destroy B while A runs). */
static int test_s2_third_thread_destroy_and_explicit_ctx(const char *moe_gguf) {
    reset_mock_counters();
    const int32_t promptA[3] = { 2, 5, 11 };
    const int32_t promptB[4] = { 3, 9, 1, 7 };

    for (int dir = 0; dir < 2; dir++) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = moe_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;

        TriPiEngine *engA = tripi_engine_create(&cfg);
        TriPiEngine *engB = tripi_engine_create(&cfg);
        CHECK(engA != NULL && engB != NULL, "S2(1) create two same-family MoE engines (dir=%d)", dir);
        CHECK(engA->v4_moe != NULL && engB->v4_moe != NULL && engA->v4_moe != engB->v4_moe,
              "distinct per-instance v4_moe handles");

        int32_t refA[7], refB[7];
        CHECK(run_moe_reference(engA, promptA, 3, 6, refA) == 0, "ref A");
        CHECK(run_moe_reference(engB, promptB, 4, 6, refB) == 0, "ref B");

        /* Prove tripi_engine_info() is pure read-only and explicit v4 handles stay isolated */
        CHECK(tripi_engine_bind_context(engB) == 0, "explicit bind engB");
        TriPiEngineInfo infoA;
        tripi_engine_info(engA, &infoA);
        CHECK(engA->v4_moe != engB->v4_moe && atomic_load(&engB->v4_moe->destroyed) == 0,
              "tripi_engine_info(engA) must NOT affect engB v4 handle");
        /* Calling tripi_engine_free_family_slots(engB) must free only engB's slots! */
        int prev_a_frees = atomic_load(&engA->v4_moe->slot_frees);
        int prev_b_frees = atomic_load(&engB->v4_moe->slot_frees);
        tripi_engine_free_family_slots(engB);
        CHECK(atomic_load(&engB->v4_moe->slot_frees) == prev_b_frees + 1,
              "free_family_slots freed engB slots");
        CHECK(atomic_load(&engA->v4_moe->slot_frees) == prev_a_frees,
              "free_family_slots(engB) must NOT touch engA slots");
        atomic_store(&engB->v4_moe->slot_frees, 0);
        tripi_engine_unbind_context(engB);

        TriPiEngine   *victim   = (dir == 0) ? engA : engB;
        TriPiEngine   *survivor = (dir == 0) ? engB : engA;
        const int32_t *surv_p   = (dir == 0) ? promptB : promptA;
        int            surv_np  = (dir == 0) ? 4 : 3;
        const int32_t *surv_ref = (dir == 0) ? refB : refA;

        _Atomic int started = 0;
        _Atomic int stop    = 0;
        ThreadArg run_arg = { survivor, surv_p, surv_np, 6, surv_ref, 300, &started, &stop, 0 };
        pthread_t runner_th, destroyer_th;
        CHECK(pthread_create(&runner_th, NULL, worker_thread_fn, &run_arg) == 0, "spawn survivor runner");
        while (!atomic_load(&started)) sched_yield();

        /* Destroy victim from a THIRD thread while survivor runs continuously on runner_th */
        ThirdThreadDestroyArg darg = { victim, survivor, true, 0 };
        CHECK(pthread_create(&destroyer_th, NULL, third_thread_destroy_fn, &darg) == 0, "spawn 3rd-thread destroyer");
        pthread_join(destroyer_th, NULL);
        atomic_store(&stop, 1);
        pthread_join(runner_th, NULL);

        CHECK(darg.rc == 0, "3rd-thread slot-free & destroy failed (dir=%d rc=%d)", dir, darg.rc);
        CHECK(run_arg.rc == 0, "survivor engine parity broke during 3rd-thread destroy (dir=%d rc=%d)", dir, run_arg.rc);
        CHECK(atomic_load(&g_solospec_detaches) == 0, "must not call solospec_detach when victim owns no solospec");

        /* Survivor still produces exact reference tokens even after victim is completely gone */
        int32_t post_toks[7];
        CHECK(run_moe_reference(survivor, surv_p, surv_np, 6, post_toks) == 0, "post-destroy survivor run");
        CHECK(memcmp(post_toks, surv_ref, sizeof(post_toks)) == 0,
              "survivor post-destroy tokens must match solo reference bit-for-bit (dir=%d)", dir);

        tripi_engine_destroy(survivor);
    }
    return 0;
}

/* S2 Scenario (2): Failed load cleanup releases device leases cleanly (accel + CPU). */
static int test_s2_failed_load_releases_leases(const char *dense_gguf) {
    TriPiDevLeaseSnapshot snap;
    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 0 && snap.active_cpu_owners == 0, "pre-test lease clean");

    /* 2a. Accelerated load failure releases accelerator lease cleanly */
    reset_mock_counters();
    atomic_store(&g_fail_next_load, 1);
    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path       = dense_gguf;
    cfg.npu_policy      = TRIPI_POLICY_ON;
    cfg.gpu_head_policy = TRIPI_POLICY_ON;
    cfg.gpu_head_frac   = 0.25f;

    TriPiEngine *failed_accel = tripi_engine_create(&cfg);
    CHECK(failed_accel == NULL, "injected accel load failure must return NULL");
    CHECK(atomic_load(&g_load_calls) == 1, "loader was reached once before failing");

    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 0 && snap.accel_owner_id == 0 &&
          snap.active_accel_domains == 0 && snap.active_cpu_owners == 0,
          "failed accel load must release reserved accelerator lease completely");

    /* 2b. CPU-only load failure releases CPU lease cleanly */
    atomic_store(&g_fail_next_load, 1);
    cfg.npu_policy      = TRIPI_POLICY_OFF;
    cfg.gpu_head_policy = TRIPI_POLICY_OFF;
    cfg.gpu_head_frac   = 0.0f;
    TriPiEngine *failed_cpu = tripi_engine_create(&cfg);
    CHECK(failed_cpu == NULL, "injected CPU load failure must return NULL");
    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_cpu_owners == 0 && snap.active_accel_owners == 0,
          "failed CPU load must release CPU lease completely");

    /* 2c. Immediate subsequent accelerated create succeeds */
    cfg.npu_policy      = TRIPI_POLICY_ON;
    cfg.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *ok_eng = tripi_engine_create(&cfg);
    CHECK(ok_eng != NULL, "subsequent accel create after failed-load unwind must succeed");
    tripi_engine_destroy(ok_eng);
    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 0 && snap.active_cpu_owners == 0, "post-test lease clean");
    return 0;
}

/* S2 Scenario (3): Conflicting accelerator acquisition & incompatible configs rejected BEFORE attach. */
static int test_s2_conflict_and_preattach_rejection(const char *dense_gguf,
                                                    const char *qwen35_gguf,
                                                    const char *gemma4_gguf) {
    reset_mock_counters();

    /* Incompatible Gemma-4 config (npu_policy=OFF) rejected BEFORE touching cache or gemma4_open */
    {
        TriPiEngineConfig gcfg;
        tripi_engine_config_default(&gcfg);
        gcfg.gguf_path       = gemma4_gguf;
        gcfg.npu_policy      = TRIPI_POLICY_OFF;
        gcfg.gpu_head_policy = TRIPI_POLICY_OFF;
        TriPiEngine *g_bad = tripi_engine_create(&gcfg);
        CHECK(g_bad == NULL, "Gemma-4 with npu_policy=OFF must be rejected");
        CHECK(atomic_load(&g_gemma4_open_calls) == 0 && atomic_load(&g_npu_probe_calls) == 0,
              "Gemma-4 incompatible config must reject BEFORE attach/probe");
    }

    /* Engine 1 acquires single active accelerator slot */
    TriPiEngineConfig cfg1;
    tripi_engine_config_default(&cfg1);
    cfg1.gguf_path       = dense_gguf;
    cfg1.npu_policy      = TRIPI_POLICY_ON;
    cfg1.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng1 = tripi_engine_create(&cfg1);
    CHECK(eng1 != NULL, "eng1 mandatory NPU lease create");

    TriPiDevLeaseSnapshot snap;
    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 1 && (snap.active_accel_domains & TRIPI_LEASE_DEV_NPU) != 0u,
          "eng1 holds process-wide accelerator lease");

    /* Conflicting mandatory NPU engine MUST be rejected BEFORE calling any backend loader */
    reset_mock_counters();
    TriPiEngineConfig cfg_conflict_npu = cfg1;
    CHECK(tripi_engine_create(&cfg_conflict_npu) == NULL,
          "conflicting mandatory NPU engine must be rejected");
    CHECK(atomic_load(&g_load_calls) == 0 && atomic_load(&g_npu_probe_calls) == 0,
          "conflicting NPU acquisition rejected BEFORE attach (loads=%d probes=%d)",
          atomic_load(&g_load_calls), atomic_load(&g_npu_probe_calls));

    /* Phase 3A-3 Coexistence: Disjoint mandatory GPU head engine MUST SUCCEED alongside active NPU! */
    TriPiEngineConfig cfg_coexist_gpu;
    tripi_engine_config_default(&cfg_coexist_gpu);
    cfg_coexist_gpu.gguf_path       = dense_gguf;
    cfg_coexist_gpu.npu_policy      = TRIPI_POLICY_OFF;
    cfg_coexist_gpu.gpu_head_policy = TRIPI_POLICY_ON;
    cfg_coexist_gpu.gpu_head_frac   = 0.25f;
    TriPiEngine *eng_gpu = tripi_engine_create(&cfg_coexist_gpu);
    CHECK(eng_gpu != NULL && eng_gpu->dev_lease.active,
          "disjoint mandatory GPU head engine must coexist simultaneously with active NPU engine");

    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 2 &&
          snap.npu_owner_id != 0ULL && snap.gpu_owner_id != 0ULL &&
          snap.npu_owner_id != snap.gpu_owner_id,
          "NPU and GPU held independently by two co-resident engines (accel=%u npu=%llu gpu=%llu)",
          snap.active_accel_owners, (unsigned long long)snap.npu_owner_id,
          (unsigned long long)snap.gpu_owner_id);

    /* Conflicting second mandatory GPU head engine MUST be rejected BEFORE attach */
    reset_mock_counters();
    CHECK(tripi_engine_create(&cfg_coexist_gpu) == NULL,
          "conflicting second mandatory GPU head engine must be rejected");
    CHECK(atomic_load(&g_load_calls) == 0,
          "conflicting GPU acquisition rejected BEFORE attach");

    /* Concurrent CPU-only engine MUST succeed alongside active NPU + GPU engines */
    TriPiEngineConfig cfg_cpu;
    tripi_engine_config_default(&cfg_cpu);
    cfg_cpu.gguf_path       = dense_gguf;
    cfg_cpu.npu_policy      = TRIPI_POLICY_OFF;
    cfg_cpu.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng_cpu = tripi_engine_create(&cfg_cpu);
    CHECK(eng_cpu != NULL && eng_cpu->unreserved_cpu_only,
          "CPU-only engine must co-reside safely alongside active NPU + GPU engines");

    /* Opportunistic AUTO engine (qwen35 wanting NPU) must degrade cleanly to CPU-only with ZERO NPU probes */
    reset_mock_counters();
    TriPiEngineConfig cfg_auto;
    tripi_engine_config_default(&cfg_auto);
    cfg_auto.gguf_path       = qwen35_gguf;
    cfg_auto.npu_policy      = TRIPI_POLICY_AUTO;
    cfg_auto.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng_auto = tripi_engine_create(&cfg_auto);
    CHECK(eng_auto != NULL && eng_auto->unreserved_cpu_only,
          "opportunistic AUTO engine degrades cleanly to unreserved CPU-only while NPU busy");
    CHECK(atomic_load(&g_npu_probe_calls) == 0,
          "denied opportunistic engine must NOT probe NPU caches (got %d)",
          atomic_load(&g_npu_probe_calls));

    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 2 && snap.active_cpu_owners == 2,
          "expected 2 accel (NPU+GPU) + 2 CPU co-resident owners (got accel=%u cpu=%u)",
          snap.active_accel_owners, snap.active_cpu_owners);

    tripi_engine_destroy(eng_auto);
    tripi_engine_destroy(eng_cpu);
    tripi_engine_destroy(eng_gpu);
    tripi_engine_destroy(eng1);
    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 0 && snap.active_cpu_owners == 0, "all leases released");
    return 0;
}

typedef struct {
    TriPiEngine *eng;
    _Atomic int  done;
} AsyncDestroyArg;

static void *async_destroy_fn(void *arg) {
    AsyncDestroyArg *a = (AsyncDestroyArg *)arg;
    tripi_engine_destroy(a->eng);
    atomic_store(&a->done, 1);
    return NULL;
}

/* S2 Scenario (4): Clean teardown waits for in-flight jobs, handles deferred shared-bank
 * teardown, and allows immediate clean reacquisition afterwards. */
static int test_s2_clean_teardown_and_reacquire(const char *dense_gguf) {
    /* 4a. Engine in-flight job drain + clean reacquire */
    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path       = dense_gguf;
    cfg.npu_policy      = TRIPI_POLICY_ON;
    cfg.gpu_head_policy = TRIPI_POLICY_ON;
    cfg.gpu_head_frac   = 0.25f;

    TriPiEngine *eng1 = tripi_engine_create(&cfg);
    CHECK(eng1 != NULL && eng1->dev_lease.active, "eng1 accel create");
    CHECK(tripi_dev_lease_job_begin(&eng1->dev_lease, TRIPI_LEASE_DEV_NPU) == TRIPI_DEV_LEASE_OK,
          "begin in-flight NPU job");

    AsyncDestroyArg da = { eng1, 0 };
    pthread_t dth;
    CHECK(pthread_create(&dth, NULL, async_destroy_fn, &da) == 0, "spawn async destroy");
    usleep(25000);
    /* Teardown must NOT complete or release lease while job is still in flight */
    CHECK(atomic_load(&da.done) == 0, "destroy must wait for in-flight job to finish");
    TriPiDevLeaseSnapshot snap;
    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 1 && snap.total_inflight_jobs == 1,
          "lease remains held while job in flight");

    /* Finishing the in-flight job unblocks teardown and releases lease cleanly */
    CHECK(tripi_dev_lease_job_end(&eng1->dev_lease) == TRIPI_DEV_LEASE_OK, "end in-flight NPU job");
    pthread_join(dth, NULL);
    CHECK(atomic_load(&da.done) == 1, "destroy completed after in-flight job drained");

    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 0 && snap.total_inflight_jobs == 0,
          "clean teardown released lease completely");

    /* Immediate reacquisition MUST succeed */
    TriPiEngine *eng2 = tripi_engine_create(&cfg);
    CHECK(eng2 != NULL && eng2->dev_lease.active, "reacquisition after clean teardown succeeded");
    tripi_engine_destroy(eng2);

    /* 4b. Deferred Vulkan shared-bank teardown lifecycle on isolated registry (per-domain!) */
    TriPiDeviceLeaseRegistry reg;
    CHECK(tripi_dev_lease_registry_init(&reg) == TRIPI_DEV_LEASE_OK, "init isolated reg");
    TriPiDeviceLease l1, l2, l_npu, l_vpu;
    char err[256] = {0};
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_HEAD | TRIPI_LEASE_DEV_GPU_SHARED,
                                     "shb-owner", &l1, err, sizeof(err)) == TRIPI_DEV_LEASE_OK,
          "acquire shared-bank lease");
    uint64_t shb_tok = 0;
    CHECK(tripi_dev_lease_shared_bank_acquire(&l1, &shb_tok) == TRIPI_DEV_LEASE_OK && shb_tok != 0,
          "claim shared bank");
    bool sd_now = true;
    CHECK(tripi_dev_lease_request_vk_shutdown_in(&reg, &sd_now) == TRIPI_DEV_LEASE_OK && !sd_now,
          "vk shutdown must be deferred while shared bank is active");
    /* Premature lease release before shared-bank release must be refused */
    CHECK(tripi_dev_lease_release_in(&l1) == TRIPI_DEV_LEASE_ERR_INFLIGHT,
          "cannot release lease while shared bank still owned");
    /* Conflicting GPU / GPU_SHARED rejected during deferred Vulkan teardown */
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_SHARED, "other-shb", &l2, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "conflicting GPU_SHARED rejected while shared bank active");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_VISION, "other-gpu", &l2, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "conflicting GPU rejected during deferred vk shutdown");
    /* Disjoint NPU and VPU MUST STILL SUCCEED during deferred Vulkan shared-bank teardown! */
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_NPU, "coexist-npu", &l_npu, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "disjoint NPU succeeds while GPU shared bank active");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_VPU, "coexist-vpu", &l_vpu, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "disjoint VPU succeeds while GPU shared bank active");
    /* C8(e): Passing NULL out_run_deferred_vk_shutdown MUST return INVAL without mutating
     * vk_shutting_down or dropping shared-bank ownership (prevents permanent GPU lease wedge). */
    CHECK(tripi_dev_lease_shared_bank_release(&l1, shb_tok, NULL) == TRIPI_DEV_LEASE_ERR_INVAL,
          "C8(e): shared_bank_release with NULL out_run_deferred_vk_shutdown must return INVAL");
    TriPiDevLeaseSnapshot shb_snap;
    tripi_dev_lease_snapshot_in(&reg, &shb_snap);
    CHECK(shb_snap.shared_bank_owner_id == l1.id &&
          shb_snap.vk_shutdown_deferred && !shb_snap.vk_shutting_down,
          "C8(e): failed NULL release must NOT wedge vk_shutting_down or drop shared_bank_owner_id");
    CHECK(tripi_dev_lease_release_in(&l1) == TRIPI_DEV_LEASE_ERR_INFLIGHT,
          "C8(e): shared bank still owned after rejected NULL release");
    /* Releasing shared bank with valid out-param triggers deferred vk shutdown */
    bool run_deferred = false;
    CHECK(tripi_dev_lease_shared_bank_release(&l1, shb_tok, &run_deferred) == TRIPI_DEV_LEASE_OK &&
          run_deferred, "shared bank release must trigger deferred vk shutdown");
    /* While vk_shutting_down is active, GPU & GPU_SHARED still rejected; NPU & VPU unaffected */
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_SHARED, "other-shb", &l2, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "GPU_SHARED rejected during deferred vk shutdown");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_HEAD, "other-gpu", &l2, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "GPU_HEAD rejected during deferred vk shutdown");
    tripi_dev_lease_finish_vk_shutdown_in(&reg);
    CHECK(tripi_dev_lease_release_in(&l1) == TRIPI_DEV_LEASE_OK, "lease release after shb teardown");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_HEAD | TRIPI_LEASE_DEV_GPU_SHARED,
                                     "next-gpu", &l2, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "GPU/GPU_SHARED reacquisition succeeds after deferred shb teardown finishes");
    CHECK(tripi_dev_lease_release_in(&l2) == TRIPI_DEV_LEASE_OK, "release l2");
    CHECK(tripi_dev_lease_release_in(&l_vpu) == TRIPI_DEV_LEASE_OK, "release l_vpu");
    CHECK(tripi_dev_lease_release_in(&l_npu) == TRIPI_DEV_LEASE_OK, "release l_npu");
    tripi_dev_lease_registry_destroy(&reg);
    return 0;
}

/* Phase 3A-3: Exhaustive Per-Domain Coexistence, Conflict, Downgrade, Expand & Quarantine Isolation */
static int test_p3a_per_domain_coexistence_and_quarantine(void) {
    TriPiDeviceLeaseRegistry reg;
    CHECK(tripi_dev_lease_registry_init(&reg) == TRIPI_DEV_LEASE_OK, "init p3a reg");

    TriPiDeviceLease l_npu, l_gpu, l_shb, l_vpu, l_cpu1, l_cpu2, l_bad;
    char err[256] = {0};

    /* 1. All 4 physical hardware classes + multiple CPU leases coexist simultaneously! */
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_NPU, "m-npu", &l_npu, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "acquire NPU");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_HEAD, "m-gpu", &l_gpu, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "acquire GPU alongside NPU");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_SHARED, "m-shb", &l_shb, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "acquire SHARED_BANK alongside NPU+GPU");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_VPU, "m-vpu", &l_vpu, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "acquire VPU alongside NPU+GPU+SHARED_BANK");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_CPU, "m-cpu1", &l_cpu1, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "acquire CPU 1");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_CPU, "m-cpu2", &l_cpu2, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "acquire CPU 2");

    TriPiDevLeaseSnapshot snap;
    tripi_dev_lease_snapshot_in(&reg, &snap);
    CHECK(snap.active_accel_owners == 4 && snap.active_cpu_owners == 2,
          "expected 4 accel + 2 cpu owners (got accel=%u cpu=%u)",
          snap.active_accel_owners, snap.active_cpu_owners);
    CHECK(snap.npu_owner_id == l_npu.id && snap.gpu_owner_id == l_gpu.id &&
          snap.gpu_shared_owner_id == l_shb.id && snap.vpu_owner_id == l_vpu.id,
          "snapshot reports exact independent per-domain owner IDs");
    CHECK(snap.active_accel_domains == (TRIPI_LEASE_DEV_NPU | TRIPI_LEASE_DEV_GPU_HEAD |
                                        TRIPI_LEASE_DEV_GPU_SHARED | TRIPI_LEASE_DEV_VPU),
          "active_accel_domains is exact union of all 4 active classes");

    /* 2. Overlapping same-class acquisitions conflict with BUSY */
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_NPU, "dup-npu", &l_bad, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "duplicate NPU -> BUSY");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_VISION, "dup-gpu-vis", &l_bad, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "GPU_VISION conflicts with GPU_HEAD (same GPU class)");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_CHAIN, "dup-gpu-chain", &l_bad, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "GPU_CHAIN conflicts with GPU_HEAD (same GPU class)");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_AUX, "dup-gpu-aux", &l_bad, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "GPU_AUX conflicts with GPU_HEAD (same GPU class)");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_SHARED, "dup-shb", &l_bad, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "duplicate GPU_SHARED -> BUSY");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_VPU, "dup-vpu", &l_bad, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "duplicate VPU -> BUSY");

    /* 3. Downgrading GPU releases ONLY GPU, leaving NPU, SHARED_BANK, VPU intact! */
    CHECK(tripi_dev_lease_downgrade_to_cpu_in(&l_gpu) == TRIPI_DEV_LEASE_OK, "downgrade GPU to CPU");
    tripi_dev_lease_snapshot_in(&reg, &snap);
    CHECK(snap.active_accel_owners == 3 && snap.active_cpu_owners == 3 &&
          snap.gpu_owner_id == 0ULL && snap.npu_owner_id == l_npu.id &&
          snap.gpu_shared_owner_id == l_shb.id && snap.vpu_owner_id == l_vpu.id,
          "downgrade GPU cleared ONLY GPU class");

    /* Atomic composite request GPU_VISION | NPU fails BUSY without claiming GPU_VISION */
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_VISION | TRIPI_LEASE_DEV_NPU,
                                     "partial-fail", &l_bad, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "composite GPU_VISION|NPU rejected while NPU busy");
    tripi_dev_lease_snapshot_in(&reg, &snap);
    CHECK(snap.gpu_owner_id == 0ULL, "failed composite acquire did not leak GPU claim");

    /* Expanding l_cpu1 into free GPU_VISION succeeds; expanding into owned NPU fails cleanly */
    CHECK(tripi_dev_lease_expand_in(&l_cpu1, TRIPI_LEASE_DEV_GPU_VISION, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "expand CPU lease into free GPU_VISION");
    CHECK(tripi_dev_lease_expand_in(&l_cpu1, TRIPI_LEASE_DEV_NPU, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_BUSY, "expand into owned NPU fails BUSY");

    CHECK(tripi_dev_lease_release_in(&l_npu) == TRIPI_DEV_LEASE_OK, "rel npu");
    CHECK(tripi_dev_lease_release_in(&l_gpu) == TRIPI_DEV_LEASE_OK, "rel downgraded gpu");
    CHECK(tripi_dev_lease_release_in(&l_shb) == TRIPI_DEV_LEASE_OK, "rel shb");
    CHECK(tripi_dev_lease_release_in(&l_vpu) == TRIPI_DEV_LEASE_OK, "rel vpu");
    CHECK(tripi_dev_lease_release_in(&l_cpu1) == TRIPI_DEV_LEASE_OK, "rel cpu1");
    CHECK(tripi_dev_lease_release_in(&l_cpu2) == TRIPI_DEV_LEASE_OK, "rel cpu2");

    /* 4. Per-domain quarantine isolation: faulting GPU NEVER blocks NPU, VPU, or CPU! */
    tripi_dev_lease_quarantine_in(&reg, TRIPI_LEASE_DEV_CLASS_GPU_MASK,
                                  TRIPI_DEV_FAULT_GPU_CHAIN_TIMEOUT, "isolated GPU fault");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_HEAD, "q-gpu", &l_bad, err, sizeof(err))
          == TRIPI_DEV_LEASE_ERR_QUARANTINED, "quarantined GPU blocked");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_NPU, "ok-npu", &l_npu, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "healthy NPU unblocked by GPU quarantine");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_VPU, "ok-vpu", &l_vpu, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "healthy VPU unblocked by GPU quarantine");
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_CPU, "ok-cpu", &l_cpu1, err, sizeof(err))
          == TRIPI_DEV_LEASE_OK, "CPU unblocked by GPU quarantine");
    CHECK(tripi_dev_lease_release_in(&l_npu) == TRIPI_DEV_LEASE_OK, "rel ok-npu");
    CHECK(tripi_dev_lease_release_in(&l_vpu) == TRIPI_DEV_LEASE_OK, "rel ok-vpu");
    CHECK(tripi_dev_lease_release_in(&l_cpu1) == TRIPI_DEV_LEASE_OK, "rel ok-cpu");

    tripi_dev_lease_registry_destroy(&reg);
    return 0;
}

/* S2 Scenario (6): Unreserved CPU model suppresses env overrides & positive GPU fractions. */
static int test_s2_unreserved_cpu_suppresses_overrides(const char *moe_gguf, const char *qwen35_gguf) {
    setenv("TRIPI_GPU_SHARED", "1", 1);
    setenv("TRIPI_PLACEMENT_POLICY", "auto", 1);
    setenv("TRIPI_PLACEMENT_AUTOTUNE", "1", 1);
    setenv("TRIPI_ZAYA_SF", "1", 1);

    const char *fixtures[2] = { moe_gguf, qwen35_gguf };
    for (int i = 0; i < 2; i++) {
        reset_mock_counters();
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path         = fixtures[i];
        cfg.npu_policy        = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy   = TRIPI_POLICY_OFF;
        cfg.gpu_shared_policy = TRIPI_POLICY_OFF;
        cfg.gpu_head_frac     = 0.50f;             /* Positive GPU fraction with OFF policy! */
        cfg.eager_npu         = 1;                 /* Eager NPU flag with OFF policy! */
        cfg.npu_cache_dir     = "/tmp/fake_npu_cache";
        cfg.drafter_path      = "/tmp/fake_drafter";

        TriPiEngine *eng = tripi_engine_create(&cfg);
        CHECK(eng != NULL, "unreserved CPU engine create (i=%d)", i);
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);

        CHECK(eng->unreserved_cpu_only, "unreserved_cpu_only must be true (i=%d)", i);
        CHECK(eng->reserved_dev_mask == TRIPI_LEASE_DEV_CPU, "reserved mask CPU-only (i=%d)", i);
        CHECK(eng->cfg.gpu_head_frac == 0.0f, "positive gpu_head_frac suppressed to 0.0 (i=%d)", i);
        CHECK(!eng->plan.gpu_head_enabled && eng->plan.gpu_head_frac == 0.0f,
              "plan GPU head disabled (i=%d)", i);
        CHECK(!eng->plan.npu_enabled && !eng->plan.npu_available && !eng->plan.npu_lazy,
              "plan NPU disabled (i=%d)", i);
        CHECK(!info.has_npu && !info.has_gpu_head && !info.has_gpu_shared &&
              !info.has_drafter && !info.has_zaya_heads,
              "all hardware/aux flags must remain false when mock drafter fails (i=%d)", i);
        CHECK(atomic_load(&g_npu_probe_calls) == 0 &&
              atomic_load(&g_zaya_open_calls) == 0,
              "zero NPU/cache/zaya probes on unreserved CPU model (i=%d)", i);
        CHECK(atomic_load(&g_drafter_open_calls) == 1,
              "CPU NEON drafter_path must still invoke tripi_drafter_open on explicit CPU-only without GPU_AUX (i=%d, got=%d)",
              i, atomic_load(&g_drafter_open_calls));

        /* Direct backend helpers must ALSO refuse to attach or probe on unreserved CPU engine */
        char ddir[1024] = {0};
        CHECK(!tripi_eng_discover_dense27b_cache(eng, ddir), "discover_dense27b_cache suppressed");
        CHECK(!tripi_eng_discover_gemma4_cache(eng, ddir), "discover_gemma4_cache suppressed");
        CHECK(!tripi_eng_try_lazy_dense27b_init(eng), "lazy dense27b suppressed");
        CHECK(!tripi_eng_try_lazy_npu_init(eng), "lazy npu suppressed");
        CHECK(tripi_eng_init_gpu_shared(eng) == 0 && !eng->info.has_gpu_shared, "gpu_shared suppressed");
        CHECK(atomic_load(&g_npu_probe_calls) == 0, "still zero NPU probes after direct helper calls");

        tripi_engine_destroy(eng);
    }

    unsetenv("TRIPI_GPU_SHARED");
    unsetenv("TRIPI_PLACEMENT_POLICY");
    unsetenv("TRIPI_PLACEMENT_AUTOTUNE");
    unsetenv("TRIPI_ZAYA_SF");
    return 0;
}

/* Phase 6B regression: CPU NEON DFlash2/DSpark drafters (cfg.drafter_path) attach cleanly
 * in explicit_cpu_only, vision-accel (CPU LLM + GPU mmproj), NPU-only + CPU drafter, and
 * opportunistic AUTO downgrade modes WITHOUT requesting or requiring TRIPI_LEASE_DEV_GPU_AUX. */
static int test_p6b_cpu_drafter_no_gpu_aux_lease(const char *moe_gguf, const char *qwen35_gguf) {
    atomic_store(&g_drafter_open_succeed, 1);

    /* (a) Explicit CPU-only + drafter_path attaches CPU drafter with CPU-only lease (0 accel owners) */
    reset_mock_counters();
    TriPiEngineConfig cfg_cpu;
    tripi_engine_config_default(&cfg_cpu);
    cfg_cpu.gguf_path         = moe_gguf;
    cfg_cpu.npu_policy        = TRIPI_POLICY_OFF;
    cfg_cpu.gpu_head_policy   = TRIPI_POLICY_OFF;
    cfg_cpu.gpu_shared_policy = TRIPI_POLICY_OFF;
    cfg_cpu.drafter_path      = "/tmp/mock_dflash2.gguf";

    TriPiEngine *eng_cpu = tripi_engine_create(&cfg_cpu);
    CHECK(eng_cpu != NULL, "explicit_cpu_only + drafter_path create");
    TriPiEngineInfo info_cpu;
    tripi_engine_info(eng_cpu, &info_cpu);
    CHECK(eng_cpu->unreserved_cpu_only && eng_cpu->reserved_dev_mask == TRIPI_LEASE_DEV_CPU,
          "explicit_cpu_only + drafter_path keeps CPU-only lease (mask=0x%x)", eng_cpu->reserved_dev_mask);
    CHECK(info_cpu.has_drafter && eng_cpu->drafter != NULL &&
          atomic_load(&g_drafter_open_calls) == 1 && atomic_load(&g_moe_set_aux_calls) == 1,
          "explicit_cpu_only + drafter_path attached CPU drafter and wired aux layers");
    TriPiDevLeaseSnapshot snap;
    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 0 && snap.gpu_owner_id == 0ULL && snap.active_cpu_owners == 1,
          "CPU drafter must NOT hold GPU_AUX or any accel lease (accel=%u gpu=%llu cpu=%u)",
          snap.active_accel_owners, (unsigned long long)snap.gpu_owner_id, snap.active_cpu_owners);

    /* (b) Vision-accel coexistence (lfm3-vl-2b-vision-accel-spec pattern):
     *     While GPU_VISION is actively held by mmproj, an explicit CPU-only LLM engine with
     *     drafter_path MUST still attach cleanly without GPU class conflict! */
    TriPiDeviceLease vis_lease;
    char lerr[256] = {0};
    CHECK(tripi_dev_lease_acquire(TRIPI_LEASE_DEV_GPU_VISION, "vision-mmproj", &vis_lease,
                                  lerr, sizeof(lerr)) == TRIPI_DEV_LEASE_OK,
          "acquire GPU_VISION lease: %s", lerr);

    reset_mock_counters();
    TriPiEngine *eng_vis_llm = tripi_engine_create(&cfg_cpu);
    CHECK(eng_vis_llm != NULL, "vision-accel CPU LLM + drafter_path must coexist with active GPU_VISION");
    TriPiEngineInfo info_vis;
    tripi_engine_info(eng_vis_llm, &info_vis);
    CHECK(eng_vis_llm->unreserved_cpu_only && eng_vis_llm->reserved_dev_mask == TRIPI_LEASE_DEV_CPU,
          "vision-accel LLM keeps CPU-only lease alongside active GPU_VISION");
    CHECK(info_vis.has_drafter && atomic_load(&g_drafter_open_calls) == 1,
          "vision-accel LLM attached CPU drafter alongside active GPU_VISION");

    /* (c) Disjoint NPU + CPU drafter while GPU_VISION is actively held:
     *     Must acquire ONLY CPU|NPU (NOT GPU_AUX) and still attach CPU drafter! */
    reset_mock_counters();
    TriPiEngineConfig cfg_npu_dr;
    tripi_engine_config_default(&cfg_npu_dr);
    cfg_npu_dr.gguf_path         = qwen35_gguf;
    cfg_npu_dr.npu_policy        = TRIPI_POLICY_ON;
    cfg_npu_dr.gpu_head_policy   = TRIPI_POLICY_OFF;
    cfg_npu_dr.gpu_shared_policy = TRIPI_POLICY_OFF;
    cfg_npu_dr.drafter_path      = "/tmp/mock_dflash2.gguf";

    TriPiEngine *eng_npu = tripi_engine_create(&cfg_npu_dr);
    CHECK(eng_npu != NULL, "NPU + CPU drafter must coexist with active GPU_VISION (no GPU_AUX claim)");
    TriPiEngineInfo info_npu;
    tripi_engine_info(eng_npu, &info_npu);
    CHECK((eng_npu->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) != 0u &&
          (eng_npu->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_AUX) == 0u,
          "NPU + CPU drafter holds NPU without GPU_AUX (mask=0x%x)", eng_npu->reserved_dev_mask);
    CHECK(info_npu.has_drafter && atomic_load(&g_drafter_open_calls) == 1,
          "NPU + CPU drafter attached CPU drafter cleanly");

    tripi_engine_destroy(eng_npu);
    tripi_engine_destroy(eng_vis_llm);
    CHECK(tripi_dev_lease_release(&vis_lease) == TRIPI_DEV_LEASE_OK, "release GPU_VISION lease");
    tripi_engine_destroy(eng_cpu);

    /* (d) Opportunistic AUTO + drafter_path with no NPU bundle present:
     *     Unused NPU lease downgrades cleanly back to CPU-only while keeping CPU drafter attached! */
    reset_mock_counters();
    TriPiEngineConfig cfg_auto_dr;
    tripi_engine_config_default(&cfg_auto_dr);
    cfg_auto_dr.gguf_path         = qwen35_gguf;
    cfg_auto_dr.npu_policy        = TRIPI_POLICY_AUTO;
    cfg_auto_dr.gpu_head_policy   = TRIPI_POLICY_OFF;
    cfg_auto_dr.gpu_shared_policy = TRIPI_POLICY_OFF;
    cfg_auto_dr.drafter_path      = "/tmp/mock_dflash2.gguf";

    TriPiEngine *eng_auto = tripi_engine_create(&cfg_auto_dr);
    CHECK(eng_auto != NULL, "AUTO + drafter_path create");
    TriPiEngineInfo info_auto;
    tripi_engine_info(eng_auto, &info_auto);
    CHECK(eng_auto->unreserved_cpu_only && eng_auto->reserved_dev_mask == TRIPI_LEASE_DEV_CPU,
          "AUTO + CPU drafter with no NPU bundle downgrades unused NPU lease to CPU-only (mask=0x%x)",
          eng_auto->reserved_dev_mask);
    CHECK(info_auto.has_drafter && atomic_load(&g_drafter_open_calls) == 1,
          "AUTO + CPU drafter keeps drafter attached after CPU-only lease downgrade");
    tripi_dev_lease_snapshot(&snap);
    CHECK(snap.active_accel_owners == 0 && snap.active_cpu_owners == 1,
          "downgraded AUTO + CPU drafter holds 0 accel owners");
    tripi_engine_destroy(eng_auto);

    atomic_store(&g_drafter_open_succeed, 0);
    return 0;
}

/* S2 Hardened TLS Context Ownership & UAF-Safe Cross-Thread Destruction Tests */
static _Thread_local void *g_tls_test_raw = NULL;
static void *test_raw_bind(void *p) {
    void *prev = g_tls_test_raw;
    g_tls_test_raw = p;
    return prev;
}

typedef struct {
    TriPiCtxBindGuard *guard;
    int                leave_rc;
} WrongThreadLeaveArg;

static void *wrong_thread_leave_fn(void *arg) {
    WrongThreadLeaveArg *a = (WrongThreadLeaveArg *)arg;
    a->leave_rc = tripi_ctx_bind_leave(a->guard);
    return NULL;
}

static void *destroy_bound_ctx_fn(void *arg) {
    TriPiBoundCtx *h = (TriPiBoundCtx *)arg;
    (void)tripi_ctx_handle_mark_destroying(h);
    (void)tripi_ctx_handle_destroy(h);
    return NULL;
}

static int test_s2_ctx_ownership_and_uaf_safety(void) {
    int dummyA = 1, dummyB = 2;
    TriPiBoundCtx *hA = (TriPiBoundCtx *)calloc(1, sizeof(*hA));
    TriPiBoundCtx *hB = (TriPiBoundCtx *)calloc(1, sizeof(*hB));
    CHECK(hA && hB, "alloc bound ctxs");
    CHECK(tripi_ctx_handle_init(hA, TRIPI_CTX_CIX_DFLASH2, &dummyA, test_raw_bind) == 0, "init hA");
    CHECK(tripi_ctx_handle_init(hB, TRIPI_CTX_CIX_DFLASH2, &dummyB, test_raw_bind) == 0, "init hB");

    /* Nested same-context scoped bind (persistent + inner enter, and nested enter/enter/leave/leave)
     * must preserve hA's live TLS binding on leave! */
    CHECK(tripi_ctx_bind_persistent(hA) == 0 && g_tls_test_raw == &dummyA, "persistent bind hA");
    TriPiCtxBindGuard gA_nested1, gA_nested2;
    CHECK(tripi_ctx_bind_enter(hA, &gA_nested1) == 0, "nested enter 1 over persistent hA");
    CHECK(tripi_ctx_bind_enter(hA, &gA_nested2) == 0, "nested enter 2 over scoped hA");
    CHECK(tripi_ctx_active_binds(hA) == 2 && g_tls_test_raw == &dummyA, "active_binds == 2");
    CHECK(tripi_ctx_bind_leave(&gA_nested2) == 0, "inner leave 2");
    CHECK(tripi_ctx_is_bound_on_current_thread(hA) && g_tls_test_raw == &dummyA,
          "inner same-ctx leave must preserve hA binding");
    CHECK(tripi_ctx_bind_leave(&gA_nested1) == 0, "outer leave 1");
    CHECK(tripi_ctx_is_bound_on_current_thread(hA) && g_tls_test_raw == &dummyA,
          "scoped same-ctx leave over persistent bind must preserve hA binding");
    CHECK(tripi_ctx_unbind_persistent(hA) == 0 && g_tls_test_raw == NULL, "unbind persistent hA");

    /* Scoped enter + wrong-thread leave rejection (-EPERM) + busy destroy rejection (-EBUSY) */
    TriPiCtxBindGuard gA;
    CHECK(tripi_ctx_bind_enter(hA, &gA) == 0, "enter hA");
    CHECK(tripi_ctx_is_bound_on_current_thread(hA) && g_tls_test_raw == &dummyA, "hA bound");
    CHECK(tripi_ctx_active_binds(hA) == 1, "active_binds == 1");

    WrongThreadLeaveArg wla = { &gA, 0 };
    pthread_t wth;
    CHECK(pthread_create(&wth, NULL, wrong_thread_leave_fn, &wla) == 0, "spawn wrong-thread leave");
    pthread_join(wth, NULL);
    CHECK(wla.leave_rc == -EPERM, "cross-thread bind_leave must return -EPERM (got %d)", wla.leave_rc);
    CHECK(tripi_ctx_active_binds(hA) == 1 && gA.active, "wrong-thread leave did not corrupt guard");

    /* Destroying hA while scoped bind is active must fail with -EBUSY */
    CHECK(tripi_ctx_handle_destroy(hA) == -EBUSY, "destroy with active scoped bind must return -EBUSY");
    CHECK(tripi_ctx_bind_leave(&gA) == 0, "owner thread leave succeeds");
    CHECK(tripi_ctx_active_binds(hA) == 0 && g_tls_test_raw == NULL, "restored NULL");
    CHECK(tripi_ctx_handle_destroy(hA) == 0, "destroy succeeds after active_binds == 0");
    free(hA);

    /* Cross-thread persistent destroy + UAF safety under ASan:
     * Main thread persistently binds hA2; Thread 2 destroys & frees hA2;
     * Main thread calls tripi_ctx_current() and scoped enter/leave on hB -> ZERO UAF! */
    TriPiBoundCtx *hA2 = (TriPiBoundCtx *)calloc(1, sizeof(*hA2));
    CHECK(tripi_ctx_handle_init(hA2, TRIPI_CTX_CIX_DFLASH2, &dummyA, test_raw_bind) == 0, "init hA2");
    CHECK(tripi_ctx_bind_persistent(hA2) == 0 && g_tls_test_raw == &dummyA, "persistent bind hA2");

    pthread_t dth;
    CHECK(pthread_create(&dth, NULL, destroy_bound_ctx_fn, hA2) == 0, "spawn cross-thread destroy");
    pthread_join(dth, NULL);
    free(hA2); /* Freed! Any dereference of hA2 will immediately trap under ASan */

    CHECK(tripi_ctx_current(TRIPI_CTX_CIX_DFLASH2) == NULL, "tripi_ctx_current safely drops destroyed ctx");
    TriPiCtxBindGuard gB;
    CHECK(tripi_ctx_bind_enter(hB, &gB) == 0 && g_tls_test_raw == &dummyB, "enter hB after hA2 freed");
    CHECK(tripi_ctx_bind_leave(&gB) == 0 && g_tls_test_raw == NULL, "leave hB restores NULL, never freed hA2");
    CHECK(tripi_ctx_handle_destroy(hB) == 0, "destroy hB");
    free(hB);
    return 0;
}

/* S2 Scenario (5): Timeout/fault quarantine blocks reacquisition (isolated + global E2E). */
static int test_s2_quarantine_blocks_reacquisition(const char *dense_gguf, const char *moe_gguf, const char *gemma4_gguf) {
    /* 5a. Isolated registry tests for EVERY accelerator fault domain + teardown hang */
    {
        TriPiDeviceLeaseRegistry reg;
        CHECK(tripi_dev_lease_registry_init(&reg) == TRIPI_DEV_LEASE_OK, "init qreg");
        char err[256] = {0};
        TriPiDeviceLease l;

        /* GPU chain 4.0s timeout */
        tripi_dev_lease_quarantine_in(&reg, TRIPI_LEASE_DEV_GPU_CHAIN,
                                      TRIPI_DEV_FAULT_GPU_CHAIN_TIMEOUT, "4.0s S.gc_faulted");
        CHECK(tripi_dev_lease_is_quarantined_in(&reg, TRIPI_LEASE_DEV_GPU_CHAIN), "gpu_chain quarantined");
        CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_CHAIN, "c", &l, err, sizeof(err))
              == TRIPI_DEV_LEASE_ERR_QUARANTINED, "gpu_chain reacquire blocked");
        TriPiDevFaultInfo fi;
        CHECK(tripi_dev_lease_fault_info_in(&reg, TRIPI_LEASE_DEV_GPU_CHAIN, &fi) &&
              fi.quarantined && fi.reason == TRIPI_DEV_FAULT_GPU_CHAIN_TIMEOUT && fi.fault_count == 1,
              "gpu_chain fault info recorded");

        /* GPU head 5.0s timeout */
        tripi_dev_lease_quarantine_in(&reg, TRIPI_LEASE_DEV_GPU_HEAD,
                                      TRIPI_DEV_FAULT_GPU_HEAD_TIMEOUT, "5.0s S.gpu_head_faulted");
        CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_HEAD, "h", &l, err, sizeof(err))
              == TRIPI_DEV_LEASE_ERR_QUARANTINED, "gpu_head reacquire blocked");

        /* Vision GPU 5.0s timeout */
        tripi_dev_lease_quarantine_in(&reg, TRIPI_LEASE_DEV_GPU_VISION,
                                      TRIPI_DEV_FAULT_GPU_VISION_TIMEOUT, "5.0s gpu->faulted");
        CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_GPU_VISION, "v", &l, err, sizeof(err))
              == TRIPI_DEV_LEASE_ERR_QUARANTINED, "gpu_vision reacquire blocked");

        /* Teardown hang auto-quarantines held NPU domain */
        CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_NPU, "hang", &l, err, sizeof(err))
              == TRIPI_DEV_LEASE_OK, "acquire NPU before hang");
        CHECK(tripi_dev_lease_job_begin(&l, TRIPI_LEASE_DEV_NPU) == TRIPI_DEV_LEASE_OK, "start stuck job");
        CHECK(tripi_dev_lease_wait_idle(&l, 15u) == TRIPI_DEV_LEASE_ERR_TIMEOUT,
              "wait_idle times out on stuck job");
        CHECK(tripi_dev_lease_is_quarantined_in(&reg, TRIPI_LEASE_DEV_NPU),
              "teardown hang auto-quarantined NPU");
        CHECK(tripi_dev_lease_fault_info_in(&reg, TRIPI_LEASE_DEV_NPU, &fi) &&
              fi.reason == TRIPI_DEV_FAULT_TEARDOWN_HANG, "fault reason is TEARDOWN_HANG");
        /* Drain late job and release, then confirm NPU stays permanently quarantined */
        CHECK(tripi_dev_lease_job_end(&l) == TRIPI_DEV_LEASE_OK, "late job end");
        CHECK(tripi_dev_lease_release_in(&l) == TRIPI_DEV_LEASE_OK, "release after late end");
        CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_NPU, "retry", &l, err, sizeof(err))
              == TRIPI_DEV_LEASE_ERR_QUARANTINED, "NPU remains permanently quarantined");

        /* CPU-only lease STILL succeeds even when all accelerators are quarantined! */
        CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_CPU, "cpu-ok", &l, err, sizeof(err))
              == TRIPI_DEV_LEASE_OK, "CPU lease succeeds while accelerators quarantined");
        CHECK(tripi_dev_lease_release_in(&l) == TRIPI_DEV_LEASE_OK, "release cpu");
        tripi_dev_lease_registry_destroy(&reg);
    }

    /* 5b. End-to-end irreversible process-wide quarantine through tripi_engine_create() (runs LAST!) */
    tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_GPU_HEAD, TRIPI_DEV_FAULT_GPU_HEAD_TIMEOUT,
                               "simulated 5.0s GPU head timeout");
    reset_mock_counters();
    TriPiEngineConfig gcfg;
    tripi_engine_config_default(&gcfg);
    gcfg.gguf_path       = dense_gguf;
    gcfg.npu_policy      = TRIPI_POLICY_OFF;
    gcfg.gpu_head_policy = TRIPI_POLICY_ON;
    gcfg.gpu_head_frac   = 0.25f;
    CHECK(tripi_engine_create(&gcfg) == NULL,
          "mandatory GPU head engine rejected after GPU_HEAD quarantine");
    CHECK(atomic_load(&g_load_calls) == 0,
          "quarantined GPU head rejected BEFORE attach");

    tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                               "simulated NPU timeout");
    reset_mock_counters();
    TriPiEngineConfig ncfg;
    tripi_engine_config_default(&ncfg);
    ncfg.gguf_path       = dense_gguf;
    ncfg.npu_policy      = TRIPI_POLICY_ON;
    ncfg.gpu_head_policy = TRIPI_POLICY_OFF;
    CHECK(tripi_engine_create(&ncfg) == NULL,
          "mandatory NPU engine rejected after NPU quarantine");
    CHECK(atomic_load(&g_load_calls) == 0,
          "quarantined NPU rejected BEFORE attach");

    TriPiEngineConfig g4cfg;
    tripi_engine_config_default(&g4cfg);
    g4cfg.gguf_path       = gemma4_gguf;
    g4cfg.npu_policy      = TRIPI_POLICY_AUTO;
    g4cfg.gpu_head_policy = TRIPI_POLICY_OFF;
    CHECK(tripi_engine_create(&g4cfg) == NULL,
          "Gemma-4 rejected BEFORE attach when NPU quarantined");
    CHECK(atomic_load(&g_gemma4_open_calls) == 0 && atomic_load(&g_npu_probe_calls) == 0,
          "quarantined Gemma-4 touched zero hardware/cache paths");

    /* CPU-only engine (including with CPU NEON drafter_path) MUST still succeed even when
     * NPU, GPU_HEAD, and GPU_AUX are permanently quarantined! */
    tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_GPU_AUX, TRIPI_DEV_FAULT_GPU_AUX_TIMEOUT,
                               "simulated GPU aux fault");
    TriPiEngineConfig cpu_cfg;
    tripi_engine_config_default(&cpu_cfg);
    cpu_cfg.gguf_path       = dense_gguf;
    cpu_cfg.npu_policy      = TRIPI_POLICY_OFF;
    cpu_cfg.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *cpu_ok = tripi_engine_create(&cpu_cfg);
    CHECK(cpu_ok != NULL && cpu_ok->unreserved_cpu_only,
          "CPU-only engine still succeeds after accelerator quarantine");
    tripi_engine_destroy(cpu_ok);

    reset_mock_counters();
    atomic_store(&g_drafter_open_succeed, 1);
    TriPiEngineConfig cpu_dr_cfg;
    tripi_engine_config_default(&cpu_dr_cfg);
    cpu_dr_cfg.gguf_path         = moe_gguf;
    cpu_dr_cfg.npu_policy        = TRIPI_POLICY_OFF;
    cpu_dr_cfg.gpu_head_policy   = TRIPI_POLICY_OFF;
    cpu_dr_cfg.gpu_shared_policy = TRIPI_POLICY_OFF;
    cpu_dr_cfg.drafter_path      = "/tmp/mock_dflash2.gguf";
    TriPiEngine *cpu_dr_ok = tripi_engine_create(&cpu_dr_cfg);
    CHECK(cpu_dr_ok != NULL && cpu_dr_ok->unreserved_cpu_only &&
          cpu_dr_ok->reserved_dev_mask == TRIPI_LEASE_DEV_CPU,
          "CPU-only + drafter_path succeeds even when GPU_AUX is quarantined");
    TriPiEngineInfo cpu_dr_info;
    tripi_engine_info(cpu_dr_ok, &cpu_dr_info);
    CHECK(cpu_dr_info.has_drafter && atomic_load(&g_drafter_open_calls) == 1,
          "CPU NEON drafter attaches even when GPU_AUX is quarantined");
    tripi_engine_destroy(cpu_dr_ok);
    atomic_store(&g_drafter_open_succeed, 0);

    /* Batched GPU head argmax must bypass GPU immediately when GPU_HEAD is quarantined! */
    {
        TriPiEngineConfig mcfg;
        tripi_engine_config_default(&mcfg);
        mcfg.gguf_path       = moe_gguf;
        mcfg.npu_policy      = TRIPI_POLICY_OFF;
        mcfg.gpu_head_policy = TRIPI_POLICY_OFF;
        TriPiEngine *meng = tripi_engine_create(&mcfg);
        CHECK(meng != NULL, "create moe engine for batch GPU head quarantine test");
        meng->gpu_head.active      = true;
        meng->gpu_head.cpu_r0      = 0;
        meng->gpu_head.cpu_r1      = 1;
        meng->gpu_head.head_launch = mock_batch_gpu_head_launch;
        meng->gpu_head.head_wait   = mock_batch_gpu_head_wait_fail;
        atomic_store(&g_mock_gpu_head_launches, 0);
        atomic_store(&g_mock_moe_batch_argmax, 0);
        float h_rows[2 * 32];
        memset(h_rows, 0, sizeof(h_rows));
        int32_t out_ids[2] = { -1, -1 };
        CHECK(tripi_engine_head_batch_argmax(meng, h_rows, 2, out_ids) == 0,
              "head_batch_argmax falls back to full CPU when GPU_HEAD quarantined");
        CHECK(atomic_load(&g_mock_gpu_head_launches) == 0,
              "quarantined GPU_HEAD must NOT launch GPU head in head_batch_argmax");
        CHECK(atomic_load(&g_mock_moe_batch_argmax) == 1 && out_ids[0] == 7 && out_ids[1] == 8,
              "head_batch_argmax routed directly to full CPU batch argmax");
        meng->gpu_head.active = false;
        tripi_engine_destroy(meng);
    }
    return 0;
}

typedef struct {
    TriPiEngine *eng;
    _Atomic int *stop_flag;
    _Atomic int  fail_code;
} PhaseTsanCtx;

static bool phase_pair_is_valid(int pf, int dec) {
    return (pf == 8 && dec == 4) ||
           (pf == 6 && dec == 2) ||
           (pf == 4 && dec == 4) ||
           (pf == 8 && dec == 8);
}

static void *phase_tsan_writer(void *arg) {
    PhaseTsanCtx *ctx = (PhaseTsanCtx *)arg;
    static const int pairs[4][2] = { { 8, 4 }, { 6, 2 }, { 4, 4 }, { 0, 0 } };
    for (int i = 0; i < 1000; i++) {
        int pf  = pairs[i & 3][0];
        int dec = pairs[i & 3][1];
        if (tripi_engine_set_phase_threads(ctx->eng, pf, dec) != 0) {
            atomic_store(&ctx->fail_code, 1);
            break;
        }
    }
    atomic_store(ctx->stop_flag, 1);
    return NULL;
}

static void *phase_tsan_reader(void *arg) {
    PhaseTsanCtx *ctx = (PhaseTsanCtx *)arg;
    char jbuf[1024];
    for (int i = 0; i < 1000 || atomic_load(ctx->stop_flag) == 0; i++) {
        int pf = 0, dec = 0;
        tripi_engine_get_phase_threads(ctx->eng, &pf, &dec);
        if (!phase_pair_is_valid(pf, dec)) {
            atomic_store(&ctx->fail_code, 2);
            break;
        }
        const TriPiResolvedConfig *rc = tripi_engine_resolved_config(ctx->eng);
        if (!rc || !phase_pair_is_valid(rc->model.prefill_threads, rc->model.decode_threads)) {
            atomic_store(&ctx->fail_code, 3);
            break;
        }
        size_t n = tripi_config_format_json(rc, jbuf, sizeof(jbuf));
        if (n == 0u || strstr(jbuf, "\"prefill_threads\":") == NULL ||
            strstr(jbuf, "\"decode_threads\":") == NULL) {
            atomic_store(&ctx->fail_code, 4);
            break;
        }
    }
    return NULL;
}

static void *phase_tsan_infer(void *arg) {
    PhaseTsanCtx *ctx = (PhaseTsanCtx *)arg;
    const int32_t prompt[4] = { 1, 2, 3, 4 };
    const int32_t vtoks[3]  = { 1, 2, 3 };
    int32_t vids[3] = { 0 };
    float h_out[32] = { 0 };
    int32_t tok = 1;
    for (int i = 0; i < 400 || atomic_load(ctx->stop_flag) == 0; i++) {
        if (tripi_engine_prefill_ex(ctx->eng, prompt, 4, 0, true, h_out, &tok) != 0 ||
            tripi_engine_step_ex(ctx->eng, tok, 4, h_out, &tok) != 0 ||
            tripi_engine_body_step_ex(ctx->eng, tok, 5, h_out) != 0 ||
            tripi_eng_moe_verify_batch(ctx->eng, vtoks, 3, 6, vids, NULL) != 0) {
            atomic_store(&ctx->fail_code, 5);
            break;
        }
        int cur = tripi_runtime_get_active_threads(ctx->eng->v4_rt);
        if (cur != 2 && cur != 4 && cur != 6 && cur != 8) {
            atomic_store(&ctx->fail_code, 6);
            break;
        }
    }
    return NULL;
}

static int test_phase_thread_overrides(const char *dense_gguf, const char *moe_gguf,
                                       const char *qwen35_gguf, const char *qwen4_gguf) {
    /* 1. Strict parser unit checks */
    int v = -99;
    const char *bad_vals[] = {
        NULL, "", "0", "-1", "-4", "+4", " 4", "4 ", "abc", "4x", "4.0",
        "0x4", "99999999999999999999999", "257", "1000"
    };
    for (size_t i = 0; i < sizeof(bad_vals) / sizeof(bad_vals[0]); i++) {
        CHECK(tripi_config_parse_thread_count_strict(bad_vals[i], 1, TRIPI_PHASE_THREADS_MAX, &v) != 0,
              "strict thread parser must reject '%s'", bad_vals[i] ? bad_vals[i] : "<null>");
    }
    CHECK(tripi_config_parse_thread_count_strict("1", 1, TRIPI_PHASE_THREADS_MAX, &v) == 0 && v == 1, "parse 1");
    CHECK(tripi_config_parse_thread_count_strict("4", 1, TRIPI_PHASE_THREADS_MAX, &v) == 0 && v == 4, "parse 4");
    CHECK(tripi_config_parse_thread_count_strict("8", 1, TRIPI_PHASE_THREADS_MAX, &v) == 0 && v == 8, "parse 8");
    CHECK(tripi_config_parse_thread_count_strict("256", 1, TRIPI_PHASE_THREADS_MAX, &v) == 0 && v == 256, "parse 256");

    /* 2. Fail-closed TRIPI_PREFILL_THREADS / TRIPI_DECODE_THREADS env parsing in tripi_engine_create */
    unsetenv("TRIPI_PREFILL_THREADS");
    unsetenv("TRIPI_DECODE_THREADS");
    const char *bad_envs[] = { "0", "-1", "+4", " 4", "4 ", "abc", "4t", "2.5", "99999999999999999999", "257" };
    for (size_t i = 0; i < sizeof(bad_envs) / sizeof(bad_envs[0]); i++) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = moe_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.n_threads       = 8;

        setenv("TRIPI_DECODE_THREADS", bad_envs[i], 1);
        CHECK(tripi_engine_create(&cfg) == NULL,
              "tripi_engine_create must fail closed on bad TRIPI_DECODE_THREADS='%s'", bad_envs[i]);
        unsetenv("TRIPI_DECODE_THREADS");

        setenv("TRIPI_PREFILL_THREADS", bad_envs[i], 1);
        CHECK(tripi_engine_create(&cfg) == NULL,
              "tripi_engine_create must fail closed on bad TRIPI_PREFILL_THREADS='%s'", bad_envs[i]);
        unsetenv("TRIPI_PREFILL_THREADS");
    }

    /* Exceeding explicit cfg.n_threads must fail closed for both env and create_ex */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = moe_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.n_threads       = 4;

        setenv("TRIPI_DECODE_THREADS", "8", 1);
        CHECK(tripi_engine_create(&cfg) == NULL,
              "tripi_engine_create must reject TRIPI_DECODE_THREADS > explicit n_threads");
        unsetenv("TRIPI_DECODE_THREADS");

        TriPiEnginePhaseThreads bad_pt = { .prefill_threads = 6, .decode_threads = 2 };
        CHECK(tripi_engine_create_ex(&cfg, &bad_pt) == NULL,
              "tripi_engine_create_ex must reject prefill_threads > explicit n_threads");

        TriPiEnginePhaseThreads neg_pt = { .prefill_threads = -1, .decode_threads = 2 };
        CHECK(tripi_engine_create_ex(&cfg, &neg_pt) == NULL,
              "tripi_engine_create_ex must reject negative prefill_threads");

        TriPiEnginePhaseThreads big_pt = { .prefill_threads = 2, .decode_threads = 257 };
        CHECK(tripi_engine_create_ex(&cfg, &big_pt) == NULL,
              "tripi_engine_create_ex must reject decode_threads > TRIPI_PHASE_THREADS_MAX");
    }

    /* 3. Valid 8T prefill / 4T decode split on MoE (with dense27b_runner == NULL),
     *    precedence over env & W2, every v4 path switches and restores cleanly! */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = moe_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.n_threads       = 8;

        /* Env sets 2/3, explicit create_ex sets 8/4 -> explicit MUST win */
        setenv("TRIPI_PREFILL_THREADS", "2", 1);
        setenv("TRIPI_DECODE_THREADS", "3", 1);
        TriPiEnginePhaseThreads pt = { .prefill_threads = 8, .decode_threads = 4 };
        TriPiEngine *eng = tripi_engine_create_ex(&cfg, &pt);
        unsetenv("TRIPI_PREFILL_THREADS");
        unsetenv("TRIPI_DECODE_THREADS");
        CHECK(eng != NULL && eng->v4_rt != NULL, "create moe engine with 8/4 phase threads");

        /* Normalize mock spawned_threads to 8 so test is deterministic on <8-core CI hosts too */
        eng->v4_rt->spawned_threads = 8;
        /* Simulate W2 autotuner recommending conflicting 6/7 -> explicit 8/4 MUST win */
        eng->w2_pf_threads  = 6;
        eng->w2_dec_threads = 7;

        int got_pf = 0, got_dec = 0;
        tripi_engine_get_phase_threads(eng, &got_pf, &got_dec);
        CHECK(got_pf == 8 && got_dec == 4,
              "explicit 8/4 beats env and W2 (got pf=%d dec=%d)", got_pf, got_dec);

        /* Verify resolved_config JSON reflects explicit provenance */
        CHECK(tripi_engine_set_phase_threads(eng, 8, 4) == 0, "set_phase_threads(8, 4)");
        char jbuf[1024];
        size_t jlen = tripi_config_format_json(tripi_engine_resolved_config(eng), jbuf, sizeof(jbuf));
        CHECK(jlen > 0 && strstr(jbuf, "\"prefill_threads\":8") != NULL &&
              strstr(jbuf, "\"prefill_threads_src\":\"explicit\"") != NULL &&
              strstr(jbuf, "\"decode_threads\":4") != NULL &&
              strstr(jbuf, "\"decode_threads_src\":\"explicit\"") != NULL,
              "resolved_config JSON must surface prefill/decode threads & sources: %s", jbuf);

        /* Prefill -> 8T */
        const int32_t prompt[4] = { 1, 2, 3, 4 };
        float h_out[64] = {0};
        int32_t tok = -1;
        atomic_store(&g_obs_moe_pf_thr, 0);
        CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_out, &tok) == 0, "moe prefill_ex");
        CHECK(atomic_load(&g_obs_moe_pf_thr) == 8 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 8,
              "moe prefill must run with 8 active threads (got obs=%d cur=%d)",
              atomic_load(&g_obs_moe_pf_thr), tripi_runtime_get_active_threads(eng->v4_rt));

        /* Plain decode step -> 4T */
        atomic_store(&g_obs_moe_step_thr, 0);
        CHECK(tripi_engine_step_ex(eng, tok, 4, h_out, &tok) == 0, "moe step_ex");
        CHECK(atomic_load(&g_obs_moe_step_thr) == 4 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 4,
              "moe step must run with 4 active threads (got obs=%d cur=%d)",
              atomic_load(&g_obs_moe_step_thr), tripi_runtime_get_active_threads(eng->v4_rt));

        /* Sampled decode body_step -> 4T (regression guard: must NOT reset to spawned 8T!) */
        atomic_store(&g_obs_moe_bstep_thr, 0);
        CHECK(tripi_engine_body_step_ex(eng, tok, 5, h_out) == 0, "moe body_step_ex");
        CHECK(atomic_load(&g_obs_moe_bstep_thr) == 4 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 4,
              "moe body_step must run with 4 active threads (got obs=%d cur=%d)",
              atomic_load(&g_obs_moe_bstep_thr), tripi_runtime_get_active_threads(eng->v4_rt));

        /* Speculative verify_batch with dense27b_runner == NULL -> 4T */
        CHECK(eng->dense27b_runner == NULL, "dense27b_runner is NULL on CPU MoE");
        int32_t vtoks[3] = { 1, 2, 3 };
        int32_t vids[3]  = { -1, -1, -1 };
        atomic_store(&g_obs_moe_verify_thr, 0);
        CHECK(tripi_eng_moe_verify_batch(eng, vtoks, 3, 6, vids, NULL) == 0, "moe verify_batch");
        CHECK(atomic_load(&g_obs_moe_verify_thr) == 4 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 4,
              "moe verify_batch (CPU) must run with 4 active threads (got obs=%d cur=%d)",
              atomic_load(&g_obs_moe_verify_thr), tripi_runtime_get_active_threads(eng->v4_rt));

        /* Continuous batch_forward: decode batch -> 4T, verify batch -> 4T, prefill batch -> 8T */
        if (eng->info.can_batch) {
            int sids[2] = { 0, 1 }, pos0s[2] = { 0, 0 };
            int dec_lens[2] = { 1, 1 }, pf_lens[2] = { 4, 1 };
            int32_t flat[5] = { 1, 2, 3, 4, 5 };
            int32_t b_out[2] = { -1, -1 };
            atomic_store(&g_obs_moe_batch_thr, 0);
            CHECK(tripi_engine_batch_forward(eng, 2, sids, pos0s, dec_lens, flat, 0, b_out, NULL) == 0,
                  "moe batch_forward decode");
            CHECK(atomic_load(&g_obs_moe_batch_thr) == 4,
                  "batch_forward decode must use 4T (got %d)", atomic_load(&g_obs_moe_batch_thr));

            atomic_store(&g_obs_moe_batch_thr, 0);
            CHECK(tripi_engine_batch_forward(eng, 2, sids, pos0s, pf_lens, flat, 0, b_out, NULL) == 0,
                  "moe batch_forward prefill");
            CHECK(atomic_load(&g_obs_moe_batch_thr) == 8,
                  "batch_forward prefill must use 8T (got %d)", atomic_load(&g_obs_moe_batch_thr));

            atomic_store(&g_obs_moe_batch_thr, 0);
            CHECK(tripi_engine_batch_forward(eng, 2, sids, pos0s, pf_lens, flat, 1, b_out, NULL) == 0,
                  "moe batch_forward verify");
            CHECK(atomic_load(&g_obs_moe_batch_thr) == 4,
                  "batch_forward verify must use 4T (got %d)", atomic_load(&g_obs_moe_batch_thr));
        }

        /* Next prefill restores cleanly back to 8T! */
        atomic_store(&g_obs_moe_pf_thr, 0);
        CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_out, &tok) == 0, "moe prefill_ex 2");
        CHECK(atomic_load(&g_obs_moe_pf_thr) == 8 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 8,
              "subsequent prefill must restore 8T (got %d)", atomic_load(&g_obs_moe_pf_thr));

        /* Reject invalid runtime setter updates */
        CHECK(tripi_engine_set_phase_threads(eng, -1, 4) != 0, "set_phase_threads negative rejected");
        CHECK(tripi_engine_set_phase_threads(eng, 8, 9) != 0, "set_phase_threads > req_n_threads rejected");
        CHECK(tripi_engine_set_phase_threads(eng, 8, 257) != 0, "set_phase_threads > max rejected");

        /* Calling set_phase_threads mid-decode must NOT clobber v4_rt active threads before phase entry */
        atomic_store(&g_obs_moe_step_thr, 0);
        CHECK(tripi_engine_step_ex(eng, tok, 4, h_out, &tok) == 0 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 4,
              "active threads at 4T during decode");
        CHECK(tripi_engine_set_phase_threads(eng, 8, 2) == 0, "update phase threads to 8/2 mid-decode");
        CHECK(tripi_runtime_get_active_threads(eng->v4_rt) == 4,
              "set_phase_threads must NOT clobber v4_rt active threads mid-dispatch (got %d)",
              tripi_runtime_get_active_threads(eng->v4_rt));
        atomic_store(&g_obs_moe_step_thr, 0);
        CHECK(tripi_engine_step_ex(eng, tok, 5, h_out, &tok) == 0 &&
              atomic_load(&g_obs_moe_step_thr) == 2 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 2,
              "next decode phase boundary applies 2T cleanly");
        atomic_store(&g_obs_moe_pf_thr, 0);
        CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_out, &tok) == 0 &&
              atomic_load(&g_obs_moe_pf_thr) == 8 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 8,
              "next prefill phase boundary applies 8T cleanly");

        /* Clearing overrides (0, 0) restores W2 (6/7) or spawned (8/8 when W2=0) cleanly at next phase */
        eng->w2_pf_threads  = 0;
        eng->w2_dec_threads = 0;
        CHECK(tripi_engine_set_phase_threads(eng, 0, 0) == 0, "clear phase thread overrides");
        tripi_engine_get_phase_threads(eng, &got_pf, &got_dec);
        CHECK(got_pf == 8 && got_dec == 8,
              "clearing overrides resolves to spawned 8/8 (got pf=%d dec=%d)", got_pf, got_dec);
        atomic_store(&g_obs_moe_step_thr, 0);
        CHECK(tripi_engine_step_ex(eng, tok, 4, h_out, &tok) == 0 &&
              atomic_load(&g_obs_moe_step_thr) == 8 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 8,
              "decode after clearing overrides runs at full spawned 8T");

        tripi_engine_destroy(eng);
    }

    /* 4. Env-driven split on Dense + clamping when override > spawned (auto n_threads=0) */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = dense_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.n_threads       = 0; /* auto */

        setenv("TRIPI_PREFILL_THREADS", "8", 1);
        setenv("TRIPI_DECODE_THREADS", "2", 1);
        TriPiEngine *eng = tripi_engine_create(&cfg);
        unsetenv("TRIPI_PREFILL_THREADS");
        unsetenv("TRIPI_DECODE_THREADS");
        CHECK(eng != NULL && eng->v4_rt != NULL, "create dense engine with env 8/2");

        /* Simulate a 4-core host (spawned = 4): prefill=8 clamps cleanly to 4, decode stays 2 */
        eng->v4_rt->spawned_threads = 4;
        int got_pf = 0, got_dec = 0;
        tripi_engine_get_phase_threads(eng, &got_pf, &got_dec);
        CHECK(got_pf == 4 && got_dec == 2,
              "clamping > spawned yields pf=4 dec=2 (got pf=%d dec=%d)", got_pf, got_dec);

        const int32_t prompt[3] = { 1, 2, 3 };
        float h_out[32] = {0};
        int32_t tok = -1;
        atomic_store(&g_obs_dense_pf_thr, 0);
        CHECK(tripi_engine_prefill_ex(eng, prompt, 3, 0, true, h_out, &tok) == 0 &&
              atomic_load(&g_obs_dense_pf_thr) == 4,
              "dense prefill clamped to 4T (got %d)", atomic_load(&g_obs_dense_pf_thr));

        atomic_store(&g_obs_dense_step_thr, 0);
        CHECK(tripi_engine_step_ex(eng, tok, 3, h_out, &tok) == 0 &&
              atomic_load(&g_obs_dense_step_thr) == 2,
              "dense step runs at 2T (got %d)", atomic_load(&g_obs_dense_step_thr));

        atomic_store(&g_obs_dense_step_thr, 0);
        CHECK(tripi_engine_body_step_ex(eng, tok, 4, h_out) == 0 &&
              atomic_load(&g_obs_dense_step_thr) == 2,
              "dense body_step runs at 2T (got %d)", atomic_load(&g_obs_dense_step_thr));

        tripi_engine_destroy(eng);
    }

    /* 5. Qwen4 (qwen4exp) engine phase switching across prefill / step / body_step / batch_forward */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = qwen4_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.n_threads       = 8;

        TriPiEnginePhaseThreads pt = { .prefill_threads = 8, .decode_threads = 3 };
        TriPiEngine *eng = tripi_engine_create_ex(&cfg, &pt);
        CHECK(eng != NULL && eng->v4_rt != NULL && eng->info.family == TRIPI_FAMILY_QWEN4,
              "create qwen4 engine with 8/3 phase threads");
        eng->v4_rt->spawned_threads = 8;

        const int32_t prompt[4] = { 1, 2, 3, 4 };
        float h_out[32] = { 0 };
        int32_t tok = -1;
        atomic_store(&g_obs_q4_pf_thr, 0);
        CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_out, &tok) == 0 &&
              atomic_load(&g_obs_q4_pf_thr) == 8,
              "qwen4 prefill runs at 8T (got %d)", atomic_load(&g_obs_q4_pf_thr));

        atomic_store(&g_obs_q4_step_thr, 0);
        CHECK(tripi_engine_step_ex(eng, tok, 4, h_out, &tok) == 0 &&
              atomic_load(&g_obs_q4_step_thr) == 3,
              "qwen4 step runs at 3T (got %d)", atomic_load(&g_obs_q4_step_thr));

        atomic_store(&g_obs_q4_bstep_thr, 0);
        CHECK(tripi_engine_body_step_ex(eng, tok, 5, h_out) == 0 &&
              atomic_load(&g_obs_q4_bstep_thr) == 3,
              "qwen4 body_step runs at 3T (got %d)", atomic_load(&g_obs_q4_bstep_thr));

        int sids[2] = { 0, 1 }, pos0s[2] = { 0, 0 };
        int dec_lens[2] = { 1, 1 }, pf_lens[2] = { 3, 1 };
        int32_t flat[4] = { 1, 2, 3, 4 };
        int32_t b_out[2] = { -1, -1 };

        atomic_store(&g_obs_q4_batch_thr, 0);
        CHECK(tripi_engine_batch_forward(eng, 2, sids, pos0s, dec_lens, flat, 0, b_out, NULL) == 0 &&
              atomic_load(&g_obs_q4_batch_thr) == 3,
              "qwen4 batch_forward decode runs at 3T (got %d)", atomic_load(&g_obs_q4_batch_thr));

        atomic_store(&g_obs_q4_batch_thr, 0);
        CHECK(tripi_engine_batch_forward(eng, 2, sids, pos0s, pf_lens, flat, 1, b_out, NULL) == 0 &&
              atomic_load(&g_obs_q4_batch_thr) == 3,
              "qwen4 batch_forward verify runs at 3T (got %d)", atomic_load(&g_obs_q4_batch_thr));

        atomic_store(&g_obs_q4_batch_thr, 0);
        CHECK(tripi_engine_batch_forward(eng, 2, sids, pos0s, pf_lens, flat, 0, b_out, NULL) == 0 &&
              atomic_load(&g_obs_q4_batch_thr) == 8,
              "qwen4 batch_forward prefill runs at 8T (got %d)", atomic_load(&g_obs_q4_batch_thr));

        atomic_store(&g_obs_q4_pf_thr, 0);
        CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_out, &tok) == 0 &&
              atomic_load(&g_obs_q4_pf_thr) == 8,
              "qwen4 prefill turn 2 restores 8T (got %d)", atomic_load(&g_obs_q4_pf_thr));

        tripi_engine_destroy(eng);
    }

    /* 6. REAL csrc/tripi_dense27b.c non-NULL dense27b_runner phase-thread override regression:
     *    proves prefill, prefill_all_h, CPU M=1 step, hetero NPU M=1 body_step, verify_batch,
     *    batch_forward (decode/verify/prefill), and clear (0,0) restore all honor overrides! */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = qwen35_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.n_threads       = 8;

        TriPiEnginePhaseThreads pt = { .prefill_threads = 6, .decode_threads = 3 };
        TriPiEngine *eng = tripi_engine_create_ex(&cfg, &pt);
        CHECK(eng != NULL && eng->v4_rt != NULL && eng->info.family == TRIPI_FAMILY_MOE,
              "create qwen35 engine for real dense27b runner test");
        eng->v4_rt->spawned_threads = 8;
        /* Simulate CIX P1 F9 attach state: active=7 (coop_threads=7), spawned=8 (cpu_m1_threads=8) */
        tripi_runtime_set_active_threads(eng->v4_rt, 7);

        atomic_store(&g_mock_d27_enable, 1);
        char derr[128] = { 0 };
        TriPiDense27BRunner *dr = tripi_dense27b_open("/mock/d27", eng->gguf, 1, 32, 64, 1, derr, sizeof(derr));
        atomic_store(&g_mock_d27_enable, 0);
        CHECK(dr != NULL, "real tripi_dense27b_open succeeded (%s)", derr);
        tripi_dense27b_attach_v4(dr, eng->v4_rt, eng->v4_moe);
        eng->dense27b_runner = dr;

        const int32_t prompt[4] = { 1, 2, 3, 4 };
        float h_out[32] = { 0 };
        float all_h[4 * 32] = { 0 };
        int32_t tok = -1;

        /* 6a. Prefill via dense27b_runner: body AND head run at 6T (NOT coop_threads=7) */
        atomic_store(&g_obs_d27_attn_thr, 0);
        atomic_store(&g_obs_d27_ffn_thr, 0);
        atomic_store(&g_obs_moe_head_thr, 0);
        CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_out, &tok) == 0, "d27 prefill_ex");
        CHECK(atomic_load(&g_obs_d27_attn_thr) == 6 &&
              atomic_load(&g_obs_d27_ffn_thr) == 6 &&
              atomic_load(&g_obs_moe_head_thr) == 6,
              "d27 prefill must run body+head at 6T (got attn=%d ffn=%d head=%d)",
              atomic_load(&g_obs_d27_attn_thr), atomic_load(&g_obs_d27_ffn_thr),
              atomic_load(&g_obs_moe_head_thr));

        /* 6b. Prefill all_h via dense27b_runner -> 6T */
        atomic_store(&g_obs_d27_ffn_thr, 0);
        CHECK(tripi_engine_prefill_all_h_ex(eng, prompt, 4, 0, all_h) == 0 &&
              atomic_load(&g_obs_d27_ffn_thr) == 6,
              "d27 prefill_all_h must run at 6T (got %d)", atomic_load(&g_obs_d27_ffn_thr));

        /* 6c. CPU M=1 decode step via dense27b_runner: body_step AND head run at 3T (NOT cpu_m1_threads=8) */
        tripi_dense27b_set_cpu_m1(dr, true);
        atomic_store(&g_obs_moe_bstep_thr, 0);
        atomic_store(&g_obs_moe_head_thr, 0);
        CHECK(tripi_engine_step_ex(eng, tok, 4, h_out, &tok) == 0, "d27 cpu m1 step_ex");
        CHECK(atomic_load(&g_obs_moe_bstep_thr) == 3 &&
              atomic_load(&g_obs_moe_head_thr) == 3,
              "d27 cpu M=1 decode must run body+head at 3T (got body=%d head=%d)",
              atomic_load(&g_obs_moe_bstep_thr), atomic_load(&g_obs_moe_head_thr));

        /* 6d. Hetero NPU M=1 body_step via dense27b_runner -> 3T (NOT coop_threads=7) */
        tripi_dense27b_set_cpu_m1(dr, false);
        atomic_store(&g_obs_d27_ffn_thr, 0);
        CHECK(tripi_engine_body_step_ex(eng, tok, 5, h_out) == 0 &&
              atomic_load(&g_obs_d27_ffn_thr) == 3,
              "d27 hetero NPU M=1 body_step must run at 3T (got %d)", atomic_load(&g_obs_d27_ffn_thr));

        /* 6e. Speculative verify_batch via dense27b_verify_body -> body+head run at 3T (NOT coop_threads=7) */
        const int32_t vtoks[4] = { 1, 2, 3, 4 };
        int32_t vids[4] = { -1, -1, -1, -1 };
        atomic_store(&g_obs_d27_ffn_thr, 0);
        atomic_store(&g_obs_moe_hbatch_thr, 0);
        CHECK(tripi_eng_moe_verify_batch(eng, vtoks, 4, 6, vids, NULL) == 0, "d27 verify_batch");
        CHECK(atomic_load(&g_obs_d27_ffn_thr) == 3 &&
              atomic_load(&g_obs_moe_hbatch_thr) == 3,
              "d27 verify_batch must run body+head at 3T (got ffn=%d hbatch=%d)",
              atomic_load(&g_obs_d27_ffn_thr), atomic_load(&g_obs_moe_hbatch_thr));

        /* 6f. Batched forward via dense27b_batch_forward: decode=3T, verify=3T, prefill=6T */
        int sids[2] = { 0, 1 }, pos0s[2] = { 0, 0 };
        int dec_lens[2] = { 1, 1 }, pf_lens[2] = { 3, 1 };
        int32_t flat[4] = { 1, 2, 3, 4 };
        int32_t b_out[2] = { -1, -1 };

        atomic_store(&g_obs_d27_batch_thr, 0);
        atomic_store(&g_obs_d27_ffn_thr, 0);
        CHECK(tripi_engine_batch_forward(eng, 2, sids, pos0s, dec_lens, flat, 0, b_out, NULL) == 0 &&
              atomic_load(&g_obs_d27_batch_thr) == 3 && atomic_load(&g_obs_d27_ffn_thr) == 3,
              "d27 batch_forward decode must run at 3T (got attn=%d ffn=%d)",
              atomic_load(&g_obs_d27_batch_thr), atomic_load(&g_obs_d27_ffn_thr));

        atomic_store(&g_obs_d27_batch_thr, 0);
        CHECK(tripi_engine_batch_forward(eng, 2, sids, pos0s, pf_lens, flat, 1, b_out, NULL) == 0 &&
              atomic_load(&g_obs_d27_batch_thr) == 3,
              "d27 batch_forward verify must run at 3T (got %d)", atomic_load(&g_obs_d27_batch_thr));

        atomic_store(&g_obs_d27_batch_thr, 0);
        CHECK(tripi_engine_batch_forward(eng, 2, sids, pos0s, pf_lens, flat, 0, b_out, NULL) == 0 &&
              atomic_load(&g_obs_d27_batch_thr) == 6,
              "d27 batch_forward prefill must run at 6T (got %d)", atomic_load(&g_obs_d27_batch_thr));

        /* 6g. Clear overrides (0, 0) restores default coop_threads=7 and cpu_m1_threads=8 cleanly */
        CHECK(tripi_engine_set_phase_threads(eng, 0, 0) == 0, "d27 clear overrides");
        atomic_store(&g_obs_d27_ffn_thr, 0);
        CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_out, &tok) == 0 &&
              atomic_load(&g_obs_d27_ffn_thr) == 7,
              "d27 prefill after clear restores coop_threads=7 (got %d)", atomic_load(&g_obs_d27_ffn_thr));
        tripi_dense27b_set_cpu_m1(dr, true);
        atomic_store(&g_obs_moe_bstep_thr, 0);
        CHECK(tripi_engine_step_ex(eng, tok, 4, h_out, &tok) == 0 &&
              atomic_load(&g_obs_moe_bstep_thr) == 8,
              "d27 cpu M=1 step after clear restores cpu_m1_threads=8 (got %d)", atomic_load(&g_obs_moe_bstep_thr));

        tripi_engine_destroy(eng);
    }

    /* 6h. Lazy Dense-27B attach after a transient 2T decode call MUST capture d27_base_coop_threads=7
     *     (not transient 2T) so clearing overrides (0, 0) restores 7T coop and 8T CPU M=1! */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = qwen35_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.n_threads       = 8;

        TriPiEnginePhaseThreads pt = { .prefill_threads = 6, .decode_threads = 2 };
        TriPiEngine *eng = tripi_engine_create_ex(&cfg, &pt);
        CHECK(eng != NULL && eng->v4_rt != NULL && eng->dense27b_runner == NULL,
              "create qwen35 engine for lazy dense27b attach baseline test");
        eng->v4_rt->spawned_threads = 8;
        eng->d27_base_coop_threads  = 7;
        eng->unreserved_cpu_only    = false;
        eng->cfg.npu_policy         = TRIPI_POLICY_AUTO;
        eng->reserved_dev_mask     |= TRIPI_LEASE_DEV_NPU;
        eng->dense27b_lazy_pending  = true;
        eng->dense27b_lazy_failed   = false;
        snprintf(eng->dense27b_dir, sizeof(eng->dense27b_dir), "/mock/d27");

        /* Step 1: 1-token batch_forward skips lazy init (total_n < 2) and leaves v4_rt at transient 2T */
        int sid1[1] = { 0 }, pos1[1] = { 0 }, len1[1] = { 1 };
        int32_t flat1[1] = { 1 }, bout1[1] = { -1 };
        atomic_store(&g_obs_moe_batch_thr, 0);
        CHECK(tripi_engine_batch_forward(eng, 1, sid1, pos1, len1, flat1, 0, bout1, NULL) == 0 &&
              eng->dense27b_runner == NULL &&
              atomic_load(&g_obs_moe_batch_thr) == 2 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 2,
              "1-token batch skips lazy d27 init and leaves active threads at transient 2T");

        /* Step 2: 4-token prefill triggers lazy dense27b attach while v4_rt was at 2T -> runs at override 6T */
        const int32_t prompt[4] = { 1, 2, 3, 4 };
        float h_out[32] = { 0 };
        int32_t tok = -1;
        atomic_store(&g_mock_d27_enable, 1);
        atomic_store(&g_obs_d27_ffn_thr, 0);
        int prc = tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_out, &tok);
        atomic_store(&g_mock_d27_enable, 0);
        CHECK(prc == 0 && eng->dense27b_runner != NULL && atomic_load(&g_obs_d27_ffn_thr) == 6,
              "lazy d27 attach during prefill runs at override 6T (rc=%d dr=%p ffn=%d)",
              prc, (void *)eng->dense27b_runner, atomic_load(&g_obs_d27_ffn_thr));

        /* Step 3: Clear overrides (0, 0) -> MUST restore baseline coop_threads=7 (NOT transient 2T!) */
        CHECK(tripi_engine_set_phase_threads(eng, 0, 0) == 0, "lazy d27 clear overrides");
        atomic_store(&g_obs_d27_ffn_thr, 0);
        CHECK(tripi_engine_prefill_ex(eng, prompt, 4, 0, true, h_out, &tok) == 0 &&
              atomic_load(&g_obs_d27_ffn_thr) == 7,
              "lazy d27 clear MUST restore baseline coop_threads=7, not transient 2T (got %d)",
              atomic_load(&g_obs_d27_ffn_thr));
        tripi_dense27b_set_cpu_m1(eng->dense27b_runner, true);
        atomic_store(&g_obs_moe_bstep_thr, 0);
        CHECK(tripi_engine_step_ex(eng, tok, 4, h_out, &tok) == 0 &&
              atomic_load(&g_obs_moe_bstep_thr) == 8,
              "lazy d27 clear MUST restore cpu_m1_threads=8 (got %d)",
              atomic_load(&g_obs_moe_bstep_thr));

        tripi_engine_destroy(eng);
    }

    /* 7. Zaya NPU hetero phase selection: true prefill -> 8T vs Zaya NPU verify -> 4T */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = moe_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.n_threads       = 8;

        TriPiEnginePhaseThreads pt = { .prefill_threads = 8, .decode_threads = 4 };
        TriPiEngine *eng = tripi_engine_create_ex(&cfg, &pt);
        CHECK(eng != NULL && eng->v4_rt != NULL, "create moe engine for hetero phase test");
        eng->v4_rt->spawned_threads = 8;

        int dummy_npu = 1;
        eng->npu_runner = (TriPiNpuMoe *)&dummy_npu;
        eng->npu_owned  = false;
        atomic_store(&g_mock_npu_moe_enable, 1);

        const int32_t ids[4] = { 1, 2, 3, 4 };
        float h_out[32] = { 0 };
        int32_t tok = -1;

        atomic_store(&g_obs_moe_hetero_thr, 0);
        CHECK(tripi_eng_prefill_moe_hetero(eng, ids, NULL, 4, 0, true, h_out, &tok) == 0 &&
              atomic_load(&g_obs_moe_hetero_thr) == 8 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 8,
              "hetero prompt prefill must run at 8T (got obs=%d cur=%d)",
              atomic_load(&g_obs_moe_hetero_thr), tripi_runtime_get_active_threads(eng->v4_rt));

        atomic_store(&g_obs_moe_hetero_thr, 0);
        CHECK(tripi_eng_prefill_moe_hetero_phase(eng, ids, NULL, 4, 4, false,
                                                 TRIPI_PHASE_DECODE, h_out, NULL) == 0 &&
              atomic_load(&g_obs_moe_hetero_thr) == 4 &&
              tripi_runtime_get_active_threads(eng->v4_rt) == 4,
              "hetero Zaya NPU verify (TRIPI_PHASE_DECODE) must run at 4T (got obs=%d cur=%d)",
              atomic_load(&g_obs_moe_hetero_thr), tripi_runtime_get_active_threads(eng->v4_rt));

        atomic_store(&g_mock_npu_moe_enable, 0);
        eng->npu_runner = NULL;
        tripi_engine_destroy(eng);
    }

    /* 8. TSan concurrency stress: concurrent set_phase_threads + get_phase_threads +
     *    resolved_config JSON + live prefill/decode/verify with zero races and zero torn pairs */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = moe_gguf;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.n_threads       = 8;

        TriPiEnginePhaseThreads pt = { .prefill_threads = 8, .decode_threads = 4 };
        TriPiEngine *eng = tripi_engine_create_ex(&cfg, &pt);
        CHECK(eng != NULL && eng->v4_rt != NULL, "create moe engine for TSan concurrency test");
        eng->v4_rt->spawned_threads = 8;

        _Atomic int stop_flag = 0;
        PhaseTsanCtx ctx = { .eng = eng, .stop_flag = &stop_flag, .fail_code = 0 };
        pthread_t tw, tr, ti;
        CHECK(pthread_create(&tw, NULL, phase_tsan_writer, &ctx) == 0, "spawn writer");
        CHECK(pthread_create(&tr, NULL, phase_tsan_reader, &ctx) == 0, "spawn reader");
        CHECK(pthread_create(&ti, NULL, phase_tsan_infer,  &ctx) == 0, "spawn infer");
        pthread_join(tw, NULL);
        pthread_join(tr, NULL);
        pthread_join(ti, NULL);
        CHECK(atomic_load(&ctx.fail_code) == 0,
              "concurrent phase-thread stress failed (code=%d)", atomic_load(&ctx.fail_code));

        tripi_engine_destroy(eng);
    }

    return 0;
}

int main(void) {
    char tmpdir[] = "/tmp/tripi_s2_fix.XXXXXX";
    if (!mkdtemp(tmpdir)) {
        fprintf(stderr, "mkdtemp failed\n");
        return 1;
    }
    char dense_p[512], moe_p[512], qwen35_p[512], qwen4_p[512], gemma4_p[512];
    snprintf(dense_p,  sizeof(dense_p),  "%s/dense.gguf",  tmpdir);
    snprintf(moe_p,    sizeof(moe_p),    "%s/moe.gguf",    tmpdir);
    snprintf(qwen35_p, sizeof(qwen35_p), "%s/qwen35.gguf", tmpdir);
    snprintf(qwen4_p,  sizeof(qwen4_p),  "%s/qwen4.gguf",  tmpdir);
    snprintf(gemma4_p, sizeof(gemma4_p), "%s/gemma4.gguf", tmpdir);

    int rc = 0;
    if (write_fixture_gguf(dense_p,  "llama",    16, 2, 1, 8,  32, 0, 0, true)  != 0 ||
        write_fixture_gguf(moe_p,    "qwen3moe", 32, 2, 1, 16, 64, 8, 2, false) != 0 ||
        write_fixture_gguf(qwen35_p, "qwen35",   32, 2, 1, 16, 64, 0, 0, false) != 0 ||
        write_fixture_gguf(qwen4_p,  "qwen4exp", 32, 2, 1, 16, 64, 8, 2, false) != 0 ||
        write_fixture_gguf(gemma4_p, "gemma4",   32, 2, 1, 16, 64, 0, 0, false) != 0) {
        fprintf(stderr, "failed to write synthetic GGUF fixtures\n");
        rc = -1;
    }

    if (rc == 0 && tripi_registry_register(&g_mi_dense_desc) != 0) {
        fprintf(stderr, "failed to register mi-dense\n");
        rc = -1;
    }
    if (rc == 0) rc = test_interleave_and_destroy_orders();
    if (rc == 0) rc = test_concurrent_spec_prior_isolation();
    if (rc == 0) rc = test_r4b_typed_binding_absence();
    if (rc == 0) rc = test_s2_third_thread_destroy_and_explicit_ctx(moe_p);
    if (rc == 0) rc = test_s2_failed_load_releases_leases(dense_p);
    if (rc == 0) rc = test_s2_conflict_and_preattach_rejection(dense_p, qwen35_p, gemma4_p);
    if (rc == 0) rc = test_s2_clean_teardown_and_reacquire(dense_p);
    if (rc == 0) rc = test_p3a_per_domain_coexistence_and_quarantine();
    if (rc == 0) rc = test_s2_unreserved_cpu_suppresses_overrides(moe_p, qwen35_p);
    if (rc == 0) rc = test_p6b_cpu_drafter_no_gpu_aux_lease(moe_p, qwen35_p);
    if (rc == 0) rc = test_s2_ctx_ownership_and_uaf_safety();
    if (rc == 0) rc = test_phase_thread_overrides(dense_p, moe_p, qwen35_p, qwen4_p);
    if (rc == 0) rc = test_s2_quarantine_blocks_reacquisition(dense_p, moe_p, gemma4_p);

    (void)tripi_registry_unregister("mi-dense");
    unlink(dense_p);
    unlink(moe_p);
    unlink(qwen35_p);
    unlink(qwen4_p);
    unlink(gemma4_p);
    rmdir(tmpdir);

    if (rc == 0) {
        printf("test_multi_instance: PASS (R1 interleave/TSan + R4b bind + S2 3rd-thread destroy/ctx/lease/conflict/drain/shb/cpu-override/quarantine)\n");
    } else {
        fprintf(stderr, "test_multi_instance: FAIL (%d)\n", rc);
    }
    return rc == 0 ? 0 : 1;
}
