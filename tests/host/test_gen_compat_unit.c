/*
 * test_gen_compat_unit.c - Host ASan+UBSan+LSan AND TSan verification suite for Wave 6 / P2
 *   (Unified generation compatibility, E5 grammar wiring, X2 advanced sampling & speculative
 *    verification wiring, P3 `--template jinja` wiring, and H3 fallback/mask metrics).
 *
 * Suites:
 *   1. Cross-surface bit-identical parity (CLI / C ABI v1.3 / OpenAI / Ollama) across first
 *      token, multi-token stochastic+penalties+bias+min_p+typical_p, resumed prefixes, and
 *      disabled-path legacy parity through real `tripi_generate.c`.
 *   2. Mixed concurrent scheduler batches (B=4 disjoint options/seeds) + 4-thread TSan stress.
 *   3. Parameter validation, preserved defaults, unsupported OpenAI rejections, pre-header
 *      FLUNG family rejections (exact param names), and programmatic capability matrix JSON.
 *   4. OpenAI `logprobs` JSON formatter (non-stream + stream) end-to-end through real
 *      `tripi_generate.c` with split multi-byte UTF-8 (`€`, `😀`), lone fragments, and stop
 *      stripping (both mid-stream stop and post-hoc `trim_trailing_bytes`).
 *   5. E5 strict JSON Schema / GBNF / Regex + distinct `"incomplete"` on exhaustion +
 *      prompt-only `strict: false` + constrained tool arguments + X2 DRY/XTC/Mirostat v2 +
 *      `>64` penalty window + sparse top-k fast path + opt-in `TRIPI_SPEC_VERIFY_EX=1`
 *      tentative-snapshot speculative verification (parity with plain + grammar + logprobs).
 *   6. P3 `--template jinja` through real `tripi_prompt` + real GGUF `tokenizer.chat_template`,
 *      E2 v2 prefix-cache digest sensitivity, missing/unsupported template rejection,
 *      deprecated `--jinja` notice, and explicit multimodal splicing checks.
 *   7. H3 fallback & grammar mask metrics recording through real `tripi_metrics.c`
 *      (Prometheus `tripi_spec_bypass_total`, OTLP span attributes, and TSan-safe summary).
 */
#define _GNU_SOURCE

#include "tripi_engine_abi.h"
#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_gen_compat.h"
#include "tripi_gguf.h"
#include "tripi_grammar.h"
#include "tripi_head_select.h"
#include "tripi_jinja.h"
#include "tripi_json.h"
#include "tripi_metrics.h"
#include "tripi_placement.h"
#include "tripi_pld.h"
#include "tripi_prompt.h"
#include "tripi_registry.h"
#include "tripi_req_opts.h"
#include "tripi_sampler_ext.h"
#include "tripi_scheduler.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Minimal Portable Backend Stubs (REAL tokenizer/gguf/tools/prompt/jinja/
 * grammar/sampler/sampler_ext/generate/scheduler/metrics/gen_compat linked!)
 * ============================================================================ */

struct TriPiGemma4Runner { int dummy; };
struct TriPiPixelModel   { int dummy; };
struct TriPiPixelState   { int dummy; };
struct TriPiFlung        { int dummy; };
struct TriPiDrafter      { int dummy; };
struct TriPiZayaHeads    { int dummy; };
struct TriPiRuntime {
    int         spawned_threads;
    _Atomic int active_threads;
};
struct TriPiV4Moe  { int dummy; };
struct TriPiNpuMoe { int dummy; };

static _Atomic int g_gc_cur_active_thr      = 1;
static _Atomic int g_gc_obs_zaya_pf_thr     = 0;
static _Atomic int g_gc_obs_zaya_ver_thr    = 0;
static _Atomic int g_gc_obs_zaya_ver_calls  = 0;
static _Atomic int g_gc_obs_zaya_head_thr   = 0;
static _Atomic int g_gc_obs_zaya_head_calls = 0;

void tripi_v4_fwht_rows_f32(TriPiRuntime *rt, float *x, int n_rows, int K, int block_size, const float *signs_opt) {
    (void)rt; (void)x; (void)n_rows; (void)K; (void)block_size; (void)signs_opt;
}
void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids,
                               int n_rows, int K, float *out_f32) {
    (void)rt; (void)src; (void)type; (void)row_ids; (void)n_rows; (void)K;
    if (out_f32 && n_rows > 0 && K > 0) {
        memset(out_f32, 0, (size_t)n_rows * (size_t)K * sizeof(float));
    }
}

uint32_t tripi_v4_abi_version(void) { return TRIPI_V4_ABI_VERSION; }
int  tripi_runtime_create(const TriPiRuntimeConfig *cfg, TriPiRuntime **out) { (void)cfg; if (out) *out = NULL; return 0; }
void tripi_runtime_destroy(TriPiRuntime *rt) { (void)rt; }
int  tripi_runtime_get_spawned_threads(const TriPiRuntime *rt) { return rt ? rt->spawned_threads : 1; }
int  tripi_runtime_get_active_threads(const TriPiRuntime *rt) {
    return rt ? atomic_load(&rt->active_threads) : atomic_load(&g_gc_cur_active_thr);
}
int  tripi_runtime_set_active_threads(TriPiRuntime *rt, int n) {
    int sp = rt ? rt->spawned_threads : 1;
    int clamped = (n > 0) ? n : 1;
    if (sp > 0 && clamped > sp) clamped = sp;
    if (rt) atomic_store(&rt->active_threads, clamped);
    atomic_store(&g_gc_cur_active_thr, clamped);
    return clamped;
}
void tripi_runtime_pin_caller(TriPiRuntime *rt) { (void)rt; }
void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) { (void)rt; }
void tripi_v4_dense_destroy(TriPiV4Dense *d) { (void)d; }
void tripi_v4_dense_reset_kv(TriPiV4Dense *d) { (void)d; }
int  tripi_v4_dense_set_lora(TriPiV4Dense *d, const TriPiLoraSpec *s) { (void)d; (void)s; return 0; }
int  tripi_v4_dense_set_lora_scale(TriPiV4Dense *d, float s) { (void)d; (void)s; return 0; }
int32_t tripi_v4_dense_prefill(TriPiV4Dense *d, const int32_t *i, int n, int p, float *h, int dh) { (void)d;(void)i;(void)n;(void)p;(void)h;(void)dh; return 1; }
int32_t tripi_v4_dense_prefill_embeds(TriPiV4Dense *d, const int32_t *i, const float *e, int n, int p, float *h, int dh) { (void)d;(void)i;(void)e;(void)n;(void)p;(void)h;(void)dh; return 1; }
int32_t tripi_v4_dense_step(TriPiV4Dense *d, int32_t t, int p, float *h, int r0, int r1, float *ov) { (void)d;(void)t;(void)p;(void)h;(void)r0;(void)r1;(void)ov; return 1; }
void tripi_v4_dense_logits(TriPiV4Dense *d, const float *h, float *o) { (void)d;(void)h;(void)o; }
void tripi_v4_moe_destroy(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_mtp_free(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_reset_kv(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_mtp_reset_kv(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_clear_error(TriPiV4Moe *m) { (void)m; }
int  tripi_v4_moe_get_last_error(const TriPiV4Moe *m) { (void)m; return 0; }
int  tripi_v4_moe_set_lora(TriPiV4Moe *m, const TriPiLoraSpec *s) { (void)m;(void)s; return 0; }
int  tripi_v4_moe_set_lora_scale(TriPiV4Moe *m, float s) { (void)m;(void)s; return 0; }
void tripi_v4_moe_set_aux_layers(TriPiV4Moe *m, const int32_t *l, int n) { (void)m;(void)l;(void)n; }
int  tripi_v4_moe_set_solospec_lora(TriPiV4Moe *m, int nl, int rk, int wk, float sc, int fm, const uint8_t *const *a, const uint8_t *const *b) { (void)m;(void)nl;(void)rk;(void)wk;(void)sc;(void)fm;(void)a;(void)b; return 0; }
int32_t tripi_v4_moe_prefill(TriPiV4Moe *m, const int32_t *i, int n, int p, float *h, int d) {
    (void)m; (void)i; (void)n; (void)p; (void)h; (void)d;
    atomic_store(&g_gc_obs_zaya_pf_thr, atomic_load(&g_gc_cur_active_thr));
    return (int32_t)'a';
}
int32_t tripi_v4_moe_prefill_embeds(TriPiV4Moe *m, const int32_t *i, const float *e, int n, int p, float *h, int d) { (void)m;(void)i;(void)e;(void)n;(void)p;(void)h;(void)d; return 1; }
int  tripi_v4_moe_prefill_all_h(TriPiV4Moe *m, const int32_t *i, int n, int p, float *o) { (void)m;(void)i;(void)n;(void)p;(void)o; return 0; }
void tripi_v4_moe_body_step(TriPiV4Moe *m, int32_t t, int p, float *x, float *h) { (void)m;(void)t;(void)p;(void)x;(void)h; }
int32_t tripi_v4_moe_step(TriPiV4Moe *m, int32_t t, int p, float *h, int r0, int r1, float *ov) { (void)m;(void)t;(void)p;(void)h;(void)r0;(void)r1;(void)ov; return 1; }
void tripi_v4_moe_logits(TriPiV4Moe *m, const float *h, float *o) { (void)m;(void)h;(void)o; }
int  tripi_v4_moe_slot_save(TriPiV4Moe *m, int s, int n) { (void)m;(void)s;(void)n; return -1; }
int  tripi_v4_moe_slot_reset(TriPiV4Moe *m, int s) { (void)m;(void)s; return -1; }
int  tripi_v4_moe_slot_copy(TriPiV4Moe *m, int d, int s) { (void)m;(void)d;(void)s; return -1; }
void tripi_v4_moe_slot_free_all(TriPiV4Moe *m) { (void)m; }
int  tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *s) { (void)m;(void)B;(void)s; return -1; }
int  tripi_v4_moe_batch_commit(TriPiV4Moe *m, int B, const int32_t *s, const int32_t *p, const int32_t *a, const int32_t *mv) { (void)m;(void)B;(void)s;(void)p;(void)a;(void)mv; return -1; }
int  tripi_v4_moe_batch_forward(TriPiV4Moe *m, int B, const int32_t *s, const int32_t *p, const int32_t *l, const int32_t *f, int iv, int32_t *oa, float *oh) { (void)m;(void)B;(void)s;(void)p;(void)l;(void)f;(void)iv;(void)oa;(void)oh; return -1; }
void tripi_v4_moe_head_batch_argmax(TriPiV4Moe *m, const float *h, int mt, int32_t *o) { (void)m;(void)h;(void)mt;(void)o; }
void tripi_v4_moe_snapshot_state(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_restore_state(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_set_next_verify_keep_rows(TriPiV4Moe *m, int k) { (void)m;(void)k; }
void tripi_v4_moe_verify_batch(TriPiV4Moe *m, const int32_t *t, int mt, int p, int32_t *o, float *h) { (void)m;(void)t;(void)mt;(void)p;(void)o;(void)h; }
void tripi_v4_moe_commit_spec_state(TriPiV4Moe *m, const int32_t *t, int p, int a, int mv) { (void)m;(void)t;(void)p;(void)a;(void)mv; }
void tripi_v4_moe_head_slice(TriPiV4Moe *m, const float *h, int r0, int r1, float *ov, int32_t *oi) { (void)m;(void)h;(void)r0;(void)r1;(void)ov;(void)oi; }
void tripi_v4_moe_head_batch_slice(TriPiV4Moe *m, const float *h, int mt, int r0, int r1, float *ov, int32_t *oi) {
    (void)m; (void)h; (void)r0; (void)r1;
    atomic_store(&g_gc_obs_zaya_head_thr, atomic_load(&g_gc_cur_active_thr));
    atomic_fetch_add(&g_gc_obs_zaya_head_calls, 1);
    for (int i = 0; i < mt; i++) {
        if (ov) ov[i] = 1.0f;
        if (oi) oi[i] = (int32_t)'b';
    }
}
void tripi_v4_moe_prep_head_rows(TriPiV4Moe *m, const float *h, int mt, float *o) { (void)m;(void)h;(void)mt;(void)o; }
void tripi_v4_moe_get_last_x(TriPiV4Moe *m, int c, float *x, float *h) { (void)m;(void)c;(void)x;(void)h; }
void tripi_v4_moe_get_all_h_norm(TriPiV4Moe *m, int n, float *o) { (void)m;(void)n;(void)o; }
int  tripi_v4_moe_get_aux(const TriPiV4Moe *m, float *o, int n) { (void)m;(void)o;(void)n; return 0; }
void tripi_v4_moe_get_loopres_info(const TriPiV4Moe *m, TriPiV4LoopResInfo *o) { (void)m; if (o) memset(o, 0, sizeof(*o)); }
void tripi_v4_moe_get_prof(const TriPiV4Moe *m, TriPiV4MoeProf *o) { (void)m; if (o) memset(o, 0, sizeof(*o)); }
void tripi_v4_moe_mtp_append_kv(TriPiV4Moe *m, const int32_t *t, const float *h, int n, int p) { (void)m;(void)t;(void)h;(void)n;(void)p; }
int32_t tripi_v4_moe_mtp_step(TriPiV4Moe *m, const int32_t *t, const float *h, int n, int p, int dh, float *oh) { (void)m;(void)t;(void)h;(void)n;(void)p;(void)dh;(void)oh; return 1; }
void tripi_v4_moe_embed_batch(TriPiV4Moe *m, const int32_t *i, int n) { (void)m;(void)i;(void)n; }
void tripi_v4_moe_embed_override(TriPiV4Moe *m, const float *e, int n) { (void)m;(void)e;(void)n; }
int  tripi_v4_moe_cpu_layer_prep_npu_ex(TriPiV4Moe *m, int l, int c, int p, int se, int er, int sm, int sg, int sd, int zr, int fl, const int32_t *sl, int nl, float *vh, int32_t *vt, int32_t *vsg, int32_t *vsd, int32_t *ve, float *vw, int32_t *ti, float *tw, TriPiV4NpuPrepTelemetry *tel) { (void)m;(void)l;(void)c;(void)p;(void)se;(void)er;(void)sm;(void)sg;(void)sd;(void)zr;(void)fl;(void)sl;(void)nl;(void)vh;(void)vt;(void)vsg;(void)vsd;(void)ve;(void)vw;(void)ti;(void)tw;(void)tel; return 0; }
void tripi_v4_moe_run_cpu_exps_cur(TriPiV4Moe *m, int l, int c, const int32_t *ti, const float *tw, int lo, int hi) {
    (void)m; (void)l; (void)c; (void)ti; (void)tw; (void)lo; (void)hi;
    atomic_store(&g_gc_obs_zaya_ver_thr, atomic_load(&g_gc_cur_active_thr));
    atomic_fetch_add(&g_gc_obs_zaya_ver_calls, 1);
}
void tripi_v4_moe_merge_npu_delta_layer(TriPiV4Moe *m, int l, int c, const float *d) { (void)m;(void)l;(void)c;(void)d; }
void tripi_v4_moe_merge_npu_delta_folded(TriPiV4Moe *m, int c, int gf, const float *d) { (void)m;(void)c;(void)gf;(void)d; }
int  tripi_v4_moe_set_solospec_mask(TriPiV4Moe *m, int mode, int n, const uint8_t *b, const int32_t *p, const int32_t *k) { (void)m;(void)mode;(void)n;(void)b;(void)p;(void)k; return 0; }
void tripi_v4_moe_set_zaya_canvas(TriPiV4Moe *m, int c, int z, int f) { (void)m;(void)c;(void)z;(void)f; }
void tripi_v4_moe_zaya_commit_cca(TriPiV4Moe *m, int n) { (void)m;(void)n; }
size_t tripi_v4_moe_slot_serialized_size(const TriPiV4Moe *m, int s) { (void)m;(void)s; return 0; }
int  tripi_v4_moe_slot_serialize(const TriPiV4Moe *m, int s, void *b, size_t c, size_t *o) { (void)m;(void)s;(void)b;(void)c;(void)o; return -1; }
int  tripi_v4_moe_slot_deserialize(TriPiV4Moe *m, int s, const void *b, size_t l, int *on) { (void)m;(void)s;(void)b;(void)l;(void)on; return -1; }
void tripi_v4_moe_set_gpu_shexp(TriPiV4Moe *m, TriPiV4GpuShexpSubmitFn sf, TriPiV4GpuShexpWaitAddFn wf, int a, int b) { (void)m;(void)sf;(void)wf;(void)a;(void)b; }
void tripi_v4_q4_destroy(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_reset_kv(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_mtp_reset(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_clear_error(TriPiV4Q4 *q) { (void)q; }
int  tripi_v4_q4_get_last_error(const TriPiV4Q4 *q) { (void)q; return 0; }
int  tripi_v4_q4_set_lora(TriPiV4Q4 *q, const TriPiLoraSpec *s) { (void)q;(void)s; return 0; }
int  tripi_v4_q4_set_lora_scale(TriPiV4Q4 *q, float s) { (void)q;(void)s; return 0; }
void tripi_v4_q4_set_aux_layers(TriPiV4Q4 *q, const int32_t *l, int n) { (void)q;(void)l;(void)n; }
int32_t tripi_v4_q4_prefill(TriPiV4Q4 *q, const int32_t *i, int n, int p, float *h, int dh) { (void)q;(void)i;(void)n;(void)p;(void)h;(void)dh; return 1; }
int32_t tripi_v4_q4_prefill_embeds(TriPiV4Q4 *q, const int32_t *i, const float *e, int n, int p, float *h, int dh) { (void)q;(void)i;(void)e;(void)n;(void)p;(void)h;(void)dh; return 1; }
void tripi_v4_q4_body_step(TriPiV4Q4 *q, int32_t t, int p, float *h, float *hn) { (void)q;(void)t;(void)p;(void)h;(void)hn; }
int32_t tripi_v4_q4_step(TriPiV4Q4 *q, int32_t t, int p, float *h, int r0, int r1, float *ov) { (void)q;(void)t;(void)p;(void)h;(void)r0;(void)r1;(void)ov; return 1; }
void tripi_v4_q4_logits(TriPiV4Q4 *q, const float *h, float *o) { (void)q;(void)h;(void)o; }
void tripi_v4_q4_head_slice(TriPiV4Q4 *q, const float *h, int r0, int r1, float *ov, int32_t *oi) { (void)q;(void)h;(void)r0;(void)r1;(void)ov;(void)oi; }
void tripi_v4_q4_head_batch_slice(TriPiV4Q4 *q, const float *h, int m, int r0, int r1, float *ov, int32_t *oi) { (void)q;(void)h;(void)m;(void)r0;(void)r1;(void)ov;(void)oi; }
void tripi_v4_q4_head_batch_argmax(TriPiV4Q4 *q, const float *h, int m, int32_t *o) { (void)q;(void)h;(void)m;(void)o; }
int  tripi_v4_q4_slot_save(TriPiV4Q4 *q, int s, int n, const float *hn) { (void)q;(void)s;(void)n;(void)hn; return -1; }
int  tripi_v4_q4_slot_reset(TriPiV4Q4 *q, int s) { (void)q;(void)s; return -1; }
int  tripi_v4_q4_slot_copy(TriPiV4Q4 *q, int d, int s) { (void)q;(void)d;(void)s; return -1; }
void tripi_v4_q4_slot_free_all(TriPiV4Q4 *q) { (void)q; }
int  tripi_v4_q4_batch_snapshot(TriPiV4Q4 *q, int B, const int32_t *s) { (void)q;(void)B;(void)s; return -1; }
int  tripi_v4_q4_batch_commit(TriPiV4Q4 *q, int B, const int32_t *s, const int32_t *p, const int32_t *a, const int32_t *m) { (void)q;(void)B;(void)s;(void)p;(void)a;(void)m; return -1; }
int  tripi_v4_q4_batch_forward(TriPiV4Q4 *q, int B, const int32_t *s, const int32_t *p, const int32_t *l, const int32_t *f, int iv, int32_t *oa, float *oh, float *ohn) { (void)q;(void)B;(void)s;(void)p;(void)l;(void)f;(void)iv;(void)oa;(void)oh;(void)ohn; return -1; }
void tripi_v4_q4_snapshot_state(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_restore_state(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_set_next_verify_keep_rows(TriPiV4Q4 *q, int k) { (void)q;(void)k; }
void tripi_v4_q4_verify_batch(TriPiV4Q4 *q, const int32_t *t, int m, int p, int32_t *g, float *h) { (void)q;(void)t;(void)m;(void)p;(void)g;(void)h; }
void tripi_v4_q4_commit_spec_state(TriPiV4Q4 *q, const int32_t *t, int p, int a, int m) { (void)q;(void)t;(void)p;(void)a;(void)m; }
int  tripi_v4_q4_get_aux(const TriPiV4Q4 *q, float *o, int n) { (void)q;(void)o;(void)n; return 0; }
void tripi_v4_q4_get_h_nextn(const TriPiV4Q4 *q, int i, float *o) { (void)q;(void)i;(void)o; }
void tripi_v4_q4_mtp_feed_batch(TriPiV4Q4 *q, const int32_t *t, const float *h, int n, int p) { (void)q;(void)t;(void)h;(void)n;(void)p; }
int32_t tripi_v4_q4_mtp_step(TriPiV4Q4 *q, int32_t t, int p, const float *hi, float *hn, float *hm, int d, int r1, float *ov) { (void)q;(void)t;(void)p;(void)hi;(void)hn;(void)hm;(void)d;(void)r1;(void)ov; return 1; }
int32_t tripi_v4_q4_mtp_step_ex(TriPiV4Q4 *q, int32_t t, int p, const float *hi, float *hn, float *hm, int d, int r1, float *ov, float *om) { (void)q;(void)t;(void)p;(void)hi;(void)hn;(void)hm;(void)d;(void)r1;(void)ov;(void)om; return 1; }
void tripi_v4_q4_embed_batch(TriPiV4Q4 *q, const int32_t *i, int n, int p) { (void)q;(void)i;(void)n;(void)p; }
void tripi_v4_q4_embed_override(TriPiV4Q4 *q, const int32_t *i, const float *e, int n, int p) { (void)q;(void)i;(void)e;(void)n;(void)p; }
int  tripi_v4_q4_cpu_layer_prep_npu_ex(TriPiV4Q4 *q, int l, int c, int p, int se, int er, int sm, int sg, int sd, int zr, const int32_t *sl, int nl, float *vh, int32_t *vt, int32_t *vsg, int32_t *vsd, int32_t *ve, float *vw, int32_t *ti, float *tw, TriPiV4NpuPrepTelemetry *tel) { (void)q;(void)l;(void)c;(void)p;(void)se;(void)er;(void)sm;(void)sg;(void)sd;(void)zr;(void)sl;(void)nl;(void)vh;(void)vt;(void)vsg;(void)vsd;(void)ve;(void)vw;(void)ti;(void)tw;(void)tel; return 0; }
void tripi_v4_q4_run_cpu_exps_cur(TriPiV4Q4 *q, int l, int c, const int32_t *ti, const float *tw, int lo, int hi) { (void)q;(void)l;(void)c;(void)ti;(void)tw;(void)lo;(void)hi; }
void tripi_v4_q4_merge_npu_delta(TriPiV4Q4 *q, int c, const float *d) { (void)q;(void)c;(void)d; }
void tripi_v4_q4_finish_chunk_head(TriPiV4Q4 *q, int c, float *h, float *hn) { (void)q;(void)c;(void)h;(void)hn; }
size_t tripi_v4_q4_slot_serialized_size(const TriPiV4Q4 *q, int s) { (void)q;(void)s; return 0; }
int  tripi_v4_q4_slot_serialize(const TriPiV4Q4 *q, int s, void *b, size_t c, size_t *o) { (void)q;(void)s;(void)b;(void)c;(void)o; return -1; }
int  tripi_v4_q4_slot_deserialize(TriPiV4Q4 *q, int s, const void *b, size_t l, int *on) { (void)q;(void)s;(void)b;(void)l;(void)on; return -1; }
int  tripi_v4_q4_slot_load(TriPiV4Q4 *q, int s, int *on, float *hn) { (void)q;(void)s;(void)on;(void)hn; return -1; }
int  tripi_v4_q4_slot_get_pos(const TriPiV4Q4 *q, int s) { (void)q;(void)s; return -1; }
size_t tripi_v4_q4_slot_mhsp_size(const TriPiV4Q4 *q, int s) { (void)q;(void)s; return 0; }
int  tripi_v4_q4_slot_mhsp_serialize(const TriPiV4Q4 *q, int s, const uint8_t *mfp, const uint8_t *tfp, const uint8_t *afp, const uint8_t *psha, void *b, size_t c, size_t *o) { (void)q;(void)s;(void)mfp;(void)tfp;(void)afp;(void)psha;(void)b;(void)c;(void)o; return -1; }
int  tripi_v4_q4_slot_mhsp_restore(TriPiV4Q4 *q, int s, const void *p, size_t l, const uint8_t *mfp, const uint8_t *tfp, uint8_t *op, int *on) { (void)q;(void)s;(void)p;(void)l;(void)mfp;(void)tfp;(void)op;(void)on; return -1; }
int  tripi_v4_q4_slot_mhsp_restore_qsa_only(TriPiV4Q4 *q, int s, const void *p, size_t l, const uint8_t *mfp, const uint8_t *tfp, uint8_t *op, int *on) { (void)q;(void)s;(void)p;(void)l;(void)mfp;(void)tfp;(void)op;(void)on; return -1; }
int  tripi_v4_q4_mhsp_validate(const TriPiV4Q4 *q, const void *p, size_t l, const uint8_t *mfp, const uint8_t *tfp, const uint8_t *afp, char *e, size_t ec) { (void)q;(void)p;(void)l;(void)mfp;(void)tfp;(void)afp; if (e && ec) e[0] = '\0'; return -1; }
void tripi_v4_q4_set_gpu_shexp(TriPiV4Q4 *q, TriPiV4GpuShexpSubmitFn sf, TriPiV4GpuShexpWaitAddFn wf, int a, int b) { (void)q;(void)sf;(void)wf;(void)a;(void)b; }
void tripi_v4_gptoss_destroy(TriPiV4GptOss *go) { (void)go; }
void tripi_v4_gptoss_reset_kv(TriPiV4GptOss *go) { (void)go; }
void tripi_v4_gptoss_clear_error(TriPiV4GptOss *go) { (void)go; }
int  tripi_v4_gptoss_get_last_error(const TriPiV4GptOss *go) { (void)go; return 0; }
int  tripi_v4_gptoss_set_lora(TriPiV4GptOss *go, const TriPiLoraSpec *s) { (void)go;(void)s; return 0; }
int  tripi_v4_gptoss_set_lora_scale(TriPiV4GptOss *go, float s) { (void)go;(void)s; return 0; }
int32_t tripi_v4_gptoss_prefill(TriPiV4GptOss *go, const int32_t *i, int n, int p, float *h, int dh) { (void)go;(void)i;(void)n;(void)p;(void)h;(void)dh; return 1; }
int32_t tripi_v4_gptoss_step(TriPiV4GptOss *go, int32_t t, int p, float *h, int r0, int r1, float *ov) { (void)go;(void)t;(void)p;(void)h;(void)r0;(void)r1;(void)ov; return 1; }
void tripi_v4_gptoss_logits(TriPiV4GptOss *go, const float *h, float *o) { (void)go;(void)h;(void)o; }
void tripi_v4_gptoss_verify_batch(TriPiV4GptOss *go, const int32_t *t, int m, int p, int32_t *g, float *h) { (void)go;(void)t;(void)m;(void)p;(void)g;(void)h; }
int  tripi_v4_gptoss_get_eagle3_feats(const TriPiV4GptOss *go, int r, float *f) { (void)go;(void)r;(void)f; return 0; }
void tripi_v4_eagle3_destroy(TriPiV4Eagle3 *e) { (void)e; }
void tripi_v4_eagle3_reset_kv(TriPiV4Eagle3 *e) { (void)e; }
void tripi_v4_eagle3_encode(TriPiV4Eagle3 *e, const float *f, int n, float *g) { (void)e;(void)f;(void)n;(void)g; }
void tripi_v4_eagle3_feed_batch(TriPiV4Eagle3 *e, const int32_t *t, const float *g, int n, int p) { (void)e;(void)t;(void)g;(void)n;(void)p; }
int32_t tripi_v4_eagle3_step(TriPiV4Eagle3 *e, int32_t t, int p, const float *g, float *hn, int d, int r1, float *ov) { (void)e;(void)t;(void)p;(void)g;(void)hn;(void)d;(void)r1;(void)ov; return 1; }
TriPiGemma4Runner *tripi_gemma4_open(const char *d, const TriPiGguf *g, const char *s, bool a, char *e, size_t c) { (void)d;(void)g;(void)s;(void)a;(void)e;(void)c; return NULL; }
void tripi_gemma4_close(TriPiGemma4Runner *r) { free(r); }
void tripi_gemma4_set_spec_prefill_profile(TriPiGemma4Runner *r, struct TriPiSpecPrefillProfile *p) { (void)r;(void)p; }
void tripi_gemma4_info(const TriPiGemma4Runner *r, TriPiGemma4Info *o) { (void)r; if (o) memset(o, 0, sizeof(*o)); }
void tripi_gemma4_stats(const TriPiGemma4Runner *r, TriPiGemma4Stats *o) { (void)r; if (o) memset(o, 0, sizeof(*o)); }
void tripi_gemma4_reset(TriPiGemma4Runner *r) { (void)r; }
int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r) { (void)r; return 0; }
int32_t tripi_gemma4_phys_offset(const TriPiGemma4Runner *r) { (void)r; return 0; }
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r) { (void)r; return 0; }
int  tripi_gemma4_is_quarantined(const TriPiGemma4Runner *r) { (void)r; return 0; }
int  tripi_gemma4_last_error(const TriPiGemma4Runner *r) { (void)r; return 0; }
bool tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r) { (void)r; return false; }
bool tripi_gemma4_has_kv_min_pos(const TriPiGemma4Runner *r) { (void)r; return false; }
bool tripi_gemma4_has_attn_sculpt(const TriPiGemma4Runner *r) { (void)r; return false; }
int  tripi_gemma4_set_attn_sculpt(TriPiGemma4Runner *r, int32_t s, const float *b, int32_t n) { (void)r;(void)s;(void)b;(void)n; return -1; }
int  tripi_gemma4_update_doc_bias(TriPiGemma4Runner *r, const float *b, int32_t n) { (void)r;(void)b;(void)n; return -1; }
void tripi_gemma4_clear_attn_sculpt(TriPiGemma4Runner *r) { (void)r; }
void tripi_gemma4_slot_detach_active(TriPiGemma4Runner *r) { (void)r; }
void tripi_gemma4_commit_pos(TriPiGemma4Runner *r, int n) { (void)r;(void)n; }
int  tripi_gemma4_prefill(TriPiGemma4Runner *r, const int32_t *i, int n, bool d, bool ra, int ta, float *oa, int *oar, float *ol, int32_t *ot) { (void)r;(void)i;(void)n;(void)d;(void)ra;(void)ta;(void)oa;(void)oar;(void)ol;(void)ot; return -1; }
int  tripi_gemma4_prefill_embeds(TriPiGemma4Runner *r, const float *em, const int32_t *i, int n, bool d, bool ra, int ta, float *oa, int *oar, float *ol, int32_t *ot) { (void)r;(void)em;(void)i;(void)n;(void)d;(void)ra;(void)ta;(void)oa;(void)oar;(void)ol;(void)ot; return -1; }
int  tripi_gemma4_prefill_topk(TriPiGemma4Runner *r, const float *em, const int32_t *i, int n, TriPiG4Topk *tk) { (void)r;(void)em;(void)i;(void)n;(void)tk; return -1; }
int  tripi_gemma4_step(TriPiGemma4Runner *r, int32_t t, bool ca, float *oa, float *ol, int32_t *ot) { (void)r;(void)t;(void)ca;(void)oa;(void)ol;(void)ot; return -1; }
int  tripi_gemma4_step_topk(TriPiGemma4Runner *r, int32_t t, TriPiG4Topk *tk) { (void)r;(void)t;(void)tk; return -1; }
int  tripi_gemma4_head_last_topk(TriPiGemma4Runner *r, TriPiG4Topk *tk) { (void)r;(void)tk; return -1; }
int  tripi_gemma4_step_penalized(TriPiGemma4Runner *r, int32_t t, bool ca, float *oa, float rp, const int32_t *rec, int nr, int32_t *ot) { (void)r;(void)t;(void)ca;(void)oa;(void)rp;(void)rec;(void)nr;(void)ot; return -1; }
int  tripi_gemma4_verify_batch(TriPiGemma4Runner *r, const int32_t *t, int m, int32_t *oi, float *oa, float *ol) { (void)r;(void)t;(void)m;(void)oi;(void)oa;(void)ol; return -1; }
int  tripi_gemma4_verify_batch_penalized(TriPiGemma4Runner *r, const int32_t *t, int m, float rp, const int32_t *rec, int nr, int32_t *oi, float *oa) { (void)r;(void)t;(void)m;(void)rp;(void)rec;(void)nr;(void)oi;(void)oa; return -1; }
int  tripi_gemma4_slot_reset(TriPiGemma4Runner *r, int s) { (void)r;(void)s; return -1; }
int  tripi_gemma4_slot_copy(TriPiGemma4Runner *r, int d, int s) { (void)r;(void)d;(void)s; return -1; }
int  tripi_gemma4_slot_save_live(TriPiGemma4Runner *r, int s) { (void)r;(void)s; return -1; }
int  tripi_gemma4_slot_load_live(TriPiGemma4Runner *r, int s) { (void)r;(void)s; return -1; }
int  tripi_gemma4_inject_mkkv_v2(TriPiGemma4Runner *r, const uint8_t *b, size_t l, int32_t p, TriPiMkkvInjectStats *st, char *e, size_t ec) { (void)r;(void)b;(void)l;(void)p;(void)st;(void)e;(void)ec; return -1; }
int  tripi_gemma4_logits_row(TriPiGemma4Runner *r, const float *h, float *o) { (void)r;(void)h;(void)o; return -1; }
int  tripi_gemma4_head_batch_argmax(TriPiGemma4Runner *r, const float *h, int m, int32_t *o) { (void)r;(void)h;(void)m;(void)o; return -1; }
int  tripi_gemma4_head_batch_topk(TriPiGemma4Runner *r, const float *h, int m, TriPiG4Topk *reqs) { (void)r;(void)h;(void)m;(void)reqs; return -1; }
int  tripi_gemma4_batch_forward(TriPiGemma4Runner *r, int B, const int *s, const int *p, const int *l, const int32_t *f, int iv, int32_t *oa, float *oh) { (void)r;(void)B;(void)s;(void)p;(void)l;(void)f;(void)iv;(void)oa;(void)oh; return -1; }
void tripi_pixel_config_default(TriPiPixelConfig *c) { if (c) memset(c, 0, sizeof(*c)); }
void tripi_pixel_gen_params_default(TriPiPixelGenParams *p) { if (p) memset(p, 0, sizeof(*p)); }
bool tripi_pixel_is_model_path(const char *p) { (void)p; return false; }
TriPiPixelModel *tripi_pixel_open(const char *p, const TriPiPixelConfig *c, char *e, size_t ec) { (void)p;(void)c;(void)e;(void)ec; return NULL; }
void tripi_pixel_destroy(TriPiPixelModel *m) { free(m); }
void tripi_pixel_get_info(const TriPiPixelModel *m, TriPiPixelInfo *o) { (void)m; if (o) memset(o, 0, sizeof(*o)); }
TriPiPixelState *tripi_pixel_state_create(const TriPiPixelModel *m) { (void)m; return NULL; }
void tripi_pixel_state_reset(TriPiPixelState *st) { (void)st; }
void tripi_pixel_state_destroy(TriPiPixelState *st) { free(st); }
int  tripi_pixel_state_len(const TriPiPixelState *st) { (void)st; return 0; }
int  tripi_pixel_state_utf8_state(const TriPiPixelState *st) { (void)st; return 0; }
int  tripi_pixel_utf8_next_state(int s, int c) { (void)s;(void)c; return -1; }
int  tripi_pixel_utf8_state_after_bytes(int s, const uint8_t *b, size_t n) { (void)s;(void)b;(void)n; return 0; }
int  tripi_pixel_prefill(TriPiPixelModel *m, TriPiPixelState *st, const uint8_t *p, size_t pl) { (void)m;(void)st;(void)p;(void)pl; return -1; }
int  tripi_pixel_logits(TriPiPixelModel *m, TriPiPixelState *st, float o[257]) { (void)m;(void)st;(void)o; return -1; }
void tripi_pixel_apply_utf8_mask_257(float l[257], int s) { (void)l;(void)s; }
int  tripi_pixel_extract_logits_257(TriPiPixelModel *m, TriPiPixelState *st, bool a, float o[257], int *os) { (void)m;(void)st;(void)a;(void)o;(void)os; return -1; }
int  tripi_pixel_accept_byte(TriPiPixelModel *m, TriPiPixelState *st, uint8_t b) { (void)m;(void)st;(void)b; return -1; }
int  tripi_pixel_advance_byte_257(TriPiPixelModel *m, TriPiPixelState *st, uint8_t b, int *ol, int *os) { (void)m;(void)st;(void)b;(void)ol;(void)os; return -1; }
int  tripi_pixel_state_query_257(const TriPiPixelState *st, int *ol, int *os) { (void)st;(void)ol;(void)os; return -1; }
int  tripi_pixel_generate(TriPiPixelModel *m, TriPiPixelState *st, const uint8_t *p, size_t pl, const TriPiPixelGenParams *gp, uint8_t *ob, size_t oc, TriPiPixelByteCb cb, void *u, TriPiPixelStats *os) { (void)m;(void)st;(void)p;(void)pl;(void)gp;(void)ob;(void)oc;(void)cb;(void)u;(void)os; return -1; }
int  tripi_pixel_step_batch(TriPiPixelModel *m, TriPiPixelState **st, const TriPiPixelGenParams *gp, int nb, int *oc) { (void)m;(void)st;(void)gp;(void)nb;(void)oc; return -1; }
void tripi_flung_gen_params_default(TriPiFlungGenParams *p) { if (p) memset(p, 0, sizeof(*p)); }
void tripi_flung_config_default(TriPiFlungConfig *c) { if (c) memset(c, 0, sizeof(*c)); }
TriPiFlung *tripi_flung_open_gguf(const TriPiGguf *g, const TriPiFlungConfig *c, char *e, size_t ec) { (void)g;(void)c;(void)e;(void)ec; return NULL; }
void tripi_flung_destroy(TriPiFlung *f) { free(f); }
void tripi_flung_reset_kv(TriPiFlung *f) { (void)f; }
void tripi_flung_info(const TriPiFlung *f, TriPiFlungInfo *o) { (void)f; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_flung_generate(TriPiFlung *f, const int32_t *pids, int plen, const TriPiFlungGenParams *p, TriPiFlungTokenCb cb, TriPiFlungBlockCb bcb, void *u, int32_t *ot, int mot, int *ont, TriPiFlungStats *st) { (void)f;(void)pids;(void)plen;(void)p;(void)cb;(void)bcb;(void)u;(void)ot;(void)mot;(void)ont;(void)st; return -1; }
int  tripi_flung_set_lora(TriPiFlung *f, const TriPiLoraSpec *s) { (void)f;(void)s; return -1; }
int  tripi_flung_set_lora_scale(TriPiFlung *f, float s) { (void)f;(void)s; return -1; }
int  tripi_flung_attach_npu_dir(TriPiFlung *f, const char *d, char *e, size_t ec) { (void)f;(void)d;(void)e;(void)ec; return -1; }
void tripi_flung_detach_npu(TriPiFlung *f) { (void)f; }
int  tripi_flung_attach_gpu_head(TriPiFlung *f, const TriPiFlungGpuHeadHooks *h) { (void)f;(void)h; return -1; }
void tripi_flung_detach_gpu_head(TriPiFlung *f) { (void)f; }
void tripi_drafter_info(const TriPiDrafter *d, TriPiDrafterInfo *o) { (void)d; if (o) memset(o, 0, sizeof(*o)); }
void tripi_drafter_reset(TriPiDrafter *d) { (void)d; }
void tripi_drafter_close(TriPiDrafter *d) { free(d); }
int  tripi_drafter_max_draft(const TriPiDrafter *d) { (void)d; return 0; }
int  tripi_drafter_step_linear(TriPiDrafter *d, const float *a, int na, int cp, int32_t cur, int pp, int nd, int sfa, int32_t *od) { (void)d;(void)a;(void)na;(void)cp;(void)cur;(void)pp;(void)nd;(void)sfa;(void)od; return 0; }
int  tripi_drafter_step_linear_timed(TriPiDrafter *d, const float *a, int na, int cp, int32_t cur, int pp, int nd, int sfa, int32_t *od, double *t1, double *t2, double *t3, double *t4) { (void)d;(void)a;(void)na;(void)cp;(void)cur;(void)pp;(void)nd;(void)sfa;(void)od;(void)t1;(void)t2;(void)t3;(void)t4; return 0; }
const float *tripi_drafter_last_probs(const TriPiDrafter *d) { (void)d; return NULL; }
void tripi_zaya_heads_close(TriPiZayaHeads *z) { free(z); }
void tripi_zaya_heads_draft(TriPiZayaHeads *z, const float *h, int nd, int32_t t, float tp, float th, uint64_t *r, int32_t *od, float *op, double *tm, double *os) {
    (void)z; (void)h; (void)t; (void)tp; (void)th; (void)r;
    for (int i = 0; i < nd; i++) {
        if (od) od[i] = (int32_t)'b';
        if (op) op[i] = 0.9f;
    }
    if (tm) *tm = 0.0;
    if (os) *os = 0.0;
}
TriPiDrafter *tripi_drafter_open(const char *p, const TriPiGguf *g, const TriPiTokenizer *t, const char *s, int tm, int bf, int hf, int hv, char *eb, size_t ec) { (void)p;(void)g;(void)t;(void)s;(void)tm;(void)bf;(void)hf;(void)hv;(void)eb;(void)ec; return NULL; }
TriPiSoloSpecAdapter *tripi_solospec_open(const char *d, int nl, int H, int wk, int nk, int nv, int dv, char *eb, size_t ec) { (void)d;(void)nl;(void)H;(void)wk;(void)nk;(void)nv;(void)dv;(void)eb;(void)ec; return NULL; }
TriPiZayaHeads *tripi_zaya_heads_open(const char *p, const TriPiTokenizer *t, int tv, int H, int hf, int hv, char *eb, size_t ec) { (void)p;(void)t;(void)tv;(void)H;(void)hf;(void)hv;(void)eb;(void)ec; return NULL; }
void tripi_solospec_close(TriPiSoloSpecAdapter *s) { (void)s; }
TriPiLoraAdapter *tripi_lora_open_stack(const TriPiLoraLoadItem *it, int ni, int nl, int H, int FF, char *eb, size_t ec) { (void)it;(void)ni;(void)nl;(void)H;(void)FF;(void)eb;(void)ec; return NULL; }
const TriPiLoraSpec *tripi_lora_spec(const TriPiLoraAdapter *a) { (void)a; return NULL; }
int  tripi_lora_num_pairs(const TriPiLoraAdapter *a) { (void)a; return 0; }
void tripi_lora_close(TriPiLoraAdapter *l) { (void)l; }
void tripi_pack_cache_close(TriPiPackCache *p) { (void)p; }
void tripi_stream_destroy(TriPiStreamStore *s) { (void)s; }
void tripi_stream_get_stats(const TriPiStreamStore *s, TriPiStreamStats *o) { (void)s; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_npu_validate_dir(const char *d, TriPiNpuBundleHeader *h, char *eb, size_t ec) { (void)d;(void)h;(void)eb;(void)ec; return -1; }
int  tripi_npu_dense_validate_dir(const char *d, TriPiDenseBundleHeader *h, char *eb, size_t ec) { (void)d;(void)h;(void)eb;(void)ec; return -1; }
void tripi_npu_moe_close(TriPiNpuMoe *n) { (void)n; }
void tripi_npu_moe_info(const TriPiNpuMoe *n, TriPiNpuMoeInfo *o) {
    if (!o) return;
    memset(o, 0, sizeof(*o));
    if (n) {
        o->nl      = 1;
        o->chunk_m = 32;
        o->split_e = 0;
        o->TOPK    = 2;
    }
}
void tripi_npu_moe_stats(const TriPiNpuMoe *n, TriPiNpuMoeStats *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_telemetry(const TriPiNpuMoe *n, TriPiNpuTelemetry *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_reset_stats(TriPiNpuMoe *n) { (void)n; }
int  tripi_npu_moe_is_quarantined(const TriPiNpuMoe *n) { return n ? 0 : 1; }
int  tripi_npu_moe_prefetch_async(TriPiNpuMoe *n, int l) { (void)n;(void)l; return -1; }
int  tripi_npu_moe_pick_bucket(const TriPiNpuMoe *n, int s) { (void)n;(void)s; return -1; }
int  tripi_npu_moe_submit_async(TriPiNpuMoe *n, int l, int b) { (void)n;(void)l;(void)b; return -1; }
double tripi_npu_moe_wait(TriPiNpuMoe *n) { (void)n; return -1.0; }
void tripi_dense27b_close(TriPiDense27BRunner *r) { (void)r; }
void tripi_dense27b_attach_v4(TriPiDense27BRunner *r, struct TriPiRuntime *rt, struct TriPiV4Moe *moe) { (void)r;(void)rt;(void)moe; }
void tripi_dense27b_stats(const TriPiDense27BRunner *r, TriPiDense27BStats *o) { (void)r; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_dense27b_is_quarantined(const TriPiDense27BRunner *r) { (void)r; return 1; }
bool tripi_dense27b_uses_cpu_m1(const TriPiDense27BRunner *r) { (void)r; return true; }
int  tripi_dense27b_pick_verify_geom(const TriPiDense27BRunner *r, int m) { (void)r;(void)m; return -1; }
int  tripi_dense27b_prefill(TriPiDense27BRunner *r, const int32_t *i, const float *e, int n, int p, float *x, float *h, float *ha, float *au, int na) { (void)r;(void)i;(void)e;(void)n;(void)p;(void)x;(void)h;(void)ha;(void)au;(void)na; return -1; }
int  tripi_dense27b_body_step(TriPiDense27BRunner *r, int32_t t, int p, float *x, float *h) { (void)r;(void)t;(void)p;(void)x;(void)h; return -1; }
int  tripi_dense27b_verify_body(TriPiDense27BRunner *r, const int32_t *t, int m, int p, float *h) { (void)r;(void)t;(void)m;(void)p;(void)h; return -1; }
int  tripi_dense27b_batch_forward(TriPiDense27BRunner *r, int B, const int *s, const int *p, const int *l, const int32_t *f, int iv, int ug, float *h, int32_t *oa) { (void)r;(void)B;(void)s;(void)p;(void)l;(void)f;(void)iv;(void)ug;(void)h;(void)oa; return -1; }
TriPiNemotronH *tripi_nh_open_gguf(const TriPiGguf *g, const TriPiNemotronHOpts *o, char *eb, size_t ec) { (void)g;(void)o;(void)eb;(void)ec; return NULL; }
const TriPiNemotronHConfig *tripi_nh_config(const TriPiNemotronH *m) { (void)m; return NULL; }
void tripi_nh_stats(const TriPiNemotronH *m, TriPiNemotronHStats *o) { (void)m; if (o) memset(o, 0, sizeof(*o)); }
const char *tripi_nh_output_tensor_name(const TriPiNemotronH *m) { (void)m; return "output.weight"; }
void tripi_nh_close(TriPiNemotronH *m) { (void)m; }
void tripi_nh_reset(TriPiNemotronH *m) { (void)m; }
int32_t tripi_nh_pos(const TriPiNemotronH *m) { (void)m; return 0; }
int  tripi_nh_prefill(TriPiNemotronH *m, const int32_t *i, int n, float *o, int32_t *ot) { (void)m;(void)i;(void)n;(void)o;(void)ot; return -1; }
int  tripi_nh_decode_step(TriPiNemotronH *m, int32_t t, float *o, int32_t *ot) { (void)m;(void)t;(void)o;(void)ot; return -1; }
const float *tripi_nh_last_hidden(const TriPiNemotronH *m) { (void)m; return NULL; }
int  tripi_nh_normalize_output(const TriPiNemotronH *m, const float *h, float *o) { (void)m;(void)h;(void)o; return -1; }
int  tripi_nh_head_slice(TriPiNemotronH *m, const float *h, int32_t r0, int32_t r1, float *ov, int32_t *oi) { (void)m;(void)h;(void)r0;(void)r1;(void)ov;(void)oi; return -1; }
int  tripi_nh_logits_from_hidden(TriPiNemotronH *m, const float *h, float *o) { (void)m;(void)h;(void)o; return -1; }
size_t tripi_nh_chsp_size(const TriPiNemotronH *m, size_t pc, size_t lp) { (void)m;(void)pc;(void)lp; return 0; }
int  tripi_nh_chsp_serialize(const TriPiNemotronH *m, const uint8_t mfp[32], const uint8_t tfp[32], const uint8_t afp[32], const uint8_t psha[32], const char *pc, const char *lp, uint8_t *ob, size_t oc, size_t *ol) { (void)m;(void)mfp;(void)tfp;(void)afp;(void)psha;(void)pc;(void)lp;(void)ob;(void)oc;(void)ol; return -1; }
int  tripi_nh_chsp_validate(const TriPiNemotronH *m, const uint8_t *b, size_t l, const uint8_t mfp[32], const uint8_t tfp[32], const uint8_t afp[32], char *e, size_t ec) { (void)m;(void)b;(void)l;(void)mfp;(void)tfp;(void)afp; if (e && ec) e[0] = '\0'; return -1; }
int  tripi_nh_chsp_restore(TriPiNemotronH *m, const uint8_t *b, size_t l, const uint8_t mfp[32], const uint8_t tfp[32], const uint8_t afp[32], char *e, size_t ec) { (void)m;(void)b;(void)l;(void)mfp;(void)tfp;(void)afp; if (e && ec) e[0] = '\0'; return -1; }
int  tripi_nh_chsp_restore_attn_only(TriPiNemotronH *m, const uint8_t *b, size_t l, const uint8_t mfp[32], const uint8_t tfp[32], const uint8_t afp[32], char *e, size_t ec) { (void)m;(void)b;(void)l;(void)mfp;(void)tfp;(void)afp; if (e && ec) e[0] = '\0'; return -1; }
int  tripi_eng_load_dense_gqa(TriPiEngine *e) { (void)e; return -1; }
int  tripi_eng_load_moe_family(TriPiEngine *e) { (void)e; return -1; }
int  tripi_eng_load_qwen4(TriPiEngine *e) { (void)e; return -1; }
int  tripi_eng_load_gptoss(TriPiEngine *e) { (void)e; return -1; }
bool tripi_eng_gguf_has_loopres_tensors(const TriPiGguf *g) { (void)g; return false; }
bool tripi_eng_gpu_head_wants_q4(const TriPiGgufTensor *t, bool h) { (void)t;(void)h; return false; }
int  tripi_eng_init_gpu_head(TriPiEngine *e, const TriPiGgufTensor *t, float f) { (void)e;(void)t;(void)f; return -1; }
int  tripi_eng_init_gpu_shared(TriPiEngine *e) { (void)e; return -1; }
void tripi_eng_free_gpu_shared(TriPiEngine *e) { (void)e; }
bool tripi_eng_arch_supports_tnpu_moe(const char *a) { (void)a; return false; }
int  tripi_eng_validate_npu_manifest(const TriPiEngine *e, const char *d) { (void)e;(void)d; return -1; }
int  tripi_eng_attach_npu_internal(TriPiEngine *e, TriPiNpuMoe *n, bool o) { (void)e;(void)n;(void)o; return -1; }
bool tripi_eng_discover_gemma4_cache(const TriPiEngine *e, char o[1024]) { (void)e; if (o) o[0]=0; return false; }
bool tripi_eng_discover_dense27b_cache(const TriPiEngine *e, char o[1024]) { (void)e; if (o) o[0]=0; return false; }
bool tripi_eng_try_lazy_dense27b_init(TriPiEngine *e) { (void)e; return false; }
bool tripi_eng_try_lazy_npu_init(TriPiEngine *e) { (void)e; return false; }
void tripi_mem_ledger_init(TriPiMemLedger *m) { if (m) memset(m, 0, sizeof(*m)); }
void tripi_mem_ledger_refresh(TriPiMemLedger *m) { (void)m; }
void tripi_planner_select_cpus(TriPiCpuPhase ph, int rt, TriPiCpuPlan *o) { (void)ph;(void)rt; if (o) memset(o, 0, sizeof(*o)); }
void tripi_planner_init_bw_profile(bool cix, TriPiBwProfile *o) { (void)cix; if (o) memset(o, 0, sizeof(*o)); }
TriPiPlacementEst tripi_planner_estimate_op(const TriPiBwProfile *p, const TriPiOpWorkload *w) { (void)p;(void)w; TriPiPlacementEst z; memset(&z, 0, sizeof(z)); return z; }
float tripi_planner_recommend_gpu_head_frac(const TriPiBwProfile *p, double cb, double gb, int bm, double cs, double *oc, double *ob) { (void)p;(void)cb;(void)gb;(void)bm;(void)cs; if (oc) *oc = 0; if (ob) *ob = 0; return 0.0f; }
void tripi_planner_log_summary(const char *a, const TriPiResolvedPlan *p) { (void)a;(void)p; }
int  tripi_planner_recommend_moe_split_e(const TriPiBwProfile *b, int ne, int tk, double cb, double nb, double w, int m, double r) { (void)b;(void)ne;(void)tk;(void)cb;(void)nb;(void)w;(void)m;(void)r; return 0; }
TriPiPlacementMode tripi_placement_resolve_mode(void) { return TRIPI_PLACE_MODE_OFF; }
bool tripi_placement_autotune_requested(void) { return false; }
TriPiWeightFmt tripi_placement_classify_ggml_type(int gt, bool nt) { (void)gt;(void)nt; return TRIPI_WFMT_ANY; }
void tripi_placement_build_fingerprint(const char *mf, const char *pf, const char *eb, const char *dv, TriPiPlacementFingerprint *o) { (void)mf;(void)pf;(void)eb;(void)dv; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_placement_select(const char *a, TriPiWeightFmt wf, int nl, bool hnp, bool hgh, const TriPiBwProfile *bp, double cf, double nf, double bf, float rg, const TriPiPlacementFingerprint *fp, const char *cd, int at, double es, double bm, TriPiPlacementProbeFn pf, void *pc, TriPiPlacementDecision *o) { (void)a;(void)wf;(void)nl;(void)hnp;(void)hgh;(void)bp;(void)cf;(void)nf;(void)bf;(void)rg;(void)fp;(void)cd;(void)at;(void)es;(void)bm;(void)pf;(void)pc; if (o) memset(o, 0, sizeof(*o)); return 0; }

/* ============================================================================
 * Real GGUF + Real BPE Tokenizer Builder (256 byte tokens + multi-byte/specials)
 * ============================================================================ */

enum {
    TOK_EXTRA_YES    = 256,
    TOK_EXTRA_NO     = 257,
    TOK_EXTRA_STOP   = 258,
    TOK_EXTRA_TRUE   = 259,
    TOK_EXTRA_FALSE  = 260,
    TOK_EXTRA_CITY   = 261,
    TOK_EXTRA_PARIS  = 262,
    TOK_EXTRA_EMO_HI = 263, /* raw bytes F0 9F (first half of 😀) */
    TOK_EXTRA_EMO_LO = 264, /* raw bytes 98 80 (second half of 😀) */
    TOK_IM_START     = 265,
    TOK_IM_END       = 266,
    TOK_EOS          = 267,
    TOK_BOS          = 268,
    SYN_VOCAB        = 269,
    SYN_H            = 16,
    SYN_SLOTS        = 8,
    SYN_MAX_POS      = 256,
};

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} GgufBuf;

static void gb_reserve(GgufBuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2u : 4096u;
    while (nc < b->len + extra) nc *= 2u;
    uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
    CHECK(nb != NULL, "oom GgufBuf");
    b->buf = nb;
    b->cap = nc;
}
static void gb_bytes(GgufBuf *b, const void *p, size_t n) {
    gb_reserve(b, n);
    memcpy(b->buf + b->len, p, n);
    b->len += n;
}
static void gb_u32(GgufBuf *b, uint32_t v) { gb_bytes(b, &v, 4u); }
static void gb_u64(GgufBuf *b, uint64_t v) { gb_bytes(b, &v, 8u); }
static void gb_str(GgufBuf *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    gb_u64(b, n);
    gb_bytes(b, s, (size_t)n);
}
static void gb_kv_str(GgufBuf *b, const char *k, const char *v) {
    gb_str(b, k); gb_u32(b, 8u); gb_str(b, v);
}
static void gb_kv_u32(GgufBuf *b, const char *k, uint32_t v) {
    gb_str(b, k); gb_u32(b, 4u); gb_u32(b, v);
}
static void gb_kv_str_arr(GgufBuf *b, const char *k, const char *const *vals, size_t n) {
    gb_str(b, k); gb_u32(b, 9u); gb_u32(b, 8u); gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_str(b, vals[i]);
}
static void gb_kv_i32_arr(GgufBuf *b, const char *k, const int32_t *vals, size_t n) {
    gb_str(b, k); gb_u32(b, 9u); gb_u32(b, 5u); gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_bytes(b, &vals[i], 4u);
}

static void gpt2_byte_to_utf8(uint8_t b, char out[5]) {
    uint8_t direct[256] = {0};
    for (int i = '!'; i <= '~'; i++) direct[i] = 1;
    for (int i = 0xA1; i <= 0xAC; i++) direct[i] = 1;
    for (int i = 0xAE; i <= 0xFF; i++) direct[i] = 1;
    uint32_t next_cp = 256u;
    uint32_t cp = 0u;
    for (int i = 0; i < 256; i++) {
        uint32_t cur = direct[i] ? (uint32_t)i : next_cp++;
        if (i == (int)b) { cp = cur; break; }
    }
    if (cp < 0x80u) {
        out[0] = (char)cp; out[1] = '\0';
    } else {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        out[2] = '\0';
    }
}

static TriPiGguf *build_compat_gguf(const char *arch, const char *chat_template_opt,
                                    const char *tag, TriPiTokenizer **out_tok) {
    char b2u[256][5];
    for (int i = 0; i < 256; i++) gpt2_byte_to_utf8((uint8_t)i, b2u[i]);

    char emo_hi_b2u[16], emo_lo_b2u[16];
    snprintf(emo_hi_b2u, sizeof(emo_hi_b2u), "%s%s", b2u[0xF0], b2u[0x9F]);
    snprintf(emo_lo_b2u, sizeof(emo_lo_b2u), "%s%s", b2u[0x98], b2u[0x80]);

    const char *vocab[SYN_VOCAB];
    int32_t ttypes[SYN_VOCAB];
    for (int i = 0; i < 256; i++) { vocab[i] = b2u[i]; ttypes[i] = 1; }
    vocab[TOK_EXTRA_YES]    = "YES";            ttypes[TOK_EXTRA_YES]    = 1;
    vocab[TOK_EXTRA_NO]     = "NO";             ttypes[TOK_EXTRA_NO]     = 1;
    vocab[TOK_EXTRA_STOP]   = "STOP";           ttypes[TOK_EXTRA_STOP]   = 1;
    vocab[TOK_EXTRA_TRUE]   = "true";           ttypes[TOK_EXTRA_TRUE]   = 1;
    vocab[TOK_EXTRA_FALSE]  = "false";          ttypes[TOK_EXTRA_FALSE]  = 1;
    vocab[TOK_EXTRA_CITY]   = "city";           ttypes[TOK_EXTRA_CITY]   = 1;
    vocab[TOK_EXTRA_PARIS]  = "Paris";          ttypes[TOK_EXTRA_PARIS]  = 1;
    vocab[TOK_EXTRA_EMO_HI] = emo_hi_b2u;       ttypes[TOK_EXTRA_EMO_HI] = 1;
    vocab[TOK_EXTRA_EMO_LO] = emo_lo_b2u;       ttypes[TOK_EXTRA_EMO_LO] = 1;
    vocab[TOK_IM_START]     = "<|im_start|>";   ttypes[TOK_IM_START]     = 3;
    vocab[TOK_IM_END]       = "<|im_end|>";     ttypes[TOK_IM_END]       = 3;
    vocab[TOK_EOS]          = "<|endoftext|>";  ttypes[TOK_EOS]          = 3;
    vocab[TOK_BOS]          = "<|begin_of_text|>"; ttypes[TOK_BOS]       = 3;

    const char *merges[] = { "Y E", "N O" };

    GgufBuf gb = { NULL, 0, 0 };
    gb_bytes(&gb, "GGUF", 4u);
    gb_u32(&gb, 3u);
    gb_u64(&gb, 0ULL);
    gb_u64(&gb, chat_template_opt ? 10ULL : 9ULL);
    gb_kv_str(&gb, "general.architecture", arch);
    gb_kv_str(&gb, "tokenizer.ggml.model", "gpt2");
    gb_kv_str(&gb, "tokenizer.ggml.pre", "qwen2");
    gb_kv_u32(&gb, "tokenizer.ggml.bos_token_id", TOK_BOS);
    gb_kv_u32(&gb, "tokenizer.ggml.eos_token_id", TOK_EOS);
    gb_kv_u32(&gb, "tokenizer.ggml.eot_token_id", TOK_IM_END);
    gb_kv_str_arr(&gb, "tokenizer.ggml.tokens", vocab, SYN_VOCAB);
    gb_kv_i32_arr(&gb, "tokenizer.ggml.token_type", ttypes, SYN_VOCAB);
    gb_kv_str_arr(&gb, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));
    if (chat_template_opt) {
        gb_kv_str(&gb, "tokenizer.chat_template", chat_template_opt);
    }

    char path[160];
    snprintf(path, sizeof(path), "/tmp/tripi_gen_compat_%d_%s.gguf", (int)getpid(), tag);
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "fopen %s", path);
    CHECK(fwrite(gb.buf, 1u, gb.len, f) == gb.len, "fwrite %s", path);
    fclose(f);
    free(gb.buf);

    TriPiGguf *g = tripi_gguf_open(path);
    unlink(path);
    CHECK(g != NULL, "tripi_gguf_open failed");
    if (out_tok) {
        *out_tok = tripi_tok_from_gguf(g);
        CHECK(*out_tok != NULL, "tripi_tok_from_gguf failed");
    }
    return g;
}

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    CHECK(fseek(fp, 0, SEEK_END) == 0, "fseek %s", path);
    long sz = ftell(fp);
    CHECK(sz >= 0, "ftell %s", path);
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    CHECK(buf != NULL, "oom read_file_all");
    size_t got = (sz > 0) ? fread(buf, 1u, (size_t)sz, fp) : 0u;
    fclose(fp);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

/* ============================================================================
 * Deterministic Synthetic TriPiEngine (Supports Single, Mixed Batch & Verify)
 * ============================================================================ */

typedef enum {
    SYN_PROFILE_HASH      = 0, /* Diverse deterministic pseudo-random logits */
    SYN_PROFILE_SCRIPTED  = 1, /* Scripted token peaks by generation step */
    SYN_PROFILE_JSON_BIAS = 2, /* Strong distractors + realistic JSON-friendly runner-ups */
    SYN_PROFILE_REPEAT    = 3, /* Strongly favours echoing prompt pattern (high PLD accept) */
} SynProfile;

typedef struct {
    uint64_t states[SYN_MAX_POS + 1]; /* states[pos] = hash after consuming token at pos-1 */
    int      len;
} SynSlot;

typedef struct {
    SynSlot    live;
    SynSlot    slots[SYN_SLOTS];
    SynProfile profile;
    int32_t    script[64];
    int        script_len;
    int32_t    prompt_echo[64];
    int        prompt_echo_len;
    int        logits_calls;
    int        verify_calls;
    int        batch_calls;
} SynBackend;

static uint64_t syn_mix(uint64_t st, int32_t tok, int pos) {
    uint64_t x = st ^ ((uint64_t)(uint32_t)(tok + 3) * 0x9e3779b97f4a7c15ULL)
                    ^ ((uint64_t)(uint32_t)(pos + 29) * 0xbf58476d1ce4e5b9ULL);
    x = (x ^ (x >> 30)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 27);
}

static void syn_encode_h(uint64_t st, int pos, float h[SYN_H]) {
    for (int i = 0; i < 12; i++) {
        h[i] = (float)((st >> (i * 5)) & 0x1FULL);
    }
    h[12] = (float)(pos & 0xFFFF);
    h[13] = (float)((pos >> 16) & 0xFFFF);
    h[14] = (float)((st >> 60) & 0xFULL);
    h[15] = 0.0f;
}

static void syn_decode_h(const float h[SYN_H], uint64_t *out_st, int *out_pos) {
    uint64_t st = 0ULL;
    for (int i = 0; i < 12; i++) {
        uint64_t v = (uint64_t)((int)h[i] & 0x1F);
        st |= (v << (i * 5));
    }
    st |= ((uint64_t)((int)h[14] & 0xF) << 60);
    int pos = ((int)h[12] & 0xFFFF) | (((int)h[13] & 0xFFFF) << 16);
    *out_st = st;
    *out_pos = pos;
}

static void syn_slot_feed(SynSlot *sl, int pos0, const int32_t *ids, int n, float *out_all_h) {
    uint64_t st = (pos0 > 0 && pos0 <= SYN_MAX_POS) ? sl->states[pos0] : 0xCAFEBABE12345678ULL;
    for (int i = 0; i < n; i++) {
        int p = pos0 + i;
        st = syn_mix(st, ids[i], p);
        if (p + 1 <= SYN_MAX_POS) sl->states[p + 1] = st;
        if (out_all_h) syn_encode_h(st, p + 1, out_all_h + (size_t)i * SYN_H);
    }
    sl->len = pos0 + n;
}

static int32_t syn_argmax(const float *logits, int V) {
    int32_t best = 0;
    float bv = logits[0];
    for (int i = 1; i < V; i++) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return best;
}

static int syn_ops_logits(void *ctx, const float *h, float *out_logits) {
    SynBackend *b = (SynBackend *)ctx;
    b->logits_calls++;
    uint64_t st = 0ULL;
    int pos = 0;
    syn_decode_h(h, &st, &pos);

    for (int v = 0; v < SYN_VOCAB; v++) {
        uint64_t hv = syn_mix(st ^ 0xA5A55A5A0F0F0F0FULL, v, pos);
        double u = (double)(hv & 0xFFFFFFULL) / (double)0x1000000ULL;
        out_logits[v] = (float)(-2.0 + 3.5 * u); /* [-2.0, +1.5] */
    }
    /* Suppress EOS and specials by default */
    out_logits[TOK_IM_START] = -14.0f;
    out_logits[TOK_IM_END]   = -14.0f;
    out_logits[TOK_EOS]      = -10.0f;
    out_logits[TOK_BOS]      = -14.0f;

    if (b->profile == SYN_PROFILE_SCRIPTED && b->script_len > 0) {
        int step_idx = (pos > 0) ? (pos - 1) : 0;
        /* Prompt length offset encoded via script[0] >= 0 when pos >= base */
        int idx = step_idx;
        if (idx >= 0 && idx < b->script_len) {
            out_logits[b->script[idx]] = 12.0f;
            /* Give deterministic close runner-ups for top_logprobs inspection */
            out_logits['A'] = 8.0f;
            out_logits['B'] = 7.0f;
            out_logits['C'] = 6.0f;
        } else {
            out_logits[TOK_EOS] = 12.0f;
        }
    } else if (b->profile == SYN_PROFILE_JSON_BIAS) {
        /* Make invalid non-JSON tokens ('X','Y','Z') strongly preferred BEFORE masking
         * so strict E5 grammar masking MUST actively intervene at every step! */
        out_logits['X'] = 18.0f;
        out_logits['Y'] = 17.0f;
        out_logits['Z'] = 16.0f;
        /* Prefer concise valid JSON tokens when valid */
        out_logits['{']            = 5.0f;
        out_logits['}']            = 6.0f;
        out_logits['"']            = 4.8f;
        out_logits[':']            = 4.7f;
        out_logits[',']            = 4.6f;
        out_logits[TOK_EXTRA_TRUE] = 4.5f;
        out_logits[TOK_EXTRA_CITY] = 4.5f;
        out_logits[TOK_EXTRA_PARIS]= 4.5f;
        out_logits[TOK_EXTRA_YES]  = 4.5f;
        out_logits['4']            = 4.2f;
        out_logits['2']            = 4.1f;
        out_logits['A']            = 4.3f;
        out_logits['-']            = 4.2f;
        out_logits[TOK_EOS]        = 7.0f; /* Stop promptly once grammar reaches accepting state */
    } else if (b->profile == SYN_PROFILE_REPEAT && b->prompt_echo_len > 0) {
        int32_t target = b->prompt_echo[pos % b->prompt_echo_len];
        out_logits[target] = 10.0f;
    }
    return 0;
}

static void syn_ops_reset(void *ctx) {
    SynBackend *b = (SynBackend *)ctx;
    memset(&b->live, 0, sizeof(b->live));
}

static int syn_ops_prefill(void *ctx, const int32_t *ids, const float *embeds_opt,
                           int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    (void)embeds_opt;
    SynBackend *b = (SynBackend *)ctx;
    float h_last[SYN_H];
    for (int i = 0; i < n; i++) {
        syn_slot_feed(&b->live, pos0 + i, &ids[i], 1, h_last);
    }
    if (out_h) memcpy(out_h, h_last, sizeof(h_last));
    if (do_head && out_tok) {
        float logits[SYN_VOCAB];
        syn_ops_logits(ctx, h_last, logits);
        *out_tok = syn_argmax(logits, SYN_VOCAB);
    }
    return 0;
}

static int syn_ops_body_step(void *ctx, int32_t tok, int pos, float *out_h) {
    SynBackend *b = (SynBackend *)ctx;
    syn_slot_feed(&b->live, pos, &tok, 1, out_h);
    return 0;
}

static int syn_ops_step(void *ctx, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    float h_tmp[SYN_H];
    syn_ops_body_step(ctx, tok, pos, h_tmp);
    if (out_h) memcpy(out_h, h_tmp, sizeof(h_tmp));
    if (out_tok) {
        float logits[SYN_VOCAB];
        syn_ops_logits(ctx, h_tmp, logits);
        *out_tok = syn_argmax(logits, SYN_VOCAB);
    }
    return 0;
}

static int syn_ops_verify_batch(void *ctx, const int32_t *toks, int m_ver, int pos,
                                int32_t *out_ids, float *out_h_all) {
    SynBackend *b = (SynBackend *)ctx;
    b->verify_calls++;
    float h_tmp[SYN_H * 32];
    CHECK(m_ver > 0 && m_ver <= 32, "m_ver=%d", m_ver);
    syn_slot_feed(&b->live, pos, toks, m_ver, h_tmp);
    if (out_h_all) memcpy(out_h_all, h_tmp, (size_t)m_ver * SYN_H * sizeof(float));
    if (out_ids) {
        float logits[SYN_VOCAB];
        for (int j = 0; j < m_ver; j++) {
            syn_ops_logits(ctx, h_tmp + (size_t)j * SYN_H, logits);
            out_ids[j] = syn_argmax(logits, SYN_VOCAB);
        }
    }
    return 0;
}

static int syn_ops_save_live_slot(void *ctx, int slot_id, int n_pos) {
    SynBackend *b = (SynBackend *)ctx;
    if (slot_id < 0 || slot_id >= SYN_SLOTS) return -1;
    b->slots[slot_id] = b->live;
    b->slots[slot_id].len = n_pos;
    return 0;
}

static int syn_ops_batch_forward(void *ctx, int B, const int *slot_ids, const int *pos0s,
                                 const int *lens, const int32_t *flat_ids, int is_verify,
                                 int32_t *out_argmax_opt, float *out_h_final_opt) {
    (void)is_verify;
    SynBackend *b = (SynBackend *)ctx;
    b->batch_calls++;
    int off = 0;
    for (int i = 0; i < B; i++) {
        int sid = slot_ids[i];
        CHECK(sid >= 0 && sid < SYN_SLOTS, "bad slot %d", sid);
        float h_last[SYN_H];
        for (int j = 0; j < lens[i]; j++) {
            syn_slot_feed(&b->slots[sid], pos0s[i] + j, &flat_ids[off + j], 1, h_last);
        }
        off += lens[i];
        if (out_h_final_opt) memcpy(out_h_final_opt + (size_t)i * SYN_H, h_last, sizeof(h_last));
        if (out_argmax_opt) {
            float logits[SYN_VOCAB];
            syn_ops_logits(ctx, h_last, logits);
            out_argmax_opt[i] = syn_argmax(logits, SYN_VOCAB);
        }
    }
    return 0;
}

static int syn_ops_head_batch_argmax(void *ctx, const float *h_rows, int M_tok, int32_t *out_ids) {
    float logits[SYN_VOCAB];
    for (int m = 0; m < M_tok; m++) {
        syn_ops_logits(ctx, h_rows + (size_t)m * SYN_H, logits);
        out_ids[m] = syn_argmax(logits, SYN_VOCAB);
    }
    return 0;
}

static const TriPiBackendOps g_syn_ops = {
    .reset             = syn_ops_reset,
    .prefill           = syn_ops_prefill,
    .step              = syn_ops_step,
    .body_step         = syn_ops_body_step,
    .logits            = syn_ops_logits,
    .batch_forward     = syn_ops_batch_forward,
    .head_batch_argmax = syn_ops_head_batch_argmax,
    .save_live_slot    = syn_ops_save_live_slot,
    .verify_batch      = syn_ops_verify_batch,
};

static const TriPiArchDescriptor g_syn_desc = {
    .name          = "compat-syn",
    .family        = TRIPI_FAMILY_DENSE,
    .caps          = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_BODY_STEP |
                     TRIPI_CAP_LOGITS | TRIPI_CAP_BATCH_FORWARD |
                     TRIPI_CAP_HEAD_BATCH_ARGMAX | TRIPI_CAP_SAVE_SLOT,
    .max_batch     = SYN_SLOTS,
    .max_slots     = SYN_SLOTS,
    .ops           = {
        .reset             = syn_ops_reset,
        .prefill           = syn_ops_prefill,
        .step              = syn_ops_step,
        .body_step         = syn_ops_body_step,
        .logits            = syn_ops_logits,
        .batch_forward     = syn_ops_batch_forward,
        .head_batch_argmax = syn_ops_head_batch_argmax,
        .save_live_slot    = syn_ops_save_live_slot,
        .verify_batch      = syn_ops_verify_batch,
    },
};

static TriPiEngine *create_syn_engine(TriPiTokenizer *tok, SynBackend *backend) {
    TriPiEngine *eng = (TriPiEngine *)calloc(1u, sizeof(*eng));
    CHECK(eng != NULL, "oom TriPiEngine");
    snprintf(eng->info.arch, sizeof(eng->info.arch), "qwen2");
    eng->info.family   = TRIPI_FAMILY_DENSE;
    eng->info.vocab    = SYN_VOCAB;
    eng->info.H        = SYN_H;
    eng->info.tmax     = SYN_MAX_POS;
    eng->info.effective_context_window = SYN_MAX_POS;
    eng->info.can_batch = true;
    eng->tok           = tok;
    eng->ops           = &g_syn_ops;
    eng->ops_ctx       = backend;
    eng->arch_desc     = &g_syn_desc;
    eng->h_buf         = (float *)calloc(SYN_H, sizeof(float));
    eng->logits_buf    = (float *)calloc(SYN_VOCAB, sizeof(float));
    eng->pld           = tripi_pld_create(2, 8, 2);
    CHECK(eng->h_buf && eng->logits_buf && eng->pld, "oom engine buffers");
    return eng;
}

static void destroy_syn_engine(TriPiEngine *eng) {
    if (!eng) return;
    if (eng->pld) tripi_pld_destroy(eng->pld);
    free(eng->gen_out_buf);
    free(eng->gen_itl_buf);
    free(eng->gen_pass_ms_buf);
    free(eng->gen_pass_toks_buf);
    free(eng->h_buf);
    free(eng->logits_buf);
    free(eng);
}

typedef struct {
    char   buf[4096];
    size_t len;
} TextCapture;

static int capture_tok_cb(int32_t token_id, const char *piece, size_t len, void *user) {
    (void)token_id;
    TextCapture *cap = (TextCapture *)user;
    if (cap && piece && len > 0u && cap->len + len < sizeof(cap->buf)) {
        memcpy(cap->buf + cap->len, piece, len);
        cap->len += len;
        cap->buf[cap->len] = '\0';
    }
    return 0;
}

/* ============================================================================
 * Suite 1: Cross-Surface Bit-Identical Parity (CLI / C ABI / OpenAI / Ollama)
 * ============================================================================ */

static void run_suite1_cross_surface_parity(TriPiTokenizer *tok) {
    printf("  [Suite 1] Cross-surface parity (CLI / C ABI v1.3 / OpenAI / Ollama)...\n");

    SynBackend bk;
    memset(&bk, 0, sizeof(bk));
    bk.profile = SYN_PROFILE_HASH;
    TriPiEngine *eng = create_syn_engine(tok, &bk);
    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);

    const int32_t prompt_base[]    = { 'H', 'e', 'l', 'l', 'o' };
    const int32_t prompt_resumed[] = { 'H', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd' };

    /* Shared parameters across all 4 surfaces:
     * temp=0.75, top_k=32, top_p=0.92, min_p=0.05, typical_p=0.88,
     * repeat_penalty=1.15, presence_penalty=0.4, frequency_penalty=0.25,
     * penalty_window=32, logit_bias={65: +2.5, 66: -3.0}, logprobs=true, top_logprobs=3,
     * seed=20261222, max_new=12 */
    TriPiGenParams cli_gp;
    TriPiReqOptions cli_opts;
    tripi_gen_params_default(&cli_gp);
    tripi_req_opts_init_default(&cli_opts);
    cli_gp.max_new        = 12;
    cli_gp.temperature    = 0.75f;
    cli_gp.top_k          = 32;
    cli_gp.top_p          = 0.92f;
    cli_gp.repeat_penalty = 1.15f;
    cli_gp.seed           = 20261222ULL;
    cli_opts.min_p             = 0.05f;
    cli_opts.typical_p         = 0.88f;
    cli_opts.presence_penalty  = 0.4f;
    cli_opts.frequency_penalty = 0.25f;
    cli_opts.penalty_window    = 32;
    cli_opts.logprobs          = true;
    cli_opts.top_logprobs      = 3;
    CHECK(tripi_req_opts_add_logit_bias(&cli_opts, 65, 2.5f) == 0, "add bias 65");
    CHECK(tripi_req_opts_add_logit_bias(&cli_opts, 66, -3.0f) == 0, "add bias 66");
    TriPiGenCompatError cerr;
    CHECK(tripi_gen_compat_validate_request(&info, &cli_gp, &cli_opts,
                                            false, false, false, false,
                                            NULL, 0, NULL, &cerr) == 0,
          "CLI validate failed: %s", cerr.message);

    /* Surface 2: C ABI v1.3 */
    TriPiAbiGenOptions abi;
    memset(&abi, 0, sizeof(abi));
    TriPiAbiLogitBias abi_biases[2] = { {65, 2.5f}, {66, -3.0f} };
    abi.struct_size       = (uint32_t)sizeof(abi);
    abi.abi_version       = TRIPI_ENGINE_ABI_VERSION;
    abi.min_p             = 0.05f;
    abi.typical_p         = 0.88f;
    abi.presence_penalty  = 0.4f;
    abi.frequency_penalty = 0.25f;
    abi.penalty_window    = 32;
    abi.logit_biases      = abi_biases;
    abi.n_logit_biases    = 2u;
    abi.logprobs          = 1u;
    abi.top_logprobs      = 3;
    TriPiReqOptions cabi_opts;
    CHECK(tripi_req_opts_from_abi(&abi, NULL, &cabi_opts) == 0,
          "from_abi failed");

    /* Surface 3a: OpenAI /v1/chat/completions */
    const char *oai_chat_json =
        "{"
        "\"max_tokens\":12,\"temperature\":0.75,\"top_k\":32,\"top_p\":0.92,"
        "\"min_p\":0.05,\"typical_p\":0.88,\"repeat_penalty\":1.15,"
        "\"presence_penalty\":0.4,\"frequency_penalty\":0.25,\"penalty_window\":32,"
        "\"logit_bias\":{\"65\":2.5,\"66\":-3.0},"
        "\"logprobs\":true,\"top_logprobs\":3,\"seed\":20261222"
        "}";
    TriPiJson *joai = tripi_json_parse(oai_chat_json, strlen(oai_chat_json));
    CHECK(joai != NULL, "parse oai_chat_json");
    TriPiGenCompatResult oai_res;
    CHECK(tripi_gen_compat_parse_openai(joai, true, &info, NULL, NULL, 0, &oai_res, &cerr) == 0,
          "parse_openai chat failed: %s (%s)", cerr.param, cerr.message);
    tripi_json_free(joai);

    /* Surface 3b: OpenAI /v1/completions */
    const char *oai_comp_json =
        "{"
        "\"max_tokens\":12,\"temperature\":0.75,\"top_k\":32,\"top_p\":0.92,"
        "\"min_p\":0.05,\"typical_p\":0.88,\"repeat_penalty\":1.15,"
        "\"presence_penalty\":0.4,\"frequency_penalty\":0.25,\"penalty_window\":32,"
        "\"logit_bias\":{\"65\":2.5,\"66\":-3.0},"
        "\"logprobs\":3,\"seed\":20261222"
        "}";
    TriPiJson *jcomp = tripi_json_parse(oai_comp_json, strlen(oai_comp_json));
    CHECK(jcomp != NULL, "parse oai_comp_json");
    TriPiGenCompatResult comp_res;
    CHECK(tripi_gen_compat_parse_openai(jcomp, false, &info, NULL, NULL, 0, &comp_res, &cerr) == 0,
          "parse_openai completions failed: %s (%s)", cerr.param, cerr.message);
    tripi_json_free(jcomp);

    /* Surface 4: Ollama /api/chat & /api/generate options */
    const char *oll_json =
        "{"
        "\"options\":{"
        "  \"num_predict\":12,\"temperature\":0.75,\"top_k\":32,\"top_p\":0.92,"
        "  \"min_p\":0.05,\"typical_p\":0.88,\"repeat_penalty\":1.15,"
        "  \"presence_penalty\":0.4,\"frequency_penalty\":0.25,\"repeat_last_n\":32,"
        "  \"logit_bias\":{\"65\":2.5,\"66\":-3.0},"
        "  \"logprobs\":true,\"top_logprobs\":3,\"seed\":20261222"
        "}}";
    TriPiJson *joll = tripi_json_parse(oll_json, strlen(oll_json));
    CHECK(joll != NULL, "parse oll_json");
    TriPiGenCompatResult oll_chat_res, oll_gen_res;
    CHECK(tripi_gen_compat_parse_ollama(joll, true, &info, NULL, NULL, 0, &oll_chat_res, &cerr) == 0,
          "parse_ollama chat failed: %s (%s)", cerr.param, cerr.message);
    CHECK(tripi_gen_compat_parse_ollama(joll, false, &info, NULL, NULL, 0, &oll_gen_res, &cerr) == 0,
          "parse_ollama gen failed: %s (%s)", cerr.param, cerr.message);
    tripi_json_free(joll);

    /* Test 3 scenarios across ALL 6 parsed surfaces:
     * (A) First-token only (max_new=1)
     * (B) Full 12-token stochastic+bias+penalties+min_p+typical_p+logprobs
     * (C) Resumed prefix prompt (longer prefix) */
    const int32_t *prompts[3] = { prompt_base, prompt_base, prompt_resumed };
    const int      plens[3]   = { 5, 5, 11 };
    const int      mnews[3]   = { 1, 12, 12 };

    for (int sc = 0; sc < 3; sc++) {
        TriPiGenParams gps[6] = { cli_gp, cli_gp, oai_res.gp, comp_res.gp, oll_chat_res.gp, oll_gen_res.gp };
        TriPiReqOptions *opt_arr[6] = {
            &cli_opts, &cabi_opts, &oai_res.opts, &comp_res.opts, &oll_chat_res.opts, &oll_gen_res.opts
        };
        int32_t *ref_ids = NULL;
        int ref_n = 0;
        TriPiOpenAiLogprobsBuf ref_lp;
        tripi_openai_logprobs_init(&ref_lp);

        for (int s = 0; s < 6; s++) {
            TriPiGenParams gp = gps[s];
            gp.max_new = mnews[sc];
            TriPiOpenAiLogprobsBuf lp;
            tripi_openai_logprobs_init(&lp);
            TriPiReqOptions opts_run;
            CHECK(tripi_req_opts_clone(opt_arr[s], &opts_run) == 0, "clone opts");
            opts_run.logprob_sink      = tripi_openai_logprobs_sink_cb;
            opts_run.logprob_sink_user = &lp;

            int32_t *ids = NULL;
            int n = 0;
            TriPiGenStats st;
            CHECK(tripi_engine_generate_ids_opts(eng, prompts[sc], plens[sc], &gp, &opts_run,
                                                 NULL, NULL, &ids, &n, &st) == 0,
                  "generate_ids_opts failed (sc=%d s=%d)", sc, s);
            CHECK(n == mnews[sc], "expected %d tokens, got %d", mnews[sc], n);
            CHECK(lp.count == (size_t)n, "logprob count %zu != %d", lp.count, n);

            if (s == 0) {
                ref_ids = ids;
                ref_n   = n;
                ref_lp  = lp;
            } else {
                CHECK(n == ref_n, "surface %d token count mismatch", s);
                CHECK(memcmp(ids, ref_ids, (size_t)n * sizeof(int32_t)) == 0,
                      "surface %d token IDs diverged from CLI in scenario %d", s, sc);
                for (size_t k = 0u; k < lp.count; k++) {
                    CHECK(lp.items[k].token_id == ref_lp.items[k].token_id, "lp token_id mismatch");
                    CHECK(fabsf(lp.items[k].logprob - ref_lp.items[k].logprob) < 1e-6f,
                          "lp logprob mismatch at step %zu", k);
                    CHECK(lp.items[k].n_top_logprobs == ref_lp.items[k].n_top_logprobs, "n_top mismatch");
                }
                free(ids);
                tripi_openai_logprobs_free(&lp);
            }
            tripi_req_opts_destroy(&opts_run);
        }
        free(ref_ids);
        tripi_openai_logprobs_free(&ref_lp);
    }

    /* Disabled-path parity: empty TriPiReqOptions matches legacy tripi_engine_generate_ids */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 16;
        gp.temperature = 0.7f;
        gp.top_k       = 20;
        gp.top_p       = 0.9f;
        gp.seed        = 987654ULL;

        TriPiReqOptions empty_opts;
        tripi_req_opts_init_default(&empty_opts);

        int32_t *ids_leg = NULL, *ids_opt = NULL;
        int n_leg = 0, n_opt = 0;
        TriPiGenStats st_leg, st_opt;
        CHECK(tripi_engine_generate_ids(eng, prompt_base, 5, &gp, NULL, NULL,
                                        &ids_leg, &n_leg, &st_leg) == 0, "legacy gen");
        CHECK(tripi_engine_generate_ids_opts(eng, prompt_base, 5, &gp, &empty_opts, NULL, NULL,
                                             &ids_opt, &n_opt, &st_opt) == 0, "empty opts gen");
        CHECK(n_leg == n_opt && n_leg == 16, "disabled parity len");
        CHECK(memcmp(ids_leg, ids_opt, (size_t)n_leg * sizeof(int32_t)) == 0,
              "disabled-path token parity mismatch");
        free(ids_leg);
        free(ids_opt);
        tripi_req_opts_destroy(&empty_opts);
    }

    tripi_req_opts_destroy(&cli_opts);
    tripi_req_opts_destroy(&cabi_opts);
    tripi_gen_compat_result_free(&oai_res);
    tripi_gen_compat_result_free(&comp_res);
    tripi_gen_compat_result_free(&oll_chat_res);
    tripi_gen_compat_result_free(&oll_gen_res);
    destroy_syn_engine(eng);
}

/* ============================================================================
 * Suite 2: Mixed Scheduler Batch & Multi-Threaded TSan Concurrency Stress
 * ============================================================================ */

typedef struct {
    const TriPiEngineInfo *info;
    int                    tid;
} TsanWorkerCtx;

static void *tsan_compat_worker(void *arg) {
    TsanWorkerCtx *w = (TsanWorkerCtx *)arg;
    const char *oai_s =
        "{\"max_tokens\":8,\"temperature\":0.6,\"min_p\":0.05,\"typical_p\":0.9,"
        "\"presence_penalty\":0.3,\"frequency_penalty\":0.2,\"logit_bias\":{\"65\":1.5},"
        "\"logprobs\":true,\"top_logprobs\":2,\"seed\":777}";
    const char *oll_s =
        "{\"options\":{\"num_predict\":8,\"temperature\":0.6,\"min_p\":0.05,"
        "\"typical_p\":0.9,\"presence_penalty\":0.3,\"frequency_penalty\":0.2,"
        "\"logit_bias\":{\"65\":1.5},\"logprobs\":true,\"top_logprobs\":2,\"seed\":777}}";

    for (int iter = 0; iter < 40; iter++) {
        TriPiJson *j1 = tripi_json_parse(oai_s, strlen(oai_s));
        TriPiJson *j2 = tripi_json_parse(oll_s, strlen(oll_s));
        CHECK(j1 && j2, "tsan json parse");
        TriPiGenCompatResult r1, r2;
        TriPiGenCompatError err;
        CHECK(tripi_gen_compat_parse_openai(j1, true, w->info, NULL, NULL, 0, &r1, &err) == 0,
              "tsan parse_openai: %s", err.message);
        CHECK(tripi_gen_compat_parse_ollama(j2, true, w->info, NULL, NULL, 0, &r2, &err) == 0,
              "tsan parse_ollama: %s", err.message);
        CHECK(r1.opts.min_p == r2.opts.min_p && r1.opts.top_logprobs == r2.opts.top_logprobs,
              "tsan parity mismatch");

        char mat[8192];
        size_t need = tripi_gen_compat_matrix_json(mat, sizeof(mat));
        CHECK(need > 100u && need < sizeof(mat), "tsan matrix");

        TriPiOpenAiLogprobsBuf lpb;
        tripi_openai_logprobs_init(&lpb);
        TriPiTokenLogprob ev;
        memset(&ev, 0, sizeof(ev));
        ev.token_id   = 'A';
        ev.utf8_bytes = "A";
        ev.utf8_len   = 1u;
        ev.logprob    = -0.25f;
        ev.draw_prob  = 0.78f;
        CHECK(tripi_openai_logprobs_push(&lpb, &ev) == 0, "tsan lp push");
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 128u);
        tripi_openai_logprobs_format_nonstream(&jb, &lpb);
        CHECK(jb.len > 10u, "tsan lp format");
        tripi_jb_free(&jb);
        tripi_openai_logprobs_free(&lpb);

        TriPiGenCompatMetricObs obs;
        memset(&obs, 0, sizeof(obs));
        obs.spec_bypassed        = true;
        obs.spec_bypass_reason   = TRIPI_SPEC_BYPASS_STRICT_MASK;
        obs.fallback_plain_steps = 4u;
        obs.fallback_plain_ms    = 1.25;
        obs.grammar_active       = true;
        obs.grammar_compile_ms   = 0.5;
        obs.grammar_mask_ms      = 0.2;
        obs.grammar_mask_calls   = 4u;
        tripi_gen_compat_record_h3_metrics(NULL, NULL, &obs);

        tripi_gen_compat_result_free(&r1);
        tripi_gen_compat_result_free(&r2);
        tripi_json_free(j1);
        tripi_json_free(j2);
    }
    return NULL;
}

typedef struct {
    TriPiScheduler *sched;
    const int32_t  *prompt;
    int             n_prompt;
    TriPiGenParams  gp;
    TriPiReqOptions opts;
    int32_t        *out_ids;
    int             n_out;
    int             rc;
    TriPiOpenAiLogprobsBuf lp;
} BatchReqCtx;

static void *batch_submit_thread(void *arg) {
    BatchReqCtx *b = (BatchReqCtx *)arg;
    TriPiReqOptions run_opts;
    CHECK(tripi_req_opts_clone(&b->opts, &run_opts) == 0, "clone batch opts");
    if (run_opts.logprobs) {
        run_opts.logprob_sink      = tripi_openai_logprobs_sink_cb;
        run_opts.logprob_sink_user = &b->lp;
    }
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = b->prompt;
    sub.n_prompt   = b->n_prompt;
    sub.gp         = b->gp;
    sub.opts       = &run_opts;
    TriPiSchedReq *req = tripi_scheduler_submit(b->sched, &sub);
    if (!req) {
        b->rc = -1;
    } else {
        TriPiGenStats st;
        b->rc = tripi_sched_req_wait_done(req, &b->out_ids, &b->n_out, &st);
        tripi_sched_req_release(req);
    }
    tripi_req_opts_destroy(&run_opts);
    return NULL;
}

static void run_suite2_mixed_batches_and_tsan(TriPiTokenizer *tok) {
    printf("  [Suite 2] Mixed concurrent scheduler batches + TSan stress...\n");

    SynBackend bk;
    memset(&bk, 0, sizeof(bk));
    bk.profile = SYN_PROFILE_HASH;
    TriPiEngine *eng = create_syn_engine(tok, &bk);
    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);

    const int32_t p0[] = { 'A', 'B', 'C', 'D' };
    const int32_t p1[] = { 'E', 'F', 'G', 'H', 'I' };
    const int32_t p2[] = { 'J', 'K', 'L' };
    const int32_t p3[] = { 'M', 'N', 'O', 'P' };

    BatchReqCtx reqs[4];
    memset(reqs, 0, sizeof(reqs));
    const int32_t *ps[4] = { p0, p1, p2, p3 };
    const int pl[4] = { 4, 5, 3, 4 };

    for (int i = 0; i < 4; i++) {
        reqs[i].prompt   = ps[i];
        reqs[i].n_prompt = pl[i];
        tripi_gen_params_default(&reqs[i].gp);
        tripi_req_opts_init_default(&reqs[i].opts);
        tripi_openai_logprobs_init(&reqs[i].lp);
        reqs[i].gp.max_new = 10;
    }
    /* Slot 0: plain greedy */
    reqs[0].gp.temperature = 0.0f;
    /* Slot 1: logit_bias + presence/frequency penalty */
    reqs[1].gp.temperature         = 0.0f;
    reqs[1].opts.presence_penalty  = 0.8f;
    reqs[1].opts.frequency_penalty = 0.4f;
    CHECK(tripi_req_opts_add_logit_bias(&reqs[1].opts, 'Z', 6.0f) == 0, "bias Z");
    /* Slot 2: stochastic + logit_bias + presence penalty, seed 1337 */
    reqs[2].gp.temperature        = 0.8f;
    reqs[2].gp.top_k              = 24;
    reqs[2].gp.top_p              = 0.9f;
    reqs[2].gp.seed               = 1337ULL;
    reqs[2].opts.presence_penalty = 0.5f;
    CHECK(tripi_req_opts_add_logit_bias(&reqs[2].opts, 'A', 1.5f) == 0, "bias A slot2");
    /* Slot 3: same as Slot 2 with different seed 9999 */
    reqs[3].gp.temperature        = 0.8f;
    reqs[3].gp.top_k              = 24;
    reqs[3].gp.top_p              = 0.9f;
    reqs[3].gp.seed               = 9999ULL;
    reqs[3].opts.presence_penalty = 0.5f;
    CHECK(tripi_req_opts_add_logit_bias(&reqs[3].opts, 'A', 1.5f) == 0, "bias A slot3");

    /* Compute isolated reference outputs for all 4 slots first */
    int32_t *iso_ids[4] = {0};
    int iso_n[4] = {0};
    TriPiOpenAiLogprobsBuf iso_lp[4];
    for (int i = 0; i < 4; i++) {
        tripi_openai_logprobs_init(&iso_lp[i]);
        TriPiReqOptions ro;
        CHECK(tripi_req_opts_clone(&reqs[i].opts, &ro) == 0, "clone iso");
        if (ro.logprobs) {
            ro.logprob_sink      = tripi_openai_logprobs_sink_cb;
            ro.logprob_sink_user = &iso_lp[i];
        }
        TriPiGenStats st;
        CHECK(tripi_engine_generate_ids_opts(eng, reqs[i].prompt, reqs[i].n_prompt,
                                             &reqs[i].gp, &ro, NULL, NULL,
                                             &iso_ids[i], &iso_n[i], &st) == 0,
              "isolated slot %d", i);
        tripi_req_opts_destroy(&ro);
    }

    /* Run all 4 concurrently through real TriPiScheduler */
    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 4;
    scfg.max_total_slots  = 8;
    scfg.max_queued       = 16;
    scfg.coalesce_us      = 2000;
    scfg.force_batch_path = true;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
    CHECK(sched != NULL, "tripi_scheduler_create");

    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        reqs[i].sched = sched;
        CHECK(pthread_create(&th[i], NULL, batch_submit_thread, &reqs[i]) == 0, "pthread_create");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);

    /* Verify distinct seeds produce distinct trajectories and each matches isolated run */
    CHECK(memcmp(reqs[2].out_ids, reqs[3].out_ids, (size_t)reqs[2].n_out * sizeof(int32_t)) != 0,
          "distinct seeds in mixed batch should produce distinct tokens");

    for (int i = 0; i < 4; i++) {
        CHECK(reqs[i].rc == 0, "batch req %d failed (%d)", i, reqs[i].rc);
        CHECK(reqs[i].n_out == iso_n[i], "batch slot %d len mismatch", i);
        CHECK(memcmp(reqs[i].out_ids, iso_ids[i], (size_t)iso_n[i] * sizeof(int32_t)) == 0,
              "batch slot %d diverged from isolated execution", i);
        if (reqs[i].opts.logprobs) {
            CHECK(reqs[i].lp.count == iso_lp[i].count, "batch slot %d lp count mismatch", i);
            for (size_t k = 0u; k < reqs[i].lp.count; k++) {
                CHECK(fabsf(reqs[i].lp.items[k].logprob - iso_lp[i].items[k].logprob) < 1e-6f,
                      "batch slot %d lp mismatch at %zu", i, k);
            }
        }
        free(reqs[i].out_ids);
        free(iso_ids[i]);
        tripi_openai_logprobs_free(&reqs[i].lp);
        tripi_openai_logprobs_free(&iso_lp[i]);
        tripi_req_opts_destroy(&reqs[i].opts);
    }
    tripi_scheduler_destroy(sched);

    /* 4-thread TSan concurrency stress on compat parser, formatter, matrix, metrics */
    tripi_gen_compat_metrics_reset();
    TsanWorkerCtx wctx[4];
    for (int i = 0; i < 4; i++) {
        wctx[i].info = &info;
        wctx[i].tid  = i;
        CHECK(pthread_create(&th[i], NULL, tsan_compat_worker, &wctx[i]) == 0, "tsan worker");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);

    TriPiGenCompatMetricSummary msum;
    tripi_gen_compat_metrics_snapshot(&msum);
    CHECK(msum.total_fallback_events == 160u, "expected 160 fallback events, got %llu",
          (unsigned long long)msum.total_fallback_events);
    CHECK(msum.total_grammar_requests == 160u, "expected 160 grammar requests, got %llu",
          (unsigned long long)msum.total_grammar_requests);

    destroy_syn_engine(eng);
}

/* ============================================================================
 * Suite 3: Validation, Unsupported Fields, FLUNG Pre-Header Rejection & Matrix
 * ============================================================================ */

static void expect_openai_reject(const char *json_str, bool is_chat,
                                 const TriPiEngineInfo *info, const char *expect_param) {
    TriPiJson *j = tripi_json_parse(json_str, strlen(json_str));
    CHECK(j != NULL, "bad test json: %s", json_str);
    TriPiGenCompatResult res;
    TriPiGenCompatError err;
    int rc = tripi_gen_compat_parse_openai(j, is_chat, info, NULL, NULL, 0, &res, &err);
    tripi_json_free(j);
    if (rc == 0) {
        tripi_gen_compat_result_free(&res);
        CHECK(false, "expected rejection for param '%s', but parsed OK: %s", expect_param, json_str);
    }
    CHECK(err.http_status == 400, "expected HTTP 400 for %s, got %d", expect_param, err.http_status);
    CHECK(strcmp(err.param, expect_param) == 0,
          "expected param '%s', got '%s' (msg: %s)", expect_param, err.param, err.message);
}

static void run_suite3_validation_flung_and_matrix(void) {
    printf("  [Suite 3] Validation, accepted defaults, FLUNG rejection & capability matrix...\n");

    TriPiEngineInfo dense_info;
    memset(&dense_info, 0, sizeof(dense_info));
    snprintf(dense_info.arch, sizeof(dense_info.arch), "qwen2");
    dense_info.family = TRIPI_FAMILY_DENSE;
    dense_info.vocab  = 1000;

    TriPiEngineInfo flung_info;
    memset(&flung_info, 0, sizeof(flung_info));
    snprintf(flung_info.arch, sizeof(flung_info.arch), "flung");
    flung_info.family = TRIPI_FAMILY_FLUNG;
    flung_info.vocab  = 1000;

    /* 3a. Accepted defaults preserved (chat & completions, dense & FLUNG!) */
    const char *defaults_chat =
        "{\"logit_bias\":{},\"presence_penalty\":0,\"frequency_penalty\":0,"
        "\"min_p\":0,\"typical_p\":1.0,\"logprobs\":false,\"n\":1,\"echo\":false}";
    {
        TriPiJson *j = tripi_json_parse(defaults_chat, strlen(defaults_chat));
        CHECK(j != NULL, "parse defaults_chat");
        TriPiGenCompatResult r_d, r_f;
        TriPiGenCompatError err;
        CHECK(tripi_gen_compat_parse_openai(j, true, &dense_info, NULL, NULL, 0, &r_d, &err) == 0,
              "dense accepted defaults failed: %s", err.message);
        CHECK(r_d.opts.min_p == 0.0f && r_d.opts.typical_p == 0.0f &&
              r_d.opts.presence_penalty == 0.0f && r_d.opts.frequency_penalty == 0.0f &&
              !r_d.opts.logprobs && r_d.opts.n_logit_biases == 0u,
              "canonical defaults not zeroed");
        CHECK(tripi_gen_compat_parse_openai(j, true, &flung_info, NULL, NULL, 0, &r_f, &err) == 0,
              "flung accepted defaults failed: %s", err.message);
        tripi_gen_compat_result_free(&r_d);
        tripi_gen_compat_result_free(&r_f);
        tripi_json_free(j);
    }
    {
        const char *defaults_comp = "{\"logprobs\":0,\"logit_bias\":{},\"typical_p\":1.0}";
        TriPiJson *j = tripi_json_parse(defaults_comp, strlen(defaults_comp));
        TriPiGenCompatResult r;
        TriPiGenCompatError err;
        CHECK(tripi_gen_compat_parse_openai(j, false, &dense_info, NULL, NULL, 0, &r, &err) == 0,
              "completions logprobs=0 failed: %s", err.message);
        CHECK(!r.opts.logprobs && r.opts.top_logprobs == 0, "completions logprobs=0 should be off");
        tripi_gen_compat_result_free(&r);
        tripi_json_free(j);
    }

    /* 3b. Unsupported OpenAI fields still rejected */
    expect_openai_reject("{\"n\":2}", true, &dense_info, "n");
    expect_openai_reject("{\"modalities\":[\"audio\"]}", true, &dense_info, "modalities");
    expect_openai_reject("{\"audio\":{\"voice\":\"alloy\"}}", true, &dense_info, "audio");
    expect_openai_reject("{\"prediction\":{\"type\":\"content\"}}", true, &dense_info, "prediction");
    expect_openai_reject("{\"best_of\":2}", false, &dense_info, "best_of");
    expect_openai_reject("{\"echo\":true}", false, &dense_info, "echo");
    expect_openai_reject("{\"suffix\":\"end\"}", false, &dense_info, "suffix");

    /* 3c. Invalid parameter values rejected with exact param names */
    expect_openai_reject("{\"min_p\":1.2}", true, &dense_info, "min_p");
    expect_openai_reject("{\"min_p\":-0.1}", true, &dense_info, "min_p");
    expect_openai_reject("{\"typical_p\":0.0}", true, &dense_info, "typical_p");
    expect_openai_reject("{\"typical_p\":1.5}", true, &dense_info, "typical_p");
    expect_openai_reject("{\"presence_penalty\":2.5}", true, &dense_info, "presence_penalty");
    expect_openai_reject("{\"frequency_penalty\":-2.5}", true, &dense_info, "frequency_penalty");
    expect_openai_reject("{\"penalty_window\":-1}", true, &dense_info, "penalty_window");
    expect_openai_reject("{\"logit_bias\":[1,2]}", true, &dense_info, "logit_bias");
    expect_openai_reject("{\"logit_bias\":{\"abc\":1.0}}", true, &dense_info, "logit_bias");
    expect_openai_reject("{\"logit_bias\":{\"1000\":1.0}}", true, &dense_info, "logit_bias");
    expect_openai_reject("{\"logit_bias\":{\"5\":101.0}}", true, &dense_info, "logit_bias");
    expect_openai_reject("{\"logit_bias\":{\"01\":1.0,\"1\":2.0}}", true, &dense_info, "logit_bias");
    expect_openai_reject("{\"logprobs\":true,\"top_logprobs\":21}", true, &dense_info, "top_logprobs");
    expect_openai_reject("{\"logprobs\":false,\"top_logprobs\":2}", true, &dense_info, "top_logprobs");
    expect_openai_reject("{\"top_logprobs\":1}", true, &dense_info, "top_logprobs");
    expect_openai_reject("{\"xtc_probability\":0.5,\"xtc_threshold\":0.6}", true, &dense_info, "xtc_threshold");
    expect_openai_reject("{\"xtc_probability\":0.5,\"xtc_threshold\":0.0}", true, &dense_info, "xtc_threshold");
    expect_openai_reject("{\"mirostat_mode\":1}", true, &dense_info, "mirostat_mode");
    expect_openai_reject("{\"xtc_probability\":0.5,\"mirostat_mode\":2}", true, &dense_info, "mirostat_mode");
    expect_openai_reject("{\"dry_base\":0.5}", true, &dense_info, "dry_base");
    expect_openai_reject("{\"mtp_policy\":\"maybe\"}", true, &dense_info, "mtp_policy");
    expect_openai_reject("{\"spec_prefill_policy\":\"turbo\"}", true, &dense_info, "spec_prefill_policy");
    expect_openai_reject("{\"eagle3_policy\":\"on\"}", true, &dense_info, "eagle3_policy");

    /* >300 logit_bias entries rejected */
    {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 4096u);
        tripi_jb_puts(&jb, "{\"logit_bias\":{");
        for (int i = 0; i < 301; i++) {
            tripi_jb_printf(&jb, "%s\"%d\":0.5", (i > 0) ? "," : "", i);
        }
        tripi_jb_puts(&jb, "}}");
        expect_openai_reject(jb.buf, true, &dense_info, "logit_bias");
        tripi_jb_free(&jb);
    }

    /* 3d. Pre-header FLUNG rejections with exact offending parameter names */
    expect_openai_reject("{\"logprobs\":true}", true, &flung_info, "logprobs");
    expect_openai_reject("{\"logit_bias\":{\"5\":2.0}}", true, &flung_info, "logit_bias");
    expect_openai_reject("{\"presence_penalty\":0.5}", true, &flung_info, "presence_penalty");
    expect_openai_reject("{\"frequency_penalty\":0.5}", true, &flung_info, "frequency_penalty");
    expect_openai_reject("{\"min_p\":0.1}", true, &flung_info, "min_p");
    expect_openai_reject("{\"typical_p\":0.9}", true, &flung_info, "typical_p");
    expect_openai_reject("{\"dry_multiplier\":1.0}", true, &flung_info, "dry_multiplier");
    expect_openai_reject("{\"xtc_probability\":0.5}", true, &flung_info, "xtc_probability");
    expect_openai_reject("{\"mirostat_mode\":2}", true, &flung_info, "mirostat_mode");
    expect_openai_reject("{\"response_format\":{\"type\":\"json_object\"}}", true, &flung_info, "response_format");
    expect_openai_reject(
        "{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"strict\":true,\"schema\":{\"type\":\"object\"}}}}",
        true, &flung_info, "response_format");
    expect_openai_reject("{\"grammar\":\"root ::= \\\"hi\\\"\"}", true, &flung_info, "grammar");
    expect_openai_reject("{\"regex\":\"[0-9]+\"}", true, &flung_info, "regex");
    expect_openai_reject("{\"mtp_policy\":\"on\"}", true, &flung_info, "mtp_policy");

    /* 3d-bis. Ollama top-level X2 + cross-level options/top-level xtc_threshold & logprobs */
    {
        TriPiGenCompatResult ro;
        TriPiGenCompatError eo;

        /* Top-level DRY + top-level XTC preserving options.xtc_threshold=0.25 + split logprobs/options.top_logprobs */
        const char *oll_top_x2 =
            "{\"dry_multiplier\":1.4,\"dry_base\":1.8,\"dry_allowed_length\":3,"
            "\"xtc_probability\":0.5,\"logprobs\":true,"
            "\"options\":{\"xtc_threshold\":0.25,\"top_logprobs\":5}}";
        TriPiJson *jo = tripi_json_parse(oll_top_x2, strlen(oll_top_x2));
        CHECK(jo != NULL, "parse oll_top_x2");
        CHECK(tripi_gen_compat_parse_ollama(jo, true, &dense_info, NULL, NULL, 0, &ro, &eo) == 0,
              "ollama top-level X2 + split logprobs failed: %s (%s)", eo.param, eo.message);
        CHECK(fabsf(ro.opts.dry_multiplier - 1.4f) < 1e-6f &&
              fabsf(ro.opts.dry_base - 1.8f) < 1e-6f &&
              ro.opts.dry_allowed_length == 3 &&
              fabsf(ro.opts.xtc_probability - 0.5f) < 1e-6f &&
              fabsf(ro.opts.xtc_threshold - 0.25f) < 1e-6f &&
              ro.opts.logprobs && ro.opts.top_logprobs == 5,
              "ollama top-level X2 / split logprobs values mismatch");
        tripi_gen_compat_result_free(&ro);
        tripi_json_free(jo);

        /* Reverse split: options.logprobs=true + top-level top_logprobs=4 + top-level mirostat */
        const char *oll_top_mir =
            "{\"mirostat_tau\":3.5,\"mirostat_eta\":0.2,\"top_logprobs\":4,"
            "\"options\":{\"logprobs\":true}}";
        jo = tripi_json_parse(oll_top_mir, strlen(oll_top_mir));
        CHECK(tripi_gen_compat_parse_ollama(jo, false, &dense_info, NULL, NULL, 0, &ro, &eo) == 0,
              "ollama top-level mirostat + reverse split logprobs failed: %s (%s)", eo.param, eo.message);
        CHECK(ro.opts.mirostat_mode == 2 && fabsf(ro.opts.mirostat_tau - 3.5f) < 1e-6f &&
              fabsf(ro.opts.mirostat_eta - 0.2f) < 1e-6f &&
              ro.opts.logprobs && ro.opts.top_logprobs == 4,
              "ollama top-level mirostat values mismatch");
        tripi_gen_compat_result_free(&ro);
        tripi_json_free(jo);

        /* Invalid cross-level cases must still reject with exact param name */
        const char *bad_oll_lp = "{\"options\":{\"top_logprobs\":5}}";
        jo = tripi_json_parse(bad_oll_lp, strlen(bad_oll_lp));
        CHECK(tripi_gen_compat_parse_ollama(jo, true, &dense_info, NULL, NULL, 0, &ro, &eo) != 0 &&
              eo.http_status == 400 && strcmp(eo.param, "options.top_logprobs") == 0,
              "expected options.top_logprobs rejection without logprobs=true");
        tripi_json_free(jo);

        const char *bad_oll_xtc = "{\"xtc_probability\":0.5,\"options\":{\"xtc_threshold\":0.0}}";
        jo = tripi_json_parse(bad_oll_xtc, strlen(bad_oll_xtc));
        CHECK(tripi_gen_compat_parse_ollama(jo, true, &dense_info, NULL, NULL, 0, &ro, &eo) != 0 &&
              eo.http_status == 400 && strcmp(eo.param, "xtc_threshold") == 0,
              "expected cross-level xtc_threshold=0 rejection");
        tripi_json_free(jo);

        const char *bad_oll_mut = "{\"mirostat_mode\":2,\"options\":{\"xtc_probability\":0.5}}";
        jo = tripi_json_parse(bad_oll_mut, strlen(bad_oll_mut));
        CHECK(tripi_gen_compat_parse_ollama(jo, true, &dense_info, NULL, NULL, 0, &ro, &eo) != 0 &&
              eo.http_status == 400 && strcmp(eo.param, "mirostat_mode") == 0,
              "expected cross-level XTC+Mirostat mutual exclusion rejection");
        tripi_json_free(jo);
    }

    /* 3e. Programmatic capability matrix JSON (snprintf overflow + structure checks) */
    size_t req_len = tripi_gen_compat_matrix_json(NULL, 0u);
    CHECK(req_len > 400u, "matrix JSON too short (%zu)", req_len);
    char tiny[32];
    size_t req_len2 = tripi_gen_compat_matrix_json(tiny, sizeof(tiny));
    CHECK(req_len2 == req_len && tiny[sizeof(tiny) - 1u] == '\0', "snprintf truncation semantics");
    char *mat = (char *)malloc(req_len + 1u);
    CHECK(mat != NULL, "oom matrix");
    CHECK(tripi_gen_compat_matrix_json(mat, req_len + 1u) == req_len, "full matrix len");

    TriPiJson *jm = tripi_json_parse(mat, req_len);
    CHECK(jm && jm->type == TRIPI_JSON_OBJECT, "matrix JSON must parse cleanly");
    const TriPiJson *jsurf = tripi_json_get(jm, "surfaces");
    const TriPiJson *jfams = tripi_json_get(jm, "families");
    CHECK(jsurf && tripi_json_get(jsurf, "cli") && tripi_json_get(jsurf, "c_abi") &&
          tripi_json_get(jsurf, "openai") && tripi_json_get(jsurf, "ollama"),
          "matrix missing surface entry");
    CHECK(jfams && jfams->type == TRIPI_JSON_ARRAY && jfams->v.arr.len == 8u,
          "matrix expected 8 families, got %zu", jfams ? jfams->v.arr.len : 0u);
    bool saw_flung = false, saw_dense = false, saw_pixel = false;
    for (size_t i = 0u; i < jfams->v.arr.len; i++) {
        const TriPiJson *f = jfams->v.arr.items[i];
        const char *name = tripi_json_get_str(f, "family", "");
        if (strcmp(name, "flung") == 0) {
            saw_flung = true;
            CHECK(!tripi_json_get_bool(f, "strict_mask", true), "flung strict_mask must be false");
            CHECK(!tripi_json_get_bool(f, "logprobs", true), "flung logprobs must be false");
            CHECK(!tripi_json_get_bool(f, "pre_rank_transforms", true), "flung pre_rank_transforms must be false");
        } else if (strcmp(name, "dense") == 0) {
            saw_dense = true;
            CHECK(tripi_json_get_bool(f, "strict_mask", false), "dense strict_mask must be true");
            CHECK(tripi_json_get_bool(f, "logprobs", false), "dense logprobs must be true");
        } else if (strcmp(name, "pixellm") == 0) {
            saw_pixel = true;
            CHECK(tripi_json_get_bool(f, "strict_mask", false), "pixellm strict_mask must be true");
            CHECK(tripi_json_get_bool(f, "logprobs", false), "pixellm logprobs must be true");
        }
    }
    CHECK(saw_flung && saw_dense && saw_pixel, "matrix missing expected families");
    tripi_json_free(jm);
    free(mat);
}

/* ============================================================================
 * Suite 4: OpenAI Logprobs JSON Formatter (UTF-8 Fragments & Stop Stripping)
 * ============================================================================ */

static void run_suite4_openai_logprobs_utf8_and_stops(TriPiTokenizer *tok) {
    printf("  [Suite 4] OpenAI logprobs JSON (UTF-8 split tokens, lone bytes, stop strip)...\n");

    SynBackend bk;
    memset(&bk, 0, sizeof(bk));
    bk.profile = SYN_PROFILE_SCRIPTED;
    /* Prompt len = 1 ('>'), so generation steps start at pos = 1 (idx 0):
     * Step 0: 'H'
     * Step 1: 0xE2  \
     * Step 2: 0x82   |-> 3-byte UTF-8 '€' (E2 82 AC) split across 3 tokens!
     * Step 3: 0xAC  /
     * Step 4: TOK_EXTRA_EMO_HI (F0 9F) \-> 4-byte UTF-8 '😀' (F0 9F 98 80) split across 2 tokens!
     * Step 5: TOK_EXTRA_EMO_LO (98 80) /
     * Step 6: '!'
     * Step 7: TOK_EXTRA_STOP ("STOP") -> stripped by stop sequence!
     * Step 8: 'Q' (never reached!) */
    const int32_t script[] = {
        'H', 0xE2, 0x82, 0xAC, TOK_EXTRA_EMO_HI, TOK_EXTRA_EMO_LO, '!', TOK_EXTRA_STOP, 'Q'
    };
    memcpy(bk.script, script, sizeof(script));
    bk.script_len = (int)(sizeof(script) / sizeof(script[0]));

    TriPiEngine *eng = create_syn_engine(tok, &bk);
    TriPiGenParams gp;
    TriPiReqOptions opts;
    tripi_gen_params_default(&gp);
    tripi_req_opts_init_default(&opts);
    gp.max_new     = 12;
    gp.temperature = 0.0f;
    const char *stops[] = { "STOP" };
    gp.stop_strings     = stops;
    gp.n_stop_strings   = 1;

    TriPiOpenAiLogprobsBuf lpb;
    tripi_openai_logprobs_init(&lpb);
    opts.logprobs          = true;
    opts.top_logprobs      = 3;
    opts.logprob_sink      = tripi_openai_logprobs_sink_cb;
    opts.logprob_sink_user = &lpb;

    TextCapture txt;
    memset(&txt, 0, sizeof(txt));
    int32_t prompt[1] = { '>' };
    int32_t *gen_ids = NULL;
    int n_gen = 0;
    TriPiGenStats st;
    CHECK(tripi_engine_generate_ids_opts(eng, prompt, 1, &gp, &opts,
                                         capture_tok_cb, &txt, &gen_ids, &n_gen, &st) == 0,
          "suite4 generate failed");
    CHECK(strcmp(st.finish_reason, "stop") == 0, "expected finish_reason=stop, got %s", st.finish_reason);

    const char expected_utf8[] = "H\xE2\x82\xAC\xF0\x9F\x98\x80!";
    CHECK(txt.len == sizeof(expected_utf8) - 1u &&
          memcmp(txt.buf, expected_utf8, txt.len) == 0,
          "decoded text mismatch: len=%zu", txt.len);
    CHECK(lpb.count == 7u, "expected 7 logprob entries (STOP stripped), got %zu", lpb.count);

    /* Non-streaming JSON formatting + parse verification */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    tripi_openai_logprobs_format_nonstream(&jb, &lpb);
    TriPiJson *jlp = tripi_json_parse(jb.buf, jb.len);
    CHECK(jlp && jlp->type == TRIPI_JSON_OBJECT, "non-stream logprobs JSON invalid: %s", jb.buf);
    const TriPiJson *jcontent = tripi_json_get(jlp, "content");
    CHECK(jcontent && jcontent->type == TRIPI_JSON_ARRAY && jcontent->v.arr.len == 7u,
          "content array len mismatch");

    /* Reconstruct raw bytes across all 7 content[].bytes[] arrays and prove 100% byte equality! */
    uint8_t recon[64];
    size_t recon_len = 0u;
    for (size_t i = 0u; i < jcontent->v.arr.len; i++) {
        const TriPiJson *item = jcontent->v.arr.items[i];
        CHECK(tripi_json_get(item, "token") != NULL, "missing token");
        CHECK(tripi_json_get(item, "logprob") != NULL, "missing logprob");
        const TriPiJson *jbytes = tripi_json_get(item, "bytes");
        const TriPiJson *jtop   = tripi_json_get(item, "top_logprobs");
        CHECK(jbytes && jbytes->type == TRIPI_JSON_ARRAY && jbytes->v.arr.len > 0u, "missing bytes[]");
        CHECK(jtop && jtop->type == TRIPI_JSON_ARRAY && jtop->v.arr.len == 3u, "expected 3 top_logprobs");
        for (size_t b = 0u; b < jbytes->v.arr.len; b++) {
            int64_t bv = (int64_t)jbytes->v.arr.items[b]->v.num;
            CHECK(bv >= 0 && bv <= 255, "byte out of 0..255");
            recon[recon_len++] = (uint8_t)bv;
        }
    }
    CHECK(recon_len == sizeof(expected_utf8) - 1u &&
          memcmp(recon, expected_utf8, recon_len) == 0,
          "concatenated bytes[] != exact stripped UTF-8 output");

    /* Verify partial UTF-8 fragment (item 1 = lone 0xE2) carries exact byte [226] and valid U+FFFD token */
    const TriPiJson *frag = jcontent->v.arr.items[1];
    const char *frag_tok = tripi_json_get_str(frag, "token", "");
    CHECK(strcmp(frag_tok, "\xEF\xBF\xBD") == 0, "lone 0xE2 should format token as U+FFFD");
    const TriPiJson *frag_b = tripi_json_get(frag, "bytes");
    CHECK(frag_b->v.arr.len == 1u && (int)frag_b->v.arr.items[0]->v.num == 0xE2,
          "lone 0xE2 raw byte must be 226");

    /* Streaming chunk slices: empty -> null; non-empty slice -> valid {"content":[...]} */
    TriPiJsonBuf sjb;
    tripi_jb_init(&sjb, 512u);
    tripi_openai_logprobs_format_stream_slice(&sjb, &lpb, 0u, 0u);
    CHECK(strcmp(sjb.buf, "null") == 0, "empty stream chunk must be null");
    tripi_jb_free(&sjb);

    tripi_jb_init(&sjb, 512u);
    tripi_openai_logprobs_format_stream_slice(&sjb, &lpb, 4u, 2u); /* EMO_HI + EMO_LO */
    TriPiJson *js = tripi_json_parse(sjb.buf, sjb.len);
    CHECK(js && js->type == TRIPI_JSON_OBJECT, "stream slice invalid JSON");
    const TriPiJson *jsc = tripi_json_get(js, "content");
    CHECK(jsc && jsc->v.arr.len == 2u, "stream slice len != 2");
    tripi_json_free(js);
    tripi_jb_free(&sjb);

    /* Post-hoc stop trimming across token boundary: trim trailing 5 bytes ("😀!") */
    size_t trimmed = tripi_openai_logprobs_trim_trailing_bytes(&lpb, 5u);
    CHECK(trimmed == 5u && lpb.count == 4u, "trim trailing 5 bytes -> count=4 (got %zu, trimmed %zu)",
          lpb.count, trimmed);

    tripi_json_free(jlp);
    tripi_jb_free(&jb);
    tripi_openai_logprobs_free(&lpb);
    tripi_req_opts_destroy(&opts);
    free(gen_ids);
    destroy_syn_engine(eng);
}

/* ============================================================================
 * Suite 5: E5 Strict JSON Schema/GBNF/Regex, Constrained Tool Args, X2 Samplers,
 *          Sparse Top-K Fast Path & Opt-In TRIPI_SPEC_VERIFY_EX=1
 * ============================================================================ */

static void run_suite5_e5_grammar_and_x2_wiring(TriPiTokenizer *tok) {
    printf("  [Suite 5] E5 strict JSON/GBNF/Regex/Tools + X2 samplers + sparse top-k + spec_verify_ex...\n");

    SynBackend bk;
    memset(&bk, 0, sizeof(bk));
    bk.profile = SYN_PROFILE_JSON_BIAS;
    TriPiEngine *eng = create_syn_engine(tok, &bk);
    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);
    int32_t prompt[3] = { 'g', 'o', ':' };

    /* 5a. Strict OpenAI json_schema -> valid JSON + finish_reason="stop", and exhaustion -> "incomplete" */
    const char *strict_req =
        "{"
        "\"max_tokens\":48,\"temperature\":0.0,"
        "\"response_format\":{"
        "  \"type\":\"json_schema\","
        "  \"json_schema\":{"
        "    \"name\":\"status\","
        "    \"strict\":true,"
        "    \"schema\":{"
        "      \"type\":\"object\","
        "      \"properties\":{\"ok\":{\"type\":\"boolean\"},\"n\":{\"type\":\"integer\"}},"
        "      \"required\":[\"ok\",\"n\"],"
        "      \"additionalProperties\":false"
        "    }"
        "  }"
        "}}";
    {
        TriPiJson *j = tripi_json_parse(strict_req, strlen(strict_req));
        TriPiGenCompatResult r;
        TriPiGenCompatError err;
        CHECK(tripi_gen_compat_parse_openai(j, true, &info, NULL, NULL, 0, &r, &err) == 0,
              "strict json_schema parse failed: %s", err.message);
        CHECK(r.opts.constraint_strict && r.opts.constraint_kind == TRIPI_CONSTRAINT_JSON_SCHEMA,
              "strict constraint not set");

        TextCapture cap;
        memset(&cap, 0, sizeof(cap));
        int32_t *ids = NULL;
        int n = 0;
        TriPiGenStats st;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &r.gp, &r.opts,
                                             capture_tok_cb, &cap, &ids, &n, &st) == 0,
              "strict json_schema gen failed");
        CHECK(strcmp(st.finish_reason, "stop") == 0,
              "strict json_schema finish_reason=%s text=%s", st.finish_reason, cap.buf);
        TriPiJson *parsed = tripi_json_parse(cap.buf, cap.len);
        CHECK(parsed && parsed->type == TRIPI_JSON_OBJECT, "output not valid JSON object: %s", cap.buf);
        const TriPiJson *jok = tripi_json_get(parsed, "ok");
        const TriPiJson *jn  = tripi_json_get(parsed, "n");
        CHECK(jok && jok->type == TRIPI_JSON_BOOL, "missing boolean 'ok': %s", cap.buf);
        CHECK(jn && jn->type == TRIPI_JSON_NUMBER, "missing integer 'n': %s", cap.buf);
        tripi_json_free(parsed);
        free(ids);

        /* Exhaust max_tokens early -> MUST emit TRIPI_FINISH_GRAMMAR_INCOMPLETE ("incomplete")! */
        r.gp.max_new = 3;
        memset(&cap, 0, sizeof(cap));
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &r.gp, &r.opts,
                                             capture_tok_cb, &cap, &ids, &n, &st) == 0,
              "strict json_schema short gen failed");
        CHECK(strcmp(st.finish_reason, TRIPI_FINISH_GRAMMAR_INCOMPLETE) == 0,
              "expected finish_reason='incomplete', got '%s' (text=%s)", st.finish_reason, cap.buf);
        CHECK(strcmp(tripi_gen_compat_finish_reason_str(st.finish_reason, false), "incomplete") == 0,
              "compat finish_reason must preserve incomplete");
        free(ids);
        tripi_gen_compat_result_free(&r);
        tripi_json_free(j);
    }

    /* 5b. Prompt-only json_schema (strict: false and strict absent) must NOT enforce grammar mask */
    {
        const char *prompt_only =
            "{\"max_tokens\":4,\"temperature\":0.0,"
            "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{"
            "\"name\":\"x\",\"strict\":false,\"schema\":{\"type\":\"object\"}}}}";
        TriPiJson *j = tripi_json_parse(prompt_only, strlen(prompt_only));
        TriPiGenCompatResult r;
        TriPiGenCompatError err;
        CHECK(tripi_gen_compat_parse_openai(j, true, &info, NULL, NULL, 0, &r, &err) == 0,
              "prompt-only parse failed: %s", err.message);
        CHECK(r.prompt_only_response_format && !r.opts.constraint_strict &&
              r.opts.constraint_kind == TRIPI_CONSTRAINT_NONE,
              "strict:false must stay prompt-only");
        TextCapture cap;
        memset(&cap, 0, sizeof(cap));
        int32_t *ids = NULL; int n = 0; TriPiGenStats st;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &r.gp, &r.opts,
                                             capture_tok_cb, &cap, &ids, &n, &st) == 0,
              "prompt-only gen failed");
        /* Without mask, SYN_PROFILE_JSON_BIAS strongly prefers 'X'! */
        CHECK(cap.len > 0u && cap.buf[0] == 'X', "unmasked prompt-only should generate 'X', got '%s'", cap.buf);
        free(ids);
        tripi_gen_compat_result_free(&r);
        tripi_json_free(j);
    }

    /* 5c. Explicit GBNF & Regex (via OpenAI + Ollama) + impossible stop rejection pre-headers */
    {
        const char *gbnf_req = "{\"max_tokens\":8,\"temperature\":0.0,\"grammar\":\"root ::= \\\"YES\\\" | \\\"NO\\\"\"}";
        TriPiJson *j = tripi_json_parse(gbnf_req, strlen(gbnf_req));
        TriPiGenCompatResult r;
        TriPiGenCompatError err;
        CHECK(tripi_gen_compat_parse_openai(j, true, &info, NULL, NULL, 0, &r, &err) == 0,
              "gbnf parse failed: %s", err.message);
        TextCapture cap;
        memset(&cap, 0, sizeof(cap));
        int32_t *ids = NULL; int n = 0; TriPiGenStats st;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &r.gp, &r.opts,
                                             capture_tok_cb, &cap, &ids, &n, &st) == 0,
              "gbnf gen failed");
        CHECK(strcmp(cap.buf, "YES") == 0 || strcmp(cap.buf, "NO") == 0,
              "gbnf output invalid: '%s'", cap.buf);
        CHECK(strcmp(st.finish_reason, "stop") == 0, "gbnf finish=%s", st.finish_reason);
        free(ids);
        tripi_gen_compat_result_free(&r);
        tripi_json_free(j);

        /* Regex via Ollama + pre-header impossible stop check */
        const char *regex_oll = "{\"regex\":\"[A-Z]{2}-[0-9]{2}\",\"options\":{\"num_predict\":12,\"temperature\":0.0}}";
        j = tripi_json_parse(regex_oll, strlen(regex_oll));
        CHECK(tripi_gen_compat_parse_ollama(j, true, &info, NULL, NULL, 0, &r, &err) == 0,
              "ollama regex parse failed: %s", err.message);
        memset(&cap, 0, sizeof(cap));
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &r.gp, &r.opts,
                                             capture_tok_cb, &cap, &ids, &n, &st) == 0,
              "regex gen failed");
        CHECK(cap.len == 5u && cap.buf[0] >= 'A' && cap.buf[0] <= 'Z' &&
              cap.buf[1] >= 'A' && cap.buf[1] <= 'Z' && cap.buf[2] == '-' &&
              cap.buf[3] >= '0' && cap.buf[3] <= '9' && cap.buf[4] >= '0' && cap.buf[4] <= '9',
              "regex output mismatch: '%s'", cap.buf);
        /* Stop string "-" precludes every valid match of "[A-Z]{2}-[0-9]{2}" -> rejected pre-headers! */
        const char *bad_stops[] = { "-" };
        CHECK(tripi_gen_compat_validate_request(&info, &r.gp, &r.opts,
                                                false, false, false, false,
                                                bad_stops, 1, NULL, &err) != 0,
              "expected stop-conflict rejection");
        CHECK(strcmp(err.param, "stop") == 0, "expected param=stop, got %s", err.param);
        free(ids);
        tripi_gen_compat_result_free(&r);
        tripi_json_free(j);
    }

    /* 5d. Constrained tool arguments (tools[].function.strict: true + forced tool_choice & required) */
    {
        const char *tool_req =
            "{"
            "\"max_tokens\":48,\"temperature\":0.0,"
            "\"tools\":[{"
            "  \"type\":\"function\","
            "  \"function\":{"
            "    \"name\":\"get_weather\","
            "    \"strict\":true,"
            "    \"parameters\":{"
            "      \"type\":\"object\","
            "      \"properties\":{\"city\":{\"type\":\"string\",\"enum\":[\"Paris\"]}},"
            "      \"required\":[\"city\"],"
            "      \"additionalProperties\":false"
            "    }"
            "  }"
            "}],"
            "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}"
            "}";
        TriPiJson *j = tripi_json_parse(tool_req, strlen(tool_req));
        TriPiGenCompatResult r;
        TriPiGenCompatError err;
        CHECK(tripi_gen_compat_parse_openai(j, true, &info, NULL, NULL, 0, &r, &err) == 0,
              "strict tool parse failed: %s", err.message);
        CHECK(r.constraint_origin == TRIPI_COMPAT_CONSTRAINT_STRICT_TOOL_ARGS, "origin != STRICT_TOOL_ARGS");
        CHECK(strcmp(r.constrained_tool_name, "get_weather") == 0, "tool name mismatch");
        TextCapture cap;
        memset(&cap, 0, sizeof(cap));
        int32_t *ids = NULL; int n = 0; TriPiGenStats st;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &r.gp, &r.opts,
                                             capture_tok_cb, &cap, &ids, &n, &st) == 0,
              "strict tool gen failed");
        TriPiJson *jargs = tripi_json_parse(cap.buf, cap.len);
        CHECK(jargs && jargs->type == TRIPI_JSON_OBJECT &&
              strcmp(tripi_json_get_str(jargs, "city", ""), "Paris") == 0,
              "constrained tool args invalid: '%s'", cap.buf);
        tripi_json_free(jargs);
        free(ids);
        tripi_gen_compat_result_free(&r);
        tripi_json_free(j);

        /* Direct helper check: tool_choice="required" across 2 strict tools -> anyOf */
        const char *two_tools =
            "[{\"type\":\"function\",\"function\":{\"name\":\"f1\",\"strict\":true,"
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"f2\",\"strict\":true,"
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"b\":{\"type\":\"boolean\"}},\"required\":[\"b\"]}}}]";
        const char *req_tc = "\"required\"";
        TriPiJson *jt = tripi_json_parse(two_tools, strlen(two_tools));
        TriPiJson *jtc = tripi_json_parse(req_tc, strlen(req_tc));
        char *schema_out = NULL;
        size_t slen = 0u;
        char serr[128] = {0};
        int trc = tripi_prompt_build_tool_grammar_schema(jt, jtc, false, &schema_out, &slen,
                                                         NULL, 0u, serr, sizeof(serr));
        CHECK(trc == 1 && schema_out && strstr(schema_out, "\"anyOf\"") != NULL,
              "required strict tools should synthesize anyOf (rc=%d err=%s)", trc, serr);
        free(schema_out);
        tripi_json_free(jt);
        tripi_json_free(jtc);
    }

    /* 5e. X2 DRY, XTC, Mirostat v2, >64 penalty window & exact sparse top-k fast path */
    {
        bk.profile = SYN_PROFILE_HASH;
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 12;
        gp.temperature = 0.8f;
        gp.top_k       = 32;
        gp.top_p       = 0.95f;
        gp.seed        = 5555ULL;

        /* DRY + penalty_window = 128 (> 64!) */
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.dry_multiplier     = 1.5f;
        opts.dry_base           = 1.75f;
        opts.dry_allowed_length = 2;
        opts.penalty_window     = 128;
        int32_t *ids = NULL; int n = 0; TriPiGenStats st;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &gp, &opts, NULL, NULL, &ids, &n, &st) == 0,
              "X2 DRY + W=128 gen failed");
        CHECK(n == 12, "DRY gen count");
        free(ids);
        tripi_req_opts_destroy(&opts);

        /* XTC */
        tripi_req_opts_init_default(&opts);
        opts.xtc_probability = 1.0f;
        opts.xtc_threshold   = 0.1f;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &gp, &opts, NULL, NULL, &ids, &n, &st) == 0,
              "X2 XTC gen failed");
        CHECK(n == 12, "XTC gen count");
        free(ids);
        tripi_req_opts_destroy(&opts);

        /* Mirostat v2 */
        tripi_req_opts_init_default(&opts);
        opts.mirostat_mode = 2;
        opts.mirostat_tau  = 3.0f;
        opts.mirostat_eta  = 0.1f;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &gp, &opts, NULL, NULL, &ids, &n, &st) == 0,
              "X2 Mirostat v2 gen failed");
        CHECK(n == 12, "Mirostat v2 gen count");
        free(ids);
        tripi_req_opts_destroy(&opts);

        /* Sparse top-k fast path (non-positive bias + presence penalty, bounded top_k=16):
         * must produce bit-identical tokens to full-vocab scan (forced via logprobs=true) */
        TriPiReqOptions sp_opts, full_opts;
        tripi_req_opts_init_default(&sp_opts);
        tripi_req_opts_init_default(&full_opts);
        sp_opts.presence_penalty = 0.6f;
        CHECK(tripi_req_opts_add_logit_bias(&sp_opts, 'A', -2.0f) == 0, "bias -2");
        CHECK(tripi_req_opts_clone(&sp_opts, &full_opts) == 0, "clone full");
        full_opts.logprobs = true; /* Forces full-vocab scan */
        gp.top_k = 16;
        int32_t *ids_sp = NULL, *ids_full = NULL;
        int n_sp = 0, n_full = 0;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &gp, &sp_opts, NULL, NULL, &ids_sp, &n_sp, &st) == 0,
              "sparse top-k gen failed");
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 3, &gp, &full_opts, NULL, NULL, &ids_full, &n_full, &st) == 0,
              "full scan ref failed");
        CHECK(n_sp == n_full && memcmp(ids_sp, ids_full, (size_t)n_sp * sizeof(int32_t)) == 0,
              "sparse top-k fast path diverged from full-vocab scan");
        free(ids_sp);
        free(ids_full);
        tripi_req_opts_destroy(&sp_opts);
        tripi_req_opts_destroy(&full_opts);
    }

    /* 5f. Opt-in TRIPI_SPEC_VERIFY_EX=1 speculative verification: exact parity with plain M=1
     *     under (i) logit_bias + presence_penalty + logprobs and (ii) strict E5 grammar! */
    {
        bk.profile = SYN_PROFILE_REPEAT;
        const int32_t echo_pat[] = { 'a', 'b', 'c', 'd', 'e', 'f', 'a', 'b', 'c', 'd', 'e', 'f' };
        memcpy(bk.prompt_echo, echo_pat, sizeof(echo_pat));
        bk.prompt_echo_len = 6;

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 14;
        gp.temperature = 0.6f;
        gp.top_k       = 16;
        gp.seed        = 424242ULL;
        gp.use_pld     = true;
        gp.pld_policy  = TRIPI_POLICY_ON;
        gp.pld_k       = 4;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.presence_penalty = 0.5f;
        opts.penalty_window   = 96; /* >64 TriPiPenaltyWindow */
        opts.logprobs         = true;
        opts.top_logprobs     = 2;
        CHECK(tripi_req_opts_add_logit_bias(&opts, 'a', 1.25f) == 0, "bias a");

        /* Plain M=1 reference (TRIPI_SPEC_VERIFY_EX unset) */
        unsetenv("TRIPI_SPEC_VERIFY_EX");
        TriPiOpenAiLogprobsBuf lp_plain, lp_spec;
        tripi_openai_logprobs_init(&lp_plain);
        tripi_openai_logprobs_init(&lp_spec);
        opts.logprob_sink      = tripi_openai_logprobs_sink_cb;
        opts.logprob_sink_user = &lp_plain;
        int32_t *ids_plain = NULL, *ids_spec = NULL;
        int n_plain = 0, n_spec = 0;
        TriPiGenStats st_plain, st_spec;
        CHECK(tripi_engine_generate_ids_opts(eng, echo_pat, 12, &gp, &opts, NULL, NULL,
                                             &ids_plain, &n_plain, &st_plain) == 0,
              "plain ref gen failed");
        CHECK(st_plain.drafted == 0, "default path must bypass PLD under bias+logprobs");

        /* Opt-in TRIPI_SPEC_VERIFY_EX=1 */
        setenv("TRIPI_SPEC_VERIFY_EX", "1", 1);
        bk.verify_calls = 0;
        opts.logprob_sink_user = &lp_spec;
        CHECK(tripi_engine_generate_ids_opts(eng, echo_pat, 12, &gp, &opts, NULL, NULL,
                                             &ids_spec, &n_spec, &st_spec) == 0,
              "spec_verify_ex gen failed");
        unsetenv("TRIPI_SPEC_VERIFY_EX");

        CHECK(bk.verify_calls > 0 && st_spec.drafted > 0,
              "TRIPI_SPEC_VERIFY_EX=1 did not run verify_batch (calls=%d drafted=%d)",
              bk.verify_calls, st_spec.drafted);
        CHECK(n_spec == n_plain && memcmp(ids_spec, ids_plain, (size_t)n_plain * sizeof(int32_t)) == 0,
              "TRIPI_SPEC_VERIFY_EX=1 tokens diverged from plain M=1");
        CHECK(lp_spec.count == lp_plain.count, "spec_verify_ex logprob count mismatch");
        for (size_t k = 0u; k < lp_plain.count; k++) {
            CHECK(fabsf(lp_spec.items[k].logprob - lp_plain.items[k].logprob) < 1e-6f,
                  "spec_verify_ex logprob mismatch at %zu", k);
        }

        free(ids_plain);
        free(ids_spec);
        tripi_openai_logprobs_free(&lp_plain);
        tripi_openai_logprobs_free(&lp_spec);
        tripi_req_opts_destroy(&opts);

        /* Also test TRIPI_SPEC_VERIFY_EX=1 with strict E5 grammar hooks (clone/allow/advance/destroy) */
        TriPiReqOptions gopts;
        tripi_req_opts_init_default(&gopts);
        static const char k_rep_regex[] = "[a-f]+";
        CHECK(tripi_req_opts_set_constraint(&gopts, TRIPI_CONSTRAINT_REGEX,
                                            k_rep_regex, sizeof(k_rep_regex) - 1u, true) == 0,
              "set regex constraint");
        gp.max_new     = 10;
        gp.temperature = 0.0f;
        unsetenv("TRIPI_SPEC_VERIFY_EX");
        CHECK(tripi_engine_generate_ids_opts(eng, echo_pat, 12, &gp, &gopts, NULL, NULL,
                                             &ids_plain, &n_plain, &st_plain) == 0,
              "grammar plain ref failed");
        setenv("TRIPI_SPEC_VERIFY_EX", "1", 1);
        bk.verify_calls = 0;
        CHECK(tripi_engine_generate_ids_opts(eng, echo_pat, 12, &gp, &gopts, NULL, NULL,
                                             &ids_spec, &n_spec, &st_spec) == 0,
              "grammar spec_verify_ex failed");
        unsetenv("TRIPI_SPEC_VERIFY_EX");
        CHECK(bk.verify_calls > 0 && st_spec.drafted > 0 && st_spec.accepted > 0,
              "grammar spec_verify_ex expected verified drafts (calls=%d drafted=%d acc=%d)",
              bk.verify_calls, st_spec.drafted, st_spec.accepted);
        CHECK(n_spec == n_plain && memcmp(ids_spec, ids_plain, (size_t)n_plain * sizeof(int32_t)) == 0,
              "grammar spec_verify_ex diverged from plain M=1");
        free(ids_plain);
        free(ids_spec);
        tripi_req_opts_destroy(&gopts);
    }

    destroy_syn_engine(eng);
}

/* ============================================================================
 * Suite 6: P3 `--template jinja` Wiring Through Real `tripi_prompt`
 * ============================================================================ */

static void run_suite6_p3_jinja_prompt_wiring(void) {
    printf("  [Suite 6] P3 --template jinja via tripi_prompt (fixtures, E2 digest, deprecation, MM)...\n");

    size_t q25_len = 0u, q35_mm_len = 0u;
    char *q25_tmpl = read_file_all("tests/host/fixtures/jinja/01_qwen25_chatml_tools.jinja", &q25_len);
    char *q35_mm_tmpl = read_file_all("tests/host/fixtures/jinja/04_qwen35_thinking_off_multimodal.jinja", &q35_mm_len);
    CHECK(q25_tmpl && q25_len > 0u, "failed to load 01_qwen25_chatml_tools.jinja");
    CHECK(q35_mm_tmpl && q35_mm_len > 0u, "failed to load 04_qwen35_thinking_off_multimodal.jinja");

    TriPiTokenizer *tok_q25 = NULL;
    TriPiGguf *g_q25 = build_compat_gguf("qwen2", q25_tmpl, "q25_jinja", &tok_q25);

    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    snprintf(info.arch, sizeof(info.arch), "qwen2");
    info.family = TRIPI_FAMILY_DENSE;
    info.vocab  = tripi_tok_vocab_size(tok_q25);
    info.H      = SYN_H;
    info.tmax   = 4096;
    info.effective_context_window = 4096;

    TriPiPromptModelCtx mctx;
    tripi_prompt_model_ctx_from_info(&info, tok_q25, g_q25, NULL, NULL, NULL,
                                     TRIPI_TOOL_PARSER_AUTO, &mctx);
    CHECK(mctx.chat_template_source != NULL && mctx.chat_template_source_len == q25_len,
          "tripi_prompt_model_ctx_from_info did not preserve raw tokenizer.chat_template");

    /* 6a. Explicit `--template jinja` renders via tripi_jinja & digests into E2 v2 prefix key */
    const char *msgs_s = "[{\"role\":\"user\",\"content\":\"Hello from P2!\"}]";
    TriPiJson *jmsgs = tripi_json_parse(msgs_s, strlen(msgs_s));
    CHECK(jmsgs != NULL, "parse msgs");

    TriPiPromptRequest preq;
    tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
    preq.is_chat           = true;
    preq.jmsgs             = jmsgs;
    preq.template_override = "jinja";
    preq.has_jinja_timestamp = true;
    preq.jinja_unix_timestamp_utc = 1735689600;

    TriPiPromptPrepared prep1, prep2;
    char perr[256] = {0};
    CHECK(tripi_prompt_prepare(&mctx, &preq, &prep1, perr, sizeof(perr)) == 0,
          "--template jinja prepare failed: %s", perr);
    CHECK(prep1.used_jinja_template, "expected used_jinja_template=true");
    CHECK(strncmp(prep1.renderer_digest, "jinja:", 6u) == 0,
          "expected renderer_digest prefix 'jinja:', got '%s'", prep1.renderer_digest);
    CHECK(prep1.jinja_digest_hex[0] != '\0', "missing jinja_digest_hex");
    CHECK(strstr(prep1.rendered_prompt, "<|im_start|>user\nHello from P2!<|im_end|>") != NULL,
          "rendered Jinja output unexpected: %s", prep1.rendered_prompt);

    /* Apply to TriPiReqOptions and verify E2 v2 prefix key changes when tools/options change */
    TriPiReqOptions opts1, opts2;
    tripi_req_opts_init_default(&opts1);
    tripi_req_opts_init_default(&opts2);
    CHECK(tripi_prompt_apply_to_req_opts(&prep1, &opts1) == 0, "apply_to_req_opts 1");
    TriPiKeyIdentity kid1;
    memset(&kid1, 0, sizeof(kid1));
    kid1.template_id = prep1.prefix_id.template_id;
    char key1[TRIPI_SHA256_HEX], key2[TRIPI_SHA256_HEX];
    CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &kid1, &opts1, prep1.prompt_ids, prep1.n_prompt, key1) == 0,
          "hash v2 key1");

    /* Change template options (add a tool) -> renderer_digest and E2 v2 prefix key MUST change! */
    const char *tools_s = "[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"description\":\"Ping\",\"parameters\":{\"type\":\"object\"}}}]";
    TriPiJson *jtools = tripi_json_parse(tools_s, strlen(tools_s));
    preq.jtools = jtools;
    CHECK(tripi_prompt_prepare(&mctx, &preq, &prep2, perr, sizeof(perr)) == 0,
          "--template jinja with tools failed: %s", perr);
    CHECK(strcmp(prep1.renderer_digest, prep2.renderer_digest) != 0,
          "jinja renderer_digest must change when tools option changes");
    CHECK(tripi_prompt_apply_to_req_opts(&prep2, &opts2) == 0, "apply_to_req_opts 2");
    TriPiKeyIdentity kid2;
    memset(&kid2, 0, sizeof(kid2));
    kid2.template_id = prep2.prefix_id.template_id;
    CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &kid2, &opts2, prep1.prompt_ids, prep1.n_prompt, key2) == 0,
          "hash v2 key2");
    CHECK(strcmp(key1, key2) != 0, "E2 v2 prefix key must incorporate jinja digest");
    tripi_prompt_prepared_free(&prep1);
    tripi_prompt_prepared_free(&prep2);
    tripi_req_opts_destroy(&opts1);
    tripi_req_opts_destroy(&opts2);
    tripi_json_free(jtools);
    preq.jtools = NULL;

    /* 6b. Deprecated `--jinja` keeps built-in template AND emits deprecation notice */
    {
        TriPiPromptRequest dep_req;
        tripi_prompt_req_init_default(&dep_req, TRIPI_PROMPT_CLIENT_CLI);
        dep_req.is_chat           = true;
        dep_req.raw_prompt        = "Hello deprecated flag";
        dep_req.raw_prompt_len    = strlen(dep_req.raw_prompt);
        dep_req.legacy_jinja_flag = true;
        TriPiPromptPrepared dep_prep;
        CHECK(tripi_prompt_prepare(&mctx, &dep_req, &dep_prep, perr, sizeof(perr)) == 0,
              "deprecated --jinja failed: %s", perr);
        CHECK(!dep_prep.used_jinja_template, "deprecated --jinja must keep built-in renderer");
        CHECK(dep_prep.jinja_deprecation_notice && dep_prep.jinja_notice[0] != '\0',
              "deprecated --jinja must populate deprecation notice");
        tripi_prompt_prepared_free(&dep_prep);
    }

    /* 6c. Missing template and unsupported Jinja syntax clearly rejected */
    {
        TriPiTokenizer *tok_no = NULL;
        TriPiGguf *g_no = build_compat_gguf("qwen2", NULL, "no_tmpl", &tok_no);
        TriPiPromptModelCtx m_no;
        tripi_prompt_model_ctx_from_info(&info, tok_no, g_no, NULL, NULL, NULL,
                                         TRIPI_TOOL_PARSER_AUTO, &m_no);
        TriPiPromptPrepared bad_prep;
        perr[0] = '\0';
        CHECK(tripi_prompt_prepare(&m_no, &preq, &bad_prep, perr, sizeof(perr)) != 0,
              "missing chat_template must fail under --template jinja");
        CHECK(perr[0] != '\0', "missing chat_template must set error message");
        tripi_tok_free(tok_no);
        tripi_gguf_close(g_no);

        TriPiPromptRequest bad_syn = preq;
        const char *unsup = "{% include 'evil.jinja' %}";
        bad_syn.jinja_template_source     = unsup;
        bad_syn.jinja_template_source_len = strlen(unsup);
        perr[0] = '\0';
        CHECK(tripi_prompt_prepare(&mctx, &bad_syn, &bad_prep, perr, sizeof(perr)) != 0,
              "unsupported jinja syntax must be rejected");
        CHECK(perr[0] != '\0', "unsupported jinja must set error message");
    }

    /* 6d. Multimodal splicing check: string-only template fails explicitly; MM-aware template succeeds */
    {
        const char *mm_msgs_s =
            "[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"/tmp/fake.png\"}},"
            "{\"type\":\"text\",\"text\":\"Describe this\"}"
            "]}]";
        TriPiJson *jmm = tripi_json_parse(mm_msgs_s, strlen(mm_msgs_s));
        CHECK(jmm != NULL, "parse mm_msgs");

        /* String-only Jinja template (treats message.content as string, no iterable check) -> MUST reject! */
        const char *str_only_tmpl =
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content.strip() }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        TriPiPromptRequest mm_req;
        tripi_prompt_req_init_default(&mm_req, TRIPI_PROMPT_CLIENT_OPENAI);
        mm_req.is_chat                   = true;
        mm_req.jmsgs                     = jmm;
        mm_req.template_override         = "jinja";
        mm_req.media_placeholder_only    = true;
        mm_req.jinja_template_source     = str_only_tmpl;
        mm_req.jinja_template_source_len = strlen(str_only_tmpl);

        TriPiPromptPrepared mm_prep;
        perr[0] = '\0';
        CHECK(tripi_prompt_prepare(&mctx, &mm_req, &mm_prep, perr, sizeof(perr)) != 0,
              "string-only jinja template must reject multimodal content parts");
        CHECK(perr[0] != '\0', "multimodal jinja rejection must set clear error");

        /* Multimodal-aware Qwen3.5 fixture template -> MUST succeed and preserve media placeholder! */
        mm_req.jinja_template_source     = q35_mm_tmpl;
        mm_req.jinja_template_source_len = q35_mm_len;
        mm_req.enable_thinking           = false;
        mm_req.enable_thinking_explicit  = true;
        CHECK(tripi_prompt_prepare(&mctx, &mm_req, &mm_prep, perr, sizeof(perr)) == 0,
              "MM-aware jinja fixture failed: %s", perr);
        CHECK(mm_prep.used_jinja_template && mm_prep.has_media, "expected MM jinja prepared");
        CHECK(strstr(mm_prep.rendered_prompt, "<|image_pad|>") != NULL,
              "MM-aware jinja must preserve <|image_pad|>: %s", mm_prep.rendered_prompt);
        tripi_prompt_prepared_free(&mm_prep);
        tripi_json_free(jmm);
    }

    tripi_json_free(jmsgs);
    tripi_tok_free(tok_q25);
    tripi_gguf_close(g_q25);
    free(q25_tmpl);
    free(q35_mm_tmpl);
}

/* ============================================================================
 * Suite 7: H3 Fallback & Grammar Mask Metrics Recording
 * ============================================================================ */

static void run_suite7_h3_metrics(void) {
    printf("  [Suite 7] H3 fallback & grammar mask metrics recording...\n");

    tripi_gen_compat_metrics_reset();

    TriPiMetricsConfig mcfg;
    tripi_metrics_config_default(&mcfg);
    TriPiMetrics *m = tripi_metrics_create(&mcfg);
    CHECK(m != NULL, "tripi_metrics_create");

    TriPiMetricsGuard guard;
    tripi_metrics_guard_begin(&guard, m, "/v1/chat/completions",
                              TRIPI_METRICS_API_OPENAI, "req-p2-001");
    tripi_metrics_guard_set_model(&guard, "qwen3-8b");

    TriPiGenCompatMetricObs obs;
    memset(&obs, 0, sizeof(obs));
    obs.spec_bypassed             = true;
    obs.spec_bypass_reason        = TRIPI_SPEC_BYPASS_STRICT_MASK;
    obs.fallback_plain_steps      = 12u;
    obs.fallback_plain_ms         = 18.5;
    obs.grammar_active            = true;
    obs.grammar_compile_ms        = 2.25;
    obs.grammar_mask_ms           = 0.75;
    obs.grammar_mask_calls        = 12u;
    obs.grammar_mask_cache_hits   = 9u;
    obs.grammar_mask_cache_misses = 3u;

    tripi_gen_compat_record_h3_metrics(m, &guard, &obs);

    /* Verify OTLP span extra attributes populated on guard */
    bool found_bypass = false, found_compile = false, found_mask = false, found_calls = false;
    for (uint32_t i = 0u; i < guard.n_extra_attrs; i++) {
        if (strcmp(guard.extra_attrs[i].key, "gen.spec_bypass_reason") == 0 &&
            strcmp(guard.extra_attrs[i].value, "strict_mask") == 0) found_bypass = true;
        if (strcmp(guard.extra_attrs[i].key, "gen.grammar_compile_ms") == 0) found_compile = true;
        if (strcmp(guard.extra_attrs[i].key, "gen.grammar_mask_ms") == 0) found_mask = true;
        if (strcmp(guard.extra_attrs[i].key, "gen.grammar_mask_calls") == 0 &&
            strcmp(guard.extra_attrs[i].value, "12") == 0) found_calls = true;
    }
    CHECK(found_bypass && found_compile && found_mask && found_calls,
          "guard trace attrs missing (bypass=%d compile=%d mask=%d calls=%d)",
          found_bypass, found_compile, found_mask, found_calls);

    tripi_metrics_guard_finish(&guard, 200, TRIPI_METRICS_TRANSPORT_OK);

    /* Verify Prometheus exposition includes incremented tripi_spec_bypass_total */
    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(m, &snap);
    char prom[32768];
    size_t plen = tripi_metrics_format_prometheus(&snap, prom, sizeof(prom));
    CHECK(plen > 100u && plen < sizeof(prom), "prometheus format failed");
    CHECK(strstr(prom, "tripi_speculation_bypass_total{reason=\"ineligible\"} 1") != NULL,
          "expected tripi_speculation_bypass_total{reason=\"ineligible\"} 1 in Prometheus output");

    /* Verify thread-safe compat metrics summary */
    TriPiGenCompatMetricSummary sum;
    tripi_gen_compat_metrics_snapshot(&sum);
    CHECK(sum.total_fallback_events == 1u && sum.total_fallback_plain_steps == 12u,
          "fallback summary mismatch");
    CHECK(sum.total_grammar_requests == 1u && sum.total_grammar_mask_calls == 12u &&
          sum.total_grammar_mask_cache_hits == 9u && sum.total_grammar_mask_cache_misses == 3u,
          "grammar summary mismatch");

    /* Verify bypass mapping coverage */
    CHECK(tripi_gen_compat_map_bypass_to_h3(TRIPI_SPEC_BYPASS_USER_DISABLED) == TRIPI_METRICS_SPEC_BYPASS_DISABLED, "map disabled");
    CHECK(tripi_gen_compat_map_bypass_to_h3(TRIPI_SPEC_BYPASS_FAMILY_UNSUPPORTED) == TRIPI_METRICS_SPEC_BYPASS_CAPABILITY, "map cap");
    CHECK(tripi_gen_compat_map_bypass_to_h3(TRIPI_SPEC_BYPASS_LOGPROBS_REQUIRED) == TRIPI_METRICS_SPEC_BYPASS_INELIGIBLE, "map inelig");
    CHECK(tripi_gen_compat_map_bypass_to_h3(TRIPI_SPEC_BYPASS_PHASE_CONFLICT) == TRIPI_METRICS_SPEC_BYPASS_POLICY, "map policy");

    tripi_metrics_destroy(m);
}

static void run_suite8_zaya_npu_phase_threads(TriPiTokenizer *tok) {
    printf("Suite 8: Zaya NPU speculative verify phase-thread selection through real tripi_generate.c...\n");
    TriPiRuntime   rt  = { .spawned_threads = 8, .active_threads = 8 };
    TriPiV4Moe     moe = { 0 };
    TriPiNpuMoe    npu = { 0 };
    TriPiZayaHeads zh  = { 0 };

    TriPiEngine *eng = (TriPiEngine *)calloc(1u, sizeof(*eng));
    CHECK(eng != NULL, "oom TriPiEngine for Zaya suite 8");
    snprintf(eng->info.arch, sizeof(eng->info.arch), "zaya1");
    eng->info.family         = TRIPI_FAMILY_MOE;
    eng->info.nl             = 1;
    eng->info.H              = SYN_H;
    eng->info.vocab          = SYN_VOCAB;
    eng->info.tmax           = SYN_MAX_POS;
    eng->info.NE             = 32;
    eng->info.TOPK           = 2;
    eng->info.has_zaya_heads = true;
    eng->info.has_npu        = true;
    eng->cfg.n_threads       = 8;
    eng->req_n_threads       = 8;
    eng->tok                 = tok;
    eng->v4_rt               = &rt;
    eng->v4_moe              = &moe;
    eng->npu_runner          = &npu;
    eng->zaya_heads          = &zh;
    eng->h_buf               = (float *)calloc(SYN_H, sizeof(float));
    eng->x_raw_buf           = (float *)calloc(SYN_H, sizeof(float));
    eng->logits_buf          = (float *)calloc(SYN_VOCAB, sizeof(float));
    eng->spec_hall           = (float *)calloc(17u * SYN_H, sizeof(float));
    CHECK(eng->h_buf && eng->x_raw_buf && eng->logits_buf && eng->spec_hall, "oom zaya scratch");
    pthread_mutex_init(&eng->spec_prior_mu, NULL);
    pthread_mutex_init(&eng->phase_thr_mu, NULL);
    eng->phase_thr_mu_init = true;

    CHECK(tripi_engine_set_phase_threads(eng, 8, 4) == 0, "set phase threads 8/4");

    atomic_store(&g_gc_obs_zaya_pf_thr, 0);
    atomic_store(&g_gc_obs_zaya_ver_thr, 0);
    atomic_store(&g_gc_obs_zaya_ver_calls, 0);
    atomic_store(&g_gc_obs_zaya_head_thr, 0);
    atomic_store(&g_gc_obs_zaya_head_calls, 0);

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.temperature    = 0.0f;
    gp.max_new        = 4;
    gp.zaya_sf_policy = TRIPI_POLICY_ON;

    const int32_t prompt[4] = { (int32_t)'h', (int32_t)'i', (int32_t)'!', (int32_t)' ' };
    int32_t *out_ids = NULL;
    int n_out = 0;
    TriPiGenStats st;
    memset(&st, 0, sizeof(st));

    int grc = tripi_engine_generate_ids(eng, prompt, 4, &gp, NULL, NULL, &out_ids, &n_out, &st);
    CHECK(grc == 0 && n_out == 4, "zaya generate_ids failed (rc=%d n_out=%d)", grc, n_out);
    CHECK(atomic_load(&g_gc_obs_zaya_pf_thr) == 8,
          "zaya prompt prefill must run at 8T (got %d)", atomic_load(&g_gc_obs_zaya_pf_thr));
    CHECK(atomic_load(&g_gc_obs_zaya_ver_calls) >= 1 &&
          atomic_load(&g_gc_obs_zaya_ver_thr) == 4,
          "zaya NPU speculative verify must run at 4T (calls=%d thr=%d)",
          atomic_load(&g_gc_obs_zaya_ver_calls), atomic_load(&g_gc_obs_zaya_ver_thr));
    CHECK(atomic_load(&g_gc_obs_zaya_head_calls) >= 1 &&
          atomic_load(&g_gc_obs_zaya_head_thr) == 4,
          "zaya verify head batch must run at 4T (calls=%d thr=%d)",
          atomic_load(&g_gc_obs_zaya_head_calls), atomic_load(&g_gc_obs_zaya_head_thr));

    free(out_ids);
    free(eng->gen_out_buf);
    free(eng->gen_itl_buf);
    free(eng->gen_pass_ms_buf);
    free(eng->gen_pass_toks_buf);
    free(eng->h_buf);
    free(eng->x_raw_buf);
    free(eng->logits_buf);
    free(eng->spec_hall);
    pthread_mutex_destroy(&eng->spec_prior_mu);
    pthread_mutex_destroy(&eng->phase_thr_mu);
    free(eng);
}

int main(void) {
    printf("=== test_gen_compat_unit (Wave 6 / P2) ===\n");

    TriPiTokenizer *tok = NULL;
    TriPiGguf *g = build_compat_gguf("qwen2", NULL, "main", &tok);

    run_suite1_cross_surface_parity(tok);
    run_suite2_mixed_batches_and_tsan(tok);
    run_suite3_validation_flung_and_matrix();
    run_suite4_openai_logprobs_utf8_and_stops(tok);
    run_suite5_e5_grammar_and_x2_wiring(tok);
    run_suite6_p3_jinja_prompt_wiring();
    run_suite7_h3_metrics();
    run_suite8_zaya_npu_phase_threads(tok);

    tripi_tok_free(tok);
    tripi_gguf_close(g);

    printf("=== test_gen_compat_unit: ALL 8 SUITES PASS ===\n");
    return 0;
}
