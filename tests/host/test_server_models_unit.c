/*
 * test_server_models_unit.c - Host ASan+UBSan+LSan + TSan verification suite for S5
 *                             (Model-Scoped Runtime State, Resolution, Leasing,
 *                              Early-Disconnect Drain, Bodyless MKKV Isolation,
 *                              Non-Forcing Snapshots, S1 Mapping, 32-Model Churn
 *                              Metrics, and Strict Reverse-Order Teardown).
 */
#define _GNU_SOURCE

#include "tripi_embed_static.h"
#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_metrics.h"
#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"
#include "tripi_model_manager.h"
#include "tripi_ollama.h"
#include "tripi_prompt.h"
#include "tripi_req_opts.h"
#include "tripi_scheduler.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"
#include "tripi_server_models.h"
#include "tripi_time.h"
#include "tripi_tokenizer.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

static _Atomic int g_pass = 0;
static _Atomic int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        atomic_fetch_add(&g_pass, 1); \
    } else { \
        fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        atomic_fetch_add(&g_fail, 1); \
    } \
} while (0)

#define REQUIRE(cond, fmt, ...) do { \
    if (cond) { \
        atomic_fetch_add(&g_pass, 1); \
    } else { \
        fprintf(stderr, "FATAL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        atomic_fetch_add(&g_fail, 1); \
        return; \
    } \
} while (0)

/* ============================================================================
 * Portable Multi-Instance Synthetic Engine Seam (100% Thread-Safe / TSan-Clean)
 * ============================================================================ */

enum {
    SYN_VOCAB = 257,
    SYN_H     = 16,
    SYN_SLOTS = 16,
};

typedef struct {
    uint64_t state;
    int32_t  n_pos;
} SynSlot;

typedef struct {
    uint32_t magic;
    int32_t  n_pos;
    uint64_t state;
    uint64_t pad[2];
} SynSlotBlob;

struct TriPiGemma4Runner {
    SynSlot  live;
    SynSlot  slots[SYN_SLOTS];
    int32_t  active_slot;
    int32_t  phys_offset;
    int32_t  rebase_count;
    int32_t  mkkv_injections;
};

typedef struct {
    SynSlot          live;
    SynSlot          slots[SYN_SLOTS];
    int32_t          forced_tok;    /* byte-identity token emitted by this model (e.g. 'A' or 'B') */
    _Atomic int      step_delay_us;
    _Atomic bool     destroyed;
    _Atomic int      active_calls;
    _Atomic uint64_t total_steps;
} SynBackend;

static _Thread_local SynBackend *t_active_syn = NULL;

static void syn_encode_h(uint64_t st, int32_t forced_tok, float h[SYN_H]) {
    for (int i = 0; i < SYN_H - 1; i++) {
        h[i] = (float)((st >> (i * 4)) & 0xFULL);
    }
    h[SYN_H - 1] = (float)forced_tok;
}

static void syn_logits_for_tok(int32_t forced_tok, float out[SYN_VOCAB]) {
    for (int v = 0; v < SYN_VOCAB; v++) out[v] = -50.0f;
    if (forced_tok > 0 && forced_tok < SYN_VOCAB) {
        out[forced_tok] = 50.0f;
    } else {
        out[(int)'X'] = 50.0f;
    }
}

/* Required engine C stubs for tripi_scheduler.c / tripi_generate.c */
void tripi_gen_params_default(TriPiGenParams *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->max_new           = 8;
    p->temperature       = 0.0f;
    p->top_k             = 40;
    p->top_p             = 0.95f;
    p->repeat_penalty    = 1.0f;
    p->seed              = 42ULL;
    p->mtp_k             = 3;
    p->pld_k             = 6;
    p->pld_min_n         = 3;
    p->eagle3_k          = 4;
    p->draft_vocab       = 65536;
    p->mtp_policy        = TRIPI_POLICY_OFF;
    p->pld_policy        = TRIPI_POLICY_OFF;
    p->eagle3_policy     = TRIPI_POLICY_OFF;
    p->drafter_policy    = TRIPI_POLICY_OFF;
    p->zaya_sf_policy    = TRIPI_POLICY_OFF;
    p->flung_stable_stop = -1;
}

void tripi_engine_info(const TriPiEngine *eng, TriPiEngineInfo *out) {
    if (eng && out) *out = eng->info;
}
bool tripi_engine_has_kv_min_pos(const TriPiEngine *eng) { (void)eng; return false; }
bool tripi_engine_has_mkkv_attn_sculpt(const TriPiEngine *eng) { (void)eng; return false; }
int32_t tripi_engine_gemma4_tmax_rope(const TriPiEngine *eng) { (void)eng; return 0; }
const TriPiTokenizer *tripi_engine_tokenizer(const TriPiEngine *eng) { return eng ? eng->tok : NULL; }
TriPiGemma4Runner *tripi_engine_gemma4_runner(TriPiEngine *eng) { return eng ? eng->gemma4_runner : NULL; }
TriPiPixelModel *tripi_engine_pixel_model(TriPiEngine *eng) { return eng ? eng->pixel_model : NULL; }
bool tripi_engine_mtp_enabled(const TriPiEngine *eng, const TriPiGenParams *gp) {
    (void)eng; (void)gp; return false;
}
int tripi_engine_bind_context(const TriPiEngine *eng) {
    t_active_syn = (eng && eng->ops_ctx) ? (SynBackend *)eng->ops_ctx : NULL;
    return 0;
}
void tripi_engine_unbind_context(const TriPiEngine *eng) {
    if (!eng || t_active_syn == (SynBackend *)eng->ops_ctx) t_active_syn = NULL;
}
void tripi_engine_free_family_slots(TriPiEngine *eng) { (void)eng; }
struct TriPiRuntime  *tripi_engine_v4_runtime(TriPiEngine *eng) { return eng ? (struct TriPiRuntime *)eng->ops_ctx : NULL; }
struct TriPiV4Dense  *tripi_engine_v4_dense(TriPiEngine *eng)   { return eng ? (struct TriPiV4Dense *)eng->ops_ctx : NULL; }
struct TriPiV4Moe    *tripi_engine_v4_moe(TriPiEngine *eng)     { return eng ? (struct TriPiV4Moe *)eng->ops_ctx : NULL; }
struct TriPiV4Q4     *tripi_engine_v4_q4(TriPiEngine *eng)      { return eng ? (struct TriPiV4Q4 *)eng->ops_ctx : NULL; }
struct TriPiV4GptOss *tripi_engine_v4_gptoss(TriPiEngine *eng)  { return eng ? (struct TriPiV4GptOss *)eng->ops_ctx : NULL; }
struct TriPiV4Eagle3 *tripi_engine_v4_eagle3(TriPiEngine *eng)  { return eng ? (struct TriPiV4Eagle3 *)eng->ops_ctx : NULL; }

void tripi_engine_reset(TriPiEngine *eng) {
    if (!eng || !eng->ops_ctx) return;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "engine_reset after destroy (UAF)");
    sb->live.state = 0x1122334455667788ULL;
    sb->live.n_pos = 0;
}

void tripi_eng_clear_backend_err(TriPiEngine *eng) { if (eng) eng->last_error = 0; }
int  tripi_eng_check_backend_err(TriPiEngine *eng) { return eng ? eng->last_error : -1; }

int tripi_engine_prefill_embeds_ex(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                   int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    (void)embeds_opt;
    if (!eng || !eng->ops_ctx || !ids || n <= 0) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "prefill after destroy (UAF)");
    atomic_fetch_add(&sb->active_calls, 1);
    if (pos0 == 0) {
        sb->live.state = 0x1122334455667788ULL;
        sb->live.n_pos = 0;
    }
    sb->live.n_pos = pos0 + n;
    float h[SYN_H];
    syn_encode_h(sb->live.state, sb->forced_tok, h);
    if (out_h) memcpy(out_h, h, sizeof(h));
    if (do_head && out_tok) *out_tok = sb->forced_tok;
    atomic_fetch_sub(&sb->active_calls, 1);
    return 0;
}

int tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                            bool do_head, float *out_h, int32_t *out_tok) {
    return tripi_engine_prefill_embeds_ex(eng, ids, NULL, n, pos0, do_head, out_h, out_tok);
}

int tripi_engine_body_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h) {
    (void)tok;
    if (!eng || !eng->ops_ctx) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "body_step after destroy (UAF)");
    atomic_fetch_add(&sb->active_calls, 1);
    int delay = atomic_load(&sb->step_delay_us);
    if (delay > 0) usleep((useconds_t)delay);
    sb->live.n_pos = pos + 1;
    atomic_fetch_add(&sb->total_steps, 1u);
    if (out_h) syn_encode_h(sb->live.state, sb->forced_tok, out_h);
    atomic_fetch_sub(&sb->active_calls, 1);
    return 0;
}

int tripi_engine_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    float h[SYN_H];
    int rc = tripi_engine_body_step_ex(eng, tok, pos, h);
    if (rc != 0) return rc;
    if (out_h) memcpy(out_h, h, sizeof(h));
    if (out_tok) *out_tok = (int32_t)h[SYN_H - 1];
    return 0;
}

int tripi_engine_logits(TriPiEngine *eng, const float *h, float *out_logits) {
    (void)eng;
    if (!h || !out_logits) return -1;
    syn_logits_for_tok((int32_t)h[SYN_H - 1], out_logits);
    return 0;
}

int tripi_engine_save_live_slot(TriPiEngine *eng, int slot_id, int n_pos) {
    if (!eng || !eng->ops_ctx || slot_id < 0 || slot_id >= SYN_SLOTS) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    sb->slots[slot_id] = sb->live;
    sb->slots[slot_id].n_pos = n_pos;
    return 0;
}

int tripi_engine_batch_forward(TriPiEngine *eng, int B, const int *slot_ids, const int *pos0s,
                               const int *lens, const int32_t *flat_ids, int is_verify,
                               int32_t *out_argmax_opt, float *out_h_final_opt) {
    (void)flat_ids;
    if (!eng || !eng->ops_ctx || B <= 0) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "batch_forward after destroy (UAF)");
    atomic_fetch_add(&sb->active_calls, 1);
    int delay = atomic_load(&sb->step_delay_us);
    if (delay > 0) usleep((useconds_t)delay);
    int off = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= SYN_SLOTS) {
            atomic_fetch_sub(&sb->active_calls, 1);
            return -1;
        }
        sb->slots[sid].n_pos = pos0s[b] + lens[b];
        if (is_verify && out_argmax_opt) {
            for (int j = 0; j < lens[b]; j++) out_argmax_opt[off + j] = sb->forced_tok;
        } else {
            if (out_h_final_opt) syn_encode_h(sb->slots[sid].state, sb->forced_tok, out_h_final_opt + (size_t)b * SYN_H);
            if (out_argmax_opt)  out_argmax_opt[b] = sb->forced_tok;
        }
        off += lens[b];
    }
    atomic_fetch_add(&sb->total_steps, 1u);
    atomic_fetch_sub(&sb->active_calls, 1);
    return 0;
}

int tripi_engine_head_batch_argmax(TriPiEngine *eng, const float *h_rows, int M_tok, int32_t *out_ids) {
    (void)eng;
    for (int i = 0; i < M_tok; i++) out_ids[i] = (int32_t)h_rows[(size_t)i * SYN_H + (SYN_H - 1)];
    return 0;
}
int tripi_engine_head_batch_topk(TriPiEngine *eng, const float *h_rows, int M_tok, TriPiHeadTopkReq *reqs) {
    (void)eng; (void)h_rows;
    for (int i = 0; i < M_tok; i++) reqs[i].n_out = 0;
    return 0;
}

/* Unused family stubs required by tripi_scheduler.c / tripi_generate.c */
int tripi_v4_moe_slot_reset(TriPiV4Moe *m, int s) { SynBackend *sb = m ? (SynBackend *)m : t_active_syn; if (!sb || s < 0 || s >= SYN_SLOTS) return -1; sb->slots[s].n_pos = 0; return 0; }
int tripi_v4_moe_slot_copy(TriPiV4Moe *m, int d, int s) { SynBackend *sb = m ? (SynBackend *)m : t_active_syn; if (!sb || d < 0 || d >= SYN_SLOTS || s < 0 || s >= SYN_SLOTS) return -1; sb->slots[d] = sb->slots[s]; return 0; }
size_t tripi_v4_moe_slot_serialized_size(const TriPiV4Moe *m, int s) { (void)m; (void)s; return sizeof(SynSlotBlob); }
int tripi_v4_moe_slot_serialize(const TriPiV4Moe *m, int s, void *buf, size_t cap, size_t *out) {
    const SynBackend *sb = m ? (const SynBackend *)m : t_active_syn;
    if (!sb || s < 0 || s >= SYN_SLOTS || !buf || cap < sizeof(SynSlotBlob)) return -1;
    SynSlotBlob b = { 0x53594E35u, sb->slots[s].n_pos, sb->slots[s].state, {0, 0} };
    memcpy(buf, &b, sizeof(b));
    if (out) *out = sizeof(b);
    return 0;
}
int tripi_v4_moe_slot_deserialize(TriPiV4Moe *m, int s, const void *buf, size_t len, int *out_pos) {
    SynBackend *sb = m ? (SynBackend *)m : t_active_syn;
    if (!sb || s < 0 || s >= SYN_SLOTS || !buf || len != sizeof(SynSlotBlob)) return -1;
    SynSlotBlob b; memcpy(&b, buf, sizeof(b));
    sb->slots[s].n_pos = b.n_pos;
    sb->slots[s].state = b.state;
    if (out_pos) *out_pos = b.n_pos;
    return 0;
}
void tripi_v4_moe_slot_free_all(TriPiV4Moe *m) { (void)m; }
void tripi_gemma4_set_spec_prefill_profile(TriPiGemma4Runner *r, struct TriPiSpecPrefillProfile *p) { (void)r; (void)p; }
int  tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *s) { (void)m; (void)B; (void)s; return 0; }
int  tripi_v4_moe_batch_commit(TriPiV4Moe *m, int B, const int32_t *s, const int32_t *p, const int32_t *a, const int32_t *mv) { (void)m; (void)B; (void)s; (void)p; (void)a; (void)mv; return 0; }
void tripi_v4_moe_snapshot_state(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_restore_state(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_set_next_verify_keep_rows(TriPiV4Moe *m, int k) { (void)m; (void)k; }
int  tripi_eng_moe_verify_batch(TriPiEngine *e, const int32_t *t, int m, int p, int32_t *o, float *h) { (void)e; (void)t; (void)m; (void)p; (void)o; (void)h; return -1; }
void tripi_v4_moe_commit_spec_state(TriPiV4Moe *m, const int32_t *t, int p, int a, int mv) { (void)m; (void)t; (void)p; (void)a; (void)mv; }
static _Atomic int g_sched_pin_caller_calls = 0;
void tripi_runtime_pin_caller(TriPiRuntime *rt) { (void)rt; atomic_fetch_add(&g_sched_pin_caller_calls, 1); }
void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) { (void)rt; }

int tripi_gemma4_inject_mkkv_v2(TriPiGemma4Runner *r, const uint8_t *b, size_t l, int32_t o,
                                TriPiMkkvInjectStats *s, char *e, size_t c) {
    (void)o; (void)e; (void)c;
    if (!r || !b || l == 0u) return -1;
    TriPiMkkvParsed mp;
    if (tripi_mkkv_parse(b, l, &mp, e, c) != 0) return -1;
    r->mkkv_injections++;
    if (s) {
        memset(s, 0, sizeof(*s));
        s->injected_tokens = (int32_t)mp.n_tokens;
    }
    return 0;
}
int tripi_gemma4_prefill(TriPiGemma4Runner *r, const int32_t *i, int n, bool d, bool c, int t,
                         float *a, int *ar, float *ol, int32_t *ot) {
    (void)i; (void)d; (void)c; (void)t; (void)a; (void)ar; (void)ol;
    if (!r) return -1;
    r->live.n_pos += n;
    if (ot) *ot = 'G';
    return 0;
}
int tripi_gemma4_prefill_embeds(TriPiGemma4Runner *r, const float *em, const int32_t *i, int n, bool d,
                                bool c, int t, float *a, int *ar, float *ol, int32_t *ot) {
    (void)em;
    return tripi_gemma4_prefill(r, i, n, d, c, t, a, ar, ol, ot);
}
bool tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r) { (void)r; return false; }
int  tripi_gemma4_prefill_topk(TriPiGemma4Runner *r, const float *e, const int32_t *i, int n, TriPiG4Topk *t) { (void)r; (void)e; (void)i; (void)n; (void)t; return -1; }
int  tripi_gemma4_step(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float *ol, int32_t *ot) {
    (void)t; (void)c; (void)a; (void)ol;
    if (!r) return -1;
    r->live.n_pos++;
    if (ot) *ot = 'G';
    return 0;
}
int  tripi_gemma4_step_topk(TriPiGemma4Runner *r, int32_t t, TriPiG4Topk *tk) { (void)r; (void)t; (void)tk; return -1; }
int  tripi_gemma4_step_penalized(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float rp,
                                 const int32_t *rec, int nr, int32_t *ot) {
    (void)rp; (void)rec; (void)nr;
    return tripi_gemma4_step(r, t, c, a, NULL, ot);
}
int  tripi_gemma4_head_last_topk(TriPiGemma4Runner *r, TriPiG4Topk *tk) { (void)r; (void)tk; return -1; }
int  tripi_gemma4_verify_batch(TriPiGemma4Runner *r, const int32_t *t, int m, int32_t *g, float *a, float *l) { (void)r; (void)t; (void)m; (void)g; (void)a; (void)l; return -1; }
int  tripi_gemma4_verify_batch_penalized(TriPiGemma4Runner *r, const int32_t *t, int m, float rp, const int32_t *rec, int nr, int32_t *g, float *a) { (void)r; (void)t; (void)m; (void)rp; (void)rec; (void)nr; (void)g; (void)a; return -1; }
void tripi_gemma4_commit_pos(TriPiGemma4Runner *r, int n) { (void)r; (void)n; }
void tripi_gemma4_stats(const TriPiGemma4Runner *r, TriPiGemma4Stats *out) { (void)r; if (out) memset(out, 0, sizeof(*out)); }
void tripi_gemma4_reset(TriPiGemma4Runner *r) { if (r) r->live.n_pos = 0; }
int32_t tripi_gemma4_phys_offset(const TriPiGemma4Runner *r) { return r ? r->phys_offset : 0; }
int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r)    { return r ? r->live.n_pos : 0; }
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r){ return r ? r->rebase_count : 0; }
void    tripi_gemma4_slot_detach_active(TriPiGemma4Runner *r){ (void)r; }
int     tripi_gemma4_slot_reset(TriPiGemma4Runner *r, int s) { if (!r || s < 0 || s >= SYN_SLOTS) return -1; r->slots[s].n_pos = 0; return 0; }
int     tripi_gemma4_slot_copy(TriPiGemma4Runner *r, int d, int s) { if (!r || d < 0 || d >= SYN_SLOTS || s < 0 || s >= SYN_SLOTS) return -1; r->slots[d] = r->slots[s]; return 0; }
int     tripi_gemma4_slot_save_live(TriPiGemma4Runner *r, int s) { if (!r || s < 0 || s >= SYN_SLOTS) return -1; r->slots[s] = r->live; return 0; }
int     tripi_gemma4_slot_load_live(TriPiGemma4Runner *r, int s) { if (!r || s < 0 || s >= SYN_SLOTS) return -1; r->live = r->slots[s]; return 0; }

void tripi_stream_get_stats(const TriPiStreamStore *s, TriPiStreamStats *o) { (void)s; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_info(const TriPiNpuMoe *n, TriPiNpuMoeInfo *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_stats(const TriPiNpuMoe *n, TriPiNpuMoeStats *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_npu_moe_is_quarantined(const TriPiNpuMoe *n) { (void)n; return 1; }
int  tripi_dense27b_is_quarantined(const TriPiDense27BRunner *r) { (void)r; return 1; }
void tripi_dense27b_stats(const TriPiDense27BRunner *r, TriPiDense27BStats *o) { (void)r; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_dense27b_prefill(TriPiDense27BRunner *r, const int32_t *i, const float *e, int n, int p, float *x, float *h, float *ha, float *au, int na) { (void)r; (void)i; (void)e; (void)n; (void)p; (void)x; (void)h; (void)ha; (void)au; (void)na; return -1; }
void tripi_drafter_info(const TriPiDrafter *d, TriPiDrafterInfo *o) { (void)d; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_drafter_max_draft(const TriPiDrafter *d) { (void)d; return 0; }
void tripi_drafter_reset(TriPiDrafter *d) { (void)d; }
const float *tripi_drafter_last_probs(const TriPiDrafter *d) { (void)d; return NULL; }
int  tripi_drafter_step_linear(TriPiDrafter *d, const float *a, int na, int cp, int32_t c, int p, int k, int s, int32_t *o) { (void)d; (void)a; (void)na; (void)cp; (void)c; (void)p; (void)k; (void)s; (void)o; return -1; }
int  tripi_drafter_step_linear_timed(TriPiDrafter *d, const float *a, int na, int cp, int32_t c, int p, int k, int s, int32_t *o, double *t0, double *t1, double *t2, double *t3) { (void)d; (void)a; (void)na; (void)cp; (void)c; (void)p; (void)k; (void)s; (void)o; (void)t0; (void)t1; (void)t2; (void)t3; return -1; }
void tripi_flung_gen_params_default(TriPiFlungGenParams *p) { if (p) memset(p, 0, sizeof(*p)); }
int  tripi_flung_generate(TriPiFlung *f, const int32_t *p, int np, const TriPiFlungGenParams *gp, TriPiFlungTokenCb cb, TriPiFlungBlockCb bcb, void *u, int32_t *oi, int cap, int *on, TriPiFlungStats *st) { (void)f; (void)p; (void)np; (void)gp; (void)cb; (void)bcb; (void)u; (void)oi; (void)cap; (void)on; (void)st; return -1; }
void tripi_pixel_gen_params_default(TriPiPixelGenParams *p) { if (p) memset(p, 0, sizeof(*p)); }
TriPiPixelState *tripi_pixel_state_create(const TriPiPixelModel *m) { (void)m; return NULL; }
void tripi_pixel_state_destroy(TriPiPixelState *s) { (void)s; }
int  tripi_pixel_prefill(TriPiPixelModel *m, TriPiPixelState *s, const uint8_t *b, size_t n) { (void)m; (void)s; (void)b; (void)n; return -1; }
int  tripi_pixel_step_batch(TriPiPixelModel *m, TriPiPixelState **s, const TriPiPixelGenParams *p, int B, int *o) { (void)m; (void)s; (void)p; (void)B; (void)o; return -1; }
int  tripi_pixel_generate(TriPiPixelModel *m, TriPiPixelState *s, const uint8_t *b, size_t n, const TriPiPixelGenParams *p, uint8_t *o, size_t oc, TriPiPixelByteCb cb, void *u, TriPiPixelStats *st) { (void)m; (void)s; (void)b; (void)n; (void)p; (void)o; (void)oc; (void)cb; (void)u; (void)st; return -1; }
int32_t tripi_eng_run_q4_head(TriPiEngine *e, const float *h) { (void)e; (void)h; return -1; }
int32_t tripi_eng_run_moe_head(TriPiEngine *e, const float *x, const float *h) { (void)e; (void)x; (void)h; return -1; }
void    tripi_eng_run_moe_head_batch(TriPiEngine *e, const float *h, int m, int32_t *o) { (void)e; (void)h; (void)m; (void)o; }
int     tripi_eng_prefill_moe_hetero(TriPiEngine *e, const int32_t *i, const float *em, int n, int p, bool dh, float *oh, int32_t *ot) { (void)e; (void)i; (void)em; (void)n; (void)p; (void)dh; (void)oh; (void)ot; return -1; }
bool tripi_eng_try_lazy_dense27b_init(TriPiEngine *e) { (void)e; return false; }
bool tripi_eng_try_lazy_npu_init(TriPiEngine *e) { (void)e; return false; }
int  tripi_v4_q4_slot_reset(TriPiV4Q4 *q, int s) { (void)q; (void)s; return -1; }
int  tripi_v4_q4_slot_copy(TriPiV4Q4 *q, int d, int s) { (void)q; (void)d; (void)s; return -1; }
size_t tripi_v4_q4_slot_serialized_size(const TriPiV4Q4 *q, int s) { (void)q; (void)s; return 0; }
int  tripi_v4_q4_slot_serialize(const TriPiV4Q4 *q, int s, void *b, size_t c, size_t *o) { (void)q; (void)s; (void)b; (void)c; (void)o; return -1; }
int  tripi_v4_q4_slot_deserialize(TriPiV4Q4 *q, int s, const void *b, size_t l, int *o) { (void)q; (void)s; (void)b; (void)l; (void)o; return -1; }
void tripi_v4_q4_slot_free_all(TriPiV4Q4 *q) { (void)q; }
int  tripi_v4_q4_batch_snapshot(TriPiV4Q4 *q, int B, const int32_t *s) { (void)q; (void)B; (void)s; return -1; }
int  tripi_v4_q4_batch_commit(TriPiV4Q4 *q, int B, const int32_t *s, const int32_t *p, const int32_t *a, const int32_t *m) { (void)q; (void)B; (void)s; (void)p; (void)a; (void)m; return -1; }
void tripi_v4_q4_snapshot_state(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_restore_state(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_set_next_verify_keep_rows(TriPiV4Q4 *q, int k) { (void)q; (void)k; }
void tripi_v4_q4_verify_batch(TriPiV4Q4 *q, const int32_t *t, int m, int p, int32_t *g, float *h) { (void)q; (void)t; (void)m; (void)p; (void)g; (void)h; }
void tripi_v4_q4_commit_spec_state(TriPiV4Q4 *q, const int32_t *t, int p, int a, int m) { (void)q; (void)t; (void)p; (void)a; (void)m; }
int  tripi_v4_q4_get_aux(const TriPiV4Q4 *q, float *a, int n) { (void)q; (void)a; (void)n; return 0; }
void tripi_v4_q4_get_h_nextn(const TriPiV4Q4 *q, int i, float *h) { (void)q; (void)i; (void)h; }
void tripi_v4_q4_head_batch_slice(TriPiV4Q4 *q, const float *h, int m, int r0, int r1, float *v, int32_t *id) { (void)q; (void)h; (void)m; (void)r0; (void)r1; (void)v; (void)id; }
void tripi_v4_q4_mtp_feed_batch(TriPiV4Q4 *q, const int32_t *t, const float *h, int n, int p) { (void)q; (void)t; (void)h; (void)n; (void)p; }
int32_t tripi_v4_q4_mtp_step(TriPiV4Q4 *q, int32_t t, int p, const float *hi, float *hn, float *hm, int r0, int r1, float *s) { (void)q; (void)t; (void)p; (void)hi; (void)hn; (void)hm; (void)r0; (void)r1; (void)s; return -1; }
int32_t tripi_v4_q4_mtp_step_ex(TriPiV4Q4 *q, int32_t t, int p, const float *hi, float *hn, float *hm, int r0, int r1, float *s, float *mg) { (void)q; (void)t; (void)p; (void)hi; (void)hn; (void)hm; (void)r0; (void)r1; (void)s; (void)mg; return -1; }
void tripi_v4_moe_get_all_h_norm(TriPiV4Moe *m, int n, float *h) { (void)m; (void)n; (void)h; }
int  tripi_v4_moe_get_aux(const TriPiV4Moe *m, float *a, int n) { (void)m; (void)a; (void)n; return 0; }
void tripi_v4_moe_get_loopres_info(const TriPiV4Moe *m, TriPiV4LoopResInfo *out) { (void)m; if (out) memset(out, 0, sizeof(*out)); }
void tripi_v4_moe_get_prof(const TriPiV4Moe *m, TriPiV4MoeProf *out) { (void)m; if (out) memset(out, 0, sizeof(*out)); }
void tripi_v4_moe_head_slice(TriPiV4Moe *m, const float *h, int r0, int r1, float *v, int32_t *id) { (void)m; (void)h; (void)r0; (void)r1; (void)v; (void)id; }
void tripi_v4_moe_mtp_append_kv(TriPiV4Moe *m, const int32_t *t, const float *h, int n, int p) { (void)m; (void)t; (void)h; (void)n; (void)p; }
int32_t tripi_v4_moe_mtp_step(TriPiV4Moe *m, const int32_t *t, const float *h, int n, int p, int dh, float *oh) { (void)m; (void)t; (void)h; (void)n; (void)p; (void)dh; (void)oh; return -1; }
int32_t tripi_v4_moe_prefill(TriPiV4Moe *m, const int32_t *t, int n, int p, float *h, int dh) { (void)m; (void)t; (void)n; (void)p; (void)h; (void)dh; return -1; }
int  tripi_v4_moe_set_solospec_mask(TriPiV4Moe *m, int mode, int n, const uint8_t *b, const int32_t *p, const int32_t *k) { (void)m; (void)mode; (void)n; (void)b; (void)p; (void)k; return 0; }
void tripi_v4_moe_set_zaya_canvas(TriPiV4Moe *m, int c, int z, int f) { (void)m; (void)c; (void)z; (void)f; }
void tripi_v4_moe_zaya_commit_cca(TriPiV4Moe *m, int n) { (void)m; (void)n; }
void tripi_v4_eagle3_encode(TriPiV4Eagle3 *e, const float *f, int n, float *g) { (void)e; (void)f; (void)n; (void)g; }
void tripi_v4_eagle3_feed_batch(TriPiV4Eagle3 *e, const int32_t *t, const float *g, int n, int p) { (void)e; (void)t; (void)g; (void)n; (void)p; }
int32_t tripi_v4_eagle3_step(TriPiV4Eagle3 *e, int32_t t, int p, const float *g, float *h, int r0, int r1, float *s) { (void)e; (void)t; (void)p; (void)g; (void)h; (void)r0; (void)r1; (void)s; return -1; }
int  tripi_v4_gptoss_get_eagle3_feats(const TriPiV4GptOss *go, int r, float *o) { (void)go; (void)r; (void)o; return 0; }
void tripi_v4_gptoss_verify_batch(TriPiV4GptOss *go, const int32_t *t, int m, int p, int32_t *g, float *h) { (void)go; (void)t; (void)m; (void)p; (void)g; (void)h; }
void tripi_zaya_heads_draft(TriPiZayaHeads *z, const float *h, int n, int32_t t, float tp, float th, uint64_t *r, int32_t *o, float *p, double *c, double *m) { (void)z; (void)h; (void)n; (void)t; (void)tp; (void)th; (void)r; (void)o; (void)p; (void)c; (void)m; }

/* ============================================================================
 * Valid MKKV v2 Wire Builder & Static Embedding Table Builder
 * ============================================================================ */

static void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint16_t f32_to_bf16_trunc(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static uint8_t *build_valid_mkkv_v2_blob(uint32_t n_tokens, float seed_bias, size_t *out_len) {
    static const uint16_t lids[4] = { 5, 11, 17, 23 };
    const size_t hd = 512u, nkv = 2u;
    const size_t elems = (size_t)n_tokens * nkv * hd;
    const size_t dlen  = elems * 2u; /* BF16 */
    const size_t total = TRIPI_MKKV_HEADER_BYTES + 4u * (TRIPI_MKKV_V2_DESC_BYTES + 2u * dlen);
    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return NULL;

    size_t pos = 0u;
    memcpy(buf + pos, TRIPI_MKKV_MAGIC, 4u);
    put_u16_le(buf + pos + 4u, TRIPI_MKKV_VERSION_V2);
    buf[pos + 6u] = TRIPI_MKKV_SCOPE_FA_5_11_17_23;
    buf[pos + 7u] = TRIPI_MKKV_QUANT_MIXED_V2;
    put_u16_le(buf + pos + 8u, 0u);
    put_u16_le(buf + pos + 10u, 2u);
    put_u32_le(buf + pos + 12u, n_tokens);
    put_u16_le(buf + pos + 16u, 4u);
    put_u16_le(buf + pos + 18u, 0u);
    pos += TRIPI_MKKV_HEADER_BYTES;

    for (int li = 0; li < 4; li++) {
        put_u16_le(buf + pos + 0u, lids[li]);
        put_u16_le(buf + pos + 2u, (uint16_t)hd);
        buf[pos + 4u] = 1u; /* BF16 */
        buf[pos + 5u] = 0u;
        put_u32_le(buf + pos + 8u, (uint32_t)dlen);
        put_u32_le(buf + pos + 12u, (uint32_t)dlen);
        put_u32_le(buf + pos + 16u, 0u);
        put_u32_le(buf + pos + 20u, 0u);
        pos += TRIPI_MKKV_V2_DESC_BYTES;

        for (size_t e = 0; e < elems; e++) {
            float fk = seed_bias + (float)((int)(e % 13u) - 6) * 0.25f + (float)li * 0.1f;
            put_u16_le(buf + pos + e * 2u, f32_to_bf16_trunc(fk));
            put_u16_le(buf + pos + dlen + e * 2u, f32_to_bf16_trunc(-fk * 0.5f));
        }
        pos += 2u * dlen;
    }
    *out_len = pos;
    return buf;
}

static float *build_embed_table(int32_t vocab, int32_t H) {
    float *tbl = (float *)calloc((size_t)vocab * (size_t)H, sizeof(float));
    if (!tbl) return NULL;
    for (int32_t r = 1; r < vocab; r++) {
        for (int32_t h = 0; h < H; h++) {
            int v = ((r * 29 + h * 13) % 17) - 8;
            if (v == 0) v = 1;
            tbl[(size_t)r * (size_t)H + (size_t)h] = (float)v * 0.25f;
        }
    }
    return tbl;
}

/* ============================================================================
 * Mock Runtime Factory with Teardown Audit & Configurable Failures/Delays
 * ============================================================================ */

typedef struct {
    char                   model_id[64];
    TriPiTeardownEventKind ev;
    size_t                 detail;
} TeardownRecord;

typedef struct {
    pthread_mutex_t mu;
    _Atomic int     default_step_delay_us;
    char            fail_model_id[64];
    _Atomic bool    fail_once;
    _Atomic bool    enable_gemma4_mkkv;
    _Atomic bool    skip_sched_for_churn;
    _Atomic int     load_calls;
    _Atomic int     destroy_aux_calls;
    _Atomic int     destroy_eng_calls;
    float          *embed_tbl;
    int32_t         embed_vocab;
    int32_t         embed_H;
    TeardownRecord  td_log[256];
    size_t          td_count;
} MockFactoryCtx;

static void mock_factory_init(MockFactoryCtx *fc) {
    memset(fc, 0, sizeof(*fc));
    pthread_mutex_init(&fc->mu, NULL);
    fc->embed_vocab = SYN_VOCAB;
    fc->embed_H     = 32;
    fc->embed_tbl   = build_embed_table(fc->embed_vocab, fc->embed_H);
}

static void mock_factory_destroy(MockFactoryCtx *fc) {
    free(fc->embed_tbl);
    fc->embed_tbl = NULL;
    pthread_mutex_destroy(&fc->mu);
}

static int32_t tok_for_model_id(const char *id) {
    if (!id) return 'X';
    if (strcmp(id, "model-a") == 0) return 'A';
    if (strcmp(id, "model-b") == 0) return 'B';
    if (strncmp(id, "g4-", 3) == 0) return 'G';
    return 'A' + (int32_t)(id[strlen(id) - 1u] % 26);
}

static int mock_load_backend(const TriPiCatalogModelSpec *spec, void *dev_handle,
                             TriPiModelRuntime *rt, uint64_t *out_actual_bytes,
                             char *err_buf, size_t err_cap, void *user) {
    (void)dev_handle;
    MockFactoryCtx *fc = (MockFactoryCtx *)user;
    atomic_fetch_add(&fc->load_calls, 1);

    pthread_mutex_lock(&fc->mu);
    bool should_fail = (fc->fail_model_id[0] && strcmp(fc->fail_model_id, spec->id) == 0 &&
                        atomic_load(&fc->fail_once));
    if (should_fail) atomic_store(&fc->fail_once, false);
    pthread_mutex_unlock(&fc->mu);
    if (should_fail) {
        snprintf(err_buf, err_cap, "simulated backend load failure for %s", spec->id);
        return -1;
    }

    if (spec->role == TRIPI_MODEL_ROLE_EMBED) {
        rt->owned_tok = tripi_tok_create_byte_identity("embed-ctx-byte", 256);
        rt->tok       = rt->owned_tok;
        rt->supports_embed_contextual = true;
        rt->embed_is_bidirectional    = (strstr(spec->id, "bert") != NULL ||
                                         strstr(spec->id, "xlmr") != NULL);
        rt->embed_dim = rt->embed_is_bidirectional ? 1024 : 768;
        snprintf(rt->info.arch, sizeof(rt->info.arch), "%s",
                 rt->embed_is_bidirectional ? "xlm-roberta" : "qwen3-embed");
        rt->info.H     = rt->embed_dim;
        rt->info.vocab = SYN_VOCAB;
        rt->info.tmax  = spec->tmax;
        if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
        return 0;
    }

    if (spec->role == TRIPI_MODEL_ROLE_RERANK) {
        rt->owned_tok = tripi_tok_create_byte_identity("rerank-byte", 256);
        rt->tok       = rt->owned_tok;
        rt->supports_rerank = true;
        snprintf(rt->info.arch, sizeof(rt->info.arch), "bge-reranker");
        rt->info.H     = 1024;
        rt->info.vocab = SYN_VOCAB;
        rt->info.tmax  = spec->tmax;
        if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
        return 0;
    }

    if (spec->role == TRIPI_MODEL_ROLE_EMBED_STATIC) {
        rt->owned_tok = tripi_tok_create_byte_identity("embed-byte", 256);
        rt->tok       = rt->owned_tok;
        TriPiEmbedStaticConfig ecfg;
        memset(&ecfg, 0, sizeof(ecfg));
        ecfg.default_dim    = 16;
        ecfg.allowed_dims[0] = 16;
        ecfg.allowed_dims[1] = fc->embed_H;
        ecfg.n_allowed_dims = 2u;
        rt->embed_static = tripi_embed_static_create_borrowed(
            spec->id, rt->tok, (const uint8_t *)fc->embed_tbl,
            (size_t)fc->embed_vocab * (size_t)fc->embed_H * sizeof(float),
            0 /* F32 */, fc->embed_H, fc->embed_vocab, &ecfg, err_buf, err_cap);
        if (!rt->embed_static) {
            tripi_tok_free(rt->owned_tok);
            rt->owned_tok = NULL;
            rt->tok       = NULL;
            return -1;
        }
        snprintf(rt->info.arch, sizeof(rt->info.arch), "embed-static");
        rt->info.H     = fc->embed_H;
        rt->info.vocab = fc->embed_vocab;
        rt->info.tmax  = 256;
        rt->skip_default_sched = true;
        if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
        return 0;
    }

    if (spec->role == TRIPI_MODEL_ROLE_IMAGE) {
        rt->is_anima = true;
        rt->skip_default_sched = true;
        snprintf(rt->info.arch, sizeof(rt->info.arch), "anima-cosmos-2.9b");
        rt->info.tmax = 512;
        if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
        return 0;
    }

    TriPiEngine *eng = (TriPiEngine *)calloc(1u, sizeof(TriPiEngine));
    SynBackend  *sb  = (SynBackend *)calloc(1u, sizeof(SynBackend));
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("syn-byte", 256);
    if (!eng || !sb || !tok) {
        free(eng); free(sb); tripi_tok_free(tok);
        snprintf(err_buf, err_cap, "OOM creating mock engine");
        return -1;
    }
    sb->forced_tok = tok_for_model_id(spec->id);
    atomic_store(&sb->step_delay_us, atomic_load(&fc->default_step_delay_us));
    atomic_store(&sb->destroyed, false);

    eng->tok     = tok;
    eng->ops_ctx = sb;
    eng->h_buf      = (float *)calloc(SYN_H, sizeof(float));
    eng->logits_buf = (float *)calloc(SYN_VOCAB, sizeof(float));
    pthread_mutex_init(&eng->spec_prior_mu, NULL);
    snprintf(eng->info.arch, sizeof(eng->info.arch), "synthetic-cpu");
    snprintf(eng->info.default_template, sizeof(eng->info.default_template), "plain");
    tripi_sha256_bytes_hex(spec->id, strlen(spec->id), eng->info.model_fp);
    tripi_sha256_bytes_hex("syn-tok", 7u, eng->info.tok_fp);
    eng->info.vocab     = SYN_VOCAB;
    eng->info.H         = SYN_H;
    eng->info.nl        = 4;
    eng->info.NH        = 4;
    eng->info.NKV       = 2;
    eng->info.tmax      = spec->tmax > 0 ? spec->tmax : 512;
    eng->info.kv_bytes  = 1024u * 1024u;
    eng->info.can_batch = false;

    bool is_g4 = atomic_load(&fc->enable_gemma4_mkkv) || (strncmp(spec->id, "g4-", 3) == 0);
    bool is_muse = (strncmp(spec->id, "muse-", 5) == 0);
    bool is_moe = (strncmp(spec->id, "moe-", 4) == 0);
    if (is_g4) {
        eng->info.family         = TRIPI_FAMILY_GEMMA4;
        eng->info.global_kv_ring = 512;
        eng->gemma4_runner       = (TriPiGemma4Runner *)calloc(1u, sizeof(TriPiGemma4Runner));
        rt->supports_mkkv        = true;
        snprintf(eng->info.arch, sizeof(eng->info.arch), "gemma4");
    } else if (is_muse) {
        eng->info.family = TRIPI_FAMILY_MOE;
        eng->info.NE     = 0;
        eng->info.nl     = 52;
        eng->info.HD     = 128;
        snprintf(eng->info.arch, sizeof(eng->info.arch), "muse-glimmer");
        /* Leave supports_mkkv unset so server_models auto-enable is exercised. */
    } else if (is_moe) {
        eng->info.family = TRIPI_FAMILY_MOE;
        eng->info.NE     = 8;
        snprintf(eng->info.arch, sizeof(eng->info.arch), "qwen3moe");
    } else {
        eng->info.family = TRIPI_FAMILY_DENSE;
    }

    rt->eng       = eng;
    rt->owned_tok = tok;
    rt->tok       = tok;
    rt->info      = eng->info;
    rt->user_runtime = malloc(64u); /* canary auxiliary resource freed in destroy_aux */
    if (atomic_load(&fc->skip_sched_for_churn)) {
        rt->skip_default_sched = true;
    }
    if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
    return 0;
}

static void mock_destroy_aux(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    (void)spec;
    MockFactoryCtx *fc = (MockFactoryCtx *)user;
    atomic_fetch_add(&fc->destroy_aux_calls, 1);
    if (!rt) return;
    if (rt->embed_static) {
        tripi_embed_static_destroy(rt->embed_static);
        rt->embed_static = NULL;
    }
    if (!rt->eng && rt->owned_tok) {
        tripi_tok_free(rt->owned_tok);
        rt->owned_tok = NULL;
        rt->tok = NULL;
    }
    free(rt->user_runtime);
    rt->user_runtime = NULL;
}

static void mock_destroy_engine(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    (void)spec;
    MockFactoryCtx *fc = (MockFactoryCtx *)user;
    atomic_fetch_add(&fc->destroy_eng_calls, 1);
    if (!rt) return;
    if (rt->eng) {
        SynBackend *sb = (SynBackend *)rt->eng->ops_ctx;
        if (sb) {
            CHECK(atomic_load(&sb->active_calls) == 0,
                  "engine destroyed while active_calls=%d (scheduler not joined!)",
                  atomic_load(&sb->active_calls));
            atomic_store(&sb->destroyed, true);
            free(sb);
        }
        free(rt->eng->gemma4_runner);
        free(rt->eng->h_buf);
        free(rt->eng->logits_buf);
        free(rt->eng->gen_out_buf);
        free(rt->eng->gen_itl_buf);
        free(rt->eng->gen_pass_ms_buf);
        free(rt->eng->gen_pass_toks_buf);
        pthread_mutex_destroy(&rt->eng->spec_prior_mu);
        free(rt->eng);
        rt->eng = NULL;
    }
    if (rt->owned_tok) {
        tripi_tok_free(rt->owned_tok);
        rt->owned_tok = NULL;
        rt->tok = NULL;
    }
}

static void mock_on_teardown_event(const char *model_id, TriPiTeardownEventKind ev,
                                   size_t detail_val, void *user) {
    MockFactoryCtx *fc = (MockFactoryCtx *)user;
    pthread_mutex_lock(&fc->mu);
    if (fc->td_count < sizeof(fc->td_log) / sizeof(fc->td_log[0])) {
        TeardownRecord *r = &fc->td_log[fc->td_count++];
        snprintf(r->model_id, sizeof(r->model_id), "%s", model_id ? model_id : "");
        r->ev     = ev;
        r->detail = detail_val;
    }
    pthread_mutex_unlock(&fc->mu);
}

static TriPiServerRuntimeFactory make_mock_factory(MockFactoryCtx *fc) {
    TriPiServerRuntimeFactory f;
    memset(&f, 0, sizeof(f));
    f.load_backend      = mock_load_backend;
    f.destroy_aux       = mock_destroy_aux;
    f.destroy_engine    = mock_destroy_engine;
    f.on_teardown_event = mock_on_teardown_event;
    f.user              = fc;
    return f;
}

/* ============================================================================
 * Helper: Execute a generation request on a leased TriPiModelRuntime
 * ============================================================================ */

static int run_leased_gen(TriPiModelRuntime *rt, const char *prompt_txt, int max_new,
                          bool stream, const char *tenant_id,
                          char *out_text, size_t out_cap) {
    int32_t *ids = NULL;
    int32_t fallback_id = 'h';
    int32_t n_ids = tripi_tok_encode(rt->tok, prompt_txt, strlen(prompt_txt), 0, false, &ids);
    const int32_t *use_ids = (n_ids > 0 && ids) ? ids : &fallback_id;
    int32_t use_n = (n_ids > 0 && ids) ? n_ids : 1;

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = use_ids;
    sub.n_prompt   = use_n;
    sub.stream     = stream;
    sub.gp         = rt->default_gp;
    if (max_new > 0) sub.gp.max_new = max_new;
    sub.tenant_id  = tenant_id;

    TriPiSchedSubmitStatus st = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &st);
    free(ids);
    if (!sreq) return -1;

    int32_t *gen_ids = NULL;
    int n_gen = 0;
    TriPiGenStats gst;
    memset(&gst, 0, sizeof(gst));
    int rc = tripi_sched_req_wait_done(sreq, &gen_ids, &n_gen, &gst);
    if (rc == 0 && out_text && out_cap > 0u) {
        size_t tlen = 0u;
        char *dec = tripi_tok_decode(rt->tok, gen_ids, n_gen, true, &tlen);
        snprintf(out_text, out_cap, "%s", dec ? dec : "");
        free(dec);
    }
    free(gen_ids);
    tripi_sched_req_release(sreq);
    return rc;
}

/* ============================================================================
 * Group 1 & 2: Two Distinct Models, Same-File Aliases, Non-Forcing Snapshots,
 *              Omission Ambiguity (400) vs Sole Default (200), 404, V1 Embeds
 * ============================================================================ */

static void rm_rf_tmp_dir(const char *path) {
    if (!path || strncmp(path, "/tmp/tripi_s5_", 14u) != 0) return;
    DIR *d = opendir(path);
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            char sub[1024];
            int n = snprintf(sub, sizeof(sub), "%s/%s", path, ent->d_name);
            if (n <= 0 || (size_t)n >= sizeof(sub)) continue;
            struct stat st;
            if (lstat(sub, &st) == 0 && S_ISDIR(st.st_mode)) {
                rm_rf_tmp_dir(sub);
            } else {
                (void)unlink(sub);
            }
        }
        closedir(d);
    }
    (void)rmdir(path);
}

static void test_group1_2_routing_aliases_snapshots_and_embeds(void) {
    fprintf(stderr, "[test_server_models_unit] Group 1 & 2: routing, aliases, snapshots, V1 embeds...\n");
    char ckpt_root[] = "/tmp/tripi_s5_ckpts.XXXXXX";
    REQUIRE(mkdtemp(ckpt_root) != NULL, "mkdtemp ckpt_root failed");

    char cat_json[2048];
    snprintf(cat_json, sizeof(cat_json),
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {"
        "      \"id\": \"model-a\","
        "      \"aliases\": [\"alias-a\"],"
        "      \"model_path\": \"/tmp/tripi_s5_shared_weights.gguf\","
        "      \"checkpoint_dir\": \"%s\","
        "      \"role\": \"chat\","
        "      \"device_policy\": \"cpu\","
        "      \"resident_bytes\": 67108864,"
        "      \"preload\": true,"
        "      \"default_max_tokens\": 4"
        "    },"
        "    {"
        "      \"id\": \"model-b\","
        "      \"aliases\": [\"alias-b\"],"
        "      \"model_path\": \"/tmp/tripi_s5_shared_weights.gguf\","
        "      \"checkpoint_dir\": \"%s\","
        "      \"role\": \"chat\","
        "      \"device_policy\": \"cpu\","
        "      \"resident_bytes\": 67108864,"
        "      \"preload\": false,"
        "      \"default_max_tokens\": 6"
        "    },"
        "    {"
        "      \"id\": \"embed-v1\","
        "      \"aliases\": [\"embed-alias\"],"
        "      \"model_path\": \"/tmp/tripi_s5_embed.gguf\","
        "      \"role\": \"embed_static\","
        "      \"device_policy\": \"cpu\","
        "      \"resident_bytes\": 16777216,"
        "      \"preload\": false"
        "    }"
        "  ]"
        "}", ckpt_root, ckpt_root);

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0,
            "catalog parse failed: %s", err);

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL, "server_models_create failed: %s", err);
    REQUIRE(tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK, "preload failed: %s", err);
    CHECK(atomic_load(&fc.load_calls) == 1, "only preloaded model-a should load (got %d)", atomic_load(&fc.load_calls));

    /* Non-forcing snapshots MUST NOT trigger lazy loads on model-b or embed-v1! */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    CHECK(tripi_server_models_format_openai_list(sm, &jb) == 0, "format_openai_list");
    CHECK(strstr(jb.buf, "\"id\":\"model-a\"") != NULL && strstr(jb.buf, "\"state\":\"READY\"") != NULL,
          "openai_list has READY model-a");
    CHECK(strstr(jb.buf, "\"id\":\"model-b\"") != NULL && strstr(jb.buf, "\"state\":\"EMPTY\"") != NULL,
          "openai_list has EMPTY model-b");
    CHECK(strstr(jb.buf, "\"id\":\"embed-v1\"") != NULL, "openai_list has embed-v1");
    tripi_jb_free(&jb);

    int st = 0;
    tripi_jb_init(&jb, 512u);
    CHECK(tripi_server_models_format_openai_get(sm, "alias-b", &jb, &st, err, sizeof(err)) == 0 && st == 200,
          "openai_get alias-b without loading");
    CHECK(strstr(jb.buf, "\"state\":\"EMPTY\"") != NULL, "alias-b must still be EMPTY");
    tripi_jb_free(&jb);

    tripi_jb_init(&jb, 512u);
    CHECK(tripi_server_models_format_ollama_tags(sm, &jb) == 0, "ollama_tags");
    CHECK(strstr(jb.buf, "\"name\":\"model-a\"") != NULL && strstr(jb.buf, "\"name\":\"model-b\"") != NULL,
          "ollama_tags lists configured models");
    tripi_jb_free(&jb);

    tripi_jb_init(&jb, 512u);
    CHECK(tripi_server_models_format_ollama_ps(sm, &jb) == 0, "ollama_ps");
    CHECK(strstr(jb.buf, "\"name\":\"model-a\"") != NULL && strstr(jb.buf, "\"name\":\"model-b\"") == NULL,
          "ollama_ps lists ONLY loaded READY models: %s", jb.buf);
    tripi_jb_free(&jb);

    tripi_jb_init(&jb, 512u);
    CHECK(tripi_server_models_format_ollama_show(sm, "model-b", &jb, &st, err, sizeof(err)) == 0 && st == 200,
          "ollama_show EMPTY model-b without lazy load");
    tripi_jb_free(&jb);

    CHECK(atomic_load(&fc.load_calls) == 1, "snapshots MUST NEVER lazy-load! loads=%d", atomic_load(&fc.load_calls));

    /* Omission ambiguity (400) for CHAT when both model-a & model-b are compatible */
    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    int http_st = 0;
    CHECK(tripi_server_models_resolve_and_acquire(
              sm, NULL, TRIPI_SRV_OP_CHAT, false, &lease, &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_ERR_AMBIGUOUS && http_st == 400,
          "omitted model with 2 chat models must return 400 AMBIGUOUS (got http=%d)", http_st);

    /* Unknown model -> 404 */
    CHECK(tripi_server_models_resolve_and_acquire(
              sm, "no-such-model", TRIPI_SRV_OP_CHAT, false, &lease, &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_ERR_NOT_FOUND && http_st == 404,
          "unknown model must return 404 (got http=%d)", http_st);

    /* Role incompatibility: generative model-b on EMBED -> 400 WITHOUT lazy-loading model-b! */
    CHECK(tripi_server_models_resolve_and_acquire(
              sm, "model-b", TRIPI_SRV_OP_EMBED, false, &lease, &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_ERR_INCOMPATIBLE && http_st == 400,
          "generative model on /v1/embeddings must return 400 (got http=%d)", http_st);
    CHECK(atomic_load(&fc.load_calls) == 1, "incompatible embed check must NOT lazy-load model-b!");

    /* Sole compatible default: omitted model on EMBED resolves embed-v1 (200) and encodes static vectors! */
    CHECK(tripi_server_models_resolve_and_acquire(
              sm, NULL, TRIPI_SRV_OP_EMBED, false, &lease, &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_OK && http_st == 200,
          "sole compatible default embed-v1 should succeed: %s", err);
    TriPiModelRuntime *ert = tripi_server_models_lease_runtime(&lease);
    REQUIRE(ert != NULL && ert->embed_static != NULL, "embed_static provider missing");
    {
        const char *ebody = "{\"input\":\"hello world\"}";
        int ehttp = 0;
        tripi_jb_init(&jb, 512u);
        TriPiEmbedStatus est = tripi_embed_handle_openai_json(
            ert->embed_static, ert->model_id, TRIPI_EMBED_ROLE_STATIC, false,
            ebody, strlen(ebody), &ehttp, &jb);
        CHECK(est == TRIPI_EMBED_OK && ehttp == 200 && strstr(jb.buf, "\"static\"") != NULL,
              "static OpenAI embed failed (http=%d body=%s)", ehttp, jb.buf);
        tripi_jb_free(&jb);

        const char *obody = "{\"model\":\"embed-v1\",\"input\":\"hello\"}";
        tripi_jb_init(&jb, 512u);
        est = tripi_embed_handle_ollama_json(
            ert->embed_static, ert->model_id, TRIPI_EMBED_ROLE_STATIC, false, 1000,
            obody, strlen(obody), &ehttp, &jb);
        CHECK(est == TRIPI_EMBED_OK && ehttp == 200 && strstr(jb.buf, "\"embedding_role\":\"static\"") != NULL,
              "static Ollama embed failed (http=%d body=%s)", ehttp, jb.buf);
        tripi_jb_free(&jb);
    }
    CHECK(tripi_server_models_release_lease(sm, &lease) == TRIPI_MM_OK, "release embed lease");

    /* Route model-a (via alias-a) and model-b (via alias-b, same file path!): verify distinct outputs,
     * per-model defaults, and namespaced checkpoint dirs! */
    TriPiModelLease la, lb;
    memset(&la, 0, sizeof(la));
    memset(&lb, 0, sizeof(lb));
    CHECK(tripi_server_models_resolve_and_acquire(sm, "alias-a", TRIPI_SRV_OP_CHAT, false, &la, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
          "acquire alias-a failed: %s", err);
    CHECK(tripi_server_models_resolve_and_acquire(sm, "alias-b", TRIPI_SRV_OP_CHAT, false, &lb, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
          "acquire alias-b failed: %s", err);

    TriPiModelRuntime *rta = tripi_server_models_lease_runtime(&la);
    TriPiModelRuntime *rtb = tripi_server_models_lease_runtime(&lb);
    REQUIRE(rta != NULL && rtb != NULL && rta != rtb, "distinct runtimes required for same-file aliases");
    CHECK(rta->default_gp.max_new == 4 && rtb->default_gp.max_new == 6,
          "per-model default_max_tokens mismatch (%d vs %d)", rta->default_gp.max_new, rtb->default_gp.max_new);
    CHECK(strcmp(rta->checkpoint_dir, rtb->checkpoint_dir) != 0 &&
          strstr(rta->checkpoint_dir, "model-a") != NULL &&
          strstr(rtb->checkpoint_dir, "model-b") != NULL,
          "checkpoint dirs must be namespaced per model (%s vs %s)", rta->checkpoint_dir, rtb->checkpoint_dir);

    TriPiPromptModelCtx pca, pcb;
    tripi_server_models_fill_prompt_ctx(rta, &pca);
    tripi_server_models_fill_prompt_ctx(rtb, &pcb);
    CHECK(strcmp(pca.model_namespace, "model-a") == 0 && strcmp(pcb.model_namespace, "model-b") == 0,
          "prompt model_namespace must match canonical model_id");

    char out_a[64] = {0}, out_b[64] = {0};
    CHECK(run_leased_gen(rta, "hi", 0, false, "t1", out_a, sizeof(out_a)) == 0, "gen model-a");
    CHECK(run_leased_gen(rtb, "hi", 0, false, "t1", out_b, sizeof(out_b)) == 0, "gen model-b");
    CHECK(strcmp(out_a, "AAAA") == 0, "expected 'AAAA' from model-a (got '%s')", out_a);
    CHECK(strcmp(out_b, "BBBBBB") == 0, "expected 'BBBBBB' from model-b (got '%s')", out_b);

    CHECK(tripi_server_models_release_lease(sm, &la) == TRIPI_MM_OK, "release la");
    CHECK(tripi_server_models_release_lease(sm, &lb) == TRIPI_MM_OK, "release lb");

    /* Verify legacy -m --alias default snapshot compatibility */
    {
        TriPiLegacyModelOpts lopts;
        tripi_legacy_model_opts_default(&lopts);
        lopts.model_path = "/tmp/tripi_s5_legacy.gguf";
        lopts.alias      = "default";
        TriPiModelCatalog lcat;
        tripi_model_catalog_init(&lcat);
        REQUIRE(tripi_model_catalog_synth_legacy(&lopts, &lcat, err, sizeof(err)) == 0,
                "synth_legacy failed: %s", err);
        TriPiServerModels *lsm = tripi_server_models_create(&lcat, &factory, &cfg, err, sizeof(err));
        tripi_model_catalog_free(&lcat);
        REQUIRE(lsm != NULL, "legacy server_models_create");
        REQUIRE(tripi_server_models_preload(lsm, err, sizeof(err)) == TRIPI_MM_OK, "legacy preload");
        CHECK(tripi_server_models_is_legacy_single(lsm), "must mark is_legacy_single=true");

        /* Omission succeeds on sole default */
        TriPiModelLease ll;
        memset(&ll, 0, sizeof(ll));
        CHECK(tripi_server_models_resolve_and_acquire(lsm, NULL, TRIPI_SRV_OP_CHAT, false, &ll, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
              "legacy omission must resolve sole default");
        CHECK(strcmp(tripi_server_models_lease_runtime(&ll)->model_id, "default") == 0, "legacy id=='default'");
        CHECK(tripi_server_models_release_lease(lsm, &ll) == TRIPI_MM_OK, "release legacy lease");

        tripi_jb_init(&jb, 512u);
        CHECK(tripi_server_models_format_openai_list(lsm, &jb) == 0 &&
              strstr(jb.buf, "\"id\":\"default\"") != NULL &&
              strstr(jb.buf, "\"object\":\"list\"") != NULL,
              "legacy /v1/models format mismatch: %s", jb.buf);
        tripi_jb_free(&jb);

        tripi_server_models_destroy(lsm);
    }

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
    rm_rf_tmp_dir(ckpt_root);
}

/* ============================================================================
 * Group 3: Simultaneous Concurrent Streams Across Both Models (SSE + Ollama)
 * ============================================================================ */

typedef struct {
    TriPiServerModels *sm;
    const char        *model_arg;
    char               expected_ch;
    int                max_new;
    int                rc;
} ConcurrentStreamArg;

static void *concurrent_stream_worker(void *p) {
    ConcurrentStreamArg *a = (ConcurrentStreamArg *)p;
    a->rc = -1;
    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    int http_st = 0;
    char err[192] = {0};
    if (tripi_server_models_resolve_and_acquire(
            a->sm, a->model_arg, TRIPI_SRV_OP_CHAT, false, &lease, &http_st, err, sizeof(err)) != TRIPI_SRV_MODELS_OK) {
        return NULL;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&lease);
    int32_t ids[4] = { 'h', 'i', '!', '\n' };
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = ids;
    sub.n_prompt   = 4;
    sub.stream     = true;
    sub.gp         = rt->default_gp;
    sub.gp.max_new = a->max_new;
    sub.tenant_id  = a->model_arg;

    TriPiSchedSubmitStatus st = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &st);
    if (!sreq) {
        (void)tripi_server_models_release_lease(a->sm, &lease);
        return NULL;
    }

    int count = 0;
    bool all_match = true;
    for (;;) {
        int32_t tid = -1;
        char *piece = NULL;
        size_t plen = 0u;
        int pop = tripi_sched_req_pop_chunk(sreq, &tid, &piece, &plen);
        if (pop > 0) {
            for (size_t i = 0; i < plen; i++) {
                if (piece[i] != a->expected_ch) all_match = false;
                count++;
            }
            free(piece);
        } else if (pop < 0) {
            break;
        } else {
            struct pollfd pfd = { .fd = tripi_sched_req_wake_fd(sreq), .events = POLLIN };
            (void)poll(&pfd, 1, 20);
        }
    }
    TriPiGenStats gst;
    memset(&gst, 0, sizeof(gst));
    int wrc = tripi_sched_req_wait_done(sreq, NULL, NULL, &gst);
    tripi_sched_req_release(sreq);
    (void)tripi_server_models_release_lease(a->sm, &lease);
    if (wrc == 0 && all_match && count == a->max_new) a->rc = 0;
    return NULL;
}

static void test_group3_simultaneous_streams_two_models(void) {
    fprintf(stderr, "[test_server_models_unit] Group 3: simultaneous streams across 2 models...\n");
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {\"id\":\"model-a\",\"aliases\":[\"alias-a\"],\"model_path\":\"/tmp/a.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true},"
        "    {\"id\":\"model-b\",\"aliases\":[\"alias-b\"],\"model_path\":\"/tmp/b.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}"
        "  ]"
        "}";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "parse");

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    atomic_store(&fc.default_step_delay_us, 1500);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL && tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK, "preload");

    ConcurrentStreamArg args[4] = {
        { sm, "model-a", 'A', 10, -1 },
        { sm, "alias-b", 'B', 10, -1 },
        { sm, "alias-a", 'A', 12, -1 },
        { sm, "model-b", 'B', 12, -1 },
    };
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        REQUIRE(pthread_create(&th[i], NULL, concurrent_stream_worker, &args[i]) == 0, "pthread_create");
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].rc == 0, "concurrent stream %d (%s) failed", i, args[i].model_arg);
    }

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

/* ============================================================================
 * Group 4: Failed Publication, Clean Unwind, Recovery & Device Conflict (503)
 * ============================================================================ */

static void test_group4_failed_publication_and_device_conflict(void) {
    fprintf(stderr, "[test_server_models_unit] Group 4: failed publication & device conflict...\n");
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {\"id\":\"flaky-a\",\"model_path\":\"/tmp/fa.gguf\",\"role\":\"chat\",\"device_policy\":\"npu\",\"resident_bytes\":67108864,\"preload\":false},"
        "    {\"id\":\"accel-b\",\"model_path\":\"/tmp/ab.gguf\",\"role\":\"chat\",\"device_policy\":\"npu\",\"resident_bytes\":67108864,\"preload\":false}"
        "  ]"
        "}";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "parse");

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    snprintf(fc.fail_model_id, sizeof(fc.fail_model_id), "flaky-a");
    atomic_store(&fc.fail_once, true);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL, "create");

    /* Attempt 1: load_backend fails -> HTTP 500, zero leaked lease or device reservation! */
    TriPiModelLease l1;
    memset(&l1, 0, sizeof(l1));
    int http_st = 0;
    CHECK(tripi_server_models_resolve_and_acquire(sm, "flaky-a", TRIPI_SRV_OP_CHAT, false, &l1, &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_ERR_LOAD_FAILED && http_st == 500,
          "failed publication must return 500 LOAD_FAILED (got http=%d)", http_st);

    TriPiServerHealthSummary hs;
    tripi_server_models_health_summary(sm, &hs);
    TriPiModelSnapshot fsnap;
    CHECK(tripi_model_manager_snapshot(tripi_server_models_manager(sm), "flaky-a", &fsnap) == TRIPI_MM_OK &&
          fsnap.state == TRIPI_MODEL_STATE_EMPTY && fsnap.fault_count == 1u &&
          hs.total_active_leases == 0u && hs.device_reservations == 0u,
          "failed load must release device reservation and unwind to EMPTY with fault_count=1 "
          "(state=%d fault_count=%llu leases=%u dev=%u)",
          (int)fsnap.state, (unsigned long long)fsnap.fault_count,
          hs.total_active_leases, hs.device_reservations);

    /* Retry load succeeds cleanly after transient failure unwind! */
    CHECK(tripi_server_models_resolve_and_acquire(sm, "flaky-a", TRIPI_SRV_OP_CHAT, false, &l1, &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_OK, "acquire recovered flaky-a failed: %s", err);

    /* While flaky-a holds an active NPU lease, accel-b (also NPU) MUST get 503 UNAVAILABLE! */
    TriPiModelLease l2;
    memset(&l2, 0, sizeof(l2));
    CHECK(tripi_server_models_resolve_and_acquire(sm, "accel-b", TRIPI_SRV_OP_CHAT, false, &l2, &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_ERR_UNAVAILABLE && http_st == 503,
          "NPU device conflict with active lease must return 503 (got http=%d)", http_st);

    /* Release flaky-a lease -> accel-b evicts idle flaky-a via LRU and acquires NPU cleanly! */
    CHECK(tripi_server_models_release_lease(sm, &l1) == TRIPI_MM_OK, "release l1");
    CHECK(tripi_server_models_resolve_and_acquire(sm, "accel-b", TRIPI_SRV_OP_CHAT, false, &l2, &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_OK, "accel-b should evict idle flaky-a and acquire NPU: %s", err);
    CHECK(tripi_server_models_release_lease(sm, &l2) == TRIPI_MM_OK, "release l2");

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

/* ============================================================================
 * Group 5 & 10: Early Client Disconnect Retaining Lease + MKKV Ref Until
 *               Scheduler Completion & Strict Reverse-Order Teardown Audit
 * ============================================================================ */

static void mkkv_rel_cb(void *ctx, void *ref) {
    tripi_mkkv_cache_release((TriPiMkkvCache *)ctx, (TriPiMkkvCacheEntry *)ref);
}

static void detach_cleanup_cb(void *ctx) {
    _Atomic int *flag = (_Atomic int *)ctx;
    atomic_fetch_add(flag, 1);
}

static void test_group5_10_early_disconnect_and_reverse_teardown(void) {
    fprintf(stderr, "[test_server_models_unit] Group 5 & 10: early disconnect drainer & reverse teardown...\n");
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {\"id\":\"g4-teardown\",\"model_path\":\"/tmp/g4t.gguf\",\"role\":\"chat\",\"device_policy\":\"npu\",\"resident_bytes\":67108864,\"preload\":true}"
        "  ]"
        "}";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "parse");

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    atomic_store(&fc.default_step_delay_us, 8000);
    atomic_store(&fc.enable_gemma4_mkkv, true);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL && tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK, "preload");

    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    int http_st = 0;
    REQUIRE(tripi_server_models_resolve_and_acquire(sm, "g4-teardown", TRIPI_SRV_OP_CHAT, false, &lease, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
            "acquire g4-teardown");
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&lease);
    REQUIRE(rt != NULL && rt->mkkv_cache != NULL && rt->sched != NULL, "runtime/mkkv/sched missing");

    /* Store valid MKKV v2 page & retain ref inside an in-flight scheduler request! */
    size_t blen = 0u;
    uint8_t *blob = build_valid_mkkv_v2_blob(4u, 0.5f, &blen);
    REQUIRE(blob != NULL, "build MKKV blob");
    CHECK(tripi_mkkv_cache_put_ex(rt->mkkv_cache, "tenant-a", "page-detach", blob, blen, NULL) == TRIPI_MKKV_CACHE_OK,
          "mkkv put_ex failed");
    free(blob);

    TriPiMkkvCacheEntry *mref = tripi_mkkv_cache_get_ref(rt->mkkv_cache, "tenant-a", "page-detach");
    REQUIRE(mref != NULL, "mkkv get_ref failed");
    CHECK(tripi_mkkv_cache_active_refs(rt->mkkv_cache) == 1u, "active_refs should be 1");

    int32_t ids[4] = { 't', 'e', 's', 't' };
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids          = ids;
    sub.n_prompt            = 4;
    sub.stream              = true;
    sub.gp                  = rt->default_gp;
    sub.gp.max_new          = 32;
    sub.tenant_id           = "tenant-a";
    sub.mkkv_v2_blob        = mref->blob;
    sub.mkkv_v2_len         = mref->len;
    sub.mkkv_v2_ref         = mref;
    sub.mkkv_v2_ref_ctx     = rt->mkkv_cache;
    sub.mkkv_v2_ref_release = mkkv_rel_cb;

    TriPiSchedSubmitStatus sst = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &sst);
    REQUIRE(sreq != NULL, "submit slow MKKV stream failed");
    uint64_t reg_id = tripi_server_models_register_active_req(sm, sreq);

    /* Wait briefly for scheduler to start executing, then simulate early HTTP client disconnect! */
    usleep(12000);
    _Atomic int cleanup_ran = 0;
    CHECK(tripi_server_models_detach_cancelled_op(
              sm, &lease, sreq, reg_id, "client_disconnect", detach_cleanup_cb, &cleanup_ran) == 0,
          "detach_cancelled_op failed");
    CHECK(!lease.active, "caller lease handle must be zeroed after ownership transfer");

    /* Request unload IMMEDIATELY while detached op is draining -> must wait for drainer & tear down
     * in strict reverse lifetime order with MKKV active_refs == 0 and ZERO UAF! */
    CHECK(tripi_model_manager_unload(tripi_server_models_manager(sm), "g4-teardown", 5000u, err, sizeof(err)) == TRIPI_MM_OK,
          "unload after detached disconnect failed: %s", err);
    tripi_server_models_wait_detached_ops(sm);
    CHECK(atomic_load(&cleanup_ran) == 1, "detached cleanup callback must run exactly once");

    /* Group 10: Audit exact strict reverse lifetime teardown sequence! */
    pthread_mutex_lock(&fc.mu);
    int idx_sched_stop = -1, idx_sched_dest = -1, idx_mkkv_drain = -1, idx_mkkv_dest = -1;
    int idx_pfx_dest = -1, idx_aux_dest = -1, idx_eng_dest = -1, idx_dev_rel = -1;
    size_t rem_mkkv_refs = 999u;
    for (size_t i = 0; i < fc.td_count; i++) {
        if (strcmp(fc.td_log[i].model_id, "g4-teardown") != 0) continue;
        switch (fc.td_log[i].ev) {
            case TRIPI_TEARDOWN_SCHED_STOP:        idx_sched_stop = (int)i; break;
            case TRIPI_TEARDOWN_SCHED_DESTROY:     idx_sched_dest = (int)i; break;
            case TRIPI_TEARDOWN_MKKV_REFS_DRAINED: idx_mkkv_drain = (int)i; rem_mkkv_refs = fc.td_log[i].detail; break;
            case TRIPI_TEARDOWN_MKKV_DESTROY:      idx_mkkv_dest  = (int)i; break;
            case TRIPI_TEARDOWN_PREFIX_DESTROY:    idx_pfx_dest   = (int)i; break;
            case TRIPI_TEARDOWN_AUX_DESTROY:       idx_aux_dest   = (int)i; break;
            case TRIPI_TEARDOWN_ENGINE_DESTROY:    idx_eng_dest   = (int)i; break;
            case TRIPI_TEARDOWN_DEVICE_RELEASE:    idx_dev_rel    = (int)i; break;
        }
    }
    pthread_mutex_unlock(&fc.mu);

    CHECK(idx_sched_stop >= 0 && idx_sched_dest > idx_sched_stop &&
          idx_mkkv_drain > idx_sched_dest && rem_mkkv_refs == 0u &&
          idx_mkkv_dest > idx_mkkv_drain &&
          idx_pfx_dest > idx_mkkv_dest &&
          idx_aux_dest > idx_pfx_dest &&
          idx_eng_dest > idx_aux_dest &&
          idx_dev_rel > idx_eng_dest,
          "strict reverse teardown order violated: stop=%d sdest=%d mdrain=%d(rem=%zu) mdest=%d pfx=%d aux=%d eng=%d dev=%d",
          idx_sched_stop, idx_sched_dest, idx_mkkv_drain, rem_mkkv_refs,
          idx_mkkv_dest, idx_pfx_dest, idx_aux_dest, idx_eng_dest, idx_dev_rel);

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

/* ============================================================================
 * Group 6: Unload Requested DURING Active Response (Clean Drain + 503 Guard)
 * ============================================================================ */

typedef struct {
    TriPiServerModels *sm;
    _Atomic bool       in_flight;
    _Atomic bool       done;
    int                rc;
    char               decoded[64];
} ActiveGenArg;

static void *active_gen_thread(void *p) {
    ActiveGenArg *a = (ActiveGenArg *)p;
    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    int http_st = 0;
    char err[128] = {0};
    if (tripi_server_models_resolve_and_acquire(a->sm, "model-a", TRIPI_SRV_OP_CHAT, false, &lease, &http_st, err, sizeof(err)) != TRIPI_SRV_MODELS_OK) {
        a->rc = -1;
        atomic_store(&a->done, true);
        return NULL;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&lease);
    atomic_store(&a->in_flight, true);
    a->rc = run_leased_gen(rt, "hello", 10, false, "t1", a->decoded, sizeof(a->decoded));
    (void)tripi_server_models_release_lease(a->sm, &lease);
    atomic_store(&a->done, true);
    return NULL;
}

typedef struct {
    TriPiServerModels  *sm;
    TriPiModelMgrStatus st;
} UnloadArg;

static void *unload_thread(void *p) {
    UnloadArg *u = (UnloadArg *)p;
    char err[192] = {0};
    u->st = tripi_model_manager_unload(tripi_server_models_manager(u->sm), "model-a", 5000u, err, sizeof(err));
    return NULL;
}

static void test_group6_unload_during_active_response(void) {
    fprintf(stderr, "[test_server_models_unit] Group 6: unload during active response...\n");
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {\"id\":\"model-a\",\"model_path\":\"/tmp/ua.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}"
        "  ]"
        "}";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "parse");

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    atomic_store(&fc.default_step_delay_us, 8000);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL && tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK, "preload");

    ActiveGenArg ga;
    memset(&ga, 0, sizeof(ga));
    ga.sm = sm;
    ga.rc = -1;
    pthread_t t_gen, t_unl;
    REQUIRE(pthread_create(&t_gen, NULL, active_gen_thread, &ga) == 0, "create gen thread");
    while (!atomic_load(&ga.in_flight)) usleep(500);

    UnloadArg ua = { .sm = sm, .st = TRIPI_MM_ERR_INVAL };
    REQUIRE(pthread_create(&t_unl, NULL, unload_thread, &ua) == 0, "create unload thread");

    /* Wait until state becomes DRAINING, then verify new acquires get 503! */
    bool saw_draining = false;
    for (int i = 0; i < 200; i++) {
        TriPiModelSnapshot snap;
        if (tripi_model_manager_snapshot(tripi_server_models_manager(sm), "model-a", &snap) == TRIPI_MM_OK &&
            snap.state == TRIPI_MODEL_STATE_DRAINING) {
            saw_draining = true;
            TriPiModelLease lnew;
            memset(&lnew, 0, sizeof(lnew));
            int hst = 0;
            CHECK(tripi_server_models_resolve_and_acquire(sm, "model-a", TRIPI_SRV_OP_CHAT, false, &lnew, &hst, err, sizeof(err))
                      == TRIPI_SRV_MODELS_ERR_UNAVAILABLE && hst == 503,
                  "acquire during DRAINING must return 503 (got http=%d)", hst);
            break;
        }
        usleep(1000);
    }
    CHECK(saw_draining, "expected to observe DRAINING state while active response ran");

    pthread_join(t_gen, NULL);
    pthread_join(t_unl, NULL);
    CHECK(ga.rc == 0 && strcmp(ga.decoded, "AAAAAAAAAA") == 0,
          "in-flight response must finish cleanly during drain (rc=%d text='%s')", ga.rc, ga.decoded);
    CHECK(ua.st == TRIPI_MM_OK, "unload must succeed after active lease released (st=%d)", (int)ua.st);

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

/* ============================================================================
 * Group 7: MKKV Model & Tenant Isolation + R4 Metadata + Bodyless DELETE
 * ============================================================================ */

typedef struct {
    char handle[68];
    char model[129];
    int  rc;
} DeleteExtractCapture;

static void test_mkkv_del_route_cb(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    DeleteExtractCapture *cap = (DeleteExtractCapture *)ctx;
    char derr[192] = {0};
    cap->rc = tripi_server_models_extract_http_mkkv_delete(
        conn, req, cap->handle, sizeof(cap->handle), cap->model, sizeof(cap->model),
        derr, sizeof(derr));
    (void)tripi_http_conn_send_json(conn, (cap->rc == 0) ? 200 : 400,
                                    (cap->rc == 0) ? "OK" : "Bad Request", "{}", 2u);
}

static void run_http_delete_extract_probe(const char *raw_http, DeleteExtractCapture *out) {
    memset(out, 0, sizeof(*out));
    out->rc = -1;
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return;
    TriPiHttpTransport tp;
    memset(&tp, 0, sizeof(tp));
    tp.max_body_bytes = 65536u;
    tp.stop_efd       = -1;
    TriPiHttpLimits limits;
    tripi_http_limits_default(&limits);
    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);
    tripi_http_router_set_limits(&router, &limits);
    (void)tripi_http_router_add_conn(&router, "DELETE", "/v1/mongrelkv/pages/", true,
                                     TRIPI_HTTP_ROUTE_NONE, test_mkkv_del_route_cb, out);
    ssize_t wn = write(sv[1], raw_http, strlen(raw_http));
    (void)wn;
    (void)shutdown(sv[1], SHUT_WR);

    TriPiHttpConn conn;
    if (tripi_http_conn_init(&conn, &tp, &limits, sv[0]) == 0) {
        (void)tripi_http_conn_dispatch_one(&router, &conn);
        tripi_http_conn_destroy(&conn);
    }
    close(sv[0]);
    char drain[512];
    while (read(sv[1], drain, sizeof(drain)) > 0) {}
    close(sv[1]);
}

static void test_group7_mkkv_isolation_and_bodyless_delete(void) {
    fprintf(stderr, "[test_server_models_unit] Group 7: MKKV model/tenant isolation & bodyless DELETE...\n");
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {\"id\":\"g4-a\",\"model_path\":\"/tmp/g4a.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true},"
        "    {\"id\":\"g4-b\",\"model_path\":\"/tmp/g4b.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":false}"
        "  ]"
        "}";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "parse");

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL && tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK, "preload");
    CHECK(atomic_load(&fc.load_calls) == 1, "only g4-a preloaded");

    /* R4 optional metadata validation on PUT JSON (valid accepted as UNTRUSTED; forged rejected!) */
    {
        const char *good_j = "{\"doc_id\":\"repo/a.c\",\"doc_rev\":\"v1\","
                             "\"compatible_prefix_sha256\":\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"}";
        TriPiJson *jp = tripi_json_parse(good_j, strlen(good_j));
        REQUIRE(jp != NULL, "parse good R4 JSON");
        TriPiMkkvPutMeta pm;
        tripi_mkkv_put_meta_init(&pm);
        CHECK(tripi_mkkv_cache_parse_put_meta_jobj(jp, &pm, err, sizeof(err)) == 0 &&
              pm.provenance_trust == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED &&
              strcmp(pm.doc_id, "repo/a.c") == 0,
              "valid R4 metadata parse failed: %s", err);
        tripi_json_free(jp);

        const char *forged_j = "{\"doc_id\":\"repo/a.c\",\"provenance_trust\":\"server_verified\"}";
        TriPiJson *jf = tripi_json_parse(forged_j, strlen(forged_j));
        REQUIRE(jf != NULL, "parse forged R4 JSON");
        CHECK(tripi_mkkv_cache_parse_put_meta_jobj(jf, &pm, err, sizeof(err)) != 0,
              "forged provenance_trust MUST be rejected");
        tripi_json_free(jf);
    }

    /* Put MKKV page into g4-a under tenant-1 */
    TriPiModelLease la;
    memset(&la, 0, sizeof(la));
    int http_st = 0;
    REQUIRE(tripi_server_models_resolve_and_acquire(sm, "g4-a", TRIPI_SRV_OP_MKKV, false, &la, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK, "acquire g4-a");
    TriPiModelRuntime *rta = tripi_server_models_lease_runtime(&la);
    size_t blen = 0u;
    uint8_t *blob = build_valid_mkkv_v2_blob(4u, 1.0f, &blen);
    REQUIRE(blob != NULL, "blob");
    TriPiMkkvPutMeta pm;
    tripi_mkkv_put_meta_init(&pm);
    CHECK(tripi_mkkv_put_meta_set_client(&pm, "doc/1", "r1",
          "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa") == 0, "set client meta");
    CHECK(tripi_mkkv_cache_put_ex(rta->mkkv_cache, "tenant-1", "shared-h1", blob, blen, &pm) == TRIPI_MKKV_CACHE_OK,
          "put_ex g4-a");
    free(blob);
    CHECK(tripi_server_models_release_lease(sm, &la) == TRIPI_MM_OK, "release la");

    /* Bodyless HTTP DELETE parser tests via real TriPiHttpRouter + TriPiHttpConn over socketpair */
    {
        DeleteExtractCapture cap;
        run_http_delete_extract_probe(
            "DELETE /v1/mongrelkv/pages/shared-h1?model=g4-a HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            &cap);
        CHECK(cap.rc == 0 && strcmp(cap.handle, "shared-h1") == 0 && strcmp(cap.model, "g4-a") == 0,
              "query ?model= extraction failed (rc=%d h='%s' m='%s')", cap.rc, cap.handle, cap.model);

        run_http_delete_extract_probe(
            "DELETE /v1/mongrelkv/pages/shared-h1 HTTP/1.1\r\nHost: localhost\r\nX-TriPi-Model: g4-b\r\nConnection: close\r\n\r\n",
            &cap);
        CHECK(cap.rc == 0 && strcmp(cap.handle, "shared-h1") == 0 && strcmp(cap.model, "g4-b") == 0,
              "X-TriPi-Model header extraction failed (rc=%d h='%s' m='%s')", cap.rc, cap.handle, cap.model);

        /* Conflicting ?model= and X-TriPi-Model -> MUST reject (400)! */
        char h[68] = {0}, m[129] = {0};
        CHECK(tripi_server_models_parse_mkkv_delete_target(
                  "/v1/mongrelkv/pages/shared-h1", "model=g4-a", "g4-b", NULL, 0u,
                  h, sizeof(h), m, sizeof(m), err, sizeof(err)) != 0,
              "conflicting delete model selectors MUST be rejected");

        /* Path /v1/mongrelkv/pages/{model}/{handle} */
        CHECK(tripi_server_models_parse_mkkv_delete_target(
                  "/v1/mongrelkv/pages/g4-a/shared-h1", NULL, NULL, NULL, 0u,
                  h, sizeof(h), m, sizeof(m), err, sizeof(err)) == 0 &&
              strcmp(h, "shared-h1") == 0 && strcmp(m, "g4-a") == 0,
              "path /{model}/{handle} parsing failed");
    }

    /* Delete isolation tests:
     * 1. Omitted model with 2 models -> 400 AMBIGUOUS */
    bool deleted = true;
    char res_mod[129] = {0};
    CHECK(tripi_server_models_delete_mkkv_page(
              sm, NULL, "tenant-1", "shared-h1", &deleted, res_mod, sizeof(res_mod), &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_ERR_AMBIGUOUS && http_st == 400,
          "bodyless delete without model on 2-model server must return 400");

    /* 2. Target EMPTY g4-b -> deleted=false, MUST NOT lazy-load g4-b, MUST NOT search g4-a! */
    CHECK(tripi_server_models_delete_mkkv_page(
              sm, "g4-b", "tenant-1", "shared-h1", &deleted, res_mod, sizeof(res_mod), &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_OK && !deleted && strcmp(res_mod, "g4-b") == 0,
          "delete on EMPTY g4-b must return deleted=false without searching g4-a");
    CHECK(atomic_load(&fc.load_calls) == 1, "delete on EMPTY g4-b MUST NOT trigger lazy load!");

    /* 3. Target g4-a with WRONG tenant (tenant-2) -> deleted=false, tenant-1 untouched! */
    CHECK(tripi_server_models_delete_mkkv_page(
              sm, "g4-a", "tenant-2", "shared-h1", &deleted, res_mod, sizeof(res_mod), &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_OK && !deleted,
          "wrong tenant delete must return deleted=false");

    /* 4. Target g4-a with RIGHT tenant (tenant-1) -> deleted=true, second delete -> false! */
    CHECK(tripi_server_models_delete_mkkv_page(
              sm, "g4-a", "tenant-1", "shared-h1", &deleted, res_mod, sizeof(res_mod), &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_OK && deleted,
          "right model + tenant delete must succeed");
    CHECK(tripi_server_models_delete_mkkv_page(
              sm, "g4-a", "tenant-1", "shared-h1", &deleted, res_mod, sizeof(res_mod), &http_st, err, sizeof(err))
              == TRIPI_SRV_MODELS_OK && !deleted,
          "second delete must return deleted=false");

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

/* ============================================================================
 * Group 8: S1 Scheduler Control Parsing & HTTP 503/429/408 Mapping + Timeout
 * ============================================================================ */

static void test_group8_s1_controls_and_queue_mapping(void) {
    fprintf(stderr, "[test_server_models_unit] Group 8: S1 controls & 503/429/408 mapping...\n");
    char err[192] = {0};

    /* Control parser unit checks */
    {
        TriPiSchedPriority pr = TRIPI_PRIO_NORMAL;
        uint32_t to = 99u;
        const char *j1 = "{\"tripi_priority\":\"interactive\",\"tripi_queue_timeout_ms\":250}";
        TriPiJson *o1 = tripi_json_parse(j1, strlen(j1));
        CHECK(tripi_server_models_parse_sched_controls(o1, &pr, &to, err, sizeof(err)) == 0 &&
              pr == TRIPI_PRIO_INTERACTIVE && to == 250u, "parse interactive+250ms");
        tripi_json_free(o1);

        const char *j2 = "{\"tripi_priority\":-1,\"tripi_queue_timeout_ms\":0}";
        TriPiJson *o2 = tripi_json_parse(j2, strlen(j2));
        CHECK(tripi_server_models_parse_sched_controls(o2, &pr, &to, err, sizeof(err)) == 0 &&
              pr == TRIPI_PRIO_BATCH && to == 0u, "parse numeric batch+0ms");
        tripi_json_free(o2);

        const char *jbad = "{\"tripi_priority\":\"turbo\"}";
        TriPiJson *ob = tripi_json_parse(jbad, strlen(jbad));
        CHECK(tripi_server_models_parse_sched_controls(ob, &pr, &to, err, sizeof(err)) != 0,
              "invalid priority string must fail");
        tripi_json_free(ob);

        const char *jbad2 = "{\"tripi_queue_timeout_ms\":999999}";
        TriPiJson *ob2 = tripi_json_parse(jbad2, strlen(jbad2));
        CHECK(tripi_server_models_parse_sched_controls(ob2, &pr, &to, err, sizeof(err)) != 0,
              "out-of-range timeout must fail");
        tripi_json_free(ob2);
    }

    /* HTTP mapping checks */
    int ra = 0; TriPiMetricsQueueRejectReason qr = TRIPI_METRICS_QREJECT_FULL;
    bool is_to = false; const char *st_txt = NULL, *msg = NULL;
    CHECK(tripi_server_models_sched_submit_http_error(TRIPI_SCHED_ERR_FULL_GLOBAL, &ra, &qr, &is_to, &st_txt, &msg) == 503 && ra > 0 && !is_to,
          "FULL_GLOBAL -> 503");
    CHECK(tripi_server_models_sched_submit_http_error(TRIPI_SCHED_ERR_FULL_TENANT, &ra, &qr, &is_to, &st_txt, &msg) == 429 && ra > 0 && !is_to,
          "FULL_TENANT -> 429");
    CHECK(tripi_server_models_sched_submit_http_error(TRIPI_SCHED_ERR_EXPIRED, &ra, &qr, &is_to, &st_txt, &msg) == 408 && is_to,
          "EXPIRED -> 408");
    CHECK(tripi_server_models_sched_submit_http_error(TRIPI_SCHED_ERR_OOM, &ra, &qr, &is_to, &st_txt, &msg) == 500,
          "OOM -> 500");

    /* Live S1 scheduler admission + timeout check through model-scoped scheduler */
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {\"id\":\"model-a\",\"model_path\":\"/tmp/s1a.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\","
        "     \"resident_bytes\":67108864,\"preload\":true,\"max_batch\":1,\"max_queued\":2,\"max_queued_per_tenant\":1,\"queue_timeout_ms\":5000}"
        "  ]"
        "}";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "parse");
    MockFactoryCtx fc;
    mock_factory_init(&fc);
    atomic_store(&fc.default_step_delay_us, 12000);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL && tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK, "preload");

    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    int hst = 0;
    REQUIRE(tripi_server_models_resolve_and_acquire(sm, "model-a", TRIPI_SRV_OP_CHAT, false, &lease, &hst, err, sizeof(err)) == TRIPI_SRV_MODELS_OK, "acq");
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&lease);

    int32_t ids[2] = { 'h', 'i' };
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = ids; sub.n_prompt = 2; sub.stream = true;
    sub.gp = rt->default_gp; sub.gp.max_new = 20;

    /* R0: active blocker (starts executing so wait queue is empty) */
    sub.tenant_id = "blocker";
    TriPiSchedSubmitStatus sst = TRIPI_SCHED_OK;
    TriPiSchedReq *r0 = tripi_scheduler_submit_ex(rt->sched, &sub, &sst);
    REQUIRE(r0 != NULL, "r0 submit");
    usleep(15000); /* let worker admit r0 */

    /* R1: occupies tenant-a's 1 queue slot with short 35ms timeout */
    sub.tenant_id = "tenant-a";
    sub.queue_timeout_ms = 35u;
    TriPiSchedReq *r1 = tripi_scheduler_submit_ex(rt->sched, &sub, &sst);
    REQUIRE(r1 != NULL, "r1 submit");

    /* R2: 2nd queued request for tenant-a -> MUST reject with FULL_TENANT (429)! */
    sub.tenant_id = "tenant-a";
    sub.queue_timeout_ms = 5000u;
    TriPiSchedReq *r2 = tripi_scheduler_submit_ex(rt->sched, &sub, &sst);
    CHECK(r2 == NULL && sst == TRIPI_SCHED_ERR_FULL_TENANT,
          "expected FULL_TENANT (429), got sst=%d", (int)sst);

    /* R3: occupies 2nd global queue slot (tenant-b) */
    sub.tenant_id = "tenant-b";
    TriPiSchedReq *r3 = tripi_scheduler_submit_ex(rt->sched, &sub, &sst);
    REQUIRE(r3 != NULL, "r3 submit");

    /* R4: 3rd queued request (tenant-c) -> MUST reject with FULL_GLOBAL (503)! */
    sub.tenant_id = "tenant-c";
    TriPiSchedReq *r4 = tripi_scheduler_submit_ex(rt->sched, &sub, &sst);
    CHECK(r4 == NULL && sst == TRIPI_SCHED_ERR_FULL_GLOBAL,
          "expected FULL_GLOBAL (503), got sst=%d", (int)sst);

    /* Wait for R1 to expire in queue (408 timeout!), cancel R0 & R3 cleanly */
    TriPiGenStats gst;
    memset(&gst, 0, sizeof(gst));
    int r1_rc = tripi_sched_req_wait_done(r1, NULL, NULL, &gst);
    CHECK(r1_rc != 0 && tripi_sched_req_was_timed_out(r1), "R1 must expire with queue timeout (rc=%d)", r1_rc);

    tripi_sched_req_cancel(r3, "test_done");
    tripi_sched_req_cancel(r0, "test_done");
    (void)tripi_sched_req_wait_done(r3, NULL, NULL, &gst);
    (void)tripi_sched_req_wait_done(r0, NULL, NULL, &gst);
    tripi_sched_req_release(r1);
    tripi_sched_req_release(r3);
    tripi_sched_req_release(r0);
    CHECK(tripi_server_models_release_lease(sm, &lease) == TRIPI_MM_OK, "release lease");

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

/* ============================================================================
 * Group 9: 32-Model Concurrent Churn & Bounded Metrics Scrape Stress Test
 * ============================================================================ */

typedef struct {
    TriPiServerModels *sm;
    TriPiMetrics      *metrics;
    int                tid;
    _Atomic bool      *stop_flag;
    _Atomic int       *ok_ops;
    _Atomic int       *scrape_ok;
} ChurnArg;

static void *churn_worker_fn(void *p) {
    ChurnArg *a = (ChurnArg *)p;
    uint32_t rng = (uint32_t)(0x1234567u + (uint32_t)a->tid * 9973u);
    for (int iter = 0; iter < 48; iter++) {
        rng = rng * 1664525u + 1013904223u;
        unsigned midx = (rng >> 16) % 32u;
        char id[16];
        snprintf(id, sizeof(id), "m%02u", midx);
        TriPiModelLease lease;
        memset(&lease, 0, sizeof(lease));
        int hst = 0;
        char err[128] = {0};
        if (tripi_server_models_resolve_and_acquire(
                a->sm, id, TRIPI_SRV_OP_CHAT, false, &lease, &hst, err, sizeof(err)) == TRIPI_SRV_MODELS_OK) {
            TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&lease);
            if (rt) {
                tripi_server_models_note_runtime_stats(a->sm, lease.entry_index, rt, a->metrics);
            }
            usleep(100);
            (void)tripi_server_models_release_lease(a->sm, &lease);
            atomic_fetch_add(a->ok_ops, 1);
        } else {
            /* 503 capacity/draining under tight budget is valid and clean */
            CHECK(hst == 503, "unexpected non-503 error during 32-model churn: http=%d err=%s", hst, err);
        }
    }
    return NULL;
}

static void *churn_scraper_fn(void *p) {
    ChurnArg *a = (ChurnArg *)p;
    while (!atomic_load(a->stop_flag)) {
        TriPiMetricsRuntimeGauges g;
        memset(&g, 0, sizeof(g));
        g.server_state = TRIPI_METRICS_SERVER_READY;
        tripi_server_models_sync_metrics(a->sm, a->metrics, NULL, &g);

        TriPiMetricsSnapshot snap;
        tripi_metrics_snapshot(a->metrics, &snap);

        /* Bounded Prometheus scrape (H3 core + S5 ext, concurrent-growth-safe retry loop) */
        size_t p1 = tripi_metrics_format_prometheus(&snap, NULL, 0u);
        size_t p2_est = tripi_server_models_format_metrics_prom_ext(a->sm, NULL, 0u);
        size_t p2_cap = p2_est + 1024u;
        char *p2_buf = NULL;
        size_t p2_actual = 0u;
        for (int tries = 0; tries < 4; tries++) {
            char *nb = (char *)realloc(p2_buf, p2_cap);
            if (!nb) { free(p2_buf); p2_buf = NULL; break; }
            p2_buf = nb;
            size_t req = tripi_server_models_format_metrics_prom_ext(a->sm, p2_buf, p2_cap);
            if (req < p2_cap) { p2_actual = req; break; }
            p2_cap = req + 1024u;
        }
        char *pbuf = (char *)malloc(p1 + p2_actual + 2u);
        if (pbuf && p2_buf) {
            (void)tripi_metrics_format_prometheus(&snap, pbuf, p1 + 1u);
            memcpy(pbuf + p1, p2_buf, p2_actual);
            pbuf[p1 + p2_actual] = '\0';
            CHECK(strstr(pbuf, "tripi_model_slot_state") != NULL, "missing tripi_model_slot_state");
            CHECK(strstr(pbuf, "tripi_server_ram_budget_bytes") != NULL, "missing ram_budget");
            CHECK(strstr(pbuf, "tripi_model_slot_device_reserved") != NULL, "missing device_reserved");
            CHECK(strstr(pbuf, "/tmp/churn_") == NULL, "metrics MUST NOT leak private model file paths!");
        }
        free(pbuf);
        free(p2_buf);

        /* Bounded JSON ext scrape (concurrent-growth-safe retry loop, valid JSON, zero private paths) */
        size_t jest = tripi_server_models_format_metrics_json_ext(a->sm, NULL, 0u);
        size_t jcap = jest + 1024u;
        char *wrap = NULL;
        size_t jactual = 0u;
        for (int tries = 0; tries < 4; tries++) {
            char *nb = (char *)realloc(wrap, jcap + 16u);
            if (!nb) { free(wrap); wrap = NULL; break; }
            wrap = nb;
            memcpy(wrap, "{\"_\":0", 6u);
            size_t req = tripi_server_models_format_metrics_json_ext(a->sm, wrap + 6u, jcap);
            if (req < jcap) { jactual = req; break; }
            jcap = req + 1024u;
        }
        if (wrap) {
            wrap[6u + jactual] = '}';
            wrap[7u + jactual] = '\0';
            TriPiJson *pj = tripi_json_parse(wrap, 7u + jactual);
            CHECK(pj != NULL && pj->type == TRIPI_JSON_OBJECT, "metrics JSON ext failed parse");
            if (pj) {
                const TriPiJson *arr = tripi_json_get(pj, "models");
                CHECK(arr && arr->type == TRIPI_JSON_ARRAY && arr->v.arr.len == 32u,
                      "expected bounded 32-model array in JSON metrics");
                tripi_json_free(pj);
            }
            CHECK(strstr(wrap, "/tmp/churn_") == NULL, "JSON metrics MUST NOT leak private file paths!");
            free(wrap);
        }

        /* Non-forcing snapshots concurrent with churn */
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 1024u);
        CHECK(tripi_server_models_format_openai_list(a->sm, &jb) == 0, "concurrent openai_list");
        tripi_jb_free(&jb);
        tripi_jb_init(&jb, 512u);
        CHECK(tripi_server_models_format_ollama_ps(a->sm, &jb) == 0, "concurrent ollama_ps");
        tripi_jb_free(&jb);

        atomic_fetch_add(a->scrape_ok, 1);
        usleep(500);
    }
    return NULL;
}

static void test_group9_32_model_concurrent_churn_scrape(void) {
    fprintf(stderr, "[test_server_models_unit] Group 9: 32-model concurrent churn + metrics scrape...\n");
    TriPiJsonBuf cb;
    tripi_jb_init(&cb, 8192u);
    /* Budget fits 8 x 16 MiB = 128 MiB across 32 models -> heavy LRU eviction churn! */
    tripi_jb_puts(&cb, "{\"ram_budget_bytes\":134217728,\"models\":[");
    for (int i = 0; i < 32; i++) {
        if (i > 0) tripi_jb_putc(&cb, ',');
        tripi_jb_printf(&cb,
            "{\"id\":\"m%02d\",\"model_path\":\"/tmp/churn_%02d.gguf\","
            "\"role\":\"chat\",\"device_policy\":\"cpu\","
            "\"resident_bytes\":16777216,\"preload\":false}", i, i);
    }
    tripi_jb_puts(&cb, "]}");

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cb.buf, cb.len, &cat, err, sizeof(err)) == 0,
            "32-model catalog parse failed: %s", err);
    tripi_jb_free(&cb);

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    atomic_store(&fc.skip_sched_for_churn, true); /* fast churn without spawning 192 threads under TSan */
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL, "32-model create failed: %s", err);

    TriPiMetricsConfig mcfg;
    tripi_metrics_config_default(&mcfg);
    TriPiMetrics *metrics = tripi_metrics_create(&mcfg);
    REQUIRE(metrics != NULL, "metrics create");
    tripi_server_models_register_all_metrics(sm, metrics);
    tripi_server_models_set_shutdown_drain_seconds(sm, 0.125);

    _Atomic bool stop_flag = false;
    _Atomic int ok_ops = 0;
    _Atomic int scrape_ok = 0;

    pthread_t workers[4], scrapers[2];
    ChurnArg wargs[4], sargs[2];
    for (int i = 0; i < 2; i++) {
        sargs[i] = (ChurnArg){ sm, metrics, i, &stop_flag, &ok_ops, &scrape_ok };
        REQUIRE(pthread_create(&scrapers[i], NULL, churn_scraper_fn, &sargs[i]) == 0, "scraper thread");
    }
    for (int i = 0; i < 4; i++) {
        wargs[i] = (ChurnArg){ sm, metrics, i, &stop_flag, &ok_ops, &scrape_ok };
        REQUIRE(pthread_create(&workers[i], NULL, churn_worker_fn, &wargs[i]) == 0, "churn thread");
    }
    for (int i = 0; i < 4; i++) pthread_join(workers[i], NULL);
    atomic_store(&stop_flag, true);
    for (int i = 0; i < 2; i++) pthread_join(scrapers[i], NULL);

    CHECK(atomic_load(&ok_ops) >= 64, "expected >=64 churn acquires across 32 models (got %d)", atomic_load(&ok_ops));
    CHECK(atomic_load(&scrape_ok) >= 4, "expected >=4 concurrent scrapes during churn (got %d)", atomic_load(&scrape_ok));

    /* Final shutdown & verify clean drain */
    CHECK(tripi_server_models_shutdown(sm, 2000) == TRIPI_MM_OK, "32-model shutdown");
    tripi_server_models_destroy(sm);
    tripi_metrics_destroy(metrics);
    mock_factory_destroy(&fc);
}

/* ============================================================================
 * Group 11: End-to-End Ollama Multi-Model HTTP Socketpair Integration
 *           (/api/tags, /api/ps, /api/show, /api/embed 400 vs 200, /api/chat)
 * ============================================================================ */

typedef struct {
    TriPiModelLease    lease;
    TriPiModelRuntime *rt;
    TriPiSchedReq     *sreq;
} TestOllamaHandle;

typedef struct {
    TriPiServerModels *sm;
    TriPiGenParams     last_submitted_gp;
    bool               last_had_joptions;
} TestOllamaUser;

static void t_obe_get_info(void *user, TriPiOllamaModelInfo *out) {
    (void)user;
    memset(out, 0, sizeof(*out));
    snprintf(out->model_name, sizeof(out->model_name), "model-a");
    out->tmax = 512;
    tripi_gen_params_default(&out->default_gp);
}
static int t_obe_format_tags(void *user, TriPiJsonBuf *jb) {
    return tripi_server_models_format_ollama_tags(((TestOllamaUser *)user)->sm, jb);
}
static int t_obe_format_ps(void *user, TriPiJsonBuf *jb) {
    return tripi_server_models_format_ollama_ps(((TestOllamaUser *)user)->sm, jb);
}
static int t_obe_format_show(void *user, const char *req_m, TriPiJsonBuf *jb,
                             int *st, char *err, size_t cap) {
    return tripi_server_models_format_ollama_show(((TestOllamaUser *)user)->sm, req_m, jb, st, err, cap);
}
static int t_obe_handle_embed(void *user, bool legacy_single, const char *body, size_t body_len,
                              int *out_http, TriPiJsonBuf *out_jb) {
    TriPiServerModels *sm = ((TestOllamaUser *)user)->sm;
    TriPiJson *j = tripi_json_parse(body, body_len);
    const char *req_m = (j && j->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(j, "model", NULL) : NULL;
    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    int hst = 500;
    char err[192] = {0};
    if (tripi_server_models_resolve_and_acquire(sm, req_m, TRIPI_SRV_OP_EMBED, true, &lease, &hst, err, sizeof(err)) != TRIPI_SRV_MODELS_OK) {
        tripi_json_free(j);
        *out_http = hst;
        tripi_jb_puts(out_jb, "{\"error\":");
        tripi_jb_cstr(out_jb, err[0] ? err : "model does not support embeddings");
        tripi_jb_putc(out_jb, '}');
        return 0;
    }
    tripi_json_free(j);
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&lease);
    (void)tripi_embed_handle_ollama_json(rt->embed_static, rt->model_id, TRIPI_EMBED_ROLE_STATIC,
                                         legacy_single, rt->load_duration_ns, body, body_len, out_http, out_jb);
    (void)tripi_server_models_release_lease(sm, &lease);
    return 0;
}
static int t_obe_submit(void *user, const TriPiOllamaGenReq *oreq, TriPiOllamaSubmitOut *out,
                        int *err_status, char *err_msg, size_t err_cap) {
    TestOllamaUser *tu = (TestOllamaUser *)user;
    TriPiServerModels *sm = tu->sm;
    memset(out, 0, sizeof(*out));
    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    int hst = 500;
    if (tripi_server_models_resolve_and_acquire(sm, oreq->requested_model,
            oreq->is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION, true,
            &lease, &hst, err_msg, err_cap) != TRIPI_SRV_MODELS_OK) {
        if (err_status) *err_status = hst;
        return -1;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&lease);
    /* Mirror exact production ollama_be_submit default_gp preservation logic! */
    TriPiGenParams gp = rt->default_gp;
    const char *custom_stops[16];
    int n_custom_stops = 0;
    tu->last_had_joptions = (oreq->joptions != NULL);
    if (oreq->joptions) {
        if (tripi_ollama_apply_options(oreq->joptions, rt->info.tmax, &gp,
                                       custom_stops, &n_custom_stops,
                                       err_msg, err_cap) != 0) {
            (void)tripi_server_models_release_lease(sm, &lease);
            if (err_status) *err_status = 400;
            return -1;
        }
    } else {
        for (int i = 0; i < oreq->n_custom_stops && i < 16; i++) {
            custom_stops[n_custom_stops++] = oreq->custom_stops[i];
        }
    }
    tu->last_submitted_gp = gp;
    int32_t ids[2] = { 'h', 'i' };
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids       = ids;
    sub.n_prompt         = 2;
    sub.stream           = oreq->stream;
    sub.gp               = gp;
    sub.priority         = oreq->priority;
    sub.queue_timeout_ms = oreq->queue_timeout_ms;
    sub.tenant_id        = "ollama-t";
    TriPiSchedSubmitStatus sst = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &sst);
    if (!sreq) {
        int ra = 0; TriPiMetricsQueueRejectReason qr = TRIPI_METRICS_QREJECT_FULL;
        bool is_to = false; const char *st_t = NULL, *em = NULL;
        int hc = tripi_server_models_sched_submit_http_error(sst, &ra, &qr, &is_to, &st_t, &em);
        (void)tripi_server_models_release_lease(sm, &lease);
        if (err_status) *err_status = hc;
        out->retry_after_s = ra;
        snprintf(err_msg, err_cap, "%s", em ? em : "rejected");
        return -1;
    }
    TestOllamaHandle *h = (TestOllamaHandle *)calloc(1u, sizeof(TestOllamaHandle));
    h->lease = lease; h->rt = rt; h->sreq = sreq;
    out->handle = h;
    snprintf(out->resolved_model, sizeof(out->resolved_model), "%.*s",
             (int)(sizeof(out->resolved_model) - 1u), rt->model_id);
    snprintf(out->resolved_arch, sizeof(out->resolved_arch), "%s", rt->info.arch);
    return 0;
}
static int  t_obe_wake_fd(void *u, void *h) { (void)u; return tripi_sched_req_wake_fd(((TestOllamaHandle *)h)->sreq); }
static int  t_obe_drain(void *u, void *h, TriPiSseChunkCb cb, void *cu) { (void)u; return tripi_sched_req_drain_chunks(((TestOllamaHandle *)h)->sreq, cb, cu); }
static bool t_obe_done(void *u, void *h) { (void)u; return tripi_sched_req_is_done(((TestOllamaHandle *)h)->sreq); }
static bool t_obe_canc(void *u, void *h) { (void)u; return tripi_sched_req_was_cancelled(((TestOllamaHandle *)h)->sreq); }
static bool t_obe_to(void *u, void *h) { (void)u; return tripi_sched_req_was_timed_out(((TestOllamaHandle *)h)->sreq); }
static void t_obe_cancel(void *u, void *h, const char *r) { (void)u; tripi_sched_req_cancel(((TestOllamaHandle *)h)->sreq, r); }
static int  t_obe_wait(void *u, void *h, char **out_text, size_t *out_len, TriPiGenStats *st) {
    (void)u;
    TestOllamaHandle *th = (TestOllamaHandle *)h;
    if (!out_text) return tripi_sched_req_wait_done(th->sreq, NULL, NULL, st);
    int32_t *gids = NULL; int ng = 0;
    int rc = tripi_sched_req_wait_done(th->sreq, &gids, &ng, st);
    if (rc != 0) { free(gids); return rc; }
    size_t tl = 0u;
    char *txt = tripi_tok_decode(th->rt->tok, gids, ng, true, &tl);
    free(gids);
    *out_text = txt ? txt : strdup("");
    if (out_len) *out_len = txt ? tl : 0u;
    return 0;
}
static void t_obe_release(void *u, void *h) {
    TriPiServerModels *sm = ((TestOllamaUser *)u)->sm;
    TestOllamaHandle *th = (TestOllamaHandle *)h;
    if (!th) return;
    if (th->sreq) tripi_sched_req_release(th->sreq);
    if (th->lease.active) (void)tripi_server_models_release_lease(sm, &th->lease);
    free(th);
}

static void send_ollama_http_req(const TriPiHttpRouter *router, const TriPiHttpTransport *tp,
                                 const TriPiHttpLimits *limits, const char *raw_req,
                                 char *out_resp, size_t out_cap) {
    out_resp[0] = '\0';
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return;
    ssize_t wn = write(sv[1], raw_req, strlen(raw_req));
    (void)wn;

    TriPiHttpConn conn;
    if (tripi_http_conn_init(&conn, tp, limits, sv[0]) == 0) {
        (void)tripi_http_conn_dispatch_one(router, &conn);
        tripi_http_conn_destroy(&conn);
    }
    close(sv[0]);
    size_t pos = 0u;
    while (pos + 1u < out_cap) {
        ssize_t r = read(sv[1], out_resp + pos, out_cap - 1u - pos);
        if (r <= 0) break;
        pos += (size_t)r;
    }
    out_resp[pos] = '\0';
    close(sv[1]);
}

static void test_group11_ollama_http_multimodel_and_embed(void) {
    fprintf(stderr, "[test_server_models_unit] Group 11: Ollama HTTP multi-model & embed endpoints...\n");
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {\"id\":\"model-a\",\"model_path\":\"/tmp/oa.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true,\"default_max_tokens\":4},"
        "    {\"id\":\"model-b\",\"aliases\":[\"alias-b\"],\"model_path\":\"/tmp/ob.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":false,\"default_max_tokens\":5,\"default_temperature\":0.6,\"default_top_k\":24,\"default_top_p\":0.85,\"default_repeat_penalty\":1.15},"
        "    {\"id\":\"embed-v1\",\"model_path\":\"/tmp/oe.gguf\",\"role\":\"embed_static\",\"device_policy\":\"cpu\",\"resident_bytes\":16777216,\"preload\":false}"
        "  ]"
        "}";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "parse");
    MockFactoryCtx fc;
    mock_factory_init(&fc);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL && tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK, "preload");

    TriPiHttpTransport tp;
    memset(&tp, 0, sizeof(tp));
    tp.max_body_bytes = 65536u;
    tp.stop_efd       = -1;
    TriPiHttpLimits limits;
    tripi_http_limits_default(&limits);
    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);
    tripi_http_router_set_limits(&router, &limits);

    TriPiOllamaBackend obe;
    memset(&obe, 0, sizeof(obe));
    obe.get_model_info   = t_obe_get_info;
    obe.submit           = t_obe_submit;
    obe.wake_fd          = t_obe_wake_fd;
    obe.drain_chunks     = t_obe_drain;
    obe.is_done          = t_obe_done;
    obe.was_cancelled    = t_obe_canc;
    obe.was_timed_out    = t_obe_to;
    obe.cancel           = t_obe_cancel;
    obe.wait_done        = t_obe_wait;
    obe.release          = t_obe_release;
    obe.multi_model_mode = true;
    obe.format_tags      = t_obe_format_tags;
    obe.format_ps        = t_obe_format_ps;
    obe.format_show      = t_obe_format_show;
    obe.handle_embed     = t_obe_handle_embed;

    TestOllamaUser tu;
    memset(&tu, 0, sizeof(tu));
    tu.sm = sm;
    TriPiOllamaContext octx;
    tripi_ollama_ctx_init(&octx, &tp, &obe, &tu);
    REQUIRE(tripi_ollama_register_routes(&router, &octx) == 0, "register ollama routes");

    char resp[4096];
    /* 1. /api/ps is non-forcing: only model-a is READY, model-b stays EMPTY */
    send_ollama_http_req(&router, &tp, &limits,
        "GET /api/ps HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", resp, sizeof(resp));
    CHECK(strstr(resp, "200 OK") != NULL && strstr(resp, "model-a") != NULL && strstr(resp, "model-b") == NULL,
          "/api/ps mismatch: %s", resp);
    CHECK(atomic_load(&fc.load_calls) == 1, "/api/ps must not lazy load");

    /* 2. /api/embed on generative model-b -> HTTP 400 WITHOUT lazy-loading model-b! */
    const char *ebad = "{\"model\":\"model-b\",\"input\":\"hello\"}";
    char req_buf[1024];
    snprintf(req_buf, sizeof(req_buf),
             "POST /api/embed HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
             strlen(ebad), ebad);
    send_ollama_http_req(&router, &tp, &limits, req_buf, resp, sizeof(resp));
    CHECK(strstr(resp, "400 Bad Request") != NULL, "/api/embed on generative must return 400: %s", resp);
    CHECK(atomic_load(&fc.load_calls) == 1, "/api/embed 400 must not lazy-load model-b");

    /* 3. /api/embed on embed-v1 -> HTTP 200 with embedding_role:"static" */
    const char *egood = "{\"model\":\"embed-v1\",\"input\":\"hello\"}";
    snprintf(req_buf, sizeof(req_buf),
             "POST /api/embed HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
             strlen(egood), egood);
    send_ollama_http_req(&router, &tp, &limits, req_buf, resp, sizeof(resp));
    CHECK(strstr(resp, "200 OK") != NULL && strstr(resp, "\"embedding_role\":\"static\"") != NULL,
          "/api/embed on embed-v1 must return 200 static: %s", resp);

    /* 4. /api/chat routed to alias-b (streaming NDJSON, omitting "options") preserves rt->default_gp! */
    const char *cbody = "{\"model\":\"alias-b\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    snprintf(req_buf, sizeof(req_buf),
             "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
             strlen(cbody), cbody);
    send_ollama_http_req(&router, &tp, &limits, req_buf, resp, sizeof(resp));
    CHECK(strstr(resp, "200 OK") != NULL && strstr(resp, "\"model\":\"model-b\"") != NULL &&
          strstr(resp, "\"content\":\"B\"") != NULL && strstr(resp, "\"done\":true") != NULL,
          "/api/chat NDJSON routing to alias-b failed: %s", resp);
    CHECK(!tu.last_had_joptions &&
          tu.last_submitted_gp.max_new == 5 &&
          fabsf(tu.last_submitted_gp.temperature - 0.6f) < 1e-4f &&
          tu.last_submitted_gp.top_k == 24 &&
          fabsf(tu.last_submitted_gp.top_p - 0.85f) < 1e-4f &&
          fabsf(tu.last_submitted_gp.repeat_penalty - 1.15f) < 1e-4f,
          "omitting 'options' on Ollama /api/chat MUST preserve rt->default_gp "
          "(got max_new=%d temp=%.2f top_k=%d top_p=%.2f rep=%.2f)",
          tu.last_submitted_gp.max_new, (double)tu.last_submitted_gp.temperature,
          tu.last_submitted_gp.top_k, (double)tu.last_submitted_gp.top_p,
          (double)tu.last_submitted_gp.repeat_penalty);

    tripi_ollama_ctx_destroy(&octx);
    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

/* ============================================================================
 * Group 12: Phase 3A-3 Per-Domain Coexistence, Idle NPU LRU Preserving GPU,
 *           AUTO->CPU Fallback, Mandatory 503, Accurate device_reservations
 *           Metric (CPU == 0), and Default Unpinned Scheduler Threads
 * ============================================================================ */

static uint32_t g12_resolve_domains(const TriPiCatalogModelSpec *spec, void *user) {
    (void)user;
    if (strcmp(spec->id, "auto-m") == 0) {
        return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU;
    }
    return tripi_model_spec_default_domains(spec);
}

static void test_group12_p3a_per_domain_fallback_metrics_and_unpinned_sched(void) {
    fprintf(stderr, "[test_server_models_unit] Group 12: Phase 3A-3 per-domain leasing, AUTO fallback, metrics & unpinned sched...\n");
    unsetenv("TRIPI_SCHED_PIN_CPU");
    atomic_store(&g_sched_pin_caller_calls, 0);

    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {\"id\":\"cpu-m\",\"model_path\":\"/tmp/g12_cpu.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true},"
        "    {\"id\":\"gpu-m\",\"model_path\":\"/tmp/g12_gpu.gguf\",\"role\":\"chat\",\"device_policy\":\"gpu\",\"resident_bytes\":67108864,\"preload\":true},"
        "    {\"id\":\"npu-1\",\"model_path\":\"/tmp/g12_n1.gguf\",\"role\":\"chat\",\"device_policy\":\"npu\",\"resident_bytes\":67108864,\"preload\":true},"
        "    {\"id\":\"npu-2\",\"model_path\":\"/tmp/g12_n2.gguf\",\"role\":\"chat\",\"device_policy\":\"npu\",\"resident_bytes\":67108864,\"preload\":false},"
        "    {\"id\":\"auto-m\",\"model_path\":\"/tmp/g12_auto.gguf\",\"role\":\"chat\",\"device_policy\":\"auto\",\"resident_bytes\":67108864,\"preload\":false}"
        "  ]"
        "}";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "parse g12");

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    factory.resolve_domains = g12_resolve_domains;
    TriPiServerModelsConfig cfg;
    tripi_server_models_config_default(&cfg);
    cfg.mgr_cfg.disable_reaper_thread = true;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL, "create g12");

    /* 1. Preload cpu-m + gpu-m + npu-1 simultaneously -> disjoint NPU & GPU coexist! */
    REQUIRE(tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK,
            "co-resident CPU + GPU + NPU preload must succeed: %s", err);

    /* Give spawned schedulers a brief tick to verify default unpinned behavior (0 cpu0 pins!) */
    usleep(10000);
    CHECK(atomic_load(&g_sched_pin_caller_calls) == 0,
          "default scheduler threads must NOT pin to cpu0 (got %d pin calls)",
          atomic_load(&g_sched_pin_caller_calls));

    /* 2. CPU-only model MUST NOT inflate device_reservations! Only gpu-m + npu-1 count (= 2) */
    TriPiServerHealthSummary hs;
    tripi_server_models_health_summary(sm, &hs);
    CHECK(hs.models_loaded == 3u && hs.device_reservations == 2u,
          "expected 3 loaded models with exactly 2 accel reservations (got loaded=%u dev=%u)",
          hs.models_loaded, hs.device_reservations);

    char jext[4096], pext[4096];
    (void)tripi_server_models_format_metrics_json_ext(sm, jext, sizeof(jext));
    (void)tripi_server_models_format_metrics_prom_ext(sm, pext, sizeof(pext));
    CHECK(strstr(jext, "\"device_reservations\":2") != NULL,
          "JSON metrics device_reservations == 2 (got %s)", jext);
    CHECK(strstr(pext, "tripi_model_slot_device_reserved{model=\"cpu-m\"} 0\n") != NULL &&
          strstr(pext, "tripi_model_slot_device_reserved{model=\"gpu-m\"} 1\n") != NULL &&
          strstr(pext, "tripi_model_slot_device_reserved{model=\"npu-1\"} 1\n") != NULL,
          "Prom metrics must report 0 for CPU-only and 1 for GPU/NPU:\n%s", pext);

    /* 3. Hold active lease on npu-1 -> mandatory npu-2 returns 503; auto-m falls back to CPU! */
    TriPiModelLease l_n1, l_n2, l_auto;
    memset(&l_n1, 0, sizeof(l_n1));
    memset(&l_n2, 0, sizeof(l_n2));
    memset(&l_auto, 0, sizeof(l_auto));
    int http_st = 0;

    REQUIRE(tripi_server_models_resolve_and_acquire(sm, "npu-1", TRIPI_SRV_OP_CHAT, false, &l_n1, &http_st, err, sizeof(err))
            == TRIPI_SRV_MODELS_OK, "acq npu-1");
    CHECK(tripi_server_models_resolve_and_acquire(sm, "npu-2", TRIPI_SRV_OP_CHAT, false, &l_n2, &http_st, err, sizeof(err))
          == TRIPI_SRV_MODELS_ERR_UNAVAILABLE && http_st == 503,
          "mandatory npu-2 rejected 503 while npu-1 active (got http=%d)", http_st);

    CHECK(tripi_server_models_resolve_and_acquire(sm, "auto-m", TRIPI_SRV_OP_CHAT, false, &l_auto, &http_st, err, sizeof(err))
          == TRIPI_SRV_MODELS_OK && http_st == 200,
          "auto-m falls back cleanly to CPU while npu-1 active: %s", err);
    TriPiModelRuntime *auto_rt = tripi_server_models_lease_runtime(&l_auto);
    CHECK(auto_rt != NULL && auto_rt->reserved_domains == TRIPI_LEASE_DEV_CPU &&
          auto_rt->device_policy == TRIPI_DEV_POLICY_CPU,
          "auto-m runtime recorded CPU fallback (domains=0x%x policy=%d)",
          auto_rt ? auto_rt->reserved_domains : 0u, auto_rt ? (int)auto_rt->device_policy : -1);
    tripi_server_models_health_summary(sm, &hs);
    CHECK(hs.models_loaded == 4u && hs.device_reservations == 2u,
          "auto-m CPU fallback must NOT inflate device_reservations (got %u)", hs.device_reservations);
    CHECK(tripi_server_models_release_lease(sm, &l_auto) == TRIPI_MM_OK, "rel auto-m");

    /* 4. Release npu-1 (now idle; gpu-m is older & idle!) -> npu-2 evicts ONLY npu-1, preserving gpu-m! */
    CHECK(tripi_server_models_release_lease(sm, &l_n1) == TRIPI_MM_OK, "rel npu-1");
    CHECK(tripi_server_models_resolve_and_acquire(sm, "npu-2", TRIPI_SRV_OP_CHAT, false, &l_n2, &http_st, err, sizeof(err))
          == TRIPI_SRV_MODELS_OK && http_st == 200,
          "npu-2 evicts idle npu-1 cleanly: %s", err);
    CHECK(tripi_server_models_release_lease(sm, &l_n2) == TRIPI_MM_OK, "rel npu-2");

    TriPiModelSnapshot s_gpu, s_n1, s_n2, s_cpu;
    CHECK(tripi_model_manager_snapshot(tripi_server_models_manager(sm), "gpu-m", &s_gpu) == TRIPI_MM_OK &&
          s_gpu.state == TRIPI_MODEL_STATE_READY, "gpu-m preserved untouched during NPU LRU eviction");
    CHECK(tripi_model_manager_snapshot(tripi_server_models_manager(sm), "cpu-m", &s_cpu) == TRIPI_MM_OK &&
          s_cpu.state == TRIPI_MODEL_STATE_READY, "cpu-m preserved untouched");
    CHECK(tripi_model_manager_snapshot(tripi_server_models_manager(sm), "npu-1", &s_n1) == TRIPI_MM_OK &&
          s_n1.state == TRIPI_MODEL_STATE_EMPTY, "npu-1 evicted by NPU LRU");
    CHECK(tripi_model_manager_snapshot(tripi_server_models_manager(sm), "npu-2", &s_n2) == TRIPI_MM_OK &&
          s_n2.state == TRIPI_MODEL_STATE_READY && s_n2.has_device_reservation,
          "npu-2 READY with NPU reservation");

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

/* ============================================================================
 * Group 13: Phase 4.2 EMBED (Contextual LLM + BERT/XLM-R) & RERANK Roles
 * ============================================================================ */

static void test_group13_p42_embed_and_rerank_roles(void) {
    fprintf(stderr, "[test_server_models_unit] Group 13: Phase 4.2 EMBED & RERANK roles, lookup & acquire...\n");

    /* 1. Role string parse/serialization round-trip */
    TriPiModelRole r_parsed = TRIPI_MODEL_ROLE_CHAT;
    CHECK(tripi_server_models_role_parse("embed", &r_parsed) == 0 &&
          r_parsed == TRIPI_MODEL_ROLE_EMBED &&
          strcmp(tripi_server_models_role_name(TRIPI_MODEL_ROLE_EMBED), "embed") == 0,
          "embed role parse/name round-trip");
    CHECK(tripi_server_models_role_parse("rerank", &r_parsed) == 0 &&
          r_parsed == TRIPI_MODEL_ROLE_RERANK &&
          strcmp(tripi_server_models_role_name(TRIPI_MODEL_ROLE_RERANK), "rerank") == 0,
          "rerank role parse/name round-trip");
    CHECK(tripi_server_models_role_parse("unknown_role", &r_parsed) != 0,
          "unknown role string rejected");

    /* 2. Strict role-operation compatibility matrix */
    CHECK(tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_EMBED, TRIPI_SRV_OP_EMBED, false),
          "EMBED compatible with OP_EMBED");
    CHECK(tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_EMBED_STATIC, TRIPI_SRV_OP_EMBED, false),
          "EMBED_STATIC compatible with OP_EMBED");
    CHECK(!tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_EMBED, TRIPI_SRV_OP_CHAT, false) &&
          !tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_EMBED, TRIPI_SRV_OP_COMPLETION, false) &&
          !tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_EMBED, TRIPI_SRV_OP_RERANK, false),
          "EMBED incompatible with CHAT, COMPLETION, RERANK");
    CHECK(tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_RERANK, TRIPI_SRV_OP_RERANK, false),
          "RERANK compatible with OP_RERANK");
    CHECK(!tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_RERANK, TRIPI_SRV_OP_EMBED, false) &&
          !tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_RERANK, TRIPI_SRV_OP_CHAT, false) &&
          !tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_EMBED_STATIC, TRIPI_SRV_OP_RERANK, false) &&
          !tripi_server_models_role_compatible(TRIPI_MODEL_ROLE_CHAT, TRIPI_SRV_OP_RERANK, false),
          "V4 invariant: only RERANK satisfies OP_RERANK; RERANK never serves EMBED/CHAT");

    /* 3. Multi-model catalog with chat + embed_static + contextual embed + BERT embed + rerank */
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 268435456,"
        "  \"models\": ["
        "    {\"id\":\"chat-main\",\"model_path\":\"/tmp/p42_chat.gguf\",\"role\":\"chat\","
        "     \"device_policy\":\"cpu\",\"resident_bytes\":16777216,\"preload\":false},"
        "    {\"id\":\"embed-static\",\"model_path\":\"/tmp/p42_es.gguf\",\"role\":\"embed_static\","
        "     \"device_policy\":\"cpu\",\"resident_bytes\":8388608,\"preload\":false},"
        "    {\"id\":\"qwen3-embed\",\"aliases\":[\"ctx-embed\"],\"model_path\":\"/tmp/p42_qe.gguf\","
        "     \"role\":\"embed\",\"device_policy\":\"cpu\",\"resident_bytes\":16777216,\"preload\":false},"
        "    {\"id\":\"bge-m3-bert\",\"aliases\":[\"bert-embed\"],\"model_path\":\"/tmp/p42_bert.gguf\","
        "     \"role\":\"embed\",\"device_policy\":\"cpu\",\"resident_bytes\":16777216,\"preload\":false},"
        "    {\"id\":\"bge-reranker-v2\",\"aliases\":[\"rerank-default\"],\"model_path\":\"/tmp/p42_rr.gguf\","
        "     \"role\":\"rerank\",\"device_policy\":\"cpu\",\"resident_bytes\":16777216,\"preload\":false}"
        "  ]"
        "}";

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0,
            "catalog parse failed: %s", err);

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig scfg;
    tripi_server_models_config_default(&scfg);
    scfg.mgr_cfg.disable_reaper_thread = true;
    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &scfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL, "create server_models with EMBED & RERANK roles: %s", err);
    CHECK(atomic_load(&fc.load_calls) == 0, "no preloads triggered yet");

    /* 4. Non-forcing count/list by role & /v1/models + /api/show formatting */
    CHECK(tripi_server_models_count_by_role(sm, TRIPI_MODEL_ROLE_EMBED) == 2u, "2 EMBED models");
    CHECK(tripi_server_models_count_by_role(sm, TRIPI_MODEL_ROLE_RERANK) == 1u, "1 RERANK model");
    CHECK(tripi_server_models_count_by_role(sm, TRIPI_MODEL_ROLE_IMAGE) == 0u, "0 IMAGE models");

    TriPiServerRoleMeta metas[4];
    size_t n_emb = tripi_server_models_list_by_role(sm, TRIPI_MODEL_ROLE_EMBED, metas, 4u);
    CHECK(n_emb == 2u && !metas[0].loaded && metas[0].supports_embeddings && !metas[0].supports_rerank,
          "non-forcing list_by_role(EMBED) reports configured metadata without loading");
    size_t n_rr = tripi_server_models_list_by_role(sm, TRIPI_MODEL_ROLE_RERANK, metas, 4u);
    CHECK(n_rr == 1u && strcmp(metas[0].id, "bge-reranker-v2") == 0 &&
          !metas[0].loaded && metas[0].supports_rerank && !metas[0].supports_embeddings,
          "non-forcing list_by_role(RERANK) reports configured metadata without loading");
    CHECK(atomic_load(&fc.load_calls) == 0, "list_by_role must NEVER lazy-load");

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    int http_st = 0;
    CHECK(tripi_server_models_format_openai_list(sm, &jb) == 0 &&
          strstr(jb.buf, "\"role\":\"embed\"") != NULL &&
          strstr(jb.buf, "\"role\":\"rerank\"") != NULL,
          "/v1/models serializes embed & rerank roles");
    tripi_jb_free(&jb);

    tripi_jb_init(&jb, 1024);
    CHECK(tripi_server_models_format_ollama_show(sm, "bge-m3-bert", &jb, &http_st, err, sizeof(err)) == 0 &&
          http_st == 200 &&
          strstr(jb.buf, "\"capabilities\":[\"embedding\"]") != NULL &&
          strstr(jb.buf, "\"role\":\"embed\"") != NULL,
          "/api/show for EMBED reports embedding capability only (no completion/tools)");
    tripi_jb_free(&jb);

    tripi_jb_init(&jb, 1024);
    CHECK(tripi_server_models_format_ollama_show(sm, "bge-reranker-v2", &jb, &http_st, err, sizeof(err)) == 0 &&
          http_st == 200 &&
          strstr(jb.buf, "\"capabilities\":[\"rerank\"]") != NULL &&
          strstr(jb.buf, "\"role\":\"rerank\"") != NULL,
          "/api/show for RERANK reports rerank capability only (no completion/embedding/tools)");
    tripi_jb_free(&jb);
    CHECK(atomic_load(&fc.load_calls) == 0, "snapshot formatters must NEVER lazy-load");

    /* 5. Role mismatch & ambiguity checks (NEVER lazy-load on 400!) */
    TriPiModelLease lease;
    CHECK(tripi_server_models_resolve_and_acquire(sm, NULL, TRIPI_SRV_OP_EMBED, false, &lease, &http_st, err, sizeof(err))
          == TRIPI_SRV_MODELS_ERR_AMBIGUOUS && http_st == 400,
          "omitted model with multiple embed models returns 400 AMBIGUOUS");
    CHECK(tripi_server_models_acquire_by_role(sm, TRIPI_MODEL_ROLE_EMBED, NULL, false, &lease, &http_st, err, sizeof(err))
          == TRIPI_SRV_MODELS_ERR_AMBIGUOUS && http_st == 400,
          "acquire_by_role(EMBED, NULL) returns 400 AMBIGUOUS when 2 EMBED models exist");
    CHECK(tripi_server_models_resolve_and_acquire(sm, "bge-m3-bert", TRIPI_SRV_OP_RERANK, false, &lease, &http_st, err, sizeof(err))
          == TRIPI_SRV_MODELS_ERR_INCOMPATIBLE && http_st == 400,
          "EMBED model rejected on OP_RERANK with 400");
    CHECK(tripi_server_models_acquire_by_role(sm, TRIPI_MODEL_ROLE_RERANK, "qwen3-embed", false, &lease, &http_st, err, sizeof(err))
          == TRIPI_SRV_MODELS_ERR_INCOMPATIBLE && http_st == 400,
          "acquire_by_role(RERANK, embed_id) returns 400 INCOMPATIBLE");
    CHECK(tripi_server_models_resolve_and_acquire(sm, "bge-reranker-v2", TRIPI_SRV_OP_EMBED, false, &lease, &http_st, err, sizeof(err))
          == TRIPI_SRV_MODELS_ERR_INCOMPATIBLE && http_st == 400,
          "RERANK model rejected on OP_EMBED with 400");
    CHECK(atomic_load(&fc.load_calls) == 0, "400 mismatches must NEVER trigger lazy loads");

    /* 6. Acquire BERT embedder by alias, contextual embedder via manager hook, and sole reranker on omitted model */
    REQUIRE(tripi_server_models_acquire_by_role(sm, TRIPI_MODEL_ROLE_EMBED, "bert-embed", false,
                                                &lease, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK &&
            http_st == 200, "acquire_by_role(EMBED, bert-embed): %s", err);
    TriPiModelRuntime *brt = tripi_server_models_lease_runtime(&lease);
    REQUIRE(brt != NULL, "bert runtime non-NULL");
    CHECK(brt->role == TRIPI_MODEL_ROLE_EMBED && brt->embed_is_bidirectional &&
          brt->embed_dim == 1024 && brt->sched == NULL && brt->skip_default_sched,
          "BERT embed runtime loaded with skip_default_sched=true, bidirectional=true, dim=1024");
    CHECK(tripi_server_models_release_lease(sm, &lease) == TRIPI_MM_OK, "release bert-embed");

    /* Direct tripi_model_manager_acquire_by_role() for contextual EMBED + sole RERANK */
    TriPiModelManager *mgr = tripi_server_models_manager(sm);
    CHECK(tripi_model_manager_acquire_by_role(mgr, TRIPI_MODEL_ROLE_RERANK, "chat-main", 0u,
                                              &lease, err, sizeof(err)) == TRIPI_MM_ERR_INVAL,
          "manager acquire_by_role rejects mismatched role");
    REQUIRE(tripi_model_manager_acquire_by_role(mgr, TRIPI_MODEL_ROLE_EMBED, "ctx-embed", 0u,
                                                &lease, err, sizeof(err)) == TRIPI_MM_OK,
            "manager acquire_by_role(EMBED, ctx-embed): %s", err);
    TriPiModelRuntime *crt = tripi_server_models_lease_runtime(&lease);
    CHECK(crt != NULL && crt->role == TRIPI_MODEL_ROLE_EMBED &&
          !crt->embed_is_bidirectional && crt->embed_dim == 768 && crt->sched == NULL,
          "contextual LLM embed runtime loaded cleanly");
    CHECK(tripi_server_models_release_lease(sm, &lease) == TRIPI_MM_OK, "release ctx-embed");

    /* Sole RERANK model acquires on omitted model (NULL) */
    REQUIRE(tripi_server_models_resolve_and_acquire(sm, NULL, TRIPI_SRV_OP_RERANK, false,
                                                    &lease, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK &&
            http_st == 200, "sole RERANK acquires on omitted model: %s", err);
    TriPiModelRuntime *rrt = tripi_server_models_lease_runtime(&lease);
    CHECK(rrt != NULL && rrt->role == TRIPI_MODEL_ROLE_RERANK &&
          rrt->supports_rerank && rrt->sched == NULL,
          "rerank runtime loaded cleanly with skip_default_sched");
    CHECK(tripi_server_models_release_lease(sm, &lease) == TRIPI_MM_OK, "release rerank");

    /* Post-load list_by_role reflects loaded state, bidirectional flag, and native dim */
    n_emb = tripi_server_models_list_by_role(sm, TRIPI_MODEL_ROLE_EMBED, metas, 4u);
    CHECK(n_emb == 2u && metas[0].loaded && metas[1].loaded &&
          !metas[0].embed_is_bidirectional && metas[0].embed_dim == 768 &&
          metas[1].embed_is_bidirectional && metas[1].embed_dim == 1024,
          "post-load list_by_role(EMBED) reports contextual(768) & bidirectional(1024)");
    n_rr = tripi_server_models_list_by_role(sm, TRIPI_MODEL_ROLE_RERANK, metas, 4u);
    CHECK(n_rr == 1u && metas[0].loaded && metas[0].supports_rerank,
          "post-load list_by_role(RERANK) reports loaded reranker");

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

static void test_group14_mkkv_cache_budget_env_vs_explicit(void) {
    /* P2-04: Default unset mkkv_max_bytes (0) scales up with MONGRELKV_MAX_BLOB_BYTES,
     * while an explicit mkkv_max_bytes == 512 MiB is NOT overridden by the env var. */
    fprintf(stderr, "[test_server_models_unit] Group 14: MKKV cache cap env scaling vs explicit 512 MiB...\n");
    const char *cat_json =
        "{\"ram_budget_bytes\":1073741824,\"models\":["
        "{\"id\":\"g4-cap\",\"model_path\":\"/tmp/g4cap.gguf\",\"role\":\"chat\","
        "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}]}";

    unsetenv("TRIPI_MKKV_MAX_BLOB_BYTES");
    setenv("MONGRELKV_MAX_BLOB_BYTES", "1073741824", 1); /* 1 GiB */

    for (int mode = 0; mode < 2; mode++) {
        TriPiModelCatalog cat;
        tripi_model_catalog_init(&cat);
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0,
                "g14 parse");
        MockFactoryCtx fc;
        mock_factory_init(&fc);
        TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
        TriPiServerModelsConfig cfg;
        tripi_server_models_config_default(&cfg);
        cfg.mgr_cfg.disable_reaper_thread = true;
        if (mode == 0) {
            CHECK(cfg.mkkv_max_bytes == 0u, "default mkkv_max_bytes == 0 (unset)");
        } else {
            cfg.mkkv_max_bytes = TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES; /* explicit 512 MiB */
        }

        TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &cfg, err, sizeof(err));
        tripi_model_catalog_free(&cat);
        REQUIRE(sm != NULL && tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK, "g14 preload");

        TriPiModelLease lease;
        int http_st = 0;
        REQUIRE(tripi_server_models_resolve_and_acquire(sm, "g4-cap", TRIPI_SRV_OP_CHAT, false,
                                                        &lease, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
                "g14 acquire");
        TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&lease);
        REQUIRE(rt != NULL && rt->mkkv_cache != NULL, "g14 mkkv_cache created");
        size_t got = tripi_mkkv_cache_max_bytes(rt->mkkv_cache);
        if (mode == 0) {
            CHECK(got == 1073741824u,
                  "unset mkkv_max_bytes scales to MONGRELKV_MAX_BLOB_BYTES (got %zu)", got);
        } else {
            CHECK(got == TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES,
                  "explicit 512 MiB mkkv_max_bytes NOT overridden by env (got %zu)", got);
        }
        CHECK(tripi_server_models_release_lease(sm, &lease) == TRIPI_MM_OK, "g14 release");
        tripi_server_models_destroy(sm);
        mock_factory_destroy(&fc);
    }

    unsetenv("MONGRELKV_MAX_BLOB_BYTES");
}

static void test_group15_muse_mkkv_supports_and_health(void) {
    fprintf(stderr, "[test_server_models_unit] Group 15: Muse Glimmer MKKV supports_mkkv & health...\n");
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 1073741824,"
        "  \"models\": ["
        "    {\"id\":\"muse-glimmer-a\",\"model_path\":\"/tmp/muse.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true},"
        "    {\"id\":\"moe-qwen3-a\",\"model_path\":\"/tmp/moe.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true},"
        "    {\"id\":\"g4-muse-peer\",\"model_path\":\"/tmp/g4m.gguf\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}"
        "  ]"
        "}";

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0,
            "catalog parse failed: %s", err);

    MockFactoryCtx fc;
    mock_factory_init(&fc);
    TriPiServerRuntimeFactory factory = make_mock_factory(&fc);
    TriPiServerModelsConfig scfg;
    tripi_server_models_config_default(&scfg);
    scfg.mgr_cfg.disable_reaper_thread = true;
    TriPiServerModels *sm = tripi_server_models_create(&cat, &factory, &scfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL, "create server_models for Muse MKKV: %s", err);

    TriPiEngineInfo muse_info, moe_info, g4_info;
    memset(&muse_info, 0, sizeof(muse_info));
    memset(&moe_info, 0, sizeof(moe_info));
    memset(&g4_info, 0, sizeof(g4_info));
    muse_info.family = TRIPI_FAMILY_MOE;
    snprintf(muse_info.arch, sizeof(muse_info.arch), "muse-glimmer");
    moe_info.family = TRIPI_FAMILY_MOE;
    snprintf(moe_info.arch, sizeof(moe_info.arch), "qwen3moe");
    g4_info.family = TRIPI_FAMILY_GEMMA4;
    g4_info.global_kv_ring = 512;
    CHECK(tripi_engine_info_supports_mkkv(&muse_info), "Muse Glimmer info supports MKKV");
    CHECK(!tripi_engine_info_supports_mkkv(&moe_info), "non-Muse MoE info does not support MKKV");
    CHECK(tripi_engine_info_supports_mkkv(&g4_info), "Gemma-4 bounded ring still supports MKKV");

    TriPiModelLease lm, lo, lg;
    int http_st = 0;
    REQUIRE(tripi_server_models_resolve_and_acquire(sm, "muse-glimmer-a", TRIPI_SRV_OP_MKKV, false,
                                                    &lm, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
            "acquire Muse for OP_MKKV");
    TriPiModelRuntime *rtm = tripi_server_models_lease_runtime(&lm);
    REQUIRE(rtm != NULL, "Muse runtime");
    CHECK(rtm->supports_mkkv && rtm->mkkv_cache != NULL, "Muse Glimmer auto-enables MKKV cache");
    CHECK(strcmp(rtm->info.arch, "muse-glimmer") == 0, "Muse arch reported");
    (void)tripi_server_models_release_lease(sm, &lm);

    REQUIRE(tripi_server_models_resolve_and_acquire(sm, "moe-qwen3-a", TRIPI_SRV_OP_CHAT, false,
                                                    &lo, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
            "acquire non-Muse MoE");
    TriPiModelRuntime *rto = tripi_server_models_lease_runtime(&lo);
    REQUIRE(rto != NULL, "MoE runtime");
    CHECK(!rto->supports_mkkv && rto->mkkv_cache == NULL, "non-Muse MoE stays MKKV-disabled");
    (void)tripi_server_models_release_lease(sm, &lo);

    REQUIRE(tripi_server_models_resolve_and_acquire(sm, "g4-muse-peer", TRIPI_SRV_OP_MKKV, false,
                                                    &lg, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
            "acquire Gemma-4 peer for OP_MKKV");
    TriPiModelRuntime *rtg = tripi_server_models_lease_runtime(&lg);
    REQUIRE(rtg != NULL && rtg->supports_mkkv, "Gemma-4 peer still supports MKKV");
    (void)tripi_server_models_release_lease(sm, &lg);

    /* PUT-equivalent cache registration: Muse accepts a stored page; unsupported MoE has no cache. */
    REQUIRE(tripi_server_models_resolve_and_acquire(sm, "muse-glimmer-a", TRIPI_SRV_OP_MKKV, false,
                                                    &lm, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
            "reacquire Muse for page put");
    rtm = tripi_server_models_lease_runtime(&lm);
    CHECK(rtm && rtm->mkkv_cache != NULL, "Muse PUT target cache exists");
    (void)tripi_server_models_release_lease(sm, &lm);

    CHECK(tripi_server_models_resolve_and_acquire(sm, "moe-qwen3-a", TRIPI_SRV_OP_MKKV, false,
                                                  &lo, &http_st, err, sizeof(err)) == TRIPI_SRV_MODELS_OK,
          "role-compatible OP_MKKV still resolves non-Muse MoE");
    rto = tripi_server_models_lease_runtime(&lo);
    CHECK(rto && !rto->supports_mkkv, "unsupported MoE remains gated after OP_MKKV resolve");
    (void)tripi_server_models_release_lease(sm, &lo);

    TriPiServerHealthSummary hs;
    memset(&hs, 0, sizeof(hs));
    tripi_server_models_health_summary(sm, &hs);
    CHECK(hs.has_primary, "health has primary");
    /* Primary is the first preloaded model: muse-glimmer-a */
    CHECK(hs.primary_supports_mkkv, "health primary_supports_mkkv for Muse Glimmer");
    CHECK(strcmp(hs.primary_info.arch, "muse-glimmer") == 0, "health arch muse-glimmer");

    tripi_server_models_destroy(sm);
    mock_factory_destroy(&fc);
}

int main(void) {
    test_group1_2_routing_aliases_snapshots_and_embeds();
    test_group3_simultaneous_streams_two_models();
    test_group4_failed_publication_and_device_conflict();
    test_group5_10_early_disconnect_and_reverse_teardown();
    test_group6_unload_during_active_response();
    test_group7_mkkv_isolation_and_bodyless_delete();
    test_group8_s1_controls_and_queue_mapping();
    test_group9_32_model_concurrent_churn_scrape();
    test_group11_ollama_http_multimodel_and_embed();
    test_group12_p3a_per_domain_fallback_metrics_and_unpinned_sched();
    test_group13_p42_embed_and_rerank_roles();
    test_group14_mkkv_cache_budget_env_vs_explicit();
    test_group15_muse_mkkv_supports_and_health();

    int pass = atomic_load(&g_pass);
    int fail = atomic_load(&g_fail);
    fprintf(stderr, "[test_server_models_unit] DONE: %d passed, %d failed\n", pass, fail);
    return (fail == 0 && pass > 0) ? 0 : 1;
}
