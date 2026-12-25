/*
 * test_server_admin_unit.c - Host ASan+UBSan+LSan + TSan Verification Suite for S6
 *                            (Real Ollama Residency / TTL Engine, Shared-Policy
 *                             Permission Checks, Scoped Admin Operations, Exact
 *                             Path-Suffix Validation, Lock-Free Drain Waits, and
 *                             Graceful SIGTERM over Live SSE & NDJSON Streams).
 *
 * Groups:
 *   Group 1 (FIRST, single-threaded parent -> TSan/POSIX-clean fork()):
 *     Fresh child loopback server with real TriPiServerLifecycle, TriPiAuth
 *     (scoped + --enable-admin), TriPiServerAdminContext, TriPiServerModels,
 *     TriPiScheduler, OpenAI SSE (tripi_server_pump_sse), and Ollama NDJSON
 *     (TriPiOllamaContext): probes + admin reload during DRAINING, resume to
 *     READY, then real SIGTERM while live SSE and NDJSON streams are in flight
 *     -> BOTH streams complete cleanly ([DONE] and "done":true), zero forced
 *     cancel, clean child exit(0) with zero leaks.
 *   Group 2:
 *     Ollama keep_alive parser (including sub-second ms & overflow/invalid),
 *     catalog default 300s vs legacy single-model default pinned (-1), actual
 *     runtime + device destruction at monotonic TTL expiry, positive TTL
 *     deadline refresh, and -1 pinning against TTL & LRU eviction.
 *   Group 3:
 *     Overlapping 0 / positive / pinned keep_alive policies: sticky 0 across
 *     overlapping leases, new acquires rejected (503 / DRAINING) while pending
 *     eviction, eviction only on FINAL matching lease release, reverse pin->0
 *     override, Gen 2 replacement generation never poisoned & stale Gen 1
 *     keep_alive=0 rejected without evicting Gen 2, plus 8-thread TSan stress.
 *   Group 4:
 *     Ollama empty prompt (/api/generate) & empty/omitted messages (/api/chat)
 *     load & unload pings WITHOUT inference (submit_calls == 0), TTL expiry
 *     after empty load ping, no lazy load on unload of EMPTY model, and normal
 *     prompt + keep_alive=0 running inference then evicting.
 *   Group 5:
 *     Scoped-mode cross-tenant keep_alive permission denial: non-admin tenant
 *     denied 403 on evict (0), pin (-1), evict with prompt (before inference!),
 *     and unpinning a pinned shared runtime; allowed 200 on positive TTL for
 *     unpinned runtime; admin key gets 503 when --enable-admin OFF and 200
 *     when --enable-admin ON.
 *   Group 6:
 *     Exact /unload & /reload suffix validation (pure parser + live HTTP,
 *     including slashed model IDs like org/model-a:q4) AND full 401/403/503
 *     admin auth denial matrix across NONE, LEGACY_KEY (NO implicit elevation!),
 *     and SCOPED (--enable-admin OFF vs ON) on all 4 admin routes.
 *   Group 7:
 *     Admin operations end-to-end: idempotent drain (202/202) & resume (200/200),
 *     probes + admin working during drain, resume rejected after terminal
 *     STOPPING (409) & drain rejected after STOPPING (503), unload/reload 404
 *     unknown, 409 already EMPTY, 503 busy/timeout restoring old READY gen
 *     while proving ZERO unrelated locks held across wait (concurrent /health +
 *     other-model reload proceed immediately), retry after timeout -> 200
 *     {id, state, generation}, reload failure -> 500 (FAULTED) + retry -> 200.
 */
#define _GNU_SOURCE

#include "tripi_auth.h"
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
#include "tripi_server_admin.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"
#include "tripi_server_models.h"
#include "tripi_time.h"
#include "tripi_tokenizer.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

static _Atomic int g_pass = 0;
static _Atomic int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        atomic_fetch_add(&g_pass, 1); \
    } else { \
        fprintf(stderr, "FAIL %s:%d (pid=%d): " fmt "\n", __FILE__, __LINE__, (int)getpid(), ##__VA_ARGS__); \
        atomic_fetch_add(&g_fail, 1); \
    } \
} while (0)

#define REQUIRE(cond, fmt, ...) do { \
    if (cond) { \
        atomic_fetch_add(&g_pass, 1); \
    } else { \
        fprintf(stderr, "FATAL %s:%d (pid=%d): " fmt "\n", __FILE__, __LINE__, (int)getpid(), ##__VA_ARGS__); \
        atomic_fetch_add(&g_fail, 1); \
        return; \
    } \
} while (0)

#define CHILD_CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHILD FAIL %s:%d (pid=%d): " fmt "\n", __FILE__, __LINE__, (int)getpid(), ##__VA_ARGS__); \
        _exit(1); \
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
};

typedef struct {
    SynSlot          live;
    SynSlot          slots[SYN_SLOTS];
    int32_t          forced_tok;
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
    SynSlotBlob b = { 0x53594E36u, sb->slots[s].n_pos, sb->slots[s].state, {0, 0} };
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
void tripi_runtime_pin_caller(TriPiRuntime *rt) { (void)rt; }
void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) { (void)rt; }
int  tripi_gemma4_inject_mkkv_v2(TriPiGemma4Runner *r, const uint8_t *b, size_t l, int32_t o, TriPiMkkvInjectStats *s, char *e, size_t c) { (void)r; (void)b; (void)l; (void)o; (void)s; (void)e; (void)c; return -1; }
int  tripi_gemma4_prefill(TriPiGemma4Runner *r, const int32_t *i, int n, bool d, bool c, int t, float *a, int *ar, float *ol, int32_t *ot) { (void)r; (void)i; (void)n; (void)d; (void)c; (void)t; (void)a; (void)ar; (void)ol; (void)ot; return -1; }
int  tripi_gemma4_prefill_embeds(TriPiGemma4Runner *r, const float *em, const int32_t *i, int n, bool d, bool c, int t, float *a, int *ar, float *ol, int32_t *ot) { (void)r; (void)em; (void)i; (void)n; (void)d; (void)c; (void)t; (void)a; (void)ar; (void)ol; (void)ot; return -1; }
bool tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r) { (void)r; return false; }
int  tripi_gemma4_prefill_topk(TriPiGemma4Runner *r, const float *e, const int32_t *i, int n, TriPiG4Topk *t) { (void)r; (void)e; (void)i; (void)n; (void)t; return -1; }
int  tripi_gemma4_step(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float *ol, int32_t *ot) { (void)r; (void)t; (void)c; (void)a; (void)ol; (void)ot; return -1; }
int  tripi_gemma4_step_topk(TriPiGemma4Runner *r, int32_t t, TriPiG4Topk *tk) { (void)r; (void)t; (void)tk; return -1; }
int  tripi_gemma4_step_penalized(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float rp, const int32_t *rec, int nr, int32_t *ot) { (void)r; (void)t; (void)c; (void)a; (void)rp; (void)rec; (void)nr; (void)ot; return -1; }
int  tripi_gemma4_head_last_topk(TriPiGemma4Runner *r, TriPiG4Topk *tk) { (void)r; (void)tk; return -1; }
int  tripi_gemma4_verify_batch(TriPiGemma4Runner *r, const int32_t *t, int m, int32_t *g, float *a, float *l) { (void)r; (void)t; (void)m; (void)g; (void)a; (void)l; return -1; }
int  tripi_gemma4_verify_batch_penalized(TriPiGemma4Runner *r, const int32_t *t, int m, float rp, const int32_t *rec, int nr, int32_t *g, float *a) { (void)r; (void)t; (void)m; (void)rp; (void)rec; (void)nr; (void)g; (void)a; return -1; }
void tripi_gemma4_commit_pos(TriPiGemma4Runner *r, int n) { (void)r; (void)n; }
void tripi_gemma4_stats(const TriPiGemma4Runner *r, TriPiGemma4Stats *out) { (void)r; if (out) memset(out, 0, sizeof(*out)); }
void tripi_gemma4_reset(TriPiGemma4Runner *r) { (void)r; }
int32_t tripi_gemma4_phys_offset(const TriPiGemma4Runner *r) { (void)r; return 0; }
int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r) { (void)r; return 0; }
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r) { (void)r; return 0; }
void    tripi_gemma4_slot_detach_active(TriPiGemma4Runner *r) { (void)r; }
int     tripi_gemma4_slot_reset(TriPiGemma4Runner *r, int s) { (void)r; (void)s; return -1; }
int     tripi_gemma4_slot_copy(TriPiGemma4Runner *r, int d, int s) { (void)r; (void)d; (void)s; return -1; }
int     tripi_gemma4_slot_save_live(TriPiGemma4Runner *r, int s) { (void)r; (void)s; return -1; }
int     tripi_gemma4_slot_load_live(TriPiGemma4Runner *r, int s) { (void)r; (void)s; return -1; }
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
 * Mock Runtime Factory with Device Tracking & Fault Injection
 * ============================================================================ */

typedef struct {
    pthread_mutex_t mu;
    _Atomic int     default_step_delay_us;
    char            fail_model_id[128];
    int             fail_remaining;
    _Atomic bool    skip_sched;
    _Atomic int     load_calls;
    _Atomic int     destroy_calls;
    _Atomic int     live_runtimes;
    _Atomic int     device_reserve_calls;
    _Atomic int     device_release_calls;
    _Atomic int     live_devices;
} MockFactoryCtx;

static void mock_factory_init(MockFactoryCtx *fc) {
    memset(fc, 0, sizeof(*fc));
    pthread_mutex_init(&fc->mu, NULL);
}

static void mock_factory_destroy(MockFactoryCtx *fc) {
    pthread_mutex_destroy(&fc->mu);
}

static void mock_factory_arm_fail(MockFactoryCtx *fc, const char *model_id, int count) {
    pthread_mutex_lock(&fc->mu);
    snprintf(fc->fail_model_id, sizeof(fc->fail_model_id), "%s", model_id ? model_id : "");
    fc->fail_remaining = count;
    pthread_mutex_unlock(&fc->mu);
}

static int mock_dev_reserve(const TriPiCatalogModelSpec *spec, void **out_dev_handle,
                            char *err_buf, size_t err_cap, void *user) {
    (void)spec; (void)err_buf; (void)err_cap;
    MockFactoryCtx *fc = (MockFactoryCtx *)user;
    int *tok = (int *)malloc(sizeof(int));
    if (!tok) return TRIPI_MM_ERR_OOM;
    *tok = atomic_fetch_add(&fc->device_reserve_calls, 1) + 1;
    atomic_fetch_add(&fc->live_devices, 1);
    if (out_dev_handle) *out_dev_handle = tok;
    return 0;
}

static void mock_dev_release(const TriPiCatalogModelSpec *spec, void *dev_handle, void *user) {
    (void)spec;
    MockFactoryCtx *fc = (MockFactoryCtx *)user;
    if (!dev_handle) return;
    atomic_fetch_add(&fc->device_release_calls, 1);
    atomic_fetch_sub(&fc->live_devices, 1);
    free(dev_handle);
}

static int mock_load_backend(const TriPiCatalogModelSpec *spec, void *dev_handle,
                             TriPiModelRuntime *rt, uint64_t *out_actual_bytes,
                             char *err_buf, size_t err_cap, void *user) {
    (void)dev_handle;
    MockFactoryCtx *fc = (MockFactoryCtx *)user;
    atomic_fetch_add(&fc->load_calls, 1);

    pthread_mutex_lock(&fc->mu);
    bool should_fail = (fc->fail_model_id[0] &&
                        strcmp(fc->fail_model_id, spec->id) == 0 &&
                        fc->fail_remaining > 0);
    if (should_fail) fc->fail_remaining--;
    pthread_mutex_unlock(&fc->mu);
    if (should_fail) {
        snprintf(err_buf, err_cap, "injected backend load failure for %s", spec->id);
        return -1;
    }

    TriPiEngine    *eng = (TriPiEngine *)calloc(1u, sizeof(TriPiEngine));
    SynBackend     *sb  = (SynBackend *)calloc(1u, sizeof(SynBackend));
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("syn-byte", 256);
    if (!eng || !sb || !tok) {
        free(eng); free(sb); tripi_tok_free(tok);
        snprintf(err_buf, err_cap, "OOM creating mock engine");
        return -1;
    }
    sb->forced_tok = 'A' + (int32_t)(spec->id[strlen(spec->id) - 1u] % 26);
    atomic_store(&sb->step_delay_us, atomic_load(&fc->default_step_delay_us));
    atomic_store(&sb->destroyed, false);

    eng->tok        = tok;
    eng->ops_ctx    = sb;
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
    eng->info.family    = TRIPI_FAMILY_DENSE;

    rt->eng       = eng;
    rt->owned_tok = tok;
    rt->tok       = tok;
    rt->info      = eng->info;
    rt->skip_default_sched = atomic_load(&fc->skip_sched);
    atomic_fetch_add(&fc->live_runtimes, 1);
    if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
    return 0;
}

static void mock_destroy_aux(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    (void)spec; (void)rt; (void)user;
}

static void mock_destroy_engine(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    (void)spec;
    MockFactoryCtx *fc = (MockFactoryCtx *)user;
    if (!rt || !rt->eng) return;
    SynBackend *sb = (SynBackend *)rt->eng->ops_ctx;
    if (sb) {
        CHECK(atomic_load(&sb->active_calls) == 0,
              "engine destroyed while active_calls=%d", atomic_load(&sb->active_calls));
        atomic_store(&sb->destroyed, true);
        free(sb);
    }
    free(rt->eng->h_buf);
    free(rt->eng->logits_buf);
    free(rt->eng->gen_out_buf);
    free(rt->eng->gen_itl_buf);
    free(rt->eng->gen_pass_ms_buf);
    free(rt->eng->gen_pass_toks_buf);
    pthread_mutex_destroy(&rt->eng->spec_prior_mu);
    free(rt->eng);
    rt->eng = NULL;
    if (rt->owned_tok) {
        tripi_tok_free(rt->owned_tok);
        rt->owned_tok = NULL;
        rt->tok = NULL;
    }
    atomic_fetch_add(&fc->destroy_calls, 1);
    atomic_fetch_sub(&fc->live_runtimes, 1);
}

static TriPiServerRuntimeFactory make_mock_factory(MockFactoryCtx *fc) {
    TriPiServerRuntimeFactory f;
    memset(&f, 0, sizeof(f));
    f.load_backend   = mock_load_backend;
    f.destroy_aux    = mock_destroy_aux;
    f.destroy_engine = mock_destroy_engine;
    f.device_reserve = mock_dev_reserve;
    f.device_release = mock_dev_release;
    f.user           = fc;
    return f;
}

/* ============================================================================
 * Auth Fixtures (Constant-Time SHA-256 Scoped Config Builder)
 * ============================================================================ */

static const char *K_TENANT_A_SECRET = "tripi-s6-secret-tenant-a-9f4e2a1b7c8d";
static const char *K_TENANT_B_SECRET = "tripi-s6-secret-tenant-b-3d6c5e8a2b1f";
static const char *K_METRICS_SECRET  = "tripi-s6-secret-metrics-7b2a4f9e1d3c";
static const char *K_ADMIN_SECRET    = "tripi-s6-secret-opsadmin-5a8d1c7e4b2f";
static const char *K_LEGACY_SECRET   = "tripi-s6-legacy-api-key-only-secret99";

static int build_scoped_auth(TriPiAuth *auth, bool enable_admin) {
    char sha_a[TRIPI_SHA256_HEX];
    char sha_b[TRIPI_SHA256_HEX];
    char sha_m[TRIPI_SHA256_HEX];
    char sha_adm[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(K_TENANT_A_SECRET, strlen(K_TENANT_A_SECRET), sha_a);
    tripi_sha256_bytes_hex(K_TENANT_B_SECRET, strlen(K_TENANT_B_SECRET), sha_b);
    tripi_sha256_bytes_hex(K_METRICS_SECRET,  strlen(K_METRICS_SECRET),  sha_m);
    tripi_sha256_bytes_hex(K_ADMIN_SECRET,    strlen(K_ADMIN_SECRET),    sha_adm);

    char cfg[4096];
    int n = snprintf(cfg, sizeof(cfg),
        "{"
        "  \"keys\": ["
        "    {\"key_id\":\"key-a\",\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-a\","
        "     \"scopes\":[\"inference\"],\"rpm\":1000,\"max_concurrent\":32,\"tpm\":1000000},"
        "    {\"key_id\":\"key-b\",\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-b\","
        "     \"scopes\":[\"inference\",\"metrics\"],\"rpm\":1000,\"max_concurrent\":32,\"tpm\":1000000},"
        "    {\"key_id\":\"key-m\",\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-m\","
        "     \"scopes\":[\"metrics\"],\"rpm\":1000,\"max_concurrent\":32,\"tpm\":1000000},"
        "    {\"key_id\":\"key-adm\",\"key_sha256\":\"%s\",\"tenant_id\":\"ops\","
        "     \"scopes\":[\"inference\",\"metrics\",\"admin\"],\"rpm\":1000,\"max_concurrent\":32,\"tpm\":1000000}"
        "  ]"
        "}",
        sha_a, sha_b, sha_m, sha_adm);
    if (n <= 0 || (size_t)n >= sizeof(cfg)) return -1;

    char err[256] = {0};
    if (tripi_auth_init_from_json(auth, cfg, (size_t)n, err, sizeof(err)) != 0) {
        fprintf(stderr, "build_scoped_auth failed: %s\n", err);
        return -1;
    }
    if (enable_admin) {
        if (tripi_auth_set_admin_enabled(auth, true) != 0) {
            tripi_auth_destroy(auth);
            return -1;
        }
    }
    return 0;
}

/* ============================================================================
 * Minimal Loopback HTTP Client Helpers (IPv4 127.0.0.1)
 * ============================================================================ */

typedef struct {
    int    status;
    char  *raw;
    size_t raw_len;
    char  *body;
    size_t body_len;
    bool   has_retry_after_1;
} HttpResp;

static void http_resp_free(HttpResp *r) {
    if (!r) return;
    free(r->raw);
    memset(r, 0, sizeof(*r));
}

static int tcp_connect_loopback(uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family      = AF_INET;
    sa.sin_port        = htons(port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        ssize_t w = send(fd, p + off, len - off, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

static int http_parse_raw(char *raw, size_t len, HttpResp *out) {
    memset(out, 0, sizeof(*out));
    out->raw     = raw;
    out->raw_len = len;
    if (len < 12u || strncmp(raw, "HTTP/1.", 7u) != 0) return -1;
    const char *sp = strchr(raw, ' ');
    if (!sp) return -1;
    out->status = atoi(sp + 1);
    char *sep = strstr(raw, "\r\n\r\n");
    if (!sep) return -1;
    out->body     = sep + 4;
    out->body_len = len - (size_t)(out->body - raw);
    size_t hdr_len = (size_t)(sep - raw);
    char *hdr_copy = (char *)malloc(hdr_len + 1u);
    if (hdr_copy) {
        memcpy(hdr_copy, raw, hdr_len);
        hdr_copy[hdr_len] = '\0';
        if (strstr(hdr_copy, "Retry-After: 1\r\n") != NULL ||
            (hdr_len >= 14u && strcmp(hdr_copy + hdr_len - 14u, "Retry-After: 1") == 0)) {
            out->has_retry_after_1 = true;
        }
        free(hdr_copy);
    }
    return 0;
}

static int http_do_one(uint16_t port, const char *method, const char *path,
                       const char *bearer_opt, const char *body_opt, HttpResp *out) {
    memset(out, 0, sizeof(*out));
    int fd = tcp_connect_loopback(port);
    if (fd < 0) return -1;

    size_t blen = body_opt ? strlen(body_opt) : 0u;
    char hdr[1024];
    int hlen = 0;
    if (bearer_opt && bearer_opt[0]) {
        hlen = snprintf(hdr, sizeof(hdr),
            "%s %s HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Authorization: Bearer %s\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            method, path, bearer_opt, blen);
    } else {
        hlen = snprintf(hdr, sizeof(hdr),
            "%s %s HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            method, path, blen);
    }
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr) ||
        write_all_fd(fd, hdr, (size_t)hlen) != 0 ||
        (blen > 0u && write_all_fd(fd, body_opt, blen) != 0)) {
        close(fd);
        return -1;
    }

    size_t cap = 4096u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); return -1; }
    for (;;) {
        struct pollfd pfd = { fd, POLLIN, 0 };
        int pr = poll(&pfd, 1, 10000);
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            break;
        }
        if (len + 1024u + 1u > cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(fd); return -1; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1u, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    close(fd);
    if (http_parse_raw(buf, len, out) != 0) {
        free(buf);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    return 0;
}

/* Direct in-process socketpair dispatch through a TriPiHttpRouter (ideal for
 * verifying terminal STOPPING responses after the accept loop has stopped). */
static int http_dispatch_socketpair(const TriPiHttpRouter *router,
                                    const char *method, const char *path,
                                    const char *bearer_opt, const char *body_opt,
                                    HttpResp *out) {
    memset(out, 0, sizeof(*out));
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;

    size_t blen = body_opt ? strlen(body_opt) : 0u;
    char hdr[1024];
    int hlen = 0;
    if (bearer_opt && bearer_opt[0]) {
        hlen = snprintf(hdr, sizeof(hdr),
            "%s %s HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Authorization: Bearer %s\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            method, path, bearer_opt, blen);
    } else {
        hlen = snprintf(hdr, sizeof(hdr),
            "%s %s HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            method, path, blen);
    }
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr) ||
        write_all_fd(sv[0], hdr, (size_t)hlen) != 0 ||
        (blen > 0u && write_all_fd(sv[0], body_opt, blen) != 0)) {
        close(sv[0]); close(sv[1]);
        return -1;
    }
    shutdown(sv[0], SHUT_WR);

    (void)tripi_http_dispatch_fd(router, sv[1]);
    close(sv[1]);

    size_t cap = 4096u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(sv[0]); return -1; }
    for (;;) {
        if (len + 1024u + 1u > cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(sv[0]); return -1; }
            buf = nb;
        }
        ssize_t r = recv(sv[0], buf + len, cap - len - 1u, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    close(sv[0]);
    if (http_parse_raw(buf, len, out) != 0) {
        free(buf);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    return 0;
}

typedef struct {
    uint16_t      port;
    const char   *path;
    const char   *bearer;
    const char   *body;
    const char   *first_marker;
    _Atomic bool  first_chunk_seen;
    _Atomic bool  finished;
    char         *raw;
    size_t        raw_len;
} StreamClientTask;

static void *stream_client_thread(void *arg) {
    StreamClientTask *t = (StreamClientTask *)arg;
    int fd = tcp_connect_loopback(t->port);
    if (fd < 0) {
        atomic_store(&t->finished, true);
        return NULL;
    }
    size_t blen = t->body ? strlen(t->body) : 0u;
    char hdr[1024];
    int hlen = snprintf(hdr, sizeof(hdr),
        "POST %s HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "%s%s%s"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        t->path,
        (t->bearer && t->bearer[0]) ? "Authorization: Bearer " : "",
        (t->bearer && t->bearer[0]) ? t->bearer : "",
        (t->bearer && t->bearer[0]) ? "\r\n" : "",
        blen);
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr) ||
        write_all_fd(fd, hdr, (size_t)hlen) != 0 ||
        (blen > 0u && write_all_fd(fd, t->body, blen) != 0)) {
        close(fd);
        atomic_store(&t->finished, true);
        return NULL;
    }

    size_t cap = 8192u;
    t->raw = (char *)malloc(cap);
    t->raw_len = 0u;
    if (t->raw) t->raw[0] = '\0';

    for (;;) {
        struct pollfd pfd = { fd, POLLIN, 0 };
        int pr = poll(&pfd, 1, 10000);
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            break;
        }
        if (t->raw_len + 2048u + 1u > cap) {
            cap *= 2u;
            char *nb = (char *)realloc(t->raw, cap);
            if (!nb) break;
            t->raw = nb;
        }
        ssize_t r = recv(fd, t->raw + t->raw_len, 2048u, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        t->raw_len += (size_t)r;
        t->raw[t->raw_len] = '\0';
        if (!atomic_load(&t->first_chunk_seen) && t->first_marker) {
            char *bs = strstr(t->raw, "\r\n\r\n");
            if (bs && strstr(bs + 4, t->first_marker) != NULL) {
                atomic_store(&t->first_chunk_seen, true);
            }
        }
    }
    close(fd);
    atomic_store(&t->finished, true);
    return NULL;
}

static bool wait_flag_true(const _Atomic bool *flag, int timeout_ms) {
    double dl = tripi_mono_sec() + (double)timeout_ms * 1e-3;
    while (tripi_mono_sec() < dl) {
        if (atomic_load(flag)) return true;
        usleep(5000);
    }
    return atomic_load(flag);
}

/* ============================================================================
 * Integrated S6 Loopback Test Server (Lifecycle + Auth + Admin + Models + Ollama)
 * ============================================================================ */

typedef struct {
    TriPiServerLifecycle     lifecycle;
    TriPiAuth                auth;
    bool                     auth_inited;
    TriPiMetrics            *metrics;
    MockFactoryCtx           fc;
    TriPiServerModels       *models;
    TriPiServerAdminContext  admin_ctx;
    TriPiHttpTransport       tp;
    TriPiHttpRouter          router;
    TriPiOllamaContext       ollama_ctx;
    int                      listen_fd;
    uint16_t                 port;
    pthread_t                serve_thread;
    bool                     serve_started;
    _Atomic int              ollama_submit_calls;
    _Atomic int              openai_submit_calls;
} AdminTestServer;

typedef struct {
    TriPiModelLease         lease;
    TriPiSchedReq          *sreq;
    const TriPiTokenizer   *tok;
    bool                    keep_alive_present;
    int64_t                 keep_alive_ms;
    TriPiKeepAlivePolicyCtx policy_ctx;
    bool                    residency_applied;
} TestOllamaHandle;

static void ts_authz_cb(TriPiHttpConn *conn, const TriPiHttpReq *req,
                        const TriPiHttpRoute *matched_route,
                        TriPiHttpAuthzDecision *decision, void *ctx) {
    AdminTestServer *ts = (AdminTestServer *)ctx;
    if (ts->auth_inited) {
        TriPiAuthPrincipal princ;
        memset(&princ, 0, sizeof(princ));
        (void)tripi_auth_authorize_http(&ts->auth, req, matched_route, &princ, decision);
        if (decision->action != TRIPI_HTTP_AUTHZ_ALLOW) return;
    }
    tripi_lifecycle_http_admit_cb(conn, req, matched_route, decision, &ts->lifecycle);
}

static void ts_handle_health(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    (void)req;
    AdminTestServer *ts = (AdminTestServer *)user;
    TriPiServerState st = tripi_lifecycle_state(&ts->lifecycle);
    TriPiServerHealthSummary hs;
    memset(&hs, 0, sizeof(hs));
    tripi_server_models_health_summary(ts->models, &hs);
    char body[512];
    snprintf(body, sizeof(body),
             "{\"status\":\"ok\",\"lifecycle_state\":\"%s\",\"ready\":%s,"
             "\"admin_enabled\":%s,\"models_configured\":%zu,\"models_loaded\":%u}",
             tripi_lifecycle_state_str(st),
             tripi_lifecycle_is_ready(&ts->lifecycle) ? "true" : "false",
             (ts->auth_inited && tripi_auth_admin_enabled(&ts->auth)) ? "true" : "false",
             hs.models_configured, hs.models_loaded);
    (void)tripi_http_conn_send_json(conn, 200, "OK", body, strlen(body));
}

static void ts_handle_metrics(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    (void)req;
    AdminTestServer *ts = (AdminTestServer *)user;
    if (!ts->metrics) {
        (void)tripi_http_conn_send_text(conn, 200, "OK",
                                        TRIPI_METRICS_PROMETHEUS_CONTENT_TYPE, "", 0u);
        return;
    }
    TriPiMetricsSnapshot *snap = (TriPiMetricsSnapshot *)calloc(1u, sizeof(TriPiMetricsSnapshot));
    if (!snap) {
        (void)tripi_http_conn_send_text(conn, 500, "Internal Server Error",
                                        "text/plain", "oom", 3u);
        return;
    }
    tripi_metrics_snapshot(ts->metrics, snap);
    size_t req_len = tripi_metrics_format_prometheus(snap, NULL, 0u);
    char *txt = (char *)malloc(req_len + 1u);
    if (txt) {
        size_t n = tripi_metrics_format_prometheus(snap, txt, req_len + 1u);
        (void)tripi_http_conn_send_text(conn, 200, "OK",
                                        TRIPI_METRICS_PROMETHEUS_CONTENT_TYPE, txt, n);
        free(txt);
    } else {
        (void)tripi_http_conn_send_text(conn, 500, "Internal Server Error",
                                        "text/plain", "oom", 3u);
    }
    free(snap);
}

static int ts_sse_wake_fd(void *h) { return tripi_sched_req_wake_fd((TriPiSchedReq *)h); }
static int ts_sse_drain_chunks(void *h, TriPiSseChunkCb cb, void *u) {
    return tripi_sched_req_drain_chunks((TriPiSchedReq *)h, cb, u);
}
static bool ts_sse_is_done(void *h) { return tripi_sched_req_is_done((TriPiSchedReq *)h); }
static bool ts_sse_was_cancelled(void *h) { return tripi_sched_req_was_cancelled((TriPiSchedReq *)h); }
static void ts_sse_cancel(void *h, const char *r) { tripi_sched_req_cancel((TriPiSchedReq *)h, r); }
static int  ts_sse_wait_done(void *h, TriPiGenStats *st) {
    return tripi_sched_req_wait_done((TriPiSchedReq *)h, NULL, NULL, st);
}

static void ts_handle_openai_chat(TriPiHttpConn *conn, const TriPiHttpReq *req, void *user) {
    AdminTestServer *ts = (AdminTestServer *)user;
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_json(conn, 400, "Bad Request",
                                        "{\"error\":\"invalid json\"}", 24u);
        return;
    }
    const char *req_model = tripi_json_get_str(j, "model", NULL);
    bool stream = tripi_json_get_bool(j, "stream", false);
    int max_tok = (int)tripi_json_get_i64(j, "max_tokens", 8);
    if (max_tok <= 0) max_tok = 8;

    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    int http_st = 200;
    char err[256] = {0};
    if (tripi_server_models_resolve_and_acquire(ts->models, req_model, TRIPI_SRV_OP_CHAT,
                                                false, &lease, &http_st,
                                                err, sizeof(err)) != TRIPI_SRV_MODELS_OK) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_json(conn, http_st, "Error",
                                        "{\"error\":\"acquire failed\"}", 26u);
        return;
    }
    TriPiModelRuntime *rt = (TriPiModelRuntime *)lease.runtime;
    int32_t pids[4] = { 'h', 'i', '!', '\n' };
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = pids;
    sub.n_prompt   = 4;
    sub.stream     = stream;
    sub.gp         = rt->default_gp;
    sub.gp.max_new = max_tok;

    TriPiSchedSubmitStatus sst = TRIPI_SCHED_OK;
    TriPiSchedReq *sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &sst);
    tripi_json_free(j);
    if (!sreq) {
        tripi_model_lease_release(&lease);
        (void)tripi_http_conn_send_json(conn, 503, "Service Unavailable",
                                        "{\"error\":\"submit failed\"}", 25u);
        return;
    }
    atomic_fetch_add(&ts->openai_submit_calls, 1);

    if (stream) {
        static const TriPiSsePumpSource k_src = {
            .wake_fd       = ts_sse_wake_fd,
            .drain_chunks  = ts_sse_drain_chunks,
            .is_done       = ts_sse_is_done,
            .was_cancelled = ts_sse_was_cancelled,
            .cancel        = ts_sse_cancel,
            .wait_done     = ts_sse_wait_done,
        };
        TriPiSsePumpParams p;
        memset(&p, 0, sizeof(p));
        p.req_id        = "chatcmpl-s6-1";
        p.model_name    = rt->model_id;
        p.created       = (long)time(NULL);
        p.is_chat       = true;
        p.include_usage = true;
        p.req_seq       = 1u;
        TriPiGenStats gst;
        memset(&gst, 0, sizeof(gst));
        (void)tripi_server_pump_sse(conn, &k_src, sreq, &p, &gst);
    } else {
        int32_t *gids = NULL;
        int ngen = 0;
        TriPiGenStats gst;
        memset(&gst, 0, sizeof(gst));
        int wrc = tripi_sched_req_wait_done(sreq, &gids, &ngen, &gst);
        free(gids);
        if (wrc == 0) {
            const char *ok_json = "{\"id\":\"chatcmpl-s6\",\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"}}]}";
            (void)tripi_http_conn_send_json(conn, 200, "OK", ok_json, strlen(ok_json));
        } else {
            (void)tripi_http_conn_send_json(conn, 503, "Service Unavailable",
                                            "{\"error\":\"cancelled\"}", 21u);
        }
    }
    tripi_sched_req_release(sreq);
    tripi_model_lease_release(&lease);
}

/* ---- Ollama backend callbacks mirroring tripi_server.c S6 wiring ---- */

static void ts_ollama_get_info(void *user, TriPiOllamaModelInfo *out) {
    (void)user;
    memset(out, 0, sizeof(*out));
    snprintf(out->model_name, sizeof(out->model_name), "m1");
    snprintf(out->arch, sizeof(out->arch), "synthetic-cpu");
    out->tmax = 512;
    tripi_gen_params_default(&out->default_gp);
}

static int ts_ollama_format_tags(void *user, TriPiJsonBuf *jb) {
    AdminTestServer *ts = (AdminTestServer *)user;
    return tripi_server_models_format_ollama_tags(ts->models, jb);
}

static int ts_ollama_format_ps(void *user, TriPiJsonBuf *jb) {
    AdminTestServer *ts = (AdminTestServer *)user;
    return tripi_server_models_format_ollama_ps(ts->models, jb);
}

static int ts_ollama_format_show(void *user, const char *req_model_opt, TriPiJsonBuf *jb,
                                 int *err_status, char *err_msg, size_t err_cap) {
    AdminTestServer *ts = (AdminTestServer *)user;
    return tripi_server_models_format_ollama_show(ts->models, req_model_opt, jb,
                                                  err_status, err_msg, err_cap);
}

static void ts_ollama_resolve_auth_from_req(AdminTestServer *ts,
                                            const TriPiOllamaGenReq *oreq,
                                            TriPiAuthPrincipal *out_princ,
                                            TriPiKeepAlivePolicyCtx *out_pol) {
    memset(out_princ, 0, sizeof(*out_princ));
    memset(out_pol, 0, sizeof(*out_pol));
    if (!ts || !ts->auth_inited || !oreq) return;
    TriPiAuthRawHeader hdrs[2];
    size_t nh = 0u;
    if (oreq->auth[0]) {
        hdrs[nh].name      = "Authorization";
        hdrs[nh].name_len  = 13u;
        hdrs[nh].value     = oreq->auth;
        hdrs[nh].value_len = strlen(oreq->auth);
        nh++;
    }
    if (oreq->api_key_hdr[0]) {
        hdrs[nh].name      = "X-API-Key";
        hdrs[nh].name_len  = 9u;
        hdrs[nh].value     = oreq->api_key_hdr;
        hdrs[nh].value_len = strlen(oreq->api_key_hdr);
        nh++;
    }
    TriPiAuthExtractedHeaders ex;
    memset(&ex, 0, sizeof(ex));
    char e[128] = {0};
    if (tripi_auth_parse_raw_headers(hdrs, nh, &ex, e, sizeof(e)) == 0) {
        TriPiHttpAuthzDecision dec;
        memset(&dec, 0, sizeof(dec));
        (void)tripi_auth_authorize_extracted(&ts->auth, "POST", "/api/chat", 0u,
                                             &ex, NULL, out_princ, &dec);
    }
    tripi_admin_build_keep_alive_policy_ctx(&ts->auth, out_princ, out_pol);
}

static int ts_ollama_keep_alive_ping_ex(void *user, TriPiHttpConn *conn,
                                        const TriPiHttpReq *http_req,
                                        const TriPiOllamaGenReq *oreq,
                                        char *out_model, size_t out_model_cap,
                                        int64_t *out_load_ns,
                                        int *err_status, char *err_msg, size_t err_cap) {
    (void)conn; (void)http_req;
    AdminTestServer *ts = (AdminTestServer *)user;
    if (out_load_ns) *out_load_ns = 0;

    TriPiModelManager *mgr = tripi_server_models_manager(ts->models);
    TriPiServerOpKind op = oreq->is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION;
    size_t idx = 0u;
    int rhttp = 400;
    if (tripi_server_models_resolve_index(ts->models, oreq->requested_model, op, true, &idx,
                                          &rhttp, err_msg, err_cap) != TRIPI_SRV_MODELS_OK) {
        if (err_status) *err_status = rhttp;
        return -1;
    }
    const TriPiCatalogModelSpec *spec = tripi_model_manager_spec_by_index(mgr, idx);
    if (!spec) {
        if (err_status) *err_status = 404;
        return -1;
    }
    snprintf(out_model, out_model_cap, "%s", spec->id);

    TriPiAuthPrincipal princ;
    TriPiKeepAlivePolicyCtx pol;
    ts_ollama_resolve_auth_from_req(ts, oreq, &princ, &pol);

    if (oreq->keep_alive_present) {
        int perm_http = 200;
        if (tripi_admin_check_keep_alive_permission(ts->auth_inited ? &ts->auth : NULL,
                                                    &princ, mgr, spec->id, oreq->keep_alive_ms,
                                                    &perm_http, err_msg, err_cap) != 0) {
            if (err_status) *err_status = perm_http;
            return -1;
        }
    }

    if (oreq->keep_alive_present && oreq->keep_alive_ms == 0) {
        TriPiKeepAliveResult kr;
        memset(&kr, 0, sizeof(kr));
        TriPiModelMgrStatus st = tripi_model_manager_apply_keep_alive_ms(
            mgr, spec->id, 0u, 0, &pol, &kr, err_msg, err_cap);
        if (st == TRIPI_MM_ERR_FORBIDDEN) {
            if (err_status) *err_status = 403;
            return -1;
        }
        if (st != TRIPI_MM_OK) {
            if (err_status) *err_status = 503;
            return -1;
        }
        if (kr.eviction_enqueued) {
            (void)tripi_model_manager_wait_destroys(mgr, 5000);
        }
        return 0;
    }

    TriPiModelLease lease;
    memset(&lease, 0, sizeof(lease));
    int ahttp = 500;
    TriPiServerModelsStatus ast = tripi_server_models_resolve_and_acquire(
        ts->models, spec->id, op, true, &lease, &ahttp, err_msg, err_cap);
    if (ast != TRIPI_SRV_MODELS_OK) {
        if (err_status) *err_status = ahttp;
        return -1;
    }
    TriPiModelRuntime *rt = (TriPiModelRuntime *)lease.runtime;
    if (out_load_ns && rt) *out_load_ns = rt->load_duration_ns;

    if (oreq->keep_alive_present) {
        TriPiKeepAliveResult kr;
        memset(&kr, 0, sizeof(kr));
        TriPiModelMgrStatus kst = tripi_model_manager_apply_keep_alive_and_release_ms(
            &lease, oreq->keep_alive_ms, &pol, &kr, err_msg, err_cap);
        if (kst == TRIPI_MM_ERR_FORBIDDEN) {
            if (err_status) *err_status = 403;
            return -1;
        }
        if (kst != TRIPI_MM_OK && kst != TRIPI_MM_ERR_STALE_LEASE) {
            if (err_status) *err_status = 503;
            return -1;
        }
    } else {
        tripi_model_lease_release(&lease);
    }
    return 0;
}

static int ts_ollama_submit(void *user, const TriPiOllamaGenReq *oreq, TriPiOllamaSubmitOut *out,
                            int *err_status, char *err_msg, size_t err_cap) {
    AdminTestServer *ts = (AdminTestServer *)user;
    TriPiModelManager *mgr = tripi_server_models_manager(ts->models);

    TriPiServerOpKind op = oreq->is_chat ? TRIPI_SRV_OP_CHAT : TRIPI_SRV_OP_COMPLETION;
    size_t idx = 0u;
    int rhttp = 400;
    if (tripi_server_models_resolve_index(ts->models, oreq->requested_model, op, true, &idx,
                                          &rhttp, err_msg, err_cap) != TRIPI_SRV_MODELS_OK) {
        if (err_status) *err_status = rhttp;
        return -1;
    }
    const TriPiCatalogModelSpec *spec = tripi_model_manager_spec_by_index(mgr, idx);
    if (!spec) {
        if (err_status) *err_status = 404;
        return -1;
    }

    TriPiAuthPrincipal princ;
    TriPiKeepAlivePolicyCtx pol;
    ts_ollama_resolve_auth_from_req(ts, oreq, &princ, &pol);

    /* Enforce scoped keep_alive permission BEFORE lazy load or inference submission! */
    if (oreq->keep_alive_present) {
        int perm_http = 200;
        if (tripi_admin_check_keep_alive_permission(ts->auth_inited ? &ts->auth : NULL,
                                                    &princ, mgr, spec->id, oreq->keep_alive_ms,
                                                    &perm_http, err_msg, err_cap) != 0) {
            if (err_status) *err_status = perm_http;
            return -1;
        }
    }

    TestOllamaHandle *oh = (TestOllamaHandle *)calloc(1u, sizeof(TestOllamaHandle));
    if (!oh) {
        if (err_status) *err_status = 500;
        return -1;
    }

    int ahttp = 500;
    TriPiServerModelsStatus ast = tripi_server_models_resolve_and_acquire(
        ts->models, spec->id, op, true, &oh->lease, &ahttp, err_msg, err_cap);
    if (ast != TRIPI_SRV_MODELS_OK) {
        free(oh);
        if (err_status) *err_status = ahttp;
        return -1;
    }

    TriPiModelRuntime *rt = (TriPiModelRuntime *)oh->lease.runtime;
    oh->tok                = rt->tok;
    oh->keep_alive_present = oreq->keep_alive_present;
    oh->keep_alive_ms      = oreq->keep_alive_ms;
    oh->policy_ctx         = pol;

    int32_t pids[4] = { 'o', 'l', 'l', '\n' };
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = pids;
    sub.n_prompt   = 4;
    sub.stream     = oreq->stream;
    sub.gp         = oreq->gp;
    if (sub.gp.max_new <= 0) sub.gp.max_new = 8;

    TriPiSchedSubmitStatus sst = TRIPI_SCHED_OK;
    oh->sreq = tripi_scheduler_submit_ex(rt->sched, &sub, &sst);
    if (!oh->sreq) {
        tripi_model_lease_release(&oh->lease);
        free(oh);
        if (err_status) *err_status = 503;
        snprintf(err_msg, err_cap, "scheduler submit failed");
        return -1;
    }

    /* Immediately arm sticky keep_alive=0 while active so concurrent acquires get 503 */
    if (oh->keep_alive_present && oh->keep_alive_ms == 0) {
        (void)tripi_model_manager_apply_keep_alive_ms(
            mgr, spec->id, oh->lease.generation, 0, &oh->policy_ctx, NULL, NULL, 0u);
    }

    atomic_fetch_add(&ts->ollama_submit_calls, 1);
    memset(out, 0, sizeof(*out));
    out->handle           = oh;
    out->req_seq          = 1u;
    out->load_duration_ns = rt->load_duration_ns;
    snprintf(out->resolved_model, sizeof(out->resolved_model), "%.*s",
             (int)(sizeof(out->resolved_model) - 1u), rt->model_id);
    snprintf(out->resolved_arch, sizeof(out->resolved_arch), "%.*s",
             (int)(sizeof(out->resolved_arch) - 1u), rt->info.arch);
    return 0;
}

static int ts_ollama_wake_fd(void *user, void *handle) {
    (void)user;
    TestOllamaHandle *oh = (TestOllamaHandle *)handle;
    return tripi_sched_req_wake_fd(oh->sreq);
}
static int ts_ollama_drain_chunks(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user) {
    (void)user;
    TestOllamaHandle *oh = (TestOllamaHandle *)handle;
    return tripi_sched_req_drain_chunks(oh->sreq, cb, cb_user);
}
static bool ts_ollama_is_done(void *user, void *handle) {
    (void)user;
    TestOllamaHandle *oh = (TestOllamaHandle *)handle;
    return tripi_sched_req_is_done(oh->sreq);
}
static bool ts_ollama_was_cancelled(void *user, void *handle) {
    (void)user;
    TestOllamaHandle *oh = (TestOllamaHandle *)handle;
    return tripi_sched_req_was_cancelled(oh->sreq);
}
static void ts_ollama_cancel(void *user, void *handle, const char *reason) {
    (void)user;
    TestOllamaHandle *oh = (TestOllamaHandle *)handle;
    tripi_sched_req_cancel(oh->sreq, reason);
}
static int ts_ollama_wait_done(void *user, void *handle, char **out_text, size_t *out_text_len,
                               TriPiGenStats *out_stats) {
    (void)user;
    TestOllamaHandle *oh = (TestOllamaHandle *)handle;
    int32_t *gids = NULL;
    int ngen = 0;
    int rc = tripi_sched_req_wait_done(oh->sreq, out_text ? &gids : NULL, out_text ? &ngen : NULL, out_stats);
    if (out_text) {
        if (rc == 0 && gids && ngen > 0 && oh->tok) {
            size_t tlen = 0u;
            *out_text = tripi_tok_decode(oh->tok, gids, ngen, true, &tlen);
            if (out_text_len) *out_text_len = *out_text ? tlen : 0u;
        } else {
            *out_text = strdup("");
            if (out_text_len) *out_text_len = 0u;
        }
        free(gids);
    }
    return rc;
}
static void ts_ollama_release(void *user, void *handle) {
    (void)user;
    TestOllamaHandle *oh = (TestOllamaHandle *)handle;
    if (!oh) return;
    if (oh->sreq) {
        if (!tripi_sched_req_is_done(oh->sreq)) {
            tripi_sched_req_cancel(oh->sreq, "release");
            (void)tripi_sched_req_wait_done(oh->sreq, NULL, NULL, NULL);
        }
        tripi_sched_req_release(oh->sreq);
        oh->sreq = NULL;
    }
    if (oh->lease.active) {
        if (oh->keep_alive_present && !oh->residency_applied) {
            oh->residency_applied = true;
            TriPiKeepAliveResult kr;
            memset(&kr, 0, sizeof(kr));
            (void)tripi_model_manager_apply_keep_alive_and_release_ms(
                &oh->lease, oh->keep_alive_ms, &oh->policy_ctx, &kr, NULL, 0u);
        } else {
            tripi_model_lease_release(&oh->lease);
        }
    }
    free(oh);
}

static void *ts_serve_thread_fn(void *arg) {
    AdminTestServer *ts = (AdminTestServer *)arg;
    TriPiLifecycleServeOpts sopts;
    memset(&sopts, 0, sizeof(sopts));
    sopts.allow_keep_alive = false;
    sopts.poll_interval_ms = 25;
    tripi_lifecycle_serve_loop(&ts->lifecycle, ts->listen_fd, &ts->router, &sopts);
    return NULL;
}

static void ts_force_cancel_cb(void *ctx) {
    AdminTestServer *ts = (AdminTestServer *)ctx;
    TriPiModelManager *mgr = tripi_server_models_manager(ts->models);
    size_t n = tripi_model_manager_model_count(mgr);
    for (size_t i = 0u; i < n; i++) {
        TriPiModelSnapshot snap;
        if (tripi_model_manager_snapshot_by_index(mgr, i, &snap) == TRIPI_MM_OK &&
            snap.state == TRIPI_MODEL_STATE_READY) {
            /* Rely on lifecycle socket shutdown & scheduler stop */
        }
    }
}

typedef enum {
    AUTH_SETUP_NONE       = 0,
    AUTH_SETUP_LEGACY_KEY = 1,
    AUTH_SETUP_SCOPED_OFF = 2,
    AUTH_SETUP_SCOPED_ON  = 3,
} AuthSetupMode;

static int admin_test_server_init(AdminTestServer *ts,
                                  const char *catalog_json,
                                  AuthSetupMode auth_mode,
                                  uint32_t shutdown_grace_ms,
                                  uint32_t model_drain_timeout_ms,
                                  uint32_t reaper_interval_ms,
                                  int step_delay_us,
                                  bool mark_ready) {
    memset(ts, 0, sizeof(*ts));
    ts->listen_fd = -1;

    char err[256] = {0};
    if (tripi_lifecycle_init(&ts->lifecycle, shutdown_grace_ms) != 0) return -1;
    ts->metrics = tripi_metrics_create(NULL);
    if (!ts->metrics) return -1;

    if (auth_mode == AUTH_SETUP_NONE) {
        if (tripi_auth_init_none(&ts->auth, err, sizeof(err)) != 0) goto fail;
        ts->auth_inited = true;
    } else if (auth_mode == AUTH_SETUP_LEGACY_KEY) {
        if (tripi_auth_init_legacy_key(&ts->auth, K_LEGACY_SECRET, err, sizeof(err)) != 0) goto fail;
        ts->auth_inited = true;
    } else if (auth_mode == AUTH_SETUP_SCOPED_OFF) {
        if (build_scoped_auth(&ts->auth, false) != 0) goto fail;
        ts->auth_inited = true;
    } else if (auth_mode == AUTH_SETUP_SCOPED_ON) {
        if (build_scoped_auth(&ts->auth, true) != 0) goto fail;
        ts->auth_inited = true;
    }

    mock_factory_init(&ts->fc);
    atomic_store(&ts->fc.default_step_delay_us, step_delay_us);
    TriPiServerRuntimeFactory fac = make_mock_factory(&ts->fc);

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    if (tripi_model_catalog_parse_json(catalog_json, strlen(catalog_json), &cat, err, sizeof(err)) != 0) {
        fprintf(stderr, "catalog parse err: %s\n", err);
        return -1;
    }

    TriPiServerModelsConfig mcfg;
    tripi_server_models_config_default(&mcfg);
    mcfg.mgr_cfg.default_drain_timeout_ms  = model_drain_timeout_ms;
    mcfg.mgr_cfg.shutdown_drain_timeout_ms = shutdown_grace_ms;
    mcfg.mgr_cfg.reaper_interval_ms        = reaper_interval_ms;

    ts->models = tripi_server_models_create(&cat, &fac, &mcfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    if (!ts->models) {
        fprintf(stderr, "models create err: %s\n", err);
        return -1;
    }
    if (tripi_server_models_preload(ts->models, err, sizeof(err)) != TRIPI_MM_OK) {
        fprintf(stderr, "models preload err: %s\n", err);
        return -1;
    }

    memset(&ts->tp, 0, sizeof(ts->tp));
    ts->tp.stop_efd = -1;
    tripi_lifecycle_bind_transport(&ts->lifecycle, &ts->tp);
    tripi_http_router_init(&ts->router, &ts->tp);
    tripi_http_router_set_authz(&ts->router, ts_authz_cb, ts);

    tripi_admin_ctx_init(&ts->admin_ctx, &ts->lifecycle,
                         tripi_server_models_manager(ts->models),
                         ts->auth_inited ? &ts->auth : NULL,
                         model_drain_timeout_ms);

    if (tripi_http_router_add_conn(&ts->router, "GET", "/health", false,
                                   TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL,
                                   ts_handle_health, ts) != 0) return -1;
    if (tripi_http_router_add_conn(&ts->router, "GET", "/ready", false,
                                   TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL,
                                   tripi_lifecycle_handle_ready, &ts->lifecycle) != 0) return -1;
    if (tripi_http_router_add_conn(&ts->router, "GET", "/metrics", false,
                                   TRIPI_HTTP_ROUTE_METRICS | TRIPI_HTTP_ROUTE_CONTROL,
                                   ts_handle_metrics, ts) != 0) return -1;
    if (tripi_http_router_add_conn(&ts->router, "POST", "/v1/chat/completions", false,
                                   TRIPI_HTTP_ROUTE_INFERENCE,
                                   ts_handle_openai_chat, ts) != 0) return -1;
    if (tripi_admin_register_routes(&ts->router, &ts->admin_ctx) != 0) return -1;

    TriPiOllamaBackend obe;
    memset(&obe, 0, sizeof(obe));
    obe.multi_model_mode          = true;
    obe.get_model_info            = ts_ollama_get_info;
    obe.submit                    = ts_ollama_submit;
    obe.wake_fd                   = ts_ollama_wake_fd;
    obe.drain_chunks              = ts_ollama_drain_chunks;
    obe.is_done                   = ts_ollama_is_done;
    obe.was_cancelled             = ts_ollama_was_cancelled;
    obe.cancel                    = ts_ollama_cancel;
    obe.wait_done                 = ts_ollama_wait_done;
    obe.release                   = ts_ollama_release;
    obe.format_tags               = ts_ollama_format_tags;
    obe.format_ps                 = ts_ollama_format_ps;
    obe.format_show               = ts_ollama_format_show;
    obe.handle_keep_alive_ping_ex = ts_ollama_keep_alive_ping_ex;
    tripi_ollama_ctx_init(&ts->ollama_ctx, &ts->tp, &obe, ts);
    if (tripi_ollama_register_routes(&ts->router, &ts->ollama_ctx) != 0) return -1;

    /* Bind ephemeral 127.0.0.1 TCP socket */
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return -1;
    int one = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family      = AF_INET;
    sa.sin_port        = 0;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) != 0 || listen(lfd, 32) != 0) {
        close(lfd);
        return -1;
    }
    socklen_t slen = sizeof(sa);
    if (getsockname(lfd, (struct sockaddr *)&sa, &slen) != 0) {
        close(lfd);
        return -1;
    }
    ts->listen_fd = lfd;
    ts->port      = ntohs(sa.sin_port);

    if (mark_ready) {
        tripi_lifecycle_set_readiness_components(&ts->lifecycle, true, true, true);
        if (tripi_lifecycle_mark_ready(&ts->lifecycle) != 0) goto fail;
    }
    return 0;

fail:
    if (ts->listen_fd >= 0) {
        close(ts->listen_fd);
        ts->listen_fd = -1;
    }
    if (ts->models) {
        (void)tripi_server_models_shutdown(ts->models, 1000);
        tripi_server_models_destroy(ts->models);
        ts->models = NULL;
    }
    if (ts->auth_inited) {
        tripi_auth_destroy(&ts->auth);
        ts->auth_inited = false;
    }
    if (ts->metrics) {
        tripi_metrics_destroy(ts->metrics);
        ts->metrics = NULL;
    }
    tripi_lifecycle_destroy(&ts->lifecycle);
    return -1;
}

static int admin_test_server_start(AdminTestServer *ts) {
    if (pthread_create(&ts->serve_thread, NULL, ts_serve_thread_fn, ts) != 0) return -1;
    ts->serve_started = true;
    return 0;
}

static void admin_test_server_stop_and_destroy(AdminTestServer *ts) {
    if (!ts) return;
    if (ts->serve_started) {
        tripi_lifecycle_trigger_shutdown(&ts->lifecycle);
        (void)pthread_join(ts->serve_thread, NULL);
        ts->serve_started = false;
        (void)tripi_lifecycle_run_shutdown(&ts->lifecycle, &ts->listen_fd,
                                           ts_force_cancel_cb, ts);
    } else if (ts->listen_fd >= 0) {
        close(ts->listen_fd);
        ts->listen_fd = -1;
    }
    tripi_ollama_ctx_destroy(&ts->ollama_ctx);
    if (ts->models) {
        (void)tripi_server_models_shutdown(ts->models, 5000);
        tripi_server_models_destroy(ts->models);
        ts->models = NULL;
    }
    if (ts->auth_inited) {
        tripi_auth_destroy(&ts->auth);
        ts->auth_inited = false;
    }
    if (ts->metrics) {
        tripi_metrics_destroy(ts->metrics);
        ts->metrics = NULL;
    }
    tripi_lifecycle_destroy(&ts->lifecycle);
    mock_factory_destroy(&ts->fc);
}

/* ============================================================================
 * Group 1: Fresh Child + Real SIGTERM During Live SSE & NDJSON + Drain/Admin
 * (MUST RUN FIRST while parent is strictly single-threaded for POSIX/TSan fork!)
 * ============================================================================ */

static const char *K_CAT_SINGLE_READY =
    "{"
    "  \"ram_budget_bytes\": 536870912,"
    "  \"models\": ["
    "    {\"id\":\"m1\",\"model_path\":\"/tmp/tripi_s6_m1.gguf\","
    "     \"role\":\"chat\",\"device_policy\":\"cpu\","
    "     \"resident_bytes\":67108864,\"preload\":true}"
    "  ]"
    "}";

static void test_group1_fork_sigterm_live_sse_and_ndjson(void) {
    int p_port[2];
    REQUIRE(pipe(p_port) == 0, "pipe");

    pid_t pid = fork();
    REQUIRE(pid >= 0, "fork");
    if (pid == 0) {
        close(p_port[0]);
        AdminTestServer ts;
        CHILD_CHECK(admin_test_server_init(&ts, K_CAT_SINGLE_READY, AUTH_SETUP_SCOPED_ON,
                                           5000u, 5000u, 100u, 15000 /* 15ms/tok */, true) == 0,
                    "child server init");
        CHILD_CHECK(tripi_lifecycle_install_signal_handlers(&ts.lifecycle) == 0,
                    "child install signal handlers");
        CHILD_CHECK(admin_test_server_start(&ts) == 0, "child start serve loop");

        uint16_t port = ts.port;
        CHILD_CHECK(write(p_port[1], &port, sizeof(port)) == (ssize_t)sizeof(port), "write port");
        close(p_port[1]);

        CHILD_CHECK(pthread_join(ts.serve_thread, NULL) == 0, "child join serve_thread");
        ts.serve_started = false;
        CHILD_CHECK(tripi_lifecycle_last_signal(&ts.lifecycle) == SIGTERM, "child observed SIGTERM");

        TriPiDrainOutcome out = tripi_lifecycle_run_shutdown(&ts.lifecycle, &ts.listen_fd,
                                                             ts_force_cancel_cb, &ts);
        CHILD_CHECK(out == TRIPI_DRAIN_CLEAN, "expected TRIPI_DRAIN_CLEAN, got %d", (int)out);
        CHILD_CHECK(!tripi_lifecycle_forced_cancel_triggered(&ts.lifecycle),
                    "expected zero forced cancel on clean drain");

        tripi_lifecycle_uninstall_signal_handlers(&ts.lifecycle);
        admin_test_server_stop_and_destroy(&ts);
        CHILD_CHECK(atomic_load(&ts.fc.live_runtimes) == 0 && atomic_load(&ts.fc.live_devices) == 0,
                    "child cleanly destroyed all runtimes & devices");
        exit(0); /* Runs LSan leak detection inside child! */
    }

    close(p_port[1]);
    uint16_t port = 0u;
    REQUIRE(read(p_port[0], &port, sizeof(port)) == (ssize_t)sizeof(port), "parent read port");
    close(p_port[0]);

    HttpResp r;
    CHECK(http_do_one(port, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200, "GET /health 200");
    http_resp_free(&r);
    CHECK(http_do_one(port, "GET", "/ready", NULL, NULL, &r) == 0 && r.status == 200, "GET /ready 200");
    http_resp_free(&r);

    /* Admin drain -> probes + admin remain usable, inference rejected 503 */
    CHECK(http_do_one(port, "POST", "/v1/admin/drain", K_ADMIN_SECRET, "", &r) == 0 && r.status == 202,
          "POST /v1/admin/drain 202 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(http_do_one(port, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /health 200 during drain");
    http_resp_free(&r);
    CHECK(http_do_one(port, "GET", "/ready", NULL, NULL, &r) == 0 && r.status == 503 && r.has_retry_after_1,
          "GET /ready 503 during drain");
    http_resp_free(&r);
    CHECK(http_do_one(port, "GET", "/metrics", K_METRICS_SECRET, NULL, &r) == 0 && r.status == 200,
          "GET /metrics 200 during drain");
    http_resp_free(&r);
    CHECK(http_do_one(port, "POST", "/v1/chat/completions", K_TENANT_A_SECRET,
                      "{\"model\":\"m1\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                      &r) == 0 && r.status == 503 && r.has_retry_after_1,
          "inference rejected 503 during drain");
    http_resp_free(&r);
    CHECK(http_do_one(port, "POST", "/v1/admin/models/m1/reload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"generation\":2") != NULL,
          "admin reload works during drain (got %d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* Resume -> READY again */
    CHECK(http_do_one(port, "POST", "/v1/admin/resume", K_ADMIN_SECRET, "", &r) == 0 && r.status == 200,
          "POST /v1/admin/resume 200 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(http_do_one(port, "GET", "/ready", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /ready 200 after resume");
    http_resp_free(&r);

    /* Launch live SSE + live NDJSON streams concurrently */
    StreamClientTask sse_t;
    memset(&sse_t, 0, sizeof(sse_t));
    sse_t.port         = port;
    sse_t.path         = "/v1/chat/completions";
    sse_t.bearer       = K_TENANT_A_SECRET;
    sse_t.body         = "{\"model\":\"m1\",\"stream\":true,\"max_tokens\":10,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
    sse_t.first_marker = "data:";

    StreamClientTask ndj_t;
    memset(&ndj_t, 0, sizeof(ndj_t));
    ndj_t.port         = port;
    ndj_t.path         = "/api/chat";
    ndj_t.bearer       = K_TENANT_A_SECRET;
    ndj_t.body         = "{\"model\":\"m1\",\"stream\":true,\"options\":{\"num_predict\":10},\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
    ndj_t.first_marker = "\"done\":false";

    pthread_t th_sse, th_ndj;
    REQUIRE(pthread_create(&th_sse, NULL, stream_client_thread, &sse_t) == 0, "spawn sse");
    REQUIRE(pthread_create(&th_ndj, NULL, stream_client_thread, &ndj_t) == 0, "spawn ndj");

    CHECK(wait_flag_true(&sse_t.first_chunk_seen, 4000), "SSE stream emitted first chunk");
    CHECK(wait_flag_true(&ndj_t.first_chunk_seen, 4000), "NDJSON stream emitted first chunk");

    /* Send real SIGTERM while BOTH streams are active */
    CHECK(kill(pid, SIGTERM) == 0, "kill(child, SIGTERM)");

    CHECK(pthread_join(th_sse, NULL) == 0, "join sse");
    CHECK(pthread_join(th_ndj, NULL) == 0, "join ndj");
    CHECK(sse_t.raw && strstr(sse_t.raw, "HTTP/1.1 200 OK") != NULL &&
          strstr(sse_t.raw, "data: [DONE]") != NULL,
          "live SSE stream finished cleanly under SIGTERM");
    CHECK(ndj_t.raw && strstr(ndj_t.raw, "HTTP/1.1 200 OK") != NULL &&
          strstr(ndj_t.raw, "\"done\":true") != NULL,
          "live NDJSON stream finished cleanly under SIGTERM");
    free(sse_t.raw);
    free(ndj_t.raw);

    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "child exited cleanly (status=0x%x)", status);
    printf("ok (1) fresh-process SIGTERM: probes+admin during drain, resume, graceful live SSE+NDJSON completion\n");
}

/* ============================================================================
 * Group 2: keep_alive Parser, Catalog 300s vs Legacy -1 Defaults, Real TTL Expiry
 * ============================================================================ */

static void test_group2_residency_ttl_defaults_and_parser(void) {
    /* 1. Parser checks (seconds + exact ms + overflow/invalid rejections) */
    int64_t ms = -999, sec = -999;
    TriPiJson *jv = NULL;

    jv = tripi_json_parse("\"5m\"", 4u);
    CHECK(tripi_ollama_parse_keep_alive_ms(jv, &ms) == 0 && ms == 300000LL, "5m -> 300000ms");
    CHECK(tripi_ollama_parse_keep_alive(jv, &sec) == 0 && sec == 300LL, "5m -> 300s");
    tripi_json_free(jv);

    jv = tripi_json_parse("\"1h30m\"", 7u);
    CHECK(tripi_ollama_parse_keep_alive_ms(jv, &ms) == 0 && ms == 5400000LL, "1h30m -> 5400000ms");
    tripi_json_free(jv);

    jv = tripi_json_parse("\"120ms\"", 7u);
    CHECK(tripi_ollama_parse_keep_alive_ms(jv, &ms) == 0 && ms == 120LL, "120ms preserved (not truncated to 0)");
    CHECK(tripi_ollama_parse_keep_alive(jv, &sec) == 0 && sec == 1LL, "120ms -> 1s (not 0)");
    tripi_json_free(jv);

    jv = tripi_json_parse("0", 1u);
    CHECK(tripi_ollama_parse_keep_alive_ms(jv, &ms) == 0 && ms == 0LL, "0 -> 0ms");
    tripi_json_free(jv);

    jv = tripi_json_parse("\"0s\"", 4u);
    CHECK(tripi_ollama_parse_keep_alive_ms(jv, &ms) == 0 && ms == 0LL, "0s -> 0ms");
    tripi_json_free(jv);

    jv = tripi_json_parse("-1", 2u);
    CHECK(tripi_ollama_parse_keep_alive_ms(jv, &ms) == 0 && ms == -1LL, "-1 -> pinned");
    tripi_json_free(jv);

    jv = tripi_json_parse("\"-5m\"", 5u);
    CHECK(tripi_ollama_parse_keep_alive_ms(jv, &ms) == 0 && ms == -1LL, "-5m -> pinned");
    tripi_json_free(jv);

    /* Reject invalid & overflow values */
    const char *bad_vals[] = { "\"\"", "\"abc\"", "\"999999999999s\"", "1e18", "true", "{}" };
    for (size_t i = 0u; i < sizeof(bad_vals) / sizeof(bad_vals[0]); i++) {
        jv = tripi_json_parse(bad_vals[i], strlen(bad_vals[i]));
        CHECK(tripi_ollama_parse_keep_alive_ms(jv, &ms) != 0, "reject bad keep_alive: %s", bad_vals[i]);
        tripi_json_free(jv);
    }

    /* 2. Catalog default TTL (300s, unpinned) vs legacy single-model default (pinned -1) */
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(K_CAT_SINGLE_READY, strlen(K_CAT_SINGLE_READY),
                                           &cat, err, sizeof(err)) == 0, "parse catalog");
    CHECK(cat.n_models == 1u && cat.models[0].ttl_seconds == 300LL && !cat.models[0].pinned,
          "catalog default TTL is 300s and unpinned");
    tripi_model_catalog_free(&cat);

    TriPiLegacyModelOpts lopts;
    tripi_legacy_model_opts_default(&lopts);
    lopts.model_path = "/tmp/tripi_s6_legacy.gguf";
    lopts.alias      = "legacy-m";
    TriPiModelCatalog lcat;
    tripi_model_catalog_init(&lcat);
    REQUIRE(tripi_model_catalog_synth_legacy(&lopts, &lcat, err, sizeof(err)) == 0, "synth legacy");
    CHECK(lcat.is_legacy_single && lcat.n_models == 1u &&
          lcat.models[0].ttl_seconds == -1LL && lcat.models[0].pinned,
          "legacy single-model entry defaults to pinned (-1)");
    tripi_model_catalog_free(&lcat);

    /* 3. Actual runtime & device destruction at monotonic TTL expiry + pin vs LRU */
    const char *two_cat =
        "{"
        "  \"ram_budget_bytes\": 134217728,"
        "  \"models\": ["
        "    {\"id\":\"m-ttl\",\"model_path\":\"/tmp/tripi_s6_ttl.gguf\","
        "     \"role\":\"chat\",\"device_policy\":\"cpu\","
        "     \"resident_bytes\":67108864,\"preload\":false},"
        "    {\"id\":\"m-pin\",\"model_path\":\"/tmp/tripi_s6_pin.gguf\","
        "     \"role\":\"chat\",\"device_policy\":\"cpu\","
        "     \"resident_bytes\":67108864,\"preload\":false},"
        "    {\"id\":\"m-third\",\"model_path\":\"/tmp/tripi_s6_third.gguf\","
        "     \"role\":\"chat\",\"device_policy\":\"cpu\","
        "     \"resident_bytes\":67108864,\"preload\":false}"
        "  ]"
        "}";
    MockFactoryCtx fc;
    mock_factory_init(&fc);
    atomic_store(&fc.skip_sched, true);
    TriPiServerRuntimeFactory fac = make_mock_factory(&fc);

    tripi_model_catalog_init(&cat);
    REQUIRE(tripi_model_catalog_parse_json(two_cat, strlen(two_cat), &cat, err, sizeof(err)) == 0,
            "parse two_cat");
    TriPiServerModelsConfig mcfg;
    tripi_server_models_config_default(&mcfg);
    mcfg.mgr_cfg.reaper_interval_ms = 20u;
    TriPiServerModels *sm = tripi_server_models_create(&cat, &fac, &mcfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL, "sm create");
    TriPiModelManager *mgr = tripi_server_models_manager(sm);

    /* Load m-ttl, set 120ms TTL, verify /api/ps lists it then monotonic reaper destroys runtime */
    TriPiModelLease l1;
    memset(&l1, 0, sizeof(l1));
    REQUIRE(tripi_model_manager_acquire(mgr, "m-ttl", &l1, err, sizeof(err)) == TRIPI_MM_OK, "acq m-ttl");
    TriPiKeepAliveResult kr;
    memset(&kr, 0, sizeof(kr));
    CHECK(tripi_model_manager_apply_keep_alive_and_release_ms(&l1, 120LL, NULL, &kr, err, sizeof(err)) == TRIPI_MM_OK,
          "apply 120ms TTL");
    CHECK(kr.effective_ttl_ms == 120LL && !kr.pinned && !kr.pending_evict, "120ms TTL active");
    CHECK(atomic_load(&fc.live_runtimes) == 1 && atomic_load(&fc.live_devices) == 1, "m-ttl live");

    TriPiJsonBuf psjb;
    tripi_jb_init(&psjb, 256u);
    CHECK(tripi_server_models_format_ollama_ps(sm, &psjb) == 0 &&
          strstr(psjb.buf, "\"m-ttl\"") != NULL, "/api/ps shows loaded m-ttl");
    tripi_jb_free(&psjb);

    /* Wait for automatic background monotonic reaper to destroy m-ttl */
    double dl = tripi_mono_sec() + 2.0;
    while (tripi_mono_sec() < dl && atomic_load(&fc.live_runtimes) > 0) usleep(15000);
    (void)tripi_model_manager_wait_destroys(mgr, 2000);

    TriPiModelSnapshot snap;
    CHECK(tripi_model_manager_snapshot(mgr, "m-ttl", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_EMPTY, "m-ttl destroyed at TTL expiry");
    CHECK(atomic_load(&fc.destroy_calls) == 1 && atomic_load(&fc.live_runtimes) == 0 &&
          atomic_load(&fc.live_devices) == 0, "actual runtime + device destroyed on TTL expiry");

    tripi_jb_init(&psjb, 256u);
    CHECK(tripi_server_models_format_ollama_ps(sm, &psjb) == 0 &&
          strstr(psjb.buf, "\"m-ttl\"") == NULL, "/api/ps omits expired m-ttl");
    tripi_jb_free(&psjb);

    /* Positive TTL extension + pinning (-1) against TTL and LRU eviction:
     * Load m-pin (pin -1) and m-ttl (500ms TTL). Both fill 128MiB budget.
     * Then acquire m-third (64MiB) -> MUST LRU-evict unpinned m-ttl, keeping m-pin READY! */
    TriPiModelLease lp, lt, l3;
    memset(&lp, 0, sizeof(lp)); memset(&lt, 0, sizeof(lt)); memset(&l3, 0, sizeof(l3));
    REQUIRE(tripi_model_manager_acquire(mgr, "m-pin", &lp, err, sizeof(err)) == TRIPI_MM_OK, "acq m-pin");
    CHECK(tripi_model_manager_apply_keep_alive_and_release_ms(&lp, -1LL, NULL, &kr, err, sizeof(err)) == TRIPI_MM_OK &&
          kr.pinned && kr.effective_ttl_ms == -1LL, "pin m-pin");

    REQUIRE(tripi_model_manager_acquire(mgr, "m-ttl", &lt, err, sizeof(err)) == TRIPI_MM_OK, "acq m-ttl 2");
    CHECK(tripi_model_manager_apply_keep_alive_and_release_ms(&lt, 5000LL, NULL, &kr, err, sizeof(err)) == TRIPI_MM_OK &&
          !kr.pinned, "set positive TTL on m-ttl");

    REQUIRE(tripi_model_manager_acquire(mgr, "m-third", &l3, err, sizeof(err)) == TRIPI_MM_OK, "acq m-third");
    tripi_model_lease_release(&l3);
    (void)tripi_model_manager_wait_destroys(mgr, 2000);

    CHECK(tripi_model_manager_snapshot(mgr, "m-pin", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_READY && snap.pinned,
          "pinned m-pin survived LRU eviction");
    CHECK(tripi_model_manager_snapshot(mgr, "m-ttl", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_EMPTY,
          "unpinned m-ttl evicted by LRU instead of pinned m-pin");

    (void)tripi_server_models_shutdown(sm, 3000);
    tripi_server_models_destroy(sm);
    CHECK(atomic_load(&fc.live_runtimes) == 0 && atomic_load(&fc.live_devices) == 0,
          "Group 2 clean zero leaks");
    mock_factory_destroy(&fc);
    printf("ok (2) keep_alive parser, catalog 300s vs legacy -1 defaults, real monotonic TTL destroy & pin protection\n");
}

/* ============================================================================
 * Group 3: Overlapping keep_alive Policies, Sticky 0, Gen Safety & TSan Stress
 * ============================================================================ */

typedef struct {
    TriPiModelManager *mgr;
    int                tid;
    _Atomic int       *ok_ops;
} StressArg;

static void *keep_alive_stress_thread(void *arg) {
    StressArg *sa = (StressArg *)arg;
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(sa->tid + 1) * 0xBF58476D1CE4E5B9ULL;
    for (int i = 0; i < 40; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int choice = (int)((rng >> 32) % 4u);
        int64_t ttl_ms = (choice == 0) ? 0LL : (choice == 1) ? 40LL : (choice == 2) ? 300000LL : -1LL;

        TriPiModelLease l;
        memset(&l, 0, sizeof(l));
        TriPiModelMgrStatus st = tripi_model_manager_acquire_ex(sa->mgr, "m1", 25u, &l, NULL, 0u);
        if (st == TRIPI_MM_OK) {
            usleep(200);
            TriPiKeepAliveResult kr;
            memset(&kr, 0, sizeof(kr));
            TriPiModelMgrStatus kst = tripi_model_manager_apply_keep_alive_and_release_ms(
                &l, ttl_ms, NULL, &kr, NULL, 0u);
            if (kst == TRIPI_MM_OK || kst == TRIPI_MM_ERR_STALE_LEASE) {
                atomic_fetch_add(sa->ok_ops, 1);
            }
        } else if (st == TRIPI_MM_ERR_DRAINING || st == TRIPI_MM_ERR_TIMEOUT) {
            /* Expected when another thread armed sticky keep_alive=0 */
            TriPiModelSnapshot snap;
            (void)tripi_model_manager_snapshot(sa->mgr, "m1", &snap);
            (void)tripi_model_manager_reap_expired(sa->mgr);
        }
    }
    return NULL;
}

static void test_group3_overlapping_keep_alive_and_gen_safety(void) {
    MockFactoryCtx fc;
    mock_factory_init(&fc);
    atomic_store(&fc.skip_sched, true);
    TriPiServerRuntimeFactory fac = make_mock_factory(&fc);

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(K_CAT_SINGLE_READY, strlen(K_CAT_SINGLE_READY),
                                           &cat, err, sizeof(err)) == 0, "parse cat");
    TriPiServerModelsConfig mcfg;
    tripi_server_models_config_default(&mcfg);
    mcfg.mgr_cfg.reaper_interval_ms = 50u;

    TriPiServerModels *sm = tripi_server_models_create(&cat, &fac, &mcfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    REQUIRE(sm != NULL, "create sm");
    REQUIRE(tripi_server_models_preload(sm, err, sizeof(err)) == TRIPI_MM_OK, "preload");
    TriPiModelManager *mgr = tripi_server_models_manager(sm);

    /* Case A: Overlapping leases: Lease A sets keep_alive=0 (sticky), Lease B sets 300s ->
     * new acquire rejected (DRAINING/503) while B active; Gen 1 destroyed ONLY when B releases! */
    TriPiModelLease la, lb, lc;
    memset(&la, 0, sizeof(la)); memset(&lb, 0, sizeof(lb)); memset(&lc, 0, sizeof(lc));
    REQUIRE(tripi_model_manager_acquire(mgr, "m1", &la, err, sizeof(err)) == TRIPI_MM_OK, "acq A");
    REQUIRE(tripi_model_manager_acquire(mgr, "m1", &lb, err, sizeof(err)) == TRIPI_MM_OK, "acq B");
    CHECK(la.generation == 1u && lb.generation == 1u, "both leases on Gen 1");

    TriPiKeepAliveResult kra, krb;
    memset(&kra, 0, sizeof(kra)); memset(&krb, 0, sizeof(krb));
    CHECK(tripi_model_manager_apply_keep_alive_and_release_ms(&la, 0LL, NULL, &kra, err, sizeof(err)) == TRIPI_MM_OK,
          "Lease A applies sticky 0");
    CHECK(kra.pending_evict && !kra.eviction_enqueued,
          "sticky 0 armed while Lease B active; NOT evicted early");
    CHECK(atomic_load(&fc.live_runtimes) == 1 && atomic_load(&fc.destroy_calls) == 0,
          "Gen 1 still alive while Lease B held");

    /* Snapshot reports pending_evict=true & ttl_ms=0 while pending */
    TriPiModelSnapshot snap;
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.pending_evict && snap.ttl_ms == 0LL && snap.active_leases == 1u,
          "snapshot reflects pending_evict while Lease B active");

    /* New acquisition MUST be rejected with TRIPI_MM_ERR_DRAINING during pending eviction */
    TriPiModelMgrStatus c_st = tripi_model_manager_acquire_ex(mgr, "m1", 0u, &lc, err, sizeof(err));
    CHECK(c_st == TRIPI_MM_ERR_DRAINING, "new acquire rejected during pending eviction (got %s)",
          tripi_model_mgr_status_name(c_st));

    /* Lease B finishes with positive 300s -> sticky 0 wins, final release triggers eviction! */
    CHECK(tripi_model_manager_apply_keep_alive_and_release_ms(&lb, 300000LL, NULL, &krb, err, sizeof(err)) == TRIPI_MM_OK,
          "Lease B applies 300s + releases");
    CHECK(krb.overridden_by_sticky_zero && krb.eviction_enqueued,
          "positive 300s overridden by sticky 0 & final lease enqueued eviction");
    (void)tripi_model_manager_wait_destroys(mgr, 2000);
    CHECK(atomic_load(&fc.destroy_calls) == 1 && atomic_load(&fc.live_runtimes) == 0,
          "Gen 1 destroyed after final lease release");
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_EMPTY, "m1 is EMPTY after sticky-0 eviction");

    /* Case B: Replacement Gen 2 inherits catalog default (300s, NOT poisoned to 0!),
     * and stale keep_alive=0 targeting Gen 1 NEVER evicts Gen 2! */
    TriPiModelLease l2a, l2b;
    memset(&l2a, 0, sizeof(l2a)); memset(&l2b, 0, sizeof(l2b));
    REQUIRE(tripi_model_manager_acquire(mgr, "m1", &l2a, err, sizeof(err)) == TRIPI_MM_OK, "acq Gen 2");
    CHECK(l2a.generation == 2u, "replacement generation is Gen 2");
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          !snap.pending_evict && snap.ttl_seconds == 300LL && !snap.pinned,
          "Gen 2 cleanly inherited catalog 300s TTL (not poisoned by Gen 1 keep_alive=0)");

    TriPiKeepAliveResult kstale;
    memset(&kstale, 0, sizeof(kstale));
    TriPiModelMgrStatus sst = tripi_model_manager_apply_keep_alive_ms(
        mgr, "m1", /*target_generation=*/1u, 0LL, NULL, &kstale, err, sizeof(err));
    CHECK(sst == TRIPI_MM_ERR_STALE_LEASE && kstale.ignored_stale_generation,
          "stale Gen 1 keep_alive=0 rejected without touching Gen 2");
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_READY && snap.generation == 2u && !snap.pending_evict,
          "Gen 2 remains READY & healthy after stale Gen 1 keep_alive=0");

    /* Case C: Reverse order on Gen 2: Lease 2A pins (-1), overlapping Lease 2B sets 0 ->
     * sticky 0 overrides pin and evicts Gen 2 on final release! */
    REQUIRE(tripi_model_manager_acquire(mgr, "m1", &l2b, err, sizeof(err)) == TRIPI_MM_OK, "acq Gen 2B");
    CHECK(tripi_model_manager_apply_keep_alive_and_release_ms(&l2a, -1LL, NULL, &kra, err, sizeof(err)) == TRIPI_MM_OK &&
          kra.pinned && !kra.pending_evict, "Lease 2A pins Gen 2");
    CHECK(tripi_model_manager_apply_keep_alive_and_release_ms(&l2b, 0LL, NULL, &krb, err, sizeof(err)) == TRIPI_MM_OK &&
          krb.pending_evict && krb.eviction_enqueued, "Lease 2B sticky 0 overrides pin & evicts Gen 2");
    (void)tripi_model_manager_wait_destroys(mgr, 2000);
    CHECK(atomic_load(&fc.destroy_calls) == 2 && atomic_load(&fc.live_runtimes) == 0,
          "Gen 2 destroyed by sticky 0 overriding pin");

    /* Case D: Overlapping sticky 0 vs pinned (-1) in reverse order (0 first, -1 second) */
    TriPiModelLease l3a, l3b;
    memset(&l3a, 0, sizeof(l3a)); memset(&l3b, 0, sizeof(l3b));
    REQUIRE(tripi_model_manager_acquire(mgr, "m1", &l3a, err, sizeof(err)) == TRIPI_MM_OK, "acq Gen 3A");
    REQUIRE(tripi_model_manager_acquire(mgr, "m1", &l3b, err, sizeof(err)) == TRIPI_MM_OK, "acq Gen 3B");
    CHECK(tripi_model_manager_apply_keep_alive_and_release_ms(&l3a, 0LL, NULL, &kra, err, sizeof(err)) == TRIPI_MM_OK &&
          kra.pending_evict && !kra.eviction_enqueued, "Gen 3A sets sticky 0");
    CHECK(tripi_model_manager_apply_keep_alive_and_release_ms(&l3b, -1LL, NULL, &krb, err, sizeof(err)) == TRIPI_MM_OK &&
          krb.overridden_by_sticky_zero && krb.eviction_enqueued,
          "Gen 3B pin (-1) overridden by sticky 0 & evicts on final release");
    (void)tripi_model_manager_wait_destroys(mgr, 2000);
    CHECK(atomic_load(&fc.destroy_calls) == 3 && atomic_load(&fc.live_runtimes) == 0,
          "Gen 3 destroyed");

    /* Case E: 8-thread concurrent TSan stress test */
    pthread_t ths[8];
    StressArg sargs[8];
    _Atomic int ok_ops = 0;
    for (int i = 0; i < 8; i++) {
        sargs[i].mgr    = mgr;
        sargs[i].tid    = i;
        sargs[i].ok_ops = &ok_ops;
        REQUIRE(pthread_create(&ths[i], NULL, keep_alive_stress_thread, &sargs[i]) == 0, "spawn stress");
    }
    for (int i = 0; i < 8; i++) CHECK(pthread_join(ths[i], NULL) == 0, "join stress");
    CHECK(atomic_load(&ok_ops) > 0, "8-thread stress completed %d keep_alive ops", atomic_load(&ok_ops));

    (void)tripi_server_models_shutdown(sm, 3000);
    tripi_server_models_destroy(sm);
    CHECK(atomic_load(&fc.live_runtimes) == 0 && atomic_load(&fc.live_devices) == 0,
          "Group 3 clean zero leaks after TSan stress");
    mock_factory_destroy(&fc);
    printf("ok (3) overlapping keep_alive (sticky 0, pin override, Gen 2 protection, 8-thread TSan stress)\n");
}

/* ============================================================================
 * Group 4: Ollama Empty Prompt / Empty Message Load & Unload Pings (No Inference)
 * ============================================================================ */

static const char *K_CAT_TWO_UNLOADED =
    "{"
    "  \"ram_budget_bytes\": 536870912,"
    "  \"models\": ["
    "    {\"id\":\"m1\",\"model_path\":\"/tmp/tripi_s6_m1.gguf\","
    "     \"role\":\"chat\",\"device_policy\":\"cpu\","
    "     \"resident_bytes\":67108864,\"preload\":false},"
    "    {\"id\":\"m2\",\"model_path\":\"/tmp/tripi_s6_m2.gguf\","
    "     \"role\":\"chat\",\"device_policy\":\"cpu\","
    "     \"resident_bytes\":67108864,\"preload\":false}"
    "  ]"
    "}";

static void test_group4_ollama_empty_pings_no_inference(void) {
    AdminTestServer ts;
    REQUIRE(admin_test_server_init(&ts, K_CAT_TWO_UNLOADED, AUTH_SETUP_NONE,
                                   3000u, 3000u, 20u, 0, true) == 0, "init Group 4 server");
    REQUIRE(admin_test_server_start(&ts) == 0, "start Group 4 server");
    TriPiModelManager *mgr = tripi_server_models_manager(ts.models);

    HttpResp r;
    TriPiModelSnapshot snap;

    /* 1. /api/generate empty prompt load ping with 120ms TTL -> loads WITHOUT inference, then TTL destroys */
    CHECK(http_do_one(ts.port, "POST", "/api/generate", NULL,
                      "{\"model\":\"m1\",\"prompt\":\"\",\"keep_alive\":\"120ms\"}", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"done\":true") != NULL &&
          strstr(r.body, "\"done_reason\":\"load\"") != NULL,
          "/api/generate empty prompt load ping 200 (st=%d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(atomic_load(&ts.ollama_submit_calls) == 0, "empty generate ping ran ZERO inference");
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_READY && atomic_load(&ts.fc.live_runtimes) == 1,
          "m1 loaded by empty prompt ping");

    double dl = tripi_mono_sec() + 2.0;
    while (tripi_mono_sec() < dl && atomic_load(&ts.fc.live_runtimes) > 0) usleep(15000);
    (void)tripi_model_manager_wait_destroys(mgr, 2000);
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_EMPTY && atomic_load(&ts.fc.destroy_calls) == 1,
          "m1 destroyed at 120ms TTL after empty load ping");

    /* 2. /api/chat empty messages [] load ping -> loads WITHOUT inference */
    CHECK(http_do_one(ts.port, "POST", "/api/chat", NULL,
                      "{\"model\":\"m1\",\"messages\":[],\"keep_alive\":\"5m\"}", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"done\":true") != NULL &&
          strstr(r.body, "\"done_reason\":\"load\"") != NULL,
          "/api/chat empty messages load ping 200 (st=%d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(atomic_load(&ts.ollama_submit_calls) == 0, "empty chat ping ran ZERO inference");
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_READY && snap.generation == 2u,
          "m1 loaded to Gen 2 by empty chat ping");

    /* 3. /api/chat empty messages [] unload ping (keep_alive: 0) -> unloads WITHOUT inference */
    CHECK(http_do_one(ts.port, "POST", "/api/chat", NULL,
                      "{\"model\":\"m1\",\"messages\":[],\"keep_alive\":0}", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"done\":true") != NULL &&
          strstr(r.body, "\"done_reason\":\"unload\"") != NULL,
          "/api/chat empty messages unload ping 200 (st=%d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);
    CHECK(atomic_load(&ts.ollama_submit_calls) == 0, "empty chat unload ping ran ZERO inference");
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_EMPTY && atomic_load(&ts.fc.destroy_calls) == 2,
          "m1 actually destroyed by empty chat unload ping");

    /* 4. Unload ping on ALREADY EMPTY m1 MUST NOT lazily load just to unload */
    int loads_before = atomic_load(&ts.fc.load_calls);
    CHECK(http_do_one(ts.port, "POST", "/api/generate", NULL,
                      "{\"model\":\"m1\",\"prompt\":\"\",\"keep_alive\":0}", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"done_reason\":\"unload\"") != NULL,
          "unload ping on EMPTY model returns 200 unload");
    http_resp_free(&r);
    CHECK(atomic_load(&ts.fc.load_calls) == loads_before && atomic_load(&ts.ollama_submit_calls) == 0,
          "unload ping on EMPTY model did NOT lazy-load or run inference");

    /* 5. Omitted messages / omitted prompt with keep_alive */
    CHECK(http_do_one(ts.port, "POST", "/api/chat", NULL,
                      "{\"model\":\"m2\",\"keep_alive\":\"5m\"}", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"done_reason\":\"load\"") != NULL,
          "/api/chat omitted messages + keep_alive loads m2");
    http_resp_free(&r);
    CHECK(tripi_model_manager_snapshot(mgr, "m2", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_READY, "m2 READY");
    CHECK(http_do_one(ts.port, "POST", "/api/generate", NULL,
                      "{\"model\":\"m2\",\"keep_alive\":0}", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"done_reason\":\"unload\"") != NULL,
          "/api/generate omitted prompt + keep_alive:0 unloads m2");
    http_resp_free(&r);
    CHECK(tripi_model_manager_snapshot(mgr, "m2", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_EMPTY && atomic_load(&ts.ollama_submit_calls) == 0,
          "m2 unloaded cleanly with zero inference");

    /* 6. Non-boolean archive_opt_out rejected with 400 (never silently ignored/archived) */
    CHECK(http_do_one(ts.port, "POST", "/api/chat", NULL,
                      "{\"model\":\"m1\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                      "\"archive_opt_out\":\"true\"}", &r) == 0 &&
          r.status == 400 && strstr(r.body, "archive_opt_out") != NULL,
          "/api/chat rejects string archive_opt_out -> 400 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/api/generate", NULL,
                      "{\"model\":\"m1\",\"prompt\":\"hi\",\"archive_opt_out\":1}", &r) == 0 &&
          r.status == 400 && strstr(r.body, "archive_opt_out") != NULL,
          "/api/generate rejects numeric archive_opt_out -> 400 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(atomic_load(&ts.ollama_submit_calls) == 0,
          "rejected non-boolean archive_opt_out ran ZERO inference");

    /* 7. Real prompt + keep_alive: 0 + valid boolean archive_opt_out runs inference AND then evicts */
    CHECK(http_do_one(ts.port, "POST", "/api/generate", NULL,
                      "{\"model\":\"m1\",\"prompt\":\"hello\",\"stream\":false,"
                      "\"archive_opt_out\":true,\"keep_alive\":0}",
                      &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"done\":true") != NULL,
          "/api/generate real prompt + keep_alive:0 returns 200");
    http_resp_free(&r);
    (void)tripi_model_manager_wait_destroys(mgr, 2000);
    CHECK(atomic_load(&ts.ollama_submit_calls) == 1, "real prompt ran exactly 1 inference");
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_EMPTY && atomic_load(&ts.fc.live_runtimes) == 0,
          "m1 evicted immediately after real inference with keep_alive:0");

    admin_test_server_stop_and_destroy(&ts);
    printf("ok (4) Ollama empty prompt/messages load & unload pings without inference + prompt keep_alive:0 eviction\n");
}

/* ============================================================================
 * Group 5: Scoped-Mode Cross-Tenant keep_alive Permission Denial
 * ============================================================================ */

static void test_group5_scoped_cross_tenant_keep_alive_policy(void) {
    /* Part A: Scoped mode with --enable-admin OFF */
    {
        AdminTestServer ts;
        REQUIRE(admin_test_server_init(&ts, K_CAT_TWO_UNLOADED, AUTH_SETUP_SCOPED_OFF,
                                       3000u, 3000u, 100u, 0, true) == 0, "init Group 5A");
        REQUIRE(admin_test_server_start(&ts) == 0, "start Group 5A");
        TriPiModelManager *mgr = tripi_server_models_manager(ts.models);
        HttpResp r;
        TriPiModelSnapshot snap;

        /* tenant-a loads m1 with positive keep_alive -> 200 OK */
        CHECK(http_do_one(ts.port, "POST", "/api/generate", K_TENANT_A_SECRET,
                          "{\"model\":\"m1\",\"prompt\":\"\",\"keep_alive\":\"5m\"}", &r) == 0 &&
              r.status == 200, "tenant-a loads m1 with 5m TTL");
        http_resp_free(&r);
        CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
              snap.state == TRIPI_MODEL_STATE_READY, "m1 READY");

        /* tenant-b (inference+metrics, NO admin) denied 403 on keep_alive=0 evict */
        CHECK(http_do_one(ts.port, "POST", "/api/generate", K_TENANT_B_SECRET,
                          "{\"model\":\"m1\",\"prompt\":\"\",\"keep_alive\":0}", &r) == 0 &&
              r.status == 403, "tenant-b denied 403 on keep_alive=0 evict (got %d)", r.status);
        http_resp_free(&r);
        CHECK(atomic_load(&ts.fc.destroy_calls) == 0, "m1 not destroyed on 403");

        /* tenant-b denied 403 on keep_alive=-1 pin */
        CHECK(http_do_one(ts.port, "POST", "/api/chat", K_TENANT_B_SECRET,
                          "{\"model\":\"m1\",\"messages\":[],\"keep_alive\":-1}", &r) == 0 &&
              r.status == 403, "tenant-b denied 403 on keep_alive=-1 pin (got %d)", r.status);
        http_resp_free(&r);
        CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK && !snap.pinned,
              "m1 not pinned on 403");

        /* tenant-b denied 403 on prompt + keep_alive=0 BEFORE running inference */
        CHECK(http_do_one(ts.port, "POST", "/api/generate", K_TENANT_B_SECRET,
                          "{\"model\":\"m1\",\"prompt\":\"hi\",\"stream\":false,\"keep_alive\":0}",
                          &r) == 0 && r.status == 403,
              "tenant-b denied 403 on prompt + keep_alive=0 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(atomic_load(&ts.ollama_submit_calls) == 0, "denied prompt did NOT run inference");

        /* tenant-b ALLOWED 200 on positive keep_alive for unpinned model */
        CHECK(http_do_one(ts.port, "POST", "/api/generate", K_TENANT_B_SECRET,
                          "{\"model\":\"m1\",\"prompt\":\"\",\"keep_alive\":\"10m\"}", &r) == 0 &&
              r.status == 200, "tenant-b allowed positive TTL on unpinned m1 (got %d)", r.status);
        http_resp_free(&r);

        /* ops-admin gets 503 when --enable-admin is OFF */
        CHECK(http_do_one(ts.port, "POST", "/api/generate", K_ADMIN_SECRET,
                          "{\"model\":\"m1\",\"prompt\":\"\",\"keep_alive\":0}", &r) == 0 &&
              r.status == 503, "ops-admin gets 503 when --enable-admin OFF (got %d)", r.status);
        http_resp_free(&r);
        CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
              snap.state == TRIPI_MODEL_STATE_READY, "m1 still READY when admin disabled");

        admin_test_server_stop_and_destroy(&ts);
    }

    /* Part B: Scoped mode with --enable-admin ON */
    {
        AdminTestServer ts;
        REQUIRE(admin_test_server_init(&ts, K_CAT_TWO_UNLOADED, AUTH_SETUP_SCOPED_ON,
                                       3000u, 3000u, 100u, 0, true) == 0, "init Group 5B");
        REQUIRE(admin_test_server_start(&ts) == 0, "start Group 5B");
        TriPiModelManager *mgr = tripi_server_models_manager(ts.models);
        HttpResp r;
        TriPiModelSnapshot snap;

        /* ops-admin pins m1 (-1) -> 200 OK */
        CHECK(http_do_one(ts.port, "POST", "/api/chat", K_ADMIN_SECRET,
                          "{\"model\":\"m1\",\"messages\":[],\"keep_alive\":-1}", &r) == 0 &&
              r.status == 200, "ops-admin pins m1 with --enable-admin ON (got %d)", r.status);
        http_resp_free(&r);
        CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
              snap.state == TRIPI_MODEL_STATE_READY && snap.pinned, "m1 is pinned");

        /* tenant-b CANNOT unpin a pinned shared model via positive TTL -> 403! */
        CHECK(http_do_one(ts.port, "POST", "/api/generate", K_TENANT_B_SECRET,
                          "{\"model\":\"m1\",\"prompt\":\"\",\"keep_alive\":\"1m\"}", &r) == 0 &&
              r.status == 403, "tenant-b denied 403 trying to unpin pinned m1 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK && snap.pinned,
              "m1 remains pinned after tenant-b 403");

        /* ops-admin evicts m1 (0) -> 200 OK */
        CHECK(http_do_one(ts.port, "POST", "/api/generate", K_ADMIN_SECRET,
                          "{\"model\":\"m1\",\"prompt\":\"\",\"keep_alive\":0}", &r) == 0 &&
              r.status == 200, "ops-admin evicts m1 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
              snap.state == TRIPI_MODEL_STATE_EMPTY && atomic_load(&ts.fc.live_runtimes) == 0,
              "m1 evicted by ops-admin");

        admin_test_server_stop_and_destroy(&ts);
    }
    printf("ok (5) scoped cross-tenant keep_alive permission denial (403 non-admin, 503 admin-off, 200 admin-on)\n");
}

/* ============================================================================
 * Group 6: Exact /unload & /reload Suffix Validation + 401/403/503 Auth Matrix
 * ============================================================================ */

static void test_group6_path_suffix_and_auth_matrix(void) {
    /* 1. Pure path-suffix parser tests */
    char mid[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    TriPiAdminModelAction act = TRIPI_ADMIN_ACTION_NONE;
    int st = 0;
    char err[256] = {0};

    CHECK(tripi_admin_parse_model_action_path("/v1/admin/models/m1/unload", mid, sizeof(mid),
                                              &act, &st, err, sizeof(err)) == 0 &&
          strcmp(mid, "m1") == 0 && act == TRIPI_ADMIN_ACTION_UNLOAD, "valid simple /unload");
    CHECK(tripi_admin_parse_model_action_path("/v1/admin/models/m1/reload", mid, sizeof(mid),
                                              &act, &st, err, sizeof(err)) == 0 &&
          strcmp(mid, "m1") == 0 && act == TRIPI_ADMIN_ACTION_RELOAD, "valid simple /reload");
    CHECK(tripi_admin_parse_model_action_path("/v1/admin/models/org/model-a:q4/unload", mid, sizeof(mid),
                                              &act, &st, err, sizeof(err)) == 0 &&
          strcmp(mid, "org/model-a:q4") == 0 && act == TRIPI_ADMIN_ACTION_UNLOAD,
          "valid slashed model ID /unload");
    CHECK(tripi_admin_parse_model_action_path("/v1/admin/models/org/model-a:q4/reload", mid, sizeof(mid),
                                              &act, &st, err, sizeof(err)) == 0 &&
          strcmp(mid, "org/model-a:q4") == 0 && act == TRIPI_ADMIN_ACTION_RELOAD,
          "valid slashed model ID /reload");

    const char *bad_404[] = {
        "/v1/admin/models/m1/unload/",
        "/v1/admin/models/m1/unload/extra",
        "/v1/admin/models/m1/unload2",
        "/v1/admin/models/m1/reload/",
        "/v1/admin/models/m1/reload/extra",
        "/v1/admin/models/m1/reloadx",
        "/v1/admin/models/m1/status",
        "/v1/admin/models/m1",
        "/v1/admin/models/",
        "/v1/admin/models/m1/unload?foo=1",
    };
    for (size_t i = 0u; i < sizeof(bad_404) / sizeof(bad_404[0]); i++) {
        CHECK(tripi_admin_parse_model_action_path(bad_404[i], mid, sizeof(mid),
                                                  &act, &st, err, sizeof(err)) != 0 && st == 404,
              "reject non-exact suffix -> 404: %s (got %d)", bad_404[i], st);
    }

    const char *bad_400[] = {
        "/v1/admin/models//unload",
        "/v1/admin/models/../unload",
        "/v1/admin/models/m1//reload",
        "/v1/admin/models/bad id/unload",
    };
    for (size_t i = 0u; i < sizeof(bad_400) / sizeof(bad_400[0]); i++) {
        CHECK(tripi_admin_parse_model_action_path(bad_400[i], mid, sizeof(mid),
                                                  &act, &st, err, sizeof(err)) != 0 && st == 400,
              "reject malformed model ID -> 400: %s (got %d)", bad_400[i], st);
    }

    /* 2. Full 401/403/503 auth matrix across all 4 routes */
    const char *routes[4] = {
        "/v1/admin/drain",
        "/v1/admin/resume",
        "/v1/admin/models/m1/unload",
        "/v1/admin/models/m1/reload",
    };

    /* 2a. Mode NONE -> 503 on all 4 routes */
    {
        AdminTestServer ts;
        REQUIRE(admin_test_server_init(&ts, K_CAT_SINGLE_READY, AUTH_SETUP_NONE,
                                       3000u, 3000u, 100u, 0, true) == 0, "init NONE");
        REQUIRE(admin_test_server_start(&ts) == 0, "start NONE");
        for (int i = 0; i < 4; i++) {
            HttpResp r;
            CHECK(http_do_one(ts.port, "POST", routes[i], NULL, "", &r) == 0 && r.status == 503,
                  "NONE mode %s -> 503 (got %d)", routes[i], r.status);
            http_resp_free(&r);
        }
        admin_test_server_stop_and_destroy(&ts);
    }

    /* 2b. Mode LEGACY_KEY -> 401 missing/bad creds, 403 valid legacy --api-key (NO elevation!) */
    {
        AdminTestServer ts;
        REQUIRE(admin_test_server_init(&ts, K_CAT_SINGLE_READY, AUTH_SETUP_LEGACY_KEY,
                                       3000u, 3000u, 100u, 0, true) == 0, "init LEGACY_KEY");
        REQUIRE(admin_test_server_start(&ts) == 0, "start LEGACY_KEY");
        for (int i = 0; i < 4; i++) {
            HttpResp r;
            CHECK(http_do_one(ts.port, "POST", routes[i], NULL, "", &r) == 0 && r.status == 401,
                  "LEGACY missing creds %s -> 401 (got %d)", routes[i], r.status);
            http_resp_free(&r);
            CHECK(http_do_one(ts.port, "POST", routes[i], "wrong-key-xyz", "", &r) == 0 && r.status == 401,
                  "LEGACY bad creds %s -> 401 (got %d)", routes[i], r.status);
            http_resp_free(&r);
            CHECK(http_do_one(ts.port, "POST", routes[i], K_LEGACY_SECRET, "", &r) == 0 && r.status == 403,
                  "LEGACY valid --api-key %s -> 403 NO elevation (got %d)", routes[i], r.status);
            http_resp_free(&r);
        }
        admin_test_server_stop_and_destroy(&ts);
    }

    /* 2c. Mode SCOPED with --enable-admin OFF -> 401 missing/bad, 403 non-admin, 503 admin */
    {
        AdminTestServer ts;
        REQUIRE(admin_test_server_init(&ts, K_CAT_SINGLE_READY, AUTH_SETUP_SCOPED_OFF,
                                       3000u, 3000u, 100u, 0, true) == 0, "init SCOPED_OFF");
        REQUIRE(admin_test_server_start(&ts) == 0, "start SCOPED_OFF");
        for (int i = 0; i < 4; i++) {
            HttpResp r;
            CHECK(http_do_one(ts.port, "POST", routes[i], NULL, "", &r) == 0 && r.status == 401,
                  "SCOPED_OFF missing %s -> 401 (got %d)", routes[i], r.status);
            http_resp_free(&r);
            CHECK(http_do_one(ts.port, "POST", routes[i], "bogus-token-1234", "", &r) == 0 && r.status == 401,
                  "SCOPED_OFF bad %s -> 401 (got %d)", routes[i], r.status);
            http_resp_free(&r);
            CHECK(http_do_one(ts.port, "POST", routes[i], K_TENANT_A_SECRET, "", &r) == 0 && r.status == 403,
                  "SCOPED_OFF inference key %s -> 403 (got %d)", routes[i], r.status);
            http_resp_free(&r);
            CHECK(http_do_one(ts.port, "POST", routes[i], K_METRICS_SECRET, "", &r) == 0 && r.status == 403,
                  "SCOPED_OFF metrics key %s -> 403 (got %d)", routes[i], r.status);
            http_resp_free(&r);
            CHECK(http_do_one(ts.port, "POST", routes[i], K_ADMIN_SECRET, "", &r) == 0 && r.status == 503,
                  "SCOPED_OFF admin key %s -> 503 (got %d)", routes[i], r.status);
            http_resp_free(&r);
        }
        admin_test_server_stop_and_destroy(&ts);
    }

    /* 2d. Mode SCOPED with --enable-admin ON -> live HTTP suffix validation returns 404/400 */
    {
        AdminTestServer ts;
        REQUIRE(admin_test_server_init(&ts, K_CAT_SINGLE_READY, AUTH_SETUP_SCOPED_ON,
                                       3000u, 3000u, 100u, 0, true) == 0, "init SCOPED_ON");
        REQUIRE(admin_test_server_start(&ts) == 0, "start SCOPED_ON");
        HttpResp r;
        CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m1/unload/extra", K_ADMIN_SECRET, "", &r) == 0 &&
              r.status == 404, "live HTTP /unload/extra -> 404 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m1/reload/", K_ADMIN_SECRET, "", &r) == 0 &&
              r.status == 404, "live HTTP /reload/ -> 404 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m1/unload2", K_ADMIN_SECRET, "", &r) == 0 &&
              r.status == 404, "live HTTP /unload2 -> 404 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/../unload", K_ADMIN_SECRET, "", &r) == 0 &&
              r.status == 400, "live HTTP /../unload -> 400 (got %d)", r.status);
        http_resp_free(&r);
        admin_test_server_stop_and_destroy(&ts);
    }
    printf("ok (6) exact /unload & /reload suffix validation + 401/403/503 auth matrix (incl. no legacy elevation)\n");
}

/* ============================================================================
 * Group 7: Admin Ops Semantics, Busy/Timeout Restoration, No Unrelated Locks,
 *          FAULTED Recovery, and Terminal STOPPING Rejection
 * ============================================================================ */

typedef struct {
    uint16_t    port;
    const char *path;
    const char *body;
    HttpResp    resp;
    int         rc;
} BgHttpTask;

static void *bg_http_thread(void *arg) {
    BgHttpTask *t = (BgHttpTask *)arg;
    t->rc = http_do_one(t->port, "POST", t->path, K_ADMIN_SECRET, t->body, &t->resp);
    return NULL;
}

static void test_group7_admin_ops_semantics_timeouts_and_fault_recovery(void) {
    const char *cat_json =
        "{"
        "  \"ram_budget_bytes\": 536870912,"
        "  \"models\": ["
        "    {\"id\":\"m1\",\"model_path\":\"/tmp/tripi_s6_g7_m1.gguf\","
        "     \"role\":\"chat\",\"device_policy\":\"cpu\","
        "     \"resident_bytes\":67108864,\"preload\":true},"
        "    {\"id\":\"m2\",\"model_path\":\"/tmp/tripi_s6_g7_m2.gguf\","
        "     \"role\":\"chat\",\"device_policy\":\"cpu\","
        "     \"resident_bytes\":67108864,\"preload\":true},"
        "    {\"id\":\"org/model-a:q4\",\"model_path\":\"/tmp/tripi_s6_g7_org.gguf\","
        "     \"role\":\"chat\",\"device_policy\":\"cpu\","
        "     \"resident_bytes\":67108864,\"preload\":false}"
        "  ]"
        "}";

    AdminTestServer ts;
    REQUIRE(admin_test_server_init(&ts, cat_json, AUTH_SETUP_SCOPED_ON,
                                   3000u, 120u, 100u, 0, true) == 0, "init Group 7");
    REQUIRE(admin_test_server_start(&ts) == 0, "start Group 7");
    TriPiModelManager *mgr = tripi_server_models_manager(ts.models);
    HttpResp r;
    TriPiModelSnapshot snap;
    char err[256] = {0};

    /* 1. Idempotent drain (202/202), probes + admin working during drain, idempotent resume (200/200) */
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/drain", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 202 && strstr(r.body, "\"draining\"") != NULL, "drain #1 -> 202");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/drain", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 202 && strstr(r.body, "\"draining\"") != NULL, "drain #2 idempotent -> 202");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
          "/health 200 during drain");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "GET", "/ready", NULL, NULL, &r) == 0 && r.status == 503,
          "/ready 503 during drain");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "GET", "/metrics", K_METRICS_SECRET, NULL, &r) == 0 && r.status == 200,
          "/metrics 200 during drain");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/resume", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"ready\":true") != NULL, "resume #1 -> 200");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/resume", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"ready\":true") != NULL, "resume #2 idempotent -> 200");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "GET", "/ready", NULL, NULL, &r) == 0 && r.status == 200,
          "/ready 200 after resume");
    http_resp_free(&r);

    /* 2. Unknown model -> 404; already EMPTY -> 409; slashed model reload & unload -> 200 JSON */
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/no-such/unload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 404, "unknown unload -> 404");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/no-such/reload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 404, "unknown reload -> 404");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/org/model-a:q4/unload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 409, "already EMPTY unload -> 409 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m1/unload", K_ADMIN_SECRET,
                      "{\"drain_timeout_ms\":10,\"drain_timeout_ms\":20}", &r) == 0 &&
          r.status == 400, "duplicate JSON key in admin body -> 400 (got %d)", r.status);
    http_resp_free(&r);

    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/org/model-a:q4/reload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 200 &&
          strstr(r.body, "\"id\":\"org/model-a:q4\"") != NULL &&
          strstr(r.body, "\"state\":\"READY\"") != NULL &&
          strstr(r.body, "\"generation\":1") != NULL,
          "slashed ID reload from EMPTY -> 200 {id,state,generation} (st=%d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/org/model-a:q4/unload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 200 &&
          strstr(r.body, "\"id\":\"org/model-a:q4\"") != NULL &&
          strstr(r.body, "\"state\":\"EMPTY\"") != NULL &&
          strstr(r.body, "\"generation\":1") != NULL,
          "slashed ID unload -> 200 {id,state,generation} (st=%d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/org/model-a:q4/unload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 409, "repeat unload after EMPTY -> 409");
    http_resp_free(&r);

    /* 3. Busy/timeout restoring old READY gen + proof ZERO unrelated locks held across drain wait! */
    TriPiModelLease held;
    memset(&held, 0, sizeof(held));
    REQUIRE(tripi_model_manager_acquire(mgr, "m1", &held, err, sizeof(err)) == TRIPI_MM_OK, "hold lease m1");
    CHECK(held.generation == 1u, "held m1 Gen 1");

    BgHttpTask bg_unload;
    memset(&bg_unload, 0, sizeof(bg_unload));
    bg_unload.port = ts.port;
    bg_unload.path = "/v1/admin/models/m1/unload";
    bg_unload.body = "{\"drain_timeout_ms\":250}";
    pthread_t th_bg;
    REQUIRE(pthread_create(&th_bg, NULL, bg_http_thread, &bg_unload) == 0, "spawn bg unload");

    usleep(30000); /* Ensure bg unload is actively blocked inside drain wait on m1 */

    double t0 = tripi_mono_sec();
    CHECK(http_do_one(ts.port, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
          "/health unblocked while m1 unload draining");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m2/reload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"generation\":2") != NULL,
          "m2 reload unblocked while m1 unload draining (st=%d)", r.status);
    http_resp_free(&r);
    double other_ms = (tripi_mono_sec() - t0) * 1e3;
    CHECK(other_ms < 200.0, "unrelated /health + m2 reload completed rapidly (%.1fms < 250ms drain wait)", other_ms);

    CHECK(pthread_join(th_bg, NULL) == 0, "join bg unload");
    CHECK(bg_unload.rc == 0 && bg_unload.resp.status == 503 && bg_unload.resp.has_retry_after_1,
          "busy m1 unload timed out -> 503 + Retry-After: 1 (got %d)", bg_unload.resp.status);
    http_resp_free(&bg_unload.resp);

    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_READY && snap.generation == 1u,
          "m1 old READY Gen 1 restored after unload timeout");

    /* Busy reload also returns 503 restoring old Gen 1 */
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m1/reload", K_ADMIN_SECRET,
                      "{\"drain_timeout_ms\":50}", &r) == 0 &&
          r.status == 503 && r.has_retry_after_1,
          "busy m1 reload timed out -> 503 + Retry-After: 1 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_READY && snap.generation == 1u,
          "m1 old READY Gen 1 restored after reload timeout");

    /* Release lease -> retry unload succeeds with 200 {id, state, generation} */
    CHECK(tripi_model_lease_release(&held) == TRIPI_MM_OK, "release held lease");
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m1/unload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 200 &&
          strstr(r.body, "\"id\":\"m1\"") != NULL &&
          strstr(r.body, "\"state\":\"EMPTY\"") != NULL &&
          strstr(r.body, "\"generation\":1") != NULL,
          "retry m1 unload after lease release -> 200 (st=%d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* 4. Reload load failure -> 500 (FAULTED), then retry -> 200 (READY, incremented gen) */
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m1/reload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 200 && strstr(r.body, "\"generation\":2") != NULL,
          "reload m1 to Gen 2 READY");
    http_resp_free(&r);

    mock_factory_arm_fail(&ts.fc, "m1", 1);
    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m1/reload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 500, "failed reload -> 500 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(tripi_model_manager_snapshot(mgr, "m1", &snap) == TRIPI_MM_OK &&
          snap.state == TRIPI_MODEL_STATE_FAULTED, "m1 entered FAULTED after reload load failure");

    CHECK(http_do_one(ts.port, "POST", "/v1/admin/models/m1/reload", K_ADMIN_SECRET, "", &r) == 0 &&
          r.status == 200 &&
          strstr(r.body, "\"id\":\"m1\"") != NULL &&
          strstr(r.body, "\"state\":\"READY\"") != NULL &&
          strstr(r.body, "\"generation\":3") != NULL,
          "retry reload from FAULTED -> 200 Gen 3 READY (st=%d body=%s)", r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* 5. Terminal STOPPING: resume strictly rejected (409), drain rejected (503) */
    tripi_lifecycle_begin_stopping(&ts.lifecycle, false);
    if (ts.serve_started) {
        (void)pthread_join(ts.serve_thread, NULL);
        ts.serve_started = false;
    }
    CHECK(http_dispatch_socketpair(&ts.router, "POST", "/v1/admin/resume",
                                   K_ADMIN_SECRET, "", &r) == 0 && r.status == 409,
          "POST /v1/admin/resume after terminal STOPPING -> 409 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(http_dispatch_socketpair(&ts.router, "POST", "/v1/admin/drain",
                                   K_ADMIN_SECRET, "", &r) == 0 && r.status == 503,
          "POST /v1/admin/drain after terminal STOPPING -> 503 (got %d)", r.status);
    http_resp_free(&r);
    CHECK(tripi_lifecycle_state(&ts.lifecycle) == TRIPI_SRV_STOPPING,
          "lifecycle stayed terminally STOPPING");

    admin_test_server_stop_and_destroy(&ts);
    printf("ok (7) admin ops (idempotent drain/resume, 404/409/503/500/200, lock-free wait, FAULTED retry, STOPPING reject)\n");
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    /* Group 1 MUST run first while parent is strictly single-threaded (POSIX/TSan fork rule) */
    test_group1_fork_sigterm_live_sse_and_ndjson();
    test_group2_residency_ttl_defaults_and_parser();
    test_group3_overlapping_keep_alive_and_gen_safety();
    test_group4_ollama_empty_pings_no_inference();
    test_group5_scoped_cross_tenant_keep_alive_policy();
    test_group6_path_suffix_and_auth_matrix();
    test_group7_admin_ops_semantics_timeouts_and_fault_recovery();

    int pass = atomic_load(&g_pass);
    int fail = atomic_load(&g_fail);
    printf("test_server_admin_unit: %d passed, %d failed\n", pass, fail);
    return (fail == 0) ? 0 : 1;
}
