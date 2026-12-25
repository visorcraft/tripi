/*
 * test_server_lifecycle_unit.c - Production Loopback Integration & Sanitizer Suite for H4
 *                                (Separate Readiness, Draining, and Final Stop).
 *
 * Exercises the real TriPiServerLifecycle, TriPiHttpRouter/TriPiHttpConn, TriPiScheduler,
 * TriPiOllamaContext (NDJSON pump), and tripi_server_pump_sse (OpenAI SSE pump) over real
 * loopback TCP sockets and fresh fork()ed child processes receiving real SIGTERM/SIGINT,
 * under both ASan+UBSan+LSan AND ThreadSanitizer (TSan):
 *
 *   Group 1: Fresh child process + real SIGTERM: STARTING (/health 200, /ready 503, infer 503)
 *            -> READY (/ready 200) -> idle client closed immediately on drain + in-flight SSE
 *            & NDJSON streams complete cleanly WITHIN --shutdown-grace-ms (zero forced cancel).
 *   Group 2: Fresh child process + real SIGINT: forced cancellation & pump wakeup ONLY AFTER
 *            --shutdown-grace-ms expires on slow SSE, NDJSON, and non-streaming requests;
 *            all workers joined, all request refs drained, zero UAF/leak on teardown.
 *   Group 3: Pure state machine, strict --shutdown-grace-ms validator, readiness components,
 *            admin drain/resume vs terminal STOPPING (never resumes after STOPPING).
 *   Group 4: /health (200 across all 4 states) vs /ready (503 in STARTING/DRAINING/STOPPING,
 *            200 only in READY); DRAINING rejects ZERO-leak inference with 503 + Retry-After: 1
 *            on both fresh and REUSED keep-alive connections while /health, /metrics & admin
 *            succeed (plus auth precedence check).
 *   Group 5: Slow readers, kernel partial sends, mid-stream client disconnects, and stalled
 *            readers on both SSE & NDJSON pumps.
 *   Group 6: Failure before submit (invalid JSON, bad model, mid-body disconnect, oversized body,
 *            submit error) releases lifecycle refs exactly once; multiple idle clients closed
 *            immediately on drain without waiting for grace.
 *   Group 7: Queued request cancellation (B=1 single-stream): mid-queue client disconnect and
 *            grace-expired shutdown cancelling active + queued SSE/NDJSON requests cleanly.
 *   Group 8: Concurrent FD-reuse race stress test under conn_mu with live canary socketpairs.
 */
#define _GNU_SOURCE

#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_ollama.h"
#include "tripi_req_opts.h"
#include "tripi_scheduler.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"
#include "tripi_time.h"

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

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d (pid=%d): %s -- ", __FILE__, __LINE__, (int)getpid(), #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        _exit(1); \
    } \
} while (0)

/* ============================================================================
 * Portable Deterministic Synthetic Engine Seam for TriPiScheduler
 * (Matches existing host test seam from tests/host/test_req_opts_unit.c)
 * ============================================================================ */

enum {
    SYN_VOCAB = 64,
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
    SynSlot live;
    SynSlot slots[SYN_SLOTS];
    int32_t active_slot;
    int32_t phys_offset;
    int32_t rebase_count;
};

typedef struct {
    SynSlot          live;
    SynSlot          slots[SYN_SLOTS];
    SynSlot          snap_live;
    SynSlot          snap_slots[SYN_SLOTS];
    _Atomic int      step_delay_us;
    _Atomic bool     destroyed;
    _Atomic int      active_calls;
    _Atomic uint64_t total_steps;
} SynBackend;

static SynBackend *g_active_syn = NULL;

static uint64_t syn_mix(uint64_t st, int32_t tok, int32_t pos) {
    uint64_t x = st ^ ((uint64_t)(uint32_t)(tok + 1) * 0x9e3779b97f4a7c15ULL)
                    ^ ((uint64_t)(uint32_t)(pos + 17) * 0xbf58476d1ce4e5b9ULL);
    x = (x ^ (x >> 30)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 27);
}

static void syn_encode_h(uint64_t st, float h[SYN_H]) {
    for (int i = 0; i < SYN_H; i++) {
        h[i] = (float)((st >> (i * 4)) & 0xFULL);
    }
}

static uint64_t syn_decode_h(const float *h) {
    uint64_t st = 0ULL;
    for (int i = 0; i < SYN_H; i++) {
        uint64_t nib = (uint64_t)((int)h[i] & 0xF);
        st |= (nib << (i * 4));
    }
    return st;
}

static void syn_logits_from_state(uint64_t st, float out[SYN_VOCAB]) {
    out[0] = -10.0f; /* Never naturally hit EOS unless max_new reached */
    for (int v = 1; v < SYN_VOCAB; v++) {
        uint64_t h = syn_mix(st ^ 0xA5A55A5A12345678ULL, v, 0);
        double u = (double)(h & 0xFFFFFFULL) / (double)0x1000000ULL;
        out[v] = (float)(-2.0 + 6.0 * u);
    }
}

static int32_t syn_argmax_logits(const float logits[SYN_VOCAB]) {
    int32_t best = 0;
    float bval = logits[0];
    for (int i = 1; i < SYN_VOCAB; i++) {
        if (logits[i] > bval) { bval = logits[i]; best = i; }
    }
    return best;
}

static char syn_tok_char(int32_t tid) {
    static const char k_alpha[64] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_";
    if (tid <= 0 || tid >= SYN_VOCAB) return '?';
    return k_alpha[tid - 1];
}

void tripi_sdec_init(TriPiStreamDecoder *d, const TriPiTokenizer *tok, bool skip_special) {
    if (!d) return;
    memset(d, 0, sizeof(*d));
    d->tok = tok;
    d->skip_special = skip_special;
}

size_t tripi_sdec_push(TriPiStreamDecoder *d, int32_t token_id, char *out_buf, size_t out_cap) {
    (void)d;
    if (!out_buf || out_cap < 2u || token_id <= 0 || token_id >= SYN_VOCAB) return 0u;
    out_buf[0] = syn_tok_char(token_id);
    out_buf[1] = '\0';
    return 1u;
}

size_t tripi_sdec_finish(TriPiStreamDecoder *d, char *out_buf, size_t out_cap) {
    (void)d; (void)out_buf; (void)out_cap;
    return 0u;
}

bool    tripi_tok_is_eos(const TriPiTokenizer *tok, int32_t id) { (void)tok; return id == 0; }
int32_t tripi_tok_eos_id(const TriPiTokenizer *tok) { (void)tok; return 0; }
int32_t tripi_tok_eot_id(const TriPiTokenizer *tok) { (void)tok; return 0; }
int32_t tripi_tok_mask_id(const TriPiTokenizer *tok) { (void)tok; return 4; }

void tripi_gen_params_default(TriPiGenParams *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->max_new           = 32;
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
const TriPiTokenizer *tripi_engine_tokenizer(const TriPiEngine *eng) { return eng ? eng->tok : NULL; }
TriPiGemma4Runner *tripi_engine_gemma4_runner(TriPiEngine *eng) { return eng ? eng->gemma4_runner : NULL; }
TriPiPixelModel *tripi_engine_pixel_model(TriPiEngine *eng) { return eng ? eng->pixel_model : NULL; }
bool tripi_engine_mtp_enabled(const TriPiEngine *eng, const TriPiGenParams *gp) {
    (void)eng; (void)gp; return false;
}

void tripi_engine_reset(TriPiEngine *eng) {
    if (!eng || !eng->ops_ctx) return;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "engine reset after destroy (UAF)");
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
    SynSlot *sl = &sb->live;
    if (pos0 == 0) {
        sl->state = 0x1122334455667788ULL;
        sl->n_pos = 0;
    }
    for (int i = 0; i < n; i++) {
        sl->state = syn_mix(sl->state, ids[i], pos0 + i);
        sl->n_pos = pos0 + i + 1;
    }
    float h[SYN_H];
    syn_encode_h(sl->state, h);
    if (out_h) memcpy(out_h, h, sizeof(h));
    if (do_head && out_tok) {
        float lg[SYN_VOCAB];
        syn_logits_from_state(sl->state, lg);
        *out_tok = syn_argmax_logits(lg);
    }
    atomic_fetch_sub(&sb->active_calls, 1);
    return 0;
}

int tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                            bool do_head, float *out_h, int32_t *out_tok) {
    return tripi_engine_prefill_embeds_ex(eng, ids, NULL, n, pos0, do_head, out_h, out_tok);
}

int tripi_engine_body_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h) {
    if (!eng || !eng->ops_ctx) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "body_step after destroy (UAF)");
    atomic_fetch_add(&sb->active_calls, 1);
    int delay = atomic_load(&sb->step_delay_us);
    if (delay > 0) usleep((useconds_t)delay);
    sb->live.state = syn_mix(sb->live.state, tok, pos);
    sb->live.n_pos = pos + 1;
    atomic_fetch_add(&sb->total_steps, 1u);
    if (out_h) syn_encode_h(sb->live.state, out_h);
    atomic_fetch_sub(&sb->active_calls, 1);
    return 0;
}

int tripi_engine_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    float h[SYN_H];
    int rc = tripi_engine_body_step_ex(eng, tok, pos, h);
    if (rc != 0) return rc;
    if (out_h) memcpy(out_h, h, sizeof(h));
    if (out_tok) {
        float lg[SYN_VOCAB];
        syn_logits_from_state(syn_decode_h(h), lg);
        *out_tok = syn_argmax_logits(lg);
    }
    return 0;
}

int tripi_engine_logits(TriPiEngine *eng, const float *h, float *out_logits) {
    (void)eng;
    if (!h || !out_logits) return -1;
    syn_logits_from_state(syn_decode_h(h), out_logits);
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
        SynSlot *sl = &sb->slots[sid];
        int len = lens[b];
        for (int j = 0; j < len; j++) {
            sl->state = syn_mix(sl->state, flat_ids[off + j], pos0s[b] + j);
            sl->n_pos = pos0s[b] + j + 1;
            if (is_verify && out_argmax_opt) {
                float lg[SYN_VOCAB];
                syn_logits_from_state(sl->state, lg);
                out_argmax_opt[off + j] = syn_argmax_logits(lg);
            }
        }
        if (!is_verify) {
            if (out_h_final_opt) syn_encode_h(sl->state, out_h_final_opt + (size_t)b * SYN_H);
            if (out_argmax_opt) {
                float lg[SYN_VOCAB];
                syn_logits_from_state(sl->state, lg);
                out_argmax_opt[b] = syn_argmax_logits(lg);
            }
        }
        off += len;
    }
    atomic_fetch_add(&sb->total_steps, 1u);
    atomic_fetch_sub(&sb->active_calls, 1);
    return 0;
}

int tripi_engine_head_batch_argmax(TriPiEngine *eng, const float *h_rows, int M_tok, int32_t *out_ids) {
    (void)eng;
    for (int i = 0; i < M_tok; i++) {
        float lg[SYN_VOCAB];
        syn_logits_from_state(syn_decode_h(h_rows + (size_t)i * SYN_H), lg);
        out_ids[i] = syn_argmax_logits(lg);
    }
    return 0;
}

int tripi_engine_head_batch_topk(TriPiEngine *eng, const float *h_rows, int M_tok, TriPiHeadTopkReq *reqs) {
    (void)eng; (void)h_rows;
    for (int i = 0; i < M_tok; i++) reqs[i].n_out = 0;
    return 0;
}

/* MoE slot & unused family stubs required by tripi_scheduler.c / tripi_generate.c */
struct TriPiRuntime  *tripi_engine_v4_runtime(TriPiEngine *eng) { return eng ? (struct TriPiRuntime *)eng->ops_ctx : NULL; }
struct TriPiV4Dense  *tripi_engine_v4_dense(TriPiEngine *eng)   { return eng ? (struct TriPiV4Dense *)eng->ops_ctx : NULL; }
struct TriPiV4Moe    *tripi_engine_v4_moe(TriPiEngine *eng)     { return eng ? (struct TriPiV4Moe *)eng->ops_ctx : NULL; }
struct TriPiV4Q4     *tripi_engine_v4_q4(TriPiEngine *eng)      { return eng ? (struct TriPiV4Q4 *)eng->ops_ctx : NULL; }
struct TriPiV4GptOss *tripi_engine_v4_gptoss(TriPiEngine *eng)  { return eng ? (struct TriPiV4GptOss *)eng->ops_ctx : NULL; }
struct TriPiV4Eagle3 *tripi_engine_v4_eagle3(TriPiEngine *eng)  { return eng ? (struct TriPiV4Eagle3 *)eng->ops_ctx : NULL; }

int tripi_v4_moe_slot_reset(TriPiV4Moe *m, int slot_id) {
    SynBackend *sb = m ? (SynBackend *)m : g_active_syn;
    if (!sb || slot_id < 0 || slot_id >= SYN_SLOTS) return -1;
    sb->slots[slot_id].state = 0x1122334455667788ULL;
    sb->slots[slot_id].n_pos = 0;
    return 0;
}
int tripi_v4_moe_slot_copy(TriPiV4Moe *m, int dst, int src) {
    SynBackend *sb = m ? (SynBackend *)m : g_active_syn;
    if (!sb || dst < 0 || dst >= SYN_SLOTS || src < 0 || src >= SYN_SLOTS) return -1;
    sb->slots[dst] = sb->slots[src];
    return 0;
}
size_t tripi_v4_moe_slot_serialized_size(const TriPiV4Moe *m, int slot_id) { (void)m; (void)slot_id; return sizeof(SynSlotBlob); }
int tripi_v4_moe_slot_serialize(const TriPiV4Moe *m, int slot_id, void *buf, size_t cap, size_t *out_bytes) {
    const SynBackend *sb = m ? (const SynBackend *)m : g_active_syn;
    if (!sb || slot_id < 0 || slot_id >= SYN_SLOTS || !buf || cap < sizeof(SynSlotBlob)) return -1;
    SynSlotBlob b = { 0x53594E32u, sb->slots[slot_id].n_pos, sb->slots[slot_id].state, {0, 0} };
    memcpy(buf, &b, sizeof(b));
    if (out_bytes) *out_bytes = sizeof(b);
    return 0;
}
int tripi_v4_moe_slot_deserialize(TriPiV4Moe *m, int slot_id, const void *buf, size_t len, int *out_n_pos) {
    SynBackend *sb = m ? (SynBackend *)m : g_active_syn;
    if (!sb || slot_id < 0 || slot_id >= SYN_SLOTS || !buf || len != sizeof(SynSlotBlob)) return -1;
    SynSlotBlob b;
    memcpy(&b, buf, sizeof(b));
    if (b.magic != 0x53594E32u) return -1;
    sb->slots[slot_id].n_pos = b.n_pos;
    sb->slots[slot_id].state = b.state;
    if (out_n_pos) *out_n_pos = b.n_pos;
    return 0;
}
void tripi_v4_moe_slot_free_all(TriPiV4Moe *m) { (void)m; }
void tripi_gemma4_set_spec_prefill_profile(TriPiGemma4Runner *r, struct TriPiSpecPrefillProfile *p) { (void)r; (void)p; }
int  tripi_engine_bind_context(const TriPiEngine *eng) { (void)eng; return 0; }
void tripi_engine_unbind_context(const TriPiEngine *eng) { (void)eng; }
void tripi_engine_free_family_slots(TriPiEngine *eng) { (void)eng; }
int  tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *sids) { (void)m; (void)B; (void)sids; return 0; }
int  tripi_v4_moe_batch_commit(TriPiV4Moe *m, int B, const int32_t *sids, const int32_t *p, const int32_t *a, const int32_t *mv) {
    (void)m; (void)B; (void)sids; (void)p; (void)a; (void)mv; return 0;
}
void tripi_v4_moe_snapshot_state(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_restore_state(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_set_next_verify_keep_rows(TriPiV4Moe *m, int k) { (void)m; (void)k; }
int  tripi_eng_moe_verify_batch(TriPiEngine *e, const int32_t *t, int m, int p, int32_t *o, float *h) {
    (void)e; (void)t; (void)m; (void)p; (void)o; (void)h; return -1;
}
void tripi_v4_moe_commit_spec_state(TriPiV4Moe *m, const int32_t *t, int p, int a, int mv) { (void)m; (void)t; (void)p; (void)a; (void)mv; }
void tripi_runtime_pin_caller(TriPiRuntime *rt) { (void)rt; }
void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) { (void)rt; }

int tripi_gemma4_inject_mkkv_v2(TriPiGemma4Runner *r, const uint8_t *b, size_t l, int32_t o,
                                TriPiMkkvInjectStats *s, char *e, size_t c) {
    (void)r; (void)b; (void)l; (void)o; (void)s; (void)e; (void)c; return -1;
}
int tripi_gemma4_prefill(TriPiGemma4Runner *r, const int32_t *i, int n, bool d, bool c, int t,
                         float *a, int *ar, float *ol, int32_t *ot) {
    (void)r; (void)i; (void)n; (void)d; (void)c; (void)t; (void)a; (void)ar; (void)ol; (void)ot; return -1;
}
int tripi_gemma4_prefill_embeds(TriPiGemma4Runner *r, const float *em, const int32_t *i, int n, bool d,
                                bool c, int t, float *a, int *ar, float *ol, int32_t *ot) {
    (void)r; (void)em; (void)i; (void)n; (void)d; (void)c; (void)t; (void)a; (void)ar; (void)ol; (void)ot; return -1;
}
bool tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r) { (void)r; return false; }
int  tripi_gemma4_prefill_topk(TriPiGemma4Runner *r, const float *e, const int32_t *i, int n, TriPiG4Topk *t) {
    (void)r; (void)e; (void)i; (void)n; (void)t; return -1;
}
int  tripi_gemma4_step(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float *ol, int32_t *ot) {
    (void)r; (void)t; (void)c; (void)a; (void)ol; (void)ot; return -1;
}
int  tripi_gemma4_step_topk(TriPiGemma4Runner *r, int32_t t, TriPiG4Topk *tk) { (void)r; (void)t; (void)tk; return -1; }
int  tripi_gemma4_step_penalized(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float rp,
                                 const int32_t *rec, int nr, int32_t *ot) {
    (void)r; (void)t; (void)c; (void)a; (void)rp; (void)rec; (void)nr; (void)ot; return -1;
}
int  tripi_gemma4_head_last_topk(TriPiGemma4Runner *r, TriPiG4Topk *tk) { (void)r; (void)tk; return -1; }
int  tripi_gemma4_verify_batch(TriPiGemma4Runner *r, const int32_t *t, int m, int32_t *g, float *a, float *l) {
    (void)r; (void)t; (void)m; (void)g; (void)a; (void)l; return -1;
}
int  tripi_gemma4_verify_batch_penalized(TriPiGemma4Runner *r, const int32_t *t, int m, float rp,
                                         const int32_t *rec, int nr, int32_t *g, float *a) {
    (void)r; (void)t; (void)m; (void)rp; (void)rec; (void)nr; (void)g; (void)a; return -1;
}
void tripi_gemma4_commit_pos(TriPiGemma4Runner *r, int n) { (void)r; (void)n; }
void tripi_gemma4_stats(const TriPiGemma4Runner *r, TriPiGemma4Stats *out) { (void)r; if (out) memset(out, 0, sizeof(*out)); }
void tripi_gemma4_reset(TriPiGemma4Runner *r) { (void)r; }
int32_t tripi_gemma4_phys_offset(const TriPiGemma4Runner *r) { (void)r; return 0; }
int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r)    { (void)r; return 0; }
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r){ (void)r; return 0; }
void    tripi_gemma4_slot_detach_active(TriPiGemma4Runner *r){ (void)r; }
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
int  tripi_dense27b_prefill(TriPiDense27BRunner *r, const int32_t *i, const float *e, int n, int p,
                            float *x, float *h, float *ha, float *au, int na) {
    (void)r; (void)i; (void)e; (void)n; (void)p; (void)x; (void)h; (void)ha; (void)au; (void)na; return -1;
}
void tripi_drafter_info(const TriPiDrafter *d, TriPiDrafterInfo *o) { (void)d; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_drafter_max_draft(const TriPiDrafter *d) { (void)d; return 0; }
void tripi_drafter_reset(TriPiDrafter *d) { (void)d; }
const float *tripi_drafter_last_probs(const TriPiDrafter *d) { (void)d; return NULL; }
int  tripi_drafter_step_linear(TriPiDrafter *d, const float *a, int na, int cp, int32_t c, int p, int k, int s, int32_t *o) {
    (void)d; (void)a; (void)na; (void)cp; (void)c; (void)p; (void)k; (void)s; (void)o; return -1;
}
int  tripi_drafter_step_linear_timed(TriPiDrafter *d, const float *a, int na, int cp, int32_t c, int p, int k, int s, int32_t *o,
                                     double *t0, double *t1, double *t2, double *t3) {
    (void)d; (void)a; (void)na; (void)cp; (void)c; (void)p; (void)k; (void)s; (void)o; (void)t0; (void)t1; (void)t2; (void)t3; return -1;
}
void tripi_flung_gen_params_default(TriPiFlungGenParams *p) { if (p) memset(p, 0, sizeof(*p)); }
int  tripi_flung_generate(TriPiFlung *f, const int32_t *p, int np, const TriPiFlungGenParams *gp,
                          TriPiFlungTokenCb cb, TriPiFlungBlockCb bcb, void *u,
                          int32_t *oi, int cap, int *on, TriPiFlungStats *st) {
    (void)f; (void)p; (void)np; (void)gp; (void)cb; (void)bcb; (void)u; (void)oi; (void)cap; (void)on; (void)st; return -1;
}
void tripi_pixel_gen_params_default(TriPiPixelGenParams *p) { if (p) memset(p, 0, sizeof(*p)); }
TriPiPixelState *tripi_pixel_state_create(const TriPiPixelModel *m) { (void)m; return NULL; }
void tripi_pixel_state_destroy(TriPiPixelState *s) { (void)s; }
int  tripi_pixel_prefill(TriPiPixelModel *m, TriPiPixelState *s, const uint8_t *b, size_t n) { (void)m; (void)s; (void)b; (void)n; return -1; }
int  tripi_pixel_step_batch(TriPiPixelModel *m, TriPiPixelState **s, const TriPiPixelGenParams *p, int B, int *o) { (void)m; (void)s; (void)p; (void)B; (void)o; return -1; }
int  tripi_pixel_generate(TriPiPixelModel *m, TriPiPixelState *s, const uint8_t *b, size_t n,
                          const TriPiPixelGenParams *p, uint8_t *o, size_t oc,
                          TriPiPixelByteCb cb, void *u, TriPiPixelStats *st) {
    (void)m; (void)s; (void)b; (void)n; (void)p; (void)o; (void)oc; (void)cb; (void)u; (void)st; return -1;
}
int32_t tripi_eng_run_q4_head(TriPiEngine *e, const float *h) { (void)e; (void)h; return -1; }
int32_t tripi_eng_run_moe_head(TriPiEngine *e, const float *x, const float *h) { (void)e; (void)x; (void)h; return -1; }
void    tripi_eng_run_moe_head_batch(TriPiEngine *e, const float *h, int m, int32_t *o) { (void)e; (void)h; (void)m; (void)o; }
int     tripi_eng_prefill_moe_hetero(TriPiEngine *e, const int32_t *i, const float *em, int n, int p, bool dh, float *oh, int32_t *ot) {
    (void)e; (void)i; (void)em; (void)n; (void)p; (void)dh; (void)oh; (void)ot; return -1;
}
bool tripi_eng_try_lazy_dense27b_init(TriPiEngine *e) { (void)e; return false; }
bool tripi_eng_try_lazy_npu_init(TriPiEngine *e) { (void)e; return false; }
int  tripi_v4_q4_slot_reset(TriPiV4Q4 *q, int s) { (void)q; (void)s; return -1; }
int  tripi_v4_q4_slot_copy(TriPiV4Q4 *q, int d, int s) { (void)q; (void)d; (void)s; return -1; }
size_t tripi_v4_q4_slot_serialized_size(const TriPiV4Q4 *q, int s) { (void)q; (void)s; return 0; }
int  tripi_v4_q4_slot_serialize(const TriPiV4Q4 *q, int s, void *b, size_t c, size_t *o) { (void)q; (void)s; (void)b; (void)c; (void)o; return -1; }
int  tripi_v4_q4_slot_deserialize(TriPiV4Q4 *q, int s, const void *b, size_t l, int *o) { (void)q; (void)s; (void)b; (void)l; (void)o; return -1; }
void tripi_v4_q4_slot_free_all(TriPiV4Q4 *q) { (void)q; }
int  tripi_v4_q4_batch_snapshot(TriPiV4Q4 *q, int B, const int32_t *s) { (void)q; (void)B; (void)s; return -1; }
int  tripi_v4_q4_batch_commit(TriPiV4Q4 *q, int B, const int32_t *s, const int32_t *p, const int32_t *a, const int32_t *m) {
    (void)q; (void)B; (void)s; (void)p; (void)a; (void)m; return -1;
}
void tripi_v4_q4_snapshot_state(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_restore_state(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_set_next_verify_keep_rows(TriPiV4Q4 *q, int k) { (void)q; (void)k; }
void tripi_v4_q4_verify_batch(TriPiV4Q4 *q, const int32_t *t, int m, int p, int32_t *g, float *h) { (void)q; (void)t; (void)m; (void)p; (void)g; (void)h; }
void tripi_v4_q4_commit_spec_state(TriPiV4Q4 *q, const int32_t *t, int p, int a, int m) { (void)q; (void)t; (void)p; (void)a; (void)m; }
int  tripi_v4_q4_get_aux(const TriPiV4Q4 *q, float *a, int n) { (void)q; (void)a; (void)n; return 0; }
void tripi_v4_q4_get_h_nextn(const TriPiV4Q4 *q, int i, float *h) { (void)q; (void)i; (void)h; }
void tripi_v4_q4_head_batch_slice(TriPiV4Q4 *q, const float *h, int m, int r0, int r1, float *v, int32_t *id) {
    (void)q; (void)h; (void)m; (void)r0; (void)r1; (void)v; (void)id;
}
void tripi_v4_q4_mtp_feed_batch(TriPiV4Q4 *q, const int32_t *t, const float *h, int n, int p) { (void)q; (void)t; (void)h; (void)n; (void)p; }
int32_t tripi_v4_q4_mtp_step(TriPiV4Q4 *q, int32_t t, int p, const float *hi, float *hn, float *hm, int r0, int r1, float *s) {
    (void)q; (void)t; (void)p; (void)hi; (void)hn; (void)hm; (void)r0; (void)r1; (void)s; return -1;
}
int32_t tripi_v4_q4_mtp_step_ex(TriPiV4Q4 *q, int32_t t, int p, const float *hi, float *hn, float *hm, int r0, int r1, float *s, float *mg) {
    (void)q; (void)t; (void)p; (void)hi; (void)hn; (void)hm; (void)r0; (void)r1; (void)s; (void)mg; return -1;
}
void tripi_v4_moe_get_all_h_norm(TriPiV4Moe *m, int n, float *h) { (void)m; (void)n; (void)h; }
int  tripi_v4_moe_get_aux(const TriPiV4Moe *m, float *a, int n) { (void)m; (void)a; (void)n; return 0; }
void tripi_v4_moe_get_loopres_info(const TriPiV4Moe *m, TriPiV4LoopResInfo *out) { (void)m; if (out) memset(out, 0, sizeof(*out)); }
void tripi_v4_moe_get_prof(const TriPiV4Moe *m, TriPiV4MoeProf *out) { (void)m; if (out) memset(out, 0, sizeof(*out)); }
void tripi_v4_moe_head_slice(TriPiV4Moe *m, const float *h, int r0, int r1, float *v, int32_t *id) { (void)m; (void)h; (void)r0; (void)r1; (void)v; (void)id; }
void tripi_v4_moe_mtp_append_kv(TriPiV4Moe *m, const int32_t *t, const float *h, int n, int p) { (void)m; (void)t; (void)h; (void)n; (void)p; }
int32_t tripi_v4_moe_mtp_step(TriPiV4Moe *m, const int32_t *t, const float *h, int n, int p, int dh, float *oh) {
    (void)m; (void)t; (void)h; (void)n; (void)p; (void)dh; (void)oh; return -1;
}
int32_t tripi_v4_moe_prefill(TriPiV4Moe *m, const int32_t *t, int n, int p, float *h, int dh) { (void)m; (void)t; (void)n; (void)p; (void)h; (void)dh; return -1; }
int  tripi_v4_moe_set_solospec_mask(TriPiV4Moe *m, int mode, int n, const uint8_t *b, const int32_t *p, const int32_t *k) {
    (void)m; (void)mode; (void)n; (void)b; (void)p; (void)k; return 0;
}
void tripi_v4_moe_set_zaya_canvas(TriPiV4Moe *m, int c, int z, int f) { (void)m; (void)c; (void)z; (void)f; }
void tripi_v4_moe_zaya_commit_cca(TriPiV4Moe *m, int n) { (void)m; (void)n; }
void tripi_v4_eagle3_encode(TriPiV4Eagle3 *e, const float *f, int n, float *g) { (void)e; (void)f; (void)n; (void)g; }
void tripi_v4_eagle3_feed_batch(TriPiV4Eagle3 *e, const int32_t *t, const float *g, int n, int p) { (void)e; (void)t; (void)g; (void)n; (void)p; }
int32_t tripi_v4_eagle3_step(TriPiV4Eagle3 *e, int32_t t, int p, const float *g, float *h, int r0, int r1, float *s) {
    (void)e; (void)t; (void)p; (void)g; (void)h; (void)r0; (void)r1; (void)s; return -1;
}
int  tripi_v4_gptoss_get_eagle3_feats(const TriPiV4GptOss *go, int r, float *o) { (void)go; (void)r; (void)o; return 0; }
void tripi_v4_gptoss_verify_batch(TriPiV4GptOss *go, const int32_t *t, int m, int p, int32_t *g, float *h) { (void)go; (void)t; (void)m; (void)p; (void)g; (void)h; }
void tripi_zaya_heads_draft(TriPiZayaHeads *z, const float *h, int n, int32_t t, float tp, float th, uint64_t *r,
                            int32_t *o, float *p, double *c, double *m) {
    (void)z; (void)h; (void)n; (void)t; (void)tp; (void)th; (void)r; (void)o; (void)p; (void)c; (void)m;
}

static TriPiEngine *syn_engine_create(bool can_batch, int step_delay_us) {
    TriPiEngine *eng = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    CHECK(eng != NULL, "calloc eng");
    SynBackend *sb = (SynBackend *)calloc(1, sizeof(SynBackend));
    CHECK(sb != NULL, "calloc sb");
    atomic_init(&sb->step_delay_us, step_delay_us);
    atomic_init(&sb->destroyed, false);
    atomic_init(&sb->active_calls, 0);
    atomic_init(&sb->total_steps, 0u);
    g_active_syn = sb;
    eng->ops_ctx = sb;

    eng->info.family        = TRIPI_FAMILY_MOE;
    snprintf(eng->info.arch, sizeof(eng->info.arch), "qwen3moe");
    snprintf(eng->info.model_fp, sizeof(eng->info.model_fp), "h4-lifecycle-test-fp");
    eng->info.tmax          = 512;
    eng->info.H             = SYN_H;
    eng->info.nl            = 2;
    eng->info.NH            = 2;
    eng->info.NKV           = 2;
    eng->info.vocab         = SYN_VOCAB;
    eng->info.kv_bytes      = 1024u * 1024u;
    eng->info.can_batch     = can_batch;
    eng->info.max_batch_cap = can_batch ? 4 : 1;
    pthread_mutex_init(&eng->spec_prior_mu, NULL);
    return eng;
}

static void syn_engine_destroy(TriPiEngine *eng) {
    if (!eng) return;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    if (sb) {
        CHECK(atomic_load(&sb->active_calls) == 0,
              "engine destroyed while device calls active=%d!", atomic_load(&sb->active_calls));
        atomic_store(&sb->destroyed, true);
        if (g_active_syn == sb) g_active_syn = NULL;
        free(sb);
    }
    free(eng->h_buf);
    free(eng->logits_buf);
    free(eng->gen_out_buf);
    free(eng->gen_itl_buf);
    free(eng->gen_pass_ms_buf);
    free(eng->gen_pass_toks_buf);
    pthread_mutex_destroy(&eng->spec_prior_mu);
    free(eng);
}

/* ============================================================================
 * Real Loopback Test Harness Server (Wires Lifecycle + HTTP + Ollama + Scheduler + SSE)
 * ============================================================================ */

typedef struct {
    TriPiEngine         *eng;
    TriPiScheduler      *sched;
    TriPiServerLifecycle lifecycle;
    TriPiHttpRouter      router;
    TriPiOllamaContext   ollama_ctx;
    int                  listen_fd;
    uint16_t             port;
    bool                 allow_keep_alive;
    const char          *api_key;
    _Atomic bool         fail_next_submit;
    _Atomic uint64_t     req_seq;
    _Atomic uint64_t     admin_hits;
    _Atomic uint64_t     metrics_hits;
    _Atomic double       force_cancel_mono;
    pthread_t            serve_thread;
    bool                 serve_thread_started;
} TestServer;

static int ts_sse_wake_fd(void *h) { return tripi_sched_req_wake_fd((const TriPiSchedReq *)h); }
static int ts_sse_drain_chunks(void *h, TriPiSseChunkCb cb, void *u) {
    return tripi_sched_req_drain_chunks((TriPiSchedReq *)h, cb, u);
}
static bool ts_sse_is_done(void *h) { return tripi_sched_req_is_done((const TriPiSchedReq *)h); }
static bool ts_sse_was_cancelled(void *h) { return tripi_sched_req_was_cancelled((const TriPiSchedReq *)h); }
static void ts_sse_cancel(void *h, const char *r) { tripi_sched_req_cancel((TriPiSchedReq *)h, r); }
static int  ts_sse_wait_done(void *h, TriPiGenStats *st) {
    return tripi_sched_req_wait_done((TriPiSchedReq *)h, NULL, NULL, st);
}

static void ts_handle_health(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    TestServer *ts = (TestServer *)ctx;
    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&ts->lifecycle, &lst);
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_printf(&jb,
        "{\"status\":\"ok\",\"lifecycle_state\":\"%s\",\"ready\":%s,\"model\":\"test-model\"}",
        tripi_lifecycle_state_str(lst.state), lst.ready ? "true" : "false");
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void ts_handle_metrics(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    TestServer *ts = (TestServer *)ctx;
    atomic_fetch_add(&ts->metrics_hits, 1u);
    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&ts->lifecycle, &lst);
    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (ts->sched) tripi_scheduler_stats(ts->sched, &sst);
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    tripi_jb_printf(&jb,
        "{\"lifecycle_state\":\"%s\",\"ready\":%s,\"in_flight_requests\":%d"
        ",\"active_connections\":%d,\"rejected_draining\":%llu"
        ",\"sched_active\":%d,\"sched_queued\":%d,\"sched_cancelled\":%llu}",
        tripi_lifecycle_state_str(lst.state), lst.ready ? "true" : "false",
        lst.in_flight_requests, lst.active_conns,
        (unsigned long long)lst.total_rejected_drain,
        sst.active_requests, sst.queued_requests, (unsigned long long)sst.total_cancelled);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void ts_handle_admin_ping(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    TestServer *ts = (TestServer *)ctx;
    atomic_fetch_add(&ts->admin_hits, 1u);
    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&ts->lifecycle, &lst);
    char body[128];
    int n = snprintf(body, sizeof(body), "{\"admin\":\"ok\",\"state\":\"%s\"}",
                     tripi_lifecycle_state_str(lst.state));
    (void)tripi_http_conn_send_json(conn, 200, "OK", body, (size_t)n);
}

static void ts_handle_openai_completions(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                         TestServer *ts, bool is_chat) {
    TriPiJson *j = tripi_json_parse(req->body, req->body_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }
    const char *model = tripi_json_get_str(j, "model", "test-model");
    if (model && model[0] && strcmp(model, "test-model") != 0) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "model",
                                                      "requested model does not match served model");
        return;
    }
    bool stream = tripi_json_get_bool(j, "stream", false);
    int max_tokens = (int)tripi_json_get_i64(j, "max_tokens", 8);
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > 400) max_tokens = 400;
    tripi_json_free(j);

    if (atomic_exchange(&ts->fail_next_submit, false)) {
        (void)tripi_http_conn_send_openai_error(conn, 503, "Service Unavailable",
                                                "simulated pre-submit failure");
        return;
    }

    int32_t prompt_ids[4] = { 1, 2, 3, 4 };
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = prompt_ids;
    sub.n_prompt   = 4;
    sub.stream     = stream;
    tripi_gen_params_default(&sub.gp);
    sub.gp.max_new = max_tokens;

    TriPiSchedReq *sreq = tripi_scheduler_submit(ts->sched, &sub);
    if (!sreq) {
        (void)tripi_http_conn_send_openai_error(conn, 503, "Service Unavailable",
                                                "scheduler unavailable or shutting down");
        return;
    }

    uint64_t seq = atomic_fetch_add(&ts->req_seq, 1u) + 1u;
    char req_id[48];
    snprintf(req_id, sizeof(req_id), "%s-%llu", is_chat ? "chatcmpl" : "cmpl",
             (unsigned long long)seq);

    TriPiGenStats st;
    memset(&st, 0, sizeof(st));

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
        p.req_id        = req_id;
        p.model_name    = "test-model";
        p.created       = 1700000000;
        p.is_chat       = is_chat;
        p.include_usage = true;
        p.req_seq       = seq;
        (void)tripi_server_pump_sse(conn, &k_src, sreq, &p, &st);
        tripi_sched_req_release(sreq);
        return;
    }

    int32_t *gen_ids = NULL;
    int n_gen = 0;
    int rc = tripi_sched_req_wait_done(sreq, &gen_ids, &n_gen, &st);
    tripi_sched_req_release(sreq);
    if (rc != 0) {
        free(gen_ids);
        (void)tripi_http_conn_send_openai_error(conn, (rc == -ECANCELED) ? 503 : 500,
                                                (rc == -ECANCELED) ? "Service Unavailable" : "Internal Server Error",
                                                "generation failed or cancelled");
        return;
    }

    char *text = (char *)malloc((size_t)n_gen + 1u);
    CHECK(text != NULL, "malloc text");
    for (int i = 0; i < n_gen; i++) text[i] = syn_tok_char(gen_ids[i]);
    text[n_gen] = '\0';
    free(gen_ids);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, (size_t)n_gen + 256u);
    tripi_jb_printf(&jb, "{\"id\":\"%s\",\"object\":\"%s\",\"model\":\"test-model\",\"choices\":[{\"index\":0,",
                    req_id, is_chat ? "chat.completion" : "text_completion");
    if (is_chat) {
        tripi_jb_puts(&jb, "\"message\":{\"role\":\"assistant\",\"content\":");
        tripi_jb_str(&jb, text, (size_t)n_gen);
        tripi_jb_puts(&jb, "}");
    } else {
        tripi_jb_puts(&jb, "\"text\":");
        tripi_jb_str(&jb, text, (size_t)n_gen);
    }
    tripi_jb_puts(&jb, ",\"finish_reason\":\"stop\"}]}");
    free(text);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void ts_route_chat(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    ts_handle_openai_completions(conn, req, (TestServer *)ctx, true);
}
static void ts_route_cmpl(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    ts_handle_openai_completions(conn, req, (TestServer *)ctx, false);
}

/* ---- Ollama Backend Adapter wiring TriPiOllamaContext -> real TriPiScheduler ---- */
static void ol_get_model_info(void *user, TriPiOllamaModelInfo *out) {
    (void)user;
    memset(out, 0, sizeof(*out));
    snprintf(out->model_name, sizeof(out->model_name), "test-model");
    snprintf(out->arch, sizeof(out->arch), "qwen3moe");
    snprintf(out->active_template, sizeof(out->active_template), "chatml");
    out->tmax = 512;
    out->H = SYN_H;
    out->vocab = SYN_VOCAB;
    tripi_gen_params_default(&out->default_gp);
    out->default_gp.max_new = 8;
}

static int ol_submit(void *user, const TriPiOllamaGenReq *oreq, TriPiOllamaSubmitOut *out,
                     int *err_status, char *err_msg, size_t err_cap) {
    TestServer *ts = (TestServer *)user;
    memset(out, 0, sizeof(*out));
    if (atomic_exchange(&ts->fail_next_submit, false)) {
        if (err_status) *err_status = 503;
        snprintf(err_msg, err_cap, "simulated pre-submit failure");
        return -1;
    }
    int32_t prompt_ids[4] = { 5, 6, 7, 8 };
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = prompt_ids;
    sub.n_prompt   = 4;
    sub.stream     = oreq->stream;
    sub.gp         = oreq->gp;
    if (sub.gp.max_new <= 0) sub.gp.max_new = 8;

    TriPiSchedReq *sreq = tripi_scheduler_submit(ts->sched, &sub);
    if (!sreq) {
        if (err_status) *err_status = 503;
        snprintf(err_msg, err_cap, "scheduler unavailable or shutting down");
        return -1;
    }
    out->handle  = sreq;
    out->req_seq = atomic_fetch_add(&ts->req_seq, 1u) + 1u;
    return 0;
}

static int  ol_wake_fd(void *u, void *h) { (void)u; return tripi_sched_req_wake_fd((const TriPiSchedReq *)h); }
static int  ol_drain_chunks(void *u, void *h, TriPiSseChunkCb cb, void *cu) {
    (void)u; return tripi_sched_req_drain_chunks((TriPiSchedReq *)h, cb, cu);
}
static bool ol_is_done(void *u, void *h) { (void)u; return tripi_sched_req_is_done((const TriPiSchedReq *)h); }
static bool ol_was_cancelled(void *u, void *h) { (void)u; return tripi_sched_req_was_cancelled((const TriPiSchedReq *)h); }
static void ol_cancel(void *u, void *h, const char *r) { (void)u; tripi_sched_req_cancel((TriPiSchedReq *)h, r); }
static int  ol_wait_done(void *u, void *h, char **out_text, size_t *out_len, TriPiGenStats *st) {
    (void)u;
    TriPiSchedReq *sreq = (TriPiSchedReq *)h;
    if (!out_text) return tripi_sched_req_wait_done(sreq, NULL, NULL, st);
    int32_t *ids = NULL;
    int n = 0;
    int rc = tripi_sched_req_wait_done(sreq, &ids, &n, st);
    if (rc != 0) { free(ids); return rc; }
    char *txt = (char *)malloc((size_t)n + 1u);
    CHECK(txt != NULL, "malloc ol text");
    for (int i = 0; i < n; i++) txt[i] = syn_tok_char(ids[i]);
    txt[n] = '\0';
    free(ids);
    *out_text = txt;
    if (out_len) *out_len = (size_t)n;
    return 0;
}
static void ol_release(void *u, void *h) { (void)u; tripi_sched_req_release((TriPiSchedReq *)h); }

static void ts_force_cancel_cb(void *ctx) {
    TestServer *ts = (TestServer *)ctx;
    atomic_store(&ts->force_cancel_mono, tripi_mono_sec());
    if (ts->sched) tripi_scheduler_stop(ts->sched);
}

static void *ts_serve_thread_main(void *arg) {
    TestServer *ts = (TestServer *)arg;
    TriPiLifecycleServeOpts sopts;
    memset(&sopts, 0, sizeof(sopts));
    sopts.allow_keep_alive        = ts->allow_keep_alive;
    sopts.max_keep_alive_requests = 64;
    sopts.poll_interval_ms        = 50;
    tripi_lifecycle_serve_loop(&ts->lifecycle, ts->listen_fd, &ts->router, &sopts);
    return NULL;
}

static void test_server_init(TestServer *ts, uint32_t grace_ms, bool can_batch,
                             int step_delay_us, bool allow_keep_alive,
                             const char *api_key, size_t max_body_bytes,
                             bool mark_ready_now) {
    memset(ts, 0, sizeof(*ts));
    ts->listen_fd        = -1;
    ts->allow_keep_alive = allow_keep_alive;
    ts->api_key          = api_key;
    atomic_init(&ts->fail_next_submit, false);
    atomic_init(&ts->req_seq, 0u);
    atomic_init(&ts->admin_hits, 0u);
    atomic_init(&ts->metrics_hits, 0u);
    atomic_init(&ts->force_cancel_mono, 0.0);

    CHECK(tripi_lifecycle_init(&ts->lifecycle, grace_ms) == 0, "lifecycle_init");

    ts->eng = syn_engine_create(can_batch, step_delay_us);
    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch       = can_batch ? 4 : 1;
    scfg.max_total_slots = can_batch ? 8 : 1;
    scfg.max_prefix_slots = 0;
    scfg.sse_stall_deadline_ms = 60000; /* let lifecycle grace govern slow-reader tests */
    ts->sched = tripi_scheduler_create(ts->eng, &scfg);
    CHECK(ts->sched != NULL, "scheduler_create");

    TriPiHttpTransport tp = { NULL, -1, max_body_bytes ? max_body_bytes : (1024u * 1024u), api_key };
    tripi_lifecycle_bind_transport(&ts->lifecycle, &tp);
    tripi_http_router_init(&ts->router, &tp);
    TriPiHttpLimits lim;
    tripi_http_limits_default(&lim);
    lim.idle_timeout_ms   = 15000;
    lim.header_timeout_ms = 5000;
    lim.body_timeout_ms   = 5000;
    lim.write_timeout_ms  = 10000;
    lim.max_body_bytes    = tp.max_body_bytes;
    tripi_http_router_set_limits(&ts->router, &lim);
    tripi_http_router_set_admit(&ts->router, tripi_lifecycle_http_admit_cb, &ts->lifecycle);

    CHECK(tripi_http_router_add_conn(&ts->router, "GET",  "/health",              false,
                                     TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL,
                                     ts_handle_health, ts) == 0, "add /health");
    CHECK(tripi_http_router_add_conn(&ts->router, "GET",  "/ready",               false,
                                     TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL,
                                     tripi_lifecycle_handle_ready, &ts->lifecycle) == 0, "add /ready");
    CHECK(tripi_http_router_add_conn(&ts->router, "GET",  "/metrics",             false,
                                     TRIPI_HTTP_ROUTE_METRICS | TRIPI_HTTP_ROUTE_CONTROL,
                                     ts_handle_metrics, ts) == 0, "add /metrics");
    CHECK(tripi_http_router_add_conn(&ts->router, "POST", "/v1/admin/ping",       false,
                                     TRIPI_HTTP_ROUTE_ADMIN | TRIPI_HTTP_ROUTE_CONTROL,
                                     ts_handle_admin_ping, ts) == 0, "add /v1/admin/ping");
    CHECK(tripi_http_router_add_conn(&ts->router, "POST", "/v1/chat/completions", false,
                                     TRIPI_HTTP_ROUTE_INFERENCE,
                                     ts_route_chat, ts) == 0, "add /v1/chat/completions");
    CHECK(tripi_http_router_add_conn(&ts->router, "POST", "/v1/completions",      false,
                                     TRIPI_HTTP_ROUTE_INFERENCE,
                                     ts_route_cmpl, ts) == 0, "add /v1/completions");

    TriPiOllamaBackend obe;
    memset(&obe, 0, sizeof(obe));
    obe.get_model_info = ol_get_model_info;
    obe.submit         = ol_submit;
    obe.wake_fd        = ol_wake_fd;
    obe.drain_chunks   = ol_drain_chunks;
    obe.is_done        = ol_is_done;
    obe.was_cancelled  = ol_was_cancelled;
    obe.cancel         = ol_cancel;
    obe.wait_done      = ol_wait_done;
    obe.release        = ol_release;
    tripi_ollama_ctx_init(&ts->ollama_ctx, &ts->router.tp, &obe, ts);
    CHECK(tripi_ollama_register_routes(&ts->router, &ts->ollama_ctx) == 0, "reg ollama routes");

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(lfd >= 0, "socket()");
    int opt = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0; /* ephemeral port */
    CHECK(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0, "bind(127.0.0.1:0)");
    CHECK(listen(lfd, 64) == 0, "listen()");
    socklen_t alen = sizeof(addr);
    CHECK(getsockname(lfd, (struct sockaddr *)&addr, &alen) == 0, "getsockname()");
    ts->listen_fd = lfd;
    ts->port      = ntohs(addr.sin_port);
    CHECK(ts->port > 0u, "ephemeral port > 0");

    if (mark_ready_now) {
        tripi_lifecycle_set_readiness_components(&ts->lifecycle, true, true, true);
        CHECK(tripi_lifecycle_mark_ready(&ts->lifecycle) == 0, "mark_ready");
    }
}

static void test_server_start_thread(TestServer *ts) {
    CHECK(pthread_create(&ts->serve_thread, NULL, ts_serve_thread_main, ts) == 0, "start serve thread");
    ts->serve_thread_started = true;
}

static TriPiDrainOutcome test_server_shutdown_and_destroy(TestServer *ts) {
    tripi_lifecycle_trigger_shutdown(&ts->lifecycle);
    if (ts->serve_thread_started) {
        CHECK(pthread_join(ts->serve_thread, NULL) == 0, "join serve thread");
        ts->serve_thread_started = false;
    }
    TriPiDrainOutcome out = tripi_lifecycle_run_shutdown(&ts->lifecycle, &ts->listen_fd,
                                                         ts_force_cancel_cb, ts);
    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&ts->lifecycle, &lst);
    CHECK(lst.state == TRIPI_SRV_STOPPING, "terminal STOPPING after shutdown");
    CHECK(lst.active_conns == 0, "zero active conns after shutdown (got %d)", lst.active_conns);
    CHECK(lst.in_flight_requests == 0, "zero in_flight refs after shutdown (got %d)", lst.in_flight_requests);

    if (ts->sched) tripi_scheduler_stop(ts->sched);
    tripi_lifecycle_uninstall_signal_handlers(&ts->lifecycle);
    tripi_ollama_ctx_destroy(&ts->ollama_ctx);
    if (ts->sched) { tripi_scheduler_destroy(ts->sched); ts->sched = NULL; }
    if (ts->eng)   { syn_engine_destroy(ts->eng);        ts->eng   = NULL; }
    tripi_lifecycle_destroy(&ts->lifecycle);
    return out;
}

/* ============================================================================
 * Loopback TCP Client Helpers
 * ============================================================================ */

static int tcp_connect_loopback(uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0, "client socket");
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = htons(port);
    int rc = connect(fd, (struct sockaddr *)&addr, sizeof(addr));
    if (rc != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int tcp_send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

typedef struct {
    int    status;
    char   headers[2048];
    char  *body;
    size_t body_len;
    bool   has_retry_after_1;
    bool   has_req_id;
    bool   conn_keep_alive;
} HttpResp;

static void http_resp_free(HttpResp *r) {
    if (!r) return;
    free(r->body);
    r->body     = NULL;
    r->body_len = 0u;
}

/* Read one Content-Length-delimited HTTP/1.1 response from an open socket (supports keep-alive). */
static int tcp_read_http_resp(int fd, int timeout_ms, HttpResp *out) {
    memset(out, 0, sizeof(*out));
    char hdr_buf[4096];
    size_t hlen = 0u;
    char *sep = NULL;
    double dl = tripi_mono_sec() + (double)timeout_ms * 1e-3;

    while (!sep) {
        if (hlen + 1u >= sizeof(hdr_buf)) return -1;
        double rem = dl - tripi_mono_sec();
        if (rem <= 0.0) return -2;
        struct pollfd pfd = { fd, POLLIN, 0 };
        int pr = poll(&pfd, 1, (int)(rem * 1000.0) + 1);
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            return -2;
        }
        ssize_t n = recv(fd, hdr_buf + hlen, 1u, 0); /* 1 byte at a time so body bytes stay unread */
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        hlen += (size_t)n;
        hdr_buf[hlen] = '\0';
        sep = strstr(hdr_buf, "\r\n\r\n");
    }

    size_t hbytes = (size_t)(sep - hdr_buf) + 4u;
    size_t copy_h = (hbytes < sizeof(out->headers) - 1u) ? hbytes : (sizeof(out->headers) - 1u);
    memcpy(out->headers, hdr_buf, copy_h);
    out->headers[copy_h] = '\0';

    if (sscanf(out->headers, "HTTP/1.%*d %d", &out->status) != 1) return -1;
    out->has_retry_after_1 = (strstr(out->headers, "Retry-After: 1\r\n") != NULL);
    out->has_req_id        = (strstr(out->headers, "X-Request-ID:") != NULL);
    out->conn_keep_alive   = (strstr(out->headers, "Connection: keep-alive") != NULL);

    size_t cl = 0u;
    const char *clp = strstr(out->headers, "Content-Length:");
    if (clp) cl = (size_t)strtoull(clp + 15, NULL, 10);

    out->body = (char *)malloc(cl + 1u);
    if (!out->body) return -1;
    size_t got = 0u;
    while (got < cl) {
        double rem = dl - tripi_mono_sec();
        if (rem <= 0.0) { http_resp_free(out); return -2; }
        struct pollfd pfd = { fd, POLLIN, 0 };
        int pr = poll(&pfd, 1, (int)(rem * 1000.0) + 1);
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            http_resp_free(out);
            return -2;
        }
        ssize_t n = recv(fd, out->body + got, cl - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            http_resp_free(out);
            return -1;
        }
        if (n == 0) { http_resp_free(out); return -1; }
        got += (size_t)n;
    }
    out->body[cl] = '\0';
    out->body_len = cl;
    return 0;
}

static int http_do_one(uint16_t port, const char *method, const char *path,
                       const char *extra_hdrs, const char *body, HttpResp *out) {
    int fd = tcp_connect_loopback(port);
    if (fd < 0) return -1;
    size_t blen = body ? strlen(body) : 0u;
    char req[2048];
    int n = snprintf(req, sizeof(req),
        "%s %s HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "%s"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n\r\n",
        method, path, extra_hdrs ? extra_hdrs : "", blen);
    CHECK(n > 0 && (size_t)n < sizeof(req), "format req");
    int rc = tcp_send_all(fd, req, (size_t)n);
    if (rc == 0 && blen > 0u) rc = tcp_send_all(fd, body, blen);
    if (rc == 0) rc = tcp_read_http_resp(fd, 5000, out);
    close(fd);
    return rc;
}

/* Read streaming HTTP response until EOF into growing buffer, signaling `first_chunk_seen`
 * as soon as at least 1 chunk after headers has arrived. */
typedef struct {
    uint16_t      port;
    const char   *path;
    const char   *body;
    const char   *first_marker;     /* e.g. "data:" or "\"done\":false" */
    int           read_chunk_bytes; /* 0 -> 4096 */
    int           read_pause_ms;    /* optional slow-reader delay per chunk */
    int           initial_pause_ms; /* optional initial stall before reading */
    int           rcvbuf_bytes;     /* optional SO_RCVBUF */
    bool          disconnect_after_first;
    bool          stall_forever;    /* stop reading once first marker seen */
    _Atomic bool  first_chunk_seen;
    _Atomic bool  finished;
    _Atomic bool  stop_stalling;
    double        finish_mono;
    char         *raw;
    size_t        raw_len;
} StreamClientTask;

static void *stream_client_thread(void *arg) {
    StreamClientTask *t = (StreamClientTask *)arg;
    int fd = tcp_connect_loopback(t->port);
    CHECK(fd >= 0, "stream client connect(%u)", (unsigned)t->port);
    if (t->rcvbuf_bytes > 0) {
        int rv = t->rcvbuf_bytes;
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rv, sizeof(rv));
    }

    size_t blen = strlen(t->body);
    char hdr[1024];
    int n = snprintf(hdr, sizeof(hdr),
        "POST %s HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n\r\n",
        t->path, blen);
    CHECK(tcp_send_all(fd, hdr, (size_t)n) == 0, "send stream hdr");
    CHECK(tcp_send_all(fd, t->body, blen) == 0, "send stream body");

    if (t->initial_pause_ms > 0) {
        usleep((useconds_t)t->initial_pause_ms * 1000u);
    }

    size_t cap = 8192u;
    t->raw = (char *)malloc(cap);
    CHECK(t->raw != NULL, "malloc stream buf");
    t->raw_len = 0u;
    t->raw[0]  = '\0';

    size_t rsz = (t->read_chunk_bytes > 0) ? (size_t)t->read_chunk_bytes : 4096u;
    for (;;) {
        if (t->stall_forever && atomic_load(&t->first_chunk_seen)) {
            while (!atomic_load(&t->stop_stalling)) {
                struct pollfd pfd = { fd, POLLRDHUP | POLLHUP | POLLERR, 0 };
                int pr = poll(&pfd, 1, 20);
                if (pr > 0 && (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR))) break;
            }
            break;
        }
        struct pollfd pfd = { fd, POLLIN, 0 };
        int pr = poll(&pfd, 1, 10000);
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            break;
        }
        if (t->raw_len + rsz + 1u > cap) {
            cap *= 2u;
            char *nb = (char *)realloc(t->raw, cap);
            CHECK(nb != NULL, "realloc stream buf");
            t->raw = nb;
        }
        ssize_t r = recv(fd, t->raw + t->raw_len, rsz, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        t->raw_len += (size_t)r;
        t->raw[t->raw_len] = '\0';

        if (!atomic_load(&t->first_chunk_seen) && t->first_marker) {
            char *body_start = strstr(t->raw, "\r\n\r\n");
            if (body_start && strstr(body_start + 4, t->first_marker) != NULL) {
                atomic_store(&t->first_chunk_seen, true);
                if (t->disconnect_after_first) {
                    break;
                }
            }
        }
        if (t->read_pause_ms > 0) {
            usleep((useconds_t)t->read_pause_ms * 1000u);
        }
    }

    close(fd);
    t->finish_mono = tripi_mono_sec();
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

static int count_substr(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    int c = 0;
    size_t nlen = strlen(needle);
    const char *p = hay;
    while ((p = strstr(p, needle)) != NULL) {
        c++;
        p += nlen;
    }
    return c;
}

/* ============================================================================
 * Group 1: Fresh Process + Real SIGTERM -> Graceful Completion Within Grace
 * (Runs BEFORE any parent thread is created so fork() is 100% POSIX & TSan clean!)
 * ============================================================================ */

static void test_group1_fork_sigterm_graceful(void) {
    int p_port[2], p_go[2], p_ready[2];
    CHECK(pipe(p_port) == 0 && pipe(p_go) == 0 && pipe(p_ready) == 0, "pipes");

    pid_t pid = fork();
    CHECK(pid >= 0, "fork()");
    if (pid == 0) {
        /* Fresh child server process */
        close(p_port[0]);
        close(p_go[1]);
        close(p_ready[0]);

        TestServer ts;
        test_server_init(&ts, 5000u, true, 15000 /* 15 ms/tok */, false, NULL, 0u, false);
        CHECK(tripi_lifecycle_install_signal_handlers(&ts.lifecycle) == 0, "child install signals");

        /* Start accept loop in STARTING state so parent can probe /health 200 & /ready 503 */
        test_server_start_thread(&ts);
        uint16_t port = ts.port;
        CHECK(write(p_port[1], &port, sizeof(port)) == (ssize_t)sizeof(port), "write port");
        close(p_port[1]);

        /* Wait for parent to finish STARTING probes, then transition to READY */
        uint8_t go = 0u;
        CHECK(read(p_go[0], &go, 1u) == 1, "read go");
        close(p_go[0]);

        tripi_lifecycle_set_readiness_components(&ts.lifecycle, true, true, true);
        CHECK(tripi_lifecycle_mark_ready(&ts.lifecycle) == 0, "child mark_ready");
        uint8_t ok = 1u;
        CHECK(write(p_ready[1], &ok, 1u) == 1, "write ready");
        close(p_ready[1]);

        /* Wait for serve thread to exit upon real SIGTERM */
        CHECK(pthread_join(ts.serve_thread, NULL) == 0, "child join serve_thread");
        ts.serve_thread_started = false;

        CHECK(tripi_lifecycle_last_signal(&ts.lifecycle) == SIGTERM, "child observed SIGTERM");
        TriPiDrainOutcome out = tripi_lifecycle_run_shutdown(&ts.lifecycle, &ts.listen_fd,
                                                             ts_force_cancel_cb, &ts);
        CHECK(out == TRIPI_DRAIN_CLEAN, "expected TRIPI_DRAIN_CLEAN within 5000ms grace, got %d", (int)out);
        CHECK(!tripi_lifecycle_forced_cancel_triggered(&ts.lifecycle),
              "zero forced cancellation expected on clean drain");

        TriPiLifecycleStats lst;
        tripi_lifecycle_get_stats(&ts.lifecycle, &lst);
        CHECK(lst.total_idle_closed_on_drain >= 1u, "idle client should be closed on drain");
        CHECK(lst.active_conns == 0 && lst.in_flight_requests == 0, "all refs drained");

        if (ts.sched) tripi_scheduler_stop(ts.sched);
        tripi_lifecycle_uninstall_signal_handlers(&ts.lifecycle);
        tripi_ollama_ctx_destroy(&ts.ollama_ctx);
        tripi_scheduler_destroy(ts.sched);
        syn_engine_destroy(ts.eng);
        tripi_lifecycle_destroy(&ts.lifecycle);
        exit(0); /* Run LSan leak check in child! */
    }

    /* Parent process */
    close(p_port[1]);
    close(p_go[0]);
    close(p_ready[1]);

    uint16_t port = 0u;
    CHECK(read(p_port[0], &port, sizeof(port)) == (ssize_t)sizeof(port), "parent read port");
    close(p_port[0]);

    /* 1. Verify STARTING state over loopback */
    HttpResp r;
    CHECK(http_do_one(port, "GET", "/health", NULL, NULL, &r) == 0, "STARTING /health");
    CHECK(r.status == 200 && strstr(r.body, "\"starting\"") != NULL, "STARTING /health 200");
    http_resp_free(&r);

    CHECK(http_do_one(port, "GET", "/ready", NULL, NULL, &r) == 0, "STARTING /ready");
    CHECK(r.status == 503 && r.has_retry_after_1 && strstr(r.body, "\"ready\":false") != NULL,
          "STARTING /ready 503");
    http_resp_free(&r);

    CHECK(http_do_one(port, "POST", "/v1/chat/completions", NULL,
                      "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                      &r) == 0, "STARTING chat");
    CHECK(r.status == 503 && r.has_retry_after_1, "STARTING chat 503 + Retry-After: 1");
    http_resp_free(&r);

    CHECK(http_do_one(port, "POST", "/api/chat", NULL,
                      "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                      &r) == 0, "STARTING ollama chat");
    CHECK(r.status == 503 && r.has_retry_after_1, "STARTING ollama 503 + Retry-After: 1");
    http_resp_free(&r);

    /* 2. Signal child to enter READY */
    uint8_t go = 1u;
    CHECK(write(p_go[1], &go, 1u) == 1, "parent write go");
    close(p_go[1]);
    uint8_t rok = 0u;
    CHECK(read(p_ready[0], &rok, 1u) == 1 && rok == 1u, "parent wait ready");
    close(p_ready[0]);

    CHECK(http_do_one(port, "GET", "/ready", NULL, NULL, &r) == 0, "READY /ready");
    CHECK(r.status == 200 && strstr(r.body, "\"ready\":true") != NULL, "READY /ready 200");
    http_resp_free(&r);

    /* 3. Open 1 IDLE client + 1 live SSE stream + 1 live NDJSON stream */
    int idle_fd = tcp_connect_loopback(port);
    CHECK(idle_fd >= 0, "connect idle client");
    usleep(30000); /* Let server worker accept & park idle */

    StreamClientTask sse_t;
    memset(&sse_t, 0, sizeof(sse_t));
    sse_t.port         = port;
    sse_t.path         = "/v1/chat/completions";
    sse_t.body         = "{\"model\":\"test-model\",\"stream\":true,\"max_tokens\":12,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
    sse_t.first_marker = "data:";

    StreamClientTask ndj_t;
    memset(&ndj_t, 0, sizeof(ndj_t));
    ndj_t.port         = port;
    ndj_t.path         = "/api/chat";
    ndj_t.body         = "{\"model\":\"test-model\",\"stream\":true,\"options\":{\"num_predict\":12},\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
    ndj_t.first_marker = "\"done\":false";

    pthread_t th_sse, th_ndj;
    CHECK(pthread_create(&th_sse, NULL, stream_client_thread, &sse_t) == 0, "spawn sse client");
    CHECK(pthread_create(&th_ndj, NULL, stream_client_thread, &ndj_t) == 0, "spawn ndjson client");

    CHECK(wait_flag_true(&sse_t.first_chunk_seen, 3000), "SSE first chunk received before SIGTERM");
    CHECK(wait_flag_true(&ndj_t.first_chunk_seen, 3000), "NDJSON first chunk received before SIGTERM");

    /* 4. Send real SIGTERM (never SIGKILL!) */
    double t_sig = tripi_mono_sec();
    CHECK(kill(pid, SIGTERM) == 0, "kill(child, SIGTERM)");

    /* Idle client MUST close immediately on drain (far below 5000ms grace!) */
    struct pollfd ipfd = { idle_fd, POLLIN | POLLHUP | POLLRDHUP, 0 };
    int ipr = poll(&ipfd, 1, 1500);
    CHECK(ipr > 0, "idle client must wake on drain");
    char ibuf[16];
    ssize_t ir = recv(idle_fd, ibuf, sizeof(ibuf), 0);
    double idle_ms = (tripi_mono_sec() - t_sig) * 1e3;
    CHECK(ir <= 0 && idle_ms < 1500.0, "idle client closed immediately on drain (r=%zd, %.1fms)", ir, idle_ms);
    close(idle_fd);

    /* Both in-flight streams MUST complete cleanly within grace */
    CHECK(pthread_join(th_sse, NULL) == 0, "join sse");
    CHECK(pthread_join(th_ndj, NULL) == 0, "join ndjson");
    CHECK(strstr(sse_t.raw, "HTTP/1.1 200 OK") != NULL, "SSE 200");
    CHECK(strstr(sse_t.raw, "data: [DONE]") != NULL, "SSE completed cleanly with [DONE]");
    CHECK(strstr(ndj_t.raw, "HTTP/1.1 200 OK") != NULL, "NDJSON 200");
    CHECK(strstr(ndj_t.raw, "\"done\":true") != NULL, "NDJSON completed cleanly with done:true");
    free(sse_t.raw);
    free(ndj_t.raw);

    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid, "waitpid child");
    double total_ms = (tripi_mono_sec() - t_sig) * 1e3;
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "child exited cleanly (status=0x%x)", status);
    CHECK(total_ms < 3000.0, "clean drain exited promptly (%.1fms < 5000ms grace)", total_ms);
    printf("ok (1) fresh-process SIGTERM: STARTING->READY, immediate idle close (%.1fms), graceful SSE+NDJSON drain (%.1fms, zero forced cancel)\n",
           idle_ms, total_ms);
}

/* ============================================================================
 * Group 2: Fresh Process + Real SIGINT -> Forced Cancel ONLY AFTER Grace Expires
 * ============================================================================ */

static void test_group2_fork_sigint_forced_after_grace(void) {
    int p_port[2];
    CHECK(pipe(p_port) == 0, "pipe");

    pid_t pid = fork();
    CHECK(pid >= 0, "fork()");
    if (pid == 0) {
        close(p_port[0]);

        TestServer ts;
        /* 250ms grace, 40ms/tok step delay -> 200-token streams take ~8s >> 250ms grace */
        test_server_init(&ts, 250u, true, 40000, false, NULL, 0u, true);
        CHECK(tripi_lifecycle_install_signal_handlers(&ts.lifecycle) == 0, "child install signals");
        test_server_start_thread(&ts);

        uint16_t port = ts.port;
        CHECK(write(p_port[1], &port, sizeof(port)) == (ssize_t)sizeof(port), "write port");
        close(p_port[1]);

        CHECK(pthread_join(ts.serve_thread, NULL) == 0, "child join serve_thread");
        ts.serve_thread_started = false;
        CHECK(tripi_lifecycle_last_signal(&ts.lifecycle) == SIGINT, "child observed SIGINT");

        double t_drain = tripi_mono_sec();
        TriPiDrainOutcome out = tripi_lifecycle_run_shutdown(&ts.lifecycle, &ts.listen_fd,
                                                             ts_force_cancel_cb, &ts);
        double fc_mono = atomic_load(&ts.force_cancel_mono);
        double elapsed_to_fc_ms = (fc_mono - t_drain) * 1e3;
        CHECK(out == TRIPI_DRAIN_TIMED_OUT, "expected TRIPI_DRAIN_TIMED_OUT, got %d", (int)out);
        CHECK(tripi_lifecycle_forced_cancel_triggered(&ts.lifecycle), "forced cancel must trigger after grace");
        CHECK(elapsed_to_fc_ms >= 235.0,
              "forced cancel fired too early (%.1fms < 250ms grace)!", elapsed_to_fc_ms);

        TriPiLifecycleStats lst;
        tripi_lifecycle_get_stats(&ts.lifecycle, &lst);
        CHECK(lst.active_conns == 0 && lst.in_flight_requests == 0, "all refs drained after forced cancel");

        if (ts.sched) tripi_scheduler_stop(ts.sched);
        tripi_lifecycle_uninstall_signal_handlers(&ts.lifecycle);
        tripi_ollama_ctx_destroy(&ts.ollama_ctx);
        tripi_scheduler_destroy(ts.sched);
        syn_engine_destroy(ts.eng);
        tripi_lifecycle_destroy(&ts.lifecycle);
        exit(0);
    }

    close(p_port[1]);
    uint16_t port = 0u;
    CHECK(read(p_port[0], &port, sizeof(port)) == (ssize_t)sizeof(port), "read port");
    close(p_port[0]);

    StreamClientTask sse_t;
    memset(&sse_t, 0, sizeof(sse_t));
    sse_t.port         = port;
    sse_t.path         = "/v1/chat/completions";
    sse_t.body         = "{\"model\":\"test-model\",\"stream\":true,\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"long\"}]}";
    sse_t.first_marker = "data:";

    StreamClientTask ndj_t;
    memset(&ndj_t, 0, sizeof(ndj_t));
    ndj_t.port         = port;
    ndj_t.path         = "/api/generate";
    ndj_t.body         = "{\"model\":\"test-model\",\"stream\":true,\"prompt\":\"long\",\"options\":{\"num_predict\":200}}";
    ndj_t.first_marker = "\"done\":false";

    /* Also launch a slow non-streaming request blocked in tripi_sched_req_wait_done */
    StreamClientTask nonstream_t;
    memset(&nonstream_t, 0, sizeof(nonstream_t));
    nonstream_t.port         = port;
    nonstream_t.path         = "/v1/completions";
    nonstream_t.body         = "{\"model\":\"test-model\",\"stream\":false,\"max_tokens\":200,\"prompt\":\"long\"}";
    nonstream_t.first_marker = NULL;

    pthread_t th_sse, th_ndj, th_ns;
    CHECK(pthread_create(&th_sse, NULL, stream_client_thread, &sse_t) == 0, "spawn sse");
    CHECK(pthread_create(&th_ndj, NULL, stream_client_thread, &ndj_t) == 0, "spawn ndj");
    CHECK(pthread_create(&th_ns,  NULL, stream_client_thread, &nonstream_t) == 0, "spawn nonstream");

    CHECK(wait_flag_true(&sse_t.first_chunk_seen, 3000), "SSE live");
    CHECK(wait_flag_true(&ndj_t.first_chunk_seen, 3000), "NDJSON live");
    usleep(50000); /* Ensure non-streaming request is submitted too */

    double t_sig = tripi_mono_sec();
    CHECK(kill(pid, SIGINT) == 0, "kill(child, SIGINT)");

    CHECK(pthread_join(th_sse, NULL) == 0, "join sse");
    CHECK(pthread_join(th_ndj, NULL) == 0, "join ndj");
    CHECK(pthread_join(th_ns,  NULL) == 0, "join nonstream");

    double sse_ms = (sse_t.finish_mono - t_sig) * 1e3;
    double ndj_ms = (ndj_t.finish_mono - t_sig) * 1e3;
    CHECK(sse_ms >= 230.0 && ndj_ms >= 230.0,
          "streams must NOT abort before 250ms grace expires (sse=%.1fms ndj=%.1fms)", sse_ms, ndj_ms);
    CHECK(strstr(sse_t.raw, "data: [DONE]") == NULL, "SSE forced cancel should interrupt long stream");
    CHECK(strstr(ndj_t.raw, "\"done\":true") == NULL, "NDJSON forced cancel should interrupt long stream");
    free(sse_t.raw);
    free(ndj_t.raw);
    free(nonstream_t.raw);

    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid, "waitpid child");
    double exit_ms = (tripi_mono_sec() - t_sig) * 1e3;
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "child exited cleanly (status=0x%x)", status);
    CHECK(exit_ms >= 240.0 && exit_ms < 3000.0,
          "forced stop bounded after grace expiry (%.1fms)", exit_ms);
    printf("ok (2) fresh-process SIGINT: forced cancel ONLY after 250ms grace (sse=%.1fms ndj=%.1fms exit=%.1fms, zero leak/UAF)\n",
           sse_ms, ndj_ms, exit_ms);
}

/* ============================================================================
 * Group 3: Pure State Machine, --shutdown-grace-ms Validator & Terminal STOPPING
 * ============================================================================ */

static void test_group3_state_machine_and_validators(void) {
    uint32_t ms = 999u;
    CHECK(tripi_lifecycle_parse_grace_ms("0", &ms) == 0 && ms == 0u, "grace 0");
    CHECK(tripi_lifecycle_parse_grace_ms("30000", &ms) == 0 && ms == 30000u, "grace 30000");
    CHECK(tripi_lifecycle_parse_grace_ms("600000", &ms) == 0 && ms == 600000u, "grace 600000");
    CHECK(tripi_lifecycle_parse_grace_ms("", &ms) != 0, "reject empty");
    CHECK(tripi_lifecycle_parse_grace_ms("-1", &ms) != 0, "reject negative");
    CHECK(tripi_lifecycle_parse_grace_ms(" 100", &ms) != 0, "reject leading space");
    CHECK(tripi_lifecycle_parse_grace_ms("100 ", &ms) != 0, "reject trailing space");
    CHECK(tripi_lifecycle_parse_grace_ms("100ms", &ms) != 0, "reject suffix");
    CHECK(tripi_lifecycle_parse_grace_ms("600001", &ms) != 0, "reject > max");
    CHECK(tripi_lifecycle_parse_grace_ms("999999999999999999999", &ms) != 0, "reject overflow");
    CHECK(tripi_lifecycle_parse_grace_ms(NULL, &ms) != 0, "reject NULL");

    TriPiServerLifecycle lc;
    CHECK(tripi_lifecycle_init(&lc, TRIPI_LIFECYCLE_DEFAULT_GRACE_MS) == 0, "init");
    CHECK(tripi_lifecycle_state(&lc) == TRIPI_SRV_STARTING, "initial STARTING");
    CHECK(!tripi_lifecycle_is_ready(&lc) && !tripi_lifecycle_is_draining(&lc) && !tripi_lifecycle_is_stopping(&lc),
          "starting predicates");

    /* mark_ready requires ALL 3 components: routes, models, workers */
    CHECK(tripi_lifecycle_mark_ready(&lc) != 0, "mark_ready fails with no components");
    tripi_lifecycle_set_readiness_components(&lc, true, true, false);
    CHECK(tripi_lifecycle_mark_ready(&lc) != 0, "mark_ready fails without workers");
    tripi_lifecycle_set_readiness_components(&lc, true, false, true);
    CHECK(tripi_lifecycle_mark_ready(&lc) != 0, "mark_ready fails without models");
    tripi_lifecycle_set_readiness_components(&lc, false, true, true);
    CHECK(tripi_lifecycle_mark_ready(&lc) != 0, "mark_ready fails without routes");

    /* Resume disallowed in STARTING */
    CHECK(tripi_lifecycle_resume(&lc) != 0, "resume fails in STARTING");

    /* STARTING admits control but rejects inference */
    CHECK(tripi_lifecycle_admit_request(&lc, TRIPI_REQ_CLASS_INFERENCE) == TRIPI_ADMIT_STARTING, "reject infer in STARTING");
    CHECK(tripi_lifecycle_admit_request(&lc, TRIPI_REQ_CLASS_CONTROL) == TRIPI_ADMIT_OK, "admit control in STARTING");
    tripi_lifecycle_release_request(&lc, TRIPI_REQ_CLASS_CONTROL);

    /* Transition STARTING -> READY */
    tripi_lifecycle_set_readiness_components(&lc, true, true, true);
    CHECK(tripi_lifecycle_mark_ready(&lc) == 0, "STARTING -> READY");
    CHECK(tripi_lifecycle_mark_ready(&lc) == 0, "READY idempotent");
    CHECK(tripi_lifecycle_is_ready(&lc), "is_ready true");
    CHECK(tripi_lifecycle_admit_request(&lc, TRIPI_REQ_CLASS_INFERENCE) == TRIPI_ADMIT_OK, "admit infer in READY");
    tripi_lifecycle_release_request(&lc, TRIPI_REQ_CLASS_INFERENCE);

    /* Admin DRAINING -> resume -> READY */
    CHECK(tripi_lifecycle_begin_drain(&lc, false) == 0, "READY -> DRAINING (admin)");
    CHECK(tripi_lifecycle_is_draining(&lc) && !tripi_lifecycle_is_ready(&lc), "is_draining");
    CHECK(tripi_lifecycle_mark_ready(&lc) != 0, "mark_ready rejected during DRAINING");
    CHECK(tripi_lifecycle_admit_request(&lc, TRIPI_REQ_CLASS_INFERENCE) == TRIPI_ADMIT_DRAINING, "reject infer in DRAINING");
    CHECK(tripi_lifecycle_admit_request(&lc, TRIPI_REQ_CLASS_CONTROL) == TRIPI_ADMIT_OK, "admit control in DRAINING");
    tripi_lifecycle_release_request(&lc, TRIPI_REQ_CLASS_CONTROL);
    CHECK(tripi_lifecycle_resume(&lc) == 0, "DRAINING -> READY via resume");
    CHECK(tripi_lifecycle_resume(&lc) == 0, "resume idempotent in READY");
    CHECK(tripi_lifecycle_is_ready(&lc), "back in READY");

    /* Shutdown DRAINING disallows resume */
    CHECK(tripi_lifecycle_begin_drain(&lc, true) == 0, "READY -> DRAINING (shutdown)");
    CHECK(tripi_lifecycle_resume(&lc) != 0, "resume disallowed during shutdown drain");

    /* Terminal STOPPING: never transitions back */
    CHECK(tripi_lifecycle_begin_stopping(&lc, false) == 0, "DRAINING -> STOPPING");
    CHECK(tripi_lifecycle_is_stopping(&lc) && !tripi_lifecycle_is_ready(&lc), "is_stopping");
    CHECK(tripi_lifecycle_mark_ready(&lc) != 0, "never READY after STOPPING");
    CHECK(tripi_lifecycle_resume(&lc) != 0, "never resume after STOPPING");
    CHECK(tripi_lifecycle_begin_drain(&lc, false) != 0, "never DRAINING after STOPPING");
    CHECK(tripi_lifecycle_admit_request(&lc, TRIPI_REQ_CLASS_INFERENCE) == TRIPI_ADMIT_STOPPING, "reject infer in STOPPING");
    CHECK(tripi_lifecycle_admit_request(&lc, TRIPI_REQ_CLASS_CONTROL) == TRIPI_ADMIT_OK, "control still observable in STOPPING");
    tripi_lifecycle_release_request(&lc, TRIPI_REQ_CLASS_CONTROL);

    tripi_lifecycle_destroy(&lc);
    printf("ok (3) state machine, --shutdown-grace-ms validation, readiness components, terminal STOPPING\n");
}

/* ============================================================================
 * Group 4: /health vs /ready Across All States, Draining Zero-Admission & Keep-Alive Reuse
 * ============================================================================ */

static void test_group4_health_ready_drain_keepalive(void) {
    TestServer ts;
    test_server_init(&ts, 2000u, true, 0, true /* allow_keep_alive */, "secret-h4", 0u, false);
    test_server_start_thread(&ts);

    const char *auth_hdr = "Authorization: Bearer secret-h4\r\n";

    /* 1. STARTING state: /health 200 (public), /ready 503 (public), auth 401 on protected, 503 on authed infer */
    HttpResp r;
    CHECK(http_do_one(ts.port, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200, "STARTING /health 200");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "GET", "/ready", NULL, NULL, &r) == 0 && r.status == 503 && r.has_retry_after_1, "STARTING /ready 503");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "GET", "/metrics", NULL, NULL, &r) == 0 && r.status == 401, "unauth /metrics 401");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "GET", "/metrics", auth_hdr, NULL, &r) == 0 && r.status == 200, "authed /metrics 200 in STARTING");
    http_resp_free(&r);

    /* 2. Transition to READY and open a persistent keep-alive TCP connection */
    tripi_lifecycle_set_readiness_components(&ts.lifecycle, true, true, true);
    CHECK(tripi_lifecycle_mark_ready(&ts.lifecycle) == 0, "mark_ready");

    int kfd = tcp_connect_loopback(ts.port);
    CHECK(kfd >= 0, "connect keep-alive");

    /* Req 1 on reused connection (READY): GET /ready -> 200 */
    const char *req_ready = "GET /ready HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    CHECK(tcp_send_all(kfd, req_ready, strlen(req_ready)) == 0, "send ka /ready");
    CHECK(tcp_read_http_resp(kfd, 3000, &r) == 0 && r.status == 200 && r.conn_keep_alive,
          "ka Req 1 /ready 200 keep-alive");
    http_resp_free(&r);

    /* Req 2 on SAME reused connection (READY): POST /v1/chat/completions -> 200 */
    const char *chat_body = "{\"model\":\"test-model\",\"stream\":false,\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    char req_chat[1024];
    int cn = snprintf(req_chat, sizeof(req_chat),
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n%sContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        auth_hdr, strlen(chat_body), chat_body);
    CHECK(tcp_send_all(kfd, req_chat, (size_t)cn) == 0, "send ka chat in READY");
    CHECK(tcp_read_http_resp(kfd, 3000, &r) == 0 && r.status == 200 && r.conn_keep_alive,
          "ka Req 2 chat 200 keep-alive");
    http_resp_free(&r);

    TriPiLifecycleStats before_drain;
    tripi_lifecycle_get_stats(&ts.lifecycle, &before_drain);
    CHECK(before_drain.total_admitted_inference == 1u, "exactly 1 admitted inference before drain");

    /* 3. Enter admin DRAINING -> recheck on SAME reused keep-alive connection! */
    CHECK(tripi_lifecycle_begin_drain(&ts.lifecycle, false) == 0, "admin drain");

    /* Req 3 on SAME socket: GET /health -> 200 */
    const char *req_health = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    CHECK(tcp_send_all(kfd, req_health, strlen(req_health)) == 0, "send ka /health in DRAIN");
    CHECK(tcp_read_http_resp(kfd, 3000, &r) == 0 && r.status == 200 &&
          strstr(r.body, "\"draining\"") != NULL && r.conn_keep_alive,
          "ka Req 3 /health 200 in DRAINING");
    http_resp_free(&r);

    /* Req 4 on SAME socket: GET /ready -> 503 + Retry-After: 1 */
    CHECK(tcp_send_all(kfd, req_ready, strlen(req_ready)) == 0, "send ka /ready in DRAIN");
    CHECK(tcp_read_http_resp(kfd, 3000, &r) == 0 && r.status == 503 && r.has_retry_after_1 &&
          r.conn_keep_alive, "ka Req 4 /ready 503 in DRAINING");
    http_resp_free(&r);

    /* Req 5 on SAME socket: GET /metrics -> 200 */
    char req_metrics[256];
    int mn = snprintf(req_metrics, sizeof(req_metrics),
        "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\n%s\r\n", auth_hdr);
    CHECK(tcp_send_all(kfd, req_metrics, (size_t)mn) == 0, "send ka /metrics in DRAIN");
    CHECK(tcp_read_http_resp(kfd, 3000, &r) == 0 && r.status == 200 &&
          strstr(r.body, "\"draining\"") != NULL && r.conn_keep_alive,
          "ka Req 5 /metrics 200 in DRAINING");
    http_resp_free(&r);

    /* Req 6 on SAME socket: POST /v1/admin/ping -> 200 */
    char req_admin[256];
    int an = snprintf(req_admin, sizeof(req_admin),
        "POST /v1/admin/ping HTTP/1.1\r\nHost: 127.0.0.1\r\n%sContent-Length: 0\r\n\r\n", auth_hdr);
    CHECK(tcp_send_all(kfd, req_admin, (size_t)an) == 0, "send ka admin in DRAIN");
    CHECK(tcp_read_http_resp(kfd, 3000, &r) == 0 && r.status == 200 &&
          strstr(r.body, "\"admin\":\"ok\"") != NULL && r.conn_keep_alive,
          "ka Req 6 admin 200 in DRAINING");
    http_resp_free(&r);

    /* Req 7 on SAME reused socket: POST /v1/chat/completions -> MUST return 503 + Retry-After: 1! */
    CHECK(tcp_send_all(kfd, req_chat, (size_t)cn) == 0, "send ka chat in DRAIN");
    CHECK(tcp_read_http_resp(kfd, 3000, &r) == 0 && r.status == 503 && r.has_retry_after_1 &&
          r.has_req_id && strstr(r.body, "\"service_unavailable\"") != NULL,
          "ka Req 7 chat MUST be rejected with 503 + Retry-After: 1 on reused conn!");
    http_resp_free(&r);
    close(kfd);

    /* Fresh connections during DRAINING: Ollama /api/chat & /api/generate & OpenAI /v1/completions -> 503 + Retry-After: 1 */
    CHECK(http_do_one(ts.port, "POST", "/api/chat", auth_hdr,
                      "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                      &r) == 0, "drain /api/chat");
    CHECK(r.status == 503 && r.has_retry_after_1 && strstr(r.body, "\"error\":") != NULL,
          "drain /api/chat 503 Ollama shape + Retry-After: 1");
    http_resp_free(&r);

    CHECK(http_do_one(ts.port, "POST", "/api/generate", auth_hdr,
                      "{\"model\":\"test-model\",\"prompt\":\"hi\"}", &r) == 0, "drain /api/generate");
    CHECK(r.status == 503 && r.has_retry_after_1, "drain /api/generate 503 + Retry-After: 1");
    http_resp_free(&r);

    CHECK(http_do_one(ts.port, "POST", "/v1/completions", auth_hdr,
                      "{\"model\":\"test-model\",\"prompt\":\"hi\"}", &r) == 0, "drain /v1/completions");
    CHECK(r.status == 503 && r.has_retry_after_1, "drain /v1/completions 503 + Retry-After: 1");
    http_resp_free(&r);

    /* Unauthenticated inference during DRAINING still returns 401 (auth runs before admission!) */
    CHECK(http_do_one(ts.port, "POST", "/v1/chat/completions", NULL, chat_body, &r) == 0, "unauth drain chat");
    CHECK(r.status == 401, "unauth drain chat returns 401 before 503");
    http_resp_free(&r);

    TriPiLifecycleStats after_drain;
    tripi_lifecycle_get_stats(&ts.lifecycle, &after_drain);
    CHECK(after_drain.total_admitted_inference == 1u,
          "DRAINING MUST admit ZERO new inference (got %llu)",
          (unsigned long long)after_drain.total_admitted_inference);
    CHECK(after_drain.total_rejected_drain >= 4u, "rejected_drain incremented");

    /* 4. Resume back to READY -> inference succeeds again */
    CHECK(tripi_lifecycle_resume(&ts.lifecycle) == 0, "resume");
    CHECK(http_do_one(ts.port, "POST", "/v1/chat/completions", auth_hdr, chat_body, &r) == 0 &&
          r.status == 200, "chat 200 after resume");
    http_resp_free(&r);

    /* 5. Direct dispatch in STOPPING: /health -> 200, /ready -> 503, inference -> 503 */
    CHECK(tripi_lifecycle_begin_stopping(&ts.lifecycle, false) == 0, "begin_stopping");
    {
        int sp[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0, "sp health stopping");
        CHECK(tcp_send_all(sp[1], req_health, strlen(req_health)) == 0, "send health stopping");
        CHECK(tripi_http_dispatch_fd(&ts.router, sp[0]) == 0, "dispatch health stopping");
        CHECK(tcp_read_http_resp(sp[1], 2000, &r) == 0 && r.status == 200 &&
              strstr(r.body, "\"stopping\"") != NULL, "/health 200 in STOPPING");
        http_resp_free(&r);
        close(sp[0]); close(sp[1]);

        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0, "sp ready stopping");
        CHECK(tcp_send_all(sp[1], req_ready, strlen(req_ready)) == 0, "send ready stopping");
        CHECK(tripi_http_dispatch_fd(&ts.router, sp[0]) == 0, "dispatch ready stopping");
        CHECK(tcp_read_http_resp(sp[1], 2000, &r) == 0 && r.status == 503 &&
              strstr(r.body, "\"stopping\"") != NULL, "/ready 503 in STOPPING");
        http_resp_free(&r);
        close(sp[0]); close(sp[1]);

        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0, "sp chat stopping");
        CHECK(tcp_send_all(sp[1], req_chat, (size_t)cn) == 0, "send chat stopping");
        CHECK(tripi_http_dispatch_fd(&ts.router, sp[0]) == 0, "dispatch chat stopping");
        CHECK(tcp_read_http_resp(sp[1], 2000, &r) == 0 && r.status == 503 && r.has_retry_after_1,
              "chat 503 in STOPPING");
        http_resp_free(&r);
        close(sp[0]); close(sp[1]);
    }

    CHECK(test_server_shutdown_and_destroy(&ts) == TRIPI_DRAIN_CLEAN, "group 4 clean shutdown");
    printf("ok (4) /health (200 in all 4 states) vs /ready (503/200), keep-alive reuse admission, drain zero-inference, auth precedence\n");
}

/* ============================================================================
 * Group 5: Slow Readers, Partial Sends, Mid-Stream Disconnects & Stalled Reader
 * ============================================================================ */

static void test_group5_slow_partial_disconnect(void) {
    TestServer ts;
    test_server_init(&ts, 200u, true, 1000 /* 1ms/tok */, false, NULL, 0u, true);
    test_server_start_thread(&ts);

    /* 5a. Slow readers with tiny 4 KiB SO_RCVBUF & 128-byte reads forcing real partial sends */
    StreamClientTask slow_sse;
    memset(&slow_sse, 0, sizeof(slow_sse));
    slow_sse.port             = ts.port;
    slow_sse.path             = "/v1/chat/completions";
    slow_sse.body             = "{\"model\":\"test-model\",\"stream\":true,\"max_tokens\":160,\"messages\":[{\"role\":\"user\",\"content\":\"big\"}]}";
    slow_sse.first_marker     = "data:";
    slow_sse.rcvbuf_bytes     = 4096;
    slow_sse.initial_pause_ms = 60;
    slow_sse.read_chunk_bytes = 256;
    slow_sse.read_pause_ms    = 1;

    StreamClientTask slow_ndj;
    memset(&slow_ndj, 0, sizeof(slow_ndj));
    slow_ndj.port             = ts.port;
    slow_ndj.path             = "/api/chat";
    slow_ndj.body             = "{\"model\":\"test-model\",\"stream\":true,\"options\":{\"num_predict\":160},\"messages\":[{\"role\":\"user\",\"content\":\"big\"}]}";
    slow_ndj.first_marker     = "\"done\":false";
    slow_ndj.rcvbuf_bytes     = 4096;
    slow_ndj.initial_pause_ms = 60;
    slow_ndj.read_chunk_bytes = 256;
    slow_ndj.read_pause_ms    = 1;

    pthread_t t1, t2;
    CHECK(pthread_create(&t1, NULL, stream_client_thread, &slow_sse) == 0, "spawn slow sse");
    CHECK(pthread_create(&t2, NULL, stream_client_thread, &slow_ndj) == 0, "spawn slow ndj");
    CHECK(pthread_join(t1, NULL) == 0, "join slow sse");
    CHECK(pthread_join(t2, NULL) == 0, "join slow ndj");

    CHECK(strstr(slow_sse.raw, "HTTP/1.1 200 OK") != NULL &&
          strstr(slow_sse.raw, "data: [DONE]") != NULL &&
          count_substr(slow_sse.raw, "data: {") >= 160,
          "slow SSE received all chunks intact under partial sends (len=%zu)", slow_sse.raw_len);
    CHECK(strstr(slow_ndj.raw, "HTTP/1.1 200 OK") != NULL &&
          strstr(slow_ndj.raw, "\"done\":true") != NULL &&
          count_substr(slow_ndj.raw, "\"done\":false") >= 160,
          "slow NDJSON received all chunks intact under partial sends (len=%zu)", slow_ndj.raw_len);
    free(slow_sse.raw);
    free(slow_ndj.raw);

    /* 5b. Mid-stream client disconnects on SSE & NDJSON */
    atomic_store(&((SynBackend *)ts.eng->ops_ctx)->step_delay_us, 15000);
    StreamClientTask disc_sse;
    memset(&disc_sse, 0, sizeof(disc_sse));
    disc_sse.port                   = ts.port;
    disc_sse.path                   = "/v1/chat/completions";
    disc_sse.body                   = "{\"model\":\"test-model\",\"stream\":true,\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"disc\"}]}";
    disc_sse.first_marker           = "data:";
    disc_sse.disconnect_after_first = true;

    StreamClientTask disc_ndj;
    memset(&disc_ndj, 0, sizeof(disc_ndj));
    disc_ndj.port                   = ts.port;
    disc_ndj.path                   = "/api/generate";
    disc_ndj.body                   = "{\"model\":\"test-model\",\"stream\":true,\"prompt\":\"disc\",\"options\":{\"num_predict\":200}}";
    disc_ndj.first_marker           = "\"done\":false";
    disc_ndj.disconnect_after_first = true;

    CHECK(pthread_create(&t1, NULL, stream_client_thread, &disc_sse) == 0, "spawn disc sse");
    CHECK(pthread_create(&t2, NULL, stream_client_thread, &disc_ndj) == 0, "spawn disc ndj");
    CHECK(pthread_join(t1, NULL) == 0, "join disc sse");
    CHECK(pthread_join(t2, NULL) == 0, "join disc ndj");
    free(disc_sse.raw);
    free(disc_ndj.raw);

    /* Wait for server workers to observe disconnect, cancel scheduler reqs, and release refs */
    double dl = tripi_mono_sec() + 3.0;
    TriPiLifecycleStats lst;
    do {
        tripi_lifecycle_get_stats(&ts.lifecycle, &lst);
        if (lst.in_flight_requests == 0 && lst.active_conns == 0) break;
        usleep(10000);
    } while (tripi_mono_sec() < dl);
    CHECK(lst.in_flight_requests == 0 && lst.active_conns == 0,
          "mid-stream disconnects must release all refs (in_flight=%d conns=%d)",
          lst.in_flight_requests, lst.active_conns);

    TriPiSchedStats sst;
    tripi_scheduler_stats(ts.sched, &sst);
    CHECK(sst.total_cancelled >= 2u, "both disconnected streams cancelled (got %llu)",
          (unsigned long long)sst.total_cancelled);

    /* 5c. Stalled reader unblocked cleanly after 200ms shutdown grace expiry */
    atomic_store(&((SynBackend *)ts.eng->ops_ctx)->step_delay_us, 1000);
    StreamClientTask stall_sse;
    memset(&stall_sse, 0, sizeof(stall_sse));
    stall_sse.port          = ts.port;
    stall_sse.path          = "/v1/chat/completions";
    stall_sse.body          = "{\"model\":\"test-model\",\"stream\":true,\"max_tokens\":400,\"messages\":[{\"role\":\"user\",\"content\":\"stall\"}]}";
    stall_sse.first_marker  = "data:";
    stall_sse.rcvbuf_bytes  = 4096;
    stall_sse.read_chunk_bytes = 256;
    stall_sse.stall_forever = true;

    CHECK(pthread_create(&t1, NULL, stream_client_thread, &stall_sse) == 0, "spawn stalled sse");
    CHECK(wait_flag_true(&stall_sse.first_chunk_seen, 3000), "stalled sse got first chunk");
    usleep(80000); /* Let server fill kernel send buffer and block in POLLOUT */

    double t_sd = tripi_mono_sec();
    TriPiDrainOutcome out = test_server_shutdown_and_destroy(&ts);
    double sd_ms = (tripi_mono_sec() - t_sd) * 1e3;
    atomic_store(&stall_sse.stop_stalling, true);
    CHECK(pthread_join(t1, NULL) == 0, "join stalled sse");
    free(stall_sse.raw);

    CHECK(out == TRIPI_DRAIN_TIMED_OUT && sd_ms >= 180.0 && sd_ms < 2500.0,
          "stalled reader unblocked cleanly after 200ms grace (out=%d, %.1fms)", (int)out, sd_ms);
    printf("ok (5) slow readers, kernel partial sends, mid-stream SSE+NDJSON disconnects, stalled reader wakeup (%.1fms)\n",
           sd_ms);
}

/* ============================================================================
 * Group 6: Failure Before Submit & Multiple Idle Clients Closed Immediately
 * ============================================================================ */

static void test_group6_pre_submit_failures_and_idle_drain(void) {
    TestServer ts;
    test_server_init(&ts, 10000u /* 10s grace */, true, 0, false, NULL, 1024u /* 1 KiB max body */, true);
    test_server_start_thread(&ts);

    HttpResp r;
    /* 1. Invalid JSON on OpenAI & Ollama */
    CHECK(http_do_one(ts.port, "POST", "/v1/chat/completions", NULL, "{bad json", &r) == 0 && r.status == 400,
          "bad JSON openai 400");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/api/chat", NULL, "{bad json", &r) == 0 && r.status == 400,
          "bad JSON ollama 400");
    http_resp_free(&r);

    /* 2. Wrong model name */
    CHECK(http_do_one(ts.port, "POST", "/v1/chat/completions", NULL,
                      "{\"model\":\"wrong-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                      &r) == 0 && r.status == 400, "wrong model openai 400");
    http_resp_free(&r);
    CHECK(http_do_one(ts.port, "POST", "/api/chat", NULL,
                      "{\"model\":\"wrong-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                      &r) == 0 && r.status == 404, "wrong model ollama 404");
    http_resp_free(&r);

    /* 3. Oversized body rejected pre-body (413) after admission -> cleanup releases ref */
    {
        int fd = tcp_connect_loopback(ts.port);
        CHECK(fd >= 0, "connect 413");
        const char *big = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 999999\r\n\r\n";
        CHECK(tcp_send_all(fd, big, strlen(big)) == 0, "send 413 hdr");
        CHECK(tcp_read_http_resp(fd, 2000, &r) == 0 && r.status == 413, "oversized body 413");
        http_resp_free(&r);
        close(fd);
    }

    /* 4. Client disconnects mid-body -> cleanup releases ref */
    {
        int fd = tcp_connect_loopback(ts.port);
        CHECK(fd >= 0, "connect mid-body EOF");
        const char *trunc = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 200\r\n\r\n{\"a\":1";
        CHECK(tcp_send_all(fd, trunc, strlen(trunc)) == 0, "send truncated body");
        shutdown(fd, SHUT_WR);
        (void)tcp_read_http_resp(fd, 2000, &r);
        http_resp_free(&r);
        close(fd);
    }

    /* 5. Simulated failure right before scheduler submit (OpenAI & Ollama) */
    atomic_store(&ts.fail_next_submit, true);
    CHECK(http_do_one(ts.port, "POST", "/v1/chat/completions", NULL,
                      "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                      &r) == 0 && r.status == 503, "pre-submit fail openai 503");
    http_resp_free(&r);

    atomic_store(&ts.fail_next_submit, true);
    CHECK(http_do_one(ts.port, "POST", "/api/chat", NULL,
                      "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                      &r) == 0 && r.status == 503, "pre-submit fail ollama 503");
    http_resp_free(&r);

    /* Verify ZERO leaked request refs across all pre-submit failure paths */
    double dl = tripi_mono_sec() + 2.0;
    TriPiLifecycleStats lst;
    do {
        tripi_lifecycle_get_stats(&ts.lifecycle, &lst);
        if (lst.in_flight_requests == 0 && lst.active_conns == 0) break;
        usleep(5000);
    } while (tripi_mono_sec() < dl);
    CHECK(lst.in_flight_requests == 0 && lst.active_conns == 0,
          "zero leaked refs after pre-submit failures (in_flight=%d conns=%d)",
          lst.in_flight_requests, lst.active_conns);

    /* 6. Open 6 idle clients (0 bytes sent) with 10s grace -> MUST close immediately on drain! */
    int idle_fds[6];
    for (int i = 0; i < 6; i++) {
        idle_fds[i] = tcp_connect_loopback(ts.port);
        CHECK(idle_fds[i] >= 0, "connect idle[%d]", i);
    }
    /* Wait until all 6 connections are registered */
    dl = tripi_mono_sec() + 2.0;
    do {
        tripi_lifecycle_get_stats(&ts.lifecycle, &lst);
        if (lst.active_conns == 6) break;
        usleep(5000);
    } while (tripi_mono_sec() < dl);
    CHECK(lst.active_conns == 6, "all 6 idle conns registered (got %d)", lst.active_conns);

    double t_sd = tripi_mono_sec();
    TriPiDrainOutcome out = test_server_shutdown_and_destroy(&ts);
    double sd_ms = (tripi_mono_sec() - t_sd) * 1e3;

    for (int i = 0; i < 6; i++) {
        char b[8];
        ssize_t n = recv(idle_fds[i], b, sizeof(b), MSG_DONTWAIT);
        CHECK(n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK),
              "idle client %d must observe EOF immediately on drain (n=%zd errno=%d)", i, n, errno);
        close(idle_fds[i]);
    }
    CHECK(out == TRIPI_DRAIN_CLEAN && sd_ms < 1000.0,
          "6 idle clients closed immediately without waiting 10s grace (out=%d, %.1fms)",
          (int)out, sd_ms);
    printf("ok (6) pre-submit failures release refs exactly once; 6 idle clients closed immediately (%.1fms << 10000ms grace)\n",
           sd_ms);
}

/* ============================================================================
 * Group 7: Queued Request Cancellation (B=1 Single-Stream Disconnect + Forced Stop)
 * ============================================================================ */

static void test_group7_queued_request_cancellation(void) {
    /* 7a. Queued client disconnects while behind active B=1 stream */
    {
        TestServer ts;
        test_server_init(&ts, 2000u, false /* B=1 */, 25000 /* 25ms/tok */, false, NULL, 0u, true);
        test_server_start_thread(&ts);

        StreamClientTask active_t;
        memset(&active_t, 0, sizeof(active_t));
        active_t.port         = ts.port;
        active_t.path         = "/v1/chat/completions";
        active_t.body         = "{\"model\":\"test-model\",\"stream\":true,\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"first\"}]}";
        active_t.first_marker = "data:";

        pthread_t t_act;
        CHECK(pthread_create(&t_act, NULL, stream_client_thread, &active_t) == 0, "spawn active B=1");
        CHECK(wait_flag_true(&active_t.first_chunk_seen, 3000), "active B=1 running");

        /* Submit second stream -> queues behind active B=1 request */
        int qfd = tcp_connect_loopback(ts.port);
        CHECK(qfd >= 0, "connect queued client");
        const char *qbody = "{\"model\":\"test-model\",\"stream\":true,\"max_tokens\":50,\"messages\":[{\"role\":\"user\",\"content\":\"queued\"}]}";
        char qhdr[512];
        int qn = snprintf(qhdr, sizeof(qhdr),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
            strlen(qbody), qbody);
        CHECK(tcp_send_all(qfd, qhdr, (size_t)qn) == 0, "send queued req");

        /* Wait until scheduler shows queued_requests == 1 */
        double dl = tripi_mono_sec() + 2.0;
        TriPiSchedStats sst;
        do {
            tripi_scheduler_stats(ts.sched, &sst);
            if (sst.queued_requests >= 1) break;
            usleep(5000);
        } while (tripi_mono_sec() < dl);
        CHECK(sst.queued_requests >= 1, "second request queued behind B=1 active");

        /* Disconnect queued client immediately */
        close(qfd);

        /* Active request finishes cleanly; queued request gets cancelled */
        CHECK(pthread_join(t_act, NULL) == 0, "join active B=1");
        CHECK(strstr(active_t.raw, "data: [DONE]") != NULL, "active B=1 completed cleanly");
        free(active_t.raw);

        dl = tripi_mono_sec() + 3.0;
        TriPiLifecycleStats lst;
        do {
            tripi_lifecycle_get_stats(&ts.lifecycle, &lst);
            tripi_scheduler_stats(ts.sched, &sst);
            if (lst.in_flight_requests == 0 && lst.active_conns == 0 && sst.total_cancelled >= 1u) break;
            usleep(10000);
        } while (tripi_mono_sec() < dl);
        CHECK(sst.total_cancelled >= 1u, "queued disconnected request cancelled");
        CHECK(test_server_shutdown_and_destroy(&ts) == TRIPI_DRAIN_CLEAN, "7a clean shutdown");
    }

    /* 7b. Grace-expired forced stop with 1 active + 2 queued requests (SSE + NDJSON) */
    {
        TestServer ts;
        test_server_init(&ts, 180u, false /* B=1 */, 30000 /* 30ms/tok */, false, NULL, 0u, true);
        test_server_start_thread(&ts);

        StreamClientTask t1, t2, t3;
        memset(&t1, 0, sizeof(t1));
        memset(&t2, 0, sizeof(t2));
        memset(&t3, 0, sizeof(t3));
        t1.port = ts.port; t1.path = "/v1/chat/completions"; t1.first_marker = "data:";
        t1.body = "{\"model\":\"test-model\",\"stream\":true,\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"q1\"}]}";
        t2.port = ts.port; t2.path = "/v1/chat/completions"; t2.first_marker = "data:";
        t2.body = "{\"model\":\"test-model\",\"stream\":true,\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"q2\"}]}";
        t3.port = ts.port; t3.path = "/api/chat";            t3.first_marker = "\"done\":false";
        t3.body = "{\"model\":\"test-model\",\"stream\":true,\"options\":{\"num_predict\":200},\"messages\":[{\"role\":\"user\",\"content\":\"q3\"}]}";

        pthread_t p1, p2, p3;
        CHECK(pthread_create(&p1, NULL, stream_client_thread, &t1) == 0, "spawn q1");
        CHECK(wait_flag_true(&t1.first_chunk_seen, 3000), "q1 active");
        CHECK(pthread_create(&p2, NULL, stream_client_thread, &t2) == 0, "spawn q2");
        CHECK(pthread_create(&p3, NULL, stream_client_thread, &t3) == 0, "spawn q3");

        double dl = tripi_mono_sec() + 2.0;
        TriPiSchedStats sst;
        do {
            tripi_scheduler_stats(ts.sched, &sst);
            if (sst.queued_requests >= 2) break;
            usleep(5000);
        } while (tripi_mono_sec() < dl);
        CHECK(sst.queued_requests >= 2, "2 requests queued (got %d)", sst.queued_requests);

        double t_sd = tripi_mono_sec();
        TriPiDrainOutcome out = test_server_shutdown_and_destroy(&ts);
        double sd_ms = (tripi_mono_sec() - t_sd) * 1e3;

        CHECK(pthread_join(p1, NULL) == 0 && pthread_join(p2, NULL) == 0 && pthread_join(p3, NULL) == 0,
              "join q1/q2/q3");
        free(t1.raw); free(t2.raw); free(t3.raw);

        CHECK(out == TRIPI_DRAIN_TIMED_OUT && sd_ms >= 165.0 && sd_ms < 2500.0,
              "active + queued cancelled after 180ms grace (out=%d, %.1fms)", (int)out, sd_ms);
    }
    printf("ok (7) queued request cancellation (B=1 mid-queue disconnect + grace-expired active/queued teardown)\n");
}

/* ============================================================================
 * Group 8: Concurrent FD-Reuse Race Stress Test (conn_mu Coordination)
 * ============================================================================ */

typedef struct {
    TriPiServerLifecycle *lc;
    _Atomic bool         *stop;
    int                   iters;
} FdChurnCtx;

static void *fd_churn_worker(void *arg) {
    FdChurnCtx *c = (FdChurnCtx *)arg;
    for (int i = 0; i < c->iters; i++) {
        int sp[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sp) != 0) continue;
        TriPiConnHandle h;
        if (tripi_lifecycle_conn_register(c->lc, sp[0], false, &h) == 0) {
            if ((i & 1) == 0) {
                (void)tripi_lifecycle_conn_set_active(c->lc, h, true);
            }
            if ((i & 3) == 0) sched_yield();
            /* Closes sp[0] atomically under conn_mu while clearing registry */
            tripi_lifecycle_conn_close_and_unregister(c->lc, h);
        } else {
            close(sp[0]);
        }
        close(sp[1]);
    }
    return NULL;
}

static void *fd_canary_worker(void *arg) {
    FdChurnCtx *c = (FdChurnCtx *)arg;
    static const char k_msg[8] = "CANARY!";
    while (!atomic_load(c->stop)) {
        int sp[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0, "canary socketpair");
        /* Send and receive sentinel; if shutdown_all_conns raced with FD reuse, this fails! */
        ssize_t w = send(sp[0], k_msg, sizeof(k_msg), MSG_NOSIGNAL);
        CHECK(w == (ssize_t)sizeof(k_msg),
              "FD-reuse race detected! canary send failed (w=%zd errno=%d)", w, errno);
        char buf[8];
        ssize_t r = recv(sp[1], buf, sizeof(buf), 0);
        CHECK(r == (ssize_t)sizeof(k_msg) && memcmp(buf, k_msg, sizeof(k_msg)) == 0,
              "FD-reuse race detected! canary recv failed (r=%zd errno=%d)", r, errno);
        close(sp[0]);
        close(sp[1]);
    }
    return NULL;
}

static void *fd_shutdown_spammer(void *arg) {
    FdChurnCtx *c = (FdChurnCtx *)arg;
    while (!atomic_load(c->stop)) {
        (void)tripi_lifecycle_close_idle_conns(c->lc);
        (void)tripi_lifecycle_shutdown_all_conns(c->lc);
        usleep(200);
    }
    return NULL;
}

static void test_group8_fd_reuse_race_stress(void) {
    TriPiServerLifecycle lc;
    CHECK(tripi_lifecycle_init(&lc, 1000u) == 0, "init lc stress");
    tripi_lifecycle_set_readiness_components(&lc, true, true, true);
    CHECK(tripi_lifecycle_mark_ready(&lc) == 0, "ready lc stress");

    _Atomic bool stop = false;
    FdChurnCtx ctx = { &lc, &stop, 200 };

    pthread_t churn[4], canary[2], spammer;
    CHECK(pthread_create(&spammer, NULL, fd_shutdown_spammer, &ctx) == 0, "spawn spammer");
    for (int i = 0; i < 2; i++) {
        CHECK(pthread_create(&canary[i], NULL, fd_canary_worker, &ctx) == 0, "spawn canary");
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&churn[i], NULL, fd_churn_worker, &ctx) == 0, "spawn churn");
    }

    for (int i = 0; i < 4; i++) CHECK(pthread_join(churn[i], NULL) == 0, "join churn");
    atomic_store(&stop, true);
    for (int i = 0; i < 2; i++) CHECK(pthread_join(canary[i], NULL) == 0, "join canary");
    CHECK(pthread_join(spammer, NULL) == 0, "join spammer");

    TriPiLifecycleStats lst;
    tripi_lifecycle_get_stats(&lc, &lst);
    CHECK(lst.active_conns == 0 && lst.in_flight_requests == 0, "zero leaked conns after stress");
    tripi_lifecycle_destroy(&lc);
    printf("ok (8) concurrent FD-reuse race stress test (800 conn lifecycles vs shutdown spam + live canaries)\n");
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    /* Fresh-process fork() tests MUST run first while parent is strictly single-threaded
     * (guarantees POSIX async-signal-safe fork and clean ThreadSanitizer execution). */
    test_group1_fork_sigterm_graceful();
    test_group2_fork_sigint_forced_after_grace();

    test_group3_state_machine_and_validators();
    test_group4_health_ready_drain_keepalive();
    test_group5_slow_partial_disconnect();
    test_group6_pre_submit_failures_and_idle_drain();
    test_group7_queued_request_cancellation();
    test_group8_fd_reuse_race_stress();

    printf("ALL PASS (test_server_lifecycle_unit: 8 groups)\n");
    return 0;
}
