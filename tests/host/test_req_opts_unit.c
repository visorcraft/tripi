/*
 * test_req_opts_unit.c - Host ASan+UBSan+LSan + TSan verification suite for E2:
 *   1. TriPiReqOptions lifecycle, validation, deep-copy independence, ABI lowering
 *   2. Canonical versioned v2 ctx/prefix keys (partitioning on state-changing fields,
 *      invariance across downstream sampling/reporting/routing options, anti-collision,
 *      and legacy v1 disk checkpoint rejection)
 *   3. Empty-options A4 parity across all *_opts generation routes (ids, embeds, handoff,
 *      Gemma-4 resume, Gemma-4 from_kv/MKKV) + opts->stop_strings & speculation controls
 *   4. Scheduler deep-copy lifetime across cancellation, rejection, partial allocation (OOM),
 *      disconnect/backpressure, and shutdown + exact-once borrowed MKKV ownership transfer
 *   5. Interleaved concurrent disjoint-option requests matching isolated execution bit-for-bit
 *      (including prefix cache partitioning, sampling-only prefix reuse, and live migration)
 */
#define _GNU_SOURCE

#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_req_opts.h"
#include "tripi_scheduler.h"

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
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * Linker-wrapped allocator for deterministic thread-local OOM injection
 * (never affects other threads during concurrent/TSan runs).
 * ============================================================================ */
static __thread unsigned long t_alloc_count = 0;
static __thread int           t_oom_after   = -1; /* >=0: let N succeed, fail the next one */
static __thread int           t_in_alloc    = 0;

void *__real_malloc(size_t);
void *__real_calloc(size_t, size_t);
void *__real_realloc(void *, size_t);
void  __real_free(void *);

static int maybe_fail_alloc(void) {
    if (t_in_alloc) return 0;
    t_in_alloc = 1;
    t_alloc_count++;
    t_in_alloc = 0;
    if (t_oom_after == 0) {
        t_oom_after = -1;
        return 1;
    }
    if (t_oom_after > 0) t_oom_after--;
    return 0;
}

void *__wrap_malloc(size_t n)           { return maybe_fail_alloc() ? NULL : __real_malloc(n); }
void *__wrap_calloc(size_t a, size_t b) { return maybe_fail_alloc() ? NULL : __real_calloc(a, b); }
void *__wrap_realloc(void *p, size_t n) { return maybe_fail_alloc() ? NULL : __real_realloc(p, n); }
void  __wrap_free(void *p)              { __real_free(p); }

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Deterministic Multi-Slot Synthetic Engine (MoE + Gemma-4 MKKV/Resume modes)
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
    int     inject_calls;
    int     reset_calls;
    int     last_inject_offset;
    size_t  last_inject_len;
    bool    fail_next_inject;
    int     fail_next_inject_rc;
};

typedef struct {
    SynSlot  live;
    SynSlot  slots[SYN_SLOTS];
    SynSlot  snap_live;
    SynSlot  snap_slots[SYN_SLOTS];
    int      batch_calls;
    int      pld_verify_calls;
    int      step_delay_us;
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
    out[0] = -10.0f; /* EOS never wins unless explicitly forced */
    for (int v = 1; v < SYN_VOCAB; v++) {
        uint64_t h = syn_mix(st ^ 0xA5A55A5A12345678ULL, v, 0);
        /* Deterministic spread in [-2.0, +4.0] */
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

/* Deterministic 1-byte printable ASCII tokenizer (token 0 = EOS, 1..63 -> A-Z, a-z, 0-9, _) */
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
int     tripi_tool_close_count(char carry[16], size_t *carry_len, const char *piece, size_t plen) {
    (void)carry; (void)carry_len; (void)piece; (void)plen;
    return 0;
}

void tripi_gen_params_default(TriPiGenParams *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->max_new           = 128;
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
    if (!eng) return;
    if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        eng->gemma4_runner->live.state = 0x1122334455667788ULL;
        eng->gemma4_runner->live.n_pos = 0;
        eng->gemma4_runner->phys_offset = 0;
        eng->gemma4_runner->rebase_count = 0;
    } else if (eng->ops_ctx) {
        SynBackend *sb = (SynBackend *)eng->ops_ctx;
        sb->live.state = 0x1122334455667788ULL;
        sb->live.n_pos = 0;
    }
}

void tripi_eng_clear_backend_err(TriPiEngine *eng) { if (eng) eng->last_error = 0; }
int  tripi_eng_check_backend_err(TriPiEngine *eng) { return eng ? eng->last_error : -1; }

int tripi_engine_prefill_embeds_ex(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                   int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    if (!eng || !ids || n <= 0) return -1;
    SynSlot *sl = (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner)
                ? &eng->gemma4_runner->live
                : &((SynBackend *)eng->ops_ctx)->live;
    if (pos0 == 0) {
        sl->state = 0x1122334455667788ULL;
        sl->n_pos = 0;
    }
    for (int i = 0; i < n; i++) {
        int32_t tok = ids[i];
        if (embeds_opt) {
            /* Fold deterministic embedding hash so embeds route is distinct from IDs-only */
            int32_t e_tag = (int32_t)lrintf(embeds_opt[(size_t)i * SYN_H] * 100.0f);
            tok ^= (e_tag & 0xFFFF);
        }
        sl->state = syn_mix(sl->state, tok, pos0 + i);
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
    return 0;
}

int tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                            bool do_head, float *out_h, int32_t *out_tok) {
    return tripi_engine_prefill_embeds_ex(eng, ids, NULL, n, pos0, do_head, out_h, out_tok);
}

int tripi_engine_body_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h) {
    if (!eng) return -1;
    SynSlot *sl = (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner)
                ? &eng->gemma4_runner->live
                : &((SynBackend *)eng->ops_ctx)->live;
    if (eng->ops_ctx && ((SynBackend *)eng->ops_ctx)->step_delay_us > 0) {
        usleep((useconds_t)((SynBackend *)eng->ops_ctx)->step_delay_us);
    }
    sl->state = syn_mix(sl->state, tok, pos);
    sl->n_pos = pos + 1;
    if (out_h) syn_encode_h(sl->state, out_h);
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
    sb->batch_calls++;
    if (sb->step_delay_us > 0) usleep((useconds_t)sb->step_delay_us);
    int off = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= SYN_SLOTS) return -1;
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
            if (out_h_final_opt) {
                syn_encode_h(sl->state, out_h_final_opt + (size_t)b * SYN_H);
            }
            if (out_argmax_opt) {
                float lg[SYN_VOCAB];
                syn_logits_from_state(sl->state, lg);
                out_argmax_opt[b] = syn_argmax_logits(lg);
            }
        }
        off += len;
    }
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
    /* Signal full-vocab fallback (n_out = 0) so scheduler exercises sample_row_from_h -> tripi_engine_sample,
     * OR implement exact top-k matching tripi_sampler.c. Let's implement exact top-k for reqs with top_k in 1..64! */
    for (int i = 0; i < M_tok; i++) {
        reqs[i].n_out = 0;
        int tk = reqs[i].top_k;
        if (tk < 1 || tk > SYN_VOCAB) continue;
        float lg[SYN_VOCAB];
        syn_logits_from_state(syn_decode_h(h_rows + (size_t)i * SYN_H), lg);
        if (reqs[i].repeat_penalty > 1.0001f && reqs[i].recent_ids && reqs[i].n_recent > 0) {
            bool seen[SYN_VOCAB] = { false };
            int look = (reqs[i].n_recent > 64) ? 64 : reqs[i].n_recent;
            for (int r = reqs[i].n_recent - look; r < reqs[i].n_recent; r++) {
                int32_t id = reqs[i].recent_ids[r];
                if (id >= 0 && id < SYN_VOCAB) seen[id] = true;
            }
            for (int v = 0; v < SYN_VOCAB; v++) {
                if (seen[v]) {
                    lg[v] = (lg[v] > 0.0f) ? (lg[v] / reqs[i].repeat_penalty) : (lg[v] * reqs[i].repeat_penalty);
                }
            }
        }
        bool used[SYN_VOCAB] = { false };
        for (int k = 0; k < tk; k++) {
            int best = -1;
            float bval = -1e30f;
            for (int v = 0; v < SYN_VOCAB; v++) {
                if (used[v]) continue;
                if (best < 0 || lg[v] > bval || (lg[v] == bval && v < best)) {
                    best = v; bval = lg[v];
                }
            }
            used[best] = true;
            reqs[i].out_ids[k]  = best;
            reqs[i].out_vals[k] = bval;
        }
        reqs[i].n_out = tk;
    }
    return 0;
}

/* ---- MoE v4 slot & speculative hooks ---- */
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
size_t tripi_v4_moe_slot_serialized_size(const TriPiV4Moe *m, int slot_id) {
    (void)m; (void)slot_id;
    return sizeof(SynSlotBlob);
}
int tripi_v4_moe_slot_serialize(const TriPiV4Moe *m, int slot_id, void *buf, size_t cap, size_t *out_bytes) {
    const SynBackend *sb = m ? (const SynBackend *)m : g_active_syn;
    if (!sb || slot_id < 0 || slot_id >= SYN_SLOTS || !buf || cap < sizeof(SynSlotBlob)) return -1;
    SynSlotBlob b;
    memset(&b, 0, sizeof(b));
    b.magic = 0x53594E32u;
    b.n_pos = sb->slots[slot_id].n_pos;
    b.state = sb->slots[slot_id].state;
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
int  tripi_engine_bind_context(const TriPiEngine *eng) { (void)eng; return 0; }
void tripi_engine_unbind_context(const TriPiEngine *eng) { (void)eng; }
void tripi_engine_free_family_slots(TriPiEngine *eng) { (void)eng; }
int  tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *sids) {
    SynBackend *sb = m ? (SynBackend *)m : g_active_syn;
    if (!sb) return -1;
    for (int i = 0; i < B; i++) sb->snap_slots[sids[i]] = sb->slots[sids[i]];
    return 0;
}
int tripi_v4_moe_batch_commit(TriPiV4Moe *m, int B, const int32_t *sids, const int32_t *pos0s, const int32_t *n_accs, const int32_t *m_vers) {
    (void)pos0s; (void)n_accs; (void)m_vers;
    SynBackend *sb = m ? (SynBackend *)m : g_active_syn;
    if (!sb) return -1;
    for (int i = 0; i < B; i++) (void)sids[i];
    return 0;
}
void tripi_v4_moe_snapshot_state(TriPiV4Moe *m) {
    SynBackend *sb = m ? (SynBackend *)m : g_active_syn;
    if (sb) sb->snap_live = sb->live;
}
void tripi_v4_moe_restore_state(TriPiV4Moe *m) {
    SynBackend *sb = m ? (SynBackend *)m : g_active_syn;
    if (sb) sb->live = sb->snap_live;
}
void tripi_v4_moe_set_next_verify_keep_rows(TriPiV4Moe *m, int k) { (void)m; (void)k; }
int  tripi_eng_moe_verify_batch(TriPiEngine *eng, const int32_t *toks, int m_ver, int pos,
                                int32_t *out_ids, float *out_h_all) {
    if (!eng || !eng->ops_ctx) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    sb->pld_verify_calls++;
    SynSlot cur = sb->live;
    for (int j = 0; j < m_ver; j++) {
        cur.state = syn_mix(cur.state, toks[j], pos + j);
        cur.n_pos = pos + j + 1;
        if (out_h_all) syn_encode_h(cur.state, out_h_all + (size_t)j * SYN_H);
        if (out_ids) {
            float lg[SYN_VOCAB];
            syn_logits_from_state(cur.state, lg);
            out_ids[j] = syn_argmax_logits(lg);
        }
    }
    sb->live = cur;
    return 0;
}
void tripi_v4_moe_commit_spec_state(TriPiV4Moe *m, const int32_t *toks, int pos, int a_commit, int m_ver) {
    (void)m_ver;
    SynBackend *sb = m ? (SynBackend *)m : g_active_syn;
    if (!sb) return;
    sb->live = sb->snap_live;
    for (int j = 0; j < a_commit; j++) {
        sb->live.state = syn_mix(sb->live.state, toks[j], pos + j);
        sb->live.n_pos = pos + j + 1;
    }
}
void tripi_runtime_pin_caller(TriPiRuntime *rt) { (void)rt; }
void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) { (void)rt; }

/* ---- Gemma-4 synthetic runner hooks ---- */
int tripi_gemma4_inject_mkkv_v2(TriPiGemma4Runner *r, const uint8_t *blob, size_t len,
                                int32_t pos_offset, TriPiMkkvInjectStats *out_st,
                                char *err, size_t err_cap) {
    if (!r || !blob || len == 0u || r->fail_next_inject) {
        if (err && err_cap > 0) snprintf(err, err_cap, "synthetic inject failed");
        int rc = (r && r->fail_next_inject_rc != 0) ? r->fail_next_inject_rc : -1;
        return rc;
    }
    r->inject_calls++;
    r->last_inject_offset = pos_offset;
    r->last_inject_len    = len;
    uint64_t st = 0x55AA55AA11223344ULL ^ (uint64_t)(uint32_t)pos_offset;
    for (size_t i = 0; i < len; i++) st = syn_mix(st, (int32_t)blob[i], (int32_t)i);
    int32_t inj_toks = 4;
    r->live.state = st;
    r->live.n_pos = pos_offset + inj_toks;
    r->phys_offset = 0;
    r->rebase_count = 0;
    if (out_st) {
        memset(out_st, 0, sizeof(*out_st));
        out_st->injected_tokens = inj_toks;
        out_st->dequant_ms      = 0.1;
        out_st->inject_ms       = 0.2;
    }
    return 0;
}
int tripi_gemma4_prefill(TriPiGemma4Runner *r, const int32_t *ids, int n, bool do_head,
                         bool cap_aux, int tail_aux, float *aux_out, int *aux_rows,
                         float *out_logits, int32_t *out_tok) {
    (void)cap_aux; (void)tail_aux; (void)aux_out; (void)aux_rows;
    if (!r || !ids || n <= 0) return -1;
    int32_t p0 = r->live.n_pos;
    for (int i = 0; i < n; i++) {
        r->live.state = syn_mix(r->live.state, ids[i], p0 + i);
        r->live.n_pos = p0 + i + 1;
    }
    if (do_head || out_logits || out_tok) {
        float lg[SYN_VOCAB];
        syn_logits_from_state(r->live.state, lg);
        if (out_logits) memcpy(out_logits, lg, sizeof(lg));
        if (out_tok) *out_tok = syn_argmax_logits(lg);
    }
    return 0;
}
int tripi_gemma4_prefill_embeds(TriPiGemma4Runner *r, const float *embeds, const int32_t *ids, int n,
                                bool do_head, bool cap_aux, int tail_aux, float *aux_out, int *aux_rows,
                                float *out_logits, int32_t *out_tok) {
    (void)embeds;
    return tripi_gemma4_prefill(r, ids, n, do_head, cap_aux, tail_aux, aux_out, aux_rows, out_logits, out_tok);
}
bool tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r) { (void)r; return false; }
int  tripi_gemma4_prefill_topk(TriPiGemma4Runner *r, const float *em, const int32_t *ids, int n, TriPiG4Topk *tk) {
    (void)r; (void)em; (void)ids; (void)n; (void)tk; return -1;
}
int  tripi_gemma4_step(TriPiGemma4Runner *r, int32_t tok, bool cap_aux, float *aux_out,
                       float *out_logits, int32_t *out_tok) {
    (void)cap_aux; (void)aux_out;
    if (!r) return -1;
    r->live.state = syn_mix(r->live.state, tok, r->live.n_pos);
    r->live.n_pos++;
    float lg[SYN_VOCAB];
    syn_logits_from_state(r->live.state, lg);
    if (out_logits) memcpy(out_logits, lg, sizeof(lg));
    if (out_tok) *out_tok = syn_argmax_logits(lg);
    return 0;
}
int  tripi_gemma4_step_topk(TriPiGemma4Runner *r, int32_t tok, TriPiG4Topk *tk) { (void)r; (void)tok; (void)tk; return -1; }
int  tripi_gemma4_step_penalized(TriPiGemma4Runner *r, int32_t tok, bool cap_aux, float *aux_out,
                                 float rp, const int32_t *rec, int n_rec, int32_t *out_tok) {
    (void)r; (void)tok; (void)cap_aux; (void)aux_out; (void)rp; (void)rec; (void)n_rec; (void)out_tok; return -1;
}
int  tripi_gemma4_head_last_topk(TriPiGemma4Runner *r, TriPiG4Topk *tk) { (void)r; (void)tk; return -1; }
int  tripi_gemma4_verify_batch(TriPiGemma4Runner *r, const int32_t *t, int m, int32_t *g, float *a, float *l) {
    (void)r; (void)t; (void)m; (void)g; (void)a; (void)l; return -1;
}
int  tripi_gemma4_verify_batch_penalized(TriPiGemma4Runner *r, const int32_t *t, int m, float rp,
                                         const int32_t *rec, int n_rec, int32_t *g, float *a) {
    (void)r; (void)t; (void)m; (void)rp; (void)rec; (void)n_rec; (void)g; (void)a; return -1;
}
void tripi_gemma4_commit_pos(TriPiGemma4Runner *r, int n) { (void)r; (void)n; }
void tripi_gemma4_stats(const TriPiGemma4Runner *r, TriPiGemma4Stats *out) {
    (void)r; if (out) memset(out, 0, sizeof(*out));
}
void tripi_gemma4_reset(TriPiGemma4Runner *r) {
    if (!r) return;
    r->reset_calls++;
    r->live.state = 0x1122334455667788ULL;
    r->live.n_pos = 0;
    r->phys_offset = 0;
    r->rebase_count = 0;
}
int32_t tripi_gemma4_phys_offset(const TriPiGemma4Runner *r) { return r ? r->phys_offset : 0; }
int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r)    { return r ? r->live.n_pos : 0; }
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r){ return r ? r->rebase_count : 0; }
void    tripi_gemma4_slot_detach_active(TriPiGemma4Runner *r){ if (r) r->active_slot = -1; }
int     tripi_gemma4_slot_reset(TriPiGemma4Runner *r, int sid) {
    if (!r || sid < 0 || sid >= SYN_SLOTS) return -1;
    r->slots[sid].state = 0x1122334455667788ULL;
    r->slots[sid].n_pos = 0;
    return 0;
}
int     tripi_gemma4_slot_copy(TriPiGemma4Runner *r, int dst, int src) {
    if (!r || dst < 0 || dst >= SYN_SLOTS || src < 0 || src >= SYN_SLOTS) return -1;
    r->slots[dst] = r->slots[src];
    return 0;
}
int     tripi_gemma4_slot_save_live(TriPiGemma4Runner *r, int sid) {
    if (!r || sid < 0 || sid >= SYN_SLOTS) return -1;
    r->slots[sid] = r->live;
    return 0;
}
int     tripi_gemma4_slot_load_live(TriPiGemma4Runner *r, int sid) {
    if (!r || sid < 0 || sid >= SYN_SLOTS) return -1;
    r->live = r->slots[sid];
    return 0;
}

/* ---- Minimal stubs for other unused model families referenced by tripi_generate.c/tripi_scheduler.c ---- */
void tripi_gemma4_set_spec_prefill_profile(TriPiGemma4Runner *r, struct TriPiSpecPrefillProfile *p) { (void)r; (void)p; }
void tripi_stream_get_stats(const TriPiStreamStore *s, TriPiStreamStats *out) { (void)s; if (out) memset(out, 0, sizeof(*out)); }
void tripi_npu_moe_info(const TriPiNpuMoe *n, TriPiNpuMoeInfo *out) { (void)n; if (out) memset(out, 0, sizeof(*out)); }
void tripi_npu_moe_stats(const TriPiNpuMoe *n, TriPiNpuMoeStats *out) { (void)n; if (out) memset(out, 0, sizeof(*out)); }
int  tripi_npu_moe_is_quarantined(const TriPiNpuMoe *n) { (void)n; return 1; }
int  tripi_dense27b_is_quarantined(const TriPiDense27BRunner *r) { (void)r; return 1; }
void tripi_dense27b_stats(const TriPiDense27BRunner *r, TriPiDense27BStats *out) { (void)r; if (out) memset(out, 0, sizeof(*out)); }
int  tripi_dense27b_prefill(TriPiDense27BRunner *r, const int32_t *i, const float *e, int n, int p,
                            float *x, float *h, float *ha, float *au, int na) {
    (void)r; (void)i; (void)e; (void)n; (void)p; (void)x; (void)h; (void)ha; (void)au; (void)na; return -1;
}
void tripi_drafter_info(const TriPiDrafter *d, TriPiDrafterInfo *out) { (void)d; if (out) memset(out, 0, sizeof(*out)); }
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
int  tripi_v4_moe_set_solospec_mask(TriPiV4Moe *m, int mode, int n, const uint8_t *b, const int32_t *p, const int32_t *k) { (void)m; (void)mode; (void)n; (void)b; (void)p; (void)k; return 0; }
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

static TriPiEngine *syn_engine_create(TriPiModelFamily family, bool with_pld) {
    TriPiEngine *eng = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    CHECK(eng != NULL, "calloc eng");
    SynBackend *sb = (SynBackend *)calloc(1, sizeof(SynBackend));
    CHECK(sb != NULL, "calloc sb");
    g_active_syn = sb;
    eng->ops_ctx = sb;

    eng->info.family   = family;
    snprintf(eng->info.arch, sizeof(eng->info.arch),
             (family == TRIPI_FAMILY_GEMMA4) ? "gemma4" : "qwen3moe");
    eng->info.nl       = 8;
    eng->info.H        = SYN_H;
    eng->info.NH       = 4;
    eng->info.NKV      = 2;
    eng->info.HD       = 4;
    eng->info.NE       = (family == TRIPI_FAMILY_MOE) ? 8 : 0;
    eng->info.TOPK     = (family == TRIPI_FAMILY_MOE) ? 2 : 0;
    eng->info.vocab    = SYN_VOCAB;
    eng->info.tmax     = 256;
    eng->info.global_kv_window = 256;
    eng->info.kv_type  = 1;
    eng->info.kv_bytes = 8u << 20;
    eng->info.can_batch = (family == TRIPI_FAMILY_MOE || family == TRIPI_FAMILY_GEMMA4);
    eng->info.max_batch_cap = (family == TRIPI_FAMILY_MOE || family == TRIPI_FAMILY_GEMMA4) ? 8 : 1;
    eng->info.has_gpu_head = (family == TRIPI_FAMILY_GEMMA4);
    snprintf(eng->info.model_fp, sizeof(eng->info.model_fp), "syn_model_fp_e2_%d", (int)family);
    snprintf(eng->info.tok_fp,   sizeof(eng->info.tok_fp),   "syn_tok_fp_e2_v1");

    eng->h_buf      = (float *)calloc(SYN_H, sizeof(float));
    eng->logits_buf = (float *)calloc(SYN_VOCAB, sizeof(float));
    CHECK(eng->h_buf && eng->logits_buf, "engine scratch");
    pthread_mutex_init(&eng->spec_prior_mu, NULL);
    if (with_pld) {
        eng->pld = tripi_pld_create(3, 8, 2);
        CHECK(eng->pld != NULL, "tripi_pld_create");
    }
    if (family == TRIPI_FAMILY_GEMMA4) {
        eng->gemma4_runner = (TriPiGemma4Runner *)calloc(1, sizeof(TriPiGemma4Runner));
        CHECK(eng->gemma4_runner != NULL, "calloc g4");
        tripi_gemma4_reset(eng->gemma4_runner);
    }
    tripi_engine_reset(eng);
    return eng;
}

static void syn_engine_destroy(TriPiEngine *eng) {
    if (!eng) return;
    if (eng->pld) tripi_pld_destroy(eng->pld);
    free(eng->gemma4_runner);
    free(eng->h_buf);
    free(eng->logits_buf);
    free(eng->gen_out_buf);
    free(eng->gen_itl_buf);
    free(eng->gen_pass_ms_buf);
    free(eng->gen_pass_toks_buf);
    pthread_mutex_destroy(&eng->spec_prior_mu);
    if (g_active_syn == (SynBackend *)eng->ops_ctx) g_active_syn = NULL;
    free(eng->ops_ctx);
    free(eng);
}

/* ============================================================================
 * Test 1: Lifecycle, validation, deep-copy independence, ABI lowering & OOM
 * ============================================================================ */
static void test_req_opts_core_validation_and_abi(void) {
    /* Zero-init and init_default are both valid, empty, and equal */
    TriPiReqOptions z;
    memset(&z, 0, sizeof(z));
    TriPiReqOptions d;
    tripi_req_opts_init_default(&d);

    CHECK(tripi_req_opts_validate(NULL, 64, NULL, 0) == 0, "NULL valid");
    CHECK(tripi_req_opts_validate(&z, 64, NULL, 0) == 0, "zero-init valid");
    CHECK(tripi_req_opts_validate(&d, 64, NULL, 0) == 0, "init_default valid");
    CHECK(tripi_req_opts_is_empty(NULL) && tripi_req_opts_is_empty(&z) && tripi_req_opts_is_empty(&d),
          "empty predicates");
    CHECK(!tripi_req_opts_has_sampling_extensions(&z) && !tripi_req_opts_has_sampling_extensions(&d),
          "no sampling ext on defaults");
    CHECK(tripi_req_opts_equal(&z, &d) && tripi_req_opts_equal(NULL, &d), "default equality");

    /* Build rich options with every variable-length field populated */
    TriPiReqOptions rich;
    tripi_req_opts_init_default(&rich);
    rich.min_p              = 0.08f;
    rich.typical_p          = 0.92f;
    rich.presence_penalty   = 0.6f;
    rich.frequency_penalty  = -0.4f;
    rich.penalty_window     = 128;
    rich.dry_multiplier     = 0.5f;
    rich.dry_base           = 1.75f;
    rich.dry_allowed_length = 2;
    rich.xtc_probability    = 0.2f;
    rich.xtc_threshold      = 0.1f;
    rich.mirostat_mode      = 2;
    rich.mirostat_tau       = 5.0f;
    rich.mirostat_eta       = 0.1f;
    rich.logprobs           = true;
    rich.top_logprobs       = 8;
    rich.spec_prefill_mode  = TRIPI_SPEC_PREFILL_OFF;
    rich.spec_gate_override = TRIPI_OPT_TRI_ON;
    rich.spec_disable_all   = TRIPI_OPT_TRI_ON;
    rich.spec_max_draft_k   = 4;
    rich.spec_g4_tail_aux_set = true;
    rich.spec_g4_tail_aux   = 64;
    rich.state_option_flags = TRIPI_STATE_OPT_EXACT_KV;
    rich.priority           = 25;
    rich.timeout_ms         = 10000ULL;
    rich.choice_index       = 2u;

    CHECK(tripi_req_opts_add_logit_bias(&rich, 30, 2.0f) == 0, "bias 30");
    CHECK(tripi_req_opts_add_logit_bias(&rich, 5, -1.5f) == 0, "bias 5");
    CHECK(tripi_req_opts_add_logit_bias(&rich, 15, 0.5f) == 0, "bias 15");
    CHECK(tripi_req_opts_add_logit_bias(&rich, 15, 0.25f) != 0, "duplicate bias rejected");
    CHECK(tripi_req_opts_add_stop(&rich, "STOP_A") == 0, "stop A");
    CHECK(tripi_req_opts_add_stop(&rich, "STOP_B") == 0, "stop B");
    CHECK(tripi_req_opts_add_adapter(&rich, "sha256:adapter1", 0.8f) == 0, "adapter 1");
    CHECK(tripi_req_opts_add_adapter(&rich, "sha256:adapter2", -0.0f) == 0, "adapter 2");
    CHECK(tripi_req_opts_set_constraint(&rich, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                        "{\"type\":\"object\"}", 17u, true) == 0, "constraint");
    CHECK(tripi_req_opts_set_model_namespace(&rich, "prod/v2") == 0, "ns");
    CHECK(tripi_req_opts_set_renderer_digest(&rich, "jinja:abcd1234") == 0, "renderer");
    CHECK(tripi_req_opts_set_state_options_digest(&rich, "hadamard=1") == 0, "state_opts");
    CHECK(tripi_req_opts_set_tenant_id(&rich, "tenant_alpha") == 0, "tenant");
    CHECK(tripi_req_opts_set_conversation_id(&rich, "conv_42") == 0, "conv");
    CHECK(tripi_req_opts_set_request_id(&rich, "req_999") == 0, "req_id");

    CHECK(!tripi_req_opts_is_empty(&rich), "rich is non-empty");
    CHECK(tripi_req_opts_has_sampling_extensions(&rich), "rich has sampling extensions");
    CHECK(tripi_req_opts_validate(&rich, 64, NULL, 0) == 0, "rich validates");

    /* Deep-copy clone + mutation/destroy independence + idempotent double destroy */
    TriPiReqOptions cloned;
    unsigned long a0 = t_alloc_count;
    CHECK(tripi_req_opts_clone(&rich, &cloned) == 0, "clone rich");
    unsigned long clone_allocs = t_alloc_count - a0;
    CHECK(clone_allocs >= 10, "expected >=10 allocs in rich clone (got %lu)", clone_allocs);
    CHECK(tripi_req_opts_equal(&rich, &cloned), "cloned equals rich");
    CHECK(cloned.logit_biases[0].token_id == 5 &&
          cloned.logit_biases[1].token_id == 15 &&
          cloned.logit_biases[2].token_id == 30, "logit_biases canonical ascending order");
    CHECK(tripi_req_opts_clone(&cloned, &cloned) == 0, "self-clone safe");

    /* Scribble and destroy source; clone must be completely unaffected */
    rich.stop_strings[0][0] = 'X';
    rich.adapters[0].adapter_digest[0] = 'Z';
    rich.constraint_spec[0] = '!';
    tripi_req_opts_destroy(&rich);
    tripi_req_opts_destroy(&rich); /* idempotent double destroy */
    CHECK(strcmp(cloned.stop_strings[0], "STOP_A") == 0, "stop deep copy intact");
    CHECK(strcmp(cloned.adapters[0].adapter_digest, "sha256:adapter1") == 0, "adapter deep copy intact");
    CHECK(strcmp(cloned.constraint_spec, "{\"type\":\"object\"}") == 0, "constraint deep copy intact");

    /* OOM sweep across EVERY single allocation in tripi_req_opts_clone() */
    for (unsigned long fail_at = 1; fail_at <= clone_allocs; fail_at++) {
        TriPiReqOptions partial;
        t_oom_after = (int)(fail_at - 1u);
        CHECK(tripi_req_opts_clone(&cloned, &partial) != 0, "clone OOM at %lu must fail", fail_at);
        CHECK(t_oom_after == -1, "clone OOM %lu reached", fail_at);
        tripi_req_opts_destroy(&partial); /* idempotent on zeroed dst */
    }

    /* Validation rejection matrix */
    char ebuf[128];
    {
        TriPiReqOptions bad;
        tripi_req_opts_init_default(&bad);
        bad.version = 99u;
        CHECK(tripi_req_opts_validate(&bad, 64, ebuf, sizeof(ebuf)) != 0 && ebuf[0] != '\0', "bad version");
        bad.version = TRIPI_REQ_OPTS_VERSION;

        bad.flags = 1ULL;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "unknown flag");
        bad.flags = 0ULL;

        bad.min_p = NAN;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "NaN min_p");
        bad.min_p = 1.1f;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "min_p > 1");
        bad.min_p = 0.0f;

        bad.presence_penalty = 2.5f;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "presence > 2");
        bad.presence_penalty = 0.0f;

        bad.frequency_penalty = -2.5f;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "frequency < -2");
        bad.frequency_penalty = 0.0f;

        bad.top_logprobs = 3;
        bad.logprobs = false;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "top_logprobs without logprobs");
        bad.logprobs = true;
        bad.top_logprobs = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS + 1;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "top_logprobs > max");
        bad.logprobs = false;
        bad.top_logprobs = 0;

        TriPiLogitBias dup_lb[2] = { { 4, 1.0f }, { 4, -1.0f } };
        bad.logit_biases = dup_lb;
        bad.n_logit_biases = 2;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "dup logit_bias");
        TriPiLogitBias oov_lb[1] = { { 64, 1.0f } };
        bad.logit_biases = oov_lb;
        bad.n_logit_biases = 1;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "oov logit_bias");
        CHECK(tripi_req_opts_validate(&bad, 0, NULL, 0) == 0, "vocab_opt=0 skips upper bound");
        bad.logit_biases = NULL;
        bad.n_logit_biases = 1;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "null ptr with nonzero count");
        bad.logit_biases = oov_lb;
        bad.n_logit_biases = 0;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "nonnull ptr with zero count");
        bad.logit_biases = NULL;

        char emb_nul[6] = { 'a', 'b', '\0', 'c', 'd', '\0' };
        bad.constraint_kind = TRIPI_CONSTRAINT_REGEX;
        bad.constraint_spec = emb_nul;
        bad.constraint_spec_len = 5u;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "embedded NUL in constraint");
        bad.constraint_kind = TRIPI_CONSTRAINT_NONE;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "spec set with kind=NONE");
        bad.constraint_spec = NULL;
        bad.constraint_spec_len = 0u;

        bad.priority = 101;
        CHECK(tripi_req_opts_validate(&bad, 64, NULL, 0) != 0, "priority out of range");
        bad.priority = 0;
    }

    /* ABI lowering (tripi_req_opts_from_abi): NULL, tight 16B header, poisoned 16B->64B, full 64B, errors */
    {
        TriPiReqOptions out;
        CHECK(tripi_req_opts_from_abi(NULL, NULL, &out) == 0 && tripi_req_opts_is_empty(&out),
              "from_abi NULL");
        tripi_req_opts_destroy(&out);

        /* Tight 16-byte heap allocation: ASan verifies zero OOB read past byte 16 */
        uint8_t *hdr16 = (uint8_t *)malloc(TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
        CHECK(hdr16 != NULL, "malloc hdr16");
        uint32_t sz16 = TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE;
        uint32_t ver11 = TRIPI_ENGINE_ABI_V1_1;
        uint64_t fl0 = 0ULL;
        memcpy(hdr16 + 0, &sz16, 4);
        memcpy(hdr16 + 4, &ver11, 4);
        memcpy(hdr16 + 8, &fl0, 8);
        CHECK(tripi_req_opts_from_abi((const TriPiAbiGenOptions *)hdr16, NULL, &out) == 0 &&
              tripi_req_opts_is_empty(&out), "from_abi tight 16B header");
        tripi_req_opts_destroy(&out);
        free(hdr16);

        /* 64-byte buffer stamped 16B with poisoned trailing bytes [16..63] must still succeed */
        uint8_t hdr_pois[TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE];
        memset(hdr_pois, 0xFF, sizeof(hdr_pois));
        memcpy(hdr_pois + 0, &sz16, 4);
        memcpy(hdr_pois + 4, &ver11, 4);
        memcpy(hdr_pois + 8, &fl0, 8);
        CHECK(tripi_req_opts_from_abi((const TriPiAbiGenOptions *)hdr_pois, NULL, &out) == 0,
              "from_abi 16B ignores omitted trailing bytes");
        tripi_req_opts_destroy(&out);

        /* Full 64-byte ABI v1.1 + AbiGenParams stop strings */
        TriPiAbiGenOptions full64;
        memset(&full64, 0, sizeof(full64));
        full64.struct_size = TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE;
        full64.abi_version = TRIPI_ENGINE_ABI_V1_1;
        const char *abi_stops[2] = { "END1", "END2" };
        TriPiAbiGenParams agp;
        memset(&agp, 0, sizeof(agp));
        agp.struct_size    = (uint32_t)sizeof(agp);
        agp.stop_strings   = abi_stops;
        agp.n_stop_strings = 2;
        CHECK(tripi_req_opts_from_abi(&full64, &agp, &out) == 0 &&
              out.n_stop_strings == 2u &&
              strcmp(out.stop_strings[0], "END1") == 0 &&
              strcmp(out.stop_strings[1], "END2") == 0, "from_abi full64 + stops");
        tripi_req_opts_destroy(&out);

        /* Reject bad sizes, bad versions, unknown flags, non-zero reserved */
        full64.struct_size = 32u;
        CHECK(tripi_req_opts_from_abi(&full64, NULL, &out) != 0, "bad abi size 32");
        full64.struct_size = TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE;

        full64.abi_version = TRIPI_ENGINE_ABI_V1_0;
        CHECK(tripi_req_opts_from_abi(&full64, NULL, &out) != 0, "v1.0 abi_version rejected for v1.1 opts");
        full64.abi_version = TRIPI_ENGINE_ABI_MAKE_VERSION(1u, 9u);
        CHECK(tripi_req_opts_from_abi(&full64, NULL, &out) != 0, "future minor rejected");
        full64.abi_version = TRIPI_ENGINE_ABI_V1_1;

        full64.flags = 1ULL << 3;
        CHECK(tripi_req_opts_from_abi(&full64, NULL, &out) != 0, "unknown abi flag rejected");
        full64.flags = 0ULL;

        full64.reserved[2] = 1ULL;
        CHECK(tripi_req_opts_from_abi(&full64, NULL, &out) != 0, "non-zero reserved rejected");
        full64.reserved[2] = 0ULL;
    }

    tripi_req_opts_destroy(&cloned);
    printf("ok (1) TriPiReqOptions core lifecycle, validation, deep-copy, %lu clone OOM paths, ABI lowering\n",
           clone_allocs);
}

static int noop_exclusive_cb(void *ctx) { (void)ctx; return 0; }

/* ============================================================================
 * Test 2: Canonical v2 context & prefix keys + anti-collision + disk v1 rejection
 * ============================================================================ */
static void test_v2_keys_and_disk_invalidation(void) {
    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    snprintf(info.model_fp, sizeof(info.model_fp), "model_sha_12345");
    snprintf(info.tok_fp,   sizeof(info.tok_fp),   "tok_sha_67890");
    info.family  = TRIPI_FAMILY_MOE;
    info.nl      = 8;
    info.H       = SYN_H;
    info.NH      = 4;
    info.NKV     = 2;
    info.HD      = 4;
    info.kv_type = 1;
    info.tmax    = 256;

    TriPiKeyIdentity id = {
        .template_id     = "qwen4",
        .enable_thinking = false,
        .media_digest    = "",
        .tenant_id       = "alice",
        .conversation_id = "c1",
        .recall_digest   = "",
    };

    int32_t toks[20];
    for (int i = 0; i < 20; i++) toks[i] = 1 + i;

    TriPiReqOptions def, zero;
    tripi_req_opts_init_default(&def);
    memset(&zero, 0, sizeof(zero));

    char c_null[TRIPI_SHA256_HEX], c_def[TRIPI_SHA256_HEX], c_zero[TRIPI_SHA256_HEX];
    char p_null[TRIPI_SHA256_HEX], p_def[TRIPI_SHA256_HEX], p_zero[TRIPI_SHA256_HEX];
    CHECK(tripi_req_opts_hash_ctx_key_v2(&info, &id, NULL, c_null) == 0, "ctx null");
    CHECK(tripi_req_opts_hash_ctx_key_v2(&info, &id, &def, c_def) == 0, "ctx def");
    CHECK(tripi_req_opts_hash_ctx_key_v2(&info, &id, &zero, c_zero) == 0, "ctx zero");
    CHECK(strcmp(c_null, c_def) == 0 && strcmp(c_null, c_zero) == 0, "ctx NULL==def==zero");

    CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &id, NULL, toks, 20, p_null) == 0, "pf null");
    CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &id, &def, toks, 20, p_def) == 0, "pf def");
    CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &id, &zero, toks, 20, p_zero) == 0, "pf zero");
    CHECK(strcmp(p_null, p_def) == 0 && strcmp(p_null, p_zero) == 0, "pf NULL==def==zero");
    CHECK(strcmp(c_null, p_null) != 0, "ctx and prefix domains distinct");

    /* Purely downstream sampling/logprobs/grammar/stops/spec/tracing options MUST NOT change keys */
    TriPiReqOptions ds;
    tripi_req_opts_init_default(&ds);
    ds.min_p             = 0.15f;
    ds.typical_p         = 0.85f;
    ds.presence_penalty  = 1.2f;
    ds.frequency_penalty = -0.8f;
    ds.penalty_window    = 256;
    ds.dry_multiplier    = 0.7f;
    ds.xtc_probability   = 0.3f;
    ds.mirostat_mode     = 1;
    ds.logprobs          = true;
    ds.top_logprobs      = 10;
    ds.spec_prefill_mode = TRIPI_SPEC_PREFILL_OFF;
    ds.spec_disable_all  = TRIPI_OPT_TRI_ON;
    ds.spec_max_draft_k  = 3;
    ds.priority          = -20;
    ds.timeout_ms        = 5000ULL;
    ds.choice_index      = 3u;
    CHECK(tripi_req_opts_add_logit_bias(&ds, 10, 5.0f) == 0, "ds bias");
    CHECK(tripi_req_opts_add_stop(&ds, "STOP") == 0, "ds stop");
    CHECK(tripi_req_opts_set_constraint(&ds, TRIPI_CONSTRAINT_GBNF, "root ::= \"ok\"", 13u, true) == 0, "ds gbnf");
    CHECK(tripi_req_opts_set_request_id(&ds, "req-xyz-123") == 0, "ds req_id");

    char c_ds[TRIPI_SHA256_HEX], p_ds[TRIPI_SHA256_HEX];
    CHECK(tripi_req_opts_hash_ctx_key_v2(&info, &id, &ds, c_ds) == 0, "ctx ds");
    CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &id, &ds, toks, 20, p_ds) == 0, "pf ds");
    CHECK(strcmp(c_null, c_ds) == 0 && strcmp(p_null, p_ds) == 0,
          "downstream sampling/reporting/routing options must NOT change v2 keys");
    tripi_req_opts_destroy(&ds);

    /* State-changing fields MUST partition both ctx_key and prefix_key */
    char ck[TRIPI_SHA256_HEX], pk[TRIPI_SHA256_HEX];
    {
        TriPiReqOptions o;
        tripi_req_opts_init_default(&o);
        CHECK(tripi_req_opts_add_adapter(&o, "ad_A", 1.0f) == 0, "ad_A");
        tripi_req_opts_hash_ctx_key_v2(&info, &id, &o, ck);
        tripi_req_opts_hash_prefix_key_v2(&info, &id, &o, toks, 20, pk);
        CHECK(strcmp(ck, c_null) != 0 && strcmp(pk, p_null) != 0, "adapter partitions keys");

        /* Same adapter, different scale -> different key; -0.0f == +0.0f */
        char ck2[TRIPI_SHA256_HEX], ck_neg0[TRIPI_SHA256_HEX], ck_pos0[TRIPI_SHA256_HEX];
        o.adapters[0].scale = 0.5f;
        tripi_req_opts_hash_ctx_key_v2(&info, &id, &o, ck2);
        CHECK(strcmp(ck, ck2) != 0, "adapter scale partitions key");
        o.adapters[0].scale = -0.0f;
        tripi_req_opts_hash_ctx_key_v2(&info, &id, &o, ck_neg0);
        o.adapters[0].scale = +0.0f;
        tripi_req_opts_hash_ctx_key_v2(&info, &id, &o, ck_pos0);
        CHECK(strcmp(ck_neg0, ck_pos0) == 0, "-0.0f and +0.0f adapter scale normalize identically");
        tripi_req_opts_destroy(&o);
    }
    {
        TriPiReqOptions o;
        tripi_req_opts_init_default(&o);
        CHECK(tripi_req_opts_set_renderer_digest(&o, "jinja_sha_v2") == 0, "ren");
        tripi_req_opts_hash_ctx_key_v2(&info, &id, &o, ck);
        tripi_req_opts_hash_prefix_key_v2(&info, &id, &o, toks, 20, pk);
        CHECK(strcmp(ck, c_null) != 0 && strcmp(pk, p_null) != 0, "renderer_digest partitions keys");
        tripi_req_opts_destroy(&o);
    }
    /* Cross-engine parity fix 3e: nonzero captured_token_origin MUST partition both ctx_key
     * and prefix_key, while captured_token_origin == 0 MUST preserve exact legacy v2 hashes. */
    {
        TriPiKeyIdentity id_o0 = id;
        id_o0.captured_token_origin = 0;
        TriPiKeyIdentity id_o64 = id;
        id_o64.captured_token_origin = 64;
        TriPiKeyIdentity id_o128 = id;
        id_o128.captured_token_origin = 128;

        char c_o0[TRIPI_SHA256_HEX], p_o0[TRIPI_SHA256_HEX];
        char c_o64[TRIPI_SHA256_HEX], p_o64[TRIPI_SHA256_HEX];
        char c_o128[TRIPI_SHA256_HEX], p_o128[TRIPI_SHA256_HEX];
        CHECK(tripi_req_opts_hash_ctx_key_v2(&info, &id_o0, NULL, c_o0) == 0, "ctx origin=0");
        CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &id_o0, NULL, toks, 20, p_o0) == 0, "pf origin=0");
        CHECK(strcmp(c_o0, c_null) == 0 && strcmp(p_o0, p_null) == 0,
              "captured_token_origin=0 preserves exact legacy v2 hashes");

        CHECK(tripi_req_opts_hash_ctx_key_v2(&info, &id_o64, NULL, c_o64) == 0, "ctx origin=64");
        CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &id_o64, NULL, toks, 20, p_o64) == 0, "pf origin=64");
        CHECK(tripi_req_opts_hash_ctx_key_v2(&info, &id_o128, NULL, c_o128) == 0, "ctx origin=128");
        CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &id_o128, NULL, toks, 20, p_o128) == 0, "pf origin=128");
        CHECK(strcmp(c_o64, c_null) != 0 && strcmp(p_o64, p_null) != 0,
              "captured_token_origin=64 partitions ctx and prefix keys");
        CHECK(strcmp(c_o64, c_o128) != 0 && strcmp(p_o64, p_o128) != 0,
              "distinct captured_token_origin values produce distinct keys");
    }
    {
        TriPiReqOptions o;
        tripi_req_opts_init_default(&o);
        CHECK(tripi_req_opts_set_model_namespace(&o, "tenant-model-ns") == 0, "ns");
        tripi_req_opts_hash_ctx_key_v2(&info, &id, &o, ck);
        tripi_req_opts_hash_prefix_key_v2(&info, &id, &o, toks, 20, pk);
        CHECK(strcmp(ck, c_null) != 0 && strcmp(pk, p_null) != 0, "model_namespace partitions keys");
        tripi_req_opts_destroy(&o);
    }
    {
        TriPiReqOptions o;
        tripi_req_opts_init_default(&o);
        o.state_option_flags = TRIPI_STATE_OPT_EXACT_KV;
        tripi_req_opts_hash_ctx_key_v2(&info, &id, &o, ck);
        CHECK(strcmp(ck, c_null) != 0, "state_option_flags partitions key");
        o.state_option_flags = 0ULL;
        CHECK(tripi_req_opts_set_state_options_digest(&o, "rope_scale=2.0") == 0, "st_dig");
        tripi_req_opts_hash_ctx_key_v2(&info, &id, &o, ck);
        CHECK(strcmp(ck, c_null) != 0, "state_options_digest partitions key");
        tripi_req_opts_destroy(&o);
    }
    {
        /* Exact token change in prefix changes prefix_key */
        int32_t toks2[20];
        memcpy(toks2, toks, sizeof(toks));
        toks2[19] ^= 1;
        tripi_req_opts_hash_prefix_key_v2(&info, &id, NULL, toks2, 20, pk);
        CHECK(strcmp(pk, p_null) != 0, "token mutation changes prefix key");

        /* Length-prefix anti-collision: ("ab","c") != ("a","bc") */
        TriPiKeyIdentity id_ab = id, id_a = id;
        id_ab.tenant_id = "ab"; id_ab.conversation_id = "c";
        id_a.tenant_id  = "a";  id_a.conversation_id  = "bc";
        char k1[TRIPI_SHA256_HEX], k2[TRIPI_SHA256_HEX];
        tripi_req_opts_hash_ctx_key_v2(&info, &id_ab, NULL, k1);
        tripi_req_opts_hash_ctx_key_v2(&info, &id_a,  NULL, k2);
        CHECK(strcmp(k1, k2) != 0, "length-prefix encoding prevents boundary collision");
    }

    /* End-to-end scheduler disk checkpoint v2 save/cold-restore + legacy v1 rejection */
    char dir_tmpl[] = "/tmp/tripi_e2_disk_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp");

    TriPiEngine *eng = syn_engine_create(TRIPI_FAMILY_MOE, false);
    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 2;
    scfg.force_batch_path = true;
    scfg.checkpoint_dir   = dir;

    TriPiScheduler *s1 = tripi_scheduler_create(eng, &scfg);
    CHECK(s1 != NULL, "create s1");

    TriPiReqOptions opt_v2;
    tripi_req_opts_init_default(&opt_v2);
    CHECK(tripi_req_opts_add_adapter(&opt_v2, "lora_disk_test", 1.0f) == 0, "ad disk");
    CHECK(tripi_req_opts_set_model_namespace(&opt_v2, "ns_disk") == 0, "ns disk");

    int32_t prompt[24];
    for (int i = 0; i < 24; i++) prompt[i] = 2 + (i % 50);

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = prompt;
    sub.n_prompt   = 24;
    sub.prefix_len = 18;
    sub.opts       = &opt_v2;
    tripi_gen_params_default(&sub.gp);
    sub.gp.max_new = 8;
    snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "t_disk");

    TriPiSchedReq *r1 = tripi_scheduler_submit(s1, &sub);
    CHECK(r1 != NULL, "submit r1");
    int32_t *ids1 = NULL;
    int n1 = 0;
    CHECK(tripi_sched_req_wait_done(r1, &ids1, &n1, NULL) == 0 && n1 == 8, "r1 done");
    char saved_key[TRIPI_SHA256_HEX];
    snprintf(saved_key, sizeof(saved_key), "%s", tripi_sched_req_prefix_key(r1));
    CHECK(strlen(saved_key) == 64u, "saved_key len");
    tripi_sched_req_release(r1);
    tripi_scheduler_destroy(s1); /* Joins disk worker so .tckp is flushed atomically */

    /* Cold restart with DIFFERENT sampling options (temp/seed/min_p) MUST hit v2 disk checkpoint */
    TriPiScheduler *s2 = tripi_scheduler_create(eng, &scfg);
    CHECK(s2 != NULL, "create s2");
    opt_v2.min_p = 0.05f;
    sub.gp.seed  = 999ULL;
    TriPiSchedReq *r2 = tripi_scheduler_submit(s2, &sub);
    CHECK(r2 != NULL, "submit r2");
    int32_t *ids2 = NULL;
    int n2 = 0;
    CHECK(tripi_sched_req_wait_done(r2, &ids2, &n2, NULL) == 0 && n2 == 8, "r2 done");
    CHECK(tripi_sched_req_was_prefix_hit(r2) && tripi_sched_req_cached_tokens(r2) == 18,
          "v2 cold restore hit with different sampling opts");
    CHECK(memcmp(ids1, ids2, 8u * sizeof(int32_t)) == 0, "v2 cold restore parity");
    TriPiSchedStats st2;
    tripi_scheduler_stats(s2, &st2);
    CHECK(st2.disk_ckpt_hits == 1u && st2.disk_ckpt_rejects == 0u, "disk_ckpt_hits == 1");
    free(ids2);
    tripi_sched_req_release(r2);
    tripi_scheduler_destroy(s2);

    /* P1-05: Scheduler turn-boundary save/load MUST isolate checkpoints by captured_token_origin! */
    {
        TriPiSchedulerConfig ocfg;
        tripi_scheduler_config_default(&ocfg);
        ocfg.max_batch        = 2;
        ocfg.max_prefix_slots = 4;
        ocfg.force_batch_path = true;
        TriPiScheduler *so = tripi_scheduler_create(eng, &ocfg);
        CHECK(so != NULL, "create origin sched");

        TriPiSchedSubmit sub_o64 = sub;
        sub_o64.save_turn_checkpoint       = true;
        sub_o64.mkkv_captured_token_origin = 64;
        TriPiSchedReq *ro1 = tripi_scheduler_submit(so, &sub_o64);
        CHECK(ro1 != NULL, "submit ro1 origin=64");
        int32_t *oid1 = NULL;
        int on1 = 0;
        CHECK(tripi_sched_req_wait_done(ro1, &oid1, &on1, NULL) == 0 && on1 == 8, "ro1 done");
        CHECK(!tripi_sched_req_was_prefix_hit(ro1), "ro1 cold miss");

        /* Build turn-2 prompt containing ALL 24 prompt tokens + ALL 8 generated tokens (= 32-tok turn
         * checkpoint) plus 4 new user tokens (n_prompt = 36, prefix_len = 32). */
        int32_t turn2[36];
        memcpy(turn2, sub_o64.prompt_ids, (size_t)sub_o64.n_prompt * sizeof(int32_t));
        memcpy(turn2 + sub_o64.n_prompt, oid1, (size_t)on1 * sizeof(int32_t));
        const int32_t turn2_pos = sub_o64.n_prompt + on1; /* 32 */
        for (int k = 0; k < 4; k++) turn2[turn2_pos + k] = 501 + k;

        /* Follow-up with identical 36-tok turn-2 prompt & tenant but origin=0 MUST NOT hit either
         * the 18-tok prefix checkpoint OR the 32-tok turn checkpoint! */
        TriPiSchedSubmit sub_o0 = sub_o64;
        sub_o0.prompt_ids                 = turn2;
        sub_o0.n_prompt                   = turn2_pos + 4;
        sub_o0.prefix_len                 = turn2_pos;
        sub_o0.save_turn_checkpoint       = false;
        sub_o0.mkkv_captured_token_origin = 0;
        TriPiSchedReq *ro_zero = tripi_scheduler_submit(so, &sub_o0);
        CHECK(ro_zero != NULL, "submit ro_zero origin=0");
        int32_t *oid_z = NULL;
        int on_z = 0;
        CHECK(tripi_sched_req_wait_done(ro_zero, &oid_z, &on_z, NULL) == 0 && on_z == 8, "ro_zero done");
        CHECK(!tripi_sched_req_was_prefix_hit(ro_zero),
              "origin=0 request MUST NOT hit origin=64 saved turn checkpoint");
        CHECK(strcmp(tripi_sched_req_ctx_key(ro1), tripi_sched_req_ctx_key(ro_zero)) != 0,
              "origin=64 vs origin=0 ctx_keys differ");

        /* Follow-up with matching origin=64 and full 36-tok turn-2 prompt MUST hit the 31-tok turn
         * checkpoint saved at csrc/tripi_scheduler.c (n_prompt + n_gen - 1 = 31; last generated token
         * is not fed back into KV cache, strictly > n_prompt=24 and initial prefix_len=18)! */
        const int32_t exp_turn_pos = sub_o64.n_prompt + on1 - 1; /* 31 */
        TriPiSchedSubmit sub_o64_t2 = sub_o64;
        sub_o64_t2.prompt_ids           = turn2;
        sub_o64_t2.n_prompt             = turn2_pos + 4;
        sub_o64_t2.prefix_len           = turn2_pos;
        sub_o64_t2.save_turn_checkpoint = false;
        TriPiSchedReq *ro2 = tripi_scheduler_submit(so, &sub_o64_t2);
        CHECK(ro2 != NULL, "submit ro2 origin=64");
        int32_t *oid2 = NULL;
        int on2 = 0;
        CHECK(tripi_sched_req_wait_done(ro2, &oid2, &on2, NULL) == 0 && on2 == 8, "ro2 done");
        CHECK(tripi_sched_req_was_prefix_hit(ro2) && tripi_sched_req_cached_tokens(ro2) == exp_turn_pos,
              "matching origin=64 follow-up hits exact 31-tok saved turn checkpoint (got %d exp %d)",
              tripi_sched_req_cached_tokens(ro2), (int)exp_turn_pos);

        free(oid1); free(oid_z); free(oid2);
        tripi_sched_req_release(ro1);
        tripi_sched_req_release(ro_zero);
        tripi_sched_req_release(ro2);
        tripi_scheduler_destroy(so);
    }

    /* Corrupt saved .tckp header version from 2 -> 1 (recomputing valid v1 header SHA-256!)
     * and verify cold scheduler s3 cleanly REJECTS legacy v1 format and still matches parity. */
    char ckpt_path[640];
    snprintf(ckpt_path, sizeof(ckpt_path), "%s/%s.tckp", dir, saved_key);
    {
        int fd = open(ckpt_path, O_RDWR);
        CHECK(fd >= 0, "open ckpt_path");
        uint8_t hdr[256];
        CHECK(pread(fd, hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr), "read hdr");
        uint32_t v1 = 1u;
        memcpy(hdr + 8, &v1, sizeof(v1));
        /* Recompute header_sha256 at offset 152 (covering bytes 0..151) so ONLY version mismatches */
        TriPiSha256 sh;
        tripi_sha256_init(&sh);
        tripi_sha256_update(&sh, hdr, 152u);
        tripi_sha256_final(&sh, hdr + 152u);
        CHECK(pwrite(fd, hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr), "write legacy v1 hdr");
        close(fd);
    }

    TriPiScheduler *s3 = tripi_scheduler_create(eng, &scfg);
    CHECK(s3 != NULL, "create s3");
    TriPiSchedReq *r3 = tripi_scheduler_submit(s3, &sub);
    CHECK(r3 != NULL, "submit r3");
    int32_t *ids3 = NULL;
    int n3 = 0;
    CHECK(tripi_sched_req_wait_done(r3, &ids3, &n3, NULL) == 0 && n3 == 8, "r3 done");
    CHECK(!tripi_sched_req_was_prefix_hit(r3), "legacy v1 disk ckpt must NOT hit");
    CHECK(memcmp(ids1, ids3, 8u * sizeof(int32_t)) == 0, "fallback parity after v1 reject");
    TriPiSchedStats st3;
    tripi_scheduler_stats(s3, &st3);
    CHECK(st3.disk_ckpt_rejects == 1u && st3.disk_ckpt_hits == 0u,
          "expected disk_ckpt_rejects==1 (got %llu)", (unsigned long long)st3.disk_ckpt_rejects);
    free(ids3);
    tripi_sched_req_release(r3);
    tripi_scheduler_destroy(s3);

    /* Restore valid v2 header with a valid-SHA256 payload whose backend_slot_deserialize()
     * mutates slot state before returning mismatched restored_pos (17 != 18).
     * Warm up s4 slot 0 so slot_clean[0] == true via idle MADV_DONTNEED release, then submit sub:
     * disk ckpt load MUST clear slot_clean[0] before deserialize so fallback runs backend_slot_reset()
     * instead of inheriting poisoned slot state! */
    {
        int fd = open(ckpt_path, O_RDWR);
        CHECK(fd >= 0, "open ckpt_path for poisoned v2");
        uint8_t hdr[256];
        SynSlotBlob blob;
        CHECK(pread(fd, hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr), "read hdr v2");
        CHECK(pread(fd, &blob, sizeof(blob), 256) == (ssize_t)sizeof(blob), "read blob v2");
        uint32_t v2 = 2u;
        memcpy(hdr + 8, &v2, sizeof(v2));
        blob.n_pos = 17; /* mismatch against hdr.n_pos (18) while magic remains valid */
        blob.state = 0xDEADBEEFCAFEBABEULL;
        CHECK(pwrite(fd, &blob, sizeof(blob), 256) == (ssize_t)sizeof(blob), "write poisoned blob");
        TriPiSha256 sh;
        tripi_sha256_init(&sh);
        tripi_sha256_update(&sh, &blob, sizeof(blob));
        tripi_sha256_final(&sh, hdr + 120u); /* payload_sha256 */
        tripi_sha256_init(&sh);
        tripi_sha256_update(&sh, hdr, 152u);
        tripi_sha256_final(&sh, hdr + 152u); /* header_sha256 */
        CHECK(pwrite(fd, hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr), "write poisoned v2 hdr");
        close(fd);
    }

    TriPiScheduler *s4 = tripi_scheduler_create(eng, &scfg);
    CHECK(s4 != NULL, "create s4");
    {
        /* Warm-up request without prefix caching leaves slot 0 idle and slot_clean[0] == true */
        TriPiSchedSubmit rw_sub;
        memset(&rw_sub, 0, sizeof(rw_sub));
        rw_sub.prompt_ids = prompt;
        rw_sub.n_prompt   = 4;
        rw_sub.prefix_len = 0;
        tripi_gen_params_default(&rw_sub.gp);
        rw_sub.gp.max_new = 1;
        TriPiSchedReq *rw = tripi_scheduler_submit(s4, &rw_sub);
        CHECK(rw != NULL, "submit rw");
        int32_t *idsw = NULL;
        int nw = 0;
        CHECK(tripi_sched_req_wait_done(rw, &idsw, &nw, NULL) == 0 && nw == 1, "rw done");
        free(idsw);
        tripi_sched_req_release(rw);
        /* Synchronous barrier on inference thread guarantees sched_release_idle_slots ran */
        CHECK(tripi_scheduler_run_exclusive(s4, noop_exclusive_cb, NULL) == 0, "s4 barrier");
    }
    TriPiSchedReq *r4 = tripi_scheduler_submit(s4, &sub);
    CHECK(r4 != NULL, "submit r4");
    int32_t *ids4 = NULL;
    int n4 = 0;
    CHECK(tripi_sched_req_wait_done(r4, &ids4, &n4, NULL) == 0 && n4 == 8, "r4 done");
    CHECK(!tripi_sched_req_was_prefix_hit(r4), "poisoned v2 disk ckpt must NOT hit");
    CHECK(memcmp(ids1, ids4, 8u * sizeof(int32_t)) == 0,
          "fallback parity after poisoned disk deserialize on clean slot (slot_clean must be cleared)");
    TriPiSchedStats st4;
    tripi_scheduler_stats(s4, &st4);
    CHECK(st4.disk_ckpt_rejects == 1u && st4.disk_ckpt_hits == 0u,
          "expected s4 disk_ckpt_rejects==1 (got %llu)", (unsigned long long)st4.disk_ckpt_rejects);
    free(ids4);
    tripi_sched_req_release(r4);
    tripi_scheduler_destroy(s4);

    unlink(ckpt_path);
    rmdir(dir);
    free(ids1);
    tripi_req_opts_destroy(&opt_v2);
    syn_engine_destroy(eng);
    printf("ok (2) v2 ctx/prefix keys: state partitioning, sampling invariance, anti-collision, v2 disk hit & v1/poisoned reject\n");
}

/* ============================================================================
 * Test 3: Empty-options A4 parity across ALL *_opts generation entry points
 * ============================================================================ */
typedef struct {
    char   buf[256];
    size_t len;
} TextAcc;

static int acc_tok_cb(int32_t tid, const char *piece, size_t plen, void *user) {
    (void)tid;
    TextAcc *a = (TextAcc *)user;
    if (a->len + plen < sizeof(a->buf)) {
        memcpy(a->buf + a->len, piece, plen);
        a->len += plen;
        a->buf[a->len] = '\0';
    }
    return 0;
}

static void test_empty_opts_a4_parity_and_generate_routes(void) {
    TriPiEngine *eng = syn_engine_create(TRIPI_FAMILY_MOE, true);
    int32_t prompt[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4 };
    float embeds[16 * SYN_H];
    for (int i = 0; i < 16 * SYN_H; i++) embeds[i] = (float)(i % 7) * 0.25f;

    TriPiReqOptions def_opts, zero_opts;
    tripi_req_opts_init_default(&def_opts);
    memset(&zero_opts, 0, sizeof(zero_opts));

    /* Test greedy, stochastic top-k, stochastic full-vocab, and repeat-penalty cases */
    const float temps[4] = { 0.0f, 0.8f, 1.1f, 0.0f };
    const int   tks[4]   = { 40,   12,   0,    40   };
    const float rps[4]   = { 1.0f, 1.0f, 1.25f, 1.3f };

    for (int c = 0; c < 4; c++) {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new        = 12;
        gp.temperature    = temps[c];
        gp.top_k          = tks[c];
        gp.top_p          = 0.9f;
        gp.repeat_penalty = rps[c];
        gp.seed           = 1000ULL + (uint64_t)c * 77ULL;

        /* Legacy tripi_engine_generate_embeds_handoff vs _opts(NULL), _opts(&def), _opts(&zero) */
        int32_t *ids_leg = NULL, *ids_null = NULL, *ids_def = NULL, *ids_zero = NULL;
        int n_leg = 0, n_null = 0, n_def = 0, n_zero = 0;
        uint64_t rng_leg = gp.seed, rng_null = gp.seed, rng_def = gp.seed, rng_zero = gp.seed;
        TextAcc t_leg = {0}, t_null = {0}, t_def = {0}, t_zero = {0};
        TriPiGenStats s_leg = {0}, s_null = {0}, s_def = {0}, s_zero = {0};

        CHECK(tripi_engine_generate_embeds_handoff(eng, prompt, NULL, 16, &gp,
                                                   acc_tok_cb, &t_leg, NULL, NULL, &rng_leg, NULL,
                                                   &ids_leg, &n_leg, &s_leg) == 0, "leg %d", c);
        CHECK(tripi_engine_generate_embeds_handoff_opts(eng, prompt, NULL, 16, &gp, NULL,
                                                        acc_tok_cb, &t_null, NULL, NULL, &rng_null, NULL,
                                                        &ids_null, &n_null, &s_null) == 0, "null %d", c);
        CHECK(tripi_engine_generate_embeds_handoff_opts(eng, prompt, NULL, 16, &gp, &def_opts,
                                                        acc_tok_cb, &t_def, NULL, NULL, &rng_def, NULL,
                                                        &ids_def, &n_def, &s_def) == 0, "def %d", c);
        CHECK(tripi_engine_generate_embeds_handoff_opts(eng, prompt, NULL, 16, &gp, &zero_opts,
                                                        acc_tok_cb, &t_zero, NULL, NULL, &rng_zero, NULL,
                                                        &ids_zero, &n_zero, &s_zero) == 0, "zero %d", c);

        CHECK(n_leg == n_null && n_leg == n_def && n_leg == n_zero, "len parity case %d", c);
        CHECK(memcmp(ids_leg, ids_null, (size_t)n_leg * sizeof(int32_t)) == 0 &&
              memcmp(ids_leg, ids_def,  (size_t)n_leg * sizeof(int32_t)) == 0 &&
              memcmp(ids_leg, ids_zero, (size_t)n_leg * sizeof(int32_t)) == 0, "token parity case %d", c);
        CHECK(rng_leg == rng_null && rng_leg == rng_def && rng_leg == rng_zero,
              "final RNG state parity case %d", c);
        CHECK(t_leg.len == t_def.len && memcmp(t_leg.buf, t_def.buf, t_leg.len) == 0 &&
              t_leg.len == t_zero.len && memcmp(t_leg.buf, t_zero.buf, t_leg.len) == 0,
              "emitted UTF-8 parity case %d", c);
        CHECK(strcmp(s_leg.finish_reason, s_def.finish_reason) == 0, "finish_reason parity %d", c);

        /* Also verify ids_opts and embeds_opts */
        int32_t *ids_i = NULL, *ids_e1 = NULL, *ids_e2 = NULL;
        int ni = 0, ne1 = 0, ne2 = 0;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 16, &gp, &def_opts,
                                             NULL, NULL, &ids_i, &ni, NULL) == 0, "ids_opts %d", c);
        CHECK(ni == n_leg && memcmp(ids_i, ids_leg, (size_t)n_leg * sizeof(int32_t)) == 0, "ids_opts parity %d", c);

        CHECK(tripi_engine_generate_embeds(eng, prompt, embeds, 16, &gp,
                                           NULL, NULL, &ids_e1, &ne1, NULL) == 0, "embeds leg %d", c);
        CHECK(tripi_engine_generate_embeds_opts(eng, prompt, embeds, 16, &gp, &def_opts,
                                                NULL, NULL, &ids_e2, &ne2, NULL) == 0, "embeds opts %d", c);
        CHECK(ne1 == ne2 && memcmp(ids_e1, ids_e2, (size_t)ne1 * sizeof(int32_t)) == 0, "embeds_opts parity %d", c);

        free(ids_leg); free(ids_null); free(ids_def); free(ids_zero);
        free(ids_i); free(ids_e1); free(ids_e2);
    }

    /* Verify opts->stop_strings stops generation at the exact decoded substring */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 16;
        TextAcc full_txt = {0};
        int32_t *full_ids = NULL;
        int n_full = 0;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 16, &gp, NULL,
                                             acc_tok_cb, &full_txt, &full_ids, &n_full, NULL) == 0 &&
              full_txt.len >= 6u, "baseline for stop test");
        char stop_sub[3] = { full_txt.buf[3], full_txt.buf[4], '\0' };

        TriPiReqOptions opt_stop;
        tripi_req_opts_init_default(&opt_stop);
        CHECK(tripi_req_opts_add_stop(&opt_stop, stop_sub) == 0, "add stop");
        int32_t *s_ids = NULL;
        int n_s = 0;
        TriPiGenStats s_st = {0};
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 16, &gp, &opt_stop,
                                             NULL, NULL, &s_ids, &n_s, &s_st) == 0, "gen with opts stop");
        CHECK(n_s == 5 && strcmp(s_st.finish_reason, "stop") == 0,
              "opts->stop_strings expected stop at 5 (got %d, reason=%s)", n_s, s_st.finish_reason);
        free(s_ids);
        free(full_ids);
        tripi_req_opts_destroy(&opt_stop);
    }

    /* Verify opts->spec_disable_all disables PLD without changing tokens, and invalid opts fail cleanly */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new    = 10;
        gp.use_pld    = true;
        gp.pld_policy = TRIPI_POLICY_ON;

        SynBackend *sb = (SynBackend *)eng->ops_ctx;
        sb->pld_verify_calls = 0;
        int32_t *ids_pld = NULL, *ids_nospec = NULL;
        int n_pld = 0, n_nospec = 0;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 16, &gp, &def_opts,
                                             NULL, NULL, &ids_pld, &n_pld, NULL) == 0, "gen pld");

        TriPiReqOptions no_spec;
        tripi_req_opts_init_default(&no_spec);
        no_spec.spec_disable_all = TRIPI_OPT_TRI_ON;
        sb->pld_verify_calls = 0;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 16, &gp, &no_spec,
                                             NULL, NULL, &ids_nospec, &n_nospec, NULL) == 0, "gen no_spec");
        CHECK(sb->pld_verify_calls == 0, "spec_disable_all skipped PLD verify");
        CHECK(n_pld == n_nospec && memcmp(ids_pld, ids_nospec, (size_t)n_pld * sizeof(int32_t)) == 0,
              "spec_disable_all preserves exact greedy output");
        free(ids_pld);
        free(ids_nospec);

        TriPiReqOptions invalid_opt;
        tripi_req_opts_init_default(&invalid_opt);
        invalid_opt.min_p = -0.5f;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 16, &gp, &invalid_opt,
                                             NULL, NULL, NULL, NULL, NULL) != 0,
              "invalid opts rejected by generate_ids_opts");
    }

    syn_engine_destroy(eng);

    /* Gemma-4 resume_opts and from_kv_opts empty-options parity */
    TriPiEngine *g4 = syn_engine_create(TRIPI_FAMILY_GEMMA4, false);
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 8;
        gp.temperature = 0.7f;
        gp.seed        = 555ULL;

        int32_t *r_leg = NULL, *r_opt = NULL;
        int nr_leg = 0, nr_opt = 0;
        uint64_t rng1 = gp.seed, rng2 = gp.seed;

        tripi_gemma4_reset(g4->gemma4_runner);
        tripi_gemma4_prefill(g4->gemma4_runner, prompt, 8, false, false, 0, NULL, NULL, NULL, NULL);
        CHECK(tripi_engine_generate_gemma4_resume(g4, prompt, 16, 8, &gp, NULL, NULL, NULL, NULL,
                                                  &rng1, NULL, &r_leg, &nr_leg, NULL) == 0, "g4 resume leg");

        tripi_gemma4_reset(g4->gemma4_runner);
        tripi_gemma4_prefill(g4->gemma4_runner, prompt, 8, false, false, 0, NULL, NULL, NULL, NULL);
        CHECK(tripi_engine_generate_gemma4_resume_opts(g4, prompt, 16, 8, &gp, &def_opts,
                                                       NULL, NULL, NULL, NULL, &rng2, NULL,
                                                       &r_opt, &nr_opt, NULL) == 0, "g4 resume opts");
        CHECK(nr_leg == nr_opt && rng1 == rng2 &&
              memcmp(r_leg, r_opt, (size_t)nr_leg * sizeof(int32_t)) == 0, "g4 resume_opts A4 parity");
        free(r_leg); free(r_opt);

        /* Gemma-4 from_kv_opts */
        uint8_t mkkv[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
        rng1 = gp.seed; rng2 = gp.seed;
        CHECK(tripi_gemma4_inject_mkkv_v2(g4->gemma4_runner, mkkv, sizeof(mkkv), 0, NULL, NULL, 0) == 0, "inj 1");
        CHECK(tripi_engine_generate_gemma4_from_kv(g4, prompt, 8, 4, &gp, NULL, NULL, NULL, NULL,
                                                   &rng1, NULL, &r_leg, &nr_leg, NULL) == 0, "g4 from_kv leg");
        CHECK(tripi_gemma4_inject_mkkv_v2(g4->gemma4_runner, mkkv, sizeof(mkkv), 0, NULL, NULL, 0) == 0, "inj 2");
        CHECK(tripi_engine_generate_gemma4_from_kv_opts(g4, prompt, 8, 4, &gp, &def_opts,
                                                        NULL, NULL, NULL, NULL, &rng2, NULL,
                                                        &r_opt, &nr_opt, NULL) == 0, "g4 from_kv opts");
        CHECK(nr_leg == nr_opt && rng1 == rng2 &&
              memcmp(r_leg, r_opt, (size_t)nr_leg * sizeof(int32_t)) == 0, "g4 from_kv_opts A4 parity");
        free(r_leg); free(r_opt);
    }
    syn_engine_destroy(g4);
    printf("ok (3) empty-options A4 parity across ids/embeds/handoff/gemma4_resume/gemma4_from_kv + stop/spec opts\n");
}

/* ============================================================================
 * Test 4: Borrowed MKKV ownership transfer & deep-copy lifetime across
 *         normal completion, cancel, disconnect, reject, OOM, and shutdown
 * ============================================================================ */
typedef struct {
    atomic_int release_count;
} AtomicMkkvTracker;

static void tracked_mkkv_release(void *ctx, void *ref) {
    (void)ref;
    AtomicMkkvTracker *tr = (AtomicMkkvTracker *)ctx;
    if (tr) atomic_fetch_add_explicit(&tr->release_count, 1, memory_order_acq_rel);
}

static int syn_sched_barrier(void *ctx) {
    (void)ctx;
    return 0;
}

static void test_mkkv_ownership_and_lifecycle(void) {
    /* (a) Gemma-4 scheduler: borrowed MKKV success, cancel, shutdown, reject, OOM + Gemma-4 resume + embeds */
    TriPiEngine *g4 = syn_engine_create(TRIPI_FAMILY_GEMMA4, false);
    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch = 1;
    scfg.max_prefix_slots = 4;
    scfg.sse_high_water_bytes = 8;
    scfg.sse_hard_water_bytes = 16;
    scfg.sse_stall_deadline_ms = 200;

    TriPiScheduler *sched = tripi_scheduler_create(g4, &scfg);
    CHECK(sched != NULL, "create g4 sched");

    int32_t prompt[36];
    for (int i = 0; i < 36; i++) prompt[i] = 1 + (i % 50);
    uint8_t mkkv_blob[24];
    for (size_t i = 0; i < sizeof(mkkv_blob); i++) mkkv_blob[i] = (uint8_t)(0x40u + i);
    int fake_ref = 77;

    /* 4a: Successful borrowed MKKV submit with rich opts (caller mutates & destroys opts immediately!) */
    {
        AtomicMkkvTracker tr;
        atomic_init(&tr.release_count, 0);
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_stop(&opts, "ZZ") == 0, "stop ZZ");
        CHECK(tripi_req_opts_add_adapter(&opts, "g4_ad", 1.0f) == 0, "g4 ad");
        CHECK(tripi_req_opts_set_tenant_id(&opts, "g4_tenant") == 0, "g4 tenant");
        CHECK(tripi_req_opts_set_request_id(&opts, "g4_req_1") == 0, "g4 req");

        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids          = prompt;
        sub.n_prompt            = 12;
        sub.stream              = false;
        sub.opts                = &opts;
        tripi_gen_params_default(&sub.gp);
        sub.gp.max_new          = 8;
        sub.mkkv_v2_blob        = mkkv_blob;
        sub.mkkv_v2_len         = sizeof(mkkv_blob);
        sub.mkkv_pos_offset     = 0;
        sub.mkkv_v2_ref         = &fake_ref;
        sub.mkkv_v2_ref_ctx     = &tr;
        sub.mkkv_v2_ref_release = tracked_mkkv_release;

        TriPiSchedReq *r = tripi_scheduler_submit(sched, &sub);
        CHECK(r != NULL, "g4 mkkv submit");
        /* Immediately destroy caller's opts while scheduler executes */
        tripi_req_opts_destroy(&opts);

        int32_t *out_ids = NULL;
        int n_out = 0;
        CHECK(tripi_sched_req_wait_done(r, &out_ids, &n_out, NULL) == 0 && n_out > 0, "g4 mkkv done");
        CHECK(tripi_sched_req_was_mkkv_injected(r) && tripi_sched_req_mkkv_tokens(r) == 4, "mkkv injected");
        CHECK(atomic_load_explicit(&tr.release_count, memory_order_acquire) == 0,
              "ref stays alive while caller holds TriPiSchedReq");
        free(out_ids);
        tripi_sched_req_release(r);
        /* Synchronize with scheduler loop so inference thread has dropped its ref via req_finish() */
        CHECK(tripi_scheduler_run_exclusive(sched, syn_sched_barrier, NULL) == 0, "sched barrier 4a");
        CHECK(atomic_load_explicit(&tr.release_count, memory_order_acquire) == 1,
              "borrowed MKKV ref released exactly once on completion");

        /* 4a-preflight: Populate live Gemma-4 KV via a normal non-MKKV request, then verify:
         * - Preflight MKKV rejection (rc=-1) preserves live runner KV state (zero reset);
         * - Post-mutation failure (rc=-3) resets live runner KV state. */
        {
            TriPiSchedSubmit wsub;
            memset(&wsub, 0, sizeof(wsub));
            wsub.prompt_ids = prompt;
            wsub.n_prompt   = 12;
            tripi_gen_params_default(&wsub.gp);
            wsub.gp.max_new = 4;
            TriPiSchedReq *rw = tripi_scheduler_submit(sched, &wsub);
            CHECK(rw != NULL, "warmup submit");
            CHECK(tripi_sched_req_wait_done(rw, NULL, NULL, NULL) == 0, "warmup done");
            tripi_sched_req_release(rw);
            CHECK(tripi_scheduler_run_exclusive(sched, syn_sched_barrier, NULL) == 0, "sched barrier warmup");
        }
        uint64_t saved_state = g4->gemma4_runner->live.state;
        int32_t  saved_pos   = g4->gemma4_runner->live.n_pos;
        int      resets_pre  = g4->gemma4_runner->reset_calls;
        CHECK(saved_pos > 0, "live runner has populated KV state");

        g4->gemma4_runner->fail_next_inject    = true;
        g4->gemma4_runner->fail_next_inject_rc = -1;
        sub.opts                = NULL;
        sub.mkkv_v2_ref         = NULL;
        sub.mkkv_v2_ref_ctx     = NULL;
        sub.mkkv_v2_ref_release = NULL;
        TriPiSchedReq *r_pre = tripi_scheduler_submit(sched, &sub);
        CHECK(r_pre != NULL, "preflight reject submit");
        CHECK(tripi_sched_req_wait_done(r_pre, NULL, NULL, NULL) != 0, "preflight reject fails");
        tripi_sched_req_release(r_pre);
        CHECK(tripi_scheduler_run_exclusive(sched, syn_sched_barrier, NULL) == 0, "sched barrier preflight");
        CHECK(g4->gemma4_runner->live.state == saved_state &&
              g4->gemma4_runner->live.n_pos == saved_pos &&
              g4->gemma4_runner->reset_calls == resets_pre,
              "preflight MKKV rejection must NOT reset live Gemma-4 KV state");

        g4->gemma4_runner->fail_next_inject    = true;
        g4->gemma4_runner->fail_next_inject_rc = -3;
        TriPiSchedReq *r_post = tripi_scheduler_submit(sched, &sub);
        CHECK(r_post != NULL, "post-mutation fail submit");
        CHECK(tripi_sched_req_wait_done(r_post, NULL, NULL, NULL) != 0, "post-mutation fail fails");
        tripi_sched_req_release(r_post);
        CHECK(tripi_scheduler_run_exclusive(sched, syn_sched_barrier, NULL) == 0, "sched barrier post");
        CHECK(g4->gemma4_runner->reset_calls == resets_pre + 1 &&
              g4->gemma4_runner->live.n_pos == 0,
              "post-mutation MKKV failure (-3) must reset live Gemma-4 KV state");
        g4->gemma4_runner->fail_next_inject    = false;
        g4->gemma4_runner->fail_next_inject_rc = 0;
    }

    /* 4b: Rejected submit (invalid opts / conflicting tenant / OOM) MUST NOT release borrowed MKKV ref */
    {
        AtomicMkkvTracker tr;
        atomic_init(&tr.release_count, 0);
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_stop(&opts, "S1") == 0, "s1");
        CHECK(tripi_req_opts_add_logit_bias(&opts, 3, 1.0f) == 0, "lb");
        CHECK(tripi_req_opts_set_tenant_id(&opts, "tenant_x") == 0, "tx");

        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids          = prompt;
        sub.n_prompt            = 12;
        sub.stream              = true;
        sub.opts                = &opts;
        tripi_gen_params_default(&sub.gp);
        sub.gp.max_new          = 8;
        sub.mkkv_v2_blob        = mkkv_blob;
        sub.mkkv_v2_len         = sizeof(mkkv_blob);
        sub.mkkv_v2_ref         = &fake_ref;
        sub.mkkv_v2_ref_ctx     = &tr;
        sub.mkkv_v2_ref_release = tracked_mkkv_release;

        /* Conflicting tenant */
        snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "tenant_y");
        CHECK(tripi_scheduler_submit(sched, &sub) == NULL, "conflict rejected");
        CHECK(atomic_load(&tr.release_count) == 0, "conflict must not release MKKV");
        snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "tenant_x");

        /* Partial-allocation OOM sweep on rich submit with stop_strings + borrowed MKKV */
        for (int fail_at = 1; fail_at <= 12; fail_at++) {
            t_oom_after = fail_at - 1;
            TriPiSchedReq *ro = tripi_scheduler_submit(sched, &sub);
            if (ro != NULL) {
                /* Reached past total allocs for submit(): clean up normally and stop sweep */
                tripi_sched_req_cancel(ro, "cleanup");
                CHECK(tripi_sched_req_wait_done(ro, NULL, NULL, NULL) == 0, "cleanup wait");
                tripi_sched_req_release(ro);
                CHECK(tripi_scheduler_run_exclusive(sched, syn_sched_barrier, NULL) == 0, "sched barrier 4b");
                CHECK(atomic_load_explicit(&tr.release_count, memory_order_acquire) == 1,
                      "accepted request released once");
                atomic_store_explicit(&tr.release_count, 0, memory_order_release);
                break;
            }
            CHECK(atomic_load(&tr.release_count) == 0, "OOM %d must NOT release borrowed MKKV", fail_at);
        }
        t_oom_after = -1;
        tripi_req_opts_destroy(&opts);
    }

    /* 4c: Gemma-4 prefix resume_opts + embeds_handoff_opts + streaming disconnect cancel */
    {
        TriPiReqOptions opt_a, opt_b;
        tripi_req_opts_init_default(&opt_a);
        tripi_req_opts_init_default(&opt_b);
        CHECK(tripi_req_opts_set_renderer_digest(&opt_a, "g4_ren_A") == 0, "ren A");
        CHECK(tripi_req_opts_set_renderer_digest(&opt_b, "g4_ren_B") == 0, "ren B");

        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids     = prompt;
        sub.n_prompt       = 36;
        sub.pin_checkpoint = true;
        sub.opts           = &opt_a;
        tripi_gen_params_default(&sub.gp);
        sub.gp.max_new     = 6;

        /* First request saves pre-decode checkpoint at n_prompt-1 = 35 under opt_a */
        TriPiSchedReq *r1 = tripi_scheduler_submit(sched, &sub);
        CHECK(r1 != NULL, "g4 save submit");
        CHECK(tripi_sched_req_wait_done(r1, NULL, NULL, NULL) == 0, "g4 save done");
        tripi_sched_req_release(r1);

        /* Second request with SAME opt_a + different sampling opts hits Gemma-4 resume_opts */
        opt_a.min_p = 0.1f;
        TriPiSchedReq *r2 = tripi_scheduler_submit(sched, &sub);
        CHECK(r2 != NULL, "g4 resume submit");
        CHECK(tripi_sched_req_wait_done(r2, NULL, NULL, NULL) == 0, "g4 resume done");
        CHECK(tripi_sched_req_was_prefix_hit(r2), "g4 resume_opts hit with same renderer");
        tripi_sched_req_release(r2);

        /* Third request with DIFFERENT renderer_digest (opt_b) MUST MISS Gemma-4 checkpoint */
        sub.opts = &opt_b;
        TriPiSchedReq *r3 = tripi_scheduler_submit(sched, &sub);
        CHECK(r3 != NULL, "g4 miss submit");
        CHECK(tripi_sched_req_wait_done(r3, NULL, NULL, NULL) == 0, "g4 miss done");
        CHECK(!tripi_sched_req_was_prefix_hit(r3), "different renderer_digest must NOT hit g4 checkpoint");
        tripi_sched_req_release(r3);

        /* Multimodal embeds_handoff_opts + streaming backpressure disconnect cancel */
        float embeds[12 * SYN_H];
        for (int i = 0; i < 12 * SYN_H; i++) embeds[i] = 0.5f;
        sub.prompt_embeds = embeds;
        sub.n_prompt      = 12;
        sub.stream        = true;
        sub.gp.max_new    = 40; /* exceeds hard_water_bytes=16 without draining -> backpressure cancel */
        TriPiSchedReq *r4 = tripi_scheduler_submit(sched, &sub);
        CHECK(r4 != NULL, "g4 embeds submit");
        TriPiGenStats st4 = {0};
        CHECK(tripi_sched_req_wait_done(r4, NULL, NULL, &st4) == 0, "g4 embeds cancel done");
        TriPiSchedStats sst4;
        tripi_scheduler_stats(sched, &sst4);
        CHECK(tripi_sched_req_was_cancelled(r4) && sst4.sse_cancels >= 1u &&
              (strcmp(st4.finish_reason, "cancelled") == 0 ||
               strcmp(st4.finish_reason, "backpressure") == 0),
              "streaming disconnect/backpressure cancelled cleanly (reason=%s, sse_cancels=%llu)",
              st4.finish_reason, (unsigned long long)sst4.sse_cancels);
        tripi_sched_req_release(r4);

        tripi_req_opts_destroy(&opt_a);
        tripi_req_opts_destroy(&opt_b);
    }

    /* 4d: Shutdown while requests (with rich opts + borrowed MKKV) are queued/active */
    {
        ((SynBackend *)g4->ops_ctx)->step_delay_us = 2000;
        AtomicMkkvTracker tr1, tr2;
        atomic_init(&tr1.release_count, 0);
        atomic_init(&tr2.release_count, 0);
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_stop(&opts, "NEVER_MATCH") == 0, "stop");
        CHECK(tripi_req_opts_set_constraint(&opts, TRIPI_CONSTRAINT_REGEX, ".*", 2u, false) == 0, "rx");

        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids          = prompt;
        sub.n_prompt            = 12;
        sub.stream              = true;
        sub.opts                = &opts;
        tripi_gen_params_default(&sub.gp);
        sub.gp.max_new          = 64;
        sub.mkkv_v2_blob        = mkkv_blob;
        sub.mkkv_v2_len         = sizeof(mkkv_blob);
        sub.mkkv_v2_ref         = &fake_ref;
        sub.mkkv_v2_ref_ctx     = &tr1;
        sub.mkkv_v2_ref_release = tracked_mkkv_release;

        TriPiSchedReq *rq1 = tripi_scheduler_submit(sched, &sub);
        sub.mkkv_v2_ref_ctx = &tr2;
        TriPiSchedReq *rq2 = tripi_scheduler_submit(sched, &sub);
        CHECK(rq1 != NULL && rq2 != NULL, "submit shutdown pair");
        tripi_req_opts_destroy(&opts);

        tripi_scheduler_stop(sched);
        TriPiGenStats s1 = {0}, s2 = {0};
        (void)tripi_sched_req_wait_done(rq1, NULL, NULL, &s1);
        (void)tripi_sched_req_wait_done(rq2, NULL, NULL, &s2);
        tripi_sched_req_release(rq1);
        tripi_sched_req_release(rq2);
        CHECK(atomic_load(&tr1.release_count) == 1 && atomic_load(&tr2.release_count) == 1,
              "shutdown released each accepted MKKV ref exactly once (%d, %d)",
              atomic_load(&tr1.release_count), atomic_load(&tr2.release_count));

        /* Post-shutdown submit MUST fail and NOT release borrowed MKKV ref */
        AtomicMkkvTracker tr3;
        atomic_init(&tr3.release_count, 0);
        sub.opts = NULL;
        sub.mkkv_v2_ref_ctx = &tr3;
        CHECK(tripi_scheduler_submit(sched, &sub) == NULL, "post-shutdown submit rejected");
        CHECK(atomic_load(&tr3.release_count) == 0, "post-shutdown rejected submit kept caller MKKV");
    }

    tripi_scheduler_destroy(sched);
    syn_engine_destroy(g4);
    printf("ok (4) MKKV ownership transfer & deep-copy lifetime across complete/cancel/reject/OOM/disconnect/shutdown\n");
}

/* ============================================================================
 * Test 5: Interleaved concurrent disjoint-option requests match isolated execution
 * ============================================================================ */
typedef struct {
    TriPiScheduler   *sched;
    TriPiSchedReq    *pre_req;
    TriPiSchedSubmit  sub;
    TriPiReqOptions   opts;
    int32_t           prompt[32];
    int32_t          *got_ids;
    int               got_n;
    char              got_text[256];
    size_t            got_text_len;
    char              got_reason[32];
    bool              prefix_hit;
} WorkerJob;

static void job_drain_cb(int32_t tok, const char *data, size_t len, void *user) {
    (void)tok;
    WorkerJob *j = (WorkerJob *)user;
    if (j->got_text_len + len < sizeof(j->got_text)) {
        memcpy(j->got_text + j->got_text_len, data, len);
        j->got_text_len += len;
        j->got_text[j->got_text_len] = '\0';
    }
}

static void *run_job_thread(void *arg) {
    WorkerJob *j = (WorkerJob *)arg;
    TriPiSchedReq *r = j->pre_req ? j->pre_req : tripi_scheduler_submit(j->sched, &j->sub);
    CHECK(r != NULL, "worker submit");
    if (j->sub.stream) {
        int wfd = tripi_sched_req_wake_fd(r);
        for (;;) {
            int drc = tripi_sched_req_drain_chunks(r, job_drain_cb, j);
            if (drc < 0) break;
            if (drc == 0) {
                struct pollfd pfd = { wfd, POLLIN, 0 };
                (void)poll(&pfd, 1, 10);
                uint64_t tmp = 0;
                ssize_t rr = read(wfd, &tmp, sizeof(tmp));
                (void)rr;
            }
        }
    }
    TriPiGenStats st = {0};
    CHECK(tripi_sched_req_wait_done(r, &j->got_ids, &j->got_n, &st) == 0, "worker wait_done");
    snprintf(j->got_reason, sizeof(j->got_reason), "%s", st.finish_reason);
    j->prefix_hit = tripi_sched_req_was_prefix_hit(r);
    tripi_sched_req_release(r);
    return NULL;
}

static void init_disjoint_jobs(WorkerJob jobs[4], const char *stop_a, const char *stop_d) {
    memset(jobs, 0, 4u * sizeof(WorkerJob));
    for (int i = 0; i < 4; i++) {
        tripi_req_opts_init_default(&jobs[i].opts);
        tripi_gen_params_default(&jobs[i].sub.gp);
        for (int t = 0; t < 24; t++) {
            /* Shared 16-token prefix for jobs 0 & 1, distinct prompts for jobs 2 & 3 */
            if (i < 2 && t < 16) jobs[i].prompt[t] = 3 + t;
            else                 jobs[i].prompt[t] = 1 + ((t * (i + 3) + i * 7) % 55);
        }
        jobs[i].sub.prompt_ids = jobs[i].prompt;
        jobs[i].sub.n_prompt   = 24;
        jobs[i].sub.prefix_len = (i < 2) ? 16 : 0;
        jobs[i].sub.stream     = true;
        jobs[i].sub.opts       = &jobs[i].opts;
        jobs[i].sub.gp.max_new = 14;
    }

    /* Job 0: greedy + stop_a + adapter A + namespace A */
    jobs[0].sub.gp.temperature = 0.0f;
    jobs[0].sub.gp.seed        = 101ULL;
    CHECK(tripi_req_opts_add_adapter(&jobs[0].opts, "ad_A", 1.0f) == 0, "j0 ad");
    CHECK(tripi_req_opts_set_model_namespace(&jobs[0].opts, "ns_A") == 0, "j0 ns");
    if (stop_a) CHECK(tripi_req_opts_add_stop(&jobs[0].opts, stop_a) == 0, "j0 stop");

    /* Job 1: stochastic top_k=12 + adapter B + renderer B (different state key from Job 0!) */
    jobs[1].sub.gp.temperature = 0.85f;
    jobs[1].sub.gp.top_k       = 12;
    jobs[1].sub.gp.top_p       = 0.9f;
    jobs[1].sub.gp.seed        = 202ULL;
    CHECK(tripi_req_opts_add_adapter(&jobs[1].opts, "ad_B", 0.5f) == 0, "j1 ad");
    CHECK(tripi_req_opts_set_renderer_digest(&jobs[1].opts, "ren_B") == 0, "j1 ren");

    /* Job 2: stochastic full-vocab (top_k=0) + repeat_penalty=1.35 + namespace C */
    jobs[2].sub.gp.temperature    = 1.1f;
    jobs[2].sub.gp.top_k          = 0;
    jobs[2].sub.gp.top_p          = 0.95f;
    jobs[2].sub.gp.repeat_penalty = 1.35f;
    jobs[2].sub.gp.seed           = 303ULL;
    CHECK(tripi_req_opts_set_model_namespace(&jobs[2].opts, "ns_C") == 0, "j2 ns");

    /* Job 3: greedy + repeat_penalty=1.25 + spec_disable_all + stop_d */
    jobs[3].sub.gp.temperature    = 0.0f;
    jobs[3].sub.gp.repeat_penalty = 1.25f;
    jobs[3].sub.gp.use_pld        = true;
    jobs[3].sub.gp.pld_policy     = TRIPI_POLICY_ON;
    jobs[3].sub.gp.seed           = 404ULL;
    jobs[3].opts.spec_disable_all = TRIPI_OPT_TRI_ON;
    jobs[3].opts.state_option_flags = TRIPI_STATE_OPT_EXACT_KV;
    if (stop_d) CHECK(tripi_req_opts_add_stop(&jobs[3].opts, stop_d) == 0, "j3 stop");
}

static void free_jobs(WorkerJob jobs[4]) {
    for (int i = 0; i < 4; i++) {
        free(jobs[i].got_ids);
        tripi_req_opts_destroy(&jobs[i].opts);
    }
}

static void test_interleaved_disjoint_requests_parity(void) {
    /* First discover real 2-char substrings from unstopped Job 0 & Job 3 so stop_strings actually fire */
    char stop_a[3] = {0}, stop_d[3] = {0};
    {
        TriPiEngine *eng = syn_engine_create(TRIPI_FAMILY_MOE, false);
        TriPiSchedulerConfig scfg;
        tripi_scheduler_config_default(&scfg);
        scfg.max_batch = 1;
        scfg.force_batch_path = true;
        TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
        WorkerJob probe[4];
        init_disjoint_jobs(probe, NULL, NULL);
        probe[0].sched = sched;
        probe[3].sched = sched;
        run_job_thread(&probe[0]);
        run_job_thread(&probe[3]);
        CHECK(probe[0].got_text_len >= 6u && probe[3].got_text_len >= 8u, "probe text len");
        stop_a[0] = probe[0].got_text[4]; stop_a[1] = probe[0].got_text[5];
        stop_d[0] = probe[3].got_text[6]; stop_d[1] = probe[3].got_text[7];
        free_jobs(probe);
        tripi_scheduler_destroy(sched);
        syn_engine_destroy(eng);
    }

    /* Step 1: Isolated single-request baseline for all 4 disjoint jobs */
    WorkerJob iso[4];
    init_disjoint_jobs(iso, stop_a, stop_d);
    for (int i = 0; i < 4; i++) {
        TriPiEngine *eng = syn_engine_create(TRIPI_FAMILY_MOE, false);
        TriPiSchedulerConfig scfg;
        tripi_scheduler_config_default(&scfg);
        scfg.max_batch = 1;
        scfg.force_batch_path = true;
        TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
        iso[i].sched = sched;
        run_job_thread(&iso[i]);
        tripi_scheduler_destroy(sched);
        syn_engine_destroy(eng);
    }
    CHECK(strcmp(iso[0].got_reason, "stop") == 0 && iso[0].got_n == 6,
          "iso[0] stopped via opts->stop_strings (%d, %s)", iso[0].got_n, iso[0].got_reason);
    CHECK(strcmp(iso[3].got_reason, "stop") == 0 && iso[3].got_n == 8,
          "iso[3] stopped via opts->stop_strings (%d, %s)", iso[3].got_n, iso[3].got_reason);

    /* Step 2: Interleaved concurrent B=4 execution across 4 submitter threads */
    TriPiEngine *eng = syn_engine_create(TRIPI_FAMILY_MOE, false);
    ((SynBackend *)eng->ops_ctx)->step_delay_us = 2000;
    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 4;
    scfg.force_batch_path = true;
    scfg.coalesce_us      = 5000;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
    CHECK(sched != NULL, "create batch sched");

    WorkerJob conc[4];
    init_disjoint_jobs(conc, stop_a, stop_d);
    /* Submit the two adapter-compatible jobs (2 & 3) adjacent in FIFO order so
     * S7 head-of-line adapter isolation (ad_A / ad_B) cannot land between them
     * and prevent co-batching, while all 4 jobs still execute and drain
     * concurrently across 4 worker threads. */
    conc[2].sched   = sched;
    conc[3].sched   = sched;
    conc[2].pre_req = tripi_scheduler_submit(sched, &conc[2].sub);
    conc[3].pre_req = tripi_scheduler_submit(sched, &conc[3].sub);
    CHECK(conc[2].pre_req != NULL && conc[3].pre_req != NULL, "submit batch pair");
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        conc[i].sched = sched;
        CHECK(pthread_create(&th[i], NULL, run_job_thread, &conc[i]) == 0, "create worker %d", i);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(th[i], NULL) == 0, "join worker %d", i);
    }

    for (int i = 0; i < 4; i++) {
        CHECK(conc[i].got_n == iso[i].got_n,
              "job %d len mismatch: conc=%d vs iso=%d", i, conc[i].got_n, iso[i].got_n);
        CHECK(memcmp(conc[i].got_ids, iso[i].got_ids, (size_t)iso[i].got_n * sizeof(int32_t)) == 0,
              "job %d token sequence diverged under interleaved batching", i);
        CHECK(conc[i].got_text_len == iso[i].got_text_len &&
              memcmp(conc[i].got_text, iso[i].got_text, iso[i].got_text_len) == 0,
              "job %d streamed text diverged", i);
        CHECK(strcmp(conc[i].got_reason, iso[i].got_reason) == 0,
              "job %d finish_reason mismatch (%s vs %s)", i, conc[i].got_reason, iso[i].got_reason);
    }

    /* Verify prefix cache isolation: Job 1 shared 16 prefix tokens with Job 0,
     * but had different adapter/renderer/namespace -> MUST NOT hit Job 0's checkpoint! */
    CHECK(!conc[1].prefix_hit, "disjoint adapter/renderer must not hit Job 0 checkpoint");

    /* Now submit a follow-up sharing Job 0's prefix + state opts, with DIFFERENT sampling opts:
     * MUST HIT Job 0's checkpoint! */
    {
        TriPiReqOptions opt_hit;
        CHECK(tripi_req_opts_clone(&conc[0].opts, &opt_hit) == 0, "clone j0 opts");
        opt_hit.min_p = 0.25f;
        opt_hit.logprobs = true;
        opt_hit.top_logprobs = 4;
        CHECK(tripi_req_opts_set_request_id(&opt_hit, "followup_req") == 0, "req_id");

        TriPiSchedSubmit sub = conc[0].sub;
        sub.opts = &opt_hit;
        sub.gp.temperature = 0.9f;
        sub.gp.seed = 777ULL;
        sub.stream = false;
        TriPiSchedReq *rh = tripi_scheduler_submit(sched, &sub);
        CHECK(rh != NULL, "submit followup");
        CHECK(tripi_sched_req_wait_done(rh, NULL, NULL, NULL) == 0, "followup done");
        CHECK(tripi_sched_req_was_prefix_hit(rh) && tripi_sched_req_cached_tokens(rh) == 16,
              "same state opts + different sampling opts MUST hit prefix checkpoint");
        tripi_sched_req_release(rh);
        tripi_req_opts_destroy(&opt_hit);
    }

    TriPiSchedStats sst;
    tripi_scheduler_stats(sched, &sst);
    CHECK(sst.max_observed_batch >= 2, "expected true concurrent batching (max_b=%d)",
          sst.max_observed_batch);

    free_jobs(iso);
    free_jobs(conc);
    tripi_scheduler_destroy(sched);
    syn_engine_destroy(eng);
    printf("ok (5) interleaved concurrent B=4 disjoint-option requests match isolated execution (max_b=%d)\n",
           sst.max_observed_batch);
}

/* ============================================================================
 * Test 6: Single-stream -> continuous-batch live migration preserves TriPiReqOptions,
 *         RNG state, and stop matcher with bit-exact parity vs isolated execution
 * ============================================================================ */
static void test_single_to_batch_migration_with_opts(void) {
    TriPiEngine *eng = syn_engine_create(TRIPI_FAMILY_MOE, false);
    eng->info.has_gpu_head = true; /* Trigger single-stream path when idle with prefix_len < 16 */

    int32_t p1[12] = { 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35 };
    int32_t p2[12] = { 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36 };

    TriPiReqOptions opt1, opt2;
    tripi_req_opts_init_default(&opt1);
    tripi_req_opts_init_default(&opt2);
    CHECK(tripi_req_opts_add_adapter(&opt1, "mig_ad1", 1.0f) == 0, "mig ad1");
    CHECK(tripi_req_opts_set_model_namespace(&opt1, "mig_ns1") == 0, "mig ns1");
    CHECK(tripi_req_opts_add_stop(&opt1, "NEVER_STOP_MIG") == 0, "mig stop1");
    CHECK(tripi_req_opts_add_adapter(&opt2, "mig_ad2", 0.5f) == 0, "mig ad2");

    TriPiGenParams gp1, gp2;
    tripi_gen_params_default(&gp1);
    gp1.max_new        = 20;
    gp1.temperature    = 0.8f;
    gp1.top_k          = 16;
    gp1.top_p          = 0.9f;
    gp1.repeat_penalty = 1.2f;
    gp1.seed           = 8080ULL;

    tripi_gen_params_default(&gp2);
    gp2.max_new        = 10;
    gp2.temperature    = 0.0f;
    gp2.seed           = 9090ULL;

    /* Isolated baselines */
    int32_t *iso1 = NULL, *iso2 = NULL;
    int n_iso1 = 0, n_iso2 = 0;
    CHECK(tripi_engine_generate_ids_opts(eng, p1, 12, &gp1, &opt1, NULL, NULL, &iso1, &n_iso1, NULL) == 0,
          "mig iso1");
    CHECK(tripi_engine_generate_ids_opts(eng, p2, 12, &gp2, &opt2, NULL, NULL, &iso2, &n_iso2, NULL) == 0,
          "mig iso2");

    /* Run on scheduler where req1 starts single-stream, then req2 arrives mid-generation
     * triggering single_to_batch_migrations >= 1! */
    ((SynBackend *)eng->ops_ctx)->step_delay_us = 4000;
    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 4;
    scfg.force_batch_path = false;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
    CHECK(sched != NULL, "create mig sched");

    TriPiSchedSubmit sub1, sub2;
    memset(&sub1, 0, sizeof(sub1));
    sub1.prompt_ids = p1;
    sub1.n_prompt   = 12;
    sub1.stream     = true;
    sub1.gp         = gp1;
    sub1.opts       = &opt1;

    memset(&sub2, 0, sizeof(sub2));
    sub2.prompt_ids = p2;
    sub2.n_prompt   = 12;
    sub2.stream     = false;
    sub2.gp         = gp2;
    sub2.opts       = &opt2;

    TriPiSchedReq *r1 = tripi_scheduler_submit(sched, &sub1);
    CHECK(r1 != NULL, "submit mig r1");

    /* Deterministically wait for the first emitted token of r1 so it is guaranteed
     * to be executing in single-stream mode before submitting peer r2. */
    WorkerJob acc1;
    memset(&acc1, 0, sizeof(acc1));
    int wfd = tripi_sched_req_wake_fd(r1);
    for (;;) {
        int drc = tripi_sched_req_drain_chunks(r1, job_drain_cb, &acc1);
        CHECK(drc >= 0, "r1 finished before peer arrival");
        if (drc > 0) break;
        struct pollfd pfd = { wfd, POLLIN, 0 };
        (void)poll(&pfd, 1, 10);
        uint64_t tmp = 0;
        ssize_t rr = read(wfd, &tmp, sizeof(tmp));
        (void)rr;
    }

    TriPiSchedReq *r2 = tripi_scheduler_submit(sched, &sub2);
    CHECK(r2 != NULL, "submit mig r2");

    /* Drain remaining r1 streaming chunks so it never stalls on backpressure */
    for (;;) {
        int drc = tripi_sched_req_drain_chunks(r1, job_drain_cb, &acc1);
        if (drc < 0) break;
        if (drc == 0) {
            struct pollfd pfd = { wfd, POLLIN, 0 };
            (void)poll(&pfd, 1, 10);
            uint64_t tmp = 0;
            ssize_t rr = read(wfd, &tmp, sizeof(tmp));
            (void)rr;
        }
    }

    int32_t *got1 = NULL, *got2 = NULL;
    int n_got1 = 0, n_got2 = 0;
    CHECK(tripi_sched_req_wait_done(r1, &got1, &n_got1, NULL) == 0, "mig r1 done");
    CHECK(tripi_sched_req_wait_done(r2, &got2, &n_got2, NULL) == 0, "mig r2 done");

    /* Verify owned opts still intact after migration & completion */
    CHECK(tripi_req_opts_equal(tripi_sched_req_options(r1), &opt1), "r1 opts intact after migration");
    CHECK(tripi_req_opts_equal(tripi_sched_req_options(r2), &opt2), "r2 opts intact after migration");
    CHECK(n_got1 == n_iso1 && memcmp(got1, iso1, (size_t)n_iso1 * sizeof(int32_t)) == 0,
          "migrated stochastic r1 matched isolated execution bit-for-bit (%d vs %d)", n_got1, n_iso1);
    CHECK(n_got2 == n_iso2 && memcmp(got2, iso2, (size_t)n_iso2 * sizeof(int32_t)) == 0,
          "peer r2 matched isolated execution bit-for-bit (%d vs %d)", n_got2, n_iso2);

    TriPiSchedStats sst;
    tripi_scheduler_stats(sched, &sst);
    CHECK(sst.single_to_batch_migrations >= 1u,
          "expected single_to_batch_migrations >= 1 (got %llu)",
          (unsigned long long)sst.single_to_batch_migrations);

    free(got1); free(got2); free(iso1); free(iso2);
    tripi_sched_req_release(r1);
    tripi_sched_req_release(r2);
    tripi_req_opts_destroy(&opt1);
    tripi_req_opts_destroy(&opt2);
    tripi_scheduler_destroy(sched);
    syn_engine_destroy(eng);
    printf("ok (6) single-stream -> batch live migration preserves TriPiReqOptions & RNG parity (migrations=%llu)\n",
           (unsigned long long)sst.single_to_batch_migrations);
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    test_req_opts_core_validation_and_abi();
    test_v2_keys_and_disk_invalidation();
    test_empty_opts_a4_parity_and_generate_routes();
    test_mkkv_ownership_and_lifecycle();
    test_interleaved_disjoint_requests_parity();
    test_single_to_batch_migration_with_opts();
    printf("test_req_opts_unit: ALL PASS (6 suites)\n");
    return 0;
}
