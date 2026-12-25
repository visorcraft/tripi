/*
 * test_head_select_unit.c - Host ASan+UBSan+LSan + TSan verification suite for E3:
 *   1. Authoritative family-by-phase capability matrix across all TriPi families
 *      (Dense, MoE, Qwen4, GptOss, Gemma-4, FLUNG, PixelLM, Nemotron-H, LFM3, LoopRes, Zaya, Dynamic)
 *   2. Reference transform proof: outsider token OUTSIDE original top-k wins after
 *      logit_bias, strict token mask, or presence/frequency penalty at BOTH temp == 0 and temp > 0,
 *      proving fast argmax / fast top-k were bypassed for full logits
 *   3. First and subsequent token parity for single-stream, mixed prefill+decode continuous batch,
 *      and Gemma-4 resumed / MKKV from_kv paths against independent full-row reference
 *   4. Forced logits failure under BOTH AUTO and forced ON speculation settings: real engine error
 *      before appending or emitting any token, zero stale output, zero invalid cache reuse
 *   5. Gemma-4 cached logits row identity (slot_id, pos, seq_gen) validation & invalidation
 *      across slot change, rollback, reset, and position drift -- NEVER reading unwritten h_buf
 *   6. Capability-first speculation gate blocking every incompatible mode (all 11 routes)
 *      even when forced ON, with exact bypass reason counters and fallback cost stats
 *   7. PixelLM native 257-way logits parity & RFC-3629 UTF-8 byte/EOS=256 stop preservation;
 *      FLUNG unsupported-transform pre-inference rejection naming both family and parameter
 *   8. TSan multi-threaded concurrency stress on shared per-engine head-select state & scheduler
 */
#define _GNU_SOURCE

#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_head_select.h"
#include "tripi_placement.h"
#include "tripi_req_opts.h"
#include "tripi_scheduler.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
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
 * Deterministic Synthetic Multi-Family Backend Driving REAL:
 *   tripi_head_select.c + tripi_engine_c.c + tripi_generate.c + tripi_scheduler.c
 * ============================================================================ */

enum {
    E3_VOCAB   = 64,
    E3_H       = 16,
    E3_SLOTS   = 16,
    E3_OUTSIDER = 55, /* Deliberately placed way outside top-4 in synthetic logits! */
};

typedef struct {
    uint64_t state;
    int32_t  n_pos;
} E3Slot;

struct TriPiGemma4Runner {
    E3Slot   live;
    E3Slot   slots[E3_SLOTS];
    int32_t  active_slot;
    int32_t  phys_offset;
    int32_t  rebase_count;
    bool     has_fused_topk;
    int      prefill_calls;
    int      prefill_logits_calls;
    int      prefill_topk_calls;
    int      step_calls;
    int      step_logits_calls;
    int      step_topk_calls;
    int      logits_row_calls;
    int      logits_row_on_eng_hbuf_calls;
    int      batch_topk_calls;
    int      verify_calls;
    int      verify_pen_calls;
    int      fail_prefill_once;
    int      fail_step_after;  /* >=0: succeed N steps, then fail */
    int      last_error;
    const float *forbidden_eng_h_buf;
};

struct TriPiPixelModel {
    int32_t max_bytes;
    int     fail_logits_after; /* <0 = off, >=0 = succeed N then fail */
    int     logits_calls;
    int     generate_calls;
    int     step_batch_calls;
};

struct TriPiPixelState {
    uint8_t  raw[TRIPI_PIXEL_DEFAULT_MAX_BYTES];
    int32_t  raw_len;
    int32_t  utf8_state;
    uint64_t rng_state;
    uint64_t hash_state;
};

struct TriPiFlung {
    int generate_calls;
};

struct TriPiDrafter {
    int step_calls;
};

struct TriPiZayaHeads {
    int draft_calls;
};

typedef struct {
    E3Slot   live;
    E3Slot   slots[E3_SLOTS];
    E3Slot   snap_live;
    E3Slot   snap_slots[E3_SLOTS];
    int      moe_logits_calls;
    int      moe_step_calls;
    int      moe_body_step_calls;
    int      moe_verify_calls;
    int      moe_batch_calls;
    int      fail_logits_after; /* <0 = off, 0 = fail immediately, N = succeed N then fail */
    int      last_error;
    bool     use_outsider_profile; /* Rank tokens {1,2,3,4} strictly at top, E3_OUTSIDER near bottom */
    int      step_delay_us;
} E3MoeState;

static E3MoeState *g_moe = NULL;
static _Atomic int g_fail_v4_logits_countdown = -1;

static uint64_t e3_mix(uint64_t st, int32_t tok, int32_t pos) {
    uint64_t x = st ^ ((uint64_t)(uint32_t)(tok + 1) * 0x9e3779b97f4a7c15ULL)
                    ^ ((uint64_t)(uint32_t)(pos + 17) * 0xbf58476d1ce4e5b9ULL);
    x = (x ^ (x >> 30)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 27);
}

static void e3_encode_h(uint64_t st, float h[E3_H]) {
    for (int i = 0; i < E3_H; i++) {
        h[i] = (float)((st >> (i * 4)) & 0xFULL);
    }
}

static uint64_t e3_decode_h(const float *h) {
    uint64_t st = 0ULL;
    for (int i = 0; i < E3_H; i++) {
        uint64_t nib = (uint64_t)((int)h[i] & 0xF);
        st |= (nib << (i * 4));
    }
    return st;
}

static void e3_logits_from_state(uint64_t st, bool outsider_profile, float out[E3_VOCAB]) {
    out[0] = -12.0f; /* EOS suppressed unless explicitly biased */
    for (int v = 1; v < E3_VOCAB; v++) {
        uint64_t h = e3_mix(st ^ 0xA5A55A5A12345678ULL, v, 0);
        double u = (double)(h & 0xFFFFFFULL) / (double)0x1000000ULL;
        out[v] = (float)(-1.5 + 3.0 * u); /* [-1.5, +1.5] */
    }
    if (outsider_profile) {
        /* Guarantee tokens {1, 2, 3, 4} strictly dominate the top-4, while E3_OUTSIDER (55)
         * sits far outside top-4 at -2.0f (so any fast top-4 pruning would discard it!). */
        out[1] = 4.20f;
        out[2] = 3.90f;
        out[3] = 3.60f;
        out[4] = 3.30f;
        out[E3_OUTSIDER] = -2.00f;
    }
}

static int32_t e3_argmax_logits(const float *logits, int V) {
    int32_t best = 0;
    float bval = logits[0];
    for (int i = 1; i < V; i++) {
        if (logits[i] > bval) { bval = logits[i]; best = i; }
    }
    return best;
}

/* ---- Exact RFC-3629 UTF-8 8-state FSM (mirrors tripi_pixel.c) ---- */
static int e3_px_utf8_next(int state, int c) {
    if (state < 0 || state >= 8 || c < 0 || c >= 257) return -1;
    if (state == 0) {
        if (c < 0x80 || c == TRIPI_PIXEL_EOS_ID) return 0;
        if (c >= 0xC2 && c < 0xE0) return 1;
        if (c == 0xE0) return 4;
        if ((c >= 0xE1 && c < 0xED) || (c >= 0xEE && c < 0xF0)) return 2;
        if (c == 0xED) return 5;
        if (c == 0xF0) return 6;
        if (c >= 0xF1 && c < 0xF4) return 3;
        if (c == 0xF4) return 7;
        return -1;
    }
    if (state == 1) return (c >= 0x80 && c < 0xC0) ? 0 : -1;
    if (state == 2) return (c >= 0x80 && c < 0xC0) ? 1 : -1;
    if (state == 3) return (c >= 0x80 && c < 0xC0) ? 2 : -1;
    if (state == 4) return (c >= 0xA0 && c < 0xC0) ? 1 : -1;
    if (state == 5) return (c >= 0x80 && c < 0xA0) ? 1 : -1;
    if (state == 6) return (c >= 0x90 && c < 0xC0) ? 2 : -1;
    if (state == 7) return (c >= 0x80 && c < 0x90) ? 2 : -1;
    return -1;
}

static void e3_px_raw_logits(const TriPiPixelState *st, float out[257]) {
    uint64_t s = st->hash_state ^ ((uint64_t)(uint32_t)(st->raw_len + 1) * 0x517cc1b727220a95ULL);
    for (int c = 0; c < 257; c++) {
        uint64_t h = e3_mix(s, c, st->raw_len);
        double u = (double)(h & 0xFFFFFFULL) / (double)0x1000000ULL;
        out[c] = (float)(-2.0 + 3.0 * u);
    }
    /* Make ASCII 'A','B','C','D' dominate in state 0, and 'Z' (0x5A) a clear outsider;
     * make continuation bytes 0x97, 0xA5 dominate in continuation states. */
    out['A'] = 4.0f;
    out['B'] = 3.7f;
    out['C'] = 3.4f;
    out['D'] = 3.1f;
    out['Z'] = -1.8f;
    out[0x97] = 4.5f;
    out[0xA5] = 4.2f;
    out[TRIPI_PIXEL_EOS_ID] = -1.0f;
}

/* ---- Deterministic tokenizer stubs (supports both 64-vocab and 257-byte PixelLM) ---- */
static char e3_tok_char(int32_t tid) {
    static const char k_alpha[64] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_";
    if (tid <= 0 || tid >= E3_VOCAB) return '?';
    return k_alpha[tid - 1];
}

struct TriPiTokenizer {
    bool is_byte_identity;
    int32_t eos_id;
};

void tripi_sdec_init(TriPiStreamDecoder *d, const TriPiTokenizer *tok, bool skip_special) {
    if (!d) return;
    memset(d, 0, sizeof(*d));
    d->tok = tok;
    d->skip_special = skip_special;
}

size_t tripi_sdec_push(TriPiStreamDecoder *d, int32_t token_id, char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap < 2u) return 0u;
    if (d && d->tok && d->tok->is_byte_identity) {
        if (token_id < 0 || token_id > 255) return 0u;
        out_buf[0] = (char)(uint8_t)token_id;
        out_buf[1] = '\0';
        return 1u;
    }
    if (token_id <= 0 || token_id >= E3_VOCAB) return 0u;
    out_buf[0] = e3_tok_char(token_id);
    out_buf[1] = '\0';
    return 1u;
}

size_t tripi_sdec_finish(TriPiStreamDecoder *d, char *out_buf, size_t out_cap) {
    (void)d; (void)out_buf; (void)out_cap;
    return 0u;
}

bool tripi_tok_is_eos(const TriPiTokenizer *tok, int32_t id) {
    if (tok) return id == tok->eos_id;
    return id == 0;
}
int32_t tripi_tok_eos_id(const TriPiTokenizer *tok) { return tok ? tok->eos_id : 0; }
int32_t tripi_tok_eot_id(const TriPiTokenizer *tok) { return tok ? tok->eos_id : 0; }
int32_t tripi_tok_mask_id(const TriPiTokenizer *tok) { (void)tok; return 4; }
void    tripi_tok_free(TriPiTokenizer *tok) { free(tok); }
const char *tripi_tok_default_template(const TriPiTokenizer *tok) { (void)tok; return "chatml"; }
TriPiTokenizer *tripi_tok_create_byte_identity(const char *arch, int32_t eos_id) {
    (void)arch;
    TriPiTokenizer *t = (TriPiTokenizer *)calloc(1, sizeof(*t));
    if (t) { t->is_byte_identity = true; t->eos_id = eos_id; }
    return t;
}
int  tripi_v4_dense_set_lora(TriPiV4Dense *d, const TriPiLoraSpec *s) { (void)d;(void)s; return 0; }
int  tripi_v4_dense_set_lora_scale(TriPiV4Dense *d, float s) { (void)d;(void)s; return 0; }
int  tripi_v4_moe_set_lora(TriPiV4Moe *m, const TriPiLoraSpec *s) { (void)m;(void)s; return 0; }
int  tripi_v4_moe_set_lora_scale(TriPiV4Moe *m, float s) { (void)m;(void)s; return 0; }
void tripi_v4_moe_set_aux_layers(TriPiV4Moe *m, const int32_t *l, int n) { (void)m;(void)l;(void)n; }
int  tripi_v4_moe_set_solospec_lora(TriPiV4Moe *m, int nl, int rk, int wk, float sc, int fm, const uint8_t *const *a, const uint8_t *const *b) { (void)m;(void)nl;(void)rk;(void)wk;(void)sc;(void)fm;(void)a;(void)b; return 0; }
int  tripi_v4_q4_set_lora(TriPiV4Q4 *q, const TriPiLoraSpec *s) { (void)q;(void)s; return 0; }
int  tripi_v4_q4_set_lora_scale(TriPiV4Q4 *q, float s) { (void)q;(void)s; return 0; }
void tripi_v4_q4_set_aux_layers(TriPiV4Q4 *q, const int32_t *l, int n) { (void)q;(void)l;(void)n; }
int  tripi_v4_gptoss_set_lora(TriPiV4GptOss *go, const TriPiLoraSpec *s) { (void)go;(void)s; return 0; }
int  tripi_v4_gptoss_set_lora_scale(TriPiV4GptOss *go, float s) { (void)go;(void)s; return 0; }
TriPiTokenizer *tripi_tok_from_gguf(const TriPiGguf *g) { (void)g; return NULL; }
int32_t tripi_tok_vocab_size(const TriPiTokenizer *t) { return t ? (t->is_byte_identity ? TRIPI_PIXEL_VOCAB_SIZE : E3_VOCAB) : 0; }
TriPiTokMode tripi_tok_mode(const TriPiTokenizer *t) { return (t && t->is_byte_identity) ? TRIPI_TOK_MODE_BYTES : TRIPI_TOK_MODE_BPE; }
int32_t tripi_tok_bos_id(const TriPiTokenizer *t) { (void)t; return -1; }
int32_t tripi_tok_pad_id(const TriPiTokenizer *t) { (void)t; return -1; }
const char *tripi_tok_piece(const TriPiTokenizer *t, int32_t id, uint32_t *ol) {
    (void)t; (void)id; if (ol) *ol = 0; return "";
}
int tripi_tool_close_count(char carry[16], size_t *carry_len, const char *piece, size_t plen) {
    (void)carry; (void)carry_len; (void)piece; (void)plen;
    return 0;
}

/* ---- v4 MoE backend stubs wired into real tripi_engine_c.c ---- */
uint32_t tripi_v4_abi_version(void) { return TRIPI_V4_ABI_VERSION; }
int  tripi_runtime_create(const TriPiRuntimeConfig *cfg, TriPiRuntime **out) { (void)cfg; if (out) *out = NULL; return 0; }
void tripi_runtime_destroy(TriPiRuntime *rt) { (void)rt; }
int  tripi_runtime_get_spawned_threads(const TriPiRuntime *rt) { (void)rt; return 1; }
int  tripi_runtime_get_active_threads(const TriPiRuntime *rt) { (void)rt; return 1; }
int  tripi_runtime_set_active_threads(TriPiRuntime *rt, int n) { (void)rt; return n; }
void tripi_runtime_pin_caller(TriPiRuntime *rt) { (void)rt; }
void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) { (void)rt; }
void tripi_v4_dense_destroy(TriPiV4Dense *d) { (void)d; }
void tripi_v4_dense_reset_kv(TriPiV4Dense *d) { (void)d; }
int32_t tripi_v4_dense_prefill(TriPiV4Dense *d, const int32_t *ids, int n, int pos0, float *out_h, int do_head) {
    (void)d; (void)ids; (void)n; (void)pos0; (void)out_h; (void)do_head; return 1;
}
int32_t tripi_v4_dense_prefill_embeds(TriPiV4Dense *d, const int32_t *ids, const float *em, int n, int pos0, float *out_h, int do_head) {
    (void)d; (void)ids; (void)em; (void)n; (void)pos0; (void)out_h; (void)do_head; return 1;
}
int32_t tripi_v4_dense_step(TriPiV4Dense *d, int32_t tok, int pos, float *out_h, int r0, int r1, float *out_val) {
    (void)d; (void)tok; (void)pos; (void)out_h; (void)r0; (void)r1; (void)out_val; return 1;
}
void tripi_v4_dense_logits(TriPiV4Dense *d, const float *h, float *out) { (void)d; (void)h; memset(out, 0, E3_VOCAB * sizeof(float)); }

void tripi_v4_moe_destroy(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_mtp_free(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_reset_kv(TriPiV4Moe *m) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms) return;
    ms->live.state = 0x1122334455667788ULL;
    ms->live.n_pos = 0;
}
void tripi_v4_moe_mtp_reset_kv(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_clear_error(TriPiV4Moe *m) { E3MoeState *ms = m ? (E3MoeState *)m : g_moe; if (ms) ms->last_error = 0; }
int  tripi_v4_moe_get_last_error(const TriPiV4Moe *m) { const E3MoeState *ms = m ? (const E3MoeState *)m : g_moe; return ms ? ms->last_error : 0; }

int32_t tripi_v4_moe_prefill(TriPiV4Moe *m, const int32_t *ids, int n, int pos0, float *out_h, int do_head) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms || !ids || n <= 0) return -1;
    if (pos0 == 0) { ms->live.state = 0x1122334455667788ULL; ms->live.n_pos = 0; }
    for (int i = 0; i < n; i++) {
        ms->live.state = e3_mix(ms->live.state, ids[i], pos0 + i);
        ms->live.n_pos = pos0 + i + 1;
    }
    if (out_h) e3_encode_h(ms->live.state, out_h);
    if (!do_head) return -1;
    float lg[E3_VOCAB];
    e3_logits_from_state(ms->live.state, ms->use_outsider_profile, lg);
    return e3_argmax_logits(lg, E3_VOCAB);
}
int32_t tripi_v4_moe_prefill_embeds(TriPiV4Moe *m, const int32_t *ids, const float *em, int n, int pos0, float *out_h, int do_head) {
    (void)em;
    return tripi_v4_moe_prefill(m, ids, n, pos0, out_h, do_head);
}
int tripi_v4_moe_prefill_all_h(TriPiV4Moe *m, const int32_t *ids, int n, int pos0, float *out_all_h) {
    (void)m; (void)ids; (void)n; (void)pos0; (void)out_all_h; return 0;
}
void tripi_v4_moe_body_step(TriPiV4Moe *m, int32_t tok, int pos, float *x_raw, float *out_h) {
    (void)x_raw;
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms) return;
    if (ms->step_delay_us > 0) usleep((useconds_t)ms->step_delay_us);
    ms->moe_body_step_calls++;
    ms->live.state = e3_mix(ms->live.state, tok, pos);
    ms->live.n_pos = pos + 1;
    if (out_h) e3_encode_h(ms->live.state, out_h);
}
int32_t tripi_v4_moe_step(TriPiV4Moe *m, int32_t tok, int pos, float *out_h, int r0, int r1, float *out_val) {
    (void)r0; (void)r1; (void)out_val;
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms) return -1;
    ms->moe_step_calls++;
    tripi_v4_moe_body_step(m, tok, pos, NULL, out_h);
    float lg[E3_VOCAB];
    e3_logits_from_state(ms->live.state, ms->use_outsider_profile, lg);
    return e3_argmax_logits(lg, E3_VOCAB);
}
void tripi_v4_moe_logits(TriPiV4Moe *m, const float *h, float *out_logits) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms || !h || !out_logits) return;
    ms->moe_logits_calls++;
    int cd = atomic_load_explicit(&g_fail_v4_logits_countdown, memory_order_acquire);
    if (cd == 0) {
        ms->last_error = TRIPI_OPS_ERR_BACKEND;
        return;
    }
    if (cd > 0) {
        atomic_store_explicit(&g_fail_v4_logits_countdown, cd - 1, memory_order_release);
    }
    e3_logits_from_state(e3_decode_h(h), ms->use_outsider_profile, out_logits);
}
int tripi_v4_moe_slot_save(TriPiV4Moe *m, int slot_id, int n_pos) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms || slot_id < 0 || slot_id >= E3_SLOTS) return -1;
    ms->slots[slot_id] = ms->live;
    ms->slots[slot_id].n_pos = n_pos;
    return 0;
}
int tripi_v4_moe_slot_reset(TriPiV4Moe *m, int slot_id) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms || slot_id < 0 || slot_id >= E3_SLOTS) return -1;
    ms->slots[slot_id].state = 0x1122334455667788ULL;
    ms->slots[slot_id].n_pos = 0;
    return 0;
}
int tripi_v4_moe_slot_copy(TriPiV4Moe *m, int dst, int src) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms || dst < 0 || dst >= E3_SLOTS || src < 0 || src >= E3_SLOTS) return -1;
    ms->slots[dst] = ms->slots[src];
    return 0;
}
void tripi_v4_moe_slot_free_all(TriPiV4Moe *m) { (void)m; }
int  tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *sids) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms) return -1;
    for (int i = 0; i < B; i++) ms->snap_slots[sids[i]] = ms->slots[sids[i]];
    return 0;
}
int  tripi_v4_moe_batch_commit(TriPiV4Moe *m, int B, const int32_t *sids, const int32_t *p, const int32_t *na, const int32_t *mv) {
    (void)m; (void)B; (void)sids; (void)p; (void)na; (void)mv; return 0;
}
int  tripi_v4_moe_batch_forward(TriPiV4Moe *m, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
                                const int32_t *flat_ids, int is_verify,
                                int32_t *out_argmax, float *out_h_final) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms || B <= 0) return -1;
    ms->moe_batch_calls++;
    if (is_verify) ms->moe_verify_calls++;
    if (ms->step_delay_us > 0) usleep((useconds_t)ms->step_delay_us);
    int off = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= E3_SLOTS) return -1;
        E3Slot *sl = &ms->slots[sid];
        int len = lens[b];
        for (int j = 0; j < len; j++) {
            sl->state = e3_mix(sl->state, flat_ids[off + j], pos0s[b] + j);
            sl->n_pos = pos0s[b] + j + 1;
            if (is_verify && out_argmax) {
                float lg[E3_VOCAB];
                e3_logits_from_state(sl->state, ms->use_outsider_profile, lg);
                out_argmax[off + j] = e3_argmax_logits(lg, E3_VOCAB);
            }
        }
        if (!is_verify) {
            if (out_h_final) e3_encode_h(sl->state, out_h_final + (size_t)b * E3_H);
            if (out_argmax) {
                float lg[E3_VOCAB];
                e3_logits_from_state(sl->state, ms->use_outsider_profile, lg);
                out_argmax[b] = e3_argmax_logits(lg, E3_VOCAB);
            }
        }
        off += len;
    }
    return 0;
}
void tripi_v4_moe_head_batch_argmax(TriPiV4Moe *m, const float *h_rows, int M_tok, int32_t *out_ids) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    for (int i = 0; i < M_tok; i++) {
        float lg[E3_VOCAB];
        e3_logits_from_state(e3_decode_h(h_rows + (size_t)i * E3_H),
                             ms ? ms->use_outsider_profile : false, lg);
        out_ids[i] = e3_argmax_logits(lg, E3_VOCAB);
    }
}
void tripi_v4_moe_snapshot_state(TriPiV4Moe *m) { E3MoeState *ms = m ? (E3MoeState *)m : g_moe; if (ms) ms->snap_live = ms->live; }
void tripi_v4_moe_restore_state(TriPiV4Moe *m)  { E3MoeState *ms = m ? (E3MoeState *)m : g_moe; if (ms) ms->live = ms->snap_live; }
void tripi_v4_moe_set_next_verify_keep_rows(TriPiV4Moe *m, int k) { (void)m; (void)k; }
void tripi_v4_moe_verify_batch(TriPiV4Moe *m, const int32_t *toks, int m_ver, int pos, int32_t *out_ids, float *out_h) {
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms) return;
    ms->moe_verify_calls++;
    E3Slot st = ms->live;
    for (int i = 0; i < m_ver; i++) {
        st.state = e3_mix(st.state, toks[i], pos + i);
        st.n_pos = pos + i + 1;
        if (out_h) e3_encode_h(st.state, out_h + (size_t)i * E3_H);
        if (out_ids) {
            float lg[E3_VOCAB];
            e3_logits_from_state(st.state, ms->use_outsider_profile, lg);
            out_ids[i] = e3_argmax_logits(lg, E3_VOCAB);
        }
    }
    ms->live = st;
}
void tripi_v4_moe_commit_spec_state(TriPiV4Moe *m, const int32_t *toks, int pos, int a_commit, int m_ver) {
    (void)m_ver;
    E3MoeState *ms = m ? (E3MoeState *)m : g_moe;
    if (!ms) return;
    E3Slot st = ms->snap_live;
    for (int i = 0; i < a_commit; i++) {
        st.state = e3_mix(st.state, toks[i], pos + i);
        st.n_pos = pos + i + 1;
    }
    ms->live = st;
}
void tripi_v4_moe_head_slice(TriPiV4Moe *m, const float *h, int r0, int r1, float *ov, int32_t *oi) {
    (void)m; (void)h; (void)r0; (void)r1; if (ov) *ov = 0.0f; if (oi) *oi = 1;
}
void tripi_v4_moe_head_batch_slice(TriPiV4Moe *m, const float *h, int mt, int r0, int r1, float *ov, int32_t *oi) {
    (void)m; (void)h; (void)r0; (void)r1;
    for (int i = 0; i < mt; i++) { if (ov) ov[i] = 0.0f; if (oi) oi[i] = 1; }
}
void tripi_v4_moe_prep_head_rows(TriPiV4Moe *m, const float *h, int mt, float *o) { (void)m; (void)h; (void)mt; (void)o; }
void tripi_v4_moe_get_last_x(TriPiV4Moe *m, int c, float *x, float *h) { (void)m; (void)c; (void)x; (void)h; }
void tripi_v4_moe_get_all_h_norm(TriPiV4Moe *m, int n, float *o) { (void)m; (void)n; (void)o; }
int  tripi_v4_moe_get_aux(const TriPiV4Moe *m, float *o, int n) { (void)m; (void)o; (void)n; return 0; }
void tripi_v4_moe_get_loopres_info(const TriPiV4Moe *m, TriPiV4LoopResInfo *o) { (void)m; if (o) memset(o, 0, sizeof(*o)); }
void tripi_v4_moe_get_prof(const TriPiV4Moe *m, TriPiV4MoeProf *o) { (void)m; if (o) memset(o, 0, sizeof(*o)); }
void tripi_v4_moe_mtp_append_kv(TriPiV4Moe *m, const int32_t *t, const float *h, int n, int p) { (void)m; (void)t; (void)h; (void)n; (void)p; }
int32_t tripi_v4_moe_mtp_step(TriPiV4Moe *m, const int32_t *t, const float *h, int n, int p, int dh, float *oh) {
    (void)m; (void)t; (void)h; (void)n; (void)p; (void)dh; (void)oh; return 1;
}
void tripi_v4_moe_embed_batch(TriPiV4Moe *m, const int32_t *i, int n) { (void)m; (void)i; (void)n; }
void tripi_v4_moe_embed_override(TriPiV4Moe *m, const float *e, int n) { (void)m; (void)e; (void)n; }
int  tripi_v4_moe_cpu_layer_prep_npu_ex(TriPiV4Moe *m, int l, int c, int p, int se, int er, int sm, int sg, int sd, int zr,
                                        int fl, const int32_t *sl, int nl, float *vh, int32_t *vt, int32_t *vsg,
                                        int32_t *vsd, int32_t *ve, float *vw, int32_t *ti, float *tw,
                                        TriPiV4NpuPrepTelemetry *tel) {
    (void)m;(void)l;(void)c;(void)p;(void)se;(void)er;(void)sm;(void)sg;(void)sd;(void)zr;(void)fl;(void)sl;(void)nl;
    (void)vh;(void)vt;(void)vsg;(void)vsd;(void)ve;(void)vw;(void)ti;(void)tw;(void)tel; return 0;
}
void tripi_v4_moe_run_cpu_exps_cur(TriPiV4Moe *m, int l, int c, const int32_t *ti, const float *tw, int lo, int hi) {
    (void)m;(void)l;(void)c;(void)ti;(void)tw;(void)lo;(void)hi;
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

/* ---- Gemma-4 backend stubs wired into real tripi_engine_c.c & tripi_generate.c ---- */
static void g4_extract_topk_local(const float *lg, int V, TriPiG4Topk *tk) {
    float adj[E3_VOCAB];
    memcpy(adj, lg, (size_t)V * sizeof(float));
    if (tk->repeat_penalty > 1.0001f && tk->recent_ids && tk->n_recent > 0) {
        bool seen[E3_VOCAB] = { false };
        int look = (tk->n_recent > 64) ? 64 : tk->n_recent;
        for (int i = tk->n_recent - look; i < tk->n_recent; i++) {
            int32_t id = tk->recent_ids[i];
            if (id >= 0 && id < V) seen[id] = true;
        }
        for (int v = 0; v < V; v++) {
            if (seen[v]) adj[v] = (adj[v] > 0.0f) ? (adj[v] / tk->repeat_penalty) : (adj[v] * tk->repeat_penalty);
        }
    }
    int k_want = (tk->top_k < V) ? tk->top_k : V;
    bool used[E3_VOCAB] = { false };
    for (int k = 0; k < k_want; k++) {
        int best = -1;
        float bv = -1e38f;
        for (int v = 0; v < V; v++) {
            if (used[v]) continue;
            if (best < 0 || adj[v] > bv || (adj[v] == bv && v < best)) { best = v; bv = adj[v]; }
        }
        used[best] = true;
        tk->out_ids[k] = best;
        tk->out_vals[k] = bv;
    }
    tk->n_out = k_want;
}

TriPiGemma4Runner *tripi_gemma4_open(const char *d, const TriPiGguf *g, const char *s, bool a, char *e, size_t c) {
    (void)d;(void)g;(void)s;(void)a;(void)e;(void)c; return NULL;
}
void tripi_gemma4_close(TriPiGemma4Runner *r) { free(r); }
void tripi_gemma4_set_spec_prefill_profile(TriPiGemma4Runner *r, struct TriPiSpecPrefillProfile *p) { (void)r; (void)p; }
void tripi_gemma4_info(const TriPiGemma4Runner *r, TriPiGemma4Info *o) { (void)r; if (o) memset(o, 0, sizeof(*o)); }
void tripi_gemma4_stats(const TriPiGemma4Runner *r, TriPiGemma4Stats *o) { (void)r; if (o) memset(o, 0, sizeof(*o)); }
void tripi_gemma4_reset(TriPiGemma4Runner *r) {
    if (!r) return;
    r->live.state = 0x1122334455667788ULL;
    r->live.n_pos = 0;
    r->phys_offset = 0;
    r->rebase_count = 0;
}
int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r)     { return r ? r->live.n_pos : 0; }
int32_t tripi_gemma4_phys_offset(const TriPiGemma4Runner *r)  { return r ? r->phys_offset : 0; }
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r) { return r ? r->rebase_count : 0; }
int  tripi_gemma4_is_quarantined(const TriPiGemma4Runner *r)  { (void)r; return 0; }
int  tripi_gemma4_last_error(const TriPiGemma4Runner *r)      { return r ? r->last_error : -1; }
bool tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r)  { return r ? r->has_fused_topk : false; }
bool tripi_gemma4_has_kv_min_pos(const TriPiGemma4Runner *r)  { (void)r; return false; }
bool tripi_gemma4_has_attn_sculpt(const TriPiGemma4Runner *r) { (void)r; return false; }
int  tripi_gemma4_set_attn_sculpt(TriPiGemma4Runner *r, int32_t s, const float *b, int32_t n) { (void)r;(void)s;(void)b;(void)n; return -1; }
int  tripi_gemma4_update_doc_bias(TriPiGemma4Runner *r, const float *b, int32_t n) { (void)r;(void)b;(void)n; return -1; }
void tripi_gemma4_clear_attn_sculpt(TriPiGemma4Runner *r) { (void)r; }
void tripi_gemma4_slot_detach_active(TriPiGemma4Runner *r)    { if (r) r->active_slot = -1; }
void tripi_gemma4_commit_pos(TriPiGemma4Runner *r, int n)     { if (r && n > 0) r->live.n_pos += n; }

int tripi_gemma4_prefill(TriPiGemma4Runner *r, const int32_t *ids, int n,
                         bool do_head, bool return_aux, int tail_aux_keep,
                         float *out_aux, int *out_aux_rows,
                         float *out_logits_opt, int32_t *out_tok) {
    (void)return_aux; (void)tail_aux_keep; (void)out_aux;
    if (!r || !ids || n <= 0) return -1;
    r->prefill_calls++;
    if (out_logits_opt) r->prefill_logits_calls++;
    if (r->fail_prefill_once > 0) {
        r->fail_prefill_once--;
        r->last_error = TRIPI_OPS_ERR_BACKEND;
        return TRIPI_OPS_ERR_BACKEND;
    }
    int32_t p0 = r->phys_offset + r->live.n_pos;
    for (int i = 0; i < n; i++) {
        r->live.state = e3_mix(r->live.state, ids[i], p0 + i);
        r->live.n_pos++;
    }
    if (out_aux_rows) *out_aux_rows = n;
    if (do_head || out_logits_opt || out_tok) {
        float lg[E3_VOCAB];
        e3_logits_from_state(r->live.state, true, lg);
        if (out_logits_opt) memcpy(out_logits_opt, lg, sizeof(lg));
        if (out_tok) *out_tok = e3_argmax_logits(lg, E3_VOCAB);
    }
    return 0;
}
int tripi_gemma4_prefill_embeds(TriPiGemma4Runner *r, const float *em, const int32_t *ids, int n,
                                bool dh, bool ra, int ta, float *oa, int *oar, float *ol, int32_t *ot) {
    (void)em;
    return tripi_gemma4_prefill(r, ids, n, dh, ra, ta, oa, oar, ol, ot);
}
int tripi_gemma4_prefill_topk(TriPiGemma4Runner *r, const float *em, const int32_t *ids, int n, TriPiG4Topk *tk) {
    (void)em;
    if (!r || !ids || n <= 0 || !tk) return -1;
    r->prefill_topk_calls++;
    if (r->fail_prefill_once > 0) { r->fail_prefill_once--; r->last_error = -4; return -4; }
    int32_t p0 = r->phys_offset + r->live.n_pos;
    for (int i = 0; i < n; i++) {
        r->live.state = e3_mix(r->live.state, ids[i], p0 + i);
        r->live.n_pos++;
    }
    float lg[E3_VOCAB];
    e3_logits_from_state(r->live.state, true, lg);
    g4_extract_topk_local(lg, E3_VOCAB, tk);
    return 0;
}
int tripi_gemma4_step(TriPiGemma4Runner *r, int32_t tok, bool cap_aux, float *out_aux,
                      float *out_logits_opt, int32_t *out_tok) {
    (void)cap_aux; (void)out_aux;
    if (!r) return -1;
    r->step_calls++;
    if (out_logits_opt) r->step_logits_calls++;
    if (r->fail_step_after == 0) {
        r->fail_step_after = -1;
        r->last_error = TRIPI_OPS_ERR_BACKEND;
        return TRIPI_OPS_ERR_BACKEND;
    }
    if (r->fail_step_after > 0) r->fail_step_after--;
    int32_t p = r->phys_offset + r->live.n_pos;
    r->live.state = e3_mix(r->live.state, tok, p);
    r->live.n_pos++;
    float lg[E3_VOCAB];
    e3_logits_from_state(r->live.state, true, lg);
    if (out_logits_opt) memcpy(out_logits_opt, lg, sizeof(lg));
    if (out_tok) *out_tok = e3_argmax_logits(lg, E3_VOCAB);
    return 0;
}
int tripi_gemma4_step_topk(TriPiGemma4Runner *r, int32_t tok, TriPiG4Topk *tk) {
    if (!r || !tk) return -1;
    r->step_topk_calls++;
    if (r->fail_step_after == 0) { r->fail_step_after = -1; r->last_error = -4; return -4; }
    if (r->fail_step_after > 0) r->fail_step_after--;
    int32_t p = r->phys_offset + r->live.n_pos;
    r->live.state = e3_mix(r->live.state, tok, p);
    r->live.n_pos++;
    float lg[E3_VOCAB];
    e3_logits_from_state(r->live.state, true, lg);
    g4_extract_topk_local(lg, E3_VOCAB, tk);
    return 0;
}
int tripi_gemma4_head_last_topk(TriPiGemma4Runner *r, TriPiG4Topk *tk) {
    if (!r || !tk) return -1;
    float lg[E3_VOCAB];
    e3_logits_from_state(r->live.state, true, lg);
    g4_extract_topk_local(lg, E3_VOCAB, tk);
    return 0;
}
int tripi_gemma4_step_penalized(TriPiGemma4Runner *r, int32_t tok, bool ca, float *oa,
                                float rp, const int32_t *rec, int n_rec, int32_t *ot) {
    (void)ca; (void)oa;
    int32_t tid = 0; float tv = 0.0f;
    TriPiG4Topk tk = { 1, rp, rec, n_rec, &tid, &tv, 0 };
    int rc = tripi_gemma4_step_topk(r, tok, &tk);
    if (rc == 0 && ot) *ot = tid;
    return rc;
}
int tripi_gemma4_verify_batch(TriPiGemma4Runner *r, const int32_t *toks, int m_ver,
                              int32_t *out_ids, float *out_aux, float *out_logits) {
    (void)out_aux; (void)out_logits;
    if (!r) return -1;
    r->verify_calls++;
    E3Slot st = r->live;
    for (int i = 0; i < m_ver; i++) {
        st.state = e3_mix(st.state, toks[i], r->phys_offset + st.n_pos);
        st.n_pos++;
        float lg[E3_VOCAB];
        e3_logits_from_state(st.state, true, lg);
        if (out_ids) out_ids[i] = e3_argmax_logits(lg, E3_VOCAB);
    }
    return 0;
}
int tripi_gemma4_verify_batch_penalized(TriPiGemma4Runner *r, const int32_t *toks, int m_ver,
                                        float rp, const int32_t *rec, int n_rec,
                                        int32_t *out_ids, float *out_aux) {
    (void)rp; (void)rec; (void)n_rec;
    if (r) r->verify_pen_calls++;
    return tripi_gemma4_verify_batch(r, toks, m_ver, out_ids, out_aux, NULL);
}
int tripi_gemma4_slot_reset(TriPiGemma4Runner *r, int sid) {
    if (!r || sid < 0 || sid >= E3_SLOTS) return -1;
    r->slots[sid].state = 0x1122334455667788ULL;
    r->slots[sid].n_pos = 0;
    return 0;
}
int tripi_gemma4_slot_copy(TriPiGemma4Runner *r, int d, int s) {
    if (!r || d < 0 || d >= E3_SLOTS || s < 0 || s >= E3_SLOTS) return -1;
    r->slots[d] = r->slots[s];
    return 0;
}
int tripi_gemma4_slot_save_live(TriPiGemma4Runner *r, int sid) {
    if (!r || sid < 0 || sid >= E3_SLOTS) return -1;
    r->slots[sid] = r->live;
    r->active_slot = sid;
    return 0;
}
int tripi_gemma4_slot_load_live(TriPiGemma4Runner *r, int sid) {
    if (!r || sid < 0 || sid >= E3_SLOTS) return -1;
    r->live = r->slots[sid];
    r->active_slot = sid;
    return 0;
}
int tripi_gemma4_inject_mkkv_v2(TriPiGemma4Runner *r, const uint8_t *blob, size_t len,
                                int32_t pos_off, TriPiMkkvInjectStats *st, char *err, size_t ecap) {
    (void)err; (void)ecap;
    if (!r || !blob || len == 0) return -1;
    uint64_t h = 0x777788889999AAAAULL;
    for (size_t i = 0; i < len; i++) h = e3_mix(h, (int32_t)blob[i], (int32_t)i);
    r->live.state = h;
    r->live.n_pos = pos_off + 4;
    r->phys_offset = 0;
    r->rebase_count = 0;
    if (st) { memset(st, 0, sizeof(*st)); st->injected_tokens = 4; }
    return 0;
}
int tripi_gemma4_logits_row(TriPiGemma4Runner *r, const float *h_raw, float *out_logits) {
    if (!r || !h_raw || !out_logits) return -1;
    r->logits_row_calls++;
    if (r->forbidden_eng_h_buf != NULL && h_raw == r->forbidden_eng_h_buf) {
        r->logits_row_on_eng_hbuf_calls++;
        return -99; /* Must NEVER happen! */
    }
    e3_logits_from_state(e3_decode_h(h_raw), true, out_logits);
    return 0;
}
int tripi_gemma4_head_batch_argmax(TriPiGemma4Runner *r, const float *h_rows, int M_tok, int32_t *out_ids) {
    (void)r;
    for (int m = 0; m < M_tok; m++) {
        float lg[E3_VOCAB];
        e3_logits_from_state(e3_decode_h(h_rows + (size_t)m * E3_H), true, lg);
        out_ids[m] = e3_argmax_logits(lg, E3_VOCAB);
    }
    return 0;
}
int tripi_gemma4_head_batch_topk(TriPiGemma4Runner *r, const float *h_rows, int M_tok, TriPiG4Topk *reqs) {
    if (!r) return -1;
    r->batch_topk_calls++;
    for (int m = 0; m < M_tok; m++) {
        float lg[E3_VOCAB];
        e3_logits_from_state(e3_decode_h(h_rows + (size_t)m * E3_H), true, lg);
        g4_extract_topk_local(lg, E3_VOCAB, &reqs[m]);
    }
    return 0;
}
int tripi_gemma4_batch_forward(TriPiGemma4Runner *r, int B, const int *sids, const int *pos0s,
                               const int *lens, const int32_t *flat_ids, int is_verify,
                               int32_t *out_argmax, float *out_h_final) {
    if (!r || B <= 0 || is_verify) return -1;
    int off = 0;
    for (int b = 0; b < B; b++) {
        int sid = sids[b];
        if (sid < 0 || sid >= E3_SLOTS) return -1;
        E3Slot *sl = &r->slots[sid];
        for (int j = 0; j < lens[b]; j++) {
            sl->state = e3_mix(sl->state, flat_ids[off + j], pos0s[b] + j);
            sl->n_pos = pos0s[b] + j + 1;
        }
        if (out_h_final) e3_encode_h(sl->state, out_h_final + (size_t)b * E3_H);
        if (out_argmax) {
            float lg[E3_VOCAB];
            e3_logits_from_state(sl->state, true, lg);
            out_argmax[b] = e3_argmax_logits(lg, E3_VOCAB);
        }
        off += lens[b];
    }
    return 0;
}

/* ---- Deterministic PixelLM 257-way backend implementing exact RFC-3629 UTF-8 FSM ---- */
void tripi_pixel_config_default(TriPiPixelConfig *c) { if (c) memset(c, 0, sizeof(*c)); }
void tripi_pixel_gen_params_default(TriPiPixelGenParams *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->max_new_bytes = 160;
    p->top_p = 0.85f;
    p->use_pld = -1;
}
bool tripi_pixel_is_model_path(const char *p) { (void)p; return false; }
TriPiPixelModel *tripi_pixel_open(const char *p, const TriPiPixelConfig *c, char *e, size_t ec) {
    (void)p;(void)c;(void)e;(void)ec; return NULL;
}
void tripi_pixel_destroy(TriPiPixelModel *m) { free(m); }
void tripi_pixel_get_info(const TriPiPixelModel *m, TriPiPixelInfo *o) { (void)m; if (o) memset(o, 0, sizeof(*o)); }
TriPiPixelState *tripi_pixel_state_create(const TriPiPixelModel *m) {
    (void)m;
    TriPiPixelState *st = (TriPiPixelState *)calloc(1, sizeof(*st));
    if (st) st->hash_state = 0xCAFEBABE12345678ULL;
    return st;
}
void tripi_pixel_state_reset(TriPiPixelState *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->hash_state = 0xCAFEBABE12345678ULL;
}
void tripi_pixel_state_destroy(TriPiPixelState *st) { free(st); }
int  tripi_pixel_state_len(const TriPiPixelState *st) { return st ? (int)st->raw_len : 0; }
int  tripi_pixel_state_utf8_state(const TriPiPixelState *st) { return st ? (int)st->utf8_state : 0; }
int  tripi_pixel_utf8_next_state(int s, int c) { return e3_px_utf8_next(s, c); }
int  tripi_pixel_utf8_state_after_bytes(int s, const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int nxt = e3_px_utf8_next(s, (int)b[i]);
        s = (nxt >= 0) ? nxt : 0;
    }
    return s;
}
int tripi_pixel_prefill(TriPiPixelModel *m, TriPiPixelState *st, const uint8_t *prompt, size_t plen) {
    if (!m || !st || plen > (size_t)m->max_bytes) return -1;
    tripi_pixel_state_reset(st);
    for (size_t i = 0; i < plen; i++) {
        st->raw[i] = prompt[i];
        st->hash_state = e3_mix(st->hash_state, (int32_t)prompt[i], (int32_t)i);
        int nxt = e3_px_utf8_next(st->utf8_state, (int)prompt[i]);
        st->utf8_state = (nxt >= 0) ? nxt : 0;
    }
    st->raw_len = (int32_t)plen;
    return 0;
}
int tripi_pixel_logits(TriPiPixelModel *m, TriPiPixelState *st, float out_logits[257]) {
    if (!out_logits) return -1;
    if (!m || !st || st->raw_len >= m->max_bytes) {
        memset(out_logits, 0, 257 * sizeof(float));
        return -1;
    }
    m->logits_calls++;
    if (m->fail_logits_after == 0) {
        m->fail_logits_after = -1;
        memset(out_logits, 0, 257 * sizeof(float));
        return -1;
    }
    if (m->fail_logits_after > 0) m->fail_logits_after--;
    e3_px_raw_logits(st, out_logits);
    return 0;
}
void tripi_pixel_apply_utf8_mask_257(float logits[257], int utf8_state) {
    if (!logits) return;
    for (int c = 0; c < 257; c++) {
        if (e3_px_utf8_next(utf8_state, c) < 0) logits[c] = -INFINITY;
    }
}
int tripi_pixel_extract_logits_257(TriPiPixelModel *m, TriPiPixelState *st, bool apply_mask,
                                   float out_logits[257], int *out_utf8_state) {
    if (out_utf8_state) *out_utf8_state = 0;
    if (!out_logits) return -1;
    int rc = tripi_pixel_logits(m, st, out_logits);
    if (rc != 0) return rc;
    if (out_utf8_state) *out_utf8_state = (int)st->utf8_state;
    if (apply_mask) tripi_pixel_apply_utf8_mask_257(out_logits, (int)st->utf8_state);
    return 0;
}
int tripi_pixel_accept_byte(TriPiPixelModel *m, TriPiPixelState *st, uint8_t b) {
    if (!m || !st || st->raw_len >= m->max_bytes) return -1;
    st->raw[st->raw_len] = b;
    st->hash_state = e3_mix(st->hash_state, (int32_t)b, st->raw_len);
    st->raw_len++;
    int nxt = e3_px_utf8_next(st->utf8_state, (int)b);
    st->utf8_state = (nxt >= 0) ? nxt : 0;
    return 0;
}
int tripi_pixel_advance_byte_257(TriPiPixelModel *m, TriPiPixelState *st, uint8_t b,
                                 int *out_len, int *out_ust) {
    int rc = tripi_pixel_accept_byte(m, st, b);
    if (rc == 0) {
        if (out_len) *out_len = (int)st->raw_len;
        if (out_ust) *out_ust = (int)st->utf8_state;
    }
    return rc;
}
int tripi_pixel_state_query_257(const TriPiPixelState *st, int *out_len, int *out_ust) {
    if (!st) return -1;
    if (out_len) *out_len = (int)st->raw_len;
    if (out_ust) *out_ust = (int)st->utf8_state;
    return 0;
}
int tripi_pixel_generate(TriPiPixelModel *m, TriPiPixelState *st,
                         const uint8_t *prompt, size_t plen,
                         const TriPiPixelGenParams *params,
                         uint8_t *out_bytes, size_t out_cap,
                         TriPiPixelByteCb cb, void *cb_user,
                         TriPiPixelStats *out_stats) {
    if (!m || !st) return -1;
    m->generate_calls++;
    if (tripi_pixel_prefill(m, st, prompt, plen) != 0) return -1;
    int max_n = params ? params->max_new_bytes : 16;
    int n_gen = 0;
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    if (params) {
        gp.temperature = params->temperature;
        gp.top_k       = params->top_k;
        gp.top_p       = params->top_p;
        gp.seed        = params->seed;
    }
    uint64_t rng = gp.seed ? gp.seed : 42ULL;
    while (n_gen < max_n && st->raw_len < m->max_bytes) {
        float lg[257];
        if (tripi_pixel_extract_logits_257(m, st, true, lg, NULL) != 0) return -1;
        int cid = tripi_engine_sample(lg, 257, &gp, &rng, NULL, 0);
        if (cid == TRIPI_PIXEL_EOS_ID) {
            if (out_stats) out_stats->stopped_by_eos = 1;
            break;
        }
        if (tripi_pixel_accept_byte(m, st, (uint8_t)cid) != 0) return -1;
        if (out_bytes && (size_t)n_gen < out_cap) out_bytes[n_gen] = (uint8_t)cid;
        n_gen++;
        if (cb && cb((uint8_t)cid, cb_user) != 0) break;
    }
    if (out_stats) {
        out_stats->prompt_bytes    = (int32_t)plen;
        out_stats->generated_bytes = n_gen;
        out_stats->global_passes   = n_gen;
    }
    return n_gen;
}
int tripi_pixel_step_batch(TriPiPixelModel *m, TriPiPixelState **states,
                           const TriPiPixelGenParams *params, int n_batch, int *out_cids) {
    if (!m || !states || !out_cids || n_batch <= 0) return -1;
    m->step_batch_calls++;
    for (int i = 0; i < n_batch; i++) {
        float lg[257];
        if (tripi_pixel_extract_logits_257(m, states[i], true, lg, NULL) != 0) return -1;
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        if (params) {
            gp.temperature = params[i].temperature;
            gp.top_k       = params[i].top_k;
            gp.top_p       = params[i].top_p;
            gp.seed        = params[i].seed;
        }
        uint64_t rng = states[i]->rng_state ? states[i]->rng_state : (gp.seed ? gp.seed : 42ULL);
        int cid = tripi_engine_sample(lg, 257, &gp, &rng, NULL, 0);
        states[i]->rng_state = rng;
        out_cids[i] = cid;
        if (cid >= 0 && cid < 256) (void)tripi_pixel_accept_byte(m, states[i], (uint8_t)cid);
    }
    return 0;
}

/* ---- Minimal unused family stubs required by tripi_engine_c.c / tripi_generate.c ---- */
void tripi_flung_gen_params_default(TriPiFlungGenParams *p) { if (p) memset(p, 0, sizeof(*p)); }
void tripi_flung_config_default(TriPiFlungConfig *c) { if (c) memset(c, 0, sizeof(*c)); }
TriPiFlung *tripi_flung_open_gguf(const TriPiGguf *g, const TriPiFlungConfig *c, char *e, size_t ec) {
    (void)g;(void)c;(void)e;(void)ec; return NULL;
}
void tripi_flung_destroy(TriPiFlung *f) { free(f); }
void tripi_flung_reset_kv(TriPiFlung *f) { (void)f; }
void tripi_flung_info(const TriPiFlung *f, TriPiFlungInfo *o) { (void)f; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_flung_generate(TriPiFlung *f, const int32_t *pids, int plen, const TriPiFlungGenParams *p,
                          TriPiFlungTokenCb cb, TriPiFlungBlockCb bcb, void *u,
                          int32_t *ot, int mot, int *ont, TriPiFlungStats *st) {
    (void)pids;(void)plen;(void)p;(void)bcb;(void)ot;(void)mot;(void)ont;
    if (!f) return -1;
    f->generate_calls++;
    if (cb) (void)cb(7, 0, u);
    if (st) { memset(st, 0, sizeof(*st)); st->prompt_tokens = plen; st->generated_tokens = 1; }
    return 0;
}
int  tripi_flung_set_lora(TriPiFlung *f, const TriPiLoraSpec *s) { (void)f;(void)s; return -1; }
int  tripi_flung_set_lora_scale(TriPiFlung *f, float s) { (void)f;(void)s; return -1; }
int  tripi_flung_attach_npu_dir(TriPiFlung *f, const char *d, char *e, size_t ec) { (void)f;(void)d;(void)e;(void)ec; return -1; }
void tripi_flung_detach_npu(TriPiFlung *f) { (void)f; }
int  tripi_flung_attach_gpu_head(TriPiFlung *f, const TriPiFlungGpuHeadHooks *h) { (void)f;(void)h; return -1; }
void tripi_flung_detach_gpu_head(TriPiFlung *f) { (void)f; }

void tripi_drafter_info(const TriPiDrafter *d, TriPiDrafterInfo *o) {
    (void)d;
    if (o) { memset(o, 0, sizeof(*o)); o->B = 4; o->n_aux = 1; }
}
void tripi_drafter_reset(TriPiDrafter *d) { (void)d; }
void tripi_drafter_close(TriPiDrafter *d) { free(d); }
int  tripi_drafter_max_draft(const TriPiDrafter *d) { (void)d; return 3; }
int  tripi_drafter_step_linear(TriPiDrafter *d, const float *a, int na, int cp, int32_t cur,
                               int pp, int nd, int sfa, int32_t *od) {
    (void)a;(void)na;(void)cp;(void)cur;(void)pp;(void)sfa;
    if (d) d->step_calls++;
    if (od) for (int i = 0; i < nd; i++) od[i] = 1;
    return nd;
}
int  tripi_drafter_step_linear_timed(TriPiDrafter *d, const float *a, int na, int cp, int32_t cur,
                                     int pp, int nd, int sfa, int32_t *od,
                                     double *t1, double *t2, double *t3, double *t4) {
    (void)t1;(void)t2;(void)t3;(void)t4;
    return tripi_drafter_step_linear(d, a, na, cp, cur, pp, nd, sfa, od);
}
const float *tripi_drafter_last_probs(const TriPiDrafter *d) { (void)d; return NULL; }
void tripi_zaya_heads_close(TriPiZayaHeads *z) { free(z); }
void tripi_zaya_heads_draft(TriPiZayaHeads *z, const float *h, int nd, int32_t t, float tp, float th,
                            uint64_t *r, int32_t *od, float *op, double *tm, double *os) {
    (void)h;(void)t;(void)tp;(void)th;(void)r;(void)op;(void)tm;(void)os;
    if (z) z->draft_calls++;
    if (od) for (int i = 0; i < nd; i++) od[i] = 1;
}
TriPiDrafter *tripi_drafter_open(const char *p, const TriPiGguf *g, const TriPiTokenizer *t, const char *s,
                                 int tm, int bf, int hf, int hv, char *eb, size_t ec) {
    (void)p;(void)g;(void)t;(void)s;(void)tm;(void)bf;(void)hf;(void)hv;
    if (eb && ec) eb[0] = 0;
    return NULL;
}
TriPiSoloSpecAdapter *tripi_solospec_open(const char *d, int nl, int H, int wk, int nk, int nv, int dv,
                                          char *eb, size_t ec) {
    (void)d;(void)nl;(void)H;(void)wk;(void)nk;(void)nv;(void)dv;
    if (eb && ec) eb[0] = 0;
    return NULL;
}
TriPiZayaHeads *tripi_zaya_heads_open(const char *p, const TriPiTokenizer *t, int tv, int H,
                                      int hf, int hv, char *eb, size_t ec) {
    (void)p;(void)t;(void)tv;(void)H;(void)hf;(void)hv;
    if (eb && ec) eb[0] = 0;
    return NULL;
}
void tripi_solospec_close(TriPiSoloSpecAdapter *s) { (void)s; }
TriPiLoraAdapter *tripi_lora_open_stack(const TriPiLoraLoadItem *it, int ni, int nl, int H, int FF,
                                        char *eb, size_t ec) {
    (void)it;(void)ni;(void)nl;(void)H;(void)FF;
    if (eb && ec) eb[0] = 0;
    return NULL;
}
const TriPiLoraSpec *tripi_lora_spec(const TriPiLoraAdapter *a) { (void)a; return NULL; }
int  tripi_lora_num_pairs(const TriPiLoraAdapter *a) { (void)a; return 0; }
void tripi_lora_close(TriPiLoraAdapter *l) { (void)l; }
void tripi_pack_cache_close(TriPiPackCache *p) { (void)p; }
void tripi_stream_destroy(TriPiStreamStore *s) { (void)s; }
void tripi_stream_get_stats(const TriPiStreamStore *s, TriPiStreamStats *o) { (void)s; if (o) memset(o, 0, sizeof(*o)); }
int  tripi_npu_validate_dir(const char *d, TriPiNpuBundleHeader *h, char *eb, size_t ec) {
    (void)d;(void)h;
    if (eb && ec) eb[0] = 0;
    return -1;
}
int  tripi_npu_dense_validate_dir(const char *d, TriPiDenseBundleHeader *h, char *eb, size_t ec) {
    (void)d;(void)h;
    if (eb && ec) eb[0] = 0;
    return -1;
}
void tripi_npu_moe_close(TriPiNpuMoe *n) { (void)n; }
void tripi_npu_moe_info(const TriPiNpuMoe *n, TriPiNpuMoeInfo *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_stats(const TriPiNpuMoe *n, TriPiNpuMoeStats *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_telemetry(const TriPiNpuMoe *n, TriPiNpuTelemetry *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_reset_stats(TriPiNpuMoe *n) { (void)n; }
int  tripi_bind_cix_ops(const char *d, TriPiCixOps *o, char *eb, size_t ec) {
    (void)d;
    if (o) memset(o, 0, sizeof(*o));
    if (eb && ec) eb[0] = 0;
    return -1;
}
int  tripi_npu_moe_is_quarantined(const TriPiNpuMoe *n) { (void)n; return 1; }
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
int  tripi_dense27b_prefill(TriPiDense27BRunner *r, const int32_t *i, const float *e, int n, int p,
                            float *x, float *h, float *ha, float *au, int na) {
    (void)r;(void)i;(void)e;(void)n;(void)p;(void)x;(void)h;(void)ha;(void)au;(void)na; return -1;
}
int  tripi_dense27b_body_step(TriPiDense27BRunner *r, int32_t t, int p, float *x, float *h) {
    (void)r;(void)t;(void)p;(void)x;(void)h; return -1;
}
int  tripi_dense27b_verify_body(TriPiDense27BRunner *r, const int32_t *t, int m, int p, float *h) {
    (void)r;(void)t;(void)m;(void)p;(void)h; return -1;
}
int  tripi_dense27b_batch_forward(TriPiDense27BRunner *r, int B, const int *s, const int *p, const int *l,
                                  const int32_t *f, int iv, int ug, float *h, int32_t *oa) {
    (void)r;(void)B;(void)s;(void)p;(void)l;(void)f;(void)iv;(void)ug;(void)h;(void)oa; return -1;
}
void tripi_v4_q4_destroy(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_reset_kv(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_mtp_reset(TriPiV4Q4 *q) { (void)q; }
void tripi_v4_q4_clear_error(TriPiV4Q4 *q) { (void)q; }
int  tripi_v4_q4_get_last_error(const TriPiV4Q4 *q) { (void)q; return 0; }
int32_t tripi_v4_q4_prefill(TriPiV4Q4 *q, const int32_t *i, int n, int p, float *h, int dh) { (void)q;(void)i;(void)n;(void)p;(void)h;(void)dh; return 1; }
int32_t tripi_v4_q4_prefill_embeds(TriPiV4Q4 *q, const int32_t *i, const float *e, int n, int p, float *h, int dh) { (void)q;(void)i;(void)e;(void)n;(void)p;(void)h;(void)dh; return 1; }
void tripi_v4_q4_body_step(TriPiV4Q4 *q, int32_t t, int p, float *h, float *hn) { (void)q;(void)t;(void)p;(void)h;(void)hn; }
int32_t tripi_v4_q4_step(TriPiV4Q4 *q, int32_t t, int p, float *h, int r0, int r1, float *ov) { (void)q;(void)t;(void)p;(void)h;(void)r0;(void)r1;(void)ov; return 1; }
void tripi_v4_q4_logits(TriPiV4Q4 *q, const float *h, float *o) { (void)q;(void)h; memset(o, 0, E3_VOCAB * sizeof(float)); }
void tripi_v4_q4_head_slice(TriPiV4Q4 *q, const float *h, int r0, int r1, float *ov, int32_t *oi) { (void)q;(void)h;(void)r0;(void)r1; if (ov) *ov = 0; if (oi) *oi = 1; }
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
int  tripi_v4_q4_cpu_layer_prep_npu_ex(TriPiV4Q4 *q, int l, int c, int p, int se, int er, int sm, int sg, int sd, int zr,
                                       const int32_t *sl, int nl, float *vh, int32_t *vt, int32_t *vsg, int32_t *vsd,
                                       int32_t *ve, float *vw, int32_t *ti, float *tw, TriPiV4NpuPrepTelemetry *tel) {
    (void)q;(void)l;(void)c;(void)p;(void)se;(void)er;(void)sm;(void)sg;(void)sd;(void)zr;(void)sl;(void)nl;
    (void)vh;(void)vt;(void)vsg;(void)vsd;(void)ve;(void)vw;(void)ti;(void)tw;(void)tel; return 0;
}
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
int32_t tripi_v4_gptoss_prefill(TriPiV4GptOss *go, const int32_t *i, int n, int p, float *h, int dh) { (void)go;(void)i;(void)n;(void)p;(void)h;(void)dh; return 1; }
int32_t tripi_v4_gptoss_step(TriPiV4GptOss *go, int32_t t, int p, float *h, int r0, int r1, float *ov) { (void)go;(void)t;(void)p;(void)h;(void)r0;(void)r1;(void)ov; return 1; }
void tripi_v4_gptoss_logits(TriPiV4GptOss *go, const float *h, float *o) { (void)go;(void)h; memset(o, 0, E3_VOCAB * sizeof(float)); }
void tripi_v4_gptoss_verify_batch(TriPiV4GptOss *go, const int32_t *t, int m, int p, int32_t *g, float *h) { (void)go;(void)t;(void)m;(void)p;(void)g;(void)h; }
int  tripi_v4_gptoss_get_eagle3_feats(const TriPiV4GptOss *go, int r, float *f) { (void)go;(void)r;(void)f; return 0; }
void tripi_v4_eagle3_destroy(TriPiV4Eagle3 *e) { (void)e; }
void tripi_v4_eagle3_reset_kv(TriPiV4Eagle3 *e) { (void)e; }
void tripi_v4_eagle3_encode(TriPiV4Eagle3 *e, const float *f, int n, float *g) { (void)e;(void)f;(void)n;(void)g; }
void tripi_v4_eagle3_feed_batch(TriPiV4Eagle3 *e, const int32_t *t, const float *g, int n, int p) { (void)e;(void)t;(void)g;(void)n;(void)p; }
int32_t tripi_v4_eagle3_step(TriPiV4Eagle3 *e, int32_t t, int p, const float *g, float *hn, int d, int r1, float *ov) { (void)e;(void)t;(void)p;(void)g;(void)hn;(void)d;(void)r1;(void)ov; return 1; }

TriPiNemotronH *tripi_nh_open_gguf(const TriPiGguf *g, const TriPiNemotronHOpts *o, char *eb, size_t ec) {
    (void)g;(void)o;
    if (eb && ec) eb[0] = 0;
    return NULL;
}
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

/* Backend loaders / helpers referenced by tripi_engine_c.c */
TriPiGguf *tripi_gguf_open(const char *p) { (void)p; return NULL; }
void tripi_gguf_close(TriPiGguf *g) { (void)g; }
int  tripi_gguf_num_shards(const TriPiGguf *g) { (void)g; return 0; }
uint64_t tripi_gguf_shard_size(const TriPiGguf *g, int i) { (void)g;(void)i; return 0; }
const TriPiGgufKv *tripi_gguf_find_kv(const TriPiGguf *g, const char *k) { (void)g;(void)k; return NULL; }
const char *tripi_gguf_arch(const TriPiGguf *g) { (void)g; return ""; }
int64_t tripi_gguf_arch_i64(const TriPiGguf *g, const char *k, int64_t d) { (void)g;(void)k; return d; }
double  tripi_gguf_arch_f64(const TriPiGguf *g, const char *k, double d) { (void)g;(void)k; return d; }
bool    tripi_gguf_arch_bool(const TriPiGguf *g, const char *k, bool d) { (void)g;(void)k; return d; }
const TriPiGgufKv *tripi_gguf_arch_kv(const TriPiGguf *g, const char *s) { (void)g;(void)s; return NULL; }
int64_t tripi_gguf_arr_i64(const TriPiGgufArray *a, uint64_t i) { (void)a;(void)i; return 0; }
int64_t tripi_gguf_get_i64(const TriPiGguf *g, const char *k, int64_t d) { (void)g;(void)k; return d; }
float   tripi_gguf_get_f32(const TriPiGguf *g, const char *k, float d) { (void)g;(void)k; return d; }
const char *tripi_gguf_get_str(const TriPiGguf *g, const char *k, const char *d) { (void)g;(void)k; return d; }
uint64_t tripi_gguf_num_tensors(const TriPiGguf *g) { (void)g; return 0; }
const TriPiGgufTensor *tripi_gguf_tensor_at(const TriPiGguf *g, uint64_t i) { (void)g;(void)i; return NULL; }
const TriPiGgufTensor *tripi_gguf_find_tensor(const TriPiGguf *g, const char *n) { (void)g;(void)n; return NULL; }
const TriPiGgufTensor *tripi_gguf_find_tensor_fmt(const TriPiGguf *g, const char *f, ...) { (void)g;(void)f; return NULL; }
uint64_t tripi_gguf_total_bytes(const TriPiGguf *g) { (void)g; return 0; }
int  tripi_gguf_base_block_count(const TriPiGguf *g, int *on) { (void)g; if (on) *on = 0; return 0; }
int  tripi_ggml_type_info(int32_t t, const char **on, uint32_t *be, uint32_t *bb) {
    (void)t; if (on) *on = "F32"; if (be) *be = 1; if (bb) *bb = 4; return 0;
}
int  tripi_hash_gguf_model(const struct TriPiGguf *g, int full, char hex[TRIPI_SHA256_HEX]) {
    (void)g;(void)full; if (hex) memset(hex, 0, TRIPI_SHA256_HEX); return -1;
}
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
TriPiPlacementEst tripi_planner_estimate_op(const TriPiBwProfile *p, const TriPiOpWorkload *w) {
    (void)p;(void)w; TriPiPlacementEst z; memset(&z, 0, sizeof(z)); return z;
}
float tripi_planner_recommend_gpu_head_frac(const TriPiBwProfile *p, double cb, double gb, int bm, double cs,
                                            double *oc, double *ob) {
    (void)p;(void)cb;(void)gb;(void)bm;(void)cs; if (oc) *oc = 0.0; if (ob) *ob = 0.0; return 0.0f;
}
void tripi_planner_log_summary(const char *a, const TriPiResolvedPlan *p) { (void)a;(void)p; }
int  tripi_planner_recommend_moe_split_e(const TriPiBwProfile *b, int ne, int tk, double cb, double nb, double w, int m, double r) {
    (void)b;(void)ne;(void)tk;(void)cb;(void)nb;(void)w;(void)m;(void)r; return 0;
}
TriPiPlacementMode tripi_placement_resolve_mode(void) { return TRIPI_PLACE_MODE_OFF; }
bool tripi_placement_autotune_requested(void) { return false; }
TriPiWeightFmt tripi_placement_classify_ggml_type(int gt, bool nt) { (void)gt;(void)nt; return TRIPI_WFMT_ANY; }
void tripi_placement_build_fingerprint(const char *mf, const char *pf, const char *eb, const char *dv,
                                       TriPiPlacementFingerprint *o) {
    (void)mf;(void)pf;(void)eb;(void)dv; if (o) memset(o, 0, sizeof(*o));
}
int  tripi_placement_select(const char *a, TriPiWeightFmt wf, int nl, bool hnp, bool hgh,
                            const TriPiBwProfile *bp, double cf, double nf, double bf, float rg,
                            const TriPiPlacementFingerprint *fp, const char *cd, int at,
                            double es, double bm, TriPiPlacementProbeFn pf, void *pc,
                            TriPiPlacementDecision *o) {
    (void)a;(void)wf;(void)nl;(void)hnp;(void)hgh;(void)bp;(void)cf;(void)nf;(void)bf;(void)rg;
    (void)fp;(void)cd;(void)at;(void)es;(void)bm;(void)pf;(void)pc;
    if (o) memset(o, 0, sizeof(*o));
    return 0;
}

/* ---- Test Engine Factory Helpers ---- */
static TriPiEngine *mk_test_engine(TriPiModelFamily fam, bool with_pld, bool g4_fused_topk) {
    TriPiEngine *eng = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    CHECK(eng != NULL, "alloc eng");
    eng->dma_lat_fd = -1;
    tripi_engine_config_default(&eng->cfg);
    tripi_spec_econ_prior_reset(&eng->spec_prior);
    pthread_mutex_init(&eng->spec_prior_mu, NULL);

    eng->info.family = fam;
    eng->info.H      = E3_H;
    eng->info.vocab  = (fam == TRIPI_FAMILY_PIXELLM) ? TRIPI_PIXEL_VOCAB_SIZE : E3_VOCAB;
    eng->info.tmax   = (fam == TRIPI_FAMILY_PIXELLM) ? TRIPI_PIXEL_DEFAULT_MAX_BYTES : 256;
    eng->HC          = 1;
    snprintf(eng->info.model_fp, sizeof(eng->info.model_fp), "e3_test_fp_%d", (int)fam);
    snprintf(eng->info.tok_fp,   sizeof(eng->info.tok_fp),   "e3_tok_fp_%d", (int)fam);

    eng->tok = (TriPiTokenizer *)calloc(1, sizeof(TriPiTokenizer));
    CHECK(eng->tok != NULL, "alloc tok");
    eng->tok->is_byte_identity = (fam == TRIPI_FAMILY_PIXELLM);
    eng->tok->eos_id = (fam == TRIPI_FAMILY_PIXELLM) ? TRIPI_PIXEL_EOS_ID : 0;

    eng->h_buf      = (float *)calloc((size_t)eng->info.H, sizeof(float));
    eng->x_raw_buf  = (float *)calloc((size_t)eng->info.H, sizeof(float));
    eng->logits_buf = (float *)calloc((size_t)eng->info.vocab, sizeof(float));
    CHECK(eng->h_buf && eng->x_raw_buf && eng->logits_buf, "alloc buffers");

    if (fam == TRIPI_FAMILY_MOE) {
        snprintf(eng->info.arch, sizeof(eng->info.arch), "qwen3moe");
        eng->info.can_batch     = true;
        eng->info.max_batch_cap = 8;
        E3MoeState *ms = (E3MoeState *)calloc(1, sizeof(E3MoeState));
        CHECK(ms != NULL, "alloc moe");
        ms->live.state = 0x1122334455667788ULL;
        ms->fail_logits_after = -1;
        ms->use_outsider_profile = true;
        g_moe = ms;
        eng->v4_moe  = (TriPiV4Moe *)ms;
        eng->ops_ctx = ms; /* stored only for test teardown; eng->ops stays NULL! */
        if (with_pld) eng->pld = tripi_pld_create(3, 6, 3);
    } else if (fam == TRIPI_FAMILY_GEMMA4) {
        snprintf(eng->info.arch, sizeof(eng->info.arch), "gemma4");
        eng->info.can_batch      = true;
        eng->info.max_batch_cap  = 8;
        eng->info.has_fused_topk = g4_fused_topk;
        eng->info.has_gpu_head   = true;
        eng->gemma4_runner = (TriPiGemma4Runner *)calloc(1, sizeof(TriPiGemma4Runner));
        CHECK(eng->gemma4_runner != NULL, "alloc g4");
        eng->gemma4_runner->live.state           = 0x1122334455667788ULL;
        eng->gemma4_runner->active_slot          = -1;
        eng->gemma4_runner->has_fused_topk       = g4_fused_topk;
        eng->gemma4_runner->fail_step_after      = -1;
        eng->gemma4_runner->forbidden_eng_h_buf  = eng->h_buf;
    } else if (fam == TRIPI_FAMILY_PIXELLM) {
        snprintf(eng->info.arch, sizeof(eng->info.arch), "pixellm");
        eng->info.can_batch     = true;
        eng->info.max_batch_cap = 64;
        eng->pixel_model = (TriPiPixelModel *)calloc(1, sizeof(TriPiPixelModel));
        CHECK(eng->pixel_model != NULL, "alloc px model");
        eng->pixel_model->max_bytes         = TRIPI_PIXEL_DEFAULT_MAX_BYTES;
        eng->pixel_model->fail_logits_after = -1;
        eng->pixel_state = tripi_pixel_state_create(eng->pixel_model);
        CHECK(eng->pixel_state != NULL, "alloc px state");
    } else if (fam == TRIPI_FAMILY_FLUNG) {
        snprintf(eng->info.arch, sizeof(eng->info.arch), "flung");
        eng->flung = (TriPiFlung *)calloc(1, sizeof(TriPiFlung));
        CHECK(eng->flung != NULL, "alloc flung");
    }
    return eng;
}

static void free_test_engine(TriPiEngine *eng) {
    if (!eng) return;
    if (eng->info.family == TRIPI_FAMILY_MOE) {
        eng->v4_moe = NULL;
        free(eng->ops_ctx);
        eng->ops_ctx = NULL;
        g_moe = NULL;
    }
    tripi_engine_destroy(eng);
}

typedef struct {
    int     count;
    int32_t tids[128];
} EmitCapture;

static int capture_cb(int32_t tid, const char *piece, size_t len, void *user) {
    (void)piece; (void)len;
    EmitCapture *cap = (EmitCapture *)user;
    if (cap && tid >= 0 && cap->count < 128) {
        cap->tids[cap->count++] = tid;
    }
    return 0;
}

/* ============================================================================
 * Suite 1: Authoritative Family-by-Phase Capability Matrix
 * ============================================================================ */
static void test_family_phase_capability_matrix(void) {
    TriPiFamilyPhaseCaps c;

    /* Dense */
    tripi_head_select_family_caps(TRIPI_FAMILY_DENSE, "llama", &c);
    CHECK((c.phase_caps & (TRIPI_HPC_PREFILL | TRIPI_HPC_STEP | TRIPI_HPC_FULL_HIDDEN_ROW |
                           TRIPI_HPC_ARGMAX | TRIPI_HPC_FULL_LOGITS)) != 0ULL, "dense caps");
    CHECK(c.supports_pre_rank_transforms && c.supports_strict_mask && c.supports_logprobs, "dense full");

    /* MoE base vs LFM3 vs LoopRes vs Zaya */
    tripi_head_select_family_caps(TRIPI_FAMILY_MOE, "qwen3moe", &c);
    CHECK((c.phase_caps & TRIPI_HPC_BATCH_FORWARD) != 0ULL, "moe batch");
    CHECK((c.family_spec_routes & (TRIPI_SPEC_ROUTE_MTP | TRIPI_SPEC_ROUTE_PLD |
                                   TRIPI_SPEC_ROUTE_DFLASH | TRIPI_SPEC_ROUTE_EXT_DRAFTER |
                                   TRIPI_SPEC_ROUTE_SOLOSPEC | TRIPI_SPEC_ROUTE_HANDOFF |
                                   TRIPI_SPEC_ROUTE_BATCHED_VERIFY)) != 0u, "moe spec routes");

    tripi_head_select_family_caps(TRIPI_FAMILY_MOE, "lfm3", &c);
    CHECK(c.has_recurrent && (c.phase_caps & TRIPI_HPC_FULL_LOGITS) != 0ULL, "lfm3 caps");

    tripi_head_select_family_caps(TRIPI_FAMILY_MOE, "nanbeige", &c);
    CHECK(c.has_loopres && (c.phase_caps & TRIPI_HPC_BATCH_FORWARD) == 0ULL &&
          (c.family_spec_routes & (TRIPI_SPEC_ROUTE_HANDOFF | TRIPI_SPEC_ROUTE_BATCHED_VERIFY)) == 0u,
          "loopres forbids batch/handoff/batched_verify");

    tripi_head_select_family_caps(TRIPI_FAMILY_MOE, "zaya1", &c);
    CHECK((c.family_spec_routes & TRIPI_SPEC_ROUTE_ZAYA) != 0u, "zaya1 supports ZAYA route");

    /* Qwen4 */
    tripi_head_select_family_caps(TRIPI_FAMILY_QWEN4, "qwen4exp", &c);
    CHECK((c.phase_caps & (TRIPI_HPC_RESUME | TRIPI_HPC_BATCH_FORWARD | TRIPI_HPC_FULL_LOGITS)) != 0ULL, "qwen4");
    CHECK((c.family_spec_routes & (TRIPI_SPEC_ROUTE_MTP | TRIPI_SPEC_ROUTE_PLD |
                                   TRIPI_SPEC_ROUTE_DFLASH | TRIPI_SPEC_ROUTE_BATCHED_VERIFY)) != 0u, "qwen4 spec");

    /* GptOss */
    tripi_head_select_family_caps(TRIPI_FAMILY_GPTOSS, "gpt-oss", &c);
    CHECK((c.family_spec_routes & (TRIPI_SPEC_ROUTE_EAGLE3 | TRIPI_SPEC_ROUTE_PLD)) ==
          (TRIPI_SPEC_ROUTE_EAGLE3 | TRIPI_SPEC_ROUTE_PLD), "gpt-oss spec");

    /* Gemma-4: MUST NOT claim FULL_HIDDEN_ROW for single-stream; MUST support direct logits & cached logits */
    tripi_head_select_family_caps(TRIPI_FAMILY_GEMMA4, "gemma4", &c);
    CHECK((c.phase_caps & TRIPI_HPC_FULL_HIDDEN_ROW) == 0ULL,
          "Gemma-4 single-stream must NOT advertise FULL_HIDDEN_ROW");
    CHECK((c.phase_caps & (TRIPI_HPC_DIRECT_PREFILL_LOGITS | TRIPI_HPC_DIRECT_STEP_LOGITS |
                           TRIPI_HPC_CACHED_LOGITS | TRIPI_HPC_FUSED_TOPK |
                           TRIPI_HPC_BATCH_HIDDEN_ROW | TRIPI_HPC_RESUME)) ==
          (TRIPI_HPC_DIRECT_PREFILL_LOGITS | TRIPI_HPC_DIRECT_STEP_LOGITS |
           TRIPI_HPC_CACHED_LOGITS | TRIPI_HPC_FUSED_TOPK |
           TRIPI_HPC_BATCH_HIDDEN_ROW | TRIPI_HPC_RESUME), "Gemma-4 direct/cached/batch caps");
    CHECK((c.family_spec_routes & (TRIPI_SPEC_ROUTE_PLD_HINTS | TRIPI_SPEC_ROUTE_DFLASH |
                                   TRIPI_SPEC_ROUTE_EXT_DRAFTER | TRIPI_SPEC_ROUTE_PENALIZED_VERIFY |
                                   TRIPI_SPEC_ROUTE_HANDOFF)) != 0u, "Gemma-4 spec routes");

    /* FLUNG */
    tripi_head_select_family_caps(TRIPI_FAMILY_FLUNG, "flung", &c);
    CHECK((c.phase_caps & TRIPI_HPC_FULL_LOGITS) == 0ULL &&
          !c.supports_pre_rank_transforms && !c.supports_strict_mask && !c.supports_logprobs,
          "FLUNG lacks per-token full logits");

    /* PixelLM */
    tripi_head_select_family_caps(TRIPI_FAMILY_PIXELLM, "pixellm", &c);
    CHECK((c.phase_caps & (TRIPI_HPC_NATIVE_257_LOGITS | TRIPI_HPC_FULL_LOGITS)) ==
          (TRIPI_HPC_NATIVE_257_LOGITS | TRIPI_HPC_FULL_LOGITS) && c.max_batch_cap == 64, "PixelLM 257-way caps");

    /* Nemotron-H */
    tripi_head_select_family_caps(TRIPI_FAMILY_NEMOTRON_H, "nemotron_h_moe", &c);
    CHECK(c.has_recurrent && (c.phase_caps & TRIPI_HPC_FULL_LOGITS) != 0ULL &&
          c.family_spec_routes == TRIPI_SPEC_ROUTE_NONE, "Nemotron-H caps");

    /* Dynamic ops without logits op -> rejects pre-ranking transforms */
    TriPiEngineInfo dinfo;
    memset(&dinfo, 0, sizeof(dinfo));
    dinfo.family = TRIPI_FAMILY_DENSE;
    snprintf(dinfo.arch, sizeof(dinfo.arch), "custom_no_logits");
    dinfo.vocab = E3_VOCAB;
    TriPiHeadRuntimeCaps drt;
    memset(&drt, 0, sizeof(drt));
    drt.has_dynamic_ops       = true;
    drt.dynamic_ops_caps      = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP;
    drt.dynamic_has_logits_op = false;
    tripi_head_select_query_caps(&dinfo, &drt, &c);
    CHECK((c.phase_caps & TRIPI_HPC_FULL_LOGITS) == 0ULL, "dynamic no-logits");

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);
    CHECK(tripi_req_opts_add_logit_bias(&opts, 5, 2.0f) == 0, "add bias");
    TriPiHeadSelectInput hin = { TRIPI_HEAD_PHASE_PREFILL, E3_VOCAB, &gp, &opts, false, false, true };
    TriPiHeadSelectDecision hdec;
    CHECK(tripi_head_select_route(&c, &hin, &hdec) == TRIPI_HEAD_ROUTE_REJECT,
          "dynamic no-logits must reject logit_bias");
    CHECK(strcmp(hdec.unsupported_param, "logit_bias") == 0 &&
          strstr(hdec.error_msg, "logit_bias") != NULL, "error names logit_bias: %s", hdec.error_msg);
    tripi_req_opts_destroy(&opts);

    printf("ok (1) authoritative family-by-phase capability matrix across all TriPi families\n");
}

/* ============================================================================
 * Suite 2: Reference Transform Proof (Outsider Outside Original Top-K Wins!)
 * ============================================================================ */
static bool mask_forbid_top4(int32_t tid, void *user) {
    (void)user;
    return (tid != 0 && tid != 1 && tid != 2 && tid != 3 && tid != 4);
}

static void test_reference_transform_outside_topk_wins(void) {
    /* 2a: Direct pre-ranking transform proof with strict mask forbidding original top-4
     *     at BOTH temp == 0 and temp > 0 (top_k == 4). */
    float base_logits[E3_VOCAB];
    e3_logits_from_state(0x123456789ABCDEF0ULL, true, base_logits);
    CHECK(e3_argmax_logits(base_logits, E3_VOCAB) == 1, "original argmax is 1");
    CHECK(base_logits[E3_OUTSIDER] < base_logits[4] - 4.0f, "outsider is far below top-4");

    TriPiFamilyPhaseCaps g4_caps;
    tripi_head_select_family_caps(TRIPI_FAMILY_GEMMA4, "gemma4", &g4_caps);

    for (int mode = 0; mode < 2; mode++) {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = (mode == 0) ? 0.0f : 0.7f;
        gp.top_k       = 4;
        gp.top_p       = 0.95f;
        gp.seed        = 1337ULL;

        /* Masking out {1,2,3,4}: route MUST bypass fast argmax AND fast top-4! */
        TriPiHeadSelectInput hin = { TRIPI_HEAD_PHASE_STEP, E3_VOCAB, &gp, NULL, true, false, true };
        TriPiHeadSelectDecision hdec;
        CHECK(tripi_head_select_route(&g4_caps, &hin, &hdec) == TRIPI_HEAD_ROUTE_FULL_LOGITS,
              "strict mask mode=%d must route to FULL_LOGITS", mode);
        CHECK((hdec.reason_mask & TRIPI_HEAD_REASON_STRICT_MASK) != 0u, "strict mask reason bit");

        float work[E3_VOCAB];
        memcpy(work, base_logits, sizeof(work));
        bool app_rep = false;
        CHECK(tripi_head_apply_pre_rank_transforms(work, E3_VOCAB, &gp, NULL, NULL, 0,
                                                   mask_forbid_top4, NULL, &app_rep) == 0, "apply mask");
        uint64_t rng = gp.seed;
        int32_t tok = tripi_engine_sample(work, E3_VOCAB, &gp, &rng, NULL, 0);
        CHECK(mask_forbid_top4(tok, NULL), "masked winner %d must be outside original top-4 (mode=%d)", tok, mode);
        if (mode == 0) {
            /* Verify exact argmax over allowed tokens */
            int32_t ref_best = -1;
            float ref_v = -INFINITY;
            for (int v = 0; v < E3_VOCAB; v++) {
                if (mask_forbid_top4(v, NULL) && work[v] > ref_v) { ref_v = work[v]; ref_best = v; }
            }
            CHECK(tok == ref_best, "greedy masked winner %d == ref %d", tok, ref_best);
        }
    }

    /* 2b: End-to-end Gemma-4 (with has_fused_topk=true!) logit_bias on outsider token 55
     *     at BOTH temp == 0 AND temp > 0 (top_k = 4): proves fast fused top-k was BYPASSED! */
    TriPiEngine *g4 = mk_test_engine(TRIPI_FAMILY_GEMMA4, false, true);
    int32_t prompt[6] = { 5, 10, 15, 20, 25, 30 };

    for (int mode = 0; mode < 2; mode++) {
        g4->gemma4_runner->prefill_topk_calls   = 0;
        g4->gemma4_runner->step_topk_calls      = 0;
        g4->gemma4_runner->prefill_logits_calls = 0;
        g4->gemma4_runner->step_logits_calls    = 0;

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 6;
        gp.temperature = (mode == 0) ? 0.0f : 0.7f;
        gp.top_k       = 4; /* Original top-4 excludes E3_OUTSIDER (55)! */
        gp.seed        = 777ULL;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        /* +30.0f bias guarantees outsider token 55 wins even at temp = 0.7 */
        CHECK(tripi_req_opts_add_logit_bias(&opts, E3_OUTSIDER, 30.0f) == 0, "bias outsider");

        int32_t *ids = NULL;
        int n_ids = 0;
        TriPiGenStats st;
        CHECK(tripi_engine_generate_ids_opts(g4, prompt, 6, &gp, &opts, NULL, NULL,
                                             &ids, &n_ids, &st) == 0, "g4 biased gen mode=%d", mode);
        CHECK(n_ids == 6, "n_ids=%d", n_ids);
        for (int i = 0; i < n_ids; i++) {
            CHECK(ids[i] == E3_OUTSIDER,
                  "mode=%d step=%d: outsider token %d must win after bias (got %d)",
                  mode, i, E3_OUTSIDER, ids[i]);
        }
        CHECK(g4->gemma4_runner->prefill_topk_calls == 0 && g4->gemma4_runner->step_topk_calls == 0,
              "fast fused top-k MUST be bypassed when logit_bias is active (pf_tk=%d st_tk=%d)",
              g4->gemma4_runner->prefill_topk_calls, g4->gemma4_runner->step_topk_calls);
        CHECK(g4->gemma4_runner->prefill_logits_calls == 1 && g4->gemma4_runner->step_logits_calls == 5,
              "direct full logits must be used for prefill+steps (pf=%d st=%d)",
              g4->gemma4_runner->prefill_logits_calls, g4->gemma4_runner->step_logits_calls);
        CHECK(g4->gemma4_runner->logits_row_on_eng_hbuf_calls == 0,
              "Gemma-4 must NEVER read unwritten eng->h_buf");
        free(ids);
        tripi_req_opts_destroy(&opts);
    }

    /* 2c: Verify fast fused top-k IS still used when NO transforms/masks/logprobs are active! */
    {
        g4->gemma4_runner->prefill_topk_calls = 0;
        g4->gemma4_runner->step_topk_calls    = 0;
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 4;
        gp.temperature = 0.8f;
        gp.top_k       = 8;
        gp.seed        = 99ULL;
        int32_t *ids = NULL; int n_ids = 0;
        CHECK(tripi_engine_generate_ids_opts(g4, prompt, 6, &gp, NULL, NULL, NULL, &ids, &n_ids, NULL) == 0, "fast topk");
        CHECK(g4->gemma4_runner->prefill_topk_calls == 1 && g4->gemma4_runner->step_topk_calls == 3,
              "clean stochastic top_k=8 retains fast fused top-k (pf=%d st=%d)",
              g4->gemma4_runner->prefill_topk_calls, g4->gemma4_runner->step_topk_calls);
        free(ids);
    }

    /* 2d: Scheduler batch path (sched_sample_batch_from_h): logit_bias on outsider 55 at temp == 0
     *     and temp > 0 bypasses tripi_engine_head_batch_topk and promotes token 55! */
    {
        TriPiSchedulerConfig scfg;
        tripi_scheduler_config_default(&scfg);
        scfg.max_batch        = 4;
        scfg.force_batch_path = true;
        TriPiScheduler *sched = tripi_scheduler_create(g4, &scfg);
        CHECK(sched != NULL, "create g4 sched");
        g4->gemma4_runner->batch_topk_calls = 0;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, E3_OUTSIDER, 30.0f) == 0, "sched bias");
        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids = prompt;
        sub.n_prompt   = 6;
        sub.opts       = &opts;
        tripi_gen_params_default(&sub.gp);
        sub.gp.max_new     = 5;
        sub.gp.temperature = 0.0f; /* Greedy WITH bias! */
        sub.gp.top_k       = 4;

        TriPiSchedReq *r = tripi_scheduler_submit(sched, &sub);
        CHECK(r != NULL, "submit biased g4");
        int32_t *got = NULL; int n_got = 0;
        CHECK(tripi_sched_req_wait_done(r, &got, &n_got, NULL) == 0, "wait biased g4");
        CHECK(n_got == 5, "n_got=%d", n_got);
        for (int i = 0; i < n_got; i++) {
            CHECK(got[i] == E3_OUTSIDER, "sched greedy+bias token[%d]=%d != %d", i, got[i], E3_OUTSIDER);
        }
        CHECK(g4->gemma4_runner->batch_topk_calls == 0,
              "scheduler must bypass head_batch_topk when logit_bias active (calls=%d)",
              g4->gemma4_runner->batch_topk_calls);
        free(got);
        tripi_sched_req_release(r);
        tripi_req_opts_destroy(&opts);
        tripi_scheduler_destroy(sched);
    }

    CHECK(g4->gemma4_runner->logits_row_on_eng_hbuf_calls == 0, "zero reads of unwritten eng->h_buf");
    free_test_engine(g4);
    printf("ok (2) reference transform proof: outsider outside top-k wins (temp==0 & temp>0, direct & scheduler)\n");
}

/* ============================================================================
 * Suite 3: First & Subsequent Token Parity (Single, Mixed Batch, Resumed/MKKV)
 * ============================================================================ */
static void compute_full_row_reference(const int32_t *prompt, int n_prompt,
                                       uint64_t init_state, int32_t pos0,
                                       const TriPiGenParams *gp, const TriPiReqOptions *opts,
                                       int32_t *out_ref, int *out_n) {
    uint64_t st = init_state;
    int32_t pos = pos0;
    for (int i = 0; i < n_prompt; i++) {
        st = e3_mix(st, prompt[i], pos);
        pos++;
    }
    uint64_t rng = gp->seed ? gp->seed : 42ULL;
    int n_gen = 0;
    for (int step = 0; step < gp->max_new; step++) {
        float lg[E3_VOCAB];
        e3_logits_from_state(st, true, lg);
        bool app_rep = false;
        CHECK(tripi_head_apply_pre_rank_transforms(lg, E3_VOCAB, gp, opts, out_ref, n_gen,
                                                   NULL, NULL, &app_rep) == 0, "ref transform");
        TriPiGenParams eff = *gp;
        if (app_rep) eff.repeat_penalty = 1.0f;
        int32_t tok = tripi_engine_sample(lg, E3_VOCAB, &eff, &rng, out_ref, n_gen);
        out_ref[n_gen++] = tok;
        st = e3_mix(st, tok, pos);
        pos++;
    }
    *out_n = n_gen;
}

static void test_parity_single_mixed_resumed(void) {
    int32_t prompt_a[20], prompt_b[16];
    for (int i = 0; i < 20; i++) prompt_a[i] = 5 + (i % 40);
    for (int i = 0; i < 16; i++) prompt_b[i] = 12 + ((i * 3) % 40);

    /* 3a: Single-stream MoE parity with presence+frequency+bias+repeat_penalty */
    {
        TriPiEngine *moe = mk_test_engine(TRIPI_FAMILY_MOE, true, false);
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new        = 12;
        gp.temperature    = 0.75f;
        gp.top_k          = 6;
        gp.top_p          = 0.9f;
        gp.repeat_penalty = 1.2f;
        gp.seed           = 4242ULL;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.presence_penalty  = 0.8f;
        opts.frequency_penalty = 0.5f;
        opts.penalty_window    = 8;
        CHECK(tripi_req_opts_add_logit_bias(&opts, E3_OUTSIDER, 6.5f) == 0, "bias 55");
        CHECK(tripi_req_opts_add_logit_bias(&opts, 1, -2.5f) == 0, "demote 1");

        int32_t ref[32]; int n_ref = 0;
        compute_full_row_reference(prompt_a, 20, 0x1122334455667788ULL, 0, &gp, &opts, ref, &n_ref);

        int32_t *got = NULL; int n_got = 0;
        CHECK(tripi_engine_generate_ids_opts(moe, prompt_a, 20, &gp, &opts, NULL, NULL,
                                             &got, &n_got, NULL) == 0, "moe single gen");
        CHECK(n_got == n_ref && memcmp(got, ref, (size_t)n_ref * sizeof(int32_t)) == 0,
              "single-stream first+subsequent token parity vs full-row ref");
        free(got);

        /* 3b: Mixed continuous-batch (greedy + top-k + transformed full-logits concurrently) */
        TriPiSchedulerConfig scfg;
        tripi_scheduler_config_default(&scfg);
        scfg.max_batch        = 4;
        scfg.force_batch_path = true;
        TriPiScheduler *sched = tripi_scheduler_create(moe, &scfg);
        CHECK(sched != NULL, "create moe sched");

        TriPiGenParams gp_g;
        tripi_gen_params_default(&gp_g);
        gp_g.max_new = 10;
        gp_g.temperature = 0.0f;
        int32_t ref_g[32]; int n_ref_g = 0;
        compute_full_row_reference(prompt_b, 16, 0x1122334455667788ULL, 0, &gp_g, NULL, ref_g, &n_ref_g);

        TriPiSchedSubmit sub_t, sub_g;
        memset(&sub_t, 0, sizeof(sub_t));
        sub_t.prompt_ids = prompt_a; sub_t.n_prompt = 20; sub_t.gp = gp; sub_t.opts = &opts;
        memset(&sub_g, 0, sizeof(sub_g));
        sub_g.prompt_ids = prompt_b; sub_g.n_prompt = 16; sub_g.gp = gp_g;

        ((E3MoeState *)moe->ops_ctx)->step_delay_us = 200;
        TriPiSchedReq *rt = tripi_scheduler_submit(sched, &sub_t);
        TriPiSchedReq *rg = tripi_scheduler_submit(sched, &sub_g);
        CHECK(rt && rg, "submit mixed batch");

        int32_t *gt = NULL, *gg = NULL; int ngt = 0, ngg = 0;
        CHECK(tripi_sched_req_wait_done(rt, &gt, &ngt, NULL) == 0, "wait rt");
        CHECK(tripi_sched_req_wait_done(rg, &gg, &ngg, NULL) == 0, "wait rg");
        CHECK(ngt == n_ref && memcmp(gt, ref, (size_t)n_ref * sizeof(int32_t)) == 0,
              "mixed-batch transformed request parity vs full-row ref");
        CHECK(ngg == n_ref_g && memcmp(gg, ref_g, (size_t)n_ref_g * sizeof(int32_t)) == 0,
              "mixed-batch greedy request parity vs full-row ref");

        free(gt); free(gg);
        tripi_sched_req_release(rt);
        tripi_sched_req_release(rg);
        tripi_scheduler_destroy(sched);
        tripi_req_opts_destroy(&opts);
        free_test_engine(moe);
    }

    /* 3c: Gemma-4 resumed (resume_pos=12) and MKKV from_kv parity with transforms */
    {
        TriPiEngine *g4 = mk_test_engine(TRIPI_FAMILY_GEMMA4, false, true);
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 10;
        gp.temperature = 0.0f;
        gp.top_k       = 4;
        gp.seed        = 555ULL;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, E3_OUTSIDER, 7.0f) == 0, "g4 resume bias");
        opts.presence_penalty = 1.5f;

        int32_t ref[32]; int n_ref = 0;
        compute_full_row_reference(prompt_a, 20, 0x1122334455667788ULL, 0, &gp, &opts, ref, &n_ref);

        /* Pre-populate first 12 tokens into Gemma-4 live KV, then resume from pos 12 */
        tripi_gemma4_reset(g4->gemma4_runner);
        CHECK(tripi_gemma4_prefill(g4->gemma4_runner, prompt_a, 12, false, false, 0,
                                   NULL, NULL, NULL, NULL) == 0, "prime 12");
        int32_t *got = NULL; int n_got = 0;
        CHECK(tripi_engine_generate_gemma4_resume_opts(g4, prompt_a, 20, 12, &gp, &opts,
                                                       NULL, NULL, NULL, NULL, NULL, NULL,
                                                       &got, &n_got, NULL) == 0, "g4 resume");
        CHECK(n_got == n_ref && memcmp(got, ref, (size_t)n_ref * sizeof(int32_t)) == 0,
              "Gemma-4 resumed first+subsequent token parity vs full-row ref");
        free(got);

        /* MKKV from_kv parity */
        const uint8_t blob[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        TriPiMkkvInjectStats mst;
        CHECK(tripi_gemma4_inject_mkkv_v2(g4->gemma4_runner, blob, sizeof(blob), 10, &mst, NULL, 0) == 0,
              "inject mkkv");
        uint64_t mkkv_state = g4->gemma4_runner->live.state;
        int32_t ref_kv[32]; int n_ref_kv = 0;
        compute_full_row_reference(prompt_b, 16, mkkv_state, 14, &gp, &opts, ref_kv, &n_ref_kv);

        CHECK(tripi_engine_generate_gemma4_from_kv_opts(g4, prompt_b, 16, 14, &gp, &opts,
                                                        NULL, NULL, NULL, NULL, NULL, NULL,
                                                        &got, &n_got, NULL) == 0, "g4 from_kv");
        CHECK(n_got == n_ref_kv && memcmp(got, ref_kv, (size_t)n_ref_kv * sizeof(int32_t)) == 0,
              "Gemma-4 MKKV from_kv first+subsequent token parity vs full-row ref");
        CHECK(g4->gemma4_runner->logits_row_on_eng_hbuf_calls == 0, "zero unwritten h_buf reads");
        free(got);
        tripi_req_opts_destroy(&opts);
        free_test_engine(g4);
    }

    printf("ok (3) first+subsequent token parity across single, mixed batch, resumed, and MKKV paths\n");
}

/* ============================================================================
 * Suite 4: Forced Logits Failure Under AUTO & Forced ON Speculation Settings
 * ============================================================================ */
static void test_forced_logits_failure_auto_and_on(void) {
    int32_t prompt[8] = { 10, 11, 12, 13, 10, 11, 12, 13 };

    /* 4a: MoE forced logits failure on token 0 AND mid-stream token 3 under BOTH AUTO and ON */
    TriPiEngine *moe = mk_test_engine(TRIPI_FAMILY_MOE, true, false);
    moe->info.has_mtp = true;
    moe->drafter = (TriPiDrafter *)calloc(1, sizeof(TriPiDrafter));
    moe->info.has_drafter = true;

    for (int pol_idx = 0; pol_idx < 2; pol_idx++) {
        TriPiPolicy pol = (pol_idx == 0) ? TRIPI_POLICY_AUTO : TRIPI_POLICY_ON;

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new        = 8;
        gp.temperature    = 0.0f;
        gp.pld_policy     = pol;
        gp.mtp_policy     = pol;
        gp.drafter_policy = pol;
        if (pol == TRIPI_POLICY_ON) { gp.use_pld = true; gp.use_mtp = true; gp.use_drafter = true; }

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, 7, 5.0f) == 0, "bias");

        /* Poison eng->logits_buf with stale sentinel so any silent fallback would emit token 7 */
        for (int v = 0; v < E3_VOCAB; v++) moe->logits_buf[v] = -10.0f;
        moe->logits_buf[7] = 999.0f;

        /* Case A: Fail immediately on first token (prefill logits) */
        atomic_store_explicit(&g_fail_v4_logits_countdown, 0, memory_order_release);
        EmitCapture cap = {0};
        int32_t *ids = (int32_t *)(uintptr_t)0x1;
        int n_ids = 99;
        TriPiGenStats st;
        int rc = tripi_engine_generate_ids_opts(moe, prompt, 8, &gp, &opts, capture_cb, &cap,
                                                &ids, &n_ids, &st);
        CHECK(rc < 0, "prefill logits failure (pol=%d) must return error (rc=%d)", (int)pol, rc);
        CHECK(cap.count == 0 && n_ids == 0 && ids == NULL,
              "zero tokens emitted on first-token logits failure (cb=%d n=%d)", cap.count, n_ids);
        CHECK(strcmp(st.finish_reason, "error") == 0, "finish_reason=%s", st.finish_reason);
        CHECK(moe->logits_buf[7] == 0.0f, "stale logits_buf cleared on error (got %.1f)", moe->logits_buf[7]);

        /* Case B: Fail on 4th token (after 3 valid tokens) */
        atomic_store_explicit(&g_fail_v4_logits_countdown, 3, memory_order_release);
        memset(&cap, 0, sizeof(cap));
        rc = tripi_engine_generate_ids_opts(moe, prompt, 8, &gp, &opts, capture_cb, &cap,
                                            &ids, &n_ids, &st);
        CHECK(rc < 0, "step-3 logits failure (pol=%d) must return error", (int)pol);
        CHECK(cap.count == 3 && st.generated_tokens == 3,
              "token 3 must NOT be appended/emitted on failure (cb=%d gen=%d)",
              cap.count, st.generated_tokens);
        CHECK(strcmp(st.finish_reason, "error") == 0, "finish_reason=%s", st.finish_reason);
        CHECK(ids == NULL, "out_ids NULL on error");

        tripi_req_opts_destroy(&opts);
    }
    atomic_store_explicit(&g_fail_v4_logits_countdown, -1, memory_order_release);

    /* 4b: Scheduler batched path forced logits failure terminates failing request with "error"
     *     and zero stale output while healthy sibling completes cleanly! */
    {
        TriPiSchedulerConfig scfg;
        tripi_scheduler_config_default(&scfg);
        scfg.max_batch        = 4;
        scfg.force_batch_path = true;
        TriPiScheduler *sched = tripi_scheduler_create(moe, &scfg);
        CHECK(sched != NULL, "sched");

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, 9, 4.0f) == 0, "bias 9");

        TriPiSchedSubmit sub_fail;
        memset(&sub_fail, 0, sizeof(sub_fail));
        sub_fail.prompt_ids    = prompt;
        sub_fail.n_prompt      = 8;
        sub_fail.stream        = true;
        sub_fail.opts          = &opts;
        tripi_gen_params_default(&sub_fail.gp);
        sub_fail.gp.max_new    = 6;
        sub_fail.gp.pld_policy = TRIPI_POLICY_ON;
        sub_fail.gp.use_pld    = true;

        atomic_store_explicit(&g_fail_v4_logits_countdown, 0, memory_order_release);
        TriPiSchedReq *rf = tripi_scheduler_submit(sched, &sub_fail);
        CHECK(rf != NULL, "submit fail req");
        int32_t *f_ids = NULL; int f_n = 0; TriPiGenStats f_st;
        int wrc = tripi_sched_req_wait_done(rf, &f_ids, &f_n, &f_st);
        CHECK(wrc < 0 && f_n == 0 && strcmp(f_st.finish_reason, "error") == 0,
              "scheduler logits failure must terminate with error & 0 tokens (rc=%d n=%d reason=%s)",
              wrc, f_n, f_st.finish_reason);
        free(f_ids);
        tripi_sched_req_release(rf);

        /* Clear fault and verify scheduler continues cleanly */
        atomic_store_explicit(&g_fail_v4_logits_countdown, -1, memory_order_release);
        TriPiSchedReq *rok = tripi_scheduler_submit(sched, &sub_fail);
        CHECK(rok != NULL, "submit ok req");
        int32_t *ok_ids = NULL; int ok_n = 0; TriPiGenStats ok_st;
        CHECK(tripi_sched_req_wait_done(rok, &ok_ids, &ok_n, &ok_st) == 0 && ok_n == 6,
              "healthy request succeeds after fault");
        free(ok_ids);
        tripi_sched_req_release(rok);
        tripi_req_opts_destroy(&opts);
        tripi_scheduler_destroy(sched);
    }

    /* 4c: Gemma-4 forced prefill & step logits failure invalidates cache & emits zero stale output */
    {
        TriPiEngine *g4 = mk_test_engine(TRIPI_FAMILY_GEMMA4, false, true);
        g4->drafter = (TriPiDrafter *)calloc(1, sizeof(TriPiDrafter));
        g4->info.has_drafter = true;

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new        = 6;
        gp.temperature    = 0.0f;
        gp.drafter_policy = TRIPI_POLICY_ON;
        gp.use_drafter    = true;
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, E3_OUTSIDER, 10.0f) == 0, "g4 bias");

        g4->gemma4_runner->fail_prefill_once = 1;
        g4->logits_buf[7] = 888.0f;
        EmitCapture cap = {0};
        TriPiGenStats st;
        int rc = tripi_engine_generate_ids_opts(g4, prompt, 8, &gp, &opts, capture_cb, &cap, NULL, NULL, &st);
        CHECK(rc < 0 && cap.count == 0 && strcmp(st.finish_reason, "error") == 0,
              "g4 forced prefill logits fail");
        CHECK(!g4->gemma4_logits_ready && g4->logits_buf[7] == 0.0f,
              "g4 cache invalidated & stale logits cleared");
        TriPiG4LogitsCache snap;
        CHECK(tripi_g4_logits_cache_snapshot_eng(g4, &snap) && !snap.valid,
              "g4 cache snapshot invalid after error");

        /* Step failure on step 2 */
        g4->gemma4_runner->fail_step_after = 2;
        memset(&cap, 0, sizeof(cap));
        rc = tripi_engine_generate_ids_opts(g4, prompt, 8, &gp, &opts, capture_cb, &cap, NULL, NULL, &st);
        CHECK(rc < 0 && cap.count == 3 && strcmp(st.finish_reason, "error") == 0,
              "g4 forced step-2 logits fail (cb=%d reason=%s)", cap.count, st.finish_reason);
        CHECK(!g4->gemma4_logits_ready, "g4 cache invalid after step fail");

        tripi_req_opts_destroy(&opts);
        free_test_engine(g4);
    }

    free_test_engine(moe);
    printf("ok (4) forced logits failure under AUTO and ON speculation: clean error, zero stale output\n");
}

/* ============================================================================
 * Suite 5: Gemma-4 Cached Logits Row Identity & Invalidation
 * ============================================================================ */
static void test_gemma4_cached_logits_identity_and_invalidation(void) {
    /* 5a: Standalone TriPiG4LogitsCache identity checks (slot_id, pos, seq_gen, sentinel_h) */
    TriPiG4LogitsCache c;
    tripi_g4_logits_cache_init(&c);
    float dummy_h = 0.0f, other_h = 0.0f;
    CHECK(!tripi_g4_logits_cache_validate(&c, -1, 0, 0ULL, &dummy_h), "uninitialized invalid");
    uint64_t seq1 = tripi_g4_logits_cache_stamp(&c, -1, 12, &dummy_h);
    CHECK(seq1 > 0ULL, "stamp seq1");
    CHECK(tripi_g4_logits_cache_validate(&c, -1, 12, seq1, &dummy_h), "exact match valid");
    CHECK(!tripi_g4_logits_cache_validate(&c, 0, 12, seq1, &dummy_h), "slot_id mismatch rejected");
    CHECK(!tripi_g4_logits_cache_validate(&c, -1, 13, seq1, &dummy_h), "pos mismatch rejected");
    CHECK(!tripi_g4_logits_cache_validate(&c, -1, 12, seq1 + 1, &dummy_h), "seq_gen mismatch rejected");
    CHECK(!tripi_g4_logits_cache_validate(&c, -1, 12, seq1, &other_h), "foreign h_ptr rejected");

    tripi_g4_logits_cache_invalidate(&c, TRIPI_G4_INVAL_SLOT_CHANGE);
    CHECK(!tripi_g4_logits_cache_validate(&c, -1, 12, seq1, &dummy_h), "invalid after slot_change");
    uint64_t seq2 = tripi_g4_logits_cache_stamp(&c, -1, 12, &dummy_h);
    CHECK(seq2 > seq1 && !tripi_g4_logits_cache_validate(&c, -1, 12, seq1, &dummy_h),
          "re-stamped at same (slot,pos) still rejects old seq_gen!");
    CHECK(tripi_g4_logits_cache_validate(&c, -1, 12, seq2, &dummy_h), "new seq2 valid");

    tripi_g4_logits_cache_invalidate(&c, TRIPI_G4_INVAL_ROLLBACK);
    CHECK(!c.valid && c.last_inval_reason == TRIPI_G4_INVAL_ROLLBACK, "rollback inval");
    tripi_g4_logits_cache_invalidate(&c, TRIPI_G4_INVAL_RESET);
    CHECK(!c.valid && c.last_inval_reason == TRIPI_G4_INVAL_RESET, "reset inval");

    /* 5b: End-to-end Gemma-4 engine cache identity across body_step, slot change, rollback, reset */
    TriPiEngine *g4 = mk_test_engine(TRIPI_FAMILY_GEMMA4, false, true);
    float out[E3_VOCAB];
    for (int i = 0; i < E3_VOCAB; i++) out[i] = 123.0f;

    /* Before any body_step, tripi_engine_logits(g4, g4->h_buf, out) MUST fail & NEVER read h_buf */
    CHECK(tripi_engine_logits(g4, g4->h_buf, out) == TRIPI_OPS_ERR_BACKEND,
          "unpopulated Gemma-4 cache must fail");
    CHECK(out[0] == 0.0f && out[1] == 0.0f, "out cleared on cache miss");
    CHECK(g4->gemma4_runner->logits_row_on_eng_hbuf_calls == 0, "never read unwritten h_buf");

    /* body_step populates & stamps cached logits at pos=1 */
    CHECK(tripi_engine_body_step_ex(g4, 5, 0, g4->h_buf) == 0, "g4 body_step");
    CHECK(tripi_engine_logits(g4, g4->h_buf, out) == 0, "valid cache hit immediately after body_step");
    CHECK(out[1] > 4.0f, "valid cached logits copied");
    CHECK(g4->gemma4_runner->logits_row_calls == 0, "cache hit avoided logits_row");

    /* Slot change invalidates cached logits */
    CHECK(tripi_engine_save_live_slot(g4, 0, 1) == 0, "save_live_slot");
    out[1] = 777.0f;
    CHECK(tripi_engine_logits(g4, g4->h_buf, out) == TRIPI_OPS_ERR_BACKEND && out[1] == 0.0f,
          "slot change must invalidate cached logits");

    /* Re-stamp via body_step, then invalidate via rollback */
    CHECK(tripi_engine_body_step_ex(g4, 6, 1, g4->h_buf) == 0, "g4 body_step 2");
    CHECK(tripi_engine_logits(g4, g4->h_buf, out) == 0, "hit 2");
    tripi_g4_logits_cache_invalidate_eng(g4, TRIPI_G4_INVAL_ROLLBACK);
    CHECK(tripi_engine_logits(g4, g4->h_buf, out) == TRIPI_OPS_ERR_BACKEND, "rollback invalidates");

    /* Re-stamp via body_step, then invalidate via reset */
    CHECK(tripi_engine_body_step_ex(g4, 7, 2, g4->h_buf) == 0, "g4 body_step 3");
    CHECK(tripi_engine_logits(g4, g4->h_buf, out) == 0, "hit 3");
    tripi_engine_reset(g4);
    CHECK(tripi_engine_logits(g4, g4->h_buf, out) == TRIPI_OPS_ERR_BACKEND, "reset invalidates");

    /* Position drift without re-stamp MUST be caught by identity validation */
    CHECK(tripi_engine_body_step_ex(g4, 8, 0, g4->h_buf) == 0, "g4 body_step 4");
    g4->gemma4_runner->live.n_pos += 5; /* drift pos */
    CHECK(tripi_engine_logits(g4, g4->h_buf, out) == TRIPI_OPS_ERR_BACKEND, "pos drift rejected");

    /* Explicit batch hidden row (h_batch != eng->h_buf) projects directly via tripi_gemma4_logits_row */
    float h_batch[E3_H];
    e3_encode_h(0xABCDEF0123456789ULL, h_batch);
    CHECK(tripi_engine_logits(g4, h_batch, out) == 0, "explicit batch h_row succeeds");
    CHECK(g4->gemma4_runner->logits_row_calls == 1 &&
          g4->gemma4_runner->logits_row_on_eng_hbuf_calls == 0,
          "explicit batch h_row projected without ever touching eng->h_buf");

    free_test_engine(g4);
    printf("ok (5) Gemma-4 cached logits identity validated & invalidated on slot/rollback/reset/pos-drift\n");
}

/* ============================================================================
 * Suite 6: Speculation Capability Gate Blocking All Incompatible Modes Even Forced ON
 * ============================================================================ */
static void test_spec_capability_gate_forced_on_and_counters(void) {
    /* Build synthetic super-capable profile that has ALL 11 spec routes loaded */
    TriPiFamilyPhaseCaps all_caps;
    tripi_head_select_family_caps(TRIPI_FAMILY_GEMMA4, "gemma4", &all_caps);
    all_caps.family_spec_routes = TRIPI_SPEC_ROUTE_ALL_MASK;
    all_caps.spec_routes        = TRIPI_SPEC_ROUTE_ALL_MASK;

    const uint32_t draft_verify_routes = TRIPI_SPEC_ROUTE_ALL_MASK & ~TRIPI_SPEC_ROUTE_HANDOFF;
    TriPiSpecBypassStats stats;
    tripi_spec_bypass_stats_reset(&stats);

    /* (a) Logit bias at temp == 0 blocks ALL 10 draft/verify routes EVEN WHEN FORCED ON! */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 32; gp.temperature = 0.0f;
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, 5, 2.0f) == 0, "bias");
        TriPiHeadSelectInput hin = { TRIPI_HEAD_PHASE_STEP, E3_VOCAB, &gp, &opts, false, false, true };
        TriPiHeadSelectDecision hdec;
        CHECK(tripi_head_select_route(&all_caps, &hin, &hdec) == TRIPI_HEAD_ROUTE_FULL_LOGITS, "bias full");

        TriPiSpecGateInput sgin;
        memset(&sgin, 0, sizeof(sgin));
        sgin.requested_routes = draft_verify_routes;
        sgin.forced_on_routes = draft_verify_routes;
        sgin.max_new          = 32;
        sgin.gp               = &gp;
        sgin.opts             = &opts;
        sgin.head_dec         = &hdec;
        sgin.g4_pen_spec_env  = true;

        TriPiSpecGateDecision sgdec;
        CHECK(tripi_spec_gate_caps(&all_caps, &sgin, &sgdec, &stats) == 0, "gate bias");
        CHECK(sgdec.allowed_routes == 0u, "bias blocks ALL draft/verify routes (allowed=0x%x)", sgdec.allowed_routes);
        CHECK(sgdec.bypassed_routes == draft_verify_routes, "all 10 bypassed");
        CHECK(sgdec.forced_on_bypassed_routes == draft_verify_routes, "all 10 forced_on bypassed");
        CHECK(sgdec.primary_reason == TRIPI_SPEC_BYPASS_PRE_RANK_TRANSFORM, "reason=pre_rank_transform");
        CHECK(stats.by_reason[TRIPI_SPEC_BYPASS_PRE_RANK_TRANSFORM] == 10u, "exact count=10");
        CHECK(stats.forced_on_bypassed == 10u, "forced_on_bypassed=10");
        tripi_req_opts_destroy(&opts);
    }

    /* (b) Strict grammar/schema mask blocks ALL 11 routes (including HANDOFF!) even forced ON */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 32; gp.temperature = 0.0f;
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_set_constraint(&opts, TRIPI_CONSTRAINT_JSON_SCHEMA, "{}", 2u, true) == 0, "strict");
        TriPiHeadSelectInput hin = { TRIPI_HEAD_PHASE_STEP, E3_VOCAB, &gp, &opts, false, false, true };
        TriPiHeadSelectDecision hdec;
        CHECK(tripi_head_select_route(&all_caps, &hin, &hdec) == TRIPI_HEAD_ROUTE_FULL_LOGITS, "strict full");

        TriPiSpecGateInput sgin;
        memset(&sgin, 0, sizeof(sgin));
        sgin.requested_routes = TRIPI_SPEC_ROUTE_ALL_MASK;
        sgin.forced_on_routes = TRIPI_SPEC_ROUTE_ALL_MASK;
        sgin.max_new          = 32;
        sgin.gp               = &gp;
        sgin.opts             = &opts;
        sgin.head_dec         = &hdec;

        TriPiSpecGateDecision sgdec;
        CHECK(tripi_spec_gate_caps(&all_caps, &sgin, &sgdec, &stats) == 0, "gate strict");
        CHECK(sgdec.allowed_routes == 0u && sgdec.forced_on_bypassed_routes == TRIPI_SPEC_ROUTE_ALL_MASK,
              "strict mask blocks all 11 routes including handoff");
        CHECK(stats.by_reason[TRIPI_SPEC_BYPASS_STRICT_MASK] == TRIPI_SPEC_ROUTE_COUNT, "strict count=11");
        tripi_req_opts_destroy(&opts);
    }

    /* (c) Logprobs blocks all 10 draft/verify routes even at temp == 0 and forced ON */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 32; gp.temperature = 0.0f;
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.logprobs = true; opts.top_logprobs = 5;
        TriPiHeadSelectInput hin = { TRIPI_HEAD_PHASE_STEP, E3_VOCAB, &gp, &opts, false, false, true };
        TriPiHeadSelectDecision hdec;
        CHECK(tripi_head_select_route(&all_caps, &hin, &hdec) == TRIPI_HEAD_ROUTE_FULL_LOGITS, "lp full");

        TriPiSpecGateInput sgin;
        memset(&sgin, 0, sizeof(sgin));
        sgin.requested_routes = draft_verify_routes;
        sgin.forced_on_routes = draft_verify_routes;
        sgin.max_new          = 32;
        sgin.gp               = &gp;
        sgin.opts             = &opts;
        sgin.head_dec         = &hdec;

        TriPiSpecGateDecision sgdec;
        CHECK(tripi_spec_gate_caps(&all_caps, &sgin, &sgdec, &stats) == 0, "gate lp");
        CHECK(sgdec.allowed_routes == 0u && stats.by_reason[TRIPI_SPEC_BYPASS_LOGPROBS_REQUIRED] == 10u,
              "logprobs blocks all 10 draft/verify routes");
        tripi_req_opts_destroy(&opts);
    }

    /* (d) Stochastic sampling (temp > 0) blocks all 10 draft/verify routes even forced ON */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 32; gp.temperature = 0.8f; gp.top_k = 40;
        TriPiSpecGateInput sgin;
        memset(&sgin, 0, sizeof(sgin));
        sgin.requested_routes = draft_verify_routes;
        sgin.forced_on_routes = draft_verify_routes;
        sgin.max_new          = 32;
        sgin.gp               = &gp;

        TriPiSpecGateDecision sgdec;
        CHECK(tripi_spec_gate_caps(&all_caps, &sgin, &sgdec, &stats) == 0, "gate stoch");
        CHECK(sgdec.allowed_routes == 0u && stats.by_reason[TRIPI_SPEC_BYPASS_STOCHASTIC_SAMPLING] == 10u,
              "temp>0 blocks all 10 draft/verify routes");
    }

    /* (e) repeat_penalty > 1.0: blocks non-penalized routes, allows ONLY Gemma-4 PENALIZED_VERIFY + DRAFTER
     *     when TRIPI_G4_PEN_SPEC=1 and NO other transforms/masks/logprobs exist! */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 32; gp.temperature = 0.0f; gp.repeat_penalty = 1.2f;

        TriPiSpecGateInput sgin;
        memset(&sgin, 0, sizeof(sgin));
        sgin.requested_routes = draft_verify_routes;
        sgin.forced_on_routes = draft_verify_routes;
        sgin.max_new          = 32;
        sgin.gp               = &gp;
        sgin.g4_pen_spec_env  = true;

        TriPiSpecGateDecision sgdec;
        CHECK(tripi_spec_gate_caps(&all_caps, &sgin, &sgdec, &stats) == 0, "gate rp");
        const uint32_t expected_ok = TRIPI_SPEC_ROUTE_PENALIZED_VERIFY |
                                     TRIPI_SPEC_ROUTE_EXT_DRAFTER |
                                     TRIPI_SPEC_ROUTE_DFLASH;
        CHECK(sgdec.allowed_routes == expected_ok,
              "repeat_penalty allows only penalized_verify+drafter (got 0x%x want 0x%x)",
              sgdec.allowed_routes, expected_ok);
        CHECK(stats.by_reason[TRIPI_SPEC_BYPASS_REPEAT_PENALTY] == 7u, "7 non-penalized routes blocked");
    }

    /* (f) End-to-end engine bypass & fallback cost stats recording with forced ON PLD */
    {
        TriPiEngine *moe = mk_test_engine(TRIPI_FAMILY_MOE, true, false);
        tripi_head_select_engine_reset_stats(moe);

        int32_t prompt[10] = { 2, 3, 4, 5, 2, 3, 4, 5, 2, 3 };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 6;
        gp.temperature = 0.0f;
        gp.pld_policy  = TRIPI_POLICY_ON;
        gp.use_pld     = true;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, E3_OUTSIDER, 15.0f) == 0, "bias");

        int32_t *ids = NULL; int n_ids = 0;
        CHECK(tripi_engine_generate_ids_opts(moe, prompt, 10, &gp, &opts, NULL, NULL,
                                             &ids, &n_ids, NULL) == 0, "moe bypass gen");
        CHECK(n_ids == 6 && ((E3MoeState *)moe->ops_ctx)->moe_verify_calls == 0,
              "forced ON PLD MUST be blocked when logit_bias is active (verify_calls=%d)",
              ((E3MoeState *)moe->ops_ctx)->moe_verify_calls);
        TriPiSpecBypassStats es;
        tripi_head_select_engine_bypass_stats(moe, &es);
        CHECK(es.total_checks >= 1u && es.total_bypassed >= 1u && es.forced_on_bypassed >= 1u &&
              es.by_reason[TRIPI_SPEC_BYPASS_PRE_RANK_TRANSFORM] >= 1u &&
              es.fallback_plain_steps == 5u,
              "engine bypass & fallback stats (checks=%llu byp=%llu forced=%llu fb_steps=%llu)",
              (unsigned long long)es.total_checks, (unsigned long long)es.total_bypassed,
              (unsigned long long)es.forced_on_bypassed, (unsigned long long)es.fallback_plain_steps);

        free(ids);
        tripi_req_opts_destroy(&opts);
        free_test_engine(moe);
    }

    /* (g) TRIPI_POLICY_AUTO MTP bypasses (stochastic, repeat_penalty, multimodal PHASE_CONFLICT)
     *     MUST reach tripi_spec_gate_caps() and record exact per-reason counters! */
    {
        TriPiEngine *moe = mk_test_engine(TRIPI_FAMILY_MOE, false, false);
        moe->info.has_mtp = true;
        int32_t prompt[6] = { 2, 3, 4, 5, 6, 7 };

        /* (g1) AUTO MTP + temp > 0 -> STOCHASTIC_SAMPLING */
        tripi_head_select_engine_reset_stats(moe);
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 4; gp.temperature = 0.7f; gp.top_k = 16; gp.mtp_policy = TRIPI_POLICY_AUTO;
        int32_t *ids = NULL; int n_ids = 0;
        CHECK(tripi_engine_generate_ids_opts(moe, prompt, 6, &gp, NULL, NULL, NULL,
                                             &ids, &n_ids, NULL) == 0 && n_ids == 4,
              "AUTO MTP stoch gen");
        TriPiSpecBypassStats es;
        tripi_head_select_engine_bypass_stats(moe, &es);
        CHECK(es.total_bypassed >= 1u &&
              es.by_reason[TRIPI_SPEC_BYPASS_STOCHASTIC_SAMPLING] >= 1u &&
              es.forced_on_bypassed == 0u,
              "AUTO MTP + temp>0 recorded STOCHASTIC bypass (byp=%llu stoch=%llu)",
              (unsigned long long)es.total_bypassed,
              (unsigned long long)es.by_reason[TRIPI_SPEC_BYPASS_STOCHASTIC_SAMPLING]);
        free(ids);

        /* (g2) AUTO MTP + repeat_penalty > 1 -> REPEAT_PENALTY */
        tripi_head_select_engine_reset_stats(moe);
        tripi_gen_params_default(&gp);
        gp.max_new = 4; gp.temperature = 0.0f; gp.repeat_penalty = 1.2f; gp.mtp_policy = TRIPI_POLICY_AUTO;
        ids = NULL; n_ids = 0;
        CHECK(tripi_engine_generate_ids_opts(moe, prompt, 6, &gp, NULL, NULL, NULL,
                                             &ids, &n_ids, NULL) == 0 && n_ids == 4,
              "AUTO MTP rep gen");
        tripi_head_select_engine_bypass_stats(moe, &es);
        CHECK(es.total_bypassed >= 1u &&
              es.by_reason[TRIPI_SPEC_BYPASS_REPEAT_PENALTY] >= 1u,
              "AUTO MTP + repeat_penalty recorded REPEAT_PENALTY bypass (byp=%llu rp=%llu)",
              (unsigned long long)es.total_bypassed,
              (unsigned long long)es.by_reason[TRIPI_SPEC_BYPASS_REPEAT_PENALTY]);
        free(ids);

        /* (g3) AUTO MTP + multimodal prompt_embeds_opt != NULL -> PHASE_CONFLICT */
        tripi_head_select_engine_reset_stats(moe);
        tripi_gen_params_default(&gp);
        gp.max_new = 4; gp.temperature = 0.0f; gp.mtp_policy = TRIPI_POLICY_AUTO;
        float embeds[6 * E3_H];
        memset(embeds, 0, sizeof(embeds));
        ids = NULL; n_ids = 0;
        CHECK(tripi_engine_generate_embeds_opts(moe, prompt, embeds, 6, &gp, NULL, NULL, NULL,
                                                &ids, &n_ids, NULL) == 0 && n_ids == 4,
              "AUTO MTP multimodal gen");
        tripi_head_select_engine_bypass_stats(moe, &es);
        CHECK(es.total_bypassed >= 1u &&
              es.by_reason[TRIPI_SPEC_BYPASS_PHASE_CONFLICT] >= 1u,
              "AUTO MTP + multimodal recorded PHASE_CONFLICT bypass (byp=%llu ph=%llu)",
              (unsigned long long)es.total_bypassed,
              (unsigned long long)es.by_reason[TRIPI_SPEC_BYPASS_PHASE_CONFLICT]);
        free(ids);

        free_test_engine(moe);
    }

    printf("ok (6) speculation capability gate blocks all incompatible modes even forced ON + exact stats\n");
}

/* ============================================================================
 * Suite 7: PixelLM 257-Way Logits Parity & Byte/Stop Rules + FLUNG Rejection
 * ============================================================================ */
static void test_pixellm_257_and_flung_rejection(void) {
    /* 7a: PixelLM native 257-way logits extraction, UTF-8 FSM, EOS=256 mid-codepoint guard,
     *     outsider bias promotion, forced logits error, and parity with native generate */
    {
        TriPiEngine *px = mk_test_engine(TRIPI_FAMILY_PIXELLM, false, false);

        /* Prefill incomplete 3-byte Japanese UTF-8 lead byte 0xE6 -> UTF-8 state 2 */
        uint8_t partial_jp[1] = { 0xE6 };
        CHECK(tripi_pixel_prefill(px->pixel_model, px->pixel_state, partial_jp, 1u) == 0, "px prefill");
        CHECK(tripi_pixel_state_utf8_state(px->pixel_state) == 2, "state 2 after 0xE6");

        float lg[257];
        CHECK(tripi_engine_logits(px, NULL, lg) == 0, "tripi_engine_logits on PixelLM");
        CHECK(isinf(lg[TRIPI_PIXEL_EOS_ID]) && lg[TRIPI_PIXEL_EOS_ID] < 0.0f,
              "EOS=256 MUST be -INF in UTF-8 state 2");
        CHECK(isinf(lg['A']) && lg['A'] < 0.0f, "ASCII lead byte MUST be -INF in UTF-8 state 2");
        CHECK(isfinite(lg[0x97]), "valid continuation byte 0x97 finite in state 2");

        /* Boost EOS=256 by +100.0f via logit_bias starting from incomplete lead byte 0xE6:
         * PixelLM MUST emit 2 valid UTF-8 continuation bytes to return to state 0 BEFORE stopping on EOS=256! */
        int32_t jp_prompt[1] = { 0xE6 };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 8;
        gp.temperature = 0.0f;
        gp.pld_policy  = TRIPI_POLICY_ON;
        gp.use_pld     = true;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, TRIPI_PIXEL_EOS_ID, 100.0f) == 0, "bias EOS");

        int32_t *ids = NULL; int n_ids = 0; TriPiGenStats st;
        CHECK(tripi_engine_generate_ids_opts(px, jp_prompt, 1, &gp, &opts, NULL, NULL,
                                             &ids, &n_ids, &st) == 0, "px jp eos bias");
        CHECK(n_ids == 2 && ids[0] >= 0x80 && ids[0] < 0xC0 && ids[1] >= 0x80 && ids[1] < 0xC0,
              "PixelLM MUST finish 3-byte UTF-8 sequence (2 cont bytes) before honoring EOS=256 (got n=%d: %x %x)",
              n_ids, n_ids > 0 ? ids[0] : -1, n_ids > 1 ? ids[1] : -1);
        CHECK(strcmp(st.finish_reason, "stop") == 0, "stopped cleanly on EOS in state 0");
        CHECK(px->pixel_model->generate_calls == 0, "routed through 257-way logits path, not native fast path");
        free(ids);
        tripi_req_opts_destroy(&opts);

        /* Outsider byte 'Z' wins via logit_bias in state 0 (both temp==0 and temp>0) */
        int32_t asc_prompt[2] = { 'H', 'i' };
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, 'Z', 30.0f) == 0, "bias Z");
        gp.max_new = 4; gp.temperature = 0.0f; gp.top_k = 4;
        CHECK(tripi_engine_generate_ids_opts(px, asc_prompt, 2, &gp, &opts, NULL, NULL,
                                             &ids, &n_ids, &st) == 0, "px bias Z");
        CHECK(n_ids == 4 && ids[0] == 'Z' && ids[3] == 'Z', "outsider byte 'Z' won in state 0");
        free(ids);

        /* Forced PixelLM logits failure returns real error before emitting any byte */
        px->pixel_model->fail_logits_after = 0;
        EmitCapture cap = {0};
        int rc = tripi_engine_generate_ids_opts(px, asc_prompt, 2, &gp, &opts, capture_cb, &cap,
                                                &ids, &n_ids, &st);
        CHECK(rc < 0 && cap.count == 0 && n_ids == 0 && strcmp(st.finish_reason, "error") == 0,
              "px forced logits error emits 0 bytes");
        tripi_req_opts_destroy(&opts);

        /* Native fast path (empty opts) preserves existing tripi_pixel_generate behavior & matches 257-way */
        px->pixel_model->generate_calls = 0;
        gp.max_new = 4; gp.temperature = 0.0f; gp.pld_policy = TRIPI_POLICY_OFF; gp.use_pld = false;
        int32_t *nat_ids = NULL; int n_nat = 0;
        CHECK(tripi_engine_generate_ids_opts(px, asc_prompt, 2, &gp, NULL, NULL, NULL,
                                             &nat_ids, &n_nat, NULL) == 0, "px native");
        CHECK(px->pixel_model->generate_calls == 1 && n_nat == 4, "native path preserved");

        /* Standard stochastic top_k==0 (temp=0.7, top_p=0.9, opts=NULL) MUST stay on NATIVE_SPECIAL
         * for PixelLM (native 257-class normalization & 64-way batching), while standard autoregressive
         * families (e.g. MoE) MUST route temp=0.7, top_k==0 to FULL_LOGITS! */
        {
            TriPiGenParams gp_stoch0;
            tripi_gen_params_default(&gp_stoch0);
            gp_stoch0.max_new = 4; gp_stoch0.temperature = 0.7f; gp_stoch0.top_k = 0; gp_stoch0.top_p = 0.9f;

            TriPiFamilyPhaseCaps px_caps;
            tripi_head_select_caps_from_engine(px, false, false, false, &px_caps);
            TriPiHeadSelectInput px_hin = { TRIPI_HEAD_PHASE_STEP, TRIPI_PIXEL_VOCAB_SIZE, &gp_stoch0, NULL, false, false, true };
            TriPiHeadSelectDecision px_hdec;
            CHECK(tripi_head_select_route(&px_caps, &px_hin, &px_hdec) == TRIPI_HEAD_ROUTE_NATIVE_SPECIAL,
                  "PixelLM temp=0.7 top_k=0 top_p=0.9 opts=NULL MUST stay NATIVE_SPECIAL (got %d)",
                  (int)px_hdec.route);

            px->pixel_model->generate_calls = 0;
            int32_t *st_ids = NULL; int n_st = 0;
            CHECK(tripi_engine_generate_ids_opts(px, asc_prompt, 2, &gp_stoch0, NULL, NULL, NULL,
                                                 &st_ids, &n_st, NULL) == 0 &&
                  px->pixel_model->generate_calls == 1,
                  "PixelLM stochastic top_k=0 executes native path");
            free(st_ids);

            TriPiFamilyPhaseCaps moe_caps;
            tripi_head_select_family_caps(TRIPI_FAMILY_MOE, "qwen3moe", &moe_caps);
            TriPiHeadSelectInput moe_hin = { TRIPI_HEAD_PHASE_STEP, E3_VOCAB, &gp_stoch0, NULL, false, false, true };
            TriPiHeadSelectDecision moe_hdec;
            CHECK(tripi_head_select_route(&moe_caps, &moe_hin, &moe_hdec) == TRIPI_HEAD_ROUTE_FULL_LOGITS,
                  "Standard autoregressive family temp=0.7 top_k=0 MUST route FULL_LOGITS");
        }

        /* TriPiScheduler PixelLM batching: pure 257-way logit_bias request (no 1ms stall, publishes
         * batched_steps/batched_tokens) AND mixed native (temp=0.7, top_k=0) + 257-way batch! */
        {
            TriPiSchedulerConfig scfg;
            tripi_scheduler_config_default(&scfg);
            scfg.force_batch_path = true;
            scfg.max_batch        = 4;
            TriPiScheduler *psched = tripi_scheduler_create(px, &scfg);
            CHECK(psched != NULL, "px sched");

            /* Pure 257-way logit_bias request in sched_step_pixellm_batch (n_run == 0, n_257_progressed > 0) */
            TriPiGenParams gp_b;
            tripi_gen_params_default(&gp_b);
            gp_b.max_new = 6; gp_b.temperature = 0.0f;
            TriPiReqOptions opts_b;
            tripi_req_opts_init_default(&opts_b);
            CHECK(tripi_req_opts_add_logit_bias(&opts_b, 'Q', 35.0f) == 0, "px sched bias Q");

            px->pixel_model->step_batch_calls = 0;
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = asc_prompt; sub.n_prompt = 2; sub.gp = gp_b; sub.opts = &opts_b;
            TriPiSchedReq *hb = tripi_scheduler_submit(psched, &sub);
            CHECK(hb != NULL, "submit px bias req");
            int32_t *out_b = NULL; int n_ob = 0; TriPiGenStats st_b;
            CHECK(tripi_sched_req_wait_done(hb, &out_b, &n_ob, &st_b) == 0, "wait px bias req");
            CHECK(n_ob == 6 && out_b[0] == 'Q' && out_b[5] == 'Q',
                  "scheduler PixelLM 257-way bias produced 6x 'Q' (got n=%d first=%d)",
                  n_ob, n_ob > 0 ? out_b[0] : -1);
            CHECK(px->pixel_model->step_batch_calls == 0, "pure 257-way bypassed native step_batch");
            TriPiSchedStats sstats1;
            tripi_scheduler_stats(psched, &sstats1);
            CHECK(sstats1.batched_steps >= 6u && sstats1.batched_tokens >= 6u,
                  "257-way batch stats published (steps=%llu toks=%llu)",
                  (unsigned long long)sstats1.batched_steps,
                  (unsigned long long)sstats1.batched_tokens);
            tripi_sched_req_release(hb);
            free(out_b);

            /* Mixed batch: native stochastic top_k=0 request + 257-way logit_bias request */
            TriPiGenParams gp_nat;
            tripi_gen_params_default(&gp_nat);
            gp_nat.max_new = 4; gp_nat.temperature = 0.7f; gp_nat.top_k = 0; gp_nat.top_p = 0.9f;
            TriPiSchedSubmit sub_nat;
            memset(&sub_nat, 0, sizeof(sub_nat));
            sub_nat.prompt_ids = asc_prompt; sub_nat.n_prompt = 2; sub_nat.gp = gp_nat; sub_nat.opts = NULL;

            TriPiSchedReq *h1 = tripi_scheduler_submit(psched, &sub_nat);
            TriPiSchedReq *h2 = tripi_scheduler_submit(psched, &sub);
            CHECK(h1 != NULL && h2 != NULL, "submit mixed px batch");
            int32_t *o1 = NULL, *o2 = NULL; int n1 = 0, n2 = 0;
            CHECK(tripi_sched_req_wait_done(h1, &o1, &n1, NULL) == 0 && n1 == 4, "mixed native req ok");
            CHECK(tripi_sched_req_wait_done(h2, &o2, &n2, NULL) == 0 && n2 == 6 && o2[0] == 'Q', "mixed 257 req ok");
            CHECK(px->pixel_model->step_batch_calls >= 1,
                  "native stochastic top_k=0 request stayed on tripi_pixel_step_batch (calls=%d)",
                  px->pixel_model->step_batch_calls);
            TriPiSchedStats sstats2;
            tripi_scheduler_stats(psched, &sstats2);
            CHECK(sstats2.batched_tokens >= sstats1.batched_tokens + 10u,
                  "mixed batch accounted both native & 257-way tokens (%llu -> %llu)",
                  (unsigned long long)sstats1.batched_tokens,
                  (unsigned long long)sstats2.batched_tokens);
            tripi_sched_req_release(h1);
            tripi_sched_req_release(h2);
            free(o1);
            free(o2);
            tripi_req_opts_destroy(&opts_b);
            tripi_scheduler_destroy(psched);
        }

        /* Compare against logprobs=true (forces 257-way logits path with zero transforms) -> exact byte parity! */
        TriPiReqOptions lp_opts;
        tripi_req_opts_init_default(&lp_opts);
        lp_opts.logprobs = true;
        int32_t *l257_ids = NULL; int n_l257 = 0;
        CHECK(tripi_engine_generate_ids_opts(px, asc_prompt, 2, &gp, &lp_opts, NULL, NULL,
                                             &l257_ids, &n_l257, NULL) == 0, "px 257 parity");
        CHECK(n_l257 == n_nat && memcmp(l257_ids, nat_ids, (size_t)n_nat * sizeof(int32_t)) == 0,
              "PixelLM 257-way logits path matches native byte generation bit-for-bit!");
        free(nat_ids);
        free(l257_ids);
        tripi_req_opts_destroy(&lp_opts);
        free_test_engine(px);
    }

    /* 7b: FLUNG pre-inference rejection naming both family and exact unsupported parameter */
    {
        TriPiEngine *fl = mk_test_engine(TRIPI_FAMILY_FLUNG, false, false);
        int32_t prompt[4] = { 1, 2, 3, 4 };

        /* Default FLUNG request (empty opts, repeat_penalty=1.0) AND standard stochastic
         * temp=0.3/0.7, top_k=0, top_p=0.9 (OpenAI/FLUNG native defaults) MUST succeed! */
        TriPiGenParams gp_def;
        tripi_gen_params_default(&gp_def);
        gp_def.max_new = 4;
        int32_t *ok_ids = NULL; int n_ok = 0;
        CHECK(tripi_engine_generate_ids_opts(fl, prompt, 4, &gp_def, NULL, NULL, NULL,
                                             &ok_ids, &n_ok, NULL) == 0 && fl->flung->generate_calls == 1,
              "default FLUNG request still works");
        free(ok_ids);
        fl->flung->generate_calls = 0;

        TriPiGenParams gp_fl_stoch = gp_def;
        gp_fl_stoch.temperature = 0.7f; gp_fl_stoch.top_k = 0; gp_fl_stoch.top_p = 0.9f;
        TriPiFamilyPhaseCaps fl_caps;
        tripi_head_select_caps_from_engine(fl, false, false, false, &fl_caps);
        TriPiHeadSelectInput fl_hin = { TRIPI_HEAD_PHASE_PREFILL, E3_VOCAB, &gp_fl_stoch, NULL, false, false, true };
        TriPiHeadSelectDecision fl_hdec;
        CHECK(tripi_head_select_route(&fl_caps, &fl_hin, &fl_hdec) == TRIPI_HEAD_ROUTE_NATIVE_SPECIAL,
              "FLUNG temp=0.7 top_k=0 top_p=0.9 opts=NULL MUST stay NATIVE_SPECIAL (got %d err='%s')",
              (int)fl_hdec.route, fl_hdec.error_msg);
        ok_ids = NULL; n_ok = 0;
        CHECK(tripi_engine_generate_ids_opts(fl, prompt, 4, &gp_fl_stoch, NULL, NULL, NULL,
                                             &ok_ids, &n_ok, NULL) == 0 && fl->flung->generate_calls == 1,
              "FLUNG stochastic temp=0.7 top_k=0 top_p=0.9 succeeds via native denoiser");
        free(ok_ids);
        fl->flung->generate_calls = 0;

        /* Test unsupported parameters one by one */
        const char *expect_params[6] = {
            "logit_bias", "presence_penalty", "frequency_penalty",
            "strict_constraint", "logprobs", "repeat_penalty"
        };
        for (int k = 0; k < 6; k++) {
            TriPiGenParams gp = gp_def;
            TriPiReqOptions opts;
            tripi_req_opts_init_default(&opts);
            if (k == 0) CHECK(tripi_req_opts_add_logit_bias(&opts, 5, 2.0f) == 0, "fl bias");
            if (k == 1) opts.presence_penalty = 0.5f;
            if (k == 2) opts.frequency_penalty = 0.5f;
            if (k == 3) CHECK(tripi_req_opts_set_constraint(&opts, TRIPI_CONSTRAINT_JSON_SCHEMA, "{}", 2u, true) == 0, "fl strict");
            if (k == 4) { opts.logprobs = true; opts.top_logprobs = 2; }
            if (k == 5) gp.repeat_penalty = 1.2f;

            EmitCapture cap = {0};
            TriPiGenStats st;
            int rc = tripi_engine_generate_ids_opts(fl, prompt, 4, &gp, &opts, capture_cb, &cap,
                                                    NULL, NULL, &st);
            CHECK(rc == TRIPI_OPS_ERR_UNSUPPORTED, "FLUNG must reject %s pre-inference (rc=%d)",
                  expect_params[k], rc);
            CHECK(fl->flung->generate_calls == 0 && cap.count == 0 &&
                  strcmp(st.finish_reason, "error") == 0,
                  "FLUNG rejected %s BEFORE running denoiser or emitting", expect_params[k]);
            char err[256] = {0};
            tripi_head_select_engine_last_error(fl, err, sizeof(err));
            CHECK(strstr(err, "flung") != NULL && strstr(err, expect_params[k]) != NULL,
                  "FLUNG error must name family & param '%s' (got: '%s')", expect_params[k], err);
            tripi_req_opts_destroy(&opts);
        }

        /* FLUNG direct logits & batch_topk return explicit TRIPI_OPS_ERR_UNSUPPORTED & clear stale buf */
        float fl_out[E3_VOCAB];
        fl_out[0] = 555.0f;
        CHECK(tripi_engine_logits(fl, fl->h_buf, fl_out) == TRIPI_OPS_ERR_UNSUPPORTED && fl_out[0] == 0.0f,
              "FLUNG tripi_engine_logits returns UNSUPPORTED & clears out");
        int32_t tids[4]; float tvals[4];
        TriPiHeadTopkReq tk = { 4, 1.0f, NULL, 0, tids, tvals, 99 };
        CHECK(tripi_engine_head_batch_topk(fl, fl->h_buf, 1, &tk) == TRIPI_OPS_ERR_UNSUPPORTED && tk.n_out == 0,
              "FLUNG head_batch_topk returns UNSUPPORTED & zeros n_out");

        /* Scheduler submit also rejects unsupported FLUNG combination before queuing */
        TriPiSchedulerConfig scfg;
        tripi_scheduler_config_default(&scfg);
        TriPiScheduler *fsched = tripi_scheduler_create(fl, &scfg);
        CHECK(fsched != NULL, "flung sched");
        TriPiReqOptions bad_fl;
        tripi_req_opts_init_default(&bad_fl);
        CHECK(tripi_req_opts_add_logit_bias(&bad_fl, 5, 1.0f) == 0, "bad fl bias");
        TriPiSchedSubmit fsub;
        memset(&fsub, 0, sizeof(fsub));
        fsub.prompt_ids = prompt; fsub.n_prompt = 4; fsub.gp = gp_def; fsub.opts = &bad_fl;
        CHECK(tripi_scheduler_submit(fsched, &fsub) == NULL, "scheduler rejects FLUNG + logit_bias");
        char ferr[256] = {0};
        tripi_head_select_engine_last_error(fl, ferr, sizeof(ferr));
        CHECK(strstr(ferr, "flung") != NULL && strstr(ferr, "logit_bias") != NULL,
              "scheduler rejection names flung + logit_bias: %s", ferr);
        tripi_req_opts_destroy(&bad_fl);
        tripi_scheduler_destroy(fsched);
        free_test_engine(fl);
    }

    printf("ok (7) PixelLM 257-way logits parity & UTF-8/EOS preservation + FLUNG pre-inference rejection\n");
}

/* ============================================================================
 * Suite 8: TSan Multi-Threaded Concurrency Stress
 * ============================================================================ */
typedef struct {
    TriPiEngine    *eng;
    TriPiScheduler *sched;
    int             tid;
} TsArg;

static void *ts_state_worker(void *arg) {
    TsArg *a = (TsArg *)arg;
    TriPiFamilyPhaseCaps caps;
    tripi_head_select_family_caps(TRIPI_FAMILY_MOE, "qwen3moe", &caps);
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new = 16;

    for (int i = 0; i < 200; i++) {
        (void)tripi_g4_logits_cache_stamp_eng(a->eng, -1, i, a->eng->h_buf);
        (void)tripi_g4_logits_cache_validate_eng(a->eng, -1, i, a->eng->h_buf);
        tripi_g4_logits_cache_invalidate_eng(a->eng, TRIPI_G4_INVAL_ROLLBACK);
        TriPiG4LogitsCache snap;
        (void)tripi_g4_logits_cache_snapshot_eng(a->eng, &snap);

        TriPiSpecGateInput sgin;
        memset(&sgin, 0, sizeof(sgin));
        sgin.requested_routes = TRIPI_SPEC_ROUTE_PLD;
        sgin.forced_on_routes = TRIPI_SPEC_ROUTE_PLD;
        sgin.max_new = 16;
        sgin.gp = &gp;
        TriPiSpecGateDecision sgdec;
        (void)tripi_spec_gate_caps(&caps, &sgin, &sgdec, NULL);
        tripi_head_select_engine_record_gate(a->eng, &sgin, &sgdec, 1.0);
        tripi_head_select_engine_record_fallback_cost(a->eng, 1, 0.5);
        TriPiSpecBypassStats bsnap;
        tripi_head_select_engine_bypass_stats(a->eng, &bsnap);

        char eb[64];
        snprintf(eb, sizeof(eb), "worker_%d_iter_%d", a->tid, i);
        tripi_head_select_engine_set_error(a->eng, eb);
        char rb[64];
        (void)tripi_head_select_engine_last_error(a->eng, rb, sizeof(rb));
    }

    /* Also submit concurrent mixed requests through scheduler */
    int32_t prompt[8] = { 3, 4, 5, 6, 7, 8, 9, 10 };
    for (int j = 0; j < 4; j++) {
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        if ((a->tid + j) & 1) CHECK(tripi_req_opts_add_logit_bias(&opts, E3_OUTSIDER, 20.0f) == 0, "ts bias");
        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids = prompt; sub.n_prompt = 8; sub.opts = &opts;
        tripi_gen_params_default(&sub.gp);
        sub.gp.max_new = 5;
        sub.gp.temperature = ((a->tid + j) % 3 == 0) ? 0.0f : 0.7f;
        sub.gp.top_k = 4;
        sub.gp.seed = (uint64_t)(100 + a->tid * 10 + j);
        TriPiSchedReq *r = tripi_scheduler_submit(a->sched, &sub);
        CHECK(r != NULL, "ts submit");
        int32_t *ids = NULL; int n = 0;
        CHECK(tripi_sched_req_wait_done(r, &ids, &n, NULL) == 0 && n == 5, "ts wait");
        if ((a->tid + j) & 1) {
            CHECK(ids[0] == E3_OUTSIDER, "ts biased outsider won");
        }
        free(ids);
        tripi_sched_req_release(r);
        tripi_req_opts_destroy(&opts);
    }
    return NULL;
}

static void test_tsan_concurrency(void) {
    TriPiEngine *moe = mk_test_engine(TRIPI_FAMILY_MOE, true, false);
    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 4;
    scfg.force_batch_path = true;
    TriPiScheduler *sched = tripi_scheduler_create(moe, &scfg);
    CHECK(sched != NULL, "tsan sched");

    pthread_t th[4];
    TsArg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].eng   = moe;
        args[i].sched = sched;
        args[i].tid   = i;
        CHECK(pthread_create(&th[i], NULL, ts_state_worker, &args[i]) == 0, "spawn %d", i);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(th[i], NULL) == 0, "join %d", i);
    }

    TriPiSpecBypassStats bsnap;
    tripi_head_select_engine_bypass_stats(moe, &bsnap);
    CHECK(bsnap.total_checks >= 800u && bsnap.fallback_plain_steps >= 800u,
          "concurrent stats intact (checks=%llu fb=%llu)",
          (unsigned long long)bsnap.total_checks, (unsigned long long)bsnap.fallback_plain_steps);

    tripi_scheduler_destroy(sched);
    free_test_engine(moe);
    printf("ok (8) TSan multi-threaded concurrency stress (4 workers x 200 ops + mixed scheduler batch)\n");
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    test_family_phase_capability_matrix();
    test_reference_transform_outside_topk_wins();
    test_parity_single_mixed_resumed();
    test_forced_logits_failure_auto_and_on();
    test_gemma4_cached_logits_identity_and_invalidation();
    test_spec_capability_gate_forced_on_and_counters();
    test_pixellm_257_and_flung_rejection();
    test_tsan_concurrency();
    printf("test_head_select_unit: ALL PASS (8 suites)\n");
    return 0;
}
