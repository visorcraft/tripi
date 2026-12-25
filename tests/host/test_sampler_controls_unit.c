/*
 * test_sampler_controls_unit.c - Host ASan+UBSan+LSan verification suite for E4:
 *   1. A4 legacy golden replay & exact Case B fallback preservation vs _ex exactness
 *   2. 10,000 randomized transform combinations (allow mask, repeat penalty + window,
 *      logit_bias, presence/frequency penalties, min_p, typical_p, top_p, top_k,
 *      greedy & sampled, unit-temp logprobs + top_logprobs) vs independent float64 ref
 *   3. Large nearly uniform vocabularies (V=4096, nucleus > 256, explicit k=300)
 *      & min_p enforcement in full-vocabulary final scan
 *   4. Top-k vs full-vocabulary exact token, draw_prob, and RNG-state parity
 *   5. Reconciled NaN, +Inf, -Inf, +/-0.0, and deterministic tie ordering between
 *      REAL eng_extract_topk_from_logits() (csrc/tripi_engine_c.c) and tripi_sampler.c,
 *      plus zero-mass, multi-+Inf, and all-masked handling
 *   6. Canonical transform order proof, disabled values, and strict invalid-input matrix
 *   7. End-to-end tripi_generate.c TriPiLogprobSink alignment through multi-token UTF-8
 *      buffering, single-token & split-UTF-8 stop stripping, EOS exclusion, callback
 *      cancellation, NULL/empty A4 parity, and per-slot seed reproducibility
 */
#define _GNU_SOURCE

#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_head_select.h"
#include "tripi_placement.h"
#include "tripi_registry.h"
#include "tripi_req_opts.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Minimal host stubs for linking real csrc/tripi_engine_c.c + csrc/tripi_generate.c
 * (exercises REAL eng_extract_topk_from_logits via synthetic TriPiEngine ops!)
 * ============================================================================ */

enum {
    E4_SYN_VOCAB = 32,
    E4_SYN_H     = 8,
    E4_TOK_EOS   = 0,
    E4_TOK_A     = 1,  /* "A" */
    E4_TOK_B     = 2,  /* "B" */
    E4_TOK_C     = 3,  /* "C" */
    E4_TOK_EMO_HI = 4, /* first 2 raw bytes of 😀: F0 9F (held in UTF-8 buffer) */
    E4_TOK_EMO_LO = 5, /* last 2 raw bytes of 😀:  98 80 (completes 😀) */
    E4_TOK_STOP  = 6,  /* "STOP" */
    E4_TOK_D     = 7,  /* "D" */
    E4_TOK_E     = 8,  /* "E" */
};

struct TriPiTokenizer {
    int32_t eos_id;
    int32_t vocab;
};

struct TriPiGemma4Runner { int dummy; };
struct TriPiPixelModel   { int dummy; };
struct TriPiPixelState   { int dummy; };
struct TriPiFlung        { int dummy; };
struct TriPiDrafter      { int dummy; };
struct TriPiZayaHeads    { int dummy; };

static const char *syn_tok_bytes(int32_t tid, size_t *out_len) {
    switch (tid) {
        case E4_TOK_A:      *out_len = 1u; return "A";
        case E4_TOK_B:      *out_len = 1u; return "B";
        case E4_TOK_C:      *out_len = 1u; return "C";
        case E4_TOK_EMO_HI: *out_len = 2u; return "\xF0\x9F";
        case E4_TOK_EMO_LO: *out_len = 2u; return "\x98\x80";
        case E4_TOK_STOP:   *out_len = 4u; return "STOP";
        case E4_TOK_D:      *out_len = 1u; return "D";
        case E4_TOK_E:      *out_len = 1u; return "E";
        default: {
            static char ch_pool[E4_SYN_VOCAB][2];
            if (tid > 0 && tid < E4_SYN_VOCAB) {
                ch_pool[tid][0] = (char)('a' + (tid % 26));
                ch_pool[tid][1] = '\0';
                *out_len = 1u;
                return ch_pool[tid];
            }
            *out_len = 0u;
            return "";
        }
    }
}

void tripi_sdec_init(TriPiStreamDecoder *d, const TriPiTokenizer *tok, bool skip_special) {
    if (!d) return;
    memset(d, 0, sizeof(*d));
    d->tok = tok;
    d->skip_special = skip_special;
}

/* Genuine UTF-8 buffering stream decoder matching real TriPiStreamDecoder behavior:
 * buffers incomplete lead bytes (e.g. E4_TOK_EMO_HI = F0 9F) and flushes the
 * complete UTF-8 codepoint (😀 = F0 9F 98 80) when E4_TOK_EMO_LO arrives! */
size_t tripi_sdec_push(TriPiStreamDecoder *d, int32_t token_id, char *out_buf, size_t out_cap) {
    if (!d || !out_buf || out_cap == 0u) return 0u;
    if (token_id == E4_TOK_EOS) return 0u;

    size_t blen = 0u;
    const char *bytes = syn_tok_bytes(token_id, &blen);
    if (blen == 0u) return 0u;

    size_t out_n = 0u;
    for (size_t i = 0; i < blen; i++) {
        if (d->pending_len < 4) {
            d->pending[d->pending_len++] = (uint8_t)bytes[i];
        }
        uint8_t c0 = d->pending[0];
        int need = 1;
        if (c0 < 0x80u) need = 1;
        else if (c0 >= 0xC2u && c0 <= 0xDFu) need = 2;
        else if (c0 >= 0xE0u && c0 <= 0xEFu) need = 3;
        else if (c0 >= 0xF0u && c0 <= 0xF4u) need = 4;
        else need = 1;

        if (d->pending_len >= need) {
            if (out_n + (size_t)need < out_cap) {
                memcpy(out_buf + out_n, d->pending, (size_t)need);
                out_n += (size_t)need;
            }
            d->pending_len = 0;
        }
    }
    if (out_n < out_cap) out_buf[out_n] = '\0';
    return out_n;
}

size_t tripi_sdec_finish(TriPiStreamDecoder *d, char *out_buf, size_t out_cap) {
    if (!d || !out_buf || out_cap == 0u) return 0u;
    if (d->pending_len > 0 && out_cap >= 4u) {
        d->pending_len = 0;
        memcpy(out_buf, "\xEF\xBF\xBD", 4u);
        return 3u;
    }
    return 0u;
}

bool tripi_tok_is_eos(const TriPiTokenizer *tok, int32_t id) { return id == (tok ? tok->eos_id : 0); }
int32_t tripi_tok_eos_id(const TriPiTokenizer *tok) { return tok ? tok->eos_id : 0; }
int32_t tripi_tok_eot_id(const TriPiTokenizer *tok) { return tok ? tok->eos_id : 0; }
int32_t tripi_tok_mask_id(const TriPiTokenizer *tok) { (void)tok; return -1; }
void tripi_tok_free(TriPiTokenizer *tok) { free(tok); }
const char *tripi_tok_default_template(const TriPiTokenizer *tok) { (void)tok; return "chatml"; }
TriPiTokenizer *tripi_tok_create_byte_identity(const char *a, int32_t e) { (void)a;(void)e; return NULL; }
TriPiTokenizer *tripi_tok_from_gguf(const TriPiGguf *g) { (void)g; return NULL; }
int32_t tripi_tok_vocab_size(const TriPiTokenizer *t) { return t ? t->vocab : 0; }
TriPiTokMode tripi_tok_mode(const TriPiTokenizer *t) { (void)t; return TRIPI_TOK_MODE_BPE; }
int32_t tripi_tok_bos_id(const TriPiTokenizer *t) { (void)t; return -1; }
int32_t tripi_tok_pad_id(const TriPiTokenizer *t) { (void)t; return -1; }
const char *tripi_tok_piece(const TriPiTokenizer *t, int32_t id, uint32_t *ol) {
    (void)t;
    size_t l = 0u;
    const char *p = syn_tok_bytes(id, &l);
    if (ol) *ol = (uint32_t)l;
    return p;
}
int tripi_tool_close_count(char c[16], size_t *cl, const char *p, size_t pl) {
    (void)c;(void)cl;(void)p;(void)pl; return 0;
}

/* Unused backend stubs required by tripi_engine_c.c + tripi_generate.c */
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
int  tripi_v4_dense_set_lora(TriPiV4Dense *d, const TriPiLoraSpec *s) { (void)d;(void)s; return 0; }
int  tripi_v4_dense_set_lora_scale(TriPiV4Dense *d, float s) { (void)d;(void)s; return 0; }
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
int32_t tripi_v4_moe_prefill(TriPiV4Moe *m, const int32_t *i, int n, int p, float *h, int d) { (void)m;(void)i;(void)n;(void)p;(void)h;(void)d; return 1; }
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
void tripi_v4_moe_head_batch_slice(TriPiV4Moe *m, const float *h, int mt, int r0, int r1, float *ov, int32_t *oi) { (void)m;(void)h;(void)mt;(void)r0;(void)r1;(void)ov;(void)oi; }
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
void tripi_v4_moe_run_cpu_exps_cur(TriPiV4Moe *m, int l, int c, const int32_t *ti, const float *tw, int lo, int hi) { (void)m;(void)l;(void)c;(void)ti;(void)tw;(void)lo;(void)hi; }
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
void tripi_zaya_heads_draft(TriPiZayaHeads *z, const float *h, int nd, int32_t t, float tp, float th, uint64_t *r, int32_t *od, float *op, double *tm, double *os) { (void)z;(void)h;(void)nd;(void)t;(void)tp;(void)th;(void)r;(void)od;(void)op;(void)tm;(void)os; }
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
void tripi_npu_moe_info(const TriPiNpuMoe *n, TriPiNpuMoeInfo *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_stats(const TriPiNpuMoe *n, TriPiNpuMoeStats *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_telemetry(const TriPiNpuMoe *n, TriPiNpuTelemetry *o) { (void)n; if (o) memset(o, 0, sizeof(*o)); }
void tripi_npu_moe_reset_stats(TriPiNpuMoe *n) { (void)n; }
int  tripi_bind_cix_ops(const char *d, TriPiCixOps *o, char *eb, size_t ec) { (void)d; if (o) memset(o, 0, sizeof(*o)); (void)eb;(void)ec; return -1; }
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
int  tripi_ggml_type_info(int32_t t, const char **on, uint32_t *be, uint32_t *bb) { (void)t; if (on) *on = "F32"; if (be) *be = 1; if (bb) *bb = 4; return 0; }
int  tripi_hash_gguf_model(const struct TriPiGguf *g, int full, char hex[TRIPI_SHA256_HEX]) { (void)g;(void)full; if (hex) memset(hex, 0, TRIPI_SHA256_HEX); return -1; }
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
 * Independent PRNG & Naive Float64 Reference Implementation (from E4 spec)
 * ============================================================================ */

static uint64_t ref_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double ref_u01(uint64_t *state) {
    return (double)(ref_splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
    int32_t id;
    float   val;
    double  prob;
    double  dev;
} RefCand;

static int ref_cmp_cand_desc(const void *pa, const void *pb) {
    const RefCand *a = (const RefCand *)pa;
    const RefCand *b = (const RefCand *)pb;
    if (tripi_sampler_cand_worse(a->val, a->id, b->val, b->id)) return 1;
    if (tripi_sampler_cand_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

static int ref_cmp_typ_asc(const void *pa, const void *pb) {
    const RefCand *a = (const RefCand *)pa;
    const RefCand *b = (const RefCand *)pb;
    if (a->dev < b->dev) return -1;
    if (a->dev > b->dev) return 1;
    return ref_cmp_cand_desc(pa, pb);
}

static float ref_clamp_lp(double lp) {
    if (isnan(lp)) return -INFINITY;
    if (lp > 0.0) lp = 0.0;
    float f = (float)lp;
    return (f == 0.0f) ? 0.0f : f;
}

/* Completely independent naive O(V log V) float64 reference for E4 sampler spec */
static int ref_sample_ex(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    uint64_t *rng_state,
    const int32_t *recent_ids,
    int n_recent,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
) {
    memset(out_res, 0, sizeof(*out_res));
    float *z = (float *)malloc((size_t)vocab * sizeof(float));
    uint8_t *allowed = (uint8_t *)malloc((size_t)vocab);
    int32_t *counts = (int32_t *)calloc((size_t)vocab, sizeof(int32_t));
    CHECK(z && allowed && counts, "ref alloc");

    const float temp      = (p && p->temperature > 1e-6f) ? p->temperature : 0.0f;
    const float rp        = (p && p->repeat_penalty > 1.0001f) ? p->repeat_penalty : 1.0f;
    int32_t     top_k     = (p && p->top_k > 0) ? p->top_k : 0;
    if (top_k >= vocab) top_k = 0;
    const float top_p     = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
    const float min_p     = (opts && opts->min_p > 0.0f) ? opts->min_p : 0.0f;
    const float typical_p = (opts && opts->typical_p > 0.0f && opts->typical_p < 1.0f) ? opts->typical_p : 1.0f;
    const float pres      = (opts && opts->presence_penalty != 0.0f) ? opts->presence_penalty : 0.0f;
    const float freq      = (opts && opts->frequency_penalty != 0.0f) ? opts->frequency_penalty : 0.0f;
    const int   win       = (opts && opts->penalty_window > 0) ? opts->penalty_window : 64;
    const bool  want_lp   = (opts && opts->logprobs);
    const int   top_lp    = want_lp ? opts->top_logprobs : 0;

    if (recent_ids && n_recent > 0) {
        int start = (n_recent > win) ? (n_recent - win) : 0;
        for (int i = start; i < n_recent; i++) {
            if (recent_ids[i] >= 0 && recent_ids[i] < vocab) counts[recent_ids[i]]++;
        }
    }

    int n_allowed = 0;
    for (int i = 0; i < vocab; i++) {
        /* 1. Allowed-token mask */
        if (allow_fn && !allow_fn((int32_t)i, allow_user)) {
            allowed[i] = 0u;
            z[i] = -INFINITY;
            continue;
        }
        allowed[i] = 1u;
        n_allowed++;
        float v = logits[i];
        if (!isnan(v)) {
            /* 2. Repeat penalty */
            if (counts[i] > 0 && rp > 1.0001f) {
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
            /* 3. Logit bias */
            if (opts && opts->logit_biases && opts->n_logit_biases > 0u) {
                for (size_t b = 0; b < opts->n_logit_biases; b++) {
                    if (opts->logit_biases[b].token_id == i) {
                        v += opts->logit_biases[b].bias;
                        break;
                    }
                }
            }
            /* 4. Presence & frequency penalties */
            if (counts[i] > 0 && (pres != 0.0f || freq != 0.0f)) {
                v -= pres + freq * (float)counts[i];
            }
        }
        z[i] = v;
    }

    if (n_allowed == 0) {
        free(counts); free(allowed); free(z);
        return -1;
    }

    RefCand *all = (RefCand *)calloc((size_t)n_allowed, sizeof(RefCand));
    CHECK(all != NULL, "ref alloc all");
    int na = 0;
    for (int i = 0; i < vocab; i++) {
        if (!allowed[i]) continue;
        all[na].id  = i;
        all[na].val = z[i];
        na++;
    }
    qsort(all, (size_t)na, sizeof(RefCand), ref_cmp_cand_desc);

    /* Independent unit-temp log-softmax over ALL allowed transformed tokens */
    double lse = 0.0;
    int n_pinf = 0;
    bool has_fin = false;
    float zmax = -INFINITY;
    for (int i = 0; i < na; i++) {
        if (isinf(all[i].val) && all[i].val > 0.0f) n_pinf++;
        else if (isfinite(all[i].val)) {
            if (!has_fin || all[i].val > zmax) { zmax = all[i].val; has_fin = true; }
        }
    }
    if (n_pinf == 0 && has_fin) {
        double s = 0.0;
        for (int i = 0; i < na; i++) {
            if (isfinite(all[i].val)) s += exp((double)all[i].val - (double)zmax);
        }
        lse = (double)zmax + log(s);
    }

    int32_t chosen_id = all[0].id;
    float draw_prob = 1.0f;

    if (temp <= 1e-6f) {
        chosen_id = all[0].id;
        draw_prob = 1.0f;
    } else if ((top_k == 0 || top_k >= na) && typical_p >= 1.0f && top_p >= 1.0f) {
        /* Documented full-vocab final scan (ascending ID order) with min_p */
        if (na == 1 || !isfinite(all[0].val)) {
            (void)ref_splitmix64(rng_state);
            chosen_id = all[0].id;
            draw_prob = 1.0f;
        } else {
            double inv_t = 1.0 / (double)temp;
            double full_sum = 0.0;
            for (int i = 0; i < vocab; i++) {
                if (!allowed[i] || !isfinite(z[i])) continue;
                double w = exp(((double)z[i] - (double)all[0].val) * inv_t);
                if (isfinite(w)) full_sum += w;
            }
            if (!(full_sum > 0.0) || !isfinite(full_sum)) {
                (void)ref_splitmix64(rng_state);
                chosen_id = all[0].id;
                draw_prob = 1.0f;
            } else {
                double inv_full = 1.0 / full_sum;
                double thresh = (double)min_p * inv_full;
                double kept_sum = 0.0;
                for (int i = 0; i < vocab; i++) {
                    if (!allowed[i] || !isfinite(z[i])) continue;
                    double w = exp(((double)z[i] - (double)all[0].val) * inv_t);
                    if (!isfinite(w)) continue;
                    if (min_p > 0.0f && i != all[0].id && (w * inv_full) < thresh) continue;
                    kept_sum += w;
                }
                double u = ref_u01(rng_state);
                double target = u * kept_sum;
                double run = 0.0;
                double cw = 1.0;
                chosen_id = all[0].id;
                for (int i = 0; i < vocab; i++) {
                    if (!allowed[i] || !isfinite(z[i])) continue;
                    double w = exp(((double)z[i] - (double)all[0].val) * inv_t);
                    if (!isfinite(w) || !(w > 0.0)) continue;
                    if (min_p > 0.0f && i != all[0].id && (w * inv_full) < thresh) continue;
                    chosen_id = i;
                    cw = w;
                    run += w;
                    if (run >= target) break;
                }
                draw_prob = (float)(cw / kept_sum);
            }
        }
    } else {
        /* Exact sorted pipeline: top_k -> temp-softmax -> min_p -> typical_p -> top_p -> draw */
        int nc = (top_k > 0 && top_k < na) ? top_k : na;
        RefCand *cur = (RefCand *)malloc((size_t)nc * sizeof(RefCand));
        CHECK(cur != NULL, "ref alloc cur");
        memcpy(cur, all, (size_t)nc * sizeof(RefCand));

        if (nc == 1 || !isfinite(cur[0].val)) {
            (void)ref_splitmix64(rng_state);
            chosen_id = cur[0].id;
            draw_prob = 1.0f;
        } else {
            double inv_t = 1.0 / (double)temp;
            double sum = 0.0;
            for (int i = 0; i < nc; i++) {
                double w = isfinite(cur[i].val) ? exp(((double)cur[i].val - (double)cur[0].val) * inv_t) : 0.0;
                if (!isfinite(w)) w = 0.0;
                cur[i].prob = w;
                sum += w;
            }
            if (!(sum > 0.0) || !isfinite(sum)) {
                (void)ref_splitmix64(rng_state);
                chosen_id = cur[0].id;
                draw_prob = 1.0f;
            } else {
                for (int i = 0; i < nc; i++) cur[i].prob /= sum;
                /* min_p */
                if (min_p > 0.0f && nc > 1) {
                    double thresh = (double)min_p * cur[0].prob;
                    int keep = 1;
                    while (keep < nc && cur[keep].prob >= thresh) keep++;
                    nc = keep;
                    double s2 = 0.0;
                    for (int i = 0; i < nc; i++) s2 += cur[i].prob;
                    for (int i = 0; i < nc; i++) cur[i].prob /= s2;
                }
                /* typical_p */
                if (typical_p > 0.0f && typical_p < 1.0f && nc > 1) {
                    double H = 0.0;
                    for (int i = 0; i < nc; i++) {
                        if (cur[i].prob > 0.0) H -= cur[i].prob * log(cur[i].prob);
                    }
                    for (int i = 0; i < nc; i++) {
                        cur[i].dev = (cur[i].prob > 0.0) ? fabs(-log(cur[i].prob) - H) : (double)INFINITY;
                    }
                    qsort(cur, (size_t)nc, sizeof(RefCand), ref_cmp_typ_asc);
                    double acc = 0.0;
                    int cut = nc;
                    for (int i = 0; i < nc; i++) {
                        acc += cur[i].prob;
                        if (acc >= (double)typical_p) { cut = i + 1; break; }
                    }
                    nc = cut;
                    if (nc > 1) qsort(cur, (size_t)nc, sizeof(RefCand), ref_cmp_cand_desc);
                    double s2 = 0.0;
                    for (int i = 0; i < nc; i++) s2 += cur[i].prob;
                    for (int i = 0; i < nc; i++) cur[i].prob /= s2;
                }
                /* top_p */
                if (top_p > 0.0f && top_p < 1.0f && nc > 1) {
                    double acc = 0.0;
                    int cut = nc;
                    for (int i = 0; i < nc; i++) {
                        acc += cur[i].prob;
                        if (acc >= (double)top_p) { cut = i + 1; break; }
                    }
                    nc = cut;
                }
                double csum = 0.0;
                for (int i = 0; i < nc; i++) csum += cur[i].prob;
                double u = ref_u01(rng_state);
                double target = u * csum;
                double run = 0.0;
                int idx = nc - 1;
                for (int i = 0; i < nc; i++) {
                    run += cur[i].prob;
                    if (run >= target) { idx = i; break; }
                }
                chosen_id = cur[idx].id;
                draw_prob = (float)(cur[idx].prob / csum);
            }
        }
        free(cur);
    }

    out_res->token_id  = chosen_id;
    out_res->draw_prob = draw_prob;
    if (want_lp) {
        out_res->has_logprobs = true;
        float cv = z[chosen_id];
        if (n_pinf > 0) {
            out_res->logprob = (isinf(cv) && cv > 0.0f)
                ? ((n_pinf == 1) ? 0.0f : ref_clamp_lp(-log((double)n_pinf))) : -INFINITY;
        } else if (has_fin && isfinite(cv)) {
            out_res->logprob = ref_clamp_lp((double)cv - lse);
        } else {
            out_res->logprob = -INFINITY;
        }
        int nalt = (top_lp < na) ? top_lp : na;
        out_res->n_top_logprobs = nalt;
        for (int k = 0; k < nalt; k++) {
            out_res->top_logprobs[k].token_id = all[k].id;
            float av = all[k].val;
            if (n_pinf > 0) {
                out_res->top_logprobs[k].logprob = (isinf(av) && av > 0.0f)
                    ? ((n_pinf == 1) ? 0.0f : ref_clamp_lp(-log((double)n_pinf))) : -INFINITY;
            } else if (has_fin && isfinite(av)) {
                out_res->top_logprobs[k].logprob = ref_clamp_lp((double)av - lse);
            } else {
                out_res->top_logprobs[k].logprob = -INFINITY;
            }
        }
    }

    free(all);
    free(counts);
    free(allowed);
    free(z);
    return 0;
}

typedef struct {
    const uint8_t *mask;
    int            vocab;
    int           *calls;
} MaskCtx;

static bool mask_allow_cb(int32_t token_id, void *user) {
    MaskCtx *m = (MaskCtx *)user;
    if (m->calls) (*m->calls)++;
    if (token_id < 0 || token_id >= m->vocab) return false;
    return m->mask[token_id] != 0u;
}

static bool always_false_allow(int32_t token_id, void *user) {
    (void)token_id; (void)user;
    return false;
}

static int lp_close(float a, float b, float tol) {
    if (isinf(a) && isinf(b) && ((a > 0) == (b > 0))) return 1;
    if (isnan(a) && isnan(b)) return 1;
    if (!isfinite(a) || !isfinite(b)) return 0;
    return fabsf(a - b) <= tol;
}

/* ============================================================================
 * Suite 1: A4 legacy golden replay (FORMAT_VERSION 1 text fixture, 137 cases)
 * ============================================================================ */
typedef struct { char name[64]; int vocab; float *vals; } A4Vec;
typedef struct { char name[64]; int n_top; int32_t *ids; float *vals; } A4TVec;
typedef struct { char name[64]; int n_rec; int32_t *ids; } A4Rec;

static float bits_to_f32(uint32_t u) { float x = 0.0f; memcpy(&x, &u, sizeof(x)); return x; }

static void test_a4_golden_replay(const char *golden_path) {
    FILE *f = fopen(golden_path, "rb");
    CHECK(f != NULL, "cannot open A4 golden file: %s", golden_path);
    CHECK(fseek(f, 0, SEEK_END) == 0, "fseek end");
    long fsz = ftell(f);
    CHECK(fsz > 0, "empty golden file");
    rewind(f);
    char *text = (char *)malloc((size_t)fsz + 1u);
    CHECK(text != NULL, "alloc text");
    CHECK(fread(text, 1, (size_t)fsz, f) == (size_t)fsz, "fread golden");
    text[fsz] = '\0';
    fclose(f);

    A4Vec  vecs[32];  int n_vecs  = 0;
    A4TVec tvecs[16]; int n_tvecs = 0;
    A4Rec  recs[24];  int n_recs  = 0;
    memset(vecs,  0, sizeof(vecs));
    memset(tvecs, 0, sizeof(tvecs));
    memset(recs,  0, sizeof(recs));

    int n_cases = 0;
    int exp_cases = 0;
    const char *p = text;
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t llen = nl ? (size_t)(nl - p) : strlen(p);
        if (llen > 0u && p[llen - 1u] == '\r') llen--;
        const char *next_p = nl ? (nl + 1) : (p + strlen(p));
        if (llen == 0u || p[0] == '#') { p = next_p; continue; }

        char *line = (char *)malloc(llen + 1u);
        CHECK(line != NULL, "alloc line");
        memcpy(line, p, llen);
        line[llen] = '\0';

        if (strncmp(line, "COUNTS ", 7) == 0) {
            int ev = 0, et = 0, er = 0;
            CHECK(sscanf(line + 7, "%d %d %d %d", &ev, &et, &er, &exp_cases) == 4, "bad COUNTS");
        } else if (strncmp(line, "VEC ", 4) == 0) {
            char *sv = NULL, *tk = strtok_r(line + 4, " ", &sv);
            CHECK(tk && n_vecs < 32, "VEC overflow");
            A4Vec *v = &vecs[n_vecs++];
            snprintf(v->name, sizeof(v->name), "%s", tk);
            tk = strtok_r(NULL, " ", &sv);
            v->vocab = atoi(tk);
            v->vals = (float *)malloc((size_t)v->vocab * sizeof(float));
            CHECK(v->vals != NULL, "alloc vec");
            for (int i = 0; i < v->vocab; i++) {
                tk = strtok_r(NULL, " ", &sv);
                v->vals[i] = bits_to_f32((uint32_t)strtoul(tk, NULL, 16));
            }
        } else if (strncmp(line, "TOPK_VEC ", 9) == 0) {
            char *sv = NULL, *tk = strtok_r(line + 9, " ", &sv);
            CHECK(tk && n_tvecs < 16, "TOPK_VEC overflow");
            A4TVec *tv = &tvecs[n_tvecs++];
            snprintf(tv->name, sizeof(tv->name), "%s", tk);
            tk = strtok_r(NULL, " ", &sv);
            tv->n_top = atoi(tk);
            tv->ids  = (int32_t *)malloc((size_t)tv->n_top * sizeof(int32_t));
            tv->vals = (float *)malloc((size_t)tv->n_top * sizeof(float));
            CHECK(tv->ids && tv->vals, "alloc tvec");
            for (int i = 0; i < tv->n_top; i++) {
                tk = strtok_r(NULL, " ", &sv);
                char *col = strchr(tk, ':');
                CHECK(col != NULL, "bad TOPK_VEC pair");
                *col = '\0';
                tv->ids[i]  = (int32_t)strtol(tk, NULL, 10);
                tv->vals[i] = bits_to_f32((uint32_t)strtoul(col + 1, NULL, 16));
            }
        } else if (strncmp(line, "REC ", 4) == 0) {
            char *sv = NULL, *tk = strtok_r(line + 4, " ", &sv);
            CHECK(tk && n_recs < 24, "REC overflow");
            A4Rec *r = &recs[n_recs++];
            snprintf(r->name, sizeof(r->name), "%s", tk);
            tk = strtok_r(NULL, " ", &sv);
            r->n_rec = atoi(tk);
            if (r->n_rec > 0) {
                r->ids = (int32_t *)malloc((size_t)r->n_rec * sizeof(int32_t));
                CHECK(r->ids != NULL, "alloc rec");
                for (int i = 0; i < r->n_rec; i++) {
                    tk = strtok_r(NULL, " ", &sv);
                    r->ids[i] = (int32_t)strtol(tk, NULL, 10);
                }
            }
        } else if (strncmp(line, "CASE ", 5) == 0) {
            char cid[64], kstr[16], vname[64], rname[64];
            int vocab = 0, pnull = 0, rnull = 0, uses_expf = 0, cg = 0, csv = 0;
            uint32_t tb = 0, tpb = 0, rpb = 0, ctb = 0, ctpb = 0, crpb = 0;
            int32_t topk = 0, ctopk = 0, exp_tok = 0;
            unsigned long long seed = 0, rng_in = 0, exp_rng = 0;
            int nscan = sscanf(
                line + 5,
                "%63s %15s %63s %63s %d %d %d %x %d %x %x %llx %llx %d => %x %d %x %x %d %d %d %llx",
                cid, kstr, vname, rname, &vocab, &pnull, &rnull,
                &tb, &topk, &tpb, &rpb, &seed, &rng_in, &uses_expf,
                &ctb, &ctopk, &ctpb, &crpb, &cg, &csv, &exp_tok, &exp_rng);
            CHECK(nscan == 22, "bad CASE line (%d): %s", nscan, line);

            TriPiGenParams gp;
            memset(&gp, 0, sizeof(gp));
            gp.temperature    = bits_to_f32(tb);
            gp.top_k          = topk;
            gp.top_p          = bits_to_f32(tpb);
            gp.repeat_penalty = bits_to_f32(rpb);
            gp.seed           = (uint64_t)seed;
            const TriPiGenParams *pgp = pnull ? NULL : &gp;

            uint64_t rng = (uint64_t)rng_in;
            uint64_t *prng = rnull ? NULL : &rng;
            int32_t got_tok = -1;

            if (strcmp(kstr, "TOPK") == 0) {
                const A4TVec *tv = NULL;
                for (int i = 0; i < n_tvecs; i++) if (strcmp(tvecs[i].name, vname) == 0) tv = &tvecs[i];
                CHECK(tv != NULL, "missing tvec %s", vname);
                got_tok = tripi_engine_sample_topk(tv->ids, tv->vals, tv->n_top, vocab, pgp, prng);
            } else {
                const A4Vec *v = NULL;
                for (int i = 0; i < n_vecs; i++) if (strcmp(vecs[i].name, vname) == 0) v = &vecs[i];
                CHECK(v != NULL && v->vocab == vocab, "missing vec %s", vname);
                const A4Rec *r = NULL;
                for (int i = 0; i < n_recs; i++) if (strcmp(recs[i].name, rname) == 0) r = &recs[i];
                got_tok = tripi_engine_sample(v->vals, vocab, pgp, prng,
                                              r ? r->ids : NULL, r ? r->n_rec : 0);
            }
            uint64_t got_rng = rnull ? (uint64_t)rng_in : rng;
            CHECK(got_tok == exp_tok && got_rng == (uint64_t)exp_rng,
                  "A4 golden %s mismatch: got=(%d,0x%llx) exp=(%d,0x%llx)",
                  cid, got_tok, (unsigned long long)got_rng, exp_tok, exp_rng);
            n_cases++;
        }
        free(line);
        p = next_p;
    }
    CHECK(n_cases == 137 && n_cases == exp_cases, "expected 137 A4 golden cases (got %d/%d)", n_cases, exp_cases);

    for (int i = 0; i < n_vecs; i++) free(vecs[i].vals);
    for (int i = 0; i < n_tvecs; i++) { free(tvecs[i].ids); free(tvecs[i].vals); }
    for (int i = 0; i < n_recs; i++) free(recs[i].ids);
    free(text);
    printf("  [PASS] Suite 1: A4 legacy golden replay (%d/137 byte- & RNG-identical)\n", n_cases);
}

/* ============================================================================
 * Suite 2: 10,000 randomized transform combinations vs independent float64 ref
 * ============================================================================ */
static void test_10k_randomized_reference_parity(void) {
    uint64_t meta_rng = 0xE45A119200010000ULL;
    const int vocabs[] = { 1, 2, 7, 17, 64, 128, 257, 512 };
    const float temps[] = { 0.0f, 0.0f, 0.3f, 0.7f, 1.0f, 1.6f };
    const float min_ps[] = { 0.0f, 0.0f, 0.02f, 0.10f, 0.35f, 1.0f };
    const float typ_ps[] = { 1.0f, 1.0f, 0.0f, 0.25f, 0.65f, 0.90f };
    const float top_ps[] = { 1.0f, 1.0f, 0.20f, 0.60f, 0.95f };
    const int32_t top_ks[] = { 0, 0, 1, 5, 40, 256, 300 };
    const float rps[] = { 1.0f, 1.0f, 1.15f, 1.45f };
    const int32_t wins[] = { 0, 1, 8, 64, 128 };

    int distinct_draw_vs_lp_checks = 0;

    for (int trial = 0; trial < 10000; trial++) {
        int V = vocabs[ref_splitmix64(&meta_rng) % (sizeof(vocabs) / sizeof(vocabs[0]))];
        float logits[512];
        for (int i = 0; i < V; i++) {
            /* Deterministic well-spread finite logits avoiding exact 1-ULP boundary ties */
            double u = ref_u01(&meta_rng);
            logits[i] = (float)(-4.0 + 8.0 * u);
        }
        /* Occasionally inject exact ties to stress tie-breaking */
        if ((trial % 13) == 0 && V >= 4) {
            logits[1] = logits[0];
            logits[V - 1] = logits[0];
        }

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature    = temps[ref_splitmix64(&meta_rng) % (sizeof(temps) / sizeof(temps[0]))];
        gp.top_k          = top_ks[ref_splitmix64(&meta_rng) % (sizeof(top_ks) / sizeof(top_ks[0]))];
        gp.top_p          = top_ps[ref_splitmix64(&meta_rng) % (sizeof(top_ps) / sizeof(top_ps[0]))];
        gp.repeat_penalty = rps[ref_splitmix64(&meta_rng) % (sizeof(rps) / sizeof(rps[0]))];

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.min_p          = min_ps[ref_splitmix64(&meta_rng) % (sizeof(min_ps) / sizeof(min_ps[0]))];
        opts.typical_p      = typ_ps[ref_splitmix64(&meta_rng) % (sizeof(typ_ps) / sizeof(typ_ps[0]))];
        opts.penalty_window = wins[ref_splitmix64(&meta_rng) % (sizeof(wins) / sizeof(wins[0]))];

        if ((ref_splitmix64(&meta_rng) & 3u) != 0u) {
            opts.presence_penalty = (float)(-2.0 + 4.0 * ref_u01(&meta_rng));
        }
        if ((ref_splitmix64(&meta_rng) & 3u) != 0u) {
            opts.frequency_penalty = (float)(-2.0 + 4.0 * ref_u01(&meta_rng));
        }

        /* Random unique logit biases (intentionally unsorted before calling _ex to test canonicalization) */
        TriPiLogitBias biases[16];
        uint8_t used_b[512];
        memset(used_b, 0, (size_t)V);
        int nb = (int)(ref_splitmix64(&meta_rng) % 10u);
        if (nb > V) nb = V;
        int actual_nb = 0;
        for (int b = 0; b < nb; b++) {
            int32_t tid = (int32_t)(ref_splitmix64(&meta_rng) % (uint64_t)V);
            if (used_b[tid]) continue;
            used_b[tid] = 1u;
            biases[actual_nb].token_id = tid;
            biases[actual_nb].bias     = (float)(-12.0 + 24.0 * ref_u01(&meta_rng));
            actual_nb++;
        }
        if (actual_nb > 0) {
            opts.logit_biases   = biases;
            opts.n_logit_biases = (size_t)actual_nb;
        }

        /* Random recent history (lengths 0..150 to exercise window clamping <64 and >64) */
        int32_t recent[150];
        int n_rec = (int)(ref_splitmix64(&meta_rng) % 151u);
        for (int r = 0; r < n_rec; r++) {
            recent[r] = (int32_t)(ref_splitmix64(&meta_rng) % (uint64_t)V);
        }

        /* Optional allowed-token mask (always leaving >= 1 token allowed) */
        uint8_t mask[512];
        bool use_mask = ((ref_splitmix64(&meta_rng) % 4u) == 0u);
        int mask_calls = 0;
        MaskCtx mctx = { .mask = mask, .vocab = V, .calls = &mask_calls };
        if (use_mask) {
            int allowed_cnt = 0;
            for (int i = 0; i < V; i++) {
                mask[i] = ((ref_splitmix64(&meta_rng) % 3u) != 0u) ? 1u : 0u;
                allowed_cnt += mask[i];
            }
            if (allowed_cnt == 0) mask[ref_splitmix64(&meta_rng) % (uint64_t)V] = 1u;
        }

        /* Logprobs on ~75% of trials with top_logprobs in 0..20 */
        opts.logprobs = ((ref_splitmix64(&meta_rng) & 3u) != 0u);
        opts.top_logprobs = opts.logprobs ? (int32_t)(ref_splitmix64(&meta_rng) % 21u) : 0;

        uint64_t seed = ref_splitmix64(&meta_rng);
        uint64_t rng_sut = seed;
        uint64_t rng_ref = seed;
        TriPiSampleResult res_sut, res_ref;

        int rc_sut = tripi_engine_sample_ex(logits, V, &gp, &opts, &rng_sut,
                                            n_rec > 0 ? recent : NULL, n_rec,
                                            use_mask ? mask_allow_cb : NULL,
                                            use_mask ? &mctx : NULL, &res_sut);
        int rc_ref = ref_sample_ex(logits, V, &gp, &opts, &rng_ref,
                                   n_rec > 0 ? recent : NULL, n_rec,
                                   use_mask ? mask_allow_cb : NULL,
                                   use_mask ? &mctx : NULL, &res_ref);
        CHECK(rc_sut == 0 && rc_ref == 0, "trial %d failed: sut=%d ref=%d", trial, rc_sut, rc_ref);
        if (use_mask) {
            /* Mask callback must be invoked once per token in SUT (plus once per token in ref -> 2*V) */
            CHECK(mask_calls == 2 * V, "trial %d mask_calls=%d expected %d", trial, mask_calls, 2 * V);
            CHECK(mask[res_sut.token_id] != 0u, "trial %d sampled disallowed token %d", trial, res_sut.token_id);
        }

        CHECK(rng_sut == rng_ref, "trial %d rng mismatch: sut=0x%llx ref=0x%llx",
              trial, (unsigned long long)rng_sut, (unsigned long long)rng_ref);
        CHECK(res_sut.token_id == res_ref.token_id,
              "trial %d token mismatch (V=%d T=%.2f k=%d top_p=%.2f min_p=%.2f typ=%.2f): sut=%d ref=%d",
              trial, V, (double)gp.temperature, gp.top_k, (double)gp.top_p,
              (double)opts.min_p, (double)opts.typical_p, res_sut.token_id, res_ref.token_id);
        CHECK(lp_close(res_sut.draw_prob, res_ref.draw_prob, 2e-5f),
              "trial %d draw_prob mismatch: sut=%.7f ref=%.7f",
              trial, (double)res_sut.draw_prob, (double)res_ref.draw_prob);
        CHECK(res_sut.has_logprobs == res_ref.has_logprobs, "trial %d has_logprobs mismatch", trial);

        if (opts.logprobs) {
            CHECK(lp_close(res_sut.logprob, res_ref.logprob, 2e-5f),
                  "trial %d logprob mismatch: sut=%.7f ref=%.7f",
                  trial, (double)res_sut.logprob, (double)res_ref.logprob);
            CHECK(res_sut.n_top_logprobs == res_ref.n_top_logprobs,
                  "trial %d n_top_logprobs mismatch: sut=%d ref=%d",
                  trial, res_sut.n_top_logprobs, res_ref.n_top_logprobs);
            for (int k = 0; k < res_sut.n_top_logprobs; k++) {
                CHECK(res_sut.top_logprobs[k].token_id == res_ref.top_logprobs[k].token_id,
                      "trial %d alt[%d] id mismatch: sut=%d ref=%d",
                      trial, k, res_sut.top_logprobs[k].token_id, res_ref.top_logprobs[k].token_id);
                CHECK(lp_close(res_sut.top_logprobs[k].logprob, res_ref.top_logprobs[k].logprob, 2e-5f),
                      "trial %d alt[%d] lp mismatch: sut=%.7f ref=%.7f",
                      trial, k, (double)res_sut.top_logprobs[k].logprob,
                      (double)res_ref.top_logprobs[k].logprob);
                if (k > 0) {
                    CHECK(res_sut.top_logprobs[k - 1].logprob >= res_sut.top_logprobs[k].logprob - 1e-6f,
                          "trial %d top_logprobs not monotonic desc", trial);
                }
            }
            /* Greedy output MUST report true unit-temp logprob (< 0 when ref_lp < -1e-3) while draw_prob == 1.0 */
            if (gp.temperature <= 1e-6f && res_ref.logprob < -1e-3f) {
                CHECK(res_sut.draw_prob == 1.0f && res_sut.logprob < -1e-3f,
                      "trial %d greedy draw_prob=%.4f vs unit-temp logprob=%.4f must stay distinct",
                      trial, (double)res_sut.draw_prob, (double)res_sut.logprob);
                distinct_draw_vs_lp_checks++;
            }
        }
        /* Do not free stack-backed opts.logit_biases */
        opts.logit_biases = NULL;
        opts.n_logit_biases = 0u;
    }

    CHECK(distinct_draw_vs_lp_checks > 500, "expected >500 greedy draw_prob vs logprob checks");
    printf("  [PASS] Suite 2: 10,000 randomized transform combinations matched float64 reference 100%% (greedy distinct checks=%d)\n",
           distinct_draw_vs_lp_checks);
}

/* ============================================================================
 * Suite 3: Large nearly uniform V=4096 (nucleus > 256, k=300, min_p final scan, Case B)
 * ============================================================================ */
static void test_large_uniform_and_case_b(void) {
    const int V = 4096;
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    int32_t *all_ids = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    float *all_vals = (float *)malloc((size_t)V * sizeof(float));
    CHECK(logits && all_ids && all_vals, "alloc V=4096");

    /* Strictly decreasing nearly uniform logits: rank i == token_id i.
     * Step is 1e-5 so top-2048 tokens contain ~50.3% mass (nucleus ~ 2036 > 256!). */
    for (int i = 0; i < V; i++) {
        logits[i]   = 1.0f - 1e-5f * (float)i;
        all_ids[i]  = i;
        all_vals[i] = logits[i];
    }

    /* Compute exact nucleus cutoff for top_p = 0.5 at T = 1.0 */
    double full_sum = 0.0;
    for (int i = 0; i < V; i++) full_sum += exp((double)logits[i] - (double)logits[0]);
    double acc = 0.0;
    int exact_nuc = V;
    for (int i = 0; i < V; i++) {
        acc += exp((double)logits[i] - (double)logits[0]) / full_sum;
        if (acc >= 0.5) { exact_nuc = i + 1; break; }
    }
    CHECK(exact_nuc > 1500 && exact_nuc < 2200, "unexpected exact_nuc=%d", exact_nuc);

    /* 3a. tripi_engine_sample_ex: exact nucleus beyond 256 (ZERO out-of-nucleus draws, >0 in [256..exact_nuc-1]) */
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.temperature = 1.0f;
    gp.top_k       = 0;
    gp.top_p       = 0.5f;

    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);
    opts.logprobs = true;
    opts.top_logprobs = 5;

    int ex_above_256 = 0;
    int leg_outside_nuc = 0;
    for (int s = 0; s < 500; s++) {
        uint64_t rng_ex = 0x100000ULL + (uint64_t)s * 97ULL;
        TriPiSampleResult res;
        CHECK(tripi_engine_sample_ex(logits, V, &gp, &opts, &rng_ex, NULL, 0, NULL, NULL, &res) == 0,
              "sample_ex V=4096 top_p=0.5");
        CHECK(res.token_id >= 0 && res.token_id < exact_nuc,
              "sample_ex violated exact nucleus >256: tok=%d >= exact_nuc=%d", res.token_id, exact_nuc);
        if (res.token_id >= 256) ex_above_256++;

        /* Verify legacy tripi_engine_sample preserves documented Case B fallback (draws outside exact_nuc) */
        uint64_t rng_leg = 0x100000ULL + (uint64_t)s * 97ULL;
        int32_t leg_tok = tripi_engine_sample(logits, V, &gp, &rng_leg, NULL, 0);
        if (leg_tok >= exact_nuc) leg_outside_nuc++;
    }
    CHECK(ex_above_256 > 300, "expected >300 exact draws in [256..%d), got %d", exact_nuc, ex_above_256);
    CHECK(leg_outside_nuc > 150, "expected legacy Case B fallback draws >= %d, got %d", exact_nuc, leg_outside_nuc);

    /* 3b. Explicit large top_k = 300 (> 256) in both sample_ex and sample_topk_ex */
    gp.top_k = 300;
    gp.top_p = 1.0f;
    opts.logprobs = false;
    opts.top_logprobs = 0;
    int hits_256_299 = 0;
    for (int s = 0; s < 600; s++) {
        uint64_t r1 = 0x55550000ULL + (uint64_t)s * 131ULL;
        uint64_t r2 = r1;
        TriPiSampleResult a, b;
        CHECK(tripi_engine_sample_ex(logits, V, &gp, &opts, &r1, NULL, 0, NULL, NULL, &a) == 0, "k=300 full");
        CHECK(tripi_engine_sample_topk_ex(all_ids, all_vals, 300, V, &gp, &opts, &r2, &b) == 0, "k=300 topk");
        CHECK(a.token_id >= 0 && a.token_id < 300, "k=300 OOB tok=%d", a.token_id);
        CHECK(a.token_id == b.token_id && r1 == r2 && lp_close(a.draw_prob, b.draw_prob, 1e-6f),
              "k=300 full vs topk mismatch");
        if (a.token_id >= 256) hits_256_299++;
    }
    CHECK(hits_256_299 > 30, "expected hits in ranks [256..299], got %d", hits_256_299);

    /* 3c. min_p strictly enforced inside full-vocab final scan (top_k=0, top_p=1.0, typical_p=1.0) */
    for (int i = 0; i < V; i++) {
        logits[i] = (i < 10) ? 5.0f : 3.0f; /* exp(-2) = 0.1353 < min_p=0.5, so ONLY 0..9 may survive! */
    }
    gp.top_k = 0;
    gp.top_p = 1.0f;
    opts.min_p = 0.5f;
    opts.typical_p = 1.0f;
    int seen_low10 = 0;
    for (int s = 0; s < 1000; s++) {
        uint64_t r = 0x99990000ULL + (uint64_t)s * 37ULL;
        TriPiSampleResult res;
        CHECK(tripi_engine_sample_ex(logits, V, &gp, &opts, &r, NULL, 0, NULL, NULL, &res) == 0, "min_p scan");
        CHECK(res.token_id >= 0 && res.token_id < 10,
              "min_p final scan leaked tail token %d (expected 0..9 only)", res.token_id);
        seen_low10 |= (1 << res.token_id);
        CHECK(lp_close(res.draw_prob, 0.1f, 1e-5f), "min_p final scan draw_prob=%.6f != 0.1", (double)res.draw_prob);
    }
    CHECK(seen_low10 == 0x3FF, "all 10 surviving tokens should be hit across 1000 draws");

    free(all_vals);
    free(all_ids);
    free(logits);
    printf("  [PASS] Suite 3: Large V=4096 (exact_nuc=%d, ex>=256:%d, legacy CaseB>=nuc:%d, k=300>=256:%d, min_p final scan strict)\n",
           exact_nuc, ex_above_256, leg_outside_nuc, hits_256_299);
}

/* ============================================================================
 * Suite 4: Top-k vs Full RNG & Token Parity across k={1,5,40,256,300} + filters
 * ============================================================================ */
static void test_topk_vs_full_rng_parity(void) {
    const int V = 512;
    float logits[512];
    uint64_t gen_rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < V; i++) {
        logits[i] = (float)(-3.0 + 6.0 * ref_u01(&gen_rng));
    }
    /* Inject exact ties in top region */
    logits[12] = 4.5f;
    logits[4]  = 4.5f;
    logits[99] = 4.5f;

    RefCand sorted[512];
    for (int i = 0; i < V; i++) { sorted[i].id = i; sorted[i].val = logits[i]; }
    qsort(sorted, (size_t)V, sizeof(RefCand), ref_cmp_cand_desc);
    int32_t s_ids[512];
    float   s_vals[512];
    for (int i = 0; i < V; i++) { s_ids[i] = sorted[i].id; s_vals[i] = sorted[i].val; }

    const int ks[] = { 1, 5, 40, 256, 300 };
    const float mps[] = { 0.0f, 0.05f, 0.25f };
    const float tps[] = { 1.0f, 0.7f };
    const float pps[] = { 1.0f, 0.85f };
    int checked = 0;

    for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
        for (size_t mi = 0; mi < sizeof(mps) / sizeof(mps[0]); mi++) {
            for (size_t ti = 0; ti < sizeof(tps) / sizeof(tps[0]); ti++) {
                for (size_t pi = 0; pi < sizeof(pps) / sizeof(pps[0]); pi++) {
                    TriPiGenParams gp;
                    tripi_gen_params_default(&gp);
                    gp.temperature = 0.8f;
                    gp.top_k       = ks[ki];
                    gp.top_p       = pps[pi];

                    TriPiReqOptions opts;
                    tripi_req_opts_init_default(&opts);
                    opts.min_p     = mps[mi];
                    opts.typical_p = tps[ti];

                    for (int s = 0; s < 5; s++) {
                        uint64_t r_full = 0x1111222233334444ULL + (uint64_t)(checked * 19 + s);
                        uint64_t r_topk = r_full;
                        TriPiSampleResult rf, rt;
                        CHECK(tripi_engine_sample_ex(logits, V, &gp, &opts, &r_full,
                                                     NULL, 0, NULL, NULL, &rf) == 0, "full ok");
                        CHECK(tripi_engine_sample_topk_ex(s_ids, s_vals, ks[ki], V, &gp, &opts,
                                                          &r_topk, &rt) == 0, "topk ok");
                        CHECK(rf.token_id == rt.token_id && r_full == r_topk &&
                              lp_close(rf.draw_prob, rt.draw_prob, 1e-6f),
                              "topk vs full parity fail (k=%d min_p=%.2f typ=%.2f top_p=%.2f)",
                              ks[ki], (double)mps[mi], (double)tps[ti], (double)pps[pi]);
                        checked++;
                    }
                }
            }
        }
    }

    /* Verify tripi_engine_sample_topk_ex rejects pre-ranking transforms when n_top < vocab without mutating RNG */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.8f;
        TriPiReqOptions bad;
        tripi_req_opts_init_default(&bad);
        bad.presence_penalty = 0.5f;
        uint64_t rng = 0xABCDEF0123456789ULL;
        TriPiSampleResult res;
        CHECK(tripi_engine_sample_topk_ex(s_ids, s_vals, 40, V, &gp, &bad, &rng, &res) != 0,
              "topk_ex must reject presence_penalty on truncated slice");
        CHECK(rng == 0xABCDEF0123456789ULL, "rejected topk_ex must not mutate RNG");
    }

    printf("  [PASS] Suite 4: Top-k vs full-vocab exact RNG/token/draw_prob parity (%d configs)\n", checked);
}

/* ============================================================================
 * Suite 5: Reconciled NaN / +Inf / -Inf / +/-0.0 / ties between REAL
 *          eng_extract_topk_from_logits() (csrc/tripi_engine_c.c) and sampler
 * ============================================================================ */
typedef struct {
    const float *row;
    int          vocab;
} RowEngineCtx;

static int row_ops_logits(void *ctx, const float *h, float *out_logits) {
    (void)h;
    RowEngineCtx *r = (RowEngineCtx *)ctx;
    memcpy(out_logits, r->row, (size_t)r->vocab * sizeof(float));
    return TRIPI_OPS_OK;
}

static void test_reconciled_nan_inf_ties_and_zero_mass(void) {
    const int V = 16;
    const float neg_zero = -0.0f;
    const float pos_zero = +0.0f;
    const float qnan     = NAN;
    const float nnan     = -NAN;
    const float pinf     = INFINITY;
    const float ninf     = -INFINITY;

    /* Adversarial logit vector exercising every IEEE-754 class and tie order:
     * Expected strict canonical order:
     *   +Inf: id 4, id 11
     *   +2.5: id 2, id 9
     *   +/-0: id 1 (-0.0), id 6 (+0.0), id 14 (-0.0)
     *   -3.0: id 5, id 13
     *   -Inf: id 0, id 8, id 15
     *   NaN:  id 3, id 7, id 10, id 12 */
    const float adv_row[16] = {
        ninf, neg_zero, 2.5f, qnan, pinf, -3.0f, pos_zero, nnan,
        ninf, 2.5f, qnan, pinf, nnan, -3.0f, neg_zero, ninf
    };
    const int32_t exp_order[16] = {
        4, 11, 2, 9, 1, 6, 14, 5, 13, 0, 8, 15, 3, 7, 10, 12
    };

    /* Build REAL synthetic TriPiEngine to invoke REAL tripi_engine_head_batch_topk
     * -> REAL eng_extract_topk_from_logits() & eng_topk_sort_desc() in csrc/tripi_engine_c.c! */
    RowEngineCtx rctx = { .row = adv_row, .vocab = V };
    TriPiArchDescriptor desc;
    memset(&desc, 0, sizeof(desc));
    desc.name = "e4-row-syn";
    desc.family = TRIPI_FAMILY_DENSE;
    desc.caps = TRIPI_CAP_LOGITS | TRIPI_CAP_SYNTHETIC;
    desc.ops.logits = row_ops_logits;

    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family = TRIPI_FAMILY_DENSE;
    snprintf(info.arch, sizeof(info.arch), "e4-row-syn");
    info.H = E4_SYN_H;
    info.vocab = V;
    info.tmax = 64;

    TriPiEngine *eng = tripi_engine_create_synthetic(&desc, &rctx, &info, NULL);
    CHECK(eng != NULL, "create synthetic row engine");

    float dummy_h[E4_SYN_H] = {0};

    /* Test k = 1, 4, 8, 12, 16 through REAL eng_extract_topk_from_logits */
    const int ks[] = { 1, 4, 8, 12, 16 };
    for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
        int32_t out_ids[16];
        float   out_vals[16];
        TriPiHeadTopkReq req;
        memset(&req, 0, sizeof(req));
        req.top_k          = ks[ki];
        req.repeat_penalty = 1.0f;
        req.out_ids        = out_ids;
        req.out_vals       = out_vals;
        CHECK(tripi_engine_head_batch_topk(eng, dummy_h, 1, &req) == 0, "head_batch_topk k=%d", ks[ki]);
        CHECK(req.n_out == ks[ki], "head_batch_topk n_out=%d != %d", req.n_out, ks[ki]);
        for (int i = 0; i < ks[ki]; i++) {
            CHECK(out_ids[i] == exp_order[i],
                  "eng_extract_topk_from_logits k=%d pos=%d got id=%d exp=%d",
                  ks[ki], i, out_ids[i], exp_order[i]);
        }
    }

    /* Compare REAL eng_extract_topk_from_logits with repeat_penalty=2.0 on NaN/+Inf/-Inf/0.0/finite */
    {
        const int32_t rec[5] = { 2, 3, 4, 0, 1 }; /* 2(+2.5->+1.25), 3(NaN->NaN), 4(+Inf->+Inf), 0(-Inf->-Inf), 1(-0->-0) */
        int32_t out_ids[16];
        float   out_vals[16];
        TriPiHeadTopkReq req;
        memset(&req, 0, sizeof(req));
        req.top_k          = 16;
        req.repeat_penalty = 2.0f;
        req.recent_ids     = rec;
        req.n_recent       = 5;
        req.out_ids        = out_ids;
        req.out_vals       = out_vals;
        CHECK(tripi_engine_head_batch_topk(eng, dummy_h, 1, &req) == 0, "head_batch_topk rp=2.0");

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature    = 0.0f;
        gp.repeat_penalty = 2.0f;
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.logprobs     = true;
        opts.top_logprobs = 16;
        TriPiSampleResult sres;
        uint64_t rng = 77ULL;
        CHECK(tripi_engine_sample_ex(adv_row, V, &gp, &opts, &rng, rec, 5, NULL, NULL, &sres) == 0,
              "sample_ex adv_row rp=2.0");
        CHECK(sres.token_id == out_ids[0] && sres.token_id == 4, "top winner must be +Inf id 4");
        /* After rp=2.0 on id 2, id 9 (+2.5) must rank ahead of id 2 (+1.25) in BOTH! */
        CHECK(out_ids[2] == 9 && out_ids[3] == 2, "eng_extract_topk rp=2 order: 9 before 2");
        for (int i = 0; i < 16; i++) {
            CHECK(out_ids[i] == sres.top_logprobs[i].token_id,
                  "reconciled order mismatch at rank %d: eng_topk=%d sampler=%d",
                  i, out_ids[i], sres.top_logprobs[i].token_id);
        }
        /* Two +Inf tokens (4 and 11) -> exact limiting logprob == -ln(2), others -Inf */
        CHECK(lp_close(sres.logprob, (float)(-log(2.0)), 1e-5f),
              "multi-+Inf logprob=%.6f != -ln(2)", (double)sres.logprob);
        CHECK(lp_close(sres.top_logprobs[0].logprob, (float)(-log(2.0)), 1e-5f) &&
              lp_close(sres.top_logprobs[1].logprob, (float)(-log(2.0)), 1e-5f) &&
              isinf(sres.top_logprobs[2].logprob) && sres.top_logprobs[2].logprob < 0.0f,
              "multi-+Inf top_logprobs mismatch");
    }

    /* Zero-mass rows: all -Inf, all NaN, mixed -Inf+NaN */
    {
        float all_ninf[8], all_nan[8], mix_zm[8];
        for (int i = 0; i < 8; i++) {
            all_ninf[i] = -INFINITY;
            all_nan[i]  = NAN;
            mix_zm[i]   = (i == 3 || i == 6) ? -INFINITY : NAN;
        }
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.logprobs     = true;
        opts.top_logprobs = 4;

        for (int mode = 0; mode < 2; mode++) {
            gp.temperature = (mode == 0) ? 0.0f : 0.8f;
            uint64_t r1 = 101ULL, r2 = 102ULL, r3 = 103ULL;
            TriPiSampleResult res1, res2, res3;
            CHECK(tripi_engine_sample_ex(all_ninf, 8, &gp, &opts, &r1, NULL, 0, NULL, NULL, &res1) == 0, "all -Inf");
            CHECK(tripi_engine_sample_ex(all_nan,  8, &gp, &opts, &r2, NULL, 0, NULL, NULL, &res2) == 0, "all NaN");
            CHECK(tripi_engine_sample_ex(mix_zm,   8, &gp, &opts, &r3, NULL, 0, NULL, NULL, &res3) == 0, "mix -Inf/NaN");
            CHECK(res1.token_id == 0 && isinf(res1.logprob) && res1.logprob < 0.0f && res1.draw_prob == 1.0f,
                  "all -Inf deterministic fallback to id 0");
            CHECK(res2.token_id == 0 && isinf(res2.logprob) && res2.logprob < 0.0f && res2.draw_prob == 1.0f,
                  "all NaN deterministic fallback to id 0");
            /* -Inf strictly beats NaN, so lowest -Inf id (3) must win! */
            CHECK(res3.token_id == 3 && res3.top_logprobs[0].token_id == 3 && res3.top_logprobs[1].token_id == 6,
                  "mixed -Inf/NaN must rank -Inf (3, 6) ahead of NaN");
            if (mode == 0) {
                CHECK(r1 == 101ULL && r2 == 102ULL && r3 == 103ULL, "greedy zero-mass must not draw RNG");
            } else {
                CHECK(r1 != 101ULL && r2 != 102ULL && r3 != 103ULL, "sampled zero-mass consumes 1 RNG draw");
            }
        }

        /* Single +Inf -> logprob == 0.0f */
        float one_pinf[4] = { 1.0f, 5.0f, INFINITY, -2.0f };
        gp.temperature = 0.7f;
        uint64_t r = 55ULL;
        TriPiSampleResult res;
        CHECK(tripi_engine_sample_ex(one_pinf, 4, &gp, &opts, &r, NULL, 0, NULL, NULL, &res) == 0, "single +Inf");
        CHECK(res.token_id == 2 && res.logprob == 0.0f && res.draw_prob == 1.0f, "single +Inf exact logprob=0");

        /* All tokens masked out -> returns -1 WITHOUT mutating RNG */
        uint64_t r_mask = 0xDEADBEEFCAFEBABEULL;
        CHECK(tripi_engine_sample_ex(one_pinf, 4, &gp, &opts, &r_mask, NULL, 0, always_false_allow, NULL, &res) == -1,
              "all-masked must return -1");
        CHECK(r_mask == 0xDEADBEEFCAFEBABEULL, "all-masked must not mutate RNG");
    }

    tripi_engine_destroy(eng);
    printf("  [PASS] Suite 5: Reconciled NaN/+Inf/-Inf/+/-0.0/ties (REAL eng_extract_topk_from_logits == sampler) + zero-mass + all-masked\n");
}

/* ============================================================================
 * Suite 6: Canonical transform order proof, disabled values, invalid rejections
 * ============================================================================ */
static void test_transform_order_disabled_and_invalid_matrix(void) {
    /* 6a. Exact pre-ranking transform order proof:
     *   token 0: raw=+2.0, in recent x2, repeat_penalty=2.0, bias=+3.0, pres=0.5, freq=0.25
     *   Canonical order (repeat -> bias -> pres/freq): (2.0 / 2.0) + 3.0 - (0.5 + 0.5) = 3.0
     *   Wrong order (bias -> repeat -> pres/freq):     (2.0 + 3.0) / 2.0 - 1.0 = 1.5
     *   token 1: raw=2.2 (untouched) -> token 0 (3.0) MUST beat token 1 (2.2)! */
    {
        const float logits[4] = { 2.0f, 2.2f, -5.0f, -5.0f };
        const int32_t rec[2] = { 0, 0 };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.0f;
        gp.repeat_penalty = 2.0f;

        TriPiLogitBias b[1] = { { 0, 3.0f } };
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.logit_biases      = b;
        opts.n_logit_biases    = 1u;
        opts.presence_penalty  = 0.5f;
        opts.frequency_penalty = 0.25f;
        opts.logprobs          = true;
        opts.top_logprobs      = 2;

        TriPiSampleResult res;
        uint64_t rng = 1ULL;
        CHECK(tripi_engine_sample_ex(logits, 4, &gp, &opts, &rng, rec, 2, NULL, NULL, &res) == 0, "order proof");
        CHECK(res.token_id == 0, "canonical order requires token 0 (z=3.0) > token 1 (z=2.2)");
        double lse = log(exp(3.0) + exp(2.2) + 2.0 * exp(-5.0));
        CHECK(lp_close(res.logprob, (float)(3.0 - lse), 1e-5f),
              "canonical order logprob=%.6f != %.6f", (double)res.logprob, 3.0 - lse);
        CHECK(lp_close(res.top_logprobs[1].logprob, (float)(2.2 - lse), 1e-5f), "alt[1] logprob exact");
    }

    /* 6b. typical_p deterministic tie-breaking: identical probabilities -> identical dev=0 ->
     *     higher logit (tied) -> lower token_id wins first! */
    {
        const float uniform4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 1.0f;
        gp.top_k       = 0;
        gp.top_p       = 1.0f;
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.typical_p = 0.24f; /* keeps strictly 1 token (0.25 >= 0.24) -> must be lowest ID 0! */
        for (int s = 0; s < 50; s++) {
            uint64_t r = 1000ULL + (uint64_t)s;
            TriPiSampleResult res;
            CHECK(tripi_engine_sample_ex(uniform4, 4, &gp, &opts, &r, NULL, 0, NULL, NULL, &res) == 0, "typ tie");
            CHECK(res.token_id == 0 && res.draw_prob == 1.0f, "typical_p tie must pick id 0");
        }
    }

    /* 6c. Disabled values are exact no-ops */
    {
        const float lg[8] = { 0.1f, 1.5f, -0.3f, 2.1f, 0.8f, -1.0f, 0.4f, 1.9f };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.7f;
        gp.top_k       = 5;
        gp.top_p       = 0.9f;
        gp.repeat_penalty = 1.0f;

        TriPiReqOptions opt_def, opt_dis;
        tripi_req_opts_init_default(&opt_def);
        tripi_req_opts_init_default(&opt_dis);
        opt_dis.min_p             = 0.0f;
        opt_dis.typical_p         = 0.0f; /* 0.0 == off */
        opt_dis.presence_penalty  = 0.0f;
        opt_dis.frequency_penalty = 0.0f;
        opt_dis.penalty_window    = 0;

        uint64_t r0 = 777ULL, r1 = 777ULL, r2 = 777ULL;
        TriPiSampleResult a, b, c;
        CHECK(tripi_engine_sample_ex(lg, 8, &gp, NULL,     &r0, NULL, 0, NULL, NULL, &a) == 0, "NULL opts");
        CHECK(tripi_engine_sample_ex(lg, 8, &gp, &opt_def, &r1, NULL, 0, NULL, NULL, &b) == 0, "default opts");
        CHECK(tripi_engine_sample_ex(lg, 8, &gp, &opt_dis, &r2, NULL, 0, NULL, NULL, &c) == 0, "disabled opts");
        CHECK(a.token_id == b.token_id && b.token_id == c.token_id &&
              r0 == r1 && r1 == r2 &&
              a.draw_prob == b.draw_prob && b.draw_prob == c.draw_prob,
              "disabled values must be exact no-ops");
    }

    /* 6d. Exhaustive invalid input rejection matrix (zero RNG mutation on every rejection!) */
    {
        const float lg[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.8f;
        TriPiSampleResult res;
        const uint64_t sentinel = 0x123456789ABCDEF0ULL;

        #define EXPECT_REJECT(p_ptr, o_ptr, rec_ptr, nrec) do { \
            uint64_t _r = sentinel; \
            CHECK(tripi_engine_sample_ex(lg, 8, (p_ptr), (o_ptr), &_r, (rec_ptr), (nrec), NULL, NULL, &res) == -1, \
                  "expected rejection at line %d", __LINE__); \
            CHECK(_r == sentinel, "RNG mutated on rejected call at line %d", __LINE__); \
        } while (0)

        /* Non-finite gen params */
        { TriPiGenParams bp = gp; bp.temperature = NAN; EXPECT_REJECT(&bp, NULL, NULL, 0); }
        { TriPiGenParams bp = gp; bp.top_p = INFINITY;  EXPECT_REJECT(&bp, NULL, NULL, 0); }
        { TriPiGenParams bp = gp; bp.repeat_penalty = -INFINITY; EXPECT_REJECT(&bp, NULL, NULL, 0); }

        /* Bad recent args */
        EXPECT_REJECT(&gp, NULL, NULL, 1);
        EXPECT_REJECT(&gp, NULL, NULL, -1);

        /* Bad min_p, typical_p, presence, frequency, penalty_window, logprobs */
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.min_p = -0.01f; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.min_p = 1.01f;  EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.min_p = NAN;    EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.typical_p = -0.1f; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.typical_p = 1.1f;  EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.typical_p = INFINITY; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.presence_penalty = -2.01f; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.presence_penalty = 2.01f;  EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.presence_penalty = NAN;    EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.frequency_penalty = -2.5f; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.frequency_penalty = 2.5f;  EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.penalty_window = -1;       EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.penalty_window = TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW + 1; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.top_logprobs = 1;          EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.logprobs = true; bo.top_logprobs = 21; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.logprobs = true; bo.top_logprobs = -1; EXPECT_REJECT(&gp, &bo, NULL, 0); }

        /* Bad logit_bias: pointer/count mismatch, OOB/negative ID, duplicate ID, out-of-range/NaN bias, >300 */
        { TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.n_logit_biases = 1u; bo.logit_biases = NULL; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiLogitBias b1[1] = {{0, 1.0f}}; TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.n_logit_biases = 0u; bo.logit_biases = b1; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiLogitBias b1[1] = {{-1, 1.0f}}; TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.n_logit_biases = 1u; bo.logit_biases = b1; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiLogitBias b1[1] = {{8, 1.0f}};  TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.n_logit_biases = 1u; bo.logit_biases = b1; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiLogitBias b2[3] = {{5, 1.0f}, {2, -1.0f}, {5, 2.0f}}; TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.n_logit_biases = 3u; bo.logit_biases = b2; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiLogitBias b1[1] = {{1, 100.01f}}; TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.n_logit_biases = 1u; bo.logit_biases = b1; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiLogitBias b1[1] = {{1, -100.01f}}; TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.n_logit_biases = 1u; bo.logit_biases = b1; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiLogitBias b1[1] = {{1, NAN}}; TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.n_logit_biases = 1u; bo.logit_biases = b1; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        { TriPiLogitBias b1[1] = {{1, INFINITY}}; TriPiReqOptions bo; tripi_req_opts_init_default(&bo); bo.n_logit_biases = 1u; bo.logit_biases = b1; EXPECT_REJECT(&gp, &bo, NULL, 0); }
        {
            TriPiLogitBias b301[301];
            for (int i = 0; i < 301; i++) { b301[i].token_id = i % 8; b301[i].bias = 0.5f; }
            TriPiReqOptions bo; tripi_req_opts_init_default(&bo);
            bo.n_logit_biases = 301u; bo.logit_biases = b301;
            EXPECT_REJECT(&gp, &bo, NULL, 0);
        }

        /* Also verify 300 unique biases succeeds on vocab=512 */
        {
            float lg512[512];
            for (int i = 0; i < 512; i++) lg512[i] = 0.0f;
            TriPiLogitBias b300[300];
            for (int i = 0; i < 300; i++) { b300[i].token_id = 400 - i; b300[i].bias = (i == 150) ? 10.0f : -1.0f; }
            TriPiReqOptions ok300;
            tripi_req_opts_init_default(&ok300);
            ok300.n_logit_biases = 300u;
            ok300.logit_biases   = b300;
            TriPiGenParams gp0 = gp; gp0.temperature = 0.0f;
            uint64_t r = 1ULL;
            CHECK(tripi_engine_sample_ex(lg512, 512, &gp0, &ok300, &r, NULL, 0, NULL, NULL, &res) == 0,
                  "300 unique biases must succeed");
            CHECK(res.token_id == 250, "300 unique biases winner must be token 250 (400-150)");
        }
        #undef EXPECT_REJECT
    }

    printf("  [PASS] Suite 6: Canonical transform order, typical_p ties, disabled no-ops, and full rejection matrix\n");
}

/* ============================================================================
 * Suite 7: End-to-end tripi_generate.c TriPiLogprobSink alignment
 *          (UTF-8 buffering, stop stripping, EOS, cancel, NULL parity, per-slot seeds)
 * ============================================================================ */
typedef struct {
    int32_t scripted[16];
    int     n_scripted;
    int     step;
    bool    stochastic_mode;
    uint64_t state;
} GenTestCtx;

static void gen_ops_reset(void *c) {
    GenTestCtx *g = (GenTestCtx *)c;
    g->step = 0;
    g->state = 0x1122334455667788ULL;
}

static void gen_fill_logits(const GenTestCtx *g, float out[E4_SYN_VOCAB]) {
    if (!g->stochastic_mode) {
        int32_t target = (g->step < g->n_scripted) ? g->scripted[g->step] : E4_TOK_EOS;
        for (int i = 0; i < E4_SYN_VOCAB; i++) out[i] = -2.0f + 0.05f * (float)i;
        out[target] = 8.0f;
    } else {
        out[0] = -10.0f; /* suppress EOS */
        for (int i = 1; i < E4_SYN_VOCAB; i++) {
            uint64_t h = g->state ^ ((uint64_t)(uint32_t)(i + 1) * 0x9e3779b97f4a7c15ULL);
            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
            double u = (double)(h & 0xFFFFFFULL) / (double)0x1000000ULL;
            out[i] = (float)(-1.0 + 3.5 * u);
        }
    }
}

static int gen_ops_prefill(void *c, const int32_t *ids, const float *em, int n, int pos0,
                           bool dh, float *oh, int32_t *ot) {
    (void)em; (void)pos0;
    GenTestCtx *g = (GenTestCtx *)c;
    g->step = 0;
    g->state = 0x1122334455667788ULL;
    for (int i = 0; i < n; i++) g->state = g->state * 1315423911ULL + (uint64_t)(uint32_t)(ids[i] + 7);
    if (oh) {
        memset(oh, 0, E4_SYN_H * sizeof(float));
        oh[0] = (float)g->step;
    }
    if (ot) {
        float lg[E4_SYN_VOCAB];
        gen_fill_logits(g, lg);
        int best = 0;
        for (int i = 1; i < E4_SYN_VOCAB; i++) if (lg[i] > lg[best]) best = i;
        *ot = dh ? best : -1;
    }
    return TRIPI_OPS_OK;
}

static int gen_ops_step(void *c, int32_t tok, int pos, float *oh, int32_t *ot) {
    GenTestCtx *g = (GenTestCtx *)c;
    g->step++;
    g->state = g->state * 6364136223846793005ULL + (uint64_t)(uint32_t)(tok + 13) + (uint64_t)pos;
    if (oh) {
        memset(oh, 0, E4_SYN_H * sizeof(float));
        oh[0] = (float)g->step;
    }
    if (ot) {
        float lg[E4_SYN_VOCAB];
        gen_fill_logits(g, lg);
        int best = 0;
        for (int i = 1; i < E4_SYN_VOCAB; i++) if (lg[i] > lg[best]) best = i;
        *ot = best;
    }
    return TRIPI_OPS_OK;
}

static int gen_ops_body_step(void *c, int32_t tok, int pos, float *oh) {
    return gen_ops_step(c, tok, pos, oh, NULL);
}

static int gen_ops_logits(void *c, const float *h, float *out_logits) {
    (void)h;
    gen_fill_logits((const GenTestCtx *)c, out_logits);
    return TRIPI_OPS_OK;
}

typedef struct {
    char    stream[256];
    size_t  stream_len;
    int     n_tok_cbs;
} StreamRec;

static int rec_tok_cb(int32_t tid, const char *piece, size_t len, void *user) {
    (void)tid;
    StreamRec *sr = (StreamRec *)user;
    if (len > 0u && sr->stream_len + len < sizeof(sr->stream)) {
        memcpy(sr->stream + sr->stream_len, piece, len);
        sr->stream_len += len;
        sr->stream[sr->stream_len] = '\0';
    }
    sr->n_tok_cbs++;
    return 0;
}

typedef struct {
    int32_t ids[32];
    char    bytes[32][16];
    size_t  lens[32];
    float   logprobs[32];
    float   draw_probs[32];
    int32_t n_alts[32];
    int32_t alt0_ids[32];
    float   alt0_lps[32];
    int     count;
    int     cancel_after;
} SinkRec;

static int rec_lp_sink(const TriPiTokenLogprob *ev, void *user) {
    SinkRec *r = (SinkRec *)user;
    if (r->count < 32) {
        int i = r->count;
        r->ids[i]        = ev->token_id;
        r->lens[i]       = ev->utf8_len;
        if (ev->utf8_len > 0u && ev->utf8_len < sizeof(r->bytes[i]) && ev->utf8_bytes) {
            memcpy(r->bytes[i], ev->utf8_bytes, ev->utf8_len);
        }
        r->bytes[i][ev->utf8_len < 15u ? ev->utf8_len : 15u] = '\0';
        r->logprobs[i]   = ev->logprob;
        r->draw_probs[i] = ev->draw_prob;
        r->n_alts[i]     = ev->n_top_alternatives;
        if (ev->n_top_alternatives > 0 && ev->top_alternatives) {
            r->alt0_ids[i] = ev->top_alternatives[0].token_id;
            r->alt0_lps[i] = ev->top_alternatives[0].logprob;
        }
    }
    r->count++;
    if (r->cancel_after > 0 && r->count >= r->cancel_after) return 1;
    return 0;
}

static void test_generate_logprob_sink_and_reproducibility(void) {
    GenTestCtx gctx;
    memset(&gctx, 0, sizeof(gctx));

    TriPiArchDescriptor desc;
    memset(&desc, 0, sizeof(desc));
    desc.name = "e4-gen-syn";
    desc.family = TRIPI_FAMILY_DENSE;
    desc.caps = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_LOGITS | TRIPI_CAP_SYNTHETIC;
    desc.ops.reset     = gen_ops_reset;
    desc.ops.prefill   = gen_ops_prefill;
    desc.ops.step      = gen_ops_step;
    desc.ops.body_step = gen_ops_body_step;
    desc.ops.logits    = gen_ops_logits;

    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family = TRIPI_FAMILY_DENSE;
    snprintf(info.arch, sizeof(info.arch), "e4-gen-syn");
    info.H = E4_SYN_H;
    info.vocab = E4_SYN_VOCAB;
    info.tmax = 128;

    TriPiTokenizer *tok = (TriPiTokenizer *)calloc(1, sizeof(TriPiTokenizer));
    CHECK(tok != NULL, "alloc tok");
    tok->eos_id = E4_TOK_EOS;
    tok->vocab  = E4_SYN_VOCAB;

    TriPiEngine *eng = tripi_engine_create_synthetic(&desc, &gctx, &info, NULL);
    CHECK(eng != NULL, "create synthetic gen engine");
    eng->tok = tok;

    const int32_t prompt[2] = { E4_TOK_A, E4_TOK_B };

    /* 7a. Multi-token UTF-8 buffering + EOS exclusion:
     *     [A, EMO_HI(F0 9F), EMO_LO(98 80), B, EOS] -> stream == "A😀B", sink gets 4 tokens (no EOS!),
     *     and concatenating sink byte pieces == "A😀B" with exact logprobs! */
    {
        gctx.stochastic_mode = false;
        gctx.scripted[0] = E4_TOK_A;
        gctx.scripted[1] = E4_TOK_EMO_HI;
        gctx.scripted[2] = E4_TOK_EMO_LO;
        gctx.scripted[3] = E4_TOK_B;
        gctx.scripted[4] = E4_TOK_EOS;
        gctx.n_scripted  = 5;

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 8;
        gp.temperature = 0.0f;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.logprobs          = true;
        opts.top_logprobs      = 3;
        SinkRec srec;
        memset(&srec, 0, sizeof(srec));
        opts.logprob_sink      = rec_lp_sink;
        opts.logprob_sink_user = &srec;

        StreamRec trec;
        memset(&trec, 0, sizeof(trec));
        int32_t *out_ids = NULL;
        int out_n = 0;
        TriPiGenStats st;

        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 2, &gp, &opts,
                                             rec_tok_cb, &trec, &out_ids, &out_n, &st) == 0,
              "7a generate_ids_opts");
        CHECK(strcmp(trec.stream, "A\xF0\x9F\x98\x80" "B") == 0,
              "7a stream text mismatch: '%s'", trec.stream);
        CHECK(out_n == 5 && out_ids[4] == E4_TOK_EOS && srec.count == 4,
              "7a expected 5 raw IDs (incl. EOS) & 4 logprob events (EOS excluded), got out_n=%d sink=%d",
              out_n, srec.count);
        CHECK(srec.ids[0] == E4_TOK_A && srec.ids[1] == E4_TOK_EMO_HI &&
              srec.ids[2] == E4_TOK_EMO_LO && srec.ids[3] == E4_TOK_B,
              "7a sink token IDs order mismatch");
        /* Concatenated sink bytes MUST equal exact emitted UTF-8 stream "A😀B" */
        char concat[64] = {0};
        size_t clen = 0u;
        for (int i = 0; i < srec.count; i++) {
            memcpy(concat + clen, srec.bytes[i], srec.lens[i]);
            clen += srec.lens[i];
            CHECK(srec.n_alts[i] == 3 && srec.alt0_ids[i] == srec.ids[i], "7a alt0 matches greedy winner");
            CHECK(srec.logprobs[i] < 0.0f && srec.logprobs[i] > -0.1f && srec.draw_probs[i] == 1.0f,
                  "7a greedy logprob=%.5f draw_prob=%.2f", (double)srec.logprobs[i], (double)srec.draw_probs[i]);
        }
        concat[clen] = '\0';
        CHECK(strcmp(concat, "A\xF0\x9F\x98\x80" "B") == 0,
              "7a concatenated sink bytes != stream text");
        free(out_ids);
    }

    /* 7b. Single-token stop string ("STOP") stripped cleanly from BOTH text stream & logprob_sink */
    {
        gctx.stochastic_mode = false;
        gctx.scripted[0] = E4_TOK_A;
        gctx.scripted[1] = E4_TOK_B;
        gctx.scripted[2] = E4_TOK_STOP;
        gctx.scripted[3] = E4_TOK_C;
        gctx.n_scripted  = 4;

        const char *stops[1] = { "STOP" };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 8;
        gp.temperature = 0.0f;
        gp.stop_strings = stops;
        gp.n_stop_strings = 1;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.logprobs = true;
        opts.top_logprobs = 2;
        SinkRec srec;
        memset(&srec, 0, sizeof(srec));
        opts.logprob_sink = rec_lp_sink;
        opts.logprob_sink_user = &srec;

        StreamRec trec;
        memset(&trec, 0, sizeof(trec));
        int32_t *out_ids = NULL;
        int out_n = 0;
        TriPiGenStats st;

        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 2, &gp, &opts,
                                             rec_tok_cb, &trec, &out_ids, &out_n, &st) == 0,
              "7b generate_ids_opts");
        CHECK(strcmp(trec.stream, "AB") == 0 && strcmp(st.finish_reason, "stop") == 0,
              "7b stop stream='%s' reason='%s'", trec.stream, st.finish_reason);
        CHECK(srec.count == 2 && srec.ids[0] == E4_TOK_A && srec.ids[1] == E4_TOK_B,
              "7b stop token MUST NOT leak to logprob_sink (got count=%d)", srec.count);
        free(out_ids);
    }

    /* 7c. Multi-token split-UTF-8 stop string ("😀" = EMO_HI + EMO_LO) discards BOTH buffered tokens! */
    {
        gctx.stochastic_mode = false;
        gctx.scripted[0] = E4_TOK_A;
        gctx.scripted[1] = E4_TOK_EMO_HI;
        gctx.scripted[2] = E4_TOK_EMO_LO;
        gctx.scripted[3] = E4_TOK_D;
        gctx.n_scripted  = 4;

        const char *stops[1] = { "\xF0\x9F\x98\x80" };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 8;
        gp.temperature = 0.0f;
        gp.stop_strings = stops;
        gp.n_stop_strings = 1;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.logprobs = true;
        opts.top_logprobs = 2;
        SinkRec srec;
        memset(&srec, 0, sizeof(srec));
        opts.logprob_sink = rec_lp_sink;
        opts.logprob_sink_user = &srec;

        StreamRec trec;
        memset(&trec, 0, sizeof(trec));
        int32_t *out_ids = NULL;
        int out_n = 0;
        TriPiGenStats st;

        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 2, &gp, &opts,
                                             rec_tok_cb, &trec, &out_ids, &out_n, &st) == 0,
              "7c generate_ids_opts");
        CHECK(strcmp(trec.stream, "A") == 0 && strcmp(st.finish_reason, "stop") == 0,
              "7c split-UTF8 stop stream='%s' reason='%s'", trec.stream, st.finish_reason);
        CHECK(srec.count == 1 && srec.ids[0] == E4_TOK_A,
              "7c BOTH buffered split-UTF8 stop tokens must be suppressed (got count=%d)", srec.count);
        free(out_ids);
    }

    /* 7d. Cancellation from TriPiLogprobSink */
    {
        gctx.stochastic_mode = false;
        gctx.scripted[0] = E4_TOK_A;
        gctx.scripted[1] = E4_TOK_B;
        gctx.scripted[2] = E4_TOK_C;
        gctx.scripted[3] = E4_TOK_D;
        gctx.n_scripted  = 4;

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 4;
        gp.temperature = 0.0f;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.logprobs = true;
        opts.top_logprobs = 1;
        SinkRec srec;
        memset(&srec, 0, sizeof(srec));
        srec.cancel_after = 2;
        opts.logprob_sink = rec_lp_sink;
        opts.logprob_sink_user = &srec;

        int32_t *out_ids = NULL;
        int out_n = 0;
        TriPiGenStats st;
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 2, &gp, &opts,
                                             NULL, NULL, &out_ids, &out_n, &st) == 0, "7d cancel");
        CHECK(srec.count == 2 && strcmp(st.finish_reason, "cancelled") == 0,
              "7d sink cancellation failed: count=%d reason=%s", srec.count, st.finish_reason);
        free(out_ids);
    }

    /* 7e. NULL / empty TriPiReqOptions A4 parity + per-slot seed reproducibility */
    {
        gctx.stochastic_mode = true;
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 10;
        gp.temperature = 0.9f;
        gp.top_k       = 12;
        gp.top_p       = 0.9f;
        gp.seed        = 2026ULL;

        int32_t *leg_ids = NULL, *null_ids = NULL, *empty_ids = NULL;
        int leg_n = 0, null_n = 0, empty_n = 0;
        TriPiReqOptions empty_opts;
        tripi_req_opts_init_default(&empty_opts);

        CHECK(tripi_engine_generate_ids(eng, prompt, 2, &gp, NULL, NULL, &leg_ids, &leg_n, NULL) == 0, "leg");
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 2, &gp, NULL, NULL, NULL, &null_ids, &null_n, NULL) == 0, "null");
        CHECK(tripi_engine_generate_ids_opts(eng, prompt, 2, &gp, &empty_opts, NULL, NULL, &empty_ids, &empty_n, NULL) == 0, "empty");
        CHECK(leg_n == 10 && null_n == 10 && empty_n == 10 &&
              memcmp(leg_ids, null_ids, 10 * sizeof(int32_t)) == 0 &&
              memcmp(leg_ids, empty_ids, 10 * sizeof(int32_t)) == 0,
              "7e NULL/empty opts must match legacy generate_ids bit-for-bit");
        free(leg_ids);
        free(null_ids);
        free(empty_ids);

        /* Per-slot seed reproducibility across 4 distinct seeds with extended controls */
        const uint64_t seeds[4] = { 101ULL, 202ULL, 303ULL, 404ULL };
        int32_t ref_seqs[4][10];
        float   ref_lps[4][10];

        for (int pass = 0; pass < 2; pass++) {
            for (int k = 0; k < 4; k++) {
                int slot = (pass == 0) ? k : (3 - k); /* reverse order on pass 2! */
                TriPiGenParams sgp = gp;
                sgp.seed = seeds[slot];

                TriPiReqOptions sopts;
                tripi_req_opts_init_default(&sopts);
                sopts.min_p             = 0.05f * (float)(slot + 1);
                sopts.typical_p         = 0.90f - 0.10f * (float)slot;
                sopts.presence_penalty  = 0.30f;
                sopts.frequency_penalty = 0.15f;
                sopts.penalty_window    = 8;
                sopts.logprobs          = true;
                sopts.top_logprobs      = 3;
                CHECK(tripi_req_opts_add_logit_bias(&sopts, 1 + slot, 1.25f) == 0, "add bias");

                SinkRec srec;
                memset(&srec, 0, sizeof(srec));
                sopts.logprob_sink      = rec_lp_sink;
                sopts.logprob_sink_user = &srec;

                int32_t *gids = NULL;
                int gn = 0;
                CHECK(tripi_engine_generate_ids_opts(eng, prompt, 2, &sgp, &sopts,
                                                     NULL, NULL, &gids, &gn, NULL) == 0, "slot gen");
                CHECK(gn == 10 && srec.count == 10, "slot count == 10");
                if (pass == 0) {
                    memcpy(ref_seqs[slot], gids, 10 * sizeof(int32_t));
                    memcpy(ref_lps[slot], srec.logprobs, 10 * sizeof(float));
                } else {
                    CHECK(memcmp(ref_seqs[slot], gids, 10 * sizeof(int32_t)) == 0,
                          "per-slot seed %llu token reproducibility mismatch",
                          (unsigned long long)seeds[slot]);
                    for (int t = 0; t < 10; t++) {
                        CHECK(ref_lps[slot][t] == srec.logprobs[t],
                              "per-slot seed %llu logprob reproducibility mismatch at %d",
                              (unsigned long long)seeds[slot], t);
                    }
                }
                free(gids);
                tripi_req_opts_destroy(&sopts);
            }
        }
    }

    eng->tok = NULL;
    tripi_engine_destroy(eng);
    free(tok);
    printf("  [PASS] Suite 7: tripi_generate.c TriPiLogprobSink alignment (UTF-8, stop, split-UTF-8 stop, EOS, cancel, NULL parity, per-slot seed reproducibility)\n");
}

int main(int argc, char **argv) {
    const char *golden_path = (argc > 1 && argv[1][0])
        ? argv[1]
        : "tests/host/fixtures/sampler_goldens_v1.dat";

    printf("test_sampler_controls_unit: running E4 verification suites...\n");
    test_a4_golden_replay(golden_path);
    test_10k_randomized_reference_parity();
    test_large_uniform_and_case_b();
    test_topk_vs_full_rng_parity();
    test_reconciled_nan_inf_ties_and_zero_mass();
    test_transform_order_disabled_and_invalid_matrix();
    test_generate_logprob_sink_and_reproducibility();
    printf("test_sampler_controls_unit: ALL 7 SUITES PASS\n");
    return 0;
}
