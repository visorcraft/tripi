/*
 * test_fanout_unit.c - Host ASan+UBSan+LSan + TSan verification suite for:
 *   - Wave 7 Track 1 / X1: Bounded `n > 1` & `best_of` candidate fan-out,
 *     seeded parity vs serial runs, length-normalized offline ranking & ties,
 *     billed ALL-candidate usage, interleaved SSE streaming, pre-header 400
 *     rejection for stream + best_of > n, H2 aggregate tenant quota reservation
 *     & partial-admission clean rollback, cascade disconnect cancellation, and
 *     exhaustion handling.
 *   - Real `TriPiScheduler` extended `sample_row_from_h()` accuracy (E4 min_p,
 *     typical_p, presence/frequency penalties, logit_bias; E5 strict JSON
 *     grammar masking & "incomplete" finish_reason; X2 DRY/XTC/Mirostat v2;
 *     exact logprobs/top_logprobs sink delivery), S7 adapter batch isolation,
 *     and R7 cross-process longest-prefix discovery & publication via
 *     `tripi_scheduler_attach_prefix_index()`.
 *
 * Zero board hardware dependency. Must pass with 0 errors/leaks/races under
 * BOTH ASan+UBSan+LSan AND TSan.
 */
#define _GNU_SOURCE

#include "tripi_auth.h"
#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_fanout.h"
#include "tripi_gen_compat.h"
#include "tripi_grammar.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_prefix_index.h"
#include "tripi_req_opts.h"
#include "tripi_sampler_ext.h"
#include "tripi_scheduler.h"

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
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
} while (0)

static void rm_rf_temp_dir(const char *dir) {
    if (!dir || !dir[0]) return;
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char path[1024];
        int n = snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
        if (n > 0 && (size_t)n < sizeof(path)) {
            struct stat sb;
            if (lstat(path, &sb) == 0 && S_ISDIR(sb.st_mode)) {
                rm_rf_temp_dir(path);
            } else {
                (void)unlink(path);
            }
        }
    }
    closedir(dp);
    (void)rmdir(dir);
}

/* ============================================================================
 * Deterministic Synthetic Tokenizer (128-token ASCII + JSON/Stop Vocabulary)
 * ============================================================================ */
enum {
    SYN_VOCAB = 128,
    SYN_H     = 16,
    SYN_SLOTS = 16,
};

static char g_syn_ascii_pieces[96][2];
static bool g_syn_vocab_inited = false;

static void syn_vocab_init_once(void) {
    if (g_syn_vocab_inited) return;
    for (int i = 0; i < 95; i++) {
        g_syn_ascii_pieces[i][0] = (char)(32 + i);
        g_syn_ascii_pieces[i][1] = '\0';
    }
    g_syn_vocab_inited = true;
}

static const char *syn_piece_for_id(int32_t id, size_t *out_len) {
    syn_vocab_init_once();
    if (id <= 0 || id >= SYN_VOCAB) {
        if (out_len) *out_len = 0u;
        return "";
    }
    if (id >= 1 && id <= 95) {
        if (out_len) *out_len = 1u;
        return g_syn_ascii_pieces[id - 1];
    }
    static const char *const k_extra[32] = {
        "true", "false", "null", "\"a\"", "\"b\"", "\"ok\"", "\"id\"", "\"val\"",
        "STOP", "END", "HALT", "hello", "world", "foo", "bar", "baz",
        "123", "456", "789", "alpha", "beta", "gamma", "delta", "omega",
        "{\"a\":1}", "{\"b\":2}", ",\"x\":", ":true}", ":false}", " yes", " no", "\n"
    };
    const char *p = k_extra[id - 96];
    if (out_len) *out_len = strlen(p);
    return p;
}

/* Mock TriPiTokenizer hooks consumed by real tripi_scheduler.c & tripi_grammar.c */
int32_t tripi_tok_vocab_size(const TriPiTokenizer *tok) { (void)tok; return SYN_VOCAB; }
bool    tripi_tok_is_eos(const TriPiTokenizer *tok, int32_t id) { (void)tok; return id == 0; }
int32_t tripi_tok_eos_id(const TriPiTokenizer *tok) { (void)tok; return 0; }
int32_t tripi_tok_eot_id(const TriPiTokenizer *tok) { (void)tok; return 0; }
int32_t tripi_tok_mask_id(const TriPiTokenizer *tok) { (void)tok; return 4; }
const char *tripi_tok_piece(const TriPiTokenizer *tok, int32_t id, uint32_t *out_len) {
    (void)tok;
    size_t l = 0u;
    const char *p = syn_piece_for_id(id, &l);
    if (out_len) *out_len = (uint32_t)l;
    return p;
}
char *tripi_tok_decode(const TriPiTokenizer *tok, const int32_t *ids, int n,
                       bool skip_special, size_t *out_len) {
    (void)tok;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, (size_t)(n > 0 ? n : 1) * 4u + 16u);
    for (int i = 0; i < n; i++) {
        if (skip_special && ids[i] == 0) continue;
        size_t pl = 0u;
        const char *p = syn_piece_for_id(ids[i], &pl);
        if (pl > 0u) tripi_jb_raw(&jb, p, pl);
    }
    if (out_len) *out_len = jb.len;
    return jb.buf ? jb.buf : strdup("");
}
void tripi_sdec_init(TriPiStreamDecoder *d, const TriPiTokenizer *tok, bool skip_special) {
    if (!d) return;
    memset(d, 0, sizeof(*d));
    d->tok = tok;
    d->skip_special = skip_special;
}
size_t tripi_sdec_push(TriPiStreamDecoder *d, int32_t token_id, char *out_buf, size_t out_cap) {
    (void)d;
    if (!out_buf || out_cap == 0u) return 0u;
    size_t pl = 0u;
    const char *p = syn_piece_for_id(token_id, &pl);
    if (pl == 0u) { out_buf[0] = '\0'; return 0u; }
    if (pl >= out_cap) pl = out_cap - 1u;
    memcpy(out_buf, p, pl);
    out_buf[pl] = '\0';
    return pl;
}
size_t tripi_sdec_finish(TriPiStreamDecoder *d, char *out_buf, size_t out_cap) {
    (void)d;
    if (out_buf && out_cap > 0u) out_buf[0] = '\0';
    return 0u;
}
int tripi_tool_close_count(char carry[16], size_t *carry_len, const char *piece, size_t plen) {
    (void)carry; (void)carry_len; (void)piece; (void)plen;
    return 0;
}

/* ============================================================================
 * Deterministic Synthetic Multi-Slot Engine Seam (for Real TriPiScheduler)
 * ============================================================================ */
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
};

typedef struct {
    SynSlot          live;
    SynSlot          slots[SYN_SLOTS];
    SynSlot          snap_live;
    _Atomic int      step_delay_us;
    _Atomic int      batch_calls;
    _Atomic int      max_batch_seen;
    _Atomic int      single_calls;
    _Atomic int      serialize_calls;
    _Atomic int      deserialize_calls;
    /* Track co-batched first prompt token IDs to prove S7 adapter batch isolation */
    pthread_mutex_t  batch_mu;
    int32_t          slot_tag[SYN_SLOTS];
    bool             saw_mixed_tags_in_batch;
    /* Optional deterministic logits bias override for EOS control */
    bool             allow_eos_logits;
} SynBackend;

static SynBackend *g_syn = NULL;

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

static void syn_logits_from_state(uint64_t st, bool allow_eos, float out[SYN_VOCAB]) {
    out[0] = allow_eos ? 1.5f : -12.0f;
    for (int v = 1; v < SYN_VOCAB; v++) {
        uint64_t h = syn_mix(st ^ 0xA5A55A5A12345678ULL, v, 0);
        double u = (double)(h & 0xFFFFFFULL) / (double)0x1000000ULL;
        out[v] = (float)(-1.5 + 5.0 * u);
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
const TriPiTokenizer *tripi_engine_tokenizer(const TriPiEngine *eng) { return eng ? eng->tok : NULL; }
TriPiGemma4Runner *tripi_engine_gemma4_runner(TriPiEngine *eng) { return eng ? eng->gemma4_runner : NULL; }
TriPiPixelModel *tripi_engine_pixel_model(TriPiEngine *eng) { return eng ? eng->pixel_model : NULL; }
bool tripi_engine_mtp_enabled(const TriPiEngine *eng, const TriPiGenParams *gp) {
    (void)eng; (void)gp; return false;
}
void tripi_engine_reset(TriPiEngine *eng) {
    if (!eng || !eng->ops_ctx) return;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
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
    if (pos0 == 0) {
        atomic_fetch_add(&sb->single_calls, 1);
        sb->live.state = 0x1122334455667788ULL;
        sb->live.n_pos = 0;
    }
    int delay = atomic_load(&sb->step_delay_us);
    if (delay > 0) usleep((useconds_t)delay);
    for (int i = 0; i < n; i++) {
        sb->live.state = syn_mix(sb->live.state, ids[i], pos0 + i);
        sb->live.n_pos = pos0 + i + 1;
    }
    float h[SYN_H];
    syn_encode_h(sb->live.state, h);
    if (out_h) memcpy(out_h, h, sizeof(h));
    if (do_head && out_tok) {
        float lg[SYN_VOCAB];
        syn_logits_from_state(sb->live.state, sb->allow_eos_logits, lg);
        *out_tok = syn_argmax_logits(lg);
    }
    return 0;
}
int tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                            bool do_head, float *out_h, int32_t *out_tok) {
    return tripi_engine_prefill_embeds_ex(eng, ids, NULL, n, pos0, do_head, out_h, out_tok);
}
int tripi_engine_body_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h) {
    if (!eng || !eng->ops_ctx) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    int delay = atomic_load(&sb->step_delay_us);
    if (delay > 0) usleep((useconds_t)delay);
    sb->live.state = syn_mix(sb->live.state, tok, pos);
    sb->live.n_pos = pos + 1;
    if (out_h) syn_encode_h(sb->live.state, out_h);
    return 0;
}
int tripi_engine_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    float h[SYN_H];
    int rc = tripi_engine_body_step_ex(eng, tok, pos, h);
    if (rc != 0) return rc;
    if (out_h) memcpy(out_h, h, sizeof(h));
    if (out_tok) {
        float lg[SYN_VOCAB];
        syn_logits_from_state(syn_decode_h(h), ((SynBackend *)eng->ops_ctx)->allow_eos_logits, lg);
        *out_tok = syn_argmax_logits(lg);
    }
    return 0;
}
int tripi_engine_logits(TriPiEngine *eng, const float *h, float *out_logits) {
    if (!eng || !eng->ops_ctx || !h || !out_logits) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    syn_logits_from_state(syn_decode_h(h), sb->allow_eos_logits, out_logits);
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
    atomic_fetch_add(&sb->batch_calls, 1);
    int prev = atomic_load(&sb->max_batch_seen);
    while (B > prev && !atomic_compare_exchange_weak(&sb->max_batch_seen, &prev, B)) {}

    pthread_mutex_lock(&sb->batch_mu);
    int off0 = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid >= 0 && sid < SYN_SLOTS && pos0s[b] == 0 && lens[b] > 0) {
            sb->slot_tag[sid] = flat_ids[off0];
        }
        off0 += lens[b];
    }
    if (B > 1) {
        int32_t t0 = sb->slot_tag[slot_ids[0]];
        for (int b = 1; b < B; b++) {
            if (sb->slot_tag[slot_ids[b]] != t0) {
                sb->saw_mixed_tags_in_batch = true;
            }
        }
    }
    pthread_mutex_unlock(&sb->batch_mu);

    int delay = atomic_load(&sb->step_delay_us);
    if (delay > 0) usleep((useconds_t)delay);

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
                syn_logits_from_state(sl->state, sb->allow_eos_logits, lg);
                out_argmax_opt[off + j] = syn_argmax_logits(lg);
            }
        }
        if (!is_verify) {
            if (out_h_final_opt) syn_encode_h(sl->state, out_h_final_opt + (size_t)b * SYN_H);
            if (out_argmax_opt) {
                float lg[SYN_VOCAB];
                syn_logits_from_state(sl->state, sb->allow_eos_logits, lg);
                out_argmax_opt[b] = syn_argmax_logits(lg);
            }
        }
        off += len;
    }
    return 0;
}
int tripi_engine_head_batch_argmax(TriPiEngine *eng, const float *h_rows, int M_tok, int32_t *out_ids) {
    SynBackend *sb = (eng && eng->ops_ctx) ? (SynBackend *)eng->ops_ctx : NULL;
    for (int i = 0; i < M_tok; i++) {
        float lg[SYN_VOCAB];
        syn_logits_from_state(syn_decode_h(h_rows + (size_t)i * SYN_H),
                              sb ? sb->allow_eos_logits : false, lg);
        out_ids[i] = syn_argmax_logits(lg);
    }
    return 0;
}
int tripi_engine_head_batch_topk(TriPiEngine *eng, const float *h_rows, int M_tok, TriPiHeadTopkReq *reqs) {
    (void)eng; (void)h_rows;
    for (int i = 0; i < M_tok; i++) reqs[i].n_out = 0;
    return 0;
}

/* MoE v4 slot stubs (explicit handle or per-instance via g_syn) */
struct TriPiRuntime  *tripi_engine_v4_runtime(TriPiEngine *eng) { return eng ? (struct TriPiRuntime *)eng->ops_ctx : NULL; }
struct TriPiV4Dense  *tripi_engine_v4_dense(TriPiEngine *eng)   { return eng ? (struct TriPiV4Dense *)eng->ops_ctx : NULL; }
struct TriPiV4Moe    *tripi_engine_v4_moe(TriPiEngine *eng)     { return eng ? (struct TriPiV4Moe *)eng->ops_ctx : NULL; }
struct TriPiV4Q4     *tripi_engine_v4_q4(TriPiEngine *eng)      { return eng ? (struct TriPiV4Q4 *)eng->ops_ctx : NULL; }
struct TriPiV4GptOss *tripi_engine_v4_gptoss(TriPiEngine *eng)  { return eng ? (struct TriPiV4GptOss *)eng->ops_ctx : NULL; }
struct TriPiV4Eagle3 *tripi_engine_v4_eagle3(TriPiEngine *eng)  { return eng ? (struct TriPiV4Eagle3 *)eng->ops_ctx : NULL; }

int tripi_v4_moe_slot_reset(TriPiV4Moe *m, int slot_id) {
    SynBackend *sb = m ? (SynBackend *)m : g_syn;
    if (!sb || slot_id < 0 || slot_id >= SYN_SLOTS) return -1;
    sb->slots[slot_id].state = 0x1122334455667788ULL;
    sb->slots[slot_id].n_pos = 0;
    pthread_mutex_lock(&sb->batch_mu);
    sb->slot_tag[slot_id] = 0;
    pthread_mutex_unlock(&sb->batch_mu);
    return 0;
}
int tripi_v4_moe_slot_copy(TriPiV4Moe *m, int dst, int src) {
    SynBackend *sb = m ? (SynBackend *)m : g_syn;
    if (!sb || dst < 0 || dst >= SYN_SLOTS || src < 0 || src >= SYN_SLOTS) return -1;
    sb->slots[dst] = sb->slots[src];
    return 0;
}
size_t tripi_v4_moe_slot_serialized_size(const TriPiV4Moe *m, int slot_id) {
    (void)m; (void)slot_id;
    return sizeof(SynSlotBlob);
}
int tripi_v4_moe_slot_serialize(const TriPiV4Moe *m, int slot_id, void *buf, size_t cap, size_t *out_bytes) {
    SynBackend *sb = m ? (SynBackend *)m : g_syn;
    if (!sb || slot_id < 0 || slot_id >= SYN_SLOTS || !buf || cap < sizeof(SynSlotBlob)) return -1;
    atomic_fetch_add(&sb->serialize_calls, 1);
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
    SynBackend *sb = m ? (SynBackend *)m : g_syn;
    if (!sb || slot_id < 0 || slot_id >= SYN_SLOTS || !buf || len != sizeof(SynSlotBlob)) return -1;
    SynSlotBlob b;
    memcpy(&b, buf, sizeof(b));
    if (b.magic != 0x53594E32u) return -1;
    atomic_fetch_add(&sb->deserialize_calls, 1);
    sb->slots[slot_id].n_pos = b.n_pos;
    sb->slots[slot_id].state = b.state;
    if (out_n_pos) *out_n_pos = b.n_pos;
    return 0;
}
void tripi_v4_moe_slot_free_all(TriPiV4Moe *m) { (void)m; }
int  tripi_engine_bind_context(const TriPiEngine *eng) { (void)eng; return 0; }
void tripi_engine_unbind_context(const TriPiEngine *eng) { (void)eng; }
void tripi_engine_free_family_slots(TriPiEngine *eng) { (void)eng; }
int  tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *s) { (void)m; (void)B; (void)s; return 0; }
int  tripi_v4_moe_batch_commit(TriPiV4Moe *m, int B, const int32_t *s, const int32_t *p, const int32_t *a, const int32_t *mv) {
    (void)m; (void)B; (void)s; (void)p; (void)a; (void)mv; return 0;
}
void tripi_v4_moe_snapshot_state(TriPiV4Moe *m) {
    SynBackend *sb = m ? (SynBackend *)m : g_syn;
    if (sb) sb->snap_live = sb->live;
}
void tripi_v4_moe_restore_state(TriPiV4Moe *m) {
    SynBackend *sb = m ? (SynBackend *)m : g_syn;
    if (sb) sb->live = sb->snap_live;
}
void tripi_v4_moe_set_next_verify_keep_rows(TriPiV4Moe *m, int k) { (void)m; (void)k; }
int  tripi_eng_moe_verify_batch(TriPiEngine *e, const int32_t *t, int m, int p, int32_t *o, float *h) {
    (void)e; (void)t; (void)m; (void)p; (void)o; (void)h; return -1;
}
void tripi_v4_moe_commit_spec_state(TriPiV4Moe *m, const int32_t *t, int p, int a, int mv) { (void)m; (void)t; (void)p; (void)a; (void)mv; }
void tripi_runtime_pin_caller(TriPiRuntime *rt) { (void)rt; }
void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) { (void)rt; }

/* Unused family stubs referenced by tripi_scheduler.c / tripi_generate.c */
int tripi_gemma4_inject_mkkv_v2(TriPiGemma4Runner *r, const uint8_t *b, size_t l, int32_t o,
                                TriPiMkkvInjectStats *s, char *e, size_t ec) {
    (void)r; (void)b; (void)l; (void)o; (void)s; (void)e; (void)ec; return -1;
}
int tripi_gemma4_prefill(TriPiGemma4Runner *r, const int32_t *i, int n, bool dh, bool ca, int ta,
                         float *ao, int *ar, float *ol, int32_t *ot) {
    (void)r; (void)i; (void)n; (void)dh; (void)ca; (void)ta; (void)ao; (void)ar; (void)ol; (void)ot; return -1;
}
int tripi_gemma4_prefill_embeds(TriPiGemma4Runner *r, const float *em, const int32_t *i, int n, bool dh,
                                bool ca, int ta, float *ao, int *ar, float *ol, int32_t *ot) {
    (void)r; (void)em; (void)i; (void)n; (void)dh; (void)ca; (void)ta; (void)ao; (void)ar; (void)ol; (void)ot; return -1;
}
bool tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r) { (void)r; return false; }
int  tripi_gemma4_prefill_topk(TriPiGemma4Runner *r, const float *em, const int32_t *i, int n, TriPiG4Topk *tk) {
    (void)r; (void)em; (void)i; (void)n; (void)tk; return -1;
}
int  tripi_gemma4_step(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float *l, int32_t *o) {
    (void)r; (void)t; (void)c; (void)a; (void)l; (void)o; return -1;
}
int  tripi_gemma4_step_topk(TriPiGemma4Runner *r, int32_t t, TriPiG4Topk *tk) { (void)r; (void)t; (void)tk; return -1; }
int  tripi_gemma4_step_penalized(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float rp,
                                 const int32_t *rec, int nr, int32_t *o) {
    (void)r; (void)t; (void)c; (void)a; (void)rp; (void)rec; (void)nr; (void)o; return -1;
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
int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r) { (void)r; return 0; }
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r) { (void)r; return 0; }
void    tripi_gemma4_slot_detach_active(TriPiGemma4Runner *r) { (void)r; }
int     tripi_gemma4_slot_reset(TriPiGemma4Runner *r, int s) { (void)r; (void)s; return -1; }
int     tripi_gemma4_slot_copy(TriPiGemma4Runner *r, int d, int s) { (void)r; (void)d; (void)s; return -1; }
int     tripi_gemma4_slot_save_live(TriPiGemma4Runner *r, int s) { (void)r; (void)s; return -1; }
int     tripi_gemma4_slot_load_live(TriPiGemma4Runner *r, int s) { (void)r; (void)s; return -1; }
void    tripi_gemma4_set_spec_prefill_profile(TriPiGemma4Runner *r, struct TriPiSpecPrefillProfile *p) { (void)r; (void)p; }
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
int tripi_engine_generate_embeds_handoff_opts(TriPiEngine *e, const int32_t *p, const float *em, int np,
                                              const TriPiGenParams *gp, const TriPiReqOptions *o,
                                              TriPiTokenCallback cb, void *u, TriPiYieldCheck yf, void *yu,
                                              uint64_t *rng, TriPiGenEmitHandoff *ho,
                                              int32_t **oi, int *on, TriPiGenStats *st) {
    (void)e; (void)p; (void)em; (void)np; (void)gp; (void)o; (void)cb; (void)u;
    (void)yf; (void)yu; (void)rng; (void)ho; (void)oi; (void)on; (void)st; return -1;
}
int tripi_engine_generate_gemma4_from_kv_opts(TriPiEngine *e, const int32_t *p, int np, int pos,
                                              const TriPiGenParams *gp, const TriPiReqOptions *o,
                                              TriPiTokenCallback cb, void *u, TriPiYieldCheck yf, void *yu,
                                              uint64_t *rng, TriPiGenEmitHandoff *ho,
                                              int32_t **oi, int *on, TriPiGenStats *st) {
    (void)e; (void)p; (void)np; (void)pos; (void)gp; (void)o; (void)cb; (void)u;
    (void)yf; (void)yu; (void)rng; (void)ho; (void)oi; (void)on; (void)st; return -1;
}
int tripi_engine_generate_from_kv_opts(TriPiEngine *e, const int32_t *p, int np, int pos,
                                       const TriPiGenParams *gp, const TriPiReqOptions *o,
                                       TriPiTokenCallback cb, void *u, TriPiYieldCheck yf, void *yu,
                                       uint64_t *rng, TriPiGenEmitHandoff *ho,
                                       int32_t **oi, int *on, TriPiGenStats *st) {
    return tripi_engine_generate_gemma4_from_kv_opts(e, p, np, pos, gp, o, cb, u, yf, yu, rng, ho, oi, on, st);
}
int tripi_engine_generate_gemma4_resume_opts(TriPiEngine *e, const int32_t *p, int np, int pos0,
                                             const TriPiGenParams *gp, const TriPiReqOptions *o,
                                             TriPiTokenCallback cb, void *u, TriPiYieldCheck yf, void *yu,
                                             uint64_t *rng, TriPiGenEmitHandoff *ho,
                                             int32_t **oi, int *on, TriPiGenStats *st) {
    (void)e; (void)p; (void)np; (void)pos0; (void)gp; (void)o; (void)cb; (void)u;
    (void)yf; (void)yu; (void)rng; (void)ho; (void)oi; (void)on; (void)st; return -1;
}
void tripi_eng_mark_backend_err(TriPiEngine *e, int code) { if (e) e->last_error = code; }

static void syn_engine_init(TriPiEngine *eng, SynBackend *sb) {
    memset(eng, 0, sizeof(*eng));
    memset(sb, 0, sizeof(*sb));
    pthread_mutex_init(&sb->batch_mu, NULL);
    sb->live.state = 0x1122334455667788ULL;
    for (int i = 0; i < SYN_SLOTS; i++) sb->slots[i].state = 0x1122334455667788ULL;
    eng->ops_ctx           = sb;
    eng->tok               = (TriPiTokenizer *)(uintptr_t)0x1234u;
    eng->info.family       = TRIPI_FAMILY_MOE;
    eng->info.H            = SYN_H;
    eng->info.vocab        = SYN_VOCAB;
    eng->info.tmax         = 512;
    eng->info.can_batch    = true;
    eng->info.has_recurrent = false;
    snprintf(eng->info.arch, sizeof(eng->info.arch), "qwen35moe");
    snprintf(eng->info.model_fp, sizeof(eng->info.model_fp), "1111111111111111111111111111111111111111111111111111111111111111");
    snprintf(eng->info.tok_fp, sizeof(eng->info.tok_fp), "2222222222222222222222222222222222222222222222222222222222222222");
    g_syn = sb;
}

static void syn_engine_destroy(SynBackend *sb) {
    if (g_syn == sb) g_syn = NULL;
    pthread_mutex_destroy(&sb->batch_mu);
}

/* ============================================================================
 * Suite 1: JSON Parsing, Spec Bounds & Pre-Header 400 Rejection
 * ============================================================================ */
static void test_suite1_parse_and_validation(void) {
    printf("  [Suite 1] X1 JSON parsing, bounds & stream+best_of>n 400 rejection...\n");
    TriPiFanoutPolicy pol;
    tripi_fanout_policy_default(&pol);
    CHECK(pol.max_n == 16 && pol.max_best_of == 16 && fabs(pol.length_norm_alpha - 1.0) < 1e-9,
          "unexpected default fanout policy");

    /* Default omission -> n=1, best_of=1, not multi */
    {
        const char *js = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        TriPiJson *j = tripi_json_parse(js, strlen(js));
        TriPiFanoutSpec sp;
        TriPiFanoutError err;
        CHECK(tripi_fanout_parse_json(j, true, &pol, &sp, &err) == 0, "default parse failed");
        CHECK(sp.n == 1 && sp.best_of == 1 && !sp.stream && !tripi_fanout_is_multi(&sp),
              "bad default spec");
        tripi_json_free(j);
    }

    /* Streaming with best_of > n -> MUST reject pre-header with HTTP 400, param="best_of" */
    {
        const char *js = "{\"model\":\"m\",\"n\":2,\"best_of\":4,\"stream\":true}";
        TriPiJson *j = tripi_json_parse(js, strlen(js));
        TriPiFanoutSpec sp;
        TriPiFanoutError err;
        CHECK(tripi_fanout_parse_json(j, true, &pol, &sp, &err) != 0,
              "stream=true + best_of>n must fail");
        CHECK(err.http_status == 400 && strcmp(err.param, "best_of") == 0,
              "expected 400 param=best_of, got %d param=%s", err.http_status, err.param);
        tripi_json_free(j);
    }

    /* Streaming with n > 1 and best_of == n (or omitted) -> ALLOWED */
    {
        const char *js = "{\"model\":\"m\",\"n\":3,\"stream\":true}";
        TriPiJson *j = tripi_json_parse(js, strlen(js));
        TriPiFanoutSpec sp;
        TriPiFanoutError err;
        CHECK(tripi_fanout_parse_json(j, true, &pol, &sp, &err) == 0,
              "stream=true + n=3 should succeed");
        CHECK(sp.n == 3 && sp.best_of == 3 && sp.stream && tripi_fanout_is_multi(&sp),
              "bad stream n=3 spec");
        tripi_json_free(j);
    }

    /* Non-streaming best_of > n + custom length_norm_alpha -> ALLOWED */
    {
        const char *js = "{\"model\":\"m\",\"n\":2,\"best_of\":5,\"stream\":false,\"best_of_length_penalty\":0.5}";
        TriPiJson *j = tripi_json_parse(js, strlen(js));
        TriPiFanoutSpec sp;
        TriPiFanoutError err;
        CHECK(tripi_fanout_parse_json(j, false, &pol, &sp, &err) == 0,
              "non-stream best_of=5 n=2 should succeed");
        CHECK(sp.n == 2 && sp.best_of == 5 && !sp.stream && fabs(sp.length_norm_alpha - 0.5) < 1e-9,
              "bad best_of spec");
        tripi_json_free(j);
    }

    /* Bounds & type rejections */
    const char *bad_cases[] = {
        "{\"n\":0}",
        "{\"n\":-1}",
        "{\"n\":17}",
        "{\"n\":1.5}",
        "{\"n\":\"2\"}",
        "{\"n\":3,\"best_of\":2}",
        "{\"n\":2,\"best_of\":17}",
        "{\"n\":2,\"best_of\":2.5}",
        "{\"n\":2,\"best_of\":3,\"best_of_length_penalty\":-0.1}",
        "{\"n\":2,\"best_of\":3,\"best_of_length_penalty\":2.5}",
    };
    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
        TriPiJson *j = tripi_json_parse(bad_cases[i], strlen(bad_cases[i]));
        TriPiFanoutSpec sp;
        TriPiFanoutError err;
        CHECK(tripi_fanout_parse_json(j, false, &pol, &sp, &err) != 0,
              "case %zu (%s) must be rejected", i, bad_cases[i]);
        CHECK(err.http_status == 400, "case %zu expected 400, got %d", i, err.http_status);
        tripi_json_free(j);
    }

    /* Seed derivation determinism */
    CHECK(tripi_fanout_derive_seed(12345ULL, true, 0u) == 12345ULL, "choice 0 must match base_seed");
    CHECK(tripi_fanout_derive_seed(12345ULL, true, 1u) == 12346ULL, "choice 1 must match base_seed+1");
    CHECK(tripi_fanout_derive_seed(12345ULL, true, 3u) == 12348ULL, "choice 3 must match base_seed+3");
    CHECK(tripi_fanout_derive_seed(UINT64_MAX, true, 1u) == 1ULL, "wrap 0 must map to 1");
    uint64_t u0 = tripi_fanout_derive_seed(0ULL, false, 0u);
    uint64_t u1 = tripi_fanout_derive_seed(0ULL, false, 1u);
    CHECK(u0 != 0ULL && u1 != 0ULL && u0 != u1, "unseeded choices must get distinct nonzero seeds");
}

/* ============================================================================
 * Mock Async Fan-Out Backend (for Surgical Interleaving, Ranking, Rollback,
 * Disconnect Cascade Cancellation, & TSan Stress)
 * ============================================================================ */
typedef struct {
    int32_t     n_tokens;
    double      per_tok_logprob[32];
    int32_t     tok_ids[32];
    char        pieces[32][32];
    int         delay_ms_per_tok;
    bool        force_fail_exec;
    char        finish_reason[32];
} MockChoiceScript;

typedef struct {
    MockChoiceScript scripts[TRIPI_FANOUT_HARD_MAX_BEST_OF];
    int              fail_submit_at_choice; /* >=0 -> reject this choice_index on submit */
    int              fail_submit_http;
    bool             use_custom_scripts;
    int32_t          n_prompt;
    int32_t          cached_tokens;
    _Atomic int      submitted_count;
    _Atomic int      active_count;
    _Atomic int      cancelled_count;
    _Atomic int      released_count;
    _Atomic int     *global_live_slots; /* Optional shared across threads to assert peak <= max_concurrent */
    _Atomic int     *global_peak_slots;
} MockFanoutBackend;

typedef struct {
    MockFanoutBackend *be;
    uint32_t           choice_index;
    uint64_t           seed;
    bool               stream;
    TriPiLogprobSink   lp_sink;
    void              *lp_user;
    int                wake_efd;
    pthread_mutex_t    mu;
    pthread_cond_t     cv;
    pthread_t          thr;
    bool               started;
    bool               done;
    bool               cancelled;
    bool               failed;
    int                emitted;
    int                drained;
    int32_t            gen_ids[32];
    int                n_gen;
    char               out_text[512];
    size_t             out_text_len;
    TriPiGenStats      stats;
    char               stop_word[32];
    bool               has_stop;
} MockFanoutSlot;

static void *mock_slot_worker(void *arg) {
    MockFanoutSlot *s = (MockFanoutSlot *)arg;
    MockFanoutBackend *be = s->be;
    const MockChoiceScript *sc = be->use_custom_scripts ? &be->scripts[s->choice_index] : NULL;

    int total = sc ? sc->n_tokens : 6;
    if (total > 32) total = 32;
    int delay_ms = sc ? sc->delay_ms_per_tok : (2 + (int)(s->choice_index % 3u) * 2);

    for (int step = 0; step < total; step++) {
        if (delay_ms > 0) {
            for (int ms = 0; ms < delay_ms; ms += 2) {
                pthread_mutex_lock(&s->mu);
                bool c = s->cancelled;
                pthread_mutex_unlock(&s->mu);
                if (c) break;
                usleep(2000);
            }
        }
        pthread_mutex_lock(&s->mu);
        if (s->cancelled) {
            pthread_mutex_unlock(&s->mu);
            break;
        }
        pthread_mutex_unlock(&s->mu);

        int32_t tid = 0;
        float lp = -0.5f;
        char piece[32];
        if (sc) {
            tid = sc->tok_ids[step];
            lp  = (float)sc->per_tok_logprob[step];
            snprintf(piece, sizeof(piece), "%s", sc->pieces[step][0] ? sc->pieces[step] : "x");
        } else {
            uint64_t h = syn_mix(s->seed, step + 1, (int32_t)s->choice_index * 0);
            tid = 1 + (int32_t)(h % 26ULL);
            lp  = -0.1f - 0.05f * (float)(h % 10ULL);
            piece[0] = (char)('a' + (tid - 1));
            piece[1] = '\0';
        }

        if (s->lp_sink) {
            TriPiTokenLogprob tlp;
            memset(&tlp, 0, sizeof(tlp));
            tlp.token_id   = tid;
            tlp.utf8_bytes = piece;
            tlp.utf8_len   = strlen(piece);
            tlp.logprob    = lp;
            tlp.draw_prob  = expf(lp);
            (void)s->lp_sink(&tlp, s->lp_user);
        }

        pthread_mutex_lock(&s->mu);
        if (s->cancelled) {
            pthread_mutex_unlock(&s->mu);
            break;
        }
        s->gen_ids[s->n_gen++] = tid;
        size_t plen = strlen(piece);
        if (s->out_text_len + plen < sizeof(s->out_text) - 1u) {
            memcpy(s->out_text + s->out_text_len, piece, plen);
            s->out_text_len += plen;
            s->out_text[s->out_text_len] = '\0';
        }
        s->emitted++;
        bool hit_stop = (s->has_stop && s->stop_word[0] && strstr(s->out_text, s->stop_word) != NULL);
        pthread_mutex_unlock(&s->mu);

        uint64_t one = 1u;
        ssize_t wr = write(s->wake_efd, &one, sizeof(one));
        (void)wr;

        if (hit_stop) break;
    }

    pthread_mutex_lock(&s->mu);
    s->failed = (sc && sc->force_fail_exec) && !s->cancelled;
    s->stats.prompt_tokens    = be->n_prompt;
    s->stats.generated_tokens = s->n_gen;
    if (s->cancelled) {
        snprintf(s->stats.finish_reason, sizeof(s->stats.finish_reason), "cancelled");
    } else if (sc && sc->finish_reason[0]) {
        snprintf(s->stats.finish_reason, sizeof(s->stats.finish_reason), "%s", sc->finish_reason);
    } else {
        snprintf(s->stats.finish_reason, sizeof(s->stats.finish_reason), "stop");
    }
    s->done = true;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);

    uint64_t one = 1u;
    ssize_t wr = write(s->wake_efd, &one, sizeof(one));
    (void)wr;
    return NULL;
}

static int mock_fanout_submit(void *user, uint32_t choice_index,
                              const TriPiGenParams *child_gp,
                              const TriPiReqOptions *child_opts,
                              bool stream, bool pin_shared_prefix,
                              void **out_handle, TriPiFanoutError *err) {
    (void)pin_shared_prefix;
    MockFanoutBackend *be = (MockFanoutBackend *)user;
    if (be->fail_submit_at_choice >= 0 && (int)choice_index == be->fail_submit_at_choice) {
        if (err) {
            err->http_status = be->fail_submit_http > 0 ? be->fail_submit_http : 503;
            snprintf(err->message, sizeof(err->message), "injected admission failure at slot %u", choice_index);
        }
        return -1;
    }
    MockFanoutSlot *s = (MockFanoutSlot *)calloc(1u, sizeof(MockFanoutSlot));
    CHECK(s != NULL, "oom");
    s->be           = be;
    s->choice_index = choice_index;
    s->seed         = child_gp->seed;
    s->stream       = stream;
    s->lp_sink      = child_opts ? child_opts->logprob_sink : NULL;
    s->lp_user      = child_opts ? child_opts->logprob_sink_user : NULL;
    s->wake_efd     = eventfd(0u, EFD_NONBLOCK | EFD_CLOEXEC);
    CHECK(s->wake_efd >= 0, "eventfd failed");
    if (child_opts && child_opts->n_stop_strings > 0u && child_opts->stop_strings[0]) {
        snprintf(s->stop_word, sizeof(s->stop_word), "%s", child_opts->stop_strings[0]);
        s->has_stop = true;
    }
    pthread_mutex_init(&s->mu, NULL);
    pthread_cond_init(&s->cv, NULL);
    atomic_fetch_add(&be->submitted_count, 1);
    atomic_fetch_add(&be->active_count, 1);
    if (be->global_live_slots) {
        int cur = atomic_fetch_add(be->global_live_slots, 1) + 1;
        if (be->global_peak_slots) {
            int prev = atomic_load(be->global_peak_slots);
            while (cur > prev &&
                   !atomic_compare_exchange_weak(be->global_peak_slots, &prev, cur)) {
            }
        }
    }
    CHECK(pthread_create(&s->thr, NULL, mock_slot_worker, s) == 0, "pthread_create failed");
    s->started = true;
    *out_handle = s;
    return 0;
}

static int mock_fanout_wake_fd(void *user, void *handle) {
    (void)user;
    return ((MockFanoutSlot *)handle)->wake_efd;
}
static int mock_fanout_drain_chunks(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user) {
    (void)user;
    MockFanoutSlot *s = (MockFanoutSlot *)handle;
    MockFanoutBackend *be = s->be;
    const MockChoiceScript *sc = be->use_custom_scripts ? &be->scripts[s->choice_index] : NULL;
    int count = 0;
    pthread_mutex_lock(&s->mu);
    while (s->drained < s->emitted) {
        int idx = s->drained++;
        int32_t tid = s->gen_ids[idx];
        char piece[32];
        if (sc) {
            snprintf(piece, sizeof(piece), "%s", sc->pieces[idx][0] ? sc->pieces[idx] : "x");
        } else {
            piece[0] = (char)('a' + (tid - 1));
            piece[1] = '\0';
        }
        pthread_mutex_unlock(&s->mu);
        if (cb) cb(tid, piece, strlen(piece), cb_user);
        count++;
        pthread_mutex_lock(&s->mu);
    }
    bool done = s->done;
    pthread_mutex_unlock(&s->mu);
    if (count > 0) return count;
    return done ? -1 : 0;
}
static bool mock_fanout_is_done(void *user, void *handle) {
    (void)user;
    MockFanoutSlot *s = (MockFanoutSlot *)handle;
    pthread_mutex_lock(&s->mu);
    bool d = s->done;
    pthread_mutex_unlock(&s->mu);
    return d;
}
static bool mock_fanout_was_cancelled(void *user, void *handle) {
    (void)user;
    MockFanoutSlot *s = (MockFanoutSlot *)handle;
    pthread_mutex_lock(&s->mu);
    bool c = s->cancelled;
    pthread_mutex_unlock(&s->mu);
    return c;
}
static bool mock_fanout_was_timed_out(void *user, void *handle) {
    (void)user; (void)handle; return false;
}
static void mock_fanout_cancel(void *user, void *handle, const char *reason) {
    (void)user; (void)reason;
    MockFanoutSlot *s = (MockFanoutSlot *)handle;
    pthread_mutex_lock(&s->mu);
    if (!s->cancelled) {
        s->cancelled = true;
        atomic_fetch_add(&s->be->cancelled_count, 1);
    }
    pthread_mutex_unlock(&s->mu);
    uint64_t one = 1u;
    ssize_t wr = write(s->wake_efd, &one, sizeof(one));
    (void)wr;
}
static int mock_fanout_wait_done(void *user, void *handle,
                                 int32_t **out_ids_opt, int *out_n_ids_opt,
                                 char **out_text_opt, size_t *out_text_len_opt,
                                 TriPiGenStats *out_stats_opt) {
    (void)user;
    MockFanoutSlot *s = (MockFanoutSlot *)handle;
    pthread_mutex_lock(&s->mu);
    while (!s->done) pthread_cond_wait(&s->cv, &s->mu);
    bool fail = s->failed;
    bool canc = s->cancelled;
    if (out_stats_opt) *out_stats_opt = s->stats;
    if (!fail && !canc) {
        if (out_ids_opt) {
            int32_t *cp = (int32_t *)malloc((size_t)(s->n_gen > 0 ? s->n_gen : 1) * sizeof(int32_t));
            if (cp && s->n_gen > 0) memcpy(cp, s->gen_ids, (size_t)s->n_gen * sizeof(int32_t));
            *out_ids_opt = cp;
        }
        if (out_n_ids_opt) *out_n_ids_opt = s->n_gen;
        if (out_text_opt) *out_text_opt = strdup(s->out_text);
        if (out_text_len_opt) *out_text_len_opt = s->out_text_len;
    }
    pthread_mutex_unlock(&s->mu);
    if (canc) return -ECANCELED;
    return fail ? -1 : 0;
}
static void mock_fanout_release(void *user, void *handle) {
    (void)user;
    MockFanoutSlot *s = (MockFanoutSlot *)handle;
    if (s->started) pthread_join(s->thr, NULL);
    close(s->wake_efd);
    pthread_cond_destroy(&s->cv);
    pthread_mutex_destroy(&s->mu);
    atomic_fetch_sub(&s->be->active_count, 1);
    if (s->be->global_live_slots) {
        atomic_fetch_sub(s->be->global_live_slots, 1);
    }
    atomic_fetch_add(&s->be->released_count, 1);
    free(s);
}
static int mock_fanout_cached_tokens(void *user, void *handle) {
    (void)handle;
    return ((MockFanoutBackend *)user)->cached_tokens;
}

static const TriPiFanoutExecOps k_mock_fanout_ops = {
    .submit_choice  = mock_fanout_submit,
    .wake_fd        = mock_fanout_wake_fd,
    .drain_chunks   = mock_fanout_drain_chunks,
    .is_done        = mock_fanout_is_done,
    .was_cancelled  = mock_fanout_was_cancelled,
    .was_timed_out  = mock_fanout_was_timed_out,
    .cancel         = mock_fanout_cancel,
    .wait_done      = mock_fanout_wait_done,
    .release        = mock_fanout_release,
    .cached_tokens  = mock_fanout_cached_tokens,
    .was_prefix_hit = NULL,
};

/* ============================================================================
 * Suite 2: `best_of` Offline Ranking, Length Norm, Deterministic Ties,
 *          Failure Demotion & ALL-Candidate Billed Usage + H2 Reconciliation
 * ============================================================================ */
static void make_test_scoped_auth(TriPiAuth *auth, TriPiAuthPrincipal *out_princ,
                                  uint64_t max_conc, uint64_t tpm) {
    const char *raw_tok = "sk-fanout-test-secret-0123456789abcdef";
    char sha_hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(raw_tok, strlen(raw_tok), sha_hex);

    char cfg_json[1024];
    snprintf(cfg_json, sizeof(cfg_json),
             "{\"keys\":[{\"key_id\":\"k1\",\"tenant_id\":\"tenant-x1\",\"key_sha256\":\"%s\","
             "\"scopes\":[\"inference\"],\"rpm\":1000,\"max_concurrent\":%llu,\"tpm\":%llu}]}",
             sha_hex, (unsigned long long)max_conc, (unsigned long long)tpm);
    char err[256] = {0};
    CHECK(tripi_auth_init_from_json(auth, cfg_json, strlen(cfg_json), err, sizeof(err)) == 0,
          "tripi_auth_init_from_json failed: %s", err);

    TriPiAuthRawHeader rh = { "Authorization", 13u, "Bearer sk-fanout-test-secret-0123456789abcdef", 45u };
    TriPiAuthExtractedHeaders ext;
    CHECK(tripi_auth_parse_raw_headers(&rh, 1u, &ext, err, sizeof(err)) == 0,
          "parse raw headers failed: %s", err);
    TriPiHttpAuthzDecision dec;
    memset(&dec, 0, sizeof(dec));
    CHECK(tripi_auth_authorize_extracted(auth, "POST", "/v1/chat/completions", 64u,
                                         &ext, NULL, out_princ, &dec) == 0 &&
          dec.action == TRIPI_HTTP_AUTHZ_ALLOW,
          "authorize_extracted failed");
}

static void test_suite2_best_of_ranking_and_billing(void) {
    printf("  [Suite 2] best_of offline ranking, length norm, ties, failure demotion & ALL-candidate billing...\n");

    /* Pure unit test of tripi_fanout_score_sequence & tripi_fanout_rank_candidates */
    CHECK(fabs(tripi_fanout_score_sequence(-2.0, 4, 1.0) - (-0.5)) < 1e-9, "alpha=1.0 mean logprob");
    CHECK(fabs(tripi_fanout_score_sequence(-2.0, 4, 0.0) - (-2.0)) < 1e-9, "alpha=0.0 raw sum");
    CHECK(fabs(tripi_fanout_score_sequence(-2.0, 4, 0.5) - (-1.0)) < 1e-9, "alpha=0.5 sqrt norm");
    CHECK(tripi_fanout_score_sequence(-1.0, 0, 1.0) == -INFINITY, "empty sequence -> -INF");

    /* End-to-end best_of=5, n=2 with H2 quota reconciliation */
    MockFanoutBackend be;
    memset(&be, 0, sizeof(be));
    be.fail_submit_at_choice = -1;
    be.use_custom_scripts    = true;
    be.n_prompt              = 20;
    be.cached_tokens         = 8;

    /* Candidate 0: 4 tokens, sum=-1.20 -> mean=-0.30 (rank 3 under alpha=1.0, rank 1 under alpha=0.0!) */
    be.scripts[0].n_tokens = 4;
    for (int i = 0; i < 4; i++) {
        be.scripts[0].tok_ids[i] = 10 + i;
        be.scripts[0].per_tok_logprob[i] = -0.30;
        snprintf(be.scripts[0].pieces[i], sizeof(be.scripts[0].pieces[i]), "A%d", i);
    }
    /* Candidate 1: 8 tokens, sum=-1.60 -> mean=-0.20 (EXACT TIE with candidate 3 -> lower orig_index 1 wins!) */
    be.scripts[1].n_tokens = 8;
    for (int i = 0; i < 8; i++) {
        be.scripts[1].tok_ids[i] = 20 + i;
        be.scripts[1].per_tok_logprob[i] = -0.20;
        snprintf(be.scripts[1].pieces[i], sizeof(be.scripts[1].pieces[i]), "B%d", i);
    }
    /* Candidate 2: failed execution -> MUST rank last */
    be.scripts[2].n_tokens = 3;
    be.scripts[2].force_fail_exec = true;
    for (int i = 0; i < 3; i++) {
        be.scripts[2].tok_ids[i] = 30 + i;
        be.scripts[2].per_tok_logprob[i] = -0.01;
        snprintf(be.scripts[2].pieces[i], sizeof(be.scripts[2].pieces[i]), "F%d", i);
    }
    /* Candidate 3: 5 tokens, sum=-1.00 -> mean=-0.20 (ties candidate 1 on mean=-0.20 -> ranks #2!) */
    be.scripts[3].n_tokens = 5;
    for (int i = 0; i < 5; i++) {
        be.scripts[3].tok_ids[i] = 40 + i;
        be.scripts[3].per_tok_logprob[i] = -0.20;
        snprintf(be.scripts[3].pieces[i], sizeof(be.scripts[3].pieces[i]), "C%d", i);
    }
    /* Candidate 4: 6 tokens, sum=-3.00 -> mean=-0.50 (rank 4) */
    be.scripts[4].n_tokens = 6;
    for (int i = 0; i < 6; i++) {
        be.scripts[4].tok_ids[i] = 50 + i;
        be.scripts[4].per_tok_logprob[i] = -0.50;
        snprintf(be.scripts[4].pieces[i], sizeof(be.scripts[4].pieces[i]), "D%d", i);
    }

    TriPiAuth auth;
    TriPiAuthPrincipal princ;
    make_test_scoped_auth(&auth, &princ, 8u, 10000u);

    TriPiFanoutPolicy pol;
    tripi_fanout_policy_default(&pol);
    TriPiFanoutSpec spec = { .n = 2, .best_of = 5, .stream = false, .length_norm_alpha = 1.0 };

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new = 16;
    gp.seed    = 777ULL;
    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);
    opts.logprobs = true;

    TriPiFanoutAuthQuotaCtx aq = { .auth = &auth, .principal = &princ, .route_class = TRIPI_AUTH_ROUTE_INFERENCE };
    TriPiFanoutError ferr;
    TriPiFanoutManager *mgr = tripi_fanout_create(
        &spec, &pol, be.n_prompt, &gp, &opts,
        &k_tripi_fanout_auth_quota_ops, &aq,
        &k_mock_fanout_ops, &be, &ferr);
    CHECK(mgr != NULL, "fanout_create failed: %s", ferr.message);

    TriPiFanoutResult fres;
    CHECK(tripi_fanout_run_buffered(mgr, -1, -1, &fres) == 0, "run_buffered failed");
    tripi_fanout_destroy(mgr);

    /* Winners MUST be orig_index 1 (index 0) and orig_index 3 (index 1) due to deterministic tie-break! */
    CHECK(fres.n_winners == 2, "expected 2 winners, got %d", fres.n_winners);
    CHECK(fres.winners[0].output_index == 0u && fres.winners[0].orig_index == 1u,
          "expected winner[0] orig=1, got orig=%u score=%.4f",
          fres.winners[0].orig_index, fres.winners[0].rank_score);
    CHECK(fres.winners[1].output_index == 1u && fres.winners[1].orig_index == 3u,
          "expected winner[1] orig=3, got orig=%u score=%.4f",
          fres.winners[1].orig_index, fres.winners[1].rank_score);
    CHECK(fabs(fres.winners[0].rank_score - (-0.20)) < 1e-5, "winner[0] score mismatch");
    CHECK(fabs(fres.winners[1].rank_score - (-0.20)) < 1e-5, "winner[1] score mismatch");
    CHECK(fres.winners[0].logprobs.count == 8u, "winner[0] logprobs entries preserved");

    /* Billed usage MUST sum ALL 5 candidates: 4 + 8 + 3 + 5 + 6 = 26 (NOT just winner 8+5=13!) */
    CHECK(fres.usage.prompt_tokens == 20, "prompt_tokens=%d", fres.usage.prompt_tokens);
    CHECK(fres.usage.winner_completion_tokens == 13, "winner_completion_tokens=%d",
          fres.usage.winner_completion_tokens);
    CHECK(fres.usage.completion_tokens == 26,
          "expected ALL-candidate billed completion_tokens=26, got %d",
          fres.usage.completion_tokens);
    CHECK(fres.usage.total_tokens == 46, "total_tokens=%d", fres.usage.total_tokens);

    /* Verify H2 reconciled ALL 20 + 26 = 46 tokens and released in_flight back to 0! */
    TriPiAuthQuotaSnapshot snap;
    CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0, "snapshot failed");
    CHECK(snap.in_flight == 0u, "in_flight leaked: %llu", (unsigned long long)snap.in_flight);
    CHECK(snap.tokens_in_window == 46u,
          "H2 must reconcile ALL-candidate tokens (46), got %llu",
          (unsigned long long)snap.tokens_in_window);
    tripi_fanout_result_free(&fres);

    /* Now verify alpha = 0.0 (unnormalized sum): candidate 3 (sum=-1.00) beats candidate 0 (-1.20) & 1 (-1.60)! */
    spec.length_norm_alpha = 0.0;
    mgr = tripi_fanout_create(&spec, &pol, be.n_prompt, &gp, &opts, NULL, NULL,
                              &k_mock_fanout_ops, &be, &ferr);
    CHECK(mgr != NULL, "fanout_create alpha=0 failed");
    CHECK(tripi_fanout_run_buffered(mgr, -1, -1, &fres) == 0, "run_buffered alpha=0 failed");
    tripi_fanout_destroy(mgr);
    CHECK(fres.winners[0].orig_index == 3u && fres.winners[1].orig_index == 0u,
          "alpha=0.0 expected orig [3, 0], got [%u, %u]",
          fres.winners[0].orig_index, fres.winners[1].orig_index);
    tripi_fanout_result_free(&fres);

    CHECK(atomic_load(&be.active_count) == 0, "leaked mock slots");
    tripi_req_opts_destroy(&opts);
    tripi_auth_destroy(&auth);
}

/* ============================================================================
 * Suite 3: H2 Aggregate Quota Limits, Partial-Admission Rollback & Exhaustion
 * ============================================================================ */
static void test_suite3_quota_rollback_and_exhaustion(void) {
    printf("  [Suite 3] H2 aggregate quota reservation, partial-admission rollback & exhaustion...\n");

    TriPiAuth auth;
    TriPiAuthPrincipal princ;
    /* Tenant ceiling: max_concurrent = 3, tpm = 500 */
    make_test_scoped_auth(&auth, &princ, 3u, 500u);

    TriPiFanoutPolicy pol;
    tripi_fanout_policy_default(&pol);
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new = 10;
    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);

    TriPiFanoutAuthQuotaCtx aq = { .auth = &auth, .principal = &princ, .route_class = TRIPI_AUTH_ROUTE_INFERENCE };
    MockFanoutBackend be;
    memset(&be, 0, sizeof(be));
    be.fail_submit_at_choice = -1;
    be.n_prompt = 10;

    /* Case A: best_of=4 exceeds tenant max_concurrent=3 -> MUST reject 429 with 0 slots submitted & 0 leak */
    {
        TriPiFanoutSpec spec = { .n = 4, .best_of = 4, .stream = false, .length_norm_alpha = 1.0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr = tripi_fanout_create(
            &spec, &pol, 10, &gp, &opts,
            &k_tripi_fanout_auth_quota_ops, &aq,
            &k_mock_fanout_ops, &be, &ferr);
        CHECK(mgr == NULL && ferr.http_status == 429,
              "expected 429 on concurrency ceiling, got mgr=%p st=%d", (void *)mgr, ferr.http_status);
        CHECK(atomic_load(&be.submitted_count) == 0, "no child slot should submit when quota denied");
        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0, "snapshot failed");
        CHECK(snap.in_flight == 0u && snap.tokens_in_window == 0u,
              "leaked quota after concurrency rejection: in_flight=%llu toks=%llu",
              (unsigned long long)snap.in_flight, (unsigned long long)snap.tokens_in_window);
    }

    /* Case B: TPM exhaustion: 10 prompt + 3 * 200 = 610 > tpm(500) -> reject 429 cleanly */
    {
        TriPiGenParams big_gp = gp;
        big_gp.max_new = 200;
        TriPiFanoutSpec spec = { .n = 3, .best_of = 3, .stream = false, .length_norm_alpha = 1.0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr = tripi_fanout_create(
            &spec, &pol, 10, &big_gp, &opts,
            &k_tripi_fanout_auth_quota_ops, &aq,
            &k_mock_fanout_ops, &be, &ferr);
        CHECK(mgr == NULL && ferr.http_status == 429,
              "expected 429 on TPM exhaustion, got st=%d", ferr.http_status);
        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0, "snapshot failed");
        CHECK(snap.in_flight == 0u && snap.tokens_in_window == 0u, "TPM reject leaked reservation");
    }

    /* Case C: Partial-admission rollback — child #2 of 3 fails admission with 503.
     * MUST cancel, wait, and release children #0 and #1, AND reconcile aggregate quota to 0! */
    {
        be.fail_submit_at_choice = 2;
        be.fail_submit_http      = 503;
        TriPiFanoutSpec spec = { .n = 3, .best_of = 3, .stream = false, .length_norm_alpha = 1.0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr = tripi_fanout_create(
            &spec, &pol, 10, &gp, &opts,
            &k_tripi_fanout_auth_quota_ops, &aq,
            &k_mock_fanout_ops, &be, &ferr);
        CHECK(mgr == NULL && ferr.http_status == 503,
              "expected 503 on partial admission failure, got st=%d", ferr.http_status);
        CHECK(atomic_load(&be.submitted_count) == 2, "expected 2 submitted before failure at #2");
        CHECK(atomic_load(&be.cancelled_count) == 2, "both previously admitted slots must be cancelled");
        CHECK(atomic_load(&be.released_count) == 2 && atomic_load(&be.active_count) == 0,
              "all previously admitted slots must be released cleanly");
        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0, "snapshot failed");
        CHECK(snap.in_flight == 0u && snap.tokens_in_window == 0u,
              "partial-admission rollback leaked H2 quota: in_flight=%llu toks=%llu",
              (unsigned long long)snap.in_flight, (unsigned long long)snap.tokens_in_window);
    }

    /* Case D: Immediate slot 0 exhaustion -> clean rollback */
    {
        be.fail_submit_at_choice = 0;
        be.fail_submit_http      = 503;
        TriPiFanoutSpec spec = { .n = 2, .best_of = 2, .stream = true, .length_norm_alpha = 1.0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr = tripi_fanout_create(
            &spec, &pol, 10, &gp, &opts,
            &k_tripi_fanout_auth_quota_ops, &aq,
            &k_mock_fanout_ops, &be, &ferr);
        CHECK(mgr == NULL && ferr.http_status == 503, "expected 503 on slot 0 exhaustion");
        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0, "snapshot failed");
        CHECK(snap.in_flight == 0u && snap.tokens_in_window == 0u, "slot 0 reject leaked quota");
    }

    /* Case E: Active multi-slot H2 in_flight accounting & overlapping concurrency enforcement.
     * Tenant max_concurrent = 3:
     *   1. Active fan-out A (best_of=2) MUST report snap.in_flight == 2 (not 1!).
     *   2. Overlapping fan-out B (best_of=2) -> 2 + 2 = 4 > 3 MUST fail 429 & leave in_flight == 2.
     *   3. Overlapping fan-out C (best_of=1) -> 2 + 1 = 3 <= 3 MUST succeed & report in_flight == 3.
     *   4. Overlapping fan-out D (best_of=1) -> 3 + 1 = 4 > 3 MUST fail 429 & leave in_flight == 3.
     *   5. Completing/destroying A and C MUST return in_flight == 0. */
    {
        MockFanoutBackend be_a, be_b, be_c;
        memset(&be_a, 0, sizeof(be_a));
        memset(&be_b, 0, sizeof(be_b));
        memset(&be_c, 0, sizeof(be_c));
        be_a.fail_submit_at_choice = -1;
        be_b.fail_submit_at_choice = -1;
        be_c.fail_submit_at_choice = -1;
        be_a.n_prompt = 5;
        be_b.n_prompt = 5;
        be_c.n_prompt = 5;

        TriPiFanoutSpec sp_a = { .n = 2, .best_of = 2, .stream = false, .length_norm_alpha = 1.0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr_a = tripi_fanout_create(
            &sp_a, &pol, 5, &gp, &opts,
            &k_tripi_fanout_auth_quota_ops, &aq,
            &k_mock_fanout_ops, &be_a, &ferr);
        CHECK(mgr_a != NULL, "overlapping test mgr_a failed: %s", ferr.message);

        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0, "snapshot A failed");
        CHECK(snap.in_flight == 2u,
              "active fan-out best_of=2 must hold in_flight==2, got %llu",
              (unsigned long long)snap.in_flight);

        TriPiFanoutSpec sp_b = { .n = 2, .best_of = 2, .stream = false, .length_norm_alpha = 1.0 };
        TriPiFanoutManager *mgr_b = tripi_fanout_create(
            &sp_b, &pol, 5, &gp, &opts,
            &k_tripi_fanout_auth_quota_ops, &aq,
            &k_mock_fanout_ops, &be_b, &ferr);
        CHECK(mgr_b == NULL && ferr.http_status == 429,
              "overlapping best_of=2 on 2/3 must reject 429, got mgr=%p st=%d",
              (void *)mgr_b, ferr.http_status);
        CHECK(atomic_load(&be_b.submitted_count) == 0, "rejected overlapping fan-out must submit 0 slots");
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0 && snap.in_flight == 2u,
              "failed overlap must preserve in_flight==2, got %llu",
              (unsigned long long)snap.in_flight);

        TriPiFanoutSpec sp_c = { .n = 1, .best_of = 1, .stream = false, .length_norm_alpha = 1.0 };
        TriPiFanoutManager *mgr_c = tripi_fanout_create(
            &sp_c, &pol, 5, &gp, &opts,
            &k_tripi_fanout_auth_quota_ops, &aq,
            &k_mock_fanout_ops, &be_c, &ferr);
        CHECK(mgr_c != NULL, "exact-fit overlap best_of=1 on 2/3 must succeed: %s", ferr.message);
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0 && snap.in_flight == 3u,
              "active A(2)+C(1) must hold in_flight==3, got %llu",
              (unsigned long long)snap.in_flight);

        TriPiFanoutManager *mgr_d = tripi_fanout_create(
            &sp_c, &pol, 5, &gp, &opts,
            &k_tripi_fanout_auth_quota_ops, &aq,
            &k_mock_fanout_ops, &be_b, &ferr);
        CHECK(mgr_d == NULL && ferr.http_status == 429,
              "saturated 3/3 must reject 429, got mgr=%p st=%d", (void *)mgr_d, ferr.http_status);

        TriPiFanoutResult ra, rc_res;
        CHECK(tripi_fanout_run_buffered(mgr_a, -1, -1, &ra) == 0, "mgr_a buffered run failed");
        tripi_fanout_result_free(&ra);
        tripi_fanout_destroy(mgr_a);
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0 && snap.in_flight == 1u,
              "after A completes, in_flight must drop to 1 (got %llu)",
              (unsigned long long)snap.in_flight);

        CHECK(tripi_fanout_run_buffered(mgr_c, -1, -1, &rc_res) == 0, "mgr_c buffered run failed");
        tripi_fanout_result_free(&rc_res);
        tripi_fanout_destroy(mgr_c);
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0 && snap.in_flight == 0u,
              "after A & C complete, in_flight must return to 0 (got %llu)",
              (unsigned long long)snap.in_flight);
    }

    tripi_req_opts_destroy(&opts);
    tripi_auth_destroy(&auth);
}

/* ============================================================================
 * Suite 4: Streaming `n > 1` Interleaving + Cascade Disconnect Cancellation
 * ============================================================================ */
typedef struct {
    int  choice_chunks[TRIPI_FANOUT_HARD_MAX_N];
    bool choice_done[TRIPI_FANOUT_HARD_MAX_N];
    int  transitions;
    int  last_choice;
    int  total_chunks;
    int  fail_after_chunks; /* >0 -> return -1 after N chunks */
} StreamRec;

static int stream_rec_cb(const TriPiFanoutStreamEvent *ev, void *user) {
    StreamRec *sr = (StreamRec *)user;
    if (ev->kind == TRIPI_FANOUT_EV_CHUNK) {
        CHECK(ev->choice_index < TRIPI_FANOUT_HARD_MAX_N, "bad choice_index");
        sr->choice_chunks[ev->choice_index]++;
        if (sr->last_choice >= 0 && (int)ev->choice_index != sr->last_choice) {
            sr->transitions++;
        }
        sr->last_choice = (int)ev->choice_index;
        sr->total_chunks++;
        if (sr->fail_after_chunks > 0 && sr->total_chunks >= sr->fail_after_chunks) {
            return -1;
        }
    } else if (ev->kind == TRIPI_FANOUT_EV_CHOICE_DONE) {
        CHECK(ev->choice_index < TRIPI_FANOUT_HARD_MAX_N, "bad choice_index on done");
        CHECK(!sr->choice_done[ev->choice_index], "duplicate CHOICE_DONE for %u", ev->choice_index);
        sr->choice_done[ev->choice_index] = true;
    }
    return 0;
}

typedef struct {
    int peer_fd;
    int delay_ms;
} DelayedCloseArgs;

static void *delayed_close_thread(void *arg) {
    DelayedCloseArgs *a = (DelayedCloseArgs *)arg;
    usleep((useconds_t)a->delay_ms * 1000u);
    close(a->peer_fd);
    return NULL;
}

static void test_suite4_streaming_interleaving_and_cascade_cancel(void) {
    printf("  [Suite 4] streaming n>1 interleaving & cascade disconnect cancellation...\n");

    TriPiFanoutPolicy pol;
    tripi_fanout_policy_default(&pol);
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new = 16;
    gp.seed    = 99ULL;
    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);

    /* 4A: Interleaved streaming across n = 3 choices */
    {
        MockFanoutBackend be;
        memset(&be, 0, sizeof(be));
        be.fail_submit_at_choice = -1;
        be.use_custom_scripts    = true;
        be.n_prompt              = 12;
        for (int c = 0; c < 3; c++) {
            be.scripts[c].n_tokens = 5;
            be.scripts[c].delay_ms_per_tok = 4;
            for (int t = 0; t < 5; t++) {
                be.scripts[c].tok_ids[t] = 10 + c * 10 + t;
                be.scripts[c].per_tok_logprob[t] = -0.25;
                snprintf(be.scripts[c].pieces[t], sizeof(be.scripts[c].pieces[t]), "c%dt%d", c, t);
            }
        }
        TriPiFanoutSpec spec = { .n = 3, .best_of = 3, .stream = true, .length_norm_alpha = 1.0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr = tripi_fanout_create(
            &spec, &pol, 12, &gp, &opts, NULL, NULL, &k_mock_fanout_ops, &be, &ferr);
        CHECK(mgr != NULL, "stream fanout create failed");

        StreamRec sr;
        memset(&sr, 0, sizeof(sr));
        sr.last_choice = -1;
        TriPiFanoutUsage usage;
        CHECK(tripi_fanout_run_stream(mgr, -1, -1, stream_rec_cb, &sr, &usage) == 0,
              "run_stream failed");
        tripi_fanout_destroy(mgr);

        for (int c = 0; c < 3; c++) {
            CHECK(sr.choice_chunks[c] == 5, "choice %d chunks=%d", c, sr.choice_chunks[c]);
            CHECK(sr.choice_done[c], "choice %d missing CHOICE_DONE", c);
        }
        CHECK(sr.transitions >= 3, "expected interleaved choice transitions, got %d", sr.transitions);
        CHECK(usage.prompt_tokens == 12 && usage.completion_tokens == 15 && usage.total_tokens == 27,
              "stream usage mismatch: p=%d c=%d t=%d",
              usage.prompt_tokens, usage.completion_tokens, usage.total_tokens);
        CHECK(atomic_load(&be.active_count) == 0, "leaked slots after stream");
    }

    /* 4B: Cascade cancellation via real socketpair disconnect mid-stream */
    {
        int sv[2] = { -1, -1 };
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair failed");

        MockFanoutBackend be;
        memset(&be, 0, sizeof(be));
        be.fail_submit_at_choice = -1;
        be.use_custom_scripts    = true;
        be.n_prompt              = 10;
        for (int c = 0; c < 4; c++) {
            be.scripts[c].n_tokens = 25;
            be.scripts[c].delay_ms_per_tok = 20;
            for (int t = 0; t < 25; t++) {
                be.scripts[c].tok_ids[t] = 1 + t;
                be.scripts[c].per_tok_logprob[t] = -0.3;
                snprintf(be.scripts[c].pieces[t], sizeof(be.scripts[c].pieces[t]), "z");
            }
        }
        TriPiFanoutSpec spec = { .n = 4, .best_of = 4, .stream = true, .length_norm_alpha = 1.0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr = tripi_fanout_create(
            &spec, &pol, 10, &gp, &opts, NULL, NULL, &k_mock_fanout_ops, &be, &ferr);
        CHECK(mgr != NULL, "disconnect stream fanout create failed");

        DelayedCloseArgs dca = { .peer_fd = sv[1], .delay_ms = 30 };
        pthread_t cthr;
        CHECK(pthread_create(&cthr, NULL, delayed_close_thread, &dca) == 0, "pthread_create failed");

        StreamRec sr;
        memset(&sr, 0, sizeof(sr));
        sr.last_choice = -1;
        TriPiFanoutUsage usage;
        int rc = tripi_fanout_run_stream(mgr, sv[0], -1, stream_rec_cb, &sr, &usage);
        pthread_join(cthr, NULL);
        close(sv[0]);
        CHECK(rc != 0, "expected run_stream to fail on client disconnect");
        CHECK(atomic_load(&be.cancelled_count) == 4,
              "ALL 4 child slots must cancel atomically on disconnect, got %d",
              atomic_load(&be.cancelled_count));
        tripi_fanout_destroy(mgr);
        CHECK(atomic_load(&be.active_count) == 0, "leaked slots after stream disconnect");
    }

    /* 4C: Cascade cancellation via real socketpair disconnect mid-buffered best_of wait */
    {
        int sv[2] = { -1, -1 };
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair failed");

        MockFanoutBackend be;
        memset(&be, 0, sizeof(be));
        be.fail_submit_at_choice = -1;
        be.use_custom_scripts    = true;
        be.n_prompt              = 10;
        for (int c = 0; c < 4; c++) {
            be.scripts[c].n_tokens = 25;
            be.scripts[c].delay_ms_per_tok = 20;
            for (int t = 0; t < 25; t++) {
                be.scripts[c].tok_ids[t] = 1 + t;
                be.scripts[c].per_tok_logprob[t] = -0.3;
                snprintf(be.scripts[c].pieces[t], sizeof(be.scripts[c].pieces[t]), "q");
            }
        }
        TriPiFanoutSpec spec = { .n = 2, .best_of = 4, .stream = false, .length_norm_alpha = 1.0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr = tripi_fanout_create(
            &spec, &pol, 10, &gp, &opts, NULL, NULL, &k_mock_fanout_ops, &be, &ferr);
        CHECK(mgr != NULL, "disconnect buffered fanout create failed");

        DelayedCloseArgs dca = { .peer_fd = sv[1], .delay_ms = 25 };
        pthread_t cthr;
        CHECK(pthread_create(&cthr, NULL, delayed_close_thread, &dca) == 0, "pthread_create failed");

        TriPiFanoutResult fres;
        int rc = tripi_fanout_run_buffered(mgr, sv[0], -1, &fres);
        pthread_join(cthr, NULL);
        close(sv[0]);
        CHECK(rc != 0 && fres.any_cancelled, "expected buffered run cancelled on disconnect");
        CHECK(atomic_load(&be.cancelled_count) == 4,
              "ALL 4 child slots must cancel atomically on buffered disconnect, got %d",
              atomic_load(&be.cancelled_count));
        tripi_fanout_result_free(&fres);
        tripi_fanout_destroy(mgr);
        CHECK(atomic_load(&be.active_count) == 0, "leaked slots after buffered disconnect");
    }

    /* 4D: Cascade cancellation via stream callback returning -1 */
    {
        MockFanoutBackend be;
        memset(&be, 0, sizeof(be));
        be.fail_submit_at_choice = -1;
        be.use_custom_scripts    = true;
        be.n_prompt              = 10;
        for (int c = 0; c < 3; c++) {
            be.scripts[c].n_tokens = 20;
            be.scripts[c].delay_ms_per_tok = 10;
            for (int t = 0; t < 20; t++) {
                be.scripts[c].tok_ids[t] = 1 + t;
                be.scripts[c].per_tok_logprob[t] = -0.2;
                snprintf(be.scripts[c].pieces[t], sizeof(be.scripts[c].pieces[t]), "w");
            }
        }
        TriPiFanoutSpec spec = { .n = 3, .best_of = 3, .stream = true, .length_norm_alpha = 1.0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr = tripi_fanout_create(
            &spec, &pol, 10, &gp, &opts, NULL, NULL, &k_mock_fanout_ops, &be, &ferr);
        CHECK(mgr != NULL, "cb-error fanout create failed");

        StreamRec sr;
        memset(&sr, 0, sizeof(sr));
        sr.last_choice = -1;
        sr.fail_after_chunks = 2;
        TriPiFanoutUsage usage;
        int rc = tripi_fanout_run_stream(mgr, -1, -1, stream_rec_cb, &sr, &usage);
        CHECK(rc != 0, "expected run_stream to abort on callback error");
        CHECK(atomic_load(&be.cancelled_count) == 3,
              "all 3 slots must cancel on callback write error, got %d",
              atomic_load(&be.cancelled_count));
        tripi_fanout_destroy(mgr);
        CHECK(atomic_load(&be.active_count) == 0, "leaked slots after cb cancel");
    }

    tripi_req_opts_destroy(&opts);
}

/* ============================================================================
 * Real TriPiScheduler Bridge for Fan-Out + Extended Sampler + S7 + R7 Suites
 * ============================================================================ */
typedef struct {
    TriPiScheduler *sched;
    const int32_t  *prompt_ids;
    int32_t         n_prompt;
    int32_t         prefix_len;
} SchedFanoutBridge;

static int sched_bridge_submit(void *user, uint32_t choice_index,
                               const TriPiGenParams *child_gp,
                               const TriPiReqOptions *child_opts,
                               bool stream, bool pin_shared_prefix,
                               void **out_handle, TriPiFanoutError *err) {
    (void)choice_index;
    SchedFanoutBridge *b = (SchedFanoutBridge *)user;
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids     = b->prompt_ids;
    sub.n_prompt       = b->n_prompt;
    sub.prefix_len     = b->prefix_len;
    sub.pin_checkpoint = pin_shared_prefix && (b->prefix_len >= 16);
    sub.stream         = stream;
    sub.gp             = *child_gp;
    sub.opts           = child_opts;
    sub.tenant_id      = "default";
    TriPiSchedSubmitStatus st = TRIPI_SCHED_OK;
    TriPiSchedReq *r = tripi_scheduler_submit_ex(b->sched, &sub, &st);
    if (!r) {
        if (err) {
            err->http_status = 503;
            snprintf(err->message, sizeof(err->message), "scheduler submit failed (%d)", (int)st);
        }
        return -1;
    }
    *out_handle = r;
    return 0;
}
static int sched_bridge_wake_fd(void *u, void *h) { (void)u; return tripi_sched_req_wake_fd((const TriPiSchedReq *)h); }
static int sched_bridge_drain(void *u, void *h, TriPiSseChunkCb cb, void *cu) {
    (void)u; return tripi_sched_req_drain_chunks((TriPiSchedReq *)h, cb, cu);
}
static bool sched_bridge_is_done(void *u, void *h) { (void)u; return tripi_sched_req_is_done((const TriPiSchedReq *)h); }
static bool sched_bridge_was_canc(void *u, void *h) { (void)u; return tripi_sched_req_was_cancelled((const TriPiSchedReq *)h); }
static bool sched_bridge_was_to(void *u, void *h) { (void)u; return tripi_sched_req_was_timed_out((const TriPiSchedReq *)h); }
static void sched_bridge_cancel(void *u, void *h, const char *r) { (void)u; tripi_sched_req_cancel((TriPiSchedReq *)h, r); }
static int sched_bridge_wait_done(void *u, void *h, int32_t **oi, int *on,
                                  char **ot, size_t *otl, TriPiGenStats *ost) {
    (void)u;
    int32_t *ids = NULL;
    int n = 0;
    int rc = tripi_sched_req_wait_done((TriPiSchedReq *)h, &ids, &n, ost);
    if (rc != 0) { free(ids); return rc; }
    if (ot) {
        size_t tl = 0u;
        *ot = tripi_tok_decode(NULL, ids, n, true, &tl);
        if (otl) *otl = tl;
    }
    if (oi) { *oi = ids; if (on) *on = n; }
    else { free(ids); }
    return 0;
}
static void sched_bridge_release(void *u, void *h) { (void)u; tripi_sched_req_release((TriPiSchedReq *)h); }
static int  sched_bridge_cached(void *u, void *h) { (void)u; return tripi_sched_req_cached_tokens((const TriPiSchedReq *)h); }

static const TriPiFanoutExecOps k_sched_bridge_ops = {
    .submit_choice  = sched_bridge_submit,
    .wake_fd        = sched_bridge_wake_fd,
    .drain_chunks   = sched_bridge_drain,
    .is_done        = sched_bridge_is_done,
    .was_cancelled  = sched_bridge_was_canc,
    .was_timed_out  = sched_bridge_was_to,
    .cancel         = sched_bridge_cancel,
    .wait_done      = sched_bridge_wait_done,
    .release        = sched_bridge_release,
    .cached_tokens  = sched_bridge_cached,
    .was_prefix_hit = NULL,
};

/* ============================================================================
 * Suite 5: Real TriPiScheduler — Seeded `n > 1` vs Serial Parity,
 *          Independent Per-Choice Grammar & Stop States, Extended Sampler
 *          (`sample_row_from_h`), S7 Adapter Batch Isolation, & R7 Prefix Index
 * ============================================================================ */
typedef struct {
    TriPiJsonBuf acc[3];
    bool         done[3];
    int          chunks[3];
} RealStreamGrammarAcc;

static int real_stream_grammar_cb(const TriPiFanoutStreamEvent *ev, void *user) {
    RealStreamGrammarAcc *a = (RealStreamGrammarAcc *)user;
    if (!a || !ev || ev->choice_index >= 3u) return -1;
    if (ev->kind == TRIPI_FANOUT_EV_CHUNK && ev->piece && ev->piece_len > 0u) {
        tripi_jb_raw(&a->acc[ev->choice_index], ev->piece, ev->piece_len);
        a->chunks[ev->choice_index]++;
    } else if (ev->kind == TRIPI_FANOUT_EV_CHOICE_DONE) {
        a->done[ev->choice_index] = true;
    }
    return 0;
}

static void test_suite5_real_scheduler_fanout_sampler_s7_r7(void) {
    printf("  [Suite 5] Real TriPiScheduler: n>1 serial parity, E4/E5/X2 sample_row_from_h, S7 isolation & R7 prefix index...\n");

    TriPiEngine eng;
    SynBackend sb;
    syn_engine_init(&eng, &sb);

    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 4;
    scfg.max_total_slots  = 16;
    scfg.max_prefix_slots = 4;
    scfg.force_batch_path = true;

    TriPiScheduler *sched = tripi_scheduler_create(&eng, &scfg);
    CHECK(sched != NULL, "tripi_scheduler_create failed");

    const int32_t prompt[20] = {
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        21, 22, 23, 24, 25, 26, 27, 28, 29, 30
    };

    /* 5A: Seeded n = 4 fan-out vs 4 independent serial seeded runs -> EXACT token-for-token parity! */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 8;
        gp.temperature = 0.85f;
        gp.top_k       = 32;
        gp.top_p       = 0.92f;
        gp.seed        = 202607ULL;

        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        opts.logprobs     = true;
        opts.top_logprobs = 4;
        opts.min_p        = 0.05f;
        opts.presence_penalty  = 0.4f;
        opts.frequency_penalty = 0.2f;

        /* 4 independent serial runs with derived seeds */
        int32_t serial_ids[4][16];
        int     serial_n[4] = {0};
        double  serial_lp_sum[4] = {0};
        for (uint32_t ci = 0u; ci < 4u; ci++) {
            TriPiGenParams sgp = gp;
            sgp.seed = tripi_fanout_derive_seed(gp.seed, true, ci);

            TriPiFanoutLogprobCollector lpc;
            CHECK(tripi_fanout_lp_init(&lpc, true, true) == 0, "lp_init failed");
            TriPiReqOptions sopts;
            CHECK(tripi_req_opts_clone(&opts, &sopts) == 0, "clone failed");
            sopts.logprob_sink      = tripi_fanout_lp_sink_cb;
            sopts.logprob_sink_user = &lpc;

            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = prompt;
            sub.n_prompt   = 20;
            sub.prefix_len = 16;
            sub.gp         = sgp;
            sub.opts       = &sopts;
            sub.tenant_id  = "default";
            TriPiSchedReq *sr = tripi_scheduler_submit(sched, &sub);
            CHECK(sr != NULL, "serial submit %u failed", ci);
            int32_t *gids = NULL;
            int ng = 0;
            TriPiGenStats gst;
            CHECK(tripi_sched_req_wait_done(sr, &gids, &ng, &gst) == 0, "serial wait %u failed", ci);
            tripi_sched_req_release(sr);
            CHECK(ng == 8, "expected 8 gen tokens, got %d", ng);
            memcpy(serial_ids[ci], gids, (size_t)ng * sizeof(int32_t));
            serial_n[ci] = ng;
            free(gids);
            int32_t lpcnt = 0;
            tripi_fanout_lp_snapshot_sum(&lpc, &serial_lp_sum[ci], &lpcnt);
            CHECK(lpcnt == 8 && lpc.buf.count == 8u, "expected 8 logprobs entries, got %d", lpcnt);
            CHECK(lpc.buf.items[0].n_top_logprobs == 4, "expected top_logprobs=4, got %d",
                  lpc.buf.items[0].n_top_logprobs);
            tripi_fanout_lp_destroy(&lpc);
            tripi_req_opts_destroy(&sopts);
        }

        /* Now run n=4 via TriPiFanoutManager on the SAME real TriPiScheduler */
        TriPiFanoutPolicy pol;
        tripi_fanout_policy_default(&pol);
        TriPiFanoutSpec fspec = {
            .n                 = 4,
            .best_of           = 4,
            .stream            = false,
            .has_base_seed     = true,
            .base_seed         = gp.seed,
            .length_norm_alpha = 1.0,
        };
        SchedFanoutBridge bridge = { .sched = sched, .prompt_ids = prompt, .n_prompt = 20, .prefix_len = 16 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *fmgr = tripi_fanout_create(
            &fspec, &pol, 20, &gp, &opts, NULL, NULL, &k_sched_bridge_ops, &bridge, &ferr);
        CHECK(fmgr != NULL, "real sched fanout create failed: %s", ferr.message);
        TriPiFanoutResult fres;
        CHECK(tripi_fanout_run_buffered(fmgr, -1, -1, &fres) == 0, "real sched fanout run failed");
        tripi_fanout_destroy(fmgr);

        CHECK(fres.n_winners == 4, "expected 4 choices");
        for (int ci = 0; ci < 4; ci++) {
            CHECK(fres.winners[ci].output_index == (uint32_t)ci &&
                  fres.winners[ci].orig_index == (uint32_t)ci,
                  "stable output index mismatch at %d", ci);
            CHECK(fres.winners[ci].n_gen == serial_n[ci], "len mismatch at choice %d", ci);
            CHECK(memcmp(fres.winners[ci].gen_ids, serial_ids[ci],
                         (size_t)serial_n[ci] * sizeof(int32_t)) == 0,
                  "choice %d token sequence diverged from serial seeded run!", ci);
            CHECK(fabs(fres.winners[ci].sum_logprob - serial_lp_sum[ci]) < 1e-4,
                  "choice %d sum_logprob mismatch: %.6f vs %.6f",
                  ci, fres.winners[ci].sum_logprob, serial_lp_sum[ci]);
        }
        /* Choices with different seeds must actually diverge from one another under temp=0.85 */
        bool any_diff = false;
        for (int ci = 1; ci < 4; ci++) {
            if (memcmp(fres.winners[0].gen_ids, fres.winners[ci].gen_ids,
                       (size_t)serial_n[0] * sizeof(int32_t)) != 0) {
                any_diff = true;
                break;
            }
        }
        CHECK(any_diff, "different derived seeds should produce distinct stochastic choices");
        tripi_fanout_result_free(&fres);
        tripi_req_opts_destroy(&opts);
    }

    /* 5B: Real TriPiScheduler sample_row_from_h() exact parity against tripi_engine_sample_ex_window
     *     AND tripi_engine_sample_advanced (E4 min_p/typical_p/penalties/logit_bias + X2 DRY/XTC/Mirostat v2) */
    {
        /* Compute exact expected step-0 logits for prompt[0..19] */
        uint64_t ref_state = 0x1122334455667788ULL;
        for (int i = 0; i < 20; i++) ref_state = syn_mix(ref_state, prompt[i], i);

        /* Test E4 logit_bias forcing a specific target token (token 42) deterministically */
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 3;
        gp.temperature = 0.0f;
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        CHECK(tripi_req_opts_add_logit_bias(&opts, 42, 50.0f) == 0, "add_logit_bias failed");
        opts.logprobs = true;

        TriPiFanoutLogprobCollector lpc;
        CHECK(tripi_fanout_lp_init(&lpc, true, true) == 0, "lp_init failed");
        opts.logprob_sink      = tripi_fanout_lp_sink_cb;
        opts.logprob_sink_user = &lpc;

        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids = prompt;
        sub.n_prompt   = 20;
        sub.gp         = gp;
        sub.opts       = &opts;
        TriPiSchedReq *r = tripi_scheduler_submit(sched, &sub);
        CHECK(r != NULL, "logit_bias submit failed");
        int32_t *gids = NULL;
        int ng = 0;
        TriPiGenStats gst;
        CHECK(tripi_sched_req_wait_done(r, &gids, &ng, &gst) == 0, "logit_bias wait failed");
        tripi_sched_req_release(r);
        CHECK(ng == 3 && gids[0] == 42 && gids[1] == 42 && gids[2] == 42,
              "logit_bias +50 must force token 42, got [%d,%d,%d]",
              ng > 0 ? gids[0] : -1, ng > 1 ? gids[1] : -1, ng > 2 ? gids[2] : -1);
        CHECK(lpc.buf.count == 3u && isfinite(lpc.buf.items[0].logprob) &&
              lpc.buf.items[0].logprob > -1e-3f,
              "forced token logprob should be near 0.0, got %.6f", lpc.buf.items[0].logprob);
        free(gids);
        tripi_fanout_lp_destroy(&lpc);
        tripi_req_opts_destroy(&opts);

        /* Test X2 DRY + Mirostat v2 step-0 exact parity against direct tripi_engine_sample_advanced */
        TriPiGenParams x2gp;
        tripi_gen_params_default(&x2gp);
        x2gp.max_new     = 4;
        x2gp.temperature = 0.8f;
        x2gp.top_k       = 40;
        x2gp.top_p       = 0.95f;
        x2gp.seed        = 5555ULL;

        TriPiReqOptions x2opts;
        tripi_req_opts_init_default(&x2opts);
        x2opts.dry_multiplier     = 0.8f;
        x2opts.dry_base           = 1.75f;
        x2opts.dry_allowed_length = 2;
        x2opts.mirostat_mode      = 2;
        x2opts.mirostat_tau       = 5.0f;
        x2opts.mirostat_eta       = 0.1f;

        TriPiSchedSubmit x2sub;
        memset(&x2sub, 0, sizeof(x2sub));
        x2sub.prompt_ids = prompt;
        x2sub.n_prompt   = 20;
        x2sub.gp         = x2gp;
        x2sub.opts       = &x2opts;
        TriPiSchedReq *xr = tripi_scheduler_submit(sched, &x2sub);
        CHECK(xr != NULL, "X2 submit failed");
        CHECK(tripi_sched_req_wait_done(xr, &gids, &ng, &gst) == 0, "X2 wait failed");
        tripi_sched_req_release(xr);
        CHECK(ng == 4, "expected 4 X2 tokens, got %d", ng);

        /* Independently step reference tripi_engine_sample_advanced and assert exact token parity! */
        uint64_t rstate = ref_state;
        uint64_t rrng   = x2gp.seed;
        TriPiPenaltyWindow rwin;
        CHECK(tripi_penalty_window_init(&rwin, TRIPI_DRY_DEFAULT_PENALTY_LAST_N, SYN_VOCAB) == 0,
              "rwin init failed");
        TriPiAdvancedSamplerParams apar;
        tripi_advanced_sampler_params_default(&apar);
        apar.dry.multiplier     = x2opts.dry_multiplier;
        apar.dry.base           = x2opts.dry_base;
        apar.dry.allowed_length = x2opts.dry_allowed_length;
        apar.dry.penalty_last_n = TRIPI_DRY_DEFAULT_PENALTY_LAST_N;
        apar.mirostat_v2.enabled = true;
        apar.mirostat_v2.tau     = x2opts.mirostat_tau;
        apar.mirostat_v2.eta     = x2opts.mirostat_eta;
        TriPiMirostatV2State rmiro;
        CHECK(tripi_mirostat_v2_state_init(&rmiro, x2opts.mirostat_tau) == 0, "miro init failed");

        int32_t rgen[8];
        for (int s = 0; s < 4; s++) {
            float lg[SYN_VOCAB];
            syn_logits_from_state(rstate, false, lg);
            TriPiSampleResult sres;
            memset(&sres, 0, sizeof(sres));
            int src = tripi_engine_sample_advanced(
                lg, SYN_VOCAB, &x2gp, &x2opts, &apar, &rmiro, &rwin, rgen, s,
                &rrng, NULL, NULL, &sres);
            CHECK(src == 0, "ref sample_advanced failed at step %d", s);
            CHECK(sres.token_id == gids[s], "X2 step %d mismatch: sched=%d ref=%d",
                  s, gids[s], sres.token_id);
            rgen[s] = sres.token_id;
            tripi_penalty_window_push(&rwin, sres.token_id);
            rstate = syn_mix(rstate, sres.token_id, 20 + s);
        }
        tripi_penalty_window_destroy(&rwin);
        free(gids);
        tripi_req_opts_destroy(&x2opts);
    }

    /* 5C: E5 strict JSON schema grammar masking on real TriPiScheduler (including n=3 streaming
     *     independent per-choice grammar states + "incomplete" finish_reason on budget exhaustion!) */
    {
        sb.allow_eos_logits = true;
        static const char k_schema[] =
            "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"boolean\"}},\"required\":[\"a\"],\"additionalProperties\":false}";

        /* First: budget too tiny (max_new=2) cannot finish {"a":true} -> MUST emit "incomplete"! */
        TriPiGenParams ggp;
        tripi_gen_params_default(&ggp);
        ggp.max_new     = 2;
        ggp.temperature = 0.7f;
        ggp.seed        = 1234ULL;

        TriPiReqOptions gopts;
        tripi_req_opts_init_default(&gopts);
        CHECK(tripi_req_opts_set_constraint(&gopts, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                            k_schema, sizeof(k_schema) - 1u, true) == 0,
              "set_constraint failed");

        TriPiSchedSubmit gsub;
        memset(&gsub, 0, sizeof(gsub));
        gsub.prompt_ids = prompt;
        gsub.n_prompt   = 20;
        gsub.gp         = ggp;
        gsub.opts       = &gopts;
        TriPiSchedReq *gr = tripi_scheduler_submit(sched, &gsub);
        CHECK(gr != NULL, "grammar submit failed");
        int32_t *gids = NULL;
        int ng = 0;
        TriPiGenStats gst;
        CHECK(tripi_sched_req_wait_done(gr, &gids, &ng, &gst) == 0, "grammar wait failed");
        tripi_sched_req_release(gr);
        CHECK(strcmp(gst.finish_reason, "incomplete") == 0,
              "expected grammar budget exhaustion finish_reason='incomplete', got '%s'",
              gst.finish_reason);
        free(gids);

        /* Second: n = 3 fan-out with strict JSON schema & sufficient budget -> ALL 3 choices
         * independently produce valid JSON objects matching the schema! */
        ggp.max_new = 32;
        TriPiFanoutPolicy pol;
        tripi_fanout_policy_default(&pol);
        TriPiFanoutSpec fspec = { .n = 3, .best_of = 3, .stream = false, .length_norm_alpha = 1.0 };
        SchedFanoutBridge bridge = { .sched = sched, .prompt_ids = prompt, .n_prompt = 20, .prefix_len = 0 };
        TriPiFanoutError ferr;
        TriPiFanoutManager *fmgr = tripi_fanout_create(
            &fspec, &pol, 20, &ggp, &gopts, NULL, NULL, &k_sched_bridge_ops, &bridge, &ferr);
        CHECK(fmgr != NULL, "grammar fanout create failed: %s", ferr.message);
        TriPiFanoutResult fres;
        CHECK(tripi_fanout_run_buffered(fmgr, -1, -1, &fres) == 0, "grammar fanout run failed");
        tripi_fanout_destroy(fmgr);

        CHECK(fres.n_winners == 3, "expected 3 grammar winners");
        for (int ci = 0; ci < 3; ci++) {
            CHECK(fres.winners[ci].text != NULL && fres.winners[ci].text_len > 0u,
                  "grammar choice %d empty", ci);
            TriPiJson *parsed = tripi_json_parse(fres.winners[ci].text, fres.winners[ci].text_len);
            CHECK(parsed != NULL && parsed->type == TRIPI_JSON_OBJECT,
                  "grammar choice %d produced invalid JSON: '%s'", ci, fres.winners[ci].text);
            const TriPiJson *ja = tripi_json_get(parsed, "a");
            CHECK(ja != NULL && ja->type == TRIPI_JSON_BOOL,
                  "grammar choice %d missing boolean 'a': '%s'", ci, fres.winners[ci].text);
            tripi_json_free(parsed);
        }
        tripi_fanout_result_free(&fres);

        /* Third: streaming n = 3 on REAL TriPiScheduler with strict JSON schema grammar +
         * independent per-choice stop matcher — each streamed choice must assemble valid JSON! */
        {
            TriPiFanoutSpec sspec = {
                .n                 = 3,
                .best_of           = 3,
                .stream            = true,
                .has_base_seed     = true,
                .base_seed         = 4321ULL,
                .length_norm_alpha = 1.0,
            };
            TriPiFanoutManager *smgr = tripi_fanout_create(
                &sspec, &pol, 20, &ggp, &gopts, NULL, NULL, &k_sched_bridge_ops, &bridge, &ferr);
            CHECK(smgr != NULL, "real sched stream grammar fanout create failed: %s", ferr.message);

            RealStreamGrammarAcc rsa;
            memset(&rsa, 0, sizeof(rsa));
            for (int c = 0; c < 3; c++) tripi_jb_init(&rsa.acc[c], 64u);
            TriPiFanoutUsage su;
            CHECK(tripi_fanout_run_stream(smgr, -1, -1, real_stream_grammar_cb, &rsa, &su) == 0,
                  "real sched stream grammar fanout run_stream failed");
            tripi_fanout_destroy(smgr);

            for (int c = 0; c < 3; c++) {
                CHECK(rsa.done[c] && rsa.chunks[c] > 0 && rsa.acc[c].len > 0u,
                      "streamed grammar choice %d incomplete (done=%d chunks=%d)",
                      c, rsa.done[c] ? 1 : 0, rsa.chunks[c]);
                TriPiJson *pj = tripi_json_parse(rsa.acc[c].buf, rsa.acc[c].len);
                CHECK(pj != NULL && pj->type == TRIPI_JSON_OBJECT,
                      "streamed grammar choice %d invalid JSON: '%s'",
                      c, rsa.acc[c].buf ? rsa.acc[c].buf : "");
                const TriPiJson *ja = tripi_json_get(pj, "a");
                CHECK(ja != NULL && ja->type == TRIPI_JSON_BOOL,
                      "streamed grammar choice %d missing bool 'a'", c);
                tripi_json_free(pj);
                tripi_jb_free(&rsa.acc[c]);
            }
            CHECK(su.completion_tokens > 0 && su.total_tokens == su.prompt_tokens + su.completion_tokens,
                  "streamed grammar usage invalid");
        }
        tripi_req_opts_destroy(&gopts);
        sb.allow_eos_logits = false;
    }

    /* 5D: S7 Adapter Batch Isolation — mismatched adapters MUST NEVER co-batch in batch_forward! */
    {
        atomic_store(&sb.step_delay_us, 15000); /* 15 ms per step so queued requests accumulate */
        pthread_mutex_lock(&sb.batch_mu);
        sb.saw_mixed_tags_in_batch = false;
        pthread_mutex_unlock(&sb.batch_mu);

        TriPiGenParams agp;
        tripi_gen_params_default(&agp);
        agp.max_new     = 3;
        agp.temperature = 0.0f;

        TriPiReqOptions opt_a, opt_b;
        tripi_req_opts_init_default(&opt_a);
        tripi_req_opts_init_default(&opt_b);
        CHECK(tripi_req_opts_add_adapter(&opt_a, "aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111", 1.0f) == 0,
              "add adapter a");
        CHECK(tripi_req_opts_add_adapter(&opt_b, "bbbb2222bbbb2222bbbb2222bbbb2222bbbb2222bbbb2222bbbb2222bbbb2222", 1.0f) == 0,
              "add adapter b");

        int32_t pa[8] = { 101, 10, 11, 12, 13, 14, 15, 16 };
        int32_t pb[8] = { 202, 10, 11, 12, 13, 14, 15, 16 };
        TriPiSchedReq *reqs[4];
        for (int i = 0; i < 4; i++) {
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            sub.prompt_ids = (i % 2 == 0) ? pa : pb;
            sub.n_prompt   = 8;
            sub.gp         = agp;
            sub.opts       = (i % 2 == 0) ? &opt_a : &opt_b;
            reqs[i] = tripi_scheduler_submit(sched, &sub);
            CHECK(reqs[i] != NULL, "adapter submit %d failed", i);
        }
        for (int i = 0; i < 4; i++) {
            CHECK(tripi_sched_req_wait_done(reqs[i], NULL, NULL, NULL) == 0, "adapter wait %d failed", i);
            tripi_sched_req_release(reqs[i]);
        }
        pthread_mutex_lock(&sb.batch_mu);
        bool mixed = sb.saw_mixed_tags_in_batch;
        pthread_mutex_unlock(&sb.batch_mu);
        CHECK(!mixed, "S7 violation: mismatched adapters were co-batched together!");

        atomic_store(&sb.step_delay_us, 0);
        tripi_req_opts_destroy(&opt_a);
        tripi_req_opts_destroy(&opt_b);
    }

    /* 5E: R7 Cross-Process Prefix Index Discovery & Publication via tripi_scheduler_attach_prefix_index() */
    {
        char r7_dir[256];
        snprintf(r7_dir, sizeof(r7_dir), "/tmp/tripi_r7_fanout_test_%d", (int)getpid());
        rm_rf_temp_dir(r7_dir);

        CHECK(tripi_scheduler_attach_prefix_index(sched, r7_dir) == 0,
              "tripi_scheduler_attach_prefix_index failed on sched A");

        TriPiGenParams rgp;
        tripi_gen_params_default(&rgp);
        rgp.max_new     = 4;
        rgp.temperature = 0.0f;

        TriPiSchedSubmit subA;
        memset(&subA, 0, sizeof(subA));
        subA.prompt_ids           = prompt;
        subA.n_prompt             = 20;
        subA.prefix_len           = 16;
        subA.save_turn_checkpoint = true;
        subA.gp                   = rgp;
        snprintf(subA.prefix_id.template_id, sizeof(subA.prefix_id.template_id), "chatml");
        snprintf(subA.prefix_id.tenant_id, sizeof(subA.prefix_id.tenant_id), "tenant-r7");
        snprintf(subA.prefix_id.conversation_id, sizeof(subA.prefix_id.conversation_id), "conv-1");

        TriPiSchedReq *rA = tripi_scheduler_submit(sched, &subA);
        CHECK(rA != NULL, "R7 sched A submit failed");
        int32_t *idsA = NULL;
        int nA = 0;
        CHECK(tripi_sched_req_wait_done(rA, &idsA, &nA, NULL) == 0, "R7 sched A wait failed");
        tripi_sched_req_release(rA);
        CHECK(atomic_load(&sb.serialize_calls) >= 1,
              "R7 sched A must serialize & publish prefix checkpoint to shared prefix index");

        /* Stop sched A and start an independent sched B (simulating a second server process!)
         * attached to the SAME r7_dir with an empty in-memory prefix cache! */
        tripi_scheduler_stop(sched);
        tripi_scheduler_destroy(sched);
        sched = NULL;

        TriPiScheduler *schedB = tripi_scheduler_create(&eng, &scfg);
        CHECK(schedB != NULL, "sched B create failed");
        CHECK(tripi_scheduler_attach_prefix_index(schedB, r7_dir) == 0,
              "tripi_scheduler_attach_prefix_index failed on sched B");

        int prev_deser = atomic_load(&sb.deserialize_calls);
        TriPiSchedSubmit subB = subA;
        subB.save_turn_checkpoint = false;
        TriPiSchedReq *rB = tripi_scheduler_submit(schedB, &subB);
        CHECK(rB != NULL, "R7 sched B submit failed");
        int32_t *idsB = NULL;
        int nB = 0;
        CHECK(tripi_sched_req_wait_done(rB, &idsB, &nB, NULL) == 0, "R7 sched B wait failed");
        bool hitB   = tripi_sched_req_was_prefix_hit(rB);
        int  cachedB = tripi_sched_req_cached_tokens(rB);
        tripi_sched_req_release(rB);

        CHECK(hitB && cachedB >= 16,
              "R7 sched B must discover cross-process prefix checkpoint (hit=%d cached=%d)",
              hitB ? 1 : 0, cachedB);
        CHECK(atomic_load(&sb.deserialize_calls) > prev_deser,
              "R7 sched B must deserialize slot payload from prefix index");
        CHECK(nA == nB && memcmp(idsA, idsB, (size_t)nA * sizeof(int32_t)) == 0,
              "R7 cross-process restored prefix must yield bit-identical output!");

        free(idsA);
        free(idsB);
        tripi_scheduler_stop(schedB);
        tripi_scheduler_destroy(schedB);
        rm_rf_temp_dir(r7_dir);
    }

    if (sched) {
        tripi_scheduler_stop(sched);
        tripi_scheduler_destroy(sched);
    }
    syn_engine_destroy(&sb);
}

/* ============================================================================
 * Suite 6: Multi-Threaded TSan Concurrency Stress Test
 * ============================================================================ */
typedef struct {
    int                 tid;
    TriPiAuth          *auth;
    TriPiAuthPrincipal *princ;
    _Atomic int        *ok_runs;
    _Atomic int        *rejected_runs;
    _Atomic int        *live_slots;
    _Atomic int        *peak_slots;
    uint64_t            max_concurrent;
} StressArg;

static void *tsan_stress_worker(void *arg) {
    StressArg *sa = (StressArg *)arg;
    TriPiFanoutPolicy pol;
    tripi_fanout_policy_default(&pol);
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new = 8;
    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);

    for (int iter = 0; iter < 6; iter++) {
        MockFanoutBackend be;
        memset(&be, 0, sizeof(be));
        be.fail_submit_at_choice = (iter == 3) ? 1 : -1; /* inject partial rollback */
        be.fail_submit_http      = 503;
        be.n_prompt              = 8;
        be.global_live_slots     = sa->live_slots;
        be.global_peak_slots     = sa->peak_slots;

        TriPiFanoutSpec spec;
        spec.n                 = (iter % 2 == 0) ? 2 : 3;
        spec.best_of           = (iter % 3 == 0) ? 4 : spec.n;
        spec.stream            = (spec.best_of == spec.n) && (iter % 2 == 1);
        spec.length_norm_alpha = 1.0;

        gp.seed = 1000ULL + (uint64_t)sa->tid * 100ULL + (uint64_t)iter;
        TriPiFanoutAuthQuotaCtx aq = {
            .auth = sa->auth, .principal = sa->princ, .route_class = TRIPI_AUTH_ROUTE_INFERENCE
        };
        TriPiFanoutError ferr;
        TriPiFanoutManager *mgr = tripi_fanout_create(
            &spec, &pol, 8, &gp, &opts,
            &k_tripi_fanout_auth_quota_ops, &aq,
            &k_mock_fanout_ops, &be, &ferr);
        if (!mgr) {
            atomic_fetch_add(sa->rejected_runs, 1);
            CHECK(atomic_load(&be.active_count) == 0, "leaked mock slot on stress reject");
            continue;
        }
        /* While active, H2 in_flight MUST reflect >= spec.best_of and NEVER exceed max_concurrent */
        TriPiAuthQuotaSnapshot mid_snap;
        if (tripi_auth_tenant_quota_snapshot(sa->auth, "tenant-x1", &mid_snap) == 0) {
            CHECK(mid_snap.in_flight >= (uint64_t)spec.best_of &&
                  mid_snap.in_flight <= sa->max_concurrent,
                  "active H2 in_flight out of bounds: %llu (best_of=%d, cap=%llu)",
                  (unsigned long long)mid_snap.in_flight, spec.best_of,
                  (unsigned long long)sa->max_concurrent);
        }
        if (spec.stream) {
            StreamRec sr;
            memset(&sr, 0, sizeof(sr));
            sr.last_choice = -1;
            if (iter == 5) sr.fail_after_chunks = 2; /* stress mid-stream cancel */
            TriPiFanoutUsage u;
            int rc = tripi_fanout_run_stream(mgr, -1, -1, stream_rec_cb, &sr, &u);
            if (rc == 0) atomic_fetch_add(sa->ok_runs, 1);
            else         atomic_fetch_add(sa->rejected_runs, 1);
        } else {
            TriPiFanoutResult fres;
            int rc = tripi_fanout_run_buffered(mgr, -1, -1, &fres);
            if (rc == 0) {
                CHECK(fres.n_winners == spec.n, "winner count mismatch");
                atomic_fetch_add(sa->ok_runs, 1);
            } else {
                atomic_fetch_add(sa->rejected_runs, 1);
            }
            tripi_fanout_result_free(&fres);
        }
        tripi_fanout_destroy(mgr);
        CHECK(atomic_load(&be.active_count) == 0, "leaked mock slot in stress loop");
    }

    tripi_req_opts_destroy(&opts);
    return NULL;
}

static void test_suite6_tsan_concurrency_stress(void) {
    printf("  [Suite 6] Multi-threaded TSan fan-out + H2 quota contention stress...\n");
    TriPiAuth auth;
    TriPiAuthPrincipal princ;
    /* Intentionally tight concurrency cap (6) across 6 threads requesting 2..4 slots each! */
    const uint64_t cap = 6u;
    make_test_scoped_auth(&auth, &princ, cap, 100000u);

    _Atomic int ok_runs = 0;
    _Atomic int rej_runs = 0;
    _Atomic int live_slots = 0;
    _Atomic int peak_slots = 0;
    pthread_t thrs[6];
    StressArg args[6];
    for (int i = 0; i < 6; i++) {
        args[i].tid            = i;
        args[i].auth           = &auth;
        args[i].princ          = &princ;
        args[i].ok_runs        = &ok_runs;
        args[i].rejected_runs  = &rej_runs;
        args[i].live_slots     = &live_slots;
        args[i].peak_slots     = &peak_slots;
        args[i].max_concurrent = cap;
        CHECK(pthread_create(&thrs[i], NULL, tsan_stress_worker, &args[i]) == 0,
              "pthread_create stress %d failed", i);
    }
    for (int i = 0; i < 6; i++) pthread_join(thrs[i], NULL);

    CHECK(atomic_load(&ok_runs) > 0, "expected some successful stress fan-outs");
    CHECK(atomic_load(&rej_runs) > 0, "expected some quota/injected rejections");
    int peak = atomic_load(&peak_slots);
    CHECK(peak > 0 && (uint64_t)peak <= cap,
          "peak concurrent active slots violated H2 max_concurrent: peak=%d cap=%llu",
          peak, (unsigned long long)cap);
    CHECK(atomic_load(&live_slots) == 0, "leaked global live slots: %d", atomic_load(&live_slots));

    /* ZERO leaked H2 reservations after all 36 concurrent fan-outs complete! */
    TriPiAuthQuotaSnapshot snap;
    CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-x1", &snap) == 0, "snapshot failed");
    CHECK(snap.in_flight == 0u, "H2 in_flight leaked under TSan stress: %llu",
          (unsigned long long)snap.in_flight);
    tripi_auth_destroy(&auth);
}

int main(void) {
    printf("=== test_fanout_unit (Wave 7 / X1 + Scheduler Extended Sampler/S7/R7) ===\n");
    test_suite1_parse_and_validation();
    test_suite2_best_of_ranking_and_billing();
    test_suite3_quota_rollback_and_exhaustion();
    test_suite4_streaming_interleaving_and_cascade_cancel();
    test_suite5_real_scheduler_fanout_sampler_s7_r7();
    test_suite6_tsan_concurrency_stress();
    printf("=== test_fanout_unit: ALL 6 SUITES PASS ===\n");
    return 0;
}
