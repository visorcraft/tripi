/*
 * test_sched_fairness_unit.c - Host ASan+UBSan+LSan + TSan verification suite for S1
 *                              (Centralize queue admission, fairness, and expiry).
 *
 * Drives the REAL csrc/tripi_scheduler.c (with live scheduler_main worker thread,
 * independent CLOCK_MONOTONIC expiry timer thread, and background disk checkpoint
 * worker thread) against a deterministic synthetic engine seam:
 *
 *   Group 1: Strict alternating order for two (and three) tenants at equal priority,
 *            plus fair late-arriving tenant integration without monopolization.
 *   Group 2: Interactive precedence over Normal/Batch AND bounded batch wait
 *            (anti-starvation aging across 2-tier and 3-tier workloads).
 *   Group 3: Strict single-tenant FIFO within each priority class (single & mixed classes).
 *   Group 4: Batch-mode compatibility & active-batch draining so incompatible waiting
 *            requests (multimodal / literal-hint / MKKV) cannot starve and never violate
 *            single-tenant FIFO.
 *   Group 5: Independent monotonic expiry of a NON-HEAD queued request WHILE the
 *            scheduler owner is deterministically blocked inside a long engine step:
 *            distinguishes TRIPI_FINISH_TIMEOUT (-ETIMEDOUT / "timeout") from client
 *            disconnect TRIPI_FINISH_CANCELLED (0 / reason), proves zero leak / zero
 *            double-free on borrowed MKKV ref & disk prefetch, tests policy inheritance
 *            and server policy capping, and verifies dequeue-time expiry before slot alloc.
 *   Group 6: Typed submit outcomes & admission caps: ERR_FULL_GLOBAL (503),
 *            ERR_FULL_TENANT (429), ERR_SHUTDOWN (503), ERR_INVALID (400),
 *            ERR_EXPIRED (408), HTTP status helpers, config validation, exact-once
 *            borrowed MKKV ownership transfer rule, and per-tenant counter accounting.
 *   Group 7: High-concurrency expiry / cancel / admit / shutdown race torture under TSan
 *            across 8 threads, 6 tenants, mixed priorities, short deadlines, disk
 *            checkpoints, and tracked borrowed MKKV refs over repeated stop/destroy cycles.
 */
#define _GNU_SOURCE

#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_req_opts.h"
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

static uint64_t mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

static void rm_temp_dir_strict(const char *dir) {
    if (!dir || !dir[0]) return;
    DIR *dp = opendir(dir);
    CHECK(dp != NULL, "opendir %s failed (errno=%d)", dir, errno);
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char path[1024];
        int n = snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
        CHECK(n > 0 && (size_t)n < sizeof(path), "path overflow removing %s/%s", dir, de->d_name);
        CHECK(unlink(path) == 0, "unlink %s failed (errno=%d)", path, errno);
    }
    CHECK(closedir(dp) == 0, "closedir %s failed", dir);
    CHECK(rmdir(dir) == 0, "rmdir %s failed (errno=%d)", dir, errno);
}

/* ============================================================================
 * Deterministic Synthetic Multi-Slot Engine Seam
 * ============================================================================ */
enum {
    SYN_VOCAB = 1024,
    SYN_H     = 16,
    SYN_SLOTS = 16,
    ADMIT_LOG_CAP = 1024,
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

    /* Deterministic admission-order log */
    pthread_mutex_t  log_mu;
    int32_t          admit_tags[ADMIT_LOG_CAP];
    bool             admit_single[ADMIT_LOG_CAP];
    int              admit_batch_sz[ADMIT_LOG_CAP];
    int              n_admitted;

    /* Deterministic in-engine blocker (simulates long prefill/decode step) */
    pthread_mutex_t  block_mu;
    pthread_cond_t   block_cv;
    int32_t          block_tag;        /* If >0, prefill with prompt_ids[0]==block_tag blocks */
    bool             blocked_inside;
    bool             release_blocker;

    _Atomic int      step_delay_us;
    _Atomic int      batch_calls;
    _Atomic int      single_calls;
    _Atomic int      slot_resets;
    _Atomic int      fail_lora_scale;
    _Atomic int      lora_scale_calls;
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

static void syn_logits_from_state(uint64_t st, float out[SYN_VOCAB]) {
    out[0] = -10.0f; /* EOS never wins naturally unless max_new reached */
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

static void syn_record_admit(SynBackend *sb, int32_t tag, bool is_single, int batch_sz) {
    pthread_mutex_lock(&sb->log_mu);
    if (sb->n_admitted < ADMIT_LOG_CAP) {
        sb->admit_tags[sb->n_admitted]     = tag;
        sb->admit_single[sb->n_admitted]   = is_single;
        sb->admit_batch_sz[sb->n_admitted] = batch_sz;
        sb->n_admitted++;
    }
    pthread_mutex_unlock(&sb->log_mu);
}

static void syn_maybe_block_in_engine(SynBackend *sb, int32_t tag) {
    pthread_mutex_lock(&sb->block_mu);
    if (sb->block_tag > 0 && tag == sb->block_tag && !sb->release_blocker) {
        sb->blocked_inside = true;
        pthread_cond_broadcast(&sb->block_cv);
        while (!sb->release_blocker) {
            pthread_cond_wait(&sb->block_cv, &sb->block_mu);
        }
        sb->blocked_inside = false;
        pthread_cond_broadcast(&sb->block_cv);
    }
    pthread_mutex_unlock(&sb->block_mu);
}

/* ---- Tokenizer & decoder stubs ---- */
void tripi_sdec_init(TriPiStreamDecoder *d, const TriPiTokenizer *tok, bool skip_special) {
    if (!d) return;
    memset(d, 0, sizeof(*d));
    d->tok = tok;
    d->skip_special = skip_special;
}

size_t tripi_sdec_push(TriPiStreamDecoder *d, int32_t token_id, char *out_buf, size_t out_cap) {
    (void)d;
    if (!out_buf || out_cap < 2u || token_id <= 0) return 0u;
    out_buf[0] = (char)('A' + (token_id % 26));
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
    p->max_new           = 2;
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

int tripi_engine_set_lora_scale_mult(TriPiEngine *eng, float scale_mult) {
    (void)scale_mult;
    if (!eng || !eng->ops_ctx) return -EINVAL;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    atomic_fetch_add(&sb->lora_scale_calls, 1);
    return atomic_load(&sb->fail_lora_scale) ? -EINVAL : 0;
}

int tripi_engine_prefill_embeds_ex(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                   int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    (void)embeds_opt;
    if (!eng || !eng->ops_ctx || !ids || n <= 0) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    if (pos0 == 0) {
        atomic_fetch_add(&sb->single_calls, 1);
        syn_record_admit(sb, ids[0], true, 1);
        syn_maybe_block_in_engine(sb, ids[0]);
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
        syn_logits_from_state(sb->live.state, lg);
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
    atomic_fetch_add(&sb->batch_calls, 1);

    int off = 0;
    for (int b = 0; b < B; b++) {
        if (pos0s[b] == 0 && lens[b] > 0) {
            syn_record_admit(sb, flat_ids[off], false, B);
            syn_maybe_block_in_engine(sb, flat_ids[off]);
        }
        off += lens[b];
    }

    int delay = atomic_load(&sb->step_delay_us);
    if (delay > 0) usleep((useconds_t)delay);

    off = 0;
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
            if (out_h_final_opt) syn_encode_h(sl->state, out_h_final_opt + (size_t)b * SYN_H);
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
    for (int i = 0; i < M_tok; i++) reqs[i].n_out = 0;
    return 0;
}

/* ---- MoE v4 slot & engine lifecycle stubs ---- */
struct TriPiRuntime  *tripi_engine_v4_runtime(TriPiEngine *eng) { return eng ? (struct TriPiRuntime *)eng->ops_ctx : NULL; }
struct TriPiV4Dense  *tripi_engine_v4_dense(TriPiEngine *eng)   { return eng ? (struct TriPiV4Dense *)eng->ops_ctx : NULL; }
struct TriPiV4Moe    *tripi_engine_v4_moe(TriPiEngine *eng)     { return eng ? (struct TriPiV4Moe *)eng->ops_ctx : NULL; }
struct TriPiV4Q4     *tripi_engine_v4_q4(TriPiEngine *eng)      { return eng ? (struct TriPiV4Q4 *)eng->ops_ctx : NULL; }
struct TriPiV4GptOss *tripi_engine_v4_gptoss(TriPiEngine *eng)  { return eng ? (struct TriPiV4GptOss *)eng->ops_ctx : NULL; }
struct TriPiV4Eagle3 *tripi_engine_v4_eagle3(TriPiEngine *eng)  { return eng ? (struct TriPiV4Eagle3 *)eng->ops_ctx : NULL; }

int tripi_v4_moe_slot_reset(TriPiV4Moe *m, int slot_id) {
    SynBackend *sb = m ? (SynBackend *)m : g_syn;
    if (!sb || slot_id < 0 || slot_id >= SYN_SLOTS) return -1;
    atomic_fetch_add(&sb->slot_resets, 1);
    sb->slots[slot_id].state = 0x1122334455667788ULL;
    sb->slots[slot_id].n_pos = 0;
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
    const SynBackend *sb = m ? (const SynBackend *)m : g_syn;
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
    SynBackend *sb = m ? (SynBackend *)m : g_syn;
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
int  tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *sids) { (void)m; (void)B; (void)sids; return 0; }
int  tripi_v4_moe_batch_commit(TriPiV4Moe *m, int B, const int32_t *sids, const int32_t *p, const int32_t *a, const int32_t *mv) {
    (void)m; (void)B; (void)sids; (void)p; (void)a; (void)mv; return 0;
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

/* ---- Unused family stubs referenced by tripi_generate.c / tripi_scheduler.c ---- */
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
typedef struct TriPiPixelModel {
    _Atomic int step_delay_us;
    _Atomic int create_counter;
    _Atomic int batch_counter;
    _Atomic int fail_create_every;
    _Atomic int fail_batch_every;
} SynPixelModel;

struct TriPiPixelState {
    int  steps;
    int  eos_after;
    int  oob_step;
};

void tripi_pixel_gen_params_default(TriPiPixelGenParams *p) { if (p) memset(p, 0, sizeof(*p)); }
TriPiPixelState *tripi_pixel_state_create(const TriPiPixelModel *m) {
    if (!m) return NULL;
    int c = atomic_fetch_add(&((SynPixelModel *)m)->create_counter, 1) + 1;
    int fe = atomic_load(&((SynPixelModel *)m)->fail_create_every);
    if (fe > 0 && (c % fe) == 0) return NULL;
    TriPiPixelState *st = (TriPiPixelState *)calloc(1, sizeof(TriPiPixelState));
    if (!st) return NULL;
    st->eos_after = 1 + (c % 3);
    st->oob_step  = ((c % 11) == 0) ? 1 : 0;
    return st;
}
void tripi_pixel_state_destroy(TriPiPixelState *s) { free(s); }
int  tripi_pixel_prefill(TriPiPixelModel *m, TriPiPixelState *s, const uint8_t *b, size_t n) {
    if (!m || !s) return -1;
    for (size_t i = 0; i < n; i++) {
        if (b[i] == 254u) return -1; /* deterministic prefill error trigger */
    }
    return 0;
}
int  tripi_pixel_step_batch(TriPiPixelModel *m, TriPiPixelState **s, const TriPiPixelGenParams *p, int B, int *o) {
    (void)p;
    if (!m || !s || !o || B <= 0) return -1;
    int delay = atomic_load(&m->step_delay_us);
    if (delay > 0) usleep((useconds_t)delay);
    int bc = atomic_fetch_add(&m->batch_counter, 1) + 1;
    int fb = atomic_load(&m->fail_batch_every);
    if (fb > 0 && (bc % fb) == 0) return -1;
    for (int i = 0; i < B; i++) {
        if (!s[i]) { o[i] = -1; continue; }
        s[i]->steps++;
        if (s[i]->oob_step && s[i]->steps == s[i]->oob_step) {
            o[i] = -5; /* exercise out-of-range cid error path */
        } else if (s[i]->steps >= s[i]->eos_after) {
            o[i] = TRIPI_PIXEL_EOS_ID;
        } else {
            o[i] = (int)('A' + ((s[i]->steps + i) % 26));
        }
    }
    return 0;
}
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

/* ============================================================================
 * Synthetic Engine & Exclusive Admission Gate Helpers
 * ============================================================================ */
static TriPiEngine *syn_engine_create(bool can_batch) {
    TriPiEngine *eng = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    CHECK(eng != NULL, "calloc eng");
    SynBackend *sb = (SynBackend *)calloc(1, sizeof(SynBackend));
    CHECK(sb != NULL, "calloc sb");
    pthread_mutex_init(&sb->log_mu, NULL);
    pthread_mutex_init(&sb->block_mu, NULL);
    pthread_cond_init(&sb->block_cv, NULL);
    atomic_init(&sb->step_delay_us, 0);
    atomic_init(&sb->batch_calls, 0);
    atomic_init(&sb->single_calls, 0);
    atomic_init(&sb->slot_resets, 0);
    atomic_init(&sb->fail_lora_scale, 0);
    atomic_init(&sb->lora_scale_calls, 0);
    g_syn = sb;
    eng->ops_ctx = sb;

    eng->info.family        = can_batch ? TRIPI_FAMILY_MOE : TRIPI_FAMILY_DENSE;
    snprintf(eng->info.arch, sizeof(eng->info.arch), can_batch ? "qwen3moe" : "dense");
    eng->info.nl            = 8;
    eng->info.H             = SYN_H;
    eng->info.NH            = 4;
    eng->info.NKV           = 2;
    eng->info.HD            = 4;
    eng->info.NE            = can_batch ? 8 : 0;
    eng->info.TOPK          = can_batch ? 2 : 0;
    eng->info.vocab         = SYN_VOCAB;
    eng->info.tmax          = 256;
    eng->info.kv_type       = 1;
    eng->info.kv_bytes      = 8u << 20;
    eng->info.can_batch     = can_batch;
    eng->info.max_batch_cap = can_batch ? 8 : 1;
    snprintf(eng->info.model_fp, sizeof(eng->info.model_fp), "syn_s1_model_%d", can_batch ? 1 : 0);
    snprintf(eng->info.tok_fp,   sizeof(eng->info.tok_fp),   "syn_s1_tok_v1");

    eng->h_buf      = (float *)calloc(SYN_H, sizeof(float));
    eng->logits_buf = (float *)calloc(SYN_VOCAB, sizeof(float));
    CHECK(eng->h_buf && eng->logits_buf, "engine scratch");
    pthread_mutex_init(&eng->spec_prior_mu, NULL);
    return eng;
}

static void syn_engine_destroy(TriPiEngine *eng) {
    if (!eng) return;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    if (sb) {
        if (g_syn == sb) g_syn = NULL;
        pthread_cond_destroy(&sb->block_cv);
        pthread_mutex_destroy(&sb->block_mu);
        pthread_mutex_destroy(&sb->log_mu);
        free(sb);
    }
    pthread_mutex_destroy(&eng->spec_prior_mu);
    free(eng->h_buf);
    free(eng->logits_buf);
    free(eng->gen_out_buf);
    free(eng->gen_itl_buf);
    free(eng->gen_pass_ms_buf);
    free(eng->gen_pass_toks_buf);
    free(eng);
}

typedef struct {
    TriPiScheduler *sched;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    bool            entered;
    bool            release;
    pthread_t       th;
} SchedGate;

static int gate_excl_fn(void *ctx) {
    SchedGate *g = (SchedGate *)ctx;
    pthread_mutex_lock(&g->mu);
    g->entered = true;
    pthread_cond_broadcast(&g->cv);
    while (!g->release) {
        pthread_cond_wait(&g->cv, &g->mu);
    }
    pthread_mutex_unlock(&g->mu);
    return 0;
}

static void *gate_thread_main(void *arg) {
    SchedGate *g = (SchedGate *)arg;
    (void)tripi_scheduler_run_exclusive(g->sched, gate_excl_fn, g);
    return NULL;
}

static void gate_hold(SchedGate *g, TriPiScheduler *sched) {
    memset(g, 0, sizeof(*g));
    g->sched = sched;
    pthread_mutex_init(&g->mu, NULL);
    pthread_cond_init(&g->cv, NULL);
    CHECK(pthread_create(&g->th, NULL, gate_thread_main, g) == 0, "gate create");
    pthread_mutex_lock(&g->mu);
    while (!g->entered) pthread_cond_wait(&g->cv, &g->mu);
    pthread_mutex_unlock(&g->mu);
}

static void gate_release(SchedGate *g) {
    pthread_mutex_lock(&g->mu);
    g->release = true;
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
    CHECK(pthread_join(g->th, NULL) == 0, "gate join");
    pthread_cond_destroy(&g->cv);
    pthread_mutex_destroy(&g->mu);
}

typedef struct {
    _Atomic int release_count;
} TrackedMkkv;

static void tracked_mkkv_release(void *ctx, void *ref) {
    (void)ref;
    TrackedMkkv *tm = (TrackedMkkv *)ctx;
    if (tm) atomic_fetch_add_explicit(&tm->release_count, 1, memory_order_acq_rel);
}

static void init_basic_submit(TriPiSchedSubmit *sub, int32_t *ids, int n_ids,
                              const char *tenant, TriPiSchedPriority prio,
                              uint32_t timeout_ms, int max_new) {
    memset(sub, 0, sizeof(*sub));
    sub->prompt_ids       = ids;
    sub->n_prompt         = n_ids;
    sub->stream           = false;
    sub->priority         = prio;
    sub->queue_timeout_ms = timeout_ms;
    sub->tenant_id        = tenant;
    tripi_gen_params_default(&sub->gp);
    sub->gp.max_new = max_new;
}

/* ============================================================================
 * Group 1: Strict Alternating Order for Two (and Three) Tenants at Equal Priority
 * ============================================================================ */
static void test_group1_equal_priority_tenant_alternation(void) {
    /* 1a. Two tenants (A and B), 5 requests each, submitted back-to-back as [A0..A4, B0..B4].
     *     Must execute in strict alternating order: A0, B0, A1, B1, A2, B2, A3, B3, A4, B4. */
    {
        TriPiEngine *eng = syn_engine_create(false /* B=1 strict sequential execution */);
        SynBackend *sb = (SynBackend *)eng->ops_ctx;
        TriPiSchedulerConfig cfg;
        tripi_scheduler_config_default(&cfg);
        cfg.max_batch = 1;
        TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
        CHECK(sched != NULL, "create sched 1a");

        SchedGate gate;
        gate_hold(&gate, sched);

        int32_t prompts[10][2];
        TriPiSchedReq *reqs[10];
        for (int i = 0; i < 5; i++) {
            prompts[i][0] = 100 + i; /* Tenant A: 100..104 */
            prompts[i][1] = 1;
            TriPiSchedSubmit sub;
            init_basic_submit(&sub, prompts[i], 2, "tenant_a", TRIPI_PRIO_NORMAL, 0u, 2);
            TriPiSchedSubmitStatus st = TRIPI_SCHED_ERR_INVALID;
            reqs[i] = tripi_scheduler_submit_ex(sched, &sub, &st);
            CHECK(reqs[i] != NULL && st == TRIPI_SCHED_OK, "submit A%d", i);
            CHECK(strcmp(tripi_sched_req_tenant_id(reqs[i]), "tenant_a") == 0, "tenant_a accessor");
            CHECK(tripi_sched_req_priority(reqs[i]) == TRIPI_PRIO_NORMAL, "prio accessor");
        }
        for (int i = 0; i < 5; i++) {
            prompts[5 + i][0] = 200 + i; /* Tenant B: 200..204 */
            prompts[5 + i][1] = 2;
            TriPiSchedSubmit sub;
            init_basic_submit(&sub, prompts[5 + i], 2, "tenant_b", TRIPI_PRIO_NORMAL, 0u, 2);
            TriPiSchedSubmitStatus st = TRIPI_SCHED_ERR_INVALID;
            reqs[5 + i] = tripi_scheduler_submit_ex(sched, &sub, &st);
            CHECK(reqs[5 + i] != NULL && st == TRIPI_SCHED_OK, "submit B%d", i);
        }

        int pa = -1, qa = -1, aa = -1, pb = -1, qb = -1, ab = -1;
        tripi_scheduler_tenant_counts(sched, "tenant_a", &pa, &qa, &aa);
        tripi_scheduler_tenant_counts(sched, "tenant_b", &pb, &qb, &ab);
        CHECK(pa == 0 && qa == 5 && aa == 0 && pb == 0 && qb == 5 && ab == 0,
              "queued counts A=(%d,%d,%d) B=(%d,%d,%d)", pa, qa, aa, pb, qb, ab);

        gate_release(&gate);

        for (int i = 0; i < 10; i++) {
            TriPiGenStats gs;
            CHECK(tripi_sched_req_wait_done(reqs[i], NULL, NULL, &gs) == 0, "wait req %d", i);
            CHECK(tripi_sched_req_finish_reason(reqs[i]) == TRIPI_FINISH_LENGTH ||
                  tripi_sched_req_finish_reason(reqs[i]) == TRIPI_FINISH_STOP, "normal finish");
            tripi_sched_req_release(reqs[i]);
        }

        const int32_t expected[10] = { 100, 200, 101, 201, 102, 202, 103, 203, 104, 204 };
        CHECK(sb->n_admitted == 10, "expected 10 admissions, got %d", sb->n_admitted);
        for (int i = 0; i < 10; i++) {
            CHECK(sb->admit_tags[i] == expected[i],
                  "2-tenant strict alternation pos %d: got %d want %d", i, sb->admit_tags[i], expected[i]);
        }

        tripi_scheduler_tenant_counts(sched, "tenant_a", &pa, &qa, &aa);
        tripi_scheduler_tenant_counts(sched, "tenant_b", &pb, &qb, &ab);
        CHECK(pa == 0 && qa == 0 && aa == 0 && pb == 0 && qb == 0 && ab == 0,
              "zero counts after drain: A=(%d,%d,%d) B=(%d,%d,%d)", pa, qa, aa, pb, qb, ab);

        /* 1b. Late-arriving tenant C joins A & B: gets 1 immediate fair turn, then rotates C,A,B! */
        pthread_mutex_lock(&sb->log_mu);
        sb->n_admitted = 0;
        pthread_mutex_unlock(&sb->log_mu);

        gate_hold(&gate, sched);
        int32_t p2[6][2];
        TriPiSchedReq *r2[6];
        const char *t2[6] = { "tenant_a", "tenant_a", "tenant_b", "tenant_b", "tenant_c", "tenant_c" };
        int32_t tags2[6]  = { 110, 111, 210, 211, 310, 311 };
        for (int i = 0; i < 6; i++) {
            p2[i][0] = tags2[i]; p2[i][1] = 3;
            TriPiSchedSubmit sub;
            init_basic_submit(&sub, p2[i], 2, t2[i], TRIPI_PRIO_NORMAL, 0u, 2);
            r2[i] = tripi_scheduler_submit(sched, &sub);
            CHECK(r2[i] != NULL, "submit 1b %d", i);
        }
        gate_release(&gate);
        for (int i = 0; i < 6; i++) {
            CHECK(tripi_sched_req_wait_done(r2[i], NULL, NULL, NULL) == 0, "wait 1b %d", i);
            tripi_sched_req_release(r2[i]);
        }
        /* C had last_served_seq=0, A had 9, B had 10 -> order must be C0(310), A0(110), B0(210), C1(311), A1(111), B1(211)! */
        const int32_t exp2[6] = { 310, 110, 210, 311, 111, 211 };
        CHECK(sb->n_admitted == 6, "expected 6 admissions in 1b, got %d", sb->n_admitted);
        for (int i = 0; i < 6; i++) {
            CHECK(sb->admit_tags[i] == exp2[i],
                  "3-tenant late-comer rotation pos %d: got %d want %d", i, sb->admit_tags[i], exp2[i]);
        }

        tripi_scheduler_destroy(sched);
        syn_engine_destroy(eng);
    }
    printf("ok (1) equal-priority tenant rotation: strict A/B alternation (10/10) + 3-tenant late-comer fairness\n");
}

/* ============================================================================
 * Group 2: Interactive Precedence Over Batch AND Bounded Batch Wait (Aging)
 * ============================================================================ */
static void test_group2_priority_precedence_and_anti_starvation(void) {
    TriPiEngine *eng = syn_engine_create(false /* B=1 */);
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    TriPiSchedulerConfig cfg;
    tripi_scheduler_config_default(&cfg);
    cfg.max_batch = 1;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
    CHECK(sched != NULL, "create sched 2");

    /* 2a. Priority precedence: enqueue BATCH first, then NORMAL, then INTERACTIVE.
     *     Must run INTERACTIVE -> NORMAL -> BATCH. */
    {
        SchedGate gate;
        gate_hold(&gate, sched);

        int32_t p[5][2] = { {301, 1}, {302, 1}, {201, 1}, {101, 1}, {102, 1} };
        TriPiSchedPriority pr[5] = {
            TRIPI_PRIO_BATCH, TRIPI_PRIO_BATCH,
            TRIPI_PRIO_NORMAL,
            TRIPI_PRIO_INTERACTIVE, TRIPI_PRIO_INTERACTIVE
        };
        TriPiSchedReq *reqs[5];
        for (int i = 0; i < 5; i++) {
            TriPiSchedSubmit sub;
            init_basic_submit(&sub, p[i], 2, "t_prio", pr[i], 0u, 2);
            reqs[i] = tripi_scheduler_submit(sched, &sub);
            CHECK(reqs[i] != NULL, "submit 2a %d", i);
        }
        gate_release(&gate);

        for (int i = 0; i < 5; i++) {
            CHECK(tripi_sched_req_wait_done(reqs[i], NULL, NULL, NULL) == 0, "wait 2a %d", i);
            tripi_sched_req_release(reqs[i]);
        }
        const int32_t exp[5] = { 101, 102, 201, 301, 302 };
        CHECK(sb->n_admitted == 5, "2a admitted %d", sb->n_admitted);
        for (int i = 0; i < 5; i++) {
            CHECK(sb->admit_tags[i] == exp[i], "2a order[%d]=%d want %d", i, sb->admit_tags[i], exp[i]);
        }
    }

    /* 2b. Bounded batch wait (anti-starvation aging):
     *     Enqueue 10 INTERACTIVE + 2 BATCH requests simultaneously.
     *     With TRIPI_SCHED_STARVATION_MAX_TURNS == 4:
     *     Interactive runs 4 turns -> BATCH #1 promoted at turn 5 ->
     *     Interactive runs 4 turns -> BATCH #2 promoted at turn 10 ->
     *     Remaining 2 Interactive run at turns 11..12! */
    {
        pthread_mutex_lock(&sb->log_mu);
        sb->n_admitted = 0;
        pthread_mutex_unlock(&sb->log_mu);

        SchedGate gate;
        gate_hold(&gate, sched);

        int32_t p[12][2];
        TriPiSchedReq *reqs[12];
        /* Submit 2 BATCH requests first (tags 500, 501) */
        for (int i = 0; i < 2; i++) {
            p[i][0] = 500 + i; p[i][1] = 1;
            TriPiSchedSubmit sub;
            init_basic_submit(&sub, p[i], 2, "t_batch", TRIPI_PRIO_BATCH, 0u, 2);
            reqs[i] = tripi_scheduler_submit(sched, &sub);
            CHECK(reqs[i] != NULL, "submit batch %d", i);
        }
        /* Flood 10 INTERACTIVE requests (tags 600..609) */
        for (int i = 0; i < 10; i++) {
            p[2 + i][0] = 600 + i; p[2 + i][1] = 1;
            TriPiSchedSubmit sub;
            init_basic_submit(&sub, p[2 + i], 2, "t_inter", TRIPI_PRIO_INTERACTIVE, 0u, 2);
            reqs[2 + i] = tripi_scheduler_submit(sched, &sub);
            CHECK(reqs[2 + i] != NULL, "submit inter %d", i);
        }
        gate_release(&gate);

        for (int i = 0; i < 12; i++) {
            CHECK(tripi_sched_req_wait_done(reqs[i], NULL, NULL, NULL) == 0, "wait 2b %d", i);
            tripi_sched_req_release(reqs[i]);
        }

        const int32_t exp[12] = {
            600, 601, 602, 603, /* 4 interactive turns */
            500,                /* BATCH #1 guaranteed admission on turn 5! */
            604, 605, 606, 607, /* 4 interactive turns */
            501,                /* BATCH #2 guaranteed admission on turn 10! */
            608, 609            /* remaining interactive */
        };
        CHECK(sb->n_admitted == 12, "2b admitted %d", sb->n_admitted);
        for (int i = 0; i < 12; i++) {
            CHECK(sb->admit_tags[i] == exp[i], "2b order[%d]=%d want %d", i, sb->admit_tags[i], exp[i]);
        }

        TriPiSchedStats sst;
        tripi_scheduler_stats(sched, &sst);
        CHECK(sst.queue_starvation_boosts >= 2u, "expected >= 2 starvation boosts, got %llu",
              (unsigned long long)sst.queue_starvation_boosts);
    }

    /* 2c. 3-tier anti-starvation (INTERACTIVE + NORMAL + BATCH): neither NORMAL nor BATCH starves */
    {
        pthread_mutex_lock(&sb->log_mu);
        sb->n_admitted = 0;
        pthread_mutex_unlock(&sb->log_mu);

        SchedGate gate;
        gate_hold(&gate, sched);

        int32_t p[10][2];
        TriPiSchedReq *reqs[10];
        p[0][0] = 700; p[0][1] = 1; /* BATCH */
        p[1][0] = 710; p[1][1] = 1; /* NORMAL */
        TriPiSchedSubmit sb0, sn0;
        init_basic_submit(&sb0, p[0], 2, "t3_b", TRIPI_PRIO_BATCH, 0u, 2);
        init_basic_submit(&sn0, p[1], 2, "t3_n", TRIPI_PRIO_NORMAL, 0u, 2);
        reqs[0] = tripi_scheduler_submit(sched, &sb0);
        reqs[1] = tripi_scheduler_submit(sched, &sn0);
        CHECK(reqs[0] && reqs[1], "submit 2c b/n");
        for (int i = 0; i < 8; i++) {
            p[2 + i][0] = 720 + i; p[2 + i][1] = 1;
            TriPiSchedSubmit si;
            init_basic_submit(&si, p[2 + i], 2, "t3_i", TRIPI_PRIO_INTERACTIVE, 0u, 2);
            reqs[2 + i] = tripi_scheduler_submit(sched, &si);
            CHECK(reqs[2 + i] != NULL, "submit 2c i%d", i);
        }
        gate_release(&gate);
        for (int i = 0; i < 10; i++) {
            CHECK(tripi_sched_req_wait_done(reqs[i], NULL, NULL, NULL) == 0, "wait 2c %d", i);
            tripi_sched_req_release(reqs[i]);
        }
        int pos_b = -1, pos_n = -1;
        for (int i = 0; i < 10; i++) {
            if (sb->admit_tags[i] == 700) pos_b = i;
            if (sb->admit_tags[i] == 710) pos_n = i;
        }
        CHECK(pos_b >= 0 && pos_b <= TRIPI_SCHED_STARVATION_MAX_TURNS,
              "3-tier BATCH waited %d turns (> max %d)", pos_b, TRIPI_SCHED_STARVATION_MAX_TURNS);
        CHECK(pos_n >= 0 && pos_n <= TRIPI_SCHED_STARVATION_MAX_TURNS + 1,
              "3-tier NORMAL waited %d turns (> max %d)", pos_n, TRIPI_SCHED_STARVATION_MAX_TURNS + 1);
    }

    tripi_scheduler_destroy(sched);
    syn_engine_destroy(eng);
    printf("ok (2) priority precedence (INTERACTIVE > NORMAL > BATCH) + bounded starvation aging (2-tier & 3-tier)\n");
}

/* ============================================================================
 * Group 3: Strict Single-Tenant FIFO Within Each Priority Class
 * ============================================================================ */
static void test_group3_single_tenant_fifo(void) {
    TriPiEngine *eng = syn_engine_create(false /* B=1 */);
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    TriPiSchedulerConfig cfg;
    tripi_scheduler_config_default(&cfg);
    cfg.max_batch = 1;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
    CHECK(sched != NULL, "create sched 3");

    /* 3a. 12 requests from one tenant at NORMAL priority -> exact FIFO 100..111 */
    {
        SchedGate gate;
        gate_hold(&gate, sched);

        int32_t p[12][2];
        TriPiSchedReq *reqs[12];
        for (int i = 0; i < 12; i++) {
            p[i][0] = 100 + i; p[i][1] = 5;
            TriPiSchedSubmit sub;
            init_basic_submit(&sub, p[i], 2, "solo_tenant", TRIPI_PRIO_NORMAL, 0u, 2);
            reqs[i] = tripi_scheduler_submit(sched, &sub);
            CHECK(reqs[i] != NULL, "submit 3a %d", i);
        }
        gate_release(&gate);

        for (int i = 0; i < 12; i++) {
            CHECK(tripi_sched_req_wait_done(reqs[i], NULL, NULL, NULL) == 0, "wait 3a %d", i);
            tripi_sched_req_release(reqs[i]);
        }
        CHECK(sb->n_admitted == 12, "3a admitted %d", sb->n_admitted);
        for (int i = 0; i < 12; i++) {
            CHECK(sb->admit_tags[i] == 100 + i, "3a FIFO[%d]=%d want %d", i, sb->admit_tags[i], 100 + i);
        }
    }

    /* 3b. Same tenant with interleaved INTERACTIVE and BATCH requests -> FIFO within each class */
    {
        pthread_mutex_lock(&sb->log_mu);
        sb->n_admitted = 0;
        pthread_mutex_unlock(&sb->log_mu);

        SchedGate gate;
        gate_hold(&gate, sched);

        int32_t p[6][2] = { {300, 1}, {400, 1}, {301, 1}, {401, 1}, {302, 1}, {402, 1} };
        TriPiSchedPriority pr[6] = {
            TRIPI_PRIO_BATCH, TRIPI_PRIO_INTERACTIVE,
            TRIPI_PRIO_BATCH, TRIPI_PRIO_INTERACTIVE,
            TRIPI_PRIO_BATCH, TRIPI_PRIO_INTERACTIVE
        };
        TriPiSchedReq *reqs[6];
        for (int i = 0; i < 6; i++) {
            TriPiSchedSubmit sub;
            init_basic_submit(&sub, p[i], 2, "solo_tenant", pr[i], 0u, 2);
            reqs[i] = tripi_scheduler_submit(sched, &sub);
            CHECK(reqs[i] != NULL, "submit 3b %d", i);
        }
        gate_release(&gate);

        for (int i = 0; i < 6; i++) {
            CHECK(tripi_sched_req_wait_done(reqs[i], NULL, NULL, NULL) == 0, "wait 3b %d", i);
            tripi_sched_req_release(reqs[i]);
        }
        const int32_t exp[6] = { 400, 401, 402, 300, 301, 302 };
        CHECK(sb->n_admitted == 6, "3b admitted %d", sb->n_admitted);
        for (int i = 0; i < 6; i++) {
            CHECK(sb->admit_tags[i] == exp[i], "3b class-FIFO[%d]=%d want %d", i, sb->admit_tags[i], exp[i]);
        }
    }

    tripi_scheduler_destroy(sched);
    syn_engine_destroy(eng);
    printf("ok (3) strict single-tenant FIFO preserved within each priority class\n");
}

/* ============================================================================
 * Group 4: Batch-Mode Compatibility & Active-Batch Draining (No Starvation)
 * ============================================================================ */
static void test_group4_batch_compatibility_and_drain(void) {
    TriPiEngine *eng = syn_engine_create(true /* can_batch = true */);
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    TriPiSchedulerConfig cfg;
    tripi_scheduler_config_default(&cfg);
    cfg.max_batch        = 4;
    cfg.force_batch_path = true;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
    CHECK(sched != NULL, "create sched 4");

    /* 4a. Active batch running (block_tag=801 inside batch_forward) while an INTERACTIVE
     *     incompatible request (literal_hint_ids != NULL -> single-stream only, tag 850)
     *     and additional NORMAL batch requests (tags 802, 803) arrive.
     *     Active batch MUST NOT admit 802/803 ahead of 850; it must drain and run 850 on
     *     single-stream first, then batch 802 & 803! */
    {
        pthread_mutex_lock(&sb->block_mu);
        sb->block_tag       = 801;
        sb->blocked_inside  = false;
        sb->release_blocker = false;
        pthread_mutex_unlock(&sb->block_mu);

        int32_t p_act[2] = { 801, 1 };
        TriPiSchedSubmit s_act;
        init_basic_submit(&s_act, p_act, 2, "t_bg", TRIPI_PRIO_NORMAL, 0u, 3);
        TriPiSchedReq *r_act = tripi_scheduler_submit(sched, &s_act);
        CHECK(r_act != NULL, "submit active batch starter");

        /* Wait until 801 is active inside batch_forward */
        pthread_mutex_lock(&sb->block_mu);
        while (!sb->blocked_inside) pthread_cond_wait(&sb->block_cv, &sb->block_mu);
        pthread_mutex_unlock(&sb->block_mu);

        /* Enqueue incompatible INTERACTIVE request (tag 850) + 2 NORMAL batch requests (802, 803) */
        int32_t p_inc[2] = { 850, 2 };
        int32_t hints[4] = { 10, 11, 12, -1 };
        TriPiSchedSubmit s_inc;
        init_basic_submit(&s_inc, p_inc, 2, "t_inc", TRIPI_PRIO_INTERACTIVE, 0u, 2);
        s_inc.literal_hint_ids = hints;
        s_inc.literal_hint_len = 4;
        TriPiSchedReq *r_inc = tripi_scheduler_submit(sched, &s_inc);
        CHECK(r_inc != NULL, "submit incompatible interactive");

        int32_t p_b2[2] = { 802, 1 }, p_b3[2] = { 803, 1 };
        TriPiSchedSubmit s_b2, s_b3;
        init_basic_submit(&s_b2, p_b2, 2, "t_bg2", TRIPI_PRIO_NORMAL, 0u, 2);
        init_basic_submit(&s_b3, p_b3, 2, "t_bg3", TRIPI_PRIO_NORMAL, 0u, 2);
        TriPiSchedReq *r_b2 = tripi_scheduler_submit(sched, &s_b2);
        TriPiSchedReq *r_b3 = tripi_scheduler_submit(sched, &s_b3);
        CHECK(r_b2 && r_b3, "submit normal batch peers");

        /* Unblock 801 -> during its remaining decode steps, sched_admit_batch_ex_locked sees
         * winner 850 is incompatible -> sets queue_batch_drains++ and refuses to admit 802/803
         * until 801 finishes and drains the batch! */
        pthread_mutex_lock(&sb->block_mu);
        sb->release_blocker = true;
        pthread_cond_broadcast(&sb->block_cv);
        pthread_mutex_unlock(&sb->block_mu);

        CHECK(tripi_sched_req_wait_done(r_act, NULL, NULL, NULL) == 0, "wait r_act");
        CHECK(tripi_sched_req_wait_done(r_inc, NULL, NULL, NULL) == 0, "wait r_inc");
        CHECK(tripi_sched_req_wait_done(r_b2,  NULL, NULL, NULL) == 0, "wait r_b2");
        CHECK(tripi_sched_req_wait_done(r_b3,  NULL, NULL, NULL) == 0, "wait r_b3");
        tripi_sched_req_release(r_act);
        tripi_sched_req_release(r_inc);
        tripi_sched_req_release(r_b2);
        tripi_sched_req_release(r_b3);

        TriPiSchedStats sst;
        tripi_scheduler_stats(sched, &sst);
        CHECK(sst.queue_batch_drains >= 1u, "expected >= 1 batch drain for incompatible waiter, got %llu",
              (unsigned long long)sst.queue_batch_drains);

        /* Verify 850 ran on single-stream IMMEDIATELY after 801 (before 802 and 803!) */
        CHECK(sb->n_admitted == 4, "4a admitted %d", sb->n_admitted);
        CHECK(sb->admit_tags[0] == 801 && !sb->admit_single[0], "801 ran in batch");
        CHECK(sb->admit_tags[1] == 850 && sb->admit_single[1],
              "850 must run immediately after batch drain on single-stream (got tag=%d single=%d)",
              sb->admit_tags[1], (int)sb->admit_single[1]);
    }

    /* 4b. Single-tenant FIFO with [Incompatible(860), BatchEligible(861)] at NORMAL priority:
     *     861 must NEVER jump ahead of 860! */
    {
        pthread_mutex_lock(&sb->log_mu);
        sb->n_admitted = 0;
        pthread_mutex_unlock(&sb->log_mu);

        SchedGate gate;
        gate_hold(&gate, sched);

        int32_t p_i[2] = { 860, 1 }, p_b[2] = { 861, 1 };
        float dummy_emb[2 * SYN_H];
        memset(dummy_emb, 0, sizeof(dummy_emb));
        TriPiSchedSubmit s_i, s_b;
        init_basic_submit(&s_i, p_i, 2, "t_fifo", TRIPI_PRIO_NORMAL, 0u, 2);
        s_i.prompt_embeds = dummy_emb; /* multimodal -> single-stream only */
        init_basic_submit(&s_b, p_b, 2, "t_fifo", TRIPI_PRIO_NORMAL, 0u, 2);

        TriPiSchedReq *ri = tripi_scheduler_submit(sched, &s_i);
        TriPiSchedReq *rb = tripi_scheduler_submit(sched, &s_b);
        CHECK(ri && rb, "submit 4b");

        gate_release(&gate);
        CHECK(tripi_sched_req_wait_done(ri, NULL, NULL, NULL) == 0, "wait ri");
        CHECK(tripi_sched_req_wait_done(rb, NULL, NULL, NULL) == 0, "wait rb");
        tripi_sched_req_release(ri);
        tripi_sched_req_release(rb);

        CHECK(sb->n_admitted == 2 && sb->admit_tags[0] == 860 && sb->admit_single[0] &&
              sb->admit_tags[1] == 861,
              "single-tenant FIFO violated across incompatible head ([%d,%d])",
              sb->admit_tags[0], sb->admit_tags[1]);
    }

    tripi_scheduler_destroy(sched);
    syn_engine_destroy(eng);
    printf("ok (4) batch-mode compatibility & active-batch drain prevent incompatible waiter starvation\n");
}

/* ============================================================================
 * Group 5: Non-Head Queued Expiry WHILE Scheduler Owner Is Blocked In Engine
 * ============================================================================ */
static void test_group5_nonhead_expiry_while_blocked_in_engine(void) {
    char dir_tmpl[] = "/tmp/tripi_sched_s1_exp_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp");

    TriPiEngine *eng = syn_engine_create(true /* can_batch + disk ckpt */);
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    TriPiSchedulerConfig cfg;
    tripi_scheduler_config_default(&cfg);
    cfg.max_batch        = 1; /* B=1 so subsequent requests wait in queue */
    cfg.checkpoint_dir   = dir;
    cfg.queue_timeout_ms = 0; /* per-request deadlines */
    TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
    CHECK(sched != NULL, "create sched 5");

    /* 5a. Block scheduler_main INSIDE engine prefill on tag 900.
     *     While blocked, enqueue:
     *       - r_head    (tag 901, timeout 10000 ms, HEAD)
     *       - r_nonhead (tag 902, timeout 50 ms, NON-HEAD, with borrowed MKKV ref!)
     *       - r_pf_exp  (tag 903, timeout 60 ms, NON-HEAD, with prefix_len=16 triggering disk prefetch!)
     *       - r_cancel  (tag 904, timeout 10000 ms, NON-HEAD, explicitly cancelled while blocked)
     *       - r_tail    (tag 905, timeout 10000 ms, TAIL)
     *     Verify r_nonhead and r_pf_exp expire & wake IMMEDIATELY while tag 900 is STILL blocked! */
    {
        pthread_mutex_lock(&sb->block_mu);
        sb->block_tag       = 900;
        sb->blocked_inside  = false;
        sb->release_blocker = false;
        pthread_mutex_unlock(&sb->block_mu);

        int32_t p_blk[2] = { 900, 1 };
        TriPiSchedSubmit s_blk;
        init_basic_submit(&s_blk, p_blk, 2, "t_blk", TRIPI_PRIO_NORMAL, 0u, 2);
        TriPiSchedReq *r_blk = tripi_scheduler_submit(sched, &s_blk);
        CHECK(r_blk != NULL, "submit blocker");

        /* Wait until scheduler_main is provably blocked inside the engine call */
        pthread_mutex_lock(&sb->block_mu);
        while (!sb->blocked_inside) pthread_cond_wait(&sb->block_cv, &sb->block_mu);
        pthread_mutex_unlock(&sb->block_mu);

        int32_t p_head[2] = { 901, 1 };
        int32_t p_nh[2]   = { 902, 1 };
        int32_t p_pf[24];
        p_pf[0] = 903;
        for (int i = 1; i < 24; i++) p_pf[i] = 10 + i;
        int32_t p_can[2]  = { 904, 1 };
        int32_t p_tail[2] = { 905, 1 };

        uint8_t dummy_mkkv[32];
        memset(dummy_mkkv, 0x77, sizeof(dummy_mkkv));
        TrackedMkkv tm_exp = { .release_count = 0 };
        int fake_ref_obj = 42;

        TriPiSchedSubmit s_head, s_nh, s_pf, s_can, s_tail;
        init_basic_submit(&s_head, p_head, 2, "t_h",  TRIPI_PRIO_NORMAL, 10000u, 2);
        init_basic_submit(&s_nh,   p_nh,   2, "t_nh", TRIPI_PRIO_NORMAL, 50u,    2);
        s_nh.stream              = true;
        s_nh.mkkv_v2_blob        = dummy_mkkv;
        s_nh.mkkv_v2_len         = sizeof(dummy_mkkv);
        s_nh.mkkv_v2_ref         = &fake_ref_obj;
        s_nh.mkkv_v2_ref_ctx     = &tm_exp;
        s_nh.mkkv_v2_ref_release = tracked_mkkv_release;

        init_basic_submit(&s_pf,   p_pf,  24, "t_pf", TRIPI_PRIO_NORMAL, 60u,    2);
        s_pf.prefix_len = 16;
        snprintf(s_pf.prefix_id.conversation_id, sizeof(s_pf.prefix_id.conversation_id), "conv_exp_pf");

        init_basic_submit(&s_can,  p_can,  2, "t_c",  TRIPI_PRIO_NORMAL, 10000u, 2);
        init_basic_submit(&s_tail, p_tail, 2, "t_t",  TRIPI_PRIO_NORMAL, 10000u, 2);

        uint64_t t0_ms = mono_ms();
        TriPiSchedReq *r_head = tripi_scheduler_submit(sched, &s_head);
        TriPiSchedReq *r_nh   = tripi_scheduler_submit(sched, &s_nh);
        TriPiSchedReq *r_pf   = tripi_scheduler_submit(sched, &s_pf);
        TriPiSchedReq *r_can  = tripi_scheduler_submit(sched, &s_can);
        TriPiSchedReq *r_tail = tripi_scheduler_submit(sched, &s_tail);
        CHECK(r_head && r_nh && r_pf && r_can && r_tail, "submit 5a waiters");

        /* Cancel r_can immediately while scheduler_main is STILL blocked */
        tripi_sched_req_cancel(r_can, "client_disconnect");
        TriPiGenStats st_can;
        int rc_can = tripi_sched_req_wait_done(r_can, NULL, NULL, &st_can);
        CHECK(rc_can == 0, "queued cancel rc=%d want 0", rc_can);
        CHECK(tripi_sched_req_is_done(r_can) && tripi_sched_req_was_cancelled(r_can) &&
              !tripi_sched_req_was_timed_out(r_can) &&
              tripi_sched_req_finish_reason(r_can) == TRIPI_FINISH_CANCELLED &&
              strcmp(st_can.finish_reason, "client_disconnect") == 0,
              "queued cancel must be distinguished from timeout (reason=%s, fr=%d)",
              st_can.finish_reason, (int)tripi_sched_req_finish_reason(r_can));
        tripi_sched_req_release(r_can);

        /* Wait on r_nh's wake_efd via poll() WHILE blocker is STILL held in engine! */
        struct pollfd pfd = { .fd = tripi_sched_req_wake_fd(r_nh), .events = POLLIN };
        int pr = poll(&pfd, 1, 2000);
        uint64_t dt_nh = mono_ms() - t0_ms;
        CHECK(pr == 1, "non-head expired request must wake eventfd while owner is blocked (pr=%d)", pr);
        CHECK(dt_nh >= 40u && dt_nh < 1500u, "non-head expiry latency=%llu ms", (unsigned long long)dt_nh);

        /* Confirm scheduler_main is STILL blocked inside the engine! */
        pthread_mutex_lock(&sb->block_mu);
        CHECK(sb->blocked_inside, "scheduler_main must STILL be blocked when non-head expired!");
        pthread_mutex_unlock(&sb->block_mu);

        /* Verify r_nh terminal outcome: TRIPI_FINISH_TIMEOUT, NOT cancelled, -ETIMEDOUT */
        TriPiGenStats st_nh;
        int rc_nh = tripi_sched_req_wait_done(r_nh, NULL, NULL, &st_nh);
        CHECK(rc_nh == -ETIMEDOUT, "expired rc=%d want -ETIMEDOUT (%d)", rc_nh, -ETIMEDOUT);
        CHECK(tripi_sched_req_is_done(r_nh) && tripi_sched_req_was_timed_out(r_nh) &&
              !tripi_sched_req_was_cancelled(r_nh) &&
              tripi_sched_req_finish_reason(r_nh) == TRIPI_FINISH_TIMEOUT &&
              strcmp(st_nh.finish_reason, "timeout") == 0,
              "expired req must report TRIPI_FINISH_TIMEOUT & !cancelled (fr=%d reason=%s)",
              (int)tripi_sched_req_finish_reason(r_nh), st_nh.finish_reason);
        CHECK(tripi_sched_req_drain_chunks(r_nh, NULL, NULL) == -1, "expired stream drain -> -1");
        /* Borrowed MKKV ref stays alive until caller drops its ref, then released EXACTLY ONCE!
         * Note: the scheduler drops its own ref immediately after signaling r->done, so wait
         * briefly for that trailing ref release under TSan scheduling jitter. */
        CHECK(atomic_load(&tm_exp.release_count) == 0, "MKKV ref must survive until caller release");
        tripi_sched_req_release(r_nh);
        for (int spin = 0; spin < 2000 && atomic_load(&tm_exp.release_count) == 0; spin++) {
            usleep(1000);
        }
        CHECK(atomic_load(&tm_exp.release_count) == 1, "MKKV ref must be released EXACTLY ONCE (got %d)",
              atomic_load(&tm_exp.release_count));

        /* Verify r_pf (disk-prefetch non-head) also expired while blocked! */
        TriPiGenStats st_pf;
        int rc_pf = tripi_sched_req_wait_done(r_pf, NULL, NULL, &st_pf);
        CHECK(rc_pf == -ETIMEDOUT && tripi_sched_req_was_timed_out(r_pf) &&
              !tripi_sched_req_was_cancelled(r_pf) &&
              tripi_sched_req_finish_reason(r_pf) == TRIPI_FINISH_TIMEOUT,
              "prefetch non-head expiry failed (rc=%d fr=%d)", rc_pf, (int)tripi_sched_req_finish_reason(r_pf));
        tripi_sched_req_release(r_pf);

        /* Verify r_head and r_tail are STILL queued (not done!) while blocker is held */
        CHECK(!tripi_sched_req_is_done(r_head) && !tripi_sched_req_is_done(r_tail),
              "head and tail with 10s timeout must remain queued");
        TriPiSchedStats sst_mid;
        tripi_scheduler_stats(sched, &sst_mid);
        CHECK(sst_mid.queued_requests == 2 && sst_mid.total_expired == 2u && sst_mid.queue_timeouts >= 2u,
              "mid stats: queued=%d expired=%llu timeouts=%llu",
              sst_mid.queued_requests, (unsigned long long)sst_mid.total_expired,
              (unsigned long long)sst_mid.queue_timeouts);

        /* Now unblock engine -> r_blk, r_head, r_tail all complete cleanly! */
        pthread_mutex_lock(&sb->block_mu);
        sb->release_blocker = true;
        pthread_cond_broadcast(&sb->block_cv);
        pthread_mutex_unlock(&sb->block_mu);

        CHECK(tripi_sched_req_wait_done(r_blk,  NULL, NULL, NULL) == 0, "wait blocker");
        CHECK(tripi_sched_req_wait_done(r_head, NULL, NULL, NULL) == 0, "wait head");
        CHECK(tripi_sched_req_wait_done(r_tail, NULL, NULL, NULL) == 0, "wait tail");
        CHECK(tripi_sched_req_finish_reason(r_head) != TRIPI_FINISH_TIMEOUT, "head completed");
        CHECK(tripi_sched_req_finish_reason(r_tail) != TRIPI_FINISH_TIMEOUT, "tail completed");
        tripi_sched_req_release(r_blk);
        tripi_sched_req_release(r_head);
        tripi_sched_req_release(r_tail);

        /* Verify expired requests (902, 903) and cancelled request (904) were NEVER admitted to engine,
         * and zero extra slots were allocated for them! */
        for (int i = 0; i < sb->n_admitted; i++) {
            CHECK(sb->admit_tags[i] != 902 && sb->admit_tags[i] != 903 && sb->admit_tags[i] != 904,
                  "expired/cancelled tag %d was erroneously admitted to engine!", sb->admit_tags[i]);
        }
        /* 1 initial cold-slot reset + up to 3 post-completion MADV_DONTNEED releases for the
         * 3 admitted requests (never > 4; expired/cancelled waiters must never allocate slots). */
        CHECK(atomic_load(&sb->slot_resets) <= 4,
              "slot_resets=%d (expired/cancelled waiters must NEVER allocate slots!)",
              atomic_load(&sb->slot_resets));
    }

    tripi_scheduler_destroy(sched);
    syn_engine_destroy(eng);

    /* 5b. Policy timeout inheritance (req=0 -> inherits policy=50ms) AND server policy capping
     *     (req=5000ms capped down to policy=50ms -> expires at ~50ms, NOT 5000ms)! */
    {
        TriPiEngine *eng2 = syn_engine_create(false);
        SynBackend *sb2 = (SynBackend *)eng2->ops_ctx;
        TriPiSchedulerConfig cfg2;
        tripi_scheduler_config_default(&cfg2);
        cfg2.max_batch        = 1;
        cfg2.queue_timeout_ms = 55; /* Server policy cap = 55 ms */
        TriPiScheduler *sched2 = tripi_scheduler_create(eng2, &cfg2);
        CHECK(sched2 != NULL, "create sched 5b");

        pthread_mutex_lock(&sb2->block_mu);
        sb2->block_tag       = 950;
        sb2->blocked_inside  = false;
        sb2->release_blocker = false;
        pthread_mutex_unlock(&sb2->block_mu);

        int32_t pb[2] = { 950, 1 }, pi[2] = { 951, 1 }, pc[2] = { 952, 1 };
        TriPiSchedSubmit sb_sub, si_sub, sc_sub;
        init_basic_submit(&sb_sub, pb, 2, "tb", TRIPI_PRIO_NORMAL, 0u, 2);
        init_basic_submit(&si_sub, pi, 2, "ti", TRIPI_PRIO_NORMAL, 0u, 2);     /* 0 -> inherits 55ms */
        init_basic_submit(&sc_sub, pc, 2, "tc", TRIPI_PRIO_NORMAL, 5000u, 2);  /* 5000ms -> capped to 55ms! */

        TriPiSchedReq *rb = tripi_scheduler_submit(sched2, &sb_sub);
        CHECK(rb != NULL, "submit 5b blocker");
        pthread_mutex_lock(&sb2->block_mu);
        while (!sb2->blocked_inside) pthread_cond_wait(&sb2->block_cv, &sb2->block_mu);
        pthread_mutex_unlock(&sb2->block_mu);

        uint64_t t0 = mono_ms();
        TriPiSchedReq *ri = tripi_scheduler_submit(sched2, &si_sub);
        TriPiSchedReq *rc = tripi_scheduler_submit(sched2, &sc_sub);
        CHECK(ri && rc, "submit 5b waiters");

        CHECK(tripi_sched_req_wait_done(ri, NULL, NULL, NULL) == -ETIMEDOUT, "inherit policy expired");
        CHECK(tripi_sched_req_wait_done(rc, NULL, NULL, NULL) == -ETIMEDOUT, "capped policy expired");
        uint64_t dt = mono_ms() - t0;
        CHECK(dt < 1500u, "server policy cap (55ms) must cap req 5000ms timeout (elapsed %llu ms)",
              (unsigned long long)dt);
        CHECK(tripi_sched_req_finish_reason(ri) == TRIPI_FINISH_TIMEOUT &&
              tripi_sched_req_finish_reason(rc) == TRIPI_FINISH_TIMEOUT, "both TRIPI_FINISH_TIMEOUT");
        tripi_sched_req_release(ri);
        tripi_sched_req_release(rc);

        pthread_mutex_lock(&sb2->block_mu);
        sb2->release_blocker = true;
        pthread_cond_broadcast(&sb2->block_cv);
        pthread_mutex_unlock(&sb2->block_mu);
        CHECK(tripi_sched_req_wait_done(rb, NULL, NULL, NULL) == 0, "wait 5b blocker");
        tripi_sched_req_release(rb);

        tripi_scheduler_destroy(sched2);
        syn_engine_destroy(eng2);
    }

    rm_temp_dir_strict(dir);
    printf("ok (5) non-head expiry while blocked in engine: TRIPI_FINISH_TIMEOUT vs disconnect, MKKV/prefetch clean, policy inherit & cap\n");
}

/* ============================================================================
 * Group 6: Global Cap (503), Per-Tenant Cap (429), Shutdown (503), Invalid (400),
 *          Config Validation, and Borrowed MKKV Rejection Safety
 * ============================================================================ */
static void test_group6_caps_statuses_and_validation(void) {
    /* 6a. Status -> HTTP mapping & config validation */
    CHECK(tripi_sched_submit_status_http(TRIPI_SCHED_OK)              == 200, "OK->200");
    CHECK(tripi_sched_submit_status_http(TRIPI_SCHED_ERR_INVALID)     == 400, "INVALID->400");
    CHECK(tripi_sched_submit_status_http(TRIPI_SCHED_ERR_FULL_GLOBAL) == 503, "FULL_GLOBAL->503");
    CHECK(tripi_sched_submit_status_http(TRIPI_SCHED_ERR_FULL_TENANT) == 429, "FULL_TENANT->429");
    CHECK(tripi_sched_submit_status_http(TRIPI_SCHED_ERR_SHUTDOWN)    == 503, "SHUTDOWN->503");
    CHECK(tripi_sched_submit_status_http(TRIPI_SCHED_ERR_OOM)         == 500, "OOM->500");
    CHECK(tripi_sched_submit_status_http(TRIPI_SCHED_ERR_EXPIRED)     == 408, "EXPIRED->408");
    CHECK(strcmp(tripi_sched_finish_reason_str(TRIPI_FINISH_TIMEOUT), "timeout") == 0, "timeout str");
    CHECK(strcmp(tripi_sched_finish_reason_str(TRIPI_FINISH_CANCELLED), "cancelled") == 0, "cancelled str");

    TriPiEngine *eng = syn_engine_create(false);
    TriPiSchedulerConfig bad;
    tripi_scheduler_config_default(&bad);
    bad.max_queued = 257;
    CHECK(tripi_scheduler_config_validate(&bad, NULL, 0) != 0 && tripi_scheduler_create(eng, &bad) == NULL, "max_queued>256 rejected");
    tripi_scheduler_config_default(&bad);
    bad.max_queued_per_tenant = 65;
    CHECK(tripi_scheduler_config_validate(&bad, NULL, 0) != 0 && tripi_scheduler_create(eng, &bad) == NULL, "max_queued_per_tenant>64 rejected");
    tripi_scheduler_config_default(&bad);
    bad.max_queued = 4;
    bad.max_queued_per_tenant = 5;
    CHECK(tripi_scheduler_config_validate(&bad, NULL, 0) != 0 && tripi_scheduler_create(eng, &bad) == NULL, "tenant>global rejected");
    tripi_scheduler_config_default(&bad);
    bad.queue_timeout_ms = 300001;
    CHECK(tripi_scheduler_config_validate(&bad, NULL, 0) != 0 && tripi_scheduler_create(eng, &bad) == NULL, "timeout>300000 rejected");

    /* 6b. Tight caps: max_queued = 4, max_queued_per_tenant = 2 */
    TriPiSchedulerConfig cfg;
    tripi_scheduler_config_default(&cfg);
    cfg.max_batch             = 1;
    cfg.max_queued            = 4;
    cfg.max_queued_per_tenant = 2;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
    CHECK(sched != NULL, "create sched 6b");

    SchedGate gate;
    gate_hold(&gate, sched);

    int32_t ids[2] = { 10, 20 };
    uint8_t mkkv_blob[16] = { 1 };
    TrackedMkkv tm_rej = { .release_count = 0 };
    int ref_obj = 7;

    TriPiSchedSubmit sub;
    TriPiSchedSubmitStatus st;
    TriPiSchedReq *qreqs[4];

    /* Tenant A fills its 2-request tenant cap */
    for (int i = 0; i < 2; i++) {
        init_basic_submit(&sub, ids, 2, "ten_a", TRIPI_PRIO_NORMAL, 0u, 2);
        qreqs[i] = tripi_scheduler_submit_ex(sched, &sub, &st);
        CHECK(qreqs[i] != NULL && st == TRIPI_SCHED_OK, "ten_a[%d] ok", i);
    }

    /* Tenant A 3rd request -> ERR_FULL_TENANT (429), borrowed MKKV ref untouched! */
    init_basic_submit(&sub, ids, 2, "ten_a", TRIPI_PRIO_NORMAL, 0u, 2);
    sub.mkkv_v2_blob        = mkkv_blob;
    sub.mkkv_v2_len         = sizeof(mkkv_blob);
    sub.mkkv_v2_ref         = &ref_obj;
    sub.mkkv_v2_ref_ctx     = &tm_rej;
    sub.mkkv_v2_ref_release = tracked_mkkv_release;
    CHECK(tripi_scheduler_submit_ex(sched, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_FULL_TENANT,
          "expected ERR_FULL_TENANT (got %d)", (int)st);
    CHECK(atomic_load(&tm_rej.release_count) == 0, "FULL_TENANT must NOT release MKKV ref");

    /* Tenant B fills the remaining 2 global slots (global queued == 4 == max_queued) */
    for (int i = 0; i < 2; i++) {
        init_basic_submit(&sub, ids, 2, "ten_b", TRIPI_PRIO_NORMAL, 0u, 2);
        qreqs[2 + i] = tripi_scheduler_submit_ex(sched, &sub, &st);
        CHECK(qreqs[2 + i] != NULL && st == TRIPI_SCHED_OK, "ten_b[%d] ok", i);
    }

    /* Tenant C (0 queued!) hits global cap -> ERR_FULL_GLOBAL (503), borrowed MKKV ref untouched! */
    init_basic_submit(&sub, ids, 2, "ten_c", TRIPI_PRIO_INTERACTIVE, 0u, 2);
    sub.mkkv_v2_blob        = mkkv_blob;
    sub.mkkv_v2_len         = sizeof(mkkv_blob);
    sub.mkkv_v2_ref         = &ref_obj;
    sub.mkkv_v2_ref_ctx     = &tm_rej;
    sub.mkkv_v2_ref_release = tracked_mkkv_release;
    CHECK(tripi_scheduler_submit_ex(sched, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_FULL_GLOBAL,
          "expected ERR_FULL_GLOBAL (got %d)", (int)st);
    CHECK(atomic_load(&tm_rej.release_count) == 0, "FULL_GLOBAL must NOT release MKKV ref");

    /* Invalid inputs -> ERR_INVALID (400), borrowed MKKV ref untouched! */
    init_basic_submit(&sub, ids, 2, "ten_c", (TriPiSchedPriority)99, 0u, 2);
    sub.mkkv_v2_blob = mkkv_blob; sub.mkkv_v2_len = sizeof(mkkv_blob);
    sub.mkkv_v2_ref = &ref_obj; sub.mkkv_v2_ref_ctx = &tm_rej; sub.mkkv_v2_ref_release = tracked_mkkv_release;
    CHECK(tripi_scheduler_submit_ex(sched, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_INVALID, "bad prio");

    init_basic_submit(&sub, ids, 2, "ten_c", TRIPI_PRIO_NORMAL, 300001u, 2);
    sub.mkkv_v2_blob = mkkv_blob; sub.mkkv_v2_len = sizeof(mkkv_blob);
    sub.mkkv_v2_ref = &ref_obj; sub.mkkv_v2_ref_ctx = &tm_rej; sub.mkkv_v2_ref_release = tracked_mkkv_release;
    CHECK(tripi_scheduler_submit_ex(sched, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_INVALID, "bad timeout");

    init_basic_submit(&sub, ids, 2, "ten_c", TRIPI_PRIO_NORMAL, 0u, 2);
    snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "ten_conflict");
    sub.mkkv_v2_blob = mkkv_blob; sub.mkkv_v2_len = sizeof(mkkv_blob);
    sub.mkkv_v2_ref = &ref_obj; sub.mkkv_v2_ref_ctx = &tm_rej; sub.mkkv_v2_ref_release = tracked_mkkv_release;
    CHECK(tripi_scheduler_submit_ex(sched, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_INVALID, "tenant conflict");

    TriPiReqOptions opts_conf;
    tripi_req_opts_init_default(&opts_conf);
    opts_conf.priority = -5; /* BATCH in opts vs INTERACTIVE in sub -> conflict! */
    init_basic_submit(&sub, ids, 2, "ten_c", TRIPI_PRIO_INTERACTIVE, 0u, 2);
    sub.opts = &opts_conf;
    CHECK(tripi_scheduler_submit_ex(sched, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_INVALID, "prio conflict");
    tripi_req_opts_destroy(&opts_conf);
    CHECK(atomic_load(&tm_rej.release_count) == 0, "INVALID must NOT release MKKV ref");

    /* Cancel 1 request of ten_a -> frees 1 tenant slot AND 1 global slot immediately! */
    tripi_sched_req_cancel(qreqs[0], "free_slot");
    CHECK(tripi_sched_req_wait_done(qreqs[0], NULL, NULL, NULL) == 0, "wait cancelled qreqs[0]");
    tripi_sched_req_release(qreqs[0]);
    qreqs[0] = NULL;

    init_basic_submit(&sub, ids, 2, "ten_a", TRIPI_PRIO_NORMAL, 0u, 2);
    qreqs[0] = tripi_scheduler_submit_ex(sched, &sub, &st);
    CHECK(qreqs[0] != NULL && st == TRIPI_SCHED_OK, "ten_a replacement accepted after queued cancel");

    gate_release(&gate);
    for (int i = 0; i < 4; i++) {
        CHECK(tripi_sched_req_wait_done(qreqs[i], NULL, NULL, NULL) == 0, "wait qreqs[%d]", i);
        tripi_sched_req_release(qreqs[i]);
    }

    TriPiSchedStats sst;
    tripi_scheduler_stats(sched, &sst);
    CHECK(sst.queue_rejections_tenant == 1u && sst.queue_rejections_global == 1u &&
          sst.pending_requests == 0 && sst.queued_requests == 0 && sst.active_requests == 0 &&
          sst.max_queued_cap == 4 && sst.max_queued_per_tenant_cap == 2,
          "cap stats mismatch: rej_t=%llu rej_g=%llu p=%d q=%d a=%d",
          (unsigned long long)sst.queue_rejections_tenant, (unsigned long long)sst.queue_rejections_global,
          sst.pending_requests, sst.queued_requests, sst.active_requests);

    /* Stop scheduler -> ERR_SHUTDOWN (503), borrowed MKKV ref untouched! */
    tripi_scheduler_stop(sched);
    init_basic_submit(&sub, ids, 2, "ten_a", TRIPI_PRIO_NORMAL, 0u, 2);
    sub.mkkv_v2_blob        = mkkv_blob;
    sub.mkkv_v2_len         = sizeof(mkkv_blob);
    sub.mkkv_v2_ref         = &ref_obj;
    sub.mkkv_v2_ref_ctx     = &tm_rej;
    sub.mkkv_v2_ref_release = tracked_mkkv_release;
    CHECK(tripi_scheduler_submit_ex(sched, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_SHUTDOWN,
          "expected ERR_SHUTDOWN (got %d)", (int)st);
    CHECK(atomic_load(&tm_rej.release_count) == 0, "SHUTDOWN must NOT release MKKV ref");

    tripi_scheduler_stats(sched, &sst);
    CHECK(sst.queue_rejections_shutdown >= 1u, "shutdown rejection counter");

    tripi_scheduler_destroy(sched);
    syn_engine_destroy(eng);
    printf("ok (6) caps & statuses: ERR_FULL_GLOBAL(503), ERR_FULL_TENANT(429), ERR_SHUTDOWN(503), ERR_INVALID(400), MKKV transfer safe\n");
}

/* ============================================================================
 * Group 7: Expiry / Cancel / Admit / Shutdown Race Torture Under TSan
 * ============================================================================ */
typedef struct {
    TriPiScheduler *sched;
    int             tid;
    int             n_iters;
    _Atomic int     ok_count;
    _Atomic int     rej_global;
    _Atomic int     rej_tenant;
    _Atomic int     rej_shutdown;
    _Atomic int     rej_expired;
    _Atomic int     fin_timeout;
    _Atomic int     fin_cancel;
    _Atomic int     fin_shutdown;
    _Atomic int     fin_normal;
} TortureWorker;

static void *torture_worker_main(void *arg) {
    TortureWorker *w = (TortureWorker *)arg;
    static const char *k_tenants[6] = { "t0", "t1", "t2", "t3", "t4", "t5" };
    static const TriPiSchedPriority k_prios[3] = {
        TRIPI_PRIO_BATCH, TRIPI_PRIO_NORMAL, TRIPI_PRIO_INTERACTIVE
    };
    uint32_t rng = (uint32_t)(w->tid * 2654435761u + 17u);
    uint8_t dummy_mkkv[24];
    memset(dummy_mkkv, 0xAB, sizeof(dummy_mkkv));

    for (int i = 0; i < w->n_iters; i++) {
        rng = rng * 1664525u + 1013904223u;
        const char *tenant = k_tenants[(rng >> 8) % 6u];
        TriPiSchedPriority prio = k_prios[(rng >> 12) % 3u];
        uint32_t to_ms = 2u + ((rng >> 16) % 25u); /* Tight 2..26 ms deadlines! */
        bool do_cancel_race = (((rng >> 23) & 1u) != 0u);

        int32_t prompt[20];
        for (int k = 0; k < 20; k++) prompt[k] = 10 + ((w->tid * 31 + i + k) % 900);

        /* Submit a 2-request burst so 8 workers x 2 = 16 simultaneously hammer tight caps (global=6, tenant=2) */
        TriPiSchedReq *burst[2] = { NULL, NULL };
        TrackedMkkv tms[2] = { { .release_count = 0 }, { .release_count = 0 } };
        bool burst_mkkv[2] = { false, false };
        int ref_objs[2] = { i * 2 + 1, i * 2 + 2 };

        for (int b = 0; b < 2; b++) {
            bool use_mkkv = (b == 0) ? (((rng >> 21) & 3u) == 0u) : (((rng >> 19) & 3u) == 0u);
            burst_mkkv[b] = use_mkkv;
            TriPiSchedSubmit sub;
            init_basic_submit(&sub, prompt, 20, tenant, prio, to_ms, 3);
            sub.stream = (((rng >> (24 + b)) & 1u) != 0u);
            if (use_mkkv) {
                sub.mkkv_v2_blob        = dummy_mkkv;
                sub.mkkv_v2_len         = sizeof(dummy_mkkv);
                sub.mkkv_v2_ref         = &ref_objs[b];
                sub.mkkv_v2_ref_ctx     = &tms[b];
                sub.mkkv_v2_ref_release = tracked_mkkv_release;
            } else {
                sub.prefix_len = 16;
                snprintf(sub.prefix_id.conversation_id, sizeof(sub.prefix_id.conversation_id), "conv_%d_%d", w->tid, b);
            }

            TriPiSchedSubmitStatus st = TRIPI_SCHED_ERR_INVALID;
            TriPiSchedReq *r = tripi_scheduler_submit_ex(w->sched, &sub, &st);
            if (!r) {
                CHECK(st == TRIPI_SCHED_ERR_FULL_GLOBAL || st == TRIPI_SCHED_ERR_FULL_TENANT ||
                      st == TRIPI_SCHED_ERR_SHUTDOWN || st == TRIPI_SCHED_ERR_EXPIRED,
                      "unexpected submit failure status=%d", (int)st);
                CHECK(atomic_load(&tms[b].release_count) == 0,
                      "rejected submit (st=%d) MUST NOT release borrowed MKKV ref!", (int)st);
                if (st == TRIPI_SCHED_ERR_FULL_GLOBAL) atomic_fetch_add(&w->rej_global, 1);
                else if (st == TRIPI_SCHED_ERR_FULL_TENANT) atomic_fetch_add(&w->rej_tenant, 1);
                else if (st == TRIPI_SCHED_ERR_SHUTDOWN) atomic_fetch_add(&w->rej_shutdown, 1);
                else if (st == TRIPI_SCHED_ERR_EXPIRED) atomic_fetch_add(&w->rej_expired, 1);
                continue;
            }
            CHECK(st == TRIPI_SCHED_OK, "non-NULL req must have TRIPI_SCHED_OK");
            atomic_fetch_add(&w->ok_count, 1);
            burst[b] = r;
        }

        if (!burst[0] && !burst[1]) {
            if (atomic_load(&w->rej_shutdown) > 0) break;
            usleep(500);
            continue;
        }

        if (do_cancel_race) {
            usleep((useconds_t)((rng % 12u) * 1000u));
            for (int b = 0; b < 2; b++) {
                if (burst[b]) {
                    tripi_sched_req_cancel(burst[b], "race_cancel");
                    tripi_sched_req_cancel(burst[b], "race_cancel_dup");
                }
            }
        }

        for (int b = 0; b < 2; b++) {
            TriPiSchedReq *r = burst[b];
            if (!r) continue;
            TriPiGenStats gs;
            int rc = tripi_sched_req_wait_done(r, NULL, NULL, &gs);
            TriPiSchedFinishReason fr = tripi_sched_req_finish_reason(r);
            CHECK(tripi_sched_req_is_done(r), "done after wait_done");
            CHECK(fr != TRIPI_FINISH_NONE, "valid terminal finish_reason");
            if (fr == TRIPI_FINISH_TIMEOUT) {
                CHECK(rc == -ETIMEDOUT && tripi_sched_req_was_timed_out(r),
                      "timeout consistency (rc=%d)", rc);
                atomic_fetch_add(&w->fin_timeout, 1);
            } else if (fr == TRIPI_FINISH_CANCELLED) {
                CHECK(tripi_sched_req_was_cancelled(r) && !tripi_sched_req_was_timed_out(r),
                      "cancel consistency");
                atomic_fetch_add(&w->fin_cancel, 1);
            } else if (fr == TRIPI_FINISH_SHUTDOWN) {
                CHECK(rc == -ECANCELED, "shutdown rc=%d", rc);
                atomic_fetch_add(&w->fin_shutdown, 1);
            } else {
                atomic_fetch_add(&w->fin_normal, 1);
            }

            tripi_sched_req_release(r);
            if (burst_mkkv[b]) {
                uint64_t dl = mono_ms() + 2000u;
                while (atomic_load_explicit(&tms[b].release_count, memory_order_acquire) == 0 && mono_ms() < dl) {
                    usleep(100);
                }
                int rels = atomic_load_explicit(&tms[b].release_count, memory_order_acquire);
                CHECK(rels == 1, "accepted MKKV ref must be released EXACTLY ONCE (got %d)", rels);
            }
        }
        if (atomic_load(&w->rej_shutdown) > 0) break;
    }
    return NULL;
}

static void test_group7_tsan_race_torture(void) {
    int total_ok = 0, total_to = 0, total_can = 0, total_sd = 0, total_norm = 0;
    int total_rej_g = 0, total_rej_t = 0, total_rej_sd = 0;

    for (int cycle = 0; cycle < 3; cycle++) {
        char dir_tmpl[] = "/tmp/tripi_sched_s1_race_XXXXXX";
        char *dir = mkdtemp(dir_tmpl);
        CHECK(dir != NULL, "mkdtemp race");

        TriPiEngine *eng = syn_engine_create(true /* continuous batch + single-stream MKKV */);
        SynBackend *sb = (SynBackend *)eng->ops_ctx;
        atomic_store(&sb->step_delay_us, 4000); /* 4 ms/step to keep queue full & trigger races */

        TriPiSchedulerConfig cfg;
        tripi_scheduler_config_default(&cfg);
        cfg.max_batch             = 4;
        cfg.max_queued            = 6;
        cfg.max_queued_per_tenant = 2;
        cfg.queue_timeout_ms      = 30;
        cfg.checkpoint_dir        = dir;
        TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
        CHECK(sched != NULL, "create torture sched");

        enum { NW = 8 };
        TortureWorker workers[NW];
        pthread_t ths[NW];
        for (int t = 0; t < NW; t++) {
            memset(&workers[t], 0, sizeof(workers[t]));
            workers[t].sched   = sched;
            workers[t].tid     = cycle * 100 + t;
            workers[t].n_iters = 35;
            CHECK(pthread_create(&ths[t], NULL, torture_worker_main, &workers[t]) == 0, "spawn worker %d", t);
        }

        /* On cycle 1 & 2, trigger mid-flight shutdown WHILE workers are hammering submit/cancel/expiry! */
        if (cycle >= 1) {
            usleep(cycle == 1 ? 60000 : 35000);
            tripi_scheduler_stop(sched);
        }

        for (int t = 0; t < NW; t++) {
            CHECK(pthread_join(ths[t], NULL) == 0, "join worker %d", t);
            total_ok     += atomic_load(&workers[t].ok_count);
            total_to     += atomic_load(&workers[t].fin_timeout);
            total_can    += atomic_load(&workers[t].fin_cancel);
            total_sd     += atomic_load(&workers[t].fin_shutdown);
            total_norm   += atomic_load(&workers[t].fin_normal);
            total_rej_g  += atomic_load(&workers[t].rej_global);
            total_rej_t  += atomic_load(&workers[t].rej_tenant);
            total_rej_sd += atomic_load(&workers[t].rej_shutdown);
        }

        tripi_scheduler_stop(sched);

        TriPiSchedStats sst;
        tripi_scheduler_stats(sched, &sst);
        CHECK(sst.pending_requests == 0 && sst.queued_requests == 0 && sst.active_requests == 0,
              "cycle %d leak: pending=%d queued=%d active=%d",
              cycle, sst.pending_requests, sst.queued_requests, sst.active_requests);
        CHECK(sst.total_submitted == sst.total_completed + sst.total_cancelled + sst.total_expired,
              "cycle %d accounting drift: sub=%llu != comp(%llu)+can(%llu)+exp(%llu)",
              cycle, (unsigned long long)sst.total_submitted,
              (unsigned long long)sst.total_completed,
              (unsigned long long)sst.total_cancelled,
              (unsigned long long)sst.total_expired);

        static const char *k_t[6] = { "t0", "t1", "t2", "t3", "t4", "t5" };
        for (int ti = 0; ti < 6; ti++) {
            int tp = -1, tq = -1, ta = -1;
            tripi_scheduler_tenant_counts(sched, k_t[ti], &tp, &tq, &ta);
            CHECK(tp == 0 && tq == 0 && ta == 0, "cycle %d tenant %s leak (%d,%d,%d)", cycle, k_t[ti], tp, tq, ta);
        }

        tripi_scheduler_destroy(sched);
        syn_engine_destroy(eng);
        rm_temp_dir_strict(dir);
    }

    CHECK(total_ok > 0 && total_to > 0 && total_can > 0 && total_sd > 0 &&
          total_rej_g > 0 && total_rej_t > 0,
          "torture did not exercise all paths (ok=%d to=%d can=%d sd=%d norm=%d rej_g=%d rej_t=%d rej_sd=%d)",
          total_ok, total_to, total_can, total_sd, total_norm, total_rej_g, total_rej_t, total_rej_sd);
    printf("ok (7) expiry/cancel/admit/shutdown TSan race torture (3 cycles x 8 threads): "
           "ok=%d timeout=%d cancel=%d shutdown=%d normal=%d rej_global=%d rej_tenant=%d rej_sd=%d\n",
           total_ok, total_to, total_can, total_sd, total_norm, total_rej_g, total_rej_t, total_rej_sd);
}

/* ============================================================================
 * Group 8 (Phase 1.3a): Concurrent PixelLM Batch Completion vs tripi_scheduler_stop()
 *
 * Exercises all completion/error paths inside sched_step_pixellm_batch() (EOS, length,
 * state_create fail, bad prompt byte, prefill fail, step_batch fail, OOB cid, cancel)
 * concurrently with tripi_scheduler_stop() under ASan+UBSan+LSan & TSan.
 * ============================================================================ */
typedef struct {
    TriPiScheduler *sched;
    int             tid;
    int             n_iters;
    _Atomic int     submitted;
    _Atomic int     finished;
    _Atomic int     rej_shutdown;
} PixelRaceWorker;

static void *pixel_race_worker_main(void *arg) {
    PixelRaceWorker *w = (PixelRaceWorker *)arg;
    uint32_t rng = 0x51A7u ^ ((uint32_t)w->tid * 2654435761u);
    for (int it = 0; it < w->n_iters; it++) {
        rng = rng * 1664525u + 1013904223u;
        int32_t prompt[4] = { 65, 66, 67, 68 };
        if ((it % 13) == 0) prompt[0] = 300;      /* bad byte > 255 -> prefill reject */
        else if ((it % 17) == 0) prompt[1] = 254; /* sentinel -> tripi_pixel_prefill fail */

        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        tripi_gen_params_default(&sub.gp);
        sub.prompt_ids  = prompt;
        sub.n_prompt    = 4;
        sub.stream      = ((rng & 1u) != 0u);
        sub.gp.max_new  = 1 + (int)(rng % 3u);

        TriPiSchedSubmitStatus st = TRIPI_SCHED_ERR_INVALID;
        TriPiSchedReq *r = tripi_scheduler_submit_ex(w->sched, &sub, &st);
        if (!r) {
            if (st == TRIPI_SCHED_ERR_SHUTDOWN) {
                atomic_fetch_add(&w->rej_shutdown, 1);
                break;
            }
            usleep(100);
            continue;
        }
        atomic_fetch_add(&w->submitted, 1);
        if ((it % 9) == 0) {
            tripi_sched_req_cancel(r, "pixel_race_cancel");
        }
        (void)tripi_sched_req_wait_done(r, NULL, NULL, NULL);
        /* Immediately release caller's ref so any unlocked s->active[i] access in stop() trips ASan/TSan! */
        tripi_sched_req_release(r);
        atomic_fetch_add(&w->finished, 1);
    }
    return NULL;
}

static void test_group8_pixellm_batch_stop_race(void) {
    int total_sub = 0, total_fin = 0, total_sd = 0;

    for (int cycle = 0; cycle < 16; cycle++) {
        TriPiEngine *eng = syn_engine_create(false);
        SynPixelModel *pm = (SynPixelModel *)calloc(1, sizeof(SynPixelModel));
        CHECK(pm != NULL, "calloc SynPixelModel");
        atomic_init(&pm->step_delay_us, 150);
        atomic_init(&pm->create_counter, 0);
        atomic_init(&pm->batch_counter, 0);
        atomic_init(&pm->fail_create_every, 19);
        atomic_init(&pm->fail_batch_every, 23);

        eng->pixel_model        = pm;
        eng->info.family        = TRIPI_FAMILY_PIXELLM;
        eng->info.can_batch     = false;
        eng->info.max_batch_cap = 64;
        eng->info.vocab         = 257;
        eng->info.tmax          = 256;

        TriPiSchedulerConfig cfg;
        tripi_scheduler_config_default(&cfg);
        cfg.max_batch        = 16;
        cfg.force_batch_path = true;
        cfg.max_queued       = 64;
        TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
        CHECK(sched != NULL, "create pixellm sched");

        enum { NW = 6 };
        PixelRaceWorker workers[NW];
        pthread_t ths[NW];
        for (int t = 0; t < NW; t++) {
            memset(&workers[t], 0, sizeof(workers[t]));
            workers[t].sched   = sched;
            workers[t].tid     = cycle * 16 + t;
            workers[t].n_iters = 40;
            CHECK(pthread_create(&ths[t], NULL, pixel_race_worker_main, &workers[t]) == 0, "spawn px %d", t);
        }

        usleep((useconds_t)(1000 + (cycle % 5) * 800));
        tripi_scheduler_stop(sched);

        for (int t = 0; t < NW; t++) {
            CHECK(pthread_join(ths[t], NULL) == 0, "join px %d", t);
            total_sub += atomic_load(&workers[t].submitted);
            total_fin += atomic_load(&workers[t].finished);
            total_sd  += atomic_load(&workers[t].rej_shutdown);
        }

        TriPiSchedStats sst;
        tripi_scheduler_stats(sched, &sst);
        CHECK(sst.pending_requests == 0 && sst.queued_requests == 0 && sst.active_requests == 0,
              "pixellm cycle %d leak: pending=%d queued=%d active=%d",
              cycle, sst.pending_requests, sst.queued_requests, sst.active_requests);
        CHECK(sst.total_submitted == sst.total_completed + sst.total_cancelled + sst.total_expired,
              "pixellm cycle %d accounting mismatch", cycle);

        tripi_scheduler_destroy(sched);
        eng->pixel_model = NULL;
        free(pm);
        syn_engine_destroy(eng);
    }

    CHECK(total_sub > 0 && total_sub == total_fin,
          "pixellm race sub=%d fin=%d sd=%d", total_sub, total_fin, total_sd);
    printf("ok (8) Phase 1.3a PixelLM batch completion vs stop() TSan/ASan stress (16 cycles x 6 threads): "
           "sub=%d fin=%d rej_sd=%d\n", total_sub, total_fin, total_sd);
}

/* ============================================================================
 * Group 9 (Phase 1.3a): Concurrent tripi_scheduler_submit_ex() vs stop()/destroy()
 *
 * Hammers submit_ex() (with prefix hashing, TriPiReqOptions clones, and disk prefetch
 * enabled) from 8 threads while racing tripi_scheduler_stop() + verifying n_pending==0
 * immediately upon return from stop() across 20 rapid stop/destroy cycles.
 * ============================================================================ */
typedef struct {
    TriPiScheduler *sched;
    int             tid;
    _Atomic int    *go;
    _Atomic int     ok_count;
    _Atomic int     sd_count;
} SubmitStopWorker;

static void *submit_stop_worker_main(void *arg) {
    SubmitStopWorker *w = (SubmitStopWorker *)arg;
    while (atomic_load_explicit(w->go, memory_order_acquire) == 0) {
        usleep(50);
    }
    int32_t prompt[32];
    for (int i = 0; i < 32; i++) prompt[i] = 100 + w->tid + i;
    for (int it = 0; it < 40; it++) {
        TriPiReqOptions opts;
        tripi_req_opts_init_default(&opts);
        (void)tripi_req_opts_set_tenant_id(&opts, (w->tid & 1) ? "ta" : "tb");

        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        tripi_gen_params_default(&sub.gp);
        sub.prompt_ids = prompt;
        sub.n_prompt   = 32;
        sub.prefix_len = ((it & 1) == 0) ? 20 : 0;
        sub.stream     = true;
        sub.gp.max_new = 2;
        sub.opts       = &opts;
        snprintf(sub.prefix_id.conversation_id, sizeof(sub.prefix_id.conversation_id), "c-%d", w->tid);

        TriPiSchedSubmitStatus st = TRIPI_SCHED_ERR_INVALID;
        TriPiSchedReq *r = tripi_scheduler_submit_ex(w->sched, &sub, &st);
        tripi_req_opts_destroy(&opts);
        if (!r) {
            CHECK(st == TRIPI_SCHED_ERR_SHUTDOWN || st == TRIPI_SCHED_ERR_FULL_GLOBAL ||
                  st == TRIPI_SCHED_ERR_FULL_TENANT, "unexpected submit status %d", (int)st);
            if (st == TRIPI_SCHED_ERR_SHUTDOWN) {
                atomic_fetch_add(&w->sd_count, 1);
                break;
            }
            continue;
        }
        atomic_fetch_add(&w->ok_count, 1);
        (void)tripi_sched_req_wait_done(r, NULL, NULL, NULL);
        tripi_sched_req_release(r);
    }
    return NULL;
}

static void test_group9_submit_stop_destroy_race(void) {
    int total_ok = 0, total_sd = 0;

    for (int cycle = 0; cycle < 20; cycle++) {
        char dir_tmpl[] = "/tmp/tripi_sched_p13_sub_XXXXXX";
        char *dir = mkdtemp(dir_tmpl);
        CHECK(dir != NULL, "mkdtemp sub race");

        TriPiEngine *eng = syn_engine_create(true);
        SynBackend *sb = (SynBackend *)eng->ops_ctx;
        atomic_store(&sb->step_delay_us, 500);

        TriPiSchedulerConfig cfg;
        tripi_scheduler_config_default(&cfg);
        cfg.max_batch      = 4;
        cfg.max_queued     = 32;
        cfg.checkpoint_dir = dir;
        TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
        CHECK(sched != NULL, "create submit-stop sched");

        _Atomic int go = 0;
        enum { NW = 8 };
        SubmitStopWorker workers[NW];
        pthread_t ths[NW];
        for (int t = 0; t < NW; t++) {
            memset(&workers[t], 0, sizeof(workers[t]));
            workers[t].sched = sched;
            workers[t].tid   = cycle * 16 + t;
            workers[t].go    = &go;
            CHECK(pthread_create(&ths[t], NULL, submit_stop_worker_main, &workers[t]) == 0, "spawn ss %d", t);
        }

        atomic_store_explicit(&go, 1, memory_order_release);
        usleep((useconds_t)(200 + (cycle % 6) * 400));
        tripi_scheduler_stop(sched);

        /* Immediately upon stop() returning, n_pending MUST already be 0! */
        TriPiSchedStats mid_st;
        tripi_scheduler_stats(sched, &mid_st);
        CHECK(mid_st.pending_requests == 0,
              "cycle %d stop() returned with pending_requests=%d", cycle, mid_st.pending_requests);

        for (int t = 0; t < NW; t++) {
            CHECK(pthread_join(ths[t], NULL) == 0, "join ss %d", t);
            total_ok += atomic_load(&workers[t].ok_count);
            total_sd += atomic_load(&workers[t].sd_count);
        }

        TriPiSchedStats sst;
        tripi_scheduler_stats(sched, &sst);
        CHECK(sst.pending_requests == 0 && sst.queued_requests == 0 && sst.active_requests == 0,
              "cycle %d leak: p=%d q=%d a=%d", cycle, sst.pending_requests, sst.queued_requests, sst.active_requests);
        CHECK(sst.total_submitted == sst.total_completed + sst.total_cancelled + sst.total_expired,
              "cycle %d accounting drift", cycle);

        tripi_scheduler_destroy(sched);
        syn_engine_destroy(eng);
        rm_temp_dir_strict(dir);
    }

    CHECK(total_sd > 0, "expected shutdown rejections during submit-vs-stop stress");
    printf("ok (9) Phase 1.3a submit_ex() vs stop()/destroy() TSan/ASan stress (20 cycles x 8 threads): "
           "ok=%d rej_sd=%d\n", total_ok, total_sd);
}

/* ============================================================================
 * Group 10 (R7(a)): LoRA Scale Sync Failure Preserves slot_needs_release[sid]
 *
 * When sched_sync_lora_scale_for_req() fails during idle-batch admission,
 * sched_admit_batch_ex_locked() must free the slot via sched_free_active_slot_locked()
 * so slot_needs_release[sid] stays true and the inference thread reclaims the slot
 * via backend_slot_reset() (MADV_DONTNEED) without leaking or stranding dirty pages.
 * ============================================================================ */
static void test_group10_lora_scale_error_slot_release(void) {
    TriPiEngine *eng = syn_engine_create(true /* can_batch = true (TRIPI_FAMILY_MOE) */);
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    eng->info.has_lora = true;

    TriPiSchedulerConfig cfg;
    tripi_scheduler_config_default(&cfg);
    cfg.max_batch        = 2;
    cfg.max_total_slots  = 1; /* Single slot: forces prefix eviction before LoRA scale check! */
    cfg.force_batch_path = true;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &cfg);
    CHECK(sched != NULL, "create sched 10");

    /* 10a. Seed slot 0 with a cached prefix (succeeds with fail_lora_scale=0). */
    int32_t p1[24];
    for (int i = 0; i < 24; i++) p1[i] = 100 + i;
    TriPiSchedSubmit s1;
    init_basic_submit(&s1, p1, 24, "t_lora", TRIPI_PRIO_NORMAL, 0u, 2);
    s1.prefix_len = 16;
    snprintf(s1.prefix_id.conversation_id, sizeof(s1.prefix_id.conversation_id), "conv_lora_pfx");
    TriPiSchedReq *r1 = tripi_scheduler_submit(sched, &s1);
    CHECK(r1 != NULL, "submit r1");
    CHECK(tripi_sched_req_wait_done(r1, NULL, NULL, NULL) == 0, "r1 completes");
    tripi_sched_req_release(r1);

    /* Wait briefly for any initial idle-slot cleanup to quiesce before recording baseline. */
    usleep(10000);
    int resets_before = atomic_load(&sb->slot_resets);

    /* 10b. Arm LoRA scale sync failure and submit a request with a distinct adapter scale.
     *      Because max_total_slots==1, admission allocates/evicts slot 0 (clearing slot_needs_release),
     *      then fails sched_sync_lora_scale_for_req(). sched_free_active_slot_locked() MUST re-arm
     *      slot_needs_release[0]=true so the idle loop runs backend_slot_reset(0)! */
    atomic_store(&sb->fail_lora_scale, 1);

    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);
    CHECK(tripi_req_opts_add_adapter(&opts, "demo_lora", 0.5f) == 0, "add demo_lora adapter");

    int32_t p2[4] = { 201, 202, 203, 204 };
    TriPiSchedSubmit s2;
    init_basic_submit(&s2, p2, 4, "t_lora", TRIPI_PRIO_NORMAL, 0u, 2);
    s2.opts = &opts;
    TriPiSchedReq *r2 = tripi_scheduler_submit(sched, &s2);
    tripi_req_opts_destroy(&opts);
    CHECK(r2 != NULL, "submit r2");

    TriPiGenStats st2;
    int rc2 = tripi_sched_req_wait_done(r2, NULL, NULL, &st2);
    CHECK(rc2 == -EINVAL && tripi_sched_req_finish_reason(r2) == TRIPI_FINISH_ERROR &&
          strcmp(st2.finish_reason, "error") == 0,
          "r2 expected -EINVAL/TRIPI_FINISH_ERROR on LoRA scale fail (rc=%d fr=%d reason=%s)",
          rc2, (int)tripi_sched_req_finish_reason(r2), st2.finish_reason);
    tripi_sched_req_release(r2);

    /* Poll up to 500ms for scheduler_main's idle-slot release loop to call backend_slot_reset(0). */
    int resets_after = resets_before;
    for (int i = 0; i < 100; i++) {
        resets_after = atomic_load(&sb->slot_resets);
        if (resets_after > resets_before) break;
        usleep(5000);
    }
    CHECK(resets_after > resets_before,
          "R7(a): LoRA scale error must preserve slot_needs_release[sid] and trigger slot_reset "
          "(before=%d after=%d)", resets_before, resets_after);

    /* 10c. Disarm failure and confirm slot 0 is cleanly reusable with zero leaks. */
    atomic_store(&sb->fail_lora_scale, 0);
    int32_t p3[4] = { 301, 302, 303, 304 };
    TriPiSchedSubmit s3;
    init_basic_submit(&s3, p3, 4, "t_lora", TRIPI_PRIO_NORMAL, 0u, 2);
    TriPiSchedReq *r3 = tripi_scheduler_submit(sched, &s3);
    CHECK(r3 != NULL, "submit r3");
    CHECK(tripi_sched_req_wait_done(r3, NULL, NULL, NULL) == 0, "r3 succeeds cleanly on reused slot");
    tripi_sched_req_release(r3);

    tripi_scheduler_stop(sched);

    TriPiSchedStats sst;
    tripi_scheduler_stats(sched, &sst);
    CHECK(sst.pending_requests == 0 && sst.queued_requests == 0 && sst.active_requests == 0,
          "group 10 leak: p=%d q=%d a=%d", sst.pending_requests, sst.queued_requests, sst.active_requests);
    CHECK(sst.total_submitted == sst.total_completed + sst.total_cancelled + sst.total_expired,
          "group 10 accounting drift");

    tripi_scheduler_destroy(sched);
    syn_engine_destroy(eng);
    printf("ok (10) R7(a) LoRA scale error preserves slot_needs_release & triggers idle slot_reset "
           "(resets %d -> %d)\n", resets_before, resets_after);
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    test_group1_equal_priority_tenant_alternation();
    test_group2_priority_precedence_and_anti_starvation();
    test_group3_single_tenant_fifo();
    test_group4_batch_compatibility_and_drain();
    test_group5_nonhead_expiry_while_blocked_in_engine();
    test_group6_caps_statuses_and_validation();
    test_group7_tsan_race_torture();
    test_group8_pixellm_batch_stop_race();
    test_group9_submit_stop_destroy_race();
    test_group10_lora_scale_error_slot_release();
    printf("test_sched_fairness_unit: ALL PASS (10 groups)\n");
    return 0;
}
