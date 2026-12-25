/*
 * test_server_e2e_unit.c - Host-Native Real Loopback HTTP/HTTPS E2E Test Harness
 *                          for csrc/tripi_server_app.{h,c} (Phase 0.3).
 *
 * Compiles and links the REAL server, HTTP framing, lifecycle, admin, Ollama,
 * Responses, Response Store, Anthropic, Gemini, FIM, LoRA registry, runtime TLS,
 * scheduler, fanout, prompt, gen_compat, Jinja, grammar, recall_plan,
 * recall_arbiter, episodic_archive, embed_static, prefix_index, MKKV cache/route,
 * hybrid cache, auth, metrics, model_manager, server_models, strict_cfg,
 * generate, tokenizer, and GGUF parser on x86_64 host under ASan+UBSan+LSan
 * and TSan.
 *
 * Uses ONLY clean, thread-safe, zero-abort() synthetic TriPiEngine backend seam
 * stubs (injected via TriPiServerBackendFactory) and a real tiny Qwen3.5 BPE
 * GGUF tokenizer built in an isolated mktemp directory.
 *
 * Exercises real TCP loopback (127.0.0.1:0) plaintext HTTP AND native runtime-
 * loaded OpenSSL TLS (when libssl + openssl CLI are available):
 *   - GET  /health, /ready, /v1/models, /metrics, /metrics/prometheus, /props, /slots
 *   - POST /v1/chat/completions (non-streaming + SSE streaming), /v1/completions
 *   - GET  /api/version, /api/tags, /api/ps
 *   - POST /api/chat (non-streaming + NDJSON), /api/generate (non-streaming + NDJSON)
 *   - POST /v1/responses, /v1/messages, /v1beta/models/<m>:generateContent
 *   - POST /tokenize, /detokenize, /infill
 *   - Concurrent multi-client loopback stress (TSan)
 *   - Clean graceful shutdown (tripi_server_app_shutdown) with zero leaks/races.
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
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
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tripi_anima.h"
#include "tripi_detect.h"
#include "tripi_engine_c.h"
#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_ideogram4.h"
#include "tripi_json.h"
#include "tripi_lora.h"
#include "tripi_time.h"
#include "tripi_mkkv.h"
#include "tripi_mm.h"
#include "tripi_model_manager.h"
#include "tripi_server_app.h"
#include "tripi_tls.h"
#include "tripi_tokenizer.h"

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

static void rm_rf(const char *path) {
    if (!path || !path[0]) return;
    struct stat sb;
    if (lstat(path, &sb) != 0) return;
    if (S_ISDIR(sb.st_mode)) {
        DIR *dp = opendir(path);
        if (dp) {
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                char child[1024];
                int n = snprintf(child, sizeof(child), "%s/%s", path, de->d_name);
                if (n > 0 && (size_t)n < sizeof(child)) rm_rf(child);
            }
            closedir(dp);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

/* ============================================================================
 * 1. Clean Synthetic TriPiEngine Seam (Zero abort(), 100% Thread-Safe)
 * ============================================================================ */

enum {
    SYN_VOCAB      = 266, /* 256 GPT-2 byte tokens + 5 base specials + 5 Qwen FIM tokens */
    SYN_H          = 16,
    SYN_SLOTS      = 16,
    SYN_EOS_ID     = 258, /* <|endoftext|> */
    SYN_MAX_REPLY  = 32,
};

static const char k_expected_reply[] = "hello-tripi";

typedef struct {
    uint64_t state;
    int32_t  n_pos;
    int32_t  gen_step;
} SynSlot;

typedef struct {
    uint32_t magic;
    int32_t  n_pos;
    int32_t  gen_step;
    int32_t  pad0;
    uint64_t state;
    uint64_t pad1;
} SynSlotBlob;

struct TriPiGemma4Runner {
    SynSlot     live;
    SynSlot     slots[SYN_SLOTS];
    int32_t     active_slot;
    int32_t     phys_offset;
    int32_t     rebase_count;
    int32_t     mkkv_injections;
    /* p10b test instrumentation (zero-initialized for non-Gemma-4 suites) */
    bool        has_attn_sculpt;
    bool        has_fused_topk;
    int32_t     tmax_rope;
    int32_t     rope_shift;
    int32_t     doc_bias_len;
    float       doc_bias[512];
    int32_t     last_set_rope_shift;
    int32_t     last_set_bias_len;
    float       last_set_bias[512];
    int32_t     last_upd_bias_len;
    float       last_upd_bias[512];
    _Atomic int set_sculpt_calls;
    _Atomic int update_bias_calls;
    _Atomic int clear_sculpt_calls;
    _Atomic int verify_calls;
    bool        post_cite_active;
    int32_t     pre_ids[64];
    int32_t     pre_len;
    int32_t     post_ids[64];
    int32_t     post_len;
    int32_t     committed_pre_cursor;
    int32_t     committed_post_cursor;
};

typedef struct {
    SynSlot          live;
    SynSlot          slots[SYN_SLOTS];
    int32_t          reply_ids[SYN_MAX_REPLY];
    int32_t          reply_len;
    _Atomic bool     destroyed;
    _Atomic int      active_calls;
    _Atomic uint64_t total_steps;
} SynBackend;

static _Thread_local SynBackend *t_active_syn = NULL;

static int32_t syn_token_at(const SynBackend *sb, int32_t step) {
    if (!sb || step < 0) return SYN_EOS_ID;
    if (step < sb->reply_len) return sb->reply_ids[step];
    return SYN_EOS_ID;
}

static void syn_encode_h(uint64_t st, int32_t next_tok, float h[SYN_H]) {
    for (int i = 0; i < SYN_H - 1; i++) {
        h[i] = (float)((st >> (i * 4)) & 0xFULL);
    }
    h[SYN_H - 1] = (float)next_tok;
}

static void syn_logits_for_tok(int32_t next_tok, float out[SYN_VOCAB]) {
    for (int v = 0; v < SYN_VOCAB; v++) out[v] = -50.0f;
    if (next_tok >= 0 && next_tok < SYN_VOCAB) {
        out[next_tok] = 50.0f;
    } else {
        out[SYN_EOS_ID] = 50.0f;
    }
}

/* Core engine defaults & accessors */
void tripi_engine_config_default(TriPiEngineConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->tmax            = 4096;
    cfg->lora_scale      = 1.0f;
    cfg->npu_policy      = TRIPI_POLICY_AUTO;
    cfg->gpu_head_policy = TRIPI_POLICY_AUTO;
}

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

TriPiEngine *tripi_engine_create(const TriPiEngineConfig *cfg) { (void)cfg; return NULL; }
void         tripi_engine_destroy(TriPiEngine *eng) { (void)eng; }
void         tripi_engine_info(const TriPiEngine *eng, TriPiEngineInfo *out) { if (eng && out) *out = eng->info; }
bool         tripi_engine_has_kv_min_pos(const TriPiEngine *eng) {
    return (eng && eng->gemma4_runner) ? eng->gemma4_runner->has_attn_sculpt : false;
}
bool         tripi_engine_has_mkkv_attn_sculpt(const TriPiEngine *eng) {
    return (eng && eng->gemma4_runner) ? eng->gemma4_runner->has_attn_sculpt : false;
}
int32_t      tripi_engine_gemma4_tmax_rope(const TriPiEngine *eng) {
    return (eng && eng->gemma4_runner) ? eng->gemma4_runner->tmax_rope : 0;
}
const TriPiTokenizer      *tripi_engine_tokenizer(const TriPiEngine *eng) { return eng ? eng->tok : NULL; }
const TriPiGguf           *tripi_engine_gguf(const TriPiEngine *eng) { return eng ? eng->gguf : NULL; }
TriPiPld                  *tripi_engine_pld(TriPiEngine *eng) { return eng ? eng->pld : NULL; }
const TriPiResolvedConfig *tripi_engine_resolved_config(const TriPiEngine *eng) { return eng ? &eng->resolved_cfg : NULL; }
TriPiGemma4Runner         *tripi_engine_gemma4_runner(TriPiEngine *eng) { return eng ? eng->gemma4_runner : NULL; }
TriPiPixelModel           *tripi_engine_pixel_model(TriPiEngine *eng) { return eng ? eng->pixel_model : NULL; }
bool tripi_engine_mtp_enabled(const TriPiEngine *eng, const TriPiGenParams *gp) { (void)eng; (void)gp; return false; }
void tripi_engine_spec_gate_stats(const TriPiEngine *eng, TriPiSpecGateStats *out) {
    if (out) {
        if (eng) *out = eng->spec_gate;
        else memset(out, 0, sizeof(*out));
    }
}
int tripi_engine_set_lora_scale_mult(TriPiEngine *eng, float scale_mult) {
    if (!eng || !isfinite(scale_mult) || scale_mult < 0.0f) return -1;
    eng->lora_scale_mult = scale_mult;
    return 0;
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
void tripi_eng_clear_backend_err(TriPiEngine *eng) { if (eng) eng->last_error = 0; }
int  tripi_eng_check_backend_err(TriPiEngine *eng) { return eng ? eng->last_error : -1; }

void tripi_engine_reset(TriPiEngine *eng) {
    if (!eng || !eng->ops_ctx) return;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "engine_reset after destroy");
    sb->live.state    = 0x1122334455667788ULL;
    sb->live.n_pos    = 0;
    sb->live.gen_step = 0;
}

int tripi_engine_prefill_embeds_ex(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                   int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    (void)embeds_opt;
    if (!eng || !ids || n <= 0) return -1;
    if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        int32_t tok0 = SYN_EOS_ID;
        int rc = tripi_gemma4_prefill(eng->gemma4_runner, ids, n, do_head, false, 0,
                                      NULL, NULL, NULL, &tok0);
        if (rc != 0) return rc;
        float h[SYN_H];
        syn_encode_h(eng->gemma4_runner->live.state, tok0, h);
        if (out_h) memcpy(out_h, h, sizeof(h));
        if (do_head && out_tok) *out_tok = tok0;
        return 0;
    }
    if (!eng->ops_ctx) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "prefill after destroy");
    atomic_fetch_add(&sb->active_calls, 1);
    if (pos0 == 0) {
        sb->live.state    = 0x1122334455667788ULL;
        sb->live.n_pos    = 0;
        sb->live.gen_step = 0;
    }
    sb->live.n_pos = pos0 + n;
    int32_t tok0 = syn_token_at(sb, 0);
    float h[SYN_H];
    syn_encode_h(sb->live.state, tok0, h);
    if (out_h) memcpy(out_h, h, sizeof(h));
    if (do_head && out_tok) *out_tok = tok0;
    atomic_fetch_sub(&sb->active_calls, 1);
    return 0;
}

int tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                            bool do_head, float *out_h, int32_t *out_tok) {
    return tripi_engine_prefill_embeds_ex(eng, ids, NULL, n, pos0, do_head, out_h, out_tok);
}

int tripi_engine_body_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h) {
    if (!eng) return -1;
    if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        int32_t nt = SYN_EOS_ID;
        int rc = tripi_gemma4_step(eng->gemma4_runner, tok, false, NULL, NULL, &nt);
        if (rc != 0) return rc;
        if (out_h) syn_encode_h(eng->gemma4_runner->live.state, nt, out_h);
        return 0;
    }
    (void)tok;
    if (!eng->ops_ctx) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "body_step after destroy");
    atomic_fetch_add(&sb->active_calls, 1);
    sb->live.n_pos = pos + 1;
    sb->live.gen_step++;
    int32_t nt = syn_token_at(sb, sb->live.gen_step);
    atomic_fetch_add(&sb->total_steps, 1u);
    if (out_h) syn_encode_h(sb->live.state, nt, out_h);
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
    sb->slots[slot_id]       = sb->live;
    sb->slots[slot_id].n_pos = n_pos;
    return 0;
}

int tripi_engine_batch_forward(TriPiEngine *eng, int B, const int *slot_ids, const int *pos0s,
                               const int *lens, const int32_t *flat_ids, int is_verify,
                               int32_t *out_argmax_opt, float *out_h_final_opt) {
    (void)flat_ids;
    if (!eng || !eng->ops_ctx || B <= 0) return -1;
    SynBackend *sb = (SynBackend *)eng->ops_ctx;
    CHECK(!atomic_load(&sb->destroyed), "batch_forward after destroy");
    atomic_fetch_add(&sb->active_calls, 1);
    int off = 0;
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= SYN_SLOTS) {
            atomic_fetch_sub(&sb->active_calls, 1);
            return -1;
        }
        if (pos0s[b] == 0 || lens[b] > 1) {
            sb->slots[sid].gen_step = 0;
        } else {
            sb->slots[sid].gen_step++;
        }
        sb->slots[sid].n_pos = pos0s[b] + lens[b];
        int32_t nt = syn_token_at(sb, sb->slots[sid].gen_step);
        if (is_verify && out_argmax_opt) {
            for (int j = 0; j < lens[b]; j++) out_argmax_opt[off + j] = nt;
        } else {
            if (out_h_final_opt) {
                syn_encode_h(sb->slots[sid].state, nt, out_h_final_opt + (size_t)b * SYN_H);
            }
            if (out_argmax_opt) out_argmax_opt[b] = nt;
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

/* Clean non-aborting engine-seam stubs for optional/hardware families */
void tripi_proc_mem_mib(double *out_rss_mib, double *out_hwm_mib) {
    if (out_rss_mib) *out_rss_mib = 32.0;
    if (out_hwm_mib) *out_hwm_mib = 32.0;
}
uint32_t tripi_v4_abi_version(void) { return TRIPI_V4_ABI_VERSION; }
void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids, int n_rows, int K, float *out_f32) {
    (void)rt; (void)src; (void)type; (void)row_ids;
    if (out_f32 && n_rows > 0 && K > 0) memset(out_f32, 0, (size_t)n_rows * (size_t)K * sizeof(float));
}
void tripi_runtime_pin_caller(TriPiRuntime *rt) { (void)rt; }
void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) { (void)rt; }

int tripi_v4_moe_slot_reset(TriPiV4Moe *m, int s) { SynBackend *sb = m ? (SynBackend *)m : t_active_syn; if (!sb || s < 0 || s >= SYN_SLOTS) return -1; memset(&sb->slots[s], 0, sizeof(SynSlot)); return 0; }
int tripi_v4_moe_slot_copy(TriPiV4Moe *m, int d, int s) { SynBackend *sb = m ? (SynBackend *)m : t_active_syn; if (!sb || d < 0 || d >= SYN_SLOTS || s < 0 || s >= SYN_SLOTS) return -1; sb->slots[d] = sb->slots[s]; return 0; }
size_t tripi_v4_moe_slot_serialized_size(const TriPiV4Moe *m, int s) { (void)m; (void)s; return sizeof(SynSlotBlob); }
int tripi_v4_moe_slot_serialize(const TriPiV4Moe *m, int s, void *buf, size_t cap, size_t *out) {
    const SynBackend *sb = m ? (const SynBackend *)m : t_active_syn;
    if (!sb || s < 0 || s >= SYN_SLOTS || !buf || cap < sizeof(SynSlotBlob)) return -1;
    SynSlotBlob b = { 0x53594E35u, sb->slots[s].n_pos, sb->slots[s].gen_step, 0, sb->slots[s].state, 0 };
    memcpy(buf, &b, sizeof(b));
    if (out) *out = sizeof(b);
    return 0;
}
int tripi_v4_moe_slot_deserialize(TriPiV4Moe *m, int s, const void *buf, size_t len, int *out_pos) {
    SynBackend *sb = m ? (SynBackend *)m : t_active_syn;
    if (!sb || s < 0 || s >= SYN_SLOTS || !buf || len != sizeof(SynSlotBlob)) return -1;
    SynSlotBlob b; memcpy(&b, buf, sizeof(b));
    sb->slots[s].n_pos    = b.n_pos;
    sb->slots[s].gen_step = b.gen_step;
    sb->slots[s].state    = b.state;
    if (out_pos) *out_pos = b.n_pos;
    return 0;
}
void tripi_v4_moe_slot_free_all(TriPiV4Moe *m) { (void)m; }
int  tripi_v4_moe_batch_snapshot(TriPiV4Moe *m, int B, const int32_t *s) { (void)m; (void)B; (void)s; return 0; }
int  tripi_v4_moe_batch_commit(TriPiV4Moe *m, int B, const int32_t *s, const int32_t *p, const int32_t *a, const int32_t *mv) { (void)m; (void)B; (void)s; (void)p; (void)a; (void)mv; return 0; }
void tripi_v4_moe_snapshot_state(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_restore_state(TriPiV4Moe *m) { (void)m; }
void tripi_v4_moe_set_next_verify_keep_rows(TriPiV4Moe *m, int k) { (void)m; (void)k; }
int  tripi_eng_moe_verify_batch(TriPiEngine *e, const int32_t *t, int m, int p, int32_t *o, float *h) { (void)e; (void)t; (void)m; (void)p; (void)o; (void)h; return -1; }
void tripi_v4_moe_commit_spec_state(TriPiV4Moe *m, const int32_t *t, int p, int a, int mv) { (void)m; (void)t; (void)p; (void)a; (void)mv; }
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

void tripi_v4_eagle3_encode(TriPiV4Eagle3 *e, const float *f, int n, float *g) { (void)e; (void)f; (void)n; (void)g; }
void tripi_v4_eagle3_feed_batch(TriPiV4Eagle3 *e, const int32_t *t, const float *g, int n, int p) { (void)e; (void)t; (void)g; (void)n; (void)p; }
int32_t tripi_v4_eagle3_step(TriPiV4Eagle3 *e, int32_t t, int p, const float *g, float *h, int r0, int r1, float *s) { (void)e; (void)t; (void)p; (void)g; (void)h; (void)r0; (void)r1; (void)s; return -1; }
int  tripi_v4_gptoss_get_eagle3_feats(const TriPiV4GptOss *go, int r, float *o) { (void)go; (void)r; (void)o; return 0; }
void tripi_v4_gptoss_verify_batch(TriPiV4GptOss *go, const int32_t *t, int m, int p, int32_t *g, float *h) { (void)go; (void)t; (void)m; (void)p; (void)g; (void)h; }

int32_t tripi_eng_run_q4_head(TriPiEngine *e, const float *h) { (void)e; (void)h; return -1; }
int32_t tripi_eng_run_moe_head(TriPiEngine *e, const float *x, const float *h) { (void)e; (void)x; (void)h; return -1; }
void    tripi_eng_run_moe_head_batch(TriPiEngine *e, const float *h, int m, int32_t *o) { (void)e; (void)h; (void)m; (void)o; }
int     tripi_eng_prefill_moe_hetero(TriPiEngine *e, const int32_t *i, const float *em, int n, int p, bool dh, float *oh, int32_t *ot) { (void)e; (void)i; (void)em; (void)n; (void)p; (void)dh; (void)oh; (void)ot; return -1; }
bool    tripi_eng_try_lazy_dense27b_init(TriPiEngine *e) { (void)e; return false; }
bool    tripi_eng_try_lazy_npu_init(TriPiEngine *e) { (void)e; return false; }

/* Hybrid-state CHSP / MHSP engine seam stubs (fail-closed) */
size_t  tripi_engine_nh_chsp_size(const struct TriPiEngine *e, size_t pc, size_t lp) { (void)e; (void)pc; (void)lp; return 0u; }
int     tripi_engine_nh_chsp_serialize(const struct TriPiEngine *e, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], const uint8_t p[32], const char *pc, const char *lp, uint8_t *o, size_t c, size_t *ol) { (void)e; (void)m; (void)t; (void)a; (void)p; (void)pc; (void)lp; (void)o; (void)c; (void)ol; return -1; }
int     tripi_engine_nh_chsp_validate(const struct TriPiEngine *e, const uint8_t *b, size_t l, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], char *er, size_t ec) { (void)e; (void)b; (void)l; (void)m; (void)t; (void)a; (void)er; (void)ec; return -1; }
int     tripi_engine_nh_chsp_restore(struct TriPiEngine *e, const uint8_t *b, size_t l, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], char *er, size_t ec) { (void)e; (void)b; (void)l; (void)m; (void)t; (void)a; (void)er; (void)ec; return -1; }
void    tripi_engine_nh_chsp_reset(struct TriPiEngine *e) { (void)e; }
int32_t tripi_engine_nh_chsp_pos(const struct TriPiEngine *e) { (void)e; return 0; }
size_t  tripi_engine_q4_mhsp_size(struct TriPiEngine *e, int n) { (void)e; (void)n; return 0u; }
int     tripi_engine_q4_mhsp_serialize(struct TriPiEngine *e, int n, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], const uint8_t p[32], uint8_t *o, size_t c, size_t *ol) { (void)e; (void)n; (void)m; (void)t; (void)a; (void)p; (void)o; (void)c; (void)ol; return -1; }
int     tripi_engine_q4_mhsp_validate(struct TriPiEngine *e, const uint8_t *b, size_t l, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], char *er, size_t ec) { (void)e; (void)b; (void)l; (void)m; (void)t; (void)a; (void)er; (void)ec; return -1; }
int     tripi_engine_q4_mhsp_restore(struct TriPiEngine *e, const uint8_t *b, size_t l, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], int *on, char *er, size_t ec) { (void)e; (void)b; (void)l; (void)m; (void)t; (void)a; (void)on; (void)er; (void)ec; return -1; }
void    tripi_engine_q4_mhsp_reset_slot(struct TriPiEngine *e) { (void)e; }

/* Gemma-4 / NPU / Dense27B / Drafter / Flung / Pixel / Stream / Zaya seam stubs */
void    tripi_gemma4_set_spec_prefill_profile(TriPiGemma4Runner *r, struct TriPiSpecPrefillProfile *p) { (void)r; (void)p; }
double  tripi_gemma4_rope_theta_global(const TriPiGemma4Runner *r) { (void)r; return 1000000.0; }
int     tripi_gemma4_global_rope_dim(const TriPiGemma4Runner *r) { (void)r; return 512; }
bool    tripi_gemma4_has_attn_sculpt(const TriPiGemma4Runner *r) { return r ? r->has_attn_sculpt : false; }
int     tripi_gemma4_set_attn_sculpt(TriPiGemma4Runner *r, int32_t rope_shift, const float *doc_bias, int32_t doc_bias_len) {
    if (!r || !r->has_attn_sculpt || rope_shift < 0 || doc_bias_len < 0 || doc_bias_len > 512) return -1;
    if (doc_bias_len > 0 && !doc_bias) return -1;
    r->rope_shift = rope_shift;
    r->doc_bias_len = doc_bias_len;
    if (doc_bias_len > 0) memcpy(r->doc_bias, doc_bias, (size_t)doc_bias_len * sizeof(float));
    r->last_set_rope_shift = rope_shift;
    r->last_set_bias_len = doc_bias_len;
    if (doc_bias_len > 0) memcpy(r->last_set_bias, doc_bias, (size_t)doc_bias_len * sizeof(float));
    r->post_cite_active = false;
    atomic_fetch_add(&r->set_sculpt_calls, 1);
    return 0;
}
int     tripi_gemma4_update_doc_bias(TriPiGemma4Runner *r, const float *doc_bias, int32_t doc_bias_len) {
    if (!r || !r->has_attn_sculpt || doc_bias_len < 0 || doc_bias_len > 512) return -1;
    if (doc_bias_len > 0 && !doc_bias) return -1;
    r->doc_bias_len = doc_bias_len;
    if (doc_bias_len > 0) memcpy(r->doc_bias, doc_bias, (size_t)doc_bias_len * sizeof(float));
    r->last_upd_bias_len = doc_bias_len;
    if (doc_bias_len > 0) memcpy(r->last_upd_bias, doc_bias, (size_t)doc_bias_len * sizeof(float));
    r->post_cite_active = true;
    r->committed_post_cursor = 0;
    atomic_fetch_add(&r->update_bias_calls, 1);
    return 0;
}
void    tripi_gemma4_clear_attn_sculpt(TriPiGemma4Runner *r) {
    if (!r) return;
    r->rope_shift = 0;
    r->doc_bias_len = 0;
    r->post_cite_active = false;
    atomic_fetch_add(&r->clear_sculpt_calls, 1);
}
int     tripi_gemma4_inject_mkkv_v2(TriPiGemma4Runner *r, const uint8_t *b, size_t l, int32_t o, TriPiMkkvInjectStats *s, char *e, size_t c) {
    if (!r || !b || l == 0u || o < 0) return -1;
    TriPiMkkvParsed mp;
    if (tripi_mkkv_parse(b, l, &mp, e, c) != 0) return -1;
    r->live.n_pos = o + (int32_t)mp.n_tokens;
    r->mkkv_injections++;
    r->post_cite_active = false;
    r->committed_pre_cursor = 0;
    r->committed_post_cursor = 0;
    if (s) {
        memset(s, 0, sizeof(*s));
        s->injected_tokens = (int32_t)mp.n_tokens;
        s->n_layers_written = (int32_t)mp.n_layers;
        s->dequant_ms = 0.25;
        s->inject_ms  = 0.15;
    }
    return 0;
}
int     tripi_gemma4_prefill(TriPiGemma4Runner *r, const int32_t *i, int n, bool d, bool c, int t, float *a, int *ar, float *ol, int32_t *ot) {
    (void)i; (void)c; (void)t; (void)a; (void)ar;
    if (!r || n <= 0) return -1;
    r->live.n_pos += n;
    int32_t tok0 = (r->pre_len > 0) ? r->pre_ids[0] : SYN_EOS_ID;
    r->committed_pre_cursor = 1;
    r->committed_post_cursor = 0;
    if (d && ot) *ot = tok0;
    if (ol) syn_logits_for_tok(tok0, ol);
    return 0;
}
int     tripi_gemma4_prefill_embeds(TriPiGemma4Runner *r, const float *em, const int32_t *i, int n, bool d, bool c, int t, float *a, int *ar, float *ol, int32_t *ot) { (void)r; (void)em; (void)i; (void)n; (void)d; (void)c; (void)t; (void)a; (void)ar; (void)ol; (void)ot; return -1; }
bool    tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r) { return r ? r->has_fused_topk : false; }
int     tripi_gemma4_prefill_topk(TriPiGemma4Runner *r, const float *e, const int32_t *i, int n, TriPiG4Topk *t) { (void)r; (void)e; (void)i; (void)n; (void)t; return -1; }
int     tripi_gemma4_step(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float *ol, int32_t *ot) {
    (void)t; (void)c; (void)a;
    if (!r) return -1;
    r->live.n_pos++;
    int32_t nt = SYN_EOS_ID;
    if (!r->post_cite_active) {
        nt = (r->committed_pre_cursor < r->pre_len) ? r->pre_ids[r->committed_pre_cursor] : SYN_EOS_ID;
        r->committed_pre_cursor++;
    } else {
        nt = (r->committed_post_cursor < r->post_len) ? r->post_ids[r->committed_post_cursor] : SYN_EOS_ID;
        r->committed_post_cursor++;
    }
    if (ot) *ot = nt;
    if (ol) syn_logits_for_tok(nt, ol);
    return 0;
}
int     tripi_gemma4_step_topk(TriPiGemma4Runner *r, int32_t t, TriPiG4Topk *tk) { (void)r; (void)t; (void)tk; return -1; }
int     tripi_gemma4_step_penalized(TriPiGemma4Runner *r, int32_t t, bool c, float *a, float rp, const int32_t *rec, int nr, int32_t *ot) { (void)r; (void)t; (void)c; (void)a; (void)rp; (void)rec; (void)nr; (void)ot; return -1; }
int     tripi_gemma4_head_last_topk(TriPiGemma4Runner *r, TriPiG4Topk *tk) { (void)r; (void)tk; return -1; }
int     tripi_gemma4_verify_batch(TriPiGemma4Runner *r, const int32_t *t, int m, int32_t *g, float *a, float *l) {
    (void)t; (void)a; (void)l;
    if (!r || !g || m <= 0) return -1;
    atomic_fetch_add(&r->verify_calls, 1);
    for (int j = 0; j < m; j++) {
        if (!r->post_cite_active) {
            int idx = r->committed_pre_cursor + j;
            g[j] = (idx < r->pre_len) ? r->pre_ids[idx] : SYN_EOS_ID;
        } else {
            int idx = r->committed_post_cursor + j;
            g[j] = (idx < r->post_len) ? r->post_ids[idx] : SYN_EOS_ID;
        }
    }
    return 0;
}
int     tripi_gemma4_verify_batch_penalized(TriPiGemma4Runner *r, const int32_t *t, int m, float rp, const int32_t *rec, int nr, int32_t *g, float *a) { (void)r; (void)t; (void)m; (void)rp; (void)rec; (void)nr; (void)g; (void)a; return -1; }
void    tripi_gemma4_commit_pos(TriPiGemma4Runner *r, int n) {
    if (!r || n <= 0) return;
    r->live.n_pos += n;
    if (!r->post_cite_active) r->committed_pre_cursor += n;
    else                      r->committed_post_cursor += n;
}
void    tripi_gemma4_stats(const TriPiGemma4Runner *r, TriPiGemma4Stats *out) { (void)r; if (out) memset(out, 0, sizeof(*out)); }
void    tripi_gemma4_reset(TriPiGemma4Runner *r) {
    if (!r) return;
    r->live.n_pos = 0;
    r->rope_shift = 0;
    r->doc_bias_len = 0;
    r->post_cite_active = false;
    r->committed_pre_cursor = 0;
    r->committed_post_cursor = 0;
}
int32_t tripi_gemma4_phys_offset(const TriPiGemma4Runner *r) { return r ? r->phys_offset : 0; }
int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r)    { return r ? r->live.n_pos : 0; }
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r){ return r ? r->rebase_count : 0; }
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
void tripi_zaya_heads_draft(TriPiZayaHeads *z, const float *h, int n, int32_t t, float tp, float th, uint64_t *r, int32_t *o, float *p, double *c, double *m) { (void)z; (void)h; (void)n; (void)t; (void)tp; (void)th; (void)r; (void)o; (void)p; (void)c; (void)m; }

/* Image / Vision / Detect / LoRA CLI helper seam stubs */
void tripi_anima_config_default(TriPiAnimaGenConfig *cfg) { if (cfg) memset(cfg, 0, sizeof(*cfg)); }
bool tripi_anima_is_model_dir(const char *path) { (void)path; return false; }
int  tripi_anima_generate_png(const char *d, const TriPiAnimaGenConfig *c, uint8_t **o, size_t *ol, TriPiAnimaStats *s, char *e, size_t ec) { (void)d; (void)c; (void)o; (void)ol; (void)s; (void)e; (void)ec; return -1; }
void tripi_i4_gen_config_preset(TriPiIdeogram4GenConfig *gcfg, TriPiI4Preset preset) { (void)preset; if (gcfg) memset(gcfg, 0, sizeof(*gcfg)); }
bool tripi_i4_is_model_dir(const char *path) { (void)path; return false; }
int  tripi_i4_generate_png(const char *d, const char *p, const TriPiIdeogram4GenConfig *c, uint8_t **o, size_t *ol, TriPiIdeogram4Stats *s, char *e, size_t ec) { (void)d; (void)p; (void)c; (void)o; (void)ol; (void)s; (void)e; (void)ec; return -1; }
TriPiDetector *tripi_detect_open(const char *w, const char *m, int H, char *e, size_t ec) { (void)w; (void)m; (void)H; (void)e; (void)ec; return NULL; }
void tripi_detect_close(TriPiDetector *det) { (void)det; }
int  tripi_detect_validate_text(const char *u, size_t l, char *e, size_t ec) { (void)u; (void)l; (void)e; (void)ec; return -1; }
int  tripi_detect_score_text(struct TriPiEngine *eng, const TriPiDetector *d, const char *t, size_t l, const char *p, TriPiDetectResult *o, char *e, size_t ec) { (void)eng; (void)d; (void)t; (void)l; (void)p; (void)o; (void)e; (void)ec; return -1; }
void tripi_detect_format_json(TriPiJsonBuf *jb, const TriPiDetectResult *res, bool inc) { (void)jb; (void)res; (void)inc; }
TriPiMmContext *tripi_mm_open(const char *p, const char *l, const char *s, int v, const char *vd, int nt, float gf, int gm, int vs, char *e, size_t ec) { (void)p; (void)l; (void)s; (void)v; (void)vd; (void)nt; (void)gf; (void)gm; (void)vs; (void)e; (void)ec; return NULL; }
void tripi_mm_close(TriPiMmContext *mm) { (void)mm; }
void tripi_mm_info(const TriPiMmContext *mm, TriPiMmInfo *out) { (void)mm; if (out) memset(out, 0, sizeof(*out)); }
bool tripi_mm_messages_have_media(const TriPiJson *jmsgs) { (void)jmsgs; return false; }
int  tripi_mm_prepare_messages(TriPiMmContext *mm, const TriPiJson *jm, int H, TriPiMmPrepared *o, char *e, size_t ec) { (void)mm; (void)jm; (void)H; (void)o; (void)e; (void)ec; return -1; }
void tripi_mm_prepared_free(TriPiMmPrepared *prep) { (void)prep; }
int  tripi_mm_splice_prompt(const char *a, const TriPiGguf *g, const TriPiTokenizer *t, const char *rp, size_t rl, const TriPiMmPrepared *p, int H, int tm, int32_t **oi, float **oe, int32_t *on, char *e, size_t ec) { (void)a; (void)g; (void)t; (void)rp; (void)rl; (void)p; (void)H; (void)tm; (void)oi; (void)oe; (void)on; (void)e; (void)ec; return -1; }
int  tripi_lora_parse_cli_arg(const char *arg, char *out_path, size_t out_cap, float *out_scale, bool *has_scale) {
    if (!arg || !arg[0] || !out_path || out_cap < 2u) return -1;
    snprintf(out_path, out_cap, "%s", arg);
    if (out_scale) *out_scale = 1.0f;
    if (has_scale) *has_scale = false;
    return 0;
}

/* ============================================================================
 * 2. Real Tiny Qwen3.5 BPE GGUF Builder (Supports Chat + FIM /infill!)
 * ============================================================================ */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} GgufBuf;

static int gb_reserve(GgufBuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return 0;
    size_t nc = b->cap ? b->cap * 2u : 4096u;
    while (nc < b->len + extra) nc *= 2u;
    uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
    if (!nb) return -1;
    b->buf = nb;
    b->cap = nc;
    return 0;
}
static int gb_bytes(GgufBuf *b, const void *p, size_t n) {
    if (gb_reserve(b, n) != 0) return -1;
    memcpy(b->buf + b->len, p, n);
    b->len += n;
    return 0;
}
static int gb_u32(GgufBuf *b, uint32_t v) { return gb_bytes(b, &v, 4u); }
static int gb_u64(GgufBuf *b, uint64_t v) { return gb_bytes(b, &v, 8u); }
static int gb_bool(GgufBuf *b, bool v) { uint8_t u = v ? 1u : 0u; return gb_bytes(b, &u, 1u); }
static int gb_str(GgufBuf *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    return (gb_u64(b, n) == 0 && gb_bytes(b, s, (size_t)n) == 0) ? 0 : -1;
}
static int gb_kv_str(GgufBuf *b, const char *k, const char *v) {
    return (gb_str(b, k) == 0 && gb_u32(b, 8u) == 0 && gb_str(b, v) == 0) ? 0 : -1;
}
static int gb_kv_u32(GgufBuf *b, const char *k, uint32_t v) {
    return (gb_str(b, k) == 0 && gb_u32(b, 4u) == 0 && gb_u32(b, v) == 0) ? 0 : -1;
}
static int gb_kv_bool(GgufBuf *b, const char *k, bool v) {
    return (gb_str(b, k) == 0 && gb_u32(b, 7u) == 0 && gb_bool(b, v) == 0) ? 0 : -1;
}
static int gb_kv_str_arr(GgufBuf *b, const char *k, const char *const *vals, size_t n) {
    if (gb_str(b, k) != 0 || gb_u32(b, 9u) != 0 || gb_u32(b, 8u) != 0 || gb_u64(b, (uint64_t)n) != 0) return -1;
    for (size_t i = 0u; i < n; i++) {
        if (gb_str(b, vals[i]) != 0) return -1;
    }
    return 0;
}
static int gb_kv_i32_arr(GgufBuf *b, const char *k, const int32_t *vals, size_t n) {
    if (gb_str(b, k) != 0 || gb_u32(b, 9u) != 0 || gb_u32(b, 5u) != 0 || gb_u64(b, (uint64_t)n) != 0) return -1;
    for (size_t i = 0u; i < n; i++) {
        if (gb_bytes(b, &vals[i], 4u) != 0) return -1;
    }
    return 0;
}

static int write_synthetic_qwen_gguf(const char *path) {
    char b2u[256][5];
    uint8_t direct[256] = {0};
    for (int i = '!'; i <= '~'; i++) direct[i] = 1;
    for (int i = 0xA1; i <= 0xAC; i++) direct[i] = 1;
    for (int i = 0xAE; i <= 0xFF; i++) direct[i] = 1;
    uint32_t next_cp = 256;
    for (int i = 0; i < 256; i++) {
        uint32_t cp = direct[i] ? (uint32_t)i : next_cp++;
        if (cp < 0x80u) {
            b2u[i][0] = (char)cp;
            b2u[i][1] = '\0';
        } else {
            b2u[i][0] = (char)(0xC0u | (cp >> 6));
            b2u[i][1] = (char)(0x80u | (cp & 0x3Fu));
            b2u[i][2] = '\0';
        }
    }

    const char *specials[] = {
        "<|im_start|>",      /* 256 */
        "<|im_end|>",        /* 257 */
        "<|endoftext|>",     /* 258 */
        "<|begin_of_text|>", /* 259 */
        "<|end_of_text|>",   /* 260 */
        "<|fim_prefix|>",    /* 261 */
        "<|fim_suffix|>",    /* 262 */
        "<|fim_middle|>",    /* 263 */
        "<|file_sep|>",      /* 264 */
        "<|fim_pad|>",       /* 265 */
    };
    const size_t n_spec = sizeof(specials) / sizeof(specials[0]);
    const char *vocab[SYN_VOCAB];
    int32_t ttypes[SYN_VOCAB];
    for (size_t i = 0u; i < 256u; i++) { vocab[i] = b2u[i]; ttypes[i] = 1; }
    for (size_t i = 0u; i < n_spec; i++) { vocab[256u + i] = specials[i]; ttypes[256u + i] = 3; }

    const char *merges[] = { "h e", "l l" };

    GgufBuf gb = { NULL, 0u, 0u };
    int rc = 0;
    rc |= gb_bytes(&gb, "GGUF", 4u);
    rc |= gb_u32(&gb, 3u);
    rc |= gb_u64(&gb, 0ULL);
    rc |= gb_u64(&gb, 9ULL);
    rc |= gb_kv_str(&gb, "general.architecture", "qwen35moe");
    rc |= gb_kv_str(&gb, "tokenizer.ggml.model", "gpt2");
    rc |= gb_kv_bool(&gb, "tokenizer.ggml.add_bos_token", false);
    rc |= gb_kv_u32(&gb, "tokenizer.ggml.bos_token_id", 259u);
    rc |= gb_kv_u32(&gb, "tokenizer.ggml.eos_token_id", SYN_EOS_ID);
    rc |= gb_kv_u32(&gb, "tokenizer.ggml.eot_token_id", 257u);
    rc |= gb_kv_str_arr(&gb, "tokenizer.ggml.tokens", vocab, SYN_VOCAB);
    rc |= gb_kv_i32_arr(&gb, "tokenizer.ggml.token_type", ttypes, SYN_VOCAB);
    rc |= gb_kv_str_arr(&gb, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));
    if (rc != 0) {
        free(gb.buf);
        return -1;
    }

    FILE *f = fopen(path, "wb");
    if (!f) {
        free(gb.buf);
        return -1;
    }
    bool ok = (fwrite(gb.buf, 1u, gb.len, f) == gb.len);
    fclose(f);
    free(gb.buf);
    return ok ? 0 : -1;
}

/* ============================================================================
 * 3. Injectable TriPiServerBackendFactory (Synthetic Engine + Real Qwen Tok)
 * ============================================================================ */

typedef struct {
    char        gguf_path[512];
    _Atomic int load_calls;
    _Atomic int destroy_calls;
} E2eFactoryCtx;

static int e2e_load_backend(const TriPiCatalogModelSpec *spec,
                            void *dev_handle,
                            TriPiModelRuntime *rt,
                            uint64_t *out_actual_bytes,
                            char *err_buf, size_t err_cap,
                            void *user) {
    (void)dev_handle;
    E2eFactoryCtx *fc = (E2eFactoryCtx *)user;
    atomic_fetch_add(&fc->load_calls, 1);

    TriPiGguf *gguf = tripi_gguf_open(fc->gguf_path);
    if (!gguf) {
        snprintf(err_buf, err_cap, "failed to open synthetic GGUF %s", fc->gguf_path);
        return -1;
    }
    TriPiTokenizer *tok = tripi_tok_from_gguf(gguf);
    if (!tok) {
        tripi_gguf_close(gguf);
        snprintf(err_buf, err_cap, "failed to create tokenizer from synthetic GGUF");
        return -1;
    }

    TriPiEngine *eng = (TriPiEngine *)calloc(1u, sizeof(TriPiEngine));
    SynBackend  *sb  = (SynBackend *)calloc(1u, sizeof(SynBackend));
    if (!eng || !sb) {
        free(eng);
        free(sb);
        tripi_tok_free(tok);
        tripi_gguf_close(gguf);
        snprintf(err_buf, err_cap, "OOM allocating synthetic engine");
        return -1;
    }

    /* Pre-encode deterministic reply "hello-tripi" using the real tokenizer */
    int32_t *enc_ids = NULL;
    int32_t n_enc = tripi_tok_encode(tok, k_expected_reply, strlen(k_expected_reply),
                                     0, false, &enc_ids);
    if (n_enc <= 0 || n_enc >= SYN_MAX_REPLY || !enc_ids) {
        free(enc_ids);
        free(eng);
        free(sb);
        tripi_tok_free(tok);
        tripi_gguf_close(gguf);
        snprintf(err_buf, err_cap, "failed to encode synthetic reply");
        return -1;
    }
    for (int32_t i = 0; i < n_enc; i++) sb->reply_ids[i] = enc_ids[i];
    sb->reply_len = n_enc;
    free(enc_ids);
    atomic_store(&sb->destroyed, false);

    eng->gguf       = gguf;
    eng->tok        = tok;
    eng->ops_ctx    = sb;
    eng->h_buf      = (float *)calloc(SYN_H, sizeof(float));
    eng->logits_buf = (float *)calloc(SYN_VOCAB, sizeof(float));
    pthread_mutex_init(&eng->spec_prior_mu, NULL);
    snprintf(eng->info.arch, sizeof(eng->info.arch), "qwen35moe");
    snprintf(eng->info.default_template, sizeof(eng->info.default_template), "qwen35");
    tripi_sha256_bytes_hex(spec->id, strlen(spec->id), eng->info.model_fp);
    tripi_sha256_bytes_hex("e2e-qwen-tok", 12u, eng->info.tok_fp);
    eng->info.family                   = TRIPI_FAMILY_DENSE;
    eng->info.vocab                    = tripi_tok_vocab_size(tok);
    eng->info.H                        = SYN_H;
    eng->info.nl                       = 4;
    eng->info.NH                       = 4;
    eng->info.NKV                      = 2;
    eng->info.tmax                     = spec->tmax > 0 ? spec->tmax : 4096;
    eng->info.effective_context_window = eng->info.tmax;
    eng->info.kv_bytes                 = 1024u * 1024u;
    eng->info.can_batch                = false;

    rt->eng       = eng;
    rt->owned_tok = tok;
    rt->tok       = tok;
    rt->info      = eng->info;
    if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
    return 0;
}

static void e2e_destroy_aux(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    (void)spec; (void)rt; (void)user;
}

static void e2e_destroy_engine(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    (void)spec;
    E2eFactoryCtx *fc = (E2eFactoryCtx *)user;
    atomic_fetch_add(&fc->destroy_calls, 1);
    if (!rt) return;
    if (rt->eng) {
        SynBackend *sb = (SynBackend *)rt->eng->ops_ctx;
        if (sb) {
            CHECK(atomic_load(&sb->active_calls) == 0,
                  "engine destroyed with active_calls=%d", atomic_load(&sb->active_calls));
            atomic_store(&sb->destroyed, true);
            free(sb);
        }
        if (rt->eng->gguf) {
            tripi_gguf_close(rt->eng->gguf);
            rt->eng->gguf = NULL;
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
    }
    if (rt->owned_tok) {
        tripi_tok_free(rt->owned_tok);
        rt->owned_tok = NULL;
        rt->tok       = NULL;
    }
}

/* ============================================================================
 * 4. Real Loopback HTTP/1.1 + HTTPS Client (Plaintext & Runtime-Loaded TLS)
 * ============================================================================ */

typedef struct {
    int    status;
    char  *headers;
    size_t headers_len;
    char  *body;
    size_t body_len;
    char   alpn[32];
} HttpResp;

static void http_resp_free(HttpResp *r) {
    if (!r) return;
    free(r->headers);
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static bool append_bytes(char **buf, size_t *len, size_t *cap, const char *data, size_t n) {
    if (*len + n + 1u > *cap) {
        size_t nc = *cap ? *cap * 2u : 4096u;
        while (nc < *len + n + 1u) nc *= 2u;
        char *nb = (char *)realloc(*buf, nc);
        if (!nb) return false;
        *buf = nb;
        *cap = nc;
    }
    if (n > 0u) memcpy(*buf + *len, data, n);
    *len += n;
    (*buf)[*len] = '\0';
    return true;
}

static bool header_contains_ci(const char *headers, const char *needle) {
    if (!headers || !needle || !needle[0]) return false;
    size_t hlen = strlen(headers);
    size_t nlen = strlen(needle);
    if (nlen > hlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; i++) {
        size_t k = 0u;
        for (; k < nlen; k++) {
            if (tolower((unsigned char)headers[i + k]) != tolower((unsigned char)needle[k])) break;
        }
        if (k == nlen) return true;
    }
    return false;
}

/* Decode HTTP/1.1 chunked transfer-encoding body in-place into newly allocated buffer. */
static int decode_chunked_body(const char *raw, size_t raw_len, char **out_body, size_t *out_len) {
    char *dst = NULL;
    size_t dlen = 0u, dcap = 0u;
    size_t pos = 0u;
    while (pos < raw_len) {
        const char *crlf = (const char *)memmem(raw + pos, raw_len - pos, "\r\n", 2u);
        if (!crlf) { free(dst); return -1; }
        size_t line_len = (size_t)(crlf - (raw + pos));
        char lbuf[64];
        if (line_len == 0u || line_len >= sizeof(lbuf)) { free(dst); return -1; }
        memcpy(lbuf, raw + pos, line_len);
        lbuf[line_len] = '\0';
        char *semi = strchr(lbuf, ';');
        if (semi) *semi = '\0';
        char *ep = NULL;
        unsigned long chunk_sz = strtoul(lbuf, &ep, 16);
        if (!ep || ep == lbuf) { free(dst); return -1; }
        pos = (size_t)(crlf - raw) + 2u;
        if (chunk_sz == 0ul) {
            if (!dst) { dst = strdup(""); dlen = 0u; }
            *out_body = dst;
            *out_len  = dlen;
            return 0;
        }
        if (pos + chunk_sz + 2u > raw_len) { free(dst); return -1; }
        if (!append_bytes(&dst, &dlen, &dcap, raw + pos, (size_t)chunk_sz)) { free(dst); return -1; }
        pos += (size_t)chunk_sz;
        if (raw[pos] != '\r' || raw[pos + 1u] != '\n') { free(dst); return -1; }
        pos += 2u;
    }
    free(dst);
    return -1;
}

static int e2e_http_request(uint16_t port,
                            bool use_tls,
                            const char *tls_ca_path,
                            const char *method,
                            const char *path,
                            const char *extra_headers,
                            const char *body,
                            HttpResp *out) {
    memset(out, 0, sizeof(*out));

    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = htons(port);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }

    TriPiTransport tp;
    memset(&tp, 0, sizeof(tp));
    volatile sig_atomic_t shut = 0;
    if (use_tls) {
        TriPiTlsClientConfig ccfg;
        tripi_tls_client_config_default(&ccfg);
        ccfg.ca_path              = tls_ca_path;
        ccfg.server_name          = "localhost";
        ccfg.verify_peer          = (tls_ca_path != NULL);
        ccfg.min_version          = TRIPI_TLS_VER_1_2;
        ccfg.handshake_timeout_ms = 5000u;
        ccfg.alpn_http11          = true;

        TriPiTlsConn *tconn = NULL;
        char terr[256] = {0};
        if (tripi_tls_client_connect(&ccfg, fd, true, &shut, -1, &tconn,
                                     terr, sizeof(terr)) != TRIPI_TLS_OK || !tconn) {
            fprintf(stderr, "TLS client connect failed: %s\n", terr);
            return -1;
        }
        tripi_tls_conn_alpn(tconn, out->alpn, sizeof(out->alpn));
        if (tripi_transport_init_tls(&tp, tconn, true) != 0) {
            tripi_tls_conn_destroy(tconn);
            return -1;
        }
    } else {
        if (tripi_transport_init_plain(&tp, fd, true, &shut, -1) != 0) {
            close(fd);
            return -1;
        }
    }

    size_t blen = body ? strlen(body) : 0u;
    char *req = NULL;
    size_t rlen = 0u, rcap = 0u;
    char hdr[1024];
    int hn = snprintf(hdr, sizeof(hdr),
                      "%s %s HTTP/1.1\r\n"
                      "Host: 127.0.0.1:%u\r\n"
                      "Connection: close\r\n"
                      "%s"
                      "%s"
                      "Content-Length: %zu\r\n\r\n",
                      method, path, (unsigned)port,
                      (blen > 0u) ? "Content-Type: application/json\r\n" : "",
                      (extra_headers && extra_headers[0]) ? extra_headers : "",
                      blen);
    if (hn <= 0 || (size_t)hn >= sizeof(hdr) ||
        !append_bytes(&req, &rlen, &rcap, hdr, (size_t)hn) ||
        (blen > 0u && !append_bytes(&req, &rlen, &rcap, body, blen))) {
        free(req);
        tripi_transport_destroy(&tp);
        return -1;
    }

    TriPiTransportIoStatus iost = TRIPI_TP_IO_OK;
    if (tripi_transport_write_all(&tp, req, rlen, 5000, &iost) != 0) {
        free(req);
        tripi_transport_destroy(&tp);
        return -1;
    }
    free(req);

    char *raw = NULL;
    size_t raw_len = 0u, raw_cap = 0u;
    char tmp[8192];
    for (;;) {
        iost = TRIPI_TP_IO_OK;
        ssize_t nr = tripi_transport_read(&tp, tmp, sizeof(tmp), 5000, &iost);
        if (nr > 0) {
            if (!append_bytes(&raw, &raw_len, &raw_cap, tmp, (size_t)nr)) {
                free(raw);
                tripi_transport_destroy(&tp);
                return -1;
            }
        } else if (iost == TRIPI_TP_IO_EOF || iost == TRIPI_TP_IO_SHUTDOWN) {
            break;
        } else if (iost == TRIPI_TP_IO_WOULD_BLOCK) {
            continue;
        } else {
            break;
        }
    }

    (void)tripi_transport_shutdown(&tp, 500);
    tripi_transport_destroy(&tp);

    if (!raw || raw_len == 0u) {
        free(raw);
        return -1;
    }

    const char *sep = (const char *)memmem(raw, raw_len, "\r\n\r\n", 4u);
    if (!sep) {
        free(raw);
        return -1;
    }

    size_t hlen = (size_t)(sep - raw);
    out->headers = (char *)malloc(hlen + 1u);
    if (!out->headers) { free(raw); return -1; }
    memcpy(out->headers, raw, hlen);
    out->headers[hlen] = '\0';
    out->headers_len = hlen;

    int status = 0;
    if (sscanf(out->headers, "HTTP/%*d.%*d %d", &status) != 1) {
        free(raw);
        http_resp_free(out);
        return -1;
    }
    out->status = status;

    const char *bstart = sep + 4u;
    size_t rem = raw_len - (size_t)(bstart - raw);
    if (header_contains_ci(out->headers, "transfer-encoding: chunked")) {
        if (decode_chunked_body(bstart, rem, &out->body, &out->body_len) != 0) {
            free(raw);
            http_resp_free(out);
            return -1;
        }
    } else {
        out->body = (char *)malloc(rem + 1u);
        if (!out->body) { free(raw); http_resp_free(out); return -1; }
        if (rem > 0u) memcpy(out->body, bstart, rem);
        out->body[rem] = '\0';
        out->body_len = rem;
    }
    free(raw);
    return 0;
}

/* ============================================================================
 * 5. Stream Verification Helpers (SSE & Ollama NDJSON)
 * ============================================================================ */

static void verify_openai_sse_stream(const HttpResp *resp, const char *label) {
    CHECK(resp->status == 200, "%s: status=%d (body=%s)", label, resp->status, resp->body ? resp->body : "");
    CHECK(header_contains_ci(resp->headers, "text/event-stream"), "%s: text/event-stream header", label);
    CHECK(resp->body && strstr(resp->body, "data: [DONE]") != NULL, "%s: has data: [DONE]", label);

    char assembled[256] = {0};
    size_t alen = 0u;
    int n_data_events = 0;
    const char *p = resp->body ? resp->body : "";
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t llen = nl ? (size_t)(nl - p) : strlen(p);
        while (llen > 0u && p[llen - 1u] == '\r') llen--;
        if (llen > 6u && strncmp(p, "data: ", 6u) == 0) {
            const char *payload = p + 6u;
            size_t plen = llen - 6u;
            if (!(plen == 6u && strncmp(payload, "[DONE]", 6u) == 0)) {
                TriPiJson *chunk = tripi_json_parse(payload, plen);
                CHECK(chunk != NULL && chunk->type == TRIPI_JSON_OBJECT, "%s: valid SSE JSON chunk", label);
                if (chunk) {
                    n_data_events++;
                    const TriPiJson *choices = tripi_json_get(chunk, "choices");
                    if (choices && choices->type == TRIPI_JSON_ARRAY && choices->v.arr.len > 0u) {
                        const TriPiJson *delta = tripi_json_get(choices->v.arr.items[0], "delta");
                        const char *ct = delta ? tripi_json_get_str(delta, "content", NULL) : NULL;
                        if (ct && ct[0] && alen + strlen(ct) + 1u < sizeof(assembled)) {
                            size_t cl = strlen(ct);
                            memcpy(assembled + alen, ct, cl);
                            alen += cl;
                            assembled[alen] = '\0';
                        }
                    }
                    tripi_json_free(chunk);
                }
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
    CHECK(n_data_events >= 1, "%s: emitted >=1 SSE chunks (got %d)", label, n_data_events);
    CHECK(strcmp(assembled, k_expected_reply) == 0,
          "%s: SSE assembled '%s' == '%s'", label, assembled, k_expected_reply);
}

static void verify_ollama_ndjson_stream(const HttpResp *resp, bool is_chat, const char *label) {
    CHECK(resp->status == 200, "%s: status=%d (body=%s)", label, resp->status, resp->body ? resp->body : "");
    char assembled[256] = {0};
    size_t alen = 0u;
    bool saw_done = false;
    int n_lines = 0;

    const char *p = resp->body ? resp->body : "";
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t llen = nl ? (size_t)(nl - p) : strlen(p);
        while (llen > 0u && p[llen - 1u] == '\r') llen--;
        if (llen > 0u) {
            TriPiJson *obj = tripi_json_parse(p, llen);
            CHECK(obj != NULL && obj->type == TRIPI_JSON_OBJECT, "%s: valid NDJSON line", label);
            if (obj) {
                n_lines++;
                if (tripi_json_get_bool(obj, "done", false)) saw_done = true;
                const char *piece = NULL;
                if (is_chat) {
                    const TriPiJson *msg = tripi_json_get(obj, "message");
                    if (msg) piece = tripi_json_get_str(msg, "content", NULL);
                } else {
                    piece = tripi_json_get_str(obj, "response", NULL);
                }
                if (piece && piece[0] && alen + strlen(piece) + 1u < sizeof(assembled)) {
                    size_t pl = strlen(piece);
                    memcpy(assembled + alen, piece, pl);
                    alen += pl;
                    assembled[alen] = '\0';
                }
                tripi_json_free(obj);
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
    CHECK(n_lines >= 2 && saw_done, "%s: >=2 NDJSON lines and done=true (lines=%d done=%d)", label, n_lines, saw_done);
    CHECK(strcmp(assembled, k_expected_reply) == 0,
          "%s: NDJSON assembled '%s' == '%s'", label, assembled, k_expected_reply);
}

/* ============================================================================
 * 6. Concurrent Multi-Client Loopback Stress (TSan Coverage)
 * ============================================================================ */

typedef struct {
    uint16_t port;
    int      tid;
} StressArg;

static void *stress_worker_fn(void *arg) {
    StressArg *a = (StressArg *)arg;
    for (int iter = 0; iter < 3; iter++) {
        HttpResp r;
        int rc = 0;
        switch ((a->tid + iter) % 5) {
            case 0:
                rc = e2e_http_request(a->port, false, NULL, "GET", "/health", NULL, NULL, &r);
                CHECK(rc == 0 && r.status == 200 && r.body && strstr(r.body, "\"status\":\"ok\"") != NULL,
                      "stress t%d iter%d /health", a->tid, iter);
                break;
            case 1:
                rc = e2e_http_request(a->port, false, NULL, "POST", "/v1/chat/completions", NULL,
                                      "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":32}",
                                      &r);
                CHECK(rc == 0 && r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
                      "stress t%d iter%d /v1/chat/completions", a->tid, iter);
                break;
            case 2:
                rc = e2e_http_request(a->port, false, NULL, "POST", "/v1/completions", NULL,
                                      "{\"model\":\"e2e-qwen\",\"prompt\":\"ping\",\"max_tokens\":32}",
                                      &r);
                CHECK(rc == 0 && r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
                      "stress t%d iter%d /v1/completions", a->tid, iter);
                break;
            case 3:
                rc = e2e_http_request(a->port, false, NULL, "POST", "/api/generate", NULL,
                                      "{\"model\":\"e2e-qwen\",\"prompt\":\"ping\",\"stream\":false}",
                                      &r);
                CHECK(rc == 0 && r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
                      "stress t%d iter%d /api/generate", a->tid, iter);
                break;
            default:
                rc = e2e_http_request(a->port, false, NULL, "POST", "/tokenize", NULL,
                                      "{\"content\":\"hello world\"}",
                                      &r);
                CHECK(rc == 0 && r.status == 200 && r.body && strstr(r.body, "\"tokens\"") != NULL,
                      "stress t%d iter%d /tokenize", a->tid, iter);
                break;
        }
        http_resp_free(&r);
    }
    return NULL;
}

/* ============================================================================
 * 7. Suite A: Real Plaintext Loopback HTTP End-to-End Suite
 * ============================================================================ */

static int build_e2e_catalog(const char *gguf_path, TriPiModelCatalog *out_cat, char *err, size_t err_cap) {
    char cat_json[2048];
    int n = snprintf(cat_json, sizeof(cat_json),
                     "{"
                     "  \"ram_budget_bytes\": 1073741824,"
                     "  \"models\": ["
                     "    {"
                     "      \"id\": \"e2e-qwen\","
                     "      \"aliases\": [\"e2e-alias\"],"
                     "      \"model_path\": \"%s\","
                     "      \"role\": \"chat\","
                     "      \"device_policy\": \"cpu\","
                     "      \"resident_bytes\": 67108864,"
                     "      \"preload\": true,"
                     "      \"tmax\": 4096,"
                     "      \"default_max_tokens\": 32"
                     "    }"
                     "  ]"
                     "}", gguf_path);
    if (n <= 0 || (size_t)n >= sizeof(cat_json)) return -1;
    tripi_model_catalog_init(out_cat);
    return tripi_model_catalog_parse_json(cat_json, (size_t)n, out_cat, err, err_cap);
}

static void run_plaintext_e2e_suite(const char *gguf_path) {
    printf("=== Suite A: Real Loopback Plaintext HTTP E2E ===\n");
    TriPiModelCatalog cat;
    char err[256] = {0};
    REQUIRE(build_e2e_catalog(gguf_path, &cat, err, sizeof(err)) == 0,
            "build_e2e_catalog failed: %s", err);

    E2eFactoryCtx fctx;
    memset(&fctx, 0, sizeof(fctx));
    snprintf(fctx.gguf_path, sizeof(fctx.gguf_path), "%s", gguf_path);

    TriPiServerBackendFactory bfac;
    memset(&bfac, 0, sizeof(bfac));
    bfac.load_backend   = e2e_load_backend;
    bfac.destroy_aux    = e2e_destroy_aux;
    bfac.destroy_engine = e2e_destroy_engine;
    bfac.user           = &fctx;

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog         = &cat;
    cfg.backend_factory = &bfac;
    cfg.ignore_env_auth = true;
    cfg.preload_models  = true;
    cfg.shutdown_grace_ms = 5000u;

    TriPiServerApp *app = NULL;
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0 && app != NULL,
            "tripi_server_app_init failed: %s", err);
    tripi_model_catalog_free(&cat);

    REQUIRE(tripi_server_app_register_routes(app) == 0, "tripi_server_app_register_routes failed");

    uint16_t port = 0u;
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0 && port > 0u,
            "tripi_server_app_start_loopback failed: %s", err);
    CHECK(tripi_server_app_port(app) == port, "app port accessor matches bound port");
    CHECK(!tripi_server_app_is_tls(app), "plaintext app reports is_tls=false");

    HttpResp r;

    /* 1. GET /health (auth=none preserves full capability auto-discovery fields) */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /health -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "status", ""), "ok") == 0, "/health status=ok");
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "model", ""), "e2e-qwen") == 0, "/health model=e2e-qwen");
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "arch", ""), "qwen35moe") == 0, "/health arch=qwen35moe");
        CHECK(j != NULL && tripi_json_get_i64(j, "effective_context_window", 0) == 4096, "/health effective_context_window=4096");
        CHECK(j != NULL && tripi_json_get(j, "supports_mongrel_kv_v2") != NULL &&
              tripi_json_get(j, "supports_literal_hints") != NULL &&
              tripi_json_get(j, "supports_cascade_hybrid_state") != NULL &&
              tripi_json_get(j, "supports_qwen4_hybrid_state") != NULL &&
              tripi_json_get(j, "supports_per_request_lora_scale") != NULL,
              "auth=none /health preserves all capability auto-discovery fields");
        CHECK(j != NULL && tripi_json_get_i64(j, "models_loaded", 0) == 1, "/health models_loaded=1");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 2. GET /ready */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/ready", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /ready -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && tripi_json_get_bool(j, "ready", false), "/ready ready=true");
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "state", ""), "ready") == 0, "/ready state=ready");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 3. GET /v1/models */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/v1/models", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /v1/models -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "object", ""), "list") == 0, "/v1/models object=list");
        CHECK(strstr(r.body, "\"id\":\"e2e-qwen\"") != NULL, "/v1/models contains e2e-qwen");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 4. GET /metrics */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/metrics", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /metrics -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && j->type == TRIPI_JSON_OBJECT, "/metrics valid JSON object");
        CHECK(strstr(r.body, "requests_total") != NULL, "/metrics contains requests_total");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 5. GET /metrics/prometheus */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/metrics/prometheus", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /metrics/prometheus -> 200");
    CHECK(r.body && strstr(r.body, "# HELP") != NULL && strstr(r.body, "tripi_") != NULL,
          "/metrics/prometheus emits Prometheus exposition");
    http_resp_free(&r);

    /* 6. GET /props */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/props", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /props -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "model_id", ""), "e2e-qwen") == 0, "/props model_id");
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "arch", ""), "qwen35moe") == 0, "/props arch");
        CHECK(j != NULL && tripi_json_get_i64(j, "total_slots", 0) >= 1, "/props total_slots >= 1");
        CHECK(j != NULL && tripi_json_get_i64(j, "n_ctx", 0) == 4096, "/props n_ctx=4096");
        CHECK(j != NULL && tripi_json_get(j, "default_generation_settings") != NULL,
              "/props has default_generation_settings");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 7. GET /slots */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/slots", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /slots -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && j->type == TRIPI_JSON_ARRAY && j->v.arr.len >= 1u, "/slots non-empty array");
        if (j && j->type == TRIPI_JSON_ARRAY && j->v.arr.len >= 1u) {
            CHECK(strcmp(tripi_json_get_str(j->v.arr.items[0], "model_id", ""), "e2e-qwen") == 0,
                  "/slots[0].model_id=e2e-qwen");
        }
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 8. POST /v1/chat/completions (non-streaming) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"max_tokens\":32,\"temperature\":0}",
                           &r) == 0 && r.status == 200,
          "POST /v1/chat/completions (non-stream) -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "object", ""), "chat.completion") == 0,
              "chat.completion object");
        const TriPiJson *ch = j ? tripi_json_get(j, "choices") : NULL;
        const TriPiJson *c0 = (ch && ch->type == TRIPI_JSON_ARRAY && ch->v.arr.len > 0u) ? ch->v.arr.items[0] : NULL;
        const TriPiJson *msg = c0 ? tripi_json_get(c0, "message") : NULL;
        CHECK(msg && strcmp(tripi_json_get_str(msg, "content", ""), k_expected_reply) == 0,
              "chat.completion content == '%s' (got '%s')",
              k_expected_reply, msg ? tripi_json_get_str(msg, "content", "") : "(null)");
        CHECK(c0 && strcmp(tripi_json_get_str(c0, "finish_reason", ""), "stop") == 0,
              "chat.completion finish_reason=stop");
        const TriPiJson *usg = j ? tripi_json_get(j, "usage") : NULL;
        CHECK(usg && tripi_json_get_i64(usg, "prompt_tokens", 0) > 0 &&
              tripi_json_get_i64(usg, "completion_tokens", 0) > 0,
              "chat.completion usage tokens > 0");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 9. POST /v1/chat/completions (SSE streaming) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"Stream hi\"}],\"max_tokens\":32,\"temperature\":0,\"stream\":true}",
                           &r) == 0,
          "POST /v1/chat/completions (SSE) transport");
    verify_openai_sse_stream(&r, "HTTP /v1/chat/completions SSE");
    http_resp_free(&r);

    /* 10. POST /v1/completions */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/completions", NULL,
                           "{\"model\":\"e2e-qwen\",\"prompt\":\"Hello\",\"max_tokens\":32,\"temperature\":0}",
                           &r) == 0 && r.status == 200,
          "POST /v1/completions -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "object", ""), "text_completion") == 0,
              "/v1/completions object=text_completion");
        const TriPiJson *ch = j ? tripi_json_get(j, "choices") : NULL;
        const TriPiJson *c0 = (ch && ch->type == TRIPI_JSON_ARRAY && ch->v.arr.len > 0u) ? ch->v.arr.items[0] : NULL;
        CHECK(c0 && strcmp(tripi_json_get_str(c0, "text", ""), k_expected_reply) == 0,
              "/v1/completions text == '%s'", k_expected_reply);
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 11. GET /api/version */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/api/version", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /api/version -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strlen(tripi_json_get_str(j, "version", "")) > 0u, "/api/version non-empty");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 12. GET /api/tags */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/api/tags", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /api/tags -> 200");
    CHECK(r.body && strstr(r.body, "\"models\"") != NULL && strstr(r.body, "e2e-qwen") != NULL,
          "/api/tags lists e2e-qwen");
    http_resp_free(&r);

    /* 13. GET /api/ps */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/api/ps", NULL, NULL, &r) == 0 && r.status == 200,
          "GET /api/ps -> 200");
    CHECK(r.body && strstr(r.body, "\"models\"") != NULL && strstr(r.body, "e2e-qwen") != NULL,
          "/api/ps lists loaded e2e-qwen");
    http_resp_free(&r);

    /* 14. POST /api/chat (non-streaming + NDJSON streaming) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/chat", NULL,
                           "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}",
                           &r) == 0 && r.status == 200,
          "POST /api/chat (non-stream) -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        const TriPiJson *msg = j ? tripi_json_get(j, "message") : NULL;
        CHECK(j != NULL && tripi_json_get_bool(j, "done", false), "/api/chat done=true");
        CHECK(msg && strcmp(tripi_json_get_str(msg, "content", ""), k_expected_reply) == 0,
              "/api/chat content == '%s'", k_expected_reply);
        tripi_json_free(j);
    }
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/chat", NULL,
                           "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}",
                           &r) == 0,
          "POST /api/chat (NDJSON) transport");
    verify_ollama_ndjson_stream(&r, true, "HTTP /api/chat NDJSON");
    http_resp_free(&r);

    /* 15. POST /api/generate (non-streaming + NDJSON streaming) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/generate", NULL,
                           "{\"model\":\"e2e-qwen\",\"prompt\":\"hi\",\"stream\":false}",
                           &r) == 0 && r.status == 200,
          "POST /api/generate (non-stream) -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && tripi_json_get_bool(j, "done", false), "/api/generate done=true");
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "response", ""), k_expected_reply) == 0,
              "/api/generate response == '%s'", k_expected_reply);
        tripi_json_free(j);
    }
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/generate", NULL,
                           "{\"model\":\"e2e-qwen\",\"prompt\":\"hi\",\"stream\":true}",
                           &r) == 0,
          "POST /api/generate (NDJSON) transport");
    verify_ollama_ndjson_stream(&r, false, "HTTP /api/generate NDJSON");
    http_resp_free(&r);

    /* 16. POST /v1/responses */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/responses", NULL,
                           "{\"model\":\"e2e-qwen\",\"input\":\"Say hi\",\"max_output_tokens\":32}",
                           &r) == 0 && r.status == 200,
          "POST /v1/responses -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "object", ""), "response") == 0,
              "/v1/responses object=response");
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "status", ""), "completed") == 0,
              "/v1/responses status=completed");
        CHECK(strstr(r.body, k_expected_reply) != NULL, "/v1/responses contains expected reply");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 17. POST /v1/messages (Anthropic Messages API) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/messages",
                           "anthropic-version: 2023-06-01\r\n",
                           "{\"model\":\"e2e-qwen\",\"max_tokens\":32,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}",
                           &r) == 0 && r.status == 200,
          "POST /v1/messages -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "type", ""), "message") == 0,
              "/v1/messages type=message");
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "role", ""), "assistant") == 0,
              "/v1/messages role=assistant");
        const TriPiJson *content = j ? tripi_json_get(j, "content") : NULL;
        const TriPiJson *b0 = (content && content->type == TRIPI_JSON_ARRAY && content->v.arr.len > 0u)
                            ? content->v.arr.items[0] : NULL;
        CHECK(b0 && strcmp(tripi_json_get_str(b0, "text", ""), k_expected_reply) == 0,
              "/v1/messages content[0].text == '%s'", k_expected_reply);
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 18. POST /v1beta/models/e2e-qwen:generateContent (Gemini v1beta REST) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1beta/models/e2e-qwen:generateContent", NULL,
                           "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"Say hi\"}]}],\"generationConfig\":{\"maxOutputTokens\":32}}",
                           &r) == 0 && r.status == 200,
          "POST /v1beta/models/e2e-qwen:generateContent -> 200 (got %d body=%s)",
          r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        const TriPiJson *cands = j ? tripi_json_get(j, "candidates") : NULL;
        const TriPiJson *c0 = (cands && cands->type == TRIPI_JSON_ARRAY && cands->v.arr.len > 0u)
                            ? cands->v.arr.items[0] : NULL;
        const TriPiJson *ct = c0 ? tripi_json_get(c0, "content") : NULL;
        const TriPiJson *parts = ct ? tripi_json_get(ct, "parts") : NULL;
        const TriPiJson *p0 = (parts && parts->type == TRIPI_JSON_ARRAY && parts->v.arr.len > 0u)
                            ? parts->v.arr.items[0] : NULL;
        CHECK(p0 && strcmp(tripi_json_get_str(p0, "text", ""), k_expected_reply) == 0,
              "Gemini generateContent text == '%s'", k_expected_reply);
        const TriPiJson *um = j ? tripi_json_get(j, "usageMetadata") : NULL;
        CHECK(um && tripi_json_get_i64(um, "promptTokenCount", 0) > 0,
              "Gemini usageMetadata.promptTokenCount > 0");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 19 & 20. POST /tokenize -> POST /detokenize exact round-trip */
    char detok_body[1024] = {0};
    CHECK(e2e_http_request(port, false, NULL, "POST", "/tokenize", NULL,
                           "{\"content\":\"hello world\",\"add_special\":false}",
                           &r) == 0 && r.status == 200,
          "POST /tokenize -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        const TriPiJson *toks = j ? tripi_json_get(j, "tokens") : NULL;
        CHECK(toks && toks->type == TRIPI_JSON_ARRAY && toks->v.arr.len >= 2u,
              "/tokenize returned >=2 tokens");
        if (toks && toks->type == TRIPI_JSON_ARRAY && toks->v.arr.len > 0u) {
            TriPiJsonBuf db;
            tripi_jb_init(&db, 256u);
            tripi_jb_puts(&db, "{\"tokens\":[");
            for (size_t i = 0u; i < toks->v.arr.len; i++) {
                if (i > 0u) tripi_jb_putc(&db, ',');
                tripi_jb_printf(&db, "%lld", (long long)toks->v.arr.items[i]->v.num);
            }
            tripi_jb_puts(&db, "]}");
            snprintf(detok_body, sizeof(detok_body), "%s", db.buf ? db.buf : "");
            tripi_jb_free(&db);
        }
        tripi_json_free(j);
    }
    http_resp_free(&r);

    CHECK(detok_body[0] != '\0' &&
          e2e_http_request(port, false, NULL, "POST", "/detokenize", NULL, detok_body, &r) == 0 &&
          r.status == 200,
          "POST /detokenize -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "content", ""), "hello world") == 0,
              "/detokenize round-trip == 'hello world'");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 21. POST /infill (Qwen3.5 FIM) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/infill", NULL,
                           "{\"input_prefix\":\"int x = \",\"input_suffix\":\";\\n\",\"n_predict\":32}",
                           &r) == 0 && r.status == 200,
          "POST /infill -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "content", ""), k_expected_reply) == 0,
              "/infill content == '%s'", k_expected_reply);
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 22. Concurrent multi-client loopback stress (4 threads) */
    pthread_t thrs[4];
    StressArg sargs[4];
    for (int t = 0; t < 4; t++) {
        sargs[t].port = port;
        sargs[t].tid  = t;
        REQUIRE(pthread_create(&thrs[t], NULL, stress_worker_fn, &sargs[t]) == 0, "spawn stress thread");
    }
    for (int t = 0; t < 4; t++) {
        (void)pthread_join(thrs[t], NULL);
    }

    /* 23. Clean graceful shutdown */
    int shut_rc = tripi_server_app_shutdown(app);
    CHECK(shut_rc == 0, "plaintext tripi_server_app_shutdown returned clean drain (rc=%d)", shut_rc);
    CHECK(atomic_load(&fctx.load_calls) == 1 && atomic_load(&fctx.destroy_calls) == 1,
          "backend load/destroy balanced (load=%d destroy=%d)",
          atomic_load(&fctx.load_calls), atomic_load(&fctx.destroy_calls));
    printf("  [PASS] Suite A plaintext loopback HTTP E2E + graceful shutdown\n");
}

/* ============================================================================
 * 8. Suite B: Real Loopback OpenSSL TLS (HTTPS) End-to-End Suite
 * ============================================================================ */

static bool generate_ephemeral_tls_cert(const char *dir, char cert_path[512], char key_path[512]) {
    int rc = system("command -v openssl >/dev/null 2>&1");
    if (rc < 0 || !WIFEXITED(rc) || WEXITSTATUS(rc) != 0) return false;
    snprintf(cert_path, 512u, "%s/e2e.crt", dir);
    snprintf(key_path,  512u, "%s/e2e.key", dir);
    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
             "openssl req -x509 -newkey rsa:2048 -nodes -keyout '%s' -out '%s' "
             "-days 2 -subj '/CN=localhost' "
             "-addext 'subjectAltName=DNS:localhost,IP:127.0.0.1' >/dev/null 2>&1",
             key_path, cert_path);
    rc = system(cmd);
    return (rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0);
}

static void run_tls_e2e_suite(const char *workdir, const char *gguf_path) {
    printf("=== Suite B: Real Loopback OpenSSL TLS (HTTPS) E2E ===\n");
    TriPiTlsRuntimeInfo tinfo;
    memset(&tinfo, 0, sizeof(tinfo));
    if (!tripi_tls_probe_runtime(&tinfo) || !tinfo.available) {
        printf("  [SKIP] libssl not available on host; skipping TLS loopback pass\n");
        return;
    }

    char cert_path[512] = {0}, key_path[512] = {0};
    if (!generate_ephemeral_tls_cert(workdir, cert_path, key_path)) {
        printf("  [SKIP] openssl CLI unavailable to generate ephemeral test cert; skipping TLS loopback pass\n");
        return;
    }

    TriPiModelCatalog cat;
    char err[256] = {0};
    REQUIRE(build_e2e_catalog(gguf_path, &cat, err, sizeof(err)) == 0,
            "TLS build_e2e_catalog failed: %s", err);

    E2eFactoryCtx fctx;
    memset(&fctx, 0, sizeof(fctx));
    snprintf(fctx.gguf_path, sizeof(fctx.gguf_path), "%s", gguf_path);

    TriPiServerBackendFactory bfac;
    memset(&bfac, 0, sizeof(bfac));
    bfac.load_backend   = e2e_load_backend;
    bfac.destroy_aux    = e2e_destroy_aux;
    bfac.destroy_engine = e2e_destroy_engine;
    bfac.user           = &fctx;

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog                      = &cat;
    cfg.backend_factory              = &bfac;
    cfg.ignore_env_auth              = true;
    cfg.preload_models               = true;
    cfg.shutdown_grace_ms            = 5000u;
    cfg.tls_cfg.cert_path            = cert_path;
    cfg.tls_cfg.key_path             = key_path;
    cfg.tls_cfg.min_version          = TRIPI_TLS_VER_1_2;
    cfg.tls_cfg.handshake_timeout_ms = 5000u;

    TriPiServerApp *app = NULL;
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0 && app != NULL,
            "TLS tripi_server_app_init failed: %s", err);
    tripi_model_catalog_free(&cat);
    CHECK(tripi_server_app_is_tls(app), "TLS app reports is_tls=true");

    uint16_t port = 0u;
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0 && port > 0u,
            "TLS tripi_server_app_start_loopback failed: %s", err);

    HttpResp r;

    /* 1. HTTPS GET /health */
    CHECK(e2e_http_request(port, true, cert_path, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
          "HTTPS GET /health -> 200");
    CHECK(strcmp(r.alpn, "http/1.1") == 0, "HTTPS ALPN negotiated http/1.1 (got '%s')", r.alpn);
    CHECK(r.body && strstr(r.body, "\"status\":\"ok\"") != NULL, "HTTPS /health status=ok");
    http_resp_free(&r);

    /* 2. HTTPS GET /ready */
    CHECK(e2e_http_request(port, true, cert_path, "GET", "/ready", NULL, NULL, &r) == 0 && r.status == 200,
          "HTTPS GET /ready -> 200");
    CHECK(r.body && strstr(r.body, "\"ready\":true") != NULL, "HTTPS /ready ready=true");
    http_resp_free(&r);

    /* 3. HTTPS POST /v1/chat/completions (non-streaming) */
    CHECK(e2e_http_request(port, true, cert_path, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi over tls\"}],\"max_tokens\":32}",
                           &r) == 0 && r.status == 200,
          "HTTPS POST /v1/chat/completions -> 200");
    CHECK(r.body && strstr(r.body, k_expected_reply) != NULL, "HTTPS chat completion content matches");
    http_resp_free(&r);

    /* 4. HTTPS POST /v1/chat/completions (SSE streaming) */
    CHECK(e2e_http_request(port, true, cert_path, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"stream over tls\"}],\"max_tokens\":32,\"stream\":true}",
                           &r) == 0,
          "HTTPS POST /v1/chat/completions (SSE) transport");
    verify_openai_sse_stream(&r, "HTTPS /v1/chat/completions SSE");
    http_resp_free(&r);

    /* 5. HTTPS POST /api/generate */
    CHECK(e2e_http_request(port, true, cert_path, "POST", "/api/generate", NULL,
                           "{\"model\":\"e2e-qwen\",\"prompt\":\"hi\",\"stream\":false}",
                           &r) == 0 && r.status == 200,
          "HTTPS POST /api/generate -> 200");
    CHECK(r.body && strstr(r.body, k_expected_reply) != NULL, "HTTPS /api/generate response matches");
    http_resp_free(&r);

    /* 5b. TLS hostname mismatch is rejected fail-closed by client verifier */
    {
        int bad_fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        CHECK(bad_fd >= 0, "socket for TLS mismatch test");
        if (bad_fd >= 0) {
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family      = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port        = htons(port);
            CHECK(connect(bad_fd, (struct sockaddr *)&addr, sizeof(addr)) == 0,
                  "connect TCP for TLS mismatch test");
            TriPiTlsClientConfig mcfg;
            tripi_tls_client_config_default(&mcfg);
            mcfg.ca_path              = cert_path;
            mcfg.server_name          = "wrong-host.example.com";
            mcfg.verify_peer          = true;
            mcfg.handshake_timeout_ms = 3000u;
            TriPiTlsConn *mconn = NULL;
            volatile sig_atomic_t mshut = 0;
            TriPiTlsError merr = tripi_tls_client_connect(&mcfg, bad_fd, true, &mshut, -1,
                                                          &mconn, NULL, 0u);
            CHECK(merr != TRIPI_TLS_OK && mconn == NULL,
                  "TLS hostname mismatch rejected fail-closed");
        }
    }

    /* 5c. Direct-TLS pre-handshake stalled client stays idle and NEVER delays graceful drain */
    int stalled_fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (stalled_fd >= 0) {
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family      = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port        = htons(port);
        if (connect(stalled_fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
            /* Give server accept loop a moment to register stalled pre-handshake socket */
            struct timespec ts = { 0, 50 * 1000 * 1000 };
            nanosleep(&ts, NULL);
        }
    }

    /* 6. Clean graceful TLS shutdown (must complete well before 5000ms grace despite stalled client!) */
    double t_shut0 = tripi_mono_sec();
    int shut_rc = tripi_server_app_shutdown(app);
    double shut_ms = (tripi_mono_sec() - t_shut0) * 1000.0;
    if (stalled_fd >= 0) close(stalled_fd);
    CHECK(shut_rc == 0, "TLS tripi_server_app_shutdown returned clean drain (rc=%d)", shut_rc);
    CHECK(shut_ms < 2500.0, "TLS graceful shutdown unblocked stalled pre-handshake socket quickly (%.1f ms)", shut_ms);
    CHECK(atomic_load(&fctx.load_calls) == 1 && atomic_load(&fctx.destroy_calls) == 1,
          "TLS backend load/destroy balanced");
    printf("  [PASS] Suite B native OpenSSL TLS (%s) loopback HTTPS E2E + graceful shutdown (%.1f ms)\n",
           tinfo.libssl_loaded, shut_ms);
}

/* ============================================================================
 * 9. Suite C: Phase 1.1 Security Defaults E2E (/health Redaction, Strict CORS,
 *             Strict JSON + OpenAI-SDK Unknown Fields, Strict --host Binding)
 * ============================================================================ */

static void run_phase1_security_e2e_suite(const char *gguf_path) {
    printf("=== Suite C: Phase 1.1 Security Defaults E2E ===\n");
    TriPiModelCatalog cat;
    char err[256] = {0};
    REQUIRE(build_e2e_catalog(gguf_path, &cat, err, sizeof(err)) == 0,
            "Phase 1 build_e2e_catalog failed: %s", err);

    E2eFactoryCtx fctx;
    memset(&fctx, 0, sizeof(fctx));
    snprintf(fctx.gguf_path, sizeof(fctx.gguf_path), "%s", gguf_path);

    TriPiServerBackendFactory bfac;
    memset(&bfac, 0, sizeof(bfac));
    bfac.load_backend   = e2e_load_backend;
    bfac.destroy_aux    = e2e_destroy_aux;
    bfac.destroy_engine = e2e_destroy_engine;
    bfac.user           = &fctx;

    /* C1. Invalid --host fails bind hard (zero silent fallback to INADDR_ANY) */
    {
        TriPiServerAppConfig bad_cfg;
        tripi_server_app_config_default(&bad_cfg);
        bad_cfg.catalog         = &cat;
        bad_cfg.backend_factory = &bfac;
        bad_cfg.ignore_env_auth = true;
        bad_cfg.preload_models  = false;
        bad_cfg.host            = "invalid..host.tripi.local";

        TriPiServerApp *bad_app = NULL;
        REQUIRE(tripi_server_app_init(&bad_app, &bad_cfg, err, sizeof(err)) == 0 && bad_app != NULL,
                "init for invalid host test");
        uint16_t bport = 0u;
        CHECK(tripi_server_app_bind(bad_app, "invalid..host.tripi.local", 0, &bport, err, sizeof(err)) != 0,
              "invalid --host fails bind hard instead of falling back to 0.0.0.0");
        CHECK(tripi_server_app_shutdown(bad_app) == 0, "cleanup invalid host app");
    }

    /* C2. Authenticated server bound via --host localhost + explicit --cors-origin */
    const char *allowed_origins[] = { "https://trusted.tripi.test" };
    TriPiAuthCorsConfig cors_cfg;
    memset(&cors_cfg, 0, sizeof(cors_cfg));
    cors_cfg.allowed_origins   = allowed_origins;
    cors_cfg.n_allowed_origins = 1u;
    cors_cfg.allow_credentials = true;

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog           = &cat;
    cfg.backend_factory   = &bfac;
    cfg.host              = "localhost";
    cfg.api_key           = "phase1-secret-key";
    cfg.cors_cfg          = &cors_cfg;
    cfg.ignore_env_auth   = true;
    cfg.preload_models    = true;
    cfg.shutdown_grace_ms = 5000u;

    TriPiServerApp *app = NULL;
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0 && app != NULL,
            "Phase 1 authenticated app init failed: %s", err);
    tripi_model_catalog_free(&cat);

    uint16_t port = 0u;
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0 && port > 0u,
            "Phase 1 bind on --host localhost failed: %s", err);

    HttpResp r;
    const char *auth_hdr = "Authorization: Bearer phase1-secret-key\r\n";

    /* 1. Unauthenticated /health in auth=legacy-key -> minimal liveness JSON ONLY */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
          "unauthed GET /health -> 200");
    CHECK(r.body && strcmp(r.body, "{\"status\":\"ok\",\"ready\":true}") == 0,
          "unauthed /health redacted to liveness-only (got '%s')", r.body ? r.body : "");
    CHECK(r.headers && strstr(r.headers, "Access-Control-Allow-Origin:") == NULL,
          "no Origin -> no ACAO");
    http_resp_free(&r);

    /* 2. Authenticated /health -> FULL capability auto-discovery JSON */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/health", auth_hdr, NULL, &r) == 0 && r.status == 200,
          "authed GET /health -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        CHECK(j != NULL, "authed /health valid strict JSON");
        CHECK(j && strcmp(tripi_json_get_str(j, "model", ""), "e2e-qwen") == 0,
              "authed /health exposes model");
        CHECK(j && strcmp(tripi_json_get_str(j, "arch", ""), "qwen35moe") == 0,
              "authed /health exposes arch");
        CHECK(j && tripi_json_get_i64(j, "effective_context_window", 0) == 4096,
              "authed /health exposes effective_context_window");
        CHECK(j && tripi_json_get(j, "supports_mongrel_kv_v2") != NULL &&
              tripi_json_get(j, "supports_literal_hints") != NULL &&
              tripi_json_get(j, "supports_cascade_hybrid_state") != NULL &&
              tripi_json_get(j, "supports_qwen4_hybrid_state") != NULL &&
              tripi_json_get(j, "supports_per_request_lora_scale") != NULL,
              "authed /health preserves all capability auto-discovery flags");
        tripi_json_free(j);
    }
    http_resp_free(&r);

    /* 3. Dynamic CORS preflight & non-OPTIONS origin enforcement */
    CHECK(e2e_http_request(port, false, NULL, "OPTIONS", "/v1/chat/completions",
                           "Origin: https://trusted.tripi.test\r\n"
                           "Access-Control-Request-Method: POST\r\n"
                           "Access-Control-Request-Headers: Authorization, Content-Type\r\n",
                           NULL, &r) == 0 && r.status == 204,
          "allowed OPTIONS -> 204");
    CHECK(r.headers &&
          strstr(r.headers, "Access-Control-Allow-Origin: https://trusted.tripi.test\r\n") != NULL &&
          strstr(r.headers, "Vary: Origin\r\n") != NULL &&
          strstr(r.headers, "Access-Control-Allow-Credentials: true\r\n") != NULL &&
          strstr(r.headers, "Access-Control-Allow-Origin: *") == NULL,
          "allowed OPTIONS emits exact origin + Vary + Allow-Credentials, never '*'");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "OPTIONS", "/v1/chat/completions",
                           "Origin: https://evil.example\r\n"
                           "Access-Control-Request-Method: POST\r\n",
                           NULL, &r) == 0 && r.status == 403,
          "disallowed OPTIONS -> 403");
    CHECK(r.headers && strstr(r.headers, "Access-Control-Allow-Origin:") == NULL,
          "disallowed OPTIONS 403 emits zero ACAO");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "GET", "/v1/models",
                           "Authorization: Bearer phase1-secret-key\r\n"
                           "Origin: https://evil.example\r\n",
                           NULL, &r) == 0 && r.status == 403,
          "disallowed non-OPTIONS Origin -> 403");
    CHECK(r.headers && strstr(r.headers, "Access-Control-Allow-Origin:") == NULL,
          "disallowed non-OPTIONS 403 emits zero ACAO");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "GET", "/v1/models",
                           "Authorization: Bearer phase1-secret-key\r\n"
                           "Origin: https://trusted.tripi.test\r\n",
                           NULL, &r) == 0 && r.status == 200,
          "allowed non-OPTIONS Origin -> 200");
    CHECK(r.headers &&
          strstr(r.headers, "Access-Control-Allow-Origin: https://trusted.tripi.test\r\n") != NULL &&
          strstr(r.headers, "Vary: Origin\r\n") != NULL,
          "allowed GET emits exact ACAO + Vary: Origin");
    http_resp_free(&r);

    /* 4. Strict RFC 8259 JSON rejects duplicate keys & embedded NULs while accepting OpenAI SDK extras */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", auth_hdr,
                           "{\"model\":\"e2e-qwen\",\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                           &r) == 0 && r.status == 400,
          "duplicate JSON key rejected 400 (got %d)", r.status);
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", auth_hdr,
                           "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\\u0000x\"}]}",
                           &r) == 0 && r.status == 400,
          "embedded NUL escape rejected 400 (got %d)", r.status);
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", auth_hdr,
                           "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                           "\"max_tokens\":32,\"stream_options\":{\"include_usage\":true},"
                           "\"store\":false,\"metadata\":{\"sdk\":\"openai-python\"}}",
                           &r) == 0 && r.status == 200,
          "OpenAI SDK unknown optional fields accepted 200 (got %d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(tripi_server_app_shutdown(app) == 0, "Phase 1 E2E app graceful shutdown");
    printf("  [PASS] Suite C Phase 1.1 security defaults E2E\n");
}

/* ============================================================================
 * 10. Suite D: Phase 3A-3 Multi-Model Loopback HTTP E2E (Real TriPiDeviceLease
 *              NPU/GPU/CPU Coexistence, Active NPU 503 + Retry-After, AUTO->CPU
 *              Fallback, Idle NPU LRU Eviction Preserving GPU, Metric Hygiene)
 * ============================================================================ */

static void run_phase3a_multimodel_device_lease_e2e_suite(const char *gguf_path) {
    printf("=== Suite D: Phase 3A-3 Multi-Model Device Lease & Coexistence Loopback HTTP E2E ===\n");
    char cat_json[4096];
    snprintf(cat_json, sizeof(cat_json),
             "{"
             "  \"ram_budget_bytes\": 2147483648,"
             "  \"models\": ["
             "    {\"id\":\"e2e-cpu\",\"model_path\":\"%s\",\"role\":\"chat\",\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true,\"ttl_seconds\":300},"
             "    {\"id\":\"e2e-gpu\",\"model_path\":\"%s\",\"role\":\"chat\",\"device_policy\":\"gpu\",\"resident_bytes\":67108864,\"preload\":true,\"ttl_seconds\":300},"
             "    {\"id\":\"e2e-npu-a\",\"model_path\":\"%s\",\"role\":\"chat\",\"device_policy\":\"npu\",\"resident_bytes\":67108864,\"preload\":true,\"ttl_seconds\":300},"
             "    {\"id\":\"e2e-npu-b\",\"model_path\":\"%s\",\"role\":\"chat\",\"device_policy\":\"npu\",\"resident_bytes\":67108864,\"preload\":false,\"ttl_seconds\":300},"
             "    {\"id\":\"e2e-auto\",\"model_path\":\"%s\",\"role\":\"chat\",\"device_policy\":\"auto\",\"resident_bytes\":67108864,\"preload\":false,\"ttl_seconds\":300}"
             "  ]"
             "}",
             gguf_path, gguf_path, gguf_path, gguf_path, gguf_path);

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0,
            "Suite D catalog parse failed: %s", err);

    E2eFactoryCtx fctx;
    memset(&fctx, 0, sizeof(fctx));
    snprintf(fctx.gguf_path, sizeof(fctx.gguf_path), "%s", gguf_path);

    TriPiServerBackendFactory bfac;
    memset(&bfac, 0, sizeof(bfac));
    bfac.load_backend   = e2e_load_backend;
    bfac.destroy_aux    = e2e_destroy_aux;
    bfac.destroy_engine = e2e_destroy_engine;
    bfac.user           = &fctx;

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog           = &cat;
    cfg.backend_factory   = &bfac;
    cfg.ignore_env_auth   = true;
    cfg.preload_models    = true;
    cfg.shutdown_grace_ms = 5000u;

    TriPiServerApp *app = NULL;
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0 && app != NULL,
            "Suite D tripi_server_app_init failed (CPU+GPU+NPU coexistence preload): %s", err);
    tripi_model_catalog_free(&cat);

    uint16_t port = 0u;
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0 && port > 0u,
            "Suite D start_loopback failed: %s", err);

    /* Verify REAL TriPiDeviceLeaseRegistry is wired and holds NPU + GPU independently + 1 CPU */
    TriPiServerModels *sm = tripi_server_app_models(app);
    TriPiDeviceLeaseRegistry *dreg = tripi_server_models_device_registry(sm);
    REQUIRE(dreg != NULL, "TriPiServerModels must be wired directly to real TriPiDeviceLeaseRegistry");
    TriPiDevLeaseSnapshot lsnap;
    tripi_dev_lease_snapshot_in(dreg, &lsnap);
    CHECK(lsnap.active_accel_owners == 2u && lsnap.active_cpu_owners == 1u &&
          lsnap.npu_owner_id != 0ULL && lsnap.gpu_owner_id != 0ULL &&
          lsnap.npu_owner_id != lsnap.gpu_owner_id,
          "real TriPiDeviceLeaseRegistry coexistence (accel=%u cpu=%u npu=%llu gpu=%llu)",
          lsnap.active_accel_owners, lsnap.active_cpu_owners,
          (unsigned long long)lsnap.npu_owner_id, (unsigned long long)lsnap.gpu_owner_id);

    HttpResp r;

    /* 1. /health, /metrics, /metrics/prometheus report device_reservations == 2 (CPU NOT counted!) */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
          "Suite D GET /health -> 200");
    CHECK(r.body && strstr(r.body, "\"models_loaded\":3") != NULL &&
          strstr(r.body, "\"device_reservations\":2") != NULL,
          "Suite D /health reports 3 loaded and 2 accel reservations (got %s)", r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "GET", "/metrics/prometheus", NULL, NULL, &r) == 0 && r.status == 200,
          "Suite D GET /metrics/prometheus -> 200");
    CHECK(r.body &&
          strstr(r.body, "tripi_model_slot_device_reserved{model=\"e2e-cpu\"} 0\n") != NULL &&
          strstr(r.body, "tripi_model_slot_device_reserved{model=\"e2e-gpu\"} 1\n") != NULL &&
          strstr(r.body, "tripi_model_slot_device_reserved{model=\"e2e-npu-a\"} 1\n") != NULL,
          "Suite D Prometheus slot device_reserved excludes CPU-only model");
    http_resp_free(&r);

    /* 2. Co-resident GPU and NPU models BOTH serve HTTP chat completions cleanly */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-gpu\",\"messages\":[{\"role\":\"user\",\"content\":\"hi gpu\"}],\"max_tokens\":16}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
          "Suite D POST /v1/chat/completions e2e-gpu -> 200");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-npu-a\",\"messages\":[{\"role\":\"user\",\"content\":\"hi npu-a\"}],\"max_tokens\":16}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
          "Suite D POST /v1/chat/completions e2e-npu-a -> 200");
    http_resp_free(&r);

    /* 3. Hold active lease on e2e-npu-a:
     *    - mandatory e2e-npu-b MUST return HTTP 503 Service Unavailable + Retry-After header!
     *    - device_policy="auto" e2e-auto MUST fall back to CPU and return HTTP 200 OK! */
    TriPiModelLease held_npu_a;
    memset(&held_npu_a, 0, sizeof(held_npu_a));
    int lease_http = 0;
    REQUIRE(tripi_server_models_resolve_and_acquire(sm, "e2e-npu-a", TRIPI_SRV_OP_CHAT, false,
                                                    &held_npu_a, &lease_http, err, sizeof(err))
            == TRIPI_SRV_MODELS_OK, "Suite D hold active lease on e2e-npu-a");

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-npu-b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi npu-b\"}],\"max_tokens\":16}",
                           &r) == 0 && r.status == 503,
          "Suite D mandatory NPU conflict while active -> 503 (got %d body=%s)",
          r.status, r.body ? r.body : "");
    CHECK(r.headers && header_contains_ci(r.headers, "Retry-After: 1"),
          "Suite D 503 mandatory device conflict MUST include Retry-After header (hdrs=%s)",
          r.headers ? r.headers : "");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-auto\",\"messages\":[{\"role\":\"user\",\"content\":\"hi auto\"}],\"max_tokens\":16}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
          "Suite D AUTO model degrades to CPU and serves 200 OK while NPU active (got %d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "GET", "/metrics/prometheus", NULL, NULL, &r) == 0 && r.status == 200,
          "Suite D prom after auto fallback");
    CHECK(r.body && strstr(r.body, "tripi_model_slot_device_reserved{model=\"e2e-auto\"} 0\n") != NULL,
          "Suite D e2e-auto CPU fallback reports device_reserved == 0");
    http_resp_free(&r);

    /* 4. Release active lease on e2e-npu-a (now idle; e2e-gpu is ALSO idle and OLDER!):
     *    POST e2e-npu-b MUST evict ONLY idle e2e-npu-a and preserve e2e-gpu + e2e-cpu! */
    CHECK(tripi_server_models_release_lease(sm, &held_npu_a) == TRIPI_MM_OK, "Suite D release e2e-npu-a");

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-npu-b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi npu-b now\"}],\"max_tokens\":16}",
                           &r) == 0 && r.status == 200 && r.body && strstr(r.body, k_expected_reply) != NULL,
          "Suite D e2e-npu-b evicts idle e2e-npu-a and serves 200 OK (got %d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* Verify /v1/models reflects e2e-npu-b READY, e2e-npu-a EMPTY, e2e-gpu STILL READY! */
    TriPiModelSnapshot sn_gpu, sn_na, sn_nb, sn_cpu;
    CHECK(tripi_model_manager_snapshot(tripi_server_models_manager(sm), "e2e-gpu", &sn_gpu) == TRIPI_MM_OK &&
          sn_gpu.state == TRIPI_MODEL_STATE_READY && sn_gpu.has_device_reservation,
          "Suite D co-resident e2e-gpu preserved READY after NPU LRU eviction");
    CHECK(tripi_model_manager_snapshot(tripi_server_models_manager(sm), "e2e-cpu", &sn_cpu) == TRIPI_MM_OK &&
          sn_cpu.state == TRIPI_MODEL_STATE_READY && !sn_cpu.has_device_reservation,
          "Suite D e2e-cpu preserved READY with has_device_reservation=false");
    CHECK(tripi_model_manager_snapshot(tripi_server_models_manager(sm), "e2e-npu-a", &sn_na) == TRIPI_MM_OK &&
          sn_na.state == TRIPI_MODEL_STATE_EMPTY && !sn_na.has_device_reservation,
          "Suite D idle e2e-npu-a evicted cleanly to EMPTY");
    CHECK(tripi_model_manager_snapshot(tripi_server_models_manager(sm), "e2e-npu-b", &sn_nb) == TRIPI_MM_OK &&
          sn_nb.state == TRIPI_MODEL_STATE_READY && sn_nb.has_device_reservation,
          "Suite D e2e-npu-b READY with NPU reservation");

    tripi_dev_lease_snapshot_in(dreg, &lsnap);
    CHECK(lsnap.active_accel_owners == 2u && lsnap.npu_owner_id != 0ULL && lsnap.gpu_owner_id != 0ULL,
          "Suite D real TriPiDeviceLeaseRegistry holds e2e-npu-b + e2e-gpu simultaneously");

    CHECK(tripi_server_app_shutdown(app) == 0, "Suite D graceful shutdown");
    CHECK(atomic_load(&fctx.load_calls) == atomic_load(&fctx.destroy_calls) &&
          atomic_load(&fctx.load_calls) == 5,
          "Suite D balanced load/destroy across all 5 models (load=%d destroy=%d)",
          atomic_load(&fctx.load_calls), atomic_load(&fctx.destroy_calls));
    printf("  [PASS] Suite D Phase 3A-3 multi-model per-domain coexistence, 503 Retry-After, AUTO->CPU fallback & idle NPU LRU eviction\n");
}

/* ============================================================================
 * 11. Suite E: p10b MongrelKV Attention Sculpting, Live Post-Citation Cite-Lock,
 *              HTTP 400/404 Validation Matrix & Speculative Verify Greedy Parity
 * ============================================================================ */

static char *e2e_b64_encode(const uint8_t *in, size_t len) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t out_len = ((len + 2u) / 3u) * 4u;
    char *out = (char *)malloc(out_len + 1u);
    if (!out) return NULL;
    size_t j = 0u;
    for (size_t i = 0u; i < len; i += 3u) {
        uint32_t a = in[i];
        uint32_t b = (i + 1u < len) ? in[i + 1u] : 0u;
        uint32_t c = (i + 2u < len) ? in[i + 2u] : 0u;
        uint32_t v = (a << 16) | (b << 8) | c;
        out[j++] = tbl[(v >> 18) & 0x3Fu];
        out[j++] = tbl[(v >> 12) & 0x3Fu];
        out[j++] = (i + 1u < len) ? tbl[(v >> 6) & 0x3Fu] : '=';
        out[j++] = (i + 2u < len) ? tbl[v & 0x3Fu] : '=';
    }
    out[j] = '\0';
    return out;
}

static uint8_t *e2e_build_fa4_mkkv_v2(uint32_t n_tokens, size_t *out_len) {
    static const uint8_t lquants[4] = { 3u, 3u, 3u, 2u }; /* l23q8_restq4 */
    const uint16_t n_kvh = 2u;
    const size_t elems = (size_t)n_tokens * (size_t)n_kvh * 512u;
    uint16_t *kbuf = (uint16_t *)calloc(elems, sizeof(uint16_t));
    uint16_t *vbuf = (uint16_t *)calloc(elems, sizeof(uint16_t));
    if (!kbuf || !vbuf) { free(kbuf); free(vbuf); return NULL; }
    for (size_t i = 0u; i < elems; i++) {
        kbuf[i] = 0x3800u; /* +0.5f in FP16 */
        vbuf[i] = 0x3400u; /* +0.25f in FP16 */
    }
    const uint16_t *ks[4] = { kbuf, kbuf, kbuf, kbuf };
    const uint16_t *vs[4] = { vbuf, vbuf, vbuf, vbuf };
    uint8_t *blob = NULL;
    char err[256] = {0};
    int rc = tripi_mkkv_encode_v2_from_f16_layers(
        TRIPI_MKKV_SCOPE_FA_5_11_17_23, lquants, n_kvh, n_tokens,
        ks, vs, &blob, out_len, err, sizeof(err));
    free(kbuf);
    free(vbuf);
    return (rc == 0) ? blob : NULL;
}

typedef struct {
    char               gguf_path[512];
    bool               has_attn_sculpt;
    TriPiGemma4Runner *last_g4;
    _Atomic int        load_calls;
    _Atomic int        destroy_calls;
} P10bFactoryCtx;

static int p10b_load_backend(const TriPiCatalogModelSpec *spec,
                             void *dev_handle,
                             TriPiModelRuntime *rt,
                             uint64_t *out_actual_bytes,
                             char *err_buf, size_t err_cap,
                             void *user) {
    (void)dev_handle;
    P10bFactoryCtx *fc = (P10bFactoryCtx *)user;
    atomic_fetch_add(&fc->load_calls, 1);

    TriPiGguf *gguf = tripi_gguf_open(fc->gguf_path);
    if (!gguf) { snprintf(err_buf, err_cap, "open gguf failed"); return -1; }
    TriPiTokenizer *tok = tripi_tok_from_gguf(gguf);
    if (!tok) { tripi_gguf_close(gguf); snprintf(err_buf, err_cap, "tok failed"); return -1; }

    TriPiEngine *eng = (TriPiEngine *)calloc(1u, sizeof(TriPiEngine));
    TriPiGemma4Runner *g4 = (TriPiGemma4Runner *)calloc(1u, sizeof(TriPiGemma4Runner));
    if (!eng || !g4) {
        free(eng); free(g4); tripi_tok_free(tok); tripi_gguf_close(gguf);
        return -1;
    }

    static const char k_pre[]  = "[mem:59520] PRE";
    static const char k_post[] = " POST!";
    int32_t *pre_e = NULL, *post_e = NULL;
    int32_t n_pre  = tripi_tok_encode(tok, k_pre,  strlen(k_pre),  0, false, &pre_e);
    int32_t n_post = tripi_tok_encode(tok, k_post, strlen(k_post), 0, false, &post_e);
    if (n_pre <= 0 || n_pre >= 64 || n_post <= 0 || n_post >= 64) {
        free(pre_e); free(post_e); free(eng); free(g4);
        tripi_tok_free(tok); tripi_gguf_close(gguf);
        return -1;
    }
    memcpy(g4->pre_ids,  pre_e,  (size_t)n_pre  * sizeof(int32_t));
    memcpy(g4->post_ids, post_e, (size_t)n_post * sizeof(int32_t));
    g4->pre_len         = n_pre;
    g4->post_len        = n_post;
    g4->has_attn_sculpt = fc->has_attn_sculpt;
    g4->has_fused_topk  = true;
    g4->tmax_rope       = 16384;
    free(pre_e);
    free(post_e);

    eng->gguf          = gguf;
    eng->tok           = tok;
    eng->gemma4_runner = g4;
    eng->h_buf         = (float *)calloc(SYN_H, sizeof(float));
    eng->logits_buf    = (float *)calloc(SYN_VOCAB, sizeof(float));
    pthread_mutex_init(&eng->spec_prior_mu, NULL);
    snprintf(eng->info.arch, sizeof(eng->info.arch), "gemma4");
    snprintf(eng->info.default_template, sizeof(eng->info.default_template), "gemma4");
    tripi_sha256_bytes_hex(spec->id, strlen(spec->id), eng->info.model_fp);
    tripi_sha256_bytes_hex("e2e-g4-tok", 10u, eng->info.tok_fp);
    eng->info.family                   = TRIPI_FAMILY_GEMMA4;
    eng->info.vocab                    = tripi_tok_vocab_size(tok);
    eng->info.H                        = SYN_H;
    eng->info.nl                       = 42;
    eng->info.NH                       = 8;
    eng->info.NKV                      = 2;
    eng->info.tmax                     = 8192;
    eng->info.global_kv_window         = 8192;
    eng->info.global_kv_sinks          = 64;
    eng->info.global_kv_ring           = 8192;
    eng->info.effective_context_window = 8192;
    eng->info.has_fused_topk           = true;
    eng->info.kv_bytes                 = 1024u * 1024u;
    eng->info.can_batch                = false;

    rt->eng           = eng;
    rt->owned_tok     = tok;
    rt->tok           = tok;
    rt->info          = eng->info;
    rt->supports_mkkv = true;
    fc->last_g4       = g4;
    if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
    return 0;
}

static void p10b_destroy_engine(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    (void)spec;
    P10bFactoryCtx *fc = (P10bFactoryCtx *)user;
    atomic_fetch_add(&fc->destroy_calls, 1);
    if (!rt) return;
    if (rt->eng) {
        free(rt->eng->gemma4_runner);
        rt->eng->gemma4_runner = NULL;
        if (rt->eng->gguf) { tripi_gguf_close(rt->eng->gguf); rt->eng->gguf = NULL; }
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
        rt->tok       = NULL;
    }
}

static void run_p10b_mkkv_attn_sculpt_e2e_suite(const char *gguf_path) {
    printf("=== Suite E: p10b MongrelKV Attention Sculpting, Live Cite-Lock & Speculative Parity E2E ===\n");
    size_t blob_len = 0u;
    uint8_t *blob = e2e_build_fa4_mkkv_v2(200u, &blob_len);
    REQUIRE(blob != NULL && blob_len > 0u, "build fa4 mkkv v2 blob");
    char *blob_b64 = e2e_b64_encode(blob, blob_len);
    REQUIRE(blob_b64 != NULL, "b64 encode mkkv blob");

    /* E0: Legacy bundle (has_attn_sculpt = false) -> /health reports false and POST returns 400 */
    {
        TriPiModelCatalog cat;
        tripi_model_catalog_init(&cat);
        char cat_json[1024], err[256] = {0};
        snprintf(cat_json, sizeof(cat_json),
                 "{\"ram_budget_bytes\":1073741824,\"models\":["
                 "{\"id\":\"g4-legacy\",\"model_path\":\"%s\",\"role\":\"chat\","
                 "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}]}",
                 gguf_path);
        REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0,
                "legacy g4 catalog: %s", err);
        P10bFactoryCtx fc;
        memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        fc.has_attn_sculpt = false;
        TriPiServerBackendFactory bfac = {0};
        bfac.load_backend   = p10b_load_backend;
        bfac.destroy_aux    = e2e_destroy_aux;
        bfac.destroy_engine = p10b_destroy_engine;
        bfac.user           = &fc;
        TriPiServerAppConfig cfg;
        tripi_server_app_config_default(&cfg);
        cfg.catalog = &cat; cfg.backend_factory = &bfac;
        cfg.ignore_env_auth = true; cfg.preload_models = true; cfg.shutdown_grace_ms = 5000u;
        TriPiServerApp *app = NULL;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0 && app != NULL,
                "legacy g4 app init: %s", err);
        tripi_model_catalog_free(&cat);
        uint16_t port = 0u;
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "legacy g4 bind");

        HttpResp r;
        CHECK(e2e_http_request(port, false, NULL, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
              "E0 /health -> 200");
        CHECK(r.body && strstr(r.body, "\"supports_mongrelkv_attn_sculpt\":false") != NULL,
              "E0 legacy bundle reports supports_mongrelkv_attn_sculpt:false");
        http_resp_free(&r);

        size_t req_cap = strlen(blob_b64) + 1024u;
        char *req_body = (char *)malloc(req_cap);
        REQUIRE(req_body != NULL, "alloc E0 body");
        snprintf(req_body, req_cap,
                 "{\"model\":\"g4-legacy\",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
                 "\"mongrel_kv_v2_b64\":\"%s\","
                 "\"mongrel_kv_attn_sculpt\":{\"decode_pos_shift\":64}}",
                 blob_b64);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, req_body, &r) == 0 &&
              r.status == 400, "E0 legacy bundle rejects mongrel_kv_attn_sculpt with 400 (got %d)", r.status);
        http_resp_free(&r);
        free(req_body);
        CHECK(tripi_server_app_shutdown(app) == 0, "E0 shutdown");
    }

    /* E1..E6: Expanded sculpt-capable Gemma-4 bundle */
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char cat_json[1024], err[256] = {0};
    snprintf(cat_json, sizeof(cat_json),
             "{\"ram_budget_bytes\":1073741824,\"models\":["
             "{\"id\":\"g4-p10b\",\"model_path\":\"%s\",\"role\":\"chat\","
             "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}]}",
             gguf_path);
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0,
            "p10b g4 catalog: %s", err);

    P10bFactoryCtx fc;
    memset(&fc, 0, sizeof(fc));
    snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
    fc.has_attn_sculpt = true;

    TriPiServerBackendFactory bfac = {0};
    bfac.load_backend   = p10b_load_backend;
    bfac.destroy_aux    = e2e_destroy_aux;
    bfac.destroy_engine = p10b_destroy_engine;
    bfac.user           = &fc;

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog           = &cat;
    cfg.backend_factory   = &bfac;
    cfg.ignore_env_auth   = true;
    cfg.preload_models    = true;
    cfg.shutdown_grace_ms = 5000u;

    TriPiServerApp *app = NULL;
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0 && app != NULL,
            "p10b app init: %s", err);
    tripi_model_catalog_free(&cat);

    uint16_t port = 0u;
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0 && port > 0u,
            "p10b loopback bind: %s", err);

    TriPiGemma4Runner *g4 = fc.last_g4;
    REQUIRE(g4 != NULL, "p10b runner allocated");

    HttpResp r;
    /* E1. /health reports supports_mongrelkv_attn_sculpt: true */
    CHECK(e2e_http_request(port, false, NULL, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
          "E1 /health -> 200");
    CHECK(r.body && strstr(r.body, "\"supports_mongrelkv_attn_sculpt\":true") != NULL,
          "E1 /health reports supports_mongrelkv_attn_sculpt:true");
    http_resp_free(&r);

    /* Upload resident MKKV page handle "page_p10b" (n_tokens=200) for handle-based tests */
    {
        size_t put_cap = strlen(blob_b64) + 256u;
        char *put_body = (char *)malloc(put_cap);
        REQUIRE(put_body != NULL, "alloc put_body");
        snprintf(put_body, put_cap,
                 "{\"model\":\"g4-p10b\",\"page_handle\":\"page_p10b\",\"mongrel_kv_v2_b64\":\"%s\"}",
                 blob_b64);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/mongrelkv/pages", NULL, put_body, &r) == 0 &&
              (r.status == 200 || r.status == 201),
              "E1 PUT resident MKKV page handle -> 200/201 (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);
        free(put_body);
    }

    /* E2. Strict HTTP 400 / 404 validation matrix */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                           "\"mongrel_kv_attn_sculpt\":{\"decode_pos_shift\":64}}",
                           &r) == 0 && r.status == 400,
          "E2 sculpt without MKKV rejected 400 (got %d)", r.status);
    http_resp_free(&r);

    const char *bad_sculpt_objs[] = {
        "123",
        "[]",
        "{\"unknown_key\":1}",
        "{\"decode_pos_shift\":1.5}",
        "{\"head_ramp_tokens\":128.5}",
        "{\"head_ramp_tokens\":0}",
        "{\"cite_lock_max_tokens\":999}",
        "{\"rank0_attn_bias\":99.0}",
        "{\"rank0_id\":\"not_digits\"}",
        "{\"rank0_id\":\"59520\",\"rank0_attn_bias\":0.5,\"chunk_spans\":[]}",
        "{\"rank0_attn_bias\":0.5,\"chunk_spans\":[{\"id\":\"59520\",\"start\":0,\"end\":10}]}",
        "{\"chunk_spans\":[{\"id\":\"59520\",\"start\":0,\"end\":10,\"extra\":1}]}",
        "{\"chunk_spans\":[{\"id\":\"59520\",\"start\":0}]}",
        "{\"chunk_spans\":[{\"id\":\"59520\",\"start\":1.5,\"end\":10}]}",
        "{\"chunk_spans\":[{\"id\":\"59520\",\"start\":10,\"end\":10}]}",
        "{\"chunk_spans\":[{\"id\":\"59520\",\"start\":0,\"end\":201}]}",
        "{\"chunk_spans\":[{\"id\":\"1\",\"start\":0,\"end\":50},{\"id\":\"2\",\"start\":49,\"end\":100}]}",
        "{\"decode_pos_shift\":8100}",
    };
    for (size_t i = 0u; i < sizeof(bad_sculpt_objs) / sizeof(bad_sculpt_objs[0]); i++) {
        char req_bad[1024];
        snprintf(req_bad, sizeof(req_bad),
                 "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
                 "\"mongrel_kv_page_handle\":\"page_p10b\","
                 "\"mongrel_kv_attn_sculpt\":%s}",
                 bad_sculpt_objs[i]);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, req_bad, &r) == 0 &&
              r.status == 400,
              "E2 bad sculpt case #%zu rejected 400 (got %d body=%s)",
              i, r.status, r.body ? r.body : "");
        http_resp_free(&r);
    }

    /* Missing handle with syntactically valid sculpt JSON MUST still return 404 (not 400)! */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
                           "\"mongrel_kv_page_handle\":\"missing_handle_xyz\","
                           "\"mongrel_kv_attn_sculpt\":{\"rank0_id\":\"59520\",\"rank0_attn_bias\":0.5,"
                           "\"chunk_spans\":[{\"id\":\"59520\",\"start\":0,\"end\":9999}]}}",
                           &r) == 0 && r.status == 404,
          "E2 missing page_handle preserves HTTP 404 before span bounds check (got %d)", r.status);
    http_resp_free(&r);

    /* E3. Baseline bit-exact invariance: omitted AND explicit null sculpt -> 0 sculpt calls, legacy stats */
    const char *null_variants[2] = {
        "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
        "\"max_tokens\":32,\"include_tripi_stats\":true,\"mongrel_kv_page_handle\":\"page_p10b\"}",
        "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
        "\"max_tokens\":32,\"include_tripi_stats\":true,\"mongrel_kv_page_handle\":\"page_p10b\",\"mongrel_kv_attn_sculpt\":null}"
    };
    for (int nv = 0; nv < 2; nv++) {
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, null_variants[nv], &r) == 0 &&
              r.status == 200, "E3 baseline MKKV variant %d -> 200", nv);
        CHECK(r.body && strstr(r.body, "[mem:59520] PRE") != NULL,
              "E3 baseline emits unmodified pre-cite text (body=%s)", r.body ? r.body : "");
        CHECK(r.body && strstr(r.body, "mkkv_attn_sculpt") == NULL &&
              strstr(r.body, "mkkv_cite_lock_triggered") == NULL,
              "E3 baseline omits sculpt fields from tripi_stats");
        CHECK(atomic_load(&g4->set_sculpt_calls) == 0 && atomic_load(&g4->update_bias_calls) == 0,
              "E3 baseline makes zero sculpt calls");
        http_resp_free(&r);
    }

    /* E4. Full p10b non-streaming + SSE streaming + nonzero pos_offset + zero cross-request bleed */
    const char *p10b_sculpt_json =
        "{"
        "\"rank0_id\":\"59520\","
        "\"rank0_attn_bias\":0.5,"
        "\"rank0_head_ramp\":1.2,"
        "\"head_ramp_tokens\":16,"
        "\"slot0_damp\":0.0,"
        "\"other_damp\":0.0,"
        "\"cite_lock_head_ramp\":1.5,"
        "\"cite_lock_noncite_damp\":-1.0,"
        "\"cite_lock_max_tokens\":48,"
        "\"decode_pos_shift\":1024,"
        "\"chunk_spans\":["
          "{\"id\":\"10001\",\"start\":10,\"end\":60},"
          "{\"id\":\"59520\",\"start\":120,\"end\":200}"
        "]"
        "}";
    {
        char body[2048];
        snprintf(body, sizeof(body),
                 "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"cite please\"}],"
                 "\"max_tokens\":32,\"include_tripi_stats\":true,\"mongrel_kv_page_handle\":\"page_p10b\","
                 "\"mongrel_kv_pos_offset\":32,"
                 "\"mongrel_kv_attn_sculpt\":%s}",
                 p10b_sculpt_json);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, body, &r) == 0 &&
              r.status == 200, "E4 p10b non-stream -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
        CHECK(r.body && strstr(r.body, "[mem:59520] POST!") != NULL,
              "E4 live cite-lock switched decode output to '[mem:59520] POST!' (body=%s)",
              r.body ? r.body : "");
        CHECK(r.body &&
              strstr(r.body, "\"mkkv_attn_sculpt\":true") != NULL &&
              strstr(r.body, "\"mkkv_decode_pos_shift\":1024") != NULL &&
              strstr(r.body, "\"mkkv_cite_lock_triggered\":true") != NULL &&
              strstr(r.body, "\"mkkv_cited_chunk_id\":\"59520\"") != NULL,
              "E4 tripi_stats reports full p10b telemetry");
        CHECK(atomic_load(&g4->set_sculpt_calls) == 1 && atomic_load(&g4->update_bias_calls) == 1,
              "E4 exact 1 set_sculpt + 1 live update_doc_bias");
        /* Verify pos_offset=32 shifted pre-cite and post-cite bias vectors bit-exact */
        CHECK(g4->last_set_rope_shift == 1024 && g4->last_set_bias_len == 232,
              "E4 pre-cite shift=1024 len=32+200 (got shift=%d len=%d)",
              g4->last_set_rope_shift, g4->last_set_bias_len);
        CHECK(g4->last_set_bias[0] == 0.0f && g4->last_set_bias[31] == 0.0f &&
              g4->last_set_bias[32 + 10] == 0.0f &&
              fabsf(g4->last_set_bias[32 + 120] - 1.7f) < 1e-5f &&
              fabsf(g4->last_set_bias[32 + 135] - 0.5f) < 1e-5f &&
              fabsf(g4->last_set_bias[32 + 199] - 0.5f) < 1e-5f,
              "E4 pre-cite bias math exact at pos_offset=32");
        CHECK(g4->last_upd_bias_len == 232 &&
              g4->last_upd_bias[31] == 0.0f &&
              fabsf(g4->last_upd_bias[32 + 10] - (-1.0f)) < 1e-5f &&
              fabsf(g4->last_upd_bias[32 + 59] - (-1.0f)) < 1e-5f &&
              fabsf(g4->last_upd_bias[32 + 120] - 1.5f) < 1e-5f &&
              fabsf(g4->last_upd_bias[32 + 135] - 0.0f) < 1e-5f &&
              fabsf(g4->last_upd_bias[32 + 199] - 0.0f) < 1e-5f,
              "E4 post-cite bias math exact at pos_offset=32");
        /* Post-completion cleanup: zero stale sculpt state on runner */
        CHECK(g4->rope_shift == 0 && g4->doc_bias_len == 0 && atomic_load(&g4->clear_sculpt_calls) >= 1,
              "E4 sculpt state cleared immediately after request");
        http_resp_free(&r);
    }

    /* Streaming SSE with p10b + non-chat /v1/completions with p10b */
    {
        char body[2048];
        snprintf(body, sizeof(body),
                 "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"stream cite\"}],"
                 "\"max_tokens\":32,\"stream\":true,\"include_tripi_stats\":true,\"mongrel_kv_page_handle\":\"page_p10b\","
                 "\"mongrel_kv_attn_sculpt\":%s}",
                 p10b_sculpt_json);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, body, &r) == 0 &&
              r.status == 200, "E4 p10b SSE stream -> 200");
        CHECK(r.body &&
              strstr(r.body, "\"mkkv_attn_sculpt\":true") != NULL &&
              strstr(r.body, "\"mkkv_decode_pos_shift\":1024") != NULL &&
              strstr(r.body, "\"mkkv_cite_lock_triggered\":true") != NULL &&
              strstr(r.body, "\"mkkv_cited_chunk_id\":\"59520\"") != NULL &&
              strstr(r.body, "data: [DONE]") != NULL,
              "E4 SSE stream emits full p10b tripi_stats");
        http_resp_free(&r);

        snprintf(body, sizeof(body),
                 "{\"model\":\"g4-p10b\",\"prompt\":\"raw completion cite\","
                 "\"max_tokens\":32,\"include_tripi_stats\":true,\"mongrel_kv_page_handle\":\"page_p10b\","
                 "\"mongrel_kv_attn_sculpt\":%s}",
                 p10b_sculpt_json);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/completions", NULL, body, &r) == 0 &&
              r.status == 200, "E4 p10b /v1/completions -> 200");
        CHECK(r.body &&
              strstr(r.body, "[mem:59520] POST!") != NULL &&
              strstr(r.body, "\"mkkv_attn_sculpt\":true") != NULL &&
              strstr(r.body, "\"mkkv_decode_pos_shift\":1024") != NULL &&
              strstr(r.body, "\"mkkv_cite_lock_triggered\":true") != NULL &&
              strstr(r.body, "\"mkkv_cited_chunk_id\":\"59520\"") != NULL,
              "E4 /v1/completions emits post-cite text and p10b tripi_stats");
        http_resp_free(&r);
    }

    /* Zero cross-request bleed: immediate follow-up non-sculpted request sees zero sculpt */
    {
        int prev_set = atomic_load(&g4->set_sculpt_calls);
        int prev_upd = atomic_load(&g4->update_bias_calls);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                               null_variants[0], &r) == 0 && r.status == 200,
              "E4 follow-up plain MKKV -> 200");
        CHECK(r.body && strstr(r.body, "[mem:59520] PRE") != NULL &&
              strstr(r.body, "mkkv_attn_sculpt") == NULL,
              "E4 follow-up plain MKKV has zero bleed from prior sculpted request");
        CHECK(atomic_load(&g4->set_sculpt_calls) == prev_set &&
              atomic_load(&g4->update_bias_calls) == prev_upd,
              "E4 follow-up plain MKKV makes zero sculpt calls");
        http_resp_free(&r);
    }

    /* E5. Zero-value cite-lock guard (cite_lock_head_ramp=0, cite_lock_noncite_damp=0) */
    {
        int prev_upd = atomic_load(&g4->update_bias_calls);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                               "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"zero cl\"}],"
                               "\"max_tokens\":32,\"include_tripi_stats\":true,\"mongrel_kv_page_handle\":\"page_p10b\","
                               "\"mongrel_kv_attn_sculpt\":{"
                                 "\"rank0_id\":\"59520\",\"rank0_attn_bias\":0.5,"
                                 "\"cite_lock_head_ramp\":0.0,\"cite_lock_noncite_damp\":0.0,"
                                 "\"chunk_spans\":[{\"id\":\"59520\",\"start\":120,\"end\":200}]"
                               "}}",
                               &r) == 0 && r.status == 200, "E5 zero cite-lock -> 200");
        CHECK(r.body && strstr(r.body, "[mem:59520] PRE") != NULL &&
              strstr(r.body, "\"mkkv_cite_lock_triggered\":false") != NULL &&
              strstr(r.body, "mkkv_cited_chunk_id") == NULL,
              "E5 zero-value cite-lock stays disabled and leaves pre-cite bias untouched");
        CHECK(atomic_load(&g4->update_bias_calls) == prev_upd,
              "E5 zero-value cite-lock makes zero update_doc_bias calls");
        http_resp_free(&r);
    }

    /* E6. Speculative L2 literal-hint PLD mid-verify-batch cite-lock exact greedy parity!
     *     literal_hints proposes "[mem:59520] PRE" so verify_batch evaluates ']' AND ' ' + 'P'
     *     in ONE batch under pre-cite bias. gen_cite_lock_probe_verify_cut MUST cut at ']',
     *     trigger live cite-lock, and re-decode the suffix under post-cite bias -> "[mem:59520] POST!" */
    {
        int prev_ver = atomic_load(&g4->verify_calls);
        int prev_upd = atomic_load(&g4->update_bias_calls);
        char body[2048];
        snprintf(body, sizeof(body),
                 "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"spec cite\"}],"
                 "\"max_tokens\":32,\"include_tripi_stats\":true,\"mongrel_kv_page_handle\":\"page_p10b\","
                 "\"literal_hints\":[\"[mem:59520] PRE\"],"
                 "\"mongrel_kv_attn_sculpt\":%s}",
                 p10b_sculpt_json);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, body, &r) == 0 &&
              r.status == 200, "E6 speculative PLD + p10b -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
        CHECK(atomic_load(&g4->verify_calls) > prev_ver,
              "E6 actually exercised tripi_gemma4_verify_batch speculative path (delta=%d)",
              atomic_load(&g4->verify_calls) - prev_ver);
        CHECK(atomic_load(&g4->update_bias_calls) == prev_upd + 1,
              "E6 fired live cite-lock update exactly once during speculative decode");
        CHECK(r.body && strstr(r.body, "[mem:59520] POST!") != NULL &&
              strstr(r.body, "[mem:59520] PRE") == NULL &&
              strstr(r.body, "\"mkkv_cite_lock_triggered\":true") != NULL &&
              strstr(r.body, "\"mkkv_cited_chunk_id\":\"59520\"") != NULL,
              "E6 speculative mid-verify cite-lock cut achieved 100%% exact greedy parity with plain M=1 (body=%s)",
              r.body ? r.body : "");
        http_resp_free(&r);
    }

    CHECK(tripi_server_app_shutdown(app) == 0, "Suite E graceful shutdown");
    CHECK(atomic_load(&fc.load_calls) == 1 && atomic_load(&fc.destroy_calls) == 1,
          "Suite E balanced load/destroy");
    free(blob_b64);
    free(blob);
    printf("  [PASS] Suite E p10b MongrelKV attention sculpting, live cite-lock, HTTP 400/404 matrix & speculative parity\n");
}

#include "test_server_e2e_p4b.h"

/* ============================================================================
 * Suite L: Gate 3 Production BERT GGUF Embed (tok_opt==NULL) & Rerank Pooler E2E
 * ============================================================================ */

static void g3_gb_pad32(GgufBuf *b) {
    uint8_t z = 0u;
    while ((b->len % 32u) != 0u) (void)gb_bytes(b, &z, 1u);
}

static int g3_gb_kv_f32(GgufBuf *b, const char *k, float v) {
    return (gb_str(b, k) == 0 && gb_u32(b, (uint32_t)TRIPI_GGUF_TYPE_FLOAT32) == 0 &&
            gb_bytes(b, &v, 4u) == 0) ? 0 : -1;
}

static int g3_gb_ten2d_f32(GgufBuf *ti, GgufBuf *td, uint64_t *nt,
                           const char *nm, int32_t rows, int32_t cols, const float *data) {
    if (gb_str(ti, nm) != 0 || gb_u32(ti, 2u) != 0 ||
        gb_u64(ti, (uint64_t)cols) != 0 || gb_u64(ti, (uint64_t)rows) != 0 ||
        gb_u32(ti, 0u) != 0 || gb_u64(ti, (uint64_t)td->len) != 0) {
        return -1;
    }
    if (gb_bytes(td, data, (size_t)rows * (size_t)cols * sizeof(float)) != 0) return -1;
    g3_gb_pad32(td);
    (*nt)++;
    return 0;
}

static int g3_gb_ten1d_f32(GgufBuf *ti, GgufBuf *td, uint64_t *nt,
                           const char *nm, int32_t n, const float *data) {
    if (gb_str(ti, nm) != 0 || gb_u32(ti, 1u) != 0 ||
        gb_u64(ti, (uint64_t)n) != 0 || gb_u32(ti, 0u) != 0 ||
        gb_u64(ti, (uint64_t)td->len) != 0) {
        return -1;
    }
    if (gb_bytes(td, data, (size_t)n * sizeof(float)) != 0) return -1;
    g3_gb_pad32(td);
    (*nt)++;
    return 0;
}

typedef struct {
    float pooler_w[8 * 8];
    float pooler_b[8];
    float cls_w[8];
    float cls_b[1];
} Gate3BertHeadParams;

static int write_synthetic_bert_gguf(const char *path,
                                     uint32_t pooling_type,
                                     bool include_rerank_pooler,
                                     Gate3BertHeadParams *out_head) {
    const int32_t V = 16, H = 8, FF = 16, MAXP = 16;
    const char *vocab[16] = {
        "[PAD]", "[UNK]", "[CLS]", "[SEP]",
        "hello", "world", "goodbye", "tri",
        "##pi", "capital", "of", "france",
        "paris", "berlin", "germany", "is"
    };

    float tok_w[16 * 8], pos_w[16 * 8], typ_w[2 * 8], nw[8], nb[8];
    float wq[8 * 8], wk[8 * 8], wv[8 * 8], wo[8 * 8];
    float bq[8], bk[8], bv[8], bo[8];
    float w_up[16 * 8], b_up[16], w_dn[8 * 16], b_dn[8];
    for (int i = 0; i < 16 * 8; i++) tok_w[i] = 0.22f * sinf((float)(i + 1) * 0.43f);
    for (int i = 0; i < 16 * 8; i++) pos_w[i] = 0.06f * cosf((float)(i + 2) * 0.29f);
    for (int i = 0; i < 2 * 8;  i++) typ_w[i] = (i < 8) ? 0.03f : -0.03f;
    for (int i = 0; i < 8; i++) {
        nw[i] = 1.0f; nb[i] = 0.0f;
        bq[i] = 0.01f * (float)i; bk[i] = -0.01f * (float)i;
        bv[i] = 0.02f * (float)(i - 3); bo[i] = 0.0f;
        b_dn[i] = 0.0f;
    }
    for (int i = 0; i < 64; i++) {
        wq[i] = 0.42f * sinf((float)(i + 3) * 0.19f);
        wk[i] = 0.42f * cosf((float)(i + 5) * 0.23f);
        wv[i] = 0.42f * sinf((float)(i + 7) * 0.31f);
        wo[i] = 0.42f * cosf((float)(i + 11) * 0.37f);
    }
    for (int i = 0; i < 128; i++) {
        w_up[i] = 0.11f * sinf((float)(i + 13) * 0.17f);
        w_dn[i] = 0.11f * cosf((float)(i + 17) * 0.13f);
    }
    for (int i = 0; i < 16; i++) b_up[i] = 0.01f * sinf((float)i);

    GgufBuf kv = {0}, ti = {0}, td = {0}, out = {0};
    uint64_t nkv = 0u, nt = 0u;
    int rc = 0;
    rc |= gb_kv_str(&kv, "general.architecture", "bert"); nkv++;
    rc |= gb_kv_u32(&kv, "bert.block_count", 1u); nkv++;
    rc |= gb_kv_u32(&kv, "bert.embedding_length", (uint32_t)H); nkv++;
    rc |= gb_kv_u32(&kv, "bert.attention.head_count", 2u); nkv++;
    rc |= gb_kv_u32(&kv, "bert.feed_forward_length", (uint32_t)FF); nkv++;
    rc |= gb_kv_u32(&kv, "bert.context_length", (uint32_t)MAXP); nkv++;
    rc |= g3_gb_kv_f32(&kv, "bert.attention.layer_norm_epsilon", 1e-12f); nkv++;
    rc |= gb_kv_u32(&kv, "bert.pooling_type", pooling_type); nkv++;
    rc |= gb_kv_u32(&kv, "tokenizer.ggml.padding_token_id", 0u); nkv++;
    rc |= gb_kv_u32(&kv, "tokenizer.ggml.unknown_token_id", 1u); nkv++;
    rc |= gb_kv_u32(&kv, "tokenizer.ggml.cls_token_id", 2u); nkv++;
    rc |= gb_kv_u32(&kv, "tokenizer.ggml.sep_token_id", 3u); nkv++;
    rc |= gb_kv_str_arr(&kv, "tokenizer.ggml.tokens", vocab, (size_t)V); nkv++;

    rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "token_embd.weight", V, H, tok_w);
    rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "position_embd.weight", MAXP, H, pos_w);
    rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "token_types.weight", 2, H, typ_w);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "token_embd_norm.weight", H, nw);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "token_embd_norm.bias", H, nb);
    rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "blk.0.attn_q.weight", H, H, wq);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.attn_q.bias", H, bq);
    rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "blk.0.attn_k.weight", H, H, wk);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.attn_k.bias", H, bk);
    rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "blk.0.attn_v.weight", H, H, wv);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.attn_v.bias", H, bv);
    rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "blk.0.attn_output.weight", H, H, wo);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.attn_output.bias", H, bo);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.attn_output_norm.weight", H, nw);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.attn_output_norm.bias", H, nb);
    rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "blk.0.ffn_up.weight", FF, H, w_up);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.ffn_up.bias", FF, b_up);
    rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "blk.0.ffn_down.weight", H, FF, w_dn);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.ffn_down.bias", H, b_dn);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.layer_output_norm.weight", H, nw);
    rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "blk.0.layer_output_norm.bias", H, nb);

    if (include_rerank_pooler) {
        Gate3BertHeadParams hp;
        for (int i = 0; i < 64; i++) hp.pooler_w[i] = 0.55f * sinf((float)(i + 1) * 0.37f);
        for (int i = 0; i < 8;  i++) hp.pooler_b[i] = 0.25f * cosf((float)(i + 2) * 0.49f);
        for (int i = 0; i < 8;  i++) hp.cls_w[i]    = 0.75f * sinf((float)(i + 3) * 0.61f);
        hp.cls_b[0] = -0.20f;
        rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "pooler.dense.weight", H, H, hp.pooler_w);
        rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "pooler.dense.bias", H, hp.pooler_b);
        rc |= g3_gb_ten2d_f32(&ti, &td, &nt, "cls.weight", 1, H, hp.cls_w);
        rc |= g3_gb_ten1d_f32(&ti, &td, &nt, "cls.bias", 1, hp.cls_b);
        if (out_head) *out_head = hp;
    }

    rc |= gb_bytes(&out, "GGUF", 4u);
    rc |= gb_u32(&out, 3u);
    rc |= gb_u64(&out, nt);
    rc |= gb_u64(&out, nkv);
    rc |= gb_bytes(&out, kv.buf, kv.len);
    rc |= gb_bytes(&out, ti.buf, ti.len);
    g3_gb_pad32(&out);
    rc |= gb_bytes(&out, td.buf, td.len);

    bool ok = false;
    if (rc == 0) {
        FILE *fp = fopen(path, "wb");
        if (fp) {
            ok = (fwrite(out.buf, 1u, out.len, fp) == out.len);
            fclose(fp);
        }
    }
    free(kv.buf); free(ti.buf); free(td.buf); free(out.buf);
    return ok ? 0 : -1;
}

typedef struct {
    E2eFactoryCtx base;
    _Atomic int   bert_embed_tok_null_verified;
} Gate3FactoryCtx;

static int g3_load_backend(const TriPiCatalogModelSpec *spec,
                           void *dev_handle,
                           TriPiModelRuntime *rt,
                           uint64_t *out_actual_bytes,
                           char *err_buf, size_t err_cap,
                           void *user) {
    Gate3FactoryCtx *gfc = (Gate3FactoryCtx *)user;
    if (spec->role == TRIPI_MODEL_ROLE_EMBED) {
        int rc = tripi_server_p4_factory_load_embed(spec, NULL, rt, out_actual_bytes, err_buf, err_cap);
        if (rc == 0 && rt->tok == NULL && rt->bert_enc != NULL &&
            tripi_bert_enc_vocab(rt->bert_enc) != NULL) {
            atomic_fetch_add(&gfc->bert_embed_tok_null_verified, 1);
        }
        return rc;
    }
    if (spec->role == TRIPI_MODEL_ROLE_RERANK) {
        return tripi_server_p4_factory_load_rerank(spec, rt, out_actual_bytes, err_buf, err_cap);
    }
    return e2e_load_backend(spec, dev_handle, rt, out_actual_bytes, err_buf, err_cap, &gfc->base);
}

static void g3_destroy_aux(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    (void)spec; (void)user;
    tripi_server_p4_factory_destroy_embed_rerank(rt);
}

static void g3_destroy_engine(const TriPiCatalogModelSpec *spec, TriPiModelRuntime *rt, void *user) {
    Gate3FactoryCtx *gfc = (Gate3FactoryCtx *)user;
    if (spec && (spec->role == TRIPI_MODEL_ROLE_EMBED || spec->role == TRIPI_MODEL_ROLE_RERANK)) return;
    e2e_destroy_engine(spec, rt, &gfc->base);
}

static bool g3_extract_vec_and_check_l2(const TriPiJson *jarr, float out_vec[8]) {
    if (!jarr || jarr->type != TRIPI_JSON_ARRAY || jarr->v.arr.len != 8u) return false;
    double ss = 0.0;
    for (size_t i = 0u; i < 8u; i++) {
        const TriPiJson *el = jarr->v.arr.items[i];
        if (!el || el->type != TRIPI_JSON_NUMBER || !isfinite(el->v.num)) return false;
        out_vec[i] = (float)el->v.num;
        ss += el->v.num * el->v.num;
    }
    return isfinite(ss) && fabs(sqrt(ss) - 1.0) < 1e-4;
}

static void run_p4_gate3_bert_gguf_e2e_suite(const char *workdir, const char *qwen_gguf_path) {
    printf("  [Suite L] Gate 3 real BERT GGUF text embeddings (tok_opt==NULL) & pooler.dense+tanh rerank E2E...\n");
    char bert_emb_path[512], bert_rr_path[512], cat_path[512];
    snprintf(bert_emb_path, sizeof(bert_emb_path), "%s/gate3_bert_embed.gguf",  workdir);
    snprintf(bert_rr_path,  sizeof(bert_rr_path),  "%s/gate3_bert_rerank.gguf", workdir);
    snprintf(cat_path,      sizeof(cat_path),      "%s/gate3_models.json",      workdir);

    Gate3BertHeadParams hp;
    memset(&hp, 0, sizeof(hp));
    REQUIRE(write_synthetic_bert_gguf(bert_emb_path, 2u, false, NULL) == 0,
            "Suite L write BERT CLS embed GGUF");
    REQUIRE(write_synthetic_bert_gguf(bert_rr_path, 4u, true, &hp) == 0,
            "Suite L write BERT RANK pooler rerank GGUF");

    FILE *cfp = fopen(cat_path, "wb");
    REQUIRE(cfp != NULL, "Suite L open catalog");
    fprintf(cfp,
        "{\n"
        "  \"ram_budget_bytes\": 1073741824,\n"
        "  \"models\": [\n"
        "    {\"id\":\"g3-chat\",\"model_path\":\"%s\",\"role\":\"chat\",\"resident_bytes\":33554432,\"preload\":true,\"device_policy\":\"cpu\"},\n"
        "    {\"id\":\"g3-bge-small\",\"model_path\":\"%s\",\"role\":\"embed\",\"resident_bytes\":16777216,\"preload\":true,\"device_policy\":\"cpu\"},\n"
        "    {\"id\":\"g3-minilm-rr\",\"model_path\":\"%s\",\"role\":\"rerank\",\"resident_bytes\":16777216,\"preload\":true,\"device_policy\":\"cpu\"}\n"
        "  ]\n"
        "}\n",
        qwen_gguf_path, bert_emb_path, bert_rr_path);
    fclose(cfp);

    Gate3FactoryCtx gfc;
    memset(&gfc, 0, sizeof(gfc));
    snprintf(gfc.base.gguf_path, sizeof(gfc.base.gguf_path), "%s", qwen_gguf_path);
    TriPiServerBackendFactory bf = {
        .load_backend   = g3_load_backend,
        .destroy_aux    = g3_destroy_aux,
        .destroy_engine = g3_destroy_engine,
        .user           = &gfc,
    };

    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.models_catalog_path = cat_path;
    cfg.backend_factory     = &bf;

    TriPiServerApp *app = NULL;
    uint16_t port = 0u;
    char err[256] = {0};
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Suite L init: %s", err);
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Suite L bind: %s", err);
    CHECK(atomic_load(&gfc.bert_embed_tok_null_verified) == 1,
          "Suite L verified production BERT embedder loaded with tok_opt==NULL and GGUF BertVocab");

    /* Compute independent reference embeddings directly from bert_emb_path */
    TriPiBertEncoder *ref_emb_enc = tripi_bert_enc_open_gguf(bert_emb_path, err, sizeof(err));
    REQUIRE(ref_emb_enc != NULL && tripi_bert_enc_vocab(ref_emb_enc) != NULL,
            "Suite L open ref BERT embedder: %s", err);
    float ref_v0[8], ref_v1[8];
    {
        TriPiBertPreparedSeq s0, s1;
        REQUIRE(tripi_bert_tokenize_and_prepare(tripi_bert_enc_config(ref_emb_enc),
                                                tripi_bert_enc_vocab(ref_emb_enc),
                                                "hello world", 11u, NULL, 0u, 16, 0, &s0,
                                                err, sizeof(err)) == TRIPI_BERT_OK,
                "Suite L ref prepare hello world");
        REQUIRE(tripi_bert_enc_forward(ref_emb_enc, &s0, TRIPI_BERT_POOL_CLS, true,
                                       NULL, NULL, ref_v0, err, sizeof(err)) == TRIPI_BERT_OK,
                "Suite L ref forward hello world");
        tripi_bert_prepared_free(&s0);

        REQUIRE(tripi_bert_tokenize_and_prepare(tripi_bert_enc_config(ref_emb_enc),
                                                tripi_bert_enc_vocab(ref_emb_enc),
                                                "goodbye world", 13u, NULL, 0u, 16, 0, &s1,
                                                err, sizeof(err)) == TRIPI_BERT_OK,
                "Suite L ref prepare goodbye world");
        REQUIRE(tripi_bert_enc_forward(ref_emb_enc, &s1, TRIPI_BERT_POOL_CLS, true,
                                       NULL, NULL, ref_v1, err, sizeof(err)) == TRIPI_BERT_OK,
                "Suite L ref forward goodbye world");
        tripi_bert_prepared_free(&s1);
    }
    tripi_bert_enc_destroy(ref_emb_enc);

    HttpResp r;
    float oai_v0[8] = {0}, oai_v1[8] = {0};

    /* L1. POST /v1/embeddings with TEXT array against real BERT encoder (tok_opt == NULL) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/embeddings", NULL,
                           "{\"model\":\"g3-bge-small\",\"input\":[\"hello world\",\"goodbye world\"]}",
                           &r) == 0 && r.status == 200,
          "L1 POST /v1/embeddings BERT text array -> 200 (got %d body=%s)",
          r.status, r.body ? r.body : "");
    if (r.status == 200 && r.body) {
        TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        const TriPiJson *jdata = jr ? tripi_json_get(jr, "data") : NULL;
        CHECK(jdata && jdata->type == TRIPI_JSON_ARRAY && jdata->v.arr.len == 2u,
              "L1 /v1/embeddings returned 2 embedding entries");
        if (jdata && jdata->type == TRIPI_JSON_ARRAY && jdata->v.arr.len == 2u) {
            CHECK(g3_extract_vec_and_check_l2(tripi_json_get(jdata->v.arr.items[0], "embedding"), oai_v0),
                  "L1 /v1/embeddings[0] finite L2-normalized 8-dim vector");
            CHECK(g3_extract_vec_and_check_l2(tripi_json_get(jdata->v.arr.items[1], "embedding"), oai_v1),
                  "L1 /v1/embeddings[1] finite L2-normalized 8-dim vector");
            double max_d0 = 0.0, max_d1 = 0.0, diff_01 = 0.0;
            for (int i = 0; i < 8; i++) {
                double d0 = fabs((double)oai_v0[i] - (double)ref_v0[i]);
                double d1 = fabs((double)oai_v1[i] - (double)ref_v1[i]);
                double dv = fabs((double)oai_v0[i] - (double)oai_v1[i]);
                if (d0 > max_d0) max_d0 = d0;
                if (d1 > max_d1) max_d1 = d1;
                if (dv > diff_01) diff_01 = dv;
            }
            CHECK(max_d0 < 1e-5 && max_d1 < 1e-5,
                  "L1 /v1/embeddings matches direct BERT CLS forward (err0=%.3e err1=%.3e)", max_d0, max_d1);
            CHECK(diff_01 > 1e-3, "L1 hello world vs goodbye world produce distinct embeddings (diff=%.3e)", diff_01);
        }
        tripi_json_free(jr);
    }
    http_resp_free(&r);

    /* L2. POST /api/embed with TEXT array against real BERT encoder (tok_opt == NULL) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/embed", NULL,
                           "{\"model\":\"g3-bge-small\",\"input\":[\"hello world\",\"goodbye world\"]}",
                           &r) == 0 && r.status == 200,
          "L2 POST /api/embed BERT text array -> 200 (got %d body=%s)",
          r.status, r.body ? r.body : "");
    if (r.status == 200 && r.body) {
        TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        const TriPiJson *jembs = jr ? tripi_json_get(jr, "embeddings") : NULL;
        CHECK(jembs && jembs->type == TRIPI_JSON_ARRAY && jembs->v.arr.len == 2u,
              "L2 /api/embed returned 2 embeddings");
        if (jembs && jembs->type == TRIPI_JSON_ARRAY && jembs->v.arr.len == 2u) {
            float ol_v0[8] = {0}, ol_v1[8] = {0};
            CHECK(g3_extract_vec_and_check_l2(jembs->v.arr.items[0], ol_v0),
                  "L2 /api/embed[0] finite L2-normalized 8-dim vector");
            CHECK(g3_extract_vec_and_check_l2(jembs->v.arr.items[1], ol_v1),
                  "L2 /api/embed[1] finite L2-normalized 8-dim vector");
            double max_d = 0.0;
            for (int i = 0; i < 8; i++) {
                double d0 = fabs((double)ol_v0[i] - (double)oai_v0[i]);
                double d1 = fabs((double)ol_v1[i] - (double)oai_v1[i]);
                if (d0 > max_d) max_d = d0;
                if (d1 > max_d) max_d = d1;
            }
            CHECK(max_d < 1e-5, "L2 /api/embed vectors match /v1/embeddings (max_diff=%.3e)", max_d);
        }
        tripi_json_free(jr);
    }
    http_resp_free(&r);

    /* L3. POST /api/embeddings (legacy single prompt) + empty/truncate error checks */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/embeddings", NULL,
                           "{\"model\":\"g3-bge-small\",\"prompt\":\"hello world\"}",
                           &r) == 0 && r.status == 200,
          "L3 POST /api/embeddings BERT single text -> 200 (got %d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/embeddings", NULL,
                           "{\"model\":\"g3-bge-small\",\"input\":[\"\"]}",
                           &r) == 0 && r.status == 400,
          "L3 empty text rejected cleanly 400 (got %d)", r.status);
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/api/embed", NULL,
                           "{\"model\":\"g3-bge-small\","
                           "\"input\":\"hello world goodbye hello world goodbye hello world goodbye "
                           "hello world goodbye hello world goodbye\",\"truncate\":false}",
                           &r) == 0 && r.status == 400,
          "L3 truncate=false oversized BERT text rejected cleanly 400 (got %d)", r.status);
    http_resp_free(&r);

    /* L4. POST /v1/rerank via real production tripi_server_p4_factory_load_rerank with pooler.dense + tanh() */
    TriPiBertEncoder *ref_rr_enc = tripi_bert_enc_open_gguf(bert_rr_path, err, sizeof(err));
    REQUIRE(ref_rr_enc != NULL && tripi_bert_enc_vocab(ref_rr_enc) != NULL,
            "Suite L open ref BERT reranker: %s", err);
    const char *rr_q = "capital of france";
    const char *rr_docs[2] = { "paris is capital of france", "berlin is capital of germany" };
    double ref_rr_scores[2] = { 0.0, 0.0 };
    for (int d = 0; d < 2; d++) {
        TriPiBertPreparedSeq pseq;
        REQUIRE(tripi_bert_tokenize_and_prepare(tripi_bert_enc_config(ref_rr_enc),
                                                tripi_bert_enc_vocab(ref_rr_enc),
                                                rr_q, strlen(rr_q), rr_docs[d], strlen(rr_docs[d]),
                                                16, 0, &pseq, err, sizeof(err)) == TRIPI_BERT_OK,
                "Suite L ref rerank prepare doc %d", d);
        float h_cls[8];
        REQUIRE(tripi_bert_enc_forward(ref_rr_enc, &pseq, TRIPI_BERT_POOL_CLS, false,
                                       NULL, NULL, h_cls, err, sizeof(err)) == TRIPI_BERT_OK,
                "Suite L ref rerank forward doc %d", d);
        tripi_bert_prepared_free(&pseq);

        double logit = (double)hp.cls_b[0];
        for (int i = 0; i < 8; i++) {
            double acc = (double)hp.pooler_b[i];
            for (int j = 0; j < 8; j++) acc += (double)hp.pooler_w[i * 8 + j] * (double)h_cls[j];
            logit += (double)hp.cls_w[i] * (double)tanhf((float)acc);
        }
        ref_rr_scores[d] = 1.0 / (1.0 + exp(-logit));
    }
    tripi_bert_enc_destroy(ref_rr_enc);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/rerank", NULL,
                           "{\"model\":\"g3-minilm-rr\",\"query\":\"capital of france\","
                           "\"documents\":[\"paris is capital of france\",\"berlin is capital of germany\"]}",
                           &r) == 0 && r.status == 200,
          "L4 POST /v1/rerank production pooler.dense GGUF -> 200 (got %d body=%s)",
          r.status, r.body ? r.body : "");
    if (r.status == 200 && r.body) {
        TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        const TriPiJson *jres = jr ? tripi_json_get(jr, "results") : NULL;
        CHECK(jres && jres->type == TRIPI_JSON_ARRAY && jres->v.arr.len == 2u,
              "L4 /v1/rerank returned 2 scored results");
        if (jres && jres->type == TRIPI_JSON_ARRAY && jres->v.arr.len == 2u) {
            for (size_t k = 0u; k < 2u; k++) {
                const TriPiJson *it = jres->v.arr.items[k];
                int64_t idx = -1;
                const TriPiJson *jsc = tripi_json_get(it, "relevance_score");
                CHECK(tripi_json_as_i64_exact(tripi_json_get(it, "index"), &idx) &&
                      (idx == 0 || idx == 1) && jsc && jsc->type == TRIPI_JSON_NUMBER &&
                      isfinite(jsc->v.num),
                      "L4 result[%zu] valid index & finite score", k);
                if ((idx == 0 || idx == 1) && jsc && jsc->type == TRIPI_JSON_NUMBER) {
                    CHECK(fabs(jsc->v.num - ref_rr_scores[idx]) < 1e-6,
                          "L4 /v1/rerank doc %lld score %.12f != manual pooler.dense+tanh %.12f",
                          (long long)idx, jsc->v.num, ref_rr_scores[idx]);
                }
            }
        }
        tripi_json_free(jr);
    }
    http_resp_free(&r);

    CHECK(tripi_server_app_shutdown(app) == 0, "Suite L graceful shutdown");
    printf("  [PASS] Suite L Gate 3 real BERT GGUF text embeddings (tok_opt==NULL) & pooler.dense+tanh rerank\n");
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);

    char owned_dir[256] = {0};
    const char *workdir = NULL;
    if (argc > 1 && argv[1] && argv[1][0]) {
        workdir = argv[1];
    } else {
        const char *tmp = getenv("TMPDIR");
        snprintf(owned_dir, sizeof(owned_dir), "%s/tripi-server-e2e-run.XXXXXX",
                 (tmp && tmp[0]) ? tmp : "/tmp");
        workdir = mkdtemp(owned_dir);
        if (!workdir) {
            fprintf(stderr, "FATAL: mkdtemp failed: %s\n", strerror(errno));
            return 2;
        }
    }

    char gguf_path[512];
    snprintf(gguf_path, sizeof(gguf_path), "%s/syn_qwen35.gguf", workdir);
    if (write_synthetic_qwen_gguf(gguf_path) != 0) {
        fprintf(stderr, "FATAL: failed to write synthetic GGUF tokenizer at %s\n", gguf_path);
        if (owned_dir[0]) rm_rf(owned_dir);
        return 2;
    }

    run_plaintext_e2e_suite(gguf_path);
    run_tls_e2e_suite(workdir, gguf_path);
    run_phase1_security_e2e_suite(gguf_path);
    run_phase3a_multimodel_device_lease_e2e_suite(gguf_path);
    run_p10b_mkkv_attn_sculpt_e2e_suite(gguf_path);
    run_p4b_default_off_gate_suite(gguf_path);
    run_p4b_files_batches_webui_suite(workdir, gguf_path);
    run_p4b_embed_rerank_migrate_kv_suite(workdir, gguf_path);
    run_p4b_media_pdf_suite(workdir, gguf_path);
    run_p4b_ollama_hub_suite(workdir, gguf_path);
    run_p4b_scoped_recall_episodic_mcp_suite(workdir, gguf_path);
    run_p4_gate3_bert_gguf_e2e_suite(workdir, gguf_path);

    if (owned_dir[0]) rm_rf(owned_dir);

    int passed = atomic_load(&g_pass);
    int failed = atomic_load(&g_fail);
    printf("test_server_e2e_unit: %d passed, %d failed\n", passed, failed);
    if (failed == 0) {
        printf("ALL PASS\n");
        return 0;
    }
    return 1;
}
