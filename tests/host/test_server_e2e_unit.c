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
#include "tripi_anima_dit.h"
#include "tripi_audio.h"
#include "tripi_ckpt_transfer.h"
#include "tripi_detect.h"
#include "tripi_engine_c.h"
#include "tripi_engine_priv.h"
#include "tripi_v4_families.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_hybrid_cache.h"
#include "tripi_qwen4_mhsp.h"
#include "tripi_ideogram4.h"
#include "tripi_image_edit.h"
#include "tripi_json.h"
#include "tripi_kokoro.h"
#include "tripi_lora.h"
#include "tripi_time.h"
#include "tripi_mkkv.h"
#include "tripi_mm.h"
#include "tripi_model_manager.h"
#include "tripi_png.h"
#include "tripi_server_app.h"
#include "tripi_tls.h"
#include "tripi_tokenizer.h"
#include "tripi_video_gen.h"
#include "tripi_wan21.h"
#include "tripi_whisper.h"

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
    /* Suite 3 MHSP v3 multimodal + M-RoPE leak detection state */
    _Atomic bool     mrope_active;
    int32_t          mrope_delta;
    int32_t          mhsp_tok_hist[256];
    int              mhsp_n_pos;
} SynBackend;

static _Atomic int  g_e2e_set_mrope_calls    = 0;
static _Atomic int  g_e2e_clear_mrope_calls  = 0;
static _Atomic int  g_e2e_text_saw_mrope     = 0;
static _Atomic bool g_e2e_enable_mm_stubs    = false;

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
TriPiEngine *tripi_engine_create_ex(const TriPiEngineConfig *cfg,
                                    const TriPiEnginePhaseThreads *phase_opt) {
    (void)cfg;
    (void)phase_opt;
    return NULL;
}
int tripi_engine_set_phase_threads(TriPiEngine *eng, int prefill_threads, int decode_threads) {
    if (!eng || prefill_threads < 0 || decode_threads < 0 ||
        prefill_threads > TRIPI_PHASE_THREADS_MAX || decode_threads > TRIPI_PHASE_THREADS_MAX) {
        return -1;
    }
    TriPiCfgSource spf = prefill_threads > 0 ? TRIPI_CFG_SRC_EXPLICIT : TRIPI_CFG_SRC_DEFAULT;
    TriPiCfgSource sdc = decode_threads  > 0 ? TRIPI_CFG_SRC_EXPLICIT : TRIPI_CFG_SRC_DEFAULT;
    atomic_store_explicit(&eng->phase_thr_packed,
                          tripi_eng_pack_phase_thr(prefill_threads, decode_threads, spf, sdc),
                          memory_order_release);
    eng->resolved_cfg.model.prefill_threads = prefill_threads > 0 ? prefill_threads : eng->cfg.n_threads;
    eng->resolved_cfg.model.decode_threads  = decode_threads  > 0 ? decode_threads  : eng->cfg.n_threads;
    return 0;
}
void tripi_engine_get_phase_threads(const TriPiEngine *eng, int *out_pf, int *out_dec) {
    int base = (eng && eng->cfg.n_threads > 0) ? eng->cfg.n_threads : 1;
    int ov_pf = 0, ov_dec = 0;
    if (eng) {
        tripi_eng_unpack_phase_thr(atomic_load_explicit(&eng->phase_thr_packed, memory_order_acquire),
                                   &ov_pf, &ov_dec, NULL, NULL);
    }
    if (out_pf)  *out_pf  = eng ? (ov_pf  > 0 ? ov_pf  : base) : 0;
    if (out_dec) *out_dec = eng ? (ov_dec > 0 ? ov_dec : base) : 0;
}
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
        sb->mhsp_n_pos    = 0;
    }
    if (!embeds_opt && atomic_load(&sb->mrope_active) && pos0 == 0) {
        atomic_fetch_add(&g_e2e_text_saw_mrope, 1);
    }
    if (pos0 >= 0 && pos0 + n <= 256) {
        memcpy(sb->mhsp_tok_hist + pos0, ids, (size_t)n * sizeof(int32_t));
        sb->mhsp_n_pos = pos0 + n;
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

/* Hybrid-state CHSP / MHSP engine seam stubs (supports valid v1 capture/validate/restore) */
static void syn_wr_u16_le(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu); }
static void syn_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

size_t  tripi_engine_nh_chsp_size_ex(const struct TriPiEngine *e, TriPiHybridRecurrentQuant rq, size_t pc, size_t lp) {
    (void)pc; (void)lp;
    if (!e || !e->ops_ctx) return 0u;
    if (rq != TRIPI_HYBRID_RECURRENT_FP32 &&
        rq != TRIPI_HYBRID_RECURRENT_INT8_G32 &&
        rq != TRIPI_HYBRID_RECURRENT_BF16) return 0u;
    return 210u + 64u;
}
size_t  tripi_engine_nh_chsp_size(const struct TriPiEngine *e, size_t pc, size_t lp) {
    return tripi_engine_nh_chsp_size_ex(e, TRIPI_HYBRID_RECURRENT_FP32, pc, lp);
}
int     tripi_engine_nh_chsp_serialize_ex(const struct TriPiEngine *e, TriPiHybridRecurrentQuant rq, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], const uint8_t p[32], const char *pc, const char *lp, uint8_t *o, size_t c, size_t *ol, char *er, size_t ec) {
    (void)pc; (void)lp;
    if (er && ec > 0u) er[0] = '\0';
    if (!e || !e->ops_ctx || !m || !t || !a || !p || !o || c < 210u + 64u) return -1;
    if (rq != TRIPI_HYBRID_RECURRENT_FP32 &&
        rq != TRIPI_HYBRID_RECURRENT_INT8_G32 &&
        rq != TRIPI_HYBRID_RECURRENT_BF16) return -1;
    const SynBackend *sb = (const SynBackend *)e->ops_ctx;
    memset(o, 0, 210u + 64u);
    memcpy(o, "CHSP", 4u);
    syn_wr_u16_le(o + 4u, tripi_hybrid_recurrent_version(rq));
    syn_wr_u16_le(o + 6u, tripi_hybrid_recurrent_flags(rq));
    syn_wr_u32_le(o + 8u, 210u);
    syn_wr_u32_le(o + 12u, 64u);
    syn_wr_u32_le(o + 16u, (uint32_t)(sb->live.n_pos > 0 ? sb->live.n_pos : 0));
    syn_wr_u32_le(o + 20u, (uint32_t)e->info.tmax);
    memcpy(o + 24u, m, 32u);
    memcpy(o + 56u, t, 32u);
    memcpy(o + 88u, a, 32u);
    memcpy(o + 120u, p, 32u);
    o[152u + 52u] = 1u;
    o[152u + 53u] = 1u;
    if (ol) *ol = 210u + 64u;
    return 0;
}
int     tripi_engine_nh_chsp_serialize(const struct TriPiEngine *e, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], const uint8_t p[32], const char *pc, const char *lp, uint8_t *o, size_t c, size_t *ol) {
    return tripi_engine_nh_chsp_serialize_ex(e, TRIPI_HYBRID_RECURRENT_FP32, m, t, a, p, pc, lp, o, c, ol, NULL, 0u);
}
int     tripi_engine_nh_chsp_validate(const struct TriPiEngine *e, const uint8_t *b, size_t l, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], char *er, size_t ec) {
    if (!e || !b || l < TRIPI_HYBRID_ENVELOPE_BYTES || !m || !t || !a) return -1;
    TriPiHybridEnvelope env;
    if (tripi_hybrid_envelope_parse(b, l, &env, er, ec) != TRIPI_HYBRID_OK) return -1;
    if (env.family != TRIPI_HYBRID_FAMILY_CASCADE) return -1;
    if (memcmp(env.model_fingerprint, m, 32u) != 0 ||
        memcmp(env.tokenizer_fingerprint, t, 32u) != 0 ||
        memcmp(env.adapter_fingerprint, a, 32u) != 0) return -1;
    if (env.header_bytes < 210u || b[152u + 53u] != 1u) {
        if (er && ec > 0u) snprintf(er, ec, "CHSP last_hidden_valid must be 1");
        return -1;
    }
    if (env.payload_bytes >= 4u &&
        b[env.header_bytes] == 0xDEu && b[env.header_bytes + 1u] == 0xADu &&
        b[env.header_bytes + 2u] == 0xBEu && b[env.header_bytes + 3u] == 0xEFu) {
        if (er && ec > 0u) snprintf(er, ec, "CHSP payload failed family codec validation (non-finite/poisoned KV)");
        return -1;
    }
    return 0;
}
int     tripi_engine_nh_chsp_restore(struct TriPiEngine *e, const uint8_t *b, size_t l, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], char *er, size_t ec) {
    if (tripi_engine_nh_chsp_validate(e, b, l, m, t, a, er, ec) != 0) return -1;
    TriPiHybridEnvelope env;
    if (tripi_hybrid_envelope_parse(b, l, &env, er, ec) != TRIPI_HYBRID_OK) return -1;
    SynBackend *sb = (SynBackend *)e->ops_ctx;
    if (!sb) return -1;
    sb->live.n_pos = (int32_t)env.n_pos;
    return 0;
}
void    tripi_engine_nh_chsp_reset(struct TriPiEngine *e) {
    if (e && e->ops_ctx) ((SynBackend *)e->ops_ctx)->live.n_pos = 0;
}
int32_t tripi_engine_nh_chsp_pos(const struct TriPiEngine *e) {
    return (e && e->ops_ctx) ? ((const SynBackend *)e->ops_ctx)->live.n_pos : 0;
}
size_t  tripi_engine_q4_mhsp_size_ex(struct TriPiEngine *e, int n, TriPiHybridRecurrentQuant rq) {
    (void)n;
    if (!e || !e->ops_ctx) return 0u;
    const SynBackend *sb = (const SynBackend *)e->ops_ctx;
    if (atomic_load(&sb->mrope_active)) return 0u;
    if (rq != TRIPI_HYBRID_RECURRENT_FP32 &&
        rq != TRIPI_HYBRID_RECURRENT_INT8_G32 &&
        rq != TRIPI_HYBRID_RECURRENT_BF16) return 0u;
    return 228u + 64u;
}
size_t  tripi_engine_q4_mhsp_size(struct TriPiEngine *e, int n) {
    return tripi_engine_q4_mhsp_size_ex(e, n, TRIPI_HYBRID_RECURRENT_FP32);
}
int     tripi_engine_q4_mhsp_serialize_ex(struct TriPiEngine *e, int n, TriPiHybridRecurrentQuant rq, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], const uint8_t p[32], uint8_t *o, size_t c, size_t *ol, char *er, size_t ec) {
    if (er && ec > 0u) er[0] = '\0';
    if (!e || !e->ops_ctx || !m || !t || !a || !p || !o || c < 228u + 64u) return -1;
    const SynBackend *sb = (const SynBackend *)e->ops_ctx;
    if (atomic_load(&sb->mrope_active)) {
        if (er && ec > 0u) snprintf(er, ec, "stale M-RoPE active during text-only MHSP v1/v2 capture");
        return -1;
    }
    if (rq != TRIPI_HYBRID_RECURRENT_FP32 &&
        rq != TRIPI_HYBRID_RECURRENT_INT8_G32 &&
        rq != TRIPI_HYBRID_RECURRENT_BF16) return -1;
    memset(o, 0, 228u + 64u);
    memcpy(o, "MHSP", 4u);
    syn_wr_u16_le(o + 4u, tripi_hybrid_recurrent_version(rq));
    syn_wr_u16_le(o + 6u, tripi_hybrid_recurrent_flags(rq));
    syn_wr_u32_le(o + 8u, 228u);
    syn_wr_u32_le(o + 12u, 64u);
    syn_wr_u32_le(o + 16u, (uint32_t)(n > 0 ? n : 0));
    syn_wr_u32_le(o + 20u, (uint32_t)e->info.tmax);
    memcpy(o + 24u, m, 32u);
    memcpy(o + 56u, t, 32u);
    memcpy(o + 88u, a, 32u);
    memcpy(o + 120u, p, 32u);
    o[152u + 72u] = 1u;
    if (ol) *ol = 228u + 64u;
    return 0;
}
int     tripi_engine_q4_mhsp_serialize(struct TriPiEngine *e, int n, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], const uint8_t p[32], uint8_t *o, size_t c, size_t *ol) {
    return tripi_engine_q4_mhsp_serialize_ex(e, n, TRIPI_HYBRID_RECURRENT_FP32, m, t, a, p, o, c, ol, NULL, 0u);
}
int     tripi_engine_q4_mhsp_validate(struct TriPiEngine *e, const uint8_t *b, size_t l, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], char *er, size_t ec) {
    if (!e || !b || l < TRIPI_HYBRID_ENVELOPE_BYTES || !m || !t || !a) return -1;
    TriPiHybridEnvelope env;
    if (tripi_hybrid_envelope_parse(b, l, &env, er, ec) != TRIPI_HYBRID_OK) return -1;
    if (env.family != TRIPI_HYBRID_FAMILY_QWEN4) return -1;
    if (memcmp(env.model_fingerprint, m, 32u) != 0 ||
        memcmp(env.tokenizer_fingerprint, t, 32u) != 0 ||
        memcmp(env.adapter_fingerprint, a, 32u) != 0) return -1;
    if (env.payload_bytes >= 4u &&
        b[env.header_bytes] == 0xDEu && b[env.header_bytes + 1u] == 0xADu &&
        b[env.header_bytes + 2u] == 0xBEu && b[env.header_bytes + 3u] == 0xEFu) {
        if (er && ec > 0u) snprintf(er, ec, "MHSP payload failed family codec validation (non-finite/poisoned KV)");
        return -1;
    }
    return 0;
}
int     tripi_engine_q4_mhsp_restore(struct TriPiEngine *e, const uint8_t *b, size_t l, const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], int *on, char *er, size_t ec) {
    if (tripi_engine_q4_mhsp_validate(e, b, l, m, t, a, er, ec) != 0) return -1;
    TriPiHybridEnvelope env;
    if (tripi_hybrid_envelope_parse(b, l, &env, er, ec) != TRIPI_HYBRID_OK) return -1;
    SynBackend *sb = (SynBackend *)e->ops_ctx;
    if (!sb) return -1;
    sb->live.n_pos = (int32_t)env.n_pos;
    if (on) *on = (int)env.n_pos;
    return 0;
}
void    tripi_engine_q4_mhsp_reset_slot(struct TriPiEngine *e) {
    if (e && e->ops_ctx) {
        SynBackend *sb = (SynBackend *)e->ops_ctx;
        sb->live.n_pos = 0;
        sb->mhsp_n_pos = 0;
    }
}
int     tripi_engine_set_mrope(struct TriPiEngine *e, const int32_t *pos_3xn, int n_pos, int rope_delta, const int32_t sec[3]) {
    (void)pos_3xn; (void)n_pos; (void)sec;
    if (!e || !e->ops_ctx) return -1;
    SynBackend *sb = (SynBackend *)e->ops_ctx;
    atomic_store(&sb->mrope_active, true);
    sb->mrope_delta = rope_delta;
    atomic_fetch_add(&g_e2e_set_mrope_calls, 1);
    return 0;
}
void    tripi_engine_clear_mrope(struct TriPiEngine *e) {
    if (!e || !e->ops_ctx) return;
    SynBackend *sb = (SynBackend *)e->ops_ctx;
    atomic_store(&sb->mrope_active, false);
    sb->mrope_delta = 0;
    atomic_fetch_add(&g_e2e_clear_mrope_calls, 1);
}
size_t  tripi_engine_q4_mhsp_size_v3(struct TriPiEngine *e, int n, TriPiHybridRecurrentQuant rq, const TriPiHybridMmMeta *mm_ext) {
    if (!e || !e->ops_ctx || !mm_ext || n <= 0 || n > 256) return 0u;
    if (rq != TRIPI_HYBRID_RECURRENT_FP32 &&
        rq != TRIPI_HYBRID_RECURRENT_INT8_G32 &&
        rq != TRIPI_HYBRID_RECURRENT_BF16) return 0u;
    return (size_t)TRIPI_HYBRID_MHSP_V3_HEADER_BYTES + (size_t)n * 4u + 64u;
}
int     tripi_engine_q4_mhsp_serialize_v3(struct TriPiEngine *e, int n, TriPiHybridRecurrentQuant rq,
                                          const TriPiHybridMmMeta *mm_ext,
                                          const uint8_t m[32], const uint8_t t[32], const uint8_t a[32], const uint8_t p[32],
                                          uint8_t *o, size_t c, size_t *ol, char *er, size_t ec) {
    if (er && ec > 0u) er[0] = '\0';
    size_t need = tripi_engine_q4_mhsp_size_v3(e, n, rq, mm_ext);
    if (need == 0u || !m || !t || !a || !p || !o || c < need) return -1;
    const SynBackend *sb = (const SynBackend *)e->ops_ctx;
    if (sb->mhsp_n_pos != n) {
        if (er && ec > 0u) snprintf(er, ec, "synthetic MHSP v3 tok_hist length mismatch");
        return -1;
    }
    memset(o, 0, need);
    memcpy(o, "MHSP", 4u);
    syn_wr_u16_le(o + 4u, TRIPI_HYBRID_VERSION_V3);
    syn_wr_u16_le(o + 6u, tripi_hybrid_recurrent_flags(rq));
    syn_wr_u32_le(o + 8u, TRIPI_HYBRID_MHSP_V3_HEADER_BYTES);
    syn_wr_u32_le(o + 12u, (uint32_t)(need - TRIPI_HYBRID_MHSP_V3_HEADER_BYTES));
    syn_wr_u32_le(o + 16u, (uint32_t)n);
    syn_wr_u32_le(o + 20u, (uint32_t)e->info.tmax);
    memcpy(o + 24u, m, 32u);
    memcpy(o + 56u, t, 32u);
    memcpy(o + 88u, a, 32u);
    memcpy(o + 120u, p, 32u);
    tripi_hybrid_mhsp_v3_write_mm_ext(mm_ext, o + 228u);
    for (int i = 0; i < n; i++) {
        syn_wr_u32_le(o + TRIPI_HYBRID_MHSP_V3_HEADER_BYTES + (size_t)i * 4u, (uint32_t)sb->mhsp_tok_hist[i]);
    }
    if (ol) *ol = need;
    return 0;
}
int     tripi_q4_mhsp_read_tok_hist(const uint8_t *page, size_t len, int32_t *out_ids,
                                    uint32_t cap, uint32_t *out_n_pos, char *err, size_t err_cap) {
    if (out_n_pos) *out_n_pos = 0u;
    if (!page || !out_ids) return -1;
    TriPiHybridEnvelope env;
    if (tripi_hybrid_envelope_parse(page, len, &env, err, err_cap) != TRIPI_HYBRID_OK) return -1;
    if (env.version != TRIPI_HYBRID_VERSION_V3 || env.n_pos > cap ||
        len < (size_t)env.header_bytes + (size_t)env.n_pos * 4u) return -1;
    const uint8_t *tp = page + env.header_bytes;
    uint8_t sha[32];
    TriPiSha256 sh;
    tripi_sha256_init(&sh);
    tripi_sha256_update(&sh, tp, (size_t)env.n_pos * 4u);
    tripi_sha256_final(&sh, sha);
    if (!tripi_hybrid_ct_eq32(sha, env.prefix_token_sha256)) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "tok_hist SHA-256 mismatch");
        return -1;
    }
    for (uint32_t i = 0u; i < env.n_pos; i++) {
        uint32_t v = (uint32_t)tp[i * 4u] | ((uint32_t)tp[i * 4u + 1u] << 8) |
                     ((uint32_t)tp[i * 4u + 2u] << 16) | ((uint32_t)tp[i * 4u + 3u] << 24);
        out_ids[i] = (int32_t)v;
    }
    if (out_n_pos) *out_n_pos = env.n_pos;
    return 0;
}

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

/* Image (ARM64-only Anima DiT) / Vision / Detect / LoRA CLI helper seam stubs.
 * Note: tripi_anima_text.c, tripi_anima_vae.c, and tripi_ideogram4.c are linked as REAL TUs! */
TriPiAnimaDit *tripi_anima_dit_load(const char *d, const TriPiAnimaGenConfig *c, char *e, size_t ec) { (void)d; (void)c; (void)e; (void)ec; return NULL; }
void tripi_anima_dit_free(TriPiAnimaDit *dit) { (void)dit; }
int  tripi_anima_dit_forward(TriPiAnimaDit *d, const float *li, int bs, int lh, int lw, float s, const float *ce, int cl, float *vo) { (void)d; (void)li; (void)bs; (void)lh; (void)lw; (void)s; (void)ce; (void)cl; (void)vo; return -1; }
int  tripi_anima_generate_png(const char *d, const TriPiAnimaGenConfig *c, uint8_t **o, size_t *ol, TriPiAnimaStats *s, char *e, size_t ec) { (void)d; (void)c; (void)o; (void)ol; (void)s; (void)e; (void)ec; return -1; }
TriPiDetector *tripi_detect_open(const char *w, const char *m, int H, char *e, size_t ec) { (void)w; (void)m; (void)H; (void)e; (void)ec; return NULL; }
void tripi_detect_close(TriPiDetector *det) { (void)det; }
int  tripi_detect_validate_text(const char *u, size_t l, char *e, size_t ec) { (void)u; (void)l; (void)e; (void)ec; return -1; }
int  tripi_detect_score_text(struct TriPiEngine *eng, const TriPiDetector *d, const char *t, size_t l, const char *p, TriPiDetectResult *o, char *e, size_t ec) { (void)eng; (void)d; (void)t; (void)l; (void)p; (void)o; (void)e; (void)ec; return -1; }
void tripi_detect_format_json(TriPiJsonBuf *jb, const TriPiDetectResult *res, bool inc) { (void)jb; (void)res; (void)inc; }
TriPiMmContext *tripi_mm_open(const char *p, const char *l, const char *s, int v, const char *vd, int nt, float gf, int gm, int vs, char *e, size_t ec) { (void)p; (void)l; (void)s; (void)v; (void)vd; (void)nt; (void)gf; (void)gm; (void)vs; (void)e; (void)ec; return NULL; }
void tripi_mm_close(TriPiMmContext *mm) { (void)mm; }
void tripi_mm_info(const TriPiMmContext *mm, TriPiMmInfo *out) { (void)mm; if (out) memset(out, 0, sizeof(*out)); }
bool tripi_mm_messages_have_media(const TriPiJson *jmsgs) {
    if (!atomic_load(&g_e2e_enable_mm_stubs)) return false;
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) return false;
    for (size_t i = 0u; i < jmsgs->v.arr.len; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        const TriPiJson *jc = (m && m->type == TRIPI_JSON_OBJECT) ? tripi_json_get(m, "content") : NULL;
        if (!jc || jc->type != TRIPI_JSON_ARRAY) continue;
        for (size_t k = 0u; k < jc->v.arr.len; k++) {
            const TriPiJson *it = jc->v.arr.items[k];
            const char *ty = (it && it->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(it, "type", "") : "";
            if (strcmp(ty, "image_url") == 0 || strcmp(ty, "input_image") == 0 ||
                strcmp(ty, "video_url") == 0 || strcmp(ty, "input_video") == 0) return true;
        }
    }
    return false;
}
int  tripi_mm_prepare_messages_ex(TriPiMmContext *mm, const TriPiJson *jm, int H, bool disable_cache, TriPiMmPrepared *o, char *e, size_t ec) {
    (void)disable_cache;
    if (!mm || !jm || jm->type != TRIPI_JSON_ARRAY || !o || H <= 0) {
        if (e && ec > 0u) snprintf(e, ec, "invalid mm prepare args");
        return -1;
    }
    memset(o, 0, sizeof(*o));
    const size_t nm = jm->v.arr.len;
    o->text_msgs = (TriPiChatMessage *)calloc(nm ? nm : 1u, sizeof(TriPiChatMessage));
    o->owned_strings = (char **)calloc(nm ? nm : 1u, sizeof(char *));
    if (!o->text_msgs || !o->owned_strings) return -1;
    int n_imgs = 0, n_vids = 0;
    for (size_t i = 0u; i < nm; i++) {
        const TriPiJson *m = jm->v.arr.items[i];
        const char *role = tripi_json_get_str(m, "role", "user");
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (jc && jc->type == TRIPI_JSON_STRING && jc->v.str.s) {
            o->text_msgs[i].role = role;
            o->text_msgs[i].content = jc->v.str.s;
        } else if (jc && jc->type == TRIPI_JSON_ARRAY) {
            TriPiJsonBuf sb;
            tripi_jb_init(&sb, 128u);
            int parts = 0;
            for (size_t k = 0u; k < jc->v.arr.len; k++) {
                const TriPiJson *it = jc->v.arr.items[k];
                const char *ty = tripi_json_get_str(it, "type", "");
                if (strcmp(ty, "image_url") == 0 || strcmp(ty, "input_image") == 0) {
                    const TriPiJson *iu = tripi_json_get(it, "image_url");
                    const char *url = (iu && iu->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(iu, "url", "") : "";
                    int idx = o->n_items++;
                    snprintf(o->markers[idx], sizeof(o->markers[idx]), "__TRIPI_MM_ITEM_%d__", idx);
                    o->item_n_frames[idx] = 1;
                    o->item_tok_counts[idx][0] = 4;
                    o->item_n_tiles[idx] = 1;
                    o->item_tile_tok_counts[idx][0] = 4;
                    o->item_tile_grid_h[idx][0] = 2;
                    o->item_tile_grid_w[idx][0] = 2;
                    if (strstr(url, "video/") != NULL || strstr(url, ".mp4") != NULL) {
                        o->item_is_video[idx] = true;
                        n_vids++;
                    } else {
                        n_imgs++;
                    }
                    if (parts > 0) tripi_jb_putc(&sb, '\n');
                    tripi_jb_puts(&sb, o->markers[idx]);
                    parts++;
                }
            }
            o->owned_strings[o->n_owned_strings++] = sb.buf;
            o->text_msgs[i].role = role;
            o->text_msgs[i].content = sb.buf ? sb.buf : "";
        }
    }
    o->n_messages     = (int)nm;
    o->has_media      = (o->n_items > 0);
    o->n_images       = n_imgs;
    o->n_video_frames = n_vids;
    o->proj_dim       = H;
    o->vis_arch       = 6;
    o->n_vis_tokens   = o->n_items * 4;
    if (o->n_vis_tokens > 0) {
        o->vis_embeds = (float *)calloc((size_t)o->n_vis_tokens * (size_t)H, sizeof(float));
    }
    memset(o->media_digest_v3, 0x5Au, 32u);
    tripi_sha256_hex(o->media_digest_v3, o->media_digest_v3_hex);
    o->has_media_digest_v3 = true;
    memcpy(o->media_digest, o->media_digest_v3_hex, 24u);
    o->media_digest[24] = '\0';
    return 0;
}
int  tripi_mm_prepare_messages(TriPiMmContext *mm, const TriPiJson *jm, int H, TriPiMmPrepared *o, char *e, size_t ec) {
    return tripi_mm_prepare_messages_ex(mm, jm, H, false, o, e, ec);
}
void tripi_mm_prepared_free(TriPiMmPrepared *prep) {
    if (!prep) return;
    for (int i = 0; i < prep->n_owned_strings; i++) free(prep->owned_strings[i]);
    free(prep->owned_strings);
    free(prep->text_msgs);
    free(prep->vis_embeds);
    memset(prep, 0, sizeof(*prep));
}
int  tripi_mm_splice_prompt_ex(const char *a, const TriPiGguf *g, const TriPiTokenizer *t,
                               const char *rp, size_t rl, const TriPiMmPrepared *p, int add_bos,
                               int H, int tm, int32_t **oi, float **oe, int32_t *on, char *e, size_t ec) {
    (void)a; (void)g; (void)p; (void)tm; (void)e; (void)ec;
    if (!t || !rp || rl == 0u || !oi || !oe || !on || H <= 0) return -1;
    int32_t *ids = NULL;
    int32_t n = tripi_tok_encode(t, rp, rl, add_bos >= 0 ? add_bos : 0, true, &ids);
    if (n <= 0 || !ids) { free(ids); return -1; }
    float *embs = (float *)calloc((size_t)n * (size_t)H, sizeof(float));
    if (!embs) { free(ids); return -1; }
    *oi = ids;
    *oe = embs;
    *on = n;
    return 0;
}
int  tripi_mm_splice_prompt(const char *a, const TriPiGguf *g, const TriPiTokenizer *t, const char *rp, size_t rl, const TriPiMmPrepared *p, int H, int tm, int32_t **oi, float **oe, int32_t *on, char *e, size_t ec) {
    return tripi_mm_splice_prompt_ex(a, g, t, rp, rl, p, -1, H, tm, oi, oe, on, e, ec);
}
bool tripi_mm_is_minicpm_gap_marker(const TriPiTokenizer *t, int32_t tok_id) {
    (void)t;
    /* In the synthetic byte-level GPT-2 vocab, token 10 is '\n' ("Ċ"). */
    return tok_id == 10;
}
int  tripi_mm_compute_canvas_mrope_ex(const TriPiTokenizer *t, const TriPiMmPrepared *p,
                                      const int32_t *ids, int32_t n,
                                      int32_t start_logical_pos, int32_t prefix_token_offset,
                                      int32_t **op, int32_t *od, int32_t *out_last_frame_end) {
    (void)t; (void)p; (void)ids; (void)start_logical_pos; (void)prefix_token_offset;
    if (n <= 0 || !op || !od) return -1;
    int32_t *mpos = (int32_t *)calloc(3u * (size_t)n, sizeof(int32_t));
    if (!mpos) return -1;
    *op = mpos;
    *od = (n >= 58) ? -58 : -(n - 1);
    if (out_last_frame_end) *out_last_frame_end = n;
    return 0;
}
int32_t tripi_mm_count_item_tokens(const TriPiTokenizer *t, const TriPiMmPrepared *p, int idx, int lidx) {
    (void)t; (void)lidx;
    if (!p || idx < 0 || idx >= p->n_items) return 0;
    int32_t tot = 0;
    for (int fi = 0; fi < p->item_n_frames[idx]; fi++) tot += 2 + p->item_tok_counts[idx][fi];
    return tot;
}
int tripi_mm_compute_canvas_mrope(const TriPiTokenizer *t, const TriPiMmPrepared *p, const int32_t *ids, int32_t n, int32_t **op, int32_t *od) {
    (void)t; (void)p; (void)ids; (void)n;
    if (op) *op = NULL;
    if (od) *od = 0;
    return -1;
}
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

    eng->cfg.n_threads = spec->n_threads;
    atomic_init(&eng->phase_thr_packed,
                tripi_eng_pack_phase_thr(
                    spec->prefill_threads, spec->decode_threads,
                    spec->prefill_threads > 0 ? TRIPI_CFG_SRC_EXPLICIT : TRIPI_CFG_SRC_DEFAULT,
                    spec->decode_threads  > 0 ? TRIPI_CFG_SRC_EXPLICIT : TRIPI_CFG_SRC_DEFAULT));
    {
        TriPiConfigModelInput minp = {
            .n_threads       = spec->n_threads,
            .prefill_threads = spec->prefill_threads,
            .decode_threads  = spec->decode_threads,
            .tmax            = spec->tmax > 0 ? spec->tmax : 4096,
            .kv_type         = spec->kv_type,
        };
        tripi_config_resolve_all(NULL, &minp, 0, NULL, &eng->resolved_cfg);
        if (eng->resolved_cfg.model.prefill_threads <= 0) {
            eng->resolved_cfg.model.prefill_threads = spec->n_threads > 0 ? spec->n_threads : 1;
        }
        if (eng->resolved_cfg.model.decode_threads <= 0) {
            eng->resolved_cfg.model.decode_threads = spec->n_threads > 0 ? spec->n_threads : 1;
        }
    }

    rt->eng       = eng;
    rt->owned_tok = tok;
    rt->tok       = tok;
    rt->info      = eng->info;
    tripi_engine_get_phase_threads(eng, &rt->prefill_threads, &rt->decode_threads);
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

static int e2e_http_request_bin_ex(uint16_t port,
                                   const char *method,
                                   const char *path,
                                   const char *content_type,
                                   const char *extra_headers,
                                   const uint8_t *body,
                                   size_t body_len,
                                   bool use_chunked,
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
    if (tripi_transport_init_plain(&tp, fd, true, &shut, -1) != 0) {
        close(fd);
        return -1;
    }

    char *req = NULL;
    size_t rlen = 0u, rcap = 0u;
    char hdr[1536];
    int hn = 0;
    if (use_chunked) {
        hn = snprintf(hdr, sizeof(hdr),
                      "%s %s HTTP/1.1\r\n"
                      "Host: 127.0.0.1:%u\r\n"
                      "Connection: close\r\n"
                      "%s%s%s"
                      "%s"
                      "Transfer-Encoding: chunked\r\n\r\n",
                      method, path, (unsigned)port,
                      (content_type && content_type[0]) ? "Content-Type: " : "",
                      (content_type && content_type[0]) ? content_type : "",
                      (content_type && content_type[0]) ? "\r\n" : "",
                      (extra_headers && extra_headers[0]) ? extra_headers : "");
    } else {
        hn = snprintf(hdr, sizeof(hdr),
                      "%s %s HTTP/1.1\r\n"
                      "Host: 127.0.0.1:%u\r\n"
                      "Connection: close\r\n"
                      "%s%s%s"
                      "%s"
                      "Content-Length: %zu\r\n\r\n",
                      method, path, (unsigned)port,
                      (content_type && content_type[0]) ? "Content-Type: " : "",
                      (content_type && content_type[0]) ? content_type : "",
                      (content_type && content_type[0]) ? "\r\n" : "",
                      (extra_headers && extra_headers[0]) ? extra_headers : "",
                      body_len);
    }
    if (hn <= 0 || (size_t)hn >= sizeof(hdr) ||
        !append_bytes(&req, &rlen, &rcap, hdr, (size_t)hn)) {
        free(req);
        tripi_transport_destroy(&tp);
        return -1;
    }
    if (use_chunked) {
        size_t off = 0u;
        while (off < body_len) {
            size_t step = (body_len - off > 137u) ? 137u : (body_len - off);
            char chdr[32];
            int cn = snprintf(chdr, sizeof(chdr), "%zx\r\n", step);
            if (cn <= 0 ||
                !append_bytes(&req, &rlen, &rcap, chdr, (size_t)cn) ||
                !append_bytes(&req, &rlen, &rcap, (const char *)(body + off), step) ||
                !append_bytes(&req, &rlen, &rcap, "\r\n", 2u)) {
                free(req);
                tripi_transport_destroy(&tp);
                return -1;
            }
            off += step;
        }
        if (!append_bytes(&req, &rlen, &rcap, "0\r\n\r\n", 5u)) {
            free(req);
            tripi_transport_destroy(&tp);
            return -1;
        }
    } else if (body_len > 0u && body) {
        if (!append_bytes(&req, &rlen, &rcap, (const char *)body, body_len)) {
            free(req);
            tripi_transport_destroy(&tp);
            return -1;
        }
    }

    TriPiTransportIoStatus iost = TRIPI_TP_IO_OK;
    if (tripi_transport_write_all(&tp, req, rlen, 10000, &iost) != 0) {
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
        ssize_t nr = tripi_transport_read(&tp, tmp, sizeof(tmp), 15000, &iost);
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

    if (!raw || raw_len == 0u) { free(raw); return -1; }
    const char *sep = (const char *)memmem(raw, raw_len, "\r\n\r\n", 4u);
    if (!sep) { free(raw); return -1; }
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
                     "      \"n_threads\": 8,"
                     "      \"prefill_threads\": 8,"
                     "      \"decode_threads\": 4,"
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

    /* 0. CLI fail-closed validation on tripi_server_app_main (strictly single-threaded before server start) */
    {
        char *a_zero[] = { "tripi-server", "-m", "/tmp/dummy.gguf", "--decode-threads", "0" };
        CHECK(tripi_server_app_main(5, a_zero) == 2, "server CLI rejects --decode-threads 0");
        char *a_neg[]  = { "tripi-server", "-m", "/tmp/dummy.gguf", "--prefill-threads", "-1" };
        CHECK(tripi_server_app_main(5, a_neg) == 2, "server CLI rejects --prefill-threads -1");
        char *a_bad[]  = { "tripi-server", "-m", "/tmp/dummy.gguf", "--decode-threads", "abc" };
        CHECK(tripi_server_app_main(5, a_bad) == 2, "server CLI rejects --decode-threads abc");
        char *a_miss[] = { "tripi-server", "-m", "/tmp/dummy.gguf", "--decode-threads" };
        CHECK(tripi_server_app_main(4, a_miss) == 2, "server CLI rejects missing --decode-threads value");
        char *a_gt[]   = { "tripi-server", "-m", "/tmp/dummy.gguf", "--threads", "4", "--decode-threads", "8" };
        CHECK(tripi_server_app_main(7, a_gt) == 2, "server CLI rejects --decode-threads > --threads");
        char *a_pfg[]  = { "tripi-server", "-m", "/tmp/dummy.gguf", "--threads", "4", "--prefill-threads", "6" };
        CHECK(tripi_server_app_main(7, a_pfg) == 2, "server CLI rejects --prefill-threads > --threads");

        setenv("TRIPI_DECODE_THREADS", "bogus", 1);
        char *a_env[]  = { "tripi-server", "-m", "/tmp/dummy.gguf", "--threads", "8" };
        CHECK(tripi_server_app_main(5, a_env) == 2, "server CLI rejects invalid TRIPI_DECODE_THREADS env");
        unsetenv("TRIPI_DECODE_THREADS");

        setenv("TRIPI_PREFILL_THREADS", "0", 1);
        CHECK(tripi_server_app_main(5, a_env) == 2, "server CLI rejects TRIPI_PREFILL_THREADS=0 env");
        unsetenv("TRIPI_PREFILL_THREADS");

        /* --vision-gpu-frac: accept 'auto' or finite [0.0, 1.0]; fail closed on negative, non-finite, out-of-range, garbage, missing */
        const char *bad_vgf[] = { "-0.5", "-0.0", "NaN", "nan", "inf", "-inf", "1.5", "0.24abc", "", " 0.24" };
        for (size_t i = 0; i < sizeof(bad_vgf) / sizeof(bad_vgf[0]); i++) {
            char *a_vgf_bad[] = { "tripi-server", "-m", "/tmp/dummy.gguf", "--vision-gpu-frac", (char *)bad_vgf[i] };
            CHECK(tripi_server_app_main(5, a_vgf_bad) == 2,
                  "server CLI rejects --vision-gpu-frac '%s'", bad_vgf[i]);
        }
        char *a_vgf_miss[] = { "tripi-server", "-m", "/tmp/dummy.gguf", "--vision-gpu-frac" };
        CHECK(tripi_server_app_main(4, a_vgf_miss) == 2, "server CLI rejects missing --vision-gpu-frac value");

        const char *ok_vgf[] = { "auto", "0", "0.0", "0.24", "1.0" };
        for (size_t i = 0; i < sizeof(ok_vgf) / sizeof(ok_vgf[0]); i++) {
            char *a_vgf_ok[] = { "tripi-server", "--vision-gpu-frac", (char *)ok_vgf[i], "--version" };
            CHECK(tripi_server_app_main(4, a_vgf_ok) == 0,
                  "server CLI accepts --vision-gpu-frac '%s'", ok_vgf[i]);
        }
    }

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

    /* Mirror production server_factory_load_backend() resolved_config snapshot for /health */
    {
        TriPiModelLease l0;
        memset(&l0, 0, sizeof(l0));
        int hst = 0;
        if (tripi_server_models_resolve_and_acquire(tripi_server_app_models(app), "e2e-qwen",
                                                    TRIPI_SRV_OP_CHAT, false, &l0, &hst, NULL, 0u) == TRIPI_SRV_MODELS_OK) {
            TriPiModelRuntime *rt0 = tripi_server_models_lease_runtime(&l0);
            const TriPiResolvedConfig *rc0 = (rt0 && rt0->eng) ? tripi_engine_resolved_config(rt0->eng) : NULL;
            if (rc0) {
                char rcj[1024];
                if (tripi_config_format_json(rc0, rcj, sizeof(rcj)) > 0u) {
                    tripi_server_models_set_slot_resolved_cfg(tripi_server_app_models(app), 0u, rcj);
                }
            }
            (void)tripi_server_models_release_lease(tripi_server_app_models(app), &l0);
        }
    }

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
              tripi_json_get_bool(j, "reports_hybrid_state_restored", false) == true &&
              tripi_json_get(j, "supports_per_request_lora_scale") != NULL,
              "auth=none /health preserves all capability auto-discovery fields");
        CHECK(j != NULL && tripi_json_get_i64(j, "models_loaded", 0) == 1, "/health models_loaded=1");
        {
            const TriPiJson *rc_j = tripi_json_get(j, "resolved_config");
            CHECK(rc_j != NULL &&
                  tripi_json_get_i64(rc_j, "prefill_threads", 0) == 8 &&
                  tripi_json_get_i64(rc_j, "decode_threads", 0) == 4 &&
                  strcmp(tripi_json_get_str(rc_j, "prefill_threads_src", ""), "explicit") == 0 &&
                  strcmp(tripi_json_get_str(rc_j, "decode_threads_src", ""), "explicit") == 0,
                  "/health resolved_config surfaces explicit 8/4 prefill_threads and decode_threads");
        }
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

    /* 8. POST /v1/chat/completions (non-streaming + include_tripi_stats phase threads) */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"e2e-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"max_tokens\":32,\"temperature\":0,\"include_tripi_stats\":true}",
                           &r) == 0 && r.status == 200,
          "POST /v1/chat/completions (non-stream) -> 200");
    if (r.body) {
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j != NULL && strcmp(tripi_json_get_str(j, "object", ""), "chat.completion") == 0,
              "chat.completion object");
        const TriPiJson *ts = j ? tripi_json_get(j, "tripi_stats") : NULL;
        CHECK(ts != NULL &&
              tripi_json_get_i64(ts, "prefill_threads", 0) == 8 &&
              tripi_json_get_i64(ts, "decode_threads", 0) == 4,
              "non-stream tripi_stats surfaces prefill_threads=8 and decode_threads=4");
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
              tripi_json_get_bool(j, "reports_hybrid_state_restored", false) == true &&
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

    /* E2b. Generic MLA (scope_id=9): cacheable via /v1/mongrelkv/pages, but rejected HTTP 400
     * during Gemma-4 preflight for BOTH inline and handle-based requests (non-stream AND SSE). */
    {
        uint16_t mla_k[2u * 512u];
        for (size_t i = 0u; i < 2u * 512u; i++) {
            mla_k[i] = tripi_mkkv_f32_to_f16_bits(((float)((int)(i % 15u) - 7)) * 0.125f);
        }
        const uint16_t *sk[1] = { mla_k };
        const uint16_t lid[1] = { 0u };
        const uint16_t hd[1]  = { 512u };
        const uint8_t  lq[1]  = { 6u };
        uint8_t *mla_blob = NULL;
        size_t mla_len = 0u;
        char merr[256] = {0};
        REQUIRE(tripi_mkkv_encode_v2_generic_mla_from_f16_layers(
                    lid, hd, 1u, lq, 1u, 2u, sk, &mla_blob, &mla_len, merr, sizeof(merr)) == 0,
                "encode generic_mla page: %s", merr);
        char *mla_b64 = e2e_b64_encode(mla_blob, mla_len);
        REQUIRE(mla_b64 != NULL, "b64 encode mla blob");
        size_t cap = strlen(mla_b64) + 512u;
        char *body = (char *)malloc(cap);
        REQUIRE(body != NULL, "alloc mla http body");

        /* Generic cache PUT succeeds */
        snprintf(body, cap,
                 "{\"model\":\"g4-p10b\",\"page_handle\":\"page_mla_s9\",\"mongrel_kv_v2_b64\":\"%s\"}",
                 mla_b64);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/mongrelkv/pages", NULL, body, &r) == 0 &&
              (r.status == 200 || r.status == 201),
              "E2b PUT generic_mla page -> 200/201 (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* Handle-based non-streaming & streaming -> HTTP 400 before scheduler */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                               "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
                               "\"mongrel_kv_page_handle\":\"page_mla_s9\"}", &r) == 0 && r.status == 400,
              "E2b Gemma4 handle generic_mla non-stream -> 400 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                               "{\"model\":\"g4-p10b\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
                               "\"mongrel_kv_page_handle\":\"page_mla_s9\"}", &r) == 0 && r.status == 400,
              "E2b Gemma4 handle generic_mla stream -> 400 (got %d)", r.status);
        http_resp_free(&r);

        /* Inline non-streaming & streaming -> HTTP 400 before scheduler */
        snprintf(body, cap,
                 "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
                 "\"mongrel_kv_v2_b64\":\"%s\"}", mla_b64);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, body, &r) == 0 &&
              r.status == 400,
              "E2b Gemma4 inline generic_mla non-stream -> 400 (got %d)", r.status);
        http_resp_free(&r);
        snprintf(body, cap,
                 "{\"model\":\"g4-p10b\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
                 "\"mongrel_kv_v2_b64\":\"%s\"}", mla_b64);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, body, &r) == 0 &&
              r.status == 400,
              "E2b Gemma4 inline generic_mla stream -> 400 (got %d)", r.status);
        http_resp_free(&r);

        free(body);
        free(mla_b64);
        free(mla_blob);
    }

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
        if (r.body) {
            TriPiJson *je3 = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
            const TriPiJson *usg = je3 ? tripi_json_get(je3, "usage") : NULL;
            const TriPiJson *ptd = usg ? tripi_json_get(usg, "prompt_tokens_details") : NULL;
            const TriPiJson *ts3 = je3 ? tripi_json_get(je3, "tripi_stats") : NULL;
            int64_t pt = usg ? tripi_json_get_i64(usg, "prompt_tokens", 0) : 0;
            int64_t ct = ptd ? tripi_json_get_i64(ptd, "cached_tokens", 0) : 0;
            CHECK(pt > 0 && ct > 0 && ct <= pt && ct == pt,
                  "E3 non-stream MKKV clamps usage.cached_tokens to prompt_tokens (ct=%lld pt=%lld body=%s)",
                  (long long)ct, (long long)pt, r.body);
            CHECK(ts3 != NULL && tripi_json_get_i64(ts3, "mkkv_tokens", 0) == 200,
                  "E3 non-stream MKKV tripi_stats.mkkv_tokens == 200 (body=%s)", r.body);
            tripi_json_free(je3);
        }
        http_resp_free(&r);
    }

    /* E3b. Cross-engine parity fix 4b + P2-02 + P2-03: streaming include_usage on BOTH
     * /v1/chat/completions, /v1/completions (single & n=2 fanout) emits usage.cached_tokens <= prompt_tokens
     * plus tripi_stats.mkkv_tokens == 200 and mongrel_kv_injected:true. */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL,
                           "{\"model\":\"g4-p10b\",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
                           "\"max_tokens\":16,\"stream\":true,\"stream_options\":{\"include_usage\":true},"
                           "\"include_tripi_stats\":true,\"mongrel_kv_page_handle\":\"page_p10b\"}",
                           &r) == 0 && r.status == 200 && r.body != NULL &&
          strstr(r.body, "\"mongrel_kv_injected\":true") != NULL &&
          strstr(r.body, "\"mkkv_tokens\":200") != NULL &&
          strstr(r.body, "\"cached_tokens\":") != NULL &&
          strstr(r.body, "\"cached_tokens\":0") == NULL &&
          strstr(r.body, "\"cached_tokens\":200") == NULL,
          "E3b SSE /v1/chat/completions MKKV include_usage reports clamped cached_tokens + mkkv_tokens=200 (status=%d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/completions", NULL,
                           "{\"model\":\"g4-p10b\",\"prompt\":\"q\","
                           "\"max_tokens\":16,\"stream\":true,\"stream_options\":{\"include_usage\":true},"
                           "\"include_tripi_stats\":true,\"mongrel_kv_page_handle\":\"page_p10b\"}",
                           &r) == 0 && r.status == 200 && r.body != NULL &&
          strstr(r.body, "\"object\":\"text_completion\"") != NULL &&
          strstr(r.body, "\"mongrel_kv_injected\":true") != NULL &&
          strstr(r.body, "\"tripi_stats\":{") != NULL &&
          strstr(r.body, "\"mkkv_tokens\":200") != NULL &&
          strstr(r.body, "\"cached_tokens\":") != NULL &&
          strstr(r.body, "\"cached_tokens\":0") == NULL &&
          strstr(r.body, "\"cached_tokens\":200") == NULL,
          "E3b SSE /v1/completions MKKV include_usage emits clamped cached_tokens + tripi_stats (status=%d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

    /* P2-03: Multi-choice fanout (n=2) streaming /v1/completions with include_usage emits trailing usage chunk */
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/completions", NULL,
                           "{\"model\":\"g4-p10b\",\"prompt\":\"q\",\"n\":2,\"temperature\":0.7,"
                           "\"max_tokens\":8,\"stream\":true,\"stream_options\":{\"include_usage\":true}}",
                           &r) == 0 && r.status == 200 && r.body != NULL &&
          strstr(r.body, "\"choices\":[],\"usage\":{") != NULL &&
          strstr(r.body, "\"cached_tokens\":") != NULL,
          "E3b P2-03 SSE /v1/completions fanout n=2 include_usage emits trailing usage chunk (status=%d body=%s)",
          r.status, r.body ? r.body : "");
    http_resp_free(&r);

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

/* ============================================================================
 * Phase 5 Loopback E2E Helpers & Suites (Suites M, N, O, P)
 * ============================================================================ */

static void p5_wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}
static void p5_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint8_t *p5_make_hybrid_page(const char magic[4],
                                    const char *model_fp_hex,
                                    const char *tok_fp_hex,
                                    uint32_t n_pos,
                                    uint32_t tmax,
                                    size_t *out_len) {
    const bool is_chsp = (memcmp(magic, "CHSP", 4u) == 0);
    const uint32_t header_bytes = is_chsp ? 210u : 228u;
    const size_t payload_len = 64u;
    const size_t total = (size_t)header_bytes + payload_len;
    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return NULL;
    memcpy(buf, magic, 4u);
    p5_wr_u16_le(buf + 4u, TRIPI_HYBRID_VERSION_V1);
    p5_wr_u16_le(buf + 6u, 0u);
    p5_wr_u32_le(buf + 8u, header_bytes);
    p5_wr_u32_le(buf + 12u, (uint32_t)payload_len);
    p5_wr_u32_le(buf + 16u, n_pos);
    p5_wr_u32_le(buf + 20u, tmax);
    (void)tripi_hybrid_fp_from_hex(model_fp_hex, buf + 24u);
    (void)tripi_hybrid_fp_from_hex(tok_fp_hex,   buf + 56u);
    /* adapter_fp [88..120) stays all-zero (no LoRA loaded) */
    for (size_t i = 0u; i < 32u; i++) buf[120u + i] = (uint8_t)(0xA0u + (i & 0x1Fu));
    if (is_chsp) {
        buf[152u + 52u] = 1u; /* kv_type = Q8_0 */
        buf[152u + 53u] = 1u; /* last_hidden_valid = 1 (H7(b) merge compat) */
    } else {
        buf[152u + 72u] = 1u; /* kv_type = Q8_0 */
    }
    for (size_t i = 0u; i < payload_len; i++) buf[header_bytes + i] = (uint8_t)(i ^ 0x5Au);
    if (out_len) *out_len = total;
    return buf;
}

typedef struct {
    _Atomic int export_calls;
    _Atomic int import_calls;
    _Atomic int fail_next_imports;
    uint64_t    force_generation;
    uint8_t    *stored_blob;
    size_t      stored_len;
    char        last_handle[TRIPI_CKPT_XFER_HANDLE_MAX];
    pthread_mutex_t mu;
} P5CkptHookCtx;

static int p5_ckpt_hook_export(void *user_ctx,
                               const TriPiCkptExportRequest *req,
                               TriPiCkptExportBundle *out_bundle,
                               int *out_http_status,
                               char *err_buf, size_t err_cap) {
    P5CkptHookCtx *h = (P5CkptHookCtx *)user_ctx;
    atomic_fetch_add(&h->export_calls, 1);
    float k_data[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    float v_data[8] = { 8, 7, 6, 5, 4, 3, 2, 1 };
    TriPiCkptV4LayerView lv;
    memset(&lv, 0, sizeof(lv));
    lv.k_data  = k_data; lv.k_bytes = sizeof(k_data);
    lv.v_data  = v_data; lv.v_bytes = sizeof(v_data);
    TriPiCkptV4SnapshotView sv;
    memset(&sv, 0, sizeof(sv));
    sv.position = 12u; sv.n_layers = 1u; sv.hidden = 8u;
    sv.k_fmt = TRIPI_KV_F16; sv.v_fmt = TRIPI_KV_F16;
    sv.layers = &lv;
    uint8_t *blob = NULL; size_t blen = 0u;
    if (tripi_ckpt_v4_snapshot_encode(&sv, &blob, &blen, NULL, err_buf, err_cap) != TRIPI_CKPT_XFER_OK) {
        if (out_http_status) *out_http_status = 500;
        return -1;
    }
    TriPiCkptTransferManifest *m = &out_bundle->manifest;
    tripi_sha256_bytes_hex("hook-model", 10u, m->model_sha256);
    tripi_sha256_bytes_hex("hook-tok", 8u, m->tokenizer_sha256);
    (void)tripi_ckpt_transfer_adapter_digest(NULL, 0u, m->adapter_sha256);
    tripi_sha256_bytes_hex("hook-pfx", 8u, m->prefix_tokens_sha256);
    m->page_id = req->page_id ? req->page_id : 77ULL;
    if (h->force_generation > 0ULL) m->generation = h->force_generation;
    (void)tripi_ckpt_transfer_seal_v4_snapshot(m, blob, blen, NULL, err_buf, err_cap);
    TriPiKvAllocConfig alloc; memset(&alloc, 0, sizeof(alloc));
    alloc.n_layers = 1u; alloc.kv_heads = 1u; alloc.head_dim = 8u; alloc.max_tmax = 1024u;
    alloc.supported_codec_mask = TRIPI_KV_CODEC_BIT_ALL;
    snprintf(alloc.model_id, sizeof(alloc.model_id), "hook-v4");
    TriPiKvSlotProfile prof; memset(&prof, 0, sizeof(prof));
    snprintf(prof.name, sizeof(prof.name), "f16");
    prof.codec = TRIPI_KV_CODEC_F16; prof.tmax = 1024u; prof.layout_version = TRIPI_KV_PROFILE_LAYOUT_VERSION;
    (void)tripi_ckpt_transfer_bind_kv_profile(m, &alloc, &prof, 12u);
    out_bundle->payload_data = blob;
    out_bundle->payload_len  = blen;
    return 0;
}

static int p5_ckpt_hook_import(void *user_ctx,
                               const TriPiCkptTransferManifest *manifest,
                               const uint8_t *payload_data, size_t payload_len,
                               const char *handle_opt,
                               int *out_http_status, char *err_buf, size_t err_cap) {
    (void)manifest;
    P5CkptHookCtx *h = (P5CkptHookCtx *)user_ctx;
    atomic_fetch_add(&h->import_calls, 1);
    int prev_fail = atomic_load(&h->fail_next_imports);
    while (prev_fail > 0) {
        if (atomic_compare_exchange_weak(&h->fail_next_imports, &prev_fail, prev_fail - 1)) {
            if (out_http_status) *out_http_status = 503;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "simulated transient import backend failure");
            return -1;
        }
    }
    pthread_mutex_lock(&h->mu);
    free(h->stored_blob);
    h->stored_blob = (uint8_t *)malloc(payload_len);
    if (h->stored_blob) {
        memcpy(h->stored_blob, payload_data, payload_len);
        h->stored_len = payload_len;
    }
    snprintf(h->last_handle, sizeof(h->last_handle), "%.64s", handle_opt ? handle_opt : "");
    pthread_mutex_unlock(&h->mu);
    return 0;
}

static int p5_ckpt_load_backend(const TriPiCatalogModelSpec *spec, void *dev_handle, TriPiModelRuntime *rt,
                                uint64_t *out_actual_bytes, char *err_buf, size_t err_cap, void *user) {
    int rc = p10b_load_backend(spec, dev_handle, rt, out_actual_bytes, err_buf, err_cap, user);
    if (rc != 0 || !spec || !rt || !rt->eng) return rc;
    if (strcmp(spec->id, "cascade-ckpt") == 0) {
        rt->eng->info.family = TRIPI_FAMILY_NEMOTRON_H;
        rt->info.family      = TRIPI_FAMILY_NEMOTRON_H;
        rt->supports_mkkv    = false;
    } else if (strcmp(spec->id, "qwen4-ckpt") == 0) {
        rt->eng->info.family = TRIPI_FAMILY_QWEN4;
        rt->info.family      = TRIPI_FAMILY_QWEN4;
        rt->supports_mkkv    = false;
    }
    return 0;
}

static uint64_t p5_now_unix_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) == 0 && ts.tv_sec > 0) {
        return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
    }
    return 1700000000000ULL;
}

static void run_p5_ckpt_transfer_e2e_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite M] Phase 5B live 2-replica checkpoint transfer (v4 TV4S, MKKV v2, CHSP/MHSP v1, HMAC/replay + S4 admin)...\n");
    static const char k_secret[]    = "tripi-phase5b-shared-hmac-secret-32b!";
    static const char k_model_fp[]  = "1111111111111111111111111111111111111111111111111111111111111111";
    static const char k_tok_fp[]    = "2222222222222222222222222222222222222222222222222222222222222222";
    static const char k_m_adm_key[] = "sk-tripi-ckpt-admin-key-000001";
    static const char k_m_inf_key[] = "sk-tripi-ckpt-alpha-key-000002";

    char m_auth_path[512];
    snprintf(m_auth_path, sizeof(m_auth_path), "%s/suite_m_auth.json", workdir);
    {
        char h_adm[TRIPI_SHA256_HEX], h_inf[TRIPI_SHA256_HEX];
        tripi_sha256_bytes_hex(k_m_adm_key, strlen(k_m_adm_key), h_adm);
        tripi_sha256_bytes_hex(k_m_inf_key, strlen(k_m_inf_key), h_inf);
        FILE *fp = fopen(m_auth_path, "wb");
        REQUIRE(fp != NULL, "Suite M write auth json");
        fprintf(fp,
                "{\"version\":1,\"keys\":["
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"ops-admin\",\"key_id\":\"k-ckpt-adm\","
                "\"scopes\":[\"admin\"],\"rpm\":1000,\"max_concurrent\":32,\"tpm\":1000000},"
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-alpha\",\"key_id\":\"k-ckpt-alpha\","
                "\"scopes\":[\"inference\"],\"rpm\":1000,\"max_concurrent\":32,\"tpm\":1000000}"
                "]}\n", h_adm, h_inf);
        fclose(fp);
    }
    char hdr_adm[256], hdr_alpha[256];
    snprintf(hdr_adm,   sizeof(hdr_adm),   "Authorization: Bearer %s\r\n", k_m_adm_key);
    snprintf(hdr_alpha, sizeof(hdr_alpha), "Authorization: Bearer %s\r\n", k_m_inf_key);

    /* M0. Default OFF: no-auth -> 503 (ADMIN disabled pre-body); scoped admin -> 404 (routes not mounted) */
    {
        E2eFactoryCtx fc0; memset(&fc0, 0, sizeof(fc0));
        snprintf(fc0.gguf_path, sizeof(fc0.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat0; tripi_model_catalog_init(&cat0);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "m0-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat0, err, sizeof(err)) == 0, "M0 synth cat");
        TriPiServerBackendFactory bf0 = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc0 };
        TriPiServerAppConfig c0; tripi_server_app_config_default(&c0);
        c0.catalog = &cat0; c0.backend_factory = &bf0; c0.ignore_env_auth = true;
        TriPiServerApp *app0 = NULL; uint16_t p0 = 0u;
        REQUIRE(tripi_server_app_init(&app0, &c0, err, sizeof(err)) == 0, "M0 init: %s", err);
        tripi_model_catalog_free(&cat0);
        REQUIRE(tripi_server_app_start_loopback(app0, &p0, err, sizeof(err)) == 0, "M0 start: %s", err);
        HttpResp r;
        CHECK(e2e_http_request(p0, false, NULL, "POST", "/v1/internal/checkpoints/export", NULL, "{}", &r) == 0 && r.status == 503,
              "M0 S4 no-auth /export -> 503 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(p0, false, NULL, "POST", "/v1/internal/checkpoints/import", NULL, "{}", &r) == 0 && r.status == 503,
              "M0 S4 no-auth /import -> 503 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(tripi_server_app_shutdown(app0) == 0, "M0 shutdown");

        /* With scoped admin auth + enable_ckpt_transfer=false -> 404 Not Found */
        TriPiModelCatalog cat0b; tripi_model_catalog_init(&cat0b);
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat0b, err, sizeof(err)) == 0, "M0b synth cat");
        TriPiServerAppConfig c0b; tripi_server_app_config_default(&c0b);
        c0b.catalog = &cat0b; c0b.backend_factory = &bf0;
        c0b.auth_config_path = m_auth_path; c0b.enable_admin = true;
        TriPiServerApp *app0b = NULL; uint16_t p0b = 0u;
        REQUIRE(tripi_server_app_init(&app0b, &c0b, err, sizeof(err)) == 0, "M0b init: %s", err);
        tripi_model_catalog_free(&cat0b);
        REQUIRE(tripi_server_app_start_loopback(app0b, &p0b, err, sizeof(err)) == 0, "M0b start: %s", err);
        CHECK(e2e_http_request(p0b, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, "{}", &r) == 0 && r.status == 404,
              "M0b default-OFF admin /export -> 404 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(p0b, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_adm, "{}", &r) == 0 && r.status == 404,
              "M0b default-OFF admin /import -> 404 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(tripi_server_app_shutdown(app0b) == 0, "M0b shutdown");
    }

    /* M1. Launch Replica A & Replica B with scoped ADMIN auth + Gemma-4 MKKV + Hybrid + v4 stores enabled */
    P10bFactoryCtx fca, fcb;
    memset(&fca, 0, sizeof(fca));
    memset(&fcb, 0, sizeof(fcb));
    snprintf(fca.gguf_path, sizeof(fca.gguf_path), "%s", gguf_path);
    snprintf(fcb.gguf_path, sizeof(fcb.gguf_path), "%s", gguf_path);
    fca.has_attn_sculpt = true;
    fcb.has_attn_sculpt = true;

    TriPiModelCatalog cata, catb;
    tripi_model_catalog_init(&cata);
    tripi_model_catalog_init(&catb);
    char cat_json[2048], err[256] = {0};
    snprintf(cat_json, sizeof(cat_json),
             "{\"ram_budget_bytes\":1073741824,\"models\":["
             "{\"id\":\"gemma4-ckpt\",\"model_path\":\"%s\",\"role\":\"chat\","
             "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true},"
             "{\"id\":\"cascade-ckpt\",\"model_path\":\"%s\",\"role\":\"chat\","
             "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true},"
             "{\"id\":\"qwen4-ckpt\",\"model_path\":\"%s\",\"role\":\"chat\","
             "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}]}",
             gguf_path, gguf_path, gguf_path);
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cata, err, sizeof(err)) == 0, "M1 cat A: %s", err);
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &catb, err, sizeof(err)) == 0, "M1 cat B: %s", err);

    TriPiServerBackendFactory bfa = { .load_backend = p5_ckpt_load_backend, .destroy_engine = p10b_destroy_engine, .user = &fca };
    TriPiServerBackendFactory bfb = { .load_backend = p5_ckpt_load_backend, .destroy_engine = p10b_destroy_engine, .user = &fcb };

    TriPiServerAppConfig cfga, cfgb;
    tripi_server_app_config_default(&cfga);
    tripi_server_app_config_default(&cfgb);
    cfga.catalog = &cata; cfga.backend_factory = &bfa;
    cfga.auth_config_path = m_auth_path; cfga.enable_admin = true;
    cfga.model_fingerprint = k_model_fp; cfga.tokenizer_fingerprint = k_tok_fp;
    cfga.enable_ckpt_transfer = true; cfga.ckpt_peer_id = "replica-a";
    cfga.ckpt_hmac_secret = (const uint8_t *)k_secret; cfga.ckpt_hmac_secret_len = strlen(k_secret);

    cfgb.catalog = &catb; cfgb.backend_factory = &bfb;
    cfgb.auth_config_path = m_auth_path; cfgb.enable_admin = true;
    cfgb.model_fingerprint = k_model_fp; cfgb.tokenizer_fingerprint = k_tok_fp;
    cfgb.enable_ckpt_transfer = true; cfgb.ckpt_peer_id = "replica-b";
    cfgb.ckpt_allowed_source_peer = "replica-a";
    cfgb.ckpt_hmac_secret = (const uint8_t *)k_secret; cfgb.ckpt_hmac_secret_len = strlen(k_secret);

    TriPiServerApp *appa = NULL, *appb = NULL;
    uint16_t porta = 0u, portb = 0u;
    REQUIRE(tripi_server_app_init(&appa, &cfga, err, sizeof(err)) == 0, "M1 init A: %s", err);
    REQUIRE(tripi_server_app_init(&appb, &cfgb, err, sizeof(err)) == 0, "M1 init B: %s", err);
    tripi_model_catalog_free(&cata);
    tripi_model_catalog_free(&catb);
    REQUIRE(tripi_server_app_start_loopback(appa, &porta, err, sizeof(err)) == 0, "M1 start A: %s", err);
    REQUIRE(tripi_server_app_start_loopback(appb, &portb, err, sizeof(err)) == 0, "M1 start B: %s", err);

    HttpResp ra, rb;
    char req_hmac[TRIPI_SHA256_HEX];
    char req_json[1024];

    /* M1b. S4: Unauthenticated -> 401 and non-admin inference key -> 403 pre-body on /export & /import */
    CHECK(e2e_http_request(porta, false, NULL, "POST", "/v1/internal/checkpoints/export", NULL, "{}", &ra) == 0 &&
          ra.status == 401, "M1b S4 unauthenticated /export -> 401 (got %d)", ra.status);
    http_resp_free(&ra);
    CHECK(e2e_http_request(porta, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_alpha, "{}", &ra) == 0 &&
          ra.status == 403, "M1b S4 non-admin /export -> 403 (got %d)", ra.status);
    http_resp_free(&ra);
    CHECK(e2e_http_request(portb, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_alpha, "{}", &rb) == 0 &&
          rb.status == 403, "M1b S4 non-admin /import -> 403 (got %d)", rb.status);
    http_resp_free(&rb);

    /* M2. v4 TriPiSnapshot ("TV4S" v1): JSON export A -> import B, then binary TCXT0001 export B -> verify */
    {
        float kbuf[16], vbuf[16], cbuf[8], gbuf[8], hbuf[8];
        for (int i = 0; i < 16; i++) { kbuf[i] = (float)i * 0.25f; vbuf[i] = (float)(16 - i) * 0.125f; }
        for (int i = 0; i < 8; i++)  { cbuf[i] = (float)i * 0.5f; gbuf[i] = (float)i * -0.25f; hbuf[i] = 0.1f * (float)(i + 1); }
        TriPiCkptV4LayerView lv; memset(&lv, 0, sizeof(lv));
        lv.k_data = kbuf; lv.k_bytes = sizeof(kbuf);
        lv.v_data = vbuf; lv.v_bytes = sizeof(vbuf);
        lv.conv_state = cbuf; lv.conv_bytes = sizeof(cbuf);
        lv.gdn_state  = gbuf; lv.gdn_bytes  = sizeof(gbuf);
        TriPiCkptV4SnapshotView sv; memset(&sv, 0, sizeof(sv));
        sv.position = 24u; sv.n_layers = 1u; sv.hidden = 8u;
        sv.k_fmt = TRIPI_KV_Q8_0; sv.v_fmt = TRIPI_KV_Q8_0;
        sv.last_hidden = hbuf; sv.last_hidden_bytes = sizeof(hbuf);
        sv.layers = &lv;
        uint8_t *tv4s = NULL; size_t tv4s_len = 0u;
        REQUIRE(tripi_ckpt_v4_snapshot_encode(&sv, &tv4s, &tv4s_len, NULL, err, sizeof(err)) == TRIPI_CKPT_XFER_OK,
                "M2 encode TV4S: %s", err);
        REQUIRE(tripi_server_app_ckpt_seed_v4(appa, "tenant-alpha", "v4_snap_1", NULL, 101ULL,
                                              NULL, tv4s, tv4s_len, err, sizeof(err)) == 0,
                "M2 seed TV4S on A: %s", err);

        /* S4: Omitted or zero timestamp_ms on /export MUST be rejected with 409 Conflict */
        REQUIRE(tripi_ckpt_transfer_sign_export_req(
                    (const uint8_t *)k_secret, strlen(k_secret),
                    "replica-b", "gemma4-ckpt", "tenant-alpha", "", "v4_snap_1", 0ULL, req_hmac) == TRIPI_CKPT_XFER_OK,
                "M2 sign zero-ts export req");
        snprintf(req_json, sizeof(req_json),
                 "{\"model\":\"gemma4-ckpt\",\"tenant_id\":\"tenant-alpha\",\"handle\":\"v4_snap_1\","
                 "\"page_id\":101,\"state_format\":\"v4_snapshot\",\"encoding\":\"json\","
                 "\"requester_peer_id\":\"replica-b\",\"timestamp_ms\":0,\"request_hmac\":\"%s\"}", req_hmac);
        CHECK(e2e_http_request(porta, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, req_json, &ra) == 0 &&
              ra.status == 409,
              "M2 S4 zero timestamp_ms /export -> 409 Conflict (got %d body=%s)", ra.status, ra.body ? ra.body : "");
        http_resp_free(&ra);

        uint64_t ts_now = p5_now_unix_ms();
        REQUIRE(tripi_ckpt_transfer_sign_export_req(
                    (const uint8_t *)k_secret, strlen(k_secret),
                    "replica-b", "gemma4-ckpt", "tenant-alpha", "", "v4_snap_1", ts_now, req_hmac) == TRIPI_CKPT_XFER_OK,
                "M2 sign export req");
        snprintf(req_json, sizeof(req_json),
                 "{\"model\":\"gemma4-ckpt\",\"tenant_id\":\"tenant-alpha\",\"handle\":\"v4_snap_1\","
                 "\"page_id\":101,\"state_format\":\"v4_snapshot\",\"encoding\":\"json\","
                 "\"requester_peer_id\":\"replica-b\",\"timestamp_ms\":%llu,\"request_hmac\":\"%s\"}",
                 (unsigned long long)ts_now, req_hmac);
        CHECK(e2e_http_request(porta, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, req_json, &ra) == 0 &&
              ra.status == 200 && header_contains_ci(ra.headers, "X-TriPi-Ckpt-Format: v4_snapshot"),
              "M2 JSON TV4S export A -> 200 (got %d body=%s)", ra.status, ra.body ? ra.body : "");

        /* Import JSON envelope into Replica B */
        CHECK(e2e_http_request(portb, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_adm,
                               ra.body ? ra.body : "{}", &rb) == 0 && rb.status == 200,
              "M2 JSON TV4S import B -> 200 (got %d body=%s)", rb.status, rb.body ? rb.body : "");
        http_resp_free(&rb);

        /* M5a. Replay the exact same (tenant-alpha, page_id=101, gen) to Replica B -> 409 Conflict! */
        CHECK(e2e_http_request(portb, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_adm,
                               ra.body ? ra.body : "{}", &rb) == 0 && rb.status == 409,
              "M5a replay import B -> 409 Conflict (got %d body=%s)", rb.status, rb.body ? rb.body : "");
        http_resp_free(&rb);

        /* M5b. Tamper HMAC in JSON envelope -> 401 Unauthorized! */
        if (ra.body) {
            char *tampered = strdup(ra.body);
            char *hp = strstr(tampered, "\"hmac_sha256\":\"");
            if (hp) {
                hp += 15;
                hp[0] = (hp[0] == 'a') ? 'b' : 'a';
            }
            CHECK(e2e_http_request(portb, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_adm,
                                   tampered, &rb) == 0 && rb.status == 401,
                  "M5b tampered import HMAC -> 401 Unauthorized (got %d)", rb.status);
            http_resp_free(&rb);
            free(tampered);
        }
        http_resp_free(&ra);

        /* Binary TCXT0001 export from Replica B (proving Replica B stored TV4S live!) */
        ts_now = p5_now_unix_ms();
        REQUIRE(tripi_ckpt_transfer_sign_export_req(
                    (const uint8_t *)k_secret, strlen(k_secret),
                    "replica-a", "gemma4-ckpt", "tenant-alpha", "", "", ts_now, req_hmac) == TRIPI_CKPT_XFER_OK,
                "M2 sign bin export");
        snprintf(req_json, sizeof(req_json),
                 "{\"model\":\"gemma4-ckpt\",\"tenant_id\":\"tenant-alpha\",\"page_id\":101,"
                 "\"state_format\":\"v4_snapshot\",\"encoding\":\"binary\","
                 "\"requester_peer_id\":\"replica-a\",\"timestamp_ms\":%llu,\"request_hmac\":\"%s\"}",
                 (unsigned long long)ts_now, req_hmac);
        CHECK(e2e_http_request(portb, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, req_json, &rb) == 0 &&
              rb.status == 200 && rb.body_len > 20u && memcmp(rb.body, "TCXT0001", 8u) == 0,
              "M2 binary TCXT0001 TV4S export B -> 200 (got %d len=%zu)", rb.status, rb.body_len);
        /* M5c. Untrusted source peer: importing Replica B's frame back into Replica B (which only trusts replica-a!) -> 403 */
        CHECK(e2e_http_request_bin_ex(portb, "POST", "/v1/internal/checkpoints/import",
                                      "application/octet-stream", hdr_adm,
                                      (const uint8_t *)rb.body, rb.body_len, false, &ra) == 0 &&
              ra.status == 403,
              "M5c untrusted source_peer_id -> 403 Forbidden (got %d body=%s)", ra.status, ra.body ? ra.body : "");
        http_resp_free(&ra);
        /* Importing Replica B's binary TCXT0001 frame into Replica A (allows any peer) -> 200 */
        CHECK(e2e_http_request_bin_ex(porta, "POST", "/v1/internal/checkpoints/import",
                                      "application/octet-stream", hdr_adm,
                                      (const uint8_t *)rb.body, rb.body_len, false, &ra) == 0 &&
              ra.status == 200,
              "M2 binary TCXT0001 TV4S import A -> 200 (got %d body=%s)", ra.status, ra.body ? ra.body : "");
        http_resp_free(&ra);
        http_resp_free(&rb);
        free(tv4s);
    }

    /* M3. Gemma-4 MKKV v2 live export A -> import B -> verify DELETE on B */
    {
        size_t mlen = 0u;
        uint8_t *mblob = e2e_build_fa4_mkkv_v2(32u, &mlen);
        REQUIRE(mblob != NULL && mlen > 0u, "M3 build MKKV v2 blob");
        char msha[TRIPI_SHA256_HEX];
        tripi_sha256_bytes_hex(mblob, mlen, msha);
        char m_auto_h[48];
        (void)tripi_mkkv_cache_make_content_handle(msha, m_auto_h);
        char mhdrs[384];
        snprintf(mhdrs, sizeof(mhdrs),
                 "%sX-Tenant-Id: tenant-alpha\r\n"
                 "X-TriPi-Model: gemma4-ckpt\r\n"
                 "X-TriPi-Mkkv-Handle: page_mkkv_live_1\r\n", hdr_alpha);
        CHECK(e2e_http_request_bin_ex(porta, "POST", "/v1/mongrelkv/pages",
                                      "application/octet-stream",
                                      mhdrs,
                                      mblob, mlen, false, &ra) == 0 && ra.status == 200,
              "M3 seed MKKV v2 on A -> 200 (got %d body=%s)", ra.status, ra.body ? ra.body : "");
        http_resp_free(&ra);
        free(mblob);

        uint64_t ts_now = p5_now_unix_ms();
        REQUIRE(tripi_ckpt_transfer_sign_export_req(
                    (const uint8_t *)k_secret, strlen(k_secret),
                    "replica-b", "gemma4-ckpt", "tenant-alpha", "", "page_mkkv_live_1", ts_now, req_hmac) == TRIPI_CKPT_XFER_OK,
                "M3 sign export");
        snprintf(req_json, sizeof(req_json),
                 "{\"model\":\"gemma4-ckpt\",\"tenant_id\":\"tenant-alpha\",\"handle\":\"page_mkkv_live_1\","
                 "\"page_id\":202,\"state_format\":\"mkkv_v2\",\"encoding\":\"binary\","
                 "\"requester_peer_id\":\"replica-b\",\"timestamp_ms\":%llu,\"request_hmac\":\"%s\"}",
                 (unsigned long long)ts_now, req_hmac);
        CHECK(e2e_http_request(porta, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, req_json, &ra) == 0 &&
              ra.status == 200 && header_contains_ci(ra.headers, "X-TriPi-Ckpt-Format: mkkv_v2") &&
              header_contains_ci(ra.headers, "X-TriPi-Ckpt-Handle: page_mkkv_live_1"),
              "M3 export MKKV v2 A -> 200 + handle hdr (got %d)", ra.status);
        CHECK(e2e_http_request_bin_ex(portb, "POST", "/v1/internal/checkpoints/import",
                                      "application/octet-stream", hdr_adm,
                                      (const uint8_t *)ra.body, ra.body_len, false, &rb) == 0 &&
              rb.status == 200 && rb.body && strstr(rb.body, msha) != NULL &&
              strstr(rb.body, "\"page_handle\":\"page_mkkv_live_1\"") != NULL &&
              strstr(rb.body, "\"handle\":\"page_mkkv_live_1\"") != NULL,
              "M3 import MKKV v2 B -> 200 + custom handle receipt (got %d body=%s)", rb.status, rb.body ? rb.body : "");
        http_resp_free(&ra);
        http_resp_free(&rb);
        (void)m_auto_h;
        snprintf(mhdrs, sizeof(mhdrs),
                 "%sX-Tenant-Id: tenant-alpha\r\nX-TriPi-Model: gemma4-ckpt\r\n", hdr_alpha);
        CHECK(e2e_http_request(portb, false, NULL, "DELETE", "/v1/mongrelkv/pages/page_mkkv_live_1",
                               mhdrs, NULL, &rb) == 0 &&
              rb.status == 200 && rb.body && strstr(rb.body, "\"deleted\":true") != NULL,
              "M3 migrated MKKV v2 live under custom handle in Replica B cache (got %d body=%s)", rb.status, rb.body ? rb.body : "");
        http_resp_free(&rb);
    }

    /* M4. Cascade 3 CHSP v1 & Qwen4 MHSP v1 live export A -> import B -> verify DELETE on B */
    {
        const char *fams[2][7] = {
            { "CHSP", "/v1/hybridstate/cascade/load", "/v1/hybridstate/cascade/pages/", "hybrid_chsp_v1", "chsp_live_1", "cascade-ckpt", "chsp" },
            { "MHSP", "/v1/hybridstate/qwen4/load",   "/v1/hybridstate/qwen4/pages/",   "hybrid_mhsp_v1", "mhsp_live_1", "qwen4-ckpt",   "mhsp" },
        };
        for (int fi = 0; fi < 2; fi++) {
            size_t hlen = 0u;
            uint8_t *hblob = p5_make_hybrid_page(fams[fi][0], k_model_fp, k_tok_fp, 16u, 4096u, &hlen);
            REQUIRE(hblob != NULL, "M4 build %s page", fams[fi][0]);
            char hsha[TRIPI_SHA256_HEX];
            tripi_sha256_bytes_hex(hblob, hlen, hsha);
            char hdrs[512];
            snprintf(hdrs, sizeof(hdrs),
                     "%sX-Tenant-Id: tenant-alpha\r\nX-TriPi-Model: %s\r\nX-TriPi-Hybrid-Handle: %s\r\n",
                     hdr_alpha, fams[fi][5], fams[fi][4]);
            CHECK(e2e_http_request_bin_ex(porta, "POST", fams[fi][1], "application/octet-stream",
                                          hdrs, hblob, hlen, false, &ra) == 0 && ra.status == 200,
                  "M4 load %s on A -> 200 (got %d body=%s)", fams[fi][0], ra.status, ra.body ? ra.body : "");
            http_resp_free(&ra);
            free(hblob);

            uint64_t ts_now = p5_now_unix_ms();
            REQUIRE(tripi_ckpt_transfer_sign_export_req(
                        (const uint8_t *)k_secret, strlen(k_secret),
                        "replica-b", fams[fi][5], "tenant-alpha", "", fams[fi][4], ts_now, req_hmac) == TRIPI_CKPT_XFER_OK,
                    "M4 sign %s export", fams[fi][0]);
            snprintf(req_json, sizeof(req_json),
                     "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\",\"handle\":\"%s\","
                     "\"page_id\":%u,\"state_format\":\"%s\",\"encoding\":\"binary\","
                     "\"requester_peer_id\":\"replica-b\",\"timestamp_ms\":%llu,\"request_hmac\":\"%s\"}",
                     fams[fi][5], fams[fi][4], (unsigned)(300 + fi), fams[fi][3],
                     (unsigned long long)ts_now, req_hmac);
            CHECK(e2e_http_request(porta, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, req_json, &ra) == 0 &&
                  ra.status == 200,
                  "M4 export %s A -> 200 (got %d body=%s)", fams[fi][0], ra.status, ra.body ? ra.body : "");
            CHECK(e2e_http_request_bin_ex(portb, "POST", "/v1/internal/checkpoints/import",
                                          "application/octet-stream", hdr_adm,
                                          (const uint8_t *)ra.body, ra.body_len, false, &rb) == 0 &&
                  rb.status == 200 && rb.body && strstr(rb.body, hsha) != NULL &&
                  strstr(rb.body, fams[fi][4]) != NULL,
                  "M4 import %s B -> 200 + custom handle receipt (got %d body=%s)", fams[fi][0], rb.status, rb.body ? rb.body : "");
            http_resp_free(&ra);
            http_resp_free(&rb);
            char del_path[128], dhdrs[384];
            snprintf(del_path, sizeof(del_path), "%s%s", fams[fi][2], fams[fi][4]);
            snprintf(dhdrs, sizeof(dhdrs), "%sX-Tenant-Id: tenant-alpha\r\n", hdr_alpha);
            CHECK(e2e_http_request(portb, false, NULL, "DELETE", del_path,
                                   dhdrs, NULL, &rb) == 0 &&
                  rb.status == 200 && rb.body && strstr(rb.body, "\"deleted\":true") != NULL,
                  "M4 migrated %s live under custom handle in Replica B hybrid cache (got %d body=%s)", fams[fi][0], rb.status, rb.body ? rb.body : "");
            http_resp_free(&rb);

            /* M4b (H1(b)): Poisoned CHSP/MHSP payload (valid envelope + HMAC, fails family codec validator)
             * MUST be rejected at /v1/internal/checkpoints/import (422) and NEVER inserted into hybrid_cache! */
            size_t bad_len = 0u;
            uint8_t *bad_blob = p5_make_hybrid_page(fams[fi][0], k_model_fp, k_tok_fp, 16u, 4096u, &bad_len);
            REQUIRE(bad_blob != NULL, "M4b build poisoned %s page", fams[fi][0]);
            const size_t bad_hdr = (fi == 0) ? 210u : 228u;
            bad_blob[bad_hdr + 0u] = 0xDEu;
            bad_blob[bad_hdr + 1u] = 0xADu;
            bad_blob[bad_hdr + 2u] = 0xBEu;
            bad_blob[bad_hdr + 3u] = 0xEFu;

            TriPiCkptTransferManifest bm;
            tripi_ckpt_transfer_manifest_init(&bm);
            snprintf(bm.tenant_id, sizeof(bm.tenant_id), "tenant-alpha");
            snprintf(bm.source_peer_id, sizeof(bm.source_peer_id), "replica-a");
            snprintf(bm.handle, sizeof(bm.handle), "%s_bad_codec", fams[fi][6]);
            bm.created_unix_ms = p5_now_unix_ms();
            bm.generation      = (uint64_t)(400 + fi);
            bm.page_id         = (uint64_t)(4000 + fi);
            REQUIRE(tripi_ckpt_transfer_seal_hybrid_page(&bm, bad_blob, bad_len, NULL, err, sizeof(err)) == TRIPI_CKPT_XFER_OK,
                    "M4b seal poisoned %s: %s", fams[fi][0], err);
            TriPiKvAllocConfig kalloc;
            memset(&kalloc, 0, sizeof(kalloc));
            kalloc.n_layers             = 1u;
            kalloc.kv_heads             = 1u;
            kalloc.head_dim             = 64u;
            kalloc.max_tmax             = 4096u;
            kalloc.supported_codec_mask = TRIPI_KV_CODEC_BIT_ALL;
            snprintf(kalloc.model_id, sizeof(kalloc.model_id), "%s", fams[fi][5]);
            TriPiKvSlotProfile kprof;
            memset(&kprof, 0, sizeof(kprof));
            snprintf(kprof.name, sizeof(kprof.name), "%s", tripi_kv_codec_name(TRIPI_KV_CODEC_Q8_0));
            kprof.codec          = TRIPI_KV_CODEC_Q8_0;
            kprof.tmax           = 4096u;
            kprof.layout_version = TRIPI_KV_PROFILE_LAYOUT_VERSION;
            REQUIRE(tripi_ckpt_transfer_bind_kv_profile(&bm, &kalloc, &kprof, 16u) == TRIPI_CKPT_XFER_OK,
                    "M4b bind kv profile %s", fams[fi][0]);
            REQUIRE(tripi_ckpt_transfer_sign(&bm, (const uint8_t *)k_secret, strlen(k_secret), err, sizeof(err)) == TRIPI_CKPT_XFER_OK,
                    "M4b sign poisoned %s: %s", fams[fi][0], err);
            char mjson[8192];
            size_t mjson_len = 0u;
            REQUIRE(tripi_ckpt_transfer_to_json(&bm, mjson, sizeof(mjson), &mjson_len, err, sizeof(err)) == TRIPI_CKPT_XFER_OK,
                    "M4b manifest json %s: %s", fams[fi][0], err);
            size_t bframe_len = 20u + mjson_len + bad_len;
            uint8_t *bframe = (uint8_t *)malloc(bframe_len);
            REQUIRE(bframe != NULL, "M4b alloc binary frame");
            memcpy(bframe, "TCXT0001", 8u);
            p5_wr_u32_le(bframe + 8u, (uint32_t)mjson_len);
            for (int bi = 0; bi < 8; bi++) bframe[12u + bi] = (uint8_t)(((uint64_t)bad_len >> (bi * 8)) & 0xFFu);
            memcpy(bframe + 20u, mjson, mjson_len);
            memcpy(bframe + 20u + mjson_len, bad_blob, bad_len);
            free(bad_blob);

            CHECK(e2e_http_request_bin_ex(portb, "POST", "/v1/internal/checkpoints/import",
                                          "application/octet-stream", hdr_adm,
                                          bframe, bframe_len, false, &rb) == 0 &&
                  rb.status == 422 && rb.body && strstr(rb.body, "family codec validation") != NULL,
                  "M4b H1(b) poisoned %s rejected at import -> 422 (got %d body=%s)",
                  fams[fi][0], rb.status, rb.body ? rb.body : "");
            http_resp_free(&rb);
            free(bframe);

            /* Confirm rejected page NEVER entered Replica B's hybrid_cache (DELETE -> deleted:false)! */
            snprintf(del_path, sizeof(del_path), "%s%s_bad_codec", fams[fi][2], fams[fi][6]);
            CHECK(e2e_http_request(portb, false, NULL, "DELETE", del_path, dhdrs, NULL, &rb) == 0 &&
                  rb.status == 200 && rb.body && strstr(rb.body, "\"deleted\":false") != NULL,
                  "M4b H1(b) rejected %s absent from hybrid_cache -> deleted=false (got %d body=%s)",
                  fams[fi][0], rb.status, rb.body ? rb.body : "");
            http_resp_free(&rb);
        }
    }

    /* M5d. Wrong HMAC on export -> 401 Unauthorized */
    {
        uint64_t ts_now = p5_now_unix_ms();
        snprintf(req_json, sizeof(req_json),
                 "{\"model\":\"gemma4-ckpt\",\"tenant_id\":\"tenant-alpha\",\"handle\":\"v4_snap_1\","
                 "\"requester_peer_id\":\"replica-b\",\"timestamp_ms\":%llu,"
                 "\"request_hmac\":\"0000000000000000000000000000000000000000000000000000000000000000\"}",
                 (unsigned long long)ts_now);
        CHECK(e2e_http_request(porta, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, req_json, &ra) == 0 &&
              ra.status == 401,
              "M5d bad export HMAC -> 401 Unauthorized (got %d)", ra.status);
        http_resp_free(&ra);
    }

    /* M5e. S4-F6: Omitted page_id derives distinct per-checkpoint page_ids (zero collision!) */
    {
        float kb[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, vb[8] = { 8, 7, 6, 5, 4, 3, 2, 1 };
        TriPiCkptV4LayerView lv; memset(&lv, 0, sizeof(lv));
        lv.k_data = kb; lv.k_bytes = sizeof(kb); lv.v_data = vb; lv.v_bytes = sizeof(vb);
        TriPiCkptV4SnapshotView sv; memset(&sv, 0, sizeof(sv));
        sv.position = 10u; sv.n_layers = 1u; sv.hidden = 8u;
        sv.k_fmt = TRIPI_KV_F16; sv.v_fmt = TRIPI_KV_F16; sv.layers = &lv;
        uint8_t *tv4s = NULL; size_t tv4s_len = 0u;
        REQUIRE(tripi_ckpt_v4_snapshot_encode(&sv, &tv4s, &tv4s_len, NULL, err, sizeof(err)) == TRIPI_CKPT_XFER_OK,
                "M5e encode TV4S");
        REQUIRE(tripi_server_app_ckpt_seed_v4(appa, "tenant-alpha", "v4_nopid_a", NULL, 0ULL,
                                              NULL, tv4s, tv4s_len, err, sizeof(err)) == 0, "M5e seed a");
        REQUIRE(tripi_server_app_ckpt_seed_v4(appa, "tenant-alpha", "v4_nopid_b", NULL, 0ULL,
                                              NULL, tv4s, tv4s_len, err, sizeof(err)) == 0, "M5e seed b");
        free(tv4s);

        uint64_t pid_a = 0ULL, pid_b = 0ULL;
        const char *hdls[2] = { "v4_nopid_a", "v4_nopid_b" };
        for (int hi = 0; hi < 2; hi++) {
            uint64_t ts_now = p5_now_unix_ms();
            REQUIRE(tripi_ckpt_transfer_sign_export_req(
                        (const uint8_t *)k_secret, strlen(k_secret),
                        "replica-b", "gemma4-ckpt", "tenant-alpha", "", hdls[hi], ts_now, req_hmac) == TRIPI_CKPT_XFER_OK,
                    "M5e sign %s", hdls[hi]);
            snprintf(req_json, sizeof(req_json),
                     "{\"model\":\"gemma4-ckpt\",\"tenant_id\":\"tenant-alpha\",\"handle\":\"%s\","
                     "\"state_format\":\"v4_snapshot\",\"encoding\":\"binary\","
                     "\"requester_peer_id\":\"replica-b\",\"timestamp_ms\":%llu,\"request_hmac\":\"%s\"}",
                     hdls[hi], (unsigned long long)ts_now, req_hmac);
            CHECK(e2e_http_request(porta, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, req_json, &ra) == 0 &&
                  ra.status == 200, "M5e export %s -> 200 (got %d)", hdls[hi], ra.status);
            CHECK(e2e_http_request_bin_ex(portb, "POST", "/v1/internal/checkpoints/import",
                                          "application/octet-stream", hdr_adm,
                                          (const uint8_t *)ra.body, ra.body_len, false, &rb) == 0 &&
                  rb.status == 200 && rb.body && strstr(rb.body, hdls[hi]) != NULL,
                  "M5e import %s -> 200 (got %d body=%s)", hdls[hi], rb.status, rb.body ? rb.body : "");
            if (rb.body) {
                TriPiJson *jr = tripi_json_parse_ex(rb.body, rb.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                uint64_t pid = 0ULL;
                const TriPiJson *jp = jr ? tripi_json_get(jr, "page_id") : NULL;
                if (jp && tripi_json_as_u64_exact(jp, &pid)) {
                    if (hi == 0) pid_a = pid; else pid_b = pid;
                }
                tripi_json_free(jr);
            }
            http_resp_free(&ra);
            http_resp_free(&rb);
        }
        CHECK(pid_a != 0ULL && pid_b != 0ULL && pid_a != pid_b,
              "M5e derived page_ids distinct & nonzero (a=%llu b=%llu)",
              (unsigned long long)pid_a, (unsigned long long)pid_b);
    }

    CHECK(tripi_server_app_shutdown(appa) == 0, "Suite M shutdown A");
    CHECK(tripi_server_app_shutdown(appb) == 0, "Suite M shutdown B");

    /* M6. S4-F6 + S4-F7: Injectable hooks — transient import 503 does NOT advance replay guard,
     *     retry succeeds 200, replay returns 409, AND independent second peer with SAME
     *     (tenant_id, page_id, generation=1) succeeds 200 without false 409! */
    {
        P5CkptHookCtx hctx; memset(&hctx, 0, sizeof(hctx));
        pthread_mutex_init(&hctx.mu, NULL);
        atomic_store(&hctx.fail_next_imports, 1);
        hctx.force_generation = 1ULL;

        P5CkptHookCtx hctx2; memset(&hctx2, 0, sizeof(hctx2));
        pthread_mutex_init(&hctx2.mu, NULL);
        hctx2.force_generation = 1ULL;

        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        E2eFactoryCtx fc2; memset(&fc2, 0, sizeof(fc2));
        snprintf(fc2.gguf_path, sizeof(fc2.gguf_path), "%s", gguf_path);

        TriPiModelCatalog cat, cat2;
        tripi_model_catalog_init(&cat);
        tripi_model_catalog_init(&cat2);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "m6-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "M6 cat");
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat2, err, sizeof(err)) == 0, "M6 cat2");

        TriPiServerBackendFactory bf  = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerBackendFactory bf2 = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc2 };

        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog = &cat; cfg.backend_factory = &bf;
        cfg.auth_config_path = m_auth_path; cfg.enable_admin = true;
        cfg.enable_ckpt_transfer = true; cfg.ckpt_peer_id = "hook-peer-1";
        cfg.ckpt_hmac_secret = (const uint8_t *)k_secret; cfg.ckpt_hmac_secret_len = strlen(k_secret);
        cfg.ckpt_export_override = p5_ckpt_hook_export;
        cfg.ckpt_import_override = p5_ckpt_hook_import;
        cfg.ckpt_override_user   = &hctx;

        TriPiServerAppConfig cfg2; tripi_server_app_config_default(&cfg2);
        cfg2.catalog = &cat2; cfg2.backend_factory = &bf2;
        cfg2.auth_config_path = m_auth_path; cfg2.enable_admin = true;
        cfg2.enable_ckpt_transfer = true; cfg2.ckpt_peer_id = "hook-peer-2";
        cfg2.ckpt_hmac_secret = (const uint8_t *)k_secret; cfg2.ckpt_hmac_secret_len = strlen(k_secret);
        cfg2.ckpt_export_override = p5_ckpt_hook_export;
        cfg2.ckpt_import_override = p5_ckpt_hook_import;
        cfg2.ckpt_override_user   = &hctx2;

        TriPiServerApp *apph = NULL, *apph2 = NULL;
        uint16_t porth = 0u, porth2 = 0u;
        REQUIRE(tripi_server_app_init(&apph, &cfg, err, sizeof(err)) == 0, "M6 init: %s", err);
        REQUIRE(tripi_server_app_init(&apph2, &cfg2, err, sizeof(err)) == 0, "M6 init2: %s", err);
        tripi_model_catalog_free(&cat);
        tripi_model_catalog_free(&cat2);
        REQUIRE(tripi_server_app_start_loopback(apph, &porth, err, sizeof(err)) == 0, "M6 start: %s", err);
        REQUIRE(tripi_server_app_start_loopback(apph2, &porth2, err, sizeof(err)) == 0, "M6 start2: %s", err);

        uint64_t ts_now = p5_now_unix_ms();
        REQUIRE(tripi_ckpt_transfer_sign_export_req(
                    (const uint8_t *)k_secret, strlen(k_secret),
                    "hook-peer-1", "m6-chat", "t1", "", "h1", ts_now, req_hmac) == TRIPI_CKPT_XFER_OK, "M6 sign");
        snprintf(req_json, sizeof(req_json),
                 "{\"model\":\"m6-chat\",\"tenant_id\":\"t1\",\"handle\":\"h1\",\"page_id\":77,"
                 "\"requester_peer_id\":\"hook-peer-1\",\"timestamp_ms\":%llu,\"request_hmac\":\"%s\"}",
                 (unsigned long long)ts_now, req_hmac);
        CHECK(e2e_http_request(porth, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, req_json, &ra) == 0 &&
              ra.status == 200 && atomic_load(&hctx.export_calls) == 1,
              "M6 hook export -> 200 (got %d calls=%d)", ra.status, atomic_load(&hctx.export_calls));

        /* S4-F7a: First import hits transient 503 -> must NOT permanently advance replay guard */
        CHECK(e2e_http_request(porth, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_adm,
                               ra.body ? ra.body : "{}", &rb) == 0 && rb.status == 503,
              "M6 S4-F7 transient import failure -> 503 (got %d)", rb.status);
        http_resp_free(&rb);

        /* S4-F7b: Retry exact same envelope -> MUST succeed 200 OK & preserve handle h1! */
        CHECK(e2e_http_request(porth, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_adm,
                               ra.body ? ra.body : "{}", &rb) == 0 &&
              rb.status == 200 && atomic_load(&hctx.import_calls) == 2 && hctx.stored_len > 0u &&
              rb.body && strstr(rb.body, "\"page_handle\":\"h1\"") != NULL &&
              strcmp(hctx.last_handle, "h1") == 0,
              "M6 S4-F7 retry after 503 -> 200 + handle h1 (got %d calls=%d body=%s)",
              rb.status, atomic_load(&hctx.import_calls), rb.body ? rb.body : "");
        http_resp_free(&rb);

        /* S4-F7c: Replay AFTER committed 200 -> 409 Conflict */
        CHECK(e2e_http_request(porth, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_adm,
                               ra.body ? ra.body : "{}", &rb) == 0 && rb.status == 409,
              "M6 S4-F7 replay after commit -> 409 (got %d)", rb.status);
        http_resp_free(&rb);
        http_resp_free(&ra);

        /* S4-F6: Independent hook-peer-2 exports SAME (tenant="t1", page_id=77, generation=1)
         * and imports into apph -> MUST succeed 200 OK (scoped by source_peer_id)! */
        CHECK(e2e_http_request(porth2, false, NULL, "POST", "/v1/internal/checkpoints/export", hdr_adm, req_json, &ra) == 0 &&
              ra.status == 200, "M6 peer-2 export -> 200 (got %d)", ra.status);
        CHECK(e2e_http_request(porth, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_adm,
                               ra.body ? ra.body : "{}", &rb) == 0 && rb.status == 200,
              "M6 S4-F6 independent peer-2 same (t1, page_id=77, gen=1) -> 200 (got %d body=%s)",
              rb.status, rb.body ? rb.body : "");
        http_resp_free(&rb);
        /* Replaying peer-2's frame -> 409 Conflict */
        CHECK(e2e_http_request(porth, false, NULL, "POST", "/v1/internal/checkpoints/import", hdr_adm,
                               ra.body ? ra.body : "{}", &rb) == 0 && rb.status == 409,
              "M6 S4-F6 peer-2 replay -> 409 (got %d)", rb.status);
        http_resp_free(&rb);
        http_resp_free(&ra);

        CHECK(tripi_server_app_shutdown(apph) == 0, "M6 shutdown");
        CHECK(tripi_server_app_shutdown(apph2) == 0, "M6 shutdown2");
        free(hctx.stored_blob);
        free(hctx2.stored_blob);
        pthread_mutex_destroy(&hctx.mu);
        pthread_mutex_destroy(&hctx2.mu);
    }

    /* M7 (P1-06): tripi_server_ckpt_routes_config_default() leaves max_body_bytes unset (0) so
     * tripi_server_ckpt_routes_init scales default max_body_bytes + base64 headroom when
     * MONGRELKV_MAX_BLOB_BYTES is raised, honors explicit 64 MiB/100 MiB caps, and fails closed on invalid env! */
    {
        unsetenv("TRIPI_MKKV_MAX_BLOB_BYTES");
        unsetenv("MONGRELKV_MAX_BLOB_BYTES");

        TriPiCkptRoutesConfig rcfg;
        tripi_server_ckpt_routes_config_default(&rcfg);
        CHECK(rcfg.max_body_bytes == 0u,
              "M7 config_default leaves max_body_bytes == 0 (unset sentinel, got %zu)", rcfg.max_body_bytes);
        rcfg.enabled         = true;
        rcfg.local_peer_id   = "m7-peer";
        rcfg.peer_secret     = (const uint8_t *)k_secret;
        rcfg.peer_secret_len = strlen(k_secret);

        TriPiCkptRoutesState rst;
        char cerr[256] = {0};
        CHECK(tripi_server_ckpt_routes_init(&rst, &rcfg, cerr, sizeof(cerr)) == 0 &&
              rst.max_body_bytes == TRIPI_CKPT_ROUTES_DEFAULT_MAX_BODY,
              "M7 unset env preserves 64 MiB default max_body_bytes (got %zu)", rst.max_body_bytes);
        tripi_server_ckpt_routes_destroy(&rst);

        const size_t blob_128m = 128u * 1024u * 1024u;
        const size_t exp_b64   = ((blob_128m + 2u) / 3u) * 4u + 65536u;
        setenv("MONGRELKV_MAX_BLOB_BYTES", "134217728", 1);
        /* Do NOT manually zero rcfg.max_body_bytes: tests production config_default() directly! */
        CHECK(tripi_server_ckpt_routes_init(&rst, &rcfg, cerr, sizeof(cerr)) == 0 &&
              rst.max_body_bytes == exp_b64,
              "M7 MONGRELKV_MAX_BLOB_BYTES=128MiB scales config_default max_body_bytes with b64 headroom (got %zu exp %zu)",
              rst.max_body_bytes, exp_b64);
        tripi_server_ckpt_routes_destroy(&rst);

        /* Explicit 64 MiB cap MUST NOT be overridden by MONGRELKV_MAX_BLOB_BYTES */
        rcfg.max_body_bytes = TRIPI_CKPT_ROUTES_DEFAULT_MAX_BODY;
        CHECK(tripi_server_ckpt_routes_init(&rst, &rcfg, cerr, sizeof(cerr)) == 0 &&
              rst.max_body_bytes == TRIPI_CKPT_ROUTES_DEFAULT_MAX_BODY,
              "M7 explicit 64 MiB max_body_bytes preserved under raised env cap (got %zu)", rst.max_body_bytes);
        tripi_server_ckpt_routes_destroy(&rst);

        rcfg.max_body_bytes = 100u * 1024u * 1024u;
        CHECK(tripi_server_ckpt_routes_init(&rst, &rcfg, cerr, sizeof(cerr)) == 0 &&
              rst.max_body_bytes == 100u * 1024u * 1024u,
              "M7 explicit max_body_bytes=100MiB honored under raised cap (got %zu)", rst.max_body_bytes);
        tripi_server_ckpt_routes_destroy(&rst);

        rcfg.max_body_bytes = 0u;
        setenv("MONGRELKV_MAX_BLOB_BYTES", "not_a_number", 1);
        CHECK(tripi_server_ckpt_routes_init(&rst, &rcfg, cerr, sizeof(cerr)) != 0,
              "M7 invalid MONGRELKV_MAX_BLOB_BYTES rejected fail-closed");
        unsetenv("MONGRELKV_MAX_BLOB_BYTES");
    }
    printf("  [PASS] Suite M Phase 5B live 2-replica checkpoint transfer (TV4S + MKKV v2 + CHSP/MHSP v1 + HMAC/replay + S4 admin)\n");
}

/* ---- Suite N: Phase 5C Image Edits & Variations (/v1/images/{edits,variations}) ---- */

static int p5_img_mock_vae_encode(const float *rgb_chw, int32_t w, int32_t h,
                                  float *out_lat, int32_t lw, int32_t lh,
                                  void *ctx, char *err, size_t err_cap) {
    (void)rgb_chw; (void)w; (void)h; (void)ctx; (void)err; (void)err_cap;
    size_t n = 16u * (size_t)lh * (size_t)lw;
    for (size_t i = 0u; i < n; i++) out_lat[i] = 0.25f;
    return 0;
}
static int p5_img_mock_denoise(const float *z, int32_t ch, int32_t lh, int32_t lw,
                               float sigma, int32_t step, int32_t total,
                               const char *prompt, float *out_pred, void *ctx,
                               char *err, size_t err_cap) {
    (void)z; (void)sigma; (void)step; (void)total; (void)prompt; (void)ctx; (void)err; (void)err_cap;
    size_t n = (size_t)ch * (size_t)lh * (size_t)lw;
    memset(out_pred, 0, n * sizeof(float));
    return 0;
}
static int p5_img_mock_vae_decode(const float *lat, int32_t lw, int32_t lh,
                                  float *out_rgb, int32_t w, int32_t h,
                                  void *ctx, char *err, size_t err_cap) {
    (void)lat; (void)lw; (void)lh; (void)ctx; (void)err; (void)err_cap;
    size_t hw = (size_t)w * (size_t)h;
    for (size_t i = 0u; i < hw; i++) {
        out_rgb[i]           =  0.5f;
        out_rgb[hw + i]      = -0.2f;
        out_rgb[2u * hw + i] =  0.3f;
    }
    return 0;
}

static bool p5_img_mock_has_enc(const void *vae) { (void)vae; return true; }
static int p5_img_mock_an_enc(void *vae, const float *rgb, int h, int w, bool norm, bool tile,
                              float *out, char *err, size_t err_cap) {
    (void)vae; (void)rgb; (void)norm; (void)tile; (void)err; (void)err_cap;
    size_t n = 16u * (size_t)(h / 8) * (size_t)(w / 8);
    for (size_t i = 0u; i < n; i++) out[i] = 0.25f;
    return 0;
}
static int p5_img_mock_an_dec(void *vae, const float *lat, int lh, int lw, bool unscale, bool tile,
                              float *out_f32, uint8_t *out_u8, char *err, size_t err_cap) {
    (void)vae; (void)lat; (void)unscale; (void)tile; (void)out_u8; (void)err; (void)err_cap;
    size_t hw = (size_t)(lh * 8) * (size_t)(lw * 8);
    for (size_t i = 0u; i < hw; i++) {
        out_f32[i] = 0.25f; out_f32[hw + i] = 0.0f; out_f32[2u * hw + i] = -0.25f;
    }
    return 0;
}
static int p5_img_mock_an_dit(void *dit, const float *lat, int bs, int lh, int lw, float sigma,
                              const float *ce, int cl, float *vo) {
    (void)dit; (void)lat; (void)sigma; (void)ce; (void)cl;
    memset(vo, 0, (size_t)bs * 16u * (size_t)lh * (size_t)lw * sizeof(float));
    return 0;
}
static int p5_img_mock_i4_enc(const void *vae, const float *rgb, int h, int w,
                              float *out, char *err, size_t err_cap) {
    (void)vae; (void)rgb; (void)err; (void)err_cap;
    size_t n = 32u * (size_t)(h / 8) * (size_t)(w / 8);
    for (size_t i = 0u; i < n; i++) out[i] = 0.125f;
    return 0;
}
static int p5_img_mock_i4_dec(const void *vae, const float *lat, int lh, int lw,
                              float *out_f32, uint8_t *out_u8, char *err, size_t err_cap) {
    (void)vae; (void)lat; (void)out_u8; (void)err; (void)err_cap;
    size_t hw = (size_t)(lh * 8) * (size_t)(lw * 8);
    for (size_t i = 0u; i < hw; i++) {
        out_f32[i] = 0.1f; out_f32[hw + i] = 0.2f; out_f32[2u * hw + i] = 0.3f;
    }
    return 0;
}
static int p5_img_mock_i4_dit(const void *dit, const float *llm, const float *x, int seq_len,
                              float t_s, const int32_t *pos, const int32_t *seg,
                              const int32_t *ind, float *vo) {
    (void)dit; (void)llm; (void)x; (void)t_s; (void)pos; (void)seg; (void)ind;
    memset(vo, 0, (size_t)seq_len * 128u * sizeof(float));
    return 0;
}
static int p5_img_i4_role_load_backend(const TriPiCatalogModelSpec *spec, void *dev_handle,
                                       TriPiModelRuntime *rt, uint64_t *out_actual_bytes,
                                       char *err_buf, size_t err_cap, void *user) {
    if (spec && spec->role == TRIPI_MODEL_ROLE_IMAGE) {
        memset(rt, 0, sizeof(*rt));
        snprintf(rt->model_id, sizeof(rt->model_id), "%s", spec->id);
        rt->role         = TRIPI_MODEL_ROLE_IMAGE;
        rt->is_ideogram4 = true;
        snprintf(rt->image_dir, sizeof(rt->image_dir), "/nonexistent/i4");
        if (out_actual_bytes) *out_actual_bytes = 64u * 1024u * 1024u;
        return 0;
    }
    return e2e_load_backend(spec, dev_handle, rt, out_actual_bytes, err_buf, err_cap, user);
}

static uint8_t *p5_build_multipart_img(const char *boundary,
                                       const uint8_t *img_png, size_t img_len,
                                       const uint8_t *mask_png, size_t mask_len,
                                       const char *prompt_opt,
                                       const char *model_opt,
                                       const char *resp_fmt_opt,
                                       size_t *out_len) {
    char *buf = NULL;
    size_t len = 0u, cap = 0u;
    char hdr[512];
    int n;

    n = snprintf(hdr, sizeof(hdr),
                 "--%s\r\n"
                 "Content-Disposition: form-data; name=\"image\"; filename=\"input.png\"\r\n"
                 "Content-Type: image/png\r\n\r\n", boundary);
    if (!append_bytes(&buf, &len, &cap, hdr, (size_t)n) ||
        !append_bytes(&buf, &len, &cap, (const char *)img_png, img_len) ||
        !append_bytes(&buf, &len, &cap, "\r\n", 2u)) { free(buf); return NULL; }

    if (mask_png && mask_len > 0u) {
        n = snprintf(hdr, sizeof(hdr),
                     "--%s\r\n"
                     "Content-Disposition: form-data; name=\"mask\"; filename=\"mask.png\"\r\n"
                     "Content-Type: image/png\r\n\r\n", boundary);
        if (!append_bytes(&buf, &len, &cap, hdr, (size_t)n) ||
            !append_bytes(&buf, &len, &cap, (const char *)mask_png, mask_len) ||
            !append_bytes(&buf, &len, &cap, "\r\n", 2u)) { free(buf); return NULL; }
    }
    if (prompt_opt) {
        n = snprintf(hdr, sizeof(hdr),
                     "--%s\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n%s\r\n",
                     boundary, prompt_opt);
        if (!append_bytes(&buf, &len, &cap, hdr, (size_t)n)) { free(buf); return NULL; }
    }
    if (model_opt) {
        n = snprintf(hdr, sizeof(hdr),
                     "--%s\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n%s\r\n",
                     boundary, model_opt);
        if (!append_bytes(&buf, &len, &cap, hdr, (size_t)n)) { free(buf); return NULL; }
    }
    if (resp_fmt_opt) {
        n = snprintf(hdr, sizeof(hdr),
                     "--%s\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n%s\r\n",
                     boundary, resp_fmt_opt);
        if (!append_bytes(&buf, &len, &cap, hdr, (size_t)n)) { free(buf); return NULL; }
    }
    n = snprintf(hdr, sizeof(hdr), "--%s--\r\n", boundary);
    if (!append_bytes(&buf, &len, &cap, hdr, (size_t)n)) { free(buf); return NULL; }
    if (out_len) *out_len = len;
    return (uint8_t *)buf;
}

static void run_p5_imgedit_e2e_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite N] Phase 5C /v1/images/edits & /v1/images/variations (streaming multipart, D4 url, 503/501)...\n");
    char art_dir[512];
    snprintf(art_dir, sizeof(art_dir), "%s/p5_imgedit_artifacts", workdir);
    (void)mkdir(art_dir, 0700);

    /* Create tiny valid 16x16 RGB PNG (for image) & 16x16 RGB mask PNG (luminance mask) */
    uint8_t img_rgb[16 * 16 * 3];
    uint8_t mask_rgb[16 * 16 * 3];
    for (int y = 0; y < 16; y++) {
        for (int x = 0; x < 16; x++) {
            size_t idx = (size_t)(y * 16 + x) * 3u;
            img_rgb[idx + 0u] = (uint8_t)(x * 16);
            img_rgb[idx + 1u] = (uint8_t)(y * 16);
            img_rgb[idx + 2u] = 128u;
            uint8_t mv = (x >= 8) ? 255u : 0u;
            mask_rgb[idx + 0u] = mv; mask_rgb[idx + 1u] = mv; mask_rgb[idx + 2u] = mv;
        }
    }
    uint8_t *img_png = NULL, *mask_png = NULL;
    size_t img_png_len = 0u, mask_png_len = 0u;
    REQUIRE(tripi_png_encode_mem(img_rgb, 16, 16, 3, &img_png, &img_png_len) == 0 && img_png != NULL, "N encode input PNG");
    REQUIRE(tripi_png_encode_mem(mask_rgb, 16, 16, 3, &mask_png, &mask_png_len) == 0 && mask_png != NULL, "N encode mask PNG");

    const char *bnd = "TriPiP5Boundary98765";
    char ct[128];
    snprintf(ct, sizeof(ct), "multipart/form-data; boundary=%s", bnd);

    /* N1. Unconfigured (chat-only server) -> 503 Service Unavailable */
    {
        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "n1-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "N1 cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog = &cat; cfg.backend_factory = &bf; cfg.ignore_env_auth = true;
        TriPiServerApp *app = NULL; uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "N1 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "N1 start: %s", err);

        size_t mlen = 0u;
        uint8_t *mp = p5_build_multipart_img(bnd, img_png, img_png_len, NULL, 0u, "edit prompt", NULL, "b64_json", &mlen);
        HttpResp r;
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/edits", ct, NULL, mp, mlen, false, &r) == 0 &&
              r.status == 503,
              "N1 unconfigured /v1/images/edits -> 503 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/variations", ct, NULL, mp, mlen, false, &r) == 0 &&
              r.status == 503,
              "N1 unconfigured /v1/images/variations -> 503 (got %d)", r.status);
        http_resp_free(&r);
        free(mp);
        CHECK(tripi_server_app_shutdown(app) == 0, "N1 shutdown");
    }

    /* N2 + N3. Configured registry (ready backend + missing-encoder backend) + D4 ArtifactStore */
    {
        TriPiImageEditRegistry *reg = tripi_image_edit_registry_create();
        REQUIRE(reg != NULL, "N2 create imgedit registry");
        TriPiImageEditBackend be_ok;
        memset(&be_ok, 0, sizeof(be_ok));
        be_ok.family            = TRIPI_IMG_FAMILY_ANIMA;
        be_ok.mode              = TRIPI_IMG_EDIT_MODE_MASKED_LATENT_BLEND;
        be_ok.encoder_ready     = true;
        be_ok.latent_channels   = 16;
        be_ok.vae_spatial_scale = 8;
        be_ok.vae_encode        = p5_img_mock_vae_encode;
        be_ok.denoise_step      = p5_img_mock_denoise;
        be_ok.vae_decode        = p5_img_mock_vae_decode;
        REQUIRE(tripi_image_edit_registry_register(reg, "anima-edit-ok", &be_ok, true) == TRIPI_IMGEDIT_OK,
                "N2 register ready backend");

        TriPiImageEditBackend be_noenc = be_ok;
        be_noenc.encoder_ready = false;
        REQUIRE(tripi_image_edit_registry_register(reg, "anima-no-encoder", &be_noenc, false) == TRIPI_IMGEDIT_OK,
                "N2 register decoder-only backend");

        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "n2-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "N2 cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog          = &cat;
        cfg.backend_factory  = &bf;
        cfg.ignore_env_auth  = true;
        cfg.artifacts_dir    = art_dir;
        cfg.imgedit_registry = reg;

        TriPiServerApp *app = NULL; uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "N2 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "N2 start: %s", err);

        HttpResp r;
        /* N2: Decoder-only model (missing VAE encoder) -> 501 Not Implemented */
        {
            size_t mlen = 0u;
            uint8_t *mp = p5_build_multipart_img(bnd, img_png, img_png_len, NULL, 0u,
                                                 "test edit", "anima-no-encoder", "b64_json", &mlen);
            CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/edits", ct, NULL, mp, mlen, false, &r) == 0 &&
                  r.status == 501,
                  "N2 missing VAE encoder -> 501 Not Implemented (got %d body=%s)", r.status, r.body ? r.body : "");
            http_resp_free(&r);
            free(mp);
        }

        /* N3a: Chunked streaming multipart POST /v1/images/edits (b64_json) -> 200 OK */
        {
            size_t mlen = 0u;
            uint8_t *mp = p5_build_multipart_img(bnd, img_png, img_png_len, mask_png, mask_png_len,
                                                 "add clouds", "anima-edit-ok", "b64_json", &mlen);
            CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/edits", ct, NULL, mp, mlen, true, &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "\"b64_json\"") != NULL,
                  "N3a chunked streaming multipart /v1/images/edits (b64_json) -> 200 (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);
            free(mp);
        }

        /* N3b: Streaming multipart POST /v1/images/edits (response_format=url -> D4 artifact) */
        {
            size_t mlen = 0u;
            uint8_t *mp = p5_build_multipart_img(bnd, img_png, img_png_len, mask_png, mask_png_len,
                                                 "bright sky", "anima-edit-ok", "url", &mlen);
            CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/edits", ct,
                                          "X-Tenant-Id: tenant-img\r\n", mp, mlen, true, &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "/v1/files/img-") != NULL,
                  "N3b /v1/images/edits response_format=url -> 200 + D4 URL (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            if (r.status == 200 && r.body) {
                TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                const TriPiJson *jd = jr ? tripi_json_get(jr, "data") : NULL;
                const char *url = (jd && jd->type == TRIPI_JSON_ARRAY && jd->v.arr.len == 1u)
                                ? tripi_json_get_str(jd->v.arr.items[0], "url", NULL) : NULL;
                CHECK(url && strncmp(url, "/v1/files/img-", 14u) == 0, "N3b D4 url=%s", url ? url : "(null)");
                if (url) {
                    HttpResp rf;
                    CHECK(e2e_http_request(port, false, NULL, "GET", url,
                                           "X-Tenant-Id: tenant-img\r\n", NULL, &rf) == 0 &&
                          rf.status == 200 && rf.body_len > 8u &&
                          (uint8_t)rf.body[0] == 0x89u && memcmp(rf.body + 1, "PNG", 3u) == 0,
                          "N3b D4 artifact PNG download -> 200 valid PNG (got %d len=%zu)", rf.status, rf.body_len);
                    http_resp_free(&rf);
                }
                tripi_json_free(jr);
            }
            http_resp_free(&r);
            free(mp);
        }

        /* N3c: POST /v1/images/variations (response_format=url -> D4 artifact) */
        {
            size_t mlen = 0u;
            uint8_t *mp = p5_build_multipart_img(bnd, img_png, img_png_len, NULL, 0u,
                                                 NULL, "anima-edit-ok", "url", &mlen);
            CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/variations", ct,
                                          "X-Tenant-Id: tenant-img\r\n", mp, mlen, false, &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "/v1/files/img-") != NULL,
                  "N3c /v1/images/variations response_format=url -> 200 + D4 URL (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);
            free(mp);
        }

        CHECK(tripi_server_app_shutdown(app) == 0, "N2 shutdown");
        tripi_image_edit_registry_destroy(reg);
    }

    /* N4. S4-F8 & S4-F9: Unconditioned Ideogram 4 & Anima edits fail closed with HTTP 501
     *     while unprompted /v1/images/variations keeps working! */
    {
        TriPiImageEditIdeogram4Ctx i4_uncond;
        tripi_image_edit_ideogram4_ctx_init(&i4_uncond);
        i4_uncond.vae             = (void *)(uintptr_t)1u;
        i4_uncond.cond_dit        = (void *)(uintptr_t)1u;
        i4_uncond.vae_has_encoder = p5_img_mock_has_enc;
        i4_uncond.vae_encode      = p5_img_mock_i4_enc;
        i4_uncond.vae_decode      = p5_img_mock_i4_dec;
        i4_uncond.dit_forward     = p5_img_mock_i4_dit;
        i4_uncond.patchify        = tripi_i4_latent_patchify;
        i4_uncond.unpatchify      = tripi_i4_latent_unpatchify;
        i4_uncond.build_meta      = tripi_i4_build_sequence_meta;
        i4_uncond.text_features   = NULL;
        i4_uncond.num_text_tokens = 0;

        TriPiImageEditAnimaCtx an_notext;
        tripi_image_edit_anima_ctx_init(&an_notext);
        an_notext.vae             = (void *)(uintptr_t)1u;
        an_notext.dit             = (void *)(uintptr_t)1u;
        an_notext.vae_has_encoder = p5_img_mock_has_enc;
        an_notext.vae_encode      = p5_img_mock_an_enc;
        an_notext.vae_decode      = p5_img_mock_an_dec;
        an_notext.dit_forward     = p5_img_mock_an_dit;
        an_notext.ctx_len         = 4;
        an_notext.ctx_dim         = 8;
        an_notext.cfg_scale       = 1.0f;

        char err[256] = {0};
        TriPiImageEditBackend be_i4_nt, be_an_nt;
        REQUIRE(tripi_image_edit_backend_init_ideogram4(&i4_uncond, &be_i4_nt, err, sizeof(err)) == TRIPI_IMGEDIT_OK, "N4 init i4");
        REQUIRE(tripi_image_edit_backend_init_anima(&an_notext, &be_an_nt, err, sizeof(err)) == TRIPI_IMGEDIT_OK, "N4 init anima");

        TriPiImageEditRegistry *reg = tripi_image_edit_registry_create();
        REQUIRE(reg != NULL, "N4 create reg");
        REQUIRE(tripi_image_edit_registry_register(reg, "ideogram4-uncond", &be_i4_nt, false) == TRIPI_IMGEDIT_OK, "N4 reg i4");
        REQUIRE(tripi_image_edit_registry_register(reg, "anima-notext", &be_an_nt, false) == TRIPI_IMGEDIT_OK, "N4 reg anima");

        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        char cjson[1024];
        snprintf(cjson, sizeof(cjson),
                 "{\"ram_budget_bytes\":1073741824,\"models\":["
                 "{\"id\":\"n4-chat\",\"model_path\":\"%s\",\"role\":\"chat\","
                 "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true},"
                 "{\"id\":\"i4-model-role\",\"model_path\":\"%s\",\"role\":\"image\","
                 "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}]}",
                 gguf_path, gguf_path);
        REQUIRE(tripi_model_catalog_parse_json(cjson, strlen(cjson), &cat, err, sizeof(err)) == 0, "N4 cat: %s", err);
        TriPiServerBackendFactory bf = { .load_backend = p5_img_i4_role_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog = &cat; cfg.backend_factory = &bf; cfg.ignore_env_auth = true;
        cfg.imgedit_registry = reg;

        TriPiServerApp *app = NULL; uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "N4 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "N4 start: %s", err);

        HttpResp r;
        size_t mlen = 0u;
        uint8_t *mp = p5_build_multipart_img(bnd, img_png, img_png_len, NULL, 0u,
                                             "make it blue", "i4-model-role", "b64_json", &mlen);
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/edits", ct, NULL, mp, mlen, false, &r) == 0 &&
              r.status == 501 && r.body &&
              strstr(r.body, "Ideogram 4 prompt-conditioned edits require text encoder features") != NULL,
              "N4 S4-F8 server_imgedit_resolve_backend Ideogram 4 /edits -> 501 (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);
        free(mp);

        mp = p5_build_multipart_img(bnd, img_png, img_png_len, NULL, 0u,
                                    "make it red", "ideogram4-uncond", "b64_json", &mlen);
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/edits", ct, NULL, mp, mlen, false, &r) == 0 &&
              r.status == 501 && r.body &&
              strstr(r.body, "Ideogram 4 prompt-conditioned edits require text encoder features") != NULL,
              "N4 S4-F8 registry Ideogram 4 without text_features /edits -> 501 (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);
        free(mp);

        mp = p5_build_multipart_img(bnd, img_png, img_png_len, NULL, 0u,
                                    NULL, "ideogram4-uncond", "b64_json", &mlen);
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/variations", ct, NULL, mp, mlen, false, &r) == 0 &&
              r.status == 200 && r.body && strstr(r.body, "\"b64_json\"") != NULL,
              "N4 S4-F8 Ideogram 4 unprompted /variations -> 200 (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);
        free(mp);

        mp = p5_build_multipart_img(bnd, img_png, img_png_len, NULL, 0u,
                                    "make it sunny", "anima-notext", "b64_json", &mlen);
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/edits", ct, NULL, mp, mlen, false, &r) == 0 &&
              r.status == 501 && r.body && strstr(r.body, "text encoder") != NULL,
              "N4 S4-F9 Anima without text encoder /edits -> 501 (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);
        free(mp);

        mp = p5_build_multipart_img(bnd, img_png, img_png_len, NULL, 0u,
                                    NULL, "anima-notext", "b64_json", &mlen);
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/images/variations", ct, NULL, mp, mlen, false, &r) == 0 &&
              r.status == 200 && r.body && strstr(r.body, "\"b64_json\"") != NULL,
              "N4 S4-F9 Anima unprompted /variations -> 200 (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);
        free(mp);

        CHECK(tripi_server_app_shutdown(app) == 0, "N4 shutdown");
        tripi_image_edit_registry_destroy(reg);
    }

    free(img_png);
    free(mask_png);
    printf("  [PASS] Suite N Phase 5C /v1/images/edits & /v1/images/variations\n");
}

/* ---- Suite O: Phase 5E-Audio (/v1/audio/{transcriptions,translations,speech}) ---- */

typedef struct {
    char     name[192];
    int      ndims;
    uint64_t dims[4];
    float   *data;
    size_t   n_elems;
} P5StTensor;

typedef struct {
    P5StTensor *items;
    size_t      len;
    size_t      cap;
} P5StBuilder;

static void p5_stb_free(P5StBuilder *b) {
    for (size_t i = 0u; i < b->len; i++) free(b->items[i].data);
    free(b->items);
    memset(b, 0, sizeof(*b));
}

static void p5_stb_add(P5StBuilder *b, const char *name, int ndims, const uint64_t *dims, const float *vals) {
    if (b->len >= b->cap) {
        size_t nc = b->cap ? b->cap * 2u : 64u;
        P5StTensor *ni = (P5StTensor *)realloc(b->items, nc * sizeof(*ni));
        if (!ni) return;
        b->items = ni; b->cap = nc;
    }
    P5StTensor *t = &b->items[b->len++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = ndims;
    size_t n = 1u;
    for (int i = 0; i < ndims; i++) { t->dims[i] = dims[i]; n *= (size_t)dims[i]; }
    t->n_elems = n;
    t->data = (float *)calloc(n, sizeof(float));
    if (t->data && vals) memcpy(t->data, vals, n * sizeof(float));
}

static void p5_stb_add_const(P5StBuilder *b, const char *name, int ndims, const uint64_t *dims, float c) {
    size_t n = 1u;
    for (int i = 0; i < ndims; i++) n *= (size_t)dims[i];
    float *tmp = (float *)malloc(n * sizeof(float));
    if (!tmp) return;
    for (size_t i = 0u; i < n; i++) tmp[i] = c;
    p5_stb_add(b, name, ndims, dims, tmp);
    free(tmp);
}

static void p5_stb_add_pat(P5StBuilder *b, const char *name, int ndims, const uint64_t *dims, float scale, uint32_t seed) {
    size_t n = 1u;
    for (int i = 0; i < ndims; i++) n *= (size_t)dims[i];
    float *tmp = (float *)malloc(n * sizeof(float));
    if (!tmp) return;
    uint32_t s = seed * 2654435761u + 1u;
    for (size_t i = 0u; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        tmp[i] = (((float)((s >> 16) & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
    }
    p5_stb_add(b, name, ndims, dims, tmp);
    free(tmp);
}

static bool p5_stb_write(const P5StBuilder *b, const char *path) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 4096u);
    tripi_jb_putc(&jb, '{');
    uint64_t off = 0u;
    for (size_t i = 0u; i < b->len; i++) {
        const P5StTensor *t = &b->items[i];
        uint64_t nb = (uint64_t)t->n_elems * 4u;
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, t->name);
        tripi_jb_puts(&jb, ":{\"dtype\":\"F32\",\"shape\":[");
        for (int d = 0; d < t->ndims; d++) {
            if (d > 0) tripi_jb_putc(&jb, ',');
            tripi_jb_printf(&jb, "%llu", (unsigned long long)t->dims[d]);
        }
        tripi_jb_printf(&jb, "],\"data_offsets\":[%llu,%llu]}",
                        (unsigned long long)off, (unsigned long long)(off + nb));
        off += nb;
    }
    tripi_jb_putc(&jb, '}');
    while ((jb.len & 7u) != 0u) tripi_jb_putc(&jb, ' ');
    FILE *fp = fopen(path, "wb");
    if (!fp) { tripi_jb_free(&jb); return false; }
    uint64_t hlen = (uint64_t)jb.len;
    bool ok = (fwrite(&hlen, 8u, 1u, fp) == 1u) && (fwrite(jb.buf, 1u, jb.len, fp) == jb.len);
    for (size_t i = 0u; ok && i < b->len; i++) {
        ok = (fwrite(b->items[i].data, sizeof(float), b->items[i].n_elems, fp) == b->items[i].n_elems);
    }
    if (fclose(fp) != 0) ok = false;
    tripi_jb_free(&jb);
    return ok;
}

static bool p5_write_text_file(const char *path, const char *s) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    size_t n = strlen(s);
    bool ok = (fwrite(s, 1u, n, fp) == n);
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static bool p5_write_tiny_whisper_dir(const char *dir) {
    (void)mkdir(dir, 0700);
    const uint32_t V = 32u, D = 16u, n_mels = 80u, ffn = 32u, max_src = 1500u, max_tgt = 16u;
    char p[640];
    snprintf(p, sizeof(p), "%.512s/config.json", dir);
    if (!p5_write_text_file(p,
            "{\"model_type\":\"whisper\",\"d_model\":16,\"encoder_layers\":1,\"decoder_layers\":1,"
            "\"encoder_attention_heads\":2,\"decoder_attention_heads\":2,"
            "\"encoder_ffn_dim\":32,\"decoder_ffn_dim\":32,\"num_mel_bins\":80,"
            "\"vocab_size\":32,\"max_source_positions\":1500,\"max_target_positions\":16,"
            "\"bos_token_id\":18,\"eos_token_id\":18,\"pad_token_id\":18,"
            "\"decoder_start_token_id\":19,\"scale_embedding\":false}")) return false;
    snprintf(p, sizeof(p), "%.512s/generation_config.json", dir);
    if (!p5_write_text_file(p,
            "{\"is_multilingual\":true,\"eos_token_id\":18,\"bos_token_id\":18,"
            "\"decoder_start_token_id\":19,\"no_timestamps_token_id\":27,\"prev_sot_token_id\":25,"
            "\"max_initial_timestamp_index\":3,"
            "\"lang_to_id\":{\"<|en|>\":20,\"<|fr|>\":21},"
            "\"task_to_id\":{\"translate\":22,\"transcribe\":23},"
            "\"suppress_tokens\":[19,22,23,24,25,26],\"begin_suppress_tokens\":[]}")) return false;
    snprintf(p, sizeof(p), "%.512s/vocab.json", dir);
    if (!p5_write_text_file(p,
            "{\"Hello\":0,\"\xc4\xa0world\":1,\"\xc4\xa0test\":2,\"!\":3,\"\xc4\xa0" "bonjour\":4,"
            "\"\xc3\xa9\":5,\"a\":6,\"b\":7,\"c\":8,\"d\":9,\"e\":10,\"f\":11,\"g\":12,"
            "\"h\":13,\"i\":14,\"j\":15,\"k\":16,\"l\":17}")) return false;
    snprintf(p, sizeof(p), "%.512s/added_tokens.json", dir);
    if (!p5_write_text_file(p,
            "{\"<|endoftext|>\":18,\"<|startoftranscript|>\":19,\"<|en|>\":20,\"<|fr|>\":21,"
            "\"<|translate|>\":22,\"<|transcribe|>\":23,\"<|startoflm|>\":24,\"<|startofprev|>\":25,"
            "\"<|nospeech|>\":26,\"<|notimestamps|>\":27,\"<|0.00|>\":28,\"<|0.02|>\":29,"
            "\"<|0.04|>\":30,\"<|0.06|>\":31}")) return false;

    float *emb  = (float *)calloc((size_t)V * D, sizeof(float));
    float *dpos = (float *)calloc((size_t)max_tgt * D, sizeof(float));
    const int ktoks[] = { 0, 1, 3, 18, 20, 21, 28, 30 };
    for (size_t i = 0u; i < 8u; i++) {
        emb[(size_t)ktoks[i] * D + i * 2u + 0u] =  1.0f;
        emb[(size_t)ktoks[i] * D + i * 2u + 1u] = -1.0f;
    }
    const int targets[5][2] = { {0, 20}, {3, 0}, {4, 1}, {5, 3}, {6, 18} };
    for (int t = 0; t < 5; t++) {
        for (uint32_t d = 0u; d < D; d++) {
            dpos[(size_t)targets[t][0] * D + d] = 20.0f * emb[(size_t)targets[t][1] * D + d];
        }
    }

    P5StBuilder sb; memset(&sb, 0, sizeof(sb));
    uint64_t s1[1] = { D }, s2[2], s3[3];
    s3[0] = D; s3[1] = n_mels; s3[2] = 3; p5_stb_add_pat(&sb, "model.encoder.conv1.weight", 3, s3, 0.02f, 11u);
    p5_stb_add_const(&sb, "model.encoder.conv1.bias", 1, s1, 0.0f);
    s3[0] = D; s3[1] = D; s3[2] = 3; p5_stb_add_pat(&sb, "model.encoder.conv2.weight", 3, s3, 0.02f, 12u);
    p5_stb_add_const(&sb, "model.encoder.conv2.bias", 1, s1, 0.0f);
    s2[0] = max_src; s2[1] = D; p5_stb_add_pat(&sb, "model.encoder.embed_positions.weight", 2, s2, 0.01f, 13u);
    p5_stb_add_const(&sb, "model.encoder.layer_norm.weight", 1, s1, 1.0f);
    p5_stb_add_const(&sb, "model.encoder.layer_norm.bias",   1, s1, 0.0f);
    s2[0] = D; s2[1] = D;
    p5_stb_add_pat(&sb, "model.encoder.layers.0.self_attn.q_proj.weight", 2, s2, 0.02f, 20u);
    p5_stb_add_const(&sb, "model.encoder.layers.0.self_attn.q_proj.bias", 1, s1, 0.0f);
    p5_stb_add_pat(&sb, "model.encoder.layers.0.self_attn.k_proj.weight", 2, s2, 0.02f, 30u);
    p5_stb_add_pat(&sb, "model.encoder.layers.0.self_attn.v_proj.weight", 2, s2, 0.02f, 40u);
    p5_stb_add_const(&sb, "model.encoder.layers.0.self_attn.v_proj.bias", 1, s1, 0.0f);
    p5_stb_add_pat(&sb, "model.encoder.layers.0.self_attn.out_proj.weight", 2, s2, 0.02f, 50u);
    p5_stb_add_const(&sb, "model.encoder.layers.0.self_attn.out_proj.bias", 1, s1, 0.0f);
    p5_stb_add_const(&sb, "model.encoder.layers.0.self_attn_layer_norm.weight", 1, s1, 1.0f);
    p5_stb_add_const(&sb, "model.encoder.layers.0.self_attn_layer_norm.bias",   1, s1, 0.0f);
    s2[0] = ffn; s2[1] = D; p5_stb_add_pat(&sb, "model.encoder.layers.0.fc1.weight", 2, s2, 0.02f, 60u);
    uint64_t sf1[1] = { ffn }; p5_stb_add_const(&sb, "model.encoder.layers.0.fc1.bias", 1, sf1, 0.0f);
    s2[0] = D; s2[1] = ffn; p5_stb_add_pat(&sb, "model.encoder.layers.0.fc2.weight", 2, s2, 0.02f, 70u);
    p5_stb_add_const(&sb, "model.encoder.layers.0.fc2.bias", 1, s1, 0.0f);
    p5_stb_add_const(&sb, "model.encoder.layers.0.final_layer_norm.weight", 1, s1, 1.0f);
    p5_stb_add_const(&sb, "model.encoder.layers.0.final_layer_norm.bias",   1, s1, 0.0f);

    s2[0] = V; s2[1] = D; p5_stb_add(&sb, "model.decoder.embed_tokens.weight", 2, s2, emb);
    s2[0] = max_tgt; s2[1] = D; p5_stb_add(&sb, "model.decoder.embed_positions.weight", 2, s2, dpos);
    p5_stb_add_const(&sb, "model.decoder.layer_norm.weight", 1, s1, 1.0f);
    p5_stb_add_const(&sb, "model.decoder.layer_norm.bias",   1, s1, 0.0f);
    s2[0] = D; s2[1] = D;
    p5_stb_add_pat(&sb, "model.decoder.layers.0.self_attn.q_proj.weight", 2, s2, 0.001f, 80u);
    p5_stb_add_const(&sb, "model.decoder.layers.0.self_attn.q_proj.bias", 1, s1, 0.0f);
    p5_stb_add_pat(&sb, "model.decoder.layers.0.self_attn.k_proj.weight", 2, s2, 0.001f, 81u);
    p5_stb_add_pat(&sb, "model.decoder.layers.0.self_attn.v_proj.weight", 2, s2, 0.001f, 82u);
    p5_stb_add_const(&sb, "model.decoder.layers.0.self_attn.v_proj.bias", 1, s1, 0.0f);
    p5_stb_add_pat(&sb, "model.decoder.layers.0.self_attn.out_proj.weight", 2, s2, 0.001f, 83u);
    p5_stb_add_const(&sb, "model.decoder.layers.0.self_attn.out_proj.bias", 1, s1, 0.0f);
    p5_stb_add_const(&sb, "model.decoder.layers.0.self_attn_layer_norm.weight", 1, s1, 1.0f);
    p5_stb_add_const(&sb, "model.decoder.layers.0.self_attn_layer_norm.bias",   1, s1, 0.0f);
    p5_stb_add_pat(&sb, "model.decoder.layers.0.encoder_attn.q_proj.weight", 2, s2, 0.001f, 90u);
    p5_stb_add_const(&sb, "model.decoder.layers.0.encoder_attn.q_proj.bias", 1, s1, 0.0f);
    p5_stb_add_pat(&sb, "model.decoder.layers.0.encoder_attn.k_proj.weight", 2, s2, 0.001f, 91u);
    p5_stb_add_pat(&sb, "model.decoder.layers.0.encoder_attn.v_proj.weight", 2, s2, 0.001f, 92u);
    p5_stb_add_const(&sb, "model.decoder.layers.0.encoder_attn.v_proj.bias", 1, s1, 0.0f);
    p5_stb_add_pat(&sb, "model.decoder.layers.0.encoder_attn.out_proj.weight", 2, s2, 0.001f, 93u);
    p5_stb_add_const(&sb, "model.decoder.layers.0.encoder_attn.out_proj.bias", 1, s1, 0.0f);
    p5_stb_add_const(&sb, "model.decoder.layers.0.encoder_attn_layer_norm.weight", 1, s1, 1.0f);
    p5_stb_add_const(&sb, "model.decoder.layers.0.encoder_attn_layer_norm.bias",   1, s1, 0.0f);
    s2[0] = ffn; s2[1] = D; p5_stb_add_pat(&sb, "model.decoder.layers.0.fc1.weight", 2, s2, 0.001f, 100u);
    p5_stb_add_const(&sb, "model.decoder.layers.0.fc1.bias", 1, sf1, 0.0f);
    s2[0] = D; s2[1] = ffn; p5_stb_add_pat(&sb, "model.decoder.layers.0.fc2.weight", 2, s2, 0.001f, 110u);
    p5_stb_add_const(&sb, "model.decoder.layers.0.fc2.bias", 1, s1, 0.0f);
    p5_stb_add_const(&sb, "model.decoder.layers.0.final_layer_norm.weight", 1, s1, 1.0f);
    p5_stb_add_const(&sb, "model.decoder.layers.0.final_layer_norm.bias",   1, s1, 0.0f);

    snprintf(p, sizeof(p), "%.512s/model.safetensors", dir);
    bool ok = p5_stb_write(&sb, p);
    p5_stb_free(&sb);
    free(emb); free(dpos);
    return ok;
}

static void p5_add_wn_conv(P5StBuilder *sb, const char *pfx, uint64_t d0, uint64_t d1, uint64_t d2, bool bias, uint32_t seed) {
    char k[256];
    uint64_t shg[3] = { d0, 1, 1 }, shv[3] = { d0, d1, d2 };
    snprintf(k, sizeof(k), "%s.weight_g", pfx); p5_stb_add_const(sb, k, 3, shg, 0.5f);
    snprintf(k, sizeof(k), "%s.weight_v", pfx); p5_stb_add_pat(sb, k, 3, shv, 0.1f, seed);
    if (bias) { uint64_t shb[1] = { d0 }; snprintf(k, sizeof(k), "%s.bias", pfx); p5_stb_add_const(sb, k, 1, shb, 0.01f); }
}
static void p5_add_wn_convt(P5StBuilder *sb, const char *pfx, uint64_t ci, uint64_t cog, uint64_t ksz, uint64_t bd, uint32_t seed) {
    char k[256];
    uint64_t shg[3] = { ci, 1, 1 }, shv[3] = { ci, cog, ksz }, shb[1] = { bd };
    snprintf(k, sizeof(k), "%s.weight_g", pfx); p5_stb_add_const(sb, k, 3, shg, 0.5f);
    snprintf(k, sizeof(k), "%s.weight_v", pfx); p5_stb_add_pat(sb, k, 3, shv, 0.1f, seed);
    snprintf(k, sizeof(k), "%s.bias", pfx);     p5_stb_add_const(sb, k, 1, shb, 0.0f);
}
static void p5_add_bilstm(P5StBuilder *sb, const char *pfx, uint64_t in_d, uint64_t h_d, uint32_t seed) {
    char k[256];
    uint64_t sih[2] = { 4 * h_d, in_d }, shh[2] = { 4 * h_d, h_d }, sb1[1] = { 4 * h_d };
    snprintf(k, sizeof(k), "%s.weight_ih_l0", pfx); p5_stb_add_pat(sb, k, 2, sih, 0.05f, seed);
    snprintf(k, sizeof(k), "%s.weight_hh_l0", pfx); p5_stb_add_pat(sb, k, 2, shh, 0.05f, seed + 1u);
    snprintf(k, sizeof(k), "%s.bias_ih_l0", pfx);   p5_stb_add_const(sb, k, 1, sb1, 0.0f);
    snprintf(k, sizeof(k), "%s.bias_hh_l0", pfx);   p5_stb_add_const(sb, k, 1, sb1, 0.0f);
    snprintf(k, sizeof(k), "%s.weight_ih_l0_reverse", pfx); p5_stb_add_pat(sb, k, 2, sih, 0.05f, seed + 2u);
    snprintf(k, sizeof(k), "%s.weight_hh_l0_reverse", pfx); p5_stb_add_pat(sb, k, 2, shh, 0.05f, seed + 3u);
    snprintf(k, sizeof(k), "%s.bias_ih_l0_reverse", pfx);   p5_stb_add_const(sb, k, 1, sb1, 0.0f);
    snprintf(k, sizeof(k), "%s.bias_hh_l0_reverse", pfx);   p5_stb_add_const(sb, k, 1, sb1, 0.0f);
}
static void p5_add_lin(P5StBuilder *sb, const char *pfx, uint64_t od, uint64_t id, uint32_t seed) {
    char k[256]; uint64_t sw[2] = { od, id }, sb1[1] = { od };
    snprintf(k, sizeof(k), "%s.weight", pfx); p5_stb_add_pat(sb, k, 2, sw, 0.05f, seed);
    snprintf(k, sizeof(k), "%s.bias", pfx);   p5_stb_add_const(sb, k, 1, sb1, 0.0f);
}
static void p5_add_adain_blk(P5StBuilder *sb, const char *pfx, uint64_t di, uint64_t do_, uint64_t sd, bool up, uint32_t seed) {
    char k[256];
    snprintf(k, sizeof(k), "%s.conv1", pfx);    p5_add_wn_conv(sb, k, do_, di, 3, true, seed);
    snprintf(k, sizeof(k), "%s.conv2", pfx);    p5_add_wn_conv(sb, k, do_, do_, 3, true, seed + 1u);
    snprintf(k, sizeof(k), "%s.norm1.fc", pfx); p5_add_lin(sb, k, di * 2u, sd, seed + 2u);
    snprintf(k, sizeof(k), "%s.norm2.fc", pfx); p5_add_lin(sb, k, do_ * 2u, sd, seed + 3u);
    if (di != do_) { snprintf(k, sizeof(k), "%s.conv1x1", pfx); p5_add_wn_conv(sb, k, do_, di, 1, false, seed + 4u); }
    if (up)        { snprintf(k, sizeof(k), "%s.pool", pfx);    p5_add_wn_convt(sb, k, di, 1, 3, di, seed + 5u); }
}
static void p5_add_resblk1(P5StBuilder *sb, const char *pfx, uint64_t ch, uint64_t ks, uint64_t sd, uint32_t seed) {
    char k[256]; uint64_t sha[3] = { 1, ch, 1 };
    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "%s.convs1.%d", pfx, i);    p5_add_wn_conv(sb, k, ch, ch, ks, true, seed + (uint32_t)i * 6u);
        snprintf(k, sizeof(k), "%s.convs2.%d", pfx, i);    p5_add_wn_conv(sb, k, ch, ch, ks, true, seed + (uint32_t)i * 6u + 1u);
        snprintf(k, sizeof(k), "%s.adain1.%d.fc", pfx, i); p5_add_lin(sb, k, ch * 2u, sd, seed + (uint32_t)i * 6u + 2u);
        snprintf(k, sizeof(k), "%s.adain2.%d.fc", pfx, i); p5_add_lin(sb, k, ch * 2u, sd, seed + (uint32_t)i * 6u + 3u);
        snprintf(k, sizeof(k), "%s.alpha1.%d", pfx, i);    p5_stb_add_const(sb, k, 3, sha, 1.0f);
        snprintf(k, sizeof(k), "%s.alpha2.%d", pfx, i);    p5_stb_add_const(sb, k, 3, sha, 1.0f);
    }
}

static bool p5_write_tiny_kokoro_dir(const char *dir) {
    (void)mkdir(dir, 0700);
    char vdir[640], p[640];
    snprintf(vdir, sizeof(vdir), "%.512s/voices", dir);
    (void)mkdir(vdir, 0700);

    const uint32_t NT = 178u, PE = 8u, PH = 8u, PI = 16u, MP = 64u;
    const uint32_t H = 8u, S = 4u, EC = 16u, AC = 4u, UP0 = 8u, NFFT = 8u;

    snprintf(p, sizeof(p), "%.512s/config.json", dir);
    if (!p5_write_text_file(p,
            "{\"n_token\":178,\"hidden_dim\":8,\"style_dim\":4,\"n_layer\":3,\"max_dur\":4,"
            "\"text_encoder_kernel_size\":5,\"n_mels\":16,"
            "\"plbert\":{\"hidden_size\":8,\"num_attention_heads\":2,\"intermediate_size\":16,"
            "\"max_position_embeddings\":64,\"num_hidden_layers\":2},"
            "\"istftnet\":{\"upsample_initial_channel\":8,\"upsample_rates\":[4,2],"
            "\"upsample_kernel_sizes\":[8,4],\"gen_istft_n_fft\":8,\"gen_istft_hop_size\":2,"
            "\"resblock_kernel_sizes\":[3,5,7],"
            "\"resblock_dilation_sizes\":[[1,3,5],[1,3,5],[1,3,5]]}}")) return false;

    P5StBuilder sb; memset(&sb, 0, sizeof(sb));
    uint64_t s1[1], s2[2], s3[3];
    char k[256];
    s2[0] = NT; s2[1] = PE; p5_stb_add_pat(&sb, "bert.embeddings.word_embeddings.weight", 2, s2, 0.1f, 1u);
    s2[0] = MP; s2[1] = PE; p5_stb_add_pat(&sb, "bert.embeddings.position_embeddings.weight", 2, s2, 0.05f, 2u);
    s2[0] = 2;  s2[1] = PE; p5_stb_add_const(&sb, "bert.embeddings.token_type_embeddings.weight", 2, s2, 0.0f);
    s1[0] = PE; p5_stb_add_const(&sb, "bert.embeddings.LayerNorm.weight", 1, s1, 1.0f);
    p5_stb_add_const(&sb, "bert.embeddings.LayerNorm.bias", 1, s1, 0.0f);
    p5_add_lin(&sb, "bert.encoder.embedding_hidden_mapping_in", PH, PE, 3u);
    const char *ap = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    snprintf(k, sizeof(k), "%s.attention.query", ap); p5_add_lin(&sb, k, PH, PH, 4u);
    snprintf(k, sizeof(k), "%s.attention.key", ap);   p5_add_lin(&sb, k, PH, PH, 5u);
    snprintf(k, sizeof(k), "%s.attention.value", ap); p5_add_lin(&sb, k, PH, PH, 6u);
    snprintf(k, sizeof(k), "%s.attention.dense", ap); p5_add_lin(&sb, k, PH, PH, 7u);
    s1[0] = PH;
    snprintf(k, sizeof(k), "%s.attention.LayerNorm.weight", ap); p5_stb_add_const(&sb, k, 1, s1, 1.0f);
    snprintf(k, sizeof(k), "%s.attention.LayerNorm.bias", ap);   p5_stb_add_const(&sb, k, 1, s1, 0.0f);
    snprintf(k, sizeof(k), "%s.ffn", ap);        p5_add_lin(&sb, k, PI, PH, 8u);
    snprintf(k, sizeof(k), "%s.ffn_output", ap); p5_add_lin(&sb, k, PH, PI, 9u);
    snprintf(k, sizeof(k), "%s.full_layer_layer_norm.weight", ap); p5_stb_add_const(&sb, k, 1, s1, 1.0f);
    snprintf(k, sizeof(k), "%s.full_layer_layer_norm.bias", ap);   p5_stb_add_const(&sb, k, 1, s1, 0.0f);
    p5_add_lin(&sb, "bert.pooler", PH, PH, 10u);
    p5_add_lin(&sb, "bert_encoder", H, PH, 11u);

    s2[0] = NT; s2[1] = H; p5_stb_add_pat(&sb, "text_encoder.embedding.weight", 2, s2, 0.1f, 12u);
    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.0", i); p5_add_wn_conv(&sb, k, H, H, 5, true, 20u + (uint32_t)i);
        s1[0] = H;
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.1.gamma", i); p5_stb_add_const(&sb, k, 1, s1, 1.0f);
        snprintf(k, sizeof(k), "text_encoder.cnn.%d.1.beta", i);  p5_stb_add_const(&sb, k, 1, s1, 0.0f);
    }
    p5_add_bilstm(&sb, "text_encoder.lstm", H, H / 2u, 30u);

    for (int i = 0; i < 3; i++) {
        snprintf(k, sizeof(k), "predictor.text_encoder.lstms.%d", 2 * i);
        p5_add_bilstm(&sb, k, H + S, H / 2u, 40u + (uint32_t)i * 4u);
        snprintf(k, sizeof(k), "predictor.text_encoder.lstms.%d.fc", 2 * i + 1);
        p5_add_lin(&sb, k, H * 2u, S, 60u + (uint32_t)i);
    }
    p5_add_bilstm(&sb, "predictor.lstm", H + S, H / 2u, 70u);
    p5_add_lin(&sb, "predictor.duration_proj.linear_layer", 4u, H, 75u);
    p5_add_bilstm(&sb, "predictor.shared", H + S, H / 2u, 80u);
    p5_add_adain_blk(&sb, "predictor.F0.0", H, H, S, false, 90u);
    p5_add_adain_blk(&sb, "predictor.F0.1", H, H / 2u, S, true, 100u);
    p5_add_adain_blk(&sb, "predictor.F0.2", H / 2u, H / 2u, S, false, 110u);
    s3[0] = 1; s3[1] = H / 2u; s3[2] = 1;
    p5_stb_add_pat(&sb, "predictor.F0_proj.weight", 3, s3, 0.1f, 115u);
    s1[0] = 1; p5_stb_add_const(&sb, "predictor.F0_proj.bias", 1, s1, 220.0f);
    p5_add_adain_blk(&sb, "predictor.N.0", H, H, S, false, 120u);
    p5_add_adain_blk(&sb, "predictor.N.1", H, H / 2u, S, true, 130u);
    p5_add_adain_blk(&sb, "predictor.N.2", H / 2u, H / 2u, S, false, 140u);
    p5_stb_add_pat(&sb, "predictor.N_proj.weight", 3, s3, 0.1f, 145u);
    p5_stb_add_const(&sb, "predictor.N_proj.bias", 1, s1, 0.0f);

    p5_add_adain_blk(&sb, "decoder.encode", H + 2u, EC, S, false, 150u);
    p5_add_adain_blk(&sb, "decoder.decode.0", EC + AC + 2u, EC, S, false, 160u);
    p5_add_adain_blk(&sb, "decoder.decode.1", EC + AC + 2u, EC, S, false, 170u);
    p5_add_adain_blk(&sb, "decoder.decode.2", EC + AC + 2u, EC, S, false, 180u);
    p5_add_adain_blk(&sb, "decoder.decode.3", EC + AC + 2u, UP0, S, true, 190u);
    p5_add_wn_conv(&sb, "decoder.F0_conv", 1, 1, 3, true, 200u);
    p5_add_wn_conv(&sb, "decoder.N_conv",  1, 1, 3, true, 201u);
    p5_add_wn_conv(&sb, "decoder.asr_res.0", AC, H, 1, true, 202u);

    p5_add_lin(&sb, "decoder.generator.m_source.l_linear", 1u, 9u, 210u);
    p5_add_wn_convt(&sb, "decoder.generator.ups.0", UP0, UP0 / 2u, 8u, UP0 / 2u, 220u);
    p5_add_wn_convt(&sb, "decoder.generator.ups.1", UP0 / 2u, UP0 / 4u, 4u, UP0 / 4u, 225u);
    s3[0] = UP0 / 2u; s3[1] = NFFT + 2u; s3[2] = 4u;
    p5_stb_add_pat(&sb, "decoder.generator.noise_convs.0.weight", 3, s3, 0.05f, 230u);
    s1[0] = UP0 / 2u; p5_stb_add_const(&sb, "decoder.generator.noise_convs.0.bias", 1, s1, 0.0f);
    s3[0] = UP0 / 4u; s3[1] = NFFT + 2u; s3[2] = 1u;
    p5_stb_add_pat(&sb, "decoder.generator.noise_convs.1.weight", 3, s3, 0.05f, 231u);
    s1[0] = UP0 / 4u; p5_stb_add_const(&sb, "decoder.generator.noise_convs.1.bias", 1, s1, 0.0f);
    p5_add_resblk1(&sb, "decoder.generator.noise_res.0", UP0 / 2u, 7u, S, 240u);
    p5_add_resblk1(&sb, "decoder.generator.noise_res.1", UP0 / 4u, 11u, S, 260u);
    const uint64_t rks[3] = { 3u, 5u, 7u };
    for (int i = 0; i < 2; i++) {
        uint64_t ch = UP0 >> (i + 1);
        for (int j = 0; j < 3; j++) {
            snprintf(k, sizeof(k), "decoder.generator.resblocks.%d", i * 3 + j);
            p5_add_resblk1(&sb, k, ch, rks[j], S, 300u + (uint32_t)(i * 3 + j) * 20u);
        }
    }
    p5_add_wn_conv(&sb, "decoder.generator.conv_post", NFFT + 2u, UP0 / 4u, 7u, true, 500u);

    snprintf(p, sizeof(p), "%.512s/kokoro-v1_0.safetensors", dir);
    bool ok = p5_stb_write(&sb, p);
    p5_stb_free(&sb);
    if (!ok) return false;

    P5StBuilder vsb; memset(&vsb, 0, sizeof(vsb));
    uint64_t vsh[3] = { 510u, 1u, S * 2u };
    p5_stb_add_pat(&vsb, "voice", 3, vsh, 0.25f, 900u);
    snprintf(p, sizeof(p), "%.512s/voices/af_heart.safetensors", dir);
    ok = p5_stb_write(&vsb, p);
    p5_stb_free(&vsb);
    return ok;
}

static uint8_t *p5_make_wav(size_t *out_len) {
    const uint32_t sr = 16000u;
    const size_t n = 4000u; /* 0.25s */
    float *pcm = (float *)malloc(n * sizeof(float));
    if (!pcm) return NULL;
    for (size_t i = 0u; i < n; i++) pcm[i] = 0.3f * sinf((float)(2.0 * 3.14159265358979323846 * 440.0 * (double)i / (double)sr));
    uint8_t *wav = NULL;
    char err[128] = {0};
    (void)tripi_audio_wav_encode_pcm16(pcm, n, sr, TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES,
                                       NULL, &wav, out_len, err, sizeof(err));
    free(pcm);
    return wav;
}

static void run_p5_audio_e2e_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite O] Phase 5E-Audio /v1/audio/{transcriptions,translations,speech} (multipart WAV, buffered+stream, 503)...\n");

    uint8_t *wav = NULL; size_t wav_len = 0u;
    wav = p5_make_wav(&wav_len);
    REQUIRE(wav != NULL && wav_len > 44u, "O make test WAV");

    const char *bnd = "TriPiAudioBnd42";
    char mp_ct[128];
    snprintf(mp_ct, sizeof(mp_ct), "multipart/form-data; boundary=%s", bnd);
    char *mp_body = NULL; size_t mp_len = 0u, mp_cap = 0u;
    {
        char h[512];
        int n = snprintf(h, sizeof(h),
                         "--%s\r\n"
                         "Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n"
                         "Content-Type: audio/wav\r\n\r\n", bnd);
        (void)append_bytes(&mp_body, &mp_len, &mp_cap, h, (size_t)n);
        (void)append_bytes(&mp_body, &mp_len, &mp_cap, (const char *)wav, wav_len);
        n = snprintf(h, sizeof(h),
                     "\r\n--%s\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n"
                     "--%s--\r\n", bnd, bnd);
        (void)append_bytes(&mp_body, &mp_len, &mp_cap, h, (size_t)n);
    }

    /* O1. Unconfigured -> 503 Service Unavailable across all 3 /v1/audio routes */
    {
        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "o1-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "O1 cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog = &cat; cfg.backend_factory = &bf; cfg.ignore_env_auth = true;
        TriPiServerApp *app = NULL; uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "O1 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "O1 start: %s", err);

        HttpResp r;
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/audio/transcriptions", mp_ct, NULL,
                                      (const uint8_t *)mp_body, mp_len, false, &r) == 0 && r.status == 503,
              "O1 unconfigured /v1/audio/transcriptions -> 503 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/audio/translations", mp_ct, NULL,
                                      (const uint8_t *)mp_body, mp_len, false, &r) == 0 && r.status == 503,
              "O1 unconfigured /v1/audio/translations -> 503 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/audio/speech", NULL,
                               "{\"model\":\"kokoro-82m\",\"input\":\"hi\",\"voice\":\"af_heart\"}", &r) == 0 &&
              r.status == 503,
              "O1 unconfigured /v1/audio/speech -> 503 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(tripi_server_app_shutdown(app) == 0, "O1 shutdown");
    }

    /* O2. Configured with real synthetic HF Whisper SafeTensors + real synthetic Kokoro SafeTensors */
    {
        char wdir[512], kdir[512];
        snprintf(wdir, sizeof(wdir), "%s/p5_whisper_hf", workdir);
        snprintf(kdir, sizeof(kdir), "%s/p5_kokoro_hf",  workdir);
        REQUIRE(p5_write_tiny_whisper_dir(wdir), "O2 write synthetic Whisper HF dir");
        REQUIRE(p5_write_tiny_kokoro_dir(kdir),  "O2 write synthetic Kokoro dir");

        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "o2-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "O2 cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog            = &cat;
        cfg.backend_factory    = &bf;
        cfg.ignore_env_auth    = true;
        cfg.whisper_model_path = wdir;
        cfg.kokoro_model_path  = kdir;
        cfg.audio_threads      = 2;

        TriPiServerApp *app = NULL; uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "O2 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "O2 start: %s", err);

        HttpResp r;
        /* O2a: POST /v1/audio/transcriptions (multipart WAV -> verbose_json) */
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/audio/transcriptions", mp_ct, NULL,
                                      (const uint8_t *)mp_body, mp_len, false, &r) == 0 &&
              r.status == 200 && r.body && strstr(r.body, "Hello world!") != NULL &&
              strstr(r.body, "\"language\":\"en\"") != NULL,
              "O2a /v1/audio/transcriptions -> 200 Hello world! (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* O2b: POST /v1/audio/translations (raw audio/wav -> json) */
        CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/audio/translations", "audio/wav", NULL,
                                      wav, wav_len, false, &r) == 0 &&
              r.status == 200 && r.body && strstr(r.body, "Hello world!") != NULL,
              "O2b /v1/audio/translations -> 200 Hello world! (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* O2c: POST /v1/audio/speech (buffered WAV) */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/audio/speech", NULL,
                               "{\"model\":\"kokoro-82m\",\"input\":\"Hello world.\",\"voice\":\"af_heart\",\"response_format\":\"wav\"}",
                               &r) == 0 &&
              r.status == 200 && header_contains_ci(r.headers, "audio/wav") &&
              r.body_len > 44u && memcmp(r.body, "RIFF", 4u) == 0 && memcmp(r.body + 8, "WAVE", 4u) == 0,
              "O2c /v1/audio/speech buffered WAV -> 200 valid RIFF/WAVE (got %d len=%zu)", r.status, r.body_len);
        http_resp_free(&r);

        /* O2d: POST /v1/audio/speech (chunked streaming PCM) */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/audio/speech", NULL,
                               "{\"model\":\"kokoro-82m\",\"input\":\"Hello world. Testing stream.\",\"voice\":\"af_heart\",\"response_format\":\"pcm\",\"stream\":true}",
                               &r) == 0 &&
              r.status == 200 && header_contains_ci(r.headers, "transfer-encoding: chunked") &&
              r.body_len > 0u && (r.body_len % 2u) == 0u,
              "O2d /v1/audio/speech chunked streaming PCM -> 200 (got %d len=%zu)", r.status, r.body_len);
        http_resp_free(&r);

        CHECK(tripi_server_app_shutdown(app) == 0, "O2 shutdown");
    }

    free(mp_body);
    free(wav);
    printf("  [PASS] Suite O Phase 5E-Audio /v1/audio/{transcriptions,translations,speech}\n");
}

/* ---- Suite P: Phase 5E-Video (/v1/videos/generations*) ---- */

typedef struct {
    _Atomic int slow_started;
    _Atomic int slow_cancelled;
} P5VideoMockCtx;

static TriPiVideoError p5_video_mock_exec(const TriPiVideoAsyncReq *req,
                                          const TriPiVideoCancelToken *cancel,
                                          TriPiVideoProgressFn on_progress,
                                          void *progress_ctx,
                                          TriPiVideoAsyncOutput *out,
                                          void *backend_ctx,
                                          char *err,
                                          size_t err_cap) {
    P5VideoMockCtx *vc = (P5VideoMockCtx *)backend_ctx;
    if (req && strstr(req->prompt, "SLOW_CANCEL") != NULL) {
        if (vc) atomic_store(&vc->slow_started, 1);
        for (int i = 0; i < 400; i++) {
            if (tripi_video_cancel_is_set(cancel)) {
                if (vc) atomic_store(&vc->slow_cancelled, 1);
                if (err && err_cap > 0u) snprintf(err, err_cap, "cancelled by client");
                return TRIPI_VIDEO_ERR_CANCELLED;
            }
            usleep(10000);
        }
    }

    uint32_t w = req->width ? req->width : 32u;
    uint32_t h = req->height ? req->height : 32u;
    uint32_t nf = req->n_frames ? req->n_frames : 5u;
    uint32_t fps = req->fps ? req->fps : 16u;
    if (on_progress) {
        TriPiVideoProgress prog;
        memset(&prog, 0, sizeof(prog));
        prog.phase = TRIPI_VIDEO_PHASE_DENOISE;
        prog.current_step = 1u;
        prog.total_steps = req->steps ? req->steps : 2u;
        prog.progress = 0.5;
        prog.stage_rss_bytes = 1024u;
        prog.peak_rss_bytes = 1024u;
        on_progress(&prog, progress_ctx);
        prog.phase = TRIPI_VIDEO_PHASE_VAE_DECODE;
        prog.current_step = 1u;
        prog.total_steps = 1u;
        prog.progress = 0.9;
        on_progress(&prog, progress_ctx);
    }

    size_t frame_bytes = (size_t)w * (size_t)h * 3u;
    uint8_t *frames = (uint8_t *)malloc((size_t)nf * frame_bytes);
    if (!frames) return TRIPI_VIDEO_ERR_OOM;
    for (uint32_t f = 0u; f < nf; f++) {
        for (uint32_t y = 0u; y < h; y++) {
            for (uint32_t x = 0u; x < w; x++) {
                size_t idx = (size_t)f * frame_bytes + ((size_t)y * w + x) * 3u;
                frames[idx + 0u] = (uint8_t)((x * 8u + f * 30u) & 0xFFu);
                frames[idx + 1u] = (uint8_t)((y * 8u) & 0xFFu);
                frames[idx + 2u] = 180u;
            }
        }
    }

    uint8_t *avi = NULL; size_t avi_len = 0u;
    TriPiVideoError rc = tripi_wan21_mux_avi_mjpeg(frames, nf, w, h, fps, 85, cancel,
                                                   &avi, &avi_len, err, err_cap);
    uint8_t *poster = NULL; size_t poster_len = 0u;
    if (rc == TRIPI_VIDEO_OK) {
        (void)tripi_png_encode_mem(frames, (int)w, (int)h, 3, &poster, &poster_len);
    }
    free(frames);
    if (rc != TRIPI_VIDEO_OK) {
        free(avi); free(poster);
        return rc;
    }
    out->data           = avi;
    out->data_len       = avi_len;
    out->poster_png     = poster;
    out->poster_png_len = poster_len;
    out->width          = w;
    out->height         = h;
    out->n_frames       = nf;
    out->fps            = fps;
    snprintf(out->content_type, sizeof(out->content_type), "video/x-msvideo");
    snprintf(out->filename, sizeof(out->filename), "tripi_e2e.avi");
    return TRIPI_VIDEO_OK;
}

static void run_p5_video_e2e_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite P] Phase 5E-Video /v1/videos/generations* (async 202 + D4 AVI, sync 200, DELETE cancel, 501)...\n");
    char art_dir[512];
    snprintf(art_dir, sizeof(art_dir), "%s/p5_video_artifacts", workdir);
    (void)mkdir(art_dir, 0700);

    /* P1. Unconfigured -> 501 Not Implemented */
    {
        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "p1-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "P1 cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog = &cat; cfg.backend_factory = &bf; cfg.ignore_env_auth = true;
        TriPiServerApp *app = NULL; uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "P1 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "P1 start: %s", err);

        HttpResp r;
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", NULL,
                               "{\"prompt\":\"ocean waves\",\"width\":32,\"height\":32,\"n_frames\":5}", &r) == 0 &&
              r.status == 501,
              "P1 unconfigured /v1/videos/generations -> 501 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(tripi_server_app_shutdown(app) == 0, "P1 shutdown");
    }

    /* P2. Configured with D4 TriPiArtifactStore + fast Wan 2.1 MJPEG-in-AVI backend */
    {
        P5VideoMockCtx vctx; memset(&vctx, 0, sizeof(vctx));
        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "p2-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "P2 cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog                = &cat;
        cfg.backend_factory        = &bf;
        cfg.ignore_env_auth        = true;
        cfg.artifacts_dir          = art_dir;
        cfg.video_backend_override = p5_video_mock_exec;
        cfg.video_override_ctx     = &vctx;

        TriPiServerApp *app = NULL; uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "P2 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "P2 start: %s", err);

        HttpResp r;
        const char *ten_hdr = "X-Tenant-Id: tenant-vid\r\n";

        /* P2a: Async POST (202 Accepted) -> poll GET until completed -> download AVI from D4 /v1/files/{id}/content! */
        char job_id[64] = {0};
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", ten_hdr,
                               "{\"prompt\":\"sunset ocean\",\"width\":32,\"height\":32,\"n_frames\":5,\"steps\":2}",
                               &r) == 0 &&
              r.status == 202 && header_contains_ci(r.headers, "Location: /v1/videos/generations/"),
              "P2a async POST /v1/videos/generations -> 202 + Location (got %d body=%s)",
              r.status, r.body ? r.body : "");
        if (r.status == 202 && r.body) {
            TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
            const char *id = jr ? tripi_json_get_str(jr, "id", NULL) : NULL;
            if (id) snprintf(job_id, sizeof(job_id), "%s", id);
            tripi_json_free(jr);
        }
        http_resp_free(&r);
        REQUIRE(job_id[0] != '\0', "P2a got video job id");

        char poll_path[128];
        snprintf(poll_path, sizeof(poll_path), "/v1/videos/generations/%s", job_id);
        char dl_url[256] = {0};
        char poster_url[256] = {0};
        bool done = false;
        for (int tries = 0; tries < 200; tries++) {
            if (e2e_http_request(port, false, NULL, "GET", poll_path, ten_hdr, NULL, &r) == 0 && r.status == 200 && r.body) {
                TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                const char *st = jr ? tripi_json_get_str(jr, "status", NULL) : NULL;
                if (st && strcmp(st, "completed") == 0) {
                    const char *u = tripi_json_get_str(jr, "download_url", NULL);
                    const char *pu = tripi_json_get_str(jr, "poster_url", NULL);
                    if (u) snprintf(dl_url, sizeof(dl_url), "%s", u);
                    if (pu) snprintf(poster_url, sizeof(poster_url), "%s", pu);
                    done = true;
                }
                tripi_json_free(jr);
            }
            http_resp_free(&r);
            if (done) break;
            usleep(10000);
        }
        CHECK(done, "P2a async video job reached completed status");
        CHECK(strncmp(dl_url, "/v1/files/file-", 15u) == 0,
              "P2a AVI published directly to D4 /v1/files/file-... (got %s)", dl_url);
        if (dl_url[0]) {
            CHECK(e2e_http_request(port, false, NULL, "GET", dl_url, ten_hdr, NULL, &r) == 0 &&
                  r.status == 200 && r.body_len > 16u &&
                  memcmp(r.body, "RIFF", 4u) == 0 && memcmp(r.body + 8, "AVI ", 4u) == 0,
                  "P2a D4 AVI download -> 200 valid RIFF/AVI (got %d len=%zu)", r.status, r.body_len);
            http_resp_free(&r);
        }
        if (poster_url[0]) {
            CHECK(e2e_http_request(port, false, NULL, "GET", poster_url, ten_hdr, NULL, &r) == 0 &&
                  r.status == 200 && r.body_len > 8u &&
                  (uint8_t)r.body[0] == 0x89u && memcmp(r.body + 1, "PNG", 3u) == 0,
                  "P2a D4 poster PNG download -> 200 valid PNG (got %d len=%zu)", r.status, r.body_len);
            http_resp_free(&r);
        }

        /* P2b: Sync mode ("async": false) -> 200 OK */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", ten_hdr,
                               "{\"prompt\":\"sync clip\",\"width\":32,\"height\":32,\"n_frames\":5,\"steps\":1,\"async\":false}",
                               &r) == 0 &&
              r.status == 200 && r.body && strstr(r.body, "\"status\":\"completed\"") != NULL &&
              strstr(r.body, "/v1/files/file-") != NULL,
              "P2b sync async=false -> 200 completed + D4 URL (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* P2c: Cooperative DELETE cancel on an in-flight async job */
        char cancel_id[64] = {0};
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", ten_hdr,
                               "{\"prompt\":\"SLOW_CANCEL job\",\"width\":32,\"height\":32,\"n_frames\":5,\"steps\":2}",
                               &r) == 0 && r.status == 202,
              "P2c submit slow async job -> 202 (got %d)", r.status);
        if (r.status == 202 && r.body) {
            TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
            const char *id = jr ? tripi_json_get_str(jr, "id", NULL) : NULL;
            if (id) snprintf(cancel_id, sizeof(cancel_id), "%s", id);
            tripi_json_free(jr);
        }
        http_resp_free(&r);
        REQUIRE(cancel_id[0] != '\0', "P2c got cancel job id");

        for (int tries = 0; tries < 200 && atomic_load(&vctx.slow_started) == 0; tries++) usleep(5000);
        char del_path[128];
        snprintf(del_path, sizeof(del_path), "/v1/videos/generations/%s", cancel_id);
        CHECK(e2e_http_request(port, false, NULL, "DELETE", del_path, ten_hdr, NULL, &r) == 0 &&
              r.status == 200,
              "P2c DELETE /v1/videos/generations/{id} -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        bool cancelled_ok = false;
        for (int tries = 0; tries < 200; tries++) {
            if (e2e_http_request(port, false, NULL, "GET", del_path, ten_hdr, NULL, &r) == 0 && r.status == 200 && r.body) {
                if (strstr(r.body, "\"status\":\"cancelled\"") != NULL) cancelled_ok = true;
            }
            http_resp_free(&r);
            if (cancelled_ok) break;
            usleep(10000);
        }
        CHECK(cancelled_ok && atomic_load(&vctx.slow_cancelled) == 1,
              "P2c cooperative DELETE cancellation observed by worker & job status=cancelled");

        CHECK(tripi_server_app_shutdown(app) == 0, "P2 shutdown");
    }

    /* P3 (V1(a,b)): Scoped auth + Legacy-key tenant isolation & authentic D4 principal on /v1/videos/generations */
    {
        static const char k_va[] = "sk-video-scoped-alpha-01";
        static const char k_vb[] = "sk-video-scoped-beta-002";
        char ha[65], hb[65];
        tripi_sha256_bytes_hex(k_va, strlen(k_va), ha);
        tripi_sha256_bytes_hex(k_vb, strlen(k_vb), hb);
        char v_auth_path[512], v_art_dir[512];
        snprintf(v_auth_path, sizeof(v_auth_path), "%s/p3_video_scoped_auth.json", workdir);
        snprintf(v_art_dir,   sizeof(v_art_dir),   "%s/p3_video_scoped_arts",      workdir);
        (void)mkdir(v_art_dir, 0700);
        FILE *afp = fopen(v_auth_path, "wb");
        REQUIRE(afp != NULL, "P3 write auth");
        fprintf(afp,
                "{\"version\":1,\"keys\":["
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"vid-alpha\",\"key_id\":\"k-va\","
                "\"scopes\":[\"inference\"],\"rpm\":100,\"max_concurrent\":8,\"tpm\":100000},"
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"vid-beta\",\"key_id\":\"k-vb\","
                "\"scopes\":[\"inference\"],\"rpm\":100,\"max_concurrent\":8,\"tpm\":100000}"
                "]}\n", ha, hb);
        fclose(afp);

        P5VideoMockCtx vctx; memset(&vctx, 0, sizeof(vctx));
        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "p3-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "P3 cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog                = &cat;
        cfg.backend_factory        = &bf;
        cfg.auth_config_path       = v_auth_path;
        cfg.artifacts_dir          = v_art_dir;
        cfg.video_backend_override = p5_video_mock_exec;
        cfg.video_override_ctx     = &vctx;

        TriPiServerApp *app = NULL; uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "P3 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "P3 start: %s", err);

        char h_a[256], h_b[256], h_a_spoof[256];
        snprintf(h_a,       sizeof(h_a),       "Authorization: Bearer %s\r\nX-Tenant-Id: vid-alpha\r\n", k_va);
        snprintf(h_b,       sizeof(h_b),       "Authorization: Bearer %s\r\nX-Tenant-Id: vid-beta\r\n",  k_vb);
        snprintf(h_a_spoof, sizeof(h_a_spoof), "Authorization: Bearer %s\r\nX-Tenant-Id: vid-beta\r\n",  k_va);
        HttpResp r;

        /* P3a: Conflicting X-Tenant-Id in scoped mode -> 403 Forbidden */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", h_a_spoof,
                               "{\"prompt\":\"spoof\",\"width\":32,\"height\":32,\"n_frames\":5,\"steps\":1,\"async\":false}",
                               &r) == 0 && r.status == 403,
              "P3a V1(a) scoped conflicting X-Tenant-Id -> 403 (got %d)", r.status);
        http_resp_free(&r);

        /* P3b: Tenant A sync create -> 200 + D4 URL; Tenant A reads job & D4 file; Tenant B isolated! */
        char jid[64] = {0}, d4_url[256] = {0};
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", h_a,
                               "{\"prompt\":\"alpha clip\",\"width\":32,\"height\":32,\"n_frames\":5,\"steps\":1,\"async\":false}",
                               &r) == 0 && r.status == 200 && r.body != NULL,
              "P3b V1(a,b) scoped sync video create -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
        if (r.status == 200 && r.body) {
            TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
            const char *id = jr ? tripi_json_get_str(jr, "id", NULL) : NULL;
            const char *u  = jr ? tripi_json_get_str(jr, "download_url", NULL) : NULL;
            if (id) snprintf(jid, sizeof(jid), "%s", id);
            if (u)  snprintf(d4_url, sizeof(d4_url), "%s", u);
            tripi_json_free(jr);
        }
        http_resp_free(&r);
        REQUIRE(jid[0] != '\0' && strncmp(d4_url, "/v1/files/file-", 15u) == 0,
                "P3b scoped job=%s d4_url=%s", jid, d4_url);

        char gpath[128];
        snprintf(gpath, sizeof(gpath), "/v1/videos/generations/%s", jid);
        CHECK(e2e_http_request(port, false, NULL, "GET", gpath, h_a, NULL, &r) == 0 && r.status == 200,
              "P3b Tenant A GET own video job -> 200 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "GET", gpath, h_b, NULL, &r) == 0 && r.status == 404,
              "P3b Tenant B GET Tenant A video job -> 404 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "GET", d4_url, h_a, NULL, &r) == 0 &&
              r.status == 200 && r.body_len > 16u && memcmp(r.body, "RIFF", 4u) == 0,
              "P3b Tenant A GET own D4 video artifact -> 200 RIFF (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "GET", d4_url, h_b, NULL, &r) == 0 &&
              (r.status == 403 || r.status == 404),
              "P3b Tenant B GET Tenant A D4 video artifact denied (got %d)", r.status);
        http_resp_free(&r);

        CHECK(tripi_server_app_shutdown(app) == 0, "P3 shutdown");
    }

    /* P4 (V1(a,b)): Legacy --api-key mode isolates X-Tenant-Id via bearer-hash consistently with /v1/chat/completions
     * and rejects invalid/oversized X-Tenant-Id with 400! */
    {
        static const char k_vleg[] = "sk-video-legacy-master-01";
        char v_leg_art[512];
        snprintf(v_leg_art, sizeof(v_leg_art), "%s/p4_video_legacy_arts", workdir);
        (void)mkdir(v_leg_art, 0700);

        P5VideoMockCtx vctx; memset(&vctx, 0, sizeof(vctx));
        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "p4-chat"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        char err[256] = {0};
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "P4 cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog                = &cat;
        cfg.backend_factory        = &bf;
        cfg.api_key                = k_vleg;
        cfg.artifacts_dir          = v_leg_art;
        cfg.video_backend_override = p5_video_mock_exec;
        cfg.video_override_ctx     = &vctx;

        TriPiServerApp *app = NULL; uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "P4 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "P4 start: %s", err);

        char h_ta[256], h_tb[256], h_none[256], h_bad[256];
        snprintf(h_ta,   sizeof(h_ta),   "Authorization: Bearer %s\r\nX-Tenant-Id: team-a\r\n", k_vleg);
        snprintf(h_tb,   sizeof(h_tb),   "Authorization: Bearer %s\r\nX-Tenant-Id: team-b\r\n", k_vleg);
        snprintf(h_none, sizeof(h_none), "Authorization: Bearer %s\r\n", k_vleg);
        snprintf(h_bad,  sizeof(h_bad),  "Authorization: Bearer %s\r\nX-Tenant-Id: ../bad-tenant\r\n", k_vleg);
        HttpResp r;

        /* Invalid tenant header rejected with 400 */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", h_bad,
                               "{\"prompt\":\"bad\",\"width\":32,\"height\":32,\"n_frames\":5,\"steps\":1,\"async\":false}",
                               &r) == 0 && r.status == 400,
              "P4 V1(a) legacy invalid X-Tenant-Id -> 400 (got %d)", r.status);
        http_resp_free(&r);

        /* team-a creates video job -> team-a sees it; team-b and no-header do NOT see it (404)! */
        char jid[64] = {0}, d4_url[256] = {0};
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", h_ta,
                               "{\"prompt\":\"legacy team-a\",\"width\":32,\"height\":32,\"n_frames\":5,\"steps\":1,\"async\":false}",
                               &r) == 0 && r.status == 200 && r.body != NULL,
              "P4 V1(a,b) legacy sync video create -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
        if (r.status == 200 && r.body) {
            TriPiJson *jr = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
            const char *id = jr ? tripi_json_get_str(jr, "id", NULL) : NULL;
            const char *u  = jr ? tripi_json_get_str(jr, "download_url", NULL) : NULL;
            if (id) snprintf(jid, sizeof(jid), "%s", id);
            if (u)  snprintf(d4_url, sizeof(d4_url), "%s", u);
            tripi_json_free(jr);
        }
        http_resp_free(&r);
        REQUIRE(jid[0] != '\0', "P4 legacy job id");

        char gpath[128];
        snprintf(gpath, sizeof(gpath), "/v1/videos/generations/%s", jid);
        CHECK(e2e_http_request(port, false, NULL, "GET", gpath, h_ta, NULL, &r) == 0 && r.status == 200,
              "P4 V1(a) legacy team-a GET own job -> 200 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "GET", gpath, h_tb, NULL, &r) == 0 && r.status == 404,
              "P4 V1(a) legacy team-b isolated from team-a -> 404 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "GET", gpath, h_none, NULL, &r) == 0 && r.status == 404,
              "P4 V1(a) legacy no-header isolated from team-a -> 404 (got %d)", r.status);
        http_resp_free(&r);
        if (strncmp(d4_url, "/v1/files/", 10u) == 0) {
            CHECK(e2e_http_request(port, false, NULL, "GET", d4_url, h_ta, NULL, &r) == 0 && r.status == 200,
                  "P4 V1(b) legacy authentic principal D4 download -> 200 (got %d)", r.status);
            http_resp_free(&r);
        }

        CHECK(tripi_server_app_shutdown(app) == 0, "P4 shutdown");
    }

    /* P5 (V1(b)): Direct check that NONE mode does NOT fabricate TRIPI_AUTH_MODE_SCOPED to bypass
     * allow_unscoped_local=false on TriPiArtifactStore! */
    {
        char strict_art_dir[512];
        snprintf(strict_art_dir, sizeof(strict_art_dir), "%s/p5_video_strict_arts", workdir);
        (void)mkdir(strict_art_dir, 0700);
        TriPiArtifactStoreConfig acfg;
        tripi_artifact_store_config_default(&acfg, strict_art_dir);
        acfg.allow_unscoped_local = false;
        acfg.sync_on_commit       = false;
        TriPiArtError aerr = TRIPI_ART_OK;
        char err[256] = {0};
        TriPiArtifactStore *strict_arts = tripi_artifact_store_open(&acfg, &aerr, err, sizeof(err));
        REQUIRE(strict_arts != NULL, "P5 open strict artifact store: %s", err);

        P5VideoMockCtx vctx; memset(&vctx, 0, sizeof(vctx));
        TriPiHttpTransport tp;
        memset(&tp, 0, sizeof(tp));
        tp.stop_efd = -1;
        tp.max_body_bytes = 1024u * 1024u;
        TriPiHttpRouter vrouter;
        tripi_http_router_init(&vrouter, &tp);

        TriPiVideoRouteConfig vcfg;
        tripi_server_video_config_default(&vcfg);
        vcfg.artifacts            = strict_arts;
        vcfg.backend_override     = p5_video_mock_exec;
        vcfg.backend_override_ctx = &vctx;
        TriPiVideoRouteState *vst = tripi_server_video_create(&vcfg, err, sizeof(err));
        REQUIRE(vst != NULL && tripi_server_video_register_routes(&vrouter, vst) == 0, "P5 video routes");

        /* Run unauthenticated sync request through socketpair -> MUST NOT fabricate SCOPED!
         * Because allow_unscoped_local=false, D4 publish is refused and download_url stays /v1/videos/generations/{id}/content. */
        int sv[2];
        REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "P5 socketpair");
        const char *p5_body =
            "{\"prompt\":\"anon\",\"width\":32,\"height\":32,\"n_frames\":5,\"steps\":1,\"async\":false}";
        char req_s[512];
        int req_n = snprintf(req_s, sizeof(req_s),
                             "POST /v1/videos/generations HTTP/1.1\r\n"
                             "Host: localhost\r\n"
                             "X-Tenant-Id: spoof-anon\r\n"
                             "Content-Type: application/json\r\n"
                             "Content-Length: %zu\r\n\r\n%s",
                             strlen(p5_body), p5_body);
        REQUIRE(req_n > 0 && (size_t)req_n < sizeof(req_s), "P5 format req");
        REQUIRE(write(sv[0], req_s, (size_t)req_n) == (ssize_t)req_n, "P5 write");
        (void)shutdown(sv[0], SHUT_WR);
        (void)tripi_http_dispatch_fd(&vrouter, sv[1]);
        close(sv[1]);
        char rbuf[4096];
        ssize_t rn = read(sv[0], rbuf, sizeof(rbuf) - 1u);
        close(sv[0]);
        rbuf[rn > 0 ? rn : 0] = '\0';
        CHECK(strstr(rbuf, "200 OK") != NULL &&
              strstr(rbuf, "\"artifact_id\":null") != NULL &&
              strstr(rbuf, "/v1/videos/generations/vid-") != NULL &&
              strstr(rbuf, "/v1/files/") == NULL,
              "P5 V1(b) unauth NONE request MUST NOT fabricate SCOPED to bypass allow_unscoped_local=false (resp=%s)",
              rbuf);

        tripi_server_video_destroy(vst);
        tripi_artifact_store_close(strict_arts);
    }
    printf("  [PASS] Suite P Phase 5E-Video /v1/videos/generations*\n");
}

static int write_synthetic_minicpm_bpe_gguf(const char *path) {
    char b2u[256][5];
    uint8_t direct[256] = {0};
    for (int i = '!'; i <= '~'; i++) direct[i] = 1;
    for (int i = 0xA1; i <= 0xAC; i++) direct[i] = 1;
    for (int i = 0xAE; i <= 0xFF; i++) direct[i] = 1;
    uint32_t next_cp = 256;
    for (int i = 0; i < 256; i++) {
        uint32_t cp = direct[i] ? (uint32_t)i : next_cp++;
        if (cp < 0x80u) {
            b2u[i][0] = (char)cp; b2u[i][1] = '\0';
        } else {
            b2u[i][0] = (char)(0xC0u | (cp >> 6));
            b2u[i][1] = (char)(0x80u | (cp & 0x3Fu));
            b2u[i][2] = '\0';
        }
    }
    const char *specials[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|begin_of_text|>", "<|end_of_text|>",
        "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>",
        "\xC4\x8A\xC4\x8A",         /* token 264 = "ĊĊ" ("\n\n") */
        "\xC4\x8A\xC4\x8A\xC4\x8A", /* token 265 = "ĊĊĊ" ("\n\n\n") */
    };
    const char *vocab[SYN_VOCAB];
    int32_t ttypes[SYN_VOCAB];
    for (size_t i = 0u; i < 256u; i++) { vocab[i] = b2u[i]; ttypes[i] = 1; }
    for (size_t i = 0u; i < 10u; i++) {
        vocab[256u + i] = specials[i];
        ttypes[256u + i] = (i >= 8u) ? 1 : 3;
    }
    const char *merges[] = {
        "\xC4\x8A \xC4\x8A",         /* '\n' + '\n' -> "ĊĊ" (tok 264) */
        "\xC4\x8A \xC4\x8A\xC4\x8A", /* '\n' + "\n\n" -> "ĊĊĊ" (tok 265) */
    };

    GgufBuf gb = { NULL, 0u, 0u };
    int rc = 0;
    rc |= gb_bytes(&gb, "GGUF", 4u);
    rc |= gb_u32(&gb, 3u);
    rc |= gb_u64(&gb, 0ULL);
    rc |= gb_u64(&gb, 9ULL);
    rc |= gb_kv_str(&gb, "general.architecture", "qwen35");
    rc |= gb_kv_str(&gb, "tokenizer.ggml.model", "gpt2");
    rc |= gb_kv_bool(&gb, "tokenizer.ggml.add_bos_token", false);
    rc |= gb_kv_u32(&gb, "tokenizer.ggml.bos_token_id", 259u);
    rc |= gb_kv_u32(&gb, "tokenizer.ggml.eos_token_id", SYN_EOS_ID);
    rc |= gb_kv_u32(&gb, "tokenizer.ggml.eot_token_id", 257u);
    rc |= gb_kv_str_arr(&gb, "tokenizer.ggml.tokens", vocab, SYN_VOCAB);
    rc |= gb_kv_i32_arr(&gb, "tokenizer.ggml.token_type", ttypes, SYN_VOCAB);
    rc |= gb_kv_str_arr(&gb, "tokenizer.ggml.merges", merges, 2u);
    if (rc != 0) { free(gb.buf); return -1; }
    FILE *f = fopen(path, "wb");
    if (!f) { free(gb.buf); return -1; }
    bool ok = (fwrite(gb.buf, 1u, gb.len, f) == gb.len);
    fclose(f);
    free(gb.buf);
    return ok ? 0 : -1;
}

static int hybrid_e2e_load_backend(const TriPiCatalogModelSpec *spec, void *dev_handle, TriPiModelRuntime *rt,
                                   uint64_t *out_actual_bytes, char *err_buf, size_t err_cap, void *user) {
    int rc = e2e_load_backend(spec, dev_handle, rt, out_actual_bytes, err_buf, err_cap, user);
    if (rc != 0 || !spec || !rt || !rt->eng) return rc;
    if (strcmp(spec->id, "cascade-hyb") == 0) {
        rt->eng->info.family    = TRIPI_FAMILY_NEMOTRON_H;
        rt->info.family         = TRIPI_FAMILY_NEMOTRON_H;
        rt->eng->info.can_batch = false;
        rt->info.can_batch      = false;
    } else if (strcmp(spec->id, "qwen4-hyb") == 0) {
        rt->eng->info.family    = TRIPI_FAMILY_QWEN4;
        rt->info.family         = TRIPI_FAMILY_QWEN4;
        rt->eng->info.can_batch = false;
        rt->info.can_batch      = false;
    } else if (strcmp(spec->id, "minicpm-mm-hyb") == 0) {
        rt->eng->info.family        = TRIPI_FAMILY_MOE;
        rt->info.family             = TRIPI_FAMILY_MOE;
        rt->eng->info.has_recurrent = true;
        rt->info.has_recurrent      = true;
        rt->eng->info.can_batch     = false;
        rt->info.can_batch          = false;
        snprintf(rt->eng->info.arch, sizeof(rt->eng->info.arch), "qwen35");
        snprintf(rt->info.arch, sizeof(rt->info.arch), "qwen35");
        rt->mm               = (TriPiMmContext *)(uintptr_t)0x1;
        rt->mm_info.arch     = 6; /* TRIPI_VIS_ARCH_MINICPMV47 */
        rt->mm_info.proj_dim = SYN_H;
    }
    return 0;
}

static void run_hybrid_state_restored_e2e_suite(const char *gguf_path) {
    printf("  [Suite Q] Hybrid-state /health + tripi_stats.hybrid_state_restored wire alignment (Cascade + Qwen4)...\n");
    static const char k_model_fp[] = "1111111111111111111111111111111111111111111111111111111111111111";
    static const char k_tok_fp[]   = "2222222222222222222222222222222222222222222222222222222222222222";

    E2eFactoryCtx fc;
    memset(&fc, 0, sizeof(fc));
    snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char cat_json[2048], err[256] = {0};
    snprintf(cat_json, sizeof(cat_json),
             "{\"ram_budget_bytes\":1073741824,\"models\":["
             "{\"id\":\"cascade-hyb\",\"model_path\":\"%s\",\"role\":\"chat\","
             "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true},"
             "{\"id\":\"qwen4-hyb\",\"model_path\":\"%s\",\"role\":\"chat\","
             "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}]}",
             gguf_path, gguf_path);
    REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0,
            "Q cat: %s", err);

    TriPiServerBackendFactory bf = {
        .load_backend = hybrid_e2e_load_backend,
        .destroy_engine = e2e_destroy_engine,
        .user = &fc,
    };
    TriPiServerAppConfig cfg;
    tripi_server_app_config_default(&cfg);
    cfg.catalog = &cat;
    cfg.backend_factory = &bf;
    cfg.ignore_env_auth = true;
    cfg.model_fingerprint = k_model_fp;
    cfg.tokenizer_fingerprint = k_tok_fp;

    TriPiServerApp *app = NULL;
    uint16_t port = 0u;
    REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Q init: %s", err);
    tripi_model_catalog_free(&cat);
    REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Q start: %s", err);

    HttpResp r;
    CHECK(e2e_http_request(port, false, NULL, "GET", "/health", NULL, NULL, &r) == 0 && r.status == 200,
          "Q GET /health -> 200");
    if (r.body) {
        TriPiJson *jh = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        CHECK(jh != NULL && tripi_json_get_bool(jh, "reports_hybrid_state_restored", false) == true,
              "Q /health reports_hybrid_state_restored == true");
        CHECK(jh != NULL && tripi_json_get_bool(jh, "supports_hybrid_state_leases", false) == true,
              "Q /health supports_hybrid_state_leases == true");
        CHECK(jh != NULL && tripi_json_get_bool(jh, "supports_hybrid_state_renew", false) == true,
              "Q /health supports_hybrid_state_renew == true");
        tripi_json_free(jh);
    }
    http_resp_free(&r);

    /* Non-hybrid request MUST omit hybrid_state_restored from tripi_stats */
    const char *plain_req =
        "{\"model\":\"qwen4-hyb\",\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}],"
        "\"max_tokens\":4,\"stream\":false,\"include_tripi_stats\":true}";
    CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, plain_req, &r) == 0 &&
          r.status == 200, "Q plain chat -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
    if (r.body) {
        TriPiJson *jp = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        const TriPiJson *ts = jp ? tripi_json_get(jp, "tripi_stats") : NULL;
        CHECK(ts != NULL && tripi_json_get(ts, "hybrid_state_restored") == NULL &&
              tripi_json_get(ts, "hybrid_state_inject_ms") == NULL,
              "Q plain chat omits hybrid_state_restored and hybrid_state_inject_ms from tripi_stats");
        tripi_json_free(jp);
    }
    http_resp_free(&r);

    /* Full live capture -> leased load -> zero-body lease renew -> DELETE race protection ->
     * non-stream & SSE chat restore -> forced revoke for BOTH Cascade & Qwen4 */
    const char *fams[2][6] = {
        { "CHSP", "/v1/hybridstate/cascade/capture", "/v1/hybridstate/cascade/load", "/v1/hybridstate/cascade/pages/", "cascade-hyb", "chsp_e2e_1" },
        { "MHSP", "/v1/hybridstate/qwen4/capture",   "/v1/hybridstate/qwen4/load",   "/v1/hybridstate/qwen4/pages/",   "qwen4-hyb",   "mhsp_e2e_1" },
    };
    for (int fi = 0; fi < 2; fi++) {
        /* 1. Capture valid page using exact packed_evidence + separator + question contract */
        char cap_req[1024];
        snprintf(cap_req, sizeof(cap_req),
                 "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                 "\"packed_evidence\":\"hello world context\","
                 "\"separator\":\"\\n---\\n\","
                 "\"question\":\"question?\","
                 "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}]}",
                 fams[fi][4]);
        HttpResp rcap;
        CHECK(e2e_http_request(port, false, NULL, "POST", fams[fi][1], NULL, cap_req, &rcap) == 0 &&
              rcap.status == 200 && rcap.body && rcap.body_len >= TRIPI_HYBRID_ENVELOPE_BYTES,
              "Q %s capture -> 200 (got %d len=%zu body=%s)",
              fams[fi][0], rcap.status, rcap.body_len,
              (rcap.status != 200 && rcap.body) ? rcap.body : "");
        if (rcap.status == 200 && rcap.body && rcap.body_len >= TRIPI_HYBRID_ENVELOPE_BYTES) {
            /* 2a. Zero-body lease probe on missing handle -> 404 Not Found */
            char lhdrs_lease[320];
            snprintf(lhdrs_lease, sizeof(lhdrs_lease),
                     "X-Tenant-Id: tenant-alpha\r\nX-TriPi-Model: %s\r\n"
                     "X-TriPi-Hybrid-Handle: %s\r\nX-TriPi-Hybrid-Lease: 1\r\n",
                     fams[fi][4], fams[fi][5]);
            CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                          lhdrs_lease, NULL, 0u, false, &r) == 0 &&
                  r.status == 404, "Q %s zero-body lease probe miss -> 404 (got %d)", fams[fi][0], r.status);
            http_resp_free(&r);

            /* 2b. Invalid X-TriPi-Hybrid-Lease header -> 400 Bad Request */
            char lhdrs_bad[320];
            snprintf(lhdrs_bad, sizeof(lhdrs_bad),
                     "X-Tenant-Id: tenant-alpha\r\nX-TriPi-Model: %s\r\n"
                     "X-TriPi-Hybrid-Handle: %s\r\nX-TriPi-Hybrid-Lease: maybe\r\n",
                     fams[fi][4], fams[fi][5]);
            CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                          lhdrs_bad, (const uint8_t *)rcap.body, rcap.body_len, false, &r) == 0 &&
                  r.status == 400, "Q %s invalid lease header -> 400 (got %d)", fams[fi][0], r.status);
            http_resp_free(&r);

            /* 2c. Leased load -> 200 OK with reused=false, lease_count=1, generation>=1 */
            uint64_t loaded_gen = 0u;
            CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                          lhdrs_lease, (const uint8_t *)rcap.body, rcap.body_len, false, &r) == 0 &&
                  r.status == 200, "Q %s leased load -> 200 (got %d body=%s)",
                  fams[fi][0], r.status, r.body ? r.body : "");
            if (r.body) {
                TriPiJson *jl = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                CHECK(jl != NULL && tripi_json_get_bool(jl, "stored", false) == true &&
                      tripi_json_get_bool(jl, "reused", true) == false &&
                      tripi_json_get_i64(jl, "lease_count", 0) == 1 &&
                      tripi_json_get_i64(jl, "generation", 0) >= 1,
                      "Q %s leased load reports lease_count=1 generation>=1 (body=%s)",
                      fams[fi][0], r.body);
                loaded_gen = jl ? (uint64_t)tripi_json_get_i64(jl, "generation", 0) : 0u;
                tripi_json_free(jl);
            }
            http_resp_free(&r);

            /* 2d. Zero-body lease attach on resident handle -> 200 OK reused=true, lease_count=2, same gen! */
            CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                          lhdrs_lease, NULL, 0u, false, &r) == 0 &&
                  r.status == 200, "Q %s zero-body lease attach -> 200 (got %d body=%s)",
                  fams[fi][0], r.status, r.body ? r.body : "");
            if (r.body) {
                TriPiJson *jl = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                CHECK(jl != NULL && tripi_json_get_bool(jl, "reused", false) == true &&
                      tripi_json_get_i64(jl, "lease_count", 0) == 2 &&
                      (uint64_t)tripi_json_get_i64(jl, "generation", 0) == loaded_gen,
                      "Q %s zero-body lease attach increments lease_count=2 same gen (body=%s)",
                      fams[fi][0], r.body);
                tripi_json_free(jl);
            }
            http_resp_free(&r);

            /* 2d-bis. Suite 3: X-TriPi-Hybrid-Renew: true refreshes TTL/LRU WITHOUT incrementing lease_count! */
            {
                char lhdrs_renew[360];
                snprintf(lhdrs_renew, sizeof(lhdrs_renew),
                         "X-Tenant-Id: tenant-alpha\r\nX-TriPi-Model: %s\r\n"
                         "X-TriPi-Hybrid-Handle: %s\r\nX-TriPi-Hybrid-Renew: true\r\n",
                         fams[fi][4], fams[fi][5]);
                for (int ri = 0; ri < 3; ri++) {
                    CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                                  lhdrs_renew, NULL, 0u, false, &r) == 0 &&
                          r.status == 200, "Q %s zero-body renew #%d -> 200 (got %d body=%s)",
                          fams[fi][0], ri, r.status, r.body ? r.body : "");
                    if (r.body) {
                        TriPiJson *jl = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                        CHECK(jl != NULL && tripi_json_get_bool(jl, "reused", false) == true &&
                              tripi_json_get_i64(jl, "lease_count", 0) == 2 &&
                              (uint64_t)tripi_json_get_i64(jl, "generation", 0) == loaded_gen,
                              "Q %s renew #%d keeps lease_count==2 (body=%s)", fams[fi][0], ri, r.body);
                        tripi_json_free(jl);
                    }
                    http_resp_free(&r);
                }
                /* Full-body upload with X-TriPi-Hybrid-Renew: true ALSO keeps lease_count==2 */
                CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                              lhdrs_renew, (const uint8_t *)rcap.body, rcap.body_len, false, &r) == 0 &&
                      r.status == 200, "Q %s full-body renew -> 200 (got %d body=%s)",
                      fams[fi][0], r.status, r.body ? r.body : "");
                if (r.body) {
                    TriPiJson *jl = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                    CHECK(jl != NULL && tripi_json_get_bool(jl, "reused", false) == true &&
                          tripi_json_get_i64(jl, "lease_count", 0) == 2,
                          "Q %s full-body renew keeps lease_count==2 (body=%s)", fams[fi][0], r.body);
                    tripi_json_free(jl);
                }
                http_resp_free(&r);

                /* Contradictory X-TriPi-Hybrid-Renew: true + X-TriPi-Hybrid-Lease: false -> 400 (P2-1) */
                char lhdrs_conflict_renew[384];
                snprintf(lhdrs_conflict_renew, sizeof(lhdrs_conflict_renew),
                         "X-Tenant-Id: tenant-alpha\r\nX-TriPi-Model: %s\r\n"
                         "X-TriPi-Hybrid-Handle: %s\r\nX-TriPi-Hybrid-Renew: true\r\n"
                         "X-TriPi-Hybrid-Lease: false\r\n",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                              lhdrs_conflict_renew, NULL, 0u, false, &r) == 0 &&
                      r.status == 400, "Q %s empty-body Renew:true+Lease:false -> 400 (got %d)",
                      fams[fi][0], r.status);
                http_resp_free(&r);
                CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                              lhdrs_conflict_renew, (const uint8_t *)rcap.body, rcap.body_len, false, &r) == 0 &&
                      r.status == 400, "Q %s full-body Renew:true+Lease:false -> 400 (got %d)",
                      fams[fi][0], r.status);
                http_resp_free(&r);

                /* Invalid X-TriPi-Hybrid-Renew header -> 400 Bad Request */
                char lhdrs_bad_renew[360];
                snprintf(lhdrs_bad_renew, sizeof(lhdrs_bad_renew),
                         "X-Tenant-Id: tenant-alpha\r\nX-TriPi-Model: %s\r\n"
                         "X-TriPi-Hybrid-Handle: %s\r\nX-TriPi-Hybrid-Renew: bogus\r\n",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                              lhdrs_bad_renew, NULL, 0u, false, &r) == 0 &&
                      r.status == 400, "Q %s invalid renew header -> 400 (got %d)", fams[fi][0], r.status);
                http_resp_free(&r);
            }

            /* 2e. Cross-tenant zero-body lease probe MUST fail with 404 (tenant isolation) */
            char lhdrs_other[320];
            snprintf(lhdrs_other, sizeof(lhdrs_other),
                     "X-Tenant-Id: tenant-beta\r\nX-TriPi-Model: %s\r\n"
                     "X-TriPi-Hybrid-Handle: %s\r\nX-TriPi-Hybrid-Lease: 1\r\n",
                     fams[fi][4], fams[fi][5]);
            CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                          lhdrs_other, NULL, 0u, false, &r) == 0 &&
                  r.status == 404, "Q %s cross-tenant lease probe -> 404 (got %d)", fams[fi][0], r.status);
            http_resp_free(&r);

            /* 2f. First DELETE releases 1 of 2 leases -> deleted=false, remaining_leases=1 (handle stays resident!) */
            char del_path[160];
            snprintf(del_path, sizeof(del_path), "%s%s", fams[fi][3], fams[fi][5]);
            const char *ten_hdr = "X-Tenant-Id: tenant-alpha\r\n";
            CHECK(e2e_http_request(port, false, NULL, "DELETE", del_path, ten_hdr, NULL, &r) == 0 &&
                  r.status == 200, "Q %s lease-aware DELETE #1 -> 200 (got %d)", fams[fi][0], r.status);
            if (r.body) {
                TriPiJson *jd = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                CHECK(jd != NULL && tripi_json_get_bool(jd, "deleted", true) == false &&
                      tripi_json_get_i64(jd, "remaining_leases", 0) == 1,
                      "Q %s DELETE #1 keeps shared handle resident (remaining_leases=1, body=%s)",
                      fams[fi][0], r.body);
                tripi_json_free(jd);
            }
            http_resp_free(&r);

            /* 2g. R8.4: Cross-family DELETE MUST return 409 Conflict and leave the resident handle intact! */
            char xfam_del_path[160];
            snprintf(xfam_del_path, sizeof(xfam_del_path), "%s%s", fams[1 - fi][3], fams[fi][5]);
            CHECK(e2e_http_request(port, false, NULL, "DELETE", xfam_del_path, ten_hdr, NULL, &r) == 0 &&
                  r.status == 409,
                  "Q %s cross-family DELETE via %s -> 409 Conflict (got %d body=%s)",
                  fams[fi][0], fams[1 - fi][3], r.status, r.body ? r.body : "");
            http_resp_free(&r);
            const char *xfam_rev_hdr = "X-Tenant-Id: tenant-alpha\r\nX-TriPi-Hybrid-Revoke: 1\r\n";
            CHECK(e2e_http_request(port, false, NULL, "DELETE", xfam_del_path, xfam_rev_hdr, NULL, &r) == 0 &&
                  r.status == 409,
                  "Q %s cross-family forced revoke via %s -> 409 Conflict (got %d body=%s)",
                  fams[fi][0], fams[1 - fi][3], r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* 3. Non-streaming chat continuation (zero-copy ref!) -> tripi_stats.hybrid_state_restored == true */
            char chat_req[1024];
            snprintf(chat_req, sizeof(chat_req),
                     "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                     "\"hybrid_state_page_handle\":\"%s\","
                     "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}],"
                     "\"max_tokens\":4,\"stream\":false,\"include_tripi_stats\":true}",
                     fams[fi][4], fams[fi][5]);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, chat_req, &r) == 0 &&
                  r.status == 200, "Q %s non-stream chat after lease DELETE #1 -> 200 (got %d body=%s)",
                  fams[fi][0], r.status, r.body ? r.body : "");
            if (r.body) {
                TriPiJson *jc = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                const TriPiJson *ts = jc ? tripi_json_get(jc, "tripi_stats") : NULL;
                const TriPiJson *usg = jc ? tripi_json_get(jc, "usage") : NULL;
                const TriPiJson *ptd = usg ? tripi_json_get(usg, "prompt_tokens_details") : NULL;
                CHECK(ts != NULL && tripi_json_get_bool(ts, "hybrid_state_restored", false) == true,
                      "Q %s non-stream tripi_stats.hybrid_state_restored == true", fams[fi][0]);
                CHECK(ts != NULL && tripi_json_get(ts, "hybrid_state_inject_ms") != NULL &&
                      tripi_json_get_num(ts, "hybrid_state_inject_ms", -1.0) >= 0.0,
                      "Q %s non-stream tripi_stats.hybrid_state_inject_ms >= 0", fams[fi][0]);
                CHECK(ptd != NULL && tripi_json_get_i64(ptd, "cached_tokens", 0) > 0,
                      "Q %s non-stream usage.prompt_tokens_details.cached_tokens > 0 (body=%s)",
                      fams[fi][0], r.body);
                tripi_json_free(jc);
            }
            http_resp_free(&r);

            /* 3b. Suite 3: invalid hybrid_state_media_digest pin MUST fail closed with 400 */
            {
                char bad_dig_req[1024];
                snprintf(bad_dig_req, sizeof(bad_dig_req),
                         "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                         "\"hybrid_state_page_handle\":\"%s\","
                         "\"hybrid_state_media_digest\":\"not-a-valid-sha256\","
                         "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}],"
                         "\"max_tokens\":4,\"stream\":false}",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, bad_dig_req, &r) == 0 &&
                      r.status == 400, "Q %s invalid hybrid_state_media_digest -> 400 (got %d body=%s)",
                      fams[fi][0], r.status, r.body ? r.body : "");
                http_resp_free(&r);

                snprintf(bad_dig_req, sizeof(bad_dig_req),
                         "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                         "\"hybrid_state_page_handle\":\"%s\","
                         "\"hybrid_state_media_digest\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\","
                         "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}],"
                         "\"max_tokens\":4,\"stream\":false}",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, bad_dig_req, &r) == 0 &&
                      r.status == 400, "Q %s media_digest pin on non-v3 page -> 400 (got %d body=%s)",
                      fams[fi][0], r.status, r.body ? r.body : "");
                http_resp_free(&r);
            }

            /* 4. Streaming SSE chat continuation -> emits tripi_stats.hybrid_state_restored=true + cached_tokens > 0 */
            snprintf(chat_req, sizeof(chat_req),
                     "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                     "\"hybrid_state_page_handle\":\"%s\","
                     "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}],"
                     "\"max_tokens\":4,\"stream\":true,\"stream_options\":{\"include_usage\":true},"
                     "\"include_tripi_stats\":true}",
                     fams[fi][4], fams[fi][5]);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, chat_req, &r) == 0 &&
                  r.status == 200 && r.body &&
                  strstr(r.body, "\"hybrid_state_restored\":true") != NULL &&
                  strstr(r.body, "\"hybrid_state_inject_ms\":") != NULL &&
                  strstr(r.body, "\"cached_tokens\":") != NULL &&
                  strstr(r.body, "\"cached_tokens\":0") == NULL,
                  "Q %s SSE stream emits tripi_stats.hybrid_state_restored=true, hybrid_state_inject_ms & cached_tokens > 0 (status=%d body=%s)",
                  fams[fi][0], r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* 4b. Fail-closed security invariants: thinking/reasoning, FIM, MKKV mutual exclusion,
             *     and non-string hybrid_state_family MUST all reject with HTTP 400! */
            {
                char bad_req[1024];
                snprintf(bad_req, sizeof(bad_req),
                         "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                         "\"hybrid_state_page_handle\":\"%s\",\"enable_thinking\":true,"
                         "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}]}",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, bad_req, &r) == 0 &&
                      r.status == 400, "Q %s hybrid continuation + enable_thinking=true -> 400 (got %d)",
                      fams[fi][0], r.status);
                http_resp_free(&r);

                snprintf(bad_req, sizeof(bad_req),
                         "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                         "\"hybrid_state_page_handle\":\"%s\","
                         "\"chat_template_kwargs\":{\"enable_thinking\":true},"
                         "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}]}",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, bad_req, &r) == 0 &&
                      r.status == 400, "Q %s hybrid continuation + chat_template_kwargs.enable_thinking -> 400 (got %d)",
                      fams[fi][0], r.status);
                http_resp_free(&r);

                snprintf(bad_req, sizeof(bad_req),
                         "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                         "\"hybrid_state_page_handle\":\"%s\",\"reasoning_effort\":\"high\","
                         "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}]}",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, bad_req, &r) == 0 &&
                      r.status == 400, "Q %s hybrid continuation + reasoning_effort=high -> 400 (got %d)",
                      fams[fi][0], r.status);
                http_resp_free(&r);

                snprintf(bad_req, sizeof(bad_req),
                         "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                         "\"hybrid_state_page_handle\":\"%s\",\"hybrid_state_family\":123,"
                         "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}]}",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, bad_req, &r) == 0 &&
                      r.status == 400, "Q %s hybrid continuation + non-string hybrid_state_family -> 400 (got %d)",
                      fams[fi][0], r.status);
                http_resp_free(&r);

                snprintf(bad_req, sizeof(bad_req),
                         "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                         "\"hybrid_state_page_handle\":\"%s\",\"mongrel_kv_page_handle\":\"mkkv_h1\","
                         "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}]}",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, bad_req, &r) == 0 &&
                      r.status == 400, "Q %s hybrid continuation + mongrel_kv_page_handle -> 400 (got %d)",
                      fams[fi][0], r.status);
                http_resp_free(&r);

                snprintf(bad_req, sizeof(bad_req),
                         "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                         "\"hybrid_state_page_handle\":\"%s\","
                         "\"prompt\":\"hello world\",\"suffix\":\"end\"}",
                         fams[fi][4], fams[fi][5]);
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/completions", NULL, bad_req, &r) == 0 &&
                      r.status == 400, "Q %s hybrid continuation + FIM suffix -> 400 (got %d)",
                      fams[fi][0], r.status);
                http_resp_free(&r);
            }

            /* 5. Re-attach a 2nd lease then force-revoke via X-TriPi-Hybrid-Revoke: 1 -> deleted=true */
            CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                          lhdrs_lease, NULL, 0u, false, &r) == 0 && r.status == 200,
                  "Q %s re-attach lease -> 200", fams[fi][0]);
            http_resp_free(&r);

            const char *bad_rev_hdr = "X-Tenant-Id: tenant-alpha\r\nX-TriPi-Hybrid-Revoke: bogus\r\n";
            CHECK(e2e_http_request(port, false, NULL, "DELETE", del_path, bad_rev_hdr, NULL, &r) == 0 &&
                  r.status == 400, "Q %s invalid revoke header -> 400 (got %d)", fams[fi][0], r.status);
            http_resp_free(&r);

            const char *rev_hdr = "X-Tenant-Id: tenant-alpha\r\nX-TriPi-Hybrid-Revoke: 1\r\n";
            CHECK(e2e_http_request(port, false, NULL, "DELETE", del_path, rev_hdr, NULL, &r) == 0 &&
                  r.status == 200, "Q %s forced revoke DELETE -> 200 (got %d)", fams[fi][0], r.status);
            if (r.body) {
                TriPiJson *jd = tripi_json_parse_ex(r.body, r.body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
                CHECK(jd != NULL && tripi_json_get_bool(jd, "deleted", false) == true &&
                      tripi_json_get_i64(jd, "remaining_leases", 99) == 0 &&
                      tripi_json_get_i64(jd, "revocation_gen", 0) >= 1,
                      "Q %s forced revoke unlinks multi-leased handle (body=%s)", fams[fi][0], r.body);
                tripi_json_free(jd);
            }
            http_resp_free(&r);

            /* 6. Post-revoke chat MUST fail closed with 400 */
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", NULL, chat_req, &r) == 0 &&
                  r.status == 400, "Q %s post-revoke chat fails closed -> 400 (got %d)", fams[fi][0], r.status);
            http_resp_free(&r);
        }
        CHECK(rcap.headers && strstr(rcap.headers, "X-TriPi-Hybrid-Recurrent-Quant: fp32") != NULL,
              "Q %s default capture advertises fp32 recurrent_quant", fams[fi][0]);
        if (rcap.body && rcap.body_len >= TRIPI_HYBRID_ENVELOPE_BYTES) {
            TriPiHybridEnvelope cenv;
            CHECK(tripi_hybrid_envelope_parse((const uint8_t *)rcap.body, rcap.body_len, &cenv, NULL, 0u) == TRIPI_HYBRID_OK &&
                  cenv.version == TRIPI_HYBRID_VERSION_V1 && cenv.flags == 0u,
                  "Q %s default capture emits v1 FP32 envelope", fams[fi][0]);
        }
        http_resp_free(&rcap);

        /* 7. H3 opt-in v2 recurrent_quant capture (int8_g32, bf16) + invalid selector rejection */
        const char *rq_modes[2] = { "int8_g32", "bf16" };
        const uint16_t rq_flags[2] = {
            (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_INT8_G32,
            (uint16_t)TRIPI_HYBRID_FLAG_RECURRENT_BF16
        };
        for (int rqi = 0; rqi < 2; rqi++) {
            char cap_v2[1024];
            snprintf(cap_v2, sizeof(cap_v2),
                     "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                     "\"recurrent_quant\":\"%s\","
                     "\"packed_evidence\":\"hello world context\","
                     "\"separator\":\"\\n---\\n\","
                     "\"question\":\"question?\","
                     "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}]}",
                     fams[fi][4], rq_modes[rqi]);
            HttpResp rv2;
            CHECK(e2e_http_request(port, false, NULL, "POST", fams[fi][1], NULL, cap_v2, &rv2) == 0 &&
                  rv2.status == 200 && rv2.body && rv2.body_len >= TRIPI_HYBRID_ENVELOPE_BYTES,
                  "Q %s v2 capture (%s) -> 200 (got %d)", fams[fi][0], rq_modes[rqi], rv2.status);
            char want_hdr[80];
            snprintf(want_hdr, sizeof(want_hdr), "X-TriPi-Hybrid-Recurrent-Quant: %s", rq_modes[rqi]);
            CHECK(rv2.headers && strstr(rv2.headers, want_hdr) != NULL,
                  "Q %s v2 capture advertises %s header", fams[fi][0], rq_modes[rqi]);
            if (rv2.body && rv2.body_len >= TRIPI_HYBRID_ENVELOPE_BYTES) {
                TriPiHybridEnvelope venv;
                CHECK(tripi_hybrid_envelope_parse((const uint8_t *)rv2.body, rv2.body_len, &venv, NULL, 0u) == TRIPI_HYBRID_OK &&
                      venv.version == TRIPI_HYBRID_VERSION_V2 && venv.flags == rq_flags[rqi],
                      "Q %s v2 capture (%s) emits v2 envelope with flags=0x%04x",
                      fams[fi][0], rq_modes[rqi], (unsigned)rq_flags[rqi]);
                char v2_hdrs[320];
                snprintf(v2_hdrs, sizeof(v2_hdrs),
                         "X-Tenant-Id: tenant-alpha\r\nX-TriPi-Model: %s\r\n"
                         "X-TriPi-Hybrid-Handle: %s_%s\r\n",
                         fams[fi][4], fams[fi][5], rq_modes[rqi]);
                CHECK(e2e_http_request_bin_ex(port, "POST", fams[fi][2], "application/octet-stream",
                                              v2_hdrs, (const uint8_t *)rv2.body, rv2.body_len, false, &r) == 0 &&
                      r.status == 200, "Q %s v2 page (%s) loads -> 200 (got %d)",
                      fams[fi][0], rq_modes[rqi], r.status);
                http_resp_free(&r);
            }
            http_resp_free(&rv2);
        }
        {
            char cap_bad[1024];
            snprintf(cap_bad, sizeof(cap_bad),
                     "{\"model\":\"%s\",\"tenant_id\":\"tenant-alpha\","
                     "\"recurrent_quant\":\"int4\","
                     "\"packed_evidence\":\"hello world context\","
                     "\"separator\":\"\\n---\\n\","
                     "\"question\":\"question?\","
                     "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}]}",
                     fams[fi][4]);
            CHECK(e2e_http_request(port, false, NULL, "POST", fams[fi][1], NULL, cap_bad, &r) == 0 &&
                  r.status == 400, "Q %s invalid recurrent_quant -> 400 (got %d)", fams[fi][0], r.status);
            http_resp_free(&r);
        }
    }

    CHECK(tripi_server_app_shutdown(app) == 0, "Q shutdown");

    /* Suite Q2: Real Loopback HTTP MHSP v3 Multimodal Capture, M-RoPE Clear (P1-1),
     *           Disguised Video Guard (P2-5b), Suffix-Only Restore, Media Digest Pin,
     *           Guard A (gap marker) & Guard B (real GPT-2 BPE merge "\nZ" -> "ĊZ")! */
    {
        atomic_store(&g_e2e_set_mrope_calls, 0);
        atomic_store(&g_e2e_clear_mrope_calls, 0);
        atomic_store(&g_e2e_text_saw_mrope, 0);
        atomic_store(&g_e2e_enable_mm_stubs, true);

        char mm_gguf[512];
        snprintf(mm_gguf, sizeof(mm_gguf), "%s.mm_bpe.gguf", gguf_path);
        REQUIRE(write_synthetic_minicpm_bpe_gguf(mm_gguf) == 0, "Q2 write minicpm BPE GGUF");

        E2eFactoryCtx fc2;
        memset(&fc2, 0, sizeof(fc2));
        snprintf(fc2.gguf_path, sizeof(fc2.gguf_path), "%s", mm_gguf);

        TriPiModelCatalog cat2;
        tripi_model_catalog_init(&cat2);
        char cat2_json[1024], err2[256] = {0};
        snprintf(cat2_json, sizeof(cat2_json),
                 "{\"ram_budget_bytes\":1073741824,\"models\":["
                 "{\"id\":\"minicpm-mm-hyb\",\"model_path\":\"%s\",\"role\":\"chat\","
                 "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}]}",
                 mm_gguf);
        REQUIRE(tripi_model_catalog_parse_json(cat2_json, strlen(cat2_json), &cat2, err2, sizeof(err2)) == 0,
                "Q2 cat: %s", err2);
        TriPiServerBackendFactory bf2 = {
            .load_backend   = hybrid_e2e_load_backend,
            .destroy_engine = e2e_destroy_engine,
            .user           = &fc2,
        };
        TriPiServerAppConfig cfg2;
        tripi_server_app_config_default(&cfg2);
        cfg2.catalog               = &cat2;
        cfg2.backend_factory       = &bf2;
        cfg2.ignore_env_auth       = true;
        cfg2.model_fingerprint     = k_model_fp;
        cfg2.tokenizer_fingerprint = k_tok_fp;

        TriPiServerApp *app2 = NULL;
        uint16_t port2 = 0u;
        REQUIRE(tripi_server_app_init(&app2, &cfg2, err2, sizeof(err2)) == 0, "Q2 init: %s", err2);
        tripi_model_catalog_free(&cat2);
        REQUIRE(tripi_server_app_start_loopback(app2, &port2, err2, sizeof(err2)) == 0, "Q2 start: %s", err2);

        /* 1. Capture multimodal_prefix MHSP v3 -> 200 OK with v3 envelope + additive headers */
        const char *mm_cap_req =
            "{\"model\":\"minicpm-mm-hyb\",\"tenant_id\":\"tenant-mm\","
            "\"capture_mode\":\"multimodal_prefix\",\"recurrent_quant\":\"int8_g32\","
            "\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}]}]}";
        HttpResp rmm;
        CHECK(e2e_http_request(port2, false, NULL, "POST", "/v1/hybridstate/qwen4/capture", NULL, mm_cap_req, &rmm) == 0 &&
              rmm.status == 200 && rmm.body && rmm.body_len >= TRIPI_HYBRID_MHSP_V3_HEADER_BYTES,
              "Q2 multimodal_prefix capture -> 200 (got %d body=%s)", rmm.status, (rmm.status != 200 && rmm.body) ? rmm.body : "");
        CHECK(rmm.headers &&
              strstr(rmm.headers, "X-TriPi-Hybrid-Mrope-Delta:") != NULL &&
              strstr(rmm.headers, "X-TriPi-Hybrid-Media-Digest: 5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a") != NULL &&
              strstr(rmm.headers, "X-TriPi-Hybrid-Next-Image-Idx: 1") != NULL,
              "Q2 capture returns additive MHSP v3 headers (hdrs=%s)", rmm.headers ? rmm.headers : "");
        CHECK(atomic_load(&g_e2e_set_mrope_calls) >= 1 && atomic_load(&g_e2e_clear_mrope_calls) >= 1,
              "Q2 P1-1 capture set AND cleared M-RoPE cleanly (set=%d clear=%d)",
              atomic_load(&g_e2e_set_mrope_calls), atomic_load(&g_e2e_clear_mrope_calls));

        /* 2. P1-1 regression: IMMEDIATELY run text-only capture + text-only chat after multimodal capture! */
        const char *txt_cap_after =
            "{\"model\":\"minicpm-mm-hyb\",\"tenant_id\":\"tenant-mm\","
            "\"packed_evidence\":\"hello world context\",\"separator\":\"\\n---\\n\",\"question\":\"q?\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nq?\"}]}";
        CHECK(e2e_http_request(port2, false, NULL, "POST", "/v1/hybridstate/qwen4/capture", NULL, txt_cap_after, &r) == 0 &&
              r.status == 200, "Q2 P1-1 text-only capture right after multimodal capture -> 200 (got %d body=%s)",
              r.status, (r.status != 200 && r.body) ? r.body : "");
        http_resp_free(&r);
        const char *txt_chat_after =
            "{\"model\":\"minicpm-mm-hyb\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":4,\"stream\":false}";
        CHECK(e2e_http_request(port2, false, NULL, "POST", "/v1/chat/completions", NULL, txt_chat_after, &r) == 0 &&
              r.status == 200 && atomic_load(&g_e2e_text_saw_mrope) == 0,
              "Q2 P1-1 text-only chat after multimodal capture saw zero stale M-RoPE (status=%d saw=%d)",
              r.status, atomic_load(&g_e2e_text_saw_mrope));
        http_resp_free(&r);

        /* 3. P2-5b: Disguised video URL inside image_url on multimodal_prefix capture -> 400 Bad Request */
        const char *vid_cap_req =
            "{\"model\":\"minicpm-mm-hyb\",\"tenant_id\":\"tenant-mm\","
            "\"capture_mode\":\"multimodal_prefix\","
            "\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:video/mp4;base64,AAAA\"}}]}]}";
        CHECK(e2e_http_request(port2, false, NULL, "POST", "/v1/hybridstate/qwen4/capture", NULL, vid_cap_req, &r) == 0 &&
              r.status == 400, "Q2 P2-5b disguised video in image_url -> 400 (got %d)", r.status);
        http_resp_free(&r);

        /* 4. Load MHSP v3 page with X-TriPi-Hybrid-Renew: true + verify version=3 & media_digest fields */
        if (rmm.status == 200 && rmm.body && rmm.body_len >= TRIPI_HYBRID_MHSP_V3_HEADER_BYTES) {
            const char *v3_hdrs =
                "X-Tenant-Id: tenant-mm\r\nX-TriPi-Model: minicpm-mm-hyb\r\n"
                "X-TriPi-Hybrid-Handle: mm_v3_h1\r\nX-TriPi-Hybrid-Renew: true\r\n";
            CHECK(e2e_http_request_bin_ex(port2, "POST", "/v1/hybridstate/qwen4/load",
                                          "application/octet-stream", v3_hdrs,
                                          (const uint8_t *)rmm.body, rmm.body_len, false, &r) == 0 &&
                  r.status == 200 && r.body &&
                  strstr(r.body, "\"version\":3") != NULL &&
                  strstr(r.body, "\"lease_count\":1") != NULL &&
                  strstr(r.body, "\"next_image_idx\":1") != NULL &&
                  strstr(r.body, "\"media_digest\":\"5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\"") != NULL,
                  "Q2 load MHSP v3 -> 200 with v3 fields (got %d body=%s)", r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* 5a. Suffix-only restore with matching media_digest pin & clean question -> 200 OK */
            const char *suf_ok =
                "{\"model\":\"minicpm-mm-hyb\",\"tenant_id\":\"tenant-mm\","
                "\"hybrid_state_page_handle\":\"mm_v3_h1\",\"hybrid_state_suffix_mode\":true,"
                "\"hybrid_state_media_digest\":\"5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\","
                "\"messages\":[{\"role\":\"user\",\"content\":\"hello?\"}],"
                "\"max_tokens\":4,\"stream\":false,\"include_tripi_stats\":true}";
            CHECK(e2e_http_request(port2, false, NULL, "POST", "/v1/chat/completions", NULL, suf_ok, &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "\"hybrid_state_restored\":true") != NULL,
                  "Q2 suffix-only restore (matching digest + clean boundary) -> 200 (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* 5b. Suffix-only restore with MISMATCHED media_digest pin -> 400 Bad Request */
            const char *suf_bad_dig =
                "{\"model\":\"minicpm-mm-hyb\",\"tenant_id\":\"tenant-mm\","
                "\"hybrid_state_page_handle\":\"mm_v3_h1\",\"hybrid_state_suffix_mode\":true,"
                "\"hybrid_state_media_digest\":\"5b5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\","
                "\"messages\":[{\"role\":\"user\",\"content\":\"hello?\"}],"
                "\"max_tokens\":4,\"stream\":false}";
            CHECK(e2e_http_request(port2, false, NULL, "POST", "/v1/chat/completions", NULL, suf_bad_dig, &r) == 0 &&
                  r.status == 400, "Q2 suffix-only mismatched media_digest -> 400 (got %d)", r.status);
            http_resp_free(&r);

            /* 5c. Guard A: suffix starting with '\n' gap marker -> 400 Bad Request */
            const char *suf_guard_a =
                "{\"model\":\"minicpm-mm-hyb\",\"tenant_id\":\"tenant-mm\","
                "\"hybrid_state_page_handle\":\"mm_v3_h1\",\"hybrid_state_suffix_mode\":true,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"\\nhello?\"}],"
                "\"max_tokens\":4,\"stream\":false}";
            CHECK(e2e_http_request(port2, false, NULL, "POST", "/v1/chat/completions", NULL, suf_guard_a, &r) == 0 &&
                  r.status == 400 && r.body && strstr(r.body, "gap marker") != NULL,
                  "Q2 Guard A leading '\\n' gap marker -> 400 (got %d body=%s)", r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* 5d. Guard B: suffix starting with "\n\n" (encodes to tok 264 "ĊĊ", passes Guard A,
             *     then BPE-merges with prefix's trailing '\n' tok 10 -> tok 265 "ĊĊĊ"!) -> 400! */
            const char *suf_guard_b =
                "{\"model\":\"minicpm-mm-hyb\",\"tenant_id\":\"tenant-mm\","
                "\"hybrid_state_page_handle\":\"mm_v3_h1\",\"hybrid_state_suffix_mode\":true,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"\\n\\nhello?\"}],"
                "\"max_tokens\":4,\"stream\":false}";
            CHECK(e2e_http_request(port2, false, NULL, "POST", "/v1/chat/completions", NULL, suf_guard_b, &r) == 0 &&
                  r.status == 400 && r.body && strstr(r.body, "BPE") != NULL,
                  "Q2 Guard B real double-newline BPE merge '\\n'+'\\n\\n' -> 400 (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);
        }
        http_resp_free(&rmm);

        CHECK(tripi_server_app_shutdown(app2) == 0, "Q2 shutdown");
        atomic_store(&g_e2e_enable_mm_stubs, false);
        unlink(mm_gguf);
    }

    printf("  [PASS] Suite Q Hybrid-state wire alignment + MHSP v3 capture/restore/Guard A+B E2E\n");
}

static void run_server_sec_remediation_e2e_suite(const char *workdir, const char *gguf_path) {
    printf("  [Suite R] Live Server Security Remediation (S1/S2/S3/S5 live E2E)...\n");
    static const char k_model_fp[] = "1111111111111111111111111111111111111111111111111111111111111111";
    static const char k_tok_fp[]   = "2222222222222222222222222222222222222222222222222222222222222222";
    char err[256] = {0};

    /* R1: Scoped auth live E2E for S1 (unset --index-dir), S2 (x-goog-api-key, Anthropic version/beta, error envelopes),
     * and S3 (RPM=1 quotas across /v1/recall/query, /v1/hybridstate/cascade/load, /v1/videos/generations,
     * /v1/audio/speech, /v1/images/edits, /v1/messages/count_tokens, :countTokens) */
    {
        static const char k_adm[]   = "sk-suite-r-admin-0001";
        static const char k_ok[]    = "sk-suite-r-infer-0002";
        static const char k_q1[]    = "sk-suite-r-rpm1-0003";
        static const char k_q2[]    = "sk-suite-r-rpm1-0004";
        static const char k_q3[]    = "sk-suite-r-rpm1-0005";
        static const char k_q4[]    = "sk-suite-r-rpm1-0006";
        char ha[65], ho[65], h1[65], h2[65], h3[65], h4[65];
        tripi_sha256_bytes_hex(k_adm, strlen(k_adm), ha);
        tripi_sha256_bytes_hex(k_ok,  strlen(k_ok),  ho);
        tripi_sha256_bytes_hex(k_q1,  strlen(k_q1),  h1);
        tripi_sha256_bytes_hex(k_q2,  strlen(k_q2),  h2);
        tripi_sha256_bytes_hex(k_q3,  strlen(k_q3),  h3);
        tripi_sha256_bytes_hex(k_q4,  strlen(k_q4),  h4);

        char auth_path[512], recall_dir[512];
        snprintf(auth_path,  sizeof(auth_path),  "%s/suite_r_auth.json", workdir);
        snprintf(recall_dir, sizeof(recall_dir), "%s/suite_r_recall",    workdir);
        FILE *fp = fopen(auth_path, "wb");
        REQUIRE(fp != NULL, "Suite R write auth");
        fprintf(fp,
                "{\"version\":1,\"keys\":["
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"ops\",\"key_id\":\"k-adm\","
                "\"scopes\":[\"admin\",\"inference\"],\"rpm\":100,\"max_concurrent\":8,\"tpm\":100000},"
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"t-ok\",\"key_id\":\"k-ok\","
                "\"scopes\":[\"inference\"],\"rpm\":100,\"max_concurrent\":8,\"tpm\":100000},"
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"t-q1\",\"key_id\":\"k-q1\","
                "\"scopes\":[\"inference\"],\"rpm\":1,\"max_concurrent\":2,\"tpm\":10000},"
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"t-q2\",\"key_id\":\"k-q2\","
                "\"scopes\":[\"inference\"],\"rpm\":1,\"max_concurrent\":2,\"tpm\":10000},"
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"t-q3\",\"key_id\":\"k-q3\","
                "\"scopes\":[\"inference\"],\"rpm\":1,\"max_concurrent\":2,\"tpm\":10000},"
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"t-q4\",\"key_id\":\"k-q4\","
                "\"scopes\":[\"inference\"],\"rpm\":1,\"max_concurrent\":2,\"tpm\":10000}"
                "]}\n", ha, ho, h1, h2, h3, h4);
        fclose(fp);

        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        TriPiLegacyModelOpts lo; tripi_legacy_model_opts_default(&lo);
        lo.model_path = gguf_path; lo.alias = "r-qwen"; lo.role = TRIPI_MODEL_ROLE_CHAT;
        REQUIRE(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0, "Suite R cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog                 = &cat;
        cfg.backend_factory         = &bf;
        cfg.auth_config_path        = auth_path;
        cfg.enable_admin            = true;
        cfg.recall_dir              = recall_dir;
        cfg.recall_mongrel_lib_path = "@self";
        cfg.recall_overwrite        = true;
        cfg.model_fingerprint       = k_model_fp;
        cfg.tokenizer_fingerprint   = k_tok_fp;

        TriPiServerApp *app = NULL;
        uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "Suite R init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "Suite R bind: %s", err);

        HttpResp r;
        char hadm[160], hok_b[160], hok_g[160], hok_conf[256];
        snprintf(hadm,     sizeof(hadm),     "Authorization: Bearer %s\r\n", k_adm);
        snprintf(hok_b,    sizeof(hok_b),    "Authorization: Bearer %s\r\n", k_ok);
        snprintf(hok_g,    sizeof(hok_g),    "x-goog-api-key: %s\r\n", k_ok);
        snprintf(hok_conf, sizeof(hok_conf), "Authorization: Bearer %s\r\nx-goog-api-key: %s\r\n", k_ok, k_adm);

        /* S1: Admin /v1/recall/reindex fails closed 403 when --index-dir is unset */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hadm,
                               "{\"path\":\"/tmp\"}", &r) == 0 && r.status == 403,
              "R1 S1 admin reindex without --index-dir -> 403 (got %d)", r.status);
        http_resp_free(&r);

        /* S2: Live Gemini x-goog-api-key -> 200, missing -> 401 Gemini envelope, conflicting -> 400 Gemini envelope */
        const char *gbody = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hello\"}]}],\"generationConfig\":{\"maxOutputTokens\":8}}";
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1beta/models/r-qwen:generateContent", hok_g, gbody, &r) == 0 &&
              r.status == 200, "R1 S2 live Gemini x-goog-api-key -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1beta/models/r-qwen:generateContent", NULL, gbody, &r) == 0 &&
              r.status == 401 && r.body && strstr(r.body, "\"status\":\"UNAUTHENTICATED\"") != NULL,
              "R1 S2 live Gemini unauth -> 401 Gemini envelope (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1beta/models/r-qwen:generateContent", hok_conf, gbody, &r) == 0 &&
              r.status == 400 && r.body && strstr(r.body, "\"status\":\"INVALID_ARGUMENT\"") != NULL,
              "R1 S2 live Gemini conflicting creds -> 400 Gemini envelope (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* S2: x-goog-api-key is NOT accepted on non-Gemini routes */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hok_g,
                               "{\"model\":\"r-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", &r) == 0 &&
              r.status == 401, "R1 S2 x-goog-api-key rejected on /v1/chat/completions -> 401 (got %d)", r.status);
        http_resp_free(&r);

        /* S2: Live Anthropic requires real anthropic-version & rejects anthropic-beta + emits Anthropic 401 envelope */
        const char *abody = "{\"model\":\"r-qwen\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/messages", NULL, abody, &r) == 0 &&
              r.status == 401 && r.body && strstr(r.body, "\"authentication_error\"") != NULL,
              "R1 S2 live Anthropic unauth -> 401 Anthropic envelope (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/messages", hok_b, abody, &r) == 0 &&
              r.status == 400 && r.body && strstr(r.body, "anthropic-version") != NULL,
              "R1 S2 live Anthropic missing anthropic-version -> 400 (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);
        char hanth_beta[256];
        snprintf(hanth_beta, sizeof(hanth_beta),
                 "Authorization: Bearer %s\r\nanthropic-version: 2023-06-01\r\nanthropic-beta: bogus-beta\r\n", k_ok);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/messages", hanth_beta, abody, &r) == 0 &&
              r.status == 400 && r.body && strstr(r.body, "anthropic-beta") != NULL,
              "R1 S2 live Anthropic unsupported anthropic-beta -> 400 (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* S3: Live per-tenant RPM=1 quota enforcement across recall, hybridstate, audio, video, imgedit */
        char hq1[160], hq2[160], hq3[160], hq4[160];
        snprintf(hq1, sizeof(hq1), "Authorization: Bearer %s\r\n", k_q1);
        snprintf(hq2, sizeof(hq2), "Authorization: Bearer %s\r\n", k_q2);
        snprintf(hq3, sizeof(hq3), "Authorization: Bearer %s\r\n", k_q3);
        snprintf(hq4, sizeof(hq4), "Authorization: Bearer %s\r\n", k_q4);

        /* t-q1: 1st /v1/recall/query uses RPM=1 -> 200; 2nd -> 429 + Retry-After */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hq1,
                               "{\"query\":\"hello\"}", &r) == 0 && r.status == 200,
              "R1 S3 recall 1st -> 200 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hq1,
                               "{\"query\":\"hello\"}", &r) == 0 && r.status == 429 &&
              header_contains_ci(r.headers, "retry-after:"),
              "R1 S3 recall 2nd -> 429 + Retry-After (got %d)", r.status);
        http_resp_free(&r);
        /* Same saturated tenant t-q1 also blocked 429 on /v1/responses (V3(a)),
         * /v1/hybridstate/cascade/load, /v1/audio/speech, /v1/videos/generations, /v1/images/edits */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/responses", hq1,
                               "{\"model\":\"r-qwen\",\"input\":\"hello\"}", &r) == 0 &&
              r.status == 429 && header_contains_ci(r.headers, "retry-after:") &&
              r.body != NULL && strstr(r.body, "rate_limit_exceeded") != NULL,
              "R1 V3(a) /v1/responses saturated -> 429 + Retry-After (got %d hdr=%s body=%s)",
              r.status, r.headers ? r.headers : "", r.body ? r.body : "");
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/hybridstate/cascade/load", hq1, "", &r) == 0 &&
              r.status == 429, "R1 S3 hybridstate/load saturated -> 429 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/audio/speech", hq1, "{}", &r) == 0 &&
              r.status == 429, "R1 S3 audio/speech saturated -> 429 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", hq1, "{}", &r) == 0 &&
              r.status == 429, "R1 S3 videos/generations saturated -> 429 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/images/edits", hq1, "{}", &r) == 0 &&
              r.status == 429, "R1 S3 images/edits saturated -> 429 (got %d)", r.status);
        http_resp_free(&r);
        /* t-q2 consumes RPM=1 via /v1/audio/speech (returns 503 unconfigured after quota acquire), then 2nd -> 429 */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/audio/speech", hq2, "{}", &r) == 0 &&
              r.status == 503, "R1 S3 audio/speech 1st (unconfigured) -> 503 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/audio/speech", hq2, "{}", &r) == 0 &&
              r.status == 429, "R1 S3 audio/speech 2nd -> 429 (got %d)", r.status);
        http_resp_free(&r);
        /* t-q3 consumes RPM=1 via /v1/videos/generations (501 unconfigured), then 2nd -> 429 */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", hq3, "{}", &r) == 0 &&
              r.status == 501, "R1 S3 videos/generations 1st (unconfigured) -> 501 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/videos/generations", hq3, "{}", &r) == 0 &&
              r.status == 429, "R1 S3 videos/generations 2nd -> 429 (got %d)", r.status);
        http_resp_free(&r);
        /* t-q4 consumes RPM=1 via :countTokens -> 200, then 2nd :countTokens -> 429 Gemini RESOURCE_EXHAUSTED */
        char hq4_g[160];
        snprintf(hq4_g, sizeof(hq4_g), "x-goog-api-key: %s\r\n", k_q4);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1beta/models/r-qwen:countTokens", hq4_g, gbody, &r) == 0 &&
              r.status == 200, "R1 S3 :countTokens 1st -> 200 (got %d)", r.status);
        http_resp_free(&r);
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1beta/models/r-qwen:countTokens", hq4_g, gbody, &r) == 0 &&
              r.status == 429 && r.body && strstr(r.body, "RESOURCE_EXHAUSTED") != NULL,
              "R1 S3 :countTokens 2nd -> 429 Gemini envelope (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);
        (void)hq4;

        CHECK(tripi_server_app_shutdown(app) == 0, "Suite R1 shutdown");
    }

    /* R2: LEGACY_KEY (--api-key) live E2E for S1 (/v1/recall/reindex -> 403) + S5 (hybrid-state + chat parity) */
    {
        static const char k_leg[] = "sk-suite-r-legacy-master";
        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        char cat_json[1024];
        snprintf(cat_json, sizeof(cat_json),
                 "{\"ram_budget_bytes\":1073741824,\"models\":["
                 "{\"id\":\"cascade-hyb\",\"model_path\":\"%s\",\"role\":\"chat\","
                 "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}]}", gguf_path);
        REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "R2 cat");
        TriPiServerBackendFactory bf = { .load_backend = hybrid_e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog               = &cat;
        cfg.backend_factory       = &bf;
        cfg.api_key               = k_leg;
        cfg.model_fingerprint     = k_model_fp;
        cfg.tokenizer_fingerprint = k_tok_fp;

        TriPiServerApp *app = NULL;
        uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "R2 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "R2 bind: %s", err);

        char hleg_a[256], hleg_b[256];
        snprintf(hleg_a, sizeof(hleg_a), "Authorization: Bearer %s\r\nX-Tenant-Id: team-alpha\r\n", k_leg);
        snprintf(hleg_b, sizeof(hleg_b), "Authorization: Bearer %s\r\nX-Tenant-Id: team-beta\r\n", k_leg);
        HttpResp r, rcap;

        /* S1: LEGACY_KEY blocked with 403 on /v1/recall/reindex */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hleg_a, "{}", &r) == 0 &&
              r.status == 403, "R2 S1 LEGACY_KEY /v1/recall/reindex -> 403 (got %d)", r.status);
        http_resp_free(&r);

        /* S5: Capture -> load under LEGACY_KEY + X-Tenant-Id: team-alpha -> chat restores it under SAME key+tenant! */
        const char *cap_req =
            "{\"model\":\"cascade-hyb\","
            "\"packed_evidence\":\"hello world context\","
            "\"separator\":\"\\n---\\n\","
            "\"question\":\"question?\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}]}";
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/hybridstate/cascade/capture", hleg_a, cap_req, &rcap) == 0 &&
              rcap.status == 200 && rcap.body && rcap.body_len >= TRIPI_HYBRID_ENVELOPE_BYTES,
              "R2 S5 capture -> 200 (got %d)", rcap.status);
        if (rcap.status == 200 && rcap.body) {
            char lhdrs[384];
            snprintf(lhdrs, sizeof(lhdrs),
                     "%sX-TriPi-Model: cascade-hyb\r\nX-TriPi-Hybrid-Handle: s5_leg_1\r\n", hleg_a);
            CHECK(e2e_http_request_bin_ex(port, "POST", "/v1/hybridstate/cascade/load",
                                          "application/octet-stream", lhdrs,
                                          (const uint8_t *)rcap.body, rcap.body_len, false, &r) == 0 &&
                  r.status == 200, "R2 S5 LEGACY_KEY load -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
            http_resp_free(&r);

            const char *chat_req =
                "{\"model\":\"cascade-hyb\",\"hybrid_state_page_handle\":\"s5_leg_1\","
                "\"messages\":[{\"role\":\"user\",\"content\":\"hello world context\\n---\\nquestion?\"}],"
                "\"max_tokens\":4,\"stream\":false,\"include_tripi_stats\":true}";
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hleg_a, chat_req, &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "\"hybrid_state_restored\":true") != NULL,
                  "R2 S5 LEGACY_KEY+X-Tenant-Id chat restores hybrid page (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* Different X-Tenant-Id under same LEGACY_KEY MUST NOT see team-alpha's page! */
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/chat/completions", hleg_b, chat_req, &r) == 0 &&
                  r.status == 400, "R2 S5 cross-tenant team-beta isolated -> 400 (got %d)", r.status);
            http_resp_free(&r);

            CHECK(e2e_http_request(port, false, NULL, "DELETE", "/v1/hybridstate/cascade/pages/s5_leg_1",
                                   hleg_a, NULL, &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "\"deleted\":true") != NULL,
                  "R2 S5 LEGACY_KEY delete -> 200 deleted=true (got %d)", r.status);
            http_resp_free(&r);
        }
        http_resp_free(&rcap);
        CHECK(tripi_server_app_shutdown(app) == 0, "Suite R2 shutdown");
    }

    /* R3: Non-episodic (direct ToolOutputArchive + MongrelDB RecallStore) R4 E2E:
     * POST /v1/recall/compress (ingest=true default, persistent read tool) ->
     * POST /v1/recall/query finds it -> POST /v1/recall/reindex ->
     * POST /v1/recall/query NO LONGER returns the stale compressed tool doc
     * (while ephemeral snapshot tool doc remains queryable)! */
    {
        static const char k_r3_adm[] = "sk-suite-r3-admin-9001";
        static const char k_r3_usr[] = "sk-suite-r3-user-9002";
        char ha[65], hu[65];
        tripi_sha256_bytes_hex(k_r3_adm, strlen(k_r3_adm), ha);
        tripi_sha256_bytes_hex(k_r3_usr, strlen(k_r3_usr), hu);

        char auth_path[512], recall_dir[512], idx_dir[512], src_file[600];
        snprintf(auth_path,  sizeof(auth_path),  "%s/suite_r3_auth.json", workdir);
        snprintf(recall_dir, sizeof(recall_dir), "%s/suite_r3_recall",    workdir);
        snprintf(idx_dir,    sizeof(idx_dir),    "%s/suite_r3_repo_src",  workdir);
        (void)mkdir(idx_dir, 0700);
        snprintf(src_file, sizeof(src_file), "%s/stale_mod.c", idx_dir);
        FILE *sfp = fopen(src_file, "wb");
        REQUIRE(sfp != NULL, "R3 write repo file");
        fputs("int r3_repo_marker_symbol = 777;\n", sfp);
        fclose(sfp);

        FILE *afp = fopen(auth_path, "wb");
        REQUIRE(afp != NULL, "R3 write auth config");
        fprintf(afp,
                "{\"version\":1,\"keys\":["
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"ops\",\"key_id\":\"k-r3-adm\","
                "\"scopes\":[\"admin\",\"inference\"],\"rpm\":100,\"max_concurrent\":8,\"tpm\":100000},"
                "{\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-r3\",\"key_id\":\"k-r3-usr\","
                "\"scopes\":[\"inference\"],\"rpm\":100,\"max_concurrent\":8,\"tpm\":100000}"
                "]}\n", ha, hu);
        fclose(afp);

        E2eFactoryCtx fc; memset(&fc, 0, sizeof(fc));
        snprintf(fc.gguf_path, sizeof(fc.gguf_path), "%s", gguf_path);
        TriPiModelCatalog cat; tripi_model_catalog_init(&cat);
        char cat_json[1024];
        snprintf(cat_json, sizeof(cat_json),
                 "{\"ram_budget_bytes\":1073741824,\"models\":["
                 "{\"id\":\"r3-model\",\"model_path\":\"%s\",\"role\":\"chat\","
                 "\"device_policy\":\"cpu\",\"resident_bytes\":67108864,\"preload\":true}]}", gguf_path);
        REQUIRE(tripi_model_catalog_parse_json(cat_json, strlen(cat_json), &cat, err, sizeof(err)) == 0, "R3 cat");
        TriPiServerBackendFactory bf = { .load_backend = e2e_load_backend, .destroy_engine = e2e_destroy_engine, .user = &fc };
        TriPiServerAppConfig cfg; tripi_server_app_config_default(&cfg);
        cfg.catalog                 = &cat;
        cfg.backend_factory         = &bf;
        cfg.auth_config_path        = auth_path;
        cfg.enable_admin            = true;
        cfg.recall_dir              = recall_dir;
        cfg.recall_index_dir        = idx_dir;
        cfg.recall_mongrel_lib_path = "@self";
        cfg.recall_overwrite        = true;
        cfg.episodic_cfg.enabled    = false;

        TriPiServerApp *app = NULL;
        uint16_t port = 0u;
        REQUIRE(tripi_server_app_init(&app, &cfg, err, sizeof(err)) == 0, "R3 init: %s", err);
        tripi_model_catalog_free(&cat);
        REQUIRE(tripi_server_app_start_loopback(app, &port, err, sizeof(err)) == 0, "R3 bind: %s", err);

        char hadm[256], husr[256];
        snprintf(hadm, sizeof(hadm), "Authorization: Bearer %s\r\n", k_r3_adm);
        snprintf(husr, sizeof(husr), "Authorization: Bearer %s\r\n", k_r3_usr);
        HttpResp r;

        /* 1. Compress persistent read_file (ingest defaults to true) + ephemeral pytest */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", husr,
                               "{\"tool_name\":\"read_file\",\"source_path\":\"src/stale_mod.c\","
                               "\"text\":\"R4_STALE_TOOL_DOC_SENTINEL_9981 line one\\nline two\\n\","
                               "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-r3\"}}", &r) == 0 &&
              r.status == 200 && r.body != NULL &&
              strstr(r.body, "\"invalidation_class\":\"persistent_workspace\"") != NULL,
              "R3 R4 compress persistent read_file -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/compress", husr,
                               "{\"tool_name\":\"pytest\","
                               "\"text\":\"R4_EPHEMERAL_TEST_SENTINEL_9982 passed 10/10\\n\","
                               "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-r3\"}}", &r) == 0 &&
              r.status == 200 && r.body != NULL &&
              strstr(r.body, "\"invalidation_class\":\"ephemeral_snapshot\"") != NULL,
              "R3 R4 compress ephemeral pytest -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* 2. Before reindex: /v1/recall/query finds the persistent compressed tool doc */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", husr,
                               "{\"query\":\"R4_STALE_TOOL_DOC_SENTINEL_9981\",\"top_k\":4,"
                               "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-r3\",\"allow_repo\":false}}",
                               &r) == 0 &&
              r.status == 200 && r.body != NULL &&
              strstr(r.body, "R4_STALE_TOOL_DOC_SENTINEL_9981") != NULL,
              "R3 R4 /v1/recall/query finds persistent tool doc before reindex (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* 3. Admin /v1/recall/reindex invalidates persistent tool doc in BOTH ToolOutputArchive & MongrelDB */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hadm, "{}", &r) == 0 &&
              r.status == 200 && r.body != NULL &&
              strstr(r.body, "\"invalidated_persistent_tool_entries\":1") != NULL,
              "R3 R4 admin /v1/recall/reindex -> 200 invalidated=1 (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* 4. After reindex: /v1/recall/query NO LONGER returns the stale persistent compressed tool doc! */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", husr,
                               "{\"query\":\"R4_STALE_TOOL_DOC_SENTINEL_9981\",\"top_k\":4,"
                               "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-r3\",\"allow_repo\":false}}",
                               &r) == 0 &&
              r.status == 200 && r.body != NULL &&
              strstr(r.body, "\"count\":0") != NULL &&
              strstr(r.body, "R4_STALE_TOOL_DOC_SENTINEL_9981") == NULL,
              "R3 R4 /v1/recall/query NO LONGER returns stale persistent tool doc after reindex (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* 5. Ephemeral snapshot tool doc MUST still be returned by /v1/recall/query! */
        CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", husr,
                               "{\"query\":\"R4_EPHEMERAL_TEST_SENTINEL_9982\",\"top_k\":4,"
                               "\"scope\":{\"mode\":\"tenant\",\"tenant_id\":\"tenant-r3\",\"allow_repo\":false}}",
                               &r) == 0 &&
              r.status == 200 && r.body != NULL &&
              strstr(r.body, "R4_EPHEMERAL_TEST_SENTINEL_9982") != NULL,
              "R3 R4 ephemeral pytest tool doc survives reindex in MongrelDB (got %d body=%s)",
              r.status, r.body ? r.body : "");
        http_resp_free(&r);

        /* 6. V2 + C-E4 + C-E2 live E2E: subpath reindex keeps root-relative doc_id ("csrc/foo.c"),
         *    never clobbers root "foo.c", overwrite=true+prune=true prunes deleted files, and
         *    read-only recall_dir propagates HTTP 500 instead of 200 OK! */
        {
            char csrc_sub[640], f_r_foo[700], f_c_foo[700], f_del[700];
            snprintf(csrc_sub, sizeof(csrc_sub), "%s/csrc",       idx_dir);
            snprintf(f_r_foo,  sizeof(f_r_foo),  "%s/foo.c",      idx_dir);
            snprintf(f_c_foo,  sizeof(f_c_foo),  "%s/foo.c",      csrc_sub);
            snprintf(f_del,    sizeof(f_del),    "%s/ephem_rm.c", idx_dir);
            REQUIRE(mkdir(csrc_sub, 0700) == 0, "R3 V2 mkdir csrc");
            FILE *fp = fopen(f_r_foo, "wb");
            REQUIRE(fp != NULL, "R3 V2 write root foo.c");
            fputs("int E2E_ROOT_FOO_KEEP_711 = 711;\n", fp);
            fclose(fp);
            fp = fopen(f_c_foo, "wb");
            REQUIRE(fp != NULL, "R3 V2 write csrc/foo.c");
            fputs("int E2E_CSRC_FOO_OLD_722 = 722;\n", fp);
            fclose(fp);
            fp = fopen(f_del, "wb");
            REQUIRE(fp != NULL, "R3 C-E4 write ephem_rm.c");
            fputs("int E2E_DELETE_ME_PRUNE_733 = 733;\n", fp);
            fclose(fp);

            /* Full-root reindex */
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hadm, "{}", &r) == 0 &&
                  r.status == 200, "R3 V2 full reindex -> 200 (got %d)", r.status);
            http_resp_free(&r);

            /* Update csrc/foo.c and reindex subpath "csrc" */
            fp = fopen(f_c_foo, "wb");
            REQUIRE(fp != NULL, "R3 V2 update csrc/foo.c");
            fputs("int E2E_CSRC_FOO_NEW_723 = 723;\n", fp);
            fclose(fp);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hadm,
                                   "{\"path\":\"csrc\"}", &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "\"files_indexed\":1") != NULL,
                  "R3 V2 subpath reindex 'csrc' -> 200 (got %d body=%s)", r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* Query finds csrc/foo.c with exact doc_id "csrc/foo.c", and root "foo.c" is untouched! */
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hadm,
                                   "{\"query\":\"E2E_CSRC_FOO_NEW_723\",\"top_k\":4,\"allow_repo\":true}", &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "\"doc_id\":\"csrc/foo.c\"") != NULL,
                  "R3 V2 subpath reindex preserved doc_id=='csrc/foo.c' (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/query", hadm,
                                   "{\"query\":\"E2E_ROOT_FOO_KEEP_711\",\"top_k\":4,\"allow_repo\":true}", &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "\"doc_id\":\"foo.c\"") != NULL,
                  "R3 V2 root foo.c not clobbered by subpath reindex (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* C-E4: unlink ephem_rm.c -> overwrite=true + prune=true MUST still prune it! */
            CHECK(unlink(f_del) == 0, "R3 C-E4 unlink ephem_rm.c");
            CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hadm,
                                   "{\"overwrite\":true,\"prune\":true}", &r) == 0 &&
                  r.status == 200 && r.body && strstr(r.body, "\"files_deleted\":1") != NULL,
                  "R3 C-E4 overwrite=true + prune=true pruned deleted file (got %d body=%s)",
                  r.status, r.body ? r.body : "");
            http_resp_free(&r);

            /* C-E2: unwritable recall_dir must return HTTP 500 (never silent 200 OK) */
            if (geteuid() != 0) {
                fp = fopen(f_c_foo, "wb");
                if (fp) { fputs("int E2E_CSRC_FOO_SYNC_ERR_724 = 724;\n", fp); fclose(fp); }
                CHECK(chmod(recall_dir, 0500) == 0, "R3 C-E2 chmod 0500 recall_dir");
                CHECK(e2e_http_request(port, false, NULL, "POST", "/v1/recall/reindex", hadm,
                                       "{\"path\":\"csrc/foo.c\"}", &r) == 0 &&
                      (r.status == 500 || r.status == 507),
                      "R3 C-E2 sync failure returns 500/507 (got %d body=%s)",
                      r.status, r.body ? r.body : "");
                http_resp_free(&r);
                CHECK(chmod(recall_dir, 0700) == 0, "R3 C-E2 restore chmod 0700 recall_dir");
            }
        }

        CHECK(tripi_server_app_shutdown(app) == 0, "Suite R3 shutdown");
    }

    printf("  [PASS] Suite R Live Server Security Remediation (S1/S2/S3/S5/R4)\n");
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
    run_p5_ckpt_transfer_e2e_suite(workdir, gguf_path);
    run_p5_imgedit_e2e_suite(workdir, gguf_path);
    run_p5_audio_e2e_suite(workdir, gguf_path);
    run_p5_video_e2e_suite(workdir, gguf_path);
    run_hybrid_state_restored_e2e_suite(gguf_path);
    run_server_sec_remediation_e2e_suite(workdir, gguf_path);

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
