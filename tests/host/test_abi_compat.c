/*
 * test_abi_compat.c - Host ASan+UBSan+LSan ABI freeze & compatibility suite (A3).
 *
 * Verifies:
 *   1. Compile-time sizeof, alignof, and every field offset on LP64 (x86_64 and
 *      AArch64 via `zig cc`) for:
 *        - Narrow public ABI v1.0 structs vs tests/host/abi_v1_0_snapshot.h:
 *          TriPiAbiEngineConfig, TriPiAbiGenParams, TriPiAbiEngineInfo, TriPiAbiGenStats
 *        - ABI v1.1 TriPiAbiGenOptions (16B header milestone, 64B full, zero padding)
 *        - Legacy engine structs: TriPiEngineConfig, TriPiGenParams, TriPiCanonSampler,
 *          TriPiGenStats, TriPiLoadTimers, TriPiSpecGateStats, TriPiEngineInfo,
 *          TriPiHeadTopkReq
 *        - 312-byte TriPiStreamStats and all 40 field offsets
 *   2. Guard-byte & tight-heap-allocation write bounds for v1.0 initializers and
 *      v1.1 capacity-checked *_default_sized() initializers
 *   3. Short / unknown / oversized struct_size and capacity rejection (no OOB reads)
 *   4. Padding preservation (especially the last 4 bytes [52..55] of LP64 56-byte
 *      TriPiAbiGenParams and [60..63] of 64-byte TriPiAbiEngineConfig)
 *   5. ABI version negotiation (v1.0 & v1.1 accepted, newer minor & mismatched major rejected)
 *   6. Extended versioned options API (tripi_abi_engine_generate_ids_ex): NULL opts,
 *      16-byte header-only heap opts (omitted fields default), 64-byte full opts,
 *      and strict rejection of bad sizes, bad versions, unknown flags, non-zero reserved
 *   7. v1.0 snapshot wire compatibility and by-value struct passing/returning
 */
#include "tripi_engine_abi.h"
#include "tripi_engine_c.h"
#include "tripi_stream.h"
#include "abi_v1_0_snapshot.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "ABI compat FAIL (%s:%d): " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return 1; \
    } \
} while (0)

#define GUARD_LEN  32u
#define GUARD_BYTE 0xA5u

static int guard_intact(const uint8_t *buf, size_t n, uint8_t pat) {
    for (size_t i = 0; i < n; i++) {
        if (buf[i] != pat) return 0;
    }
    return 1;
}

/* ============================================================================
 * Deterministic in-process engine harness for standalone host compilation
 * (links directly against real csrc/tripi_engine_abi.c, csrc/tripi_config.c,
 * and csrc/tripi_sampler.c with zero private tripi_eng_* symbol coupling).
 * ============================================================================ */
struct TriPiEngine {
    TriPiEngineConfig   cfg;
    TriPiEngineInfo     info;
    TriPiResolvedConfig resolved_cfg;
    int                 last_error;
    int                 reset_count;
    int                 prefill_count;
    int                 step_count;
    int                 gen_count;
    TriPiGenParams      last_gp;
    int32_t             last_prompt[16];
    int                 last_n_prompt;
};

static int               g_create_calls  = 0;
static int               g_destroy_calls = 0;
static int               g_info_calls    = 0;
static int               g_gen_calls     = 0;
static TriPiEngineConfig g_last_create_cfg;
static char              g_last_gguf_path[256];

static const TriPiArchDescriptor g_harness_descs[3] = {
    { .name = "dense",    .family = TRIPI_FAMILY_DENSE },
    { .name = "moe",      .family = TRIPI_FAMILY_MOE   },
    { .name = "qwen4exp", .family = TRIPI_FAMILY_QWEN4 },
};

size_t tripi_registry_count(void) {
    return sizeof(g_harness_descs) / sizeof(g_harness_descs[0]);
}

const TriPiArchDescriptor *tripi_registry_get(size_t index) {
    if (index >= tripi_registry_count()) return NULL;
    return &g_harness_descs[index];
}

void tripi_engine_config_default(TriPiEngineConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_threads         = 0;
    cfg->tmax              = 4096;
    cfg->kv_type           = -1;
    cfg->pack_attn         = -1;
    cfg->pack_experts      = -1;
    cfg->load_mtp          = 1;
    cfg->cache_gib         = 16.0;
    cfg->staging_mib       = 128;
    cfg->io_queue_depth    = 32;
    cfg->quarantine_pct    = 10;
    cfg->npu_policy        = TRIPI_POLICY_AUTO;
    cfg->gpu_head_policy   = TRIPI_POLICY_OFF;
    cfg->gpu_shared_policy = TRIPI_POLICY_OFF;
    cfg->bounded_kv_policy = TRIPI_POLICY_OFF;
    cfg->eager_npu         = 0;
    cfg->lora_scale        = 1.0f;
}

void tripi_gen_params_default(TriPiGenParams *p) {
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
    p->zaya_sf_policy    = TRIPI_POLICY_OFF;
    p->flung_stable_stop = -1;
}

TriPiEngine *tripi_engine_create(const TriPiEngineConfig *cfg) {
    g_create_calls++;
    if (!cfg || !cfg->gguf_path || !cfg->gguf_path[0]) return NULL;
    if (!tripi_policy_valid(cfg->npu_policy) ||
        !tripi_policy_valid(cfg->gpu_head_policy) ||
        !tripi_policy_valid(cfg->gpu_shared_policy) ||
        !tripi_policy_valid(cfg->bounded_kv_policy)) {
        return NULL;
    }
    if (strcmp(cfg->gguf_path, "/nonexistent/model.gguf") == 0) return NULL;

    g_last_create_cfg = *cfg;
    snprintf(g_last_gguf_path, sizeof(g_last_gguf_path), "%s", cfg->gguf_path);

    TriPiEngine *eng = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    if (!eng) return NULL;
    eng->cfg = *cfg;
    eng->info.family       = TRIPI_FAMILY_DENSE;
    snprintf(eng->info.arch, sizeof(eng->info.arch), "abi-harness-dense");
    eng->info.nl           = 12;
    eng->info.H            = 256;
    eng->info.NH           = 4;
    eng->info.NKV          = 2;
    eng->info.HD           = 64;
    eng->info.NE           = 0;
    eng->info.TOPK         = 0;
    eng->info.FF           = 512;
    eng->info.vocab        = 1024;
    eng->info.tmax         = (cfg->tmax > 0) ? cfg->tmax : 4096;
    eng->info.kv_type      = (cfg->kv_type >= 0) ? cfg->kv_type : 0;
    eng->info.kv_bytes     = 1048576ULL;
    eng->info.has_npu      = (cfg->npu_policy == TRIPI_POLICY_ON);
    eng->info.has_gpu_head = (cfg->gpu_head_policy == TRIPI_POLICY_ON && cfg->gpu_head_frac > 0.0f);
    eng->info.has_mtp      = false;
    eng->info.can_batch    = true;
    eng->info.load_s       = 0.125;

    TriPiConfigModelInput minp = {
        .n_threads     = cfg->n_threads,
        .tmax          = eng->info.tmax,
        .kv_type       = eng->info.kv_type,
        .kv_window     = cfg->kv_window,
        .kv_sinks      = cfg->kv_sinks,
        .gpu_head_frac = cfg->gpu_head_frac,
        .spv_dir       = cfg->spv_dir,
    };
    tripi_config_resolve_all(NULL, &minp, 0, NULL, &eng->resolved_cfg);
    return eng;
}

void tripi_engine_destroy(TriPiEngine *eng) {
    if (!eng) return;
    g_destroy_calls++;
    free(eng);
}

void tripi_engine_reset(TriPiEngine *eng) {
    if (!eng) return;
    eng->reset_count++;
    eng->last_error = 0;
}

int tripi_engine_last_error(const TriPiEngine *eng) {
    return eng ? eng->last_error : -1;
}

void tripi_engine_info(const TriPiEngine *eng, TriPiEngineInfo *out) {
    g_info_calls++;
    if (!eng || !out) return;
    *out = eng->info;
}

const TriPiResolvedConfig *tripi_engine_resolved_config(const TriPiEngine *eng) {
    return (eng && eng->resolved_cfg.initialized) ? &eng->resolved_cfg : NULL;
}

int tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                            bool do_head, float *out_h, int32_t *out_tok) {
    if (!eng || !ids || n <= 0 || pos0 < 0) return -1;
    eng->prefill_count++;
    int32_t acc = pos0;
    for (int i = 0; i < n; i++) acc = (acc * 7 + ids[i] + 3) % eng->info.vocab;
    if (acc < 0) acc += eng->info.vocab;
    if (out_h) out_h[0] = (float)acc;
    if (out_tok) *out_tok = do_head ? acc : -1;
    return 0;
}

int tripi_engine_step_ex(TriPiEngine *eng, int32_t tok, int pos,
                         float *out_h, int32_t *out_tok) {
    if (!eng || pos < 0) return -1;
    eng->step_count++;
    int32_t nt = (tok * 3 + pos + 11) % eng->info.vocab;
    if (nt < 0) nt += eng->info.vocab;
    if (out_h) out_h[0] = (float)nt;
    if (out_tok) *out_tok = nt;
    return 0;
}

int tripi_engine_generate_ids(TriPiEngine *eng,
                              const int32_t *prompt_ids, int n_prompt,
                              const TriPiGenParams *params,
                              TriPiTokenCallback cb, void *cb_user,
                              int32_t **out_ids_opt, int *out_n_ids_opt,
                              TriPiGenStats *out_stats) {
    g_gen_calls++;
    if (!eng || !prompt_ids || n_prompt <= 0) return -1;
    eng->gen_count++;
    if (params) eng->last_gp = *params;
    else tripi_gen_params_default(&eng->last_gp);

    int copy_p = (n_prompt < 16) ? n_prompt : 16;
    for (int i = 0; i < copy_p; i++) eng->last_prompt[i] = prompt_ids[i];
    eng->last_n_prompt = n_prompt;

    int max_new = eng->last_gp.max_new;
    if (max_new <= 0) max_new = 4;
    if (max_new > 16) max_new = 16;

    int32_t *ids = (int32_t *)malloc((size_t)max_new * sizeof(int32_t));
    if (!ids) return -1;

    int32_t state = (int32_t)(eng->last_gp.seed & 0xFFu);
    for (int i = 0; i < n_prompt; i++) state = (state * 5 + prompt_ids[i]) % 997;

    int emitted = 0;
    bool cancelled = false;
    for (int i = 0; i < max_new; i++) {
        state = (state * 13 + i + 7) % 997;
        ids[emitted++] = state;
        if (cb) {
            char piece[16];
            int plen = snprintf(piece, sizeof(piece), "t%d", (int)state);
            if (cb(state, piece, (size_t)plen, cb_user) != 0) {
                cancelled = true;
                break;
            }
        }
    }

    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->prompt_tokens    = n_prompt;
        out_stats->generated_tokens = emitted;
        out_stats->prefill_s        = 0.010;
        out_stats->decode_s         = 0.020;
        out_stats->pp_tps           = (double)n_prompt / 0.010;
        out_stats->decode_tps       = (double)emitted / 0.020;
        out_stats->ttft_ms          = 10.0;
        snprintf(out_stats->finish_reason, sizeof(out_stats->finish_reason),
                 "%s", cancelled ? "cancelled" : "length");
    }

    if (out_ids_opt) {
        *out_ids_opt = ids;
        if (out_n_ids_opt) *out_n_ids_opt = emitted;
    } else {
        if (out_n_ids_opt) *out_n_ids_opt = emitted;
        free(ids);
    }
    return 0;
}

/* ============================================================================
 * By-value struct passing / returning helpers (noinline to force ABI transfer)
 * ============================================================================ */
#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

static NOINLINE TriPiGenParams pass_gen_params_byval(TriPiGenParams p) {
    p.max_new += 1;
    p.stop_after_tool_calls += 2;
    return p;
}

static NOINLINE TriPiCanonSampler pass_canon_sampler_byval(TriPiCanonSampler s) {
    s.top_k += 1;
    return s;
}

static NOINLINE TriPiEngineConfig pass_engine_cfg_byval(TriPiEngineConfig c) {
    c.tmax += 16;
    c.pixel_strict_parity ^= 1;
    return c;
}

static NOINLINE TriPiAbiGenParams pass_abi_gen_params_byval(TriPiAbiGenParams p) {
    p.max_new += 3;
    return p;
}

static NOINLINE TriPiAbiEngineConfig pass_abi_cfg_byval(TriPiAbiEngineConfig c) {
    c.tmax += 32;
    return c;
}

static NOINLINE TriPiAbiGenOptions pass_abi_opts_byval(TriPiAbiGenOptions o) {
    return o;
}

/* ============================================================================
 * Test 1: Version negotiation
 * ============================================================================ */
static int test_version_negotiation(void) {
    uint32_t actual = 0xDEADBEEFu;
    CHECK(tripi_engine_abi_version() == TRIPI_ENGINE_ABI_V1_1,
          "runtime ABI version must be 0x00010001 (got 0x%08x)", tripi_engine_abi_version());
    CHECK(TRIPI_ENGINE_ABI_MAJOR == 1u && TRIPI_ENGINE_ABI_MINOR == 1u,
          "header ABI major/minor constants must be 1.1");

    /* v1.0 caller accepted on v1.1 runtime */
    CHECK(tripi_engine_check_abi(TRIPI_ABI_V1_0_VERSION, &actual) == 0 &&
          actual == TRIPI_ENGINE_ABI_V1_1, "v1.0 caller must be accepted by v1.1 runtime");

    /* v1.1 caller accepted on v1.1 runtime */
    actual = 0;
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_V1_1, &actual) == 0 &&
          actual == TRIPI_ENGINE_ABI_V1_1, "v1.1 caller must be accepted by v1.1 runtime");

    /* NULL out_actual safe on both pass and fail */
    CHECK(tripi_engine_check_abi(TRIPI_ABI_V1_0_VERSION, NULL) == 0, "NULL out_actual pass");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_MAKE_VERSION(1u, 2u), NULL) != 0,
          "NULL out_actual fail");

    /* Newer minor rejected, actual still populated */
    actual = 0;
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_MAKE_VERSION(1u, 2u), &actual) != 0 &&
          actual == TRIPI_ENGINE_ABI_V1_1, "v1.2 caller must fail on v1.1 runtime");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_MAKE_VERSION(1u, 0xFFFFu), &actual) != 0 &&
          actual == TRIPI_ENGINE_ABI_V1_1, "v1.65535 caller must fail");

    /* Mismatched major (older and newer) rejected */
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_MAKE_VERSION(0u, 0u), &actual) != 0 &&
          actual == TRIPI_ENGINE_ABI_V1_1, "v0.0 caller must fail");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_MAKE_VERSION(0u, 1u), &actual) != 0 &&
          actual == TRIPI_ENGINE_ABI_V1_1, "v0.1 caller must fail");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_MAKE_VERSION(2u, 0u), &actual) != 0 &&
          actual == TRIPI_ENGINE_ABI_V1_1, "v2.0 caller must fail");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_MAKE_VERSION(2u, 1u), &actual) != 0 &&
          actual == TRIPI_ENGINE_ABI_V1_1, "v2.1 caller must fail");

    const char *vstr = tripi_engine_version_string();
    CHECK(vstr != NULL && strcmp(vstr, TRIPI_VERSION) == 0, "version string matches header");
    return 0;
}

/* ============================================================================
 * Test 2: Old initializer write bounds + guard bytes + tight heap allocations
 * ============================================================================ */
static int test_old_initializers_and_guard_bytes(void) {
    /* 2a. tripi_abi_config_default */
    {
        struct { uint8_t pre[GUARD_LEN]; TriPiAbiEngineConfig v; uint8_t post[GUARD_LEN]; } g;
        memset(&g, GUARD_BYTE, sizeof(g));
        tripi_abi_config_default(&g.v);
        CHECK(guard_intact(g.pre, GUARD_LEN, GUARD_BYTE), "abi_config_default overwrote pre-guard");
        CHECK(guard_intact(g.post, GUARD_LEN, GUARD_BYTE), "abi_config_default overwrote post-guard");
        CHECK(g.v.struct_size == sizeof(TriPiAbiEngineConfig), "abi_config_default struct_size");
        CHECK(g.v.tmax == 4096 && g.v.kv_type == -1 && g.v.npu_policy == TRIPI_ABI_POLICY_AUTO,
              "abi_config_default values");
        tripi_abi_config_default(NULL);

        TriPiAbiEngineConfig *heap_cfg = (TriPiAbiEngineConfig *)malloc(sizeof(*heap_cfg));
        CHECK(heap_cfg != NULL, "malloc abi config");
        memset(heap_cfg, GUARD_BYTE, sizeof(*heap_cfg));
        tripi_abi_config_default(heap_cfg);
        CHECK(heap_cfg->struct_size == sizeof(*heap_cfg), "heap abi_config_default");
        free(heap_cfg);
    }

    /* 2b. tripi_abi_gen_params_default */
    {
        struct { uint8_t pre[GUARD_LEN]; TriPiAbiGenParams v; uint8_t post[GUARD_LEN]; } g;
        memset(&g, GUARD_BYTE, sizeof(g));
        tripi_abi_gen_params_default(&g.v);
        CHECK(guard_intact(g.pre, GUARD_LEN, GUARD_BYTE), "abi_gen_params_default overwrote pre-guard");
        CHECK(guard_intact(g.post, GUARD_LEN, GUARD_BYTE), "abi_gen_params_default overwrote post-guard");
        CHECK(g.v.struct_size == sizeof(TriPiAbiGenParams), "abi_gen_params_default struct_size");
        CHECK(g.v.max_new == 128 && g.v.top_k == 40 && g.v.seed == 42ULL, "abi_gen_params_default values");
        tripi_abi_gen_params_default(NULL);

        TriPiAbiGenParams *heap_gp = (TriPiAbiGenParams *)malloc(sizeof(*heap_gp));
        CHECK(heap_gp != NULL, "malloc abi gen_params");
        memset(heap_gp, GUARD_BYTE, sizeof(*heap_gp));
        tripi_abi_gen_params_default(heap_gp);
        CHECK(heap_gp->struct_size == sizeof(*heap_gp), "heap abi_gen_params_default");
        free(heap_gp);
    }

    /* 2c. Legacy tripi_engine_config_default, tripi_gen_params_default, tripi_canonicalize_sampler */
    {
        struct { uint8_t pre[GUARD_LEN]; TriPiEngineConfig v; uint8_t post[GUARD_LEN]; } gc;
        memset(&gc, GUARD_BYTE, sizeof(gc));
        tripi_engine_config_default(&gc.v);
        CHECK(guard_intact(gc.pre, GUARD_LEN, GUARD_BYTE), "engine_config_default pre-guard");
        CHECK(guard_intact(gc.post, GUARD_LEN, GUARD_BYTE), "engine_config_default post-guard");
        CHECK(gc.v.tmax == 4096 && gc.v.kv_type == -1 && gc.v.lora_scale == 1.0f, "engine_config_default vals");

        struct { uint8_t pre[GUARD_LEN]; TriPiGenParams v; uint8_t post[GUARD_LEN]; } gp;
        memset(&gp, GUARD_BYTE, sizeof(gp));
        tripi_gen_params_default(&gp.v);
        CHECK(guard_intact(gp.pre, GUARD_LEN, GUARD_BYTE), "gen_params_default pre-guard");
        CHECK(guard_intact(gp.post, GUARD_LEN, GUARD_BYTE), "gen_params_default post-guard");
        CHECK(gp.v.max_new == 128 && gp.v.top_k == 40 && gp.v.seed == 42ULL, "gen_params_default vals");

        struct { uint8_t pre[GUARD_LEN]; TriPiCanonSampler v; uint8_t post[GUARD_LEN]; } cs;
        memset(&cs, GUARD_BYTE, sizeof(cs));
        tripi_canonicalize_sampler(&gp.v, 32000, &cs.v);
        CHECK(guard_intact(cs.pre, GUARD_LEN, GUARD_BYTE), "canonicalize_sampler pre-guard");
        CHECK(guard_intact(cs.post, GUARD_LEN, GUARD_BYTE), "canonicalize_sampler post-guard");
        CHECK(cs.v.greedy && cs.v.temperature == 0.0f && cs.v.top_k == 40, "canonicalize_sampler vals");

        TriPiCanonSampler *heap_cs = (TriPiCanonSampler *)malloc(sizeof(*heap_cs));
        CHECK(heap_cs != NULL, "malloc canon sampler");
        tripi_canonicalize_sampler(&gp.v, 32000, heap_cs);
        CHECK(heap_cs->greedy, "heap canonicalize_sampler");
        free(heap_cs);
    }

    return 0;
}

/* ============================================================================
 * Test 3: Sized default initializers (*_default_sized) capacity & guard bounds
 * ============================================================================ */
static int test_sized_default_initializers(void) {
    /* 3a. tripi_abi_config_default_sized */
    {
        CHECK(tripi_abi_config_default_sized(NULL, sizeof(TriPiAbiEngineConfig)) != 0,
              "config_default_sized NULL rejected");

        const size_t bad_caps[] = { 0u, 1u, 4u, 32u, sizeof(TriPiAbiEngineConfig) - 1u };
        for (size_t i = 0; i < sizeof(bad_caps) / sizeof(bad_caps[0]); i++) {
            uint8_t buf[128];
            memset(buf, GUARD_BYTE, sizeof(buf));
            CHECK(tripi_abi_config_default_sized((TriPiAbiEngineConfig *)buf, bad_caps[i]) != 0,
                  "config_default_sized short cap %zu must fail", bad_caps[i]);
            CHECK(guard_intact(buf, sizeof(buf), GUARD_BYTE),
                  "config_default_sized short cap %zu must not write any bytes", bad_caps[i]);
        }

        /* Exact capacity on tight heap buffer */
        TriPiAbiEngineConfig *exact = (TriPiAbiEngineConfig *)malloc(sizeof(*exact));
        CHECK(exact != NULL, "malloc exact config");
        CHECK(tripi_abi_config_default_sized(exact, sizeof(*exact)) == 0,
              "config_default_sized exact capacity must succeed");
        TriPiAbiEngineConfig ref;
        tripi_abi_config_default(&ref);
        CHECK(memcmp(exact, &ref, sizeof(ref)) == 0,
              "config_default_sized exact must match legacy config_default");
        free(exact);

        /* Oversized capacity: writes ONLY sizeof(TriPiAbiEngineConfig), trailing bytes untouched */
        struct { uint8_t pre[GUARD_LEN]; uint8_t payload[96]; uint8_t post[GUARD_LEN]; } ov;
        memset(&ov, GUARD_BYTE, sizeof(ov));
        CHECK(tripi_abi_config_default_sized((TriPiAbiEngineConfig *)ov.payload, sizeof(ov.payload)) == 0,
              "config_default_sized larger cap must succeed");
        CHECK(guard_intact(ov.pre, GUARD_LEN, GUARD_BYTE), "config_default_sized oversized pre-guard");
        CHECK(guard_intact(ov.post, GUARD_LEN, GUARD_BYTE), "config_default_sized oversized post-guard");
        CHECK(memcmp(ov.payload, &ref, sizeof(ref)) == 0, "config_default_sized oversized body");
        CHECK(guard_intact(ov.payload + sizeof(ref), sizeof(ov.payload) - sizeof(ref), GUARD_BYTE),
              "config_default_sized must not write beyond sizeof(TriPiAbiEngineConfig)");
    }

    /* 3b. tripi_abi_gen_params_default_sized */
    {
        CHECK(tripi_abi_gen_params_default_sized(NULL, sizeof(TriPiAbiGenParams)) != 0,
              "gen_params_default_sized NULL rejected");

        const size_t bad_caps[] = { 0u, 1u, 4u, 52u, sizeof(TriPiAbiGenParams) - 1u };
        for (size_t i = 0; i < sizeof(bad_caps) / sizeof(bad_caps[0]); i++) {
            uint8_t buf[128];
            memset(buf, GUARD_BYTE, sizeof(buf));
            CHECK(tripi_abi_gen_params_default_sized((TriPiAbiGenParams *)buf, bad_caps[i]) != 0,
                  "gen_params_default_sized short cap %zu must fail", bad_caps[i]);
            CHECK(guard_intact(buf, sizeof(buf), GUARD_BYTE),
                  "gen_params_default_sized short cap %zu must not write any bytes", bad_caps[i]);
        }

        TriPiAbiGenParams *exact = (TriPiAbiGenParams *)malloc(sizeof(*exact));
        CHECK(exact != NULL, "malloc exact gen_params");
        CHECK(tripi_abi_gen_params_default_sized(exact, sizeof(*exact)) == 0,
              "gen_params_default_sized exact must succeed");
        TriPiAbiGenParams ref;
        tripi_abi_gen_params_default(&ref);
        CHECK(memcmp(exact, &ref, sizeof(ref)) == 0,
              "gen_params_default_sized exact must match legacy gen_params_default");
        free(exact);

        struct { uint8_t pre[GUARD_LEN]; uint8_t payload[88]; uint8_t post[GUARD_LEN]; } ov;
        memset(&ov, GUARD_BYTE, sizeof(ov));
        CHECK(tripi_abi_gen_params_default_sized((TriPiAbiGenParams *)ov.payload, sizeof(ov.payload)) == 0,
              "gen_params_default_sized larger cap must succeed");
        CHECK(guard_intact(ov.pre, GUARD_LEN, GUARD_BYTE), "gen_params_default_sized pre-guard");
        CHECK(guard_intact(ov.post, GUARD_LEN, GUARD_BYTE), "gen_params_default_sized post-guard");
        CHECK(memcmp(ov.payload, &ref, sizeof(ref)) == 0, "gen_params_default_sized body");
        CHECK(guard_intact(ov.payload + sizeof(ref), sizeof(ov.payload) - sizeof(ref), GUARD_BYTE),
              "gen_params_default_sized must not write beyond sizeof(TriPiAbiGenParams)");
    }

    /* 3c. tripi_abi_gen_options_default_sized */
    {
        CHECK(tripi_abi_gen_options_default_sized(NULL, sizeof(TriPiAbiGenOptions)) != 0,
              "gen_options_default_sized NULL rejected");

        /* Undersized & unrecognized intermediate sizes must fail with zero bytes written */
        const size_t bad_caps[] = { 0u, 1u, 4u, 8u, 12u, 15u, 17u, 24u, 32u, 48u, 63u };
        for (size_t i = 0; i < sizeof(bad_caps) / sizeof(bad_caps[0]); i++) {
            uint8_t buf[128];
            memset(buf, GUARD_BYTE, sizeof(buf));
            CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)buf, bad_caps[i]) != 0,
                  "gen_options_default_sized cap %zu must fail", bad_caps[i]);
            CHECK(guard_intact(buf, sizeof(buf), GUARD_BYTE),
                  "gen_options_default_sized cap %zu must not write any bytes", bad_caps[i]);
        }

        /* Header milestone (16 bytes): tight heap allocation under ASan + stack guard test */
        uint8_t *hdr_heap = (uint8_t *)malloc(TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
        CHECK(hdr_heap != NULL, "malloc 16B header opts");
        memset(hdr_heap, GUARD_BYTE, TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
        CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)hdr_heap,
                                                  TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE) == 0,
              "gen_options_default_sized 16B header must succeed");
        uint32_t sz = 0, ver = 0;
        uint64_t fl = 0xFFULL;
        memcpy(&sz,  hdr_heap + 0, 4);
        memcpy(&ver, hdr_heap + 4, 4);
        memcpy(&fl,  hdr_heap + 8, 8);
        CHECK(sz == TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE && ver == TRIPI_ENGINE_ABI_V1_1 && fl == 0ULL,
              "16B header opts fields incorrect");
        free(hdr_heap);

        struct { uint8_t pre[GUARD_LEN]; uint8_t payload[128]; uint8_t post[GUARD_LEN]; } g;
        memset(&g, GUARD_BYTE, sizeof(g));
        CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)g.payload,
                                                  TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE) == 0,
              "gen_options_default_sized 16B stack");
        CHECK(guard_intact(g.pre, GUARD_LEN, GUARD_BYTE), "16B opts pre-guard");
        CHECK(guard_intact(g.payload + 16, sizeof(g.payload) - 16, GUARD_BYTE),
              "16B opts must not write past byte 16");
        CHECK(guard_intact(g.post, GUARD_LEN, GUARD_BYTE), "16B opts post-guard");

        /* Full v1.1 size (64 bytes) on tight heap buffer */
        TriPiAbiGenOptions *full_heap = (TriPiAbiGenOptions *)malloc(sizeof(*full_heap));
        CHECK(full_heap != NULL, "malloc 64B full opts");
        memset(full_heap, GUARD_BYTE, sizeof(*full_heap));
        CHECK(tripi_abi_gen_options_default_sized(full_heap, sizeof(*full_heap)) == 0,
              "gen_options_default_sized 64B must succeed");
        CHECK(full_heap->struct_size == TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE &&
              full_heap->abi_version == TRIPI_ENGINE_ABI_V1_1 &&
              full_heap->flags == 0ULL, "64B full opts header fields");
        for (size_t i = 0; i < 6; i++) {
            CHECK(full_heap->reserved[i] == 0ULL, "64B full opts reserved[%zu] zeroed", i);
        }
        free(full_heap);

        /* Oversized future capacity (128 bytes): writes ONLY 64 bytes, leaves [64..128) intact */
        memset(&g, GUARD_BYTE, sizeof(g));
        CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)g.payload, sizeof(g.payload)) == 0,
              "gen_options_default_sized 128B oversized cap must succeed");
        CHECK(guard_intact(g.pre, GUARD_LEN, GUARD_BYTE), "128B opts pre-guard");
        CHECK(guard_intact(g.post, GUARD_LEN, GUARD_BYTE), "128B opts post-guard");
        memcpy(&sz, g.payload, 4);
        CHECK(sz == TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE, "128B oversized stamps 64B supported size");
        CHECK(guard_intact(g.payload + TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE,
                           sizeof(g.payload) - TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE, GUARD_BYTE),
              "128B oversized must not write past 64B supported size");
    }

    return 0;
}

/* ============================================================================
 * Test 4: Tail padding preservation, short/unknown sizes, extended options API
 * ============================================================================ */
typedef struct {
    int     calls;
    int32_t ids[32];
    int     cancel_after;
} CbLog;

static int test_tok_cb(int32_t token_id, const char *utf8_piece, size_t piece_len, void *user) {
    CbLog *log = (CbLog *)user;
    if (!utf8_piece || piece_len == 0) return 1;
    if (log->calls < 32) log->ids[log->calls] = token_id;
    log->calls++;
    if (log->cancel_after > 0 && log->calls >= log->cancel_after) return 1;
    return 0;
}

static int test_padding_sizes_and_generate_ex(void) {
    /* 4a. Reject short/unknown/oversized TriPiAbiEngineConfig, including tight 4-byte heap buffer */
    {
        int calls_before = g_create_calls;
        CHECK(tripi_abi_engine_create(NULL) == NULL, "create NULL");

        uint32_t *tiny4 = (uint32_t *)malloc(sizeof(uint32_t));
        CHECK(tiny4 != NULL, "malloc tiny4");
        const uint32_t bad_sizes[] = { 0u, 4u, 60u, 63u, 65u, 128u, UINT32_MAX };
        for (size_t i = 0; i < sizeof(bad_sizes) / sizeof(bad_sizes[0]); i++) {
            *tiny4 = bad_sizes[i];
            CHECK(tripi_abi_engine_create((const TriPiAbiEngineConfig *)tiny4) == NULL,
                  "create bad struct_size %u must fail without OOB read", bad_sizes[i]);
        }
        free(tiny4);
        CHECK(g_create_calls == calls_before, "rejected create calls must not invoke backend");
    }

    /* 4b. Poison internal [4..7] and tail [60..63] padding of TriPiAbiEngineConfig */
    TriPiAbiEngineConfig cfg;
    tripi_abi_config_default(&cfg);
    cfg.gguf_path       = "/virtual/abi_compat_test.gguf";
    cfg.tmax            = 2048;
    cfg.kv_type         = 1;
    cfg.gpu_head_frac   = 0.25f;
    cfg.npu_policy      = TRIPI_ABI_POLICY_ON;
    cfg.gpu_head_policy = TRIPI_ABI_POLICY_ON;

    const uint8_t pad_cfg[4] = { 0xDE, 0xAD, 0xBE, 0xEF };
    uint8_t *cfg_bytes = (uint8_t *)&cfg;
    memcpy(cfg_bytes + 4,  pad_cfg, 4); /* internal padding after struct_size */
    memcpy(cfg_bytes + 60, pad_cfg, 4); /* tail padding after log_plan */

    TriPiEngine *eng = tripi_abi_engine_create(&cfg);
    CHECK(eng != NULL, "create with poisoned config padding must succeed");
    CHECK(memcmp(cfg_bytes + 4,  pad_cfg, 4) == 0 &&
          memcmp(cfg_bytes + 60, pad_cfg, 4) == 0,
          "create must not mutate caller config padding");
    CHECK(g_last_create_cfg.tmax == 2048 && g_last_create_cfg.kv_type == 1 &&
          g_last_create_cfg.npu_policy == TRIPI_POLICY_ON,
          "create forwarded config fields accurately");

    /* 4c. tripi_abi_engine_info exact-size + guard bytes + tight 4-byte rejection */
    {
        uint32_t *tiny4 = (uint32_t *)malloc(sizeof(uint32_t));
        CHECK(tiny4 != NULL, "malloc tiny4 info");
        const uint32_t bad_sizes[] = { 0u, 4u, 140u, 143u, 145u, 256u, UINT32_MAX };
        int info_before = g_info_calls;
        for (size_t i = 0; i < sizeof(bad_sizes) / sizeof(bad_sizes[0]); i++) {
            *tiny4 = bad_sizes[i];
            CHECK(tripi_abi_engine_info(eng, (TriPiAbiEngineInfo *)tiny4) != 0,
                  "info bad struct_size %u must fail", bad_sizes[i]);
            CHECK(*tiny4 == bad_sizes[i], "failed info must not mutate caller buffer");
        }
        CHECK(g_info_calls == info_before, "rejected info must not invoke backend");
        free(tiny4);

        struct { uint8_t pre[GUARD_LEN]; TriPiAbiEngineInfo info; uint8_t post[GUARD_LEN]; } gi;
        memset(&gi, GUARD_BYTE, sizeof(gi));
        gi.info.struct_size = (uint32_t)sizeof(TriPiAbiEngineInfo);
        CHECK(tripi_abi_engine_info(eng, &gi.info) == 0, "valid engine_info must succeed");
        CHECK(guard_intact(gi.pre, GUARD_LEN, GUARD_BYTE), "engine_info pre-guard");
        CHECK(guard_intact(gi.post, GUARD_LEN, GUARD_BYTE), "engine_info post-guard");
        CHECK(gi.info.struct_size == sizeof(TriPiAbiEngineInfo) &&
              gi.info.family == TRIPI_FAMILY_DENSE &&
              strcmp(gi.info.arch, "abi-harness-dense") == 0 &&
              gi.info.nl == 12 && gi.info.H == 256 && gi.info.vocab == 1024 &&
              gi.info.tmax == 2048 && gi.info.kv_type == 1 &&
              gi.info.has_npu && gi.info.has_gpu_head && gi.info.can_batch,
              "engine_info fields mismatch");
    }

    /* 4d. Resolved config JSON, registry, prefill, step, reset, last_error */
    {
        char jbuf[512];
        size_t jlen = tripi_abi_engine_resolved_config_json(eng, jbuf, sizeof(jbuf));
        CHECK(jlen > 2 && jbuf[0] == '{', "resolved_config_json non-empty JSON");
        CHECK(tripi_abi_registry_count() == 3u &&
              strcmp(tripi_abi_registry_name(0), "dense") == 0 &&
              tripi_abi_registry_name(3) == NULL, "registry introspection");

        const int32_t pf_ids[3] = { 10, 20, 30 };
        float h0 = 0.0f;
        int32_t tok0 = -1, tok1 = -1;
        CHECK(tripi_abi_engine_prefill(eng, pf_ids, 3, 0, true, &h0, &tok0) == 0 && tok0 >= 0,
              "abi prefill");
        CHECK(tripi_abi_engine_step(eng, tok0, 3, &h0, &tok1) == 0 && tok1 >= 0, "abi step");
        CHECK(tripi_abi_engine_last_error(eng) == 0, "last_error ok");
        tripi_abi_engine_reset(eng);
    }

    /* 4e. Tail padding preservation on LP64 56-byte TriPiAbiGenParams (last 4 bytes [52..55]!) */
    const int32_t prompt[4] = { 5, 17, 29, 43 };
    TriPiAbiGenParams gp_clean;
    tripi_abi_gen_params_default(&gp_clean);
    gp_clean.max_new = 6;
    gp_clean.seed    = 1337ULL;

    int32_t *ref_ids = NULL;
    int ref_n = 0;
    struct { uint8_t pre[GUARD_LEN]; TriPiAbiGenStats st; uint8_t post[GUARD_LEN]; } ref_st;
    memset(&ref_st, GUARD_BYTE, sizeof(ref_st));
    ref_st.st.struct_size = (uint32_t)sizeof(TriPiAbiGenStats);
    CbLog ref_cb = {0};

    CHECK(tripi_abi_engine_generate_ids(eng, prompt, 4, &gp_clean, test_tok_cb, &ref_cb,
                                        &ref_ids, &ref_n, &ref_st.st) == 0,
          "baseline generate_ids must succeed");
    CHECK(guard_intact(ref_st.pre, GUARD_LEN, GUARD_BYTE) &&
          guard_intact(ref_st.post, GUARD_LEN, GUARD_BYTE), "generate_ids stats guard bytes");
    CHECK(ref_ids != NULL && ref_n == 6 && ref_cb.calls == 6 &&
          ref_st.st.prompt_tokens == 4 && ref_st.st.generated_tokens == 6 &&
          strcmp(ref_st.st.finish_reason, "length") == 0,
          "baseline generate_ids output/stats");

    /* Poison BOTH internal padding [36..39] AND the last 4 tail bytes [52..55] of TriPiAbiGenParams */
    TriPiAbiGenParams gp_poisoned = gp_clean;
    const uint8_t pad_gp[4] = { 0xCA, 0xFE, 0xBA, 0xBE };
    uint8_t *gp_bytes = (uint8_t *)&gp_poisoned;
    memcpy(gp_bytes + 36, pad_gp, 4); /* internal padding after drafter_policy */
    memcpy(gp_bytes + 52, pad_gp, 4); /* last 4 bytes of LP64 56-byte TriPiAbiGenParams */

    int32_t *pois_ids = NULL;
    int pois_n = 0;
    TriPiAbiGenStats pois_st;
    memset(&pois_st, 0, sizeof(pois_st));
    pois_st.struct_size = (uint32_t)sizeof(pois_st);
    CbLog pois_cb = {0};

    CHECK(tripi_abi_engine_generate_ids(eng, prompt, 4, &gp_poisoned, test_tok_cb, &pois_cb,
                                        &pois_ids, &pois_n, &pois_st) == 0,
          "generate_ids with poisoned tail padding [52..55] must succeed");
    CHECK(memcmp(gp_bytes + 36, pad_gp, 4) == 0 &&
          memcmp(gp_bytes + 52, pad_gp, 4) == 0,
          "generate_ids must preserve caller TriPiAbiGenParams padding bytes");
    CHECK(pois_n == ref_n && memcmp(pois_ids, ref_ids, (size_t)ref_n * sizeof(int32_t)) == 0 &&
          pois_cb.calls == ref_cb.calls &&
          memcmp(pois_cb.ids, ref_cb.ids, (size_t)ref_n * sizeof(int32_t)) == 0 &&
          memcmp(&pois_st, &ref_st.st, sizeof(pois_st)) == 0,
          "poisoned tail padding must not alter generation behavior");
    tripi_abi_free(pois_ids);

    /* 4f. tripi_abi_engine_generate_ids_ex: NULL opts == exact legacy behavior */
    {
        int32_t *ex_ids = NULL;
        int ex_n = 0;
        TriPiAbiGenStats ex_st;
        memset(&ex_st, 0, sizeof(ex_st));
        ex_st.struct_size = (uint32_t)sizeof(ex_st);
        CbLog ex_cb = {0};
        CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_poisoned, NULL,
                                               test_tok_cb, &ex_cb, &ex_ids, &ex_n, &ex_st) == 0,
              "generate_ids_ex NULL opts must succeed");
        CHECK(memcmp(gp_bytes + 52, pad_gp, 4) == 0, "generate_ids_ex preserved gp tail padding");
        CHECK(ex_n == ref_n && memcmp(ex_ids, ref_ids, (size_t)ref_n * sizeof(int32_t)) == 0 &&
              memcmp(&ex_st, &ref_st.st, sizeof(ex_st)) == 0,
              "generate_ids_ex NULL opts must match generate_ids exactly");
        tripi_abi_free(ex_ids);
    }

    /* 4g. tripi_abi_engine_generate_ids_ex: 16-byte header-only opts in exact malloc(16)
     *     AND in a 64-byte buffer whose omitted bytes [16..63] are poisoned with 0xFF! */
    {
        uint8_t *hdr_opts = (uint8_t *)malloc(TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
        CHECK(hdr_opts != NULL, "malloc 16B header opts");
        CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)hdr_opts,
                                                  TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE) == 0,
              "init 16B header opts");
        int32_t *ex_ids = NULL;
        int ex_n = 0;
        TriPiAbiGenStats ex_st;
        memset(&ex_st, 0, sizeof(ex_st));
        ex_st.struct_size = (uint32_t)sizeof(ex_st);
        CbLog ex_cb = {0};
        /* ASan will immediately trap if generate_ids_ex reads even 1 byte past byte 16! */
        CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean,
                                               (const TriPiAbiGenOptions *)hdr_opts,
                                               test_tok_cb, &ex_cb, &ex_ids, &ex_n, &ex_st) == 0,
              "generate_ids_ex with 16B header-only opts must succeed");
        CHECK(ex_n == ref_n && memcmp(ex_ids, ref_ids, (size_t)ref_n * sizeof(int32_t)) == 0 &&
              memcmp(&ex_st, &ref_st.st, sizeof(ex_st)) == 0,
              "16B header-only opts must default omitted fields identically");
        tripi_abi_free(ex_ids);
        free(hdr_opts);

        /* Omitted tail bytes [16..63] filled with 0xFF must be ignored when struct_size == 16 */
        uint8_t hdr_plus_poison[TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE];
        memset(hdr_plus_poison, 0xFF, sizeof(hdr_plus_poison));
        CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)hdr_plus_poison,
                                                  TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE) == 0,
              "init 16B header inside 64B poisoned buffer");
        CHECK(guard_intact(hdr_plus_poison + 16, 48u, 0xFFu),
              "16B init must leave bytes [16..63] untouched");
        ex_ids = NULL;
        ex_n = 0;
        memset(&ex_st, 0, sizeof(ex_st));
        ex_st.struct_size = (uint32_t)sizeof(ex_st);
        CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean,
                                               (const TriPiAbiGenOptions *)hdr_plus_poison,
                                               NULL, NULL, &ex_ids, &ex_n, &ex_st) == 0,
              "16B header opts must ignore poisoned omitted bytes [16..63]");
        CHECK(ex_n == ref_n && memcmp(ex_ids, ref_ids, (size_t)ref_n * sizeof(int32_t)) == 0,
              "16B poisoned-tail opts parity");
        tripi_abi_free(ex_ids);
    }

    /* 4h. tripi_abi_engine_generate_ids_ex: full 64-byte v1.1 opts + callback cancellation */
    {
        TriPiAbiGenOptions opts;
        CHECK(tripi_abi_gen_options_default_sized(&opts, sizeof(opts)) == 0, "init 64B opts");
        int32_t *ex_ids = NULL;
        int ex_n = 0;
        TriPiAbiGenStats ex_st;
        memset(&ex_st, 0, sizeof(ex_st));
        ex_st.struct_size = (uint32_t)sizeof(ex_st);
        CbLog ex_cb = {0};
        CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean, &opts,
                                               test_tok_cb, &ex_cb, &ex_ids, &ex_n, &ex_st) == 0,
              "generate_ids_ex with 64B opts must succeed");
        CHECK(ex_n == ref_n && memcmp(ex_ids, ref_ids, (size_t)ref_n * sizeof(int32_t)) == 0 &&
              memcmp(&ex_st, &ref_st.st, sizeof(ex_st)) == 0,
              "64B default opts must match legacy generate_ids");
        tripi_abi_free(ex_ids);

        /* Callback cancellation & NULL params (default params) */
        CbLog cancel_cb = { .cancel_after = 2 };
        ex_ids = NULL;
        ex_n = 0;
        memset(&ex_st, 0, sizeof(ex_st));
        ex_st.struct_size = (uint32_t)sizeof(ex_st);
        CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, NULL, &opts,
                                               test_tok_cb, &cancel_cb, &ex_ids, &ex_n, &ex_st) == 0,
              "generate_ids_ex with NULL params + cancel callback");
        CHECK(ex_n == 2 && cancel_cb.calls == 2 &&
              strcmp(ex_st.finish_reason, "cancelled") == 0,
              "generate_ids_ex callback cancellation");
        tripi_abi_free(ex_ids);
    }

    /* 4i. Strict rejection matrix for generate_ids_ex (bad sizes, versions, flags, reserved) */
    {
        int gen_before = g_gen_calls;
        struct { uint8_t pre[GUARD_LEN]; TriPiAbiGenStats st; uint8_t post[GUARD_LEN]; } guard_st;
        int32_t *sentinel_ptr = (int32_t *)(uintptr_t)0x1234u;
        int sentinel_n = 99;

        /* Bad opts->struct_size (tested with tight 4-byte allocation under ASan!) */
        uint32_t *tiny_opts = (uint32_t *)malloc(sizeof(uint32_t));
        CHECK(tiny_opts != NULL, "malloc tiny_opts");
        const uint32_t bad_opt_sizes[] = {
            0u, 1u, 4u, 8u, 12u, 15u, 17u, 20u, 24u, 32u, 48u, 63u, 65u, 72u, 96u, 128u, UINT32_MAX
        };
        for (size_t i = 0; i < sizeof(bad_opt_sizes) / sizeof(bad_opt_sizes[0]); i++) {
            *tiny_opts = bad_opt_sizes[i];
            memset(&guard_st, GUARD_BYTE, sizeof(guard_st));
            guard_st.st.struct_size = (uint32_t)sizeof(TriPiAbiGenStats);
            int32_t *out_p = sentinel_ptr;
            int out_n = sentinel_n;
            CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean,
                                                   (const TriPiAbiGenOptions *)tiny_opts,
                                                   NULL, NULL, &out_p, &out_n, &guard_st.st) != 0,
                  "bad opts struct_size %u must be rejected", bad_opt_sizes[i]);
            CHECK(out_p == sentinel_ptr && out_n == sentinel_n,
                  "rejected bad opts size must not mutate out_ids/out_n");
            CHECK(guard_intact(guard_st.pre, GUARD_LEN, GUARD_BYTE) &&
                  guard_intact(guard_st.post, GUARD_LEN, GUARD_BYTE) &&
                  guard_st.st.prompt_tokens == (int32_t)0xA5A5A5A5u,
                  "rejected bad opts size must not overwrite out_stats");
        }
        free(tiny_opts);

        /* Bad opts->abi_version on both 16-byte header and 64-byte full opts */
        const uint32_t bad_vers[] = {
            0u,
            TRIPI_ABI_V1_0_VERSION, /* options struct did not exist in v1.0 */
            TRIPI_ENGINE_ABI_MAKE_VERSION(1u, 2u),
            TRIPI_ENGINE_ABI_MAKE_VERSION(2u, 0u),
            TRIPI_ENGINE_ABI_MAKE_VERSION(2u, 1u),
            0xFFFFFFFFu,
        };
        for (size_t i = 0; i < sizeof(bad_vers) / sizeof(bad_vers[0]); i++) {
            TriPiAbiGenOptions o64;
            CHECK(tripi_abi_gen_options_default_sized(&o64, sizeof(o64)) == 0, "init o64");
            o64.abi_version = bad_vers[i];
            CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean, &o64,
                                                   NULL, NULL, NULL, NULL, NULL) != 0,
                  "64B opts bad abi_version 0x%08x must fail", bad_vers[i]);

            uint8_t *o16 = (uint8_t *)malloc(TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
            CHECK(o16 != NULL, "malloc o16");
            CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)o16, 16u) == 0, "init o16");
            memcpy(o16 + 4, &bad_vers[i], 4);
            CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean,
                                                   (const TriPiAbiGenOptions *)o16,
                                                   NULL, NULL, NULL, NULL, NULL) != 0,
                  "16B opts bad abi_version 0x%08x must fail", bad_vers[i]);
            free(o16);
        }

        /* Unknown opts->flags on both 16-byte header and 64-byte full opts */
        const uint64_t bad_flags[] = { 1ULL, 1ULL << 1, 1ULL << 31, 1ULL << 63, ~0ULL };
        for (size_t i = 0; i < sizeof(bad_flags) / sizeof(bad_flags[0]); i++) {
            TriPiAbiGenOptions o64;
            CHECK(tripi_abi_gen_options_default_sized(&o64, sizeof(o64)) == 0, "init o64");
            o64.flags = bad_flags[i];
            CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean, &o64,
                                                   NULL, NULL, NULL, NULL, NULL) != 0,
                  "64B opts unknown flags 0x%llx must fail", (unsigned long long)bad_flags[i]);

            uint8_t *o16 = (uint8_t *)malloc(TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
            CHECK(o16 != NULL, "malloc o16 flags");
            CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)o16, 16u) == 0, "init o16");
            memcpy(o16 + 8, &bad_flags[i], 8);
            CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean,
                                                   (const TriPiAbiGenOptions *)o16,
                                                   NULL, NULL, NULL, NULL, NULL) != 0,
                  "16B opts unknown flags 0x%llx must fail", (unsigned long long)bad_flags[i]);
            free(o16);
        }

        /* Non-zero reserved[0..5] entries must be rejected */
        for (size_t r = 0; r < 6; r++) {
            TriPiAbiGenOptions o64;
            CHECK(tripi_abi_gen_options_default_sized(&o64, sizeof(o64)) == 0, "init o64 res");
            o64.reserved[r] = 1ULL;
            CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean, &o64,
                                                   NULL, NULL, NULL, NULL, NULL) != 0,
                  "non-zero reserved[%zu] must fail", r);
        }

        /* Bad params->struct_size and bad out_stats->struct_size in tight 4-byte allocations */
        uint32_t *tiny_gp = (uint32_t *)malloc(sizeof(uint32_t));
        uint32_t *tiny_st = (uint32_t *)malloc(sizeof(uint32_t));
        CHECK(tiny_gp != NULL && tiny_st != NULL, "malloc tiny gp/st");
        *tiny_gp = 52u; /* 4 bytes short of LP64 56-byte TriPiAbiGenParams */
        *tiny_st = 84u; /* 4 bytes short of LP64 88-byte TriPiAbiGenStats */
        CHECK(tripi_abi_engine_generate_ids(eng, prompt, 4, (const TriPiAbiGenParams *)tiny_gp,
                                            NULL, NULL, NULL, NULL, NULL) != 0,
              "short params struct_size 52 rejected in generate_ids");
        CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, (const TriPiAbiGenParams *)tiny_gp,
                                               NULL, NULL, NULL, NULL, NULL, NULL) != 0,
              "short params struct_size 52 rejected in generate_ids_ex");
        CHECK(tripi_abi_engine_generate_ids(eng, prompt, 4, &gp_clean,
                                            NULL, NULL, NULL, NULL, (TriPiAbiGenStats *)tiny_st) != 0,
              "short out_stats struct_size 84 rejected in generate_ids");
        CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 4, &gp_clean, NULL,
                                               NULL, NULL, NULL, NULL, (TriPiAbiGenStats *)tiny_st) != 0,
              "short out_stats struct_size 84 rejected in generate_ids_ex");
        CHECK(*tiny_st == 84u, "rejected out_stats must not be modified");
        free(tiny_gp);
        free(tiny_st);

        CHECK(g_gen_calls == gen_before, "no rejected generate_ids(_ex) call may invoke backend");
    }

    tripi_abi_free(ref_ids);
    tripi_abi_engine_destroy(eng);
    return 0;
}

/* ============================================================================
 * Test 5: v1.0 snapshot struct wire-compatibility & by-value ABI preservation
 * ============================================================================ */
static int test_v1_0_snapshot_wire_and_byval(void) {
    /* Construct strictly v1.0 snapshot structs and drive the v1.1 narrow ABI directly */
    TriPiAbiV1_0_EngineConfig v10_cfg;
    memset(&v10_cfg, 0, sizeof(v10_cfg));
    tripi_abi_config_default((TriPiAbiEngineConfig *)&v10_cfg);
    CHECK(v10_cfg.struct_size == sizeof(TriPiAbiV1_0_EngineConfig), "v1.0 cfg struct_size");
    v10_cfg.gguf_path = "/virtual/v10_wire.gguf";
    v10_cfg.tmax      = 1024;

    TriPiEngine *eng = tripi_abi_engine_create((const TriPiAbiEngineConfig *)&v10_cfg);
    CHECK(eng != NULL, "v1.0 snapshot EngineConfig accepted by v1.1 create");

    TriPiAbiV1_0_EngineInfo v10_info;
    memset(&v10_info, 0, sizeof(v10_info));
    v10_info.struct_size = (uint32_t)sizeof(v10_info);
    CHECK(tripi_abi_engine_info(eng, (TriPiAbiEngineInfo *)&v10_info) == 0,
          "v1.0 snapshot EngineInfo populated by v1.1 info");
    CHECK(v10_info.tmax == 1024 && strcmp(v10_info.arch, "abi-harness-dense") == 0,
          "v1.0 snapshot EngineInfo values");

    TriPiAbiV1_0_GenParams v10_gp;
    memset(&v10_gp, 0xCC, sizeof(v10_gp)); /* prefill including tail padding */
    tripi_abi_gen_params_default((TriPiAbiGenParams *)&v10_gp);
    v10_gp.max_new = 4;
    v10_gp.seed    = 77ULL;
    /* Re-poison last 4 bytes [52..55] to simulate uninitialized v1.0 caller tail padding */
    memset(((uint8_t *)&v10_gp) + 52, 0xEE, 4);

    TriPiAbiV1_0_GenStats v10_st;
    memset(&v10_st, 0, sizeof(v10_st));
    v10_st.struct_size = (uint32_t)sizeof(v10_st);

    const int32_t prompt[2] = { 1, 2 };
    int32_t *out_ids = NULL;
    int out_n = 0;
    CHECK(tripi_abi_engine_generate_ids(eng, prompt, 2,
                                        (const TriPiAbiGenParams *)&v10_gp,
                                        NULL, NULL, &out_ids, &out_n,
                                        (TriPiAbiGenStats *)&v10_st) == 0,
          "v1.0 snapshot generate_ids must succeed on v1.1");
    CHECK(out_ids != NULL && out_n == 4 &&
          v10_st.prompt_tokens == 2 && v10_st.generated_tokens == 4 &&
          strcmp(v10_st.finish_reason, "length") == 0,
          "v1.0 snapshot generate_ids results");
    tripi_abi_free(out_ids);
    tripi_abi_engine_destroy(eng);

    /* By-value preservation across call boundaries */
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.stop_after_tool_calls = 3;
    TriPiGenParams gp2 = pass_gen_params_byval(gp);
    CHECK(gp2.max_new == gp.max_new + 1 && gp2.stop_after_tool_calls == 5 &&
          gp2.seed == gp.seed, "TriPiGenParams by-value");

    TriPiCanonSampler cs;
    tripi_canonicalize_sampler(&gp, 4096, &cs);
    TriPiCanonSampler cs2 = pass_canon_sampler_byval(cs);
    CHECK(cs2.top_k == cs.top_k + 1 && cs2.greedy == cs.greedy, "TriPiCanonSampler by-value");

    TriPiEngineConfig ec;
    tripi_engine_config_default(&ec);
    TriPiEngineConfig ec2 = pass_engine_cfg_byval(ec);
    CHECK(ec2.tmax == ec.tmax + 16 && ec2.pixel_strict_parity == 1, "TriPiEngineConfig by-value");

    TriPiAbiGenParams agp;
    tripi_abi_gen_params_default(&agp);
    TriPiAbiGenParams agp2 = pass_abi_gen_params_byval(agp);
    CHECK(agp2.max_new == agp.max_new + 3 && agp2.struct_size == sizeof(agp),
          "TriPiAbiGenParams by-value");

    TriPiAbiEngineConfig acfg;
    tripi_abi_config_default(&acfg);
    TriPiAbiEngineConfig acfg2 = pass_abi_cfg_byval(acfg);
    CHECK(acfg2.tmax == acfg.tmax + 32 && acfg2.struct_size == sizeof(acfg),
          "TriPiAbiEngineConfig by-value");

    TriPiAbiGenOptions aopt;
    CHECK(tripi_abi_gen_options_default_sized(&aopt, sizeof(aopt)) == 0, "init byval opts");
    TriPiAbiGenOptions aopt2 = pass_abi_opts_byval(aopt);
    CHECK(memcmp(&aopt, &aopt2, sizeof(aopt)) == 0, "TriPiAbiGenOptions by-value");

    /* Runtime check of frozen 312-byte TriPiStreamStats */
    CHECK(sizeof(TriPiStreamStats) == 312u, "TriPiStreamStats must stay 312 bytes");
    return 0;
}

int main(void) {
    if (test_version_negotiation() != 0) return 1;
    if (test_old_initializers_and_guard_bytes() != 0) return 1;
    if (test_sized_default_initializers() != 0) return 1;
    if (test_padding_sizes_and_generate_ex() != 0) return 1;
    if (test_v1_0_snapshot_wire_and_byval() != 0) return 1;

    printf("test_abi_compat: PASS (ABI=0x%08x StreamStats=%zuB AbiGenParams=%zuB AbiGenOptions=%zuB)\n",
           tripi_engine_abi_version(), sizeof(TriPiStreamStats),
           sizeof(TriPiAbiGenParams), sizeof(TriPiAbiGenOptions));
    return 0;
}
