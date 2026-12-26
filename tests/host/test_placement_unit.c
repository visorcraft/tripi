/*
 * test_placement_unit.c - Host unit tests for W2 placement autotune, static policy table,
 * bounded probe with CPU fallback, and separate versioned placement cache.
 */
#define _GNU_SOURCE

#include "tripi_placement.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_fail++; \
    } \
} while (0)

typedef struct {
    double cpu_ms;
    double gpu_only_ms;
    double npu_only_ms;
    double both_ms;
    int    calls;
} MockProbeCtx;

static int mock_probe_fn(
    TriPiExecPhase phase,
    const TriPiPlacementCandidate *cand,
    double *out_ms,
    void *ctx
) {
    (void)phase;
    MockProbeCtx *m = (MockProbeCtx *)ctx;
    m->calls++;
    if (!cand->use_npu && cand->gpu_head_frac <= 0.01f) *out_ms = m->cpu_ms;
    else if (!cand->use_npu && cand->gpu_head_frac > 0.01f) *out_ms = m->gpu_only_ms;
    else if (cand->use_npu && cand->gpu_head_frac <= 0.01f) *out_ms = m->npu_only_ms;
    else *out_ms = m->both_ms;
    return 0;
}

static void test_static_policy_table(void) {
    TriPiPlacementCandidate c;
    bool hit = tripi_placement_static_lookup("zaya1", TRIPI_WFMT_Q4, 32, true, true, TRIPI_PHASE_PREFILL, &c);
    CHECK(hit && !c.use_npu && c.gpu_head_frac == 0.0f && c.n_threads == 8,
          "zaya1 prefill must default to CPU 8t");

    hit = tripi_placement_static_lookup("qwen4exp", TRIPI_WFMT_Q4, 48, true, false, TRIPI_PHASE_PREFILL, &c);
    CHECK(hit && !c.use_npu && c.n_threads == 8, "qwen4exp prefill must default to CPU 8t");

    hit = tripi_placement_static_lookup("nanbeige", TRIPI_WFMT_Q4, 32, true, true, TRIPI_PHASE_PREFILL, &c);
    CHECK(hit && c.use_npu && c.n_threads == 7, "nanbeige prefill uses NPU 7t");

    hit = tripi_placement_static_lookup("nanbeige", TRIPI_WFMT_Q4, 32, true, true, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && !c.use_npu && c.gpu_head_frac == 0.0f && c.n_threads == 8,
          "nanbeige decode falls back to CPU 8t");

    hit = tripi_placement_static_lookup("qwen35", TRIPI_WFMT_SUB4, 64, true, false, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && !c.use_npu && c.n_threads == 8, "qwen35 sub4 decode uses CPU 8t");

    hit = tripi_placement_static_lookup("quokka", TRIPI_WFMT_Q4, 80, true, true, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && c.use_npu && fabsf(c.gpu_head_frac - 0.35f) < 0.01f && c.n_threads == 7,
          "quokka nl>=80 stays on NPU+GPU at M=1");

    /* Muse/SuperMuse Glimmer 1.5 (52L): decode must stay on NPU+GPU 7t to avoid +6 GiB CPU weight faults */
    hit = tripi_placement_static_lookup("muse-glimmer", TRIPI_WFMT_Q4, 52, true, true, TRIPI_PHASE_PREFILL, &c);
    CHECK(hit && c.use_npu && fabsf(c.gpu_head_frac - 0.25f) < 0.01f && c.n_threads == 7,
          "muse-glimmer prefill uses NPU+GPU 0.25 7t");
    hit = tripi_placement_static_lookup("muse-glimmer", TRIPI_WFMT_Q4, 52, true, true, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && c.use_npu && fabsf(c.gpu_head_frac - 0.25f) < 0.01f && c.n_threads == 7,
          "muse-glimmer decode stays on NPU+GPU 0.25 7t");
    hit = tripi_placement_static_lookup("muse-glimmer", TRIPI_WFMT_Q4, 52, true, true, TRIPI_PHASE_VERIFY, &c);
    CHECK(hit && c.use_npu && fabsf(c.gpu_head_frac - 0.25f) < 0.01f && c.n_threads == 7,
          "muse-glimmer verify uses NPU+GPU 0.25 7t");
    hit = tripi_placement_static_lookup("muse-glimmer", TRIPI_WFMT_Q4, 52, true, false, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && c.use_npu && c.gpu_head_frac == 0.0f && c.n_threads == 7,
          "muse-glimmer dense27b decode lookup (has_gpu_head=false) keeps use_npu=true 7t");
    hit = tripi_placement_static_lookup("muse-glimmer", TRIPI_WFMT_Q4, 52, false, false, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && !c.use_npu && c.gpu_head_frac == 0.0f && c.n_threads == 8,
          "muse-glimmer without NPU/GPU capabilities falls back to CPU 8t");

    /* Finding #1b: Gemma-4 E2B (35L) and Nemotron-3.5-Bolt-E4B (42L) keep NPU enabled under AUTO */
    hit = tripi_placement_static_lookup("gemma4", TRIPI_WFMT_Q4, 35, true, true, TRIPI_PHASE_PREFILL, &c);
    CHECK(hit && c.use_npu, "gemma4 E2B (35L) prefill must keep NPU ON");
    hit = tripi_placement_static_lookup("gemma4", TRIPI_WFMT_Q4, 35, true, true, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && c.use_npu, "gemma4 E2B (35L) decode must keep NPU ON");
    hit = tripi_placement_static_lookup("gemma4", TRIPI_WFMT_Q8, 42, true, true, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && c.use_npu, "gemma4 Bolt-E4B (42L) decode must keep NPU ON");
    hit = tripi_placement_static_lookup("gemma3n", TRIPI_WFMT_Q4, 35, true, true, TRIPI_PHASE_PREFILL, &c);
    CHECK(hit && c.use_npu, "gemma3n (35L) prefill must keep NPU ON");

    /* Finding #3: qwen35 Q8_0 (36L) keeps NPU ON for prefill, CPU for <80L decode, NPU for >=80L decode */
    hit = tripi_placement_static_lookup("qwen35", TRIPI_WFMT_Q8, 36, true, true, TRIPI_PHASE_PREFILL, &c);
    CHECK(hit && c.use_npu, "qwen35 Q8_0 (36L) prefill must keep NPU ON");
    hit = tripi_placement_static_lookup("qwen35", TRIPI_WFMT_Q8, 36, true, true, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && !c.use_npu && c.n_threads == 8, "qwen35 Q8_0 (36L) decode uses CPU 8t");
    hit = tripi_placement_static_lookup("qwen35", TRIPI_WFMT_Q8, 80, true, true, TRIPI_PHASE_DECODE, &c);
    CHECK(hit && c.use_npu, "qwen35 Q8_0 (80L) decode uses NPU");

    /* Explicit qwen3moe CPU+GPU and quokka <80L NPU prefill */
    hit = tripi_placement_static_lookup("qwen3moe", TRIPI_WFMT_Q4, 48, true, true, TRIPI_PHASE_PREFILL, &c);
    CHECK(hit && !c.use_npu && fabsf(c.gpu_head_frac - 0.25f) < 0.01f, "qwen3moe prefill is CPU+GPU");
    hit = tripi_placement_static_lookup("quokka", TRIPI_WFMT_Q4, 48, true, true, TRIPI_PHASE_PREFILL, &c);
    CHECK(hit && c.use_npu, "quokka <80L prefill keeps NPU ON");

    hit = tripi_placement_static_lookup("unknown_arch_xyz", TRIPI_WFMT_Q4, 32, true, true, TRIPI_PHASE_DECODE, &c);
    CHECK(!hit && !c.use_npu && c.n_threads == 8, "unknown arch defaults conservatively to CPU 8t");
}

static void test_candidates_and_bounded_probe(void) {
    TriPiBwProfile bw;
    memset(&bw, 0, sizeof(bw));
    TriPiPlacementCandidate cands[TRIPI_PLACEMENT_MAX_CANDS];
    int nc = tripi_placement_build_candidates(
        "qwen35", TRIPI_WFMT_Q4, 64, true, true, &bw,
        15e9, 15e9, 0.45, 0.25f, TRIPI_PHASE_DECODE, cands, TRIPI_PLACEMENT_MAX_CANDS);
    CHECK(nc >= 3, "should build CPU + static + 3-way candidates (got %d)", nc);
    CHECK(!cands[0].use_npu && cands[0].gpu_head_frac == 0.0f && cands[0].n_threads == 8,
          "candidate 0 must always be plain-CPU 8t baseline");

    /* Case 1: Accelerated candidate wins by >2% -> selected */
    MockProbeCtx m1 = { .cpu_ms = 100.0, .gpu_only_ms = 92.0, .npu_only_ms = 99.5, .both_ms = 85.0, .calls = 0 };
    TriPiPlacementCandidate win;
    double cpu_ms = 0, win_ms = 0;
    bool probed = false, fell_back = false;
    int rc = tripi_placement_probe_phase(
        TRIPI_PHASE_DECODE, cands, nc, 100.0, 2500.0, 2.0,
        mock_probe_fn, &m1, &win, &cpu_ms, &win_ms, &probed, &fell_back);
    CHECK(rc == 0 && probed && !fell_back, "clear winner should be selected");
    CHECK(win.use_npu && win.gpu_head_frac > 0.1f && fabs(win_ms - 85.0) < 0.01,
          "both (85ms) should beat CPU (100ms)");

    /* Case 2: Accelerated candidate within 2% noise band -> automatic CPU fallback */
    MockProbeCtx m2 = { .cpu_ms = 100.0, .gpu_only_ms = 99.0, .npu_only_ms = 101.0, .both_ms = 98.5, .calls = 0 };
    rc = tripi_placement_probe_phase(
        TRIPI_PHASE_DECODE, cands, nc, 100.0, 2500.0, 2.0,
        mock_probe_fn, &m2, &win, &cpu_ms, &win_ms, &probed, &fell_back);
    CHECK(rc == 0 && probed && fell_back, "within-2%% gain must fall back to CPU");
    CHECK(!win.use_npu && win.gpu_head_frac == 0.0f && win.n_threads == 8,
          "fallback winner must be plain CPU 8t");

    /* Case 3: Slow 27B model exceeds budget -> skips device probe */
    MockProbeCtx m3 = { .cpu_ms = 2000.0, .gpu_only_ms = 1800.0, .npu_only_ms = 1900.0, .both_ms = 1700.0, .calls = 0 };
    rc = tripi_placement_probe_phase(
        TRIPI_PHASE_DECODE, cands, nc, 2000.0, 2500.0, 2.0,
        mock_probe_fn, &m3, &win, &cpu_ms, &win_ms, &probed, &fell_back);
    CHECK(rc == 0 && !probed && m3.calls == 0,
          "slow model exceeding budget must skip device probe (calls=%d)", m3.calls);
}

static void test_versioned_placement_cache(void) {
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/tripi_test_place_%d", (int)getpid());

    TriPiPlacementFingerprint fp1, fp2;
    tripi_placement_build_fingerprint("model_sha256_aaaa", "pack_sha256_bbbb", "1.8.0-w2", "aipu-5.11-panvk", &fp1);
    tripi_placement_build_fingerprint("model_sha256_aaaa", "pack_sha256_cccc", "1.8.0-w2", "aipu-5.11-panvk", &fp2);
    CHECK(tripi_placement_fingerprint_hash(&fp1) != tripi_placement_fingerprint_hash(&fp2),
          "pack_fp change must alter composite hash");

    TriPiPlacementDecision saved;
    memset(&saved, 0, sizeof(saved));
    saved.prefill   = (TriPiPlacementCandidate){ true,  0.25f, 7 };
    saved.decode_m1 = (TriPiPlacementCandidate){ false, 0.00f, 8 };
    saved.verify    = (TriPiPlacementCandidate){ true,  0.25f, 7 };
    saved.prefill_cpu_ms = 120.0;
    saved.prefill_win_ms = 80.0;
    saved.decode_cpu_ms  = 40.0;
    saved.decode_win_ms  = 40.0;
    saved.fell_back_to_cpu_decode = true;
    CHECK(tripi_placement_cache_save(dir, &fp1, &saved) != 0,
          "unprobed decision (probed_phase_mask=0) must be refused by cache save");
    saved.probed = true;
    saved.prefill_probed = true;
    saved.decode_probed = true;
    saved.probed_phase_mask = TRIPI_PLACE_PHASE_PREFILL_BIT | TRIPI_PLACE_PHASE_DECODE_BIT;

    CHECK(tripi_placement_cache_save(dir, &fp1, &saved) == 0, "cache save must succeed");

    TriPiPlacementDecision loaded;
    CHECK(tripi_placement_cache_load(dir, &fp1, &loaded) == 0, "warm cache load must hit");
    CHECK(loaded.from_cache && !loaded.probed && strcmp(loaded.source, "cache") == 0,
          "warm cache hit must mark from_cache=true and probed=false");
    CHECK(loaded.prefill.use_npu && !loaded.decode_m1.use_npu && loaded.decode_m1.n_threads == 8 &&
          loaded.fell_back_to_cpu_decode, "cached decision fields must round-trip exactly");

    CHECK(tripi_placement_cache_load(dir, &fp2, &loaded) != 0, "different pack_fp must miss cache");

    /* Corrupt one byte in the cache file -> CRC must reject */
    char fpath[512];
    snprintf(fpath, sizeof(fpath), "%s/v%u_%016llx.tplace",
             dir, TRIPI_PLACEMENT_CACHE_VERSION, (unsigned long long)tripi_placement_fingerprint_hash(&fp1));
    FILE *f = fopen(fpath, "r+b");
    CHECK(f != NULL, "cache file must exist at expected path");
    if (f) {
        fseek(f, 36, SEEK_SET);
        int ch = fgetc(f);
        fseek(f, 36, SEEK_SET);
        fputc(ch ^ 0x5A, f);
        fclose(f);
    }
    CHECK(tripi_placement_cache_load(dir, &fp1, &loaded) != 0, "corrupted cache entry must be rejected by CRC");

    unlink(fpath);
    rmdir(dir);
}

static void test_runtime_select_autotune(void) {
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/tripi_test_place_auto_%d", (int)getpid());
    setenv("TRIPI_PLACEMENT_CACHE_DIR", dir, 1);
    unsetenv("TRIPI_PLACEMENT_AUTOTUNE");
    CHECK(!tripi_placement_autotune_requested(), "autotune defaults off");
    setenv("TRIPI_PLACEMENT_AUTOTUNE", "1", 1);
    CHECK(tripi_placement_autotune_requested(), "TRIPI_PLACEMENT_AUTOTUNE=1 must enable autotune");
    setenv("TRIPI_PLACEMENT_AUTOTUNE", "0", 1);
    CHECK(!tripi_placement_autotune_requested(), "TRIPI_PLACEMENT_AUTOTUNE=0 must disable autotune");

    TriPiPlacementFingerprint fp;
    tripi_placement_build_fingerprint("model_sha256_auto", "pack_sha256_auto", "1.9.0-w2", "aipu-panvk", &fp);

    TriPiBwProfile bw;
    memset(&bw, 0, sizeof(bw));
    TriPiPlacementDecision dec;
    int rc = tripi_placement_select(
        "qwen35", TRIPI_WFMT_Q4, 64, true, true, &bw,
        15e9, 15e9, 0.45, 0.25f, &fp, dir, 0, 100.0, 2500.0, NULL, NULL, &dec);
    CHECK(rc == 0 && !dec.probed && strcmp(dec.source, "static") == 0,
          "select without autotune must stay on static lookup (src=%s)", dec.source);

    MockProbeCtx m = { .cpu_ms = 100.0, .gpu_only_ms = 92.0, .npu_only_ms = 90.0, .both_ms = 80.0, .calls = 0 };
    rc = tripi_placement_select(
        "qwen35", TRIPI_WFMT_Q4, 64, true, true, &bw,
        15e9, 15e9, 0.45, 0.25f, &fp, dir, 1, 100.0, 2500.0, mock_probe_fn, &m, &dec);
    CHECK(rc == 0 && dec.probed && strcmp(dec.source, "probe") == 0,
          "autotune select must record source=probe (src=%s probed=%d)", dec.source, dec.probed);
    CHECK(m.calls > 0, "runtime probe callback must run");

    TriPiPlacementDecision cached;
    CHECK(tripi_placement_cache_load(dir, &fp, &cached) == 0, "autotune winner must be saved to cache");
    CHECK(cached.from_cache && strcmp(cached.source, "cache") == 0,
          "warm reload must distinguish cache from probe/static");

    rc = tripi_placement_select(
        "qwen35", TRIPI_WFMT_Q4, 64, true, true, &bw,
        15e9, 15e9, 0.45, 0.25f, &fp, dir, 1, 100.0, 2500.0, mock_probe_fn, &m, &dec);
    CHECK(rc == 0 && dec.from_cache && strcmp(dec.source, "cache") == 0,
          "second select must hit cache and skip a new probe");

    char fpath[512];
    snprintf(fpath, sizeof(fpath), "%s/v%u_%016llx.tplace",
             dir, TRIPI_PLACEMENT_CACHE_VERSION, (unsigned long long)tripi_placement_fingerprint_hash(&fp));
    unlink(fpath);
    rmdir(dir);
    unsetenv("TRIPI_PLACEMENT_CACHE_DIR");
    unsetenv("TRIPI_PLACEMENT_AUTOTUNE");
}

static int skip_all_alts_probe_fn(
    TriPiExecPhase phase,
    const TriPiPlacementCandidate *cand,
    double *out_ms,
    void *ctx
) {
    (void)phase;
    (void)ctx;
    if (!cand->use_npu && cand->gpu_head_frac < 0.01f && cand->n_threads == 8) {
        *out_ms = 50.0;
        return TRIPI_PROBE_OK;
    }
    return TRIPI_PROBE_SKIP;
}

static int decode_only_probe_fn(
    TriPiExecPhase phase,
    const TriPiPlacementCandidate *cand,
    double *out_ms,
    void *ctx
) {
    (void)ctx;
    if (phase == TRIPI_PHASE_PREFILL) return TRIPI_PROBE_SKIP;
    if (!cand->use_npu && cand->gpu_head_frac < 0.01f && cand->n_threads == 8) {
        *out_ms = 50.0;
        return TRIPI_PROBE_OK;
    }
    if (!cand->use_npu && cand->gpu_head_frac < 0.01f && cand->n_threads == 7) {
        *out_ms = 40.0;
        return TRIPI_PROBE_OK;
    }
    return TRIPI_PROBE_SKIP;
}

static void test_w2_mode_and_edge_semantics(void) {
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/tripi_test_place_edge_%d", (int)getpid());

    TriPiPlacementFingerprint fp;
    tripi_placement_build_fingerprint("model_edge", "pack_edge", "1.9.0-v2", "aipu-panvk", &fp);
    TriPiBwProfile bw;
    memset(&bw, 0, sizeof(bw));

    /* 1. Unknown arch preserves *_static_known == false */
    TriPiPlacementDecision dec;
    CHECK(tripi_placement_select("unlisted_arch_xyz", TRIPI_WFMT_Q4, 32, true, true, &bw,
                                 0.0, 0.0, 0.0, 0.25f, NULL, dir, 0, 0.0, 2500.0, NULL, NULL, &dec) == 0,
          "unknown arch static select succeeds");
    CHECK(!dec.prefill_static_known && !dec.decode_static_known,
          "unknown arch must report static_known=false so AUTO stays open");

    /* 2. Verify phase stays distinct from decode for qwen35moe */
    CHECK(tripi_placement_select("qwen35moe", TRIPI_WFMT_Q4, 40, true, true, &bw,
                                 0.0, 0.0, 0.0, 0.25f, NULL, dir, 0, 0.0, 2500.0, NULL, NULL, &dec) == 0,
          "qwen35moe static select succeeds");
    CHECK(dec.prefill.use_npu && dec.verify.use_npu && !dec.decode_m1.use_npu,
          "qwen35moe verify must preserve NPU while decode_m1 uses CPU");

    /* 2b. Nemotron-H MoE static policy selects CPU + 0.25 GPU head */
    CHECK(tripi_placement_select("nemotron_h_moe", TRIPI_WFMT_Q4, 52, false, true, &bw,
                                 0.0, 0.0, 0.0, 0.25f, NULL, dir, 0, 0.0, 2500.0, NULL, NULL, &dec) == 0,
          "nemotron_h_moe static select succeeds");
    CHECK(dec.decode_static_known && !dec.decode_m1.use_npu && fabsf(dec.decode_m1.gpu_head_frac - 0.25f) < 0.01f,
          "nemotron_h_moe must select Mali 0.25 GPU head on AUTO");

    /* 2c. Muse/SuperMuse Glimmer 1.5 static policy keeps NPU+GPU 0.25 7t on decode */
    CHECK(tripi_placement_select("muse-glimmer", TRIPI_WFMT_Q4, 52, true, true, &bw,
                                 0.0, 0.0, 0.0, 0.25f, NULL, dir, 0, 0.0, 2500.0, NULL, NULL, &dec) == 0,
          "muse-glimmer static select succeeds");
    CHECK(dec.decode_static_known && dec.decode_m1.use_npu &&
          fabsf(dec.decode_m1.gpu_head_frac - 0.25f) < 0.01f && dec.decode_m1.n_threads == 7,
          "muse-glimmer decode must stay on NPU+GPU 0.25 7t on AUTO");

    /* 3. Baseline succeeds while all alternatives skip -> NOT probed, NOT persisted */
    CHECK(tripi_placement_select("qwen35", TRIPI_WFMT_Q4, 64, true, true, &bw,
                                 15e9, 15e9, 0.45, 0.25f, &fp, dir, 1, 50.0, 2500.0,
                                 skip_all_alts_probe_fn, NULL, &dec) == 0,
          "all-alts-skipped select succeeds");
    CHECK(!dec.probed && strcmp(dec.source, "static") == 0,
          "baseline-only run must not claim probed (src=%s probed=%d)", dec.source, dec.probed);
    TriPiPlacementDecision loaded;
    CHECK(tripi_placement_cache_load(dir, &fp, &loaded) != 0,
          "baseline-only run must not persist a cache entry");

    /* 4. Partial 1-phase probe (decode only) persists mask and fills unprobed phases statically on reload */
    CHECK(tripi_placement_select("qwen35moe", TRIPI_WFMT_Q4, 40, true, true, &bw,
                                 15e9, 15e9, 0.45, 0.25f, &fp, dir, 1, 50.0, 2500.0,
                                 decode_only_probe_fn, NULL, &dec) == 0,
          "decode-only partial probe succeeds");
    CHECK(dec.probed && !dec.prefill_probed && dec.decode_probed && dec.decode_m1.n_threads == 7,
          "decode-only partial probe must select 7t for decode without claiming prefill probed");
    CHECK(dec.verify.use_npu, "partial decode probe must not clobber verify phase");

    /* STATIC mode (fp == NULL) must ignore the existing cache */
    TriPiPlacementDecision stat_dec;
    CHECK(tripi_placement_select("qwen35moe", TRIPI_WFMT_Q4, 40, true, true, &bw,
                                 15e9, 15e9, 0.45, 0.25f, NULL, dir, 0, 0.0, 2500.0,
                                 NULL, NULL, &stat_dec) == 0,
          "STATIC select with fp=NULL succeeds");
    CHECK(!stat_dec.from_cache && strcmp(stat_dec.source, "static") == 0,
          "STATIC mode must ignore cache");

    /* AUTO reload hits cache and keeps verify distinct */
    TriPiPlacementDecision auto_dec;
    CHECK(tripi_placement_select("qwen35moe", TRIPI_WFMT_Q4, 40, true, true, &bw,
                                 15e9, 15e9, 0.45, 0.25f, &fp, dir, 0, 0.0, 2500.0,
                                 NULL, NULL, &auto_dec) == 0,
          "AUTO reload from partial cache succeeds");
    CHECK(auto_dec.from_cache && auto_dec.decode_m1.n_threads == 7 && auto_dec.verify.use_npu,
          "AUTO reload must restore probed decode winner and static verify phase");

    /* 5. Partial cache hit (decode only) + autotune=1 must probe missing prefill phase and merge mask */
    MockProbeCtx mctx = { .cpu_ms = 100.0, .gpu_only_ms = 80.0, .npu_only_ms = 60.0, .both_ms = 55.0, .calls = 0 };
    TriPiPlacementDecision merge_dec;
    CHECK(tripi_placement_select("qwen35moe", TRIPI_WFMT_Q4, 40, true, true, &bw,
                                 15e9, 15e9, 0.45, 0.25f, &fp, dir, 1, 50.0, 2500.0,
                                 mock_probe_fn, &mctx, &merge_dec) == 0,
          "partial cache + autotune=1 succeeds");
    CHECK(merge_dec.probed && merge_dec.prefill_probed &&
          (merge_dec.probed_phase_mask & TRIPI_PLACE_PHASE_PREFILL_BIT) != 0 &&
          (merge_dec.probed_phase_mask & TRIPI_PLACE_PHASE_DECODE_BIT) != 0,
          "partial cache + autotune=1 must probe missing prefill phase and preserve decode bit");

    /* 6. Capability validation: cached NPU winner must be ignored when has_npu_pack=false */
    TriPiPlacementDecision cap_dec;
    CHECK(tripi_placement_select("qwen35moe", TRIPI_WFMT_Q4, 40, false, false, &bw,
                                 15e9, 15e9, 0.45, 0.0f, &fp, dir, 0, 0.0, 2500.0,
                                 NULL, NULL, &cap_dec) == 0,
          "capability-mismatch select succeeds");
    CHECK(!cap_dec.prefill.use_npu && cap_dec.prefill.gpu_head_frac == 0.0f,
          "cached NPU/GPU winner must not be applied when hardware capability is absent");

    /* 7. Reject unknown phase-mask bits in cache_save/cache_load */
    TriPiPlacementDecision bad_dec = merge_dec;
    bad_dec.probed_phase_mask = 0x80u;
    bad_dec.probed = false;
    bad_dec.prefill_probed = false;
    bad_dec.decode_probed = false;
    CHECK(tripi_placement_cache_save(dir, &fp, &bad_dec) != 0,
          "cache_save must reject unknown-only phase mask bits");

    char fpath[512];
    snprintf(fpath, sizeof(fpath), "%s/v%u_%016llx.tplace",
             dir, TRIPI_PLACEMENT_CACHE_VERSION, (unsigned long long)tripi_placement_fingerprint_hash(&fp));
    unlink(fpath);
    rmdir(dir);
}

int main(void) {
    test_static_policy_table();
    test_candidates_and_bounded_probe();
    test_versioned_placement_cache();
    test_runtime_select_autotune();
    test_w2_mode_and_edge_semantics();
    printf("test_placement_unit: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
