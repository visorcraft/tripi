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

int main(void) {
    test_static_policy_table();
    test_candidates_and_bounded_probe();
    test_versioned_placement_cache();
    test_runtime_select_autotune();
    printf("test_placement_unit: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
