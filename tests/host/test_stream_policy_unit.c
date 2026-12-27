#define _GNU_SOURCE
#include "tripi_stream.h"
#include "tripi_stream_policy.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

_Static_assert(sizeof(TriPiStreamStats) == 312u, "TriPiStreamStats ABI size must remain 312 bytes");

static int g_tests_run = 0;
static int g_tests_failed = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __func__, __LINE__, ##__VA_ARGS__); \
        g_tests_failed++; \
        return; \
    } \
} while (0)

#define RUN_TEST(fn) do { \
    int before = g_tests_failed; \
    g_tests_run++; \
    fn(); \
    if (g_tests_failed == before) { \
        printf("  PASS %s\n", #fn); \
    } \
} while (0)

/* ----------------------------------------------------------------------------
 * 1. Observer / predictor transition tracking & exact precision/recall
 * ---------------------------------------------------------------------------- */
static void test_observer_transition_and_precision_recall(void) {
    TriPiStreamPolicyConfig cfg;
    tripi_stream_policy_config_default(&cfg, TRIPI_STREAM_MODEL_MOE, 8, 32, 4, 2u * 1024u * 1024u);
    cfg.enable_cost_gate = 0; // pure observer/predictor test
    cfg.max_lookahead_layers = 1;

    TriPiStreamPolicy *pol = tripi_stream_policy_create(&cfg);
    CHECK(pol != NULL, "policy create failed");

    // Train a deterministic chain: layer l uses experts {l*2, l*2+1, l*2+2, l*2+3}
    for (int step = 0; step < 10; step++) {
        for (int l = 0; l < 8; l++) {
            int32_t ids[4] = { l * 2, l * 2 + 1, l * 2 + 2, l * 2 + 3 };
            TriPiRouteEvent ev = { l, step, 4, 1, ids, NULL, 0 };
            tripi_stream_policy_observe_route(pol, &ev);
        }
    }

    tripi_stream_policy_reset_stats(pol);

    // Now run 4 decode tokens using online transition planner
    for (int step = 0; step < 4; step++) {
        for (int l = 0; l < 8; l++) {
            int32_t ids[4] = { l * 2, l * 2 + 1, l * 2 + 2, l * 2 + 3 };
            TriPiRouteEvent ev = { l, 10 + step, 4, 1, ids, NULL, 0 };
            tripi_stream_policy_observe_route(pol, &ev);

            if (l + 1 < 8) {
                TriPiPrefetchCandidate adm[16];
                int na = tripi_stream_policy_plan_lookahead(
                    pol, l, ids, 4, NULL, NULL, 0, adm, 16
                );
                CHECK(na == 4, "expected 4 predicted experts at layer %d, got %d", l + 1, na);
            }
        }
    }

    TriPiStreamPolicyStats st;
    tripi_stream_policy_get_stats(pol, &st);
    CHECK(st.route_events_observed == 32, "expected 32 route events, got %llu",
          (unsigned long long)st.route_events_observed);
    CHECK(st.pred_total == 4ULL * 7ULL * 4ULL, "expected 112 preds, got %llu",
          (unsigned long long)st.pred_total);
    CHECK(st.pred_hits == st.pred_total, "expected 100%% hits on deterministic chain, got %llu/%llu",
          (unsigned long long)st.pred_hits, (unsigned long long)st.pred_total);
    CHECK(st.actual_total == 4ULL * 7ULL * 4ULL, "expected 112 actuals, got %llu",
          (unsigned long long)st.actual_total);
    CHECK(fabs(st.prefetch_precision - 1.0) < 1e-6, "precision=%.4f", st.prefetch_precision);
    CHECK(fabs(st.prefetch_recall - 1.0) < 1e-6, "recall=%.4f", st.prefetch_recall);

    tripi_stream_policy_destroy(pol);
}

/* ----------------------------------------------------------------------------
 * 2. Read-amplification budget enforcement (prevents Qwen3.5 2.4x blowup)
 * ---------------------------------------------------------------------------- */
static void test_read_amp_budget_gating(void) {
    TriPiStreamPolicyConfig cfg;
    tripi_stream_policy_config_default(&cfg, TRIPI_STREAM_MODEL_MOE, 16, 64, 4, 1024u * 1024u);
    cfg.max_read_amp_ratio = 0.25;
    cfg.bootstrap_demand_bytes = 0; // strict from step 1
    cfg.target_qd = 16;

    TriPiStreamPolicy *pol = tripi_stream_policy_create(&cfg);
    CHECK(pol != NULL, "policy create failed");

    // Simulate I/O-stall regime (70% hit rate, 55% I/O stall)
    TriPiStreamStats ss;
    memset(&ss, 0, sizeof(ss));
    ss.cache_hits = 700;
    ss.cache_misses = 300;
    ss.io_stall_ns = 300ULL * 300000ULL; // 300 us/miss
    ss.qd_sum = 600;
    ss.qd_samples = 300;
    tripi_stream_policy_sync_stats(pol, &ss, 0.55);

    // 300 misses * 1 MiB = 300 MiB demand -> 25% read-amp budget = 75 MiB = 75 experts max
    int total_admitted = 0;
    for (int iter = 0; iter < 40; iter++) {
        int32_t l = iter % 15;
        TriPiPrefetchCandidate cands[4];
        for (int k = 0; k < 4; k++) {
            cands[k].target_layer = l + 1;
            cands[k].expert_id = (iter * 4 + k) % 64;
            cands[k].lookahead_dist = 1;
            cands[k].est_prob = 0.90f;
        }
        TriPiPrefetchCandidate adm[4];
        total_admitted += tripi_stream_policy_admit(pol, cands, 4, adm, 4);
        // Clear pending at l+1 so deduplication doesn't mask budget enforcement
        int32_t dummy[4] = { 0, 1, 2, 3 };
        TriPiRouteEvent ev = { l + 1, iter, 4, 0, dummy, NULL, 0 };
        tripi_stream_policy_observe_route(pol, &ev);
    }

    TriPiStreamPolicyStats st;
    tripi_stream_policy_get_stats(pol, &st);
    CHECK(total_admitted == 75, "expected exact budget cap of 75 admitted experts, got %d", total_admitted);
    CHECK(st.reject_read_amp_budget > 0, "expected read_amp_budget rejections > 0");
    CHECK(st.admitted_prefetch_bytes <= 75ULL * 1024ULL * 1024ULL,
          "admitted bytes %llu exceeded 75 MiB budget", (unsigned long long)st.admitted_prefetch_bytes);

    tripi_stream_policy_destroy(pol);
}

/* ----------------------------------------------------------------------------
 * 3. Foreground-wait budget & eviction cost gating
 * ---------------------------------------------------------------------------- */
static void test_fg_wait_and_eviction_cost_gating(void) {
    TriPiStreamPolicyConfig cfg;
    tripi_stream_policy_config_default(&cfg, TRIPI_STREAM_MODEL_GPTOSS, 16, 64, 4, 13u * 1024u * 1024u);
    cfg.max_fg_wait_frac = 0.35;
    cfg.max_read_amp_ratio = 1.0; /* isolate fg_wait and eviction cost-benefit from read-amp cap */
    cfg.max_lookahead_layers = 4;

    TriPiStreamPolicy *pol = tripi_stream_policy_create(&cfg);
    CHECK(pol != NULL, "policy create failed");

    // (a) Residual wait is 50% of io_stall (> 35% budget) -> must reject and throttle lookahead
    TriPiStreamStats ss;
    memset(&ss, 0, sizeof(ss));
    ss.cache_hits = 730;
    ss.cache_misses = 270;
    ss.io_stall_ns = 1000000000ULL;
    ss.prefetch_residual_wait_ns = 500000000ULL; // 50% > 35%
    ss.prefetch_issued = 200;
    ss.prefetch_ready_hits = 50;
    ss.prefetch_inflight_hits = 100;
    tripi_stream_policy_sync_stats(pol, &ss, 0.70);

    TriPiPrefetchCandidate cand = { 1, 5, 1, 0.90f };
    TriPiPrefetchCandidate adm[1];
    int na = tripi_stream_policy_admit(pol, &cand, 1, adm, 1);
    CHECK(na == 0, "expected rejection when residual wait exceeds fg_wait budget");

    TriPiStreamPolicyStats st;
    tripi_stream_policy_get_stats(pol, &st);
    CHECK(st.reject_fg_wait_budget == 1, "expected reject_fg_wait_budget == 1, got %llu",
          (unsigned long long)st.reject_fg_wait_budget);
    CHECK(st.active_lookahead_depth < cfg.max_lookahead_layers,
          "expected lookahead depth to throttle from %d, got %d",
          cfg.max_lookahead_layers, st.active_lookahead_depth);

    // (b) Healthy residual wait, but high eviction pressure + low candidate prob -> cost-benefit reject
    ss.prefetch_residual_wait_ns = 50000000ULL; // 5% (within budget)
    ss.prefetch_wasted = 150;
    ss.quarantine_drops = 50;
    tripi_stream_policy_sync_stats(pol, &ss, 0.65);

    TriPiPrefetchCandidate low_c = { 2, 7, 1, 0.25f };
    na = tripi_stream_policy_admit(pol, &low_c, 1, adm, 1);
    CHECK(na == 0, "expected cost-benefit rejection for low-prob candidate under eviction pressure");
    tripi_stream_policy_get_stats(pol, &st);
    CHECK(st.reject_cost_benefit == 1, "expected reject_cost_benefit == 1, got %llu",
          (unsigned long long)st.reject_cost_benefit);

    tripi_stream_policy_destroy(pol);
}

/* ----------------------------------------------------------------------------
 * 4. High-hit regime (Qwen3.8 Flash: 96.9% hit rate, 5.26% I/O stall)
 *    Must NOT over-prefetch or regress.
 * ---------------------------------------------------------------------------- */
static void test_high_hit_regime_qwen38_flash(void) {
    TriPiStreamPolicyConfig cfg;
    tripi_stream_policy_config_default(&cfg, TRIPI_STREAM_MODEL_MOE, 40, 128, 8, 2u * 1024u * 1024u);
    cfg.reprobe_interval = 64;

    TriPiStreamPolicy *pol = tripi_stream_policy_create(&cfg);
    CHECK(pol != NULL, "policy create failed");

    // Exact Qwen3.8 Flash numbers from bench/qwen38_flash_next_streaming_results.json
    TriPiStreamStats ss;
    memset(&ss, 0, sizeof(ss));
    ss.cache_hits = 9690;
    ss.cache_misses = 310;
    ss.io_stall_ns = 310ULL * 400000ULL;
    ss.qd_sum = 400;
    ss.qd_samples = 310;
    tripi_stream_policy_sync_stats(pol, &ss, 0.0526);

    int admitted_total = 0;
    for (int step = 0; step < 32; step++) {
        for (int l = 0; l < 39; l++) {
            TriPiPrefetchCandidate cands[4];
            for (int k = 0; k < 4; k++) {
                cands[k].target_layer = l + 1;
                cands[k].expert_id = (step + k) % 128;
                cands[k].lookahead_dist = 1;
                cands[k].est_prob = 0.85f;
            }
            TriPiPrefetchCandidate adm[4];
            admitted_total += tripi_stream_policy_admit(pol, cands, 4, adm, 4);
        }
    }

    TriPiStreamPolicyStats st;
    tripi_stream_policy_get_stats(pol, &st);
    CHECK(st.active_lookahead_depth == 0, "expected lookahead depth 0 in high-hit regime, got %d",
          st.active_lookahead_depth);
    CHECK(st.reject_high_hit > 4000, "expected >4000 high-hit rejections, got %llu",
          (unsigned long long)st.reject_high_hit);
    // Only occasional periodic re-probes (or 0 if net benefit <= 0 at 3.1% miss rate)
    CHECK(admitted_total <= 100, "high-hit regime over-prefetched: %d", admitted_total);
    CHECK(st.reprobes_issued <= 100, "too many reprobes: %llu", (unsigned long long)st.reprobes_issued);

    tripi_stream_policy_destroy(pol);
}

/* ----------------------------------------------------------------------------
 * 5. I/O-stall regime (GPT-OSS: 73.3% hit rate, 72.8% I/O stall, QD ~1.95)
 *    Admits multi-layer speculative prefetches (l+1, l+2, l+3) within budget.
 * ---------------------------------------------------------------------------- */
static void test_io_stall_regime_gptoss_multilayer(void) {
    const int NL = 36, NE = 128, TOPK = 4;
    const uint32_t EXP_B = 13u * 1024u * 1024u; // ~13 MiB MXFP4 expert

    TriPiStreamPolicyConfig cfg;
    tripi_stream_policy_config_default(&cfg, TRIPI_STREAM_MODEL_GPTOSS, NL, NE, TOPK, EXP_B);
    cfg.max_lookahead_layers = 3;
    cfg.max_read_amp_ratio = 0.35;
    cfg.target_qd = 8;

    TriPiStreamPolicy *pol = tripi_stream_policy_create(&cfg);
    CHECK(pol != NULL, "policy create failed");

    // Build a high-confidence offline transition table: expert e at layer l -> {e, e+1} at layer l+1
    TriPiStreamTransitionEntry *tt = (TriPiStreamTransitionEntry *)calloc(
        (size_t)(NL - 1) * (size_t)NE * 2u, sizeof(TriPiStreamTransitionEntry)
    );
    CHECK(tt != NULL, "alloc tt failed");
    for (int l = 0; l < NL - 1; l++) {
        for (int e = 0; e < NE; e++) {
            size_t idx = ((size_t)l * (size_t)NE + (size_t)e) * 2u;
            tt[idx + 0].expert_id = (uint16_t)((e + 1) % NE);
            tt[idx + 0].prob_q15  = (uint16_t)(0.92 * 32768.0);
            tt[idx + 1].expert_id = (uint16_t)((e + 2) % NE);
            tt[idx + 1].prob_q15  = (uint16_t)(0.88 * 32768.0);
        }
    }
    CHECK(tripi_stream_policy_set_transition_table(pol, tt, NL, NE, 2, 8192) == 0, "set_tt failed");
    free(tt);

    // Sync exact GPT-OSS plain_pf0 regime stats
    TriPiStreamStats ss;
    memset(&ss, 0, sizeof(ss));
    ss.cache_hits = 7334;
    ss.cache_misses = 2666;
    ss.io_stall_ns = 2666ULL * 3000000ULL; // ~3 ms/miss
    ss.qd_sum = 1950;
    ss.qd_samples = 1000;
    tripi_stream_policy_sync_stats(pol, &ss, 0.7277);

    int dist_counts[TRIPI_STREAM_POLICY_MAX_LOOKAHEAD + 1] = {0};
    for (int tok = 0; tok < 4; tok++) {
        for (int l = 0; l < NL; l++) {
            int base = (tok * 7 + l) % NE;
            int32_t ids[4] = { base, (base + 1) % NE, (base + 2) % NE, (base + 3) % NE };
            TriPiRouteEvent ev = { l, tok, 4, 1, ids, NULL, 0 };
            tripi_stream_policy_observe_route(pol, &ev);

            if (l + 1 < NL) {
                int32_t early_ids[4] = { (base + 1) % NE, (base + 2) % NE, (base + 3) % NE, (base + 4) % NE };
                float early_p[4] = { 0.90f, 0.88f, 0.85f, 0.82f };
                TriPiPrefetchCandidate adm[24];
                int na = tripi_stream_policy_plan_lookahead(
                    pol, l, ids, 4, early_ids, early_p, 4, adm, 24
                );
                for (int i = 0; i < na; i++) {
                    if (adm[i].lookahead_dist >= 1 && adm[i].lookahead_dist <= TRIPI_STREAM_POLICY_MAX_LOOKAHEAD) {
                        dist_counts[adm[i].lookahead_dist]++;
                    }
                }
            }
        }
    }

    TriPiStreamPolicyStats st;
    tripi_stream_policy_get_stats(pol, &st);
    CHECK(st.active_lookahead_depth == 3, "expected lookahead depth 3 in GPT-OSS regime, got %d",
          st.active_lookahead_depth);
    CHECK(dist_counts[1] > 0, "expected d=1 prefetches admitted");
    CHECK(dist_counts[2] > 0, "expected d=2 multi-layer prefetches admitted, got %d", dist_counts[2]);
    CHECK(dist_counts[3] > 0, "expected d=3 multi-layer prefetches admitted, got %d", dist_counts[3]);
    CHECK(st.prefetch_precision > 0.70, "expected high precision >0.70, got %.3f", st.prefetch_precision);
    CHECK(fabs(st.achieved_qd - 1.95) < 1e-6, "expected synced achieved_qd 1.95, got %.3f", st.achieved_qd);

    // Total admitted bytes must stay strictly within read-amp budget of demand
    double max_allowed_b = (double)(2666ULL * EXP_B + cfg.bootstrap_demand_bytes) * cfg.max_read_amp_ratio;
    CHECK((double)st.admitted_prefetch_bytes <= max_allowed_b + (double)EXP_B,
          "admitted bytes %llu exceeded budget %.0f",
          (unsigned long long)st.admitted_prefetch_bytes, max_allowed_b);

    tripi_stream_policy_destroy(pol);
}

/* ----------------------------------------------------------------------------
 * 6. Model-specific PLE cache sizing & prewarming admission
 * ---------------------------------------------------------------------------- */
static void test_ple_cache_admission(void) {
    // (a) Qwen4 resident mode: 256 MiB cache -> +0.52 GiB RSS for 0.3% warm prefill gain -> REJECT
    TriPiPlePolicyInput pin;
    TriPiPlePolicyDecision dec;
    memset(&pin, 0, sizeof(pin));
    pin.model_kind = TRIPI_STREAM_MODEL_QWEN4;
    pin.is_resident_mode = 1;
    pin.ple_table_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    pin.ple_row_bytes = 2048;
    pin.requested_cache_bytes = 256ULL * 1024ULL * 1024ULL;
    pin.available_ram_bytes = 18ULL * 1024ULL * 1024ULL * 1024ULL;
    pin.expected_ple_io_stall_frac = 0.003;
    pin.rss_overhead_factor = 2.0;
    pin.min_speedup_per_gib = 0.02;
    pin.force_enable = 0;

    tripi_stream_policy_recommend_ple(&pin, &dec);
    CHECK(dec.admit_cache == 0, "resident Qwen4 256 MiB PLE cache should be rejected");
    CHECK(dec.recommended_cache_bytes == 0, "expected 0 recommended bytes");
    CHECK(dec.admit_prewarm == 0, "expected no prewarm");
    CHECK(strcmp(dec.reason, "resident_low_roi") == 0, "unexpected reason: %s", dec.reason);

    // (b) Explicit force_enable overrides rejection
    pin.force_enable = 1;
    tripi_stream_policy_recommend_ple(&pin, &dec);
    CHECK(dec.admit_cache == 1, "force_enable should admit cache");
    CHECK(dec.recommended_cache_bytes == 256ULL * 1024ULL * 1024ULL, "expected 256 MiB");
    CHECK(strcmp(dec.reason, "forced") == 0, "unexpected reason: %s", dec.reason);

    // (c) Streaming mode with 15% PLE I/O stall -> ADMIT + PREWARM
    pin.force_enable = 0;
    pin.is_resident_mode = 0;
    pin.expected_ple_io_stall_frac = 0.15;
    tripi_stream_policy_recommend_ple(&pin, &dec);
    CHECK(dec.admit_cache == 1, "streaming high-PLE-stall should admit cache");
    CHECK(dec.recommended_cache_bytes == 256ULL * 1024ULL * 1024ULL, "expected 256 MiB");
    CHECK(dec.admit_prewarm == 1 && dec.prewarm_rows > 0, "expected prewarm enabled");
    CHECK(strcmp(dec.reason, "admitted") == 0, "unexpected reason: %s", dec.reason);
}

/* ----------------------------------------------------------------------------
 * 6b. Admitted PLE prewarm + per-chunk dedup/prefetch stays byte-identical
 * ---------------------------------------------------------------------------- */
static void test_ple_prewarm_and_chunk_prefetch(void) {
    const uint32_t row_bytes = 64;
    const uint64_t n_rows = 32;
    char tmpl[] = "/tmp/tripi_ple_prewarm_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    uint8_t *table = (uint8_t *)malloc((size_t)n_rows * row_bytes);
    CHECK(table != NULL, "table alloc failed");
    for (uint64_t r = 0; r < n_rows; r++) {
        memset(table + r * row_bytes, (int)(r + 3), row_bytes);
    }
    CHECK(pwrite(fd, table, (size_t)n_rows * row_bytes, 0) == (ssize_t)(n_rows * row_bytes), "pwrite failed");
    void *map = mmap(NULL, (size_t)n_rows * row_bytes, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED, "mmap failed");

    TriPiStreamConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ple_cache_bytes = 16u * (row_bytes + 8u);
    cfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    TriPiStreamStore *st = tripi_stream_create(&cfg);
    CHECK(st != NULL, "ple-only store create failed");
    CHECK(tripi_stream_ple_init(st, fd, 0, row_bytes, n_rows, 0) == 0, "ple init failed");
    CHECK(tripi_stream_ple_bind_mmap(st, map, 0) != 0, "bind mmap with non-null ptr and zero len must fail");
    CHECK(tripi_stream_ple_bind_mmap(st, (const uint8_t *)map + 17, n_rows * row_bytes - 17) == 0,
          "unaligned bind mmap must succeed cleanly");
    CHECK(tripi_stream_ple_apply_prewarm(st, 1, 8) == 0, "prewarm start on unaligned mmap failed");
    CHECK(tripi_stream_ple_bind_mmap(st, map, n_rows * row_bytes) == 0,
          "rebind mmap while prewarm running must stop/join safely");
    for (int iter = 0; iter < 4; iter++) {
        CHECK(tripi_stream_ple_apply_prewarm(st, 1, 16) == 0, "repeated prewarm start failed");
        CHECK(tripi_stream_ple_apply_prewarm(st, 0, 0) == 0, "repeated prewarm disable failed");
    }
    CHECK(tripi_stream_ple_apply_prewarm(st, 1, 8) == 0, "final prewarm start failed");

    uint32_t chunk[8] = { 3, 3, 7, 1, 7, 9, 1, 3 };
    CHECK(tripi_stream_ple_prefetch_chunk(st, chunk, 8) == 0, "chunk prefetch failed");

    uint8_t got[8 * 64];
    uint8_t ref[8 * 64];
    CHECK(tripi_stream_ple_fetch_raw(st, chunk, 8, got) == 0, "fetch after prewarm failed");
    for (int i = 0; i < 8; i++) {
        memcpy(ref + i * row_bytes, table + (size_t)chunk[i] * row_bytes, row_bytes);
    }
    CHECK(memcmp(got, ref, sizeof(got)) == 0, "prewarm/prefetch must preserve byte-identical PLE rows");

    CHECK(sizeof(TriPiStreamStats) == 312u, "TriPiStreamStats ABI must stay 312 bytes");

    tripi_stream_destroy(st);
    munmap(map, (size_t)n_rows * row_bytes);
    close(fd);
    unlink(tmpl);
    free(table);
}

/* ----------------------------------------------------------------------------
 * 7. End-to-end integration with real TriPiStreamStore (CRC32C + multi-layer)
 * ---------------------------------------------------------------------------- */
static void test_end_to_end_with_stream_store(void) {
    const int NL = 8, NE = 16, TOPK = 2;
    const uint32_t EXP_B = 4096u;
    const int total_exps = NL * NE;

    char tmpl[] = "/tmp/tripi_w10_store_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    // Write deterministic expert payloads with valid CRC32C
    uint8_t *buf = (uint8_t *)malloc(EXP_B);
    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)total_exps, sizeof(TriPiExpertDesc));
    CHECK(buf != NULL && descs != NULL, "alloc failed");

    for (int l = 0; l < NL; l++) {
        for (int e = 0; e < NE; e++) {
            int idx = l * NE + e;
            memset(buf, (uint8_t)((l * 17 + e * 31) & 0xFF), EXP_B);
            ssize_t wr = pwrite(fd, buf, EXP_B, (off_t)idx * (off_t)EXP_B);
            CHECK(wr == (ssize_t)EXP_B, "pwrite failed");

            descs[idx].fd_gate = fd;
            descs[idx].fd_up = -1;
            descs[idx].fd_down = -1;
            descs[idx].off_bundle = (uint64_t)idx * EXP_B;
            descs[idx].aligned_bytes = EXP_B;
            descs[idx].total_bytes = EXP_B;
            descs[idx].off_gate = 0;
            descs[idx].gate_bytes = EXP_B;
            descs[idx].crc32c = tripi_crc32c(0, buf, EXP_B);
            descs[idx].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
        }
    }
    free(buf);

    TriPiStreamConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.n_layers = NL;
    scfg.n_experts = NE;
    scfg.max_expert_bytes = EXP_B;
    scfg.cache_budget_bytes = (uint64_t)(total_exps / 2) * EXP_B; // 50% cache -> forces misses
    scfg.staging_bytes = 16ULL * EXP_B;
    scfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    scfg.io_queue_depth = 16;
    scfg.verify_crc32c = 1;
    scfg.quarantine_pct = 25;

    TriPiStreamStore *store = tripi_stream_create(&scfg);
    CHECK(store != NULL, "tripi_stream_create failed");
    CHECK(tripi_stream_set_descs(store, descs, total_exps) == 0, "set_descs failed");
    free(descs);

    TriPiStreamPolicyConfig pcfg;
    tripi_stream_policy_config_default(&pcfg, TRIPI_STREAM_MODEL_GPTOSS, NL, NE, TOPK, EXP_B);
    pcfg.max_lookahead_layers = 3;
    pcfg.max_read_amp_ratio = 0.50;
    pcfg.bootstrap_demand_bytes = 32ULL * EXP_B;
    TriPiStreamPolicy *pol = tripi_stream_policy_create(&pcfg);
    CHECK(pol != NULL, "policy create failed");

    // Run 6 decode tokens across 8 layers with predictable chain e -> (e+1)%NE
    for (int tok = 0; tok < 6; tok++) {
        for (int l = 0; l < NL; l++) {
            int32_t eids[2] = { (tok * 3 + l) % NE, (tok * 3 + l + 1) % NE };
            TriPiRouteEvent ev = { l, tok, 2, 1, eids, NULL, 0 };
            tripi_stream_policy_observe_route(pol, &ev);

            TriPiExpertView views[2];
            int n_hits = 0;
            CHECK(tripi_stream_begin_batch(store, l, eids, 2, 0, views, &n_hits) == 0,
                  "begin_batch failed");

            if (l + 1 < NL) {
                TriPiStreamStats ss;
                tripi_stream_get_stats(store, &ss);
                tripi_stream_policy_sync_stats(pol, &ss, 0.65);

                int32_t early[2] = { (tok * 3 + l + 1) % NE, (tok * 3 + l + 2) % NE };
                float ep[2] = { 0.90f, 0.90f };
                TriPiPrefetchCandidate adm[16];
                int na = tripi_stream_policy_plan_lookahead(pol, l, eids, 2, early, ep, 2, adm, 16);
                for (int d = 1; d <= 3 && l + d < NL; d++) {
                    int32_t lid[8];
                    int nl_c = 0;
                    for (int i = 0; i < na && nl_c < 8; i++) {
                        if (adm[i].target_layer == l + d) lid[nl_c++] = adm[i].expert_id;
                    }
                    if (nl_c > 0) tripi_stream_prefetch(store, l + d, lid, nl_c, 1);
                }
            }

            if (n_hits < 2) {
                CHECK(tripi_stream_wait_batch(store, views, 2) == 0, "wait_batch failed");
            }
            for (int j = 0; j < 2; j++) {
                uint8_t expect = (uint8_t)((l * 17 + eids[j] * 31) & 0xFF);
                CHECK(views[j].gate != NULL && views[j].gate[0] == expect,
                      "payload mismatch at l=%d e=%d", l, eids[j]);
            }
            tripi_stream_release_batch(store, views, 2);
        }
    }

    TriPiStreamStats ss;
    tripi_stream_get_stats(store, &ss);
    tripi_stream_policy_sync_stats(pol, &ss, 0.65);
    TriPiStreamPolicyStats ps;
    tripi_stream_policy_get_stats(pol, &ps);

    CHECK(ss.checksum_errors == 0 && ss.io_errors == 0, "store errors: crc=%llu io=%llu",
          (unsigned long long)ss.checksum_errors, (unsigned long long)ss.io_errors);
    CHECK(ps.admit_accepted > 0, "expected admitted prefetches in e2e store test");
    CHECK(ps.prefetch_precision > 0.70, "expected high precision in e2e store test, got %.3f",
          ps.prefetch_precision);

    tripi_stream_policy_destroy(pol);
    tripi_stream_destroy(store);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 8. Post-I/O actual issued byte accounting reconciles cached no-op prefetches
 * ---------------------------------------------------------------------------- */
static void test_post_io_actual_byte_accounting(void) {
    const uint32_t EXP_B = 1024u * 1024u;
    TriPiStreamPolicyConfig cfg;
    tripi_stream_policy_config_default(&cfg, TRIPI_STREAM_MODEL_GPTOSS, 8, 16, 2, EXP_B);
    cfg.max_read_amp_ratio = 0.25;
    cfg.bootstrap_demand_bytes = 0;

    TriPiStreamPolicy *pol = tripi_stream_policy_create(&cfg);
    CHECK(pol != NULL, "policy create failed");

    /* Seed 10 misses (10 MiB demand) -> 0.25 read-amp budget allows 2.5 MiB = 2 experts */
    TriPiStreamStats st;
    memset(&st, 0, sizeof(st));
    st.cache_hits = 10;
    st.cache_misses = 10;
    st.io_stall_ns = 10000000ULL;
    st.prefetch_issued = 0;
    st.prefetch_requested_bytes = 0;
    tripi_stream_policy_sync_stats(pol, &st, 0.50);

    TriPiPrefetchCandidate cands[2] = {
        { .target_layer = 2, .expert_id = 1, .lookahead_dist = 1, .est_prob = 0.95f },
        { .target_layer = 2, .expert_id = 2, .lookahead_dist = 1, .est_prob = 0.95f },
    };
    TriPiPrefetchCandidate out[2];
    int got = tripi_stream_policy_admit(pol, cands, 2, out, 2);
    CHECK(got == 2, "expected 2 admitted candidates, got %d", got);

    /* Before sync_stats, pending unacked bytes reflect the 2 MiB admitted */
    TriPiStreamPolicyStats ps;
    tripi_stream_policy_get_stats(pol, &ps);
    CHECK(ps.admitted_prefetch_bytes == 2ULL * EXP_B,
          "expected 2 MiB pending unacked, got %llu", (unsigned long long)ps.admitted_prefetch_bytes);

    /* Now sync store stats showing only 1 MiB was actually issued (the other expert was cached) */
    st.prefetch_issued = 1;
    st.prefetch_requested_bytes = 1ULL * EXP_B;
    tripi_stream_policy_sync_stats(pol, &st, 0.50);
    tripi_stream_policy_get_stats(pol, &ps);
    CHECK(ps.admitted_prefetch_bytes == 1ULL * EXP_B,
          "expected post-I/O reconciled 1 MiB, got %llu", (unsigned long long)ps.admitted_prefetch_bytes);
    CHECK(fabs(ps.read_amp_ratio - 0.10) < 1e-6,
          "expected post-I/O read_amp_ratio=0.10, got %.4f", ps.read_amp_ratio);

    /* Because 1.5 MiB budget remains after reconciliation, 1 more candidate is admitted */
    TriPiPrefetchCandidate c3 = { .target_layer = 3, .expert_id = 4, .lookahead_dist = 1, .est_prob = 0.95f };
    got = tripi_stream_policy_admit(pol, &c3, 1, out, 1);
    CHECK(got == 1, "expected 1 more candidate admitted after post-I/O reconciliation, got %d", got);

    tripi_stream_policy_destroy(pol);
}

/* ----------------------------------------------------------------------------
 * 9. Measured recent-window exposed I/O stall fraction + prefill bypass arena protection
 * ---------------------------------------------------------------------------- */
static void test_measured_recent_io_stall_and_prefill_bypass(void) {
    const int NL = 4, NE = 16;
    const uint32_t EXP_B = 4096u;
    const int total_exps = NL * NE;

    char tmpl[] = "/tmp/tripi_w10_stall_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *buf = (uint8_t *)malloc(EXP_B);
    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)total_exps, sizeof(TriPiExpertDesc));
    CHECK(buf != NULL && descs != NULL, "alloc failed");
    for (int l = 0; l < NL; l++) {
        for (int e = 0; e < NE; e++) {
            int idx = l * NE + e;
            memset(buf, (uint8_t)((l * 23 + e * 7) & 0xFF), EXP_B);
            CHECK(pwrite(fd, buf, EXP_B, (off_t)idx * (off_t)EXP_B) == (ssize_t)EXP_B, "pwrite failed");
            descs[idx].fd_gate = fd;
            descs[idx].fd_up = -1;
            descs[idx].fd_down = -1;
            descs[idx].off_bundle = (uint64_t)idx * EXP_B;
            descs[idx].aligned_bytes = EXP_B;
            descs[idx].total_bytes = EXP_B;
            descs[idx].off_gate = 0;
            descs[idx].gate_bytes = EXP_B;
            descs[idx].crc32c = tripi_crc32c(0, buf, EXP_B);
            descs[idx].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
        }
    }
    free(buf);

    TriPiStreamConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.n_layers = NL;
    scfg.n_experts = NE;
    scfg.max_expert_bytes = EXP_B;
    scfg.cache_budget_bytes = 8ULL * EXP_B;  /* small 8-slot decode arena */
    scfg.staging_bytes = 16ULL * EXP_B;      /* 16-slot prefill bypass staging ring */
    scfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    scfg.io_queue_depth = 8;
    scfg.verify_crc32c = 1;
    scfg.quarantine_pct = 25;

    TriPiStreamStore *store = tripi_stream_create(&scfg);
    CHECK(store != NULL, "tripi_stream_create failed");
    CHECK(tripi_stream_set_descs(store, descs, total_exps) == 0, "set_descs failed");
    free(descs);

    /* Initially < 4 wait_batch samples -> recent_io_stall_frac must be -1.0 */
    CHECK(tripi_stream_recent_io_stall_frac(store) < 0.0,
          "expected < 0.0 before 4 wait_batch samples");

    /* Warm a 4-expert decode hot set into the arena */
    const int32_t hot[4] = { 0, 1, 2, 3 };
    TriPiExpertView views[8];
    CHECK(tripi_stream_acquire_batch(store, 0, hot, 4, 0, views) == 0, "warm hot set failed");
    tripi_stream_release_batch(store, views, 4);

    /* Wide prefill batch (12 cold experts) with bypass_cache = 1 must NOT evict the hot set! */
    const int32_t prefill_e[12] = { 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    for (int off = 0; off < 12; off += 6) {
        CHECK(tripi_stream_acquire_batch(store, 0, prefill_e + off, 6, 1, views) == 0, "bypass batch failed");
        for (int j = 0; j < 6; j++) {
            CHECK(views[j].is_staging == 1, "expected staging slot for bypass_cache=1");
        }
        tripi_stream_release_batch(store, views, 6);
    }

    /* Re-acquire hot set: all 4 experts must still be cache hits! */
    int n_hits = 0;
    CHECK(tripi_stream_begin_batch(store, 0, hot, 4, 0, views, &n_hits) == 0, "hot re-check failed");
    CHECK(tripi_stream_wait_batch(store, views, 4) == 0, "wait_batch failed");
    tripi_stream_release_batch(store, views, 4);
    CHECK(n_hits == 4, "prefill bypass must preserve all 4 hot decode experts (got %d/4 hits)", n_hits);

    /* After >= 4 wait_batch calls, recent_io_stall_frac must be measured in [0.0, 1.0] */
    double stall_frac = tripi_stream_recent_io_stall_frac(store);
    CHECK(stall_frac >= 0.0 && stall_frac <= 1.0,
          "expected measured recent_io_stall_frac in [0,1], got %.4f", stall_frac);

    /* Verify policy syncs directly from tripi_stream_recent_io_stall_frac(store) & TriPiStreamStats ABI */
    CHECK(sizeof(TriPiStreamStats) == 312u,
          "TriPiStreamStats ABI size must remain 312 bytes (got %zu)", sizeof(TriPiStreamStats));
    TriPiStreamStats ss;
    tripi_stream_get_stats(store, &ss);

    TriPiStreamPolicyConfig pcfg;
    tripi_stream_policy_config_default(&pcfg, TRIPI_STREAM_MODEL_QWEN4, NL, NE, 4, EXP_B);
    TriPiStreamPolicy *pol = tripi_stream_policy_create(&pcfg);
    CHECK(pol != NULL, "policy create failed");
    tripi_stream_policy_sync_stats(pol, &ss, stall_frac);
    TriPiStreamPolicyStats ps;
    tripi_stream_policy_get_stats(pol, &ps);
    CHECK(fabs(ps.io_stall_frac - stall_frac) < 1e-6,
          "policy must adopt measured stall_frac (got %.4f vs %.4f)",
          ps.io_stall_frac, stall_frac);

    /* Stats-read path used to pass -1.0, which overwrote the measured stall
     * fraction with the miss-rate fallback. A subsequent unknown observation
     * must leave the measured value intact. */
    tripi_stream_policy_sync_stats(pol, &ss, -1.0);
    tripi_stream_policy_get_stats(pol, &ps);
    CHECK(fabs(ps.io_stall_frac - stall_frac) < 1e-6,
          "stats read with unknown stall must not clobber measured stall_frac (got %.4f vs %.4f)",
          ps.io_stall_frac, stall_frac);
    tripi_stream_policy_sync_stats(pol, &ss, tripi_stream_recent_io_stall_frac(store));
    tripi_stream_policy_get_stats(pol, &ps);
    CHECK(fabs(ps.io_stall_frac - stall_frac) < 1e-6,
          "stats read with recent stall must keep measured stall_frac (got %.4f vs %.4f)",
          ps.io_stall_frac, stall_frac);

    /* P1-11: even with force_enable=1, 64-row minimum safety floor must reject tiny RAM-capped cache */
    TriPiPlePolicyInput pin;
    TriPiPlePolicyDecision pdec;
    memset(&pin, 0, sizeof(pin));
    pin.model_kind = TRIPI_STREAM_MODEL_QWEN4;
    pin.is_resident_mode = 1;
    pin.ple_table_bytes = 64ULL * 1024ULL * 1024ULL;
    pin.ple_row_bytes = 4096u;
    pin.requested_cache_bytes = 64ULL * 1024ULL * 1024ULL;
    pin.available_ram_bytes = 1024ULL * 1024ULL; /* 5% cap = 52 KB < 64 * 4096 (256 KB) */
    pin.force_enable = 1;
    tripi_stream_policy_recommend_ple(&pin, &pdec);
    CHECK(pdec.admit_cache == 0 && strcmp(pdec.reason, "ram_constrained") == 0,
          "forced PLE must still enforce 64-row minimum safety floor (admit=%d reason=%s)",
          pdec.admit_cache, pdec.reason);

    tripi_stream_policy_destroy(pol);
    tripi_stream_destroy(store);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 10. Pitfall #3 regression: target route IDs, weights, expert outputs & tokens
 *     must be bit-exact invariant across prefetch OFF, prefetch ON, and cache pressure.
 * ---------------------------------------------------------------------------- */
typedef struct {
    int32_t route_ids[4][12][2];
    float   route_wts[4][12][2];
    int32_t tokens[12];
} RouteRunTrace;

static void run_deterministic_moe_trace(int fd, const TriPiExpertDesc *descs, int nl, int ne,
                                        uint32_t exp_b, uint64_t cache_bytes, bool enable_pf,
                                        RouteRunTrace *out) {
    TriPiStreamConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.n_layers = nl;
    scfg.n_experts = ne;
    scfg.max_expert_bytes = exp_b;
    scfg.cache_budget_bytes = cache_bytes;
    scfg.staging_bytes = 8ULL * exp_b;
    scfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    scfg.io_queue_depth = 8;
    scfg.verify_crc32c = 1;
    scfg.quarantine_pct = 25;

    TriPiStreamStore *store = tripi_stream_create(&scfg);
    CHECK(store != NULL, "trace store create failed");
    CHECK(tripi_stream_set_descs(store, descs, nl * ne) == 0, "trace set_descs failed");

    TriPiStreamPolicy *pol = NULL;
    if (enable_pf) {
        TriPiStreamPolicyConfig pcfg;
        tripi_stream_policy_config_default(&pcfg, TRIPI_STREAM_MODEL_GPTOSS, nl, ne, 2, exp_b);
        pcfg.max_read_amp_ratio = 0.50;
        pcfg.bootstrap_demand_bytes = 32ULL * exp_b;
        pol = tripi_stream_policy_create(&pcfg);
        CHECK(pol != NULL, "trace policy create failed");
    }

    float state = 1.25f;
    for (int t = 0; t < 12; t++) {
        for (int l = 0; l < nl; l++) {
            /* Deterministic target router: computes top-2 IDs and softmax weights purely from (state, l) */
            float best0 = -1e30f, best1 = -1e30f;
            int32_t id0 = 0, id1 = 1;
            for (int e = 0; e < ne; e++) {
                float logit = sinf(state * (float)(e + 1) + (float)(l * 3 + 1));
                if (logit > best0) {
                    best1 = best0; id1 = id0;
                    best0 = logit; id0 = e;
                } else if (logit > best1) {
                    best1 = logit; id1 = e;
                }
            }
            float m = best0;
            float w0 = expf(best0 - m), w1 = expf(best1 - m);
            float inv = 1.0f / (w0 + w1);
            w0 *= inv; w1 *= inv;
            int32_t eids[2] = { id0, id1 };
            float   ewts[2] = { w0, w1 };

            out->route_ids[l][t][0] = id0;
            out->route_ids[l][t][1] = id1;
            out->route_wts[l][t][0] = w0;
            out->route_wts[l][t][1] = w1;

            if (pol) {
                TriPiRouteEvent ev = { l, t, 2, 1, eids, ewts, 0 };
                tripi_stream_policy_observe_route(pol, &ev);
            }

            TriPiExpertView views[2];
            int n_hits = 0;
            CHECK(tripi_stream_begin_batch(store, l, eids, 2, 0, views, &n_hits) == 0, "begin_batch");
            if (pol && l + 1 < nl) {
                TriPiStreamStats ss;
                tripi_stream_get_stats(store, &ss);
                tripi_stream_policy_sync_stats(pol, &ss, tripi_stream_recent_io_stall_frac(store));
                TriPiPrefetchCandidate adm[8];
                int na = tripi_stream_policy_plan_lookahead(pol, l, eids, 2, NULL, NULL, 0, adm, 8);
                for (int i = 0; i < na; i++) {
                    if (adm[i].target_layer == l + 1) {
                        tripi_stream_prefetch(store, l + 1, &adm[i].expert_id, 1, 1);
                    }
                }
            }
            CHECK(tripi_stream_wait_batch(store, views, 2) == 0, "wait_batch");
            float acc = 0.0f;
            for (int j = 0; j < 2; j++) {
                CHECK(views[j].gate != NULL, "null expert gate view");
                acc += ewts[j] * ((float)views[j].gate[0] / 255.0f);
            }
            tripi_stream_release_batch(store, views, 2);
            state = state * 0.75f + acc * 0.5f + 0.1f * (float)(l + 1);
        }
        out->tokens[t] = (int32_t)(fabsf(state) * 1000.0f) % 32000;
    }

    if (pol) tripi_stream_policy_destroy(pol);
    tripi_stream_destroy(store);
    (void)fd;
}

static void test_pitfall3_route_invariance_under_prefetch_and_pressure(void) {
    const int NL = 4, NE = 12;
    const uint32_t EXP_B = 4096u;
    const int total_exps = NL * NE;

    char tmpl[] = "/tmp/tripi_p3_inv_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *buf = (uint8_t *)malloc(EXP_B);
    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)total_exps, sizeof(TriPiExpertDesc));
    CHECK(buf != NULL && descs != NULL, "alloc failed");
    for (int l = 0; l < NL; l++) {
        for (int e = 0; e < NE; e++) {
            int idx = l * NE + e;
            memset(buf, (uint8_t)((l * 37 + e * 13 + 5) & 0xFF), EXP_B);
            CHECK(pwrite(fd, buf, EXP_B, (off_t)idx * (off_t)EXP_B) == (ssize_t)EXP_B, "pwrite failed");
            descs[idx].fd_gate = fd;
            descs[idx].fd_up = -1;
            descs[idx].fd_down = -1;
            descs[idx].off_bundle = (uint64_t)idx * EXP_B;
            descs[idx].aligned_bytes = EXP_B;
            descs[idx].total_bytes = EXP_B;
            descs[idx].off_gate = 0;
            descs[idx].gate_bytes = EXP_B;
            descs[idx].crc32c = tripi_crc32c(0, buf, EXP_B);
            descs[idx].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
        }
    }
    free(buf);

    RouteRunTrace t_off, t_on, t_press;
    run_deterministic_moe_trace(fd, descs, NL, NE, EXP_B, 32ULL * EXP_B, false, &t_off);
    run_deterministic_moe_trace(fd, descs, NL, NE, EXP_B, 32ULL * EXP_B, true,  &t_on);
    run_deterministic_moe_trace(fd, descs, NL, NE, EXP_B,  6ULL * EXP_B, true,  &t_press);

    for (int t = 0; t < 12; t++) {
        CHECK(t_off.tokens[t] == t_on.tokens[t] && t_off.tokens[t] == t_press.tokens[t],
              "token mismatch at step %d: off=%d on=%d press=%d",
              t, t_off.tokens[t], t_on.tokens[t], t_press.tokens[t]);
        for (int l = 0; l < NL; l++) {
            for (int k = 0; k < 2; k++) {
                CHECK(t_off.route_ids[l][t][k] == t_on.route_ids[l][t][k] &&
                      t_off.route_ids[l][t][k] == t_press.route_ids[l][t][k],
                      "route ID mismatch at l=%d t=%d k=%d", l, t, k);
                CHECK(t_off.route_wts[l][t][k] == t_on.route_wts[l][t][k] &&
                      t_off.route_wts[l][t][k] == t_press.route_wts[l][t][k],
                      "route weight mismatch at l=%d t=%d k=%d", l, t, k);
            }
        }
    }

    free(descs);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 11. Finding #5: Unbiased conditional stall-saved admission admits Qwen4 mode 4
 *     (p=0.55) when storage-bound while still suppressing high-hit (96.9%) regime.
 * ---------------------------------------------------------------------------- */
static void test_finding5_qwen4_mode4_storage_vs_high_hit(void) {
    const uint32_t EXP_B = 1024u * 1024u;
    TriPiStreamPolicyConfig cfg;
    tripi_stream_policy_config_default(&cfg, TRIPI_STREAM_MODEL_QWEN4, 40, 256, 8, EXP_B);
    cfg.bootstrap_demand_bytes = 64ULL * EXP_B;
    TriPiStreamPolicy *pol = tripi_stream_policy_create(&cfg);
    CHECK(pol != NULL, "policy create failed");

    /* Storage-bound regime: 70% cache hit rate (30% miss), 45% exposed I/O stall */
    TriPiStreamStats st;
    memset(&st, 0, sizeof(st));
    st.cache_hits = 700;
    st.cache_misses = 300;
    st.io_stall_ns = 300ULL * 250000ULL; /* ~0.25ms per miss */
    tripi_stream_policy_sync_stats(pol, &st, 0.45);

    TriPiPrefetchCandidate c_m4 = {
        .target_layer = 5, .expert_id = 17, .lookahead_dist = 1, .est_prob = 0.55f
    };
    TriPiPrefetchCandidate out[4];
    int got = tripi_stream_policy_admit(pol, &c_m4, 1, out, 4);
    CHECK(got == 1, "Qwen4 mode 4 (p=0.55) must be admitted in storage-bound regime (got %d)", got);

    /* Switch to Qwen3.8 Flash high-hit / low-stall regime (96.9% hit, 5.26% stall): must suppress */
    st.cache_hits = 9690;
    st.cache_misses = 310;
    tripi_stream_policy_sync_stats(pol, &st, 0.0526);

    int admitted_high_hit = 0;
    for (int i = 0; i < 60; i++) {
        TriPiPrefetchCandidate c = {
            .target_layer = 6, .expert_id = i, .lookahead_dist = 1, .est_prob = 0.55f
        };
        admitted_high_hit += tripi_stream_policy_admit(pol, &c, 1, out, 4);
    }
    CHECK(admitted_high_hit <= 1,
          "high-hit regime (96.9%% hit / 5.26%% stall) must suppress Qwen4 mode 4 (admitted=%d/60)",
          admitted_high_hit);

    tripi_stream_policy_destroy(pol);
}

/* ----------------------------------------------------------------------------
 * 12. Idempotent sync_stats: repeated stats queries with unchanged store counters
 *     must NOT zero pending_unacked_bytes or inflate subsequent admission budget.
 * ---------------------------------------------------------------------------- */
static void test_sync_stats_idempotent_pending_bytes(void) {
    const uint32_t EXP_B = 1024u * 1024u;
    TriPiStreamPolicyConfig cfg;
    tripi_stream_policy_config_default(&cfg, TRIPI_STREAM_MODEL_QWEN4, 40, 256, 8, EXP_B);
    cfg.bootstrap_demand_bytes = 0;
    cfg.max_read_amp_ratio = 0.25; /* 4 MiB demand -> budget = 1 MiB (1 expert) */
    TriPiStreamPolicy *pol = tripi_stream_policy_create(&cfg);
    CHECK(pol != NULL, "policy create failed");

    TriPiStreamStats st;
    memset(&st, 0, sizeof(st));
    st.cache_hits = 4;
    st.cache_misses = 4;
    st.io_stall_ns = 4ULL * 300000ULL;
    st.nvme_bytes_read = 4ULL * EXP_B;
    tripi_stream_policy_sync_stats(pol, &st, 0.50);

    TriPiPrefetchCandidate c1 = { .target_layer = 1, .expert_id = 1, .lookahead_dist = 1, .est_prob = 0.90f };
    TriPiPrefetchCandidate c2 = { .target_layer = 1, .expert_id = 2, .lookahead_dist = 1, .est_prob = 0.90f };
    TriPiPrefetchCandidate out[4];
    int got1 = tripi_stream_policy_admit(pol, &c1, 1, out, 4);
    CHECK(got1 == 1, "first expert within 1 MiB budget must be admitted");

    /* Repeated read-only sync with unchanged store bytes must NOT reset pending_unacked_bytes
     * and must preserve the previously measured io_stall_frac (0.50). */
    tripi_stream_policy_sync_stats(pol, &st, -1.0);
    tripi_stream_policy_sync_stats(pol, &st, -1.0);

    TriPiStreamPolicyStats ps_ro;
    tripi_stream_policy_get_stats(pol, &ps_ro);
    CHECK(fabs(ps_ro.io_stall_frac - 0.50) < 1e-6,
          "read-only sync must preserve measured io_stall_frac=0.50 (got %.4f)", ps_ro.io_stall_frac);
    CHECK(ps_ro.admitted_prefetch_bytes == EXP_B,
          "read-only sync must preserve pending_unacked_bytes=%u (got %llu)",
          EXP_B, (unsigned long long)ps_ro.admitted_prefetch_bytes);

    int got2 = tripi_stream_policy_admit(pol, &c2, 1, out, 4);
    CHECK(got2 == 0, "idempotent sync_stats must not allow exceeding 1 MiB read-amp budget (got %d)", got2);

    tripi_stream_policy_destroy(pol);
}

/* ----------------------------------------------------------------------------
 * 13. Dual-Size Hot/Cold Arena: capacity uplift, auto-routing, eviction isolation,
 *     and clean single-pool fallback when cold_expert_bytes == 0 or >= hot.
 * ---------------------------------------------------------------------------- */
static void test_dual_arena_capacity_and_routing(void) {
    const int NL = 4, NE = 32;
    const uint32_t HOT_B  = 8192u;
    const uint32_t COLD_B = 4096u;
    const int total_exps = NL * NE;

    char tmpl[] = "/tmp/test_sp_dual_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *buf = (uint8_t *)malloc(HOT_B);
    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)total_exps, sizeof(TriPiExpertDesc));
    CHECK(buf != NULL && descs != NULL, "alloc failed");

    /* Experts 0..15 per layer are large/hot (8 KiB); experts 16..31 are compact/cold (4 KiB). */
    uint64_t file_off = 0;
    for (int l = 0; l < NL; l++) {
        for (int e = 0; e < NE; e++) {
            int idx = l * NE + e;
            uint32_t sz = (e < 16) ? HOT_B : COLD_B;
            uint8_t pat = (uint8_t)((l * 31 + e * 7 + 11) & 0xFF);
            memset(buf, pat, sz);
            CHECK(pwrite(fd, buf, sz, (off_t)file_off) == (ssize_t)sz, "pwrite failed");
            descs[idx].fd_gate = fd;
            descs[idx].fd_up = -1;
            descs[idx].fd_down = -1;
            descs[idx].off_bundle = file_off;
            descs[idx].aligned_bytes = sz;
            descs[idx].total_bytes = sz;
            descs[idx].off_gate = 0;
            descs[idx].gate_bytes = sz;
            descs[idx].crc32c = tripi_crc32c(0, buf, sz);
            descs[idx].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
            file_off += sz;
        }
    }
    free(buf);

    /* Identical RAM budget: 32 * 8 KiB = 256 KiB.
     * Uniform single-pool gets 32 slots; dual-size (50% hot 8K + 50% cold 4K) gets 16 + 32 = 48 slots (+50%!). */
    const uint64_t budget = 32ULL * HOT_B;
    TriPiStreamDualArenaConfig dcfg;
    memset(&dcfg, 0, sizeof(dcfg));
    dcfg.base.n_layers = NL;
    dcfg.base.n_experts = NE;
    dcfg.base.max_expert_bytes = HOT_B;
    dcfg.base.cache_budget_bytes = budget;
    dcfg.base.staging_bytes = 16ULL * HOT_B;
    dcfg.base.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    dcfg.base.io_queue_depth = 8;
    dcfg.base.verify_crc32c = 1;
    dcfg.base.quarantine_pct = 0;

    /* (a) Fallback check: cold_expert_bytes == 0 and >= hot_expert_bytes both fall back to single-pool */
    dcfg.hot_expert_bytes = HOT_B;
    dcfg.cold_expert_bytes = 0;
    dcfg.hot_budget_frac = 0.5f;
    TriPiStreamStore *st_fb0 = tripi_stream_create_dual(&dcfg);
    CHECK(st_fb0 != NULL, "fallback0 create failed");
    TriPiStreamDualArenaStats ds_fb0;
    tripi_stream_get_dual_arena_stats(st_fb0, &ds_fb0);
    CHECK(ds_fb0.dual_active == 0 && ds_fb0.hot_slots == 32 && ds_fb0.cold_slots == 0,
          "expected uniform fallback (active=%d hot=%d cold=%d)",
          ds_fb0.dual_active, ds_fb0.hot_slots, ds_fb0.cold_slots);
    tripi_stream_destroy(st_fb0);

    dcfg.cold_expert_bytes = HOT_B;
    TriPiStreamStore *st_fb1 = tripi_stream_create_dual(&dcfg);
    CHECK(st_fb1 != NULL, "fallback1 create failed");
    TriPiStreamDualArenaStats ds_fb1;
    tripi_stream_get_dual_arena_stats(st_fb1, &ds_fb1);
    CHECK(ds_fb1.dual_active == 0 && ds_fb1.hot_slots == 32 && ds_fb1.cold_slots == 0,
          "expected uniform fallback when cold>=hot");
    tripi_stream_destroy(st_fb1);

    /* (b) Active dual-size arena: 16 hot (8K) + 32 compact (4K) = 48 slots (+50% uplift in identical budget) */
    dcfg.cold_expert_bytes = COLD_B;
    dcfg.hot_budget_frac = 0.5f;
    TriPiStreamStore *st = tripi_stream_create_dual(&dcfg);
    CHECK(st != NULL, "dual arena create failed");
    CHECK(tripi_stream_set_descs(st, descs, total_exps) == 0, "set_descs failed");

    TriPiStreamDualArenaStats ds;
    tripi_stream_get_dual_arena_stats(st, &ds);
    CHECK(ds.dual_active == 1, "dual_active must be 1");
    CHECK(ds.hot_slots == 16 && ds.cold_slots == 32,
          "expected 16 hot + 32 cold slots, got %d + %d", ds.hot_slots, ds.cold_slots);
    CHECK(ds.hot_slot_stride == HOT_B && ds.cold_slot_stride == COLD_B,
          "unexpected strides: hot=%u cold=%u", ds.hot_slot_stride, ds.cold_slot_stride);
    TriPiStreamStats ss;
    tripi_stream_get_stats(st, &ss);
    CHECK(ss.arena_slots == 48 && ss.arena_slots >= (int32_t)(32 * 1.25),
          "expected >= +25%% capacity uplift (got %d vs 32)", ss.arena_slots);

    /* Warm 8 hot experts (e=0..7 on layer 0) -> must all route into hot pool [0..15] */
    int32_t hot_ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    TriPiExpertView views[16];
    CHECK(tripi_stream_acquire_batch(st, 0, hot_ids, 8, 0, views) == 0, "acquire hot failed");
    for (int i = 0; i < 8; i++) {
        uint8_t exp_pat = (uint8_t)((0 * 31 + hot_ids[i] * 7 + 11) & 0xFF);
        CHECK(views[i].slot_id >= 0 && views[i].slot_id < ds.hot_slots,
              "hot expert %d routed to wrong pool slot %d", hot_ids[i], views[i].slot_id);
        CHECK(views[i].gate != NULL && views[i].gate[0] == exp_pat && views[i].gate[HOT_B - 1] == exp_pat,
              "hot expert %d payload mismatch", hot_ids[i]);
    }
    tripi_stream_release_batch(st, views, 8);

    /* Flood compact/cold pool with 48 compact experts (> 32 cold_slots) across layers 0..2:
     * must route into cold pool [16..47] and NEVER evict the 8 hot experts! */
    for (int l = 0; l < 3; l++) {
        int32_t cold_ids[16];
        for (int i = 0; i < 16; i++) cold_ids[i] = 16 + i;
        CHECK(tripi_stream_acquire_batch(st, l, cold_ids, 16, 0, views) == 0, "acquire cold failed");
        for (int i = 0; i < 16; i++) {
            uint8_t exp_pat = (uint8_t)((l * 31 + cold_ids[i] * 7 + 11) & 0xFF);
            CHECK(views[i].slot_id >= ds.hot_slots && views[i].slot_id < ds.hot_slots + ds.cold_slots,
                  "cold expert (%d,%d) routed to wrong pool slot %d", l, cold_ids[i], views[i].slot_id);
            CHECK(views[i].gate != NULL && views[i].gate[0] == exp_pat && views[i].gate[COLD_B - 1] == exp_pat,
                  "cold expert (%d,%d) payload mismatch", l, cold_ids[i]);
        }
        tripi_stream_release_batch(st, views, 16);
    }

    /* Verify all 8 hot experts are still 100% cache hits despite cold pool thrashing */
    int n_hits = 0;
    CHECK(tripi_stream_begin_batch(st, 0, hot_ids, 8, 0, views, &n_hits) == 0, "hot recheck failed");
    CHECK(tripi_stream_wait_batch(st, views, 8) == 0, "hot wait failed");
    tripi_stream_release_batch(st, views, 8);
    CHECK(n_hits == 8, "cold-pool flood must NOT evict hot-pool experts (got %d/8 hits)", n_hits);

    tripi_stream_get_dual_arena_stats(st, &ds);
    CHECK(ds.hot_hits >= 8 && ds.hot_misses == 8 && ds.cold_misses == 48,
          "unexpected dual stats: hh=%llu hm=%llu ch=%llu cm=%llu",
          (unsigned long long)ds.hot_hits, (unsigned long long)ds.hot_misses,
          (unsigned long long)ds.cold_hits, (unsigned long long)ds.cold_misses);

    tripi_stream_destroy(st);
    free(descs);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 14. Scan-resistant LFU: wide prefill (bypass_cache=1) must NOT inflate LFU
 *     or age down hot decode experts across long prefills.
 * ---------------------------------------------------------------------------- */
static void test_scan_resistant_lfu_under_wide_prefill(void) {
    const int NL = 2, NE = 32;
    const uint32_t EXP_B = 4096u;
    const int total_exps = NL * NE;

    char tmpl[] = "/tmp/test_sp_scan_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *buf = (uint8_t *)malloc(EXP_B);
    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)total_exps, sizeof(TriPiExpertDesc));
    CHECK(buf != NULL && descs != NULL, "alloc failed");
    for (int l = 0; l < NL; l++) {
        for (int e = 0; e < NE; e++) {
            int idx = l * NE + e;
            memset(buf, (uint8_t)((l * 19 + e * 5 + 3) & 0xFF), EXP_B);
            CHECK(pwrite(fd, buf, EXP_B, (off_t)idx * (off_t)EXP_B) == (ssize_t)EXP_B, "pwrite failed");
            descs[idx].fd_gate = fd;
            descs[idx].fd_up = -1;
            descs[idx].fd_down = -1;
            descs[idx].off_bundle = (uint64_t)idx * EXP_B;
            descs[idx].aligned_bytes = EXP_B;
            descs[idx].total_bytes = EXP_B;
            descs[idx].off_gate = 0;
            descs[idx].gate_bytes = EXP_B;
            descs[idx].crc32c = tripi_crc32c(0, buf, EXP_B);
            descs[idx].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
        }
    }
    free(buf);

    /* 16-slot decode arena, 16-slot prefill staging ring */
    TriPiStreamConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.n_layers = NL;
    scfg.n_experts = NE;
    scfg.max_expert_bytes = EXP_B;
    scfg.cache_budget_bytes = 16ULL * EXP_B;
    scfg.staging_bytes = 16ULL * EXP_B;
    scfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    scfg.io_queue_depth = 8;
    scfg.verify_crc32c = 1;
    scfg.quarantine_pct = 0;

    TriPiStreamStore *st = tripi_stream_create(&scfg);
    CHECK(st != NULL, "create failed");
    CHECK(tripi_stream_set_descs(st, descs, total_exps) == 0, "set_descs failed");
    free(descs);

    TriPiExpertView views[16];
    /* Warm hot decode set (0..7) with 5 decode hits each (freq ~ 7) */
    const int32_t hot[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    for (int rep = 0; rep < 6; rep++) {
        CHECK(tripi_stream_acquire_batch(st, 0, hot, 8, 0, views) == 0, "warm hot failed");
        tripi_stream_release_batch(st, views, 8);
    }
    /* Warm cold decode set (8..15) with just 1 decode access (freq = 2) */
    const int32_t cold[8] = { 8, 9, 10, 11, 12, 13, 14, 15 };
    CHECK(tripi_stream_acquire_batch(st, 0, cold, 8, 0, views) == 0, "warm cold failed");
    tripi_stream_release_batch(st, views, 8);

    /* Simulate a long wide prefill scan (bypass_cache=1) that hits cold experts 8..15
     * 30 times AND scans uncached experts 16..31 repeatedly.
     * Scan-resistant LFU must NOT inflate cold experts' LFU above hot experts' LFU! */
    const int32_t scan_uncached[16] = { 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    for (int r = 0; r < 30; r++) {
        CHECK(tripi_stream_acquire_batch(st, 0, cold, 8, 1, views) == 0, "scan cold failed");
        tripi_stream_release_batch(st, views, 8);
    }
    for (int r = 0; r < 10; r++) {
        CHECK(tripi_stream_acquire_batch(st, 0, scan_uncached, 16, 1, views) == 0, "scan uncached failed");
        tripi_stream_release_batch(st, views, 16);
    }

    TriPiStreamDualArenaStats ds;
    tripi_stream_get_dual_arena_stats(st, &ds);
    CHECK(ds.scan_bypass_ops >= 30u * 8u + 10u * 16u,
          "expected scan_bypass_ops >= 400, got %llu", (unsigned long long)ds.scan_bypass_ops);

    /* Now introduce 8 new decode experts (layer 1, experts 0..7) to force 8 evictions:
     * because scan_bypass did NOT inflate cold(8..15) or age down hot(0..7),
     * all 8 evictions must come from cold(8..15) and hot(0..7) must remain 100% resident! */
    CHECK(tripi_stream_acquire_batch(st, 1, hot, 8, 0, views) == 0, "new decode experts failed");
    tripi_stream_release_batch(st, views, 8);

    int n_hot_hits = 0;
    CHECK(tripi_stream_begin_batch(st, 0, hot, 8, 0, views, &n_hot_hits) == 0, "recheck hot failed");
    CHECK(tripi_stream_wait_batch(st, views, 8) == 0, "wait hot failed");
    tripi_stream_release_batch(st, views, 8);
    CHECK(n_hot_hits == 8, "hot decode experts must stay pinned after wide prefill (got %d/8 hits)", n_hot_hits);

    tripi_stream_destroy(st);
    close(fd);
}

static void test_dual_arena_oversubscribe_and_desc_bounds(void) {
    /* 1. Oversubscribed 9-expert single batch against 8-slot hot/cold pools:
     *    - With staging enabled: spills cleanly without deadlocking.
     *    - With staging disabled and pools exhausted: returns -1 immediately without hanging.
     * 2. Descriptor size bounds:
     *    - Contiguous descriptor with aligned_bytes <= cold_stride but total_bytes > cold_stride
     *      must route to hot pool (no compact-slot overflow).
     *    - Descriptor exceeding slot_stride must be rejected by tripi_stream_set_descs(). */
    const uint32_t hot_bytes  = 8192u;
    const uint32_t cold_bytes = 4096u;
    const int n_exp = 32;
    char tmpl[] = "/tmp/tripi_dual_ov_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *buf = (uint8_t *)calloc((size_t)n_exp, hot_bytes);
    CHECK(buf != NULL, "calloc failed");
    for (int e = 0; e < n_exp; e++) {
        memset(buf + (size_t)e * hot_bytes, (uint8_t)(0x40 + e), hot_bytes);
    }
    CHECK(write(fd, buf, (size_t)n_exp * hot_bytes) == (ssize_t)((size_t)n_exp * hot_bytes), "write failed");
    free(buf);

    TriPiExpertDesc descs[32];
    memset(descs, 0, sizeof(descs));
    for (int e = 0; e < n_exp; e++) {
        descs[e].fd_gate = fd;
        descs[e].fd_up   = -1;
        descs[e].fd_down = -1;
        descs[e].off_bundle    = (uint64_t)e * hot_bytes;
        descs[e].aligned_bytes = (e < 26) ? hot_bytes : cold_bytes;
        descs[e].total_bytes   = (e < 26) ? hot_bytes : cold_bytes;
        descs[e].off_gate = 0;
        descs[e].gate_bytes = 256;
        descs[e].off_up = 256;
        descs[e].up_bytes = 256;
        descs[e].off_down = 512;
        descs[e].down_bytes = 256;
        descs[e].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
    }

    /* Case A: 8 hot slots + 8 cold slots + 16 staging slots -> 10 hot experts succeed via spill */
    TriPiStreamConfig base;
    memset(&base, 0, sizeof(base));
    base.n_layers           = 1;
    base.n_experts          = n_exp;
    base.max_expert_bytes   = hot_bytes;
    base.cache_budget_bytes = (uint64_t)(8u * hot_bytes + 8u * cold_bytes);
    base.staging_bytes      = (uint64_t)(16u * hot_bytes);
    base.io_backend         = TRIPI_STREAM_IO_PREAD_BUFFERED;
    base.io_queue_depth     = 8;
    base.quarantine_pct     = 0;

    TriPiStreamDualArenaConfig dcfg;
    memset(&dcfg, 0, sizeof(dcfg));
    dcfg.base               = base;
    dcfg.cold_expert_bytes  = cold_bytes;
    dcfg.hot_budget_frac    = 0.67f;

    TriPiStreamStore *st = tripi_stream_create_dual(&dcfg);
    CHECK(st != NULL, "tripi_stream_create_dual (with staging) failed");

    /* Oversized descriptor (> slot_stride) must be rejected cleanly */
    TriPiExpertDesc bad[32];
    memcpy(bad, descs, sizeof(descs));
    bad[0].total_bytes = hot_bytes + 4096u;
    CHECK(tripi_stream_set_descs(st, bad, n_exp) < 0, "oversized total_bytes must be rejected");

    /* Inconsistent descriptor (aligned_bytes=4096, total_bytes=8192) must route to hot pool cleanly */
    descs[26].aligned_bytes = cold_bytes;
    descs[26].total_bytes   = hot_bytes;
    CHECK(tripi_stream_set_descs(st, descs, n_exp) == 0, "set_descs failed");

    int32_t batch10[10] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 26 };
    TriPiExpertView views[26];
    CHECK(tripi_stream_acquire_batch(st, 0, batch10, 10, 0, views) == 0,
          "10-expert batch against 8-slot hot pool with staging spill must succeed without deadlock");
    for (int i = 0; i < 10; i++) {
        CHECK(views[i].gate[0] == (uint8_t)(0x40 + batch10[i]), "payload mismatch at %d", i);
    }
    tripi_stream_release_batch(st, views, 10);

    /* Case B: 25 distinct hot experts > (8 hot + 16 staging = 24) -> must return -1 immediately without hanging */
    int32_t batch25[25];
    for (int i = 0; i < 25; i++) batch25[i] = i;
    int rc_fail = tripi_stream_acquire_batch(st, 0, batch25, 25, 0, views);
    CHECK(rc_fail < 0, "oversubscribed 25-expert batch exceeding hot+staging capacity must fail cleanly without deadlocking");
    tripi_stream_destroy(st);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 15. Hardened multi-wave PLE io_uring fetch (>64 rows) + completion-driven
 *     tripi_stream_wait_next() + obsolete prefetch expiration.
 * ---------------------------------------------------------------------------- */
static void test_ple_multiwave_fetch_and_integrity(void) {
    const int N_ROWS = 160;
    const uint32_t ROW_B = 512u;
    const int N_FETCH = 140; /* > 2x 64-entry io_uring ring depth */

    char tmpl[] = "/tmp/tripi_ple_wave_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *row_buf = (uint8_t *)malloc(ROW_B);
    CHECK(row_buf != NULL, "malloc failed");
    for (int r = 0; r < N_ROWS; r++) {
        for (uint32_t b = 0; b < ROW_B; b++) {
            row_buf[b] = (uint8_t)((r * 29u + b * 7u + 3u) & 0xFFu);
        }
        CHECK(pwrite(fd, row_buf, ROW_B, (off_t)r * (off_t)ROW_B) == (ssize_t)ROW_B, "pwrite failed");
    }
    free(row_buf);

    /* Small 32-row cache forces multi-wave raw fetches across >64 uncached rows */
    TriPiStreamConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.n_layers = 1;
    scfg.n_experts = 1;
    scfg.max_expert_bytes = 4096u;
    scfg.cache_budget_bytes = 4u * 4096u;
    scfg.ple_cache_bytes = 32ULL * ROW_B;
    scfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    scfg.io_queue_depth = 8;
    TriPiStreamStore *ps = tripi_stream_create(&scfg);
    CHECK(ps != NULL, "tripi_stream_create for PLE failed");
    CHECK(tripi_stream_ple_init(ps, fd, 0, ROW_B, (uint64_t)N_ROWS, 0) == 0,
          "tripi_stream_ple_init failed");

    uint32_t ids[140];
    for (int i = 0; i < N_FETCH; i++) {
        /* Permuted order across 0..159 with a few duplicates */
        ids[i] = (uint32_t)((i < 130) ? ((i * 17) % N_ROWS) : (i - 130));
    }

    uint8_t *out = (uint8_t *)calloc((size_t)N_FETCH, ROW_B);
    CHECK(out != NULL, "calloc out failed");
    CHECK(tripi_stream_ple_fetch_raw(ps, ids, N_FETCH, out) == 0,
          "multi-wave tripi_stream_ple_fetch_raw failed");

    for (int i = 0; i < N_FETCH; i++) {
        uint32_t r = ids[i];
        const uint8_t *got = out + (size_t)i * ROW_B;
        for (uint32_t b = 0; b < ROW_B; b++) {
            uint8_t exp = (uint8_t)((r * 29u + b * 7u + 3u) & 0xFFu);
            CHECK(got[b] == exp, "PLE multi-wave mismatch at idx=%d row=%u byte=%u (got=%u exp=%u)",
                  i, r, b, got[b], exp);
            if (got[b] != exp) break;
        }
    }

    /* Also exercise prefetch_chunk + fetch_raw with >64 rows */
    int prefetched = tripi_stream_ple_prefetch_chunk(ps, ids, N_FETCH);
    CHECK(prefetched >= 0, "tripi_stream_ple_prefetch_chunk failed");
    memset(out, 0, (size_t)N_FETCH * ROW_B);
    CHECK(tripi_stream_ple_fetch_raw(ps, ids, N_FETCH, out) == 0,
          "second multi-wave fetch failed");
    for (int i = 0; i < N_FETCH; i++) {
        uint32_t r = ids[i];
        uint8_t exp0 = (uint8_t)((r * 29u + 3u) & 0xFFu);
        uint8_t exp_last = (uint8_t)((r * 29u + (ROW_B - 1u) * 7u + 3u) & 0xFFu);
        const uint8_t *got = out + (size_t)i * ROW_B;
        CHECK(got[0] == exp0 && got[ROW_B - 1u] == exp_last,
              "PLE post-prefetch mismatch at idx=%d row=%u", i, r);
    }

    free(out);
    tripi_stream_destroy(ps);
    close(fd);
}

static void test_wait_next_completion_driven_and_error_drain(void) {
    const int NL = 2, NE = 16;
    const uint32_t EXP_B = 4096u;
    const int total_exps = NL * NE;

    char tmpl[] = "/tmp/tripi_wait_next_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *buf = (uint8_t *)malloc(EXP_B);
    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)total_exps, sizeof(TriPiExpertDesc));
    CHECK(buf != NULL && descs != NULL, "alloc failed");
    for (int l = 0; l < NL; l++) {
        for (int e = 0; e < NE; e++) {
            int idx = l * NE + e;
            memset(buf, (uint8_t)((l * 41 + e * 11 + 7) & 0xFF), EXP_B);
            CHECK(pwrite(fd, buf, EXP_B, (off_t)idx * (off_t)EXP_B) == (ssize_t)EXP_B, "pwrite failed");
            descs[idx].fd_gate = fd;
            descs[idx].fd_up = -1;
            descs[idx].fd_down = -1;
            descs[idx].off_bundle = (uint64_t)idx * EXP_B;
            descs[idx].aligned_bytes = EXP_B;
            descs[idx].total_bytes = EXP_B;
            descs[idx].off_gate = 0;
            descs[idx].gate_bytes = EXP_B;
            descs[idx].crc32c = tripi_crc32c(0, buf, EXP_B);
            descs[idx].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
        }
    }
    free(buf);

    TriPiStreamConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.n_layers = NL;
    scfg.n_experts = NE;
    scfg.max_expert_bytes = EXP_B;
    scfg.cache_budget_bytes = 16ULL * EXP_B;
    scfg.staging_bytes = 8ULL * EXP_B;
    scfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    scfg.io_queue_depth = 8;
    scfg.verify_crc32c = 1;
    scfg.quarantine_pct = 0;

    TriPiStreamStore *st = tripi_stream_create(&scfg);
    CHECK(st != NULL, "stream create failed");
    CHECK(tripi_stream_set_descs(st, descs, total_exps) == 0, "set_descs failed");

    /* Run 4 completion-driven batches so recent_io_stall_frac window populates */
    for (int b = 0; b < 4; b++) {
        int layer = b / 2;
        int base_e = (b % 2) * 8;
        int32_t eids[8];
        for (int i = 0; i < 8; i++) eids[i] = base_e + i;
        TriPiExpertView views[8];
        int n_hits = 0;
        CHECK(tripi_stream_begin_batch(st, layer, eids, 8, 0, views, &n_hits) == 0, "begin_batch");

        uint8_t consumed[8] = {0};
        int n_done = 0;
        while (n_done < 8) {
            int ready_idx = -1;
            int wrc = tripi_stream_wait_next(st, views, consumed, 8, &ready_idx);
            CHECK(wrc == 0 && ready_idx >= 0 && ready_idx < 8,
                  "wait_next expected ready slot (wrc=%d idx=%d)", wrc, ready_idx);
            if (wrc != 0) break;
            CHECK(consumed[ready_idx] == 0, "slot %d returned twice", ready_idx);
            consumed[ready_idx] = 1;
            uint8_t exp = (uint8_t)((layer * 41 + eids[ready_idx] * 11 + 7) & 0xFF);
            CHECK(views[ready_idx].gate != NULL && views[ready_idx].gate[0] == exp &&
                  views[ready_idx].gate[EXP_B - 1u] == exp,
                  "wait_next payload mismatch at l=%d e=%d", layer, eids[ready_idx]);
            n_done++;
        }
        int extra_idx = -2;
        CHECK(tripi_stream_wait_next(st, views, consumed, 8, &extra_idx) == 1 && extra_idx == -1,
              "wait_next after all consumed must return 1");
        tripi_stream_release_batch(st, views, 8);
    }

    double sf = tripi_stream_recent_io_stall_frac(st);
    CHECK(sf >= 0.0 && sf <= 1.0, "wait_next must populate recent_io_stall_frac (got %.4f)", sf);
    tripi_stream_destroy(st);

    /* Error-drain check: corrupt CRC32C on (0, 5) and verify wait_next surfaces error + wait_batch drains */
    descs[5].crc32c ^= 0xDEADBEEFu;
    TriPiStreamStore *st_err = tripi_stream_create(&scfg);
    CHECK(st_err != NULL, "err store create failed");
    CHECK(tripi_stream_set_descs(st_err, descs, total_exps) == 0, "err set_descs failed");

    int32_t eids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    TriPiExpertView views[8];
    int n_hits = 0;
    CHECK(tripi_stream_begin_batch(st_err, 0, eids, 8, 0, views, &n_hits) == 0, "err begin_batch");
    uint8_t consumed[8] = {0};
    int saw_err = 0;
    for (int iter = 0; iter < 8; iter++) {
        int ready_idx = -1;
        int wrc = tripi_stream_wait_next(st_err, views, consumed, 8, &ready_idx);
        if (wrc < 0) {
            saw_err = 1;
            break;
        }
        if (wrc == 1) break;
        consumed[ready_idx] = 1;
    }
    CHECK(saw_err == 1, "wait_next must report CRC error on corrupted expert");
    /* Drain remaining in-flight reads before release */
    (void)tripi_stream_wait_batch(st_err, views, 8);
    tripi_stream_release_batch(st_err, views, 8);

    tripi_stream_destroy(st_err);
    free(descs);
    close(fd);
}

static void test_expire_prefetch_unsubmitted_preserves_demanded(void) {
    const int NL = 2, NE = 16;
    const uint32_t EXP_B = 4096u;
    const int total_exps = NL * NE;

    char tmpl[] = "/tmp/tripi_expire_pf_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *buf = (uint8_t *)malloc(EXP_B);
    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)total_exps, sizeof(TriPiExpertDesc));
    CHECK(buf != NULL && descs != NULL, "alloc failed");
    for (int l = 0; l < NL; l++) {
        for (int e = 0; e < NE; e++) {
            int idx = l * NE + e;
            memset(buf, (uint8_t)((l * 53 + e * 9 + 1) & 0xFF), EXP_B);
            CHECK(pwrite(fd, buf, EXP_B, (off_t)idx * (off_t)EXP_B) == (ssize_t)EXP_B, "pwrite failed");
            descs[idx].fd_gate = fd;
            descs[idx].fd_up = -1;
            descs[idx].fd_down = -1;
            descs[idx].off_bundle = (uint64_t)idx * EXP_B;
            descs[idx].aligned_bytes = EXP_B;
            descs[idx].total_bytes = EXP_B;
            descs[idx].off_gate = 0;
            descs[idx].gate_bytes = EXP_B;
            descs[idx].crc32c = tripi_crc32c(0, buf, EXP_B);
            descs[idx].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
        }
    }
    free(buf);

    TriPiStreamConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.n_layers = NL;
    scfg.n_experts = NE;
    scfg.max_expert_bytes = EXP_B;
    scfg.cache_budget_bytes = 24ULL * EXP_B;
    scfg.staging_bytes = 8ULL * EXP_B;
    scfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    scfg.io_queue_depth = 2;
    scfg.verify_crc32c = 1;
    scfg.quarantine_pct = 0;

    TriPiStreamStore *st = tripi_stream_create(&scfg);
    CHECK(st != NULL, "expire store create failed");
    CHECK(tripi_stream_set_descs(st, descs, total_exps) == 0, "set_descs failed");
    free(descs);

    int32_t pf_ids[12] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    int32_t keep_ids[2] = { 0, 1 };
    (void)tripi_stream_prefetch(st, 1, pf_ids, 12, 1);
    int n_exp = tripi_stream_expire_prefetch(st, 1, keep_ids, 2);
    CHECK(n_exp >= 0, "tripi_stream_expire_prefetch returned error %d", n_exp);

    /* Demanded kept experts must load cleanly with exact bytes */
    TriPiExpertView views[12];
    CHECK(tripi_stream_acquire_batch(st, 1, keep_ids, 2, 0, views) == 0, "acquire kept failed");
    for (int i = 0; i < 2; i++) {
        uint8_t exp = (uint8_t)((1 * 53 + keep_ids[i] * 9 + 1) & 0xFF);
        CHECK(views[i].gate != NULL && views[i].gate[0] == exp, "kept expert %d mismatch", keep_ids[i]);
    }
    tripi_stream_release_batch(st, views, 2);

    /* Expired experts must NOT remain stuck in SLOT_LOADING; re-acquiring them must succeed cleanly */
    CHECK(tripi_stream_acquire_batch(st, 1, pf_ids + 2, 10, 0, views) == 0, "acquire expired failed");
    for (int i = 0; i < 10; i++) {
        uint8_t exp = (uint8_t)((1 * 53 + pf_ids[i + 2] * 9 + 1) & 0xFF);
        CHECK(views[i].gate != NULL && views[i].gate[0] == exp, "re-acquired expert %d mismatch", pf_ids[i + 2]);
    }
    tripi_stream_release_batch(st, views, 10);

    /* R4 fast path when queue is empty must return 0 cleanly */
    CHECK(tripi_stream_expire_prefetch(st, 1, keep_ids, 2) == 0, "empty queue expire must return 0");

    /* R3 accounting check: prefetch_issued & prefetch_requested_bytes must reflect only non-expired items */
    TriPiStreamStats ss;
    tripi_stream_get_stats(st, &ss);
    CHECK(ss.prefetch_requested_bytes == ss.prefetch_issued * (uint64_t)EXP_B,
          "prefetch_requested_bytes (%llu) must stay synchronized with non-expired prefetch_issued (%llu * %u)",
          (unsigned long long)ss.prefetch_requested_bytes,
          (unsigned long long)ss.prefetch_issued, EXP_B);

    tripi_stream_destroy(st);
    close(fd);
}

static void test_wait_ready_batched_drain_and_error(void) {
    const int NL = 2, NE = 16;
    const uint32_t EXP_B = 4096u;
    const int total_exps = NL * NE;

    char tmpl[] = "/tmp/tripi_wait_ready_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *buf = (uint8_t *)malloc(EXP_B);
    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)total_exps, sizeof(TriPiExpertDesc));
    CHECK(buf != NULL && descs != NULL, "alloc failed");
    for (int l = 0; l < NL; l++) {
        for (int e = 0; e < NE; e++) {
            int idx = l * NE + e;
            memset(buf, (uint8_t)((l * 29 + e * 13 + 3) & 0xFF), EXP_B);
            CHECK(pwrite(fd, buf, EXP_B, (off_t)idx * (off_t)EXP_B) == (ssize_t)EXP_B, "pwrite failed");
            descs[idx].fd_gate = fd;
            descs[idx].fd_up = -1;
            descs[idx].fd_down = -1;
            descs[idx].off_bundle = (uint64_t)idx * EXP_B;
            descs[idx].aligned_bytes = EXP_B;
            descs[idx].total_bytes = EXP_B;
            descs[idx].off_gate = 0;
            descs[idx].gate_bytes = EXP_B;
            descs[idx].crc32c = tripi_crc32c(0, buf, EXP_B);
            descs[idx].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
        }
    }
    free(buf);

    TriPiStreamConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.n_layers = NL;
    scfg.n_experts = NE;
    scfg.max_expert_bytes = EXP_B;
    scfg.cache_budget_bytes = 16ULL * EXP_B;
    scfg.staging_bytes = 8ULL * EXP_B;
    scfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    scfg.io_queue_depth = 8;
    scfg.verify_crc32c = 1;
    scfg.quarantine_pct = 0;

    TriPiStreamStore *st = tripi_stream_create(&scfg);
    CHECK(st != NULL, "wait_ready store create failed");
    CHECK(tripi_stream_set_descs(st, descs, total_exps) == 0, "set_descs failed");

    for (int b = 0; b < 4; b++) {
        int layer = b / 2;
        int base_e = (b % 2) * 8;
        int32_t eids[8];
        for (int i = 0; i < 8; i++) eids[i] = base_e + i;
        TriPiExpertView views[8];
        int n_hits = 0;
        CHECK(tripi_stream_begin_batch(st, layer, eids, 8, 0, views, &n_hits) == 0, "begin_batch");

        uint8_t consumed[8] = {0};
        int n_done = 0;
        while (n_done < 8) {
            uint8_t rmask[8] = {0};
            int n_ready = 0;
            int wrc = tripi_stream_wait_ready(st, views, consumed, 8, rmask, &n_ready);
            CHECK(wrc == 0 && n_ready >= 1 && n_ready <= 8 - n_done,
                  "wait_ready expected >=1 ready (wrc=%d n_ready=%d)", wrc, n_ready);
            if (wrc != 0) break;
            int counted = 0;
            for (int i = 0; i < 8; i++) {
                if (!rmask[i]) continue;
                CHECK(consumed[i] == 0, "slot %d returned twice", i);
                consumed[i] = 1;
                counted++;
                uint8_t exp = (uint8_t)((layer * 29 + eids[i] * 13 + 3) & 0xFF);
                CHECK(views[i].gate != NULL && views[i].gate[0] == exp && views[i].gate[EXP_B - 1u] == exp,
                      "wait_ready payload mismatch at l=%d e=%d", layer, eids[i]);
            }
            CHECK(counted == n_ready, "mask count %d != n_ready %d", counted, n_ready);
            n_done += n_ready;
        }
        uint8_t rmask[8] = {0};
        int extra_n = -1;
        CHECK(tripi_stream_wait_ready(st, views, consumed, 8, rmask, &extra_n) == 1 && extra_n == 0,
              "wait_ready after all consumed must return 1");
        tripi_stream_release_batch(st, views, 8);
    }

    double sf = tripi_stream_recent_io_stall_frac(st);
    CHECK(sf >= 0.0 && sf <= 1.0, "wait_ready must populate recent_io_stall_frac (got %.4f)", sf);
    tripi_stream_destroy(st);

    /* Error propagation & clean drain check */
    descs[3].crc32c ^= 0x12345678u;
    TriPiStreamStore *st_err = tripi_stream_create(&scfg);
    CHECK(st_err != NULL, "err store create failed");
    CHECK(tripi_stream_set_descs(st_err, descs, total_exps) == 0, "err set_descs failed");

    int32_t eids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    TriPiExpertView views[8];
    int n_hits = 0;
    CHECK(tripi_stream_begin_batch(st_err, 0, eids, 8, 0, views, &n_hits) == 0, "err begin_batch");
    uint8_t consumed[8] = {0};
    int saw_err = 0;
    for (int iter = 0; iter < 8; iter++) {
        uint8_t rmask[8] = {0};
        int n_ready = 0;
        int wrc = tripi_stream_wait_ready(st_err, views, consumed, 8, rmask, &n_ready);
        if (wrc < 0) { saw_err = 1; break; }
        if (wrc == 1) break;
        for (int i = 0; i < 8; i++) if (rmask[i]) consumed[i] = 1;
    }
    CHECK(saw_err == 1, "wait_ready must surface CRC error on corrupted expert");
    (void)tripi_stream_wait_batch(st_err, views, 8);
    tripi_stream_release_batch(st_err, views, 8);

    tripi_stream_destroy(st_err);
    free(descs);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 21. Concurrent PLE foreground fetch + background prewarm (TSan + ASan)
 * ---------------------------------------------------------------------------- */
typedef struct {
    TriPiStreamStore *st;
    uint32_t row_bytes;
    uint32_t n_rows;
    int tid;
    int iters;
    int failed;
} PleConcReaderArg;

static void *ple_conc_reader_worker(void *arg) {
    PleConcReaderArg *a = (PleConcReaderArg *)arg;
    const int batch_n = 16;
    uint32_t ids[16];
    uint8_t *out = (uint8_t *)malloc((size_t)batch_n * a->row_bytes);
    if (!out) {
        a->failed = 1;
        return NULL;
    }
    for (int it = 0; it < a->iters; it++) {
        for (int i = 0; i < batch_n; i++) {
            ids[i] = (uint32_t)((it * 13 + a->tid * 29 + i * 7) % (int)a->n_rows);
        }
        ids[batch_n - 1] = ids[0]; /* duplicate row in batch */
        if (tripi_stream_ple_fetch_raw(a->st, ids, batch_n, out) != 0) {
            a->failed = 1;
            break;
        }
        for (int i = 0; i < batch_n; i++) {
            const uint8_t *got = out + (size_t)i * a->row_bytes;
            uint32_t r = ids[i];
            uint8_t exp0 = (uint8_t)((r * 37u + 5u) & 0xFFu);
            uint8_t exp_last = (uint8_t)((r * 37u + (a->row_bytes - 1u) * 11u + 5u) & 0xFFu);
            if (got[0] != exp0 || got[a->row_bytes - 1u] != exp_last) {
                a->failed = 2;
                break;
            }
        }
        if (a->failed) break;
    }
    free(out);
    return NULL;
}

static void test_ple_concurrent_fetch_and_prewarm(void) {
    const uint32_t ROW_B = 128u;
    const uint32_t N_ROWS = 512u;
    char tmpl[] = "/tmp/tripi_ple_conc_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *row = (uint8_t *)malloc(ROW_B);
    CHECK(row != NULL, "malloc failed");
    for (uint32_t r = 0; r < N_ROWS; r++) {
        for (uint32_t b = 0; b < ROW_B; b++) {
            row[b] = (uint8_t)((r * 37u + b * 11u + 5u) & 0xFFu);
        }
        CHECK(pwrite(fd, row, ROW_B, (off_t)r * (off_t)ROW_B) == (ssize_t)ROW_B, "pwrite failed");
    }
    free(row);

    size_t map_sz = (size_t)N_ROWS * ROW_B;
    void *map = mmap(NULL, map_sz, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED, "mmap failed");

    TriPiStreamConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ple_cache_bytes = 64ULL * (ROW_B + 8u);
    cfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    TriPiStreamStore *st = tripi_stream_create(&cfg);
    CHECK(st != NULL, "ple store create failed");
    CHECK(tripi_stream_ple_init(st, fd, 0, ROW_B, N_ROWS, 0) == 0, "ple_init failed");
    CHECK(tripi_stream_ple_bind_mmap(st, map, (uint64_t)map_sz) == 0, "bind_mmap failed");
    CHECK(tripi_stream_ple_apply_prewarm(st, 1, N_ROWS) == 0, "apply_prewarm failed");

    pthread_t th[3];
    PleConcReaderArg args[3];
    for (int t = 0; t < 3; t++) {
        args[t].st = st;
        args[t].row_bytes = ROW_B;
        args[t].n_rows = N_ROWS;
        args[t].tid = t;
        args[t].iters = 40;
        args[t].failed = 0;
        CHECK(pthread_create(&th[t], NULL, ple_conc_reader_worker, &args[t]) == 0, "pthread_create failed");
    }
    for (int t = 0; t < 3; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].failed == 0, "concurrent reader %d failed (code=%d)", t, args[t].failed);
    }

    tripi_stream_destroy(st);
    munmap(map, map_sz);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 22. PLE io_uring failure fallback under concurrency + recovery on reinit
 * ---------------------------------------------------------------------------- */
typedef struct {
    TriPiStreamStore *st;
    uint32_t row_bytes;
    int expect_err;
    int failed;
} PleErrConcArg;

static void *ple_err_conc_worker(void *arg) {
    PleErrConcArg *a = (PleErrConcArg *)arg;
    uint32_t ids[4] = { 0, 1, 2, 3 };
    uint8_t *out = (uint8_t *)calloc(4, a->row_bytes);
    if (!out) { a->failed = 1; return NULL; }
    for (int i = 0; i < 12; i++) {
        int rc = tripi_stream_ple_fetch_raw(a->st, ids, 4, out);
        if (a->expect_err) {
            if (rc >= 0) { a->failed = 2; break; }
        } else {
            if (rc != 0) { a->failed = 3; break; }
            for (int j = 0; j < 4; j++) {
                uint8_t exp = (uint8_t)((ids[j] * 19u + 7u) & 0xFFu);
                if (out[(size_t)j * a->row_bytes] != exp) { a->failed = 4; break; }
            }
            if (a->failed) break;
        }
    }
    free(out);
    return NULL;
}

static void test_ple_uring_failure_fallback_under_concurrency(void) {
    const uint32_t ROW_B = 256u;
    const uint32_t N_ROWS = 16u;
    char tmpl[] = "/tmp/tripi_ple_err_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t buf[256];
    for (uint32_t r = 0; r < N_ROWS; r++) {
        memset(buf, (int)((r * 19u + 7u) & 0xFFu), ROW_B);
        CHECK(pwrite(fd, buf, ROW_B, (off_t)r * (off_t)ROW_B) == (ssize_t)ROW_B, "pwrite failed");
    }

    int bad_fd = dup(fd);
    CHECK(bad_fd >= 0, "dup failed");

    TriPiStreamConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ple_cache_bytes = 0; /* bypass cache so every fetch hits I/O path */
    cfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    TriPiStreamStore *st = tripi_stream_create(&cfg);
    CHECK(st != NULL, "store create failed");
    CHECK(tripi_stream_ple_init(st, bad_fd, 0, ROW_B, N_ROWS, 0) == 0, "ple_init(bad_fd) failed");
    close(bad_fd); /* close AFTER ple_init so io_uring_queue_init cannot reuse bad_fd */

    pthread_t th[4];
    PleErrConcArg args[4];
    for (int t = 0; t < 4; t++) {
        args[t].st = st;
        args[t].row_bytes = ROW_B;
        args[t].expect_err = 1;
        args[t].failed = 0;
        CHECK(pthread_create(&th[t], NULL, ple_err_conc_worker, &args[t]) == 0, "pthread_create failed");
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].failed == 0, "error fallback worker %d failed (code=%d)", t, args[t].failed);
    }

    /* Reinit onto valid fd and verify concurrent fetches recover cleanly */
    CHECK(tripi_stream_ple_init(st, fd, 0, ROW_B, N_ROWS, 0) == 0, "ple_init(valid_fd) failed");
    for (int t = 0; t < 4; t++) {
        args[t].expect_err = 0;
        args[t].failed = 0;
        CHECK(pthread_create(&th[t], NULL, ple_err_conc_worker, &args[t]) == 0, "pthread_create failed");
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].failed == 0, "recovery worker %d failed (code=%d)", t, args[t].failed);
    }

    tripi_stream_destroy(st);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 23. PLE reinit (including nb==0 clearing), rebind, and destroy cycles
 * ---------------------------------------------------------------------------- */
static void test_ple_reinit_rebind_destroy_cycles(void) {
    char tmpl[] = "/tmp/tripi_ple_reinit_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    const size_t file_sz = 64u * 4096u;
    uint8_t *data = (uint8_t *)malloc(file_sz);
    CHECK(data != NULL, "malloc failed");
    for (size_t i = 0; i < file_sz; i++) data[i] = (uint8_t)((i * 13u + 1u) & 0xFFu);
    CHECK(pwrite(fd, data, file_sz, 0) == (ssize_t)file_sz, "pwrite failed");

    void *map = mmap(NULL, file_sz, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED, "mmap failed");

    TriPiStreamConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ple_cache_bytes = 2048u; /* enough for 64B rows, too small for 4096B rows (nb == 0) */
    cfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    TriPiStreamStore *st = tripi_stream_create(&cfg);
    CHECK(st != NULL, "store create failed");

    /* Cycle 1: small rows (nb > 0) + active prewarm */
    CHECK(tripi_stream_ple_init(st, fd, 0, 64u, 256u, 0) == 0, "init small failed");
    CHECK(tripi_stream_ple_bind_mmap(st, map, (uint64_t)file_sz) == 0, "bind failed");
    CHECK(tripi_stream_ple_apply_prewarm(st, 1, 256u) == 0, "prewarm failed");

    /* Cycle 2: reinit directly while prewarm active into nb == 0 (row_bytes > budget) */
    CHECK(tripi_stream_ple_init(st, fd, 0, 4096u, 32u, 0) == 0, "reinit nb==0 failed");
    uint32_t ids2[4] = { 0, 3, 7, 15 };
    uint8_t *out4k = (uint8_t *)malloc(4u * 4096u);
    CHECK(out4k != NULL, "malloc out4k failed");
    CHECK(tripi_stream_ple_prefetch(st, ids2, 4) == 0, "prefetch with nb==0 must no-op cleanly");
    CHECK(tripi_stream_ple_fetch_raw(st, ids2, 4, out4k) == 0, "fetch with nb==0 failed");
    for (int i = 0; i < 4; i++) {
        CHECK(memcmp(out4k + (size_t)i * 4096u, data + (size_t)ids2[i] * 4096u, 4096u) == 0,
              "nb==0 fetch mismatch at %d", i);
    }
    free(out4k);

    /* Cycle 3: reinit back to small rows, rebind NULL/unaligned, destroy while prewarm active */
    CHECK(tripi_stream_ple_init(st, fd, 128u, 64u, 128u, 0) == 0, "reinit small2 failed");
    CHECK(tripi_stream_ple_bind_mmap(st, NULL, 0) == 0, "unbind mmap failed");
    CHECK(tripi_stream_ple_bind_mmap(st, (const uint8_t *)map + 128u, (uint64_t)(file_sz - 128u)) == 0,
          "rebind offset mmap failed");
    CHECK(tripi_stream_ple_apply_prewarm(st, 1, 128u) == 0, "prewarm2 failed");

    uint8_t out64[4 * 64];
    CHECK(tripi_stream_ple_fetch_raw(st, ids2, 4, out64) == 0, "fetch after reinit failed");
    for (int i = 0; i < 4; i++) {
        CHECK(memcmp(out64 + (size_t)i * 64u, data + 128u + (size_t)ids2[i] * 64u, 64u) == 0,
              "reinit offset fetch mismatch at %d", i);
    }

    tripi_stream_destroy(st);
    munmap(map, file_sz);
    free(data);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 24. PLE O_DIRECT rows > 8192B, unaligned offsets, short-at-EOF, and >bounce_cap
 * ---------------------------------------------------------------------------- */
static void test_ple_o_direct_large_rows_unaligned_and_eof(void) {
    /* Part A: row_bytes = 20000 (> 8192B, slot_stride = 24576 -> max_batch = 42 < 64),
     * unaligned file_off = 513, N_ROWS = 75 -> non-4K-aligned EOF, fetch 70 unique rows (>64 & >max_batch). */
    const uint32_t ROW_B = 20000u;
    const uint64_t FILE_OFF = 513u;
    const uint32_t N_ROWS = 75u;
    const size_t total_sz = (size_t)FILE_OFF + (size_t)N_ROWS * ROW_B;

    char tmpl[] = "/tmp/tripi_ple_odirect_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *file_buf = (uint8_t *)malloc(total_sz);
    CHECK(file_buf != NULL, "malloc file_buf failed");
    memset(file_buf, 0xA5, (size_t)FILE_OFF);
    for (uint32_t r = 0; r < N_ROWS; r++) {
        uint8_t *dst = file_buf + FILE_OFF + (size_t)r * ROW_B;
        for (uint32_t b = 0; b < ROW_B; b++) {
            dst[b] = (uint8_t)((r * 43u + b * 3u + 17u) & 0xFFu);
        }
    }
    CHECK(pwrite(fd, file_buf, total_sz, 0) == (ssize_t)total_sz, "pwrite failed");

    TriPiStreamConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ple_cache_bytes = 0; /* force every row through direct-I/O bounce path */
    cfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    TriPiStreamStore *st = tripi_stream_create(&cfg);
    CHECK(st != NULL, "store create failed");
    CHECK(tripi_stream_ple_init(st, fd, FILE_OFF, ROW_B, N_ROWS, 1) == 0, "ple_init o_direct failed");

    /* Fetch 72 rows (70 unique including final row N_ROWS-1 at unaligned EOF + 2 duplicates) */
    uint32_t ids[72];
    for (int i = 0; i < 69; i++) ids[i] = (uint32_t)((i * 7 + 1) % (int)(N_ROWS - 1));
    ids[69] = N_ROWS - 1u; /* exact EOF row */
    ids[70] = N_ROWS - 1u; /* duplicate EOF row */
    ids[71] = ids[0];

    uint8_t *out = (uint8_t *)calloc(72u, ROW_B);
    CHECK(out != NULL, "calloc out failed");
    CHECK(tripi_stream_ple_fetch_raw(st, ids, 72, out) == 0,
          "O_DIRECT large-row unaligned+EOF fetch failed");
    for (int i = 0; i < 72; i++) {
        const uint8_t *exp = file_buf + FILE_OFF + (size_t)ids[i] * ROW_B;
        const uint8_t *got = out + (size_t)i * ROW_B;
        CHECK(memcmp(got, exp, ROW_B) == 0,
              "O_DIRECT large-row mismatch at idx=%d row=%u", i, ids[i]);
    }
    free(out);
    free(file_buf);
    close(fd);

    /* Part B: row_bytes > bounce_cap (1 MiB + 4096 = 1052672B) with use_o_direct = 1 and unaligned EOF.
     * Must cleanly fall back to exact_pread_aligned without overflowing bounce or issuing unaligned uring. */
    const uint32_t HUGE_RB = 1024u * 1024u + 4096u;
    const uint64_t HUGE_OFF = 123u;
    const uint32_t HUGE_N = 3u;
    const size_t huge_sz = (size_t)HUGE_OFF + (size_t)HUGE_N * HUGE_RB;

    char tmpl2[] = "/tmp/tripi_ple_huge_XXXXXX";
    int fd2 = mkstemp(tmpl2);
    CHECK(fd2 >= 0, "mkstemp2 failed");
    unlink(tmpl2);

    uint8_t *hrow = (uint8_t *)malloc(HUGE_RB);
    CHECK(hrow != NULL, "malloc hrow failed");
    uint8_t pad[123];
    memset(pad, 0x5A, sizeof(pad));
    CHECK(pwrite(fd2, pad, sizeof(pad), 0) == (ssize_t)sizeof(pad), "pwrite pad failed");
    for (uint32_t r = 0; r < HUGE_N; r++) {
        memset(hrow, (int)(0x30u + r), HUGE_RB);
        hrow[0] = (uint8_t)(0xA0u + r);
        hrow[HUGE_RB - 1u] = (uint8_t)(0xB0u + r);
        CHECK(pwrite(fd2, hrow, HUGE_RB, (off_t)(HUGE_OFF + (uint64_t)r * HUGE_RB)) == (ssize_t)HUGE_RB,
              "pwrite huge row failed");
    }
    free(hrow);

    CHECK(tripi_stream_ple_init(st, fd2, HUGE_OFF, HUGE_RB, HUGE_N, 1) == 0, "ple_init huge o_direct failed");
    uint32_t hids[3] = { 2, 0, 1 };
    uint8_t *hout = (uint8_t *)calloc(3u, HUGE_RB);
    CHECK(hout != NULL, "calloc hout failed");
    CHECK(tripi_stream_ple_fetch_raw(st, hids, 3, hout) == 0, "huge O_DIRECT fallback fetch failed");
    for (int i = 0; i < 3; i++) {
        const uint8_t *got = hout + (size_t)i * HUGE_RB;
        uint32_t r = hids[i];
        CHECK(got[0] == (uint8_t)(0xA0u + r) &&
              got[HUGE_RB / 2u] == (uint8_t)(0x30u + r) &&
              got[HUGE_RB - 1u] == (uint8_t)(0xB0u + r),
              "huge O_DIRECT payload mismatch at idx=%d row=%u", i, r);
    }
    free(hout);
    tripi_stream_destroy(st);
    close(fd2);
    (void)huge_sz;
}

/* ----------------------------------------------------------------------------
 * 25. Patch 9: MADV_POPULATE_READ modes (0/1/2), chunking, unaligned end,
 *     prewarm_rows clamping, O_DIRECT skip, resident exclusion, and 312B ABI
 * ---------------------------------------------------------------------------- */
static void test_ple_prewarm_modes_and_unaligned_end(void) {
    CHECK(sizeof(TriPiStreamStats) == 312u, "TriPiStreamStats ABI must remain 312 bytes");

    /* Verify is_resident_mode == 1 exclusion from auto-prewarm (normal and forced) */
    TriPiPlePolicyInput pin;
    TriPiPlePolicyDecision dec;
    memset(&pin, 0, sizeof(pin));
    pin.model_kind = TRIPI_STREAM_MODEL_QWEN4;
    pin.is_resident_mode = 1;
    pin.ple_table_bytes = 512ULL * 1024ULL * 1024ULL;
    pin.ple_row_bytes = 2048u;
    pin.requested_cache_bytes = 64ULL * 1024ULL * 1024ULL;
    pin.available_ram_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    pin.expected_ple_io_stall_frac = 0.25; /* high stall, but resident mode must still skip prewarm */
    pin.force_enable = 1;
    tripi_stream_policy_recommend_ple(&pin, &dec);
    CHECK(dec.admit_prewarm == 0 && dec.prewarm_rows == 0,
          "resident mode must exclude auto-prewarm even when forced");
    pin.force_enable = 0;
    tripi_stream_policy_recommend_ple(&pin, &dec);
    CHECK(dec.admit_prewarm == 0 && dec.prewarm_rows == 0,
          "resident mode must exclude auto-prewarm");

    /* Unaligned-start & unaligned-end mapping spanning 3 pages */
    long pgsz_l = sysconf(_SC_PAGESIZE);
    size_t pgsz = (pgsz_l > 0) ? (size_t)pgsz_l : 4096u;
    const uint32_t ROW_B = 512u;
    const uint32_t N_ROWS = (uint32_t)((pgsz + 1024u) / ROW_B);
    const size_t lead_off = pgsz - 37u; /* starts 37 bytes before page 1 */
    const size_t file_sz = lead_off + (size_t)N_ROWS * ROW_B; /* ends mid-page */

    char tmpl[] = "/tmp/tripi_ple_madv_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    unlink(tmpl);

    uint8_t *file_buf = (uint8_t *)malloc(file_sz);
    CHECK(file_buf != NULL, "malloc failed");
    memset(file_buf, 0xCC, lead_off);
    for (uint32_t r = 0; r < N_ROWS; r++) {
        memset(file_buf + lead_off + (size_t)r * ROW_B, (int)((r * 17u + 9u) & 0xFFu), ROW_B);
    }
    CHECK(pwrite(fd, file_buf, file_sz, 0) == (ssize_t)file_sz, "pwrite failed");

    void *map = mmap(NULL, file_sz, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED, "mmap failed");

    const char *modes[3] = { "0", "1", "2" };
    for (int m = 0; m < 3; m++) {
        setenv("TRIPI_PLE_PREWARM_MODE", modes[m], 1);
        setenv("TRIPI_PLE_PREWARM_CHUNK_MB", "1", 1);

        TriPiStreamConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.ple_cache_bytes = 32ULL * (ROW_B + 8u);
        cfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
        TriPiStreamStore *st = tripi_stream_create(&cfg);
        CHECK(st != NULL, "store create failed for mode %s", modes[m]);
        CHECK(tripi_stream_ple_init(st, fd, (uint64_t)lead_off, ROW_B, N_ROWS, 0) == 0,
              "ple_init failed for mode %s", modes[m]);
        CHECK(tripi_stream_ple_bind_mmap(st, (const uint8_t *)map + lead_off, (uint64_t)N_ROWS * ROW_B) == 0,
              "bind_mmap unaligned failed for mode %s", modes[m]);
        /* Intentionally pass prewarm_rows >> N_ROWS to verify clamping against ps->n_rows */
        CHECK(tripi_stream_ple_apply_prewarm(st, 1, N_ROWS + 50000u) == 0,
              "apply_prewarm clamped failed for mode %s", modes[m]);

        uint32_t ids[4] = { 0, N_ROWS / 2u, N_ROWS - 1u, 1 };
        uint8_t out[4 * 512];
        CHECK(tripi_stream_ple_fetch_raw(st, ids, 4, out) == 0,
              "fetch failed in prewarm mode %s", modes[m]);
        for (int i = 0; i < 4; i++) {
            CHECK(memcmp(out + (size_t)i * ROW_B,
                         file_buf + lead_off + (size_t)ids[i] * ROW_B, ROW_B) == 0,
                  "payload mismatch in prewarm mode %s at %d", modes[m], i);
        }
        /* Join prewarm worker before changing env vars */
        tripi_stream_destroy(st);
    }

    /* Also verify O_DIRECT skips page-cache population cleanly during prewarm */
    setenv("TRIPI_PLE_PREWARM_MODE", "1", 1);
    TriPiStreamConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ple_cache_bytes = 32ULL * (ROW_B + 8u);
    cfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    TriPiStreamStore *st_od = tripi_stream_create(&cfg);
    CHECK(st_od != NULL, "store create failed for o_direct prewarm");
    CHECK(tripi_stream_ple_init(st_od, fd, (uint64_t)lead_off, ROW_B, N_ROWS, 1) == 0, "ple_init od failed");
    CHECK(tripi_stream_ple_bind_mmap(st_od, (const uint8_t *)map + lead_off, (uint64_t)N_ROWS * ROW_B) == 0,
          "bind_mmap od failed");
    CHECK(tripi_stream_ple_apply_prewarm(st_od, 1, N_ROWS) == 0, "apply_prewarm od failed");
    uint32_t ids_od[2] = { 0, N_ROWS - 1u };
    uint8_t out_od[2 * 512];
    CHECK(tripi_stream_ple_fetch_raw(st_od, ids_od, 2, out_od) == 0, "fetch od after prewarm failed");
    for (int i = 0; i < 2; i++) {
        CHECK(memcmp(out_od + (size_t)i * ROW_B,
                     file_buf + lead_off + (size_t)ids_od[i] * ROW_B, ROW_B) == 0,
              "od payload mismatch at %d", i);
    }
    tripi_stream_destroy(st_od);

    unsetenv("TRIPI_PLE_PREWARM_MODE");
    unsetenv("TRIPI_PLE_PREWARM_CHUNK_MB");

    munmap(map, file_sz);
    free(file_buf);
    close(fd);
}

/* ----------------------------------------------------------------------------
 * 26. C6(a,b,c): MMAP_MADVISE expert-ID & mmap bounds checks, O_DIRECT
 *     short-read/EOF deterministic error (no -EINVAL), and io_uring error drain
 * ---------------------------------------------------------------------------- */
static void test_c6_mmap_bounds_odirect_short_read_and_uring_error(void) {
    /* C6(a): MMAP_MADVISE expert-ID bounds & off_bundle + aligned_bytes <= mmap_size */
    {
        const size_t MAP_SZ = 8192u;
        char tmpl[] = "/tmp/tripi_c6_mmap_XXXXXX";
        int fd = mkstemp(tmpl);
        CHECK(fd >= 0, "C6a: mkstemp failed");
        unlink(tmpl);

        uint8_t page_data[8192];
        memset(page_data, 0x3C, 4096u);
        memset(page_data + 4096u, 0x5A, 4096u);
        CHECK(pwrite(fd, page_data, MAP_SZ, 0) == (ssize_t)MAP_SZ, "C6a: pwrite failed");

        TriPiStreamConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.n_layers           = 1;
        cfg.n_experts          = 2;
        cfg.max_expert_bytes   = 4096u;
        cfg.cache_budget_bytes = 8192u;
        cfg.staging_bytes      = 8192u;
        cfg.io_backend         = TRIPI_STREAM_IO_MMAP_MADVISE;
        cfg.mmap_fd            = fd;
        cfg.mmap_file_size     = MAP_SZ;
        TriPiStreamStore *st = tripi_stream_create(&cfg);
        CHECK(st != NULL, "C6a: create MMAP_MADVISE store failed");

        TriPiExpertDesc descs[2];
        memset(descs, 0, sizeof(descs));
        /* Expert 0: valid inside [0..8192) */
        descs[0].fd_gate = fd; descs[0].fd_up = -1; descs[0].fd_down = -1;
        descs[0].off_bundle = 0u; descs[0].aligned_bytes = 4096u; descs[0].total_bytes = 4096u;
        descs[0].off_gate = 0u; descs[0].gate_bytes = 4096u;
        descs[0].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
        /* Expert 1: OOB off_bundle + aligned_bytes > mmap_size (8192 + 4096 > 8192) */
        descs[1] = descs[0];
        descs[1].off_bundle = 8192u;
        CHECK(tripi_stream_set_descs(st, descs, 2) == 0, "C6a: set_descs failed");

        TriPiExpertView views[2];
        int n_hits = 0;
        int32_t bad_neg = -1, bad_hi = 2, oob_exp = 1, ok_exp = 0, l0 = 0;
        CHECK(tripi_stream_begin_batch(st, 0, &bad_neg, 1, 0, views, &n_hits) == -EINVAL,
              "C6a: MMAP_MADVISE must reject negative expert ID");
        CHECK(tripi_stream_begin_batch(st, 0, &bad_hi, 1, 0, views, &n_hits) == -EINVAL,
              "C6a: MMAP_MADVISE must reject expert ID >= n_experts");
        CHECK(tripi_stream_begin_batch(st, 0, &oob_exp, 1, 0, views, &n_hits) == -EINVAL,
              "C6a: MMAP_MADVISE must reject OOB off_bundle + aligned_bytes > mmap_size");

        /* Prefetch/prewarm with OOB desc must not crash or issue OOB madvise */
        tripi_stream_prefetch(st, 0, &oob_exp, 1, 0);
        tripi_stream_prewarm(st, &l0, &oob_exp, 1);

        CHECK(tripi_stream_begin_batch(st, 0, &ok_exp, 1, 0, views, &n_hits) == 0 && n_hits == 1,
              "C6a: valid MMAP_MADVISE expert succeeds");
        CHECK(views[0].gate != NULL && views[0].gate[0] == 0x3Cu && views[0].gate[4095] == 0x3Cu,
              "C6a: valid MMAP_MADVISE payload exact");
        tripi_stream_release_batch(st, views, 1);

        tripi_stream_destroy(st);
        close(fd);
    }

    /* C6(b) & C6(c): O_DIRECT & io_uring short-read/EOF returns -EIO (never -EINVAL, never hangs) */
    {
        char tmpl[] = "/tmp/tripi_c6_short_XXXXXX";
        int fd = mkstemp(tmpl);
        CHECK(fd >= 0, "C6bc: mkstemp failed");

        uint8_t data[6144];
        memset(data, 0x77, 4096u);
        memset(data + 4096u, 0x99, 2048u);
        CHECK(pwrite(fd, data, sizeof(data), 0) == (ssize_t)sizeof(data), "C6bc: pwrite 6KiB failed");

        /* Try opening with O_DIRECT; fall back gracefully if filesystem (e.g. tmpfs) rejects O_DIRECT */
        int io_fd = open(tmpl, O_RDONLY | O_DIRECT);
        if (io_fd < 0) io_fd = open(tmpl, O_RDONLY);
        unlink(tmpl);
        CHECK(io_fd >= 0, "C6bc: reopen fd failed");

        const int backends[2] = { TRIPI_STREAM_IO_PREAD_DIRECT, TRIPI_STREAM_IO_URING_DIRECT };
        for (int bi = 0; bi < 2; bi++) {
            TriPiStreamConfig cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.n_layers           = 1;
            cfg.n_experts          = 3;
            cfg.max_expert_bytes   = 8192u;
            cfg.cache_budget_bytes = 32768u;
            cfg.staging_bytes      = 32768u;
            cfg.io_backend         = backends[bi];
            cfg.io_queue_depth     = 4;
            cfg.verify_crc32c      = 1;

            TriPiStreamStore *st = tripi_stream_create(&cfg);
            CHECK(st != NULL, "C6bc: store create failed for backend %d", backends[bi]);

            TriPiExpertDesc descs[3];
            memset(descs, 0, sizeof(descs));
            /* Expert 0: valid 4 KiB read inside 6 KiB file */
            descs[0].fd_gate = io_fd; descs[0].fd_up = -1; descs[0].fd_down = -1;
            descs[0].off_bundle = 0u; descs[0].aligned_bytes = 4096u; descs[0].total_bytes = 4096u;
            descs[0].off_gate = 0u; descs[0].gate_bytes = 4096u;
            descs[0].crc32c = tripi_crc32c(0, data, 4096u);
            descs[0].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
            /* Expert 1: 8 KiB read against 6 KiB file -> guaranteed short read / EOF */
            descs[1].fd_gate = io_fd; descs[1].fd_up = -1; descs[1].fd_down = -1;
            descs[1].off_bundle = 0u; descs[1].aligned_bytes = 8192u; descs[1].total_bytes = 8192u;
            descs[1].off_gate = 0u; descs[1].gate_bytes = 8192u;
            descs[1].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
            /* Expert 2: invalid fd -> I/O error without hanging waiters */
            descs[2] = descs[0];
            descs[2].fd_gate = -1;

            CHECK(tripi_stream_set_descs(st, descs, 3) == 0, "C6bc: set_descs failed");

            int32_t e_ok = 0, e_short = 1, e_badfd = 2;
            TriPiExpertView view;
            CHECK(tripi_stream_acquire_batch(st, 0, &e_ok, 1, 0, &view) == 0 &&
                  view.gate != NULL && view.gate[0] == 0x77u && view.gate[4095] == 0x77u,
                  "C6bc: valid 4K read succeeds on backend %d", backends[bi]);
            tripi_stream_release_batch(st, &view, 1);

            int rc_short = tripi_stream_acquire_batch(st, 0, &e_short, 1, 0, &view);
            CHECK(rc_short == -EIO,
                  "C6bc: truncated short-read must return -EIO (got %d on backend %d)",
                  rc_short, backends[bi]);
            tripi_stream_release_batch(st, &view, 1);

            int rc_badfd = tripi_stream_acquire_batch(st, 0, &e_badfd, 1, 0, &view);
            CHECK(rc_badfd < 0,
                  "C6bc: invalid fd fails cleanly without hanging (got %d on backend %d)",
                  rc_badfd, backends[bi]);
            tripi_stream_release_batch(st, &view, 1);

            tripi_stream_destroy(st);
        }
        close(io_fd);
        close(fd);
    }
}

/* ----------------------------------------------------------------------------
 * 27. M2: Concurrent io_uring error fallback & teardown stress (ASan + TSan)
 * ---------------------------------------------------------------------------- */
typedef struct {
    TriPiStreamStore *st;
    int               tid;
    int               ok_reads;
    int               err_reads;
    int               mismatches;
} M2UringWorkerArg;

static void *m2_uring_reader_thread(void *arg) {
    M2UringWorkerArg *a = (M2UringWorkerArg *)arg;
    for (int iter = 0; iter < 32; iter++) {
        /* Mix valid experts (0..3), short-read expert (4), invalid-fd expert (5) */
        int32_t eids[2] = { (a->tid + iter) % 4, (iter % 3 == 0) ? 5 : ((iter % 3 == 1) ? 4 : ((a->tid + iter + 1) % 4)) };
        int32_t pf_id = (a->tid + iter + 2) % 4;
        tripi_stream_prefetch(a->st, 0, &pf_id, 1, 1);

        TriPiExpertView views[2];
        int rc = tripi_stream_acquire_batch(a->st, 0, eids, 2, (iter & 1), views);
        if (rc == 0) {
            for (int j = 0; j < 2; j++) {
                uint8_t expect = (uint8_t)(0x20u + eids[j]);
                if (!views[j].gate || views[j].gate[0] != expect || views[j].gate[4095] != expect) {
                    a->mismatches++;
                }
            }
            a->ok_reads++;
        } else {
            a->err_reads++;
        }
        tripi_stream_release_batch(a->st, views, 2);
    }
    return NULL;
}

static void test_m2_uring_error_fallback_and_teardown_tsan(void) {
    char tmpl[] = "/tmp/tripi_m2_uring_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "M2: mkstemp failed");

    uint8_t page[4096];
    for (int e = 0; e < 4; e++) {
        memset(page, (uint8_t)(0x20u + e), sizeof(page));
        CHECK(pwrite(fd, page, sizeof(page), (off_t)e * 4096) == 4096, "M2: pwrite expert");
    }
    int io_fd = open(tmpl, O_RDONLY | O_DIRECT);
    if (io_fd < 0) io_fd = open(tmpl, O_RDONLY);
    unlink(tmpl);
    CHECK(io_fd >= 0, "M2: reopen io_fd");

    TriPiStreamConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_layers           = 1;
    cfg.n_experts          = 6;
    cfg.max_expert_bytes   = 8192u;
    cfg.cache_budget_bytes = 2ULL * 8192u; /* tight cache -> continuous evictions & re-reads */
    cfg.staging_bytes      = 8ULL * 8192u;
    cfg.io_backend         = TRIPI_STREAM_IO_URING_DIRECT;
    cfg.io_queue_depth     = 8;
    cfg.verify_crc32c      = 1;

    TriPiStreamStore *st = tripi_stream_create(&cfg);
    CHECK(st != NULL, "M2: create io_uring store");

    TriPiExpertDesc descs[6];
    memset(descs, 0, sizeof(descs));
    for (int e = 0; e < 4; e++) {
        memset(page, (uint8_t)(0x20u + e), sizeof(page));
        descs[e].fd_gate = io_fd; descs[e].fd_up = -1; descs[e].fd_down = -1;
        descs[e].off_bundle = (uint64_t)e * 4096u;
        descs[e].aligned_bytes = 4096u;
        descs[e].total_bytes = 4096u;
        descs[e].off_gate = 0u;
        descs[e].gate_bytes = 4096u;
        descs[e].crc32c = tripi_crc32c(0, page, 4096u);
        descs[e].flags = TRIPI_EXP_FLAG_CONTIGUOUS;
    }
    /* Expert 4: short read past EOF (8 KiB at offset 12 KiB of 16 KiB file) */
    descs[4] = descs[0];
    descs[4].off_bundle = 12288u;
    descs[4].aligned_bytes = 8192u;
    descs[4].total_bytes = 8192u;
    descs[4].gate_bytes = 8192u;
    descs[4].crc32c = 0u;
    /* Expert 5: bad fd */
    descs[5] = descs[0];
    descs[5].fd_gate = -1;

    CHECK(tripi_stream_set_descs(st, descs, 6) == 0, "M2: set_descs");

    pthread_t th[4];
    M2UringWorkerArg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (M2UringWorkerArg){ st, i, 0, 0, 0 };
        CHECK(pthread_create(&th[i], NULL, m2_uring_reader_thread, &args[i]) == 0, "M2: create thread");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);

    int total_ok = 0, total_err = 0, total_mis = 0;
    for (int i = 0; i < 4; i++) {
        total_ok  += args[i].ok_reads;
        total_err += args[i].err_reads;
        total_mis += args[i].mismatches;
    }
    CHECK(total_mis == 0, "M2: zero payload mismatches across concurrent threads (got %d)", total_mis);
    CHECK(total_ok > 0 && total_err > 0, "M2: observed both valid reads (%d) and error paths (%d)",
          total_ok, total_err);

    /* Final valid read proves store stayed healthy after concurrent errors */
    int32_t e0 = 0;
    TriPiExpertView v;
    CHECK(tripi_stream_acquire_batch(st, 0, &e0, 1, 0, &v) == 0 &&
          v.gate != NULL && v.gate[0] == 0x20u,
          "M2: valid read succeeds cleanly after concurrent error burst");
    tripi_stream_release_batch(st, &v, 1);

    tripi_stream_destroy(st);
    close(io_fd);
    close(fd);
}

int main(void) {
    printf("Running W10 stream policy unit tests...\n");
    RUN_TEST(test_observer_transition_and_precision_recall);
    RUN_TEST(test_read_amp_budget_gating);
    RUN_TEST(test_fg_wait_and_eviction_cost_gating);
    RUN_TEST(test_high_hit_regime_qwen38_flash);
    RUN_TEST(test_io_stall_regime_gptoss_multilayer);
    RUN_TEST(test_ple_cache_admission);
    RUN_TEST(test_ple_prewarm_and_chunk_prefetch);
    RUN_TEST(test_end_to_end_with_stream_store);
    RUN_TEST(test_post_io_actual_byte_accounting);
    RUN_TEST(test_measured_recent_io_stall_and_prefill_bypass);
    RUN_TEST(test_pitfall3_route_invariance_under_prefetch_and_pressure);
    RUN_TEST(test_finding5_qwen4_mode4_storage_vs_high_hit);
    RUN_TEST(test_sync_stats_idempotent_pending_bytes);
    RUN_TEST(test_dual_arena_capacity_and_routing);
    RUN_TEST(test_scan_resistant_lfu_under_wide_prefill);
    RUN_TEST(test_dual_arena_oversubscribe_and_desc_bounds);
    RUN_TEST(test_ple_multiwave_fetch_and_integrity);
    RUN_TEST(test_wait_next_completion_driven_and_error_drain);
    RUN_TEST(test_expire_prefetch_unsubmitted_preserves_demanded);
    RUN_TEST(test_wait_ready_batched_drain_and_error);
    RUN_TEST(test_ple_concurrent_fetch_and_prewarm);
    RUN_TEST(test_ple_uring_failure_fallback_under_concurrency);
    RUN_TEST(test_ple_reinit_rebind_destroy_cycles);
    RUN_TEST(test_ple_o_direct_large_rows_unaligned_and_eof);
    RUN_TEST(test_ple_prewarm_modes_and_unaligned_end);
    RUN_TEST(test_c6_mmap_bounds_odirect_short_read_and_uring_error);
    RUN_TEST(test_m2_uring_error_fallback_and_teardown_tsan);

    if (g_tests_failed == 0) {
        printf("ALL PASS (%d/%d tests)\n", g_tests_run, g_tests_run);
        return 0;
    }
    fprintf(stderr, "FAILED (%d failures across %d tests)\n", g_tests_failed, g_tests_run);
    return 1;
}
