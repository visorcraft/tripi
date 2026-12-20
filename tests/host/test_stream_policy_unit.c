#define _GNU_SOURCE
#include "tripi_stream.h"
#include "tripi_stream_policy.h"

#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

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

    if (g_tests_failed == 0) {
        printf("ALL PASS (%d/%d tests)\n", g_tests_run, g_tests_run);
        return 0;
    }
    fprintf(stderr, "FAILED (%d failures across %d tests)\n", g_tests_failed, g_tests_run);
    return 1;
}
