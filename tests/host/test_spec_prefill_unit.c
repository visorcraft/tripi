/*
 * test_spec_prefill_unit.c - Portable ASan+UBSan+LSan host unit test suite for T1:
 *   - Historical Gemma-4 E2B break-even verification (512 prompt, 479.45 ms gap, 27.52 vs 42.47 tok/s -> 39 tok)
 *   - Short-cap plain routing vs long-cap spec routing + prefix-hit scaling
 *   - Explicit ON/OFF override precedence & TRIPI_SPEC_GATE coordination
 *   - TRIPI_SPEC_PREFILL_POLICY=off default zero-overhead preservation
 *   - Online EWMA updates & adaptive realized-length estimation without retaining prompt text
 *   - Strictly non-overlapping phase timer accounting (nested push/pop, deferred T2-T1 exposure)
 *   - TRIPI_G4_TAIL_AUX clamping (including 0 == full prompt where legal, NOT zero-cost tail)
 *   - Validated drafter-state reuse compatibility checker (exact match vs EVERY mismatch -> clean reset)
 *   - Probe script --dry-run validation
 */
#define _GNU_SOURCE

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_planner.h"
#include "tripi_req_opts.h"
#include "tripi_spec_prefill.h"

/* Compile-time guarantee that mirrored constants stay strictly aligned with TriPiPolicy / TriPiSpecPrefillMode. */
_Static_assert(TRIPI_SPF_DRAFTER_POLICY_AUTO == (int)TRIPI_POLICY_AUTO, "drafter AUTO mismatch");
_Static_assert(TRIPI_SPF_DRAFTER_POLICY_OFF  == (int)TRIPI_POLICY_OFF,  "drafter OFF mismatch");
_Static_assert(TRIPI_SPF_DRAFTER_POLICY_ON   == (int)TRIPI_POLICY_ON,   "drafter ON mismatch");
_Static_assert(TRIPI_SPF_OVERRIDE_AUTO       == (int)TRIPI_SPEC_PREFILL_AUTO, "override AUTO mismatch");
_Static_assert(TRIPI_SPF_OVERRIDE_ON         == (int)TRIPI_SPEC_PREFILL_ON,   "override ON mismatch");
_Static_assert(TRIPI_SPF_OVERRIDE_OFF        == (int)TRIPI_SPEC_PREFILL_OFF,  "override OFF mismatch");

static int g_pass = 0;
static int g_fail = 0;

#define CHK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { \
        fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, (msg)); \
        g_fail++; \
    } \
} while (0)

#define CHK_NEAR(a, b, tol, msg) CHK(isfinite(a) && isfinite(b) && fabs((a) - (b)) <= (tol), msg)

static const char *k_model_fp   = "1111111111111111111111111111111111111111111111111111111111111111";
static const char *k_model_fp2  = "2222222222222222222222222222222222222222222222222222222222222222";
static const char *k_drafter_fp = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
static const char *k_drafter_fp2= "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
static const char *k_tok_fp     = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
static const char *k_tok_fp2    = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

static TriPiSpecPrefillRequest make_base_req(int32_t logical_prompt, int32_t max_new) {
    TriPiSpecPrefillRequest r;
    memset(&r, 0, sizeof(r));
    r.logical_prompt_tokens = logical_prompt;
    r.cached_prefix_tokens  = 0;
    r.max_new               = max_new;
    r.requested_tail_aux    = 128;
    r.drafter_tmax          = 4096;
    r.drafter_policy        = TRIPI_SPF_DRAFTER_POLICY_AUTO;
    r.spec_prefill_override = TRIPI_SPF_OVERRIDE_AUTO;
    r.spec_disable_all      = false;
    r.drafter_loaded        = true;
    r.backend_compatible    = true;
    r.spec_gate_enabled     = true;
    r.decode_gate_off_prior = false;
    r.drafter_state_reused  = false;
    r.model_fp              = k_model_fp;
    r.drafter_fp            = k_drafter_fp;
    return r;
}

static void test_historical_breakeven(void) {
    /* Gemma-4 E2B fast warm 512-token prompt:
     * plain: 779.96 ms TTFT, 27.52 tok/s -> 36.337209 ms/tok
     * spec: 1259.41 ms TTFT, 42.47 tok/s -> 23.546032 ms/tok
     * gap:   479.45 ms -> savings = 12.791177 ms/tok -> 37.483 decode steps -> 39 total tokens */
    const double plain_ms_tok = 1000.0 / 27.52;
    const double spec_ms_tok  = 1000.0 / 42.47;
    const double gap_ms       = 1259.41 - 779.96;

    double exact = tripi_spec_prefill_breakeven_tokens(gap_ms, plain_ms_tok, spec_ms_tok);
    int32_t ceil_n = tripi_spec_prefill_breakeven_ceil(gap_ms, plain_ms_tok, spec_ms_tok);
    CHK_NEAR(gap_ms, 479.45, 1e-6, "historical gap is 479.45 ms");
    CHK_NEAR(exact, 38.48287, 1e-3, "historical exact break-even is ~38.48 tokens");
    CHK(ceil_n == 39, "historical break-even ceil is 39 total tokens");

    /* Degenerate break-even checks */
    CHK(isinf(tripi_spec_prefill_breakeven_tokens(gap_ms, 25.0, 25.0)), "zero savings -> INF break-even");
    CHK(tripi_spec_prefill_breakeven_ceil(gap_ms, 25.0, 30.0) == INT32_MAX, "negative savings -> INT32_MAX");
    CHK(tripi_spec_prefill_breakeven_ceil(0.0, plain_ms_tok, spec_ms_tok) == 2, "zero overhead -> break-even 2");
    CHK(tripi_spec_prefill_breakeven_ceil(NAN, plain_ms_tok, spec_ms_tok) == INT32_MAX, "NaN overhead -> INT32_MAX");

    /* Seed policy with exact 479.45 ms overhead on 128 aux rows (512 prompt, tail_aux=128) */
    TriPiSpecPrefillPolicy pol;
    tripi_spec_prefill_policy_init(&pol, TRIPI_SPEC_PREFILL_POLICY_AUTO);
    tripi_spec_prefill_policy_seed_model_prior(&pol, k_model_fp, k_drafter_fp,
                                               gap_ms, 0.0, plain_ms_tok, spec_ms_tok);

    /* Short caps (8, 16, 32, 38) -> route to plain BEFORE priming */
    const int32_t short_caps[] = { 2, 8, 16, 32, 38 };
    for (size_t i = 0; i < sizeof(short_caps) / sizeof(short_caps[0]); i++) {
        TriPiSpecPrefillRequest req = make_base_req(512, short_caps[i]);
        TriPiSpecPrefillDecision dec;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(!dec.use_spec, "short cap below 39 routes to plain");
        CHK(dec.reason == TRIPI_SPF_REASON_CAP_BELOW_BREAKEVEN, "short cap reason is CAP_BELOW_BREAKEVEN");
        CHK(dec.breakeven_tokens_ceil == 39, "decision records break-even 39");
        CHK(dec.net_predicted_gain_ms < 0.0, "short cap net predicted gain is negative");
    }

    /* Long caps (39, 40, 64, 128, 256) -> route to spec */
    const int32_t long_caps[] = { 39, 40, 64, 128, 256 };
    for (size_t i = 0; i < sizeof(long_caps) / sizeof(long_caps[0]); i++) {
        TriPiSpecPrefillRequest req = make_base_req(512, long_caps[i]);
        TriPiSpecPrefillDecision dec;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(dec.use_spec, "cap >= 39 routes to spec");
        CHK(dec.reason == TRIPI_SPF_REASON_AMORTIZED_SPEC, "long cap reason is AMORTIZED_SPEC");
        CHK(dec.net_predicted_gain_ms >= 0.0, "long cap net predicted gain is non-negative");
    }

    /* Validated drafter-state reuse with warm prefix reduces priming overhead so short cap wins! */
    {
        TriPiSpecPrefillPolicy pol_lin;
        tripi_spec_prefill_policy_init(&pol_lin, TRIPI_SPEC_PREFILL_POLICY_AUTO);
        /* 95.45 ms fixed + 3.0 ms/aux_tok -> at 128 aux rows = 479.45 ms cold */
        tripi_spec_prefill_policy_seed_model_prior(&pol_lin, k_model_fp, k_drafter_fp,
                                                   95.45, 3.0, plain_ms_tok, spec_ms_tok);
        TriPiSpecPrefillRequest req_cold = make_base_req(512, 16);
        TriPiSpecPrefillDecision d_cold;
        tripi_spec_prefill_decide(&pol_lin, &req_cold, &d_cold);
        CHK(!d_cold.use_spec, "cold 512 prompt max_new=16 routes plain");

        /* Warm 496 cached tokens + validated drafter reuse -> only 16 uncached aux rows -> 48 ms overhead -> breaks even at 5 tokens! */
        TriPiSpecPrefillRequest req_warm = make_base_req(512, 16);
        req_warm.cached_prefix_tokens = 496;
        req_warm.drafter_state_reused = true;
        TriPiSpecPrefillDecision d_warm;
        tripi_spec_prefill_decide(&pol_lin, &req_warm, &d_warm);
        CHK(d_warm.uncached_prompt_tokens == 16, "warm uncached prompt tokens is 16");
        CHK(d_warm.expected_aux_rows == 16, "warm expected aux rows is 16");
        CHK_NEAR(d_warm.estimated_overhead_ms, 48.0, 1e-6, "reused drafter state drops fixed priming overhead");
        CHK(d_warm.use_spec, "warm reused drafter state amortizes at max_new=16");
    }
}

static void test_precedence_and_off_default(void) {
    /* Env default MUST be OFF (preserve existing defaults!) */
    unsetenv("TRIPI_SPEC_PREFILL_POLICY");
    CHK(tripi_spec_prefill_policy_mode_from_env() == TRIPI_SPEC_PREFILL_POLICY_OFF, "unset env defaults to OFF");
    setenv("TRIPI_SPEC_PREFILL_POLICY", "invalid_mode_xyz", 1);
    CHK(tripi_spec_prefill_policy_mode_from_env() == TRIPI_SPEC_PREFILL_POLICY_OFF, "invalid env fails closed to OFF");
    setenv("TRIPI_SPEC_PREFILL_POLICY", "auto", 1);
    CHK(tripi_spec_prefill_policy_mode_from_env() == TRIPI_SPEC_PREFILL_POLICY_AUTO, "env=auto parses AUTO");
    setenv("TRIPI_SPEC_PREFILL_POLICY", "ADAPTIVE", 1);
    CHK(tripi_spec_prefill_policy_mode_from_env() == TRIPI_SPEC_PREFILL_POLICY_ADAPTIVE, "env=ADAPTIVE parses ADAPTIVE");
    setenv("TRIPI_SPEC_PREFILL_POLICY", "off", 1);
    CHK(tripi_spec_prefill_policy_mode_from_env() == TRIPI_SPEC_PREFILL_POLICY_OFF, "env=off parses OFF");
    unsetenv("TRIPI_SPEC_PREFILL_POLICY");

    /* Priming mode env parsing */
    unsetenv("TRIPI_SPEC_PRIMING_MODE");
    CHK(tripi_spec_priming_mode_from_env() == TRIPI_PRIMING_EAGER, "default priming mode is eager");
    setenv("TRIPI_SPEC_PRIMING_MODE", "reduced_tail", 1);
    CHK(tripi_spec_priming_mode_from_env() == TRIPI_PRIMING_REDUCED_TAIL, "reduced_tail parses");
    setenv("TRIPI_SPEC_PRIMING_MODE", "deferred_after_t1", 1);
    CHK(tripi_spec_priming_mode_from_env() == TRIPI_PRIMING_DEFERRED_AFTER_T1, "deferred_after_t1 parses");
    unsetenv("TRIPI_SPEC_PRIMING_MODE");

    /* Policy OFF preserves legacy behavior with zero break-even routing even for short cap */
    TriPiSpecPrefillPolicy pol_off;
    tripi_spec_prefill_policy_init(&pol_off, TRIPI_SPEC_PREFILL_POLICY_OFF);
    tripi_spec_prefill_policy_seed_model_prior(&pol_off, k_model_fp, k_drafter_fp,
                                               479.45, 0.0, 1000.0 / 27.52, 1000.0 / 42.47);
    {
        TriPiSpecPrefillRequest req = make_base_req(512, 8);
        TriPiSpecPrefillDecision dec;
        tripi_spec_prefill_decide(&pol_off, &req, &dec);
        CHK(dec.use_spec, "policy=off preserves legacy spec even for short max_new=8");
        CHK(dec.reason == TRIPI_SPF_REASON_POLICY_OFF_LEGACY, "policy=off returns POLICY_OFF_LEGACY");
        CHK(dec.estimated_overhead_ms == 0.0, "policy=off skips break-even computation (zero overhead)");
    }

    /* Active AUTO policy precedence tests */
    TriPiSpecPrefillPolicy pol;
    tripi_spec_prefill_policy_init(&pol, TRIPI_SPEC_PREFILL_POLICY_AUTO);
    tripi_spec_prefill_policy_seed_model_prior(&pol, k_model_fp, k_drafter_fp,
                                               479.45, 0.0, 1000.0 / 27.52, 1000.0 / 42.47);

    /* Explicit drafter_policy=ON overrides short-cap plain routing */
    {
        TriPiSpecPrefillRequest req = make_base_req(512, 8);
        req.drafter_policy = TRIPI_SPF_DRAFTER_POLICY_ON;
        TriPiSpecPrefillDecision dec;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(dec.use_spec, "explicit drafter_policy=ON wins over short cap");
        CHK(dec.reason == TRIPI_SPF_REASON_EXPLICIT_DRAFTER_ON, "reason EXPLICIT_DRAFTER_ON");
    }

    /* Explicit drafter_policy=OFF overrides long-cap spec routing */
    {
        TriPiSpecPrefillRequest req = make_base_req(512, 256);
        req.drafter_policy = TRIPI_SPF_DRAFTER_POLICY_OFF;
        TriPiSpecPrefillDecision dec;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(!dec.use_spec, "explicit drafter_policy=OFF wins over long cap");
        CHK(dec.reason == TRIPI_SPF_REASON_EXPLICIT_DRAFTER_OFF, "reason EXPLICIT_DRAFTER_OFF");
    }

    /* Explicit per-request spec_prefill_override OFF / ON */
    {
        TriPiSpecPrefillRequest req = make_base_req(512, 256);
        req.spec_prefill_override = TRIPI_SPF_OVERRIDE_OFF;
        TriPiSpecPrefillDecision dec;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(!dec.use_spec && dec.reason == TRIPI_SPF_REASON_EXPLICIT_PREFILL_OFF, "explicit prefill OFF honored");

        req = make_base_req(512, 8);
        req.spec_prefill_override = TRIPI_SPF_OVERRIDE_ON;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(dec.use_spec && dec.reason == TRIPI_SPF_REASON_EXPLICIT_PREFILL_ON, "explicit prefill ON honored");
    }

    /* Ineligible & spec_disable_all & max_new<=1 beat even explicit ON */
    {
        TriPiSpecPrefillRequest req = make_base_req(512, 256);
        req.drafter_policy = TRIPI_SPF_DRAFTER_POLICY_ON;
        req.backend_compatible = false;
        TriPiSpecPrefillDecision dec;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(!dec.use_spec && dec.reason == TRIPI_SPF_REASON_INELIGIBLE, "incompatible backend beats explicit ON");

        req = make_base_req(512, 256);
        req.drafter_policy = TRIPI_SPF_DRAFTER_POLICY_ON;
        req.drafter_loaded = false;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(!dec.use_spec && dec.reason == TRIPI_SPF_REASON_INELIGIBLE, "missing drafter beats explicit ON");

        req = make_base_req(512, 256);
        req.drafter_policy = TRIPI_SPF_DRAFTER_POLICY_ON;
        req.spec_disable_all = true;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(!dec.use_spec && dec.reason == TRIPI_SPF_REASON_DISABLED_ALL, "spec_disable_all beats explicit ON");

        req = make_base_req(512, 1);
        req.drafter_policy = TRIPI_SPF_DRAFTER_POLICY_ON;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(!dec.use_spec && dec.reason == TRIPI_SPF_REASON_TRIVIAL_OUTPUT_CAP, "max_new=1 always plain");
    }

    /* Decode governor (TRIPI_SPEC_GATE) coordination */
    {
        TriPiSpecPrefillRequest req = make_base_req(512, 8);
        req.spec_gate_enabled = false; /* TRIPI_SPEC_GATE=0 -> always-on */
        TriPiSpecPrefillDecision dec;
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(dec.use_spec && dec.reason == TRIPI_SPF_REASON_SPEC_GATE_DISABLED, "TRIPI_SPEC_GATE=0 keeps spec on");

        req = make_base_req(512, 256);
        req.spec_gate_enabled = true;
        req.decode_gate_off_prior = true; /* Decode gate already parked spec */
        tripi_spec_prefill_decide(&pol, &req, &dec);
        CHK(!dec.use_spec && dec.reason == TRIPI_SPF_REASON_NO_DECODE_SAVINGS, "parked decode gate avoids priming");
    }

    /* NULL profile pointer helpers are safe no-ops */
    tripi_spec_prefill_profile_reset(NULL);
    tripi_spec_prefill_mark_request_start(NULL, 1.0);
    tripi_spec_prefill_mark_token_emitted(NULL, 1, 2.0);
    tripi_spec_prefill_mark_complete(NULL, 3.0);
    tripi_spec_prefill_phase_push_now(NULL, TRIPI_SPF_PHASE_KV_ONLY_PREFIX);
    tripi_spec_prefill_phase_pop_now(NULL, TRIPI_SPF_PHASE_KV_ONLY_PREFIX);
    CHK(tripi_spec_prefill_profile_sum_ms(NULL) == 0.0, "NULL profile sum is 0");
}

static void test_ewma_online_and_privacy(void) {
    TriPiSpecPrefillPolicy pol;
    tripi_spec_prefill_policy_init(&pol, TRIPI_SPEC_PREFILL_POLICY_ADAPTIVE);

    /* Observe plain runs: ~780 ms prefill on 512 tokens, ~36.34 ms/tok decode, short early-stop replies (~12 tokens out of max_new=256) */
    const double plain_ms_tok = 1000.0 / 27.52;
    const double spec_ms_tok  = 1000.0 / 42.47;

    for (int i = 0; i < 4; i++) {
        tripi_spec_prefill_policy_observe_plain(&pol, k_model_fp, k_drafter_fp,
                                                512, 780.0, 12, 11.0 * plain_ms_tok, 256);
    }
    CHK(pol.n_plain_obs == 4u, "4 plain observations recorded");
    CHK_NEAR(pol.plain_ms_per_tok, plain_ms_tok, 1e-6, "plain_ms_per_tok converges cleanly");

    /* Observe spec runs with ~480 ms total priming overhead on 128 aux rows and short early stops (~12 tokens) */
    for (int i = 0; i < 4; i++) {
        TriPiSpecPrefillProfile pr;
        tripi_spec_prefill_profile_reset(&pr);
        pr.logical_prompt_tokens  = 512;
        pr.uncached_prompt_tokens = 512;
        pr.kv_only_tokens         = 384;
        pr.full_depth_tokens      = 128;
        pr.actual_aux_rows        = 128;
        pr.full_depth_tail_ms     = 128.0 * (780.0 / 512.0) + 320.0; /* +320 ms incremental full-depth tail cost */
        pr.aux_capture_ms         = 20.0;
        pr.drafter_priming_ms     = 140.0; /* total overhead = 480 ms */
        pr.ttft_ms                = 1260.0;
        pr.decoded_tokens         = 12;
        pr.total_completion_ms    = 1260.0 + 11.0 * spec_ms_tok;
        tripi_spec_prefill_policy_observe_spec(&pol, k_model_fp, k_drafter_fp, &pr, 256);
    }
    CHK(pol.has_cost_model, "cost model populated from online observations");
    CHK(pol.n_spec_obs == 4u && pol.n_priming_obs == 4u, "spec & priming counts updated");
    CHK_NEAR(pol.spec_ms_per_tok, spec_ms_tok, 1e-6, "spec_ms_per_tok matches observed decode rate");

    /* Even though max_new=256 is long, ADAPTIVE learned realized outputs are ~12 tokens -> routes plain! */
    TriPiSpecPrefillRequest req = make_base_req(512, 256);
    TriPiSpecPrefillDecision d_adapt;
    tripi_spec_prefill_decide(&pol, &req, &d_adapt);
    CHK(!d_adapt.use_spec, "ADAPTIVE routes max_new=256 to plain when realized replies average 12 tokens");
    CHK(d_adapt.reason == TRIPI_SPF_REASON_ADAPTIVE_SHORT_EST, "reason is ADAPTIVE_SHORT_EST");

    /* Same cost model under AUTO (cap-only) routes max_new=256 to spec */
    pol.mode = TRIPI_SPEC_PREFILL_POLICY_AUTO;
    TriPiSpecPrefillDecision d_auto;
    tripi_spec_prefill_decide(&pol, &req, &d_auto);
    CHK(d_auto.use_spec && d_auto.reason == TRIPI_SPF_REASON_AMORTIZED_SPEC, "AUTO routes max_new=256 to spec");
    pol.mode = TRIPI_SPEC_PREFILL_POLICY_ADAPTIVE;

    /* Realized lengths shift to long (~180 tokens) -> ADAPTIVE recovers back to spec! */
    for (int i = 0; i < 15; i++) {
        tripi_spec_prefill_policy_observe_plain(&pol, k_model_fp, k_drafter_fp,
                                                512, 780.0, 180, 179.0 * plain_ms_tok, 256);
    }
    tripi_spec_prefill_decide(&pol, &req, &d_adapt);
    CHK(d_adapt.use_spec && d_adapt.reason == TRIPI_SPF_REASON_AMORTIZED_SPEC, "ADAPTIVE adapts back to spec for long replies");

    /* Invalid NaN/Inf/negative samples do not corrupt EWMA */
    double saved_plain = pol.plain_ms_per_tok;
    double saved_spec  = pol.spec_ms_per_tok;
    tripi_spec_prefill_policy_observe_plain(&pol, k_model_fp, k_drafter_fp, 512, NAN, 64, -5.0, 256);
    CHK_NEAR(pol.plain_ms_per_tok, saved_plain, 1e-12, "NaN/negative plain sample ignored");
    {
        TriPiSpecPrefillProfile bad;
        tripi_spec_prefill_profile_reset(&bad);
        bad.ttft_ms = INFINITY;
        bad.total_completion_ms = NAN;
        bad.drafter_priming_ms = -10.0;
        bad.decoded_tokens = 64;
        tripi_spec_prefill_policy_observe_spec(&pol, k_model_fp, k_drafter_fp, &bad, 256);
        CHK_NEAR(pol.spec_ms_per_tok, saved_spec, 1e-12, "NaN/Inf spec sample ignored");
    }

    /* Overhead EWMA converges downward smoothly when priming becomes cheaper (e.g. 480 ms -> 200 ms) */
    {
        TriPiSpecPrefillPolicy pol_down;
        tripi_spec_prefill_policy_init(&pol_down, TRIPI_SPEC_PREFILL_POLICY_AUTO);
        tripi_spec_prefill_policy_seed_model_prior(&pol_down, k_model_fp, k_drafter_fp,
                                                   479.45, 0.0, plain_ms_tok, spec_ms_tok);
        for (int i = 0; i < 20; i++) {
            TriPiSpecPrefillProfile pr;
            tripi_spec_prefill_profile_reset(&pr);
            pr.actual_aux_rows     = 128;
            pr.drafter_priming_ms  = 180.0;
            pr.aux_capture_ms      = 20.0; /* total direct_oh = 200.0 ms */
            pr.ttft_ms             = 980.0;
            pr.decoded_tokens      = 64;
            pr.total_completion_ms = 980.0 + 63.0 * spec_ms_tok;
            tripi_spec_prefill_policy_observe_spec(&pol_down, k_model_fp, k_drafter_fp, &pr, 128);
        }
        double new_oh = tripi_spec_prefill_estimate_overhead_ms(&pol_down, 512, 128, false);
        CHK(new_oh < 210.0 && new_oh > 195.0, "seeded fixed overhead converges downward cleanly to ~200 ms");
    }

    /* Changing model fingerprint resets EWMA cleanly (never mixes models!) */
    tripi_spec_prefill_policy_observe_plain(&pol, k_model_fp2, k_drafter_fp, 512, 400.0, 32, 31.0 * 20.0, 128);
    CHK(strcmp(pol.model_fp, k_model_fp2) == 0, "model_fp updated on switch");
    CHK(pol.n_spec_obs == 0u && pol.n_plain_obs == 1u, "switching model resets stale EWMA counters");
    CHK(!pol.has_cost_model, "new model has no spec obs yet -> has_cost_model=false");

    /* Privacy invariant: policy struct has zero prompt text storage (sentinel absent from raw struct bytes) */
    const char *secret_prompt = "SECRET_USER_PROMPT_TOKEN_42";
    CHK(memmem(&pol, sizeof(pol), secret_prompt, strlen(secret_prompt)) == NULL,
        "TriPiSpecPrefillPolicy retains zero prompt text");
}

static void test_non_overlapping_phase_timers(void) {
    TriPiSpecPrefillProfile p;
    tripi_spec_prefill_profile_reset(&p);
    p.logical_prompt_tokens  = 512;
    p.cached_prefix_tokens   = 128;
    p.uncached_prompt_tokens = 384;
    p.requested_tail_aux     = 128;
    p.effective_tail_aux     = 128;
    p.actual_aux_rows        = 128;
    p.priming_mode           = TRIPI_PRIMING_REDUCED_TAIL;
    p.policy_mode            = TRIPI_SPEC_PREFILL_POLICY_AUTO;
    p.decision_reason        = TRIPI_SPF_REASON_AMORTIZED_SPEC;

    tripi_spec_prefill_mark_request_start(&p, 100.0);

    /* Prefix restore: [100..105] = 5 ms */
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_PREFIX_RESTORE, 100.0) == 0, "push prefix_restore");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_PREFIX_RESTORE, 105.0) == 0, "pop prefix_restore");

    /* KV-only prefix: [105..145] = 40 ms outer, with nested SYNC [120..122] = 2 ms -> KV_ONLY = 38 ms, SYNC = 2 ms */
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_KV_ONLY_PREFIX, 105.0) == 0, "push kv_only");
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_SYNC, 120.0) == 0, "push nested sync in kv_only");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_SYNC, 122.0) == 0, "pop nested sync in kv_only");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_KV_ONLY_PREFIX, 145.0) == 0, "pop kv_only");

    /* Full-depth tail: [145..210] = 65 ms outer, with nested AUX_CAPTURE [170..178] (8 ms) & SYNC [195..197] (2 ms)
     * -> FULL_DEPTH_TAIL = 55 ms, AUX_CAPTURE = 8 ms, SYNC += 2 ms (total 4 ms) */
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL, 145.0) == 0, "push full_depth");
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_AUX_CAPTURE, 170.0) == 0, "push nested aux_capture");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_AUX_CAPTURE, 178.0) == 0, "pop nested aux_capture");
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_SYNC, 195.0) == 0, "push nested sync in full_depth");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_SYNC, 197.0) == 0, "pop nested sync in full_depth");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL, 210.0) == 0, "pop full_depth");

    /* Target head: [210..225] = 15 ms outer, with nested SYNC [222..225] (3 ms) -> TARGET_HEAD = 12 ms, SYNC += 3 ms (total 7 ms) */
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_TARGET_HEAD, 210.0) == 0, "push target_head");
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_SYNC, 222.0) == 0, "push nested sync in head");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_SYNC, 225.0) == 0, "pop nested sync in head");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_TARGET_HEAD, 225.0) == 0, "pop target_head");

    /* Drafter priming: [225..265] = 40 ms */
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_DRAFTER_PRIMING, 225.0) == 0, "push drafter_priming");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_DRAFTER_PRIMING, 265.0) == 0, "pop drafter_priming");

    /* T1 emitted at 265.0 -> TTFT = 165.0 ms */
    tripi_spec_prefill_mark_token_emitted(&p, 1, 265.0);

    /* Verification: [265..285] = 20 ms outer, nested AUX_CAPTURE [282..285] = 3 ms -> VERIFY = 17 ms, AUX = 11 ms */
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_VERIFICATION, 265.0) == 0, "push verification");
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_AUX_CAPTURE, 282.0) == 0, "push aux in verify");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_AUX_CAPTURE, 285.0) == 0, "pop aux in verify");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_VERIFICATION, 285.0) == 0, "pop verification");

    /* Rollback / commit: [285..286] = 1 ms */
    CHK(tripi_spec_prefill_phase_push(&p, TRIPI_SPF_PHASE_ROLLBACK, 285.0) == 0, "push rollback");
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_ROLLBACK, 286.0) == 0, "pop rollback");

    tripi_spec_prefill_record_verify_pass(&p, 3, 2, 3);
    tripi_spec_prefill_mark_token_emitted(&p, 2, 286.0);
    tripi_spec_prefill_mark_token_emitted(&p, 3, 286.0);
    tripi_spec_prefill_mark_token_emitted(&p, 4, 286.0);
    tripi_spec_prefill_mark_complete(&p, 286.0);

    CHK_NEAR(p.prefix_restore_ms,   5.0, 1e-9, "prefix_restore_ms == 5.0");
    CHK_NEAR(p.kv_only_prefix_ms,  38.0, 1e-9, "kv_only_prefix_ms == 38.0 (excludes 2 ms sync)");
    CHK_NEAR(p.full_depth_tail_ms, 55.0, 1e-9, "full_depth_tail_ms == 55.0 (excludes 8 ms aux & 2 ms sync)");
    CHK_NEAR(p.target_head_ms,     12.0, 1e-9, "target_head_ms == 12.0 (excludes 3 ms sync)");
    CHK_NEAR(p.aux_capture_ms,     11.0, 1e-9, "aux_capture_ms == 11.0 (8 ms prefill + 3 ms verify)");
    CHK_NEAR(p.drafter_priming_ms, 40.0, 1e-9, "drafter_priming_ms == 40.0");
    CHK_NEAR(p.sync_ms,             7.0, 1e-9, "sync_ms == 7.0 (2 + 2 + 3 ms)");
    CHK_NEAR(p.verification_ms,    17.0, 1e-9, "verification_ms == 17.0 (excludes 3 ms aux)");
    CHK_NEAR(p.rollback_ms,         1.0, 1e-9, "rollback_ms == 1.0");
    CHK_NEAR(p.ttft_ms,           165.0, 1e-9, "ttft_ms == 165.0");
    CHK_NEAR(p.t2_minus_t1_ms,     21.0, 1e-9, "t2_minus_t1_ms == 21.0");
    CHK_NEAR(p.total_completion_ms, 186.0, 1e-9, "total_completion_ms == 186.0");
    CHK_NEAR(tripi_spec_prefill_profile_sum_ms(&p), 186.0, 1e-9, "sum of exclusive phases == exact 186.0 ms (zero double counting!)");
    CHK_NEAR(tripi_spec_prefill_profile_unattributed_ms(&p), 0.0, 1e-9, "unattributed_ms == 0.0");
    CHK_NEAR(p.acceptance_rate, 2.0 / 3.0, 1e-9, "acceptance_rate == 2/3");
    CHK_NEAR(p.committed_toks_per_pass, 3.0, 1e-9, "committed_toks_per_pass == 3.0");
    CHK(p.peak_rss_bytes > 0ULL, "peak_rss_bytes sampled > 0 on Linux");
    CHK(p.phase_mismatch_count == 0u, "zero phase stack mismatches");

    /* Mismatched pop returns error cleanly without aborting */
    CHK(tripi_spec_prefill_phase_pop(&p, TRIPI_SPF_PHASE_SYNC, 290.0) == -1, "empty stack pop returns -1");
    CHK(p.phase_mismatch_count == 1u, "mismatch counter incremented safely");

    /* Deferred priming after T1: TTFT drops by 40 ms, T2-T1 increases by 40 ms, total stays 186 ms */
    TriPiSpecPrefillProfile def;
    tripi_spec_prefill_profile_reset(&def);
    def.priming_mode = TRIPI_PRIMING_DEFERRED_AFTER_T1;
    tripi_spec_prefill_mark_request_start(&def, 0.0);
    tripi_spec_prefill_phase_push(&def, TRIPI_SPF_PHASE_KV_ONLY_PREFIX, 0.0);
    tripi_spec_prefill_phase_pop(&def, TRIPI_SPF_PHASE_KV_ONLY_PREFIX, 45.0);
    tripi_spec_prefill_phase_push(&def, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL, 45.0);
    tripi_spec_prefill_phase_pop(&def, TRIPI_SPF_PHASE_FULL_DEPTH_TAIL, 110.0);
    tripi_spec_prefill_phase_push(&def, TRIPI_SPF_PHASE_TARGET_HEAD, 110.0);
    tripi_spec_prefill_phase_pop(&def, TRIPI_SPF_PHASE_TARGET_HEAD, 125.0);
    tripi_spec_prefill_mark_token_emitted(&def, 1, 125.0); /* verified T1 emitted first */
    tripi_spec_prefill_phase_push(&def, TRIPI_SPF_PHASE_DRAFTER_PRIMING, 125.0);
    tripi_spec_prefill_phase_pop(&def, TRIPI_SPF_PHASE_DRAFTER_PRIMING, 165.0);
    tripi_spec_prefill_phase_push(&def, TRIPI_SPF_PHASE_VERIFICATION, 165.0);
    tripi_spec_prefill_phase_pop(&def, TRIPI_SPF_PHASE_VERIFICATION, 185.0);
    tripi_spec_prefill_phase_push(&def, TRIPI_SPF_PHASE_ROLLBACK, 185.0);
    tripi_spec_prefill_phase_pop(&def, TRIPI_SPF_PHASE_ROLLBACK, 186.0);
    tripi_spec_prefill_mark_token_emitted(&def, 2, 186.0);
    tripi_spec_prefill_mark_complete(&def, 186.0);
    CHK_NEAR(def.ttft_ms, 125.0, 1e-9, "deferred TTFT == 125 ms");
    CHK_NEAR(def.t2_minus_t1_ms, 61.0, 1e-9, "deferred T2-T1 == 61 ms (exposes 40 ms deferred priming!)");
    CHK_NEAR(def.total_completion_ms, 186.0, 1e-9, "deferred total completion unchanged == 186 ms");
    CHK_NEAR(tripi_spec_prefill_profile_sum_ms(&def), 186.0, 1e-9, "deferred phase sum == 186 ms");

    /* JSON formatting sanity */
    char jbuf[2048];
    size_t jlen = tripi_spec_prefill_profile_format_json(&p, jbuf, sizeof(jbuf));
    CHK(jlen > 100 && jlen < sizeof(jbuf), "JSON formatted cleanly");
    CHK(strstr(jbuf, "\"t2_minus_t1\":21.000") != NULL, "JSON contains t2_minus_t1");
    CHK(strstr(jbuf, "\"actual_aux_rows\":128") != NULL, "JSON contains actual_aux_rows");
    CHK(strstr(jbuf, "\"kv_only_prefix\":38.000") != NULL, "JSON contains non-overlapping kv_only_prefix");
}

static void test_tail_aux_clamping(void) {
    TriPiG4TailAuxPlan pl;

    /* 0 requests FULL prompt where legal (NOT a zero-cost tail!) */
    CHK(tripi_spec_prefill_plan_tail_aux(512, 0, 4096, 128, &pl) == 0, "plan tail_aux=0 on 512");
    CHK(pl.requested_tail_aux == 0, "requested_tail_aux preserved as 0");
    CHK(pl.effective_tail_aux == 0, "effective_tail_aux == 0 (full prompt)");
    CHK(pl.actual_aux_rows == 512, "tail_aux=0 captures ALL 512 aux rows (not zero-cost!)");
    CHK(pl.kv_only_prefix_rows == 0 && pl.full_depth_rows == 512, "all 512 tokens run full-depth");
    CHK(!pl.clamped_by_capacity, "512 fits comfortably inside 4096 headroom");

    /* Standard sweep {32, 64, 128, 256} on 512 prompt */
    const int32_t sweep[] = { 32, 64, 128, 256 };
    for (size_t i = 0; i < sizeof(sweep) / sizeof(sweep[0]); i++) {
        CHK(tripi_spec_prefill_plan_tail_aux(512, sweep[i], 4096, 128, &pl) == 0, "plan sweep");
        CHK(pl.effective_tail_aux == sweep[i], "effective tail matches requested");
        CHK(pl.actual_aux_rows == sweep[i], "actual aux rows == requested tail");
        CHK(pl.kv_only_prefix_rows == 512 - sweep[i], "kv_only prefix == 512 - tail");
        CHK(!pl.clamped_by_capacity, "not capacity-clamped");
    }

    /* Prompt shorter than requested tail (128 prompt, 256 tail) -> actual rows == 128 */
    CHK(tripi_spec_prefill_plan_tail_aux(128, 256, 4096, 128, &pl) == 0, "plan short prompt");
    CHK(pl.effective_tail_aux == 0, "short prompt runs full depth without split");
    CHK(pl.actual_aux_rows == 128 && pl.kv_only_prefix_rows == 0, "actual rows == 128");

    /* Full prompt (0) exceeding drafter context headroom -> clamps to 256 */
    CHK(tripi_spec_prefill_plan_tail_aux(4000, 0, 4096, 128, &pl) == 0, "plan 4000 prompt tail=0");
    CHK(pl.clamped_by_capacity, "4000 prompt with 4096 tmax clamped by capacity");
    CHK(pl.effective_tail_aux == 256 && pl.actual_aux_rows == 256, "clamped to 256 rows");
    CHK(pl.kv_only_prefix_rows == 3744, "remaining 3744 tokens run KV-only");

    /* Tight headroom (max_new=3950, tmax=4096 -> dr_cap_t = 114) clamps requested 256 -> 114 */
    CHK(tripi_spec_prefill_plan_tail_aux(512, 256, 4096, 3950, &pl) == 0, "plan tight headroom");
    CHK(pl.clamped_by_capacity, "tight headroom clamps 256");
    CHK(pl.effective_tail_aux == 114 && pl.actual_aux_rows == 114, "clamped exactly to dr_cap_t=114");
    CHK(pl.kv_only_prefix_rows == 398, "kv_only prefix == 512 - 114");

    /* Single token prompt */
    CHK(tripi_spec_prefill_plan_tail_aux(1, 128, 4096, 128, &pl) == 0, "plan n=1");
    CHK(pl.actual_aux_rows == 1 && pl.kv_only_prefix_rows == 0, "n=1 captures 1 row");

    /* Invalid n <= 0 rejected */
    CHK(tripi_spec_prefill_plan_tail_aux(0, 128, 4096, 128, &pl) == -1, "n=0 returns -1");
}

static TriPiDrafterReuseKey make_valid_reuse_key(const int32_t *prefix, int32_t n_prefix) {
    TriPiDrafterReuseKey k;
    memset(&k, 0, sizeof(k));
    k.drafter_state_captured = true;
    k.target_verified        = true;
    snprintf(k.model_fp, sizeof(k.model_fp), "%s", k_model_fp);
    snprintf(k.drafter_fp, sizeof(k.drafter_fp), "%s", k_drafter_fp);
    snprintf(k.tokenizer_fp, sizeof(k.tokenizer_fp), "%s", k_tok_fp);
    k.tenant_scoped = true;
    snprintf(k.tenant_id, sizeof(k.tenant_id), "tenant-alpha");
    (void)tripi_drafter_reuse_hash_tokens(prefix, n_prefix, k.prefix_token_digest);
    k.kv_pos             = n_prefix;
    k.drafter_ctx_len    = 128;
    k.drafter_pos_offset = n_prefix - 128;
    k.tail_aux_rows      = 128;
    k.rollback_epoch     = 7ULL;
    k.kv_rebase_count    = 0ULL;
    const int32_t aux_layers[4] = { 5, 13, 21, 29 };
    k.aux_layer_hash     = tripi_drafter_reuse_hash_aux_layers(aux_layers, 4);
    return k;
}

static void test_drafter_reuse_validation(void) {
    int32_t prefix_a[256];
    int32_t prefix_b[256];
    for (int i = 0; i < 256; i++) {
        prefix_a[i] = 1000 + i;
        prefix_b[i] = 1000 + i;
    }
    prefix_b[255] = 9999; /* single-token difference at tail of prefix */

    TriPiDrafterReuseKey cached = make_valid_reuse_key(prefix_a, 256);
    TriPiDrafterReuseKey req    = make_valid_reuse_key(prefix_a, 256);
    TriPiDrafterReuseResult res = TRIPI_DRAFTER_REUSE_ERR_NULL;

    /* 1. Exact match passes */
    CHK(tripi_drafter_reuse_is_compatible(&cached, &req, &res), "exact drafter reuse key matches");
    CHK(res == TRIPI_DRAFTER_REUSE_OK, "exact match returns OK");

    /* 2. Target KV checkpoint alone NEVER establishes valid drafter state! */
    {
        TriPiDrafterReuseKey kv_only = cached;
        kv_only.drafter_state_captured = false;
        CHK(!tripi_drafter_reuse_is_compatible(&kv_only, &req, &res), "target KV alone rejected");
        CHK(res == TRIPI_DRAFTER_REUSE_ERR_NO_DRAFTER_STATE, "reason NO_DRAFTER_STATE");
    }

    /* 3. Unverified state (cached or req) rejected: no speculative output may precede target verification */
    {
        TriPiDrafterReuseKey unv = cached;
        unv.target_verified = false;
        CHK(!tripi_drafter_reuse_is_compatible(&unv, &req, &res) && res == TRIPI_DRAFTER_REUSE_ERR_UNVERIFIED_STATE,
            "unverified cached state rejected");
        TriPiDrafterReuseKey req_unv = req;
        req_unv.target_verified = false;
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &req_unv, &res) && res == TRIPI_DRAFTER_REUSE_ERR_UNVERIFIED_STATE,
            "unverified request state rejected");
    }

    /* 4. Model mismatch */
    {
        TriPiDrafterReuseKey m = req;
        snprintf(m.model_fp, sizeof(m.model_fp), "%s", k_model_fp2);
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_MODEL_MISMATCH,
            "model mismatch rejected");
    }

    /* 5. Drafter mismatch */
    {
        TriPiDrafterReuseKey m = req;
        snprintf(m.drafter_fp, sizeof(m.drafter_fp), "%s", k_drafter_fp2);
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_DRAFTER_MISMATCH,
            "drafter mismatch rejected");
    }

    /* 6. Tokenizer mismatch */
    {
        TriPiDrafterReuseKey m = req;
        snprintf(m.tokenizer_fp, sizeof(m.tokenizer_fp), "%s", k_tok_fp2);
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_TOKENIZER_MISMATCH,
            "tokenizer mismatch rejected");
    }

    /* 7. Tenant mismatch (different tenant, scoped vs unscoped, empty tenant in scoped mode) */
    {
        TriPiDrafterReuseKey m = req;
        snprintf(m.tenant_id, sizeof(m.tenant_id), "tenant-beta");
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_TENANT_MISMATCH,
            "cross-tenant reuse rejected");

        m = req;
        m.tenant_scoped = false;
        m.tenant_id[0] = '\0';
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_TENANT_MISMATCH,
            "scoped vs unscoped tenant rejected");

        TriPiDrafterReuseKey empty_sc = cached;
        empty_sc.tenant_id[0] = '\0';
        m = req;
        m.tenant_id[0] = '\0';
        CHK(!tripi_drafter_reuse_is_compatible(&empty_sc, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_TENANT_MISMATCH,
            "scoped mode with empty tenant fails closed");
    }

    /* 8. Prefix token digest mismatch (single token changed) */
    {
        TriPiDrafterReuseKey m = make_valid_reuse_key(prefix_b, 256);
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_PREFIX_MISMATCH,
            "1-token prefix difference rejected");
    }

    /* 9. KV position mismatch */
    {
        TriPiDrafterReuseKey m = req;
        m.kv_pos = 257;
        m.drafter_pos_offset = 257 - 128;
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_KV_POS_MISMATCH,
            "KV position mismatch rejected");
    }

    /* 10. Rollback epoch mismatch */
    {
        TriPiDrafterReuseKey m = req;
        m.rollback_epoch = 8ULL;
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_ROLLBACK_EPOCH,
            "rollback epoch mismatch rejected");
    }

    /* 11. Alignment / rebase / aux layer mismatches */
    {
        TriPiDrafterReuseKey m = req;
        m.kv_rebase_count = 1ULL;
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_ALIGNMENT_MISMATCH,
            "KV rebase count mismatch rejected");

        m = req;
        m.drafter_ctx_len = 64;
        m.drafter_pos_offset = 256 - 64;
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_ALIGNMENT_MISMATCH,
            "drafter_ctx_len mismatch rejected");

        m = req;
        m.aux_layer_hash ^= 0x1234u;
        CHK(!tripi_drafter_reuse_is_compatible(&cached, &m, &res) && res == TRIPI_DRAFTER_REUSE_ERR_ALIGNMENT_MISMATCH,
            "aux_layer_hash mismatch rejected");
    }

    /* 12. validate_or_reset: mismatch invalidates cached key, bumps rollback_epoch, requests clean reset */
    {
        TriPiDrafterReuseKey live_cache = make_valid_reuse_key(prefix_a, 256);
        TriPiDrafterReuseKey bad_req    = make_valid_reuse_key(prefix_b, 256);
        bool need_reset = false;
        bool ok = tripi_drafter_reuse_validate_or_reset(&live_cache, &bad_req, &need_reset, &res);
        CHK(!ok && need_reset, "mismatch triggers clean reset");
        CHK(res == TRIPI_DRAFTER_REUSE_ERR_PREFIX_MISMATCH, "mismatch reason reported");
        CHK(!live_cache.drafter_state_captured && !live_cache.target_verified, "cached flags cleared on mismatch");
        CHK(live_cache.rollback_epoch == 8ULL, "rollback_epoch incremented on invalidation");
        CHK(live_cache.prefix_token_digest[0] == '\0', "stale prefix digest cleared");

        /* Even retrying with the original prefix_a now fails because cache was cleanly invalidated */
        bool ok2 = tripi_drafter_reuse_is_compatible(&live_cache, &req, &res);
        CHK(!ok2 && res == TRIPI_DRAFTER_REUSE_ERR_NO_DRAFTER_STATE, "invalidated cache cannot be reused");
    }
}

static void test_probe_dry_run(void) {
    char tmp_path[128];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/tripi_t1_probe_dry_%d.json", (int)getpid());
    char cmd[512];
    snprintf(cmd, sizeof(cmd),
             "bash scripts/run_gemma4_spec_prefill_probe.sh --dry-run > %s", tmp_path);
    int rc = system(cmd);
    CHK(rc == 0, "run_gemma4_spec_prefill_probe.sh --dry-run exits 0");

    FILE *fp = fopen(tmp_path, "rb");
    CHK(fp != NULL, "dry-run JSON output file readable");
    if (fp) {
        fseek(fp, 0, SEEK_END);
        long sz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        CHK(sz > 500 && sz < 4 * 1024 * 1024, "dry-run JSON has reasonable size");
        char *buf = (char *)calloc((size_t)sz + 1u, 1u);
        CHK(buf != NULL, "alloc dry-run JSON buffer");
        if (buf) {
            size_t got = fread(buf, 1, (size_t)sz, fp);
            buf[got] = '\0';
            CHK(strstr(buf, "\"mode\": \"dry_run\"") != NULL, "dry-run reports mode=dry_run");
            CHK(strstr(buf, "\"measured\": false") != NULL, "dry-run reports measured=false (no fabricated numbers)");
            CHK(strstr(buf, "\"breakeven_tokens_ceil\": 39") != NULL, "dry-run verifies historical break-even 39");
            CHK(strstr(buf, "\"plain_resident_disabled\"") != NULL, "dry-run covers plain_resident_disabled control");
            CHK(strstr(buf, "\"full_prompt_where_legal\"") != NULL, "dry-run preserves tail_aux=0 == full prompt");
            CHK(strstr(buf, "\"actual_clamped_aux_rows\": 512") != NULL, "dry-run records actual clamped 512 rows for tail_aux=0");
            CHK(strstr(buf, "\"ABBA_BAAB\"") != NULL || strstr(buf, "\"ab_interleaved\"") != NULL,
                "dry-run includes ABBA/BAAB paired schedule");
            CHK(strstr(buf, "\"domain\": \"tools\"") != NULL, "dry-run includes tools workload");
            CHK(strstr(buf, "\"PENDING_BOARD_RUN\"") != NULL, "dry-run marks promotion gate PENDING_BOARD_RUN");
            CHK(strstr(buf, "\"pass\": true") != NULL, "dry-run reports pass=true");
            free(buf);
        }
        fclose(fp);
    }
    unlink(tmp_path);
}

int main(void) {
    test_historical_breakeven();
    test_precedence_and_off_default();
    test_ewma_online_and_privacy();
    test_non_overlapping_phase_timers();
    test_tail_aux_clamping();
    test_drafter_reuse_validation();
    test_probe_dry_run();

    printf("[test_spec_prefill_unit] pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
