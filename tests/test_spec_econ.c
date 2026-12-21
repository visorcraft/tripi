/*
 * test_spec_econ.c - Speculative-decoding committed-token economics controller (tripi_spec_econ.h).
 *
 * The controller is header-only and dependency-free, so every case below is pure arithmetic on a
 * TriPiSpecEcon struct driven exactly the way the decode loops drive it:
 *   - PLD path: note_plain / note_pass / should_skip / open_window (fixed 12-step backoff window)
 *   - always-on strategies: gate_plain + judge (geometric policy: LOSS -> window -> off, doubling)
 *
 * The controller is host-independent: this file can also be linked with a main() that simply returns
 * test_spec_econ() to run the same checks off the board.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "tripi_spec_econ.h"
#include "test_harness.h"

#define PROBE_PASSES ((int)TRIPI_SPEC_ECON_PROBE_PASSES)
#define MIN_SAMPLES  ((int)TRIPI_SPEC_ECON_MIN_SAMPLES)

/* Deterministic LCG so the PLD-equivalence sweep is reproducible. */
static uint32_t g_seed = 0x12345678u;
static uint32_t rnd_u32(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed ^ (g_seed >> 16);
}
static double rnd_unit(void) { return (double)(rnd_u32() & 0xFFFFFFu) / (double)0x1000000u; }

/* Drain an open window with plain steps (through the loop-facing gate). Stores the window length. */
static int drain_window(TriPiSpecEcon *e, double plain_ms, int *out_w) {
    int w = 0;
    while (e->backoff_skip > 0) {
        EXPECT(tripi_spec_econ_reprobe_due(e) == false, "window still open: no probe may run yet (step %d)", w);
        EXPECT(tripi_spec_econ_gate_plain(e) == true, "open window must take a plain step (step %d)", w);
        tripi_spec_econ_note_plain(e, plain_ms);
        w++;
        EXPECT(w < 100000, "backoff window does not terminate (%d plain steps)", w);
    }
    EXPECT(tripi_spec_econ_reprobe_due(e) == true, "window drained: the next passes are the re-probe");
    *out_w = w;
    return 0;
}

/* Feed one speculative pass the way a gated loop does (note_pass, then judge). Sets *v when a verdict
 * was issued on this pass; returns 0 while too few samples exist or a pooled re-probe (which is
 * PROBE_PASSES passes) is still incomplete. */
static int feed_pass(TriPiSpecEcon *e, double pass_ms, int ntok, TriPiSpecEconVerdict *v) {
    tripi_spec_econ_note_pass(e, pass_ms, ntok);
    int issued = (e->probe_left == 0 && e->judged >= TRIPI_SPEC_ECON_MIN_SAMPLES);
    if (issued) *v = tripi_spec_econ_verdict(e);
    tripi_spec_econ_judge(e);
    return issued;
}

/* One re-probe after a drained window: PROBE_PASSES passes, only the last of which is judged. Stores
 * its verdict in *out_v and the window it opens in *out_window. */
static int reprobe(TriPiSpecEcon *e, double plain_ms, double pass_ms, int ntok,
                   int *out_window, TriPiSpecEconVerdict *out_v) {
    TriPiSpecEconVerdict v = TRIPI_SPEC_ECON_NEUTRAL;
    int issued = 0;
    for (int i = 0; i < PROBE_PASSES; i++) {
        EXPECT(tripi_spec_econ_gate_plain(e) == false, "re-probe: a speculative pass must be admitted (pass %d)", i);
        int now = feed_pass(e, pass_ms, ntok, &v);
        EXPECT(now == (i == PROBE_PASSES - 1), "pooled re-probe: only the last pass is judged (pass %d)", i);
        issued += now;
    }
    EXPECT(issued == 1, "pooled re-probe issues exactly one verdict (got %d)", issued);
    *out_v = v;
    return drain_window(e, plain_ms, out_window);
}

/* Seed the controller the way a gated loop does: warm-up pass, calibration step. */
static int seed_calibrated(TriPiSpecEcon *e, double plain_ms) {
    tripi_spec_econ_reset(e);
    EXPECT(tripi_spec_econ_gate_plain(e) == false, "warm-up pass runs speculative");       /* warm-up pass */
    tripi_spec_econ_note_pass(e, 1000.0, 1);                       /* cold and slow */
    tripi_spec_econ_judge(e);
    EXPECT(tripi_spec_econ_gate_plain(e) == true, "calibration step runs plain");          /* calibration step */
    tripi_spec_econ_note_plain(e, plain_ms);
    EXPECT(tripi_spec_econ_gate_plain(e) == false, "after the calibration step: speculative again");
    return 0;
}

/* Bootstrap: MIN_SAMPLES single passes; only the last one can be judged. Stores its verdict in *out_v. */
static int bootstrap(TriPiSpecEcon *e, double pass_ms, int ntok, TriPiSpecEconVerdict *out_v) {
    TriPiSpecEconVerdict v = TRIPI_SPEC_ECON_NEUTRAL;
    for (int i = 0; i < MIN_SAMPLES; i++) {
        int issued = feed_pass(e, pass_ms, ntok, &v);
        EXPECT(issued == (i == MIN_SAMPLES - 1), "never judged before MIN_SAMPLES (pass %d issued %d)", i, issued);
    }
    *out_v = v;
    return 0;
}

/* (i) spec 20% slower: LOSS, a window opens, repeated losses -> off with spacing 12, 24, 48, ... capped.
 * Every re-probe is PROBE_PASSES pooled passes judged on their own. */
static int spec_econ_loss(void) {
    TriPiSpecEcon e;
    const double plain = 10.0;
    int w = -1;
    TriPiSpecEconVerdict v = TRIPI_SPEC_ECON_NEUTRAL;
    EXPECT(seed_calibrated(&e, plain) == 0, "seed_calibrated");
    EXPECT(bootstrap(&e, 24.0, 2, &v) == 0, "bootstrap");           /* 12 ms/token = 1.2x plain */
    EXPECT(v == TRIPI_SPEC_ECON_LOSS, "(i) a 20%% slower strategy is judged LOSS");
    EXPECT(drain_window(&e, plain, &w) == 0, "drain the first window");
    EXPECT(w == 12, "(i) the first LOSS opens a 12-step window (got %d)", w);
    EXPECT(e.off == 0, "(i) the first LOSS does not switch the strategy off");
    EXPECT(e.off_events == 0, "(i) off_events stays 0 after the first LOSS");
    EXPECT(e.reprobes == 0, "(i) no re-probe taken yet");
    EXPECT(reprobe(&e, plain, 24.0, 2, &w, &v) == 0, "re-probe 1");  /* pooled re-probe: 1.2x again */
    EXPECT(v == TRIPI_SPEC_ECON_LOSS, "(i) a losing re-probe is LOSS");
    EXPECT(w == 24, "(i) spacing doubles to 24 (got %d)", w);
    EXPECT(e.off == 1, "(i) LOSS on the re-probe switches the strategy off");
    EXPECT(e.off_events == 1, "(i) one on -> off transition");
    EXPECT(e.reprobes == 1, "(i) one re-probe counted");
    static const int expect_gap[] = { 48, 96, 192, 256, 256, 256 };
    for (size_t i = 0; i < sizeof(expect_gap) / sizeof(expect_gap[0]); i++) {
        EXPECT(reprobe(&e, plain, 24.0, 2, &w, &v) == 0, "re-probe %zu", i + 2);
        EXPECT(v == TRIPI_SPEC_ECON_LOSS, "(i) re-probe %zu is LOSS", i + 2);
        EXPECT(w == expect_gap[i], "(i) re-probe spacing #%zu: got %d, want %d", i + 2, w, expect_gap[i]);
        EXPECT(e.off == 1, "(i) the strategy stays off");
        EXPECT(e.off_events == 1, "(i) no re-count while already off");     /* no re-count while already off */
    }
    EXPECT(e.reprobes == 7, "(i) one re-probe per window (got %llu)", (unsigned long long)e.reprobes);
    EXPECT(e.skipped_steps == 12 + 24 + 48 + 96 + 192 + 256 + 256 + 256,
           "(i) skipped_steps %llu", (unsigned long long)e.skipped_steps);
    EXPECT(e.gap == TRIPI_SPEC_ECON_GAP_MAX, "(i) spacing capped at GAP_MAX (got %u)", e.gap);
    EXPECT(e.passes == (uint64_t)(1 + MIN_SAMPLES + 7 * PROBE_PASSES),
           "(i) passes %llu (warm-up + bootstrap + re-probes)", (unsigned long long)e.passes);
    EXPECT(e.last_ratio_x1000 > 1199.0 && e.last_ratio_x1000 < 1201.0,
           "(i) last ratio %.3f (12 ms/token vs 10 ms plain)", e.last_ratio_x1000);
    printf("    [spec-econ] loss: spacing 12,24,48,96,192,256(cap); off_events=%llu skipped=%llu\n",
           (unsigned long long)e.off_events, (unsigned long long)e.skipped_steps);
    return 0;
}

/* (ii) spec 20% faster: never skips, never off. */
static int spec_econ_win(void) {
    TriPiSpecEcon e;
    tripi_spec_econ_reset(&e);
    const double plain = 10.0;
    tripi_spec_econ_note_plain(&e, plain);
    for (int i = 0; i < 2000; i++) {
        EXPECT(tripi_spec_econ_should_skip(&e) == false, "(ii) a winner is never asked to skip (pass %d)", i);
        tripi_spec_econ_note_pass(&e, 16.0, 2);                   /* 8 ms/token = 0.8x plain */
        tripi_spec_econ_judge(&e);
        if (i + 1 >= MIN_SAMPLES) {
            EXPECT(tripi_spec_econ_verdict(&e) == TRIPI_SPEC_ECON_WIN, "(ii) verdict must be WIN (pass %d)", i);
        }
    }
    EXPECT(e.off == 0, "(ii) a winner is never off");
    EXPECT(e.off_events == 0, "(ii) a winner has no on -> off transition");
    EXPECT(e.skipped_steps == 0, "(ii) a winner skips no step");
    EXPECT(e.reprobes == 0, "(ii) a winner is never re-probed");
    EXPECT(e.backoff_skip == 0, "(ii) no backoff window");
    EXPECT(e.passes == 2000, "(ii) passes %llu", (unsigned long long)e.passes);
    EXPECT(e.committed == 4000, "(ii) committed %llu", (unsigned long long)e.committed);
    printf("    [spec-econ] win: 2000 passes (0.8x), no skip, no off\n");
    return 0;
}

/* (ii-b) A healthy winner with frequent zero-accept passes (full pass cost for a single token) must not
 * be pushed into backoff windows: with a plain step of 10 ms a pass costs ~24-26 ms regardless of how many
 * drafts are accepted; 3 of 4 passes commit 4 tokens (0.6x per token), every 4th pass commits 1. */
static int spec_econ_win_zero_accept(void) {
    TriPiSpecEcon e;
    const double plain = 10.0;
    EXPECT(seed_calibrated(&e, plain) == 0, "seed_calibrated");
    for (int i = 0; i < 4000; i++) {
        EXPECT(tripi_spec_econ_gate_plain(&e) == false, "(ii-b) no plain step for a winner with zero-accept passes (pass %d)", i);
        int ntok = ((i % 4) == 3) ? 1 : 4;                        /* 25% zero-accept passes */
        tripi_spec_econ_note_pass(&e, 24.0 + 0.5 * (double)ntok, ntok);   /* cost depends on draft width, not acceptance */
        tripi_spec_econ_judge(&e);
    }
    EXPECT(e.off == 0, "(ii-b) zero-accept passes must not switch a winner off");
    EXPECT(e.off_events == 0, "(ii-b) zero-accept passes cause no on -> off transition");
    EXPECT(e.skipped_steps == 0, "(ii-b) zero-accept passes open no window");
    EXPECT(e.passes == 4001, "(ii-b) passes %llu", (unsigned long long)e.passes);
    printf("    [spec-econ] win with 25%% zero-accept passes: %llu passes, no window, no off\n",
           (unsigned long long)e.passes);
    return 0;
}

/* (iii) after losses then wins, recovers to always-on within 3 consecutive WIN passes. */
static int spec_econ_recover(void) {
    TriPiSpecEcon e;
    const double plain = 10.0;
    int w = -1;
    TriPiSpecEconVerdict v = TRIPI_SPEC_ECON_NEUTRAL;
    EXPECT(seed_calibrated(&e, plain) == 0, "seed_calibrated");
    EXPECT(bootstrap(&e, 24.0, 2, &v) == 0, "bootstrap");
    EXPECT(v == TRIPI_SPEC_ECON_LOSS, "(iii) the losing start is LOSS");
    EXPECT(drain_window(&e, plain, &w) == 0, "drain the first window");
    for (int i = 0; i < 4; i++) {                                 /* off at 24, then 48, 96, 192 */
        EXPECT(reprobe(&e, plain, 24.0, 2, &w, &v) == 0, "losing re-probe %d", i);
    }
    EXPECT(v == TRIPI_SPEC_ECON_LOSS && w == 192, "(iii) still losing at spacing 192 (verdict %d, window %d)", v, w);
    EXPECT(e.off == 1, "(iii) off after the losing re-probes");
    EXPECT(e.gap == 192, "(iii) spacing 192 (got %u)", e.gap);
    int wins = 0;
    while (e.off || wins == 0) {
        if (tripi_spec_econ_should_skip(&e)) {
            tripi_spec_econ_note_plain(&e, plain);
            continue;
        }
        EXPECT(tripi_spec_econ_gate_plain(&e) == false, "(iii) the re-probe pass must be admitted");
        (void)feed_pass(&e, 16.0, 2, &v);                         /* 0.8x plain */
        wins++;
        EXPECT(wins < 100, "(iii) no recovery within 100 WIN passes");
    }
    EXPECT(wins <= 3, "(iii) back to always-on within 3 WIN passes (took %d)", wins);
    EXPECT(v == TRIPI_SPEC_ECON_WIN, "(iii) the recovering verdict is WIN");
    EXPECT(e.off == 0, "(iii) on again");
    EXPECT(e.gap == TRIPI_SPEC_ECON_GAP_MIN, "(iii) spacing reset to GAP_MIN (got %u)", e.gap);
    for (int i = 0; i < 500; i++) {
        EXPECT(tripi_spec_econ_should_skip(&e) == false, "(iii) always-on after recovery (pass %d)", i);
        tripi_spec_econ_note_pass(&e, 16.0, 2);
        tripi_spec_econ_judge(&e);
    }
    EXPECT(e.off == 0, "(iii) stays on");
    EXPECT(e.off_events == 1, "(iii) exactly one on -> off transition");
    printf("    [spec-econ] recover: back to always-on after %d WIN pass(es)\n", wins);
    return 0;
}

/* (iv) 10,000 plain steps with a permanently losing strategy: probe overhead <= 1.5% of steps. */
static int spec_econ_overhead(void) {
    TriPiSpecEcon e;
    const double plain = 10.0;
    EXPECT(seed_calibrated(&e, plain) == 0, "seed_calibrated");
    long plain_steps = 1, probes = 0;
    double t = plain;
    while (plain_steps < 10000) {
        EXPECT(plain_steps + probes < 200000, "(iv) 10,000 plain steps not reached (%ld + %ld loop iterations)",
               plain_steps, probes);
        if (tripi_spec_econ_gate_plain(&e)) {
            tripi_spec_econ_note_plain(&e, plain);
            plain_steps++;
            t += plain;
        } else {
            /* losing probe: 1 committed token costing 1.2x a plain step */
            tripi_spec_econ_note_pass(&e, 12.0, 1);
            tripi_spec_econ_judge(&e);
            probes++;
            t += 12.0;
        }
    }
    /* Equal-token comparison: the gated run produced (plain_steps + probes) tokens in t; the ungated
     * losing strategy would have needed (plain_steps + probes) * (1.2 x plain) for the same tokens. */
    long toks = plain_steps + probes;
    double pass_frac = (double)probes / (double)toks;
    double time_overhead = (t - (double)toks * plain) / ((double)toks * plain);
    EXPECT(pass_frac <= 0.015, "(iv) probe passes are %.3f%% of the steps (> 1.5%%)", 100.0 * pass_frac);
    EXPECT(time_overhead <= 0.015, "(iv) time overhead is %.3f%% (> 1.5%%)", 100.0 * time_overhead);
    EXPECT(e.off == 1, "(iv) a permanent loser ends up off");
    printf("    [spec-econ] overhead: %ld probes / %ld steps = %.3f%% passes, %.3f%% time (ungated loss would be 20%%)\n",
           probes, toks, 100.0 * pass_frac, 100.0 * time_overhead);
    return 0;
}

/* (v) break-even speculation (ratio 1.0) is NEUTRAL and never gated. */
static int spec_econ_neutral(void) {
    TriPiSpecEcon e;
    tripi_spec_econ_reset(&e);
    tripi_spec_econ_note_plain(&e, 10.0);
    for (int i = 0; i < 1000; i++) {
        EXPECT(tripi_spec_econ_should_skip(&e) == false, "(v) break-even speculation is never skipped (pass %d)", i);
        tripi_spec_econ_note_pass(&e, 20.0, 2);
        tripi_spec_econ_judge(&e);
        if (i + 1 >= MIN_SAMPLES) {
            EXPECT(tripi_spec_econ_verdict(&e) == TRIPI_SPEC_ECON_NEUTRAL, "(v) verdict must be NEUTRAL (pass %d)", i);
        }
    }
    EXPECT(e.off == 0, "(v) break-even speculation is never off");
    EXPECT(e.skipped_steps == 0, "(v) break-even speculation skips no step");
    printf("    [spec-econ] neutral: never gated\n");
    return 0;
}

/* (vi) PLD verdict (note_pass): no plain reference -> WIN (k-recovery semantics); WIN/NEUTRAL/LOSS on
 * each side of the 0.95x / 1.08x thresholds. */
static int spec_econ_thresholds(void) {
    TriPiSpecEcon e;
    tripi_spec_econ_reset(&e);
    EXPECT(tripi_spec_econ_note_pass(&e, 100.0, 1) == TRIPI_SPEC_ECON_WIN,
           "(vi) no plain reference yet -> WIN");                 /* cold and slow: no reference yet */
    tripi_spec_econ_reset(&e);
    tripi_spec_econ_note_plain(&e, 10.0);
    EXPECT(tripi_spec_econ_note_pass(&e, 18.9, 2) == TRIPI_SPEC_ECON_WIN,
           "(vi) 9.45 ms/tok < 0.95x -> WIN");                    /* 9.45 ms/tok  < 0.95x */
    tripi_spec_econ_reset(&e);
    tripi_spec_econ_note_plain(&e, 10.0);
    EXPECT(tripi_spec_econ_note_pass(&e, 19.1, 2) == TRIPI_SPEC_ECON_NEUTRAL,
           "(vi) 9.55 ms/tok -> NEUTRAL");                        /* 9.55 ms/tok */
    tripi_spec_econ_reset(&e);
    tripi_spec_econ_note_plain(&e, 10.0);
    EXPECT(tripi_spec_econ_note_pass(&e, 21.5, 2) == TRIPI_SPEC_ECON_NEUTRAL,
           "(vi) 10.75 ms/tok -> NEUTRAL");                       /* 10.75 ms/tok */
    tripi_spec_econ_reset(&e);
    tripi_spec_econ_note_plain(&e, 10.0);
    EXPECT(tripi_spec_econ_note_pass(&e, 21.7, 2) == TRIPI_SPEC_ECON_LOSS,
           "(vi) 10.85 ms/tok > 1.08x -> LOSS");                  /* 10.85 ms/tok > 1.08x */
    EXPECT(e.last_ratio_x1000 > 1084.0 && e.last_ratio_x1000 < 1086.0,
           "(vi) last ratio %.3f (want 1085)", e.last_ratio_x1000);
    printf("    [spec-econ] thresholds: WIN/NEUTRAL/LOSS on each side of 0.95x / 1.08x\n");
    return 0;
}

/* (vii) PLD refactor equivalence: the legacy loop-local controller (transcribed from the pre-W1 PLD loop)
 * and the shared struct, fed the same random stream of PLD proposals / acceptance / timings, must take
 * identical decisions (skip, eff_k, backoff window, EMAs) at every iteration. */
static int spec_econ_pld_equivalence(void) {
    const int base_k = 6;
    /* legacy locals */
    int l_eff_k = base_k, l_zero_streak = 0, l_backoff_skip = 0;
    double l_ema_plain = 0.0, l_ema_spec = 0.0;
    /* refactored loop: k-halving stays local, EWMA + window live in the shared struct */
    int n_eff_k = base_k, n_zero_streak = 0;
    TriPiSpecEcon e;
    tripi_spec_econ_reset(&e);
    long iters = 0, spec_iters = 0, plain_iters = 0, window_opens = 0;
    uint64_t skipped_expected = 0;

    for (int i = 0; i < 300000; i++) {
        EXPECT(l_eff_k == n_eff_k, "(vii) eff_k iter %d", i);
        EXPECT(l_backoff_skip == e.backoff_skip, "(vii) backoff window iter %d", i);
        int rem = 1 + (int)(rnd_u32() % 200);
        int max_d = 1 + (int)(rnd_u32() % 16);
        int md_l = (max_d > l_eff_k) ? l_eff_k : max_d;
        int md_n = (max_d > n_eff_k) ? n_eff_k : max_d;
        if (md_l > rem - 1) md_l = rem - 1;
        if (md_n > rem - 1) md_n = rem - 1;
        int kd_prop = (md_l > 0 && rnd_unit() < 0.7) ? (1 + (int)(rnd_u32() % (uint32_t)md_l)) : 0;
        int kd_l = 0, kd_n = 0;
        int l_prev_skip = l_backoff_skip;
        /* legacy: if (backoff_skip > 0) backoff_skip--; else if (max_d > 0) kd = propose(...) */
        if (l_backoff_skip > 0) l_backoff_skip--;
        else if (md_l > 0) kd_l = kd_prop;
        /* new: if (should_skip()) {} else if (max_d > 0) kd = propose(...) */
        if (tripi_spec_econ_should_skip(&e)) {
            /* plain step follows */
        } else if (md_n > 0) {
            kd_n = kd_prop;
        }
        EXPECT(l_backoff_skip == e.backoff_skip, "(vii) backoff window after should_skip, iter %d", i);
        EXPECT(kd_l == kd_n, "(vii) proposal decision iter %d", i);
        iters++;
        if (kd_l <= 0) {
            double ms = 5.0 + 10.0 * rnd_unit();
            l_ema_plain = (l_ema_plain <= 0.0) ? ms : (0.8 * l_ema_plain + 0.2 * ms);
            tripi_spec_econ_note_plain(&e, ms);
            EXPECT(l_ema_plain == e.ema_plain_ms, "(vii) plain EWMA iter %d", i);
            plain_iters++;
            if (l_prev_skip > 0) skipped_expected++;
            EXPECT(e.skipped_steps == skipped_expected, "(vii) skipped_steps iter %d", i);
            continue;
        }
        spec_iters++;
        int m_ver = 1 + kd_l;
        int a = 1 + (int)(rnd_u32() % (uint32_t)m_ver);
        double pass_ms = (double)(4 + rnd_u32() % 40);
        /* legacy controller (verbatim arithmetic from the old loop) */
        double tok_ms = pass_ms / (double)a;
        l_ema_spec = (l_ema_spec <= 0.0) ? tok_ms : (0.7 * l_ema_spec + 0.3 * tok_ms);
        if (a == 1) {
            l_zero_streak++;
            if (l_eff_k > 2) l_eff_k = (l_eff_k + 1) / 2;
            if (l_zero_streak >= 3 || (l_ema_plain > 0.0 && l_ema_spec > 1.08 * l_ema_plain)) {
                l_backoff_skip = 12;
                l_zero_streak = 0;
                window_opens++;
            }
        } else {
            l_zero_streak = 0;
            if (l_eff_k < base_k && (l_ema_plain <= 0.0 || l_ema_spec < 0.95 * l_ema_plain)) l_eff_k++;
        }
        /* refactored controller */
        TriPiSpecEconVerdict v = tripi_spec_econ_note_pass(&e, pass_ms, a);
        if (a == 1) {
            n_zero_streak++;
            if (n_eff_k > 2) n_eff_k = (n_eff_k + 1) / 2;
            if (n_zero_streak >= 3 || v == TRIPI_SPEC_ECON_LOSS) {
                tripi_spec_econ_open_window(&e, 12);
                n_zero_streak = 0;
            }
        } else {
            n_zero_streak = 0;
            if (n_eff_k < base_k && v == TRIPI_SPEC_ECON_WIN) n_eff_k++;
        }
        EXPECT(l_ema_spec == e.ema_spec_tok_ms, "(vii) spec EWMA iter %d", i);
        EXPECT(l_backoff_skip == e.backoff_skip, "(vii) backoff window after note_pass, iter %d", i);
        EXPECT(l_zero_streak == n_zero_streak, "(vii) zero streak iter %d", i);
        EXPECT(l_eff_k == n_eff_k, "(vii) eff_k after note_pass, iter %d", i);
        /* A window opening is a re-probe on the next speculative pass; PLD never pools passes. */
        if (l_backoff_skip > 0) {
            EXPECT(e.reprobe_pending == 1, "(vii) re-probe pending after a window, iter %d", i);
            EXPECT(e.probe_left == 0, "(vii) PLD never pools passes, iter %d", i);
        }
    }
    EXPECT(window_opens > 100, "(vii) the sweep opened %ld backoff windows", window_opens);
    EXPECT(spec_iters > 1000 && plain_iters > 1000, "(vii) %ld spec / %ld plain iterations", spec_iters, plain_iters);
    EXPECT(e.off == 0 && e.off_events == 0,
           "(vii) the PLD path never uses the geometric policy (off=%d off_events=%llu)", e.off,
           (unsigned long long)e.off_events);
    printf("    [spec-econ] PLD equivalence: %ld iters (%ld spec, %ld plain, %ld windows) identical decisions\n",
           iters, spec_iters, plain_iters, window_opens);
    return 0;
}

/* (viii) Loop-facing sequencing: unjudged warm-up pass, then one timed calibration step (which drops the
 * warm-up sample), then MIN_SAMPLES passes before the first verdict; after a LOSS the window and the
 * pooled re-probe are served through the same calls. */
static int spec_econ_gate_plain_sequence(void) {
    TriPiSpecEcon e;
    int w = -1;
    tripi_spec_econ_reset(&e);
    EXPECT(tripi_spec_econ_gate_plain(&e) == false, "(viii) warm-up pass runs speculative");      /* warm-up pass */
    EXPECT(e.warmup == 0, "(viii) warm-up consumed");
    EXPECT(tripi_spec_econ_note_pass(&e, 1000.0, 1) == TRIPI_SPEC_ECON_WIN,
           "(viii) cold and slow: no reference yet -> WIN");       /* cold and slow: no reference yet */
    tripi_spec_econ_judge(&e);
    EXPECT(e.off == 0 && e.backoff_skip == 0, "(viii) the unjudged warm-up sample opens no window");
    EXPECT(tripi_spec_econ_gate_plain(&e) == true, "(viii) calibration step runs plain");         /* calibration step */
    EXPECT(e.ema_spec_ms == 0.0 && e.ema_spec_tok == 0.0 && e.judged == 0,
           "(viii) warm-up sample dropped");                      /* warm-up sample dropped */
    tripi_spec_econ_note_plain(&e, 10.0);
    for (int i = 0; i < MIN_SAMPLES - 1; i++) {
        EXPECT(tripi_spec_econ_gate_plain(&e) == false, "(viii) on, not judged yet (pass %d)", i);  /* on, not judged yet */
        tripi_spec_econ_note_pass(&e, 24.0, 2);                     /* 1.2x plain */
        tripi_spec_econ_judge(&e);
        EXPECT(e.backoff_skip == 0, "(viii) no window before MIN_SAMPLES (pass %d)", i);
    }
    EXPECT(tripi_spec_econ_gate_plain(&e) == false, "(viii) the pass carrying the first verdict is admitted");
    tripi_spec_econ_note_pass(&e, 24.0, 2);                         /* first verdict */
    EXPECT(tripi_spec_econ_verdict(&e) == TRIPI_SPEC_ECON_LOSS, "(viii) first verdict is LOSS");
    tripi_spec_econ_judge(&e);
    EXPECT(e.backoff_skip == 12, "(viii) 12-step window (got %d)", e.backoff_skip);
    EXPECT(e.probe_left == PROBE_PASSES && e.reprobe_pending == 1, "(viii) pooled re-probe armed");
    EXPECT(drain_window(&e, 10.0, &w) == 0, "drain the window");
    EXPECT(w == 12, "(viii) the window is 12 plain steps (got %d)", w);
    EXPECT(e.skipped_steps == 12, "(viii) skipped_steps %llu", (unsigned long long)e.skipped_steps);
    EXPECT(tripi_spec_econ_gate_plain(&e) == false, "(viii) re-probe may run");  /* re-probe may run */
    tripi_spec_econ_note_pass(&e, 16.0, 4);                         /* probe pass 1: pooled, unjudged */
    tripi_spec_econ_judge(&e);
    EXPECT(e.off == 0 && e.backoff_skip == 0 && e.reprobes == 1,
           "(viii) pooled probe pass 1 is not judged");
    tripi_spec_econ_note_pass(&e, 16.0, 4);                         /* probe pass 2: pooled sample = 0.4x */
    tripi_spec_econ_judge(&e);
    EXPECT(e.off == 0 && e.backoff_skip == 0, "(viii) the winning pooled re-probe reopens nothing");
    EXPECT(e.last_ratio_x1000 > 399.0 && e.last_ratio_x1000 < 401.0,
           "(viii) pooled ratio %.3f (want 0.4x)", e.last_ratio_x1000);
    for (int i = 0; i < 200; i++) {
        EXPECT(tripi_spec_econ_gate_plain(&e) == false, "(viii) always-on after the re-probe (pass %d)", i);
        tripi_spec_econ_note_pass(&e, 16.0, 4);
        tripi_spec_econ_judge(&e);
    }
    EXPECT(e.off == 0 && e.skipped_steps == 12, "(viii) no further skipped steps");
    printf("    [spec-econ] gate_plain: warm-up, calibration, %d samples, 12-step window, pooled re-probe\n",
           MIN_SAMPLES);
    return 0;
}

/* (ix) Multi-width adaptive convergence across workload classes:
 *   - Streamed MoE {0,1,2}: k=1 wins (NVMe expert union explodes at k=2)
 *   - Resident MoE {0,1,2,3}: k=2 wins
 *   - Dense CPU {0,2,3,4}: k=4 wins
 *   - Losing workload {0,1,2,3}: k=0 (plain) wins */
static int spec_econ_adaptive_convergence(void) {
    /* Streamed MoE: plain=100ms/1tok (0.010 tok/ms), k=1: 120ms/1.8tok (0.015), k=2: 260ms/2.2tok (0.0085) */
    {
        TriPiSpecEcon e;
        const int cands[] = { 0, 1, 2 };
        tripi_spec_econ_init_widths(&e, cands, 3, 2);
        for (int step = 0; step < 60; step++) {
            int k = tripi_spec_econ_select_k(&e);
            double ms = (k == 0) ? 100.0 : ((k == 1) ? 120.0 : 260.0);
            int tok = (k == 0) ? 1 : ((k == 1) ? 2 : 2);
            if (k == 1 && (step % 5 == 0)) tok = 1; /* avg ~1.8 tok -> 0.015 tok/ms */
            tripi_spec_econ_note_width_pass(&e, k, ms, tok);
        }
        EXPECT(tripi_spec_econ_active_k(&e) == 1,
               "(ix) streamed MoE must converge to k=1 (got %d)", tripi_spec_econ_active_k(&e));
        EXPECT(e.off == 0, "(ix) streamed MoE k=1 is not off");
    }
    /* Resident MoE: plain=10ms/1tok, k=1: 16ms/1.5, k=2: 20ms/3, k=3: 32ms/3 */
    {
        TriPiSpecEcon e;
        const int cands[] = { 0, 1, 2, 3 };
        tripi_spec_econ_init_widths(&e, cands, 4, 3);
        for (int step = 0; step < 60; step++) {
            int k = tripi_spec_econ_select_k(&e);
            double ms = (k == 0) ? 10.0 : ((k == 1) ? 16.0 : ((k == 2) ? 20.0 : 32.0));
            int tok = (k == 0) ? 1 : ((k == 1) ? 2 : 3);
            tripi_spec_econ_note_width_pass(&e, k, ms, tok);
        }
        EXPECT(tripi_spec_econ_active_k(&e) == 2,
               "(ix) resident MoE must converge to k=2 (got %d)", tripi_spec_econ_active_k(&e));
    }
    /* Dense CPU {0,2,3,4}: k=4 wins (4.5 tok in 20ms = 0.225 tok/ms vs plain 0.10) */
    {
        TriPiSpecEcon e;
        const int cands[] = { 0, 2, 3, 4 };
        tripi_spec_econ_init_widths(&e, cands, 4, 2);
        for (int step = 0; step < 60; step++) {
            int k = tripi_spec_econ_select_k(&e);
            double ms = (k == 0) ? 10.0 : ((k == 2) ? 16.0 : ((k == 3) ? 18.0 : 20.0));
            int tok = (k == 0) ? 1 : ((k == 2) ? 3 : ((k == 3) ? 4 : 5));
            tripi_spec_econ_note_width_pass(&e, k, ms, tok);
        }
        EXPECT(tripi_spec_econ_active_k(&e) == 4,
               "(ix) dense CPU must converge to k=4 (got %d)", tripi_spec_econ_active_k(&e));
    }
    /* Permanently losing workload {0,1,2,3}: k=0 (plain) wins */
    {
        TriPiSpecEcon e;
        const int cands[] = { 0, 1, 2, 3 };
        tripi_spec_econ_init_widths(&e, cands, 4, 2);
        for (int step = 0; step < 80; step++) {
            int k = tripi_spec_econ_select_k(&e);
            double ms = (k == 0) ? 10.0 : (14.0 + 4.0 * (double)k);
            int tok = 1;
            tripi_spec_econ_note_width_pass(&e, k, ms, tok);
        }
        EXPECT(tripi_spec_econ_active_k(&e) == 0,
               "(ix) losing workload must converge to k=0 plain (got %d)", tripi_spec_econ_active_k(&e));
        EXPECT(e.off == 1 && e.off_events >= 1, "(ix) k=0 marks strategy off");
    }
    printf("    [spec-econ] adaptive convergence: streamed->k1, resident->k2, dense->k4, loser->k0\n");
    return 0;
}

/* (x) Hysteresis guard: a candidate with only a 3% advantage (< 5% hysteresis margin) must not cause
 * switching/oscillation after initial selection. */
static int spec_econ_adaptive_hysteresis(void) {
    TriPiSpecEcon e;
    const int cands[] = { 0, 1, 2 };
    tripi_spec_econ_init_widths(&e, cands, 3, 2);
    /* During calibration, k=2 is clearly best (20ms / 3 tok = 0.15 tok/ms vs k=1 18ms / 2 = 0.111). */
    for (int step = 0; step < 10; step++) {
        int k = tripi_spec_econ_select_k(&e);
        double ms = (k == 0) ? 10.0 : ((k == 1) ? 18.0 : 20.0);
        int tok = (k == 0) ? 1 : ((k == 1) ? 2 : 3);
        tripi_spec_econ_note_width_pass(&e, k, ms, tok);
    }
    EXPECT(tripi_spec_econ_active_k(&e) == 2, "(x) initial best is k=2");
    uint64_t sw0 = e.width_switches;
    /* Now k=1 becomes only 2.5% faster than k=2 (13.0ms / 2 = 0.1538 vs 20.0ms / 3 = 0.1500):
     * below the 5% hysteresis margin, so re-probes must not switch away from k=2. */
    for (int step = 0; step < 300; step++) {
        int k = tripi_spec_econ_select_k(&e);
        double ms = (k == 0) ? 10.0 : ((k == 1) ? 13.0 : 20.0);
        int tok = (k == 0) ? 1 : ((k == 1) ? 2 : 3);
        tripi_spec_econ_note_width_pass(&e, k, ms, tok);
    }
    EXPECT(tripi_spec_econ_active_k(&e) == 2,
           "(x) hysteresis must keep k=2 under <5%% margin (got %d)", tripi_spec_econ_active_k(&e));
    EXPECT(e.width_switches == sw0,
           "(x) no width switches under <5%% margin (got %llu -> %llu)",
           (unsigned long long)sw0, (unsigned long long)e.width_switches);
    EXPECT(e.reprobes >= 1, "(x) periodic re-probes ran (%llu)", (unsigned long long)e.reprobes);
    printf("    [spec-econ] adaptive hysteresis: 0 switches over 300 passes under 2.5%% delta (%llu re-probes)\n",
           (unsigned long long)e.reprobes);
    return 0;
}

/* (xi) Periodic re-probe adapts to a mid-generation regime shift: starts with k=2 optimal,
 * then acceptance collapses so k=0 (plain) wins, then high acceptance returns so k=3 wins. */
static int spec_econ_adaptive_regime_shift(void) {
    TriPiSpecEcon e;
    const int cands[] = { 0, 1, 2, 3 };
    tripi_spec_econ_init_widths(&e, cands, 4, 2);
    /* Phase 1: k=2 wins (20ms / 3 tok = 0.15 tok/ms) */
    for (int step = 0; step < 30; step++) {
        int k = tripi_spec_econ_select_k(&e);
        double ms = (k == 0) ? 10.0 : ((k == 1) ? 18.0 : ((k == 2) ? 20.0 : 34.0));
        int tok = (k == 0) ? 1 : ((k == 1) ? 2 : 3);
        tripi_spec_econ_note_width_pass(&e, k, ms, tok);
    }
    EXPECT(tripi_spec_econ_active_k(&e) == 2, "(xi) phase 1 selects k=2 (got %d)", tripi_spec_econ_active_k(&e));
    /* Phase 2: acceptance collapses (every speculative pass commits 1 tok in 20+ms -> k=0 plain wins) */
    for (int step = 0; step < 40; step++) {
        int k = tripi_spec_econ_select_k(&e);
        double ms = (k == 0) ? 10.0 : (16.0 + 4.0 * (double)k);
        int tok = 1;
        tripi_spec_econ_note_width_pass(&e, k, ms, tok);
    }
    EXPECT(tripi_spec_econ_active_k(&e) == 0, "(xi) phase 2 adapts to k=0 plain (got %d)", tripi_spec_econ_active_k(&e));
    /* Phase 3: high acceptance returns (k=3 commits 4 tok in 20ms = 0.20 tok/ms) */
    for (int step = 0; step < 300; step++) {
        int k = tripi_spec_econ_select_k(&e);
        double ms = (k == 0) ? 10.0 : ((k == 1) ? 14.0 : ((k == 2) ? 18.0 : 20.0));
        int tok = (k == 0) ? 1 : (k + 1);
        tripi_spec_econ_note_width_pass(&e, k, ms, tok);
    }
    EXPECT(tripi_spec_econ_active_k(&e) == 3, "(xi) phase 3 re-probes and adapts to k=3 (got %d)", tripi_spec_econ_active_k(&e));
    EXPECT(e.off == 0, "(xi) phase 3 is back on");
    printf("    [spec-econ] adaptive regime shift: k=2 -> k=0 -> k=3 (switches=%llu reprobes=%llu)\n",
           (unsigned long long)e.width_switches, (unsigned long long)e.reprobes);
    return 0;
}

/* (xiii) Patch 6: a=0 / a=1 boundaries, right-censored trials (first rejection, partial, full),
 * shared acceptance across widths, and smoothed Beta-prior alpha_upper parking guard. */
static int spec_econ_censored_acceptance(void) {
    /* Expected tokens E_k(a) iterative geometric sum boundaries */
    EXPECT(fabs(tripi_spec_econ_expected_tok(0, 0.0) - 1.0) < 1e-12, "(xiii) E_0(0) == 1");
    EXPECT(fabs(tripi_spec_econ_expected_tok(4, 0.0) - 1.0) < 1e-12, "(xiii) E_4(0) == 1");
    EXPECT(fabs(tripi_spec_econ_expected_tok(4, 1.0) - 5.0) < 1e-12, "(xiii) E_4(1) == 5");
    EXPECT(fabs(tripi_spec_econ_expected_tok(3, 0.5) - 1.875) < 1e-12, "(xiii) E_3(0.5) == 1.875");

    TriPiSpecEcon e;
    const int cands[] = { 0, 1, 2, 3 };
    tripi_spec_econ_init_widths(&e, cands, 4, 2);
    e.warmup = 0;

    /* First rejection at k=3: s=0 -> t=1 (right-censored!) */
    tripi_spec_econ_note_width_pass_ex(&e, 3, 20.0, 1, 0, TRIPI_SPEC_PASS_STEADY);
    EXPECT(fabs(e.req_hits - 0.0) < 1e-12, "(xiii) first rejection hits=0 (got %.6f)", e.req_hits);
    EXPECT(fabs(e.req_trials - 1.0) < 1e-12, "(xiii) first rejection trials=1 (got %.6f)", e.req_trials);
    EXPECT(fabs(tripi_spec_econ_acc_hat(&e) - 0.0) < 1e-12, "(xiii) a_hat == 0 after first rejection");
    /* Smoothed Beta(1,1) 1-SE upper bound avoids a=0 -> SE=0 lock-in */
    double u1 = tripi_spec_econ_acc_upper(&e);
    EXPECT(u1 > 0.5 && u1 < 0.7, "(xiii) alpha_upper avoids a=0 lock-in (got %.4f)", u1);

    /* Partial acceptance at k=3: s=1 -> t=2 */
    tripi_spec_econ_init_widths(&e, cands, 4, 2);
    e.warmup = 0;
    tripi_spec_econ_note_width_pass_ex(&e, 3, 20.0, 2, 1, TRIPI_SPEC_PASS_STEADY);
    EXPECT(fabs(e.req_hits - 1.0) < 1e-12 && fabs(e.req_trials - 2.0) < 1e-12,
           "(xiii) partial acceptance s=1,k=3 -> t=2 (got %.3f/%.3f)", e.req_hits, e.req_trials);

    /* Full acceptance at k=3: s=3 -> t=3 (no miss trial!) */
    tripi_spec_econ_init_widths(&e, cands, 4, 2);
    e.warmup = 0;
    tripi_spec_econ_note_width_pass_ex(&e, 3, 20.0, 4, 3, TRIPI_SPEC_PASS_STEADY);
    EXPECT(fabs(e.req_hits - 3.0) < 1e-12 && fabs(e.req_trials - 3.0) < 1e-12,
           "(xiii) full acceptance s=3,k=3 -> t=3 (got %.3f/%.3f)", e.req_hits, e.req_trials);
    EXPECT(fabs(tripi_spec_econ_acc_hat(&e) - 1.0) < 1e-12, "(xiii) a_hat == 1.0 on full accept");

    /* Shared acceptance across widths: k=1..3 have fixed costs, active=k=1.
     * Observing high acceptance on k=1 raises shared a_hat -> E_3(a_hat)/cost_3 beats k=1 without re-probing k=3! */
    tripi_spec_econ_init_widths(&e, cands, 4, 1);
    e.warmup = 0;
    e.calib_idx = e.n_cands;
    e.cands[0].ema_ms = 10.0; e.cands[0].samples = 2; e.ema_plain_ms = 10.0;
    e.cands[1].ema_ms = 12.0; e.cands[1].samples = 2; /* at a=1: 2/12 = 0.167 */
    e.cands[2].ema_ms = 16.0; e.cands[2].samples = 2; /* at a=1: 3/16 = 0.1875 */
    e.cands[3].ema_ms = 18.0; e.cands[3].samples = 2; /* at a=1: 4/18 = 0.222 */
    e.active_idx = 1;
    for (int i = 0; i < 10; i++) {
        tripi_spec_econ_note_width_pass_ex(&e, 1, 12.0, 2, 1, TRIPI_SPEC_PASS_STEADY);
    }
    EXPECT(tripi_spec_econ_active_k(&e) == 3,
           "(xiii) shared acceptance across widths switches k=1 -> k=3 (got %d)", tripi_spec_econ_active_k(&e));
    printf("    [spec-econ] censored acceptance: a=0/a=1, right-censored trials, alpha_upper=%.3f, shared switch -> k=3\n", u1);
    return 0;
}

/* (xiv) Patch 5: explicit pass classification — TRANSITION exclusion in both directions & TRUNCATED exclusion. */
static int spec_econ_transitions_and_truncated(void) {
    TriPiSpecEcon e;
    const int cands[] = { 0, 1, 2 };
    tripi_spec_econ_init_widths(&e, cands, 3, 2);

    /* Warmup pass (cold 500ms) must be excluded from cost and acceptance */
    TriPiSpecPassKind pk = TRIPI_SPEC_PASS_STEADY;
    int k = tripi_spec_econ_select_k_ex(&e, &pk);
    EXPECT(pk == TRIPI_SPEC_PASS_WARMUP && k == 2, "(xiv) first pass is WARMUP on initial_k=2");
    tripi_spec_econ_note_width_pass_ex(&e, k, 500.0, 1, 0, pk);
    EXPECT(e.cands[2].samples == 0 && e.req_trials == 0.0, "(xiv) WARMUP excluded from cost and acceptance");

    /* Calibration k=0: first plain pass after spec has n_pend_aux>0 -> TRANSITION (999ms) */
    k = tripi_spec_econ_select_k_ex(&e, &pk);
    EXPECT(k == 0 && pk == TRIPI_SPEC_PASS_PROBE, "(xiv) calib selects k=0");
    tripi_spec_econ_note_width_pass_ex(&e, 0, 999.0, 1, 0, TRIPI_SPEC_PASS_TRANSITION);
    EXPECT(e.cands[0].samples == 0 && e.ema_plain_ms == 0.0 && e.calib_idx == 0,
           "(xiv) k=0 TRANSITION excluded from cost and holds calib_idx=0");

    /* Steady k=0 plain pass (10ms) prices k=0 and advances calib_idx to 1 */
    k = tripi_spec_econ_select_k_ex(&e, &pk);
    EXPECT(k == 0 && pk == TRIPI_SPEC_PASS_PROBE, "(xiv) calib retries k=0 after TRANSITION");
    tripi_spec_econ_note_width_pass_ex(&e, 0, 10.0, 1, 0, pk);
    EXPECT(e.cands[0].samples == 1 && fabs(e.cands[0].ema_ms - 10.0) < 1e-9 && e.calib_idx == 1,
           "(xiv) steady k=0 priced at 10ms and advanced to calib_idx=1");

    /* Calibration k=1 (2-round probe): round 1 after run_plain is TRANSITION (999ms) -> cost excluded,
     * acceptance updated, calib_rem decrements 2 -> 1; round 2 is PROBE (14ms) -> prices steady cost! */
    k = tripi_spec_econ_select_k_ex(&e, &pk);
    EXPECT(k == 1 && pk == TRIPI_SPEC_PASS_PROBE, "(xiv) calib selects k=1 round 1");
    tripi_spec_econ_note_width_pass_ex(&e, 1, 999.0, 2, 1, TRIPI_SPEC_PASS_TRANSITION);
    EXPECT(e.cands[1].samples == 0 && e.calib_idx == 1 && e.calib_rem == 1 && e.req_hits > 0.0,
           "(xiv) k=1 TRANSITION excluded from cost, updated acceptance, decremented calib_rem");

    k = tripi_spec_econ_select_k_ex(&e, &pk);
    EXPECT(k == 1 && pk == TRIPI_SPEC_PASS_PROBE, "(xiv) calib selects k=1 round 2");
    tripi_spec_econ_note_width_pass_ex(&e, 1, 14.0, 2, 1, pk);
    EXPECT(e.cands[1].samples == 1 && fabs(e.cands[1].ema_ms - 14.0) < 1e-9 && e.calib_idx == 2,
           "(xiv) k=1 round 2 priced steady cost 14ms cleanly without 999ms contamination");

    /* TRUNCATED pass on k=2 (888ms) must not touch cost, acceptance, or calib_rem */
    double prev_trials = e.req_trials;
    tripi_spec_econ_note_width_pass_ex(&e, 2, 888.0, 1, 0, TRIPI_SPEC_PASS_TRUNCATED);
    EXPECT(e.cands[2].samples == 0 && e.calib_idx == 2 && fabs(e.req_trials - prev_trials) < 1e-12,
           "(xiv) TRUNCATED excluded from cost, acceptance, and calib progress");

    printf("    [spec-econ] transitions & truncated: both directions excluded, 2-round probe priced cleanly\n");
    return 0;
}

/* (xv) Patch 5: 100/106/110 global-argmax-first hysteresis test. */
static int spec_econ_hysteresis_100_106_110(void) {
    TriPiSpecEcon e;
    const int cands[] = { 0, 1, 2, 3 };
    tripi_spec_econ_init_widths(&e, cands, 4, 1);
    e.warmup = 0;
    e.calib_idx = e.n_cands;
    e.active_idx = 1; /* k=1 active at 100 tok/ms */
    e.steps_since_switch = TRIPI_SPEC_ECON_ADAPT_MIN_HOLD;
    /* Set a_hat = 1.0 (E_1=2, E_2=3, E_3=4) */
    e.req_hits = 10.0;
    e.req_trials = 10.0;
    /* k=0: 50 tok/ms, k=1: 100 tok/ms, k=2: 106 tok/ms, k=3: 110 tok/ms */
    e.cands[0].ema_ms = 1.0 / 50.0;  e.cands[0].samples = 4; e.ema_plain_ms = 1.0 / 50.0;
    e.cands[1].ema_ms = 2.0 / 100.0; e.cands[1].samples = 4;
    e.cands[2].ema_ms = 3.0 / 106.0; e.cands[2].samples = 4;
    e.cands[3].ema_ms = 4.0 / 110.0; e.cands[3].samples = 4;

    /* One steady pass on active k=1 triggers switch check: must pick global argmax k=3 (110), NOT k=2 (106)! */
    tripi_spec_econ_note_width_pass_ex(&e, 1, 2.0 / 100.0, 2, 1, TRIPI_SPEC_PASS_STEADY);
    EXPECT(tripi_spec_econ_active_k(&e) == 3,
           "(xv) 100/106/110 hysteresis must pick global argmax k=3 (110), got k=%d",
           tripi_spec_econ_active_k(&e));
    printf("    [spec-econ] hysteresis 100/106/110: global argmax selected k=3 (110)\n");
    return 0;
}

/* (xvi) Patch 5: bounded PLD calibration-opportunity cap prevents calibration starvation. */
static int spec_econ_pld_starvation_cap(void) {
    TriPiSpecEcon e;
    const int cands[] = { 0, 1, 2 };
    tripi_spec_econ_init_widths(&e, cands, 3, 2);
    /* Consume warmup */
    (void)tripi_spec_econ_select_k(&e);
    tripi_spec_econ_note_width_pass_ex(&e, 2, 20.0, 3, 2, TRIPI_SPEC_PASS_WARMUP);
    /* Price k=0 */
    EXPECT(tripi_spec_econ_select_k(&e) == 0, "(xvi) calib k=0");
    tripi_spec_econ_note_width_pass_ex(&e, 0, 10.0, 1, 0, TRIPI_SPEC_PASS_PROBE);
    /* Now calibrating k=1 under 100% PLD hits */
    int allowed = 0;
    while (tripi_spec_econ_allow_pld(&e)) {
        tripi_spec_econ_note_pld_skip(&e);
        allowed++;
        EXPECT(allowed <= (int)TRIPI_SPEC_ECON_PLD_CALIB_SKIP_CAP + 2, "(xvi) PLD cap did not trip");
    }
    EXPECT(allowed == (int)TRIPI_SPEC_ECON_PLD_CALIB_SKIP_CAP,
           "(xvi) PLD allowed %d skips before forcing calibration (want %u)",
           allowed, TRIPI_SPEC_ECON_PLD_CALIB_SKIP_CAP);
    /* Once calibration step runs, pld_calib_skips resets and PLD is allowed again */
    EXPECT(tripi_spec_econ_select_k(&e) == 1, "(xvi) forced calibration selects k=1");
    tripi_spec_econ_note_width_pass_ex(&e, 1, 14.0, 2, 1, TRIPI_SPEC_PASS_PROBE);
    EXPECT(tripi_spec_econ_allow_pld(&e) == true, "(xvi) PLD re-enabled after calibration step");
    printf("    [spec-econ] PLD starvation cap: tripped after %d skips and reset on calib\n", allowed);
    return 0;
}

/* (xvii) Patch 7: persisted cost reuse, skipping already-priced widths, and key invalidation. */
static int spec_econ_prior_persistence(void) {
    TriPiSpecEconPrior prior;
    tripi_spec_econ_prior_reset(&prior);
    const TriPiSpecEconPriorKey key1 = {
        .strategy_kind = 1, .backend_flags = 0x3u, .has_stream = 0,
        .draft_vocab = 32000, .dec_threads = 8, .lora_active = 0
    };
    const int cands[] = { 0, 1, 2, 3 };

    /* Request 1 learns costs where k=2 clearly wins (20ms / 3tok vs k=0 10ms, k=1 16ms, k=3 32ms) */
    TriPiSpecEcon e1;
    tripi_spec_econ_init_widths(&e1, cands, 4, 3);
    for (int step = 0; step < 25; step++) {
        int k = tripi_spec_econ_select_k(&e1);
        double ms = (k == 0) ? 10.0 : ((k == 1) ? 16.0 : ((k == 2) ? 20.0 : 32.0));
        int tok = (k == 0) ? 1 : ((k == 1) ? 2 : 3);
        tripi_spec_econ_note_width_pass(&e1, k, ms, tok);
    }
    EXPECT(tripi_spec_econ_active_k(&e1) == 2, "(xvii) req1 converges to k=2");
    tripi_spec_econ_commit_to_prior(&prior, &key1, &e1);
    EXPECT(prior.valid && prior.requests_committed == 1, "(xvii) prior committed");

    /* Request 2 with SAME key: skips calibration and starts directly on k=2! */
    TriPiSpecEcon e2;
    tripi_spec_econ_init_widths(&e2, cands, 4, 3);
    EXPECT(tripi_spec_econ_seed_from_prior(&e2, &prior, &key1) == true, "(xvii) compatible key seeds");
    EXPECT(e2.calib_idx == e2.n_cands, "(xvii) all widths already priced -> calibration skipped");
    EXPECT(tripi_spec_econ_active_k(&e2) == 2, "(xvii) seeded active width is k=2 (got %d)", tripi_spec_econ_active_k(&e2));

    /* Request 3 with CHANGED key (each field triggers invalidation): must NOT seed! */
    for (int field = 0; field < 6; field++) {
        TriPiSpecEconPriorKey bad = key1;
        if (field == 0) bad.strategy_kind = 2;
        if (field == 1) bad.backend_flags ^= 0x1u;
        if (field == 2) bad.has_stream = 1;
        if (field == 3) bad.draft_vocab = 16000;
        if (field == 4) bad.dec_threads = 4;
        if (field == 5) bad.lora_active = 1;
        TriPiSpecEcon e3;
        tripi_spec_econ_init_widths(&e3, cands, 4, 3);
        EXPECT(tripi_spec_econ_seed_from_prior(&e3, &prior, &bad) == false,
               "(xvii) mismatched key field %d must not seed", field);
        EXPECT(e3.calib_idx == 0, "(xvii) mismatched key field %d keeps full calibration", field);
    }
    printf("    [spec-econ] prior persistence: compatible reuse skips calib, all 6 key fields invalidate\n");
    return 0;
}

/* (xviii) Patch 5/6: sustained cost increase & recovery, asymmetric EMA, re-probe preservation, and NaN/Inf guards. */
static int spec_econ_cost_shift_and_guards(void) {
    /* 1. Sustained cost increase on k=2 forces switch to k=1; later cost recovery switches back to k=2 */
    for (int asym = 0; asym <= 1; asym++) {
        TriPiSpecEcon e;
        const int cands[] = { 0, 1, 2 };
        tripi_spec_econ_init_widths(&e, cands, 3, 2);
        tripi_spec_econ_set_asym_ema(&e, asym != 0);
        for (int step = 0; step < 25; step++) {
            int k = tripi_spec_econ_select_k(&e);
            double ms = (k == 0) ? 10.0 : ((k == 1) ? 15.0 : 18.0); /* k=2: 3/18=0.167 > k=1: 2/15=0.133 */
            int tok = k + 1;
            tripi_spec_econ_note_width_pass(&e, k, ms, tok);
        }
        EXPECT(tripi_spec_econ_active_k(&e) == 2, "(xviii) initial k=2 (asym=%d)", asym);
        /* Sustained cost increase on k=2: 18ms -> 30ms (3/30=0.100 < k=1 2/15=0.133) */
        for (int step = 0; step < 30; step++) {
            int k = tripi_spec_econ_select_k(&e);
            double ms = (k == 0) ? 10.0 : ((k == 1) ? 15.0 : 30.0);
            int tok = k + 1;
            tripi_spec_econ_note_width_pass(&e, k, ms, tok);
        }
        EXPECT(tripi_spec_econ_active_k(&e) == 1,
               "(xviii) sustained cost increase switches k=2 -> k=1 (asym=%d, got %d)",
               asym, tripi_spec_econ_active_k(&e));
        /* Recovery: k=2 drops back to 18ms -> periodic re-probe recovers k=2 */
        for (int step = 0; step < 200; step++) {
            int k = tripi_spec_econ_select_k(&e);
            double ms = (k == 0) ? 10.0 : ((k == 1) ? 15.0 : 18.0);
            int tok = k + 1;
            tripi_spec_econ_note_width_pass(&e, k, ms, tok);
        }
        EXPECT(tripi_spec_econ_active_k(&e) == 2,
               "(xviii) cost recovery re-probes back to k=2 (asym=%d, got %d)",
               asym, tripi_spec_econ_active_k(&e));
    }

    /* 2. Re-probe preserves existing cost_ms if interrupted (no eligible observation) */
    {
        TriPiSpecEcon e;
        const int cands[] = { 0, 1, 2 };
        tripi_spec_econ_init_widths(&e, cands, 3, 2);
        e.warmup = 0;
        e.calib_idx = e.n_cands;
        e.active_idx = 2;
        e.cands[0].ema_ms = 10.0; e.cands[0].samples = 2;
        e.cands[1].ema_ms = 15.0; e.cands[1].samples = 2;
        e.cands[2].ema_ms = 18.0; e.cands[2].samples = 2;
        e.steps_since_switch = TRIPI_SPEC_ECON_ADAPT_MIN_HOLD;
        e.steps_since_reprobe = e.reprobe_interval;
        e.probe_rr = 1;
        int pk_w = tripi_spec_econ_select_k(&e);
        EXPECT(pk_w == 1 && e.probe_idx == 1, "(xviii) re-probe starts on k=1");
        EXPECT(fabs(e.cands[1].ema_ms - 15.0) < 1e-9 && e.cands[1].samples == 2,
               "(xviii) re-probe start must NOT zero existing cost_ms/samples!");
    }

    /* 3. NaN / Inf / -Inf / 0.0 / negative elapsed time guards */
    {
        TriPiSpecEcon e;
        const int cands[] = { 0, 1, 2 };
        tripi_spec_econ_init_widths(&e, cands, 3, 2);
        e.warmup = 0;
        e.calib_idx = e.n_cands;
        e.cands[0].ema_ms = 10.0; e.cands[0].samples = 2; e.ema_plain_ms = 10.0;
        e.cands[1].ema_ms = 14.0; e.cands[1].samples = 2;
        e.cands[2].ema_ms = 18.0; e.cands[2].samples = 2;
        double bad_vals[] = { NAN, INFINITY, -INFINITY, 0.0, -5.0 };
        for (size_t i = 0; i < sizeof(bad_vals) / sizeof(bad_vals[0]); i++) {
            tripi_spec_econ_note_plain(&e, bad_vals[i]);
            (void)tripi_spec_econ_note_pass(&e, bad_vals[i], 2);
            tripi_spec_econ_note_width_pass_ex(&e, 2, bad_vals[i], 3, 2, TRIPI_SPEC_PASS_STEADY);
        }
        EXPECT(fabs(e.ema_plain_ms - 10.0) < 1e-9, "(xviii) invalid elapsed time must not corrupt ema_plain_ms");
        EXPECT(fabs(e.cands[2].ema_ms - 18.0) < 1e-9 && e.cands[2].samples == 2,
               "(xviii) invalid elapsed time must not corrupt arm ema_ms");
        EXPECT(isfinite(e.ema_spec_tok_ms) && isfinite(e.ema_spec_ms), "(xviii) EWMAs remain finite");
    }
    printf("    [spec-econ] cost shift (sym/asym), re-probe preservation, and NaN/Inf/<=0 guards PASS\n");
    return 0;
}

int test_spec_econ(void) {
    EXPECT(spec_econ_loss() == 0, "(i) losing strategy (20%% slower): LOSS -> window -> off with growing spacing");
    EXPECT(spec_econ_win() == 0, "(ii) winning strategy (20%% faster): never skips, never off");
    EXPECT(spec_econ_win_zero_accept() == 0, "(ii-b) winner with zero-accept passes: never gated");
    EXPECT(spec_econ_recover() == 0, "(iii) recovery to always-on within 3 WIN passes");
    EXPECT(spec_econ_overhead() == 0, "(iv) permanently losing strategy costs <= 1.5%% of steps");
    EXPECT(spec_econ_neutral() == 0, "(v) break-even speculation is never gated");
    EXPECT(spec_econ_thresholds() == 0, "(vi) WIN/NEUTRAL/LOSS thresholds");
    EXPECT(spec_econ_pld_equivalence() == 0, "(vii) bit-exact PLD equivalence over 300k iterations");
    EXPECT(spec_econ_gate_plain_sequence() == 0, "(viii) gate_plain sequencing");
    EXPECT(spec_econ_adaptive_convergence() == 0, "(ix) adaptive multi-width convergence");
    EXPECT(spec_econ_adaptive_hysteresis() == 0, "(x) adaptive width hysteresis");
    EXPECT(spec_econ_adaptive_regime_shift() == 0, "(xi) adaptive periodic re-probe regime shift");
    EXPECT(tripi_spec_eagle3_stream_cap_k(4, 0, 1) == 4, "(xii) non-streamed Eagle3 k stays unchanged");
    EXPECT(tripi_spec_eagle3_stream_cap_k(4, 1, 0) == 1, "(xii) streamed Eagle3 default cap is k=1");
    EXPECT(tripi_spec_eagle3_stream_cap_k(2, 1, 0) == 1, "(xii) streamed Eagle3 must not use k=2");
    EXPECT(tripi_spec_eagle3_stream_cap_k(2, 1, 2) == 1, "(xii) streamed Eagle3 remaps explicit k=2 to k=1");
    EXPECT(tripi_spec_eagle3_stream_cap_k(4, 1, 3) == 3, "(xii) streamed Eagle3 honors explicit k=3 override");
    printf("    [spec-econ] streamed Eagle3 cap: k=2 remapped to k=1, non-streamed unchanged\n");
    EXPECT(spec_econ_censored_acceptance() == 0, "(xiii) censored acceptance & alpha_upper parking guard");
    EXPECT(spec_econ_transitions_and_truncated() == 0, "(xiv) TRANSITION & TRUNCATED pass exclusion");
    EXPECT(spec_econ_hysteresis_100_106_110() == 0, "(xv) 100/106/110 global-argmax-first hysteresis");
    EXPECT(spec_econ_pld_starvation_cap() == 0, "(xvi) bounded PLD calibration-opportunity cap");
    EXPECT(spec_econ_prior_persistence() == 0, "(xvii) persisted cost reuse & key invalidation");
    EXPECT(spec_econ_cost_shift_and_guards() == 0, "(xviii) sustained cost shift/recovery, re-probe preservation & NaN/Inf guards");
    return 0;
}

#ifdef TRIPI_SPEC_ECON_STANDALONE
int main(void) {
    printf("Running spec_econ host unit tests...\n");
    int rc = test_spec_econ();
    if (rc == 0) printf("ALL PASS (spec_econ)\n");
    return rc == 0 ? 0 : 1;
}
#endif
