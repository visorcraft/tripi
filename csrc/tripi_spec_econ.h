/*
 * tripi_spec_econ.h - Speculative-decoding committed-token economics controller.
 *
 * Header-only, dependency-free (<stdint.h>, <stdbool.h>, <stddef.h>), ARM-independent.
 *
 * The controller compares the wall time of speculative decoding per committed token against the wall
 * time of a plain single-token step, using the thresholds the pure-PLD loop has always used:
 *
 *     LOSS     spec ms/token >  1.08 x plain ms/token
 *     WIN      spec ms/token <  0.95 x plain ms/token (or no plain reference yet)
 *     NEUTRAL  anything in between
 *
 * Two policies are built on the same plain-step reference:
 *   - PLD keeps its own k-halving logic and only routes the plain EWMA, its per-pass-ratio EWMA and its
 *     fixed 12-step backoff window through this struct (note_plain / note_pass / should_skip /
 *     open_window).  Its arithmetic and decisions are unchanged.
 *   - The always-on strategies (drafter, MTP, Eagle3, ZAYA-SF) use gate_plain() + judge(), the geometric
 *     policy: a first LOSS opens a 12-step window, a LOSS on the re-probe turns the strategy off, and every
 *     further LOSS doubles the re-probe spacing (12, 24, 48, 96, 192, 256, 256, ...) so a strategy that
 *     keeps losing costs well under 1% of steps.
 *
 * Why the geometric policy does not judge the PLD per-pass ratio: a zero-accept pass costs a full verify
 * for a single token, so with an EWMA of ms/token a healthy winner whose acceptance dips for a couple of
 * passes reads as a LOSS.  The always-on strategies are therefore judged on a token-weighted estimate
 * (EWMA of pass ms over EWMA of committed tokens), which such a pass barely moves.
 */
#ifndef TRIPI_SPEC_ECON_H
#define TRIPI_SPEC_ECON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Tunables (overridable at compile time). */
#ifndef TRIPI_SPEC_ECON_GAP_MIN
#define TRIPI_SPEC_ECON_GAP_MIN 12u      /* first backoff window / re-probe spacing, in plain steps (PLD's) */
#endif
#ifndef TRIPI_SPEC_ECON_GAP_MAX
#define TRIPI_SPEC_ECON_GAP_MAX 256u     /* spacing cap: a permanent loser is probed at most every 256 steps */
#endif
#ifndef TRIPI_SPEC_ECON_MIN_NEW
#define TRIPI_SPEC_ECON_MIN_NEW 16       /* below this max_new the auto-gate stays out of the way */
#endif
#ifndef TRIPI_SPEC_ECON_WARMUP_PASSES
#define TRIPI_SPEC_ECON_WARMUP_PASSES 1  /* unjudged passes before the timed calibration step (the first
                                          * decode step after prefill is the coldest one) */
#endif
#ifndef TRIPI_SPEC_ECON_MIN_SAMPLES
#define TRIPI_SPEC_ECON_MIN_SAMPLES 6    /* passes before the first verdict: per-pass acceptance noise is
                                          * large (1..k+1 tokens), a few samples avoid judging a winner a
                                          * loser by chance at the start of a generation */
#endif
#ifndef TRIPI_SPEC_ECON_ALPHA
#define TRIPI_SPEC_ECON_ALPHA 0.15       /* new-sample weight of the token-weighted EWMAs (window ~12 passes) */
#endif
#ifndef TRIPI_SPEC_ECON_PROBE_PASSES
#define TRIPI_SPEC_ECON_PROBE_PASSES 2   /* speculative passes pooled into one sample by a re-probe */
#endif

typedef enum {
    TRIPI_SPEC_ECON_NEUTRAL = 0,
    TRIPI_SPEC_ECON_WIN     = 1,
    TRIPI_SPEC_ECON_LOSS    = 2
} TriPiSpecEconVerdict;

typedef struct {
    double   ema_plain_ms;            /* EWMA 0.8/0.2 of plain step wall ms; 0 until the first note_plain */
    double   ema_spec_tok_ms;         /* PLD estimator: EWMA 0.7/0.3 of per-pass ms per committed token */
    double   ema_spec_ms;             /* token-weighted estimator: EWMA of speculative pass wall ms */
    double   ema_spec_tok;            /* token-weighted estimator: EWMA of tokens committed per pass */
    double   probe_ms;                /* re-probe accumulator: wall ms of the passes pooled so far */
    double   probe_tok;               /* re-probe accumulator: tokens committed by the pooled passes */
    int      zero_streak;             /* consecutive speculative passes that committed <= 1 token (diagnostic) */
    int      backoff_skip;            /* plain steps remaining in the open backoff window (0 = none) */
    int      off;                     /* 1 while off: re-probed only every `gap` plain steps */
    int      judged;                  /* samples in the token-weighted estimate since it was last restarted */
    int      probe_left;              /* passes still to pool before the pending re-probe is judged */
    uint32_t plain_steps_since_probe; /* plain steps since the last speculative pass */
    uint32_t loss_streak;             /* consecutive LOSS verdicts without an intervening WIN/NEUTRAL */
    uint32_t gap;                     /* current re-probe spacing in plain steps (GAP_MIN..GAP_MAX) */
    int      reprobe_pending;         /* a window was opened and its re-probe has not been taken yet */
    int      warmup;                  /* speculative passes still to run unjudged before the calibration step */
    uint64_t passes;                  /* speculative passes measured */
    uint64_t committed;               /* tokens committed by measured speculative passes */
    uint64_t skipped_steps;           /* plain steps taken because should_skip() was true */
    uint64_t reprobes;                /* re-probes started: first speculative pass after each backoff window */
    uint64_t off_events;              /* times the strategy was turned off (on -> off transitions) */
    double   last_ratio_x1000;        /* 1000 x spec ms/token / plain ms at the last verdict (0 if no reference) */
} TriPiSpecEcon;

/* Clear all state (on, no window, spacing = GAP_MIN, warm-up + calibration pending). */
static inline void tripi_spec_econ_reset(TriPiSpecEcon *e) {
    *e = (TriPiSpecEcon){ .gap = TRIPI_SPEC_ECON_GAP_MIN, .warmup = TRIPI_SPEC_ECON_WARMUP_PASSES };
}

/* Feed the wall time (ms) of one plain single-token step into the plain EWMA. */
static inline void tripi_spec_econ_note_plain(TriPiSpecEcon *e, double ms) {
    e->ema_plain_ms = (e->ema_plain_ms <= 0.0) ? ms : (0.8 * e->ema_plain_ms + 0.2 * ms);
    e->plain_steps_since_probe++;
}

/* Feed one speculative pass: `pass_ms` wall time for the `n_committed` tokens it committed to the KV cache.
 * Updates the PLD estimator on every pass and counts the pass (as a re-probe when it follows a window).
 * Returns the PLD verdict: per-pass-ratio EWMA against the plain reference (WIN while there is no plain
 * reference yet).  The token-weighted estimate used by the geometric policy is updated here too, except
 * during a re-probe, where PROBE_PASSES passes are pooled into one sample (see judge). */
static inline TriPiSpecEconVerdict tripi_spec_econ_note_pass(TriPiSpecEcon *e, double pass_ms, int n_committed) {
    if (n_committed < 1) n_committed = 1;
    double tok_ms = pass_ms / (double)n_committed;
    e->ema_spec_tok_ms = (e->ema_spec_tok_ms <= 0.0) ? tok_ms : (0.7 * e->ema_spec_tok_ms + 0.3 * tok_ms);
    e->zero_streak = (n_committed <= 1) ? (e->zero_streak + 1) : 0;
    e->plain_steps_since_probe = 0;
    e->passes++;
    e->committed += (uint64_t)n_committed;
    if (e->reprobe_pending) {
        e->reprobes++;
        e->reprobe_pending = 0;
    }
    int pooled = 0;
    if (e->probe_left > 0) {                             /* re-probe in progress: pool the passes ... */
        e->probe_ms += pass_ms;
        e->probe_tok += (double)n_committed;
        e->probe_left--;
        if (e->probe_left > 0) return TRIPI_SPEC_ECON_NEUTRAL;   /* ... not judged until complete */
        pass_ms = e->probe_ms;                            /* the pooled re-probe is one sample */
        n_committed = (int)e->probe_tok;
        pooled = 1;
    }
    const double a = TRIPI_SPEC_ECON_ALPHA;
    e->ema_spec_ms  = (e->ema_spec_ms  <= 0.0) ? pass_ms            : ((1.0 - a) * e->ema_spec_ms  + a * pass_ms);
    e->ema_spec_tok = (e->ema_spec_tok <= 0.0) ? (double)n_committed : ((1.0 - a) * e->ema_spec_tok + a * (double)n_committed);
    if (pooled) {
        e->judged = TRIPI_SPEC_ECON_MIN_SAMPLES;          /* a pooled re-probe is enough evidence to judge */
        e->probe_ms = 0.0;
        e->probe_tok = 0.0;
    } else {
        e->judged++;
    }
    if (e->ema_plain_ms > 0.0) {
        e->last_ratio_x1000 = 1000.0 * e->ema_spec_tok_ms / e->ema_plain_ms;
        if (e->ema_spec_tok_ms > 1.08 * e->ema_plain_ms) return TRIPI_SPEC_ECON_LOSS;
        return (e->ema_spec_tok_ms < 0.95 * e->ema_plain_ms) ? TRIPI_SPEC_ECON_WIN : TRIPI_SPEC_ECON_NEUTRAL;
    }
    return TRIPI_SPEC_ECON_WIN; /* no plain reference yet */
}

/* Open a plain-step backoff window (the PLD loop uses this with n = 12): should_skip() returns true for the
 * next `n` loop iterations and the first speculative pass afterwards is counted as a re-probe. */
static inline void tripi_spec_econ_open_window(TriPiSpecEcon *e, int n) {
    if (n < 1) n = 1;
    e->backoff_skip = n;
    e->reprobe_pending = 1;
}

/* True while a backoff window is active, i.e. the caller should run a plain step instead of a
 * speculative pass. Each true answer consumes one step of the window and is counted in
 * skipped_steps; call it exactly once per loop iteration before choosing plain vs speculative. */
static inline bool tripi_spec_econ_should_skip(TriPiSpecEcon *e) {
    if (e->backoff_skip <= 0) return false;
    e->backoff_skip--;
    e->skipped_steps++;
    return true;
}

/* True when a speculative pass may run right now: no window is open and, while off, at least
 * `gap` plain steps have passed since the last probe. Side-effect free. */
static inline bool tripi_spec_econ_reprobe_due(const TriPiSpecEcon *e) {
    if (e->backoff_skip > 0) return false;
    if (!e->off) return true;
    return e->plain_steps_since_probe >= e->gap;
}

/* Geometric policy: open a backoff window after a LOSS and restart the estimate, so the re-probe is judged
 * on its own evidence (PROBE_PASSES pooled passes) instead of on the samples that caused the loss. */
static inline void tripi_spec_econ_probe_window(TriPiSpecEcon *e, int n) {
    tripi_spec_econ_open_window(e, n);
    e->ema_spec_ms = 0.0;
    e->ema_spec_tok = 0.0;
    e->probe_ms = 0.0;
    e->probe_tok = 0.0;
    e->probe_left = TRIPI_SPEC_ECON_PROBE_PASSES;
    e->judged = 0;
}

/* Turn the strategy off (counted in off_events) and open a GAP_MIN*2 re-probe window; calling it again
 * while already off doubles the spacing up to GAP_MAX. */
static inline void tripi_spec_econ_mark_off(TriPiSpecEcon *e) {
    if (!e->off) {
        e->off = 1;
        e->off_events++;
        e->gap = 2u * TRIPI_SPEC_ECON_GAP_MIN;
    } else if (e->gap < TRIPI_SPEC_ECON_GAP_MAX) {
        e->gap = 2u * e->gap;
        if (e->gap > TRIPI_SPEC_ECON_GAP_MAX) e->gap = TRIPI_SPEC_ECON_GAP_MAX;
    }
    tripi_spec_econ_probe_window(e, (int)e->gap);
}

/* Loop-facing gate for the always-on strategies, called once per iteration where the loop chooses between
 * a plain step and a speculative pass. Returns true when this iteration must run a plain step (time it and
 * feed note_plain):
 *   1. the first WARMUP_PASSES passes run speculative and unjudged (cold start after prefill);
 *   2. the next iteration is the timed calibration step that seeds the plain reference; the spec estimate
 *      gathered so far is dropped so the cold passes cannot cause a false LOSS;
 *   3. afterwards plain steps exactly while a backoff window is open (see should_skip / judge). */
static inline bool tripi_spec_econ_gate_plain(TriPiSpecEcon *e) {
    if (e->warmup > 0) {
        e->warmup--;
        return false;
    }
    if (e->ema_plain_ms <= 0.0) {
        e->ema_spec_ms = 0.0;
        e->ema_spec_tok = 0.0;
        e->judged = 0;
        return true;
    }
    return tripi_spec_econ_should_skip(e);
}

/* Token-weighted verdict used by the geometric policy: NEUTRAL until MIN_SAMPLES exist and a plain
 * reference is known, otherwise the same 1.08 / 0.95 thresholds as PLD applied to
 * (EWMA pass ms) / (EWMA committed tokens) / (plain step ms). Side-effect free. */
static inline TriPiSpecEconVerdict tripi_spec_econ_verdict(const TriPiSpecEcon *e) {
    if (e->ema_plain_ms <= 0.0 || e->ema_spec_tok <= 0.0 || e->judged < TRIPI_SPEC_ECON_MIN_SAMPLES) {
        return TRIPI_SPEC_ECON_NEUTRAL;
    }
    const double r = e->ema_spec_ms / e->ema_spec_tok / e->ema_plain_ms;
    if (r > 1.08) return TRIPI_SPEC_ECON_LOSS;
    return (r < 0.95) ? TRIPI_SPEC_ECON_WIN : TRIPI_SPEC_ECON_NEUTRAL;
}

/* Geometric gating policy for the always-on strategies; call right after note_pass for every speculative
 * pass. Verdicts are ignored until MIN_SAMPLES passes and a plain reference exist, then
 * tripi_spec_econ_verdict() drives the state machine:
 *   WIN                -> back to always-on (spacing reset to GAP_MIN).
 *   NEUTRAL            -> keep the current mode; an off strategy is re-probed after another `gap` steps.
 *   LOSS (first)       -> a GAP_MIN window; the PROBE_PASSES passes after it are pooled and judged fresh.
 *   LOSS (on a re-probe) -> mark_off(): off with doubling spacing, each re-probe again pooled and fresh.
 * A noise-induced LOSS therefore costs one window: the next probe is judged on its own, and a winner
 * passes it.  A strategy that keeps losing stays off and is re-probed at most every GAP_MAX plain steps. */
static inline void tripi_spec_econ_judge(TriPiSpecEcon *e) {
    if (e->probe_left > 0) return;                        /* middle of a re-probe: not judged yet */
    if (e->ema_plain_ms <= 0.0 || e->ema_spec_tok <= 0.0 || e->judged < TRIPI_SPEC_ECON_MIN_SAMPLES) return;
    e->last_ratio_x1000 = 1000.0 * e->ema_spec_ms / e->ema_spec_tok / e->ema_plain_ms;
    switch (tripi_spec_econ_verdict(e)) {
    case TRIPI_SPEC_ECON_LOSS:
        e->loss_streak++;
        if (e->off || e->loss_streak >= 2) tripi_spec_econ_mark_off(e);
        else                              tripi_spec_econ_probe_window(e, (int)TRIPI_SPEC_ECON_GAP_MIN);
        break;
    case TRIPI_SPEC_ECON_WIN:
        e->loss_streak = 0;
        e->off = 0;
        e->gap = TRIPI_SPEC_ECON_GAP_MIN;
        break;
    default:
        e->loss_streak = 0;
        if (e->off) tripi_spec_econ_probe_window(e, (int)e->gap);
        break;
    }
}

#endif /* TRIPI_SPEC_ECON_H */
