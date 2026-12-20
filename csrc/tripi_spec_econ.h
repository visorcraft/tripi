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
 * Adaptive draft width (k = 0..4) is opt-in via TRIPI_SPEC_ADAPTIVE_K=1. The decode
 * loops leave e->adaptive_k false unless that env is set, even when the spec gate is on.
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
#ifndef TRIPI_SPEC_ECON_MAX_CANDS
#define TRIPI_SPEC_ECON_MAX_CANDS 6      /* max candidate draft widths including k=0 (plain) */
#endif
#ifndef TRIPI_SPEC_ECON_ADAPT_HYST_MARGIN
#define TRIPI_SPEC_ECON_ADAPT_HYST_MARGIN 0.05 /* 5% committed-tok/ms gain required to switch width */
#endif
#ifndef TRIPI_SPEC_ECON_ADAPT_MIN_HOLD
#define TRIPI_SPEC_ECON_ADAPT_MIN_HOLD 6u /* minimum passes on current width before switching */
#endif
#ifndef TRIPI_SPEC_ECON_ADAPT_CALIB_PASSES
#define TRIPI_SPEC_ECON_ADAPT_CALIB_PASSES 2 /* passes per non-zero candidate during calibration/re-probe */
#endif
#ifndef TRIPI_SPEC_ECON_ADAPT_REPROBE_MIN
#define TRIPI_SPEC_ECON_ADAPT_REPROBE_MIN 32u
#endif
#ifndef TRIPI_SPEC_ECON_ADAPT_REPROBE_MAX
#define TRIPI_SPEC_ECON_ADAPT_REPROBE_MAX 256u
#endif

typedef struct {
    int      k;           /* draft width: 0 = plain M=1 step, 1..15 = draft k tokens */
    double   ema_ms;      /* token-weighted EWMA of pass wall ms */
    double   ema_tok;     /* token-weighted EWMA of committed tokens per pass */
    uint32_t samples;     /* measured passes recorded at this width */
} TriPiSpecWidthArm;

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
    /* Multi-width adaptive draft-width state (k = 0..4, maximizing committed tokens / ms) */
    bool              adaptive_k;
    int               n_cands;
    int               active_idx;
    int               probe_idx;      /* >= 0 while probing another width, -1 otherwise */
    int               probe_rem;      /* passes remaining in current probe */
    int               probe_rr;       /* round-robin cursor for periodic re-probes */
    int               calib_idx;      /* initial calibration sweep index (0..n_cands) */
    int               calib_rem;      /* passes remaining for calib_idx */
    uint32_t          steps_since_switch;
    uint32_t          steps_since_reprobe;
    uint32_t          reprobe_interval;
    uint64_t          width_switches;
    TriPiSpecWidthArm cands[TRIPI_SPEC_ECON_MAX_CANDS];
} TriPiSpecEcon;

/* Streamed Eagle3 width cap. k=2 loses ~22% vs plain on NVMe targets, so default
 * and adaptive streamed Eagle3 stay at k=1. Explicit stream_k_override values
 * other than 2 are honored; override==2 is remapped to 1. Non-streamed k is unchanged. */
static inline int tripi_spec_eagle3_stream_cap_k(int k, int has_stream, int stream_k_override) {
    if (!has_stream) return k;
    int cap = 1;
    if (stream_k_override > 0 && stream_k_override != 2) cap = stream_k_override;
    if (k > cap) k = cap;
    if (k == 2) k = 1;
    if (k < 1) k = 1;
    return k;
}

/* Clear all state (on, no window, spacing = GAP_MIN, warm-up + calibration pending). */
static inline void tripi_spec_econ_reset(TriPiSpecEcon *e) {
    *e = (TriPiSpecEcon){
        .gap = TRIPI_SPEC_ECON_GAP_MIN,
        .warmup = TRIPI_SPEC_ECON_WARMUP_PASSES,
        .probe_idx = -1,
        .reprobe_interval = TRIPI_SPEC_ECON_ADAPT_REPROBE_MIN,
    };
}

/* Initialize multi-width adaptive draft-width selection over a bounded candidate set (always includes k=0).
 * Candidates are deduplicated and sorted ascending; initial_k selects the starting width for warmup. */
static inline void tripi_spec_econ_init_widths(TriPiSpecEcon *e, const int *cands, int n_cands, int initial_k) {
    tripi_spec_econ_reset(e);
    int tmp[TRIPI_SPEC_ECON_MAX_CANDS];
    int cnt = 0;
    tmp[cnt++] = 0; /* always include plain decode k=0 */
    if (cands && n_cands > 0) {
        for (int i = 0; i < n_cands && cnt < TRIPI_SPEC_ECON_MAX_CANDS; i++) {
            int k = cands[i];
            if (k <= 0 || k > 15) continue;
            bool dup = false;
            for (int j = 0; j < cnt; j++) {
                if (tmp[j] == k) { dup = true; break; }
            }
            if (!dup) tmp[cnt++] = k;
        }
    }
    /* Insertion sort ascending */
    for (int i = 1; i < cnt; i++) {
        int v = tmp[i], j = i - 1;
        while (j >= 0 && tmp[j] > v) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = v;
    }
    e->adaptive_k = (cnt >= 2);
    e->n_cands = cnt;
    e->active_idx = (cnt > 1) ? (cnt - 1) : 0;
    for (int i = 0; i < cnt; i++) {
        e->cands[i].k = tmp[i];
        e->cands[i].ema_ms = 0.0;
        e->cands[i].ema_tok = 0.0;
        e->cands[i].samples = 0;
        if (tmp[i] == initial_k) e->active_idx = i;
    }
    e->calib_idx = 0;
    e->calib_rem = 1; /* 1 pass for k=0 plain calibration */
    e->probe_idx = -1;
    e->probe_rem = 0;
    e->probe_rr = 0;
    e->steps_since_switch = 0;
    e->steps_since_reprobe = 0;
    e->reprobe_interval = TRIPI_SPEC_ECON_ADAPT_REPROBE_MIN;
    e->width_switches = 0;
}

static inline double tripi_spec_econ_arm_tps(const TriPiSpecWidthArm *arm) {
    if (!arm || arm->samples == 0 || arm->ema_ms <= 0.0 || arm->ema_tok <= 0.0) return 0.0;
    return arm->ema_tok / arm->ema_ms; /* committed tokens per ms */
}

static inline int tripi_spec_econ_find_width(const TriPiSpecEcon *e, int k) {
    for (int i = 0; i < e->n_cands; i++) {
        if (e->cands[i].k == k) return i;
    }
    return -1;
}

/* Select the draft width k (0 = plain M=1 step, >0 = draft k tokens) for the next decode iteration.
 * Only used when e->adaptive_k is true. */
static inline int tripi_spec_econ_select_k(TriPiSpecEcon *e) {
    if (!e->adaptive_k || e->n_cands <= 0) return 0;
    if (e->warmup > 0) {
        e->warmup--;
        return e->cands[e->active_idx].k;
    }
    if (e->calib_idx < e->n_cands) {
        int k = e->cands[e->calib_idx].k;
        if (k == 0) e->skipped_steps++;
        return k;
    }
    if (e->probe_idx >= 0 && e->probe_rem > 0) {
        int k = e->cands[e->probe_idx].k;
        if (k == 0) e->skipped_steps++;
        return k;
    }
    if (e->steps_since_reprobe >= e->reprobe_interval &&
        e->steps_since_switch >= TRIPI_SPEC_ECON_ADAPT_MIN_HOLD &&
        e->n_cands > 1) {
        /* Pick next non-active candidate round-robin */
        int cand = e->probe_rr % e->n_cands;
        if (cand == e->active_idx) cand = (cand + 1) % e->n_cands;
        e->probe_rr = (cand + 1) % e->n_cands;
        e->probe_idx = cand;
        e->probe_rem = (e->cands[cand].k == 0) ? 1 : TRIPI_SPEC_ECON_ADAPT_CALIB_PASSES;
        e->steps_since_reprobe = 0;
        /* Reset probed arm's EWMA lightly? Keep fresh sample weight via probe accumulator */
        e->cands[cand].ema_ms = 0.0;
        e->cands[cand].ema_tok = 0.0;
        e->cands[cand].samples = 0;
        e->reprobes++;
        int k = e->cands[cand].k;
        if (k == 0) e->skipped_steps++;
        return k;
    }
    int k = e->cands[e->active_idx].k;
    if (k == 0) e->skipped_steps++;
    return k;
}

static inline int tripi_spec_econ_active_k(const TriPiSpecEcon *e) {
    if (!e->adaptive_k || e->n_cands <= 0) return 0;
    return e->cands[e->active_idx].k;
}

/* Record the wall time (ms) and committed tokens for a pass executed at draft width k (0 = plain).
 * Updates per-width committed-token/ms EWMAs, advances calibration/re-probes, and applies hysteresis. */
static inline void tripi_spec_econ_note_width_pass(TriPiSpecEcon *e, int k, double pass_ms, int n_committed) {
    if (!e->adaptive_k || e->n_cands <= 0) return;
    if (n_committed < 1) n_committed = 1;
    if (pass_ms < 1e-6) pass_ms = 1e-6;
    if (k == 0) {
        e->ema_plain_ms = (e->ema_plain_ms <= 0.0) ? pass_ms : (0.8 * e->ema_plain_ms + 0.2 * pass_ms);
        e->plain_steps_since_probe++;
    } else {
        e->passes++;
        e->committed += (uint64_t)n_committed;
        e->plain_steps_since_probe = 0;
    }
    /* Ignore cold warmup pass before calibration begins */
    if (e->calib_idx == 0 && e->calib_rem == 1 && e->cands[0].samples == 0 && k != 0) {
        return;
    }
    int idx = tripi_spec_econ_find_width(e, k);
    if (idx < 0) return;
    TriPiSpecWidthArm *arm = &e->cands[idx];
    const double alpha = (k == 0) ? 0.20 : 0.25;
    arm->ema_ms  = (arm->samples == 0) ? pass_ms             : ((1.0 - alpha) * arm->ema_ms  + alpha * pass_ms);
    arm->ema_tok = (arm->samples == 0) ? (double)n_committed : ((1.0 - alpha) * arm->ema_tok + alpha * (double)n_committed);
    arm->samples++;

    if (e->ema_plain_ms > 0.0 && k > 0) {
        double tok_ms = arm->ema_ms / arm->ema_tok;
        e->last_ratio_x1000 = 1000.0 * tok_ms / e->ema_plain_ms;
    }

    /* 1. Initial calibration sweep across all candidates */
    if (e->calib_idx < e->n_cands && idx == e->calib_idx) {
        if (e->calib_rem > 0) e->calib_rem--;
        if (e->calib_rem <= 0) {
            e->calib_idx++;
            if (e->calib_idx < e->n_cands) {
                e->calib_rem = (e->cands[e->calib_idx].k == 0) ? 1 : TRIPI_SPEC_ECON_ADAPT_CALIB_PASSES;
            } else {
                /* Sweep complete: pick argmax committed tokens / ms */
                int best = 0;
                double best_tps = tripi_spec_econ_arm_tps(&e->cands[0]);
                for (int i = 1; i < e->n_cands; i++) {
                    double tps = tripi_spec_econ_arm_tps(&e->cands[i]);
                    if (tps > best_tps) { best_tps = tps; best = i; }
                }
                if (best != e->active_idx) {
                    if (e->cands[best].k == 0 && e->cands[e->active_idx].k > 0) {
                        e->off = 1;
                        e->off_events++;
                    } else if (e->cands[best].k > 0) {
                        e->off = 0;
                    }
                    e->active_idx = best;
                    e->width_switches++;
                } else {
                    e->off = (e->cands[best].k == 0) ? 1 : 0;
                }
                e->steps_since_switch = 0;
                e->steps_since_reprobe = 0;
            }
        }
        return;
    }

    /* 2. Periodic re-probe completion */
    if (e->probe_idx >= 0 && idx == e->probe_idx) {
        if (e->probe_rem > 0) e->probe_rem--;
        if (e->probe_rem <= 0) {
            int p_idx = e->probe_idx;
            e->probe_idx = -1;
            double cur_tps  = tripi_spec_econ_arm_tps(&e->cands[e->active_idx]);
            double cand_tps = tripi_spec_econ_arm_tps(&e->cands[p_idx]);
            if (cand_tps > cur_tps * (1.0 + TRIPI_SPEC_ECON_ADAPT_HYST_MARGIN)) {
                bool was_plain = (e->cands[e->active_idx].k == 0);
                bool now_plain = (e->cands[p_idx].k == 0);
                if (!was_plain && now_plain) { e->off = 1; e->off_events++; }
                else if (was_plain && !now_plain) { e->off = 0; }
                e->active_idx = p_idx;
                e->width_switches++;
                e->steps_since_switch = 0;
                e->reprobe_interval = TRIPI_SPEC_ECON_ADAPT_REPROBE_MIN;
            } else {
                if (e->reprobe_interval < TRIPI_SPEC_ECON_ADAPT_REPROBE_MAX) {
                    e->reprobe_interval *= 2u;
                    if (e->reprobe_interval > TRIPI_SPEC_ECON_ADAPT_REPROBE_MAX) {
                        e->reprobe_interval = TRIPI_SPEC_ECON_ADAPT_REPROBE_MAX;
                    }
                }
            }
        }
        return;
    }

    /* 3. Steady-state update on active width: if active width degrades below another known arm by > margin */
    e->steps_since_switch++;
    e->steps_since_reprobe++;
    if (e->steps_since_switch >= TRIPI_SPEC_ECON_ADAPT_MIN_HOLD) {
        double cur_tps = tripi_spec_econ_arm_tps(&e->cands[e->active_idx]);
        int best = e->active_idx;
        double best_tps = cur_tps;
        for (int i = 0; i < e->n_cands; i++) {
            if (i == e->active_idx || e->cands[i].samples == 0) continue;
            double tps = tripi_spec_econ_arm_tps(&e->cands[i]);
            if (tps > best_tps * (1.0 + TRIPI_SPEC_ECON_ADAPT_HYST_MARGIN)) {
                best_tps = tps;
                best = i;
            }
        }
        if (best != e->active_idx) {
            bool was_plain = (e->cands[e->active_idx].k == 0);
            bool now_plain = (e->cands[best].k == 0);
            if (!was_plain && now_plain) { e->off = 1; e->off_events++; }
            else if (was_plain && !now_plain) { e->off = 0; }
            e->active_idx = best;
            e->width_switches++;
            e->steps_since_switch = 0;
            e->steps_since_reprobe = 0;
            e->reprobe_interval = TRIPI_SPEC_ECON_ADAPT_REPROBE_MIN;
        }
    }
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
