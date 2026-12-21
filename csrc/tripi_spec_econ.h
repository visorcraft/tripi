/*
 * tripi_spec_econ.h - Speculative-decoding committed-token economics controller.
 *
 * Header-only, dependency-free (<math.h>, <stdint.h>, <stdbool.h>, <stddef.h>), ARM-independent.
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

#include <math.h>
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
#ifndef TRIPI_SPEC_ECON_PLD_CALIB_SKIP_CAP
#define TRIPI_SPEC_ECON_PLD_CALIB_SKIP_CAP 8u /* max consecutive PLD hits allowed to defer a calibration step */
#endif
#ifndef TRIPI_SPEC_ECON_ACC_DECAY
#define TRIPI_SPEC_ECON_ACC_DECAY 0.85   /* per-spec-round decay for shared censored acceptance */
#endif
#ifndef TRIPI_SPEC_ECON_PLAIN_ACC_DECAY
#define TRIPI_SPEC_ECON_PLAIN_ACC_DECAY 0.94 /* per-plain-step decay so stale rejection history fades while parked */
#endif
#ifndef TRIPI_SPEC_ECON_PRIOR_MAX_SAMPLES
#define TRIPI_SPEC_ECON_PRIOR_MAX_SAMPLES 16u
#endif
#ifndef TRIPI_SPEC_ECON_PRIOR_MAX_TRIALS
#define TRIPI_SPEC_ECON_PRIOR_MAX_TRIALS 4.0
#endif

typedef enum {
    TRIPI_SPEC_PASS_WARMUP     = 0,
    TRIPI_SPEC_PASS_TRANSITION = 1,
    TRIPI_SPEC_PASS_PROBE      = 2,
    TRIPI_SPEC_PASS_STEADY     = 3,
    TRIPI_SPEC_PASS_TRUNCATED  = 4
} TriPiSpecPassKind;

typedef struct {
    int      k;           /* draft width: 0 = plain M=1 step, 1..15 = draft k tokens */
    double   ema_ms;      /* steady pass wall ms EWMA */
    double   ema_tok;     /* diagnostic committed-tokens EWMA */
    uint32_t samples;     /* eligible steady cost observations recorded at this width */
} TriPiSpecWidthArm;

typedef enum {
    TRIPI_SPEC_ECON_NEUTRAL = 0,
    TRIPI_SPEC_ECON_WIN     = 1,
    TRIPI_SPEC_ECON_LOSS    = 2
} TriPiSpecEconVerdict;

/* Per-engine compatibility key for persisted speculative economics priors (Patch 7). */
typedef struct {
    int      strategy_kind;  /* 1=drafter, 2=q4_mtp, 3=moe_mtp, 4=eagle3 */
    uint32_t backend_flags;  /* active backend bitmask (npu/dense27b/gemma4/gpu_head/gpu_shared/penalized) */
    int      has_stream;
    int      draft_vocab;
    int      dec_threads;
    int      lora_active;
} TriPiSpecEconPriorKey;

/* Engine-local persisted steady cost & weak acceptance prior (protected by eng->spec_prior_mu). */
typedef struct {
    bool                  valid;
    TriPiSpecEconPriorKey key;
    int                   n_cands;
    int                   k[TRIPI_SPEC_ECON_MAX_CANDS];
    double                cost_ms[TRIPI_SPEC_ECON_MAX_CANDS];
    uint32_t              samples[TRIPI_SPEC_ECON_MAX_CANDS];
    double                prior_hits;
    double                prior_trials;
    uint32_t              requests_committed;
} TriPiSpecEconPrior;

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
    bool              asym_ema;       /* TRIPI_SPEC_ADAPTIVE_EMA="asym" (up 0.20, down 0.50); default false ("sym") */
    bool              probe_fresh_cost; /* true once an eligible cost obs has updated the probed arm */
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
    uint32_t          pld_calib_skips; /* consecutive PLD hits that deferred the current calibration step */
    uint64_t          width_switches;
    TriPiSpecPassKind last_select_kind;
    double            req_hits;       /* shared per-request decayed right-censored draft hits */
    double            req_trials;     /* shared per-request decayed right-censored draft trials */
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
        .last_select_kind = TRIPI_SPEC_PASS_STEADY,
    };
}

static inline void tripi_spec_econ_set_asym_ema(TriPiSpecEcon *e, bool asym) {
    if (e) e->asym_ema = asym;
}

/* Iterative geometric sum E_k(a) = sum_{i=0..k} a^i (no pow(), safe at a -> 0 and a -> 1). */
static inline double tripi_spec_econ_expected_tok(int k, double a) {
    if (k <= 0) return 1.0;
    if (!isfinite(a) || a <= 0.0) return 1.0;
    if (a >= 1.0) return (double)(k + 1);
    double sum = 1.0;
    double term = 1.0;
    for (int i = 0; i < k; i++) {
        term *= a;
        sum += term;
    }
    return sum;
}

/* Point estimate of shared per-request draft acceptance probability in [0, 1]. */
static inline double tripi_spec_econ_acc_hat(const TriPiSpecEcon *e) {
    if (!e || !isfinite(e->req_trials) || e->req_trials <= 0.0) return 0.5;
    double a = e->req_hits / e->req_trials;
    if (!isfinite(a) || a < 0.0) return 0.0;
    if (a > 1.0) return 1.0;
    return a;
}

/* Smoothed Beta(1,1)-prior 1-SE upper bound on acceptance probability (avoids a=0 -> SE=0 lock-in).
 * Applied ONLY to the decision to park at k=0; ordinary a_hat is used between nonzero widths. */
static inline double tripi_spec_econ_acc_upper(const TriPiSpecEcon *e) {
    if (!e) return 1.0;
    double hits   = (isfinite(e->req_hits)   && e->req_hits   > 0.0) ? e->req_hits   : 0.0;
    double trials = (isfinite(e->req_trials) && e->req_trials > 0.0) ? e->req_trials : 0.0;
    if (hits > trials) hits = trials;
    double p_mean = (hits + 1.0) / (trials + 2.0);
    double var    = (p_mean * (1.0 - p_mean)) / (trials + 3.0);
    double se     = (var > 0.0) ? sqrt(var) : 0.0;
    double upper  = p_mean + se;
    if (trials > 0.0) {
        double a_hat = hits / trials;
        if (upper < a_hat) upper = a_hat;
    }
    if (upper < 0.0) upper = 0.0;
    if (upper > 1.0) upper = 1.0;
    return upper;
}

static inline double tripi_spec_econ_arm_tps(const TriPiSpecWidthArm *arm) {
    if (!arm || arm->samples == 0 || !isfinite(arm->ema_ms) || arm->ema_ms <= 0.0 ||
        !isfinite(arm->ema_tok) || arm->ema_tok <= 0.0) {
        return 0.0;
    }
    return arm->ema_tok / arm->ema_ms; /* committed tokens per ms */
}

static inline double tripi_spec_econ_arm_tps_at(const TriPiSpecWidthArm *arm, double a) {
    if (!arm || arm->samples == 0 || !isfinite(arm->ema_ms) || arm->ema_ms <= 0.0) return 0.0;
    return tripi_spec_econ_expected_tok(arm->k, a) / arm->ema_ms;
}

static inline int tripi_spec_econ_find_width(const TriPiSpecEcon *e, int k) {
    for (int i = 0; i < e->n_cands; i++) {
        if (e->cands[i].k == k) return i;
    }
    return -1;
}

/* Advance calib_idx past any candidates that are already priced (e.g. seeded from engine prior). */
static inline void tripi_spec_econ_skip_priced_calib(TriPiSpecEcon *e) {
    while (e->calib_idx < e->n_cands && e->cands[e->calib_idx].samples > 0 &&
           isfinite(e->cands[e->calib_idx].ema_ms) && e->cands[e->calib_idx].ema_ms > 0.0) {
        e->calib_idx++;
    }
    if (e->calib_idx < e->n_cands) {
        e->calib_rem = (e->cands[e->calib_idx].k == 0) ? 1 : TRIPI_SPEC_ECON_ADAPT_CALIB_PASSES;
    } else {
        e->calib_rem = 0;
    }
}

/* Pick the best width index given current shared acceptance and per-width steady cost_ms.
 * - Between nonzero widths: uses ordinary a_hat and global argmax FIRST, then compares ONCE
 *   against cur_tps * (1 + margin) when require_hysteresis is true.
 * - Parking at k=0: uses smoothed Beta-prior 1-SE upper bound alpha_upper so a=0 -> SE=0
 *   cannot lock in premature parking. */
static inline int tripi_spec_econ_choose_best_idx(const TriPiSpecEcon *e, bool require_hysteresis) {
    if (!e || e->n_cands <= 0) return 0;
    const double a_hat = tripi_spec_econ_acc_hat(e);
    const double a_up  = tripi_spec_econ_acc_upper(e);

    int idx_0 = -1;
    double tps_0 = 0.0;
    if (e->cands[0].k == 0 && e->cands[0].samples > 0 &&
        isfinite(e->cands[0].ema_ms) && e->cands[0].ema_ms > 0.0) {
        idx_0 = 0;
        tps_0 = 1.0 / e->cands[0].ema_ms;
    }

    int best_nz = -1;
    double best_nz_tps = 0.0;
    for (int i = 0; i < e->n_cands; i++) {
        if (e->cands[i].k <= 0 || e->cands[i].samples == 0) continue;
        double tps = tripi_spec_econ_arm_tps_at(&e->cands[i], a_hat);
        if (tps > best_nz_tps) {
            best_nz_tps = tps;
            best_nz = i;
        }
    }

    if (!require_hysteresis) {
        if (best_nz < 0) return (idx_0 >= 0) ? idx_0 : e->active_idx;
        if (idx_0 >= 0) {
            double best_nz_up = tripi_spec_econ_arm_tps_at(&e->cands[best_nz], a_up);
            if (tps_0 > best_nz_up) return idx_0;
        }
        return best_nz;
    }

    const double mult = 1.0 + TRIPI_SPEC_ECON_ADAPT_HYST_MARGIN;
    if (e->cands[e->active_idx].k == 0) {
        /* Currently parked at k=0: un-park if best nonzero width beats plain by > margin under a_hat. */
        if (best_nz >= 0 && tps_0 > 0.0 && best_nz_tps > tps_0 * mult) {
            return best_nz;
        }
        return e->active_idx;
    }

    /* Currently on a nonzero width: check parking at k=0 under alpha_upper, else global argmax nonzero under a_hat. */
    double cur_tps    = tripi_spec_econ_arm_tps_at(&e->cands[e->active_idx], a_hat);
    double cur_tps_up = tripi_spec_econ_arm_tps_at(&e->cands[e->active_idx], a_up);
    if (idx_0 >= 0) {
        double best_nz_up = (best_nz >= 0) ? tripi_spec_econ_arm_tps_at(&e->cands[best_nz], a_up) : 0.0;
        if (tps_0 > cur_tps_up * mult && tps_0 > best_nz_up) {
            return idx_0;
        }
    }
    if (best_nz >= 0 && best_nz != e->active_idx && best_nz_tps > cur_tps * mult) {
        return best_nz;
    }
    return e->active_idx;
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
    e->pld_calib_skips = 0;
    e->width_switches = 0;
    e->req_hits = 0.0;
    e->req_trials = 0.0;
}

/* Prior persistence helpers (Patch 7, engine-local only). */
static inline void tripi_spec_econ_prior_reset(TriPiSpecEconPrior *p) {
    if (!p) return;
    *p = (TriPiSpecEconPrior){0};
}

static inline bool tripi_spec_econ_prior_key_equal(const TriPiSpecEconPriorKey *a,
                                                   const TriPiSpecEconPriorKey *b) {
    if (!a || !b) return false;
    return a->strategy_kind == b->strategy_kind &&
           a->backend_flags == b->backend_flags &&
           a->has_stream    == b->has_stream &&
           a->draft_vocab   == b->draft_vocab &&
           a->dec_threads   == b->dec_threads &&
           a->lora_active   == b->lora_active;
}

/* Seed a request-local TriPiSpecEcon from a compatible engine-local prior.
 * Already-priced widths are skipped during initial calibration. */
static inline bool tripi_spec_econ_seed_from_prior(TriPiSpecEcon *e,
                                                   const TriPiSpecEconPrior *prior,
                                                   const TriPiSpecEconPriorKey *key) {
    if (!e || !e->adaptive_k || !prior || !prior->valid || !key) return false;
    if (!tripi_spec_econ_prior_key_equal(&prior->key, key)) return false;

    bool seeded_any = false;
    for (int i = 0; i < e->n_cands; i++) {
        int wk = e->cands[i].k;
        for (int j = 0; j < prior->n_cands && j < TRIPI_SPEC_ECON_MAX_CANDS; j++) {
            if (prior->k[j] == wk && prior->samples[j] > 0 &&
                isfinite(prior->cost_ms[j]) && prior->cost_ms[j] > 0.0) {
                e->cands[i].ema_ms = prior->cost_ms[j];
                e->cands[i].samples = (prior->samples[j] > TRIPI_SPEC_ECON_PRIOR_MAX_SAMPLES)
                                    ? TRIPI_SPEC_ECON_PRIOR_MAX_SAMPLES : prior->samples[j];
                if (wk == 0) {
                    e->ema_plain_ms = prior->cost_ms[j];
                    e->cands[i].ema_tok = 1.0;
                }
                seeded_any = true;
                break;
            }
        }
    }
    if (!seeded_any) return false;

    if (isfinite(prior->prior_trials) && prior->prior_trials > 0.0 &&
        isfinite(prior->prior_hits) && prior->prior_hits >= 0.0) {
        double t = prior->prior_trials;
        double h = prior->prior_hits;
        if (h > t) h = t;
        if (t > TRIPI_SPEC_ECON_PRIOR_MAX_TRIALS) {
            double sc = TRIPI_SPEC_ECON_PRIOR_MAX_TRIALS / t;
            h *= sc;
            t = TRIPI_SPEC_ECON_PRIOR_MAX_TRIALS;
        }
        e->req_hits = h;
        e->req_trials = t;
    }

    tripi_spec_econ_skip_priced_calib(e);
    if (e->calib_idx >= e->n_cands) {
        int best = tripi_spec_econ_choose_best_idx(e, false);
        e->active_idx = best;
        e->off = (e->cands[best].k == 0) ? 1 : 0;
        e->steps_since_switch = 0;
        e->steps_since_reprobe = 0;
    }
    return true;
}

/* Commit learned steady costs and weak acceptance prior back to the engine-local prior.
 * Callers MUST only invoke this when gen_rc == 0 and backend error status is 0. */
static inline void tripi_spec_econ_commit_to_prior(TriPiSpecEconPrior *prior,
                                                   const TriPiSpecEconPriorKey *key,
                                                   const TriPiSpecEcon *e) {
    if (!prior || !key || !e || !e->adaptive_k || e->n_cands <= 0) return;

    bool has_any_cost = false;
    for (int i = 0; i < e->n_cands; i++) {
        if (e->cands[i].samples > 0 && isfinite(e->cands[i].ema_ms) && e->cands[i].ema_ms > 0.0) {
            has_any_cost = true;
            break;
        }
    }
    if (!has_any_cost) return;

    if (!prior->valid || !tripi_spec_econ_prior_key_equal(&prior->key, key)) {
        tripi_spec_econ_prior_reset(prior);
        prior->valid = true;
        prior->key = *key;
    }

    for (int i = 0; i < e->n_cands; i++) {
        const TriPiSpecWidthArm *arm = &e->cands[i];
        if (arm->samples == 0 || !isfinite(arm->ema_ms) || arm->ema_ms <= 0.0) continue;
        int found = -1;
        for (int j = 0; j < prior->n_cands && j < TRIPI_SPEC_ECON_MAX_CANDS; j++) {
            if (prior->k[j] == arm->k) { found = j; break; }
        }
        if (found >= 0) {
            prior->cost_ms[found] = 0.5 * prior->cost_ms[found] + 0.5 * arm->ema_ms;
            uint32_t ns = prior->samples[found] + arm->samples;
            if (ns > TRIPI_SPEC_ECON_PRIOR_MAX_SAMPLES) ns = TRIPI_SPEC_ECON_PRIOR_MAX_SAMPLES;
            prior->samples[found] = ns;
        } else if (prior->n_cands < TRIPI_SPEC_ECON_MAX_CANDS) {
            int idx = prior->n_cands++;
            prior->k[idx] = arm->k;
            prior->cost_ms[idx] = arm->ema_ms;
            prior->samples[idx] = (arm->samples > TRIPI_SPEC_ECON_PRIOR_MAX_SAMPLES)
                                ? TRIPI_SPEC_ECON_PRIOR_MAX_SAMPLES : arm->samples;
        }
    }

    if (isfinite(e->req_trials) && e->req_trials > 0.0 &&
        isfinite(e->req_hits) && e->req_hits >= 0.0) {
        double req_a = e->req_hits / e->req_trials;
        if (req_a < 0.0) req_a = 0.0;
        if (req_a > 1.0) req_a = 1.0;
        double add_t = (e->req_trials > 2.0) ? 2.0 : e->req_trials;
        double add_h = req_a * add_t;
        double new_t = 0.5 * prior->prior_trials + add_t;
        double new_h = 0.5 * prior->prior_hits + add_h;
        if (new_t > TRIPI_SPEC_ECON_PRIOR_MAX_TRIALS) {
            double sc = TRIPI_SPEC_ECON_PRIOR_MAX_TRIALS / new_t;
            new_h *= sc;
            new_t = TRIPI_SPEC_ECON_PRIOR_MAX_TRIALS;
        }
        prior->prior_hits = new_h;
        prior->prior_trials = new_t;
    }

    prior->requests_committed++;
}

/* Bounded PLD calibration-opportunity cap: prevents PLD-heavy prompts from starving calibration. */
static inline bool tripi_spec_econ_allow_pld(const TriPiSpecEcon *e) {
    if (!e || !e->adaptive_k) return true;
    if (e->warmup > 0 || e->calib_idx >= e->n_cands) return true;
    return e->pld_calib_skips < TRIPI_SPEC_ECON_PLD_CALIB_SKIP_CAP;
}

static inline void tripi_spec_econ_note_pld_skip(TriPiSpecEcon *e) {
    if (!e || !e->adaptive_k) return;
    if (e->warmup == 0 && e->calib_idx < e->n_cands) {
        e->pld_calib_skips++;
    }
}

/* Select the draft width k (0 = plain M=1 step, >0 = draft k tokens) and explicit pass kind
 * for the next decode iteration. Only used when e->adaptive_k is true. */
static inline int tripi_spec_econ_select_k_ex(TriPiSpecEcon *e, TriPiSpecPassKind *out_kind) {
    if (!e || !e->adaptive_k || e->n_cands <= 0) {
        if (out_kind) *out_kind = TRIPI_SPEC_PASS_STEADY;
        return 0;
    }
    if (e->warmup > 0) {
        e->warmup--;
        e->last_select_kind = TRIPI_SPEC_PASS_WARMUP;
        if (out_kind) *out_kind = TRIPI_SPEC_PASS_WARMUP;
        return e->cands[e->active_idx].k;
    }
    if (e->calib_idx < e->n_cands) {
        int k = e->cands[e->calib_idx].k;
        e->last_select_kind = TRIPI_SPEC_PASS_PROBE;
        if (out_kind) *out_kind = TRIPI_SPEC_PASS_PROBE;
        if (k == 0) e->skipped_steps++;
        return k;
    }
    if (e->probe_idx >= 0 && e->probe_rem > 0) {
        int k = e->cands[e->probe_idx].k;
        e->last_select_kind = TRIPI_SPEC_PASS_PROBE;
        if (out_kind) *out_kind = TRIPI_SPEC_PASS_PROBE;
        if (k == 0) e->skipped_steps++;
        return k;
    }
    if (e->steps_since_reprobe >= e->reprobe_interval &&
        e->steps_since_switch >= TRIPI_SPEC_ECON_ADAPT_MIN_HOLD &&
        e->n_cands > 1) {
        /* Pick next non-active candidate round-robin; preserve existing cost_ms until eligible obs arrives! */
        int cand = e->probe_rr % e->n_cands;
        if (cand == e->active_idx) cand = (cand + 1) % e->n_cands;
        e->probe_rr = (cand + 1) % e->n_cands;
        e->probe_idx = cand;
        e->probe_rem = (e->cands[cand].k == 0) ? 1 : TRIPI_SPEC_ECON_ADAPT_CALIB_PASSES;
        e->probe_fresh_cost = false;
        e->steps_since_reprobe = 0;
        e->reprobes++;
        e->last_select_kind = TRIPI_SPEC_PASS_PROBE;
        if (out_kind) *out_kind = TRIPI_SPEC_PASS_PROBE;
        int k = e->cands[cand].k;
        if (k == 0) e->skipped_steps++;
        return k;
    }
    e->last_select_kind = TRIPI_SPEC_PASS_STEADY;
    if (out_kind) *out_kind = TRIPI_SPEC_PASS_STEADY;
    int k = e->cands[e->active_idx].k;
    if (k == 0) e->skipped_steps++;
    return k;
}

static inline int tripi_spec_econ_select_k(TriPiSpecEcon *e) {
    return tripi_spec_econ_select_k_ex(e, NULL);
}

static inline int tripi_spec_econ_active_k(const TriPiSpecEcon *e) {
    if (!e->adaptive_k || e->n_cands <= 0) return 0;
    return e->cands[e->active_idx].k;
}

static inline void tripi_spec_econ_apply_switch(TriPiSpecEcon *e, int target_idx, bool reset_reprobe) {
    if (target_idx == e->active_idx) return;
    bool was_plain = (e->cands[e->active_idx].k == 0);
    bool now_plain = (e->cands[target_idx].k == 0);
    if (!was_plain && now_plain) { e->off = 1; e->off_events++; }
    else if (was_plain && !now_plain) { e->off = 0; }
    e->active_idx = target_idx;
    e->width_switches++;
    e->steps_since_switch = 0;
    if (reset_reprobe) {
        e->steps_since_reprobe = 0;
        e->reprobe_interval = TRIPI_SPEC_ECON_ADAPT_REPROBE_MIN;
    }
}

/* Record a pass executed at draft width k (0 = plain) with explicit pass classification and
 * right-censored accepted draft count.
 * - WARMUP and TRUNCATED passes are excluded from steady cost calibration and state transitions.
 * - TRANSITION passes (e.g. external drafter catch-up transitions) are excluded from steady cost
 *   calibration, but completed spec TRANSITION passes still update shared censored acceptance and
 *   advance round 1 of a 2-round probe so round 2 prices steady cost. */
static inline void tripi_spec_econ_note_width_pass_ex(TriPiSpecEcon *e,
                                                      int k,
                                                      double pass_ms,
                                                      int n_committed,
                                                      int accepted_drafts,
                                                      TriPiSpecPassKind kind) {
    if (!e || !e->adaptive_k || e->n_cands <= 0) return;
    if (!isfinite(pass_ms) || pass_ms <= 0.0) return; /* guard NaN/Inf/non-positive elapsed times */
    if (n_committed < 0) n_committed = 0;

    if (k == 0) {
        e->plain_steps_since_probe++;
    } else {
        e->passes++;
        e->committed += (uint64_t)n_committed;
        e->plain_steps_since_probe = 0;
    }

    if (kind == TRIPI_SPEC_PASS_WARMUP || kind == TRIPI_SPEC_PASS_TRUNCATED) {
        return;
    }

    int idx = tripi_spec_econ_find_width(e, k);
    if (idx < 0) return;
    TriPiSpecWidthArm *arm = &e->cands[idx];

    /* Shared right-censored acceptance update on every completed non-PLD spec round */
    if (k > 0) {
        int s = accepted_drafts;
        if (s < 0) s = 0;
        if (s > k) s = k;
        int t = s + (s < k ? 1 : 0);
        e->req_hits   = e->req_hits   * TRIPI_SPEC_ECON_ACC_DECAY + (double)s;
        e->req_trials = e->req_trials * TRIPI_SPEC_ECON_ACC_DECAY + (double)t;
    } else if (kind != TRIPI_SPEC_PASS_TRANSITION) {
        /* Gentle decay while running steady plain steps so stale rejections fade before re-probe */
        e->req_hits   *= TRIPI_SPEC_ECON_PLAIN_ACC_DECAY;
        e->req_trials *= TRIPI_SPEC_ECON_PLAIN_ACC_DECAY;
    }

    /* Update steady cost EWMA only on eligible (non-TRANSITION) passes */
    bool cost_eligible = (kind != TRIPI_SPEC_PASS_TRANSITION);
    if (cost_eligible) {
        int tok_eff = (n_committed < 1) ? 1 : n_committed;
        if (k == 0) {
            e->ema_plain_ms = (e->ema_plain_ms <= 0.0) ? pass_ms : (0.8 * e->ema_plain_ms + 0.2 * pass_ms);
        }
        if (e->probe_idx == idx && !e->probe_fresh_cost) {
            /* First eligible observation of a re-probe replaces stale cost_ms cleanly. */
            arm->ema_ms  = pass_ms;
            arm->ema_tok = (double)tok_eff;
            e->probe_fresh_cost = true;
        } else {
            double alpha;
            if (e->asym_ema && arm->samples > 0) {
                alpha = (pass_ms > arm->ema_ms) ? 0.20 : 0.50;
            } else {
                alpha = (k == 0) ? 0.20 : 0.25;
            }
            arm->ema_ms  = (arm->samples == 0) ? pass_ms         : ((1.0 - alpha) * arm->ema_ms  + alpha * pass_ms);
            arm->ema_tok = (arm->samples == 0) ? (double)tok_eff : ((1.0 - alpha) * arm->ema_tok + alpha * (double)tok_eff);
        }
        arm->samples++;
    }

    if (e->ema_plain_ms > 0.0 && k > 0 && arm->samples > 0) {
        double a_hat = tripi_spec_econ_acc_hat(e);
        double tok_ms = arm->ema_ms / tripi_spec_econ_expected_tok(k, a_hat);
        e->last_ratio_x1000 = 1000.0 * tok_ms / e->ema_plain_ms;
    }

    /* 1. Initial calibration sweep across all unpriced candidates */
    if (e->calib_idx < e->n_cands && idx == e->calib_idx) {
        /* For k=0, a TRANSITION pass does not price steady plain cost, so wait for a steady pass.
         * For k>0, a TRANSITION pass (round 1 after run_plain) consumes 1 of 2 probe rounds so
         * round 2 prices steady cost; do not finish the last round without a cost sample. */
        bool advance = cost_eligible || (k > 0 && (e->calib_rem > 1 || arm->samples > 0));
        if (advance) {
            e->pld_calib_skips = 0;
            if (e->calib_rem > 0) e->calib_rem--;
            if (e->calib_rem <= 0) {
                e->calib_idx++;
                tripi_spec_econ_skip_priced_calib(e);
                if (e->calib_idx >= e->n_cands) {
                    int best = tripi_spec_econ_choose_best_idx(e, false);
                    if (best != e->active_idx) {
                        tripi_spec_econ_apply_switch(e, best, true);
                    } else {
                        e->off = (e->cands[best].k == 0) ? 1 : 0;
                        e->steps_since_switch = 0;
                        e->steps_since_reprobe = 0;
                    }
                }
            }
        }
        return;
    }

    /* 2. Periodic re-probe completion */
    if (e->probe_idx >= 0 && idx == e->probe_idx) {
        bool advance = cost_eligible || (k > 0 && (e->probe_rem > 1 || arm->samples > 0));
        if (advance) {
            if (e->probe_rem > 0) e->probe_rem--;
            if (e->probe_rem <= 0) {
                int p_idx = e->probe_idx;
                e->probe_idx = -1;
                if (e->cands[p_idx].samples > 0) {
                    const double mult = 1.0 + TRIPI_SPEC_ECON_ADAPT_HYST_MARGIN;
                    bool should_switch = false;
                    if (e->cands[p_idx].k == 0 && e->cands[e->active_idx].k > 0) {
                        double a_up = tripi_spec_econ_acc_upper(e);
                        double tps_0 = tripi_spec_econ_arm_tps_at(&e->cands[p_idx], 0.0);
                        double cur_up = tripi_spec_econ_arm_tps_at(&e->cands[e->active_idx], a_up);
                        should_switch = (tps_0 > cur_up * mult);
                    } else {
                        double a_hat = tripi_spec_econ_acc_hat(e);
                        double cur_tps = tripi_spec_econ_arm_tps_at(&e->cands[e->active_idx], a_hat);
                        double cand_tps = tripi_spec_econ_arm_tps_at(&e->cands[p_idx], a_hat);
                        should_switch = (cand_tps > cur_tps * mult);
                    }
                    if (should_switch) {
                        tripi_spec_econ_apply_switch(e, p_idx, true);
                    } else {
                        if (e->reprobe_interval < TRIPI_SPEC_ECON_ADAPT_REPROBE_MAX) {
                            e->reprobe_interval *= 2u;
                            if (e->reprobe_interval > TRIPI_SPEC_ECON_ADAPT_REPROBE_MAX) {
                                e->reprobe_interval = TRIPI_SPEC_ECON_ADAPT_REPROBE_MAX;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    /* 3. Steady-state update on active width: global argmax first, then single hysteresis check */
    e->steps_since_switch++;
    e->steps_since_reprobe++;
    if (e->steps_since_switch >= TRIPI_SPEC_ECON_ADAPT_MIN_HOLD) {
        int best = tripi_spec_econ_choose_best_idx(e, true);
        if (best != e->active_idx) {
            tripi_spec_econ_apply_switch(e, best, true);
        }
    }
}

/* Convenience wrapper for callers using select_k() without explicit pass classification. */
static inline void tripi_spec_econ_note_width_pass(TriPiSpecEcon *e, int k, double pass_ms, int n_committed) {
    if (!e) return;
    int accepted = (k > 0 && n_committed > 0) ? (n_committed - 1) : 0;
    if (accepted > k) accepted = k;
    tripi_spec_econ_note_width_pass_ex(e, k, pass_ms, n_committed, accepted, e->last_select_kind);
}

/* Feed the wall time (ms) of one plain single-token step into the plain EWMA. */
static inline void tripi_spec_econ_note_plain(TriPiSpecEcon *e, double ms) {
    if (!e || !isfinite(ms) || ms <= 0.0) return;
    e->ema_plain_ms = (e->ema_plain_ms <= 0.0) ? ms : (0.8 * e->ema_plain_ms + 0.2 * ms);
    e->plain_steps_since_probe++;
}

/* Feed one speculative pass: `pass_ms` wall time for the `n_committed` tokens it committed to the KV cache.
 * Updates the PLD estimator on every pass and counts the pass (as a re-probe when it follows a window).
 * Returns the PLD verdict: per-pass-ratio EWMA against the plain reference (WIN while there is no plain
 * reference yet).  The token-weighted estimate used by the geometric policy is updated here too, except
 * during a re-probe, where PROBE_PASSES passes are pooled into one sample (see judge). */
static inline TriPiSpecEconVerdict tripi_spec_econ_note_pass(TriPiSpecEcon *e, double pass_ms, int n_committed) {
    if (!e || !isfinite(pass_ms) || pass_ms <= 0.0) return TRIPI_SPEC_ECON_NEUTRAL;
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
