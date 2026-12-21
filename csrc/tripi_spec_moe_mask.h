/*
 * tripi_spec_moe_mask.h - Lossless speculative MoE routing mask for low-confidence
 * tail draft rows. Masked rows reuse the last kept row's expert IDs so unique-expert
 * loads drop. Replay ownership lives with the speculative generation caller above
 * the authoritative LM head: if the exact prefix survives, the caller restores state
 * and executes a full unmasked verification pass so output tokens stay exact.
 */
#ifndef TRIPI_SPEC_MOE_MASK_H
#define TRIPI_SPEC_MOE_MASK_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel for set_next_verify_keep_rows(): full unmasked exact replay pass
 * (keeps approximate expert pruning disabled and suppresses route telemetry). */
#define TRIPI_SPEC_MOE_KEEP_EXACT_REPLAY (-1)

/* Opt-in by default (0 when unset/empty). Truthy: 1, t/T, y/Y, on/ON, force/FORCE. */
static inline int tripi_spec_moe_env_truthy(const char *v) {
    if (!v || !v[0]) return 0;
    if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return 1;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N') && v[2] == '\0') return 1;
    if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'o' || v[1] == 'O') &&
        (v[2] == 'r' || v[2] == 'R') && (v[3] == 'c' || v[3] == 'C') &&
        (v[4] == 'e' || v[4] == 'E') && v[5] == '\0') return 1;
    return 0;
}

static inline int tripi_spec_moe_mask_enabled(void) {
    return tripi_spec_moe_env_truthy(getenv("TRIPI_SPEC_MOE_MASK"));
}

/* Opt-in diagnostic profiling of Qwen4 MTP logit margin vs acceptance (default OFF). */
static inline int tripi_mtp_conf_prof_enabled(void) {
    return tripi_spec_moe_env_truthy(getenv("TRIPI_MTP_CONF_PROF"));
}

/* Opt-in calibrated lossless MoE tail masking for Qwen4 MTP CPU-head path (default OFF). */
static inline int tripi_spec_moe_mask_mtp_enabled(void) {
    return tripi_spec_moe_env_truthy(getenv("TRIPI_SPEC_MOE_MASK_MTP"));
}

/* Mutual exclusion between strict lossless tail masking and approximate expert pruning:
 * whenever lossless masking is enabled, active (spec_keep_rows >= 2), or running its
 * exact replay pass (exact_replay != 0), approximate pruning MUST be skipped so exact
 * parity holds strictly. */
static inline int tripi_spec_moe_prune_allowed(int spec_keep_rows, int mask_enabled, int exact_replay) {
    if (spec_keep_rows >= 2) return 0;
    if (mask_enabled || exact_replay) return 0;
    return 1;
}

/* True when TRIPI_SPEC_MOE_MASK=force (allows explicit benchmarking on resident MoE). */
static inline int tripi_spec_moe_mask_forced(void) {
    const char *v = getenv("TRIPI_SPEC_MOE_MASK");
    if (!v || !v[0]) return 0;
    if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'o' || v[1] == 'O') &&
        (v[2] == 'r' || v[2] == 'R') && (v[3] == 'c' || v[3] == 'C') &&
        (v[4] == 'e' || v[4] == 'E') && v[5] == '\0') return 1;
    return 0;
}

/* Log survival threshold for prefix truncation. Default prob threshold = 0.10. */
static inline float tripi_spec_moe_mask_log_threshold(void) {
    float p = 0.10f;
    const char *v = getenv("TRIPI_SPEC_MOE_MASK_THRESH");
    if (v && v[0]) {
        char *end = NULL;
        float parsed = strtof(v, &end);
        if (end && end != v && isfinite(parsed) && parsed > 1e-6f && parsed < 1.0f) {
            p = parsed;
        }
    }
    return logf(p);
}

/* Choose exact prefix row count keep_rows in [2, kd + 1] from draft log-probabilities.
 * draft_logp[0..kd-1] holds log(p_i) <= 0 for each drafted token i = 1..kd.
 * Returns m = kd + 1 (full exact verify) if confidence is missing, invalid, or stays
 * above log_threshold across all draft positions. */
static inline int tripi_spec_moe_choose_keep_rows(
    const float *draft_logp,
    int kd,
    float log_threshold
) {
    const int m = kd + 1;
    if (!draft_logp || kd < 2 || !isfinite(log_threshold)) return m;
    double log_survival = 0.0;
    for (int j = 1; j <= kd; j++) {
        float lp = draft_logp[j - 1];
        if (!isfinite(lp) || lp > 0.0f) return m;
        log_survival += (double)lp;
        if (j >= 2 && log_survival < (double)log_threshold) {
            return j;
        }
    }
    return m;
}

static inline int tripi_spec_moe_unique_count_strided(
    int n_rows,
    int topk,
    int row_stride,
    const int32_t *ids,
    int n_experts
) {
    if (!ids || n_rows <= 0 || topk <= 0 || row_stride < topk || n_experts <= 0) return 0;
    int seen_cap = (n_experts + 63) / 64;
    uint64_t seen_stack[16];
    uint64_t *seen = seen_stack;
    if (seen_cap > 16) {
        seen = (uint64_t *)calloc((size_t)seen_cap, sizeof(uint64_t));
        if (!seen) return 0;
    } else {
        memset(seen_stack, 0, sizeof(seen_stack));
    }
    int ucnt = 0;
    for (int t = 0; t < n_rows; t++) {
        const int32_t *row = ids + (size_t)t * (size_t)row_stride;
        for (int k = 0; k < topk; k++) {
            int e = row[k];
            if (e < 0 || e >= n_experts) continue;
            uint64_t bit = 1ULL << (e & 63);
            if (!(seen[e >> 6] & bit)) {
                seen[e >> 6] |= bit;
                ucnt++;
            }
        }
    }
    if (seen != seen_stack) free(seen);
    return ucnt;
}

static inline int tripi_spec_moe_unique_count(int n_rows, int topk, const int32_t *ids, int n_experts) {
    return tripi_spec_moe_unique_count_strided(n_rows, topk, topk, ids, n_experts);
}

/* Copy last kept row's topk experts (row keep_rows - 1) onto masked tail rows
 * [keep_rows .. n_rows - 1] using explicit physical row_stride >= topk.
 * Padding elements [topk .. row_stride) are never read or modified.
 * Returns effective keep_rows applied, or n_rows when no masking is applied. */
static inline int tripi_spec_moe_mask_tail_strided(
    int n_rows,
    int topk,
    int row_stride,
    int keep_rows,
    int32_t *top_ids,
    float *top_wts
) {
    if (!top_ids || n_rows <= 0) return (n_rows > 0) ? n_rows : 0;
    if (topk <= 0 || row_stride < topk || keep_rows < 2 || keep_rows >= n_rows) {
        return n_rows;
    }
    const int src = keep_rows - 1;
    const int32_t *src_ids = top_ids + (size_t)src * (size_t)row_stride;
    const float   *src_wts = top_wts ? (top_wts + (size_t)src * (size_t)row_stride) : NULL;
    for (int t = keep_rows; t < n_rows; t++) {
        memcpy(top_ids + (size_t)t * (size_t)row_stride,
               src_ids,
               (size_t)topk * sizeof(int32_t));
        if (src_wts) {
            memcpy(top_wts + (size_t)t * (size_t)row_stride,
                   src_wts,
                   (size_t)topk * sizeof(float));
        }
    }
    return keep_rows;
}

/* Skip masked tail rows [keep_rows .. n_rows - 1] by setting top_ids = -1 and
 * top_wts = 0.0f across [0 .. topk) using explicit physical row_stride >= topk.
 * Padding elements [topk .. row_stride) are never read or modified.
 * Unlike aliasing onto row keep_rows - 1, skipping avoids wasted FLOPs on
 * discarded tail rows and prevents artificial mc promotion on row keep_rows - 1.
 * Returns effective keep_rows applied, or n_rows when no skipping is applied. */
static inline int tripi_spec_moe_skip_tail_strided(
    int n_rows,
    int topk,
    int row_stride,
    int keep_rows,
    int32_t *top_ids,
    float *top_wts
) {
    if (!top_ids || n_rows <= 0) return (n_rows > 0) ? n_rows : 0;
    if (topk <= 0 || row_stride < topk || keep_rows < 2 || keep_rows >= n_rows) {
        return n_rows;
    }
    for (int t = keep_rows; t < n_rows; t++) {
        int32_t *dst_ids = top_ids + (size_t)t * (size_t)row_stride;
        float   *dst_wts = top_wts ? (top_wts + (size_t)t * (size_t)row_stride) : NULL;
        for (int k = 0; k < topk; k++) {
            dst_ids[k] = -1;
            if (dst_wts) dst_wts[k] = 0.0f;
        }
    }
    return keep_rows;
}

static inline int tripi_spec_greedy_accept(const int32_t *toks, const int32_t *g_ids, int m_ver) {
    int a = 1;
    if (!toks || !g_ids || m_ver <= 1) return a;
    while (a < m_ver && toks[a] == g_ids[a - 1]) a++;
    return a;
}

/* Bounded exact-prefix check: returns 1 iff masking was active (2 <= keep_rows < m_ver)
 * and every exact prediction in [0 .. keep_rows - 1] accepted its draft token, meaning
 * row keep_rows would be consumed and a full unmasked replay is required.
 * Never inspects approximate predictions at indices >= keep_rows. */
static inline int tripi_spec_moe_prefix_survived(
    const int32_t *toks,
    const int32_t *g_ids,
    int m_ver,
    int keep_rows
) {
    if (!toks || !g_ids || keep_rows < 2 || keep_rows >= m_ver) return 0;
    for (int i = 0; i < keep_rows; i++) {
        if (g_ids[i] != toks[i + 1]) return 0;
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * Economic replay gate (per verify width m_ver):
 * Tracks measured C_masked, C_replay, C_full, and p_replay per width and
 * admits masking iff C_masked + p_replay * C_replay < C_full.
 * Retains the hard cutoff (attempts >= 4 && replays * 2 > attempts) ONLY
 * during initial warmup before full-pass cost telemetry is available.
 * ------------------------------------------------------------------------- */
enum {
    TRIPI_SPEC_MOE_MASK_MAX_M = 18,
    TRIPI_SPEC_MOE_MASK_WARMUP_ATTEMPTS = 4
};

typedef struct {
    double c_masked_ms;
    double c_replay_ms;
    double c_full_ms;
    double p_replay;
    int    n_masked;
    int    n_replays;
    int    n_full;
} TriPiSpecMoeMaskWidthStats;

typedef struct {
    TriPiSpecMoeMaskWidthStats w[TRIPI_SPEC_MOE_MASK_MAX_M];
    double alpha;
    int    warmup_attempts;
    int    total_attempts;
    int    total_replays;
} TriPiSpecMoeMaskEcon;

static inline void tripi_spec_moe_mask_econ_init(TriPiSpecMoeMaskEcon *e) {
    if (!e) return;
    memset(e, 0, sizeof(*e));
    e->alpha = 0.25;
    e->warmup_attempts = TRIPI_SPEC_MOE_MASK_WARMUP_ATTEMPTS;
}

static inline void tripi_spec_moe_mask_econ_observe_full(
    TriPiSpecMoeMaskEcon *e,
    int m_ver,
    double full_ms
) {
    if (!e || m_ver < 3 || m_ver >= TRIPI_SPEC_MOE_MASK_MAX_M) return;
    if (!isfinite(full_ms) || full_ms <= 0.0) return;
    TriPiSpecMoeMaskWidthStats *w = &e->w[m_ver];
    if (w->n_full == 0) {
        w->c_full_ms = full_ms;
    } else {
        w->c_full_ms = e->alpha * full_ms + (1.0 - e->alpha) * w->c_full_ms;
    }
    w->n_full++;
}

static inline void tripi_spec_moe_mask_econ_observe_masked(
    TriPiSpecMoeMaskEcon *e,
    int m_ver,
    double masked_ms,
    int replayed,
    double replay_ms
) {
    if (!e || m_ver < 3 || m_ver >= TRIPI_SPEC_MOE_MASK_MAX_M) return;
    if (!isfinite(masked_ms) || masked_ms <= 0.0) return;
    TriPiSpecMoeMaskWidthStats *w = &e->w[m_ver];
    if (w->n_masked == 0) {
        w->c_masked_ms = masked_ms;
    } else {
        w->c_masked_ms = e->alpha * masked_ms + (1.0 - e->alpha) * w->c_masked_ms;
    }
    w->n_masked++;
    e->total_attempts++;
    if (replayed) {
        w->n_replays++;
        e->total_replays++;
        if (isfinite(replay_ms) && replay_ms > 0.0) {
            if (w->n_replays == 1 || w->c_replay_ms <= 0.0) {
                w->c_replay_ms = replay_ms;
            } else {
                w->c_replay_ms = e->alpha * replay_ms + (1.0 - e->alpha) * w->c_replay_ms;
            }
        }
    }
    if (w->n_masked <= e->warmup_attempts) {
        w->p_replay = (double)w->n_replays / (double)w->n_masked;
    } else {
        w->p_replay = e->alpha * (replayed ? 1.0 : 0.0) + (1.0 - e->alpha) * w->p_replay;
    }
}

static inline double tripi_spec_moe_mask_econ_expected_ms(
    const TriPiSpecMoeMaskEcon *e,
    int m_ver
) {
    if (!e || m_ver < 3 || m_ver >= TRIPI_SPEC_MOE_MASK_MAX_M) return NAN;
    const TriPiSpecMoeMaskWidthStats *w = &e->w[m_ver];
    if (w->n_masked <= 0 || w->c_masked_ms <= 0.0) return NAN;
    double c_rep = (w->n_replays > 0 && w->c_replay_ms > 0.0) ? w->c_replay_ms : w->c_full_ms;
    if (c_rep <= 0.0 && w->p_replay > 0.0) return NAN;
    return w->c_masked_ms + w->p_replay * c_rep;
}

/* Break-even admission for width m_ver:
 *   - Once warmup_attempts masked passes AND >= 1 full pass have been measured
 *     for this width, admit iff C_masked + p_replay * C_replay < C_full.
 *   - During initial warmup (before C_full is measured), retain the hard
 *     attempts >= 4 && replays * 2 > attempts safety cutoff. */
static inline int tripi_spec_moe_mask_econ_admit(
    const TriPiSpecMoeMaskEcon *e,
    int m_ver
) {
    if (!e || m_ver < 3 || m_ver >= TRIPI_SPEC_MOE_MASK_MAX_M) return 0;
    const TriPiSpecMoeMaskWidthStats *w = &e->w[m_ver];
    if (w->n_masked >= e->warmup_attempts && w->n_full >= 1 &&
        w->c_masked_ms > 0.0 && w->c_full_ms > 0.0) {
        double exp_ms = tripi_spec_moe_mask_econ_expected_ms(e, m_ver);
        if (!isfinite(exp_ms)) return 0;
        return (exp_ms < w->c_full_ms) ? 1 : 0;
    }
    if (w->n_masked >= e->warmup_attempts && w->n_replays * 2 > w->n_masked) {
        return 0;
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * Experimental Qwen4 MTP confidence instrumentation & opt-in calibration:
 * Tracks per-depth logit margin -> empirical acceptance separately for full
 * vocab vs reduced --draft-vocab. GPU head paths that do not return a valid
 * margin remain ineligible (return full unmasked keep_rows = kd + 1).
 * ------------------------------------------------------------------------- */
enum {
    TRIPI_MTP_VOCAB_FULL = 0,
    TRIPI_MTP_VOCAB_REDUCED = 1,
    TRIPI_MTP_VOCAB_REGIMES = 2,
    TRIPI_MTP_CONF_MAX_DEPTH = 16,
    TRIPI_MTP_CONF_N_BINS = 8,
    TRIPI_MTP_CONF_MIN_BIN_SAMPLES = 8
};

typedef struct {
    uint32_t seen;
    uint32_t accepted;
} TriPiMtpConfBin;

typedef struct {
    TriPiMtpConfBin bins[TRIPI_MTP_CONF_MAX_DEPTH][TRIPI_MTP_CONF_N_BINS];
    uint32_t        depth_seen[TRIPI_MTP_CONF_MAX_DEPTH];
    uint32_t        depth_accepted[TRIPI_MTP_CONF_MAX_DEPTH];
    double          margin_sum_acc[TRIPI_MTP_CONF_MAX_DEPTH];
    double          margin_sum_rej[TRIPI_MTP_CONF_MAX_DEPTH];
} TriPiMtpConfRegime;

typedef struct {
    TriPiMtpConfRegime regimes[TRIPI_MTP_VOCAB_REGIMES];
    uint64_t           gpu_head_skipped;
} TriPiMtpConfCalib;

static inline void tripi_mtp_conf_calib_init(TriPiMtpConfCalib *c) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
}

static inline int tripi_mtp_conf_vocab_regime(int mtp_r1, int vocab) {
    if (mtp_r1 > 0 && vocab > 0 && mtp_r1 < vocab) return TRIPI_MTP_VOCAB_REDUCED;
    return TRIPI_MTP_VOCAB_FULL;
}

static inline int tripi_mtp_conf_margin_bin(float margin) {
    if (!isfinite(margin) || margin < 0.0f) return -1;
    static const float edges[TRIPI_MTP_CONF_N_BINS - 1] = {
        0.5f, 1.0f, 2.0f, 3.0f, 4.5f, 6.0f, 8.0f
    };
    for (int b = 0; b < TRIPI_MTP_CONF_N_BINS - 1; b++) {
        if (margin < edges[b]) return b;
    }
    return TRIPI_MTP_CONF_N_BINS - 1;
}

static inline void tripi_mtp_conf_observe(
    TriPiMtpConfCalib *c,
    int vocab_regime,
    int depth,
    float margin,
    int accepted
) {
    if (!c) return;
    if (vocab_regime < 0 || vocab_regime >= TRIPI_MTP_VOCAB_REGIMES) return;
    if (depth < 0 || depth >= TRIPI_MTP_CONF_MAX_DEPTH) return;
    int bin = tripi_mtp_conf_margin_bin(margin);
    if (bin < 0) return;
    TriPiMtpConfRegime *r = &c->regimes[vocab_regime];
    r->bins[depth][bin].seen++;
    if (accepted) r->bins[depth][bin].accepted++;
    r->depth_seen[depth]++;
    if (accepted) {
        r->depth_accepted[depth]++;
        r->margin_sum_acc[depth] += (double)margin;
    } else {
        r->margin_sum_rej[depth] += (double)margin;
    }
}

/* Lookup calibrated survival probability for (vocab_regime, depth, margin).
 * Returns NAN when margin is invalid/unavailable or the bucket has fewer than
 * TRIPI_MTP_CONF_MIN_BIN_SAMPLES observations (forcing conservative full verify). */
static inline float tripi_mtp_conf_lookup_prob(
    const TriPiMtpConfCalib *c,
    int vocab_regime,
    int depth,
    float margin
) {
    if (!c) return NAN;
    if (vocab_regime < 0 || vocab_regime >= TRIPI_MTP_VOCAB_REGIMES) return NAN;
    if (depth < 0 || depth >= TRIPI_MTP_CONF_MAX_DEPTH) return NAN;
    int bin = tripi_mtp_conf_margin_bin(margin);
    if (bin < 0) return NAN;
    const TriPiMtpConfBin *b = &c->regimes[vocab_regime].bins[depth][bin];
    if (b->seen < (uint32_t)TRIPI_MTP_CONF_MIN_BIN_SAMPLES) return NAN;
    return (float)(b->accepted + 1u) / (float)(b->seen + 2u);
}

/* Choose keep_rows for Qwen4 MTP using calibrated margin->survival probabilities.
 * GPU head paths (gpu_head_used != 0) are always ineligible and return kd + 1. */
static inline int tripi_mtp_conf_choose_keep_rows(
    const TriPiMtpConfCalib *c,
    int vocab_regime,
    int gpu_head_used,
    const float *margins,
    int kd,
    float log_threshold
) {
    const int m = kd + 1;
    if (gpu_head_used || !c || !margins || kd < 2 || kd > TRIPI_MTP_CONF_MAX_DEPTH ||
        !isfinite(log_threshold)) {
        return m;
    }
    float draft_logp[TRIPI_MTP_CONF_MAX_DEPTH];
    for (int j = 0; j < kd; j++) {
        float pj = tripi_mtp_conf_lookup_prob(c, vocab_regime, j, margins[j]);
        if (!isfinite(pj) || pj <= 0.0f || pj > 1.0f) return m;
        draft_logp[j] = logf(pj);
    }
    return tripi_spec_moe_choose_keep_rows(draft_logp, kd, log_threshold);
}

static inline void tripi_mtp_conf_dump_prof(const TriPiMtpConfCalib *c, FILE *fp) {
    if (!c || !fp) return;
    static const char *rnames[TRIPI_MTP_VOCAB_REGIMES] = { "full", "reduced" };
    for (int rg = 0; rg < TRIPI_MTP_VOCAB_REGIMES; rg++) {
        const TriPiMtpConfRegime *r = &c->regimes[rg];
        int any = 0;
        for (int d = 0; d < TRIPI_MTP_CONF_MAX_DEPTH; d++) {
            if (r->depth_seen[d] > 0) { any = 1; break; }
        }
        if (!any) continue;
        fprintf(fp, "[mtp-conf-prof] vocab=%s gpu_head_skipped=%llu\n",
                rnames[rg], (unsigned long long)c->gpu_head_skipped);
        for (int d = 0; d < TRIPI_MTP_CONF_MAX_DEPTH; d++) {
            uint32_t seen = r->depth_seen[d];
            if (seen == 0) continue;
            uint32_t acc = r->depth_accepted[d];
            uint32_t rej = seen - acc;
            double acc_pct = 100.0 * (double)acc / (double)seen;
            double m_acc = acc ? (r->margin_sum_acc[d] / (double)acc) : 0.0;
            double m_rej = rej ? (r->margin_sum_rej[d] / (double)rej) : 0.0;
            fprintf(fp, "  depth=%d seen=%u acc=%u (%.1f%%) mean_margin_acc=%.2f mean_margin_rej=%.2f\n",
                    d, seen, acc, acc_pct, m_acc, m_rej);
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SPEC_MOE_MASK_H */
