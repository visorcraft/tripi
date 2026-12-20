#include "tripi_stream_policy.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    int16_t  expert_id;
    uint16_t count;
} OnlineTransSlot;

typedef struct {
    int32_t expert_id;
    int8_t  dist;
} PendingPred;

struct TriPiStreamPolicy {
    TriPiStreamPolicyConfig cfg;

    // Online decayed transition table: [(n_layers - 1) * n_experts * ONLINE_FANOUT]
    OnlineTransSlot *online_trans;
    uint32_t        *online_row_total;

    // Optional offline conditional transition table: [(trans_nl - 1) * trans_ne * trans_k]
    TriPiStreamTransitionEntry *off_trans;
    int32_t  off_nl;
    int32_t  off_ne;
    int32_t  off_k;
    uint16_t off_min_prob_q15;

    // Pending predictions per target layer: [n_layers * MAX_K]
    PendingPred *pending;
    int32_t     *pending_cnt;

    // Last observed decode layer & experts (for online l-1 -> l transition updates)
    int32_t last_layer;
    int32_t last_k;
    int32_t last_ids[TRIPI_STREAM_POLICY_MAX_K];

    // Telemetry & adaptive state
    uint64_t route_events_observed;
    uint64_t pred_total;
    uint64_t pred_hits;
    uint64_t actual_total;

    uint64_t admit_considered;
    uint64_t admit_accepted;
    uint64_t admit_rejected_total;
    uint64_t reject_high_hit;
    uint64_t reject_read_amp_budget;
    uint64_t reject_fg_wait_budget;
    uint64_t reject_low_precision;
    uint64_t reject_cost_benefit;
    uint64_t reject_qd_cap;
    uint64_t reprobes_issued;

    uint64_t demand_bytes_observed;
    uint64_t admitted_prefetch_bytes;
    uint64_t pending_unacked_bytes; /* admitted since last sync_stats; reconciled against actual store I/O */

    // Per-distance EWMA precision
    double   ewma_prec[TRIPI_STREAM_POLICY_MAX_LOOKAHEAD];
    uint64_t dist_samples[TRIPI_STREAM_POLICY_MAX_LOOKAHEAD];
    uint64_t gate_skip_counter;

    // Store-synced telemetry
    int      has_store_stats;
    uint64_t store_cache_hits;
    uint64_t store_cache_misses;
    uint64_t store_io_stall_ns;
    uint64_t store_fg_wait_ns;
    uint64_t store_residual_wait_ns;
    uint64_t store_pf_issued;
    uint64_t store_pf_ready_hits;
    uint64_t store_pf_inflight_hits;
    uint64_t store_pf_wasted;
    uint64_t store_quarantine_drops;
    uint64_t store_late_bytes;
    uint64_t store_wasted_bytes;
    uint64_t store_pf_req_bytes;
    uint64_t store_nvme_bytes;
    double   cache_hit_rate;
    double   io_stall_frac;
    int32_t  io_stall_measured;
    double   achieved_qd;
    double   avg_read_ns;
    double   avg_residual_wait_ns;
    int32_t  active_lookahead_depth;
};

static double clamp_d(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

void tripi_stream_policy_config_default(
    TriPiStreamPolicyConfig *cfg,
    int32_t model_kind,
    int32_t n_layers,
    int32_t n_experts,
    int32_t top_k,
    uint32_t expert_bytes
) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->model_kind               = model_kind;
    cfg->n_layers                 = n_layers > 0 ? n_layers : 1;
    cfg->n_experts                = n_experts > 0 ? n_experts : 1;
    cfg->top_k                    = (top_k > 0 && top_k <= TRIPI_STREAM_POLICY_MAX_K) ? top_k : 4;
    cfg->expert_bytes             = expert_bytes > 0 ? expert_bytes : (4u * 1024u * 1024u);
    cfg->store_queue_depth        = 32;

    cfg->enable_cost_gate         = 1;
    cfg->max_lookahead_layers     = (model_kind == TRIPI_STREAM_MODEL_GPTOSS) ? 3 : 1;
    cfg->max_candidates_per_layer = cfg->top_k;
    cfg->target_qd                = (model_kind == TRIPI_STREAM_MODEL_GPTOSS) ? 8 : 4;
    cfg->reprobe_interval         = 64;

    cfg->max_read_amp_ratio       = 0.25;
    cfg->max_fg_wait_frac         = 0.35;
    cfg->high_hit_suppress_rate   = 0.93;
    cfg->min_stall_frac_to_pf     = 0.15;
    cfg->min_precision_floor      = 0.30;
    cfg->nvme_bw_gbps             = 5.0;
    cfg->eviction_cost_weight     = 1.0;
    cfg->min_net_benefit_ns       = 0.0;
    // Allow 8 experts of initial demand credit so cold-start admission is not blocked at 0/0
    cfg->bootstrap_demand_bytes   = (uint64_t)cfg->expert_bytes * 8ULL;
}

void tripi_stream_policy_apply_env(TriPiStreamPolicyConfig *cfg) {
    if (!cfg) return;
    const char *env_gate = getenv("TRIPI_STREAM_COST_GATE");
    if (env_gate && env_gate[0]) {
        cfg->enable_cost_gate = (atoi(env_gate) != 0) ? 1 : 0;
    }
    const char *env_ra = getenv("TRIPI_STREAM_MAX_READ_AMP");
    if (env_ra && env_ra[0]) {
        double v = atof(env_ra);
        if (v >= 0.0 && v <= 4.0) cfg->max_read_amp_ratio = v;
    }
    const char *env_fg = getenv("TRIPI_STREAM_MAX_FG_WAIT");
    if (env_fg && env_fg[0]) {
        double v = atof(env_fg);
        if (v > 0.0 && v <= 1.0) cfg->max_fg_wait_frac = v;
    }
    const char *env_la = getenv("TRIPI_STREAM_LOOKAHEAD");
    if (cfg->model_kind == TRIPI_STREAM_MODEL_GPTOSS) {
        const char *env_go = getenv("TRIPI_GPTOSS_LOOKAHEAD");
        if (env_go && env_go[0]) env_la = env_go;
    }
    if (env_la && env_la[0]) {
        int d = atoi(env_la);
        if (d < 1) d = 1;
        if (d > TRIPI_STREAM_POLICY_MAX_LOOKAHEAD) d = TRIPI_STREAM_POLICY_MAX_LOOKAHEAD;
        cfg->max_lookahead_layers = d;
    }
}

TriPiStreamPolicy *tripi_stream_policy_create(const TriPiStreamPolicyConfig *cfg) {
    if (!cfg || cfg->n_layers <= 0 || cfg->n_experts <= 0) return NULL;
    TriPiStreamPolicy *pol = (TriPiStreamPolicy *)calloc(1, sizeof(TriPiStreamPolicy));
    if (!pol) return NULL;

    pol->cfg = *cfg;
    if (pol->cfg.max_lookahead_layers < 1) pol->cfg.max_lookahead_layers = 1;
    if (pol->cfg.max_lookahead_layers > TRIPI_STREAM_POLICY_MAX_LOOKAHEAD) {
        pol->cfg.max_lookahead_layers = TRIPI_STREAM_POLICY_MAX_LOOKAHEAD;
    }
    if (pol->cfg.max_candidates_per_layer <= 0 ||
        pol->cfg.max_candidates_per_layer > TRIPI_STREAM_POLICY_MAX_K) {
        pol->cfg.max_candidates_per_layer =
            (pol->cfg.top_k > 0 && pol->cfg.top_k <= TRIPI_STREAM_POLICY_MAX_K)
                ? pol->cfg.top_k
                : 4;
    }
    if (pol->cfg.nvme_bw_gbps <= 0.05) pol->cfg.nvme_bw_gbps = 5.0;
    if (pol->cfg.reprobe_interval == 0) pol->cfg.reprobe_interval = 64;
    if (pol->cfg.store_queue_depth <= 0) pol->cfg.store_queue_depth = 32;
    if (pol->cfg.target_qd <= 0) pol->cfg.target_qd = 4;
    if (pol->cfg.target_qd > pol->cfg.store_queue_depth) {
        pol->cfg.target_qd = pol->cfg.store_queue_depth;
    }

    size_t n_trans_rows = (pol->cfg.n_layers > 1)
        ? (size_t)(pol->cfg.n_layers - 1) * (size_t)pol->cfg.n_experts
        : 1u;
    pol->online_trans = (OnlineTransSlot *)calloc(
        n_trans_rows * TRIPI_STREAM_POLICY_ONLINE_FANOUT, sizeof(OnlineTransSlot)
    );
    pol->online_row_total = (uint32_t *)calloc(n_trans_rows, sizeof(uint32_t));
    pol->pending = (PendingPred *)calloc(
        (size_t)pol->cfg.n_layers * TRIPI_STREAM_POLICY_MAX_K, sizeof(PendingPred)
    );
    pol->pending_cnt = (int32_t *)calloc((size_t)pol->cfg.n_layers, sizeof(int32_t));

    if (!pol->online_trans || !pol->online_row_total || !pol->pending || !pol->pending_cnt) {
        tripi_stream_policy_destroy(pol);
        return NULL;
    }

    for (size_t i = 0; i < n_trans_rows * TRIPI_STREAM_POLICY_ONLINE_FANOUT; i++) {
        pol->online_trans[i].expert_id = -1;
    }

    pol->last_layer = -1;
    pol->cache_hit_rate = 0.70;
    pol->io_stall_frac = 0.50;
    pol->io_stall_measured = 0;
    pol->avg_read_ns = ((double)pol->cfg.expert_bytes / (pol->cfg.nvme_bw_gbps * 1e9)) * 1e9;
    pol->avg_residual_wait_ns = 0.0;
    pol->active_lookahead_depth = pol->cfg.max_lookahead_layers;
    for (int d = 0; d < TRIPI_STREAM_POLICY_MAX_LOOKAHEAD; d++) {
        pol->ewma_prec[d] = 0.65;
    }
    return pol;
}

void tripi_stream_policy_destroy(TriPiStreamPolicy *pol) {
    if (!pol) return;
    free(pol->online_trans);
    free(pol->online_row_total);
    free(pol->off_trans);
    free(pol->pending);
    free(pol->pending_cnt);
    free(pol);
}

void tripi_stream_policy_reset(TriPiStreamPolicy *pol) {
    if (!pol) return;
    memset(pol->pending_cnt, 0, (size_t)pol->cfg.n_layers * sizeof(int32_t));
    pol->last_layer = -1;
    pol->last_k = 0;
}

void tripi_stream_policy_reset_stats(TriPiStreamPolicy *pol) {
    if (!pol) return;
    pol->route_events_observed = 0;
    pol->pred_total = 0;
    pol->pred_hits = 0;
    pol->actual_total = 0;
    pol->admit_considered = 0;
    pol->admit_accepted = 0;
    pol->admit_rejected_total = 0;
    pol->reject_high_hit = 0;
    pol->reject_read_amp_budget = 0;
    pol->reject_fg_wait_budget = 0;
    pol->reject_low_precision = 0;
    pol->reject_cost_benefit = 0;
    pol->reject_qd_cap = 0;
    pol->reprobes_issued = 0;
    pol->demand_bytes_observed = 0;
    pol->admitted_prefetch_bytes = 0;
    pol->gate_skip_counter = 0;
    for (int d = 0; d < TRIPI_STREAM_POLICY_MAX_LOOKAHEAD; d++) {
        pol->ewma_prec[d] = 0.65;
        pol->dist_samples[d] = 0;
    }
    memset(pol->pending_cnt, 0, (size_t)pol->cfg.n_layers * sizeof(int32_t));
    pol->last_layer = -1;
    pol->last_k = 0;
    pol->io_stall_measured = 0;
    pol->io_stall_frac = 0.50;
}

int tripi_stream_policy_set_transition_table(
    TriPiStreamPolicy *pol,
    const TriPiStreamTransitionEntry *entries,
    int32_t n_layers,
    int32_t n_experts,
    int32_t top_k,
    uint16_t min_prob_q15
) {
    if (!pol) return -1;
    free(pol->off_trans);
    pol->off_trans = NULL;
    pol->off_nl = pol->off_ne = pol->off_k = 0;
    pol->off_min_prob_q15 = 0;
    if (!entries || n_layers <= 1 || n_experts <= 0 || top_k <= 0) return 0;

    size_t count = (size_t)(n_layers - 1) * (size_t)n_experts * (size_t)top_k;
    pol->off_trans = (TriPiStreamTransitionEntry *)malloc(
        count * sizeof(TriPiStreamTransitionEntry)
    );
    if (!pol->off_trans) return -1;
    memcpy(pol->off_trans, entries, count * sizeof(TriPiStreamTransitionEntry));
    pol->off_nl = n_layers;
    pol->off_ne = n_experts;
    pol->off_k = top_k;
    pol->off_min_prob_q15 = min_prob_q15;
    return 0;
}

void tripi_stream_policy_set_max_lookahead(TriPiStreamPolicy *pol, int32_t max_lookahead) {
    if (!pol) return;
    if (max_lookahead < 1) max_lookahead = 1;
    if (max_lookahead > TRIPI_STREAM_POLICY_MAX_LOOKAHEAD) {
        max_lookahead = TRIPI_STREAM_POLICY_MAX_LOOKAHEAD;
    }
    pol->cfg.max_lookahead_layers = max_lookahead;
    if (pol->active_lookahead_depth > max_lookahead) {
        pol->active_lookahead_depth = max_lookahead;
    }
}

static double current_demand_bytes(const TriPiStreamPolicy *pol) {
    uint64_t dem = pol->demand_bytes_observed;
    if (pol->has_store_stats && pol->store_cache_misses > 0) {
        uint64_t miss_b = pol->store_cache_misses * (uint64_t)pol->cfg.expert_bytes;
        if (miss_b > dem) dem = miss_b;
    }
    return (double)(dem + pol->cfg.bootstrap_demand_bytes);
}

static uint64_t current_issued_prefetch_bytes(const TriPiStreamPolicy *pol) {
    if (pol->has_store_stats) {
        uint64_t issued = (pol->store_pf_req_bytes > 0)
            ? pol->store_pf_req_bytes
            : (pol->store_pf_issued * (uint64_t)pol->cfg.expert_bytes);
        return issued + pol->pending_unacked_bytes;
    }
    return pol->admitted_prefetch_bytes;
}

static double current_read_amp_ratio(const TriPiStreamPolicy *pol, uint64_t extra_bytes) {
    double dem = current_demand_bytes(pol);
    if (dem <= 0.0) return 0.0;
    return (double)(current_issued_prefetch_bytes(pol) + extra_bytes) / dem;
}

static int fg_wait_over_budget(const TriPiStreamPolicy *pol) {
    if (!pol->has_store_stats || pol->store_io_stall_ns == 0) return 0;
    double res_frac = (double)pol->store_residual_wait_ns / (double)pol->store_io_stall_ns;
    // Also check foreground wait if prefetch is actively running and contending with demand
    double fg_frac = 0.0;
    if (pol->store_pf_issued > 0 && pol->store_fg_wait_ns > 0) {
        fg_frac = (double)pol->store_fg_wait_ns / (double)pol->store_io_stall_ns;
        // Foreground wait only signals prefetch contention when residual wait or late bytes exist
        if (pol->store_residual_wait_ns == 0 && pol->store_late_bytes == 0) {
            fg_frac = 0.0;
        }
    }
    return (res_frac > pol->cfg.max_fg_wait_frac || fg_frac > pol->cfg.max_fg_wait_frac) ? 1 : 0;
}

static int is_high_hit_regime(const TriPiStreamPolicy *pol) {
    if (!pol->has_store_stats) return 0;
    uint64_t tot = pol->store_cache_hits + pol->store_cache_misses;
    if (tot < 32) return 0;
    if (pol->cache_hit_rate >= pol->cfg.high_hit_suppress_rate) return 1;
    if (pol->io_stall_frac >= 0.0 && pol->io_stall_frac < pol->cfg.min_stall_frac_to_pf) return 1;
    return 0;
}

void tripi_stream_policy_sync_stats(
    TriPiStreamPolicy *pol,
    const TriPiStreamStats *st,
    double observed_io_stall_frac
) {
    if (!pol || !st) return;
    /* Only reconcile/clear pending_unacked_bytes on active post-I/O syncs (observed_io_stall_frac >= 0).
     * Read-only telemetry getters pass observed_io_stall_frac < 0 and must not alter admission budget. */
    if (observed_io_stall_frac >= 0.0) {
        pol->pending_unacked_bytes = 0;
    }
    pol->has_store_stats        = 1;
    pol->store_cache_hits       = st->cache_hits;
    pol->store_cache_misses     = st->cache_misses;
    pol->store_io_stall_ns      = st->io_stall_ns;
    pol->store_fg_wait_ns       = st->foreground_io_wait_ns;
    pol->store_residual_wait_ns = st->prefetch_residual_wait_ns;
    pol->store_pf_issued        = st->prefetch_issued;
    pol->store_pf_ready_hits    = st->prefetch_ready_hits;
    pol->store_pf_inflight_hits = st->prefetch_inflight_hits;
    pol->store_pf_wasted        = st->prefetch_wasted;
    pol->store_quarantine_drops = st->quarantine_drops;
    pol->store_late_bytes       = st->prefetch_late_bytes;
    pol->store_wasted_bytes     = st->prefetch_bytes_wasted;
    pol->store_pf_req_bytes     = st->prefetch_requested_bytes;
    pol->store_nvme_bytes       = st->nvme_bytes_read;

    uint64_t tot_acc = st->cache_hits + st->cache_misses;
    if (tot_acc > 0) {
        pol->cache_hit_rate = (double)st->cache_hits / (double)tot_acc;
    }
    if (observed_io_stall_frac >= 0.0) {
        pol->io_stall_frac = clamp_d(observed_io_stall_frac, 0.0, 1.0);
        pol->io_stall_measured = 1;
    } else if (!pol->io_stall_measured && tot_acc >= 32) {
        /* Fallback proxy only when no measured exposed stall fraction has been recorded.
         * Stats getters must not clobber a previously measured recent stall fraction. */
        double miss_rate = 1.0 - pol->cache_hit_rate;
        pol->io_stall_frac = clamp_d(miss_rate * 2.5, 0.0, 1.0);
    }

    pol->achieved_qd = (st->qd_samples > 0)
        ? ((double)st->qd_sum / (double)st->qd_samples)
        : 0.0;

    if (st->cache_misses > 0 && st->io_stall_ns > 0) {
        pol->avg_read_ns = (double)st->io_stall_ns / (double)st->cache_misses;
    } else {
        pol->avg_read_ns = ((double)pol->cfg.expert_bytes / (pol->cfg.nvme_bw_gbps * 1e9)) * 1e9;
    }

    uint64_t pf_tot_hits = st->prefetch_ready_hits + st->prefetch_inflight_hits;
    if (pf_tot_hits > 0 && st->prefetch_residual_wait_ns > 0) {
        pol->avg_residual_wait_ns = (double)st->prefetch_residual_wait_ns / (double)pf_tot_hits;
    } else {
        pol->avg_residual_wait_ns = 0.0;
    }

    // Adapt active lookahead depth from observed regime & budgets
    if (is_high_hit_regime(pol)) {
        pol->active_lookahead_depth = 0;
    } else if (fg_wait_over_budget(pol)) {
        int d = pol->active_lookahead_depth / 2;
        pol->active_lookahead_depth = (d >= 1) ? d : 1;
    } else if (pol->cfg.max_read_amp_ratio > 0.0 &&
               current_read_amp_ratio(pol, 0) >= 0.85 * pol->cfg.max_read_amp_ratio) {
        pol->active_lookahead_depth = 1;
    } else {
        pol->active_lookahead_depth = pol->cfg.max_lookahead_layers;
    }
}

static void update_online_edge(TriPiStreamPolicy *pol, int32_t prev_l, int32_t pe, int32_t ne) {
    if (prev_l < 0 || prev_l >= pol->cfg.n_layers - 1) return;
    if (pe < 0 || pe >= pol->cfg.n_experts || ne < 0 || ne >= pol->cfg.n_experts) return;

    size_t row_idx = (size_t)prev_l * (size_t)pol->cfg.n_experts + (size_t)pe;
    OnlineTransSlot *row = pol->online_trans + row_idx * TRIPI_STREAM_POLICY_ONLINE_FANOUT;

    // Periodic decay to stay responsive to phase/topic changes
    if (pol->online_row_total[row_idx] >= 4096u) {
        uint32_t new_tot = 0;
        for (int j = 0; j < TRIPI_STREAM_POLICY_ONLINE_FANOUT; j++) {
            if (row[j].expert_id >= 0) {
                row[j].count = (uint16_t)(row[j].count >> 1);
                if (row[j].count == 0) row[j].expert_id = -1;
                else new_tot += row[j].count;
            }
        }
        pol->online_row_total[row_idx] = new_tot;
    }

    int free_slot = -1;
    int min_slot = 0;
    uint16_t min_cnt = 0xFFFFu;
    for (int j = 0; j < TRIPI_STREAM_POLICY_ONLINE_FANOUT; j++) {
        if (row[j].expert_id == (int16_t)ne) {
            if (row[j].count < 0xFFFEu) row[j].count++;
            pol->online_row_total[row_idx]++;
            return;
        }
        if (row[j].expert_id < 0 && free_slot < 0) free_slot = j;
        if (row[j].count < min_cnt) {
            min_cnt = row[j].count;
            min_slot = j;
        }
    }

    int dst = (free_slot >= 0) ? free_slot : min_slot;
    if (free_slot < 0 && pol->online_row_total[row_idx] >= row[dst].count) {
        pol->online_row_total[row_idx] -= row[dst].count;
    }
    row[dst].expert_id = (int16_t)ne;
    row[dst].count = 1;
    pol->online_row_total[row_idx]++;
}

void tripi_stream_policy_observe_route(TriPiStreamPolicy *pol, const TriPiRouteEvent *ev) {
    if (!pol || !ev || !ev->expert_ids || ev->top_k <= 0) return;
    if (ev->layer < 0 || ev->layer >= pol->cfg.n_layers) return;

    const int32_t l = ev->layer;
    const int32_t k = (ev->top_k <= TRIPI_STREAM_POLICY_MAX_K) ? ev->top_k : TRIPI_STREAM_POLICY_MAX_K;
    pol->route_events_observed++;

    if (ev->is_decode) {
        // Track demand bytes (miss-weighted estimate if store stats haven't synced higher misses)
        double miss_est = clamp_d(1.0 - pol->cache_hit_rate, 0.05, 1.0);
        uint64_t est_b = (uint64_t)((double)k * (double)pol->cfg.expert_bytes * miss_est);
        pol->demand_bytes_observed += (est_b > 0 ? est_b : (uint64_t)pol->cfg.expert_bytes);

        // Score any pending predictions for this layer
        if (l > 0) {
            pol->actual_total += (uint64_t)k;
        }
        int32_t pc = pol->pending_cnt[l];
        if (pc > 0) {
            const PendingPred *plist = pol->pending + (size_t)l * TRIPI_STREAM_POLICY_MAX_K;
            for (int i = 0; i < pc; i++) {
                int32_t pe = plist[i].expert_id;
                int dist = (int)plist[i].dist;
                if (dist < 1 || dist > TRIPI_STREAM_POLICY_MAX_LOOKAHEAD) dist = 1;
                int hit = 0;
                for (int j = 0; j < k; j++) {
                    if (ev->expert_ids[j] == pe) { hit = 1; break; }
                }
                pol->pred_total++;
                if (hit) pol->pred_hits++;

                int di = dist - 1;
                pol->dist_samples[di]++;
                double alpha = (pol->dist_samples[di] <= 20)
                    ? (1.0 / (double)pol->dist_samples[di])
                    : 0.05;
                pol->ewma_prec[di] = (1.0 - alpha) * pol->ewma_prec[di] + alpha * (double)hit;
            }
            pol->pending_cnt[l] = 0;
        }

        // Update online transition table from previous layer l-1 -> l
        if (pol->last_layer == l - 1 && pol->last_k > 0) {
            for (int pi = 0; pi < pol->last_k; pi++) {
                for (int ci = 0; ci < k; ci++) {
                    update_online_edge(pol, l - 1, pol->last_ids[pi], ev->expert_ids[ci]);
                }
            }
        }
        pol->last_layer = l;
        pol->last_k = k;
        memcpy(pol->last_ids, ev->expert_ids, (size_t)k * sizeof(int32_t));
    } else {
        // Non-decode (prefill/verify): clear stale pending predictions & reset chain
        pol->pending_cnt[l] = 0;
        pol->last_layer = -1;
        pol->last_k = 0;
    }
}

static int record_pending(TriPiStreamPolicy *pol, int32_t target_layer, int32_t expert_id, int32_t dist) {
    if (target_layer < 0 || target_layer >= pol->cfg.n_layers) return 0;
    int32_t pc = pol->pending_cnt[target_layer];
    PendingPred *plist = pol->pending + (size_t)target_layer * TRIPI_STREAM_POLICY_MAX_K;
    for (int i = 0; i < pc; i++) {
        if (plist[i].expert_id == expert_id) return 0; // already pending for this layer
    }
    if (pc >= TRIPI_STREAM_POLICY_MAX_K) return 0;
    plist[pc].expert_id = expert_id;
    plist[pc].dist = (int8_t)((dist >= 1 && dist <= TRIPI_STREAM_POLICY_MAX_LOOKAHEAD) ? dist : 1);
    pol->pending_cnt[target_layer] = pc + 1;
    return 1;
}

int tripi_stream_policy_admit(
    TriPiStreamPolicy *pol,
    const TriPiPrefetchCandidate *cands,
    int n_cands,
    TriPiPrefetchCandidate *out_admitted,
    int max_out
) {
    if (!pol || !cands || n_cands <= 0 || !out_admitted || max_out <= 0) return 0;

    int admitted = 0;
    const uint64_t exp_b = (uint64_t)pol->cfg.expert_bytes;

    // Pass-through mode when cost gate is explicitly disabled (for A/B comparisons)
    if (!pol->cfg.enable_cost_gate) {
        for (int i = 0; i < n_cands && admitted < max_out; i++) {
            const TriPiPrefetchCandidate *c = &cands[i];
            if (c->target_layer < 0 || c->target_layer >= pol->cfg.n_layers) continue;
            if (c->expert_id < 0 || c->expert_id >= pol->cfg.n_experts) continue;
            pol->admit_considered++;
            if (!record_pending(pol, c->target_layer, c->expert_id, c->lookahead_dist)) continue;
            out_admitted[admitted++] = *c;
            pol->admit_accepted++;
            pol->admitted_prefetch_bytes += exp_b;
            pol->pending_unacked_bytes   += exp_b;
        }
        return admitted;
    }

    const int high_hit = is_high_hit_regime(pol);
    const int fg_over  = fg_wait_over_budget(pol);
    const double bw_read_ns = ((double)exp_b / (pol->cfg.nvme_bw_gbps * 1e9)) * 1e9;
    const double read_ns = (pol->avg_read_ns > 0.0) ? pol->avg_read_ns : bw_read_ns;
    const double res_wait_ns = clamp_d(pol->avg_residual_wait_ns, 0.0, read_ns);

    // Cache eviction pressure scales with quarantine drops and wasted prefetches
    double cache_pressure = 0.0;
    if (pol->has_store_stats && pol->store_pf_issued > 0) {
        double waste_frac = (double)(pol->store_pf_wasted + pol->store_quarantine_drops) /
                            (double)pol->store_pf_issued;
        cache_pressure = clamp_d(waste_frac + 0.5 * pol->cache_hit_rate, 0.0, 1.5);
    } else {
        cache_pressure = 0.25 * pol->cache_hit_rate;
    }

    // Per-call QD admission cap (leaves headroom for foreground demand reads)
    int qd_cap = pol->cfg.target_qd;
    if (pol->cfg.store_queue_depth > 4 && qd_cap > pol->cfg.store_queue_depth - 4) {
        qd_cap = pol->cfg.store_queue_depth - 4;
    }
    if (qd_cap < 1) qd_cap = 1;

    for (int i = 0; i < n_cands && admitted < max_out; i++) {
        const TriPiPrefetchCandidate *c = &cands[i];
        if (c->target_layer < 0 || c->target_layer >= pol->cfg.n_layers) continue;
        if (c->expert_id < 0 || c->expert_id >= pol->cfg.n_experts) continue;

        pol->admit_considered++;

        if (admitted >= qd_cap) {
            pol->admit_rejected_total++;
            pol->reject_qd_cap++;
            continue;
        }

        // 1. High-hit / low-stall regime guard (e.g. Qwen3.8 Flash 96.9% hit / 5.26% stall)
        if (high_hit) {
            pol->gate_skip_counter++;
            if ((pol->gate_skip_counter % pol->cfg.reprobe_interval) != 0) {
                pol->admit_rejected_total++;
                pol->reject_high_hit++;
                continue;
            }
            pol->reprobes_issued++;
        }

        // 2. Foreground-wait budget guard
        if (fg_over) {
            pol->admit_rejected_total++;
            pol->reject_fg_wait_budget++;
            continue;
        }

        // 3. Explicit read-amplification budget guard
        if (pol->cfg.max_read_amp_ratio >= 0.0) {
            double next_ra = current_read_amp_ratio(pol, exp_b);
            if (next_ra > pol->cfg.max_read_amp_ratio) {
                pol->admit_rejected_total++;
                pol->reject_read_amp_budget++;
                continue;
            }
        }

        // 4. Precision floor guard per lookahead distance (after warmup)
        int dist = c->lookahead_dist;
        if (dist < 1) dist = 1;
        if (dist > TRIPI_STREAM_POLICY_MAX_LOOKAHEAD) dist = TRIPI_STREAM_POLICY_MAX_LOOKAHEAD;
        int di = dist - 1;
        if (pol->dist_samples[di] >= 32 && pol->ewma_prec[di] < pol->cfg.min_precision_floor) {
            pol->gate_skip_counter++;
            if ((pol->gate_skip_counter % pol->cfg.reprobe_interval) != 0) {
                pol->admit_rejected_total++;
                pol->reject_low_precision++;
                continue;
            }
            pol->reprobes_issued++;
        }

        // 5. Cost-benefit equation:
        //    expected stall saved vs wasted bandwidth + cache eviction cost
        double p_cand = clamp_d((double)c->est_prob, 0.0, 1.0);
        double p_eff = p_cand;
        if (pol->dist_samples[di] >= 16) {
            // Shrink candidate estimate toward empirically measured precision at this distance
            p_eff = 0.5 * p_cand + 0.5 * pol->ewma_prec[di];
        }

        /* Conditional on non-residency (resident experts incur zero I/O in tripi_stream_prefetch):
         * expected exposed stall saved vs wasted bandwidth + cache eviction cost. */
        double stall_saved_ns = p_eff * fmax(0.0, read_ns - res_wait_ns);
        double wasted_bw_ns = (1.0 - p_eff) * bw_read_ns;
        double eviction_cost_ns = pol->cfg.eviction_cost_weight * (1.0 - p_eff) * cache_pressure * read_ns;
        double net_benefit_ns = stall_saved_ns - wasted_bw_ns - eviction_cost_ns;

        if (net_benefit_ns <= pol->cfg.min_net_benefit_ns) {
            pol->admit_rejected_total++;
            pol->reject_cost_benefit++;
            continue;
        }

        // Deduplicate against already-pending predictions for target_layer
        if (!record_pending(pol, c->target_layer, c->expert_id, dist)) {
            continue;
        }

        out_admitted[admitted++] = *c;
        pol->admit_accepted++;
        pol->admitted_prefetch_bytes += exp_b;
        pol->pending_unacked_bytes   += exp_b;
    }

    return admitted;
}

// Helper: predict next-layer experts from `src_layer`'s `src_ids` using offline or online transitions
static int predict_step_transitions(
    const TriPiStreamPolicy *pol,
    int32_t src_layer,
    const int32_t *src_ids,
    const float *src_probs,
    int32_t n_src,
    int32_t max_picks,
    int32_t *out_ids,
    float *out_probs
) {
    if (!pol || src_layer < 0 || src_layer >= pol->cfg.n_layers - 1 || !src_ids || n_src <= 0) {
        return 0;
    }
    const int32_t NE = pol->cfg.n_experts;
    if (NE <= 0 || NE > 512) return 0;

    float scores[512];
    memset(scores, 0, (size_t)NE * sizeof(float));

    const int use_offline = (pol->off_trans && src_layer < pol->off_nl - 1 && pol->off_ne <= NE);
    for (int i = 0; i < n_src; i++) {
        int32_t pe = src_ids[i];
        float p_parent = src_probs ? src_probs[i] : 1.0f;
        if (pe < 0 || pe >= NE || p_parent <= 0.0f) continue;

        if (use_offline && pe < pol->off_ne) {
            size_t off = ((size_t)src_layer * (size_t)pol->off_ne + (size_t)pe) * (size_t)pol->off_k;
            const TriPiStreamTransitionEntry *row = pol->off_trans + off;
            for (int j = 0; j < pol->off_k; j++) {
                uint16_t ne = row[j].expert_id;
                uint16_t pq = row[j].prob_q15;
                if (pq == 0 || pq < pol->off_min_prob_q15 || (int32_t)ne >= NE) continue;
                float p_edge = (float)pq / 32768.0f;
                // Union probability combination: 1 - (1 - a)(1 - b)
                float contrib = p_parent * p_edge;
                scores[ne] = 1.0f - (1.0f - scores[ne]) * (1.0f - contrib);
            }
        } else {
            size_t row_idx = (size_t)src_layer * (size_t)NE + (size_t)pe;
            uint32_t rtot = pol->online_row_total[row_idx];
            if (rtot == 0) continue;
            const OnlineTransSlot *row = pol->online_trans + row_idx * TRIPI_STREAM_POLICY_ONLINE_FANOUT;
            for (int j = 0; j < TRIPI_STREAM_POLICY_ONLINE_FANOUT; j++) {
                if (row[j].expert_id < 0 || row[j].expert_id >= NE || row[j].count == 0) continue;
                // Scale by top_k since each transition records top_k targets per parent
                float p_edge = ((float)row[j].count * (float)pol->cfg.top_k) / (float)rtot;
                if (p_edge > 0.95f) p_edge = 0.95f;
                float contrib = p_parent * p_edge;
                int32_t ne = (int32_t)row[j].expert_id;
                scores[ne] = 1.0f - (1.0f - scores[ne]) * (1.0f - contrib);
            }
        }
    }

    int np = 0;
    int cap = (max_picks > TRIPI_STREAM_POLICY_MAX_K) ? TRIPI_STREAM_POLICY_MAX_K : max_picks;
    for (int pick = 0; pick < cap; pick++) {
        int best_e = -1;
        float best_sc = 0.05f;
        for (int e = 0; e < NE; e++) {
            if (scores[e] > best_sc) {
                best_sc = scores[e];
                best_e = e;
            }
        }
        if (best_e < 0) break;
        out_ids[np] = best_e;
        out_probs[np] = best_sc;
        np++;
        scores[best_e] = 0.0f;
    }
    return np;
}

int tripi_stream_policy_plan_lookahead_filtered(
    TriPiStreamPolicy *pol,
    int32_t cur_layer,
    const int32_t *cur_ids,
    int32_t cur_k,
    const int32_t *early_l1_ids,
    const float *early_l1_probs,
    int32_t n_early_l1,
    TriPiStreamResidentFn is_resident_fn,
    const void *res_ctx,
    TriPiPrefetchCandidate *out_admitted,
    int max_out
) {
    if (!pol || !out_admitted || max_out <= 0 || cur_layer < 0 || cur_layer + 1 >= pol->cfg.n_layers) {
        return 0;
    }

    int depth = pol->active_lookahead_depth;
    if (!pol->cfg.enable_cost_gate) depth = pol->cfg.max_lookahead_layers;
    if (depth <= 0) {
        // Still allow periodic re-probe at d=1 through admit()
        depth = 1;
    }
    if (depth > pol->cfg.max_lookahead_layers) depth = pol->cfg.max_lookahead_layers;
    if (cur_layer + depth >= pol->cfg.n_layers) {
        depth = pol->cfg.n_layers - 1 - cur_layer;
    }
    if (depth <= 0) return 0;

    TriPiPrefetchCandidate proposed[TRIPI_STREAM_POLICY_MAX_LOOKAHEAD * TRIPI_STREAM_POLICY_MAX_K];
    int n_prop = 0;

    int32_t frontier_ids[TRIPI_STREAM_POLICY_MAX_K];
    float   frontier_probs[TRIPI_STREAM_POLICY_MAX_K];
    int32_t frontier_n = 0;

    const int32_t per_layer_cap = pol->cfg.max_candidates_per_layer;

    // Distance 1 (cur_layer + 1): start with early-router candidates if supplied, else transitions
    if (early_l1_ids && n_early_l1 > 0) {
        int lim = (n_early_l1 < per_layer_cap) ? n_early_l1 : per_layer_cap;
        for (int i = 0; i < lim; i++) {
            frontier_ids[frontier_n] = early_l1_ids[i];
            frontier_probs[frontier_n] = early_l1_probs ? early_l1_probs[i] : 0.78f;
            frontier_n++;
        }
    } else if (cur_ids && cur_k > 0) {
        frontier_n = predict_step_transitions(
            pol, cur_layer, cur_ids, NULL, cur_k, per_layer_cap, frontier_ids, frontier_probs
        );
    }

    for (int i = 0; i < frontier_n && n_prop < (int)(sizeof(proposed) / sizeof(proposed[0])); i++) {
        proposed[n_prop].target_layer = cur_layer + 1;
        proposed[n_prop].expert_id = frontier_ids[i];
        proposed[n_prop].lookahead_dist = 1;
        proposed[n_prop].est_prob = frontier_probs[i];
        n_prop++;
    }

    // Distance d = 2 .. depth: chain transitions from frontier_(d-1) -> cur_layer + d
    for (int d = 2; d <= depth && frontier_n > 0; d++) {
        int32_t next_ids[TRIPI_STREAM_POLICY_MAX_K];
        float   next_probs[TRIPI_STREAM_POLICY_MAX_K];
        int32_t next_n = predict_step_transitions(
            pol, cur_layer + d - 1, frontier_ids, frontier_probs, frontier_n,
            per_layer_cap, next_ids, next_probs
        );
        for (int i = 0; i < next_n && n_prop < (int)(sizeof(proposed) / sizeof(proposed[0])); i++) {
            proposed[n_prop].target_layer = cur_layer + d;
            proposed[n_prop].expert_id = next_ids[i];
            proposed[n_prop].lookahead_dist = d;
            proposed[n_prop].est_prob = next_probs[i];
            n_prop++;
        }
        frontier_n = next_n;
        if (next_n > 0) {
            memcpy(frontier_ids, next_ids, (size_t)next_n * sizeof(int32_t));
            memcpy(frontier_probs, next_probs, (size_t)next_n * sizeof(float));
        }
    }

    if (n_prop == 0) return 0;
    if (is_resident_fn) {
        int nf = 0;
        for (int i = 0; i < n_prop; i++) {
            if (is_resident_fn(res_ctx, proposed[i].target_layer, proposed[i].expert_id)) continue;
            proposed[nf++] = proposed[i];
        }
        n_prop = nf;
        if (n_prop == 0) return 0;
    }
    return tripi_stream_policy_admit(pol, proposed, n_prop, out_admitted, max_out);
}

int tripi_stream_policy_plan_lookahead(
    TriPiStreamPolicy *pol,
    int32_t cur_layer,
    const int32_t *cur_ids,
    int32_t cur_k,
    const int32_t *early_l1_ids,
    const float *early_l1_probs,
    int32_t n_early_l1,
    TriPiPrefetchCandidate *out_admitted,
    int max_out
) {
    return tripi_stream_policy_plan_lookahead_filtered(
        pol, cur_layer, cur_ids, cur_k, early_l1_ids, early_l1_probs, n_early_l1,
        NULL, NULL, out_admitted, max_out
    );
}

void tripi_stream_policy_get_stats(const TriPiStreamPolicy *pol, TriPiStreamPolicyStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!pol) return;

    out->route_events_observed   = pol->route_events_observed;
    out->pred_total              = pol->pred_total;
    out->pred_hits               = pol->pred_hits;
    out->actual_total            = pol->actual_total;
    out->prefetch_precision      = (pol->pred_total > 0)
        ? ((double)pol->pred_hits / (double)pol->pred_total) : 0.0;
    out->prefetch_recall         = (pol->actual_total > 0)
        ? ((double)pol->pred_hits / (double)pol->actual_total) : 0.0;

    out->admit_considered        = pol->admit_considered;
    out->admit_accepted          = pol->admit_accepted;
    out->admit_rejected_total    = pol->admit_rejected_total;
    out->reject_high_hit         = pol->reject_high_hit;
    out->reject_read_amp_budget  = pol->reject_read_amp_budget;
    out->reject_fg_wait_budget   = pol->reject_fg_wait_budget;
    out->reject_low_precision    = pol->reject_low_precision;
    out->reject_cost_benefit     = pol->reject_cost_benefit;
    out->reject_qd_cap           = pol->reject_qd_cap;
    out->reprobes_issued         = pol->reprobes_issued;

    uint64_t eff_pf_bytes = current_issued_prefetch_bytes(pol);
    uint64_t eff_dem_bytes = pol->demand_bytes_observed;
    if (pol->has_store_stats && pol->store_cache_misses > 0) {
        uint64_t miss_b = pol->store_cache_misses * (uint64_t)pol->cfg.expert_bytes;
        if (miss_b > eff_dem_bytes) eff_dem_bytes = miss_b;
    }
    out->demand_bytes_observed   = eff_dem_bytes;
    out->admitted_prefetch_bytes = eff_pf_bytes;
    out->read_amp_ratio          = (eff_dem_bytes > 0)
        ? ((double)eff_pf_bytes / (double)eff_dem_bytes) : 0.0;

    out->late_bytes              = pol->store_late_bytes;
    out->wasted_bytes            = pol->store_wasted_bytes;
    out->residual_wait_ns        = pol->store_residual_wait_ns;
    out->foreground_wait_ns      = pol->store_fg_wait_ns;
    out->cache_hit_rate          = pol->cache_hit_rate;
    out->io_stall_frac           = pol->io_stall_frac;
    out->achieved_qd             = pol->achieved_qd;
    out->active_lookahead_depth  = pol->active_lookahead_depth;
    for (int d = 0; d < TRIPI_STREAM_POLICY_MAX_LOOKAHEAD; d++) {
        out->ewma_precision[d] = pol->ewma_prec[d];
    }
}

void tripi_stream_policy_recommend_ple(
    const TriPiPlePolicyInput *in,
    TriPiPlePolicyDecision *out
) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!in || in->requested_cache_bytes == 0 || in->ple_row_bytes == 0) {
        out->reason = "disabled";
        return;
    }

    const double rss_mult = (in->rss_overhead_factor > 0.5) ? in->rss_overhead_factor : 2.0;
    const double min_gain_per_gib = (in->min_speedup_per_gib > 0.0) ? in->min_speedup_per_gib : 0.02;

    uint64_t capped_bytes = in->requested_cache_bytes;
    if (in->ple_table_bytes > 0 && capped_bytes > in->ple_table_bytes) {
        capped_bytes = in->ple_table_bytes;
    }
    // Never consume more than 5% of available RAM for a PLE row cache
    if (in->available_ram_bytes > 0) {
        uint64_t ram_cap = in->available_ram_bytes / 20ULL;
        if (capped_bytes > ram_cap) capped_bytes = ram_cap;
    }

    double est_rss_gib = ((double)capped_bytes * rss_mult) / (1024.0 * 1024.0 * 1024.0);
    if (est_rss_gib < 1e-6) est_rss_gib = 1e-6;

    // Estimate wall-time gain fraction from expected PLE I/O stall fraction and table coverage
    double coverage = 1.0;
    if (in->ple_table_bytes > 0) {
        double raw_cov = (double)capped_bytes / (double)in->ple_table_bytes;
        // Zipfian token/n-gram locality: coverage^(0.5) approximates hit rate for hot rows
        coverage = clamp_d(sqrt(clamp_d(raw_cov, 0.0, 1.0)), 0.0, 1.0);
    }
    double expected_gain = clamp_d(in->expected_ple_io_stall_frac * coverage, 0.0, 0.5);

    out->expected_gain_frac = expected_gain;
    out->estimated_rss_gib  = est_rss_gib;

    /* Minimum-row safety floor on effective power-of-2 bucket capacity (accounting for
     * PleCacheEntry metadata = 8B/row and pow2 rounding in tripi_stream_ple_init), even if forced. */
    uint64_t entry_sz = (uint64_t)in->ple_row_bytes + 8ULL;
    uint64_t eff_buckets = 0;
    if (capped_bytes >= entry_sz && entry_sz > 0) {
        uint64_t raw_nb = capped_bytes / entry_sz;
        uint64_t p2 = 1;
        while ((p2 << 1) <= raw_nb && p2 < (1ULL << 24)) p2 <<= 1;
        eff_buckets = p2;
    }
    if (eff_buckets < 64ULL) {
        out->admit_cache = 0;
        out->recommended_cache_bytes = 0;
        out->reason = "ram_constrained";
        return;
    }

    if (in->force_enable) {
        out->admit_cache = 1;
        out->recommended_cache_bytes = capped_bytes;
        out->admit_prewarm = (!in->is_resident_mode && expected_gain >= 0.01) ? 1 : 0;
        out->prewarm_rows = out->admit_prewarm
            ? (uint32_t)((capped_bytes / in->ple_row_bytes) / 4u)
            : 0u;
        out->reason = "forced";
        return;
    }

    // Resident mode with negligible PLE I/O (e.g. Qwen4-35B-RCO: +0.52 GiB RSS for 0.3% gain)
    double gain_per_gib = expected_gain / est_rss_gib;
    if (gain_per_gib < min_gain_per_gib) {
        out->admit_cache = 0;
        out->recommended_cache_bytes = 0;
        out->reason = in->is_resident_mode ? "resident_low_roi" : "low_roi";
        return;
    }

    out->admit_cache = 1;
    out->recommended_cache_bytes = capped_bytes;
    // Only prewarm when streaming and expected gain is substantial (>= 2%)
    if (!in->is_resident_mode && expected_gain >= 0.02) {
        out->admit_prewarm = 1;
        uint64_t max_rows = capped_bytes / (uint64_t)in->ple_row_bytes;
        uint64_t pw = max_rows / 4ULL;
        if (pw > 4096ULL) pw = 4096ULL;
        out->prewarm_rows = (uint32_t)pw;
    }
    out->reason = "admitted";
}
