/*
 * tripi_batch_backends.c - Per-backend continuous batching coordinators (B=2,4,8)
 *                          and capability/eligibility predicates (X4).
 */
#define _POSIX_C_SOURCE 200809L

#include "tripi_batch_backends.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Internal utilities ---- */

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static inline bool checked_mul_sz(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool checked_add_u32(uint32_t a, uint32_t b, uint32_t *out) {
    if (a > UINT32_MAX - b) return false;
    *out = a + b;
    return true;
}

static inline bool valid_proven_batch_cap(int32_t b) {
    return b == 1 || b == 2 || b == 4 || b == 8;
}

static void sha_feed_u32(TriPiSha256 *s, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu),
        (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu),
        (uint8_t)((v >> 24) & 0xFFu),
    };
    tripi_sha256_update(s, b, 4u);
}

static void sha_feed_str(TriPiSha256 *s, const char *str, size_t max_len) {
    size_t len = 0u;
    if (str) {
        while (len < max_len && str[len] != '\0') len++;
    }
    sha_feed_u32(s, (uint32_t)len);
    if (len > 0u) tripi_sha256_update(s, str, len);
}

/* ============================================================================
 * 1. Per-Backend Capability & Eligibility Predicates
 * ============================================================================ */

const char *tripi_batch_reject_reason_str(TriPiBatchRejectReason reason) {
    switch (reason) {
        case TRIPI_BATCH_ELIGIBLE:                    return "eligible";
        case TRIPI_BATCH_REJECT_INVALID_ARG:          return "invalid_arg";
        case TRIPI_BATCH_REJECT_UNSUPPORTED_BACKEND:  return "unsupported_backend";
        case TRIPI_BATCH_REJECT_BATCH_SIZE:           return "batch_size_exceeds_cap";
        case TRIPI_BATCH_REJECT_MKKV_ACTIVE:          return "mkkv_single_stream_only";
        case TRIPI_BATCH_REJECT_LITERAL_HINT:         return "literal_hint_single_stream_only";
        case TRIPI_BATCH_REJECT_MIXED_KV_LAYOUT:      return "mixed_kv_layout";
        case TRIPI_BATCH_REJECT_FIXED_GRAPH:          return "fixed_graph_unproven";
        case TRIPI_BATCH_REJECT_SPEC_UNVERIFIED:      return "speculative_verify_unproven";
        case TRIPI_BATCH_REJECT_UNSUPPORTED_GEOMETRY: return "unsupported_geometry";
        case TRIPI_BATCH_REJECT_HYBRID_STATE_ACTIVE:  return "hybrid_state_single_stream_only";
        default:                                      return "unknown_reason";
    }
}

const char *tripi_batch_backend_name(TriPiBatchBackendKind kind) {
    switch (kind) {
        case TRIPI_BATCH_BACKEND_NVME_MOE:   return "nvme_moe";
        case TRIPI_BATCH_BACKEND_LOOPRES:    return "loopres";
        case TRIPI_BATCH_BACKEND_FLUNG:      return "flung";
        case TRIPI_BATCH_BACKEND_MM_PREFILL: return "mm_prefill";
        default:                             return "unknown";
    }
}

static bool fail_elig(
    TriPiBatchRejectReason reason,
    TriPiBatchRejectReason *out_reason,
    char *err_buf,
    size_t err_cap,
    const char *msg
) {
    if (out_reason) *out_reason = reason;
    if (msg) set_err(err_buf, err_cap, "%s", msg);
    return false;
}

bool tripi_batch_backend_eligible(
    const TriPiBatchEligibilityQuery *q,
    TriPiBatchRejectReason *out_reason,
    char *err_buf,
    size_t err_cap
) {
    if (!q) {
        return fail_elig(TRIPI_BATCH_REJECT_INVALID_ARG, out_reason, err_buf, err_cap,
                         "NULL eligibility query");
    }

    switch (q->backend) {
        case TRIPI_BATCH_BACKEND_NVME_MOE:
        case TRIPI_BATCH_BACKEND_LOOPRES:
        case TRIPI_BATCH_BACKEND_FLUNG:
        case TRIPI_BATCH_BACKEND_MM_PREFILL:
            break;
        default:
            return fail_elig(TRIPI_BATCH_REJECT_UNSUPPORTED_BACKEND, out_reason, err_buf, err_cap,
                             "unsupported batch backend kind");
    }

    if (!valid_proven_batch_cap(q->backend_max_batch)) {
        return fail_elig(TRIPI_BATCH_REJECT_BATCH_SIZE, out_reason, err_buf, err_cap,
                         "backend_max_batch must be one of {1, 2, 4, 8}");
    }
    if (q->requested_batch < 1 || q->requested_batch > TRIPI_BATCH_MAX_B ||
        q->requested_batch > q->backend_max_batch ||
        q->max_slots < q->requested_batch ||
        q->max_slots > TRIPI_BATCH_MAX_SLOTS) {
        return fail_elig(TRIPI_BATCH_REJECT_BATCH_SIZE, out_reason, err_buf, err_cap,
                         "requested_batch exceeds proven backend cap or slot capacity");
    }

    /* Explicit X4 invariants: MKKV and literal-hint requests stay single-stream (B=1). */
    if (q->requested_batch > 1) {
        if (q->has_mkkv) {
            return fail_elig(TRIPI_BATCH_REJECT_MKKV_ACTIVE, out_reason, err_buf, err_cap,
                             "MKKV-injected requests are restricted to B=1 single-stream");
        }
        if (q->has_hybrid_state) {
            return fail_elig(TRIPI_BATCH_REJECT_HYBRID_STATE_ACTIVE, out_reason, err_buf, err_cap,
                             "hybrid-state requests are restricted to B=1 single-stream");
        }
        if (q->has_literal_hints) {
            return fail_elig(TRIPI_BATCH_REJECT_LITERAL_HINT, out_reason, err_buf, err_cap,
                             "literal-hint requests are restricted to B=1 single-stream");
        }
        if (q->has_mixed_kv_layout) {
            return fail_elig(TRIPI_BATCH_REJECT_MIXED_KV_LAYOUT, out_reason, err_buf, err_cap,
                             "incompatible KV layouts cannot co-batch");
        }
        if (q->is_fixed_graph && !q->fixed_graph_batch_proven) {
            return fail_elig(TRIPI_BATCH_REJECT_FIXED_GRAPH, out_reason, err_buf, err_cap,
                             "fixed-graph batching is not proven for this backend");
        }
        if (q->speculative_verify && !q->verify_batch_proven) {
            return fail_elig(TRIPI_BATCH_REJECT_SPEC_UNVERIFIED, out_reason, err_buf, err_cap,
                             "batched speculative verification is not proven for this backend");
        }
    }

    /* Validate per-backend geometry requirements. */
    switch (q->backend) {
        case TRIPI_BATCH_BACKEND_NVME_MOE:
            if (q->hidden_dim <= 0 || q->n_layers <= 0 || q->n_experts <= 0 ||
                q->top_k <= 0 || q->top_k > q->n_experts ||
                q->top_k > TRIPI_BATCH_MAX_EXPERTS_K) {
                return fail_elig(TRIPI_BATCH_REJECT_UNSUPPORTED_GEOMETRY, out_reason,
                                 err_buf, err_cap, "invalid NVMe-MoE geometry");
            }
            break;
        case TRIPI_BATCH_BACKEND_LOOPRES:
            if (q->hidden_dim <= 0 || q->n_layers <= 0 ||
                q->num_loops < 2 || q->num_loops > TRIPI_BATCH_MAX_LOOPS) {
                return fail_elig(TRIPI_BATCH_REJECT_UNSUPPORTED_GEOMETRY, out_reason,
                                 err_buf, err_cap, "invalid LoopRes geometry (requires num_loops >= 2)");
            }
            break;
        case TRIPI_BATCH_BACKEND_FLUNG:
            if (q->hidden_dim <= 0 || q->n_layers <= 0 ||
                q->block_size <= 0 || q->block_size > TRIPI_BATCH_FLUNG_MAX_BLOCK ||
                q->flow_steps < 2) {
                return fail_elig(TRIPI_BATCH_REJECT_UNSUPPORTED_GEOMETRY, out_reason,
                                 err_buf, err_cap, "invalid FLUNG geometry");
            }
            break;
        case TRIPI_BATCH_BACKEND_MM_PREFILL:
            if (q->proj_dim <= 0 || q->patch_step <= 0) {
                return fail_elig(TRIPI_BATCH_REJECT_UNSUPPORTED_GEOMETRY, out_reason,
                                 err_buf, err_cap, "invalid multimodal prefill geometry");
            }
            break;
    }

    if (out_reason) *out_reason = TRIPI_BATCH_ELIGIBLE;
    return true;
}

/* ============================================================================
 * 2. NVMe-Streamed MoE Continuous Batching Coordinator (TriPiMoeBatchCoord)
 * ============================================================================ */

typedef struct {
    bool     valid;
    int32_t  layer;
    int32_t  expert_id;
    uint32_t pin_count;
    uint64_t pin_slot_mask;
    uint64_t lru_clock;
} MoeCacheEntry;

typedef struct {
    bool     active;
    uint32_t seq_id;
    int32_t  routed_layer;
    int32_t  routed_k;
    int32_t  expert_ids[TRIPI_BATCH_MAX_EXPERTS_K];
    float    expert_wts[TRIPI_BATCH_MAX_EXPERTS_K];
    bool     pins_held;

    /* Strictly isolated per-slot buffers (never shared across sequences). */
    float   *in_act;
    float   *out_act;
    float   *partial_acts; /* [top_k * hidden_dim] */
} MoeBatchSlot;

struct TriPiMoeBatchCoord {
    pthread_mutex_t         mu;
    TriPiMoeBatchConfig     cfg;
    MoeBatchSlot           *slots;
    MoeCacheEntry          *cache;
    uint64_t                lru_tick;
    TriPiRoutingPrefetcher *prefetcher;

    uint64_t pin_hits;
    uint64_t pin_misses;
    uint64_t evictions;
    uint64_t evictions_blocked_by_pin;
    uint64_t pin_pressure_rejects;
    uint64_t total_reads_scheduled;
    uint64_t dedup_reads_saved;
    uint64_t layers_executed;
};

TriPiMoeBatchCoord *tripi_moe_batch_create(const TriPiMoeBatchConfig *cfg) {
    if (!cfg) return NULL;
    if (cfg->max_slots < 1 || cfg->max_slots > TRIPI_BATCH_MAX_SLOTS) return NULL;
    if (!valid_proven_batch_cap(cfg->max_batch) || cfg->max_batch > cfg->max_slots) return NULL;
    if (cfg->n_layers <= 0 || cfg->n_experts <= 0 || cfg->hidden_dim <= 0) return NULL;
    if (cfg->top_k <= 0 || cfg->top_k > cfg->n_experts ||
        cfg->top_k > TRIPI_BATCH_MAX_EXPERTS_K) {
        return NULL;
    }
    if (cfg->cache_capacity < cfg->top_k) return NULL;

    size_t partial_floats = 0u;
    if (!checked_mul_sz((size_t)cfg->top_k, (size_t)cfg->hidden_dim, &partial_floats)) {
        return NULL;
    }

    TriPiMoeBatchCoord *c = (TriPiMoeBatchCoord *)calloc(1u, sizeof(TriPiMoeBatchCoord));
    if (!c) return NULL;
    if (pthread_mutex_init(&c->mu, NULL) != 0) {
        free(c);
        return NULL;
    }

    c->cfg   = *cfg;
    c->slots = (MoeBatchSlot *)calloc((size_t)cfg->max_slots, sizeof(MoeBatchSlot));
    c->cache = (MoeCacheEntry *)calloc((size_t)cfg->cache_capacity, sizeof(MoeCacheEntry));
    if (!c->slots || !c->cache) {
        tripi_moe_batch_destroy(c);
        return NULL;
    }

    /* Allocate strictly distinct per-slot activation buffers up front. */
    for (int32_t i = 0; i < cfg->max_slots; i++) {
        c->slots[i].in_act       = (float *)calloc((size_t)cfg->hidden_dim, sizeof(float));
        c->slots[i].out_act      = (float *)calloc((size_t)cfg->hidden_dim, sizeof(float));
        c->slots[i].partial_acts = (float *)calloc(partial_floats, sizeof(float));
        c->slots[i].routed_layer = -1;
        if (!c->slots[i].in_act || !c->slots[i].out_act || !c->slots[i].partial_acts) {
            tripi_moe_batch_destroy(c);
            return NULL;
        }
    }
    return c;
}

void tripi_moe_batch_destroy(TriPiMoeBatchCoord *coord) {
    if (!coord) return;
    pthread_mutex_lock(&coord->mu);
    if (coord->slots) {
        for (int32_t i = 0; i < coord->cfg.max_slots; i++) {
            free(coord->slots[i].in_act);
            free(coord->slots[i].out_act);
            free(coord->slots[i].partial_acts);
        }
        free(coord->slots);
        coord->slots = NULL;
    }
    free(coord->cache);
    coord->cache = NULL;
    pthread_mutex_unlock(&coord->mu);
    pthread_mutex_destroy(&coord->mu);
    free(coord);
}

void tripi_moe_batch_attach_prefetcher(TriPiMoeBatchCoord *coord, TriPiRoutingPrefetcher *pf) {
    if (!coord) return;
    pthread_mutex_lock(&coord->mu);
    coord->prefetcher = pf;
    pthread_mutex_unlock(&coord->mu);
}

static int32_t moe_find_cache_locked(const TriPiMoeBatchCoord *c, int32_t layer, int32_t expert_id) {
    for (int32_t i = 0; i < c->cfg.cache_capacity; i++) {
        if (c->cache[i].valid &&
            c->cache[i].layer == layer &&
            c->cache[i].expert_id == expert_id) {
            return i;
        }
    }
    return -1;
}

static void moe_unpin_slot_locked(TriPiMoeBatchCoord *c, int32_t slot_id) {
    uint64_t bit = 1ULL << (uint32_t)slot_id;
    for (int32_t i = 0; i < c->cfg.cache_capacity; i++) {
        if (c->cache[i].valid && (c->cache[i].pin_slot_mask & bit) != 0u) {
            c->cache[i].pin_slot_mask &= ~bit;
            if (c->cache[i].pin_count > 0u) {
                c->cache[i].pin_count--;
            }
        }
    }
    c->slots[slot_id].pins_held = false;
}

static int moe_pin_single_expert_locked(
    TriPiMoeBatchCoord *c,
    int32_t slot_id,
    int32_t layer,
    int32_t expert_id
) {
    uint64_t bit = 1ULL << (uint32_t)slot_id;
    int32_t idx = moe_find_cache_locked(c, layer, expert_id);
    if (idx >= 0) {
        c->pin_hits++;
        c->cache[idx].lru_clock = ++c->lru_tick;
        if ((c->cache[idx].pin_slot_mask & bit) == 0u) {
            c->cache[idx].pin_slot_mask |= bit;
            c->cache[idx].pin_count++;
        }
        return TRIPI_BATCH_OK;
    }

    c->pin_misses++;

    /* Find an empty slot or the oldest UNPINNED LRU victim. */
    int32_t victim = -1;
    uint64_t oldest_lru = UINT64_MAX;
    bool saw_pinned = false;

    for (int32_t i = 0; i < c->cfg.cache_capacity; i++) {
        if (!c->cache[i].valid) {
            victim = i;
            break;
        }
        if (c->cache[i].pin_count > 0u) {
            saw_pinned = true;
            continue;
        }
        if (c->cache[i].lru_clock < oldest_lru) {
            oldest_lru = c->cache[i].lru_clock;
            victim = i;
        }
    }

    if (victim < 0) {
        if (saw_pinned) c->evictions_blocked_by_pin++;
        c->pin_pressure_rejects++;
        return TRIPI_BATCH_ERR_PIN_PRESSURE;
    }

    if (c->cache[victim].valid) {
        c->evictions++;
    }
    if (saw_pinned) {
        c->evictions_blocked_by_pin++;
    }

    c->cache[victim].valid         = true;
    c->cache[victim].layer         = layer;
    c->cache[victim].expert_id     = expert_id;
    c->cache[victim].pin_count     = 1u;
    c->cache[victim].pin_slot_mask = bit;
    c->cache[victim].lru_clock     = ++c->lru_tick;
    return TRIPI_BATCH_OK;
}

static int moe_pin_slot_locked(TriPiMoeBatchCoord *c, int32_t slot_id) {
    MoeBatchSlot *s = &c->slots[slot_id];
    if (!s->active || s->routed_layer < 0 || s->routed_k <= 0) {
        return TRIPI_BATCH_ERR_STATE;
    }
    if (s->pins_held) {
        moe_unpin_slot_locked(c, slot_id);
    }
    for (int32_t k = 0; k < s->routed_k; k++) {
        int rc = moe_pin_single_expert_locked(c, slot_id, s->routed_layer, s->expert_ids[k]);
        if (rc != TRIPI_BATCH_OK) {
            /* Atomic unwind: release any partial pins acquired for this slot. */
            moe_unpin_slot_locked(c, slot_id);
            return rc;
        }
    }
    s->pins_held = true;
    return TRIPI_BATCH_OK;
}

int tripi_moe_batch_alloc_slot(TriPiMoeBatchCoord *coord, uint32_t seq_id, int32_t *out_slot) {
    if (!coord || !out_slot) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    for (int32_t i = 0; i < coord->cfg.max_slots; i++) {
        if (!coord->slots[i].active) {
            MoeBatchSlot *s = &coord->slots[i];
            s->active       = true;
            s->seq_id       = seq_id;
            s->routed_layer = -1;
            s->routed_k     = 0;
            s->pins_held    = false;
            memset(s->in_act, 0, (size_t)coord->cfg.hidden_dim * sizeof(float));
            memset(s->out_act, 0, (size_t)coord->cfg.hidden_dim * sizeof(float));
            *out_slot = i;
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_OK;
        }
    }
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_ERR_CAPACITY;
}

int tripi_moe_batch_free_slot(TriPiMoeBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    moe_unpin_slot_locked(coord, slot_id);
    coord->slots[slot_id].active       = false;
    coord->slots[slot_id].routed_layer = -1;
    coord->slots[slot_id].routed_k     = 0;
    TriPiRoutingPrefetcher *pf = coord->prefetcher;
    pthread_mutex_unlock(&coord->mu);
    if (pf) {
        tripi_stream_routing_prefetch_reset_slot(pf, slot_id);
    }
    return TRIPI_BATCH_OK;
}

int tripi_moe_batch_slot_buffers(
    TriPiMoeBatchCoord *coord,
    int32_t slot_id,
    float **out_in_act,
    float **out_out_act,
    int32_t *out_hidden_dim
) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    if (out_in_act)     *out_in_act     = coord->slots[slot_id].in_act;
    if (out_out_act)    *out_out_act    = coord->slots[slot_id].out_act;
    if (out_hidden_dim) *out_hidden_dim = coord->cfg.hidden_dim;
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_moe_batch_set_route(
    TriPiMoeBatchCoord *coord,
    int32_t slot_id,
    int32_t layer,
    const int32_t *expert_ids,
    const float *expert_wts,
    int32_t top_k
) {
    if (!coord || !expert_ids || !expert_wts) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    if (layer < 0 || layer >= coord->cfg.n_layers ||
        top_k <= 0 || top_k > coord->cfg.top_k) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    for (int32_t i = 0; i < top_k; i++) {
        if (expert_ids[i] < 0 || expert_ids[i] >= coord->cfg.n_experts ||
            !isfinite(expert_wts[i])) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_INVALID;
        }
        for (int32_t j = 0; j < i; j++) {
            if (expert_ids[j] == expert_ids[i]) {
                pthread_mutex_unlock(&coord->mu);
                return TRIPI_BATCH_ERR_INVALID;
            }
        }
    }

    MoeBatchSlot *s = &coord->slots[slot_id];
    if (s->pins_held) {
        moe_unpin_slot_locked(coord, slot_id);
    }
    s->routed_layer = layer;
    s->routed_k     = top_k;
    memcpy(s->expert_ids, expert_ids, (size_t)top_k * sizeof(int32_t));
    memcpy(s->expert_wts, expert_wts, (size_t)top_k * sizeof(float));
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_moe_batch_pin_slot(TriPiMoeBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    int rc = moe_pin_slot_locked(coord, slot_id);
    pthread_mutex_unlock(&coord->mu);
    return rc;
}

int tripi_moe_batch_unpin_slot(TriPiMoeBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    moe_unpin_slot_locked(coord, slot_id);
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_moe_batch_expert_pin_count(
    TriPiMoeBatchCoord *coord,
    int32_t layer,
    int32_t expert_id,
    bool *out_resident
) {
    if (out_resident) *out_resident = false;
    if (!coord) return 0;
    pthread_mutex_lock(&coord->mu);
    int32_t idx = moe_find_cache_locked(coord, layer, expert_id);
    int pc = 0;
    if (idx >= 0) {
        if (out_resident) *out_resident = true;
        pc = (int)coord->cache[idx].pin_count;
    }
    pthread_mutex_unlock(&coord->mu);
    return pc;
}

static void sort_i32_asc(int32_t *arr, int32_t n) {
    for (int32_t i = 1; i < n; i++) {
        int32_t v = arr[i];
        int32_t j = i - 1;
        while (j >= 0 && arr[j] > v) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = v;
    }
}

static int moe_build_plan_locked(
    const TriPiMoeBatchCoord *c,
    int32_t layer,
    const int32_t *slot_ids,
    int32_t n_slots,
    TriPiMoeReadPlan *plan
) {
    memset(plan, 0, sizeof(*plan));
    if (layer < 0 || layer >= c->cfg.n_layers ||
        !slot_ids || n_slots <= 0 || n_slots > c->cfg.max_batch) {
        return TRIPI_BATCH_ERR_INVALID;
    }

    plan->layer   = layer;
    plan->n_slots = n_slots;

    for (int32_t si = 0; si < n_slots; si++) {
        int32_t sid = slot_ids[si];
        if (sid < 0 || sid >= c->cfg.max_slots || !c->slots[sid].active) {
            return TRIPI_BATCH_ERR_INVALID;
        }
        for (int32_t sj = 0; sj < si; sj++) {
            if (slot_ids[sj] == sid) return TRIPI_BATCH_ERR_INVALID;
        }
        const MoeBatchSlot *s = &c->slots[sid];
        if (s->routed_layer != layer || s->routed_k <= 0) {
            return TRIPI_BATCH_ERR_STATE;
        }
        for (int32_t k = 0; k < s->routed_k; k++) {
            int32_t e = s->expert_ids[k];
            plan->total_slot_refs++;
            bool seen = false;
            for (int32_t u = 0; u < plan->n_unique_experts; u++) {
                if (plan->unique_experts[u] == e) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                plan->unique_experts[plan->n_unique_experts++] = e;
            }
        }
    }

    sort_i32_asc(plan->unique_experts, plan->n_unique_experts);
    plan->dedup_reads_saved = plan->total_slot_refs - plan->n_unique_experts;

    for (int32_t u = 0; u < plan->n_unique_experts; u++) {
        int32_t e = plan->unique_experts[u];
        if (moe_find_cache_locked(c, layer, e) >= 0) {
            plan->n_cache_hits++;
        } else {
            plan->read_experts[plan->n_reads_to_issue++] = e;
        }
    }
    return TRIPI_BATCH_OK;
}

int tripi_moe_batch_schedule_reads(
    TriPiMoeBatchCoord *coord,
    int32_t layer,
    const int32_t *slot_ids,
    int32_t n_slots,
    TriPiMoeReadPlan *out_plan
) {
    if (!coord || !out_plan) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    int rc = moe_build_plan_locked(coord, layer, slot_ids, n_slots, out_plan);
    pthread_mutex_unlock(&coord->mu);
    return rc;
}

int tripi_moe_batch_execute_layer(
    TriPiMoeBatchCoord *coord,
    int32_t layer,
    const int32_t *slot_ids,
    int32_t n_slots,
    const int32_t *completion_order_opt,
    int32_t n_completion_order,
    TriPiMoeExpertKernelFn kernel_fn,
    void *user,
    TriPiMoeReadPlan *out_plan_opt
) {
    if (!coord || !kernel_fn) return TRIPI_BATCH_ERR_INVALID;

    pthread_mutex_lock(&coord->mu);

    TriPiMoeReadPlan plan;
    int rc = moe_build_plan_locked(coord, layer, slot_ids, n_slots, &plan);
    if (rc != TRIPI_BATCH_OK) {
        pthread_mutex_unlock(&coord->mu);
        return rc;
    }

    /* Atomically pin all needed experts across all slots in this batch. */
    int32_t pinned_slots = 0;
    for (int32_t si = 0; si < n_slots; si++) {
        rc = moe_pin_slot_locked(coord, slot_ids[si]);
        if (rc != TRIPI_BATCH_OK) {
            for (int32_t sj = 0; sj < pinned_slots; sj++) {
                moe_unpin_slot_locked(coord, slot_ids[sj]);
            }
            pthread_mutex_unlock(&coord->mu);
            return rc;
        }
        pinned_slots++;
    }

    coord->total_reads_scheduled += (uint64_t)plan.n_reads_to_issue;
    coord->dedup_reads_saved     += (uint64_t)plan.dedup_reads_saved;

    /* Determine expert completion order (arbitrary arrival order for parity verification). */
    int32_t exec_order[TRIPI_BATCH_MAX_B * TRIPI_BATCH_MAX_EXPERTS_K];
    int32_t n_exec = 0;
    if (completion_order_opt && n_completion_order > 0) {
        for (int32_t ci = 0; ci < n_completion_order; ci++) {
            int32_t e = completion_order_opt[ci];
            bool in_unique = false, already = false;
            for (int32_t u = 0; u < plan.n_unique_experts; u++) {
                if (plan.unique_experts[u] == e) { in_unique = true; break; }
            }
            if (!in_unique) continue;
            for (int32_t j = 0; j < n_exec; j++) {
                if (exec_order[j] == e) { already = true; break; }
            }
            if (!already) exec_order[n_exec++] = e;
        }
    }
    for (int32_t u = 0; u < plan.n_unique_experts; u++) {
        int32_t e = plan.unique_experts[u];
        bool already = false;
        for (int32_t j = 0; j < n_exec; j++) {
            if (exec_order[j] == e) { already = true; break; }
        }
        if (!already) exec_order[n_exec++] = e;
    }

    /* Execute each arriving expert into each requesting slot's ISOLATED partial_acts[k]. */
    const int32_t H = coord->cfg.hidden_dim;
    int kernel_rc = TRIPI_BATCH_OK;

    for (int32_t oi = 0; oi < n_exec && kernel_rc == TRIPI_BATCH_OK; oi++) {
        int32_t e = exec_order[oi];
        for (int32_t si = 0; si < n_slots; si++) {
            MoeBatchSlot *s = &coord->slots[slot_ids[si]];
            for (int32_t k = 0; k < s->routed_k; k++) {
                if (s->expert_ids[k] == e) {
                    float *dst_partial = s->partial_acts + (size_t)k * (size_t)H;
                    int krc = kernel_fn(layer, e, s->in_act, dst_partial, H, user);
                    if (krc != 0) {
                        kernel_rc = TRIPI_BATCH_ERR_FAULT;
                        break;
                    }
                }
            }
            if (kernel_rc != TRIPI_BATCH_OK) break;
        }
    }

    /* Deterministic reduction in canonical k = 0 .. routed_k - 1 order (bit-exact B=1 parity). */
    if (kernel_rc == TRIPI_BATCH_OK) {
        for (int32_t si = 0; si < n_slots; si++) {
            MoeBatchSlot *s = &coord->slots[slot_ids[si]];
            memset(s->out_act, 0, (size_t)H * sizeof(float));
            for (int32_t k = 0; k < s->routed_k; k++) {
                float w = s->expert_wts[k];
                const float *part = s->partial_acts + (size_t)k * (size_t)H;
                for (int32_t d = 0; d < H; d++) {
                    s->out_act[d] += w * part[d];
                }
            }
        }
        coord->layers_executed++;
    }

    /* Capture route info for optional prefetcher notification outside coord->mu. */
    TriPiRoutingPrefetcher *pf = coord->prefetcher;
    int32_t obs_ids[TRIPI_BATCH_MAX_B][TRIPI_BATCH_MAX_EXPERTS_K];
    int32_t obs_k[TRIPI_BATCH_MAX_B];
    if (pf && kernel_rc == TRIPI_BATCH_OK) {
        for (int32_t si = 0; si < n_slots; si++) {
            const MoeBatchSlot *s = &coord->slots[slot_ids[si]];
            obs_k[si] = s->routed_k;
            memcpy(obs_ids[si], s->expert_ids, (size_t)s->routed_k * sizeof(int32_t));
        }
    }

    /* Unpin all batch slots cleanly before releasing lock. */
    for (int32_t si = 0; si < n_slots; si++) {
        moe_unpin_slot_locked(coord, slot_ids[si]);
    }
    if (out_plan_opt) *out_plan_opt = plan;
    pthread_mutex_unlock(&coord->mu);

    if (pf && kernel_rc == TRIPI_BATCH_OK) {
        for (int32_t si = 0; si < n_slots; si++) {
            tripi_stream_routing_prefetch_observe(pf, slot_ids[si], layer, obs_ids[si], obs_k[si]);
        }
    }
    return kernel_rc;
}

void tripi_moe_batch_stats(TriPiMoeBatchCoord *coord, TriPiMoeBatchStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!coord) return;
    pthread_mutex_lock(&coord->mu);
    out->pin_hits                 = coord->pin_hits;
    out->pin_misses               = coord->pin_misses;
    out->evictions                = coord->evictions;
    out->evictions_blocked_by_pin = coord->evictions_blocked_by_pin;
    out->pin_pressure_rejects     = coord->pin_pressure_rejects;
    out->total_reads_scheduled    = coord->total_reads_scheduled;
    out->dedup_reads_saved        = coord->dedup_reads_saved;
    out->layers_executed          = coord->layers_executed;
    for (int32_t i = 0; i < coord->cfg.cache_capacity; i++) {
        if (coord->cache[i].valid) {
            out->cached_entries++;
            if (coord->cache[i].pin_count > 0u) out->pinned_entries++;
        }
    }
    pthread_mutex_unlock(&coord->mu);
}

/* ============================================================================
 * 3. LoopRes Continuous Batching Coordinator (TriPiLoopResBatchCoord)
 * ============================================================================ */

typedef struct {
    bool     active;
    bool     cancelled;
    uint32_t seq_id;
    int32_t  cur_pass;
    int32_t  cur_sb;
    uint32_t kv_pos;
    uint32_t committed_kv_pos;
    uint64_t tokens_committed;

    /* Owned live per-sequence state */
    float   *hidden;
    float   *residual_bank;   /* [bank_total * hidden_dim] */
    float   *kv_buf;          /* [max_kv_tokens * kv_state_floats] */
    float   *recurrent_state; /* [recurrent_state_floats] or NULL */

    /* Explicit user checkpoint snapshot */
    bool     has_snapshot;
    int32_t  snap_pass;
    int32_t  snap_sb;
    uint32_t snap_kv_pos;
    uint64_t snap_tokens_committed;
    float   *snap_hidden;
    float   *snap_residual_bank;
    float   *snap_recurrent_state;

    /* Internal per-token rollback staging for atomic mid-pass cancellation */
    uint32_t wave_kv_pos;
    float   *wave_hidden;
    float   *wave_residual_bank;
    float   *wave_recurrent_state;
} LoopResSlot;

struct TriPiLoopResBatchCoord {
    pthread_mutex_t         mu;
    TriPiLoopResBatchConfig cfg;
    size_t                  bank_slots_total;
    size_t                  bank_floats;
    size_t                  kv_buf_floats;
    LoopResSlot            *slots;
};

static void loopres_free_slot_buffers(LoopResSlot *s) {
    free(s->hidden);
    free(s->residual_bank);
    free(s->kv_buf);
    free(s->recurrent_state);
    free(s->snap_hidden);
    free(s->snap_residual_bank);
    free(s->snap_recurrent_state);
    free(s->wave_hidden);
    free(s->wave_residual_bank);
    free(s->wave_recurrent_state);
    memset(s, 0, sizeof(*s));
}

TriPiLoopResBatchCoord *tripi_loopres_batch_create(const TriPiLoopResBatchConfig *cfg) {
    if (!cfg) return NULL;
    if (cfg->max_slots < 1 || cfg->max_slots > TRIPI_BATCH_MAX_SLOTS) return NULL;
    if (!valid_proven_batch_cap(cfg->max_batch) || cfg->max_batch > cfg->max_slots) return NULL;
    if (cfg->num_loops < 2 || cfg->num_loops > TRIPI_BATCH_MAX_LOOPS) return NULL;
    if (cfg->num_superblocks < 1 || cfg->num_superblocks > TRIPI_BATCH_MAX_SUPERBLOCKS) return NULL;
    if (cfg->hidden_dim <= 0 || cfg->max_kv_tokens == 0u ||
        cfg->kv_state_floats <= 0 || cfg->recurrent_state_floats < 0) {
        return NULL;
    }

    size_t bank_slots = 1u + (size_t)cfg->num_loops * (size_t)cfg->num_superblocks;
    size_t bank_floats = 0u, kv_floats = 0u;
    if (!checked_mul_sz(bank_slots, (size_t)cfg->hidden_dim, &bank_floats) ||
        !checked_mul_sz((size_t)cfg->max_kv_tokens, (size_t)cfg->kv_state_floats, &kv_floats)) {
        return NULL;
    }

    TriPiLoopResBatchCoord *c =
        (TriPiLoopResBatchCoord *)calloc(1u, sizeof(TriPiLoopResBatchCoord));
    if (!c) return NULL;
    if (pthread_mutex_init(&c->mu, NULL) != 0) {
        free(c);
        return NULL;
    }

    c->cfg              = *cfg;
    c->bank_slots_total = bank_slots;
    c->bank_floats      = bank_floats;
    c->kv_buf_floats    = kv_floats;
    c->slots            = (LoopResSlot *)calloc((size_t)cfg->max_slots, sizeof(LoopResSlot));
    if (!c->slots) {
        tripi_loopres_batch_destroy(c);
        return NULL;
    }

    size_t H = (size_t)cfg->hidden_dim;
    size_t R = (size_t)cfg->recurrent_state_floats;
    for (int32_t i = 0; i < cfg->max_slots; i++) {
        LoopResSlot *s = &c->slots[i];
        s->hidden             = (float *)calloc(H, sizeof(float));
        s->residual_bank      = (float *)calloc(bank_floats, sizeof(float));
        s->kv_buf             = (float *)calloc(kv_floats, sizeof(float));
        s->snap_hidden        = (float *)calloc(H, sizeof(float));
        s->snap_residual_bank = (float *)calloc(bank_floats, sizeof(float));
        s->wave_hidden        = (float *)calloc(H, sizeof(float));
        s->wave_residual_bank = (float *)calloc(bank_floats, sizeof(float));
        if (R > 0u) {
            s->recurrent_state      = (float *)calloc(R, sizeof(float));
            s->snap_recurrent_state = (float *)calloc(R, sizeof(float));
            s->wave_recurrent_state = (float *)calloc(R, sizeof(float));
        }
        if (!s->hidden || !s->residual_bank || !s->kv_buf ||
            !s->snap_hidden || !s->snap_residual_bank ||
            !s->wave_hidden || !s->wave_residual_bank ||
            (R > 0u && (!s->recurrent_state || !s->snap_recurrent_state ||
                        !s->wave_recurrent_state))) {
            tripi_loopres_batch_destroy(c);
            return NULL;
        }
    }
    return c;
}

void tripi_loopres_batch_destroy(TriPiLoopResBatchCoord *coord) {
    if (!coord) return;
    pthread_mutex_lock(&coord->mu);
    if (coord->slots) {
        for (int32_t i = 0; i < coord->cfg.max_slots; i++) {
            loopres_free_slot_buffers(&coord->slots[i]);
        }
        free(coord->slots);
        coord->slots = NULL;
    }
    pthread_mutex_unlock(&coord->mu);
    pthread_mutex_destroy(&coord->mu);
    free(coord);
}

int tripi_loopres_batch_alloc_slot(
    TriPiLoopResBatchCoord *coord,
    uint32_t seq_id,
    const float *init_hidden,
    const float *init_recurrent_opt,
    int32_t *out_slot
) {
    if (!coord || !init_hidden || !out_slot) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    for (int32_t i = 0; i < coord->cfg.max_slots; i++) {
        if (!coord->slots[i].active) {
            LoopResSlot *s = &coord->slots[i];
            s->active           = true;
            s->cancelled        = false;
            s->seq_id           = seq_id;
            s->cur_pass         = 0;
            s->cur_sb           = 0;
            s->kv_pos           = 0u;
            s->committed_kv_pos = 0u;
            s->tokens_committed = 0u;
            s->has_snapshot     = false;

            memcpy(s->hidden, init_hidden, (size_t)coord->cfg.hidden_dim * sizeof(float));
            memset(s->residual_bank, 0, coord->bank_floats * sizeof(float));
            memset(s->kv_buf, 0, coord->kv_buf_floats * sizeof(float));
            if (coord->cfg.recurrent_state_floats > 0) {
                if (init_recurrent_opt) {
                    memcpy(s->recurrent_state, init_recurrent_opt,
                           (size_t)coord->cfg.recurrent_state_floats * sizeof(float));
                } else {
                    memset(s->recurrent_state, 0,
                           (size_t)coord->cfg.recurrent_state_floats * sizeof(float));
                }
            }
            *out_slot = i;
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_OK;
        }
    }
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_ERR_CAPACITY;
}

int tripi_loopres_batch_free_slot(TriPiLoopResBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    coord->slots[slot_id].active       = false;
    coord->slots[slot_id].cancelled    = false;
    coord->slots[slot_id].has_snapshot = false;
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_loopres_batch_snapshot(TriPiLoopResBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    LoopResSlot *s = &coord->slots[slot_id];
    s->snap_pass             = s->cur_pass;
    s->snap_sb               = s->cur_sb;
    s->snap_kv_pos           = s->kv_pos;
    s->snap_tokens_committed = s->tokens_committed;
    memcpy(s->snap_hidden, s->hidden, (size_t)coord->cfg.hidden_dim * sizeof(float));
    memcpy(s->snap_residual_bank, s->residual_bank, coord->bank_floats * sizeof(float));
    if (coord->cfg.recurrent_state_floats > 0) {
        memcpy(s->snap_recurrent_state, s->recurrent_state,
               (size_t)coord->cfg.recurrent_state_floats * sizeof(float));
    }
    s->has_snapshot = true;
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

static void loopres_restore_user_snap_locked(const TriPiLoopResBatchCoord *c, LoopResSlot *s) {
    if (!s->has_snapshot) return;
    if (s->kv_pos > s->snap_kv_pos) {
        size_t off = (size_t)s->snap_kv_pos * (size_t)c->cfg.kv_state_floats;
        size_t cnt = (size_t)(s->kv_pos - s->snap_kv_pos) * (size_t)c->cfg.kv_state_floats;
        memset(s->kv_buf + off, 0, cnt * sizeof(float));
    }
    s->cur_pass         = s->snap_pass;
    s->cur_sb           = s->snap_sb;
    s->kv_pos           = s->snap_kv_pos;
    s->committed_kv_pos = s->snap_kv_pos;
    s->tokens_committed = s->snap_tokens_committed;
    memcpy(s->hidden, s->snap_hidden, (size_t)c->cfg.hidden_dim * sizeof(float));
    memcpy(s->residual_bank, s->snap_residual_bank, c->bank_floats * sizeof(float));
    if (c->cfg.recurrent_state_floats > 0) {
        memcpy(s->recurrent_state, s->snap_recurrent_state,
               (size_t)c->cfg.recurrent_state_floats * sizeof(float));
    }
}

static void loopres_save_wave_backup_locked(const TriPiLoopResBatchCoord *c, LoopResSlot *s) {
    s->wave_kv_pos = s->kv_pos;
    memcpy(s->wave_hidden, s->hidden, (size_t)c->cfg.hidden_dim * sizeof(float));
    memcpy(s->wave_residual_bank, s->residual_bank, c->bank_floats * sizeof(float));
    if (c->cfg.recurrent_state_floats > 0) {
        memcpy(s->wave_recurrent_state, s->recurrent_state,
               (size_t)c->cfg.recurrent_state_floats * sizeof(float));
    }
}

static void loopres_restore_wave_backup_locked(const TriPiLoopResBatchCoord *c, LoopResSlot *s) {
    /* Zero uncommitted KV slot written during cancelled wave. */
    if (s->wave_kv_pos < c->cfg.max_kv_tokens) {
        memset(s->kv_buf + (size_t)s->wave_kv_pos * (size_t)c->cfg.kv_state_floats, 0,
               (size_t)c->cfg.kv_state_floats * sizeof(float));
    }
    s->cur_pass         = 0;
    s->cur_sb           = 0;
    s->kv_pos           = s->wave_kv_pos;
    s->committed_kv_pos = s->wave_kv_pos;
    memcpy(s->hidden, s->wave_hidden, (size_t)c->cfg.hidden_dim * sizeof(float));
    memcpy(s->residual_bank, s->wave_residual_bank, c->bank_floats * sizeof(float));
    if (c->cfg.recurrent_state_floats > 0) {
        memcpy(s->recurrent_state, s->wave_recurrent_state,
               (size_t)c->cfg.recurrent_state_floats * sizeof(float));
    }
}

int tripi_loopres_batch_rollback(TriPiLoopResBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    LoopResSlot *s = &coord->slots[slot_id];
    if (!s->has_snapshot) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_STATE;
    }
    loopres_restore_user_snap_locked(coord, s);
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_loopres_batch_cancel(TriPiLoopResBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    LoopResSlot *s = &coord->slots[slot_id];
    s->cancelled = true;
    if (s->has_snapshot) {
        loopres_restore_user_snap_locked(coord, s);
    }
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_loopres_batch_step_ragged(
    TriPiLoopResBatchCoord *coord,
    const int32_t *slot_ids,
    const int32_t *token_counts,
    int32_t n_slots,
    TriPiLoopResPassFn pass_fn,
    void *user
) {
    if (!coord || !slot_ids || !token_counts || !pass_fn ||
        n_slots <= 0 || n_slots > coord->cfg.max_batch) {
        return TRIPI_BATCH_ERR_INVALID;
    }

    pthread_mutex_lock(&coord->mu);

    int32_t max_toks = 0;
    for (int32_t i = 0; i < n_slots; i++) {
        int32_t sid = slot_ids[i];
        if (sid < 0 || sid >= coord->cfg.max_slots || !coord->slots[sid].active ||
            token_counts[i] < 0) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_INVALID;
        }
        for (int32_t j = 0; j < i; j++) {
            if (slot_ids[j] == sid) {
                pthread_mutex_unlock(&coord->mu);
                return TRIPI_BATCH_ERR_INVALID;
            }
        }
        uint32_t end_pos = 0u;
        if (!checked_add_u32(coord->slots[sid].kv_pos, (uint32_t)token_counts[i], &end_pos) ||
            end_pos > coord->cfg.max_kv_tokens) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_BOUNDS;
        }
        if (token_counts[i] > max_toks) max_toks = token_counts[i];
    }

    const int32_t H   = coord->cfg.hidden_dim;
    const int32_t R   = coord->cfg.num_loops;
    const int32_t NSB = coord->cfg.num_superblocks;
    const int32_t KVF = coord->cfg.kv_state_floats;
    const int32_t RCF = coord->cfg.recurrent_state_floats;

    /* Ragged wave-by-wave execution: all participating slots advance pass 0..R-1 together,
     * with strictly isolated per-slot state and atomic mid-pass cancel rollback. */
    for (int32_t tok_wave = 0; tok_wave < max_toks; tok_wave++) {
        bool participating[TRIPI_BATCH_MAX_B];
        for (int32_t i = 0; i < n_slots; i++) {
            LoopResSlot *s = &coord->slots[slot_ids[i]];
            participating[i] = (!s->cancelled && tok_wave < token_counts[i]);
            if (participating[i]) {
                loopres_save_wave_backup_locked(coord, s);
                /* Store prelude anchor in residual bank slot 0. */
                memcpy(s->residual_bank, s->hidden, (size_t)H * sizeof(float));
                memset(s->kv_buf + (size_t)s->kv_pos * (size_t)KVF, 0,
                       (size_t)KVF * sizeof(float));
            }
        }

        for (int32_t pass = 0; pass < R; pass++) {
            for (int32_t sb = 0; sb < NSB; sb++) {
                int32_t valid_bank = 1 + pass * NSB + sb;
                for (int32_t i = 0; i < n_slots; i++) {
                    if (!participating[i]) continue;
                    LoopResSlot *s = &coord->slots[slot_ids[i]];
                    if (s->cancelled) {
                        loopres_restore_wave_backup_locked(coord, s);
                        participating[i] = false;
                        continue;
                    }
                    s->cur_pass = pass;
                    s->cur_sb   = sb;
                    float *kv_row = s->kv_buf + (size_t)s->kv_pos * (size_t)KVF;
                    int rc = pass_fn(
                        s->seq_id, slot_ids[i], tok_wave, pass, sb,
                        s->hidden, s->residual_bank, valid_bank,
                        kv_row, s->recurrent_state, H, KVF, RCF, user
                    );
                    if (rc == TRIPI_BATCH_ERR_CANCELLED) {
                        s->cancelled = true;
                        loopres_restore_wave_backup_locked(coord, s);
                        participating[i] = false;
                        continue;
                    }
                    if (rc != TRIPI_BATCH_OK) {
                        /* Roll back all active participants in this wave on fatal fault. */
                        for (int32_t j = 0; j < n_slots; j++) {
                            if (participating[j]) {
                                loopres_restore_wave_backup_locked(coord, &coord->slots[slot_ids[j]]);
                            }
                        }
                        pthread_mutex_unlock(&coord->mu);
                        return rc;
                    }
                    /* Persist superblock residual into this slot's owned bank. */
                    float *bank_dst = s->residual_bank + (size_t)valid_bank * (size_t)H;
                    memcpy(bank_dst, s->hidden, (size_t)H * sizeof(float));
                }
            }
        }

        /* Commit KV & pass completion for all non-cancelled wave participants. */
        for (int32_t i = 0; i < n_slots; i++) {
            if (!participating[i]) continue;
            LoopResSlot *s = &coord->slots[slot_ids[i]];
            s->kv_pos++;
            s->committed_kv_pos = s->kv_pos;
            s->cur_pass = 0;
            s->cur_sb   = 0;
            s->tokens_committed++;
        }
    }

    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_loopres_batch_get_state(
    TriPiLoopResBatchCoord *coord,
    int32_t slot_id,
    TriPiLoopResSlotInfo *out_info,
    float *out_hidden_opt,
    float *out_residual_bank_opt,
    float *out_kv_buf_opt,
    float *out_recurrent_opt
) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    const LoopResSlot *s = &coord->slots[slot_id];
    if (out_info) {
        out_info->active           = s->active;
        out_info->cancelled        = s->cancelled;
        out_info->seq_id           = s->seq_id;
        out_info->cur_pass         = s->cur_pass;
        out_info->cur_sb           = s->cur_sb;
        out_info->kv_pos           = s->kv_pos;
        out_info->committed_kv_pos = s->committed_kv_pos;
        out_info->tokens_committed = s->tokens_committed;
        out_info->has_snapshot     = s->has_snapshot;
    }
    if (out_hidden_opt) {
        memcpy(out_hidden_opt, s->hidden, (size_t)coord->cfg.hidden_dim * sizeof(float));
    }
    if (out_residual_bank_opt) {
        memcpy(out_residual_bank_opt, s->residual_bank, coord->bank_floats * sizeof(float));
    }
    if (out_kv_buf_opt && s->kv_pos > 0u) {
        memcpy(out_kv_buf_opt, s->kv_buf,
               (size_t)s->kv_pos * (size_t)coord->cfg.kv_state_floats * sizeof(float));
    }
    if (out_recurrent_opt && coord->cfg.recurrent_state_floats > 0) {
        memcpy(out_recurrent_opt, s->recurrent_state,
               (size_t)coord->cfg.recurrent_state_floats * sizeof(float));
    }
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

/* ============================================================================
 * 4. FLUNG Continuous Batching Coordinator (TriPiFlungBatchCoord)
 * ============================================================================ */

uint64_t tripi_flung_batch_splitmix64(uint64_t *state) {
    if (!state) return 0u;
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float tripi_flung_batch_uniform_f32(uint64_t *state) {
    uint64_t r = tripi_flung_batch_splitmix64(state);
    return (float)(r >> 40) * (1.0f / 16777216.0f);
}

typedef struct {
    bool                 active;
    bool                 stopped;
    TriPiFlungStopReason stop_reason;
    uint32_t             seq_id;
    int32_t              flow_step;
    int32_t              total_steps;
    int32_t              block_size;
    int32_t              stable_stop;
    int32_t              stable_streak;
    int32_t              stop_id;
    int32_t              kv_type;
    uint64_t             rng_state;

    /* Owned isolated latent & token buffers */
    float               *x_t;         /* [block_size * hidden_dim] */
    float               *hint;        /* [block_size * hidden_dim] */
    int32_t             *prev_tokens; /* [block_size] */
    int32_t             *cur_tokens;  /* [block_size] */
} FlungSlot;

struct TriPiFlungBatchCoord {
    pthread_mutex_t       mu;
    TriPiFlungBatchConfig cfg;
    FlungSlot            *slots;
};

static void flung_free_slot_bufs(FlungSlot *s) {
    free(s->x_t);
    free(s->hint);
    free(s->prev_tokens);
    free(s->cur_tokens);
    memset(s, 0, sizeof(*s));
}

TriPiFlungBatchCoord *tripi_flung_batch_create(const TriPiFlungBatchConfig *cfg) {
    if (!cfg) return NULL;
    if (cfg->max_slots < 1 || cfg->max_slots > TRIPI_BATCH_MAX_SLOTS) return NULL;
    if (!valid_proven_batch_cap(cfg->max_batch) || cfg->max_batch > cfg->max_slots) return NULL;
    if (cfg->hidden_dim <= 0) return NULL;

    TriPiFlungBatchCoord *c = (TriPiFlungBatchCoord *)calloc(1u, sizeof(TriPiFlungBatchCoord));
    if (!c) return NULL;
    if (pthread_mutex_init(&c->mu, NULL) != 0) {
        free(c);
        return NULL;
    }
    c->cfg   = *cfg;
    c->slots = (FlungSlot *)calloc((size_t)cfg->max_slots, sizeof(FlungSlot));
    if (!c->slots) {
        pthread_mutex_destroy(&c->mu);
        free(c);
        return NULL;
    }
    return c;
}

void tripi_flung_batch_destroy(TriPiFlungBatchCoord *coord) {
    if (!coord) return;
    pthread_mutex_lock(&coord->mu);
    if (coord->slots) {
        for (int32_t i = 0; i < coord->cfg.max_slots; i++) {
            flung_free_slot_bufs(&coord->slots[i]);
        }
        free(coord->slots);
        coord->slots = NULL;
    }
    pthread_mutex_unlock(&coord->mu);
    pthread_mutex_destroy(&coord->mu);
    free(coord);
}

int tripi_flung_batch_alloc_slot(
    TriPiFlungBatchCoord *coord,
    const TriPiFlungSlotSpec *spec,
    const float *init_x_opt,
    const float *init_hint_opt,
    int32_t *out_slot
) {
    if (!coord || !spec || !out_slot) return TRIPI_BATCH_ERR_INVALID;
    if (spec->block_size <= 0 || spec->block_size > TRIPI_BATCH_FLUNG_MAX_BLOCK ||
        spec->total_steps < 2 || spec->stable_stop < 0) {
        return TRIPI_BATCH_ERR_INVALID;
    }
    size_t lat_floats = 0u;
    if (!checked_mul_sz((size_t)spec->block_size, (size_t)coord->cfg.hidden_dim, &lat_floats)) {
        return TRIPI_BATCH_ERR_INVALID;
    }

    pthread_mutex_lock(&coord->mu);
    int32_t free_idx = -1;
    for (int32_t i = 0; i < coord->cfg.max_slots; i++) {
        if (!coord->slots[i].active) {
            free_idx = i;
            break;
        }
    }
    if (free_idx < 0) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_CAPACITY;
    }

    float   *x_t   = (float *)calloc(lat_floats, sizeof(float));
    float   *hint  = (float *)calloc(lat_floats, sizeof(float));
    int32_t *ptoks = (int32_t *)calloc((size_t)spec->block_size, sizeof(int32_t));
    int32_t *ctoks = (int32_t *)calloc((size_t)spec->block_size, sizeof(int32_t));
    if (!x_t || !hint || !ptoks || !ctoks) {
        free(x_t);
        free(hint);
        free(ptoks);
        free(ctoks);
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_OOM;
    }

    if (init_x_opt)    memcpy(x_t, init_x_opt, lat_floats * sizeof(float));
    if (init_hint_opt) memcpy(hint, init_hint_opt, lat_floats * sizeof(float));

    FlungSlot *s = &coord->slots[free_idx];
    flung_free_slot_bufs(s);
    s->active        = true;
    s->stopped       = false;
    s->stop_reason   = TRIPI_FLUNG_STOP_NONE;
    s->seq_id        = spec->seq_id;
    s->flow_step     = 0;
    s->total_steps   = spec->total_steps;
    s->block_size    = spec->block_size;
    s->stable_stop   = spec->stable_stop;
    s->stable_streak = 0;
    s->stop_id       = spec->stop_id;
    s->kv_type       = spec->kv_type;
    s->rng_state     = spec->seed;
    s->x_t           = x_t;
    s->hint          = hint;
    s->prev_tokens   = ptoks;
    s->cur_tokens    = ctoks;

    *out_slot = free_idx;
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_flung_batch_free_slot(TriPiFlungBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    flung_free_slot_bufs(&coord->slots[slot_id]);
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_flung_batch_cancel_slot(TriPiFlungBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    coord->slots[slot_id].stopped     = true;
    coord->slots[slot_id].stop_reason = TRIPI_FLUNG_STOP_CANCELLED;
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

static bool flung_compatible_locked(const FlungSlot *a, const FlungSlot *b) {
    if (!a->active || !b->active || a->stopped || b->stopped) return false;
    return (a->flow_step == b->flow_step) &&
           (a->total_steps == b->total_steps) &&
           (a->block_size == b->block_size) &&
           (a->kv_type == b->kv_type);
}

bool tripi_flung_batch_slots_compatible(
    TriPiFlungBatchCoord *coord,
    int32_t slot_a,
    int32_t slot_b
) {
    if (!coord) return false;
    pthread_mutex_lock(&coord->mu);
    if (slot_a < 0 || slot_a >= coord->cfg.max_slots ||
        slot_b < 0 || slot_b >= coord->cfg.max_slots) {
        pthread_mutex_unlock(&coord->mu);
        return false;
    }
    bool ok = flung_compatible_locked(&coord->slots[slot_a], &coord->slots[slot_b]);
    pthread_mutex_unlock(&coord->mu);
    return ok;
}

int tripi_flung_batch_group_compatible(
    TriPiFlungBatchCoord *coord,
    TriPiFlungStepGroup *out_groups,
    int32_t max_groups
) {
    if (!coord || !out_groups || max_groups <= 0) return 0;
    pthread_mutex_lock(&coord->mu);

    bool assigned[TRIPI_BATCH_MAX_SLOTS];
    memset(assigned, 0, sizeof(assigned));
    int32_t ng = 0;

    for (int32_t i = 0; i < coord->cfg.max_slots && ng < max_groups; i++) {
        if (assigned[i] || !coord->slots[i].active || coord->slots[i].stopped) continue;
        TriPiFlungStepGroup *g = &out_groups[ng++];
        memset(g, 0, sizeof(*g));
        const FlungSlot *lead = &coord->slots[i];
        g->flow_step   = lead->flow_step;
        g->total_steps = lead->total_steps;
        g->block_size  = lead->block_size;
        g->kv_type     = lead->kv_type;
        g->slot_ids[g->n_slots++] = i;
        assigned[i] = true;

        for (int32_t j = i + 1; j < coord->cfg.max_slots && g->n_slots < coord->cfg.max_batch; j++) {
            if (assigned[j]) continue;
            if (flung_compatible_locked(lead, &coord->slots[j])) {
                g->slot_ids[g->n_slots++] = j;
                assigned[j] = true;
            }
        }
    }

    pthread_mutex_unlock(&coord->mu);
    return ng;
}

int tripi_flung_batch_step_group(
    TriPiFlungBatchCoord *coord,
    const TriPiFlungStepGroup *group,
    TriPiFlungStepFn step_fn,
    void *user
) {
    if (!coord || !group || !step_fn ||
        group->n_slots <= 0 || group->n_slots > coord->cfg.max_batch) {
        return TRIPI_BATCH_ERR_INVALID;
    }

    pthread_mutex_lock(&coord->mu);

    /* Validate all slots in group exist, are distinct, and match group + step geometry. */
    for (int32_t i = 0; i < group->n_slots; i++) {
        int32_t sid = group->slot_ids[i];
        if (sid < 0 || sid >= coord->cfg.max_slots ||
            !coord->slots[sid].active || coord->slots[sid].stopped) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_INCOMPATIBLE;
        }
        for (int32_t j = 0; j < i; j++) {
            if (group->slot_ids[j] == sid) {
                pthread_mutex_unlock(&coord->mu);
                return TRIPI_BATCH_ERR_INVALID;
            }
        }
        const FlungSlot *sl = &coord->slots[sid];
        if (sl->flow_step != group->flow_step ||
            sl->total_steps != group->total_steps ||
            sl->block_size != group->block_size ||
            sl->kv_type != group->kv_type) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_INCOMPATIBLE;
        }
        if (i > 0 && !flung_compatible_locked(&coord->slots[group->slot_ids[0]], sl)) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_INCOMPATIBLE;
        }
    }

    /* Execute each slot using strictly its own isolated x_t, hint, and rng_state. */
    for (int32_t i = 0; i < group->n_slots; i++) {
        int32_t sid = group->slot_ids[i];
        FlungSlot *s = &coord->slots[sid];
        int rc = step_fn(
            s->seq_id, sid, s->flow_step, s->total_steps, s->block_size,
            coord->cfg.hidden_dim, s->x_t, s->hint, &s->rng_state,
            s->cur_tokens, user
        );
        if (rc != TRIPI_BATCH_OK) {
            pthread_mutex_unlock(&coord->mu);
            return rc;
        }

        bool saw_eot = false;
        if (s->stop_id >= 0) {
            for (int32_t b = 0; b < s->block_size; b++) {
                if (s->cur_tokens[b] == s->stop_id) {
                    saw_eot = true;
                    break;
                }
            }
        }

        if (s->flow_step > 0 &&
            memcmp(s->cur_tokens, s->prev_tokens, (size_t)s->block_size * sizeof(int32_t)) == 0) {
            s->stable_streak++;
        } else {
            s->stable_streak = 0;
        }
        memcpy(s->prev_tokens, s->cur_tokens, (size_t)s->block_size * sizeof(int32_t));

        s->flow_step++;
        if (saw_eot) {
            s->stopped     = true;
            s->stop_reason = TRIPI_FLUNG_STOP_EOT;
        } else if (s->stable_stop > 0 && s->stable_streak >= s->stable_stop) {
            s->stopped     = true;
            s->stop_reason = TRIPI_FLUNG_STOP_STABLE;
        } else if (s->flow_step >= s->total_steps) {
            s->stopped     = true;
            s->stop_reason = TRIPI_FLUNG_STOP_MAX_STEPS;
        }
    }

    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_flung_batch_get_state(
    TriPiFlungBatchCoord *coord,
    int32_t slot_id,
    TriPiFlungSlotInfo *out_info,
    float *out_x_opt,
    int32_t *out_tokens_opt
) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    const FlungSlot *s = &coord->slots[slot_id];
    if (out_info) {
        out_info->active        = s->active;
        out_info->stopped       = s->stopped;
        out_info->stop_reason   = s->stop_reason;
        out_info->seq_id        = s->seq_id;
        out_info->flow_step     = s->flow_step;
        out_info->total_steps   = s->total_steps;
        out_info->block_size    = s->block_size;
        out_info->kv_type       = s->kv_type;
        out_info->stable_streak = s->stable_streak;
        out_info->rng_state     = s->rng_state;
    }
    if (out_x_opt) {
        memcpy(out_x_opt, s->x_t,
               (size_t)s->block_size * (size_t)coord->cfg.hidden_dim * sizeof(float));
    }
    if (out_tokens_opt) {
        memcpy(out_tokens_opt, s->cur_tokens, (size_t)s->block_size * sizeof(int32_t));
    }
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

/* ============================================================================
 * 5. Multimodal Prefill Batch Coordinator (TriPiMmPrefillBatchCoord)
 * ============================================================================ */

typedef struct {
    bool     valid;
    char     key[TRIPI_SHA256_HEX];
    uint32_t n_tokens;
    float   *embeds; /* [n_tokens * proj_dim] */
    uint64_t lru_clock;
} MmProjCacheEntry;

typedef struct {
    bool                    active;
    TriPiMmPrefillInputSpec spec;
    char                    span_keys[TRIPI_BATCH_MM_MAX_SPANS][TRIPI_SHA256_HEX];
    char                    composite_key[TRIPI_SHA256_HEX];
    float                  *out_embeds; /* [total_vis_tokens * proj_dim] */
    size_t                  out_floats;
} MmPrefillSlot;

struct TriPiMmPrefillBatchCoord {
    pthread_mutex_t      mu;
    TriPiMmPrefillConfig cfg;
    MmPrefillSlot       *slots;
    MmProjCacheEntry    *cache;
    uint64_t             lru_tick;

    /* Sticky vision-GPU quarantine latch (never clears implicitly). */
    bool                 vision_gpu_faulted;

    uint64_t             gpu_batches_attempted;
    uint64_t             gpu_batches_succeeded;
    uint64_t             gpu_faults_triggered;
    uint64_t             cpu_fallback_batches;
    uint64_t             cpu_fallback_spans;
    uint64_t             cache_hits;
    uint64_t             cache_misses;
};

static void mm_compute_span_key(
    const TriPiMmPrefillConfig *cfg,
    const char *tenant_id,
    const TriPiMmSpan *span,
    char out_hex[TRIPI_SHA256_HEX]
) {
    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    static const char tag[] = "tripi.mm.span.v1";
    tripi_sha256_update(&sha, tag, sizeof(tag) - 1u);
    sha_feed_str(&sha, tenant_id, 64u);
    sha_feed_u32(&sha, (uint32_t)cfg->arch);
    sha_feed_u32(&sha, (uint32_t)cfg->proj_dim);
    sha_feed_u32(&sha, (uint32_t)cfg->patch_step);
    sha_feed_u32(&sha, (uint32_t)span->img_w);
    sha_feed_u32(&sha, (uint32_t)span->img_h);
    sha_feed_u32(&sha, (uint32_t)span->n_frames);
    sha_feed_u32(&sha, span->n_tokens);
    sha_feed_str(&sha, span->media_digest, TRIPI_SHA256_HEX);
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, out_hex);
}

static void mm_compute_composite_key(
    const TriPiMmPrefillConfig *cfg,
    const TriPiMmPrefillInputSpec *spec,
    const char span_keys[TRIPI_BATCH_MM_MAX_SPANS][TRIPI_SHA256_HEX],
    char out_hex[TRIPI_SHA256_HEX]
) {
    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    static const char tag[] = "tripi.mm.input.v1";
    tripi_sha256_update(&sha, tag, sizeof(tag) - 1u);
    sha_feed_str(&sha, spec->tenant_id, sizeof(spec->tenant_id));
    sha_feed_u32(&sha, (uint32_t)cfg->arch);
    sha_feed_u32(&sha, (uint32_t)cfg->proj_dim);
    sha_feed_u32(&sha, (uint32_t)cfg->patch_step);
    sha_feed_u32(&sha, spec->has_media ? 1u : 0u);
    sha_feed_u32(&sha, (uint32_t)spec->n_spans);
    for (int32_t i = 0; i < spec->n_spans; i++) {
        sha_feed_u32(&sha, spec->spans[i].token_offset);
        sha_feed_u32(&sha, spec->spans[i].embed_offset);
        sha_feed_str(&sha, span_keys[i], TRIPI_SHA256_HEX);
    }
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, out_hex);
}

int tripi_mm_prefill_validate_input(
    const TriPiMmPrefillConfig *cfg,
    const TriPiMmPrefillInputSpec *spec,
    char *err_buf,
    size_t err_cap
) {
    if (!cfg || !spec) {
        set_err(err_buf, err_cap, "NULL config or multimodal input spec");
        return TRIPI_BATCH_ERR_INVALID;
    }
    if (cfg->proj_dim <= 0 || cfg->patch_step <= 0 || cfg->arch <= 0) {
        set_err(err_buf, err_cap, "invalid multimodal config geometry");
        return TRIPI_BATCH_ERR_INVALID;
    }
    if (spec->n_text_tokens == 0u) {
        set_err(err_buf, err_cap, "n_text_tokens must be > 0");
        return TRIPI_BATCH_ERR_INVALID;
    }
    if (!spec->has_media) {
        if (spec->n_spans != 0 || spec->total_vis_tokens != 0u) {
            set_err(err_buf, err_cap, "pure-text input must have n_spans=0 and total_vis_tokens=0");
            return TRIPI_BATCH_ERR_INVALID;
        }
        return TRIPI_BATCH_OK;
    }

    if (spec->n_spans <= 0 || spec->n_spans > TRIPI_BATCH_MM_MAX_SPANS) {
        set_err(err_buf, err_cap, "media input n_spans=%d outside [1, %d]",
                spec->n_spans, TRIPI_BATCH_MM_MAX_SPANS);
        return TRIPI_BATCH_ERR_INVALID;
    }

    uint32_t prev_tok_end = 0u;
    uint32_t sum_vis = 0u;
    for (int32_t i = 0; i < spec->n_spans; i++) {
        const TriPiMmSpan *sp = &spec->spans[i];
        if (sp->n_tokens == 0u) {
            set_err(err_buf, err_cap, "span %d has zero tokens", i);
            return TRIPI_BATCH_ERR_INVALID;
        }
        if (sp->img_w <= 0 || sp->img_h <= 0 || sp->n_frames <= 0) {
            set_err(err_buf, err_cap, "span %d has non-positive spatial/frame dims", i);
            return TRIPI_BATCH_ERR_INVALID;
        }
        if ((sp->img_w % cfg->patch_step) != 0 || (sp->img_h % cfg->patch_step) != 0) {
            set_err(err_buf, err_cap, "span %d dims (%dx%d) not aligned to patch_step=%d",
                    i, sp->img_w, sp->img_h, cfg->patch_step);
            return TRIPI_BATCH_ERR_INVALID;
        }
        if (sp->media_digest[0] == '\0') {
            set_err(err_buf, err_cap, "span %d missing media_digest", i);
            return TRIPI_BATCH_ERR_INVALID;
        }

        uint32_t tok_end = 0u, emb_end = 0u;
        if (!checked_add_u32(sp->token_offset, sp->n_tokens, &tok_end) ||
            tok_end > spec->n_text_tokens) {
            set_err(err_buf, err_cap, "span %d placeholder range exceeds n_text_tokens", i);
            return TRIPI_BATCH_ERR_BOUNDS;
        }
        if (i > 0 && sp->token_offset < prev_tok_end) {
            set_err(err_buf, err_cap, "span %d overlaps or is out of order with span %d", i, i - 1);
            return TRIPI_BATCH_ERR_INVALID;
        }
        prev_tok_end = tok_end;

        if (!checked_add_u32(sp->embed_offset, sp->n_tokens, &emb_end) ||
            emb_end > spec->total_vis_tokens) {
            set_err(err_buf, err_cap, "span %d embed_offset range exceeds total_vis_tokens", i);
            return TRIPI_BATCH_ERR_BOUNDS;
        }
        /* Ensure embedding slices across spans do not overlap. */
        for (int32_t j = 0; j < i; j++) {
            uint32_t a0 = spec->spans[j].embed_offset;
            uint32_t a1 = a0 + spec->spans[j].n_tokens;
            if (sp->embed_offset < a1 && a0 < emb_end) {
                set_err(err_buf, err_cap, "span %d embedding offset collides with span %d", i, j);
                return TRIPI_BATCH_ERR_INVALID;
            }
        }
        if (!checked_add_u32(sum_vis, sp->n_tokens, &sum_vis)) {
            return TRIPI_BATCH_ERR_BOUNDS;
        }
    }
    if (sum_vis > spec->total_vis_tokens) {
        set_err(err_buf, err_cap, "total span tokens exceed total_vis_tokens");
        return TRIPI_BATCH_ERR_BOUNDS;
    }

    size_t total_floats = 0u;
    if (!checked_mul_sz((size_t)spec->total_vis_tokens, (size_t)cfg->proj_dim, &total_floats)) {
        set_err(err_buf, err_cap, "embedding buffer size overflow");
        return TRIPI_BATCH_ERR_BOUNDS;
    }
    return TRIPI_BATCH_OK;
}

TriPiMmPrefillBatchCoord *tripi_mm_prefill_create(const TriPiMmPrefillConfig *cfg) {
    if (!cfg) return NULL;
    if (cfg->max_slots < 1 || cfg->max_slots > TRIPI_BATCH_MAX_SLOTS) return NULL;
    if (!valid_proven_batch_cap(cfg->max_batch) || cfg->max_batch > cfg->max_slots) return NULL;
    if (cfg->arch <= 0 || cfg->proj_dim <= 0 || cfg->patch_step <= 0) return NULL;

    int32_t cap = (cfg->cache_capacity > 0) ? cfg->cache_capacity : TRIPI_BATCH_MM_CACHE_DEFAULT;
    if (cap > 1024) cap = 1024;

    TriPiMmPrefillBatchCoord *c =
        (TriPiMmPrefillBatchCoord *)calloc(1u, sizeof(TriPiMmPrefillBatchCoord));
    if (!c) return NULL;
    if (pthread_mutex_init(&c->mu, NULL) != 0) {
        free(c);
        return NULL;
    }

    c->cfg                = *cfg;
    c->cfg.cache_capacity = cap;
    c->slots = (MmPrefillSlot *)calloc((size_t)cfg->max_slots, sizeof(MmPrefillSlot));
    c->cache = (MmProjCacheEntry *)calloc((size_t)cap, sizeof(MmProjCacheEntry));
    if (!c->slots || !c->cache) {
        tripi_mm_prefill_destroy(c);
        return NULL;
    }
    return c;
}

void tripi_mm_prefill_destroy(TriPiMmPrefillBatchCoord *coord) {
    if (!coord) return;
    pthread_mutex_lock(&coord->mu);
    if (coord->slots) {
        for (int32_t i = 0; i < coord->cfg.max_slots; i++) {
            free(coord->slots[i].out_embeds);
        }
        free(coord->slots);
        coord->slots = NULL;
    }
    if (coord->cache) {
        for (int32_t i = 0; i < coord->cfg.cache_capacity; i++) {
            free(coord->cache[i].embeds);
        }
        free(coord->cache);
        coord->cache = NULL;
    }
    pthread_mutex_unlock(&coord->mu);
    pthread_mutex_destroy(&coord->mu);
    free(coord);
}

void tripi_mm_prefill_set_vision_gpu_faulted(TriPiMmPrefillBatchCoord *coord, bool faulted) {
    if (!coord) return;
    pthread_mutex_lock(&coord->mu);
    coord->vision_gpu_faulted = faulted;
    pthread_mutex_unlock(&coord->mu);
}

bool tripi_mm_prefill_is_vision_gpu_faulted(TriPiMmPrefillBatchCoord *coord) {
    if (!coord) return true;
    pthread_mutex_lock(&coord->mu);
    bool f = coord->vision_gpu_faulted;
    pthread_mutex_unlock(&coord->mu);
    return f;
}

int tripi_mm_prefill_add_input(
    TriPiMmPrefillBatchCoord *coord,
    const TriPiMmPrefillInputSpec *spec,
    int32_t *out_slot,
    char *err_buf,
    size_t err_cap
) {
    if (!coord || !spec || !out_slot) return TRIPI_BATCH_ERR_INVALID;
    int vrc = tripi_mm_prefill_validate_input(&coord->cfg, spec, err_buf, err_cap);
    if (vrc != TRIPI_BATCH_OK) return vrc;

    pthread_mutex_lock(&coord->mu);
    int32_t free_idx = -1;
    for (int32_t i = 0; i < coord->cfg.max_slots; i++) {
        if (!coord->slots[i].active) {
            free_idx = i;
            break;
        }
    }
    if (free_idx < 0) {
        pthread_mutex_unlock(&coord->mu);
        set_err(err_buf, err_cap, "multimodal prefill slot pool full");
        return TRIPI_BATCH_ERR_CAPACITY;
    }

    float *embeds = NULL;
    size_t n_floats = 0u;
    if (spec->has_media && spec->total_vis_tokens > 0u) {
        n_floats = (size_t)spec->total_vis_tokens * (size_t)coord->cfg.proj_dim;
        embeds = (float *)calloc(n_floats, sizeof(float));
        if (!embeds) {
            pthread_mutex_unlock(&coord->mu);
            set_err(err_buf, err_cap, "OOM allocating visual embedding buffer");
            return TRIPI_BATCH_ERR_OOM;
        }
    }

    MmPrefillSlot *s = &coord->slots[free_idx];
    free(s->out_embeds);
    memset(s, 0, sizeof(*s));
    s->active     = true;
    s->spec       = *spec;
    s->out_embeds = embeds;
    s->out_floats = n_floats;

    for (int32_t i = 0; i < spec->n_spans; i++) {
        mm_compute_span_key(&coord->cfg, spec->tenant_id, &spec->spans[i], s->span_keys[i]);
    }
    mm_compute_composite_key(&coord->cfg, spec, s->span_keys, s->composite_key);

    *out_slot = free_idx;
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_mm_prefill_free_input(TriPiMmPrefillBatchCoord *coord, int32_t slot_id) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    free(coord->slots[slot_id].out_embeds);
    memset(&coord->slots[slot_id], 0, sizeof(MmPrefillSlot));
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

static bool mm_shapes_compatible_locked(const MmPrefillSlot *a, const MmPrefillSlot *b) {
    if (!a->active || !b->active) return false;
    if (a->spec.has_media != b->spec.has_media) return false;
    if (!a->spec.has_media) return true; /* Pure-text inputs batch together cleanly */
    if (a->spec.n_spans != b->spec.n_spans) return false;
    for (int32_t i = 0; i < a->spec.n_spans; i++) {
        const TriPiMmSpan *sa = &a->spec.spans[i];
        const TriPiMmSpan *sb = &b->spec.spans[i];
        if (sa->img_w != sb->img_w || sa->img_h != sb->img_h ||
            sa->n_frames != sb->n_frames || sa->n_tokens != sb->n_tokens) {
            return false;
        }
    }
    return true;
}

bool tripi_mm_prefill_shapes_compatible(
    TriPiMmPrefillBatchCoord *coord,
    int32_t slot_a,
    int32_t slot_b
) {
    if (!coord) return false;
    pthread_mutex_lock(&coord->mu);
    if (slot_a < 0 || slot_a >= coord->cfg.max_slots ||
        slot_b < 0 || slot_b >= coord->cfg.max_slots) {
        pthread_mutex_unlock(&coord->mu);
        return false;
    }
    bool ok = mm_shapes_compatible_locked(&coord->slots[slot_a], &coord->slots[slot_b]);
    pthread_mutex_unlock(&coord->mu);
    return ok;
}

int tripi_mm_prefill_group_inputs(
    TriPiMmPrefillBatchCoord *coord,
    TriPiMmPrefillGroup *out_groups,
    int32_t max_groups
) {
    if (!coord || !out_groups || max_groups <= 0) return 0;
    pthread_mutex_lock(&coord->mu);

    bool assigned[TRIPI_BATCH_MAX_SLOTS];
    memset(assigned, 0, sizeof(assigned));
    int32_t ng = 0;

    for (int32_t i = 0; i < coord->cfg.max_slots && ng < max_groups; i++) {
        if (assigned[i] || !coord->slots[i].active) continue;
        TriPiMmPrefillGroup *g = &out_groups[ng++];
        memset(g, 0, sizeof(*g));
        const MmPrefillSlot *lead = &coord->slots[i];
        g->is_media_group    = lead->spec.has_media;
        g->n_spans_per_input = lead->spec.n_spans;
        g->slot_ids[g->n_slots++] = i;
        assigned[i] = true;

        for (int32_t j = i + 1; j < coord->cfg.max_slots && g->n_slots < coord->cfg.max_batch; j++) {
            if (assigned[j]) continue;
            if (mm_shapes_compatible_locked(lead, &coord->slots[j])) {
                g->slot_ids[g->n_slots++] = j;
                assigned[j] = true;
            }
        }
    }

    pthread_mutex_unlock(&coord->mu);
    return ng;
}

static MmProjCacheEntry *mm_cache_lookup_locked(
    TriPiMmPrefillBatchCoord *c,
    const char key[TRIPI_SHA256_HEX],
    uint32_t n_tokens
) {
    for (int32_t i = 0; i < c->cfg.cache_capacity; i++) {
        if (c->cache[i].valid &&
            c->cache[i].n_tokens == n_tokens &&
            memcmp(c->cache[i].key, key, TRIPI_SHA256_HEX) == 0) {
            c->cache[i].lru_clock = ++c->lru_tick;
            return &c->cache[i];
        }
    }
    return NULL;
}

static void mm_cache_insert_locked(
    TriPiMmPrefillBatchCoord *c,
    const char key[TRIPI_SHA256_HEX],
    uint32_t n_tokens,
    const float *embeds
) {
    size_t n_floats = (size_t)n_tokens * (size_t)c->cfg.proj_dim;
    MmProjCacheEntry *existing = mm_cache_lookup_locked(c, key, n_tokens);
    if (existing) {
        memcpy(existing->embeds, embeds, n_floats * sizeof(float));
        return;
    }

    int32_t victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int32_t i = 0; i < c->cfg.cache_capacity; i++) {
        if (!c->cache[i].valid) {
            victim = i;
            break;
        }
        if (c->cache[i].lru_clock < oldest) {
            oldest = c->cache[i].lru_clock;
            victim = i;
        }
    }

    float *copy = (float *)malloc(n_floats * sizeof(float));
    if (!copy) return; /* Cache insert OOM is non-fatal */
    memcpy(copy, embeds, n_floats * sizeof(float));

    free(c->cache[victim].embeds);
    c->cache[victim].valid     = true;
    memcpy(c->cache[victim].key, key, TRIPI_SHA256_HEX);
    c->cache[victim].n_tokens  = n_tokens;
    c->cache[victim].embeds    = copy;
    c->cache[victim].lru_clock = ++c->lru_tick;
}

int tripi_mm_prefill_execute_group(
    TriPiMmPrefillBatchCoord *coord,
    const TriPiMmPrefillGroup *group,
    TriPiMmProjectFn gpu_proj_fn,
    TriPiMmProjectFn cpu_proj_fn,
    void *user,
    TriPiMmExecReport *out_report
) {
    if (!coord || !group || !cpu_proj_fn ||
        group->n_slots <= 0 || group->n_slots > coord->cfg.max_batch) {
        return TRIPI_BATCH_ERR_INVALID;
    }
    TriPiMmExecReport rep;
    memset(&rep, 0, sizeof(rep));

    pthread_mutex_lock(&coord->mu);

    /* Verify group slots are live, unique, and shape-compatible. */
    for (int32_t i = 0; i < group->n_slots; i++) {
        int32_t sid = group->slot_ids[i];
        if (sid < 0 || sid >= coord->cfg.max_slots || !coord->slots[sid].active) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_INVALID;
        }
        for (int32_t j = 0; j < i; j++) {
            if (group->slot_ids[j] == sid) {
                pthread_mutex_unlock(&coord->mu);
                return TRIPI_BATCH_ERR_INVALID;
            }
        }
        if (i == 0 && coord->slots[sid].spec.has_media != group->is_media_group) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_INCOMPATIBLE;
        }
        if (i > 0 && !mm_shapes_compatible_locked(&coord->slots[group->slot_ids[0]],
                                                  &coord->slots[sid])) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_INCOMPATIBLE;
        }
    }

    /* Pure-text group: zero vision projection needed. */
    if (!coord->slots[group->slot_ids[0]].spec.has_media) {
        rep.vision_gpu_faulted_after = coord->vision_gpu_faulted;
        if (out_report) *out_report = rep;
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_OK;
    }

    const int32_t D = coord->cfg.proj_dim;

    /* Track which (slot, span) pairs missed the projection cache. */
    bool need_proj[TRIPI_BATCH_MAX_B][TRIPI_BATCH_MM_MAX_SPANS];
    memset(need_proj, 0, sizeof(need_proj));
    int32_t n_misses = 0;

    for (int32_t i = 0; i < group->n_slots; i++) {
        MmPrefillSlot *s = &coord->slots[group->slot_ids[i]];
        for (int32_t sp = 0; sp < s->spec.n_spans; sp++) {
            const TriPiMmSpan *span = &s->spec.spans[sp];
            MmProjCacheEntry *hit = mm_cache_lookup_locked(coord, s->span_keys[sp], span->n_tokens);
            if (hit) {
                float *dst = s->out_embeds + (size_t)span->embed_offset * (size_t)D;
                memcpy(dst, hit->embeds, (size_t)span->n_tokens * (size_t)D * sizeof(float));
                coord->cache_hits++;
                rep.spans_from_cache++;
            } else {
                coord->cache_misses++;
                need_proj[i][sp] = true;
                n_misses++;
            }
        }
    }

    if (n_misses == 0) {
        rep.vision_gpu_faulted_after = coord->vision_gpu_faulted;
        if (out_report) *out_report = rep;
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_OK;
    }

    bool do_cpu_fallback = (coord->vision_gpu_faulted || gpu_proj_fn == NULL);

    /* Attempt GPU projection ONLY when vision GPU is NOT quarantined. */
    if (!do_cpu_fallback) {
        coord->gpu_batches_attempted++;
        int gpu_rc = 0;
        for (int32_t i = 0; i < group->n_slots && gpu_rc == 0; i++) {
            int32_t sid = group->slot_ids[i];
            MmPrefillSlot *s = &coord->slots[sid];
            for (int32_t sp = 0; sp < s->spec.n_spans; sp++) {
                if (!need_proj[i][sp]) continue;
                const TriPiMmSpan *span = &s->spec.spans[sp];
                float *dst = s->out_embeds + (size_t)span->embed_offset * (size_t)D;
                gpu_rc = gpu_proj_fn(s->spec.input_id, sid, sp, span, D, dst, user);
                if (gpu_rc != 0) break;
                rep.spans_projected_gpu++;
            }
        }

        if (gpu_rc == 0) {
            /* Entire GPU batch succeeded cleanly -> populate projection cache. */
            for (int32_t i = 0; i < group->n_slots; i++) {
                MmPrefillSlot *s = &coord->slots[group->slot_ids[i]];
                for (int32_t sp = 0; sp < s->spec.n_spans; sp++) {
                    if (!need_proj[i][sp]) continue;
                    const TriPiMmSpan *span = &s->spec.spans[sp];
                    const float *src = s->out_embeds + (size_t)span->embed_offset * (size_t)D;
                    mm_cache_insert_locked(coord, s->span_keys[sp], span->n_tokens, src);
                }
            }
            coord->gpu_batches_succeeded++;
            rep.used_gpu = true;
            rep.vision_gpu_faulted_after = coord->vision_gpu_faulted;
            if (out_report) *out_report = rep;
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_OK;
        }

        /* GPU FAULT / TIMEOUT:
         * Latch sticky vision_gpu_faulted = true, wipe ALL partial GPU outputs
         * (never caching partial/uncertain GPU writes), and fall back to full CPU! */
        coord->vision_gpu_faulted = true;
        coord->gpu_faults_triggered++;
        rep.gpu_faulted_this_call = true;
        rep.spans_projected_gpu   = 0;
        for (int32_t i = 0; i < group->n_slots; i++) {
            MmPrefillSlot *s = &coord->slots[group->slot_ids[i]];
            for (int32_t sp = 0; sp < s->spec.n_spans; sp++) {
                if (!need_proj[i][sp]) continue;
                const TriPiMmSpan *span = &s->spec.spans[sp];
                float *dst = s->out_embeds + (size_t)span->embed_offset * (size_t)D;
                memset(dst, 0, (size_t)span->n_tokens * (size_t)D * sizeof(float));
            }
        }
        do_cpu_fallback = true;
    }

    /* Full CPU projection fallback for ALL uncached spans of ALL affected inputs. */
    coord->cpu_fallback_batches++;
    rep.used_cpu_fallback = true;
    for (int32_t i = 0; i < group->n_slots; i++) {
        int32_t sid = group->slot_ids[i];
        MmPrefillSlot *s = &coord->slots[sid];
        for (int32_t sp = 0; sp < s->spec.n_spans; sp++) {
            if (!need_proj[i][sp]) continue;
            const TriPiMmSpan *span = &s->spec.spans[sp];
            float *dst = s->out_embeds + (size_t)span->embed_offset * (size_t)D;
            int crc = cpu_proj_fn(s->spec.input_id, sid, sp, span, D, dst, user);
            if (crc != 0) {
                memset(dst, 0, (size_t)span->n_tokens * (size_t)D * sizeof(float));
                rep.vision_gpu_faulted_after = coord->vision_gpu_faulted;
                if (out_report) *out_report = rep;
                pthread_mutex_unlock(&coord->mu);
                return TRIPI_BATCH_ERR_FAULT;
            }
            mm_cache_insert_locked(coord, s->span_keys[sp], span->n_tokens, dst);
            coord->cpu_fallback_spans++;
            rep.spans_projected_cpu++;
        }
    }

    rep.vision_gpu_faulted_after = coord->vision_gpu_faulted;
    if (out_report) *out_report = rep;
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

int tripi_mm_prefill_get_output(
    TriPiMmPrefillBatchCoord *coord,
    int32_t slot_id,
    float *out_embeds_opt,
    size_t max_floats,
    uint32_t *out_total_vis_tokens_opt,
    char out_cache_key_opt[TRIPI_SHA256_HEX]
) {
    if (!coord) return TRIPI_BATCH_ERR_INVALID;
    pthread_mutex_lock(&coord->mu);
    if (slot_id < 0 || slot_id >= coord->cfg.max_slots || !coord->slots[slot_id].active) {
        pthread_mutex_unlock(&coord->mu);
        return TRIPI_BATCH_ERR_INVALID;
    }
    const MmPrefillSlot *s = &coord->slots[slot_id];
    if (out_total_vis_tokens_opt) *out_total_vis_tokens_opt = s->spec.total_vis_tokens;
    if (out_cache_key_opt) {
        memcpy(out_cache_key_opt, s->composite_key, TRIPI_SHA256_HEX);
    }
    if (out_embeds_opt && s->out_floats > 0u) {
        if (max_floats < s->out_floats) {
            pthread_mutex_unlock(&coord->mu);
            return TRIPI_BATCH_ERR_BOUNDS;
        }
        memcpy(out_embeds_opt, s->out_embeds, s->out_floats * sizeof(float));
    }
    pthread_mutex_unlock(&coord->mu);
    return TRIPI_BATCH_OK;
}

void tripi_mm_prefill_stats(TriPiMmPrefillBatchCoord *coord, TriPiMmPrefillStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!coord) return;
    pthread_mutex_lock(&coord->mu);
    out->vision_gpu_faulted    = coord->vision_gpu_faulted;
    out->gpu_batches_attempted = coord->gpu_batches_attempted;
    out->gpu_batches_succeeded = coord->gpu_batches_succeeded;
    out->gpu_faults_triggered  = coord->gpu_faults_triggered;
    out->cpu_fallback_batches  = coord->cpu_fallback_batches;
    out->cpu_fallback_spans    = coord->cpu_fallback_spans;
    out->cache_hits            = coord->cache_hits;
    out->cache_misses          = coord->cache_misses;
    pthread_mutex_unlock(&coord->mu);
}
