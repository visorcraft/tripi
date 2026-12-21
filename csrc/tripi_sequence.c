// TriPi v4 Explicit Sequence & Immutable Snapshot Ownership (KV + ShortConv + GDN + RNG).
#define _GNU_SOURCE
#include "tripi_v4_internal.h"
#define TRIPI_KV_DEFINE_IMPL
#include "tripi_kv.inc"

#include <stdlib.h>
#include <string.h>

static size_t v4_seq_layer_conv_bytes(const TriPiModel *m, uint32_t l) {
    uint32_t ak = m->layers[l].attention;
    if (ak == TRIPI_ATTN_SHORTCONV) {
        return (size_t)2u * m->spec.hidden * sizeof(float);
    }
    if (ak == TRIPI_ATTN_GDN && m->spec.gdn_nv > 0) {
        uint32_t gdn_c = 2u * m->spec.gdn_nk * m->spec.gdn_dk + m->spec.gdn_nv * m->spec.gdn_dv;
        uint32_t keep = (m->spec.gdn_dconv > 1u) ? (m->spec.gdn_dconv - 1u) : 1u;
        return (size_t)keep * gdn_c * sizeof(float);
    }
    return 0;
}

static size_t v4_seq_layer_gdn_bytes(const TriPiModel *m, uint32_t l) {
    if (m->layers[l].attention == TRIPI_ATTN_GDN && m->spec.gdn_nv > 0) {
        return (size_t)m->spec.gdn_nv * m->spec.gdn_dk * m->spec.gdn_dv * sizeof(float);
    }
    return 0;
}

static int v4_layer_has_kv(uint32_t ak) {
    return (ak == TRIPI_ATTN_GQA || ak == TRIPI_ATTN_SWA || ak == TRIPI_ATTN_GATED_GQA || ak == TRIPI_ATTN_QSA);
}

int tripi_sequence_create_ex(
    TriPiModel *model, uint32_t capacity,
    TriPiKvFormat k_fmt, TriPiKvFormat v_fmt,
    TriPiSequence **out
) {
    if (!model || !out || capacity == 0) return TRIPI_EINVAL;
    *out = NULL;

    TriPiRuntime *rt = model->rt;
    TriPiSequence *seq = (TriPiSequence *)calloc(1, sizeof(TriPiSequence));
    if (!seq) return TRIPI_ENOMEM;
    seq->rt = rt;
    seq->model = model;
    seq->capacity = capacity;
    seq->k_fmt = k_fmt;
    seq->v_fmt = v_fmt;
    seq->rng_state = 0x9E3779B97F4A7C15ULL;

    const uint32_t nl = model->spec.n_layers;
    seq->kv = (TriPiKvCache *)calloc(nl, sizeof(TriPiKvCache));
    seq->conv_state = (float **)calloc(nl, sizeof(float *));
    seq->gdn_state  = (float **)calloc(nl, sizeof(float *));
    if (!seq->kv || !seq->conv_state || !seq->gdn_state) {
        tripi_sequence_destroy(seq);
        return TRIPI_ENOMEM;
    }

    uint64_t acct = 0;
    size_t lh_sz = ((size_t)model->spec.hidden * sizeof(float) + 63u) & ~63u;
    seq->last_hidden = (float *)tripi_v4_alloc(rt, lh_sz);
    if (!seq->last_hidden) {
        tripi_sequence_destroy(seq);
        return TRIPI_ENOMEM;
    }
    memset(seq->last_hidden, 0, lh_sz);
    acct += lh_sz;

    for (uint32_t l = 0; l < nl; l++) {
        const TriPiLayerDesc *L = &model->layers[l];
        if (v4_layer_has_kv(L->attention)) {
            size_t kb = (size_t)capacity * L->kv_heads * tripi_kv_head_bytes(L->head_dim, k_fmt);
            size_t vb = (size_t)capacity * L->kv_heads * tripi_kv_head_bytes(L->head_dim, v_fmt);
            size_t req = ((kb + 63u) & ~63u) + ((vb + 63u) & ~63u);
            if (rt->ram_limit_bytes > 0 &&
                atomic_load_explicit(&rt->ram_used_bytes, memory_order_acquire) + req > rt->ram_limit_bytes) {
                seq->allocated_bytes = acct;
                tripi_sequence_destroy(seq);
                return TRIPI_ENOMEM;
            }
            if (tripi_kv_cache_init(&seq->kv[l], L->kv_heads, L->head_dim, capacity, k_fmt, v_fmt) != 0) {
                seq->allocated_bytes = acct;
                tripi_sequence_destroy(seq);
                return TRIPI_ENOMEM;
            }
            seq->kv[l].window = L->swa_window;
            atomic_fetch_add_explicit(&rt->ram_used_bytes, req, memory_order_acq_rel);
            acct += req;
        }
        size_t cb = v4_seq_layer_conv_bytes(model, l);
        if (cb > 0) {
            size_t csz = (cb + 63u) & ~63u;
            seq->conv_state[l] = (float *)tripi_v4_alloc(rt, csz);
            if (!seq->conv_state[l]) {
                seq->allocated_bytes = acct;
                tripi_sequence_destroy(seq);
                return TRIPI_ENOMEM;
            }
            memset(seq->conv_state[l], 0, csz);
            acct += csz;
        }
        size_t gb = v4_seq_layer_gdn_bytes(model, l);
        if (gb > 0) {
            size_t gsz = (gb + 63u) & ~63u;
            seq->gdn_state[l] = (float *)tripi_v4_alloc(rt, gsz);
            if (!seq->gdn_state[l]) {
                seq->allocated_bytes = acct;
                tripi_sequence_destroy(seq);
                return TRIPI_ENOMEM;
            }
            memset(seq->gdn_state[l], 0, gsz);
            acct += gsz;
        }
    }

    seq->allocated_bytes = acct;
    uint64_t cur = atomic_load_explicit(&rt->ram_used_bytes, memory_order_relaxed);
    uint64_t prev = atomic_load_explicit(&rt->ram_peak_bytes, memory_order_relaxed);
    while (cur > prev &&
           !atomic_compare_exchange_weak_explicit(&rt->ram_peak_bytes, &prev, cur,
                                                  memory_order_release, memory_order_relaxed)) {
    }
    atomic_fetch_add_explicit(&rt->live_sequences, 1, memory_order_acq_rel);
    *out = seq;
    return TRIPI_OK;
}

int tripi_sequence_create(TriPiModel *model, uint32_t capacity, TriPiSequence **out) {
    return tripi_sequence_create_ex(model, capacity, TRIPI_KV_F16, TRIPI_KV_F16, out);
}

void tripi_sequence_destroy(TriPiSequence *seq) {
    if (!seq) return;
    TriPiRuntime *rt = seq->rt;
    const uint32_t nl = seq->model ? seq->model->spec.n_layers : 0;
    uint64_t acct = seq->allocated_bytes;
    if (seq->kv) {
        for (uint32_t l = 0; l < nl; l++) tripi_kv_cache_free(&seq->kv[l]);
        free(seq->kv);
    }
    if (seq->conv_state) {
        for (uint32_t l = 0; l < nl; l++) free(seq->conv_state[l]);
        free(seq->conv_state);
    }
    if (seq->gdn_state) {
        for (uint32_t l = 0; l < nl; l++) free(seq->gdn_state[l]);
        free(seq->gdn_state);
    }
    free(seq->last_hidden);
    if (rt) {
        if (acct > 0) atomic_fetch_sub_explicit(&rt->ram_used_bytes, acct, memory_order_acq_rel);
        uint32_t live = atomic_load_explicit(&rt->live_sequences, memory_order_acquire);
        if (live > 0) atomic_fetch_sub_explicit(&rt->live_sequences, 1, memory_order_acq_rel);
    }
    free(seq);
}

int tripi_sequence_reset(TriPiSequence *seq) {
    if (!seq || !seq->model) return TRIPI_EINVAL;
    const uint32_t nl = seq->model->spec.n_layers;
    seq->position = 0;
    memset(seq->last_hidden, 0, (size_t)seq->model->spec.hidden * sizeof(float));
    for (uint32_t l = 0; l < nl; l++) {
        tripi_kv_cache_reset(&seq->kv[l]);
        size_t cb = v4_seq_layer_conv_bytes(seq->model, l);
        if (cb > 0 && seq->conv_state[l]) memset(seq->conv_state[l], 0, cb);
        size_t gb = v4_seq_layer_gdn_bytes(seq->model, l);
        if (gb > 0 && seq->gdn_state[l]) memset(seq->gdn_state[l], 0, gb);
    }
    return TRIPI_OK;
}

uint32_t tripi_sequence_get_pos(const TriPiSequence *seq) {
    return seq ? seq->position : 0;
}

uint64_t tripi_sequence_bytes(const TriPiSequence *seq) {
    return seq ? seq->allocated_bytes : 0;
}

int tripi_sequence_set_bounded_kv(TriPiSequence *seq, uint32_t window, uint32_t sinks) {
    if (!seq || !seq->model) return TRIPI_EINVAL;
    const uint32_t nl = seq->model->spec.n_layers;
    for (uint32_t l = 0; l < nl; l++) {
        if (v4_layer_has_kv(seq->model->layers[l].attention) && seq->model->layers[l].attention != TRIPI_ATTN_SWA) {
            seq->kv[l].window = window;
            seq->kv[l].sinks = sinks;
        }
    }
    return TRIPI_OK;
}

int tripi_sequence_copy(TriPiSequence *dst, const TriPiSequence *src) {
    if (!dst || !src || dst->model != src->model) return TRIPI_EINVAL;
    if (dst->k_fmt != src->k_fmt || dst->v_fmt != src->v_fmt) return TRIPI_EINVAL;
    if (src->position > dst->capacity) return TRIPI_ECAPACITY;
    const uint32_t nl = src->model->spec.n_layers;
    for (uint32_t l = 0; l < nl; l++) {
        if (v4_layer_has_kv(src->model->layers[l].attention)) {
            int rc = tripi_kv_cache_copy_prefix(&dst->kv[l], &src->kv[l], src->position);
            if (rc != 0) return rc;
        }
        size_t cb = v4_seq_layer_conv_bytes(src->model, l);
        if (cb > 0 && dst->conv_state[l] && src->conv_state[l]) {
            memcpy(dst->conv_state[l], src->conv_state[l], cb);
        }
        size_t gb = v4_seq_layer_gdn_bytes(src->model, l);
        if (gb > 0 && dst->gdn_state[l] && src->gdn_state[l]) {
            memcpy(dst->gdn_state[l], src->gdn_state[l], gb);
        }
    }
    memcpy(dst->last_hidden, src->last_hidden, (size_t)src->model->spec.hidden * sizeof(float));
    dst->position = src->position;
    dst->rng_state = src->rng_state;
    return TRIPI_OK;
}

int tripi_sequence_snapshot(TriPiSequence *seq, TriPiSnapshot **out) {
    if (!seq || !seq->model || !out) return TRIPI_EINVAL;
    *out = NULL;
    TriPiRuntime *rt = seq->rt;
    const uint32_t nl = seq->model->spec.n_layers;

    TriPiSnapshot *sn = (TriPiSnapshot *)calloc(1, sizeof(TriPiSnapshot));
    if (!sn) return TRIPI_ENOMEM;
    sn->rt = rt;
    sn->model = seq->model;
    sn->position = seq->position;
    sn->k_fmt = seq->k_fmt;
    sn->v_fmt = seq->v_fmt;
    sn->rng_state = seq->rng_state;
    sn->n_layers = nl;

    sn->k_data     = (void **)calloc(nl, sizeof(void *));
    sn->v_data     = (void **)calloc(nl, sizeof(void *));
    sn->k_bytes    = (size_t *)calloc(nl, sizeof(size_t));
    sn->v_bytes    = (size_t *)calloc(nl, sizeof(size_t));
    sn->conv_state = (float **)calloc(nl, sizeof(float *));
    sn->gdn_state  = (float **)calloc(nl, sizeof(float *));
    sn->conv_bytes = (size_t *)calloc(nl, sizeof(size_t));
    sn->gdn_bytes  = (size_t *)calloc(nl, sizeof(size_t));
    if (!sn->k_data || !sn->v_data || !sn->k_bytes || !sn->v_bytes ||
        !sn->conv_state || !sn->gdn_state || !sn->conv_bytes || !sn->gdn_bytes) {
        tripi_snapshot_destroy(sn);
        return TRIPI_ENOMEM;
    }

    uint64_t acct = 0;
    size_t lh_sz = ((size_t)seq->model->spec.hidden * sizeof(float) + 63u) & ~63u;
    sn->last_hidden = (float *)tripi_v4_alloc(rt, lh_sz);
    if (!sn->last_hidden) {
        tripi_snapshot_destroy(sn);
        return TRIPI_ENOMEM;
    }
    memcpy(sn->last_hidden, seq->last_hidden, (size_t)seq->model->spec.hidden * sizeof(float));
    acct += lh_sz;

    for (uint32_t l = 0; l < nl; l++) {
        if (v4_layer_has_kv(seq->model->layers[l].attention) && seq->position > 0) {
            size_t kb = (size_t)seq->position * seq->kv[l].k.token_stride;
            size_t vb = (size_t)seq->position * seq->kv[l].v.token_stride;
            size_t ksz = (kb + 63u) & ~63u;
            size_t vsz = (vb + 63u) & ~63u;
            sn->k_data[l] = tripi_v4_alloc(rt, ksz);
            sn->v_data[l] = tripi_v4_alloc(rt, vsz);
            if (!sn->k_data[l] || !sn->v_data[l]) {
                sn->allocated_bytes = acct + (sn->k_data[l] ? ksz : 0) + (sn->v_data[l] ? vsz : 0);
                tripi_snapshot_destroy(sn);
                return TRIPI_ENOMEM;
            }
            memcpy(sn->k_data[l], seq->kv[l].k.data, kb);
            memcpy(sn->v_data[l], seq->kv[l].v.data, vb);
            sn->k_bytes[l] = kb;
            sn->v_bytes[l] = vb;
            acct += ksz + vsz;
        }
        size_t cb = v4_seq_layer_conv_bytes(seq->model, l);
        if (cb > 0 && seq->conv_state[l]) {
            size_t csz = (cb + 63u) & ~63u;
            sn->conv_state[l] = (float *)tripi_v4_alloc(rt, csz);
            if (!sn->conv_state[l]) {
                sn->allocated_bytes = acct;
                tripi_snapshot_destroy(sn);
                return TRIPI_ENOMEM;
            }
            memcpy(sn->conv_state[l], seq->conv_state[l], cb);
            sn->conv_bytes[l] = cb;
            acct += csz;
        }
        size_t gb = v4_seq_layer_gdn_bytes(seq->model, l);
        if (gb > 0 && seq->gdn_state[l]) {
            size_t gsz = (gb + 63u) & ~63u;
            sn->gdn_state[l] = (float *)tripi_v4_alloc(rt, gsz);
            if (!sn->gdn_state[l]) {
                sn->allocated_bytes = acct;
                tripi_snapshot_destroy(sn);
                return TRIPI_ENOMEM;
            }
            memcpy(sn->gdn_state[l], seq->gdn_state[l], gb);
            sn->gdn_bytes[l] = gb;
            acct += gsz;
        }
    }

    sn->allocated_bytes = acct;
    atomic_fetch_add_explicit(&rt->live_snapshots, 1, memory_order_acq_rel);
    *out = sn;
    return TRIPI_OK;
}

int tripi_sequence_restore(TriPiSequence *seq, const TriPiSnapshot *snapshot) {
    if (!seq || !snapshot || seq->model != snapshot->model) return TRIPI_EINVAL;
    if (seq->k_fmt != snapshot->k_fmt || seq->v_fmt != snapshot->v_fmt) return TRIPI_EINVAL;
    if (snapshot->position > seq->capacity) return TRIPI_ECAPACITY;
    for (uint32_t l = 0; l < snapshot->n_layers; l++) {
        if (v4_layer_has_kv(seq->model->layers[l].attention)) {
            if (snapshot->k_bytes[l] > 0 && snapshot->k_data[l]) {
                memcpy(seq->kv[l].k.data, snapshot->k_data[l], snapshot->k_bytes[l]);
            }
            if (snapshot->v_bytes[l] > 0 && snapshot->v_data[l]) {
                memcpy(seq->kv[l].v.data, snapshot->v_data[l], snapshot->v_bytes[l]);
            }
            seq->kv[l].position = snapshot->position;
        }
        if (snapshot->conv_bytes[l] > 0 && seq->conv_state[l] && snapshot->conv_state[l]) {
            memcpy(seq->conv_state[l], snapshot->conv_state[l], snapshot->conv_bytes[l]);
        }
        if (snapshot->gdn_bytes[l] > 0 && seq->gdn_state[l] && snapshot->gdn_state[l]) {
            memcpy(seq->gdn_state[l], snapshot->gdn_state[l], snapshot->gdn_bytes[l]);
        }
    }
    memcpy(seq->last_hidden, snapshot->last_hidden, (size_t)seq->model->spec.hidden * sizeof(float));
    seq->position = snapshot->position;
    seq->rng_state = snapshot->rng_state;
    return TRIPI_OK;
}

int tripi_sequence_commit(TriPiSequence *seq, TriPiSnapshot *snapshot, uint32_t accepted_inputs) {
    if (!seq || !snapshot || seq->model != snapshot->model) return TRIPI_EINVAL;
    uint32_t target_pos = snapshot->position + accepted_inputs;
    if (target_pos > seq->capacity) return TRIPI_ECAPACITY;
    // For pure KV layers, rows [snapshot->position .. target_pos) are already committed in-place;
    // truncating position discards rejected speculative KV tails cleanly!
    // Recurrent models (GDN/ShortConv) with partial acceptance restore snapshot and caller replays accepted_inputs.
    seq->position = target_pos;
    for (uint32_t l = 0; l < seq->model->spec.n_layers; l++) {
        if (v4_layer_has_kv(seq->model->layers[l].attention)) {
            seq->kv[l].position = target_pos;
        }
    }
    return TRIPI_OK;
}

void tripi_snapshot_destroy(TriPiSnapshot *sn) {
    if (!sn) return;
    TriPiRuntime *rt = sn->rt;
    uint64_t acct = sn->allocated_bytes;
    for (uint32_t l = 0; l < sn->n_layers; l++) {
        if (sn->k_data) free(sn->k_data[l]);
        if (sn->v_data) free(sn->v_data[l]);
        if (sn->conv_state) free(sn->conv_state[l]);
        if (sn->gdn_state) free(sn->gdn_state[l]);
    }
    free(sn->k_data);
    free(sn->v_data);
    free(sn->k_bytes);
    free(sn->v_bytes);
    free(sn->conv_state);
    free(sn->gdn_state);
    free(sn->conv_bytes);
    free(sn->gdn_bytes);
    free(sn->last_hidden);
    if (rt) {
        if (acct > 0) atomic_fetch_sub_explicit(&rt->ram_used_bytes, acct, memory_order_acq_rel);
        uint32_t live = atomic_load_explicit(&rt->live_snapshots, memory_order_acquire);
        if (live > 0) atomic_fetch_sub_explicit(&rt->live_snapshots, 1, memory_order_acq_rel);
    }
    free(sn);
}

uint64_t tripi_snapshot_bytes(const TriPiSnapshot *sn) {
    return sn ? sn->allocated_bytes : 0;
}

int tripi_sequence_compact_tree(
    TriPiSequence *seq, uint32_t base_pos,
    const int32_t *accepted_nodes, uint32_t n_accepted
) {
    if (!seq || !seq->model || (!accepted_nodes && n_accepted > 0)) return TRIPI_EINVAL;
    if (base_pos > seq->capacity || n_accepted > seq->capacity - base_pos) return TRIPI_ECAPACITY;
    int rc = tripi_kv_validate_compact_rows(seq->capacity, base_pos, accepted_nodes, n_accepted);
    if (rc != 0) return rc;
    const uint32_t nl = seq->model->spec.n_layers;
    for (uint32_t l = 0; l < nl; l++) {
        if (v4_layer_has_kv(seq->model->layers[l].attention)) {
            if (!seq->kv) return TRIPI_EINVAL;
            uint32_t cap = seq->kv[l].k.capacity_tokens;
            if (seq->kv[l].v.capacity_tokens < cap) cap = seq->kv[l].v.capacity_tokens;
            rc = tripi_kv_validate_compact_rows(cap, base_pos, accepted_nodes, n_accepted);
            if (rc != 0) return rc;
            if (n_accepted > 0 && (!seq->kv[l].k.data || !seq->kv[l].v.data)) return TRIPI_EINVAL;
        }
    }
    for (uint32_t l = 0; l < nl; l++) {
        if (v4_layer_has_kv(seq->model->layers[l].attention)) {
            rc = tripi_kv_cache_compact_rows(&seq->kv[l], base_pos, accepted_nodes, n_accepted);
            if (rc != 0) return rc;
        }
    }
    seq->position = base_pos + n_accepted;
    return TRIPI_OK;
}
