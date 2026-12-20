// TriPi v4 Explicit Execution Workspace (Per-Lane Activation & Scratch Ownership).
#define _GNU_SOURCE
#include "tripi_v4_internal.h"
#include "tripi_quant.inc"

#include <stdlib.h>
#include <string.h>

static inline size_t ws_align64(size_t nbytes) {
    if (nbytes == 0) return TRIPI_ARENA_ALIGN;
    size_t r = (nbytes + (TRIPI_ARENA_ALIGN - 1u)) & ~(size_t)(TRIPI_ARENA_ALIGN - 1u);
    return (r < nbytes) ? 0u : r;
}

static int ws_add_cap(size_t *total, size_t nbytes) {
    size_t sz = ws_align64(nbytes);
    if (sz == 0 || *total > SIZE_MAX - sz) return -1;
    *total += sz;
    return 0;
}

int tripi_workspace_create(TriPiModel *model, uint32_t max_tokens, TriPiWorkspace **out) {
    if (!model || !out || max_tokens == 0 || max_tokens > 2048) return TRIPI_EINVAL;
    *out = NULL;

    TriPiRuntime *rt = model->rt;
    TriPiWorkspace *ws = (TriPiWorkspace *)calloc(1, sizeof(TriPiWorkspace));
    if (!ws) return TRIPI_ENOMEM;
    ws->rt = rt;
    ws->model = model;
    ws->max_tokens = max_tokens;

    const uint32_t H = model->spec.hidden;
    const uint32_t NH = model->max_heads;
    const uint32_t NKV = model->max_kv_heads;
    const uint32_t HD = model->max_head_dim;
    const uint32_t FF = model->max_ff > 0 ? model->max_ff : H;
    const uint32_t NE = model->max_experts > 0 ? model->max_experts : 1;
    const uint32_t TOPK = model->max_topk > 0 ? model->max_topk : 1;
    const uint32_t q_dim = NH * HD;
    const uint32_t kv_dim = NKV * HD;
    const uint32_t gdn_c = (model->spec.gdn_nv > 0)
        ? (2u * model->spec.gdn_nk * model->spec.gdn_dk + model->spec.gdn_nv * model->spec.gdn_dv)
        : 0u;
    const uint32_t gdn_z = (model->spec.gdn_nv > 0) ? (model->spec.gdn_nv * model->spec.gdn_dv) : 0u;

    uint32_t max_k = H;
    if (FF > max_k) max_k = FF;
    if (q_dim > max_k) max_k = q_dim;
    if (gdn_z > max_k) max_k = gdn_z;
    if (max_k < 256u) max_k = 256u;
    ws->max_k = ((max_k + 255u) / 256u) * 256u;

    const size_t max_slots = (size_t)max_tokens * TOPK;
    const size_t sz_x        = (size_t)max_tokens * H * sizeof(float);
    const size_t sz_q        = (size_t)max_tokens * q_dim * sizeof(float);
    const size_t sz_qg       = (size_t)max_tokens * 2u * q_dim * sizeof(float);
    const size_t sz_kv       = (size_t)max_tokens * kv_dim * sizeof(float);
    const size_t sz_ff       = (size_t)max_tokens * FF * sizeof(float);
    const size_t sz_rlog     = (size_t)max_tokens * NE * sizeof(float);
    const size_t sz_slot_out = max_slots * H * sizeof(float);
    const size_t sz_conv_in  = (size_t)max_tokens * 3u * H * sizeof(float);
    const size_t sz_q8k      = (size_t)max_tokens * (ws->max_k / 256u) * sizeof(TriPiQ8KBlock);
    const size_t sz_q80      = (size_t)max_tokens * (ws->max_k / 32u)  * sizeof(TriPiQ80Block);
    const size_t sz_gdn_qkv  = (gdn_c > 0) ? ((size_t)max_tokens * gdn_c * sizeof(float)) : 0u;
    const size_t sz_gdn_z    = (gdn_c > 0)
        ? ((size_t)max_tokens * ((gdn_z > q_dim) ? gdn_z : q_dim) * sizeof(float))
        : sz_q;
    const size_t sz_gdn_ab   = (gdn_c > 0) ? ((size_t)max_tokens * model->spec.gdn_nv * sizeof(float)) : 0u;
    const size_t sz_gdn_out  = (gdn_c > 0) ? ((size_t)max_tokens * gdn_z * sizeof(float)) : 0u;

    const int n_workers = (rt && rt->nt > 0) ? rt->nt : 1;
    const size_t worker_slice_bytes = ws_align64((size_t)(H > 0 ? H : 16u) * sizeof(float));
    if (worker_slice_bytes == 0 || (size_t)n_workers > SIZE_MAX / worker_slice_bytes) {
        free(ws);
        return TRIPI_ENOMEM;
    }
    const size_t sz_worker_scratch = (size_t)n_workers * worker_slice_bytes;

    size_t total_cap = 0;
    if (ws_add_cap(&total_cap, sz_x) != 0 ||        /* x_buf */
        ws_add_cap(&total_cap, sz_x) != 0 ||        /* h_buf */
        ws_add_cap(&total_cap, sz_q) != 0 ||        /* q_buf */
        ws_add_cap(&total_cap, sz_qg) != 0 ||       /* qg_buf */
        ws_add_cap(&total_cap, sz_kv) != 0 ||       /* k_buf */
        ws_add_cap(&total_cap, sz_kv) != 0 ||       /* v_buf */
        ws_add_cap(&total_cap, sz_q) != 0 ||        /* attn_buf */
        ws_add_cap(&total_cap, sz_x) != 0 ||        /* o_buf */
        ws_add_cap(&total_cap, sz_ff) != 0 ||       /* gate_buf */
        ws_add_cap(&total_cap, sz_ff) != 0 ||       /* up_buf */
        ws_add_cap(&total_cap, sz_x) != 0 ||        /* moe_out */
        ws_add_cap(&total_cap, sz_x) != 0 ||        /* router_in */
        ws_add_cap(&total_cap, sz_rlog) != 0 ||     /* router_logits */
        ws_add_cap(&total_cap, sz_slot_out) != 0 || /* sm_slot_out */
        ws_add_cap(&total_cap, sz_conv_in) != 0 ||  /* conv_in */
        ws_add_cap(&total_cap, sz_x) != 0 ||        /* conv_mid */
        ws_add_cap(&total_cap, sz_q8k) != 0 ||      /* q8k_buf */
        ws_add_cap(&total_cap, sz_q80) != 0 ||      /* q80_buf */
        ws_add_cap(&total_cap, sz_gdn_z) != 0 ||    /* gdn_z */
        (gdn_c > 0 && (ws_add_cap(&total_cap, sz_gdn_qkv) != 0 ||
                       ws_add_cap(&total_cap, sz_gdn_ab) != 0 ||
                       ws_add_cap(&total_cap, sz_gdn_ab) != 0 ||
                       ws_add_cap(&total_cap, sz_gdn_out) != 0)) ||
        ws_add_cap(&total_cap, sz_worker_scratch) != 0) {
        free(ws);
        return TRIPI_ENOMEM;
    }

    if (rt && rt->ram_limit_bytes > 0) {
        uint64_t cur = atomic_load_explicit(&rt->ram_used_bytes, memory_order_acquire);
        if (cur + (uint64_t)total_cap > rt->ram_limit_bytes) {
            free(ws);
            return TRIPI_ENOMEM;
        }
    }

    TriPiArenaConfig acfg;
    memset(&acfg, 0, sizeof(acfg));
    acfg.capacity_bytes = total_cap;
    acfg.budget_bytes   = total_cap;
    acfg.category       = TRIPI_ARENA_CAT_ANON_SCRATCH;
    acfg.ledger         = &ws->mem_ledger;

    ws->batch_arena = tripi_arena_create(&acfg);
    if (!ws->batch_arena) {
        free(ws);
        return TRIPI_ENOMEM;
    }

    ws->x_buf         = (float *)tripi_arena_alloc(ws->batch_arena, sz_x, false);
    ws->h_buf         = (float *)tripi_arena_alloc(ws->batch_arena, sz_x, false);
    ws->q_buf         = (float *)tripi_arena_alloc(ws->batch_arena, sz_q, false);
    ws->qg_buf        = (float *)tripi_arena_alloc(ws->batch_arena, sz_qg, false);
    ws->k_buf         = (float *)tripi_arena_alloc(ws->batch_arena, sz_kv, false);
    ws->v_buf         = (float *)tripi_arena_alloc(ws->batch_arena, sz_kv, false);
    ws->attn_buf      = (float *)tripi_arena_alloc(ws->batch_arena, sz_q, false);
    ws->o_buf         = (float *)tripi_arena_alloc(ws->batch_arena, sz_x, false);
    ws->gate_buf      = (float *)tripi_arena_alloc(ws->batch_arena, sz_ff, false);
    ws->up_buf        = (float *)tripi_arena_alloc(ws->batch_arena, sz_ff, false);
    ws->moe_out       = (float *)tripi_arena_alloc(ws->batch_arena, sz_x, false);
    ws->router_in     = (float *)tripi_arena_alloc(ws->batch_arena, sz_x, false);
    ws->router_logits = (float *)tripi_arena_alloc(ws->batch_arena, sz_rlog, false);
    ws->sm_slot_out   = (float *)tripi_arena_alloc(ws->batch_arena, sz_slot_out, false);
    ws->conv_in       = (float *)tripi_arena_alloc(ws->batch_arena, sz_conv_in, false);
    ws->conv_mid      = (float *)tripi_arena_alloc(ws->batch_arena, sz_x, false);
    ws->q8k_buf       = tripi_arena_alloc(ws->batch_arena, sz_q8k, false);
    ws->q80_buf       = tripi_arena_alloc(ws->batch_arena, sz_q80, false);

    if (gdn_c > 0) {
        ws->gdn_qkv   = (float *)tripi_arena_alloc(ws->batch_arena, sz_gdn_qkv, false);
        ws->gdn_z     = (float *)tripi_arena_alloc(ws->batch_arena, sz_gdn_z, false);
        ws->gdn_alpha = (float *)tripi_arena_alloc(ws->batch_arena, sz_gdn_ab, false);
        ws->gdn_beta  = (float *)tripi_arena_alloc(ws->batch_arena, sz_gdn_ab, false);
        ws->gdn_out   = (float *)tripi_arena_alloc(ws->batch_arena, sz_gdn_out, false);
    } else {
        ws->gdn_z = (float *)tripi_arena_alloc(ws->batch_arena, sz_gdn_z, false);
    }

    int ws_rc = tripi_arena_alloc_worker_scratch(ws->batch_arena, n_workers, worker_slice_bytes,
                                                 false, &ws->worker_scratch);

    if (ws_rc != 0 || !ws->x_buf || !ws->h_buf || !ws->q_buf || !ws->qg_buf || !ws->k_buf ||
        !ws->v_buf || !ws->attn_buf || !ws->o_buf || !ws->gate_buf || !ws->up_buf ||
        !ws->moe_out || !ws->router_in || !ws->router_logits || !ws->sm_slot_out ||
        !ws->conv_in || !ws->conv_mid || !ws->q8k_buf || !ws->q80_buf || !ws->gdn_z ||
        (gdn_c > 0 && (!ws->gdn_qkv || !ws->gdn_alpha || !ws->gdn_beta || !ws->gdn_out))) {
        tripi_workspace_destroy(ws);
        return TRIPI_ENOMEM;
    }

    ws->allocated_bytes = ws->mem_ledger.host_anon_bytes;
    if (rt) {
        uint64_t now = atomic_fetch_add_explicit(&rt->ram_used_bytes, ws->allocated_bytes, memory_order_acq_rel)
                     + ws->allocated_bytes;
        uint64_t prev = atomic_load_explicit(&rt->ram_peak_bytes, memory_order_relaxed);
        while (now > prev &&
               !atomic_compare_exchange_weak_explicit(&rt->ram_peak_bytes, &prev, now,
                                                      memory_order_release, memory_order_relaxed)) {
        }
        atomic_fetch_add_explicit(&rt->live_workspaces, 1, memory_order_acq_rel);
        ws->accounted = 1;
    }
    *out = ws;
    return TRIPI_OK;
}

void tripi_workspace_destroy(TriPiWorkspace *ws) {
    if (!ws) return;
    TriPiRuntime *rt = ws->rt;
    uint64_t acct = ws->allocated_bytes;
    int accounted = ws->accounted;
    tripi_arena_destroy(ws->batch_arena);
    ws->batch_arena = NULL;
    memset(&ws->worker_scratch, 0, sizeof(ws->worker_scratch));
    if (rt && accounted) {
        if (acct > 0) atomic_fetch_sub_explicit(&rt->ram_used_bytes, acct, memory_order_acq_rel);
        uint32_t prev = atomic_load_explicit(&rt->live_workspaces, memory_order_acquire);
        if (prev > 0) atomic_fetch_sub_explicit(&rt->live_workspaces, 1, memory_order_acq_rel);
    }
    free(ws);
}
