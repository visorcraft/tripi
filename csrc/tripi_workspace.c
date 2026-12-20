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

static int ws_mul_sz(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static int ws_mul3_sz(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab = 0;
    if (ws_mul_sz(a, b, &ab) != 0) return -1;
    return ws_mul_sz(ab, c, out);
}

static int ws_add_sz(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) return -1;
    *out = a + b;
    return 0;
}

static int ws_add_cap(size_t *total, size_t nbytes) {
    size_t sz = ws_align64(nbytes);
    if (sz == 0 || *total > SIZE_MAX - sz) return -1;
    *total += sz;
    return 0;
}

/* Atomically reserve nbytes against rt->ram_limit_bytes using CAS (overflow-safe). */
static int ws_ram_reserve(TriPiRuntime *rt, uint64_t nbytes) {
    if (!rt || nbytes == 0) return 0;
    uint64_t cur = atomic_load_explicit(&rt->ram_used_bytes, memory_order_acquire);
    for (;;) {
        if (rt->ram_limit_bytes > 0) {
            if (nbytes > rt->ram_limit_bytes || cur > rt->ram_limit_bytes - nbytes) {
                return -1;
            }
        } else if (cur > UINT64_MAX - nbytes) {
            return -1;
        }
        uint64_t next = cur + nbytes;
        if (atomic_compare_exchange_weak_explicit(
                &rt->ram_used_bytes, &cur, next,
                memory_order_acq_rel, memory_order_acquire)) {
            uint64_t prev = atomic_load_explicit(&rt->ram_peak_bytes, memory_order_relaxed);
            while (next > prev &&
                   !atomic_compare_exchange_weak_explicit(
                       &rt->ram_peak_bytes, &prev, next,
                       memory_order_release, memory_order_relaxed)) {
            }
            return 0;
        }
    }
}

static void ws_ram_release(TriPiRuntime *rt, uint64_t nbytes) {
    if (!rt || nbytes == 0) return;
    atomic_fetch_sub_explicit(&rt->ram_used_bytes, nbytes, memory_order_acq_rel);
}

int tripi_workspace_create(TriPiModel *model, uint32_t max_tokens, TriPiWorkspace **out) {
    if (!model || !out || max_tokens == 0 || max_tokens > 2048) return TRIPI_EINVAL;
    *out = NULL;

    TriPiRuntime *rt = model->rt;
    const size_t H    = (size_t)model->spec.hidden;
    const size_t NH   = (size_t)model->max_heads;
    const size_t NKV  = (size_t)model->max_kv_heads;
    const size_t HD   = (size_t)model->max_head_dim;
    const size_t FF   = (model->max_ff > 0) ? (size_t)model->max_ff : H;
    const size_t NE   = (model->max_experts > 0) ? (size_t)model->max_experts : 1u;
    const size_t TOPK = (model->max_topk > 0) ? (size_t)model->max_topk : 1u;

    size_t q_dim = 0, kv_dim = 0, gdn_c = 0, gdn_z = 0;
    if (ws_mul_sz(NH, HD, &q_dim) != 0 || ws_mul_sz(NKV, HD, &kv_dim) != 0) {
        return TRIPI_ENOMEM;
    }
    if (model->spec.gdn_nv > 0) {
        size_t gdn_qk = 0;
        if (ws_mul3_sz(2u, (size_t)model->spec.gdn_nk, (size_t)model->spec.gdn_dk, &gdn_qk) != 0 ||
            ws_mul_sz((size_t)model->spec.gdn_nv, (size_t)model->spec.gdn_dv, &gdn_z) != 0 ||
            ws_add_sz(gdn_qk, gdn_z, &gdn_c) != 0) {
            return TRIPI_ENOMEM;
        }
    }

    size_t max_k = H;
    if (FF > max_k) max_k = FF;
    if (q_dim > max_k) max_k = q_dim;
    if (gdn_z > max_k) max_k = gdn_z;
    if (max_k < 256u) max_k = 256u;
    if (max_k > (size_t)UINT32_MAX - 255u) return TRIPI_ENOMEM;
    size_t max_k_aligned = ((max_k + 255u) / 256u) * 256u;
    if (max_k_aligned > (size_t)UINT32_MAX) return TRIPI_ENOMEM;

    size_t mt = (size_t)max_tokens;
    size_t max_slots = 0, qg_dim = 0, conv_dim = 0;
    size_t sz_x = 0, sz_q = 0, sz_qg = 0, sz_kv = 0, sz_ff = 0, sz_rlog = 0;
    size_t sz_slot_out = 0, sz_conv_in = 0, sz_q8k = 0, sz_q80 = 0;
    size_t sz_gdn_qkv = 0, sz_gdn_z = 0, sz_gdn_ab = 0, sz_gdn_out = 0;

    if (ws_mul_sz(mt, TOPK, &max_slots) != 0 ||
        ws_mul_sz(2u, q_dim, &qg_dim) != 0 ||
        ws_mul_sz(3u, H, &conv_dim) != 0 ||
        ws_mul3_sz(mt, H, sizeof(float), &sz_x) != 0 ||
        ws_mul3_sz(mt, q_dim, sizeof(float), &sz_q) != 0 ||
        ws_mul3_sz(mt, qg_dim, sizeof(float), &sz_qg) != 0 ||
        ws_mul3_sz(mt, kv_dim, sizeof(float), &sz_kv) != 0 ||
        ws_mul3_sz(mt, FF, sizeof(float), &sz_ff) != 0 ||
        ws_mul3_sz(mt, NE, sizeof(float), &sz_rlog) != 0 ||
        ws_mul3_sz(max_slots, H, sizeof(float), &sz_slot_out) != 0 ||
        ws_mul3_sz(mt, conv_dim, sizeof(float), &sz_conv_in) != 0 ||
        ws_mul3_sz(mt, max_k_aligned / 256u, sizeof(TriPiQ8KBlock), &sz_q8k) != 0 ||
        ws_mul3_sz(mt, max_k_aligned / 32u, sizeof(TriPiQ80Block), &sz_q80) != 0) {
        return TRIPI_ENOMEM;
    }

    if (gdn_c > 0) {
        size_t z_dim = (gdn_z > q_dim) ? gdn_z : q_dim;
        if (ws_mul3_sz(mt, gdn_c, sizeof(float), &sz_gdn_qkv) != 0 ||
            ws_mul3_sz(mt, z_dim, sizeof(float), &sz_gdn_z) != 0 ||
            ws_mul3_sz(mt, (size_t)model->spec.gdn_nv, sizeof(float), &sz_gdn_ab) != 0 ||
            ws_mul3_sz(mt, gdn_z, sizeof(float), &sz_gdn_out) != 0) {
            return TRIPI_ENOMEM;
        }
    } else {
        sz_gdn_z = sz_q;
    }

    const int n_workers = (rt && rt->nt > 0) ? rt->nt : 1;
    size_t worker_raw = 0, sz_worker_scratch = 0;
    if (ws_mul_sz((H > 0 ? H : 16u), sizeof(float), &worker_raw) != 0) return TRIPI_ENOMEM;
    const size_t worker_slice_bytes = ws_align64(worker_raw);
    if (worker_slice_bytes == 0 || ws_mul_sz((size_t)n_workers, worker_slice_bytes, &sz_worker_scratch) != 0) {
        return TRIPI_ENOMEM;
    }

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
        return TRIPI_ENOMEM;
    }

    size_t arena_cap = ws_align64(total_cap);
    if (arena_cap == 0) return TRIPI_ENOMEM;

    /* P1-3: Reserve budget atomically via CAS before allocating backing storage. */
    if (ws_ram_reserve(rt, (uint64_t)arena_cap) != 0) {
        return TRIPI_ENOMEM;
    }

    TriPiWorkspace *ws = (TriPiWorkspace *)calloc(1, sizeof(TriPiWorkspace));
    if (!ws) {
        ws_ram_release(rt, (uint64_t)arena_cap);
        return TRIPI_ENOMEM;
    }
    ws->rt = rt;
    ws->model = model;
    ws->max_tokens = max_tokens;
    ws->max_k = (uint32_t)max_k_aligned;

    TriPiArenaConfig acfg;
    memset(&acfg, 0, sizeof(acfg));
    acfg.capacity_bytes = arena_cap;
    acfg.budget_bytes   = arena_cap;
    acfg.category       = TRIPI_ARENA_CAT_ANON_SCRATCH;
    acfg.ledger         = &ws->mem_ledger;

    ws->batch_arena = tripi_arena_create(&acfg);
    if (!ws->batch_arena) {
        ws_ram_release(rt, (uint64_t)arena_cap);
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
        tripi_arena_destroy(ws->batch_arena);
        ws->batch_arena = NULL;
        ws_ram_release(rt, (uint64_t)arena_cap);
        free(ws);
        return TRIPI_ENOMEM;
    }

    ws->allocated_bytes = (uint64_t)arena_cap;
    if (rt) {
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
        ws_ram_release(rt, acct);
        uint32_t prev = atomic_load_explicit(&rt->live_workspaces, memory_order_acquire);
        if (prev > 0) atomic_fetch_sub_explicit(&rt->live_workspaces, 1, memory_order_acq_rel);
    }
    free(ws);
}
