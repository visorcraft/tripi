/* =========================================================================
 * TriPi Multi-Slot Continuous Batching (B=1..8) + Batched FP16 Logits
 * for TriPiMoeModel (Qwen3.5-35B-A3B, Qwen3-30B-A3B, LFM2-8B-A1B, SmallThinker-21B)
 *
 * Included at the end of csrc/tripi_v2.c (has full access to M, P, V2 helpers).
 * Weight-stationary across B concurrent clients: all attention projections,
 * output projections, MoE experts, shared experts, and LM head run in ONE
 * batched GEMM per layer while each slot keeps isolated KV/GDN/Conv states!
 * ========================================================================= */

#define MOE_MAX_SLOTS 16
#define MOE_MAX_BATCH 8

typedef struct {
    int        allocated;
    int        kv_cap;
    int        n_pos;
    int        has_spec;
    int        gdn_spec_active;
    int        gdn_spec_written;
    uint8_t  **k_cache;      // [nl] (only for is_conv == 0; FP16 or Q8_0 matching M.kv_type)
    uint8_t  **v_cache;      // [nl]
    float    **conv_state;   // [nl] (is_conv == 1 or 2)
    float    **gdn_state;    // [nl] (is_conv == 2)
    float    **conv_snap;    // [nl]
    float    **gdn_snap;     // [nl]
    float    **spec_conv_in;   // [nl][16 * (gdn_c or 3*H)]
    float    **spec_gdn_qkv;   // [nl][16 * gdn_c]
    float    **spec_gdn_alpha; // [nl][16 * NV]
    float    **spec_gdn_beta;  // [nl][16 * NV]
} V2MoeStateSlot;

static V2MoeStateSlot g_default_moe_slots[MOE_MAX_SLOTS];
static _Thread_local V2MoeStateSlot *g_cur_moe_slots = g_default_moe_slots;
#define MOE_SLOTS (g_cur_moe_slots)

TriPiV2MoeCtx *tripi_v2_moe_ctx_create(void) {
    TriPiV2MoeCtx *ctx = (TriPiV2MoeCtx *)v2_aligned_calloc(sizeof(TriPiV2MoeCtx));
    if (!ctx) return NULL;
    ctx->stream_prefill_bypass = 1;
    ctx->slots_buf = calloc(MOE_MAX_SLOTS, sizeof(V2MoeStateSlot));
    ctx->mtp_buf   = calloc(1, sizeof(V2MoeMtp));
    if (!ctx->slots_buf || !ctx->mtp_buf) {
        free(ctx->slots_buf);
        free(ctx->mtp_buf);
        free(ctx);
        return NULL;
    }
    return ctx;
}

TriPiV2MoeCtx *tripi_v2_moe_ctx_bind(TriPiV2MoeCtx *ctx) {
    TriPiV2MoeCtx *prev = (g_cur_moe_ctx == &g_default_moe_ctx) ? NULL : g_cur_moe_ctx;
    g_cur_moe_ctx   = ctx ? ctx : &g_default_moe_ctx;
    g_cur_ABUF      = &g_cur_moe_ctx->act_buf;
    g_cur_moe_slots = (ctx && ctx->slots_buf) ? (V2MoeStateSlot *)ctx->slots_buf : g_default_moe_slots;
    g_cur_moe_mtp   = (ctx && ctx->mtp_buf)   ? (V2MoeMtp *)ctx->mtp_buf         : &g_default_moe_mtp;
    return prev;
}

void tripi_v2_moe_ctx_destroy(TriPiV2MoeCtx *ctx) {
    if (!ctx) return;
    V2ActBuf *prev_abuf = g_cur_ABUF;
    TriPiV2MoeCtx *prev = tripi_v2_moe_ctx_bind(ctx);
    tripi_v2_moe_mtp_free();
    tripi_v2_moe_free();
    free(ctx->trans_table);
    ctx->trans_table = NULL;
    tripi_v2_moe_ctx_bind(prev == ctx ? NULL : prev);
    if (prev_abuf && prev_abuf != &ctx->act_buf) {
        g_cur_ABUF = prev_abuf;
    }
    free(ctx->slots_buf);
    free(ctx->mtp_buf);
    free(ctx);
}

static void moe_slot_free_spec(V2MoeStateSlot *sl, int nl) {
    if (sl->conv_snap)      { for (int l = 0; l < nl; l++) free(sl->conv_snap[l]);      free(sl->conv_snap);      sl->conv_snap = NULL; }
    if (sl->gdn_snap)       { for (int l = 0; l < nl; l++) free(sl->gdn_snap[l]);       free(sl->gdn_snap);       sl->gdn_snap = NULL; }
    if (sl->spec_conv_in)   { for (int l = 0; l < nl; l++) free(sl->spec_conv_in[l]);   free(sl->spec_conv_in);   sl->spec_conv_in = NULL; }
    if (sl->spec_gdn_qkv)   { for (int l = 0; l < nl; l++) free(sl->spec_gdn_qkv[l]);   free(sl->spec_gdn_qkv);   sl->spec_gdn_qkv = NULL; }
    if (sl->spec_gdn_alpha) { for (int l = 0; l < nl; l++) free(sl->spec_gdn_alpha[l]); free(sl->spec_gdn_alpha); sl->spec_gdn_alpha = NULL; }
    if (sl->spec_gdn_beta)  { for (int l = 0; l < nl; l++) free(sl->spec_gdn_beta[l]);  free(sl->spec_gdn_beta);  sl->spec_gdn_beta = NULL; }
    sl->has_spec = 0;
}

static void moe_slot_free_one(V2MoeStateSlot *sl, int nl) {
    if (!sl->allocated && !sl->k_cache && !sl->v_cache && !sl->conv_state && !sl->gdn_state && !sl->conv_snap) return;
    if (sl->k_cache)        { for (int l = 0; l < nl; l++) free(sl->k_cache[l]);        free(sl->k_cache); }
    if (sl->v_cache)        { for (int l = 0; l < nl; l++) free(sl->v_cache[l]);        free(sl->v_cache); }
    if (sl->conv_state)     { for (int l = 0; l < nl; l++) free(sl->conv_state[l]);     free(sl->conv_state); }
    if (sl->gdn_state)      { for (int l = 0; l < nl; l++) free(sl->gdn_state[l]);      free(sl->gdn_state); }
    moe_slot_free_spec(sl, nl);
    memset(sl, 0, sizeof(*sl));
}

void tripi_v2_moe_slot_free_all(void) {
    const int nl = M.spec.nl;
    for (int i = 0; i < MOE_MAX_SLOTS; i++) {
        moe_slot_free_one(&MOE_SLOTS[i], nl);
    }
}

static int moe_slot_ensure_internal(int slot_id, int min_cap, int need_spec) {
    if (!M.active || M.loopres_active || slot_id < 0 || slot_id >= MOE_MAX_SLOTS) return -1;
    const TriPiMoeSpec *s = &M.spec;
    const int nl = s->nl, H = s->H;
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, M.kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float)) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)2 * H * sizeof(float);

    const int max_cap = (M.kv_ring_cap > 0) ? M.kv_phys_cap : s->tmax;
    if (min_cap < 256) min_cap = 256;
    if (min_cap > max_cap) min_cap = max_cap;

    V2MoeStateSlot *sl = &MOE_SLOTS[slot_id];
    if (!sl->allocated) {
        sl->k_cache    = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
        sl->v_cache    = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
        sl->conv_state = (float   **)calloc((size_t)nl, sizeof(float   *));
        sl->gdn_state  = (float   **)calloc((size_t)nl, sizeof(float   *));
        if (!sl->k_cache || !sl->v_cache || !sl->conv_state || !sl->gdn_state) {
            moe_slot_free_one(sl, nl);
            return -2;
        }
        for (int l = 0; l < nl; l++) {
            if (M.layers[l].is_conv == 0) {
                const int cap_l = M.layers[l].is_swa ? ((min_cap < s->tmax) ? min_cap : s->tmax) : min_cap;
                sl->k_cache[l] = (uint8_t *)v2_aligned_alloc((size_t)cap_l * kv_rb);
                sl->v_cache[l] = (uint8_t *)v2_aligned_alloc((size_t)cap_l * kv_rb);
                if (!sl->k_cache[l] || !sl->v_cache[l]) {
                    moe_slot_free_one(sl, nl);
                    return -2;
                }
                memset(sl->k_cache[l], 0, (size_t)cap_l * kv_rb);
                memset(sl->v_cache[l], 0, (size_t)cap_l * kv_rb);
            } else if (M.layers[l].is_conv == 1) {
                sl->conv_state[l] = (float *)v2_aligned_alloc(conv1_sz);
                if (!sl->conv_state[l]) {
                    moe_slot_free_one(sl, nl);
                    return -2;
                }
                memset(sl->conv_state[l], 0, conv1_sz);
            } else if (M.layers[l].is_conv == 2) {
                if (conv2_sz == 0 || gdn_sz == 0) {
                    moe_slot_free_one(sl, nl);
                    return -2;
                }
                sl->conv_state[l] = (float *)v2_aligned_alloc(conv2_sz);
                sl->gdn_state[l]  = (float *)v2_aligned_alloc(gdn_sz);
                if (!sl->conv_state[l] || !sl->gdn_state[l]) {
                    moe_slot_free_one(sl, nl);
                    return -2;
                }
                memset(sl->conv_state[l], 0, conv2_sz);
                memset(sl->gdn_state[l],  0, gdn_sz);
            }
        }
        sl->kv_cap = min_cap;
        sl->n_pos = 0;
        sl->allocated = 1;
    } else if (sl->kv_cap < min_cap) {
        int new_cap = sl->kv_cap * 2;
        if (new_cap < min_cap) new_cap = min_cap;
        if (new_cap > max_cap) new_cap = max_cap;
        uint8_t **new_k = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
        uint8_t **new_v = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
        if (!new_k || !new_v) {
            free(new_k);
            free(new_v);
            return -2;
        }
        for (int l = 0; l < nl; l++) {
            if (M.layers[l].is_conv == 0) {
                uint8_t *nk = (uint8_t *)v2_aligned_alloc((size_t)new_cap * kv_rb);
                uint8_t *nv = (uint8_t *)v2_aligned_alloc((size_t)new_cap * kv_rb);
                if (!nk || !nv) {
                    free(nk);
                    free(nv);
                    for (int j = 0; j < l; j++) { free(new_k[j]); free(new_v[j]); }
                    free(new_k);
                    free(new_v);
                    return -2;
                }
                memcpy(nk, sl->k_cache[l], (size_t)sl->kv_cap * kv_rb);
                memcpy(nv, sl->v_cache[l], (size_t)sl->kv_cap * kv_rb);
                memset(nk + (size_t)sl->kv_cap * kv_rb, 0, (size_t)(new_cap - sl->kv_cap) * kv_rb);
                memset(nv + (size_t)sl->kv_cap * kv_rb, 0, (size_t)(new_cap - sl->kv_cap) * kv_rb);
                new_k[l] = nk;
                new_v[l] = nv;
            }
        }
        for (int l = 0; l < nl; l++) {
            if (M.layers[l].is_conv == 0) {
                free(sl->k_cache[l]); free(sl->v_cache[l]);
                sl->k_cache[l] = new_k[l]; sl->v_cache[l] = new_v[l];
            }
        }
        free(new_k);
        free(new_v);
        sl->kv_cap = new_cap;
    }

    if (need_spec && !sl->has_spec) {
        sl->conv_snap      = (float **)calloc((size_t)nl, sizeof(float *));
        sl->gdn_snap       = (float **)calloc((size_t)nl, sizeof(float *));
        sl->spec_conv_in   = (float **)calloc((size_t)nl, sizeof(float *));
        sl->spec_gdn_qkv   = (float **)calloc((size_t)nl, sizeof(float *));
        sl->spec_gdn_alpha = (float **)calloc((size_t)nl, sizeof(float *));
        sl->spec_gdn_beta  = (float **)calloc((size_t)nl, sizeof(float *));
        if (!sl->conv_snap || !sl->gdn_snap || !sl->spec_conv_in ||
            !sl->spec_gdn_qkv || !sl->spec_gdn_alpha || !sl->spec_gdn_beta) {
            moe_slot_free_spec(sl, nl);
            return -2;
        }
        for (int l = 0; l < nl; l++) {
            if (M.layers[l].is_conv == 1) {
                sl->conv_snap[l]    = (float *)v2_aligned_alloc(conv1_sz);
                sl->spec_conv_in[l] = (float *)v2_aligned_alloc((size_t)16 * 3 * H * sizeof(float));
                if (!sl->conv_snap[l] || !sl->spec_conv_in[l]) {
                    moe_slot_free_spec(sl, nl);
                    return -2;
                }
            } else if (M.layers[l].is_conv == 2) {
                sl->conv_snap[l]      = (float *)v2_aligned_alloc(conv2_sz);
                sl->gdn_snap[l]       = (float *)v2_aligned_alloc(gdn_sz);
                sl->spec_conv_in[l]   = (float *)v2_aligned_alloc((size_t)16 * gdn_c * sizeof(float));
                sl->spec_gdn_qkv[l]   = (float *)v2_aligned_alloc((size_t)16 * gdn_c * sizeof(float));
                sl->spec_gdn_alpha[l] = (float *)v2_aligned_alloc((size_t)16 * s->gdn_nv * sizeof(float));
                sl->spec_gdn_beta[l]  = (float *)v2_aligned_alloc((size_t)16 * s->gdn_nv * sizeof(float));
                if (!sl->conv_snap[l] || !sl->gdn_snap[l] || !sl->spec_conv_in[l] ||
                    !sl->spec_gdn_qkv[l] || !sl->spec_gdn_alpha[l] || !sl->spec_gdn_beta[l]) {
                    moe_slot_free_spec(sl, nl);
                    return -2;
                }
                memset(sl->gdn_snap[l], 0, gdn_sz);
            }
        }
        sl->has_spec = 1;
    }
    return 0;
}

int tripi_v2_moe_slot_ensure(int slot_id, int min_cap, int need_spec) {
    return moe_slot_ensure_internal(slot_id, min_cap, need_spec);
}

int tripi_v2_moe_slot_reset(int slot_id) {
    if (!M.active || slot_id < 0 || slot_id >= MOE_MAX_SLOTS) return -1;
    V2MoeStateSlot *sl = &MOE_SLOTS[slot_id];
    if (!sl->allocated) return 0;
    const TriPiMoeSpec *s = &M.spec;
    const int nl = s->nl, H = s->H;
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float)) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)2 * H * sizeof(float);
    for (int l = 0; l < nl; l++) {
        if (M.layers[l].is_conv == 1 && sl->conv_state[l]) memset(sl->conv_state[l], 0, conv1_sz);
        else if (M.layers[l].is_conv == 2) {
            if (sl->conv_state[l]) memset(sl->conv_state[l], 0, conv2_sz);
            if (sl->gdn_state[l])  memset(sl->gdn_state[l],  0, gdn_sz);
        }
    }
    sl->n_pos = 0;
    sl->gdn_spec_active = 0;
    sl->gdn_spec_written = 0;
    return 0;
}

int tripi_v2_moe_slot_copy(int dst_slot, int src_slot) {
    if (!M.active || dst_slot < 0 || dst_slot >= MOE_MAX_SLOTS || src_slot < 0 || src_slot >= MOE_MAX_SLOTS) return -1;
    if (dst_slot == src_slot) return 0;
    V2MoeStateSlot *src = &MOE_SLOTS[src_slot];
    if (!src->allocated) return -2;
    if (moe_slot_ensure_internal(dst_slot, src->kv_cap, src->has_spec) != 0) return -3;
    V2MoeStateSlot *dst = &MOE_SLOTS[dst_slot];
    const TriPiMoeSpec *s = &M.spec;
    const int nl = s->nl, H = s->H;
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, M.kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float)) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)2 * H * sizeof(float);
    const int n_copy = (src->n_pos < src->kv_cap) ? src->n_pos : src->kv_cap;
    const size_t kv_copy = (size_t)n_copy * kv_rb;
    for (int l = 0; l < nl; l++) {
        if (M.layers[l].is_conv == 0) {
            if (kv_copy > 0) {
                memcpy(dst->k_cache[l], src->k_cache[l], kv_copy);
                memcpy(dst->v_cache[l], src->v_cache[l], kv_copy);
            }
        } else if (M.layers[l].is_conv == 1) {
            memcpy(dst->conv_state[l], src->conv_state[l], conv1_sz);
        } else if (M.layers[l].is_conv == 2) {
            memcpy(dst->conv_state[l], src->conv_state[l], conv2_sz);
            memcpy(dst->gdn_state[l],  src->gdn_state[l],  gdn_sz);
        }
    }
    dst->n_pos = src->n_pos;
    dst->gdn_spec_active = 0;
    dst->gdn_spec_written = 0;
    return 0;
}

int tripi_v2_moe_slot_save(int slot_id, int n_pos) {
    if (!M.active || M.loopres_active || slot_id < 0 || slot_id >= MOE_MAX_SLOTS || n_pos < 0 || n_pos > M.spec.tmax) return -1;
    if (M.kv_ring_cap > 0) return -2; /* Bounded-KV ring slots use single-stream ring layout */
    if (v2_moe_kv_page_is_approx() != 0) return -4; /* Never publish approximate sparse KV-page state as an exact checkpoint */
    if (moe_slot_ensure_internal(slot_id, n_pos + 16, 0) != 0) return -3;
    V2MoeStateSlot *dst = &MOE_SLOTS[slot_id];
    const TriPiMoeSpec *s = &M.spec;
    const int nl = s->nl, H = s->H;
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, M.kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float)) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)2 * H * sizeof(float);
    const size_t kv_copy  = (size_t)n_pos * kv_rb;
    for (int l = 0; l < nl; l++) {
        if (M.layers[l].is_conv == 0) {
            if (kv_copy > 0 && M.k_cache[l] && M.v_cache[l]) {
                memcpy(dst->k_cache[l], M.k_cache[l], kv_copy);
                memcpy(dst->v_cache[l], M.v_cache[l], kv_copy);
            }
        } else if (M.layers[l].is_conv == 1) {
            if (M.conv_state[l]) memcpy(dst->conv_state[l], M.conv_state[l], conv1_sz);
        } else if (M.layers[l].is_conv == 2) {
            if (M.conv_state[l]) memcpy(dst->conv_state[l], M.conv_state[l], conv2_sz);
            if (M.gdn_state[l])  memcpy(dst->gdn_state[l],  M.gdn_state[l],  gdn_sz);
        }
    }
    dst->n_pos = n_pos;
    dst->gdn_spec_active = 0;
    dst->gdn_spec_written = 0;
    return 0;
}

int tripi_v2_moe_slot_get_pos(int slot_id) {
    if (!M.active || slot_id < 0 || slot_id >= MOE_MAX_SLOTS || !MOE_SLOTS[slot_id].allocated) return -1;
    return MOE_SLOTS[slot_id].n_pos;
}

static size_t moe_slot_blob_size_for_pos(int n_pos) {
    if (!M.active || M.kv_ring_cap > 0 || n_pos < 0 || n_pos > M.spec.tmax) return 0;
    const TriPiMoeSpec *s = &M.spec;
    const int nl = s->nl, H = s->H;
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, M.kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float)) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)2 * H * sizeof(float);
    size_t total = 16u; /* int32_t header: { n_pos, nl, kv_type, H } */
    for (int l = 0; l < nl; l++) {
        if (M.layers[l].is_conv == 0)      total += 2u * (size_t)n_pos * kv_rb;
        else if (M.layers[l].is_conv == 1) total += conv1_sz;
        else if (M.layers[l].is_conv == 2) total += conv2_sz + gdn_sz;
    }
    return total;
}

size_t tripi_v2_moe_slot_serialized_size(int slot_id) {
    if (!M.active || slot_id < 0 || slot_id >= MOE_MAX_SLOTS || !MOE_SLOTS[slot_id].allocated) return 0;
    if (v2_moe_kv_page_is_approx() != 0) return 0;
    return moe_slot_blob_size_for_pos(MOE_SLOTS[slot_id].n_pos);
}

int tripi_v2_moe_slot_serialize(int slot_id, void *buf, size_t buf_cap, size_t *out_bytes) {
    if (out_bytes) *out_bytes = 0;
    if (!M.active || M.loopres_active || !buf || slot_id < 0 || slot_id >= MOE_MAX_SLOTS || !MOE_SLOTS[slot_id].allocated) return -1;
    if (M.kv_ring_cap > 0) return -2;
    if (v2_moe_kv_page_is_approx() != 0) return -4; /* Never serialize approximate sparse KV-page state into an exact checkpoint */
    const V2MoeStateSlot *src = &MOE_SLOTS[slot_id];
    const int n_pos = src->n_pos;
    size_t need = moe_slot_blob_size_for_pos(n_pos);
    if (need == 0 || buf_cap < need) return -3;
    const TriPiMoeSpec *s = &M.spec;
    const int nl = s->nl, H = s->H;
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, M.kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float)) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)2 * H * sizeof(float);
    const size_t kv_copy  = (size_t)n_pos * kv_rb;

    uint8_t *p = (uint8_t *)buf;
    int32_t hdr[4] = { n_pos, nl, M.kv_type, H };
    memcpy(p, hdr, sizeof(hdr));
    p += sizeof(hdr);
    for (int l = 0; l < nl; l++) {
        if (M.layers[l].is_conv == 0) {
            if (kv_copy > 0) {
                memcpy(p, src->k_cache[l], kv_copy); p += kv_copy;
                memcpy(p, src->v_cache[l], kv_copy); p += kv_copy;
            }
        } else if (M.layers[l].is_conv == 1) {
            memcpy(p, src->conv_state[l], conv1_sz); p += conv1_sz;
        } else if (M.layers[l].is_conv == 2) {
            memcpy(p, src->conv_state[l], conv2_sz); p += conv2_sz;
            memcpy(p, src->gdn_state[l],  gdn_sz);   p += gdn_sz;
        }
    }
    if (out_bytes) *out_bytes = need;
    return 0;
}

int tripi_v2_moe_slot_deserialize(int slot_id, const void *buf, size_t len, int *out_n_pos) {
    if (out_n_pos) *out_n_pos = 0;
    if (!M.active || M.loopres_active || !buf || len < 16u || slot_id < 0 || slot_id >= MOE_MAX_SLOTS) return -1;
    if (M.kv_ring_cap > 0) return -2;
    const uint8_t *p = (const uint8_t *)buf;
    int32_t hdr[4];
    memcpy(hdr, p, sizeof(hdr));
    p += sizeof(hdr);
    const int n_pos = hdr[0], nl = hdr[1], kv_type = hdr[2], H = hdr[3];
    const TriPiMoeSpec *s = &M.spec;
    if (n_pos < 0 || n_pos > s->tmax || nl != s->nl || kv_type != M.kv_type || H != s->H) return -3;
    size_t expect = moe_slot_blob_size_for_pos(n_pos);
    if (expect == 0 || len != expect) return -4;
    if (moe_slot_ensure_internal(slot_id, n_pos + 16, 0) != 0) return -5;

    V2MoeStateSlot *dst = &MOE_SLOTS[slot_id];
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, M.kv_type);
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz   = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float)) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)2 * H * sizeof(float);
    const size_t kv_copy  = (size_t)n_pos * kv_rb;

    for (int l = 0; l < nl; l++) {
        if (M.layers[l].is_conv == 0) {
            if (kv_copy > 0) {
                memcpy(dst->k_cache[l], p, kv_copy); p += kv_copy;
                memcpy(dst->v_cache[l], p, kv_copy); p += kv_copy;
            }
        } else if (M.layers[l].is_conv == 1) {
            memcpy(dst->conv_state[l], p, conv1_sz); p += conv1_sz;
        } else if (M.layers[l].is_conv == 2) {
            memcpy(dst->conv_state[l], p, conv2_sz); p += conv2_sz;
            memcpy(dst->gdn_state[l],  p, gdn_sz);   p += gdn_sz;
        }
    }
    dst->n_pos = n_pos;
    dst->gdn_spec_active = 0;
    dst->gdn_spec_written = 0;
    if (out_n_pos) *out_n_pos = n_pos;
    return 0;
}

static int moe_validate_batch_slots(int B, const int32_t *slot_ids) {
    return v2_validate_batch_slots(B, MOE_MAX_BATCH, MOE_MAX_SLOTS, slot_ids);
}

int tripi_v2_moe_batch_snapshot(int B, const int32_t *slot_ids) {
    if (!M.active || M.loopres_active || moe_validate_batch_slots(B, slot_ids) != 0) return -1;
    const TriPiMoeSpec *s = &M.spec;
    const int nl = s->nl, H = s->H;
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)2 * H * sizeof(float);
    for (int b = 0; b < B; b++) {
        int sid = slot_ids[b];
        if (moe_slot_ensure_internal(sid, MOE_SLOTS[sid].kv_cap, 1) != 0) return -2;
        V2MoeStateSlot *sl = &MOE_SLOTS[sid];
        for (int l = 0; l < nl; l++) {
            if (M.layers[l].is_conv == 1 && sl->conv_state[l] && sl->conv_snap[l]) {
                memcpy(sl->conv_snap[l], sl->conv_state[l], conv1_sz);
            } else if (M.layers[l].is_conv == 2 && sl->conv_state[l] && sl->conv_snap[l]) {
                memcpy(sl->conv_snap[l], sl->conv_state[l], conv2_sz);
            }
        }
        sl->gdn_spec_active = 1;
        sl->gdn_spec_written = 0;
    }
    return 0;
}

typedef struct {
    const TriPiMoeLayer *L;
    float               *S_base;
    int                  n, NK, NV, DK, DV, C;
    const float         *qkv, *alpha, *beta;
    _Atomic int          next_hv;
} V2MoeSlotGdnReplayCtx;

static void v2_moe_slot_gdn_replay_task(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    V2MoeSlotGdnReplayCtx *c = (V2MoeSlotGdnReplayCtx *)p;
    const TriPiMoeLayer *L = c->L;
    const int NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C, n = c->n;
    while (1) {
        int hv = atomic_fetch_add_explicit(&c->next_hv, 1, memory_order_relaxed);
        if (hv >= NV) break;
        const int hk = hv % NK;
        float *S = c->S_base + (size_t)hv * DK * DV;
        const float ssm_a = L->ssm_a[hv];
        const float dt_b  = L->ssm_dt_bias[hv];
        for (int t = 0; t < n; t++) {
            const float *k = c->qkv + (size_t)t * C + (size_t)(NK + hk) * DK;
            const float *v = c->qkv + (size_t)t * C + (size_t)(2 * NK) * DK + (size_t)hv * DV;
            float a_in = c->alpha[(size_t)t * NV + hv] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
            float decay = expf(ssm_a * sp);
            float beta = 1.0f / (1.0f + expf(-c->beta[(size_t)t * NV + hv]));
            float32x4_t vdec = vdupq_n_f32(decay);
            for (int r = 0; r < DV; r++) {
                float *Sr = S + (size_t)r * DK;
                float32x4_t sk = vdupq_n_f32(0.0f);
                for (int j = 0; j < DK; j += 4) sk = vfmaq_f32(sk, vld1q_f32(Sr + j), vld1q_f32(k + j));
                const float delta = (v[r] - decay * vaddvq_f32(sk)) * beta;
                const float32x4_t vd = vdupq_n_f32(delta);
                for (int j = 0; j < DK; j += 4) {
                    vst1q_f32(Sr + j, vfmaq_f32(vmulq_f32(vld1q_f32(Sr + j), vdec), vd, vld1q_f32(k + j)));
                }
            }
        }
    }
}

int tripi_v2_moe_batch_commit(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *n_accs, const int32_t *m_vers
) {
    if (!M.active || M.loopres_active || moe_validate_batch_slots(B, slot_ids) != 0 || !pos0s || !n_accs || !m_vers) return -1;
    const TriPiMoeSpec *s = &M.spec;
    const int nl = s->nl, H = s->H;
    const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = (NV > 0) ? (2 * NK * DK + NV * DV) : 0;
    const size_t conv2_sz = (NV > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)2 * H * sizeof(float);

    for (int b = 0; b < B; b++) {
        V2MoeStateSlot *sl = &MOE_SLOTS[slot_ids[b]];
        if (!sl->allocated) return -2;
        const int n_acc = n_accs[b], m_ver = m_vers[b];
        if (n_acc >= m_ver) {
            if (sl->gdn_spec_active && sl->gdn_spec_written && sl->gdn_snap) {
                for (int l = 0; l < nl; l++) {
                    if (M.layers[l].is_conv == 2 && sl->gdn_state[l] && sl->gdn_snap[l]) {
                        float *tmp = sl->gdn_state[l];
                        sl->gdn_state[l] = sl->gdn_snap[l];
                        sl->gdn_snap[l] = tmp;
                    }
                }
            }
        } else if (sl->has_spec) {
            for (int l = 0; l < nl; l++) {
                const TriPiMoeLayer *L = &M.layers[l];
                if (L->is_conv == 1 && sl->conv_state[l] && sl->conv_snap[l]) {
                    memcpy(sl->conv_state[l], sl->conv_snap[l], conv1_sz);
                    if (n_acc > 0 && sl->spec_conv_in[l]) {
                        float *st0 = sl->conv_state[l];
                        float *st1 = sl->conv_state[l] + H;
                        for (int t = 0; t < n_acc; t++) {
                            const float *bcg = sl->spec_conv_in[l] + (size_t)t * (3 * H);
                            const float *bv = bcg, *gv = bcg + 2 * H;
                            for (int d = 0; d < H; d += 4) {
                                float32x4_t u2 = vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d));
                                vst1q_f32(st0 + d, vld1q_f32(st1 + d));
                                vst1q_f32(st1 + d, u2);
                            }
                        }
                    }
                } else if (L->is_conv == 2 && sl->conv_state[l] && sl->conv_snap[l]) {
                    memcpy(sl->conv_state[l], sl->conv_snap[l], conv2_sz);
                    if (n_acc > 0 && sl->spec_conv_in[l]) {
                        const int keep = s->gdn_dconv - 1;
                        if (n_acc >= keep) {
                            memcpy(sl->conv_state[l],
                                   sl->spec_conv_in[l] + (size_t)(n_acc - keep) * gdn_c,
                                   (size_t)keep * gdn_c * sizeof(float));
                        } else {
                            memmove(sl->conv_state[l],
                                    sl->conv_state[l] + (size_t)n_acc * gdn_c,
                                    (size_t)(keep - n_acc) * gdn_c * sizeof(float));
                            memcpy(sl->conv_state[l] + (size_t)(keep - n_acc) * gdn_c,
                                   sl->spec_conv_in[l],
                                   (size_t)n_acc * gdn_c * sizeof(float));
                        }
                    }
                    if (n_acc > 0 && sl->gdn_state[l] && sl->spec_gdn_qkv[l]) {
                        V2MoeSlotGdnReplayCtx rc;
                        rc.L = L; rc.S_base = sl->gdn_state[l];
                        rc.n = n_acc; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
                        rc.qkv = sl->spec_gdn_qkv[l];
                        rc.alpha = sl->spec_gdn_alpha[l];
                        rc.beta = sl->spec_gdn_beta[l];
                        atomic_store(&rc.next_hv, 0);
                        v2_parallel(v2_moe_slot_gdn_replay_task, &rc);
                    }
                }
            }
        }
        sl->n_pos = pos0s[b] + n_acc;
        sl->gdn_spec_active = 0;
        sl->gdn_spec_written = 0;
    }
    return 0;
}

static void moe_batch_attn_and_ffn_norm(
    int l, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *offs, int total_n, int is_verify
) {
    const TriPiMoeSpec *s = &M.spec;
    const TriPiMoeLayer *L = &M.layers[l];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const uint32_t lmask = v2_hdmd_layer_mask(l);

    if (s->pre_attn_router) {
        memcpy(M.router_in, M.x_buf, (size_t)total_n * H * sizeof(float));
    }
    for (int t = 0; t < total_n; t++) {
        v2_rmsnorm(M.x_buf + (size_t)t * H, L->attn_norm, H, s->eps, M.h_buf + (size_t)t * H);
    }

    if (L->is_conv == 1) {
        const uint8_t *wi = (total_n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      ti = (total_n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wo = (total_n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to = (total_n > 1 && L->wo_pf) ? L->to_pf : L->to;
        v2_linear_batch(wi, ti, 3 * H, H, total_n, M.h_buf, M.conv_in, 3 * H);
        const float *w0 = L->conv_w, *w1 = L->conv_w + H, *w2 = L->conv_w + 2 * H;
        for (int b = 0; b < B; b++) {
            V2MoeStateSlot *sl = &MOE_SLOTS[slot_ids[b]];
            const int off = offs[b], nb = lens[b], pos0 = pos0s[b];
            if (pos0 == 0) memset(sl->conv_state[l], 0, (size_t)2 * H * sizeof(float));
            if (is_verify && sl->has_spec && sl->spec_conv_in[l]) {
                memcpy(sl->spec_conv_in[l], M.conv_in + (size_t)off * (3 * H), (size_t)nb * 3 * H * sizeof(float));
            }
            float *st0 = sl->conv_state[l], *st1 = sl->conv_state[l] + H;
            for (int t = 0; t < nb; t++) {
                const float *bcg = M.conv_in + (size_t)(off + t) * (3 * H);
                const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
                float *dst = M.conv_mid + (size_t)(off + t) * H;
                for (int d = 0; d < H; d += 4) {
                    float32x4_t u2 = vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d));
                    float32x4_t u0 = vld1q_f32(st0 + d), u1 = vld1q_f32(st1 + d);
                    float32x4_t v = vfmaq_f32(vfmaq_f32(vmulq_f32(u0, vld1q_f32(w0 + d)), u1, vld1q_f32(w1 + d)), u2, vld1q_f32(w2 + d));
                    vst1q_f32(dst + d, vmulq_f32(vld1q_f32(cv + d), v));
                    vst1q_f32(st0 + d, u1);
                    vst1q_f32(st1 + d, u2);
                }
            }
        }
        v2_linear_batch(wo, to, H, H, total_n, M.conv_mid, M.o_buf, H);
    } else if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        const uint8_t *wqkv = (total_n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tqkv = (total_n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wz   = (total_n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tz   = (total_n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wo   = (total_n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to   = (total_n > 1 && L->wo_pf) ? L->to_pf : L->to;
        const float *h_rot = M.h_buf;
        if (lmask & (TRIPI_HDMD_WQ | TRIPI_HDMD_WK)) {
            v2_hdmd_transform_batch(M.h_buf, M.hdmd_buf, total_n, H, 0, 0, 0);
            h_rot = M.hdmd_buf;
        }
        v2_linear_batch(wqkv, tqkv, gdn_c, H, total_n, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, M.gdn_qkv, gdn_c);
        v2_linear_batch(wz,   tz,   gdn_z, H, total_n, (lmask & TRIPI_HDMD_WK) ? h_rot : M.h_buf, M.gdn_z,   gdn_z);
        v2_linear_batch(L->ssm_alpha_w, L->t_alpha, NV, H, total_n, M.h_buf, M.gdn_alpha, NV);
        v2_linear_batch(L->ssm_beta_w,  L->t_beta,  NV, H, total_n, M.h_buf, M.gdn_beta,  NV);

        for (int b = 0; b < B; b++) {
            V2MoeStateSlot *sl = &MOE_SLOTS[slot_ids[b]];
            const int off = offs[b], nb = lens[b], pos0 = pos0s[b];
            if (pos0 == 0) {
                memset(sl->conv_state[l], 0, (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float));
                memset(sl->gdn_state[l],  0, (size_t)NV * DK * DV * sizeof(float));
            }
            float *qkv_b   = M.gdn_qkv   + (size_t)off * gdn_c;
            float *z_b     = M.gdn_z     + (size_t)off * gdn_z;
            float *alpha_b = M.gdn_alpha + (size_t)off * NV;
            float *beta_b  = M.gdn_beta  + (size_t)off * NV;
            float *out_b   = M.gdn_out   + (size_t)off * gdn_z;
            if (is_verify && sl->has_spec && sl->spec_conv_in[l]) {
                memcpy(sl->spec_conv_in[l], qkv_b, (size_t)nb * gdn_c * sizeof(float));
            }
            V2GdnConvCtx cc = { L->conv_w, sl->conv_state[l], qkv_b, nb, gdn_c };
            if (nb >= 4 && P.nt > 1) v2_parallel(v2_gdn_conv_silu_task, &cc);
            else                     v2_gdn_conv_silu_task(0, 1, &cc);

            for (int t = 0; t < nb; t++) {
                float *qt = qkv_b + (size_t)t * gdn_c;
                float *kt = qt + (size_t)NK * DK;
                for (int hk = 0; hk < NK; hk++) {
                    float *qh = qt + (size_t)hk * DK;
                    float *kh = kt + (size_t)hk * DK;
                    float32x4_t sq = vdupq_n_f32(0.0f), sk = vdupq_n_f32(0.0f);
                    for (int i = 0; i < DK; i += 4) {
                        float32x4_t vq = vld1q_f32(qh + i), vk = vld1q_f32(kh + i);
                        sq = vfmaq_f32(sq, vq, vq); sk = vfmaq_f32(sk, vk, vk);
                    }
                    float32x4_t iq = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sq) + s->eps));
                    float32x4_t ik = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sk) + s->eps));
                    for (int i = 0; i < DK; i += 4) {
                        vst1q_f32(qh + i, vmulq_f32(vld1q_f32(qh + i), iq));
                        vst1q_f32(kh + i, vmulq_f32(vld1q_f32(kh + i), ik));
                    }
                }
            }
            if (is_verify && sl->has_spec && sl->spec_gdn_qkv[l]) {
                memcpy(sl->spec_gdn_qkv[l],   qkv_b,   (size_t)nb * gdn_c * sizeof(float));
                memcpy(sl->spec_gdn_alpha[l], alpha_b, (size_t)nb * NV    * sizeof(float));
                memcpy(sl->spec_gdn_beta[l],  beta_b,  (size_t)nb * NV    * sizeof(float));
            }

            V2GdnRecCtx rc;
            rc.L = L; rc.layer = l; rc.n = nb; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
            rc.eps = s->eps; rc.qkv = qkv_b; rc.z_all = z_b;
            rc.alpha = alpha_b; rc.beta = beta_b; rc.kq_all = NULL; rc.out_all = out_b;
            rc.row_tile = v2_gdn_tile_rows();
            if (is_verify && sl->gdn_spec_active && sl->gdn_snap && sl->gdn_snap[l]) {
                rc.S_in  = sl->gdn_state[l];
                rc.S_out = sl->gdn_snap[l];
                sl->gdn_spec_written = 1;
            } else {
                rc.S_in  = sl->gdn_state[l];
                rc.S_out = sl->gdn_state[l];
            }
            atomic_store(&rc.next_hv, 0);
            v2_parallel(v2_gdn_recurrence_task, &rc);
        }

        const float *o_in = M.gdn_out;
        if (lmask & TRIPI_HDMD_WO) {
            const int rep = (M.hdmd_gdn_v_grouped && NK > 0 && NV > NK) ? (NV / NK) : 1;
            v2_hdmd_transform_batch(M.gdn_out, M.hdmd_buf, total_n, gdn_z, DV, NK, rep);
            o_in = M.hdmd_buf;
        }
        v2_linear_batch(wo, to, H, gdn_z, total_n, o_in, M.o_buf, H);
    } else {
        const uint8_t *wq = (total_n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tq = (total_n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wk = (total_n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tk = (total_n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wv = (total_n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
        const int      tv = (total_n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
        const uint8_t *wo = (total_n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to = (total_n > 1 && L->wo_pf) ? L->to_pf : L->to;
        const float *h_rot = M.h_buf;
        if (lmask & (TRIPI_HDMD_WQ | TRIPI_HDMD_WK | TRIPI_HDMD_WV)) {
            v2_hdmd_transform_batch(M.h_buf, M.hdmd_buf, total_n, H, 0, 0, 0);
            h_rot = M.hdmd_buf;
        }
        if (s->attn_q_gated == 2 && L->wattn_gate) {
            const uint8_t *wg_a = (total_n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (total_n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            v2_linear_batch(wq,   tq,   q_dim, H, total_n, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, M.q_buf, q_dim);
            v2_linear_batch(wg_a, tg_a, q_dim, H, total_n, M.h_buf, M.gdn_z, q_dim);
        } else if (s->attn_q_gated == 1) {
            v2_linear_batch(wq, tq, 2 * q_dim, H, total_n, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, M.qg_buf, 2 * q_dim);
            for (int t = 0; t < total_n; t++) {
                const float *qg = M.qg_buf + (size_t)t * (2 * q_dim);
                float *qt = M.q_buf + (size_t)t * q_dim;
                float *gt = M.gdn_z + (size_t)t * q_dim;
                for (int h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * HD, qg + (size_t)h * (2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * HD, qg + (size_t)h * (2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        } else {
            v2_linear_batch(wq, tq, q_dim, H, total_n, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, M.q_buf, q_dim);
        }
        v2_linear_batch(wk, tk, kv_dim, H, total_n, (lmask & TRIPI_HDMD_WK) ? h_rot : M.h_buf, M.k_buf, kv_dim);
        v2_linear_batch(wv, tv, kv_dim, H, total_n, (lmask & TRIPI_HDMD_WV) ? h_rot : M.h_buf, M.v_buf, kv_dim);

        const float *rc = (L->is_swa && M.rope_cos_swa) ? M.rope_cos_swa : M.rope_cos;
        const float *rs = (L->is_swa && M.rope_sin_swa) ? M.rope_sin_swa : M.rope_sin;
        const int eff_win   = L->is_swa ? s->swa_window : M.kv_window;
        const int eff_sinks = L->is_swa ? 0 : M.kv_sinks;
        const int rcap      = L->is_swa ? 0 : M.kv_ring_cap;
        const int rsinks    = L->is_swa ? 0 : M.kv_ring_sinks;
        for (int b = 0; b < B; b++) {
            V2MoeStateSlot *sl = &MOE_SLOTS[slot_ids[b]];
            const int off = offs[b], nb = lens[b], pos0 = pos0s[b];
            for (int t = 0; t < nb; t++) {
                float *qt = M.q_buf + (size_t)(off + t) * q_dim;
                float *kt = M.k_buf + (size_t)(off + t) * kv_dim;
                float *vt = M.v_buf + (size_t)(off + t) * kv_dim;
                if (L->q_norm) for (int h = 0; h < NH;  h++) v2_rmsnorm(qt + h * HD, L->q_norm, HD, s->eps, qt + h * HD);
                if (L->k_norm) for (int h = 0; h < NKV; h++) v2_rmsnorm(kt + h * HD, L->k_norm, HD, s->eps, kt + h * HD);
                if (L->use_rope) {
                    v2_rope_apply_partial(qt, NH,  HD, s->rope_dim, pos0 + t, s->rope_type, rc, rs);
                    v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + t, s->rope_type, rc, rs);
                }
                const int pk = v2_kv_phys_pos(pos0 + t, rcap, rsinks);
                v2_kv_store_row(sl->k_cache[l], sl->v_cache[l], pk, kt, vt, NKV, HD, M.kv_type);
            }
            V2AttnCtx ac = {
                M.q_buf + (size_t)off * q_dim, sl->k_cache[l], sl->v_cache[l],
                M.attn_buf + (size_t)off * q_dim,
                NH, NKV, HD, nb, pos0, eff_win, 1.0f / sqrtf((float)HD), eff_sinks, 0, 0, NULL, 0,
                M.kv_type, rcap, rsinks
            };
            v2_run_attn(&ac);
        }
        if (s->attn_q_gated) {
            const float32x4_t one = vdupq_n_f32(1.0f);
            const int tot = total_n * q_dim;
            for (int i = 0; i < tot; i += 4) {
                float32x4_t g = vld1q_f32(M.gdn_z + i);
                float32x4_t sig = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
                vst1q_f32(M.attn_buf + i, vmulq_f32(vld1q_f32(M.attn_buf + i), sig));
            }
        }
        const float *o_in = M.attn_buf;
        if (lmask & TRIPI_HDMD_WO) {
            v2_hdmd_transform_batch(M.attn_buf, M.hdmd_buf, total_n, q_dim, 0, 0, 0);
            o_in = M.hdmd_buf;
        }
        v2_linear_batch(wo, to, H, q_dim, total_n, o_in, M.o_buf, H);
    }

    // Residual + Post-attention FFN RMSNorm
    for (int i = 0; i < total_n * H; i += 4) {
        vst1q_f32(M.x_buf + i, vaddq_f32(vld1q_f32(M.x_buf + i), vld1q_f32(M.o_buf + i)));
    }
    for (int t = 0; t < total_n; t++) {
        v2_rmsnorm(M.x_buf + (size_t)t * H, L->ffn_norm, H, s->eps, M.h_buf + (size_t)t * H);
    }
}

int tripi_v2_moe_batch_begin(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify
) {
    if (!M.active || moe_validate_batch_slots(B, slot_ids) != 0 || !pos0s || !lens || !flat_ids) return -1;
    if (M.loopres_active || M_STREAM_STORE != NULL) {
        M_STREAM_LAST_ERR = -7;
        return -7;
    }
    const TriPiMoeSpec *s = &M.spec;
    const int H = s->H;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    int total_n = 0;
    for (int b = 0; b < B; b++) {
        if (pos0s[b] < 0 || lens[b] <= 0 || pos0s[b] + lens[b] > s->tmax) return -2;
        if (is_verify && lens[b] > 16) return -3;
        int cap_req = pos0s[b] + lens[b] + 16;
        if (cap_req > s->tmax) cap_req = s->tmax;
        if (moe_slot_ensure_internal(slot_ids[b], cap_req, is_verify ? 1 : 0) != 0) return -4;
        total_n += lens[b];
    }
    if (total_n <= 0 || total_n > M.max_pf) return -5;
    const int inv_emb = (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_EMBD));
    for (int t = 0; t < total_n; t++) {
        float *xt = M.x_buf + (size_t)t * H;
        tripi_dequant_row(s->tok_embd + (size_t)flat_ids[t] * emb_rb, s->tok_embd_type, H, xt);
        if (inv_emb) v2_hdmd_inverse_row(xt, H);
        if (s->embd_rms_norm) v2_rmsnorm(xt, NULL, H, s->eps, xt);
    }
    M.prof.calls++;
    M.prof.tokens_exec += (uint64_t)total_n;
    return total_n;
}

void tripi_v2_moe_batch_attn_prep(
    int layer, int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    int is_verify, float *npu_hin_va
) {
    int32_t offs[MOE_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) offs[b + 1] = offs[b] + lens[b];
    const int total_n = offs[B];
    moe_batch_attn_and_ffn_norm(layer, B, slot_ids, pos0s, lens, offs, total_n, is_verify);
    if (npu_hin_va) {
        const int H = M.spec.H;
        const size_t bytes = (size_t)total_n * (size_t)H * sizeof(float);
        memcpy(npu_hin_va, M.h_buf, bytes);
        if (v2_npu_nc_maint_enabled()) {
            uintptr_t a = (uintptr_t)npu_hin_va & ~(uintptr_t)63;
            uintptr_t end = ((uintptr_t)npu_hin_va + bytes + 63u) & ~(uintptr_t)63;
            for (uintptr_t p0 = a; p0 < end; p0 += 64u) __asm__ volatile("dc cvac, %0" :: "r"(p0) : "memory");
            __asm__ volatile("dsb sy" ::: "memory");
        }
    }
}

void tripi_v2_moe_batch_end(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    int is_verify, int emit_all_h, float *out_h_final_opt, int32_t *out_argmax_opt
) {
    const TriPiMoeSpec *s = &M.spec;
    const int H = s->H;
    int32_t offs[MOE_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) offs[b + 1] = offs[b] + lens[b];
    const int total_n = offs[B];
    if (!is_verify) {
        for (int b = 0; b < B; b++) {
            MOE_SLOTS[slot_ids[b]].n_pos = pos0s[b] + lens[b];
        }
    }
    for (int t = 0; t < total_n; t++) {
        v2_rmsnorm(M.x_buf + (size_t)t * H, s->out_norm, H, s->eps, M.h_buf + (size_t)t * H);
    }
    if (out_h_final_opt) {
        if (!is_verify && !emit_all_h && !out_argmax_opt) {
            for (int b = 0; b < B; b++) {
                memcpy(out_h_final_opt + (size_t)b * H, M.h_buf + (size_t)(offs[b + 1] - 1) * H, (size_t)H * sizeof(float));
            }
        } else {
            memcpy(out_h_final_opt, M.h_buf, (size_t)total_n * H * sizeof(float));
        }
    }
    if (out_argmax_opt) {
        const float *h_in = M.h_buf;
        if (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_OUTPUT)) {
            v2_hdmd_transform_batch(M.h_buf, M.hdmd_buf, total_n, H, 0, 0, 0);
            h_in = M.hdmd_buf;
        }
        v2_run_head_batch_argmax(s->output_w, s->output_type, s->vocab, H, h_in, total_n, out_argmax_opt);
    }
}

int tripi_v2_moe_batch_forward(
    int B, const int32_t *slot_ids, const int32_t *pos0s, const int32_t *lens,
    const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax_opt, float *out_h_final_opt
) {
    if (!M.active || moe_validate_batch_slots(B, slot_ids) != 0 || !pos0s || !lens || !flat_ids) return -1;
    if (M.loopres_active) {
        M_STREAM_LAST_ERR = -7;
        return -7;
    }
    if (M_STREAM_STORE != NULL) {
        M_STREAM_LAST_ERR = -7;
        return -7;
    }
    const TriPiMoeSpec *s = &M.spec;
    for (int l = 0; l < s->nl; l++) {
        if (!M.layers[l].is_dense_ffn && s->NE > 0 &&
            (!M.layers[l].wgate_exps || !M.layers[l].wup_exps || !M.layers[l].wdown_exps)) {
            M_STREAM_LAST_ERR = -7;
            return -7;
        }
    }
    const int H = s->H;
    const int TOPK = v2_active_topk();

    int32_t offs[MOE_MAX_BATCH + 1];
    offs[0] = 0;
    for (int b = 0; b < B; b++) offs[b + 1] = offs[b] + lens[b];

    const int total_n = tripi_v2_moe_batch_begin(B, slot_ids, pos0s, lens, flat_ids, is_verify);
    if (total_n < 0) return total_n;

    int32_t *top_ids = (TOPK > 0) ? M.batch_top_ids : NULL;
    float   *top_wts = (TOPK > 0) ? M.batch_top_wts : NULL;
    if (TOPK > 0 && (!top_ids || !top_wts || total_n * TOPK > M.max_pf * 32)) return -6;

    for (int l = 0; l < s->nl; l++) {
        const TriPiMoeLayer *L = &M.layers[l];
        const uint32_t lmask = v2_hdmd_layer_mask(l);

        moe_batch_attn_and_ffn_norm(l, B, slot_ids, pos0s, lens, offs, total_n, is_verify);

        // Batched FFN (Dense or MoE + Shared Expert) across ALL total_n tokens!
        if (L->is_dense_ffn) {
            const int dff = L->ff_exp;
            const uint8_t *wg = (total_n > 1 && L->wgate_pf_exps) ? L->wgate_pf_exps : L->wgate_exps;
            const int      tg = (total_n > 1 && L->wgate_pf_exps) ? L->tgate_pf      : L->tgate;
            const uint8_t *wu = (total_n > 1 && L->wup_pf_exps)   ? L->wup_pf_exps   : L->wup_exps;
            const int      tu = (total_n > 1 && L->wup_pf_exps)   ? L->tup_pf        : L->tup;
            const uint8_t *wd = (total_n > 1 && L->wdown_pf_exps) ? L->wdown_pf_exps : L->wdown_exps;
            const int      td = (total_n > 1 && L->wdown_pf_exps) ? L->tdown_pf      : L->tdown;
            const float *h_rot = M.h_buf;
            if (lmask & (TRIPI_HDMD_GATE | TRIPI_HDMD_UP)) {
                v2_hdmd_transform_batch(M.h_buf, M.hdmd_buf, total_n, H, 0, 0, 0);
                h_rot = M.hdmd_buf;
            }
            v2_linear_batch(wg, tg, dff, H, total_n, (lmask & TRIPI_HDMD_GATE) ? h_rot : M.h_buf, M.dense_gate, dff);
            v2_linear_batch(wu, tu, dff, H, total_n, (lmask & TRIPI_HDMD_UP)   ? h_rot : M.h_buf, M.dense_up,   dff);
            V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, total_n, dff, 0 };
            if (total_n == 1) v2_swiglu_task(0, 1, &sc);
            else              v2_parallel(v2_swiglu_task, &sc);
            if (lmask & TRIPI_HDMD_DOWN) {
                v2_hdmd_transform_batch(M.dense_gate, M.dense_gate, total_n, dff, 0, 0, 0);
            }
            v2_linear_batch(wd, td, H, dff, total_n, M.dense_gate, M.o_buf, H);
            for (int i = 0; i < total_n * H; i += 4) {
                vst1q_f32(M.x_buf + i, vaddq_f32(vld1q_f32(M.x_buf + i), vld1q_f32(M.o_buf + i)));
            }
            continue;
        }

        v2_moe_route_tokens(L, s->pre_attn_router ? M.router_in : M.h_buf, total_n, top_ids, top_wts);
        if (total_n == 1) {
            if (L->tgate == TRIPI_GGML_IQ4_NL || L->tup == TRIPI_GGML_IQ4_NL) {
                tripi_quant_row_q8_0(M.h_buf, H, A_BUF.q80[0]);
            }
            if (L->tgate != TRIPI_GGML_IQ4_NL || L->tup != TRIPI_GGML_IQ4_NL) {
                tripi_quant_row_q8_k(M.h_buf, H, A_BUF.q8k);
            }
            {
                const int need_ff = (L->ff_exp > M.sm_max_ff) ? L->ff_exp : ((M.sm_max_ff > 4096) ? M.sm_max_ff : 4096);
                if (!g_cur_moe_ctx->mid_f32_buf || !g_cur_moe_ctx->mid_q8k_buf || !g_cur_moe_ctx->mid_q80_buf ||
                    g_cur_moe_ctx->mid_cap_ff < need_ff) {
                    const int q8k_st = (need_ff + 255) / 256;
                    const int q80_st = (need_ff + 31) / 32;
                    float         *nf = (float         *)v2_aligned_alloc(32u * (size_t)need_ff * sizeof(float));
                    TriPiQ8KBlock *nk = (TriPiQ8KBlock *)v2_aligned_alloc(32u * (size_t)q8k_st  * sizeof(TriPiQ8KBlock));
                    TriPiQ80Block *n0 = (TriPiQ80Block *)v2_aligned_alloc(32u * (size_t)q80_st  * sizeof(TriPiQ80Block));
                    if (!nf || !nk || !n0) {
                        free(nf); free(nk); free(n0);
                        M_STREAM_LAST_ERR = -1;
                        return -1;
                    }
                    free(g_cur_moe_ctx->mid_f32_buf);
                    free(g_cur_moe_ctx->mid_q8k_buf);
                    free(g_cur_moe_ctx->mid_q80_buf);
                    g_cur_moe_ctx->mid_f32_buf = nf;
                    g_cur_moe_ctx->mid_q8k_buf = nk;
                    g_cur_moe_ctx->mid_q80_buf = n0;
                    g_cur_moe_ctx->mid_cap_ff     = need_ff;
                    g_cur_moe_ctx->mid_q8k_stride = q8k_st;
                    g_cur_moe_ctx->mid_q80_stride = q80_st;
                }
            }
            float *mid_f32_buf = g_cur_moe_ctx->mid_f32_buf;
            TriPiQ8KBlock *mid_q8k_buf = g_cur_moe_ctx->mid_q8k_buf;
            TriPiQ80Block *mid_q80_buf = g_cur_moe_ctx->mid_q80_buf;
            V2MoeM1Ctx mc;
            memset(&mc, 0, sizeof(mc));
            mc.L = L; mc.top_ids = top_ids; mc.top_wts = top_wts; mc.n_exp = TOPK;
            mc.mid_f32 = mid_f32_buf; mc.mid_q8k = mid_q8k_buf; mc.mid_q80 = mid_q80_buf;
            mc.mid_q8k_stride = g_cur_moe_ctx->mid_q8k_stride;
            mc.mid_q80_stride = g_cur_moe_ctx->mid_q80_stride;
            mc.phase = 0; atomic_store(&mc.next_job, 0);
            v2_parallel(v2_moe_m1_task, &mc);
            {
                const int down_q80 = (L->tdown == TRIPI_GGML_IQ4_NL);
                const int qblk = down_q80 ? 32 : 256;
                if (!((L->ff_exp >= qblk) && ((L->ff_exp % qblk) == 0))) {
                    if (down_q80) {
                        for (int k = 0; k < TOPK; k++) {
                            tripi_quant_row_q8_0(mid_f32_buf + (size_t)k * L->ff_exp, L->ff_exp, mid_q80_buf + (size_t)k * mc.mid_q80_stride);
                        }
                    } else {
                        for (int k = 0; k < TOPK; k++) {
                            tripi_quant_row_q8_k(mid_f32_buf + (size_t)k * L->ff_exp, L->ff_exp, mid_q8k_buf + (size_t)k * mc.mid_q8k_stride);
                        }
                    }
                }
            }
            mc.phase = 1; atomic_store(&mc.next_job, 0);
            v2_parallel(v2_moe_m1_task, &mc);
            v2_moe_reduce_m1_acc(M.x_buf, M.thr_acc, TOPK, H);
        } else {
            memset(M.moe_out, 0, (size_t)total_n * H * sizeof(float));
            tripi_v2_moe_run_experts_batch(l, M.h_buf, total_n, top_ids, top_wts, 0, s->NE, M.moe_out);
            for (int i = 0; i < total_n * H; i += 4) {
                vst1q_f32(M.x_buf + i, vaddq_f32(vld1q_f32(M.x_buf + i), vld1q_f32(M.moe_out + i)));
            }
        }

        if (L->shexp_ff > 0) {
            const int sff = L->shexp_ff;
            const uint8_t *wg = (total_n > 1 && L->wshexp_gate_pf) ? L->wshexp_gate_pf : L->wshexp_gate;
            const int      tg = (total_n > 1 && L->wshexp_gate_pf) ? L->tshexp_gate_pf : L->tshexp_gate;
            const uint8_t *wu = (total_n > 1 && L->wshexp_up_pf)   ? L->wshexp_up_pf   : L->wshexp_up;
            const int      tu = (total_n > 1 && L->wshexp_up_pf)   ? L->tshexp_up_pf   : L->tshexp_up;
            const uint8_t *wd = (total_n > 1 && L->wshexp_down_pf) ? L->wshexp_down_pf : L->wshexp_down;
            const int      td = (total_n > 1 && L->wshexp_down_pf) ? L->tshexp_down_pf : L->tshexp_down;
            v2_linear_batch(wg, tg, sff, H,   total_n, M.h_buf,      M.dense_gate, sff);
            v2_linear_batch(wu, tu, sff, H,   total_n, M.h_buf,      M.dense_up,   sff);
            V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, total_n, sff, 0 };
            if (total_n == 1) v2_swiglu_task(0, 1, &sc);
            else              v2_parallel(v2_swiglu_task, &sc);
            v2_linear_batch(wd, td, H,   sff, total_n, M.dense_gate, M.o_buf,      H);
            for (int t = 0; t < total_n; t++) {
                const float *ht = M.h_buf + (size_t)t * H;
                float sg = 1.0f;
                if (L->shexp_gate_inp) {
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    for (int i = 0; i < H; i += 8) {
                        a0 = vfmaq_f32(a0, vld1q_f32(ht + i),     vld1q_f32(L->shexp_gate_inp + i));
                        a1 = vfmaq_f32(a1, vld1q_f32(ht + i + 4), vld1q_f32(L->shexp_gate_inp + i + 4));
                    }
                    sg = 1.0f / (1.0f + expf(-vaddvq_f32(vaddq_f32(a0, a1))));
                }
                float32x4_t vsg = vdupq_n_f32(sg);
                float *xt = M.x_buf + (size_t)t * H;
                const float *ot = M.o_buf + (size_t)t * H;
                for (int i = 0; i < H; i += 4) {
                    vst1q_f32(xt + i, vfmaq_f32(vld1q_f32(xt + i), vld1q_f32(ot + i), vsg));
                }
            }
        }
    }

    tripi_v2_moe_batch_end(B, slot_ids, pos0s, lens, is_verify, 0, out_h_final_opt, out_argmax_opt);
    return 0;
}

void tripi_v2_moe_head_batch_logits_f16(const float *h_all, int M_tok, uint16_t *out_logits_f16) {
    if (!M.active || M_tok <= 0 || !h_all || !out_logits_f16) return;
    const TriPiMoeSpec *s = &M.spec;
    const float *h_in = h_all;
    if (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_OUTPUT)) {
        v2_hdmd_transform_batch(h_all, M.hdmd_buf, M_tok, s->H, 0, 0, 0);
        h_in = M.hdmd_buf;
    }
    v2_run_head_batch_logits_f16(s->output_w, s->output_type, s->vocab, s->H, h_in, M_tok, out_logits_f16);
}

void tripi_v2_moe_head_batch_argmax(const float *h_all, int M_tok, int32_t *out_ids) {
    if (!M.active || M_tok <= 0 || !h_all || !out_ids) return;
    const TriPiMoeSpec *s = &M.spec;
    const float *h_in = h_all;
    if (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_OUTPUT)) {
        v2_hdmd_transform_batch(h_all, M.hdmd_buf, M_tok, s->H, 0, 0, 0);
        h_in = M.hdmd_buf;
    }
    v2_run_head_batch_argmax(s->output_w, s->output_type, s->vocab, s->H, h_in, M_tok, out_ids);
}
