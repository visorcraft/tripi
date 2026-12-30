/*
 * tripi_backend_bind.c - Centralized, compile-time-checked typed internal
 *                        binding for optional in-tree hardware/service DSOs (R4b)
 *                        and hardened TLS-bound context management (S2).
 */
#define _GNU_SOURCE
#define TRIPI_BACKEND_BIND_IMPL 1
#include "tripi_backend_bind.h"
#include "tripi_device_lease.h"
#include "tripi_paths.h"

#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

static pthread_mutex_t g_bind_dl_mu = PTHREAD_MUTEX_INITIALIZER;

static void bind_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "unknown error");
}

static void bind_dso_fault_bridge(uint32_t dom_mask, int reason, const char *detail) {
    if (tripi_dev_lease_quarantine) {
        tripi_dev_lease_quarantine(dom_mask, (TriPiDevFaultReason)reason, detail);
    }
}

uint32_t tripi_backend_bind_abi_version(void) {
    return TRIPI_BACKEND_BIND_ABI_VERSION;
}

/* Runtime ABI version handshake: if require_sym is true, the DSO MUST export
 * <abi_sym> and its major version must match expected_ver >> 16. */
static int bind_check_dso_abi_ex(void *dl, const char *dso_name, const char *abi_sym,
                                 uint32_t expected_ver, bool require_sym,
                                 uint32_t *out_ver, char *err, size_t err_cap) {
    typedef uint32_t (*fn_abi_ver_t)(void);
    fn_abi_ver_t fn = NULL;
    void *raw = dlsym(dl, abi_sym);
    memcpy(&fn, &raw, sizeof(fn));
    if (!fn) {
        if (require_sym) {
            if (err && err_cap > 0) {
                snprintf(err, err_cap, "%s missing required %s (expected ABI 0x%08x)",
                         dso_name, abi_sym, expected_ver);
            }
            return -1;
        }
        if (out_ver) *out_ver = expected_ver;
        return 0;
    }
    uint32_t got = fn();
    if (out_ver) *out_ver = got;
    if ((got >> 16) != (expected_ver >> 16)) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "%s ABI mismatch (got=0x%08x expected=0x%08x)",
                     dso_name, got, expected_ver);
        }
        return -1;
    }
    return 0;
}

static int bind_check_dso_abi(void *dl, const char *dso_name, const char *abi_sym,
                              uint32_t *out_ver, char *err, size_t err_cap) {
    return bind_check_dso_abi_ex(dl, dso_name, abi_sym,
                                 TRIPI_BACKEND_BIND_ABI_VERSION, false,
                                 out_ver, err, err_cap);
}

/* Compile-time signature check: verifies (dst) has the exact type of &(sym)
 * declared in the public header, then resolves #sym via dlsym. */
#define TRIPI_BIND_SYM(dst, handle, sym) do { \
    (void)sizeof(1 ? (dst) : &(sym)); \
    void *_raw_p = dlsym((handle), #sym); \
    memcpy(&(dst), &_raw_p, sizeof(dst)); \
} while (0)

#define TRIPI_BIND_RAW(dst, handle, sym_name) do { \
    void *_raw_p = dlsym((handle), (sym_name)); \
    memcpy(&(dst), &_raw_p, sizeof(dst)); \
} while (0)

int tripi_bind_cix_ops(const char *lib_dir_opt, TriPiCixOps *out, char *err, size_t err_cap) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&g_bind_dl_mu);
    void *dl = tripi_dlopen_lib(lib_dir_opt, "libtripi_cix.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        const char *dle = dlerror();
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "libtripi_cix.so unavailable (%s)", dle ? dle : "dlopen failed");
        }
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    out->dl = dl;
    if (bind_check_dso_abi(dl, "libtripi_cix.so", "tripi_cix_abi_version",
                           &out->abi_version, err, err_cap) != 0) {
        memset(out, 0, sizeof(*out));
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    TRIPI_BIND_SYM(out->init_pool,               dl, tripi_init_pool);
    TRIPI_BIND_SYM(out->shutdown,                dl, tripi_shutdown);
    TRIPI_BIND_SYM(out->clean,                   dl, tripi_clean);
    TRIPI_BIND_SYM(out->inval,                   dl, tripi_inval);
    TRIPI_BIND_SYM(out->stage_q8_rows,           dl, tripi_stage_q8_rows);
    TRIPI_BIND_SYM(out->gather_aux_f32,          dl, tripi_gather_aux_f32);
    TRIPI_BIND_SYM(out->kv_rebase_rope_f16,      dl, tripi_kv_rebase_rope_f16);
    TRIPI_BIND_SYM(out->pack_i8mm4,              dl, tripi_pack_i8mm4);
    TRIPI_BIND_SYM(out->pack_q4_g128_gsq_from_q8,dl, tripi_pack_q4_g128_gsq_from_q8);
    TRIPI_BIND_SYM(out->head_init,               dl, tripi_head_init);
    TRIPI_BIND_SYM(out->head_init_fmt,           dl, tripi_head_init_fmt);
    TRIPI_BIND_SYM(out->head_init_q4_g32,        dl, tripi_head_init_q4_g32);
    TRIPI_BIND_SYM(out->head_init_q4_g128_3way,  dl, tripi_head_init_q4_g128_3way);
    TRIPI_BIND_SYM(out->head_init_prepacked,     dl, tripi_head_init_prepacked);
    TRIPI_BIND_SYM(out->head_launch,             dl, tripi_head_launch);
    TRIPI_BIND_SYM(out->head_wait,               dl, tripi_head_wait);
    TRIPI_BIND_SYM(out->gpu_chain_init,          dl, tripi_gpu_chain_init);
    TRIPI_BIND_SYM(out->gpu_chain_add_slot,      dl, tripi_gpu_chain_add_slot);
    TRIPI_BIND_SYM(out->chain_arm,               dl, tripi_chain_arm);
    TRIPI_BIND_SYM(out->chain_cancel,            dl, tripi_chain_cancel);
    TRIPI_BIND_SYM(out->chain_wait,              dl, tripi_chain_wait);
    TRIPI_BIND_SYM(out->dflash2_init_ex,         dl, tripi_dflash2_init_ex);
    TRIPI_BIND_SYM(out->dspark_init,             dl, tripi_dspark_init);
    TRIPI_BIND_SYM(out->dflash2_reset,           dl, tripi_dflash2_reset);
    TRIPI_BIND_SYM(out->dflash2_set_ctx_len,     dl, tripi_dflash2_set_ctx_len);
    TRIPI_BIND_SYM(out->dflash2_get_ctx_len,     dl, tripi_dflash2_get_ctx_len);
    TRIPI_BIND_SYM(out->dflash2_set_tier2,       dl, tripi_dflash2_set_tier2);
    TRIPI_BIND_SYM(out->dflash2_step,            dl, tripi_dflash2_step);
    TRIPI_BIND_SYM(out->dflash2_max_block_size,  dl, tripi_dflash2_max_block_size);
    TRIPI_BIND_SYM(out->zaya_draft_init,         dl, tripi_zaya_draft_init);
    TRIPI_BIND_SYM(out->zaya_draft_step,         dl, tripi_zaya_draft_step);
    TRIPI_BIND_SYM(out->zaya_draft_free,         dl, tripi_zaya_draft_free);
    TRIPI_BIND_SYM(out->dflash2_ctx_create,      dl, tripi_cix_dflash2_ctx_create);
    TRIPI_BIND_SYM(out->dflash2_ctx_bind,        dl, tripi_cix_dflash2_ctx_bind);
    TRIPI_BIND_SYM(out->dflash2_ctx_destroy,     dl, tripi_cix_dflash2_ctx_destroy);
    TRIPI_BIND_SYM(out->zaya_ctx_create,         dl, tripi_cix_zaya_ctx_create);
    TRIPI_BIND_SYM(out->zaya_ctx_bind,           dl, tripi_cix_zaya_ctx_bind);
    TRIPI_BIND_SYM(out->zaya_ctx_destroy,        dl, tripi_cix_zaya_ctx_destroy);
    TRIPI_BIND_SYM(out->q8_0_fp32_logits,        dl, tripi_q8_0_fp32_logits);
    TRIPI_BIND_SYM(out->q8_0_fp32_topk,          dl, tripi_q8_0_fp32_topk);
    TRIPI_BIND_SYM(out->q4_k_fp32_logits,        dl, tripi_q4_k_fp32_logits);
    TRIPI_BIND_SYM(out->q4_k_fp32_topk,          dl, tripi_q4_k_fp32_topk);
    TRIPI_BIND_SYM(out->q6_k_fp32_logits,        dl, tripi_q6_k_fp32_logits);
    TRIPI_BIND_SYM(out->q6_k_fp32_topk,          dl, tripi_q6_k_fp32_topk);
    TRIPI_BIND_SYM(out->gpu_anima_attn_init,     dl, tripi_gpu_anima_attn_init);
    TRIPI_BIND_SYM(out->gpu_anima_attn_run,      dl, tripi_gpu_anima_attn_run);
    TRIPI_BIND_SYM(out->gpu_anima_attn_submit,   dl, tripi_gpu_anima_attn_submit);
    TRIPI_BIND_SYM(out->gpu_anima_attn_wait,     dl, tripi_gpu_anima_attn_wait);
    TRIPI_BIND_SYM(out->gpu_anima_attn_free,     dl, tripi_gpu_anima_attn_free);
    TRIPI_BIND_SYM(out->gpu_shared_bank_init,           dl, tripi_gpu_shared_bank_init);
    TRIPI_BIND_SYM(out->gpu_shared_bank_init_owned,     dl, tripi_gpu_shared_bank_init_owned);
    TRIPI_BIND_SYM(out->gpu_shared_bank_set_layer,      dl, tripi_gpu_shared_bank_set_layer);
    TRIPI_BIND_SYM(out->gpu_shared_bank_set_layer_f32s, dl, tripi_gpu_shared_bank_set_layer_f32s);
    TRIPI_BIND_SYM(out->gpu_shared_bank_submit,         dl, tripi_gpu_shared_bank_submit);
    TRIPI_BIND_SYM(out->gpu_shared_bank_wait_add,       dl, tripi_gpu_shared_bank_wait_add);
    TRIPI_BIND_SYM(out->gpu_shared_bank_owner,          dl, tripi_gpu_shared_bank_owner);
    TRIPI_BIND_SYM(out->gpu_shared_bank_claim_owner,    dl, tripi_gpu_shared_bank_claim_owner);
    TRIPI_BIND_SYM(out->gpu_shared_bank_free_owned,     dl, tripi_gpu_shared_bank_free_owned);
    TRIPI_BIND_SYM(out->gpu_shared_bank_free,           dl, tripi_gpu_shared_bank_free);
    TRIPI_BIND_RAW(out->set_fault_callback,      dl, "tripi_cix_set_fault_callback");
    TRIPI_BIND_RAW(out->fault_mask,              dl, "tripi_cix_fault_mask");

    if (!out->init_pool || !out->head_launch || !out->head_wait) {
        bind_set_err(err, err_cap, "libtripi_cix.so missing core symbols");
        memset(out, 0, sizeof(*out));
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }

    if (out->set_fault_callback) {
        out->set_fault_callback(bind_dso_fault_bridge);
    }
    if (out->fault_mask && tripi_dev_lease_quarantine) {
        uint32_t latched = out->fault_mask();
        if (latched != 0u) {
            tripi_dev_lease_quarantine(latched, TRIPI_DEV_FAULT_HW_ERROR,
                                       "prior libtripi_cix GPU fault latched");
        }
    }
    pthread_mutex_unlock(&g_bind_dl_mu);
    return 0;
}

int tripi_bind_vision_ops(const char *lib_dir_opt, TriPiVisionOps *out, char *err, size_t err_cap) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&g_bind_dl_mu);
    void *dl = tripi_dlopen_lib(lib_dir_opt, "libtripi_vision.so", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        const char *dle = dlerror();
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "libtripi_vision.so unavailable (%s)", dle ? dle : "dlopen failed");
        }
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    out->dl = dl;
    if (bind_check_dso_abi_ex(dl, "libtripi_vision.so", "tripi_vision_abi_version",
                              TRIPI_VISION_ABI_VERSION, true,
                              &out->abi_version, err, err_cap) != 0) {
        memset(out, 0, sizeof(*out));
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    TRIPI_BIND_SYM(out->encode,        dl, tripi_vision_encode);
    TRIPI_BIND_SYM(out->gpu_attach_ex, dl, tripi_vision_gpu_attach_ex);
    TRIPI_BIND_SYM(out->gpu_detach,    dl, tripi_vision_gpu_detach);
    TRIPI_BIND_RAW(out->set_fault_callback, dl, "tripi_vision_set_fault_callback");
    TRIPI_BIND_RAW(out->gpu_is_faulted,     dl, "tripi_vision_gpu_is_faulted");
    if (!out->encode) {
        bind_set_err(err, err_cap, "libtripi_vision.so missing tripi_vision_encode");
        memset(out, 0, sizeof(*out));
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    if (out->set_fault_callback) {
        out->set_fault_callback(bind_dso_fault_bridge);
    }
    if (out->gpu_is_faulted && out->gpu_is_faulted(NULL) != 0 && tripi_dev_lease_quarantine) {
        tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_GPU_VISION, TRIPI_DEV_FAULT_GPU_VISION_TIMEOUT,
                                   "prior libtripi_vision GPU fault latched");
    }
    pthread_mutex_unlock(&g_bind_dl_mu);
    return 0;
}

int tripi_bind_vpu_ops(const char *lib_dir_opt, TriPiVpuOps *out, char *err, size_t err_cap) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&g_bind_dl_mu);
    void *dl = tripi_dlopen_lib(lib_dir_opt, "libtripi_vpu.so", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        const char *dle = dlerror();
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "libtripi_vpu.so unavailable (%s)", dle ? dle : "dlopen failed");
        }
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    out->dl = dl;
    if (bind_check_dso_abi(dl, "libtripi_vpu.so", "tripi_vpu_abi_version",
                           &out->abi_version, err, err_cap) != 0) {
        memset(out, 0, sizeof(*out));
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    TRIPI_BIND_SYM(out->open,              dl, tripi_vpu_open);
    TRIPI_BIND_SYM(out->close,             dl, tripi_vpu_close);
    TRIPI_BIND_SYM(out->decode_ex,         dl, tripi_vpu_decode_ex);
    TRIPI_BIND_SYM(out->acquire_frame,     dl, tripi_vpu_acquire_frame);
    TRIPI_BIND_SYM(out->release_frame_gen, dl, tripi_vpu_release_frame_gen);
    TRIPI_BIND_SYM(out->frame_to_chw_f32,  dl, tripi_vpu_frame_to_chw_f32);
    TRIPI_BIND_SYM(out->rgb8_to_chw_f32,   dl, tripi_rgb8_to_chw_f32);
    if (!out->open || !out->close || !out->decode_ex) {
        bind_set_err(err, err_cap, "libtripi_vpu.so missing core VPU symbols");
        memset(out, 0, sizeof(*out));
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    pthread_mutex_unlock(&g_bind_dl_mu);
    return 0;
}

int tripi_bind_recall_ops(const char *lib_dir_opt, TriPiRecallOps *out, char *err, size_t err_cap) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&g_bind_dl_mu);
    void *dl = tripi_dlopen_lib(lib_dir_opt, "libtripi_recall.so", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        const char *dle = dlerror();
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "libtripi_recall.so unavailable (%s)", dle ? dle : "dlopen failed");
        }
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    out->dl = dl;
    if (bind_check_dso_abi(dl, "libtripi_recall.so", "tripi_recall_abi_version",
                           &out->abi_version, err, err_cap) != 0) {
        memset(out, 0, sizeof(*out));
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    TRIPI_BIND_RAW(out->init,           dl, "tripi_recall_init");
    TRIPI_BIND_RAW(out->free_idx,       dl, "tripi_recall_free");
    TRIPI_BIND_RAW(out->bulk_load_flat, dl, "tripi_recall_bulk_load_flat");
    TRIPI_BIND_RAW(out->query_flat_ex,  dl, "tripi_recall_query_flat_ex");
    TRIPI_BIND_RAW(out->result_free,    dl, "tripi_recall_result_free");
    TRIPI_BIND_RAW(out->export_df,      dl, "tripi_recall_export_df");
    TRIPI_BIND_RAW(out->import_df,      dl, "tripi_recall_import_df");
    TRIPI_BIND_RAW(out->stats_create,        dl, "tripi_stats_create");
    TRIPI_BIND_RAW(out->stats_create_scoped, dl, "tripi_stats_create_scoped");
    TRIPI_BIND_RAW(out->stats_reset,         dl, "tripi_stats_reset");
    TRIPI_BIND_RAW(out->stats_free,          dl, "tripi_stats_free");
    TRIPI_BIND_RAW(out->stats_ingest_utf8,   dl, "tripi_stats_ingest_utf8");
    TRIPI_BIND_RAW(out->stats_import_counts, dl, "tripi_stats_import_counts");
    TRIPI_BIND_RAW(out->stats_term_count,    dl, "tripi_stats_term_count");
    TRIPI_BIND_RAW(out->stats_summary,       dl, "tripi_stats_summary");
    TRIPI_BIND_RAW(out->stats_result_free,   dl, "tripi_stats_result_free");
    TRIPI_BIND_RAW(out->stats_top_terms,     dl, "tripi_stats_top_terms");
    TRIPI_BIND_RAW(out->ctx_has_bm25,        dl, "tripi_recall_ctx_has_bm25");
    TRIPI_BIND_RAW(out->bulk_load_flat_v2,   dl, "tripi_recall_bulk_load_flat_v2");
    TRIPI_BIND_RAW(out->query_flat_v2,       dl, "tripi_recall_query_flat_v2");
    if (!out->init || !out->free_idx || !out->bulk_load_flat || !out->query_flat_ex || !out->result_free) {
        bind_set_err(err, err_cap, "libtripi_recall.so missing required symbols");
        memset(out, 0, sizeof(*out));
        pthread_mutex_unlock(&g_bind_dl_mu);
        return -1;
    }
    pthread_mutex_unlock(&g_bind_dl_mu);
    return 0;
}

/* ============================================================================
 * S2: Hardened TLS-Bound Context Management & Ownership Checks
 * ============================================================================ */
#define TRIPI_CTX_LIVE_CAP 128

typedef struct {
    uint64_t          id;
    TriPiCtxKind      kind;
    TriPiBoundCtx    *handle;
    void             *raw_ctx;
    TriPiRawCtxBindFn raw_bind;
} CtxLiveEntry;

static pthread_mutex_t g_ctx_reg_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t        g_ctx_next_id = 1ULL;
static CtxLiveEntry    g_ctx_live[TRIPI_CTX_LIVE_CAP];

static _Thread_local uint64_t          g_tls_ctx_id[TRIPI_CTX_KIND_COUNT];
static _Thread_local void             *g_tls_ctx_raw[TRIPI_CTX_KIND_COUNT];
static _Thread_local TriPiRawCtxBindFn g_tls_ctx_bind_fn[TRIPI_CTX_KIND_COUNT];

static int ctx_live_find_locked(uint64_t id) {
    if (id == 0ULL) return -1;
    for (int i = 0; i < TRIPI_CTX_LIVE_CAP; i++) {
        if (g_ctx_live[i].id == id) return i;
    }
    return -1;
}

static int ctx_live_alloc_locked(void) {
    for (int i = 0; i < TRIPI_CTX_LIVE_CAP; i++) {
        if (g_ctx_live[i].id == 0ULL) return i;
    }
    return -1;
}

int tripi_ctx_handle_init(TriPiBoundCtx *h, TriPiCtxKind kind, void *raw_ctx,
                          TriPiRawCtxBindFn raw_bind) {
    if (!h || kind < 0 || kind >= TRIPI_CTX_KIND_COUNT || !raw_ctx || !raw_bind) {
        return -EINVAL;
    }
    memset(h, 0, sizeof(*h));
    pthread_mutex_lock(&g_ctx_reg_mu);
    int idx = ctx_live_alloc_locked();
    if (idx < 0) {
        pthread_mutex_unlock(&g_ctx_reg_mu);
        return -ENOMEM;
    }
    uint64_t id = g_ctx_next_id++;
    if (id == 0ULL) id = g_ctx_next_id++;

    h->kind     = kind;
    h->raw_ctx  = raw_ctx;
    h->raw_bind = raw_bind;
    h->ctx_id   = id;
    atomic_init(&h->state, TRIPI_CTX_STATE_ALIVE);
    atomic_init(&h->active_binds, 0);

    g_ctx_live[idx].id       = id;
    g_ctx_live[idx].kind     = kind;
    g_ctx_live[idx].handle   = h;
    g_ctx_live[idx].raw_ctx  = raw_ctx;
    g_ctx_live[idx].raw_bind = raw_bind;
    pthread_mutex_unlock(&g_ctx_reg_mu);
    return 0;
}

int tripi_ctx_handle_mark_destroying(TriPiBoundCtx *h) {
    if (!h) return -EINVAL;
    pthread_mutex_lock(&g_ctx_reg_mu);
    int st = atomic_load_explicit(&h->state, memory_order_acquire);
    if (st == TRIPI_CTX_STATE_UNINIT || st == TRIPI_CTX_STATE_DESTROYED) {
        pthread_mutex_unlock(&g_ctx_reg_mu);
        return 0;
    }
    atomic_store_explicit(&h->state, TRIPI_CTX_STATE_DESTROYING, memory_order_release);
    int idx = ctx_live_find_locked(h->ctx_id);
    if (idx >= 0) memset(&g_ctx_live[idx], 0, sizeof(g_ctx_live[idx]));
    pthread_mutex_unlock(&g_ctx_reg_mu);
    return 0;
}

int tripi_ctx_handle_destroy(TriPiBoundCtx *h) {
    if (!h) return -EINVAL;
    pthread_mutex_lock(&g_ctx_reg_mu);
    int st = atomic_load_explicit(&h->state, memory_order_acquire);
    if (st == TRIPI_CTX_STATE_UNINIT || st == TRIPI_CTX_STATE_DESTROYED) {
        pthread_mutex_unlock(&g_ctx_reg_mu);
        return 0;
    }
    atomic_store_explicit(&h->state, TRIPI_CTX_STATE_DESTROYING, memory_order_release);
    int idx = ctx_live_find_locked(h->ctx_id);
    if (idx >= 0) memset(&g_ctx_live[idx], 0, sizeof(g_ctx_live[idx]));

    int ab = atomic_load_explicit(&h->active_binds, memory_order_acquire);
    if (ab > 0) {
        pthread_mutex_unlock(&g_ctx_reg_mu);
        return -EBUSY;
    }

    if (h->kind >= 0 && h->kind < TRIPI_CTX_KIND_COUNT &&
        g_tls_ctx_id[h->kind] == h->ctx_id) {
        if (h->raw_bind) (void)h->raw_bind(NULL);
        g_tls_ctx_id[h->kind]      = 0ULL;
        g_tls_ctx_raw[h->kind]     = NULL;
        g_tls_ctx_bind_fn[h->kind] = NULL;
    }

    atomic_store_explicit(&h->state, TRIPI_CTX_STATE_DESTROYED, memory_order_release);
    h->raw_ctx  = NULL;
    h->raw_bind = NULL;
    h->ctx_id   = 0ULL;
    pthread_mutex_unlock(&g_ctx_reg_mu);
    return 0;
}

int tripi_ctx_bind_enter(TriPiBoundCtx *h, TriPiCtxBindGuard *guard) {
    if (!h || !guard) return -EINVAL;
    memset(guard, 0, sizeof(*guard));

    pthread_mutex_lock(&g_ctx_reg_mu);
    int st = atomic_load_explicit(&h->state, memory_order_acquire);
    if (st != TRIPI_CTX_STATE_ALIVE || h->ctx_id == 0ULL ||
        h->kind < 0 || h->kind >= TRIPI_CTX_KIND_COUNT || !h->raw_ctx || !h->raw_bind) {
        pthread_mutex_unlock(&g_ctx_reg_mu);
        return -ENOENT;
    }
    if (ctx_live_find_locked(h->ctx_id) < 0) {
        pthread_mutex_unlock(&g_ctx_reg_mu);
        return -ENOENT;
    }

    atomic_fetch_add_explicit(&h->active_binds, 1, memory_order_acq_rel);
    uint64_t prev_id = g_tls_ctx_id[h->kind];
    bool prev_was_dead_tracked = (prev_id != 0ULL && ctx_live_find_locked(prev_id) < 0);
    void *prev_raw = h->raw_bind(h->raw_ctx);
    g_tls_ctx_id[h->kind]      = h->ctx_id;
    g_tls_ctx_raw[h->kind]     = h->raw_ctx;
    g_tls_ctx_bind_fn[h->kind] = h->raw_bind;

    guard->target       = h;
    guard->target_id    = h->ctx_id;
    guard->kind         = h->kind;
    guard->prev_id      = prev_was_dead_tracked ? 0ULL : prev_id;
    guard->prev_raw     = prev_was_dead_tracked ? NULL : prev_raw;
    guard->owner_thread = pthread_self();
    guard->active       = true;
    pthread_mutex_unlock(&g_ctx_reg_mu);
    return 0;
}

int tripi_ctx_bind_leave(TriPiCtxBindGuard *guard) {
    if (!guard || !guard->active || !guard->target) return -EINVAL;
    if (!pthread_equal(pthread_self(), guard->owner_thread)) {
        return -EPERM;
    }

    pthread_mutex_lock(&g_ctx_reg_mu);
    TriPiBoundCtx *target = guard->target;
    TriPiCtxKind   kind   = guard->kind;
    TriPiRawCtxBindFn bind_fn = target->raw_bind;

    uint64_t restore_id  = 0ULL;
    void    *restore_raw = NULL;
    if (guard->prev_id != 0ULL) {
        int pidx = ctx_live_find_locked(guard->prev_id);
        if (pidx >= 0 && g_ctx_live[pidx].handle &&
            atomic_load_explicit(&g_ctx_live[pidx].handle->state, memory_order_acquire) == TRIPI_CTX_STATE_ALIVE) {
            restore_id  = g_ctx_live[pidx].id;
            restore_raw = g_ctx_live[pidx].raw_ctx;
            if (g_ctx_live[pidx].raw_bind) bind_fn = g_ctx_live[pidx].raw_bind;
        }
    } else if (guard->prev_raw != NULL &&
               (guard->prev_raw != target->raw_ctx ||
                atomic_load_explicit(&target->state, memory_order_acquire) == TRIPI_CTX_STATE_ALIVE)) {
        /* Preserve an unmanaged external raw binding (including target->raw_ctx if still alive). */
        restore_raw = guard->prev_raw;
    }

    if (bind_fn) (void)bind_fn(restore_raw);
    if (kind >= 0 && kind < TRIPI_CTX_KIND_COUNT) {
        g_tls_ctx_id[kind]      = restore_id;
        g_tls_ctx_raw[kind]     = restore_raw;
        g_tls_ctx_bind_fn[kind] = restore_id ? bind_fn : NULL;
    }

    int prev_ab = atomic_fetch_sub_explicit(&target->active_binds, 1, memory_order_acq_rel);
    if (prev_ab <= 0) {
        atomic_store_explicit(&target->active_binds, 0, memory_order_release);
    }
    guard->active = false;
    guard->target = NULL;
    pthread_mutex_unlock(&g_ctx_reg_mu);
    return 0;
}

int tripi_ctx_bind_persistent(TriPiBoundCtx *h) {
    if (!h) return -EINVAL;
    pthread_mutex_lock(&g_ctx_reg_mu);
    int st = atomic_load_explicit(&h->state, memory_order_acquire);
    if (st != TRIPI_CTX_STATE_ALIVE || h->ctx_id == 0ULL ||
        h->kind < 0 || h->kind >= TRIPI_CTX_KIND_COUNT || !h->raw_ctx || !h->raw_bind) {
        pthread_mutex_unlock(&g_ctx_reg_mu);
        return -ENOENT;
    }
    if (ctx_live_find_locked(h->ctx_id) < 0) {
        pthread_mutex_unlock(&g_ctx_reg_mu);
        return -ENOENT;
    }
    (void)h->raw_bind(h->raw_ctx);
    g_tls_ctx_id[h->kind]      = h->ctx_id;
    g_tls_ctx_raw[h->kind]     = h->raw_ctx;
    g_tls_ctx_bind_fn[h->kind] = h->raw_bind;
    pthread_mutex_unlock(&g_ctx_reg_mu);
    return 0;
}

int tripi_ctx_unbind_persistent(TriPiBoundCtx *h) {
    if (!h) return -EINVAL;
    if (h->kind < 0 || h->kind >= TRIPI_CTX_KIND_COUNT) return -EINVAL;
    pthread_mutex_lock(&g_ctx_reg_mu);
    if (h->ctx_id != 0ULL && g_tls_ctx_id[h->kind] == h->ctx_id) {
        if (h->raw_bind) (void)h->raw_bind(NULL);
        g_tls_ctx_id[h->kind]      = 0ULL;
        g_tls_ctx_raw[h->kind]     = NULL;
        g_tls_ctx_bind_fn[h->kind] = NULL;
    }
    pthread_mutex_unlock(&g_ctx_reg_mu);
    return 0;
}

bool tripi_ctx_is_bound_on_current_thread(const TriPiBoundCtx *h) {
    if (!h || h->kind < 0 || h->kind >= TRIPI_CTX_KIND_COUNT) return false;
    if (atomic_load_explicit(&((TriPiBoundCtx *)h)->state, memory_order_acquire) != TRIPI_CTX_STATE_ALIVE) {
        return false;
    }
    return (h->ctx_id != 0ULL && g_tls_ctx_id[h->kind] == h->ctx_id);
}

bool tripi_ctx_is_alive(const TriPiBoundCtx *h) {
    if (!h) return false;
    return atomic_load_explicit(&((TriPiBoundCtx *)h)->state, memory_order_acquire) == TRIPI_CTX_STATE_ALIVE;
}

int tripi_ctx_active_binds(const TriPiBoundCtx *h) {
    if (!h) return 0;
    return atomic_load_explicit(&((TriPiBoundCtx *)h)->active_binds, memory_order_acquire);
}

TriPiBoundCtx *tripi_ctx_current(TriPiCtxKind kind) {
    if (kind < 0 || kind >= TRIPI_CTX_KIND_COUNT) return NULL;
    uint64_t cid = g_tls_ctx_id[kind];
    if (cid == 0ULL) return NULL;
    pthread_mutex_lock(&g_ctx_reg_mu);
    int idx = ctx_live_find_locked(cid);
    TriPiBoundCtx *res = NULL;
    if (idx >= 0 && g_ctx_live[idx].handle &&
        atomic_load_explicit(&g_ctx_live[idx].handle->state, memory_order_acquire) == TRIPI_CTX_STATE_ALIVE) {
        res = g_ctx_live[idx].handle;
    } else {
        /* Scrub stale underlying raw TLS pointer so a destroyed context can never be restored! */
        if (g_tls_ctx_bind_fn[kind]) (void)g_tls_ctx_bind_fn[kind](NULL);
        g_tls_ctx_id[kind]      = 0ULL;
        g_tls_ctx_raw[kind]     = NULL;
        g_tls_ctx_bind_fn[kind] = NULL;
    }
    pthread_mutex_unlock(&g_ctx_reg_mu);
    return res;
}
