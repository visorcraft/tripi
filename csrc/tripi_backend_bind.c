/*
 * tripi_backend_bind.c - Centralized, compile-time-checked typed internal
 *                        binding for optional in-tree hardware/service DSOs (R4b).
 */
#define _GNU_SOURCE
#include "tripi_backend_bind.h"
#include "tripi_paths.h"

#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

static void bind_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "unknown error");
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
    void *dl = tripi_dlopen_lib(lib_dir_opt, "libtripi_cix.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "libtripi_cix.so unavailable (%s)", dlerror());
        }
        return -1;
    }
    out->dl = dl;
    if (bind_check_dso_abi(dl, "libtripi_cix.so", "tripi_cix_abi_version",
                           &out->abi_version, err, err_cap) != 0) {
        memset(out, 0, sizeof(*out));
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

    if (!out->init_pool || !out->head_launch || !out->head_wait) {
        bind_set_err(err, err_cap, "libtripi_cix.so missing core symbols");
        memset(out, 0, sizeof(*out));
        return -1;
    }
    return 0;
}

int tripi_bind_vision_ops(const char *lib_dir_opt, TriPiVisionOps *out, char *err, size_t err_cap) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    void *dl = tripi_dlopen_lib(lib_dir_opt, "libtripi_vision.so", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "libtripi_vision.so unavailable (%s)", dlerror());
        }
        return -1;
    }
    out->dl = dl;
    if (bind_check_dso_abi_ex(dl, "libtripi_vision.so", "tripi_vision_abi_version",
                              TRIPI_VISION_ABI_VERSION, true,
                              &out->abi_version, err, err_cap) != 0) {
        memset(out, 0, sizeof(*out));
        return -1;
    }
    TRIPI_BIND_SYM(out->encode,        dl, tripi_vision_encode);
    TRIPI_BIND_SYM(out->gpu_attach_ex, dl, tripi_vision_gpu_attach_ex);
    TRIPI_BIND_SYM(out->gpu_detach,    dl, tripi_vision_gpu_detach);
    if (!out->encode) {
        bind_set_err(err, err_cap, "libtripi_vision.so missing tripi_vision_encode");
        memset(out, 0, sizeof(*out));
        return -1;
    }
    return 0;
}

int tripi_bind_vpu_ops(const char *lib_dir_opt, TriPiVpuOps *out, char *err, size_t err_cap) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    void *dl = tripi_dlopen_lib(lib_dir_opt, "libtripi_vpu.so", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "libtripi_vpu.so unavailable (%s)", dlerror());
        }
        return -1;
    }
    out->dl = dl;
    if (bind_check_dso_abi(dl, "libtripi_vpu.so", "tripi_vpu_abi_version",
                           &out->abi_version, err, err_cap) != 0) {
        memset(out, 0, sizeof(*out));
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
        return -1;
    }
    return 0;
}

int tripi_bind_recall_ops(const char *lib_dir_opt, TriPiRecallOps *out, char *err, size_t err_cap) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    void *dl = tripi_dlopen_lib(lib_dir_opt, "libtripi_recall.so", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "libtripi_recall.so unavailable (%s)", dlerror());
        }
        return -1;
    }
    out->dl = dl;
    if (bind_check_dso_abi(dl, "libtripi_recall.so", "tripi_recall_abi_version",
                           &out->abi_version, err, err_cap) != 0) {
        memset(out, 0, sizeof(*out));
        return -1;
    }
    TRIPI_BIND_RAW(out->init,           dl, "tripi_recall_init");
    TRIPI_BIND_RAW(out->free_idx,       dl, "tripi_recall_free");
    TRIPI_BIND_RAW(out->bulk_load_flat, dl, "tripi_recall_bulk_load_flat");
    TRIPI_BIND_RAW(out->query_flat_ex,  dl, "tripi_recall_query_flat_ex");
    TRIPI_BIND_RAW(out->result_free,    dl, "tripi_recall_result_free");
    TRIPI_BIND_RAW(out->export_df,      dl, "tripi_recall_export_df");
    TRIPI_BIND_RAW(out->import_df,      dl, "tripi_recall_import_df");
    if (!out->init || !out->free_idx || !out->bulk_load_flat || !out->query_flat_ex || !out->result_free) {
        bind_set_err(err, err_cap, "libtripi_recall.so missing required symbols");
        memset(out, 0, sizeof(*out));
        return -1;
    }
    return 0;
}
