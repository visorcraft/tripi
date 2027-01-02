/*
 * tripi_engine_backend.c - Backend cache discovery, manifest validation,
 *                          NPU attachment/lazy init, and GPU LM head setup.
 */
#define _GNU_SOURCE
#include "tripi_backend_bind.h"
#include "tripi_engine_priv.h"
#include "tripi_hash.h"
#include "tripi_paths.h"
#include "tripi_json.h"

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static inline uint16_t eng_f32_to_f16_u16(float x) {
#if defined(__aarch64__) || defined(__arm__)
    __fp16 h = (__fp16)x;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
#else
    uint32_t f = 0;
    memcpy(&f, &x, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round = 1u << (shift - 1u);
        return (uint16_t)(sign | ((mant + round) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
#endif
}

bool tripi_eng_gpu_head_wants_q4(const TriPiGgufTensor *out_t, bool has_q4_fn) {
    if (!out_t || !has_q4_fn) return false;
    bool default_q4 = (out_t->ggml_type == 13 || out_t->ggml_type == 12 || out_t->ggml_type == 11 ||
                       out_t->ggml_type == 10 || out_t->ggml_type == 2  || out_t->ggml_type == 20 ||
                       out_t->ggml_type == 29 || out_t->ggml_type == 16 || out_t->ggml_type == 17);
    const char *fmt_env = getenv("TRIPI_GPU_HEAD_FMT");
    if (fmt_env && strcmp(fmt_env, "q8") == 0) return false;
    if (fmt_env && strcmp(fmt_env, "q4") == 0) return true;
    return default_q4;
}

int tripi_eng_init_gpu_head(TriPiEngine *eng, const TriPiGgufTensor *out_t, float frac) {
    if (!eng || !out_t || frac <= 0.0f) return 0;
    if (eng->unreserved_cpu_only ||
        eng->cfg.gpu_head_policy == TRIPI_POLICY_OFF ||
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_HEAD) == 0u) {
        return 0;
    }
    if (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_GPU_HEAD)) {
        fprintf(stderr, "tripi_engine: refusing GPU head init: GPU head is quarantined after prior timeout/fault\n");
        return -1;
    }
    double t_gh0 = tripi_eng_now_sec();
    int K = (int)out_t->dims[0];
    int V = (int)out_t->dims[1];
    int gpu_N = (frac >= 0.999f) ? ((V / 256) * 256) : (((int)((double)V * (double)frac) / 256) * 256);
    if (gpu_N <= 0 || gpu_N > V) return 0;

    char sdir_buf[1024];
    const char *sdir = tripi_resolve_spv_dir(eng->cfg.spv_dir, sdir_buf, sizeof(sdir_buf));
    if (!sdir) {
        fprintf(stderr, "tripi_engine: warning: SPIR-V shader dir unavailable, staying on CPU head\n");
        return -1;
    }
    TriPiCixOps cix;
    char bind_err[256] = {0};
    if (tripi_bind_cix_ops(NULL, &cix, bind_err, sizeof(bind_err)) != 0 ||
        !cix.head_init || !cix.head_launch || !cix.head_wait) {
        fprintf(stderr, "tripi_engine: warning: %s, staying on CPU head\n",
                bind_err[0] ? bind_err : "libtripi_cix.so unavailable");
        return -1;
    }

    void *dl = cix.dl;
    GpuHeadState *gh = &eng->gpu_head;
    gh->dl           = dl;
    gh->init_pool    = cix.init_pool;
    gh->shutdown     = cix.shutdown;
    gh->head_init    = cix.head_init;
    gh->head_init_q4 = cix.head_init_q4_g32;
    gh->head_launch  = cix.head_launch;
    gh->head_wait    = cix.head_wait;

    /* Choose Q4_g32 tail-vocab GPU head ([V - gpu_N .. V)) for sub-6-bit heads (Q5_K/Q4_K/Q3_K/Q2_K/IQ*)
     * so GPU uses 5.0 bpw (instead of 8.5 bpw Q8) while CPU preserves exact native precision on [0..V-gpu_N). */
    bool use_q4 = tripi_eng_gpu_head_wants_q4(out_t, gh->head_init_q4 != NULL);

    int32_t gpu_row_off = (use_q4 && gpu_N < V) ? (V - gpu_N) : 0;
    int32_t cpu_r0 = (gpu_row_off > 0) ? 0 : gpu_N;
    int32_t cpu_r1 = (gpu_row_off > 0) ? gpu_row_off : V;

    TriPiHeadSplit splits[13];
    memset(splits, 0, sizeof(splits));
    for (int m = 1; m <= 8; m++) {
        splits[m].gpu_row_off = (uint32_t)gpu_row_off;
        splits[m].gpu_N       = (uint32_t)gpu_N;
    }

    int rc = -1;
    if (use_q4) {
        int nb = K / 32;
        char hkind[31];
        snprintf(hkind, sizeof(hkind), "gpuh4_%d_%d", gpu_row_off, gpu_N);
        TriPiPackItemDesc hdesc[3];
        hdesc[0].key_hash   = tripi_pack_item_hash(0, out_t->ggml_type + 4000, gpu_N, K, 1, 4);
        hdesc[0].out_fmt    = 4; hdesc[0].reserved = 0;
        hdesc[0].data_bytes = (uint64_t)gpu_N * (uint64_t)K;
        hdesc[1].key_hash   = tripi_pack_item_hash(1, out_t->ggml_type + 4000, gpu_N, nb, 1, 1);
        hdesc[1].out_fmt    = 1; hdesc[1].reserved = 0;
        hdesc[1].data_bytes = (uint64_t)gpu_N * (uint64_t)nb * sizeof(uint16_t);
        hdesc[2].key_hash   = tripi_pack_item_hash(2, out_t->ggml_type + 4000, gpu_N, nb, 1, 2);
        hdesc[2].out_fmt    = 2; hdesc[2].reserved = 0;
        hdesc[2].data_bytes = (uint64_t)gpu_N * (uint64_t)nb * sizeof(uint16_t);

        double t_hpco0 = tripi_eng_now_sec();
        TriPiPackCache *hpc = eng->model_fp[0] ? tripi_pack_cache_open(eng->model_fp, hkind, hdesc, 3) : NULL;
        eng->info.load_timers.pack_cache_open_ms += (tripi_eng_now_sec() - t_hpco0) * 1e3;
        if (hpc) eng->info.load_timers.madvise_ms += tripi_pack_cache_madvise_ms(hpc);
        uint8_t  *u_alloc = NULL;
        uint16_t *a_alloc = NULL, *b_alloc = NULL;
        const uint8_t  *u_ptr = NULL;
        const uint16_t *a_ptr = NULL, *b_ptr = NULL;
        if (hpc) {
            u_ptr = (const uint8_t  *)tripi_pack_cache_ptr(hpc, 0);
            a_ptr = (const uint16_t *)tripi_pack_cache_ptr(hpc, 1);
            b_ptr = (const uint16_t *)tripi_pack_cache_ptr(hpc, 2);
        } else {
            u_alloc = (uint8_t  *)tripi_eng_aligned64_alloc((size_t)gpu_N * (size_t)K);
            a_alloc = (uint16_t *)tripi_eng_aligned64_alloc((size_t)gpu_N * (size_t)nb * sizeof(uint16_t));
            b_alloc = (uint16_t *)tripi_eng_aligned64_alloc((size_t)gpu_N * (size_t)nb * sizeof(uint16_t));
            float *ftmp = (float *)tripi_eng_aligned64_alloc(1024u * (size_t)K * sizeof(float));
            int32_t *rids = (int32_t *)malloc(1024u * sizeof(int32_t));
            if (!u_alloc || !a_alloc || !b_alloc || !ftmp || !rids) {
                free(u_alloc); free(a_alloc); free(b_alloc); free(ftmp); free(rids);
                dlclose(dl); memset(gh, 0, sizeof(*gh)); return -1;
            }
            for (int r0 = 0; r0 < gpu_N; r0 += 1024) {
                int nr = (gpu_N - r0 < 1024) ? (gpu_N - r0) : 1024;
                for (int i = 0; i < nr; i++) rids[i] = gpu_row_off + r0 + i;
                tripi_v4_dequant_rows_f32(eng->v4_rt, out_t->ptr, out_t->ggml_type, rids, nr, K, ftmp);
                for (int i = 0; i < nr; i++) {
                    const float *row = ftmp + (size_t)i * K;
                    uint8_t *ur = u_alloc + (size_t)(r0 + i) * K;
                    uint16_t *ar = a_alloc + (size_t)(r0 + i) * nb;
                    uint16_t *br = b_alloc + (size_t)(r0 + i) * nb;
                    for (int blk = 0; blk < nb; blk++) {
                        const float *xb = row + blk * 32;
                        float vmin = xb[0], vmax = xb[0];
                        for (int j = 1; j < 32; j++) {
                            if (xb[j] < vmin) vmin = xb[j];
                            if (xb[j] > vmax) vmax = xb[j];
                        }
                        float span = vmax - vmin;
                        float scale = span / 15.0f;
                        float inv = (span > 1e-12f) ? (15.0f / span) : 0.0f;
                        ar[blk] = eng_f32_to_f16_u16(scale);
                        br[blk] = eng_f32_to_f16_u16(vmin);
                        uint8_t *ub = ur + blk * 32;
                        for (int j = 0; j < 32; j++) {
                            int q = (int)lrintf((xb[j] - vmin) * inv);
                            if (q < 0) q = 0; else if (q > 15) q = 15;
                            ub[j] = (uint8_t)q;
                        }
                    }
                }
            }
            free(ftmp);
            free(rids);
            if (eng->model_fp[0]) {
                const uint8_t *ptrs[3] = { u_alloc, (const uint8_t *)a_alloc, (const uint8_t *)b_alloc };
                (void)tripi_pack_cache_save(eng->model_fp, hkind, hdesc, ptrs, 3);
            }
            u_ptr = u_alloc;
            a_ptr = a_alloc;
            b_ptr = b_alloc;
        }
        rc = gh->head_init_q4(sdir, K, (uint32_t)gpu_row_off, (uint32_t)gpu_N, u_ptr, a_ptr, b_ptr,
                              0, 0, NULL, NULL, NULL, splits);
        if (hpc) tripi_pack_cache_close(hpc);
        free(u_alloc);
        free(a_alloc);
        free(b_alloc);
    } else {
        char hkind[31];
        snprintf(hkind, sizeof(hkind), "gpuh_%d", gpu_N);
        TriPiPackItemDesc hdesc[2];
        hdesc[0].key_hash = tripi_pack_item_hash(0, out_t->ggml_type, gpu_N, K, 1, 8);
        hdesc[0].out_fmt  = 8; hdesc[0].reserved = 0;
        hdesc[0].data_bytes = (uint64_t)gpu_N * (uint64_t)K;
        hdesc[1].key_hash = tripi_pack_item_hash(1, out_t->ggml_type, gpu_N, K / 32, 1, 1);
        hdesc[1].out_fmt  = 1; hdesc[1].reserved = 0;
        hdesc[1].data_bytes = (uint64_t)gpu_N * (uint64_t)(K / 32) * sizeof(uint16_t);

        double t_hpco0 = tripi_eng_now_sec();
        TriPiPackCache *hpc = eng->model_fp[0] ? tripi_pack_cache_open(eng->model_fp, hkind, hdesc, 2) : NULL;
        eng->info.load_timers.pack_cache_open_ms += (tripi_eng_now_sec() - t_hpco0) * 1e3;
        if (hpc) eng->info.load_timers.madvise_ms += tripi_pack_cache_madvise_ms(hpc);
        int8_t *wq_alloc = NULL;
        uint16_t *ws_alloc = NULL;
        const int8_t *wq = NULL;
        const uint16_t *ws = NULL;
        if (hpc) {
            wq = (const int8_t *)tripi_pack_cache_ptr(hpc, 0);
            ws = (const uint16_t *)tripi_pack_cache_ptr(hpc, 1);
        } else {
            wq_alloc = (int8_t *)tripi_eng_aligned64_alloc((size_t)gpu_N * (size_t)K);
            ws_alloc = (uint16_t *)tripi_eng_aligned64_alloc((size_t)gpu_N * (size_t)(K / 32) * sizeof(uint16_t));
            if (!wq_alloc || !ws_alloc) { free(wq_alloc); free(ws_alloc); dlclose(dl); memset(gh, 0, sizeof(*gh)); return -1; }
            int32_t *rids = (int32_t *)malloc((size_t)gpu_N * sizeof(int32_t));
            if (!rids) { free(wq_alloc); free(ws_alloc); dlclose(dl); memset(gh, 0, sizeof(*gh)); return -1; }
            for (int i = 0; i < gpu_N; i++) rids[i] = gpu_row_off + i;
            int qrc = tripi_v4_dequant_rows_to_q8(eng->v4_rt, out_t->ptr, out_t->ggml_type, rids, gpu_N, K, wq_alloc, ws_alloc);
            free(rids);
            if (qrc != 0) { free(wq_alloc); free(ws_alloc); dlclose(dl); memset(gh, 0, sizeof(*gh)); return -1; }
            if (eng->model_fp[0]) {
                const uint8_t *ptrs[2] = { (const uint8_t *)wq_alloc, (const uint8_t *)ws_alloc };
                (void)tripi_pack_cache_save(eng->model_fp, hkind, hdesc, ptrs, 2);
            }
            wq = wq_alloc;
            ws = ws_alloc;
        }
        rc = gh->head_init(sdir, K, (uint32_t)gpu_row_off, (uint32_t)gpu_N, wq, ws, 0, 0, NULL, NULL, splits);
        if (hpc) tripi_pack_cache_close(hpc);
        free(wq_alloc);
        free(ws_alloc);
    }

    if (rc != 0) {
        if (gh->shutdown) {
            bool do_vk_sd = true;
            if (tripi_dev_lease_request_vk_shutdown) {
                (void)tripi_dev_lease_request_vk_shutdown(&do_vk_sd);
            }
            if (do_vk_sd) {
                gh->shutdown();
                if (tripi_dev_lease_finish_vk_shutdown) tripi_dev_lease_finish_vk_shutdown();
            }
        }
        dlclose(dl);
        memset(gh, 0, sizeof(*gh));
        return -1;
    }
    gh->gpu_row_off = gpu_row_off;
    gh->gpu_N       = gpu_N;
    gh->cpu_r0      = cpu_r0;
    gh->cpu_r1      = cpu_r1;
    gh->K           = K;
    gh->V           = V;
    gh->active      = true;
    eng->info.has_gpu_head = true;
    eng->info.load_timers.gpu_head_open_ms += (tripi_eng_now_sec() - t_gh0) * 1e3;
    return 0;
}

void tripi_eng_free_gpu_shared(TriPiEngine *eng) {
    if (!eng) return;
    GpuSharedState *gs = &eng->gpu_shared;
    if (gs->active) {
        /* Clear GPU shared-expert callbacks on this engine's explicit v4 handle. */
        if (eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe) {
            tripi_v4_moe_set_gpu_shexp(eng->v4_moe, NULL, NULL, 0, 0);
        } else if (eng->info.family == TRIPI_FAMILY_QWEN4 && eng->v4_q4) {
            tripi_v4_q4_set_gpu_shexp(eng->v4_q4, NULL, NULL, 0, 0);
        }
        if (gs->bank_free_owned && gs->owner_token != 0ULL) {
            gs->bank_free_owned(gs->owner_token);
        } else if (gs->bank_free) {
            gs->bank_free();
        }
        gs->owner_token = 0ULL;
        if (gs->lease_shb_token != 0ULL && tripi_dev_lease_shared_bank_release) {
            bool run_deferred_vk = false;
            (void)tripi_dev_lease_shared_bank_release(&eng->dev_lease, gs->lease_shb_token,
                                                      &run_deferred_vk);
            gs->lease_shb_token = 0ULL;
            if (run_deferred_vk) {
                if (gs->cix_shutdown) gs->cix_shutdown();
                if (tripi_dev_lease_finish_vk_shutdown) tripi_dev_lease_finish_vk_shutdown();
            }
        }
    }
    if (gs->dl) dlclose(gs->dl);
    memset(gs, 0, sizeof(*gs));
    eng->info.has_gpu_shared = false;
}

/* W3a / W5b: Mali-G720 M=1-only shared-expert offload (MoE and Qwen4).
 * Uses FP32 block scales (tripi_v4_dequant_rows_to_q8_f32s + tripi_gpu_shared_bank_set_layer_f32s)
 * to avoid FP16 subnormal flush-to-zero and 10-bit scale truncation (fixes Qwen4 4/48 parity).
 * Strictly sets min_m = 1, max_m = 1 so prefill (M > 1) and verify stay on CPU/NPU. */
int tripi_eng_init_gpu_shared(TriPiEngine *eng) {
    if (!eng) return -1;
    if (eng->unreserved_cpu_only || (eng->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_SHARED) == 0u) return 0;
    if (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_GPU_SHARED)) {
        fprintf(stderr, "tripi_engine: refusing GPU shared-expert init: GPU shared bank is quarantined\n");
        return -1;
    }
    if (eng->info.family != TRIPI_FAMILY_MOE && eng->info.family != TRIPI_FAMILY_QWEN4) return 0;

    int nl = 0, H = 0, sff = 0;
    if (eng->info.family == TRIPI_FAMILY_MOE) {
        nl = eng->moe_spec.nl;
        H  = eng->moe_spec.H;
        if (nl <= 0 || nl > 96 || !eng->moe_spec.layers) return 0;
        sff = eng->moe_spec.layers[0].shexp_ff;
        if (sff <= 0) return 0;
        for (int l = 0; l < nl; l++) {
            const TriPiV4MoeLayer *L = &eng->moe_spec.layers[l];
            if (L->shexp_ff != sff || !L->wshexp_gate || !L->wshexp_up || !L->wshexp_down) return 0;
            if (!tripi_v4_row_type_supported(L->tshexp_gate, H) ||
                !tripi_v4_row_type_supported(L->tshexp_up, H) ||
                !tripi_v4_row_type_supported(L->tshexp_down, sff)) return 0;
        }
    } else {
        nl = eng->q4_spec.nl;
        H  = eng->q4_spec.H;
        if (nl <= 0 || nl > 96 || !eng->q4_spec.layers) return 0;
        sff = eng->q4_spec.layers[0].shexp_ff;
        if (sff <= 0) return 0;
        for (int l = 0; l < nl; l++) {
            const TriPiV4Q4Layer *L = &eng->q4_spec.layers[l];
            if (L->shexp_ff != sff || !L->wshexp_gate || !L->wshexp_up || !L->wshexp_down) return 0;
            if (!tripi_v4_row_type_supported(L->tshexp_gate, H) ||
                !tripi_v4_row_type_supported(L->tshexp_up, H) ||
                !tripi_v4_row_type_supported(L->tshexp_down, sff)) return 0;
        }
    }
    if ((H % 32) != 0 || (sff % 32) != 0) return 0;

    char sdir_buf[1024];
    const char *sdir = tripi_resolve_spv_dir(eng->cfg.spv_dir, sdir_buf, sizeof(sdir_buf));
    if (!sdir) {
        fprintf(stderr, "tripi_engine: warning: SPIR-V shader dir unavailable, staying on CPU shared-expert\n");
        return -1;
    }

    TriPiCixOps cix;
    char bind_err[256] = {0};
    if (tripi_bind_cix_ops(NULL, &cix, bind_err, sizeof(bind_err)) != 0) {
        fprintf(stderr, "tripi_engine: warning: %s, staying on CPU shared-expert\n",
                bind_err[0] ? bind_err : "libtripi_cix.so unavailable");
        return -1;
    }

    GpuSharedState *gs = &eng->gpu_shared;
    memset(gs, 0, sizeof(*gs));
    gs->dl                  = cix.dl;
    gs->cix_shutdown        = cix.shutdown;
    gs->bank_init           = cix.gpu_shared_bank_init;
    gs->bank_init_owned     = cix.gpu_shared_bank_init_owned;
    gs->bank_set_layer_f32s = cix.gpu_shared_bank_set_layer_f32s;
    gs->bank_submit         = cix.gpu_shared_bank_submit;
    gs->bank_wait_add       = cix.gpu_shared_bank_wait_add;
    gs->bank_free           = cix.gpu_shared_bank_free;
    gs->bank_owner          = cix.gpu_shared_bank_claim_owner ? cix.gpu_shared_bank_claim_owner
                                                              : cix.gpu_shared_bank_owner;
    gs->bank_free_owned     = cix.gpu_shared_bank_free_owned;
    if ((!gs->bank_init_owned && !gs->bank_init) || !gs->bank_set_layer_f32s ||
        !gs->bank_submit || !gs->bank_wait_add || !gs->bank_free) {
        dlclose(gs->dl);
        memset(gs, 0, sizeof(*gs));
        return -1;
    }

    if (eng->dev_lease.active && tripi_dev_lease_shared_bank_acquire) {
        if (tripi_dev_lease_shared_bank_acquire(&eng->dev_lease, &gs->lease_shb_token) != TRIPI_DEV_LEASE_OK) {
            dlclose(gs->dl);
            memset(gs, 0, sizeof(*gs));
            return -1;
        }
    }

    /* M=1 ONLY: allocate activation scratch for max_M = 1 so prefill/verify never touch GPU shared bank.
     * P0-3: Prefer atomic init_owned() so init + owner assignment execute under one lock. */
    if (gs->bank_init_owned) {
        if (gs->bank_init_owned(sdir, (uint32_t)nl, (uint32_t)H, (uint32_t)sff, 1u, &gs->owner_token) != 0 ||
            gs->owner_token == 0ULL) {
            if (gs->lease_shb_token != 0ULL && tripi_dev_lease_shared_bank_release) {
                bool run_def = false;
                (void)tripi_dev_lease_shared_bank_release(&eng->dev_lease, gs->lease_shb_token, &run_def);
                if (run_def && tripi_dev_lease_finish_vk_shutdown) tripi_dev_lease_finish_vk_shutdown();
            }
            dlclose(gs->dl);
            memset(gs, 0, sizeof(*gs));
            return -1;
        }
    } else {
        if (gs->bank_init(sdir, (uint32_t)nl, (uint32_t)H, (uint32_t)sff, 1u) != 0) {
            if (gs->lease_shb_token != 0ULL && tripi_dev_lease_shared_bank_release) {
                bool run_def = false;
                (void)tripi_dev_lease_shared_bank_release(&eng->dev_lease, gs->lease_shb_token, &run_def);
                if (run_def && tripi_dev_lease_finish_vk_shutdown) tripi_dev_lease_finish_vk_shutdown();
            }
            dlclose(gs->dl);
            memset(gs, 0, sizeof(*gs));
            return -1;
        }
        gs->owner_token = gs->bank_owner ? gs->bank_owner() : 0ULL;
        if (gs->bank_owner && gs->owner_token == 0ULL) {
            gs->bank_free();
            if (gs->lease_shb_token != 0ULL && tripi_dev_lease_shared_bank_release) {
                bool run_def = false;
                (void)tripi_dev_lease_shared_bank_release(&eng->dev_lease, gs->lease_shb_token, &run_def);
                if (run_def && tripi_dev_lease_finish_vk_shutdown) tripi_dev_lease_finish_vk_shutdown();
            }
            dlclose(gs->dl);
            memset(gs, 0, sizeof(*gs));
            return -1;
        }
    }

    int8_t *wg_q = (int8_t *)tripi_eng_aligned64_alloc((size_t)sff * (size_t)H);
    float  *wg_s = (float  *)tripi_eng_aligned64_alloc((size_t)sff * (size_t)(H / 32) * sizeof(float));
    int8_t *wu_q = (int8_t *)tripi_eng_aligned64_alloc((size_t)sff * (size_t)H);
    float  *wu_s = (float  *)tripi_eng_aligned64_alloc((size_t)sff * (size_t)(H / 32) * sizeof(float));
    int8_t *wd_q = (int8_t *)tripi_eng_aligned64_alloc((size_t)H * (size_t)sff);
    float  *wd_s = (float  *)tripi_eng_aligned64_alloc((size_t)H * (size_t)(sff / 32) * sizeof(float));
    if (!wg_q || !wg_s || !wu_q || !wu_s || !wd_q || !wd_s) {
        free(wg_q); free(wg_s); free(wu_q); free(wu_s); free(wd_q); free(wd_s);
        if (gs->bank_free_owned && gs->owner_token != 0ULL) gs->bank_free_owned(gs->owner_token);
        else gs->bank_free();
        if (gs->lease_shb_token != 0ULL && tripi_dev_lease_shared_bank_release) {
            bool run_def = false;
            (void)tripi_dev_lease_shared_bank_release(&eng->dev_lease, gs->lease_shb_token, &run_def);
            if (run_def && gs->cix_shutdown) gs->cix_shutdown();
            if (run_def && tripi_dev_lease_finish_vk_shutdown) tripi_dev_lease_finish_vk_shutdown();
        }
        dlclose(gs->dl);
        memset(gs, 0, sizeof(*gs));
        return -1;
    }

    int rc = 0;
    for (int l = 0; l < nl; l++) {
        const uint8_t *sg_p, *su_p, *sd_p;
        int sg_t, su_t, sd_t;
        const float *ginp;
        if (eng->info.family == TRIPI_FAMILY_MOE) {
            const TriPiV4MoeLayer *L = &eng->moe_spec.layers[l];
            sg_p = L->wshexp_gate; sg_t = L->tshexp_gate;
            su_p = L->wshexp_up;   su_t = L->tshexp_up;
            sd_p = L->wshexp_down; sd_t = L->tshexp_down;
            ginp = L->shexp_gate_inp;
        } else {
            const TriPiV4Q4Layer *L = &eng->q4_spec.layers[l];
            sg_p = L->wshexp_gate; sg_t = L->tshexp_gate;
            su_p = L->wshexp_up;   su_t = L->tshexp_up;
            sd_p = L->wshexp_down; sd_t = L->tshexp_down;
            ginp = L->shexp_gate_inp;
        }
        if (tripi_v4_dequant_rows_to_q8_f32s(eng->v4_rt, sg_p, sg_t, NULL, sff, H,   wg_q, wg_s) != 0 ||
            tripi_v4_dequant_rows_to_q8_f32s(eng->v4_rt, su_p, su_t, NULL, sff, H,   wu_q, wu_s) != 0 ||
            tripi_v4_dequant_rows_to_q8_f32s(eng->v4_rt, sd_p, sd_t, NULL, H,   sff, wd_q, wd_s) != 0 ||
            gs->bank_set_layer_f32s((uint32_t)l, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, ginp) != 0) {
            rc = -1;
            break;
        }
    }
    free(wg_q); free(wg_s); free(wu_q); free(wu_s); free(wd_q); free(wd_s);

    if (rc != 0) {
        if (gs->bank_free_owned && gs->owner_token != 0ULL) gs->bank_free_owned(gs->owner_token);
        else gs->bank_free();
        if (gs->lease_shb_token != 0ULL && tripi_dev_lease_shared_bank_release) {
            bool run_def = false;
            (void)tripi_dev_lease_shared_bank_release(&eng->dev_lease, gs->lease_shb_token, &run_def);
            if (run_def && gs->cix_shutdown) gs->cix_shutdown();
            if (run_def && tripi_dev_lease_finish_vk_shutdown) tripi_dev_lease_finish_vk_shutdown();
        }
        dlclose(gs->dl);
        memset(gs, 0, sizeof(*gs));
        return -1;
    }

    /* Wire strictly for M=1 decode (min_m=1, max_m=1) on this engine's explicit v4 handle. */
    if (eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe) {
        tripi_v4_moe_set_gpu_shexp(eng->v4_moe, gs->bank_submit, gs->bank_wait_add, 1, 1);
    } else if (eng->v4_q4) {
        tripi_v4_q4_set_gpu_shexp(eng->v4_q4, gs->bank_submit, gs->bank_wait_add, 1, 1);
    }
    gs->active = true;
    eng->info.has_gpu_shared = true;
    return 0;
}

bool tripi_eng_arch_supports_tnpu_moe(const char *arch) {
    if (!arch) return false;
    return (strcmp(arch, "qwen3moe") == 0 ||
            strcmp(arch, "qwen35moe") == 0 ||
            strcmp(arch, "qwen4exp") == 0 ||
            strcmp(arch, "minicpm5_moe") == 0 ||
            strcmp(arch, "zaya1") == 0);
}

int tripi_eng_validate_npu_manifest(const TriPiEngine *eng, const char *npu_dir) {
    if (!eng || !npu_dir || !npu_dir[0]) return -1;
    char mpath[1024];
    snprintf(mpath, sizeof(mpath), "%s/tripi_npu_manifest.json", npu_dir);
    FILE *f = fopen(mpath, "rb");
    if (!f) return 0; /* Legacy pre-manifest cache directory allowed for explicit --npu-cache */
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz <= 0 || sz > 1048576L) { fclose(f); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';

    TriPiJson *j = tripi_json_parse(buf, got);
    free(buf);
    if (!j || j->type != TRIPI_JSON_OBJECT) { tripi_json_free(j); return -1; }

    int rc = 0;
    const char *want_fp = tripi_json_get_str(j, "model_fingerprint", "");
    if (want_fp && want_fp[0]) {
        char cur_fp[TRIPI_SHA256_HEX];
        if (tripi_hash_gguf_model(eng->gguf, 0, cur_fp) != 0 || strcmp(cur_fp, want_fp) != 0) {
            fprintf(stderr, "tripi_engine: NPU manifest model_fingerprint mismatch in %s (stale/modified GGUF shard)\n",
                    npu_dir);
            rc = -2;
        }
    }
    const TriPiJson *jmap = tripi_json_get(j, "layer_to_wbuf");
    if (rc == 0 && jmap && jmap->type == TRIPI_JSON_ARRAY && eng->layer_to_wbuf) {
        if ((int)jmap->v.arr.len != eng->model_nl) {
            fprintf(stderr, "tripi_engine: NPU manifest layer_to_wbuf length mismatch (%zu != %d)\n",
                    jmap->v.arr.len, eng->model_nl);
            rc = -3;
        } else {
            for (int l = 0; l < eng->model_nl; l++) {
                const TriPiJson *it = jmap->v.arr.items[l];
                int32_t v = (it && it->type == TRIPI_JSON_NUMBER) ? (int32_t)it->v.num : -999;
                if (v != eng->layer_to_wbuf[l]) {
                    fprintf(stderr, "tripi_engine: NPU manifest layer_to_wbuf[%d]=%d != %d\n",
                            l, v, eng->layer_to_wbuf[l]);
                    rc = -4;
                    break;
                }
            }
        }
    }
    tripi_json_free(j);
    return rc;
}

int tripi_eng_attach_npu_internal(TriPiEngine *eng, TriPiNpuMoe *npu, bool take_ownership) {
    if (!eng) return -1;
    if (!npu) {
        if (eng->npu_runner && eng->npu_owned) tripi_npu_moe_close(eng->npu_runner);
        eng->npu_runner   = NULL;
        eng->npu_owned    = false;
        eng->info.has_npu = false;
        free(eng->npu_top_ids); eng->npu_top_ids = NULL;
        free(eng->npu_top_wts); eng->npu_top_wts = NULL;
        return 0;
    }
    if (eng->unreserved_cpu_only || eng->cfg.npu_policy == TRIPI_POLICY_OFF ||
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) == 0u) {
        fprintf(stderr, "tripi_engine: refusing TNPU attachment on CPU-only/unreserved engine (%s)\n", eng->info.arch);
        return -4;
    }
    if (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_NPU)) {
        fprintf(stderr, "tripi_engine: refusing TNPU attachment: NPU is quarantined after prior fault/timeout\n");
        return -4;
    }
    if (eng->info.has_stream) {
        fprintf(stderr, "tripi_engine: refusing TNPU attachment on NVMe-streaming model (%s)\n", eng->info.arch);
        return -2;
    }
    if (eng->info.has_loopres) {
        fprintf(stderr, "tripi_engine: refusing TNPU0001 MoE attachment on LoopRes model (%s)\n", eng->info.arch);
        return -2;
    }
    if ((eng->info.family != TRIPI_FAMILY_MOE && eng->info.family != TRIPI_FAMILY_QWEN4) ||
        !tripi_eng_arch_supports_tnpu_moe(eng->info.arch)) {
        fprintf(stderr, "tripi_engine: architecture '%s' does not support TNPU0001 MoE runner\n", eng->info.arch);
        return -3;
    }
    if (tripi_npu_moe_is_quarantined(npu)) {
        if (tripi_dev_lease_quarantine) {
            tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                                       "quarantined NPU MoE runner rejected on attach");
        }
        fprintf(stderr, "tripi_engine: refusing quarantined NPU runner\n");
        return -4;
    }

    TriPiNpuMoeInfo ni;
    tripi_npu_moe_info(npu, &ni);
    int expected_npu_nl = (eng->n_expert_layers > 0)
                        ? eng->n_expert_layers
                        : ((eng->info.family == TRIPI_FAMILY_MOE) ? (eng->info.nl - eng->leading_dense) : eng->info.nl);
    bool topk_ok = (eng->info.TOPK == ni.TOPK) ||
                   (ni.TOPK > 0 && eng->info.TOPK > ni.TOPK && (eng->info.TOPK % ni.TOPK) == 0);
    if (ni.nl != expected_npu_nl || ni.H != eng->info.H || ni.FF != eng->info.FF ||
        ni.split_e <= 0 || ni.split_e > eng->info.NE || !topk_ok || ni.chunk_m <= 0) {
        fprintf(stderr,
                "tripi_engine: NPU bundle mismatch (nl=%d/%d H=%d/%d FF=%d/%d split_e=%d/NE=%d TOPK=%d/%d)\n",
                ni.nl, expected_npu_nl, ni.H, eng->info.H, ni.FF, eng->info.FF,
                ni.split_e, eng->info.NE, ni.TOPK, eng->info.TOPK);
        return -5;
    }

    size_t scratch_elems = (size_t)ni.chunk_m * (size_t)eng->info.TOPK;
    int32_t *new_ids = (int32_t *)tripi_eng_aligned64_alloc(scratch_elems * sizeof(int32_t));
    float   *new_wts = (float   *)tripi_eng_aligned64_alloc(scratch_elems * sizeof(float));
    if (!new_ids || !new_wts) {
        free(new_ids);
        free(new_wts);
        return -6;
    }

    /* Replacement validated and allocated: now atomically swap out previous runner */
    if (eng->npu_runner && eng->npu_owned) tripi_npu_moe_close(eng->npu_runner);
    free(eng->npu_top_ids);
    free(eng->npu_top_wts);
    eng->npu_runner   = npu;
    eng->npu_owned    = take_ownership;
    eng->npu_top_ids  = new_ids;
    eng->npu_top_wts  = new_wts;
    eng->info.has_npu = true;
    return 0;
}

int tripi_eng_validate_json_fingerprint(const TriPiEngine *eng, const char *npu_dir,
                                            const char *json_name, bool verbose) {
    if (!eng || !eng->gguf || !npu_dir || !npu_dir[0] || !json_name) return -1;
    char jp[1280];
    snprintf(jp, sizeof(jp), "%s/%s", npu_dir, json_name);
    FILE *f = fopen(jp, "rb");
    if (!f) {
        if (errno == ENOENT) return 0; /* legacy cache without JSON metadata */
        if (verbose) {
            fprintf(stderr, "tripi_engine: unreadable NPU metadata %s (%s)\n", jp, strerror(errno));
        }
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 1048576L) {
        fclose(f);
        if (verbose) fprintf(stderr, "tripi_engine: invalid NPU metadata size in %s (%ld B)\n", jp, sz);
        return -1;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return -1; }
    buf[got] = '\0';
    TriPiJson *j = tripi_json_parse(buf, got);
    free(buf);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        if (verbose) fprintf(stderr, "tripi_engine: malformed JSON in %s\n", jp);
        return -1;
    }

    int rc = 0;
    const TriPiJson *fp_item = tripi_json_get(j, "model_fingerprint");
    if (fp_item != NULL) {
        if (fp_item->type != TRIPI_JSON_STRING || !fp_item->v.str.s || fp_item->v.str.len == 0) {
            if (verbose) {
                fprintf(stderr, "tripi_engine: malformed/empty model_fingerprint in %s/%s\n", npu_dir, json_name);
            }
            rc = -2;
        } else if (!eng->model_fp[0] || strcmp(eng->model_fp, fp_item->v.str.s) != 0) {
            if (verbose) {
                fprintf(stderr,
                        "tripi_engine: NPU cache %s/%s model_fingerprint mismatch (cache packed from a different GGUF checkpoint)\n",
                        npu_dir, json_name);
            }
            rc = -2;
        }
    }
    tripi_json_free(j);
    return rc;
}

bool tripi_eng_discover_gemma4_cache(const TriPiEngine *eng, char out_dir[1024]) {
    if (!eng || !eng->gguf) return false;
    if (eng->unreserved_cpu_only || eng->cfg.npu_policy == TRIPI_POLICY_OFF ||
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) == 0u) {
        return false;
    }
    const int exp_nl = tripi_gguf_base_block_count(eng->gguf, NULL);
    const int exp_H  = (int)tripi_gguf_arch_i64(eng->gguf, "embedding_length", 0);
    if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0]) {
        char e1[256] = {0}, e2[256] = {0};
        TriPiG4BundleHeaderV4 hv4;
        memset(&hv4, 0, sizeof(hv4));
        bool ok = (tripi_npu_g4_validate_file_v4(eng->cfg.npu_cache_dir, "tripi_gemma4_split.tnpu", &hv4, e1, sizeof(e1)) == 0 ||
                   tripi_npu_g4_validate_file_v4(eng->cfg.npu_cache_dir, "tripi_gemma4.tnpu", &hv4, e2, sizeof(e2)) == 0);
        if (ok) {
            if ((exp_nl > 0 && (int)hv4.nl != exp_nl) || (exp_H > 0 && (int)hv4.H != exp_H)) {
                fprintf(stderr,
                        "tripi_engine: --npu-cache '%s' Gemma-4 geometry mismatch (bundle nl=%u H=%u vs model nl=%d H=%d)\n",
                        eng->cfg.npu_cache_dir, hv4.nl, hv4.H, exp_nl, exp_H);
                return false;
            }
            if (tripi_eng_validate_json_fingerprint(eng, eng->cfg.npu_cache_dir, "gemma4.json", true) != 0) {
                return false;
            }
            snprintf(out_dir, 1024, "%s", eng->cfg.npu_cache_dir);
            return true;
        }
        fprintf(stderr, "tripi_engine: --npu-cache '%s' failed Gemma-4 TNPU0003/TNPU0004 validation (%s; %s)\n",
                eng->cfg.npu_cache_dir, e1[0] ? e1 : "missing split bundle", e2[0] ? e2 : "missing base bundle");
        return false;
    }
    static const char *subs_e2b[3] = {
        "gemma4-e2b-npu-q4t-hgsq0",
        "gemma4-e2b-npu-rco-v5",
        "gemma4-e2b-npu",
    };
    static const char *subs_e4b[3] = {
        "nemotron-3.5-bolt-e4b-npu-q4t",
        "gemma4-e4b-npu-q4t",
        "gemma4-e4b-npu",
    };
    const char *const *subs = (exp_nl >= 40 || exp_H >= 2048) ? subs_e4b : subs_e2b;
    const char *roots[4];
    int nr = 0;
    const char *env_m = getenv("TRIPI_MODELS_DIR");
    if (env_m && env_m[0]) roots[nr++] = env_m;
    char gdir[1024];
    char gparent[1024];
    snprintf(gdir, sizeof(gdir), "%s", eng->cfg.gguf_path);
    char *sl = strrchr(gdir, '/');
    if (sl) {
        *sl = '\0';
        roots[nr++] = gdir;
        char *sl2 = strrchr(gdir, '/');
        if (sl2) {
            size_t plen = (size_t)(sl2 - gdir);
            if (plen > 0 && plen < sizeof(gparent)) {
                memcpy(gparent, gdir, plen);
                gparent[plen] = '\0';
                roots[nr++] = gparent;
            }
        }
    }
    for (int s = 0; s < 3; s++) {
        for (int i = 0; i < nr; i++) {
            char cand[1024];
            snprintf(cand, sizeof(cand), "%s/%s", roots[i], subs[s]);
            TriPiG4BundleHeaderV4 hv4;
            memset(&hv4, 0, sizeof(hv4));
            if ((tripi_npu_g4_validate_file_v4(cand, "tripi_gemma4_split.tnpu", &hv4, NULL, 0) == 0 ||
                 tripi_npu_g4_validate_file_v4(cand, "tripi_gemma4.tnpu", &hv4, NULL, 0) == 0) &&
                (exp_nl <= 0 || (int)hv4.nl == exp_nl) &&
                (exp_H  <= 0 || (int)hv4.H  == exp_H) &&
                tripi_eng_validate_json_fingerprint(eng, cand, "gemma4.json", false) == 0) {
                snprintf(out_dir, 1024, "%s", cand);
                return true;
            }
        }
    }
    return false;
}

bool tripi_eng_discover_dense27b_cache(const TriPiEngine *eng, char out_dir[1024]) {
    if (!eng || !eng->gguf) return false;
    if (eng->unreserved_cpu_only || eng->cfg.npu_policy == TRIPI_POLICY_OFF ||
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) == 0u) {
        return false;
    }
    const int exp_nl = tripi_gguf_base_block_count(eng->gguf, NULL);
    const int exp_H  = (int)tripi_gguf_arch_i64(eng->gguf, "embedding_length", 0);
    const int exp_FF = (int)tripi_gguf_arch_i64(eng->gguf, "feed_forward_length", 0);
    if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0]) {
        char derr[256] = {0};
        TriPiDenseBundleHeader hdr;
        memset(&hdr, 0, sizeof(hdr));
        if (tripi_npu_dense_validate_dir(eng->cfg.npu_cache_dir, &hdr, derr, sizeof(derr)) == 0) {
            if (hdr.nl != exp_nl || hdr.H != exp_H || hdr.FF != exp_FF) {
                fprintf(stderr,
                        "tripi_engine: warning: --npu-cache '%s' geometry mismatch (cache=%dL H=%d FF=%d vs model=%dL H=%d FF=%d); falling back to CPU\n",
                        eng->cfg.npu_cache_dir, hdr.nl, hdr.H, hdr.FF, exp_nl, exp_H, exp_FF);
                return false;
            }
            if (tripi_eng_validate_json_fingerprint(eng, eng->cfg.npu_cache_dir, "meta.json", true) != 0) {
                fprintf(stderr, "tripi_engine: warning: falling back to CPU due to Dense-27B cache checkpoint mismatch\n");
                return false;
            }
            snprintf(out_dir, 1024, "%s", eng->cfg.npu_cache_dir);
            return true;
        }
        fprintf(stderr,
                "tripi_engine: warning: --npu-cache '%s' failed Dense-27B TNPU0002 validation (%s); falling back to CPU\n",
                eng->cfg.npu_cache_dir, derr[0] ? derr : "invalid bundle");
        if (strstr(derr, "not found")) {
            fprintf(stderr,
                    "tripi_engine: hint: build %s/tripi_dense27b.tnpu with 'tripi-build-tnpu --mode dense27b --cache %s'\n",
                    eng->cfg.npu_cache_dir, eng->cfg.npu_cache_dir);
        }
        return false;
    }
    const char *arch = tripi_gguf_arch(eng->gguf);
    const TriPiGgufTensor *g0 = tripi_gguf_find_tensor(eng->gguf, "blk.0.ffn_gate.weight");
    const char *tname = NULL;
    bool is_pq2 = (g0 && tripi_ggml_type_info(g0->ggml_type, &tname, NULL, NULL) == 0 &&
                   tname && strcmp(tname, "PQ2_0") == 0);
    bool is_tq1 = (g0 && tripi_ggml_type_info(g0->ggml_type, &tname, NULL, NULL) == 0 &&
                   tname && strcmp(tname, "TQ1_0") == 0);
    bool is_loopres = (tripi_gguf_arch_i64(eng->gguf, "loopres.num_loops", 0) >= 2);
    bool is_qwen35_9b = (strcmp(arch, "qwen35") == 0 && exp_nl == 32 && exp_H == 4096 && exp_FF == 12288);
    bool is_qwen35_small = (strcmp(arch, "qwen35") == 0 && exp_H <= 2048);
    const char *subs[4];
    int nsub = 0;
    if (strcmp(arch, "muse-glimmer") == 0) {
        subs[nsub++] = "npu-q4t";
        subs[nsub++] = "supermuse-glimmer-1.5-npu-q4t";
        subs[nsub++] = "muse-glimmer-1.5-npu-q4t";
    } else if (is_qwen35_9b) {
        subs[nsub++] = "npu-q4t";
        subs[nsub++] = "ecoslop-9b-npu-q4t";
        subs[nsub++] = "dualdet-v3-9b-npu-q4t";
    } else if (is_qwen35_small) {
        subs[nsub++] = "npu-q8";
        subs[nsub++] = "npu-q4t";
    } else {
        subs[nsub++] = (strcmp(arch, "quokka") == 0) ? "matilda-quokka-1-npu-q4t"
                     : (strcmp(arch, "nanbeige") == 0) ? "nanbeige4.3-3b-npu-q4t"
                     : (strcmp(arch, "flung") == 0) ? "flung-8b-npu-q4t"
                     : (is_tq1 ? "loyal-6gb-npu-tern"
                     : (is_pq2 ? "bonsai25-27b-npu-tern-v3"
                     : (is_loopres ? "sabi-noema-1.5-npu-q4t" : "qwen3.8-27b-npu-q4t")));
    }

    /* Search ancestor directories of GGUF (models/<model>/<file>.gguf -> models/<sub>) and $TRIPI_MODELS_DIR */
    const char *roots[4];
    int nr = 0;
    const char *env_m = getenv("TRIPI_MODELS_DIR");
    if (env_m && env_m[0]) roots[nr++] = env_m;
    char gdir[1024];
    char gparent[1024];
    snprintf(gdir, sizeof(gdir), "%s", eng->cfg.gguf_path);
    char *sl = strrchr(gdir, '/');
    if (sl) {
        *sl = '\0';
        roots[nr++] = gdir;
        char *sl2 = strrchr(gdir, '/');
        if (sl2) {
            size_t plen = (size_t)(sl2 - gdir);
            if (plen > 0 && plen < sizeof(gparent)) {
                memcpy(gparent, gdir, plen);
                gparent[plen] = '\0';
                roots[nr++] = gparent;
            }
        }
    }
    for (int i = 0; i < nr; i++) {
        for (int j = 0; j < nsub; j++) {
            char cand[1024];
            snprintf(cand, sizeof(cand), "%s/%s", roots[i], subs[j]);
            TriPiDenseBundleHeader hdr;
            memset(&hdr, 0, sizeof(hdr));
            if (tripi_npu_dense_validate_dir(cand, &hdr, NULL, 0) == 0 &&
                hdr.nl == exp_nl && hdr.H == exp_H && hdr.FF == exp_FF &&
                tripi_eng_validate_json_fingerprint(eng, cand, "meta.json", false) == 0) {
                snprintf(out_dir, 1024, "%s", cand);
                return true;
            }
        }
    }
    return false;
}

bool tripi_eng_try_lazy_dense27b_init(TriPiEngine *eng) {
    if (!eng) return false;
    if (eng->dense27b_runner) {
        if (tripi_dense27b_is_quarantined(eng->dense27b_runner)) {
            if (tripi_dev_lease_quarantine) {
                tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                                           "Dense-27B NPU runner quarantined");
            }
            return false;
        }
        return true;
    }
    if (eng->unreserved_cpu_only || eng->cfg.npu_policy == TRIPI_POLICY_OFF ||
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) == 0u) {
        eng->dense27b_lazy_pending = false;
        return false;
    }
    if (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_NPU)) {
        eng->dense27b_lazy_failed  = true;
        eng->dense27b_lazy_pending = false;
        return false;
    }
    if (!eng->dense27b_lazy_pending || eng->dense27b_lazy_failed || !eng->dense27b_dir[0]) return false;

    tripi_mem_ledger_refresh(&eng->plan.mem);
    uint64_t total_add = eng->npu_needed_wbuf_bytes + eng->npu_needed_dma_bytes;
    if (!tripi_mem_ledger_can_admit(&eng->plan.mem, total_add, eng->npu_needed_dma_bytes)) {
        fprintf(stderr,
                "tripi_engine: lazy Dense-27B NPU init skipped under memory pressure "
                "(need_host=%.2fGiB need_cma=%.0fMiB avail=%.2fGiB cma_free=%.0fMiB cma_reclaim=%.0fMiB)\n",
                (double)total_add / (1024.0 * 1024.0 * 1024.0),
                (double)eng->npu_needed_dma_bytes / (1024.0 * 1024.0),
                (double)eng->plan.mem.mem_avail_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)eng->plan.mem.cma_free_bytes / (1024.0 * 1024.0),
                (double)eng->plan.mem.cma_reclaimable_bytes / (1024.0 * 1024.0));
        eng->dense27b_lazy_failed = true;
        eng->dense27b_lazy_pending = false;
        if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, tripi_runtime_get_spawned_threads(eng->v4_rt));
        return false;
    }

    char derr[256];
    double t_no0 = tripi_eng_now_sec();
    TriPiDense27BRunner *dr = tripi_dense27b_open(eng->dense27b_dir, eng->gguf,
                                                  eng->info.nl, eng->info.H, eng->info.FF,
                                                  -1, derr, sizeof(derr));
    if (!dr) {
        fprintf(stderr, "tripi_engine: Dense-27B NPU open failed (%s)\n", derr);
        eng->dense27b_lazy_failed = true;
        eng->dense27b_lazy_pending = false;
        if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, tripi_runtime_get_spawned_threads(eng->v4_rt));
        return false;
    }
    int prev_act = eng->v4_rt ? tripi_runtime_get_active_threads(eng->v4_rt) : 0;
    if (eng->v4_rt && eng->d27_base_coop_threads > 0) {
        (void)tripi_runtime_set_active_threads(eng->v4_rt, eng->d27_base_coop_threads);
    }
    tripi_dense27b_attach_v4(dr, eng->v4_rt, eng->v4_moe);
    if (eng->v4_rt && prev_act > 0 && prev_act != eng->d27_base_coop_threads) {
        (void)tripi_runtime_set_active_threads(eng->v4_rt, prev_act);
    }
    tripi_eng_apply_dense27b_phase_threads_to(eng, dr);
    eng->info.load_timers.npu_open_ms += (tripi_eng_now_sec() - t_no0) * 1e3;
    {
        TriPiNpuDenseInfo dni;
        tripi_dense27b_info(dr, &dni);
        eng->info.load_timers.npu_gm_preload_ms += dni.gm_preload_s * 1e3;
    }
    eng->dense27b_runner = dr;
    eng->plan.mem.npu_wbuf_bytes = eng->npu_needed_wbuf_bytes;
    eng->plan.mem.npu_dma_bytes  = eng->npu_needed_dma_bytes;
    eng->info.has_npu = true;
    eng->dense27b_lazy_pending = false;
    return true;
}

bool tripi_eng_try_lazy_npu_init(TriPiEngine *eng) {
    if (!eng) return false;
    if (eng->npu_runner) {
        if (tripi_npu_moe_is_quarantined(eng->npu_runner)) {
            if (tripi_dev_lease_quarantine) {
                tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                                           "NPU MoE runner quarantined");
            }
            return false;
        }
        return true;
    }
    if (eng->unreserved_cpu_only || eng->cfg.npu_policy == TRIPI_POLICY_OFF ||
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) == 0u) {
        eng->npu_lazy_pending = false;
        return false;
    }
    if (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_NPU)) {
        eng->npu_lazy_failed  = true;
        eng->npu_lazy_pending = false;
        return false;
    }
    if (!eng->npu_lazy_pending || eng->npu_lazy_failed || !eng->cfg.npu_cache_dir) return false;

    /* Re-check physical memory ledger immediately before lazy NPU allocation */
    tripi_mem_ledger_refresh(&eng->plan.mem);
    uint64_t total_add = eng->npu_needed_wbuf_bytes + eng->npu_needed_dma_bytes;
    if (!tripi_mem_ledger_can_admit(&eng->plan.mem, total_add, eng->npu_needed_dma_bytes)) {
        fprintf(stderr,
                "tripi_engine: lazy NPU init skipped under memory pressure (need %.2f GiB, avail %.2f GiB)\n",
                (double)total_add / (1024.0 * 1024.0 * 1024.0),
                (double)eng->plan.mem.mem_avail_bytes / (1024.0 * 1024.0 * 1024.0));
        eng->npu_lazy_failed = true;
        eng->npu_lazy_pending = false;
        return false;
    }

    double t_no0 = tripi_eng_now_sec();
    TriPiNpuMoe *npu = tripi_npu_moe_open(eng->cfg.npu_cache_dir, eng->cfg.split_e);
    if (!npu || tripi_eng_attach_npu_internal(eng, npu, true) != 0) {
        if (npu) tripi_npu_moe_close(npu);
        eng->npu_lazy_failed = true;
        eng->npu_lazy_pending = false;
        return false;
    }
    eng->info.load_timers.npu_open_ms += (tripi_eng_now_sec() - t_no0) * 1e3;
    {
        TriPiNpuMoeInfo mni;
        tripi_npu_moe_info(npu, &mni);
        eng->info.load_timers.npu_gm_preload_ms += mni.gm_preload_s * 1e3;
    }
    TriPiNpuMoeStats ns;
    tripi_npu_moe_stats(npu, &ns);
    eng->plan.mem.npu_wbuf_bytes = ns.wbuf_physical_bytes;
    eng->plan.mem.npu_dma_bytes  = ns.dma_physical_bytes;
    eng->npu_lazy_pending = false;
    return true;
}
