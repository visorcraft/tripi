/*
 * tripi_engine_c.c - Unified Pure-C Inference Engine for TriPi (Zero Python!).
 */
#define _GNU_SOURCE
#include "tripi_backend_bind.h"
#include "tripi_engine_priv.h"
#include "tripi_head_select.h"
#include "tripi_paths.h"
#include "tripi_dense27b.h"
#include "tripi_drafter.h"
#include "tripi_flung.h"
#include "tripi_gemma4.h"
#include "tripi_hash.h"
#include "tripi_pack_cache.h"
#include "tripi_placement.h"
#include "tripi_version.h"
#include "tripi_npu.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"
#include "tripi_qwen4_mhsp.h"
#include "tripi_cix.h"

#if defined(__GNUC__)
/* Weak linkage for v2 _ex capture helpers so partial-linkage host unit harnesses
 * (test_sampler_controls_unit, test_gen_compat_unit, test_head_select_unit) that only
 * stub v1 non-_ex symbols keep linking with zero changes, while full DSOs resolve
 * strongly against tripi_nemotron_h.o and libtripi_v4.so.1. */
extern __typeof__(tripi_nh_chsp_size_ex)              tripi_nh_chsp_size_ex              __attribute__((weak));
extern __typeof__(tripi_nh_chsp_serialize_ex)         tripi_nh_chsp_serialize_ex         __attribute__((weak));
extern __typeof__(tripi_nh_chsp_layer_pattern)        tripi_nh_chsp_layer_pattern        __attribute__((weak));
extern __typeof__(tripi_v4_q4_slot_mhsp_size_ex)      tripi_v4_q4_slot_mhsp_size_ex      __attribute__((weak));
extern __typeof__(tripi_v4_q4_slot_mhsp_serialize_ex) tripi_v4_q4_slot_mhsp_serialize_ex __attribute__((weak));
extern __typeof__(tripi_v4_moe_supports_mhsp)         tripi_v4_moe_supports_mhsp         __attribute__((weak));
extern __typeof__(tripi_v4_moe_mhsp_record_tokens)    tripi_v4_moe_mhsp_record_tokens    __attribute__((weak));
extern __typeof__(tripi_v4_moe_mhsp_size_ex)          tripi_v4_moe_mhsp_size_ex          __attribute__((weak));
extern __typeof__(tripi_v4_moe_mhsp_serialize_ex)     tripi_v4_moe_mhsp_serialize_ex     __attribute__((weak));
extern __typeof__(tripi_v4_moe_mhsp_size_v3)          tripi_v4_moe_mhsp_size_v3          __attribute__((weak));
extern __typeof__(tripi_v4_moe_mhsp_serialize_v3)     tripi_v4_moe_mhsp_serialize_v3     __attribute__((weak));
extern __typeof__(tripi_v4_moe_mhsp_validate)         tripi_v4_moe_mhsp_validate         __attribute__((weak));
extern __typeof__(tripi_v4_moe_mhsp_restore)          tripi_v4_moe_mhsp_restore          __attribute__((weak));
extern __typeof__(tripi_v4_moe_mhsp_restore_qsa_only) tripi_v4_moe_mhsp_restore_qsa_only __attribute__((weak));
extern __typeof__(tripi_v4_moe_set_mrope)             tripi_v4_moe_set_mrope             __attribute__((weak));
extern __typeof__(tripi_v4_moe_clear_mrope)           tripi_v4_moe_clear_mrope           __attribute__((weak));
extern __typeof__(tripi_dense27b_set_phase_threads)   tripi_dense27b_set_phase_threads   __attribute__((weak));
extern __typeof__(tripi_v4_moe_kv_min_pos)            tripi_v4_moe_kv_min_pos            __attribute__((weak));
extern __typeof__(tripi_v4_moe_set_mkkv_model_fp)     tripi_v4_moe_set_mkkv_model_fp     __attribute__((weak));
#endif
#include "tripi_json.h"
#include "tripi_stop_match.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

void tripi_proc_mem_mib(double *out_rss_mib, double *out_hwm_mib) {
    double rss = 0.0, hwm = 0.0;
    FILE *fp = fopen("/proc/self/status", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            unsigned long kb = 0;
            if (strncmp(line, "VmRSS:", 6) == 0 && sscanf(line + 6, "%lu", &kb) == 1) {
                rss = (double)kb / 1024.0;
            } else if (strncmp(line, "VmHWM:", 6) == 0 && sscanf(line + 6, "%lu", &kb) == 1) {
                hwm = (double)kb / 1024.0;
            }
        }
        fclose(fp);
    }
    if (out_rss_mib) *out_rss_mib = rss;
    if (out_hwm_mib) *out_hwm_mib = hwm;
}

static int eng_keep_add_checked(KeepList *kl, void *p) {
    if (!kl || !p) return -1;
    if (kl->len >= kl->cap) {
        size_t ncap = kl->cap ? kl->cap * 2u : 128u;
        if (ncap <= kl->cap || ncap > SIZE_MAX / sizeof(void *)) return -1;
        void **np = (void **)realloc(kl->ptrs, ncap * sizeof(void *));
        if (!np) return -1;
        kl->ptrs = np;
        kl->cap = ncap;
    }
    kl->ptrs[kl->len++] = p;
    return 0;
}

void tripi_eng_keep_add(KeepList *kl, void *p) {
    (void)eng_keep_add_checked(kl, p);
}

void tripi_eng_keep_free_all(KeepList *kl) {
    for (size_t i = 0; i < kl->len; i++) free(kl->ptrs[i]);
    free(kl->ptrs);
    kl->ptrs = NULL;
    kl->len = kl->cap = 0;
}

const char *tripi_eng_keep_strdup(KeepList *kl, const char *s) {
    if (!kl || !s || !s[0]) return NULL;
    char *copy = strdup(s);
    if (!copy) return NULL;
    if (eng_keep_add_checked(kl, copy) != 0) {
        free(copy);
        return NULL;
    }
    return copy;
}

/* Phase 3C: Each TriPiEngine owns an explicit TriPiRuntime *v4_rt and explicit
 * libtripi_v4 family handle (TriPiV4Dense / TriPiV4Moe / TriPiV4Q4 / TriPiV4GptOss /
 * TriPiV4Eagle3) with zero global thread-pool state or TLS context bindings.
 * Hardware /dev/aipu and GPU domains remain serialized via tripi_model_leases. */

void tripi_engine_config_default(TriPiEngineConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_threads         = 0;  /* 0 = planner auto (6 tiny dense, 8 MoE) */
    cfg->tmax              = 4096;
    cfg->kv_type           = -1; /* -1 = planner auto (Q8_0 on 30B/35B MoE, F16 otherwise) */
    cfg->pack_attn         = -1;
    cfg->pack_experts      = -1;
    cfg->load_mtp          = 1;
    cfg->cache_gib         = 16.0;
    cfg->staging_mib       = 128;
    cfg->io_queue_depth    = 32;
    cfg->quarantine_pct    = 10;
    cfg->npu_policy        = TRIPI_POLICY_AUTO;
    cfg->gpu_head_policy   = TRIPI_POLICY_OFF;
    cfg->gpu_shared_policy = TRIPI_POLICY_OFF;
    cfg->bounded_kv_policy = TRIPI_POLICY_OFF;
    cfg->eager_npu         = 0;
    cfg->lora_scale        = 1.0f;
}

void tripi_gen_params_default(TriPiGenParams *p) {
    memset(p, 0, sizeof(*p));
    p->max_new        = 128;
    p->temperature    = 0.0f;
    p->top_k          = 40;
    p->top_p          = 0.95f;
    p->repeat_penalty = 1.0f;
    p->seed           = 42ULL;
    p->mtp_k          = 3;
    p->pld_k          = 6;
    p->pld_min_n      = 3;
    p->eagle3_k       = 4;
    p->draft_vocab    = 65536;
    p->mtp_policy       = TRIPI_POLICY_OFF; /* Library default OFF; CLI/server opt into TRIPI_POLICY_AUTO */
    p->pld_policy       = TRIPI_POLICY_OFF;
    p->eagle3_policy    = TRIPI_POLICY_OFF;
    p->zaya_sf_policy   = TRIPI_POLICY_OFF; /* ZAYA1.5 16E top-1 MoE: AR+GPU head is 3.6x faster than M=24 SF; opt-in via --draft-heads */
    p->flung_stable_stop = -1;
}

bool tripi_engine_mtp_enabled(const TriPiEngine *eng, const TriPiGenParams *gp) {
    if (!eng || !gp || !eng->info.has_mtp) return false;
    if (eng->info.family != TRIPI_FAMILY_QWEN4 &&
        eng->info.family != TRIPI_FAMILY_MOE) return false;
    if (gp->temperature > 1e-6f || gp->repeat_penalty > 1.0001f || gp->max_new <= 1) return false;
    if (gp->mtp_policy == TRIPI_POLICY_ON) return true;
    if (gp->mtp_policy == TRIPI_POLICY_OFF) return gp->use_mtp;
    if (gp->mtp_policy == TRIPI_POLICY_AUTO) {
        return (eng->mtp_gguf == NULL && !eng->info.has_stream);
    }
    return false;
}

static bool eng_has_lora_request(const TriPiEngineConfig *cfg) {
    if (!cfg) return false;
    if (cfg->n_loras > 0) {
        for (int i = 0; i < cfg->n_loras && i < TRIPI_MAX_LORAS; i++) {
            if (cfg->lora_paths[i] && cfg->lora_paths[i][0]) return true;
        }
    }
    return (cfg->lora_path && cfg->lora_path[0]);
}

static bool eng_arch_is_dense27b_npu(const char *arch) {
    if (!arch) return false;
    return (strcmp(arch, "qwen35") == 0 || strcmp(arch, "quokka") == 0 ||
            strcmp(arch, "nanbeige") == 0 || strcmp(arch, "muse-glimmer") == 0);
}

static void eng_force_cpu_only(TriPiEngine *eng) {
    if (!eng) return;
    eng->unreserved_cpu_only   = true;
    eng->reserved_dev_mask     = TRIPI_LEASE_DEV_CPU;
    eng->cfg.npu_policy        = TRIPI_POLICY_OFF;
    eng->cfg.gpu_head_policy   = TRIPI_POLICY_OFF;
    eng->cfg.gpu_shared_policy = TRIPI_POLICY_OFF;
    eng->cfg.gpu_head_frac     = 0.0f;
    eng->cfg.eager_npu         = 0;
    eng->cfg.npu_cache_dir     = NULL;
    eng->w2_gpu_user_explicit  = false;
    eng->w2_pf_allow_npu       = 0;
    eng->w2_pf_allow_gpu       = 0;
    eng->w2_dec_allow_gpu      = 0;
    eng->plan.npu_available    = false;
    eng->plan.npu_enabled      = false;
    eng->plan.npu_lazy         = false;
    eng->plan.gpu_head_enabled = false;
    eng->plan.gpu_head_frac    = 0.0f;
}

static void eng_apply_reserved_mask(TriPiEngine *eng) {
    if (!eng) return;
    uint32_t m = eng->reserved_dev_mask;
    if ((m & TRIPI_LEASE_DEV_NPU) == 0u) {
        eng->cfg.npu_policy    = TRIPI_POLICY_OFF;
        eng->cfg.eager_npu     = 0;
        eng->cfg.npu_cache_dir = NULL;
        eng->w2_pf_allow_npu   = 0;
    }
    if ((m & TRIPI_LEASE_DEV_GPU_HEAD) == 0u) {
        eng->cfg.gpu_head_policy   = TRIPI_POLICY_OFF;
        eng->cfg.gpu_head_frac     = 0.0f;
        eng->w2_gpu_user_explicit  = false;
        eng->w2_pf_allow_gpu       = 0;
        eng->w2_dec_allow_gpu      = 0;
        eng->plan.gpu_head_enabled = false;
        eng->plan.gpu_head_frac    = 0.0f;
    }
    if ((m & TRIPI_LEASE_DEV_GPU_SHARED) == 0u) {
        eng->cfg.gpu_shared_policy = TRIPI_POLICY_OFF;
    }
}

/* S2: Resolve ALL accelerator requirements and validate incompatible configs BEFORE
 * opening any backend, probing caches, or touching /dev/aipu / Vulkan / VPU. */
static int eng_resolve_and_acquire_device_lease(TriPiEngine *eng,
                                                const char *arch,
                                                TriPiModelFamily target_fam,
                                                int ne) {
    if (!eng || !arch) return -1;
    bool has_lora_req = eng_has_lora_request(&eng->cfg);

    /* Reject incompatible configurations BEFORE attach */
    if (target_fam == TRIPI_FAMILY_GEMMA4 && eng->cfg.npu_policy == TRIPI_POLICY_OFF) {
        fprintf(stderr,
                "tripi_engine: error: arch=%s requires a Zhouyi V3 NPU TNPU bundle and cannot run with npu_policy=OFF\n",
                arch);
        return -1;
    }
    if (has_lora_req) {
        if (target_fam == TRIPI_FAMILY_GEMMA4) {
            fprintf(stderr,
                    "tripi_engine: error: runtime --lora requires CPU projection execution; "
                    "arch=%s runs fused TNPU0003/TNPU0004 binary graphs (use an offline-merged GGUF)\n",
                    arch);
            return -1;
        }
        if (target_fam == TRIPI_FAMILY_PIXELLM || target_fam == TRIPI_FAMILY_NEMOTRON_H) {
            fprintf(stderr, "tripi_engine: error: runtime --lora is not supported for arch=%s\n", arch);
            return -1;
        }
    }

    /* Strictly honor gpu_head_policy == OFF even if a positive gpu_head_frac was passed. */
    if (eng->cfg.gpu_head_policy == TRIPI_POLICY_OFF) {
        eng->cfg.gpu_head_frac    = 0.0f;
        eng->w2_gpu_user_explicit = false;
    } else {
        eng->w2_gpu_user_explicit = (eng->cfg.gpu_head_frac > 0.0f);
    }

    bool explicit_cpu_only = (eng->cfg.npu_policy == TRIPI_POLICY_OFF &&
                              eng->cfg.gpu_head_policy == TRIPI_POLICY_OFF &&
                              eng->cfg.gpu_shared_policy == TRIPI_POLICY_OFF);

    uint32_t mandatory_accel = 0u;
    uint32_t optional_accel  = 0u;

    /* 1. NPU requirements */
    if (target_fam == TRIPI_FAMILY_GEMMA4) {
        mandatory_accel |= TRIPI_LEASE_DEV_NPU;
    } else if (eng->cfg.npu_policy == TRIPI_POLICY_ON) {
        mandatory_accel |= TRIPI_LEASE_DEV_NPU;
    } else if (eng->cfg.npu_policy == TRIPI_POLICY_AUTO &&
               !has_lora_req && !eng->cfg.stream_experts) {
        bool can_auto_npu = (target_fam == TRIPI_FAMILY_FLUNG) ||
                            (target_fam == TRIPI_FAMILY_MOE && ne == 0 && eng_arch_is_dense27b_npu(arch)) ||
                            ((target_fam == TRIPI_FAMILY_MOE || target_fam == TRIPI_FAMILY_QWEN4) &&
                             eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0] &&
                             tripi_eng_arch_supports_tnpu_moe(arch));
        if (can_auto_npu) optional_accel |= TRIPI_LEASE_DEV_NPU;
    }

    /* 2. GPU LM-Head & GPU Chain requirements */
    if (target_fam != TRIPI_FAMILY_FLUNG && target_fam != TRIPI_FAMILY_PIXELLM) {
        if (eng->cfg.gpu_head_policy == TRIPI_POLICY_ON) {
            mandatory_accel |= TRIPI_LEASE_DEV_GPU_HEAD;
        } else if (eng->cfg.gpu_head_policy == TRIPI_POLICY_AUTO) {
            optional_accel |= TRIPI_LEASE_DEV_GPU_HEAD;
        }
    }
    if (target_fam == TRIPI_FAMILY_GEMMA4 && eng->cfg.gpu_head_policy != TRIPI_POLICY_OFF) {
        optional_accel |= (TRIPI_LEASE_DEV_GPU_CHAIN | TRIPI_LEASE_DEV_GPU_HEAD);
    }

    /* 3. GPU M=1 Shared-Expert Bank requirements (suppress TRIPI_GPU_SHARED env on explicit CPU-only) */
    if (!has_lora_req &&
        (target_fam == TRIPI_FAMILY_MOE || target_fam == TRIPI_FAMILY_QWEN4)) {
        if (eng->cfg.gpu_shared_policy == TRIPI_POLICY_ON) {
            mandatory_accel |= TRIPI_LEASE_DEV_GPU_SHARED;
        } else if (!explicit_cpu_only) {
            const char *gsh_env = getenv("TRIPI_GPU_SHARED");
            if (gsh_env && gsh_env[0] && atoi(gsh_env) > 0) {
                optional_accel |= TRIPI_LEASE_DEV_GPU_SHARED;
            }
        }
    }

    /* 4. Auxiliary ZAYA1.5 single-forward draft-head requirements (suppressed on explicit CPU-only).
     * Note: DFlash2 / DSpark drafters (cfg.drafter_path) run 100% on CPU NEON (zero Vulkan/GPU
     * or NPU calls) and therefore attach under the CPU lease without requiring GPU_AUX. */
    if (!explicit_cpu_only) {
        if (strcmp(arch, "zaya1") == 0) {
            const char *zenv = getenv("TRIPI_ZAYA_SF");
            if ((eng->cfg.draft_heads_path && eng->cfg.draft_heads_path[0]) ||
                (zenv && zenv[0] && atoi(zenv) > 0)) {
                optional_accel |= TRIPI_LEASE_DEV_GPU_AUX;
            }
        }
    }

    eng->mandatory_dev_mask = TRIPI_LEASE_DEV_CPU | mandatory_accel;
    char lerr[256] = {0};

    /* Case A: Pure CPU-only (no mandatory or opportunistic accelerator requested) */
    if ((mandatory_accel | optional_accel) == 0u) {
        if (tripi_dev_lease_acquire) {
            TriPiDevLeaseStatus st = tripi_dev_lease_acquire(TRIPI_LEASE_DEV_CPU, arch, &eng->dev_lease,
                                                             lerr, sizeof(lerr));
            if (st != TRIPI_DEV_LEASE_OK) {
                fprintf(stderr, "tripi_engine: error: cannot acquire CPU device lease for arch=%s: %s\n",
                        arch, lerr[0] ? lerr : tripi_dev_lease_status_str(st));
                return -1;
            }
        }
        eng_force_cpu_only(eng);
        return 0;
    }

    /* Case B: Mandatory accelerator reservation required BEFORE attach */
    if (mandatory_accel != 0u) {
        if (!tripi_dev_lease_acquire) {
            fprintf(stderr,
                    "tripi_engine: error: device lease registry unavailable for mandatory accelerator reservation (arch=%s)\n",
                    arch);
            return -1;
        }
        uint32_t qmask = tripi_dev_lease_quarantined_mask ? tripi_dev_lease_quarantined_mask() : 0u;
        if ((mandatory_accel & qmask) != 0u) {
            char qbuf[128] = {0};
            fprintf(stderr,
                    "tripi_engine: error: cannot load arch=%s: mandatory accelerator [%s] is quarantined after prior timeout/fault\n",
                    arch, tripi_dev_lease_domains_str ? tripi_dev_lease_domains_str(mandatory_accel & qmask, qbuf, sizeof(qbuf)) : "accel");
            return -1;
        }
        uint32_t req = TRIPI_LEASE_DEV_CPU | mandatory_accel | (optional_accel & ~qmask);
        TriPiDevLeaseStatus st = tripi_dev_lease_acquire(req, arch, &eng->dev_lease, lerr, sizeof(lerr));
        if (st != TRIPI_DEV_LEASE_OK) {
            fprintf(stderr, "tripi_engine: error: cannot reserve accelerator for arch=%s: %s\n",
                    arch, lerr[0] ? lerr : tripi_dev_lease_status_str(st));
            return -1;
        }
        eng->reserved_dev_mask   = eng->dev_lease.domains;
        eng->unreserved_cpu_only = false;
        eng_apply_reserved_mask(eng);
        return 0;
    }

    /* Case C: Opportunistic (AUTO) accelerator request — degrade cleanly to CPU-only if busy or quarantined */
    if (!tripi_dev_lease_acquire) {
        eng_force_cpu_only(eng);
        return 0;
    }
    uint32_t qmask = tripi_dev_lease_quarantined_mask ? tripi_dev_lease_quarantined_mask() : 0u;
    uint32_t try_opt = optional_accel & ~qmask;
    if (try_opt != 0u) {
        TriPiDevLeaseStatus st = tripi_dev_lease_acquire(TRIPI_LEASE_DEV_CPU | try_opt, arch,
                                                         &eng->dev_lease, lerr, sizeof(lerr));
        if (st == TRIPI_DEV_LEASE_OK) {
            eng->reserved_dev_mask   = eng->dev_lease.domains;
            eng->unreserved_cpu_only = false;
            eng_apply_reserved_mask(eng);
            return 0;
        }
        fprintf(stderr,
                "tripi_engine: note: opportunistic accelerator lease unavailable for arch=%s (%s); forcing CPU-only isolation\n",
                arch, lerr[0] ? lerr : tripi_dev_lease_status_str(st));
    }
    TriPiDevLeaseStatus cst = tripi_dev_lease_acquire(TRIPI_LEASE_DEV_CPU, arch, &eng->dev_lease,
                                                      lerr, sizeof(lerr));
    if (cst != TRIPI_DEV_LEASE_OK) {
        fprintf(stderr, "tripi_engine: error: cannot acquire CPU fallback lease for arch=%s: %s\n",
                arch, lerr[0] ? lerr : tripi_dev_lease_status_str(cst));
        return -1;
    }
    eng_force_cpu_only(eng);
    return 0;
}

static int load_gemma4(TriPiEngine *eng) {
    if (eng->unreserved_cpu_only || eng->cfg.npu_policy == TRIPI_POLICY_OFF ||
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) == 0u) {
        fprintf(stderr, "tripi_engine: error: Gemma-4 requires reserved Zhouyi V3 NPU lease\n");
        return -1;
    }
    double t_nv0 = tripi_eng_now_sec();
    if (!tripi_eng_discover_gemma4_cache(eng, eng->gemma4_dir)) {
        fprintf(stderr, "tripi_engine: no TNPU0003/TNPU0004 Gemma-4 bundle found (pass --npu-cache-dir)\n");
        return -1;
    }
    eng->info.load_timers.npu_validate_ms += (tripi_eng_now_sec() - t_nv0) * 1e3;
    bool allow_split = ((eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) != 0u &&
                        eng->cfg.npu_policy != TRIPI_POLICY_OFF);
    char gerr[256];
    eng->gemma4_runner = tripi_gemma4_open(eng->gemma4_dir, eng->gguf, eng->cfg.spv_dir,
                                           allow_split, gerr, sizeof(gerr));
    if (!eng->gemma4_runner) {
        fprintf(stderr, "tripi_engine: Gemma-4 NPU open failed (%s)\n", gerr);
        return -1;
    }
    TriPiGemma4Info gi;
    tripi_gemma4_info(eng->gemma4_runner, &gi);
    eng->info.load_timers.npu_open_ms       += gi.npu_open_s * 1e3;
    eng->info.load_timers.npu_gm_preload_ms += gi.npu_gm_preload_s * 1e3;
    eng->gemma4_wbuf_bytes                   = gi.npu_wbuf_bytes;
    eng->HC = 1;
    eng->info.family       = TRIPI_FAMILY_GEMMA4;
    eng->info.nl           = gi.nl;
    eng->info.H            = gi.H;
    eng->info.NH           = (gi.NH > 0) ? gi.NH : 8;
    eng->info.NKV          = (gi.NKV > 0) ? gi.NKV : 1;
    eng->info.HD           = (gi.hd_swa > 0) ? gi.hd_swa : 256;
    eng->info.FF           = (gi.FF > 0) ? gi.FF : 6144;
    eng->info.vocab        = gi.vocab;
    int g4_max_ctx         = (gi.max_ctx > 0) ? gi.max_ctx : 131072;
    eng->info.tmax         = (eng->cfg.tmax > g4_max_ctx) ? eng->cfg.tmax : g4_max_ctx;
    eng->info.kv_type      = 0;
    eng->info.kv_bytes     = gi.kv_payload_bytes;
    eng->info.has_npu      = true;
    eng->info.has_gpu_head = gi.has_gpu_head;

    eng->plan.npu_available      = true;
    eng->plan.npu_enabled        = true;
    eng->plan.npu_lazy           = false;
    eng->plan.gpu_head_enabled   = gi.has_gpu_head;
    eng->plan.bounded_kv_enabled = (gi.global_kv_window > 0);
    snprintf(eng->plan.npu_dir, sizeof(eng->plan.npu_dir), "%s", eng->gemma4_dir);
    return 0;
}


static int load_flung(TriPiEngine *eng) {
    TriPiFlungConfig fcfg;
    tripi_flung_config_default(&fcfg);
    fcfg.max_kv          = (eng->cfg.tmax > 0) ? eng->cfg.tmax : 4096;
    fcfg.kv_type         = (eng->cfg.kv_type == 0) ? TRIPI_FLUNG_KV_F16 : TRIPI_FLUNG_KV_Q8_0;
    fcfg.n_threads       = eng->cfg.n_threads;
    fcfg.prepack_weights = (eng->cfg.pack_attn == 0) ? 0 : 1;

    char err[256] = {0};
    eng->flung = tripi_flung_open_gguf(eng->gguf, &fcfg, err, sizeof(err));
    if (!eng->flung) {
        fprintf(stderr, "tripi_engine: flung load failed: %s\n", err[0] ? err : "unknown error");
        return -1;
    }

    if (!eng->unreserved_cpu_only &&
        eng->cfg.npu_policy != TRIPI_POLICY_OFF &&
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) != 0u &&
        tripi_eng_discover_dense27b_cache(eng, eng->dense27b_dir)) {
        char nerr[256] = {0};
        if (tripi_flung_attach_npu_dir(eng->flung, eng->dense27b_dir, nerr, sizeof(nerr)) == 0) {
            eng->plan.npu_available = true;
            eng->plan.npu_enabled   = true;
            eng->plan.npu_lazy      = false;
            snprintf(eng->plan.npu_dir, sizeof(eng->plan.npu_dir), "%s", eng->dense27b_dir);
        } else if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0]) {
            fprintf(stderr, "tripi_engine: warning: FLUNG NPU attach failed (%s); falling back to CPU\n",
                    nerr[0] ? nerr : "error");
        }
    }

    TriPiFlungInfo fi = {0};
    tripi_flung_info(eng->flung, &fi);
    eng->info.family   = TRIPI_FAMILY_FLUNG;
    eng->info.nl       = fi.nl;
    eng->info.H        = fi.H;
    eng->info.NH       = fi.NH;
    eng->info.NKV      = fi.NKV;
    eng->info.HD       = fi.HD;
    eng->info.NE       = 0;
    eng->info.TOPK     = 0;
    eng->info.FF       = fi.FF;
    eng->info.vocab    = fi.vocab;
    eng->info.tmax     = fi.max_kv;
    eng->info.kv_type  = (fi.kv_type == TRIPI_FLUNG_KV_Q8_0) ? 1 : 0;
    eng->info.kv_bytes = fi.kv_bytes;
    eng->info.has_npu  = (fi.has_npu != 0);
    eng->HC            = 1;
    return 0;
}

int tripi_eng_load_nemotron_h(TriPiEngine *eng) {
    if (!eng || !eng->gguf) return -1;
    TriPiNemotronHOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.max_seq_len = (eng->cfg.tmax > 0) ? eng->cfg.tmax : 8192;
    opts.n_threads   = eng->cfg.n_threads;
    opts.kv_type     = (eng->cfg.kv_type == 0) ? TRIPI_NH_KV_F16 : TRIPI_NH_KV_Q8_0;
    opts.chunk_size  = 128;

    char err[256] = {0};
    eng->nh_model = tripi_nh_open_gguf(eng->gguf, &opts, err, sizeof(err));
    if (!eng->nh_model) {
        fprintf(stderr, "tripi_engine: nemotron_h load failed: %s\n", err[0] ? err : "unknown error");
        return -1;
    }

    const TriPiNemotronHConfig *nc = tripi_nh_config(eng->nh_model);
    TriPiNemotronHStats ns;
    tripi_nh_stats(eng->nh_model, &ns);

    eng->info.family        = TRIPI_FAMILY_NEMOTRON_H;
    eng->info.nl            = nc->n_layers;
    eng->info.H             = nc->hidden_size;
    eng->info.NH            = nc->n_heads;
    eng->info.NKV           = nc->n_kv_heads;
    eng->info.HD            = nc->head_dim;
    eng->info.NE            = nc->n_experts;
    eng->info.TOPK          = nc->n_experts_used;
    eng->info.FF            = nc->moe_ff_size;
    eng->info.vocab         = nc->vocab_size;
    eng->info.tmax          = opts.max_seq_len;
    eng->info.kv_type       = (opts.kv_type == TRIPI_NH_KV_Q8_0) ? 1 : 0;
    eng->info.kv_bytes      = (uint64_t)(ns.kv_cache_bytes + ns.ssm_state_bytes);
    eng->info.has_recurrent = true;
    eng->HC                 = 1;
    eng->nh_logits_ready    = false;
    if (!eng->unreserved_cpu_only &&
        eng->cfg.gpu_head_policy != TRIPI_POLICY_OFF &&
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_HEAD) != 0u &&
        eng->cfg.gpu_head_frac > 0.0f) {
        const char *out_name = tripi_nh_output_tensor_name(eng->nh_model);
        const TriPiGgufTensor *out_t = tripi_gguf_find_tensor(eng->gguf, out_name);
        if (out_t) {
            if (tripi_eng_init_gpu_head(eng, out_t, eng->cfg.gpu_head_frac) == 0) {
                eng->plan.gpu_head_enabled = true;
                eng->plan.gpu_head_frac    = eng->cfg.gpu_head_frac;
            }
        }
    }
    if (eng->arch_desc) {
        eng->ops     = &eng->arch_desc->ops;
        eng->ops_ctx = eng;
    }
    return 0;
}

int tripi_eng_load_ideogram4_diag(TriPiEngine *eng) {
    const char *p = (eng && eng->cfg.gguf_path) ? eng->cfg.gguf_path : "(null)";
    struct stat st;
    bool exists = (p && p[0] && stat(p, &st) == 0);
    if (!exists) {
        fprintf(stderr,
                "tripi_engine: error: Ideogram 4 weights not found at '%s'. "
                "Provide a diffusers directory containing transformer/ and vae/diffusion_pytorch_model.safetensors "
                "via 'tripi-cli --image-backend ideogram4 --image-out out.png -m <dir> -p <prompt>' "
                "or 'tripi-server -m <dir>' (POST /v1/images/generations)\n",
                p);
    } else {
        fprintf(stderr,
                "tripi_engine: error: Ideogram 4 ('%s') is a text-to-image diffusion model, not an autoregressive LLM; "
                "use 'tripi-cli --image-backend ideogram4 --image-out out.png -m <dir> -p <prompt>' "
                "or 'tripi-server -m <dir>' (POST /v1/images/generations)\n",
                p);
    }
    return -1;
}

void tripi_eng_nh_ops_destroy(void *ctx) {
    TriPiEngine *eng = (TriPiEngine *)ctx;
    if (!eng) return;
    if (eng->nh_model) {
        tripi_nh_close(eng->nh_model);
        eng->nh_model = NULL;
    }
    eng->nh_logits_ready = false;
}

void tripi_eng_nh_ops_reset(void *ctx) {
    TriPiEngine *eng = (TriPiEngine *)ctx;
    if (!eng) return;
    if (eng->nh_model) tripi_nh_reset(eng->nh_model);
    eng->nh_logits_ready = false;
}

static int32_t tripi_eng_run_nh_head(TriPiEngine *eng, const float *h_raw) {
    if (!eng || !eng->nh_model || !h_raw || !eng->x_raw_buf) return -1;
    float *h_norm = eng->x_raw_buf;
    if (tripi_nh_normalize_output(eng->nh_model, h_raw, h_norm) != 0) return -1;
    bool gpu_q = eng->gpu_head_faulted ||
                 (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_GPU_HEAD));
    if (eng->gpu_head.active && !gpu_q) {
        bool tracked_job = false;
        if (eng->dev_lease.active && (eng->dev_lease.domains & TRIPI_LEASE_DEV_GPU_HEAD) != 0u &&
            tripi_dev_lease_job_begin) {
            if (tripi_dev_lease_job_begin(&eng->dev_lease, TRIPI_LEASE_DEV_GPU_HEAD) == TRIPI_DEV_LEASE_OK) {
                tracked_job = true;
            } else {
                goto nh_cpu_full;
            }
        }
        GpuHeadState *gh = &eng->gpu_head;
        gh->head_launch(h_norm, NULL, 0.0f, 1);
        float cval = -3.4e38f;
        int32_t cid = -1;
        if (gh->cpu_r0 < gh->cpu_r1) {
            (void)tripi_nh_head_slice(eng->nh_model, h_norm, gh->cpu_r0, gh->cpu_r1, &cval, &cid);
        }
        float gmax[8], cmax[8];
        int32_t gid[8], cidl[8];
        double gms = 0.0, cms = 0.0;
        gh->head_wait(1, gmax, gid, cmax, cidl, &gms, &cms);
        if (tracked_job && tripi_dev_lease_job_end) (void)tripi_dev_lease_job_end(&eng->dev_lease);
        if (gid[0] >= 0) {
            eng->run_gpu_head_dispatches++;
            if (cid < 0 || gmax[0] > cval || (gmax[0] == cval && gid[0] < cid)) {
                return gid[0];
            }
            return cid;
        }
        eng->gpu_head_faulted = true;
        if (tripi_dev_lease_quarantine) {
            tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_GPU_HEAD, TRIPI_DEV_FAULT_GPU_HEAD_TIMEOUT,
                                       "GPU LM-head returned invalid token id on nemotron_h");
        }
    }
nh_cpu_full:;
    float cval = -3.4e38f;
    int32_t cid = -1;
    if (tripi_nh_head_slice(eng->nh_model, h_norm, 0, eng->info.vocab, &cval, &cid) != 0) return -1;
    return cid;
}

int tripi_eng_nh_ops_prefill(void *ctx, const int32_t *ids, const float *embeds_opt,
                             int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    TriPiEngine *eng = (TriPiEngine *)ctx;
    if (!eng || !eng->nh_model || !ids || n <= 0 || pos0 < 0) return TRIPI_OPS_ERR_INVAL;
    if (embeds_opt != NULL) return TRIPI_OPS_ERR_UNSUPPORTED;
    int32_t cur_pos = tripi_nh_pos(eng->nh_model);
    if (pos0 == 0) {
        if (cur_pos != 0) tripi_nh_reset(eng->nh_model);
    } else if (pos0 != cur_pos) {
        return TRIPI_OPS_ERR_INVAL;
    }
    eng->nh_logits_ready = false;
    int rc = tripi_nh_prefill(eng->nh_model, ids, n, NULL, NULL);
    if (rc != 0) return TRIPI_OPS_ERR_BACKEND;
    const float *lh = tripi_nh_last_hidden(eng->nh_model);
    if (out_h && eng->info.H > 0) {
        if (lh) memcpy(out_h, lh, (size_t)eng->info.H * sizeof(float));
        else    memset(out_h, 0, (size_t)eng->info.H * sizeof(float));
    }
    int32_t tok = -1;
    if (do_head && lh) {
        tok = tripi_eng_run_nh_head(eng, lh);
        if (tok < 0) return TRIPI_OPS_ERR_BACKEND;
    }
    if (out_tok) *out_tok = do_head ? tok : -1;
    return TRIPI_OPS_OK;
}

int tripi_eng_nh_ops_step(void *ctx, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    TriPiEngine *eng = (TriPiEngine *)ctx;
    if (!eng || !eng->nh_model || pos < 0 || pos != tripi_nh_pos(eng->nh_model)) {
        return TRIPI_OPS_ERR_INVAL;
    }
    eng->nh_logits_ready = false;
    int rc = tripi_nh_decode_step(eng->nh_model, tok, NULL, NULL);
    if (rc != 0) return TRIPI_OPS_ERR_BACKEND;
    const float *lh = tripi_nh_last_hidden(eng->nh_model);
    if (out_h && eng->info.H > 0) {
        if (lh) memcpy(out_h, lh, (size_t)eng->info.H * sizeof(float));
        else    memset(out_h, 0, (size_t)eng->info.H * sizeof(float));
    }
    int32_t nt = lh ? tripi_eng_run_nh_head(eng, lh) : -1;
    if (nt < 0) return TRIPI_OPS_ERR_BACKEND;
    if (out_tok) *out_tok = nt;
    return TRIPI_OPS_OK;
}

/* CHSP v1/v2 hybrid-state wrappers. Restore clears nh_logits_ready so a stale
 * head result can never survive a state page being written into the model. */
size_t tripi_engine_nh_chsp_layer_pattern(const TriPiEngine *eng, char *out, size_t cap) {
    if (out && cap > 0u) out[0] = '\0';
    if (!eng || !eng->nh_model || !tripi_nh_chsp_layer_pattern) return 0u;
    return tripi_nh_chsp_layer_pattern(eng->nh_model, out, cap);
}

size_t tripi_engine_nh_chsp_size_ex(const TriPiEngine *eng,
                                    TriPiHybridRecurrentQuant rq,
                                    size_t position_contract_len,
                                    size_t layer_pattern_len) {
    if (!eng || !eng->nh_model) return 0u;
    if (tripi_nh_chsp_size_ex) {
        return tripi_nh_chsp_size_ex(eng->nh_model, (int)rq, position_contract_len, layer_pattern_len);
    }
    if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
        return tripi_nh_chsp_size(eng->nh_model, position_contract_len, layer_pattern_len);
    }
    return 0u;
}

size_t tripi_engine_nh_chsp_size(const TriPiEngine *eng,
                               size_t position_contract_len,
                               size_t layer_pattern_len) {
    if (!eng || !eng->nh_model) return 0u;
    return tripi_nh_chsp_size(eng->nh_model, position_contract_len, layer_pattern_len);
}

int tripi_engine_nh_chsp_serialize_ex(const TriPiEngine *eng,
                                      TriPiHybridRecurrentQuant rq,
                                      const uint8_t model_fp[32],
                                      const uint8_t tok_fp[32],
                                      const uint8_t adapter_fp[32],
                                      const uint8_t prefix_sha[32],
                                      const char *position_contract,
                                      const char *layer_pattern,
                                      uint8_t *out_buf,
                                      size_t out_cap,
                                      size_t *out_len,
                                      char *err,
                                      size_t err_cap) {
    if (out_len) *out_len = 0u;
    if (err && err_cap > 0u) err[0] = '\0';
    if (!eng || !eng->nh_model) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "CHSP: engine has no Nemotron-H model");
        return TRIPI_OPS_ERR_INVAL;
    }
    if (tripi_nh_chsp_serialize_ex) {
        return tripi_nh_chsp_serialize_ex(eng->nh_model, (int)rq, model_fp, tok_fp, adapter_fp, prefix_sha,
                                          position_contract, layer_pattern, out_buf, out_cap, out_len,
                                          err, err_cap);
    }
    if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
        return tripi_nh_chsp_serialize(eng->nh_model, model_fp, tok_fp, adapter_fp, prefix_sha,
                                       position_contract, layer_pattern, out_buf, out_cap, out_len);
    }
    if (err && err_cap > 0u) snprintf(err, err_cap, "CHSP: v2 recurrent quant codec unavailable");
    return TRIPI_OPS_ERR_UNSUPPORTED;
}

int tripi_engine_nh_chsp_serialize(const TriPiEngine *eng,
                                const uint8_t model_fp[32],
                                const uint8_t tok_fp[32],
                                const uint8_t adapter_fp[32],
                                const uint8_t prefix_sha[32],
                                const char *position_contract,
                                const char *layer_pattern,
                                uint8_t *out_buf,
                                size_t out_cap,
                                size_t *out_len) {
    if (!eng || !eng->nh_model) return TRIPI_OPS_ERR_INVAL;
    return tripi_nh_chsp_serialize(eng->nh_model, model_fp, tok_fp, adapter_fp, prefix_sha,
                                   position_contract, layer_pattern, out_buf, out_cap, out_len);
}

int tripi_engine_nh_chsp_validate(const TriPiEngine *eng,
                               const uint8_t *buf,
                               size_t len,
                               const uint8_t expected_model_fp[32],
                               const uint8_t expected_tok_fp[32],
                               const uint8_t expected_adapter_fp[32],
                               char *err,
                               size_t err_cap) {
    if (!eng || !eng->nh_model) return TRIPI_OPS_ERR_INVAL;
    return tripi_nh_chsp_validate(eng->nh_model, buf, len, expected_model_fp,
                                  expected_tok_fp, expected_adapter_fp, err, err_cap);
}

int tripi_engine_nh_chsp_restore(TriPiEngine *eng,
                              const uint8_t *buf,
                              size_t len,
                              const uint8_t expected_model_fp[32],
                              const uint8_t expected_tok_fp[32],
                              const uint8_t expected_adapter_fp[32],
                              char *err,
                              size_t err_cap) {
    if (!eng || !eng->nh_model) return TRIPI_OPS_ERR_INVAL;
    eng->nh_logits_ready = false;
    return tripi_nh_chsp_restore(eng->nh_model, buf, len, expected_model_fp, expected_tok_fp,
                                 expected_adapter_fp, err, err_cap);
}

int tripi_engine_nh_chsp_restore_attn_only(TriPiEngine *eng,
                                        const uint8_t *buf,
                                        size_t len,
                                        const uint8_t expected_model_fp[32],
                                        const uint8_t expected_tok_fp[32],
                                        const uint8_t expected_adapter_fp[32],
                                        char *err,
                                        size_t err_cap) {
    if (!eng || !eng->nh_model) return TRIPI_OPS_ERR_INVAL;
    eng->nh_logits_ready = false;
    return tripi_nh_chsp_restore_attn_only(eng->nh_model, buf, len, expected_model_fp,
                                           expected_tok_fp, expected_adapter_fp, err, err_cap);
}

/* ---------------------------------------------------------------------------
 * Qwen4 `MHSP` v1 hybrid-state wrappers.
 *
 * Single-stream Qwen4 prefill/decode runs against the LIVE Q4 state (the same
 * state tripi_v4_q4_prefill()/tripi_v4_q4_reset_kv() operate on), so a page is
 * validated and staged into the reserved hybrid scratch slot, copied into live
 * state, and the scratch slot is reset before returning. Capture mirrors that
 * direction. Live Qwen4 state carries no position counter, so callers pass the
 * live position explicitly.
 *
 * Every entry point fails closed: wrong family, busy scratch slot, invalid page,
 * or a staging/load failure all leave live state untouched (or explicitly
 * reset by tripi_engine_q4_mhsp_reset_slot()).
 * ------------------------------------------------------------------------- */
#define TRIPI_Q4_HYBRID_SCRATCH_SLOT 15

static int eng_q4_mhsp_scratch_free(const TriPiV4Q4 *q4) {
    /* tripi_v4_q4_slot_get_pos() returns -1 for an unallocated/invalid slot,
     * and 0 for an empty slot after tripi_v4_q4_slot_reset(). */
    return tripi_v4_q4_slot_get_pos(q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT) <= 0;
}

static bool eng_moe_supports_mhsp(const struct TriPiEngine *eng) {
    return eng && eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe &&
           tripi_info_supports_q4_mhsp(&eng->info) &&
           tripi_v4_moe_supports_mhsp && tripi_v4_moe_supports_mhsp(eng->v4_moe) != 0;
}

static int eng_q4_mhsp_stage_restore(struct TriPiEngine *eng,
                                     const uint8_t *buf,
                                     size_t len,
                                     const uint8_t expected_model_fp[32],
                                     const uint8_t expected_tok_fp[32],
                                     const uint8_t expected_adapter_fp[32],
                                     int qsa_only,
                                     int *out_n_pos,
                                     char *err,
                                     size_t err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (!eng || !buf || len == 0 || !expected_model_fp || !expected_tok_fp) return TRIPI_OPS_ERR_INVAL;
    if (eng_moe_supports_mhsp(eng)) {
        if ((!qsa_only && !tripi_v4_moe_mhsp_restore) ||
            (qsa_only && !tripi_v4_moe_mhsp_restore_qsa_only)) {
            return TRIPI_OPS_ERR_UNSUPPORTED;
        }
        int n_pos = 0;
        int rc = qsa_only
               ? tripi_v4_moe_mhsp_restore_qsa_only(eng->v4_moe, buf, len, expected_model_fp,
                                                    expected_tok_fp, expected_adapter_fp,
                                                    NULL, &n_pos, err, err_cap)
               : tripi_v4_moe_mhsp_restore(eng->v4_moe, buf, len, expected_model_fp,
                                           expected_tok_fp, expected_adapter_fp,
                                           NULL, &n_pos, err, err_cap);
        if (rc != 0) {
            if (err && err_cap > 0 && !err[0]) {
                snprintf(err, err_cap, "v4_moe hybrid page rejected (rc=%d)", rc);
            }
            return TRIPI_OPS_ERR_INVAL;
        }
        if (out_n_pos) *out_n_pos = n_pos;
        return TRIPI_OPS_OK;
    }
    if (eng->info.family != TRIPI_FAMILY_QWEN4 || !eng->v4_q4) return TRIPI_OPS_ERR_UNSUPPORTED;
    /* Validate the whole page (geometry, page tmax, model/tokenizer/adapter fingerprints)
     * before any slot or live state is touched. */
    if (tripi_v4_q4_mhsp_validate(eng->v4_q4, buf, len, expected_model_fp, expected_tok_fp,
                                  expected_adapter_fp, err, err_cap) != 0) {
        return TRIPI_OPS_ERR_INVAL;
    }
    if (!eng_q4_mhsp_scratch_free(eng->v4_q4)) {
        if (err && err_cap > 0) snprintf(err, err_cap, "qwen4 hybrid scratch slot busy");
        return TRIPI_OPS_ERR_INVAL;
    }
    int n_pos = 0;
    int rc = qsa_only
           ? tripi_v4_q4_slot_mhsp_restore_qsa_only(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT, buf, len,
                                                    expected_model_fp, expected_tok_fp, NULL, &n_pos)
           : tripi_v4_q4_slot_mhsp_restore(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT, buf, len,
                                           expected_model_fp, expected_tok_fp, NULL, &n_pos);
    if (rc != 0) {
        (void)tripi_v4_q4_slot_reset(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT);
        if (err && err_cap > 0) snprintf(err, err_cap, "qwen4 hybrid page rejected (rc=%d)", rc);
        return TRIPI_OPS_ERR_INVAL;
    }
    int loaded_pos = 0;
    int lrc = tripi_v4_q4_slot_load(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT, &loaded_pos, eng->h_nextn_buf);
    /* Never leave page bytes behind in the staging slot. */
    (void)tripi_v4_q4_slot_reset(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT);
    if (lrc != 0 || loaded_pos != n_pos) {
        if (err && err_cap > 0) snprintf(err, err_cap, "qwen4 hybrid live load failed");
        return TRIPI_OPS_ERR_BACKEND;
    }
    if (out_n_pos) *out_n_pos = n_pos;
    return TRIPI_OPS_OK;
}

size_t tripi_engine_q4_mhsp_size_ex(struct TriPiEngine *eng,
                                    int n_pos,
                                    TriPiHybridRecurrentQuant rq) {
    if (!eng || n_pos <= 0) return 0;
    if (eng_moe_supports_mhsp(eng)) {
        return tripi_v4_moe_mhsp_size_ex ? tripi_v4_moe_mhsp_size_ex(eng->v4_moe, n_pos, rq) : 0u;
    }
    if (eng->info.family != TRIPI_FAMILY_QWEN4 || !eng->v4_q4) return 0;
    if (!eng_q4_mhsp_scratch_free(eng->v4_q4)) return 0;
    if (eng->h_nextn_buf) tripi_v4_q4_get_h_nextn(eng->v4_q4, -1, eng->h_nextn_buf);
    if (tripi_v4_q4_slot_save(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT, n_pos, eng->h_nextn_buf) != 0) return 0;
    size_t need = 0u;
    if (tripi_v4_q4_slot_mhsp_size_ex) {
        need = tripi_v4_q4_slot_mhsp_size_ex(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT, rq);
    } else if (rq == TRIPI_HYBRID_RECURRENT_FP32) {
        need = tripi_v4_q4_slot_mhsp_size(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT);
    }
    (void)tripi_v4_q4_slot_reset(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT);
    return need;
}

size_t tripi_engine_q4_mhsp_size(struct TriPiEngine *eng, int n_pos) {
    return tripi_engine_q4_mhsp_size_ex(eng, n_pos, TRIPI_HYBRID_RECURRENT_FP32);
}

int tripi_engine_q4_mhsp_serialize_ex(struct TriPiEngine *eng,
                                      int n_pos,
                                      TriPiHybridRecurrentQuant rq,
                                      const uint8_t model_fp[32],
                                      const uint8_t tok_fp[32],
                                      const uint8_t adapter_fp_opt[32],
                                      const uint8_t prefix_sha_opt[32],
                                      uint8_t *out_buf,
                                      size_t out_cap,
                                      size_t *out_len,
                                      char *err,
                                      size_t err_cap) {
    if (out_len) *out_len = 0;
    if (err && err_cap > 0u) err[0] = '\0';
    if (!eng || !out_buf || out_cap == 0 || !model_fp || !tok_fp || n_pos <= 0) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP: invalid argument");
        return TRIPI_OPS_ERR_INVAL;
    }
    if (eng_moe_supports_mhsp(eng)) {
        if (!tripi_v4_moe_mhsp_serialize_ex) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP: v4_moe codec unavailable");
            return TRIPI_OPS_ERR_UNSUPPORTED;
        }
        int rc = tripi_v4_moe_mhsp_serialize_ex(eng->v4_moe, n_pos, rq,
                                                model_fp, tok_fp, adapter_fp_opt, prefix_sha_opt,
                                                out_buf, out_cap, out_len, err, err_cap);
        return rc == 0 ? TRIPI_OPS_OK : TRIPI_OPS_ERR_BACKEND;
    }
    if (eng->info.family != TRIPI_FAMILY_QWEN4 || !eng->v4_q4) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP: model is not Qwen4");
        return TRIPI_OPS_ERR_UNSUPPORTED;
    }
    if (!tripi_v4_q4_slot_mhsp_serialize_ex && rq != TRIPI_HYBRID_RECURRENT_FP32) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP: v2 recurrent quant codec unavailable");
        return TRIPI_OPS_ERR_UNSUPPORTED;
    }
    if (!eng_q4_mhsp_scratch_free(eng->v4_q4)) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "qwen4 hybrid scratch slot busy");
        return TRIPI_OPS_ERR_INVAL;
    }
    if (eng->h_nextn_buf) tripi_v4_q4_get_h_nextn(eng->v4_q4, -1, eng->h_nextn_buf);
    if (tripi_v4_q4_slot_save(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT, n_pos, eng->h_nextn_buf) != 0) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP: failed to save live Qwen4 state");
        return TRIPI_OPS_ERR_BACKEND;
    }
    int rc = tripi_v4_q4_slot_mhsp_serialize_ex
           ? tripi_v4_q4_slot_mhsp_serialize_ex(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT, rq,
                                                model_fp, tok_fp, adapter_fp_opt, prefix_sha_opt,
                                                out_buf, out_cap, out_len, err, err_cap)
           : tripi_v4_q4_slot_mhsp_serialize(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT,
                                             model_fp, tok_fp, adapter_fp_opt, prefix_sha_opt,
                                             out_buf, out_cap, out_len);
    (void)tripi_v4_q4_slot_reset(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT);
    return rc == 0 ? TRIPI_OPS_OK : TRIPI_OPS_ERR_BACKEND;
}

int tripi_engine_q4_mhsp_serialize(struct TriPiEngine *eng,
                                int n_pos,
                                const uint8_t model_fp[32],
                                const uint8_t tok_fp[32],
                                const uint8_t adapter_fp_opt[32],
                                const uint8_t prefix_sha_opt[32],
                                uint8_t *out_buf,
                                size_t out_cap,
                                size_t *out_len) {
    return tripi_engine_q4_mhsp_serialize_ex(eng, n_pos, TRIPI_HYBRID_RECURRENT_FP32,
                                             model_fp, tok_fp, adapter_fp_opt, prefix_sha_opt,
                                             out_buf, out_cap, out_len, NULL, 0u);
}

size_t tripi_engine_q4_mhsp_size_v3(struct TriPiEngine *eng,
                                    int n_pos,
                                    TriPiHybridRecurrentQuant rq,
                                    const TriPiHybridMmMeta *mm_ext) {
    if (!eng || n_pos <= 0 || !mm_ext) return 0u;
    if (eng_moe_supports_mhsp(eng)) {
        return tripi_v4_moe_mhsp_size_v3 ? tripi_v4_moe_mhsp_size_v3(eng->v4_moe, n_pos, rq, mm_ext) : 0u;
    }
    return 0u;
}

int tripi_engine_q4_mhsp_serialize_v3(struct TriPiEngine *eng,
                                      int n_pos,
                                      TriPiHybridRecurrentQuant rq,
                                      const TriPiHybridMmMeta *mm_ext,
                                      const uint8_t model_fp[32],
                                      const uint8_t tok_fp[32],
                                      const uint8_t adapter_fp_opt[32],
                                      const uint8_t prefix_sha_opt[32],
                                      uint8_t *out_buf,
                                      size_t out_cap,
                                      size_t *out_len,
                                      char *err,
                                      size_t err_cap) {
    if (out_len) *out_len = 0u;
    if (err && err_cap > 0u) err[0] = '\0';
    if (!eng || !out_buf || out_cap == 0u || !model_fp || !tok_fp || !mm_ext || n_pos <= 0) {
        if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3: invalid argument");
        return TRIPI_OPS_ERR_INVAL;
    }
    if (eng_moe_supports_mhsp(eng)) {
        if (!tripi_v4_moe_mhsp_serialize_v3) {
            if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3: v4_moe codec unavailable");
            return TRIPI_OPS_ERR_UNSUPPORTED;
        }
        int rc = tripi_v4_moe_mhsp_serialize_v3(eng->v4_moe, n_pos, rq, mm_ext,
                                                model_fp, tok_fp, adapter_fp_opt, prefix_sha_opt,
                                                out_buf, out_cap, out_len, err, err_cap);
        return rc == 0 ? TRIPI_OPS_OK : TRIPI_OPS_ERR_BACKEND;
    }
    if (err && err_cap > 0u) snprintf(err, err_cap, "MHSP v3: model does not support multimodal hybrid pages");
    return TRIPI_OPS_ERR_UNSUPPORTED;
}

int tripi_engine_q4_mhsp_validate(struct TriPiEngine *eng,
                              const uint8_t *buf,
                              size_t len,
                              const uint8_t expected_model_fp[32],
                              const uint8_t expected_tok_fp[32],
                              const uint8_t expected_adapter_fp[32],
                              char *err,
                              size_t err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (!eng || !buf || len == 0 || !expected_model_fp || !expected_tok_fp) return TRIPI_OPS_ERR_INVAL;
    if (eng_moe_supports_mhsp(eng)) {
        if (!tripi_v4_moe_mhsp_validate) return TRIPI_OPS_ERR_UNSUPPORTED;
        return tripi_v4_moe_mhsp_validate(eng->v4_moe, buf, len, expected_model_fp, expected_tok_fp,
                                          expected_adapter_fp, err, err_cap) == 0
             ? TRIPI_OPS_OK : TRIPI_OPS_ERR_INVAL;
    }
    if (eng->info.family != TRIPI_FAMILY_QWEN4 || !eng->v4_q4) return TRIPI_OPS_ERR_UNSUPPORTED;
    /* Pure: validates the page against the served spec without touching any slot. */
    return tripi_v4_q4_mhsp_validate(eng->v4_q4, buf, len, expected_model_fp, expected_tok_fp,
                                     expected_adapter_fp, err, err_cap) == 0
         ? TRIPI_OPS_OK : TRIPI_OPS_ERR_INVAL;
}

int tripi_engine_q4_mhsp_restore(struct TriPiEngine *eng,
                              const uint8_t *buf,
                              size_t len,
                              const uint8_t expected_model_fp[32],
                              const uint8_t expected_tok_fp[32],
                              const uint8_t expected_adapter_fp[32],
                              int *out_n_pos,
                              char *err,
                              size_t err_cap) {
    return eng_q4_mhsp_stage_restore(eng, buf, len, expected_model_fp, expected_tok_fp,
                                     expected_adapter_fp, 0, out_n_pos, err, err_cap);
}

int tripi_engine_q4_mhsp_restore_qsa_only(struct TriPiEngine *eng,
                                       const uint8_t *buf,
                                       size_t len,
                                       const uint8_t expected_model_fp[32],
                                       const uint8_t expected_tok_fp[32],
                                       const uint8_t expected_adapter_fp[32],
                                       int *out_n_pos,
                                       char *err,
                                       size_t err_cap) {
    return eng_q4_mhsp_stage_restore(eng, buf, len, expected_model_fp, expected_tok_fp,
                                     expected_adapter_fp, 1, out_n_pos, err, err_cap);
}

void tripi_engine_q4_mhsp_reset_slot(struct TriPiEngine *eng) {
    if (!eng) return;
    if (eng_moe_supports_mhsp(eng)) {
        tripi_v4_moe_reset_kv(eng->v4_moe);
        if (eng->info.has_mtp) tripi_v4_moe_mtp_reset_kv(eng->v4_moe);
        tripi_engine_clear_mrope(eng);
        tripi_eng_clear_backend_err(eng);
        return;
    }
    if (eng->info.family != TRIPI_FAMILY_QWEN4 || !eng->v4_q4) return;
    tripi_v4_q4_reset_kv(eng->v4_q4);
    tripi_v4_q4_mtp_reset(eng->v4_q4);
    if (eng->h_nextn_buf && eng->HC > 0 && eng->info.H > 0) {
        memset(eng->h_nextn_buf, 0, (size_t)eng->HC * (size_t)eng->info.H * sizeof(float));
    }
    (void)tripi_v4_q4_slot_reset(eng->v4_q4, TRIPI_Q4_HYBRID_SCRATCH_SLOT);
    tripi_eng_clear_backend_err(eng);
}

void tripi_engine_nh_chsp_reset(struct TriPiEngine *eng) {
    if (!eng || !eng->nh_model) return;
    tripi_nh_reset(eng->nh_model);
    eng->nh_logits_ready = false;
}

int32_t tripi_engine_nh_chsp_pos(const struct TriPiEngine *eng) {
    if (!eng || !eng->nh_model) return -1;
    return tripi_nh_pos(eng->nh_model);
}

int tripi_eng_nh_ops_body_step(void *ctx, int32_t tok, int pos, float *out_h) {
    TriPiEngine *eng = (TriPiEngine *)ctx;
    if (!eng || !eng->nh_model || pos < 0 || pos != tripi_nh_pos(eng->nh_model)) {
        return TRIPI_OPS_ERR_INVAL;
    }
    eng->nh_logits_ready = false;
    int rc = tripi_nh_decode_step(eng->nh_model, tok, NULL, NULL);
    if (rc != 0) return TRIPI_OPS_ERR_BACKEND;
    if (out_h && eng->info.H > 0) {
        const float *lh = tripi_nh_last_hidden(eng->nh_model);
        if (lh) memcpy(out_h, lh, (size_t)eng->info.H * sizeof(float));
        else    memset(out_h, 0, (size_t)eng->info.H * sizeof(float));
    }
    return TRIPI_OPS_OK;
}

int tripi_eng_nh_ops_logits(void *ctx, const float *h, float *out_logits) {
    TriPiEngine *eng = (TriPiEngine *)ctx;
    if (!eng || !eng->nh_model || !h || !out_logits) return TRIPI_OPS_ERR_INVAL;
    if (tripi_nh_logits_from_hidden(eng->nh_model, h, out_logits) != 0) {
        return TRIPI_OPS_ERR_BACKEND;
    }
    return TRIPI_OPS_OK;
}

static void eng_sync_resolved_phase_threads_init(TriPiEngine *eng);
static pthread_mutex_t g_phase_thr_fallback_mu = PTHREAD_MUTEX_INITIALIZER;

static TriPiEngine *create_pixellm_engine(TriPiEngine *eng, double t0) {
    if (eng_has_lora_request(&eng->cfg)) {
        fprintf(stderr, "tripi_engine: error: runtime --lora is not supported for arch=pixellm\n");
        tripi_engine_destroy(eng);
        return NULL;
    }
    if (tripi_dev_lease_acquire) {
        char lerr[256] = {0};
        TriPiDevLeaseStatus st = tripi_dev_lease_acquire(TRIPI_LEASE_DEV_CPU, "pixellm", &eng->dev_lease,
                                                         lerr, sizeof(lerr));
        if (st != TRIPI_DEV_LEASE_OK) {
            fprintf(stderr, "tripi_engine: error: cannot acquire CPU lease for pixellm: %s\n",
                    lerr[0] ? lerr : tripi_dev_lease_status_str(st));
            tripi_engine_destroy(eng);
            return NULL;
        }
    }
    eng_force_cpu_only(eng);

    TriPiPixelConfig pcfg;
    tripi_pixel_config_default(&pcfg);
    pcfg.n_threads     = eng->cfg.n_threads;
    pcfg.quant_mode    = eng->cfg.pixel_quant_mode;
    pcfg.strict_parity = eng->cfg.pixel_strict_parity;

    char err[256] = {0};
    double t_st0 = tripi_eng_now_sec();
    eng->pixel_model = tripi_pixel_open(eng->cfg.gguf_path, &pcfg, err, sizeof(err));
    if (!eng->pixel_model) {
        fprintf(stderr, "tripi_engine: pixellm load failed: %s\n", err[0] ? err : "unknown error");
        tripi_engine_destroy(eng);
        return NULL;
    }
    eng->pixel_state = tripi_pixel_state_create(eng->pixel_model);
    if (!eng->pixel_state) {
        fprintf(stderr, "tripi_engine: pixellm state alloc failed\n");
        tripi_engine_destroy(eng);
        return NULL;
    }
    eng->info.load_timers.gguf_open_ms = (tripi_eng_now_sec() - t_st0) * 1e3;

    TriPiPixelInfo pi = {0};
    tripi_pixel_get_info(eng->pixel_model, &pi);

    double t_tk0 = tripi_eng_now_sec();
    eng->tok = tripi_tok_create_byte_identity("pixellm", pi.eos_id);
    if (!eng->tok) {
        tripi_engine_destroy(eng);
        return NULL;
    }
    eng->info.load_timers.tok_init_ms = (tripi_eng_now_sec() - t_tk0) * 1e3;

    eng->info.family   = TRIPI_FAMILY_PIXELLM;
    snprintf(eng->info.arch, sizeof(eng->info.arch), "pixellm");
    snprintf(eng->info.default_template, sizeof(eng->info.default_template), "%s",
             tripi_tok_default_template(eng->tok));
    eng->info.nl       = pi.global_layers * pi.global_loops;
    eng->info.H        = pi.global_dim;
    eng->info.NH       = pi.global_heads;
    eng->info.NKV      = pi.global_heads;
    eng->info.HD       = (pi.global_heads > 0) ? (pi.global_dim / pi.global_heads) : 64;
    eng->info.NE       = 0;
    eng->info.TOPK     = 0;
    eng->info.FF       = (pi.global_dim * 11) / 4;
    eng->info.vocab    = pi.vocab_size;
    eng->info.tmax          = pi.max_bytes;
    eng->info.kv_type       = 0;
    eng->info.max_batch_cap = 64; /* PixelLM stage-grouped continuous batching supports B=1..64 */
    /* 24 virtual global KV layers (7 x 128 x 64 x 2 BF16) + 6 local KV layers (4 x 2 x 64 x 2 BF16) */
    eng->info.kv_bytes = 5505024ULL + 12288ULL;
    eng->info.num_loops = pi.global_loops;
    eng->HC            = 1;
    eng->logits_buf = (float *)tripi_eng_aligned64_alloc((size_t)TRIPI_PIXEL_VOCAB_SIZE * sizeof(float));
    if (!eng->logits_buf) {
        tripi_engine_destroy(eng);
        return NULL;
    }

    /* Compute model fingerprint from model.safetensors if accessible */
    char st_path[1024];
    struct stat st_sb;
    if (stat(eng->cfg.gguf_path, &st_sb) == 0 && S_ISDIR(st_sb.st_mode)) {
        snprintf(st_path, sizeof(st_path), "%s/model.safetensors", eng->cfg.gguf_path);
    } else {
        snprintf(st_path, sizeof(st_path), "%s", eng->cfg.gguf_path);
    }
    if (tripi_sha256_file_fast(st_path, eng->model_fp) == 0) {
        snprintf(eng->info.model_fp, sizeof(eng->info.model_fp), "%s", eng->model_fp);
    }
    eng->plan.mem.file_map_bytes = pi.weight_bytes;
    eng->plan.cpu.n_threads = (pi.n_threads > 0) ? pi.n_threads : 8;
    eng->est_active_bytes_per_tok = (double)pi.weight_bytes;
    {
        TriPiArchProbe pprobe;
        memset(&pprobe, 0, sizeof(pprobe));
        pprobe.arch = "pixellm";
        pprobe.gguf_total_bytes = pi.weight_bytes;
        eng->arch_desc = tripi_registry_find(&pprobe);
        int pf_ov = 0, dec_ov = 0;
        tripi_eng_unpack_phase_thr(atomic_load_explicit(&eng->phase_thr_packed, memory_order_acquire),
                                   &pf_ov, &dec_ov, NULL, NULL);
        TriPiConfigModelInput minp = {
            .n_threads       = eng->cfg.n_threads,
            .prefill_threads = pf_ov,
            .decode_threads  = dec_ov,
            .tmax            = eng->info.tmax,
            .kv_type         = 0,
            .kv_window       = eng->cfg.kv_window,
            .kv_sinks        = eng->cfg.kv_sinks,
            .gpu_head_frac   = eng->cfg.gpu_head_frac,
            .spv_dir         = eng->cfg.spv_dir,
        };
        tripi_config_resolve_all(NULL, &minp, 0, NULL, &eng->resolved_cfg);
        eng_sync_resolved_phase_threads_init(eng);
    }
    tripi_mem_ledger_refresh(&eng->plan.mem);
    if (eng->cfg.log_plan) {
        tripi_planner_log_summary(eng->info.arch, &eng->plan);
        tripi_config_log_summary(eng->info.arch, &eng->resolved_cfg);
    }
    eng->info.load_s = tripi_eng_now_sec() - t0;
    return eng;
}

static int eng_spawned_threads(const TriPiEngine *eng) {
    int spawned = 1;
    if (eng && eng->v4_rt) {
        spawned = tripi_runtime_get_spawned_threads(eng->v4_rt);
    } else if (eng && eng->plan.cpu.n_threads > 0) {
        spawned = eng->plan.cpu.n_threads;
    } else if (eng && eng->cfg.n_threads > 0) {
        spawned = eng->cfg.n_threads;
    }
    return (spawned >= 1) ? spawned : 1;
}

static void eng_resolve_phase_threads_from_packed(const TriPiEngine *eng, uint64_t packed,
                                                  int *out_pf, int *out_dec) {
    int spawned = eng_spawned_threads(eng);
    int ov_pf = 0, ov_dec = 0;
    tripi_eng_unpack_phase_thr(packed, &ov_pf, &ov_dec, NULL, NULL);
    int req_pf  = (ov_pf  > 0) ? ov_pf  : (eng ? eng->w2_pf_threads  : 0);
    int req_dec = (ov_dec > 0) ? ov_dec : (eng ? eng->w2_dec_threads : 0);
    int eff_pf  = (req_pf  >= 1) ? ((req_pf  <= spawned) ? req_pf  : spawned) : spawned;
    int eff_dec = (req_dec >= 1) ? ((req_dec <= spawned) ? req_dec : spawned) : spawned;
    if (out_pf)  *out_pf  = eff_pf;
    if (out_dec) *out_dec = eff_dec;
}

static int eng_phase_threads(const TriPiEngine *eng, TriPiExecPhase phase) {
    if (!eng) return 1;
    uint64_t packed = atomic_load_explicit(&eng->phase_thr_packed, memory_order_acquire);
    int eff_pf = 1, eff_dec = 1;
    eng_resolve_phase_threads_from_packed(eng, packed, &eff_pf, &eff_dec);
    return (phase == TRIPI_PHASE_PREFILL) ? eff_pf : eff_dec;
}

void tripi_eng_apply_phase_threads(TriPiEngine *eng, TriPiExecPhase phase) {
    if (eng && eng->v4_rt) {
        (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, phase));
    }
}

void tripi_eng_apply_dense27b_phase_threads_to(const TriPiEngine *eng, TriPiDense27BRunner *dr) {
    if (!eng || !dr) return;
#if defined(__GNUC__)
    if (!tripi_dense27b_set_phase_threads) return;
#endif
    uint64_t packed = atomic_load_explicit(&eng->phase_thr_packed, memory_order_acquire);
    int ov_pf = 0, ov_dec = 0;
    tripi_eng_unpack_phase_thr(packed, &ov_pf, &ov_dec, NULL, NULL);
    int eff_pf  = (ov_pf  > 0) ? ov_pf  : eng->w2_pf_threads;
    int eff_dec = (ov_dec > 0) ? ov_dec : eng->w2_dec_threads;
    tripi_dense27b_set_phase_threads(dr, eff_pf, eff_dec);
}

void tripi_eng_sync_dense27b_phase_threads(TriPiEngine *eng) {
    if (eng && eng->dense27b_runner) {
        tripi_eng_apply_dense27b_phase_threads_to(eng, eng->dense27b_runner);
    }
}

/* Single-threaded init-only publication of initial immutable resolved_cfg. */
static void eng_sync_resolved_phase_threads_init(TriPiEngine *eng) {
    if (!eng) return;
    uint64_t packed = atomic_load_explicit(&eng->phase_thr_packed, memory_order_acquire);
    int eff_pf = 1, eff_dec = 1;
    TriPiCfgSource src_pf = TRIPI_CFG_SRC_DEFAULT, src_dec = TRIPI_CFG_SRC_DEFAULT;
    tripi_eng_unpack_phase_thr(packed, NULL, NULL, &src_pf, &src_dec);
    eng_resolve_phase_threads_from_packed(eng, packed, &eff_pf, &eff_dec);
    eng->resolved_cfg.model.prefill_threads     = eff_pf;
    eng->resolved_cfg.model.decode_threads      = eff_dec;
    eng->resolved_cfg.model.src_prefill_threads = src_pf;
    eng->resolved_cfg.model.src_decode_threads  = src_dec;
    atomic_store_explicit(&eng->resolved_cfg_pub, &eng->resolved_cfg, memory_order_release);
}

static bool eng_resolved_cfg_matches_phase(const TriPiResolvedConfig *rc,
                                           int eff_pf, int eff_dec,
                                           TriPiCfgSource src_pf, TriPiCfgSource src_dec) {
    return rc &&
           rc->model.prefill_threads     == eff_pf &&
           rc->model.decode_threads      == eff_dec &&
           rc->model.src_prefill_threads == src_pf &&
           rc->model.src_decode_threads  == src_dec;
}

static void eng_free_resolved_cfg_nodes(TriPiEngine *eng) {
    if (!eng) return;
    TriPiResolvedCfgNode *n = eng->resolved_cfg_nodes;
    eng->resolved_cfg_nodes = NULL;
    while (n) {
        TriPiResolvedCfgNode *next = n->next;
        free(n);
        n = next;
    }
}

static bool eng_gpu_head_enabled_for(const TriPiEngine *eng, TriPiExecPhase phase) {
    if (!eng || !eng->gpu_head.active || eng->gpu_head_faulted) return false;
    if (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_GPU_HEAD)) return false;
    int allow = (phase == TRIPI_PHASE_PREFILL) ? eng->w2_pf_allow_gpu : eng->w2_dec_allow_gpu;
    return (allow != 0);
}

static bool eng_npu_prefill_enabled(const TriPiEngine *eng) {
    if (!eng || eng->unreserved_cpu_only || (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) == 0u) return false;
    if (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_NPU)) return false;
    return (eng->w2_pf_allow_npu != 0);
}

static double eng_median3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    return b;
}

static int eng_placement_probe_step(
    TriPiExecPhase phase,
    const TriPiPlacementCandidate *cand,
    double *out_ms,
    void *ctx
) {
    TriPiEngine *eng = (TriPiEngine *)ctx;
    if (!eng || !cand || !out_ms) return TRIPI_PROBE_ERR;
    if (eng->info.has_stream) return TRIPI_PROBE_SKIP;
    if (eng->info.family != TRIPI_FAMILY_MOE &&
        eng->info.family != TRIPI_FAMILY_QWEN4 &&
        eng->info.family != TRIPI_FAMILY_DENSE &&
        eng->info.family != TRIPI_FAMILY_GPTOSS) {
        return TRIPI_PROBE_SKIP;
    }

    if (!eng->v4_rt) return TRIPI_PROBE_SKIP;
    int spawned = tripi_runtime_get_spawned_threads(eng->v4_rt);
    if (spawned < 1 || cand->n_threads < 1 || cand->n_threads > spawned) {
        return TRIPI_PROBE_SKIP;
    }

    bool want_gpu = (cand->gpu_head_frac > 0.01f);
    if ((eng->cfg.gpu_head_policy == TRIPI_POLICY_ON || eng->w2_gpu_user_explicit) && !want_gpu) {
        return TRIPI_PROBE_SKIP;
    }
    if (eng->cfg.gpu_head_policy == TRIPI_POLICY_OFF && !eng->w2_gpu_user_explicit && want_gpu) {
        return TRIPI_PROBE_SKIP;
    }
    if (want_gpu) {
        if (!eng->gpu_head.active) return TRIPI_PROBE_SKIP;
        if (fabsf(cand->gpu_head_frac - eng->plan.gpu_head_frac) > 0.05f) {
            return TRIPI_PROBE_SKIP;
        }
    }

    bool want_npu = cand->use_npu;
    if (phase == TRIPI_PHASE_PREFILL && eng->cfg.npu_policy == TRIPI_POLICY_ON && !want_npu) {
        return TRIPI_PROBE_SKIP;
    }
    if (eng->cfg.npu_policy == TRIPI_POLICY_OFF && want_npu) {
        return TRIPI_PROBE_SKIP;
    }
    if (want_npu) {
        if (phase != TRIPI_PHASE_PREFILL) return TRIPI_PROBE_SKIP;
        if (eng->info.family != TRIPI_FAMILY_MOE && eng->info.family != TRIPI_FAMILY_QWEN4) {
            return TRIPI_PROBE_SKIP;
        }
        if (!eng->npu_runner || tripi_npu_moe_is_quarantined(eng->npu_runner)) {
            return TRIPI_PROBE_SKIP;
        }
    }

    /* Skip W2 probe candidates that conflict with an explicit phase thread override */
    uint64_t sv_pt_packed = atomic_load_explicit(&eng->phase_thr_packed, memory_order_acquire);
    int sv_ov_pf = 0, sv_ov_dec = 0;
    TriPiCfgSource sv_src_pf = TRIPI_CFG_SRC_DEFAULT, sv_src_dec = TRIPI_CFG_SRC_DEFAULT;
    tripi_eng_unpack_phase_thr(sv_pt_packed, &sv_ov_pf, &sv_ov_dec, &sv_src_pf, &sv_src_dec);
    if (phase == TRIPI_PHASE_PREFILL && sv_ov_pf > 0 &&
        cand->n_threads != eng_phase_threads(eng, TRIPI_PHASE_PREFILL)) {
        return TRIPI_PROBE_SKIP;
    }
    if (phase == TRIPI_PHASE_DECODE && sv_ov_dec > 0 &&
        cand->n_threads != eng_phase_threads(eng, TRIPI_PHASE_DECODE)) {
        return TRIPI_PROBE_SKIP;
    }

    /* Save current policy, thread count, and telemetry counters on this engine's own runtime */
    int prev_thr       = tripi_runtime_get_active_threads(eng->v4_rt);
    int sv_pf_thr      = eng->w2_pf_threads;
    int sv_dec_thr     = eng->w2_dec_threads;
    int sv_pf_npu      = eng->w2_pf_allow_npu;
    int sv_pf_gpu      = eng->w2_pf_allow_gpu;
    int sv_dec_gpu     = eng->w2_dec_allow_gpu;
    uint64_t sv_gpu_d  = eng->run_gpu_head_dispatches;
    uint64_t sv_npu_fb = eng->run_npu_fallbacks;
    double   sv_npu_wt = eng->run_npu_exposed_wait_s;

    int rc = TRIPI_PROBE_ERR;
    double meas_ms = 0.0;

    if (tripi_runtime_set_active_threads(eng->v4_rt, cand->n_threads) != cand->n_threads) {
        rc = TRIPI_PROBE_SKIP;
        goto cleanup;
    }
    atomic_store_explicit(&eng->phase_thr_packed,
                          tripi_eng_pack_phase_thr(0, 0, sv_src_pf, sv_src_dec),
                          memory_order_release);
    eng->w2_pf_threads    = cand->n_threads;
    eng->w2_dec_threads   = cand->n_threads;
    eng->w2_pf_allow_npu  = want_npu ? 1 : 0;
    eng->w2_pf_allow_gpu  = want_gpu ? 1 : 0;
    eng->w2_dec_allow_gpu = want_gpu ? 1 : 0;

    int32_t probe_ids[256];
    int vocab = (eng->info.vocab > 0) ? eng->info.vocab : 1;
    for (int i = 0; i < 256; i++) {
        probe_ids[i] = (vocab > 16) ? (1 + (i % 12)) : 0;
    }

    if (phase == TRIPI_PHASE_PREFILL) {
        int pf_len = 32;
        if (eng->info.family == TRIPI_FAMILY_QWEN4 && eng->npu_runner) pf_len = 256;
        else if (eng->info.family == TRIPI_FAMILY_MOE && eng->npu_runner) pf_len = 64;
        if (eng->info.tmax > 4 && pf_len > eng->info.tmax - 4) pf_len = eng->info.tmax - 4;
        if (pf_len < 4) { rc = TRIPI_PROBE_SKIP; goto cleanup; }
        if (want_npu) {
            int min_npu_len = (eng->info.family == TRIPI_FAMILY_QWEN4) ? 256 : 64;
            if (pf_len < min_npu_len) { rc = TRIPI_PROBE_SKIP; goto cleanup; }
        }

        int32_t nt = -1;
        tripi_engine_reset(eng);
        if (tripi_engine_prefill_ex(eng, probe_ids, pf_len, 0, true, eng->h_buf, &nt) != 0 || nt < 0) {
            goto cleanup;
        }
        double samples[3] = {0.0, 0.0, 0.0};
        for (int rep = 0; rep < 3; rep++) {
            tripi_engine_reset(eng);
            uint64_t g0 = eng->run_gpu_head_dispatches;
            uint64_t fb0 = eng->run_npu_fallbacks;
            TriPiNpuTelemetry nt0 = {0}, nt1 = {0};
            if (want_npu && eng->npu_runner) tripi_npu_moe_telemetry(eng->npu_runner, &nt0);
            double t0 = tripi_eng_now_sec();
            int prc = tripi_engine_prefill_ex(eng, probe_ids, pf_len, 0, true, eng->h_buf, &nt);
            double dt = (tripi_eng_now_sec() - t0) * 1e3;
            if (want_npu && eng->npu_runner) tripi_npu_moe_telemetry(eng->npu_runner, &nt1);
            if (prc != 0 || nt < 0 || dt <= 0.0) goto cleanup;
            if (want_gpu && eng->run_gpu_head_dispatches <= g0) goto cleanup;
            if (want_npu && (eng->run_npu_fallbacks > fb0 || nt1.jobs_completed <= nt0.jobs_completed)) {
                goto cleanup;
            }
            samples[rep] = dt;
        }
        meas_ms = eng_median3(samples[0], samples[1], samples[2]);
        rc = TRIPI_PROBE_OK;
    } else if (phase == TRIPI_PHASE_DECODE) {
        if (eng->info.tmax < 12) { rc = TRIPI_PROBE_SKIP; goto cleanup; }
        int32_t nt = -1;
        tripi_engine_reset(eng);
        if (tripi_engine_prefill_ex(eng, probe_ids, 4, 0, true, eng->h_buf, &nt) != 0 || nt < 0) {
            goto cleanup;
        }
        if (tripi_engine_step_ex(eng, nt, 4, eng->h_buf, &nt) != 0 || nt < 0) {
            goto cleanup;
        }
        double samples[3] = {0.0, 0.0, 0.0};
        for (int rep = 0; rep < 3; rep++) {
            tripi_engine_reset(eng);
            if (tripi_engine_prefill_ex(eng, probe_ids, 4, 0, true, eng->h_buf, &nt) != 0 || nt < 0) {
                goto cleanup;
            }
            uint64_t g0 = eng->run_gpu_head_dispatches;
            double t0 = tripi_eng_now_sec();
            for (int s = 0; s < 4; s++) {
                uint64_t gs = eng->run_gpu_head_dispatches;
                int src = tripi_engine_step_ex(eng, nt, 4 + s, eng->h_buf, &nt);
                if (src != 0 || nt < 0) goto cleanup;
                if (want_gpu && eng->run_gpu_head_dispatches <= gs) goto cleanup;
            }
            double dt = ((tripi_eng_now_sec() - t0) * 1e3) / 4.0;
            if (dt <= 0.0) goto cleanup;
            if (want_gpu && eng->run_gpu_head_dispatches < g0 + 4u) goto cleanup;
            samples[rep] = dt;
        }
        meas_ms = eng_median3(samples[0], samples[1], samples[2]);
        rc = TRIPI_PROBE_OK;
    } else {
        rc = TRIPI_PROBE_SKIP;
    }

cleanup:
    eng->w2_pf_threads           = sv_pf_thr;
    eng->w2_dec_threads          = sv_dec_thr;
    atomic_store_explicit(&eng->phase_thr_packed, sv_pt_packed, memory_order_release);
    eng->w2_pf_allow_npu         = sv_pf_npu;
    eng->w2_pf_allow_gpu         = sv_pf_gpu;
    eng->w2_dec_allow_gpu        = sv_dec_gpu;
    eng->run_gpu_head_dispatches = sv_gpu_d;
    eng->run_npu_fallbacks       = sv_npu_fb;
    eng->run_npu_exposed_wait_s  = sv_npu_wt;
    if (eng->npu_runner) tripi_npu_moe_reset_stats(eng->npu_runner);
    if (prev_thr > 0) (void)tripi_runtime_set_active_threads(eng->v4_rt, prev_thr);
    tripi_eng_clear_backend_err(eng);
    tripi_engine_reset(eng);
    if (rc == TRIPI_PROBE_OK) *out_ms = meas_ms;
    return rc;
}

/* ============================================================================
 * E1: Pre-allocation GGUF architecture & layout validation
 *
 * Runs strictly before tokenizer allocation, CPU worker pool acquisition,
 * weight packing, buffer allocation, or accelerator device access.
 * ============================================================================ */

#define ENG_VAL_MAX_K     20480
#define ENG_VAL_MAX_NL    512
#define ENG_VAL_MAX_NH    2048
#define ENG_VAL_MAX_VOCAB 2000000

static bool eng_gguf_has_loopres_tensors(const TriPiGguf *g) {
    if (!g) return false;
    return tripi_gguf_find_tensor(g, "loopres.norm_key.weight")   != NULL ||
           tripi_gguf_find_tensor(g, "loopres.norm_query.weight") != NULL ||
           tripi_gguf_find_tensor(g, "loopres.k_loop.weight")     != NULL ||
           tripi_gguf_find_tensor(g, "loopres.w_pseudo.weight")   != NULL ||
           tripi_gguf_find_tensor(g, "loopres.rel_bias.weight")   != NULL ||
           tripi_gguf_find_tensor(g, "loopres.a_q.weight")        != NULL ||
           tripi_gguf_find_tensor(g, "loopres.b_q.weight")        != NULL;
}

static bool eng_ggml_norm_type_supported(int32_t ggml_type, uint64_t ne) {
    uint64_t be = 0;
    switch (ggml_type) {
        case 0:   /* F32 */
        case 1:   /* F16 */
        case 30:  be = 1;   break; /* BF16 */
        case 2:   /* Q4_0 */
        case 8:   /* Q8_0 */
        case 20:  /* IQ4_NL */
        case 39:  be = 32;  break; /* MXFP4 */
        case 42:  be = 64;  break; /* Q2_0 */
        case 142: be = 128; break; /* PQ2_0 */
        case 12:  /* Q4_K */
        case 13:  /* Q5_K */
        case 14:  /* Q6_K */
        case 34:  be = 256; break; /* TQ1_0 */
        default:  return false;
    }
    return (ne > 0 && (ne % be) == 0);
}

static bool eng_v4_linear_type_supported(int32_t ggml_type, uint64_t K) {
    uint64_t be = 0;
    switch (ggml_type) {
        case 0:   /* F32 */
        case 1:   /* F16 */
        case 30:  be = 1;   break; /* BF16 */
        case 2:   /* Q4_0 */
        case 6:   /* Q5_0 */
        case 8:   /* Q8_0 */
        case 20:  /* IQ4_NL */
        case 39:  be = 32;  break; /* MXFP4 */
        case 42:  be = 64;  break; /* Q2_0 */
        case 10:  /* Q2_K */
        case 11:  /* Q3_K */
        case 12:  /* Q4_K */
        case 13:  /* Q5_K */
        case 14:  /* Q6_K */
        case 16:  /* IQ2_XXS */
        case 17:  /* IQ2_XS */
        case 18:  /* IQ3_XXS */
        case 21:  /* IQ3_S */
        case 22:  /* IQ2_S */
        case 23:  /* IQ4_XS */
        case 29:  /* IQ1_M */
        case 142: be = 256; break; /* PQ2_0 (v4_matvec uses K/256) */
        default:  return false;
    }
    return (K > 0 && (K % be) == 0);
}

static bool eng_v4_embd_type_supported(int32_t ggml_type, uint64_t K) {
    if (eng_v4_linear_type_supported(ggml_type, K)) return true;
    uint64_t be = 0;
    switch (ggml_type) {
        case 3:   /* Q4_1 */
        case 7:   be = 32;  break; /* Q5_1 */
        case 142: be = 128; break; /* PQ2_0 row dequant */
        case 34:  be = 256; break; /* TQ1_0 row dequant */
        default:  return false;
    }
    return (K > 0 && (K % be) == 0);
}

static int eng_check_gguf_tok_vocab(const TriPiGguf *g, int64_t *out_vocab, char *err, size_t err_cap) {
    const TriPiGgufKv *kv_tok = tripi_gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (!kv_tok || kv_tok->vtype != TRIPI_GGUF_TYPE_ARRAY ||
        kv_tok->v.arr.elem_type != TRIPI_GGUF_TYPE_STRING ||
        kv_tok->v.arr.count == 0 || kv_tok->v.arr.count > ENG_VAL_MAX_VOCAB) {
        snprintf(err, err_cap, "missing or invalid tokenizer.ggml.tokens vocabulary");
        return -1;
    }
    if (out_vocab) *out_vocab = (int64_t)kv_tok->v.arr.count;
    return 0;
}

static uint32_t eng_tensor_eff_ndims(const TriPiGgufTensor *t) {
    return tripi_gguf_tensor_eff_ndims(t);
}

static int eng_check_tensor_1d_norm(const TriPiGguf *g, const char *name, bool required,
                                    uint64_t exp_d0, char *err, size_t err_cap) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t) {
        if (!required) return 0;
        snprintf(err, err_cap, "missing required 1D tensor '%s'", name);
        return -1;
    }
    if (!t->ptr || t->nbytes == 0 || !tripi_gguf_tensor_match_1d(t, exp_d0)) {
        snprintf(err, err_cap, "tensor '%s' shape mismatch (ndims=%u d0=%llu expected [%llu])",
                 name, t->ndims, (unsigned long long)t->dims[0], (unsigned long long)exp_d0);
        return -1;
    }
    if (!eng_ggml_norm_type_supported(t->ggml_type, exp_d0)) {
        snprintf(err, err_cap, "tensor '%s' has unsupported norm ggml_type=%d for dim=%llu",
                 name, t->ggml_type, (unsigned long long)exp_d0);
        return -1;
    }
    uint32_t be = 0, bb = 0;
    if (tripi_ggml_type_info(t->ggml_type, NULL, &be, &bb) != 0 || be == 0 ||
        (exp_d0 % be) != 0 || (exp_d0 / be) * (uint64_t)bb > t->nbytes) {
        snprintf(err, err_cap, "tensor '%s' byte size mismatch (nbytes=%llu)",
                 name, (unsigned long long)t->nbytes);
        return -1;
    }
    return 0;
}

static int eng_check_tensor_2d_weight(const TriPiGguf *g, const char *name, bool required,
                                      uint64_t exp_k, uint64_t exp_n, bool allow_ge_n,
                                      bool untied_embd, char *err, size_t err_cap) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t) {
        if (!required) return 0;
        snprintf(err, err_cap, "missing required 2D tensor '%s'", name);
        return -1;
    }
    uint32_t eff = eng_tensor_eff_ndims(t);
    uint64_t d1  = tripi_gguf_tensor_dim(t, 1u);
    if (!t->ptr || t->nbytes == 0 || eff == 0u || eff > 2u || t->dims[0] != exp_k ||
        (allow_ge_n ? (d1 < exp_n) : (d1 != exp_n))) {
        snprintf(err, err_cap, "tensor '%s' shape mismatch (ndims=%u [%llu,%llu] expected [%llu,%s%llu])",
                 name, t->ndims, (unsigned long long)t->dims[0], (unsigned long long)d1,
                 (unsigned long long)exp_k, allow_ge_n ? ">=" : "", (unsigned long long)exp_n);
        return -1;
    }
    if (allow_ge_n && d1 > ENG_VAL_MAX_VOCAB) {
        snprintf(err, err_cap, "tensor '%s' rows=%llu exceeds maximum (%d)",
                 name, (unsigned long long)d1, ENG_VAL_MAX_VOCAB);
        return -1;
    }
    bool tok_ok = untied_embd ? eng_v4_embd_type_supported(t->ggml_type, exp_k)
                              : eng_v4_linear_type_supported(t->ggml_type, exp_k);
    if (!tok_ok) {
        snprintf(err, err_cap, "tensor '%s' has unsupported weight ggml_type=%d for K=%llu",
                 name, t->ggml_type, (unsigned long long)exp_k);
        return -1;
    }
    uint32_t be = 0, bb = 0;
    if (tripi_ggml_type_info(t->ggml_type, NULL, &be, &bb) != 0 || be == 0 ||
        (exp_k % be) != 0) {
        snprintf(err, err_cap, "tensor '%s' invalid GGML type geometry (type=%d K=%llu)",
                 name, t->ggml_type, (unsigned long long)exp_k);
        return -1;
    }
    uint64_t row_b = (exp_k / be) * (uint64_t)bb;
    if (row_b == 0 || d1 > UINT64_MAX / row_b || row_b * d1 > t->nbytes) {
        snprintf(err, err_cap, "tensor '%s' byte size mismatch (nbytes=%llu)",
                 name, (unsigned long long)t->nbytes);
        return -1;
    }
    return 0;
}

static bool eng_dense_tensor_name_allowed(const char *name, int64_t nl) {
    if (!name || !name[0]) return false;
    if (strcmp(name, "token_embd.weight") == 0 ||
        strcmp(name, "output_norm.weight") == 0 ||
        strcmp(name, "output.weight") == 0) {
        return true;
    }
    if (strncmp(name, "blk.", 4) != 0) return false;
    const char *p = name + 4;
    if (*p < '0' || *p > '9') return false;
    if (*p == '0' && p[1] >= '0' && p[1] <= '9') return false;
    int64_t idx = 0;
    while (*p >= '0' && *p <= '9') {
        idx = idx * 10 + (*p - '0');
        if (idx >= nl) return false;
        p++;
    }
    if (*p != '.') return false;
    const char *suf = p + 1;
    return strcmp(suf, "attn_norm.weight")   == 0 ||
           strcmp(suf, "ffn_norm.weight")    == 0 ||
           strcmp(suf, "attn_q_norm.weight") == 0 ||
           strcmp(suf, "attn_k_norm.weight") == 0 ||
           strcmp(suf, "attn_q.weight")      == 0 ||
           strcmp(suf, "attn_k.weight")      == 0 ||
           strcmp(suf, "attn_v.weight")      == 0 ||
           strcmp(suf, "attn_output.weight") == 0 ||
           strcmp(suf, "ffn_gate.weight")    == 0 ||
           strcmp(suf, "ffn_up.weight")      == 0 ||
           strcmp(suf, "ffn_down.weight")    == 0;
}

static int eng_validate_dense_gqa_layout(const TriPiGguf *g, const char *arch,
                                         char *err, size_t err_cap) {
    (void)arch;
    int64_t nl = tripi_gguf_arch_i64(g, "block_count", 0);
    int64_t H  = tripi_gguf_arch_i64(g, "embedding_length", 0);
    int64_t NH = tripi_gguf_arch_i64(g, "attention.head_count", 0);
    if (nl <= 0 || nl > ENG_VAL_MAX_NL) {
        snprintf(err, err_cap, "invalid block_count=%lld (must be 1..%d)", (long long)nl, ENG_VAL_MAX_NL);
        return -1;
    }
    if (H <= 0 || H > ENG_VAL_MAX_K || (H & 3) != 0) {
        snprintf(err, err_cap, "invalid embedding_length=%lld (must be multiple of 4 in 4..%d)",
                 (long long)H, ENG_VAL_MAX_K);
        return -1;
    }
    if (NH <= 0 || NH > ENG_VAL_MAX_NH) {
        snprintf(err, err_cap, "invalid attention.head_count=%lld (must be 1..%d)",
                 (long long)NH, ENG_VAL_MAX_NH);
        return -1;
    }

    int64_t NKV = NH;
    const TriPiGgufKv *kv_nkv = tripi_gguf_arch_kv(g, "attention.head_count_kv");
    if (kv_nkv && kv_nkv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        if ((int64_t)kv_nkv->v.arr.count < nl) {
            snprintf(err, err_cap, "attention.head_count_kv array too short (%llu < %lld)",
                     (unsigned long long)kv_nkv->v.arr.count, (long long)nl);
            return -1;
        }
        NKV = tripi_gguf_arr_i64(&kv_nkv->v.arr, 0);
        for (int64_t l = 0; l < nl; l++) {
            int64_t lv = tripi_gguf_arr_i64(&kv_nkv->v.arr, (uint64_t)l);
            if (lv <= 0 || lv != NKV) {
                snprintf(err, err_cap,
                         "dense GQA requires uniform positive attention.head_count_kv (layer %lld has %lld vs %lld)",
                         (long long)l, (long long)lv, (long long)NKV);
                return -1;
            }
        }
    } else if (kv_nkv) {
        NKV = tripi_gguf_arch_i64(g, "attention.head_count_kv", NH);
    }
    if (NKV <= 0 || NKV > NH || (NH % NKV) != 0) {
        snprintf(err, err_cap, "invalid GQA head counts (NH=%lld NKV=%lld)", (long long)NH, (long long)NKV);
        return -1;
    }

    int64_t HD = 0;
    if (tripi_gguf_arch_kv(g, "attention.key_length") != NULL) {
        HD = tripi_gguf_arch_i64(g, "attention.key_length", 0);
    } else if ((H % NH) == 0) {
        HD = H / NH;
    }
    if (HD <= 0 || HD > ENG_VAL_MAX_K || (HD & 7) != 0 || NH > ENG_VAL_MAX_K / HD) {
        snprintf(err, err_cap, "invalid head_dim=%lld for NH=%lld (must be multiple of 8 with NH*HD <= %d)",
                 (long long)HD, (long long)NH, ENG_VAL_MAX_K);
        return -1;
    }
    if (tripi_gguf_arch_kv(g, "attention.value_length") != NULL) {
        int64_t vhd = tripi_gguf_arch_i64(g, "attention.value_length", 0);
        if (vhd != HD) {
            snprintf(err, err_cap, "dense GQA requires attention.value_length (%lld) == key_length (%lld)",
                     (long long)vhd, (long long)HD);
            return -1;
        }
    }

    int64_t FF = 0;
    const TriPiGgufKv *kv_ff = tripi_gguf_arch_kv(g, "feed_forward_length");
    if (kv_ff && kv_ff->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        if ((int64_t)kv_ff->v.arr.count < nl) {
            snprintf(err, err_cap, "feed_forward_length array too short (%llu < %lld)",
                     (unsigned long long)kv_ff->v.arr.count, (long long)nl);
            return -1;
        }
        FF = tripi_gguf_arr_i64(&kv_ff->v.arr, 0);
        for (int64_t l = 0; l < nl; l++) {
            int64_t lv = tripi_gguf_arr_i64(&kv_ff->v.arr, (uint64_t)l);
            if (lv <= 0 || lv != FF) {
                snprintf(err, err_cap, "dense GQA requires uniform feed_forward_length across layers");
                return -1;
            }
        }
    } else {
        FF = tripi_gguf_arch_i64(g, "feed_forward_length", 0);
    }
    if (FF <= 0 || FF > ENG_VAL_MAX_K) {
        snprintf(err, err_cap, "invalid feed_forward_length=%lld (must be 1..%d)",
                 (long long)FF, ENG_VAL_MAX_K);
        return -1;
    }

    double eps = tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", 1e-5);
    double theta = tripi_gguf_arch_f64(g, "rope.freq_base", 10000.0);
    if (!isfinite(eps) || eps <= 0.0 || !isfinite(theta) || theta <= 0.0) {
        snprintf(err, err_cap, "invalid rms_epsilon=%g or rope.freq_base=%g", eps, theta);
        return -1;
    }

    /* Reject MoE / attention / RoPE / recurrence / scaling / auxiliary-pass metadata unsupported by v4_dense */
    if (tripi_gguf_arch_i64(g, "expert_count", 0) > 0 ||
        tripi_gguf_arch_i64(g, "expert_used_count", 0) > 0 ||
        tripi_gguf_arch_i64(g, "expert_shared_count", 0) > 0 ||
        tripi_gguf_arch_i64(g, "expert_feed_forward_length", 0) > 0) {
        snprintf(err, err_cap, "MoE metadata present on dense GQA path");
        return -1;
    }
    {
        const TriPiGgufKv *kv_causal = tripi_gguf_arch_kv(g, "attention.causal");
        if (kv_causal) {
            bool is_causal = (kv_causal->vtype == TRIPI_GGUF_TYPE_BOOL)
                           ? kv_causal->v.b
                           : (tripi_gguf_arch_i64(g, "attention.causal", 1) != 0);
            if (!is_causal) {
                snprintf(err, err_cap, "non-causal (bidirectional) attention is not supported by dense GQA");
                return -1;
            }
        }
    }
    if (tripi_gguf_arch_i64(g, "attention.sliding_window", 0) > 0 ||
        tripi_gguf_arch_kv(g, "attention.sliding_window_pattern") != NULL) {
        snprintf(err, err_cap, "sliding-window attention is not supported by dense GQA");
        return -1;
    }
    if (tripi_gguf_arch_i64(g, "attention.kv_lora_rank", 0) > 0 ||
        tripi_gguf_arch_i64(g, "attention.q_lora_rank", 0) > 0) {
        snprintf(err, err_cap, "MLA (kv_lora_rank/q_lora_rank) is not supported by dense GQA");
        return -1;
    }
    if (tripi_gguf_arch_f64(g, "attention.logit_softcapping", 0.0) > 0.0 ||
        tripi_gguf_arch_f64(g, "attn_logit_softcapping", 0.0) > 0.0 ||
        tripi_gguf_arch_f64(g, "final_logit_softcapping", 0.0) > 0.0) {
        snprintf(err, err_cap, "logit softcapping is not supported by dense GQA");
        return -1;
    }
    if (tripi_gguf_arch_kv(g, "attention.layer_norm_epsilon") != NULL &&
        tripi_gguf_arch_kv(g, "attention.layer_norm_rms_epsilon") == NULL) {
        snprintf(err, err_cap, "LayerNorm (attention.layer_norm_epsilon without RMSNorm) is not supported by dense GQA");
        return -1;
    }
    if (tripi_gguf_arch_bool(g, "parallel_residual", false) ||
        tripi_gguf_arch_bool(g, "use_parallel_residual", false)) {
        snprintf(err, err_cap, "parallel residual blocks are not supported by dense GQA");
        return -1;
    }
    {
        int64_t rope_dim = tripi_gguf_arch_i64(g, "rope.dimension_count", 0);
        if (rope_dim < 0 || (rope_dim > 0 && rope_dim != HD)) {
            snprintf(err, err_cap, "partial RoPE (rope.dimension_count=%lld != HD=%lld) is not supported by dense GQA",
                     (long long)rope_dim, (long long)HD);
            return -1;
        }
        const TriPiGgufKv *kv_rst = tripi_gguf_arch_kv(g, "rope.scaling.type");
        if (kv_rst && kv_rst->vtype == TRIPI_GGUF_TYPE_STRING &&
            kv_rst->v.str.data && kv_rst->v.str.data[0] &&
            strcmp(kv_rst->v.str.data, "none") != 0) {
            snprintf(err, err_cap, "RoPE scaling type '%s' is not supported by dense GQA", kv_rst->v.str.data);
            return -1;
        }
        if (tripi_gguf_arch_kv(g, "rope.scaling.factor") != NULL) {
            double rsf = tripi_gguf_arch_f64(g, "rope.scaling.factor", 1.0);
            if (!isfinite(rsf) || fabs(rsf - 1.0) > 1e-6) {
                snprintf(err, err_cap, "RoPE scaling factor=%g is not supported by dense GQA", rsf);
                return -1;
            }
        }
    }
    if (tripi_gguf_arch_kv(g, "ssm.conv_kernel") != NULL ||
        tripi_gguf_arch_kv(g, "ssm.state_size") != NULL ||
        tripi_gguf_arch_kv(g, "ssm.group_count") != NULL ||
        tripi_gguf_arch_kv(g, "ssm.inner_size") != NULL ||
        tripi_gguf_arch_kv(g, "ssm.time_step_rank") != NULL ||
        tripi_gguf_arch_kv(g, "shortconv.l_cache") != NULL ||
        tripi_gguf_arch_kv(g, "attention.recurrent_layers") != NULL ||
        tripi_gguf_arch_i64(g, "full_attention_interval", 0) > 0) {
        snprintf(err, err_cap, "SSM/ShortConv/recurrent metadata is not supported by dense GQA");
        return -1;
    }
    if (tripi_gguf_arch_kv(g, "embedding_scale") != NULL) {
        double es = tripi_gguf_arch_f64(g, "embedding_scale", 1.0);
        if (!isfinite(es) || fabs(es - 1.0) > 1e-6) {
            snprintf(err, err_cap, "non-unit embedding_scale=%g is not supported by dense GQA", es);
            return -1;
        }
    }
    if (tripi_gguf_arch_kv(g, "logit_scale") != NULL) {
        double ls = tripi_gguf_arch_f64(g, "logit_scale", 1.0);
        if (!isfinite(ls) || fabs(ls - 1.0) > 1e-6) {
            snprintf(err, err_cap, "non-unit logit_scale=%g is not supported by dense GQA", ls);
            return -1;
        }
    }
    if (tripi_gguf_arch_i64(g, "loopres.num_loops", 0) >= 2 || eng_gguf_has_loopres_tensors(g) ||
        tripi_gguf_arch_i64(g, "num_loops", 1) > 1 ||
        tripi_gguf_arch_i64(g, "hyper_connection.count", 1) > 1 ||
        tripi_gguf_arch_i64(g, "nextn_predict_layers", 0) > 0 ||
        tripi_gguf_arch_i64(g, "relay_after_layer", -1) >= 0 ||
        tripi_gguf_get_i64(g, "prism.hadamard.version", 0) > 0) {
        snprintf(err, err_cap, "auxiliary pass metadata (LoopRes/num_loops/HC/MTP/Relay/Hadamard) is not supported by dense GQA");
        return -1;
    }

    int64_t V = 0;
    if (eng_check_gguf_tok_vocab(g, &V, err, err_cap) != 0) return -1;
    if (tripi_gguf_arch_kv(g, "vocab_size") != NULL) {
        int64_t mv = tripi_gguf_arch_i64(g, "vocab_size", 0);
        if (mv <= 0 || mv > ENG_VAL_MAX_VOCAB) {
            snprintf(err, err_cap, "invalid vocab_size=%lld", (long long)mv);
            return -1;
        }
    }

    /* Reject ANY unrecognized/auxiliary/bias/post-norm/gate/recurrence/MoE tensor in the GGUF */
    uint64_t nt_all = tripi_gguf_num_tensors(g);
    for (uint64_t i = 0; i < nt_all; i++) {
        const TriPiGgufTensor *t = tripi_gguf_tensor_at(g, i);
        if (!t || !t->name || !eng_dense_tensor_name_allowed(t->name, nl)) {
            snprintf(err, err_cap,
                     "unsupported tensor '%s' for dense GQA backend (bias/post-norm/gate/recurrence/auxiliary pass not supported)",
                     (t && t->name) ? t->name : "(null)");
            return -1;
        }
    }

    /* Validate global tensors (embedding, output norm, optional output head) */
    bool has_out = (tripi_gguf_find_tensor(g, "output.weight") != NULL);
    if (eng_check_tensor_2d_weight(g, "token_embd.weight", true, (uint64_t)H, (uint64_t)V, true,
                                   has_out, err, err_cap) != 0) return -1;
    if (eng_check_tensor_1d_norm(g, "output_norm.weight", true, (uint64_t)H, err, err_cap) != 0) return -1;
    if (has_out) {
        if (eng_check_tensor_2d_weight(g, "output.weight", true, (uint64_t)H, (uint64_t)V, true,
                                       false, err, err_cap) != 0) return -1;
    }

    /* Validate every layer's required/optional tensors, shapes, and supported GGML types */
    uint64_t q_dim  = (uint64_t)NH * (uint64_t)HD;
    uint64_t kv_dim = (uint64_t)NKV * (uint64_t)HD;
    char tname[128];
    for (int64_t l = 0; l < nl; l++) {
        snprintf(tname, sizeof(tname), "blk.%lld.attn_norm.weight", (long long)l);
        if (eng_check_tensor_1d_norm(g, tname, true, (uint64_t)H, err, err_cap) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%lld.ffn_norm.weight", (long long)l);
        if (eng_check_tensor_1d_norm(g, tname, true, (uint64_t)H, err, err_cap) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%lld.attn_q_norm.weight", (long long)l);
        if (eng_check_tensor_1d_norm(g, tname, false, (uint64_t)HD, err, err_cap) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%lld.attn_k_norm.weight", (long long)l);
        if (eng_check_tensor_1d_norm(g, tname, false, (uint64_t)HD, err, err_cap) != 0) return -1;

        snprintf(tname, sizeof(tname), "blk.%lld.attn_q.weight", (long long)l);
        if (eng_check_tensor_2d_weight(g, tname, true, (uint64_t)H, q_dim, false, false, err, err_cap) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%lld.attn_k.weight", (long long)l);
        if (eng_check_tensor_2d_weight(g, tname, true, (uint64_t)H, kv_dim, false, false, err, err_cap) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%lld.attn_v.weight", (long long)l);
        if (eng_check_tensor_2d_weight(g, tname, true, (uint64_t)H, kv_dim, false, false, err, err_cap) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%lld.attn_output.weight", (long long)l);
        if (eng_check_tensor_2d_weight(g, tname, true, q_dim, (uint64_t)H, false, false, err, err_cap) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%lld.ffn_gate.weight", (long long)l);
        if (eng_check_tensor_2d_weight(g, tname, true, (uint64_t)H, (uint64_t)FF, false, false, err, err_cap) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%lld.ffn_up.weight", (long long)l);
        if (eng_check_tensor_2d_weight(g, tname, true, (uint64_t)H, (uint64_t)FF, false, false, err, err_cap) != 0) return -1;
        snprintf(tname, sizeof(tname), "blk.%lld.ffn_down.weight", (long long)l);
        if (eng_check_tensor_2d_weight(g, tname, true, (uint64_t)FF, (uint64_t)H, false, false, err, err_cap) != 0) return -1;
    }
    return 0;
}

static bool eng_arch_requires_experts(const char *arch) {
    if (!arch) return false;
    return strcmp(arch, "qwen3moe") == 0     || strcmp(arch, "qwen35moe") == 0 ||
           strcmp(arch, "smallthinker") == 0 || strcmp(arch, "lfm2moe") == 0   ||
           strcmp(arch, "minicpm5_moe") == 0 || strcmp(arch, "zaya1") == 0     ||
           strcmp(arch, "qwen4exp") == 0     || strcmp(arch, "gpt-oss") == 0;
}

static int eng_validate_gguf_layout(const TriPiGguf *g, const char *arch,
                                    TriPiModelFamily fam, int ne,
                                    char *err, size_t err_cap) {
    if (fam == TRIPI_FAMILY_DENSE) {
        return eng_validate_dense_gqa_layout(g, arch, err, err_cap);
    }

    int64_t V = 0;
    if (eng_check_gguf_tok_vocab(g, &V, err, err_cap) != 0) return -1;

    if (fam == TRIPI_FAMILY_MOE) {
        int nl = tripi_gguf_base_block_count(g, NULL);
        int64_t H  = tripi_gguf_arch_i64(g, "embedding_length", 0);
        int64_t NH = tripi_gguf_arch_i64(g, "attention.head_count", 0);
        if (nl <= 0 || nl > ENG_VAL_MAX_NL) {
            snprintf(err, err_cap, "invalid base block_count=%d", nl);
            return -1;
        }
        if (H <= 0 || H > ENG_VAL_MAX_K || (H & 3) != 0) {
            snprintf(err, err_cap, "invalid embedding_length=%lld", (long long)H);
            return -1;
        }
        if (NH <= 0 || NH > ENG_VAL_MAX_NH) {
            snprintf(err, err_cap, "invalid attention.head_count=%lld", (long long)NH);
            return -1;
        }
        int64_t NKV = 0;
        const TriPiGgufKv *kv_nkv = tripi_gguf_arch_kv(g, "attention.head_count_kv");
        if (kv_nkv && kv_nkv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
            for (int l = 0; l < nl && (uint64_t)l < kv_nkv->v.arr.count; l++) {
                int64_t lv = tripi_gguf_arr_i64(&kv_nkv->v.arr, (uint64_t)l);
                if (lv > NKV) NKV = lv;
            }
        } else {
            NKV = tripi_gguf_arch_i64(g, "attention.head_count_kv", NH);
        }
        if (NKV <= 0 || NKV > NH || (NH % NKV) != 0) {
            snprintf(err, err_cap, "invalid GQA head counts (NH=%lld NKV=%lld)", (long long)NH, (long long)NKV);
            return -1;
        }
        int64_t HD = tripi_gguf_arch_i64(g, "attention.key_length", (H % NH == 0) ? (H / NH) : 0);
        if (HD <= 0 || HD > ENG_VAL_MAX_K || (HD & 7) != 0) {
            snprintf(err, err_cap, "invalid head_dim=%lld", (long long)HD);
            return -1;
        }
        int64_t topk = tripi_gguf_arch_i64(g, "expert_used_count", 0);
        if (eng_arch_requires_experts(arch) && (ne <= 0 || topk <= 0)) {
            snprintf(err, err_cap, "arch=%s requires positive expert_count (%d) and expert_used_count (%lld)",
                     arch, ne, (long long)topk);
            return -1;
        }
        if (ne > 512 || topk < 0 || topk > 32 || (ne > 0 && (topk <= 0 || topk > ne))) {
            snprintf(err, err_cap, "invalid MoE routing counts (NE=%d TOPK=%lld)", ne, (long long)topk);
            return -1;
        }
        int64_t dense_ff = tripi_gguf_arch_i64(g, "feed_forward_length", 0);
        int64_t FF = 0;
        const TriPiGgufKv *kv_eff = tripi_gguf_arch_kv(g, "expert_feed_forward_length");
        if (kv_eff && kv_eff->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_eff->v.arr.count > 0) {
            for (uint64_t i = 0; i < kv_eff->v.arr.count; i++) {
                int64_t fv = tripi_gguf_arr_i64(&kv_eff->v.arr, i);
                if (fv > 0) { FF = fv; break; }
            }
        } else {
            FF = tripi_gguf_arch_i64(g, "expert_feed_forward_length", dense_ff);
        }
        if (FF <= 0) FF = dense_ff;
        if (FF <= 0 || FF > ENG_VAL_MAX_K) {
            snprintf(err, err_cap, "invalid feed_forward_length=%lld", (long long)FF);
            return -1;
        }
        if (eng_gguf_has_loopres_tensors(g) && tripi_gguf_arch_i64(g, "loopres.num_loops", 0) < 2) {
            snprintf(err, err_cap, "GGUF contains loopres.* tensors but loopres.num_loops < 2");
            return -1;
        }
        const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
        if (!emb || !emb->ptr || eng_tensor_eff_ndims(emb) != 2 || emb->dims[0] != (uint64_t)H || emb->dims[1] < (uint64_t)V) {
            snprintf(err, err_cap, "missing or mismatched token_embd.weight for H=%lld V=%lld",
                     (long long)H, (long long)V);
            return -1;
        }
        const TriPiGgufTensor *out = tripi_gguf_find_tensor(g, "output.weight");
        if (out && (!out->ptr || eng_tensor_eff_ndims(out) != 2 || out->dims[0] != (uint64_t)H || out->dims[1] < (uint64_t)V)) {
            snprintf(err, err_cap, "mismatched output.weight for H=%lld V=%lld", (long long)H, (long long)V);
            return -1;
        }
        const TriPiGgufTensor *onorm = tripi_gguf_find_tensor(g, "output_norm.weight");
        if (!onorm) onorm = tripi_gguf_find_tensor(g, "token_embd_norm.weight");
        if (!onorm || !onorm->ptr || eng_tensor_eff_ndims(onorm) != 1 || onorm->dims[0] != (uint64_t)H) {
            snprintf(err, err_cap, "missing or mismatched output_norm.weight for H=%lld", (long long)H);
            return -1;
        }
        return 0;
    }

    if (fam == TRIPI_FAMILY_QWEN4) {
        int nl = tripi_gguf_base_block_count(g, NULL);
        int64_t H    = tripi_gguf_arch_i64(g, "embedding_length", 2048);
        int64_t NH   = tripi_gguf_arch_i64(g, "attention.head_count", 16);
        int64_t NKV  = tripi_gguf_arch_i64(g, "attention.head_count_kv", 2);
        int64_t HD   = tripi_gguf_arch_i64(g, "attention.key_length", 256);
        int64_t topk = tripi_gguf_arch_i64(g, "expert_used_count", 8);
        if (nl <= 0 || nl > 128 || H <= 0 || H > ENG_VAL_MAX_K || (H & 3) != 0 ||
            NH <= 0 || NKV <= 0 || (NH % NKV) != 0 || HD <= 0 || (HD & 7) != 0 ||
            ne <= 0 || ne > 512 || topk <= 0 || topk > ne) {
            snprintf(err, err_cap, "invalid qwen4exp dimensions or MoE counts (nl=%d H=%lld NE=%d TOPK=%lld)",
                     nl, (long long)H, ne, (long long)topk);
            return -1;
        }
        const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
        if (!emb || !emb->ptr || eng_tensor_eff_ndims(emb) != 2 || emb->dims[0] != (uint64_t)H || emb->dims[1] < (uint64_t)V ||
            !tripi_gguf_find_tensor(g, "per_layer_token_embd.weight") ||
            !tripi_gguf_find_tensor(g, "output_hc_norm.weight") ||
            !tripi_gguf_find_tensor(g, "output_hc_down.weight") ||
            !tripi_gguf_find_tensor(g, "output_hc_up.weight")) {
            snprintf(err, err_cap, "missing required qwen4exp global/PLE/HC tensors");
            return -1;
        }
        return 0;
    }

    if (fam == TRIPI_FAMILY_GPTOSS) {
        int64_t nl   = tripi_gguf_arch_i64(g, "block_count", 36);
        int64_t H    = tripi_gguf_arch_i64(g, "embedding_length", 2880);
        int64_t NH   = tripi_gguf_arch_i64(g, "attention.head_count", 64);
        int64_t NKV  = tripi_gguf_arch_i64(g, "attention.head_count_kv", 8);
        int64_t HD   = tripi_gguf_arch_i64(g, "attention.key_length", 64);
        int64_t topk = tripi_gguf_arch_i64(g, "expert_used_count", 4);
        if (nl <= 0 || nl > ENG_VAL_MAX_NL || H <= 0 || H > ENG_VAL_MAX_K ||
            NH <= 0 || NKV <= 0 || (NH % NKV) != 0 || HD <= 0 ||
            ne <= 0 || ne > 512 || topk <= 0 || topk > ne) {
            snprintf(err, err_cap, "invalid gpt-oss dimensions or MoE counts (nl=%lld H=%lld NE=%d TOPK=%lld)",
                     (long long)nl, (long long)H, ne, (long long)topk);
            return -1;
        }
        const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
        const TriPiGgufTensor *onorm = tripi_gguf_find_tensor(g, "output_norm.weight");
        if (!emb || !emb->ptr || eng_tensor_eff_ndims(emb) != 2 || emb->dims[0] != (uint64_t)H || emb->dims[1] < (uint64_t)V ||
            !onorm || !onorm->ptr || eng_tensor_eff_ndims(onorm) != 1 || onorm->dims[0] != (uint64_t)H) {
            snprintf(err, err_cap, "missing or mismatched gpt-oss global tensors");
            return -1;
        }
        return 0;
    }

    if (fam == TRIPI_FAMILY_FLUNG) {
        int64_t nl = tripi_gguf_arch_i64(g, "block_count", TRIPI_FLUNG_DEFAULT_NL);
        int64_t H  = tripi_gguf_arch_i64(g, "embedding_length", TRIPI_FLUNG_DEFAULT_H);
        int64_t NH = tripi_gguf_arch_i64(g, "attention.head_count", TRIPI_FLUNG_DEFAULT_NH);
        int64_t FF = tripi_gguf_arch_i64(g, "feed_forward_length", TRIPI_FLUNG_DEFAULT_FF);
        const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
        if (nl <= 0 || nl > ENG_VAL_MAX_NL || H <= 0 || H > ENG_VAL_MAX_K || NH <= 0 || FF <= 0 ||
            !emb || !emb->ptr || eng_tensor_eff_ndims(emb) != 2 || emb->dims[0] != (uint64_t)H || emb->dims[1] < (uint64_t)V) {
            snprintf(err, err_cap, "missing or mismatched flung dimensions or token_embd.weight");
            return -1;
        }
        return 0;
    }

    if (fam == TRIPI_FAMILY_GEMMA4) {
        int nl = tripi_gguf_base_block_count(g, NULL);
        int64_t H = tripi_gguf_arch_i64(g, "embedding_length", 0);
        if (nl <= 0 || H <= 0) {
            snprintf(err, err_cap, "invalid gemma4 block_count=%d or embedding_length=%lld", nl, (long long)H);
            return -1;
        }
        return 0;
    }

    if (fam == TRIPI_FAMILY_NEMOTRON_H) {
        int64_t nl = tripi_gguf_arch_i64(g, "block_count", 0);
        int64_t H  = tripi_gguf_arch_i64(g, "embedding_length", 0);
        const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
        const TriPiGgufTensor *onorm = tripi_gguf_find_tensor(g, "output_norm.weight");
        if (nl <= 0 || H <= 0 ||
            !emb || !emb->ptr || eng_tensor_eff_ndims(emb) != 2 || emb->dims[0] != (uint64_t)H || emb->dims[1] < (uint64_t)V ||
            !onorm || !onorm->ptr || eng_tensor_eff_ndims(onorm) != 1 || onorm->dims[0] != (uint64_t)H) {
            snprintf(err, err_cap, "missing or mismatched nemotron_h global metadata/tensors");
            return -1;
        }
        return 0;
    }

    snprintf(err, err_cap, "unhandled backend family=%d", (int)fam);
    return -1;
}

TriPiEngine *tripi_engine_create(const TriPiEngineConfig *cfg) {
    return tripi_engine_create_ex(cfg, NULL);
}

TriPiEngine *tripi_engine_create_ex(const TriPiEngineConfig *cfg,
                                    const TriPiEnginePhaseThreads *phase_opt) {
    if (!cfg || !cfg->gguf_path || !cfg->gguf_path[0]) return NULL;
    uint32_t abi_got = tripi_v4_abi_version();
    if (abi_got != TRIPI_V4_ABI_VERSION) {
        fprintf(stderr, "tripi_engine: libtripi_v4 ABI mismatch: runtime=0x%08x expected=0x%08x (rebuild binaries and shared libraries together)\n",
                abi_got, (uint32_t)TRIPI_V4_ABI_VERSION);
        return NULL;
    }
    if (!tripi_policy_valid(cfg->npu_policy) ||
        !tripi_policy_valid(cfg->gpu_head_policy) ||
        !tripi_policy_valid(cfg->gpu_shared_policy) ||
        !tripi_policy_valid(cfg->bounded_kv_policy)) {
        fprintf(stderr, "tripi_engine: invalid TriPiPolicy value (must be -1, 0, or 1)\n");
        return NULL;
    }
    if (phase_opt) {
        if (phase_opt->prefill_threads < 0 || phase_opt->prefill_threads > TRIPI_PHASE_THREADS_MAX ||
            phase_opt->decode_threads < 0 || phase_opt->decode_threads > TRIPI_PHASE_THREADS_MAX) {
            fprintf(stderr,
                    "tripi_engine: error: phase thread override out of range [0, %d] (prefill=%d, decode=%d)\n",
                    TRIPI_PHASE_THREADS_MAX, phase_opt->prefill_threads, phase_opt->decode_threads);
            return NULL;
        }
    }
    bool has_exp_pf  = (phase_opt && phase_opt->prefill_threads > 0);
    bool has_exp_dec = (phase_opt && phase_opt->decode_threads > 0);
    int env_pf = 0, env_dec = 0;
    char env_err[256] = {0};
    if (tripi_config_parse_phase_threads_env_ex(has_exp_pf, has_exp_dec,
                                                &env_pf, &env_dec,
                                                env_err, sizeof(env_err)) != 0) {
        fprintf(stderr, "tripi_engine: error: %s\n",
                env_err[0] ? env_err : "invalid TRIPI_PREFILL_THREADS / TRIPI_DECODE_THREADS");
        return NULL;
    }
    int req_pf  = has_exp_pf  ? phase_opt->prefill_threads : env_pf;
    int req_dec = has_exp_dec ? phase_opt->decode_threads  : env_dec;
    TriPiCfgSource src_pf  = has_exp_pf  ? TRIPI_CFG_SRC_EXPLICIT
                           : (env_pf > 0 ? TRIPI_CFG_SRC_ENV : TRIPI_CFG_SRC_DEFAULT);
    TriPiCfgSource src_dec = has_exp_dec ? TRIPI_CFG_SRC_EXPLICIT
                           : (env_dec > 0 ? TRIPI_CFG_SRC_ENV : TRIPI_CFG_SRC_DEFAULT);
    if (cfg->n_threads > 0) {
        if (req_pf > cfg->n_threads) {
            fprintf(stderr, "tripi_engine: error: prefill_threads (%d) exceeds explicit n_threads (%d)\n",
                    req_pf, cfg->n_threads);
            return NULL;
        }
        if (req_dec > cfg->n_threads) {
            fprintf(stderr, "tripi_engine: error: decode_threads (%d) exceeds explicit n_threads (%d)\n",
                    req_dec, cfg->n_threads);
            return NULL;
        }
    }
    double t0 = tripi_eng_now_sec();

    TriPiEngine *eng = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    if (!eng) return NULL;
    eng->dma_lat_fd = -1;
    eng->lora_scale_mult = 1.0f;
    eng->w2_pf_allow_npu  = -1;
    eng->w2_pf_allow_gpu  = -1;
    eng->w2_dec_allow_gpu = -1;
    eng->req_n_threads        = cfg->n_threads;
    atomic_init(&eng->phase_thr_packed, tripi_eng_pack_phase_thr(req_pf, req_dec, src_pf, src_dec));
    atomic_init(&eng->resolved_cfg_pub, (const TriPiResolvedConfig *)NULL);
    pthread_mutex_init(&eng->phase_thr_mu, NULL);
    eng->phase_thr_mu_init = true;
    memset(&eng->spec_gate, 0, sizeof(eng->spec_gate)); /* speculation auto-gate aggregate starts at zero */
    tripi_spec_econ_prior_reset(&eng->spec_prior);
    pthread_mutex_init(&eng->spec_prior_mu, NULL);
    eng->cfg = *cfg;
    eng->w2_gpu_user_explicit = (cfg->gpu_head_policy != TRIPI_POLICY_OFF && cfg->gpu_head_frac > 0.0f);
    eng->cfg.gguf_path     = tripi_eng_keep_strdup(&eng->keep, cfg->gguf_path);
    eng->cfg.eagle3_path   = tripi_eng_keep_strdup(&eng->keep, cfg->eagle3_path);
    eng->cfg.mtp_gguf_path = tripi_eng_keep_strdup(&eng->keep, cfg->mtp_gguf_path);
    eng->cfg.drafter_path     = tripi_eng_keep_strdup(&eng->keep, cfg->drafter_path);
    eng->cfg.solospec_dir     = tripi_eng_keep_strdup(&eng->keep, cfg->solospec_dir);
    eng->cfg.draft_heads_path = tripi_eng_keep_strdup(&eng->keep, cfg->draft_heads_path);
    eng->cfg.tstream_path     = tripi_eng_keep_strdup(&eng->keep, cfg->tstream_path);
    eng->cfg.npu_cache_dir = tripi_eng_keep_strdup(&eng->keep, cfg->npu_cache_dir);
    eng->cfg.spv_dir       = tripi_eng_keep_strdup(&eng->keep, cfg->spv_dir);
    eng->cfg.lora_path     = tripi_eng_keep_strdup(&eng->keep, cfg->lora_path);
    if (eng->cfg.lora_scale == 0.0f) eng->cfg.lora_scale = 1.0f;
    if (eng->cfg.n_loras < 0) eng->cfg.n_loras = 0;
    if (eng->cfg.n_loras > TRIPI_MAX_LORAS) eng->cfg.n_loras = TRIPI_MAX_LORAS;
    for (int li = 0; li < eng->cfg.n_loras; li++) {
        eng->cfg.lora_paths[li] = tripi_eng_keep_strdup(&eng->keep, cfg->lora_paths[li]);
        if (eng->cfg.lora_scales[li] == 0.0f) eng->cfg.lora_scales[li] = eng->cfg.lora_scale;
    }
    if (!eng->cfg.gguf_path) { tripi_engine_destroy(eng); return NULL; }
    if (eng->cfg.tmax <= 0) eng->cfg.tmax = 4096;

    tripi_mem_ledger_init(&eng->plan.mem);

    /* Detect native pixelLM-10M SafeTensors dir/file BEFORE GGUF open & GGUF tokenizer init */
    if (tripi_pixel_is_model_path(eng->cfg.gguf_path)) {
        return create_pixellm_engine(eng, t0);
    }

    double t_gg0 = tripi_eng_now_sec();
    eng->gguf = tripi_gguf_open(eng->cfg.gguf_path);
    if (!eng->gguf) { tripi_engine_destroy(eng); return NULL; }
    eng->info.load_timers.gguf_open_ms = (tripi_eng_now_sec() - t_gg0) * 1e3;

    uint64_t gguf_total_bytes = 0;
    for (int s = 0; s < tripi_gguf_num_shards(eng->gguf); s++) {
        gguf_total_bytes += tripi_gguf_shard_size(eng->gguf, s);
    }
    eng->plan.mem.file_map_bytes = gguf_total_bytes;

    const char *arch = tripi_gguf_arch(eng->gguf);
    if (!arch || !arch[0]) {
        fprintf(stderr,
                "tripi_engine: error: GGUF '%s' is missing required 'general.architecture' metadata; "
                "refusing to guess a backend (use 'tripi-cli --inspect -m <path>' to inspect unknown files)\n",
                eng->cfg.gguf_path);
        tripi_engine_destroy(eng);
        return NULL;
    }
    snprintf(eng->info.arch, sizeof(eng->info.arch), "%s", arch);

    int64_t ne_i64 = tripi_gguf_arch_i64(eng->gguf, "expert_count", 0);
    if (ne_i64 < 0 || ne_i64 > 65536) {
        fprintf(stderr,
                "tripi_engine: error: arch=%s has invalid expert_count=%lld in '%s'\n",
                arch, (long long)ne_i64, eng->cfg.gguf_path);
        tripi_engine_destroy(eng);
        return NULL;
    }
    int ne = (int)ne_i64;

    TriPiArchProbe probe;
    memset(&probe, 0, sizeof(probe));
    probe.arch             = arch;
    probe.expert_count     = ne;
    probe.gguf_total_bytes = gguf_total_bytes;
    eng->arch_desc = tripi_registry_find(&probe);
    if (!eng->arch_desc) {
        if (ne > 0) {
            fprintf(stderr,
                    "tripi_engine: error: unsupported MoE architecture '%s' (expert_count=%d) in '%s'; "
                    "refusing generic MoE/dense fallback (supported: %s; use 'tripi-cli --inspect' to inspect)\n",
                    arch, ne, eng->cfg.gguf_path, tripi_registry_supported_archs_summary());
        } else {
            fprintf(stderr,
                    "tripi_engine: error: unsupported or ambiguous architecture '%s' in '%s'; "
                    "refusing dense fallback (supported: %s; use 'tripi-cli --inspect' to inspect)\n",
                    arch, eng->cfg.gguf_path, tripi_registry_supported_archs_summary());
        }
        tripi_engine_destroy(eng);
        return NULL;
    }

    if ((eng->arch_desc->caps & TRIPI_CAP_STANDALONE) != 0) {
        if (eng->arch_desc->load) {
            (void)eng->arch_desc->load(eng);
        } else {
            fprintf(stderr,
                    "tripi_engine: error: arch=%s ('%s') uses a standalone backend API "
                    "(TriPiNemotronH / TriPiIdeogram4) and is not yet wired into tripi_engine_create()\n",
                    arch, eng->arch_desc->name ? eng->arch_desc->name : arch);
        }
        tripi_engine_destroy(eng);
        return NULL;
    }

    bool desc_is_builtin = tripi_registry_is_builtin(eng->arch_desc);
    if (eng->arch_desc->load == NULL &&
        ((eng->arch_desc->caps & TRIPI_CAP_SYNTHETIC) != 0 ||
         eng->arch_desc->family < TRIPI_FAMILY_DENSE ||
         eng->arch_desc->family > TRIPI_FAMILY_NEMOTRON_H)) {
        fprintf(stderr,
                "tripi_engine: error: arch=%s matched descriptor '%s' (family=%d) which has no GGUF loader hook\n",
                arch, eng->arch_desc->name ? eng->arch_desc->name : arch, eng->arch_desc->family);
        tripi_engine_destroy(eng);
        return NULL;
    }

    TriPiModelFamily target_fam = (TriPiModelFamily)eng->arch_desc->family;
    eng->owned_family = target_fam;

    if (eng->arch_desc->load == NULL && target_fam == TRIPI_FAMILY_PIXELLM) {
        fprintf(stderr,
                "tripi_engine: error: arch=%s requires SafeTensors model directory/file, not GGUF ('%s')\n",
                arch, eng->cfg.gguf_path);
        tripi_engine_destroy(eng);
        return NULL;
    }

    /* Keep existing LoopRes guard BEFORE any tokenizer, pool, buffer, or device allocation */
    if ((desc_is_builtin || eng->arch_desc->load == NULL) && target_fam != TRIPI_FAMILY_MOE &&
        (tripi_gguf_arch_i64(eng->gguf, "loopres.num_loops", 0) >= 2 || eng_gguf_has_loopres_tensors(eng->gguf))) {
        fprintf(stderr,
                "tripi_engine: error: LoopRes model detected on arch=%s (unsupported family); refusing to silently skip Pass 2\n",
                arch);
        tripi_engine_destroy(eng);
        return NULL;
    }

    /* Validate GGUF layout (metadata, ranges, attention, recurrence, vocabulary, tensor shapes/types,
     * and auxiliary passes) BEFORE hashing, tokenizer allocation, placement, worker pool, packing, or device access. */
    if (desc_is_builtin || eng->arch_desc->load == NULL) {
        char verr[384] = {0};
        if (eng_validate_gguf_layout(eng->gguf, arch, target_fam, ne, verr, sizeof(verr)) != 0) {
            fprintf(stderr, "tripi_engine: error: incompatible layout for arch=%s ('%s'): %s\n",
                    arch, eng->cfg.gguf_path, verr[0] ? verr : "layout validation failed");
            tripi_engine_destroy(eng);
            return NULL;
        }
    }

    (void)tripi_hash_gguf_model(eng->gguf, 0, eng->model_fp);

    /* S2: Resolve ALL device requirements, reject incompatible configs, and reserve accelerator
     * leases BEFORE tokenizer init, placement probes, cache discovery, or any backend open. */
    if (eng_resolve_and_acquire_device_lease(eng, arch, target_fam, ne) != 0) {
        tripi_engine_destroy(eng);
        return NULL;
    }

    double t_tk0 = tripi_eng_now_sec();
    eng->tok = tripi_tok_from_gguf(eng->gguf);
    if (!eng->tok) { tripi_engine_destroy(eng); return NULL; }
    eng->info.load_timers.tok_init_ms = (tripi_eng_now_sec() - t_tk0) * 1e3;
    eng->pld = tripi_pld_create(3, 12, 2);
    snprintf(eng->info.default_template, sizeof(eng->info.default_template), "%s",
             tripi_tok_default_template(eng->tok));

    /* W2: Placement policy hints before load (suppressed on unreserved CPU-only engines so
     * TRIPI_PLACEMENT_POLICY / TRIPI_PLACEMENT_AUTOTUNE cannot trigger probes or accel hints). */
    TriPiPlacementMode w2_mode = eng->unreserved_cpu_only ? TRIPI_PLACE_MODE_OFF : tripi_placement_resolve_mode();
    bool w2_autotune_req = (!eng->unreserved_cpu_only && w2_mode == TRIPI_PLACE_MODE_AUTO) &&
                           tripi_placement_autotune_requested();
    if (w2_mode != TRIPI_PLACE_MODE_OFF) {
        int model_nl_est = (int)tripi_gguf_arch_i64(eng->gguf, "block_count", 0);
        const TriPiGgufTensor *g0_w2 = tripi_gguf_find_tensor(eng->gguf, "blk.0.ffn_gate.weight");
        TriPiWeightFmt w2_fmt = tripi_placement_classify_ggml_type(g0_w2 ? g0_w2->ggml_type : 0, false);

        TriPiPlacementDecision w2_dec;
        memset(&w2_dec, 0, sizeof(w2_dec));
        bool has_npu_hint = (eng->cfg.npu_policy != TRIPI_POLICY_OFF);
        bool has_gpu_hint = (eng->cfg.gpu_head_policy != TRIPI_POLICY_OFF);
        /* Pre-load lookup uses static table only (fp = NULL) so runtime capabilities are never mismatched. */
        (void)tripi_placement_select(
            arch, w2_fmt, model_nl_est, has_npu_hint, has_gpu_hint, NULL,
            0.0, 0.0, 0.0, 0.25f, NULL, NULL, 0, 0.0, 2500.0, NULL, NULL, &w2_dec);
        TriPiPlacementCandidate pf_c = w2_dec.prefill;
        TriPiPlacementCandidate dec_c = w2_dec.decode_m1;
        bool pf_known  = w2_dec.prefill_static_known;
        bool dec_known = w2_dec.decode_static_known;

        /* Only turn off AUTO resources before load when NOT about to run runtime autotune,
         * and only when the architecture actually matched a known static policy. */
        if (!w2_autotune_req) {
            if (eng->cfg.npu_policy == TRIPI_POLICY_AUTO &&
                pf_known && dec_known && !pf_c.use_npu && !dec_c.use_npu) {
                eng->cfg.npu_policy = TRIPI_POLICY_OFF;
            }
            if (eng->cfg.gpu_head_policy == TRIPI_POLICY_AUTO && eng->cfg.gpu_head_frac <= 0.0f && dec_known) {
                eng->cfg.gpu_head_frac = dec_c.gpu_head_frac;
                if (eng->cfg.gpu_head_frac <= 0.0f) {
                    eng->cfg.gpu_head_policy = TRIPI_POLICY_OFF;
                }
            }
        }
        if (eng->cfg.log_plan) {
            fprintf(stderr, "[tripi_w2] arch=%s wfmt=%d nl=%d src=static pf(npu=%d,gpu=%.2f,t=%d) dec(npu=%d,gpu=%.2f,t=%d)\n",
                    arch, (int)w2_fmt, model_nl_est,
                    pf_c.use_npu ? 1 : 0, pf_c.gpu_head_frac, pf_c.n_threads,
                    dec_c.use_npu ? 1 : 0, dec_c.gpu_head_frac, dec_c.n_threads);
        }
    }

    /* Resolve evidence-driven defaults: CPU phase, KV dtype, Bounded-KV policy, GPU head */
    bool is_tiny_dense = (target_fam == TRIPI_FAMILY_DENSE && gguf_total_bytes < (1536ULL << 20));
    bool is_dense27b_arch = eng_arch_is_dense27b_npu(arch);
    bool is_dense27b_npu_cand = (!eng->unreserved_cpu_only &&
                                 target_fam == TRIPI_FAMILY_MOE && ne == 0 && is_dense27b_arch &&
                                 eng->cfg.npu_policy != TRIPI_POLICY_OFF &&
                                 (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) != 0u &&
                                 tripi_eng_discover_dense27b_cache(eng, eng->dense27b_dir));
    TriPiCpuPhase cpu_phase = is_tiny_dense ? TRIPI_CPU_PHASE_TINY_DENSE
                            : ((is_dense27b_npu_cand || target_fam == TRIPI_FAMILY_GEMMA4)
                               ? TRIPI_CPU_PHASE_COOP_3WAY : TRIPI_CPU_PHASE_MOE_DECODE);
    tripi_planner_select_cpus(cpu_phase, eng->cfg.n_threads, &eng->plan.cpu);
    if (eng->req_n_threads <= 0) {
        int need_thr = (req_pf > req_dec) ? req_pf : req_dec;
        if (need_thr > eng->plan.cpu.n_threads) {
            tripi_planner_select_cpus(cpu_phase, need_thr, &eng->plan.cpu);
        }
    }
    tripi_planner_init_bw_profile(eng->plan.cpu.is_cix_p1, &eng->plan.bw);
    eng->plan.rec_moe_split_e = -1;
    eng->cfg.n_threads = eng->plan.cpu.n_threads;

    /* B6 calibrated M=1 head split estimate (honors TRIPI_GPU_HEAD_FMT; used when
     * gpu_head_policy == ON without explicit gpu_head_frac, and logged in --log-plan). */
    {
        const TriPiGgufTensor *out_t = tripi_gguf_find_tensor(eng->gguf, "output.weight");
        if (!out_t) out_t = tripi_gguf_find_tensor(eng->gguf, "token_embd.weight");
        if (out_t && out_t->ndims >= 2 && out_t->nbytes > 0) {
            double k_dim = (double)out_t->dims[0];
            double v_dim = (double)out_t->dims[1];
            bool use_q4_gpu = tripi_eng_gpu_head_wants_q4(out_t, true);
            double gpu_full_b = use_q4_gpu ? (v_dim * k_dim * (5.0 / 8.0))
                                           : (v_dim * (k_dim + (k_dim / 32.0) * 2.0));
            double cpu_scale = (out_t->ggml_type == 8 /* Q8_0 */) ? 0.96 : 0.85;
            eng->plan.rec_gpu_head_frac = tripi_planner_recommend_gpu_head_frac(
                &eng->plan.bw, (double)out_t->nbytes, gpu_full_b, 1, cpu_scale,
                &eng->plan.est_head_cpu_ms, &eng->plan.est_head_split_ms);
        }
    }

    {
        int arch_default_kv = tripi_registry_resolve_kv_type(eng->arch_desc, &probe);
        TriPiConfigModelInput minp = {
            .n_threads       = eng->cfg.n_threads,
            .prefill_threads = req_pf,
            .decode_threads  = req_dec,
            .tmax            = eng->cfg.tmax,
            .kv_type         = eng->cfg.kv_type,
            .kv_window       = eng->cfg.kv_window,
            .kv_sinks        = eng->cfg.kv_sinks,
            .gpu_head_frac   = eng->cfg.gpu_head_frac,
            .spv_dir         = eng->cfg.spv_dir,
        };
        tripi_config_resolve_all(NULL, &minp, arch_default_kv, NULL, &eng->resolved_cfg);
    }

    if (eng->cfg.kv_type < 0) {
        eng->cfg.kv_type = eng->resolved_cfg.model.kv_type;
    }
    eng->plan.resolved_kv_type = eng->cfg.kv_type;

    if (eng->cfg.bounded_kv_policy == TRIPI_POLICY_OFF && eng->cfg.kv_window <= 0) {
        eng->cfg.kv_window = 0;
        eng->plan.bounded_kv_enabled = false;
    } else if (eng->cfg.bounded_kv_policy == TRIPI_POLICY_ON && eng->cfg.kv_window <= 0) {
        eng->cfg.kv_window = 2048;
        if (eng->cfg.kv_sinks <= 0) eng->cfg.kv_sinks = 64;
        eng->plan.bounded_kv_enabled = true;
    } else {
        eng->plan.bounded_kv_enabled = (eng->cfg.kv_window > 0);
    }

    if (eng->unreserved_cpu_only || eng->cfg.gpu_head_policy == TRIPI_POLICY_OFF ||
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_HEAD) == 0u) {
        eng->cfg.gpu_head_frac    = 0.0f;
        eng->w2_gpu_user_explicit = false;
    } else if (eng->cfg.gpu_head_policy == TRIPI_POLICY_ON && eng->cfg.gpu_head_frac <= 0.0f) {
        /* TRIPI_POLICY_ON with gpu_head_frac <= 0 requests B6 calibrated placement (may select 0.0 on
         * small vocabularies where GPU dispatch latency outweighs split savings). */
        eng->cfg.gpu_head_frac = eng->plan.rec_gpu_head_frac;
    }
    eng->plan.gpu_head_frac    = eng->cfg.gpu_head_frac;
    eng->plan.gpu_head_enabled = (eng->cfg.gpu_head_frac > 0.0f);

    /* Init Cortex-A720 worker pool using explicit verified planner CPU list */
    int lfd = open("/dev/cpu_dma_latency", O_WRONLY);
    if (lfd >= 0) {
        int32_t zero = 0;
        if (write(lfd, &zero, sizeof(zero)) == (ssize_t)sizeof(zero)) eng->dma_lat_fd = lfd;
        else close(lfd);
    }
    bool needs_v4_rt = (eng->arch_desc->load == NULL) &&
                       (target_fam == TRIPI_FAMILY_DENSE ||
                        target_fam == TRIPI_FAMILY_MOE ||
                        target_fam == TRIPI_FAMILY_QWEN4 ||
                        target_fam == TRIPI_FAMILY_GPTOSS);
    if (needs_v4_rt) {
        bool allow_phase_thr = eng->resolved_cfg.runtime.f9_phase_threads;
        TriPiRuntimeConfig rcfg;
        memset(&rcfg, 0, sizeof(rcfg));
        rcfg.abi_version = TRIPI_V4_ABI_VERSION;
        rcfg.struct_size = (uint32_t)sizeof(rcfg);
        for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) rcfg.cpu_ids[i] = -1;
        int active_override = 0;
        if (allow_phase_thr && is_dense27b_npu_cand && eng->plan.cpu.is_cix_p1 &&
            eng->plan.cpu.n_threads == 7 && eng->plan.cpu.npu_host_cpu == 0) {
            /* Phase 8 F9: spawn 8 A720 workers with cpu0 as parked tid=7.
             * NPU prefill/verify runs on 7 cores (cpu0 exclusive to NPU worker);
             * pure-CPU M=1 decode wakes tid=7 (cpu0) for full 8-core A720 speed. */
            rcfg.worker_count = 8u;
            for (int i = 0; i < 7; i++) rcfg.cpu_ids[i] = eng->plan.cpu.cpu_ids[i];
            rcfg.cpu_ids[7] = eng->plan.cpu.npu_host_cpu;
            active_override = 7;
        } else {
            int nw = eng->plan.cpu.n_threads;
            if (nw < 1) nw = 1;
            if (nw > TRIPI_V4_MAX_THREADS) nw = TRIPI_V4_MAX_THREADS;
            rcfg.worker_count = (uint32_t)nw;
            for (int i = 0; i < nw; i++) rcfg.cpu_ids[i] = eng->plan.cpu.cpu_ids[i];
        }
        int rt_rc = tripi_runtime_create(&rcfg, &eng->v4_rt);
        if (rt_rc != 0 || !eng->v4_rt) {
            fprintf(stderr, "tripi_engine: failed to initialize v4 runtime (rc=%d)\n", rt_rc);
            tripi_engine_destroy(eng);
            return NULL;
        }
        if (active_override > 0) {
            (void)tripi_runtime_set_active_threads(eng->v4_rt, active_override);
        }
        eng->d27_base_coop_threads = (active_override > 0)
                                   ? active_override
                                   : (int)rcfg.worker_count;
    }

    int rc = -1;
    if (eng->arch_desc && eng->arch_desc->load)     rc = eng->arch_desc->load(eng);
    else if (target_fam == TRIPI_FAMILY_GEMMA4)     rc = load_gemma4(eng);
    else if (target_fam == TRIPI_FAMILY_FLUNG)      rc = load_flung(eng);
    else if (target_fam == TRIPI_FAMILY_NEMOTRON_H) rc = tripi_eng_load_nemotron_h(eng);
    else if (target_fam == TRIPI_FAMILY_QWEN4)      rc = tripi_eng_load_qwen4(eng);
    else if (target_fam == TRIPI_FAMILY_GPTOSS)     rc = tripi_eng_load_gptoss(eng);
    else if (target_fam == TRIPI_FAMILY_MOE)        rc = tripi_eng_load_moe_family(eng);
    else if (target_fam == TRIPI_FAMILY_DENSE)      rc = tripi_eng_load_dense_gqa(eng);
    else {
        fprintf(stderr, "tripi_engine: error: no backend loader for arch=%s (family=%d)\n",
                arch, (int)target_fam);
        rc = -1;
    }
    if (rc != 0) {
        fprintf(stderr, "tripi_engine: failed to load arch=%s (%s)\n", arch, eng->cfg.gguf_path);
        tripi_engine_destroy(eng);
        return NULL;
    }
    if (eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe && eng->model_fp[0]) {
#if defined(__GNUC__)
        if (tripi_v4_moe_set_mkkv_model_fp)
#endif
            (void)tripi_v4_moe_set_mkkv_model_fp(eng->v4_moe, eng->model_fp);
    }
    if (eng->HC < 1) eng->HC = 1;
    eng->plan.mem.host_anon_bytes += eng->info.kv_bytes;

    {
        TriPiLoraLoadItem litems[TRIPI_MAX_LORAS];
        int n_litems = 0;
        if (eng->cfg.n_loras > 0) {
            for (int li = 0; li < eng->cfg.n_loras && n_litems < TRIPI_MAX_LORAS; li++) {
                if (eng->cfg.lora_paths[li] && eng->cfg.lora_paths[li][0]) {
                    litems[n_litems].path_or_dir = eng->cfg.lora_paths[li];
                    litems[n_litems].scale       = eng->cfg.lora_scales[li];
                    n_litems++;
                }
            }
        } else if (eng->cfg.lora_path && eng->cfg.lora_path[0]) {
            litems[0].path_or_dir = eng->cfg.lora_path;
            litems[0].scale       = eng->cfg.lora_scale;
            n_litems = 1;
        }
        if (n_litems > 0) {
            if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
                fprintf(stderr,
                        "tripi_engine: error: runtime --lora requires CPU projection execution; "
                        "arch=%s runs fused TNPU0003/TNPU0004 binary graphs (use an offline-merged GGUF)\n",
                        arch);
                tripi_engine_destroy(eng);
                return NULL;
            }
            if (eng->info.family == TRIPI_FAMILY_PIXELLM || eng->info.family == TRIPI_FAMILY_NEMOTRON_H) {
                fprintf(stderr, "tripi_engine: error: runtime --lora is not supported for arch=%s\n", arch);
                tripi_engine_destroy(eng);
                return NULL;
            }
            char lerr[256] = {0};
            eng->lora = tripi_lora_open_stack(litems, n_litems,
                                              eng->info.nl, eng->info.H, eng->info.FF,
                                              lerr, sizeof(lerr));
            if (!eng->lora) {
                fprintf(stderr, "tripi_engine: error: failed to load --lora (%d adapter%s): %s\n",
                        n_litems, n_litems == 1 ? "" : "s", lerr[0] ? lerr : "unknown error");
                tripi_engine_destroy(eng);
                return NULL;
            }
            const TriPiLoraSpec *lspec = tripi_lora_spec(eng->lora);
            int attach_rc = -1;
            switch (eng->info.family) {
                case TRIPI_FAMILY_DENSE:  attach_rc = tripi_v4_dense_set_lora(eng->v4_dense, lspec); break;
                case TRIPI_FAMILY_MOE:    attach_rc = tripi_v4_moe_set_lora(eng->v4_moe, lspec); break;
                case TRIPI_FAMILY_QWEN4:  attach_rc = tripi_v4_q4_set_lora(eng->v4_q4, lspec); break;
                case TRIPI_FAMILY_GPTOSS: attach_rc = tripi_v4_gptoss_set_lora(eng->v4_gptoss, lspec); break;
                case TRIPI_FAMILY_FLUNG:  attach_rc = tripi_flung_set_lora(eng->flung, lspec); break;
                default: attach_rc = -1; break;
            }
            if (attach_rc != 0) {
                fprintf(stderr,
                        "tripi_engine: error: failed to attach --lora to arch=%s "
                        "(check layer count, projection shapes, or unsupported slot for this architecture)\n",
                        arch);
                tripi_engine_destroy(eng);
                return NULL;
            }
            eng->info.has_lora = true;
            eng->info.n_loras  = n_litems;
            if (is_dense27b_npu_cand && eng->dense27b_dir[0]) {
                fprintf(stderr,
                        "tripi_engine: runtime LoRA active (%d adapter%s, %d pairs); running CPU path "
                        "(use offline-merged GGUF for NPU)\n",
                        n_litems, n_litems == 1 ? "" : "s", tripi_lora_num_pairs(eng->lora));
            }
            is_dense27b_npu_cand = false;
            eng->dense27b_dir[0] = '\0';
            if (eng->v4_rt && eng->info.family != TRIPI_FAMILY_FLUNG) {
                (void)tripi_runtime_set_active_threads(eng->v4_rt, tripi_runtime_get_spawned_threads(eng->v4_rt));
            }
        }
    }

    {
        TriPiArchProbe bprobe = probe;
        bprobe.expert_count = eng->info.NE;
        bprobe.has_stream   = eng->info.has_stream;
        bprobe.has_loopres  = eng->info.has_loopres;
        bprobe.num_loops    = eng->info.num_loops;
        eng->info.can_batch = tripi_registry_can_batch(eng->arch_desc, &bprobe) ||
                              (!eng->info.has_stream && !eng->info.has_loopres &&
                               eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner != NULL);
        eng->info.max_batch_cap = eng->info.can_batch ? 8 : 1;
    }
    eng->info.kv_window = eng->cfg.kv_window;
    eng->info.kv_sinks  = eng->cfg.kv_sinks;
    if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner != NULL) {
        TriPiGemma4Info gi;
        tripi_gemma4_info(eng->gemma4_runner, &gi);
        eng->info.kv_window                = gi.global_kv_window;
        eng->info.kv_sinks                 = gi.global_kv_sinks;
        eng->info.global_kv_window         = gi.global_kv_window;
        eng->info.global_kv_sinks          = gi.global_kv_sinks;
        eng->info.global_kv_ring           = gi.global_kv_ring;
        eng->info.effective_context_window = (gi.global_kv_window > 0 && gi.global_kv_window < eng->info.tmax)
                                           ? gi.global_kv_window : eng->info.tmax;
        eng->info.has_fused_topk           = tripi_gemma4_has_fused_topk(eng->gemma4_runner);
    } else {
        eng->info.global_kv_window         = eng->info.kv_window;
        eng->info.global_kv_sinks          = eng->info.kv_sinks;
        eng->info.global_kv_ring           = eng->info.kv_window;
        eng->info.effective_context_window = (eng->info.kv_window > 0 && eng->info.kv_window < eng->info.tmax)
                                           ? eng->info.kv_window : eng->info.tmax;
        eng->info.has_fused_topk           = true;
    }
    snprintf(eng->info.model_fp, sizeof(eng->info.model_fp), "%s", eng->model_fp);
    {
        TriPiSha256 th;
        tripi_sha256_init(&th);
        int32_t tmeta[6] = {
            tripi_tok_vocab_size(eng->tok),
            (int32_t)tripi_tok_mode(eng->tok),
            tripi_tok_bos_id(eng->tok),
            tripi_tok_eos_id(eng->tok),
            tripi_tok_eot_id(eng->tok),
            tripi_tok_pad_id(eng->tok)
        };
        tripi_sha256_update(&th, tmeta, sizeof(tmeta));
        int32_t vs = tmeta[0];
        int32_t stride = (vs > 256) ? (vs / 256) : 1;
        for (int32_t tid = 0; tid < vs; tid += stride) {
            uint32_t pl = 0;
            const char *ps = tripi_tok_piece(eng->tok, tid, &pl);
            if (ps && pl > 0) tripi_sha256_update(&th, ps, pl);
        }
        uint8_t dig[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&th, dig);
        tripi_sha256_hex(dig, eng->info.tok_fp);
    }

    /* Compute logical kernel weight bytes per M=1 pass (I2; distinct from physical DRAM traffic).
     * For Gemma-4, sum actual packed runtime tier bytes (NPU wbuf + GPU chain + head pack) so
     * fast/balanced/lossless tiers reflect their true weight footprints rather than the Q8 GGUF.
     * For non-Gemma models, sum active GGUF tensor bytes and include tied token_embd.weight when
     * output.weight is absent. */
    if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        TriPiGemma4Info gi;
        tripi_gemma4_info(eng->gemma4_runner, &gi);
        uint64_t g4_b = gi.npu_wbuf_bytes + gi.chain_pack_bytes + gi.head_pack_bytes;
        eng->est_active_bytes_per_tok = (double)g4_b;
    } else {
        double act_b = 0.0;
        bool has_output_w = (tripi_gguf_find_tensor(eng->gguf, "output.weight") != NULL);
        uint64_t nt_all = tripi_gguf_num_tensors(eng->gguf);
        for (uint64_t i = 0; i < nt_all; i++) {
            const TriPiGgufTensor *t = tripi_gguf_tensor_at(eng->gguf, i);
            if (!t || !t->name) continue;
            if (strstr(t->name, "per_layer") || strstr(t->name, "nextn.")) continue;
            if (strstr(t->name, "token_embd.")) {
                if (!has_output_w && strcmp(t->name, "token_embd.weight") == 0) act_b += (double)t->nbytes;
                continue;
            }
            double mult = 1.0;
            if (eng->info.has_loopres && strncmp(t->name, "blk.", 4) == 0) {
                char *endp = NULL;
                long lid = strtol(t->name + 4, &endp, 10);
                if (endp && *endp == '.' && lid >= eng->info.loopres_loop_start && lid < eng->info.loopres_loop_end) {
                    mult = (double)eng->info.loopres_num_loops;
                }
            } else if (eng->info.num_loops > 1 && strncmp(t->name, "blk.", 4) == 0) {
                mult = (double)eng->info.num_loops;
            }
            if (strstr(t->name, "_exps.") && eng->info.NE > 0 && eng->info.TOPK > 0) {
                act_b += mult * (double)t->nbytes * ((double)eng->info.TOPK / (double)eng->info.NE);
            } else {
                act_b += mult * (double)t->nbytes;
            }
        }
        eng->est_active_bytes_per_tok = act_b;
    }

    eng->h_buf       = (float *)tripi_eng_aligned64_alloc((size_t)eng->info.H * sizeof(float));
    eng->x_raw_buf   = (float *)tripi_eng_aligned64_alloc((size_t)eng->info.H * sizeof(float));
    eng->h_nextn_buf = (float *)tripi_eng_aligned64_alloc((size_t)(eng->HC * eng->info.H) * sizeof(float));
    eng->logits_buf  = (float *)tripi_eng_aligned64_alloc((size_t)eng->info.vocab * sizeof(float));
    eng->gen_out_cap = 512;
    eng->gen_out_buf = (int32_t *)malloc((size_t)eng->gen_out_cap * sizeof(int32_t));
    eng->gen_itl_cap = 512;
    eng->gen_itl_buf = (double *)malloc((size_t)eng->gen_itl_cap * sizeof(double));
    eng->gen_pass_cap      = 512;
    eng->gen_pass_ms_buf   = (double *)malloc((size_t)eng->gen_pass_cap * sizeof(double));
    eng->gen_pass_toks_buf = (double *)malloc((size_t)eng->gen_pass_cap * sizeof(double));
    eng->spec_h0     = (float *)tripi_eng_aligned64_alloc((size_t)(eng->HC * eng->info.H) * sizeof(float));
    eng->spec_h1     = (float *)tripi_eng_aligned64_alloc((size_t)(eng->HC * eng->info.H) * sizeof(float));
    eng->spec_h2     = (float *)tripi_eng_aligned64_alloc((size_t)(eng->HC * eng->info.H) * sizeof(float));
    eng->spec_h3     = (float *)tripi_eng_aligned64_alloc((size_t)eng->info.H * sizeof(float));
    eng->spec_hall   = (float *)tripi_eng_aligned64_alloc(17u * (size_t)eng->info.H * sizeof(float));
    eng->gpu_head_rot_buf = (float *)tripi_eng_aligned64_alloc(17u * (size_t)eng->info.H * sizeof(float));
    if (!eng->h_buf || !eng->x_raw_buf || !eng->h_nextn_buf || !eng->logits_buf ||
        !eng->gen_out_buf || !eng->gen_itl_buf || !eng->gen_pass_ms_buf || !eng->gen_pass_toks_buf ||
        !eng->spec_h0 || !eng->spec_h1 ||
        !eng->spec_h2 || !eng->spec_h3 || !eng->spec_hall || !eng->gpu_head_rot_buf) {
        tripi_engine_destroy(eng);
        return NULL;
    }

    if (is_dense27b_npu_cand && eng->dense27b_dir[0]) {
        TriPiDenseBundleHeader dhdr;
        char derr[256] = {0};
        double t_nv0 = tripi_eng_now_sec();
        int vrc = tripi_npu_dense_validate_dir(eng->dense27b_dir, &dhdr, derr, sizeof(derr));
        eng->info.load_timers.npu_validate_ms += (tripi_eng_now_sec() - t_nv0) * 1e3;
        if (vrc == 0 &&
            dhdr.nl == eng->info.nl && dhdr.H == eng->info.H && dhdr.FF == eng->info.FF) {
            eng->plan.npu_available = true;
            snprintf(eng->plan.npu_dir, sizeof(eng->plan.npu_dir), "%s", eng->dense27b_dir);
            eng->npu_needed_wbuf_bytes = (uint64_t)dhdr.nl * dhdr.pack_bytes;
            eng->npu_needed_dma_bytes  = 160ULL * 1024ULL * 1024ULL;
            eng->plan.npu_enabled = true;
            eng->plan.npu_lazy    = (eng->cfg.eager_npu == 0 && eng->cfg.npu_policy != TRIPI_POLICY_ON);
            eng->dense27b_lazy_pending = true;
            if (!eng->plan.npu_lazy) {
                (void)tripi_eng_try_lazy_dense27b_init(eng);
            }
        } else if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0]) {
            if (vrc != 0) {
                fprintf(stderr,
                        "tripi_engine: warning: --npu-cache '%s' failed Dense-27B validation (%s); falling back to CPU\n",
                        eng->dense27b_dir, derr[0] ? derr : "invalid bundle");
            } else {
                fprintf(stderr,
                        "tripi_engine: warning: --npu-cache '%s' Dense-27B geometry mismatch "
                        "(bundle nl=%d H=%d FF=%d vs model nl=%d H=%d FF=%d); falling back to CPU\n",
                        eng->dense27b_dir, dhdr.nl, dhdr.H, dhdr.FF, eng->info.nl, eng->info.H, eng->info.FF);
            }
        }
    }

    bool want_npu = (!eng->unreserved_cpu_only &&
                     (eng->reserved_dev_mask & TRIPI_LEASE_DEV_NPU) != 0u &&
                     eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0] &&
                     eng->cfg.npu_policy != TRIPI_POLICY_OFF &&
                     !eng->info.has_stream && !eng->info.has_loopres && !eng->info.has_lora &&
                     tripi_eng_arch_supports_tnpu_moe(eng->info.arch) &&
                     (eng->info.family == TRIPI_FAMILY_QWEN4 || eng->info.family == TRIPI_FAMILY_MOE));
    if (want_npu) {
        TriPiNpuBundleHeader nhdr;
        char verr[256] = {0};
        double t_nv0 = tripi_eng_now_sec();
        int mrc = tripi_eng_validate_npu_manifest(eng, eng->cfg.npu_cache_dir);
        int vrc = (mrc == 0)
                ? tripi_npu_validate_dir(eng->cfg.npu_cache_dir, &nhdr, verr, sizeof(verr)) : -1;
        eng->info.load_timers.npu_validate_ms += (tripi_eng_now_sec() - t_nv0) * 1e3;
        if (vrc == 0) {
            eng->plan.npu_available = true;
            snprintf(eng->plan.npu_dir, sizeof(eng->plan.npu_dir), "%s", eng->cfg.npu_cache_dir);
            eng->npu_needed_wbuf_bytes = (uint64_t)nhdr.nl * nhdr.pack_bytes;
            eng->npu_needed_dma_bytes  = 320ULL * 1024ULL * 1024ULL;
            eng->plan.npu_enabled = true;
            eng->plan.npu_lazy    = (eng->cfg.eager_npu == 0);
            eng->npu_lazy_pending = true;
            if (eng->cfg.eager_npu != 0) {
                (void)tripi_eng_try_lazy_npu_init(eng);
            }
        } else if (mrc != 0) {
            fprintf(stderr,
                    "tripi_engine: warning: --npu-cache '%s' failed manifest check; falling back to CPU\n",
                    eng->cfg.npu_cache_dir);
        } else {
            fprintf(stderr,
                    "tripi_engine: warning: --npu-cache '%s' failed MoE TNPU0001 validation (%s); falling back to CPU\n",
                    eng->cfg.npu_cache_dir, verr[0] ? verr : "invalid bundle");
            if (strstr(verr, "bundle not found")) {
                fprintf(stderr,
                        "tripi_engine: hint: build %s/tripi_moe.tnpu with 'tripi-build-tnpu --mode moe --cache %s' "
                        "(or download a matching weight-free tripi_moe.tnpu from the TriPi GitHub release)\n",
                        eng->cfg.npu_cache_dir, eng->cfg.npu_cache_dir);
            }
        }
    } else if (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0] &&
               eng->cfg.npu_policy != TRIPI_POLICY_OFF &&
               eng->info.family != TRIPI_FAMILY_GEMMA4 &&
               eng->info.family != TRIPI_FAMILY_FLUNG &&
               eng->info.family != TRIPI_FAMILY_NEMOTRON_H &&
               !(eng->info.family == TRIPI_FAMILY_MOE && eng->info.NE == 0 && is_dense27b_arch)) {
        fprintf(stderr,
                "tripi_engine: warning: --npu-cache '%s' ignored for arch='%s' (stream=%d); falling back to CPU\n",
                eng->cfg.npu_cache_dir, eng->info.arch, eng->info.has_stream ? 1 : 0);
    }

    /* DFlash2 / DSpark drafters run 100% on CPU NEON (zero Vulkan/GPU or NPU calls),
     * so attach whenever cfg.drafter_path is configured — including explicit CPU-only
     * and vision-accel (CPU LLM + GPU mmproj) modes — without requiring GPU_AUX. */
    if (eng->cfg.drafter_path && eng->cfg.drafter_path[0] &&
        (eng->info.family == TRIPI_FAMILY_MOE || eng->info.family == TRIPI_FAMILY_QWEN4 ||
         eng->info.family == TRIPI_FAMILY_GEMMA4)) {
        char derr[256];
        int dr_tmax = (eng->info.family == TRIPI_FAMILY_GEMMA4)
                    ? ((eng->cfg.tmax > 4096) ? eng->cfg.tmax : 4096)
                    : eng->cfg.tmax;
        double t_dr0 = tripi_eng_now_sec();
        void *prev_df = NULL;
        {
            TriPiCixOps cix;
            if (tripi_bind_cix_ops(NULL, &cix, NULL, 0) == 0 &&
                cix.dflash2_ctx_create && cix.dflash2_ctx_bind && cix.dflash2_ctx_destroy) {
                eng->cix_dflash2_ctx = cix.dflash2_ctx_create();
                if (eng->cix_dflash2_ctx) {
                    eng->cix_df_bind    = cix.dflash2_ctx_bind;
                    eng->cix_df_destroy = cix.dflash2_ctx_destroy;
                    if (tripi_ctx_handle_init) {
                        (void)tripi_ctx_handle_init(&eng->ctx_cix_df, TRIPI_CTX_CIX_DFLASH2,
                                                    eng->cix_dflash2_ctx, eng->cix_df_bind);
                    }
                    prev_df = eng->cix_df_bind(eng->cix_dflash2_ctx);
                }
            }
        }
        eng->drafter = tripi_drafter_open(eng->cfg.drafter_path, eng->gguf, eng->tok,
                                          eng->cfg.spv_dir, dr_tmax, 1, 1,
                                          eng->cfg.drafter_head_vocab, derr, sizeof(derr));
        if (eng->cix_dflash2_ctx && eng->cix_df_bind) {
            (void)eng->cix_df_bind(prev_df == eng->cix_dflash2_ctx ? NULL : prev_df);
        }
        eng->info.load_timers.drafter_open_ms += (tripi_eng_now_sec() - t_dr0) * 1e3;
        if (eng->drafter) {
            TriPiDrafterInfo di;
            tripi_drafter_info(eng->drafter, &di);
            eng->drafter_bytes_per_pass = (double)di.pack_bytes;
            if (eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe) {
                tripi_v4_moe_set_aux_layers(eng->v4_moe, di.capture_layers, di.n_aux);
            } else if (eng->info.family == TRIPI_FAMILY_QWEN4 && eng->v4_q4) {
                tripi_v4_q4_set_aux_layers(eng->v4_q4, di.capture_layers, di.n_aux);
            }
            eng->info.has_drafter = true;
        } else {
            if (eng->cix_dflash2_ctx) {
                if (tripi_ctx_handle_mark_destroying) (void)tripi_ctx_handle_mark_destroying(&eng->ctx_cix_df);
                if (tripi_ctx_handle_destroy) (void)tripi_ctx_handle_destroy(&eng->ctx_cix_df);
                if (eng->cix_df_destroy) eng->cix_df_destroy(eng->cix_dflash2_ctx);
                eng->cix_dflash2_ctx = NULL;
            }
            fprintf(stderr, "tripi_engine: warning: drafter load failed (%s)\n", derr);
        }
    }
    if (eng->cfg.solospec_dir && eng->cfg.solospec_dir[0] && eng->info.family == TRIPI_FAMILY_MOE) {
        char serr[256];
        int wo_k = (eng->moe_spec.gdn_nv > 0 && eng->moe_spec.gdn_dv > 0)
                 ? (eng->moe_spec.gdn_nv * eng->moe_spec.gdn_dv)
                 : (eng->info.NH * eng->info.HD);
        eng->solospec = tripi_solospec_open(eng->cfg.solospec_dir, eng->info.nl, eng->info.H, wo_k,
                                            eng->moe_spec.gdn_nk, eng->moe_spec.gdn_nv, eng->moe_spec.gdn_dv,
                                            serr, sizeof(serr));
        if (eng->solospec) {
            eng->info.has_solospec = true;
        } else {
            fprintf(stderr, "tripi_engine: warning: solospec load failed (%s)\n", serr);
        }
    }
    if (!eng->unreserved_cpu_only && (eng->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_AUX) != 0u &&
        strcmp(eng->info.arch, "zaya1") == 0) {
        const char *dhp = eng->cfg.draft_heads_path;
        bool zsf_want = (dhp && dhp[0]) || (eng->resolved_cfg.request.zaya_sf_override > 0);
        if (zsf_want && (!dhp || !dhp[0])) {
            char cand[1024];
            snprintf(cand, sizeof(cand), "%s", eng->cfg.gguf_path);
            char *sl = strrchr(cand, '/');
            if (sl) {
                snprintf(sl + 1, sizeof(cand) - (size_t)(sl + 1 - cand), "draft-heads.safetensors");
            } else {
                snprintf(cand, sizeof(cand), "draft-heads.safetensors");
            }
            struct stat st_dh;
            if (stat(cand, &st_dh) == 0 && S_ISREG(st_dh.st_mode)) {
                snprintf(eng->zaya_heads_path, sizeof(eng->zaya_heads_path), "%s", cand);
                dhp = eng->zaya_heads_path;
            }
        }
        if (zsf_want && dhp && dhp[0]) {
            char zerr[256] = {0};
            double t_zh0 = tripi_eng_now_sec();
            void *prev_zd = NULL;
            {
                TriPiCixOps cix;
                if (tripi_bind_cix_ops(NULL, &cix, NULL, 0) == 0 &&
                    cix.zaya_ctx_create && cix.zaya_ctx_bind && cix.zaya_ctx_destroy) {
                    eng->cix_zaya_ctx = cix.zaya_ctx_create();
                    if (eng->cix_zaya_ctx) {
                        eng->cix_zd_bind    = cix.zaya_ctx_bind;
                        eng->cix_zd_destroy = cix.zaya_ctx_destroy;
                        if (tripi_ctx_handle_init) {
                            (void)tripi_ctx_handle_init(&eng->ctx_cix_zd, TRIPI_CTX_CIX_ZAYA,
                                                        eng->cix_zaya_ctx, eng->cix_zd_bind);
                        }
                        prev_zd = eng->cix_zd_bind(eng->cix_zaya_ctx);
                    }
                }
            }
            eng->zaya_heads = tripi_zaya_heads_open(dhp, eng->tok, eng->info.vocab, eng->info.H,
                                                    1 /* Q4_g128 */, eng->cfg.drafter_head_vocab,
                                                    zerr, sizeof(zerr));
            if (eng->cix_zaya_ctx && eng->cix_zd_bind) {
                (void)eng->cix_zd_bind(prev_zd);
            }
            eng->info.load_timers.drafter_open_ms += (tripi_eng_now_sec() - t_zh0) * 1e3;
            if (eng->zaya_heads) {
                eng->info.has_zaya_heads = true;
            } else {
                fprintf(stderr, "tripi_engine: warning: ZAYA1.5 draft-heads load failed (%s)\n",
                        zerr[0] ? zerr : "unknown error");
            }
        }
    }

    /* W3a/W5b / S2: optional Mali-G720 M=1-only shared-expert offload for MoE & Qwen4.
     * Suppressed unconditionally on unreserved CPU-only models (including TRIPI_GPU_SHARED=1). */
    if (!eng->unreserved_cpu_only &&
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_SHARED) != 0u &&
        !eng->info.has_lora &&
        (eng->info.family == TRIPI_FAMILY_MOE || eng->info.family == TRIPI_FAMILY_QWEN4)) {
        const char *gsh_env = getenv("TRIPI_GPU_SHARED");
        bool want_gsh = (eng->cfg.gpu_shared_policy == TRIPI_POLICY_ON);
        if (!want_gsh && gsh_env && gsh_env[0]) {
            want_gsh = (atoi(gsh_env) > 0);
        }
        if (want_gsh) {
            (void)tripi_eng_init_gpu_shared(eng);
        }
    }

    /* Reflect actual GPU head init result in resolved plan (for non-Gemma families) */
    if (eng->info.family != TRIPI_FAMILY_GEMMA4) {
        eng->plan.gpu_head_enabled = eng->gpu_head.active;
        if (!eng->gpu_head.active) eng->plan.gpu_head_frac = 0.0f;
    }

    /* B6 CPU-equivalent active-byte decode baseline + prefill MoE NPU split recommendation */
    {
        TriPiOpWorkload dw;
        memset(&dw, 0, sizeof(dw));
        dw.phase        = TRIPI_PHASE_DECODE;
        dw.kernel_class = (eng->info.NE > 0) ? TRIPI_KERNEL_ROUTED_MOE : TRIPI_KERNEL_DENSE_FFN;
        dw.batch_m      = 1;
        dw.cpu_threads  = eng->plan.cpu.n_threads;
        dw.cpu_bytes    = eng->est_active_bytes_per_tok;
        dw.cpu_bw_scale = 0.80;
        dw.serial_ms    = (double)(eng->info.has_loopres ? eng->info.loopres_effective_nl : eng->info.nl) * 0.08;
        TriPiPlacementEst de = tripi_planner_estimate_op(&eng->plan.bw, &dw);
        eng->plan.est_decode_step_ms = de.total_ms;

        if (eng->info.NE > 16 && eng->info.TOPK > 0 && eng->info.H > 0) {
            const TriPiGgufTensor *g0 = NULL, *u0 = NULL, *d0 = NULL;
            for (int ml = 0; ml < eng->info.nl && !d0; ml++) {
                const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_gate_exps.weight", ml);
                const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_up_exps.weight", ml);
                const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_down_exps.weight", ml);
                if (tg && tu && td) { g0 = tg; u0 = tu; d0 = td; }
            }
            if (g0 && u0 && d0) {
                double e_bytes = (double)(g0->nbytes + u0->nbytes + d0->nbytes) / (double)eng->info.NE;
                double ff_exp = (double)g0->dims[1];
                double e_w = 3.0 * (double)eng->info.H * ff_exp;
                double npu_e_bytes = e_w * (4.125 / 8.0);
                eng->moe_exp_bytes_per_e   = e_bytes;
                eng->moe_exp_weights_per_e = e_w;
                if (eng->plan.bw.calibrated_cix_p1) {
                    eng->plan.rec_moe_split_e = tripi_planner_recommend_moe_split_e(
                        &eng->plan.bw, eng->info.NE, eng->info.TOPK, e_bytes, npu_e_bytes, e_w, 48, 0.82);
                }
            }
        }
    }

    tripi_mem_ledger_refresh(&eng->plan.mem);

    /* Post-load W2 AUTO: canonical capability-keyed v2 cache lookup (+ bounded runtime probe when
     * TRIPI_PLACEMENT_AUTOTUNE=1 and cache misses). STATIC and OFF modes never touch the cache. */
    if (w2_mode == TRIPI_PLACE_MODE_AUTO) {
        int model_nl_est = eng->info.nl > 0 ? eng->info.nl : (int)tripi_gguf_arch_i64(eng->gguf, "block_count", 0);
        const TriPiGgufTensor *g0_w2 = tripi_gguf_find_tensor(eng->gguf, "blk.0.ffn_gate.weight");
        TriPiWeightFmt w2_fmt = tripi_placement_classify_ggml_type(g0_w2 ? g0_w2->ggml_type : 0, false);
        int cap_threads = eng->v4_rt
                        ? tripi_runtime_get_spawned_threads(eng->v4_rt)
                        : eng->plan.cpu.n_threads;
        bool has_npu_ready = (eng->npu_runner != NULL && !tripi_npu_moe_is_quarantined(eng->npu_runner));
        bool has_gpu_ready = eng->gpu_head.active;
        char drv_cap[64];
        snprintf(drv_cap, sizeof(drv_cap), "aipu%d-gpu%.2f-t%d",
                 has_npu_ready ? 1 : 0,
                 has_gpu_ready ? eng->plan.gpu_head_frac : 0.0f,
                 cap_threads);
        TriPiPlacementFingerprint w2_fp;
        tripi_placement_build_fingerprint(
            eng->model_fp[0] ? eng->model_fp : eng->cfg.gguf_path,
            (eng->cfg.npu_cache_dir && eng->cfg.npu_cache_dir[0]) ? eng->cfg.npu_cache_dir : "none",
            TRIPI_VERSION, drv_cap, &w2_fp);
        TriPiPlacementDecision w2_dec;
        memset(&w2_dec, 0, sizeof(w2_dec));
        float init_gfrac = has_gpu_ready ? eng->plan.gpu_head_frac : 0.0f;
        (void)tripi_placement_select(
            eng->info.arch, w2_fmt, model_nl_est, has_npu_ready, has_gpu_ready, &eng->plan.bw,
            (double)eng->est_active_bytes_per_tok, (double)eng->est_active_bytes_per_tok, 0.45,
            init_gfrac,
            &w2_fp, NULL, w2_autotune_req ? 1 : 0, eng->plan.est_decode_step_ms, 2500.0,
            w2_autotune_req ? eng_placement_probe_step : NULL, eng, &w2_dec);
        if (w2_dec.prefill_probed || (w2_dec.from_cache && (w2_dec.probed_phase_mask & TRIPI_PLACE_PHASE_PREFILL_BIT))) {
            eng->w2_pf_threads = w2_dec.prefill.n_threads;
            if (eng->cfg.npu_policy == TRIPI_POLICY_AUTO) {
                eng->w2_pf_allow_npu = w2_dec.prefill.use_npu ? 1 : 0;
            }
            if (eng->cfg.gpu_head_policy == TRIPI_POLICY_AUTO && !eng->w2_gpu_user_explicit) {
                eng->w2_pf_allow_gpu = (w2_dec.prefill.gpu_head_frac > 0.01f) ? 1 : 0;
            }
        }
        if (w2_dec.decode_probed || (w2_dec.from_cache && (w2_dec.probed_phase_mask & TRIPI_PLACE_PHASE_DECODE_BIT))) {
            eng->w2_dec_threads = w2_dec.decode_m1.n_threads;
            if (eng->cfg.gpu_head_policy == TRIPI_POLICY_AUTO && !eng->w2_gpu_user_explicit) {
                eng->w2_dec_allow_gpu = (w2_dec.decode_m1.gpu_head_frac > 0.01f) ? 1 : 0;
            }
        }
        if (eng->cfg.log_plan && (w2_autotune_req || w2_dec.from_cache)) {
            fprintf(stderr, "[tripi_w2] runtime src=%s probed=%d(pf=%d,dec=%d) pf(npu=%d,gpu=%.2f,t=%d) dec(npu=%d,gpu=%.2f,t=%d)\n",
                    w2_dec.source[0] ? w2_dec.source : "static", w2_dec.probed ? 1 : 0,
                    w2_dec.prefill_probed ? 1 : 0, w2_dec.decode_probed ? 1 : 0,
                    w2_dec.prefill.use_npu ? 1 : 0, w2_dec.prefill.gpu_head_frac, w2_dec.prefill.n_threads,
                    w2_dec.decode_m1.use_npu ? 1 : 0, w2_dec.decode_m1.gpu_head_frac, w2_dec.decode_m1.n_threads);
        }
    }

    /* S2: If an opportunistic (AUTO) engine reserved an accelerator slot before load
     * but ended up with zero hardware attached and no lazy NPU pending, downgrade its
     * lease back to CPU-only so another accelerated engine can use the hardware. */
    if (eng->dev_lease.active &&
        (eng->dev_lease.domains & TRIPI_LEASE_DEV_ACCEL_MASK) != 0u &&
        (eng->mandatory_dev_mask & TRIPI_LEASE_DEV_ACCEL_MASK) == 0u) {
        bool holds_hw = eng->info.has_npu || eng->info.has_gpu_head || eng->info.has_gpu_shared ||
                        eng->npu_lazy_pending || eng->dense27b_lazy_pending ||
                        (eng->gemma4_runner != NULL) ||
                        (eng->cix_zaya_ctx != NULL);
        if (!holds_hw && tripi_dev_lease_downgrade_to_cpu) {
            if (tripi_dev_lease_downgrade_to_cpu(&eng->dev_lease) == TRIPI_DEV_LEASE_OK) {
                eng_force_cpu_only(eng);
            }
        }
    }

    eng_sync_resolved_phase_threads_init(eng);
    tripi_eng_sync_dense27b_phase_threads(eng);

    if (eng->cfg.log_plan) {
        if (eng->v4_rt) {
            int sp = tripi_runtime_get_spawned_threads(eng->v4_rt);
            if (sp > 0) {
                if (req_pf > sp) {
                    fprintf(stderr, "[tripi_cfg] note: clamped prefill_threads %d -> %d (spawned workers)\n",
                            req_pf, sp);
                }
                if (req_dec > sp) {
                    fprintf(stderr, "[tripi_cfg] note: clamped decode_threads %d -> %d (spawned workers)\n",
                            req_dec, sp);
                }
            }
        }
        tripi_planner_log_summary(eng->info.arch, &eng->plan);
        tripi_config_log_summary(eng->info.arch, &eng->resolved_cfg);
    }

    eng->info.load_s = tripi_eng_now_sec() - t0;
    return eng;
}

TriPiEngine *tripi_engine_create_synthetic(const TriPiArchDescriptor *desc,
                                           void *backend_ctx,
                                           const TriPiEngineInfo *info,
                                           const TriPiEngineConfig *cfg) {
    if (!desc) return NULL;
    TriPiEngine *eng = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    if (!eng) return NULL;
    eng->dma_lat_fd = -1;
    eng->lora_scale_mult = 1.0f;
    atomic_init(&eng->phase_thr_packed,
                tripi_eng_pack_phase_thr(0, 0, TRIPI_CFG_SRC_DEFAULT, TRIPI_CFG_SRC_DEFAULT));
    atomic_init(&eng->resolved_cfg_pub, (const TriPiResolvedConfig *)NULL);
    pthread_mutex_init(&eng->phase_thr_mu, NULL);
    eng->phase_thr_mu_init = true;
    tripi_spec_econ_prior_reset(&eng->spec_prior);
    pthread_mutex_init(&eng->spec_prior_mu, NULL);
    if (cfg) eng->cfg = *cfg;
    else tripi_engine_config_default(&eng->cfg);
    if (info) {
        eng->info = *info;
    } else {
        eng->info.family = (TriPiModelFamily)desc->family;
        snprintf(eng->info.arch, sizeof(eng->info.arch), "%s", desc->name ? desc->name : "synthetic");
        eng->info.H     = 16;
        eng->info.vocab = 64;
        eng->info.tmax  = (eng->cfg.tmax > 0) ? eng->cfg.tmax : 256;
    }
    if (!eng->info.arch[0] && desc->name) {
        snprintf(eng->info.arch, sizeof(eng->info.arch), "%s", desc->name);
    }
    TriPiArchProbe probe;
    memset(&probe, 0, sizeof(probe));
    probe.arch        = eng->info.arch;
    probe.has_stream  = eng->info.has_stream;
    probe.has_loopres = eng->info.has_loopres;
    probe.num_loops   = eng->info.num_loops;

    int arch_default_kv = tripi_registry_resolve_kv_type(desc, &probe);
    TriPiConfigModelInput minp = {
        .n_threads     = eng->cfg.n_threads,
        .tmax          = eng->cfg.tmax,
        .kv_type       = eng->cfg.kv_type,
        .kv_window     = eng->cfg.kv_window,
        .kv_sinks      = eng->cfg.kv_sinks,
        .gpu_head_frac = eng->cfg.gpu_head_frac,
        .spv_dir       = eng->cfg.spv_dir,
    };
    tripi_config_resolve_all(NULL, &minp, arch_default_kv, NULL, &eng->resolved_cfg);
    eng->req_n_threads = eng->cfg.n_threads;
    eng_sync_resolved_phase_threads_init(eng);
    if (eng->cfg.kv_type < 0) eng->cfg.kv_type = eng->resolved_cfg.model.kv_type;
    eng->info.kv_type          = eng->cfg.kv_type;
    eng->plan.resolved_kv_type = eng->cfg.kv_type;
    eng->info.can_batch        = tripi_registry_can_batch(desc, &probe);

    eng->arch_desc    = desc;
    eng->ops          = &desc->ops;
    eng->ops_ctx      = backend_ctx;
    eng->is_synthetic = true;

    if (tripi_dev_lease_acquire) {
        char lerr[128] = {0};
        if (tripi_dev_lease_acquire(TRIPI_LEASE_DEV_CPU, eng->info.arch, &eng->dev_lease,
                                    lerr, sizeof(lerr)) != TRIPI_DEV_LEASE_OK) {
            pthread_mutex_destroy(&eng->spec_prior_mu);
            if (eng->phase_thr_mu_init) pthread_mutex_destroy(&eng->phase_thr_mu);
            free(eng);
            return NULL;
        }
    }
    eng->reserved_dev_mask   = TRIPI_LEASE_DEV_CPU;
    eng->unreserved_cpu_only = true;

    if (eng->info.H > 0) {
        eng->h_buf = (float *)calloc((size_t)eng->info.H, sizeof(float));
        if (!eng->h_buf) {
            if (eng->dev_lease.active && tripi_dev_lease_release) {
                (void)tripi_dev_lease_release(&eng->dev_lease);
            }
            pthread_mutex_destroy(&eng->spec_prior_mu);
            if (eng->phase_thr_mu_init) pthread_mutex_destroy(&eng->phase_thr_mu);
            free(eng);
            return NULL;
        }
    }
    if (eng->info.vocab > 0) {
        eng->logits_buf = (float *)calloc((size_t)eng->info.vocab, sizeof(float));
        if (!eng->logits_buf) {
            free(eng->h_buf);
            if (eng->dev_lease.active && tripi_dev_lease_release) {
                (void)tripi_dev_lease_release(&eng->dev_lease);
            }
            pthread_mutex_destroy(&eng->spec_prior_mu);
            if (eng->phase_thr_mu_init) pthread_mutex_destroy(&eng->phase_thr_mu);
            free(eng);
            return NULL;
        }
    }
    return eng;
}

void tripi_engine_destroy(TriPiEngine *eng) {
    if (!eng) return;

    /* S2: Wait for all in-flight accelerator jobs to drain before tearing down hardware
     * (wait_idle automatically quarantines held accelerator domains on timeout hang). */
    bool lease_idle = true;
    if (eng->dev_lease.active && tripi_dev_lease_wait_idle) {
        if (tripi_dev_lease_wait_idle(&eng->dev_lease, 5000u) != TRIPI_DEV_LEASE_OK) {
            lease_idle = false;
        }
    }

    /* Prevent any new CIX drafter TLS context binds while destroying. */
    if (tripi_ctx_handle_mark_destroying) {
        (void)tripi_ctx_handle_mark_destroying(&eng->ctx_cix_df);
        (void)tripi_ctx_handle_mark_destroying(&eng->ctx_cix_zd);
    }

    bool was_synthetic = eng->is_synthetic;
    if (eng->ops) {
        tripi_ops_destroy(eng->ops, eng->ops_ctx);
        eng->ops = NULL;
        eng->ops_ctx = NULL;
    }
    if (was_synthetic) {
        if (eng->dev_lease.active && lease_idle && tripi_dev_lease_release) {
            (void)tripi_dev_lease_release(&eng->dev_lease);
        }
        free(eng->h_buf);
        free(eng->x_raw_buf);
        free(eng->h_nextn_buf);
        free(eng->logits_buf);
        free(eng->gen_out_buf);
        free(eng->gen_itl_buf);
        free(eng->gen_pass_ms_buf);
        free(eng->gen_pass_toks_buf);
        free(eng->spec_h0);
        free(eng->spec_h1);
        free(eng->spec_h2);
        free(eng->spec_h3);
        free(eng->spec_hall);
        tripi_eng_keep_free_all(&eng->keep);
        eng_free_resolved_cfg_nodes(eng);
        pthread_mutex_destroy(&eng->spec_prior_mu);
        if (eng->phase_thr_mu_init) pthread_mutex_destroy(&eng->phase_thr_mu);
        free(eng);
        return;
    }

    /* Propagate any hardware fault quarantine before closing runners so quarantine persists. */
    if (eng->npu_runner && tripi_npu_moe_is_quarantined(eng->npu_runner) && tripi_dev_lease_quarantine) {
        tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                                   "NPU MoE runner quarantined prior to destroy");
    }
    if (eng->dense27b_runner && tripi_dense27b_is_quarantined(eng->dense27b_runner) && tripi_dev_lease_quarantine) {
        tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                                   "Dense-27B NPU runner quarantined prior to destroy");
    }
    if (eng->gpu_head_faulted && tripi_dev_lease_quarantine) {
        tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_GPU_HEAD, TRIPI_DEV_FAULT_GPU_HEAD_TIMEOUT,
                                   "GPU head faulted prior to destroy");
    }

    if (!lease_idle) {
        fprintf(stderr,
                "tripi_engine: warning: in-flight accelerator job failed to drain before teardown deadline (arch=%s); "
                "skipping unsafe hardware close on quarantined devices\n",
                eng->info.arch);
    }

    if (eng->npu_runner && eng->npu_owned) {
        if (lease_idle) tripi_npu_moe_close(eng->npu_runner);
        eng->npu_runner = NULL;
    }
    if (eng->dense27b_runner) {
        if (lease_idle) tripi_dense27b_close(eng->dense27b_runner);
        eng->dense27b_runner = NULL;
    }
    free(eng->gpu_head_rot_buf);
    eng->gpu_head_rot_buf = NULL;
    if (eng->dma_lat_fd >= 0) { close(eng->dma_lat_fd); eng->dma_lat_fd = -1; }
    free(eng->npu_top_ids);
    free(eng->npu_top_wts);

    /* S2: Do NOT persistently bind eng on the destroying thread; preserve whatever OTHER
     * live engine may currently be bound on this thread across every teardown step.
     * Skip Vulkan shared-bank teardown when an in-flight job hung (!lease_idle). */
    if (lease_idle) {
        tripi_eng_free_gpu_shared(eng);
    } else {
        memset(&eng->gpu_shared, 0, sizeof(eng->gpu_shared));
        eng->info.has_gpu_shared = false;
    }

    /* Detach SoloSpec ONLY when this engine actually owns one, BEFORE destroying eng->v4_moe. */
    if (eng->solospec) {
        if (eng->v4_moe) {
            (void)tripi_v4_moe_set_solospec_lora(eng->v4_moe, 0, 0, 0, 0.0f, 0, NULL, NULL);
        }
        tripi_solospec_close(eng->solospec);
        eng->solospec = NULL;
    }

    if (eng->v4_dense) {
        tripi_v4_dense_destroy(eng->v4_dense);
        eng->v4_dense = NULL;
    }
    if (eng->v4_moe) {
        tripi_v4_moe_destroy(eng->v4_moe);
        eng->v4_moe = NULL;
    }
    if (eng->v4_q4) {
        tripi_v4_q4_destroy(eng->v4_q4);
        eng->v4_q4 = NULL;
    }
    if (eng->v4_eagle3) {
        tripi_v4_eagle3_destroy(eng->v4_eagle3);
        eng->v4_eagle3 = NULL;
    }
    if (eng->v4_gptoss) {
        tripi_v4_gptoss_destroy(eng->v4_gptoss);
        eng->v4_gptoss = NULL;
    }
    if (eng->flung) {
        tripi_flung_destroy(eng->flung);
        eng->flung = NULL;
    }
    if (eng->pixel_state) {
        tripi_pixel_state_destroy(eng->pixel_state);
        eng->pixel_state = NULL;
    }
    if (eng->pixel_model) {
        tripi_pixel_destroy(eng->pixel_model);
        eng->pixel_model = NULL;
    }
    if (eng->nh_model) {
        tripi_nh_close(eng->nh_model);
        eng->nh_model = NULL;
    }
    if (eng->v4_rt) {
        tripi_runtime_destroy(eng->v4_rt);
        eng->v4_rt = NULL;
    }

    if (eng->stream_store) tripi_stream_destroy(eng->stream_store);
    if (eng->ple_store)    tripi_stream_destroy(eng->ple_store);
    for (int i = 0; i < eng->n_stream_fds; i++) {
        if (eng->stream_fds[i] >= 0) close(eng->stream_fds[i]);
    }
    free(eng->stream_fds);

    if (eng->drafter || eng->cix_dflash2_ctx) {
        void *prev_df = (eng->cix_dflash2_ctx && eng->cix_df_bind)
                      ? eng->cix_df_bind(eng->cix_dflash2_ctx) : NULL;
        tripi_drafter_close(eng->drafter);
        eng->drafter = NULL;
        if (eng->cix_dflash2_ctx && eng->cix_df_bind) {
            (void)eng->cix_df_bind(prev_df);
        }
        if (eng->cix_dflash2_ctx) {
            if (tripi_ctx_handle_destroy) (void)tripi_ctx_handle_destroy(&eng->ctx_cix_df);
            if (eng->cix_df_destroy) eng->cix_df_destroy(eng->cix_dflash2_ctx);
            eng->cix_dflash2_ctx = NULL;
        }
    }
    if (eng->zaya_heads || eng->cix_zaya_ctx) {
        void *prev_zd = (eng->cix_zaya_ctx && eng->cix_zd_bind)
                      ? eng->cix_zd_bind(eng->cix_zaya_ctx) : NULL;
        tripi_zaya_heads_close(eng->zaya_heads);
        eng->zaya_heads = NULL;
        if (eng->cix_zaya_ctx && eng->cix_zd_bind) {
            (void)eng->cix_zd_bind(prev_zd == eng->cix_zaya_ctx ? NULL : prev_zd);
        }
        if (eng->cix_zaya_ctx) {
            if (tripi_ctx_handle_destroy) (void)tripi_ctx_handle_destroy(&eng->ctx_cix_zd);
            if (eng->cix_zd_destroy) eng->cix_zd_destroy(eng->cix_zaya_ctx);
            eng->cix_zaya_ctx = NULL;
        }
    }
    tripi_lora_close(eng->lora);
    eng->lora = NULL;

    /* Close Gemma-4 runner AFTER drafter because tripi_gemma4_close shuts down libtripi_cix.
     * Skip unsafe hardware close if an in-flight accelerator job failed to drain (!lease_idle). */
    if (eng->gemma4_runner) {
        if (lease_idle) tripi_gemma4_close(eng->gemma4_runner);
        eng->gemma4_runner = NULL;
    }

    if (eng->gpu_head.active) {
        if (lease_idle) {
            if (eng->gpu_head.shutdown) {
                bool do_vk_sd = true;
                if (tripi_dev_lease_request_vk_shutdown) {
                    (void)tripi_dev_lease_request_vk_shutdown(&do_vk_sd);
                }
                if (do_vk_sd) {
                    eng->gpu_head.shutdown();
                    if (tripi_dev_lease_finish_vk_shutdown) tripi_dev_lease_finish_vk_shutdown();
                }
            }
            if (eng->gpu_head.dl) dlclose(eng->gpu_head.dl);
        }
        memset(&eng->gpu_head, 0, sizeof(eng->gpu_head));
    }

    /* Release device lease ONLY AFTER all hardware & shared-bank teardown has completed. */
    if (eng->dev_lease.active && lease_idle && tripi_dev_lease_release) {
        (void)tripi_dev_lease_release(&eng->dev_lease);
    }

    free(eng->h_buf);
    free(eng->x_raw_buf);
    free(eng->h_nextn_buf);
    free(eng->logits_buf);
    free(eng->gen_out_buf);
    free(eng->gen_itl_buf);
    free(eng->gen_pass_ms_buf);
    free(eng->gen_pass_toks_buf);
    free(eng->spec_h0);
    free(eng->spec_h1);
    free(eng->spec_h2);
    free(eng->spec_h3);
    free(eng->spec_hall);
    tripi_pack_cache_close(eng->cpu_pack_cache);
    tripi_eng_keep_free_all(&eng->keep);
    tripi_pld_destroy(eng->pld);
    tripi_tok_free(eng->tok);
    tripi_gguf_close(eng->mtp_gguf);
    tripi_gguf_close(eng->eagle3_gguf);
    tripi_gguf_close(eng->gguf);
    eng_free_resolved_cfg_nodes(eng);
    pthread_mutex_destroy(&eng->spec_prior_mu);
    if (eng->phase_thr_mu_init) pthread_mutex_destroy(&eng->phase_thr_mu);
    if (tripi_head_select_engine_cleanup) {
        tripi_head_select_engine_cleanup(eng);
    }
    free(eng);
}

bool tripi_engine_has_kv_min_pos(const TriPiEngine *eng) {
    if (!eng) return false;
    if (eng->gemma4_runner) return tripi_gemma4_has_kv_min_pos(eng->gemma4_runner);
    return tripi_engine_info_is_muse_mkkv(&eng->info) && eng->v4_moe != NULL;
}

static bool eng_moe_mkkv_cpu_required(const TriPiEngine *eng) {
    if (!eng || eng->info.family != TRIPI_FAMILY_MOE || !eng->v4_moe) return false;
#if defined(__GNUC__)
    if (!tripi_v4_moe_kv_min_pos) return false;
#endif
    return tripi_v4_moe_kv_min_pos(eng->v4_moe) > 0;
}

static bool eng_moe_try_dense27b(TriPiEngine *eng) {
    if (!eng || eng_moe_mkkv_cpu_required(eng)) return false;
    return (eng->dense27b_runner || tripi_eng_try_lazy_dense27b_init(eng)) &&
           !tripi_dense27b_is_quarantined(eng->dense27b_runner);
}

bool tripi_engine_has_mkkv_attn_sculpt(const TriPiEngine *eng) {
    return (eng && eng->gemma4_runner) ? tripi_gemma4_has_attn_sculpt(eng->gemma4_runner) : false;
}

int32_t tripi_engine_gemma4_tmax_rope(const TriPiEngine *eng) {
    if (!eng || !eng->gemma4_runner) return 0;
    TriPiGemma4Info gi;
    tripi_gemma4_info(eng->gemma4_runner, &gi);
    return gi.tmax_rope;
}

void tripi_engine_info(const TriPiEngine *eng, TriPiEngineInfo *out) {
    if (!eng || !out) return;
    *out = eng->info;
}

int tripi_engine_bind_context(const TriPiEngine *eng) {
    if (!eng) return -EINVAL;
    TriPiEngine *m = (TriPiEngine *)eng;
    int rc = 0;
    if (m->cix_dflash2_ctx && m->cix_df_bind) {
        if (tripi_ctx_bind_persistent && m->ctx_cix_df.ctx_id != 0ULL) {
            int b = tripi_ctx_bind_persistent(&m->ctx_cix_df);
            if (b != 0) rc = b;
        } else {
            (void)m->cix_df_bind(m->cix_dflash2_ctx);
        }
    }
    if (m->cix_zaya_ctx && m->cix_zd_bind) {
        if (tripi_ctx_bind_persistent && m->ctx_cix_zd.ctx_id != 0ULL) {
            int b = tripi_ctx_bind_persistent(&m->ctx_cix_zd);
            if (b != 0) rc = b;
        } else {
            (void)m->cix_zd_bind(m->cix_zaya_ctx);
        }
    }
    return rc;
}

void tripi_engine_unbind_context(const TriPiEngine *eng) {
    if (!eng) return;
    TriPiEngine *m = (TriPiEngine *)eng;
    if (tripi_ctx_unbind_persistent) {
        if (m->ctx_cix_df.ctx_id != 0ULL)    (void)tripi_ctx_unbind_persistent(&m->ctx_cix_df);
        if (m->ctx_cix_zd.ctx_id != 0ULL)    (void)tripi_ctx_unbind_persistent(&m->ctx_cix_zd);
    }
}

void tripi_engine_free_family_slots(TriPiEngine *eng) {
    if (!eng) return;
    if (eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe) {
        tripi_v4_moe_slot_free_all(eng->v4_moe);
    } else if (eng->info.family == TRIPI_FAMILY_QWEN4 && eng->v4_q4) {
        tripi_v4_q4_slot_free_all(eng->v4_q4);
    }
}
bool tripi_engine_stream_stats(const TriPiEngine *eng, TriPiStreamStats *out) {
    if (!eng || !out || !eng->stream_store) return false;
    tripi_stream_get_stats(eng->stream_store, out);
    return true;
}
const TriPiTokenizer *tripi_engine_tokenizer(const TriPiEngine *eng) { return eng ? eng->tok : NULL; }
const TriPiGguf      *tripi_engine_gguf(const TriPiEngine *eng) { return eng ? eng->gguf : NULL; }
TriPiPld             *tripi_engine_pld(TriPiEngine *eng) { return eng ? eng->pld : NULL; }
struct TriPiGemma4Runner *tripi_engine_gemma4_runner(TriPiEngine *eng) { return eng ? eng->gemma4_runner : NULL; }
struct TriPiPixelModel   *tripi_engine_pixel_model(TriPiEngine *eng) { return eng ? eng->pixel_model : NULL; }
struct TriPiRuntime      *tripi_engine_v4_runtime(TriPiEngine *eng) { return eng ? eng->v4_rt : NULL; }
struct TriPiV4Dense      *tripi_engine_v4_dense(TriPiEngine *eng) { return eng ? eng->v4_dense : NULL; }
struct TriPiV4Moe        *tripi_engine_v4_moe(TriPiEngine *eng) { return eng ? eng->v4_moe : NULL; }
struct TriPiV4Q4         *tripi_engine_v4_q4(TriPiEngine *eng) { return eng ? eng->v4_q4 : NULL; }
struct TriPiV4GptOss     *tripi_engine_v4_gptoss(TriPiEngine *eng) { return eng ? eng->v4_gptoss : NULL; }
struct TriPiV4Eagle3     *tripi_engine_v4_eagle3(TriPiEngine *eng) { return eng ? eng->v4_eagle3 : NULL; }

const TriPiResolvedConfig *tripi_engine_resolved_config(const TriPiEngine *eng) {
    if (!eng) return NULL;
    const TriPiResolvedConfig *rc = atomic_load_explicit(&eng->resolved_cfg_pub, memory_order_acquire);
    if (!rc) rc = &eng->resolved_cfg;
    return rc->initialized ? rc : NULL;
}
const TriPiArchDescriptor *tripi_engine_descriptor(const TriPiEngine *eng) {
    return eng ? eng->arch_desc : NULL;
}

int tripi_engine_attach_npu(TriPiEngine *eng, void *npu_runner) {
    return tripi_eng_attach_npu_internal(eng, (TriPiNpuMoe *)npu_runner, false);
}

int tripi_engine_last_error(const TriPiEngine *eng) {
    return eng ? eng->last_error : -1;
}

int tripi_engine_set_phase_threads(TriPiEngine *eng, int prefill_threads, int decode_threads) {
    if (!eng) return -1;
    if (prefill_threads < 0 || prefill_threads > TRIPI_PHASE_THREADS_MAX ||
        decode_threads < 0 || decode_threads > TRIPI_PHASE_THREADS_MAX) {
        return -1;
    }
    if (eng->req_n_threads > 0) {
        if (prefill_threads > eng->req_n_threads || decode_threads > eng->req_n_threads) {
            return -1;
        }
    }
    TriPiCfgSource src_pf  = (prefill_threads > 0) ? TRIPI_CFG_SRC_EXPLICIT : TRIPI_CFG_SRC_DEFAULT;
    TriPiCfgSource src_dec = (decode_threads  > 0) ? TRIPI_CFG_SRC_EXPLICIT : TRIPI_CFG_SRC_DEFAULT;
    uint64_t next_packed = tripi_eng_pack_phase_thr(prefill_threads, decode_threads, src_pf, src_dec);

    pthread_mutex_t *mu = eng->phase_thr_mu_init ? &eng->phase_thr_mu : &g_phase_thr_fallback_mu;
    pthread_mutex_lock(mu);

    const TriPiResolvedConfig *pub_target = NULL;
    if (eng->resolved_cfg.initialized) {
        int eff_pf = 1, eff_dec = 1;
        eng_resolve_phase_threads_from_packed(eng, next_packed, &eff_pf, &eff_dec);
        if (eng_resolved_cfg_matches_phase(&eng->resolved_cfg, eff_pf, eff_dec, src_pf, src_dec)) {
            pub_target = &eng->resolved_cfg;
        } else {
            for (TriPiResolvedCfgNode *n = eng->resolved_cfg_nodes; n; n = n->next) {
                if (eng_resolved_cfg_matches_phase(&n->cfg, eff_pf, eff_dec, src_pf, src_dec)) {
                    pub_target = &n->cfg;
                    break;
                }
            }
            if (!pub_target) {
                TriPiResolvedCfgNode *node = (TriPiResolvedCfgNode *)calloc(1u, sizeof(*node));
                if (!node) {
                    pthread_mutex_unlock(mu);
                    return -1;
                }
                node->cfg = eng->resolved_cfg;
                node->cfg.model.prefill_threads     = eff_pf;
                node->cfg.model.decode_threads      = eff_dec;
                node->cfg.model.src_prefill_threads = src_pf;
                node->cfg.model.src_decode_threads  = src_dec;
                node->next = eng->resolved_cfg_nodes;
                eng->resolved_cfg_nodes = node;
                pub_target = &node->cfg;
            }
        }
    }

    /* Publish atomically; active worker count is applied safely at phase boundaries (never mid-dispatch). */
    atomic_store_explicit(&eng->phase_thr_packed, next_packed, memory_order_release);
    if (pub_target) {
        atomic_store_explicit(&eng->resolved_cfg_pub, pub_target, memory_order_release);
    }
    pthread_mutex_unlock(mu);
    return 0;
}

void tripi_engine_get_phase_threads(const TriPiEngine *eng,
                                    int *out_prefill_threads,
                                    int *out_decode_threads) {
    if (!eng) {
        if (out_prefill_threads) *out_prefill_threads = 0;
        if (out_decode_threads)  *out_decode_threads  = 0;
        return;
    }
    uint64_t packed = atomic_load_explicit(&eng->phase_thr_packed, memory_order_acquire);
    eng_resolve_phase_threads_from_packed(eng, packed, out_prefill_threads, out_decode_threads);
}

int tripi_engine_set_lora_scale_mult(TriPiEngine *eng, float scale_mult) {
    if (!eng) return -1;
    if (!isfinite(scale_mult) || scale_mult < 0.0f || scale_mult > 16.0f) return -1;
    if (!eng->info.has_lora) {
        if (scale_mult == 1.0f) {
            eng->lora_scale_mult = 1.0f;
            return 0;
        }
        return -1;
    }
    int rc = -1;
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE:
            rc = tripi_v4_dense_set_lora_scale(eng->v4_dense, scale_mult);
            break;
        case TRIPI_FAMILY_MOE:
            rc = tripi_v4_moe_set_lora_scale(eng->v4_moe, scale_mult);
            break;
        case TRIPI_FAMILY_QWEN4:
            rc = tripi_v4_q4_set_lora_scale(eng->v4_q4, scale_mult);
            break;
        case TRIPI_FAMILY_GPTOSS:
            rc = tripi_v4_gptoss_set_lora_scale(eng->v4_gptoss, scale_mult);
            break;
        case TRIPI_FAMILY_FLUNG:
            rc = tripi_flung_set_lora_scale(eng->flung, scale_mult);
            break;
        default:
            rc = -1;
            break;
    }
    if (rc == 0) eng->lora_scale_mult = scale_mult;
    return rc;
}

float tripi_engine_get_lora_scale_mult(const TriPiEngine *eng) {
    return eng ? eng->lora_scale_mult : 1.0f;
}

int tripi_engine_set_mrope(TriPiEngine *eng, const int32_t *pos_3xn, int n_pos,
                           int rope_delta, const int32_t sec[3]) {
    if (!eng) return -1;
    if (eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe && tripi_v4_moe_set_mrope) {
        return tripi_v4_moe_set_mrope(eng->v4_moe, pos_3xn, n_pos, rope_delta, sec);
    }
    if (!pos_3xn && n_pos == 0 && !sec && rope_delta == 0) return 0;
    return -1;
}

void tripi_engine_clear_mrope(TriPiEngine *eng) {
    if (!eng) return;
    if (eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe && tripi_v4_moe_clear_mrope) {
        tripi_v4_moe_clear_mrope(eng->v4_moe);
    }
}

static inline int32_t eng_g4_live_pos(const TriPiEngine *eng) {
    if (!eng || !eng->gemma4_runner) return -1;
    return tripi_gemma4_phys_offset(eng->gemma4_runner) + tripi_gemma4_phys_pos(eng->gemma4_runner);
}

static inline void eng_g4_inval_cache(TriPiEngine *eng, TriPiG4CacheInvalReason reason) {
    if (!eng) return;
    eng->gemma4_logits_ready = false;
    if (tripi_g4_logits_cache_invalidate_eng) {
        tripi_g4_logits_cache_invalidate_eng(eng, reason);
    }
}

static inline void eng_g4_stamp_cache(TriPiEngine *eng, int32_t slot_id, int32_t pos) {
    if (!eng) return;
    eng->gemma4_logits_ready = true;
    if (tripi_g4_logits_cache_stamp_eng) {
        (void)tripi_g4_logits_cache_stamp_eng(eng, slot_id, pos, eng->h_buf);
    }
}

static inline void eng_clear_logits_on_err(const TriPiEngine *eng, float *out_logits) {
    if (out_logits && eng && eng->info.vocab > 0) {
        memset(out_logits, 0, (size_t)eng->info.vocab * sizeof(float));
    }
}

void tripi_eng_reset_kv_only(TriPiEngine *eng) {
    if (!eng) return;
    eng_g4_inval_cache(eng, TRIPI_G4_INVAL_RESET);
    if (eng->ops) {
        tripi_ops_reset(eng->ops, eng->ops_ctx);
        return;
    }
    tripi_eng_bind_ctx(eng);
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE:
            if (eng->v4_dense) tripi_v4_dense_reset_kv(eng->v4_dense);
            break;
        case TRIPI_FAMILY_MOE:
            if (eng->v4_moe) {
                tripi_v4_moe_reset_kv(eng->v4_moe);
                if (eng->info.has_mtp) tripi_v4_moe_mtp_reset_kv(eng->v4_moe);
            }
            break;
        case TRIPI_FAMILY_QWEN4:
            if (eng->v4_q4) {
                tripi_v4_q4_reset_kv(eng->v4_q4);
                tripi_v4_q4_mtp_reset(eng->v4_q4);
            }
            break;
        case TRIPI_FAMILY_GPTOSS:
            if (eng->v4_gptoss) tripi_v4_gptoss_reset_kv(eng->v4_gptoss);
            if (eng->info.has_eagle3 && eng->v4_eagle3) tripi_v4_eagle3_reset_kv(eng->v4_eagle3);
            break;
        case TRIPI_FAMILY_GEMMA4:
            if (eng->gemma4_runner) tripi_gemma4_reset(eng->gemma4_runner);
            eng_g4_inval_cache(eng, TRIPI_G4_INVAL_RESET);
            break;
        case TRIPI_FAMILY_FLUNG:
            if (eng->flung) tripi_flung_reset_kv(eng->flung);
            break;
        case TRIPI_FAMILY_PIXELLM:
            if (eng->pixel_state) tripi_pixel_state_reset(eng->pixel_state);
            break;
        case TRIPI_FAMILY_NEMOTRON_H:
            if (eng->nh_model) tripi_nh_reset(eng->nh_model);
            eng->nh_logits_ready = false;
            break;
    }
}

void tripi_engine_reset(TriPiEngine *eng) {
    if (!eng) return;
    tripi_engine_clear_mrope(eng);
    tripi_eng_reset_kv_only(eng);
}

/* ============================================================================
 * GPU+CPU Split Head Helper & Low-level Prefill / Step / Logits
 * ============================================================================ */
static int32_t tripi_eng_run_q4_head_ex(TriPiEngine *eng, const float *h_final, bool allow_gpu) {
    bool gpu_q = eng->gpu_head_faulted ||
                 (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_GPU_HEAD));
    if (eng->gpu_head.active && allow_gpu && !gpu_q) {
        bool tracked_job = false;
        if (eng->dev_lease.active && (eng->dev_lease.domains & TRIPI_LEASE_DEV_GPU_HEAD) != 0u &&
            tripi_dev_lease_job_begin) {
            if (tripi_dev_lease_job_begin(&eng->dev_lease, TRIPI_LEASE_DEV_GPU_HEAD) == TRIPI_DEV_LEASE_OK) {
                tracked_job = true;
            } else {
                goto q4_cpu_full;
            }
        }
        GpuHeadState *gh = &eng->gpu_head;
        gh->head_launch(h_final, NULL, 0.0f, 1);
        float cval = -1e30f;
        int32_t cid = -1;
        if (gh->cpu_r0 < gh->cpu_r1) {
            tripi_v4_q4_head_slice(eng->v4_q4, h_final, gh->cpu_r0, gh->cpu_r1, &cval, &cid);
        }
        float gmax[8], cmax[8];
        int32_t gid[8], cidl[8];
        double gms = 0, cms = 0;
        gh->head_wait(1, gmax, gid, cmax, cidl, &gms, &cms);
        if (tracked_job && tripi_dev_lease_job_end) (void)tripi_dev_lease_job_end(&eng->dev_lease);
        if (gid[0] >= 0) {
            eng->run_gpu_head_dispatches++;
            return (cid < 0 || gmax[0] > cval) ? gid[0] : cid;
        }
        eng->gpu_head_faulted = true;
        if (tripi_dev_lease_quarantine) {
            tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_GPU_HEAD, TRIPI_DEV_FAULT_GPU_HEAD_TIMEOUT,
                                       "GPU LM-head returned invalid token id on qwen4");
        }
    }
q4_cpu_full:;
    float cval = 0.0f;
    int32_t cid = 0;
    tripi_v4_q4_head_slice(eng->v4_q4, h_final, 0, eng->info.vocab, &cval, &cid);
    return cid;
}

int32_t tripi_eng_run_q4_head(TriPiEngine *eng, const float *h_final) {
    return tripi_eng_run_q4_head_ex(eng, h_final, eng_gpu_head_enabled_for(eng, TRIPI_PHASE_DECODE));
}

static int32_t tripi_eng_run_moe_head_ex(TriPiEngine *eng, const float *x_raw, const float *h_norm, bool allow_gpu) {
    bool gpu_q = eng->gpu_head_faulted ||
                 (tripi_dev_lease_is_quarantined && tripi_dev_lease_is_quarantined(TRIPI_LEASE_DEV_GPU_HEAD));
    if (eng->gpu_head.active && allow_gpu && !gpu_q) {
        bool tracked_job = false;
        if (eng->dev_lease.active && (eng->dev_lease.domains & TRIPI_LEASE_DEV_GPU_HEAD) != 0u &&
            tripi_dev_lease_job_begin) {
            if (tripi_dev_lease_job_begin(&eng->dev_lease, TRIPI_LEASE_DEV_GPU_HEAD) == TRIPI_DEV_LEASE_OK) {
                tracked_job = true;
            } else {
                goto moe_cpu_full;
            }
        }
        GpuHeadState *gh = &eng->gpu_head;
        if (eng->hdmd_output) {
            /* Single-application Hadamard for GPU head matching CPU head_slice exactly */
            tripi_v4_moe_prep_head_rows(eng->v4_moe, h_norm, 1, eng->gpu_head_rot_buf);
            gh->head_launch(eng->gpu_head_rot_buf, NULL, 0.0f, 1);
        } else if (x_raw && eng->out_norm_ref) {
            gh->head_launch(x_raw, eng->out_norm_ref, eng->eps, 1);
        } else {
            gh->head_launch(h_norm, NULL, 0.0f, 1);
        }
        float cval = -3.4e38f;
        int32_t cid = -1;
        if (gh->cpu_r0 < gh->cpu_r1) {
            tripi_v4_moe_head_slice(eng->v4_moe, h_norm, gh->cpu_r0, gh->cpu_r1, &cval, &cid);
        }
        float gmax[8], cmax[8];
        int32_t gid[8], cidl[8];
        double gms = 0, cms = 0;
        gh->head_wait(1, gmax, gid, cmax, cidl, &gms, &cms);
        if (tracked_job && tripi_dev_lease_job_end) (void)tripi_dev_lease_job_end(&eng->dev_lease);
        if (gid[0] >= 0) {
            eng->run_gpu_head_dispatches++;
            return (cid < 0 || gmax[0] > cval) ? gid[0] : cid;
        }
        eng->gpu_head_faulted = true;
        if (tripi_dev_lease_quarantine) {
            tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_GPU_HEAD, TRIPI_DEV_FAULT_GPU_HEAD_TIMEOUT,
                                       "GPU LM-head returned invalid token id on moe");
        }
    }
moe_cpu_full:;
    float cval = 0.0f;
    int32_t cid = 0;
    tripi_v4_moe_head_slice(eng->v4_moe, h_norm, 0, eng->info.vocab, &cval, &cid);
    return cid;
}

int32_t tripi_eng_run_moe_head(TriPiEngine *eng, const float *x_raw, const float *h_norm) {
    return tripi_eng_run_moe_head_ex(eng, x_raw, h_norm, eng_gpu_head_enabled_for(eng, TRIPI_PHASE_DECODE));
}

void tripi_eng_run_moe_head_batch(TriPiEngine *eng, const float *h_all, int m_ver, int32_t *out_ids) {
    if (!eng || !h_all || !out_ids || m_ver <= 0) return;
    if (eng_gpu_head_enabled_for(eng, TRIPI_PHASE_DECODE) && m_ver >= 1 && m_ver <= 8) {
        bool tracked_job = false;
        if (eng->dev_lease.active && (eng->dev_lease.domains & TRIPI_LEASE_DEV_GPU_HEAD) != 0u &&
            tripi_dev_lease_job_begin) {
            if (tripi_dev_lease_job_begin(&eng->dev_lease, TRIPI_LEASE_DEV_GPU_HEAD) == TRIPI_DEV_LEASE_OK) {
                tracked_job = true;
            } else {
                goto moe_batch_cpu_full;
            }
        }
        GpuHeadState *gh = &eng->gpu_head;
        if (eng->hdmd_output) {
            tripi_v4_moe_prep_head_rows(eng->v4_moe, h_all, m_ver, eng->gpu_head_rot_buf);
            gh->head_launch(eng->gpu_head_rot_buf, NULL, 0.0f, m_ver);
        } else {
            gh->head_launch(h_all, NULL, 0.0f, m_ver);
        }
        float cvals[16], gmax[16], cmax[16];
        int32_t cids[16], gid[16], cidl[16];
        for (int i = 0; i < m_ver; i++) { cvals[i] = -3.4e38f; cids[i] = -1; }
        if (gh->cpu_r0 < gh->cpu_r1) {
            tripi_v4_moe_head_batch_slice(eng->v4_moe, h_all, m_ver, gh->cpu_r0, gh->cpu_r1, cvals, cids);
        }
        double gms = 0, cms = 0;
        gh->head_wait(m_ver, gmax, gid, cmax, cidl, &gms, &cms);
        if (tracked_job && tripi_dev_lease_job_end) (void)tripi_dev_lease_job_end(&eng->dev_lease);
        bool gpu_ok = true;
        for (int i = 0; i < m_ver; i++) {
            if (gid[i] < 0) { gpu_ok = false; break; }
        }
        if (gpu_ok) {
            eng->run_gpu_head_dispatches++;
            for (int i = 0; i < m_ver; i++) {
                out_ids[i] = (cids[i] < 0 || gmax[i] > cvals[i]) ? gid[i] : cids[i];
            }
            return;
        }
        eng->gpu_head_faulted = true;
        if (tripi_dev_lease_quarantine) {
            tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_GPU_HEAD, TRIPI_DEV_FAULT_GPU_HEAD_TIMEOUT,
                                       "GPU LM-head batch returned invalid token id on moe");
        }
    }
moe_batch_cpu_full:;
    const int H = eng->info.H;
    int done = 0;
    while (done < m_ver) {
        int cur = (m_ver - done > 16) ? 16 : (m_ver - done);
        float cvals[16];
        tripi_v4_moe_head_batch_slice(eng->v4_moe, h_all + (size_t)done * (size_t)H, cur, 0, eng->info.vocab, cvals, out_ids + done);
        done += cur;
    }
}


int tripi_eng_moe_verify_batch(TriPiEngine *eng, const int32_t *toks, int m_ver, int pos,
                                   int32_t *out_g_ids, float *out_h_all_opt) {
    float *h_dst = out_h_all_opt ? out_h_all_opt : eng->spec_hall;
    int cpu_ver_max = eng->resolved_cfg.initialized ? eng->resolved_cfg.model.d27_cpu_verify_max : 8;
    if (eng_moe_try_dense27b(eng) &&
        !(cpu_ver_max > 0 && m_ver <= cpu_ver_max && tripi_dense27b_uses_cpu_m1(eng->dense27b_runner)) &&
        tripi_dense27b_pick_verify_geom(eng->dense27b_runner, m_ver) > 0) {
        tripi_v4_moe_set_next_verify_keep_rows(eng->v4_moe, 0);
        tripi_eng_sync_dense27b_phase_threads(eng);
        int rc = tripi_dense27b_verify_body(eng->dense27b_runner, toks, m_ver, pos, h_dst);
        if (rc != 0) return rc;
        if (out_g_ids) tripi_eng_run_moe_head_batch(eng, h_dst, m_ver, out_g_ids);
        return tripi_eng_check_backend_err(eng);
    }
    tripi_eng_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
    if (eng_gpu_head_enabled_for(eng, TRIPI_PHASE_DECODE) && out_g_ids && m_ver >= 1 && m_ver <= 8) {
        tripi_v4_moe_verify_batch(eng->v4_moe, toks, m_ver, pos, NULL, h_dst);
        int rc = tripi_eng_check_backend_err(eng);
        if (rc != 0) return rc;
        tripi_eng_run_moe_head_batch(eng, h_dst, m_ver, out_g_ids);
        return tripi_eng_check_backend_err(eng);
    }
    tripi_v4_moe_verify_batch(eng->v4_moe, toks, m_ver, pos, out_g_ids, out_h_all_opt);
    return tripi_eng_check_backend_err(eng);
}

void tripi_eng_clear_backend_err(TriPiEngine *eng) {
    if (!eng) return;
    eng->last_error = 0;
    if (eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe)            tripi_v4_moe_clear_error(eng->v4_moe);
    else if (eng->info.family == TRIPI_FAMILY_QWEN4 && eng->v4_q4)      tripi_v4_q4_clear_error(eng->v4_q4);
    else if (eng->info.family == TRIPI_FAMILY_GPTOSS && eng->v4_gptoss) tripi_v4_gptoss_clear_error(eng->v4_gptoss);
}

int tripi_eng_check_backend_err(TriPiEngine *eng) {
    if (!eng) return -1;
    int err = 0;
    if (eng->info.family == TRIPI_FAMILY_MOE && eng->v4_moe)            err = tripi_v4_moe_get_last_error(eng->v4_moe);
    else if (eng->info.family == TRIPI_FAMILY_QWEN4 && eng->v4_q4)      err = tripi_v4_q4_get_last_error(eng->v4_q4);
    else if (eng->info.family == TRIPI_FAMILY_GPTOSS && eng->v4_gptoss) err = tripi_v4_gptoss_get_last_error(eng->v4_gptoss);
    if (err != 0 && eng->last_error == 0) eng->last_error = err;
    return eng->last_error;
}

int tripi_eng_prefill_moe_hetero_phase(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                       int n, int pos0, bool do_head, TriPiExecPhase phase,
                                       float *h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    TriPiNpuMoe *npu = eng->npu_runner;
    if (!npu || tripi_npu_moe_is_quarantined(npu)) {
        eng->last_error = -10;
        return -10;
    }
    tripi_eng_apply_phase_threads(eng, phase);
    TriPiNpuMoeInfo ni;
    tripi_npu_moe_info(npu, &ni);
    int g_fold = (ni.TOPK > 0 && eng->info.TOPK > ni.TOPK && (eng->info.TOPK % ni.TOPK) == 0)
               ? (eng->info.TOPK / ni.TOPK) : 1;
    int max_cur = ni.chunk_m / g_fold;
    if (max_cur < 1) max_cur = 1;

    int eff_split = ni.split_e;
    bool valid_explicit_split = (eng->cfg.split_e > 0 && eng->cfg.split_e <= ni.split_e);
    if (valid_explicit_split) {
        eff_split = eng->cfg.split_e;
    } else {
        if (eng->resolved_cfg.initialized && eng->resolved_cfg.model.b6_auto_split &&
            eng->plan.bw.calibrated_cix_p1 &&
            eng->moe_exp_bytes_per_e > 0.0 && eng->moe_exp_weights_per_e > 0.0) {
            int eff_m = (n < max_cur) ? n : max_cur;
            double npu_e_bytes = eng->moe_exp_weights_per_e * (4.125 / 8.0);
            int rec_se = tripi_planner_recommend_moe_split_e(
                &eng->plan.bw, eng->info.NE, eng->info.TOPK,
                eng->moe_exp_bytes_per_e, npu_e_bytes, eng->moe_exp_weights_per_e, eff_m, 0.82);
            if (rec_se >= 0 && rec_se <= eff_split) eff_split = rec_se;
        }
        if (g_fold > 1 && eng->info.NE == 160 && eff_split > 64) {
            eff_split = 64;
        }
    }

    int first_wbuf = -1;
    for (int l = 0; l < eng->info.nl; l++) {
        int wb = eng->layer_to_wbuf ? eng->layer_to_wbuf[l] : (l - eng->leading_dense);
        if (wb >= 0) { first_wbuf = wb; break; }
    }

    int done = 0, last_cur = 0;
    while (done < n) {
        int cur = (n - done > max_cur) ? max_cur : (n - done);
        if (embeds_opt) tripi_v4_moe_embed_override(eng->v4_moe, embeds_opt + (size_t)done * (size_t)eng->info.H, cur);
        else            tripi_v4_moe_embed_batch(eng->v4_moe, ids + done, cur);
        if (eff_split > 0 && first_wbuf >= 0 && first_wbuf < ni.nl) {
            if (tripi_npu_moe_prefetch_async(npu, first_wbuf) < 0) {
                eng->last_error = -11;
                return -11;
            }
        }

        for (int l = 0; l < eng->info.nl; l++) {
            int npu_wbuf = eng->layer_to_wbuf ? eng->layer_to_wbuf[l] : (l - eng->leading_dense);
            bool is_dense = (npu_wbuf < 0);
            TriPiV4NpuPrepTelemetry ntel;
            int s_need = tripi_v4_moe_cpu_layer_prep_npu_ex(
                eng->v4_moe,
                l, cur, pos0 + done, is_dense ? 0 : eff_split, ni.er, ni.smax - 1, ni.S_gu, ni.S_dn, ni.zero_row,
                1, ni.s_ladder, ni.n_ladder, (float *)ni.va_hin,
                (int32_t *)ni.va_tok, (int32_t *)ni.va_sg, (int32_t *)ni.va_sd,
                (int32_t *)ni.va_ent, (float *)ni.va_wrow,
                eng->npu_top_ids, eng->npu_top_wts, &ntel);
            int s_bucket = (!is_dense && eff_split > 0 && s_need > 0) ? tripi_npu_moe_pick_bucket(npu, s_need) : -1;
            bool use_npu = (s_bucket > 0);
            if (use_npu) {
                int src = tripi_npu_moe_submit_async(npu, npu_wbuf, s_bucket);
                if (src == -2) {
                    /* Quarantined or prior async prefetch failure: abort immediately, do not reuse DMA */
                    if (tripi_dev_lease_quarantine) {
                        tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                                                   "NPU MoE submit returned quarantined (-2)");
                    }
                    eng->last_error = -12;
                    return -12;
                }
                if (src != 0) use_npu = false; /* Pre-execution argument rejection only */
            }
            if (!is_dense && !use_npu && eff_split > 0 && s_need != 0) eng->run_npu_fallbacks++;
            int cpu_lo = use_npu ? eff_split : 0;
            tripi_v4_moe_run_cpu_exps_cur(eng->v4_moe, l, cur, eng->npu_top_ids, eng->npu_top_wts, cpu_lo, eng->info.NE);
            if (tripi_eng_check_backend_err(eng) != 0) {
                if (use_npu) (void)tripi_npu_moe_wait(npu);
                return eng->last_error;
            }
            if (use_npu) {
                double tw0 = tripi_eng_now_sec();
                if (tripi_npu_moe_wait(npu) < 0.0) {
                    if (tripi_dev_lease_quarantine) {
                        tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                                                   "NPU MoE wait failed/timed out");
                    }
                    eng->last_error = -13;
                    return -13;
                }
                eng->run_npu_exposed_wait_s += (tripi_eng_now_sec() - tw0);
            }
            if (!is_dense && eff_split > 0) {
                int next_wb = -1;
                for (int l2 = l + 1; l2 < eng->info.nl; l2++) {
                    int wb2 = eng->layer_to_wbuf ? eng->layer_to_wbuf[l2] : (l2 - eng->leading_dense);
                    if (wb2 >= 0) { next_wb = wb2; break; }
                }
                if (next_wb >= 0 && next_wb < ni.nl) {
                    if (tripi_npu_moe_prefetch_async(npu, next_wb) < 0) {
                        eng->last_error = -11;
                        return -11;
                    }
                }
            }
            if (strcmp(eng->info.arch, "zaya1") == 0) {
                tripi_v4_moe_merge_npu_delta_layer(eng->v4_moe, l, cur, use_npu ? (const float *)ni.va_dout : NULL);
            } else {
                tripi_v4_moe_merge_npu_delta_folded(eng->v4_moe, cur, g_fold, use_npu ? (const float *)ni.va_dout : NULL);
            }
        }
        done += cur;
        last_cur = cur;
    }

    tripi_v4_moe_get_last_x(eng->v4_moe, last_cur, eng->x_raw_buf, h);
    if (do_head && out_tok) {
        *out_tok = tripi_eng_run_moe_head_ex(eng, eng->x_raw_buf, h, eng_gpu_head_enabled_for(eng, phase));
    }
    return tripi_eng_check_backend_err(eng);
}

int tripi_eng_prefill_moe_hetero(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                              int n, int pos0, bool do_head, float *h, int32_t *out_tok) {
    return tripi_eng_prefill_moe_hetero_phase(eng, ids, embeds_opt, n, pos0, do_head,
                                              TRIPI_PHASE_PREFILL, h, out_tok);
}

int tripi_eng_prefill_q4_hetero(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                             int n, int pos0, bool do_head, float *h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    TriPiNpuMoe *npu = eng->npu_runner;
    if (!npu || tripi_npu_moe_is_quarantined(npu)) {
        eng->last_error = -10;
        return -10;
    }
    if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_PREFILL));
    TriPiNpuMoeInfo ni;
    tripi_npu_moe_info(npu, &ni);
    int eff_split = ni.split_e;
    if (eng->cfg.split_e > 0 && eng->cfg.split_e <= ni.split_e) {
        eff_split = eng->cfg.split_e;
    } else {
        if (eng->resolved_cfg.initialized && eng->resolved_cfg.model.b6_auto_split &&
            eng->plan.bw.calibrated_cix_p1 &&
            eng->moe_exp_bytes_per_e > 0.0 && eng->moe_exp_weights_per_e > 0.0) {
            int eff_m = (n < ni.chunk_m) ? n : ni.chunk_m;
            double npu_e_bytes = eng->moe_exp_weights_per_e * (4.125 / 8.0);
            int rec_se = tripi_planner_recommend_moe_split_e(
                &eng->plan.bw, eng->info.NE, eng->info.TOPK,
                eng->moe_exp_bytes_per_e, npu_e_bytes, eng->moe_exp_weights_per_e, eff_m, 0.82);
            if (rec_se >= 0 && rec_se <= eff_split) eff_split = rec_se;
        }
    }

    int done = 0, last_cur = 0;
    while (done < n) {
        int cur = (n - done > ni.chunk_m) ? ni.chunk_m : (n - done);
        if (embeds_opt) tripi_v4_q4_embed_override(eng->v4_q4, ids + done, embeds_opt + (size_t)done * (size_t)eng->info.H, cur, pos0 + done);
        else            tripi_v4_q4_embed_batch(eng->v4_q4, ids + done, cur, pos0 + done);
        if (eff_split > 0) {
            if (tripi_npu_moe_prefetch_async(npu, 0) < 0) {
                eng->last_error = -11;
                return -11;
            }
        }

        for (int l = 0; l < eng->info.nl; l++) {
            TriPiV4NpuPrepTelemetry ntel;
            int s_need = tripi_v4_q4_cpu_layer_prep_npu_ex(
                eng->v4_q4,
                l, cur, pos0 + done, eff_split, ni.er, ni.smax - 1, ni.S_gu, ni.S_dn, ni.zero_row,
                ni.s_ladder, ni.n_ladder, (float *)ni.va_hin,
                (int32_t *)ni.va_tok, (int32_t *)ni.va_sg, (int32_t *)ni.va_sd,
                (int32_t *)ni.va_ent, (float *)ni.va_wrow,
                eng->npu_top_ids, eng->npu_top_wts, &ntel);
            int s_bucket = (eff_split > 0 && s_need > 0) ? tripi_npu_moe_pick_bucket(npu, s_need) : -1;
            bool use_npu = (s_bucket > 0);
            if (use_npu) {
                int src = tripi_npu_moe_submit_async(npu, l, s_bucket);
                if (src == -2) {
                    if (tripi_dev_lease_quarantine) {
                        tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                                                   "NPU Qwen4 submit returned quarantined (-2)");
                    }
                    eng->last_error = -12;
                    return -12;
                }
                if (src != 0) use_npu = false;
            }
            if (!use_npu && eff_split > 0 && s_need != 0) eng->run_npu_fallbacks++;
            int cpu_lo = use_npu ? eff_split : 0;
            tripi_v4_q4_run_cpu_exps_cur(eng->v4_q4, l, cur, eng->npu_top_ids, eng->npu_top_wts, cpu_lo, eng->info.NE);
            if (tripi_eng_check_backend_err(eng) != 0) {
                if (use_npu) (void)tripi_npu_moe_wait(npu);
                return eng->last_error;
            }
            if (use_npu) {
                double tw0 = tripi_eng_now_sec();
                if (tripi_npu_moe_wait(npu) < 0.0) {
                    if (tripi_dev_lease_quarantine) {
                        tripi_dev_lease_quarantine(TRIPI_LEASE_DEV_NPU, TRIPI_DEV_FAULT_NPU_TIMEOUT,
                                                   "NPU Qwen4 wait failed/timed out");
                    }
                    eng->last_error = -13;
                    return -13;
                }
                eng->run_npu_exposed_wait_s += (tripi_eng_now_sec() - tw0);
            }
            if (eff_split > 0 && l + 1 < eng->info.nl) {
                if (tripi_npu_moe_prefetch_async(npu, l + 1) < 0) {
                    eng->last_error = -11;
                    return -11;
                }
            }
            tripi_v4_q4_merge_npu_delta(eng->v4_q4, cur, use_npu ? (const float *)ni.va_dout : NULL);
        }
        done += cur;
        last_cur = cur;
    }

    tripi_v4_q4_finish_chunk_head(eng->v4_q4, last_cur, h, NULL);
    if (do_head && out_tok) {
        *out_tok = tripi_eng_run_q4_head_ex(eng, h, eng_gpu_head_enabled_for(eng, TRIPI_PHASE_PREFILL));
    }
    return tripi_eng_check_backend_err(eng);
}

const TriPiResolvedPlan *tripi_engine_plan(const TriPiEngine *eng) {
    return eng ? &eng->plan : NULL;
}

int tripi_engine_prefill_embeds_ex(TriPiEngine *eng, const int32_t *ids, const float *embeds_opt,
                                   int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    if (!eng || !ids || n <= 0) return -1;
    if (eng->ops) {
        eng->last_error = 0;
        float *h_out = out_h ? out_h : eng->h_buf;
        int orc = tripi_ops_prefill(eng->ops, eng->ops_ctx, ids, embeds_opt, n, pos0, do_head, h_out, out_tok);
        if (orc != 0) eng->last_error = orc;
        return orc;
    }
    tripi_eng_bind_ctx(eng);
    tripi_eng_clear_backend_err(eng);
    float *h = out_h ? out_h : eng->h_buf;
    int32_t tok = -1;
    int rc = 0;
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE: {
            if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_PREFILL));
            if (embeds_opt) tok = tripi_v4_dense_prefill_embeds(eng->v4_dense, ids, embeds_opt, n, pos0, h, do_head ? 1 : 0);
            else            tok = tripi_v4_dense_prefill(eng->v4_dense, ids, n, pos0, h, do_head ? 1 : 0);
            break;
        }
        case TRIPI_FAMILY_MOE: {
            bool used_ext_runner = false;
            /* pos0 > 0 is a hybrid-state or MKKV continuation: keep it on the state-preserving
             * CPU prefill path so restored/injected live KV/GDN state is never reset or bypassed. */
            if (pos0 == 0 && eng_moe_try_dense27b(eng)) {
                used_ext_runner = true;
                tripi_eng_sync_dense27b_phase_threads(eng);
                rc = tripi_dense27b_prefill(eng->dense27b_runner, ids, embeds_opt, n, pos0,
                                            eng->x_raw_buf, h, NULL, NULL, 0);
                if (rc == 0 && do_head) {
                    tok = tripi_eng_run_moe_head_ex(eng, eng->x_raw_buf, h, eng_gpu_head_enabled_for(eng, TRIPI_PHASE_PREFILL));
                }
            } else if (pos0 == 0 && n >= 64 && !eng_moe_mkkv_cpu_required(eng) && eng_npu_prefill_enabled(eng) &&
                (eng->npu_runner || tripi_eng_try_lazy_npu_init(eng)) &&
                !tripi_npu_moe_is_quarantined(eng->npu_runner)) {
                used_ext_runner = true;
                rc = tripi_eng_prefill_moe_hetero(eng, ids, embeds_opt, n, pos0, do_head, h, &tok);
            } else if (do_head && eng_gpu_head_enabled_for(eng, TRIPI_PHASE_PREFILL)) {
                if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_PREFILL));
                if (embeds_opt) tripi_v4_moe_prefill_embeds(eng->v4_moe, ids, embeds_opt, n, pos0, h, 0);
                else            tripi_v4_moe_prefill(eng->v4_moe, ids, n, pos0, h, 0);
                if (tripi_eng_check_backend_err(eng) == 0) {
                    tripi_v4_moe_get_last_x(eng->v4_moe, 0, eng->x_raw_buf, h);
                    tok = tripi_eng_run_moe_head_ex(eng, eng->x_raw_buf, h, true);
                }
            } else {
                if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_PREFILL));
                if (embeds_opt) tok = tripi_v4_moe_prefill_embeds(eng->v4_moe, ids, embeds_opt, n, pos0, h, do_head ? 1 : 0);
                else            tok = tripi_v4_moe_prefill(eng->v4_moe, ids, n, pos0, h, do_head ? 1 : 0);
            }
            if (used_ext_runner && rc == 0 && !embeds_opt && ids &&
                eng_moe_supports_mhsp(eng) && tripi_v4_moe_mhsp_record_tokens) {
                (void)tripi_v4_moe_mhsp_record_tokens(eng->v4_moe, ids, n, pos0);
            }
            break;
        }
        case TRIPI_FAMILY_QWEN4:
            /* pos0 > 0 is a hybrid-state continuation: keep it on the state-preserving
             * path so the restored live state is never reset by a chunk planner. */
            if (pos0 == 0 && n >= 256 && eng_npu_prefill_enabled(eng) &&
                (eng->npu_runner || tripi_eng_try_lazy_npu_init(eng)) &&
                !tripi_npu_moe_is_quarantined(eng->npu_runner)) {
                rc = tripi_eng_prefill_q4_hetero(eng, ids, embeds_opt, n, pos0, do_head, h, &tok);
            } else if (do_head && eng_gpu_head_enabled_for(eng, TRIPI_PHASE_PREFILL)) {
                if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_PREFILL));
                if (embeds_opt) tripi_v4_q4_prefill_embeds(eng->v4_q4, ids, embeds_opt, n, pos0, h, 0);
                else            tripi_v4_q4_prefill(eng->v4_q4, ids, n, pos0, h, 0);
                if (tripi_eng_check_backend_err(eng) == 0) tok = tripi_eng_run_q4_head_ex(eng, h, true);
            } else {
                if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_PREFILL));
                if (embeds_opt) tok = tripi_v4_q4_prefill_embeds(eng->v4_q4, ids, embeds_opt, n, pos0, h, do_head ? 1 : 0);
                else            tok = tripi_v4_q4_prefill(eng->v4_q4, ids, n, pos0, h, do_head ? 1 : 0);
            }
            break;
        case TRIPI_FAMILY_GPTOSS:
            if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_PREFILL));
            tok = tripi_v4_gptoss_prefill(eng->v4_gptoss, ids, n, pos0, h, do_head ? 1 : 0);
            break;
        case TRIPI_FAMILY_GEMMA4:
            if (pos0 == 0 && eng->gemma4_runner) {
                tripi_gemma4_reset(eng->gemma4_runner);
                eng_g4_inval_cache(eng, TRIPI_G4_INVAL_RESET);
            } else {
                eng_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
            }
            if (embeds_opt) {
                rc = tripi_gemma4_prefill_embeds(eng->gemma4_runner, embeds_opt, ids, n, do_head, false, 0,
                                                 NULL, NULL, NULL, &tok);
            } else {
                rc = tripi_gemma4_prefill(eng->gemma4_runner, ids, n, do_head, false, 0,
                                          NULL, NULL, NULL, &tok);
            }
            break;
        case TRIPI_FAMILY_FLUNG:
        case TRIPI_FAMILY_PIXELLM:
            rc = TRIPI_OPS_ERR_UNSUPPORTED;
            break;
        case TRIPI_FAMILY_NEMOTRON_H:
            rc = tripi_eng_nh_ops_prefill(eng, ids, embeds_opt, n, pos0, do_head, h, &tok);
            break;
    }
    int berr = tripi_eng_check_backend_err(eng);
    if (rc == 0 && berr != 0) rc = berr;
    if (rc != 0) {
        if (eng->last_error == 0) eng->last_error = rc;
        if (out_tok) *out_tok = -1;
        return rc;
    }
    if (out_tok) *out_tok = tok;
    return 0;
}

int tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0, bool do_head,
                            float *out_h, int32_t *out_tok) {
    return tripi_engine_prefill_embeds_ex(eng, ids, NULL, n, pos0, do_head, out_h, out_tok);
}

int tripi_engine_prefill_all_h_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                                  float *out_all_h) {
    if (!eng || !ids || n <= 0 || !out_all_h) return -1;
    if (eng->ops) {
        eng->last_error = 0;
        int orc = tripi_ops_prefill_all_h(eng->ops, eng->ops_ctx, ids, n, pos0, out_all_h);
        if (orc != 0) eng->last_error = orc;
        return orc;
    }
    tripi_eng_bind_ctx(eng);
    tripi_eng_clear_backend_err(eng);
    int rc = -1;
    if (eng->info.family == TRIPI_FAMILY_MOE) {
        if (eng_moe_try_dense27b(eng)) {
            tripi_eng_sync_dense27b_phase_threads(eng);
            rc = tripi_dense27b_prefill(eng->dense27b_runner, ids, NULL, n, pos0,
                                        NULL, NULL, out_all_h, NULL, 0);
        } else {
            if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_PREFILL));
            rc = tripi_v4_moe_prefill_all_h(eng->v4_moe, ids, n, pos0, out_all_h);
        }
    }
    int berr = tripi_eng_check_backend_err(eng);
    if (rc == 0 && berr != 0) rc = berr;
    if (rc != 0 && eng->last_error == 0) eng->last_error = rc;
    return rc;
}

int32_t tripi_engine_prefill(TriPiEngine *eng, const int32_t *ids, int n, int pos0, bool do_head, float *out_h) {
    int32_t tok = -1;
    if (tripi_engine_prefill_ex(eng, ids, n, pos0, do_head, out_h, &tok) != 0) return -1;
    return tok;
}

int tripi_engine_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    if (!eng) return -1;
    if (eng->ops) {
        eng->last_error = 0;
        float *h_out = out_h ? out_h : eng->h_buf;
        int orc = tripi_ops_step(eng->ops, eng->ops_ctx, tok, pos, h_out, out_tok);
        if (orc != 0) eng->last_error = orc;
        return orc;
    }
    tripi_eng_bind_ctx(eng);
    tripi_eng_clear_backend_err(eng);
    float *h = out_h ? out_h : eng->h_buf;
    int32_t nt = -1;
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE: {
            if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_DECODE));
            nt = tripi_v4_dense_step(eng->v4_dense, tok, pos, h, 0, eng->info.vocab, NULL);
            break;
        }
        case TRIPI_FAMILY_MOE:
            if (eng_moe_try_dense27b(eng)) {
                tripi_eng_sync_dense27b_phase_threads(eng);
                if (tripi_dense27b_body_step(eng->dense27b_runner, tok, pos, eng->x_raw_buf, h) != 0) {
                    if (out_tok) *out_tok = -1;
                    return -13;
                }
                if (tripi_eng_check_backend_err(eng) == 0) {
                    nt = tripi_eng_run_moe_head(eng, eng->x_raw_buf, h);
                }
            } else if (eng_gpu_head_enabled_for(eng, TRIPI_PHASE_DECODE)) {
                if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_DECODE));
                tripi_v4_moe_body_step(eng->v4_moe, tok, pos, eng->x_raw_buf, h);
                if (tripi_eng_check_backend_err(eng) == 0) {
                    nt = tripi_eng_run_moe_head(eng, eng->x_raw_buf, h);
                }
            } else {
                if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_DECODE));
                nt = tripi_v4_moe_step(eng->v4_moe, tok, pos, h, 0, eng->info.vocab, NULL);
            }
            break;
        case TRIPI_FAMILY_QWEN4:
            if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_DECODE));
            if (eng_gpu_head_enabled_for(eng, TRIPI_PHASE_DECODE)) {
                tripi_v4_q4_body_step(eng->v4_q4, tok, pos, h, NULL);
                if (tripi_eng_check_backend_err(eng) == 0) nt = tripi_eng_run_q4_head(eng, h);
            } else {
                nt = tripi_v4_q4_step(eng->v4_q4, tok, pos, h, 0, eng->info.vocab, NULL);
            }
            break;
        case TRIPI_FAMILY_GPTOSS:
            if (eng->v4_rt) (void)tripi_runtime_set_active_threads(eng->v4_rt, eng_phase_threads(eng, TRIPI_PHASE_DECODE));
            nt = tripi_v4_gptoss_step(eng->v4_gptoss, tok, pos, h, 0, eng->info.vocab, NULL);
            break;
        case TRIPI_FAMILY_GEMMA4:
            eng_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
            if (tripi_gemma4_step(eng->gemma4_runner, tok, false, NULL, NULL, &nt) != 0) {
                if (out_tok) *out_tok = -1;
                eng->last_error = tripi_gemma4_last_error(eng->gemma4_runner);
                if (eng->last_error == 0) eng->last_error = TRIPI_OPS_ERR_BACKEND;
                return eng->last_error;
            }
            break;
        case TRIPI_FAMILY_FLUNG:
        case TRIPI_FAMILY_PIXELLM:
            if (out_tok) *out_tok = -1;
            eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
            return TRIPI_OPS_ERR_UNSUPPORTED;
        case TRIPI_FAMILY_NEMOTRON_H: {
            int nrc = tripi_eng_nh_ops_step(eng, tok, pos, h, &nt);
            if (nrc != 0) {
                if (out_tok) *out_tok = -1;
                return nrc;
            }
            break;
        }
    }
    int berr = tripi_eng_check_backend_err(eng);
    if (berr != 0) {
        if (out_tok) *out_tok = -1;
        return berr;
    }
    if (out_tok) *out_tok = nt;
    return 0;
}

int tripi_engine_body_step_ex(TriPiEngine *eng, int32_t tok, int pos, float *out_h) {
    if (!eng) return -1;
    if (eng->ops) {
        eng->last_error = 0;
        float *h_out = out_h ? out_h : eng->h_buf;
        int orc = tripi_ops_body_step(eng->ops, eng->ops_ctx, tok, pos, h_out);
        if (orc != 0) eng->last_error = orc;
        return orc;
    }
    tripi_eng_bind_ctx(eng);
    tripi_eng_clear_backend_err(eng);
    float *h = out_h ? out_h : eng->h_buf;
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE:
            tripi_eng_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
            (void)tripi_v4_dense_step(eng->v4_dense, tok, pos, h, 0, 0, NULL);
            break;
        case TRIPI_FAMILY_MOE:
            if (eng_moe_try_dense27b(eng)) {
                tripi_eng_sync_dense27b_phase_threads(eng);
                int drc = tripi_dense27b_body_step(eng->dense27b_runner, tok, pos, eng->x_raw_buf, h);
                if (drc != 0) return drc;
            } else {
                tripi_eng_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
                tripi_v4_moe_body_step(eng->v4_moe, tok, pos, eng->x_raw_buf, h);
            }
            break;
        case TRIPI_FAMILY_QWEN4:
            tripi_eng_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
            tripi_v4_q4_body_step(eng->v4_q4, tok, pos, h, NULL);
            break;
        case TRIPI_FAMILY_GPTOSS:
            tripi_eng_apply_phase_threads(eng, TRIPI_PHASE_DECODE);
            (void)tripi_v4_gptoss_step(eng->v4_gptoss, tok, pos, h, 0, 0, NULL);
            break;
        case TRIPI_FAMILY_GEMMA4: {
            eng_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
            if (!eng->gemma4_runner || !eng->logits_buf) {
                eng->last_error = TRIPI_OPS_ERR_BACKEND;
                return TRIPI_OPS_ERR_BACKEND;
            }
            int32_t dummy = -1;
            int grc = tripi_gemma4_step(eng->gemma4_runner, tok, false, NULL, eng->logits_buf, &dummy);
            if (grc != 0) {
                eng_clear_logits_on_err(eng, eng->logits_buf);
                eng_g4_inval_cache(eng, TRIPI_G4_INVAL_ERROR);
                eng->last_error = grc;
                return grc;
            }
            eng_g4_stamp_cache(eng, -1, eng_g4_live_pos(eng));
            break;
        }
        case TRIPI_FAMILY_FLUNG:
        case TRIPI_FAMILY_PIXELLM:
            eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
            return TRIPI_OPS_ERR_UNSUPPORTED;
        case TRIPI_FAMILY_NEMOTRON_H:
            return tripi_eng_nh_ops_body_step(eng, tok, pos, h);
    }
    return tripi_eng_check_backend_err(eng);
}

int32_t tripi_engine_step(TriPiEngine *eng, int32_t tok, int pos, float *out_h) {
    int32_t nt = -1;
    if (tripi_engine_step_ex(eng, tok, pos, out_h, &nt) != 0) return -1;
    return nt;
}

int tripi_engine_save_live_slot(TriPiEngine *eng, int slot_id, int n_pos) {
    if (!eng || eng->info.has_loopres || slot_id < 0 || n_pos < 0) return -1;
    if (eng->ops) {
        return tripi_ops_save_live_slot(eng->ops, eng->ops_ctx, slot_id, n_pos);
    }
    tripi_eng_bind_ctx(eng);
    if (eng->info.family == TRIPI_FAMILY_QWEN4) {
        return tripi_v4_q4_slot_save(eng->v4_q4, slot_id, n_pos, eng->h_nextn_buf);
    }
    if (eng->info.family == TRIPI_FAMILY_MOE) {
        return tripi_v4_moe_slot_save(eng->v4_moe, slot_id, n_pos);
    }
    if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        eng_g4_inval_cache(eng, TRIPI_G4_INVAL_SLOT_CHANGE);
        return tripi_gemma4_slot_save_live(eng->gemma4_runner, slot_id);
    }
    return -1;
}

int tripi_engine_head_batch_argmax(TriPiEngine *eng, const float *h_rows, int M_tok, int32_t *out_ids) {
    if (!eng || !h_rows || M_tok <= 0 || !out_ids) return -1;
    if (eng->ops) {
        return tripi_ops_head_batch_argmax(eng->ops, eng->ops_ctx, h_rows, M_tok, out_ids);
    }
    tripi_eng_bind_ctx(eng);
    if (eng->info.family == TRIPI_FAMILY_QWEN4) {
        tripi_v4_q4_head_batch_argmax(eng->v4_q4, h_rows, M_tok, out_ids);
        return 0;
    }
    if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        eng_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
        return tripi_gemma4_head_batch_argmax(eng->gemma4_runner, h_rows, M_tok, out_ids);
    }
    if (eng->info.family == TRIPI_FAMILY_MOE) {
        if (eng_gpu_head_enabled_for(eng, TRIPI_PHASE_DECODE)) {
            const int H = eng->info.H;
            int done = 0;
            while (done < M_tok) {
                int chunk = M_tok - done;
                if (chunk > 8) chunk = 8;
                tripi_eng_run_moe_head_batch(eng, h_rows + (size_t)done * (size_t)H, chunk, out_ids + done);
                done += chunk;
            }
            return 0;
        }
        tripi_v4_moe_head_batch_argmax(eng->v4_moe, h_rows, M_tok, out_ids);
        return 0;
    }
    return -1;
}

/* Reconciled strict total order shared with csrc/tripi_sampler.c via tripi_sampler_cand_worse():
 * +Inf (id asc) > finite descending (id asc on exact tie, +0.0 == -0.0) > -Inf (id asc) > NaN (id asc). */
static void eng_topk_sort_desc(int32_t *ids, float *vals, int n) {
    for (int i = 1; i < n; i++) {
        int32_t id = ids[i];
        float   v  = vals[i];
        int j = i - 1;
        while (j >= 0 && tripi_sampler_cand_worse(vals[j], ids[j], v, id)) {
            vals[j + 1] = vals[j];
            ids[j + 1]  = ids[j];
            j--;
        }
        vals[j + 1] = v;
        ids[j + 1]  = id;
    }
}

/* Extract exact top-k (sorted desc by tripi_sampler_cand_worse) from a full FP32 logits row after
 * applying repeat_penalty on up to 64 unique recent_ids, matching tripi_engine_sample() bit-for-bit. */
static void eng_extract_topk_from_logits(float *logits, int V, TriPiHeadTopkReq *req) {
    if (!req) return;
    req->n_out = 0;
    if (!logits || V <= 0 || !req->out_ids || !req->out_vals || req->top_k <= 0) return;

    if (isfinite(req->repeat_penalty) && req->repeat_penalty > 1.0001f &&
        req->recent_ids && req->n_recent > 0) {
        int start = (req->n_recent > 64) ? (req->n_recent - 64) : 0;
        int32_t seen[64];
        int n_seen = 0;
        for (int i = start; i < req->n_recent; i++) {
            int32_t tid = req->recent_ids[i];
            if (tid < 0 || tid >= V) continue;
            bool dup = false;
            for (int j = 0; j < n_seen; j++) { if (seen[j] == tid) { dup = true; break; } }
            if (dup) continue;
            seen[n_seen++] = tid;
            float v = logits[tid];
            if (!isnan(v)) {
                logits[tid] = (v > 0.0f) ? (v / req->repeat_penalty)
                                         : (v * req->repeat_penalty);
            }
        }
    }
    int k_want = (req->top_k < V) ? req->top_k : V;
    int n_out = 0;
    for (int v = 0; v < V; v++) {
        float val = logits[v];
        if (n_out < k_want) {
            req->out_ids[n_out]  = v;
            req->out_vals[n_out] = val;
            n_out++;
            if (n_out == k_want) eng_topk_sort_desc(req->out_ids, req->out_vals, n_out);
        } else if (tripi_sampler_cand_worse(req->out_vals[k_want - 1], req->out_ids[k_want - 1], val, v)) {
            int j = k_want - 1;
            while (j > 0 && tripi_sampler_cand_worse(req->out_vals[j - 1], req->out_ids[j - 1], val, v)) {
                req->out_vals[j] = req->out_vals[j - 1];
                req->out_ids[j]  = req->out_ids[j - 1];
                j--;
            }
            req->out_vals[j] = val;
            req->out_ids[j]  = v;
        }
    }
    if (n_out < k_want) eng_topk_sort_desc(req->out_ids, req->out_vals, n_out);
    req->n_out = n_out;
}

int tripi_engine_head_batch_topk(TriPiEngine *eng, const float *h_rows, int M_tok,
                                 TriPiHeadTopkReq *reqs) {
    if (!eng || M_tok <= 0 || !reqs) return TRIPI_OPS_ERR_INVAL;
    for (int m = 0; m < M_tok; m++) reqs[m].n_out = 0;
    if (!h_rows && eng->info.family != TRIPI_FAMILY_PIXELLM) {
        eng->last_error = TRIPI_OPS_ERR_INVAL;
        return TRIPI_OPS_ERR_INVAL;
    }

    if (!eng->ops && eng->info.family == TRIPI_FAMILY_FLUNG) {
        eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
        return TRIPI_OPS_ERR_UNSUPPORTED;
    }

    if (!eng->ops && eng->info.family == TRIPI_FAMILY_PIXELLM) {
        if (M_tok != 1 || !eng->pixel_model || !eng->pixel_state ||
            !eng->logits_buf || eng->info.vocab != TRIPI_PIXEL_VOCAB_SIZE) {
            eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
            return TRIPI_OPS_ERR_UNSUPPORTED;
        }
        TriPiHeadTopkReq *req = &reqs[0];
        if (!req->out_ids || !req->out_vals || req->top_k < 1 || req->top_k > 256) return 0;
        int lrc = tripi_engine_logits(eng, NULL, eng->logits_buf);
        if (lrc != 0) {
            req->n_out = 0;
            return lrc;
        }
        eng_extract_topk_from_logits(eng->logits_buf, TRIPI_PIXEL_VOCAB_SIZE, req);
        return 0;
    }

    if (eng->ops && !eng->ops->logits) {
        eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
        return TRIPI_OPS_ERR_UNSUPPORTED;
    }

    tripi_eng_bind_ctx(eng);

    if (!eng->ops && eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        eng_g4_inval_cache(eng, TRIPI_G4_INVAL_NON_LOGITS);
        if (tripi_gemma4_has_fused_topk(eng->gemma4_runner)) {
            TriPiG4Topk g4_stack[64];
            TriPiG4Topk *g4_heap = NULL;
            TriPiG4Topk *g4_reqs = g4_stack;
            if (M_tok > 64) {
                g4_heap = (TriPiG4Topk *)calloc((size_t)M_tok, sizeof(TriPiG4Topk));
                if (!g4_heap) {
                    eng->last_error = TRIPI_OPS_ERR_NO_MEMORY;
                    return TRIPI_OPS_ERR_NO_MEMORY;
                }
                g4_reqs = g4_heap;
            } else {
                memset(g4_stack, 0, (size_t)M_tok * sizeof(TriPiG4Topk));
            }
            for (int m = 0; m < M_tok; m++) {
                g4_reqs[m].top_k          = reqs[m].top_k;
                g4_reqs[m].repeat_penalty = reqs[m].repeat_penalty;
                g4_reqs[m].recent_ids     = reqs[m].recent_ids;
                g4_reqs[m].n_recent       = reqs[m].n_recent;
                g4_reqs[m].out_ids        = reqs[m].out_ids;
                g4_reqs[m].out_vals       = reqs[m].out_vals;
                g4_reqs[m].n_out          = 0;
            }
            int rc = tripi_gemma4_head_batch_topk(eng->gemma4_runner, h_rows, M_tok, g4_reqs);
            if (rc != 0) {
                for (int m = 0; m < M_tok; m++) reqs[m].n_out = 0;
                eng->last_error = rc;
                free(g4_heap);
                return rc;
            }
            for (int m = 0; m < M_tok; m++) reqs[m].n_out = g4_reqs[m].n_out;
            free(g4_heap);
            return 0;
        }
    }

    const int H = eng->info.H;
    const int V = eng->info.vocab;
    if (V <= 0 || !eng->logits_buf) {
        eng->last_error = TRIPI_OPS_ERR_BACKEND;
        return TRIPI_OPS_ERR_BACKEND;
    }
    for (int m = 0; m < M_tok; m++) {
        TriPiHeadTopkReq *req = &reqs[m];
        req->n_out = 0;
        if (!req->out_ids || !req->out_vals || req->top_k < 1 || req->top_k > 256) continue;
        int lrc = tripi_engine_logits(eng, h_rows + (size_t)m * (size_t)H, eng->logits_buf);
        if (lrc != 0) {
            for (int k = 0; k < M_tok; k++) reqs[k].n_out = 0;
            eng->last_error = lrc;
            return lrc;
        }
        eng_extract_topk_from_logits(eng->logits_buf, V, req);
    }
    return 0;
}

int tripi_engine_batch_forward(TriPiEngine *eng, int B, const int *slot_ids, const int *pos0s,
                               const int *lens, const int32_t *flat_ids, int is_verify,
                               int32_t *out_argmax_opt, float *out_h_final_opt) {
    if (!eng || !eng->info.can_batch || B <= 0 || !slot_ids || !pos0s || !lens || !flat_ids) return -1;
    if (eng->ops) {
        return tripi_ops_batch_forward(eng->ops, eng->ops_ctx, B, slot_ids, pos0s, lens,
                                       flat_ids, is_verify, out_argmax_opt, out_h_final_opt);
    }
    tripi_eng_bind_ctx(eng);
    if (eng->info.family == TRIPI_FAMILY_QWEN4) {
        int q4_total_n = 0;
        for (int b = 0; b < B; b++) {
            if (lens[b] <= 0) return -1;
            q4_total_n += lens[b];
        }
        TriPiExecPhase bphase = (!is_verify && q4_total_n > B) ? TRIPI_PHASE_PREFILL : TRIPI_PHASE_DECODE;
        tripi_eng_apply_phase_threads(eng, bphase);
        return tripi_v4_q4_batch_forward(eng->v4_q4, B, slot_ids, pos0s, lens, flat_ids, is_verify,
                                         out_argmax_opt, out_h_final_opt, NULL);
    }
    if (eng->info.family == TRIPI_FAMILY_GEMMA4 && eng->gemma4_runner) {
        eng_g4_inval_cache(eng, TRIPI_G4_INVAL_SLOT_CHANGE);
        return tripi_gemma4_batch_forward(eng->gemma4_runner, B, slot_ids, pos0s, lens, flat_ids,
                                          is_verify, out_argmax_opt, out_h_final_opt);
    }
    if (eng->info.family != TRIPI_FAMILY_MOE) return -1;

    int total_n = 0;
    for (int b = 0; b < B; b++) {
        if (lens[b] <= 0) return -1;
        total_n += lens[b];
    }
    const bool use_gpu_head = (out_argmax_opt != NULL && eng_gpu_head_enabled_for(eng, TRIPI_PHASE_DECODE));
    float *h_tmp = NULL;
    float *h_dst = out_h_final_opt;
    if (use_gpu_head && !h_dst) {
        if (total_n <= 17 && eng->spec_hall) {
            h_dst = eng->spec_hall;
        } else {
            h_tmp = (float *)tripi_eng_aligned64_alloc((size_t)total_n * (size_t)eng->info.H * sizeof(float));
            if (!h_tmp) return -1;
            h_dst = h_tmp;
        }
    }

    int rc = -1;
    bool ran_npu = false;
    if (eng->info.NE == 0 && !eng_moe_mkkv_cpu_required(eng) &&
        (eng->dense27b_runner || (total_n >= 2 && tripi_eng_try_lazy_dense27b_init(eng))) &&
        !tripi_dense27b_is_quarantined(eng->dense27b_runner) &&
        !(total_n == 1 && tripi_dense27b_uses_cpu_m1(eng->dense27b_runner)) &&
        tripi_dense27b_pick_verify_geom(eng->dense27b_runner, total_n) > 0) {
        tripi_eng_sync_dense27b_phase_threads(eng);
        rc = tripi_dense27b_batch_forward(
            eng->dense27b_runner, B, slot_ids, pos0s, lens, flat_ids, is_verify,
            use_gpu_head ? 1 : 0, h_dst, use_gpu_head ? NULL : out_argmax_opt);
        if (rc == 0) {
            ran_npu = true;
        } else {
            eng->run_npu_fallbacks++;
        }
    }
    if (!ran_npu) {
        TriPiExecPhase bphase = (!is_verify && total_n > B) ? TRIPI_PHASE_PREFILL : TRIPI_PHASE_DECODE;
        tripi_eng_apply_phase_threads(eng, bphase);
        if (use_gpu_head && !is_verify && total_n > B) {
            rc = tripi_v4_moe_batch_forward(eng->v4_moe, B, slot_ids, pos0s, lens, flat_ids, is_verify,
                                            out_argmax_opt, out_h_final_opt);
            free(h_tmp);
            return rc;
        }
        rc = tripi_v4_moe_batch_forward(
            eng->v4_moe, B, slot_ids, pos0s, lens, flat_ids, is_verify,
            use_gpu_head ? NULL : out_argmax_opt, h_dst);
    }
    if (rc == 0 && use_gpu_head) {
        rc = tripi_engine_head_batch_argmax(eng, h_dst, total_n, out_argmax_opt);
    }
    free(h_tmp);
    return rc;
}

int tripi_engine_batch_mtp_draft(TriPiEngine *eng, int B, const int *slot_ids, const float *last_h,
                                 const int32_t *last_toks, int k, int32_t *out_drafts, int *out_n_drafts) {
    if (!eng || B <= 0 || !slot_ids || !last_h || !last_toks || k <= 0 || !out_drafts || !out_n_drafts) return -1;
    for (int b = 0; b < B; b++) out_n_drafts[b] = 0;
    if (eng->ops) {
        return tripi_ops_batch_mtp_draft(eng->ops, eng->ops_ctx, B, slot_ids, last_h,
                                         last_toks, k, out_drafts, out_n_drafts);
    }
    tripi_eng_bind_ctx(eng);
    if (!eng->info.has_mtp) return 0;
    if (eng->info.family != TRIPI_FAMILY_MOE) return 0;

    const int H = eng->info.H;
    float *h_cur = eng->spec_h2;
    float *h_nxt = eng->spec_h3;
    if (!h_cur || !h_nxt) return -1;
    tripi_eng_apply_phase_threads(eng, TRIPI_PHASE_DECODE);

    for (int b = 0; b < B; b++) {
        memcpy(h_cur, last_h + (size_t)b * (size_t)H, (size_t)H * sizeof(float));
        int32_t tok = last_toks[b];
        int nd = 0;
        for (int j = 0; j < k; j++) {
            int32_t d = tripi_v4_moe_mtp_step(eng->v4_moe, &tok, h_cur, 1, j, 1, h_nxt);
            if (d < 0 || d >= eng->info.vocab) break;
            out_drafts[(size_t)b * (size_t)k + (size_t)nd] = d;
            nd++;
            tok = d;
            memcpy(h_cur, h_nxt, (size_t)H * sizeof(float));
        }
        out_n_drafts[b] = nd;
    }
    return 0;
}

int tripi_engine_logits(TriPiEngine *eng, const float *h, float *out_logits) {
    if (!eng || !out_logits) return TRIPI_OPS_ERR_INVAL;
    if (eng->ops) {
        int orc = tripi_ops_logits(eng->ops, eng->ops_ctx, h, out_logits);
        if (orc != 0) {
            eng_clear_logits_on_err(eng, out_logits);
            eng->last_error = orc;
        }
        return orc;
    }
    if (!h && eng->info.family != TRIPI_FAMILY_PIXELLM && eng->info.family != TRIPI_FAMILY_GEMMA4) {
        eng_clear_logits_on_err(eng, out_logits);
        eng->last_error = TRIPI_OPS_ERR_INVAL;
        return TRIPI_OPS_ERR_INVAL;
    }
    tripi_eng_bind_ctx(eng);
    tripi_eng_clear_backend_err(eng);
    switch (eng->info.family) {
        case TRIPI_FAMILY_DENSE:
            tripi_v4_dense_logits(eng->v4_dense, h, out_logits);
            break;
        case TRIPI_FAMILY_MOE:
            tripi_v4_moe_logits(eng->v4_moe, h, out_logits);
            break;
        case TRIPI_FAMILY_QWEN4:
            tripi_v4_q4_logits(eng->v4_q4, h, out_logits);
            break;
        case TRIPI_FAMILY_GPTOSS:
            tripi_v4_gptoss_logits(eng->v4_gptoss, h, out_logits);
            break;
        case TRIPI_FAMILY_GEMMA4: {
            /* Single-stream Gemma-4 prefill/step never writes eng->h_buf: only reuse cached
             * eng->logits_buf when (slot_id, pos, seq_gen) identity validates cleanly.
             * Explicit batch hidden rows (h != NULL && h != eng->h_buf) project directly. */
            bool is_live_buf = (h == NULL || h == eng->h_buf);
            if (is_live_buf) {
                int32_t live_pos = eng_g4_live_pos(eng);
                bool id_ok = eng->gemma4_logits_ready && eng->logits_buf != NULL &&
                             (!tripi_g4_logits_cache_validate_eng ||
                              tripi_g4_logits_cache_validate_eng(eng, -1, live_pos, h));
                if (!id_ok) {
                    eng_clear_logits_on_err(eng, out_logits);
                    eng->last_error = TRIPI_OPS_ERR_BACKEND;
                    return TRIPI_OPS_ERR_BACKEND;
                }
                if (out_logits != eng->logits_buf && eng->info.vocab > 0) {
                    memcpy(out_logits, eng->logits_buf, (size_t)eng->info.vocab * sizeof(float));
                }
                return 0;
            }
            if (!eng->gemma4_runner) {
                eng_clear_logits_on_err(eng, out_logits);
                eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
                return TRIPI_OPS_ERR_UNSUPPORTED;
            }
            int grc = tripi_gemma4_logits_row(eng->gemma4_runner, h, out_logits);
            if (grc != 0) {
                eng_clear_logits_on_err(eng, out_logits);
                eng->last_error = grc;
            }
            return grc;
        }
        case TRIPI_FAMILY_PIXELLM: {
            if (!eng->pixel_model || !eng->pixel_state ||
                eng->info.vocab != TRIPI_PIXEL_VOCAB_SIZE) {
                eng_clear_logits_on_err(eng, out_logits);
                eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
                return TRIPI_OPS_ERR_UNSUPPORTED;
            }
            int prc = tripi_pixel_extract_logits_257
                    ? tripi_pixel_extract_logits_257(eng->pixel_model, eng->pixel_state,
                                                     true, out_logits, NULL)
                    : tripi_pixel_logits(eng->pixel_model, eng->pixel_state, out_logits);
            if (prc != 0) {
                eng_clear_logits_on_err(eng, out_logits);
                eng->last_error = TRIPI_OPS_ERR_BACKEND;
                return TRIPI_OPS_ERR_BACKEND;
            }
            return 0;
        }
        case TRIPI_FAMILY_FLUNG:
            eng_clear_logits_on_err(eng, out_logits);
            eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
            return TRIPI_OPS_ERR_UNSUPPORTED;
        case TRIPI_FAMILY_NEMOTRON_H: {
            int nrc = tripi_eng_nh_ops_logits(eng, h, out_logits);
            if (nrc != 0) {
                eng_clear_logits_on_err(eng, out_logits);
                eng->last_error = nrc;
            }
            return nrc;
        }
        default:
            eng_clear_logits_on_err(eng, out_logits);
            eng->last_error = TRIPI_OPS_ERR_UNSUPPORTED;
            return TRIPI_OPS_ERR_UNSUPPORTED;
    }
    int berr = tripi_eng_check_backend_err(eng);
    if (berr != 0) {
        eng_clear_logits_on_err(eng, out_logits);
        return berr;
    }
    return 0;
}

int tripi_engine_checkpoint_save(TriPiEngine *eng, int slot_id, void *buf, size_t cap, size_t *out_len) {
    if (!eng || slot_id < 0 || !out_len) return TRIPI_OPS_ERR_INVAL;
    if (eng->ops) {
        return tripi_ops_checkpoint_save(eng->ops, eng->ops_ctx, slot_id, buf, cap, out_len);
    }
    return TRIPI_OPS_ERR_UNSUPPORTED;
}

int tripi_engine_checkpoint_load(TriPiEngine *eng, int slot_id, const void *buf, size_t len) {
    if (!eng || slot_id < 0 || (!buf && len > 0)) return TRIPI_OPS_ERR_INVAL;
    if (eng->ops) {
        return tripi_ops_checkpoint_load(eng->ops, eng->ops_ctx, slot_id, buf, len);
    }
    return TRIPI_OPS_ERR_UNSUPPORTED;
}

void tripi_engine_spec_gate_stats(const TriPiEngine *eng, TriPiSpecGateStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!eng) return;
    out->passes           = eng->spec_gate.passes;
    out->committed        = eng->spec_gate.committed;
    out->skipped_steps    = eng->spec_gate.skipped_steps;
    out->reprobes         = eng->spec_gate.reprobes;
    out->off_events       = eng->spec_gate.off_events;
    out->last_ratio_x1000 = eng->spec_gate.last_ratio_x1000;
}
