/*
 * tripi_server_models.c - Server-Only Model-Scoped Runtime Bundle, Resolution,
 *                         Lease Lifetime Enforcement, Detached Disconnect Drain,
 *                         Non-Forcing Configured-vs-Loaded Snapshots, and H3
 *                         Per-Model Metrics Sync (Wave 5 Task S5).
 */
#define _GNU_SOURCE

#include "tripi_server_models.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_hash.h"
#include "tripi_time.h"

/* ============================================================================
 * Internal Constants & Helpers (Zero abort()/exit())
 * ============================================================================ */

typedef struct {
    TriPiDeviceLease lease;
    uint64_t         fallback_id;
    uint32_t         domains;
    size_t           entry_index;
    bool             uses_real_lease;
} SMDeviceHandle;

/* Value-only per-slot metadata snapshot (ZERO borrowed pointers into TriPiModelRuntime!). */
typedef struct {
    bool            loaded_once;
    TriPiEngineInfo info;
    char            active_template[64];
    char            digest[65];
    uint64_t        model_file_bytes;
    double          load_ms;
    int64_t         load_duration_ns;
    bool            has_vision;
    TriPiMmInfo     mm_info;
    bool            has_tools;
    bool            is_image_gen;
    bool            supports_embeddings;
    bool            supports_mkkv;
    bool            supports_mkkv_kv_min_pos;
    bool            supports_mkkv_attn_sculpt;
    bool            supports_detect;
    bool            supports_rerank;
    bool            embed_is_bidirectional;
    int32_t         embed_dim;
    char            resolved_cfg_json[1024];

    /* Live/cached scheduler & queue gauges */
    uint64_t        kv_bytes;
    int             effective_batch_cap;
    int             compat_batch_cap;
    int             active_requests;
    int             queued_requests;
    int             queue_capacity;
    int             max_observed_batch;
    int             spec_k_current;
    uint64_t        batched_steps;
    uint64_t        batched_tokens;
    uint64_t        single_to_batch_migrations;
    uint64_t        mixed_prefill_decode_steps;
    uint64_t        meminfo_reads;
    uint64_t        meminfo_cache_hits;
    int             prefix_entries;
    int             prefix_pinned;
    uint64_t        disk_ckpt_last_bytes;
    int             adaptive_b_enabled;
    int             adaptive_b_class;
    uint64_t        adaptive_b_switches;
    double          adaptive_b_mean_b[4];
    uint32_t        adaptive_b_samples[4];
    double          spec_gate_ratio_x1000;

    /* Monotonic per-slot rejection/timeout totals (survive unload/reload) */
    uint64_t        queue_rejections_total;
    uint64_t        queue_timeouts_total;
} SMSlotMeta;

typedef struct {
    uint64_t       reg_id;
    TriPiSchedReq *sreq;
} SMActiveReq;

typedef struct SMDetachedOp {
    TriPiModelLease      lease;
    TriPiSchedReq       *sreq;
    uint64_t             active_reg_id;
    void               (*cleanup_fn)(void *ctx);
    void                *cleanup_ctx;
    struct SMDetachedOp *next;
} SMDetachedOp;

struct TriPiServerModels {
    TriPiModelManager        *mgr;
    TriPiServerRuntimeFactory factory;
    TriPiServerModelsConfig   cfg;
    bool                      is_legacy_single;
    size_t                    n_models;
    int64_t                   created_epoch;

    /* Per-domain TriPiDeviceLeaseRegistry + per-slot live TriPiDeviceLease tracking.
     * Uses real tripi_dev_lease_* APIs whenever tripi_device_lease.c is linked, with an
     * identical 4-class per-domain fallback for partial-linkage host unit tests. */
    pthread_mutex_t           dev_mu;
    TriPiDeviceLeaseRegistry  dev_reg_owned;
    TriPiDeviceLeaseRegistry *dev_reg;
    bool                      owns_dev_reg;
    bool                      use_real_dev_lease;
    TriPiDeviceLease          slot_leases[TRIPI_CATALOG_MAX_MODELS];
    uint64_t                  fb_next_id;
    uint32_t                  fb_cpu_owners;
    uint64_t                  fb_npu_owner_id;
    uint64_t                  fb_gpu_owner_id;
    uint64_t                  fb_gpu_shared_owner_id;
    uint64_t                  fb_vpu_owner_id;
    uint32_t                  fb_quarantined_mask;

    /* Value-only per-slot metadata cache + shutdown telemetry (leaf mutex) */
    pthread_mutex_t           meta_mu;
    SMSlotMeta                slot_meta[TRIPI_CATALOG_MAX_MODELS];
    double                    shutdown_drain_seconds;

    /* Active in-flight TriPiSchedReq cancellation registry (leaf mutex) */
    pthread_mutex_t           active_mu;
    SMActiveReq              *active_reqs;
    size_t                    active_len;
    size_t                    active_cap;
    uint64_t                  next_reg_id;

    /* Detached early-disconnect operation drainer */
    pthread_mutex_t           detach_mu;
    pthread_cond_t            detach_cv;
    SMDetachedOp             *detach_head;
    SMDetachedOp             *detach_tail;
    size_t                    detach_pending;
    bool                      detach_stop;
    bool                      detach_started;
    bool                      detach_joined;
    pthread_t                 detach_thread;

    bool                      shutting_down;
};

static void sm_copy_str(char *dst, size_t dst_cap, const char *src) {
    if (!dst || dst_cap == 0u) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= dst_cap) n = dst_cap - 1u;
    if (n > 0u) memcpy(dst, src, n);
    dst[n] = '\0';
}

static void sm_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static uint64_t sm_now_mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void sm_format_utc_ts(time_t sec, long nsec, char out[36]) {
    struct tm tm_utc;
    memset(&tm_utc, 0, sizeof(tm_utc));
    gmtime_r(&sec, &tm_utc);
    unsigned yr  = (unsigned)((tm_utc.tm_year + 1900) % 10000);
    unsigned mon = (unsigned)((tm_utc.tm_mon + 1) % 100);
    unsigned day = (unsigned)(tm_utc.tm_mday % 100);
    unsigned hr  = (unsigned)(tm_utc.tm_hour % 100);
    unsigned mn  = (unsigned)(tm_utc.tm_min % 100);
    unsigned sc  = (unsigned)(tm_utc.tm_sec % 100);
    long usec = nsec / 1000L;
    if (usec < 0) usec = 0;
    if (usec > 999999L) usec = 999999L;
    snprintf(out, 36, "%04u-%02u-%02uT%02u:%02u:%02u.%06ldZ",
             yr, mon, day, hr, mn, sc, usec);
}

static void sm_now_utc_ts(char out[36]) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    sm_format_utc_ts(ts.tv_sec, ts.tv_nsec, out);
}

static size_t sm_strip_latest_len(const char *s) {
    size_t n = strlen(s);
    if (n > 7u && strcmp(s + n - 7u, ":latest") == 0) {
        return n - 7u;
    }
    return n;
}

static bool sm_ollama_id_eq(const char *req, const char *cand) {
    if (!req || !req[0] || !cand || !cand[0]) return false;
    if (strcmp(req, cand) == 0) return true;
    size_t rl = sm_strip_latest_len(req);
    size_t cl = sm_strip_latest_len(cand);
    return (rl == cl && memcmp(req, cand, rl) == 0);
}

static void sm_emit_teardown(TriPiServerModels *sm, const char *model_id,
                             TriPiTeardownEventKind ev, size_t detail_val) {
    if (sm && sm->factory.on_teardown_event) {
        sm->factory.on_teardown_event(model_id ? model_id : "", ev, detail_val, sm->factory.user);
    }
}

/* Local prefix-token cache init/destroy/stats (matches tripi_prompt.c struct layout
 * without requiring tripi_prompt.c/tripi_mm.c linkage in lightweight host unit tests). */
static void sm_prefix_cache_init(TriPiPromptPrefixCache *cache) {
    if (!cache) return;
    memset(cache, 0, sizeof(*cache));
    pthread_mutex_init(&cache->mu, NULL);
    cache->initialized = true;
}

static void sm_prefix_cache_destroy(TriPiPromptPrefixCache *cache) {
    if (!cache || !cache->initialized) return;
    pthread_mutex_lock(&cache->mu);
    for (int i = 0; i < TRIPI_PROMPT_PREFIX_CACHE_SLOTS; i++) {
        free(cache->slots[i].ids);
        cache->slots[i].ids   = NULL;
        cache->slots[i].n_ids = 0;
        cache->slots[i].valid = false;
    }
    pthread_mutex_unlock(&cache->mu);
    pthread_mutex_destroy(&cache->mu);
    cache->initialized = false;
}

static void sm_prefix_cache_stats(TriPiPromptPrefixCache *cache,
                                  uint64_t *out_hits, uint64_t *out_misses) {
    if (out_hits)   *out_hits   = 0u;
    if (out_misses) *out_misses = 0u;
    if (!cache || !cache->initialized) return;
    pthread_mutex_lock(&cache->mu);
    if (out_hits)   *out_hits   = cache->hits;
    if (out_misses) *out_misses = cache->misses;
    pthread_mutex_unlock(&cache->mu);
}

static int sm_ensure_dir(const char *path) {
    if (!path || !path[0]) return -1;
    struct stat st;
    if (stat(path, &st) == 0) {
        return S_ISDIR(st.st_mode) ? 0 : -1;
    }
    if (mkdir(path, 0700) == 0) return 0;
    if (errno == EEXIST) {
        if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) return 0;
    }
    return -1;
}

/* Namespace persistent checkpoint directory per model in multi-model catalogs
 * so two models NEVER share or collide on disk checkpoints. */
static void sm_build_namespaced_ckpt_dir(const TriPiServerModels *sm,
                                         const TriPiCatalogModelSpec *spec,
                                         char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    out[0] = '\0';
    if (!spec || !spec->checkpoint_dir || !spec->checkpoint_dir[0]) return;
    if (sm && sm->is_legacy_single) {
        snprintf(out, out_cap, "%s", spec->checkpoint_dir);
        return;
    }

    char digest[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(spec->id, strlen(spec->id), digest);

    char safe_id[64];
    size_t si = 0u;
    for (size_t i = 0u; spec->id[i] != '\0' && si + 1u < sizeof(safe_id); i++) {
        unsigned char c = (unsigned char)spec->id[i];
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_') {
            safe_id[si++] = (char)c;
        } else {
            safe_id[si++] = '_';
        }
    }
    safe_id[si] = '\0';

    size_t blen = strlen(spec->checkpoint_dir);
    while (blen > 1u && spec->checkpoint_dir[blen - 1u] == '/') blen--;
    int n = snprintf(out, out_cap, "%.*s/%s_%.8s", (int)blen, spec->checkpoint_dir, safe_id, digest);
    if (n < 0 || (size_t)n >= out_cap) {
        out[0] = '\0';
        return;
    }
    (void)sm_ensure_dir(spec->checkpoint_dir);
    (void)sm_ensure_dir(out);
}

/* ============================================================================
 * Per-Domain TriPiDeviceLease Reservation & Release (Phase 3A-3)
 * ============================================================================ */

static int sm_builtin_device_reserve_domains(TriPiServerModels *sm,
                                             const TriPiCatalogModelSpec *spec,
                                             uint32_t domains,
                                             size_t entry_index,
                                             void **out_dev_handle,
                                             uint32_t *out_granted_domains,
                                             char *err_buf, size_t err_cap) {
    if (!sm || !spec || !out_dev_handle) return TRIPI_MM_ERR_INVAL;
    *out_dev_handle = NULL;

    uint32_t req_domains = (domains & TRIPI_LEASE_DEV_ALL_MASK) | TRIPI_LEASE_DEV_CPU;
    uint32_t accel       = req_domains & TRIPI_LEASE_DEV_ACCEL_MASK;
    if (out_granted_domains) *out_granted_domains = req_domains;

    if (sm->use_real_dev_lease && sm->dev_reg) {
        /* Fail closed if the process-wide hardware quarantine latched any requested domain */
        if (accel != 0u && tripi_dev_lease_quarantined_mask) {
            uint32_t gq = tripi_dev_lease_quarantined_mask() & accel;
            if (gq != 0u) {
                char dbuf[128] = {0};
                sm_set_err(err_buf, err_cap,
                           "accelerator domain(s) [%s] quarantined for model '%s'",
                           tripi_dev_lease_domains_str
                               ? tripi_dev_lease_domains_str(gq, dbuf, sizeof(dbuf))
                               : "accel",
                           spec->id);
                return TRIPI_MM_ERR_LOAD_FAILED;
            }
        }

        TriPiDeviceLease lease;
        memset(&lease, 0, sizeof(lease));
        TriPiDevLeaseStatus lst = tripi_dev_lease_acquire_in(
            sm->dev_reg, req_domains, spec->id, &lease, err_buf, err_cap);
        if (lst != TRIPI_DEV_LEASE_OK) {
            if (lst == TRIPI_DEV_LEASE_ERR_BUSY) {
                return TRIPI_MM_ERR_DEVICE_BUSY;
            }
            return TRIPI_MM_ERR_LOAD_FAILED;
        }

        SMDeviceHandle *h = (SMDeviceHandle *)calloc(1u, sizeof(SMDeviceHandle));
        if (!h) {
            (void)tripi_dev_lease_release_in(&lease);
            sm_set_err(err_buf, err_cap, "OOM allocating device reservation handle");
            return TRIPI_MM_ERR_OOM;
        }
        h->lease           = lease;
        h->domains         = lease.domains;
        h->entry_index     = entry_index;
        h->uses_real_lease = true;

        if (entry_index < TRIPI_CATALOG_MAX_MODELS) {
            pthread_mutex_lock(&sm->dev_mu);
            sm->slot_leases[entry_index] = lease;
            pthread_mutex_unlock(&sm->dev_mu);
        }

        if (out_granted_domains) *out_granted_domains = lease.domains;
        *out_dev_handle = h;
        return TRIPI_MM_OK;
    }

    /* Partial-linkage fallback: identical 4-class per-domain ownership */
    pthread_mutex_lock(&sm->dev_mu);
    if (accel != 0u && (sm->fb_quarantined_mask & accel) != 0u) {
        pthread_mutex_unlock(&sm->dev_mu);
        sm_set_err(err_buf, err_cap, "accelerator domain for model '%s' is quarantined", spec->id);
        return TRIPI_MM_ERR_LOAD_FAILED;
    }
    bool conflict = false;
    if ((accel & TRIPI_LEASE_DEV_CLASS_NPU_MASK) != 0u && sm->fb_npu_owner_id != 0ULL) conflict = true;
    if ((accel & TRIPI_LEASE_DEV_CLASS_GPU_MASK) != 0u && sm->fb_gpu_owner_id != 0ULL) conflict = true;
    if ((accel & TRIPI_LEASE_DEV_CLASS_SHARED_BANK_MASK) != 0u && sm->fb_gpu_shared_owner_id != 0ULL) conflict = true;
    if ((accel & TRIPI_LEASE_DEV_CLASS_VPU_MASK) != 0u && sm->fb_vpu_owner_id != 0ULL) conflict = true;
    if (conflict) {
        pthread_mutex_unlock(&sm->dev_mu);
        sm_set_err(err_buf, err_cap, "accelerator domain busy (owned by another resident model) for '%s'", spec->id);
        return TRIPI_MM_ERR_DEVICE_BUSY;
    }

    SMDeviceHandle *h = (SMDeviceHandle *)calloc(1u, sizeof(SMDeviceHandle));
    if (!h) {
        pthread_mutex_unlock(&sm->dev_mu);
        sm_set_err(err_buf, err_cap, "OOM allocating device reservation handle");
        return TRIPI_MM_ERR_OOM;
    }
    uint64_t fid = ++sm->fb_next_id;
    if (fid == 0ULL) fid = ++sm->fb_next_id;
    h->fallback_id     = fid;
    h->domains         = req_domains;
    h->entry_index     = entry_index;
    h->uses_real_lease = false;

    if (accel != 0u) {
        if ((accel & TRIPI_LEASE_DEV_CLASS_NPU_MASK) != 0u)         sm->fb_npu_owner_id        = fid;
        if ((accel & TRIPI_LEASE_DEV_CLASS_GPU_MASK) != 0u)         sm->fb_gpu_owner_id        = fid;
        if ((accel & TRIPI_LEASE_DEV_CLASS_SHARED_BANK_MASK) != 0u) sm->fb_gpu_shared_owner_id = fid;
        if ((accel & TRIPI_LEASE_DEV_CLASS_VPU_MASK) != 0u)         sm->fb_vpu_owner_id        = fid;
    } else {
        sm->fb_cpu_owners++;
    }
    pthread_mutex_unlock(&sm->dev_mu);

    if (out_granted_domains) *out_granted_domains = req_domains;
    *out_dev_handle = h;
    return TRIPI_MM_OK;
}

static void sm_builtin_device_release(TriPiServerModels *sm, void *dev_handle) {
    if (!sm || !dev_handle) return;
    SMDeviceHandle *h = (SMDeviceHandle *)dev_handle;
    if (h->uses_real_lease) {
        uint64_t lid = h->lease.id;
        if (tripi_dev_lease_release_in) {
            (void)tripi_dev_lease_release_in(&h->lease);
        }
        if (h->entry_index < TRIPI_CATALOG_MAX_MODELS) {
            pthread_mutex_lock(&sm->dev_mu);
            if (sm->slot_leases[h->entry_index].id == lid) {
                memset(&sm->slot_leases[h->entry_index], 0, sizeof(TriPiDeviceLease));
            }
            pthread_mutex_unlock(&sm->dev_mu);
        }
        free(h);
        return;
    }

    pthread_mutex_lock(&sm->dev_mu);
    uint32_t accel = h->domains & TRIPI_LEASE_DEV_ACCEL_MASK;
    if (accel != 0u) {
        if (sm->fb_npu_owner_id        == h->fallback_id) sm->fb_npu_owner_id        = 0ULL;
        if (sm->fb_gpu_owner_id        == h->fallback_id) sm->fb_gpu_owner_id        = 0ULL;
        if (sm->fb_gpu_shared_owner_id == h->fallback_id) sm->fb_gpu_shared_owner_id = 0ULL;
        if (sm->fb_vpu_owner_id        == h->fallback_id) sm->fb_vpu_owner_id        = 0ULL;
    } else if (sm->fb_cpu_owners > 0u) {
        sm->fb_cpu_owners--;
    }
    pthread_mutex_unlock(&sm->dev_mu);
    free(h);
}

/* ============================================================================
 * TriPiModelManager Backend Hooks (Invoked Strictly OUTSIDE mgr->mu)
 * ============================================================================ */

static size_t sm_find_spec_index(const TriPiServerModels *sm, const TriPiCatalogModelSpec *spec) {
    if (!sm || !sm->mgr || !spec || !spec->id) return SIZE_MAX;
    size_t idx = 0u;
    if (tripi_model_manager_spec_find(sm->mgr, spec->id, &idx) != NULL) {
        return idx;
    }
    return SIZE_MAX;
}

static uint32_t sm_mm_resolve_domains(const TriPiCatalogModelSpec *spec, void *user) {
    TriPiServerModels *sm = (TriPiServerModels *)user;
    if (!spec) return TRIPI_LEASE_DEV_CPU;
    if (sm && sm->factory.resolve_domains) {
        uint32_t d = sm->factory.resolve_domains(spec, sm->factory.user);
        return (d & TRIPI_LEASE_DEV_ALL_MASK) | TRIPI_LEASE_DEV_CPU;
    }
    return tripi_model_spec_default_domains(spec);
}

static int sm_mm_probe_ram(const TriPiCatalogModelSpec *spec, void *user,
                           TriPiModelMemEstimate *out_est, char *err_buf, size_t err_cap) {
    TriPiServerModels *sm = (TriPiServerModels *)user;
    if (!sm || !spec || !out_est) return TRIPI_MM_ERR_INVAL;
    if (sm->factory.probe_ram) {
        return sm->factory.probe_ram(spec, out_est, err_buf, err_cap, sm->factory.user);
    }
    /* Default estimate: model_resident_bytes already pre-filled by TriPiModelManager. */
    return 0;
}

static int sm_mm_device_reserve_domains(const TriPiCatalogModelSpec *spec,
                                        uint32_t domains,
                                        void *user,
                                        void **out_dev_handle,
                                        uint32_t *out_granted_domains,
                                        char *err_buf, size_t err_cap) {
    TriPiServerModels *sm = (TriPiServerModels *)user;
    if (!sm || !spec || !out_dev_handle) return TRIPI_MM_ERR_INVAL;
    if (sm->factory.device_reserve) {
        int rc = sm->factory.device_reserve(spec, out_dev_handle, err_buf, err_cap, sm->factory.user);
        if (rc == 0 && out_granted_domains) {
            *out_granted_domains = (domains & TRIPI_LEASE_DEV_ALL_MASK) | TRIPI_LEASE_DEV_CPU;
        }
        return rc;
    }
    size_t idx = sm_find_spec_index(sm, spec);
    return sm_builtin_device_reserve_domains(sm, spec, domains, idx,
                                             out_dev_handle, out_granted_domains,
                                             err_buf, err_cap);
}

static void sm_mm_device_release(const TriPiCatalogModelSpec *spec, void *dev_handle, void *user) {
    TriPiServerModels *sm = (TriPiServerModels *)user;
    if (!sm) return;
    if (sm->factory.device_release) {
        sm->factory.device_release(spec, dev_handle, sm->factory.user);
    } else {
        sm_builtin_device_release(sm, dev_handle);
    }
    sm_emit_teardown(sm, spec ? spec->id : "", TRIPI_TEARDOWN_DEVICE_RELEASE, 0u);
}

static void sm_teardown_runtime(TriPiServerModels *sm,
                                const TriPiCatalogModelSpec *spec,
                                TriPiModelRuntime *rt) {
    if (!rt) return;
    const char *mid = (spec && spec->id) ? spec->id : rt->model_id;

    /* Zero live gauges in value-only metadata cache while keeping monotonic totals */
    if (sm && rt->entry_index < TRIPI_CATALOG_MAX_MODELS) {
        pthread_mutex_lock(&sm->meta_mu);
        SMSlotMeta *m = &sm->slot_meta[rt->entry_index];
        m->kv_bytes        = 0u;
        m->active_requests = 0;
        m->queued_requests = 0;
        pthread_mutex_unlock(&sm->meta_mu);
    }

    /* 1. Stop & join scheduler strictly BEFORE MKKV destroy and BEFORE engine destroy! */
    if (rt->sched) {
        sm_emit_teardown(sm, mid, TRIPI_TEARDOWN_SCHED_STOP, 0u);
        tripi_scheduler_stop(rt->sched);
        tripi_scheduler_destroy(rt->sched);
        rt->sched = NULL;
        sm_emit_teardown(sm, mid, TRIPI_TEARDOWN_SCHED_DESTROY, 0u);
    }

    /* 2. Explicitly verify/drain ALL MKKV page refs BEFORE tripi_mkkv_cache_destroy()! */
    if (rt->mkkv_cache) {
        size_t rem = tripi_mkkv_cache_active_refs(rt->mkkv_cache);
        if (rem > 0u) {
            /* Bounded wait for any asynchronous release finishing its lease handoff */
            uint64_t dl_ns = sm_now_mono_ns() + 500000000ULL;
            while (rem > 0u && sm_now_mono_ns() < dl_ns) {
                struct timespec ts = { 0, 1000000L }; /* 1 ms */
                nanosleep(&ts, NULL);
                rem = tripi_mkkv_cache_active_refs(rt->mkkv_cache);
            }
        }
        sm_emit_teardown(sm, mid, TRIPI_TEARDOWN_MKKV_REFS_DRAINED, rem);
        (void)tripi_mkkv_cache_clear(rt->mkkv_cache);
        tripi_mkkv_cache_destroy(rt->mkkv_cache);
        rt->mkkv_cache = NULL;
        sm_emit_teardown(sm, mid, TRIPI_TEARDOWN_MKKV_DESTROY, 0u);
    }

    /* 3. Destroy model-scoped prefix-token cache */
    sm_prefix_cache_destroy(&rt->prefix_cache);
    sm_emit_teardown(sm, mid, TRIPI_TEARDOWN_PREFIX_DESTROY, 0u);

    /* 4. Close auxiliary non-engine dependents (det, mm, embed_static, image, owned_tok) */
    if (sm && sm->factory.destroy_aux) {
        sm->factory.destroy_aux(spec, rt, sm->factory.user);
    }
    sm_emit_teardown(sm, mid, TRIPI_TEARDOWN_AUX_DESTROY, 0u);

    /* 5. Destroy engine LAST (strictly AFTER scheduler joined and all dependents closed!) */
    if (rt->eng && sm && sm->factory.destroy_engine) {
        sm->factory.destroy_engine(spec, rt, sm->factory.user);
    }
    rt->eng = NULL;
    sm_emit_teardown(sm, mid, TRIPI_TEARDOWN_ENGINE_DESTROY, 0u);

    /* 6. Destroy model-specific mutexes and free runtime bundle */
    if (rt->mutexes_inited) {
        pthread_mutex_destroy(&rt->image_mu);
        pthread_mutex_destroy(&rt->mm_mu);
        pthread_mutex_destroy(&rt->stat_mu);
        rt->mutexes_inited = false;
    }
    free(rt);
}

static void sm_publish_slot_meta_from_rt(TriPiServerModels *sm,
                                         size_t entry_index,
                                         const TriPiModelRuntime *rt) {
    if (!sm || !rt || entry_index >= TRIPI_CATALOG_MAX_MODELS) return;

    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (rt->sched) {
        tripi_scheduler_stats(rt->sched, &sst);
    }

    pthread_mutex_lock(&sm->meta_mu);
    SMSlotMeta *m = &sm->slot_meta[entry_index];
    m->loaded_once         = true;
    m->info                = rt->info;
    snprintf(m->active_template, sizeof(m->active_template), "%s", rt->active_template);
    snprintf(m->digest, sizeof(m->digest), "%s", rt->digest);
    m->model_file_bytes    = rt->model_file_bytes;
    m->load_ms             = rt->load_ms;
    m->load_duration_ns    = rt->load_duration_ns;
    m->has_vision          = (rt->mm != NULL);
    m->mm_info             = rt->mm_info;
    m->has_tools           = (!rt->is_anima && !rt->is_ideogram4 &&
                              rt->role != TRIPI_MODEL_ROLE_EMBED_STATIC &&
                              rt->role != TRIPI_MODEL_ROLE_EMBED &&
                              rt->role != TRIPI_MODEL_ROLE_RERANK &&
                              rt->info.family != TRIPI_FAMILY_PIXELLM);
    m->is_image_gen        = (rt->is_anima || rt->is_ideogram4 || rt->role == TRIPI_MODEL_ROLE_IMAGE);
    m->supports_embeddings = (rt->role == TRIPI_MODEL_ROLE_EMBED_STATIC && rt->embed_static != NULL) ||
                             (rt->role == TRIPI_MODEL_ROLE_EMBED &&
                              (rt->embed_owner != NULL || rt->embed_ctx != NULL ||
                               rt->bert_enc != NULL || rt->supports_embed_contextual));
    m->supports_rerank     = (rt->role == TRIPI_MODEL_ROLE_RERANK &&
                              (rt->reranker != NULL || rt->supports_rerank));
    m->embed_is_bidirectional = rt->embed_is_bidirectional || (rt->bert_enc != NULL);
    m->embed_dim           = (rt->embed_dim > 0)
                           ? rt->embed_dim
                           : ((rt->role == TRIPI_MODEL_ROLE_EMBED ||
                               rt->role == TRIPI_MODEL_ROLE_EMBED_STATIC)
                                  ? rt->info.H : 0);
    m->supports_mkkv       = (rt->supports_mkkv && rt->mkkv_cache != NULL);
    m->supports_mkkv_kv_min_pos = rt->eng ? tripi_engine_has_kv_min_pos(rt->eng) : false;
    m->supports_mkkv_attn_sculpt = rt->eng ? tripi_engine_has_mkkv_attn_sculpt(rt->eng) : false;
    m->supports_detect     = (rt->det != NULL || rt->supports_detect);
    m->kv_bytes            = rt->info.kv_bytes;
    m->effective_batch_cap = sst.effective_batch_cap;
    m->compat_batch_cap    = sst.compat_batch_cap;
    m->active_requests     = sst.active_requests;
    m->queued_requests     = sst.queued_requests;
    m->queue_capacity      = (sst.max_queued_cap > 0) ? sst.max_queued_cap : rt->max_queued;
    m->max_observed_batch  = sst.max_observed_batch;
    m->spec_k_current      = sst.spec_k_current;
    m->batched_steps       = sst.batched_steps;
    m->batched_tokens      = sst.batched_tokens;
    m->single_to_batch_migrations = sst.single_to_batch_migrations;
    m->mixed_prefill_decode_steps = sst.mixed_prefill_decode_steps;
    m->meminfo_reads       = sst.meminfo_reads;
    m->meminfo_cache_hits  = sst.meminfo_cache_hits;
    m->prefix_entries      = sst.prefix_entries;
    m->prefix_pinned       = sst.prefix_pinned;
    m->disk_ckpt_last_bytes = sst.disk_ckpt_last_bytes;
    m->adaptive_b_enabled  = sst.adaptive_b_enabled;
    m->adaptive_b_class    = sst.adaptive_b_class;
    m->adaptive_b_switches = sst.adaptive_b_switches;
    for (int i = 0; i < 4; i++) {
        m->adaptive_b_mean_b[i]  = sst.mean_b_class[i];
        m->adaptive_b_samples[i] = sst.samples_class[i];
    }
    pthread_mutex_unlock(&sm->meta_mu);
}

static void *sm_mm_load_with_domains(const TriPiCatalogModelSpec *spec,
                                     void *dev_handle,
                                     uint32_t effective_domains,
                                     void *user,
                                     uint64_t *out_actual_bytes,
                                     char *err_buf, size_t err_cap) {
    TriPiServerModels *sm = (TriPiServerModels *)user;
    if (!sm || !spec || !sm->factory.load_backend) {
        sm_set_err(err_buf, err_cap, "invalid server model factory configuration");
        return NULL;
    }

    TriPiModelRuntime *rt = (TriPiModelRuntime *)calloc(1u, sizeof(TriPiModelRuntime));
    if (!rt) {
        sm_set_err(err_buf, err_cap, "OOM allocating TriPiModelRuntime for '%s'", spec->id);
        return NULL;
    }

    size_t idx = sm_find_spec_index(sm, spec);
    rt->entry_index      = idx;
    rt->reserved_domains = (effective_domains & TRIPI_LEASE_DEV_ALL_MASK) | TRIPI_LEASE_DEV_CPU;
    snprintf(rt->model_id, sizeof(rt->model_id), "%s", spec->id);
    snprintf(rt->model_namespace, sizeof(rt->model_namespace), "%s", spec->id);
    if (spec->model_path) {
        snprintf(rt->model_path, sizeof(rt->model_path), "%s", spec->model_path);
        struct stat st_m;
        if (stat(spec->model_path, &st_m) == 0 && st_m.st_size > 0) {
            rt->model_file_bytes = (uint64_t)st_m.st_size;
        }
    }
    if (spec->template_name && spec->template_name[0]) {
        snprintf(rt->tmpl_override, sizeof(rt->tmpl_override), "%s", spec->template_name);
    }
    rt->role                  = spec->role;
    rt->device_policy         = spec->device_policy;
    if (spec->role == TRIPI_MODEL_ROLE_EMBED_STATIC ||
        spec->role == TRIPI_MODEL_ROLE_EMBED ||
        spec->role == TRIPI_MODEL_ROLE_RERANK) {
        rt->skip_default_sched = true;
    }
    rt->tool_parser           = sm->cfg.default_tool_parser;
    rt->max_batch             = spec->max_batch;
    rt->max_queued            = spec->max_queued;
    rt->max_queued_per_tenant = spec->max_queued_per_tenant;
    rt->queue_timeout_ms      = spec->queue_timeout_ms;

    /* Populate model-specific generation defaults from catalog spec */
    tripi_gen_params_default(&rt->default_gp);
    rt->default_gp.mtp_policy     = TRIPI_POLICY_AUTO;
    rt->default_gp.max_new        = spec->default_max_tokens;
    rt->default_gp.temperature    = spec->default_temperature;
    rt->default_gp.top_k          = spec->default_top_k;
    rt->default_gp.top_p          = spec->default_top_p;
    rt->default_gp.repeat_penalty = spec->default_repeat_penalty;

    /* Namespace persistent checkpoint dir & adapter digest per model */
    sm_build_namespaced_ckpt_dir(sm, spec, rt->checkpoint_dir, sizeof(rt->checkpoint_dir));
    if (spec->lora_path && spec->lora_path[0]) {
        tripi_sha256_bytes_hex(spec->lora_path, strlen(spec->lora_path), rt->adapter_digest);
    }

    pthread_mutex_init(&rt->stat_mu, NULL);
    pthread_mutex_init(&rt->mm_mu, NULL);
    pthread_mutex_init(&rt->image_mu, NULL);
    rt->mutexes_inited = true;
    sm_prefix_cache_init(&rt->prefix_cache);

    double t0 = tripi_mono_sec();
    uint64_t actual_bytes = 0u;
    if (sm->factory.load_backend(spec, dev_handle, rt, &actual_bytes,
                                 err_buf, err_cap, sm->factory.user) != 0) {
        sm_teardown_runtime(sm, spec, rt);
        return NULL;
    }
    double load_s = tripi_mono_sec() - t0;
    if (load_s < 0.0) load_s = 0.0;
    if (rt->load_ms <= 0.0) {
        rt->load_ms = (rt->info.load_s > 0.0) ? (rt->info.load_s * 1e3) : (load_s * 1e3);
    }
    if (rt->load_duration_ns <= 0) {
        rt->load_duration_ns = (int64_t)(rt->load_ms * 1e6);
    }

    if (!rt->active_template[0]) {
        const char *at = rt->tmpl_override[0]
                       ? rt->tmpl_override
                       : (rt->info.default_template[0]
                              ? rt->info.default_template
                              : (rt->info.arch[0] ? rt->info.arch : tripi_model_role_name(rt->role)));
        snprintf(rt->active_template, sizeof(rt->active_template), "%s", at);
    }
    if (!rt->digest[0]) {
        if (rt->info.model_fp[0]) {
            snprintf(rt->digest, sizeof(rt->digest), "%s", rt->info.model_fp);
        } else {
            tripi_sha256_bytes_hex(rt->model_id, strlen(rt->model_id), rt->digest);
        }
    }

    /* Auto-enable model-scoped MKKV cache on Gemma-4 or Muse Glimmer (or when factory set supports_mkkv) */
    if (tripi_engine_info_supports_mkkv(&rt->info)) {
        rt->supports_mkkv = true;
    }
    if (rt->supports_mkkv && !rt->mkkv_cache) {
        size_t mb = sm->cfg.mkkv_max_bytes ? sm->cfg.mkkv_max_bytes : TRIPI_MKKV_CACHE_DEFAULT_MAX_BYTES;
        if (sm->cfg.mkkv_max_bytes == 0u) {
            size_t env_blob_cap = 0u;
            if (tripi_mkkv_resolve_max_blob_bytes(&env_blob_cap, NULL, 0u) == 0 && env_blob_cap > mb) {
                mb = env_blob_cap;
            }
        }
        size_t me = sm->cfg.mkkv_max_entries ? sm->cfg.mkkv_max_entries : TRIPI_MKKV_CACHE_DEFAULT_MAX_ENTRIES;
        rt->mkkv_cache = tripi_mkkv_cache_create(mb, me);
        if (!rt->mkkv_cache) {
            sm_set_err(err_buf, err_cap, "OOM creating MKKV cache for model '%s'", spec->id);
            sm_teardown_runtime(sm, spec, rt);
            return NULL;
        }
        const char *bind_fp = rt->model_id;
        if (tripi_engine_info_is_muse_mkkv(&rt->info) && rt->info.model_fp[0] &&
            tripi_mkkv_cache_model_fp_valid(rt->info.model_fp)) {
            bind_fp = rt->info.model_fp;
        }
        if (tripi_mkkv_cache_model_fp_valid(bind_fp)) {
            (void)tripi_mkkv_cache_set_model(rt->mkkv_cache, bind_fp, NULL);
        }
    }

    /* Create model-scoped TriPiScheduler if factory provided an engine and didn't opt out */
    if (rt->eng && !rt->sched && !rt->skip_default_sched) {
        TriPiSchedulerConfig scfg;
        tripi_scheduler_config_default(&scfg);
        scfg.max_batch             = spec->max_batch;
        scfg.max_queued            = spec->max_queued;
        scfg.max_queued_per_tenant = spec->max_queued_per_tenant;
        scfg.queue_timeout_ms      = spec->queue_timeout_ms;
        scfg.checkpoint_dir        = rt->checkpoint_dir[0] ? rt->checkpoint_dir : NULL;
        if (sm->factory.customize_sched_cfg) {
            sm->factory.customize_sched_cfg(spec, &scfg, sm->factory.user);
        }
        char serr[256] = {0};
        if (tripi_scheduler_config_validate(&scfg, serr, sizeof(serr)) != 0) {
            sm_set_err(err_buf, err_cap, "invalid scheduler config for model '%s': %s",
                       spec->id, serr[0] ? serr : "validation failed");
            sm_teardown_runtime(sm, spec, rt);
            return NULL;
        }
        rt->sched = tripi_scheduler_create(rt->eng, &scfg);
        if (!rt->sched) {
            sm_set_err(err_buf, err_cap, "failed to create scheduler for model '%s'", spec->id);
            sm_teardown_runtime(sm, spec, rt);
            return NULL;
        }
    }

    if (actual_bytes == 0u) {
        actual_bytes = spec->resident_bytes + rt->info.kv_bytes;
    }
    rt->observed_bytes = actual_bytes;
    if (out_actual_bytes) *out_actual_bytes = actual_bytes;

    sm_publish_slot_meta_from_rt(sm, idx, rt);
    return rt;
}

static void sm_mm_destroy(const TriPiCatalogModelSpec *spec, void *runtime, void *user) {
    TriPiServerModels *sm = (TriPiServerModels *)user;
    sm_teardown_runtime(sm, spec, (TriPiModelRuntime *)runtime);
}

/* ============================================================================
 * Detached Early-Disconnect Operation Drainer Thread
 * ============================================================================ */

static void sm_finish_detached_node(TriPiServerModels *sm, SMDetachedOp *op) {
    if (!op) return;
    if (op->sreq) {
        (void)tripi_sched_req_wait_done(op->sreq, NULL, NULL, NULL);
        if (op->active_reg_id != 0u) {
            tripi_server_models_unregister_active_req(sm, op->active_reg_id);
        }
        tripi_sched_req_release(op->sreq);
        op->sreq = NULL;
    } else if (op->active_reg_id != 0u) {
        tripi_server_models_unregister_active_req(sm, op->active_reg_id);
    }
    if (op->cleanup_fn) {
        op->cleanup_fn(op->cleanup_ctx);
        op->cleanup_fn  = NULL;
        op->cleanup_ctx = NULL;
    }
    if (op->lease.active) {
        (void)tripi_server_models_release_lease(sm, &op->lease);
    }
    free(op);
}

static void *sm_detach_worker_fn(void *arg) {
    TriPiServerModels *sm = (TriPiServerModels *)arg;
    for (;;) {
        pthread_mutex_lock(&sm->detach_mu);
        while (!sm->detach_head && !sm->detach_stop) {
            pthread_cond_wait(&sm->detach_cv, &sm->detach_mu);
        }
        SMDetachedOp *op = sm->detach_head;
        if (op) {
            sm->detach_head = op->next;
            if (!sm->detach_head) sm->detach_tail = NULL;
        } else if (sm->detach_stop) {
            pthread_mutex_unlock(&sm->detach_mu);
            break;
        }
        pthread_mutex_unlock(&sm->detach_mu);

        if (op) {
            sm_finish_detached_node(sm, op);
            pthread_mutex_lock(&sm->detach_mu);
            if (sm->detach_pending > 0u) sm->detach_pending--;
            pthread_cond_broadcast(&sm->detach_cv);
            pthread_mutex_unlock(&sm->detach_mu);
        }
    }
    return NULL;
}

/* ============================================================================
 * Lifecycle & Accessors
 * ============================================================================ */

void tripi_server_models_config_default(TriPiServerModelsConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    tripi_model_manager_config_default(&cfg->mgr_cfg);
    cfg->mkkv_max_bytes          = 0u; /* 0 = default 512 MiB, scaling with MONGRELKV_MAX_BLOB_BYTES */
    cfg->mkkv_max_entries        = TRIPI_MKKV_CACHE_DEFAULT_MAX_ENTRIES;
    cfg->acquire_wait_timeout_ms = 0u;
    cfg->default_tool_parser     = TRIPI_TOOL_PARSER_AUTO;
    cfg->legacy_has_detect_heads = false;
}

TriPiServerModels *tripi_server_models_create(const TriPiModelCatalog *catalog,
                                              const TriPiServerRuntimeFactory *factory,
                                              const TriPiServerModelsConfig *cfg,
                                              char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!catalog || catalog->n_models == 0u || !factory || !factory->load_backend) {
        sm_set_err(err_buf, err_cap, "invalid catalog or factory for tripi_server_models_create");
        return NULL;
    }

    TriPiServerModels *sm = (TriPiServerModels *)calloc(1u, sizeof(TriPiServerModels));
    if (!sm) {
        sm_set_err(err_buf, err_cap, "OOM allocating TriPiServerModels");
        return NULL;
    }

    sm->factory          = *factory;
    sm->is_legacy_single = catalog->is_legacy_single;
    sm->n_models         = catalog->n_models;
    sm->created_epoch    = (int64_t)time(NULL);
    if (cfg) {
        sm->cfg = *cfg;
    } else {
        tripi_server_models_config_default(&sm->cfg);
    }

    pthread_mutex_init(&sm->dev_mu, NULL);
    pthread_mutex_init(&sm->meta_mu, NULL);
    pthread_mutex_init(&sm->active_mu, NULL);
    pthread_mutex_init(&sm->detach_mu, NULL);
    pthread_cond_init(&sm->detach_cv, NULL);

    if (tripi_dev_lease_registry_init && tripi_dev_lease_registry_destroy &&
        tripi_dev_lease_acquire_in && tripi_dev_lease_release_in) {
        if (sm->cfg.dev_lease_registry) {
            sm->dev_reg            = sm->cfg.dev_lease_registry;
            sm->owns_dev_reg       = false;
            sm->use_real_dev_lease = true;
        } else if (tripi_dev_lease_registry_init(&sm->dev_reg_owned) == TRIPI_DEV_LEASE_OK) {
            sm->dev_reg            = &sm->dev_reg_owned;
            sm->owns_dev_reg       = true;
            sm->use_real_dev_lease = true;
        }
    }

    /* Pre-populate configured-only value metadata from catalog specs (no lazy loads!) */
    for (size_t i = 0u; i < catalog->n_models && i < TRIPI_CATALOG_MAX_MODELS; i++) {
        const TriPiCatalogModelSpec *sp = &catalog->models[i];
        SMSlotMeta *m = &sm->slot_meta[i];
        m->info.tmax        = sp->tmax;
        m->queue_capacity   = sp->max_queued;
        m->is_image_gen     = (sp->role == TRIPI_MODEL_ROLE_IMAGE);
        m->supports_embeddings = (sp->role == TRIPI_MODEL_ROLE_EMBED_STATIC ||
                                  sp->role == TRIPI_MODEL_ROLE_EMBED);
        m->supports_rerank  = (sp->role == TRIPI_MODEL_ROLE_RERANK);
        m->supports_detect  = (sp->role == TRIPI_MODEL_ROLE_DETECT) ||
                              (sm->is_legacy_single && sm->cfg.legacy_has_detect_heads);
        m->has_vision       = (sp->mmproj_path != NULL && sp->mmproj_path[0] != '\0') ||
                              (sp->role == TRIPI_MODEL_ROLE_VISION);
        m->has_tools        = (sp->role == TRIPI_MODEL_ROLE_CHAT || sp->role == TRIPI_MODEL_ROLE_VISION);
        if (sp->template_name && sp->template_name[0]) {
            snprintf(m->active_template, sizeof(m->active_template), "%s", sp->template_name);
        }
        if (sp->model_path && sp->model_path[0]) {
            struct stat st_m;
            if (stat(sp->model_path, &st_m) == 0 && st_m.st_size > 0) {
                m->model_file_bytes = (uint64_t)st_m.st_size;
            }
        }
        tripi_sha256_bytes_hex(sp->id, strlen(sp->id), m->digest);
        snprintf(m->resolved_cfg_json, sizeof(m->resolved_cfg_json), "{}");
    }

    TriPiModelRuntimeOps mm_ops;
    memset(&mm_ops, 0, sizeof(mm_ops));
    mm_ops.load_with_domains      = sm_mm_load_with_domains;
    mm_ops.destroy                = sm_mm_destroy;
    mm_ops.probe_ram              = sm_mm_probe_ram;
    mm_ops.resolve_domains        = sm_mm_resolve_domains;
    mm_ops.device_reserve_domains = sm_mm_device_reserve_domains;
    mm_ops.device_release         = sm_mm_device_release;
    mm_ops.user                   = sm;

    sm->mgr = tripi_model_manager_create(catalog, &mm_ops, &sm->cfg.mgr_cfg, err_buf, err_cap);
    if (!sm->mgr) {
        if (sm->owns_dev_reg && tripi_dev_lease_registry_destroy) {
            tripi_dev_lease_registry_destroy(&sm->dev_reg_owned);
        }
        pthread_cond_destroy(&sm->detach_cv);
        pthread_mutex_destroy(&sm->detach_mu);
        pthread_mutex_destroy(&sm->active_mu);
        pthread_mutex_destroy(&sm->meta_mu);
        pthread_mutex_destroy(&sm->dev_mu);
        free(sm);
        return NULL;
    }

    if (pthread_create(&sm->detach_thread, NULL, sm_detach_worker_fn, sm) == 0) {
        sm->detach_started = true;
    }

    return sm;
}

TriPiModelMgrStatus tripi_server_models_preload(TriPiServerModels *sm,
                                                char *err_buf, size_t err_cap) {
    if (!sm || !sm->mgr) {
        sm_set_err(err_buf, err_cap, "null server models manager");
        return TRIPI_MM_ERR_INVAL;
    }
    return tripi_model_manager_preload_all(sm->mgr, err_buf, err_cap);
}

TriPiModelMgrStatus tripi_server_models_shutdown(TriPiServerModels *sm,
                                                 int32_t drain_timeout_ms) {
    if (!sm) return TRIPI_MM_ERR_INVAL;

    /* 1. Cancel any remaining active requests and drain ALL detached early-disconnect ops
     *    so their model leases are released BEFORE shutting down TriPiModelManager! */
    tripi_server_models_cancel_all_active(sm, "shutdown");

    pthread_mutex_lock(&sm->detach_mu);
    sm->shutting_down = true;
    sm->detach_stop   = true;
    pthread_cond_broadcast(&sm->detach_cv);
    bool need_join = (sm->detach_started && !sm->detach_joined);
    pthread_mutex_unlock(&sm->detach_mu);

    if (need_join) {
        (void)pthread_join(sm->detach_thread, NULL);
        pthread_mutex_lock(&sm->detach_mu);
        sm->detach_joined = true;
        pthread_mutex_unlock(&sm->detach_mu);
    }

    /* Drain any residual nodes if thread never started */
    for (;;) {
        pthread_mutex_lock(&sm->detach_mu);
        SMDetachedOp *op = sm->detach_head;
        if (op) {
            sm->detach_head = op->next;
            if (!sm->detach_head) sm->detach_tail = NULL;
        }
        pthread_mutex_unlock(&sm->detach_mu);
        if (!op) break;
        sm_finish_detached_node(sm, op);
        pthread_mutex_lock(&sm->detach_mu);
        if (sm->detach_pending > 0u) sm->detach_pending--;
        pthread_mutex_unlock(&sm->detach_mu);
    }

    /* 2. Shutdown S4 manager (joins reaper, drains leases, destroys every runtime in reverse order) */
    if (sm->mgr) {
        return tripi_model_manager_shutdown(sm->mgr, drain_timeout_ms);
    }
    return TRIPI_MM_OK;
}

void tripi_server_models_destroy(TriPiServerModels *sm) {
    if (!sm) return;
    (void)tripi_server_models_shutdown(sm, -1);
    if (sm->mgr) {
        tripi_model_manager_destroy(sm->mgr);
        sm->mgr = NULL;
    }
    if (sm->owns_dev_reg && tripi_dev_lease_registry_destroy) {
        tripi_dev_lease_registry_destroy(&sm->dev_reg_owned);
        sm->owns_dev_reg = false;
    }
    sm->dev_reg = NULL;
    free(sm->active_reqs);
    sm->active_reqs = NULL;
    sm->active_len  = 0u;
    sm->active_cap  = 0u;

    pthread_cond_destroy(&sm->detach_cv);
    pthread_mutex_destroy(&sm->detach_mu);
    pthread_mutex_destroy(&sm->active_mu);
    pthread_mutex_destroy(&sm->meta_mu);
    pthread_mutex_destroy(&sm->dev_mu);
    free(sm);
}

TriPiModelManager *tripi_server_models_manager(TriPiServerModels *sm) {
    return sm ? sm->mgr : NULL;
}

TriPiDeviceLeaseRegistry *tripi_server_models_device_registry(TriPiServerModels *sm) {
    return (sm && sm->use_real_dev_lease) ? sm->dev_reg : NULL;
}

bool tripi_server_models_is_legacy_single(const TriPiServerModels *sm) {
    return sm ? sm->is_legacy_single : false;
}

size_t tripi_server_models_count(const TriPiServerModels *sm) {
    return (sm && sm->mgr) ? tripi_model_manager_model_count(sm->mgr) : 0u;
}

void tripi_server_models_set_shutdown_drain_seconds(TriPiServerModels *sm, double seconds) {
    if (!sm) return;
    if (!isfinite(seconds) || seconds < 0.0) seconds = 0.0;
    pthread_mutex_lock(&sm->meta_mu);
    sm->shutdown_drain_seconds = seconds;
    pthread_mutex_unlock(&sm->meta_mu);
}

double tripi_server_models_shutdown_drain_seconds(TriPiServerModels *sm) {
    if (!sm) return 0.0;
    pthread_mutex_lock(&sm->meta_mu);
    double v = sm->shutdown_drain_seconds;
    pthread_mutex_unlock(&sm->meta_mu);
    return v;
}

void tripi_server_models_register_all_metrics(TriPiServerModels *sm, TriPiMetrics *metrics) {
    if (!sm || !sm->mgr || !metrics) return;
    size_t n = tripi_model_manager_model_count(sm->mgr);
    for (size_t i = 0u; i < n && i < TRIPI_CATALOG_MAX_MODELS; i++) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        if (sp && sp->id && sp->id[0]) {
            (void)tripi_metrics_register_model(metrics, sp->id);
        }
    }
}

/* ============================================================================
 * Model Resolution, Role Compatibility & Generation-Checked Leasing
 * ============================================================================ */

const char *tripi_server_models_status_name(TriPiServerModelsStatus st) {
    switch (st) {
        case TRIPI_SRV_MODELS_OK:               return "ok";
        case TRIPI_SRV_MODELS_ERR_INVALID:      return "invalid_request";
        case TRIPI_SRV_MODELS_ERR_AMBIGUOUS:    return "ambiguous_model";
        case TRIPI_SRV_MODELS_ERR_INCOMPATIBLE: return "incompatible_model_role";
        case TRIPI_SRV_MODELS_ERR_NOT_FOUND:    return "model_not_found";
        case TRIPI_SRV_MODELS_ERR_UNAVAILABLE:  return "model_unavailable";
        case TRIPI_SRV_MODELS_ERR_LOAD_FAILED:  return "model_load_failed";
    }
    return "unknown";
}

int tripi_server_models_status_http(TriPiServerModelsStatus st) {
    switch (st) {
        case TRIPI_SRV_MODELS_OK:               return 200;
        case TRIPI_SRV_MODELS_ERR_INVALID:      return 400;
        case TRIPI_SRV_MODELS_ERR_AMBIGUOUS:    return 400;
        case TRIPI_SRV_MODELS_ERR_INCOMPATIBLE: return 400;
        case TRIPI_SRV_MODELS_ERR_NOT_FOUND:    return 404;
        case TRIPI_SRV_MODELS_ERR_UNAVAILABLE:  return 503;
        case TRIPI_SRV_MODELS_ERR_LOAD_FAILED:  return 500;
    }
    return 500;
}

const char *tripi_server_models_role_name(TriPiModelRole role) {
    return tripi_model_role_name(role);
}

int tripi_server_models_role_parse(const char *s, TriPiModelRole *out) {
    return tripi_model_role_parse(s, out);
}

bool tripi_server_models_role_compatible(TriPiModelRole role,
                                         TriPiServerOpKind op,
                                         bool legacy_has_detect) {
    switch (op) {
        case TRIPI_SRV_OP_ANY:
            return true;
        case TRIPI_SRV_OP_CHAT:
            return (role == TRIPI_MODEL_ROLE_CHAT || role == TRIPI_MODEL_ROLE_VISION);
        case TRIPI_SRV_OP_COMPLETION:
            return (role == TRIPI_MODEL_ROLE_COMPLETION ||
                    role == TRIPI_MODEL_ROLE_CHAT ||
                    role == TRIPI_MODEL_ROLE_VISION);
        case TRIPI_SRV_OP_EMBED:
            /* V1/V2/V3 invariant: generative & rerank models NEVER serve embeddings (400). */
            return (role == TRIPI_MODEL_ROLE_EMBED_STATIC ||
                    role == TRIPI_MODEL_ROLE_EMBED);
        case TRIPI_SRV_OP_RERANK:
            /* V4 invariant: embedding-only & generative models NEVER substitute for rerankers (400). */
            return (role == TRIPI_MODEL_ROLE_RERANK);
        case TRIPI_SRV_OP_IMAGE:
            return (role == TRIPI_MODEL_ROLE_IMAGE);
        case TRIPI_SRV_OP_DETECT:
            return (role == TRIPI_MODEL_ROLE_DETECT) ||
                   (legacy_has_detect && (role == TRIPI_MODEL_ROLE_CHAT || role == TRIPI_MODEL_ROLE_COMPLETION));
        case TRIPI_SRV_OP_MKKV:
            return (role == TRIPI_MODEL_ROLE_CHAT ||
                    role == TRIPI_MODEL_ROLE_COMPLETION ||
                    role == TRIPI_MODEL_ROLE_VISION);
        case TRIPI_SRV_OP_RECALL:
            return (role == TRIPI_MODEL_ROLE_CHAT ||
                    role == TRIPI_MODEL_ROLE_COMPLETION ||
                    role == TRIPI_MODEL_ROLE_VISION);
    }
    return false;
}

static bool sm_find_entry_index(const TriPiServerModels *sm,
                                const char *id_or_alias,
                                bool ollama_tag_match,
                                size_t *out_idx,
                                bool *out_ambiguous) {
    if (out_ambiguous) *out_ambiguous = false;
    if (!sm || !sm->mgr || !id_or_alias || !id_or_alias[0]) return false;

    /* 1. Exact canonical ID or registered alias match */
    size_t idx = 0u;
    if (tripi_model_manager_spec_find(sm->mgr, id_or_alias, &idx) != NULL) {
        if (out_idx) *out_idx = idx;
        return true;
    }
    if (!ollama_tag_match) return false;

    /* 2. Ollama :latest tag-normalized lookup (reject if ambiguous across entries) */
    size_t n = tripi_model_manager_model_count(sm->mgr);
    size_t matched = 0u;
    size_t hit_idx = 0u;
    for (size_t i = 0u; i < n; i++) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        if (!sp) continue;
        bool eq = sm_ollama_id_eq(id_or_alias, sp->id);
        for (size_t a = 0u; !eq && a < sp->n_aliases; a++) {
            if (sm_ollama_id_eq(id_or_alias, sp->aliases[a])) eq = true;
        }
        if (eq) {
            matched++;
            hit_idx = i;
        }
    }
    if (matched == 1u) {
        if (out_idx) *out_idx = hit_idx;
        return true;
    }
    if (matched > 1u && out_ambiguous) {
        *out_ambiguous = true;
    }
    return false;
}

static const char *sm_incompat_msg(TriPiServerOpKind op) {
    switch (op) {
        case TRIPI_SRV_OP_EMBED:      return "this model does not support embeddings";
        case TRIPI_SRV_OP_RERANK:     return "selected model does not support reranking";
        case TRIPI_SRV_OP_IMAGE:      return "selected model does not support /v1/images/generations";
        case TRIPI_SRV_OP_DETECT:     return "selected model does not support /v1/detect";
        case TRIPI_SRV_OP_MKKV:       return "selected model does not support MKKV pages";
        case TRIPI_SRV_OP_CHAT:       return "selected model does not support chat generation";
        case TRIPI_SRV_OP_COMPLETION: return "selected model does not support text generation";
        default:                      return "selected model role is incompatible with this operation";
    }
}

TriPiServerModelsStatus tripi_server_models_resolve_index(
    const TriPiServerModels *sm,
    const char *requested_model,
    TriPiServerOpKind op,
    bool ollama_tag_match,
    size_t *out_index,
    int *out_http_status,
    char *err_buf, size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_http_status) *out_http_status = 500;
    if (!sm || !sm->mgr || !out_index) {
        if (out_http_status) *out_http_status = 400;
        sm_set_err(err_buf, err_cap, "invalid model resolver arguments");
        return TRIPI_SRV_MODELS_ERR_INVALID;
    }

    bool legacy_det = (sm->is_legacy_single && sm->cfg.legacy_has_detect_heads);

    /* Explicit model requested */
    if (requested_model && requested_model[0] != '\0') {
        size_t idx = 0u;
        bool ambig = false;
        if (!sm_find_entry_index(sm, requested_model, ollama_tag_match, &idx, &ambig)) {
            if (ambig) {
                if (out_http_status) *out_http_status = 400;
                sm_set_err(err_buf, err_cap, "ambiguous model identifier \"%s\"", requested_model);
                return TRIPI_SRV_MODELS_ERR_AMBIGUOUS;
            }
            if (out_http_status) *out_http_status = 404;
            sm_set_err(err_buf, err_cap, "model \"%s\" not found", requested_model);
            return TRIPI_SRV_MODELS_ERR_NOT_FOUND;
        }
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, idx);
        if (!sp || !tripi_server_models_role_compatible(sp->role, op, legacy_det)) {
            if (out_http_status) *out_http_status = 400;
            sm_set_err(err_buf, err_cap, "%s", sm_incompat_msg(op));
            return TRIPI_SRV_MODELS_ERR_INCOMPATIBLE;
        }
        *out_index = idx;
        if (out_http_status) *out_http_status = 200;
        return TRIPI_SRV_MODELS_OK;
    }

    /* Model omitted: valid ONLY when there is a sole compatible default! */
    size_t n = tripi_model_manager_model_count(sm->mgr);
    size_t compat_count = 0u;
    size_t sole_idx = 0u;
    for (size_t i = 0u; i < n; i++) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        if (sp && tripi_server_models_role_compatible(sp->role, op, legacy_det)) {
            compat_count++;
            sole_idx = i;
        }
    }

    if (compat_count == 1u) {
        *out_index = sole_idx;
        if (out_http_status) *out_http_status = 200;
        return TRIPI_SRV_MODELS_OK;
    }
    if (compat_count > 1u) {
        if (out_http_status) *out_http_status = 400;
        sm_set_err(err_buf, err_cap,
                   "model parameter is required: %zu compatible models are configured",
                   compat_count);
        return TRIPI_SRV_MODELS_ERR_AMBIGUOUS;
    }

    /* Zero compatible models configured */
    if (out_http_status) *out_http_status = 400;
    sm_set_err(err_buf, err_cap, "%s", sm_incompat_msg(op));
    return TRIPI_SRV_MODELS_ERR_INCOMPATIBLE;
}

static TriPiServerModelsStatus sm_map_mm_status(TriPiModelMgrStatus mst, int *out_http_status) {
    switch (mst) {
        case TRIPI_MM_OK:
            if (out_http_status) *out_http_status = 200;
            return TRIPI_SRV_MODELS_OK;
        case TRIPI_MM_ERR_NOT_FOUND:
            if (out_http_status) *out_http_status = 404;
            return TRIPI_SRV_MODELS_ERR_NOT_FOUND;
        case TRIPI_MM_ERR_CAPACITY:
        case TRIPI_MM_ERR_DEVICE_BUSY:
        case TRIPI_MM_ERR_DRAINING:
        case TRIPI_MM_ERR_TIMEOUT:
        case TRIPI_MM_ERR_BUSY:
        case TRIPI_MM_ERR_SHUTDOWN:
            if (out_http_status) *out_http_status = 503;
            return TRIPI_SRV_MODELS_ERR_UNAVAILABLE;
        case TRIPI_MM_ERR_LOAD_FAILED:
        case TRIPI_MM_ERR_OOM:
        case TRIPI_MM_ERR_FAULTED:
            if (out_http_status) *out_http_status = 500;
            return TRIPI_SRV_MODELS_ERR_LOAD_FAILED;
        default:
            if (out_http_status) *out_http_status = 400;
            return TRIPI_SRV_MODELS_ERR_INVALID;
    }
}

TriPiServerModelsStatus tripi_server_models_resolve_and_acquire(
    TriPiServerModels *sm,
    const char *requested_model,
    TriPiServerOpKind op,
    bool ollama_tag_match,
    TriPiModelLease *out_lease,
    int *out_http_status,
    char *err_buf, size_t err_cap
) {
    if (out_lease) memset(out_lease, 0, sizeof(*out_lease));
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_http_status) *out_http_status = 500;

    if (!sm || !sm->mgr || !out_lease) {
        if (out_http_status) *out_http_status = 400;
        sm_set_err(err_buf, err_cap, "invalid arguments to resolve_and_acquire");
        return TRIPI_SRV_MODELS_ERR_INVALID;
    }

    size_t idx = 0u;
    TriPiServerModelsStatus rst = tripi_server_models_resolve_index(
        sm, requested_model, op, ollama_tag_match, &idx, out_http_status, err_buf, err_cap);
    if (rst != TRIPI_SRV_MODELS_OK) {
        return rst;
    }

    TriPiModelMgrStatus mst = tripi_model_manager_acquire_index(
        sm->mgr, idx, sm->cfg.acquire_wait_timeout_ms, out_lease, err_buf, err_cap);
    if (mst != TRIPI_MM_OK) {
        return sm_map_mm_status(mst, out_http_status);
    }

    if (out_http_status) *out_http_status = 200;
    return TRIPI_SRV_MODELS_OK;
}

size_t tripi_server_models_count_by_role(const TriPiServerModels *sm, TriPiModelRole role) {
    if (!sm || !sm->mgr) return 0u;
    size_t n = tripi_model_manager_model_count(sm->mgr);
    size_t cnt = 0u;
    for (size_t i = 0u; i < n; i++) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        if (sp && sp->role == role) cnt++;
    }
    return cnt;
}

size_t tripi_server_models_list_by_role(const TriPiServerModels *sm,
                                        TriPiModelRole role,
                                        TriPiServerRoleMeta *out,
                                        size_t cap) {
    if (!sm || !sm->mgr) return 0u;
    TriPiModelSnapshot snaps[TRIPI_CATALOG_MAX_MODELS];
    size_t n = tripi_model_manager_snapshot_all(sm->mgr, snaps, TRIPI_CATALOG_MAX_MODELS);
    if (n > TRIPI_CATALOG_MAX_MODELS) n = TRIPI_CATALOG_MAX_MODELS;

    SMSlotMeta meta_copy[TRIPI_CATALOG_MAX_MODELS];
    pthread_mutex_lock((pthread_mutex_t *)&sm->meta_mu);
    memcpy(meta_copy, sm->slot_meta, n * sizeof(SMSlotMeta));
    pthread_mutex_unlock((pthread_mutex_t *)&sm->meta_mu);

    size_t matched = 0u;
    for (size_t i = 0u; i < n; i++) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        if (!sp || sp->role != role) continue;
        if (out && matched < cap) {
            TriPiServerRoleMeta *rm = &out[matched];
            memset(rm, 0, sizeof(*rm));
            snprintf(rm->id, sizeof(rm->id), "%s", sp->id);
            rm->role                   = sp->role;
            rm->state                  = snaps[i].state;
            rm->loaded                 = (snaps[i].state == TRIPI_MODEL_STATE_READY);
            rm->supports_embeddings    = meta_copy[i].supports_embeddings;
            rm->supports_rerank        = meta_copy[i].supports_rerank;
            rm->embed_is_bidirectional = meta_copy[i].embed_is_bidirectional;
            rm->embed_dim              = meta_copy[i].embed_dim;
        }
        matched++;
    }
    return matched;
}

TriPiServerModelsStatus tripi_server_models_resolve_by_role(
    const TriPiServerModels *sm,
    TriPiModelRole role,
    const char *requested_model_opt,
    bool ollama_tag_match,
    size_t *out_index,
    int *out_http_status,
    char *err_buf, size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_http_status) *out_http_status = 500;
    if (!sm || !sm->mgr || !out_index) {
        if (out_http_status) *out_http_status = 400;
        sm_set_err(err_buf, err_cap, "invalid arguments to resolve_by_role");
        return TRIPI_SRV_MODELS_ERR_INVALID;
    }

    if (requested_model_opt && requested_model_opt[0] != '\0') {
        size_t idx = 0u;
        bool ambig = false;
        if (!sm_find_entry_index(sm, requested_model_opt, ollama_tag_match, &idx, &ambig)) {
            if (ambig) {
                if (out_http_status) *out_http_status = 400;
                sm_set_err(err_buf, err_cap, "ambiguous model identifier \"%s\"", requested_model_opt);
                return TRIPI_SRV_MODELS_ERR_AMBIGUOUS;
            }
            if (out_http_status) *out_http_status = 404;
            sm_set_err(err_buf, err_cap, "model \"%s\" not found", requested_model_opt);
            return TRIPI_SRV_MODELS_ERR_NOT_FOUND;
        }
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, idx);
        if (!sp || sp->role != role) {
            if (out_http_status) *out_http_status = 400;
            sm_set_err(err_buf, err_cap, "model \"%s\" has role \"%s\", expected \"%s\"",
                       requested_model_opt,
                       sp ? tripi_model_role_name(sp->role) : "unknown",
                       tripi_model_role_name(role));
            return TRIPI_SRV_MODELS_ERR_INCOMPATIBLE;
        }
        *out_index = idx;
        if (out_http_status) *out_http_status = 200;
        return TRIPI_SRV_MODELS_OK;
    }

    size_t n = tripi_model_manager_model_count(sm->mgr);
    size_t match_cnt = 0u;
    size_t sole_idx  = 0u;
    for (size_t i = 0u; i < n; i++) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        if (sp && sp->role == role) {
            match_cnt++;
            sole_idx = i;
        }
    }
    if (match_cnt == 1u) {
        *out_index = sole_idx;
        if (out_http_status) *out_http_status = 200;
        return TRIPI_SRV_MODELS_OK;
    }
    if (match_cnt > 1u) {
        if (out_http_status) *out_http_status = 400;
        sm_set_err(err_buf, err_cap,
                   "model parameter is required: %zu models configured with role \"%s\"",
                   match_cnt, tripi_model_role_name(role));
        return TRIPI_SRV_MODELS_ERR_AMBIGUOUS;
    }
    if (out_http_status) *out_http_status = 400;
    sm_set_err(err_buf, err_cap, "no model configured with role \"%s\"",
               tripi_model_role_name(role));
    return TRIPI_SRV_MODELS_ERR_INCOMPATIBLE;
}

TriPiServerModelsStatus tripi_server_models_acquire_by_role(
    TriPiServerModels *sm,
    TriPiModelRole role,
    const char *requested_model_opt,
    bool ollama_tag_match,
    TriPiModelLease *out_lease,
    int *out_http_status,
    char *err_buf, size_t err_cap
) {
    if (out_lease) memset(out_lease, 0, sizeof(*out_lease));
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_http_status) *out_http_status = 500;

    if (!sm || !sm->mgr || !out_lease) {
        if (out_http_status) *out_http_status = 400;
        sm_set_err(err_buf, err_cap, "invalid arguments to acquire_by_role");
        return TRIPI_SRV_MODELS_ERR_INVALID;
    }

    size_t idx = 0u;
    TriPiServerModelsStatus rst = tripi_server_models_resolve_by_role(
        sm, role, requested_model_opt, ollama_tag_match, &idx, out_http_status, err_buf, err_cap);
    if (rst != TRIPI_SRV_MODELS_OK) {
        return rst;
    }

    TriPiModelMgrStatus mst = tripi_model_manager_acquire_index(
        sm->mgr, idx, sm->cfg.acquire_wait_timeout_ms, out_lease, err_buf, err_cap);
    if (mst != TRIPI_MM_OK) {
        return sm_map_mm_status(mst, out_http_status);
    }

    if (out_http_status) *out_http_status = 200;
    return TRIPI_SRV_MODELS_OK;
}

TriPiModelMgrStatus tripi_model_manager_acquire_by_role(
    TriPiModelManager *mgr,
    TriPiModelRole role,
    const char *id_or_alias_opt,
    uint32_t wait_timeout_ms,
    TriPiModelLease *out_lease,
    char *err_buf, size_t err_cap
) {
    if (out_lease) memset(out_lease, 0, sizeof(*out_lease));
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!mgr || !out_lease) {
        sm_set_err(err_buf, err_cap, "invalid arguments to tripi_model_manager_acquire_by_role");
        return TRIPI_MM_ERR_INVAL;
    }

    size_t idx = 0u;
    if (id_or_alias_opt && id_or_alias_opt[0] != '\0') {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_find(mgr, id_or_alias_opt, &idx);
        if (!sp) {
            sm_set_err(err_buf, err_cap, "model \"%s\" not found", id_or_alias_opt);
            return TRIPI_MM_ERR_NOT_FOUND;
        }
        if (sp->role != role) {
            sm_set_err(err_buf, err_cap, "model \"%s\" has role \"%s\", expected \"%s\"",
                       id_or_alias_opt, tripi_model_role_name(sp->role), tripi_model_role_name(role));
            return TRIPI_MM_ERR_INVAL;
        }
        return tripi_model_manager_acquire_index(mgr, idx, wait_timeout_ms, out_lease, err_buf, err_cap);
    }

    size_t n = tripi_model_manager_model_count(mgr);
    size_t cnt = 0u;
    for (size_t i = 0u; i < n; i++) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(mgr, i);
        if (sp && sp->role == role) {
            cnt++;
            idx = i;
        }
    }
    if (cnt == 1u) {
        return tripi_model_manager_acquire_index(mgr, idx, wait_timeout_ms, out_lease, err_buf, err_cap);
    }
    if (cnt > 1u) {
        sm_set_err(err_buf, err_cap, "ambiguous acquire_by_role: %zu models have role \"%s\"",
                   cnt, tripi_model_role_name(role));
        return TRIPI_MM_ERR_INVAL;
    }
    sm_set_err(err_buf, err_cap, "no model configured with role \"%s\"",
               tripi_model_role_name(role));
    return TRIPI_MM_ERR_NOT_FOUND;
}

TriPiModelRuntime *tripi_server_models_lease_runtime(const TriPiModelLease *lease) {
    if (!lease || !lease->active) return NULL;
    return (TriPiModelRuntime *)lease->runtime;
}

TriPiModelMgrStatus tripi_server_models_release_lease(TriPiServerModels *sm,
                                                      TriPiModelLease *lease) {
    if (!lease || !lease->active) {
        return tripi_model_lease_release(lease);
    }
    TriPiModelRuntime *rt = (TriPiModelRuntime *)lease->runtime;
    if (sm && rt) {
        tripi_server_models_note_runtime_stats(sm, lease->entry_index, rt, NULL);
    }
    return tripi_model_lease_release(lease);
}

void tripi_server_models_fill_prompt_ctx(const TriPiModelRuntime *rt,
                                         TriPiPromptModelCtx *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->default_add_bos     = -1;
    out->default_tool_parser = TRIPI_TOOL_PARSER_AUTO;
    if (!rt) return;

    out->tok                 = rt->tok;
    out->gguf                = NULL;
    out->mm                  = rt->mm;
    out->has_vision          = (rt->mm != NULL);
    out->default_tool_parser = rt->tool_parser;
    out->is_image_gen        = (rt->is_anima || rt->is_ideogram4);
    out->lease_ctx           = (void *)rt;

    sm_copy_str(out->model_id, sizeof(out->model_id), rt->model_id);
    sm_copy_str(out->model_namespace, sizeof(out->model_namespace), rt->model_namespace);
    if (rt->tmpl_override[0]) {
        sm_copy_str(out->template_override, sizeof(out->template_override), rt->tmpl_override);
    }
    sm_copy_str(out->arch, sizeof(out->arch), rt->info.arch);
    sm_copy_str(out->model_fp, sizeof(out->model_fp), rt->info.model_fp);
    sm_copy_str(out->tok_fp, sizeof(out->tok_fp), rt->info.tok_fp);
    sm_copy_str(out->default_template, sizeof(out->default_template),
                rt->info.default_template[0] ? rt->info.default_template : rt->active_template);
    out->family                   = rt->info.family;
    out->vocab                    = rt->info.vocab;
    out->tmax                     = rt->info.tmax;
    out->effective_context_window = rt->info.effective_context_window;
    out->H                        = rt->info.H;
    out->supports_tools           = (!rt->is_anima && !rt->is_ideogram4 &&
                                     rt->info.family != TRIPI_FAMILY_PIXELLM);
}

void tripi_server_models_set_slot_resolved_cfg(TriPiServerModels *sm,
                                               size_t entry_index,
                                               const char *cfg_json) {
    if (!sm || entry_index >= TRIPI_CATALOG_MAX_MODELS) return;
    pthread_mutex_lock(&sm->meta_mu);
    snprintf(sm->slot_meta[entry_index].resolved_cfg_json,
             sizeof(sm->slot_meta[entry_index].resolved_cfg_json),
             "%s", (cfg_json && cfg_json[0]) ? cfg_json : "{}");
    pthread_mutex_unlock(&sm->meta_mu);
}

/* ============================================================================
 * Active Request Cancellation Registry & Detached Early-Disconnect Drainer
 * ============================================================================ */

uint64_t tripi_server_models_register_active_req(TriPiServerModels *sm, TriPiSchedReq *sreq) {
    if (!sm || !sreq) return 0u;
    pthread_mutex_lock(&sm->active_mu);
    if (sm->active_len == sm->active_cap) {
        size_t ncap = sm->active_cap ? (sm->active_cap * 2u) : 32u;
        SMActiveReq *na = (SMActiveReq *)realloc(sm->active_reqs, ncap * sizeof(SMActiveReq));
        if (!na) {
            pthread_mutex_unlock(&sm->active_mu);
            return 0u;
        }
        sm->active_reqs = na;
        sm->active_cap  = ncap;
    }
    uint64_t rid = ++sm->next_reg_id;
    sm->active_reqs[sm->active_len].reg_id = rid;
    sm->active_reqs[sm->active_len].sreq   = sreq;
    sm->active_len++;
    pthread_mutex_unlock(&sm->active_mu);
    return rid;
}

void tripi_server_models_unregister_active_req(TriPiServerModels *sm, uint64_t reg_id) {
    if (!sm || reg_id == 0u) return;
    pthread_mutex_lock(&sm->active_mu);
    for (size_t i = 0u; i < sm->active_len; i++) {
        if (sm->active_reqs[i].reg_id == reg_id) {
            sm->active_reqs[i] = sm->active_reqs[sm->active_len - 1u];
            sm->active_len--;
            break;
        }
    }
    pthread_mutex_unlock(&sm->active_mu);
}

void tripi_server_models_cancel_all_active(TriPiServerModels *sm, const char *reason) {
    if (!sm) return;
    const char *r = (reason && reason[0]) ? reason : "shutdown";
    pthread_mutex_lock(&sm->active_mu);
    for (size_t i = 0u; i < sm->active_len; i++) {
        if (sm->active_reqs[i].sreq) {
            tripi_sched_req_cancel(sm->active_reqs[i].sreq, r);
        }
    }
    pthread_mutex_unlock(&sm->active_mu);
}

int tripi_server_models_detach_cancelled_op(TriPiServerModels *sm,
                                            TriPiModelLease *io_lease,
                                            TriPiSchedReq *sreq,
                                            uint64_t active_reg_id,
                                            const char *reason,
                                            void (*cleanup_fn)(void *ctx),
                                            void *cleanup_ctx) {
    if (sreq) {
        tripi_sched_req_cancel(sreq, (reason && reason[0]) ? reason : "client_disconnect");
    }

    TriPiModelLease moved_lease;
    memset(&moved_lease, 0, sizeof(moved_lease));
    if (io_lease) {
        moved_lease = *io_lease;
        memset(io_lease, 0, sizeof(*io_lease));
    }

    if (sm && sm->detach_started) {
        SMDetachedOp *op = (SMDetachedOp *)calloc(1u, sizeof(SMDetachedOp));
        if (op) {
            op->lease         = moved_lease;
            op->sreq          = sreq;
            op->active_reg_id = active_reg_id;
            op->cleanup_fn    = cleanup_fn;
            op->cleanup_ctx   = cleanup_ctx;

            pthread_mutex_lock(&sm->detach_mu);
            if (!sm->detach_stop) {
                if (sm->detach_tail) {
                    sm->detach_tail->next = op;
                } else {
                    sm->detach_head = op;
                }
                sm->detach_tail = op;
                sm->detach_pending++;
                pthread_cond_signal(&sm->detach_cv);
                pthread_mutex_unlock(&sm->detach_mu);
                return 0;
            }
            pthread_mutex_unlock(&sm->detach_mu);
            free(op);
        }
    }

    /* Fallback synchronous completion (shutting down or OOM): guarantees ZERO leak & ZERO UAF! */
    if (sreq) {
        (void)tripi_sched_req_wait_done(sreq, NULL, NULL, NULL);
        if (sm && active_reg_id != 0u) {
            tripi_server_models_unregister_active_req(sm, active_reg_id);
        }
        tripi_sched_req_release(sreq);
    } else if (sm && active_reg_id != 0u) {
        tripi_server_models_unregister_active_req(sm, active_reg_id);
    }
    if (cleanup_fn) cleanup_fn(cleanup_ctx);
    if (moved_lease.active) {
        (void)tripi_server_models_release_lease(sm, &moved_lease);
    }
    return 0;
}

void tripi_server_models_wait_detached_ops(TriPiServerModels *sm) {
    if (!sm) return;
    pthread_mutex_lock(&sm->detach_mu);
    while (sm->detach_pending > 0u) {
        pthread_cond_wait(&sm->detach_cv, &sm->detach_mu);
    }
    pthread_mutex_unlock(&sm->detach_mu);
}

size_t tripi_server_models_pending_detached_ops(TriPiServerModels *sm) {
    if (!sm) return 0u;
    pthread_mutex_lock(&sm->detach_mu);
    size_t p = sm->detach_pending;
    pthread_mutex_unlock(&sm->detach_mu);
    return p;
}

/* ============================================================================
 * Explicit Model Selection for Bodyless MKKV Handle Deletion
 * ============================================================================ */

static int sm_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int sm_url_decode(const char *src, size_t src_len,
                         char *out, size_t out_cap, size_t *out_len) {
    if (!out || out_cap == 0u) return -1;
    size_t w = 0u;
    for (size_t i = 0u; i < src_len; i++) {
        char ch = src[i];
        if (ch == '%') {
            if (i + 2u >= src_len) return -1;
            int hi = sm_hex_val(src[i + 1u]);
            int lo = sm_hex_val(src[i + 2u]);
            if (hi < 0 || lo < 0) return -1;
            unsigned char b = (unsigned char)((hi << 4) | lo);
            if (b == 0u) return -1; /* reject encoded NUL */
            ch = (char)b;
            i += 2u;
        } else if (ch == '\0') {
            return -1;
        }
        if (w + 1u >= out_cap) return -1;
        out[w++] = ch;
    }
    out[w] = '\0';
    if (out_len) *out_len = w;
    return 0;
}

static int sm_parse_query_model(const char *query, char *out_model, size_t model_cap,
                                bool *out_found, char *err_buf, size_t err_cap) {
    if (out_found) *out_found = false;
    if (out_model && model_cap > 0u) out_model[0] = '\0';
    if (!query || !query[0]) return 0;

    const char *p = query;
    if (*p == '?') p++;

    bool seen = false;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t seg_len = amp ? (size_t)(amp - p) : strlen(p);
        if (seg_len > 0u) {
            const char *eq = (const char *)memchr(p, '=', seg_len);
            size_t klen = eq ? (size_t)(eq - p) : seg_len;
            if (klen == 5u && memcmp(p, "model", 5u) == 0) {
                if (!eq) {
                    sm_set_err(err_buf, err_cap, "query parameter 'model' must have a non-empty value");
                    return -1;
                }
                const char *val = eq + 1;
                size_t vlen = seg_len - (klen + 1u);
                if (vlen == 0u) {
                    sm_set_err(err_buf, err_cap, "query parameter 'model' must not be empty");
                    return -1;
                }
                if (seen) {
                    sm_set_err(err_buf, err_cap, "duplicate 'model' query parameter");
                    return -1;
                }
                size_t dec_len = 0u;
                if (sm_url_decode(val, vlen, out_model, model_cap, &dec_len) != 0 ||
                    tripi_model_id_validate(out_model, dec_len, err_buf, err_cap) != 0) {
                    if (err_buf && !err_buf[0]) {
                        sm_set_err(err_buf, err_cap, "invalid 'model' query parameter");
                    }
                    return -1;
                }
                seen = true;
            }
        }
        if (!amp) break;
        p = amp + 1;
    }

    if (out_found) *out_found = seen;
    return 0;
}

static int sm_merge_model_selector(char *dst, size_t dst_cap, bool *has_dst,
                                   const char *cand, char *err_buf, size_t err_cap) {
    if (!cand || !cand[0]) return 0;
    size_t clen = strlen(cand);
    if (tripi_model_id_validate(cand, clen, err_buf, err_cap) != 0) {
        return -1;
    }
    if (*has_dst) {
        if (strcmp(dst, cand) != 0) {
            sm_set_err(err_buf, err_cap,
                       "conflicting model selectors ('%s' vs '%s')", dst, cand);
            return -1;
        }
        return 0;
    }
    if (clen >= dst_cap) {
        sm_set_err(err_buf, err_cap, "model selector too long");
        return -1;
    }
    memcpy(dst, cand, clen + 1u);
    *has_dst = true;
    return 0;
}

int tripi_server_models_parse_mkkv_delete_target(
    const char *path,
    const char *query_opt,
    const char *model_hdr_opt,
    const char *body_opt,
    size_t body_len,
    char *out_handle, size_t handle_cap,
    char *out_model, size_t model_cap,
    char *err_buf, size_t err_cap
) {
    static const char k_prefix[] = "/v1/mongrelkv/pages/";
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_handle && handle_cap > 0u) out_handle[0] = '\0';
    if (out_model && model_cap > 0u) out_model[0] = '\0';

    if (!path || strncmp(path, k_prefix, sizeof(k_prefix) - 1u) != 0 ||
        !out_handle || handle_cap == 0u || !out_model || model_cap == 0u) {
        sm_set_err(err_buf, err_cap, "invalid MKKV delete path");
        return -1;
    }

    const char *rest = path + (sizeof(k_prefix) - 1u);
    const char *qmark = strchr(rest, '?');
    size_t rest_len = qmark ? (size_t)(qmark - rest) : strlen(rest);
    const char *inline_q = qmark ? (qmark + 1) : NULL;

    if (rest_len == 0u || rest_len >= 512u) {
        sm_set_err(err_buf, err_cap, "invalid mongrel_kv_page_handle");
        return -1;
    }

    char rest_buf[512];
    memcpy(rest_buf, rest, rest_len);
    rest_buf[rest_len] = '\0';

    /* Optional path-scoped selector: /v1/mongrelkv/pages/{model}/{handle}
     * Safe because MKKV handles strictly match [A-Za-z0-9._:-] and never contain '/'. */
    char path_model[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    path_model[0] = '\0';
    const char *handle_s = rest_buf;
    char *last_slash = strrchr(rest_buf, '/');
    if (last_slash) {
        size_t mlen = (size_t)(last_slash - rest_buf);
        if (mlen == 0u || mlen > TRIPI_CATALOG_ID_MAX_LEN) {
            sm_set_err(err_buf, err_cap, "invalid model segment in MKKV delete path");
            return -1;
        }
        memcpy(path_model, rest_buf, mlen);
        path_model[mlen] = '\0';
        handle_s = last_slash + 1;
    }

    if (!tripi_mkkv_cache_handle_valid(handle_s)) {
        sm_set_err(err_buf, err_cap, "invalid mongrel_kv_page_handle");
        return -1;
    }
    size_t hlen = strlen(handle_s);
    if (hlen >= handle_cap) {
        sm_set_err(err_buf, err_cap, "page_handle exceeds buffer");
        return -1;
    }
    memcpy(out_handle, handle_s, hlen + 1u);

    char sel_model[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    sel_model[0] = '\0';
    bool has_sel = false;

    if (path_model[0]) {
        if (sm_merge_model_selector(sel_model, sizeof(sel_model), &has_sel,
                                    path_model, err_buf, err_cap) != 0) {
            return -1;
        }
    }

    /* Inline query string (if caller passed unsplit target in path) */
    if (inline_q && inline_q[0]) {
        char qm[TRIPI_CATALOG_ID_MAX_LEN + 1u];
        bool qfound = false;
        if (sm_parse_query_model(inline_q, qm, sizeof(qm), &qfound, err_buf, err_cap) != 0) {
            return -1;
        }
        if (qfound && sm_merge_model_selector(sel_model, sizeof(sel_model), &has_sel,
                                              qm, err_buf, err_cap) != 0) {
            return -1;
        }
    }

    /* Explicit query string parameter (?model=...) */
    if (query_opt && query_opt[0]) {
        char qm[TRIPI_CATALOG_ID_MAX_LEN + 1u];
        bool qfound = false;
        if (sm_parse_query_model(query_opt, qm, sizeof(qm), &qfound, err_buf, err_cap) != 0) {
            return -1;
        }
        if (qfound && sm_merge_model_selector(sel_model, sizeof(sel_model), &has_sel,
                                              qm, err_buf, err_cap) != 0) {
            return -1;
        }
    }

    /* Explicit X-TriPi-Model header */
    if (model_hdr_opt) {
        const char *hs = model_hdr_opt;
        while (*hs == ' ' || *hs == '\t') hs++;
        size_t hl = strlen(hs);
        while (hl > 0u && (hs[hl - 1u] == ' ' || hs[hl - 1u] == '\t')) hl--;
        if (hl > 0u) {
            if (hl > TRIPI_CATALOG_ID_MAX_LEN) {
                sm_set_err(err_buf, err_cap, "X-TriPi-Model header exceeds maximum length");
                return -1;
            }
            char hm[TRIPI_CATALOG_ID_MAX_LEN + 1u];
            memcpy(hm, hs, hl);
            hm[hl] = '\0';
            if (sm_merge_model_selector(sel_model, sizeof(sel_model), &has_sel,
                                        hm, err_buf, err_cap) != 0) {
                return -1;
            }
        }
    }

    /* Optional JSON body {"model": "..."} */
    if (body_opt && body_len > 0u) {
        TriPiJson *jb = tripi_json_parse(body_opt, body_len);
        if (!jb || jb->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(jb);
            sm_set_err(err_buf, err_cap, "invalid JSON body on MKKV page delete");
            return -1;
        }
        const TriPiJson *jm = tripi_json_get(jb, "model");
        if (jm && jm->type != TRIPI_JSON_NULL) {
            if (jm->type != TRIPI_JSON_STRING || !jm->v.str.s || jm->v.str.len == 0u ||
                memchr(jm->v.str.s, '\0', jm->v.str.len) != NULL ||
                jm->v.str.len > TRIPI_CATALOG_ID_MAX_LEN) {
                tripi_json_free(jb);
                sm_set_err(err_buf, err_cap, "invalid 'model' field in JSON body");
                return -1;
            }
            char bm[TRIPI_CATALOG_ID_MAX_LEN + 1u];
            memcpy(bm, jm->v.str.s, jm->v.str.len);
            bm[jm->v.str.len] = '\0';
            if (sm_merge_model_selector(sel_model, sizeof(sel_model), &has_sel,
                                        bm, err_buf, err_cap) != 0) {
                tripi_json_free(jb);
                return -1;
            }
        }
        tripi_json_free(jb);
    }

    if (has_sel) {
        snprintf(out_model, model_cap, "%s", sel_model);
    }
    return 0;
}

#ifndef TRIPI_HTTP_REQ_HAS_MODEL_SELECTOR
static bool sm_strncaseeq(const char *a, const char *b, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}
#endif

int tripi_server_models_extract_http_mkkv_delete(
    const TriPiHttpConn *conn,
    const TriPiHttpReq *req,
    char *out_handle, size_t handle_cap,
    char *out_model, size_t model_cap,
    char *err_buf, size_t err_cap
) {
    if (!req) {
        sm_set_err(err_buf, err_cap, "null HTTP request");
        return -1;
    }

#ifdef TRIPI_HTTP_REQ_HAS_MODEL_SELECTOR
    (void)conn;
    if (req->query_truncated) {
        sm_set_err(err_buf, err_cap, "query string too long");
        return -1;
    }
    if (req->model_hdr_dup) {
        sm_set_err(err_buf, err_cap, "duplicate X-TriPi-Model header");
        return -1;
    }
    if (req->model_hdr_truncated) {
        sm_set_err(err_buf, err_cap, "invalid or oversized X-TriPi-Model header");
        return -1;
    }
    return tripi_server_models_parse_mkkv_delete_target(
        req->path,
        req->query[0] ? req->query : NULL,
        req->model_hdr[0] ? req->model_hdr : NULL,
        req->body, req->body_len,
        out_handle, handle_cap,
        out_model, model_cap,
        err_buf, err_cap);
#else
    char query_buf[512];
    char hdr_model_buf[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    query_buf[0]     = '\0';
    hdr_model_buf[0] = '\0';

    /* Pre-H5 standalone fallback: recover ?model= query and X-TriPi-Model header from
     * the exact verified raw header span in conn->rx_buf when parsed without compaction. */
    if (conn && conn->rx_buf && req->header_bytes > 0u &&
        conn->rx_pos <= conn->rx_len && conn->rx_len <= conn->rx_cap &&
        req->body_len <= conn->rx_pos &&
        req->header_bytes <= conn->rx_pos - req->body_len) {
        size_t hdr_end   = conn->rx_pos - req->body_len;
        size_t hdr_start = hdr_end - req->header_bytes;
        const char *hdr  = (const char *)(conn->rx_buf + hdr_start);
        size_t hlen      = req->header_bytes;
        size_t mlen      = strlen(req->method);
        size_t plen      = strlen(req->path);

        if (hlen >= mlen + 1u + plen + 4u &&
            memcmp(hdr, req->method, mlen) == 0 &&
            hdr[mlen] == ' ' &&
            memcmp(hdr + mlen + 1u, req->path, plen) == 0) {
            size_t pos = mlen + 1u + plen;
            if (pos < hlen && hdr[pos] == '?') {
                size_t qstart = pos + 1u;
                size_t qend = qstart;
                while (qend < hlen && hdr[qend] != ' ' && hdr[qend] != '\r' && hdr[qend] != '\n') {
                    qend++;
                }
                size_t qlen = qend - qstart;
                if (qlen >= sizeof(query_buf)) {
                    sm_set_err(err_buf, err_cap, "query string too long");
                    return -1;
                }
                if (qlen > 0u) {
                    memcpy(query_buf, hdr + qstart, qlen);
                    query_buf[qlen] = '\0';
                }
            }

            /* Advance past request line CRLF */
            const char *crlf = (const char *)memchr(hdr, '\n', hlen);
            bool seen_model_hdr = false;
            while (crlf) {
                size_t lstart = (size_t)(crlf - hdr) + 1u;
                if (lstart >= hlen) break;
                const char *next_nl = (const char *)memchr(hdr + lstart, '\n', hlen - lstart);
                size_t lend = next_nl ? (size_t)(next_nl - hdr) : hlen;
                size_t llen = lend - lstart;
                if (llen > 0u && hdr[lstart + llen - 1u] == '\r') llen--;
                if (llen == 0u) break; /* end of headers */

                const char *line = hdr + lstart;
                const char *colon = (const char *)memchr(line, ':', llen);
                if (colon) {
                    size_t nlen = (size_t)(colon - line);
                    if (nlen == 13u && sm_strncaseeq(line, "X-TriPi-Model", 13u)) {
                        const char *vs = colon + 1;
                        const char *ve = line + llen;
                        while (vs < ve && (*vs == ' ' || *vs == '\t')) vs++;
                        while (ve > vs && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
                        size_t vlen = (size_t)(ve - vs);
                        if (seen_model_hdr) {
                            sm_set_err(err_buf, err_cap, "duplicate X-TriPi-Model header");
                            return -1;
                        }
                        if (vlen == 0u || vlen > TRIPI_CATALOG_ID_MAX_LEN) {
                            sm_set_err(err_buf, err_cap, "invalid or oversized X-TriPi-Model header");
                            return -1;
                        }
                        memcpy(hdr_model_buf, vs, vlen);
                        hdr_model_buf[vlen] = '\0';
                        seen_model_hdr = true;
                    }
                }
                crlf = next_nl;
            }
        }
    }

    return tripi_server_models_parse_mkkv_delete_target(
        req->path,
        query_buf[0] ? query_buf : NULL,
        hdr_model_buf[0] ? hdr_model_buf : NULL,
        req->body, req->body_len,
        out_handle, handle_cap,
        out_model, model_cap,
        err_buf, err_cap);
#endif
}

TriPiServerModelsStatus tripi_server_models_delete_mkkv_page(
    TriPiServerModels *sm,
    const char *requested_model,
    const char *tenant_id,
    const char *handle,
    bool *out_deleted,
    char *out_resolved_model, size_t out_model_cap,
    int *out_http_status,
    char *err_buf, size_t err_cap
) {
    if (out_deleted) *out_deleted = false;
    if (out_resolved_model && out_model_cap > 0u) out_resolved_model[0] = '\0';
    if (out_http_status) *out_http_status = 500;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    if (!sm || !sm->mgr || !handle || !tripi_mkkv_cache_handle_valid(handle)) {
        if (out_http_status) *out_http_status = 400;
        sm_set_err(err_buf, err_cap, "invalid mongrel_kv_page_handle");
        return TRIPI_SRV_MODELS_ERR_INVALID;
    }

    /* 1. Resolve target model explicitly (404 unknown, 400 ambiguous/incompatible)
     *    WITHOUT searching other models and WITHOUT triggering a lazy load! */
    size_t idx = 0u;
    TriPiServerModelsStatus rst = tripi_server_models_resolve_index(
        sm, requested_model, TRIPI_SRV_OP_MKKV, false,
        &idx, out_http_status, err_buf, err_cap);
    if (rst != TRIPI_SRV_MODELS_OK) {
        return rst;
    }

    const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, idx);
    if (sp && out_resolved_model && out_model_cap > 0u) {
        snprintf(out_resolved_model, out_model_cap, "%s", sp->id);
    }

    /* 2. Check non-forcing snapshot first: an EMPTY or FAULTED model has no resident
     *    MKKV pages, so return deleted=false WITHOUT lazy-loading it or searching others! */
    TriPiModelSnapshot snap;
    if (tripi_model_manager_snapshot_by_index(sm->mgr, idx, &snap) == TRIPI_MM_OK) {
        if (snap.state == TRIPI_MODEL_STATE_EMPTY || snap.state == TRIPI_MODEL_STATE_FAULTED) {
            if (out_deleted) *out_deleted = false;
            if (out_http_status) *out_http_status = 200;
            return TRIPI_SRV_MODELS_OK;
        }
        if (snap.state == TRIPI_MODEL_STATE_DRAINING || snap.state == TRIPI_MODEL_STATE_RELOADING) {
            if (out_http_status) *out_http_status = 503;
            sm_set_err(err_buf, err_cap, "model '%s' is %s", snap.id, tripi_model_state_name(snap.state));
            return TRIPI_SRV_MODELS_ERR_UNAVAILABLE;
        }
    }

    /* 3. Acquire generation-checked lease on the resolved model ONLY */
    TriPiModelLease lease;
    TriPiModelMgrStatus mst = tripi_model_manager_acquire_index(
        sm->mgr, idx, sm->cfg.acquire_wait_timeout_ms, &lease, err_buf, err_cap);
    if (mst != TRIPI_MM_OK) {
        return sm_map_mm_status(mst, out_http_status);
    }

    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&lease);
    if (!rt || !rt->mkkv_cache) {
        (void)tripi_server_models_release_lease(sm, &lease);
        if (out_http_status) *out_http_status = 400;
        sm_set_err(err_buf, err_cap, "resident MKKV page cache unavailable on selected model");
        return TRIPI_SRV_MODELS_ERR_INCOMPATIBLE;
    }

    bool deleted = tripi_mkkv_cache_del(rt->mkkv_cache, tenant_id ? tenant_id : "", handle);
    (void)tripi_server_models_release_lease(sm, &lease);

    if (out_deleted) *out_deleted = deleted;
    if (out_http_status) *out_http_status = 200;
    return TRIPI_SRV_MODELS_OK;
}

/* ============================================================================
 * S1 Queue Control Parsing & Submit Status HTTP Mapping
 * ============================================================================ */

int tripi_server_models_parse_sched_controls(
    const TriPiJson *jobj,
    TriPiSchedPriority *out_prio,
    uint32_t *out_timeout_ms,
    char *err_buf, size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_prio)       *out_prio       = TRIPI_PRIO_NORMAL;
    if (out_timeout_ms) *out_timeout_ms = 0u;
    if (!jobj || jobj->type != TRIPI_JSON_OBJECT) return 0;

    const TriPiJson *jp = tripi_json_get(jobj, "tripi_priority");
    if (jp && jp->type != TRIPI_JSON_NULL) {
        TriPiSchedPriority prio = TRIPI_PRIO_NORMAL;
        if (jp->type == TRIPI_JSON_STRING && jp->v.str.s) {
            if (memchr(jp->v.str.s, '\0', jp->v.str.len) != NULL) {
                sm_set_err(err_buf, err_cap, "tripi_priority contains embedded NUL byte");
                return -1;
            }
            if (strcmp(jp->v.str.s, "batch") == 0)            prio = TRIPI_PRIO_BATCH;
            else if (strcmp(jp->v.str.s, "normal") == 0)      prio = TRIPI_PRIO_NORMAL;
            else if (strcmp(jp->v.str.s, "interactive") == 0) prio = TRIPI_PRIO_INTERACTIVE;
            else {
                sm_set_err(err_buf, err_cap,
                           "tripi_priority must be 'batch', 'normal', 'interactive', or -1/0/1");
                return -1;
            }
        } else if (jp->type == TRIPI_JSON_NUMBER && isfinite(jp->v.num) &&
                   floor(jp->v.num) == jp->v.num &&
                   (jp->v.num == -1.0 || jp->v.num == 0.0 || jp->v.num == 1.0)) {
            prio = (TriPiSchedPriority)(int)jp->v.num;
        } else {
            sm_set_err(err_buf, err_cap,
                       "tripi_priority must be 'batch', 'normal', 'interactive', or -1/0/1");
            return -1;
        }
        if (out_prio) *out_prio = prio;
    }

    const TriPiJson *jt = tripi_json_get(jobj, "tripi_queue_timeout_ms");
    if (jt && jt->type != TRIPI_JSON_NULL) {
        if (jt->type != TRIPI_JSON_NUMBER || !isfinite(jt->v.num) ||
            floor(jt->v.num) != jt->v.num ||
            jt->v.num < 0.0 || jt->v.num > (double)TRIPI_SCHED_MAX_QUEUE_TIMEOUT_MS) {
            sm_set_err(err_buf, err_cap,
                       "tripi_queue_timeout_ms must be an integer in [0, %d]",
                       TRIPI_SCHED_MAX_QUEUE_TIMEOUT_MS);
            return -1;
        }
        if (out_timeout_ms) *out_timeout_ms = (uint32_t)(uint64_t)jt->v.num;
    }

    return 0;
}

int tripi_server_models_sched_submit_http_error(
    TriPiSchedSubmitStatus st,
    int *out_retry_after_s,
    TriPiMetricsQueueRejectReason *out_qrej,
    bool *out_is_timeout,
    const char **out_status_text,
    const char **out_msg
) {
    int http = tripi_sched_submit_status_http(st);
    int ra   = 0;
    TriPiMetricsQueueRejectReason qr = TRIPI_METRICS_QREJECT_OTHER;
    bool is_to = false;
    const char *st_txt = "Internal Server Error";
    const char *msg    = "scheduler submission failed";

    switch (st) {
        case TRIPI_SCHED_ERR_INVALID:
            http   = 400;
            st_txt = "Bad Request";
            msg    = "invalid scheduler submission options";
            break;
        case TRIPI_SCHED_ERR_FULL_GLOBAL:
            http   = 503;
            ra     = 1;
            qr     = TRIPI_METRICS_QREJECT_FULL;
            st_txt = "Service Unavailable";
            msg    = "model request queue is full";
            break;
        case TRIPI_SCHED_ERR_FULL_TENANT:
            http   = 429;
            ra     = 1;
            qr     = TRIPI_METRICS_QREJECT_TENANT_LIMIT;
            st_txt = "Too Many Requests";
            msg    = "per-tenant queued request limit reached";
            break;
        case TRIPI_SCHED_ERR_SHUTDOWN:
            http   = 503;
            ra     = 1;
            qr     = TRIPI_METRICS_QREJECT_SHUTDOWN;
            st_txt = "Service Unavailable";
            msg    = "scheduler unavailable or shutting down";
            break;
        case TRIPI_SCHED_ERR_OOM:
            http   = 500;
            qr     = TRIPI_METRICS_QREJECT_OOM;
            st_txt = "Internal Server Error";
            msg    = "out of memory queueing inference request";
            break;
        case TRIPI_SCHED_ERR_EXPIRED:
            http   = 408;
            is_to  = true;
            st_txt = "Request Timeout";
            msg    = "request timed out before queue admission";
            break;
        default:
            break;
    }

    if (out_retry_after_s) *out_retry_after_s = ra;
    if (out_qrej)          *out_qrej          = qr;
    if (out_is_timeout)    *out_is_timeout    = is_to;
    if (out_status_text)   *out_status_text   = st_txt;
    if (out_msg)           *out_msg           = msg;
    return http;
}

/* ============================================================================
 * Non-Forcing Configured-vs-Loaded API Snapshot Formatters
 * ============================================================================ */

static void sm_jb_openai_model_obj(TriPiJsonBuf *jb,
                                   const TriPiCatalogModelSpec *sp,
                                   const TriPiModelSnapshot *snap,
                                   const SMSlotMeta *meta,
                                   int64_t created_ts,
                                   bool is_legacy_single) {
    int32_t tmax = (meta && meta->loaded_once && meta->info.tmax > 0) ? meta->info.tmax : sp->tmax;
    bool loaded  = (snap->state == TRIPI_MODEL_STATE_READY);

    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, sp->id);
    tripi_jb_printf(jb, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"tripi\",\"max_model_len\":%d",
                    (long long)created_ts, (int)tmax);

    if (!is_legacy_single) {
        tripi_jb_puts(jb, ",\"role\":");
        tripi_jb_cstr(jb, tripi_model_role_name(sp->role));
        tripi_jb_puts(jb, ",\"state\":");
        tripi_jb_cstr(jb, tripi_model_state_name(snap->state));
        tripi_jb_printf(jb,
            ",\"loaded\":%s,\"generation\":%llu,\"pinned\":%s"
            ",\"resident_bytes\":%llu,\"reserved_bytes\":%llu,\"active_leases\":%u",
            loaded ? "true" : "false",
            (unsigned long long)snap->generation,
            snap->pinned ? "true" : "false",
            (unsigned long long)snap->resident_bytes,
            (unsigned long long)snap->reserved_bytes,
            (unsigned)snap->active_leases);
        if (sp->n_aliases > 0u) {
            tripi_jb_puts(jb, ",\"aliases\":[");
            for (size_t a = 0u; a < sp->n_aliases; a++) {
                if (a > 0u) tripi_jb_putc(jb, ',');
                tripi_jb_cstr(jb, sp->aliases[a]);
            }
            tripi_jb_putc(jb, ']');
        }
    }
    tripi_jb_putc(jb, '}');
}

int tripi_server_models_format_openai_list(TriPiServerModels *sm, TriPiJsonBuf *jb) {
    if (!sm || !sm->mgr || !jb) return -1;

    TriPiModelSnapshot snaps[TRIPI_CATALOG_MAX_MODELS];
    size_t n = tripi_model_manager_snapshot_all(sm->mgr, snaps, TRIPI_CATALOG_MAX_MODELS);
    if (n > TRIPI_CATALOG_MAX_MODELS) n = TRIPI_CATALOG_MAX_MODELS;

    SMSlotMeta meta_copy[TRIPI_CATALOG_MAX_MODELS];
    pthread_mutex_lock(&sm->meta_mu);
    memcpy(meta_copy, sm->slot_meta, n * sizeof(SMSlotMeta));
    pthread_mutex_unlock(&sm->meta_mu);

    int64_t now_ts = (int64_t)time(NULL);
    tripi_jb_puts(jb, "{\"object\":\"list\",\"data\":[");
    for (size_t i = 0u; i < n; i++) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        if (!sp) continue;
        if (i > 0u) tripi_jb_putc(jb, ',');
        sm_jb_openai_model_obj(jb, sp, &snaps[i], &meta_copy[i], now_ts, sm->is_legacy_single);
    }
    tripi_jb_puts(jb, "]}");
    return 0;
}

int tripi_server_models_format_openai_get(TriPiServerModels *sm,
                                          const char *id_or_alias,
                                          TriPiJsonBuf *jb,
                                          int *out_http_status,
                                          char *err_buf, size_t err_cap) {
    if (out_http_status) *out_http_status = 500;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!sm || !sm->mgr || !jb || !id_or_alias || !id_or_alias[0]) {
        if (out_http_status) *out_http_status = 404;
        sm_set_err(err_buf, err_cap, "model not found");
        return -1;
    }

    size_t idx = 0u;
    if (!sm_find_entry_index(sm, id_or_alias, false, &idx, NULL)) {
        if (out_http_status) *out_http_status = 404;
        sm_set_err(err_buf, err_cap, "model not found");
        return -1;
    }

    TriPiModelSnapshot snap;
    if (tripi_model_manager_snapshot_by_index(sm->mgr, idx, &snap) != TRIPI_MM_OK) {
        if (out_http_status) *out_http_status = 404;
        sm_set_err(err_buf, err_cap, "model not found");
        return -1;
    }
    const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, idx);
    if (!sp) {
        if (out_http_status) *out_http_status = 404;
        sm_set_err(err_buf, err_cap, "model not found");
        return -1;
    }

    SMSlotMeta meta_copy;
    pthread_mutex_lock(&sm->meta_mu);
    meta_copy = sm->slot_meta[idx];
    pthread_mutex_unlock(&sm->meta_mu);

    sm_jb_openai_model_obj(jb, sp, &snap, &meta_copy, (int64_t)time(NULL), sm->is_legacy_single);
    if (out_http_status) *out_http_status = 200;
    return 0;
}

static void sm_jb_ollama_details(TriPiJsonBuf *jb, const SMSlotMeta *meta,
                                 const TriPiCatalogModelSpec *sp) {
    const char *fam = (meta && meta->info.arch[0]) ? meta->info.arch
                    : (sp ? tripi_model_role_name(sp->role) : "unknown");
    bool has_vis = meta ? meta->has_vision : false;
    tripi_jb_puts(jb, "{\"parent_model\":\"\",\"format\":\"gguf\",\"family\":");
    tripi_jb_cstr(jb, fam);
    tripi_jb_puts(jb, ",\"families\":[");
    tripi_jb_cstr(jb, fam);
    if (has_vis) tripi_jb_puts(jb, ",\"clip\"");
    tripi_jb_puts(jb, "],\"parameter_size\":\"\",\"quantization_level\":\"\"}");
}

int tripi_server_models_format_ollama_tags(TriPiServerModels *sm, TriPiJsonBuf *jb) {
    if (!sm || !sm->mgr || !jb) return -1;

    TriPiModelSnapshot snaps[TRIPI_CATALOG_MAX_MODELS];
    size_t n = tripi_model_manager_snapshot_all(sm->mgr, snaps, TRIPI_CATALOG_MAX_MODELS);
    if (n > TRIPI_CATALOG_MAX_MODELS) n = TRIPI_CATALOG_MAX_MODELS;

    SMSlotMeta meta_copy[TRIPI_CATALOG_MAX_MODELS];
    pthread_mutex_lock(&sm->meta_mu);
    memcpy(meta_copy, sm->slot_meta, n * sizeof(SMSlotMeta));
    pthread_mutex_unlock(&sm->meta_mu);

    char ts[36];
    sm_now_utc_ts(ts);

    tripi_jb_puts(jb, "{\"models\":[");
    for (size_t i = 0u; i < n; i++) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        if (!sp) continue;
        const SMSlotMeta *m = &meta_copy[i];
        uint64_t sz = (m->model_file_bytes > 0u) ? m->model_file_bytes : sp->resident_bytes;
        const char *dig = m->digest[0] ? m->digest : "000000000000";

        if (i > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "{\"name\":");
        tripi_jb_cstr(jb, sp->id);
        tripi_jb_puts(jb, ",\"model\":");
        tripi_jb_cstr(jb, sp->id);
        tripi_jb_puts(jb, ",\"modified_at\":");
        tripi_jb_cstr(jb, ts);
        tripi_jb_printf(jb, ",\"size\":%llu,\"digest\":", (unsigned long long)sz);
        tripi_jb_cstr(jb, dig);
        tripi_jb_puts(jb, ",\"details\":");
        sm_jb_ollama_details(jb, m, sp);
        if (!sm->is_legacy_single) {
            tripi_jb_puts(jb, ",\"state\":");
            tripi_jb_cstr(jb, tripi_model_state_name(snaps[i].state));
            tripi_jb_printf(jb, ",\"loaded\":%s,\"role\":",
                            (snaps[i].state == TRIPI_MODEL_STATE_READY) ? "true" : "false");
            tripi_jb_cstr(jb, tripi_model_role_name(sp->role));
        }
        tripi_jb_putc(jb, '}');
    }
    tripi_jb_puts(jb, "]}");
    return 0;
}

int tripi_server_models_format_ollama_ps(TriPiServerModels *sm, TriPiJsonBuf *jb) {
    if (!sm || !sm->mgr || !jb) return -1;

    TriPiModelSnapshot snaps[TRIPI_CATALOG_MAX_MODELS];
    size_t n = tripi_model_manager_snapshot_all(sm->mgr, snaps, TRIPI_CATALOG_MAX_MODELS);
    if (n > TRIPI_CATALOG_MAX_MODELS) n = TRIPI_CATALOG_MAX_MODELS;

    SMSlotMeta meta_copy[TRIPI_CATALOG_MAX_MODELS];
    pthread_mutex_lock(&sm->meta_mu);
    memcpy(meta_copy, sm->slot_meta, n * sizeof(SMSlotMeta));
    pthread_mutex_unlock(&sm->meta_mu);

    uint64_t now_mono = sm_now_mono_ns();
    struct timespec now_rt;
    clock_gettime(CLOCK_REALTIME, &now_rt);

    tripi_jb_puts(jb, "{\"models\":[");
    size_t emitted = 0u;
    for (size_t i = 0u; i < n; i++) {
        const TriPiModelSnapshot *sn = &snaps[i];
        /* /api/ps strictly reports ONLY currently loaded/resident models (NEVER EMPTY/FAULTED)! */
        if (sn->state != TRIPI_MODEL_STATE_READY &&
            sn->state != TRIPI_MODEL_STATE_DRAINING &&
            sn->state != TRIPI_MODEL_STATE_RELOADING) {
            continue;
        }
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        if (!sp) continue;
        const SMSlotMeta *m = &meta_copy[i];

        char exp_ts[36];
        if (sn->pinned || sn->ttl_ms < 0) {
            snprintf(exp_ts, sizeof(exp_ts), "2999-12-31T23:59:59.000000Z");
        } else if (sn->ttl_ms == 0) {
            sm_format_utc_ts(now_rt.tv_sec, now_rt.tv_nsec, exp_ts);
        } else {
            uint64_t ttl_ns = (uint64_t)sn->ttl_ms * 1000000ULL;
            uint64_t exp_mono = sn->last_used_ns + ttl_ns;
            uint64_t rem_ns = (exp_mono > now_mono) ? (exp_mono - now_mono) : 0ULL;
            time_t esec = now_rt.tv_sec + (time_t)(rem_ns / 1000000000ULL);
            long ensec  = now_rt.tv_nsec + (long)(rem_ns % 1000000000ULL);
            if (ensec >= 1000000000L) { esec += 1; ensec -= 1000000000L; }
            sm_format_utc_ts(esec, ensec, exp_ts);
        }

        uint64_t sz = (m->model_file_bytes > 0u) ? m->model_file_bytes : sn->resident_bytes;
        uint64_t vram = m->kv_bytes;
        const char *dig = m->digest[0] ? m->digest : "000000000000";

        if (emitted > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "{\"name\":");
        tripi_jb_cstr(jb, sp->id);
        tripi_jb_puts(jb, ",\"model\":");
        tripi_jb_cstr(jb, sp->id);
        tripi_jb_printf(jb, ",\"size\":%llu,\"digest\":", (unsigned long long)sz);
        tripi_jb_cstr(jb, dig);
        tripi_jb_puts(jb, ",\"details\":");
        sm_jb_ollama_details(jb, m, sp);
        tripi_jb_puts(jb, ",\"expires_at\":");
        tripi_jb_cstr(jb, exp_ts);
        tripi_jb_printf(jb, ",\"size_vram\":%llu", (unsigned long long)vram);
        if (!sm->is_legacy_single) {
            tripi_jb_puts(jb, ",\"state\":");
            tripi_jb_cstr(jb, tripi_model_state_name(sn->state));
            tripi_jb_printf(jb, ",\"generation\":%llu,\"active_leases\":%u",
                            (unsigned long long)sn->generation, (unsigned)sn->active_leases);
        }
        tripi_jb_putc(jb, '}');
        emitted++;
    }
    tripi_jb_puts(jb, "]}");
    return 0;
}

int tripi_server_models_format_ollama_show(TriPiServerModels *sm,
                                           const char *req_model_opt,
                                           TriPiJsonBuf *jb,
                                           int *out_http_status,
                                           char *err_buf, size_t err_cap) {
    if (out_http_status) *out_http_status = 500;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!sm || !sm->mgr || !jb) {
        if (out_http_status) *out_http_status = 400;
        sm_set_err(err_buf, err_cap, "invalid arguments to format_ollama_show");
        return -1;
    }

    size_t idx = 0u;
    TriPiServerModelsStatus rst = tripi_server_models_resolve_index(
        sm, req_model_opt, TRIPI_SRV_OP_ANY, true,
        &idx, out_http_status, err_buf, err_cap);
    if (rst != TRIPI_SRV_MODELS_OK) {
        return -1;
    }

    TriPiModelSnapshot snap;
    if (tripi_model_manager_snapshot_by_index(sm->mgr, idx, &snap) != TRIPI_MM_OK) {
        if (out_http_status) *out_http_status = 404;
        sm_set_err(err_buf, err_cap, "model not found");
        return -1;
    }
    const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, idx);
    if (!sp) {
        if (out_http_status) *out_http_status = 404;
        sm_set_err(err_buf, err_cap, "model not found");
        return -1;
    }

    SMSlotMeta m;
    pthread_mutex_lock(&sm->meta_mu);
    m = sm->slot_meta[idx];
    pthread_mutex_unlock(&sm->meta_mu);

    const char *arch = m.info.arch[0] ? m.info.arch : "unknown";
    int32_t tmax = (m.loaded_once && m.info.tmax > 0) ? m.info.tmax : sp->tmax;
    int32_t nl   = m.info.has_loopres ? m.info.loopres_effective_nl : m.info.nl;

    tripi_jb_puts(jb, "{\"modelfile\":\"FROM ");
    tripi_jb_puts(jb, sp->id);
    tripi_jb_printf(jb, "\",\"parameters\":\"num_ctx %d\",\"template\":", (int)tmax);
    tripi_jb_cstr(jb, m.active_template[0] ? m.active_template : arch);
    tripi_jb_puts(jb, ",\"details\":");
    sm_jb_ollama_details(jb, &m, sp);
    tripi_jb_puts(jb, ",\"model_info\":{\"general.architecture\":");
    tripi_jb_cstr(jb, arch);
    tripi_jb_printf(jb, ",\"%s.context_length\":%d", arch, (int)tmax);
    if (m.info.H > 0)     tripi_jb_printf(jb, ",\"%s.embedding_length\":%d", arch, (int)m.info.H);
    if (nl > 0)           tripi_jb_printf(jb, ",\"%s.block_count\":%d", arch, (int)nl);
    if (m.info.NH > 0)    tripi_jb_printf(jb, ",\"%s.attention.head_count\":%d", arch, (int)m.info.NH);
    if (m.info.NKV > 0)   tripi_jb_printf(jb, ",\"%s.attention.head_count_kv\":%d", arch, (int)m.info.NKV);
    if (m.info.vocab > 0) tripi_jb_printf(jb, ",\"%s.vocab_size\":%d", arch, (int)m.info.vocab);

    tripi_jb_puts(jb, "},\"capabilities\":[");
    bool first_cap = true;
    if (sp->role == TRIPI_MODEL_ROLE_EMBED_STATIC || sp->role == TRIPI_MODEL_ROLE_EMBED) {
        tripi_jb_puts(jb, "\"embedding\"");
        first_cap = false;
    } else if (sp->role == TRIPI_MODEL_ROLE_RERANK) {
        tripi_jb_puts(jb, "\"rerank\"");
        first_cap = false;
    } else if (sp->role == TRIPI_MODEL_ROLE_IMAGE) {
        tripi_jb_puts(jb, "\"image\"");
        first_cap = false;
    } else {
        tripi_jb_puts(jb, "\"completion\"");
        first_cap = false;
    }
    if (m.has_vision) {
        if (!first_cap) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "\"vision\"");
        first_cap = false;
    }
    if (m.has_tools &&
        sp->role != TRIPI_MODEL_ROLE_EMBED_STATIC &&
        sp->role != TRIPI_MODEL_ROLE_EMBED &&
        sp->role != TRIPI_MODEL_ROLE_RERANK &&
        sp->role != TRIPI_MODEL_ROLE_IMAGE) {
        if (!first_cap) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "\"tools\"");
    }
    tripi_jb_putc(jb, ']');

    if (!sm->is_legacy_single) {
        tripi_jb_puts(jb, ",\"state\":");
        tripi_jb_cstr(jb, tripi_model_state_name(snap.state));
        tripi_jb_printf(jb, ",\"loaded\":%s,\"generation\":%llu,\"role\":",
                        (snap.state == TRIPI_MODEL_STATE_READY) ? "true" : "false",
                        (unsigned long long)snap.generation);
        tripi_jb_cstr(jb, tripi_model_role_name(sp->role));
    }
    tripi_jb_putc(jb, '}');

    if (out_http_status) *out_http_status = 200;
    return 0;
}

/* ============================================================================
 * H3 Per-Model Metrics Sync, Bounded JSON/Prom Extensions & /health Summary
 * ============================================================================ */

void tripi_server_models_note_runtime_stats(TriPiServerModels *sm,
                                            size_t entry_index,
                                            TriPiModelRuntime *rt,
                                            TriPiMetrics *metrics_opt) {
    if (!sm || !rt || entry_index >= TRIPI_CATALOG_MAX_MODELS) return;

    TriPiSchedStats sst;
    memset(&sst, 0, sizeof(sst));
    if (rt->sched) tripi_scheduler_stats(rt->sched, &sst);

    uint64_t ptok_hits = 0u, ptok_misses = 0u;
    sm_prefix_cache_stats(&rt->prefix_cache, &ptok_hits, &ptok_misses);

    TriPiSpecGateStats sg;
    memset(&sg, 0, sizeof(sg));
    if (rt->eng && sm->factory.get_spec_gate_stats) {
        sm->factory.get_spec_gate_stats(rt->eng, &sg, sm->factory.user);
    }

    /* Compute monotonic deltas under rt->stat_mu and mirror into global H3 counters */
    uint64_t d_ph = 0u, d_pm = 0u, d_ps = 0u, d_pe = 0u, d_peb = 0u;
    uint64_t d_pth = 0u, d_ptm = 0u;
    uint64_t d_dh = 0u, d_ds = 0u, d_dr = 0u;
    uint64_t d_sp = 0u, d_sc = 0u;
    uint64_t d_sgp = 0u, d_sgc = 0u, d_sgs = 0u, d_sgr = 0u, d_sgo = 0u;
    uint64_t d_qrg = 0u, d_qrt = 0u, d_qrs = 0u, d_qto = 0u;

    pthread_mutex_lock(&rt->stat_mu);
    if (sst.prefix_hits > rt->sync_prefix_hits)                 { d_ph  = sst.prefix_hits - rt->sync_prefix_hits; rt->sync_prefix_hits = sst.prefix_hits; }
    if (sst.prefix_misses > rt->sync_prefix_misses)             { d_pm  = sst.prefix_misses - rt->sync_prefix_misses; rt->sync_prefix_misses = sst.prefix_misses; }
    if (sst.prefix_saves > rt->sync_prefix_saves)               { d_ps  = sst.prefix_saves - rt->sync_prefix_saves; rt->sync_prefix_saves = sst.prefix_saves; }
    if (sst.prefix_evictions > rt->sync_prefix_evictions)       { d_pe  = sst.prefix_evictions - rt->sync_prefix_evictions; rt->sync_prefix_evictions = sst.prefix_evictions; }
    if (sst.prefix_evict_blocked > rt->sync_prefix_evict_blocked) { d_peb = sst.prefix_evict_blocked - rt->sync_prefix_evict_blocked; rt->sync_prefix_evict_blocked = sst.prefix_evict_blocked; }
    if (ptok_hits > rt->sync_ptok_hits)                         { d_pth = ptok_hits - rt->sync_ptok_hits; rt->sync_ptok_hits = ptok_hits; }
    if (ptok_misses > rt->sync_ptok_misses)                     { d_ptm = ptok_misses - rt->sync_ptok_misses; rt->sync_ptok_misses = ptok_misses; }
    if (sst.disk_ckpt_hits > rt->sync_disk_hits)                { d_dh  = sst.disk_ckpt_hits - rt->sync_disk_hits; rt->sync_disk_hits = sst.disk_ckpt_hits; }
    if (sst.disk_ckpt_saves > rt->sync_disk_saves)              { d_ds  = sst.disk_ckpt_saves - rt->sync_disk_saves; rt->sync_disk_saves = sst.disk_ckpt_saves; }
    if (sst.disk_ckpt_rejects > rt->sync_disk_rejects)          { d_dr  = sst.disk_ckpt_rejects - rt->sync_disk_rejects; rt->sync_disk_rejects = sst.disk_ckpt_rejects; }
    if (sst.sse_pauses > rt->sync_sse_pauses)                   { d_sp  = sst.sse_pauses - rt->sync_sse_pauses; rt->sync_sse_pauses = sst.sse_pauses; }
    if (sst.sse_cancels > rt->sync_sse_cancels)                 { d_sc  = sst.sse_cancels - rt->sync_sse_cancels; rt->sync_sse_cancels = sst.sse_cancels; }
    if (sg.passes > rt->sync_spec_passes)                       { d_sgp = sg.passes - rt->sync_spec_passes; rt->sync_spec_passes = sg.passes; }
    if (sg.committed > rt->sync_spec_committed)                 { d_sgc = sg.committed - rt->sync_spec_committed; rt->sync_spec_committed = sg.committed; }
    if (sg.skipped_steps > rt->sync_spec_skipped)               { d_sgs = sg.skipped_steps - rt->sync_spec_skipped; rt->sync_spec_skipped = sg.skipped_steps; }
    if (sg.reprobes > rt->sync_spec_reprobes)                   { d_sgr = sg.reprobes - rt->sync_spec_reprobes; rt->sync_spec_reprobes = sg.reprobes; }
    if (sg.off_events > rt->sync_spec_off)                      { d_sgo = sg.off_events - rt->sync_spec_off; rt->sync_spec_off = sg.off_events; }
    if (sst.queue_rejections_global > rt->sync_qrej_global)     { d_qrg = sst.queue_rejections_global - rt->sync_qrej_global; rt->sync_qrej_global = sst.queue_rejections_global; }
    if (sst.queue_rejections_tenant > rt->sync_qrej_tenant)     { d_qrt = sst.queue_rejections_tenant - rt->sync_qrej_tenant; rt->sync_qrej_tenant = sst.queue_rejections_tenant; }
    if (sst.queue_rejections_shutdown > rt->sync_qrej_shutdown) { d_qrs = sst.queue_rejections_shutdown - rt->sync_qrej_shutdown; rt->sync_qrej_shutdown = sst.queue_rejections_shutdown; }
    if (sst.queue_timeouts > rt->sync_qtimeouts)                { d_qto = sst.queue_timeouts - rt->sync_qtimeouts; rt->sync_qtimeouts = sst.queue_timeouts; }
    pthread_mutex_unlock(&rt->stat_mu);

    if (metrics_opt) {
        if (d_ph)  tripi_metrics_inc_prefix_hit(metrics_opt, d_ph);
        if (d_pm)  tripi_metrics_inc_prefix_miss(metrics_opt, d_pm);
        if (d_ps)  tripi_metrics_inc_prefix_save(metrics_opt, d_ps);
        if (d_pe)  tripi_metrics_inc_prefix_eviction(metrics_opt, d_pe);
        if (d_peb) tripi_metrics_inc_prefix_evict_blocked(metrics_opt, d_peb);
        if (d_pth) tripi_metrics_inc_prefix_tok_hit(metrics_opt, d_pth);
        if (d_ptm) tripi_metrics_inc_prefix_tok_miss(metrics_opt, d_ptm);
        if (d_dh)  tripi_metrics_inc_disk_ckpt_hit(metrics_opt, d_dh);
        if (d_ds)  tripi_metrics_inc_disk_ckpt_save(metrics_opt, d_ds);
        if (d_dr)  tripi_metrics_inc_disk_ckpt_reject(metrics_opt, d_dr);
        if (d_sp)  tripi_metrics_inc_stream_stall(metrics_opt, d_sp);
        if (d_sc)  tripi_metrics_inc_stream_cancel(metrics_opt, d_sc);
        if (d_sgp || d_sgc || d_sgs || d_sgr || d_sgo) {
            tripi_metrics_add_spec_stats(metrics_opt, 0u, 0u, d_sgc, d_sgp, d_sgs, d_sgr, d_sgo);
        }
    }

    pthread_mutex_lock(&sm->meta_mu);
    SMSlotMeta *m = &sm->slot_meta[entry_index];
    m->kv_bytes            = rt->info.kv_bytes;
    m->effective_batch_cap = sst.effective_batch_cap;
    m->compat_batch_cap    = sst.compat_batch_cap;
    m->active_requests     = sst.active_requests;
    m->queued_requests     = sst.queued_requests;
    m->queue_capacity      = (sst.max_queued_cap > 0) ? sst.max_queued_cap : rt->max_queued;
    m->max_observed_batch  = sst.max_observed_batch;
    m->spec_k_current      = sst.spec_k_current;
    m->batched_steps       = sst.batched_steps;
    m->batched_tokens      = sst.batched_tokens;
    m->single_to_batch_migrations = sst.single_to_batch_migrations;
    m->mixed_prefill_decode_steps = sst.mixed_prefill_decode_steps;
    m->meminfo_reads       = sst.meminfo_reads;
    m->meminfo_cache_hits  = sst.meminfo_cache_hits;
    m->prefix_entries      = sst.prefix_entries;
    m->prefix_pinned       = sst.prefix_pinned;
    m->disk_ckpt_last_bytes = sst.disk_ckpt_last_bytes;
    m->adaptive_b_enabled  = sst.adaptive_b_enabled;
    m->adaptive_b_class    = sst.adaptive_b_class;
    m->adaptive_b_switches = sst.adaptive_b_switches;
    for (int i = 0; i < 4; i++) {
        m->adaptive_b_mean_b[i]  = sst.mean_b_class[i];
        m->adaptive_b_samples[i] = sst.samples_class[i];
    }
    m->spec_gate_ratio_x1000 = sg.last_ratio_x1000;
    m->queue_rejections_total += (d_qrg + d_qrt + d_qrs);
    m->queue_timeouts_total   += d_qto;
    pthread_mutex_unlock(&sm->meta_mu);
}

void tripi_server_models_note_queue_rejection(TriPiServerModels *sm,
                                              size_t entry_index,
                                              bool is_timeout) {
    if (!sm || entry_index >= TRIPI_CATALOG_MAX_MODELS) return;
    pthread_mutex_lock(&sm->meta_mu);
    if (is_timeout) sm->slot_meta[entry_index].queue_timeouts_total++;
    else            sm->slot_meta[entry_index].queue_rejections_total++;
    pthread_mutex_unlock(&sm->meta_mu);
}

void tripi_server_models_sync_metrics(TriPiServerModels *sm,
                                      TriPiMetrics *metrics,
                                      const TriPiLifecycleStats *lst_opt,
                                      TriPiMetricsRuntimeGauges *io_gauges) {
    if (!sm || !sm->mgr) return;

    TriPiModelSnapshot snaps[TRIPI_CATALOG_MAX_MODELS];
    size_t n = tripi_model_manager_snapshot_all(sm->mgr, snaps, TRIPI_CATALOG_MAX_MODELS);
    if (n > TRIPI_CATALOG_MAX_MODELS) n = TRIPI_CATALOG_MAX_MODELS;

    TriPiModelManagerStats mstats;
    memset(&mstats, 0, sizeof(mstats));
    (void)tripi_model_manager_stats(sm->mgr, &mstats);

    SMSlotMeta meta_copy[TRIPI_CATALOG_MAX_MODELS];
    double drain_s = 0.0;
    pthread_mutex_lock(&sm->meta_mu);
    memcpy(meta_copy, sm->slot_meta, n * sizeof(SMSlotMeta));
    drain_s = sm->shutdown_drain_seconds;
    pthread_mutex_unlock(&sm->meta_mu);

    TriPiMetricsRuntimeGauges agg;
    if (io_gauges) agg = *io_gauges;
    else           memset(&agg, 0, sizeof(agg));

    agg.server_ram_budget_bytes   = mstats.ram_budget_bytes;
    agg.server_ram_reserved_bytes = mstats.total_reserved_bytes;
    agg.shutdown_drain_seconds    = drain_s;
    if (lst_opt) {
        agg.server_state = (TriPiMetricsServerState)lst_opt->state;
    }

    uint64_t total_kv = 0u;
    int total_active  = 0;
    int total_queued  = 0;
    int total_qcap    = 0;

    for (size_t i = 0u; i < n; i++) {
        const TriPiModelSnapshot *sn = &snaps[i];
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        const SMSlotMeta *m = &meta_copy[i];
        bool is_resident = (sn->state == TRIPI_MODEL_STATE_READY ||
                            sn->state == TRIPI_MODEL_STATE_DRAINING ||
                            sn->state == TRIPI_MODEL_STATE_RELOADING);

        int qcap = (m->queue_capacity > 0) ? m->queue_capacity : (sp ? sp->max_queued : 0);
        int qdep = is_resident ? m->queued_requests : 0;
        uint64_t kvb = is_resident ? m->kv_bytes : 0u;

        if (metrics) {
            TriPiMetricsModelSlotUpdate upd;
            memset(&upd, 0, sizeof(upd));
            upd.state                  = (TriPiMetricsModelState)sn->state;
            upd.generation             = sn->generation;
            upd.loads_total            = sn->load_count;
            upd.evictions_total        = sn->evict_count;
            upd.faults_total           = sn->fault_count;
            upd.active_leases          = sn->active_leases;
            upd.ram_reserved_bytes     = sn->reserved_bytes;
            upd.ram_actual_bytes       = sn->observed_bytes;
            upd.kv_bytes               = kvb;
            upd.queue_depth            = qdep;
            upd.queue_capacity         = qcap;
            upd.queue_rejections_total = m->queue_rejections_total;
            upd.queue_timeouts_total   = m->queue_timeouts_total;
            tripi_metrics_update_model_slot(metrics, sn->id, &upd);
        }

        total_qcap += qcap;
        if (is_resident) {
            total_kv     += kvb;
            total_active += m->active_requests;
            total_queued += qdep;
            if (m->load_ms > agg.load_ms) agg.load_ms = m->load_ms;
            if (m->effective_batch_cap > agg.effective_batch_cap) agg.effective_batch_cap = m->effective_batch_cap;
            if (m->compat_batch_cap > agg.compat_batch_cap) agg.compat_batch_cap = m->compat_batch_cap;
            if (m->max_observed_batch > agg.max_observed_batch) agg.max_observed_batch = m->max_observed_batch;
            if (m->spec_k_current > agg.spec_k_current) agg.spec_k_current = m->spec_k_current;
            agg.batched_steps              += m->batched_steps;
            agg.batched_tokens             += m->batched_tokens;
            agg.single_to_batch_migrations += m->single_to_batch_migrations;
            agg.mixed_prefill_decode_steps += m->mixed_prefill_decode_steps;
            agg.meminfo_reads              += m->meminfo_reads;
            agg.meminfo_cache_hits         += m->meminfo_cache_hits;
            agg.prefix_entries             += m->prefix_entries;
            agg.prefix_pinned              += m->prefix_pinned;
            if (m->disk_ckpt_last_bytes > agg.disk_ckpt_last_bytes) {
                agg.disk_ckpt_last_bytes = m->disk_ckpt_last_bytes;
            }
            if (m->adaptive_b_enabled) {
                agg.adaptive_b_enabled  = 1;
                agg.adaptive_b_class    = m->adaptive_b_class;
                agg.adaptive_b_switches += m->adaptive_b_switches;
                for (int c = 0; c < 4; c++) {
                    agg.adaptive_b_mean_b[c]  = m->adaptive_b_mean_b[c];
                    agg.adaptive_b_samples[c] += m->adaptive_b_samples[c];
                }
            }
            if (m->spec_gate_ratio_x1000 > agg.spec_gate_ratio_x1000) {
                agg.spec_gate_ratio_x1000 = m->spec_gate_ratio_x1000;
            }
        }
    }

    agg.kv_used_bytes     = total_kv;
    agg.kv_capacity_bytes = total_kv;
    agg.active_requests   = total_active;
    agg.queued_requests   = total_queued;
    agg.queue_capacity    = total_qcap;

    if (metrics) {
        tripi_metrics_set_runtime_gauges(metrics, &agg);
    }
    if (io_gauges) {
        *io_gauges = agg;
    }
}

/* Safe snprintf-semantics append helper for bounded metrics formatters */
typedef struct {
    char  *buf;
    size_t cap;
    size_t total;
} SMFmtBuf;

static void sm_fb_vprintf(SMFmtBuf *fb, const char *fmt, va_list ap) {
    char *dst = (fb->buf && fb->total < fb->cap) ? (fb->buf + fb->total) : NULL;
    size_t rem = (fb->buf && fb->total < fb->cap) ? (fb->cap - fb->total) : 0u;
    int n = vsnprintf(dst, rem, fmt, ap);
    if (n > 0) fb->total += (size_t)n;
}

static void sm_fb_printf(SMFmtBuf *fb, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    sm_fb_vprintf(fb, fmt, ap);
    va_end(ap);
}

static void sm_fb_json_str(SMFmtBuf *fb, const char *s) {
    sm_fb_printf(fb, "\"");
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            if (c == '"' || c == '\\') sm_fb_printf(fb, "\\%c", (char)c);
            else if (c < 0x20u)        sm_fb_printf(fb, "\\u%04x", (unsigned)c);
            else                       sm_fb_printf(fb, "%c", (char)c);
        }
    }
    sm_fb_printf(fb, "\"");
}

size_t tripi_server_models_format_metrics_json_ext(TriPiServerModels *sm,
                                                   char *out, size_t out_cap) {
    SMFmtBuf fb = { out, out_cap, 0u };
    if (out && out_cap > 0u) out[0] = '\0';
    if (!sm || !sm->mgr) return 0u;

    TriPiModelSnapshot snaps[TRIPI_CATALOG_MAX_MODELS];
    size_t n = tripi_model_manager_snapshot_all(sm->mgr, snaps, TRIPI_CATALOG_MAX_MODELS);
    if (n > TRIPI_CATALOG_MAX_MODELS) n = TRIPI_CATALOG_MAX_MODELS;

    TriPiModelManagerStats mstats;
    memset(&mstats, 0, sizeof(mstats));
    (void)tripi_model_manager_stats(sm->mgr, &mstats);

    SMSlotMeta meta_copy[TRIPI_CATALOG_MAX_MODELS];
    double drain_s = 0.0;
    pthread_mutex_lock(&sm->meta_mu);
    memcpy(meta_copy, sm->slot_meta, n * sizeof(SMSlotMeta));
    drain_s = sm->shutdown_drain_seconds;
    pthread_mutex_unlock(&sm->meta_mu);

    uint32_t dev_res = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (snaps[i].has_device_reservation) dev_res++;
    }

    sm_fb_printf(&fb,
        ",\"ram_budget_bytes\":%llu,\"ram_reserved_bytes\":%llu,\"ram_observed_bytes\":%llu"
        ",\"ram_high_water_bytes\":%llu,\"device_reservations\":%u"
        ",\"model_capacity_rejections_total\":%llu,\"model_device_rejections_total\":%llu"
        ",\"total_active_leases\":%u,\"shutdown_drain_seconds\":%.6f"
        ",\"models\":[",
        (unsigned long long)mstats.ram_budget_bytes,
        (unsigned long long)mstats.total_reserved_bytes,
        (unsigned long long)mstats.total_observed_bytes,
        (unsigned long long)mstats.reserved_high_water_bytes,
        (unsigned)dev_res,
        (unsigned long long)mstats.total_capacity_rejections,
        (unsigned long long)mstats.total_device_rejections,
        (unsigned)mstats.total_active_leases,
        (isfinite(drain_s) && drain_s >= 0.0) ? drain_s : 0.0);

    for (size_t i = 0u; i < n; i++) {
        const TriPiModelSnapshot *sn = &snaps[i];
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, i);
        const SMSlotMeta *m = &meta_copy[i];
        bool is_res = (sn->state == TRIPI_MODEL_STATE_READY ||
                       sn->state == TRIPI_MODEL_STATE_DRAINING ||
                       sn->state == TRIPI_MODEL_STATE_RELOADING);
        int qcap = (m->queue_capacity > 0) ? m->queue_capacity : (sp ? sp->max_queued : 0);

        if (i > 0u) sm_fb_printf(&fb, ",");
        sm_fb_printf(&fb, "{\"id\":");
        sm_fb_json_str(&fb, sn->id);
        sm_fb_printf(&fb, ",\"role\":");
        sm_fb_json_str(&fb, tripi_model_role_name(sn->role));
        sm_fb_printf(&fb, ",\"state\":");
        sm_fb_json_str(&fb, tripi_model_state_name(sn->state));
        sm_fb_printf(&fb,
            ",\"generation\":%llu,\"loads\":%llu,\"evictions\":%llu,\"faults\":%llu"
            ",\"active_leases\":%u,\"pinned\":%s,\"device_reserved\":%s"
            ",\"ram_reserved_bytes\":%llu,\"ram_observed_bytes\":%llu"
            ",\"queue_depth\":%d,\"queue_capacity\":%d"
            ",\"queue_rejections\":%llu,\"queue_timeouts\":%llu}",
            (unsigned long long)sn->generation,
            (unsigned long long)sn->load_count,
            (unsigned long long)sn->evict_count,
            (unsigned long long)sn->fault_count,
            (unsigned)sn->active_leases,
            sn->pinned ? "true" : "false",
            sn->has_device_reservation ? "true" : "false",
            (unsigned long long)sn->reserved_bytes,
            (unsigned long long)sn->observed_bytes,
            is_res ? m->queued_requests : 0,
            qcap,
            (unsigned long long)m->queue_rejections_total,
            (unsigned long long)m->queue_timeouts_total);
    }
    sm_fb_printf(&fb, "]");
    return fb.total;
}

size_t tripi_server_models_format_metrics_prom_ext(TriPiServerModels *sm,
                                                   char *out, size_t out_cap) {
    SMFmtBuf fb = { out, out_cap, 0u };
    if (out && out_cap > 0u) out[0] = '\0';
    if (!sm || !sm->mgr) return 0u;

    TriPiModelSnapshot snaps[TRIPI_CATALOG_MAX_MODELS];
    size_t n = tripi_model_manager_snapshot_all(sm->mgr, snaps, TRIPI_CATALOG_MAX_MODELS);
    if (n > TRIPI_CATALOG_MAX_MODELS) n = TRIPI_CATALOG_MAX_MODELS;

    TriPiModelManagerStats mstats;
    memset(&mstats, 0, sizeof(mstats));
    (void)tripi_model_manager_stats(sm->mgr, &mstats);

    sm_fb_printf(&fb,
        "# HELP tripi_model_slot_device_reserved Whether a bounded model slot holds a device reservation (0 or 1).\n"
        "# TYPE tripi_model_slot_device_reserved gauge\n");
    for (size_t i = 0u; i < n; i++) {
        char esc[TRIPI_METRICS_MODEL_ID_MAX * 2u + 8u];
        (void)tripi_metrics_escape_prom_label(snaps[i].id, esc, sizeof(esc));
        sm_fb_printf(&fb, "tripi_model_slot_device_reserved{model=\"%s\"} %d\n",
                     esc, snaps[i].has_device_reservation ? 1 : 0);
    }

    sm_fb_printf(&fb,
        "# HELP tripi_server_ram_observed_bytes Total observed RAM usage across resident models in bytes.\n"
        "# TYPE tripi_server_ram_observed_bytes gauge\n"
        "tripi_server_ram_observed_bytes %llu\n"
        "# HELP tripi_server_active_leases Total active generation-checked model leases across all slots.\n"
        "# TYPE tripi_server_active_leases gauge\n"
        "tripi_server_active_leases %u\n"
        "# HELP tripi_server_model_rejections_total Total model admission rejections by reason.\n"
        "# TYPE tripi_server_model_rejections_total counter\n"
        "tripi_server_model_rejections_total{reason=\"capacity\"} %llu\n"
        "tripi_server_model_rejections_total{reason=\"device\"} %llu\n",
        (unsigned long long)mstats.total_observed_bytes,
        (unsigned)mstats.total_active_leases,
        (unsigned long long)mstats.total_capacity_rejections,
        (unsigned long long)mstats.total_device_rejections);

    return fb.total;
}

void tripi_server_models_health_summary(TriPiServerModels *sm,
                                        TriPiServerHealthSummary *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    snprintf(out->primary_resolved_cfg_json, sizeof(out->primary_resolved_cfg_json), "{}");
    if (!sm || !sm->mgr) return;

    TriPiModelSnapshot snaps[TRIPI_CATALOG_MAX_MODELS];
    size_t n = tripi_model_manager_snapshot_all(sm->mgr, snaps, TRIPI_CATALOG_MAX_MODELS);
    if (n > TRIPI_CATALOG_MAX_MODELS) n = TRIPI_CATALOG_MAX_MODELS;

    TriPiModelManagerStats mstats;
    memset(&mstats, 0, sizeof(mstats));
    (void)tripi_model_manager_stats(sm->mgr, &mstats);

    SMSlotMeta meta_copy[TRIPI_CATALOG_MAX_MODELS];
    pthread_mutex_lock(&sm->meta_mu);
    memcpy(meta_copy, sm->slot_meta, n * sizeof(SMSlotMeta));
    pthread_mutex_unlock(&sm->meta_mu);

    out->is_legacy_single    = sm->is_legacy_single;
    out->models_configured   = n;
    out->models_loaded       = mstats.ready_count;
    out->models_loading      = mstats.loading_count;
    out->models_draining     = mstats.draining_count;
    out->models_faulted      = mstats.faulted_count;
    out->total_active_leases = mstats.total_active_leases;
    out->ram_budget_bytes    = mstats.ram_budget_bytes;
    out->ram_reserved_bytes  = mstats.total_reserved_bytes;
    out->ram_observed_bytes  = mstats.total_observed_bytes;

    size_t primary_idx = SIZE_MAX;
    for (size_t i = 0u; i < n; i++) {
        if (snaps[i].has_device_reservation) out->device_reservations++;
        if (primary_idx == SIZE_MAX && snaps[i].state == TRIPI_MODEL_STATE_READY) {
            primary_idx = i;
        }
    }
    if (primary_idx == SIZE_MAX && n > 0u) primary_idx = 0u;

    if (primary_idx != SIZE_MAX) {
        const TriPiCatalogModelSpec *sp = tripi_model_manager_spec_by_index(sm->mgr, primary_idx);
        const SMSlotMeta *m = &meta_copy[primary_idx];
        out->has_primary                 = true;
        snprintf(out->primary_model_id, sizeof(out->primary_model_id), "%s",
                 sp ? sp->id : snaps[primary_idx].id);
        out->primary_info                = m->info;
        if (out->primary_info.tmax <= 0 && sp) out->primary_info.tmax = sp->tmax;
        out->primary_has_mm              = m->has_vision;
        out->primary_mm_info             = m->mm_info;
        out->primary_is_image_gen        = m->is_image_gen;
        out->primary_supports_mkkv       = m->supports_mkkv;
        out->primary_supports_mkkv_kv_min_pos = m->supports_mkkv_kv_min_pos;
        out->primary_supports_mkkv_attn_sculpt = m->supports_mkkv_attn_sculpt;
        out->primary_effective_batch_cap = m->effective_batch_cap;
        snprintf(out->primary_resolved_cfg_json, sizeof(out->primary_resolved_cfg_json), "%s",
                 m->resolved_cfg_json[0] ? m->resolved_cfg_json : "{}");
    }
}
