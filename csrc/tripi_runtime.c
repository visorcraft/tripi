// TriPi v4 Explicit Runtime, Owned TriPiExecutor Pool & Resource Accounting.
#define _GNU_SOURCE
#include "tripi_v4_internal.h"

#include <stdlib.h>
#include <string.h>

void *tripi_v4_alloc(TriPiRuntime *rt, size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~63u;
    if (rt && rt->ram_limit_bytes > 0) {
        uint64_t cur = atomic_load_explicit(&rt->ram_used_bytes, memory_order_acquire);
        if (cur + sz > rt->ram_limit_bytes) return NULL;
    }
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    if (rt) {
        uint64_t now = atomic_fetch_add_explicit(&rt->ram_used_bytes, sz, memory_order_acq_rel) + sz;
        uint64_t prev = atomic_load_explicit(&rt->ram_peak_bytes, memory_order_relaxed);
        while (now > prev &&
               !atomic_compare_exchange_weak_explicit(&rt->ram_peak_bytes, &prev, now,
                                                      memory_order_release, memory_order_relaxed)) {
        }
    }
    return p;
}

void tripi_v4_free(TriPiRuntime *rt, void *ptr, size_t nbytes) {
    if (!ptr) return;
    if (rt && nbytes > 0) {
        size_t sz = (nbytes + 63u) & ~63u;
        atomic_fetch_sub_explicit(&rt->ram_used_bytes, sz, memory_order_acq_rel);
    }
    free(ptr);
}

void tripi_v4_parallel(TriPiRuntime *rt, TriPiV4TaskFn fn, void *ctx) {
    if (!fn) return;
    if (!rt || !rt->exec || rt->nt <= 1) {
        fn(0, 1, ctx);
        return;
    }
    tripi_executor_dispatch(rt->exec, fn, ctx);
}

void tripi_v4_split_range(const TriPiRuntime *rt, int tid, int total, int align, int *lo, int *hi) {
    if (!lo || !hi) return;
    if (!rt || !rt->exec || rt->nt <= 1) {
        *lo = 0;
        *hi = total;
        return;
    }
    tripi_executor_split_range(rt->exec, tid, rt->nt, total, align, lo, hi);
}

uint32_t tripi_v4_abi_version(void) {
    return TRIPI_V4_ABI_VERSION;
}

int tripi_runtime_create(const TriPiRuntimeConfig *cfg, TriPiRuntime **out) {
    if (!out) return TRIPI_EINVAL;
    *out = NULL;
    if (cfg && cfg->struct_size != 0 && cfg->struct_size != sizeof(TriPiRuntimeConfig)) {
        return TRIPI_EINVAL;
    }
    if (cfg && cfg->abi_version != 0 && cfg->abi_version != TRIPI_V4_ABI_VERSION) {
        return TRIPI_EINVAL;
    }

    TriPiRuntime *rt = (TriPiRuntime *)calloc(1, sizeof(TriPiRuntime));
    if (!rt) return TRIPI_ENOMEM;

    int nt = (cfg && cfg->worker_count > 0) ? (int)cfg->worker_count : 4;
    if (nt < 1) nt = 1;
    if (nt > TRIPI_V4_MAX_THREADS) nt = TRIPI_V4_MAX_THREADS;
    if (nt > TRIPI_EXEC_MAX_THREADS) nt = TRIPI_EXEC_MAX_THREADS;
    rt->ram_limit_bytes = cfg ? cfg->ram_limit_bytes : 0;
    rt->cma_limit_bytes = cfg ? cfg->cma_limit_bytes : 0;

    for (int i = 0; i < nt; i++) {
        rt->cpu_ids[i] = (cfg && cfg->cpu_ids[i] >= 0) ? cfg->cpu_ids[i] : -1;
    }

    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads  = nt;
    ecfg.cpu_ids    = rt->cpu_ids;
    ecfg.spin_limit = 400000;
    ecfg.pin_caller = false;

    rt->exec = tripi_executor_create(&ecfg);
    if (!rt->exec) {
        free(rt);
        return TRIPI_ENOMEM;
    }
    rt->nt = tripi_executor_get_spawned_threads(rt->exec);
    rt->initialized = 1;
    *out = rt;
    return TRIPI_OK;
}

void tripi_runtime_destroy(TriPiRuntime *rt) {
    if (!rt) return;
    tripi_executor_destroy(rt->exec);
    rt->exec = NULL;
    free(rt);
}

int tripi_runtime_stats(const TriPiRuntime *rt, TriPiRuntimeStats *out) {
    if (!rt || !out) return TRIPI_EINVAL;
    memset(out, 0, sizeof(*out));
    out->abi_version     = TRIPI_V4_ABI_VERSION;
    out->struct_size     = sizeof(TriPiRuntimeStats);
    out->worker_count    = (uint32_t)rt->nt;
    out->live_models     = atomic_load_explicit(&rt->live_models, memory_order_acquire);
    out->live_workspaces = atomic_load_explicit(&rt->live_workspaces, memory_order_acquire);
    out->live_sequences  = atomic_load_explicit(&rt->live_sequences, memory_order_acquire);
    out->live_snapshots  = atomic_load_explicit(&rt->live_snapshots, memory_order_acquire);
    out->ram_used_bytes  = atomic_load_explicit(&rt->ram_used_bytes, memory_order_acquire);
    out->ram_peak_bytes  = atomic_load_explicit(&rt->ram_peak_bytes, memory_order_acquire);
    out->ram_limit_bytes = rt->ram_limit_bytes;
    out->cma_used_bytes  = atomic_load_explicit(&rt->cma_used_bytes, memory_order_acquire);
    out->cma_limit_bytes = rt->cma_limit_bytes;
    return TRIPI_OK;
}
