// TriPi v4 Explicit Runtime, Owned TriPiExecutor Pool & Resource Accounting.
#define _GNU_SOURCE
#include "tripi_v4_internal.h"

#include <sched.h>
#include <stdlib.h>
#include <string.h>

#define V4_TLS_PIN_MAX 64

typedef struct {
    pthread_t         thread_id;
    uint64_t          pin_id;
    TriPiExecAffGuard guard;
} V4RuntimeAffEntry;

typedef struct {
    uint64_t pin_id;
    int      cpu_id;
} V4TlsPinRec;

typedef struct {
    TriPiExecAffGuard base_guard;
    int               depth;
    V4TlsPinRec       stack[V4_TLS_PIN_MAX];
} V4TlsPinState;

static _Atomic uint64_t      g_v4_rt_pin_seq = 0;
static _Thread_local V4TlsPinState g_v4_tls_pin;

static int v4_runtime_pin_disabled(void) {
    const char *e = getenv("TRIPI_NO_PIN");
    if (e && e[0] != '\0' && strcmp(e, "0") != 0 &&
        strcmp(e, "off") != 0 && strcmp(e, "false") != 0) {
        return 1;
    }
    return 0;
}

static void v4_repin_self_cpu(int cpu_id) {
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

typedef struct {
    TriPiV4TaskFn fn;
    void         *ctx;
    _Atomic int   used_nt;
} V4ParallelNtTrampoline;

static void v4_parallel_nt_trampoline(int tid, int nt, void *arg) {
    V4ParallelNtTrampoline *tr = (V4ParallelNtTrampoline *)arg;
    if (tid == 0) {
        atomic_store_explicit(&tr->used_nt, nt, memory_order_relaxed);
    }
    tr->fn(tid, nt, tr->ctx);
}

void *tripi_v4_alloc(TriPiRuntime *rt, size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    if (nbytes > SIZE_MAX - 63u) return NULL;
    size_t sz = (nbytes + 63u) & ~(size_t)63u;
    if (rt && rt->ram_limit_bytes > 0) {
        uint64_t cur = atomic_load_explicit(&rt->ram_used_bytes, memory_order_acquire);
        if ((uint64_t)sz > rt->ram_limit_bytes || cur > rt->ram_limit_bytes - (uint64_t)sz) return NULL;
    }
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    if (rt) {
        uint64_t now = atomic_fetch_add_explicit(&rt->ram_used_bytes, (uint64_t)sz, memory_order_acq_rel) + (uint64_t)sz;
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
        size_t sz = (nbytes + 63u) & ~(size_t)63u;
        atomic_fetch_sub_explicit(&rt->ram_used_bytes, (uint64_t)sz, memory_order_acq_rel);
    }
    free(ptr);
}

TriPiExecutor *tripi_runtime_executor(TriPiRuntime *rt) {
    return rt ? rt->exec : NULL;
}

void tripi_v4_parallel(TriPiRuntime *rt, TriPiV4TaskFn fn, void *ctx) {
    if (!fn) return;
    if (!rt || !rt->exec) {
        fn(0, 1, ctx);
        return;
    }
    int nt = atomic_load_explicit(&rt->nt, memory_order_acquire);
    if (nt <= 1) {
        fn(0, 1, ctx);
        return;
    }
    tripi_executor_dispatch(rt->exec, fn, ctx);
}

int tripi_v4_parallel_nt(TriPiRuntime *rt, TriPiV4TaskFn fn, void *ctx) {
    if (!fn) return 0;
    if (!rt || !rt->exec) {
        fn(0, 1, ctx);
        return 1;
    }
    int nt = atomic_load_explicit(&rt->nt, memory_order_acquire);
    if (nt <= 1) {
        fn(0, 1, ctx);
        return 1;
    }
    V4ParallelNtTrampoline tr;
    tr.fn  = fn;
    tr.ctx = ctx;
    atomic_init(&tr.used_nt, 1);
    tripi_executor_dispatch(rt->exec, v4_parallel_nt_trampoline, &tr);
    int used = atomic_load_explicit(&tr.used_nt, memory_order_relaxed);
    return (used > 0) ? used : 1;
}

void tripi_v4_split_range_nt(const TriPiRuntime *rt, int tid, int nt, int total, int align, int *lo, int *hi) {
    if (!lo || !hi) return;
    if (total <= 0) {
        *lo = 0;
        *hi = 0;
        return;
    }
    if (nt <= 1) {
        *lo = 0;
        *hi = total;
        return;
    }
    if (rt && rt->exec) {
        tripi_executor_split_range(rt->exec, tid, nt, total, align, lo, hi);
        return;
    }
    if (align < 1) align = 1;
    int units = total / align;
    int u0 = (int)(((int64_t)units * tid) / nt);
    int u1 = (tid == nt - 1) ? total : ((int)(((int64_t)units * (tid + 1)) / nt) * align);
    *lo = u0 * align;
    *hi = u1;
    if (*lo > total) *lo = total;
    if (*hi > total) *hi = total;
    if (*hi < *lo) *hi = *lo;
}

void tripi_v4_split_range(const TriPiRuntime *rt, int tid, int total, int align, int *lo, int *hi) {
    int nt = rt ? atomic_load_explicit(&rt->nt, memory_order_acquire) : 1;
    tripi_v4_split_range_nt(rt, tid, nt, total, align, lo, hi);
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

    for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) {
        rt->cpu_ids[i] = (cfg && i < nt && cfg->cpu_ids[i] >= 0) ? cfg->cpu_ids[i] : -1;
    }

    if (pthread_mutex_init(&rt->aff_mu, NULL) != 0) {
        free(rt);
        return TRIPI_ENOMEM;
    }
    rt->aff_mu_init = 1;

    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads  = nt;
    ecfg.cpu_ids    = rt->cpu_ids;
    ecfg.spin_limit = 400000;
    ecfg.pin_caller = false;

    rt->exec = tripi_executor_create(&ecfg);
    if (!rt->exec) {
        pthread_mutex_destroy(&rt->aff_mu);
        free(rt);
        return TRIPI_ENOMEM;
    }
    {
        /* Disable per-slice clock_gettime telemetry on the hot inference path unless
         * explicitly requested via TRIPI_EXEC_PROFILE=1. */
        const char *prof_env = getenv("TRIPI_EXEC_PROFILE");
        bool prof_on = (prof_env && prof_env[0] && atoi(prof_env) != 0);
        tripi_executor_set_profiling(rt->exec, prof_on);
    }
    int spawned = tripi_executor_get_spawned_threads(rt->exec);
    rt->n_spawned = spawned;
    atomic_init(&rt->nt, spawned);
    rt->initialized = 1;
    if (rt->cpu_ids[0] >= 0 && !v4_runtime_pin_disabled()) {
        tripi_runtime_pin_caller(rt);
    }
    *out = rt;
    return TRIPI_OK;
}

void tripi_runtime_destroy(TriPiRuntime *rt) {
    if (!rt) return;
    if (rt->exec) {
        /* rt->exec runs with pin_caller=false; TriPiRuntime owns caller affinity via
         * rt->aff_entries / g_v4_tls_pin. Preserve caller affinity across executor
         * teardown so destroying an unpinned or already-restored runtime never clobbers
         * caller affinity back to a stale snapshot captured while another runtime was pinned. */
        cpu_set_t cur_aff;
        CPU_ZERO(&cur_aff);
        int have_aff = (pthread_getaffinity_np(pthread_self(), sizeof(cur_aff), &cur_aff) == 0);
        tripi_executor_destroy(rt->exec);
        rt->exec = NULL;
        if (have_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(cur_aff), &cur_aff);
    }
    tripi_runtime_restore_caller_affinity(rt);
    if (g_v4_tls_pin.depth > 0) {
        v4_repin_self_cpu(g_v4_tls_pin.stack[g_v4_tls_pin.depth - 1].cpu_id);
    }
    if (rt->aff_mu_init) {
        pthread_mutex_lock(&rt->aff_mu);
        free(rt->aff_entries);
        rt->aff_entries = NULL;
        rt->aff_len = 0;
        rt->aff_cap = 0;
        pthread_mutex_unlock(&rt->aff_mu);
        pthread_mutex_destroy(&rt->aff_mu);
        rt->aff_mu_init = 0;
    }
    free(rt);
}

int tripi_runtime_set_active_threads(TriPiRuntime *rt, int n_active) {
    if (!rt || !rt->initialized || !rt->exec) return TRIPI_EINVAL;
    int act = tripi_executor_set_active_threads(rt->exec, n_active);
    if (act <= 0) return TRIPI_EINVAL;
    atomic_store_explicit(&rt->nt, act, memory_order_release);
    return act;
}

int tripi_runtime_get_active_threads(const TriPiRuntime *rt) {
    if (!rt || !rt->initialized) return 0;
    return atomic_load_explicit(&rt->nt, memory_order_acquire);
}

int tripi_runtime_get_spawned_threads(const TriPiRuntime *rt) {
    if (!rt || !rt->initialized) return 0;
    return rt->n_spawned;
}

void tripi_runtime_pin_caller(TriPiRuntime *rt) {
    if (!rt || !rt->initialized || rt->cpu_ids[0] < 0) return;
    if (v4_runtime_pin_disabled()) return;
    pthread_t self = pthread_self();

    pthread_mutex_lock(&rt->aff_mu);
    V4RuntimeAffEntry *ents = (V4RuntimeAffEntry *)rt->aff_entries;
    for (size_t i = 0; i < rt->aff_len; i++) {
        if (pthread_equal(ents[i].thread_id, self)) {
            /* Already saved original affinity for this thread; re-pin to cpu_ids[0]
             * and promote to top of this thread's active runtime pin stack. */
            uint64_t pid = ents[i].pin_id;
            v4_repin_self_cpu(rt->cpu_ids[0]);
            for (int k = 0; k < g_v4_tls_pin.depth; k++) {
                if (g_v4_tls_pin.stack[k].pin_id == pid) {
                    V4TlsPinRec rec = g_v4_tls_pin.stack[k];
                    rec.cpu_id = rt->cpu_ids[0];
                    for (int m = k; m + 1 < g_v4_tls_pin.depth; m++) {
                        g_v4_tls_pin.stack[m] = g_v4_tls_pin.stack[m + 1];
                    }
                    g_v4_tls_pin.stack[g_v4_tls_pin.depth - 1] = rec;
                    break;
                }
            }
            pthread_mutex_unlock(&rt->aff_mu);
            return;
        }
    }
    TriPiExecAffGuard g;
    if (tripi_executor_aff_guard_enter(rt->cpu_ids[0], &g) != 0) {
        pthread_mutex_unlock(&rt->aff_mu);
        return;
    }
    if (rt->aff_len == rt->aff_cap) {
        size_t new_cap = (rt->aff_cap == 0u) ? 4u : (rt->aff_cap * 2u);
        V4RuntimeAffEntry *grown = (V4RuntimeAffEntry *)realloc(ents, new_cap * sizeof(V4RuntimeAffEntry));
        if (!grown) {
            (void)tripi_executor_aff_guard_leave(&g);
            pthread_mutex_unlock(&rt->aff_mu);
            return;
        }
        ents = grown;
        rt->aff_entries = grown;
        rt->aff_cap = new_cap;
    }
    uint64_t pid = atomic_fetch_add_explicit(&g_v4_rt_pin_seq, 1u, memory_order_relaxed) + 1u;
    ents[rt->aff_len].thread_id = self;
    ents[rt->aff_len].pin_id    = pid;
    ents[rt->aff_len].guard     = g;
    rt->aff_len++;
    pthread_mutex_unlock(&rt->aff_mu);

    if (g_v4_tls_pin.depth == 0) {
        g_v4_tls_pin.base_guard = g;
    }
    if (g_v4_tls_pin.depth < V4_TLS_PIN_MAX) {
        g_v4_tls_pin.stack[g_v4_tls_pin.depth].pin_id = pid;
        g_v4_tls_pin.stack[g_v4_tls_pin.depth].cpu_id = rt->cpu_ids[0];
        g_v4_tls_pin.depth++;
    }
}

void tripi_runtime_restore_caller_affinity(TriPiRuntime *rt) {
    if (!rt || !rt->aff_mu_init) return;
    pthread_t self = pthread_self();
    TriPiExecAffGuard g;
    uint64_t pid = 0u;
    int found = 0;

    pthread_mutex_lock(&rt->aff_mu);
    V4RuntimeAffEntry *ents = (V4RuntimeAffEntry *)rt->aff_entries;
    for (size_t i = rt->aff_len; i > 0u; i--) {
        size_t idx = i - 1u;
        if (pthread_equal(ents[idx].thread_id, self)) {
            g     = ents[idx].guard;
            pid   = ents[idx].pin_id;
            found = 1;
            for (size_t j = idx; j + 1u < rt->aff_len; j++) {
                ents[j] = ents[j + 1u];
            }
            rt->aff_len--;
            break;
        }
    }
    pthread_mutex_unlock(&rt->aff_mu);

    if (found) {
        int stack_idx = -1;
        for (int k = g_v4_tls_pin.depth - 1; k >= 0; k--) {
            if (g_v4_tls_pin.stack[k].pin_id == pid) {
                stack_idx = k;
                break;
            }
        }
        if (stack_idx >= 0) {
            for (int m = stack_idx; m + 1 < g_v4_tls_pin.depth; m++) {
                g_v4_tls_pin.stack[m] = g_v4_tls_pin.stack[m + 1];
            }
            g_v4_tls_pin.depth--;
            if (g_v4_tls_pin.depth > 0) {
                /* Another runtime on this thread is still pinned (handles both LIFO & FIFO). */
                v4_repin_self_cpu(g_v4_tls_pin.stack[g_v4_tls_pin.depth - 1].cpu_id);
            } else {
                (void)tripi_executor_aff_guard_leave(&g_v4_tls_pin.base_guard);
            }
        } else {
            /* Overflow (> V4_TLS_PIN_MAX simultaneous runtimes): fall back to per-entry guard. */
            (void)tripi_executor_aff_guard_leave(&g);
        }
    }
}

int tripi_runtime_stats(const TriPiRuntime *rt, TriPiRuntimeStats *out) {
    if (!rt || !out) return TRIPI_EINVAL;
    memset(out, 0, sizeof(*out));
    out->abi_version     = TRIPI_V4_ABI_VERSION;
    out->struct_size     = sizeof(TriPiRuntimeStats);
    out->worker_count    = (uint32_t)atomic_load_explicit(&rt->nt, memory_order_acquire);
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
