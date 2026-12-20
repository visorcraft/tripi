/*
 * tripi_executor.c - R8 Shared CPU Runtime Executor implementation.
 */
#define _GNU_SOURCE
#include "tripi_executor.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t exec_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void exec_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    sched_yield();
#endif
}

static void exec_pin_cpu(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

/* Per-thread saved affinity table keyed by unique monotonic executor ID so
 * multiple executors on the same thread save/restore independently without ABA. */
#define EXEC_TLS_AFF_CAP 8
typedef struct {
    uint64_t  id;
    cpu_set_t saved;
} ExecTlsAffSlot;

static _Atomic uint64_t       g_exec_next_id = 1u;
static _Thread_local ExecTlsAffSlot g_exec_tls_aff[EXEC_TLS_AFF_CAP];
static _Thread_local int            g_exec_tls_aff_len = 0;

static bool exec_save_tls_affinity_once(uint64_t exec_id) {
    if (exec_id == 0u) return false;
    for (int i = 0; i < g_exec_tls_aff_len; i++) {
        if (g_exec_tls_aff[i].id == exec_id) return true;
    }
    if (g_exec_tls_aff_len >= EXEC_TLS_AFF_CAP) return false;
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0) {
        g_exec_tls_aff[g_exec_tls_aff_len].id    = exec_id;
        g_exec_tls_aff[g_exec_tls_aff_len].saved = cur;
        g_exec_tls_aff_len++;
        return true;
    }
    return false;
}

static double exec_sysfs_cpu_weight(int cpu) {
    if (cpu < 0) return 1.0;
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    FILE *f = fopen(path, "r");
    double mhz = 2300.0;
    if (f) {
        long khz = 0;
        if (fscanf(f, "%ld", &khz) == 1 && khz > 0) mhz = (double)khz / 1000.0;
        fclose(f);
    }
    if (mhz >= 2450.0) mhz *= 1.025;
    return mhz;
}

struct TriPiExecutor {
    uint64_t         exec_id;
    int              spawned_threads;
    _Atomic int      active_threads;
    int              spin_limit;
    bool             pin_caller;
    int              cpu_ids[TRIPI_EXEC_MAX_THREADS];
    double           weights[TRIPI_EXEC_MAX_THREADS];
    double           w_pref[TRIPI_EXEC_MAX_THREADS + 1];

    pthread_mutex_t  aff_mu;
    bool             has_saved_affinity;
    cpu_set_t        saved_caller_affinity;
    pthread_t        saved_caller_owner;

    pthread_t        threads[TRIPI_EXEC_MAX_THREADS];
    int              n_worker_threads;

    pthread_mutex_t  dispatch_mu;
    pthread_mutex_t  sleep_mu;
    pthread_cond_t   sleep_cv;

    _Atomic uint64_t gen;
    _Atomic int      stop;
    _Atomic int      done_cnt;
    _Atomic int      sleeping;

    /* Current epoch payload (written under dispatch_mu before gen++ release) */
    TriPiExecTaskFn        cur_fn;
    void                  *cur_ctx;
    const TriPiExecTaskItem *cur_items;
    int                    cur_n_items;
    int                    cur_nt;

    /* Telemetry */
    _Atomic uint64_t dispatch_calls;
    _Atomic uint64_t coarse_calls;
    _Atomic uint64_t total_tasks_run;
    _Atomic uint64_t sleep_events;
    _Atomic uint64_t wake_events;
    _Atomic uint64_t dispatch_overhead_ns;
    _Atomic uint64_t total_exec_ns;
    _Atomic uint64_t worker_busy_ns[TRIPI_EXEC_MAX_THREADS];
    uint64_t         epoch_busy_ns[TRIPI_EXEC_MAX_THREADS];
    double           max_imbalance_ratio; /* protected by dispatch_mu */
};

typedef struct {
    TriPiExecutor *ex;
    int            tid;
} ExecWorkerArg;

static void exec_recompute_prefix(TriPiExecutor *ex, int nt) {
    if (nt < 1) nt = 1;
    if (nt > ex->spawned_threads) nt = ex->spawned_threads;
    double sum = 0.0;
    for (int i = 0; i < nt; i++) {
        double w = (ex->weights[i] > 0.0 && isfinite(ex->weights[i])) ? ex->weights[i] : 1.0;
        sum += w;
    }
    if (!(sum > 0.0)) sum = (double)nt;
    ex->w_pref[0] = 0.0;
    double acc = 0.0;
    for (int i = 0; i < nt; i++) {
        double w = (ex->weights[i] > 0.0 && isfinite(ex->weights[i])) ? ex->weights[i] : 1.0;
        acc += w;
        ex->w_pref[i + 1] = acc / sum;
    }
    ex->w_pref[nt] = 1.0;
}

static void exec_run_worker_payload(TriPiExecutor *ex, int tid, int nt) {
    uint64_t t0 = exec_now_ns();
    if (ex->cur_items && ex->cur_n_items > 0) {
        for (int k = 0; k < ex->cur_n_items; k++) {
            if (ex->cur_items[k].fn) ex->cur_items[k].fn(tid, nt, ex->cur_items[k].ctx);
        }
        atomic_fetch_add_explicit(&ex->total_tasks_run, (uint64_t)ex->cur_n_items, memory_order_relaxed);
    } else if (ex->cur_fn) {
        ex->cur_fn(tid, nt, ex->cur_ctx);
        atomic_fetch_add_explicit(&ex->total_tasks_run, 1u, memory_order_relaxed);
    }
    uint64_t dt = exec_now_ns() - t0;
    ex->epoch_busy_ns[tid] = dt;
    atomic_fetch_add_explicit(&ex->worker_busy_ns[tid], dt, memory_order_relaxed);
}

static void *exec_worker_main(void *arg) {
    ExecWorkerArg *wa = (ExecWorkerArg *)arg;
    TriPiExecutor *ex = wa->ex;
    const int tid = wa->tid;
    free(wa);

    if (ex->cpu_ids[tid] >= 0) exec_pin_cpu(ex->cpu_ids[tid]);

    uint64_t my_gen = 0;
    while (!atomic_load_explicit(&ex->stop, memory_order_acquire)) {
        int spins = 0;
        while (atomic_load_explicit(&ex->gen, memory_order_acquire) == my_gen) {
            if (atomic_load_explicit(&ex->stop, memory_order_acquire)) return NULL;
            if (++spins < ex->spin_limit) {
                exec_cpu_relax();
            } else {
                pthread_mutex_lock(&ex->sleep_mu);
                atomic_fetch_add_explicit(&ex->sleeping, 1, memory_order_seq_cst);
                atomic_fetch_add_explicit(&ex->sleep_events, 1u, memory_order_relaxed);
                while (atomic_load_explicit(&ex->gen, memory_order_seq_cst) == my_gen &&
                       !atomic_load_explicit(&ex->stop, memory_order_acquire)) {
                    pthread_cond_wait(&ex->sleep_cv, &ex->sleep_mu);
                }
                atomic_fetch_sub_explicit(&ex->sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&ex->sleep_mu);
                spins = 0;
            }
        }
        my_gen = atomic_load_explicit(&ex->gen, memory_order_acquire);
        if (atomic_load_explicit(&ex->stop, memory_order_acquire)) return NULL;

        const int nt = ex->cur_nt;
        if (tid < nt) {
            exec_run_worker_payload(ex, tid, nt);
        }
        atomic_fetch_add_explicit(&ex->done_cnt, 1, memory_order_release);
    }
    return NULL;
}

void tripi_executor_config_default(TriPiExecutorConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_threads  = 4;
    cfg->spin_limit = 400000;
    cfg->pin_caller = false;
}

TriPiExecutor *tripi_executor_create(const TriPiExecutorConfig *cfg) {
    TriPiExecutorConfig lc;
    if (cfg) lc = *cfg;
    else     tripi_executor_config_default(&lc);

    int nt = lc.n_threads;
    if (nt < 1) nt = 1;
    if (nt > TRIPI_EXEC_MAX_THREADS) nt = TRIPI_EXEC_MAX_THREADS;

    TriPiExecutor *ex = (TriPiExecutor *)calloc(1, sizeof(TriPiExecutor));
    if (!ex) return NULL;
    ex->exec_id = atomic_fetch_add_explicit(&g_exec_next_id, 1u, memory_order_relaxed);

    ex->spawned_threads = nt;
    atomic_init(&ex->active_threads, nt);
    ex->spin_limit = (lc.spin_limit > 0) ? lc.spin_limit : 400000;
    ex->pin_caller = lc.pin_caller;

    pthread_mutex_init(&ex->aff_mu, NULL);
    CPU_ZERO(&ex->saved_caller_affinity);
    if (pthread_getaffinity_np(pthread_self(), sizeof(ex->saved_caller_affinity),
                               &ex->saved_caller_affinity) == 0) {
        ex->saved_caller_owner = pthread_self();
        ex->has_saved_affinity = true;
    }

    for (int i = 0; i < nt; i++) {
        ex->cpu_ids[i] = lc.cpu_ids ? lc.cpu_ids[i] : -1;
        if (lc.weights && lc.weights[i] > 0.0 && isfinite(lc.weights[i])) {
            ex->weights[i] = lc.weights[i];
        } else if (ex->cpu_ids[i] >= 0) {
            ex->weights[i] = exec_sysfs_cpu_weight(ex->cpu_ids[i]);
        } else {
            ex->weights[i] = 1.0;
        }
    }
    exec_recompute_prefix(ex, nt);

    pthread_mutex_init(&ex->dispatch_mu, NULL);
    pthread_mutex_init(&ex->sleep_mu, NULL);
    pthread_cond_init(&ex->sleep_cv, NULL);
    atomic_init(&ex->gen, 0u);
    atomic_init(&ex->stop, 0);
    atomic_init(&ex->done_cnt, 0);
    atomic_init(&ex->sleeping, 0);

    for (int t = 1; t < nt; t++) {
        ExecWorkerArg *wa = (ExecWorkerArg *)malloc(sizeof(ExecWorkerArg));
        if (!wa) {
            tripi_executor_destroy(ex);
            return NULL;
        }
        wa->ex  = ex;
        wa->tid = t;
        if (pthread_create(&ex->threads[t], NULL, exec_worker_main, wa) != 0) {
            free(wa);
            tripi_executor_destroy(ex);
            return NULL;
        }
        ex->n_worker_threads++;
    }
    return ex;
}

void tripi_executor_destroy(TriPiExecutor *ex) {
    if (!ex) return;
    atomic_store_explicit(&ex->stop, 1, memory_order_release);
    pthread_mutex_lock(&ex->sleep_mu);
    pthread_cond_broadcast(&ex->sleep_cv);
    pthread_mutex_unlock(&ex->sleep_mu);

    for (int t = 1; t <= ex->n_worker_threads; t++) {
        pthread_join(ex->threads[t], NULL);
    }
    (void)tripi_executor_restore_caller_affinity(ex);
    pthread_mutex_destroy(&ex->aff_mu);
    pthread_cond_destroy(&ex->sleep_cv);
    pthread_mutex_destroy(&ex->sleep_mu);
    pthread_mutex_destroy(&ex->dispatch_mu);
    free(ex);
}

int tripi_executor_set_active_threads(TriPiExecutor *ex, int active_threads) {
    if (!ex) return -1;
    if (active_threads < 1) active_threads = 1;
    if (active_threads > ex->spawned_threads) active_threads = ex->spawned_threads;
    pthread_mutex_lock(&ex->dispatch_mu);
    atomic_store_explicit(&ex->active_threads, active_threads, memory_order_release);
    exec_recompute_prefix(ex, active_threads);
    pthread_mutex_unlock(&ex->dispatch_mu);
    return active_threads;
}

int tripi_executor_get_spawned_threads(const TriPiExecutor *ex) {
    return ex ? ex->spawned_threads : 0;
}

int tripi_executor_get_active_threads(const TriPiExecutor *ex) {
    return ex ? atomic_load_explicit(&((TriPiExecutor *)ex)->active_threads, memory_order_acquire) : 0;
}

int tripi_executor_set_weights(TriPiExecutor *ex, const double *weights, int n_weights) {
    if (!ex || !weights || n_weights <= 0) return -1;
    pthread_mutex_lock(&ex->dispatch_mu);
    int n = (n_weights < ex->spawned_threads) ? n_weights : ex->spawned_threads;
    for (int i = 0; i < n; i++) {
        if (weights[i] > 0.0 && isfinite(weights[i])) ex->weights[i] = weights[i];
    }
    exec_recompute_prefix(ex, atomic_load_explicit(&ex->active_threads, memory_order_acquire));
    pthread_mutex_unlock(&ex->dispatch_mu);
    return 0;
}

void tripi_executor_split_range(const TriPiExecutor *ex, int tid, int nt,
                                int total, int align, int *lo, int *hi) {
    if (!lo || !hi) return;
    if (total <= 0) { *lo = 0; *hi = 0; return; }
    if (!ex || nt <= 1) { *lo = 0; *hi = total; return; }
    if (align < 1) align = 1;
    if (tid < 0) tid = 0;
    if (tid >= nt) { *lo = total; *hi = total; return; }

    int units = total / align;
    int act_nt = atomic_load_explicit(&ex->active_threads, memory_order_acquire);
    double p0, p1;
    if (nt == act_nt && nt <= TRIPI_EXEC_MAX_THREADS) {
        p0 = ex->w_pref[tid];
        p1 = ex->w_pref[tid + 1];
    } else {
        p0 = (double)tid / (double)nt;
        p1 = (double)(tid + 1) / (double)nt;
    }
    int u0 = (int)((double)units * p0 + 0.5);
    int u1 = (int)((double)units * p1 + 0.5);
    if (tid == 0) u0 = 0;
    if (tid == nt - 1) {
        *lo = u0 * align;
        *hi = total;
        return;
    }
    if (u1 < u0) u1 = u0;
    if (u1 > units) u1 = units;
    *lo = u0 * align;
    *hi = u1 * align;
}

static void exec_dispatch_impl(TriPiExecutor *ex, TriPiExecTaskFn fn, void *ctx,
                               const TriPiExecTaskItem *items, int n_items) {
    if (!ex) return;
    pthread_mutex_lock(&ex->dispatch_mu);
    const int nt = atomic_load_explicit(&ex->active_threads, memory_order_acquire);
    const uint64_t t_start = exec_now_ns();

    if (ex->pin_caller && ex->cpu_ids[0] >= 0) {
        if (exec_save_tls_affinity_once(ex->exec_id)) {
            exec_pin_cpu(ex->cpu_ids[0]);
        }
    }

    atomic_fetch_add_explicit(&ex->dispatch_calls, 1u, memory_order_relaxed);
    if (items && n_items > 0) {
        atomic_fetch_add_explicit(&ex->coarse_calls, 1u, memory_order_relaxed);
    }

    if (nt <= 1) {
        uint64_t t0 = exec_now_ns();
        if (items && n_items > 0) {
            for (int k = 0; k < n_items; k++) {
                if (items[k].fn) items[k].fn(0, 1, items[k].ctx);
            }
            atomic_fetch_add_explicit(&ex->total_tasks_run, (uint64_t)n_items, memory_order_relaxed);
        } else if (fn) {
            fn(0, 1, ctx);
            atomic_fetch_add_explicit(&ex->total_tasks_run, 1u, memory_order_relaxed);
        }
        uint64_t dt = exec_now_ns() - t0;
        atomic_fetch_add_explicit(&ex->worker_busy_ns[0], dt, memory_order_relaxed);
        atomic_fetch_add_explicit(&ex->total_exec_ns, exec_now_ns() - t_start, memory_order_relaxed);
        pthread_mutex_unlock(&ex->dispatch_mu);
        return;
    }

    ex->cur_fn      = fn;
    ex->cur_ctx     = ctx;
    ex->cur_items   = items;
    ex->cur_n_items = n_items;
    ex->cur_nt      = nt;
    for (int i = 0; i < nt; i++) ex->epoch_busy_ns[i] = 0u;

    atomic_store_explicit(&ex->done_cnt, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&ex->gen, 1u, memory_order_seq_cst);
    if (atomic_load_explicit(&ex->sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&ex->sleep_mu);
        pthread_cond_broadcast(&ex->sleep_cv);
        pthread_mutex_unlock(&ex->sleep_mu);
        atomic_fetch_add_explicit(&ex->wake_events, 1u, memory_order_relaxed);
    }

    exec_run_worker_payload(ex, 0, nt);

    const int need = ex->n_worker_threads;
    int wspins = 0;
    while (atomic_load_explicit(&ex->done_cnt, memory_order_acquire) < need) {
        if (++wspins >= 40000) {
            if (atomic_load_explicit(&ex->sleeping, memory_order_seq_cst) > 0) {
                pthread_mutex_lock(&ex->sleep_mu);
                pthread_cond_broadcast(&ex->sleep_cv);
                pthread_mutex_unlock(&ex->sleep_mu);
                atomic_fetch_add_explicit(&ex->wake_events, 1u, memory_order_relaxed);
            }
            wspins = 0;
        }
        exec_cpu_relax();
    }

    const uint64_t wall_ns = exec_now_ns() - t_start;
    atomic_fetch_add_explicit(&ex->total_exec_ns, wall_ns, memory_order_relaxed);

    uint64_t max_b = 0u, sum_b = 0u;
    for (int i = 0; i < nt; i++) {
        uint64_t b = ex->epoch_busy_ns[i];
        if (b > max_b) max_b = b;
        sum_b += b;
    }
    if (wall_ns > max_b) {
        atomic_fetch_add_explicit(&ex->dispatch_overhead_ns, wall_ns - max_b, memory_order_relaxed);
    }
    if (sum_b > 0u) {
        double mean_b = (double)sum_b / (double)nt;
        double ratio = (double)max_b / mean_b;
        if (ratio > ex->max_imbalance_ratio) ex->max_imbalance_ratio = ratio;
    }

    pthread_mutex_unlock(&ex->dispatch_mu);
}

void tripi_executor_dispatch(TriPiExecutor *ex, TriPiExecTaskFn fn, void *ctx) {
    if (!fn) return;
    if (!ex) { fn(0, 1, ctx); return; }
    exec_dispatch_impl(ex, fn, ctx, NULL, 0);
}

void tripi_executor_dispatch_coarse(TriPiExecutor *ex, const TriPiExecTaskItem *items, int n_items) {
    if (!items || n_items <= 0) return;
    if (!ex) {
        for (int k = 0; k < n_items; k++) {
            if (items[k].fn) items[k].fn(0, 1, items[k].ctx);
        }
        return;
    }
    exec_dispatch_impl(ex, NULL, NULL, items, n_items);
}

int tripi_executor_restore_caller_affinity(const TriPiExecutor *ex) {
    if (g_exec_tls_aff_len > 0) {
        int found = -1;
        if (!ex) {
            found = 0;
        } else {
            for (int i = g_exec_tls_aff_len - 1; i >= 0; i--) {
                if (g_exec_tls_aff[i].id == ex->exec_id) { found = i; break; }
            }
        }
        if (found >= 0) {
            cpu_set_t tls_set = g_exec_tls_aff[found].saved;
            for (int j = found; j + 1 < g_exec_tls_aff_len; j++) {
                g_exec_tls_aff[j] = g_exec_tls_aff[j + 1];
            }
            g_exec_tls_aff_len--;
            if (ex) {
                TriPiExecutor *m = (TriPiExecutor *)ex;
                pthread_mutex_lock(&m->aff_mu);
                if (m->has_saved_affinity && pthread_equal(pthread_self(), m->saved_caller_owner)) {
                    m->has_saved_affinity = false;
                }
                pthread_mutex_unlock(&m->aff_mu);
            }
            return pthread_setaffinity_np(pthread_self(), sizeof(tls_set), &tls_set) == 0 ? 0 : -1;
        }
    }
    if (!ex) return 0;
    TriPiExecutor *m = (TriPiExecutor *)ex;
    cpu_set_t set;
    bool do_restore = false;
    pthread_mutex_lock(&m->aff_mu);
    if (m->has_saved_affinity && pthread_equal(pthread_self(), m->saved_caller_owner)) {
        set = m->saved_caller_affinity;
        do_restore = true;
    }
    pthread_mutex_unlock(&m->aff_mu);
    if (!do_restore) return 0;
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0 ? 0 : -1;
}

void tripi_executor_get_stats(const TriPiExecutor *ex, TriPiExecutorStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ex) return;
    TriPiExecutor *m = (TriPiExecutor *)ex;
    pthread_mutex_lock(&m->dispatch_mu);
    out->spawned_threads            = m->spawned_threads;
    out->active_threads             = atomic_load_explicit(&m->active_threads, memory_order_acquire);
    out->dispatch_calls             = atomic_load_explicit(&m->dispatch_calls, memory_order_relaxed);
    out->coarse_calls               = atomic_load_explicit(&m->coarse_calls, memory_order_relaxed);
    out->total_tasks_run            = atomic_load_explicit(&m->total_tasks_run, memory_order_relaxed);
    out->sleep_events               = atomic_load_explicit(&m->sleep_events, memory_order_relaxed);
    out->wake_events                = atomic_load_explicit(&m->wake_events, memory_order_relaxed);
    out->dispatch_overhead_ns       = atomic_load_explicit(&m->dispatch_overhead_ns, memory_order_relaxed);
    out->total_exec_ns              = atomic_load_explicit(&m->total_exec_ns, memory_order_relaxed);
    for (int i = 0; i < m->spawned_threads; i++) {
        out->worker_busy_ns[i] = atomic_load_explicit(&m->worker_busy_ns[i], memory_order_relaxed);
    }
    out->max_worker_imbalance_ratio = m->max_imbalance_ratio;
    pthread_mutex_unlock(&m->dispatch_mu);
}

void tripi_executor_reset_stats(TriPiExecutor *ex) {
    if (!ex) return;
    pthread_mutex_lock(&ex->dispatch_mu);
    atomic_store_explicit(&ex->dispatch_calls, 0u, memory_order_relaxed);
    atomic_store_explicit(&ex->coarse_calls, 0u, memory_order_relaxed);
    atomic_store_explicit(&ex->total_tasks_run, 0u, memory_order_relaxed);
    atomic_store_explicit(&ex->sleep_events, 0u, memory_order_relaxed);
    atomic_store_explicit(&ex->wake_events, 0u, memory_order_relaxed);
    atomic_store_explicit(&ex->dispatch_overhead_ns, 0u, memory_order_relaxed);
    atomic_store_explicit(&ex->total_exec_ns, 0u, memory_order_relaxed);
    for (int i = 0; i < TRIPI_EXEC_MAX_THREADS; i++) {
        atomic_store_explicit(&ex->worker_busy_ns[i], 0u, memory_order_relaxed);
    }
    ex->max_imbalance_ratio = 0.0;
    pthread_mutex_unlock(&ex->dispatch_mu);
}
