/*
 * tripi_executor.c - Shared Non-Serializing Work-Stealing CPU Runtime Executor.
 *
 * Design:
 * - Zero global mutexes or global worker state: distinct TriPiExecutor handles run
 *   fully independently in parallel.
 * - Lock-free refcounted concurrent job slots (EXEC_MAX_ACTIVE_JOBS = 64): multiple
 *   threads submitting to ONE shared TriPiExecutor execute concurrently without coarse
 *   serialization; idle workers cooperatively steal slices round-robin across all
 *   active jobs, and callers help steal unclaimed slices of their own job (ensuring
 *   forward progress and nested-dispatch deadlock freedom).
 * - Handle-scoped per-thread affinity records (dynamically grown, freed on restore
 *   and destroy) plus explicit TriPiExecAffGuard: zero fixed TLS slot cap or leaks.
 * - CLOCK_MONOTONIC condvar, checked pthread/malloc error handling, zero abort()/exit().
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

_Static_assert(sizeof(((TriPiExecAffGuard *)0)->saved_mask) >= sizeof(cpu_set_t),
               "TriPiExecAffGuard saved_mask too small for cpu_set_t");

#define EXEC_MAX_ACTIVE_JOBS  64
#define EXEC_SLOT_STATUS_MASK 3ULL
#define EXEC_SLOT_FREE        0ULL
#define EXEC_SLOT_WRITING     1ULL
#define EXEC_SLOT_ACTIVE      2ULL
#define EXEC_SLOT_DRAIN       3ULL
#define EXEC_SLOT_REF_SHIFT   2
#define EXEC_SLOT_REF_INC     (1ULL << EXEC_SLOT_REF_SHIFT)
#define EXEC_SLOT_REF_MASK    0x3FFFFFFFULL
#define EXEC_SLOT_GEN_SHIFT   32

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

static inline uint64_t exec_double_to_u64(double v) {
    uint64_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline double exec_u64_to_double(uint64_t u) {
    double v = 0.0;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static void exec_pin_cpu(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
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

/* Handle-scoped saved caller affinity entry (freed on restore or destroy). */
typedef struct {
    pthread_t thread_id;
    cpu_set_t saved;
} ExecAffEntry;

/* Lock-free concurrent job slot (static slice==worker_tid or dynamic work-stealing). */
typedef struct {
    _Atomic uint64_t         state;          /* [63:32]=gen, [31:2]=refs, [1:0]=status */
    _Atomic int              hint_unclaimed; /* Exact upper bound on remaining unclaimed slices (dynamic mode) */
    _Atomic int              next_slice;     /* Atomic work-stealing cursor (dynamic/range mode) */
    _Atomic int              remaining;      /* Slices not yet finished */
    _Atomic int              is_static;      /* 1 => static slice==worker_tid (no dynamic stealing) */
    _Atomic uint8_t          static_pending[TRIPI_EXEC_MAX_THREADS]; /* Per-worker pending flag for static mode */

    /* Immutable while state == EXEC_SLOT_ACTIVE (published via release/acquire on state). */
    int                      n_slices;
    _Atomic int              nt_arg;
    int                      snap_nt;
    double                   snap_w_pref[TRIPI_EXEC_MAX_THREADS + 1];
    bool                     is_range;
    bool                     do_prof;
    TriPiExecTaskFn          fn;
    void                    *ctx;
    const TriPiExecTaskItem *items;
    int                      n_items;
    TriPiExecRangeFn         range_fn;
    int                      range_total;
    int                      range_chunk;

    _Atomic uint64_t         slice_busy_ns[TRIPI_EXEC_MAX_THREADS];
} ExecJobSlot;

/* Per-thread active dispatch frame stack so all sibling workers in one dispatch
 * split ranges using that dispatch's immutable (nt, w_pref[]) snapshot. */
typedef struct ExecActiveFrame {
    const TriPiExecutor    *ex;
    int                     nt;
    const double           *w_pref;
    struct ExecActiveFrame *prev;
} ExecActiveFrame;

static _Thread_local ExecActiveFrame *g_exec_tls_frame = NULL;

struct TriPiExecutor {
    int              spawned_threads;
    _Atomic int      active_threads;
    int              spin_limit;
    bool             pin_caller;
    int              cpu_ids[TRIPI_EXEC_MAX_THREADS];

    /* Configuration (weights & prefix table; seqlock for lock-free hot-path snapshot) */
    pthread_mutex_t  cfg_mu;
    bool             cfg_mu_init;
    _Atomic uint64_t cfg_seq;
    double           weights[TRIPI_EXEC_MAX_THREADS];
    _Atomic uint64_t w_pref_bits[TRIPI_EXEC_MAX_THREADS + 1];

    /* Handle-scoped affinity restoration table (zero fixed TLS cap) */
    pthread_mutex_t  aff_mu;
    bool             aff_mu_init;
    bool             has_saved_affinity;
    cpu_set_t        saved_caller_affinity;
    pthread_t        saved_caller_owner;
    ExecAffEntry    *aff_entries;
    size_t           aff_len;
    size_t           aff_cap;

    /* Worker thread pool */
    pthread_t        threads[TRIPI_EXEC_MAX_THREADS];
    int              n_worker_threads;

    /* Idle sleep / wake synchronization (CLOCK_MONOTONIC condvar) */
    pthread_mutex_t  sleep_mu;
    bool             sleep_mu_init;
    pthread_cond_t   sleep_cv;
    bool             sleep_cv_init;
    _Atomic int      stop;
    _Atomic int      sleeping;
    _Atomic uint64_t submit_seq;

    /* Concurrent work-stealing job table */
    _Atomic uint64_t active_mask;
    _Atomic uint32_t slot_hint;
    ExecJobSlot      slots[EXEC_MAX_ACTIVE_JOBS];

    /* Lock-free telemetry */
    _Atomic int      profile_timing;
    _Atomic uint64_t dispatch_calls;
    _Atomic uint64_t coarse_calls;
    _Atomic uint64_t total_tasks_run;
    _Atomic uint64_t sleep_events;
    _Atomic uint64_t wake_events;
    _Atomic uint64_t dispatch_overhead_ns;
    _Atomic uint64_t total_exec_ns;
    _Atomic uint64_t worker_busy_ns[TRIPI_EXEC_MAX_THREADS];
    _Atomic uint64_t max_imbalance_bits;
};

typedef struct {
    TriPiExecutor *ex;
    int            tid;
} ExecWorkerArg;

/* ============================================================================
 * Affinity Guard Helpers
 * ============================================================================ */

int tripi_executor_aff_guard_enter(int cpu_id, TriPiExecAffGuard *guard) {
    if (!guard) return -1;
    memset(guard, 0, sizeof(*guard));
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return 0;
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) != 0) return -1;
    memcpy(guard->saved_mask, &cur, sizeof(cur));
    guard->active = true;
    cpu_set_t pin;
    CPU_ZERO(&pin);
    CPU_SET(cpu_id, &pin);
    if (pthread_setaffinity_np(pthread_self(), sizeof(pin), &pin) != 0) {
        guard->active = false;
        return -1;
    }
    return 0;
}

int tripi_executor_aff_guard_leave(TriPiExecAffGuard *guard) {
    if (!guard || !guard->active) return 0;
    cpu_set_t saved;
    CPU_ZERO(&saved);
    memcpy(&saved, guard->saved_mask, sizeof(saved));
    guard->active = false;
    return pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved) == 0 ? 0 : -1;
}

static bool exec_save_caller_affinity_once(TriPiExecutor *ex) {
    if (!ex) return false;
    pthread_t self = pthread_self();
    pthread_mutex_lock(&ex->aff_mu);
    for (size_t i = 0u; i < ex->aff_len; i++) {
        if (pthread_equal(ex->aff_entries[i].thread_id, self)) {
            pthread_mutex_unlock(&ex->aff_mu);
            return true;
        }
    }
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (pthread_getaffinity_np(self, sizeof(cur), &cur) != 0) {
        pthread_mutex_unlock(&ex->aff_mu);
        return false;
    }
    if (ex->aff_len == ex->aff_cap) {
        size_t new_cap = (ex->aff_cap == 0u) ? 4u : (ex->aff_cap * 2u);
        ExecAffEntry *grown = (ExecAffEntry *)realloc(ex->aff_entries, new_cap * sizeof(ExecAffEntry));
        if (!grown) {
            pthread_mutex_unlock(&ex->aff_mu);
            return false;
        }
        ex->aff_entries = grown;
        ex->aff_cap     = new_cap;
    }
    ex->aff_entries[ex->aff_len].thread_id = self;
    ex->aff_entries[ex->aff_len].saved     = cur;
    ex->aff_len++;
    pthread_mutex_unlock(&ex->aff_mu);
    return true;
}

/* ============================================================================
 * Prefix Weight Table & Telemetry Helpers
 * ============================================================================ */

static void exec_recompute_prefix_locked(TriPiExecutor *ex, int nt) {
    if (nt < 1) nt = 1;
    if (nt > ex->spawned_threads) nt = ex->spawned_threads;
    double sum = 0.0;
    for (int i = 0; i < nt; i++) {
        double w = (ex->weights[i] > 0.0 && isfinite(ex->weights[i])) ? ex->weights[i] : 1.0;
        sum += w;
    }
    if (!(sum > 0.0)) sum = (double)nt;
    atomic_store_explicit(&ex->w_pref_bits[0], exec_double_to_u64(0.0), memory_order_release);
    double acc = 0.0;
    for (int i = 0; i < nt; i++) {
        double w = (ex->weights[i] > 0.0 && isfinite(ex->weights[i])) ? ex->weights[i] : 1.0;
        acc += w;
        atomic_store_explicit(&ex->w_pref_bits[i + 1], exec_double_to_u64(acc / sum), memory_order_release);
    }
    atomic_store_explicit(&ex->w_pref_bits[nt], exec_double_to_u64(1.0), memory_order_release);
}

static void exec_update_max_imbalance(TriPiExecutor *ex, double ratio) {
    if (!(ratio > 0.0) || !isfinite(ratio)) return;
    uint64_t prev_bits = atomic_load_explicit(&ex->max_imbalance_bits, memory_order_relaxed);
    for (;;) {
        double prev = exec_u64_to_double(prev_bits);
        if (ratio <= prev) break;
        uint64_t want = exec_double_to_u64(ratio);
        if (atomic_compare_exchange_weak_explicit(&ex->max_imbalance_bits, &prev_bits, want,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

/* ============================================================================
 * Lock-Free Work-Stealing Slice Execution
 * ============================================================================ */

static int exec_snapshot_partition(TriPiExecutor *ex, double out_w_pref[TRIPI_EXEC_MAX_THREADS + 1]) {
    for (;;) {
        uint64_t s1 = atomic_load_explicit(&ex->cfg_seq, memory_order_acquire);
        if (s1 & 1ULL) {
            exec_cpu_relax();
            continue;
        }
        int nt = atomic_load_explicit(&ex->active_threads, memory_order_acquire);
        if (nt < 1) nt = 1;
        if (nt > TRIPI_EXEC_MAX_THREADS) nt = TRIPI_EXEC_MAX_THREADS;
        for (int i = 0; i <= nt; i++) {
            out_w_pref[i] = exec_u64_to_double(
                atomic_load_explicit(&ex->w_pref_bits[i], memory_order_acquire));
        }
        uint64_t s2 = atomic_load_explicit(&ex->cfg_seq, memory_order_acquire);
        if (s1 == s2) return nt;
    }
}

static void exec_run_slot_slice(TriPiExecutor *ex, ExecJobSlot *slot, int slice, int worker_tid) {
    const bool do_prof = slot->do_prof;
    uint64_t t0 = do_prof ? exec_now_ns() : 0u;
    ExecActiveFrame frame;
    frame.ex     = ex;
    frame.nt     = slot->snap_nt;
    frame.w_pref = slot->snap_w_pref;
    frame.prev   = g_exec_tls_frame;
    g_exec_tls_frame = &frame;

    if (slot->is_range) {
        int start = slice * slot->range_chunk;
        int end   = start + slot->range_chunk;
        if (end > slot->range_total) end = slot->range_total;
        if (slot->range_fn && start < end) {
            slot->range_fn(start, end, worker_tid, slot->ctx);
            atomic_fetch_add_explicit(&ex->total_tasks_run, 1u, memory_order_relaxed);
        }
        g_exec_tls_frame = frame.prev;
        if (do_prof) {
            uint64_t dt = exec_now_ns() - t0;
            int bucket = (worker_tid >= 0 && worker_tid < TRIPI_EXEC_MAX_THREADS) ? worker_tid : 0;
            atomic_fetch_add_explicit(&slot->slice_busy_ns[bucket], dt, memory_order_relaxed);
            atomic_fetch_add_explicit(&ex->worker_busy_ns[bucket], dt, memory_order_relaxed);
        }
        return;
    }

    const int nt = atomic_load_explicit(&slot->nt_arg, memory_order_relaxed);
    if (slot->items && slot->n_items > 0) {
        for (int k = 0; k < slot->n_items; k++) {
            if (slot->items[k].fn) slot->items[k].fn(slice, nt, slot->items[k].ctx);
        }
        atomic_fetch_add_explicit(&ex->total_tasks_run, (uint64_t)slot->n_items, memory_order_relaxed);
    } else if (slot->fn) {
        slot->fn(slice, nt, slot->ctx);
        atomic_fetch_add_explicit(&ex->total_tasks_run, 1u, memory_order_relaxed);
    }
    g_exec_tls_frame = frame.prev;
    if (do_prof) {
        uint64_t dt = exec_now_ns() - t0;
        if (slice >= 0 && slice < TRIPI_EXEC_MAX_THREADS) {
            atomic_fetch_add_explicit(&slot->slice_busy_ns[slice], dt, memory_order_relaxed);
            atomic_fetch_add_explicit(&ex->worker_busy_ns[slice], dt, memory_order_relaxed);
        }
    }
}

static bool exec_try_steal_slot(TriPiExecutor *ex, int s, int worker_tid) {
    ExecJobSlot *slot = &ex->slots[s];
    uint64_t st = atomic_load_explicit(&slot->state, memory_order_acquire);
    for (;;) {
        if ((st & EXEC_SLOT_STATUS_MASK) != EXEC_SLOT_ACTIVE) return false;
        int nt_arg = atomic_load_explicit(&slot->nt_arg, memory_order_relaxed);
        if (worker_tid < 0 || worker_tid >= nt_arg) return false;
        if (atomic_load_explicit(&slot->is_static, memory_order_relaxed) != 0) {
            if (worker_tid <= 0 || worker_tid >= TRIPI_EXEC_MAX_THREADS) return false;
            if (atomic_load_explicit(&slot->static_pending[worker_tid], memory_order_relaxed) == 0u) {
                return false;
            }
        } else {
            if (atomic_load_explicit(&slot->hint_unclaimed, memory_order_relaxed) <= 0) return false;
        }
        uint64_t next = st + EXEC_SLOT_REF_INC;
        if (atomic_compare_exchange_weak_explicit(&slot->state, &st, next,
                                                  memory_order_acquire, memory_order_acquire)) {
            break;
        }
    }

    bool ran = false;
    int nt_arg = atomic_load_explicit(&slot->nt_arg, memory_order_relaxed);
    if (worker_tid >= 0 && worker_tid < nt_arg) {
        if (atomic_load_explicit(&slot->is_static, memory_order_relaxed) != 0) {
            if (worker_tid > 0 && worker_tid < slot->n_slices &&
                worker_tid < TRIPI_EXEC_MAX_THREADS &&
                atomic_load_explicit(&slot->static_pending[worker_tid], memory_order_relaxed) != 0u) {
                /* Each worker_tid is a unique thread owning static_pending[worker_tid] exclusively. */
                atomic_store_explicit(&slot->static_pending[worker_tid], 0u, memory_order_relaxed);
                exec_run_slot_slice(ex, slot, worker_tid, worker_tid);
                atomic_fetch_sub_explicit(&slot->remaining, 1, memory_order_release);
                ran = true;
            }
        } else {
            int slice = atomic_fetch_add_explicit(&slot->next_slice, 1, memory_order_relaxed);
            if (slice < slot->n_slices) {
                atomic_fetch_sub_explicit(&slot->hint_unclaimed, 1, memory_order_relaxed);
                exec_run_slot_slice(ex, slot, slice, worker_tid);
                atomic_fetch_sub_explicit(&slot->remaining, 1, memory_order_release);
                ran = true;
            }
        }
    }
    atomic_fetch_sub_explicit(&slot->state, EXEC_SLOT_REF_INC, memory_order_release);
    return ran;
}

static bool exec_worker_try_steal_one(TriPiExecutor *ex, int worker_tid, int *cursor) {
    uint64_t mask = atomic_load_explicit(&ex->active_mask, memory_order_acquire);
    if (mask == 0ULL) return false;
    int start = *cursor & (EXEC_MAX_ACTIVE_JOBS - 1);
    uint64_t rot = (start == 0) ? mask : ((mask >> start) | (mask << (64 - start)));
    while (rot != 0ULL) {
        int off = __builtin_ctzll(rot);
        int s = (start + off) & (EXEC_MAX_ACTIVE_JOBS - 1);
        rot &= (rot - 1ULL);
        if (exec_try_steal_slot(ex, s, worker_tid)) {
            *cursor = (s + 1) & (EXEC_MAX_ACTIVE_JOBS - 1);
            return true;
        }
    }
    return false;
}

static bool exec_has_stealable_work(TriPiExecutor *ex, int worker_tid) {
    uint64_t mask = atomic_load_explicit(&ex->active_mask, memory_order_acquire);
    while (mask != 0ULL) {
        int s = __builtin_ctzll(mask);
        mask &= (mask - 1ULL);
        ExecJobSlot *slot = &ex->slots[s];
        uint64_t st = atomic_load_explicit(&slot->state, memory_order_acquire);
        if ((st & EXEC_SLOT_STATUS_MASK) != EXEC_SLOT_ACTIVE) continue;
        if (worker_tid < 0 ||
            worker_tid >= atomic_load_explicit(&slot->nt_arg, memory_order_relaxed)) {
            continue;
        }
        if (atomic_load_explicit(&slot->is_static, memory_order_relaxed) != 0) {
            if (worker_tid > 0 && worker_tid < TRIPI_EXEC_MAX_THREADS &&
                atomic_load_explicit(&slot->static_pending[worker_tid], memory_order_relaxed) != 0u) {
                return true;
            }
        } else if (atomic_load_explicit(&slot->hint_unclaimed, memory_order_relaxed) > 0) {
            return true;
        }
    }
    return false;
}

static void *exec_worker_main(void *arg) {
    ExecWorkerArg *wa = (ExecWorkerArg *)arg;
    TriPiExecutor *ex = wa->ex;
    const int tid = wa->tid;
    free(wa);

    if (ex->cpu_ids[tid] >= 0) exec_pin_cpu(ex->cpu_ids[tid]);

    uint64_t seen_seq = 0u;
    int cursor = tid & (EXEC_MAX_ACTIVE_JOBS - 1);
    int spins = 0;

    while (!atomic_load_explicit(&ex->stop, memory_order_acquire)) {
        if (exec_worker_try_steal_one(ex, tid, &cursor)) {
            spins = 0;
            continue;
        }
        uint64_t cur_seq = atomic_load_explicit(&ex->submit_seq, memory_order_acquire);
        if (cur_seq != seen_seq) {
            seen_seq = cur_seq;
            spins = 0;
            continue;
        }
        if (++spins < ex->spin_limit) {
            exec_cpu_relax();
            continue;
        }

        pthread_mutex_lock(&ex->sleep_mu);
        atomic_fetch_add_explicit(&ex->sleeping, 1, memory_order_seq_cst);
        atomic_fetch_add_explicit(&ex->sleep_events, 1u, memory_order_relaxed);
        while (!atomic_load_explicit(&ex->stop, memory_order_acquire) &&
               atomic_load_explicit(&ex->submit_seq, memory_order_seq_cst) == seen_seq &&
               !exec_has_stealable_work(ex, tid)) {
            pthread_cond_wait(&ex->sleep_cv, &ex->sleep_mu);
        }
        seen_seq = atomic_load_explicit(&ex->submit_seq, memory_order_acquire);
        atomic_fetch_sub_explicit(&ex->sleeping, 1, memory_order_seq_cst);
        pthread_mutex_unlock(&ex->sleep_mu);
        spins = 0;
    }
    return NULL;
}

/* ============================================================================
 * Lifecycle
 * ============================================================================ */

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

    ex->spawned_threads = nt;
    atomic_init(&ex->active_threads, nt);
    ex->spin_limit = (lc.spin_limit > 0) ? lc.spin_limit : 400000;
    ex->pin_caller = lc.pin_caller;

    if (pthread_mutex_init(&ex->cfg_mu, NULL) != 0) {
        free(ex);
        return NULL;
    }
    ex->cfg_mu_init = true;

    if (pthread_mutex_init(&ex->aff_mu, NULL) != 0) {
        tripi_executor_destroy(ex);
        return NULL;
    }
    ex->aff_mu_init = true;

    if (pthread_mutex_init(&ex->sleep_mu, NULL) != 0) {
        tripi_executor_destroy(ex);
        return NULL;
    }
    ex->sleep_mu_init = true;

    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        tripi_executor_destroy(ex);
        return NULL;
    }
    int clk_rc = pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    int cv_rc  = (clk_rc == 0) ? pthread_cond_init(&ex->sleep_cv, &cattr) : -1;
    pthread_condattr_destroy(&cattr);
    if (cv_rc != 0) {
        tripi_executor_destroy(ex);
        return NULL;
    }
    ex->sleep_cv_init = true;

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
    exec_recompute_prefix_locked(ex, nt);
    atomic_init(&ex->cfg_seq, 0u);

    const char *prof_env = getenv("TRIPI_EXEC_PROFILE");
    int prof_init = (prof_env && prof_env[0]) ? (atoi(prof_env) != 0 ? 1 : 0) : 1;
    atomic_init(&ex->profile_timing, prof_init);
    atomic_init(&ex->stop, 0);
    atomic_init(&ex->sleeping, 0);
    atomic_init(&ex->submit_seq, 0u);
    atomic_init(&ex->active_mask, 0u);
    atomic_init(&ex->slot_hint, 0u);
    atomic_init(&ex->dispatch_calls, 0u);
    atomic_init(&ex->coarse_calls, 0u);
    atomic_init(&ex->total_tasks_run, 0u);
    atomic_init(&ex->sleep_events, 0u);
    atomic_init(&ex->wake_events, 0u);
    atomic_init(&ex->dispatch_overhead_ns, 0u);
    atomic_init(&ex->total_exec_ns, 0u);
    atomic_init(&ex->max_imbalance_bits, exec_double_to_u64(0.0));
    for (int i = 0; i < TRIPI_EXEC_MAX_THREADS; i++) {
        atomic_init(&ex->worker_busy_ns[i], 0u);
    }
    for (int s = 0; s < EXEC_MAX_ACTIVE_JOBS; s++) {
        atomic_init(&ex->slots[s].state, EXEC_SLOT_FREE);
        atomic_init(&ex->slots[s].hint_unclaimed, 0);
        atomic_init(&ex->slots[s].next_slice, 0);
        atomic_init(&ex->slots[s].remaining, 0);
        atomic_init(&ex->slots[s].is_static, 0);
        atomic_init(&ex->slots[s].nt_arg, 0);
        for (int i = 0; i < TRIPI_EXEC_MAX_THREADS; i++) {
            atomic_init(&ex->slots[s].static_pending[i], 0u);
            atomic_init(&ex->slots[s].slice_busy_ns[i], 0u);
        }
    }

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
    atomic_store_explicit(&ex->stop, 1, memory_order_seq_cst);
    if (ex->sleep_mu_init && ex->sleep_cv_init) {
        pthread_mutex_lock(&ex->sleep_mu);
        pthread_cond_broadcast(&ex->sleep_cv);
        pthread_mutex_unlock(&ex->sleep_mu);
    }

    for (int t = 1; t <= ex->n_worker_threads; t++) {
        pthread_join(ex->threads[t], NULL);
    }
    if (ex->aff_mu_init) {
        (void)tripi_executor_restore_caller_affinity(ex);
        free(ex->aff_entries);
        ex->aff_entries = NULL;
        ex->aff_len = 0u;
        ex->aff_cap = 0u;
        pthread_mutex_destroy(&ex->aff_mu);
    }
    if (ex->sleep_cv_init) pthread_cond_destroy(&ex->sleep_cv);
    if (ex->sleep_mu_init) pthread_mutex_destroy(&ex->sleep_mu);
    if (ex->cfg_mu_init)   pthread_mutex_destroy(&ex->cfg_mu);
    free(ex);
}

/* ============================================================================
 * Dynamic Scaling & Range Splitting
 * ============================================================================ */

int tripi_executor_set_active_threads(TriPiExecutor *ex, int active_threads) {
    if (!ex) return -1;
    if (active_threads < 1) active_threads = 1;
    if (active_threads > ex->spawned_threads) active_threads = ex->spawned_threads;
    pthread_mutex_lock(&ex->cfg_mu);
    uint64_t seq = atomic_load_explicit(&ex->cfg_seq, memory_order_relaxed);
    atomic_store_explicit(&ex->cfg_seq, seq + 1ULL, memory_order_release);
    exec_recompute_prefix_locked(ex, active_threads);
    atomic_store_explicit(&ex->active_threads, active_threads, memory_order_release);
    atomic_store_explicit(&ex->cfg_seq, seq + 2ULL, memory_order_release);
    pthread_mutex_unlock(&ex->cfg_mu);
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
    pthread_mutex_lock(&ex->cfg_mu);
    uint64_t seq = atomic_load_explicit(&ex->cfg_seq, memory_order_relaxed);
    atomic_store_explicit(&ex->cfg_seq, seq + 1ULL, memory_order_release);
    int n = (n_weights < ex->spawned_threads) ? n_weights : ex->spawned_threads;
    for (int i = 0; i < n; i++) {
        if (weights[i] > 0.0 && isfinite(weights[i])) ex->weights[i] = weights[i];
    }
    exec_recompute_prefix_locked(ex, atomic_load_explicit(&ex->active_threads, memory_order_acquire));
    atomic_store_explicit(&ex->cfg_seq, seq + 2ULL, memory_order_release);
    pthread_mutex_unlock(&ex->cfg_mu);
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
    double p0 = 0.0, p1 = 0.0;
    bool from_snapshot = false;
    for (const ExecActiveFrame *f = g_exec_tls_frame; f != NULL; f = f->prev) {
        if (f->ex == ex) {
            if (nt == f->nt && nt <= TRIPI_EXEC_MAX_THREADS && f->w_pref) {
                p0 = f->w_pref[tid];
                p1 = f->w_pref[tid + 1];
            } else {
                p0 = (double)tid / (double)nt;
                p1 = (double)(tid + 1) / (double)nt;
            }
            from_snapshot = true;
            break;
        }
    }
    if (!from_snapshot) {
        TriPiExecutor *m = (TriPiExecutor *)ex;
        pthread_mutex_lock(&m->cfg_mu);
        int act_nt = atomic_load_explicit(&m->active_threads, memory_order_relaxed);
        if (nt == act_nt && nt <= TRIPI_EXEC_MAX_THREADS) {
            p0 = exec_u64_to_double(atomic_load_explicit(&m->w_pref_bits[tid], memory_order_relaxed));
            p1 = exec_u64_to_double(atomic_load_explicit(&m->w_pref_bits[tid + 1], memory_order_relaxed));
        } else {
            p0 = (double)tid / (double)nt;
            p1 = (double)(tid + 1) / (double)nt;
        }
        pthread_mutex_unlock(&m->cfg_mu);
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

/* ============================================================================
 * Non-Serializing Work-Stealing Dispatch
 * ============================================================================ */

static int exec_claim_free_slot(TriPiExecutor *ex) {
    uint32_t base = atomic_fetch_add_explicit(&ex->slot_hint, 1u, memory_order_relaxed);
    for (int i = 0; i < EXEC_MAX_ACTIVE_JOBS; i++) {
        int s = (int)((base + (uint32_t)i) & (EXEC_MAX_ACTIVE_JOBS - 1u));
        ExecJobSlot *slot = &ex->slots[s];
        uint64_t st = atomic_load_explicit(&slot->state, memory_order_acquire);
        if ((st & EXEC_SLOT_STATUS_MASK) == EXEC_SLOT_FREE &&
            ((st >> EXEC_SLOT_REF_SHIFT) & EXEC_SLOT_REF_MASK) == 0ULL) {
            uint64_t want = (st & ~EXEC_SLOT_STATUS_MASK) | EXEC_SLOT_WRITING;
            if (atomic_compare_exchange_strong_explicit(&slot->state, &st, want,
                                                        memory_order_acquire, memory_order_relaxed)) {
                return s;
            }
        }
    }
    return -1;
}

static void exec_wake_workers(TriPiExecutor *ex) {
    atomic_fetch_add_explicit(&ex->submit_seq, 1ULL, memory_order_seq_cst);
    if (atomic_load_explicit(&ex->sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&ex->sleep_mu);
        pthread_cond_broadcast(&ex->sleep_cv);
        pthread_mutex_unlock(&ex->sleep_mu);
        atomic_fetch_add_explicit(&ex->wake_events, 1u, memory_order_relaxed);
    }
}

static void exec_dispatch_impl(TriPiExecutor *ex, TriPiExecTaskFn fn, void *ctx,
                               const TriPiExecTaskItem *items, int n_items) {
    if (!ex) return;
    double snap_w_pref[TRIPI_EXEC_MAX_THREADS + 1];
    const int nt = exec_snapshot_partition(ex, snap_w_pref);
    const bool do_prof = (atomic_load_explicit(&ex->profile_timing, memory_order_relaxed) != 0);
    const uint64_t t_start = do_prof ? exec_now_ns() : 0u;

    if (ex->pin_caller && ex->cpu_ids[0] >= 0) {
        if (exec_save_caller_affinity_once(ex)) {
            exec_pin_cpu(ex->cpu_ids[0]);
        }
    }

    atomic_fetch_add_explicit(&ex->dispatch_calls, 1u, memory_order_relaxed);
    if (items && n_items > 0) {
        atomic_fetch_add_explicit(&ex->coarse_calls, 1u, memory_order_relaxed);
    }

    if (nt <= 1 || ex->n_worker_threads == 0) {
        uint64_t t0 = do_prof ? exec_now_ns() : 0u;
        ExecActiveFrame frame = { ex, 1, snap_w_pref, g_exec_tls_frame };
        g_exec_tls_frame = &frame;
        if (items && n_items > 0) {
            for (int k = 0; k < n_items; k++) {
                if (items[k].fn) items[k].fn(0, 1, items[k].ctx);
            }
            atomic_fetch_add_explicit(&ex->total_tasks_run, (uint64_t)n_items, memory_order_relaxed);
        } else if (fn) {
            fn(0, 1, ctx);
            atomic_fetch_add_explicit(&ex->total_tasks_run, 1u, memory_order_relaxed);
        }
        g_exec_tls_frame = frame.prev;
        if (do_prof) {
            uint64_t now = exec_now_ns();
            atomic_fetch_add_explicit(&ex->worker_busy_ns[0], now - t0, memory_order_relaxed);
            atomic_fetch_add_explicit(&ex->total_exec_ns, now - t_start, memory_order_relaxed);
        }
        return;
    }

    int slot_idx = exec_claim_free_slot(ex);
    if (slot_idx < 0) {
        /* Saturated (>64 concurrent active jobs): execute inline cleanly, never deadlock. */
        uint64_t t0 = do_prof ? exec_now_ns() : 0u;
        ExecActiveFrame frame = { ex, nt, snap_w_pref, g_exec_tls_frame };
        g_exec_tls_frame = &frame;
        for (int s = 0; s < nt; s++) {
            if (items && n_items > 0) {
                for (int k = 0; k < n_items; k++) {
                    if (items[k].fn) items[k].fn(s, nt, items[k].ctx);
                }
                atomic_fetch_add_explicit(&ex->total_tasks_run, (uint64_t)n_items, memory_order_relaxed);
            } else if (fn) {
                fn(s, nt, ctx);
                atomic_fetch_add_explicit(&ex->total_tasks_run, 1u, memory_order_relaxed);
            }
        }
        g_exec_tls_frame = frame.prev;
        if (do_prof) {
            uint64_t now = exec_now_ns();
            atomic_fetch_add_explicit(&ex->worker_busy_ns[0], now - t0, memory_order_relaxed);
            atomic_fetch_add_explicit(&ex->total_exec_ns, now - t_start, memory_order_relaxed);
        }
        return;
    }

    /* Use static slice==worker_tid binding for fixed-width dispatches so every
     * pinned core receives its frequency-weighted w_pref[tid..tid+1] slice and
     * keeps L2 locality without caller or peer stealing. Fall back cleanly to
     * dynamic work-stealing for nested dispatches onto the same executor (deadlock
     * freedom) or when fewer than (nt - 1) dedicated workers exist. */
    bool is_nested = false;
    for (const ExecActiveFrame *f = g_exec_tls_frame; f != NULL; f = f->prev) {
        if (f->ex == ex) {
            is_nested = true;
            break;
        }
    }
    const bool use_static = (!is_nested &&
                             nt <= ex->spawned_threads &&
                             nt <= ex->n_worker_threads + 1 &&
                             nt <= TRIPI_EXEC_MAX_THREADS);

    ExecJobSlot *slot = &ex->slots[slot_idx];
    slot->n_slices    = nt;
    atomic_store_explicit(&slot->nt_arg, nt, memory_order_relaxed);
    slot->snap_nt     = nt;
    memcpy(slot->snap_w_pref, snap_w_pref, (size_t)(nt + 1) * sizeof(double));
    slot->is_range    = false;
    slot->do_prof     = do_prof;
    slot->fn          = fn;
    slot->ctx         = ctx;
    slot->items       = items;
    slot->n_items     = n_items;
    slot->range_fn    = NULL;
    slot->range_total = 0;
    slot->range_chunk = 0;
    if (do_prof) {
        for (int i = 0; i < nt; i++) {
            atomic_store_explicit(&slot->slice_busy_ns[i], 0u, memory_order_relaxed);
        }
    }
    atomic_store_explicit(&slot->is_static, use_static ? 1 : 0, memory_order_relaxed);
    if (use_static) {
        for (int i = 1; i < ex->spawned_threads; i++) {
            atomic_store_explicit(&slot->static_pending[i], (uint8_t)(i < nt ? 1u : 0u), memory_order_relaxed);
        }
        atomic_store_explicit(&slot->next_slice, nt, memory_order_relaxed);
        atomic_store_explicit(&slot->hint_unclaimed, 0, memory_order_relaxed);
    } else {
        /* Slice 0 runs directly on caller; slices 1..nt-1 are dynamically stealable. */
        atomic_store_explicit(&slot->next_slice, 1, memory_order_relaxed);
        atomic_store_explicit(&slot->hint_unclaimed, nt - 1, memory_order_relaxed);
    }
    atomic_store_explicit(&slot->remaining, nt, memory_order_relaxed);

    /* Publish slot with incremented generation (release). */
    uint64_t cur_st = atomic_load_explicit(&slot->state, memory_order_relaxed);
    uint64_t next_gen = ((cur_st >> EXEC_SLOT_GEN_SHIFT) + 1ULL) << EXEC_SLOT_GEN_SHIFT;
    atomic_store_explicit(&slot->state, next_gen | EXEC_SLOT_ACTIVE, memory_order_release);
    atomic_fetch_or_explicit(&ex->active_mask, (1ULL << slot_idx), memory_order_release);
    exec_wake_workers(ex);

    /* Execute slice 0 on caller. */
    exec_run_slot_slice(ex, slot, 0, 0);
    atomic_fetch_sub_explicit(&slot->remaining, 1, memory_order_release);

    /* For static dispatches, wait for workers 1..nt-1 without stealing their slices;
     * for dynamic fallback (nested / under-provisioned), help steal unclaimed slices. */
    int wspins = 0;
    while (atomic_load_explicit(&slot->remaining, memory_order_acquire) > 0) {
        if (!use_static &&
            atomic_load_explicit(&slot->hint_unclaimed, memory_order_relaxed) > 0) {
            int s = atomic_fetch_add_explicit(&slot->next_slice, 1, memory_order_relaxed);
            if (s < nt) {
                atomic_fetch_sub_explicit(&slot->hint_unclaimed, 1, memory_order_relaxed);
                exec_run_slot_slice(ex, slot, s, 0);
                atomic_fetch_sub_explicit(&slot->remaining, 1, memory_order_release);
                wspins = 0;
                continue;
            }
        }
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

    /* Transition slot ACTIVE -> DRAIN, clear active_mask bit, wait for refs == 0. */
    uint64_t st = atomic_load_explicit(&slot->state, memory_order_acquire);
    for (;;) {
        uint64_t drain_st = (st & ~EXEC_SLOT_STATUS_MASK) | EXEC_SLOT_DRAIN;
        if (atomic_compare_exchange_weak_explicit(&slot->state, &st, drain_st,
                                                  memory_order_acq_rel, memory_order_acquire)) {
            st = drain_st;
            break;
        }
    }
    atomic_fetch_and_explicit(&ex->active_mask, ~(1ULL << slot_idx), memory_order_release);
    while (((atomic_load_explicit(&slot->state, memory_order_acquire) >> EXEC_SLOT_REF_SHIFT) &
            EXEC_SLOT_REF_MASK) != 0ULL) {
        exec_cpu_relax();
    }

    /* Compute job telemetry before freeing the slot (only when profiling enabled). */
    if (do_prof) {
        const uint64_t wall_ns = exec_now_ns() - t_start;
        atomic_fetch_add_explicit(&ex->total_exec_ns, wall_ns, memory_order_relaxed);

        uint64_t max_b = 0u, sum_b = 0u;
        for (int i = 0; i < nt; i++) {
            uint64_t b = atomic_load_explicit(&slot->slice_busy_ns[i], memory_order_relaxed);
            if (b > max_b) max_b = b;
            sum_b += b;
        }
        if (wall_ns > max_b) {
            atomic_fetch_add_explicit(&ex->dispatch_overhead_ns, wall_ns - max_b, memory_order_relaxed);
        }
        if (sum_b > 0u) {
            double mean_b = (double)sum_b / (double)nt;
            exec_update_max_imbalance(ex, (double)max_b / mean_b);
        }
    }

    /* Release slot back to FREE (clear refs/status, preserve generation). */
    uint64_t free_st = (st & (~0ULL << EXEC_SLOT_GEN_SHIFT)) | EXEC_SLOT_FREE;
    atomic_store_explicit(&slot->state, free_st, memory_order_release);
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

void tripi_executor_dispatch_parallel(TriPiExecutor *ex, int total, int chunk_size,
                                      TriPiExecRangeFn fn, void *ctx) {
    if (!fn || total <= 0) return;
    if (!ex) {
        fn(0, total, 0, ctx);
        return;
    }
    double snap_w_pref[TRIPI_EXEC_MAX_THREADS + 1];
    const int nt = exec_snapshot_partition(ex, snap_w_pref);
    const bool do_prof = (atomic_load_explicit(&ex->profile_timing, memory_order_relaxed) != 0);
    const uint64_t t_start = do_prof ? exec_now_ns() : 0u;

    if (ex->pin_caller && ex->cpu_ids[0] >= 0) {
        if (exec_save_caller_affinity_once(ex)) {
            exec_pin_cpu(ex->cpu_ids[0]);
        }
    }

    atomic_fetch_add_explicit(&ex->dispatch_calls, 1u, memory_order_relaxed);

    if (nt <= 1 || ex->n_worker_threads == 0 || total <= 1) {
        uint64_t t0 = do_prof ? exec_now_ns() : 0u;
        fn(0, total, 0, ctx);
        atomic_fetch_add_explicit(&ex->total_tasks_run, 1u, memory_order_relaxed);
        if (do_prof) {
            uint64_t now = exec_now_ns();
            atomic_fetch_add_explicit(&ex->worker_busy_ns[0], now - t0, memory_order_relaxed);
            atomic_fetch_add_explicit(&ex->total_exec_ns, now - t_start, memory_order_relaxed);
        }
        return;
    }

    int chunk = chunk_size;
    if (chunk <= 0) {
        int target_chunks = nt * 4;
        chunk = (total + target_chunks - 1) / target_chunks;
        if (chunk < 1) chunk = 1;
    }
    int n_chunks = (total + chunk - 1) / chunk;
    if (n_chunks <= 1) {
        uint64_t t0 = do_prof ? exec_now_ns() : 0u;
        fn(0, total, 0, ctx);
        atomic_fetch_add_explicit(&ex->total_tasks_run, 1u, memory_order_relaxed);
        if (do_prof) {
            uint64_t now = exec_now_ns();
            atomic_fetch_add_explicit(&ex->worker_busy_ns[0], now - t0, memory_order_relaxed);
            atomic_fetch_add_explicit(&ex->total_exec_ns, now - t_start, memory_order_relaxed);
        }
        return;
    }

    int slot_idx = exec_claim_free_slot(ex);
    if (slot_idx < 0) {
        uint64_t t0 = do_prof ? exec_now_ns() : 0u;
        fn(0, total, 0, ctx);
        atomic_fetch_add_explicit(&ex->total_tasks_run, 1u, memory_order_relaxed);
        if (do_prof) {
            uint64_t now = exec_now_ns();
            atomic_fetch_add_explicit(&ex->worker_busy_ns[0], now - t0, memory_order_relaxed);
            atomic_fetch_add_explicit(&ex->total_exec_ns, now - t_start, memory_order_relaxed);
        }
        return;
    }

    ExecJobSlot *slot = &ex->slots[slot_idx];
    slot->n_slices    = n_chunks;
    atomic_store_explicit(&slot->nt_arg, nt, memory_order_relaxed);
    slot->snap_nt     = nt;
    memcpy(slot->snap_w_pref, snap_w_pref, (size_t)(nt + 1) * sizeof(double));
    slot->is_range    = true;
    slot->do_prof     = do_prof;
    atomic_store_explicit(&slot->is_static, 0, memory_order_relaxed);
    slot->fn          = NULL;
    slot->ctx         = ctx;
    slot->items       = NULL;
    slot->n_items     = 0;
    slot->range_fn    = fn;
    slot->range_total = total;
    slot->range_chunk = chunk;
    if (do_prof) {
        for (int i = 0; i < nt; i++) {
            atomic_store_explicit(&slot->slice_busy_ns[i], 0u, memory_order_relaxed);
        }
    }
    atomic_store_explicit(&slot->next_slice, 0, memory_order_relaxed);
    atomic_store_explicit(&slot->hint_unclaimed, n_chunks, memory_order_relaxed);
    atomic_store_explicit(&slot->remaining, n_chunks, memory_order_relaxed);

    uint64_t cur_st = atomic_load_explicit(&slot->state, memory_order_relaxed);
    uint64_t next_gen = ((cur_st >> EXEC_SLOT_GEN_SHIFT) + 1ULL) << EXEC_SLOT_GEN_SHIFT;
    atomic_store_explicit(&slot->state, next_gen | EXEC_SLOT_ACTIVE, memory_order_release);
    atomic_fetch_or_explicit(&ex->active_mask, (1ULL << slot_idx), memory_order_release);
    exec_wake_workers(ex);

    /* Caller steals chunks of its own job cooperatively until done. */
    int wspins = 0;
    while (atomic_load_explicit(&slot->remaining, memory_order_acquire) > 0) {
        if (atomic_load_explicit(&slot->hint_unclaimed, memory_order_relaxed) > 0) {
            int c = atomic_fetch_add_explicit(&slot->next_slice, 1, memory_order_relaxed);
            if (c < n_chunks) {
                atomic_fetch_sub_explicit(&slot->hint_unclaimed, 1, memory_order_relaxed);
                exec_run_slot_slice(ex, slot, c, 0);
                atomic_fetch_sub_explicit(&slot->remaining, 1, memory_order_release);
                wspins = 0;
                continue;
            }
        }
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

    uint64_t st = atomic_load_explicit(&slot->state, memory_order_acquire);
    for (;;) {
        uint64_t drain_st = (st & ~EXEC_SLOT_STATUS_MASK) | EXEC_SLOT_DRAIN;
        if (atomic_compare_exchange_weak_explicit(&slot->state, &st, drain_st,
                                                  memory_order_acq_rel, memory_order_acquire)) {
            st = drain_st;
            break;
        }
    }
    atomic_fetch_and_explicit(&ex->active_mask, ~(1ULL << slot_idx), memory_order_release);
    while (((atomic_load_explicit(&slot->state, memory_order_acquire) >> EXEC_SLOT_REF_SHIFT) &
            EXEC_SLOT_REF_MASK) != 0ULL) {
        exec_cpu_relax();
    }

    if (do_prof) {
        const uint64_t wall_ns = exec_now_ns() - t_start;
        atomic_fetch_add_explicit(&ex->total_exec_ns, wall_ns, memory_order_relaxed);

        uint64_t max_b = 0u, sum_b = 0u;
        int active_buckets = 0;
        for (int i = 0; i < nt; i++) {
            uint64_t b = atomic_load_explicit(&slot->slice_busy_ns[i], memory_order_relaxed);
            if (b > 0u) active_buckets++;
            if (b > max_b) max_b = b;
            sum_b += b;
        }
        if (wall_ns > max_b) {
            atomic_fetch_add_explicit(&ex->dispatch_overhead_ns, wall_ns - max_b, memory_order_relaxed);
        }
        if (sum_b > 0u && active_buckets > 0) {
            double mean_b = (double)sum_b / (double)active_buckets;
            exec_update_max_imbalance(ex, (double)max_b / mean_b);
        }
    }

    uint64_t free_st = (st & (~0ULL << EXEC_SLOT_GEN_SHIFT)) | EXEC_SLOT_FREE;
    atomic_store_explicit(&slot->state, free_st, memory_order_release);
}

/* ============================================================================
 * Affinity Restore & Telemetry
 * ============================================================================ */

int tripi_executor_restore_caller_affinity(const TriPiExecutor *ex) {
    if (!ex) return 0;
    TriPiExecutor *m = (TriPiExecutor *)ex;
    pthread_t self = pthread_self();
    cpu_set_t set;
    bool do_restore = false;

    pthread_mutex_lock(&m->aff_mu);
    for (size_t i = m->aff_len; i > 0u; i--) {
        size_t idx = i - 1u;
        if (pthread_equal(m->aff_entries[idx].thread_id, self)) {
            set = m->aff_entries[idx].saved;
            do_restore = true;
            for (size_t j = idx; j + 1u < m->aff_len; j++) {
                m->aff_entries[j] = m->aff_entries[j + 1u];
            }
            m->aff_len--;
            if (m->has_saved_affinity && pthread_equal(self, m->saved_caller_owner)) {
                m->has_saved_affinity = false;
            }
            break;
        }
    }
    if (!do_restore && m->has_saved_affinity && pthread_equal(self, m->saved_caller_owner)) {
        set = m->saved_caller_affinity;
        do_restore = true;
    }
    pthread_mutex_unlock(&m->aff_mu);

    if (!do_restore) return 0;
    return pthread_setaffinity_np(self, sizeof(set), &set) == 0 ? 0 : -1;
}

void tripi_executor_set_profiling(TriPiExecutor *ex, bool enabled) {
    if (!ex) return;
    atomic_store_explicit(&ex->profile_timing, enabled ? 1 : 0, memory_order_relaxed);
}

void tripi_executor_get_stats(const TriPiExecutor *ex, TriPiExecutorStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ex) return;
    TriPiExecutor *m = (TriPiExecutor *)ex;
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
    out->max_worker_imbalance_ratio = exec_u64_to_double(
        atomic_load_explicit(&m->max_imbalance_bits, memory_order_relaxed));
}

void tripi_executor_reset_stats(TriPiExecutor *ex) {
    if (!ex) return;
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
    atomic_store_explicit(&ex->max_imbalance_bits, exec_double_to_u64(0.0), memory_order_relaxed);
}
