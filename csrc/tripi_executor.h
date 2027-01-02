/*
 * tripi_executor.h - Shared Non-Serializing Work-Stealing CPU Runtime Executor.
 *
 * Explicitly owned worker pool replacing duplicated CPU pools across TriPi with
 * lock-free work-stealing concurrent task dispatch, clock-weighted partitioning,
 * active-phase thread scaling, idle sleep (CLOCK_MONOTONIC), handle-scoped
 * caller-affinity guards (zero fixed TLS slot limits), and dispatch telemetry.
 */
#ifndef TRIPI_EXECUTOR_H
#define TRIPI_EXECUTOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_EXEC_MAX_THREADS 16

typedef void (*TriPiExecTaskFn)(int tid, int nt, void *ctx);

/* Fine-grained range callback for work-stealing parallel-for dispatch. */
typedef void (*TriPiExecRangeFn)(int start, int end, int worker_tid, void *ctx);

/* Coarse task batch entry for grouping fine-grained independent ops (R8 item 2). */
typedef struct {
    TriPiExecTaskFn fn;
    void           *ctx;
} TriPiExecTaskItem;

typedef struct {
    int           n_threads;                        /* Spawned worker count including caller (1..16) */
    const int    *cpu_ids;                          /* Optional [n_threads] CPU pin IDs (-1 = unpinned) */
    const double *weights;                          /* Optional [n_threads] positive clock weights */
    int           spin_limit;                       /* Spins before condvar sleep (0 = default 400000) */
    bool          pin_caller;                       /* Pin caller thread on dispatch (restorable) */
} TriPiExecutorConfig;

typedef struct {
    int      spawned_threads;
    int      active_threads;
    uint64_t dispatch_calls;                        /* Total parallel dispatches (mirrors g_v2_par_calls) */
    uint64_t coarse_calls;                          /* Dispatches via tripi_executor_dispatch_coarse */
    uint64_t total_tasks_run;                       /* Total task invocations executed across workers */
    uint64_t sleep_events;                          /* Worker transitions into condvar sleep */
    uint64_t wake_events;                           /* Condvar broadcasts waking sleeping workers */
    uint64_t dispatch_overhead_ns;                  /* Cumulative wake + barrier synchronization overhead */
    uint64_t total_exec_ns;                         /* Cumulative wall time spent inside dispatch */
    uint64_t worker_busy_ns[TRIPI_EXEC_MAX_THREADS];/* Per-worker cumulative task execution time */
    double   max_worker_imbalance_ratio;            /* Peak max_busy / mean_busy across workers */
} TriPiExecutorStats;

/* Explicit scope-based caller CPU affinity guard (opaque storage for OS cpu_set_t). */
typedef struct {
    bool     active;
    uint64_t saved_mask[16];
} TriPiExecAffGuard;

typedef struct TriPiExecutor TriPiExecutor;

void           tripi_executor_config_default(TriPiExecutorConfig *cfg);
TriPiExecutor *tripi_executor_create(const TriPiExecutorConfig *cfg);
void           tripi_executor_destroy(TriPiExecutor *ex);

/* Active-phase thread count scaling (1..spawned_threads) without spawning extra threads. */
int  tripi_executor_set_active_threads(TriPiExecutor *ex, int active_threads);
int  tripi_executor_get_spawned_threads(const TriPiExecutor *ex);
int  tripi_executor_get_active_threads(const TriPiExecutor *ex);

/* Update clock-weighted partition weights dynamically (e.g. per geometry bucket). */
int  tripi_executor_set_weights(TriPiExecutor *ex, const double *weights, int n_weights);

/* Clock-weighted aligned range split [lo, hi) for worker tid in [0..nt). */
void tripi_executor_split_range(const TriPiExecutor *ex, int tid, int nt,
                                int total, int align, int *lo, int *hi);

/* Non-serializing work-stealing parallel dispatch across active_threads
 * (tid=0 runs on caller; slices 1..nt-1 are stolen across active concurrent jobs). */
void tripi_executor_dispatch(TriPiExecutor *ex, TriPiExecTaskFn fn, void *ctx);

/* Coarse dispatch: runs n_items sequential/grouped tasks under a single barrier epoch,
 * without blocking unrelated concurrent dispatches on the same executor. */
void tripi_executor_dispatch_coarse(TriPiExecutor *ex, const TriPiExecTaskItem *items, int n_items);

/* Work-stealing parallel-for over [0..total) in chunks of chunk_size (0 = auto).
 * Idle workers and the calling thread cooperatively steal chunks across active jobs. */
void tripi_executor_dispatch_parallel(TriPiExecutor *ex, int total, int chunk_size,
                                      TriPiExecRangeFn fn, void *ctx);

/* Scope-based caller CPU affinity guard helpers (zero TLS slots). */
int  tripi_executor_aff_guard_enter(int cpu_id, TriPiExecAffGuard *guard);
int  tripi_executor_aff_guard_leave(TriPiExecAffGuard *guard);

/* Restore caller thread's original CPU affinity captured at create/dispatch. */
int  tripi_executor_restore_caller_affinity(const TriPiExecutor *ex);

/* Telemetry snapshots, profiling toggle & reset. */
void tripi_executor_set_profiling(TriPiExecutor *ex, bool enabled);
void tripi_executor_get_stats(const TriPiExecutor *ex, TriPiExecutorStats *out);
void tripi_executor_reset_stats(TriPiExecutor *ex);

/* Migration adapter for V2Pool / CIX / v4 / PxPool callers sharing one executor. */
typedef struct {
    TriPiExecutor *ex;
    void         (*parallel_fn)(TriPiExecutor *ex, TriPiExecTaskFn fn, void *ctx);
    void         (*split_fn)(const TriPiExecutor *ex, int tid, int nt, int total, int align, int *lo, int *hi);
} TriPiExecutorAdapter;

static inline void tripi_executor_make_adapter(TriPiExecutor *ex, TriPiExecutorAdapter *out) {
    if (!out) return;
    out->ex          = ex;
    out->parallel_fn = tripi_executor_dispatch;
    out->split_fn    = tripi_executor_split_range;
}

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_EXECUTOR_H */
