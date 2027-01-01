/*
 * tripi_server_lifecycle.h - Server Lifecycle State Machine, Readiness & Admission Gating,
 *                            Signal-Safe Self-Pipe Trigger, Coordinated FD/Worker Registry,
 *                            Monotonic Grace Drain, Ordered Shutdown, and Shared SSE Pump.
 *
 * Server-only module (never exported in libtripi_engine.map).
 */
#ifndef TRIPI_SERVER_LIFECYCLE_H
#define TRIPI_SERVER_LIFECYCLE_H

#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_c.h"
#include "tripi_json.h"
#include "tripi_scheduler.h"
#include "tripi_server_http.h"
#include "tripi_tools.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_LIFECYCLE_DEFAULT_GRACE_MS 30000u
#define TRIPI_LIFECYCLE_MAX_GRACE_MS     600000u
#define TRIPI_LIFECYCLE_MAX_CONNS        256

typedef enum {
    TRIPI_SRV_STARTING = 0,
    TRIPI_SRV_READY    = 1,
    TRIPI_SRV_DRAINING = 2,
    TRIPI_SRV_STOPPING = 3, /* Terminal: never resumes to READY/DRAINING/STARTING */
} TriPiServerState;

typedef enum {
    TRIPI_REQ_CLASS_INFERENCE = 0, /* Inference / mutable work: admitted ONLY in READY */
    TRIPI_REQ_CLASS_CONTROL   = 1, /* /health, /ready, /metrics, admin: allowed during DRAINING */
} TriPiLifecycleReqClass;

typedef enum {
    TRIPI_ADMIT_OK       = 0,  /* Admitted; caller owns 1 ref and MUST release */
    TRIPI_ADMIT_STARTING = -1, /* Server still starting (503 + Retry-After: 1) */
    TRIPI_ADMIT_DRAINING = -2, /* Server draining (503 + Retry-After: 1) */
    TRIPI_ADMIT_STOPPING = -3, /* Server stopping (503 + Retry-After: 1) */
    TRIPI_ADMIT_INVALID  = -4,
} TriPiAdmitResult;

typedef enum {
    TRIPI_DRAIN_CLEAN     = 0,  /* All active conns & request refs finished within grace */
    TRIPI_DRAIN_TIMED_OUT = 1,  /* Grace expired; forced cancellation triggered */
    TRIPI_DRAIN_ERR       = -1,
} TriPiDrainOutcome;

typedef struct {
    int      slot;
    uint64_t conn_id;
} TriPiConnHandle;

typedef struct {
    TriPiServerState state;
    bool             ready;
    bool             routes_ready;
    bool             models_ready;
    bool             workers_ready;
    bool             accepting;
    bool             shutdown_requested;
    bool             forced_cancel_triggered;
    uint32_t         shutdown_grace_ms;
    int              active_conns;
    int              in_flight_requests;
    int              in_flight_inference;
    int              in_flight_control;
    uint64_t         total_admitted_inference;
    uint64_t         total_admitted_control;
    uint64_t         total_rejected_drain;
    uint64_t         total_rejected_not_ready;
    uint64_t         total_idle_closed_on_drain;
    uint64_t         total_forced_cancels;
} TriPiLifecycleStats;

typedef struct {
    bool      occupied;
    bool      managed_thread;
    bool      thread_ready;
    bool      worker_done;
    bool      joining;
    bool      active_req;
    bool      close_requested;
    int       fd;
    uint64_t  conn_id;
    pthread_t thread;
} TriPiConnSlot;

typedef struct {
    /* Lifecycle state & request reference tracking (lock order: conn_mu -> mu). */
    pthread_mutex_t       mu;
    pthread_cond_t        cv; /* CLOCK_MONOTONIC condition variable */
    bool                  initialized;
    TriPiServerState      state;
    int                   state_atomic;
    unsigned              ready_mask_atomic;
    bool                  routes_ready;
    bool                  models_ready;
    bool                  workers_ready;
    bool                  accepting;
    bool                  shutdown_requested;
    bool                  forced_cancel_triggered;
    uint32_t              shutdown_grace_ms;
    double                drain_start_mono;

    int                   tracked_conns;
    int                   in_flight_requests;
    int                   in_flight_inference;
    int                   in_flight_control;

    uint64_t              total_admitted_inference;
    uint64_t              total_admitted_control;
    uint64_t              total_rejected_drain;
    uint64_t              total_rejected_not_ready;
    uint64_t              total_idle_closed_on_drain;
    uint64_t              total_forced_cancels;

    /* Signal-safe self-pipe & separated wake fds.
     * - sig_pipe: written by async-signal-safe handler (or programmatic trigger) to wake accept loop.
     * - idle_wake_fd: signaled on shutdown drain to wake idle connections waiting for first byte.
     * - cancel_wake_fd + forced_cancel_flag: signaled ONLY AFTER grace expiry to wake blocked pumps. */
    int                   sig_pipe[2];
    int                   idle_wake_fd;
    int                   cancel_wake_fd;
    volatile sig_atomic_t forced_cancel_flag;
    int                   local_shutdown_flag;
    bool                  signal_handlers_installed;

    /* Dedicated connection / FD / joinable worker registry mutex.
     * FD close() and slot unregister are strictly coordinated under conn_mu so
     * shutdown(fd, SHUT_RDWR) can never race with FD close + OS FD reuse. */
    pthread_mutex_t       conn_mu;
    pthread_cond_t        conn_cv;
    int                   active_conns;
    uint64_t              next_conn_id;
    TriPiConnSlot         conns[TRIPI_LIFECYCLE_MAX_CONNS];
} TriPiServerLifecycle;

typedef struct {
    void (*worker_pin_fn)(void);     /* optional thread affinity hook (e.g. tripi_pin_recall_a520) */
    bool   allow_keep_alive;         /* default false (preserves Connection: close) */
    int    max_keep_alive_requests;  /* default 1000 when allow_keep_alive is true */
    int    poll_interval_ms;         /* accept loop poll cadence for worker reaping (default 200) */
    TriPiHttpConnPool *conn_pool;    /* optional H5 connection pool for high-water idle eviction */
} TriPiLifecycleServeOpts;

/* ============================================================================
 * Validation, Formatting & Lifecycle Initialization
 * ============================================================================ */

/* Strictly validate --shutdown-grace-ms: exact unsigned base-10 integer in [0, 600000]. */
int         tripi_lifecycle_parse_grace_ms(const char *s, uint32_t *out_ms);
const char *tripi_lifecycle_state_str(TriPiServerState state);

int  tripi_lifecycle_init(TriPiServerLifecycle *lc, uint32_t shutdown_grace_ms);
void tripi_lifecycle_destroy(TriPiServerLifecycle *lc);

/* ============================================================================
 * Signal-Safe Self-Pipe Trigger & Transport Binding
 * ============================================================================ */

int  tripi_lifecycle_install_signal_handlers(TriPiServerLifecycle *lc);
void tripi_lifecycle_uninstall_signal_handlers(TriPiServerLifecycle *lc);

/* Programmatically trigger shutdown (writes 1 byte to sig_pipe, identical to SIGTERM). */
void tripi_lifecycle_trigger_shutdown(TriPiServerLifecycle *lc);
bool tripi_lifecycle_shutdown_signaled(const TriPiServerLifecycle *lc);
int  tripi_lifecycle_last_signal(const TriPiServerLifecycle *lc);
int  tripi_lifecycle_signal_wake_fd(const TriPiServerLifecycle *lc);
void tripi_lifecycle_drain_signal_pipe(TriPiServerLifecycle *lc);

/* Wire forced-cancellation flag & eventfd onto TriPiHttpTransport.
 * These remain quiet during DRAINING so in-flight SSE/NDJSON streams finish cleanly
 * within --shutdown-grace-ms, and fire ONLY after grace expiry. */
void tripi_lifecycle_bind_transport(TriPiServerLifecycle *lc, TriPiHttpTransport *tp);
int  tripi_lifecycle_idle_wake_fd(const TriPiServerLifecycle *lc);
int  tripi_lifecycle_cancel_wake_fd(const TriPiServerLifecycle *lc);

/* ============================================================================
 * State Machine Transitions, Readiness & Request Admission Gating
 * ============================================================================ */

void tripi_lifecycle_set_readiness_components(TriPiServerLifecycle *lc,
                                              bool routes_ready,
                                              bool models_ready,
                                              bool workers_ready);

/* STARTING -> READY (requires routes_ready && models_ready && workers_ready; idempotent in READY). */
int  tripi_lifecycle_mark_ready(TriPiServerLifecycle *lc);

/* STARTING/READY -> DRAINING (idempotent in DRAINING; rejected in STOPPING).
 * When for_shutdown is true, stops accepting new connections, signals idle_wake_fd,
 * closes all idle connections immediately, and disallows later resume(). */
int  tripi_lifecycle_begin_drain(TriPiServerLifecycle *lc, bool for_shutdown);

/* DRAINING -> READY (only when !for_shutdown and !STOPPING; idempotent in READY).
 * Strictly returns -1 after STOPPING or shutdown drain. */
int  tripi_lifecycle_resume(TriPiServerLifecycle *lc);

/* Terminal transition to STOPPING (never transitions back).
 * When force_cancel is true, sets forced_cancel_flag, signals cancel_wake_fd, and
 * calls shutdown(fd, SHUT_RDWR) on all remaining open sockets under conn_mu. */
int  tripi_lifecycle_begin_stopping(TriPiServerLifecycle *lc, bool force_cancel);

TriPiServerState tripi_lifecycle_state(const TriPiServerLifecycle *lc);
bool             tripi_lifecycle_is_ready(const TriPiServerLifecycle *lc);
bool             tripi_lifecycle_is_draining(const TriPiServerLifecycle *lc);
bool             tripi_lifecycle_is_stopping(const TriPiServerLifecycle *lc);
bool             tripi_lifecycle_is_shutdown_draining(const TriPiServerLifecycle *lc);
bool             tripi_lifecycle_forced_cancel_triggered(const TriPiServerLifecycle *lc);
void             tripi_lifecycle_get_stats(TriPiServerLifecycle *lc, TriPiLifecycleStats *out);

/* Classify matched route as CONTROL (/health, /ready, /metrics, admin) vs INFERENCE. */
TriPiLifecycleReqClass tripi_lifecycle_route_class(const TriPiHttpRoute *rt, const TriPiHttpReq *req);

/* Atomic state check + request reference increment.
 * Must be paired with exactly one tripi_lifecycle_release_request() when returning TRIPI_ADMIT_OK. */
TriPiAdmitResult tripi_lifecycle_admit_request(TriPiServerLifecycle *lc,
                                               TriPiLifecycleReqClass req_class);
void             tripi_lifecycle_release_request(TriPiServerLifecycle *lc,
                                                 TriPiLifecycleReqClass req_class);

/* Pre-body TriPiHttpRouter admission callback: rechecks lifecycle on EVERY request
 * (including reused/keep-alive connections), returns 503 + Retry-After: 1 for inference
 * while STARTING/DRAINING/STOPPING, keeps /health, /ready, /metrics & admin available,
 * and attaches an exactly-once TriPiHttpConn cleanup hook to release the request ref. */
void tripi_lifecycle_http_admit_cb(TriPiHttpConn *conn,
                                   const TriPiHttpReq *req,
                                   const TriPiHttpRoute *matched_route,
                                   TriPiHttpAuthzDecision *decision,
                                   void *ctx);

/* Production GET /ready route handler: returns 200 ONLY in TRIPI_SRV_READY (routes,
 * required models, and workers all usable) and 503 otherwise. */
void tripi_lifecycle_handle_ready(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx);

/* ============================================================================
 * Coordinated Connection / FD & Joinable Worker Registry
 * ============================================================================ */

int  tripi_lifecycle_conn_register(TriPiServerLifecycle *lc, int fd, bool managed_thread,
                                   TriPiConnHandle *out_handle);
void tripi_lifecycle_conn_set_thread(TriPiServerLifecycle *lc, TriPiConnHandle handle,
                                     pthread_t thread);
void tripi_lifecycle_conn_abort_register(TriPiServerLifecycle *lc, TriPiConnHandle handle);
bool tripi_lifecycle_conn_set_active(TriPiServerLifecycle *lc, TriPiConnHandle handle, bool active);
void tripi_lifecycle_conn_close_and_unregister(TriPiServerLifecycle *lc, TriPiConnHandle handle);

int  tripi_lifecycle_close_idle_conns(TriPiServerLifecycle *lc);
int  tripi_lifecycle_shutdown_all_conns(TriPiServerLifecycle *lc);
int  tripi_lifecycle_reap_workers(TriPiServerLifecycle *lc);
void tripi_lifecycle_join_workers(TriPiServerLifecycle *lc);

/* ============================================================================
 * Monotonic Grace Wait, Ordered Teardown & Accept Loop
 * ============================================================================ */

/* Wait on CLOCK_MONOTONIC condvar until active_conns==0 && in_flight_requests==0
 * or grace_ms expires. Pass grace_ms_override < 0 to use lc->shutdown_grace_ms. */
TriPiDrainOutcome tripi_lifecycle_wait_grace(TriPiServerLifecycle *lc, int64_t grace_ms_override);

/* Unbounded wait until all in-flight request refs & connections drain to zero. */
void tripi_lifecycle_wait_all_refs_drained(TriPiServerLifecycle *lc);

/* Ordered teardown:
 *   1. Close *io_listen_fd immediately (stop accepts).
 *   2. Transition to DRAINING (for_shutdown=true), wake & close all idle connections.
 *   3. Wait on CLOCK_MONOTONIC condvar up to shutdown_grace_ms for active requests.
 *   4. ONLY IF grace expires: transition to STOPPING with forced cancel (flag + cancel_wake_fd
 *      + shutdown(SHUT_RDWR) remaining sockets) and invoke on_force_cancel(cancel_ctx).
 *      Otherwise transition cleanly to STOPPING with zero forced cancellation.
 *   5. Join ALL worker threads and drain ALL request references BEFORE returning. */
TriPiDrainOutcome tripi_lifecycle_run_shutdown(TriPiServerLifecycle *lc,
                                               int *io_listen_fd,
                                               void (*on_force_cancel)(void *ctx),
                                               void *cancel_ctx);

/* Production accept loop spawning joinable connection workers integrated with TriPiServerLifecycle. */
void tripi_lifecycle_serve_loop(TriPiServerLifecycle *lc, int listen_fd,
                                const TriPiHttpRouter *router,
                                const TriPiLifecycleServeOpts *opts);

/* ============================================================================
 * Shared Non-Blocking Backpressured SSE Stream Pump (Used by tripi-server & tests)
 * ============================================================================ */

typedef struct {
    int    (*wake_fd)(void *handle);
    int    (*drain_chunks)(void *handle, TriPiSseChunkCb cb, void *cb_user);
    bool   (*is_done)(void *handle);
    bool   (*was_cancelled)(void *handle);
    void   (*cancel)(void *handle, const char *reason);
    int    (*wait_done)(void *handle, TriPiGenStats *out_stats);
    bool   (*was_prefix_hit)(void *handle);
    int    (*cached_tokens)(void *handle);
    bool   (*was_mkkv_injected)(void *handle);
    int    (*mkkv_tokens)(void *handle);
    double (*mkkv_dequant_ms)(void *handle);
    double (*mkkv_inject_ms)(void *handle);
    bool   (*was_hybrid_restored)(void *handle);
    double (*hybrid_inject_ms)(void *handle);
} TriPiSsePumpSource;

typedef struct {
    const char      *req_id;
    const char      *model_name;
    long             created;
    bool             is_chat;
    bool             include_stats;
    bool             include_usage;
    const TriPiJson *jtools;
    const TriPiJson *jresponse_format;
    uint64_t         req_seq;
    int              max_tool_calls;
    bool             parse_tools;
    bool             starts_in_think;
    bool             glimmer_mode;
    bool             has_media;
    const char      *media_digest;
    int              n_vis_tokens;
    bool             recall_attempted;
    bool             recall_injected;
    double           recall_top_score;
    double           recall_query_ms;
    const char      *recall_sources_csv;
} TriPiSsePumpParams;

int tripi_server_pump_sse(TriPiHttpConn *conn,
                          const TriPiSsePumpSource *src,
                          void *src_handle,
                          const TriPiSsePumpParams *params,
                          TriPiGenStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_LIFECYCLE_H */
