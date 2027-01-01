/*
 * tripi_server_lifecycle.c - Server Lifecycle State Machine, Readiness & Admission Gating,
 *                            Signal-Safe Self-Pipe Trigger, Coordinated FD/Worker Registry,
 *                            Monotonic Grace Drain, Ordered Shutdown, and Shared SSE Pump.
 */
#define _GNU_SOURCE

#include "tripi_server_lifecycle.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "tripi_time.h"

#define READY_BIT_ROUTES  (1u << 0)
#define READY_BIT_MODELS  (1u << 1)
#define READY_BIT_WORKERS (1u << 2)
#define READY_BIT_ALL     (READY_BIT_ROUTES | READY_BIT_MODELS | READY_BIT_WORKERS)

_Static_assert(__atomic_always_lock_free(sizeof(sig_atomic_t), 0),
               "sig_atomic_t must be lock-free for async-signal-safe shutdown");

/* ============================================================================
 * Async-Signal-Safe Process Signal State (ONLY touched safely in handler)
 * ============================================================================ */

static volatile sig_atomic_t g_lc_sig_received = 0;
static volatile sig_atomic_t g_lc_sig_num      = 0;
static volatile sig_atomic_t g_lc_sig_wfd      = -1;
static struct sigaction      g_lc_prev_sigint;
static struct sigaction      g_lc_prev_sigterm;
static struct sigaction      g_lc_prev_sigpipe;

static void lc_signal_handler(int sig) {
    int saved_errno = errno;
    __atomic_store_n(&g_lc_sig_num, (sig_atomic_t)sig, __ATOMIC_RELEASE);
    __atomic_store_n(&g_lc_sig_received, 1, __ATOMIC_RELEASE);
    int wfd = (int)__atomic_load_n(&g_lc_sig_wfd, __ATOMIC_ACQUIRE);
    if (wfd >= 0) {
        uint8_t b = 1u;
        ssize_t r = write(wfd, &b, 1u);
        (void)r;
    }
    errno = saved_errno;
}

static void lc_signal_efd(int efd) {
    if (efd < 0) return;
    uint64_t one = 1u;
    ssize_t r = write(efd, &one, sizeof(one));
    (void)r;
}

static void lc_signal_pipe_byte(int wfd) {
    if (wfd < 0) return;
    uint8_t b = 1u;
    ssize_t r = write(wfd, &b, 1u);
    (void)r;
}

/* ============================================================================
 * Validation, Formatting & Lifecycle Initialization
 * ============================================================================ */

int tripi_lifecycle_parse_grace_ms(const char *s, uint32_t *out_ms) {
    if (!s || !s[0] || !out_ms) return -1;
    uint64_t val = 0u;
    for (size_t i = 0u; s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < '0' || c > '9') return -1;
        uint64_t d = (uint64_t)(c - '0');
        if (val > (UINT64_MAX - d) / 10u) return -1;
        val = val * 10u + d;
    }
    if (val > (uint64_t)TRIPI_LIFECYCLE_MAX_GRACE_MS) return -1;
    *out_ms = (uint32_t)val;
    return 0;
}

const char *tripi_lifecycle_state_str(TriPiServerState state) {
    switch (state) {
        case TRIPI_SRV_STARTING: return "starting";
        case TRIPI_SRV_READY:    return "ready";
        case TRIPI_SRV_DRAINING: return "draining";
        case TRIPI_SRV_STOPPING: return "stopping";
        default:                 return "unknown";
    }
}

int tripi_lifecycle_init(TriPiServerLifecycle *lc, uint32_t shutdown_grace_ms) {
    if (!lc) return -1;
    if (shutdown_grace_ms > TRIPI_LIFECYCLE_MAX_GRACE_MS) return -1;

    memset(lc, 0, sizeof(*lc));
    lc->sig_pipe[0]      = -1;
    lc->sig_pipe[1]      = -1;
    lc->idle_wake_fd     = -1;
    lc->cancel_wake_fd   = -1;
    lc->state            = TRIPI_SRV_STARTING;
    lc->accepting        = true;
    lc->shutdown_grace_ms = shutdown_grace_ms;
    __atomic_store_n(&lc->state_atomic, (int)TRIPI_SRV_STARTING, __ATOMIC_RELAXED);
    __atomic_store_n(&lc->ready_mask_atomic, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&lc->local_shutdown_flag, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&lc->forced_cancel_flag, 0, __ATOMIC_RELAXED);

    for (int i = 0; i < TRIPI_LIFECYCLE_MAX_CONNS; i++) {
        lc->conns[i].fd = -1;
    }

    if (pipe2(lc->sig_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        lc->sig_pipe[0] = -1;
        lc->sig_pipe[1] = -1;
        return -1;
    }
    lc->idle_wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (lc->idle_wake_fd < 0) {
        close(lc->sig_pipe[0]);
        close(lc->sig_pipe[1]);
        lc->sig_pipe[0] = -1;
        lc->sig_pipe[1] = -1;
        return -1;
    }
    lc->cancel_wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (lc->cancel_wake_fd < 0) {
        close(lc->idle_wake_fd);
        close(lc->sig_pipe[0]);
        close(lc->sig_pipe[1]);
        lc->idle_wake_fd = -1;
        lc->sig_pipe[0]  = -1;
        lc->sig_pipe[1]  = -1;
        return -1;
    }

    if (pthread_mutex_init(&lc->mu, NULL) != 0) {
        goto fail_fds;
    }
    if (pthread_mutex_init(&lc->conn_mu, NULL) != 0) {
        pthread_mutex_destroy(&lc->mu);
        goto fail_fds;
    }
    if (pthread_cond_init(&lc->conn_cv, NULL) != 0) {
        pthread_mutex_destroy(&lc->conn_mu);
        pthread_mutex_destroy(&lc->mu);
        goto fail_fds;
    }

    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        pthread_cond_destroy(&lc->conn_cv);
        pthread_mutex_destroy(&lc->conn_mu);
        pthread_mutex_destroy(&lc->mu);
        goto fail_fds;
    }
    int clk_rc = pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    int cv_rc  = (clk_rc == 0) ? pthread_cond_init(&lc->cv, &cattr) : -1;
    pthread_condattr_destroy(&cattr);
    if (cv_rc != 0) {
        pthread_cond_destroy(&lc->conn_cv);
        pthread_mutex_destroy(&lc->conn_mu);
        pthread_mutex_destroy(&lc->mu);
        goto fail_fds;
    }

    lc->initialized = true;
    return 0;

fail_fds:
    close(lc->cancel_wake_fd);
    close(lc->idle_wake_fd);
    close(lc->sig_pipe[0]);
    close(lc->sig_pipe[1]);
    lc->cancel_wake_fd = -1;
    lc->idle_wake_fd   = -1;
    lc->sig_pipe[0]    = -1;
    lc->sig_pipe[1]    = -1;
    return -1;
}

void tripi_lifecycle_destroy(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return;

    if (lc->signal_handlers_installed) {
        tripi_lifecycle_uninstall_signal_handlers(lc);
    }

    /* Defensive close of any remaining unregistered FDs under conn_mu */
    pthread_mutex_lock(&lc->conn_mu);
    for (int i = 0; i < TRIPI_LIFECYCLE_MAX_CONNS; i++) {
        if (lc->conns[i].fd >= 0) {
            close(lc->conns[i].fd);
            lc->conns[i].fd = -1;
        }
    }
    pthread_mutex_unlock(&lc->conn_mu);

    if (lc->cancel_wake_fd >= 0) { close(lc->cancel_wake_fd); lc->cancel_wake_fd = -1; }
    if (lc->idle_wake_fd >= 0)   { close(lc->idle_wake_fd);   lc->idle_wake_fd   = -1; }
    if (lc->sig_pipe[0] >= 0)    { close(lc->sig_pipe[0]);    lc->sig_pipe[0]    = -1; }
    if (lc->sig_pipe[1] >= 0)    { close(lc->sig_pipe[1]);    lc->sig_pipe[1]    = -1; }

    pthread_cond_destroy(&lc->cv);
    pthread_cond_destroy(&lc->conn_cv);
    pthread_mutex_destroy(&lc->conn_mu);
    pthread_mutex_destroy(&lc->mu);
    lc->initialized = false;
}

/* ============================================================================
 * Signal-Safe Self-Pipe Trigger & Transport Binding
 * ============================================================================ */

int tripi_lifecycle_install_signal_handlers(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized || lc->sig_pipe[1] < 0) return -1;
    if (lc->signal_handlers_installed) return 0;

    __atomic_store_n(&g_lc_sig_received, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_lc_sig_num, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_lc_sig_wfd, (sig_atomic_t)lc->sig_pipe[1], __ATOMIC_RELEASE);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = lc_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;

    if (sigaction(SIGINT, &sa, &g_lc_prev_sigint) != 0) {
        __atomic_store_n(&g_lc_sig_wfd, -1, __ATOMIC_RELEASE);
        return -1;
    }
    if (sigaction(SIGTERM, &sa, &g_lc_prev_sigterm) != 0) {
        (void)sigaction(SIGINT, &g_lc_prev_sigint, NULL);
        __atomic_store_n(&g_lc_sig_wfd, -1, __ATOMIC_RELEASE);
        return -1;
    }

    struct sigaction sa_ign;
    memset(&sa_ign, 0, sizeof(sa_ign));
    sa_ign.sa_handler = SIG_IGN;
    sigemptyset(&sa_ign.sa_mask);
    (void)sigaction(SIGPIPE, &sa_ign, &g_lc_prev_sigpipe);

    lc->signal_handlers_installed = true;
    return 0;
}

void tripi_lifecycle_uninstall_signal_handlers(TriPiServerLifecycle *lc) {
    if (!lc || !lc->signal_handlers_installed) return;
    (void)sigaction(SIGINT,  &g_lc_prev_sigint,  NULL);
    (void)sigaction(SIGTERM, &g_lc_prev_sigterm, NULL);
    (void)sigaction(SIGPIPE, &g_lc_prev_sigpipe, NULL);
    __atomic_store_n(&g_lc_sig_wfd, -1, __ATOMIC_RELEASE);
    lc->signal_handlers_installed = false;
}

void tripi_lifecycle_trigger_shutdown(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return;
    __atomic_store_n(&lc->local_shutdown_flag, 1, __ATOMIC_RELEASE);
    lc_signal_pipe_byte(lc->sig_pipe[1]);
}

bool tripi_lifecycle_shutdown_signaled(const TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return false;
    if (__atomic_load_n(&lc->local_shutdown_flag, __ATOMIC_ACQUIRE) != 0) return true;
    if (lc->signal_handlers_installed &&
        __atomic_load_n(&g_lc_sig_received, __ATOMIC_ACQUIRE) != 0) {
        return true;
    }
    return false;
}

int tripi_lifecycle_last_signal(const TriPiServerLifecycle *lc) {
    if (!lc || !lc->signal_handlers_installed) return 0;
    return (int)__atomic_load_n(&g_lc_sig_num, __ATOMIC_ACQUIRE);
}

int tripi_lifecycle_signal_wake_fd(const TriPiServerLifecycle *lc) {
    return (lc && lc->initialized) ? lc->sig_pipe[0] : -1;
}

void tripi_lifecycle_drain_signal_pipe(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized || lc->sig_pipe[0] < 0) return;
    uint8_t buf[64];
    for (;;) {
        ssize_t n = read(lc->sig_pipe[0], buf, sizeof(buf));
        if (n <= 0) break;
    }
}

void tripi_lifecycle_bind_transport(TriPiServerLifecycle *lc, TriPiHttpTransport *tp) {
    if (!lc || !lc->initialized || !tp) return;
    tp->shutdown_flag = &lc->forced_cancel_flag;
    tp->stop_efd      = lc->cancel_wake_fd;
}

int tripi_lifecycle_idle_wake_fd(const TriPiServerLifecycle *lc) {
    return (lc && lc->initialized) ? lc->idle_wake_fd : -1;
}

int tripi_lifecycle_cancel_wake_fd(const TriPiServerLifecycle *lc) {
    return (lc && lc->initialized) ? lc->cancel_wake_fd : -1;
}

/* ============================================================================
 * State Machine Transitions, Readiness & Request Admission Gating
 * ============================================================================ */

void tripi_lifecycle_set_readiness_components(TriPiServerLifecycle *lc,
                                              bool routes_ready,
                                              bool models_ready,
                                              bool workers_ready) {
    if (!lc || !lc->initialized) return;
    unsigned mask = (routes_ready  ? READY_BIT_ROUTES  : 0u) |
                    (models_ready  ? READY_BIT_MODELS  : 0u) |
                    (workers_ready ? READY_BIT_WORKERS : 0u);
    pthread_mutex_lock(&lc->mu);
    lc->routes_ready  = routes_ready;
    lc->models_ready  = models_ready;
    lc->workers_ready = workers_ready;
    __atomic_store_n(&lc->ready_mask_atomic, mask, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&lc->mu);
}

int tripi_lifecycle_mark_ready(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return -1;
    pthread_mutex_lock(&lc->mu);
    if (lc->state == TRIPI_SRV_STOPPING || lc->state == TRIPI_SRV_DRAINING || lc->shutdown_requested) {
        pthread_mutex_unlock(&lc->mu);
        return -1;
    }
    if (!lc->routes_ready || !lc->models_ready || !lc->workers_ready) {
        pthread_mutex_unlock(&lc->mu);
        return -1;
    }
    lc->state = TRIPI_SRV_READY;
    __atomic_store_n(&lc->state_atomic, (int)TRIPI_SRV_READY, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&lc->cv);
    pthread_mutex_unlock(&lc->mu);
    return 0;
}

int tripi_lifecycle_begin_drain(TriPiServerLifecycle *lc, bool for_shutdown) {
    if (!lc || !lc->initialized) return -1;
    pthread_mutex_lock(&lc->mu);
    if (lc->state == TRIPI_SRV_STOPPING) {
        pthread_mutex_unlock(&lc->mu);
        return -1;
    }
    if (for_shutdown) {
        lc->shutdown_requested = true;
        lc->accepting          = false;
    }
    if (lc->state != TRIPI_SRV_DRAINING) {
        lc->state            = TRIPI_SRV_DRAINING;
        lc->drain_start_mono = tripi_mono_sec();
        __atomic_store_n(&lc->state_atomic, (int)TRIPI_SRV_DRAINING, __ATOMIC_RELEASE);
    }
    pthread_cond_broadcast(&lc->cv);
    pthread_mutex_unlock(&lc->mu);

    if (for_shutdown) {
        __atomic_store_n(&lc->local_shutdown_flag, 1, __ATOMIC_RELEASE);
        lc_signal_pipe_byte(lc->sig_pipe[1]);
        /* Close & count idle connections BEFORE signaling idle_wake_fd so idle workers
         * cannot wake and unregister before tripi_lifecycle_close_idle_conns() sees them. */
        (void)tripi_lifecycle_close_idle_conns(lc);
        lc_signal_efd(lc->idle_wake_fd);
    }
    return 0;
}

int tripi_lifecycle_resume(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return -1;
    pthread_mutex_lock(&lc->mu);
    if (lc->state == TRIPI_SRV_STOPPING || lc->shutdown_requested ||
        lc->state == TRIPI_SRV_STARTING) {
        pthread_mutex_unlock(&lc->mu);
        return -1;
    }
    if (!lc->routes_ready || !lc->models_ready || !lc->workers_ready) {
        pthread_mutex_unlock(&lc->mu);
        return -1;
    }
    lc->state     = TRIPI_SRV_READY;
    lc->accepting = true;
    __atomic_store_n(&lc->state_atomic, (int)TRIPI_SRV_READY, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&lc->cv);
    pthread_mutex_unlock(&lc->mu);
    return 0;
}

int tripi_lifecycle_begin_stopping(TriPiServerLifecycle *lc, bool force_cancel) {
    if (!lc || !lc->initialized) return -1;
    bool newly_forced = false;
    pthread_mutex_lock(&lc->mu);
    lc->shutdown_requested = true;
    lc->accepting          = false;
    lc->state              = TRIPI_SRV_STOPPING;
    __atomic_store_n(&lc->state_atomic, (int)TRIPI_SRV_STOPPING, __ATOMIC_RELEASE);
    if (force_cancel) {
        if (!lc->forced_cancel_triggered) {
            lc->forced_cancel_triggered = true;
            lc->total_forced_cancels++;
            newly_forced = true;
        }
        __atomic_store_n(&lc->forced_cancel_flag, 1, __ATOMIC_RELEASE);
    }
    pthread_cond_broadcast(&lc->cv);
    pthread_mutex_unlock(&lc->mu);

    __atomic_store_n(&lc->local_shutdown_flag, 1, __ATOMIC_RELEASE);
    lc_signal_pipe_byte(lc->sig_pipe[1]);
    lc_signal_efd(lc->idle_wake_fd);
    if (force_cancel || newly_forced) {
        lc_signal_efd(lc->cancel_wake_fd);
        (void)tripi_lifecycle_shutdown_all_conns(lc);
    }
    return 0;
}

TriPiServerState tripi_lifecycle_state(const TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return TRIPI_SRV_STOPPING;
    return (TriPiServerState)__atomic_load_n(&lc->state_atomic, __ATOMIC_ACQUIRE);
}

bool tripi_lifecycle_is_ready(const TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return false;
    int st = __atomic_load_n(&lc->state_atomic, __ATOMIC_ACQUIRE);
    unsigned mask = __atomic_load_n(&lc->ready_mask_atomic, __ATOMIC_ACQUIRE);
    return (st == (int)TRIPI_SRV_READY) && (mask == READY_BIT_ALL);
}

bool tripi_lifecycle_is_draining(const TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return false;
    return __atomic_load_n(&lc->state_atomic, __ATOMIC_ACQUIRE) == (int)TRIPI_SRV_DRAINING;
}

bool tripi_lifecycle_is_stopping(const TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return true;
    return __atomic_load_n(&lc->state_atomic, __ATOMIC_ACQUIRE) == (int)TRIPI_SRV_STOPPING;
}

bool tripi_lifecycle_is_shutdown_draining(const TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return true;
    if (__atomic_load_n(&lc->local_shutdown_flag, __ATOMIC_ACQUIRE) != 0) return true;
    if (tripi_lifecycle_is_stopping(lc)) return true;
    if (lc->signal_handlers_installed &&
        __atomic_load_n(&g_lc_sig_received, __ATOMIC_ACQUIRE) != 0) {
        return true;
    }
    return false;
}

bool tripi_lifecycle_forced_cancel_triggered(const TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return false;
    return __atomic_load_n(&lc->forced_cancel_flag, __ATOMIC_ACQUIRE) != 0;
}

void tripi_lifecycle_get_stats(TriPiServerLifecycle *lc, TriPiLifecycleStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!lc || !lc->initialized) {
        out->state = TRIPI_SRV_STOPPING;
        return;
    }
    pthread_mutex_lock(&lc->mu);
    out->state                      = lc->state;
    out->routes_ready               = lc->routes_ready;
    out->models_ready               = lc->models_ready;
    out->workers_ready              = lc->workers_ready;
    out->ready                      = (lc->state == TRIPI_SRV_READY &&
                                       lc->routes_ready && lc->models_ready && lc->workers_ready);
    out->accepting                  = lc->accepting;
    out->shutdown_requested         = lc->shutdown_requested;
    out->forced_cancel_triggered    = lc->forced_cancel_triggered;
    out->shutdown_grace_ms          = lc->shutdown_grace_ms;
    out->active_conns               = lc->tracked_conns;
    out->in_flight_requests         = lc->in_flight_requests;
    out->in_flight_inference        = lc->in_flight_inference;
    out->in_flight_control          = lc->in_flight_control;
    out->total_admitted_inference   = lc->total_admitted_inference;
    out->total_admitted_control     = lc->total_admitted_control;
    out->total_rejected_drain       = lc->total_rejected_drain;
    out->total_rejected_not_ready   = lc->total_rejected_not_ready;
    out->total_idle_closed_on_drain = lc->total_idle_closed_on_drain;
    out->total_forced_cancels       = lc->total_forced_cancels;
    pthread_mutex_unlock(&lc->mu);
}

TriPiLifecycleReqClass tripi_lifecycle_route_class(const TriPiHttpRoute *rt, const TriPiHttpReq *req) {
    if (rt) {
        if (rt->flags & (TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_METRICS |
                         TRIPI_HTTP_ROUTE_ADMIN | TRIPI_HTTP_ROUTE_CONTROL)) {
            return TRIPI_REQ_CLASS_CONTROL;
        }
        if (rt->flags & TRIPI_HTTP_ROUTE_INFERENCE) {
            return TRIPI_REQ_CLASS_INFERENCE;
        }
        if (rt->path) {
            if (strcmp(rt->path, "/health") == 0 ||
                strcmp(rt->path, "/ready") == 0 ||
                strcmp(rt->path, "/metrics") == 0 ||
                strncmp(rt->path, "/metrics/", 9u) == 0 ||
                strncmp(rt->path, "/v1/admin/", 10u) == 0) {
                return TRIPI_REQ_CLASS_CONTROL;
            }
        }
    } else if (req && req->path[0]) {
        if (strcmp(req->path, "/health") == 0 ||
            strcmp(req->path, "/ready") == 0 ||
            strcmp(req->path, "/metrics") == 0 ||
            strncmp(req->path, "/metrics/", 9u) == 0 ||
            strncmp(req->path, "/v1/admin/", 10u) == 0) {
            return TRIPI_REQ_CLASS_CONTROL;
        }
    }
    return TRIPI_REQ_CLASS_INFERENCE;
}

TriPiAdmitResult tripi_lifecycle_admit_request(TriPiServerLifecycle *lc,
                                               TriPiLifecycleReqClass req_class) {
    if (!lc || !lc->initialized) return TRIPI_ADMIT_INVALID;

    pthread_mutex_lock(&lc->mu);
    TriPiServerState st = lc->state;
    if (req_class == TRIPI_REQ_CLASS_CONTROL) {
        /* Control & probe routes (/health, /ready, /metrics, admin) stay available across states */
        lc->in_flight_requests++;
        lc->in_flight_control++;
        lc->total_admitted_control++;
        pthread_mutex_unlock(&lc->mu);
        return TRIPI_ADMIT_OK;
    }

    /* Inference / mutable work: admitted ONLY in READY with all readiness components usable */
    if (st == TRIPI_SRV_READY && lc->routes_ready && lc->models_ready && lc->workers_ready) {
        lc->in_flight_requests++;
        lc->in_flight_inference++;
        lc->total_admitted_inference++;
        pthread_mutex_unlock(&lc->mu);
        return TRIPI_ADMIT_OK;
    }

    TriPiAdmitResult res = TRIPI_ADMIT_STARTING;
    if (st == TRIPI_SRV_DRAINING) {
        lc->total_rejected_drain++;
        res = TRIPI_ADMIT_DRAINING;
    } else if (st == TRIPI_SRV_STOPPING) {
        lc->total_rejected_drain++;
        res = TRIPI_ADMIT_STOPPING;
    } else {
        lc->total_rejected_not_ready++;
        res = TRIPI_ADMIT_STARTING;
    }
    pthread_mutex_unlock(&lc->mu);
    return res;
}

void tripi_lifecycle_release_request(TriPiServerLifecycle *lc,
                                     TriPiLifecycleReqClass req_class) {
    if (!lc || !lc->initialized) return;
    pthread_mutex_lock(&lc->mu);
    if (req_class == TRIPI_REQ_CLASS_CONTROL) {
        if (lc->in_flight_control > 0) lc->in_flight_control--;
    } else {
        if (lc->in_flight_inference > 0) lc->in_flight_inference--;
    }
    if (lc->in_flight_requests > 0) lc->in_flight_requests--;
    if (lc->in_flight_requests == 0) {
        pthread_cond_broadcast(&lc->cv);
    }
    pthread_mutex_unlock(&lc->mu);
}

static void lc_release_inference_cleanup(void *ctx) {
    tripi_lifecycle_release_request((TriPiServerLifecycle *)ctx, TRIPI_REQ_CLASS_INFERENCE);
}

static void lc_release_control_cleanup(void *ctx) {
    tripi_lifecycle_release_request((TriPiServerLifecycle *)ctx, TRIPI_REQ_CLASS_CONTROL);
}

void tripi_lifecycle_http_admit_cb(TriPiHttpConn *conn,
                                   const TriPiHttpReq *req,
                                   const TriPiHttpRoute *matched_route,
                                   TriPiHttpAuthzDecision *decision,
                                   void *ctx) {
    if (!decision) return;
    TriPiServerLifecycle *lc = (TriPiServerLifecycle *)ctx;
    if (!lc || !conn) {
        decision->action = TRIPI_HTTP_AUTHZ_ALLOW;
        return;
    }

    TriPiLifecycleReqClass rclass = tripi_lifecycle_route_class(matched_route, req);
    TriPiAdmitResult ar = tripi_lifecycle_admit_request(lc, rclass);
    if (ar != TRIPI_ADMIT_OK) {
        decision->action        = TRIPI_HTTP_AUTHZ_DENY;
        decision->status        = 503;
        decision->status_text   = "Service Unavailable";
        decision->retry_after_s = 1;
        if (ar == TRIPI_ADMIT_DRAINING) {
            decision->message = "server is draining; not accepting new inference requests";
        } else if (ar == TRIPI_ADMIT_STOPPING) {
            decision->message = "server is stopping; not accepting new inference requests";
        } else {
            decision->message = "server is starting and not yet ready";
        }
        return;
    }

    TriPiHttpCleanupFn cfn = (rclass == TRIPI_REQ_CLASS_CONTROL)
                           ? lc_release_control_cleanup
                           : lc_release_inference_cleanup;
    if (tripi_http_conn_add_cleanup(conn, cfn, lc) != 0) {
        tripi_lifecycle_release_request(lc, rclass);
        decision->action      = TRIPI_HTTP_AUTHZ_DENY;
        decision->status      = 500;
        decision->status_text = "Internal Server Error";
        decision->message     = "failed to register request lifecycle cleanup";
        return;
    }
    decision->action = TRIPI_HTTP_AUTHZ_ALLOW;
}

void tripi_lifecycle_handle_ready(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    TriPiServerLifecycle *lc = (TriPiServerLifecycle *)ctx;
    TriPiLifecycleStats st;
    tripi_lifecycle_get_stats(lc, &st);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_printf(&jb,
        "{\"ready\":%s,\"state\":\"%s\",\"routes_ready\":%s,\"models_ready\":%s,\"workers_ready\":%s}",
        st.ready ? "true" : "false",
        tripi_lifecycle_state_str(st.state),
        st.routes_ready ? "true" : "false",
        st.models_ready ? "true" : "false",
        st.workers_ready ? "true" : "false");

    if (st.ready) {
        (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    } else {
        const char *extra = (st.state == TRIPI_SRV_STARTING || st.state == TRIPI_SRV_DRAINING)
                          ? "Retry-After: 1\r\n" : NULL;
        (void)tripi_http_conn_send_json_ex(conn, 503, "Service Unavailable", extra, jb.buf, jb.len);
    }
    tripi_jb_free(&jb);
}

/* ============================================================================
 * Coordinated Connection / FD & Joinable Worker Registry
 * Strict Lock Order: conn_mu -> mu (never mu -> conn_mu)
 * ============================================================================ */

int tripi_lifecycle_conn_register(TriPiServerLifecycle *lc, int fd, bool managed_thread,
                                  TriPiConnHandle *out_handle) {
    if (!lc || !lc->initialized || fd < 0 || !out_handle) return -1;
    out_handle->slot    = -1;
    out_handle->conn_id = 0u;

    pthread_mutex_lock(&lc->conn_mu);
    pthread_mutex_lock(&lc->mu);
    bool can_accept = (lc->accepting && lc->state != TRIPI_SRV_STOPPING);
    if (!can_accept) {
        pthread_mutex_unlock(&lc->mu);
        pthread_mutex_unlock(&lc->conn_mu);
        return -1;
    }

    int slot = -1;
    for (int i = 0; i < TRIPI_LIFECYCLE_MAX_CONNS; i++) {
        if (!lc->conns[i].occupied) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        pthread_mutex_unlock(&lc->mu);
        pthread_mutex_unlock(&lc->conn_mu);
        return -1;
    }

    TriPiConnSlot *s = &lc->conns[slot];
    memset(s, 0, sizeof(*s));
    s->occupied       = true;
    s->managed_thread = managed_thread;
    s->fd             = fd;
    s->conn_id        = ++lc->next_conn_id;
    lc->active_conns++;
    lc->tracked_conns++;

    out_handle->slot    = slot;
    out_handle->conn_id = s->conn_id;

    pthread_mutex_unlock(&lc->mu);
    pthread_mutex_unlock(&lc->conn_mu);
    return 0;
}

void tripi_lifecycle_conn_set_thread(TriPiServerLifecycle *lc, TriPiConnHandle handle,
                                     pthread_t thread) {
    if (!lc || !lc->initialized) return;
    if (handle.slot < 0 || handle.slot >= TRIPI_LIFECYCLE_MAX_CONNS) return;

    pthread_mutex_lock(&lc->conn_mu);
    TriPiConnSlot *s = &lc->conns[handle.slot];
    if (s->occupied && s->conn_id == handle.conn_id) {
        s->thread       = thread;
        s->thread_ready = true;
        pthread_cond_broadcast(&lc->conn_cv);
    }
    pthread_mutex_unlock(&lc->conn_mu);
}

void tripi_lifecycle_conn_abort_register(TriPiServerLifecycle *lc, TriPiConnHandle handle) {
    if (!lc || !lc->initialized) return;
    if (handle.slot < 0 || handle.slot >= TRIPI_LIFECYCLE_MAX_CONNS) return;

    pthread_mutex_lock(&lc->conn_mu);
    TriPiConnSlot *s = &lc->conns[handle.slot];
    if (s->occupied && s->conn_id == handle.conn_id) {
        if (s->fd >= 0) {
            close(s->fd);
            s->fd = -1;
        }
        bool was_live = !s->worker_done;
        memset(s, 0, sizeof(*s));
        s->fd = -1;
        if (was_live && lc->active_conns > 0) lc->active_conns--;
        pthread_cond_broadcast(&lc->conn_cv);

        pthread_mutex_lock(&lc->mu);
        if (was_live && lc->tracked_conns > 0) lc->tracked_conns--;
        if (lc->tracked_conns == 0 && lc->in_flight_requests == 0) {
            pthread_cond_broadcast(&lc->cv);
        }
        pthread_mutex_unlock(&lc->mu);
    }
    pthread_mutex_unlock(&lc->conn_mu);
}

bool tripi_lifecycle_conn_set_active(TriPiServerLifecycle *lc, TriPiConnHandle handle, bool active) {
    if (!lc || !lc->initialized) return false;
    if (handle.slot < 0 || handle.slot >= TRIPI_LIFECYCLE_MAX_CONNS) return false;

    bool ok = false;
    pthread_mutex_lock(&lc->conn_mu);
    TriPiConnSlot *s = &lc->conns[handle.slot];
    if (s->occupied && s->conn_id == handle.conn_id && s->fd >= 0) {
        if (active && s->close_requested) {
            ok = false;
        } else {
            s->active_req = active;
            ok = true;
        }
    }
    pthread_mutex_unlock(&lc->conn_mu);
    return ok;
}

void tripi_lifecycle_conn_close_and_unregister(TriPiServerLifecycle *lc, TriPiConnHandle handle) {
    if (!lc || !lc->initialized) return;
    if (handle.slot < 0 || handle.slot >= TRIPI_LIFECYCLE_MAX_CONNS) return;

    pthread_mutex_lock(&lc->conn_mu);
    TriPiConnSlot *s = &lc->conns[handle.slot];
    if (s->occupied && s->conn_id == handle.conn_id && !s->worker_done) {
        /* Strictly coordinate close(fd) + unregister under conn_mu to prevent FD-reuse races */
        if (s->fd >= 0) {
            close(s->fd);
            s->fd = -1;
        }
        s->active_req  = false;
        s->worker_done = true;
        if (lc->active_conns > 0) lc->active_conns--;

        if (!s->managed_thread) {
            memset(s, 0, sizeof(*s));
            s->fd = -1;
        }
        pthread_cond_broadcast(&lc->conn_cv);

        pthread_mutex_lock(&lc->mu);
        if (lc->tracked_conns > 0) lc->tracked_conns--;
        if (lc->tracked_conns == 0 && lc->in_flight_requests == 0) {
            pthread_cond_broadcast(&lc->cv);
        }
        pthread_mutex_unlock(&lc->mu);
    }
    pthread_mutex_unlock(&lc->conn_mu);
}

int tripi_lifecycle_close_idle_conns(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return 0;
    int closed = 0;
    pthread_mutex_lock(&lc->conn_mu);
    for (int i = 0; i < TRIPI_LIFECYCLE_MAX_CONNS; i++) {
        TriPiConnSlot *s = &lc->conns[i];
        if (s->occupied && s->fd >= 0 && !s->active_req && !s->close_requested) {
            s->close_requested = true;
            (void)shutdown(s->fd, SHUT_RDWR);
            closed++;
        }
    }
    pthread_mutex_unlock(&lc->conn_mu);

    if (closed > 0) {
        pthread_mutex_lock(&lc->mu);
        lc->total_idle_closed_on_drain += (uint64_t)closed;
        pthread_mutex_unlock(&lc->mu);
    }
    return closed;
}

int tripi_lifecycle_shutdown_all_conns(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return 0;
    int count = 0;
    pthread_mutex_lock(&lc->conn_mu);
    for (int i = 0; i < TRIPI_LIFECYCLE_MAX_CONNS; i++) {
        TriPiConnSlot *s = &lc->conns[i];
        if (s->occupied && s->fd >= 0) {
            s->close_requested = true;
            (void)shutdown(s->fd, SHUT_RDWR);
            count++;
        }
    }
    pthread_mutex_unlock(&lc->conn_mu);
    return count;
}

int tripi_lifecycle_reap_workers(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return 0;
    pthread_t to_join[TRIPI_LIFECYCLE_MAX_CONNS];
    int       slots[TRIPI_LIFECYCLE_MAX_CONNS];
    int       n = 0;

    pthread_mutex_lock(&lc->conn_mu);
    for (int i = 0; i < TRIPI_LIFECYCLE_MAX_CONNS; i++) {
        TriPiConnSlot *s = &lc->conns[i];
        if (s->occupied && s->managed_thread && s->thread_ready && s->worker_done && !s->joining) {
            s->joining = true;
            to_join[n] = s->thread;
            slots[n]   = i;
            n++;
        }
    }
    pthread_mutex_unlock(&lc->conn_mu);

    for (int i = 0; i < n; i++) {
        (void)pthread_join(to_join[i], NULL);
    }

    if (n > 0) {
        pthread_mutex_lock(&lc->conn_mu);
        for (int i = 0; i < n; i++) {
            TriPiConnSlot *s = &lc->conns[slots[i]];
            memset(s, 0, sizeof(*s));
            s->fd = -1;
        }
        pthread_cond_broadcast(&lc->conn_cv);
        pthread_mutex_unlock(&lc->conn_mu);
    }
    return n;
}

void tripi_lifecycle_join_workers(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return;

    pthread_mutex_lock(&lc->conn_mu);
    for (;;) {
        int found = -1;
        bool any_occupied = false;
        pthread_t th;
        memset(&th, 0, sizeof(th));

        for (int i = 0; i < TRIPI_LIFECYCLE_MAX_CONNS; i++) {
            TriPiConnSlot *s = &lc->conns[i];
            if (!s->occupied) continue;
            any_occupied = true;
            if (s->managed_thread && s->thread_ready && !s->joining) {
                s->joining = true;
                th    = s->thread;
                found = i;
                break;
            }
        }

        if (found >= 0) {
            pthread_mutex_unlock(&lc->conn_mu);
            (void)pthread_join(th, NULL);
            pthread_mutex_lock(&lc->conn_mu);
            memset(&lc->conns[found], 0, sizeof(lc->conns[found]));
            lc->conns[found].fd = -1;
            pthread_cond_broadcast(&lc->conn_cv);
            continue;
        }

        if (!any_occupied && lc->active_conns == 0) {
            break;
        }
        pthread_cond_wait(&lc->conn_cv, &lc->conn_mu);
    }
    pthread_mutex_unlock(&lc->conn_mu);
}

/* ============================================================================
 * Monotonic Grace Wait, Ordered Teardown & Accept Loop
 * ============================================================================ */

TriPiDrainOutcome tripi_lifecycle_wait_grace(TriPiServerLifecycle *lc, int64_t grace_ms_override) {
    if (!lc || !lc->initialized) return TRIPI_DRAIN_ERR;

    uint64_t grace_ms = (grace_ms_override >= 0)
                      ? (uint64_t)grace_ms_override
                      : (uint64_t)lc->shutdown_grace_ms;

    struct timespec dl;
    if (clock_gettime(CLOCK_MONOTONIC, &dl) != 0) {
        return TRIPI_DRAIN_ERR;
    }
    dl.tv_sec  += (time_t)(grace_ms / 1000u);
    dl.tv_nsec += (long)((grace_ms % 1000u) * 1000000u);
    if (dl.tv_nsec >= 1000000000L) {
        dl.tv_sec  += 1;
        dl.tv_nsec -= 1000000000L;
    }

    TriPiDrainOutcome out = TRIPI_DRAIN_CLEAN;
    pthread_mutex_lock(&lc->mu);
    while (lc->tracked_conns > 0 || lc->in_flight_requests > 0) {
        if (grace_ms == 0u) {
            out = TRIPI_DRAIN_TIMED_OUT;
            break;
        }
        int trc = pthread_cond_timedwait(&lc->cv, &lc->mu, &dl);
        if (trc == ETIMEDOUT) {
            out = (lc->tracked_conns == 0 && lc->in_flight_requests == 0)
                ? TRIPI_DRAIN_CLEAN : TRIPI_DRAIN_TIMED_OUT;
            break;
        }
        if (trc != 0 && trc != EINTR) {
            out = TRIPI_DRAIN_TIMED_OUT;
            break;
        }
    }
    pthread_mutex_unlock(&lc->mu);
    return out;
}

void tripi_lifecycle_wait_all_refs_drained(TriPiServerLifecycle *lc) {
    if (!lc || !lc->initialized) return;
    pthread_mutex_lock(&lc->mu);
    while (lc->tracked_conns > 0 || lc->in_flight_requests > 0) {
        pthread_cond_wait(&lc->cv, &lc->mu);
    }
    pthread_mutex_unlock(&lc->mu);
}

TriPiDrainOutcome tripi_lifecycle_run_shutdown(TriPiServerLifecycle *lc,
                                               int *io_listen_fd,
                                               void (*on_force_cancel)(void *ctx),
                                               void *cancel_ctx) {
    if (!lc || !lc->initialized) return TRIPI_DRAIN_ERR;

    /* 1. Stop accepts immediately */
    if (io_listen_fd && *io_listen_fd >= 0) {
        close(*io_listen_fd);
        *io_listen_fd = -1;
    }
    tripi_lifecycle_drain_signal_pipe(lc);

    /* 2. Enter DRAINING (for_shutdown=true) and close idle connections immediately */
    if (tripi_lifecycle_state(lc) != TRIPI_SRV_STOPPING) {
        (void)tripi_lifecycle_begin_drain(lc, true);
    }

    /* 3. Monotonic wait through --shutdown-grace-ms for active requests to complete cleanly */
    TriPiDrainOutcome outcome = tripi_lifecycle_wait_grace(lc, -1);

    /* 4. Enter terminal STOPPING; fire forced cancellation ONLY if grace expired */
    if (outcome == TRIPI_DRAIN_CLEAN) {
        (void)tripi_lifecycle_begin_stopping(lc, false);
    } else {
        (void)tripi_lifecycle_begin_stopping(lc, true);
        if (on_force_cancel) {
            on_force_cancel(cancel_ctx);
        }
    }

    /* 5. Always join ALL worker threads and drain ALL request references BEFORE returning */
    tripi_lifecycle_join_workers(lc);
    tripi_lifecycle_wait_all_refs_drained(lc);
    return outcome;
}

/* ============================================================================
 * Production Accept Loop & Joinable Connection Worker
 * ============================================================================ */

typedef struct {
    TriPiServerLifecycle   *lc;
    const TriPiHttpRouter  *router;
    int                     client_fd;
    TriPiConnHandle         handle;
    TriPiHttpPoolHandle     pool_handle;
    TriPiLifecycleServeOpts opts;
} LcConnWorkerTask;

typedef struct {
    TriPiServerLifecycle *lc;
    TriPiConnHandle       handle;
} LcConnActivityCtx;

static void lc_conn_activity_cb(TriPiHttpConn *conn, bool active, void *ctx) {
    (void)conn;
    LcConnActivityCtx *act = (LcConnActivityCtx *)ctx;
    if (!act || !act->lc) return;
    (void)tripi_lifecycle_conn_set_active(act->lc, act->handle, active);
}

static bool lc_conn_is_draining_cb(void *ctx) {
    const TriPiServerLifecycle *lc = (const TriPiServerLifecycle *)ctx;
    return tripi_lifecycle_is_shutdown_draining(lc) || tripi_lifecycle_is_stopping(lc);
}

static void *lc_conn_worker_main(void *arg) {
    LcConnWorkerTask *t = (LcConnWorkerTask *)arg;
    TriPiServerLifecycle   *lc          = t->lc;
    const TriPiHttpRouter  *router      = t->router;
    int                     fd          = t->client_fd;
    TriPiConnHandle         handle      = t->handle;
    TriPiHttpPoolHandle     pool_handle = t->pool_handle;
    TriPiLifecycleServeOpts opts        = t->opts;
    free(t);

    if (opts.worker_pin_fn) {
        opts.worker_pin_fn();
    }

    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    TriPiHttpConn conn;
    if (tripi_http_conn_init(&conn, &router->tp, &router->limits, fd) == 0) {
        LcConnActivityCtx act = { lc, handle };
        tripi_http_conn_set_idle_stop_fd(&conn, tripi_lifecycle_idle_wake_fd(lc));
        tripi_http_conn_set_activity_hook(&conn, lc_conn_activity_cb, &act);
        tripi_http_conn_set_draining_check(&conn, lc_conn_is_draining_cb, lc);
        if (router->server_cfg_set) {
            tripi_http_conn_set_server_config(&conn, &router->server_cfg);
        }
        if (opts.allow_keep_alive) {
            tripi_http_conn_set_allow_keep_alive(&conn, true);
            if (opts.max_keep_alive_requests > 0) {
                conn.max_requests_per_conn = (uint32_t)opts.max_keep_alive_requests;
            }
        }
        if (opts.conn_pool && pool_handle.slot >= 0) {
            tripi_http_conn_attach_pool(&conn, opts.conn_pool, pool_handle);
        }

        (void)tripi_http_conn_serve(router, &conn);
        tripi_http_conn_destroy(&conn);
    }

    /* Unregister from connection pool BEFORE closing fd so evict_idle can never race close(). */
    if (opts.conn_pool && pool_handle.slot >= 0) {
        tripi_http_conn_pool_unregister(opts.conn_pool, pool_handle);
    }

    /* Atomically closes fd and clears registry slot under conn_mu */
    tripi_lifecycle_conn_close_and_unregister(lc, handle);
    return NULL;
}

void tripi_lifecycle_serve_loop(TriPiServerLifecycle *lc, int listen_fd,
                                const TriPiHttpRouter *router,
                                const TriPiLifecycleServeOpts *opts_in) {
    if (!lc || !lc->initialized || listen_fd < 0 || !router) return;

    TriPiLifecycleServeOpts opts;
    memset(&opts, 0, sizeof(opts));
    if (opts_in) opts = *opts_in;
    int poll_ms = (opts.poll_interval_ms > 0) ? opts.poll_interval_ms : 200;

    int sig_fd = tripi_lifecycle_signal_wake_fd(lc);

    while (!tripi_lifecycle_shutdown_signaled(lc) && !tripi_lifecycle_is_stopping(lc)) {
        (void)tripi_lifecycle_reap_workers(lc);

        pthread_mutex_lock(&lc->mu);
        bool keep_accepting = lc->accepting && lc->state != TRIPI_SRV_STOPPING;
        pthread_mutex_unlock(&lc->mu);
        if (!keep_accepting) break;

        struct pollfd pfds[2];
        pfds[0].fd      = listen_fd;
        pfds[0].events  = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd      = sig_fd;
        pfds[1].events  = POLLIN;
        pfds[1].revents = 0;
        int nfds = (sig_fd >= 0) ? 2 : 1;

        int pr = poll(pfds, (nfds_t)nfds, poll_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (tripi_lifecycle_shutdown_signaled(lc) || tripi_lifecycle_is_stopping(lc)) break;
        if (nfds == 2 && (pfds[1].revents & POLLIN)) break;
        if (pr == 0) continue;
        if (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) break;
        if (!(pfds[0].revents & POLLIN)) continue;

        int cfd = accept(listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED) {
                continue;
            }
            break;
        }

        TriPiHttpPoolHandle phandle = { -1, 0u };
        if (opts.conn_pool) {
            if (tripi_http_conn_pool_at_high_water(opts.conn_pool)) {
                (void)tripi_http_conn_evict_idle(opts.conn_pool, 0u);
            }
            if (tripi_http_conn_pool_register(opts.conn_pool, cfd, &phandle) != 0) {
                (void)tripi_http_conn_evict_idle(opts.conn_pool, 1u);
                if (tripi_http_conn_pool_register(opts.conn_pool, cfd, &phandle) != 0) {
                    close(cfd);
                    continue;
                }
            }
        }

        TriPiConnHandle handle;
        if (tripi_lifecycle_conn_register(lc, cfd, true, &handle) != 0) {
            (void)tripi_lifecycle_reap_workers(lc);
            if (tripi_lifecycle_conn_register(lc, cfd, true, &handle) != 0) {
                if (opts.conn_pool && phandle.slot >= 0) {
                    tripi_http_conn_pool_unregister(opts.conn_pool, phandle);
                }
                close(cfd);
                continue;
            }
        }

        LcConnWorkerTask *task = (LcConnWorkerTask *)malloc(sizeof(LcConnWorkerTask));
        if (!task) {
            if (opts.conn_pool && phandle.slot >= 0) {
                tripi_http_conn_pool_unregister(opts.conn_pool, phandle);
            }
            tripi_lifecycle_conn_abort_register(lc, handle);
            continue;
        }
        task->lc          = lc;
        task->router      = router;
        task->client_fd   = cfd;
        task->handle      = handle;
        task->pool_handle = phandle;
        task->opts        = opts;

        pthread_t th;
        if (pthread_create(&th, NULL, lc_conn_worker_main, task) != 0) {
            free(task);
            if (opts.conn_pool && phandle.slot >= 0) {
                tripi_http_conn_pool_unregister(opts.conn_pool, phandle);
            }
            tripi_lifecycle_conn_abort_register(lc, handle);
            continue;
        }
        tripi_lifecycle_conn_set_thread(lc, handle, th);
    }

    (void)tripi_lifecycle_reap_workers(lc);
}

/* ============================================================================
 * Shared Non-Blocking Backpressured SSE Stream Pump
 * ============================================================================ */

typedef struct {
    TriPiJsonBuf          *tx;
    const char            *hdr;
    size_t                 hdr_len;
    const char            *pfx;
    size_t                 pfx_len;
    const char            *sfx;
    size_t                 sfx_len;
    bool                   is_chat;
    TriPiToolStreamParser *tsparser;
    TriPiJsonBuf          *rf_content;
} LcSseAppendCtx;

static void lc_sse_emit_delta_cb(const TriPiSseDelta *d, void *user) {
    LcSseAppendCtx *c = (LcSseAppendCtx *)user;
    if (d->kind == TRIPI_SSE_DELTA_CONTENT) {
        if (c->rf_content && d->data && d->len > 0u) {
            tripi_jb_raw(c->rf_content, d->data, d->len);
        }
        tripi_jb_raw(c->tx, c->pfx, c->pfx_len);
        tripi_jb_str(c->tx, d->data, d->len);
        tripi_jb_raw(c->tx, c->sfx, c->sfx_len);
    } else if (d->kind == TRIPI_SSE_DELTA_REASONING) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_puts(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
        tripi_jb_str(c->tx, d->data, d->len);
        tripi_jb_puts(c->tx, "},\"finish_reason\":null}]}\n\n");
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_HEAD) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_printf(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":",
                        d->tool_index);
        tripi_jb_cstr(c->tx, d->id ? d->id : "");
        tripi_jb_puts(c->tx, ",\"type\":\"function\",\"function\":{\"name\":");
        tripi_jb_cstr(c->tx, d->name ? d->name : "");
        tripi_jb_puts(c->tx, ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_ARGS) {
        tripi_jb_raw(c->tx, c->hdr, c->hdr_len);
        tripi_jb_printf(c->tx, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":",
                        d->tool_index);
        tripi_jb_str(c->tx, d->data ? d->data : "", d->len);
        tripi_jb_puts(c->tx, "}}]},\"finish_reason\":null}]}\n\n");
    }
}

static void lc_sse_append_chunk_cb(int32_t tok_id, const char *piece, size_t plen, void *user) {
    (void)tok_id;
    LcSseAppendCtx *c = (LcSseAppendCtx *)user;
    if (c->is_chat && c->tsparser) {
        tripi_tool_stream_feed(c->tsparser, piece, plen);
        return;
    }
    tripi_jb_raw(c->tx, c->pfx, c->pfx_len);
    tripi_jb_str(c->tx, piece, plen);
    tripi_jb_raw(c->tx, c->sfx, c->sfx_len);
}

static const TriPiJson *lc_rf_extract_schema(const TriPiJson *jrf, int *out_mode) {
    if (out_mode) *out_mode = 0;
    if (!jrf || jrf->type != TRIPI_JSON_OBJECT) return NULL;
    const char *rft = tripi_json_get_str(jrf, "type", NULL);
    if (!rft) return NULL;
    if (strcmp(rft, "json_object") == 0) {
        if (out_mode) *out_mode = 1;
        return NULL;
    }
    if (strcmp(rft, "json_schema") == 0) {
        if (out_mode) *out_mode = 2;
        const TriPiJson *js = tripi_json_get(jrf, "json_schema");
        if (js && js->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *inner = tripi_json_get(js, "schema");
            if (inner && inner->type == TRIPI_JSON_OBJECT) return inner;
            if (tripi_json_get(js, "type") || tripi_json_get(js, "properties")) return js;
        }
    }
    return NULL;
}

static bool lc_rf_validate_content(const char *content, size_t len, int rf_mode,
                                   const TriPiJson *rf_schema) {
    if (rf_mode == 0 || !content || len == 0u) return true;
    TriPiJson *parsed = tripi_json_parse_ex(content, len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
    if (!parsed) return false;
    bool ok = true;
    if (rf_mode == 2 && rf_schema) {
        ok = (tripi_schema_validate(parsed, rf_schema, NULL, 0) == 0);
    }
    tripi_json_free(parsed);
    return ok;
}

static void lc_jb_append_recall_stats(TriPiJsonBuf *jb, const TriPiSsePumpParams *p) {
    if (!jb || !p || !p->recall_attempted) return;
    tripi_jb_printf(jb, ",\"recall\":{\"injected\":%s,\"top_score\":%.3f,\"query_ms\":%.3f,\"sources\":[",
                    p->recall_injected ? "true" : "false", p->recall_top_score, p->recall_query_ms);
    if (p->recall_sources_csv && p->recall_sources_csv[0]) {
        const char *s = p->recall_sources_csv;
        int idx = 0;
        while (*s) {
            const char *c = strchr(s, ',');
            size_t len = c ? (size_t)(c - s) : strlen(s);
            if (len > 0u) {
                if (idx++ > 0) tripi_jb_putc(jb, ',');
                tripi_jb_str(jb, s, len);
            }
            if (!c) break;
            s = c + 1;
        }
    }
    tripi_jb_puts(jb, "]}");
}

int tripi_server_pump_sse(TriPiHttpConn *conn,
                          const TriPiSsePumpSource *src,
                          void *src_handle,
                          const TriPiSsePumpParams *params,
                          TriPiGenStats *out_stats) {
    if (!conn || !src || !params) return -1;

    TriPiGenStats local_stats;
    memset(&local_stats, 0, sizeof(local_stats));
    TriPiGenStats *st_out = out_stats ? out_stats : &local_stats;

    (void)tripi_http_conn_set_nonblock(conn, true);

    char extra_hdr[600];
    extra_hdr[0] = '\0';
    if (params->recall_injected && params->recall_sources_csv && params->recall_sources_csv[0]) {
        snprintf(extra_hdr, sizeof(extra_hdr), "X-TriPi-Recall-Sources: %s\r\n",
                 params->recall_sources_csv);
    }
    char hdr_buf[2048];
    size_t hdr_len = 0u;
    if (tripi_http_conn_begin_stream(conn, 200, "OK", "text/event-stream",
                                     extra_hdr[0] ? extra_hdr : NULL,
                                     hdr_buf, sizeof(hdr_buf), &hdr_len) != TRIPI_HTTP_SEND_OK) {
        if (src->cancel) src->cancel(src_handle, "stream_header_error");
        if (src->wait_done) (void)src->wait_done(src_handle, st_out);
        return -1;
    }

    const char *req_id     = params->req_id ? params->req_id : "chatcmpl-0";
    const char *model_name = params->model_name ? params->model_name : "tripi";

    TriPiJsonBuf env_hdr;
    tripi_jb_init(&env_hdr, 256u);
    tripi_jb_puts(&env_hdr, "data: {\"id\":");
    tripi_jb_cstr(&env_hdr, req_id);
    tripi_jb_printf(&env_hdr, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    params->is_chat ? "chat.completion.chunk" : "text_completion",
                    params->created);
    tripi_jb_cstr(&env_hdr, model_name);

    TriPiJsonBuf env_pfx;
    tripi_jb_init(&env_pfx, env_hdr.len + 64u);
    tripi_jb_raw(&env_pfx, env_hdr.buf, env_hdr.len);
    tripi_jb_puts(&env_pfx, params->is_chat
                  ? ",\"choices\":[{\"index\":0,\"delta\":{\"content\":"
                  : ",\"choices\":[{\"index\":0,\"text\":");
    const char *env_sfx = params->is_chat ? "},\"finish_reason\":null}]}\n\n"
                                          : ",\"finish_reason\":null}]}\n\n";
    const size_t env_sfx_len = strlen(env_sfx);

    TriPiJsonBuf tx;
    tripi_jb_init(&tx, 4096u);
    size_t tx_sent = 0u;

    tripi_jb_raw(&tx, hdr_buf, hdr_len);
    if (params->is_chat) {
        tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
        tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");
    }

    TriPiToolStreamParser tsparser;
    int rf_mode = 0;
    const TriPiJson *rf_schema = params->is_chat
                               ? lc_rf_extract_schema(params->jresponse_format, &rf_mode) : NULL;
    TriPiJsonBuf rf_content;
    memset(&rf_content, 0, sizeof(rf_content));
    if (params->is_chat && rf_mode != 0) tripi_jb_init(&rf_content, 256u);

    LcSseAppendCtx sctx = {
        .tx         = &tx,
        .hdr        = env_hdr.buf,
        .hdr_len    = env_hdr.len,
        .pfx        = env_pfx.buf,
        .pfx_len    = env_pfx.len,
        .sfx        = env_sfx,
        .sfx_len    = env_sfx_len,
        .is_chat    = params->is_chat,
        .tsparser   = NULL,
        .rf_content = (params->is_chat && rf_mode != 0) ? &rf_content : NULL,
    };
    if (params->is_chat) {
        tripi_tool_stream_init(&tsparser, params->jtools, params->req_seq,
                               params->max_tool_calls, params->parse_tools,
                               params->starts_in_think, lc_sse_emit_delta_cb, &sctx);
        if (params->glimmer_mode) tripi_tool_stream_set_glimmer(&tsparser, true);
        sctx.tsparser = &tsparser;
    }

    int wake_fd = src->wake_fd ? src->wake_fd(src_handle) : -1;
    bool stream_done = false;
    bool sent_final  = false;
    bool sock_err    = false;
    double write_stall_since = 0.0;
    double write_timeout_s = (conn->limits.write_timeout_ms > 0)
                           ? ((double)conn->limits.write_timeout_ms * 1e-3) : 15.0;

    while (!sock_err && !tripi_http_is_shutting_down(&conn->tp)) {
        while (tx.buf && tx_sent < tx.len) {
            size_t wrote = 0u;
            int wrc = tripi_http_conn_write_nonblock(conn, tx.buf + tx_sent, tx.len - tx_sent, &wrote);
            if (wrc > 0) {
                tx_sent += wrote;
                write_stall_since = 0.0;
            } else if (wrc == 0) {
                if (write_stall_since == 0.0) write_stall_since = tripi_mono_sec();
                else if (tripi_mono_sec() - write_stall_since >= write_timeout_s) {
                    conn->write_error  = true;
                    conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_TIMEOUT;
                    sock_err = true;
                }
                break;
            } else {
                sock_err = true;
                break;
            }
        }
        if (sock_err) break;
        if (tx_sent >= tx.len) {
            tx.len  = 0u;
            tx_sent = 0u;
            write_stall_since = 0.0;
            if (sent_final) break;
        }

        if (tx.len == 0u && !stream_done) {
            int n_drained = src->drain_chunks
                          ? src->drain_chunks(src_handle, lc_sse_append_chunk_cb, &sctx)
                          : -1;
            if (n_drained > 0) {
                continue;
            } else if (n_drained < 0) {
                stream_done = true;
                if (src->wait_done) (void)src->wait_done(src_handle, st_out);
                if (src->was_cancelled && src->was_cancelled(src_handle)) {
                    conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
                    sock_err = true;
                    break;
                }
                if (params->is_chat) {
                    tripi_tool_stream_finish(&tsparser);
                    const char *raw_reason = st_out->finish_reason[0] ? st_out->finish_reason : "stop";
                    const char *fin_reason = (tsparser.n_tool_calls > 0 && strcmp(raw_reason, "length") != 0)
                                           ? "tool_calls" : raw_reason;
                    if (rf_mode != 0 && strcmp(raw_reason, "length") != 0 &&
                        rf_content.buf && rf_content.len > 0u &&
                        !lc_rf_validate_content(rf_content.buf, rf_content.len, rf_mode, rf_schema)) {
                        fin_reason = "content_filter";
                    }
                    tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
                    tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
                    tripi_jb_cstr(&tx, fin_reason);
                    tripi_jb_puts(&tx, "}]");
                    if (params->include_usage) {
                        tripi_jb_puts(&tx, ",\"usage\":null");
                    }
                    bool pfx_hit  = src->was_prefix_hit ? src->was_prefix_hit(src_handle) : false;
                    int  cached   = src->cached_tokens  ? src->cached_tokens(src_handle)  : 0;
                    bool mkkv_inj = src->was_mkkv_injected ? src->was_mkkv_injected(src_handle) : false;
                    bool hyb_rest = src->was_hybrid_restored ? src->was_hybrid_restored(src_handle) : false;
                    if (params->include_stats) {
                        tripi_jb_printf(&tx,
                            ",\"tripi_stats\":{\"pp_tps\":%.2f,\"decode_tps\":%.2f,\"ttft_ms\":%.2f"
                            ",\"toks_per_pass\":%.3f,\"prefix_hit\":%s",
                            st_out->pp_tps, st_out->decode_tps, st_out->ttft_ms,
                            st_out->toks_per_pass, pfx_hit ? "true" : "false");
                        if (params->has_media && params->media_digest) {
                            tripi_jb_printf(&tx, ",\"media_digest\":\"%s\",\"n_vis_tokens\":%d",
                                            params->media_digest, params->n_vis_tokens);
                        }
                        if (mkkv_inj) {
                            tripi_jb_printf(&tx,
                                ",\"mongrel_kv_injected\":true,\"mkkv_tokens\":%d"
                                ",\"mkkv_dequant_ms\":%.2f,\"mkkv_inject_ms\":%.2f",
                                src->mkkv_tokens ? src->mkkv_tokens(src_handle) : 0,
                                src->mkkv_dequant_ms ? src->mkkv_dequant_ms(src_handle) : 0.0,
                                src->mkkv_inject_ms ? src->mkkv_inject_ms(src_handle) : 0.0);
                        }
                        if (hyb_rest) {
                            tripi_jb_printf(&tx,
                                ",\"hybrid_state_restored\":true,\"hybrid_state_inject_ms\":%.2f",
                                src->hybrid_inject_ms ? src->hybrid_inject_ms(src_handle) : 0.0);
                        }
                        if (st_out->pld_l2_accepted > 0) {
                            tripi_jb_printf(&tx, ",\"pld_l2_accepted\":%d", st_out->pld_l2_accepted);
                        }
                        lc_jb_append_recall_stats(&tx, params);
                        tripi_jb_putc(&tx, '}');
                    }
                    if (mkkv_inj) {
                        tripi_jb_puts(&tx, ",\"mongrel_kv_injected\":true");
                    }
                    if (params->include_usage) {
                        tripi_jb_puts(&tx, "}\n\ndata: {\"id\":");
                        tripi_jb_cstr(&tx, req_id);
                        tripi_jb_printf(&tx, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
                                        params->created);
                        tripi_jb_cstr(&tx, model_name);
                        tripi_jb_puts(&tx, ",\"choices\":[],");
                        tripi_format_usage(&tx, st_out->prompt_tokens, st_out->generated_tokens, cached);
                        tripi_jb_puts(&tx, "}\n\ndata: [DONE]\n\n");
                    } else {
                        tripi_jb_puts(&tx, "}\n\ndata: [DONE]\n\n");
                    }
                } else {
                    tripi_jb_raw(&tx, env_hdr.buf, env_hdr.len);
                    tripi_jb_puts(&tx, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":");
                    tripi_jb_cstr(&tx, st_out->finish_reason[0] ? st_out->finish_reason : "stop");
                    tripi_jb_puts(&tx, "}]}\n\ndata: [DONE]\n\n");
                }
                sent_final = true;
                continue;
            }
        }

        struct pollfd pfds[3];
        int nfds = 0;
        int sock_i = nfds;
        bool has_pending = (tx_sent < tx.len);
        pfds[nfds].fd      = conn->fd;
        pfds[nfds].events  = (has_pending ? POLLOUT : 0) | POLLRDHUP | POLLERR | POLLHUP;
        pfds[nfds].revents = 0;
        nfds++;

        int wake_i = -1;
        if (!has_pending && wake_fd >= 0) {
            wake_i = nfds;
            pfds[nfds].fd      = wake_fd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }
        int stop_i = -1;
        if (conn->tp.stop_efd >= 0) {
            stop_i = nfds;
            pfds[nfds].fd      = conn->tp.stop_efd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }

        int pr = poll(pfds, (nfds_t)nfds, 100);
        if (pr < 0) {
            if (errno == EINTR) continue;
            conn->write_error  = true;
            conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            sock_err = true;
            break;
        }
        if (stop_i >= 0 && (pfds[stop_i].revents & POLLIN)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
            break;
        }
        if (pfds[sock_i].revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) {
            conn->write_error = true;
            if (conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
                conn->close_reason = TRIPI_HTTP_CLOSE_WRITE_ERROR;
            }
            sock_err = true;
            break;
        }
        if (wake_i >= 0 && (pfds[wake_i].revents & POLLIN)) {
            uint64_t tmp = 0u;
            ssize_t rr = read(wake_fd, &tmp, sizeof(tmp));
            (void)rr;
        }
        if (src->was_cancelled && src->is_done &&
            src->was_cancelled(src_handle) && src->is_done(src_handle)) {
            conn->close_reason = TRIPI_HTTP_CLOSE_CANCELLED;
            sock_err = true;
            break;
        }
    }

    if (params->is_chat) tripi_tool_stream_free(&tsparser);
    tripi_jb_free(&rf_content);
    tripi_jb_free(&tx);
    tripi_jb_free(&env_pfx);
    tripi_jb_free(&env_hdr);

    if (sock_err || tripi_http_is_shutting_down(&conn->tp)) {
        if (tripi_http_is_shutting_down(&conn->tp) && conn->close_reason == TRIPI_HTTP_CLOSE_NONE) {
            conn->close_reason = TRIPI_HTTP_CLOSE_SHUTDOWN;
        }
        if (src->cancel) {
            src->cancel(src_handle, tripi_http_is_shutting_down(&conn->tp)
                        ? "shutdown" : "client_disconnect");
        }
        if (src->wait_done) {
            (void)src->wait_done(src_handle, st_out);
        }
        return -1;
    }
    return 0;
}
