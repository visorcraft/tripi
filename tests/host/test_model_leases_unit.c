/*
 * test_model_leases_unit.c - Comprehensive ASan+UBSan+LSan & TSan unit + stress suite
 *                            for S4 TriPiModelManager generation-checked leases,
 *                            RAM+device admission, LRU/TTL eviction, reload/drain/FAULTED
 *                            semantics, off-listener destruction, and clean shutdown.
 */
#define _GNU_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "tripi_model_manager.h"

static atomic_int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        atomic_fetch_add(&g_failures, 1); \
    } \
} while (0)

static void sleep_ms(uint32_t ms) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

static uint64_t mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

/* ============================================================================
 * Mock Runtime & Pluggable Backend Test Harness
 * ============================================================================ */

#define MOCK_RT_MAGIC 0x5452495049525434ULL /* "TRIPIRT4" */
#define MOCK_DEV_MAGIC 0x4445564C45415345ULL

typedef struct {
    uint64_t magic;
    char     id[64];
    uint64_t seq;
    void    *dev_handle;
    atomic_int in_use_readers;
} MockRuntime;

typedef struct {
    uint64_t magic;
    char     id[64];
    bool     is_accel;
    atomic_bool destroyed_runtime_before_release;
} MockDevHandle;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;

    /* Per-model deterministic fault/delay injection (indexed by model name match) */
    const char *fail_load_id;
    int         fail_load_countdown; /* >0: fail next N loads of fail_load_id; <0: always fail */
    const char *gate_load_id;
    bool        gate_load_armed;
    bool        gate_load_entered;
    bool        gate_load_release;

    const char *gate_destroy_id;
    bool        gate_destroy_armed;
    bool        gate_destroy_entered;
    bool        gate_destroy_release;

    /* Simulated single-slot accelerator device */
    bool        enforce_single_accel;
    bool        accel_busy;
    char        accel_owner[64];
    bool        force_dev_quarantine;

    /* Optional RAM estimate breakdown hook */
    bool        use_detailed_ram;
    uint64_t    extra_loading_peak;
    uint64_t    extra_kv_bytes;
    uint64_t    extra_tok_bytes;
    uint64_t    extra_mkkv_bytes;
    uint64_t    extra_stream_bytes;
    uint64_t    extra_dev_pinned_bytes;
    uint64_t    extra_aux_bytes;
    uint64_t    extra_queue_bytes;
    uint64_t    reported_actual_bytes;

    /* Optional simulated micro-delay inside load/destroy (for stress contention) */
    uint32_t    load_delay_us;
    uint32_t    destroy_delay_us;

    /* Counters & ordering invariants */
    atomic_uint_fast64_t load_calls;
    atomic_uint_fast64_t load_successes;
    atomic_uint_fast64_t destroy_calls;
    atomic_uint_fast64_t dev_reserve_calls;
    atomic_uint_fast64_t dev_reserve_successes;
    atomic_uint_fast64_t dev_release_calls;
    atomic_int           live_runtimes;
    atomic_int           live_devices;
    atomic_int           order_violations; /* device_release before destroy */
    pthread_t            last_destroy_thread;
} MockBackend;

static void mock_backend_init(MockBackend *b) {
    memset(b, 0, sizeof(*b));
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
}

static void mock_backend_destroy(MockBackend *b) {
    pthread_cond_destroy(&b->cv);
    pthread_mutex_destroy(&b->mu);
}

static int mock_probe_ram(const TriPiCatalogModelSpec *spec, void *user,
                          TriPiModelMemEstimate *out_est, char *err_buf, size_t err_cap) {
    (void)err_buf;
    (void)err_cap;
    MockBackend *b = (MockBackend *)user;
    if (!b || !b->use_detailed_ram) {
        out_est->model_resident_bytes = spec->resident_bytes;
        return 0;
    }
    pthread_mutex_lock(&b->mu);
    out_est->model_resident_bytes = spec->resident_bytes;
    out_est->loading_peak_bytes   = b->extra_loading_peak;
    out_est->kv_slots_bytes       = b->extra_kv_bytes;
    out_est->tokenizer_bytes      = b->extra_tok_bytes;
    out_est->mkkv_bytes           = b->extra_mkkv_bytes;
    out_est->stream_hot_bytes     = b->extra_stream_bytes;
    out_est->device_pinned_bytes  = b->extra_dev_pinned_bytes;
    out_est->aux_engines_bytes    = b->extra_aux_bytes;
    out_est->queue_overhead_bytes = b->extra_queue_bytes;
    pthread_mutex_unlock(&b->mu);
    return 0;
}

static int mock_device_reserve(const TriPiCatalogModelSpec *spec, void *user,
                               void **out_dev_handle, char *err_buf, size_t err_cap) {
    MockBackend *b = (MockBackend *)user;
    atomic_fetch_add(&b->dev_reserve_calls, 1);

    bool is_accel = (spec->device_policy != TRIPI_DEV_POLICY_CPU);
    pthread_mutex_lock(&b->mu);
    if (b->force_dev_quarantine && is_accel) {
        pthread_mutex_unlock(&b->mu);
        snprintf(err_buf, err_cap, "accelerator quarantined");
        return TRIPI_MM_ERR_LOAD_FAILED; /* non-evictable error */
    }
    if (b->enforce_single_accel && is_accel) {
        if (b->accel_busy) {
            char cur[64];
            snprintf(cur, sizeof(cur), "%s", b->accel_owner);
            pthread_mutex_unlock(&b->mu);
            snprintf(err_buf, err_cap, "accelerator busy (held by %s)", cur);
            return TRIPI_MM_ERR_DEVICE_BUSY;
        }
        b->accel_busy = true;
        snprintf(b->accel_owner, sizeof(b->accel_owner), "%s", spec->id);
    }
    pthread_mutex_unlock(&b->mu);

    MockDevHandle *dh = (MockDevHandle *)calloc(1, sizeof(MockDevHandle));
    if (!dh) {
        if (b->enforce_single_accel && is_accel) {
            pthread_mutex_lock(&b->mu);
            b->accel_busy = false;
            b->accel_owner[0] = '\0';
            pthread_mutex_unlock(&b->mu);
        }
        return TRIPI_MM_ERR_OOM;
    }
    dh->magic    = MOCK_DEV_MAGIC;
    dh->is_accel = is_accel;
    snprintf(dh->id, sizeof(dh->id), "%s", spec->id);
    atomic_store(&dh->destroyed_runtime_before_release, false);

    atomic_fetch_add(&b->dev_reserve_successes, 1);
    atomic_fetch_add(&b->live_devices, 1);
    *out_dev_handle = dh;
    return 0;
}

static void mock_device_release(const TriPiCatalogModelSpec *spec, void *dev_handle, void *user) {
    (void)spec;
    MockBackend *b = (MockBackend *)user;
    MockDevHandle *dh = (MockDevHandle *)dev_handle;
    CHECK(dh != NULL && dh->magic == MOCK_DEV_MAGIC, "valid MockDevHandle in device_release");
    if (!dh) return;

    if (b->enforce_single_accel && dh->is_accel) {
        pthread_mutex_lock(&b->mu);
        CHECK(b->accel_busy, "accel_busy expected true on device_release");
        b->accel_busy = false;
        b->accel_owner[0] = '\0';
        pthread_mutex_unlock(&b->mu);
    }
    dh->magic = 0;
    free(dh);
    atomic_fetch_add(&b->dev_release_calls, 1);
    atomic_fetch_sub(&b->live_devices, 1);
}

static void *mock_load_with_device(const TriPiCatalogModelSpec *spec, void *dev_handle, void *user,
                                   uint64_t *out_actual_bytes, char *err_buf, size_t err_cap) {
    MockBackend *b = (MockBackend *)user;
    uint64_t seq = atomic_fetch_add(&b->load_calls, 1) + 1;

    uint32_t delay_us = 0;
    bool should_fail = false;
    uint64_t actual = 0;

    pthread_mutex_lock(&b->mu);
    delay_us = b->load_delay_us;
    actual   = b->reported_actual_bytes;

    if (b->gate_load_armed && b->gate_load_id && strcmp(b->gate_load_id, spec->id) == 0) {
        b->gate_load_entered = true;
        pthread_cond_broadcast(&b->cv);
        while (!b->gate_load_release) {
            pthread_cond_wait(&b->cv, &b->mu);
        }
    }

    if (b->fail_load_id && strcmp(b->fail_load_id, spec->id) == 0) {
        if (b->fail_load_countdown < 0) {
            should_fail = true;
        } else if (b->fail_load_countdown > 0) {
            b->fail_load_countdown--;
            should_fail = true;
        }
    }
    pthread_mutex_unlock(&b->mu);

    if (delay_us > 0) {
        struct timespec ts = { 0, (long)delay_us * 1000L };
        nanosleep(&ts, NULL);
    }

    if (should_fail) {
        snprintf(err_buf, err_cap, "injected load failure for %s", spec->id);
        return NULL;
    }

    MockRuntime *rt = (MockRuntime *)calloc(1, sizeof(MockRuntime));
    if (!rt) {
        snprintf(err_buf, err_cap, "OOM allocating MockRuntime");
        return NULL;
    }
    rt->magic      = MOCK_RT_MAGIC;
    rt->seq        = seq;
    rt->dev_handle = dev_handle;
    snprintf(rt->id, sizeof(rt->id), "%s", spec->id);
    atomic_store(&rt->in_use_readers, 0);

    if (out_actual_bytes) *out_actual_bytes = actual;
    atomic_fetch_add(&b->load_successes, 1);
    atomic_fetch_add(&b->live_runtimes, 1);
    return rt;
}

static void mock_destroy(const TriPiCatalogModelSpec *spec, void *runtime, void *user) {
    MockBackend *b = (MockBackend *)user;
    MockRuntime *rt = (MockRuntime *)runtime;
    CHECK(rt != NULL && rt->magic == MOCK_RT_MAGIC, "valid MockRuntime in destroy");
    if (!rt) return;

    CHECK(atomic_load(&rt->in_use_readers) == 0,
          "runtime %s destroyed while active lease reader still using it!", spec->id);

    /* Verify dev_handle is STILL valid (destroy MUST run BEFORE device_release!) */
    if (rt->dev_handle) {
        MockDevHandle *dh = (MockDevHandle *)rt->dev_handle;
        if (dh->magic != MOCK_DEV_MAGIC) {
            atomic_fetch_add(&b->order_violations, 1);
        } else {
            atomic_store(&dh->destroyed_runtime_before_release, true);
        }
    }

    uint32_t delay_us = 0;
    pthread_mutex_lock(&b->mu);
    b->last_destroy_thread = pthread_self();
    delay_us = b->destroy_delay_us;
    if (b->gate_destroy_armed && b->gate_destroy_id && strcmp(b->gate_destroy_id, spec->id) == 0) {
        b->gate_destroy_entered = true;
        pthread_cond_broadcast(&b->cv);
        while (!b->gate_destroy_release) {
            pthread_cond_wait(&b->cv, &b->mu);
        }
    }
    pthread_mutex_unlock(&b->mu);

    if (delay_us > 0) {
        struct timespec ts = { 0, (long)delay_us * 1000L };
        nanosleep(&ts, NULL);
    }

    rt->magic = 0;
    free(rt);
    atomic_fetch_add(&b->destroy_calls, 1);
    atomic_fetch_sub(&b->live_runtimes, 1);
}

static TriPiModelRuntimeOps make_ops(MockBackend *b, bool with_device, bool with_probe) {
    TriPiModelRuntimeOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.load_with_device = mock_load_with_device;
    ops.destroy          = mock_destroy;
    ops.probe_ram        = with_probe ? mock_probe_ram : NULL;
    ops.device_reserve   = with_device ? mock_device_reserve : NULL;
    ops.device_release   = with_device ? mock_device_release : NULL;
    ops.user             = b;
    return ops;
}

static TriPiModelCatalog parse_catalog_or_die(const char *json) {
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    int rc = tripi_model_catalog_parse_json(json, strlen(json), &cat, err, sizeof(err));
    CHECK(rc == 0, "parse test catalog failed: %s", err);
    return cat;
}

/* ============================================================================
 * Test 1: Synchronous Preload & Complete Unwind on Failure
 * ============================================================================ */

static void test_preload_and_unwind(void) {
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 3000,"
        "  \"models\": ["
        "    {\"id\":\"p0\",\"model_path\":\"/m/p0.gguf\",\"resident_bytes\":1000,\"preload\":true,\"pinned\":true,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"lazy1\",\"model_path\":\"/m/l1.gguf\",\"resident_bytes\":500,\"preload\":false,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"p1\",\"model_path\":\"/m/p1.gguf\",\"resident_bytes\":1000,\"preload\":true,\"pinned\":false,\"ttl_seconds\":60,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"p2\",\"model_path\":\"/m/p2.gguf\",\"resident_bytes\":1000,\"preload\":true,\"pinned\":false,\"ttl_seconds\":60,\"device_policy\":\"cpu\"}"
        "  ]"
        "}";

    TriPiModelCatalog cat = parse_catalog_or_die(json);
    MockBackend b;
    mock_backend_init(&b);
    b.fail_load_id        = "p2";
    b.fail_load_countdown = 1;

    TriPiModelRuntimeOps ops = make_ops(&b, true, false);
    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    char err[256] = {0};

    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    CHECK(mgr != NULL, "create manager: %s", err);
    /* Free caller catalog immediately to verify manager owns its own deep copy */
    tripi_model_catalog_free(&cat);

    /* 1a. Failure on p2 MUST unwind p0 and p1 completely back to EMPTY! */
    TriPiModelMgrStatus st = tripi_model_manager_preload_all(mgr, err, sizeof(err));
    CHECK(st == TRIPI_MM_ERR_LOAD_FAILED, "preload_all fails on p2 (got %s)", tripi_model_mgr_status_name(st));
    CHECK(atomic_load(&b.live_runtimes) == 0, "all preloaded runtimes unwound on failure");
    CHECK(atomic_load(&b.live_devices) == 0, "all preloaded devices released on failure");
    CHECK(atomic_load(&b.destroy_calls) == 2, "p0 and p1 both destroyed during unwind");
    CHECK(atomic_load(&b.order_violations) == 0, "destroy before device_release ordering");

    TriPiModelSnapshot sn;
    for (size_t i = 0; i < 4; i++) {
        CHECK(tripi_model_manager_snapshot_by_index(mgr, i, &sn) == TRIPI_MM_OK, "snap %zu", i);
        CHECK(sn.state == TRIPI_MODEL_STATE_EMPTY, "entry %zu unwound to EMPTY (got %s)",
              i, tripi_model_state_name(sn.state));
        CHECK(sn.reserved_bytes == 0, "entry %zu reserved_bytes == 0", i);
    }

    TriPiModelManagerStats stats;
    CHECK(tripi_model_manager_stats(mgr, &stats) == TRIPI_MM_OK, "stats");
    CHECK(stats.total_reserved_bytes == 0, "total_reserved_bytes == 0 after unwind");

    /* 1b. Now p2 succeeds -> p0, p1, p2 all READY, lazy1 remains EMPTY */
    st = tripi_model_manager_preload_all(mgr, err, sizeof(err));
    CHECK(st == TRIPI_MM_OK, "preload_all succeeds on retry: %s", err);
    CHECK(atomic_load(&b.live_runtimes) == 3, "3 preloaded runtimes live");
    CHECK(tripi_model_manager_snapshot(mgr, "p0", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY, "p0 READY");
    CHECK(tripi_model_manager_snapshot(mgr, "lazy1", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_EMPTY, "lazy1 EMPTY");
    CHECK(tripi_model_manager_snapshot(mgr, "p1", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY, "p1 READY");
    CHECK(tripi_model_manager_snapshot(mgr, "p2", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY, "p2 READY");

    tripi_model_manager_destroy(mgr);
    CHECK(atomic_load(&b.live_runtimes) == 0 && atomic_load(&b.live_devices) == 0, "clean destroy");
    mock_backend_destroy(&b);

    /* 1c. Preload exceeding RAM budget MUST NOT evict earlier preload; must fail & unwind! */
    const char *over_json =
        "{"
        "  \"ram_budget_bytes\": 1500,"
        "  \"models\": ["
        "    {\"id\":\"a\",\"model_path\":\"/m/a.gguf\",\"resident_bytes\":1000,\"preload\":true,\"pinned\":false,\"ttl_seconds\":60},"
        "    {\"id\":\"b\",\"model_path\":\"/m/b.gguf\",\"resident_bytes\":1000,\"preload\":true,\"pinned\":false,\"ttl_seconds\":60}"
        "  ]"
        "}";
    cat = parse_catalog_or_die(over_json);
    mock_backend_init(&b);
    ops = make_ops(&b, false, false);
    mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    CHECK(mgr != NULL, "create over-budget preload mgr");
    st = tripi_model_manager_preload_all(mgr, err, sizeof(err));
    CHECK(st == TRIPI_MM_ERR_CAPACITY, "over-budget preload fails with CAPACITY (got %s)",
          tripi_model_mgr_status_name(st));
    CHECK(atomic_load(&b.live_runtimes) == 0, "earlier preload 'a' unwound on 'b' capacity failure");
    tripi_model_manager_destroy(mgr);
    mock_backend_destroy(&b);

    printf("ok (1) synchronous preload_all, complete unwind on load & capacity failure\n");
}

/* ============================================================================
 * Test 2: Thundering Herd Coalesced Lazy Load (Success & Failure -> EMPTY -> Retry)
 * ============================================================================ */

typedef struct {
    TriPiModelManager  *mgr;
    const char         *model_id;
    pthread_barrier_t  *start_bar;
    pthread_barrier_t  *hold_bar;
    pthread_barrier_t  *release_bar;
    TriPiModelMgrStatus status;
    uint64_t            generation;
    void               *runtime;
    bool                hold_before_release;
} HerdWorkerArg;

static void *herd_worker_fn(void *arg) {
    HerdWorkerArg *a = (HerdWorkerArg *)arg;
    pthread_barrier_wait(a->start_bar);

    TriPiModelLease lease;
    char err[128] = {0};
    a->status = tripi_model_manager_acquire(a->mgr, a->model_id, &lease, err, sizeof(err));
    if (a->status == TRIPI_MM_OK) {
        a->generation = lease.generation;
        a->runtime    = lease.runtime;
        MockRuntime *rt = (MockRuntime *)lease.runtime;
        atomic_fetch_add(&rt->in_use_readers, 1);
        if (a->hold_before_release && a->hold_bar && a->release_bar) {
            pthread_barrier_wait(a->hold_bar);
            pthread_barrier_wait(a->release_bar);
        }
        atomic_fetch_sub(&rt->in_use_readers, 1);
        CHECK(tripi_model_lease_release(&lease) == TRIPI_MM_OK, "herd lease release");
    } else if (a->hold_before_release && a->hold_bar && a->release_bar) {
        pthread_barrier_wait(a->hold_bar);
        pthread_barrier_wait(a->release_bar);
    }
    return NULL;
}

static void test_coalesced_thundering_herd(void) {
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 8192,"
        "  \"models\": ["
        "    {\"id\":\"herd\",\"aliases\":[\"herd-alias\"],\"model_path\":\"/m/herd.gguf\",\"resident_bytes\":1024,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"flaky\",\"model_path\":\"/m/flaky.gguf\",\"resident_bytes\":1024,\"device_policy\":\"cpu\"}"
        "  ]"
        "}";
    TriPiModelCatalog cat = parse_catalog_or_die(json);
    MockBackend b;
    mock_backend_init(&b);
    b.gate_load_id    = "herd";
    b.gate_load_armed = true;

    TriPiModelRuntimeOps ops = make_ops(&b, true, false);
    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    char err[256] = {0};
    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    CHECK(mgr != NULL, "create herd mgr");

    /* 2a. 8 threads hit EMPTY model concurrently -> exactly ONE load, ALL 8 get gen 1 */
    pthread_t th[8];
    HerdWorkerArg args[8];
    pthread_barrier_t start_bar, hold_bar, release_bar;
    pthread_barrier_init(&start_bar, NULL, 8);
    pthread_barrier_init(&hold_bar, NULL, 9);
    pthread_barrier_init(&release_bar, NULL, 9);

    for (int i = 0; i < 8; i++) {
        memset(&args[i], 0, sizeof(args[i]));
        args[i].mgr                 = mgr;
        args[i].model_id            = (i % 2 == 0) ? "herd" : "herd-alias";
        args[i].start_bar           = &start_bar;
        args[i].hold_bar            = &hold_bar;
        args[i].release_bar         = &release_bar;
        args[i].hold_before_release = true;
        CHECK(pthread_create(&th[i], NULL, herd_worker_fn, &args[i]) == 0, "spawn herd %d", i);
    }

    /* Wait until the single loader enters load_fn, let waiters pile up, then release gate */
    pthread_mutex_lock(&b.mu);
    while (!b.gate_load_entered) {
        pthread_cond_wait(&b.cv, &b.mu);
    }
    pthread_mutex_unlock(&b.mu);
    sleep_ms(15);

    /* While LOADING, snapshot shows LOADING with 0 leases */
    TriPiModelSnapshot sn;
    CHECK(tripi_model_manager_snapshot(mgr, "herd", &sn) == TRIPI_MM_OK, "snap while loading");
    CHECK(sn.state == TRIPI_MODEL_STATE_LOADING && sn.active_leases == 0, "state LOADING while gated");

    pthread_mutex_lock(&b.mu);
    b.gate_load_release = true;
    pthread_cond_broadcast(&b.cv);
    pthread_mutex_unlock(&b.mu);

    /* All 8 workers now hold leases simultaneously: verify active_leases == 8! */
    pthread_barrier_wait(&hold_bar);
    CHECK(tripi_model_manager_snapshot(mgr, "herd", &sn) == TRIPI_MM_OK, "snap while all 8 held");
    CHECK(sn.state == TRIPI_MODEL_STATE_READY && sn.active_leases == 8 && sn.generation == 1,
          "all 8 coalesced threads hold active leases on gen 1 (active=%u)", sn.active_leases);
    pthread_barrier_wait(&release_bar);

    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);
    pthread_barrier_destroy(&start_bar);
    pthread_barrier_destroy(&hold_bar);
    pthread_barrier_destroy(&release_bar);

    CHECK(atomic_load(&b.load_calls) == 1, "EXACTLY 1 load under 8-thread thundering herd (got %" PRIu64 ")",
          (uint64_t)atomic_load(&b.load_calls));
    for (int i = 0; i < 8; i++) {
        CHECK(args[i].status == TRIPI_MM_OK, "herd worker %d OK", i);
        CHECK(args[i].generation == 1, "herd worker %d got gen 1 (got %" PRIu64 ")", i, args[i].generation);
        CHECK(args[i].runtime == args[0].runtime && args[0].runtime != NULL, "all 8 share exact runtime");
    }
    CHECK(tripi_model_manager_snapshot(mgr, "herd", &sn) == TRIPI_MM_OK, "snap post-herd");
    CHECK(sn.state == TRIPI_MODEL_STATE_READY && sn.active_leases == 0 && sn.load_count == 1,
          "post-herd READY active=0 load_count=1");

    /* 2b. Coalesced lazy load FAILURE from EMPTY -> ALL 8 fail, load_calls+=1, returns EMPTY, retry succeeds! */
    pthread_mutex_lock(&b.mu);
    b.gate_load_id        = "flaky";
    b.gate_load_armed     = true;
    b.gate_load_entered   = false;
    b.gate_load_release   = false;
    b.fail_load_id        = "flaky";
    b.fail_load_countdown = 1;
    pthread_mutex_unlock(&b.mu);

    uint64_t loads_before = atomic_load(&b.load_calls);
    pthread_barrier_init(&start_bar, NULL, 8);
    for (int i = 0; i < 8; i++) {
        memset(&args[i], 0, sizeof(args[i]));
        args[i].mgr       = mgr;
        args[i].model_id  = "flaky";
        args[i].start_bar = &start_bar;
        CHECK(pthread_create(&th[i], NULL, herd_worker_fn, &args[i]) == 0, "spawn fail herd %d", i);
    }

    pthread_mutex_lock(&b.mu);
    while (!b.gate_load_entered) pthread_cond_wait(&b.cv, &b.mu);
    pthread_mutex_unlock(&b.mu);
    sleep_ms(15);
    pthread_mutex_lock(&b.mu);
    b.gate_load_release = true;
    pthread_cond_broadcast(&b.cv);
    pthread_mutex_unlock(&b.mu);

    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);
    pthread_barrier_destroy(&start_bar);

    CHECK(atomic_load(&b.load_calls) == loads_before + 1,
          "EXACTLY 1 failed load across 8 coalesced callers");
    for (int i = 0; i < 8; i++) {
        CHECK(args[i].status == TRIPI_MM_ERR_LOAD_FAILED, "fail herd %d got LOAD_FAILED", i);
    }
    CHECK(tripi_model_manager_snapshot(mgr, "flaky", &sn) == TRIPI_MM_OK, "snap flaky");
    CHECK(sn.state == TRIPI_MODEL_STATE_EMPTY, "initial lazy load failure returns to EMPTY (got %s)",
          tripi_model_state_name(sn.state));
    CHECK(sn.reserved_bytes == 0 && !sn.has_device_reservation, "failed load released RAM & device");

    /* Clean retry from EMPTY now succeeds! */
    pthread_mutex_lock(&b.mu);
    b.gate_load_armed = false;
    pthread_mutex_unlock(&b.mu);
    TriPiModelLease fl_lease;
    CHECK(tripi_model_manager_acquire(mgr, "flaky", &fl_lease, err, sizeof(err)) == TRIPI_MM_OK,
          "retry flaky after EMPTY succeeds: %s", err);
    CHECK(fl_lease.generation == 1, "flaky gen 1 on clean retry");
    CHECK(tripi_model_lease_release(&fl_lease) == TRIPI_MM_OK, "release flaky");

    tripi_model_manager_destroy(mgr);
    CHECK(atomic_load(&b.live_runtimes) == 0 && atomic_load(&b.live_devices) == 0, "clean destroy");
    mock_backend_destroy(&b);

    printf("ok (2) coalesced thundering herd (1 load/gen), coalesced failure -> EMPTY & clean retry\n");
}

/* ============================================================================
 * Test 3: RAM Breakdown, Peak/Observed High-Water, Pinned Protection, LRU & Device Eviction
 * ============================================================================ */

static void test_ram_device_admission_and_lru(void) {
    /* Budget = 3000, server_headroom = 500 -> 2500 available for models.
     * Detailed probe adds steady extra = 100+50+50+50+50+50+50 = 400 per model (so base 600 -> steady 1000),
     * plus loading_peak = 300 (peak = 1300).
     * That means at most 2 models fit in steady state (2000 <= 2500), and loading a 2nd model needs
     * 1000 + 1300 = 2300 <= 2500, while loading a 3rd model needs 2000 + 1300 = 3300 > 2500 -> forces LRU! */
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 3000,"
        "  \"models\": ["
        "    {\"id\":\"pin_m\",\"model_path\":\"/m/pin.gguf\",\"resident_bytes\":600,\"pinned\":true,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"lru_a\",\"model_path\":\"/m/a.gguf\",\"resident_bytes\":600,\"ttl_seconds\":300,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"lru_b\",\"model_path\":\"/m/b.gguf\",\"resident_bytes\":600,\"ttl_seconds\":300,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"lru_c\",\"model_path\":\"/m/c.gguf\",\"resident_bytes\":600,\"ttl_seconds\":300,\"device_policy\":\"cpu\"}"
        "  ]"
        "}";
    TriPiModelCatalog cat = parse_catalog_or_die(json);
    MockBackend b;
    mock_backend_init(&b);
    b.use_detailed_ram       = true;
    b.extra_loading_peak     = 300;
    b.extra_kv_bytes         = 100;
    b.extra_tok_bytes        = 50;
    b.extra_mkkv_bytes       = 50;
    b.extra_stream_bytes     = 50;
    b.extra_dev_pinned_bytes = 50;
    b.extra_aux_bytes        = 50;
    b.extra_queue_bytes      = 50;
    b.reported_actual_bytes  = 1150; /* intentionally > 1000 steady to test overrun tracking! */

    TriPiModelRuntimeOps ops = make_ops(&b, false, true);
    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    cfg.server_headroom_bytes = 500;
    char err[256] = {0};

    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    CHECK(mgr != NULL, "create ram test mgr: %s", err);

    TriPiModelLease l_pin, l_a, l_b, l_c;
    CHECK(tripi_model_manager_acquire(mgr, "pin_m", &l_pin, err, sizeof(err)) == TRIPI_MM_OK, "load pin_m");
    CHECK(tripi_model_lease_release(&l_pin) == TRIPI_MM_OK, "release pin_m");

    /* Check steady reservation vs loading peak high-water & observed overrun */
    TriPiModelSnapshot sn;
    TriPiModelManagerStats st;
    CHECK(tripi_model_manager_snapshot(mgr, "pin_m", &sn) == TRIPI_MM_OK, "snap pin_m");
    CHECK(sn.reserved_bytes == 1000 && sn.steady_reserved_bytes == 1000, "steady 1000 reserved");
    CHECK(sn.reserved_high_water_bytes == 1300, "peak 1300 recorded as high-water");
    CHECK(sn.observed_bytes == 1150 && sn.observed_high_water_bytes == 1150, "observed 1150 recorded");
    CHECK(tripi_model_manager_stats(mgr, &st) == TRIPI_MM_OK, "stats 1");
    CHECK(st.total_reserved_bytes == 1500, "headroom 500 + steady 1000 = 1500");
    CHECK(st.reserved_high_water_bytes == 1800, "headroom 500 + peak 1300 = 1800");
    CHECK(st.total_observed_bytes == 1650 && st.ram_overrun_count == 1, "overrun tracked");

    /* Update live observed bytes (KV growth) */
    CHECK(tripi_model_manager_update_observed_bytes(mgr, 0, sn.generation, 1250) == TRIPI_MM_OK, "update obs");
    CHECK(tripi_model_manager_snapshot(mgr, "pin_m", &sn) == TRIPI_MM_OK, "snap pin_m obs");
    CHECK(sn.observed_bytes == 1250 && sn.observed_high_water_bytes == 1250, "updated observed HW");

    /* Load lru_a (500 headroom + 1000 pin + 1300 peak = 2800 <= 3000 -> succeeds!) */
    CHECK(tripi_model_manager_acquire(mgr, "lru_a", &l_a, err, sizeof(err)) == TRIPI_MM_OK, "load lru_a");
    /* While lru_a is ACTIVELY LEASED and pin_m is PINNED, lru_b CANNOT evict either -> CAPACITY refusal! */
    CHECK(tripi_model_manager_acquire(mgr, "lru_b", &l_b, err, sizeof(err)) == TRIPI_MM_ERR_CAPACITY,
          "lru_b refused when only models are pinned + active");
    CHECK(tripi_model_manager_snapshot(mgr, "pin_m", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY,
          "pin_m untouched");
    CHECK(tripi_model_manager_snapshot(mgr, "lru_a", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY,
          "lru_a untouched");

    /* Release lru_a -> now idle & unpinned -> loading lru_b evicts lru_a (NEVER pin_m!) */
    CHECK(tripi_model_lease_release(&l_a) == TRIPI_MM_OK, "release lru_a");
    CHECK(tripi_model_manager_acquire(mgr, "lru_b", &l_b, err, sizeof(err)) == TRIPI_MM_OK,
          "lru_b evicts idle lru_a: %s", err);
    CHECK(tripi_model_lease_release(&l_b) == TRIPI_MM_OK, "release lru_b");
    CHECK(tripi_model_manager_snapshot(mgr, "pin_m", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY,
          "pin_m STILL READY (protected from LRU)");
    CHECK(tripi_model_manager_snapshot(mgr, "lru_a", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_EMPTY && sn.lru_evict_count == 1, "lru_a evicted by LRU");

    /* Unpin pin_m -> touch lru_b so pin_m is OLDER than lru_b -> loading lru_c evicts pin_m (strict LRU!) */
    CHECK(tripi_model_manager_set_residency(mgr, "pin_m", 300, err, sizeof(err)) == TRIPI_MM_OK, "unpin pin_m");
    CHECK(tripi_model_manager_acquire(mgr, "lru_b", &l_b, err, sizeof(err)) == TRIPI_MM_OK, "touch lru_b");
    CHECK(tripi_model_lease_release(&l_b) == TRIPI_MM_OK, "release lru_b");
    CHECK(tripi_model_manager_acquire(mgr, "lru_c", &l_c, err, sizeof(err)) == TRIPI_MM_OK, "load lru_c");
    CHECK(tripi_model_lease_release(&l_c) == TRIPI_MM_OK, "release lru_c");
    CHECK(tripi_model_manager_snapshot(mgr, "pin_m", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_EMPTY,
          "older unpinned pin_m evicted before fresher lru_b");
    CHECK(tripi_model_manager_snapshot(mgr, "lru_b", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY,
          "fresher lru_b preserved by LRU");

    tripi_model_manager_destroy(mgr);
    CHECK(atomic_load(&b.live_runtimes) == 0, "clean destroy ram mgr");
    mock_backend_destroy(&b);

    /* 3b. Device capacity eviction (plenty of RAM, single accelerator slot) */
    const char *dev_json =
        "{"
        "  \"ram_budget_bytes\": 100000,"
        "  \"models\": ["
        "    {\"id\":\"cpu0\",\"model_path\":\"/m/cpu0.gguf\",\"resident_bytes\":1000,\"device_policy\":\"cpu\",\"ttl_seconds\":300},"
        "    {\"id\":\"npu0\",\"model_path\":\"/m/npu0.gguf\",\"resident_bytes\":1000,\"device_policy\":\"npu\",\"ttl_seconds\":300},"
        "    {\"id\":\"npu1\",\"model_path\":\"/m/npu1.gguf\",\"resident_bytes\":1000,\"device_policy\":\"accel\",\"ttl_seconds\":300}"
        "  ]"
        "}";
    cat = parse_catalog_or_die(dev_json);
    mock_backend_init(&b);
    b.enforce_single_accel = true;
    ops = make_ops(&b, true, false);
    tripi_model_manager_config_default(&cfg);
    mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    CHECK(mgr != NULL, "create dev mgr");

    TriPiModelLease lc, ln0, ln1;
    CHECK(tripi_model_manager_acquire(mgr, "cpu0", &lc, err, sizeof(err)) == TRIPI_MM_OK, "load cpu0");
    CHECK(tripi_model_lease_release(&lc) == TRIPI_MM_OK, "release cpu0");
    CHECK(tripi_model_manager_acquire(mgr, "npu0", &ln0, err, sizeof(err)) == TRIPI_MM_OK, "load npu0");

    /* While npu0 is ACTIVE, npu1 fails with DEVICE_BUSY (cannot evict active npu0!) */
    CHECK(tripi_model_manager_acquire(mgr, "npu1", &ln1, err, sizeof(err)) == TRIPI_MM_ERR_DEVICE_BUSY,
          "npu1 refused while npu0 active");

    /* Release npu0 -> npu1 evicts npu0 (NOT cpu0!) to free the accelerator slot! */
    CHECK(tripi_model_lease_release(&ln0) == TRIPI_MM_OK, "release npu0");
    CHECK(tripi_model_manager_acquire(mgr, "npu1", &ln1, err, sizeof(err)) == TRIPI_MM_OK,
          "npu1 evicts idle npu0 for device slot: %s", err);
    CHECK(tripi_model_lease_release(&ln1) == TRIPI_MM_OK, "release npu1");

    CHECK(tripi_model_manager_snapshot(mgr, "cpu0", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY,
          "cpu0 preserved (non-CPU victim preferred for accel slot)");
    CHECK(tripi_model_manager_snapshot(mgr, "npu0", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_EMPTY,
          "npu0 evicted for device slot");
    CHECK(tripi_model_manager_snapshot(mgr, "npu1", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY &&
          sn.has_device_reservation, "npu1 READY with device reservation");
    CHECK(atomic_load(&b.order_violations) == 0, "destroy strictly before device_release");

    /* Quarantined accelerator (non-evictable error) MUST NOT evict innocent resident npu1 or cpu0 */
    pthread_mutex_lock(&b.mu);
    b.force_dev_quarantine = true;
    pthread_mutex_unlock(&b.mu);
    CHECK(tripi_model_manager_acquire(mgr, "npu0", &ln0, err, sizeof(err)) == TRIPI_MM_ERR_DEVICE_BUSY,
          "quarantined device fails cleanly");
    CHECK(tripi_model_manager_snapshot(mgr, "npu1", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY,
          "quarantine failure did NOT evict npu1");
    CHECK(tripi_model_manager_snapshot(mgr, "cpu0", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY,
          "quarantine failure did NOT evict cpu0");

    tripi_model_manager_destroy(mgr);
    CHECK(atomic_load(&b.live_runtimes) == 0 && atomic_load(&b.live_devices) == 0, "clean destroy dev mgr");
    mock_backend_destroy(&b);

    printf("ok (3) RAM breakdown/peak/observed HW, pinned protection, LRU & device capacity eviction\n");
}

/* ============================================================================
 * Test 4: Stale & Duplicate (Including By-Value Copied) Lease Release Rejection
 * ============================================================================ */

static void test_stale_and_duplicate_lease_releases(void) {
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 8192,"
        "  \"models\": ["
        "    {\"id\":\"m\",\"model_path\":\"/m/m.gguf\",\"resident_bytes\":1024,\"device_policy\":\"cpu\"}"
        "  ]"
        "}";
    TriPiModelCatalog cat = parse_catalog_or_die(json);
    MockBackend b;
    mock_backend_init(&b);
    TriPiModelRuntimeOps ops = make_ops(&b, false, false);
    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    char err[256] = {0};
    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);

    TriPiModelLease l1, l2;
    CHECK(tripi_model_manager_acquire(mgr, "m", &l1, err, sizeof(err)) == TRIPI_MM_OK, "acquire l1");
    CHECK(tripi_model_manager_acquire(mgr, "m", &l2, err, sizeof(err)) == TRIPI_MM_OK, "acquire l2");

    /* Copy l1 BY VALUE before releasing! */
    TriPiModelLease l1_copy_same_gen = l1;
    TriPiModelLease l1_copy_stale_gen = l1;

    /* Normal release of l1 -> active_leases drops 2 -> 1 */
    CHECK(tripi_model_lease_release(&l1) == TRIPI_MM_OK, "release l1");
    /* Duplicate release of l1 itself -> rejected */
    CHECK(tripi_model_lease_release(&l1) == TRIPI_MM_ERR_STALE_LEASE, "double release l1 rejected");
    /* Duplicate release of BY-VALUE COPY on SAME generation -> rejected, l2 untouched! */
    CHECK(tripi_model_lease_release(&l1_copy_same_gen) == TRIPI_MM_ERR_STALE_LEASE,
          "by-value copied duplicate release rejected");

    TriPiModelSnapshot sn;
    CHECK(tripi_model_manager_snapshot(mgr, "m", &sn) == TRIPI_MM_OK, "snap after dup");
    CHECK(sn.active_leases == 1 && sn.generation == 1,
          "active_leases still 1 (l2 uncorrupted by duplicate copy release!)");

    /* Release l2 -> active_leases == 0 */
    CHECK(tripi_model_lease_release(&l2) == TRIPI_MM_OK, "release l2");

    /* Reload to generation 2 and acquire gen-2 lease */
    uint64_t new_gen = 0;
    CHECK(tripi_model_manager_reload(mgr, "m", 1000, &new_gen, err, sizeof(err)) == TRIPI_MM_OK, "reload gen 2");
    CHECK(new_gen == 2, "new_gen == 2");

    TriPiModelLease l_gen2;
    CHECK(tripi_model_manager_acquire(mgr, "m", &l_gen2, err, sizeof(err)) == TRIPI_MM_OK, "acquire gen 2");
    CHECK(l_gen2.generation == 2, "l_gen2 gen 2");

    /* Attempt stale release of gen-1 copy while gen 2 is active -> rejected, gen-2 active_leases stays 1! */
    CHECK(tripi_model_lease_release(&l1_copy_stale_gen) == TRIPI_MM_ERR_STALE_LEASE,
          "stale gen-1 copy rejected against gen 2");
    CHECK(tripi_model_manager_snapshot(mgr, "m", &sn) == TRIPI_MM_OK, "snap gen 2");
    CHECK(sn.active_leases == 1 && sn.generation == 2, "gen 2 active_leases untouched");

    /* NULL / zeroed lease release rejected safely */
    TriPiModelLease zero_l;
    memset(&zero_l, 0, sizeof(zero_l));
    CHECK(tripi_model_lease_release(NULL) == TRIPI_MM_ERR_STALE_LEASE, "NULL release");
    CHECK(tripi_model_lease_release(&zero_l) == TRIPI_MM_ERR_STALE_LEASE, "zero release");

    CHECK(tripi_model_lease_release(&l_gen2) == TRIPI_MM_OK, "release gen 2");

    /* Exercise > 32 concurrent leases on one model (heap growth of active lease_id set) */
    TriPiModelLease many[40];
    for (int i = 0; i < 40; i++) {
        CHECK(tripi_model_manager_acquire(mgr, "m", &many[i], err, sizeof(err)) == TRIPI_MM_OK,
              "acquire many[%d]", i);
    }
    CHECK(tripi_model_manager_snapshot(mgr, "m", &sn) == TRIPI_MM_OK && sn.active_leases == 40,
          "40 concurrent leases tracked accurately");
    TriPiModelLease dup35 = many[35];
    CHECK(tripi_model_lease_release(&many[35]) == TRIPI_MM_OK, "release many[35]");
    CHECK(tripi_model_lease_release(&dup35) == TRIPI_MM_ERR_STALE_LEASE, "dup35 rejected in heap mode");
    CHECK(tripi_model_manager_snapshot(mgr, "m", &sn) == TRIPI_MM_OK && sn.active_leases == 39,
          "39 active leases remaining after dup35 rejection");
    for (int i = 0; i < 40; i++) {
        if (i == 35) continue;
        CHECK(tripi_model_lease_release(&many[i]) == TRIPI_MM_OK, "release many[%d]", i);
    }
    CHECK(tripi_model_manager_snapshot(mgr, "m", &sn) == TRIPI_MM_OK && sn.active_leases == 0,
          "0 active leases after releasing all 40");

    TriPiModelManagerStats stats;
    CHECK(tripi_model_manager_stats(mgr, &stats) == TRIPI_MM_OK, "stats");
    CHECK(stats.total_duplicate_lease_rejections >= 1 && stats.total_stale_lease_rejections >= 1,
          "telemetry counted duplicate & stale rejections");

    tripi_model_manager_destroy(mgr);
    CHECK(atomic_load(&b.live_runtimes) == 0, "clean destroy");
    mock_backend_destroy(&b);

    printf("ok (4) stale-generation & by-value duplicate lease releases rejected without corrupting active counts\n");
}

/* ============================================================================
 * Test 5: Drain Timeout Restoration, Reload Serialization, Post-Teardown FAULTED & Retry
 * ============================================================================ */

typedef struct {
    TriPiModelManager  *mgr;
    const char         *id;
    int32_t             timeout_ms;
    bool                is_reload;
    TriPiModelMgrStatus status;
    uint64_t            new_gen;
} AdminOpArg;

static void *admin_op_thread(void *arg) {
    AdminOpArg *a = (AdminOpArg *)arg;
    char err[256] = {0};
    if (a->is_reload) {
        a->status = tripi_model_manager_reload(a->mgr, a->id, a->timeout_ms, &a->new_gen, err, sizeof(err));
    } else {
        a->status = tripi_model_manager_unload(a->mgr, a->id, a->timeout_ms, err, sizeof(err));
    }
    return NULL;
}

static void test_drain_reload_and_faulted_recovery(void) {
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 8192,"
        "  \"models\": ["
        "    {\"id\":\"svc\",\"model_path\":\"/m/svc.gguf\",\"resident_bytes\":1024,\"device_policy\":\"npu\"}"
        "  ]"
        "}";
    TriPiModelCatalog cat = parse_catalog_or_die(json);
    MockBackend b;
    mock_backend_init(&b);
    b.enforce_single_accel = true;
    TriPiModelRuntimeOps ops = make_ops(&b, true, false);
    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    char err[256] = {0};
    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);

    /* Unload on EMPTY -> ALREADY_EMPTY */
    CHECK(tripi_model_manager_unload(mgr, "svc", 50, err, sizeof(err)) == TRIPI_MM_ERR_ALREADY_EMPTY,
          "unload on EMPTY returns ALREADY_EMPTY");

    /* Acquire gen 1 */
    TriPiModelLease l1;
    CHECK(tripi_model_manager_acquire(mgr, "svc", &l1, err, sizeof(err)) == TRIPI_MM_OK, "acquire gen 1");
    void *rt1 = l1.runtime;

    /* 5a. Unload drain timeout BEFORE destructive work restores old READY generation cleanly! */
    AdminOpArg unl = { .mgr = mgr, .id = "svc", .timeout_ms = 60, .is_reload = false };
    pthread_t t_unl;
    CHECK(pthread_create(&t_unl, NULL, admin_op_thread, &unl) == 0, "spawn unload");

    /* Wait until state becomes DRAINING, then verify new acquire is rejected with DRAINING */
    TriPiModelSnapshot sn;
    uint64_t t0 = mono_ms();
    do {
        tripi_model_manager_snapshot(mgr, "svc", &sn);
        if (sn.state == TRIPI_MODEL_STATE_DRAINING) break;
        sleep_ms(2);
    } while (mono_ms() - t0 < 500);
    CHECK(sn.state == TRIPI_MODEL_STATE_DRAINING, "state became DRAINING");

    TriPiModelLease rej;
    CHECK(tripi_model_manager_acquire(mgr, "svc", &rej, err, sizeof(err)) == TRIPI_MM_ERR_DRAINING,
          "acquire rejected during DRAINING");

    pthread_join(t_unl, NULL);
    CHECK(unl.status == TRIPI_MM_ERR_TIMEOUT, "unload timed out (got %s)", tripi_model_mgr_status_name(unl.status));
    CHECK(tripi_model_manager_snapshot(mgr, "svc", &sn) == TRIPI_MM_OK, "snap post-timeout");
    CHECK(sn.state == TRIPI_MODEL_STATE_READY && sn.generation == 1 && sn.active_leases == 1,
          "old READY gen 1 restored untouched after unload drain timeout");
    CHECK(atomic_load(&b.destroy_calls) == 0, "zero destructive work on drain timeout");

    /* 5b. Reload drain timeout + concurrent acquire rejection + concurrent reload serialization */
    AdminOpArg rel1 = { .mgr = mgr, .id = "svc", .timeout_ms = 60, .is_reload = true };
    pthread_t t_rel1;
    CHECK(pthread_create(&t_rel1, NULL, admin_op_thread, &rel1) == 0, "spawn reload 1");

    t0 = mono_ms();
    do {
        tripi_model_manager_snapshot(mgr, "svc", &sn);
        if (sn.state == TRIPI_MODEL_STATE_RELOADING) break;
        sleep_ms(2);
    } while (mono_ms() - t0 < 500);
    CHECK(sn.state == TRIPI_MODEL_STATE_RELOADING, "state became RELOADING");

    CHECK(tripi_model_manager_acquire(mgr, "svc", &rej, err, sizeof(err)) == TRIPI_MM_ERR_DRAINING,
          "acquire rejected during RELOADING");
    CHECK(tripi_model_manager_reload(mgr, "svc", 50, NULL, err, sizeof(err)) == TRIPI_MM_ERR_BUSY,
          "concurrent reload serialized (rejected BUSY)");
    CHECK(tripi_model_manager_unload(mgr, "svc", 50, err, sizeof(err)) == TRIPI_MM_ERR_BUSY,
          "unload rejected BUSY during RELOADING");

    pthread_join(t_rel1, NULL);
    CHECK(rel1.status == TRIPI_MM_ERR_TIMEOUT, "reload timed out");
    CHECK(tripi_model_manager_snapshot(mgr, "svc", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_READY && sn.generation == 1 && sn.active_leases == 1,
          "old READY gen 1 restored after reload drain timeout");
    CHECK(((MockRuntime *)rt1)->magic == MOCK_RT_MAGIC, "rt1 still intact");

    /* 5c. Reload succeeds when active lease releases within timeout -> gen 2 */
    AdminOpArg rel2 = { .mgr = mgr, .id = "svc", .timeout_ms = 500, .is_reload = true };
    pthread_t t_rel2;
    CHECK(pthread_create(&t_rel2, NULL, admin_op_thread, &rel2) == 0, "spawn reload 2");
    t0 = mono_ms();
    do {
        tripi_model_manager_snapshot(mgr, "svc", &sn);
        if (sn.state == TRIPI_MODEL_STATE_RELOADING) break;
        sleep_ms(2);
    } while (mono_ms() - t0 < 500);
    CHECK(tripi_model_lease_release(&l1) == TRIPI_MM_OK, "release l1 during reload drain");
    pthread_join(t_rel2, NULL);
    CHECK(rel2.status == TRIPI_MM_OK && rel2.new_gen == 2, "reload succeeded with gen 2");
    CHECK(tripi_model_manager_snapshot(mgr, "svc", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_READY && sn.generation == 2 && sn.reload_count == 1,
          "svc READY gen 2");

    /* 5d. Post-teardown reload failure -> FAULTED (resources safely released!) + explicit retry -> gen 3 */
    pthread_mutex_lock(&b.mu);
    b.fail_load_id        = "svc";
    b.fail_load_countdown = 1;
    pthread_mutex_unlock(&b.mu);

    uint64_t fail_gen = 99;
    TriPiModelMgrStatus st = tripi_model_manager_reload(mgr, "svc", 500, &fail_gen, err, sizeof(err));
    CHECK(st == TRIPI_MM_ERR_LOAD_FAILED, "post-teardown reload fails with LOAD_FAILED");
    CHECK(tripi_model_manager_snapshot(mgr, "svc", &sn) == TRIPI_MM_OK, "snap FAULTED");
    CHECK(sn.state == TRIPI_MODEL_STATE_FAULTED, "state transitioned to FAULTED (got %s)",
          tripi_model_state_name(sn.state));
    CHECK(sn.reserved_bytes == 0 && !sn.has_device_reservation && sn.last_error[0] != '\0',
          "FAULTED released RAM & device and recorded last_error");
    CHECK(atomic_load(&b.live_runtimes) == 0 && atomic_load(&b.live_devices) == 0,
          "zero live runtimes or devices in FAULTED");

    /* Ordinary acquire MUST reject FAULTED (does not silently retry) */
    CHECK(tripi_model_manager_acquire(mgr, "svc", &rej, err, sizeof(err)) == TRIPI_MM_ERR_FAULTED,
          "ordinary acquire rejected on FAULTED");

    /* Explicit retry recovers READY with gen 3! */
    uint64_t retry_gen = 0;
    CHECK(tripi_model_manager_retry(mgr, "svc", &retry_gen, err, sizeof(err)) == TRIPI_MM_OK,
          "explicit retry recovers FAULTED -> READY: %s", err);
    CHECK(retry_gen == 3, "recovered generation == 3 (got %" PRIu64 ")", retry_gen);
    CHECK(tripi_model_manager_snapshot(mgr, "svc", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_READY && sn.generation == 3 && sn.has_device_reservation,
          "svc READY gen 3 after retry");

    /* Also verify reset_fault path: fault again, reset_fault -> EMPTY -> lazy acquire -> gen 4 */
    pthread_mutex_lock(&b.mu);
    b.fail_load_id        = "svc";
    b.fail_load_countdown = 1;
    pthread_mutex_unlock(&b.mu);
    CHECK(tripi_model_manager_reload(mgr, "svc", 500, NULL, err, sizeof(err)) == TRIPI_MM_ERR_LOAD_FAILED,
          "fault again");
    CHECK(tripi_model_manager_reset_fault(mgr, "svc", err, sizeof(err)) == TRIPI_MM_OK, "reset_fault");
    CHECK(tripi_model_manager_snapshot(mgr, "svc", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_EMPTY,
          "reset_fault -> EMPTY");
    TriPiModelLease l4;
    CHECK(tripi_model_manager_acquire(mgr, "svc", &l4, err, sizeof(err)) == TRIPI_MM_OK && l4.generation == 4,
          "lazy acquire after reset_fault -> gen 4");
    CHECK(tripi_model_lease_release(&l4) == TRIPI_MM_OK, "release l4");

    tripi_model_manager_destroy(mgr);
    CHECK(atomic_load(&b.live_runtimes) == 0 && atomic_load(&b.live_devices) == 0, "clean destroy");
    mock_backend_destroy(&b);

    printf("ok (5) drain timeout restoration, reload serialization, post-destroy FAULTED & explicit retry\n");
}

/* ============================================================================
 * Test 6: Monotonic TTL Background Reaping (ZERO Traffic) & Off-Listener Slow Destruction
 * ============================================================================ */

static void test_ttl_background_reap_and_off_listener_destroy(void) {
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 16384,"
        "  \"models\": ["
        "    {\"id\":\"exp_a\",\"model_path\":\"/m/ea.gguf\",\"resident_bytes\":1000,\"ttl_seconds\":60,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"pin_b\",\"model_path\":\"/m/pb.gguf\",\"resident_bytes\":1000,\"pinned\":true,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"act_c\",\"model_path\":\"/m/ac.gguf\",\"resident_bytes\":1000,\"ttl_seconds\":60,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"imm_d\",\"model_path\":\"/m/id.gguf\",\"resident_bytes\":1000,\"ttl_seconds\":0,\"device_policy\":\"cpu\"}"
        "  ]"
        "}";
    TriPiModelCatalog cat = parse_catalog_or_die(json);
    MockBackend b;
    mock_backend_init(&b);
    TriPiModelRuntimeOps ops = make_ops(&b, true, false);
    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    cfg.reaper_interval_ms = 50;
    char err[256] = {0};

    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    CHECK(mgr != NULL, "create ttl mgr");

    /* Set fast 80 ms TTL on exp_a and act_c (real CLOCK_MONOTONIC reaper!) */
    CHECK(tripi_model_manager_set_residency_ms(mgr, "exp_a", 80, err, sizeof(err)) == TRIPI_MM_OK, "ttl exp_a");
    CHECK(tripi_model_manager_set_residency_ms(mgr, "act_c", 80, err, sizeof(err)) == TRIPI_MM_OK, "ttl act_c");

    TriPiModelLease la, lb, lc;
    CHECK(tripi_model_manager_acquire(mgr, "exp_a", &la, err, sizeof(err)) == TRIPI_MM_OK, "acq exp_a");
    CHECK(tripi_model_manager_acquire(mgr, "pin_b", &lb, err, sizeof(err)) == TRIPI_MM_OK, "acq pin_b");
    CHECK(tripi_model_manager_acquire(mgr, "act_c", &lc, err, sizeof(err)) == TRIPI_MM_OK, "acq act_c");

    /* Release exp_a and pin_b; keep act_c actively leased! Then issue ZERO incoming requests! */
    CHECK(tripi_model_lease_release(&la) == TRIPI_MM_OK, "rel exp_a");
    CHECK(tripi_model_lease_release(&lb) == TRIPI_MM_OK, "rel pin_b");

    /* Wait for background reaper to reap exp_a automatically with ZERO traffic */
    TriPiModelSnapshot sn;
    uint64_t t0 = mono_ms();
    while (mono_ms() - t0 < 2000) {
        tripi_model_manager_snapshot(mgr, "exp_a", &sn);
        if (sn.state == TRIPI_MODEL_STATE_EMPTY) break;
        sleep_ms(10);
    }
    CHECK(sn.state == TRIPI_MODEL_STATE_EMPTY && sn.ttl_evict_count == 1 && sn.reserved_bytes == 0,
          "exp_a automatically reaped by background thread with zero traffic (state=%s ttl_evict=%" PRIu64 ")",
          tripi_model_state_name(sn.state), sn.ttl_evict_count);

    /* Verify pin_b (pinned) and act_c (actively leased) survived untouched! */
    CHECK(tripi_model_manager_snapshot(mgr, "pin_b", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_READY,
          "pin_b protected from TTL reaping");
    CHECK(tripi_model_manager_snapshot(mgr, "act_c", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_READY && sn.active_leases == 1,
          "act_c protected from TTL reaping while leased");

    /* Release act_c -> now idle -> automatically reaped after 80 ms with ZERO traffic! */
    CHECK(tripi_model_lease_release(&lc) == TRIPI_MM_OK, "rel act_c");
    t0 = mono_ms();
    while (mono_ms() - t0 < 2000) {
        tripi_model_manager_snapshot(mgr, "act_c", &sn);
        if (sn.state == TRIPI_MODEL_STATE_EMPTY) break;
        sleep_ms(10);
    }
    CHECK(sn.state == TRIPI_MODEL_STATE_EMPTY && sn.ttl_evict_count == 1,
          "act_c reaped automatically after release");

    /* 6b. Off-listener slow destruction: ttl==0 lease_release MUST return immediately while destroy is blocked! */
    pthread_mutex_lock(&b.mu);
    b.gate_destroy_id      = "imm_d";
    b.gate_destroy_armed   = true;
    b.gate_destroy_entered = false;
    b.gate_destroy_release = false;
    pthread_mutex_unlock(&b.mu);

    TriPiModelLease ld;
    CHECK(tripi_model_manager_acquire(mgr, "imm_d", &ld, err, sizeof(err)) == TRIPI_MM_OK, "acq imm_d");

    /* lease_release returns immediately without blocking on gated destroy_fn! */
    uint64_t rel_t0 = mono_ms();
    CHECK(tripi_model_lease_release(&ld) == TRIPI_MM_OK, "release imm_d returns immediately");
    uint64_t rel_dt = mono_ms() - rel_t0;
    CHECK(rel_dt < 100, "off-listener lease_release did not block (took %" PRIu64 " ms)", rel_dt);

    /* Confirm destructor thread entered destroy_fn on a DIFFERENT thread than listener/main! */
    pthread_mutex_lock(&b.mu);
    while (!b.gate_destroy_entered) pthread_cond_wait(&b.cv, &b.mu);
    pthread_t destroy_tid = b.last_destroy_thread;
    pthread_mutex_unlock(&b.mu);
    CHECK(!pthread_equal(destroy_tid, pthread_self()),
          "slow destroy_fn ran off-listener on dedicated destructor thread");

    /* While imm_d is destroying, new acquires are rejected DRAINING */
    TriPiModelLease rej;
    CHECK(tripi_model_manager_acquire(mgr, "imm_d", &rej, err, sizeof(err)) == TRIPI_MM_ERR_DRAINING,
          "acquire rejected while off-listener destroy in progress");

    /* Unblock destructor thread and wait for clean completion */
    pthread_mutex_lock(&b.mu);
    b.gate_destroy_release = true;
    pthread_cond_broadcast(&b.cv);
    pthread_mutex_unlock(&b.mu);

    CHECK(tripi_model_manager_wait_destroys(mgr, 2000) == TRIPI_MM_OK, "wait_destroys completes");
    CHECK(tripi_model_manager_snapshot(mgr, "imm_d", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_EMPTY && sn.reserved_bytes == 0,
          "imm_d transitioned cleanly to EMPTY after off-listener destroy");

    /* 6c. Sticky set_residency_ms(0) while active lease held -> rejects new acquire, evicts on last release */
    CHECK(tripi_model_manager_acquire(mgr, "pin_b", &lb, err, sizeof(err)) == TRIPI_MM_OK, "acq pin_b");
    CHECK(tripi_model_manager_set_residency_ms(mgr, "pin_b", 0, err, sizeof(err)) == TRIPI_MM_OK, "set ttl=0");
    CHECK(tripi_model_manager_acquire(mgr, "pin_b", &rej, err, sizeof(err)) == TRIPI_MM_ERR_DRAINING,
          "new acquire rejected under sticky pending_evict");
    CHECK(tripi_model_lease_release(&lb) == TRIPI_MM_OK, "rel pin_b triggers off-listener destroy");
    CHECK(tripi_model_manager_wait_destroys(mgr, 2000) == TRIPI_MM_OK, "wait sticky destroy");
    CHECK(tripi_model_manager_snapshot(mgr, "pin_b", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_EMPTY,
          "pin_b evicted after sticky ttl=0 final release");

    tripi_model_manager_destroy(mgr);
    CHECK(atomic_load(&b.live_runtimes) == 0 && atomic_load(&b.live_devices) == 0, "clean destroy");
    mock_backend_destroy(&b);

    printf("ok (6) monotonic TTL background reaping (zero traffic), off-listener slow destruction, sticky ttl=0\n");
}

/* ============================================================================
 * Test 7: Shutdown During Active Slow Load (Never Cancels Loader) & Bounded Drain Separation
 * ============================================================================ */

typedef struct {
    TriPiModelManager  *mgr;
    const char         *id;
    TriPiModelMgrStatus status;
} AcqThreadArg;

static void *acq_thread_fn(void *arg) {
    AcqThreadArg *a = (AcqThreadArg *)arg;
    TriPiModelLease l;
    char err[128] = {0};
    a->status = tripi_model_manager_acquire(a->mgr, a->id, &l, err, sizeof(err));
    if (a->status == TRIPI_MM_OK) {
        (void)tripi_model_lease_release(&l);
    }
    return NULL;
}

typedef struct {
    TriPiModelManager  *mgr;
    int32_t             drain_ms;
    TriPiModelMgrStatus status;
    atomic_bool         done;
} ShutdownArg;

static void *shutdown_thread_fn(void *arg) {
    ShutdownArg *a = (ShutdownArg *)arg;
    a->status = tripi_model_manager_shutdown(a->mgr, a->drain_ms);
    atomic_store(&a->done, true);
    return NULL;
}

static void test_shutdown_during_slow_load_and_bounded_drain(void) {
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 8192,"
        "  \"models\": ["
        "    {\"id\":\"slow\",\"model_path\":\"/m/slow.gguf\",\"resident_bytes\":1000,\"device_policy\":\"npu\"},"
        "    {\"id\":\"fast\",\"model_path\":\"/m/fast.gguf\",\"resident_bytes\":1000,\"device_policy\":\"cpu\"}"
        "  ]"
        "}";
    TriPiModelCatalog cat = parse_catalog_or_die(json);
    MockBackend b;
    mock_backend_init(&b);
    b.gate_load_id    = "slow";
    b.gate_load_armed = true;

    TriPiModelRuntimeOps ops = make_ops(&b, true, false);
    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    char err[256] = {0};
    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);

    /* Load fast so there is also a READY model to destroy on shutdown */
    TriPiModelLease lf;
    CHECK(tripi_model_manager_acquire(mgr, "fast", &lf, err, sizeof(err)) == TRIPI_MM_OK, "acq fast");
    CHECK(tripi_model_lease_release(&lf) == TRIPI_MM_OK, "rel fast");

    /* Start slow loader + 2 coalesced waiters */
    AcqThreadArg loader = { .mgr = mgr, .id = "slow" };
    AcqThreadArg w1     = { .mgr = mgr, .id = "slow" };
    AcqThreadArg w2     = { .mgr = mgr, .id = "slow" };
    pthread_t t_loader, t_w1, t_w2;
    CHECK(pthread_create(&t_loader, NULL, acq_thread_fn, &loader) == 0, "spawn slow loader");

    pthread_mutex_lock(&b.mu);
    while (!b.gate_load_entered) pthread_cond_wait(&b.cv, &b.mu);
    pthread_mutex_unlock(&b.mu);

    CHECK(pthread_create(&t_w1, NULL, acq_thread_fn, &w1) == 0, "spawn waiter 1");
    CHECK(pthread_create(&t_w2, NULL, acq_thread_fn, &w2) == 0, "spawn waiter 2");
    sleep_ms(15);

    /* Request shutdown with SHORT 20 ms drain timeout while slow load is still gated!
     * Shutdown MUST wake w1 & w2 immediately, reject new calls, and WAIT for slow loader
     * (beyond the 20 ms drain timeout!) instead of cancelling or freeing prematurely! */
    ShutdownArg sd = { .mgr = mgr, .drain_ms = 20, .done = false };
    pthread_t t_sd;
    CHECK(pthread_create(&t_sd, NULL, shutdown_thread_fn, &sd) == 0, "spawn shutdown");

    pthread_join(t_w1, NULL);
    pthread_join(t_w2, NULL);
    CHECK(w1.status == TRIPI_MM_ERR_SHUTDOWN && w2.status == TRIPI_MM_ERR_SHUTDOWN,
          "coalesced waiters woken immediately with SHUTDOWN");

    /* Wait 60 ms (> 20 ms drain_timeout_ms) and verify shutdown is STILL patiently waiting for loader! */
    sleep_ms(60);
    CHECK(!atomic_load(&sd.done),
          "shutdown waits for in-progress loader separately from bounded drain timeout");

    /* New acquisition rejected immediately during shutdown */
    TriPiModelLease rej;
    CHECK(tripi_model_manager_acquire(mgr, "fast", &rej, err, sizeof(err)) == TRIPI_MM_ERR_SHUTDOWN,
          "new acquire rejected during shutdown");

    /* Release the slow loader gate -> loader returns runtime -> manager unwinds it cleanly! */
    pthread_mutex_lock(&b.mu);
    b.gate_load_release = true;
    pthread_cond_broadcast(&b.cv);
    pthread_mutex_unlock(&b.mu);

    pthread_join(t_loader, NULL);
    pthread_join(t_sd, NULL);

    CHECK(loader.status == TRIPI_MM_ERR_SHUTDOWN, "loader returned SHUTDOWN after unwinding");
    CHECK(sd.status == TRIPI_MM_OK, "shutdown succeeded cleanly (got %s)", tripi_model_mgr_status_name(sd.status));
    CHECK(atomic_load(&b.live_runtimes) == 0 && atomic_load(&b.live_devices) == 0,
          "slow-loaded runtime AND fast runtime both destroyed & devices released");
    CHECK(atomic_load(&b.destroy_calls) == atomic_load(&b.load_successes),
          "destroy_calls == load_successes");
    CHECK(atomic_load(&b.dev_release_calls) == atomic_load(&b.dev_reserve_successes),
          "dev_release_calls == dev_reserve_successes");
    CHECK(atomic_load(&b.order_violations) == 0, "zero destroy/device_release order violations");

    tripi_model_manager_destroy(mgr);
    mock_backend_destroy(&b);

    /* 7b. Shutdown bounded drain wait when a lease is held past timeout -> returns TIMEOUT without UAF! */
    cat = parse_catalog_or_die(json);
    mock_backend_init(&b);
    ops = make_ops(&b, true, false);
    mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);

    TriPiModelLease held;
    CHECK(tripi_model_manager_acquire(mgr, "fast", &held, err, sizeof(err)) == TRIPI_MM_OK, "acq held");
    TriPiModelMgrStatus sd_st = tripi_model_manager_shutdown(mgr, 30);
    CHECK(sd_st == TRIPI_MM_ERR_TIMEOUT, "shutdown with unreleased lease returns TIMEOUT");
    CHECK(atomic_load(&b.live_runtimes) == 1, "held runtime NOT destroyed while lease still active!");
    CHECK(((MockRuntime *)held.runtime)->magic == MOCK_RT_MAGIC, "held runtime still valid");

    CHECK(tripi_model_lease_release(&held) == TRIPI_MM_OK, "release held lease");
    CHECK(tripi_model_manager_shutdown(mgr, 1000) == TRIPI_MM_OK, "retry shutdown after release succeeds");
    CHECK(atomic_load(&b.live_runtimes) == 0 && atomic_load(&b.live_devices) == 0, "all cleaned up");
    tripi_model_manager_destroy(mgr);
    mock_backend_destroy(&b);

    printf("ok (7) shutdown during slow load (never cancels loader, unwinds cleanly) & bounded drain wait\n");
}

/* ============================================================================
 * Test 8: 8 Concurrent Acquirer Threads x 1,000 Cycles Stress + Concurrent Snapshots
 * ============================================================================ */

#define STRESS_THREADS 8
#define STRESS_CYCLES  1000

typedef struct {
    TriPiModelManager *mgr;
    MockBackend       *backend;
    pthread_barrier_t *barrier;
    uint32_t           tid;
    uint64_t           ok_acquires;
    uint64_t           reloads_ok;
    uint64_t           unloads_ok;
    uint64_t           snapshots_ok;
} StressWorkerArg;

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void *stress_worker_fn(void *arg) {
    StressWorkerArg *a = (StressWorkerArg *)arg;
    static const char *const kModels[6] = { "s0_pin", "s1_cpu", "s2_cpu", "s3_cpu", "s4_npu", "s5_imm" };
    uint32_t rng = 0xA5A51234u ^ (a->tid * 0x9E3779B9u + 17u);

    pthread_barrier_wait(a->barrier);

    for (int c = 0; c < STRESS_CYCLES; c++) {
        uint32_t r = xorshift32(&rng);
        const char *mid = kModels[r % 6u];
        uint32_t op = (r >> 8) % 100u;
        char err[128] = {0};

        if (op < 72u) {
            /* Acquire -> validate runtime magic -> release (+ occasional duplicate/stale test) */
            TriPiModelLease lease;
            TriPiModelMgrStatus st = tripi_model_manager_acquire(a->mgr, mid, &lease, err, sizeof(err));
            if (st == TRIPI_MM_OK) {
                a->ok_acquires++;
                MockRuntime *rt = (MockRuntime *)lease.runtime;
                CHECK(rt != NULL && rt->magic == MOCK_RT_MAGIC, "stress valid runtime magic");
                CHECK(strcmp(rt->id, mid) == 0, "stress runtime id matches lease");
                CHECK(lease.generation >= 1, "stress valid generation");
                atomic_fetch_add(&rt->in_use_readers, 1);

                /* Take a value-owning snapshot while holding the lease */
                if ((c & 15) == 0) {
                    TriPiModelSnapshot sn;
                    if (tripi_model_manager_snapshot(a->mgr, mid, &sn) == TRIPI_MM_OK) {
                        CHECK(strcmp(sn.id, mid) == 0, "snapshot id matches");
                        CHECK(sn.generation >= lease.generation, "snapshot gen monotonic");
                        a->snapshots_ok++;
                    }
                }

                TriPiModelLease dup = lease;
                atomic_fetch_sub(&rt->in_use_readers, 1);
                CHECK(tripi_model_lease_release(&lease) == TRIPI_MM_OK, "stress release");
                if ((r & 0x3Fu) == 0u) {
                    /* Intentionally attempt duplicate release of by-value copy */
                    CHECK(tripi_model_lease_release(&dup) == TRIPI_MM_ERR_STALE_LEASE,
                          "stress duplicate copy release rejected");
                }
            } else {
                CHECK(st == TRIPI_MM_ERR_CAPACITY ||
                      st == TRIPI_MM_ERR_DEVICE_BUSY ||
                      st == TRIPI_MM_ERR_DRAINING ||
                      st == TRIPI_MM_ERR_FAULTED ||
                      st == TRIPI_MM_ERR_LOAD_FAILED,
                      "stress acquire returned unexpected status %s", tripi_model_mgr_status_name(st));
            }
        } else if (op < 82u) {
            /* Concurrent reload with short drain timeout */
            uint64_t ng = 0;
            TriPiModelMgrStatus st = tripi_model_manager_reload(a->mgr, mid, 5, &ng, err, sizeof(err));
            if (st == TRIPI_MM_OK) {
                CHECK(ng >= 1, "stress reload gen >= 1");
                a->reloads_ok++;
            } else {
                CHECK(st == TRIPI_MM_ERR_TIMEOUT ||
                      st == TRIPI_MM_ERR_BUSY ||
                      st == TRIPI_MM_ERR_CAPACITY ||
                      st == TRIPI_MM_ERR_DEVICE_BUSY ||
                      st == TRIPI_MM_ERR_LOAD_FAILED,
                      "stress reload unexpected status %s", tripi_model_mgr_status_name(st));
            }
        } else if (op < 88u) {
            /* Explicit unload with short drain timeout */
            TriPiModelMgrStatus st = tripi_model_manager_unload(a->mgr, mid, 5, err, sizeof(err));
            if (st == TRIPI_MM_OK) {
                a->unloads_ok++;
            } else {
                CHECK(st == TRIPI_MM_ERR_ALREADY_EMPTY ||
                      st == TRIPI_MM_ERR_TIMEOUT ||
                      st == TRIPI_MM_ERR_BUSY,
                      "stress unload unexpected status %s", tripi_model_mgr_status_name(st));
            }
        } else {
            /* Value-owning full catalog snapshot + manager stats under live churn */
            TriPiModelSnapshot snaps[6];
            size_t n = tripi_model_manager_snapshot_all(a->mgr, snaps, 6);
            CHECK(n == 6, "stress snapshot_all count == 6");
            for (size_t i = 0; i < n; i++) {
                CHECK(snaps[i].id[0] != '\0', "snapshot non-empty id");
                CHECK((int)snaps[i].state >= TRIPI_MODEL_STATE_EMPTY &&
                      (int)snaps[i].state <= TRIPI_MODEL_STATE_FAULTED, "valid state enum");
            }
            TriPiModelManagerStats stats;
            CHECK(tripi_model_manager_stats(a->mgr, &stats) == TRIPI_MM_OK, "stress stats");
            CHECK(stats.total_reserved_bytes <= stats.ram_budget_bytes,
                  "stress reserved %" PRIu64 " <= budget %" PRIu64,
                  stats.total_reserved_bytes, stats.ram_budget_bytes);
            a->snapshots_ok++;
        }
    }

    return NULL;
}

static void test_eight_thread_thousand_cycle_stress(void) {
    /* Tight 3500-byte RAM budget (with 500 headroom -> 3000 usable, models are 1000 each -> at most 3 fit!)
     * forcing heavy LRU eviction, concurrent reloads, unloads, ttl=0 off-listener destroys,
     * pinned protection, and concurrent value-owning snapshots across 8 threads x 1,000 cycles! */
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 3500,"
        "  \"models\": ["
        "    {\"id\":\"s0_pin\",\"model_path\":\"/m/s0.gguf\",\"resident_bytes\":1000,\"pinned\":true,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"s1_cpu\",\"model_path\":\"/m/s1.gguf\",\"resident_bytes\":1000,\"ttl_seconds\":1,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"s2_cpu\",\"model_path\":\"/m/s2.gguf\",\"resident_bytes\":1000,\"ttl_seconds\":1,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"s3_cpu\",\"model_path\":\"/m/s3.gguf\",\"resident_bytes\":1000,\"ttl_seconds\":1,\"device_policy\":\"cpu\"},"
        "    {\"id\":\"s4_npu\",\"model_path\":\"/m/s4.gguf\",\"resident_bytes\":1000,\"ttl_seconds\":1,\"device_policy\":\"npu\"},"
        "    {\"id\":\"s5_imm\",\"model_path\":\"/m/s5.gguf\",\"resident_bytes\":1000,\"ttl_seconds\":0,\"device_policy\":\"cpu\"}"
        "  ]"
        "}";
    TriPiModelCatalog cat = parse_catalog_or_die(json);
    MockBackend b;
    mock_backend_init(&b);
    b.enforce_single_accel = true;
    b.load_delay_us        = 50;
    b.destroy_delay_us     = 30;

    TriPiModelRuntimeOps ops = make_ops(&b, true, false);
    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    cfg.server_headroom_bytes = 500;
    cfg.reaper_interval_ms    = 50;
    char err[256] = {0};

    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    CHECK(mgr != NULL, "create stress mgr: %s", err);

    pthread_t th[STRESS_THREADS];
    StressWorkerArg args[STRESS_THREADS];
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, STRESS_THREADS);

    for (uint32_t i = 0; i < STRESS_THREADS; i++) {
        memset(&args[i], 0, sizeof(args[i]));
        args[i].mgr     = mgr;
        args[i].backend = &b;
        args[i].barrier = &barrier;
        args[i].tid     = i;
        CHECK(pthread_create(&th[i], NULL, stress_worker_fn, &args[i]) == 0, "spawn stress %u", i);
    }

    uint64_t total_ok = 0, total_rel = 0, total_unl = 0, total_snap = 0;
    for (uint32_t i = 0; i < STRESS_THREADS; i++) {
        pthread_join(th[i], NULL);
        total_ok   += args[i].ok_acquires;
        total_rel  += args[i].reloads_ok;
        total_unl  += args[i].unloads_ok;
        total_snap += args[i].snapshots_ok;
    }
    pthread_barrier_destroy(&barrier);

    CHECK(total_ok > 1000, "stress completed substantial acquires (%" PRIu64 ")", total_ok);
    CHECK(total_snap > 500, "stress completed concurrent snapshots (%" PRIu64 ")", total_snap);

    /* Wait for any pending off-listener destroys, verify clean invariants */
    CHECK(tripi_model_manager_wait_destroys(mgr, 5000) == TRIPI_MM_OK, "stress wait_destroys");

    TriPiModelManagerStats stats;
    CHECK(tripi_model_manager_stats(mgr, &stats) == TRIPI_MM_OK, "stress final stats");
    CHECK(stats.total_active_leases == 0, "zero leaked leases after stress (got %u)", stats.total_active_leases);
    CHECK(stats.total_reserved_bytes <= stats.ram_budget_bytes, "final reserved <= budget");

    /* Clean shutdown and verify exact 1-to-1 resource accounting */
    CHECK(tripi_model_manager_shutdown(mgr, 5000) == TRIPI_MM_OK, "stress shutdown");
    CHECK(tripi_model_manager_stats(mgr, &stats) == TRIPI_MM_OK, "post-shutdown stats");
    CHECK(stats.total_reserved_bytes == cfg.server_headroom_bytes,
          "post-shutdown reserved == headroom (%" PRIu64 " vs %" PRIu64 ")",
          stats.total_reserved_bytes, cfg.server_headroom_bytes);
    CHECK(stats.total_observed_bytes == cfg.server_headroom_bytes,
          "post-shutdown observed == headroom");
    CHECK(atomic_load(&b.live_runtimes) == 0, "zero leaked runtimes after stress");
    CHECK(atomic_load(&b.live_devices) == 0, "zero leaked devices after stress");
    CHECK(atomic_load(&b.destroy_calls) == atomic_load(&b.load_successes),
          "exact 1:1 destroy == load_success (%" PRIu64 " vs %" PRIu64 ")",
          (uint64_t)atomic_load(&b.destroy_calls), (uint64_t)atomic_load(&b.load_successes));
    CHECK(atomic_load(&b.dev_release_calls) == atomic_load(&b.dev_reserve_successes),
          "exact 1:1 dev_release == dev_reserve (%" PRIu64 " vs %" PRIu64 ")",
          (uint64_t)atomic_load(&b.dev_release_calls), (uint64_t)atomic_load(&b.dev_reserve_successes));
    CHECK(atomic_load(&b.order_violations) == 0, "zero destroy/device_release ordering violations");

    tripi_model_manager_destroy(mgr);
    mock_backend_destroy(&b);

    printf("ok (8) 8-thread x 1000-cycle stress (acq=%" PRIu64 " rel=%" PRIu64
           " unl=%" PRIu64 " snap=%" PRIu64 " loads=%" PRIu64 " evicts=%" PRIu64 ")\n",
           total_ok, total_rel, total_unl, total_snap, stats.total_loads, stats.total_evictions);
}

/* ============================================================================
 * Test 9: Edge Cases, Overflow Protection, Legacy load() Op & Manual Reap Mode
 * ============================================================================ */

static void *simple_load_fn(const TriPiCatalogModelSpec *spec, void *user,
                            uint64_t *out_actual_bytes, char *err_buf, size_t err_cap) {
    return mock_load_with_device(spec, NULL, user, out_actual_bytes, err_buf, err_cap);
}

static void test_edge_cases_and_overflow_checks(void) {
    /* Overflow checks on TriPiModelMemEstimate */
    TriPiModelMemEstimate ov;
    memset(&ov, 0, sizeof(ov));
    ov.model_resident_bytes = UINT64_MAX;
    ov.kv_slots_bytes       = 1;
    uint64_t out_b = 0;
    CHECK(tripi_model_mem_estimate_steady(&ov, &out_b) != 0, "steady overflow rejected");

    ov.kv_slots_bytes     = 0;
    ov.loading_peak_bytes = 1;
    CHECK(tripi_model_mem_estimate_steady(&ov, &out_b) == 0 && out_b == UINT64_MAX, "steady max ok");
    CHECK(tripi_model_mem_estimate_peak(&ov, &out_b) != 0, "peak overflow rejected");

    /* Invalid create args & headroom > budget */
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 1000,"
        "  \"models\": ["
        "    {\"id\":\"solo\",\"model_path\":\"/m/s.gguf\",\"resident_bytes\":400,\"ttl_seconds\":60,\"device_policy\":\"cpu\"}"
        "  ]"
        "}";
    TriPiModelCatalog cat = parse_catalog_or_die(json);
    MockBackend b;
    mock_backend_init(&b);

    TriPiModelRuntimeOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.load    = simple_load_fn; /* exercise S3 load() path with load_with_device == NULL */
    ops.destroy = mock_destroy;
    ops.user    = &b;

    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    cfg.server_headroom_bytes = 1001;
    char err[256] = {0};
    CHECK(tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err)) == NULL,
          "headroom > budget rejected");

    cfg.server_headroom_bytes = 100;
    cfg.disable_reaper_thread = true;
    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    CHECK(mgr != NULL, "create with S3 ops.load & manual reap: %s", err);

    CHECK(tripi_model_manager_model_count(mgr) == 1, "model_count == 1");
    CHECK(tripi_model_manager_spec_find(mgr, "solo", NULL) != NULL, "spec_find solo");
    CHECK(tripi_model_manager_spec_find(mgr, "nope", NULL) == NULL, "spec_find unknown");

    TriPiModelLease l;
    CHECK(tripi_model_manager_acquire(mgr, "unknown", &l, err, sizeof(err)) == TRIPI_MM_ERR_NOT_FOUND,
          "acquire unknown -> NOT_FOUND");
    CHECK(tripi_model_manager_retry(mgr, "solo", NULL, err, sizeof(err)) == TRIPI_MM_ERR_INVAL,
          "retry on EMPTY -> INVAL");
    CHECK(tripi_model_manager_reset_fault(mgr, "solo", err, sizeof(err)) == TRIPI_MM_ERR_INVAL,
          "reset_fault on EMPTY -> INVAL");

    /* Acquire via S3 ops.load, set 25 ms TTL, sleep 40 ms, call manual reap_expired() */
    CHECK(tripi_model_manager_acquire(mgr, "solo", &l, err, sizeof(err)) == TRIPI_MM_OK, "acq solo");
    CHECK(tripi_model_lease_release(&l) == TRIPI_MM_OK, "rel solo");
    CHECK(tripi_model_manager_set_residency_ms(mgr, "solo", 25, err, sizeof(err)) == TRIPI_MM_OK, "set 25ms");
    sleep_ms(40);
    CHECK(tripi_model_manager_reap_expired(mgr) == 1, "manual reap_expired reaped 1 entry");
    CHECK(tripi_model_manager_wait_destroys(mgr, 2000) == TRIPI_MM_OK, "wait manual reap destroy");

    TriPiModelSnapshot sn;
    CHECK(tripi_model_manager_snapshot(mgr, "solo", &sn) == TRIPI_MM_OK && sn.state == TRIPI_MODEL_STATE_EMPTY,
          "solo EMPTY after manual reap");

    /* Coalesced acquire_ex timeout while slow load is in progress (must NOT cancel loader!) */
    pthread_mutex_lock(&b.mu);
    b.gate_load_id      = "solo";
    b.gate_load_armed   = true;
    b.gate_load_entered = false;
    b.gate_load_release = false;
    pthread_mutex_unlock(&b.mu);

    AcqThreadArg slow_arg = { .mgr = mgr, .id = "solo" };
    pthread_t t_slow;
    CHECK(pthread_create(&t_slow, NULL, acq_thread_fn, &slow_arg) == 0, "spawn slow solo");
    pthread_mutex_lock(&b.mu);
    while (!b.gate_load_entered) pthread_cond_wait(&b.cv, &b.mu);
    pthread_mutex_unlock(&b.mu);

    TriPiModelLease timed_l;
    CHECK(tripi_model_manager_acquire_ex(mgr, "solo", 25, &timed_l, err, sizeof(err)) == TRIPI_MM_ERR_TIMEOUT,
          "acquire_ex coalesced wait times out cleanly without cancelling loader");
    CHECK(tripi_model_manager_unload(mgr, "solo", 10, err, sizeof(err)) == TRIPI_MM_ERR_BUSY,
          "unload during LOADING rejected BUSY (never cancels loader)");
    CHECK(tripi_model_manager_reload(mgr, "solo", 10, NULL, err, sizeof(err)) == TRIPI_MM_ERR_BUSY,
          "reload during LOADING rejected BUSY (never cancels loader)");

    pthread_mutex_lock(&b.mu);
    b.gate_load_release = true;
    pthread_cond_broadcast(&b.cv);
    pthread_mutex_unlock(&b.mu);
    pthread_join(t_slow, NULL);
    CHECK(slow_arg.status == TRIPI_MM_OK, "slow solo loader completed normally after waiter timeout");

    /* Idempotent double shutdown */
    CHECK(tripi_model_manager_shutdown(mgr, 1000) == TRIPI_MM_OK, "shutdown 1");
    CHECK(tripi_model_manager_shutdown(mgr, 1000) == TRIPI_MM_OK, "shutdown 2 idempotent");
    tripi_model_manager_destroy(mgr);
    CHECK(atomic_load(&b.live_runtimes) == 0, "clean destroy edge cases");
    mock_backend_destroy(&b);

    printf("ok (9) overflow checks, invalid args, S3 ops.load, acquire_ex timeout, manual reap & idempotent shutdown\n");
}

/* ============================================================================
 * Test 10: Phase 3A-3 Per-Domain Resolution, Disjoint Coexistence, Per-Domain
 *          Idle LRU Eviction, AUTO->CPU Fallback, CPU Metric Hygiene & Zero-Leak
 *          tripi_model_manager_destroy() on Timeout
 * ============================================================================ */

typedef struct {
    uint64_t magic;
    uint32_t domains;
    char     id[64];
    atomic_bool runtime_destroyed;
} P3aDevHandle;

typedef struct {
    uint64_t magic;
    char     id[64];
    uint32_t effective_domains;
    TriPiDevicePolicy seen_policy;
    P3aDevHandle *dh;
} P3aRuntime;

typedef struct {
    pthread_mutex_t mu;
    bool            npu_busy;
    bool            gpu_busy;
    bool            vpu_busy;
    bool            npu_quarantined;
    atomic_int      live_runtimes;
    atomic_int      live_devices;
    atomic_int      order_violations;
    atomic_int      resolve_calls;
} P3aBackend;

static uint32_t p3a_resolve_domains(const TriPiCatalogModelSpec *spec, void *user) {
    P3aBackend *b = (P3aBackend *)user;
    atomic_fetch_add(&b->resolve_calls, 1);
    if (strcmp(spec->id, "auto_npu") == 0) {
        return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU;
    }
    if (strcmp(spec->id, "auto_gpu") == 0) {
        return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_GPU_HEAD;
    }
    return tripi_model_spec_default_domains(spec);
}

static int p3a_device_reserve_domains(const TriPiCatalogModelSpec *spec,
                                      uint32_t domains, void *user,
                                      void **out_dev_handle, uint32_t *out_granted,
                                      char *err_buf, size_t err_cap) {
    P3aBackend *b = (P3aBackend *)user;
    uint32_t req = (domains & TRIPI_LEASE_DEV_ALL_MASK) | TRIPI_LEASE_DEV_CPU;
    bool want_npu = (req & TRIPI_LEASE_DEV_CLASS_NPU_MASK) != 0u;
    bool want_gpu = (req & TRIPI_LEASE_DEV_CLASS_GPU_MASK) != 0u;
    bool want_vpu = (req & TRIPI_LEASE_DEV_CLASS_VPU_MASK) != 0u;

    pthread_mutex_lock(&b->mu);
    if (want_npu && b->npu_quarantined) {
        pthread_mutex_unlock(&b->mu);
        snprintf(err_buf, err_cap, "NPU quarantined for %s", spec->id);
        return TRIPI_MM_ERR_LOAD_FAILED;
    }
    if ((want_npu && b->npu_busy) || (want_gpu && b->gpu_busy) || (want_vpu && b->vpu_busy)) {
        pthread_mutex_unlock(&b->mu);
        snprintf(err_buf, err_cap, "domain busy for %s", spec->id);
        return TRIPI_MM_ERR_DEVICE_BUSY;
    }
    if (want_npu) b->npu_busy = true;
    if (want_gpu) b->gpu_busy = true;
    if (want_vpu) b->vpu_busy = true;
    pthread_mutex_unlock(&b->mu);

    P3aDevHandle *dh = (P3aDevHandle *)calloc(1, sizeof(*dh));
    if (!dh) return TRIPI_MM_ERR_OOM;
    dh->magic   = MOCK_DEV_MAGIC;
    dh->domains = req;
    snprintf(dh->id, sizeof(dh->id), "%s", spec->id);
    atomic_store(&dh->runtime_destroyed, false);
    atomic_fetch_add(&b->live_devices, 1);

    if (out_granted) *out_granted = req;
    *out_dev_handle = dh;
    return 0;
}

static void p3a_device_release(const TriPiCatalogModelSpec *spec, void *dev_handle, void *user) {
    (void)spec;
    P3aBackend *b = (P3aBackend *)user;
    P3aDevHandle *dh = (P3aDevHandle *)dev_handle;
    CHECK(dh && dh->magic == MOCK_DEV_MAGIC, "valid P3aDevHandle on release");
    if (!dh) return;
    pthread_mutex_lock(&b->mu);
    if ((dh->domains & TRIPI_LEASE_DEV_CLASS_NPU_MASK) != 0u) b->npu_busy = false;
    if ((dh->domains & TRIPI_LEASE_DEV_CLASS_GPU_MASK) != 0u) b->gpu_busy = false;
    if ((dh->domains & TRIPI_LEASE_DEV_CLASS_VPU_MASK) != 0u) b->vpu_busy = false;
    pthread_mutex_unlock(&b->mu);
    dh->magic = 0;
    free(dh);
    atomic_fetch_sub(&b->live_devices, 1);
}

static void *p3a_load_with_domains(const TriPiCatalogModelSpec *spec, void *dev_handle,
                                   uint32_t effective_domains, void *user,
                                   uint64_t *out_actual_bytes, char *err_buf, size_t err_cap) {
    (void)err_buf; (void)err_cap;
    P3aBackend *b = (P3aBackend *)user;
    P3aRuntime *rt = (P3aRuntime *)calloc(1, sizeof(*rt));
    if (!rt) return NULL;
    rt->magic             = MOCK_RT_MAGIC;
    rt->effective_domains = effective_domains;
    rt->seen_policy       = spec->device_policy;
    rt->dh                = (P3aDevHandle *)dev_handle;
    snprintf(rt->id, sizeof(rt->id), "%s", spec->id);
    if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
    atomic_fetch_add(&b->live_runtimes, 1);
    return rt;
}

static void p3a_destroy(const TriPiCatalogModelSpec *spec, void *runtime, void *user) {
    (void)spec;
    P3aBackend *b = (P3aBackend *)user;
    P3aRuntime *rt = (P3aRuntime *)runtime;
    CHECK(rt && rt->magic == MOCK_RT_MAGIC, "valid P3aRuntime on destroy");
    if (!rt) return;
    if (rt->dh) {
        if (rt->dh->magic != MOCK_DEV_MAGIC) {
            atomic_fetch_add(&b->order_violations, 1);
        } else {
            atomic_store(&rt->dh->runtime_destroyed, true);
        }
    }
    rt->magic = 0;
    free(rt);
    atomic_fetch_sub(&b->live_runtimes, 1);
}

static void test_p3a_per_domain_eviction_auto_fallback_and_destroy_leak(void) {
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 100000,"
        "  \"models\": ["
        "    {\"id\":\"cpu_m\",\"model_path\":\"/m/cpu.gguf\",\"resident_bytes\":1000,\"device_policy\":\"cpu\",\"ttl_seconds\":300},"
        "    {\"id\":\"gpu_a\",\"model_path\":\"/m/ga.gguf\",\"resident_bytes\":1000,\"device_policy\":\"gpu\",\"ttl_seconds\":300},"
        "    {\"id\":\"npu_a\",\"model_path\":\"/m/na.gguf\",\"resident_bytes\":1000,\"device_policy\":\"npu\",\"ttl_seconds\":300},"
        "    {\"id\":\"npu_b\",\"model_path\":\"/m/nb.gguf\",\"resident_bytes\":1000,\"device_policy\":\"npu\",\"ttl_seconds\":300},"
        "    {\"id\":\"auto_npu\",\"model_path\":\"/m/an.gguf\",\"resident_bytes\":1000,\"device_policy\":\"auto\",\"ttl_seconds\":300},"
        "    {\"id\":\"accel_ab\",\"model_path\":\"/m/ab.gguf\",\"resident_bytes\":1000,\"device_policy\":\"accel\",\"ttl_seconds\":300}"
        "  ]"
        "}";
    TriPiModelCatalog cat = parse_catalog_or_die(json);
    P3aBackend b;
    memset(&b, 0, sizeof(b));
    pthread_mutex_init(&b.mu, NULL);

    TriPiModelRuntimeOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.load_with_domains      = p3a_load_with_domains;
    ops.destroy                = p3a_destroy;
    ops.resolve_domains        = p3a_resolve_domains;
    ops.device_reserve_domains = p3a_device_reserve_domains;
    ops.device_release         = p3a_device_release;
    ops.user                   = &b;

    TriPiModelManagerConfig cfg;
    tripi_model_manager_config_default(&cfg);
    cfg.disable_reaper_thread     = true;
    cfg.shutdown_drain_timeout_ms = 25;
    char err[256] = {0};

    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &ops, &cfg, err, sizeof(err));
    tripi_model_catalog_free(&cat);
    CHECK(mgr != NULL, "create p3a mgr: %s", err);

    /* Verify default heuristic resolves AUTO chat -> CPU|NPU (never falsely CPU-only!)
     * and never demands TRIPI_LEASE_DEV_GPU_AUX for CPU NEON DFlash2/DSpark drafter_path. */
    const TriPiCatalogModelSpec *sp_auto = tripi_model_manager_spec_find(mgr, "auto_npu", NULL);
    CHECK(sp_auto && (tripi_model_spec_default_domains(sp_auto) & TRIPI_LEASE_DEV_NPU) != 0u,
          "default heuristic resolves AUTO chat model to include NPU");
    {
        TriPiCatalogModelSpec sp;
        tripi_catalog_spec_init(&sp);
        sp.drafter_path = (char *)"/opt/models/dflash2.gguf";

        sp.device_policy   = TRIPI_DEV_POLICY_CPU;
        sp.npu_policy      = TRIPI_POLICY_OFF;
        sp.gpu_head_policy = TRIPI_POLICY_OFF;
        CHECK(tripi_model_spec_default_domains(&sp) == TRIPI_LEASE_DEV_CPU,
              "CPU policy + drafter_path must require only TRIPI_LEASE_DEV_CPU");

        sp.device_policy   = TRIPI_DEV_POLICY_NPU;
        CHECK(tripi_model_spec_default_domains(&sp) == (TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU),
              "NPU policy + drafter_path must not require TRIPI_LEASE_DEV_GPU_AUX");

        sp.device_policy   = TRIPI_DEV_POLICY_AUTO;
        sp.npu_policy      = TRIPI_POLICY_OFF;
        sp.gpu_head_policy = TRIPI_POLICY_OFF;
        CHECK(tripi_model_spec_default_domains(&sp) == TRIPI_LEASE_DEV_CPU,
              "AUTO policy with explicit OFF policies + drafter_path must require only CPU");

        sp.gpu_head_policy = TRIPI_POLICY_AUTO;
        CHECK((tripi_model_spec_default_domains(&sp) & TRIPI_LEASE_DEV_GPU_AUX) == 0u &&
              (tripi_model_spec_default_domains(&sp) & TRIPI_LEASE_DEV_GPU_HEAD) != 0u,
              "AUTO policy + gpu_head=AUTO + drafter_path requests GPU_HEAD without GPU_AUX");

        /* Actual GPU aux paths (image role, vision mmproj) retain their GPU domains */
        sp.role            = TRIPI_MODEL_ROLE_IMAGE;
        sp.device_policy   = TRIPI_DEV_POLICY_GPU;
        CHECK((tripi_model_spec_default_domains(&sp) & TRIPI_LEASE_DEV_GPU_AUX) != 0u,
              "IMAGE role with GPU policy still requests TRIPI_LEASE_DEV_GPU_AUX");

        sp.role            = TRIPI_MODEL_ROLE_VISION;
        sp.mmproj_path     = (char *)"/opt/models/mmproj.gguf";
        CHECK((tripi_model_spec_default_domains(&sp) & TRIPI_LEASE_DEV_GPU_VISION) != 0u &&
              (tripi_model_spec_default_domains(&sp) & TRIPI_LEASE_DEV_GPU_AUX) == 0u,
              "VISION role with drafter_path requests GPU_VISION without GPU_AUX");
    }

    /* 1. Load cpu_m, gpu_a (OLDER in LRU!), and npu_a (NEWER in LRU!): all 3 coexist! */
    TriPiModelLease l_cpu, l_gpu, l_na, l_nb, l_auto, l_acc;
    CHECK(tripi_model_manager_acquire(mgr, "cpu_m", &l_cpu, err, sizeof(err)) == TRIPI_MM_OK, "acq cpu_m");
    CHECK(tripi_model_lease_release(&l_cpu) == TRIPI_MM_OK, "rel cpu_m");
    CHECK(tripi_model_manager_acquire(mgr, "gpu_a", &l_gpu, err, sizeof(err)) == TRIPI_MM_OK, "acq gpu_a");
    CHECK(tripi_model_lease_release(&l_gpu) == TRIPI_MM_OK, "rel gpu_a");
    CHECK(tripi_model_manager_acquire(mgr, "npu_a", &l_na, err, sizeof(err)) == TRIPI_MM_OK, "acq npu_a");
    CHECK(tripi_model_lease_release(&l_na) == TRIPI_MM_OK, "rel npu_a");

    /* CPU model MUST NOT set has_device_reservation; GPU & NPU MUST set it */
    TriPiModelSnapshot sn;
    CHECK(tripi_model_manager_snapshot(mgr, "cpu_m", &sn) == TRIPI_MM_OK &&
          !sn.has_device_reservation && sn.reserved_domains == TRIPI_LEASE_DEV_CPU,
          "CPU-only model must report has_device_reservation=false");
    CHECK(tripi_model_manager_snapshot(mgr, "gpu_a", &sn) == TRIPI_MM_OK &&
          sn.has_device_reservation && (sn.reserved_domains & TRIPI_LEASE_DEV_GPU_HEAD) != 0u,
          "gpu_a holds GPU reservation");
    CHECK(tripi_model_manager_snapshot(mgr, "npu_a", &sn) == TRIPI_MM_OK &&
          sn.has_device_reservation && (sn.reserved_domains & TRIPI_LEASE_DEV_NPU) != 0u,
          "npu_a holds NPU reservation");

    /* 2. Per-domain idle LRU eviction: npu_b evicts ONLY idle npu_a, preserving OLDER idle gpu_a & cpu_m! */
    CHECK(tripi_model_manager_acquire(mgr, "npu_b", &l_nb, err, sizeof(err)) == TRIPI_MM_OK,
          "npu_b evicts idle npu_a cleanly: %s", err);
    CHECK(tripi_model_manager_snapshot(mgr, "npu_a", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_EMPTY && sn.lru_evict_count == 1,
          "npu_a evicted for NPU conflict");
    CHECK(tripi_model_manager_snapshot(mgr, "gpu_a", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_READY && sn.evict_count == 0,
          "co-resident older GPU holder gpu_a MUST NOT be evicted by NPU conflict!");
    CHECK(tripi_model_manager_snapshot(mgr, "cpu_m", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_READY, "cpu_m preserved");

    /* 3. While npu_b is ACTIVELY HELD:
     *    - mandatory npu_a -> TRIPI_MM_ERR_DEVICE_BUSY (preserving gpu_a!)
     *    - mandatory accel_ab (NPU|GPU) -> TRIPI_MM_ERR_DEVICE_BUSY WITHOUT evicting idle gpu_a!
     *    - AUTO auto_npu -> falls back cleanly to TRIPI_LEASE_DEV_CPU! */
    CHECK(tripi_model_manager_acquire(mgr, "npu_a", &l_na, err, sizeof(err)) == TRIPI_MM_ERR_DEVICE_BUSY,
          "mandatory npu_a rejected BUSY while npu_b active");
    CHECK(tripi_model_manager_acquire(mgr, "accel_ab", &l_acc, err, sizeof(err)) == TRIPI_MM_ERR_DEVICE_BUSY,
          "mandatory accel_ab rejected BUSY while npu_b active");
    CHECK(tripi_model_manager_snapshot(mgr, "gpu_a", &sn) == TRIPI_MM_OK &&
          sn.state == TRIPI_MODEL_STATE_READY,
          "idle gpu_a NOT pointlessly evicted when accel_ab blocked on active npu_b");

    CHECK(tripi_model_manager_acquire(mgr, "auto_npu", &l_auto, err, sizeof(err)) == TRIPI_MM_OK,
          "AUTO model degrades cleanly to CPU when NPU actively held: %s", err);
    P3aRuntime *auto_rt = (P3aRuntime *)l_auto.runtime;
    CHECK(auto_rt != NULL &&
          auto_rt->effective_domains == TRIPI_LEASE_DEV_CPU &&
          auto_rt->seen_policy == TRIPI_DEV_POLICY_CPU,
          "AUTO fallback passed TRIPI_LEASE_DEV_CPU & CPU policy to load (dom=0x%x pol=%d)",
          auto_rt ? auto_rt->effective_domains : 0u, auto_rt ? (int)auto_rt->seen_policy : -1);
    CHECK(tripi_model_manager_snapshot(mgr, "auto_npu", &sn) == TRIPI_MM_OK &&
          !sn.has_device_reservation && sn.reserved_domains == TRIPI_LEASE_DEV_CPU,
          "AUTO->CPU fallback reports has_device_reservation=false");
    CHECK(atomic_load(&b.resolve_calls) >= 5, "resolve_domains callback invoked");

    /* 4. Zero-leak tripi_model_manager_destroy() when leases (l_nb + l_auto) are NOT released
     *    and shutdown_drain_timeout_ms (25 ms) expires! */
    tripi_model_manager_destroy(mgr);
    CHECK(atomic_load(&b.live_runtimes) == 0,
          "destroy() after timeout reclaimed all runtimes (live=%d)", atomic_load(&b.live_runtimes));
    CHECK(atomic_load(&b.live_devices) == 0,
          "destroy() after timeout released all device handles (live=%d)", atomic_load(&b.live_devices));
    CHECK(atomic_load(&b.order_violations) == 0,
          "destroy() preserved destroy-before-device_release ordering");
    pthread_mutex_destroy(&b.mu);

    printf("ok (10) Phase 3A-3 per-domain resolution, disjoint coexistence, per-domain LRU, AUTO->CPU fallback, CPU metric hygiene & zero-leak destroy\n");
}

static void test_vision_gpu_default_domains(void) {
    /* Cross-engine parity fix 4f: mmproj_path must reserve TRIPI_LEASE_DEV_GPU_VISION
     * on AUTO/GPU policies even when gpu_head_policy == TRIPI_POLICY_OFF, while still
     * respecting CPU-only and NPU-only device policies. */
    TriPiCatalogModelSpec s;

    /* AUTO + mmproj + gpu_head=OFF -> GPU_VISION included, GPU_HEAD excluded */
    memset(&s, 0, sizeof(s));
    s.device_policy   = TRIPI_DEV_POLICY_AUTO;
    s.gpu_head_policy = TRIPI_POLICY_OFF;
    s.mmproj_path     = (char *)"/tmp/fake_mmproj.gguf";
    uint32_t d_auto = tripi_model_spec_default_domains(&s);
    CHECK((d_auto & TRIPI_LEASE_DEV_GPU_VISION) != 0u,
          "AUTO + mmproj + gpu_head=OFF must include GPU_VISION (dom=0x%x)", d_auto);
    CHECK((d_auto & TRIPI_LEASE_DEV_GPU_HEAD) == 0u,
          "AUTO + mmproj + gpu_head=OFF must not include GPU_HEAD (dom=0x%x)", d_auto);

    /* GPU + mmproj -> GPU_HEAD | GPU_VISION included */
    s.device_policy = TRIPI_DEV_POLICY_GPU;
    uint32_t d_gpu = tripi_model_spec_default_domains(&s);
    CHECK((d_gpu & TRIPI_LEASE_DEV_GPU_VISION) != 0u && (d_gpu & TRIPI_LEASE_DEV_GPU_HEAD) != 0u,
          "GPU + mmproj must include GPU_HEAD and GPU_VISION (dom=0x%x)", d_gpu);

    /* CPU + mmproj -> strictly CPU */
    s.device_policy = TRIPI_DEV_POLICY_CPU;
    uint32_t d_cpu = tripi_model_spec_default_domains(&s);
    CHECK(d_cpu == TRIPI_LEASE_DEV_CPU,
          "CPU + mmproj must remain strictly CPU (dom=0x%x)", d_cpu);

    /* NPU + mmproj -> strictly CPU|NPU (no GPU_VISION) */
    s.device_policy = TRIPI_DEV_POLICY_NPU;
    uint32_t d_npu = tripi_model_spec_default_domains(&s);
    CHECK(d_npu == (TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU),
          "NPU + mmproj must remain strictly CPU|NPU without GPU_VISION (dom=0x%x)", d_npu);

    /* AUTO without mmproj + gpu_head=OFF -> no GPU_VISION */
    s.device_policy = TRIPI_DEV_POLICY_AUTO;
    s.mmproj_path   = NULL;
    uint32_t d_nomm = tripi_model_spec_default_domains(&s);
    CHECK((d_nomm & TRIPI_LEASE_DEV_GPU_VISION) == 0u,
          "AUTO without mmproj must not include GPU_VISION (dom=0x%x)", d_nomm);

    printf("ok (11) Vision GPU default domain decoupled from gpu_head_policy (4f)\n");
}

int main(void) {
    test_preload_and_unwind();
    test_coalesced_thundering_herd();
    test_ram_device_admission_and_lru();
    test_stale_and_duplicate_lease_releases();
    test_drain_reload_and_faulted_recovery();
    test_ttl_background_reap_and_off_listener_destroy();
    test_shutdown_during_slow_load_and_bounded_drain();
    test_eight_thread_thousand_cycle_stress();
    test_edge_cases_and_overflow_checks();
    test_p3a_per_domain_eviction_auto_fallback_and_destroy_leak();
    test_vision_gpu_default_domains();

    int fails = atomic_load(&g_failures);
    if (fails != 0) {
        fprintf(stderr, "test_model_leases_unit: %d FAILURE(S)\n", fails);
        return 1;
    }
    printf("test_model_leases_unit: ALL PASS\n");
    return 0;
}
