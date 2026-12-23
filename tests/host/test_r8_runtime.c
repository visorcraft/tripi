/*
 * tests/host/test_r8_runtime.c - Host unit tests for R8 Shared Runtime Services:
 *   1. Shared CPU Executor (tripi_executor.{h,c})
 *   2. Runtime / Batch Memory Arenas & Per-Worker Disjoint Scratch (tripi_arena.{h,c})
 *   3. Shared Vulkan Device/Buffer/Shader Layer & Error Propagation (tripi_vk_common.{h,c})
 *
 * Verified under GCC/Clang -Wall -Wextra -Werror with ASan+UBSan+LSan and TSan.
 */
#define _GNU_SOURCE
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_arena.h"
#include "tripi_executor.h"
#include "tripi_vk_common.h"

/* ============================================================================
 * 1. Executor Tests
 * ============================================================================ */

typedef struct {
    TriPiExecutor *ex;
    int            total;
    int            align;
    int           *hits;
    int            imbalance_tid;
} SplitTaskCtx;

static void split_task_fn(int tid, int nt, void *p) {
    SplitTaskCtx *c = (SplitTaskCtx *)p;
    int lo = 0, hi = 0;
    tripi_executor_split_range(c->ex, tid, nt, c->total, c->align, &lo, &hi);
    for (int i = lo; i < hi; i++) {
        c->hits[i] = tid + 1;
    }
    if (c->imbalance_tid >= 0 && tid == c->imbalance_tid) {
        /* Intentional extra work on one worker to exercise imbalance telemetry */
        volatile uint64_t spin = 0;
        for (int k = 0; k < 200000; k++) spin += (uint64_t)k;
        (void)spin;
    }
}

typedef struct {
    _Atomic int count;
} CoarseCtx;

static void coarse_inc_fn(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    CoarseCtx *c = (CoarseCtx *)p;
    atomic_fetch_add_explicit(&c->count, 1, memory_order_relaxed);
}

typedef struct {
    TriPiExecutor *ex;
    _Atomic int   *total_runs;
    int            iters;
} ConcurrentCallerArg;

static void concurrent_task_fn(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    _Atomic int *tot = (_Atomic int *)p;
    atomic_fetch_add_explicit(tot, 1, memory_order_relaxed);
}

static void *concurrent_caller_main(void *arg) {
    ConcurrentCallerArg *a = (ConcurrentCallerArg *)arg;
    for (int i = 0; i < a->iters; i++) {
        tripi_executor_dispatch(a->ex, concurrent_task_fn, a->total_runs);
    }
    return NULL;
}

static void test_executor_core_and_telemetry(void) {
    const double weights[4] = { 3.0, 2.0, 1.0, 1.0 };
    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 4;
    cfg.weights    = weights;
    cfg.spin_limit = 50; /* Low spin limit so idle sleep/wake path is exercised */
    cfg.pin_caller = false;

    TriPiExecutor *ex = tripi_executor_create(&cfg);
    assert(ex != NULL);
    assert(tripi_executor_get_spawned_threads(ex) == 4);
    assert(tripi_executor_get_active_threads(ex) == 4);

    /* Clock-weighted range split: covers [0..total) contiguously, weighted proportionally */
    const int total = 700;
    int hits[700];
    memset(hits, 0, sizeof(hits));
    SplitTaskCtx stc = { ex, total, 10, hits, 0 };
    tripi_executor_dispatch(ex, split_task_fn, &stc);

    int counts[4] = { 0, 0, 0, 0 };
    for (int i = 0; i < total; i++) {
        assert(hits[i] >= 1 && hits[i] <= 4);
        counts[hits[i] - 1]++;
    }
    assert(counts[0] == 300);
    assert(counts[1] == 200);
    assert(counts[2] == 100);
    assert(counts[3] == 100);

    /* Active-phase thread scaling (4 -> 2 -> 1 -> 4) without spawning extra threads */
    assert(tripi_executor_set_active_threads(ex, 2) == 2);
    assert(tripi_executor_get_spawned_threads(ex) == 4);
    assert(tripi_executor_get_active_threads(ex) == 2);
    memset(hits, 0, sizeof(hits));
    stc.imbalance_tid = -1;
    tripi_executor_dispatch(ex, split_task_fn, &stc);
    for (int i = 0; i < total; i++) assert(hits[i] == 1 || hits[i] == 2);

    assert(tripi_executor_set_active_threads(ex, 1) == 1);
    memset(hits, 0, sizeof(hits));
    tripi_executor_dispatch(ex, split_task_fn, &stc);
    for (int i = 0; i < total; i++) assert(hits[i] == 1);

    assert(tripi_executor_set_active_threads(ex, 4) == 4);

    /* Let workers enter condvar sleep, then wake with a coarse batch dispatch */
    usleep(5000);
    CoarseCtx cc;
    atomic_init(&cc.count, 0);
    TriPiExecTaskItem items[4] = {
        { coarse_inc_fn, &cc },
        { coarse_inc_fn, &cc },
        { coarse_inc_fn, &cc },
        { coarse_inc_fn, &cc },
    };
    tripi_executor_dispatch_coarse(ex, items, 4);
    assert(atomic_load(&cc.count) == 16); /* 4 items x 4 workers */

    /* Adapter test */
    TriPiExecutorAdapter ad;
    tripi_executor_make_adapter(ex, &ad);
    assert(ad.ex == ex && ad.parallel_fn == tripi_executor_dispatch);
    int lo = -1, hi = -1;
    ad.split_fn(ad.ex, 0, 4, 700, 10, &lo, &hi);
    assert(lo == 0 && hi == 300);

    /* Caller affinity restoration succeeds cleanly */
    assert(tripi_executor_restore_caller_affinity(ex) == 0);

    /* Concurrent multi-caller dispatch serialization (TSan race check) */
    _Atomic int conc_runs;
    atomic_init(&conc_runs, 0);
    ConcurrentCallerArg a1 = { ex, &conc_runs, 25 };
    ConcurrentCallerArg a2 = { ex, &conc_runs, 25 };
    pthread_t th1, th2;
    assert(pthread_create(&th1, NULL, concurrent_caller_main, &a1) == 0);
    assert(pthread_create(&th2, NULL, concurrent_caller_main, &a2) == 0);
    pthread_join(th1, NULL);
    pthread_join(th2, NULL);
    assert(atomic_load(&conc_runs) == (25 + 25) * 4);

    /* Telemetry verification */
    TriPiExecutorStats st;
    tripi_executor_get_stats(ex, &st);
    assert(st.spawned_threads == 4);
    assert(st.active_threads == 4);
    assert(st.dispatch_calls == 54u);
    assert(st.coarse_calls == 1u);
    assert(st.total_tasks_run > 0u);
    assert(st.max_worker_imbalance_ratio >= 1.0);
    assert(st.total_exec_ns > 0u);

    tripi_executor_reset_stats(ex);
    tripi_executor_get_stats(ex, &st);
    assert(st.dispatch_calls == 0u && st.coarse_calls == 0u);

    tripi_executor_destroy(ex);
    printf("ok (1) shared CPU executor: clock weights, phase scaling, coarse batch, serialization, telemetry\n");
}

/* ============================================================================
 * 2. Arena & Disjoint Per-Worker Scratch Tests
 * ============================================================================ */

typedef struct {
    TriPiWorkerScratch *ws;
    size_t              bytes_per_worker;
} DisjointWriteCtx;

static void disjoint_write_fn(int tid, int nt, void *p) {
    (void)nt;
    DisjointWriteCtx *c = (DisjointWriteCtx *)p;
    uint8_t *buf = (uint8_t *)tripi_worker_scratch_ptr(c->ws, tid);
    assert(buf != NULL);
    assert(((uintptr_t)buf & (TRIPI_ARENA_ALIGN - 1u)) == 0u);
    /* Every worker writes its own slice concurrently; TSan verifies zero overlap/races */
    for (int round = 0; round < 16; round++) {
        memset(buf, (int)(tid + 1 + round), c->bytes_per_worker);
    }
    for (size_t i = 0; i < c->bytes_per_worker; i++) {
        assert(buf[i] == (uint8_t)(tid + 16));
    }
}

static void test_arena_aliasing_budget_and_worker_slices(void) {
    TriPiMemLedger ledger;
    memset(&ledger, 0, sizeof(ledger));

    TriPiArenaConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.capacity_bytes = 4096u;
    cfg.budget_bytes   = 1024u; /* Hard budget stricter than capacity */
    cfg.category       = TRIPI_ARENA_CAT_SNAPSHOT;
    cfg.ledger         = &ledger;

    TriPiArena *a = tripi_arena_create(&cfg);
    assert(a != NULL);
    assert(ledger.host_anon_bytes == 4096u);
    assert(ledger.transient_peak_bytes == 0u);

    /* Alignment + mark/rewind lifetime aliasing */
    void *p1 = tripi_arena_alloc(a, 100u, true); /* rounded to 128B */
    assert(p1 != NULL && (((uintptr_t)p1 & 63u) == 0u));
    TriPiArenaMark m = tripi_arena_mark(a);
    void *p2 = tripi_arena_alloc(a, 200u, true); /* rounded to 256B -> total 384B */
    assert(p2 != NULL && p2 != p1);
    assert(ledger.transient_peak_bytes == 384u);

    tripi_arena_rewind(a, m);
    void *p3 = tripi_arena_alloc(a, 200u, false);
    assert(p3 == p2); /* Exact buffer-lifetime aliasing after rewind */

    /* Budget enforcement: 384 + 704 > 1024 -> rejected */
    assert(tripi_arena_alloc(a, 700u, false) == NULL);
    assert(tripi_arena_alloc(a, SIZE_MAX - 10u, false) == NULL);

    TriPiArenaStats st;
    tripi_arena_get_stats(a, &st);
    assert(st.budget_rejects == 2u);
    assert(st.peak_bytes == 384u);

    /* Concurrent per-worker disjoint scratch slices on the shared executor (TSan clean) */
    tripi_arena_reset(a);
    TriPiWorkerScratch ws;
    assert(tripi_arena_alloc_worker_scratch(a, 4, 192u, true, &ws) == 0);
    assert(ws.stride_bytes == 192u && ws.n_workers == 4);

    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads = 4;
    TriPiExecutor *ex = tripi_executor_create(&ecfg);
    assert(ex != NULL);
    DisjointWriteCtx dwc = { &ws, 192u };
    tripi_executor_dispatch(ex, disjoint_write_fn, &dwc);
    tripi_executor_destroy(ex);

    tripi_arena_destroy(a);
    assert(ledger.host_anon_bytes == 0u);
    assert(ledger.transient_peak_bytes == 0u);
    printf("ok (2) memory arena: 64B alignment, mark/rewind aliasing, hard budget, ledger, TSan-clean worker slices\n");
}

/* ============================================================================
 * 3. Shared Vulkan Common Layer & Error Propagation Tests (no live GPU)
 * ============================================================================ */

typedef struct {
    bool fail_init;
    bool fail_alloc;
    bool fail_pipe;
    int  live_bufs;
    int  live_pipes;
} MockVkState;

static TriPiVkStatus mock_init_dev(void *user, bool prefer_igpu, TriPiVkDeviceInfo *out_info,
                                   void **out_dev, TriPiVkError *err) {
    MockVkState *ms = (MockVkState *)user;
    if (ms->fail_init) {
        if (err) {
            err->code = TRIPI_VK_ERR_NO_DEVICE;
            snprintf(err->msg, sizeof(err->msg), "mock: no device");
        }
        return TRIPI_VK_ERR_NO_DEVICE;
    }
    memset(out_info, 0, sizeof(*out_info));
    snprintf(out_info->device_name, sizeof(out_info->device_name), "Mock-Mali-G720");
    out_info->api_version = (1u << 22) | (3u << 12);
    out_info->subgroup_size = 16u;
    out_info->prefer_integrated = prefer_igpu;
    *out_dev = ms;
    return TRIPI_VK_OK;
}

static void mock_destroy_dev(void *user, void *dev) {
    (void)user; (void)dev;
}

static TriPiVkStatus mock_alloc_buf(void *user, void *dev, size_t sz,
                                    TriPiVkBuffer *out_buf, TriPiVkError *err) {
    (void)dev;
    MockVkState *ms = (MockVkState *)user;
    if (ms->fail_alloc) {
        if (err) {
            err->code = TRIPI_VK_ERR_OOM;
            err->vk_result = -2;
            snprintf(err->msg, sizeof(err->msg), "mock: VK_ERROR_OUT_OF_DEVICE_MEMORY");
        }
        return TRIPI_VK_ERR_OOM;
    }
    void *mem = calloc(1, sz);
    if (!mem) return TRIPI_VK_ERR_OOM;
    out_buf->handle_buf  = mem;
    out_buf->handle_mem  = mem;
    out_buf->mapped      = mem;
    out_buf->size_bytes  = sz;
    out_buf->alloc_bytes = (sz + 255u) & ~(size_t)255u;
    ms->live_bufs++;
    return TRIPI_VK_OK;
}

static void mock_free_buf(void *user, void *dev, TriPiVkBuffer *buf) {
    (void)dev;
    MockVkState *ms = (MockVkState *)user;
    if (buf && buf->mapped) {
        free(buf->mapped);
        ms->live_bufs--;
    }
}

static TriPiVkStatus mock_create_pipe(void *user, void *dev, const uint32_t *spv, size_t spv_bytes,
                                      int n_bindings, const TriPiVkBuffer *const *bindings,
                                      uint32_t pc_bytes, TriPiVkPipeline *out_pipe, TriPiVkError *err) {
    (void)dev; (void)spv; (void)spv_bytes; (void)n_bindings; (void)bindings; (void)pc_bytes;
    MockVkState *ms = (MockVkState *)user;
    if (ms->fail_pipe) {
        if (err) {
            err->code = TRIPI_VK_ERR_PIPELINE;
            snprintf(err->msg, sizeof(err->msg), "mock: pipeline compile failed");
        }
        return TRIPI_VK_ERR_PIPELINE;
    }
    out_pipe->handle_pipe = (void *)(uintptr_t)0x1234u;
    ms->live_pipes++;
    return TRIPI_VK_OK;
}

static void mock_destroy_pipe(void *user, void *dev, TriPiVkPipeline *pipe) {
    (void)dev;
    MockVkState *ms = (MockVkState *)user;
    if (pipe && pipe->handle_pipe) ms->live_pipes--;
}

static void write_temp_file(const char *path, const void *data, size_t n) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    if (n > 0) assert(fwrite(data, 1, n, f) == n);
    fclose(f);
}

static void test_vk_common_error_propagation(void) {
    TriPiVkError err;
    TriPiVkContext *ctx = NULL;

    /* 1. Default without Vulkan SDK propagates TRIPI_VK_ERR_NO_VULKAN; on a live Vulkan host
     *    it cleanly creates & destroys a native context (or returns a clean error without abort). */
    TriPiVkStatus st = tripi_vk_ctx_create(NULL, &ctx, &err);
#if defined(TRIPI_HAS_VULKAN) || (defined(__has_include) && __has_include(<vulkan/vulkan.h>))
    if (st == TRIPI_VK_OK) {
        assert(ctx != NULL);
        tripi_vk_ctx_destroy(ctx);
        ctx = NULL;
    } else {
        assert(ctx == NULL && err.code == st);
    }
    assert(strcmp(tripi_vk_status_str(TRIPI_VK_ERR_NO_VULKAN), "NO_VULKAN") == 0);
#else
    assert(st == TRIPI_VK_ERR_NO_VULKAN && ctx == NULL && err.code == TRIPI_VK_ERR_NO_VULKAN);
    assert(strcmp(tripi_vk_status_str(st), "NO_VULKAN") == 0);
#endif

    /* 2. Device-not-found error propagation */
    MockVkState ms = { .fail_init = true };
    TriPiVkBackendOps ops = {
        .user             = &ms,
        .init_device      = mock_init_dev,
        .destroy_device   = mock_destroy_dev,
        .alloc_buffer     = mock_alloc_buf,
        .free_buffer      = mock_free_buf,
        .create_pipeline  = mock_create_pipe,
        .destroy_pipeline = mock_destroy_pipe,
    };
    TriPiMemLedger ledger;
    memset(&ledger, 0, sizeof(ledger));
    TriPiVkContextConfig ccfg = { .prefer_integrated = true, .ledger = &ledger, .ops = &ops };
    assert(tripi_vk_ctx_create(&ccfg, &ctx, &err) == TRIPI_VK_ERR_NO_DEVICE);
    assert(ctx == NULL && err.code == TRIPI_VK_ERR_NO_DEVICE);

    /* 3. Valid mock context + buffer OOM + buffer success + ledger accounting */
    ms.fail_init = false;
    assert(tripi_vk_ctx_create(&ccfg, &ctx, &err) == TRIPI_VK_OK && ctx != NULL);
    TriPiVkDeviceInfo dinfo;
    tripi_vk_ctx_device_info(ctx, &dinfo);
    assert(strcmp(dinfo.device_name, "Mock-Mali-G720") == 0 && dinfo.subgroup_size == 16u);

    TriPiVkBuffer buf;
    ms.fail_alloc = true;
    assert(tripi_vk_buf_create(ctx, 1024u, &buf, &err) == TRIPI_VK_ERR_OOM);
    assert(err.code == TRIPI_VK_ERR_OOM && ledger.vk_device_bytes == 0u);

    ms.fail_alloc = false;
    assert(tripi_vk_buf_create(ctx, 1000u, &buf, &err) == TRIPI_VK_OK);
    assert(buf.mapped != NULL && buf.alloc_bytes == 1024u);
    assert(ledger.vk_device_bytes == 1024u && tripi_vk_ctx_allocated_bytes(ctx) == 1024u);

    /* 4. SPIR-V file error paths (missing, bad magic, unaligned) + pipeline error + happy path */
    TriPiVkPipeline pipe;
    const TriPiVkBuffer *binds[1] = { &buf };
    assert(tripi_vk_pipe_create_from_file(ctx, "/tmp/nonexistent_r8_shader.spv", 1, binds, 16, &pipe, &err) == TRIPI_VK_ERR_SPV_IO);

    char bad_magic_path[128], unaligned_path[128], good_spv_path[128];
    snprintf(bad_magic_path, sizeof(bad_magic_path), "/tmp/tripi_r8_bad_%d.spv", (int)getpid());
    snprintf(unaligned_path, sizeof(unaligned_path), "/tmp/tripi_r8_unal_%d.spv", (int)getpid());
    snprintf(good_spv_path,  sizeof(good_spv_path),  "/tmp/tripi_r8_good_%d.spv", (int)getpid());

    uint32_t bad_words[6] = { 0xDEADBEEFu, 0, 0, 0, 0, 0 };
    write_temp_file(bad_magic_path, bad_words, sizeof(bad_words));
    assert(tripi_vk_pipe_create_from_file(ctx, bad_magic_path, 1, binds, 16, &pipe, &err) == TRIPI_VK_ERR_SPV_INVALID);

    uint8_t unaligned[21] = { 0 };
    write_temp_file(unaligned_path, unaligned, sizeof(unaligned));
    assert(tripi_vk_pipe_create_from_file(ctx, unaligned_path, 1, binds, 16, &pipe, &err) == TRIPI_VK_ERR_SPV_INVALID);

    uint32_t good_words[6] = { TRIPI_VK_SPIRV_MAGIC, 0x00010500u, 0, 1, 0, 0 };
    write_temp_file(good_spv_path, good_words, sizeof(good_words));
    ms.fail_pipe = true;
    assert(tripi_vk_pipe_create_from_file(ctx, good_spv_path, 1, binds, 16, &pipe, &err) == TRIPI_VK_ERR_PIPELINE);

    ms.fail_pipe = false;
    assert(tripi_vk_pipe_create_from_file(ctx, good_spv_path, 1, binds, 16, &pipe, &err) == TRIPI_VK_OK);
    assert(ms.live_pipes == 1 && pipe.n_bindings == 1 && pipe.push_const_bytes == 16u);

    tripi_vk_pipe_destroy(ctx, &pipe);
    tripi_vk_buf_destroy(ctx, &buf);
    tripi_vk_ctx_destroy(ctx);
    assert(ms.live_pipes == 0 && ms.live_bufs == 0 && ledger.vk_device_bytes == 0u);

    /* 5. Empty SPIR-V file and NULL-arg error propagation (zero abort) */
    char empty_spv_path[128];
    snprintf(empty_spv_path, sizeof(empty_spv_path), "/tmp/tripi_r8_empty_%d.spv", (int)getpid());
    write_temp_file(empty_spv_path, "", 0);
    uint32_t *words = NULL;
    size_t nbytes = 0;
    assert(tripi_vk_load_spv_file(empty_spv_path, &words, &nbytes, &err) == TRIPI_VK_ERR_SPV_INVALID);
    assert(words == NULL && nbytes == 0 && err.code == TRIPI_VK_ERR_SPV_INVALID && err.msg[0] != '\0');
    assert(tripi_vk_load_spv_file(NULL, &words, &nbytes, &err) == TRIPI_VK_ERR_INVALID_ARG);
    assert(err.code == TRIPI_VK_ERR_INVALID_ARG);
    unlink(empty_spv_path);

    unlink(bad_magic_path);
    unlink(unaligned_path);
    unlink(good_spv_path);
    printf("ok (3) shared Vulkan layer: zero-abort error propagation (NO_VULKAN, NO_DEVICE, OOM, SPV_IO/INVALID, PIPELINE) + ledger\n");
}

/* ============================================================================
 * 4. Zero Extra Threads, Exact Reduction Order & Affinity Restoration Tests
 * ============================================================================ */

static int read_proc_thread_count(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    int threads = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "Threads:", 8) == 0) {
            threads = atoi(line + 8);
            break;
        }
    }
    fclose(f);
    return threads;
}

/* On Linux, pthread_join() returns before kernel release_task() decrements
 * /proc/self/status Threads:; wait briefly for prior joined threads to reap. */
static int wait_proc_thread_count_stable(void) {
    int prev = read_proc_thread_count();
    if (prev <= 0) return prev;
    int stable = 0;
    for (int i = 0; i < 100 && stable < 3; i++) {
        usleep(1000);
        int cur = read_proc_thread_count();
        if (cur == prev) stable++;
        else { prev = cur; stable = 0; }
    }
    return prev;
}

static int wait_proc_thread_count_eq(int expected, int max_ms) {
    int cur = read_proc_thread_count();
    for (int i = 0; i < max_ms && cur != expected; i++) {
        usleep(1000);
        cur = read_proc_thread_count();
    }
    return cur;
}

typedef struct {
    TriPiExecutor *ex;
    const float   *vals;
    int            n;
    double         partials[TRIPI_EXEC_MAX_THREADS];
} ReduceOrderCtx;

static void reduce_order_fn(int tid, int nt, void *p) {
    ReduceOrderCtx *c = (ReduceOrderCtx *)p;
    int lo = 0, hi = 0;
    tripi_executor_split_range(c->ex, tid, nt, c->n, 1, &lo, &hi);
    double acc = 0.0;
    for (int i = lo; i < hi; i++) acc += (double)c->vals[i];
    c->partials[tid] = acc;
}

static void test_zero_extra_threads_and_reduction_order(void) {
    /* 1-thread executor spawns 0 worker threads */
    int t0 = wait_proc_thread_count_stable();
    TriPiExecutorConfig cfg1;
    tripi_executor_config_default(&cfg1);
    cfg1.n_threads = 1;
    TriPiExecutor *ex1 = tripi_executor_create(&cfg1);
    assert(ex1 != NULL);
    assert(tripi_executor_get_spawned_threads(ex1) == 1);
    if (t0 > 0) assert(read_proc_thread_count() == t0);
    tripi_executor_destroy(ex1);

    /* 4-thread executor spawns exactly 3 worker threads; scaling active threads spawns 0 extra */
    int t_before = wait_proc_thread_count_stable();
    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 4;
    cfg.spin_limit = 100;
    TriPiExecutor *ex = tripi_executor_create(&cfg);
    assert(ex != NULL);
    assert(tripi_executor_get_spawned_threads(ex) == 4);
    int t_steady = read_proc_thread_count();
    if (t_before > 0 && t_steady > 0) {
#if defined(__SANITIZE_THREAD__)
        /* TSan may lazily spawn 1 persistent background thread on pthread_create. */
        assert(t_steady >= t_before + 3 && t_steady <= t_before + 4);
#else
        assert(t_steady == t_before + 3);
#endif
    }

    /* Deterministic reduction order across phase thread scaling (4 -> 2 -> 1 -> 4) */
    const int N = 1024;
    float vals[1024];
    double ref_sum = 0.0;
    for (int i = 0; i < N; i++) {
        vals[i] = (float)(i + 1) * 0.25f;
        ref_sum += (double)vals[i];
    }

    const int phases[4] = { 4, 2, 1, 4 };
    for (int p = 0; p < 4; p++) {
        int want = phases[p];
        assert(tripi_executor_set_active_threads(ex, want) == want);
        if (t_steady > 0) {
            assert(read_proc_thread_count() == t_steady);
        }
        ReduceOrderCtx rc;
        memset(&rc, 0, sizeof(rc));
        rc.ex   = ex;
        rc.vals = vals;
        rc.n    = N;
        tripi_executor_dispatch(ex, reduce_order_fn, &rc);
        double got = 0.0;
        for (int tid = 0; tid < want; tid++) got += rc.partials[tid];
        assert(fabs(got - ref_sum) < 1e-6);
    }

    tripi_executor_destroy(ex);
    if (t_steady > 0) {
        assert(wait_proc_thread_count_eq(t_steady - 3, 250) == t_steady - 3);
    }
    printf("ok (4) zero extra threads across active-phase scaling + exact reduction order\n");
}

static void *non_owner_restore_fn(void *arg) {
    TriPiExecutor *ex = (TriPiExecutor *)arg;
    assert(tripi_executor_restore_caller_affinity(ex) == 0);
    return NULL;
}

static void noop_task_fn(int tid, int nt, void *p) {
    (void)tid; (void)nt; (void)p;
}

typedef struct {
    TriPiExecutor *ex;
    int            cpu_count;
} NonOwnerPinArg;

static void *non_owner_pin_restore_fn(void *arg) {
    NonOwnerPinArg *a = (NonOwnerPinArg *)arg;
    cpu_set_t my_orig;
    CPU_ZERO(&my_orig);
    assert(pthread_getaffinity_np(pthread_self(), sizeof(my_orig), &my_orig) == 0);
    /* Dispatch on a pin_caller=true executor pins this non-owner thread and saves its TLS mask */
    tripi_executor_dispatch(a->ex, noop_task_fn, NULL);
    /* Restore must bring back this thread's own original affinity mask (P1-5) */
    assert(tripi_executor_restore_caller_affinity(a->ex) == 0);
    cpu_set_t my_after;
    CPU_ZERO(&my_after);
    assert(pthread_getaffinity_np(pthread_self(), sizeof(my_after), &my_after) == 0);
    assert(CPU_EQUAL(&my_orig, &my_after));
    return NULL;
}

static void test_caller_affinity_restoration(void) {
    cpu_set_t orig_set;
    CPU_ZERO(&orig_set);
    if (pthread_getaffinity_np(pthread_self(), sizeof(orig_set), &orig_set) != 0) {
        printf("ok (5) caller affinity restoration (skipped: getaffinity unavailable)\n");
        return;
    }

    int first_cpu = -1;
    int cpu_count = 0;
    for (int c = 0; c < CPU_SETSIZE; c++) {
        if (CPU_ISSET(c, &orig_set)) {
            if (first_cpu < 0) first_cpu = c;
            cpu_count++;
        }
    }
    assert(first_cpu >= 0);

    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 2;
    cfg.pin_caller = false;
    TriPiExecutor *ex = tripi_executor_create(&cfg);
    assert(ex != NULL);

    /* Pin caller to first_cpu explicitly (simulating V2Pool / VPOOL caller pinning) */
    cpu_set_t pinned;
    CPU_ZERO(&pinned);
    CPU_SET(first_cpu, &pinned);
    assert(pthread_setaffinity_np(pthread_self(), sizeof(pinned), &pinned) == 0);

    /* Calling restore from a non-owner thread must be a safe no-op */
    pthread_t other;
    assert(pthread_create(&other, NULL, non_owner_restore_fn, ex) == 0);
    pthread_join(other, NULL);

    if (cpu_count > 1) {
        cpu_set_t still_pinned;
        CPU_ZERO(&still_pinned);
        assert(pthread_getaffinity_np(pthread_self(), sizeof(still_pinned), &still_pinned) == 0);
        assert(CPU_EQUAL(&pinned, &still_pinned));
    }

    /* Owner thread explicit restore brings back orig_set */
    assert(tripi_executor_restore_caller_affinity(ex) == 0);
    cpu_set_t after_restore;
    CPU_ZERO(&after_restore);
    assert(pthread_getaffinity_np(pthread_self(), sizeof(after_restore), &after_restore) == 0);
    assert(CPU_EQUAL(&orig_set, &after_restore));

    /* Pin again and verify tripi_executor_destroy also restores orig_set */
    assert(pthread_setaffinity_np(pthread_self(), sizeof(pinned), &pinned) == 0);
    tripi_executor_destroy(ex);
    cpu_set_t after_destroy;
    CPU_ZERO(&after_destroy);
    assert(pthread_getaffinity_np(pthread_self(), sizeof(after_destroy), &after_destroy) == 0);
    assert(CPU_EQUAL(&orig_set, &after_destroy));

    /* P1-5: Non-owner thread pinned by pin_caller=true restores its own TLS mask */
    int pin_cpus[2] = { first_cpu, first_cpu };
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 2;
    cfg.cpu_ids    = pin_cpus;
    cfg.pin_caller = true;
    TriPiExecutor *ex_pin = tripi_executor_create(&cfg);
    assert(ex_pin != NULL);
    NonOwnerPinArg npa = { ex_pin, cpu_count };
    pthread_t other2;
    assert(pthread_create(&other2, NULL, non_owner_pin_restore_fn, &npa) == 0);
    pthread_join(other2, NULL);
    tripi_executor_destroy(ex_pin);

    printf("ok (5) caller affinity restoration: owner-checked + per-thread TLS pin/restore + destroy\n");
}

/* ============================================================================
 * 5. Concurrent Multi-Caller Arena + WorkerScratch TSan Stress Test
 * ============================================================================ */

typedef struct {
    TriPiExecutor      *ex;
    TriPiWorkerScratch *ws;
    size_t              bytes_per_worker;
    int                 iters;
    _Atomic uint64_t   *checksum;
} MultiCallerArenaArg;

typedef struct {
    TriPiWorkerScratch *ws;
    size_t              bytes_per_worker;
    uint8_t             tag;
    _Atomic uint64_t   *checksum;
} ArenaRoundCtx;

static void arena_round_fn(int tid, int nt, void *p) {
    (void)nt;
    ArenaRoundCtx *c = (ArenaRoundCtx *)p;
    uint8_t *slice = (uint8_t *)tripi_worker_scratch_ptr(c->ws, tid);
    assert(slice != NULL);
    uint8_t v = (uint8_t)(c->tag + tid);
    memset(slice, v, c->bytes_per_worker);
    uint64_t acc = 0;
    for (size_t i = 0; i < c->bytes_per_worker; i++) acc += slice[i];
    atomic_fetch_add_explicit(c->checksum, acc, memory_order_relaxed);
}

static void *multi_caller_arena_main(void *arg) {
    MultiCallerArenaArg *a = (MultiCallerArenaArg *)arg;
    for (int i = 0; i < a->iters; i++) {
        ArenaRoundCtx rc = { a->ws, a->bytes_per_worker, (uint8_t)(i + 1), a->checksum };
        tripi_executor_dispatch(a->ex, arena_round_fn, &rc);
    }
    return NULL;
}

static void test_concurrent_arena_and_executor_tsan(void) {
    TriPiMemLedger ledger;
    memset(&ledger, 0, sizeof(ledger));

    TriPiArenaConfig acfg;
    memset(&acfg, 0, sizeof(acfg));
    acfg.capacity_bytes = 8192u;
    acfg.budget_bytes   = 8192u;
    acfg.category       = TRIPI_ARENA_CAT_ANON_SCRATCH;
    acfg.ledger         = &ledger;

    TriPiArena *arena = tripi_arena_create(&acfg);
    assert(arena != NULL);
    assert(ledger.host_anon_bytes == 8192u);

    TriPiWorkerScratch ws;
    assert(tripi_arena_alloc_worker_scratch(arena, 4, 256u, true, &ws) == 0);

    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads  = 4;
    ecfg.spin_limit = 64;
    TriPiExecutor *ex = tripi_executor_create(&ecfg);
    assert(ex != NULL);

    _Atomic uint64_t checksum;
    atomic_init(&checksum, 0u);
    MultiCallerArenaArg a1 = { ex, &ws, 256u, 30, &checksum };
    MultiCallerArenaArg a2 = { ex, &ws, 256u, 30, &checksum };
    pthread_t t1, t2;
    assert(pthread_create(&t1, NULL, multi_caller_arena_main, &a1) == 0);
    assert(pthread_create(&t2, NULL, multi_caller_arena_main, &a2) == 0);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    assert(atomic_load(&checksum) > 0u);

    tripi_executor_destroy(ex);
    tripi_arena_destroy(arena);
    assert(ledger.host_anon_bytes == 0u);
    printf("ok (6) concurrent multi-caller executor + disjoint worker scratch arena (TSan clean)\n");
}

static void simple_inc_task(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    _Atomic int *cnt = (_Atomic int *)ctx;
    atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed);
}

static void test_split_range_width_and_multi_executor_affinity(void) {
    /* 1. Exact once-coverage for tripi_executor_split_range across nt == active, nt == 1, and mismatched nt */
    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads  = 4;
    ecfg.spin_limit = 64;
    TriPiExecutor *ex = tripi_executor_create(&ecfg);
    assert(ex != NULL);
    const double wts[4] = { 1.0, 2.0, 1.5, 0.5 };
    assert(tripi_executor_set_weights(ex, wts, 4) == 0);

    const int widths[] = { 1, 2, 3, 4, 5 };
    const int totals[] = { 0, 1, 13, 137, 256 };
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        int nt = widths[wi];
        for (size_t ti = 0; ti < sizeof(totals) / sizeof(totals[0]); ti++) {
            int total = totals[ti];
            int prev_hi = 0;
            for (int tid = 0; tid < nt; tid++) {
                int lo = -1, hi = -1;
                tripi_executor_split_range(ex, tid, nt, total, 4, &lo, &hi);
                assert(lo == prev_hi);
                assert(lo <= hi && hi <= total);
                prev_hi = hi;
            }
            assert(prev_hi == total);
        }
    }
    tripi_executor_destroy(ex);

    /* 2. Two pin_caller executors on one thread save/restore nested affinity cleanly */
    cpu_set_t orig;
    CPU_ZERO(&orig);
    assert(pthread_getaffinity_np(pthread_self(), sizeof(orig), &orig) == 0);
    int c0 = -1, c1 = -1;
    for (int c = 0; c < CPU_SETSIZE; c++) {
        if (CPU_ISSET(c, &orig)) {
            if (c0 < 0) c0 = c;
            else if (c1 < 0) { c1 = c; break; }
        }
    }
    if (c0 >= 0 && c1 >= 0) {
        int cpus1[2] = { c0, c1 };
        int cpus2[2] = { c1, c0 };
        TriPiExecutorConfig cfg1, cfg2;
        tripi_executor_config_default(&cfg1);
        tripi_executor_config_default(&cfg2);
        cfg1.n_threads = 2; cfg1.cpu_ids = cpus1; cfg1.pin_caller = true; cfg1.spin_limit = 64;
        cfg2.n_threads = 2; cfg2.cpu_ids = cpus2; cfg2.pin_caller = true; cfg2.spin_limit = 64;
        TriPiExecutor *ex1 = tripi_executor_create(&cfg1);
        TriPiExecutor *ex2 = tripi_executor_create(&cfg2);
        assert(ex1 && ex2);
        _Atomic int cnt1 = 0, cnt2 = 0;
        tripi_executor_dispatch(ex1, simple_inc_task, &cnt1);
        tripi_executor_dispatch(ex2, simple_inc_task, &cnt2);
        assert(atomic_load(&cnt1) == 2 && atomic_load(&cnt2) == 2);
        assert(tripi_executor_restore_caller_affinity(ex2) == 0);
        cpu_set_t mid;
        CPU_ZERO(&mid);
        assert(pthread_getaffinity_np(pthread_self(), sizeof(mid), &mid) == 0);
        assert(CPU_ISSET(c0, &mid));
        assert(tripi_executor_restore_caller_affinity(ex1) == 0);
        cpu_set_t fin;
        CPU_ZERO(&fin);
        assert(pthread_getaffinity_np(pthread_self(), sizeof(fin), &fin) == 0);
        assert(CPU_EQUAL(&orig, &fin));
        tripi_executor_destroy(ex2);
        tripi_executor_destroy(ex1);
    }
    printf("ok (7) split_range exact once-coverage across widths + multi-executor nested affinity restore\n");
}

int main(void) {
    test_executor_core_and_telemetry();
    test_arena_aliasing_budget_and_worker_slices();
    test_vk_common_error_propagation();
    test_zero_extra_threads_and_reduction_order();
    test_caller_affinity_restoration();
    test_concurrent_arena_and_executor_tsan();
    test_split_range_width_and_multi_executor_affinity();
    printf("ALL PASS (r8_runtime_unit: 7/7 groups)\n");
    return 0;
}
