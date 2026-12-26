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
#include "tripi_math_neon.h"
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

    TriPiWorkerScratch ws1, ws2;
    assert(tripi_arena_alloc_worker_scratch(arena, 4, 256u, true, &ws1) == 0);
    assert(tripi_arena_alloc_worker_scratch(arena, 4, 256u, true, &ws2) == 0);

    TriPiExecutorConfig ecfg;
    tripi_executor_config_default(&ecfg);
    ecfg.n_threads  = 4;
    ecfg.spin_limit = 64;
    TriPiExecutor *ex = tripi_executor_create(&ecfg);
    assert(ex != NULL);

    _Atomic uint64_t checksum;
    atomic_init(&checksum, 0u);
    MultiCallerArenaArg a1 = { ex, &ws1, 256u, 30, &checksum };
    MultiCallerArenaArg a2 = { ex, &ws2, 256u, 30, &checksum };
    pthread_t t1, t2;
    assert(pthread_create(&t1, NULL, multi_caller_arena_main, &a1) == 0);
    assert(pthread_create(&t2, NULL, multi_caller_arena_main, &a2) == 0);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    assert(atomic_load(&checksum) > 0u);

    tripi_executor_destroy(ex);
    tripi_arena_destroy(arena);
    assert(ledger.host_anon_bytes == 0u);
    printf("ok (6) concurrent multi-caller shared executor + disjoint per-caller worker scratch (TSan clean)\n");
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

/* ============================================================================
 * 8. Two Concurrent Independent Executors (Zero Global Serialization)
 * ============================================================================ */

typedef struct {
    TriPiExecutor *ex;
    _Atomic int   *rendezvous;
    _Atomic int   *timed_out;
    float         *out;
    int            n;
    float          bias;
} DualExecTaskCtx;

static void dual_exec_task_fn(int tid, int nt, void *p) {
    DualExecTaskCtx *c = (DualExecTaskCtx *)p;
    if (tid == 0) {
        atomic_fetch_add_explicit(c->rendezvous, 1, memory_order_acq_rel);
        int spins = 0;
        while (atomic_load_explicit(c->rendezvous, memory_order_acquire) < 2) {
            if (++spins > 5000000) {
                atomic_store_explicit(c->timed_out, 1, memory_order_release);
                break;
            }
            sched_yield();
        }
    }
    int lo = 0, hi = 0;
    tripi_executor_split_range(c->ex, tid, nt, c->n, 1, &lo, &hi);
    for (int i = lo; i < hi; i++) {
        c->out[i] = (float)i * 0.5f + c->bias;
    }
}

typedef struct {
    DualExecTaskCtx task;
    int             rounds;
} DualExecThreadArg;

static void *dual_exec_thread_main(void *arg) {
    DualExecThreadArg *a = (DualExecThreadArg *)arg;
    for (int r = 0; r < a->rounds; r++) {
        tripi_executor_dispatch(a->task.ex, dual_exec_task_fn, &a->task);
    }
    return NULL;
}

static void test_two_independent_executors_parallel(void) {
    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 4;
    cfg.spin_limit = 64;
    TriPiExecutor *exA = tripi_executor_create(&cfg);
    TriPiExecutor *exB = tripi_executor_create(&cfg);
    assert(exA != NULL && exB != NULL);

    float outA[512], outB[512];
    memset(outA, 0, sizeof(outA));
    memset(outB, 0, sizeof(outB));

    _Atomic int rendezvous = 0;
    _Atomic int timed_out  = 0;
    DualExecThreadArg argA = {
        .task   = { exA, &rendezvous, &timed_out, outA, 512, 1.0f },
        .rounds = 1,
    };
    DualExecThreadArg argB = {
        .task   = { exB, &rendezvous, &timed_out, outB, 512, 2.0f },
        .rounds = 1,
    };

    pthread_t tA, tB;
    assert(pthread_create(&tA, NULL, dual_exec_thread_main, &argA) == 0);
    assert(pthread_create(&tB, NULL, dual_exec_thread_main, &argB) == 0);
    pthread_join(tA, NULL);
    pthread_join(tB, NULL);

    /* Both executors reached the rendezvous simultaneously without serialization */
    assert(atomic_load(&rendezvous) == 2);
    assert(atomic_load(&timed_out) == 0);
    for (int i = 0; i < 512; i++) {
        assert(fabsf(outA[i] - ((float)i * 0.5f + 1.0f)) < 1e-6f);
        assert(fabsf(outB[i] - ((float)i * 0.5f + 2.0f)) < 1e-6f);
    }

    /* Multi-round parallel stress on both independent executors */
    argA.rounds = 25;
    argB.rounds = 25;
    assert(pthread_create(&tA, NULL, dual_exec_thread_main, &argA) == 0);
    assert(pthread_create(&tB, NULL, dual_exec_thread_main, &argB) == 0);
    pthread_join(tA, NULL);
    pthread_join(tB, NULL);

    tripi_executor_destroy(exA);
    tripi_executor_destroy(exB);
    printf("ok (8) two independent TriPiExecutor instances run concurrently without global serialization\n");
}

/* ============================================================================
 * 9. Single Shared Work-Stealing Executor (Concurrent Callers + Parallel-For + Nested)
 * ============================================================================ */

typedef struct {
    int            *hits;
    _Atomic int    *workers_seen_mask;
    _Atomic int    *rendezvous;
    _Atomic int    *timed_out;
    int             total;
} SharedParallelJob;

static void shared_range_fn(int start, int end, int worker_tid, void *p) {
    SharedParallelJob *j = (SharedParallelJob *)p;
    if (worker_tid >= 0 && worker_tid < 16) {
        atomic_fetch_or_explicit(j->workers_seen_mask, (1 << worker_tid), memory_order_relaxed);
    }
    if (start == 0 && j->rendezvous) {
        atomic_fetch_add_explicit(j->rendezvous, 1, memory_order_acq_rel);
        int spins = 0;
        while (atomic_load_explicit(j->rendezvous, memory_order_acquire) < 2) {
            if (++spins > 5000000) {
                atomic_store_explicit(j->timed_out, 1, memory_order_release);
                break;
            }
            sched_yield();
        }
    }
    for (int i = start; i < end; i++) {
        j->hits[i] += 1;
    }
}

typedef struct {
    TriPiExecutor     *ex;
    SharedParallelJob *job;
    int                chunk;
    int                rounds;
} SharedParallelThreadArg;

static void *shared_parallel_thread_main(void *arg) {
    SharedParallelThreadArg *a = (SharedParallelThreadArg *)arg;
    for (int r = 0; r < a->rounds; r++) {
        tripi_executor_dispatch_parallel(a->ex, a->job->total, a->chunk, shared_range_fn, a->job);
    }
    return NULL;
}

typedef struct {
    TriPiExecutor *ex;
    _Atomic int    nested_count;
} NestedCtx;

static void nested_inner_fn(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    _Atomic int *cnt = (_Atomic int *)p;
    atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed);
}

static void nested_outer_fn(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    NestedCtx *nc = (NestedCtx *)p;
    tripi_executor_dispatch(nc->ex, nested_inner_fn, &nc->nested_count);
}

static void test_shared_executor_work_stealing_parallel(void) {
    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 4;
    cfg.spin_limit = 64;
    TriPiExecutor *ex = tripi_executor_create(&cfg);
    assert(ex != NULL);

    /* (a) Concurrent tripi_executor_dispatch() on ONE shared executor makes parallel progress */
    float outA[256], outB[256];
    _Atomic int rv_disp = 0;
    _Atomic int to_disp = 0;
    DualExecThreadArg dA = { .task = { ex, &rv_disp, &to_disp, outA, 256, 3.0f }, .rounds = 1 };
    DualExecThreadArg dB = { .task = { ex, &rv_disp, &to_disp, outB, 256, 7.0f }, .rounds = 1 };
    pthread_t t1, t2;
    assert(pthread_create(&t1, NULL, dual_exec_thread_main, &dA) == 0);
    assert(pthread_create(&t2, NULL, dual_exec_thread_main, &dB) == 0);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    assert(atomic_load(&rv_disp) == 2 && atomic_load(&to_disp) == 0);
    for (int i = 0; i < 256; i++) {
        assert(fabsf(outA[i] - ((float)i * 0.5f + 3.0f)) < 1e-6f);
        assert(fabsf(outB[i] - ((float)i * 0.5f + 7.0f)) < 1e-6f);
    }

    /* (b) Concurrent tripi_executor_dispatch_parallel() work-stealing across two jobs */
    enum { PAR_N = 1024 };
    int hitsA[PAR_N], hitsB[PAR_N];
    memset(hitsA, 0, sizeof(hitsA));
    memset(hitsB, 0, sizeof(hitsB));
    _Atomic int maskA = 0, maskB = 0;
    _Atomic int rv_par = 0, to_par = 0;
    SharedParallelJob jobA = { hitsA, &maskA, &rv_par, &to_par, PAR_N };
    SharedParallelJob jobB = { hitsB, &maskB, &rv_par, &to_par, PAR_N };
    SharedParallelThreadArg pA = { ex, &jobA, 16, 1 };
    SharedParallelThreadArg pB = { ex, &jobB, 16, 1 };
    assert(pthread_create(&t1, NULL, shared_parallel_thread_main, &pA) == 0);
    assert(pthread_create(&t2, NULL, shared_parallel_thread_main, &pB) == 0);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    assert(atomic_load(&rv_par) == 2 && atomic_load(&to_par) == 0);
    for (int i = 0; i < PAR_N; i++) {
        assert(hitsA[i] == 1 && hitsB[i] == 1);
    }

    /* Multi-round work-stealing stress (TSan clean) */
    jobA.rendezvous = NULL;
    jobB.rendezvous = NULL;
    pA.rounds = 15;
    pB.rounds = 15;
    assert(pthread_create(&t1, NULL, shared_parallel_thread_main, &pA) == 0);
    assert(pthread_create(&t2, NULL, shared_parallel_thread_main, &pB) == 0);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    for (int i = 0; i < PAR_N; i++) {
        assert(hitsA[i] == 16 && hitsB[i] == 16);
    }

    /* (c) Nested dispatch inside worker callbacks never deadlocks */
    NestedCtx nc;
    nc.ex = ex;
    atomic_init(&nc.nested_count, 0);
    tripi_executor_dispatch(ex, nested_outer_fn, &nc);
    assert(atomic_load(&nc.nested_count) == 16); /* 4 outer x 4 inner */

    tripi_executor_destroy(ex);
    printf("ok (9) shared work-stealing executor: concurrent dispatch, parallel-for stealing, nested dispatch\n");
}

typedef struct {
    int            *hits;
    uint64_t       *per_worker_sum; /* sized strictly to active_limit */
    int             active_limit;
    _Atomic int     oob_tid_seen;
    _Atomic int     tid_mask;
} ActiveBoundRangeCtx;

static void active_bound_range_fn(int start, int end, int worker_tid, void *p) {
    ActiveBoundRangeCtx *c = (ActiveBoundRangeCtx *)p;
    if (worker_tid < 0 || worker_tid >= c->active_limit) {
        atomic_fetch_add_explicit(&c->oob_tid_seen, 1, memory_order_relaxed);
        return;
    }
    atomic_fetch_or_explicit(&c->tid_mask, (1 << worker_tid), memory_order_relaxed);
    uint64_t local = 0u;
    for (int i = start; i < end; i++) {
        c->hits[i] += 1;
        local += (uint64_t)(i + 1);
    }
    /* Non-atomic per-worker accumulator: safe ONLY if each worker_tid < active_limit and exclusive.
     * Note: caller thread uses worker_tid=0 and workers use distinct 1..active_limit-1. */
    c->per_worker_sum[worker_tid] += local;
}

static void test_parallel_active_threads_tid_bound(void) {
    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 6;
    cfg.spin_limit = 32;
    TriPiExecutor *ex = tripi_executor_create(&cfg);
    assert(ex != NULL);

    enum { N = 4096 };
    int hits[N];
    const uint64_t expected_sum = (uint64_t)N * (uint64_t)(N + 1) / 2ULL;
    const int active_seq[] = { 2, 3, 1, 4, 2, 6 };

    for (size_t si = 0; si < sizeof(active_seq) / sizeof(active_seq[0]); si++) {
        int act = active_seq[si];
        assert(tripi_executor_set_active_threads(ex, act) == act);
        tripi_executor_reset_stats(ex);

        uint64_t *per_worker = (uint64_t *)calloc((size_t)act, sizeof(uint64_t));
        assert(per_worker != NULL);

        for (int round = 0; round < 20; round++) {
            memset(hits, 0, sizeof(hits));
            memset(per_worker, 0, (size_t)act * sizeof(uint64_t));
            ActiveBoundRangeCtx ctx;
            ctx.hits           = hits;
            ctx.per_worker_sum = per_worker;
            ctx.active_limit   = act;
            atomic_init(&ctx.oob_tid_seen, 0);
            atomic_init(&ctx.tid_mask, 0);

            tripi_executor_dispatch_parallel(ex, N, 16, active_bound_range_fn, &ctx);

            assert(atomic_load(&ctx.oob_tid_seen) == 0);
            int mask = atomic_load(&ctx.tid_mask);
            int allowed = (1 << act) - 1;
            assert((mask & ~allowed) == 0);
            uint64_t got_sum = 0u;
            for (int w = 0; w < act; w++) got_sum += per_worker[w];
            assert(got_sum == expected_sum);
            for (int i = 0; i < N; i++) assert(hits[i] == 1);
        }

        TriPiExecutorStats st;
        tripi_executor_get_stats(ex, &st);
        for (int w = act; w < 6; w++) {
            assert(st.worker_busy_ns[w] == 0u);
        }
        free(per_worker);
    }

    tripi_executor_destroy(ex);
    printf("ok (9b) dispatch_parallel enforces worker_tid < active_threads (S2-F2)\n");
}

/* ============================================================================
 * 10. 64 Sequential & 16 Simultaneous Executors Affinity Restoration (No TLS Cap)
 * ============================================================================ */

static void test_64_executors_affinity_and_guard(void) {
    cpu_set_t orig;
    CPU_ZERO(&orig);
    if (pthread_getaffinity_np(pthread_self(), sizeof(orig), &orig) != 0) {
        printf("ok (10) 64-executor affinity restoration (skipped: getaffinity unavailable)\n");
        return;
    }

    int avail[2] = { -1, -1 };
    int n_avail = 0;
    for (int c = 0; c < CPU_SETSIZE && n_avail < 2; c++) {
        if (CPU_ISSET(c, &orig)) avail[n_avail++] = c;
    }
    assert(n_avail >= 1);

    /* (a) 64 sequential create -> pin_caller dispatch -> destroy cycles on one thread */
    for (int iter = 0; iter < 64; iter++) {
        int c_pin = avail[iter % n_avail];
        int cpus[2] = { c_pin, avail[(iter + 1) % n_avail] };
        TriPiExecutorConfig cfg;
        tripi_executor_config_default(&cfg);
        cfg.n_threads  = 2;
        cfg.cpu_ids    = cpus;
        cfg.pin_caller = true;
        cfg.spin_limit = 32;
        TriPiExecutor *ex = tripi_executor_create(&cfg);
        assert(ex != NULL);
        _Atomic int cnt = 0;
        tripi_executor_dispatch(ex, simple_inc_task, &cnt);
        assert(atomic_load(&cnt) == 2);
        tripi_executor_destroy(ex);

        cpu_set_t after;
        CPU_ZERO(&after);
        assert(pthread_getaffinity_np(pthread_self(), sizeof(after), &after) == 0);
        assert(CPU_EQUAL(&orig, &after));
    }

    /* (b) 16 simultaneous pin_caller executors (> old 8-slot TLS limit) nested restore */
    TriPiExecutor *sim[16];
    for (int i = 0; i < 16; i++) {
        int cpus[2] = { avail[i % n_avail], avail[(i + 1) % n_avail] };
        TriPiExecutorConfig cfg;
        tripi_executor_config_default(&cfg);
        cfg.n_threads  = 2;
        cfg.cpu_ids    = cpus;
        cfg.pin_caller = true;
        cfg.spin_limit = 32;
        sim[i] = tripi_executor_create(&cfg);
        assert(sim[i] != NULL);
        _Atomic int cnt = 0;
        tripi_executor_dispatch(sim[i], simple_inc_task, &cnt);
        assert(atomic_load(&cnt) == 2);
    }
    for (int i = 15; i >= 0; i--) {
        assert(tripi_executor_restore_caller_affinity(sim[i]) == 0);
    }
    cpu_set_t after_sim;
    CPU_ZERO(&after_sim);
    assert(pthread_getaffinity_np(pthread_self(), sizeof(after_sim), &after_sim) == 0);
    assert(CPU_EQUAL(&orig, &after_sim));
    for (int i = 0; i < 16; i++) tripi_executor_destroy(sim[i]);

    /* (c) Explicit TriPiExecAffGuard nested scope enter/leave */
    TriPiExecAffGuard g1, g2;
    assert(tripi_executor_aff_guard_enter(avail[0], &g1) == 0);
    assert(tripi_executor_aff_guard_enter(avail[n_avail - 1], &g2) == 0);
    assert(tripi_executor_aff_guard_leave(&g2) == 0);
    assert(tripi_executor_aff_guard_leave(&g1) == 0);
    cpu_set_t after_g;
    CPU_ZERO(&after_g);
    assert(pthread_getaffinity_np(pthread_self(), sizeof(after_g), &after_g) == 0);
    assert(CPU_EQUAL(&orig, &after_g));

    printf("ok (10) 64 sequential + 16 simultaneous executors + TriPiExecAffGuard restore affinity with zero leaks\n");
}

/* ============================================================================
 * 11. Shared NEON/Scalar Math Parity (tripi_math_neon.h)
 * ============================================================================ */

static void test_math_neon_parity(void) {
    /* 1. fast_exp_f32 parity vs expf across [-85, 85] + edge values */
    float max_rel = 0.0f;
    for (int i = 0; i <= 1700; i++) {
        float x = -85.0f + (float)i * 0.1f;
        float got = tripi_fast_exp_f32(x);
        float ref = expf(x);
        float rel = fabsf(got - ref) / (ref > 1e-37f ? ref : 1e-37f);
        if (rel > max_rel) max_rel = rel;
        assert(rel < 5e-7f);
    }
    assert(fabsf(tripi_fast_exp_f32(0.0f) - 1.0f) < 1e-6f);
    assert(tripi_fast_exp_f32(-1000.0f) == 0.0f);
    assert(isfinite(tripi_fast_exp_f32(1000.0f)) && tripi_fast_exp_f32(1000.0f) > 1e37f);
    assert(isnan(tripi_fast_exp_f32(NAN)));
    for (int i = -100; i <= 100; i++) {
        float x = (float)i * 0.1f;
        float ref_silu = x / (1.0f + expf(-x));
        float ref_sig  = 1.0f / (1.0f + expf(-x));
        assert(fabsf(tripi_silu_f32(x) - ref_silu) < 2e-6f);
        assert(fabsf(tripi_sigmoid_f32(x) - ref_sig) < 1e-6f);
    }
#if TRIPI_MATH_HAS_NEON
    {
        float in4[4] = { -12.5f, -0.37f, 0.0f, 11.25f };
        float out4[4];
        vst1q_f32(out4, tripi_fast_exp_f32x4(vld1q_f32(in4)));
        for (int k = 0; k < 4; k++) {
            float ref = expf(in4[k]);
            assert(fabsf(out4[k] - ref) / ref < 5e-7f);
        }
    }
#endif

    /* 2. RMSNorm (out-of-place, in-place, NULL weight, BF16 weight) across odd & vector lengths */
    const size_t dims[] = { 1, 3, 4, 7, 8, 15, 64, 129, 256 };
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
        const size_t n = dims[di];
        float x[256], w[256], y[256], y_ip[256], y_nw[256], y_bf[256];
        uint16_t w_bf[256];
        double ss = 0.0;
        for (size_t i = 0; i < n; i++) {
            x[i] = sinf((float)i * 0.37f + 0.1f) * 2.5f;
            w[i] = 0.5f + 0.5f * cosf((float)i * 0.21f);
            uint32_t u = 0;
            memcpy(&u, &w[i], sizeof(u));
            w_bf[i] = (uint16_t)(u >> 16);
            y_ip[i] = x[i];
            ss += (double)x[i] * (double)x[i];
        }
        const float eps = 1e-5f;
        const double inv_ref = 1.0 / sqrt(ss / (double)n + (double)eps);

        tripi_rmsnorm_f32(y, x, w, n, eps);
        tripi_rmsnorm_f32_inplace(y_ip, w, n, eps);
        tripi_rmsnorm_f32(y_nw, x, NULL, n, eps);
        tripi_rmsnorm_f32_bf16w(y_bf, x, w_bf, n, eps);

        for (size_t i = 0; i < n; i++) {
            float ref_w  = (float)((double)x[i] * inv_ref * (double)w[i]);
            float ref_nw = (float)((double)x[i] * inv_ref);
            float ref_bf = (float)((double)x[i] * inv_ref * (double)tripi_bf16_bits_to_f32(w_bf[i]));
            assert(fabsf(y[i] - ref_w) < 1e-5f);
            assert(fabsf(y_ip[i] - ref_w) < 1e-5f);
            assert(fabsf(y_nw[i] - ref_nw) < 1e-5f);
            assert(fabsf(y_bf[i] - ref_bf) < 1e-5f);
        }
    }

    /* 3. RoPE (Interleaved + NeoX, full & partial rot_dim) vs FP64 reference */
    const size_t n_heads = 3, head_dim = 128, rot_dim = 84, max_pos = 8;
    float cos_tbl[8 * 42], sin_tbl[8 * 42];
    tripi_rope_precompute_f32(cos_tbl, sin_tbl, max_pos, rot_dim, 10000.0);

    float v_inter[3 * 128], v_neox[3 * 128], orig_v[3 * 128];
    for (size_t i = 0; i < n_heads * head_dim; i++) {
        orig_v[i] = cosf((float)i * 0.13f - 0.4f);
    }
    memcpy(v_inter, orig_v, sizeof(orig_v));
    memcpy(v_neox,  orig_v, sizeof(orig_v));

    const size_t pos = 5;
    const float *crow = cos_tbl + pos * (rot_dim / 2u);
    const float *srow = sin_tbl + pos * (rot_dim / 2u);
    tripi_rope_f32(v_inter, n_heads, head_dim, rot_dim, crow, srow, TRIPI_ROPE_INTERLEAVED);
    tripi_rope_f32(v_neox,  n_heads, head_dim, rot_dim, crow, srow, TRIPI_ROPE_NEOX);

    const size_t half = rot_dim / 2u;
    for (size_t h = 0; h < n_heads; h++) {
        const float *src = orig_v + h * head_dim;
        const float *gi  = v_inter + h * head_dim;
        const float *gn  = v_neox  + h * head_dim;
        for (size_t i = 0; i < half; i++) {
            double freq = 1.0 / pow(10000.0, (double)(2u * i) / (double)rot_dim);
            double ang  = (double)pos * freq;
            double c = cos(ang), s = sin(ang);
            /* Interleaved check */
            double ix0 = src[2u * i], ix1 = src[2u * i + 1u];
            assert(fabsf(gi[2u * i]      - (float)(ix0 * c - ix1 * s)) < 1e-5f);
            assert(fabsf(gi[2u * i + 1u] - (float)(ix0 * s + ix1 * c)) < 1e-5f);
            /* NeoX check */
            double nx0 = src[i], nx1 = src[i + half];
            assert(fabsf(gn[i]        - (float)(nx0 * c - nx1 * s)) < 1e-5f);
            assert(fabsf(gn[i + half] - (float)(nx1 * c + nx0 * s)) < 1e-5f);
        }
        /* Partial RoPE must leave tail [rot_dim..head_dim) bit-identical */
        for (size_t i = rot_dim; i < head_dim; i++) {
            assert(gi[i] == src[i]);
            assert(gn[i] == src[i]);
        }
    }
    printf("ok (11) tripi_math_neon.h parity: fast_exp (max_rel=%.2e), RMSNorm (f32/inplace/bf16w), RoPE (interleaved/NeoX/partial)\n",
           (double)max_rel);
}

/* ============================================================================
 * 12. C5: Consistent Per-Dispatch Partition Snapshot Under Concurrent Mutation
 * ============================================================================ */

typedef struct {
    TriPiExecutor *ex;
    _Atomic int    stop;
} C5MutatorArg;

static void *c5_mutator_thread(void *arg) {
    C5MutatorArg *a = (C5MutatorArg *)arg;
    const double w_a[4] = { 10.0, 1.0, 1.0, 1.0 };
    const double w_b[4] = { 1.0, 1.0, 1.0, 10.0 };
    const double w_c[4] = { 3.0, 5.0, 2.0, 4.0 };
    int iter = 0;
    while (!atomic_load_explicit(&a->stop, memory_order_acquire)) {
        const double *w = (iter % 3 == 0) ? w_a : ((iter % 3 == 1) ? w_b : w_c);
        assert(tripi_executor_set_weights(a->ex, w, 4) == 0);
        int nt = 2 + (iter % 3); /* cycles 2, 3, 4 */
        int got = tripi_executor_set_active_threads(a->ex, nt);
        assert(got >= 2 && got <= 4);
        iter++;
    }
    return NULL;
}

typedef struct {
    TriPiExecutor *ex;
    int            total;
    int            align;
    int            lo[TRIPI_EXEC_MAX_THREADS];
    int            hi[TRIPI_EXEC_MAX_THREADS];
    int            seen_nt[TRIPI_EXEC_MAX_THREADS];
    _Atomic int    ran_count;
} C5DispatchCtx;

static void c5_split_verify_fn(int tid, int nt, void *p) {
    C5DispatchCtx *c = (C5DispatchCtx *)p;
    assert(tid >= 0 && tid < nt && nt <= TRIPI_EXEC_MAX_THREADS);
    int lo = -1, hi = -1;
    tripi_executor_split_range(c->ex, tid, nt, c->total, c->align, &lo, &hi);
    c->lo[tid] = lo;
    c->hi[tid] = hi;
    c->seen_nt[tid] = nt;
    atomic_fetch_add_explicit(&c->ran_count, 1, memory_order_relaxed);
}

typedef struct {
    TriPiExecutor *ex;
    int            total;
    int            align;
    _Atomic int    bad_splits;
} C5ParCtx;

static void c5_par_item_fn(int start, int end, int worker_tid, void *p) {
    C5ParCtx *c = (C5ParCtx *)p;
    int lo = -1, hi = -1;
    tripi_executor_split_range(c->ex, worker_tid, 4, c->total, c->align, &lo, &hi);
    if (start < 0 || end < start || worker_tid < 0 || worker_tid >= 4 ||
        lo < 0 || hi < lo || hi > c->total) {
        atomic_fetch_add_explicit(&c->bad_splits, 1, memory_order_relaxed);
    }
}

static void test_c5_executor_consistent_partition_snapshot(void) {
    const double init_w[4] = { 10.0, 1.0, 1.0, 1.0 };
    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = 4;
    cfg.weights    = init_w;
    cfg.spin_limit = 32;
    cfg.pin_caller = false;

    TriPiExecutor *ex = tripi_executor_create(&cfg);
    assert(ex != NULL);

    C5MutatorArg marg = { .ex = ex };
    atomic_init(&marg.stop, 0);
    pthread_t mth;
    assert(pthread_create(&mth, NULL, c5_mutator_thread, &marg) == 0);

    for (int round = 0; round < 350; round++) {
        C5DispatchCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.ex    = ex;
        ctx.total = 997 + (round % 17);
        ctx.align = (round & 1) ? 8 : 1;
        atomic_init(&ctx.ran_count, 0);

        tripi_executor_dispatch(ex, c5_split_verify_fn, &ctx);

        int nt = ctx.seen_nt[0];
        assert(nt >= 2 && nt <= 4);
        assert(atomic_load(&ctx.ran_count) == nt);
        /* Every sibling worker in one dispatch MUST partition [0, total) with 0 gaps & 0 overlaps! */
        assert(ctx.lo[0] == 0);
        for (int t = 0; t < nt; t++) {
            assert(ctx.seen_nt[t] == nt);
            assert(ctx.lo[t] >= 0 && ctx.hi[t] >= ctx.lo[t] && ctx.hi[t] <= ctx.total);
            if (t > 0) assert(ctx.lo[t] == ctx.hi[t - 1]);
        }
        assert(ctx.hi[nt - 1] == ctx.total);
    }

    C5ParCtx pctx = { .ex = ex, .total = 512, .align = 4 };
    atomic_init(&pctx.bad_splits, 0);
    for (int round = 0; round < 100; round++) {
        tripi_executor_dispatch_parallel(ex, 16, 1, c5_par_item_fn, &pctx);
    }
    assert(atomic_load(&pctx.bad_splits) == 0);

    atomic_store_explicit(&marg.stop, 1, memory_order_release);
    pthread_join(mth, NULL);
    tripi_executor_destroy(ex);
    printf("ok (12) C5 executor consistent per-dispatch partition snapshot under concurrent weight/thread mutation\n");
}

#include "test_vk_ctx_cases.inc"

int main(void) {
    test_executor_core_and_telemetry();
    test_arena_aliasing_budget_and_worker_slices();
    test_vk_common_error_propagation();
    test_zero_extra_threads_and_reduction_order();
    test_caller_affinity_restoration();
    test_concurrent_arena_and_executor_tsan();
    test_split_range_width_and_multi_executor_affinity();
    test_two_independent_executors_parallel();
    test_shared_executor_work_stealing_parallel();
    test_parallel_active_threads_tid_bound();
    test_64_executors_affinity_and_guard();
    test_math_neon_parity();
    test_c5_executor_consistent_partition_snapshot();
    test_vk_ctx_cases_all();
    printf("ALL PASS (r8_runtime_unit: 12/12 groups + 4/4 vk_ctx groups)\n");
    return 0;
}
