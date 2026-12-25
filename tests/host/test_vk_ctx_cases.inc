/*
 * tests/host/test_vk_ctx_cases.inc - Self-contained host unit tests for explicit
 * TriPiVkContext handle lifecycle, per-context queue_mu serialization, timeout/error
 * quarantine latching, buffer/pipeline/command cleanup, and injectable fault paths.
 *
 * Ready for inclusion in tests/host/test_r8_runtime.c (call test_vk_ctx_cases_all()).
 * Requires: <assert.h>, <pthread.h>, <sched.h>, <stdatomic.h>, <stdbool.h>, <stdint.h>,
 *           <stdio.h>, <stdlib.h>, <string.h>, <unistd.h>, and "tripi_vk_common.h".
 */
#ifndef TRIPI_TEST_VK_CTX_CASES_INC
#define TRIPI_TEST_VK_CTX_CASES_INC

#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_vk_common.h"

#define VKCTX_TEST_MAX_ALLOCS 64

typedef struct {
    bool             fail_init;
    bool             fail_alloc_buf;
    bool             fail_alloc_cmd;
    bool             fail_pipe;
    _Atomic int      fail_submit_after;  /* >=0: fail when submit_calls >= value; -1 = never */
    TriPiVkStatus    fail_submit_status;
    int32_t          fail_submit_vk_res;
    const char      *fail_submit_msg;

    /* Serialization & concurrency telemetry (checked under TSan) */
    _Atomic int      inflight_submits;
    _Atomic int      max_concurrent_submits;
    uint64_t         non_atomic_submit_seq; /* TSan flags any race if queue_mu is bypassed! */
    _Atomic int      submit_ok_count;
    _Atomic int      submit_fail_count;

    /* Resource lifecycle counters */
    _Atomic int      init_calls;
    _Atomic int      destroy_dev_calls;
    _Atomic int      alloc_buf_calls;
    _Atomic int      free_buf_calls;
    _Atomic int      create_pipe_calls;
    _Atomic int      destroy_pipe_calls;
    _Atomic int      alloc_cmd_calls;
    _Atomic int      free_cmd_calls;

    /* Backing allocation tracker so quarantined tests remain 0-leak under LSan */
    pthread_mutex_t  track_mu;
    void            *tracked_bufs[VKCTX_TEST_MAX_ALLOCS];
    bool             tracked_buf_freed[VKCTX_TEST_MAX_ALLOCS];
    int              n_tracked_bufs;
    void            *tracked_cmds[VKCTX_TEST_MAX_ALLOCS];
    bool             tracked_cmd_freed[VKCTX_TEST_MAX_ALLOCS];
    int              n_tracked_cmds;
} VkCtxTestMock;

static void vkctx_test_mock_init(VkCtxTestMock *m) {
    memset(m, 0, sizeof(*m));
    pthread_mutex_init(&m->track_mu, NULL);
    atomic_init(&m->fail_submit_after, -1);
    m->fail_submit_status = TRIPI_VK_ERR_TIMEOUT;
    m->fail_submit_vk_res = 2; /* VK_TIMEOUT */
    m->fail_submit_msg    = "mock: fence timeout";
}

static void vkctx_test_mock_cleanup(VkCtxTestMock *m) {
    pthread_mutex_lock(&m->track_mu);
    for (int i = 0; i < m->n_tracked_bufs; i++) {
        if (!m->tracked_buf_freed[i] && m->tracked_bufs[i]) {
            free(m->tracked_bufs[i]);
            m->tracked_bufs[i] = NULL;
            m->tracked_buf_freed[i] = true;
        }
    }
    for (int i = 0; i < m->n_tracked_cmds; i++) {
        if (!m->tracked_cmd_freed[i] && m->tracked_cmds[i]) {
            free(m->tracked_cmds[i]);
            m->tracked_cmds[i] = NULL;
            m->tracked_cmd_freed[i] = true;
        }
    }
    pthread_mutex_unlock(&m->track_mu);
    pthread_mutex_destroy(&m->track_mu);
}

static TriPiVkStatus vkctx_test_init_dev(void *user, bool prefer_igpu,
                                         TriPiVkDeviceInfo *out_info,
                                         void **out_dev, TriPiVkError *err) {
    VkCtxTestMock *m = (VkCtxTestMock *)user;
    atomic_fetch_add_explicit(&m->init_calls, 1, memory_order_relaxed);
    if (m->fail_init) {
        if (err) {
            err->code = TRIPI_VK_ERR_NO_DEVICE;
            snprintf(err->msg, sizeof(err->msg), "mock: init failed");
        }
        return TRIPI_VK_ERR_NO_DEVICE;
    }
    memset(out_info, 0, sizeof(*out_info));
    snprintf(out_info->device_name, sizeof(out_info->device_name), "Mock-Valhall-Ctx");
    out_info->api_version = (1u << 22) | (3u << 12);
    out_info->subgroup_size = 16u;
    out_info->coherent_heap_bytes = 16ull << 30;
    out_info->prefer_integrated = prefer_igpu;
    *out_dev = m;
    return TRIPI_VK_OK;
}

static void vkctx_test_destroy_dev(void *user, void *dev) {
    (void)dev;
    VkCtxTestMock *m = (VkCtxTestMock *)user;
    atomic_fetch_add_explicit(&m->destroy_dev_calls, 1, memory_order_relaxed);
}

static TriPiVkStatus vkctx_test_alloc_buf(void *user, void *dev, size_t sz,
                                          TriPiVkBuffer *out_buf, TriPiVkError *err) {
    (void)dev;
    VkCtxTestMock *m = (VkCtxTestMock *)user;
    atomic_fetch_add_explicit(&m->alloc_buf_calls, 1, memory_order_relaxed);
    if (m->fail_alloc_buf) {
        if (err) {
            err->code = TRIPI_VK_ERR_OOM;
            err->vk_result = -2;
            snprintf(err->msg, sizeof(err->msg), "mock: OOM");
        }
        return TRIPI_VK_ERR_OOM;
    }
    void *p = calloc(1, sz);
    if (!p) return TRIPI_VK_ERR_OOM;
    pthread_mutex_lock(&m->track_mu);
    assert(m->n_tracked_bufs < VKCTX_TEST_MAX_ALLOCS);
    m->tracked_bufs[m->n_tracked_bufs] = p;
    m->tracked_buf_freed[m->n_tracked_bufs] = false;
    m->n_tracked_bufs++;
    pthread_mutex_unlock(&m->track_mu);

    out_buf->handle_buf  = p;
    out_buf->handle_mem  = p;
    out_buf->mapped      = p;
    out_buf->size_bytes  = sz;
    out_buf->alloc_bytes = (sz + 63u) & ~(size_t)63u;
    return TRIPI_VK_OK;
}

static void vkctx_test_free_buf(void *user, void *dev, TriPiVkBuffer *buf) {
    (void)dev;
    VkCtxTestMock *m = (VkCtxTestMock *)user;
    atomic_fetch_add_explicit(&m->free_buf_calls, 1, memory_order_relaxed);
    if (!buf || !buf->mapped) return;
    pthread_mutex_lock(&m->track_mu);
    for (int i = 0; i < m->n_tracked_bufs; i++) {
        if (m->tracked_bufs[i] == buf->mapped && !m->tracked_buf_freed[i]) {
            free(m->tracked_bufs[i]);
            m->tracked_bufs[i] = NULL;
            m->tracked_buf_freed[i] = true;
            break;
        }
    }
    pthread_mutex_unlock(&m->track_mu);
}

static TriPiVkStatus vkctx_test_create_pipe(void *user, void *dev,
                                            const uint32_t *spv, size_t spv_bytes,
                                            int n_bindings, const TriPiVkBuffer *const *bindings,
                                            uint32_t pc_bytes, TriPiVkPipeline *out_pipe,
                                            TriPiVkError *err) {
    (void)dev; (void)spv; (void)spv_bytes; (void)n_bindings; (void)bindings; (void)pc_bytes;
    VkCtxTestMock *m = (VkCtxTestMock *)user;
    atomic_fetch_add_explicit(&m->create_pipe_calls, 1, memory_order_relaxed);
    if (m->fail_pipe) {
        if (err) {
            err->code = TRIPI_VK_ERR_PIPELINE;
            snprintf(err->msg, sizeof(err->msg), "mock: pipeline fail");
        }
        return TRIPI_VK_ERR_PIPELINE;
    }
    out_pipe->handle_dsl  = (void *)(uintptr_t)0x101u;
    out_pipe->handle_pl   = (void *)(uintptr_t)0x102u;
    out_pipe->handle_sm   = (void *)(uintptr_t)0x103u;
    out_pipe->handle_pipe = (void *)(uintptr_t)0x104u;
    out_pipe->handle_ds   = (void *)(uintptr_t)0x105u;
    return TRIPI_VK_OK;
}

static void vkctx_test_destroy_pipe(void *user, void *dev, TriPiVkPipeline *pipe) {
    (void)dev; (void)pipe;
    VkCtxTestMock *m = (VkCtxTestMock *)user;
    atomic_fetch_add_explicit(&m->destroy_pipe_calls, 1, memory_order_relaxed);
}

static TriPiVkStatus vkctx_test_alloc_cmd(void *user, void *dev, void **out_cmd, TriPiVkError *err) {
    (void)dev;
    VkCtxTestMock *m = (VkCtxTestMock *)user;
    atomic_fetch_add_explicit(&m->alloc_cmd_calls, 1, memory_order_relaxed);
    if (m->fail_alloc_cmd) {
        if (err) {
            err->code = TRIPI_VK_ERR_OOM;
            snprintf(err->msg, sizeof(err->msg), "mock: cmd alloc OOM");
        }
        return TRIPI_VK_ERR_OOM;
    }
    int *cmd = (int *)calloc(1, sizeof(int));
    if (!cmd) return TRIPI_VK_ERR_OOM;
    *cmd = 42;
    pthread_mutex_lock(&m->track_mu);
    assert(m->n_tracked_cmds < VKCTX_TEST_MAX_ALLOCS);
    m->tracked_cmds[m->n_tracked_cmds] = cmd;
    m->tracked_cmd_freed[m->n_tracked_cmds] = false;
    m->n_tracked_cmds++;
    pthread_mutex_unlock(&m->track_mu);
    *out_cmd = cmd;
    return TRIPI_VK_OK;
}

static void vkctx_test_free_cmd(void *user, void *dev, void *cmd) {
    (void)dev;
    VkCtxTestMock *m = (VkCtxTestMock *)user;
    atomic_fetch_add_explicit(&m->free_cmd_calls, 1, memory_order_relaxed);
    if (!cmd) return;
    pthread_mutex_lock(&m->track_mu);
    for (int i = 0; i < m->n_tracked_cmds; i++) {
        if (m->tracked_cmds[i] == cmd && !m->tracked_cmd_freed[i]) {
            free(m->tracked_cmds[i]);
            m->tracked_cmds[i] = NULL;
            m->tracked_cmd_freed[i] = true;
            break;
        }
    }
    pthread_mutex_unlock(&m->track_mu);
}

static TriPiVkStatus vkctx_test_submit_wait(void *user, void *dev, void *cmd,
                                            uint64_t timeout_ns, TriPiVkError *err) {
    (void)dev; (void)timeout_ns;
    VkCtxTestMock *m = (VkCtxTestMock *)user;
    assert(cmd != NULL);

    /* Verify strict queue_mu mutual exclusion: inflight MUST remain 1 and non-atomic increment
     * MUST stay race-free under ThreadSanitizer. */
    int cur = atomic_fetch_add_explicit(&m->inflight_submits, 1, memory_order_acq_rel) + 1;
    int prev_max = atomic_load_explicit(&m->max_concurrent_submits, memory_order_relaxed);
    while (cur > prev_max &&
           !atomic_compare_exchange_weak_explicit(&m->max_concurrent_submits, &prev_max, cur,
                                                   memory_order_relaxed, memory_order_relaxed)) {}
    assert(cur == 1);

    uint64_t seq = m->non_atomic_submit_seq;
    sched_yield();
    m->non_atomic_submit_seq = seq + 1u;

    int fail_at = atomic_load_explicit(&m->fail_submit_after, memory_order_acquire);
    TriPiVkStatus st = TRIPI_VK_OK;
    if (fail_at >= 0 && (int)seq >= fail_at) {
        st = m->fail_submit_status;
        if (err) {
            err->code      = st;
            err->vk_result = m->fail_submit_vk_res;
            snprintf(err->msg, sizeof(err->msg), "%s",
                     m->fail_submit_msg ? m->fail_submit_msg : "mock submit fault");
        }
        atomic_fetch_add_explicit(&m->submit_fail_count, 1, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&m->submit_ok_count, 1, memory_order_relaxed);
    }

    int after = atomic_fetch_sub_explicit(&m->inflight_submits, 1, memory_order_acq_rel) - 1;
    assert(after == 0);
    return st;
}

static TriPiVkBackendOps vkctx_test_make_ops(VkCtxTestMock *m) {
    TriPiVkBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.user             = m;
    ops.init_device      = vkctx_test_init_dev;
    ops.destroy_device   = vkctx_test_destroy_dev;
    ops.alloc_buffer     = vkctx_test_alloc_buf;
    ops.free_buffer      = vkctx_test_free_buf;
    ops.create_pipeline  = vkctx_test_create_pipe;
    ops.destroy_pipeline = vkctx_test_destroy_pipe;
    ops.alloc_cmd        = vkctx_test_alloc_cmd;
    ops.free_cmd         = vkctx_test_free_cmd;
    ops.submit_wait      = vkctx_test_submit_wait;
    return ops;
}

static void vkctx_test_write_spv(const char *path) {
    uint32_t words[6] = { TRIPI_VK_SPIRV_MAGIC, 0x00010500u, 0, 1, 0, 0 };
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(words, 1, sizeof(words), f) == sizeof(words));
    fclose(f);
}

typedef struct {
    TriPiVkContext *ctx;
    _Atomic int     cb_calls;
    _Atomic uint32_t last_dom;
    _Atomic int     last_reason;
    char            last_detail[128];
    pthread_mutex_t mu;
} VkCtxFaultProbe;

static void vkctx_test_fault_cb(void *user, uint32_t domain_mask, int reason, const char *detail) {
    VkCtxFaultProbe *p = (VkCtxFaultProbe *)user;
    /* Re-entrancy check: reading ctx state inside the fault callback MUST NOT deadlock! */
    assert(tripi_vk_ctx_is_faulted(p->ctx) == true);
    TriPiVkFaultInfo fi;
    tripi_vk_ctx_get_fault_info(p->ctx, &fi);
    assert(fi.faulted == true && fi.fault_count >= 1u);

    atomic_fetch_add_explicit(&p->cb_calls, 1, memory_order_relaxed);
    atomic_store_explicit(&p->last_dom, domain_mask, memory_order_release);
    atomic_store_explicit(&p->last_reason, reason, memory_order_release);
    pthread_mutex_lock(&p->mu);
    snprintf(p->last_detail, sizeof(p->last_detail), "%s", detail ? detail : "");
    pthread_mutex_unlock(&p->mu);
}

static void test_vk_ctx_lifecycle_and_ledger(void) {
    VkCtxTestMock m1, m2;
    vkctx_test_mock_init(&m1);
    vkctx_test_mock_init(&m2);
    TriPiVkBackendOps ops1 = vkctx_test_make_ops(&m1);
    TriPiVkBackendOps ops2 = vkctx_test_make_ops(&m2);

    TriPiMemLedger l1, l2;
    memset(&l1, 0, sizeof(l1));
    memset(&l2, 0, sizeof(l2));

    TriPiVkContextConfig c1 = { .prefer_integrated = true,  .ledger = &l1, .ops = &ops1 };
    TriPiVkContextConfig c2 = { .prefer_integrated = false, .ledger = &l2, .ops = &ops2 };

    TriPiVkContext *ctx1 = NULL, *ctx2 = NULL;
    TriPiVkError err;
    assert(tripi_vk_ctx_create(&c1, &ctx1, &err) == TRIPI_VK_OK && ctx1 != NULL);
    assert(tripi_vk_ctx_create(&c2, &ctx2, &err) == TRIPI_VK_OK && ctx2 != NULL);
    assert(ctx1 != ctx2);

    /* Independent handles track independent ledgers, device info, buffers, cmds, pipelines */
    TriPiVkDeviceInfo d1, d2;
    tripi_vk_ctx_device_info(ctx1, &d1);
    tripi_vk_ctx_device_info(ctx2, &d2);
    assert(d1.prefer_integrated == true && d2.prefer_integrated == false);
    assert(d1.subgroup_size == 16u && d1.coherent_heap_bytes == (16ull << 30));

    TriPiVkBuffer b1a, b1b, b2;
    assert(tripi_vk_buf_create(ctx1, 100u, &b1a, &err) == TRIPI_VK_OK); /* rounded to 128B */
    assert(tripi_vk_buf_create(ctx1, 200u, &b1b, &err) == TRIPI_VK_OK); /* rounded to 256B */
    assert(tripi_vk_buf_create(ctx2, 500u, &b2,  &err) == TRIPI_VK_OK); /* rounded to 512B */
    assert(l1.vk_device_bytes == 384u && tripi_vk_ctx_allocated_bytes(ctx1) == 384u);
    assert(l2.vk_device_bytes == 512u && tripi_vk_ctx_allocated_bytes(ctx2) == 512u);

    char spv_path[128];
    snprintf(spv_path, sizeof(spv_path), "/tmp/tripi_vkctx_test_%d.spv", (int)getpid());
    vkctx_test_write_spv(spv_path);

    TriPiVkPipeline p1;
    const TriPiVkBuffer *binds[2] = { &b1a, &b1b };
    assert(tripi_vk_pipe_create_from_file(ctx1, spv_path, 2, binds, 32u, &p1, &err) == TRIPI_VK_OK);

    void *cmd1 = NULL;
    assert(tripi_vk_ctx_cmd_alloc(ctx1, &cmd1, &err) == TRIPI_VK_OK && cmd1 != NULL);
    assert(tripi_vk_ctx_submit_wait(ctx1, cmd1, 1000000000ull, 0x4u, 1, &err) == TRIPI_VK_OK);
    assert(!tripi_vk_ctx_is_faulted(ctx1) && !tripi_vk_ctx_is_faulted(ctx2));

    /* Clean teardown of ctx1 invokes every destroy hook exactly once */
    tripi_vk_ctx_cmd_free(ctx1, cmd1);
    tripi_vk_pipe_destroy(ctx1, &p1);
    tripi_vk_buf_destroy(ctx1, &b1a);
    tripi_vk_buf_destroy(ctx1, &b1b);
    tripi_vk_ctx_destroy(ctx1);
    assert(l1.vk_device_bytes == 0u);
    assert(atomic_load(&m1.free_cmd_calls) == 1);
    assert(atomic_load(&m1.destroy_pipe_calls) == 1);
    assert(atomic_load(&m1.free_buf_calls) == 2);
    assert(atomic_load(&m1.destroy_dev_calls) == 1);

    /* ctx2 remains live & unaffected; destroying ctx2 reconciles any remaining ledger balance */
    assert(l2.vk_device_bytes == 512u);
    tripi_vk_buf_destroy(ctx2, &b2);
    tripi_vk_ctx_destroy(ctx2);
    assert(l2.vk_device_bytes == 0u);
    assert(atomic_load(&m2.destroy_dev_calls) == 1);

    /* NULL / invalid arg safety (zero abort) */
    assert(tripi_vk_ctx_is_faulted(NULL) == false);
    TriPiVkFaultInfo fi;
    tripi_vk_ctx_get_fault_info(NULL, &fi);
    assert(fi.faulted == false && fi.fault_count == 0u);
    assert(tripi_vk_ctx_lock_queue(NULL) != 0);
    assert(tripi_vk_ctx_unlock_queue(NULL) != 0);
    assert(tripi_vk_ctx_cmd_alloc(NULL, &cmd1, &err) == TRIPI_VK_ERR_INVALID_ARG);
    assert(tripi_vk_ctx_submit_wait(NULL, NULL, 0, 0, 0, &err) == TRIPI_VK_ERR_INVALID_ARG);
    assert(strcmp(tripi_vk_status_str(TRIPI_VK_ERR_TIMEOUT), "TIMEOUT") == 0);
    assert(strcmp(tripi_vk_status_str(TRIPI_VK_ERR_QUARANTINED), "QUARANTINED") == 0);
    assert(strcmp(tripi_vk_status_str(TRIPI_VK_ERR_SUBMIT), "SUBMIT") == 0);

    unlink(spv_path);
    vkctx_test_mock_cleanup(&m1);
    vkctx_test_mock_cleanup(&m2);
    printf("ok (vk-ctx-1) dual independent TriPiVkContext handles, ledger accounting, clean resource teardown\n");
}

typedef struct {
    TriPiVkContext *ctx;
    int             iters;
    int             tid;
    _Atomic int    *ok_cnt;
    _Atomic int    *fault_cnt;
} VkCtxQueueWorkerArg;

static void *vkctx_queue_worker_fn(void *arg) {
    VkCtxQueueWorkerArg *a = (VkCtxQueueWorkerArg *)arg;
    TriPiVkError err;
    void *cmd = NULL;
    TriPiVkStatus ast = tripi_vk_ctx_cmd_alloc(a->ctx, &cmd, &err);
    if (ast != TRIPI_VK_OK) {
        assert(ast == TRIPI_VK_ERR_QUARANTINED);
        atomic_fetch_add_explicit(a->fault_cnt, 1, memory_order_relaxed);
        return NULL;
    }
    for (int i = 0; i < a->iters; i++) {
        TriPiVkStatus st = tripi_vk_ctx_submit_wait(a->ctx, cmd, 4000000000ull, (1u << 4), 1, &err);
        if (st == TRIPI_VK_OK) {
            atomic_fetch_add_explicit(a->ok_cnt, 1, memory_order_relaxed);
        } else {
            assert(st == TRIPI_VK_ERR_TIMEOUT || st == TRIPI_VK_ERR_SUBMIT || st == TRIPI_VK_ERR_QUARANTINED);
            atomic_fetch_add_explicit(a->fault_cnt, 1, memory_order_relaxed);
        }
    }
    tripi_vk_ctx_cmd_free(a->ctx, cmd);
    return NULL;
}

static void test_vk_ctx_concurrent_queue_mu(void) {
    VkCtxTestMock m;
    vkctx_test_mock_init(&m);
    TriPiVkBackendOps ops = vkctx_test_make_ops(&m);
    TriPiVkContextConfig cfg = { .prefer_integrated = true, .ops = &ops };
    TriPiVkContext *ctx = NULL;
    TriPiVkError err;
    assert(tripi_vk_ctx_create(&cfg, &ctx, &err) == TRIPI_VK_OK && ctx != NULL);

    /* 4 threads x 25 submits = 100 serialized submits under ctx->queue_mu (TSan checked) */
    _Atomic int ok_cnt, fault_cnt;
    atomic_init(&ok_cnt, 0);
    atomic_init(&fault_cnt, 0);
    pthread_t th[4];
    VkCtxQueueWorkerArg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (VkCtxQueueWorkerArg){ ctx, 25, i, &ok_cnt, &fault_cnt };
        assert(pthread_create(&th[i], NULL, vkctx_queue_worker_fn, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);

    assert(atomic_load(&ok_cnt) == 100 && atomic_load(&fault_cnt) == 0);
    assert(atomic_load(&m.max_concurrent_submits) == 1);
    assert(m.non_atomic_submit_seq == 100u);
    assert(atomic_load(&m.alloc_cmd_calls) == 4 && atomic_load(&m.free_cmd_calls) == 4);

    /* Explicit queue_mu lock/unlock sanity */
    assert(tripi_vk_ctx_lock_queue(ctx) == 0);
    assert(tripi_vk_ctx_unlock_queue(ctx) == 0);

    tripi_vk_ctx_destroy(ctx);
    assert(atomic_load(&m.destroy_dev_calls) == 1);
    vkctx_test_mock_cleanup(&m);
    printf("ok (vk-ctx-2) concurrent 4-thread queue_mu serialization (100 submits, max_inflight=1, TSan clean)\n");
}

static void test_vk_ctx_timeout_and_error_quarantine(void) {
    VkCtxTestMock m;
    vkctx_test_mock_init(&m);
    TriPiVkBackendOps ops = vkctx_test_make_ops(&m);
    TriPiMemLedger ledger;
    memset(&ledger, 0, sizeof(ledger));

    VkCtxFaultProbe probe;
    memset(&probe, 0, sizeof(probe));
    pthread_mutex_init(&probe.mu, NULL);
    atomic_init(&probe.cb_calls, 0);
    atomic_init(&probe.last_dom, 0u);
    atomic_init(&probe.last_reason, 0);

    TriPiVkContextConfig cfg = {
        .prefer_integrated = true,
        .ledger            = &ledger,
        .ops               = &ops,
        .fault_cb          = vkctx_test_fault_cb,
        .fault_cb_user     = &probe,
        .fault_domain_mask = (1u << 4),
    };
    TriPiVkContext *ctx = NULL;
    TriPiVkError err;
    assert(tripi_vk_ctx_create(&cfg, &ctx, &err) == TRIPI_VK_OK && ctx != NULL);
    probe.ctx = ctx;

    /* Allocate buffer, pipeline, and cmd before injecting timeout fault */
    TriPiVkBuffer buf;
    assert(tripi_vk_buf_create(ctx, 1024u, &buf, &err) == TRIPI_VK_OK);
    assert(ledger.vk_device_bytes == 1024u);

    char spv_path[128];
    snprintf(spv_path, sizeof(spv_path), "/tmp/tripi_vkctx_q_%d.spv", (int)getpid());
    vkctx_test_write_spv(spv_path);
    TriPiVkPipeline pipe;
    const TriPiVkBuffer *binds[1] = { &buf };
    assert(tripi_vk_pipe_create_from_file(ctx, spv_path, 1, binds, 16u, &pipe, &err) == TRIPI_VK_OK);

    void *cmd = NULL;
    assert(tripi_vk_ctx_cmd_alloc(ctx, &cmd, &err) == TRIPI_VK_OK);

    /* Inject timeout on submit #0 (domain = GPU_CHAIN bit (1<<4), reason = 1) */
    atomic_store(&m.fail_submit_after, 0);
    m.fail_submit_status = TRIPI_VK_ERR_TIMEOUT;
    m.fail_submit_vk_res = 2; /* VK_TIMEOUT */
    m.fail_submit_msg    = "chain fence 4.0s timeout";

    assert(tripi_vk_ctx_submit_wait(ctx, cmd, 4000000000ull, (1u << 4), 1, &err) == TRIPI_VK_ERR_TIMEOUT);
    assert(err.code == TRIPI_VK_ERR_TIMEOUT && err.vk_result == 2);
    assert(tripi_vk_ctx_is_faulted(ctx) == true);
    assert(atomic_load(&probe.cb_calls) == 1);
    assert(atomic_load(&probe.last_dom) == (1u << 4));
    assert(atomic_load(&probe.last_reason) == 1);

    TriPiVkFaultInfo fi;
    tripi_vk_ctx_get_fault_info(ctx, &fi);
    assert(fi.faulted == true && fi.fault_count == 1u && fi.domain_mask == (1u << 4));
    assert(fi.reason == 1 && fi.vk_result == 2 && fi.first_fault_ns > 0u);
    assert(strstr(fi.detail, "4.0s timeout") != NULL);

    /* Subsequent ops MUST be blocked with TRIPI_VK_ERR_QUARANTINED without hitting backend ops */
    int prev_alloc_buf = atomic_load(&m.alloc_buf_calls);
    int prev_alloc_cmd = atomic_load(&m.alloc_cmd_calls);
    int prev_pipe      = atomic_load(&m.create_pipe_calls);
    int prev_fail_sub  = atomic_load(&m.submit_fail_count);

    TriPiVkBuffer buf2;
    void *cmd2 = NULL;
    TriPiVkPipeline pipe2;
    assert(tripi_vk_buf_create(ctx, 256u, &buf2, &err) == TRIPI_VK_ERR_QUARANTINED);
    assert(tripi_vk_ctx_cmd_alloc(ctx, &cmd2, &err) == TRIPI_VK_ERR_QUARANTINED && cmd2 == NULL);
    assert(tripi_vk_pipe_create_from_file(ctx, spv_path, 1, binds, 16u, &pipe2, &err) == TRIPI_VK_ERR_QUARANTINED);
    assert(tripi_vk_ctx_submit_wait(ctx, cmd, 1000000000ull, (1u << 4), 1, &err) == TRIPI_VK_ERR_QUARANTINED);

    assert(atomic_load(&m.alloc_buf_calls) == prev_alloc_buf);
    assert(atomic_load(&m.alloc_cmd_calls) == prev_alloc_cmd);
    assert(atomic_load(&m.create_pipe_calls) == prev_pipe);
    assert(atomic_load(&m.submit_fail_count) == prev_fail_sub);

    /* Quarantine safety invariant: destroy MUST NOT free uncertain GPU resources or destroy device */
    tripi_vk_ctx_cmd_free(ctx, cmd);
    tripi_vk_pipe_destroy(ctx, &pipe);
    tripi_vk_buf_destroy(ctx, &buf);
    assert(buf.mapped == NULL && buf.handle_buf == NULL && pipe.handle_pipe == NULL);
    tripi_vk_ctx_destroy(ctx);

    assert(ledger.vk_device_bytes == 0u);
    assert(atomic_load(&m.free_cmd_calls) == 0);
    assert(atomic_load(&m.destroy_pipe_calls) == 0);
    assert(atomic_load(&m.free_buf_calls) == 0);
    assert(atomic_load(&m.destroy_dev_calls) == 0);

    unlink(spv_path);
    pthread_mutex_destroy(&probe.mu);
    vkctx_test_mock_cleanup(&m);

    /* Concurrent racing submit fault under TSan: 4 threads submit while submit #8 fails */
    vkctx_test_mock_init(&m);
    ops = vkctx_test_make_ops(&m);
    atomic_store(&m.fail_submit_after, 8);
    m.fail_submit_status = TRIPI_VK_ERR_SUBMIT;
    m.fail_submit_vk_res = -4; /* VK_ERROR_DEVICE_LOST */
    m.fail_submit_msg    = "mock: VK_ERROR_DEVICE_LOST";
    TriPiVkContextConfig cfg2 = { .prefer_integrated = true, .ops = &ops };
    assert(tripi_vk_ctx_create(&cfg2, &ctx, &err) == TRIPI_VK_OK && ctx != NULL);

    _Atomic int ok_cnt, fault_cnt;
    atomic_init(&ok_cnt, 0);
    atomic_init(&fault_cnt, 0);
    pthread_t th[4];
    VkCtxQueueWorkerArg wargs[4];
    for (int i = 0; i < 4; i++) {
        wargs[i] = (VkCtxQueueWorkerArg){ ctx, 10, i, &ok_cnt, &fault_cnt };
        assert(pthread_create(&th[i], NULL, vkctx_queue_worker_fn, &wargs[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);

    assert(tripi_vk_ctx_is_faulted(ctx) == true);
    assert(atomic_load(&ok_cnt) == 8);
    assert(atomic_load(&m.submit_fail_count) == 1); /* Only 1 submit hit backend; rest short-circuited */
    assert(atomic_load(&fault_cnt) > 0);
    tripi_vk_ctx_destroy(ctx);
    assert(atomic_load(&m.destroy_dev_calls) == 0);
    vkctx_test_mock_cleanup(&m);
    printf("ok (vk-ctx-3) timeout/submit quarantine latch, re-entrant fault callback, uncertain-buffer preservation & TSan race\n");
}

static void test_vk_ctx_cmd_and_pipeline_error_paths(void) {
    VkCtxTestMock m;
    vkctx_test_mock_init(&m);
    TriPiVkBackendOps ops = vkctx_test_make_ops(&m);
    /* Explicitly omit optional v2 hooks first to verify backward-compat error returns */
    ops.alloc_cmd   = NULL;
    ops.free_cmd    = NULL;
    ops.submit_wait = NULL;

    TriPiVkContextConfig cfg = { .prefer_integrated = true, .ops = &ops };
    TriPiVkContext *ctx = NULL;
    TriPiVkError err;
    assert(tripi_vk_ctx_create(&cfg, &ctx, &err) == TRIPI_VK_OK);
    void *cmd = NULL;
    assert(tripi_vk_ctx_cmd_alloc(ctx, &cmd, &err) == TRIPI_VK_ERR_NO_VULKAN);
    assert(tripi_vk_ctx_submit_wait(ctx, (void *)(uintptr_t)1u, 1000ull, 0, 0, &err) == TRIPI_VK_ERR_NO_VULKAN);
    /* Missing optional hook must NOT quarantine the context */
    assert(!tripi_vk_ctx_is_faulted(ctx));
    tripi_vk_ctx_destroy(ctx);

    /* Injectable alloc_cmd / alloc_buffer / pipeline failures roll back cleanly with zero leaks */
    ops = vkctx_test_make_ops(&m);
    cfg.ops = &ops;
    assert(tripi_vk_ctx_create(&cfg, &ctx, &err) == TRIPI_VK_OK);
    m.fail_alloc_cmd = true;
    assert(tripi_vk_ctx_cmd_alloc(ctx, &cmd, &err) == TRIPI_VK_ERR_OOM && cmd == NULL);
    m.fail_alloc_cmd = false;

    m.fail_alloc_buf = true;
    TriPiVkBuffer b;
    assert(tripi_vk_buf_create(ctx, 512u, &b, &err) == TRIPI_VK_ERR_OOM);
    assert(tripi_vk_ctx_allocated_bytes(ctx) == 0u);
    m.fail_alloc_buf = false;
    assert(tripi_vk_buf_create(ctx, 512u, &b, &err) == TRIPI_VK_OK);

    char spv_path[128];
    snprintf(spv_path, sizeof(spv_path), "/tmp/tripi_vkctx_err_%d.spv", (int)getpid());
    vkctx_test_write_spv(spv_path);
    const TriPiVkBuffer *binds[1] = { &b };
    TriPiVkPipeline pipe;
    m.fail_pipe = true;
    assert(tripi_vk_pipe_create_from_file(ctx, spv_path, 1, binds, 8u, &pipe, &err) == TRIPI_VK_ERR_PIPELINE);
    m.fail_pipe = false;
    assert(tripi_vk_pipe_create_from_file(ctx, spv_path, 1, binds, 8u, &pipe, &err) == TRIPI_VK_OK);

    /* Dynamic fault callback update + manual tripi_vk_ctx_record_fault */
    VkCtxFaultProbe probe;
    memset(&probe, 0, sizeof(probe));
    pthread_mutex_init(&probe.mu, NULL);
    probe.ctx = ctx;
    tripi_vk_ctx_set_fault_callback(ctx, vkctx_test_fault_cb, &probe, (1u << 5));
    tripi_vk_pipe_destroy(ctx, &pipe);
    tripi_vk_buf_destroy(ctx, &b);
    tripi_vk_ctx_record_fault(ctx, 0u, 4, -1, "manual vision fault");
    assert(tripi_vk_ctx_is_faulted(ctx) == true);
    assert(atomic_load(&probe.cb_calls) == 1 && atomic_load(&probe.last_dom) == (1u << 5));

    tripi_vk_ctx_destroy(ctx);
    pthread_mutex_destroy(&probe.mu);
    unlink(spv_path);
    vkctx_test_mock_cleanup(&m);
    printf("ok (vk-ctx-4) optional v2 hooks, error rollback, manual fault latch & clean cleanup\n");
}

static void test_vk_ctx_cases_all(void) {
    test_vk_ctx_lifecycle_and_ledger();
    test_vk_ctx_concurrent_queue_mu();
    test_vk_ctx_timeout_and_error_quarantine();
    test_vk_ctx_cmd_and_pipeline_error_paths();
}

#endif /* TRIPI_TEST_VK_CTX_CASES_INC */
