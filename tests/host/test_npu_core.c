/*
 * test_npu_core.c - Host-native unit tests for R5 (unified NpuDev core) and
 *                   W3b (dependency-DAG NPU job pipelining & telemetry).
 *
 * Mocks /dev/aipu UAPI ioctls via TriPiNpuIoOps and runs under ASan+UBSan+LSan
 * and TSan via `make test-npu-core-unit`.
 */
#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "tripi_npu_core.h"
#include "tripi_npu.c"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Mock /dev/aipu UAPI Device
 * ============================================================================ */

#define MOCK_ASID0_BASE 0x100000000ULL
#define MOCK_MAX_ALLOCS 64
#define MOCK_MAX_QUEUE  32

typedef struct {
    void    *va;
    size_t   bytes;
    uint64_t pa;
    uint64_t offset;
    bool     freed;
} MockAlloc;

typedef struct {
    uint64_t job_id;
    uint64_t head_tcb_pa;
    uint32_t submit_seq;
} MockJob;

typedef struct {
    int       fake_fd;
    double    sim_clock_s;
    uint64_t  next_pa;
    uint64_t  next_off;
    uint64_t  next_id;

    MockAlloc allocs[MOCK_MAX_ALLOCS];
    int       n_allocs;

    MockJob   queue[MOCK_MAX_QUEUE];
    int       q_len;
    int       max_q_seen;

    /* Recorded submission order (tcb_off / 128 or head_tcb_pa) */
    uint64_t  submit_order[64];
    int       n_submitted;

    /* Counters */
    int       n_slot_maps;
    int       n_free_bufs;
    int       n_slot_frees;
    int       n_wbuf_frees;
    int       n_wait_status_calls;
    int       n_query_status_calls;
    int       n_poll_calls;

    /* Fault injection knobs */
    bool      force_wait_enotty;
    bool      force_wait_eio;
    bool      force_query_eio;
    bool      force_timeout;
    bool      force_exception;
    bool      complete_reverse_order; /* complete newest inflight job first */
    bool      complete_one_at_a_time;
    double    wait_step_s;
    double    map_step_s;
} MockAipu;

static void mock_aipu_init(MockAipu *m) {
    memset(m, 0, sizeof(*m));
    m->fake_fd     = 42;
    m->sim_clock_s = 100.0;
    m->next_pa     = MOCK_ASID0_BASE + 0x100000ULL;
    m->next_off    = 0x10000ULL;
    m->next_id     = 1;
    m->wait_step_s = 0.002;
    m->map_step_s  = 0.0005;
}

static void mock_aipu_cleanup_leaks(MockAipu *m) {
    /* Free any backing memory that was intentionally skipped on dma_uncertain close */
    for (int i = 0; i < m->n_allocs; i++) {
        if (!m->allocs[i].freed && m->allocs[i].va) {
            free(m->allocs[i].va);
            m->allocs[i].va = NULL;
            m->allocs[i].freed = true;
        }
    }
}

static int mock_open(const char *path, int flags, void *ctx) {
    (void)flags;
    MockAipu *m = (MockAipu *)ctx;
    if (strcmp(path, "/dev/aipu") == 0) return m->fake_fd;
    errno = ENOENT;
    return -1;
}

static int mock_close(int fd, void *ctx) {
    MockAipu *m = (MockAipu *)ctx;
    CHECK(fd == m->fake_fd, "close called with unexpected fd");
    return 0;
}

static void *mock_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off, void *ctx) {
    (void)addr; (void)prot; (void)flags; (void)fd;
    MockAipu *m = (MockAipu *)ctx;
    uint64_t raw_off = (uint64_t)off & ~AIPU_WBUF_MMAP_CACHED;
    for (int i = 0; i < m->n_allocs; i++) {
        if (m->allocs[i].offset == raw_off) {
            if (!m->allocs[i].va) {
                m->allocs[i].va = calloc(1, len);
                m->allocs[i].bytes = len;
            }
            return m->allocs[i].va;
        }
    }
    return MAP_FAILED;
}

static int mock_munmap(void *addr, size_t len, void *ctx) {
    (void)len;
    MockAipu *m = (MockAipu *)ctx;
    for (int i = 0; i < m->n_allocs; i++) {
        if (m->allocs[i].va == addr) {
            free(m->allocs[i].va);
            m->allocs[i].va = NULL;
            m->allocs[i].freed = true;
            return 0;
        }
    }
    return 0;
}

static int mock_poll(struct pollfd *fds, nfds_t nfds, int timeout_ms, void *ctx) {
    (void)fds; (void)nfds; (void)timeout_ms;
    MockAipu *m = (MockAipu *)ctx;
    m->n_poll_calls++;
    m->sim_clock_s += m->wait_step_s;
    if (m->force_timeout) return 0;
    if (fds && nfds > 0) fds[0].revents = POLLIN;
    return 1;
}

static double mock_mono_sec(void *ctx) {
    MockAipu *m = (MockAipu *)ctx;
    return m->sim_clock_s;
}

static uint32_t mock_drain_completions(MockAipu *m, struct aipu_job_status_desc *st, uint32_t max_cnt) {
    if (m->force_timeout) return 0;
    uint32_t done = 0;
    while (m->q_len > 0 && done < max_cnt) {
        int pick = m->complete_reverse_order ? (m->q_len - 1) : 0;
        st[done].job_id = m->queue[pick].job_id;
        st[done].state  = m->force_exception ? 0x2u : AIPU_JOB_STATE_DONE;
        /* Shift queue */
        for (int i = pick; i + 1 < m->q_len; i++) m->queue[i] = m->queue[i + 1];
        m->q_len--;
        done++;
        if (m->complete_one_at_a_time) break;
    }
    return done;
}

static int mock_ioctl(int fd, unsigned long req, void *arg, void *ctx) {
    MockAipu *m = (MockAipu *)ctx;
    CHECK(fd == m->fake_fd, "ioctl on wrong fd");

    if (req == AIPU_IOCTL_QUERY_CAP) {
        struct aipu_cap *cap = (struct aipu_cap *)arg;
        memset(cap, 0, sizeof(*cap));
        cap->asid_cnt = 4;
        cap->asid_base[0] = MOCK_ASID0_BASE;
        cap->partition_cap.version = AIPU_ISA_VERSION_ZHOUYI_V3;
        return 0;
    }
    if (req == AIPU_IOCTL_ALLOC_GRID_ID) {
        *(int *)arg = 0x1234;
        return 0;
    }
    if (req == AIPU_IOCTL_REQ_BUF) {
        struct aipu_buf_request *rq = (struct aipu_buf_request *)arg;
        CHECK(m->n_allocs < MOCK_MAX_ALLOCS, "mock alloc table full");
        uint64_t pa  = (m->next_pa + 4095ULL) & ~4095ULL;
        uint64_t off = m->next_off;
        m->next_pa  = pa + rq->bytes + 4096ULL;
        m->next_off = off + rq->bytes + 4096ULL;
        rq->desc.pa         = pa;
        rq->desc.dev_offset = off;
        rq->desc.bytes      = rq->bytes;
        m->allocs[m->n_allocs++] = (MockAlloc){ NULL, (size_t)rq->bytes, pa, off, false };
        return 0;
    }
    if (req == AIPU_IOCTL_FREE_BUF) {
        m->n_free_bufs++;
        return 0;
    }
    if (req == AIPU_IOCTL_BUF_CACHE_INVALID) {
        return 0;
    }
    if (req == AIPU_IOCTL_SLOT_ALLOC) {
        struct aipu_slot_req *sr = (struct aipu_slot_req *)arg;
        uint64_t pa = (m->next_pa + 4095ULL) & ~4095ULL;
        m->next_pa = pa + sr->bytes + 4096ULL;
        sr->id = m->next_id++;
        sr->pa = pa;
        return 0;
    }
    if (req == AIPU_IOCTL_SLOT_FREE) {
        m->n_slot_frees++;
        return 0;
    }
    if (req == AIPU_IOCTL_WBUF_ALLOC) {
        struct aipu_wbuf_req *wr = (struct aipu_wbuf_req *)arg;
        CHECK(m->n_allocs < MOCK_MAX_ALLOCS, "mock wbuf table full");
        uint64_t off = m->next_off;
        m->next_off = off + wr->bytes + 4096ULL;
        wr->id = m->next_id++;
        wr->mmap_offset = off;
        m->allocs[m->n_allocs++] = (MockAlloc){ NULL, (size_t)wr->bytes, 0, off, false };
        return 0;
    }
    if (req == AIPU_IOCTL_WBUF_FREE) {
        m->n_wbuf_frees++;
        return 0;
    }
    if (req == AIPU_IOCTL_SLOT_MAP) {
        m->n_slot_maps++;
        m->sim_clock_s += m->map_step_s;
        return 0;
    }
    if (req == AIPU_IOCTL_SCHEDULE_JOB) {
        struct aipu_job_desc *jd = (struct aipu_job_desc *)arg;
        CHECK(m->q_len < MOCK_MAX_QUEUE, "mock job queue full");
        m->queue[m->q_len++] = (MockJob){ jd->job_id, jd->head_tcb_pa, (uint32_t)m->n_submitted };
        if (m->q_len > m->max_q_seen) m->max_q_seen = m->q_len;
        if (m->n_submitted < 64) m->submit_order[m->n_submitted] = jd->head_tcb_pa;
        m->n_submitted++;
        return 0;
    }
    if (req == AIPU_IOCTL_WAIT_STATUS) {
        m->n_wait_status_calls++;
        m->sim_clock_s += m->wait_step_s;
        if (m->force_wait_enotty) {
            errno = ENOTTY;
            return -1;
        }
        if (m->force_wait_eio) {
            errno = EIO;
            return -1;
        }
        if (m->force_timeout) {
            errno = ETIMEDOUT;
            return -1;
        }
        struct aipu_wait_status *ws = (struct aipu_wait_status *)arg;
        struct aipu_job_status_desc *st = (struct aipu_job_status_desc *)(uintptr_t)ws->statuses;
        ws->completed_count = mock_drain_completions(m, st, ws->max_count);
        return 0;
    }
    if (req == AIPU_IOCTL_QUERY_STATUS) {
        m->n_query_status_calls++;
        if (m->force_query_eio) {
            errno = EIO;
            return -1;
        }
        struct aipu_job_status_query *q = (struct aipu_job_status_query *)arg;
        q->poll_cnt = mock_drain_completions(m, q->status, q->max_cnt);
        return 0;
    }
    errno = EINVAL;
    return -1;
}

static TriPiNpuIoOps make_mock_ops(MockAipu *m) {
    TriPiNpuIoOps ops;
    ops.open_fn     = mock_open;
    ops.close_fn    = mock_close;
    ops.ioctl_fn    = mock_ioctl;
    ops.mmap_fn     = mock_mmap;
    ops.munmap_fn   = mock_munmap;
    ops.poll_fn     = mock_poll;
    ops.mono_sec_fn = mock_mono_sec;
    ops.ctx         = m;
    return ops;
}

/* ============================================================================
 * Test Groups
 * ============================================================================ */

static void test_core_alloc_reloc_and_slot_map(void) {
    MockAipu m;
    mock_aipu_init(&m);
    TriPiNpuIoOps ops = make_mock_ops(&m);

    NpuDev d;
    tripi_npu_dev_init(&d, &ops);
    char err[128] = {0};
    CHECK(tripi_npu_dev_open(&d, err, sizeof(err)) == 0, "dev_open ok");
    CHECK(d.asid0 == MOCK_ASID0_BASE && d.grid_id == 0x1234, "cap & grid_id populated");

    /* Allocate 2 ping-pong slots + 4 layer wbufs */
    CHECK(tripi_npu_dev_alloc_slots_and_wbufs(&d, 4, 4096, err, sizeof(err)) == 0, "slots+wbufs ok");
    CHECK(d.n_wbufs == 4 && d.slots[0].id != 0 && d.slots[1].id != 0, "2 slots & 4 wbufs allocated");
    tripi_npu_dev_unmap_wbuf_vas(&d);
    CHECK(d.wbufs[0].va == NULL && d.wbufs[3].va == NULL, "wbuf VAs unmapped after load");

    /* Allocate buffers: buf[0]=regular TCB buf with init, buf[1]=4 MiB GM window */
    uint8_t payload[64];
    memset(payload, 0xAA, sizeof(payload));
    TriPiNpuBufDesc bdescs[2];
    memset(bdescs, 0, sizeof(bdescs));
    bdescs[0].nbytes = 4096; bdescs[0].flags = TRIPI_NPU_BFLAG_HAS_INIT; bdescs[0].init_len = 64; bdescs[0].init_off = 0;
    bdescs[1].nbytes = TRIPI_GM_WINDOW; bdescs[1].flags = TRIPI_NPU_BFLAG_GM_WINDOW;

    /* Test all 6 relocation kinds into buf[0] */
    TriPiNpuReloc relocs[6];
    memset(relocs, 0, sizeof(relocs));
    relocs[0] = (TriPiNpuReloc){ 0,  0, TRIPI_NPU_RELOC_BUF_ASID0_U32,  1, 16 };
    relocs[1] = (TriPiNpuReloc){ 0,  4, TRIPI_NPU_RELOC_SLOT_ASID0_U32, 1, 32 };
    relocs[2] = (TriPiNpuReloc){ 0,  8, TRIPI_NPU_RELOC_GRID_ASID01_64, 0, 0x1000 };
    relocs[3] = (TriPiNpuReloc){ 0, 24, TRIPI_NPU_RELOC_GRID_GM_PA_64,  1, 0 };
    relocs[4] = (TriPiNpuReloc){ 0, 32, TRIPI_NPU_RELOC_GRID_ID_HI16,   0, 0 };
    relocs[5] = (TriPiNpuReloc){ 0, 36, TRIPI_NPU_RELOC_TASK_GRID_ID16, 0, 0 };

    CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, bdescs, 2, relocs, 6, payload, NULL) == 0, "alloc+reloc ok");
    CHECK((d.bufs[1].pa & (TRIPI_GM_WINDOW - 1u)) == 0, "GM window PA is 4 MiB aligned");

    uint32_t v0 = 0, v1 = 0, v4 = 0;
    uint64_t a0 = 0, a1 = 0, gm_pa = 0;
    uint16_t v5 = 0;
    memcpy(&v0, d.bufs[0].va + 0, 4);
    memcpy(&v1, d.bufs[0].va + 4, 4);
    memcpy(&a0, d.bufs[0].va + 8, 8);
    memcpy(&a1, d.bufs[0].va + 16, 8);
    memcpy(&gm_pa, d.bufs[0].va + 24, 8);
    memcpy(&v4, d.bufs[0].va + 32, 4);
    memcpy(&v5, d.bufs[0].va + 36, 2);
    CHECK(v0 == d.bufs[1].dev_addr + 16u, "RELOC_BUF_ASID0_U32");
    CHECK(v1 == d.slots[1].dev_addr + 32u, "RELOC_SLOT_ASID0_U32");
    CHECK(a0 == (MOCK_ASID0_BASE | AIPU_ASID_RD | AIPU_ASID_WR), "RELOC_GRID_ASID01_64 a0");
    CHECK(a1 == ((MOCK_ASID0_BASE + 0x1000ULL) | AIPU_ASID_RD | AIPU_ASID_WR), "RELOC_GRID_ASID01_64 a1");
    CHECK(gm_pa == d.bufs[1].pa, "RELOC_GRID_GM_PA_64");
    CHECK(v4 == (0x1234u << 16), "RELOC_GRID_ID_HI16");
    CHECK(v5 == 0x1234u, "RELOC_TASK_GRID_ID16");

    /* Ping-pong slot mapping & caching */
    CHECK(tripi_npu_dev_slot_map(&d, 0) == 0 && m.n_slot_maps == 1, "slot_map layer 0");
    CHECK(tripi_npu_dev_slot_map(&d, 0) == 0 && m.n_slot_maps == 1, "slot_map layer 0 cache hit");
    CHECK(tripi_npu_dev_slot_map(&d, 1) == 0 && m.n_slot_maps == 2, "slot_map layer 1");
    CHECK(tripi_npu_dev_slot_map(&d, 2) == 0 && m.n_slot_maps == 3, "slot_map layer 2 evicts slot 0");
    CHECK(d.telemetry.map_time_s > 0.0014 && d.stats.slot_maps == 3, "map_time_s telemetry recorded");

    tripi_npu_dev_close(&d);
    CHECK(m.n_free_bufs == 2 && m.n_slot_frees == 2 && m.n_wbuf_frees == 4, "all DMA/slot/wbuf freed cleanly");
    mock_aipu_cleanup_leaks(&m);
    printf("ok (1) core open, ASID0, GM align, 6 relocs, ping-pong slot_map, clean close\n");
}

static void test_wait_fallback_timeout_and_quarantine(void) {
    /* 1. WAIT_STATUS ENOTTY fallback -> poll() + QUERY_STATUS */
    {
        MockAipu m;
        mock_aipu_init(&m);
        m.force_wait_enotty = true;
        TriPiNpuIoOps ops = make_mock_ops(&m);
        NpuDev d;
        tripi_npu_dev_init(&d, &ops);
        CHECK(tripi_npu_dev_open(&d, NULL, 0) == 0, "open ok");
        TriPiNpuBufDesc bd = { 4096, 0, 0, 0, 0 };
        CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, &bd, 1, NULL, 0, NULL, NULL) == 0, "buf ok");

        CHECK(tripi_npu_dev_submit_and_wait(&d, 0, 0, 1) == 0, "fallback poll+QUERY_STATUS succeeds");
        CHECK(!d.use_wait_status && m.n_wait_status_calls == 1 && m.n_poll_calls == 1 && m.n_query_status_calls == 1,
              "switched permanently from WAIT_STATUS to poll+QUERY_STATUS");
        CHECK(d.stats.jobs_submitted == 1 && d.stats.jobs_completed == 1, "job counters incremented");

        tripi_npu_dev_close(&d);
        mock_aipu_cleanup_leaks(&m);
    }

    /* 2. Timeout -> quarantine + dma_uncertain + skip DMA frees on close */
    {
        MockAipu m;
        mock_aipu_init(&m);
        m.force_timeout = true;
        m.wait_step_s = 0.25;
        TriPiNpuIoOps ops = make_mock_ops(&m);
        NpuDev d;
        tripi_npu_dev_init(&d, &ops);
        d.job_timeout_s = 0.5;
        CHECK(tripi_npu_dev_open(&d, NULL, 0) == 0, "open ok");
        TriPiNpuBufDesc bd = { 4096, 0, 0, 0, 0 };
        CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, &bd, 1, NULL, 0, NULL, NULL) == 0, "buf ok");

        int rc = tripi_npu_dev_submit_and_wait(&d, 0, 0, 1);
        CHECK(rc == -2 && d.quarantined && d.dma_uncertain && d.sticky_err == -2,
              "timeout returns -2 and quarantines with dma_uncertain");
        CHECK(tripi_npu_dev_submit_and_wait(&d, 0, 0, 1) == -2, "quarantined dev rejects new jobs");

        tripi_npu_dev_close(&d);
        CHECK(m.n_free_bufs == 0, "dma_uncertain close skips FREE_BUF ioctl");
        mock_aipu_cleanup_leaks(&m);
    }

    /* 3. Exception state -> returns -1, quarantines, and marks dma_uncertain */
    {
        MockAipu m;
        mock_aipu_init(&m);
        m.force_exception = true;
        TriPiNpuIoOps ops = make_mock_ops(&m);
        NpuDev d;
        tripi_npu_dev_init(&d, &ops);
        CHECK(tripi_npu_dev_open(&d, NULL, 0) == 0, "open ok");
        TriPiNpuBufDesc bd = { 4096, 0, 0, 0, 0 };
        CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, &bd, 1, NULL, 0, NULL, NULL) == 0, "buf ok");

        int rc = tripi_npu_dev_submit_and_wait(&d, 0, 0, 1);
        CHECK(rc == -1 && d.quarantined && d.dma_uncertain && d.sticky_err == -1,
              "exception quarantines runner with dma_uncertain");
        tripi_npu_dev_close(&d);
        CHECK(m.n_free_bufs == 0, "exception close skips FREE_BUF ioctl");
        mock_aipu_cleanup_leaks(&m);
    }

    /* 4. Fatal WAIT_STATUS EIO -> quarantines + dma_uncertain + skips FREE_BUF */
    {
        MockAipu m;
        mock_aipu_init(&m);
        m.force_wait_eio = true;
        TriPiNpuIoOps ops = make_mock_ops(&m);
        NpuDev d;
        tripi_npu_dev_init(&d, &ops);
        CHECK(tripi_npu_dev_open(&d, NULL, 0) == 0, "open ok");
        TriPiNpuBufDesc bd = { 4096, 0, 0, 0, 0 };
        CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, &bd, 1, NULL, 0, NULL, NULL) == 0, "buf ok");

        int rc = tripi_npu_dev_submit_and_wait(&d, 0, 0, 1);
        CHECK(rc == -1 && d.quarantined && d.dma_uncertain && d.sticky_err == -1,
              "fatal WAIT_STATUS error sets dma_uncertain");
        tripi_npu_dev_close(&d);
        CHECK(m.n_free_bufs == 0, "WAIT_STATUS error close skips FREE_BUF ioctl");
        mock_aipu_cleanup_leaks(&m);
    }

    /* 5. Fatal QUERY_STATUS EIO -> quarantines + dma_uncertain + skips FREE_BUF */
    {
        MockAipu m;
        mock_aipu_init(&m);
        m.force_wait_enotty = true;
        m.force_query_eio   = true;
        TriPiNpuIoOps ops = make_mock_ops(&m);
        NpuDev d;
        tripi_npu_dev_init(&d, &ops);
        CHECK(tripi_npu_dev_open(&d, NULL, 0) == 0, "open ok");
        TriPiNpuBufDesc bd = { 4096, 0, 0, 0, 0 };
        CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, &bd, 1, NULL, 0, NULL, NULL) == 0, "buf ok");

        int rc = tripi_npu_dev_submit_and_wait(&d, 0, 0, 1);
        CHECK(rc == -1 && d.quarantined && d.dma_uncertain && d.sticky_err == -1,
              "fatal QUERY_STATUS error sets dma_uncertain");
        tripi_npu_dev_close(&d);
        CHECK(m.n_free_bufs == 0, "QUERY_STATUS error close skips FREE_BUF ioctl");
        mock_aipu_cleanup_leaks(&m);
    }

    printf("ok (2) WAIT_STATUS ENOTTY fallback, timeout/WAIT_STATUS/QUERY_STATUS/exception dma_uncertain safety\n");
}

static void test_w3b_dag_pipelining(void) {
    /* 1. Legacy serial jobs (flags == 0) -> strict 1-at-a-time */
    {
        MockAipu m;
        mock_aipu_init(&m);
        TriPiNpuIoOps ops = make_mock_ops(&m);
        NpuDev d;
        tripi_npu_dev_init(&d, &ops);
        d.pipeline_enabled = true;
        CHECK(tripi_npu_dev_open(&d, NULL, 0) == 0, "open ok");
        TriPiNpuBufDesc bd = { 16384, 0, 0, 0, 0 };
        CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, &bd, 1, NULL, 0, NULL, NULL) == 0, "buf ok");

        TriPiNpuJobDesc jobs[4] = {
            { 0, 0,    1, 0 },
            { 0, 1024, 1, 0 },
            { 0, 2048, 1, 0 },
            { 0, 3072, 1, 0 },
        };
        CHECK(tripi_npu_dev_run_jobs_dag(&d, jobs, 4, NULL) == 0, "legacy serial DAG ok");
        CHECK(m.max_q_seen == 1 && d.telemetry.max_inflight_observed == 1 && d.telemetry.pipelined_waves == 0,
              "legacy flags==0 with dep_masks==NULL runs strictly serially");
        CHECK(m.submit_order[0] == d.bufs[0].pa + 0 &&
              m.submit_order[1] == d.bufs[0].pa + 1024 &&
              m.submit_order[2] == d.bufs[0].pa + 2048 &&
              m.submit_order[3] == d.bufs[0].pa + 3072,
              "legacy flags==0 preserves exact sequential submission order");
        CHECK(d.telemetry.jobs_submitted == 4 && d.telemetry.jobs_completed == 4, "4/4 completed");
        tripi_npu_dev_close(&d);
        mock_aipu_cleanup_leaks(&m);
    }

    /* 2. 4 independent jobs -> all 4 submitted concurrently before waiting, out-of-order completion */
    {
        MockAipu m;
        mock_aipu_init(&m);
        m.complete_reverse_order = true;
        m.complete_one_at_a_time = true;
        TriPiNpuIoOps ops = make_mock_ops(&m);
        NpuDev d;
        tripi_npu_dev_init(&d, &ops);
        d.pipeline_enabled = true;
        CHECK(tripi_npu_dev_open(&d, NULL, 0) == 0, "open ok");
        TriPiNpuBufDesc bd = { 16384, 0, 0, 0, 0 };
        CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, &bd, 1, NULL, 0, NULL, NULL) == 0, "buf ok");

        TriPiNpuJobDesc jobs[4] = {
            { 0, 0,    1, TRIPI_NPU_JOB_FLAG_INDEPENDENT },
            { 0, 1024, 1, TRIPI_NPU_JOB_FLAG_INDEPENDENT },
            { 0, 2048, 1, TRIPI_NPU_JOB_FLAG_INDEPENDENT },
            { 0, 3072, 1, TRIPI_NPU_JOB_FLAG_INDEPENDENT },
        };
        CHECK(tripi_npu_dev_run_jobs_dag(&d, jobs, 4, NULL) == 0, "independent wave ok");
        CHECK(m.max_q_seen == 4 && d.telemetry.max_inflight_observed == 4 && d.telemetry.pipelined_waves >= 1,
              "all 4 independent jobs overlapped concurrently");
        CHECK(d.telemetry.jobs_completed == 4 && d.telemetry.exposed_wait_s > 0.0, "telemetry accurate");
        tripi_npu_dev_close(&d);
        mock_aipu_cleanup_leaks(&m);
    }

    /* 3. Diamond DAG: J0 -> {J1, J2} -> J3 (encoded in flags) */
    {
        MockAipu m;
        mock_aipu_init(&m);
        m.complete_one_at_a_time = true;
        TriPiNpuIoOps ops = make_mock_ops(&m);
        NpuDev d;
        tripi_npu_dev_init(&d, &ops);
        d.pipeline_enabled = true;
        CHECK(tripi_npu_dev_open(&d, NULL, 0) == 0, "open ok");
        TriPiNpuBufDesc bd = { 16384, 0, 0, 0, 0 };
        CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, &bd, 1, NULL, 0, NULL, NULL) == 0, "buf ok");

        TriPiNpuJobDesc jobs[4] = {
            { 0, 0,    1, TRIPI_NPU_JOB_DEP_MASK(0x0) }, /* J0: no deps */
            { 0, 1024, 1, TRIPI_NPU_JOB_DEP_MASK(0x1) }, /* J1: depends on J0 */
            { 0, 2048, 1, TRIPI_NPU_JOB_DEP_MASK(0x1) }, /* J2: depends on J0 */
            { 0, 3072, 1, TRIPI_NPU_JOB_DEP_MASK(0x6) }, /* J3: depends on J1 & J2 */
        };
        CHECK(tripi_npu_dev_run_jobs_dag(&d, jobs, 4, NULL) == 0, "diamond DAG ok");
        CHECK(m.max_q_seen == 2 && d.telemetry.max_inflight_observed == 2, "J1 & J2 ran concurrently (max_inflight=2)");
        uint64_t base = d.bufs[0].pa;
        CHECK(m.submit_order[0] == base + 0, "J0 submitted first");
        CHECK((m.submit_order[1] == base + 1024 && m.submit_order[2] == base + 2048), "J1 & J2 submitted second");
        CHECK(m.submit_order[3] == base + 3072, "J3 submitted last after J1 & J2");

        /* Same diamond DAG with pipeline_enabled=false -> strictly serial */
        tripi_npu_dev_reset_stats(&d);
        m.max_q_seen = 0;
        d.pipeline_enabled = false;
        CHECK(tripi_npu_dev_run_jobs_dag(&d, jobs, 4, NULL) == 0, "serial fallback ok");
        CHECK(m.max_q_seen == 1 && d.telemetry.pipelined_waves == 0, "pipeline_enabled=false forces serial");

        /* Cycle detection: J0 depends on J1, J1 depends on J0 -> -EINVAL, 0 submitted */
        d.pipeline_enabled = true;
        TriPiNpuJobDesc cyc[2] = {
            { 0, 0,    1, TRIPI_NPU_JOB_DEP_MASK(0x2) },
            { 0, 1024, 1, TRIPI_NPU_JOB_DEP_MASK(0x1) },
        };
        int prev_sub = m.n_submitted;
        CHECK(tripi_npu_dev_run_jobs_dag(&d, cyc, 2, NULL) == -EINVAL && m.n_submitted == prev_sub,
              "cycle rejected before submitting any job");

        tripi_npu_dev_close(&d);
        mock_aipu_cleanup_leaks(&m);
    }

    printf("ok (3) W3b DAG pipelining (serial legacy, independent wave, diamond DAG, toggle off, cycle reject)\n");
}

static void test_g4_kv_min_pos_contract(void) {
    CHECK(TRIPI_NPU_G4_POSB_MIN_POS_OFF == 16, "posb min_pos offset");
    CHECK(TRIPI_NPU_G4_POSB_WORDS == 64, "posb total words");

    TriPiNpuGemma4 npu;
    memset(&npu, 0, sizeof(npu));

    /* Legacy 16-word posb buffer must report kv_min_pos unsupported (fail-closed gate). */
    NpuBuf b_small;
    memset(&b_small, 0, sizeof(b_small));
    int32_t small_words[16];
    memset(small_words, 0, sizeof(small_words));
    b_small.va = (uint8_t *)small_words;
    b_small.nbytes = sizeof(small_words);
    npu.dev.bufs = &b_small;
    npu.dev.n_bufs = 1;
    npu.hdr.bid_posb = 0;
    CHECK(tripi_npu_g4_has_kv_min_pos(&npu) == 0, "legacy 16-word posb rejected");

    npu.hdr.bid_posb = -1;
    CHECK(tripi_npu_g4_has_kv_min_pos(&npu) == 0, "negative bid_posb rejected");

    /* 64-word posb buffer supports per-KV-owner kv_min_pos[0..31] at words [16..47]. */
    NpuBuf b_full;
    memset(&b_full, 0, sizeof(b_full));
    int32_t full_words[TRIPI_NPU_G4_POSB_WORDS];
    memset(full_words, 0, sizeof(full_words));
    b_full.va = (uint8_t *)full_words;
    b_full.nbytes = sizeof(full_words);
    npu.dev.bufs = &b_full;
    npu.dev.n_bufs = 1;
    npu.hdr.bid_posb = 0;
    CHECK(tripi_npu_g4_has_kv_min_pos(&npu) == 1, "64-word posb accepted");

    int32_t vals[24];
    for (int i = 0; i < 24; i++) vals[i] = 480;
    vals[5] = 0;
    vals[11] = -7;
    vals[17] = 0;
    vals[23] = 64;
    tripi_npu_g4_set_kv_min_pos(&npu, vals, 24);
    CHECK(npu.kv_min_pos[0] == 480, "non-injected local clamped to total_pos");
    CHECK(npu.kv_min_pos[5] == 0, "injected layer 5 min_pos=0");
    CHECK(npu.kv_min_pos[11] == 0, "negative min_pos clamped to 0");
    CHECK(npu.kv_min_pos[17] == 0, "injected layer 17 min_pos=0");
    CHECK(npu.kv_min_pos[23] == 64, "offset layer 23 min_pos=64");
    for (int i = 24; i < TRIPI_NPU_G4_MAX_KV_LAYERS; i++) {
        CHECK(npu.kv_min_pos[i] == 0, "tail slots zeroed");
    }

    int32_t big[40];
    for (int i = 0; i < 40; i++) big[i] = i + 1;
    tripi_npu_g4_set_kv_min_pos(&npu, big, 40);
    CHECK(npu.kv_min_pos[0] == 1 && npu.kv_min_pos[31] == 32, "oversized n_layers clamped");

    tripi_npu_g4_set_kv_min_pos(&npu, NULL, 0);
    for (int i = 0; i < TRIPI_NPU_G4_MAX_KV_LAYERS; i++) {
        CHECK(npu.kv_min_pos[i] == 0, "NULL/0 reset clears all slots");
    }

    /* P1-01 exact global-sink rebase floor check using the production helper. */
    const int32_t m_cases[] = { 0, 1, 32, 63, 64, 65, 200, 2048 };
    const int32_t s_cases[] = { 0, 64 };
    const int32_t sh_cases[] = { 128, 2500 };
    for (size_t mi = 0; mi < sizeof(m_cases) / sizeof(m_cases[0]); mi++) {
        int32_t m_val = m_cases[mi];
        for (size_t si = 0; si < sizeof(s_cases) / sizeof(s_cases[0]); si++) {
            int32_t s_glo = s_cases[si];
            for (size_t shi = 0; shi < sizeof(sh_cases) / sizeof(sh_cases[0]); shi++) {
                int32_t sh = sh_cases[shi];
                int32_t exp_swa = (m_val > sh) ? (m_val - sh) : 0;
                CHECK(tripi_g4_rebase_kv_min_pos(m_val, sh, s_glo, true) == exp_swa,
                      "local SWA rebase shifts uniformly and clamps at 0");
                int32_t floor_v = (s_glo > 0 && m_val < s_glo) ? m_val : (s_glo > 0 ? s_glo : 0);
                int32_t exp_glo = (exp_swa > floor_v) ? exp_swa : floor_v;
                CHECK(tripi_g4_rebase_kv_min_pos(m_val, sh, s_glo, false) == exp_glo,
                      "global rebase preserves invalid sink floor");
            }
        }
    }
    CHECK(tripi_g4_rebase_kv_min_pos(32, 128, 64, false) == 32, "partial sink stays invalid across rebase");
    CHECK(tripi_g4_rebase_kv_min_pos(2048, 2500, 64, false) == 64, "uninjected global keeps full sink invalid");
    CHECK(tripi_g4_rebase_kv_min_pos(200, 128, 64, false) == 72, "above-sink global shifts down cleanly");

    /* P2-03 tree mask validation and stale-entry clearing via tripi_npu_g4_run_graph. */
    TriPiG4GraphDesc gd;
    memset(&gd, 0, sizeof(gd));
    gd.kind = TRIPI_G4_GRAPH_FULL_35L;
    gd.real_m = 1;
    gd.n_jobs = 0;
    gd.n_patches = 0;
    npu.graphs = &gd;
    npu.n_graphs = 1;
    npu.hdr.n_graphs = 1;
    npu.hdr.bid_h_out = -1;
    npu.info.is_split = true;
    npu.dev.quarantined = false;
    MockAipu m;
    mock_aipu_init(&m);
    npu.dev.io = make_mock_ops(&m);

    /* Fill stale tree words to verify unused entries are cleared. */
    for (int i = 2; i < 16; i++) full_words[i] = 0x7777;
    uint8_t bad_short[2] = { 1, 2 };
    uint8_t bad_unaligned[5] = { 1, 2, 3, 4, 5 };
    uint8_t bad_oversize[60];
    memset(bad_oversize, 0x11, sizeof(bad_oversize));
    CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 10, 11, 10, bad_short, sizeof(bad_short), NULL) == -1,
          "short tree mask rejected");
    CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 10, 11, 10, bad_unaligned, sizeof(bad_unaligned), NULL) == -1,
          "unaligned tree mask rejected");
    CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 10, 11, 10, bad_oversize, sizeof(bad_oversize), NULL) == -1,
          "oversized tree mask rejected");

    int32_t valid_mask[2] = { 0x13, 0x29 };
    tripi_npu_g4_set_kv_min_pos(&npu, vals, 24);
    CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 10, 11, 10, (const uint8_t *)valid_mask, sizeof(valid_mask), NULL) == 0,
          "valid tree mask accepted");
    CHECK(full_words[0] == 10 && full_words[1] == 1, "pos0 and tree flag written");
    CHECK(full_words[2] == 0x13 && full_words[3] == 0x29, "valid tree mask copied");
    for (int i = 4; i < 16; i++) CHECK(full_words[i] == 0, "unused tree words cleared");
    CHECK(full_words[TRIPI_NPU_G4_POSB_MIN_POS_OFF + 0] == 480, "kv_min_pos[0] copied");
    CHECK(full_words[TRIPI_NPU_G4_POSB_MIN_POS_OFF + 23] == 64, "kv_min_pos[23] copied");

    CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 12, 13, 12, NULL, 0, NULL) == 0,
          "NULL tree mask accepted");
    CHECK(full_words[1] == 0, "tree flag cleared on NULL mask");
    for (int i = 2; i < 16; i++) CHECK(full_words[i] == 0, "stale tree words cleared on NULL mask");

    printf("ok (4) Gemma-4 per-layer kv_min_pos & tree-mask contract\n");
}

static void test_g4_attn_sculpt_posb_contract(void) {
    CHECK(TRIPI_NPU_G4_POSB_ROPE_SHIFT_OFF == 48, "posb rope_shift offset");
    CHECK(TRIPI_NPU_G4_POSB_BIAS_LEN_OFF == 49, "posb bias_len offset");
    CHECK(TRIPI_NPU_G4_POSB_BIAS_DATA_OFF == 64, "posb bias_data offset");

    TriPiNpuGemma4 npu;
    memset(&npu, 0, sizeof(npu));
    npu.info.global_kv_ring = 256;

    /* Legacy 64-word posb buffer MUST fail closed on attn_sculpt */
    NpuBuf b_legacy;
    memset(&b_legacy, 0, sizeof(b_legacy));
    int32_t legacy_words[TRIPI_NPU_G4_POSB_WORDS];
    memset(legacy_words, 0, sizeof(legacy_words));
    b_legacy.va = (uint8_t *)legacy_words;
    b_legacy.nbytes = sizeof(legacy_words);
    npu.dev.bufs = &b_legacy;
    npu.dev.n_bufs = 1;
    npu.hdr.bid_posb = 0;
    CHECK(tripi_npu_g4_has_kv_min_pos(&npu) == 1, "legacy 64-word still supports kv_min_pos");
    CHECK(tripi_npu_g4_has_attn_sculpt(&npu) == 0, "legacy 64-word posb rejects attn_sculpt");
    float one = 0.5f;
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 16, &one, 1) == -1, "set_attn_sculpt rejected on legacy posb");

    /* Expanded posb buffer (64 + global_kv_ring) * 4 bytes enables attn_sculpt */
    NpuBuf b_exp;
    memset(&b_exp, 0, sizeof(b_exp));
    int32_t exp_words[TRIPI_NPU_G4_POSB_BIAS_DATA_OFF + 256];
    memset(exp_words, 0, sizeof(exp_words));
    b_exp.va = (uint8_t *)exp_words;
    b_exp.nbytes = sizeof(exp_words);
    npu.dev.bufs = &b_exp;
    CHECK(tripi_npu_g4_has_attn_sculpt(&npu) == 1, "expanded posb supports attn_sculpt");

    /* Validation rejections: negative/OOB rope_shift, negative/OOB bias_len, NULL ptr, NaN/Inf/extreme */
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, -1, NULL, 0) == -1, "negative rope_shift rejected");
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 256, NULL, 0) == -1, "rope_shift >= ring rejected");
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 0, NULL, -1) == -1, "negative bias_len rejected");
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 0, NULL, 257) == -1, "bias_len > ring rejected");
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 0, NULL, 4) == -1, "NULL doc_bias with len>0 rejected");
    float bad_nan[2] = { 0.5f, NAN };
    float bad_inf[2] = { 0.5f, INFINITY };
    float bad_big[2] = { 0.5f, 129.0f };
    float ok_max[2]  = { -128.0f, 128.0f };
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 0, bad_nan, 2) == -1, "NaN doc_bias rejected");
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 0, bad_inf, 2) == -1, "Inf doc_bias rejected");
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 0, bad_big, 2) == -1, "|v|>128 doc_bias rejected");
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 0, ok_max, 2) == 0, "|v|==128 combined bias accepted");

    /* Hook minimal FULL_35L graph and verify live posb DMA sync + high-water zeroing */
    TriPiG4GraphDesc gd;
    memset(&gd, 0, sizeof(gd));
    gd.kind = TRIPI_G4_GRAPH_FULL_35L;
    gd.real_m = 1;
    gd.n_jobs = 0;
    gd.n_patches = 0;
    npu.graphs = &gd;
    npu.n_graphs = 1;
    npu.hdr.n_graphs = 1;
    npu.hdr.bid_h_out = -1;
    npu.info.is_split = true;
    npu.dev.quarantined = false;
    MockAipu m;
    mock_aipu_init(&m);
    npu.dev.io = make_mock_ops(&m);

    float pre_bias[8] = { 0.0f, 0.0f, 1.7f, 1.3f, 0.9f, 0.5f, 0.5f, 0.5f };
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 64, pre_bias, 8) == 0, "set pre-cite sculpt ok");
    CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 20, 21, 20, NULL, 0, NULL) == 0,
          "run_graph pre-cite ok");
    CHECK(exp_words[TRIPI_NPU_G4_POSB_ROPE_SHIFT_OFF] == 64, "rope_shift synced to posb[48]");
    CHECK(exp_words[TRIPI_NPU_G4_POSB_BIAS_LEN_OFF] == 8, "bias_len synced to posb[49]");
    const float *pb_f = (const float *)(exp_words + TRIPI_NPU_G4_POSB_BIAS_DATA_OFF);
    for (int i = 0; i < 8; i++) {
        CHECK(pb_f[i] == pre_bias[i], "pre_bias[i] synced bit-exact");
    }

    /* Live cite-lock update to shorter vector zeros stale tail [5..7] while preserving rope_shift */
    float post_bias[5] = { 1.5f, 0.75f, -1.0f, -1.0f, -1.0f };
    CHECK(tripi_npu_g4_set_attn_sculpt(&npu, 64, post_bias, 5) == 0, "set post-cite sculpt ok");
    CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 21, 22, 21, NULL, 0, NULL) == 0,
          "run_graph post-cite ok");
    CHECK(exp_words[TRIPI_NPU_G4_POSB_ROPE_SHIFT_OFF] == 64, "rope_shift preserved");
    CHECK(exp_words[TRIPI_NPU_G4_POSB_BIAS_LEN_OFF] == 5, "post bias_len synced");
    for (int i = 0; i < 5; i++) CHECK(pb_f[i] == post_bias[i], "post_bias[i] synced");
    for (int i = 5; i < 8; i++) CHECK(pb_f[i] == 0.0f, "stale tail[i] zeroed");

    /* Clear sculpt state and verify full zeroing on next run_graph */
    tripi_npu_g4_clear_attn_sculpt(&npu);
    CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 0, 1, 0, NULL, 0, NULL) == 0,
          "run_graph after clear ok");
    CHECK(exp_words[TRIPI_NPU_G4_POSB_ROPE_SHIFT_OFF] == 0, "rope_shift cleared");
    CHECK(exp_words[TRIPI_NPU_G4_POSB_BIAS_LEN_OFF] == 0, "bias_len cleared");
    for (int i = 0; i < 8; i++) CHECK(pb_f[i] == 0.0f, "bias[i] cleared after clear_attn_sculpt");

    free(npu.doc_bias);
    npu.doc_bias = NULL;
    printf("ok (5) Gemma-4 p10b attn_sculpt posb expansion, validation & DMA sync contract\n");
}

static size_t build_valid_anima_tnpu(uint8_t *buf, size_t cap,
                                     TriPiAnimaBundleHeader **out_hdr,
                                     TriPiNpuBufDesc **out_bufs,
                                     TriPiNpuReloc **out_relocs,
                                     TriPiAnimaGraphDesc **out_graphs,
                                     TriPiNpuJobDesc **out_jobs) {
    memset(buf, 0, cap);
    size_t off_bufs    = sizeof(TriPiAnimaBundleHeader);
    size_t off_relocs  = off_bufs + 3u * sizeof(TriPiNpuBufDesc);
    size_t off_graphs  = off_relocs + 1u * sizeof(TriPiNpuReloc);
    size_t off_jobs    = off_graphs + 1u * sizeof(TriPiAnimaGraphDesc);
    size_t off_payload = off_jobs + 1u * sizeof(TriPiNpuJobDesc);
    size_t total       = off_payload + 64u;
    CHECK(total <= cap, "build_valid_anima_tnpu cap");

    TriPiAnimaBundleHeader *h = (TriPiAnimaBundleHeader *)buf;
    memcpy(h->magic, TRIPI_NPU_ANIMA_MAGIC, 8);
    h->version         = 1u;
    h->header_bytes    = (uint32_t)sizeof(TriPiAnimaBundleHeader);
    h->nl              = 2;
    h->fmt             = TRIPI_NPU_ANIMA_FMT_Q8;
    for (int s = 0; s < 4; s++) {
        h->k_dim[s] = 16;
        h->n_npu[s] = 16;
        h->n_cpu[s] = 0;
    }
    h->pack_bytes      = 4096ULL;
    h->n_bufs          = 3u;
    h->n_relocs        = 1u;
    h->n_tiles         = 1u;
    h->tiles[0]        = 48;
    h->n_graphs        = 1u;
    h->n_jobs          = 1u;
    h->bid_gm          = -1;
    h->bid_x_in        = 1;
    h->bid_y_out       = 2;
    h->preload_tcb_bid = -1;
    h->off_bufs        = (uint64_t)off_bufs;
    h->off_relocs      = (uint64_t)off_relocs;
    h->off_graphs      = (uint64_t)off_graphs;
    h->off_jobs        = (uint64_t)off_jobs;
    h->off_payload     = (uint64_t)off_payload;

    TriPiNpuBufDesc *bufs = (TriPiNpuBufDesc *)(buf + off_bufs);
    bufs[0].nbytes = 4096u; bufs[0].flags = TRIPI_NPU_BFLAG_HAS_INIT; bufs[0].init_off = 0u; bufs[0].init_len = 64u;
    bufs[1].nbytes = 4096u;
    bufs[2].nbytes = 4096u;

    TriPiNpuReloc *relocs = (TriPiNpuReloc *)(buf + off_relocs);
    relocs[0] = (TriPiNpuReloc){ 0u, 0u, TRIPI_NPU_RELOC_BUF_ASID0_U32, 1u, 0u };

    TriPiAnimaGraphDesc *graphs = (TriPiAnimaGraphDesc *)(buf + off_graphs);
    graphs[0].par = 0; graphs[0].mat_idx = TRIPI_ANIMA_MAT_QKV; graphs[0].tile_m = 48;
    graphs[0].job_first = 0u; graphs[0].n_jobs = 1u;

    TriPiNpuJobDesc *jobs = (TriPiNpuJobDesc *)(buf + off_jobs);
    jobs[0] = (TriPiNpuJobDesc){ 0u, 0u, 1u, 0u }; /* 4 * 128 = 512 <= 4096 */

    if (out_hdr)    *out_hdr    = h;
    if (out_bufs)   *out_bufs   = bufs;
    if (out_relocs) *out_relocs = relocs;
    if (out_graphs) *out_graphs = graphs;
    if (out_jobs)   *out_jobs   = jobs;
    return total;
}

static void test_c3_anima_validator_and_submit_tcb_bounds(void) {
    uint8_t img[4096];
    TriPiAnimaBundleHeader *h = NULL;
    TriPiNpuBufDesc *bufs = NULL;
    TriPiNpuReloc *relocs = NULL;
    TriPiAnimaGraphDesc *graphs = NULL;
    TriPiNpuJobDesc *jobs = NULL;
    char err[256] = {0};

    size_t sz = build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) == 0,
          "C3: valid synthetic TNPU0005 bundle accepted");

    /* 1. Section offset u64 overflow */
    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    h->off_bufs = UINT64_MAX - 8ULL;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "C3: overflowing off_bufs rejected");

    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    h->off_jobs = UINT64_MAX - 8ULL;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "C3: overflowing off_jobs rejected");

    /* 2. Job TCB chain OOB & bad tcb_bid */
    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    jobs[0].tcb_off = 4096u - 256u; /* needs 512B for (3 + 1) * 128 */
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "C3: job TCB chain exceeding buf nbytes rejected");

    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    jobs[0].tcb_bid = 99u;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "C3: job OOB tcb_bid rejected");

    /* 3. Preload TCB chain OOB */
    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    h->gm_text_pages   = 1u;
    h->preload_tcb_bid = 0;
    h->preload_tcb_off = 3840u;
    h->preload_ntasks  = 1u; /* 3840 + 512 = 4352 > 4096 */
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "C3: OOB preload TCB chain rejected");

    /* 4. Relocation OOB dst_off and OOB src_id */
    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    relocs[0].dst_off = 4096u;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "C3: OOB reloc dst_off rejected");

    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    relocs[0].src_id = 99u;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "C3: OOB reloc src_id rejected");

    /* 5. Graph job_first + n_jobs u32 overflow */
    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    graphs[0].job_first = UINT32_MAX;
    graphs[0].n_jobs    = 2u;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "C3: overflowing graph job_first+n_jobs rejected");

    /* 6. Defense-in-depth tripi_npu_dev_submit_job() TCB bounds check */
    MockAipu m;
    mock_aipu_init(&m);
    TriPiNpuIoOps ops = make_mock_ops(&m);
    NpuDev d;
    tripi_npu_dev_init(&d, &ops);
    CHECK(tripi_npu_dev_open(&d, err, sizeof(err)) == 0, "C3: mock dev open");
    TriPiNpuBufDesc bd = { 4096u, 0u, 0u, 0u, 0u };
    CHECK(tripi_npu_dev_alloc_and_reloc_dir(&d, &bd, 1, NULL, 0, NULL, NULL) == 0, "C3: mock buf alloc");

    uint64_t jid = 0;
    CHECK(tripi_npu_dev_submit_job(&d, 1u, 0u, 1u, &jid) == -1 && m.n_submitted == 0,
          "C3: submit_job rejects tcb_bid >= n_bufs");
    CHECK(tripi_npu_dev_submit_job(&d, 0u, 3840u, 1u, &jid) == -1 && m.n_submitted == 0,
          "C3: submit_job rejects tcb_off + (3+ntasks)*128 > nbytes");
    CHECK(tripi_npu_dev_submit_job(&d, 0u, UINT32_MAX - 64u, 1u, &jid) == -1 && m.n_submitted == 0,
          "C3: submit_job rejects u32-wrapping tcb_off");
    CHECK(tripi_npu_dev_submit_job(&d, 0u, 0u, 0u, &jid) == -1 && m.n_submitted == 0,
          "C3: submit_job rejects ntasks == 0");
    CHECK(tripi_npu_dev_submit_job(&d, 0u, 0u, 65537u, &jid) == -1 && m.n_submitted == 0,
          "C3: submit_job rejects ntasks > 65536");
    CHECK(tripi_npu_dev_submit_and_wait(&d, 0u, 0u, 1u) == 0 && m.n_submitted == 1,
          "C3: valid submit_job succeeds after negative checks");

    tripi_npu_dev_close(&d);
    mock_aipu_cleanup_leaks(&m);
    printf("ok (6) C3 Anima TNPU0005 validator bounds/overflow & tripi_npu_dev_submit_job TCB checks\n");
}

typedef struct {
    NpuDev *d;
    int     role;
} C8StatsRaceArg;

static void *c8_stats_quarantine_thread(void *arg) {
    C8StatsRaceArg *a = (C8StatsRaceArg *)arg;
    for (int i = 0; i < 500; i++) {
        if (a->role == 0) {
            tripi_npu_dev_add_exec_s(a->d, 0.001);
            if (i == 250) tripi_npu_dev_quarantine(a->d, -2);
        } else if (a->role == 1) {
            TriPiNpuMoeStats st;
            tripi_npu_dev_get_stats(a->d, &st);
            (void)tripi_npu_dev_is_quarantined(a->d);
            (void)tripi_npu_dev_sticky_err(a->d);
        } else {
            if ((i & 7) == 0) tripi_npu_dev_reset_stats(a->d);
            (void)tripi_npu_dev_is_quarantined(a->d);
        }
    }
    return NULL;
}

static void test_c4_g4_dma_bounds_and_c8_concurrent_stats_quarantine(void) {
    /* C4: tripi_npu_g4_run_graph rejects undersized / NULL / OOB bid_posb and OOB patches */
    {
        TriPiNpuGemma4 npu;
        memset(&npu, 0, sizeof(npu));
        TriPiG4GraphDesc gd;
        memset(&gd, 0, sizeof(gd));
        gd.kind = TRIPI_G4_GRAPH_FULL_35L;
        gd.real_m = 1;
        npu.graphs = &gd;
        npu.n_graphs = 1;
        npu.hdr.n_graphs = 1;
        npu.hdr.bid_h_out = -1;
        npu.info.is_split = true;

        uint8_t tiny[32];
        memset(tiny, 0, sizeof(tiny));
        NpuBuf b_tiny;
        memset(&b_tiny, 0, sizeof(b_tiny));
        b_tiny.va = tiny;
        b_tiny.nbytes = sizeof(tiny); /* < 64B required for pb[0..15] */
        npu.dev.bufs = &b_tiny;
        npu.dev.n_bufs = 1;
        npu.hdr.bid_posb = 0;
        CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 0, 1, 0, NULL, 0, NULL) == -1,
              "C4: undersized bid_posb (< 64B) rejected without OOB write");

        b_tiny.va = NULL;
        b_tiny.nbytes = 256u;
        CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 0, 1, 0, NULL, 0, NULL) == -1,
              "C4: NULL bid_posb VA rejected");

        npu.hdr.bid_posb = 5;
        CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 0, 1, 0, NULL, 0, NULL) == -1,
              "C4: OOB bid_posb >= n_bufs rejected");

        /* Runtime patch OOB dst_off check */
        int32_t valid_posb[16];
        memset(valid_posb, 0, sizeof(valid_posb));
        b_tiny.va = (uint8_t *)valid_posb;
        b_tiny.nbytes = sizeof(valid_posb);
        npu.hdr.bid_posb = 0;
        TriPiNpuRuntimePatch bad_patch;
        memset(&bad_patch, 0, sizeof(bad_patch));
        bad_patch.dst_bid = 0;
        bad_patch.dst_off = 62u; /* + 4B > 64B */
        bad_patch.patch_kind = TRIPI_G4_PATCH_POS_U32;
        npu.patches = &bad_patch;
        npu.n_patches = 1;
        gd.patch_first = 0;
        gd.n_patches = 1;
        CHECK(tripi_npu_g4_run_graph(&npu, TRIPI_G4_GRAPH_FULL_35L, 1, 0, 1, 0, NULL, 0, NULL) == -1,
              "C4: OOB runtime patch dst_off rejected");
    }

    /* C8(a) / Codex #8: Concurrent atomic quarantine + mutex-protected stats & reset (TSan) */
    {
        NpuDev d;
        tripi_npu_dev_init(&d, NULL);
        pthread_t th[3];
        C8StatsRaceArg args[3] = { { &d, 0 }, { &d, 1 }, { &d, 2 } };
        for (int i = 0; i < 3; i++) {
            CHECK(pthread_create(&th[i], NULL, c8_stats_quarantine_thread, &args[i]) == 0,
                  "C8a: spawn stats/quarantine thread");
        }
        for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
        CHECK(tripi_npu_dev_is_quarantined(&d) && tripi_npu_dev_sticky_err(&d) == -2,
              "C8a: atomic quarantine & sticky_err observed consistently");
        tripi_npu_dev_close(&d);
    }

    printf("ok (7) C4 Gemma-4 DMA bounds & C8(a) concurrent atomic quarantine + stats TSan safety\n");
}

static void test_m6_anima_npu_hardening(void) {
    uint8_t img[4096];
    TriPiAnimaBundleHeader *h = NULL;
    TriPiNpuBufDesc *bufs = NULL;
    TriPiNpuReloc *relocs = NULL;
    TriPiAnimaGraphDesc *graphs = NULL;
    TriPiNpuJobDesc *jobs = NULL;
    char err[256] = {0};

    /* 1. Undersized bid_x_in / bid_y_out against max_tile * max(k_dim/n_npu) * 4 */
    size_t sz = build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    /* max_tile=48, k_dim=16 -> 3072B required; shrink to 3071B */
    bufs[1].nbytes = 3071u;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "M6: undersized bid_x_in rejected");

    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    bufs[2].nbytes = 3071u;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "M6: undersized bid_y_out rejected");

    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    h->k_dim[0] = 0;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "M6: zero k_dim rejected");

    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    h->n_npu[2] = 0;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "M6: zero n_npu rejected");

    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    h->tiles[0] = 0;
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "M6: zero tile_m in tiles[] rejected");

    build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
    graphs[0].tile_m = 96; /* > max_tile=48 */
    CHECK(tripi_npu_anima_validate_buffer(img, sz, NULL, err, sizeof(err)) != 0,
          "M6: graph tile_m > max_tile rejected");

    /* 2. File-open hardening: non-regular FIFO / directory + path truncation */
    {
        char tmp_dir[] = "/tmp/tripi_m6_anima_XXXXXX";
        CHECK(mkdtemp(tmp_dir) != NULL, "M6: mkdtemp");

        /* FIFO at tripi_anima.tnpu must fail immediately without blocking (O_NONBLOCK + S_ISREG) */
        char tnpu_path[512];
        snprintf(tnpu_path, sizeof(tnpu_path), "%s/tripi_anima.tnpu", tmp_dir);
        CHECK(mkfifo(tnpu_path, 0600) == 0, "M6: mkfifo tripi_anima.tnpu");
        CHECK(tripi_npu_anima_validate_dir(tmp_dir, NULL, err, sizeof(err)) != 0,
              "M6: validate_dir rejects FIFO tripi_anima.tnpu without hanging");
        unlink(tnpu_path);

        /* Valid tripi_anima.tnpu + FIFO at L0_npu.bin must fail S_ISREG check without hanging */
        build_valid_anima_tnpu(img, sizeof(img), &h, &bufs, &relocs, &graphs, &jobs);
        h->nl = 1;
        FILE *fp = fopen(tnpu_path, "wb");
        CHECK(fp != NULL && fwrite(img, 1u, sz, fp) == sz, "M6: write valid tripi_anima.tnpu");
        fclose(fp);
        char w0_path[512];
        snprintf(w0_path, sizeof(w0_path), "%s/L0_npu.bin", tmp_dir);
        CHECK(mkfifo(w0_path, 0600) == 0, "M6: mkfifo L0_npu.bin");
        CHECK(tripi_npu_anima_validate_dir(tmp_dir, NULL, err, sizeof(err)) != 0,
              "M6: validate_dir rejects FIFO L0_npu.bin without hanging");
        unlink(w0_path);

        /* Overly long directory path triggers snprintf truncation rejection */
        char long_dir[1100];
        memset(long_dir, 'a', sizeof(long_dir) - 1u);
        long_dir[0] = '/';
        long_dir[sizeof(long_dir) - 1u] = '\0';
        CHECK(tripi_npu_anima_validate_dir(long_dir, NULL, err, sizeof(err)) != 0,
              "M6: validate_dir rejects truncated path");

        unlink(tnpu_path);
        rmdir(tmp_dir);
    }

    /* 3. submit_async & wait validate tile_m in (0, max_tile] */
    {
        TriPiNpuAnima npu;
        memset(&npu, 0, sizeof(npu));
        tripi_npu_dev_init(&npu.dev, NULL);
        pthread_mutex_init(&npu.mu, NULL);
        pthread_cond_init(&npu.cv_go, NULL);
        pthread_cond_init(&npu.cv_done, NULL);
        npu.hdr.nl = 2;
        npu.hdr.bid_x_in = 0;
        npu.hdr.bid_y_out = 1;
        for (int s = 0; s < 4; s++) {
            npu.hdr.k_dim[s] = 16;
            npu.hdr.n_npu[s] = 16;
        }
        npu.info.max_tile = 48;
        float xbuf[48 * 16];
        float ybuf[48 * 16];
        memset(xbuf, 0, sizeof(xbuf));
        memset(ybuf, 0, sizeof(ybuf));
        npu.info.va_x_in  = xbuf;
        npu.info.va_y_out = ybuf;
        NpuBuf dev_bufs[2];
        memset(dev_bufs, 0, sizeof(dev_bufs));
        dev_bufs[0].va = (uint8_t *)xbuf; dev_bufs[0].nbytes = sizeof(xbuf);
        dev_bufs[1].va = (uint8_t *)ybuf; dev_bufs[1].nbytes = sizeof(ybuf);
        npu.dev.bufs   = dev_bufs;
        npu.dev.n_bufs = 2;

        CHECK(tripi_npu_anima_submit_async(&npu, 0, TRIPI_ANIMA_MAT_QKV, 0) == -1,
              "M6: submit_async rejects tile_m == 0");
        CHECK(tripi_npu_anima_submit_async(&npu, 0, TRIPI_ANIMA_MAT_QKV, -12) == -1,
              "M6: submit_async rejects negative tile_m");
        CHECK(tripi_npu_anima_submit_async(&npu, 0, TRIPI_ANIMA_MAT_QKV, 49) == -1,
              "M6: submit_async rejects tile_m > max_tile");

        /* Simulate corrupted done_tile > max_tile in wait() */
        npu.done_kind = 2;
        npu.done_mat  = TRIPI_ANIMA_MAT_QKV;
        npu.done_tile = 96;
        npu.last_dt   = 0.001;
        CHECK(tripi_npu_anima_wait(&npu) < 0.0,
              "M6: wait rejects done_tile > max_tile");

        /* Valid done_tile <= max_tile succeeds */
        npu.done_kind = 2;
        npu.done_mat  = TRIPI_ANIMA_MAT_QKV;
        npu.done_tile = 48;
        npu.last_dt   = 0.002;
        CHECK(tripi_npu_anima_wait(&npu) > 0.0,
              "M6: wait accepts valid done_tile <= max_tile");

        npu.dev.bufs = NULL;
        npu.dev.n_bufs = 0;
        pthread_mutex_destroy(&npu.mu);
        pthread_cond_destroy(&npu.cv_go);
        pthread_cond_destroy(&npu.cv_done);
        tripi_npu_dev_close(&npu.dev);
    }

    printf("ok (8) M6 Anima NPU X/Y DMA capacity validation, FIFO/path hardening & tile_m bounds\n");
}

int main(void) {
    test_core_alloc_reloc_and_slot_map();
    test_wait_fallback_timeout_and_quarantine();
    test_w3b_dag_pipelining();
    test_g4_kv_min_pos_contract();
    test_g4_attn_sculpt_posb_contract();
    test_c3_anima_validator_and_submit_tcb_bounds();
    test_c4_g4_dma_bounds_and_c8_concurrent_stats_quarantine();
    test_m6_anima_npu_hardening();
    printf("ALL PASS (8 groups)\n");
    return 0;
}
