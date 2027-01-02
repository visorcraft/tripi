/*
 * test_sched_unit.c - host-native white-box unit test for csrc/tripi_scheduler.c
 *   W9.2 adaptive batch size  -> sched_adaptive_pick_class / sched_adaptive_admission_cap_locked
 *   W9.3 allocation-free SSE queue -> req_push_piece / tripi_sched_req_pop_chunk / drain_chunks
 *
 * The scheduler translation unit is #included so its static code can be driven without an engine.
 * Every unresolved project symbol is satisfied by generated stubs (tests/host/sched_gen_stubs.sh,
 * from `nm -u`). malloc/calloc/realloc/free and pthread_cond_broadcast are linker-wrapped and
 * counted per thread.
 *
 * Not part of tripi-test (duplicate symbols) and never built for the board: run it with
 *   make test-sched-unit                       (ASan+UBSan+LSan, 40-seed sweep, TSan)
 *   tests/host/run_sched_unit.sh [seed] [group] (one differential seed / one group from k_groups)
 *   tests/host/mutate.sh                       (the suite must fail on 12 seeded scheduler defects)
 */
#define _GNU_SOURCE
#include "tripi_req_opts.c"
#include "tripi_scheduler.c"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---------------------------------------------------------------- wrappers */
static __thread unsigned long t_allocs;
static __thread int           t_allocs_until_fail = -1; /* >= 0: let this many succeed, then fail exactly ONE */
static __thread int           t_in_wrap;
static __thread void        (*t_on_calloc_hook)(void);

void *__real_malloc(size_t);
void *__real_calloc(size_t, size_t);
void *__real_realloc(void *, size_t);
void  __real_free(void *);

static int alloc_fail(void) { /* counts one allocation; returns 1 if it is the one that must fail */
    if (t_in_wrap) return 0;
    t_in_wrap = 1;
    t_allocs++;
    t_in_wrap = 0;
    if (t_allocs_until_fail == 0) { t_allocs_until_fail = -1; return 1; }
    if (t_allocs_until_fail > 0) t_allocs_until_fail--;
    return 0;
}
void *__wrap_malloc(size_t n)              { return alloc_fail() ? NULL : __real_malloc(n); }
void *__wrap_calloc(size_t a, size_t b) {
    if (t_on_calloc_hook) {
        void (*fn)(void) = t_on_calloc_hook;
        t_on_calloc_hook = NULL;
        fn();
    }
    return alloc_fail() ? NULL : __real_calloc(a, b);
}
void *__wrap_realloc(void *p, size_t n)    { return alloc_fail() ? NULL : __real_realloc(p, n); }
void  __wrap_free(void *p)                 { __real_free(p); }

int __real_pthread_cond_broadcast(pthread_cond_t *);
static pthread_cond_t      *g_watch_cond;        /* owner wake_cv under observation */
static _Atomic unsigned long g_owner_wakes;
int __wrap_pthread_cond_broadcast(pthread_cond_t *c) {
    if (g_watch_cond && c == g_watch_cond) atomic_fetch_add(&g_owner_wakes, 1UL);
    return __real_pthread_cond_broadcast(c);
}

/* ---------------------------------------------------------------- harness */
#define CHECK(cond, ...) do { if (!(cond)) { \
    fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

static TriPiScheduler g_owner;

static void owner_init(TriPiScheduler *s) {
    memset(s, 0, sizeof(*s));
    pthread_mutex_init(&s->mu, NULL);
    sched_cond_init_monotonic(&s->wake_cv);
    pthread_cond_init(&s->excl_cv, NULL);
    sched_cond_init_monotonic(&s->timer_cv);
    s->timer_cv_init = true;
    atomic_init(&s->stop, false);
    atomic_init(&s->waiting_batch_atomic, 0);
    atomic_init(&s->eff_batch_atomic, 1);
    s->adaptive_class   = -1;
    s->adaptive_cand    = -1;
    s->starvation_limit = TRIPI_SCHED_STARVATION_MAX_TURNS;
}

static void owner_destroy(TriPiScheduler *s) {
    if (s->timer_cv_init) {
        pthread_cond_destroy(&s->timer_cv);
        s->timer_cv_init = false;
    }
    pthread_cond_destroy(&s->excl_cv);
    pthread_cond_destroy(&s->wake_cv);
    pthread_mutex_destroy(&s->mu);
}

/* Hand-built request: same fields submit() sets, same storage init (sse_ring_init), freed by the
 * scheduler's own req_destroy(). */
static TriPiSchedReq *mk_req(size_t high, size_t hard, int stall_ms) {
    TriPiSchedReq *r = (TriPiSchedReq *)calloc(1, sizeof(TriPiSchedReq));
    CHECK(r != NULL, "calloc request");
    r->owner             = &g_owner;
    r->stream            = true;
    r->slot_id           = -1;
    r->pinned_entry_idx  = -1;
    r->high_water_bytes  = high;
    r->hard_water_bytes  = hard;
    r->stall_deadline_ms = stall_ms;
    r->wake_efd          = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    CHECK(r->wake_efd >= 0, "eventfd");
    pthread_mutex_init(&r->mu, NULL);
    pthread_cond_init(&r->done_cv, NULL);
    sched_cond_init_monotonic(&r->drain_cv);
    CHECK(sse_ring_init(r, hard) == 0, "sse_ring_init");
    return r;
}

static bool req_is_paused(TriPiSchedReq *r) {
    pthread_mutex_lock(&r->mu);
    bool p = r->paused;
    pthread_mutex_unlock(&r->mu);
    return p;
}

/* Drain sink: per-byte expected streams (a multi-byte fragment stamps its tok id on every byte). */
#define OUT_MAX (1u << 20)
static unsigned char g_out[OUT_MAX];
static int32_t       g_otok[OUT_MAX];
static size_t        g_on;

static void drain_cb(int32_t tok_id, const char *data, size_t len, void *user) {
    int *calls = (int *)user;
    (*calls)++;
    CHECK(g_on + len <= OUT_MAX, "sink overflow");
    CHECK(len == 0 || data[len] == '\0', "drain data must stay NUL-terminated");
    memcpy(g_out + g_on, data, len);
    for (size_t i = 0; i < len; i++) g_otok[g_on + i] = tok_id;
    g_on += len;
}

static uint32_t g_rng = 12345u;
static uint32_t rnd(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng >> 8;
}

/* ================================================================= (1) push/drain */
/* 100,000 one-byte fragments; queue kept shallow by interleaved drains. After warm-up every push
 * and every drain must perform ZERO heap allocations, and the byte + tok streams must be identical. */
static void test_push_drain_zero_alloc(void) {
    enum { N = 100000, WARM = 1000, DRAIN_EVERY = 4000 };
    TriPiSchedReq *r = mk_req(1u << 20, 1u << 20, 5000);
    int calls = 0;
    g_on = 0;
    CHECK(tripi_sched_req_drain_chunks(r, drain_cb, &calls) == 0 && calls == 0, "empty+running -> 0");

    unsigned long push_allocs = 0, drain_allocs = 0;
    size_t pending = 0;
    for (int i = 0; i < N; i++) {
        if (pending == DRAIN_EVERY) {
            unsigned long a0 = t_allocs;
            calls = 0;
            int drc = tripi_sched_req_drain_chunks(r, drain_cb, &calls);
            drain_allocs += t_allocs - a0;
            CHECK(drc == DRAIN_EVERY && calls == DRAIN_EVERY, "drain delivered %d/%d", drc, calls);
            pending = 0;
        }
        char c = (char)('a' + (i % 26));
        unsigned long a0 = t_allocs;
        CHECK(req_push_piece(r, (int32_t)(i % 1000003), &c, 1), "push %d", i);
        if (i >= WARM) push_allocs += t_allocs - a0;
        pending++;
    }
    /* N is a multiple of DRAIN_EVERY: the last interval is still queued and needs one more drain */
    calls = 0;
    unsigned long a1 = t_allocs;
    int drc = tripi_sched_req_drain_chunks(r, drain_cb, &calls);
    drain_allocs += t_allocs - a1;
    CHECK(drc == DRAIN_EVERY && calls == DRAIN_EVERY, "tail drain delivered %d/%d", drc, calls);
    CHECK(tripi_sched_req_drain_chunks(r, drain_cb, &calls) == 0, "tail empty");

    CHECK(g_on == N, "delivered %zu of %d", g_on, N);
    for (int i = 0; i < N; i++) {
        CHECK(g_out[i] == (unsigned char)('a' + (i % 26)), "byte %d", i);
        CHECK(g_otok[i] == (int32_t)(i % 1000003), "tok %d", i);
    }
    CHECK(push_allocs == 0, "%lu allocations during %d pushes after warm-up", push_allocs, N - WARM);
    CHECK(drain_allocs == 0, "%lu allocations during drains", drain_allocs);
    CHECK(r->sse_fcount == 0 && r->queued_bytes == 0, "queue empty after full drain");
    req_destroy(r);
    printf("ok (1a) 100,000 one-byte fragments: identical bytes+tok_ids, 0 allocations/push after warm-up, 0/drain\n");
}

/* Deep queue: 100,000 fragments (1..17 bytes) with NO drain, then one drain. The index ring must
 * grow geometrically only (a handful of reallocs, never one per fragment) and nothing may be lost. */
static void test_deep_queue_geometric(void) {
    enum { N = 100000, MARK = 70000 };
    TriPiSchedReq *r = mk_req(1u << 20, 1u << 20, 5000);
    static unsigned char expb[OUT_MAX];
    static int32_t       expt[OUT_MAX];
    size_t en = 0;
    unsigned long a0 = t_allocs, am = 0;
    for (int i = 0; i < N; i++) {
        char buf[17];
        size_t len = 1u + (size_t)(i % 17);
        int32_t tok = (int32_t)(i % 4096);
        for (size_t k = 0; k < len; k++) buf[k] = (char)((unsigned char)(i * 7 + (int)k) ^ 0x5Au);
        if (i == MARK) am = t_allocs;
        CHECK(req_push_piece(r, tok, buf, len), "push %d", i);
        memcpy(expb + en, buf, len);
        for (size_t k = 0; k < len; k++) expt[en + k] = tok;
        en += len;
    }
    unsigned long total = t_allocs - a0, tail = t_allocs - am;
    CHECK(total <= 6, "deep push made %lu allocations (expected geometric growth only)", total);
    CHECK(tail == 0, "%lu allocations in the last %d pushes (rings already sized)", tail, N - MARK);
    CHECK(r->sse_fcount == N && r->queued_bytes == en, "queued %u frags / %zu bytes", r->sse_fcount, r->queued_bytes);
    CHECK(!req_is_paused(r), "below high water");

    g_on = 0;
    int calls = 0;
    for (;;) {
        int drc = tripi_sched_req_drain_chunks(r, drain_cb, &calls);
        if (drc <= 0) { CHECK(drc == 0, "still running -> 0, got %d", drc); break; }
    }
    CHECK(calls == N && g_on == en, "delivered %d frags / %zu bytes of %d / %zu", calls, g_on, N, en);
    CHECK(memcmp(g_out, expb, en) == 0, "byte stream mismatch");
    CHECK(memcmp(g_otok, expt, en * sizeof(int32_t)) == 0, "tok stream mismatch");
    CHECK(r->sse_fcount == 0 && r->queued_bytes == 0, "queue empty after full drain");
    req_destroy(r);
    printf("ok (1b) deep queue 100,000 frags / %zu bytes: %lu geometric growths, 0 allocs in last %d pushes, stream identical\n",
           en, total, N - MARK);
}

/* Differential test against a simple model on deliberately tiny rings, forcing byte wrap-around,
 * index wrap-around and BOTH growth paths (incl. offset rebasing). */
static void test_tiny_ring_differential(void) {
    enum { OPS = 300000, MCAP = 4000, MLEN = 40 };
    TriPiSchedReq *r = mk_req(1u << 30, 1u << 30, 5000);
    free(r->sse_buf);
    r->sse_buf  = (uint8_t *)malloc(64);
    r->sse_cap  = 64;
    r->sse_wpos = 0;
    free(r->sse_frag);
    r->sse_frag = (SseFrag *)malloc(4 * sizeof(SseFrag));
    r->sse_fcap = 4;
    CHECK(r->sse_buf && r->sse_frag, "tiny rings");

    static unsigned char mdata[MCAP][MLEN];
    static uint8_t       mlen[MCAP];
    static int32_t       mtok[MCAP];
    int mhead = 0, mcount = 0;
    size_t mbytes = 0;
    /* pop_chunk mallocs its caller-owned copy by contract: count only push/drain allocations */
    unsigned long push_allocs = 0, drain_allocs = 0;

    for (int op = 0; op < OPS; op++) {
        uint32_t x = rnd() % 100;
        if (mcount >= MCAP - MLEN) x = 90; /* keep the model bounded: force a consumer op */
        if (x < 55) {
            size_t len = 1u + (size_t)(rnd() % MLEN);
            char buf[MLEN];
            for (size_t k = 0; k < len; k++) buf[k] = (char)(rnd() & 0xFFu);
            int32_t tok = (int32_t)(rnd() % 1000);
            unsigned long a0 = t_allocs;
            CHECK(req_push_piece(r, tok, buf, len), "push op %d", op);
            push_allocs += t_allocs - a0;
            int slot = (mhead + mcount) % MCAP;
            memcpy(mdata[slot], buf, len);
            mlen[slot] = (uint8_t)len;
            mtok[slot] = tok;
            mcount++;
            mbytes   += len;
        } else if (x < 80) {
            int32_t tok = -5;
            char *cp = NULL;
            size_t len = 999;
            int rc = tripi_sched_req_pop_chunk(r, &tok, &cp, &len);
            if (mcount == 0) {
                CHECK(rc == 0 && cp == NULL && len == 0 && tok == -1, "pop on empty running -> 0");
                continue;
            }
            CHECK(rc == 1 && len == mlen[mhead] && tok == mtok[mhead], "pop header op %d", op);
            CHECK(memcmp(cp, mdata[mhead], len) == 0 && cp[len] == '\0', "pop payload op %d", op);
            free(cp);
            mbytes -= mlen[mhead];
            mhead = (mhead + 1) % MCAP;
            mcount--;
        } else {
            int calls = 0;
            g_on = 0;
            unsigned long a0 = t_allocs;
            int drc = tripi_sched_req_drain_chunks(r, drain_cb, &calls);
            drain_allocs += t_allocs - a0;
            CHECK(drc == mcount && calls == mcount, "drain %d vs model %d (op %d)", drc, mcount, op);
            CHECK(g_on == mbytes, "drained %zu bytes vs model %zu (op %d)", g_on, mbytes, op);
            size_t o = 0;
            for (int i = 0; i < mcount; i++) {
                int slot = (mhead + i) % MCAP;
                CHECK(memcmp(g_out + o, mdata[slot], mlen[slot]) == 0, "drain bytes op %d frag %d", op, i);
                for (size_t k = 0; k < mlen[slot]; k++) CHECK(g_otok[o + k] == mtok[slot], "drain tok op %d", op);
                o += mlen[slot];
            }
            mhead = 0; mcount = 0; mbytes = 0;
        }
        CHECK(r->queued_bytes == mbytes && r->sse_fcount == (uint32_t)mcount, "invariant op %d", op);
        CHECK(r->sse_wpos < r->sse_cap && r->queued_bytes <= r->sse_cap, "ring bounds op %d", op);
    }
    unsigned long allocs = push_allocs + drain_allocs;
    CHECK(drain_allocs == 0, "%lu allocations inside drain_chunks", drain_allocs);
    CHECK(allocs < 1000, "%lu push/drain allocations over %d ops (growth only)", allocs, OPS);
    g_on = 0;
    int calls = 0;
    CHECK(tripi_sched_req_drain_chunks(r, drain_cb, &calls) == mcount && calls == mcount, "final drain");
    CHECK(r->sse_fcount == 0, "empty at end");
    req_destroy(r);
    printf("ok (1c) %d randomized push/pop/drain ops on tiny rings (wraps + both growth paths): matches model, %lu growth allocations, 0/drain\n",
           OPS, allocs);
}

/* Max-size pieces (1024 B, the engine's largest) driven right up to the hard-water cancel: a push is
 * only accepted while below hard_water, and the ring is pre-sized to hard_water + 4096 slack, so the
 * cancel must fire before the byte ring can fill and the WHOLE run performs zero allocations. */
static void test_hard_water_never_overflows_presized_ring(void) {
    enum { H = 70000 }; /* H + slack is above the 64 KiB floor, so the ring is sized from H exactly */
    TriPiSchedReq *r = mk_req(H, H, 5000);
    char big[1024];
    memset(big, 'Q', sizeof(big));
    CHECK(r->sse_cap == (size_t)H + SSE_RING_SLACK_BYTES, "ring sized from hard_water + slack (%zu)", r->sse_cap);
    unsigned long a0 = t_allocs;
    int pushed = 0;
    while (req_push_piece(r, pushed, big, sizeof(big))) pushed++;
    unsigned long allocs = t_allocs - a0;
    int expect_pushed = (int)(((size_t)H - 1u) / sizeof(big)); /* k pieces accepted while k*1024 < H */
    CHECK(pushed == expect_pushed, "%d pieces of 1024 accepted below %d (the next one cancels); got %d",
          expect_pushed, H, pushed);
    CHECK(allocs == 0, "%lu allocations while filling to the hard-water mark", allocs);
    CHECK(r->cancelled && strcmp(r->stats.finish_reason, "backpressure") == 0, "cancelled at hard water");
    /* as in the original queue, the push that crosses the mark has already appended its fragment */
    size_t queued_frags = (size_t)pushed + 1u;
    CHECK(r->queued_bytes == queued_frags * sizeof(big) && r->queued_bytes <= r->sse_cap, "queued %zu <= cap %zu",
          r->queued_bytes, r->sse_cap);
    int calls = 0;
    g_on = 0;
    CHECK(tripi_sched_req_drain_chunks(r, drain_cb, &calls) == (int)queued_frags && g_on == queued_frags * sizeof(big),
          "drain all");
    for (size_t i = 0; i < g_on; i++) {
        CHECK(g_out[i] == 'Q' && g_otok[i] == (int32_t)(i / 1024u), "byte %zu", i);
    }
    req_destroy(r);
    printf("ok (1d) 1024-byte pieces filled to the hard-water cancel: ring never grew, 0 allocations\n");
}

/* ================================================================= (2) pop_chunk copy */
static void test_pop_chunk_copy(void) {
    TriPiSchedReq *r = mk_req(1u << 20, 1u << 20, 5000);
    int32_t tok = 0;
    char *cp = (char *)0x1;
    size_t len = 9;
    CHECK(tripi_sched_req_pop_chunk(r, &tok, &cp, &len) == 0 && cp == NULL && len == 0 && tok == -1, "empty+running");
    CHECK(req_push_piece(r, 7, "hello", 5), "push");
    CHECK(tripi_sched_req_pop_chunk(r, &tok, &cp, &len) == 1 && tok == 7 && len == 5, "pop header");
    CHECK(cp && strcmp(cp, "hello") == 0, "pop payload NUL-terminated");

    /* Churn the ring and then scribble over its whole storage: the caller-owned copy must not care. */
    char big[64];
    memset(big, 'Z', sizeof(big));
    for (int i = 0; i < 5000; i++) CHECK(req_push_piece(r, i, big, sizeof(big)), "churn %d", i);
    int calls = 0;
    g_on = 0;
    CHECK(tripi_sched_req_drain_chunks(r, drain_cb, &calls) == 5000, "drain churn");
    memset(r->sse_buf, 0xFF, r->sse_cap);
    CHECK(len == 5 && strcmp(cp, "hello") == 0, "popped copy must be independent of queue storage");
    free(cp);

    CHECK(tripi_sched_req_pop_chunk(r, &tok, &cp, &len) == 0, "empty+running after drain");
    pthread_mutex_lock(&r->mu);
    r->done = true;
    pthread_mutex_unlock(&r->mu);
    CHECK(tripi_sched_req_pop_chunk(r, &tok, &cp, &len) == -1 && cp == NULL, "empty+finished -> -1");
    req_destroy(r);
    printf("ok (2) pop_chunk: exact NUL-terminated copy, independent of queue storage, rc 0/1/-1 contract\n");
}

/* ================================================================= (3) pause / resume */
static void test_pause_resume(void) {
    TriPiSchedReq *r = mk_req(100, 1u << 20, 5000);
    g_watch_cond = &g_owner.wake_cv;
    g_owner_wakes = 0;
    uint64_t p0 = g_owner.stats.sse_pauses; /* owner stats are shared across groups: compare relatively */
    char c = 'p';
    for (int i = 0; i < 99; i++) CHECK(req_push_piece(r, i, &c, 1), "push %d", i);
    CHECK(!req_is_paused(r), "below high water");
    CHECK(req_push_piece(r, 99, &c, 1), "push reaches high water");
    CHECK(req_is_paused(r) && g_owner.stats.sse_pauses == p0 + 1, "paused at high_water_bytes=%zu", r->queued_bytes);
    for (int i = 0; i < 20; i++) CHECK(req_push_piece(r, 100 + i, &c, 1), "push while paused %d", i);
    CHECK(r->queued_bytes == 120 && req_is_paused(r), "pushes still accepted while paused");

    /* pop: resume exactly when the level drops to <= high_water/2, waking the owner once */
    unsigned long w0 = atomic_load(&g_owner_wakes);
    int32_t tok;
    char *cp;
    size_t len;
    for (int i = 0; i < 69; i++) {
        CHECK(tripi_sched_req_pop_chunk(r, &tok, &cp, &len) == 1 && len == 1, "pop %d", i);
        free(cp);
    }
    CHECK(r->queued_bytes == 51 && req_is_paused(r) && atomic_load(&g_owner_wakes) == w0, "still paused above half");
    CHECK(tripi_sched_req_pop_chunk(r, &tok, &cp, &len) == 1, "pop to half");
    free(cp);
    CHECK(r->queued_bytes == 50 && !req_is_paused(r), "unpaused at <= high_water/2");
    CHECK(atomic_load(&g_owner_wakes) == w0 + 1, "owner wake_cv broadcast exactly once on resume");
    for (int i = 0; i < 50; i++) {
        CHECK(tripi_sched_req_pop_chunk(r, &tok, &cp, &len) == 1, "pop %d", i);
        free(cp);
    }
    CHECK(r->queued_bytes == 0 && atomic_load(&g_owner_wakes) == w0 + 1, "no further wakes once resumed");

    /* drain: refill to pause, then a single drain resumes and wakes once more */
    for (int i = 0; i < 100; i++) CHECK(req_push_piece(r, 200 + i, &c, 1), "refill %d", i);
    CHECK(req_is_paused(r) && g_owner.stats.sse_pauses == p0 + 2, "paused again");
    int calls = 0;
    g_on = 0;
    CHECK(tripi_sched_req_drain_chunks(r, drain_cb, &calls) == 100 && calls == 100, "drain all");
    CHECK(!req_is_paused(r) && r->queued_bytes == 0, "unpaused by drain");
    CHECK(atomic_load(&g_owner_wakes) == w0 + 2, "owner wake_cv broadcast on drain resume");
    g_watch_cond = NULL;
    req_destroy(r);
    printf("ok (3) high_water pause, resume at <= half via pop and via drain, one owner wake each\n");
}

/* A producer thread running the real single-stream callback blocks on drain_cv while paused and
 * must resume when the consumer drains. */
typedef struct {
    SingleCbCtx   sc;
    TriPiSchedReq *r;
    int            n;
    atomic_int     done;
} ProdCtx;

static void *producer(void *arg) {
    ProdCtx *p = (ProdCtx *)arg;
    for (int i = 0; i < p->n; i++) {
        char c = (char)('A' + (i % 26));
        if (single_token_cb(i, &c, 1, &p->sc) != 0) break;
    }
    atomic_store(&p->done, 1);
    return NULL;
}

static void test_producer_blocks_and_resumes(void) {
    enum { N = 5000 };
    TriPiSchedReq *r = mk_req(1000, 1u << 20, 5000);
    ProdCtx p;
    memset(&p, 0, sizeof(p));
    atomic_init(&p.done, 0);
    p.sc.sched = &g_owner;
    p.sc.req   = r;
    p.r        = r;
    p.n        = N;
    pthread_t th;
    CHECK(pthread_create(&th, NULL, producer, &p) == 0, "pthread_create");
    usleep(100 * 1000);
    CHECK(req_is_paused(r), "producer must be paused at high water");
    pthread_mutex_lock(&r->mu);
    size_t q = r->queued_bytes;
    pthread_mutex_unlock(&r->mu);
    CHECK(q == 1000, "queued %zu while paused", q);

    int calls = 0;
    uint64_t c0 = g_owner.stats.sse_cancels;
    g_on = 0;
    while (!atomic_load(&p.done)) {
        int drc = tripi_sched_req_drain_chunks(r, drain_cb, &calls);
        CHECK(drc >= 0, "request must not be cancelled (drc %d)", drc);
        if (drc == 0) usleep(1000);
    }
    CHECK(pthread_join(th, NULL) == 0, "join");
    for (;;) {
        int drc = tripi_sched_req_drain_chunks(r, drain_cb, &calls);
        CHECK(drc >= 0, "request must not be cancelled (drc %d)", drc);
        if (drc == 0) break;
    }
    CHECK(g_on == N && calls == N, "delivered %zu bytes / %d frags of %d", g_on, calls, N);
    for (int i = 0; i < N; i++) {
        CHECK(g_out[i] == (unsigned char)('A' + (i % 26)) && g_otok[i] == i, "stream %d", i);
    }
    CHECK(g_owner.stats.sse_cancels == c0 && !r->cancelled, "no cancel");
    req_destroy(r);
    printf("ok (3b) live producer blocked on drain_cv at high water and resumed by drains: %d bytes in order\n", N);
}

/* ================================================================= (3c) concurrent consumers */
/* One producer pushes N fragments (content derived from the token id) while TWO consumers race:
 * one drains, one pops. Every fragment must be delivered exactly once, intact, regardless of which
 * consumer got it. Exercises pop_chunk against a live producer and the drain snapshot against a rival. */
#define CC_N 20000
#define CC_MAXLEN 8
static void cc_fill(int32_t tok, char *buf, size_t *len) {
    *len = 1u + (size_t)((uint32_t)tok % CC_MAXLEN);
    for (size_t k = 0; k < *len; k++) buf[k] = (char)('0' + ((uint32_t)tok * 31u + (uint32_t)k) % 80u);
}

static TriPiSchedReq *g_cc_req;
static atomic_int    g_cc_produced;
static int           g_cc_seen[CC_N];
static pthread_mutex_t g_cc_mu;

static void cc_record(int32_t tok, const char *data, size_t len) {
    char exp[CC_MAXLEN];
    size_t elen = 0;
    CHECK(tok >= 0 && tok < CC_N, "tok %d out of range", tok);
    cc_fill(tok, exp, &elen);
    CHECK(len == elen && memcmp(data, exp, len) == 0, "fragment %d corrupted", tok);
    pthread_mutex_lock(&g_cc_mu);
    g_cc_seen[tok]++; /* exactly-once is verified after the run */
    pthread_mutex_unlock(&g_cc_mu);
}

static void cc_drain_cb(int32_t tok_id, const char *data, size_t len, void *user) {
    (void)user;
    cc_record(tok_id, data, len);
}

static void *cc_producer(void *arg) {
    (void)arg;
    char buf[CC_MAXLEN];
    size_t len = 0;
    for (int i = 0; i < CC_N; i++) {
        cc_fill(i, buf, &len);
        CHECK(req_push_piece(g_cc_req, i, buf, len), "cc push %d", i);
        atomic_store(&g_cc_produced, i + 1);
    }
    return NULL;
}

static void *cc_popper(void *arg) {
    (void)arg;
    for (;;) {
        int32_t tok = -1;
        char *cp = NULL;
        size_t len = 0;
        int rc = tripi_sched_req_pop_chunk(g_cc_req, &tok, &cp, &len);
        CHECK(rc >= 0, "cc pop rc %d", rc);
        if (rc == 1) {
            CHECK(cp[len] == '\0', "popped copy NUL-terminated");
            cc_record(tok, cp, len);
            free(cp);
            continue;
        }
        if (atomic_load(&g_cc_produced) >= CC_N) {
            /* producer finished: a snapshot of the count guards against a drain in flight */
            pthread_mutex_lock(&g_cc_req->mu);
            uint32_t left = g_cc_req->sse_fcount;
            pthread_mutex_unlock(&g_cc_req->mu);
            if (left == 0) break;
        }
        usleep(50);
    }
    return NULL;
}

static void test_concurrent_consumers(void) {
    TriPiSchedReq *r = mk_req(1u << 30, 1u << 30, 5000); /* never pauses: pure concurrency stress */
    g_cc_req = r;
    atomic_init(&g_cc_produced, 0);
    memset(g_cc_seen, 0, sizeof(g_cc_seen));
    pthread_t prod, popper;
    CHECK(pthread_create(&prod, NULL, cc_producer, NULL) == 0, "create producer");
    CHECK(pthread_create(&popper, NULL, cc_popper, NULL) == 0, "create popper");
    int calls = 0, drained = 0;
    for (;;) {
        int drc = tripi_sched_req_drain_chunks(r, cc_drain_cb, &calls);
        CHECK(drc >= 0, "cc drain rc %d", drc);
        drained += (drc > 0) ? drc : 0;
        if (drc == 0 && atomic_load(&g_cc_produced) >= CC_N) {
            pthread_mutex_lock(&r->mu);
            uint32_t left = r->sse_fcount;
            pthread_mutex_unlock(&r->mu);
            if (left == 0) break;
        }
        if (drc == 0) usleep(50);
    }
    CHECK(pthread_join(prod, NULL) == 0 && pthread_join(popper, NULL) == 0, "join");
    int total = 0, missing = 0, dup = 0;
    for (int i = 0; i < CC_N; i++) {
        total += g_cc_seen[i];
        if (g_cc_seen[i] == 0) missing++;
        if (g_cc_seen[i] > 1) dup++;
    }
    CHECK(total == CC_N && missing == 0 && dup == 0, "delivered %d of %d (missing %d, duplicated %d)",
          total, CC_N, missing, dup);
    CHECK(r->sse_fcount == 0 && r->queued_bytes == 0, "queue empty");
    printf("ok (3c) %d fragments across producer + drain + pop rivals: each delivered exactly once, intact (drained %d)\n",
           CC_N, drained);
    req_destroy(r);
}

/* ================================================================= (3d) deterministic rival-consumer regression */
/* A drain callback that pops from the SAME queue is legal (the old list-based queue allowed it) and
 * forces exactly the interleaving that bit the slice loop: fragments vanish between two slices.
 * The rival keeps a few fragments live, so the next slice must be bounded by the LIVE count. Before
 * that bound existed the slice over-detached, sse_fcount underflowed to ~2^32 and the drain never
 * terminated (observed as a negative return value or a hang). */
static TriPiSchedReq *g_rival_req;
static int            g_rival_popped;

static void rival_drain_cb(int32_t tok_id, const char *data, size_t len, void *user) {
    cc_record(tok_id, data, len);
    (void)user;
    for (int k = 0; k < 4; k++) { /* consume while more than RIVAL_KEEP remain */
        pthread_mutex_lock(&g_rival_req->mu);
        uint32_t live = g_rival_req->sse_fcount;
        pthread_mutex_unlock(&g_rival_req->mu);
        if (live <= 8u) break;
        int32_t t = -1;
        char *cp = NULL;
        size_t l = 0;
        if (tripi_sched_req_pop_chunk(g_rival_req, &t, &cp, &l) != 1) break;
        cc_record(t, cp, l);
        free(cp);
        g_rival_popped++;
    }
}

static void test_rival_consumer_between_slices(void) {
    TriPiSchedReq *r = mk_req(1u << 30, 1u << 30, 5000);
    g_rival_req = r;
    g_rival_popped = 0;
    atomic_store(&g_cc_produced, 0);
    memset(g_cc_seen, 0, sizeof(g_cc_seen));
    char buf[CC_MAXLEN];
    size_t len = 0;
    for (int i = 0; i < CC_N; i++) {
        cc_fill(i, buf, &len);
        CHECK(req_push_piece(r, i, buf, len), "rival push %d", i);
    }
    int drc = tripi_sched_req_drain_chunks(r, rival_drain_cb, NULL);
    CHECK(drc > 0 && drc <= CC_N, "drain must terminate with a sane count, got %d", drc);
    CHECK(r->sse_fcount <= 8u && r->queued_bytes <= 8u * CC_MAXLEN,
          "queue left with %u frags / %zu bytes (underflowed count would be huge)", r->sse_fcount, r->queued_bytes);
    CHECK(drc + g_rival_popped + (int)r->sse_fcount == CC_N, "drained %d + popped %d + left %u != %d",
          drc, g_rival_popped, r->sse_fcount, CC_N);
    CHECK(g_rival_popped > 0, "the rival never consumed anything: the interleaving was not exercised");
    int total = 0, dup = 0;
    for (int i = 0; i < CC_N; i++) {
        total += g_cc_seen[i];
        if (g_cc_seen[i] > 1) dup++;
    }
    CHECK(total + (int)r->sse_fcount == CC_N && dup == 0, "delivered %d (+%u left) of %d, duplicated %d",
          total, r->sse_fcount, CC_N, dup);
    /* the leftovers are still intact and drainable exactly once */
    int calls = 0;
    CHECK(tripi_sched_req_drain_chunks(r, cc_drain_cb, &calls) == (int)r->sse_fcount, "drain leftovers");
    total = 0;
    for (int i = 0; i < CC_N; i++) total += g_cc_seen[i];
    CHECK(total == CC_N, "after leftovers: delivered %d of %d", total, CC_N);
    printf("ok (3d) re-entrant rival consumer between drain slices: drained %d + popped %d, each exactly once\n",
           drc, g_rival_popped);
    req_destroy(r);
}

/* ================================================================= (4) hard water cancel */
static void test_hard_water_cancel(void) {
    TriPiSchedReq *r = mk_req(16, 48, 5000); /* same marks as tests/test_serving.c backpressure case */
    uint64_t c0 = g_owner.stats.sse_cancels;
    char c = 'x';
    for (int i = 1; i <= 16; i++) CHECK(req_push_piece(r, i, &c, 1), "push %d", i);
    CHECK(req_is_paused(r), "paused at 16");
    for (int i = 17; i < 48; i++) CHECK(req_push_piece(r, i, &c, 1), "push %d", i);
    CHECK(!req_push_piece(r, 48, &c, 1), "push reaching hard water must fail");
    CHECK(r->cancelled && strcmp(r->stats.finish_reason, "backpressure") == 0, "finish_reason");
    CHECK(g_owner.stats.sse_cancels == c0 + 1, "sse_cancels");
    CHECK(r->queued_bytes == 48 && r->sse_fcount == 48, "the cancelling fragment itself is queued");
    CHECK(!req_push_piece(r, 49, &c, 1) && r->queued_bytes == 48, "later pushes rejected without queueing");
    CHECK(tripi_sched_req_was_cancelled(r), "public cancelled flag");

    /* efd rule: signalled on empty->non-empty (first push) and again on hard water -> counter 2 */
    uint64_t v = 0;
    CHECK(read(r->wake_efd, &v, sizeof(v)) == (ssize_t)sizeof(v) && v == 2, "eventfd counter %" PRIu64, v);

    /* the queued prefix is still drainable, exactly once */
    int calls = 0;
    g_on = 0;
    CHECK(tripi_sched_req_drain_chunks(r, drain_cb, &calls) == 48 && calls == 48, "drain after cancel");
    for (int i = 0; i < 48; i++) CHECK(g_otok[i] == i + 1 && g_out[i] == 'x', "prefix %d", i);
    req_destroy(r);
    printf("ok (4) hard_water cancel: finish_reason=backpressure, sse_cancels=1, eventfd signalled twice, storage freed\n");
}

/* Stall deadline: paused with nobody draining, the real single-stream callback must cancel. */
static void test_stall_deadline_cancel(void) {
    TriPiSchedReq *r = mk_req(16, 1u << 20, 80);
    ProdCtx p;
    memset(&p, 0, sizeof(p));
    p.sc.sched = &g_owner;
    p.sc.req   = r;
    p.r        = r;
    p.n        = 100000;
    pthread_t th;
    uint64_t c0 = g_owner.stats.sse_cancels;
    CHECK(pthread_create(&th, NULL, producer, &p) == 0, "pthread_create");
    CHECK(pthread_join(th, NULL) == 0, "join");
    CHECK(r->cancelled && strcmp(r->stats.finish_reason, "backpressure") == 0, "stall cancel reason");
    CHECK(g_owner.stats.sse_cancels == c0 + 1 && r->queued_bytes == 16, "cancels +%llu queued=%zu",
          (unsigned long long)(g_owner.stats.sse_cancels - c0), r->queued_bytes);
    CHECK(!req_push_piece(r, 999, "z", 1), "no push after stall cancel");
    req_destroy(r);
    printf("ok (4b) stall deadline while paused: cancelled with finish_reason=backpressure, storage freed\n");
}

/* ================================================================= (5) sched_adaptive_pick_class */
static int pick(int cur, int *cand, int *streak, const double *ms, const double *mb, const uint32_t *s) {
    return sched_adaptive_pick_class(ms, mb, s, 8, 0.05, cur, cand, streak);
}

static void test_adaptive_pick_class(void) {
    /* (5a) only class 0 trusted: no evidence beyond B=1 -> -1 (caller keeps B exactly as today) */
    {
        double ms[4] = { 0.5, 0.9, 1.2, 3.0 }, mb[4] = { 1.0, 2.0, 3.5, 5.0 };
        uint32_t s[4] = { 8, 0, 0, 0 };
        int cand = -1, streak = 0;
        for (int i = 0; i < 10; i++) CHECK(pick(-1, &cand, &streak, ms, mb, s) == -1, "eval %d", i);
        CHECK(cand == -1 && streak == 0, "no pending candidate");
    }
    /* nothing trusted at all (incl. NaN / zero estimates) -> -1 */
    {
        double ms[4] = { 0.0, NAN, 1.0, 1.0 }, mb[4] = { 1.0, 2.0, 0.0, 4.0 };
        uint32_t s[4] = { 8, 8, 8, 8 };
        int cand = -1, streak = 0;
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == -1, "invalid estimates are never trusted");
    }

    /* (5b) Spec numbers: class 1 = 2.0 / 0.9 ms (2.22 tok/ms), class 2 = 3.5 / 1.2 ms (2.92 tok/ms),
     * all trusted. NOTE: under the rule as specified ("estimate >= (1-0.05) x best") class 2 IS the
     * best estimate, so it is the class that gets picked - it is not "not within 5%". The assertion
     * below states what the specified rule yields for these numbers. */
    {
        double ms[4] = { 0.5, 0.9, 1.2, 3.0 }, mb[4] = { 1.0, 2.0, 3.5, 5.0 }; /* est 2.00 2.22 2.92 1.67 */
        uint32_t s[4] = { 8, 8, 8, 8 };
        int cand = -1, streak = 0;
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == -1 && streak == 1, "eval 1 keeps today's behaviour");
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == 2, "eval 2 adopts class 2 (best estimate 2.92 tok/ms)");
    }
    /* (5b') The intent of the spec case: a higher-B class that is NOT within 5% of the best estimate
     * is never chosen. Same numbers but class 2 genuinely slower (2.0 / 1.2 ms = 1.67 tok/ms). */
    {
        double ms[4] = { 0.5, 0.9, 1.2, 3.0 }, mb[4] = { 1.0, 2.0, 2.0, 5.0 }; /* est 2.00 2.22 1.67 1.67 */
        uint32_t s[4] = { 8, 8, 8, 8 };
        int cand = -1, streak = 0;
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == -1, "eval 1");
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == 1, "class 1 has the best estimate; class 2 is 25%% below it");
        cand = -1; streak = 0;
        CHECK(pick(1, &cand, &streak, ms, mb, s) == 1, "incumbent class 1 holds");
    }
    /* a higher-B class within 5% of the best IS preferred (more concurrency at the same throughput) */
    {
        double ms[4] = { 0.5, 0.9, 0.9, 3.0 }, mb[4] = { 1.0, 2.0, 2.1, 5.0 }; /* est 2.00 2.22 2.33 1.67 */
        uint32_t s[4] = { 8, 8, 8, 8 };
        int cand = -1, streak = 0;
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == -1, "eval 1");
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == 2, "best is class 2");
        cand = -1; streak = 0;
        CHECK(pick(2, &cand, &streak, ms, mb, s) == 2, "class 3 at 1.67 is not within 5%% -> stays at 2");
    }

    /* (5c) class 2 at 3.8 / 1.0 ms (3.8 tok/ms): adopted after it leads 2 consecutive evaluations */
    {
        double ms[4] = { 0.5, 0.9, 1.0, 3.0 }, mb[4] = { 1.0, 2.0, 3.8, 5.0 }; /* est 2.00 2.22 3.80 1.67 */
        uint32_t s[4] = { 8, 8, 8, 8 };
        int cand = -1, streak = 0;
        CHECK(pick(1, &cand, &streak, ms, mb, s) == 1 && streak == 1 && cand == 2, "eval 1: leads once, hold");
        CHECK(pick(1, &cand, &streak, ms, mb, s) == 2 && streak == 0 && cand == -1, "eval 2: switch to class 2");
        CHECK(pick(2, &cand, &streak, ms, mb, s) == 2, "stable afterwards");
    }
    /* hysteresis: an interrupted or alternating lead never reaches a streak of 2 */
    {
        double ms[4] = { 0.5, 0.9, 1.0, 0.2 }, mb[4] = { 1.0, 2.0, 3.8, 2.0 }; /* est 2.00 2.22 3.80 10.0 */
        uint32_t s[4] = { 8, 8, 8, 8 };
        int cand = -1, streak = 0;
        CHECK(pick(1, &cand, &streak, ms, mb, s) == 1 && cand == 3, "class 3 leads once");
        ms[3] = 5.0; /* est 0.4: class 2 now the winner */
        CHECK(pick(1, &cand, &streak, ms, mb, s) == 1 && cand == 2 && streak == 1, "different winner restarts streak");
        CHECK(pick(1, &cand, &streak, ms, mb, s) == 2, "second consecutive lead switches");
        cand = -1; streak = 0;
        CHECK(pick(2, &cand, &streak, ms, mb, s) == 2, "winner == incumbent: no change");
    }

    /* (5d) an untrusted higher-B class is never chosen, however good its estimate looks */
    {
        double ms[4] = { 0.5, 0.9, 0.1, 0.05 }, mb[4] = { 1.0, 2.0, 4.0, 8.0 }; /* est 2.00 2.22 40 160 */
        uint32_t s[4] = { 8, 8, 7, 0 };
        int cand = -1, streak = 0;
        int cur = -1;
        for (int i = 0; i < 20; i++) {
            cur = pick(cur, &cand, &streak, ms, mb, s);
            CHECK(cur <= 1, "untrusted class chosen (eval %d -> %d)", i, cur);
        }
        CHECK(cur == 1, "caps at the highest trusted class");
        s[2] = 8; /* class 2 becomes trusted: now it may win (after 2 evaluations) */
        CHECK(pick(1, &cand, &streak, ms, mb, s) == 1 && pick(1, &cand, &streak, ms, mb, s) == 2, "trusted then adopted");
    }
    /* exactly at the trust threshold (>= 8 samples) */
    {
        double ms[4] = { 0.5, 0.9, 1.0, 3.0 }, mb[4] = { 1.0, 2.0, 3.8, 5.0 };
        uint32_t s[4] = { 0, 0, 8, 0 };
        int cand = -1, streak = 0;
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == -1 && pick(-1, &cand, &streak, ms, mb, s) == 2, "8 samples is trusted");
    }
    /* the margin itself: best = class 1 at 2.22 tok/ms, floor = 0.95 x 2.22 = 2.111.
     * A higher-B class 2.15 (inside the band) is preferred; 2.11 (below the floor) is not. */
    {
        double ms[4] = { 0.5, 0.9, 1.0, 1.0 }, mb[4] = { 1.0, 2.0, 2.15, 1.0 };
        uint32_t s[4] = { 8, 8, 8, 8 };
        int cand = -1, streak = 0;
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == -1 && pick(-1, &cand, &streak, ms, mb, s) == 2, "2.15 >= floor -> class 2");
        mb[2] = 2.11; /* 2.11 < 2.111... */
        cand = -1; streak = 0;
        CHECK(pick(-1, &cand, &streak, ms, mb, s) == -1 && pick(-1, &cand, &streak, ms, mb, s) == 1, "2.11 < floor -> class 1");
    }
    printf("ok (5) sched_adaptive_pick_class: trust, margin, hysteresis, untrusted-never-chosen\n");
}

/* ================================================================= (6) scheduler-level cap + exploration */
static void sched_fake(TriPiScheduler *s, int max_batch) {
    owner_init(s);
    s->info.can_batch = true;
    s->info.H         = 4;
    s->info.vocab     = 8;
    s->cfg.max_batch  = max_batch;
    s->cfg.max_total_slots = TRIPI_SCHED_MAX_SLOTS;
    s->cfg.kv_mem_budget_bytes = 256u << 20; /* explicit: no /proc/meminfo dependency */
    s->cfg.sse_stall_deadline_ms = 5000;
    /* the water marks tripi_scheduler_create() normalises to */
    s->cfg.sse_high_water_bytes = 64u * 1024u;
    s->cfg.sse_hard_water_bytes = 256u * 1024u;
}

static void test_adaptive_cap_and_exploration(void) {
    TriPiScheduler s;
    sched_fake(&s, 8);
    int cap[64];
    int n = 0;

    /* disabled: exactly today's cap, whatever the controller state says */
    s.adaptive_class = 1;
    s.n_waiting = 1;
    for (int i = 0; i < 20; i++) { sched_admit_batch_locked(&s); cap[n++] = s.stats.effective_batch_cap; }
    for (int i = 0; i < n; i++) CHECK(cap[i] == 8, "disabled must not change B (step %d -> %d)", i, cap[i]);
    CHECK(s.stats.adaptive_b_enabled == 0 && s.adaptive_cap_B == 0, "disabled: no cap recorded");

    /* enabled, class 1 chosen (B<=2), classes 2 and 3 untrusted, waiting demand:
     * cap every step except ONE exploration step, at most every 16 steps. */
    s.adaptive_b_enabled = true;
    s.samples_class[0] = 8; s.samples_class[1] = 8; s.samples_class[2] = 0; s.samples_class[3] = 0;
    n = 0;
    for (int i = 0; i < 20; i++) { sched_admit_batch_locked(&s); cap[n++] = s.stats.effective_batch_cap; }
    for (int i = 0; i < 20; i++) {
        int want = (i == 15) ? 8 : 2; /* step 16 (0-based 15) lets the existing cap through */
        CHECK(cap[i] == want, "step %d: cap %d, want %d", i + 1, cap[i], want);
    }
    CHECK(atomic_load(&s.eff_batch_atomic) == 2, "eff_batch_atomic follows the cap");

    /* no waiting demand -> never explores */
    s.n_waiting = 0;
    for (int i = 0; i < 20; i++) { sched_admit_batch_locked(&s); CHECK(s.stats.effective_batch_cap == 2, "no demand: step %d", i); }
    /* every class reachable under today's cap is trusted -> nothing left to explore */
    s.n_waiting = 1;
    s.samples_class[2] = 8;
    s.samples_class[3] = 8;
    for (int i = 0; i < 20; i++) { sched_admit_batch_locked(&s); CHECK(s.stats.effective_batch_cap == 2, "all trusted: step %d", i); }

    /* never exceed today's compat/slot/memory cap */
    s.cfg.max_batch = 1;
    for (int i = 0; i < 3; i++) { sched_admit_batch_locked(&s); CHECK(s.stats.effective_batch_cap == 1, "never above base"); }
    s.cfg.max_batch = 8;
    s.adaptive_class = 0; /* B <= 1 */
    for (int i = 0; i < 3; i++) { sched_admit_batch_locked(&s); CHECK(s.stats.effective_batch_cap == 1, "class 0 caps at B=1"); }
    s.adaptive_class = -1;
    sched_admit_batch_locked(&s);
    CHECK(s.stats.effective_batch_cap == 8, "no evidence -> today's cap");

    /* observe -> pick -> publish pipeline with hysteresis on the scheduler itself */
    s.adaptive_class = -1; s.adaptive_cand = -1; s.adaptive_streak = 0; s.adaptive_switches = 0;
    s.ewma_plain_ms[0] = 0.5; s.ewma_plain_ms[1] = 0.9; s.ewma_plain_ms[2] = 1.0; s.ewma_plain_ms[3] = 3.0;
    s.mean_b_class[0] = 1.0; s.mean_b_class[1] = 2.0; s.mean_b_class[2] = 3.0; s.mean_b_class[3] = 5.0;
    s.samples_class[0] = 8; s.samples_class[1] = 8; s.samples_class[2] = 7; s.samples_class[3] = 8;
    sched_adaptive_observe(&s, 2, 4); /* class 2 becomes trusted with meanB 3.8 (EWMA) */
    CHECK(s.samples_class[2] == 8 && s.adaptive_class == -1, "leads once: hold");
    sched_adaptive_observe(&s, 2, 4);
    CHECK(s.adaptive_class == 2 && s.adaptive_switches == 1, "second evaluation switches");
    pthread_mutex_lock(&s.mu);
    sched_adaptive_publish_locked(&s);
    pthread_mutex_unlock(&s.mu);
    CHECK(s.stats.adaptive_b_class == 2 && s.stats.adaptive_b_switches == 1, "stats class/switches");
    CHECK(s.stats.samples_class[2] == 9 && s.stats.ewma_plain_ms_class[2] == 1.0, "stats samples (7+2) / ewma");
    CHECK(s.stats.mean_b_class[2] > 3.0 && s.stats.mean_b_class[2] < 4.0, "stats meanB EWMA %f", s.stats.mean_b_class[2]);
    owner_destroy(&s);
    printf("ok (6) admission cap only lowers B; one exploration step per 16 steps with demand; telemetry published\n");
}

/* ================================================================= (7) request start / cancel / error paths */
/* The inference thread unlinks a request from the wait queue before req_finish() drops its ref; a
 * request is never queued while both refs are released. The fake scheduler has no thread, so the
 * test performs that unlink itself (single-element queue). */
static void fake_dequeue(TriPiScheduler *s, TriPiSchedReq *r) {
    pthread_mutex_lock(&s->mu);
    CHECK(s->wait_head == r && r->q_next == NULL, "r must be the only queued request");
    sched_q_detach(s, r);
    r->q_state = REQ_STATE_FINISHED;
    r->terminal_claimed = true;
    pthread_mutex_unlock(&s->mu);
}

static void test_submit_lifecycle(void) {
    TriPiScheduler s;
    sched_fake(&s, 4);
    TriPiSchedSubmit sub;
    int32_t ids[3] = { 1, 2, 3 };
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = ids;
    sub.n_prompt   = 3;
    sub.stream     = true;

    /* streaming: storage allocated once at request start, sized from the hard-water mark */
    unsigned long a0 = t_allocs;
    TriPiSchedReq *r = tripi_scheduler_submit(&s, &sub);
    unsigned long start_allocs = t_allocs - a0;
    CHECK(r != NULL, "submit stream");
    CHECK(start_allocs >= 3 && start_allocs <= 8, "request start made %lu allocations", start_allocs);
    size_t want = s.cfg.sse_hard_water_bytes + SSE_RING_SLACK_BYTES;
    if (want < SSE_RING_MIN_BYTES) want = SSE_RING_MIN_BYTES;
    if (want > SSE_RING_MAX_BYTES) want = SSE_RING_MAX_BYTES;
    CHECK(r->sse_buf && r->sse_frag && r->sse_cap == want && r->sse_fcap == SSE_FRAG_INIT_CAP, "ring sizing");
    CHECK(req_push_piece(r, 1, "abc", 3) && r->sse_fcount == 1, "first push");
    tripi_sched_req_cancel(r, "client closed");
    CHECK(!req_push_piece(r, 2, "d", 1) && r->sse_fcount == 1, "no push after cancel");
    /* S1: cancelling a queued request immediately detaches it, marks done, and drops scheduler's ref */
    CHECK(s.n_waiting == 0 && s.wait_head == NULL && s.wait_tail == NULL, "cancel detached queued req");
    CHECK(tripi_sched_req_is_done(r) && tripi_sched_req_was_cancelled(r) &&
          !tripi_sched_req_was_timed_out(r) &&
          tripi_sched_req_finish_reason(r) == TRIPI_FINISH_CANCELLED,
          "queued cancel finished with TRIPI_FINISH_CANCELLED");
    tripi_sched_req_release(r); /* caller's ref drops refcount 1 -> 0 -> req_destroy() frees storage */

    /* non-streaming: never allocates queue storage and never queues */
    sub.stream = false;
    a0 = t_allocs;
    TriPiSchedReq *ns = tripi_scheduler_submit(&s, &sub);
    CHECK(ns != NULL && t_allocs - a0 < start_allocs, "non-stream allocates less than stream");
    CHECK(ns->sse_buf == NULL && ns->sse_cap == 0 && ns->sse_frag == NULL, "no storage for non-stream");
    CHECK(req_push_piece(ns, 1, "abc", 3) && ns->sse_fcount == 0, "non-stream push is a no-op");
    fake_dequeue(&s, ns);
    tripi_sched_req_release(ns);
    tripi_sched_req_release(ns);

    /* every allocation on the request-start path may fail: submit returns NULL and leaks nothing.
     * Injection lets fail_at-1 allocations succeed and then fails exactly the fail_at-th one. */
    sub.stream = true;
    for (int fail_at = 1; fail_at <= (int)start_allocs; fail_at++) {
        t_allocs_until_fail = fail_at - 1;
        TriPiSchedSubmitStatus st = TRIPI_SCHED_OK;
        CHECK(tripi_scheduler_submit_ex(&s, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_OOM,
              "OOM at allocation %d must fail submit with ERR_OOM (got %d)", fail_at, (int)st);
        CHECK(t_allocs_until_fail == -1, "request start: the %d-th allocation was never reached (start uses %lu)",
              fail_at, start_allocs);
        CHECK(s.n_pending == 0 && s.n_waiting == 0, "OOM %d must unreserve pending slot", fail_at);
    }
    CHECK(s.stats.total_submitted == 2, "only the successful submits are counted");
    owner_destroy(&s);
    printf("ok (7) submit allocates queue storage once (stream only: %lu allocs), cancel + %lu OOM paths free it\n",
           start_allocs, start_allocs);
}

/* ================================================================= (8) W4 backend capability caps (PixelLM B=64, Gemma-4 B=8) */
static void test_capability_caps_and_pixellm_b64(void) {
    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family = TRIPI_FAMILY_PIXELLM;
    info.max_batch_cap = 64;
    CHECK(sched_backend_max_batch(&info) == 64, "PixelLM capability cap must be 64");

    memset(&info, 0, sizeof(info));
    info.family = TRIPI_FAMILY_GEMMA4;
    info.can_batch = true;
    info.max_batch_cap = 8;
    CHECK(sched_backend_max_batch(&info) == 8, "Gemma-4 capability cap must be 8");

    memset(&info, 0, sizeof(info));
    info.family = TRIPI_FAMILY_DENSE;
    info.can_batch = false;
    CHECK(sched_backend_max_batch(&info) == 1, "Non-batchable cap must be 1");

    /* Verify sched_admit_pixellm_locked admits all 64 queued PixelLM requests without clamping to 8 */
    TriPiScheduler s;
    sched_fake(&s, 64);
    s.info.family = TRIPI_FAMILY_PIXELLM;
    s.info.can_batch = false;
    s.info.max_batch_cap = 64;
    s.cfg.max_batch = 64;

    int eff = sched_compute_effective_B_locked(&s);
    CHECK(s.stats.compat_batch_cap == 64, "PixelLM compat_batch_cap=%d want 64", s.stats.compat_batch_cap);
    (void)eff;

    TriPiSchedReq *reqs[64];
    int32_t ids[2] = { 10, 20 };
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = ids;
    sub.n_prompt   = 2;
    sub.stream     = false;
    for (int i = 0; i < 64; i++) {
        reqs[i] = tripi_scheduler_submit(&s, &sub);
        CHECK(reqs[i] != NULL, "submit PixelLM req %d", i);
    }
    CHECK(s.n_waiting == 64, "64 queued before admission");
    sched_admit_pixellm_locked(&s);
    CHECK(s.n_active == 64 && s.n_waiting == 0, "admitted %d active, %d waiting (want 64/0)",
          s.n_active, s.n_waiting);
    CHECK(s.stats.max_observed_batch == 64, "max_observed_batch=%d want 64", s.stats.max_observed_batch);

    for (int i = 0; i < 64; i++) {
        s.active[i] = NULL;
        tripi_sched_req_release(reqs[i]);
        tripi_sched_req_release(reqs[i]);
    }
    s.n_active = 0;
    owner_destroy(&s);
    printf("ok (8) W4 backend capability caps: PixelLM B=64 admitted, Gemma-4 B=8, non-batch B=1\n");
}

/* ================================================================= (9) P1-B async disk checkpoints & causal prefix index */
static void test_async_disk_checkpoints_and_prefix_index(void) {
    char dir_tmpl[] = "/tmp/tripi_sched_ckpt_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp failed");

    TriPiScheduler s;
    sched_fake(&s, 4);
    s.info.family  = TRIPI_FAMILY_QWEN4;
    s.info.nl      = 40;
    s.info.H       = 2560;
    s.info.NH      = 20;
    s.info.NKV     = 4;
    s.info.HD      = 128;
    s.info.kv_type = 0;
    snprintf(s.checkpoint_dir, sizeof(s.checkpoint_dir), "%s", dir);
    s.disk_max_pending_bytes = 8192u; /* Tight 8 KiB cap to exercise byte-bounded admission */
    CHECK(sched_disk_worker_start(&s) == 0, "sched_disk_worker_start failed");

    /* Build two causal prefixes (20 tokens and 32 tokens) sharing the same ctx_key */
    TriPiPrefixIdentity pid;
    memset(&pid, 0, sizeof(pid));
    snprintf(pid.conversation_id, sizeof(pid.conversation_id), "conv-p1b");
    char ctx_key[TRIPI_SHA256_HEX], key20[TRIPI_SHA256_HEX], key32[TRIPI_SHA256_HEX];
    compute_ctx_key(&s.info, &pid, NULL, ctx_key);

    int32_t prompt[48];
    for (int i = 0; i < 48; i++) prompt[i] = 100 + i;
    compute_prefix_key(&s.info, &pid, NULL, prompt, 20, key20);
    compute_prefix_key(&s.info, &pid, NULL, prompt, 32, key32);

    /* (a) Async save of 20-token prefix (4096 bytes) + immediate save-in-flight coherent acquire */
    const size_t BLOB_SZ = 4096u;
    uint8_t *b20 = (uint8_t *)malloc(BLOB_SZ);
    CHECK(b20 != NULL, "malloc b20");
    memset(b20, 0xA5, BLOB_SZ);
    CHECK(sched_disk_ckpt_enqueue_blob(&s, 1, ctx_key, key20, prompt, 20, b20, BLOB_SZ) == 0,
          "enqueue b20 failed");

    /* Immediate acquire while save may still be in-flight must wait cleanly and return 1 */
    char got_key[TRIPI_SHA256_HEX];
    int32_t got_len = 0;
    uint8_t *got_blob = NULL;
    size_t got_sz = 0;
    uint64_t got_fbytes = 0;
    int lrc = sched_disk_ckpt_acquire_blob(&s, 2, ctx_key, key20, prompt, 48, 20,
                                           got_key, &got_len, &got_blob, &got_sz, &got_fbytes);
    CHECK(lrc == 1 && got_len == 20 && got_sz == BLOB_SZ && got_blob != NULL &&
          got_blob[0] == 0xA5 && got_blob[BLOB_SZ - 1] == 0xA5 &&
          strcmp(got_key, key20) == 0,
          "save-in-flight coherent acquire failed (lrc=%d len=%d sz=%zu)", lrc, got_len, got_sz);
    free(got_blob);

    /* (b) Enqueue longer 32-token prefix -> causal index must prefer 32 over 20! */
    uint8_t *b32 = (uint8_t *)malloc(BLOB_SZ);
    CHECK(b32 != NULL, "malloc b32");
    memset(b32, 0x5C, BLOB_SZ);
    CHECK(sched_disk_ckpt_enqueue_blob(&s, 3, ctx_key, key32, prompt, 32, b32, BLOB_SZ) == 0,
          "enqueue b32 failed");

    /* Async pre-read for req_gen=4 with full 48-token prompt must pick longest causal prefix (32) */
    sched_disk_prefetch_start(&s, 4, ctx_key, key20, prompt, 48, 20);
    got_blob = NULL;
    lrc = sched_disk_ckpt_acquire_blob(&s, 4, ctx_key, key20, prompt, 48, 20,
                                       got_key, &got_len, &got_blob, &got_sz, &got_fbytes);
    CHECK(lrc == 1 && got_len == 32 && got_sz == BLOB_SZ && got_blob != NULL &&
          got_blob[0] == 0x5C && strcmp(got_key, key32) == 0,
          "longest-complete-prefix disk lookup failed (lrc=%d len=%d)", lrc, got_len);
    free(got_blob);

    /* (c) Strictly causal prefix-only: changing token 0 (suffix still matches!) must NOT match! */
    int32_t bad_prompt[48];
    memcpy(bad_prompt, prompt, sizeof(prompt));
    bad_prompt[0] = 99999; /* Break prefix at pos 0; suffix [1..47] identical */
    got_blob = NULL;
    lrc = sched_disk_ckpt_acquire_blob(&s, 5, ctx_key, "", bad_prompt, 48, 0,
                                       got_key, &got_len, &got_blob, &got_sz, &got_fbytes);
    CHECK(lrc == 0 && got_blob == NULL,
          "mismatched causal prefix must NEVER reuse suffix (lrc=%d)", lrc);

    /* (d) Stale req_gen prefetch discard on cancel: must free ready/in-flight buffer with zero leaks */
    sched_disk_prefetch_start(&s, 6, ctx_key, key32, prompt, 48, 32);
    sched_disk_prefetch_discard(&s, 6);
    /* Start another, let worker finish, then discard */
    sched_disk_prefetch_start(&s, 7, ctx_key, key32, prompt, 48, 32);
    for (int w = 0; w < 200; w++) {
        pthread_mutex_lock(&s.disk_mu);
        bool done_pf = false;
        for (int i = 0; i < DISK_PREFETCH_SLOTS; i++) {
            if (s.disk_prefetches[i].valid && s.disk_prefetches[i].req_gen == 7 && s.disk_prefetches[i].ready) {
                done_pf = true;
            }
        }
        pthread_mutex_unlock(&s.disk_mu);
        if (done_pf) break;
        usleep(1000);
    }
    sched_disk_prefetch_discard(&s, 7);

    /* (e) Byte-bounded queue cap: hold disk_pending_bytes >= cap -> enqueue must reject with -ENOSPC */
    pthread_mutex_lock(&s.disk_mu);
    uint64_t saved_pending = s.disk_pending_bytes;
    s.disk_pending_bytes = 6000u; /* 6000 + 4096 > 8192 cap */
    pthread_mutex_unlock(&s.disk_mu);
    uint8_t *b_over = (uint8_t *)malloc(BLOB_SZ);
    CHECK(b_over != NULL, "malloc b_over");
    memset(b_over, 0x33, BLOB_SZ);
    int ov_rc = sched_disk_ckpt_enqueue_blob(&s, 8, ctx_key, key20, prompt, 20, b_over, BLOB_SZ);
    CHECK(ov_rc == -ENOSPC, "expected -ENOSPC when exceeding byte-bounded disk cap (got %d)", ov_rc);
    free(b_over);
    pthread_mutex_lock(&s.disk_mu);
    s.disk_pending_bytes = saved_pending;
    pthread_mutex_unlock(&s.disk_mu);

    sched_disk_worker_destroy(&s);
    CHECK(s.stats.disk_ckpt_saves >= 2, "expected >= 2 async disk saves (got %llu)",
          (unsigned long long)s.stats.disk_ckpt_saves);

    /* Clean up temporary checkpoint files & directory */
    char p20[640], p32[640];
    snprintf(p20, sizeof(p20), "%s/%s.tckp", dir, key20);
    snprintf(p32, sizeof(p32), "%s/%s.tckp", dir, key32);
    unlink(p20);
    unlink(p32);
    rmdir(dir);
    owner_destroy(&s);
    printf("ok (9) P1-B async disk checkpoints: off-thread save, causal prefix index, stale prefetch discard, byte cap\n");
}

/* ================================================================= (10) E2 TriPiReqOptions, MKKV ownership, v2 keys & legacy disk reject */
typedef struct {
    int release_calls;
} FakeMkkvCtx;

static void fake_mkkv_release(void *ctx, void *ref) {
    (void)ref;
    FakeMkkvCtx *mc = (FakeMkkvCtx *)ctx;
    if (mc) mc->release_calls++;
}

static void test_req_opts_mkkv_and_v2_keys(void) {
    TriPiScheduler s;
    sched_fake(&s, 4);
    s.info.family  = TRIPI_FAMILY_QWEN4;
    s.info.nl      = 12;
    s.info.H       = 64;
    s.info.NH      = 4;
    s.info.NKV     = 2;
    s.info.HD      = 16;
    s.info.vocab   = 1024;
    s.info.tmax    = 256;
    snprintf(s.info.model_fp, sizeof(s.info.model_fp), "model_fp_v2_sched_unit");
    snprintf(s.info.tok_fp,   sizeof(s.info.tok_fp),   "tok_fp_v2_sched_unit");

    /* Build rich TriPiReqOptions (no stop_strings here since test_sched_unit stubs tripi_stop_match_init) */
    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);
    opts.min_p             = 0.05f;
    opts.presence_penalty  = 0.5f;
    opts.frequency_penalty = 0.25f;
    opts.logprobs          = true;
    opts.top_logprobs      = 5;
    opts.priority          = 10;
    opts.timeout_ms        = 2500ULL;
    opts.state_option_flags = TRIPI_STATE_OPT_EXACT_KV;
    CHECK(tripi_req_opts_add_logit_bias(&opts, 42, 1.5f) == 0, "add bias 42");
    CHECK(tripi_req_opts_add_logit_bias(&opts, 7, -2.5f) == 0, "add bias 7");
    CHECK(tripi_req_opts_add_adapter(&opts, "lora_sha_alpha", 0.75f) == 0, "add adapter");
    CHECK(tripi_req_opts_set_model_namespace(&opts, "ns/prod") == 0, "set ns");
    CHECK(tripi_req_opts_set_renderer_digest(&opts, "ren_digest_v1") == 0, "set renderer");
    CHECK(tripi_req_opts_set_state_options_digest(&opts, "state_kv_q8") == 0, "set state dig");
    CHECK(tripi_req_opts_set_tenant_id(&opts, "tenant_a") == 0, "set tenant");
    CHECK(tripi_req_opts_set_conversation_id(&opts, "conv_1") == 0, "set conv");
    CHECK(tripi_req_opts_set_request_id(&opts, "req_001") == 0, "set req_id");
    CHECK(tripi_req_opts_set_constraint(&opts, TRIPI_CONSTRAINT_REGEX, "[a-z]+", 6u, true) == 0, "set regex");

    int32_t prompt[24];
    for (int i = 0; i < 24; i++) prompt[i] = 10 + i;
    uint8_t dummy_mkkv[32];
    memset(dummy_mkkv, 0x5A, sizeof(dummy_mkkv));
    FakeMkkvCtx mctx = { 0 };
    int fake_ref_obj = 1;

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids          = prompt;
    sub.n_prompt            = 24;
    sub.prefix_len          = 16;
    sub.stream              = true;
    sub.opts                = &opts;
    sub.mkkv_v2_blob        = dummy_mkkv;
    sub.mkkv_v2_len         = sizeof(dummy_mkkv);
    sub.mkkv_v2_ref         = &fake_ref_obj;
    sub.mkkv_v2_ref_ctx     = &mctx;
    sub.mkkv_v2_ref_release = fake_mkkv_release;

    /* (a) Rejection on conflicting tenant_id must NOT release caller's borrowed MKKV ref */
    snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "tenant_other");
    CHECK(tripi_scheduler_submit(&s, &sub) == NULL, "conflicting tenant must fail");
    CHECK(mctx.release_calls == 0, "rejected submit must not release borrowed MKKV ref");
    snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "tenant_a");

    /* (b) Rejection on invalid opts (out-of-vocab logit bias) must NOT release borrowed MKKV ref */
    TriPiReqOptions bad_opts;
    CHECK(tripi_req_opts_clone(&opts, &bad_opts) == 0, "clone opts");
    CHECK(tripi_req_opts_add_logit_bias(&bad_opts, 2000, 1.0f) == 0, "add oov bias");
    sub.opts = &bad_opts;
    CHECK(tripi_scheduler_submit(&s, &sub) == NULL, "oov logit_bias must be rejected");
    CHECK(mctx.release_calls == 0, "invalid opts submit must not release borrowed MKKV ref");
    tripi_req_opts_destroy(&bad_opts);
    sub.opts = &opts;

    /* (c) Rejection on stopped scheduler must NOT release borrowed MKKV ref */
    atomic_store_explicit(&s.stop, true, memory_order_release);
    CHECK(tripi_scheduler_submit(&s, &sub) == NULL, "stopped submit must fail");
    CHECK(mctx.release_calls == 0, "stopped submit must not release borrowed MKKV ref");
    atomic_store_explicit(&s.stop, false, memory_order_release);

    /* (d) Successful submit: measure allocations, deep-copy isolation, and exact-once MKKV release */
    unsigned long a0 = t_allocs;
    TriPiSchedReq *r = tripi_scheduler_submit(&s, &sub);
    unsigned long rich_allocs = t_allocs - a0;
    CHECK(r != NULL && rich_allocs >= 10, "rich submit succeeded (%lu allocs)", rich_allocs);
    CHECK(mctx.release_calls == 0, "MKKV ref still alive while request active");

    /* Mutate & destroy caller's opts; scheduler's cloned copy must remain intact */
    TriPiReqOptions snapshot;
    CHECK(tripi_req_opts_clone(&opts, &snapshot) == 0, "snapshot opts");
    tripi_req_opts_destroy(&opts);
    const TriPiReqOptions *owned = tripi_sched_req_options(r);
    CHECK(owned != NULL && tripi_req_opts_equal(owned, &snapshot), "scheduler deep-copied opts intact");
    CHECK(owned->n_logit_biases == 2u && owned->logit_biases[0].token_id == 7 &&
          owned->logit_biases[1].token_id == 42, "logit_biases canonicalized ascending");

    fake_dequeue(&s, r);
    tripi_sched_req_release(r);
    CHECK(mctx.release_calls == 0, "MKKV ref alive until last ref drops");
    tripi_sched_req_release(r);
    CHECK(mctx.release_calls == 1, "MKKV ref released exactly once on destroy");

    /* (e) Partial allocation OOM sweep across ALL allocations of rich submit + borrowed MKKV ref */
    sub.opts = &snapshot;
    mctx.release_calls = 0;
    for (unsigned long fail_at = 1; fail_at <= rich_allocs; fail_at++) {
        t_allocs_until_fail = (int)(fail_at - 1u);
        CHECK(tripi_scheduler_submit(&s, &sub) == NULL, "rich OOM at alloc %lu must fail", fail_at);
        CHECK(t_allocs_until_fail == -1, "rich OOM alloc %lu not hit", fail_at);
        CHECK(mctx.release_calls == 0, "OOM at alloc %lu must NOT release borrowed MKKV ref", fail_at);
    }

    /* (f) Versioned v2 ctx/prefix keys: state-changing fields partition, sampling-only fields do not */
    TriPiPrefixIdentity pid;
    memset(&pid, 0, sizeof(pid));
    snprintf(pid.template_id, sizeof(pid.template_id), "qwen4");
    char k_base[TRIPI_SHA256_HEX], k_samp[TRIPI_SHA256_HEX], k_ad[TRIPI_SHA256_HEX],
         k_ren[TRIPI_SHA256_HEX], k_ns[TRIPI_SHA256_HEX], k_st[TRIPI_SHA256_HEX];
    compute_prefix_key(&s.info, &pid, &snapshot, prompt, 16, k_base);

    TriPiReqOptions opt_samp;
    CHECK(tripi_req_opts_clone(&snapshot, &opt_samp) == 0, "clone samp");
    opt_samp.min_p = 0.2f;
    opt_samp.typical_p = 0.8f;
    opt_samp.presence_penalty = -1.0f;
    opt_samp.frequency_penalty = 1.5f;
    opt_samp.logprobs = false;
    opt_samp.top_logprobs = 0;
    opt_samp.priority = -50;
    opt_samp.timeout_ms = 99999ULL;
    CHECK(tripi_req_opts_set_request_id(&opt_samp, "req_different") == 0, "req_id diff");
    compute_prefix_key(&s.info, &pid, &opt_samp, prompt, 16, k_samp);
    CHECK(strcmp(k_base, k_samp) == 0, "sampling-only & tracing options must NOT alter v2 prefix key");

    TriPiReqOptions opt_ad;
    CHECK(tripi_req_opts_clone(&snapshot, &opt_ad) == 0, "clone ad");
    opt_ad.adapters[0].scale = 0.5f;
    compute_prefix_key(&s.info, &pid, &opt_ad, prompt, 16, k_ad);
    CHECK(strcmp(k_base, k_ad) != 0, "adapter scale must partition v2 prefix key");

    TriPiReqOptions opt_ren;
    CHECK(tripi_req_opts_clone(&snapshot, &opt_ren) == 0, "clone ren");
    CHECK(tripi_req_opts_set_renderer_digest(&opt_ren, "ren_digest_v2") == 0, "ren v2");
    compute_prefix_key(&s.info, &pid, &opt_ren, prompt, 16, k_ren);
    CHECK(strcmp(k_base, k_ren) != 0, "renderer_digest must partition v2 prefix key");

    TriPiReqOptions opt_ns;
    CHECK(tripi_req_opts_clone(&snapshot, &opt_ns) == 0, "clone ns");
    CHECK(tripi_req_opts_set_model_namespace(&opt_ns, "ns/staging") == 0, "ns staging");
    compute_prefix_key(&s.info, &pid, &opt_ns, prompt, 16, k_ns);
    CHECK(strcmp(k_base, k_ns) != 0, "model_namespace must partition v2 prefix key");

    TriPiReqOptions opt_st;
    CHECK(tripi_req_opts_clone(&snapshot, &opt_st) == 0, "clone st");
    opt_st.state_option_flags = TRIPI_STATE_OPT_BOUNDED_KV;
    compute_prefix_key(&s.info, &pid, &opt_st, prompt, 16, k_st);
    CHECK(strcmp(k_base, k_st) != 0, "state_option_flags must partition v2 prefix key");

    /* (g) Incompatible legacy v1 TCKP0001 disk checkpoint file is cleanly rejected */
    char dir_tmpl[] = "/tmp/tripi_sched_v1rej_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp v1rej");
    uint8_t pay[64];
    memset(pay, 0xCC, sizeof(pay));
    TriPiDiskCkptHeader v1hdr;
    memset(&v1hdr, 0, sizeof(v1hdr));
    memcpy(v1hdr.magic, "TCKP0001", 8u);
    v1hdr.version       = 1u; /* Legacy incompatible v1 header */
    v1hdr.family        = (uint32_t)s.info.family;
    v1hdr.nl            = (uint32_t)s.info.nl;
    v1hdr.H             = (uint32_t)s.info.H;
    v1hdr.NH            = (uint32_t)s.info.NH;
    v1hdr.NKV           = (uint32_t)s.info.NKV;
    v1hdr.HD            = (uint32_t)s.info.HD;
    v1hdr.kv_type       = (uint32_t)s.info.kv_type;
    v1hdr.n_pos         = 16;
    v1hdr.flags         = 0u;
    v1hdr.payload_bytes = sizeof(pay);
    sched_sha256_raw(k_base, 64u, v1hdr.key_sha256);
    sched_sha256_raw(prompt, 16u * sizeof(int32_t), v1hdr.tokens_sha256);
    sched_sha256_raw(pay, sizeof(pay), v1hdr.payload_sha256);
    sched_sha256_raw(&v1hdr, offsetof(TriPiDiskCkptHeader, header_sha256), v1hdr.header_sha256);

    char v1path[640];
    snprintf(v1path, sizeof(v1path), "%s/%s.tckp", dir, k_base);
    int fd = open(v1path, O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0600);
    CHECK(fd >= 0, "open v1path");
    CHECK(write_all_fd(fd, &v1hdr, sizeof(v1hdr)) == 0 && write_all_fd(fd, pay, sizeof(pay)) == 0,
          "write legacy v1 ckpt");
    close(fd);

    uint8_t *got_blob = NULL;
    size_t got_sz = 0;
    uint64_t got_bytes = 0;
    int lrc = sched_disk_ckpt_read_blob(dir, &s.info, k_base, prompt, 16, &got_blob, &got_sz, &got_bytes);
    CHECK(lrc == -1 && got_blob == NULL, "legacy v1 disk ckpt must be rejected (lrc=%d)", lrc);
    unlink(v1path);
    rmdir(dir);

    tripi_req_opts_destroy(&opt_samp);
    tripi_req_opts_destroy(&opt_ad);
    tripi_req_opts_destroy(&opt_ren);
    tripi_req_opts_destroy(&opt_ns);
    tripi_req_opts_destroy(&opt_st);
    tripi_req_opts_destroy(&snapshot);
    owner_destroy(&s);
    printf("ok (10) E2 TriPiReqOptions deep-copy, %lu OOM paths, MKKV transfer, v2 keys, legacy v1 disk reject\n",
           rich_allocs);
}

/* ================================================================= (11) S1 pending bounds & dequeue-time expiry before slot alloc */
static void test_s1_pending_bounds_and_dequeue_expiry(void) {
    TriPiScheduler s;
    sched_fake(&s, 4);
    s.cfg.max_queued            = 3;
    s.cfg.max_queued_per_tenant = 2;

    int32_t ids[2] = { 7, 8 };
    uint8_t dummy_mkkv[16] = { 0x42 };
    FakeMkkvCtx mctx = { 0 };
    int fake_ref = 1;

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids          = ids;
    sub.n_prompt            = 2;
    sub.stream              = false;
    sub.tenant_id           = "t_pend";
    sub.mkkv_v2_blob        = dummy_mkkv;
    sub.mkkv_v2_len         = sizeof(dummy_mkkv);
    sub.mkkv_v2_ref         = &fake_ref;
    sub.mkkv_v2_ref_ctx     = &mctx;
    sub.mkkv_v2_ref_release = fake_mkkv_release;

    /* (a) Pending pre-publication reservation counts toward BOTH global and per-tenant caps! */
    int pend_tidx = -1;
    pthread_mutex_lock(&s.mu);
    CHECK(sched_q_reserve_pending_locked(&s, "t_pend", &pend_tidx) == TRIPI_SCHED_OK && pend_tidx >= 0,
          "reserve pending 1");
    CHECK(s.n_pending == 1 && s.tenants[pend_tidx].pending_count == 1, "pending count == 1");
    pthread_mutex_unlock(&s.mu);

    /* One real submit for t_pend succeeds (pending=1 + queued=1 == 2 == per-tenant cap) */
    TriPiSchedSubmitStatus st = TRIPI_SCHED_ERR_INVALID;
    TriPiSchedReq *r1 = tripi_scheduler_submit_ex(&s, &sub, &st);
    CHECK(r1 != NULL && st == TRIPI_SCHED_OK, "submit r1 ok while 1 pending");

    /* Second real submit for t_pend hits ERR_FULL_TENANT because pending(1)+queued(1)==2! */
    CHECK(tripi_scheduler_submit_ex(&s, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_FULL_TENANT,
          "pending+queued must enforce ERR_FULL_TENANT (got %d)", (int)st);
    CHECK(mctx.release_calls == 0, "FULL_TENANT must not release MKKV ref");

    /* Another tenant submits 1 -> global pending(1)+queued(2)==3 == max_queued! */
    sub.tenant_id = "t_other";
    TriPiSchedReq *r2 = tripi_scheduler_submit_ex(&s, &sub, &st);
    CHECK(r2 != NULL && st == TRIPI_SCHED_OK, "submit r2 ok");

    /* Third tenant hits ERR_FULL_GLOBAL because pending(1)+queued(2)==3 == max_queued! */
    sub.tenant_id = "t_third";
    CHECK(tripi_scheduler_submit_ex(&s, &sub, &st) == NULL && st == TRIPI_SCHED_ERR_FULL_GLOBAL,
          "pending+queued must enforce ERR_FULL_GLOBAL (got %d)", (int)st);
    CHECK(mctx.release_calls == 0, "FULL_GLOBAL must not release MKKV ref");

    /* Release the pending reservation -> global drops to 2/3, t_third now succeeds! */
    pthread_mutex_lock(&s.mu);
    sched_q_unreserve_pending_locked(&s, pend_tidx);
    pthread_mutex_unlock(&s.mu);
    TriPiSchedReq *r3 = tripi_scheduler_submit_ex(&s, &sub, &st);
    CHECK(r3 != NULL && st == TRIPI_SCHED_OK, "submit r3 succeeds after pending unreserve");

    /* (b) Dequeue-time deadline sweep in sched_q_select_next BEFORE slot allocation!
     *     Backdate r1 & r2 deadlines into the past while r3 remains live (no timer thread running). */
    pthread_mutex_lock(&s.mu);
    r1->has_deadline = true;
    r1->deadline_ns  = 1ULL;
    r2->has_deadline = true;
    r2->deadline_ns  = 2ULL;
    sched_recompute_earliest_deadline_locked(&s);
    CHECK(s.has_earliest_deadline && s.earliest_deadline_ns == 1ULL, "earliest deadline recomputed");

    TriPiSchedReq *expired[4];
    int n_exp = 0;
    int sid = -1;
    TriPiSchedReq *picked = sched_q_select_next(
        &s, SCHED_SEL_ANY, /*need_slot=*/true, /*reject_single_when_idle=*/false,
        &sid, NULL, expired, 4, &n_exp);
    CHECK(n_exp == 2, "expected 2 expired requests swept before slot alloc (got %d)", n_exp);
    CHECK(picked == r3 && sid >= 0, "only live r3 allocated slot %d", sid);
    /* Verify ONLY 1 slot was allocated (never for expired r1/r2!) */
    int active_slots = 0;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s.slot_state[i] == 1) active_slots++;
    }
    CHECK(active_slots == 1 && s.slot_gen[sid] == r3->req_gen,
          "exactly 1 active slot owned by r3 (active_slots=%d)", active_slots);
    r3->slot_id = sid;
    pthread_mutex_unlock(&s.mu);

    /* Finish detached expired requests OUTSIDE s.mu and verify distinct TRIPI_FINISH_TIMEOUT */
    for (int i = 0; i < n_exp; i++) {
        req_finish_ex(&s, expired[i], -ETIMEDOUT, TRIPI_FINISH_TIMEOUT, "timeout", false);
    }
    CHECK(tripi_sched_req_was_timed_out(r1) && !tripi_sched_req_was_cancelled(r1) &&
          tripi_sched_req_finish_reason(r1) == TRIPI_FINISH_TIMEOUT, "r1 TRIPI_FINISH_TIMEOUT");
    CHECK(tripi_sched_req_was_timed_out(r2) && !tripi_sched_req_was_cancelled(r2) &&
          tripi_sched_req_finish_reason(r2) == TRIPI_FINISH_TIMEOUT, "r2 TRIPI_FINISH_TIMEOUT");
    req_finish(&s, r3, 0, "stop");

    tripi_sched_req_release(r1);
    tripi_sched_req_release(r2);
    tripi_sched_req_release(r3);
    CHECK(mctx.release_calls == 3, "exact-once MKKV release for all 3 accepted reqs (got %d)", mctx.release_calls);
    CHECK(s.n_pending == 0 && s.n_waiting == 0, "all counters clean");
    owner_destroy(&s);
    printf("ok (11) S1 pending pre-publication bounds + dequeue-time expiry before slot alloc (zero wasted slots)\n");
}

/* Mock hook for per-request LoRA scale switching (strong overrides weak in tripi_scheduler.c) */
static int   g_lora_scale_calls = 0;
static float g_lora_scale_last  = -1.0f;
static int   g_lora_scale_rc    = 0;
int tripi_engine_set_lora_scale_mult(TriPiEngine *eng, float scale_mult) {
    (void)eng;
    g_lora_scale_calls++;
    if (g_lora_scale_rc != 0) return g_lora_scale_rc;
    g_lora_scale_last = scale_mult;
    return 0;
}

static void test_lora_scale_batch_isolation_and_sync(void) {
    TriPiScheduler s;
    owner_init(&s);
    s.info.can_batch   = true;
    s.info.has_lora    = true;
    s.info.max_batch_cap = 4;
    s.info.vocab       = 1024;
    s.info.tmax        = 256;
    s.cfg.max_batch    = 4;
    s.cfg.max_total_slots = 4;
    s.cfg.force_batch_path = true;
    s.active_lora_scale_mult = 1.0f;
    s.lora_scale_synced      = false;

    g_lora_scale_calls = 0;
    g_lora_scale_last  = -1.0f;
    g_lora_scale_rc    = 0;

    TriPiReqOptions o_mem, o_plain, o_plain2, o_neg0;
    tripi_req_opts_init_default(&o_mem);
    tripi_req_opts_init_default(&o_plain);
    tripi_req_opts_init_default(&o_plain2);
    tripi_req_opts_init_default(&o_neg0);
    CHECK(tripi_req_opts_add_adapter(&o_mem,    "ad_a", 1.0f) == 0, "opt mem");
    CHECK(tripi_req_opts_add_adapter(&o_plain,  "ad_a", 0.5f) == 0, "opt plain");
    CHECK(tripi_req_opts_add_adapter(&o_plain2, "ad_a", 0.0f) == 0, "opt zero");
    CHECK(tripi_req_opts_add_adapter(&o_neg0,   "ad_a", -0.0f) == 0, "opt neg0");

    TriPiSchedReq r_mem, r_plain, r_plain2, r_neg0;
    memset(&r_mem, 0, sizeof(r_mem));
    memset(&r_plain, 0, sizeof(r_plain));
    memset(&r_plain2, 0, sizeof(r_plain2));
    memset(&r_neg0, 0, sizeof(r_neg0));
    r_mem.opts    = o_mem;
    r_plain.opts  = o_plain;
    r_plain2.opts = o_plain2;
    r_neg0.opts   = o_neg0;

    CHECK(!sched_req_adapters_match(&r_mem, &r_plain), "different LoRA scales must not co-batch");
    CHECK(sched_req_adapters_match(&r_plain2, &r_neg0), "canonical +0.0f and -0.0f must match");

    /* When s->info.has_lora is false, sched_sync_lora_scale_for_req is a no-op. */
    s.info.has_lora = false;
    CHECK(sched_sync_lora_scale_for_req(&s, &r_plain) == 0, "no-lora sync returns 0");
    CHECK(g_lora_scale_calls == 0, "no-lora sync does not call engine setter");
    s.info.has_lora = true;

    /* Queue r_mem (1.0f) and r_plain (0.5f): admission must admit ONLY r_mem, set scale 1.0f,
     * and signal a drain before admitting r_plain. */
    r_mem.req_gen = 1;
    r_mem.tenant_idx = -1;
    r_mem.n_prompt = 8;
    r_plain.req_gen = 2;
    r_plain.tenant_idx = -1;
    r_plain.n_prompt = 8;

    TriPiSchedReq *expired[4] = {0};
    int n_exp = 0;
    TriPiSchedReq *scale_failed = NULL;
    pthread_mutex_lock(&s.mu);
    sched_q_push(&s, &r_mem, NULL, false);
    sched_q_push(&s, &r_plain, NULL, false);
    sched_admit_batch_ex_locked(&s, expired, 4, &n_exp, &scale_failed);
    pthread_mutex_unlock(&s.mu);
    CHECK(scale_failed == NULL && n_exp == 0, "admit 1.0f succeeds cleanly");
    CHECK(s.n_active == 1 && s.active[0] == &r_mem, "only 1.0f request admitted");
    CHECK(s.n_waiting == 1 && s.wait_head == &r_plain, "0.5f request waits for drain");
    CHECK(s.stats.queue_batch_drains >= 1, "drain counter incremented on scale mismatch");
    CHECK(g_lora_scale_calls == 1 && g_lora_scale_last == 1.0f, "engine scale synced to 1.0f");

    /* Drain r_mem, then admit r_plain -> engine scale switches to 0.5f at quiescent boundary. */
    s.active[0] = NULL;
    s.n_active  = 0;
    s.slot_state[r_mem.slot_id] = 0;
    pthread_mutex_lock(&s.mu);
    sched_admit_batch_ex_locked(&s, expired, 4, &n_exp, &scale_failed);
    pthread_mutex_unlock(&s.mu);
    CHECK(scale_failed == NULL && n_exp == 0, "admit 0.5f succeeds cleanly");
    CHECK(s.n_active == 1 && s.active[0] == &r_plain, "0.5f request admitted after drain");
    CHECK(g_lora_scale_calls == 2 && g_lora_scale_last == 0.5f, "engine scale synced to 0.5f");

    /* Fail-closed: if engine rejects a scale switch, admission returns it via out_scale_failed. */
    s.active[0] = NULL;
    s.n_active  = 0;
    s.slot_state[r_plain.slot_id] = 0;
    r_plain2.req_gen = 3;
    r_plain2.tenant_idx = -1;
    r_plain2.n_prompt = 8;
    g_lora_scale_rc = -1;
    pthread_mutex_lock(&s.mu);
    sched_q_push(&s, &r_plain2, NULL, false);
    sched_admit_batch_ex_locked(&s, expired, 4, &n_exp, &scale_failed);
    pthread_mutex_unlock(&s.mu);
    CHECK(scale_failed == &r_plain2 && n_exp == 0, "scale error reported via out_scale_failed, not timeout");
    CHECK(s.n_active == 0, "failed request not admitted");

    tripi_req_opts_destroy(&o_mem);
    tripi_req_opts_destroy(&o_plain);
    tripi_req_opts_destroy(&o_plain2);
    tripi_req_opts_destroy(&o_neg0);
    owner_destroy(&s);
    printf("ok (12) LoRA scale batch isolation, quiescent sync & fail-closed admission\n");
}

/* ================================================================= (13) Phase 1.3a submit/stop/destroy pending race & CLOCK_MONOTONIC */
static _Atomic int g_p13_in_pending;
static _Atomic int g_p13_release;

static void p13_pending_calloc_hook(void) {
    atomic_store_explicit(&g_p13_in_pending, 1, memory_order_release);
    /* Hold inside submit_ex() AFTER sched_q_reserve_pending_locked() incremented s->n_pending
     * until stop() has entered and is waiting on n_pending == 0. */
    while (atomic_load_explicit(&g_p13_release, memory_order_acquire) == 0) {
        usleep(500);
    }
}

typedef struct {
    TriPiScheduler        *sched;
    bool                   use_prefix;
    TriPiSchedReq         *ret;
    TriPiSchedSubmitStatus status;
} P13SubmitCtx;

static void *p13_submit_thread(void *arg) {
    P13SubmitCtx *ctx = (P13SubmitCtx *)arg;
    int32_t ids[32];
    for (int i = 0; i < 32; i++) ids[i] = 10 + i;
    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = ids;
    sub.n_prompt   = 32;
    sub.prefix_len = ctx->use_prefix ? 20 : 0;
    sub.stream     = true;
    t_on_calloc_hook = p13_pending_calloc_hook;
    ctx->status = TRIPI_SCHED_OK;
    ctx->ret = tripi_scheduler_submit_ex(ctx->sched, &sub, &ctx->status);
    return NULL;
}

typedef struct {
    TriPiScheduler *sched;
    _Atomic int     stop_done;
} P13StopCtx;

static void *p13_stop_destroy_thread(void *arg) {
    P13StopCtx *sc = (P13StopCtx *)arg;
    tripi_scheduler_stop(sc->sched);
    atomic_store_explicit(&sc->stop_done, 1, memory_order_release);
    /* Immediately destroy s (destroying s->mu and s->disk_mu and freeing s) BEFORE joining submitter! */
    tripi_scheduler_destroy(sc->sched);
    return NULL;
}

static void test_submit_pending_vs_stop_destroy_and_monotonic(void) {
    /* Subtest A: Both non-disk-prefetch and disk-prefetch paths of submit_ex() racing with stop()+destroy() */
    for (int mode = 0; mode < 2; mode++) {
        char dir_tmpl[] = "/tmp/tripi_sched_p13_XXXXXX";
        char *dir = (mode == 1) ? mkdtemp(dir_tmpl) : NULL;
        if (mode == 1) CHECK(dir != NULL, "mkdtemp p13");

        TriPiScheduler *s = (TriPiScheduler *)calloc(1, sizeof(TriPiScheduler));
        CHECK(s != NULL, "calloc sched");
        owner_init(s);
        s->info.family            = TRIPI_FAMILY_DENSE;
        s->info.nl                = 4;
        s->info.H                 = 32;
        s->info.NH                = 2;
        s->info.NKV               = 2;
        s->info.HD                = 16;
        s->info.vocab             = 1024;
        s->info.tmax              = 256;
        s->cfg.max_batch          = 2;
        s->cfg.max_queued         = 8;
        s->cfg.sse_high_water_bytes  = 4096;
        s->cfg.sse_hard_water_bytes  = 16384;
        s->cfg.sse_stall_deadline_ms = 5000;
        if (dir) {
            snprintf(s->checkpoint_dir, sizeof(s->checkpoint_dir), "%s", dir);
            CHECK(sched_disk_worker_start(s) == 0, "sched_disk_worker_start p13");
        }

        atomic_store(&g_p13_in_pending, 0);
        atomic_store(&g_p13_release, 0);

        P13SubmitCtx sctx = { s, mode == 1, NULL, TRIPI_SCHED_OK };
        pthread_t sub_th, stop_th;
        CHECK(pthread_create(&sub_th, NULL, p13_submit_thread, &sctx) == 0, "spawn submit");

        /* Wait until submitter has reserved s->n_pending == 1 */
        while (atomic_load_explicit(&g_p13_in_pending, memory_order_acquire) == 0) {
            usleep(200);
        }
        pthread_mutex_lock(&s->mu);
        CHECK(s->n_pending == 1, "expected n_pending==1 (got %d)", s->n_pending);
        pthread_mutex_unlock(&s->mu);

        /* Spawn stopper that calls tripi_scheduler_stop(s) + immediate tripi_scheduler_destroy(s) */
        P13StopCtx stop_ctx = { s, 0 };
        CHECK(pthread_create(&stop_th, NULL, p13_stop_destroy_thread, &stop_ctx) == 0, "spawn stop");

        /* Verify stop() stays blocked while n_pending == 1 */
        usleep(12000);
        CHECK(atomic_load_explicit(&stop_ctx.stop_done, memory_order_acquire) == 0,
              "tripi_scheduler_stop() returned prematurely while n_pending == 1 (mode=%d)", mode);

        /* Release submitter; stopper must now finish stop() + destroy() cleanly with zero race/UAF */
        atomic_store_explicit(&g_p13_release, 1, memory_order_release);
        CHECK(pthread_join(stop_th, NULL) == 0, "join stop");
        CHECK(pthread_join(sub_th, NULL) == 0, "join submit");
        CHECK(sctx.ret == NULL && sctx.status == TRIPI_SCHED_ERR_SHUTDOWN,
              "submitter must observe ERR_SHUTDOWN (ret=%p st=%d)", (void *)sctx.ret, (int)sctx.status);

        if (dir) CHECK(rmdir(dir) == 0, "rmdir p13");
    }

    /* Subtest B: Verify wake_cv uses CLOCK_MONOTONIC (a +15 ms monotonic deadline must genuinely wait,
     * not return ETIMEDOUT immediately as it would if wake_cv were CLOCK_REALTIME!) */
    {
        TriPiScheduler s;
        owner_init(&s);
        uint64_t t0 = sched_mono_ns();
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_nsec += 15000000L; /* +15 ms */
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_mutex_lock(&s.mu);
        int wrc = pthread_cond_timedwait(&s.wake_cv, &s.mu, &ts);
        pthread_mutex_unlock(&s.mu);
        uint64_t dt_ms = (sched_mono_ns() - t0) / 1000000ULL;
        CHECK(wrc == ETIMEDOUT && dt_ms >= 10ULL,
              "wake_cv CLOCK_MONOTONIC timedwait failed (wrc=%d dt_ms=%llu)",
              wrc, (unsigned long long)dt_ms);
        owner_destroy(&s);
    }

    printf("ok (13) Phase 1.3a submit_ex(n_pending) vs stop()+destroy() race barrier & CLOCK_MONOTONIC wake_cv/drain_cv\n");
}

/* ================================================================= (14) --max-batch 1 single-stream routing */
static void test_max_batch_one_single_stream_routing(void) {
    TriPiScheduler s;
    sched_fake(&s, 1);
    s.info.max_batch_cap   = 4;
    s.cfg.max_prefix_slots = 0;

    TriPiSchedReq plain;
    memset(&plain, 0, sizeof(plain));
    plain.n_prompt = 512;

    /* B=1, cold (no prefix store): plain CPU text goes single-stream, idle or not. */
    CHECK(req_wants_single_stream(&s, &plain, 0), "B=1 cold plain text must route single-stream");
    CHECK(req_wants_single_stream(&s, &plain, 3), "B=1 with waiters must still route single-stream");

    /* Keyed requests with no prefix store cannot use the batch-path cache either. */
    TriPiSchedReq keyed = plain;
    memset(keyed.ctx_key, 'a', 64);
    keyed.prefix_len = 32;
    memset(keyed.prefix_key, 'b', 64);
    CHECK(req_wants_single_stream(&s, &keyed, 0), "B=1 keyed request without prefix store goes single");

    /* With RAM prefix slots, keyed requests stay on the batch path (prefix reuse unchanged)... */
    s.cfg.max_prefix_slots = 8;
    CHECK(!req_wants_single_stream(&s, &keyed, 0), "B=1 keyed request with prefix slots stays batch");
    TriPiSchedReq conv_only = plain;
    memset(conv_only.ctx_key, 'a', 64);
    /* n_waiting=1 skips the idle accelerator probe (engine MTP query is not stubbed). */
    CHECK(!req_wants_single_stream(&s, &conv_only, 1), "B=1 conversation request with slots stays batch");
    TriPiSchedReq split_only = plain;
    split_only.prefix_len = 32;
    memset(split_only.prefix_key, 'b', 64);
    CHECK(!req_wants_single_stream(&s, &split_only, 0), "B=1 split-prefix request with slots stays batch");
    /* ...while unkeyed or too-short keyed requests still go single-stream. */
    CHECK(req_wants_single_stream(&s, &plain, 0), "B=1 unkeyed request goes single with slots");
    TriPiSchedReq short_keyed = plain;
    short_keyed.n_prompt = 16;
    memset(short_keyed.ctx_key, 'a', 64);
    CHECK(req_wants_single_stream(&s, &short_keyed, 0), "B=1 n_prompt<=16 ctx key cannot hit: single");

    /* A disk checkpoint store alone also keeps keyed requests on the batch path. */
    s.cfg.max_prefix_slots = 0;
    snprintf(s.checkpoint_dir, sizeof(s.checkpoint_dir), "/nonexistent-ckpt");
    CHECK(!req_wants_single_stream(&s, &keyed, 0), "B=1 keyed request with disk store stays batch");
    CHECK(req_wants_single_stream(&s, &plain, 0), "B=1 unkeyed request with disk store goes single");
    s.checkpoint_dir[0] = '\0';

    /* A backend cap of 1 is the same as --max-batch 1. */
    s.cfg.max_batch = 4;
    s.info.max_batch_cap = 1;
    CHECK(req_wants_single_stream(&s, &plain, 0), "backend cap 1 routes single-stream");

    /* B>1 is unchanged: plain CPU text (no accelerators) keeps the batch path. The idle unkeyed
     * case consults the engine MTP probe (not stubbed here), so it is covered with waiters and
     * with a keyed idle request, where that probe is never reached. */
    s.info.max_batch_cap = 4;
    CHECK(!req_wants_single_stream(&s, &plain, 2), "B=4 plain CPU text with waiters stays batch");
    CHECK(!req_wants_single_stream(&s, &split_only, 0), "B=4 idle split-prefix request stays batch");
    s.cfg.max_prefix_slots = 0;
    CHECK(!req_wants_single_stream(&s, &split_only, 0), "B=4 idle keyed request stays batch w/o slots");

    /* force_batch_path still wins at B=1. */
    s.cfg.max_batch = 1;
    s.cfg.force_batch_path = true;
    CHECK(!req_wants_single_stream(&s, &plain, 0), "force_batch_path overrides B=1 single routing");
    s.cfg.force_batch_path = false;

    /* End to end through admission: at B=1 the batch admitter leaves a plain request queued for the
     * main loop's single-stream branch instead of admitting it into a batch slot. */
    TriPiSchedSubmit sub;
    int32_t ids[24];
    for (int i = 0; i < 24; i++) ids[i] = i + 1;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = ids;
    sub.n_prompt   = 24;
    TriPiSchedReq *r = tripi_scheduler_submit(&s, &sub);
    CHECK(r != NULL, "submit plain");
    pthread_mutex_lock(&s.mu);
    sched_admit_batch_locked(&s);
    bool queued = (s.n_active == 0 && s.wait_head == r);
    TriPiSchedReq *peek = sched_q_peek_winner_locked(&s, NULL);
    bool single = peek == r && req_wants_single_stream(&s, peek, s.n_waiting - 1);
    pthread_mutex_unlock(&s.mu);
    CHECK(queued, "B=1 admission must not put a plain request into a batch slot");
    CHECK(single, "B=1 main loop must pick the single-stream branch for the queued request");
    fake_dequeue(&s, r);
    tripi_sched_req_release(r);
    tripi_sched_req_release(r);

    owner_destroy(&s);
    printf("ok (14) --max-batch 1 routes plain text single-stream, keeps prefix-cache and B>1 routing\n");
}

/* ================================================================= (15) Muse Glimmer MKKV family gates */
static void test_muse_mkkv_family_gates(void) {
    TriPiEngineInfo muse, moe, g4;
    memset(&muse, 0, sizeof(muse));
    memset(&moe, 0, sizeof(moe));
    memset(&g4, 0, sizeof(g4));
    muse.family = TRIPI_FAMILY_MOE;
    snprintf(muse.arch, sizeof(muse.arch), "muse-glimmer");
    muse.tmax = 8192;
    moe.family = TRIPI_FAMILY_MOE;
    snprintf(moe.arch, sizeof(moe.arch), "qwen3moe");
    moe.tmax = 8192;
    g4.family = TRIPI_FAMILY_GEMMA4;
    g4.global_kv_ring = 2112;
    CHECK(tripi_engine_info_is_muse_mkkv(&muse), "muse-glimmer is Muse MKKV");
    CHECK(tripi_engine_info_supports_mkkv(&muse), "Muse Glimmer supports_mkkv");
    CHECK(!tripi_engine_info_supports_mkkv(&moe), "non-Muse MoE does not support MKKV");
    CHECK(tripi_engine_info_supports_mkkv(&g4), "Gemma-4 still supports MKKV");
    CHECK(tripi_engine_info_mkkv_ring(&muse) == 8192, "Muse MKKV ring falls back to tmax");
    CHECK(!tripi_engine_info_is_muse_mkkv(&moe), "qwen3moe is not Muse");
    snprintf(muse.arch, sizeof(muse.arch), "muse_glimmer");
    CHECK(tripi_engine_info_is_muse_mkkv(&muse), "muse_glimmer alias is Muse MKKV");
    CHECK(tripi_engine_info_supports_mkkv(&muse), "muse_glimmer alias supports_mkkv");
    printf("ok (15) Muse Glimmer MKKV family gates: supports_mkkv true only for Muse/Gemma-4\n");
}

typedef struct {
    const char *name;
    void      (*fn)(void);
} TestGroup;

static const TestGroup k_groups[] = {
    { "1a", test_push_drain_zero_alloc },
    { "1b", test_deep_queue_geometric },
    { "1c", test_tiny_ring_differential },
    { "1d", test_hard_water_never_overflows_presized_ring },
    { "2",  test_pop_chunk_copy },
    { "3",  test_pause_resume },
    { "3b", test_producer_blocks_and_resumes },
    { "3c", test_concurrent_consumers },
    { "3d", test_rival_consumer_between_slices },
    { "4",  test_hard_water_cancel },
    { "4b", test_stall_deadline_cancel },
    { "5",  test_adaptive_pick_class },
    { "6",  test_adaptive_cap_and_exploration },
    { "7",  test_submit_lifecycle },
    { "8",  test_capability_caps_and_pixellm_b64 },
    { "9",  test_async_disk_checkpoints_and_prefix_index },
    { "10", test_req_opts_mkkv_and_v2_keys },
    { "11", test_s1_pending_bounds_and_dequeue_expiry },
    { "12", test_lora_scale_batch_isolation_and_sync },
    { "13", test_submit_pending_vs_stop_destroy_and_monotonic },
    { "14", test_max_batch_one_single_stream_routing },
    { "15", test_muse_mkkv_family_gates },
};

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0); /* allocate stdio buffers before any measured window */
    if (argc > 1) g_rng = (uint32_t)strtoul(argv[1], NULL, 0) | 1u; /* optional seed for the differential test */
    const char *only = (argc > 2) ? argv[2] : NULL;                /* optional: run one group by name */
    printf("seed=%u sizeof(SseFrag)=%zu drain scratch=%zu bytes\n", g_rng, sizeof(SseFrag),
           sizeof(SseFrag) * SSE_DRAIN_SLICE_FRAGS + SSE_DRAIN_SLICE_BYTES);
    owner_init(&g_owner);
    pthread_mutex_init(&g_cc_mu, NULL);

    int ran = 0;
    for (size_t i = 0; i < sizeof(k_groups) / sizeof(k_groups[0]); i++) {
        if (only && strcmp(only, k_groups[i].name) != 0) continue;
        ran++;
        k_groups[i].fn();
    }
    if (ran == 0) { /* a group was selected by name but none matched: never report a vacuous pass */
        fprintf(stderr, "FAIL no test group named \"%s\" (groups:", only ? only : "");
        for (size_t i = 0; i < sizeof(k_groups) / sizeof(k_groups[0]); i++) fprintf(stderr, " %s", k_groups[i].name);
        fprintf(stderr, ")\n");
        return 1;
    }

    pthread_mutex_destroy(&g_cc_mu);
    owner_destroy(&g_owner);
    printf("ALL PASS (%d groups)\n", ran);
    return 0;
}
