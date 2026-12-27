// ============================================================================
// TriPi Tiered NVMe Expert & N-Gram Weight Store (csrc/tripi_stream.c)
//
// Features:
//   - Dedicated Cortex-A520 (cpu2..4) io_uring + O_DIRECT async I/O worker
//   - Strictly RAM-budgeted THP (2 MiB MADV_HUGEPAGE) Tier-B expert cache arena
//   - Hybrid LFU+LRU eviction + isolated speculative prefetch quarantine tier
//   - Dedicated prefill bypass staging ring (never evicts decode hot set)
//   - Identical API for io_uring+O_DIRECT, pread+O_DIRECT, buffered, and mmap+madvise
//   - Exact N-gram PLE T=0 async batch fetcher + bounded exact raw-row cache
//   - Fail-closed I/O error handling + optional per-expert CRC32C verification
// ============================================================================
#define _GNU_SOURCE
#include "tripi_stream.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef TRIPI_HAS_LIBURING
#include <liburing.h>
#endif
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

_Static_assert(sizeof(TriPiStreamStats) == 312u, "TriPiStreamStats ABI size must remain 312 bytes");

static inline uint64_t stream_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline size_t align_up(size_t x, size_t a) {
    return (x + a - 1) & ~(a - 1);
}

static inline int align_up_checked(size_t x, size_t a, size_t *out) {
    if (a == 0 || (a & (a - 1u)) != 0 || x > SIZE_MAX - (a - 1u)) return -1;
    *out = (x + (a - 1u)) & ~(a - 1u);
    return 0;
}

static inline uint64_t align_down_u64(uint64_t x, uint64_t a) {
    return x & ~(a - 1);
}

// ----------------------------------------------------------------------------
// CRC32C (Castagnoli) - fast table-driven implementation (portable + aarch64)
// ----------------------------------------------------------------------------
#if !defined(__ARM_FEATURE_CRC32)
static uint32_t g_crc32c_tab[256];
static pthread_once_t g_crc32c_once = PTHREAD_ONCE_INIT;

static void crc32c_init_table_once(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++) {
            c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32c_tab[i] = c;
    }
}

static void crc32c_init_table(void) {
    pthread_once(&g_crc32c_once, crc32c_init_table_once);
}
#endif

uint32_t tripi_crc32c(uint32_t crc, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
#if defined(__ARM_FEATURE_CRC32)
    while (len >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        crc = __crc32cd(crc, v);
        p += 8;
        len -= 8;
    }
    if (len >= 4) {
        uint32_t v;
        memcpy(&v, p, 4);
        crc = __crc32cw(crc, v);
        p += 4;
        len -= 4;
    }
    if (len >= 2) {
        uint16_t v;
        memcpy(&v, p, 2);
        crc = __crc32ch(crc, v);
        p += 2;
        len -= 2;
    }
    if (len >= 1) {
        crc = __crc32cb(crc, *p);
    }
    return ~crc;
#else
    crc32c_init_table();
    for (size_t i = 0; i < len; i++) {
        crc = g_crc32c_tab[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
#endif
}

// ----------------------------------------------------------------------------
// Exact pread helper (retries EINTR & short reads; fails closed on EOF/error)
// ----------------------------------------------------------------------------
static int exact_pread(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO;
        got += (size_t)r;
    }
    return 0;
}

// O_DIRECT-safe read of arbitrary (off, len) into dst using a 4 KiB-aligned bounce buffer.
// Guarantees every O_DIRECT pread uses 4 KiB-aligned pointer, offset, and length even after
// unaligned short reads (returning -EIO on true EOF instead of issuing an unaligned -EINVAL read).
static int exact_pread_aligned(
    int fd, void *dst, size_t len, uint64_t off, int is_direct,
    uint8_t *bounce, size_t bounce_cap
) {
    if (len == 0u) return 0;
    if (!is_direct) {
        return exact_pread(fd, dst, len, off);
    }

    uint8_t *out = (uint8_t *)dst;
    size_t done = 0u;

    /* Zero-copy aligned fast path when (dst, off, len) are all 4 KiB aligned */
    if ((((uintptr_t)out & 4095u) == 0u) && ((off & 4095u) == 0u) && ((len & 4095u) == 0u)) {
        while (done < len) {
            ssize_t r = pread(fd, out + done, len - done, (off_t)(off + (uint64_t)done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return -errno;
            }
            if (r == 0) return -EIO;
            done += (size_t)r;
            if (done < len && (done & 4095u) != 0u) {
                /* Unaligned short read on O_DIRECT fd: fall through to aligned bounce retry */
                break;
            }
        }
        if (done == len) return 0;
    }

    uint8_t *tmp = NULL;
    size_t tmp_cap = 0u;
    int need_free = 0;
    int rc = 0;

    while (done < len) {
        uint64_t cur_off = off + (uint64_t)done;
        size_t rem = len - done;
        uint64_t a_off = align_down_u64(cur_off, 4096u);
        size_t head = (size_t)(cur_off - a_off);
        size_t chunk_rem = rem;
        /* Cap each aligned bounce transfer if caller didn't supply a huge bounce buffer */
        if (bounce && bounce_cap >= 8192u) {
            size_t max_payload = bounce_cap - head;
            max_payload = align_down_u64(max_payload, 4096u);
            if (max_payload == 0u) max_payload = bounce_cap - head;
            if (chunk_rem > max_payload) chunk_rem = max_payload;
        }
        size_t need = 0u, a_len = 0u;
        if (__builtin_add_overflow(head, chunk_rem, &need) ||
            align_up_checked(need, 4096u, &a_len) != 0) {
            rc = -EOVERFLOW;
            break;
        }
        if (bounce && a_len <= bounce_cap) {
            if (need_free) { free(tmp); tmp = NULL; tmp_cap = 0u; need_free = 0; }
            tmp = bounce;
            tmp_cap = bounce_cap;
        } else if (a_len > tmp_cap) {
            uint8_t *nb = NULL;
            if (posix_memalign((void **)&nb, 4096u, a_len) != 0 || !nb) {
                rc = -ENOMEM;
                break;
            }
            if (need_free) free(tmp);
            tmp = nb;
            tmp_cap = a_len;
            need_free = 1;
        }

        ssize_t r = 0;
        do {
            r = pread(fd, tmp, a_len, (off_t)a_off);
        } while (r < 0 && errno == EINTR);
        if (r < 0) {
            rc = -errno;
            break;
        }
        if (r == 0 || (size_t)r <= head) {
            /* No forward progress past cur_off: reached true EOF */
            rc = -EIO;
            break;
        }
        size_t avail = (size_t)r - head;
        size_t take = (avail < chunk_rem) ? avail : chunk_rem;
        memcpy(out + done, tmp + head, take);
        done += take;
    }

    if (need_free) free(tmp);
    return rc;
}

// ----------------------------------------------------------------------------
// Slot & Request Types
// ----------------------------------------------------------------------------
enum {
    SLOT_FREE    = 0,
    SLOT_LOADING = 1,
    SLOT_READY   = 2,
};

typedef struct {
    int32_t  state;
    int32_t  layer;
    int32_t  expert;
    int32_t  pin_count;
    int32_t  is_quarantine;          // 1 if slot lives in speculative quarantine partition
    int32_t  prefetch_unused;        // 1 if loaded by speculative prefetch & not yet demand-hit
    int32_t  prefetch_inflight_hit;  // 1 if demand-hit arrived while speculative prefetch was still LOADING
    int32_t  io_status;              // 0 = OK, <0 = error
    uint32_t freq;            // LFU counter (seeded + live)
    uint64_t last_tick;       // LRU timestamp
    uint64_t req_gen;         // generation tag to guard stale CQE completions
    uint8_t *buf;             // 4 KiB-aligned pointer inside arena or staging ring
} StreamSlot;

typedef struct {
    int32_t  slot_idx;
    int32_t  is_staging;
    int32_t  is_demand;       // 1 = foreground demand / prewarm, 0 = speculative prefetch
    int32_t  layer;
    int32_t  expert;
    uint64_t req_gen;
    uint64_t sort_key;        // LBA sort key (fd<<48 | file_off)
} IoWorkItem;

#define IO_QUEUE_CAP 4096
#define WAKE_CQE_TAG UINT64_MAX

// Exact bounded raw-row hash cache for N-gram PLE
typedef struct {
    uint32_t row_id;   // UINT32_MAX = empty
    uint32_t clock_use;
} PleCacheEntry;

typedef struct {
    int            active;
    int            fd;
    int            use_o_direct;
    uint64_t       file_off;
    uint32_t       row_bytes;
    uint64_t       n_rows;
    // Open-addressed hash cache
    uint32_t       cap_mask;       // power-of-2 - 1 (0 if disabled)
    uint32_t       n_buckets;
    PleCacheEntry *meta;
    uint8_t       *raw_pool;       // [n_buckets * row_bytes]
    // T=0 async prefetch staging
    pthread_mutex_t mu;
    uint32_t      *pf_rows;
    uint8_t       *pf_buf;
    int            pf_count;
    int            pf_cap;
    int            pf_ready;
    int            pf_status;
    // Scratch bounce buffer (4 KiB aligned)
    uint8_t       *bounce;
    size_t         bounce_cap;
    // Persistent io_uring ring for zero-overhead batched PLE reads
    pthread_mutex_t io_mu;
#ifdef TRIPI_HAS_LIBURING
    struct io_uring ring;
    int            ring_ready;
#endif
    // Stats
    _Atomic uint64_t hits;
    _Atomic uint64_t misses;
    _Atomic uint64_t bytes_read;
    _Atomic uint64_t io_ns;
    const uint8_t   *mmap_ptr;
    uint64_t         mmap_bytes;
    int              admit_prewarm;
    uint32_t         prewarm_rows;
    pthread_t        prewarm_thread;
    int              prewarm_started;
    _Atomic int      prewarm_stop;
} PleStore;

struct TriPiStreamStore {
    TriPiStreamConfig cfg;
    int32_t           n_layers;
    int32_t           n_experts;
    size_t            slot_stride; // 4 KiB-aligned size of each expert slot

    TriPiExpertDesc  *descs;       // [n_layers * n_experts]
    uint32_t         *prior_freq;  // [n_layers * n_experts]

    // Direct lookup table: exp_to_slot[layer * NE + expert] -> slot_idx in arena, or -1
    int32_t          *exp_to_slot;

    // Tier B: Expert cache arena (uniform single-pool or dual-size hot + compact/cold pools)
    uint8_t          *arena_mem;
    size_t            arena_bytes;
    StreamSlot       *arena_slots;
    int32_t           n_arena_slots;
    int32_t           n_quarantine_slots;
    int32_t           evict_hand_main;
    int32_t           evict_hand_quar;

    // Dual-size hot/cold pool metadata (dual_active=0 -> hot_slots=n_arena_slots, cold_slots=0)
    int32_t           dual_active;
    int32_t           hot_slots;
    int32_t           cold_slots;
    int32_t           cold_quar_slots;
    size_t            hot_slot_stride;
    size_t            cold_slot_stride;
    size_t            hot_arena_bytes;
    size_t            cold_arena_bytes;
    uint8_t          *cold_arena_mem;
    int32_t           evict_hand_cold_main;
    int32_t           evict_hand_cold_quar;
    uint64_t          hot_hits;
    uint64_t          hot_misses;
    uint64_t          cold_hits;
    uint64_t          cold_misses;
    uint64_t          scan_bypass_ops;

    // Prefill bypass staging ring
    uint8_t          *staging_mem;
    size_t            staging_bytes;
    StreamSlot       *staging_slots;
    int32_t           n_staging_slots;
    int32_t           staging_hand;

    // Optional mmap backing (TRIPI_STREAM_IO_MMAP_MADVISE A/B backend)
    uint8_t          *mmap_base;
    size_t            mmap_size;

    // Synchronization & A520 I/O thread
    pthread_mutex_t   mu;
    pthread_cond_t    cv_work;
    pthread_cond_t    cv_done;
    uint64_t          tick;
    uint64_t          next_gen;

    // Dual-priority ring queues of I/O work items submitted to A520 worker (Phase 6 F18)
    IoWorkItem        demand_q[IO_QUEUE_CAP];
    int               dq_head;
    int               dq_tail;
    int               dq_count;
    IoWorkItem        prefetch_q[IO_QUEUE_CAP];
    int               pq_head;
    int               pq_tail;
    int               pq_count;
    _Atomic int       pq_count_atomic;    // lock-free mirror of pq_count for fast-path expire skip
    int               cap_waiters;        // callers parked on cv_done awaiting arena/queue capacity
    int               wake_efd;           // eventfd for waking single-issuer io_uring on demand arrival
    int               wake_signaled;      // 1 while wake_efd is non-empty (protected by st->mu)
    int               io_uring_inflight;  // 1 while worker is in/entering io_uring_wait_cqe (protected by st->mu)
    int               f18_enabled;        // 1 = demand-first + eventfd wake (TRIPI_STREAM_F18=0 disables)
    int               stop_worker;
    pthread_t         io_thread;
    int               io_thread_started;

    // Telemetry
    uint64_t          cache_hits;
    uint64_t          cache_misses;
    uint64_t          prefetch_issued;
    uint64_t          prefetch_hits;
    uint64_t          prefetch_ready_hits;
    uint64_t          prefetch_inflight_hits;
    uint64_t          prefetch_residual_wait_ns;
    uint64_t          prefetch_wasted;
    uint64_t          prefetch_bytes_wasted;
    uint64_t          prefetch_requested_bytes;
    uint64_t          prefetch_completed_bytes;
    uint64_t          prefetch_useful_bytes;
    uint64_t          prefetch_late_bytes;
    uint64_t          prefetch_evicted_unused_bytes;
    uint64_t          foreground_io_wait_ns;
    uint64_t          wait_cqe_inflight_sum;
    uint64_t          wait_cqe_samples;
    uint64_t          demand_wakeups;
    uint64_t          demand_prioritized;
    uint64_t          prefetch_promoted;
    uint64_t          prefetch_expired;
    uint64_t          win_batch_stall_ns;
    int32_t           uring_active;
    uint64_t          pf_probe_counter;
    uint64_t          quarantine_drops;
    uint64_t          nvme_bytes_read;
    uint64_t          nvme_read_ops;
    uint64_t          io_stall_ns;
    uint64_t          io_submit_ns;
    uint64_t          qd_sum;
    uint64_t          qd_samples;
    uint64_t          checksum_errors;
    uint64_t          io_errors;

    // Recent-window exposed I/O stall tracker (last 64 wait_batch completions)
    uint64_t          win_wall_ns[64];
    uint64_t          win_stall_ns[64];
    uint64_t          win_wall_sum_ns;
    uint64_t          win_stall_sum_ns;
    uint64_t          win_last_wait_ns;
    uint32_t          win_head;
    uint32_t          win_count;

    // Phase 3: Exact N-gram PLE store
    PleStore          ple;
};

// ----------------------------------------------------------------------------
// Helper: populate TriPiExpertView pointers from slot buffer + descriptor
// ----------------------------------------------------------------------------
static inline void fill_view_from_buf(
    TriPiExpertView *v, const TriPiExpertDesc *d, const uint8_t *base,
    int layer, int expert, int slot_id, int is_staging, int was_hit, int status
) {
    v->layer      = layer;
    v->expert     = expert;
    v->slot_id    = slot_id;
    v->is_staging = is_staging;
    v->was_hit    = was_hit;
    v->status     = status;
    if (!base || status != 0) {
        v->gate = v->up = v->down = v->gate_b = v->up_b = v->down_b = NULL;
        return;
    }
    if (d->flags & TRIPI_EXP_FLAG_CONTIGUOUS) {
        v->gate   = base + d->off_gate;
        v->up     = base + d->off_up;
        v->down   = base + d->off_down;
        v->gate_b = (d->gb_bytes > 0) ? (base + d->off_gb) : NULL;
        v->up_b   = (d->ub_bytes > 0) ? (base + d->off_ub) : NULL;
        v->down_b = (d->db_bytes > 0) ? (base + d->off_db) : NULL;
    } else {
        // Raw 3-extent fallback packs [gate | up | down | gb | ub | db] sequentially at 64B align
        size_t o_g  = 0;
        size_t o_u  = align_up(o_g + d->gate_bytes, 64);
        size_t o_d  = align_up(o_u + d->up_bytes, 64);
        size_t o_gb = align_up(o_d + d->down_bytes, 64);
        size_t o_ub = align_up(o_gb + d->gb_bytes, 64);
        size_t o_db = align_up(o_ub + d->ub_bytes, 64);
        v->gate   = base + o_g;
        v->up     = base + o_u;
        v->down   = base + o_d;
        v->gate_b = (d->gb_bytes > 0) ? (base + o_gb) : NULL;
        v->up_b   = (d->ub_bytes > 0) ? (base + o_ub) : NULL;
        v->down_b = (d->db_bytes > 0) ? (base + o_db) : NULL;
    }
}

// ----------------------------------------------------------------------------
// Read one expert via pread (fallback & pread backends)
// ----------------------------------------------------------------------------
static int load_expert_pread(
    const TriPiExpertDesc *d, uint8_t *slot_buf, int is_direct,
    uint8_t *bounce, size_t bounce_cap, uint64_t *bytes_out, uint64_t *ops_out
) {
    if (d->flags & TRIPI_EXP_FLAG_CONTIGUOUS) {
        size_t rlen = is_direct ? d->aligned_bytes : d->total_bytes;
        int rc = exact_pread_aligned(d->fd_gate, slot_buf, rlen, d->off_bundle, is_direct, bounce, bounce_cap);
        if (rc != 0) return rc;
        *bytes_out += rlen;
        *ops_out += 1;
        return 0;
    }
    // 3-extent raw GGUF fallback
    size_t o_g  = 0;
    size_t o_u  = align_up(o_g + d->gate_bytes, 64);
    size_t o_d  = align_up(o_u + d->up_bytes, 64);
    size_t o_gb = align_up(o_d + d->down_bytes, 64);
    size_t o_ub = align_up(o_gb + d->gb_bytes, 64);
    size_t o_db = align_up(o_ub + d->ub_bytes, 64);

    int rc = exact_pread_aligned(d->fd_gate, slot_buf + o_g, d->gate_bytes, d->off_gate, is_direct, bounce, bounce_cap);
    if (rc != 0) return rc;
    rc = exact_pread_aligned(d->fd_up, slot_buf + o_u, d->up_bytes, d->off_up, is_direct, bounce, bounce_cap);
    if (rc != 0) return rc;
    rc = exact_pread_aligned(d->fd_down, slot_buf + o_d, d->down_bytes, d->off_down, is_direct, bounce, bounce_cap);
    if (rc != 0) return rc;
    *bytes_out += (uint64_t)d->gate_bytes + d->up_bytes + d->down_bytes;
    *ops_out += 3;
    if (d->gb_bytes > 0) {
        rc = exact_pread_aligned(d->fd_gate, slot_buf + o_gb, d->gb_bytes, d->off_gb, is_direct, bounce, bounce_cap);
        if (rc != 0) return rc;
        *bytes_out += d->gb_bytes; *ops_out += 1;
    }
    if (d->ub_bytes > 0) {
        rc = exact_pread_aligned(d->fd_up, slot_buf + o_ub, d->ub_bytes, d->off_ub, is_direct, bounce, bounce_cap);
        if (rc != 0) return rc;
        *bytes_out += d->ub_bytes; *ops_out += 1;
    }
    if (d->db_bytes > 0) {
        rc = exact_pread_aligned(d->fd_down, slot_buf + o_db, d->db_bytes, d->off_db, is_direct, bounce, bounce_cap);
        if (rc != 0) return rc;
        *bytes_out += d->db_bytes; *ops_out += 1;
    }
    return 0;
}

static int cmp_work_lba(const void *a, const void *b) {
    const IoWorkItem *wa = (const IoWorkItem *)a;
    const IoWorkItem *wb = (const IoWorkItem *)b;
    if (wa->sort_key < wb->sort_key) return -1;
    if (wa->sort_key > wb->sort_key) return 1;
    return 0;
}

// ----------------------------------------------------------------------------
// Dedicated Cortex-A520 I/O Thread (io_uring + O_DIRECT or pread pool)
// ----------------------------------------------------------------------------
static void pin_thread_cpu_mask(int cpu_mask) {
    if (cpu_mask <= 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c < 32; c++) {
        if ((uint32_t)cpu_mask & (1u << c)) CPU_SET(c, &set);
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// Must be called with st->mu held. Publishes completion and unmaps failed arena slots (fail-closed).
static void complete_slot_locked(TriPiStreamStore *st, const IoWorkItem *wi, int rc) {
    StreamSlot *sl = wi->is_staging
        ? &st->staging_slots[wi->slot_idx]
        : &st->arena_slots[wi->slot_idx];
    if (sl->req_gen != wi->req_gen) return;
    sl->io_status = rc;
    if (rc != 0) {
        if (rc == -EBADMSG) st->checksum_errors++;
        else if (rc != -ECANCELED) st->io_errors++;
        if (!wi->is_staging) {
            size_t key = (size_t)wi->layer * st->n_experts + wi->expert;
            if (st->exp_to_slot[key] == wi->slot_idx) {
                st->exp_to_slot[key] = -1;
            }
            sl->prefetch_unused = 0;
            sl->layer = -1;
            sl->expert = -1;
        }
    } else if (!wi->is_staging && (sl->prefetch_unused || sl->prefetch_inflight_hit)) {
        const TriPiExpertDesc *dc = &st->descs[(size_t)wi->layer * st->n_experts + wi->expert];
        st->prefetch_completed_bytes += dc->aligned_bytes ? dc->aligned_bytes : dc->total_bytes;
    }
    sl->state = SLOT_READY;
}

#ifdef TRIPI_HAS_LIBURING
static int submit_uring_retry(struct io_uring *ring) {
    int rc;
    do {
        rc = io_uring_submit(ring);
    } while (rc == -EINTR || rc == -EAGAIN);
    return rc;
}

static void flush_uring_pending(
    TriPiStreamStore *st,
    struct io_uring *ring,
    IoWorkItem *inflight,
    uint8_t *inflight_used,
    int *in_flight_cnt,
    int *pending_read_ids,
    int *n_pending_reads,
    int *poll_pending,
    int *poll_armed,
    int *poll_supported
) {
    int target = *n_pending_reads + *poll_pending;
    if (target <= 0) return;
    int tot_sub = 0;
    int sub_err = 0;
    while (tot_sub < target) {
        int r = submit_uring_retry(ring);
        if (r > 0) {
            tot_sub += r;
        } else {
            sub_err = (r < 0) ? r : -EIO;
            break;
        }
    }
    if (tot_sub < target) {
        if (*poll_pending) {
            *poll_armed = 0;
            *poll_supported = 0;
        }
        if (tot_sub < *n_pending_reads) {
            pthread_mutex_lock(&st->mu);
            for (int k = tot_sub; k < *n_pending_reads; k++) {
                int idx = pending_read_ids[k];
                complete_slot_locked(st, &inflight[idx], sub_err);
                inflight_used[idx] = 0;
                (*in_flight_cnt)--;
            }
            pthread_cond_broadcast(&st->cv_done);
            pthread_mutex_unlock(&st->mu);
        }
    }
    *n_pending_reads = 0;
    *poll_pending = 0;
}
#endif

static void *stream_io_worker(void *arg) {
    TriPiStreamStore *st = (TriPiStreamStore *)arg;
    pin_thread_cpu_mask(st->cfg.io_cpu_mask ? st->cfg.io_cpu_mask : 0x1C); // cpu2..4 (A520)

    const int use_uring = (st->cfg.io_backend == TRIPI_STREAM_IO_URING_DIRECT);
    const int is_direct = (st->cfg.io_backend == TRIPI_STREAM_IO_URING_DIRECT ||
                           st->cfg.io_backend == TRIPI_STREAM_IO_PREAD_DIRECT);
    const int qd = (st->cfg.io_queue_depth > 0 && st->cfg.io_queue_depth <= 256)
                   ? st->cfg.io_queue_depth : 32;

    uint8_t *bounce = NULL;
    size_t bounce_cap = align_up(st->slot_stride + 8192, 4096);
    if (posix_memalign((void **)&bounce, 4096, bounce_cap) != 0) bounce = NULL;

#ifdef TRIPI_HAS_LIBURING
    struct io_uring ring;
    int ring_ok = 0;
    if (use_uring) {
        unsigned ring_entries = st->f18_enabled ? (unsigned)(qd * 2 + 8) : (unsigned)(qd * 2);
        struct io_uring_params params;
        memset(&params, 0, sizeof(params));
        params.flags = IORING_SETUP_COOP_TASKRUN | IORING_SETUP_SINGLE_ISSUER;
        int rrc = io_uring_queue_init_params(ring_entries, &ring, &params);
        if (rrc != 0) {
            memset(&params, 0, sizeof(params));
            rrc = io_uring_queue_init_params(ring_entries, &ring, &params);
        }
        ring_ok = (rrc == 0);
    }
#else
    int ring_ok = 0;
    (void)use_uring;
#endif
    pthread_mutex_lock(&st->mu);
    st->uring_active = ring_ok;
    pthread_mutex_unlock(&st->mu);

    IoWorkItem batch[256];
#ifdef TRIPI_HAS_LIBURING
    IoWorkItem inflight[256];
    uint8_t    inflight_used[256];
    memset(inflight_used, 0, sizeof(inflight_used));
    int        in_flight_cnt = 0;
    int        poll_armed = 0;
    int        poll_supported = (st->f18_enabled && st->wake_efd >= 0);
#endif

    while (1) {
        int nb = 0;
        int n_dem = 0;
        int n_pf = 0;
        int was_full = 0;
        pthread_mutex_lock(&st->mu);
        if (st->stop_worker && st->pq_count > 0) {
            while (st->pq_count > 0) {
                IoWorkItem wi = st->prefetch_q[st->pq_head];
                st->pq_head = (st->pq_head + 1) % IO_QUEUE_CAP;
                st->pq_count--;
                atomic_store_explicit(&st->pq_count_atomic, st->pq_count, memory_order_release);
                complete_slot_locked(st, &wi, -ECANCELED);
            }
            pthread_cond_broadcast(&st->cv_done);
        }
#ifdef TRIPI_HAS_LIBURING
        if (in_flight_cnt == 0) st->io_uring_inflight = 0;
        while (st->dq_count == 0 && st->pq_count == 0 && in_flight_cnt == 0 && !st->stop_worker) {
            pthread_cond_wait(&st->cv_work, &st->mu);
        }
        if (st->stop_worker && st->dq_count == 0 && st->pq_count == 0 && in_flight_cnt == 0) {
            st->io_uring_inflight = 0;
            pthread_mutex_unlock(&st->mu);
            break;
        }
        int room = qd - in_flight_cnt;
        if (room > 256 - in_flight_cnt) room = 256 - in_flight_cnt;
        if (room < 0) room = 0;
#else
        while (st->dq_count == 0 && st->pq_count == 0 && !st->stop_worker) {
            pthread_cond_wait(&st->cv_work, &st->mu);
        }
        if (st->stop_worker && st->dq_count == 0 && st->pq_count == 0) {
            pthread_mutex_unlock(&st->mu);
            break;
        }
        int room = qd;
        if (room > 256) room = 256;
#endif
        was_full = (st->dq_count >= IO_QUEUE_CAP || st->pq_count >= IO_QUEUE_CAP);
        if (room > 0) {
            if (!st->f18_enabled) {
                int take = st->dq_count < room ? st->dq_count : room;
                for (int i = 0; i < take; i++) {
                    batch[nb++] = st->demand_q[st->dq_head];
                    st->dq_head = (st->dq_head + 1) % IO_QUEUE_CAP;
                    st->dq_count--;
                }
                n_dem = nb;
            } else {
                int take_d = st->dq_count < room ? st->dq_count : room;
                if (take_d > 0 && st->pq_count > 0) {
                    st->demand_prioritized += (uint64_t)take_d;
                }
                for (int i = 0; i < take_d; i++) {
                    batch[nb++] = st->demand_q[st->dq_head];
                    st->dq_head = (st->dq_head + 1) % IO_QUEUE_CAP;
                    st->dq_count--;
                }
                n_dem = take_d;

                if (st->pq_count > 0 && !st->stop_worker) {
                    const IoWorkItem *pf_head = &st->prefetch_q[st->pq_head];
                    const TriPiExpertDesc *pf_desc =
                        &st->descs[(size_t)pf_head->layer * st->n_experts + pf_head->expert];
                    int pf_contig = (ring_ok && (pf_desc->flags & TRIPI_EXP_FLAG_CONTIGUOUS));
                    int take_p = 0;
                    if (pf_contig) {
                        /* Reserve demand headroom so speculative prefetches leave QD slots for foreground misses */
                        int dem_reserve = (qd >= 8) ? 4 : (qd >= 4 ? 1 : 0);
                        int pf_cap = qd - dem_reserve;
#ifdef TRIPI_HAS_LIBURING
                        int pf_room = pf_cap - (in_flight_cnt + n_dem);
#else
                        int pf_room = pf_cap - n_dem;
#endif
                        if (pf_room > room - n_dem) pf_room = room - n_dem;
                        if (pf_room > 0) {
                            take_p = st->pq_count < pf_room ? st->pq_count : pf_room;
                        }
                    } else if (n_dem == 0) {
                        /* Serial pread fallback: execute at most 1 prefetch before re-checking demand_q */
                        take_p = 1;
                    }
                    for (int i = 0; i < take_p; i++) {
                        batch[nb++] = st->prefetch_q[st->pq_head];
                        st->pq_head = (st->pq_head + 1) % IO_QUEUE_CAP;
                        st->pq_count--;
                    }
                    if (take_p > 0) {
                        atomic_store_explicit(&st->pq_count_atomic, st->pq_count, memory_order_release);
                    }
                    n_pf = take_p;
                }
            }
        }
        if (nb > 0) {
#ifdef TRIPI_HAS_LIBURING
            st->qd_sum += (uint64_t)(in_flight_cnt + nb);
#else
            st->qd_sum += (uint64_t)nb;
#endif
            st->qd_samples += 1;
            if (was_full) pthread_cond_broadcast(&st->cv_done);
        }
        pthread_mutex_unlock(&st->mu);

        if (n_dem > 1) qsort(batch, (size_t)n_dem, sizeof(IoWorkItem), cmp_work_lba);
        if (n_pf > 1)  qsort(batch + n_dem, (size_t)n_pf, sizeof(IoWorkItem), cmp_work_lba);

#ifdef TRIPI_HAS_LIBURING
        // Fast pipelined path: contiguous .tstream bundles on io_uring + O_DIRECT!
        // Submits newly arrived work while prior CQEs are still in flight, wakes immediately on
        // demand arrival via eventfd POLL_ADD (single-issuer preserved), and publishes each CQE immediately.
        int all_contig = ring_ok;
        for (int i = 0; i < nb && all_contig; i++) {
            const TriPiExpertDesc *d = &st->descs[(size_t)batch[i].layer * st->n_experts + batch[i].expert];
            if (!(d->flags & TRIPI_EXP_FLAG_CONTIGUOUS)) all_contig = 0;
        }

        if (all_contig && (in_flight_cnt > 0 || nb > 0)) {
            int pending_read_ids[256];
            int n_pending_reads = 0;
            int poll_pending = 0;

            if (nb > 0) {
                int scan = 0;
                for (int i = 0; i < nb; i++) {
                    while (scan < 256 && inflight_used[scan]) scan++;
                    if (scan >= 256) {
                        pthread_mutex_lock(&st->mu);
                        complete_slot_locked(st, &batch[i], -EBUSY);
                        pthread_cond_broadcast(&st->cv_done);
                        pthread_mutex_unlock(&st->mu);
                        continue;
                    }
                    struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
                    if (!sqe) {
                        flush_uring_pending(st, &ring, inflight, inflight_used, &in_flight_cnt,
                                            pending_read_ids, &n_pending_reads, &poll_pending,
                                            &poll_armed, &poll_supported);
                        sqe = io_uring_get_sqe(&ring);
                    }
                    if (!sqe) {
                        pthread_mutex_lock(&st->mu);
                        complete_slot_locked(st, &batch[i], -EAGAIN);
                        pthread_cond_broadcast(&st->cv_done);
                        pthread_mutex_unlock(&st->mu);
                        continue;
                    }
                    inflight[scan] = batch[i];
                    inflight_used[scan] = 1;
                    StreamSlot *sl = batch[i].is_staging
                        ? &st->staging_slots[batch[i].slot_idx]
                        : &st->arena_slots[batch[i].slot_idx];
                    const TriPiExpertDesc *d = &st->descs[(size_t)batch[i].layer * st->n_experts + batch[i].expert];
                    size_t rlen = is_direct ? d->aligned_bytes : d->total_bytes;
                    io_uring_prep_read(sqe, d->fd_gate, sl->buf, (unsigned)rlen, d->off_bundle);
                    io_uring_sqe_set_data64(sqe, (uint64_t)scan);
                    in_flight_cnt++;
                    pending_read_ids[n_pending_reads++] = scan;
                    scan++;
                }
            }

            if (in_flight_cnt > 0) {
                int skip_blocking_wait = 0;
                if (poll_supported) {
                    int room_now = qd - in_flight_cnt;
                    if (room_now > 256 - in_flight_cnt) room_now = 256 - in_flight_cnt;
                    int need_arm_poll = 0;
                    pthread_mutex_lock(&st->mu);
                    if (room_now > 0 && st->dq_count > 0) {
                        skip_blocking_wait = 1;
                    } else {
                        st->io_uring_inflight = 1;
                        if (room_now > 0 && !poll_armed && !st->stop_worker) {
                            uint64_t ev = 0;
                            for (;;) {
                                ssize_t rr = read(st->wake_efd, &ev, sizeof(ev));
                                if (rr == (ssize_t)sizeof(ev)) continue;
                                if (rr < 0 && errno == EINTR) continue;
                                break;
                            }
                            st->wake_signaled = 0;
                            need_arm_poll = 1;
                        }
                    }
                    pthread_mutex_unlock(&st->mu);
                    if (need_arm_poll) {
                        struct io_uring_sqe *psqe = io_uring_get_sqe(&ring);
                        if (!psqe) {
                            flush_uring_pending(st, &ring, inflight, inflight_used, &in_flight_cnt,
                                                pending_read_ids, &n_pending_reads, &poll_pending,
                                                &poll_armed, &poll_supported);
                            psqe = io_uring_get_sqe(&ring);
                        }
                        if (psqe) {
                            io_uring_prep_poll_add(psqe, st->wake_efd, POLLIN);
                            io_uring_sqe_set_data64(psqe, WAKE_CQE_TAG);
                            poll_armed = 1;
                            poll_pending = 1;
                        }
                    }
                }
                flush_uring_pending(st, &ring, inflight, inflight_used, &in_flight_cnt,
                                    pending_read_ids, &n_pending_reads, &poll_pending,
                                    &poll_armed, &poll_supported);

                if (in_flight_cnt <= 0) continue;

                int done_ids[256];
                int done_st[256];
                int n_done = 0;
                uint64_t bytes_done = 0;
                uint64_t wait_depth = 0;
                int got_wakeup = 0;

                struct io_uring_cqe *cqe = NULL;
                int wrc = 0;
                if (skip_blocking_wait) {
                    wrc = io_uring_peek_cqe(&ring, &cqe);
                } else {
                    wait_depth = (uint64_t)in_flight_cnt;
                    do {
                        wrc = io_uring_wait_cqe(&ring, &cqe);
                    } while (wrc == -EINTR);
                }
                if ((!skip_blocking_wait && wrc < 0) ||
                    (skip_blocking_wait && wrc < 0 && wrc != -EAGAIN)) {
                    /* Terminal io_uring wait/peek failure: tear down the ring outside st->mu
                     * FIRST so the kernel cancels and drains any in-flight SQEs before slots
                     * become reusable or unmapped, then fail all in-flight SLOT_LOADING slots
                     * so waiters fall back cleanly to pread without hanging. */
                    io_uring_queue_exit(&ring);
                    ring_ok = 0;
                    poll_armed = 0;
                    poll_supported = 0;
                    pthread_mutex_lock(&st->mu);
                    for (int idx = 0; idx < 256; idx++) {
                        if (inflight_used[idx]) {
                            complete_slot_locked(st, &inflight[idx], wrc);
                            inflight_used[idx] = 0;
                        }
                    }
                    in_flight_cnt = 0;
                    st->io_uring_inflight = 0;
                    st->uring_active = 0;
                    pthread_cond_broadcast(&st->cv_done);
                    pthread_mutex_unlock(&st->mu);
                    continue;
                }
                while (wrc == 0 && cqe) {
                    uint64_t udata = io_uring_cqe_get_data64(cqe);
                    int res = cqe->res;
                    io_uring_cqe_seen(&ring, cqe);
                    if (udata == WAKE_CQE_TAG) {
                        poll_armed = 0;
                        if (res >= 0 && (res & POLLIN)) {
                            got_wakeup = 1;
                        } else {
                            /* Unsupported or errored poll CQE: disable eventfd polling cleanly */
                            poll_supported = 0;
                        }
                        if (in_flight_cnt == 0 || n_done >= 256) break;
                        cqe = NULL;
                        wrc = io_uring_peek_cqe(&ring, &cqe);
                        continue;
                    }
                    int idx = (int)udata;
                    const IoWorkItem *wi = &inflight[idx];
                    const TriPiExpertDesc *d = &st->descs[(size_t)wi->layer * st->n_experts + wi->expert];
                    size_t expected = is_direct ? d->aligned_bytes : d->total_bytes;
                    StreamSlot *sl = wi->is_staging
                        ? &st->staging_slots[wi->slot_idx]
                        : &st->arena_slots[wi->slot_idx];
                    int st_rc;
                    if (res == (int)expected) {
                        st_rc = 0;
                        bytes_done += expected;
                    } else if (res > 0 && (size_t)res < expected) {
                        int rrc = exact_pread_aligned(
                            d->fd_gate,
                            sl->buf + (size_t)res,
                            expected - (size_t)res,
                            d->off_bundle + (uint64_t)res,
                            is_direct,
                            bounce,
                            bounce_cap
                        );
                        st_rc = rrc;
                        if (rrc == 0) bytes_done += expected;
                    } else {
                        st_rc = (res < 0) ? res : -EIO;
                    }
                    if (st_rc == 0 && st->cfg.verify_crc32c && d->crc32c != 0) {
                        uint32_t got = tripi_crc32c(0, sl->buf, d->total_bytes);
                        if (got != d->crc32c) st_rc = -EBADMSG;
                    }
                    done_ids[n_done] = idx;
                    done_st[n_done]  = st_rc;
                    n_done++;
                    in_flight_cnt--;

                    // Drain any other already-completed CQEs non-blockingly before publishing!
                    if (in_flight_cnt == 0 || n_done >= 256) break;
                    cqe = NULL;
                    wrc = io_uring_peek_cqe(&ring, &cqe);
                }

                if (n_done > 0 || !skip_blocking_wait || got_wakeup) {
                    pthread_mutex_lock(&st->mu);
                    if (!skip_blocking_wait) {
                        st->wait_cqe_inflight_sum += wait_depth;
                        st->wait_cqe_samples += 1;
                    }
                    if (got_wakeup) {
                        st->demand_wakeups += 1;
                    }
                    if (n_done > 0) {
                        st->nvme_bytes_read += bytes_done;
                        st->nvme_read_ops += (uint64_t)n_done;
                        for (int k = 0; k < n_done; k++) {
                            int idx = done_ids[k];
                            complete_slot_locked(st, &inflight[idx], done_st[k]);
                            inflight_used[idx] = 0;
                        }
                        pthread_cond_broadcast(&st->cv_done);
                    }
                    pthread_mutex_unlock(&st->mu);
                }
            }
            continue;
        }
#endif

        // Portable / raw 3-extent GGUF path
        for (int i = 0; i < nb; i++) {
            StreamSlot *sl = batch[i].is_staging
                ? &st->staging_slots[batch[i].slot_idx]
                : &st->arena_slots[batch[i].slot_idx];
            const TriPiExpertDesc *d = &st->descs[(size_t)batch[i].layer * st->n_experts + batch[i].expert];
            uint64_t b_read = 0, ops = 0;
            int rc = load_expert_pread(d, sl->buf, is_direct, bounce, bounce_cap, &b_read, &ops);
            if (rc == 0 && st->cfg.verify_crc32c && (d->flags & TRIPI_EXP_FLAG_CONTIGUOUS) && d->crc32c != 0) {
                uint32_t got = tripi_crc32c(0, sl->buf, d->total_bytes);
                if (got != d->crc32c) rc = -EBADMSG;
            }
            pthread_mutex_lock(&st->mu);
            st->nvme_bytes_read += b_read;
            st->nvme_read_ops += ops;
            complete_slot_locked(st, &batch[i], rc);
            pthread_cond_broadcast(&st->cv_done);
            pthread_mutex_unlock(&st->mu);
        }
    }

#ifdef TRIPI_HAS_LIBURING
    if (ring_ok) io_uring_queue_exit(&ring);
#endif
    if (bounce) free(bounce);
    return NULL;
}

// ----------------------------------------------------------------------------
// Arena Allocation & Eviction (Hybrid LFU + LRU with Quarantine Partition)
// ----------------------------------------------------------------------------
static uint8_t *alloc_huge_arena(size_t bytes, int use_hugepages) {
    size_t sz = 0;
    if (bytes == 0 || align_up_checked(bytes, 2u * 1024u * 1024u, &sz) != 0) return NULL;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
#ifdef MADV_HUGEPAGE
    if (use_hugepages) (void)madvise(p, sz, MADV_HUGEPAGE);
#endif
    return (uint8_t *)p;
}

// Compute exact maximum buffer bytes required by a descriptor (checks aligned_bytes, total_bytes,
// and every individual tensor extent within a contiguous bundle with overflow protection).
static inline size_t desc_extent_end(uint64_t off, uint32_t len) {
    if (len == 0) return 0;
    if (off > (uint64_t)SIZE_MAX - (uint64_t)len) return SIZE_MAX;
    return (size_t)(off + (uint64_t)len);
}

static inline size_t desc_required_bytes(const TriPiExpertDesc *d) {
    if (!d) return 0;
    if (d->flags & TRIPI_EXP_FLAG_CONTIGUOUS) {
        size_t need = (size_t)d->aligned_bytes;
        if ((size_t)d->total_bytes > need) need = (size_t)d->total_bytes;
        size_t ends[6] = {
            desc_extent_end(d->off_gate, d->gate_bytes),
            desc_extent_end(d->off_up,   d->up_bytes),
            desc_extent_end(d->off_down, d->down_bytes),
            desc_extent_end(d->off_gb,   d->gb_bytes),
            desc_extent_end(d->off_ub,   d->ub_bytes),
            desc_extent_end(d->off_db,   d->db_bytes),
        };
        for (int i = 0; i < 6; i++) {
            if (ends[i] > need) need = ends[i];
        }
        return need;
    }
    size_t o_g  = 0;
    size_t o_u  = align_up(o_g + d->gate_bytes, 64);
    size_t o_d  = align_up(o_u + d->up_bytes, 64);
    size_t o_gb = align_up(o_d + d->down_bytes, 64);
    size_t o_ub = align_up(o_gb + d->gb_bytes, 64);
    size_t o_db = align_up(o_ub + d->ub_bytes, 64);
    return o_db + d->db_bytes;
}

// Determine whether a descriptor routes to the compact/cold pool (1) or hot/large pool (0).
static inline int desc_uses_cold_pool(const TriPiStreamStore *st, const TriPiExpertDesc *d) {
    if (!st->dual_active || st->cold_slots <= 0 || !d) return 0;
    size_t need = desc_required_bytes(d);
    return (need > 0 && need <= st->cold_slot_stride) ? 1 : 0;
}

// Return 1 iff at least one unpinned SLOT_LOADING slot exists in eligible pools or staging
// (only unpinned loading slots can become evictable victims without the caller unpinning).
static int has_unpinned_loading_locked(const TriPiStreamStore *st, int pool) {
    if (st->dual_active && st->cold_slots > 0) {
        int lo = (pool == 1) ? 0 : 0;
        int hi = (pool == 1) ? (st->hot_slots + st->cold_slots) : st->hot_slots;
        for (int idx = lo; idx < hi; idx++) {
            const StreamSlot *sl = &st->arena_slots[idx];
            if (sl->state == SLOT_LOADING && sl->pin_count == 0) return 1;
        }
    } else {
        for (int idx = 0; idx < st->n_arena_slots; idx++) {
            const StreamSlot *sl = &st->arena_slots[idx];
            if (sl->state == SLOT_LOADING && sl->pin_count == 0) return 1;
        }
    }
    for (int idx = 0; idx < st->n_staging_slots; idx++) {
        const StreamSlot *sl = &st->staging_slots[idx];
        if (sl->state == SLOT_LOADING && sl->pin_count == 0) return 1;
    }
    return 0;
}

// Must be called with st->mu held.
// Picks a free or lowest-(LFU+LRU) unpinned READY slot within `pool` (0=hot/uniform, 1=compact/cold)
// in either main or quarantine partition. Never crosses pool boundaries so large experts never
// land in smaller compact slots and compact traffic never evicts hot-pool experts.
static int pick_victim_slot_pool_locked(TriPiStreamStore *st, int pool, int want_quarantine) {
    int use_cold = (st->dual_active && pool == 1 && st->cold_slots > 0);
    int pool_lo = use_cold ? st->hot_slots : 0;
    int pool_hi = use_cold ? (st->hot_slots + st->cold_slots) : (st->dual_active ? st->hot_slots : st->n_arena_slots);
    int pool_quar = use_cold ? st->cold_quar_slots : st->n_quarantine_slots;
    if (pool_lo >= pool_hi) return -1;

    int lo = want_quarantine ? (pool_hi - pool_quar) : pool_lo;
    int hi = want_quarantine ? pool_hi : (pool_hi - pool_quar);
    if (lo >= hi) { lo = pool_lo; hi = pool_hi; }

    int span = hi - lo;
    int *hand = use_cold
        ? (want_quarantine ? &st->evict_hand_cold_quar : &st->evict_hand_cold_main)
        : (want_quarantine ? &st->evict_hand_quar : &st->evict_hand_main);

    // Sample up to 64 candidates (Clock-LFU+LRU: O(1) eviction even for 20,000+ slots!)
    int sample_n = (span < 64) ? span : 64;
    int best_idx = -1;
    uint64_t best_score = UINT64_MAX;
    for (int s = 0; s < sample_n; s++) {
        int idx = lo + ((*hand + s) % span);
        StreamSlot *sl = &st->arena_slots[idx];
        if (sl->state == SLOT_FREE) {
            *hand = (idx - lo + 1) % span;
            return idx;
        }
        if (sl->state != SLOT_READY || sl->pin_count > 0) continue;
        // Hybrid LFU+LRU score: frequency dominates, recency breaks ties smoothly
        uint64_t age = (st->tick >= sl->last_tick) ? (st->tick - sl->last_tick) : 0;
        uint64_t eff_freq = sl->freq;
        // Age down stale experts that haven't been touched in >4096 accesses
        if (age > 4096) eff_freq >>= 1;
        if (age > 16384) eff_freq >>= 1;
        uint64_t score = (eff_freq << 32) | (sl->last_tick & 0xFFFFFFFFULL);
        if (score < best_score) {
            best_score = score;
            best_idx = idx;
        }
    }
    if (best_idx >= 0) {
        *hand = (best_idx - lo + 1) % span;
        return best_idx;
    }
    // Full scan fallback if sampled candidates were all pinned/loading
    for (int idx = lo; idx < hi; idx++) {
        StreamSlot *sl = &st->arena_slots[idx];
        if (sl->state == SLOT_FREE) return idx;
        if (sl->state == SLOT_READY && sl->pin_count == 0) return idx;
    }
    // Strict quarantine isolation: NEVER let speculative prefetch evict hot main-partition experts!
    if (want_quarantine && pool_quar > 0) {
        return -1;
    }
    // Cross-partition fallback ONLY for demand misses within the SAME pool when main is 100% pinned
    for (int idx = pool_lo; idx < pool_hi; idx++) {
        StreamSlot *sl = &st->arena_slots[idx];
        if (sl->state == SLOT_FREE) return idx;
        if (sl->state == SLOT_READY && sl->pin_count == 0) return idx;
    }
    return -1;
}

static int pick_staging_slot_locked(TriPiStreamStore *st) {
    if (st->n_staging_slots <= 0) return -1;
    for (int i = 0; i < st->n_staging_slots; i++) {
        int idx = (st->staging_hand + i) % st->n_staging_slots;
        StreamSlot *sl = &st->staging_slots[idx];
        if (sl->state != SLOT_LOADING && sl->pin_count == 0) {
            st->staging_hand = (idx + 1) % st->n_staging_slots;
            return idx;
        }
    }
    return -1;
}

static void wake_io_worker_locked(TriPiStreamStore *st, int is_demand, int broadcast) {
    if (broadcast) pthread_cond_broadcast(&st->cv_work);
    else           pthread_cond_signal(&st->cv_work);
    if (st->f18_enabled && is_demand && st->io_uring_inflight && st->wake_efd >= 0 && !st->wake_signaled) {
        uint64_t one = 1;
        ssize_t wr;
        do {
            wr = write(st->wake_efd, &one, sizeof(one));
        } while (wr < 0 && errno == EINTR);
        if (wr == (ssize_t)sizeof(one) || (wr < 0 && errno == EAGAIN)) {
            st->wake_signaled = 1;
        }
    }
}

static void enqueue_work_locked(TriPiStreamStore *st, IoWorkItem item) {
    if (item.is_demand || !st->f18_enabled) {
        while (st->dq_count >= IO_QUEUE_CAP) {
            wake_io_worker_locked(st, 1, 0);
            st->cap_waiters++;
            pthread_cond_wait(&st->cv_done, &st->mu);
            st->cap_waiters--;
        }
        st->demand_q[st->dq_tail] = item;
        st->dq_tail = (st->dq_tail + 1) % IO_QUEUE_CAP;
        st->dq_count++;
    } else {
        while (st->pq_count >= IO_QUEUE_CAP) {
            wake_io_worker_locked(st, 0, 0);
            st->cap_waiters++;
            pthread_cond_wait(&st->cv_done, &st->mu);
            st->cap_waiters--;
        }
        st->prefetch_q[st->pq_tail] = item;
        st->pq_tail = (st->pq_tail + 1) % IO_QUEUE_CAP;
        st->pq_count++;
        atomic_store_explicit(&st->pq_count_atomic, st->pq_count, memory_order_release);
    }
}

static int promote_prefetch_to_demand_locked(TriPiStreamStore *st, int slot_idx, uint64_t req_gen) {
    if (!st->f18_enabled || st->pq_count <= 0) return 0;
    for (int i = 0; i < st->pq_count; i++) {
        int pos = (st->pq_head + i) % IO_QUEUE_CAP;
        IoWorkItem wi = st->prefetch_q[pos];
        if (!wi.is_staging && wi.slot_idx == slot_idx && wi.req_gen == req_gen) {
            for (int j = i; j + 1 < st->pq_count; j++) {
                int cur = (st->pq_head + j) % IO_QUEUE_CAP;
                int nxt = (st->pq_head + j + 1) % IO_QUEUE_CAP;
                st->prefetch_q[cur] = st->prefetch_q[nxt];
            }
            st->pq_count--;
            atomic_store_explicit(&st->pq_count_atomic, st->pq_count, memory_order_release);
            st->pq_tail = (st->pq_head + st->pq_count) % IO_QUEUE_CAP;
            wi.is_demand = 1;
            enqueue_work_locked(st, wi);
            st->prefetch_promoted++;
            return 1;
        }
    }
    return 0;
}

// ----------------------------------------------------------------------------
// Public Lifecycle
// ----------------------------------------------------------------------------
static TriPiStreamStore *tripi_stream_create_internal(
    const TriPiStreamConfig *cfg,
    uint32_t hot_expert_bytes,
    uint32_t cold_expert_bytes,
    float hot_budget_frac
) {
    if (!cfg) return NULL;
    const int ple_only = (cfg->n_layers == 0 && cfg->n_experts == 0);
    uint32_t eff_hot_bytes = hot_expert_bytes > cfg->max_expert_bytes
        ? hot_expert_bytes : cfg->max_expert_bytes;
    if (!ple_only && (cfg->n_layers <= 0 || cfg->n_experts <= 0 || eff_hot_bytes == 0)) return NULL;
#if !defined(__ARM_FEATURE_CRC32)
    crc32c_init_table();
#endif

    TriPiStreamStore *st = (TriPiStreamStore *)calloc(1, sizeof(TriPiStreamStore));
    if (!st) return NULL;
    st->cfg = *cfg;
    st->n_layers = cfg->n_layers;
    st->n_experts = cfg->n_experts;
    st->wake_efd = -1;
    st->f18_enabled = 1;
    {
        const char *env_f18 = getenv("TRIPI_STREAM_F18");
        if (env_f18 && env_f18[0] == '0' && env_f18[1] == '\0') {
            st->f18_enabled = 0;
        }
    }

    pthread_mutex_init(&st->mu, NULL);
    pthread_cond_init(&st->cv_work, NULL);
    pthread_cond_init(&st->cv_done, NULL);
    pthread_mutex_init(&st->ple.mu, NULL);
    pthread_mutex_init(&st->ple.io_mu, NULL);

    if (ple_only) {
        return st;
    }

    size_t hot_stride = 0, cold_stride = 0;
    if (align_up_checked((size_t)eff_hot_bytes, 4096u, &hot_stride) != 0 || hot_stride == 0) {
        tripi_stream_destroy(st);
        return NULL;
    }
    if (cold_expert_bytes > 0 && align_up_checked((size_t)cold_expert_bytes, 4096u, &cold_stride) != 0) {
        tripi_stream_destroy(st);
        return NULL;
    }
    st->slot_stride = hot_stride;
    st->hot_slot_stride = hot_stride;

    if ((size_t)st->n_layers > SIZE_MAX / (size_t)st->n_experts) {
        tripi_stream_destroy(st);
        return NULL;
    }
    size_t total_exp = (size_t)st->n_layers * (size_t)st->n_experts;
    st->descs = (TriPiExpertDesc *)calloc(total_exp, sizeof(TriPiExpertDesc));
    st->prior_freq = (uint32_t *)calloc(total_exp, sizeof(uint32_t));
    st->exp_to_slot = (int32_t *)malloc(total_exp * sizeof(int32_t));
    if (!st->descs || !st->prior_freq || !st->exp_to_slot) {
        tripi_stream_destroy(st);
        return NULL;
    }
    for (size_t i = 0; i < total_exp; i++) st->exp_to_slot[i] = -1;

    if (cfg->io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && cfg->mmap_fd >= 0 && cfg->mmap_file_size > 0) {
        void *mp = mmap(NULL, (size_t)cfg->mmap_file_size, PROT_READ, MAP_PRIVATE, cfg->mmap_fd, 0);
        if (mp != MAP_FAILED) {
            st->mmap_base = (uint8_t *)mp;
            st->mmap_size = (size_t)cfg->mmap_file_size;
            (void)madvise(st->mmap_base, st->mmap_size, MADV_RANDOM);
        }
    }

    const int use_mmap = (cfg->io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base != NULL);
    const int want_dual = (!use_mmap && cold_stride > 0 && cold_stride < hot_stride);
    const int qpct = (cfg->quarantine_pct >= 0 && cfg->quarantine_pct <= 40) ? cfg->quarantine_pct : 10;

    if (want_dual) {
        float hfrac = (hot_budget_frac > 0.0f && hot_budget_frac < 1.0f) ? hot_budget_frac : 0.5f;
        uint64_t total_budget = cfg->cache_budget_bytes;
        uint64_t hot_budget = (uint64_t)((double)total_budget * (double)hfrac);
        uint64_t cold_budget = (total_budget > hot_budget) ? (total_budget - hot_budget) : 0;

        uint64_t hot_slots_u64 = hot_budget / (uint64_t)hot_stride;
        uint64_t cold_slots_u64 = cold_budget / (uint64_t)cold_stride;
        if (hot_slots_u64 > (uint64_t)INT32_MAX || cold_slots_u64 > (uint64_t)INT32_MAX) {
            tripi_stream_destroy(st);
            return NULL;
        }
        int32_t hot_slots = (int32_t)hot_slots_u64;
        int32_t cold_slots = (int32_t)cold_slots_u64;
        if (hot_slots < 8) hot_slots = 8;
        if (cold_slots < 8) cold_slots = 8;
        if (hot_slots > INT32_MAX - cold_slots) {
            tripi_stream_destroy(st);
            return NULL;
        }

        if ((size_t)hot_slots > SIZE_MAX / hot_stride ||
            (size_t)cold_slots > SIZE_MAX / cold_stride) {
            tripi_stream_destroy(st);
            return NULL;
        }
        size_t hot_aligned = 0, cold_aligned = 0;
        if (align_up_checked((size_t)hot_slots * hot_stride, 2u * 1024u * 1024u, &hot_aligned) != 0 ||
            align_up_checked((size_t)cold_slots * cold_stride, 2u * 1024u * 1024u, &cold_aligned) != 0 ||
            hot_aligned > SIZE_MAX - cold_aligned) {
            tripi_stream_destroy(st);
            return NULL;
        }

        st->dual_active = 1;
        st->hot_slots = hot_slots;
        st->cold_slots = cold_slots;
        st->cold_slot_stride = cold_stride;
        st->n_arena_slots = hot_slots + cold_slots;
        st->n_quarantine_slots = (hot_slots >= 32) ? (int32_t)(((int64_t)hot_slots * qpct) / 100) : 0;
        st->cold_quar_slots = (cold_slots >= 32) ? (int32_t)(((int64_t)cold_slots * qpct) / 100) : 0;

        st->hot_arena_bytes = hot_aligned;
        st->cold_arena_bytes = cold_aligned;
        st->arena_bytes = hot_aligned + cold_aligned;
        st->arena_mem = alloc_huge_arena(st->hot_arena_bytes, cfg->use_hugepages);
        st->cold_arena_mem = alloc_huge_arena(st->cold_arena_bytes, cfg->use_hugepages);
        st->arena_slots = (StreamSlot *)calloc((size_t)st->n_arena_slots, sizeof(StreamSlot));
        if (!st->arena_mem || !st->cold_arena_mem || !st->arena_slots) {
            tripi_stream_destroy(st);
            return NULL;
        }
        for (int32_t i = 0; i < hot_slots; i++) {
            st->arena_slots[i].state = SLOT_FREE;
            st->arena_slots[i].layer = -1;
            st->arena_slots[i].expert = -1;
            st->arena_slots[i].is_quarantine = (i >= hot_slots - st->n_quarantine_slots) ? 1 : 0;
            st->arena_slots[i].buf = st->arena_mem + (size_t)i * hot_stride;
        }
        for (int32_t j = 0; j < cold_slots; j++) {
            int32_t idx = hot_slots + j;
            st->arena_slots[idx].state = SLOT_FREE;
            st->arena_slots[idx].layer = -1;
            st->arena_slots[idx].expert = -1;
            st->arena_slots[idx].is_quarantine = (j >= cold_slots - st->cold_quar_slots) ? 1 : 0;
            st->arena_slots[idx].buf = st->cold_arena_mem + (size_t)j * cold_stride;
        }
    } else if (!use_mmap) {
        // Uniform single-pool Tier-B expert cache arena (guarantee >= 16 slots so no step deadlocks)
        uint64_t n_slots_u64 = cfg->cache_budget_bytes / (uint64_t)st->slot_stride;
        if (n_slots_u64 > (uint64_t)INT32_MAX) {
            tripi_stream_destroy(st);
            return NULL;
        }
        int32_t n_slots = (int32_t)n_slots_u64;
        if (n_slots < 16) n_slots = 16;
        if ((size_t)n_slots > SIZE_MAX / st->slot_stride) {
            tripi_stream_destroy(st);
            return NULL;
        }
        size_t arena_aligned = 0;
        if (align_up_checked((size_t)n_slots * st->slot_stride, 2u * 1024u * 1024u, &arena_aligned) != 0) {
            tripi_stream_destroy(st);
            return NULL;
        }
        st->n_arena_slots = n_slots;
        st->hot_slots = n_slots;
        st->n_quarantine_slots = (n_slots >= 32) ? (int32_t)(((int64_t)n_slots * qpct) / 100) : 0;
        st->arena_bytes = arena_aligned;
        st->hot_arena_bytes = arena_aligned;
        st->arena_mem = alloc_huge_arena(st->arena_bytes, cfg->use_hugepages);
        st->arena_slots = (StreamSlot *)calloc((size_t)n_slots, sizeof(StreamSlot));
        if (!st->arena_mem || !st->arena_slots) {
            tripi_stream_destroy(st);
            return NULL;
        }
        for (int32_t i = 0; i < n_slots; i++) {
            st->arena_slots[i].state = SLOT_FREE;
            st->arena_slots[i].layer = -1;
            st->arena_slots[i].expert = -1;
            st->arena_slots[i].is_quarantine = (i >= n_slots - st->n_quarantine_slots) ? 1 : 0;
            st->arena_slots[i].buf = st->arena_mem + (size_t)i * st->slot_stride;
        }
    }

    // Allocate bounded prefill bypass staging ring
    int32_t n_stg = 16;
    if (!use_mmap && cfg->staging_bytes > 0) {
        uint64_t n_stg_u64 = cfg->staging_bytes / (uint64_t)st->slot_stride;
        if (n_stg_u64 > (uint64_t)INT32_MAX) {
            tripi_stream_destroy(st);
            return NULL;
        }
        n_stg = (int32_t)n_stg_u64;
        if (n_stg < 16) n_stg = 16;
    }
    if (use_mmap) n_stg = 0;
    if (n_stg > 0) {
        if ((size_t)n_stg > SIZE_MAX / st->slot_stride) {
            tripi_stream_destroy(st);
            return NULL;
        }
        size_t stg_aligned = 0;
        if (align_up_checked((size_t)n_stg * st->slot_stride, 2u * 1024u * 1024u, &stg_aligned) != 0) {
            tripi_stream_destroy(st);
            return NULL;
        }
        st->n_staging_slots = n_stg;
        st->staging_bytes = stg_aligned;
        st->staging_mem = alloc_huge_arena(st->staging_bytes, cfg->use_hugepages);
        st->staging_slots = (StreamSlot *)calloc((size_t)n_stg, sizeof(StreamSlot));
        if (!st->staging_mem || !st->staging_slots) {
            tripi_stream_destroy(st);
            return NULL;
        }
        for (int32_t i = 0; i < n_stg; i++) {
            st->staging_slots[i].state = SLOT_FREE;
            st->staging_slots[i].layer = -1;
            st->staging_slots[i].expert = -1;
            st->staging_slots[i].buf = st->staging_mem + (size_t)i * st->slot_stride;
        }
    }

    // Start dedicated A520 I/O thread for non-mmap backends
    if (!use_mmap) {
        if (st->f18_enabled && cfg->io_backend == TRIPI_STREAM_IO_URING_DIRECT) {
            st->wake_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        }
        if (pthread_create(&st->io_thread, NULL, stream_io_worker, st) == 0) {
            st->io_thread_started = 1;
        } else {
            tripi_stream_destroy(st);
            return NULL;
        }
    }
    return st;
}

TriPiStreamStore *tripi_stream_create(const TriPiStreamConfig *cfg) {
    return tripi_stream_create_internal(cfg, 0, 0, 0.0f);
}

TriPiStreamStore *tripi_stream_create_dual(const TriPiStreamDualArenaConfig *cfg) {
    if (!cfg) return NULL;
    return tripi_stream_create_internal(
        &cfg->base,
        cfg->hot_expert_bytes,
        cfg->cold_expert_bytes,
        cfg->hot_budget_frac
    );
}

void tripi_stream_destroy(TriPiStreamStore *st) {
    if (!st) return;
    if (st->ple.prewarm_started) {
        atomic_store_explicit(&st->ple.prewarm_stop, 1, memory_order_relaxed);
        pthread_join(st->ple.prewarm_thread, NULL);
        st->ple.prewarm_started = 0;
    }
    if (st->io_thread_started) {
        pthread_mutex_lock(&st->mu);
        st->stop_worker = 1;
        wake_io_worker_locked(st, 1, 1);
        pthread_mutex_unlock(&st->mu);
        pthread_join(st->io_thread, NULL);
    }
    if (st->wake_efd >= 0) {
        close(st->wake_efd);
        st->wake_efd = -1;
    }
    if (st->arena_mem) munmap(st->arena_mem, st->hot_arena_bytes ? st->hot_arena_bytes : st->arena_bytes);
    if (st->cold_arena_mem) munmap(st->cold_arena_mem, st->cold_arena_bytes);
    if (st->staging_mem) munmap(st->staging_mem, st->staging_bytes);
    if (st->mmap_base) munmap(st->mmap_base, st->mmap_size);
    free(st->arena_slots);
    free(st->staging_slots);
    free(st->descs);
    free(st->prior_freq);
    free(st->exp_to_slot);
    free(st->ple.meta);
    free(st->ple.raw_pool);
    free(st->ple.pf_rows);
    free(st->ple.pf_buf);
    free(st->ple.bounce);
#ifdef TRIPI_HAS_LIBURING
    if (st->ple.ring_ready) {
        io_uring_queue_exit(&st->ple.ring);
        st->ple.ring_ready = 0;
    }
#endif
    pthread_mutex_destroy(&st->ple.io_mu);
    pthread_mutex_destroy(&st->ple.mu);
    pthread_cond_destroy(&st->cv_work);
    pthread_cond_destroy(&st->cv_done);
    pthread_mutex_destroy(&st->mu);
    free(st);
}

int tripi_stream_set_descs(TriPiStreamStore *st, const TriPiExpertDesc *descs, int count) {
    if (!st || !descs || count != st->n_layers * st->n_experts) return -1;
    for (int i = 0; i < count; i++) {
        size_t need = desc_required_bytes(&descs[i]);
        if (st->slot_stride > 0 && need > st->slot_stride) return -1;
    }
    memcpy(st->descs, descs, (size_t)count * sizeof(TriPiExpertDesc));
    return 0;
}

int tripi_stream_seed_freq(TriPiStreamStore *st, const uint32_t *freq, int count) {
    if (!st || !freq || count != st->n_layers * st->n_experts) return -1;
    memcpy(st->prior_freq, freq, (size_t)count * sizeof(uint32_t));
    return 0;
}

static inline int stream_mmap_desc_valid(const TriPiStreamStore *st, const TriPiExpertDesc *d,
                                         size_t *out_adv_off, size_t *out_adv_len) {
    if (!st || !st->mmap_base || !d || !(d->flags & TRIPI_EXP_FLAG_CONTIGUOUS)) return 0;
    size_t span = desc_required_bytes(d);
    if (span == 0u) return 0;
    uint64_t end_off = 0u;
    if (__builtin_add_overflow(d->off_bundle, (uint64_t)span, &end_off) ||
        end_off > (uint64_t)st->mmap_size) {
        return 0;
    }
    if (out_adv_off && out_adv_len) {
        uint64_t a_off = align_down_u64(d->off_bundle, 4096u);
        *out_adv_off = (size_t)a_off;
        *out_adv_len = (size_t)(end_off - a_off);
    }
    return 1;
}

// ----------------------------------------------------------------------------
// Pre-warm hottest experts sequentially at startup
// ----------------------------------------------------------------------------
int tripi_stream_prewarm(TriPiStreamStore *st, const int32_t *layers, const int32_t *experts, int count) {
    if (!st || !layers || !experts || count <= 0) return 0;
    if (st->cfg.io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base) {
        int lim = count;
        for (int i = 0; i < lim; i++) {
            int l = layers[i], e = experts[i];
            if (l < 0 || l >= st->n_layers || e < 0 || e >= st->n_experts) continue;
            const TriPiExpertDesc *d = &st->descs[(size_t)l * st->n_experts + e];
            size_t adv_off = 0, adv_len = 0;
            if (stream_mmap_desc_valid(st, d, &adv_off, &adv_len)) {
                (void)madvise(st->mmap_base + adv_off, adv_len, MADV_WILLNEED);
            }
        }
        return 0;
    }
    // Cap prewarm to main partition capacity (leave quarantine free)
    int max_warm = st->n_arena_slots - st->n_quarantine_slots - st->cold_quar_slots;
    if (count > max_warm) count = max_warm;
    int chunk = 32;
    for (int off = 0; off < count; off += chunk) {
        int n = (count - off < chunk) ? (count - off) : chunk;
        int slots[32];
        int n_sub = 0;
        pthread_mutex_lock(&st->mu);
        for (int i = 0; i < n; i++) {
            int l = layers[off + i], e = experts[off + i];
            if (l < 0 || l >= st->n_layers || e < 0 || e >= st->n_experts) continue;
            size_t key = (size_t)l * st->n_experts + e;
            if (st->exp_to_slot[key] >= 0) continue;
            const TriPiExpertDesc *d = &st->descs[key];
            int pool = desc_uses_cold_pool(st, d);
            int sidx = pick_victim_slot_pool_locked(st, pool, 0);
            if (sidx < 0) continue;
            StreamSlot *sl = &st->arena_slots[sidx];
            if (sl->state == SLOT_READY && sl->layer >= 0) {
                st->exp_to_slot[(size_t)sl->layer * st->n_experts + sl->expert] = -1;
            }
            sl->state = SLOT_LOADING;
            sl->layer = l;
            sl->expert = e;
            sl->pin_count = 1;
            sl->prefetch_unused = 0;
            sl->io_status = 0;
            sl->freq = st->prior_freq[key] > 0 ? st->prior_freq[key] : 4;
            sl->last_tick = ++st->tick;
            sl->req_gen = ++st->next_gen;
            st->exp_to_slot[key] = sidx;
            IoWorkItem wi = { sidx, 0, 1, l, e, sl->req_gen,
                              ((uint64_t)(uint32_t)d->fd_gate << 48) | (d->flags & TRIPI_EXP_FLAG_CONTIGUOUS ? d->off_bundle : d->off_gate) };
            enqueue_work_locked(st, wi);
            slots[n_sub++] = sidx;
        }
        if (n_sub > 0) wake_io_worker_locked(st, 1, 0);
        for (int i = 0; i < n_sub; i++) {
            StreamSlot *sl = &st->arena_slots[slots[i]];
            while (sl->state == SLOT_LOADING) pthread_cond_wait(&st->cv_done, &st->mu);
            sl->pin_count--;
        }
        pthread_mutex_unlock(&st->mu);
    }
    return 0;
}

// ----------------------------------------------------------------------------
// Non-blocking Prefetch (with Quarantine Isolation for Speculative Hints)
// ----------------------------------------------------------------------------
int tripi_stream_prefetch(TriPiStreamStore *st, int layer, const int32_t *experts, int n_exp, int is_speculative) {
    if (!st || !experts || n_exp <= 0 || layer < 0 || layer >= st->n_layers) return 0;

    if (st->cfg.io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base) {
        for (int i = 0; i < n_exp; i++) {
            int e = experts[i];
            if (e < 0 || e >= st->n_experts) continue;
            const TriPiExpertDesc *d = &st->descs[(size_t)layer * st->n_experts + e];
            size_t adv_off = 0, adv_len = 0;
            if (stream_mmap_desc_valid(st, d, &adv_off, &adv_len)) {
                (void)madvise(st->mmap_base + adv_off, adv_len, MADV_WILLNEED);
            }
        }
        return 0;
    }

    int submitted = 0;
    pthread_mutex_lock(&st->mu);
    /* Suppress speculative prefetch during sustained low-hit phases (periodic re-probe every 64 calls) */
    if (is_speculative && st->prefetch_issued >= 64 && st->prefetch_hits * 10 < st->prefetch_issued) {
        st->pf_probe_counter++;
        if ((st->pf_probe_counter & 63ULL) != 0) {
            pthread_mutex_unlock(&st->mu);
            return 0;
        }
    }
    for (int i = 0; i < n_exp; i++) {
        if (is_speculative && st->f18_enabled && st->pq_count >= IO_QUEUE_CAP - 1) break;
        int e = experts[i];
        if (e < 0 || e >= st->n_experts) continue;
        size_t key = (size_t)layer * st->n_experts + e;
        if (st->exp_to_slot[key] >= 0) continue; // already READY or LOADING
        const TriPiExpertDesc *d = &st->descs[key];
        int pool = desc_uses_cold_pool(st, d);
        int pool_quar = (pool == 1) ? st->cold_quar_slots : st->n_quarantine_slots;
        int want_q = (is_speculative && pool_quar > 0) ? 1 : 0;
        int sidx = pick_victim_slot_pool_locked(st, pool, want_q);
        if (sidx < 0) {
            if (want_q) st->quarantine_drops++;
            continue;
        }
        StreamSlot *sl = &st->arena_slots[sidx];
        if (sl->state == SLOT_READY && sl->layer >= 0) {
            size_t old_key = (size_t)sl->layer * st->n_experts + sl->expert;
            if (sl->prefetch_unused) {
                st->prefetch_wasted++;
                uint64_t wb = st->descs[old_key].aligned_bytes ? st->descs[old_key].aligned_bytes : st->descs[old_key].total_bytes;
                st->prefetch_bytes_wasted += wb;
                st->prefetch_evicted_unused_bytes += wb;
            }
            st->exp_to_slot[old_key] = -1;
        }
        sl->state = SLOT_LOADING;
        sl->layer = layer;
        sl->expert = e;
        sl->pin_count = 0;
        sl->prefetch_unused = is_speculative ? 1 : 0;
        sl->prefetch_inflight_hit = 0;
        sl->io_status = 0;
        sl->freq = st->prior_freq[key] > 0 ? st->prior_freq[key] : 1;
        sl->last_tick = ++st->tick;
        sl->req_gen = ++st->next_gen;
        st->exp_to_slot[key] = sidx;
        IoWorkItem wi = { sidx, 0, is_speculative ? 0 : 1, layer, e, sl->req_gen,
                          ((uint64_t)(uint32_t)d->fd_gate << 48) | (d->flags & TRIPI_EXP_FLAG_CONTIGUOUS ? d->off_bundle : d->off_gate) };
        enqueue_work_locked(st, wi);
        if (is_speculative) {
            st->prefetch_issued++;
            st->prefetch_requested_bytes += d->aligned_bytes ? d->aligned_bytes : d->total_bytes;
        }
        submitted++;
    }
    if (submitted > 0) wake_io_worker_locked(st, is_speculative ? 0 : 1, 0);
    pthread_mutex_unlock(&st->mu);
    return submitted;
}

int tripi_stream_expire_prefetch(
    TriPiStreamStore *st,
    int layer,
    const int32_t *keep_experts,
    int n_keep
) {
    if (!st || layer < 0 || layer >= st->n_layers) return 0;
    if (st->cfg.io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base) return 0;
    /* R4 fast path: skip mutex acquisition completely when no speculative reads are queued */
    if (atomic_load_explicit(&st->pq_count_atomic, memory_order_acquire) == 0) return 0;

    int expired = 0;
    pthread_mutex_lock(&st->mu);
    if (st->pq_count > 0) {
        int orig_n = st->pq_count;
        int orig_head = st->pq_head;
        int new_count = 0;
        for (int idx = 0; idx < orig_n; idx++) {
            IoWorkItem wi = st->prefetch_q[(orig_head + idx) % IO_QUEUE_CAP];
            int drop = 0;
            if (wi.layer == layer && !wi.is_demand && !wi.is_staging) {
                int keep = 0;
                if (keep_experts && n_keep > 0) {
                    for (int k = 0; k < n_keep; k++) {
                        if (keep_experts[k] == wi.expert) { keep = 1; break; }
                    }
                }
                if (!keep) drop = 1;
            }
            if (drop) {
                if (wi.slot_idx >= 0 && wi.slot_idx < st->n_arena_slots) {
                    StreamSlot *sl = &st->arena_slots[wi.slot_idx];
                    if (sl->state == SLOT_LOADING && sl->req_gen == wi.req_gen && sl->pin_count == 0) {
                        if (sl->layer >= 0 && sl->layer < st->n_layers &&
                            sl->expert >= 0 && sl->expert < st->n_experts) {
                            size_t key = (size_t)sl->layer * st->n_experts + sl->expert;
                            if (st->exp_to_slot[key] == wi.slot_idx) {
                                st->exp_to_slot[key] = -1;
                            }
                        }
                        sl->state = SLOT_FREE;
                        sl->layer = -1;
                        sl->expert = -1;
                        sl->prefetch_unused = 0;
                        sl->prefetch_inflight_hit = 0;
                        sl->io_status = 0;
                        sl->freq = 0;
                        sl->last_tick = 0;
                    }
                }
                /* R3: Cancelled before NVMe submission -> roll back issued/requested counters so
                 * never-read items neither trip low-hit suppression nor inflate read-amp budget. */
                if (st->prefetch_issued > 0) st->prefetch_issued--;
                if (wi.layer >= 0 && wi.layer < st->n_layers &&
                    wi.expert >= 0 && wi.expert < st->n_experts && st->descs) {
                    const TriPiExpertDesc *d = &st->descs[(size_t)wi.layer * st->n_experts + wi.expert];
                    uint64_t wb = d->aligned_bytes ? d->aligned_bytes : d->total_bytes;
                    if (st->prefetch_requested_bytes >= wb) st->prefetch_requested_bytes -= wb;
                    else st->prefetch_requested_bytes = 0;
                }
                st->prefetch_expired++;
                expired++;
            } else {
                st->prefetch_q[(orig_head + new_count) % IO_QUEUE_CAP] = wi;
                new_count++;
            }
        }
        st->pq_count = new_count;
        atomic_store_explicit(&st->pq_count_atomic, new_count, memory_order_release);
        st->pq_tail = (orig_head + new_count) % IO_QUEUE_CAP;
        if (expired > 0 && st->cap_waiters > 0) {
            pthread_cond_broadcast(&st->cv_done);
        }
    }
    pthread_mutex_unlock(&st->mu);
    return expired;
}

// ----------------------------------------------------------------------------
// Split Async Demand Acquire: begin_batch() -> compute hits -> wait_batch()
// ----------------------------------------------------------------------------
int tripi_stream_begin_batch(
    TriPiStreamStore *st,
    int layer,
    const int32_t *experts,
    int n_exp,
    int bypass_cache,
    TriPiExpertView *views_out,
    int *n_hits_out
) {
    if (!st || !experts || !views_out || n_exp <= 0 || layer < 0 || layer >= st->n_layers) return -1;
    /* Validate all expert IDs upfront before mmap indexing, pinning, or mutating cache state */
    for (int i = 0; i < n_exp; i++) {
        if (experts[i] < 0 || experts[i] >= st->n_experts) return -EINVAL;
    }

    uint64_t t0 = stream_now_ns();
    int hits = 0;

    // mmap + madvise A/B backend
    if (st->cfg.io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base) {
        for (int i = 0; i < n_exp; i++) {
            int e = experts[i];
            const TriPiExpertDesc *d = &st->descs[(size_t)layer * st->n_experts + e];
            size_t adv_off = 0, adv_len = 0;
            if (stream_mmap_desc_valid(st, d, &adv_off, &adv_len)) {
                (void)madvise(st->mmap_base + adv_off, adv_len, MADV_WILLNEED);
                fill_view_from_buf(&views_out[i], d, st->mmap_base + (size_t)d->off_bundle, layer, e, -1, 0, 1, 0);
            } else {
                // Separate mmap views only supported for in-bounds contiguous .tstream in mmap mode
                fill_view_from_buf(&views_out[i], d, NULL, layer, e, -1, 0, 0, -EINVAL);
                return -EINVAL;
            }
            hits++;
        }
        if (n_hits_out) *n_hits_out = hits;
        return 0;
    }

    int submitted = 0;
    int promoted = 0;
    pthread_mutex_lock(&st->mu);
    if (!bypass_cache) st->win_batch_stall_ns = 0;
    for (int i = 0; i < n_exp; i++) {
        int e = experts[i];
        size_t key = (size_t)layer * st->n_experts + e;
        const TriPiExpertDesc *d = &st->descs[key];

        // Deduplicate against earlier entries in this same batch
        int dup_of = -1;
        for (int j = 0; j < i; j++) {
            if (experts[j] == e) { dup_of = j; break; }
        }
        if (dup_of >= 0) {
            views_out[i] = views_out[dup_of];
            StreamSlot *sl = views_out[i].is_staging
                ? &st->staging_slots[views_out[i].slot_id]
                : &st->arena_slots[views_out[i].slot_id];
            sl->pin_count++;
            if (views_out[i].was_hit) hits++;
            continue;
        }

        int sidx = st->exp_to_slot[key];
        if (sidx >= 0) {
            StreamSlot *sl = &st->arena_slots[sidx];
            sl->pin_count++;
            // Scan-resistant LFU: during wide prefill (bypass_cache == 1), do NOT advance tick
            // or inflate LFU frequency so hot decode experts stay pinned across long prefills.
            if (!bypass_cache) {
                sl->last_tick = ++st->tick;
                if (sl->freq < 1000000u) sl->freq++;
            } else {
                st->scan_bypass_ops++;
            }
            int is_ready_ok = (sl->state == SLOT_READY && sl->io_status == 0);
            if (is_ready_ok) {
                if (sl->prefetch_unused) {
                    sl->prefetch_unused = 0;
                    st->prefetch_ready_hits++;
                    st->prefetch_hits++;
                    st->prefetch_useful_bytes += d->aligned_bytes ? d->aligned_bytes : d->total_bytes;
                }
                st->cache_hits++;
                if (st->dual_active && sidx >= st->hot_slots) st->cold_hits++;
                else st->hot_hits++;
                hits++;
                fill_view_from_buf(&views_out[i], d, sl->buf, layer, e, sidx, 0, 1, 0);
            } else if (sl->state == SLOT_READY) {
                /* Fail-closed guard: never expose a failed slot as a valid cache hit */
                fill_view_from_buf(&views_out[i], d, NULL, layer, e, sidx, 0, 0, sl->io_status);
            } else {
                // Already LOADING from prefetch (or concurrent demand): do NOT inflate cache_hits!
                if (sl->prefetch_unused) {
                    sl->prefetch_unused = 0;
                    sl->prefetch_inflight_hit = 1;
                    st->prefetch_inflight_hits++;
                    st->prefetch_hits++;
                    uint64_t pb = d->aligned_bytes ? d->aligned_bytes : d->total_bytes;
                    st->prefetch_useful_bytes += pb;
                    st->prefetch_late_bytes   += pb;
                }
                if (promote_prefetch_to_demand_locked(st, sidx, sl->req_gen)) {
                    promoted++;
                }
                fill_view_from_buf(&views_out[i], d, sl->buf, layer, e, sidx, 0, 0, 0);
            }
            continue;
        }

        // Cache MISS
        st->cache_misses++;
        if (bypass_cache && st->n_staging_slots > 0) {
            st->scan_bypass_ops++;
            int stg = pick_staging_slot_locked(st);
            while (stg < 0) {
                int has_unpinned_stg = 0;
                for (int idx = 0; idx < st->n_staging_slots; idx++) {
                    if (st->staging_slots[idx].state == SLOT_LOADING && st->staging_slots[idx].pin_count == 0) {
                        has_unpinned_stg = 1;
                        break;
                    }
                }
                if (!has_unpinned_stg) {
                    if (submitted > 0 || promoted > 0) wake_io_worker_locked(st, 1, 0);
                    pthread_mutex_unlock(&st->mu);
                    if (i > 0) {
                        (void)tripi_stream_wait_batch(st, views_out, i);
                        tripi_stream_release_batch(st, views_out, i);
                    }
                    return -1;
                }
                if (submitted > 0 || promoted > 0) wake_io_worker_locked(st, 1, 0);
                st->cap_waiters++;
                pthread_cond_wait(&st->cv_done, &st->mu);
                st->cap_waiters--;
                stg = pick_staging_slot_locked(st);
            }
            StreamSlot *sl = &st->staging_slots[stg];
            sl->state = SLOT_LOADING;
            sl->layer = layer;
            sl->expert = e;
            sl->pin_count = 1;
            sl->io_status = 0;
            sl->req_gen = ++st->next_gen;
            IoWorkItem wi = { stg, 1, 1, layer, e, sl->req_gen,
                              ((uint64_t)(uint32_t)d->fd_gate << 48) | (d->flags & TRIPI_EXP_FLAG_CONTIGUOUS ? d->off_bundle : d->off_gate) };
            enqueue_work_locked(st, wi);
            submitted++;
            fill_view_from_buf(&views_out[i], d, sl->buf, layer, e, stg, 1, 0, 0);
        } else {
            int pool = desc_uses_cold_pool(st, d);
            if (pool == 1) st->cold_misses++;
            else st->hot_misses++;
            int vidx = pick_victim_slot_pool_locked(st, pool, 0);
            int spill_stg = -1;
            while (vidx < 0 && spill_stg < 0) {
                /* Compact experts safely fit in hot slots (hot_slot_stride >= cold_slot_stride). */
                if (pool == 1 && st->dual_active) {
                    vidx = pick_victim_slot_pool_locked(st, 0, 0);
                    if (vidx >= 0) break;
                }
                /* Spill excess concurrent batch misses into staging ring to avoid self-deadlock
                 * when a single batch pins all slots of a small dual-arena pool. */
                if (st->n_staging_slots > 0) {
                    spill_stg = pick_staging_slot_locked(st);
                    if (spill_stg >= 0) break;
                }
                /* Only unpinned loading slots can become evictable without this batch unpinning. */
                if (!has_unpinned_loading_locked(st, pool)) {
                    if (submitted > 0 || promoted > 0) wake_io_worker_locked(st, 1, 0);
                    pthread_mutex_unlock(&st->mu);
                    if (i > 0) {
                        (void)tripi_stream_wait_batch(st, views_out, i);
                        tripi_stream_release_batch(st, views_out, i);
                    }
                    return -1;
                }
                if (submitted > 0 || promoted > 0) wake_io_worker_locked(st, 1, 0);
                st->cap_waiters++;
                pthread_cond_wait(&st->cv_done, &st->mu);
                st->cap_waiters--;
                vidx = pick_victim_slot_pool_locked(st, pool, 0);
            }
            if (spill_stg >= 0) {
                StreamSlot *sl = &st->staging_slots[spill_stg];
                sl->state = SLOT_LOADING;
                sl->layer = layer;
                sl->expert = e;
                sl->pin_count = 1;
                sl->io_status = 0;
                sl->req_gen = ++st->next_gen;
                IoWorkItem wi = { spill_stg, 1, 1, layer, e, sl->req_gen,
                                  ((uint64_t)(uint32_t)d->fd_gate << 48) | (d->flags & TRIPI_EXP_FLAG_CONTIGUOUS ? d->off_bundle : d->off_gate) };
                enqueue_work_locked(st, wi);
                submitted++;
                fill_view_from_buf(&views_out[i], d, sl->buf, layer, e, spill_stg, 1, 0, 0);
                continue;
            }
            StreamSlot *sl = &st->arena_slots[vidx];
            if (sl->state == SLOT_READY && sl->layer >= 0) {
                size_t old_key = (size_t)sl->layer * st->n_experts + sl->expert;
                if (sl->prefetch_unused) {
                    st->prefetch_wasted++;
                    uint64_t wb = st->descs[old_key].aligned_bytes ? st->descs[old_key].aligned_bytes : st->descs[old_key].total_bytes;
                    st->prefetch_bytes_wasted += wb;
                    st->prefetch_evicted_unused_bytes += wb;
                }
                st->exp_to_slot[old_key] = -1;
            }
            sl->state = SLOT_LOADING;
            sl->layer = layer;
            sl->expert = e;
            sl->pin_count = 1;
            sl->prefetch_unused = 0;
            sl->prefetch_inflight_hit = 0;
            sl->io_status = 0;
            if (bypass_cache) {
                // Bounded scan-admission guard when staging is disabled: do NOT inflate LFU or tick
                sl->freq = 0;
                sl->last_tick = 0;
                st->scan_bypass_ops++;
            } else {
                sl->freq = st->prior_freq[key] > 0 ? (st->prior_freq[key] + 1) : 2;
                sl->last_tick = ++st->tick;
            }
            sl->req_gen = ++st->next_gen;
            st->exp_to_slot[key] = vidx;
            IoWorkItem wi = { vidx, 0, 1, layer, e, sl->req_gen,
                              ((uint64_t)(uint32_t)d->fd_gate << 48) | (d->flags & TRIPI_EXP_FLAG_CONTIGUOUS ? d->off_bundle : d->off_gate) };
            enqueue_work_locked(st, wi);
            submitted++;
            fill_view_from_buf(&views_out[i], d, sl->buf, layer, e, vidx, 0, 0, 0);
        }
    }
    if (submitted > 0 || promoted > 0) wake_io_worker_locked(st, 1, 0);
    st->io_submit_ns += (stream_now_ns() - t0);
    pthread_mutex_unlock(&st->mu);
    if (n_hits_out) *n_hits_out = hits;
    return 0;
}

int tripi_stream_wait_batch(TriPiStreamStore *st, TriPiExpertView *views, int n_exp) {
    if (!st || !views || n_exp <= 0) return 0;
    if (st->cfg.io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base) return 0;

    uint64_t t0 = stream_now_ns();
    int any_wait = 0;
    int err = 0;
    pthread_mutex_lock(&st->mu);
    for (int i = 0; i < n_exp; i++) {
        if (views[i].slot_id < 0) continue;
        StreamSlot *sl = views[i].is_staging
            ? &st->staging_slots[views[i].slot_id]
            : &st->arena_slots[views[i].slot_id];
        if (sl->state == SLOT_LOADING) {
            uint64_t tw0 = stream_now_ns();
            int was_pf = (!views[i].is_staging && sl->prefetch_inflight_hit);
            while (sl->state == SLOT_LOADING) {
                any_wait = 1;
                pthread_cond_wait(&st->cv_done, &st->mu);
            }
            uint64_t tw_dt = stream_now_ns() - tw0;
            st->foreground_io_wait_ns += tw_dt;
            if (was_pf) {
                st->prefetch_residual_wait_ns += tw_dt;
            }
        }
        if (!views[i].is_staging && sl->prefetch_inflight_hit) {
            sl->prefetch_inflight_hit = 0;
        }
        if (sl->io_status != 0) {
            views[i].status = sl->io_status;
            err = sl->io_status;
        }
    }
    uint64_t t_end = stream_now_ns();
    uint64_t stall_dt = any_wait ? (t_end - t0) : 0;
    if (any_wait) st->io_stall_ns += stall_dt;
    {
        /* Update 64-sample recent-window exposed I/O stall fraction */
        uint64_t wall_dt = (st->win_last_wait_ns > 0 && t_end > st->win_last_wait_ns)
            ? (t_end - st->win_last_wait_ns)
            : (t_end - t0);
        if (wall_dt > 500000000ULL) wall_dt = (t_end - t0); /* ignore >500ms inter-request idle gap */
        if (wall_dt < stall_dt) wall_dt = stall_dt;
        if (wall_dt == 0) wall_dt = 1;
        uint32_t slot = st->win_head & 63u;
        if (st->win_count == 64u) {
            st->win_wall_sum_ns  -= st->win_wall_ns[slot];
            st->win_stall_sum_ns -= st->win_stall_ns[slot];
        } else {
            st->win_count++;
        }
        st->win_wall_ns[slot]  = wall_dt;
        st->win_stall_ns[slot] = stall_dt;
        st->win_wall_sum_ns   += wall_dt;
        st->win_stall_sum_ns  += stall_dt;
        st->win_head           = (st->win_head + 1u) & 63u;
        st->win_last_wait_ns   = t_end;
    }
    pthread_mutex_unlock(&st->mu);
    return err;
}

int tripi_stream_wait_next(
    TriPiStreamStore *st,
    TriPiExpertView *views,
    const uint8_t *consumed,
    int n_exp,
    int *out_idx
) {
    if (out_idx) *out_idx = -1;
    if (!st || !views || n_exp <= 0) return 1;
    if (st->cfg.io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base) {
        for (int i = 0; i < n_exp; i++) {
            if (consumed && consumed[i]) continue;
            if (out_idx) *out_idx = i;
            return 0;
        }
        return 1;
    }

    uint64_t t0 = stream_now_ns();
    int any_wait = 0;
    pthread_mutex_lock(&st->mu);
    for (;;) {
        int remaining = 0;
        int ready_idx = -1;
        for (int i = 0; i < n_exp; i++) {
            if (consumed && consumed[i]) continue;
            remaining++;
            if (ready_idx < 0) {
                if (views[i].slot_id < 0) {
                    ready_idx = i;
                } else {
                    StreamSlot *sl = views[i].is_staging
                        ? &st->staging_slots[views[i].slot_id]
                        : &st->arena_slots[views[i].slot_id];
                    if (sl->state != SLOT_LOADING) {
                        ready_idx = i;
                    }
                }
            }
        }
        if (remaining == 0) {
            pthread_mutex_unlock(&st->mu);
            return 1;
        }
        if (ready_idx >= 0) {
            int err = 0;
            uint64_t t_end = stream_now_ns();
            uint64_t stall_dt = any_wait ? (t_end - t0) : 0;
            if (views[ready_idx].slot_id >= 0) {
                StreamSlot *sl = views[ready_idx].is_staging
                    ? &st->staging_slots[views[ready_idx].slot_id]
                    : &st->arena_slots[views[ready_idx].slot_id];
                if (any_wait) {
                    st->foreground_io_wait_ns += stall_dt;
                    st->io_stall_ns += stall_dt;
                    st->win_batch_stall_ns += stall_dt;
                    if (!views[ready_idx].is_staging && sl->prefetch_inflight_hit) {
                        st->prefetch_residual_wait_ns += stall_dt;
                    }
                }
                if (!views[ready_idx].is_staging && sl->prefetch_inflight_hit) {
                    sl->prefetch_inflight_hit = 0;
                }
                if (sl->io_status != 0) {
                    views[ready_idx].status = sl->io_status;
                    err = sl->io_status;
                }
            }
            /* Commit one 64-sample exposed-stall window entry when the final unconsumed slot completes. */
            if (remaining == 1) {
                uint64_t b_stall = st->win_batch_stall_ns;
                st->win_batch_stall_ns = 0;
                uint64_t wall_dt = (st->win_last_wait_ns > 0 && t_end > st->win_last_wait_ns)
                    ? (t_end - st->win_last_wait_ns)
                    : b_stall;
                if (wall_dt > 2000000000ULL) wall_dt = b_stall;
                if (wall_dt < b_stall) wall_dt = b_stall;
                if (wall_dt == 0) wall_dt = 1;
                uint32_t wslot = st->win_head & 63u;
                if (st->win_count == 64u) {
                    st->win_wall_sum_ns  -= st->win_wall_ns[wslot];
                    st->win_stall_sum_ns -= st->win_stall_ns[wslot];
                } else {
                    st->win_count++;
                }
                st->win_wall_ns[wslot]  = wall_dt;
                st->win_stall_ns[wslot] = b_stall;
                st->win_wall_sum_ns    += wall_dt;
                st->win_stall_sum_ns   += b_stall;
                st->win_head            = (st->win_head + 1u) & 63u;
                st->win_last_wait_ns    = t_end;
            }
            pthread_mutex_unlock(&st->mu);
            if (out_idx) *out_idx = ready_idx;
            return err;
        }
        any_wait = 1;
        pthread_cond_wait(&st->cv_done, &st->mu);
    }
}

int tripi_stream_wait_ready(
    TriPiStreamStore *st,
    TriPiExpertView *views,
    const uint8_t *consumed,
    int n_exp,
    uint8_t *ready_mask,
    int *out_n_ready
) {
    if (out_n_ready) *out_n_ready = 0;
    if (ready_mask && n_exp > 0) memset(ready_mask, 0, (size_t)n_exp);
    if (!st || !views || !ready_mask || n_exp <= 0) return 1;
    if (st->cfg.io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base) {
        int nr = 0;
        for (int i = 0; i < n_exp; i++) {
            if (consumed && consumed[i]) continue;
            ready_mask[i] = 1;
            nr++;
        }
        if (out_n_ready) *out_n_ready = nr;
        return (nr > 0) ? 0 : 1;
    }

    uint64_t t0 = stream_now_ns();
    int any_wait = 0;
    pthread_mutex_lock(&st->mu);
    for (;;) {
        int remaining = 0;
        int n_ready = 0;
        int any_pf_inflight = 0;
        int err = 0;
        for (int i = 0; i < n_exp; i++) {
            if (consumed && consumed[i]) continue;
            remaining++;
            if (views[i].slot_id < 0) {
                ready_mask[i] = 1;
                n_ready++;
            } else {
                StreamSlot *sl = views[i].is_staging
                    ? &st->staging_slots[views[i].slot_id]
                    : &st->arena_slots[views[i].slot_id];
                if (sl->state != SLOT_LOADING) {
                    ready_mask[i] = 1;
                    n_ready++;
                }
            }
        }
        if (remaining == 0) {
            pthread_mutex_unlock(&st->mu);
            return 1;
        }
        if (n_ready > 0) {
            uint64_t t_end = stream_now_ns();
            uint64_t stall_dt = any_wait ? (t_end - t0) : 0;
            for (int i = 0; i < n_exp; i++) {
                if (!ready_mask[i] || views[i].slot_id < 0) continue;
                StreamSlot *sl = views[i].is_staging
                    ? &st->staging_slots[views[i].slot_id]
                    : &st->arena_slots[views[i].slot_id];
                if (!views[i].is_staging && sl->prefetch_inflight_hit) {
                    any_pf_inflight = 1;
                    sl->prefetch_inflight_hit = 0;
                }
                if (sl->io_status != 0) {
                    views[i].status = sl->io_status;
                    if (err == 0) err = sl->io_status;
                }
            }
            if (any_wait) {
                st->foreground_io_wait_ns += stall_dt;
                st->io_stall_ns += stall_dt;
                st->win_batch_stall_ns += stall_dt;
                if (any_pf_inflight) {
                    st->prefetch_residual_wait_ns += stall_dt;
                }
            }
            /* Commit exactly one 64-sample exposed-stall window entry on the final ready wave. */
            if (remaining == n_ready) {
                uint64_t b_stall = st->win_batch_stall_ns;
                st->win_batch_stall_ns = 0;
                uint64_t wall_dt = (st->win_last_wait_ns > 0 && t_end > st->win_last_wait_ns)
                    ? (t_end - st->win_last_wait_ns)
                    : b_stall;
                if (wall_dt > 2000000000ULL) wall_dt = b_stall;
                if (wall_dt < b_stall) wall_dt = b_stall;
                if (wall_dt == 0) wall_dt = 1;
                uint32_t wslot = st->win_head & 63u;
                if (st->win_count == 64u) {
                    st->win_wall_sum_ns  -= st->win_wall_ns[wslot];
                    st->win_stall_sum_ns -= st->win_stall_ns[wslot];
                } else {
                    st->win_count++;
                }
                st->win_wall_ns[wslot]  = wall_dt;
                st->win_stall_ns[wslot] = b_stall;
                st->win_wall_sum_ns    += wall_dt;
                st->win_stall_sum_ns   += b_stall;
                st->win_head            = (st->win_head + 1u) & 63u;
                st->win_last_wait_ns    = t_end;
            }
            pthread_mutex_unlock(&st->mu);
            if (out_n_ready) *out_n_ready = n_ready;
            return err;
        }
        any_wait = 1;
        pthread_cond_wait(&st->cv_done, &st->mu);
    }
}

int tripi_stream_acquire_batch(
    TriPiStreamStore *st,
    int layer,
    const int32_t *experts,
    int n_exp,
    int bypass_cache,
    TriPiExpertView *views_out
) {
    int rc = tripi_stream_begin_batch(st, layer, experts, n_exp, bypass_cache, views_out, NULL);
    if (rc != 0) return rc;
    return tripi_stream_wait_batch(st, views_out, n_exp);
}

void tripi_stream_release_batch(TriPiStreamStore *st, const TriPiExpertView *views, int n_exp) {
    if (!st || !views || n_exp <= 0) return;
    if (st->cfg.io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base) return;
    pthread_mutex_lock(&st->mu);
    for (int i = 0; i < n_exp; i++) {
        if (views[i].slot_id < 0) continue;
        StreamSlot *sl = views[i].is_staging
            ? &st->staging_slots[views[i].slot_id]
            : &st->arena_slots[views[i].slot_id];
        if (sl->pin_count > 0) sl->pin_count--;
    }
    pthread_cond_broadcast(&st->cv_done);
    pthread_mutex_unlock(&st->mu);
}

void tripi_stream_reset_stats(TriPiStreamStore *st) {
    if (!st) return;
    pthread_mutex_lock(&st->mu);
    st->cache_hits = st->cache_misses = 0;
    st->prefetch_issued = st->prefetch_hits = st->prefetch_wasted = 0;
    st->prefetch_ready_hits = st->prefetch_inflight_hits = 0;
    st->prefetch_residual_wait_ns = st->prefetch_bytes_wasted = 0;
    st->prefetch_requested_bytes = st->prefetch_completed_bytes = 0;
    st->prefetch_useful_bytes = st->prefetch_late_bytes = 0;
    st->prefetch_evicted_unused_bytes = st->foreground_io_wait_ns = 0;
    st->wait_cqe_inflight_sum = st->wait_cqe_samples = 0;
    st->demand_wakeups = st->demand_prioritized = st->prefetch_promoted = 0;
    st->pf_probe_counter = 0;
    st->quarantine_drops = 0;
    st->nvme_bytes_read = st->nvme_read_ops = 0;
    st->io_stall_ns = st->io_submit_ns = 0;
    st->qd_sum = st->qd_samples = 0;
    st->checksum_errors = st->io_errors = 0;
    st->hot_hits = st->hot_misses = 0;
    st->cold_hits = st->cold_misses = 0;
    st->scan_bypass_ops = 0;
    memset(st->win_wall_ns, 0, sizeof(st->win_wall_ns));
    memset(st->win_stall_ns, 0, sizeof(st->win_stall_ns));
    st->win_wall_sum_ns = st->win_stall_sum_ns = st->win_last_wait_ns = 0;
    st->win_head = st->win_count = 0;
    pthread_mutex_unlock(&st->mu);
    atomic_store(&st->ple.hits, 0);
    atomic_store(&st->ple.misses, 0);
    atomic_store(&st->ple.bytes_read, 0);
    atomic_store(&st->ple.io_ns, 0);
}

void tripi_stream_reset_stall_window(TriPiStreamStore *st) {
    if (!st) return;
    pthread_mutex_lock(&st->mu);
    memset(st->win_wall_ns, 0, sizeof(st->win_wall_ns));
    memset(st->win_stall_ns, 0, sizeof(st->win_stall_ns));
    st->win_wall_sum_ns = st->win_stall_sum_ns = st->win_last_wait_ns = 0;
    st->win_head = st->win_count = 0;
    pthread_mutex_unlock(&st->mu);
}

void tripi_stream_get_stats(const TriPiStreamStore *st, TriPiStreamStats *out) {
    if (!st || !out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock((pthread_mutex_t *)&st->mu);
    out->cache_hits      = st->cache_hits;
    out->cache_misses    = st->cache_misses;
    out->prefetch_issued = st->prefetch_issued;
    out->prefetch_hits   = st->prefetch_hits;
    out->prefetch_wasted = st->prefetch_wasted;
    out->nvme_bytes_read = st->nvme_bytes_read;
    out->nvme_read_ops   = st->nvme_read_ops;
    out->io_stall_ns     = st->io_stall_ns;
    out->io_submit_ns    = st->io_submit_ns;
    out->qd_sum          = st->qd_sum;
    out->qd_samples      = st->qd_samples;
    out->checksum_errors = st->checksum_errors;
    out->io_errors       = st->io_errors;
    out->ple_hits        = atomic_load(&st->ple.hits);
    out->ple_misses      = atomic_load(&st->ple.misses);
    out->ple_bytes_read  = atomic_load(&st->ple.bytes_read);
    out->ple_io_ns       = atomic_load(&st->ple.io_ns);
    out->arena_bytes     = st->arena_bytes;
    out->staging_bytes   = st->staging_bytes;
    out->ple_cache_bytes = (uint64_t)st->ple.n_buckets * (st->ple.row_bytes + sizeof(PleCacheEntry));
    out->arena_slots               = st->n_arena_slots;
    out->staging_slots             = st->n_staging_slots;
    out->active_backend            = st->cfg.io_backend;
    out->prefetch_ready_hits       = st->prefetch_ready_hits;
    out->prefetch_inflight_hits    = st->prefetch_inflight_hits;
    out->prefetch_residual_wait_ns = st->prefetch_residual_wait_ns;
    out->prefetch_bytes_wasted         = st->prefetch_bytes_wasted;
    out->quarantine_drops              = st->quarantine_drops;
    out->prefetch_requested_bytes      = st->prefetch_requested_bytes;
    out->prefetch_completed_bytes      = st->prefetch_completed_bytes;
    out->prefetch_useful_bytes         = st->prefetch_useful_bytes;
    out->prefetch_late_bytes           = st->prefetch_late_bytes;
    out->prefetch_evicted_unused_bytes = st->prefetch_evicted_unused_bytes;
    out->foreground_io_wait_ns         = st->foreground_io_wait_ns;
    out->wait_cqe_inflight_sum         = st->wait_cqe_inflight_sum;
    out->wait_cqe_samples              = st->wait_cqe_samples;
    out->demand_wakeups                = st->demand_wakeups;
    out->demand_prioritized            = st->demand_prioritized;
    out->prefetch_promoted             = st->prefetch_promoted;
    out->uring_active                  = st->uring_active;
    pthread_mutex_unlock((pthread_mutex_t *)&st->mu);
}

void tripi_stream_get_dual_arena_stats(const TriPiStreamStore *st, TriPiStreamDualArenaStats *out) {
    if (!st || !out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock((pthread_mutex_t *)&st->mu);
    out->dual_active      = st->dual_active;
    out->hot_slots        = st->hot_slots;
    out->cold_slots       = st->cold_slots;
    out->hot_slot_stride  = (uint32_t)st->hot_slot_stride;
    out->cold_slot_stride = (uint32_t)st->cold_slot_stride;
    out->hot_arena_bytes  = st->hot_arena_bytes ? st->hot_arena_bytes : st->arena_bytes;
    out->cold_arena_bytes = st->cold_arena_bytes;
    out->hot_hits         = st->hot_hits;
    out->hot_misses       = st->hot_misses;
    out->cold_hits        = st->cold_hits;
    out->cold_misses      = st->cold_misses;
    out->scan_bypass_ops  = st->scan_bypass_ops;
    pthread_mutex_unlock((pthread_mutex_t *)&st->mu);
}

double tripi_stream_recent_io_stall_frac(const TriPiStreamStore *st) {
    if (!st) return -1.0;
    pthread_mutex_lock((pthread_mutex_t *)&st->mu);
    double f = -1.0;
    if (st->win_count >= 4u && st->win_wall_sum_ns > 0) {
        f = (double)st->win_stall_sum_ns / (double)st->win_wall_sum_ns;
        if (f < 0.0) f = 0.0;
        if (f > 1.0) f = 1.0;
    }
    pthread_mutex_unlock((pthread_mutex_t *)&st->mu);
    return f;
}

int tripi_stream_is_resident(const TriPiStreamStore *st, int layer, int expert) {
    if (!st || layer < 0 || layer >= st->n_layers || expert < 0 || expert >= st->n_experts) return 0;
    if (st->cfg.io_backend == TRIPI_STREAM_IO_MMAP_MADVISE && st->mmap_base) return 0;
    pthread_mutex_lock((pthread_mutex_t *)&st->mu);
    int res = (st->exp_to_slot[(size_t)layer * (size_t)st->n_experts + (size_t)expert] >= 0) ? 1 : 0;
    pthread_mutex_unlock((pthread_mutex_t *)&st->mu);
    return res;
}

// ----------------------------------------------------------------------------
// Phase 3: Exact N-Gram PLE Storage + Bounded Exact Raw-Row Cache
// ----------------------------------------------------------------------------
static inline uint32_t ple_hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

int tripi_stream_ple_init(
    TriPiStreamStore *st,
    int ple_fd,
    uint64_t ple_file_off,
    uint32_t ple_row_bytes,
    uint64_t ple_n_rows,
    int use_o_direct
) {
    if (!st || ple_fd < 0 || ple_row_bytes == 0 || ple_n_rows == 0) return -1;
    PleStore *ps = &st->ple;

    /* Stop and join any active prewarm worker before mutating PLE state or ring. */
    if (ps->prewarm_started) {
        atomic_store_explicit(&ps->prewarm_stop, 1, memory_order_release);
        pthread_join(ps->prewarm_thread, NULL);
        ps->prewarm_started = 0;
    }

    /* Consistent lock order: ps->mu -> ps->io_mu */
    pthread_mutex_lock(&ps->mu);
    pthread_mutex_lock(&ps->io_mu);

    free(ps->meta); ps->meta = NULL;
    free(ps->raw_pool); ps->raw_pool = NULL;
    free(ps->bounce); ps->bounce = NULL;
    ps->bounce_cap = 0;
    ps->n_buckets = 0;
    ps->cap_mask = 0;
    ps->mmap_ptr = NULL;
    ps->mmap_bytes = 0;
    ps->admit_prewarm = 0;
    ps->prewarm_rows = 0;
#ifdef TRIPI_HAS_LIBURING
    if (ps->ring_ready) {
        io_uring_queue_exit(&ps->ring);
        ps->ring_ready = 0;
    }
#endif

    ps->fd = ple_fd;
    ps->file_off = ple_file_off;
    ps->row_bytes = ple_row_bytes;
    ps->n_rows = ple_n_rows;
    ps->use_o_direct = use_o_direct;

    // Build power-of-2 bounded exact raw-row cache strictly within byte ceiling (no 1024-entry overrun)
    uint64_t budget = st->cfg.ple_cache_bytes;
    uint32_t entry_sz = ple_row_bytes + (uint32_t)sizeof(PleCacheEntry);
    uint32_t nb = 0;
    if (budget >= (uint64_t)entry_sz && entry_sz > 0) {
        uint64_t raw_nb = budget / entry_sz;
        uint32_t p2 = 1;
        while ((uint64_t)(p2 << 1) <= raw_nb && p2 < (1u << 24)) p2 <<= 1;
        nb = p2;
    }
    if (nb > 0) {
        ps->meta = (PleCacheEntry *)malloc((size_t)nb * sizeof(PleCacheEntry));
        ps->raw_pool = (uint8_t *)malloc((size_t)nb * ple_row_bytes);
        if (ps->meta && ps->raw_pool) {
            for (uint32_t i = 0; i < nb; i++) {
                ps->meta[i].row_id = UINT32_MAX;
                ps->meta[i].clock_use = 0;
            }
            ps->n_buckets = nb;
            ps->cap_mask = nb - 1;
        } else {
            free(ps->meta); ps->meta = NULL;
            free(ps->raw_pool); ps->raw_pool = NULL;
            ps->n_buckets = 0;
            ps->cap_mask = 0;
            ps->active = 0;
            pthread_mutex_unlock(&ps->io_mu);
            pthread_mutex_unlock(&ps->mu);
            return -ENOMEM;
        }
    }
    size_t want_bounce = 256u * 4096u; // 1 MiB aligned bounce pool for batched PLE reads
    if (posix_memalign((void **)&ps->bounce, 4096, want_bounce) == 0) {
        ps->bounce_cap = want_bounce;
    } else {
        ps->bounce = NULL;
        ps->bounce_cap = 0;
    }
#ifdef TRIPI_HAS_LIBURING
    if (io_uring_queue_init(128, &ps->ring, 0) == 0) {
        ps->ring_ready = 1;
    }
#endif
    ps->active = 1;
    pthread_mutex_unlock(&ps->io_mu);
    pthread_mutex_unlock(&ps->mu);
    return 0;
}

typedef struct {
    uint32_t row_id;
    int32_t  out_idx;
} PleMiss;

static int cmp_ple_miss(const void *a, const void *b) {
    uint32_t ra = ((const PleMiss *)a)->row_id;
    uint32_t rb = ((const PleMiss *)b)->row_id;
    return (ra < rb) ? -1 : ((ra > rb) ? 1 : 0);
}

int tripi_stream_ple_prefetch(TriPiStreamStore *st, const uint32_t *row_ids, int n_rows) {
    // Lightweight warm into bounded exact row cache (can be called before Layer 0)
    if (!st || !st->ple.active || !row_ids || n_rows <= 0) return 0;
    PleStore *ps = &st->ple;
    pthread_mutex_lock(&ps->mu);
    uint32_t nb = ps->n_buckets;
    uint32_t rb = ps->row_bytes;
    pthread_mutex_unlock(&ps->mu);
    if (nb == 0 || rb == 0) return 0;
    uint8_t *tmp = (uint8_t *)malloc((size_t)n_rows * rb);
    if (!tmp) return -ENOMEM;
    int rc = tripi_stream_ple_fetch_raw(st, row_ids, n_rows, tmp);
    free(tmp);
    return rc;
}

int tripi_stream_ple_fetch_raw(
    TriPiStreamStore *st,
    const uint32_t *row_ids,
    int n_rows,
    uint8_t *out_raw
) {
    if (!st || !st->ple.active || !row_ids || !out_raw || n_rows <= 0) return -EINVAL;
    PleStore *ps = &st->ple;
    const uint32_t rb = ps->row_bytes;
    uint64_t t0 = stream_now_ns();

    PleMiss stack_miss[256];
    PleMiss *misses = (n_rows <= 256) ? stack_miss : (PleMiss *)malloc((size_t)n_rows * sizeof(PleMiss));
    if (!misses) return -ENOMEM;
    int n_miss = 0;

    // 1. Check bounded exact raw-row cache (2-way set-associative direct lookup)
    uint64_t local_hits = 0;
    pthread_mutex_lock(&ps->mu);
    for (int i = 0; i < n_rows; i++) {
        uint32_t rid = row_ids[i];
        if ((uint64_t)rid >= ps->n_rows) {
            pthread_mutex_unlock(&ps->mu);
            if (misses != stack_miss) free(misses);
            return -ERANGE;
        }
        int found = 0;
        if (ps->n_buckets > 0) {
            uint32_t h0 = ple_hash_u32(rid) & ps->cap_mask;
            uint32_t h1 = (h0 ^ 1u) & ps->cap_mask;
            if (ps->meta[h0].row_id == rid) {
                memcpy(out_raw + (size_t)i * rb, ps->raw_pool + (size_t)h0 * rb, rb);
                ps->meta[h0].clock_use = 1;
                found = 1;
            } else if (ps->meta[h1].row_id == rid) {
                memcpy(out_raw + (size_t)i * rb, ps->raw_pool + (size_t)h1 * rb, rb);
                ps->meta[h1].clock_use = 1;
                found = 1;
            }
        }
        if (found) {
            local_hits++;
        } else {
            misses[n_miss].row_id = rid;
            misses[n_miss].out_idx = i;
            n_miss++;
        }
    }
    pthread_mutex_unlock(&ps->mu);

    atomic_fetch_add(&ps->hits, local_hits);
    if (n_miss == 0) {
        if (misses != stack_miss) free(misses);
        return 0;
    }

    // 2. Sort misses by row_id (LBA order) & deduplicate identical rows
    if (n_miss > 1) qsort(misses, (size_t)n_miss, sizeof(PleMiss), cmp_ple_miss);

    int *uniq_idx = (int *)malloc((size_t)n_miss * sizeof(int));
    if (!uniq_idx) {
        if (misses != stack_miss) free(misses);
        return -ENOMEM;
    }
    int n_uniq = 0;
    for (int i = 0; i < n_miss; i++) {
        if (i == 0 || misses[i].row_id != misses[i - 1].row_id) {
            uniq_idx[n_uniq++] = i;
        }
    }

    int rc = 0;
    uint64_t bytes_rd = 0;

#ifdef TRIPI_HAS_LIBURING
    // 3. Persistent batched io_uring read for all unique missed PLE rows (QD=64, zero queue_init overhead!)
    if (n_uniq >= 2) {
        size_t slot_stride = 0;
        int max_batch = 64;
        int can_use_uring = 0;
        pthread_mutex_lock(&ps->io_mu);
        if (ps->ring_ready) {
            if (ps->use_o_direct) {
                if (rb <= UINT32_MAX - 8192u) {
                    slot_stride = align_up((size_t)rb + 4096u, 4096u);
                    if (ps->bounce && slot_stride > 0 && slot_stride <= ps->bounce_cap) {
                        size_t cap_slots = ps->bounce_cap / slot_stride;
                        if (cap_slots > 0) {
                            if (cap_slots < (size_t)max_batch) max_batch = (int)cap_slots;
                            can_use_uring = 1;
                        }
                    }
                }
            } else {
                can_use_uring = 1;
            }
        }
        if (!can_use_uring) {
            pthread_mutex_unlock(&ps->io_mu);
        } else {
            struct io_uring *ring = &ps->ring;
            int pos = 0;
            while (pos < n_uniq && rc == 0) {
                int chunk = n_uniq - pos;
                if (chunk > max_batch) chunk = max_batch;
                int n_sqe = 0;
                int pre_submitted = 0;
                for (int c = 0; c < chunk; c++) {
                    int mi = uniq_idx[pos + c];
                    uint32_t rid = misses[mi].row_id;
                    uint64_t off = ps->file_off + (uint64_t)rid * rb;
                    uint8_t *dst = out_raw + (size_t)misses[mi].out_idx * rb;
                    uint64_t a_off = 0;
                    size_t a_len = 0;
                    if (ps->use_o_direct) {
                        a_off = align_down_u64(off, 4096);
                        size_t head = (size_t)(off - a_off);
                        a_len = align_up(head + rb, 4096);
                        if (a_len > slot_stride || (size_t)(c + 1) * slot_stride > ps->bounce_cap) {
                            rc = -EINVAL;
                            break;
                        }
                    }
                    struct io_uring_sqe *sqe = io_uring_get_sqe(ring);
                    if (!sqe) {
                        int s_rc;
                        do { s_rc = io_uring_submit(ring); } while (s_rc == -EINTR);
                        if (s_rc > 0) pre_submitted += s_rc;
                        else if (s_rc < 0) { rc = s_rc; break; }
                        sqe = io_uring_get_sqe(ring);
                        if (!sqe) {
                            if (n_sqe == 0) rc = -EIO;
                            break;
                        }
                    }
                    if (ps->use_o_direct) {
                        io_uring_prep_read(sqe, ps->fd, ps->bounce + (size_t)c * slot_stride, (unsigned)a_len, a_off);
                    } else {
                        io_uring_prep_read(sqe, ps->fd, dst, rb, off);
                    }
                    io_uring_sqe_set_data64(sqe, (uint64_t)c);
                    n_sqe++;
                }
                int total_submitted = pre_submitted;
                int ring_corrupt = 0;
                while (total_submitted < n_sqe) {
                    int s_rc;
                    do { s_rc = io_uring_submit(ring); } while (s_rc == -EINTR);
                    if (s_rc > 0) {
                        total_submitted += s_rc;
                    } else {
                        rc = (s_rc < 0) ? s_rc : -EIO;
                        ring_corrupt = 1;
                        break;
                    }
                }
                int reaped = 0;
                for (int d = 0; d < total_submitted; d++) {
                    struct io_uring_cqe *cqe = NULL;
                    int wrc;
                    do { wrc = io_uring_wait_cqe(ring, &cqe); } while (wrc == -EINTR);
                    if (wrc != 0 || !cqe) {
                        if (rc == 0) rc = (wrc < 0) ? wrc : -EIO;
                        ring_corrupt = 1;
                        break;
                    }
                    reaped++;
                    int c = (int)io_uring_cqe_get_data64(cqe);
                    int res = cqe->res;
                    io_uring_cqe_seen(ring, cqe);
                    if (c < 0 || c >= n_sqe) {
                        if (rc == 0) rc = -EIO;
                        ring_corrupt = 1;
                        continue;
                    }
                    int mi = uniq_idx[pos + c];
                    uint32_t rid = misses[mi].row_id;
                    uint64_t off = ps->file_off + (uint64_t)rid * rb;
                    uint8_t *dst = out_raw + (size_t)misses[mi].out_idx * rb;
                    if (ps->use_o_direct) {
                        uint64_t a_off = align_down_u64(off, 4096);
                        size_t head = (size_t)(off - a_off);
                        size_t a_len = align_up(head + rb, 4096);
                        if (res >= 0 && (size_t)res >= head + (size_t)rb && (size_t)res <= a_len) {
                            memcpy(dst, ps->bounce + (size_t)c * slot_stride + head, rb);
                            bytes_rd += (uint64_t)res;
                        } else if (rc == 0) {
                            rc = (res < 0) ? res : -EIO;
                        }
                    } else {
                        if (res == (int)rb) {
                            bytes_rd += rb;
                        } else if (res > 0 && (size_t)res < rb) {
                            int rrc = exact_pread(ps->fd, dst + res, rb - (size_t)res, off + (uint64_t)res);
                            if (rrc == 0) bytes_rd += rb;
                            else if (rc == 0) rc = rrc;
                        } else if (rc == 0) {
                            rc = (res < 0) ? res : -EIO;
                        }
                    }
                }
                if (ring_corrupt || reaped < total_submitted || total_submitted < n_sqe) {
                    /* Tear down persistent ring immediately while holding ps->io_mu so kernel cancels/drains
                     * any in-flight SQEs referencing caller memory before we return, and future calls fall back. */
                    io_uring_queue_exit(ring);
                    ps->ring_ready = 0;
                    if (rc == 0) rc = -EIO;
                    break;
                }
                if (n_sqe <= 0) {
                    if (rc == 0) rc = -EIO;
                    break;
                }
                pos += n_sqe;
            }
            pthread_mutex_unlock(&ps->io_mu);
            goto scatter_and_cache;
        }
    }
#endif

    // Fallback: synchronous exact_pread_aligned (still LBA-sorted & deduplicated, fail-closed!)
    if (ps->use_o_direct) pthread_mutex_lock(&ps->io_mu);
    for (int u = 0; u < n_uniq; u++) {
        int mi = uniq_idx[u];
        uint32_t rid = misses[mi].row_id;
        uint64_t off = ps->file_off + (uint64_t)rid * rb;
        uint8_t *dst = out_raw + (size_t)misses[mi].out_idx * rb;
        rc = exact_pread_aligned(ps->fd, dst, rb, off, ps->use_o_direct, ps->bounce, ps->bounce_cap);
        if (rc != 0) break;
        bytes_rd += ps->use_o_direct ? align_up(rb, 4096) : rb;
    }
    if (ps->use_o_direct) pthread_mutex_unlock(&ps->io_mu);

#ifdef TRIPI_HAS_LIBURING
scatter_and_cache:
#endif
    if (rc == 0) {
        // Fan out deduplicated misses to duplicate output indices
        for (int u = 0; u < n_uniq; u++) {
            int start = uniq_idx[u];
            int end = (u + 1 < n_uniq) ? uniq_idx[u + 1] : n_miss;
            const uint8_t *src = out_raw + (size_t)misses[start].out_idx * rb;
            for (int k = start + 1; k < end; k++) {
                memcpy(out_raw + (size_t)misses[k].out_idx * rb, src, rb);
            }
        }
        // Populate exact bounded 2-way cache
        pthread_mutex_lock(&ps->mu);
        if (ps->n_buckets > 0 && ps->meta && ps->raw_pool) {
            for (int u = 0; u < n_uniq; u++) {
                int mi = uniq_idx[u];
                uint32_t rid = misses[mi].row_id;
                const uint8_t *src = out_raw + (size_t)misses[mi].out_idx * rb;
                uint32_t h0 = ple_hash_u32(rid) & ps->cap_mask;
                uint32_t h1 = (h0 ^ 1u) & ps->cap_mask;
                uint32_t dst_b = h0;
                if (ps->meta[h0].row_id == UINT32_MAX || ps->meta[h0].row_id == rid) dst_b = h0;
                else if (ps->meta[h1].row_id == UINT32_MAX || ps->meta[h1].row_id == rid) dst_b = h1;
                else if (ps->meta[h0].clock_use == 0) dst_b = h0;
                else if (ps->meta[h1].clock_use == 0) dst_b = h1;
                else { ps->meta[h0].clock_use = 0; dst_b = h0; }
                ps->meta[dst_b].row_id = rid;
                ps->meta[dst_b].clock_use = 1;
                memcpy(ps->raw_pool + (size_t)dst_b * rb, src, rb);
            }
        }
        pthread_mutex_unlock(&ps->mu);
    }

    atomic_fetch_add(&ps->misses, (uint64_t)n_miss);
    atomic_fetch_add(&ps->bytes_read, bytes_rd);
    atomic_fetch_add(&ps->io_ns, stream_now_ns() - t0);
    free(uniq_idx);
    if (misses != stack_miss) free(misses);
    return rc;
}

static size_t ple_page_size(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return (ps > 0) ? (size_t)ps : 4096u;
}

static int ple_align_madvise_range(
    const uint8_t *base, uint64_t total_bytes, uint64_t off, uint64_t len,
    void **out_addr, size_t *out_len
) {
    if (!base || total_bytes == 0 || off >= total_bytes || len == 0) return 0;
    if (len > total_bytes - off) len = total_bytes - off;
    size_t pgsz = ple_page_size();
    uintptr_t start_addr = (uintptr_t)(base + off);
    uintptr_t aligned_addr = start_addr & ~((uintptr_t)pgsz - 1u);
    size_t lead = (size_t)(start_addr - aligned_addr);
    if (len > (uint64_t)SIZE_MAX - (uint64_t)lead) return 0;
    size_t raw_len = (size_t)len + lead;
    if (raw_len > SIZE_MAX - (pgsz - 1u)) return 0;
    size_t adv_len = align_up(raw_len, pgsz);
    *out_addr = (void *)aligned_addr;
    *out_len = adv_len;
    return 1;
}

static void ple_madvise_range(const uint8_t *base, uint64_t total_bytes, uint64_t off, uint64_t len) {
    void *adv_addr = NULL;
    size_t adv_len = 0;
    if (!ple_align_madvise_range(base, total_bytes, off, len, &adv_addr, &adv_len)) return;
    (void)madvise(adv_addr, adv_len, MADV_WILLNEED);
}

static void ple_touch_pages(const uint8_t *base, uint64_t bytes, _Atomic int *stop_flag) {
    if (!base || bytes == 0) return;
    size_t pgsz = ple_page_size();
    volatile uint8_t sink = 0;
    uint64_t off = 0;
    while (off < bytes && !atomic_load_explicit(stop_flag, memory_order_acquire)) {
        sink ^= base[off];
        if (bytes - off <= (uint64_t)pgsz) break;
        off += (uint64_t)pgsz;
    }
    if (!atomic_load_explicit(stop_flag, memory_order_acquire)) {
        sink ^= base[bytes - 1u];
    }
    (void)sink;
}

static int ple_prewarm_mode_from_env(void) {
    const char *env = getenv("TRIPI_PLE_PREWARM_MODE");
    if (!env || !env[0]) return 1;
    char *end = NULL;
    long v = strtol(env, &end, 10);
    if (end == env || (end && *end != '\0')) return 1;
    if (v == 0 || v == 1 || v == 2) return (int)v;
    return 1;
}

static uint64_t ple_prewarm_chunk_bytes_from_env(void) {
    const uint64_t def_bytes = 16ULL * 1024ULL * 1024ULL;
    const char *env = getenv("TRIPI_PLE_PREWARM_CHUNK_MB");
    if (!env || !env[0]) return def_bytes;
    char *end = NULL;
    long mb = strtol(env, &end, 10);
    if (end == env || (end && *end != '\0') || mb <= 0) return def_bytes;
    if (mb > 1024L) mb = 1024L;
    return (uint64_t)mb * 1024ULL * 1024ULL;
}

int tripi_stream_ple_bind_mmap(TriPiStreamStore *st, const void *mmap_ptr, uint64_t nbytes) {
    if (!st || !st->ple.active) return -1;
    if (mmap_ptr != NULL && nbytes == 0) return -EINVAL;
    PleStore *ps = &st->ple;
    if (ps->prewarm_started) {
        atomic_store_explicit(&ps->prewarm_stop, 1, memory_order_release);
        pthread_join(ps->prewarm_thread, NULL);
        ps->prewarm_started = 0;
    }
    ps->mmap_ptr = (const uint8_t *)mmap_ptr;
    ps->mmap_bytes = mmap_ptr ? nbytes : 0;
    return 0;
}

static void *ple_prewarm_worker(void *arg) {
    TriPiStreamStore *st = (TriPiStreamStore *)arg;
    PleStore *ps = &st->ple;
    if (atomic_load_explicit(&ps->prewarm_stop, memory_order_acquire)) return NULL;

    uint32_t clamped_rows = ps->prewarm_rows;
    if ((uint64_t)clamped_rows > ps->n_rows) {
        clamped_rows = (ps->n_rows > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)ps->n_rows;
    }

    uint64_t bytes = ps->mmap_bytes;
    if (clamped_rows > 0 && ps->row_bytes > 0) {
        uint64_t want = (uint64_t)clamped_rows * (uint64_t)ps->row_bytes;
        if (want < bytes || bytes == 0) bytes = want;
    }
    if (ps->mmap_ptr && ps->mmap_bytes > 0 && bytes > ps->mmap_bytes) {
        bytes = ps->mmap_bytes;
    }

    int mode = ple_prewarm_mode_from_env();
    if (ps->use_o_direct == 0 && mode != 2) {
        if (ps->mmap_ptr && ps->mmap_bytes > 0 && bytes > 0) {
            if (mode == 0) {
                ple_madvise_range(ps->mmap_ptr, ps->mmap_bytes, 0, bytes);
                ple_touch_pages(ps->mmap_ptr, bytes, &ps->prewarm_stop);
            } else {
#ifdef MADV_POPULATE_READ
                uint64_t chunk_bytes = ple_prewarm_chunk_bytes_from_env();
                uint64_t off = 0;
                while (off < bytes && !atomic_load_explicit(&ps->prewarm_stop, memory_order_acquire)) {
                    uint64_t cur_len = bytes - off;
                    if (cur_len > chunk_bytes) cur_len = chunk_bytes;
                    void *adv_addr = NULL;
                    size_t adv_len = 0;
                    if (!ple_align_madvise_range(ps->mmap_ptr, ps->mmap_bytes, off, cur_len, &adv_addr, &adv_len)) {
                        break;
                    }
                    if (madvise(adv_addr, adv_len, MADV_POPULATE_READ) != 0) {
                        int err = errno;
                        if (err == EINVAL || err == ENOSYS) {
                            ple_touch_pages(ps->mmap_ptr + off, bytes - off, &ps->prewarm_stop);
                        }
                        break;
                    }
                    off += cur_len;
                }
#else
                ple_madvise_range(ps->mmap_ptr, ps->mmap_bytes, 0, bytes);
                ple_touch_pages(ps->mmap_ptr, bytes, &ps->prewarm_stop);
#endif
            }
        } else if (ps->fd >= 0 && bytes > 0) {
            (void)posix_fadvise(ps->fd, (off_t)ps->file_off, (off_t)bytes, POSIX_FADV_WILLNEED);
        }
    }

    if (!atomic_load_explicit(&ps->prewarm_stop, memory_order_acquire) &&
        clamped_rows > 0 && ps->n_rows > 0) {
        uint32_t total = clamped_rows;
        if (total > 4096u) total = 4096u;
        uint32_t batch[64];
        for (uint32_t base = 0; base < total; base += 64u) {
            if (atomic_load_explicit(&ps->prewarm_stop, memory_order_acquire)) break;
            uint32_t cur = total - base;
            if (cur > 64u) cur = 64u;
            for (uint32_t i = 0; i < cur; i++) batch[i] = base + i;
            (void)tripi_stream_ple_prefetch(st, batch, (int)cur);
        }
    }
    return NULL;
}

int tripi_stream_ple_apply_prewarm(TriPiStreamStore *st, int admit_prewarm, uint32_t prewarm_rows) {
    if (!st || !st->ple.active) return -1;
    PleStore *ps = &st->ple;
    if (ps->prewarm_started) {
        atomic_store_explicit(&ps->prewarm_stop, 1, memory_order_release);
        pthread_join(ps->prewarm_thread, NULL);
        ps->prewarm_started = 0;
    }
    ps->admit_prewarm = admit_prewarm ? 1 : 0;
    ps->prewarm_rows = prewarm_rows;
    atomic_store_explicit(&ps->prewarm_stop, 0, memory_order_release);
    if (!ps->admit_prewarm || ps->prewarm_rows == 0) return 0;
    if (pthread_create(&ps->prewarm_thread, NULL, ple_prewarm_worker, st) != 0) return -1;
    ps->prewarm_started = 1;
    return 0;
}

static int ple_cmp_u32(const void *a, const void *b) {
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

int tripi_stream_ple_prefetch_chunk(TriPiStreamStore *st, const uint32_t *row_ids, int n_rows) {
    if (!st || !st->ple.active || !row_ids || n_rows <= 0) return 0;
    if (!st->ple.admit_prewarm || st->ple.use_o_direct) return 0;
    /* Non-blocking advisory page-cache readahead only (never perform a duplicate synchronous fetch).
     * Sort + linear dedup in O(n log n) and cap advisory syscalls at 256 rows per chunk. */
    uint32_t stack_ids[256];
    uint32_t *sorted = (n_rows <= 256) ? stack_ids : (uint32_t *)malloc((size_t)n_rows * sizeof(uint32_t));
    if (!sorted) return -ENOMEM;
    int n_valid = 0;
    for (int i = 0; i < n_rows; i++) {
        if ((uint64_t)row_ids[i] < st->ple.n_rows) sorted[n_valid++] = row_ids[i];
    }
    if (n_valid > 1) qsort(sorted, (size_t)n_valid, sizeof(uint32_t), ple_cmp_u32);
    int n_uniq = 0;
    for (int i = 0; i < n_valid; i++) {
        if (i == 0 || sorted[i] != sorted[i - 1]) {
            sorted[n_uniq++] = sorted[i];
            if (n_uniq >= 256) break;
        }
    }
    if (st->ple.mmap_ptr && st->ple.mmap_bytes > 0 && st->ple.row_bytes > 0) {
        for (int i = 0; i < n_uniq; i++) {
            uint64_t off = (uint64_t)sorted[i] * (uint64_t)st->ple.row_bytes;
            ple_madvise_range(st->ple.mmap_ptr, st->ple.mmap_bytes, off, (uint64_t)st->ple.row_bytes);
        }
    } else if (st->ple.fd >= 0 && st->ple.row_bytes > 0) {
        for (int i = 0; i < n_uniq; i++) {
            uint64_t off = st->ple.file_off + (uint64_t)sorted[i] * (uint64_t)st->ple.row_bytes;
            (void)posix_fadvise(st->ple.fd, (off_t)off, (off_t)st->ple.row_bytes, POSIX_FADV_WILLNEED);
        }
    }
    if (sorted != stack_ids) free(sorted);
    return 0;
}
