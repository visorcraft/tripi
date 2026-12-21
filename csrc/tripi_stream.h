#ifndef TRIPI_STREAM_H
#define TRIPI_STREAM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

// ============================================================================
// TriPi Tiered NVMe Expert & N-Gram Weight Store (csrc/tripi_stream.h)
//
// Correctness-first, zero-OOM out-of-core weight store for CIX P1 (32 GiB RAM):
//   Tier A (Pinned):  Attention/GDN/QSA, routers, norms, shared experts, LM head
//   Tier B (Cache):   Strictly RAM-budgeted LFU+LRU hybrid expert arena (THP)
//   Tier C (NVMe):    Expert-major .tstream pack (4 KiB or 2 MiB aligned) or raw
//                     GGUF fallback, read via A520-pinned io_uring + O_DIRECT
//                     (or mmap + madvise for head-to-head A/B benchmarking).
// ============================================================================

#define TRIPI_STREAM_MAGIC      "TSTRM001"
#define TRIPI_STREAM_VERSION    1

typedef enum {
    TRIPI_STREAM_IO_URING_DIRECT   = 0,  // io_uring + O_DIRECT + registered bufs on A520
    TRIPI_STREAM_IO_PREAD_DIRECT   = 1,  // pread + O_DIRECT worker pool on A520
    TRIPI_STREAM_IO_PREAD_BUFFERED = 2,  // pread buffered (POSIX_FADV_RANDOM)
    TRIPI_STREAM_IO_MMAP_MADVISE   = 3,  // mmap + madvise(WILLNEED/DONTNEED) for A/B
} TriPiStreamIoBackend;

// On-disk & in-memory descriptor for one (layer, expert) unit.
// Supports either a single contiguous extent (.tstream) or 3 separate GGUF extents.
typedef struct {
    int      fd_gate;      // fd for contiguous bundle (or gate tensor in raw GGUF)
    int      fd_up;        // -1 when contiguous bundle; else up tensor fd
    int      fd_down;      // -1 when contiguous bundle; else down tensor fd
    uint64_t off_bundle;   // contiguous 4K/2M-aligned offset in .tstream
    uint32_t aligned_bytes;// padded O_DIRECT read size of bundle
    uint32_t total_bytes;  // exact useful bytes in bundle
    uint64_t off_gate;     // offset within bundle (if fd_up < 0) or absolute GGUF offset
    uint32_t gate_bytes;
    uint64_t off_up;
    uint32_t up_bytes;
    uint64_t off_down;
    uint32_t down_bytes;
    // Optional expert biases (e.g. gpt-oss-120b)
    uint64_t off_gb;
    uint32_t gb_bytes;
    uint64_t off_ub;
    uint32_t ub_bytes;
    uint64_t off_db;
    uint32_t db_bytes;
    uint32_t crc32c;       // 0 if unverified (raw GGUF), else CRC32C of bundle payload
    uint32_t flags;        // bit 0: contiguous .tstream bundle
} TriPiExpertDesc;

#define TRIPI_EXP_FLAG_CONTIGUOUS 1u

// Pinned view handed to A720 MoE kernels; valid until tripi_stream_release().
typedef struct {
    const uint8_t *gate;
    const uint8_t *up;
    const uint8_t *down;
    const uint8_t *gate_b;
    const uint8_t *up_b;
    const uint8_t *down_b;
    int32_t        layer;
    int32_t        expert;
    int32_t        slot_id;     // internal cache/staging slot index (-1 for mmap)
    int32_t        is_staging;  // 1 if backed by prefill staging ring
    int32_t        was_hit;     // 1 if already READY in cache before acquire
    int32_t        status;      // 0 = OK, <0 = I/O or checksum error
} TriPiExpertView;

// Telemetry snapshot for bench/<model>_streaming_results.json
typedef struct {
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t prefetch_issued;
    uint64_t prefetch_hits;
    uint64_t prefetch_wasted;
    uint64_t nvme_bytes_read;
    uint64_t nvme_read_ops;
    uint64_t io_stall_ns;
    uint64_t io_submit_ns;
    uint64_t qd_sum;
    uint64_t qd_samples;
    uint64_t checksum_errors;
    uint64_t io_errors;
    uint64_t ple_hits;
    uint64_t ple_misses;
    uint64_t ple_bytes_read;
    uint64_t ple_io_ns;
    uint64_t arena_bytes;
    uint64_t staging_bytes;
    uint64_t ple_cache_bytes;
    int32_t  arena_slots;
    int32_t  staging_slots;
    int32_t  active_backend;
    uint64_t prefetch_ready_hits;
    uint64_t prefetch_inflight_hits;
    uint64_t prefetch_residual_wait_ns;
    uint64_t prefetch_bytes_wasted;
    uint64_t quarantine_drops;
    /* Milestone 0D: explicit byte exposure & foreground I/O wait telemetry */
    uint64_t prefetch_requested_bytes;
    uint64_t prefetch_completed_bytes;
    uint64_t prefetch_useful_bytes;
    uint64_t prefetch_late_bytes;
    uint64_t prefetch_evicted_unused_bytes;
    uint64_t foreground_io_wait_ns;
    /* Phase 6 F18: demand-first io_uring priority & wait_cqe depth telemetry */
    uint64_t wait_cqe_inflight_sum;
    uint64_t wait_cqe_samples;
    uint64_t demand_wakeups;
    uint64_t demand_prioritized;
    uint64_t prefetch_promoted;
    int32_t  uring_active;
} TriPiStreamStats;

typedef struct {
    int32_t  n_layers;
    int32_t  n_experts;
    uint32_t max_expert_bytes;   // max aligned bundle size across all layers
    uint64_t cache_budget_bytes; // strictly bounded RAM budget for Tier B expert cache
    uint64_t staging_bytes;      // bounded staging ring for prefill bypass (e.g. 64 MiB)
    uint64_t ple_cache_bytes;    // bounded exact raw-row cache for n-gram PLE (0 to disable)
    int32_t  io_backend;         // TriPiStreamIoBackend
    int32_t  io_queue_depth;     // io_uring QD (default 32)
    int32_t  io_cpu_mask;        // bitmask of A520 cores for I/O thread (default 0x1C = cpu2..4)
    int32_t  use_hugepages;      // 1 = MADV_HUGEPAGE on 2 MiB-aligned arena
    int32_t  verify_crc32c;      // 1 = verify per-expert CRC32C on every NVMe read
    int32_t  quarantine_pct;     // % of cache reserved for speculative prefetch quarantine (default 10)
    int32_t  mmap_fd;            // optional fd for TRIPI_STREAM_IO_MMAP_MADVISE backend
    uint64_t mmap_file_size;     // file size for mmap backend
} TriPiStreamConfig;

typedef struct TriPiStreamStore TriPiStreamStore;

// Strictly additive Dual-Size Traffic-Proportioned Hot/Cold MoE Arena config & telemetry.
// Keeps TriPiStreamConfig and TriPiStreamStats (sizeof == 312) ABI-frozen.
typedef struct {
    TriPiStreamConfig base;
    uint32_t          hot_expert_bytes;   // max aligned bundle size for hot/large pool (0 -> base.max_expert_bytes)
    uint32_t          cold_expert_bytes;  // aligned bundle size for compact/cold pool (0 or >= hot -> single-pool fallback)
    float             hot_budget_frac;    // fraction of cache_budget_bytes for hot pool in (0, 1) (default 0.5)
} TriPiStreamDualArenaConfig;

typedef struct {
    int32_t  dual_active;        // 1 if dual-size arena is active, 0 if single-pool fallback
    int32_t  hot_slots;          // total slots in hot/large pool (including hot quarantine)
    int32_t  cold_slots;         // total slots in compact/cold pool (including cold quarantine)
    uint32_t hot_slot_stride;    // 4 KiB-aligned slot stride of hot pool
    uint32_t cold_slot_stride;   // 4 KiB-aligned slot stride of compact/cold pool
    uint64_t hot_arena_bytes;    // allocated bytes for hot pool (or total arena_bytes in single-pool)
    uint64_t cold_arena_bytes;   // allocated bytes for compact/cold pool (0 in single-pool)
    uint64_t hot_hits;           // cache hits served from hot pool
    uint64_t hot_misses;         // cache misses routed to hot pool
    uint64_t cold_hits;          // cache hits served from compact/cold pool
    uint64_t cold_misses;        // cache misses routed to compact/cold pool
    uint64_t scan_bypass_ops;    // bypass_cache=1 operations guarded from inflating decode LFU
} TriPiStreamDualArenaStats;

// Lifecycle (caller must ensure all concurrent acquire/prefetch calls have finished before destroy)
TriPiStreamStore *tripi_stream_create(const TriPiStreamConfig *cfg);
TriPiStreamStore *tripi_stream_create_dual(const TriPiStreamDualArenaConfig *cfg);
void              tripi_stream_destroy(TriPiStreamStore *st);
void              tripi_stream_get_dual_arena_stats(const TriPiStreamStore *st, TriPiStreamDualArenaStats *out);

// Register per-(layer, expert) descriptor table (length = n_layers * n_experts)
int tripi_stream_set_descs(TriPiStreamStore *st, const TriPiExpertDesc *descs, int count);

// Seed LFU prior frequencies from Phase 0 routing stats (length = n_layers * n_experts)
int tripi_stream_seed_freq(TriPiStreamStore *st, const uint32_t *freq, int count);

// Pre-warm the top-N hottest (layer, expert) pairs sequentially at startup
int tripi_stream_prewarm(TriPiStreamStore *st, const int32_t *layers, const int32_t *experts, int count);

// Asynchronous prefetch (non-blocking; submits to A520 io_uring thread).
// is_speculative=1 places misses into quarantine slots so proven hot experts are never evicted.
int tripi_stream_prefetch(TriPiStreamStore *st, int layer, const int32_t *experts, int n_exp, int is_speculative);

// Expire obsolete unsubmitted speculative reads from prefetch_q for `layer` whose expert is
// not in keep_experts[0..n_keep). Never cancels already-submitted in-flight I/O. Returns count expired.
int tripi_stream_expire_prefetch(
    TriPiStreamStore *st,
    int layer,
    const int32_t *keep_experts,
    int n_keep
);

// Acquire a batch of unique or repeated expert IDs for `layer`.
// Splits hits (immediately READY) vs misses (submitted as one LBA-sorted high-QD batch).
// If bypass_cache=1 (prefill), uncached experts stream into the staging ring without evicting decode hot set.
// Returns 0 on success, <0 on fatal I/O or checksum failure (FAIL-CLOSED).
int tripi_stream_acquire_batch(
    TriPiStreamStore *st,
    int layer,
    const int32_t *experts,
    int n_exp,
    int bypass_cache,
    TriPiExpertView *views_out
);

// Async split API: kick off misses immediately without blocking, execute hits/shared expert first,
// then call tripi_stream_wait_batch() or completion-driven tripi_stream_wait_next() before executing misses.
int tripi_stream_begin_batch(
    TriPiStreamStore *st,
    int layer,
    const int32_t *experts,
    int n_exp,
    int bypass_cache,
    TriPiExpertView *views_out,
    int *n_hits_out
);
int tripi_stream_wait_batch(
    TriPiStreamStore *st,
    TriPiExpertView *views,
    int n_exp
);
// Completion-driven wait: returns 0 with *out_idx set to the index of a newly ready unconsumed
// entry (consumed[i] == 0), 1 with *out_idx = -1 when all entries are already consumed, or <0 on
// slot I/O error (with *out_idx and views[*out_idx].status populated).
int tripi_stream_wait_next(
    TriPiStreamStore *st,
    TriPiExpertView *views,
    const uint8_t *consumed,
    int n_exp,
    int *out_idx
);
// Batched completion-driven wait: waits only if zero unconsumed entries are ready, then marks
// ready_mask[i] = 1 for ALL currently ready unconsumed entries (consumed[i] == 0) and sets
// *out_n_ready. Returns 0 when >=1 entries are ready, 1 when all entries are already consumed,
// or <0 on any slot I/O error (views[i].status populated for all failed ready slots).
int tripi_stream_wait_ready(
    TriPiStreamStore *st,
    TriPiExpertView *views,
    const uint8_t *consumed,
    int n_exp,
    uint8_t *ready_mask,
    int *out_n_ready
);

// Release pinned views back to the arena / staging ring
void tripi_stream_release_batch(TriPiStreamStore *st, const TriPiExpertView *views, int n_exp);

// Reset / read telemetry
void tripi_stream_reset_stats(TriPiStreamStore *st);
void tripi_stream_get_stats(const TriPiStreamStore *st, TriPiStreamStats *out);
/* Recent-window measured exposed I/O stall fraction in [0, 1], or -1.0 if insufficient samples. */
double tripi_stream_recent_io_stall_frac(const TriPiStreamStore *st);
/* Non-zero if (layer, expert) is already resident or loading in the decode arena. */
int tripi_stream_is_resident(const TriPiStreamStore *st, int layer, int expert);

// ============================================================================
// Phase 3: Exact N-Gram PLE Async Storage & Bounded Raw-Row Cache
// ============================================================================
int tripi_stream_ple_init(
    TriPiStreamStore *st,
    int ple_fd,
    uint64_t ple_file_off,
    uint32_t ple_row_bytes,
    uint64_t ple_n_rows,
    int use_o_direct
);

// Submit async T=0 batch prefetch for row_ids[0..n_rows-1] on A520 io_uring.
int tripi_stream_ple_prefetch(TriPiStreamStore *st, const uint32_t *row_ids, int n_rows);

// Fetch exact raw quantized bytes for row_ids[0..n_rows-1] into out_raw [n_rows * ple_row_bytes].
// Uses exact row cache + deduplicated io_uring reads; FAIL-CLOSED on any I/O error.
int tripi_stream_ple_fetch_raw(
    TriPiStreamStore *st,
    const uint32_t *row_ids,
    int n_rows,
    uint8_t *out_raw
);

// Bind the mmapped PLE table so admitted prewarm can touch page cache without changing bytes.
int tripi_stream_ple_bind_mmap(TriPiStreamStore *st, const void *mmap_ptr, uint64_t nbytes);

// Apply W10 admit_prewarm / prewarm_rows. Starts a background page-cache prewarm when admitted.
int tripi_stream_ple_apply_prewarm(TriPiStreamStore *st, int admit_prewarm, uint32_t prewarm_rows);

// Deduplicate row_ids and issue non-blocking advisory page-cache readahead.
int tripi_stream_ple_prefetch_chunk(TriPiStreamStore *st, const uint32_t *row_ids, int n_rows);

// Reset only the rolling I/O stall window (keeps cumulative stats intact; pairs with policy stats reset).
void tripi_stream_reset_stall_window(TriPiStreamStore *st);

// CRC32C utility (ARMv8 hardware CRC32C when available)
uint32_t tripi_crc32c(uint32_t crc, const void *data, size_t len);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif // TRIPI_STREAM_H
