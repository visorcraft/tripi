/*
 * tripi_arena.h - R8 Runtime / Batch Memory Arenas & Per-Worker Disjoint Scratch.
 *
 * Provides 64-byte aligned bump arenas with lifetime marks/rewinds for safe buffer aliasing,
 * per-worker disjoint scratch slices (zero false sharing, TSan-clean), hard memory budgets,
 * and accounting hooks into TriPiMemLedger without double counting.
 */
#ifndef TRIPI_ARENA_H
#define TRIPI_ARENA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_planner.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_ARENA_ALIGN 64u

typedef enum {
    TRIPI_ARENA_CAT_ANON_SCRATCH   = 0, /* -> ledger->host_anon_bytes */
    TRIPI_ARENA_CAT_SNAPSHOT       = 1, /* -> ledger->host_anon_bytes + transient_peak_bytes */
    TRIPI_ARENA_CAT_TRANSIENT_PEAK = 2, /* -> ledger->transient_peak_bytes */
    TRIPI_ARENA_CAT_VK_DEVICE      = 3, /* -> ledger->vk_device_bytes */
    TRIPI_ARENA_CAT_NPU_DMA        = 4, /* -> ledger->npu_dma_bytes */
} TriPiArenaCategory;

typedef struct {
    size_t             capacity_bytes; /* Fixed backing buffer capacity (rounded up to 64B) */
    size_t             budget_bytes;   /* Hard budget cap (0 = capacity_bytes) */
    TriPiArenaCategory category;       /* Ledger category for physical memory accounting */
    TriPiMemLedger    *ledger;         /* Optional ledger to update on create/alloc/destroy */
} TriPiArenaConfig;

typedef struct {
    size_t   capacity_bytes;
    size_t   budget_bytes;
    size_t   used_bytes;
    size_t   peak_bytes;
    uint64_t alloc_count;
    uint64_t reset_count;
    uint64_t budget_rejects;
} TriPiArenaStats;

typedef struct {
    size_t offset;
} TriPiArenaMark;

/* Descriptor for a pre-carved per-worker disjoint scratch block. */
typedef struct {
    uint8_t *base;
    size_t   stride_bytes; /* 64-byte aligned per-worker stride */
    int      n_workers;
} TriPiWorkerScratch;

typedef struct TriPiArena TriPiArena;

TriPiArena *tripi_arena_create(const TriPiArenaConfig *cfg);
void        tripi_arena_destroy(TriPiArena *arena);

/* 64-byte aligned bump allocation (zeroed if zero_init). Returns NULL if budget/capacity exceeded. */
void *tripi_arena_alloc(TriPiArena *arena, size_t nbytes, bool zero_init);

/* Lifetime mark & rewind for safe buffer-lifetime aliasing across sequential phases. */
TriPiArenaMark tripi_arena_mark(const TriPiArena *arena);
void           tripi_arena_rewind(TriPiArena *arena, TriPiArenaMark mark);
void           tripi_arena_reset(TriPiArena *arena);

/* Allocate one contiguous block split into n_workers cache-line-disjoint slices. */
int   tripi_arena_alloc_worker_scratch(TriPiArena *arena, int n_workers,
                                       size_t bytes_per_worker, bool zero_init,
                                       TriPiWorkerScratch *out);

/* Return the disjoint slice for worker tid in [0..ws->n_workers). Thread-safe for concurrent writes. */
static inline void *tripi_worker_scratch_ptr(const TriPiWorkerScratch *ws, int tid) {
    if (!ws || !ws->base || tid < 0 || tid >= ws->n_workers) return NULL;
    return ws->base + (size_t)tid * ws->stride_bytes;
}

void tripi_arena_get_stats(const TriPiArena *arena, TriPiArenaStats *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ARENA_H */
