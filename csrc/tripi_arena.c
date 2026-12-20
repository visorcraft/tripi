/*
 * tripi_arena.c - R8 Runtime / Batch Memory Arenas implementation.
 */
#define _GNU_SOURCE
#include "tripi_arena.h"

#include <stdlib.h>
#include <string.h>

static inline size_t arena_align64(size_t n) {
    if (n == 0) return TRIPI_ARENA_ALIGN;
    size_t r = (n + (TRIPI_ARENA_ALIGN - 1u)) & ~(size_t)(TRIPI_ARENA_ALIGN - 1u);
    return (r < n) ? 0u : r; /* 0 signals size_t overflow */
}

struct TriPiArena {
    uint8_t           *base;
    size_t             capacity_bytes;
    size_t             budget_bytes;
    size_t             used_bytes;
    size_t             peak_bytes;
    uint64_t           alloc_count;
    uint64_t           reset_count;
    uint64_t           budget_rejects;
    TriPiArenaCategory category;
    TriPiMemLedger    *ledger;
    uint64_t           ledger_charged;
    uint64_t           ledger_peak_charged;
};

static void arena_ledger_add(TriPiMemLedger *l, TriPiArenaCategory cat, uint64_t bytes) {
    if (!l || bytes == 0) return;
    switch (cat) {
        case TRIPI_ARENA_CAT_ANON_SCRATCH:
            l->host_anon_bytes += bytes;
            break;
        case TRIPI_ARENA_CAT_SNAPSHOT:
            l->host_anon_bytes += bytes;
            break;
        case TRIPI_ARENA_CAT_TRANSIENT_PEAK:
            break;
        case TRIPI_ARENA_CAT_VK_DEVICE:
            l->vk_device_bytes += bytes;
            break;
        case TRIPI_ARENA_CAT_NPU_DMA:
            l->npu_dma_bytes += bytes;
            break;
    }
}

static void arena_ledger_sub(TriPiMemLedger *l, TriPiArenaCategory cat, uint64_t bytes) {
    if (!l || bytes == 0) return;
    switch (cat) {
        case TRIPI_ARENA_CAT_ANON_SCRATCH:
        case TRIPI_ARENA_CAT_SNAPSHOT:
            l->host_anon_bytes = (l->host_anon_bytes >= bytes) ? (l->host_anon_bytes - bytes) : 0u;
            break;
        case TRIPI_ARENA_CAT_TRANSIENT_PEAK:
            break;
        case TRIPI_ARENA_CAT_VK_DEVICE:
            l->vk_device_bytes = (l->vk_device_bytes >= bytes) ? (l->vk_device_bytes - bytes) : 0u;
            break;
        case TRIPI_ARENA_CAT_NPU_DMA:
            l->npu_dma_bytes = (l->npu_dma_bytes >= bytes) ? (l->npu_dma_bytes - bytes) : 0u;
            break;
    }
}

TriPiArena *tripi_arena_create(const TriPiArenaConfig *cfg) {
    if (!cfg || cfg->capacity_bytes == 0) return NULL;
    size_t cap = arena_align64(cfg->capacity_bytes);
    if (cap == 0) return NULL;
    size_t budget = (cfg->budget_bytes > 0) ? cfg->budget_bytes : cap;
    if (budget > cap) budget = cap;

    TriPiArena *a = (TriPiArena *)calloc(1, sizeof(TriPiArena));
    if (!a) return NULL;
    void *mem = NULL;
    if (posix_memalign(&mem, TRIPI_ARENA_ALIGN, cap) != 0 || !mem) {
        free(a);
        return NULL;
    }
    a->base           = (uint8_t *)mem;
    a->capacity_bytes = cap;
    a->budget_bytes   = budget;
    a->category       = cfg->category;
    a->ledger         = cfg->ledger;
    if (a->ledger) {
        arena_ledger_add(a->ledger, a->category, (uint64_t)cap);
        a->ledger_charged = (uint64_t)cap;
    }
    return a;
}

void tripi_arena_destroy(TriPiArena *arena) {
    if (!arena) return;
    if (arena->ledger) {
        arena_ledger_sub(arena->ledger, arena->category, arena->ledger_charged);
        if ((arena->category == TRIPI_ARENA_CAT_TRANSIENT_PEAK ||
             arena->category == TRIPI_ARENA_CAT_SNAPSHOT) &&
            arena->ledger_peak_charged > 0) {
            if (arena->ledger->transient_peak_bytes >= arena->ledger_peak_charged) {
                arena->ledger->transient_peak_bytes -= arena->ledger_peak_charged;
            } else {
                arena->ledger->transient_peak_bytes = 0;
            }
        }
    }
    free(arena->base);
    free(arena);
}

void *tripi_arena_alloc(TriPiArena *arena, size_t nbytes, bool zero_init) {
    if (!arena) return NULL;
    size_t sz = arena_align64(nbytes);
    if (sz == 0 || sz > arena->budget_bytes || arena->used_bytes > arena->budget_bytes - sz) {
        arena->budget_rejects++;
        return NULL;
    }
    void *ptr = arena->base + arena->used_bytes;
    arena->used_bytes += sz;
    arena->alloc_count++;
    if (arena->used_bytes > arena->peak_bytes) {
        size_t delta = arena->used_bytes - arena->peak_bytes;
        arena->peak_bytes = arena->used_bytes;
        if (arena->ledger &&
            (arena->category == TRIPI_ARENA_CAT_TRANSIENT_PEAK ||
             arena->category == TRIPI_ARENA_CAT_SNAPSHOT)) {
            arena->ledger->transient_peak_bytes += (uint64_t)delta;
            arena->ledger_peak_charged          += (uint64_t)delta;
        }
    }
    if (zero_init) memset(ptr, 0, sz);
    return ptr;
}

TriPiArenaMark tripi_arena_mark(const TriPiArena *arena) {
    TriPiArenaMark m = { arena ? arena->used_bytes : 0u };
    return m;
}

void tripi_arena_rewind(TriPiArena *arena, TriPiArenaMark mark) {
    if (!arena) return;
    if (mark.offset <= arena->used_bytes) {
        arena->used_bytes = mark.offset;
    }
}

void tripi_arena_reset(TriPiArena *arena) {
    if (!arena) return;
    arena->used_bytes = 0u;
    arena->reset_count++;
}

int tripi_arena_alloc_worker_scratch(TriPiArena *arena, int n_workers,
                                     size_t bytes_per_worker, bool zero_init,
                                     TriPiWorkerScratch *out) {
    if (!arena || n_workers <= 0 || !out) return -1;
    memset(out, 0, sizeof(*out));
    size_t stride = arena_align64(bytes_per_worker);
    if (stride == 0) return -1;
    if ((size_t)n_workers > SIZE_MAX / stride) {
        arena->budget_rejects++;
        return -1;
    }
    size_t total = (size_t)n_workers * stride;
    uint8_t *p = (uint8_t *)tripi_arena_alloc(arena, total, zero_init);
    if (!p) return -1;
    out->base         = p;
    out->stride_bytes = stride;
    out->n_workers    = n_workers;
    return 0;
}

void tripi_arena_get_stats(const TriPiArena *arena, TriPiArenaStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!arena) return;
    out->capacity_bytes = arena->capacity_bytes;
    out->budget_bytes   = arena->budget_bytes;
    out->used_bytes     = arena->used_bytes;
    out->peak_bytes     = arena->peak_bytes;
    out->alloc_count    = arena->alloc_count;
    out->reset_count    = arena->reset_count;
    out->budget_rejects = arena->budget_rejects;
}
