/*
 * tripi_affinity.h - Shared Linux CPU affinity parsing and A520 recall-worker pinning.
 *
 * Used by tripi_recall.c and tripi_server.c for TRIPI_RECALL_CPUS handling.
 * Preserves unset/empty default (CPUs 2, 3, 4), "none"/"inherit" opt-out,
 * space/comma/tab separators, and stop-on-non-numeric parsing.
 */
#ifndef TRIPI_AFFINITY_H
#define TRIPI_AFFINITY_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#define TRIPI_AFFINITY_MAX_CPUS 1024

typedef struct {
    int     inherit;      /* 1 when spec is "none" or "inherit" */
    int     used_default; /* 1 when fallback default (CPUs 2, 3, 4) was applied */
    int     count;        /* number of distinct CPUs set in bits */
    uint8_t bits[(TRIPI_AFFINITY_MAX_CPUS + 7) / 8];
} TriPiAffinityMask;

static inline int tripi_affinity_mask_has(const TriPiAffinityMask *m, int cpu) {
    if (!m || cpu < 0 || cpu >= TRIPI_AFFINITY_MAX_CPUS) return 0;
    return (m->bits[cpu / 8] & (uint8_t)(1u << (cpu % 8))) != 0;
}

static inline void tripi_affinity_mask_set(TriPiAffinityMask *m, int cpu) {
    if (!m || cpu < 0 || cpu >= TRIPI_AFFINITY_MAX_CPUS) return;
    uint8_t bit = (uint8_t)(1u << (cpu % 8));
    if ((m->bits[cpu / 8] & bit) == 0) {
        m->bits[cpu / 8] |= bit;
        m->count++;
    }
}

/*
 * Parse a TRIPI_RECALL_CPUS specification into out, bounded by max_cpus
 * (clamped to [1, TRIPI_AFFINITY_MAX_CPUS]). Independent of host CPU count.
 */
static inline void tripi_affinity_parse_recall_cpus(const char *spec, int max_cpus,
                                                    TriPiAffinityMask *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (spec && (strcmp(spec, "none") == 0 || strcmp(spec, "inherit") == 0)) {
        out->inherit = 1;
        return;
    }
    int limit = (max_cpus > 0 && max_cpus <= TRIPI_AFFINITY_MAX_CPUS)
                ? max_cpus : TRIPI_AFFINITY_MAX_CPUS;
    int nset = 0;
    if (spec && spec[0]) {
        const char *p = spec;
        while (*p) {
            while (*p == ' ' || *p == ',' || *p == '\t') p++;
            if (!*p) break;
            char *endp = NULL;
            long v = strtol(p, &endp, 10);
            if (endp == p) break;
            if (v >= 0 && v < limit) {
                tripi_affinity_mask_set(out, (int)v);
                nset++;
            }
            p = endp;
        }
    }
    if (nset == 0) {
        static const int kDefaultCpus[3] = { 2, 3, 4 };
        out->used_default = 1;
        for (int i = 0; i < 3; i++) {
            if (kDefaultCpus[i] < limit) {
                tripi_affinity_mask_set(out, kDefaultCpus[i]);
            }
        }
    }
}

static inline void tripi_pin_recall_a520(void) {
#ifdef __linux__
    const char *e = getenv("TRIPI_RECALL_CPUS");
    TriPiAffinityMask mask;
    int limit = (CPU_SETSIZE < TRIPI_AFFINITY_MAX_CPUS) ? CPU_SETSIZE : TRIPI_AFFINITY_MAX_CPUS;
    tripi_affinity_parse_recall_cpus(e, limit, &mask);
    if (mask.inherit) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    for (int cpu = 0; cpu < limit; cpu++) {
        if (tripi_affinity_mask_has(&mask, cpu)) {
            CPU_SET(cpu, &cs);
        }
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
}

/* Decide whether a vision encoder caller thread should temporarily re-pin to cpu_ids[0].
 * Returns target CPU (>= 0) to pin to, or -1 if caller affinity is already safe.
 * Prevents:
 *   1. A720 worker collision (e.g. TRIPI_SCHED_PIN_CPU=caller on workers[0]):
 *      caller is pinned to or restricted onto a spinning worker core cpu_ids[1..nt-1].
 *   2. A520 little-core strand (e.g. HTTP worker pinned via tripi_pin_recall_a520):
 *      when big_little_valid != 0, caller is not exclusively on performance core cpu_ids[0]. */
static inline int tripi_vision_select_caller_pin_cpu(const int *cpu_ids, int nt,
                                                     const TriPiAffinityMask *caller_mask,
                                                     int big_little_valid) {
    if (!cpu_ids || nt <= 1 || !caller_mask || caller_mask->count <= 0) return -1;
    int slot0 = cpu_ids[0];
    if (slot0 < 0 || slot0 >= TRIPI_AFFINITY_MAX_CPUS) return -1;
    if (caller_mask->count == 1 && tripi_affinity_mask_has(caller_mask, slot0)) {
        return -1;
    }
    int hits_worker = 0;
    for (int i = 1; i < nt; i++) {
        int wc = cpu_ids[i];
        if (wc >= 0 && wc < TRIPI_AFFINITY_MAX_CPUS &&
            tripi_affinity_mask_has(caller_mask, wc)) {
            hits_worker = 1;
            break;
        }
    }
    if (hits_worker && (caller_mask->count == 1 || !tripi_affinity_mask_has(caller_mask, slot0))) {
        return slot0;
    }
    if (big_little_valid) {
        return slot0;
    }
    return -1;
}

#endif /* TRIPI_AFFINITY_H */
