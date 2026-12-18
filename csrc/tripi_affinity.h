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

#endif /* TRIPI_AFFINITY_H */
