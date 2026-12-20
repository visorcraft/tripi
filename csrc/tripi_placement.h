/*
 * tripi_placement.h - W2 Placement Autotune: Static Policy Table, Bounded Probe & Versioned Cache.
 *
 * Explicit candidate space: {NPU on/off} x {GPU head fraction} x {7 vs 8 threads} per phase.
 * Persists only validated winners in a separate versioned placement cache (never in weight-pack cache).
 */
#ifndef TRIPI_PLACEMENT_H
#define TRIPI_PLACEMENT_H

#include "tripi_planner.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_PLACEMENT_CACHE_VERSION 2u
#define TRIPI_PLACEMENT_MAX_CANDS     8

/* Explicit probe callback outcomes */
enum {
    TRIPI_PROBE_OK   =  0, /* valid measurement written to *out_ms */
    TRIPI_PROBE_SKIP =  1, /* candidate unsupported at runtime; skip cleanly */
    TRIPI_PROBE_ERR  = -1, /* runtime/backend failure during probe */
};

/* Per-phase validity bits persisted in v2 placement cache */
#define TRIPI_PLACE_PHASE_PREFILL_BIT (1u << 0)
#define TRIPI_PLACE_PHASE_DECODE_BIT  (1u << 1)
#define TRIPI_PLACE_PHASE_VERIFY_BIT  (1u << 2)

typedef enum {
    TRIPI_PLACE_MODE_OFF    = 0, /* legacy static heuristics only */
    TRIPI_PLACE_MODE_STATIC = 1, /* static A/B-derived policy table only (no device probe) */
    TRIPI_PLACE_MODE_AUTO   = 2, /* cache -> static table + planner prior -> bounded probe -> CPU fallback */
} TriPiPlacementMode;

typedef enum {
    TRIPI_WFMT_ANY  = 0,
    TRIPI_WFMT_Q4   = 1, /* Q4_K_M / Q4_0 / Q4T */
    TRIPI_WFMT_SUB4 = 2, /* ternary / PQ2 / IQ1 / IQ2 / Q2 */
    TRIPI_WFMT_Q8   = 3, /* Q8_0 */
} TriPiWeightFmt;

typedef struct {
    bool  use_npu;
    float gpu_head_frac; /* 0.0 = CPU head; (0..0.5] = Mali GPU head split */
    int   n_threads;     /* 7 or 8 Cortex-A720 threads */
} TriPiPlacementCandidate;

typedef struct {
    char model_fp[65];          /* GGUF model fingerprint */
    char pack_fp[65];           /* NPU/graph pack fingerprint (or "none") */
    char engine_build[64];      /* TriPi version / build tag */
    char driver_ver[64];        /* /dev/aipu + PanVK driver fingerprint */
    char topology_clock_fp[64]; /* CPU topology + max freq fingerprint */
} TriPiPlacementFingerprint;

typedef struct {
    TriPiPlacementCandidate prefill;
    TriPiPlacementCandidate decode_m1;
    TriPiPlacementCandidate verify;
    double                  prefill_cpu_ms;
    double                  prefill_win_ms;
    double                  decode_cpu_ms;
    double                  decode_win_ms;
    double                  verify_cpu_ms;
    double                  verify_win_ms;
    bool                    from_cache;
    bool                    probed;
    bool                    prefill_static_known;
    bool                    decode_static_known;
    bool                    verify_static_known;
    bool                    prefill_probed;
    bool                    decode_probed;
    uint32_t                probed_phase_mask;
    bool                    fell_back_to_cpu_prefill;
    bool                    fell_back_to_cpu_decode;
    char                    source[32]; /* "static", "probe", "cache", "fallback-cpu", "forced" */
} TriPiPlacementDecision;

/* Probe callback executed by bounded autotuner.
 * Must restore KV/recurrent/RNG/prefix state after measuring one phase step and write elapsed ms to *out_ms.
 * Returns 0 on success, non-zero if candidate is unsupported or failed. */
typedef int (*TriPiPlacementProbeFn)(
    TriPiExecPhase phase,
    const TriPiPlacementCandidate *cand,
    double *out_ms,
    void *ctx
);

/* Parse TRIPI_PLACEMENT_POLICY env ("auto" | "static" | "off"). Default: AUTO. */
TriPiPlacementMode tripi_placement_resolve_mode(void);

/* True when TRIPI_PLACEMENT_AUTOTUNE is 1/true/on. Runtime probe is opt-in. */
bool tripi_placement_autotune_requested(void);

/* Map GGUF tensor ggml_type to coarse TriPiWeightFmt. */
TriPiWeightFmt tripi_placement_classify_ggml_type(int ggml_type, bool is_npu_tern);

/* Build current host/engine/driver/topology fingerprint for cache keying. */
void tripi_placement_build_fingerprint(
    const char *model_fp,
    const char *pack_fp,
    const char *engine_build,
    const char *driver_ver,
    TriPiPlacementFingerprint *out
);

/* Compute deterministic 64-bit composite key from a fingerprint. */
uint64_t tripi_placement_fingerprint_hash(const TriPiPlacementFingerprint *fp);

/* Lookup static per-(arch, weight_fmt, nl, phase) policy table derived from 3-way A/Bs.
 * Returns true if an explicit table entry matched; false if default conservative policy was returned. */
bool tripi_placement_static_lookup(
    const char *arch,
    TriPiWeightFmt wfmt,
    int nl,
    bool has_npu_pack,
    bool has_gpu_head,
    TriPiExecPhase phase,
    TriPiPlacementCandidate *out
);

/* Populate candidate set for a phase using static policy + calibrated planner prior.
 * Candidate 0 is ALWAYS the plain-CPU baseline ({use_npu=false, gpu_head_frac=0.0f, n_threads=8}).
 * Returns number of candidates written (1..max_cands). */
int tripi_placement_build_candidates(
    const char *arch,
    TriPiWeightFmt wfmt,
    int nl,
    bool has_npu_pack,
    bool has_gpu_head,
    const TriPiBwProfile *bw_prof,
    double cpu_ffn_bytes,
    double npu_ffn_bytes,
    double bundle_npu_frac,
    float rec_gpu_head_frac,
    TriPiExecPhase phase,
    TriPiPlacementCandidate *out_cands,
    int max_cands
);

/* Run bounded probe for one phase within budget_ms.
 * - If est_step_ms * n_cands > budget_ms (or probe_fn == NULL), skips probe and returns static winner.
 * - Otherwise measures CPU baseline first, then remaining candidates until budget_ms is exhausted.
 * - Selects an accelerated candidate ONLY if it beats CPU baseline by > min_gain_pct (default 2.0%).
 * - Otherwise falls back to plain-CPU baseline and sets *out_fell_back = true. */
int tripi_placement_probe_phase(
    TriPiExecPhase phase,
    const TriPiPlacementCandidate *cands,
    int n_cands,
    double est_step_ms,
    double budget_ms,
    double min_gain_pct,
    TriPiPlacementProbeFn probe_fn,
    void *ctx,
    TriPiPlacementCandidate *out_winner,
    double *out_cpu_ms,
    double *out_win_ms,
    bool *out_probed,
    bool *out_fell_back
);

/* Separate versioned placement cache (never shares files or dir with weight-pack cache).
 * cache_dir == NULL uses $TRIPI_PLACEMENT_CACHE_DIR or $HOME/.cache/tripi/placement.
 * Returns 0 on valid cache hit, -1 on miss / version mismatch / corrupt entry. */
int tripi_placement_cache_load(
    const char *cache_dir,
    const TriPiPlacementFingerprint *fp,
    TriPiPlacementDecision *out
);

/* Atomically persist validated placement decision (tmp + fsync + rename).
 * Returns 0 on success, -1 on error. */
int tripi_placement_cache_save(
    const char *cache_dir,
    const TriPiPlacementFingerprint *fp,
    const TriPiPlacementDecision *dec
);

/* Resolve a placement decision: cache, optional runtime probe, then static table.
 * probe_fn may be NULL. When autotune is requested and the cache misses, a non-NULL
 * probe_fn runs bounded probes and the winner is saved. source is "cache", "probe",
 * "static", or "fallback-cpu". Returns 0 on success. */
int tripi_placement_select(
    const char *arch,
    TriPiWeightFmt wfmt,
    int nl,
    bool has_npu_pack,
    bool has_gpu_head,
    const TriPiBwProfile *bw_prof,
    double cpu_ffn_bytes,
    double npu_ffn_bytes,
    double bundle_npu_frac,
    float rec_gpu_head_frac,
    const TriPiPlacementFingerprint *fp,
    const char *cache_dir,
    int autotune,
    double est_step_ms,
    double budget_ms,
    TriPiPlacementProbeFn probe_fn,
    void *probe_ctx,
    TriPiPlacementDecision *out
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PLACEMENT_H */
