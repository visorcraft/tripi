/*
 * tripi_placement.c - W2 Placement Autotune: Static Policy Table, Bounded Probe & Versioned Cache.
 */
#define _GNU_SOURCE

#include "tripi_placement.h"
#include "tripi_io.h"
#include "tripi_paths.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define TPLC_MAGIC "TPLC0001"

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t payload_bytes;
    uint64_t fp_hash;
    uint32_t crc32;
    uint32_t reserved;
} TplcHeader;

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
    uint8_t                 fell_back_prefill;
    uint8_t                 fell_back_decode;
    uint8_t                 pad[2];
    uint32_t                probed_phase_mask;
} TplcPayload;

static double tplc_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static bool cand_valid(const TriPiPlacementCandidate *c) {
    if (!c) return false;
    if (c->n_threads < 1 || c->n_threads > 64) return false;
    if (!isfinite(c->gpu_head_frac) || c->gpu_head_frac < 0.0f || c->gpu_head_frac > 0.50f) return false;
    return true;
}

_Static_assert(sizeof(TplcHeader) == 32, "TplcHeader size mismatch");

static uint32_t tplc_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void copy_str_trunc(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

TriPiPlacementMode tripi_placement_resolve_mode(void) {
    const char *env = getenv("TRIPI_PLACEMENT_POLICY");
    if (!env || !env[0]) return TRIPI_PLACE_MODE_AUTO;
    if (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "OFF") == 0) {
        return TRIPI_PLACE_MODE_OFF;
    }
    if (strcmp(env, "static") == 0 || strcmp(env, "STATIC") == 0) {
        return TRIPI_PLACE_MODE_STATIC;
    }
    return TRIPI_PLACE_MODE_AUTO;
}

bool tripi_placement_autotune_requested(void) {
    const char *env = getenv("TRIPI_PLACEMENT_AUTOTUNE");
    if (!env || !env[0]) return false;
    return (strcmp(env, "1") == 0 || strcmp(env, "true") == 0 || strcmp(env, "on") == 0);
}

TriPiWeightFmt tripi_placement_classify_ggml_type(int ggml_type, bool is_npu_tern) {
    if (is_npu_tern) return TRIPI_WFMT_SUB4;
    /* Q2_K=10, IQ2_XXS=16, IQ2_XS=17, IQ1_S=19, IQ2_S=22, IQ1_M=29, TQ1_0=34, TQ2_0=35, PQ2_0=42/142 */
    if (ggml_type == 10 || ggml_type == 16 || ggml_type == 17 || ggml_type == 19 ||
        ggml_type == 22 || ggml_type == 29 || ggml_type == 34 || ggml_type == 35 ||
        ggml_type == 42 || ggml_type == 142) {
        return TRIPI_WFMT_SUB4;
    }
    if (ggml_type == 8 /* Q8_0 */) return TRIPI_WFMT_Q8;
    return TRIPI_WFMT_Q4;
}

static void read_topology_clock_fp(char *out, size_t cap) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;
    long max_khz = 0;
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "r");
    if (f) {
        if (fscanf(f, "%ld", &max_khz) != 1) max_khz = 0;
        fclose(f);
    }
    long max_khz_big = 0;
    f = fopen("/sys/devices/system/cpu/cpu8/cpufreq/cpuinfo_max_freq", "r");
    if (f) {
        if (fscanf(f, "%ld", &max_khz_big) != 1) max_khz_big = 0;
        fclose(f);
    }
    snprintf(out, cap, "cpu%ld_f0_%ld_f8_%ld", ncpu, max_khz, max_khz_big);
}

void tripi_placement_build_fingerprint(
    const char *model_fp,
    const char *pack_fp,
    const char *engine_build,
    const char *driver_ver,
    TriPiPlacementFingerprint *out
) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    copy_str_trunc(out->model_fp,     sizeof(out->model_fp),     (model_fp && model_fp[0]) ? model_fp : "unknown-model");
    copy_str_trunc(out->pack_fp,      sizeof(out->pack_fp),      (pack_fp && pack_fp[0]) ? pack_fp : "none");
    copy_str_trunc(out->engine_build, sizeof(out->engine_build), (engine_build && engine_build[0]) ? engine_build : "tripi-dev");
    copy_str_trunc(out->driver_ver,   sizeof(out->driver_ver),   (driver_ver && driver_ver[0]) ? driver_ver : "aipu-panvk-default");
    read_topology_clock_fp(out->topology_clock_fp, sizeof(out->topology_clock_fp));
}

uint64_t tripi_placement_fingerprint_hash(const TriPiPlacementFingerprint *fp) {
    if (!fp) return 0;
    uint64_t h = 14695981039346656037ULL;
    const char sep = '|';
    h = fnv1a_update(h, fp->model_fp, strlen(fp->model_fp));
    h = fnv1a_update(h, &sep, 1);
    h = fnv1a_update(h, fp->pack_fp, strlen(fp->pack_fp));
    h = fnv1a_update(h, &sep, 1);
    h = fnv1a_update(h, fp->engine_build, strlen(fp->engine_build));
    h = fnv1a_update(h, &sep, 1);
    h = fnv1a_update(h, fp->driver_ver, strlen(fp->driver_ver));
    h = fnv1a_update(h, &sep, 1);
    h = fnv1a_update(h, fp->topology_clock_fp, strlen(fp->topology_clock_fp));
    return h;
}

/* Static per-(arch, weight_fmt, phase) policy table derived from scoreboard + 3-way A/Bs.
 * Each entry specifies {arch, wfmt (ANY=wildcard), min_nl, phase, use_npu, gpu_head_frac, n_threads}. */
typedef struct {
    const char     *arch;
    TriPiWeightFmt  wfmt;
    int             min_nl;
    TriPiExecPhase  phase;
    bool            use_npu;
    float           gpu_head_frac;
    int             n_threads;
} StaticPolicyRow;

static const StaticPolicyRow kStaticPolicyTable[] = {
    /* ZAYA1.5-8B: NPU prefill loses -36.2% and GPU head loses -7.8% vs CPU; default CPU-only */
    { "zaya1",        TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, false, 0.00f, 8 },
    { "zaya1",        TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  false, 0.00f, 8 },
    { "zaya1",        TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  false, 0.00f, 8 },

    /* Qwen4-35B-RCO: NPU prefill loses -5.0% and decode is neutral (-0.2%); keep prefill & decode on CPU */
    { "qwen4exp",     TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, false, 0.00f, 8 },
    { "qwen4exp",     TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  false, 0.00f, 8 },
    { "qwen4exp",     TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  false, 0.00f, 8 },

    /* Qwen3.5-35B-A3B MoE: NPU prefill +1.1% (within noise), decode -1.7%; CPU baseline safe */
    { "qwen35moe",    TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, true,  0.00f, 8 },
    { "qwen35moe",    TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  false, 0.00f, 8 },
    { "qwen35moe",    TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  true,  0.00f, 8 },

    /* MiniCPM5-15B MoE: NPU prefill +21.4%, decode +0.1% */
    { "minicpm5_moe", TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, true,  0.00f, 8 },
    { "minicpm5_moe", TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  false, 0.00f, 8 },
    { "minicpm5_moe", TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  true,  0.00f, 8 },

    /* Nanbeige4.3-3B: NPU prefill +33.9%, accel decode -7.0% -> NPU prefill ON, decode CPU 8t */
    { "nanbeige",     TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, true,  0.00f, 7 },
    { "nanbeige",     TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  false, 0.00f, 8 },
    { "nanbeige",     TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  true,  0.00f, 7 },

    /* Muse-Glimmer / SuperMuse (30B 52L): NPU prefill +55..57%; keep NPU+GPU at M=1 decode
     * (matching legacy_m1_cpu=false) so NPU-owned FFN weights are not faulted +6 GiB into RAM */
    { "muse-glimmer", TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, true,  0.25f, 7 },
    { "muse-glimmer", TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  true,  0.25f, 7 },
    { "muse-glimmer", TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  true,  0.25f, 7 },

    /* Gemma-4 / Gemma-3n (E2B 35L, Nemotron-3.5-Bolt-E4B 42L, etc.): NPU prefill + decode + verify ON */
    { "gemma4",       TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, true,  0.25f, 7 },
    { "gemma4",       TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  true,  0.25f, 7 },
    { "gemma4",       TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  true,  0.25f, 7 },
    { "gemma3n",      TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, true,  0.25f, 7 },
    { "gemma3n",      TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  true,  0.25f, 7 },
    { "gemma3n",      TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  true,  0.25f, 7 },

    /* Quokka-40B (nl >= 80): must stay NPU at M=1 to avoid faulting GGUF pages on 32 GB boards (+8.4% decode) */
    { "quokka",       TRIPI_WFMT_ANY, 80,  TRIPI_PHASE_PREFILL, true,  0.35f, 7 },
    { "quokka",       TRIPI_WFMT_ANY, 80,  TRIPI_PHASE_DECODE,  true,  0.35f, 7 },
    { "quokka",       TRIPI_WFMT_ANY, 80,  TRIPI_PHASE_VERIFY,  true,  0.35f, 7 },
    /* Quokka (<80L): NPU prefill + verify ON, decode CPU 8t */
    { "quokka",       TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, true,  0.25f, 7 },
    { "quokka",       TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  false, 0.00f, 8 },
    { "quokka",       TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  true,  0.25f, 7 },

    /* Qwen3-MoE (e.g. 30B-A3B 48L): explicit CPU+GPU preference per docs/BENCHMARKS.md:470 */
    { "qwen3moe",     TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, false, 0.25f, 8 },
    { "qwen3moe",     TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  false, 0.25f, 8 },
    { "qwen3moe",     TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  false, 0.25f, 8 },

    /* Nemotron-H MoE (Cascade-3-30B-A3B): SDOT CPU + Mali-G720 0.25 GPU head (+52% decode, bit-exact vs SDOT CPU) */
    { "nemotron_h_moe", TRIPI_WFMT_ANY, 0, TRIPI_PHASE_PREFILL, false, 0.25f, 8 },
    { "nemotron_h_moe", TRIPI_WFMT_ANY, 0, TRIPI_PHASE_DECODE,  false, 0.25f, 8 },
    { "nemotron_h_moe", TRIPI_WFMT_ANY, 0, TRIPI_PHASE_VERIFY,  false, 0.25f, 8 },

    /* Qwen3.5 / Dense-27B ternary & sub-4-bit (Bonsai, Loyal): NPU prefill +44%, M=1 CPU 8t */
    { "qwen35",       TRIPI_WFMT_SUB4, 0,  TRIPI_PHASE_PREFILL, true,  0.00f, 7 },
    { "qwen35",       TRIPI_WFMT_SUB4, 0,  TRIPI_PHASE_DECODE,  false, 0.00f, 8 },
    { "qwen35",       TRIPI_WFMT_SUB4, 0,  TRIPI_PHASE_VERIFY,  true,  0.00f, 7 },

    /* Qwen3.5 / Dense-27B Q4 (Qwen3.8, Sabi, SmolSwarm): NPU prefill +45..65%, GPU head 0.25 */
    { "qwen35",       TRIPI_WFMT_Q4,  80,  TRIPI_PHASE_PREFILL, true,  0.25f, 7 },
    { "qwen35",       TRIPI_WFMT_Q4,  80,  TRIPI_PHASE_DECODE,  true,  0.25f, 7 },
    { "qwen35",       TRIPI_WFMT_Q4,  80,  TRIPI_PHASE_VERIFY,  true,  0.25f, 7 },
    { "qwen35",       TRIPI_WFMT_Q4,   0,  TRIPI_PHASE_PREFILL, true,  0.25f, 7 },
    { "qwen35",       TRIPI_WFMT_Q4,   0,  TRIPI_PHASE_DECODE,  true,  0.25f, 7 },
    { "qwen35",       TRIPI_WFMT_Q4,   0,  TRIPI_PHASE_VERIFY,  true,  0.25f, 7 },

    /* Qwen3.5 Q8_0 (Finding #3): NPU prefill + verify ON; decode NPU for >=80L, CPU 8t for <80L */
    { "qwen35",       TRIPI_WFMT_Q8,  80,  TRIPI_PHASE_PREFILL, true,  0.25f, 7 },
    { "qwen35",       TRIPI_WFMT_Q8,  80,  TRIPI_PHASE_DECODE,  true,  0.25f, 7 },
    { "qwen35",       TRIPI_WFMT_Q8,  80,  TRIPI_PHASE_VERIFY,  true,  0.25f, 7 },
    { "qwen35",       TRIPI_WFMT_Q8,   0,  TRIPI_PHASE_PREFILL, true,  0.25f, 7 },
    { "qwen35",       TRIPI_WFMT_Q8,   0,  TRIPI_PHASE_DECODE,  false, 0.00f, 8 },
    { "qwen35",       TRIPI_WFMT_Q8,   0,  TRIPI_PHASE_VERIFY,  true,  0.25f, 7 },

    /* FLUNG-8B: NPU prefill +3.7%, decode +3.8% */
    { "flung",        TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_PREFILL, true,  0.00f, 8 },
    { "flung",        TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_DECODE,  true,  0.00f, 8 },
    { "flung",        TRIPI_WFMT_ANY,  0,  TRIPI_PHASE_VERIFY,  true,  0.00f, 8 },
};

bool tripi_placement_static_lookup(
    const char *arch,
    TriPiWeightFmt wfmt,
    int nl,
    bool has_npu_pack,
    bool has_gpu_head,
    TriPiExecPhase phase,
    TriPiPlacementCandidate *out
) {
    if (!out) return false;
    /* Conservative default: plain CPU 8 threads */
    out->use_npu       = false;
    out->gpu_head_frac = 0.0f;
    out->n_threads     = 8;

    if (!arch || !arch[0]) return false;

    const size_t n = sizeof(kStaticPolicyTable) / sizeof(kStaticPolicyTable[0]);
    for (size_t i = 0; i < n; i++) {
        const StaticPolicyRow *r = &kStaticPolicyTable[i];
        if (strcmp(r->arch, arch) != 0) continue;
        if (r->wfmt != TRIPI_WFMT_ANY && r->wfmt != wfmt) continue;
        if (nl < r->min_nl) continue;
        if (r->phase != phase) continue;

        out->use_npu       = has_npu_pack ? r->use_npu : false;
        out->gpu_head_frac = has_gpu_head ? r->gpu_head_frac : 0.0f;
        out->n_threads     = out->use_npu ? r->n_threads : 8;
        return true;
    }

    /* Deep models (>= 80 layers) stay on NPU when packed to avoid faulting GGUF pages into 32 GB RAM */
    if (nl >= 80 && has_npu_pack) {
        out->use_npu       = true;
        out->gpu_head_frac = has_gpu_head ? 0.25f : 0.0f;
        out->n_threads     = 7;
    }
    return false;
}

static bool cand_equal(const TriPiPlacementCandidate *a, const TriPiPlacementCandidate *b) {
    return a->use_npu == b->use_npu &&
           a->n_threads == b->n_threads &&
           fabsf(a->gpu_head_frac - b->gpu_head_frac) < 0.01f;
}

static void push_unique_cand(TriPiPlacementCandidate *arr, int *n, int max_cands, TriPiPlacementCandidate c) {
    if (*n >= max_cands) return;
    for (int i = 0; i < *n; i++) {
        if (cand_equal(&arr[i], &c)) return;
    }
    arr[(*n)++] = c;
}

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
) {
    if (!out_cands || max_cands <= 0) return 0;
    int n = 0;

    /* Candidate 0 is ALWAYS the plain-CPU 8-thread baseline */
    TriPiPlacementCandidate cpu_base = { false, 0.0f, 8 };
    push_unique_cand(out_cands, &n, max_cands, cpu_base);

    /* Static policy table prior */
    TriPiPlacementCandidate stat_c;
    if (tripi_placement_static_lookup(arch, wfmt, nl, has_npu_pack, has_gpu_head, phase, &stat_c)) {
        push_unique_cand(out_cands, &n, max_cands, stat_c);
    }

    /* Plain-CPU 7-thread alternative so CPU threading is genuinely compared */
    TriPiPlacementCandidate cpu_7 = { false, 0.0f, 7 };
    push_unique_cand(out_cands, &n, max_cands, cpu_7);

    float gfrac = (rec_gpu_head_frac > 0.01f && rec_gpu_head_frac <= 0.50f) ? rec_gpu_head_frac : 0.25f;

    /* 3-way attribution candidate decomposition:
     * (1) GPU-head-only (CPU + Mali head, 8 and 7 threads)
     * (2) NPU-only (7 threads)
     * (3) Both (NPU + GPU head, 7 threads) */
    if (has_gpu_head) {
        TriPiPlacementCandidate gpu_only8 = { false, gfrac, 8 };
        push_unique_cand(out_cands, &n, max_cands, gpu_only8);
        TriPiPlacementCandidate gpu_only7 = { false, gfrac, 7 };
        push_unique_cand(out_cands, &n, max_cands, gpu_only7);
    }
    if (has_npu_pack) {
        bool prior_npu = true;
        if (phase == TRIPI_PHASE_DECODE && bw_prof && bw_prof->calibrated_cix_p1 &&
            cpu_ffn_bytes > 0.0 && npu_ffn_bytes > 0.0) {
            /* Use calibrated planner as prior (never an oracle) */
            prior_npu = tripi_planner_recommend_npu_m1(bw_prof, cpu_ffn_bytes, npu_ffn_bytes, bundle_npu_frac, 0.85);
        }
        if (prior_npu || nl >= 80 || phase != TRIPI_PHASE_DECODE) {
            TriPiPlacementCandidate npu_only7 = { true, 0.0f, 7 };
            push_unique_cand(out_cands, &n, max_cands, npu_only7);
            if (has_gpu_head) {
                TriPiPlacementCandidate both7 = { true, gfrac, 7 };
                push_unique_cand(out_cands, &n, max_cands, both7);
            }
        }
    }
    return n;
}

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
) {
    if (!cands || n_cands <= 0 || !out_winner) return -1;
    if (out_cpu_ms)    *out_cpu_ms = 0.0;
    if (out_win_ms)    *out_win_ms = 0.0;
    if (out_probed)    *out_probed = false;
    if (out_fell_back) *out_fell_back = false;

    if (budget_ms <= 0.0) budget_ms = 2500.0;
    if (min_gain_pct < 0.0) min_gain_pct = 2.0;

    /* Never read uninitialized *out_winner; callers preserve their own prior on out_probed == false. */
    TriPiPlacementCandidate prior = (n_cands > 1) ? cands[1] : cands[0];

    /* Skip device probe if no callback, only 1 candidate, or estimated cost exceeds budget */
    if (!probe_fn || n_cands == 1 || (est_step_ms > 0.0 && est_step_ms * 2.0 > budget_ms)) {
        *out_winner = prior;
        return 0;
    }

    double t_start = tplc_now_ms();
    double cpu_ms = 0.0;
    int base_rc = probe_fn(phase, &cands[0], &cpu_ms, ctx);
    if (base_rc != TRIPI_PROBE_OK || !isfinite(cpu_ms) || cpu_ms <= 0.0) {
        /* Baseline probe unsupported or failed: preserve prior safely */
        *out_winner = prior;
        return (base_rc == TRIPI_PROBE_SKIP) ? 0 : -1;
    }

    double spent_ms = cpu_ms;
    int best_idx = 0;
    double best_ms = cpu_ms;
    bool probed_any_alt = false;

    for (int i = 1; i < n_cands; i++) {
        double wall_elapsed = tplc_now_ms() - t_start;
        double used_ms = (wall_elapsed > spent_ms) ? wall_elapsed : spent_ms;
        if (used_ms + (est_step_ms > 0.0 ? est_step_ms : cpu_ms) > budget_ms) {
            break; /* respect strict time budget */
        }
        double ms = 0.0;
        int rc = probe_fn(phase, &cands[i], &ms, ctx);
        if (rc == TRIPI_PROBE_OK && isfinite(ms) && ms > 0.0) {
            spent_ms += ms;
            probed_any_alt = true;
            if (ms < best_ms) {
                best_ms = ms;
                best_idx = i;
            }
        }
    }

    /* A baseline-only measurement is NOT a valid comparison: do not claim probed! */
    if (!probed_any_alt) {
        *out_winner = prior;
        if (out_cpu_ms)    *out_cpu_ms = cpu_ms;
        if (out_win_ms)    *out_win_ms = 0.0;
        if (out_probed)    *out_probed = false;
        if (out_fell_back) *out_fell_back = false;
        return 0;
    }

    /* Require alternative candidate to beat plain-CPU beyond noise band (min_gain_pct) */
    double gain_pct = (cpu_ms > 0.0) ? ((cpu_ms - best_ms) / cpu_ms) * 100.0 : 0.0;
    bool fell_back = false;
    if (best_idx > 0 && gain_pct <= min_gain_pct) {
        best_idx  = 0;
        best_ms   = cpu_ms;
        fell_back = true;
    } else if (best_idx == 0) {
        fell_back = true;
    }

    *out_winner = cands[best_idx];
    if (out_cpu_ms)    *out_cpu_ms = cpu_ms;
    if (out_win_ms)    *out_win_ms = best_ms;
    if (out_probed)    *out_probed = true;
    if (out_fell_back) *out_fell_back = fell_back;
    return 0;
}

static int mkdir_p_place(const char *path) {
    char tmp[1024];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int resolve_placement_cache_path(
    const char *cache_dir,
    const TriPiPlacementFingerprint *fp,
    char *out,
    size_t cap,
    bool create_dir
) {
    if (!fp || !out || cap == 0) return -1;
    char dir[768];
    if (cache_dir && cache_dir[0]) {
        copy_str_trunc(dir, sizeof(dir), cache_dir);
    } else {
        const char *env = getenv("TRIPI_PLACEMENT_CACHE_DIR");
        if (env && env[0]) {
            if (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "none") == 0) return -1;
            copy_str_trunc(dir, sizeof(dir), env);
        } else {
            const char *home = getenv("HOME");
            if (home && home[0]) {
                int nd = snprintf(dir, sizeof(dir), "%s/.cache/tripi/placement", home);
                if (nd < 0 || (size_t)nd >= sizeof(dir)) return -1;
            } else {
                copy_str_trunc(dir, sizeof(dir), "/tmp/tripi_placement");
            }
        }
    }
    if (create_dir && mkdir_p_place(dir) != 0) return -1;
    uint64_t h = tripi_placement_fingerprint_hash(fp);
    int n = snprintf(out, cap, "%s/v%u_%016llx.tplace",
                     dir, TRIPI_PLACEMENT_CACHE_VERSION, (unsigned long long)h);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

int tripi_placement_cache_load(
    const char *cache_dir,
    const TriPiPlacementFingerprint *fp,
    TriPiPlacementDecision *out
) {
    if (!fp || !out) return -1;
    char path[1024];
    if (resolve_placement_cache_path(cache_dir, fp, path, sizeof(path), false) != 0) return -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;

    TplcHeader hdr;
    TplcPayload pay;
    ssize_t r1 = read(fd, &hdr, sizeof(hdr));
    ssize_t r2 = (r1 == (ssize_t)sizeof(hdr)) ? read(fd, &pay, sizeof(pay)) : -1;
    close(fd);

    if (r1 != (ssize_t)sizeof(hdr) || r2 != (ssize_t)sizeof(pay)) return -1;
    if (memcmp(hdr.magic, TPLC_MAGIC, 8) != 0) return -1;
    if (hdr.version != TRIPI_PLACEMENT_CACHE_VERSION) return -1;
    if (hdr.payload_bytes != (uint32_t)sizeof(pay)) return -1;
    if (hdr.fp_hash != tripi_placement_fingerprint_hash(fp)) return -1;
    if (hdr.crc32 != tplc_crc32(&pay, sizeof(pay))) return -1;
    const uint32_t all_phase_mask =
        TRIPI_PLACE_PHASE_PREFILL_BIT | TRIPI_PLACE_PHASE_DECODE_BIT | TRIPI_PLACE_PHASE_VERIFY_BIT;
    if (pay.probed_phase_mask == 0 || (pay.probed_phase_mask & ~all_phase_mask) != 0) return -1;
    if ((pay.probed_phase_mask & TRIPI_PLACE_PHASE_PREFILL_BIT) && !cand_valid(&pay.prefill)) return -1;
    if ((pay.probed_phase_mask & TRIPI_PLACE_PHASE_DECODE_BIT)  && !cand_valid(&pay.decode_m1)) return -1;
    if ((pay.probed_phase_mask & TRIPI_PLACE_PHASE_VERIFY_BIT)  && !cand_valid(&pay.verify)) return -1;

    memset(out, 0, sizeof(*out));
    out->prefill                  = pay.prefill;
    out->decode_m1                = pay.decode_m1;
    out->verify                   = pay.verify;
    out->prefill_cpu_ms           = pay.prefill_cpu_ms;
    out->prefill_win_ms           = pay.prefill_win_ms;
    out->decode_cpu_ms            = pay.decode_cpu_ms;
    out->decode_win_ms            = pay.decode_win_ms;
    out->verify_cpu_ms            = pay.verify_cpu_ms;
    out->verify_win_ms            = pay.verify_win_ms;
    out->fell_back_to_cpu_prefill = (pay.fell_back_prefill != 0);
    out->fell_back_to_cpu_decode  = (pay.fell_back_decode != 0);
    out->probed_phase_mask        = pay.probed_phase_mask;
    out->prefill_probed           = (pay.probed_phase_mask & TRIPI_PLACE_PHASE_PREFILL_BIT) != 0;
    out->decode_probed            = (pay.probed_phase_mask & TRIPI_PLACE_PHASE_DECODE_BIT) != 0;
    out->from_cache               = true;
    out->probed                   = false;
    copy_str_trunc(out->source, sizeof(out->source), "cache");
    return 0;
}

int tripi_placement_cache_save(
    const char *cache_dir,
    const TriPiPlacementFingerprint *fp,
    const TriPiPlacementDecision *dec
) {
    if (!fp || !dec) return -1;
    char path[1024], tmp_path[1088];
    if (resolve_placement_cache_path(cache_dir, fp, path, sizeof(path), true) != 0) return -1;
    int nt = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", path, (int)getpid());
    if (nt <= 0 || (size_t)nt >= sizeof(tmp_path)) return -1;

    TplcPayload pay;
    memset(&pay, 0, sizeof(pay));
    pay.prefill           = dec->prefill;
    pay.decode_m1         = dec->decode_m1;
    pay.verify            = dec->verify;
    pay.prefill_cpu_ms    = dec->prefill_cpu_ms;
    pay.prefill_win_ms    = dec->prefill_win_ms;
    pay.decode_cpu_ms     = dec->decode_cpu_ms;
    pay.decode_win_ms     = dec->decode_win_ms;
    pay.verify_cpu_ms     = dec->verify_cpu_ms;
    pay.verify_win_ms     = dec->verify_win_ms;
    pay.fell_back_prefill = dec->fell_back_to_cpu_prefill ? 1 : 0;
    pay.fell_back_decode  = dec->fell_back_to_cpu_decode ? 1 : 0;
    const uint32_t all_phase_mask =
        TRIPI_PLACE_PHASE_PREFILL_BIT | TRIPI_PLACE_PHASE_DECODE_BIT | TRIPI_PLACE_PHASE_VERIFY_BIT;
    uint32_t pmask = dec->probed_phase_mask & all_phase_mask;
    if (pmask == 0) {
        if (dec->prefill_probed) pmask |= TRIPI_PLACE_PHASE_PREFILL_BIT;
        if (dec->decode_probed)  pmask |= TRIPI_PLACE_PHASE_DECODE_BIT;
        if (pmask == 0 && dec->probed) {
            pmask = TRIPI_PLACE_PHASE_PREFILL_BIT | TRIPI_PLACE_PHASE_DECODE_BIT;
        }
    }
    if (pmask == 0 || (pmask & ~all_phase_mask) != 0) return -1;
    pay.probed_phase_mask = pmask;

    TplcHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, TPLC_MAGIC, 8);
    hdr.version       = TRIPI_PLACEMENT_CACHE_VERSION;
    hdr.payload_bytes = (uint32_t)sizeof(pay);
    hdr.fp_hash       = tripi_placement_fingerprint_hash(fp);
    hdr.crc32         = tplc_crc32(&pay, sizeof(pay));

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -1;
    ssize_t w1 = write(fd, &hdr, sizeof(hdr));
    ssize_t w2 = (w1 == (ssize_t)sizeof(hdr)) ? write(fd, &pay, sizeof(pay)) : -1;
    int fs_rc = (w2 == (ssize_t)sizeof(pay)) ? fsync(fd) : -1;
    close(fd);

    if (w1 != (ssize_t)sizeof(hdr) || w2 != (ssize_t)sizeof(pay) || fs_rc != 0) {
        unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    return 0;
}

static void placement_fill_static(
    const char *arch,
    TriPiWeightFmt wfmt,
    int nl,
    bool has_npu_pack,
    bool has_gpu_head,
    TriPiPlacementDecision *out
) {
    memset(out, 0, sizeof(*out));
    out->prefill_static_known = tripi_placement_static_lookup(
        arch, wfmt, nl, has_npu_pack, has_gpu_head, TRIPI_PHASE_PREFILL, &out->prefill);
    out->decode_static_known = tripi_placement_static_lookup(
        arch, wfmt, nl, has_npu_pack, has_gpu_head, TRIPI_PHASE_DECODE, &out->decode_m1);
    out->verify_static_known = tripi_placement_static_lookup(
        arch, wfmt, nl, has_npu_pack, has_gpu_head, TRIPI_PHASE_VERIFY, &out->verify);
    out->from_cache = false;
    out->probed = false;
    copy_str_trunc(out->source, sizeof(out->source), "static");
}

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
) {
    if (!out) return -1;
    bool have_cache = false;
    if (fp && tripi_placement_cache_load(cache_dir, fp, out) == 0) {
        bool cap_ok = true;
        if ((out->probed_phase_mask & TRIPI_PLACE_PHASE_PREFILL_BIT) &&
            ((out->prefill.use_npu && !has_npu_pack) ||
             (out->prefill.gpu_head_frac > 0.01f && !has_gpu_head))) {
            cap_ok = false;
        }
        if ((out->probed_phase_mask & TRIPI_PLACE_PHASE_DECODE_BIT) &&
            ((out->decode_m1.use_npu && !has_npu_pack) ||
             (out->decode_m1.gpu_head_frac > 0.01f && !has_gpu_head))) {
            cap_ok = false;
        }
        if ((out->probed_phase_mask & TRIPI_PLACE_PHASE_VERIFY_BIT) &&
            ((out->verify.use_npu && !has_npu_pack) ||
             (out->verify.gpu_head_frac > 0.01f && !has_gpu_head))) {
            cap_ok = false;
        }
        if (cap_ok) {
            /* Fill any unprobed phase from static lookup so verify/missing phases stay valid. */
            if (!(out->probed_phase_mask & TRIPI_PLACE_PHASE_PREFILL_BIT)) {
                out->prefill_static_known = tripi_placement_static_lookup(
                    arch, wfmt, nl, has_npu_pack, has_gpu_head, TRIPI_PHASE_PREFILL, &out->prefill);
            }
            if (!(out->probed_phase_mask & TRIPI_PLACE_PHASE_DECODE_BIT)) {
                out->decode_static_known = tripi_placement_static_lookup(
                    arch, wfmt, nl, has_npu_pack, has_gpu_head, TRIPI_PHASE_DECODE, &out->decode_m1);
            }
            if (!(out->probed_phase_mask & TRIPI_PLACE_PHASE_VERIFY_BIT)) {
                out->verify_static_known = tripi_placement_static_lookup(
                    arch, wfmt, nl, has_npu_pack, has_gpu_head, TRIPI_PHASE_VERIFY, &out->verify);
            }
            const uint32_t both_mask = TRIPI_PLACE_PHASE_PREFILL_BIT | TRIPI_PLACE_PHASE_DECODE_BIT;
            if (!autotune || !probe_fn || (out->probed_phase_mask & both_mask) == both_mask) {
                return 0;
            }
            have_cache = true;
        }
    }
    if (!have_cache) {
        placement_fill_static(arch, wfmt, nl, has_npu_pack, has_gpu_head, out);
    }
    if (!autotune || !probe_fn) return 0;

    bool need_pf  = !have_cache || !(out->probed_phase_mask & TRIPI_PLACE_PHASE_PREFILL_BIT);
    bool need_dec = !have_cache || !(out->probed_phase_mask & TRIPI_PLACE_PHASE_DECODE_BIT);

    TriPiPlacementCandidate pf_cands[TRIPI_PLACEMENT_MAX_CANDS];
    TriPiPlacementCandidate dec_cands[TRIPI_PLACEMENT_MAX_CANDS];
    int n_pf = need_pf ? tripi_placement_build_candidates(
        arch, wfmt, nl, has_npu_pack, has_gpu_head, bw_prof,
        cpu_ffn_bytes, npu_ffn_bytes, bundle_npu_frac, rec_gpu_head_frac,
        TRIPI_PHASE_PREFILL, pf_cands, TRIPI_PLACEMENT_MAX_CANDS) : 0;
    int n_dec = need_dec ? tripi_placement_build_candidates(
        arch, wfmt, nl, has_npu_pack, has_gpu_head, bw_prof,
        cpu_ffn_bytes, npu_ffn_bytes, bundle_npu_frac, rec_gpu_head_frac,
        TRIPI_PHASE_DECODE, dec_cands, TRIPI_PLACEMENT_MAX_CANDS) : 0;
    if (n_pf <= 0 && n_dec <= 0) return 0;

    double total_budget = (budget_ms > 0.0) ? budget_ms : 2500.0;
    double t_all0 = tplc_now_ms();

    bool probed_pf = false, probed_dec = false;
    bool fell_pf = false, fell_dec = false;
    TriPiPlacementCandidate pf_win = out->prefill;
    TriPiPlacementCandidate dec_win = out->decode_m1;
    double pf_cpu = 0.0, pf_win_ms = 0.0, dec_cpu = 0.0, dec_win_ms = 0.0;
    if (n_pf > 0) {
        (void)tripi_placement_probe_phase(
            TRIPI_PHASE_PREFILL, pf_cands, n_pf, est_step_ms, total_budget, 2.0,
            probe_fn, probe_ctx, &pf_win, &pf_cpu, &pf_win_ms, &probed_pf, &fell_pf);
    }
    double rem_budget = total_budget - (tplc_now_ms() - t_all0);
    if (n_dec > 0 && rem_budget > 1.0) {
        (void)tripi_placement_probe_phase(
            TRIPI_PHASE_DECODE, dec_cands, n_dec, est_step_ms, rem_budget, 2.0,
            probe_fn, probe_ctx, &dec_win, &dec_cpu, &dec_win_ms, &probed_dec, &fell_dec);
    }

    uint32_t pmask = have_cache ? out->probed_phase_mask : 0u;
    if (probed_pf) {
        out->prefill = pf_win;
        out->prefill_cpu_ms = pf_cpu;
        out->prefill_win_ms = pf_win_ms;
        out->fell_back_to_cpu_prefill = fell_pf;
        out->prefill_probed = true;
        pmask |= TRIPI_PLACE_PHASE_PREFILL_BIT;
    }
    if (probed_dec) {
        out->decode_m1 = dec_win;
        out->decode_cpu_ms = dec_cpu;
        out->decode_win_ms = dec_win_ms;
        out->fell_back_to_cpu_decode = fell_dec;
        out->decode_probed = true;
        pmask |= TRIPI_PLACE_PHASE_DECODE_BIT;
    }
    /* Never overwrite out->verify with out->decode_m1; preserve its independent static lookup. */
    out->probed_phase_mask = pmask;
    if (probed_pf || probed_dec) {
        out->from_cache = false;
        out->probed = true;
        copy_str_trunc(out->source, sizeof(out->source), "probe");
        if (fp) {
            (void)tripi_placement_cache_save(cache_dir, fp, out);
        }
    } else if (!have_cache) {
        out->from_cache = false;
        out->probed = false;
        copy_str_trunc(out->source, sizeof(out->source), "static");
    }
    return 0;
}
