/*
 * tripi_planner.h - CIX P1 Capability Planner, TriPiPolicy ABI, CPU Ownership & Physical Memory Ledger.
 */
#ifndef TRIPI_PLANNER_H
#define TRIPI_PLANNER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Signed policy ABI:
 *   Zero-initialized structs evaluate to TRIPI_POLICY_OFF (0).
 *   Explicit *_default() initializers select TRIPI_POLICY_AUTO (-1) where eligible.
 */
typedef int8_t TriPiPolicy;

enum {
    TRIPI_POLICY_AUTO = -1,
    TRIPI_POLICY_OFF  =  0,
    TRIPI_POLICY_ON   =  1,
};

static inline bool tripi_policy_valid(TriPiPolicy p) {
    return (p == TRIPI_POLICY_AUTO || p == TRIPI_POLICY_OFF || p == TRIPI_POLICY_ON);
}

static inline bool tripi_policy_resolve(TriPiPolicy p, bool auto_default) {
    if (p == TRIPI_POLICY_ON)  return true;
    if (p == TRIPI_POLICY_OFF) return false;
    return auto_default;
}

typedef enum {
    TRIPI_CPU_PHASE_TINY_DENSE = 0, /* <1B dense (e.g. ERNIE): 6x A720 */
    TRIPI_CPU_PHASE_MOE_DECODE = 1, /* Pure CPU MoE decode: 8x A720 */
    TRIPI_CPU_PHASE_COOP_3WAY  = 2, /* 3-way NPU/GPU/CPU: 7x A720 {9..11,5..8}, cpu0=NPU, cpu1=VK */
    TRIPI_CPU_PHASE_CPU_PREFILL= 3, /* CPU-only prefill: 8x A720 */
} TriPiCpuPhase;

typedef struct {
    int  n_threads;
    int  cpu_ids[8];
    int  npu_host_cpu;   /* dedicated NPU host core (-1 if unused) */
    int  vk_submit_cpu;  /* dedicated Vulkan submit A520 core (-1 if unused) */
    int  a520_cpus[4];   /* remaining A520 cores for recall/NVMe */
    int  n_a520;
    bool is_cix_p1;
} TriPiCpuPlan;

typedef struct {
    /* Live /proc/meminfo snapshot */
    uint64_t mem_total_bytes;
    uint64_t mem_avail_bytes;
    uint64_t cma_total_bytes;
    uint64_t cma_free_bytes;
    uint64_t cma_reclaimable_bytes; /* clean movable page cache reclaimable from CMA */

    /* Separate non-double-counted physical memory categories */
    uint64_t host_anon_bytes;      /* KV, GDN/Conv state, scratch, CPU packed weights */
    uint64_t file_map_bytes;       /* GGUF + mmap pack working set */
    uint64_t npu_wbuf_bytes;       /* unmapped physical NPU WBUFs */
    uint64_t npu_dma_bytes;        /* /dev/aipu DMA + alignment overhead */
    uint64_t vk_device_bytes;      /* deduplicated Vulkan backing allocations */
    uint64_t gm_sram_bytes;        /* on-chip 4 MiB GM SRAM (distinct from host DRAM) */
    uint64_t transient_peak_bytes; /* simultaneous pack/staging/snapshot peak */
    uint64_t safety_headroom_bytes;/* default 2.5 GiB reserve */
} TriPiMemLedger;

typedef enum {
    TRIPI_DEV_CPU = (1 << 0),
    TRIPI_DEV_GPU = (1 << 1),
    TRIPI_DEV_NPU = (1 << 2),
} TriPiDevBit;

typedef enum {
    TRIPI_PHASE_DECODE  = 0,
    TRIPI_PHASE_VERIFY  = 1,
    TRIPI_PHASE_PREFILL = 2,
} TriPiExecPhase;

typedef enum {
    TRIPI_KERNEL_HEAD       = 0,
    TRIPI_KERNEL_DENSE_FFN  = 1,
    TRIPI_KERNEL_ROUTED_MOE = 2,
} TriPiKernelClass;

/* Calibrated effective payload throughput profile (GB/s, NOT physical DRAM controller bytes).
 * Indexed by active concurrent master mask in [1..7] (CPU=1, GPU=2, NPU=4) rather than a
 * single scalar contention factor because CIX P1 CMN/DRAM arbitration is highly asymmetric. */
typedef struct {
    bool   calibrated_cix_p1;
    double cpu_8t_iso_gbps;
    double bw_gbps[3][8];      /* [0=CPU, 1=GPU, 2=NPU][active_mask 1..7] effective GB/s */
    double launch_ms[3][3];    /* [dev][TriPiKernelClass] fixed dispatch + sync latency (ms) */
    double compute_gops[3];    /* [dev] sustained INT8/Q4 effective compute ceiling (GOPS) */
    double gpu_m_slope;        /* GPU batch-M scaling: 1 / (1 + gpu_m_slope * (M - 1)) */
} TriPiBwProfile;

typedef struct {
    TriPiExecPhase   phase;
    TriPiKernelClass kernel_class;
    int              batch_m;
    int              cpu_threads;    /* 0 = default (8 for CPU-only, 7 for coop) */
    double           cpu_bytes;      /* logical payload bytes read by CPU */
    double           gpu_bytes;      /* logical payload bytes read by GPU */
    double           npu_bytes;      /* logical payload bytes read by NPU */
    double           cpu_ops;        /* total MAC ops (2*M*W) on CPU, 0 = bandwidth-only */
    double           gpu_ops;        /* total MAC ops on GPU, 0 = bandwidth-only */
    double           npu_ops;        /* total MAC ops on NPU, 0 = bandwidth-only */
    double           cpu_bw_scale;   /* kernel efficiency scale (e.g. 1.0 Q8, 0.85 Q4K, 0.78 IQ1/IQ2) */
    double           serial_ms;      /* serial host pre/post work (ms) */
    double           reduce_ms;      /* cross-device reduction / combine overhead (ms) */
} TriPiOpWorkload;

typedef struct {
    double total_ms;       /* predicted critical-path wall time (ms) */
    double cpu_ms;         /* CPU completion timestamp (ms) */
    double gpu_ms;         /* GPU completion timestamp (ms) */
    double npu_ms;         /* NPU completion timestamp (ms) */
    double eff_agg_gbps;   /* effective aggregate payload throughput across active devices */
} TriPiPlacementEst;

typedef struct {
    TriPiCpuPlan   cpu;
    TriPiMemLedger mem;
    TriPiBwProfile bw;
    int            resolved_kv_type;      /* 0=f16, 1=q8_0 */
    bool           npu_available;
    bool           npu_enabled;
    bool           npu_lazy;
    bool           gpu_head_enabled;
    float          gpu_head_frac;
    float          rec_gpu_head_frac;     /* B6 calibrated M=1 GPU head split recommendation */
    int            rec_moe_split_e;       /* B6 calibrated prefill MoE NPU split (-1=N/A, 0=CPU-only, >0=NPU split) */
    double         est_head_cpu_ms;       /* B6 predicted CPU-only M=1 head latency (ms) */
    double         est_head_split_ms;     /* B6 predicted optimal split M=1 head latency (ms) */
    double         est_decode_step_ms;    /* B6 CPU-equivalent active-byte M=1 decode baseline (ms) */
    bool           bounded_kv_enabled;
    char           npu_dir[1024];
} TriPiResolvedPlan;

/* Query live /proc/meminfo into ledger (preserving existing category counters unless zeroed). */
void tripi_mem_ledger_init(TriPiMemLedger *led);
void tripi_mem_ledger_refresh(TriPiMemLedger *led);

/* Admission check: verifies BOTH MemAvailable (with safety headroom) AND CmaFree
 * without double-subtracting CMA from MemAvailable. */
bool tripi_mem_ledger_can_admit(const TriPiMemLedger *led, uint64_t add_host_bytes, uint64_t add_cma_bytes);

/* Build verified phase-dependent CPU affinity plan respecting sched_getaffinity(). */
void tripi_planner_select_cpus(TriPiCpuPhase phase, int requested_threads, TriPiCpuPlan *out);

/* Populate calibrated CIX P1 simultaneous-load effective throughput profile (or generic fallback). */
void tripi_planner_init_bw_profile(bool is_cix_p1, TriPiBwProfile *out);

/* Piecewise multi-master critical-path latency estimator under simultaneous-load contention. */
TriPiPlacementEst tripi_planner_estimate_op(const TriPiBwProfile *prof, const TriPiOpWorkload *w);

/* Calibrated placement recommendations (head GPU split, MoE prefill split_e, M=1 dense NPU decision). */
float tripi_planner_recommend_gpu_head_frac(const TriPiBwProfile *prof,
                                            double cpu_full_bytes, double gpu_full_bytes,
                                            int batch_m, double cpu_bw_scale,
                                            double *out_cpu_ms, double *out_best_ms);
int   tripi_planner_recommend_moe_split_e(const TriPiBwProfile *prof,
                                          int ne, int topk,
                                          double cpu_expert_bytes, double npu_expert_bytes,
                                          double expert_weights, int batch_m, double cpu_bw_scale);
bool  tripi_planner_recommend_npu_m1(const TriPiBwProfile *prof,
                                     double cpu_ffn_bytes, double npu_ffn_bytes,
                                     double bundle_npu_frac, double cpu_bw_scale);

/* Resolve model defaults (KV dtype, CPU phase, lazy/eager NPU, memory admission) */
void tripi_planner_log_summary(const char *arch, const TriPiResolvedPlan *plan);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PLANNER_H */
