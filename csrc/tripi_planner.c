/*
 * tripi_planner.c - CIX P1 Capability Planner, CPU Ownership Map & Deduplicated Physical Memory Ledger.
 */
#define _GNU_SOURCE

#include "tripi_planner.h"
#include "tripi_cpu_topo.h"

#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TRIPI_DEFAULT_HEADROOM_BYTES (2560ULL * 1024ULL * 1024ULL) /* 2.5 GiB */
#define TRIPI_CIX_GM_SRAM_BYTES      (4ULL * 1024ULL * 1024ULL)    /* 4 MiB on-chip SRAM */

void tripi_mem_ledger_init(TriPiMemLedger *led) {
    if (!led) return;
    memset(led, 0, sizeof(*led));
    led->safety_headroom_bytes = TRIPI_DEFAULT_HEADROOM_BYTES;
    led->gm_sram_bytes         = TRIPI_CIX_GM_SRAM_BYTES;
    tripi_mem_ledger_refresh(led);
}

void tripi_mem_ledger_refresh(TriPiMemLedger *led) {
    if (!led) return;
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return;
    char line[256];
    uint64_t buffers = 0, cached = 0, sreclaim = 0;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long kb = 0;
        if (strncmp(line, "MemTotal:", 9) == 0 && sscanf(line + 9, "%lu", &kb) == 1) {
            led->mem_total_bytes = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "MemAvailable:", 13) == 0 && sscanf(line + 13, "%lu", &kb) == 1) {
            led->mem_avail_bytes = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "Buffers:", 8) == 0 && sscanf(line + 8, "%lu", &kb) == 1) {
            buffers = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "Cached:", 7) == 0 && sscanf(line + 7, "%lu", &kb) == 1) {
            cached = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "SReclaimable:", 13) == 0 && sscanf(line + 13, "%lu", &kb) == 1) {
            sreclaim = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "CmaTotal:", 9) == 0 && sscanf(line + 9, "%lu", &kb) == 1) {
            led->cma_total_bytes = (uint64_t)kb * 1024ULL;
        } else if (strncmp(line, "CmaFree:", 8) == 0 && sscanf(line + 8, "%lu", &kb) == 1) {
            led->cma_free_bytes = (uint64_t)kb * 1024ULL;
        }
    }
    fclose(fp);
    /* Linux intentionally places movable clean page cache inside CMA and migrates or
     * drops those pages on demand during dma_alloc_coherent. Bound reclaimable CMA by
     * (cma_total - cma_free) and available clean file cache so live systems with full
     * GGUF page cache do not falsely reject NPU DMA admission. */
    uint64_t reclaim_pool = buffers + cached + sreclaim;
    if (led->cma_total_bytes > led->cma_free_bytes && reclaim_pool > 0) {
        uint64_t cma_used = led->cma_total_bytes - led->cma_free_bytes;
        led->cma_reclaimable_bytes = (reclaim_pool < cma_used) ? reclaim_pool : cma_used;
    } else {
        led->cma_reclaimable_bytes = 0;
    }
    if (led->safety_headroom_bytes == 0) {
        led->safety_headroom_bytes = TRIPI_DEFAULT_HEADROOM_BYTES;
    }
}

bool tripi_mem_ledger_can_admit(const TriPiMemLedger *led, uint64_t add_host_bytes, uint64_t add_cma_bytes) {
    if (!led) return false;
    if (led->mem_avail_bytes > 0) {
        uint64_t headroom = led->safety_headroom_bytes;
        /* On smaller test machines (<6 GiB total), scale headroom down to 25% of total RAM */
        if (led->mem_total_bytes > 0 && headroom > led->mem_total_bytes / 4ULL) {
            headroom = led->mem_total_bytes / 4ULL;
        }
        if (add_host_bytes + headroom > led->mem_avail_bytes) {
            return false;
        }
    }
    if (add_cma_bytes > 0 && led->cma_total_bytes > 0) {
        /* CMA is a constrained subset of RAM; check independently without double-subtracting.
         * Account for movable clean page cache that Linux reclaims on demand, capped at
         * total CMA minus our own already-allocated NPU DMA footprint. */
        uint64_t cma_reserve = 32ULL * 1024ULL * 1024ULL;
        uint64_t cma_cap = (led->cma_total_bytes > led->npu_dma_bytes)
                         ? (led->cma_total_bytes - led->npu_dma_bytes) : 0ULL;
        uint64_t cma_avail = led->cma_free_bytes + led->cma_reclaimable_bytes;
        if (cma_avail > cma_cap) cma_avail = cma_cap;
        if (add_cma_bytes + cma_reserve > cma_avail) {
            return false;
        }
    }
    return true;
}

static bool detect_cix_p1_topology(const cpu_set_t *allowed) {
    if (tripi_cpu_topo()->valid) {
        for (int c = 0; c < 12; c++) {
            if (!CPU_ISSET(c, allowed)) return false;
        }
        return true;
    }
    long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    if (ncpu != 12) return false;
    /* Verify cpu0 (2.6 GHz A720) and cpu1..4 (A520) / cpu5..11 (A720) are online & permitted */
    for (int c = 0; c < 12; c++) {
        if (!CPU_ISSET(c, allowed)) return false;
    }
    /* Check CIX P1 frequency asymmetry: policy0 max > policy1 max if cpufreq exposed */
    FILE *f0 = fopen("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "r");
    FILE *f1 = fopen("/sys/devices/system/cpu/cpu1/cpufreq/cpuinfo_max_freq", "r");
    int m0 = 0, m1 = 0;
    if (f0) { if (fscanf(f0, "%d", &m0) != 1) m0 = 0; fclose(f0); }
    if (f1) { if (fscanf(f1, "%d", &m1) != 1) m1 = 0; fclose(f1); }
    if (m0 > 0 && m1 > 0) return (m0 > m1);
    return true;
}

void tripi_planner_select_cpus(TriPiCpuPhase phase, int requested_threads, TriPiCpuPlan *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->npu_host_cpu  = -1;
    out->vk_submit_cpu = -1;

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        for (int c = 0; c < 8; c++) CPU_SET(c, &allowed);
    }

    bool is_cix = detect_cix_p1_topology(&allowed);
    out->is_cix_p1 = is_cix;

    if (is_cix) {
        int BIG_ALL[8]  = { 0, 9, 10, 11, 5, 6, 7, 8 };
        int BIG_COOP[7] = { 9, 10, 11, 5, 6, 7, 8 };
        int BIG_TINY[6] = { 0, 9, 10, 11, 5, 6 };
        int LIT[4] = { 1, 2, 3, 4 };
        const TriPiCpuTopo *topo = tripi_cpu_topo();
        if (topo->valid) {
            BIG_ALL[0] = topo->host;
            for (int i = 0; i < 7; i++) { BIG_COOP[i] = topo->workers[i]; BIG_ALL[i + 1] = topo->workers[i]; }
            BIG_TINY[0] = topo->host;
            for (int i = 0; i < 5; i++) BIG_TINY[i + 1] = topo->workers[i];
            for (int i = 0; i < 4; i++) LIT[i] = topo->little[i < topo->n_little ? i : topo->n_little - 1];
        }

        if (phase == TRIPI_CPU_PHASE_COOP_3WAY) {
            int nt = (requested_threads > 0 && requested_threads <= 7) ? requested_threads : 7;
            out->n_threads = nt;
            for (int i = 0; i < nt; i++) out->cpu_ids[i] = BIG_COOP[i];
            out->npu_host_cpu  = BIG_ALL[0];
            out->vk_submit_cpu = LIT[0];
            out->a520_cpus[0]  = LIT[1];
            out->a520_cpus[1]  = LIT[2];
            out->a520_cpus[2]  = LIT[3];
            out->n_a520        = 3;
        } else if (phase == TRIPI_CPU_PHASE_TINY_DENSE) {
            int nt = (requested_threads > 0 && requested_threads <= 8) ? requested_threads : 6;
            out->n_threads = nt;
            for (int i = 0; i < nt; i++) out->cpu_ids[i] = (nt <= 6) ? BIG_TINY[i] : BIG_ALL[i];
            out->a520_cpus[0] = LIT[0]; out->a520_cpus[1] = LIT[1];
            out->a520_cpus[2] = LIT[2]; out->a520_cpus[3] = LIT[3];
            out->n_a520 = 4;
        } else {
            /* Pure CPU MoE decode or CPU prefill: all 8 A720 performance cores */
            int nt = (requested_threads > 0 && requested_threads <= 8) ? requested_threads : 8;
            out->n_threads = nt;
            for (int i = 0; i < nt; i++) out->cpu_ids[i] = BIG_ALL[i];
            out->vk_submit_cpu = LIT[0]; /* Dedicated A520 core matches vk_a520_worker_fn */
            out->npu_host_cpu  = LIT[1]; /* Non-overlapping A520 core for NPU worker */
            out->a520_cpus[0]  = LIT[2];
            out->a520_cpus[1]  = LIT[3];
            out->n_a520        = 2;
        }
        return;
    }

    /* Generic host fallback: pick up to requested_threads permitted CPUs */
    int want = (requested_threads > 0 && requested_threads <= 8) ? requested_threads : 8;
    int got = 0;
    for (int c = 0; c < CPU_SETSIZE && got < want; c++) {
        if (CPU_ISSET(c, &allowed)) out->cpu_ids[got++] = c;
    }
    if (got == 0) {
        out->cpu_ids[0] = 0;
        got = 1;
    }
    out->n_threads = got;
}

void tripi_planner_init_bw_profile(bool is_cix_p1, TriPiBwProfile *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->calibrated_cix_p1 = is_cix_p1;

    if (is_cix_p1) {
        /* Measured CIX P1 / CD8180 Sky1 (32 GiB LPDDR5-6400, perf_mode.sh on, 3-rep steady-state
         * overlap windows) effective payload throughput in GB/s (NOT physical DRAM controller bytes).
         * Active-master mask bits: 1=CPU(7T coop), 2=GPU(Mali-G720), 4=NPU(Zhouyi V3 Q4T).
         * Contention is strongly asymmetric: NPU holds ~95-99% under load while Mali-G720 is
         * heavily QoS-throttled (~5.2-5.6 GB/s) whenever 7x Cortex-A720 actively streams. */
        out->cpu_8t_iso_gbps = 43.0;

        /* CPU (7x A720 coop SDOT baseline) */
        out->bw_gbps[0][TRIPI_DEV_CPU]                               = 42.8;
        out->bw_gbps[0][TRIPI_DEV_CPU | TRIPI_DEV_GPU]               = 41.9;
        out->bw_gbps[0][TRIPI_DEV_CPU | TRIPI_DEV_NPU]               = 42.5;
        out->bw_gbps[0][TRIPI_DEV_CPU | TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 36.5;

        /* GPU (Mali-G720 MC10 via PanVK Q8/Q4 head) */
        out->bw_gbps[1][TRIPI_DEV_GPU]                               = 28.6;
        out->bw_gbps[1][TRIPI_DEV_CPU | TRIPI_DEV_GPU]               = 5.2;
        out->bw_gbps[1][TRIPI_DEV_GPU | TRIPI_DEV_NPU]               = 20.8;
        out->bw_gbps[1][TRIPI_DEV_CPU | TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 5.6;

        /* NPU (Zhouyi V3 Q4T FFN) */
        out->bw_gbps[2][TRIPI_DEV_NPU]                               = 21.9;
        out->bw_gbps[2][TRIPI_DEV_CPU | TRIPI_DEV_NPU]               = 21.1;
        out->bw_gbps[2][TRIPI_DEV_GPU | TRIPI_DEV_NPU]               = 21.6;
        out->bw_gbps[2][TRIPI_DEV_CPU | TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 20.8;

        /* Fixed per-dispatch launch + fence/ioctl overhead (ms), calibrated by kernel class */
        out->launch_ms[0][TRIPI_KERNEL_HEAD]       = 0.15;
        out->launch_ms[0][TRIPI_KERNEL_DENSE_FFN]  = 0.04;
        out->launch_ms[0][TRIPI_KERNEL_ROUTED_MOE] = 0.08;

        out->launch_ms[1][TRIPI_KERNEL_HEAD]       = 1.05;
        out->launch_ms[1][TRIPI_KERNEL_DENSE_FFN]  = 1.05;
        out->launch_ms[1][TRIPI_KERNEL_ROUTED_MOE] = 1.10;

        out->launch_ms[2][TRIPI_KERNEL_HEAD]       = 0.45;
        out->launch_ms[2][TRIPI_KERNEL_DENSE_FFN]  = 0.25;
        out->launch_ms[2][TRIPI_KERNEL_ROUTED_MOE] = 0.55;

        /* Sustained effective INT8/Q4 compute ceilings (GOPS) for compute-bound M>=6 regimes */
        out->compute_gops[0] = 560.0; /* 7x A720 SMMLA/SDOT */
        out->compute_gops[1] = 320.0; /* Mali-G720 Q8/Q4 Vulkan shader */
        out->compute_gops[2] = 735.0; /* Zhouyi V3 Q4T FFN (measured 10.87ms@M=24, 20.07ms@M=48) */
        out->gpu_m_slope     = 0.155; /* Measured GPU Q8 M=1:28.6, M=4:19.75, M=8:13.41 GB/s */
        return;
    }

    /* Conservative generic host fallback (CPU-only; no CIX GPU/NPU calibration) */
    out->cpu_8t_iso_gbps = 30.0;
    for (int m = 1; m < 8; m++) {
        if (m & TRIPI_DEV_CPU) out->bw_gbps[0][m] = 28.0;
        if (m & TRIPI_DEV_GPU) out->bw_gbps[1][m] = 10.0;
        if (m & TRIPI_DEV_NPU) out->bw_gbps[2][m] = 10.0;
    }
    for (int k = 0; k < 3; k++) {
        out->launch_ms[0][k] = 0.10;
        out->launch_ms[1][k] = 1.50;
        out->launch_ms[2][k] = 1.00;
    }
    out->compute_gops[0] = 300.0;
    out->compute_gops[1] = 150.0;
    out->compute_gops[2] = 200.0;
    out->gpu_m_slope     = 0.20;
}

TriPiPlacementEst tripi_planner_estimate_op(const TriPiBwProfile *prof, const TriPiOpWorkload *w) {
    TriPiPlacementEst est;
    memset(&est, 0, sizeof(est));
    if (!prof || !w) return est;

    int kcls = (int)w->kernel_class;
    if (kcls < 0 || kcls > 2) kcls = 0;
    int batch_m = (w->batch_m > 0) ? w->batch_m : 1;
    double cpu_scale = (w->cpu_bw_scale > 0.0) ? w->cpu_bw_scale : 1.0;

    /* Resolve default CPU thread count consistently across bandwidth and compute ceilings */
    bool has_acc = (w->gpu_bytes > 0.0 || w->gpu_ops > 0.0 || w->npu_bytes > 0.0 || w->npu_ops > 0.0);
    int eff_cpu_nt = (w->cpu_threads > 0) ? w->cpu_threads : (has_acc ? 7 : 8);

    /* Convert payload bytes to decimal MB so rate in GB/s == MB/ms directly. */
    double rem_mb[3] = {
        (w->cpu_bytes > 0.0) ? (w->cpu_bytes * 1e-6) : 0.0,
        (w->gpu_bytes > 0.0) ? (w->gpu_bytes * 1e-6) : 0.0,
        (w->npu_bytes > 0.0) ? (w->npu_bytes * 1e-6) : 0.0
    };
    double ops[3] = {
        (w->cpu_ops > 0.0) ? w->cpu_ops : 0.0,
        (w->gpu_ops > 0.0) ? w->gpu_ops : 0.0,
        (w->npu_ops > 0.0) ? w->npu_ops : 0.0
    };
    double launch[3] = {
        prof->launch_ms[0][kcls],
        prof->launch_ms[1][kcls],
        prof->launch_ms[2][kcls]
    };

    /* Compute-ceiling cap in effective MB/ms (= GB/s) when ops > 0, plus explicit compute-only
     * duration (rem_comp_ms) when a device has positive ops with zero memory payload. */
    double cap_bw[3]      = { 1e9, 1e9, 1e9 };
    double rem_comp_ms[3] = { 0.0, 0.0, 0.0 };
    for (int d = 0; d < 3; d++) {
        if (ops[d] > 0.0 && prof->compute_gops[d] > 0.0) {
            double gops = prof->compute_gops[d];
            if (d == 0) {
                gops *= ((double)eff_cpu_nt / 7.0) * cpu_scale;
            }
            double comp_ms = ops[d] / (gops * 1e6);
            if (rem_mb[d] > 1e-9) {
                if (comp_ms > 1e-12) cap_bw[d] = rem_mb[d] / comp_ms;
            } else if (comp_ms > 1e-12) {
                rem_comp_ms[d] = comp_ms;
            }
        }
    }

    /* Event-driven piecewise multi-master overlap simulation:
     * state: 0=DONE, 1=LAUNCHING, 2=STREAMING (memory/mixed), 3=COMPUTE_ONLY (zero payload) */
    int state[3] = { 0, 0, 0 };
    double done_t[3] = { 0.0, 0.0, 0.0 };
    for (int d = 0; d < 3; d++) {
        if (rem_mb[d] > 1e-9) {
            state[d] = (launch[d] > 1e-9) ? 1 : 2;
        } else if (rem_comp_ms[d] > 1e-12) {
            state[d] = (launch[d] > 1e-9) ? 1 : 3;
        }
    }

    double t = 0.0;
    double gpu_m_scale = 1.0 / (1.0 + prof->gpu_m_slope * (double)(batch_m - 1));
    for (int iter = 0; iter < 16; iter++) {
        int active_mask = 0;
        int any_pending = 0;
        for (int d = 0; d < 3; d++) {
            if (state[d] != 0) any_pending = 1;
            if (state[d] == 2) active_mask |= (1 << d);
        }
        if (!any_pending) break;

        double rate[3] = { 0.0, 0.0, 0.0 };
        for (int d = 0; d < 3; d++) {
            if (state[d] != 2) continue;
            double r = prof->bw_gbps[d][active_mask];
            if (d == 0) {
                if (active_mask == TRIPI_DEV_CPU && eff_cpu_nt >= 8) {
                    r = prof->cpu_8t_iso_gbps;
                } else if (eff_cpu_nt < 7) {
                    r *= ((double)eff_cpu_nt / 7.0);
                }
                r *= cpu_scale;
            } else if (d == 1) {
                r *= gpu_m_scale;
            }
            if (r < 0.01) r = 0.01;
            /* Apply compute ceiling AFTER memory floor so compute-bound ceilings are never overridden */
            if (r > cap_bw[d]) r = cap_bw[d];
            if (r < 1e-12) r = 1e-12;
            rate[d] = r;
        }

        double dt = 1e18;
        for (int d = 0; d < 3; d++) {
            if (state[d] == 1) {
                double rem_l = launch[d] - t;
                if (rem_l < 0.0) rem_l = 0.0;
                if (rem_l < dt) dt = rem_l;
            } else if (state[d] == 2) {
                double rem_t = rem_mb[d] / rate[d];
                if (rem_t < dt) dt = rem_t;
            } else if (state[d] == 3) {
                if (rem_comp_ms[d] < dt) dt = rem_comp_ms[d];
            }
        }
        if (dt >= 1e17) break;

        t += dt;
        for (int d = 0; d < 3; d++) {
            if (state[d] == 2) {
                rem_mb[d] -= rate[d] * dt;
                if (rem_mb[d] <= 1e-7) {
                    rem_mb[d] = 0.0;
                    state[d] = 0;
                    done_t[d] = t;
                }
            } else if (state[d] == 3) {
                rem_comp_ms[d] -= dt;
                if (rem_comp_ms[d] <= 1e-9) {
                    rem_comp_ms[d] = 0.0;
                    state[d] = 0;
                    done_t[d] = t;
                }
            } else if (state[d] == 1 && t >= launch[d] - 1e-9) {
                state[d] = (rem_mb[d] > 1e-9) ? 2 : 3;
            }
        }
    }

    double crit = done_t[0];
    if (done_t[1] > crit) crit = done_t[1];
    if (done_t[2] > crit) crit = done_t[2];

    est.cpu_ms   = done_t[0];
    est.gpu_ms   = done_t[1];
    est.npu_ms   = done_t[2];
    est.total_ms = w->serial_ms + crit + w->reduce_ms;
    double tot_mb = ((w->cpu_bytes > 0.0) ? w->cpu_bytes : 0.0) * 1e-6
                  + ((w->gpu_bytes > 0.0) ? w->gpu_bytes : 0.0) * 1e-6
                  + ((w->npu_bytes > 0.0) ? w->npu_bytes : 0.0) * 1e-6;
    est.eff_agg_gbps = (est.total_ms > 1e-9) ? (tot_mb / est.total_ms) : 0.0;
    return est;
}

float tripi_planner_recommend_gpu_head_frac(const TriPiBwProfile *prof,
                                            double cpu_full_bytes, double gpu_full_bytes,
                                            int batch_m, double cpu_bw_scale,
                                            double *out_cpu_ms, double *out_best_ms) {
    if (out_cpu_ms)  *out_cpu_ms  = 0.0;
    if (out_best_ms) *out_best_ms = 0.0;
    if (!prof || !prof->calibrated_cix_p1 || cpu_full_bytes <= 0.0 || gpu_full_bytes <= 0.0) {
        return 0.0f;
    }

    TriPiOpWorkload base;
    memset(&base, 0, sizeof(base));
    base.phase        = (batch_m <= 1) ? TRIPI_PHASE_DECODE : TRIPI_PHASE_VERIFY;
    base.kernel_class = TRIPI_KERNEL_HEAD;
    base.batch_m      = (batch_m > 0) ? batch_m : 1;
    base.cpu_threads  = 8;
    base.cpu_bytes    = cpu_full_bytes;
    base.cpu_bw_scale = (cpu_bw_scale > 0.0) ? cpu_bw_scale : 1.0;
    TriPiPlacementEst e_cpu = tripi_planner_estimate_op(prof, &base);
    if (out_cpu_ms)  *out_cpu_ms  = e_cpu.total_ms;
    if (out_best_ms) *out_best_ms = e_cpu.total_ms;

    double best_ms = e_cpu.total_ms;
    float  best_f  = 0.0f;
    for (int pct = 4; pct <= 50; pct += 2) {
        double f = (double)pct * 0.01;
        TriPiOpWorkload w = base;
        w.cpu_threads = 7; /* Cooperative pool reserves core for async GPU/NPU sync */
        w.cpu_bytes   = cpu_full_bytes * (1.0 - f);
        w.gpu_bytes   = gpu_full_bytes * f;
        w.reduce_ms   = 0.03;
        TriPiPlacementEst e = tripi_planner_estimate_op(prof, &w);
        if (e.total_ms < best_ms) {
            best_ms = e.total_ms;
            best_f  = (float)f;
        }
    }
    /* Require >= 5% relative AND >= 0.50 ms absolute savings before committing Vulkan head memory/setup. */
    if (best_f > 0.0f && (best_ms > e_cpu.total_ms * 0.95 || (e_cpu.total_ms - best_ms) < 0.50)) {
        return 0.0f;
    }
    if (out_best_ms) *out_best_ms = best_ms;
    return best_f;
}

int tripi_planner_recommend_moe_split_e(const TriPiBwProfile *prof,
                                        int ne, int topk,
                                        double cpu_expert_bytes, double npu_expert_bytes,
                                        double expert_weights, int batch_m, double cpu_bw_scale) {
    if (!prof || !prof->calibrated_cix_p1 || ne <= 16 || topk <= 0 ||
        cpu_expert_bytes <= 0.0 || npu_expert_bytes <= 0.0) {
        return 0;
    }
    if (batch_m < 16) return 0; /* M=1..8 MoE is CPU-only on CIX P1 (B7) */

    /* Expected unique active experts under mildly Zipf-skewed routing (0.78 factor) */
    double p_miss = pow(1.0 - (double)topk / (double)ne, (double)batch_m);
    double u_active = (double)ne * (1.0 - p_miss) * 0.78;
    if (u_active < (double)topk) u_active = (double)topk;
    if (u_active > (double)ne)   u_active = (double)ne;

    double best_ms = 1e18;
    int    best_se = 0;
    for (int se = 0; se <= ne; se += 16) {
        double f = (double)se / (double)ne;
        TriPiOpWorkload w;
        memset(&w, 0, sizeof(w));
        w.phase        = TRIPI_PHASE_PREFILL;
        w.kernel_class = TRIPI_KERNEL_ROUTED_MOE;
        w.batch_m      = batch_m;
        w.cpu_threads  = (se > 0) ? 7 : 8;
        w.cpu_bytes    = u_active * (1.0 - f) * cpu_expert_bytes;
        /* NPU MoE packs [0..se) into fixed tiled slots; pay both active reads + 15% tile pad */
        w.npu_bytes    = (se > 0) ? (u_active * f * npu_expert_bytes * 1.15) : 0.0;
        if (expert_weights > 0.0) {
            double tot_ops = 2.0 * (double)batch_m * (double)topk * expert_weights;
            w.cpu_ops = tot_ops * (1.0 - f);
            w.npu_ops = (se > 0) ? (tot_ops * f) : 0.0;
        }
        w.cpu_bw_scale = (cpu_bw_scale > 0.0) ? cpu_bw_scale : 0.85;
        w.reduce_ms    = (se > 0 && se < ne) ? 0.10 : 0.0;
        TriPiPlacementEst e = tripi_planner_estimate_op(prof, &w);
        if (e.total_ms < best_ms) {
            best_ms = e.total_ms;
            best_se = se;
        }
    }
    return best_se;
}

bool tripi_planner_recommend_npu_m1(const TriPiBwProfile *prof,
                                    double cpu_ffn_bytes, double npu_ffn_bytes,
                                    double bundle_npu_frac, double cpu_bw_scale) {
    if (!prof || !prof->calibrated_cix_p1 || cpu_ffn_bytes <= 0.0 || npu_ffn_bytes <= 0.0) {
        return false;
    }
    TriPiOpWorkload w_cpu;
    memset(&w_cpu, 0, sizeof(w_cpu));
    w_cpu.phase        = TRIPI_PHASE_DECODE;
    w_cpu.kernel_class = TRIPI_KERNEL_DENSE_FFN;
    w_cpu.batch_m      = 1;
    w_cpu.cpu_threads  = 8;
    w_cpu.cpu_bytes    = cpu_ffn_bytes;
    w_cpu.cpu_bw_scale = (cpu_bw_scale > 0.0) ? cpu_bw_scale : 0.85;
    TriPiPlacementEst e_cpu = tripi_planner_estimate_op(prof, &w_cpu);

    if (bundle_npu_frac > 0.0 && bundle_npu_frac < 1.0) {
        TriPiOpWorkload w_coop = w_cpu;
        w_coop.cpu_threads = 7;
        w_coop.cpu_bytes   = cpu_ffn_bytes * (1.0 - bundle_npu_frac);
        w_coop.npu_bytes   = npu_ffn_bytes * bundle_npu_frac;
        w_coop.reduce_ms   = 0.05;
        TriPiPlacementEst e = tripi_planner_estimate_op(prof, &w_coop);
        return (e.total_ms < e_cpu.total_ms * 0.95);
    }

    /* No fixed bundle split: search feasible cooperative split f_npu in [0.10 .. 0.70] */
    double best_coop = 1e18;
    for (int pct = 10; pct <= 70; pct += 5) {
        double f = (double)pct * 0.01;
        TriPiOpWorkload w_coop = w_cpu;
        w_coop.cpu_threads = 7;
        w_coop.cpu_bytes   = cpu_ffn_bytes * (1.0 - f);
        w_coop.npu_bytes   = npu_ffn_bytes * f;
        w_coop.reduce_ms   = 0.05;
        TriPiPlacementEst e = tripi_planner_estimate_op(prof, &w_coop);
        if (e.total_ms < best_coop) best_coop = e.total_ms;
    }
    return (best_coop < e_cpu.total_ms * 0.95);
}

void tripi_planner_log_summary(const char *arch, const TriPiResolvedPlan *plan) {
    if (!plan) return;
    char cpus_s[64];
    size_t pos = 0;
    cpus_s[0] = '\0';
    for (int i = 0; i < plan->cpu.n_threads && pos + 8 < sizeof(cpus_s); i++) {
        pos += (size_t)snprintf(cpus_s + pos, sizeof(cpus_s) - pos, "%s%d", (i > 0) ? "," : "", plan->cpu.cpu_ids[i]);
    }
    fprintf(stderr,
            "[tripi_plan] arch=%s nt=%d cpus=[%s] kv=%s npu=%s(%s) gpu_head=%s(%.2f,rec=%.2f) "
            "est_head=%.1f->%.1fms est_dec_cpu=%.1fms rec_split_e=%d bw_cal=%s "
            "mem_avail=%.2fGiB cma_free=%.0fMiB\n",
            arch ? arch : "?",
            plan->cpu.n_threads, cpus_s,
            plan->resolved_kv_type == 1 ? "q8_0" : "f16",
            plan->npu_enabled ? (plan->npu_lazy ? "lazy" : "eager") : "off",
            plan->npu_available ? "avail" : "none",
            plan->gpu_head_enabled ? "on" : "off",
            plan->gpu_head_frac,
            plan->rec_gpu_head_frac,
            plan->est_head_cpu_ms,
            plan->est_head_split_ms,
            plan->est_decode_step_ms,
            plan->rec_moe_split_e,
            plan->bw.calibrated_cix_p1 ? "cix_p1" : "generic",
            (double)plan->mem.mem_avail_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)plan->mem.cma_free_bytes / (1024.0 * 1024.0));
}
