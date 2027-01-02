/*
 * tripi_dense27b.c - Pure-C 3-Way Cooperative Dense-27B Engine
 * (Zhouyi V3 NPU TNPU0002 + 7x Cortex-A720 + Mali-G720 GPU Head).
 */
#define _GNU_SOURCE

#include "tripi_dense27b.h"
#include "tripi_placement.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"

#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct TriPiDense27BRunner {
    TriPiNpuDense27B  *npu;
    TriPiRuntime      *rt;
    TriPiV4Moe        *moe;
    TriPiNpuDenseInfo  info;
    int                geoms_asc[TRIPI_NPU_MAX_GEOMS];
    int                geoms_desc[TRIPI_NPU_MAX_GEOMS];
    int                n_geoms;
    int                max_geom;
    bool               m1_use_cpu;
    int                coop_threads;
    int                cpu_m1_threads;
    _Atomic int        override_pf_threads;  /* 0 = default (coop_threads) */
    _Atomic int        override_dec_threads; /* 0 = default (cpu_m1_threads / coop_threads) */
    int                last_error;
    TriPiDense27BStats stats;
};

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static int cmp_int_asc(const void *a, const void *b) {
    int ia = *(const int *)a, ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

TriPiDense27BRunner *tripi_dense27b_open(
    const char *npu_cache_dir,
    const TriPiGguf *gguf,
    int model_nl,
    int model_H,
    int model_FF,
    int m1_cpu_override,
    char *err_buf,
    size_t err_cap
) {
    if (!npu_cache_dir || !npu_cache_dir[0] || !gguf) {
        set_err(err_buf, err_cap, "invalid arguments to tripi_dense27b_open");
        return NULL;
    }

    TriPiDenseBundleHeader hdr;
    if (tripi_npu_dense_validate_dir(npu_cache_dir, &hdr, err_buf, err_cap) != 0) {
        return NULL;
    }
    if (hdr.nl != model_nl || hdr.H != model_H || hdr.FF != model_FF) {
        set_err(err_buf, err_cap,
                "TNPU0002 shape mismatch: bundle=(%d,%d,%d) vs GGUF=(%d,%d,%d)",
                hdr.nl, hdr.H, hdr.FF, model_nl, model_H, model_FF);
        return NULL;
    }
    if (hdr.fmt == TRIPI_NPU_DENSE_FMT_TERN) {
        const TriPiGgufTensor *g0 = tripi_gguf_find_tensor(gguf, "blk.0.ffn_gate.weight");
        const char *tname = NULL;
        if (!g0 || tripi_ggml_type_info(g0->ggml_type, &tname, NULL, NULL) != 0 ||
            !tname || (strcmp(tname, "PQ2_0") != 0 && strcmp(tname, "TQ1_0") != 0)) {
            set_err(err_buf, err_cap,
                    "refusing to pair native ternary TNPU0002 with non-ternary GGUF (%s)",
                    tname ? tname : "unknown");
            return NULL;
        }
    }

    TriPiNpuDense27B *npu = tripi_npu_dense_open(npu_cache_dir, err_buf, err_cap);
    if (!npu) return NULL;

    TriPiDense27BRunner *r = (TriPiDense27BRunner *)calloc(1, sizeof(TriPiDense27BRunner));
    if (!r) {
        tripi_npu_dense_close(npu);
        set_err(err_buf, err_cap, "out of memory");
        return NULL;
    }
    r->npu = npu;
    tripi_npu_dense_info(npu, &r->info);
    r->n_geoms = r->info.n_geoms;
    if (r->n_geoms <= 0 || r->n_geoms > TRIPI_NPU_MAX_GEOMS) {
        tripi_dense27b_close(r);
        set_err(err_buf, err_cap, "TNPU0002 has no geometries");
        return NULL;
    }
    for (int i = 0; i < r->n_geoms; i++) r->geoms_asc[i] = r->info.geoms[i];
    qsort(r->geoms_asc, (size_t)r->n_geoms, sizeof(int), cmp_int_asc);
    for (int i = 0; i < r->n_geoms; i++) r->geoms_desc[i] = r->geoms_asc[r->n_geoms - 1 - i];
    r->max_geom = r->geoms_desc[0];

    /* Independent M=1 policy: ternary and sub-4-bit (IQ1/IQ2/Q2) CPU decode beats 4-bit Q4T hetero M=1;
     * phase-adaptive thread count parks tid=7 (cpu0) during NPU prefill/verify and wakes all 8 A720 cores for M=1. */
    if (m1_cpu_override >= 0) {
        r->m1_use_cpu = (m1_cpu_override != 0);
    } else {
        const char *env = getenv("TRIPI_D27_M1_CPU");
        if (env && env[0]) {
            r->m1_use_cpu = (atoi(env) != 0);
        } else {
            bool sub4_ffn = false;
            const TriPiGgufTensor *g0 = tripi_gguf_find_tensor(gguf, "blk.0.ffn_gate.weight");
            if (g0) {
                int gt = g0->ggml_type;
                sub4_ffn = (gt == 10 || gt == 16 || gt == 17 || gt == 19 ||
                            gt == 22 || gt == 29 || gt == 34 || gt == 42 || gt == 142);
            }
            /* Very deep models (>=80 layers, e.g. Quokka-40B) must stay on NPU at M=1 to avoid faulting
             * NPU-owned GGUF weight pages into RAM on 32 GB boards. Small dense models (H<=2048, e.g.
             * MiniCPM-V-4.7-1B) are always faster on 8x A720 CPU at M=1 due to per-layer NPU dispatch latency. */
            bool small_dense_m1_cpu = (model_H <= 2048 && model_nl < 80);
            bool legacy_m1_cpu = small_dense_m1_cpu ||
                ((model_nl < 80) && ((r->info.fmt == TRIPI_NPU_DENSE_FMT_TERN) || sub4_ffn));
            if (!small_dense_m1_cpu && tripi_placement_resolve_mode() != TRIPI_PLACE_MODE_OFF) {
                const char *arch = tripi_gguf_get_str(gguf, "general.architecture", NULL);
                TriPiWeightFmt wfmt = tripi_placement_classify_ggml_type(
                    g0 ? g0->ggml_type : 0, r->info.fmt == TRIPI_NPU_DENSE_FMT_TERN);
                TriPiPlacementCandidate dec_c;
                if (arch && tripi_placement_static_lookup(arch, wfmt, model_nl, true, false, TRIPI_PHASE_DECODE, &dec_c)) {
                    r->m1_use_cpu = (model_nl < 80) && !dec_c.use_npu;
                } else {
                    r->m1_use_cpu = legacy_m1_cpu;
                }
            } else {
                r->m1_use_cpu = legacy_m1_cpu;
            }
        }
    }
    r->coop_threads   = 7;
    r->cpu_m1_threads = 7;
    return r;
}

void tripi_dense27b_attach_v4(TriPiDense27BRunner *r, struct TriPiRuntime *rt, struct TriPiV4Moe *moe) {
    if (!r) return;
    r->rt  = rt;
    r->moe = moe;
    int cur_nt = rt ? tripi_runtime_get_active_threads(rt) : 0;
    int max_nt = rt ? tripi_runtime_get_spawned_threads(rt) : 0;
    const char *pt_env = getenv("TRIPI_F9_PHASE_THREADS");
    bool allow_phase_thr = (!pt_env || !pt_env[0] || atoi(pt_env) != 0);
    r->coop_threads   = (cur_nt > 0) ? cur_nt : 7;
    r->cpu_m1_threads = (allow_phase_thr && max_nt > r->coop_threads) ? max_nt : r->coop_threads;
}

void tripi_dense27b_set_phase_threads(TriPiDense27BRunner *r, int prefill_threads, int decode_threads) {
    if (!r) return;
    atomic_store_explicit(&r->override_pf_threads,
                          (prefill_threads > 0) ? prefill_threads : 0,
                          memory_order_release);
    atomic_store_explicit(&r->override_dec_threads,
                          (decode_threads > 0) ? decode_threads : 0,
                          memory_order_release);
}

static void dense27b_apply_phase_threads(TriPiDense27BRunner *r, bool is_prefill, bool is_cpu_m1) {
    if (!r || !r->rt) return;
    int ov = is_prefill
           ? atomic_load_explicit(&r->override_pf_threads, memory_order_acquire)
           : atomic_load_explicit(&r->override_dec_threads, memory_order_acquire);
    int target = (ov > 0) ? ov : (is_cpu_m1 ? r->cpu_m1_threads : r->coop_threads);
    if (target > 0) {
        int sp = tripi_runtime_get_spawned_threads(r->rt);
        if (sp > 0 && target > sp) target = sp;
        (void)tripi_runtime_set_active_threads(r->rt, target);
    }
}

void tripi_dense27b_close(TriPiDense27BRunner *r) {
    if (!r) return;
    if (r->npu) tripi_npu_dense_close(r->npu);
    free(r);
}

void tripi_dense27b_info(const TriPiDense27BRunner *r, TriPiNpuDenseInfo *out) {
    if (r && out) *out = r->info;
}

void tripi_dense27b_stats(const TriPiDense27BRunner *r, TriPiDense27BStats *out) {
    if (!r || !out) return;
    *out = r->stats;
    if (r->npu) {
        TriPiNpuMoeStats ns;
        tripi_npu_dense_stats(r->npu, &ns);
        out->npu_jobs_submitted = ns.jobs_submitted;
        out->npu_jobs_completed = ns.jobs_completed;
    }
}

void tripi_dense27b_reset_stats(TriPiDense27BRunner *r) {
    if (!r) return;
    memset(&r->stats, 0, sizeof(r->stats));
    if (r->npu) tripi_npu_dense_reset_stats(r->npu);
}

bool tripi_dense27b_uses_cpu_m1(const TriPiDense27BRunner *r) {
    return r ? r->m1_use_cpu : false;
}

void tripi_dense27b_set_cpu_m1(TriPiDense27BRunner *r, bool use_cpu_m1) {
    if (r) r->m1_use_cpu = use_cpu_m1;
}

int tripi_dense27b_is_quarantined(const TriPiDense27BRunner *r) {
    if (!r || !r->npu) return 1;
    return tripi_npu_dense_is_quarantined(r->npu);
}

int tripi_dense27b_last_error(const TriPiDense27BRunner *r) {
    if (!r) return -1;
    int ne = r->npu ? tripi_npu_dense_last_error(r->npu) : -1;
    return r->last_error ? r->last_error : ne;
}

int tripi_dense27b_plan_chunks(const TriPiDense27BRunner *r, int n, int *out_chunks, int max_chunks) {
    if (!r || n <= 0 || !out_chunks || max_chunks <= 0) return -1;
    int count = 0;
    int rem = n;
    while (rem > 0) {
        if (count >= max_chunks) return -1;
        int picked = 0;
        for (int i = 0; i < r->n_geoms; i++) {
            if (rem >= r->geoms_desc[i]) {
                picked = r->geoms_desc[i];
                break;
            }
        }
        if (picked <= 0) picked = rem;
        out_chunks[count++] = picked;
        rem -= picked;
    }
    return count;
}

int tripi_dense27b_pick_verify_geom(const TriPiDense27BRunner *r, int n) {
    if (!r || n <= 0) return -1;
    for (int i = 0; i < r->n_geoms; i++) {
        if (r->geoms_asc[i] >= n) return r->geoms_asc[i];
    }
    return -1;
}

static void zero_pad_hin(float *va_hin, int n, int m_geom, int stride) {
    if (n >= m_geom) return;
    size_t pad_bytes = (size_t)(m_geom - n) * (size_t)stride * sizeof(float);
    memset(va_hin + (size_t)n * (size_t)stride, 0, pad_bytes);
}

static int dense27b_run_layer(
    TriPiDense27BRunner *r,
    int gi,
    int m_geom,
    int l_w,
    int l_m,
    int next_l_w,
    int n,
    int pos0,
    bool use_dual_attn,
    bool use_dual_wo
) {
    const TriPiNpuDenseInfo *in = &r->info;
    float *va_hin         = (float *)in->va_hin;
    const float *va_dout  = (const float *)in->va_dout[gi];
    const float *va_aout  = (const float *)in->va_aout[gi];
    const float *va_woout = (const float *)in->va_woout[gi];
    const int H           = in->H;
    const int FF          = in->FF;
    const int ff_npu      = in->ff_npu;
    const int an_m        = (in->attn_npu > 0 && va_aout) ? in->attn_npu_m[gi] : 0;

    double ta0 = mono_sec();
    if (use_dual_attn) {
        tripi_v4_moe_dense_attn_start(r->moe, l_m, n, pos0, va_hin);
        zero_pad_hin(va_hin, n, m_geom, H);
        if (tripi_npu_dense_submit_async(r->npu, TRIPI_NPU_DENSE_PHASE_ATTN, l_w, m_geom) != 0) {
            r->last_error = -12;
            return -12;
        }
        tripi_v4_moe_dense_attn_cpu(r->moe, l_m, n, pos0, an_m);
        double tw0 = mono_sec();
        double dt_na = tripi_npu_dense_wait(r->npu);
        double tw1 = mono_sec();
        if (dt_na < 0.0) {
            r->last_error = -13;
            return -13;
        }
        r->stats.npu_exec_s += dt_na;
        r->stats.exposed_npu_wait_s += (tw1 - tw0);

        if (use_dual_wo) {
            double two0 = mono_sec();
            tripi_v4_moe_dense_attn_finish_pre_wo(r->moe, l_m, n, pos0, an_m, va_aout, va_hin);
            zero_pad_hin(va_hin, n, m_geom, in->wo_k);
            if (tripi_npu_dense_submit_async(r->npu, TRIPI_NPU_DENSE_PHASE_WO, l_w, m_geom) != 0) {
                r->last_error = -12;
                return -12;
            }
            tripi_v4_moe_dense_attn_wo_cpu(r->moe, l_m, n, in->wo_npu);
            double tww0 = mono_sec();
            double dt_wo = tripi_npu_dense_wait(r->npu);
            double tww1 = mono_sec();
            if (dt_wo < 0.0) {
                r->last_error = -13;
                return -13;
            }
            r->stats.npu_exec_s += dt_wo;
            r->stats.exposed_npu_wait_s += (tww1 - tww0);
            r->stats.wo_s += (tww1 - two0);
            tripi_v4_moe_dense_attn_wo_merge_prep(r->moe, l_m, n, in->wo_npu, va_woout, va_hin);
        } else {
            tripi_v4_moe_dense_attn_finish_prep(r->moe, l_m, n, pos0, an_m, va_aout, va_hin);
        }
        zero_pad_hin(va_hin, n, m_geom, H);
    } else {
        tripi_v4_moe_dense_attn_prep(r->moe, l_m, n, pos0, va_hin, NULL);
        zero_pad_hin(va_hin, n, m_geom, H);
    }
    double ta1 = mono_sec();
    r->stats.attn_s += (ta1 - ta0);

    /* Phase 3: FFN (NPU [0..ff_npu) || 7x A720 [ff_npu..FF)) */
    double tb0 = mono_sec();
    if (tripi_npu_dense_submit_async(r->npu, TRIPI_NPU_DENSE_PHASE_FFN, l_w, m_geom) != 0) {
        r->last_error = -12;
        return -12;
    }
    double tc0 = mono_sec();
    tripi_v4_moe_dense_ffn_slice(r->moe, l_m, n, ff_npu, FF);
    double tc1 = mono_sec();
    r->stats.cpu_ffn_s += (tc1 - tc0);

    double dt_nf = tripi_npu_dense_wait(r->npu);
    double tb1 = mono_sec();
    if (dt_nf < 0.0) {
        r->last_error = -13;
        return -13;
    }
    r->stats.npu_exec_s += dt_nf;
    r->stats.exposed_npu_wait_s += (tb1 - tc1);
    r->stats.ffn_wall_s += (tb1 - tb0);

    if (next_l_w >= 0) {
        if (tripi_npu_dense_prefetch_async(r->npu, next_l_w) != 0) {
            r->last_error = -11;
            return -11;
        }
    }
    tripi_v4_moe_dense_merge_layer(r->moe, l_m, n, va_dout, NULL);
    r->stats.merge_s += (mono_sec() - tb1);
    r->stats.layers_run++;

    if (tripi_v4_moe_get_last_error(r->moe) != 0) {
        r->last_error = tripi_v4_moe_get_last_error(r->moe);
        return r->last_error;
    }
    return 0;
}

static int dense27b_forward_chunk_phase(
    TriPiDense27BRunner *r,
    const int32_t *ids_opt,
    const float *embeds_opt,
    int n,
    int pos0,
    bool is_prefill
) {
    if (!r || !r->npu || !r->moe || n <= 0 || (!ids_opt && !embeds_opt)) return -1;
    dense27b_apply_phase_threads(r, is_prefill, false);
    if (tripi_npu_dense_is_quarantined(r->npu)) {
        r->last_error = -2;
        return -2;
    }
    int m_geom = tripi_dense27b_pick_verify_geom(r, n);
    if (m_geom <= 0) return -1;
    int gi = tripi_npu_dense_geom_index(r->npu, m_geom);
    if (gi < 0) return -1;

    const TriPiNpuDenseInfo *in = &r->info;
    float *va_hin   = (float *)in->va_hin;
    const float *va_dout  = (const float *)in->va_dout[gi];
    const float *va_aout  = (const float *)in->va_aout[gi];
    const float *va_woout = (const float *)in->va_woout[gi];
    if (!va_hin || !va_dout) return -1;

    const int nl     = in->nl;
    const int an_m   = (in->attn_npu > 0 && va_aout) ? in->attn_npu_m[gi] : 0;
    const bool use_dual_attn = (an_m > 0);
    const bool use_dual_wo   = (use_dual_attn && in->wo_npu > 0 && in->wo_enabled[gi] && va_woout != NULL);

    if (embeds_opt) tripi_v4_moe_embed_override(r->moe, embeds_opt, n);
    else            tripi_v4_moe_embed_batch(r->moe, ids_opt, n);

    if (tripi_npu_dense_prefetch_async(r->npu, 0) != 0) {
        r->last_error = -11;
        return -11;
    }

    TriPiV4LoopResInfo lr;
    tripi_v4_moe_get_loopres_info(r->moe, &lr);

    if (!lr.active) {
        const int n_loops   = tripi_v4_moe_num_loops(r->moe);
        const int skip_norm = tripi_v4_moe_skip_loop_final_norm(r->moe);
        for (int lp = 0; lp < n_loops; lp++) {
            for (int l = 0; l < nl; l++) {
                const int next_l = (l + 1 < nl) ? (l + 1) : ((lp + 1 < n_loops) ? 0 : -1);
                int rc = dense27b_run_layer(r, gi, m_geom, l, lp * nl + l, next_l,
                                            n, pos0, use_dual_attn, use_dual_wo);
                if (rc != 0) return rc;
                tripi_v4_moe_apply_relay_if_needed(r->moe, l, n);
            }
            if (lp + 1 < n_loops && !skip_norm) {
                tripi_v4_moe_apply_inter_loop_norm(r->moe, n);
            }
        }
        tripi_v4_moe_capture_final_aux(r->moe, n);
    } else {
        const int loop_start = lr.loop_start;
        const int loop_end   = lr.loop_end;
        const int R          = lr.num_loops;
        const int num_sb     = lr.num_sb;
        const int core_len   = loop_end - loop_start;

        tripi_v4_moe_capture_aux_at(r->moe, 0, n);

        /* 1. Prelude: physical layers [0, loop_start) */
        for (int l = 0; l < loop_start; l++) {
            int rc = dense27b_run_layer(r, gi, m_geom, l, l, l + 1, n, pos0, use_dual_attn, use_dual_wo);
            if (rc != 0) return rc;
            tripi_v4_moe_capture_aux_at(r->moe, l + 1, n);
        }
        if (tripi_v4_moe_loopres_store_bank(r->moe, 0, n) != 0) {
            r->last_error = -14;
            return -14;
        }

        /* 2. Recurrent core pass r == 1 (physical state slots) */
        for (int sb = 0; sb < num_sb; sb++) {
            const int sb_base = loop_start + 4 * sb;
            for (int k = 0; k < 4; k++) {
                const int l = sb_base + k;
                const int next_l = (l + 1 < loop_end) ? (l + 1) : loop_start;
                int rc = dense27b_run_layer(r, gi, m_geom, l, l, next_l, n, pos0, use_dual_attn, use_dual_wo);
                if (rc != 0) return rc;
            }
            if (tripi_v4_moe_loopres_store_bank(r->moe, 1 + sb, n) != 0) {
                r->last_error = -14;
                return -14;
            }
        }

        /* 3. Recurrent core passes r = 2..R (LoopRes routing + A_FULL virtual state slots) */
        for (int pass = 2; pass <= R; pass++) {
            for (int sb = 0; sb < num_sb; sb++) {
                if (!lr.granularity_loop || sb == 0) {
                    if (tripi_v4_moe_loopres_route(r->moe, pass, sb, n) != 0) {
                        r->last_error = -14;
                        return -14;
                    }
                }
                const int sb_base = loop_start + 4 * sb;
                for (int k = 0; k < 4; k++) {
                    const int l   = sb_base + k;
                    const int l_m = nl + (pass - 2) * core_len + (l - loop_start);
                    const int next_l = (l + 1 < loop_end) ? (l + 1)
                                     : ((pass < R) ? loop_start
                                     : ((loop_end < nl) ? loop_end : -1));
                    int rc = dense27b_run_layer(r, gi, m_geom, l, l_m, next_l, n, pos0, use_dual_attn, use_dual_wo);
                    if (rc != 0) return rc;
                    if (pass == R && (l + 1) < loop_end) {
                        tripi_v4_moe_capture_aux_at(r->moe, l + 1, n);
                    }
                }
                if (tripi_v4_moe_loopres_store_bank(r->moe, 1 + (pass - 1) * num_sb + sb, n) != 0) {
                    r->last_error = -14;
                    return -14;
                }
            }
            if (pass == R && lr.exit_attn) {
                if (tripi_v4_moe_loopres_route(r->moe, pass, num_sb, n) != 0) {
                    r->last_error = -14;
                    return -14;
                }
            }
            if (pass == R) {
                tripi_v4_moe_capture_aux_at(r->moe, loop_end, n);
            }
        }

        /* 4. Coda: physical layers [loop_end, nl) */
        for (int l = loop_end; l < nl; l++) {
            int rc = dense27b_run_layer(r, gi, m_geom, l, l, (l + 1 < nl) ? (l + 1) : -1,
                                        n, pos0, use_dual_attn, use_dual_wo);
            if (rc != 0) return rc;
            tripi_v4_moe_capture_aux_at(r->moe, l + 1, n);
        }
    }

    r->stats.chunks_run++;
    return 0;
}

int tripi_dense27b_forward_chunk(
    TriPiDense27BRunner *r,
    const int32_t *ids_opt,
    const float *embeds_opt,
    int n,
    int pos0
) {
    return dense27b_forward_chunk_phase(r, ids_opt, embeds_opt, n, pos0, true);
}

int tripi_dense27b_prefill(
    TriPiDense27BRunner *r,
    const int32_t *ids_opt,
    const float *embeds_opt,
    int n,
    int pos0,
    float *out_x_raw,
    float *out_h_norm,
    float *out_all_h_opt,
    float *out_all_aux_opt,
    int n_aux
) {
    if (!r || !r->moe || n <= 0 || (!ids_opt && !embeds_opt)) return -1;
    int chunks[1024];
    int nc = tripi_dense27b_plan_chunks(r, n, chunks, 1024);
    if (nc <= 0) return -1;

    const int H = r->info.H;
    int done = 0;
    int last_cur = 0;
    for (int ci = 0; ci < nc; ci++) {
        int cur = chunks[ci];
        int rc = dense27b_forward_chunk_phase(
            r,
            ids_opt    ? (ids_opt + done) : NULL,
            embeds_opt ? (embeds_opt + (size_t)done * (size_t)H) : NULL,
            cur,
            pos0 + done,
            true
        );
        if (rc != 0) return rc;
        if (out_all_h_opt) {
            tripi_v4_moe_get_all_h_norm(r->moe, cur, out_all_h_opt + (size_t)done * (size_t)H);
        }
        if (out_all_aux_opt && n_aux > 0) {
            tripi_v4_moe_get_aux(r->moe, out_all_aux_opt + (size_t)done * (size_t)n_aux * (size_t)H, cur);
        }
        done += cur;
        last_cur = cur;
    }

    if (out_x_raw || out_h_norm) {
        tripi_v4_moe_get_last_x(r->moe, last_cur, out_x_raw, out_h_norm);
    }
    const char *prof_env = getenv("TRIPI_D27_PROFILE");
    if (prof_env && atoi(prof_env) != 0) {
        fprintf(stderr,
                "[tripi_d27_prof] n=%d attn=%.1fms (wo=%.1fms) ffn_wall=%.1fms (cpu_ffn=%.1fms) "
                "merge=%.1fms npu_exec=%.1fms exposed_wait=%.1fms\n",
                n, r->stats.attn_s * 1e3, r->stats.wo_s * 1e3, r->stats.ffn_wall_s * 1e3,
                r->stats.cpu_ffn_s * 1e3, r->stats.merge_s * 1e3,
                r->stats.npu_exec_s * 1e3, r->stats.exposed_npu_wait_s * 1e3);
    }
    return 0;
}

int tripi_dense27b_body_step(
    TriPiDense27BRunner *r,
    int32_t tok,
    int pos,
    float *out_x_raw,
    float *out_h_norm
) {
    if (!r || !r->moe) return -1;
    if (r->m1_use_cpu) {
        dense27b_apply_phase_threads(r, false, true);
        tripi_v4_moe_body_step(r->moe, tok, pos, out_x_raw, out_h_norm);
        return tripi_v4_moe_get_last_error(r->moe);
    }
    int rc = dense27b_forward_chunk_phase(r, &tok, NULL, 1, pos, false);
    if (rc != 0) return rc;
    if (out_x_raw || out_h_norm) {
        tripi_v4_moe_get_last_x(r->moe, 1, out_x_raw, out_h_norm);
    }
    return 0;
}

int tripi_dense27b_verify_body(
    TriPiDense27BRunner *r,
    const int32_t *toks,
    int m_ver,
    int pos0,
    float *out_h_all
) {
    if (!r || !r->moe || !toks || m_ver <= 0 || !out_h_all) return -1;
    if (tripi_dense27b_pick_verify_geom(r, m_ver) < 0) return -1;

    if (tripi_v4_moe_set_spec_capture(r->moe, 1, m_ver) != 0) {
        r->last_error = -12;
        return -12;
    }
    int rc = dense27b_forward_chunk_phase(r, toks, NULL, m_ver, pos0, false);
    (void)tripi_v4_moe_set_spec_capture(r->moe, 0, 0);
    if (rc != 0) return rc;

    tripi_v4_moe_get_all_h_norm(r->moe, m_ver, out_h_all);
    return 0;
}

int tripi_dense27b_batch_forward(
    TriPiDense27BRunner *r,
    int B,
    const int32_t *slot_ids,
    const int32_t *pos0s,
    const int32_t *lens,
    const int32_t *flat_ids,
    int is_verify,
    int emit_all_h,
    float *out_h_final_opt,
    int32_t *out_argmax_opt
) {
    if (!r || !r->npu || !r->moe || B <= 0 || !slot_ids || !pos0s || !lens || !flat_ids) return -1;
    if (tripi_npu_dense_is_quarantined(r->npu)) {
        r->last_error = -2;
        return -2;
    }
    int total_n = 0;
    for (int b = 0; b < B; b++) {
        if (lens[b] <= 0) return -1;
        total_n += lens[b];
    }
    int m_geom = tripi_dense27b_pick_verify_geom(r, total_n);
    if (m_geom <= 0) return -1;
    int gi = tripi_npu_dense_geom_index(r->npu, m_geom);
    if (gi < 0) return -1;

    const TriPiNpuDenseInfo *in = &r->info;
    float *va_hin        = (float *)in->va_hin;
    const float *va_dout = (const float *)in->va_dout[gi];
    if (!va_hin || !va_dout) return -1;

    const bool is_prefill = (!is_verify && total_n > B);
    dense27b_apply_phase_threads(r, is_prefill, false);
    int brc = tripi_v4_moe_batch_begin(r->moe, B, slot_ids, pos0s, lens, flat_ids, is_verify);
    if (brc != total_n) return (brc < 0) ? brc : -1;

    const int nl     = in->nl;
    const int H      = in->H;
    const int FF     = in->FF;
    const int ff_npu = in->ff_npu;

    if (tripi_npu_dense_prefetch_async(r->npu, 0) != 0) {
        r->last_error = -11;
        return -11;
    }

    for (int l = 0; l < nl; l++) {
        double ta0 = mono_sec();
        tripi_v4_moe_batch_attn_prep(r->moe, l, B, slot_ids, pos0s, lens, is_verify, va_hin);
        zero_pad_hin(va_hin, total_n, m_geom, H);
        r->stats.attn_s += (mono_sec() - ta0);

        double tb0 = mono_sec();
        if (tripi_npu_dense_submit_async(r->npu, TRIPI_NPU_DENSE_PHASE_FFN, l, m_geom) != 0) {
            r->last_error = -12;
            return -12;
        }
        double tc0 = mono_sec();
        tripi_v4_moe_dense_ffn_slice(r->moe, l, total_n, ff_npu, FF);
        double tc1 = mono_sec();
        r->stats.cpu_ffn_s += (tc1 - tc0);

        double dt_nf = tripi_npu_dense_wait(r->npu);
        double tb1 = mono_sec();
        if (dt_nf < 0.0) {
            r->last_error = -13;
            return -13;
        }
        r->stats.npu_exec_s += dt_nf;
        r->stats.exposed_npu_wait_s += (tb1 - tc1);
        r->stats.ffn_wall_s += (tb1 - tb0);

        if (l + 1 < nl) {
            if (tripi_npu_dense_prefetch_async(r->npu, l + 1) != 0) {
                r->last_error = -11;
                return -11;
            }
        }
        tripi_v4_moe_dense_merge_layer(r->moe, l, total_n, va_dout, NULL);
        r->stats.merge_s += (mono_sec() - tb1);
        r->stats.layers_run++;
        if (tripi_v4_moe_get_last_error(r->moe) != 0) {
            r->last_error = tripi_v4_moe_get_last_error(r->moe);
            return r->last_error;
        }
    }

    tripi_v4_moe_batch_end(r->moe, B, slot_ids, pos0s, lens, is_verify, emit_all_h, out_h_final_opt, out_argmax_opt);
    return 0;
}
