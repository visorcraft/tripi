/*
 * test_engine_spec.c - Engine safety, planner, pack cache, speculative decoding, stop matching, and sampler tests.
 */
#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <malloc.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tripi_cpu_topo.h"
#include "tripi_drafter.h"
#include "tripi_engine_c.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_npu.h"
#include "tripi_pack_cache.h"
#include "tripi_pld.h"
#include "tripi_safetensors.h"
#include "tripi_scheduler.h"
#include "tripi_stop_match.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"
#include "test_harness.h"

struct TriPiV4Moe *tripi_engine_v4_moe(TriPiEngine *eng);

/* ============================================================================
 * 7. Dense GQA & MoE Parallel-Packed Inference Determinism Tests
 * ============================================================================ */
int test_inference_determinism(void) {
    char root[512], path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(path, sizeof(path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);
    if (!path_is_file(path)) { g_skip++; return 0; }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path = path;
    cfg.tmax      = 512;
    cfg.n_threads = 8;

    TriPiEngine *eng = tripi_engine_create(&cfg);
    EXPECT(eng != NULL, "create ERNIE engine");
    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    const char *prompt = "Write a concise C function to compute factorial:\n\n```c\n";
    int32_t *pids = NULL;
    int32_t np = tripi_tok_encode(tok, prompt, strlen(prompt), -1, true, &pids);
    EXPECT(np > 4, "encode prompt");

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new = 32;
    gp.temperature = 0.0f;

    int32_t *ids1 = NULL, *ids2 = NULL;
    int n1 = 0, n2 = 0;
    TriPiGenStats st1, st2;
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids1, &n1, &st1) == 0, "gen run 1");
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids2, &n2, &st2) == 0, "gen run 2");
    EXPECT(n1 >= 8 && n1 == n2 && memcmp(ids1, ids2, (size_t)n1 * sizeof(int32_t)) == 0,
           "greedy runs must be 100%% bit-exact (n1=%d n2=%d)", n1, n2);
    EXPECT(st1.decode_tps > 20.0, "ERNIE decode_tps=%.2f too low", st1.decode_tps);

    /* Fixed-seed stochastic sampling reproducibility */
    gp.temperature = 0.8f;
    gp.seed = 1337ULL;
    free(ids1); free(ids2); ids1 = ids2 = NULL;
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids1, &n1, &st1) == 0, "sample run 1");
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids2, &n2, &st2) == 0, "sample run 2");
    EXPECT(n1 == n2 && memcmp(ids1, ids2, (size_t)n1 * sizeof(int32_t)) == 0, "seeded sampling reproducible");

    free(ids1); free(ids2); free(pids);
    tripi_engine_destroy(eng);

    /* Also verify LFM2 parallel 8-thread packed-attn + packed-experts load & decode! */
    snprintf(path, sizeof(path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (path_is_file(path)) {
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = path;
        cfg.tmax      = 512;
        cfg.n_threads = 8;
        eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "create LFM2 engine");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        fprintf(stderr, "    [LFM2 parallel-pack load=%.2fs]\n", info.load_s);
        pids = NULL;
        np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), -1, true, &pids);
        tripi_gen_params_default(&gp);
        gp.max_new = 24;
        ids1 = ids2 = NULL;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids1, &n1, &st1) == 0, "LFM2 gen 1");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &ids2, &n2, &st2) == 0, "LFM2 gen 2");
        EXPECT(n1 == n2 && memcmp(ids1, ids2, (size_t)n1 * sizeof(int32_t)) == 0, "LFM2 bit-exact");
        free(ids1); free(ids2); free(pids);
        tripi_engine_destroy(eng);
    }
    return 0;
}


int test_engine_safety_0a(void) {
    char root[512], ernie_p[1024], cpm_p[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(ernie_p, sizeof(ernie_p), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);
    snprintf(cpm_p,   sizeof(cpm_p),   "%s/bench_models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", root);
    if (!path_is_file(ernie_p)) {
        g_skip++;
        return 0;
    }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path = ernie_p;
    cfg.tmax      = 256;
    cfg.n_threads = 6;
    TriPiEngine *e1 = tripi_engine_create(&cfg);
    EXPECT(e1 != NULL, "load ERNIE for 0A safety tests");

    /* 1. R1 instance-backed backends allow two simultaneous same-family CPU engines */
    TriPiEngine *e2 = tripi_engine_create(&cfg);
    EXPECT(e2 != NULL, "R1 simultaneous same-family CPU engine must succeed");
    tripi_engine_destroy(e2);

    /* 2. Status/token separation: headless prefill returns rc=0 with tok=-1 and last_error=0 */
    int32_t pids[4] = { 1, 2, 3, 4 };
    int32_t tok = 999;
    int rc = tripi_engine_prefill_ex(e1, pids, 4, 0, false, NULL, &tok);
    EXPECT(rc == 0 && tok == -1 && tripi_engine_last_error(e1) == 0,
           "headless prefill_ex must return rc=0, tok=-1, last_error=0 (got rc=%d tok=%d)", rc, tok);

    rc = tripi_engine_prefill_ex(e1, pids, 4, 0, true, NULL, &tok);
    EXPECT(rc == 0 && tok >= 0 && tripi_engine_last_error(e1) == 0,
           "headed prefill_ex must return valid token (got rc=%d tok=%d)", rc, tok);

    int32_t nt = -1;
    rc = tripi_engine_step_ex(e1, tok, 4, NULL, &nt);
    EXPECT(rc == 0 && nt >= 0 && tripi_engine_last_error(e1) == 0,
           "step_ex must succeed with valid token");

    tripi_engine_destroy(e1);

    /* After destroy, family slot is released cleanly */
    e2 = tripi_engine_create(&cfg);
    EXPECT(e2 != NULL, "family ownership released after destroy");
    tripi_engine_destroy(e2);

    /* 3. MiniCPM5 TOPK=16 > P.nt=8 ordinary vs continuous-batching M=1 parity */
    if (path_is_file(cpm_p)) {
        TriPiEngineConfig mcfg;
        tripi_engine_config_default(&mcfg);
        mcfg.gguf_path = cpm_p;
        mcfg.tmax      = 128;
        mcfg.n_threads = 8;
        TriPiEngine *me = tripi_engine_create(&mcfg);
        EXPECT(me != NULL, "load MiniCPM5 for TOPK=16 batch parity");
        TriPiEngineInfo mi;
        tripi_engine_info(me, &mi);
        EXPECT(mi.TOPK == 16 && mi.can_batch, "MiniCPM5 TOPK=16 and can_batch=true");

        int32_t prompt[4] = { 10, 20, 30, 40 };
        int32_t ord_t0 = -1, ord_t1 = -1;
        tripi_engine_reset(me);
        EXPECT(tripi_engine_prefill_ex(me, prompt, 4, 0, true, NULL, &ord_t0) == 0, "MiniCPM5 ordinary prefill");
        EXPECT(tripi_engine_step_ex(me, ord_t0, 4, NULL, &ord_t1) == 0, "MiniCPM5 ordinary M=1 step");

        /* Run exact same prompt + M=1 step via continuous-batching executor (slot 0) */
        EXPECT(tripi_engine_bind_context(me) == 0, "bind MiniCPM5 context");
        TriPiV4Moe *m = tripi_engine_v4_moe(me);
        EXPECT(m != NULL, "MiniCPM5 v4_moe handle");
        tripi_v4_moe_slot_reset(m, 0);
        int32_t slots[1] = { 0 }, pos0s[1] = { 0 }, lens[1] = { 4 }, b_arg[4] = { -1, -1, -1, -1 }, b_t1 = -1;
        EXPECT(tripi_v4_moe_batch_forward(m, 1, slots, pos0s, lens, prompt, 0, b_arg, NULL) == 0,
               "MiniCPM5 batch prefill");
        int32_t b_t0 = b_arg[3];
        pos0s[0] = 4; lens[0] = 1;
        EXPECT(tripi_v4_moe_batch_forward(m, 1, slots, pos0s, lens, &b_t0, 0, &b_t1, NULL) == 0,
               "MiniCPM5 batch M=1 step");
        EXPECT(b_t0 == ord_t0 && b_t1 == ord_t1,
               "MiniCPM5 TOPK=16 ordinary vs batch M=1 must match exactly (ord=%d/%d batch=%d/%d)",
               ord_t0, ord_t1, b_t0, b_t1);
        tripi_engine_unbind_context(me);
        tripi_engine_destroy(me);
    }
    return 0;
}

int test_planner_policy_mem_0c(void) {
    /* 1. Signed TriPiPolicy ABI: zero-init == OFF, invalid values rejected */
    TriPiEngineConfig zcfg;
    memset(&zcfg, 0, sizeof(zcfg));
    EXPECT(zcfg.npu_policy == TRIPI_POLICY_OFF, "zero-init npu_policy must be OFF");
    EXPECT(zcfg.gpu_head_policy == TRIPI_POLICY_OFF, "zero-init gpu_head_policy must be OFF");
    EXPECT(zcfg.bounded_kv_policy == TRIPI_POLICY_OFF, "zero-init bounded_kv_policy must be OFF");
    EXPECT(!tripi_policy_valid(2) && !tripi_policy_valid(-2) && !tripi_policy_valid(42),
           "invalid TriPiPolicy values must fail validation");
    EXPECT(tripi_policy_resolve(TRIPI_POLICY_AUTO, true) == true, "AUTO true");
    EXPECT(tripi_policy_resolve(TRIPI_POLICY_AUTO, false) == false, "AUTO false");
    EXPECT(tripi_policy_resolve(TRIPI_POLICY_OFF, true) == false, "OFF overrides default");
    EXPECT(tripi_policy_resolve(TRIPI_POLICY_ON, false) == true, "ON overrides default");

    /* 2. Phase-dependent CPU affinity roles (non-overlapping dedicated cores) */
    TriPiCpuPlan p_tiny, p_moe, p_coop;
    tripi_planner_select_cpus(TRIPI_CPU_PHASE_TINY_DENSE, 0, &p_tiny);
    tripi_planner_select_cpus(TRIPI_CPU_PHASE_MOE_DECODE, 0, &p_moe);
    tripi_planner_select_cpus(TRIPI_CPU_PHASE_COOP_3WAY,  0, &p_coop);
    EXPECT(p_tiny.n_threads >= 1 && p_moe.n_threads >= 1 && p_coop.n_threads >= 1, "valid CPU plans");

    /* The planner falls back to device-tree IDs when topology detection fails. */
    const TriPiCpuTopo *topo = tripi_cpu_topo();
    if (p_moe.is_cix_p1 && topo->valid) {
        EXPECT(p_coop.n_threads == 7 && p_coop.cpu_ids[0] == tripi_cpu_topo()->workers[0], "CIX P1 coop uses 7x A720 (device tree: {9..11,5..8})");
    } else if (p_moe.is_cix_p1) {
        EXPECT(p_coop.n_threads == 7 && p_coop.cpu_ids[0] == 9, "CIX P1 coop uses the device-tree fallback");
    }
    if (p_moe.is_cix_p1) {
        EXPECT(p_tiny.n_threads == 6, "CIX P1 tiny dense uses 6x A720");
        EXPECT(p_moe.n_threads == 8, "CIX P1 MoE uses 8x A720");
        EXPECT(p_moe.vk_submit_cpu != p_moe.npu_host_cpu, "Vulkan and NPU host CPUs must not collide");
        EXPECT(p_coop.npu_host_cpu == (topo->valid ? topo->host : 0) && p_coop.vk_submit_cpu == (topo->valid ? topo->vk : 1), "3-way coop NPU host and Vulkan submit follow the detected layout (device tree: cpu0, cpu1)");
    }

    /* 2b. Phase 8 F9: zero-overhead active thread shrink/grow switching (parked tid >= active_nt) */
    {
        TriPiRuntimeConfig rcfg;
        memset(&rcfg, 0, sizeof(rcfg));
        rcfg.abi_version  = TRIPI_V4_ABI_VERSION;
        rcfg.struct_size  = sizeof(rcfg);
        rcfg.worker_count = 4;
        for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) rcfg.cpu_ids[i] = -1;
        TriPiRuntime *rt = NULL;
        EXPECT(tripi_runtime_create(&rcfg, &rt) == TRIPI_OK && rt != NULL, "F9 init 4-thread runtime");
        EXPECT(tripi_runtime_get_spawned_threads(rt) == 4 && tripi_runtime_get_active_threads(rt) == 4, "F9 spawned=4 active=4");
        float *w = (float *)calloc(128u * 64u, sizeof(float));
        float *x = (float *)calloc(64u, sizeof(float));
        float *y4 = (float *)calloc(128u, sizeof(float));
        float *y2 = (float *)calloc(128u, sizeof(float));
        float *y4b = (float *)calloc(128u, sizeof(float));
        EXPECT(w && x && y4 && y2 && y4b, "F9 alloc");
        for (int i = 0; i < 128 * 64; i++) w[i] = (float)((i % 19) - 9) * 0.05f;
        for (int i = 0; i < 64; i++) x[i] = (float)((i % 11) - 5) * 0.1f;
        (void)tripi_v4_test_matvec(rt, (const uint8_t *)w, 0, 128, 64, x, y4, 1);
        EXPECT(tripi_runtime_set_active_threads(rt, 2) == 2 && tripi_runtime_get_active_threads(rt) == 2, "F9 shrink 4->2");
        (void)tripi_v4_test_matvec(rt, (const uint8_t *)w, 0, 128, 64, x, y2, 1);
        EXPECT(tripi_runtime_set_active_threads(rt, 4) == 4 && tripi_runtime_get_active_threads(rt) == 4, "F9 grow 2->4");
        (void)tripi_v4_test_matvec(rt, (const uint8_t *)w, 0, 128, 64, x, y4b, 1);
        for (int i = 0; i < 128; i++) {
            EXPECT(fabsf(y4[i] - y2[i]) < 1e-4f && fabsf(y4[i] - y4b[i]) < 1e-4f,
                   "F9 phase-thread matvec mismatch at %d", i);
        }
        tripi_runtime_destroy(rt);
        free(w); free(x); free(y4); free(y2); free(y4b);
    }

    /* 3. Deduplicated physical memory ledger (CMA never double-subtracted from MemAvailable) */
    TriPiMemLedger led;
    tripi_mem_ledger_init(&led);
    EXPECT(led.mem_total_bytes > 0 && led.mem_avail_bytes > 0, "live /proc/meminfo read");
    TriPiMemLedger sim;
    memset(&sim, 0, sizeof(sim));
    sim.mem_total_bytes       = 32ULL << 30;
    sim.mem_avail_bytes       = 10ULL << 30;
    sim.cma_total_bytes       = 640ULL << 20;
    sim.cma_free_bytes        = 512ULL << 20;
    sim.safety_headroom_bytes = 2560ULL << 20; /* 2.5 GiB */
    EXPECT(tripi_mem_ledger_can_admit(&sim, 7ULL << 30, 400ULL << 20), "7GiB host + 400MiB CMA fits");
    EXPECT(!tripi_mem_ledger_can_admit(&sim, 7ULL << 30, 500ULL << 20), "500MiB CMA exceeds 512-32 reserve");
    EXPECT(!tripi_mem_ledger_can_admit(&sim, 8ULL << 30, 0), "8GiB host exceeds 10-2.5GiB headroom");

    /* 3b. Phase 8 B6: calibrated simultaneous-load bandwidth profile & piecewise critical-path model */
    {
        TriPiBwProfile cix, gen;
        tripi_planner_init_bw_profile(true, &cix);
        tripi_planner_init_bw_profile(false, &gen);
        EXPECT(cix.calibrated_cix_p1 && !gen.calibrated_cix_p1, "B6 profile flags");
        /* Asymmetric contention: GPU suffers far more under CPU load than NPU does */
        EXPECT(cix.bw_gbps[1][TRIPI_DEV_CPU | TRIPI_DEV_GPU] < cix.bw_gbps[1][TRIPI_DEV_GPU] * 0.30,
               "B6 GPU QoS throttling under CPU load captured");
        EXPECT(cix.bw_gbps[2][TRIPI_DEV_CPU | TRIPI_DEV_NPU] > cix.bw_gbps[2][TRIPI_DEV_NPU] * 0.90,
               "B6 NPU holds >90%% BW under CPU load");
        /* Piecewise overlap model matches measured 570.4MB Q8 head sweep:
         * 50/50 split must predict SLOWER than CPU-only due to GPU QoS throttling, while ~10-16% wins. */
        double full_q8 = 131072.0 * (4096.0 + 128.0 * 2.0);
        TriPiOpWorkload w0, w12, w50;
        memset(&w0, 0, sizeof(w0));
        w0.phase = TRIPI_PHASE_DECODE; w0.kernel_class = TRIPI_KERNEL_HEAD; w0.batch_m = 1;
        w0.cpu_threads = 8; w0.cpu_bytes = full_q8; w0.cpu_bw_scale = 0.95;
        w12 = w0; w12.cpu_threads = 7; w12.cpu_bytes = full_q8 * 0.88; w12.gpu_bytes = full_q8 * 0.12; w12.reduce_ms = 0.03;
        w50 = w0; w50.cpu_threads = 7; w50.cpu_bytes = full_q8 * 0.50; w50.gpu_bytes = full_q8 * 0.50; w50.reduce_ms = 0.03;
        TriPiPlacementEst e0 = tripi_planner_estimate_op(&cix, &w0);
        TriPiPlacementEst e12 = tripi_planner_estimate_op(&cix, &w12);
        TriPiPlacementEst e50 = tripi_planner_estimate_op(&cix, &w50);
        EXPECT(e12.total_ms < e0.total_ms, "B6 ~12%% GPU head split beats CPU-only (%.2f vs %.2f)", e12.total_ms, e0.total_ms);
        EXPECT(e50.total_ms > e0.total_ms, "B6 naive 50%% GPU head split loses to CPU-only (%.2f vs %.2f)", e50.total_ms, e0.total_ms);
        double h_cpu = 0.0, h_best = 0.0;
        float rec_big = tripi_planner_recommend_gpu_head_frac(&cix, full_q8, full_q8, 1, 0.95, &h_cpu, &h_best);
        EXPECT(rec_big >= 0.08f && rec_big <= 0.18f && h_best < h_cpu,
               "B6 recommends ~10-16%% GPU head split on large Q8 head (got %.2f)", rec_big);
        /* Tiny head (ERNIE 112 MB): fixed GPU launch overhead outweighs gain -> recommend 0.0 */
        float rec_small = tripi_planner_recommend_gpu_head_frac(&cix, 112e6, 112e6, 1, 0.95, NULL, NULL);
        EXPECT(rec_small == 0.0f, "B6 disables GPU head on small 112MB head (got %.2f)", rec_small);
        /* Generic non-CIX host never enables CIX-calibrated GPU head split */
        EXPECT(tripi_planner_recommend_gpu_head_frac(&gen, full_q8, full_q8, 1, 0.95, NULL, NULL) == 0.0f,
               "B6 generic host returns 0.0");
        /* Sub-4-bit Dense M=1 (Loyal-6GB TQ1_0 56.8MB vs Q4T 137.8MB at f=0.573) stays CPU-only */
        EXPECT(!tripi_planner_recommend_npu_m1(&cix, 56.8e6, 137.8e6, 0.573, 0.80),
               "B6 keeps sub-4-bit Loyal-6GB M=1 decode on CPU 8T");
        /* MoE prefill split_e: M=1..15 returns 0 (B7), M=16/48 Qwen4-RCO recommends 48..96 (not 128) */
        EXPECT(tripi_planner_recommend_moe_split_e(&cix, 256, 8, 1.48e6, 1.62e6, 3.146e6, 1, 0.82) == 0,
               "B6 M=1 MoE keeps split_e=0");
        EXPECT(tripi_planner_recommend_moe_split_e(&cix, 256, 8, 1.48e6, 1.62e6, 3.146e6, 15, 0.82) == 0,
               "B6 M=15 MoE stays CPU-only");
        int se_q4_16 = tripi_planner_recommend_moe_split_e(&cix, 256, 8, 1.48e6, 1.62e6, 3.146e6, 16, 0.82);
        int se_q4 = tripi_planner_recommend_moe_split_e(&cix, 256, 8, 1.48e6, 1.62e6, 3.146e6, 48, 0.82);
        EXPECT(se_q4_16 >= 0 && se_q4 >= 48 && se_q4 <= 96,
               "B6 Qwen4-RCO prefill split_e valid (m16=%d m48=%d)", se_q4_16, se_q4);

        /* Analytical exact piecewise 2-device & 3-device overlap + compute-only + zero-work checks */
        TriPiOpWorkload zw;
        memset(&zw, 0, sizeof(zw));
        TriPiPlacementEst ez = tripi_planner_estimate_op(&cix, &zw);
        EXPECT(ez.total_ms == 0.0 && ez.cpu_ms == 0.0 && ez.gpu_ms == 0.0 && ez.npu_ms == 0.0,
               "B6 zero-work returns 0.0");

        /* Compute-only (bytes=0, ops>0): must NOT be dropped to 0.0; default cpu_threads==0 == 8T */
        TriPiOpWorkload co0, co8;
        memset(&co0, 0, sizeof(co0));
        co0.kernel_class = TRIPI_KERNEL_DENSE_FFN;
        co0.batch_m = 16;
        co0.cpu_ops = 640e9; /* 640 GFLOP at 8T: 560*(8/7) = 640 GOPS -> 1000.0 ms + 0.04 launch */
        co8 = co0; co8.cpu_threads = 8;
        TriPiPlacementEst eco0 = tripi_planner_estimate_op(&cix, &co0);
        TriPiPlacementEst eco8 = tripi_planner_estimate_op(&cix, &co8);
        EXPECT(fabs(eco0.cpu_ms - 1000.04) < 0.05 && fabs(eco0.cpu_ms - eco8.cpu_ms) < 1e-6,
               "B6 compute-only + default 8T consistency (%.3f vs %.3f)", eco0.cpu_ms, eco8.cpu_ms);

        /* Analytical 2-device piecewise tail acceleration: CPU finishes at t_c, GPU accelerates to ISO */
        TriPiBwProfile syn;
        memset(&syn, 0, sizeof(syn));
        syn.calibrated_cix_p1 = true;
        syn.cpu_8t_iso_gbps = 40.0;
        syn.bw_gbps[0][TRIPI_DEV_CPU] = 40.0;
        syn.bw_gbps[0][TRIPI_DEV_CPU | TRIPI_DEV_GPU] = 40.0;
        syn.bw_gbps[0][TRIPI_DEV_CPU | TRIPI_DEV_NPU] = 40.0;
        syn.bw_gbps[0][TRIPI_DEV_CPU | TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 30.0;
        syn.bw_gbps[1][TRIPI_DEV_GPU] = 20.0;
        syn.bw_gbps[1][TRIPI_DEV_CPU | TRIPI_DEV_GPU] = 5.0;
        syn.bw_gbps[1][TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 10.0;
        syn.bw_gbps[1][TRIPI_DEV_CPU | TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 5.0;
        syn.bw_gbps[2][TRIPI_DEV_NPU] = 20.0;
        syn.bw_gbps[2][TRIPI_DEV_CPU | TRIPI_DEV_NPU] = 20.0;
        syn.bw_gbps[2][TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 20.0;
        syn.bw_gbps[2][TRIPI_DEV_CPU | TRIPI_DEV_GPU | TRIPI_DEV_NPU] = 20.0;
        syn.launch_ms[1][TRIPI_KERNEL_HEAD] = 1.0;
        /* CPU: 200 MB @ 40 = 5.0ms. GPU: launch 1.0ms, during [1..5] reads 4*5=20MB, rem 40MB @ 20 = 2.0ms -> 7.0ms */
        TriPiOpWorkload a2;
        memset(&a2, 0, sizeof(a2));
        a2.kernel_class = TRIPI_KERNEL_HEAD; a2.batch_m = 1; a2.cpu_threads = 7;
        a2.cpu_bytes = 200e6; a2.gpu_bytes = 60e6;
        TriPiPlacementEst ea2 = tripi_planner_estimate_op(&syn, &a2);
        EXPECT(fabs(ea2.cpu_ms - 5.0) < 1e-4 && fabs(ea2.gpu_ms - 7.0) < 1e-4 && fabs(ea2.total_ms - 7.0) < 1e-4,
               "B6 analytical 2-device piecewise overlap (cpu=%.4f gpu=%.4f)", ea2.cpu_ms, ea2.gpu_ms);
        /* Simultaneous 3-device completion: CPU 60MB @ 30=2.0ms, GPU 10MB @ 5=2.0ms (launch 0), NPU 40MB @ 20=2.0ms */
        syn.launch_ms[1][TRIPI_KERNEL_HEAD] = 0.0;
        TriPiOpWorkload a3;
        memset(&a3, 0, sizeof(a3));
        a3.kernel_class = TRIPI_KERNEL_HEAD; a3.batch_m = 1; a3.cpu_threads = 7;
        a3.cpu_bytes = 60e6; a3.gpu_bytes = 10e6; a3.npu_bytes = 40e6;
        TriPiPlacementEst ea3 = tripi_planner_estimate_op(&syn, &a3);
        EXPECT(fabs(ea3.cpu_ms - 2.0) < 1e-4 && fabs(ea3.gpu_ms - 2.0) < 1e-4 && fabs(ea3.npu_ms - 2.0) < 1e-4,
               "B6 simultaneous 3-device completion (%.4f/%.4f/%.4f)", ea3.cpu_ms, ea3.gpu_ms, ea3.npu_ms);
    }

    /* 4. Engine integration: invalid policy rejection + tiny dense 6-thread auto + stochastic body-only parity */
    char root[512], ernie_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(ernie_path, sizeof(ernie_path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);
    if (path_is_file(ernie_path)) {
        TriPiEngineConfig bad;
        tripi_engine_config_default(&bad);
        bad.gguf_path = ernie_path;
        bad.npu_policy = 7;
        EXPECT(tripi_engine_create(&bad) == NULL, "invalid npu_policy=7 must reject");

        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = ernie_path;
        cfg.tmax = 256;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load ERNIE for 0C check");
        const TriPiResolvedPlan *pl = tripi_engine_plan(eng);
        EXPECT(pl != NULL, "plan present");
        if (pl->cpu.is_cix_p1) {
            EXPECT(pl->cpu.n_threads == 6, "ERNIE auto-selected 6 threads on CIX P1");
        }

        const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
        int32_t *pids = NULL;
        int32_t np = tripi_tok_encode(tok, "Cache locality on ARM:", 22, -1, true, &pids);
        EXPECT(np > 0, "encode prompt");

        /* Invalid per-request policy must fail cleanly; default C API & AUTO without native MTP stay OFF */
        TriPiGenParams bgp;
        tripi_gen_params_default(&bgp);
        EXPECT(bgp.mtp_policy == TRIPI_POLICY_OFF && !tripi_engine_mtp_enabled(eng, &bgp),
               "C API default mtp_policy must be OFF");
        bgp.mtp_policy = TRIPI_POLICY_AUTO;
        EXPECT(!tripi_engine_mtp_enabled(eng, &bgp), "AUTO without native MTP tensors must stay false");
        bgp.mtp_policy = 5;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &bgp, NULL, NULL, NULL, NULL, NULL) < 0,
               "invalid mtp_policy=5 must reject");

        /* Stochastic decode via body-only step must match exact manual step+logits+sample */
        TriPiGenParams sgp;
        tripi_gen_params_default(&sgp);
        sgp.max_new = 8;
        sgp.temperature = 0.7f;
        sgp.top_k = 40;
        sgp.top_p = 0.9f;
        sgp.seed = 12345ULL;
        int32_t *gen_ids = NULL;
        int gen_n = 0;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &sgp, NULL, NULL, &gen_ids, &gen_n, NULL) == 0,
               "stochastic generate_ids");
        EXPECT(gen_n == 8, "stochastic gen_n == 8");

        /* Manual reference using full step + logits + sample with identical seed */
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        float *href = (float *)malloc((size_t)info.H * sizeof(float));
        float *lref = (float *)malloc((size_t)info.vocab * sizeof(float));
        int32_t ref_ids[8];
        uint64_t rng = 12345ULL;
        tripi_engine_reset(eng);
        int32_t unused_t = -1;
        EXPECT(tripi_engine_prefill_ex(eng, pids, np, 0, false, href, &unused_t) == 0, "ref prefill");
        EXPECT(tripi_engine_logits(eng, href, lref) == 0, "ref logits 0");
        ref_ids[0] = tripi_engine_sample(lref, info.vocab, &sgp, &rng, ref_ids, 0);
        for (int i = 1; i < 8; i++) {
            EXPECT(tripi_engine_step_ex(eng, ref_ids[i - 1], np + i - 1, href, &unused_t) == 0, "ref step");
            EXPECT(tripi_engine_logits(eng, href, lref) == 0, "ref logits");
            ref_ids[i] = tripi_engine_sample(lref, info.vocab, &sgp, &rng, ref_ids, i);
        }
        for (int i = 0; i < 8; i++) {
            EXPECT(gen_ids[i] == ref_ids[i], "stochastic body-step parity tok %d (%d vs %d)", i, gen_ids[i], ref_ids[i]);
        }
        free(href);
        free(lref);
        free(gen_ids);
        free(pids);
        tripi_engine_destroy(eng);
    }
    return 0;
}

int test_silicon_opts_0d(void) {
    /* 1. Persistent pack cache: save, zero-copy mmap hit, 64B align, and fingerprint/size invalidation */
    char tmpdir[128];
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/tripi_pc_test_%ld", (long)getpid());
    setenv("TRIPI_PACK_CACHE_DIR", tmpdir, 1);

    uint8_t d0[128], d1[192];
    for (int i = 0; i < 128; i++) d0[i] = (uint8_t)(i * 3 + 7);
    for (int i = 0; i < 192; i++) d1[i] = (uint8_t)(i * 5 + 11);
    TriPiPackItemDesc items[2];
    items[0].key_hash = tripi_pack_item_hash(0, 12, 64, 256, 1, 2);
    items[0].out_fmt = 2; items[0].reserved = 0; items[0].data_bytes = sizeof(d0);
    items[1].key_hash = tripi_pack_item_hash(1, 8, 64, 256, 2, 1);
    items[1].out_fmt = 1; items[1].reserved = 0; items[1].data_bytes = sizeof(d1);
    const uint8_t *ptrs[2] = { d0, d1 };
    const char *fp_a = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *fp_b = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde0"; /* modified shard */

    EXPECT(tripi_pack_cache_save(fp_a, "test_v1", items, ptrs, 2) == 0, "pack cache save");
    TriPiPackCache *pc = tripi_pack_cache_open(fp_a, "test_v1", items, 2);
    EXPECT(pc != NULL, "pack cache zero-copy open");
    const uint8_t *p0 = tripi_pack_cache_ptr(pc, 0);
    const uint8_t *p1 = tripi_pack_cache_ptr(pc, 1);
    EXPECT(((uintptr_t)p0 & 63u) == 0 && ((uintptr_t)p1 & 63u) == 0, "pack cache 64B aligned");
    EXPECT(memcmp(p0, d0, sizeof(d0)) == 0 && memcmp(p1, d1, sizeof(d1)) == 0, "pack cache exact bytes");
    tripi_pack_cache_close(pc);

    /* Modified multi-shard fingerprint MUST miss */
    EXPECT(tripi_pack_cache_open(fp_b, "test_v1", items, 2) == NULL, "modified fp must miss");
    /* Modified item size MUST miss */
    items[1].data_bytes -= 16;
    EXPECT(tripi_pack_cache_open(fp_a, "test_v1", items, 2) == NULL, "modified item size must miss");
    items[1].data_bytes += 16;
    unsetenv("TRIPI_PACK_CACHE_DIR");

    /* 2. PLE cache strict byte ceiling (eliminates old 1024-entry overrun) */
    TriPiStreamConfig sc;
    memset(&sc, 0, sizeof(sc));
    sc.n_layers = 1; sc.n_experts = 2; sc.max_expert_bytes = 4096;
    sc.cache_budget_bytes = 64u * 1024u;
    sc.staging_bytes = 0;
    sc.ple_cache_bytes = 64u * 1024u; /* Strict 64 KiB budget */
    sc.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
    sc.io_queue_depth = 4;
    TriPiStreamStore *st = tripi_stream_create(&sc);
    EXPECT(st != NULL, "create stream store for PLE ceiling test");
    char ple_tmp[128];
    snprintf(ple_tmp, sizeof(ple_tmp), "/tmp/tripi_ple_test_%ld.bin", (long)getpid());
    int pfd = open(ple_tmp, O_CREAT | O_TRUNC | O_RDWR, 0644);
    EXPECT(pfd >= 0, "open temp PLE file");
    uint8_t zeros[16384];
    memset(zeros, 0, sizeof(zeros));
    for (int i = 0; i < 8; i++) { ssize_t wr = write(pfd, zeros, sizeof(zeros)); (void)wr; }
    EXPECT(tripi_stream_ple_init(st, pfd, 0, 16384, 8, 0) == 0, "PLE init");
    TriPiStreamStats sstat;
    tripi_stream_get_stats(st, &sstat);
    EXPECT(sstat.ple_cache_bytes <= sc.ple_cache_bytes,
           "PLE cache overrun: got %llu > budget %llu",
           (unsigned long long)sstat.ple_cache_bytes, (unsigned long long)sc.ple_cache_bytes);
    tripi_stream_destroy(st);
    close(pfd);
    unlink(ple_tmp);

    /* 3. Zero steady-state warm heap allocations (ERNIE + stochastic verify) */
    char root[512], ernie_path[1024], cpm_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(ernie_path, sizeof(ernie_path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);
    if (path_is_file(ernie_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = ernie_path;
        cfg.tmax = 256;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load ERNIE for zero-alloc check");
        int32_t pids[4] = { 1, 10, 20, 30 };
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 16;
        /* Warmup call */
        EXPECT(tripi_engine_generate_ids(eng, pids, 4, &gp, NULL, NULL, NULL, NULL, NULL) == 0, "warmup gen");

        /* Steady-state call with out_ids_opt=NULL MUST allocate 0 persistent/net heap bytes */
        struct mallinfo2 mi0 = mallinfo2();
        EXPECT(tripi_engine_generate_ids(eng, pids, 4, &gp, NULL, NULL, NULL, NULL, NULL) == 0, "warm gen");
        /* Also run stack-allocated stochastic verify batch */
        float logits[4 * 32];
        for (int i = 0; i < 4 * 32; i++) logits[i] = (float)(i % 17) * 0.1f;
        int32_t kd[1] = { 3 }, dtoks[3] = { 5, 6, 7 }, topks[1] = { 16 }, nacc[1] = {0}, bonus[1] = {0};
        float temps[1] = { 0.8f }, topps[1] = { 0.9f };
        uint64_t rngs[1] = { 77ULL };
        EXPECT(tripi_v4_verify_stochastic_batch_f32(NULL, 1, 32, 4, 3, 0, logits, kd, dtoks, NULL, NULL,
                                                    temps, topks, topps, rngs, nacc, bonus) == 0,
               "warm stochastic verify");
        struct mallinfo2 mi1 = mallinfo2();
        EXPECT(mi1.uordblks == mi0.uordblks,
               "warm steady-state heap delta=%lld bytes (expected 0)",
               (long long)mi1.uordblks - (long long)mi0.uordblks);
        tripi_engine_destroy(eng);
    }

    /* 4. Large-to-small bucket poisoned-tail NPU prep test (MiniCPM5 layer 1) */
    snprintf(cpm_path, sizeof(cpm_path), "%s/bench_models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", root);
    if (path_is_file(cpm_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = cpm_path;
        cfg.tmax = 256;
        cfg.pack_experts = 0;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load MiniCPM5 for poisoned-tail prep_npu_ex test");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        const int n = 8, ER = 8, SMAX = 127, zero_row = 127 * ER;
        int32_t ladder[4] = { 16, 32, 64, 128 };
        float   *hin  = (float *)aligned_alloc(64, (size_t)n * (size_t)info.H * sizeof(float));
        int32_t *tok  = (int32_t *)aligned_alloc(64, 128u * (size_t)ER * sizeof(int32_t));
        int32_t *sg   = (int32_t *)aligned_alloc(64, 128u * sizeof(int32_t));
        int32_t *sd   = (int32_t *)aligned_alloc(64, 128u * sizeof(int32_t));
        int32_t *ent  = (int32_t *)aligned_alloc(64, (size_t)n * (size_t)info.TOPK * sizeof(int32_t));
        float   *wrow = (float *)aligned_alloc(64, 128u * (size_t)ER * sizeof(float));
        int32_t *tids = (int32_t *)calloc((size_t)n * (size_t)info.TOPK, sizeof(int32_t));
        float   *twts = (float *)calloc((size_t)n * (size_t)info.TOPK, sizeof(float));
        /* Poison slots [0..126] AND set distinct sentinel in reserved zero_row slot 127 */
        memset(tok, 0x7F, 128u * (size_t)ER * sizeof(int32_t));
        tok[zero_row] = 0x12345678;
        EXPECT(tripi_engine_bind_context(eng) == 0, "bind MiniCPM5 context for prep_npu_ex");
        TriPiV4Moe *m = tripi_engine_v4_moe(eng);
        EXPECT(m != NULL, "MiniCPM5 v4_moe handle for prep_npu_ex");
        int32_t pids[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        tripi_v4_moe_embed_batch(m, pids, n);
        TriPiV4NpuPrepTelemetry tel;
        int s_run = tripi_v4_moe_cpu_layer_prep_npu_ex(
            m, 1, n, 0, 64, ER, SMAX, 4096, 4096, zero_row, 1,
            ladder, 4, hin, tok, sg, sd, ent, wrow, tids, twts, &tel);
        EXPECT(s_run > 0 && tel.s_bucket > 0 && tel.s_bucket <= SMAX, "prep_npu_ex valid s_run=%d bucket=%d", s_run, tel.s_bucket);
        EXPECT(tok[zero_row] == 0x12345678, "zero_row sentinel must remain untouched");
        /* All unused slots inside [0..tel.s_bucket) must be cleanly cleared to -1, not poison 0x7F7F7F7F */
        for (int s = 0; s < tel.s_bucket * ER; s++) {
            EXPECT(tok[s] == -1 || (tok[s] >= 0 && tok[s] < n), "poison leaked into active bucket slot %d: %d", s, tok[s]);
        }
        EXPECT(tel.assignment_utilization > 0.0f && tel.assignment_utilization <= 1.0f, "valid utilization");
        free(hin); free(tok); free(sg); free(sd); free(ent); free(wrow); free(tids); free(twts);
        tripi_engine_unbind_context(eng);
        tripi_engine_destroy(eng);
    }
    return 0;
}

int test_spec_parity_sampler_1a(void) {
    /* 1. Canonical sampler normalization & stochastic verify top_k in {0, 64, 65, 256, 300} */
    const int k_vals[4] = { 0, 64, 65, 256 };
    float logits[4 * 320];
    for (int r = 0; r < 4; r++) {
        for (int v = 0; v < 320; v++) {
            logits[r * 320 + v] = sinf((float)(r * 37 + v) * 0.13f) * 3.0f;
        }
    }
    for (int ki = 0; ki < 4; ki++) {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.8f;
        gp.top_k = k_vals[ki];
        gp.top_p = 0.92f;
        TriPiCanonSampler cs;
        tripi_canonicalize_sampler(&gp, 320, &cs);
        EXPECT(cs.top_k == k_vals[ki] && cs.stoch_verify_supported, "canon sampler top_k=%d", k_vals[ki]);

        uint64_t rng = 999ULL + (uint64_t)ki;
        int32_t s_tok = tripi_engine_sample(logits, 320, &gp, &rng, NULL, 0);
        EXPECT(s_tok >= 0 && s_tok < 320, "sample top_k=%d valid token", k_vals[ki]);

        int32_t kd[1] = { 3 }, dtoks[3] = { 10, 20, 30 }, topks[1] = { cs.top_k };
        int32_t nacc[1] = {0}, bonus[1] = {0};
        float temps[1] = { cs.temperature }, topps[1] = { cs.top_p };
        uint64_t vrng[1] = { 1234ULL + (uint64_t)ki };
        EXPECT(tripi_v4_verify_stochastic_batch_f32(NULL, 1, 320, 4, 3, 0, logits, kd, dtoks, NULL, NULL,
                                                    temps, topks, topps, vrng, nacc, bonus) == 0,
               "stochastic verify accepts top_k=%d", k_vals[ki]);
        EXPECT(bonus[0] >= 0 && bonus[0] < 320, "stochastic verify bonus in range");
    }
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.8f;
        gp.top_k = 300;
        TriPiCanonSampler cs;
        tripi_canonicalize_sampler(&gp, 320, &cs);
        EXPECT(!cs.stoch_verify_supported, "top_k=300 must explicitly disable stoch verify");
    }

    /* 2. LFM2 PLD exact greedy parity + tmax-1 boundary */
    char root[512], lfm_path[1024], q4_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(lfm_path, sizeof(lfm_path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (path_is_file(lfm_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = lfm_path;
        cfg.tmax = 96;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load LFM2 for 1A parity");
        const char *rep_prompt =
            "Repeat this exact technical summary verbatim:\n"
            "TriPi executes attention, ShortConv, and routed experts in C11 on ARMv9.2 Cortex-A720.\n"
            "Repeat: TriPi executes attention, ShortConv, and";
        int32_t *pids = NULL;
        int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), rep_prompt, strlen(rep_prompt), -1, true, &pids);
        EXPECT(np > 10 && np + 24 < cfg.tmax, "encode LFM2 prompt");

        TriPiGenParams gp_plain, gp_pld;
        tripi_gen_params_default(&gp_plain);
        gp_plain.max_new = 24;
        gp_pld = gp_plain;
        gp_pld.use_pld = true;
        gp_pld.pld_k = 6;

        int32_t *o_plain = NULL, *o_pld = NULL;
        int n_plain = 0, n_pld = 0;
        TriPiGenStats st_pld;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL, &o_plain, &n_plain, NULL) == 0, "LFM2 plain");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_pld,   NULL, NULL, &o_pld,   &n_pld,   &st_pld) == 0, "LFM2 PLD");
        EXPECT(n_plain == n_pld, "LFM2 PLD count mismatch (%d vs %d)", n_plain, n_pld);
        for (int i = 0; i < n_plain; i++) {
            EXPECT(o_plain[i] == o_pld[i], "LFM2 PLD parity mismatch at tok %d (%d vs %d)", i, o_plain[i], o_pld[i]);
        }

        /* Also test exact tmax-1 boundary on LFM2 PLD */
        gp_plain.max_new = cfg.tmax - np;
        gp_pld.max_new   = cfg.tmax - np;
        free(o_plain); free(o_pld);
        o_plain = o_pld = NULL;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL, &o_plain, &n_plain, NULL) == 0, "LFM2 tmax plain");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_pld,   NULL, NULL, &o_pld,   &n_pld,   NULL) == 0, "LFM2 tmax PLD");
        EXPECT(n_plain == n_pld, "LFM2 tmax count (%d vs %d)", n_plain, n_pld);
        for (int i = 0; i < n_plain; i++) {
            EXPECT(o_plain[i] == o_pld[i], "LFM2 tmax PLD mismatch at tok %d", i);
        }
        free(o_plain); free(o_pld); free(pids);
        tripi_engine_destroy(eng);
    }

    /* 3. Qwen4 MTP + Hybrid PLD+MTP exact greedy parity with physical chunk size = 1 */
    snprintf(q4_path, sizeof(q4_path), "%s/bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", root);
    if (path_is_file(q4_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = q4_path;
        cfg.tmax = 64;
        cfg.npu_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load Qwen4 for 1A chunk=1 MTP parity");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        if (info.has_mtp) {
            const char *q4p = "def fib(n):\n    if n <= 1: return n\n    return fib(n-1) + fib(n-2)\n# fib(10) =";
            int32_t *pids = NULL;
            int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), q4p, strlen(q4p), -1, true, &pids);
            EXPECT(np >= 6 && np + 12 < cfg.tmax, "encode Qwen4 prompt");
            TriPiGenParams gp_plain, gp_mtp;
            tripi_gen_params_default(&gp_plain);
            gp_plain.max_new = 12;
            gp_mtp = gp_plain;
            gp_mtp.use_mtp = true;
            gp_mtp.use_pld = true;
            gp_mtp.mtp_k = 3;
            gp_mtp.max_pf_chunk = 1; /* Explicit physical chunk size = 1 seam test! */

            int32_t *o_plain = NULL, *o_mtp = NULL, *o_auto = NULL;
            int n_plain = 0, n_mtp = 0, n_auto = 0;
            TriPiGenStats st_plain, st_mtp, st_auto;
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL, &o_plain, &n_plain, &st_plain) == 0, "Qwen4 plain");
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_mtp,   NULL, NULL, &o_mtp,   &n_mtp,   &st_mtp) == 0, "Qwen4 MTP chunk=1");
            EXPECT(n_plain == n_mtp, "Qwen4 MTP count (%d vs %d)", n_plain, n_mtp);
            for (int i = 0; i < n_plain; i++) {
                EXPECT(o_plain[i] == o_mtp[i], "Qwen4 MTP chunk=1 parity mismatch at tok %d (%d vs %d)", i, o_plain[i], o_mtp[i]);
            }

            /* Auto-MTP (MTP-only, PLD disabled): exact parity + length finish_reason + guards */
            TriPiGenParams gp_auto = gp_plain;
            gp_auto.mtp_policy = TRIPI_POLICY_AUTO;
            gp_auto.use_pld    = false;
            gp_auto.pld_policy = TRIPI_POLICY_OFF;
            gp_auto.mtp_k      = 3;
            EXPECT(tripi_engine_mtp_enabled(eng, &gp_auto), "Qwen4 built-in MTP must enable under AUTO");
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_auto, NULL, NULL, &o_auto, &n_auto, &st_auto) == 0,
                   "Qwen4 AUTO MTP-only");
            EXPECT(n_auto == n_plain && st_auto.drafted > 0 && st_auto.accepted > 0 &&
                   st_auto.pld_l1_accepted == 0 && st_auto.pld_l2_accepted == 0,
                   "Qwen4 AUTO MTP-only drafted=%llu accepted=%llu pld=%llu/%llu",
                   (unsigned long long)st_auto.drafted, (unsigned long long)st_auto.accepted,
                   (unsigned long long)st_auto.pld_l1_accepted,
                   (unsigned long long)st_auto.pld_l2_accepted);
            for (int i = 0; i < n_plain; i++) {
                EXPECT(o_plain[i] == o_auto[i], "Qwen4 AUTO MTP-only parity mismatch at tok %d (%d vs %d)", i, o_plain[i], o_auto[i]);
            }
            /* Sweep consecutive max_new budgets to guarantee hitting an accepted draft exactly at budget */
            bool hit_length_check = false;
            for (int b = 4; b <= 9 && b <= n_plain; b++) {
                if (tripi_tok_is_eos(tripi_engine_tokenizer(eng), o_plain[b - 1])) continue;
                TriPiGenParams gp_len = gp_auto;
                gp_len.max_new = b;
                TriPiGenStats st_len;
                int32_t *o_len = NULL;
                int n_len = 0;
                EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_len, NULL, NULL, &o_len, &n_len, &st_len) == 0,
                       "Qwen4 AUTO MTP budget=%d", b);
                bool ok_len = (n_len == b && strcmp(st_len.finish_reason, "length") == 0 &&
                               memcmp(o_len, o_plain, (size_t)b * sizeof(int32_t)) == 0);
                free(o_len);
                EXPECT(ok_len, "Qwen4 AUTO budget=%d finish=%s n=%d", b, st_len.finish_reason, n_len);
                hit_length_check = true;
            }
            EXPECT(hit_length_check, "Qwen4 AUTO length-budget check must execute");
            fprintf(stderr, "    [1A Qwen4 AUTO MTP-only] plain=%.2f tok/s | AUTO MTP=%.2f tok/s (tau=%.2f, drafted=%llu, finish=%s) | parity=%d/%d\n",
                    st_plain.decode_tps, st_auto.decode_tps, st_auto.toks_per_pass,
                    (unsigned long long)st_auto.drafted, st_auto.finish_reason, n_auto, n_plain);

            /* Stop string inside generated prefix: must stop cleanly with finish_reason="stop" */
            {
                char stop_buf[128] = {0};
                int stop_idx = -1;
                for (int si = 2; si < n_plain; si++) {
                    size_t sl = 0;
                    char *piece = tripi_tok_decode(tripi_engine_tokenizer(eng), &o_plain[si], 1, true, &sl);
                    if (piece && sl >= 2 && sl < sizeof(stop_buf) && piece[0] != '\0') {
                        memcpy(stop_buf, piece, sl + 1);
                        stop_idx = si;
                    }
                    free(piece);
                    if (stop_idx >= 0) break;
                }
                EXPECT(stop_idx >= 0, "Qwen4 stop candidate token must exist");
                const char *stops[1] = { stop_buf };
                TriPiGenParams gp_stop = gp_auto;
                gp_stop.stop_strings   = stops;
                gp_stop.n_stop_strings = 1;
                int32_t *o_stop = NULL;
                int n_stop = 0;
                TriPiGenStats st_stop;
                int src = tripi_engine_generate_ids(eng, pids, np, &gp_stop, NULL, NULL, &o_stop, &n_stop, &st_stop);
                bool ok_stop = (src == 0 && strcmp(st_stop.finish_reason, "stop") == 0 &&
                                n_stop > 0 && n_stop <= stop_idx + 1);
                free(o_stop);
                EXPECT(ok_stop, "Qwen4 AUTO stop inside draft: rc=%d reason=%s n=%d stop_idx=%d",
                       src, st_stop.finish_reason, n_stop, stop_idx);
            }

            /* AUTO guards: temperature>0 (seeded parity vs OFF), repeat_penalty>1, max_new=1, multimodal */
            {
                TriPiGenParams gp_samp = gp_auto;
                gp_samp.max_new = 6;
                gp_samp.temperature = 0.7f;
                gp_samp.seed = 777ULL;
                EXPECT(!tripi_engine_mtp_enabled(eng, &gp_samp), "AUTO must disable MTP when temp>0");
                int32_t *os_auto = NULL, *os_off = NULL;
                int ns_auto = 0, ns_off = 0;
                TriPiGenStats sts_auto;
                int rc1 = tripi_engine_generate_ids(eng, pids, np, &gp_samp, NULL, NULL, &os_auto, &ns_auto, &sts_auto);
                gp_samp.mtp_policy = TRIPI_POLICY_OFF;
                int rc2 = tripi_engine_generate_ids(eng, pids, np, &gp_samp, NULL, NULL, &os_off, &ns_off, NULL);
                bool ok_samp = (rc1 == 0 && rc2 == 0 && sts_auto.drafted == 0 &&
                                ns_auto == ns_off && memcmp(os_auto, os_off, (size_t)ns_auto * sizeof(int32_t)) == 0);
                free(os_auto); free(os_off);
                EXPECT(ok_samp, "Qwen4 AUTO vs OFF temp=0.7 seeded parity & 0 drafts");

                TriPiGenParams gp_rep = gp_auto;
                gp_rep.max_new = 4;
                gp_rep.repeat_penalty = 1.1f;
                EXPECT(!tripi_engine_mtp_enabled(eng, &gp_rep), "AUTO must disable MTP when repeat_penalty>1");
                TriPiGenStats st_rep;
                EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_rep, NULL, NULL, NULL, NULL, &st_rep) == 0 &&
                       st_rep.drafted == 0, "Qwen4 AUTO repeat_penalty=1.1 must have 0 drafts");

                TriPiGenParams gp_one = gp_auto;
                gp_one.max_new = 1;
                EXPECT(!tripi_engine_mtp_enabled(eng, &gp_one), "AUTO must disable MTP when max_new==1");
                TriPiGenStats st_one;
                EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_one, NULL, NULL, NULL, NULL, &st_one) == 0 &&
                       st_one.drafted == 0, "Qwen4 AUTO max_new=1 must have 0 drafts");

                /* Multimodal AUTO exclusion: prompt_embeds != NULL must not auto-enable MTP */
                float *dummy_emb = (float *)calloc((size_t)np * (size_t)info.H, sizeof(float));
                EXPECT(dummy_emb != NULL, "alloc dummy_emb");
                TriPiGenParams gp_mm = gp_auto;
                gp_mm.max_new = 3;
                TriPiGenStats st_mm;
                int mm_rc = tripi_engine_generate_embeds_ex(eng, pids, dummy_emb, np, &gp_mm,
                                                            NULL, NULL, NULL, NULL, NULL, NULL, NULL, &st_mm);
                free(dummy_emb);
                EXPECT(mm_rc == 0 && st_mm.drafted == 0,
                       "Qwen4 AUTO with prompt_embeds must disable MTP (rc=%d drafted=%llu)",
                       mm_rc, (unsigned long long)st_mm.drafted);

                /* Idle scheduler AUTO routing must select single-stream MTP with exact parity */
                TriPiSchedulerConfig scfg;
                tripi_scheduler_config_default(&scfg);
                scfg.max_batch = 2;
                scfg.max_total_slots = 4;
                scfg.max_prefix_slots = 0;
                TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
                EXPECT(sched != NULL, "create Qwen4 scheduler for AUTO MTP check");
                TriPiSchedSubmit sub;
                memset(&sub, 0, sizeof(sub));
                sub.prompt_ids = pids;
                sub.n_prompt   = np;
                sub.gp         = gp_auto;
                TriPiSchedReq *req = tripi_scheduler_submit(sched, &sub);
                int32_t *o_sc = NULL;
                int n_sc = 0;
                TriPiGenStats st_sc;
                memset(&st_sc, 0, sizeof(st_sc));
                int wrc = req ? tripi_sched_req_wait_done(req, &o_sc, &n_sc, &st_sc) : -1;
                if (req) tripi_sched_req_release(req);
                tripi_scheduler_destroy(sched);
                bool ok_sc = (req != NULL && wrc == 0 && n_sc == n_plain && st_sc.drafted > 0 &&
                              memcmp(o_sc, o_plain, (size_t)n_plain * sizeof(int32_t)) == 0);
                free(o_sc);
                EXPECT(ok_sc, "Qwen4 idle scheduler AUTO MTP parity/drafted=%llu (wrc=%d)",
                       (unsigned long long)st_sc.drafted, wrc);
            }
            free(o_plain); free(o_mtp); free(o_auto); free(pids);
        }
        tripi_engine_destroy(eng);
    }
    return 0;
}

int test_drafter_solospec_1b(void) {
    /* 1. Strict Safetensors parser security & 64-bit integer offset tests */
    char err[256];
    const char *good_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    uint64_t hlen = (uint64_t)strlen(good_hdr);
    uint8_t buf[256];
    memset(buf, 0, sizeof(buf));
    memcpy(buf, &hlen, 8);
    memcpy(buf + 8, good_hdr, (size_t)hlen);
    float vals[2] = { 1.5f, -2.25f };
    memcpy(buf + 8 + hlen, vals, 8);
    TriPiSafetensors *st = tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err));
    EXPECT(st != NULL, "valid safetensors buffer failed: %s", err);
    const TriPiStTensor *tw = tripi_st_find(st, "w");
    EXPECT(tw != NULL && tw->n_elems == 2 && tw->dtype == TRIPI_ST_F32, "tensor metadata");
    float *f = tripi_st_alloc_f32(tw);
    EXPECT(f != NULL && fabsf(f[0] - 1.5f) < 1e-6f && fabsf(f[1] + 2.25f) < 1e-6f, "tensor values");
    free(f);
    tripi_st_close(st);

    /* Duplicate key rejection */
    const char *dup_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
                          "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    hlen = (uint64_t)strlen(dup_hdr);
    memcpy(buf, &hlen, 8); memcpy(buf + 8, dup_hdr, (size_t)hlen);
    EXPECT(tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err)) == NULL, "duplicate key must reject");

    /* Fractional offset rejection (no strtod float acceptance!) */
    const char *flt_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4.0]}}";
    hlen = (uint64_t)strlen(flt_hdr);
    memcpy(buf, &hlen, 8); memcpy(buf + 8, flt_hdr, (size_t)hlen);
    EXPECT(tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err)) == NULL, "float offset must reject");

    /* Out-of-bounds offset rejection */
    const char *oob_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,16]}}";
    hlen = (uint64_t)strlen(oob_hdr);
    memcpy(buf, &hlen, 8); memcpy(buf + 8, oob_hdr, (size_t)hlen);
    EXPECT(tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err)) == NULL, "OOB offset must reject");

    /* Shape vs offset byte mismatch rejection */
    const char *mis_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,8]}}";
    hlen = (uint64_t)strlen(mis_hdr);
    memcpy(buf, &hlen, 8); memcpy(buf + 8, mis_hdr, (size_t)hlen);
    EXPECT(tripi_st_open_buffer(buf, (size_t)(8 + hlen + 8), err, sizeof(err)) == NULL, "shape mismatch must reject");

    /* 2. Real SoloSpec LoRA adapter load + HF-to-GGUF GDN V-head permutation */
    char root[512], ss_dir[1024], q38_path[1024], q38_df[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(ss_dir, sizeof(ss_dir), "%s/drafters/qwen3.8-27b-solospec", root);
    if (access(ss_dir, R_OK) == 0) {
        TriPiSoloSpecAdapter *ss = tripi_solospec_open(ss_dir, 64, 5120, 6144, 16, 48, 128, err, sizeof(err));
        EXPECT(ss != NULL, "load qwen3.8-27b-solospec failed: %s", err);
        EXPECT(tripi_solospec_rank(ss) > 0 && tripi_solospec_scale(ss) > 0.0f, "valid solospec rank/scale");
        tripi_solospec_close(ss);
    }

    /* 3. Real Qwen3.8-27B + prepacked zero-copy DFlash2 linear verification exact greedy parity! */
    snprintf(q38_path, sizeof(q38_path), "%s/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf", root);
    snprintf(q38_df,   sizeof(q38_df),   "%s/qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", root);
    if (path_is_file(q38_path) && path_is_file(q38_df)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path    = q38_path;
        cfg.drafter_path = q38_df;
        cfg.tmax         = 128;
        cfg.pack_attn    = 0; /* Keep test fast; parity is invariant */
        cfg.pack_experts = 0;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load Qwen3.8-27B + DFlash2");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        EXPECT(info.has_drafter, "DFlash2 drafter must attach");

        const char *prompt = "Write a C function to compute factorial of n:\nint fact(int n) {\n";
        int32_t *pids = NULL;
        int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), -1, true, &pids);
        EXPECT(np > 4 && np + 16 < cfg.tmax, "encode Qwen3.8 prompt");

        TriPiGenParams gp_plain, gp_df;
        tripi_gen_params_default(&gp_plain);
        gp_plain.max_new = 12;
        gp_df = gp_plain;
        gp_df.use_drafter = true;
        gp_df.drafter_policy = TRIPI_POLICY_ON;
        gp_df.drafter_k = 7;

        int32_t *o_plain = NULL, *o_df = NULL;
        int n_plain = 0, n_df = 0;
        TriPiGenStats st_df;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL, &o_plain, &n_plain, NULL) == 0, "Qwen3.8 plain");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_df,    NULL, NULL, &o_df,    &n_df,    &st_df) == 0, "Qwen3.8 DFlash2");
        EXPECT(n_plain == n_df, "Qwen3.8 DFlash2 count (%d vs %d)", n_plain, n_df);
        EXPECT(st_df.drafted > 0, "Qwen3.8 DFlash2 actually drafted tokens");
        for (int i = 0; i < n_plain; i++) {
            EXPECT(o_plain[i] == o_df[i], "Qwen3.8 DFlash2 parity mismatch at tok %d (%d vs %d)", i, o_plain[i], o_df[i]);
        }
        free(o_plain); free(o_df); free(pids);
        tripi_engine_destroy(eng);
    }
    return 0;
}

/* ============================================================================
 * refactor: gen (Phase 2.1 stop-matching characterization)
 * ============================================================================ */
typedef struct {
    TriPiJsonBuf jb;
    int          cb_calls;
    int          cancel_after;
} StopCharCbAcc;

static int stop_char_cb(int32_t tok_id, const char *piece, size_t len, void *user) {
    (void)tok_id;
    StopCharCbAcc *a = (StopCharCbAcc *)user;
    if (a->cancel_after > 0 && a->cb_calls >= a->cancel_after) return 1;
    a->cb_calls++;
    if (len > 0) tripi_jb_raw(&a->jb, piece, len);
    return 0;
}

static bool stop_char_yield_after_k(void *user) {
    int *rem = (int *)user;
    if (*rem > 0) (*rem)--;
    return (*rem <= 0);
}

static void stop_char_drain_cb(int32_t tok_id, const char *data, size_t len, void *user) {
    (void)tok_id;
    StopCharCbAcc *a = (StopCharCbAcc *)user;
    a->cb_calls++;
    if (len > 0) tripi_jb_raw(&a->jb, data, len);
}

typedef struct {
    const char *name;
    const char *pieces[6];
    int         n_pieces;
    const char *stops[4];
    int         n_stops;
    int         migrate_after; /* >= 0: switch from direct to sched after this piece */
    int         exp_direct_stop;
    int         exp_sched_stop;
    int         exp_migrated_stop;
} StopCharRow;

int test_stop_matching_char_2(void) {
    /* 1. Table-driven piece-level characterization (unified direct/batched/migrated parity) */
    char long_a[600];
    char long_stop[602];
    memset(long_a, 'a', sizeof(long_a));
    long_a[sizeof(long_a) - 1] = '\0'; /* 599 'a's */
    memcpy(long_stop, long_a, 599);
    long_stop[599] = 'b';
    long_stop[600] = '\0'; /* 600 bytes (> 256 direct and > 512 legacy sched tails) */

    const StopCharRow rows[] = {
        {
            "boundary_exact",
            { "hello ", "END", "after" }, 3,
            { "END" }, 1, -1,
            1, 1, 1
        },
        {
            "mid_piece_ab_cENDtail",
            { "ab", "cENDtail", "more" }, 3,
            { "END" }, 1, -1,
            1, 1, 1
        },
        {
            "split_pieces_xE_N_Dy_migrated",
            { "xE", "N", "Dy", "z" }, 4,
            { "END" }, 1, 1,
            2, 2, 2
        },
        {
            "split_pieces_exact_end",
            { "xE", "N", "D", "z" }, 4,
            { "END" }, 1, 1,
            2, 2, 2
        },
        {
            "overlapping_aba",
            { "ab", "ab", "a" }, 3,
            { "aba" }, 1, -1,
            1, 1, 1
        },
        {
            "long_partial_gt_512",
            { long_a, "b", "c" }, 3,
            { long_stop }, 1, 0,
            1, 1, 1
        },
        {
            "empty_stop_entries",
            { "hello", "world" }, 2,
            { "", NULL }, 2, -1,
            -1, -1, -1
        },
        {
            "no_stops",
            { "alpha", "beta" }, 2,
            { NULL }, 0, -1,
            -1, -1, -1
        },
        {
            "utf8_multibyte_stop_split",
            { "hi \xF0\x9F", "\x9A\x80!", "ok" }, 3,
            { "\xF0\x9F\x9A\x80" }, 1, 0,
            1, 1, 1
        },
    };

    for (size_t ri = 0; ri < sizeof(rows) / sizeof(rows[0]); ri++) {
        const StopCharRow *row = &rows[ri];

        /* Direct mode */
        TriPiStopMatcher dm;
        EXPECT(tripi_stop_match_init(&dm, row->stops, row->n_stops) == 0,
               "row %s direct matcher init", row->name);
        if (row->n_stops == 0 || (row->stops[0] && row->stops[0][0] == '\0')) {
            EXPECT(dm.buf == NULL && dm.stop_lens == NULL, "row %s no-stop must skip alloc", row->name);
        }
        int d_stop = -1;
        for (int i = 0; i < row->n_pieces; i++) {
            int mr = tripi_stop_match_push(&dm, row->pieces[i], strlen(row->pieces[i]));
            EXPECT(mr >= 0, "row %s direct push err", row->name);
            if (mr > 0) { d_stop = i; break; }
            if (dm.n_active > 0) {
                EXPECT(dm.len <= dm.keep_len, "row %s retained suffix exceeds keep_len", row->name);
            }
        }
        tripi_stop_match_free(&dm);
        EXPECT(d_stop == row->exp_direct_stop,
               "row %s direct stop=%d expected=%d", row->name, d_stop, row->exp_direct_stop);

        /* Batched scheduler mode */
        TriPiStopMatcher sm;
        EXPECT(tripi_stop_match_init(&sm, row->stops, row->n_stops) == 0,
               "row %s sched matcher init", row->name);
        int s_stop = -1;
        for (int i = 0; i < row->n_pieces; i++) {
            int mr = tripi_stop_match_push(&sm, row->pieces[i], strlen(row->pieces[i]));
            EXPECT(mr >= 0, "row %s sched push err", row->name);
            if (mr > 0) { s_stop = i; break; }
        }
        tripi_stop_match_free(&sm);
        EXPECT(s_stop == row->exp_sched_stop,
               "row %s sched stop=%d expected=%d", row->name, s_stop, row->exp_sched_stop);

        /* Migrated mode (same TriPiStopMatcher handed off directly across migration boundary) */
        if (row->migrate_after >= 0) {
            TriPiStopMatcher mm;
            EXPECT(tripi_stop_match_init(&mm, row->stops, row->n_stops) == 0, "row %s mm init", row->name);
            int m_stop = -1;
            for (int i = 0; i < row->n_pieces; i++) {
                const char *p = row->pieces[i];
                size_t pl = strlen(p);
                int mr = tripi_stop_match_push(&mm, p, pl);
                EXPECT(mr >= 0, "row %s mm push", row->name);
                if (mr > 0) { m_stop = i; break; }
            }
            tripi_stop_match_free(&mm);
            EXPECT(m_stop == row->exp_migrated_stop,
                   "row %s migrated stop=%d expected=%d", row->name, m_stop, row->exp_migrated_stop);
        }
    }

    /* 2. Real-engine cross-mode characterization on LFM2-8B-A1B (direct vs batched vs migrated) */
    char root[512], lfm_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(lfm_path, sizeof(lfm_path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (!path_is_file(lfm_path)) { g_skip++; return 0; }

    TriPiEngineConfig ecfg;
    tripi_engine_config_default(&ecfg);
    ecfg.gguf_path       = lfm_path;
    ecfg.tmax            = 512;
    ecfg.npu_policy      = TRIPI_POLICY_OFF;
    ecfg.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng = tripi_engine_create(&ecfg);
    EXPECT(eng != NULL, "stop_char create LFM2 engine");

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    const char *prompt = "The capital city of France is";
    int32_t *pids = NULL;
    int32_t np = tripi_tok_encode(tok, prompt, strlen(prompt), -1, true, &pids);
    EXPECT(np > 0 && pids != NULL, "stop_char encode prompt");

    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 4;
    scfg.force_batch_path = true;
    TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
    EXPECT(sched != NULL, "stop_char create scheduler");

    /* 2a. Baseline run with NO stop strings (direct vs batched parity) */
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new        = 16;
    gp.temperature    = 0.0f;
    gp.repeat_penalty = 1.0f;
    gp.use_pld        = false;

    int32_t *ref_ids = NULL;
    int ref_n = 0;
    TriPiGenStats ref_st;
    memset(&ref_st, 0, sizeof(ref_st));
    StopCharCbAcc dir_acc;
    memset(&dir_acc, 0, sizeof(dir_acc));
    tripi_jb_init(&dir_acc.jb, 256u);
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, stop_char_cb, &dir_acc,
                                     &ref_ids, &ref_n, &ref_st) == 0 && ref_n == 16,
           "stop_char direct no-stop run (n=%d)", ref_n);
    EXPECT(strcmp(ref_st.finish_reason, "length") == 0,
           "stop_char direct no-stop finish_reason=%s", ref_st.finish_reason);

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prompt_ids = pids;
    sub.n_prompt   = np;
    sub.stream     = true;
    sub.gp         = gp;
    TriPiSchedReq *rq0 = tripi_scheduler_submit(sched, &sub);
    EXPECT(rq0 != NULL, "stop_char submit batched no-stop");
    StopCharCbAcc bat_acc;
    memset(&bat_acc, 0, sizeof(bat_acc));
    tripi_jb_init(&bat_acc.jb, 256u);
    int wfd0 = tripi_sched_req_wake_fd(rq0);
    for (;;) {
        int drc = tripi_sched_req_drain_chunks(rq0, stop_char_drain_cb, &bat_acc);
        if (drc < 0) break;
        if (drc == 0) {
            struct pollfd pfd = { wfd0, POLLIN, 0 };
            (void)poll(&pfd, 1, 50);
            uint64_t tmp = 0;
            ssize_t rr = read(wfd0, &tmp, sizeof(tmp));
            (void)rr;
        }
    }
    int32_t *bat_ids = NULL;
    int bat_n = 0;
    TriPiGenStats bat_st;
    memset(&bat_st, 0, sizeof(bat_st));
    EXPECT(tripi_sched_req_wait_done(rq0, &bat_ids, &bat_n, &bat_st) == 0 && bat_n == ref_n,
           "stop_char batched no-stop wait");
    EXPECT(memcmp(bat_ids, ref_ids, (size_t)ref_n * sizeof(int32_t)) == 0, "no-stop ID parity");
    EXPECT(bat_acc.jb.len == dir_acc.jb.len &&
           memcmp(bat_acc.jb.buf, dir_acc.jb.buf, dir_acc.jb.len) == 0,
           "no-stop byte parity");
    EXPECT(strcmp(bat_st.finish_reason, "length") == 0, "batched no-stop finish_reason=%s", bat_st.finish_reason);
    free(bat_ids);
    tripi_sched_req_release(rq0);
    tripi_jb_free(&dir_acc.jb);
    tripi_jb_free(&bat_acc.jb);

    /* Find a token index k >= 2 whose decoded piece has length >= 3 so we can test
     * both a boundary stop (exact piece) and a mid-piece stop (prefix of piece[k]). */
    char pieces[16][64];
    size_t plens[16];
    memset(pieces, 0, sizeof(pieces));
    memset(plens, 0, sizeof(plens));
    TriPiStreamDecoder sdec;
    tripi_sdec_init(&sdec, tok, true);
    int target_k = -1;
    for (int i = 0; i < ref_n; i++) {
        plens[i] = tripi_sdec_push(&sdec, ref_ids[i], pieces[i], sizeof(pieces[i]));
        if (target_k < 0 && i >= 2 && i < ref_n - 2 && plens[i] >= 3u) {
            /* Ensure this prefix does not already occur earlier in decoded output */
            char mid[64];
            memcpy(mid, pieces[i], plens[i] - 1u);
            mid[plens[i] - 1u] = '\0';
            char prefix_text[512];
            size_t pt = 0;
            for (int j = 0; j < i && pt + plens[j] < sizeof(prefix_text) - 1u; j++) {
                memcpy(prefix_text + pt, pieces[j], plens[j]);
                pt += plens[j];
            }
            prefix_text[pt] = '\0';
            if (strstr(prefix_text, mid) == NULL && strstr(prefix_text, pieces[i]) == NULL) {
                target_k = i;
            }
        }
    }
    EXPECT(target_k >= 2, "stop_char could not find suitable multi-byte piece in greedy output");

    /* 2b. Boundary stop (exact piece[target_k]): direct and batched match identically */
    {
        const char *stops_b[1] = { pieces[target_k] };
        TriPiGenParams gpb = gp;
        gpb.stop_strings = stops_b;
        gpb.n_stop_strings = 1;

        int32_t *d_ids = NULL, *b_ids = NULL;
        int d_n = 0, b_n = 0;
        TriPiGenStats d_st, b_st;
        memset(&d_st, 0, sizeof(d_st));
        memset(&b_st, 0, sizeof(b_st));
        StopCharCbAcc da, ba;
        memset(&da, 0, sizeof(da));
        memset(&ba, 0, sizeof(ba));
        tripi_jb_init(&da.jb, 128u);
        tripi_jb_init(&ba.jb, 128u);

        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gpb, stop_char_cb, &da,
                                         &d_ids, &d_n, &d_st) == 0,
               "boundary direct run");

        TriPiSchedSubmit sb = sub;
        sb.gp = gpb;
        TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sb);
        EXPECT(rq != NULL, "boundary batched submit");
        int wfd = tripi_sched_req_wake_fd(rq);
        for (;;) {
            int drc = tripi_sched_req_drain_chunks(rq, stop_char_drain_cb, &ba);
            if (drc < 0) break;
            if (drc == 0) {
                struct pollfd pfd = { wfd, POLLIN, 0 };
                (void)poll(&pfd, 1, 50);
                uint64_t tmp = 0;
                ssize_t rr = read(wfd, &tmp, sizeof(tmp));
                (void)rr;
            }
        }
        EXPECT(tripi_sched_req_wait_done(rq, &b_ids, &b_n, &b_st) == 0, "boundary batched wait");
        EXPECT(d_n == target_k + 1 && b_n == target_k + 1,
               "boundary stop count mismatch (d=%d b=%d exp=%d)", d_n, b_n, target_k + 1);
        EXPECT(strcmp(d_st.finish_reason, "stop") == 0 && strcmp(b_st.finish_reason, "stop") == 0,
               "boundary finish_reason (d=%s b=%s)", d_st.finish_reason, b_st.finish_reason);
        EXPECT(da.jb.len == ba.jb.len && memcmp(da.jb.buf, ba.jb.buf, da.jb.len) == 0,
               "boundary streamed bytes mismatch");
        free(d_ids); free(b_ids);
        tripi_jb_free(&da.jb); tripi_jb_free(&ba.jb);
        tripi_sched_req_release(rq);
    }

    /* 2c. Mid-piece stop (prefix of piece[target_k], NOT a suffix):
     * Demonstrates the baseline direct-vs-batched divergence! */
    {
        char mid_stop[64];
        memcpy(mid_stop, pieces[target_k], plens[target_k] - 1u);
        mid_stop[plens[target_k] - 1u] = '\0';
        const char *stops_m[1] = { mid_stop };
        TriPiGenParams gpm = gp;
        gpm.stop_strings = stops_m;
        gpm.n_stop_strings = 1;

        int32_t *d_ids = NULL, *b_ids = NULL;
        int d_n = 0, b_n = 0;
        TriPiGenStats d_st, b_st;
        memset(&d_st, 0, sizeof(d_st));
        memset(&b_st, 0, sizeof(b_st));
        StopCharCbAcc da, ba;
        memset(&da, 0, sizeof(da));
        memset(&ba, 0, sizeof(ba));
        tripi_jb_init(&da.jb, 128u);
        tripi_jb_init(&ba.jb, 128u);

        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gpm, stop_char_cb, &da,
                                         &d_ids, &d_n, &d_st) == 0,
               "mid-piece direct run");

        TriPiSchedSubmit sm = sub;
        sm.gp = gpm;
        TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sm);
        EXPECT(rq != NULL, "mid-piece batched submit");
        int wfd = tripi_sched_req_wake_fd(rq);
        for (;;) {
            int drc = tripi_sched_req_drain_chunks(rq, stop_char_drain_cb, &ba);
            if (drc < 0) break;
            if (drc == 0) {
                struct pollfd pfd = { wfd, POLLIN, 0 };
                (void)poll(&pfd, 1, 50);
                uint64_t tmp = 0;
                ssize_t rr = read(wfd, &tmp, sizeof(tmp));
                (void)rr;
            }
        }
        EXPECT(tripi_sched_req_wait_done(rq, &b_ids, &b_n, &b_st) == 0, "mid-piece batched wait");
        /* Unified behavior: direct and batched BOTH stop at target_k with identical bytes & IDs */
        EXPECT(b_n == target_k + 1 && strcmp(b_st.finish_reason, "stop") == 0,
               "mid-piece batched should stop at %d (got n=%d reason=%s)",
               target_k + 1, b_n, b_st.finish_reason);
        EXPECT(d_n == target_k + 1 && strcmp(d_st.finish_reason, "stop") == 0,
               "mid-piece direct should stop at %d (got n=%d reason=%s)",
               target_k + 1, d_n, d_st.finish_reason);
        EXPECT(memcmp(d_ids, b_ids, (size_t)d_n * sizeof(int32_t)) == 0, "mid-piece ID parity");
        EXPECT(da.jb.len == ba.jb.len && memcmp(da.jb.buf, ba.jb.buf, da.jb.len) == 0,
               "mid-piece streamed byte parity");
        fprintf(stderr, "    [Phase 2.2 unified] mid-piece stop='%s' (piece[%d]): direct_n=%d(%s) == batched_n=%d(%s)\n",
                mid_stop, target_k, d_n, d_st.finish_reason, b_n, b_st.finish_reason);
        free(d_ids); free(b_ids);
        tripi_jb_free(&da.jb); tripi_jb_free(&ba.jb);
        tripi_sched_req_release(rq);
    }

    /* 2c2. Split-across-pieces mid-piece stop (last byte of piece[target_k-1] + prefix of piece[target_k]) */
    if (plens[target_k - 1] >= 1u && plens[target_k] >= 3u) {
        char split_stop[96];
        split_stop[0] = pieces[target_k - 1][plens[target_k - 1] - 1u];
        memcpy(split_stop + 1, pieces[target_k], plens[target_k] - 1u);
        split_stop[plens[target_k]] = '\0';
        const char *stops_sp[1] = { split_stop };
        TriPiGenParams gps = gp;
        gps.stop_strings = stops_sp;
        gps.n_stop_strings = 1;

        int32_t *d_ids = NULL, *b_ids = NULL;
        int d_n = 0, b_n = 0;
        TriPiGenStats d_st, b_st;
        memset(&d_st, 0, sizeof(d_st));
        memset(&b_st, 0, sizeof(b_st));
        StopCharCbAcc da, ba;
        memset(&da, 0, sizeof(da));
        memset(&ba, 0, sizeof(ba));
        tripi_jb_init(&da.jb, 128u);
        tripi_jb_init(&ba.jb, 128u);

        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gps, stop_char_cb, &da,
                                         &d_ids, &d_n, &d_st) == 0,
               "split-piece direct run");
        TriPiSchedSubmit ssp = sub;
        ssp.gp = gps;
        TriPiSchedReq *rq = tripi_scheduler_submit(sched, &ssp);
        EXPECT(rq != NULL, "split-piece batched submit");
        int wfd = tripi_sched_req_wake_fd(rq);
        for (;;) {
            int drc = tripi_sched_req_drain_chunks(rq, stop_char_drain_cb, &ba);
            if (drc < 0) break;
            if (drc == 0) {
                struct pollfd pfd = { wfd, POLLIN, 0 };
                (void)poll(&pfd, 1, 50);
                uint64_t tmp = 0;
                ssize_t rr = read(wfd, &tmp, sizeof(tmp));
                (void)rr;
            }
        }
        EXPECT(tripi_sched_req_wait_done(rq, &b_ids, &b_n, &b_st) == 0, "split-piece batched wait");
        EXPECT(d_n == b_n && strcmp(d_st.finish_reason, "stop") == 0 && strcmp(b_st.finish_reason, "stop") == 0,
               "split-piece parity (d=%d/%s b=%d/%s)", d_n, d_st.finish_reason, b_n, b_st.finish_reason);
        EXPECT(memcmp(d_ids, b_ids, (size_t)d_n * sizeof(int32_t)) == 0, "split-piece ID parity");
        EXPECT(da.jb.len == ba.jb.len && memcmp(da.jb.buf, ba.jb.buf, da.jb.len) == 0,
               "split-piece byte parity");
        tripi_sched_req_release(rq);
        tripi_scheduler_destroy(sched);
        sched = NULL;

        /* 2c3. Live migration handoff mid-way through split_stop:
         * Yield right after target_k - 1 (while first byte of split_stop is in matcher suffix),
         * save live slot, resume in batch mode using the handed-off sdec + stop_matcher! */
        {
            TriPiStreamDecoder h_sdec;
            tripi_sdec_init(&h_sdec, tok, true);
            TriPiStopMatcher h_sm;
            EXPECT(tripi_stop_match_init(&h_sm, stops_sp, 1) == 0, "handoff matcher init");
            TriPiGenEmitHandoff hoff = { .sdec = &h_sdec, .stop_matcher = &h_sm };
            StopCharCbAcc ha;
            memset(&ha, 0, sizeof(ha));
            tripi_jb_init(&ha.jb, 128u);

            int yrem = target_k; /* yield after emitting token index target_k - 1 (n_out == target_k) */
            uint64_t hrng = 42ULL;
            int32_t *p_ids = NULL;
            int p_n = 0;
            TriPiGenStats yst;
            memset(&yst, 0, sizeof(yst));
            EXPECT(tripi_engine_generate_embeds_handoff(eng, pids, NULL, np, &gps,
                                                        stop_char_cb, &ha,
                                                        stop_char_yield_after_k, &yrem,
                                                        &hrng, &hoff, &p_ids, &p_n, &yst) == 0,
                   "handoff yield run");
            EXPECT(strcmp(yst.finish_reason, "yield") == 0 && p_n == target_k,
                   "handoff expected yield at %d (got %s n=%d)", target_k, yst.finish_reason, p_n);
            EXPECT(h_sdec.pending_len == 0 && h_sm.len > 0 && h_sm.len <= h_sm.keep_len,
                   "handoff state invariant (pending=%d sm_len=%zu keep=%zu)",
                   h_sdec.pending_len, h_sm.len, h_sm.keep_len);
            EXPECT(tripi_engine_save_live_slot(eng, 0, np + p_n - 1) == 0, "handoff save live slot");

            TriPiEngineInfo einfo;
            tripi_engine_info(eng, &einfo);
            float *hrow = (float *)malloc((size_t)einfo.H * sizeof(float));
            float *lbuf = (float *)malloc((size_t)einfo.vocab * sizeof(float));
            EXPECT(hrow && lbuf, "handoff batch buffers");

            int32_t m_ids[32];
            memcpy(m_ids, p_ids, (size_t)p_n * sizeof(int32_t));
            int m_n = p_n;
            int pos = np + p_n - 1;
            int32_t cur = p_ids[p_n - 1];
            bool m_stopped = false;
            EXPECT(tripi_engine_bind_context(eng) == 0, "bind handoff context");
            TriPiV4Moe *m = tripi_engine_v4_moe(eng);
            EXPECT(m != NULL, "handoff v4_moe handle");
            while (m_n < gps.max_new && !m_stopped) {
                int32_t sid = 0, p0 = pos, ln = 1;
                EXPECT(tripi_v4_moe_batch_forward(m, 1, &sid, &p0, &ln, &cur, 0, NULL, hrow) == 0, "handoff step");
                EXPECT(tripi_engine_logits(eng, hrow, lbuf) == 0, "handoff logits");
                int32_t nt = tripi_engine_sample(lbuf, einfo.vocab, &gps, &hrng, m_ids, m_n);
                m_ids[m_n++] = nt;
                char pbuf[1024];
                size_t pl = 0;
                TriPiStopDecStatus ds = tripi_stop_decode_token(&h_sdec, &h_sm, nt, pbuf, sizeof(pbuf), &pl);
                EXPECT(ds != TRIPI_STOP_DEC_ERR, "handoff decode err");
                if (ds == TRIPI_STOP_DEC_MATCH) {
                    m_stopped = true;
                } else if (pl > 0) {
                    tripi_jb_raw(&ha.jb, pbuf, pl);
                }
                cur = nt;
                pos++;
            }
            EXPECT(m_stopped && m_n == d_n && memcmp(m_ids, d_ids, (size_t)d_n * sizeof(int32_t)) == 0,
                   "handoff migrated stop parity (stopped=%d m_n=%d d_n=%d)", m_stopped, m_n, d_n);
            EXPECT(ha.jb.len == da.jb.len && memcmp(ha.jb.buf, da.jb.buf, da.jb.len) == 0,
                   "handoff migrated byte parity");
            fprintf(stderr, "    [Phase 2.2 handoff] split-stop yielded at %d -> migrated stop at %d (EXACT bytes=%zu)\n",
                    p_n, m_n, ha.jb.len);
            free(hrow); free(lbuf); free(p_ids);
            tripi_jb_free(&ha.jb);
            tripi_stop_match_free(&h_sm);
            tripi_v4_moe_slot_free_all(m);
            tripi_engine_unbind_context(eng);
        }
        free(d_ids); free(b_ids);
        tripi_jb_free(&da.jb); tripi_jb_free(&ba.jb);
    }

    /* 2d. No-stop fast-path overhead micro-check (zero alloc, zero scan) */
    {
        TriPiStopMatcher empty_m;
        EXPECT(tripi_stop_match_init(&empty_m, NULL, 0) == 0 && empty_m.buf == NULL && empty_m.stop_lens == NULL,
               "no-stop init must not allocate");
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < 100000; i++) {
            EXPECT(tripi_stop_match_push(&empty_m, "hello world", 11) == 0, "no-stop push");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = ((double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3);
        fprintf(stderr, "    [Phase 2.2 no-stop] 100k pushes: %.1f us (%.2f ns/push, zero allocs); LFM2 no-stop decode=%.2f tok/s\n",
                us, us * 1e3 / 100000.0, ref_st.decode_tps);
        tripi_stop_match_free(&empty_m);
    }

    /* 2d. Cancellation & empty stop entry check */
    {
        const char *empty_stops[1] = { "" };
        TriPiGenParams gpc = gp;
        gpc.stop_strings = empty_stops;
        gpc.n_stop_strings = 1;
        int32_t *c_ids = NULL;
        int c_n = 0;
        TriPiGenStats c_st;
        memset(&c_st, 0, sizeof(c_st));
        StopCharCbAcc ca;
        memset(&ca, 0, sizeof(ca));
        ca.cancel_after = 3;
        tripi_jb_init(&ca.jb, 128u);
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gpc, stop_char_cb, &ca,
                                         &c_ids, &c_n, &c_st) == 0,
               "cancel + empty stop run");
        EXPECT(strcmp(c_st.finish_reason, "cancelled") == 0 && ca.cb_calls == 3,
               "cancel + empty stop expected cancelled at 3 (got %s calls=%d)",
               c_st.finish_reason, ca.cb_calls);
        free(c_ids);
        tripi_jb_free(&ca.jb);
    }

    free(ref_ids);
    free(pids);
    if (sched) tripi_scheduler_destroy(sched);
    tripi_engine_destroy(eng);
    return 0;
}

/* Phase 3.2 speculative emission contract: plain vs spec parity, 1-slot budget,
 * cancellation at each emitted token, and yield + live-slot resume parity. */
int test_spec_emit_contract_3(void) {
    char root[512], lfm_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(lfm_path, sizeof(lfm_path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (!path_is_file(lfm_path)) { g_skip++; return 0; }

    TriPiEngineConfig ecfg;
    tripi_engine_config_default(&ecfg);
    ecfg.gguf_path       = lfm_path;
    ecfg.tmax            = 512;
    ecfg.npu_policy      = TRIPI_POLICY_OFF;
    ecfg.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng = tripi_engine_create(&ecfg);
    EXPECT(eng != NULL, "spec_emit create LFM2 engine");

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    /* Repetitive prompt triggers PLD L1 draft acceptance deterministically */
    const char *prompt =
        "Repeat this exact technical summary verbatim:\n"
        "TriPi executes attention, ShortConv, and routed experts in C11 on ARMv9.2 Cortex-A720.\n"
        "Repeat: TriPi executes attention, ShortConv, and";
    int32_t *pids = NULL;
    int32_t np = tripi_tok_encode(tok, prompt, strlen(prompt), -1, true, &pids);
    EXPECT(np > 16 && pids != NULL, "spec_emit encode prompt");

    TriPiGenParams gp_plain;
    tripi_gen_params_default(&gp_plain);
    gp_plain.max_new        = 20;
    gp_plain.temperature    = 0.0f;
    gp_plain.repeat_penalty = 1.0f;
    gp_plain.pld_policy     = TRIPI_POLICY_OFF;
    gp_plain.use_pld        = false;

    int32_t *plain_ids = NULL;
    int plain_n = 0;
    TriPiGenStats plain_st;
    memset(&plain_st, 0, sizeof(plain_st));
    EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_plain, NULL, NULL,
                                     &plain_ids, &plain_n, &plain_st) == 0 && plain_n == 20,
           "spec_emit plain run (n=%d)", plain_n);

    TriPiGenParams gp_spec = gp_plain;
    gp_spec.pld_policy = TRIPI_POLICY_ON;
    gp_spec.use_pld    = true;
    gp_spec.pld_k      = 6;

    /* 1. Full speculative parity + acceptance counter check */
    {
        int32_t *spec_ids = NULL;
        int spec_n = 0;
        TriPiGenStats spec_st;
        memset(&spec_st, 0, sizeof(spec_st));
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_spec, NULL, NULL,
                                         &spec_ids, &spec_n, &spec_st) == 0 && spec_n == plain_n,
               "spec_emit spec run (n=%d)", spec_n);
        for (int i = 0; i < plain_n; i++) {
            EXPECT(spec_ids[i] == plain_ids[i],
                   "spec_emit greedy ID parity at tok %d (spec=%d plain=%d, drafted=%d acc=%d)",
                   i, spec_ids[i], plain_ids[i], spec_st.drafted, spec_st.accepted);
        }
        EXPECT(strcmp(spec_st.finish_reason, plain_st.finish_reason) == 0,
               "spec_emit finish_reason parity (%s vs %s)", spec_st.finish_reason, plain_st.finish_reason);
        EXPECT(spec_st.accepted == spec_st.pld_l1_accepted + spec_st.pld_l2_accepted + spec_st.mtp_accepted,
               "spec_emit acceptance counter sum mismatch");
        fprintf(stderr, "    [Phase 3.2 spec_emit] plain=%.2f tok/s, pld=%.2f tok/s (drafted=%d acc=%d l1=%d passes=%d)\n",
                plain_st.decode_tps, spec_st.decode_tps,
                spec_st.drafted, spec_st.accepted, spec_st.pld_l1_accepted, spec_st.passes);
        free(spec_ids);
    }

    /* 2. Small output budgets (max_new = 1, 2, 3) */
    for (int lim = 1; lim <= 3; lim++) {
        TriPiGenParams gpl = gp_spec;
        gpl.max_new = lim;
        int32_t *ids = NULL;
        int n = 0;
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gpl, NULL, NULL, &ids, &n, &st) == 0 && n == lim,
               "spec_emit max_new=%d (got n=%d)", lim, n);
        EXPECT(memcmp(ids, plain_ids, (size_t)lim * sizeof(int32_t)) == 0, "spec_emit max_new=%d IDs", lim);
        free(ids);
    }

    /* 3. Cancellation after each emitted token (k = 1..5) */
    for (int k = 1; k <= 5; k++) {
        StopCharCbAcc ca;
        memset(&ca, 0, sizeof(ca));
        ca.cancel_after = k;
        tripi_jb_init(&ca.jb, 128u);
        int32_t *ids = NULL;
        int n = 0;
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp_spec, stop_char_cb, &ca, &ids, &n, &st) == 0,
               "spec_emit cancel_after=%d rc", k);
        EXPECT(strcmp(st.finish_reason, "cancelled") == 0 && ca.cb_calls == k,
               "spec_emit cancel_after=%d expected cancelled/calls=%d (got %s/%d)",
               k, k, st.finish_reason, ca.cb_calls);
        EXPECT(n <= plain_n && memcmp(ids, plain_ids, (size_t)n * sizeof(int32_t)) == 0,
               "spec_emit cancel_after=%d prefix IDs", k);
        free(ids);
        tripi_jb_free(&ca.jb);
    }

    /* 4. Yield mid-speculation -> save_live_slot -> resume next token exact parity */
    {
        int yrem = 2;
        uint64_t rng = 42ULL;
        int32_t *p_ids = NULL;
        int p_n = 0;
        TriPiGenStats yst;
        memset(&yst, 0, sizeof(yst));
        EXPECT(tripi_engine_generate_embeds_ex(eng, pids, NULL, np, &gp_spec, NULL, NULL,
                                               stop_char_yield_after_k, &yrem, &rng,
                                               &p_ids, &p_n, &yst) == 0,
               "spec_emit yield rc");
        EXPECT(strcmp(yst.finish_reason, "yield") == 0 && p_n > 0 && p_n < plain_n,
               "spec_emit yield reason=%s p_n=%d", yst.finish_reason, p_n);
        EXPECT(memcmp(p_ids, plain_ids, (size_t)p_n * sizeof(int32_t)) == 0, "spec_emit yield prefix");
        EXPECT(tripi_engine_save_live_slot(eng, 0, np + p_n - 1) == 0, "spec_emit save_live_slot");

        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        float *hrow = (float *)malloc((size_t)einfo.H * sizeof(float));
        float *lbuf = (float *)malloc((size_t)einfo.vocab * sizeof(float));
        EXPECT(hrow && lbuf, "spec_emit resume bufs");
        int32_t sid = 0, p0 = np + p_n - 1, ln = 1, cur = p_ids[p_n - 1];
        EXPECT(tripi_engine_bind_context(eng) == 0, "bind spec_emit context");
        TriPiV4Moe *m = tripi_engine_v4_moe(eng);
        EXPECT(m != NULL, "spec_emit v4_moe handle");
        EXPECT(tripi_v4_moe_batch_forward(m, 1, &sid, &p0, &ln, &cur, 0, NULL, hrow) == 0, "spec_emit resume step");
        EXPECT(tripi_engine_logits(eng, hrow, lbuf) == 0, "spec_emit resume logits");
        int32_t next_tok = tripi_engine_sample(lbuf, einfo.vocab, &gp_plain, &rng, p_ids, p_n);
        EXPECT(next_tok == plain_ids[p_n], "spec_emit resumed next token=%d expected=%d", next_tok, plain_ids[p_n]);
        free(hrow); free(lbuf); free(p_ids);
        tripi_v4_moe_slot_free_all(m);
        tripi_engine_unbind_context(eng);
    }

    free(plain_ids);
    free(pids);
    tripi_engine_destroy(eng);
    return 0;
}

/* Phase 3.3 isolated sampler characterization: fixed seeds, greedy ties, invalid params,
 * recent-token penalties, vocabulary edges, repeatability, and RNG draw order. */
int test_sampler_isolation_3(void) {
    /* 1. Canonicalization of invalid / boundary parameters */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = -1.0f;
        gp.top_k = -5;
        gp.top_p = 0.0f;
        gp.repeat_penalty = 0.5f;
        TriPiCanonSampler cs;
        tripi_canonicalize_sampler(&gp, 16, &cs);
        EXPECT(cs.temperature == 0.0f && cs.top_k == 0 && cs.top_p == 1.0f &&
               cs.repeat_penalty == 1.0f && cs.greedy && !cs.stoch_verify_supported,
               "canonicalize invalid params failed");

        gp.temperature = 0.7f;
        gp.top_k = 32; /* >= vocab=16 -> collapses to 0 */
        gp.top_p = 1.5f;
        tripi_canonicalize_sampler(&gp, 16, &cs);
        EXPECT(cs.top_k == 0 && cs.top_p == 1.0f && !cs.greedy && cs.stoch_verify_supported,
               "canonicalize vocab-edge params failed");
    }

    /* 2. Greedy ties (lower token ID wins) and NaN handling */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.0f;
        gp.repeat_penalty = 1.0f;
        float tie_logits[4] = { 1.0f, 3.5f, 3.5f, 2.0f };
        EXPECT(tripi_engine_sample(tie_logits, 4, &gp, NULL, NULL, 0) == 1, "greedy tie should pick lower id 1");

        float nan_logits[3] = { NAN, -2.0f, NAN };
        EXPECT(tripi_engine_sample(nan_logits, 3, &gp, NULL, NULL, 0) == 1, "greedy NaN should pick finite id 1");
    }

    /* 3. Recent-token repeat penalty on positive and negative logits */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.0f;
        gp.repeat_penalty = 2.0f;
        float pos_logits[3] = { 3.0f, 2.0f, 1.0f };
        int32_t rec_pos[2] = { 0, 99 }; /* 99 out of range ignored; 0 becomes 1.5 < 2.0 */
        EXPECT(tripi_engine_sample(pos_logits, 3, &gp, NULL, rec_pos, 2) == 1, "positive logit repeat penalty");

        float neg_logits[3] = { -1.0f, -1.5f, -3.0f };
        int32_t rec_neg[1] = { 0 }; /* -1.0 * 2.0 = -2.0 < -1.5 */
        EXPECT(tripi_engine_sample(neg_logits, 3, &gp, NULL, rec_neg, 1) == 1, "negative logit repeat penalty");
    }

    /* 4. Vocabulary edges (vocab=1, NULL/0 safety) + exact RNG draw order parity */
    {
        EXPECT(tripi_engine_sample(NULL, 0, NULL, NULL, NULL, 0) == 0, "null logits edge");
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.8f;
        gp.top_k = 1;
        float one[1] = { 0.5f };
        uint64_t r1 = 12345ULL, r2 = 12345ULL;
        int32_t id1 = tripi_engine_sample(one, 1, &gp, &r1, NULL, 0);
        int32_t tids[1] = { 0 };
        int32_t id2 = tripi_engine_sample_topk(tids, one, 1, 1, &gp, &r2);
        EXPECT(id1 == 0 && id2 == 0 && r1 == r2 && r1 != 12345ULL,
               "vocab=1 RNG draw order parity (r1=%llu r2=%llu)",
               (unsigned long long)r1, (unsigned long long)r2);
    }

    /* 5. Fixed-seed repeatability & sample vs sample_topk exact parity */
    {
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.temperature = 0.9f;
        gp.top_k = 4;
        gp.top_p = 0.85f;
        gp.repeat_penalty = 1.0f;
        float logits[6] = { 0.2f, 2.5f, 1.8f, -0.5f, 2.1f, 0.9f };
        int32_t top_ids[4]   = { 1, 4, 2, 5 };
        float   top_vals[4]  = { 2.5f, 2.1f, 1.8f, 0.9f };

        uint64_t ra = 987654321ULL, rb = 987654321ULL, rc = 987654321ULL;
        for (int step = 0; step < 32; step++) {
            int32_t a = tripi_engine_sample(logits, 6, &gp, &ra, NULL, 0);
            int32_t b = tripi_engine_sample(logits, 6, &gp, &rb, NULL, 0);
            int32_t c = tripi_engine_sample_topk(top_ids, top_vals, 4, 6, &gp, &rc);
            EXPECT(a == b && a == c && ra == rb && ra == rc,
                   "step %d sampler parity mismatch (a=%d b=%d c=%d)", step, a, b, c);
        }
    }
    return 0;
}
