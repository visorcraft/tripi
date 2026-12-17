#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sched.h>
#include <vulkan/vulkan.h>
#include "tripi_paths.h"
#include "gpu_bench_common.h"

#define VK_CHECK GPU_BENCH_VK_CHECK

static GpuBenchVk vk;

static GpuBenchBuf mk_vbuf_mt(size_t sz, uint32_t mt) {
    return gpu_bench_buf_create(
        vk.dev, sz,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        mt, mt == 1);
}

static void free_vbuf(GpuBenchBuf *b) {
    gpu_bench_buf_destroy(vk.dev, b);
}

static GpuBenchPipe mk_vpipe(const char *spv, int nb, GpuBenchBuf *const *arr, uint32_t pcb) {
    return gpu_bench_pipe_create(vk.dev, vk.dpool, spv, nb, arr, pcb);
}

static void __attribute__((unused)) bench_peaks(void) {
    printf("=== [1] MALI-G720 MC10 RAW ALU & DRAM BANDWIDTH CEILINGS ===\n");
    size_t bw_bytes = 64ULL * 1024 * 1024;
    GpuBenchBuf bin0 = mk_vbuf_mt(bw_bytes, 0); // DEVICE_LOCAL only
    GpuBenchBuf bin1 = mk_vbuf_mt(bw_bytes, 1); // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
    memset(bin1.map, 0x55, bw_bytes);
    GpuBenchBuf bout = mk_vbuf_mt(4096, 1);
    GpuBenchBuf *a0[2] = { &bin0, &bout };
    GpuBenchBuf *a1[2] = { &bin1, &bout };
    char spv_peak[1280];
    if (!tripi_resolve_spv_file(NULL, "valhall_peak_probe.spv", spv_peak, sizeof(spv_peak))) {
        fprintf(stderr, "SPIR-V shader dir not found (set TRIPI_SPV_DIR)\n");
        exit(1);
    }
    GpuBenchPipe p0 = mk_vpipe(spv_peak, 2, a0, 16);
    GpuBenchPipe p1 = mk_vpipe(spv_peak, 2, a1, 16);

    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=vk.pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
    VK_CHECK(vkAllocateCommandBuffers(vk.dev, &ai, &cb));
    VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cb };

    const char *names[3] = { "INT8 dotPacked4x8EXT", "FP16 f16vec4 FMA    ", "FP32 vec4 FMA       " };
    // ops per iter per thread: mode0 = 4*8=32, mode1 = 4*8=32, mode2 = 4*8=32
    uint32_t wgs = 512, iters = 4096;
    for (uint32_t m = 0; m < 3; m++) {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p1.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p1.pl, 0, 1, &p1.ds, 0, NULL);
        uint32_t pc[4] = { m, iters, 0, 0 };
        vkCmdPushConstants(cb, p1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cb, wgs, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cb));
        for (int w = 0; w < 3; w++) { VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, vk.fence)); VK_CHECK(vkWaitForFences(vk.dev, 1, &vk.fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(vk.dev, 1, &vk.fence)); }
        double t0 = gpu_bench_now_s();
        for (int r = 0; r < 10; r++) { VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, vk.fence)); while (vkGetFenceStatus(vk.dev, vk.fence) == VK_NOT_READY) {} VK_CHECK(vkResetFences(vk.dev, 1, &vk.fence)); }
        double ms = (gpu_bench_now_s() - t0) * 1e3 / 10;
        double ops = (double)wgs * 128.0 * iters * 32.0;
        printf("  %s : %6.3f ms | %7.1f GOPS\n", names[m], ms, ops / (ms * 1e6));
    }
    for (int mt = 0; mt < 2; mt++) {
        GpuBenchPipe *vp = (mt == 0) ? &p0 : &p1;
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vp->pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vp->pl, 0, 1, &vp->ds, 0, NULL);
        uint32_t pc[4] = { 3, 0, (uint32_t)(bw_bytes / 16), 0 };
        vkCmdPushConstants(cb, vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cb, 256, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cb));
        for (int w = 0; w < 3; w++) { VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, vk.fence)); VK_CHECK(vkWaitForFences(vk.dev, 1, &vk.fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(vk.dev, 1, &vk.fence)); }
        double t0 = gpu_bench_now_s();
        for (int r = 0; r < 20; r++) { VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, vk.fence)); while (vkGetFenceStatus(vk.dev, vk.fence) == VK_NOT_READY) {} VK_CHECK(vkResetFences(vk.dev, 1, &vk.fence)); }
        double ms = (gpu_bench_now_s() - t0) * 1e3 / 20;
        printf("  DRAM Read 64MB (mt=%d %s) : %6.3f ms | %6.2f GB/s\n",
               mt, mt == 0 ? "DEV_LOCAL  " : "HOST_COHER ", ms, (double)bw_bytes / (ms * 1e6));
    }
    vkFreeCommandBuffers(vk.dev, vk.pool, 1, &cb);
    free_vbuf(&bin0); free_vbuf(&bin1); free_vbuf(&bout);
}

static void pack_q4(uint32_t N, uint32_t K, const uint8_t *u_nk, const __fp16 *s_ng, uint32_t *wq_dst, __fp16 *ws_dst) {
    uint32_t ng = K / 128;
    for (uint32_t g = 0; g < ng; g++) {
        for (uint32_t n = 0; n < N; n++) {
            ws_dst[g * N + n] = s_ng[n * ng + g];
            for (uint32_t s = 0; s < 4; s++) {
                const uint8_t *src = u_nk + (size_t)n * K + g * 128 + s * 32;
                uint8_t *dst = (uint8_t *)(wq_dst + ((size_t)(g * 4 + s) * N + n) * 4);
                for (int j = 0; j < 16; j++) dst[j] = (uint8_t)((src[j] & 15) | ((src[16 + j] & 15) << 4));
            }
        }
    }
}

static void bench_kernels(const char *label, uint32_t N, uint32_t K, uint32_t SK, int use_mt0) {
    printf("\n=== [2] %s [N=%u, K=%u, SK=%u, W_mt=%d] ===\n", label, N, K, SK, use_mt0);
    uint32_t ng = K / 128, maxM = 48;
    GpuBenchBuf bwq_s = mk_vbuf_mt((size_t)N * K / 2, 1);
    GpuBenchBuf bws_s = mk_vbuf_mt((size_t)N * ng * 2, 1);
    GpuBenchBuf bxq   = mk_vbuf_mt((size_t)maxM * K, 1);
    GpuBenchBuf bxs   = mk_vbuf_mt((size_t)maxM * ng * 8, 1);
    GpuBenchBuf bxf   = mk_vbuf_mt((size_t)maxM * K * 2, 1);
    GpuBenchBuf bout  = mk_vbuf_mt((size_t)SK * maxM * N * 4, 1);

    uint8_t *u_nk = malloc((size_t)N * K);
    __fp16  *s_ng = malloc((size_t)N * ng * 2);
    for (size_t i = 0; i < (size_t)N * K; i++) u_nk[i] = (uint8_t)((i * 7 + 3) % 15 + 1);
    for (size_t i = 0; i < (size_t)N * ng; i++) s_ng[i] = (__fp16)(0.02f + 0.005f * (float)(i % 5));
    pack_q4(N, K, u_nk, s_ng, (uint32_t *)bwq_s.map, (__fp16 *)bws_s.map);

    GpuBenchBuf bwq_d = {0}, bws_d = {0};
    GpuBenchBuf *bwq_use = &bwq_s, *bws_use = &bws_s;
    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=vk.pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
    VK_CHECK(vkAllocateCommandBuffers(vk.dev, &ai, &cb));
    if (use_mt0) {
        bwq_d = mk_vbuf_mt(bwq_s.sz, 0);
        bws_d = mk_vbuf_mt(bws_s.sz, 0);
        VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkBufferCopy c1 = { 0, 0, bwq_s.sz }, c2 = { 0, 0, bws_s.sz };
        vkCmdCopyBuffer(cb, bwq_s.buf, bwq_d.buf, 1, &c1);
        vkCmdCopyBuffer(cb, bws_s.buf, bws_d.buf, 1, &c2);
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cb };
        VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, vk.fence));
        VK_CHECK(vkWaitForFences(vk.dev, 1, &vk.fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(vk.dev, 1, &vk.fence));
        bwq_use = &bwq_d; bws_use = &bws_d;
    }

    int8_t *xq = (int8_t *)bxq.map; float *xs = (float *)bxs.map; __fp16 *xf = (__fp16 *)bxf.map;
    float *xf32 = malloc((size_t)maxM * K * 4);
    for (uint32_t m = 0; m < maxM; m++) {
        for (uint32_t g = 0; g < ng; g++) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 128; j++) {
                uint32_t k = g * 128 + j;
                float v = sinf((float)(m * 31 + k * 13 + 5)) * 1.5f;
                xf32[(size_t)m * K + k] = v; xf[(size_t)m * K + k] = (__fp16)v;
                float av = fabsf(v); if (av > amax) amax = av;
            }
            float sc = amax / 127.0f + 1e-12f, inv = 1.0f / sc;
            int32_t ssum = 0;
            for (uint32_t j = 0; j < 128; j++) {
                uint32_t k = g * 128 + j;
                int qi = (int)lrintf(xf32[(size_t)m * K + k] * inv);
                if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
                xq[(size_t)m * K + k] = (int8_t)qi; ssum += qi;
            }
            xs[((size_t)m * ng + g) * 2 + 0] = sc;
            xs[((size_t)m * ng + g) * 2 + 1] = -8.0f * (float)ssum * sc;
        }
    }
    float ref[48][8];
    for (uint32_t m = 0; m < maxM; m++)
        for (uint32_t n = 0; n < 8; n++) {
            double acc = 0.0;
            for (uint32_t g = 0; g < ng; g++) {
                double wsc = (double)(float)s_ng[n * ng + g];
                for (uint32_t j = 0; j < 128; j++) {
                    uint32_t k = g * 128 + j;
                    acc += ((double)u_nk[(size_t)n * K + k] - 8.0) * wsc * (double)xf32[(size_t)m * K + k];
                }
            }
            ref[m][n] = (float)acc;
        }
    free(u_nk); free(s_ng); free(xf32);

    GpuBenchBuf *ai_arr[5] = { bwq_use, bws_use, &bxq, &bxs, &bout };
    char spv_v14[1280], spv_v15[1280], spv_v16[1280], spv_v17[1280];
    if (!tripi_resolve_spv_file(NULL, "valhall_q4_v14_sg_4x2_iacc.spv", spv_v14, sizeof(spv_v14)) ||
        !tripi_resolve_spv_file(NULL, "valhall_q4_v15_sg_8x2_iacc.spv", spv_v15, sizeof(spv_v15)) ||
        !tripi_resolve_spv_file(NULL, "valhall_q4_v16_sg_4x3_iacc.spv", spv_v16, sizeof(spv_v16)) ||
        !tripi_resolve_spv_file(NULL, "valhall_q4_v17_sg_6x2_iacc.spv", spv_v17, sizeof(spv_v17))) {
        fprintf(stderr, "SPIR-V shader dir not found (set TRIPI_SPV_DIR)\n");
        exit(1);
    }
    GpuBenchPipe p_v14 = mk_vpipe(spv_v14, 5, ai_arr, 16);
    GpuBenchPipe p_v15 = mk_vpipe(spv_v15, 5, ai_arr, 16);
    GpuBenchPipe p_v16 = mk_vpipe(spv_v16, 5, ai_arr, 16);
    GpuBenchPipe p_v17 = mk_vpipe(spv_v17, 5, ai_arr, 16);

    uint32_t Ms[4] = { 8, 12, 24, 48 };
    const char *knames[4] = { "V14_4x2_I ", "V15_8x2_I ", "V16_4x3_I ", "V17_6x2_I " };
    GpuBenchPipe *pipes[4] = { &p_v14, &p_v15, &p_v16, &p_v17 };

    for (int mi = 0; mi < 4; mi++) {
        uint32_t M = Ms[mi];
        double ops = 2.0 * (double)M * N * K;
        double bytes = (double)N * K * 0.515625 + (double)M * N * 4.0;
        for (int ki = 0; ki < 4; ki++) {
            uint32_t gx, gy;
            if (ki == 0)      { gx = (N + 127) / 128; gy = (M + 3) / 4; }
            else if (ki == 1) { gx = (N + 127) / 128; gy = (M + 7) / 8; }
            else if (ki == 2) { gx = (N + 191) / 192; gy = (M + 3) / 4; }
            else              { gx = (N + 127) / 128; gy = (M + 5) / 6; }

            VK_CHECK(vkResetCommandBuffer(cb, 0));
            VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[ki]->pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[ki]->pl, 0, 1, &pipes[ki]->ds, 0, NULL);
            uint32_t pc[4] = { N, K, M, SK };
            vkCmdPushConstants(cb, pipes[ki]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, gx, gy, SK);
            VK_CHECK(vkEndCommandBuffer(cb));

            VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cb };
            for (int w = 0; w < 4; w++) { VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, vk.fence)); VK_CHECK(vkWaitForFences(vk.dev, 1, &vk.fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(vk.dev, 1, &vk.fence)); }

            float max_err = 0.0f;
            const float *oy = (const float *)bout.map;
            for (uint32_t m = 0; m < M; m++)
                for (uint32_t n = 0; n < 8; n++) {
                    float v = 0.0f;
                    for (uint32_t sk = 0; sk < SK; sk++) v += oy[(size_t)(sk * M + m) * N + n];
                    float e = fabsf(v - ref[m][n]); if (e > max_err) max_err = e;
                }

            int iters = (ops > 5e8) ? 20 : 40;
            double t0 = gpu_bench_now_s();
            for (int it = 0; it < iters; it++) {
                VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, vk.fence));
                while (vkGetFenceStatus(vk.dev, vk.fence) == VK_NOT_READY) {}
                VK_CHECK(vkResetFences(vk.dev, 1, &vk.fence));
            }
            double ms = (gpu_bench_now_s() - t0) * 1e3 / iters;
            printf("  M=%2u %-10s (%3ux%ux%u): %6.3f ms | %6.1f GOPS | %5.2f GB/s | err=%.4f\n",
                   M, knames[ki], gx, gy, SK, ms, ops / (ms * 1e6), bytes / (ms * 1e6), max_err);
        }
    }
    vkFreeCommandBuffers(vk.dev, vk.pool, 1, &cb);
    free_vbuf(&bwq_s); free_vbuf(&bws_s); free_vbuf(&bxq); free_vbuf(&bxs); free_vbuf(&bxf); free_vbuf(&bout);
    if (use_mt0) { free_vbuf(&bwq_d); free_vbuf(&bws_d); }
}

int main(void) {
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(11, &cs);
    sched_setaffinity(0, sizeof(cs), &cs);
    gpu_bench_vk_init(&vk, 512, 128, 1, 0);
    bench_kernels("gu_L15 25pct (mt=1)", 6144, 1536, 1, 0);
    bench_kernels("gu_L15 full  (mt=1)", 24576, 1536, 1, 0);
    bench_kernels("dn_L15 50pct SK=8  ", 768, 12288, 8, 0);
    bench_kernels("dn_L15 33pct SK=8  ", 512, 12288, 8, 0);
    vkDeviceWaitIdle(vk.dev);
    return 0;
}
