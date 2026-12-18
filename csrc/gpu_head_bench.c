#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sched.h>
#include <vulkan/vulkan.h>
#include "tripi_cix.h"
#include "tripi_paths.h"
#include "gpu_bench_common.h"

#define VK_CHECK GPU_BENCH_VK_CHECK

static GpuBenchVk vk;

static GpuBenchBuf mk_vbuf(size_t sz) {
    return gpu_bench_buf_create(vk.dev, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1, 1);
}

static GpuBenchPipe mk_vpipe(const char *spv, int nb, GpuBenchBuf *const *arr, uint32_t pcb) {
    return gpu_bench_pipe_create(vk.dev, vk.dpool, spv, nb, arr, pcb);
}

int main(void) {
    const uint32_t K = 1536, ng = K / 128, nb = K / 32;
    const uint32_t MAX_GPU_N = 98304;
    const uint32_t MAX_CPU_N = 225280;

    gpu_bench_vk_init(&vk, 128, 32, 0, 0);
    GpuBenchBuf bwq   = mk_vbuf((size_t)MAX_GPU_N * K / 2);
    GpuBenchBuf bws   = mk_vbuf((size_t)MAX_GPU_N * ng * 2);
    GpuBenchBuf bxq   = mk_vbuf((size_t)12 * K);
    GpuBenchBuf bxs   = mk_vbuf((size_t)12 * ng * 8);
    uint32_t max_nsg = (MAX_GPU_N + 31) / 32;
    GpuBenchBuf bomax = mk_vbuf((size_t)12 * max_nsg * 4);
    GpuBenchBuf boid  = mk_vbuf((size_t)12 * max_nsg * 4);
    GpuBenchBuf bfmax = mk_vbuf(64);
    GpuBenchBuf bfid  = mk_vbuf(64);
    GpuBenchBuf bflag = mk_vbuf(64);
    memset(bwq.map, 0x77, bwq.sz);
    memset(bws.map, 0x2c, bws.sz);
    memset(bxq.map, 3, bxq.sz);
    float *xs = (float *)bxs.map;
    for (size_t i = 0; i < 12 * ng; i++) { xs[i * 2] = 0.01f; xs[i * 2 + 1] = -0.1f; }

    GpuBenchBuf *hb[6] = { &bwq, &bws, &bxq, &bxs, &bomax, &boid };
    GpuBenchBuf *rb[4] = { &bomax, &boid, &bfmax, &bfid };
    GpuBenchBuf *fb[1] = { &bflag };
    char p_head_path[1280], p_red_path[1280], p_nop_path[1280];
    if (!tripi_resolve_spv_file(NULL, "valhall_head_q4_g128_m8.spv", p_head_path, sizeof(p_head_path)) ||
        !tripi_resolve_spv_file(NULL, "valhall_head_reduce.spv",     p_red_path,  sizeof(p_red_path))  ||
        !tripi_resolve_spv_file(NULL, "valhall_nop.spv",             p_nop_path,  sizeof(p_nop_path))) {
        fprintf(stderr, "SPIR-V shader dir not found (set TRIPI_SPV_DIR)\n");
        return 1;
    }
    GpuBenchPipe p_head = mk_vpipe(p_head_path, 6, hb, 24);
    GpuBenchPipe p_red  = mk_vpipe(p_red_path,  4, rb, 8);
    GpuBenchPipe p_nop  = mk_vpipe(p_nop_path,  1, fb, 4);

    // Real Q8 source for tripi_head_init_fmt(..., cpu_fmt=1 -> exact 7x A720 Q4_g128 fused-argmax head!)
    int8_t   *wq_src = aligned_alloc(64, (size_t)MAX_CPU_N * K);
    uint16_t *ws_src = aligned_alloc(64, (size_t)MAX_CPU_N * nb * 2);
    memset(wq_src, 5, (size_t)MAX_CPU_N * K);
    memset(ws_src, 0x2c, (size_t)MAX_CPU_N * nb * 2);
    float *h_raw = aligned_alloc(64, 12 * K * 4);
    float *w_out = aligned_alloc(64, K * 4);
    for (int i = 0; i < 12 * (int)K; i++) h_raw[i] = 0.1f * (float)((i % 13) - 6);
    for (int i = 0; i < (int)K; i++) w_out[i] = 1.0f;

    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=vk.pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
    VK_CHECK(vkAllocateCommandBuffers(vk.dev, &ai, &cb));
    volatile uint32_t *gflag = (volatile uint32_t *)bflag.map;

    uint32_t cases[3][2] = { {4, 187264}, {8, 183808}, {12, 225280} };
    uint32_t gpu_ns[6] = { 0, 24576, 36864, 49152, 65536, 81920 };

    // Init CPU head pool once with max rows; re-use splits via small re-init per (M, gN)
    for (int ci = 0; ci < 3; ci++) {
        uint32_t M = cases[ci][0], host_N = cases[ci][1];
        printf("\n=== Q4_g128 LM HEAD CONCURRENT 7x CPU + MALI-G720 GPU: M=%u (host_N=%u, NPU=%u) ===\n", M, host_N, 262144 - host_N);
        for (int gi = 0; gi < 6; gi++) {
            uint32_t gN = gpu_ns[gi];
            uint32_t cN = (host_N - gN) & ~3u;

            TriPiHeadSplit splits[13] = {0};
            splits[M] = (TriPiHeadSplit){ 0, 0, 0, cN };
            char spv_dir[1024];
            const char *sd = tripi_resolve_spv_dir(NULL, spv_dir, sizeof(spv_dir));
            if (!sd || tripi_head_init_fmt(sd, (int)K, 0, 0, NULL, NULL, 0, cN, wq_src, ws_src, splits, 1) != 0) {
                fprintf(stderr, "tripi_head_init_fmt failed\n"); exit(1);
            }

            if (gN > 0) {
                uint32_t n_sg = (gN + 31) / 32;
                VK_CHECK(vkResetCommandBuffer(cb, 0));
                VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                VK_CHECK(vkBeginCommandBuffer(cb, &bi));
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_head.pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_head.pl, 0, 1, &p_head.ds, 0, NULL);
                uint32_t pc[6] = { MAX_GPU_N, K, 0, M, 0, gN };
                vkCmdPushConstants(cb, p_head.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, pc);
                vkCmdDispatch(cb, n_sg, (M + 7) / 8, 1);
                VkMemoryBarrier mb = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_SHADER_READ_BIT };
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_red.pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_red.pl, 0, 1, &p_red.ds, 0, NULL);
                uint32_t pcr[2] = { n_sg, M };
                vkCmdPushConstants(cb, p_red.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pcr);
                vkCmdDispatch(cb, M, 1, 1);
                VkMemoryBarrier mb2 = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb2, 0, NULL, 0, NULL);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_nop.pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_nop.pl, 0, 1, &p_nop.ds, 0, NULL);
                uint32_t seq = 77;
                vkCmdPushConstants(cb, p_nop.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &seq);
                vkCmdDispatch(cb, 1, 1, 1);
                VK_CHECK(vkEndCommandBuffer(cb));
            }

            VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cb };
            double gpu_solo_ms = 0.0;
            if (gN > 0) {
                for (int w = 0; w < 3; w++) { *gflag = 0; __asm__ volatile("dsb sy":::"memory"); VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, VK_NULL_HANDLE)); while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77) {} }
                double t0 = gpu_bench_now_s();
                for (int r = 0; r < 10; r++) { *gflag = 0; __asm__ volatile("dsb sy":::"memory"); VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, VK_NULL_HANDLE)); while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77) {} }
                gpu_solo_ms = (gpu_bench_now_s() - t0) * 1e3 / 10;
            }

            float gmax[12], cmax[12]; int32_t gid[12], cid[12]; double gms, cms;
            for (int w = 0; w < 3; w++) {
                if (gN > 0) { *gflag = 0; __asm__ volatile("dsb sy":::"memory"); VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, VK_NULL_HANDLE)); }
                tripi_head_launch(h_raw, w_out, 1e-6f, (int)M);
                tripi_head_wait((int)M, gmax, gid, cmax, cid, &gms, &cms);
                if (gN > 0) while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77) {}
            }

            int reps = 15;
            double cpu_sum = 0.0, wall_sum = 0.0, gwait_sum = 0.0;
            for (int r = 0; r < reps; r++) {
                double t0 = gpu_bench_now_s();
                if (gN > 0) { *gflag = 0; __asm__ volatile("dsb sy":::"memory"); VK_CHECK(vkQueueSubmit(vk.q, 1, &sbi, VK_NULL_HANDLE)); }
                tripi_head_launch(h_raw, w_out, 1e-6f, (int)M);
                tripi_head_wait((int)M, gmax, gid, cmax, cid, &gms, &cms);
                double t1 = gpu_bench_now_s();
                if (gN > 0) while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77) {}
                double t2 = gpu_bench_now_s();
                cpu_sum += (t1 - t0) * 1e3;
                gwait_sum += (t2 - t1) * 1e3;
                wall_sum += (t2 - t0) * 1e3;
            }
            double w_ms = wall_sum / reps;
            double bytes = (double)host_N * K * 0.515625;
            printf("  GPU=%5u (%2.0f%%) CPU=%6u | wall=%5.2f ms (cpu=%5.2f, gwait=%4.2f, gpu_solo=%5.2f) | %5.1f GB/s\n",
                   gN, 100.0 * gN / 262144.0, cN, w_ms, cpu_sum / reps, gwait_sum / reps, gpu_solo_ms, bytes / (w_ms * 1e6));
            tripi_shutdown();
        }
    }
    vkDeviceWaitIdle(vk.dev);
    return 0;
}
