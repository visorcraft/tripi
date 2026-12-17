#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <arm_neon.h>
#include <vulkan/vulkan.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <limits.h>
#include "tripi_paths.h"

#define VK_CHECK(x) do { VkResult r = (x); if (r) { fprintf(stderr, "VK ERR %d at line %d\n", r, __LINE__); exit(1); } } while(0)

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; size_t sz; } VBuf;
typedef struct { VkShaderModule sm; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkDescriptorSet ds; } VPipe;

static VkInstance inst; static VkPhysicalDevice phys; static VkDevice dev; static VkQueue q;
static uint32_t qf; static VkCommandPool pool; static VkDescriptorPool dpool; static VkFence fence;

static VBuf mk_vbuf(size_t sz) {
    VBuf b = {0}; b.sz = sz;
    VkBufferCreateInfo bi = { .sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size=sz, .usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    VK_CHECK(vkCreateBuffer(dev, &bi, NULL, &b.buf));
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize=req.size, .memoryTypeIndex=1 };
    VK_CHECK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.map));
    return b;
}

static VPipe mk_vpipe(const char *spv, int nb, VBuf **arr, uint32_t pcb) {
    VPipe p = {0};
    VkDescriptorSetLayoutBinding bs[8] = {0};
    for (int i=0;i<nb;i++) { bs[i].binding=i; bs[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bs[i].descriptorCount=1; bs[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount=nb, .pBindings=bs };
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dci, NULL, &p.dsl));
    VkPushConstantRange pcr = { .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT, .offset=0, .size=pcb };
    VkPipelineLayoutCreateInfo lci = { .sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount=1, .pSetLayouts=&p.dsl, .pushConstantRangeCount=1, .pPushConstantRanges=&pcr };
    VK_CHECK(vkCreatePipelineLayout(dev, &lci, NULL, &p.pl));
    FILE *f = fopen(spv, "rb"); fseek(f, 0, SEEK_END); size_t len = ftell(f); rewind(f);
    uint32_t *code = malloc(len); fread(code, 1, len, f); fclose(f);
    VkShaderModuleCreateInfo smci = { .sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize=len, .pCode=code };
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &p.sm)); free(code);
    VkComputePipelineCreateInfo pci = { .sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage=VK_SHADER_STAGE_COMPUTE_BIT, .module=p.sm, .pName="main" }, .layout=p.pl };
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &p.pipe));
    VkDescriptorSetAllocateInfo dsai = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool=dpool, .descriptorSetCount=1, .pSetLayouts=&p.dsl };
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &p.ds));
    VkDescriptorBufferInfo bis[8]; VkWriteDescriptorSet ws[8] = {0};
    for (int i=0;i<nb;i++) {
        bis[i] = (VkDescriptorBufferInfo){ .buffer=arr[i]->buf, .offset=0, .range=arr[i]->sz };
        ws[i] = (VkWriteDescriptorSet){ .sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet=p.ds, .dstBinding=i, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&bis[i] };
    }
    vkUpdateDescriptorSets(dev, nb, ws, 0, NULL);
    return p;
}

static void init_vk(void) {
    VkApplicationInfo app = { .sType=VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion=VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo=&app };
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd=0; vkEnumeratePhysicalDevices(inst, &nd, NULL);
    VkPhysicalDevice devs[8]; vkEnumeratePhysicalDevices(inst, &nd, devs);
    for (uint32_t i=0;i<nd;i++) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(devs[i], &p); if (p.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { phys=devs[i]; break; } }
    uint32_t nq=0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    VkQueueFamilyProperties qps[8]; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qps);
    for (uint32_t i=0;i<nq;i++) if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf=i; break; }
    float prio=1.0f;
    VkDeviceQueueCreateInfo qci = { .sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex=qf, .queueCount=1, .pQueuePriorities=&prio };
    VkPhysicalDeviceVulkan13Features f13 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .shaderIntegerDotProduct=VK_TRUE };
    VkPhysicalDeviceVulkan12Features f12 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext=&f13, .shaderFloat16=VK_TRUE, .shaderInt8=VK_TRUE };
    VkPhysicalDeviceVulkan11Features f11 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext=&f12, .storageBuffer16BitAccess=VK_TRUE };
    VkPhysicalDeviceFeatures2 f2 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext=&f11 };
    VkDeviceCreateInfo dci = { .sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext=&f2, .queueCreateInfoCount=1, .pQueueCreateInfos=&qci };
    VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, qf, 0, &q);
    VkCommandPoolCreateInfo cpci = { .sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex=qf };
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
    VkDescriptorPoolSize dps = { .type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=128 };
    VkDescriptorPoolCreateInfo dpci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets=32, .poolSizeCount=1, .pPoolSizes=&dps };
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
    VkFenceCreateInfo fci = { .sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
}

// =========================================================================
// PART 1: Split-K Valhall dn_L15..34 [1536, 12288] M=8 + Fused Multi-Layer CB
// =========================================================================
static void bench_splitk_and_fused(void) {
    printf("=== [EXP 1] SPLIT-K VALHALL Q8_0 GEMM ON dn_L15..34 [N=1536, K=12288, M=8] ===\n");
    uint32_t N = 1536, K = 12288, nb = K / 32;
    VBuf bwq = mk_vbuf((size_t)N * K);
    VBuf bws = mk_vbuf((size_t)N * nb * 2);
    VBuf bxq = mk_vbuf((size_t)8 * K);
    VBuf bxs = mk_vbuf((size_t)8 * nb * 4);
    VBuf bpart = mk_vbuf((size_t)16 * 8 * N * 4);
    VBuf bout  = mk_vbuf((size_t)8 * N * 4);

    // Fill deterministic weights/activations for accuracy check
    int8_t *wq = (int8_t *)bwq.map, *xq = (int8_t *)bxq.map;
    __fp16 *ws = (__fp16 *)bws.map; float *xs = (float *)bxs.map;
    for (size_t i = 0; i < (size_t)N * K; i++) wq[i] = (int8_t)((i * 13 + 7) % 17 - 8);
    for (size_t i = 0; i < (size_t)N * nb; i++) ws[i] = (__fp16)0.005f;
    for (size_t i = 0; i < (size_t)8 * K; i++) xq[i] = (int8_t)((i * 7 + 3) % 15 - 7);
    for (size_t i = 0; i < (size_t)8 * nb; i++) xs[i] = 0.01f;

    VBuf *p1b[5] = { &bwq, &bws, &bxq, &bxs, &bpart };
    VBuf *p2b[2] = { &bpart, &bout };
    char spv_sk[1280], spv_red[1280];
    if (!tripi_resolve_spv_file(NULL, "valhall_gemm8_splitk.spv", spv_sk,  sizeof(spv_sk)) ||
        !tripi_resolve_spv_file(NULL, "valhall_splitk_red.spv",   spv_red, sizeof(spv_red))) {
        fprintf(stderr, "SPIR-V shader dir not found (set TRIPI_SPV_DIR)\n");
        exit(1);
    }
    VPipe p_sk  = mk_vpipe(spv_sk,  5, p1b, 16);
    VPipe p_red = mk_vpipe(spv_red, 2, p2b, 8);

    float ref0 = 0.0f;
    uint32_t sks[5] = { 1, 2, 4, 8, 16 };
    double best_dn_ms = 1e9; uint32_t best_sk = 1;
    for (int si = 0; si < 5; si++) {
        uint32_t SK = sks[si];
        VkCommandBuffer cb;
        VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
        VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
        VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_sk.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_sk.pl, 0, 1, &p_sk.ds, 0, NULL);
        uint32_t pc1[4] = { N, K, SK, 0 };
        vkCmdPushConstants(cb, p_sk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc1);
        vkCmdDispatch(cb, (N + 127) / 128, SK, 1);
        VkMemoryBarrier mb = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_red.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_red.pl, 0, 1, &p_red.ds, 0, NULL);
        uint32_t pc2[2] = { N, SK };
        vkCmdPushConstants(cb, p_red.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc2);
        vkCmdDispatch(cb, (8 * N + 127) / 128, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cb));

        // Warmup + timed 20 iters
        VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cb };
        for (int w = 0; w < 3; w++) { VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence)); VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(dev, 1, &fence)); }
        double t0 = now_s();
        int iters = 20;
        for (int it = 0; it < iters; it++) { VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence)); VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(dev, 1, &fence)); }
        double ms = (now_s() - t0) * 1e3 / iters;
        float out0 = ((float *)bout.map)[0];
        if (si == 0) ref0 = out0;
        double ops = 2.0 * 8.0 * N * K;
        double bytes = (double)N * K * 1.0625;
        printf("  SK=%2u (%3u WGs): %5.2f ms | %5.1f GOPS | %5.2f GB/s | out[0]=%.4f (diff=%.2e)\n",
               SK, ((N+127)/128)*SK, ms, ops / (ms * 1e6), bytes / (ms * 1e6), out0, fabsf(out0 - ref0));
        if (ms < best_dn_ms) { best_dn_ms = ms; best_sk = SK; }
        vkFreeCommandBuffers(dev, pool, 1, &cb);
    }

    // EXP 1B: Fused 1-submit multi-layer command buffer for Gemma 4 E2B shared-KV layer (L15..34):
    // q [2048, 1536] + o [1536, 2048] + gu [24576, 1536] + dn [1536, 12288] (SK=best_sk) + pg [256, 1536] + pp [1536, 256]
    // Weights per L15..34 layer = 66.3 MB (allocate 1 layer weight pool reused across 5/10/20 dispatches in ONE CB!)
    printf("\n=== [EXP 1B] FUSED 1-SUBMIT MULTI-LAYER GPU COMMAND BUFFER (L15..34 shared-KV, M=8) ===\n");
    // Allocate 64 MB weight buffer for realistic DRAM streaming (4 layers distinct = 265 MB >> L2 cache!)
    int n_distinct = 4;
    VBuf lwq[4], lws[4];
    size_t l_wq_sz = (size_t)24576 * 1536 + (size_t)1536 * 12288 + (size_t)2048 * 1536 + (size_t)1536 * 2048; // 62.9 MB/layer
    for (int l = 0; l < n_distinct; l++) {
        lwq[l] = mk_vbuf(l_wq_sz);
        lws[l] = mk_vbuf(l_wq_sz / 16);
        memset(lwq[l].map, (l + 1) * 3, l_wq_sz);
        memset(lws[l].map, 0x3c, l_wq_sz / 16);
    }
    VBuf lout = mk_vbuf((size_t)16 * 8 * 24576 * 4);
    VPipe l_p_gu[4];
    for (int l = 0; l < n_distinct; l++) {
        VBuf *ba[5] = { &lwq[l], &lws[l], &bxq, &bxs, &lout };
        l_p_gu[l] = mk_vpipe(spv_sk, 5, ba, 16);
    }
    int layer_counts[3] = { 1, 5, 10 };
    for (int li = 0; li < 3; li++) {
        int NL = layer_counts[li];
        VkCommandBuffer cb;
        VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
        VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
        VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkMemoryBarrier mb = { .sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask=VK_ACCESS_SHADER_READ_BIT };
        for (int l = 0; l < NL; l++) {
            int idx = l % n_distinct;
            VPipe *vp = &l_p_gu[idx];
            // 1. q [2048, 1536], SK=4
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vp->pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vp->pl, 0, 1, &vp->ds, 0, NULL);
            uint32_t pc_q[4] = { 2048, 1536, 4, 0 };
            vkCmdPushConstants(cb, vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_q);
            vkCmdDispatch(cb, 2048/128, 4, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            // 2. o [1536, 2048], SK=4
            uint32_t pc_o[4] = { 1536, 2048, 4, 0 };
            vkCmdPushConstants(cb, vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_o);
            vkCmdDispatch(cb, 1536/128, 4, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            // 3. gu [24576, 1536], SK=1
            uint32_t pc_gu[4] = { 24576, 1536, 1, 0 };
            vkCmdPushConstants(cb, vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_gu);
            vkCmdDispatch(cb, 24576/128, 1, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            // 4. dn [1536, 12288], SK=best_sk
            uint32_t pc_dn[4] = { 1536, 12288, best_sk, 0 };
            vkCmdPushConstants(cb, vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_dn);
            vkCmdDispatch(cb, 1536/128, best_sk, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        }
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cb };
        VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence)); VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(dev, 1, &fence));
        int iters = (NL == 1) ? 10 : 5;
        double t0 = now_s();
        for (int it = 0; it < iters; it++) { VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence)); VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(dev, 1, &fence)); }
        double ms = (now_s() - t0) * 1e3 / iters;
        double layer_ops = 2.0 * 8.0 * (2048.0*1536 + 1536.0*2048 + 24576.0*1536 + 1536.0*12288);
        printf("  Fused %2d layers (1 submit): %6.2f ms total (%5.2f ms/layer) | %5.1f GOPS | %5.2f GB/s\n",
               NL, ms, ms / NL, (NL * layer_ops) / (ms * 1e6), (NL * l_wq_sz * 1.0625) / (ms * 1e6));
        vkFreeCommandBuffers(dev, pool, 1, &cb);
    }
    vkDeviceWaitIdle(dev);
}

// =========================================================================
// PART 2: Exact Gemma 4 E2B MTP Drafter (82.66 MB, M=1) on 6T & 8T Cortex-A720
// =========================================================================
typedef struct { int N, K; int8_t *wq; __fp16 *ws; float *y; } MtpMat;
static MtpMat mtp_mats[19];
static int8_t *mtp_xq; static float *mtp_xs;
typedef struct { int tid, nt, cpu_id; int mat_idx; } MtpW;
static volatile int m_go = 0, m_done = 0, m_cur = 0, m_nt = 0;
static pthread_t m_th[8]; static MtpW m_ws[8];

static void *mtp_worker(void *arg) {
    MtpW *w = (MtpW *)arg;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(w->cpu_id, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    int last = 0;
    while (1) {
        int cur;
        while ((cur = __atomic_load_n(&m_go, __ATOMIC_ACQUIRE)) == last) {}
        if (cur < 0) return NULL;
        last = cur;
        MtpMat *mm = &mtp_mats[m_cur];
        int N = mm->N, K = mm->K, nb = K / 32;
        int chunk = (N + m_nt - 1) / m_nt;
        int r0 = w->tid * chunk, r1 = r0 + chunk; if (r1 > N) r1 = N;
        for (int r = r0; r < r1; r++) {
            const int8_t *wr = mm->wq + (size_t)r * K;
            const __fp16 *sr = mm->ws + (size_t)r * nb;
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                int32x4_t s = vdupq_n_s32(0);
                s = vdotq_s32(s, vld1q_s8(wr + b * 32),      vld1q_s8(mtp_xq + b * 32));
                s = vdotq_s32(s, vld1q_s8(wr + b * 32 + 16), vld1q_s8(mtp_xq + b * 32 + 16));
                acc += (float)vaddvq_s32(s) * ((float)sr[b] * mtp_xs[b]);
            }
            mm->y[r] = acc;
        }
        __atomic_fetch_add(&m_done, 1, __ATOMIC_RELEASE);
    }
}

static void run_mtp_mat(int idx) {
    m_cur = idx;
    __atomic_store_n(&m_done, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&m_go, 1, __ATOMIC_RELEASE);
    while (__atomic_load_n(&m_done, __ATOMIC_ACQUIRE) < m_nt) {}
}

static void bench_mtp_cpu(void) {
    printf("\n=== [EXP 2] EXACT GEMMA 4 E2B MTP DRAFTER (82.66 MB, M=1) ON CORTEX-A720 CPU ===\n");
    // Exact 19 matrices of Gemma 4 E2B MTP drafter:
    int shapes[19][2] = {
        {256, 3072}, // pre
        {1024, 256}, {256, 1024}, {4096, 256}, {256, 2048}, // D0
        {1024, 256}, {256, 1024}, {4096, 256}, {256, 2048}, // D1
        {1024, 256}, {256, 1024}, {4096, 256}, {256, 2048}, // D2
        {2048, 256}, {256, 2048}, {4096, 256}, {256, 2048}, // D3
        {1536, 256}, // post
        {262144, 256}, // head (71.3 MB!)
    };
    mtp_xq = aligned_alloc(64, 4096); mtp_xs = aligned_alloc(64, 512);
    memset(mtp_xq, 3, 4096); for (int i=0;i<128;i++) mtp_xs[i] = 0.01f;
    size_t tot_bytes = 0;
    for (int i = 0; i < 19; i++) {
        mtp_mats[i].N = shapes[i][0]; mtp_mats[i].K = shapes[i][1];
        size_t wqsz = (size_t)shapes[i][0] * shapes[i][1];
        size_t wssz = (size_t)shapes[i][0] * (shapes[i][1] / 32) * 2;
        mtp_mats[i].wq = aligned_alloc(64, (wqsz + 63) & ~63ULL);
        mtp_mats[i].ws = aligned_alloc(64, (wssz + 63) & ~63ULL);
        mtp_mats[i].y  = aligned_alloc(64, ((size_t)shapes[i][0] * 4 + 63) & ~63ULL);
        memset(mtp_mats[i].wq, (i + 1) & 31, wqsz);
        memset(mtp_mats[i].ws, 0x3c, wssz);
        tot_bytes += wqsz + wssz;
    }

    const int cpus_6[6] = { 5, 6, 7, 8, 10, 11 };
    const int cpus_8[8] = { 0, 5, 6, 7, 8, 9, 10, 11 };
    int configs[2] = { 6, 8 };
    for (int ci = 0; ci < 2; ci++) {
        m_nt = configs[ci]; m_go = 0;
        const int *cset = (m_nt == 6) ? cpus_6 : cpus_8;
        for (int t = 0; t < m_nt; t++) {
            m_ws[t] = (MtpW){ .tid=t, .nt=m_nt, .cpu_id=cset[t] };
            pthread_create(&m_th[t], NULL, mtp_worker, &m_ws[t]);
        }
        // Warmup
        for (int w = 0; w < 3; w++) for (int i = 0; i < 19; i++) run_mtp_mat(i);
        int iters = 30;
        double t_body = 0.0, t_head = 0.0;
        for (int it = 0; it < iters; it++) {
            double t0 = now_s();
            for (int i = 0; i < 18; i++) run_mtp_mat(i);
            double t1 = now_s();
            run_mtp_mat(18);
            double t2 = now_s();
            t_body += (t1 - t0) * 1e3;
            t_head += (t2 - t1) * 1e3;
        }
        t_body /= iters; t_head /= iters;
        double tot_ms = t_body + t_head;
        printf("  CPU %dT A720: body(11.4MB)=%4.2f ms | head(71.3MB)=%4.2f ms | TOTAL=%4.2f ms/draft (%.2f GB/s) | 4.8 drafts/pass = %5.1f ms (vs 22.5 ms NPU = %.2fx!)\n",
               m_nt, t_body, t_head, tot_ms, tot_bytes / (tot_ms * 1e6), tot_ms * 4.8, 22.5 / (tot_ms * 4.8));
        __atomic_store_n(&m_go, -1, __ATOMIC_RELEASE);
        for (int t = 0; t < m_nt; t++) pthread_join(m_th[t], NULL);
    }
}

int main(void) {
    init_vk();
    bench_splitk_and_fused();
    bench_mtp_cpu();
    return 0;
}
