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

#define VK_CHECK(x) do { VkResult r = (x); if (r) { fprintf(stderr, "VK ERR %d at line %d\n", r, __LINE__); exit(1); } } while(0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; size_t sz; } VBuf;
typedef struct { VkShaderModule sm; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkDescriptorSet ds; } VPipe;

static VkInstance inst;
static VkPhysicalDevice phys;
static VkDevice dev;
static VkQueue q;
static uint32_t qf;
static VkCommandPool pool;
static VkDescriptorPool dpool;
static VkFence fence;

static VBuf mk_vbuf_mt(size_t sz, uint32_t mt) {
    VBuf b = {0}; b.sz = sz;
    VkBufferCreateInfo bi = { .sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size=sz,
        .usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT };
    VK_CHECK(vkCreateBuffer(dev, &bi, NULL, &b.buf));
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize=req.size, .memoryTypeIndex=mt };
    VK_CHECK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (mt == 1) VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.map));
    return b;
}

static void free_vbuf(VBuf *b) {
    if (b->map) vkUnmapMemory(dev, b->mem);
    if (b->mem) vkFreeMemory(dev, b->mem, NULL);
    if (b->buf) vkDestroyBuffer(dev, b->buf, NULL);
    memset(b, 0, sizeof(*b));
}

static VPipe mk_vpipe(const char *spv, int nb, VBuf **arr, uint32_t pcb) {
    VPipe p = {0};
    VkDescriptorSetLayoutBinding bs[8] = {0};
    for (int i = 0; i < nb; i++) {
        bs[i].binding = i; bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bs[i].descriptorCount = 1; bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount=nb, .pBindings=bs };
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dci, NULL, &p.dsl));
    VkPushConstantRange pcr = { .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT, .offset=0, .size=pcb };
    VkPipelineLayoutCreateInfo lci = { .sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount=1, .pSetLayouts=&p.dsl, .pushConstantRangeCount=1, .pPushConstantRanges=&pcr };
    VK_CHECK(vkCreatePipelineLayout(dev, &lci, NULL, &p.pl));
    FILE *f = fopen(spv, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", spv); exit(1); }
    fseek(f, 0, SEEK_END); size_t len = (size_t)ftell(f); rewind(f);
    uint32_t *code = malloc(len);
    if (fread(code, 1, len, f) != len) exit(1);
    fclose(f);
    VkShaderModuleCreateInfo smci = { .sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize=len, .pCode=code };
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &p.sm));
    free(code);
    VkComputePipelineCreateInfo pci = { .sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage=VK_SHADER_STAGE_COMPUTE_BIT, .module=p.sm, .pName="main" }, .layout=p.pl };
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &p.pipe));
    VkDescriptorSetAllocateInfo dsai = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool=dpool, .descriptorSetCount=1, .pSetLayouts=&p.dsl };
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &p.ds));
    VkDescriptorBufferInfo bis[8]; VkWriteDescriptorSet ws[8] = {0};
    for (int i = 0; i < nb; i++) {
        bis[i] = (VkDescriptorBufferInfo){ .buffer=arr[i]->buf, .offset=0, .range=arr[i]->sz };
        ws[i] = (VkWriteDescriptorSet){ .sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet=p.ds, .dstBinding=i, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&bis[i] };
    }
    vkUpdateDescriptorSets(dev, nb, ws, 0, NULL);
    return p;
}

static void init_vk(void) {
    VkApplicationInfo app = { .sType=VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion=VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo=&app };
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, NULL);
    VkPhysicalDevice devs[8]; vkEnumeratePhysicalDevices(inst, &nd, devs);
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { phys = devs[i]; break; }
    }
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    VkQueueFamilyProperties qps[8]; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qps);
    for (uint32_t i = 0; i < nq; i++) if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex=qf, .queueCount=1, .pQueuePriorities=&prio };
    VkPhysicalDeviceVulkan13Features f13 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .shaderIntegerDotProduct=VK_TRUE };
    VkPhysicalDeviceVulkan12Features f12 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext=&f13, .shaderFloat16=VK_TRUE, .shaderInt8=VK_TRUE };
    VkPhysicalDeviceVulkan11Features f11 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext=&f12, .storageBuffer16BitAccess=VK_TRUE };
    VkPhysicalDeviceFeatures2 f2 = { .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext=&f11 };
    VkDeviceCreateInfo dci = { .sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext=&f2, .queueCreateInfoCount=1, .pQueueCreateInfos=&qci };
    VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, qf, 0, &q);
    VkCommandPoolCreateInfo cpci = { .sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex=qf, .flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
    VkDescriptorPoolSize dps = { .type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=512 };
    VkDescriptorPoolCreateInfo dpci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets=128, .poolSizeCount=1, .pPoolSizes=&dps };
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
    VkFenceCreateInfo fci = { .sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
}

static void __attribute__((unused)) bench_peaks(void) {
    printf("=== [1] MALI-G720 MC10 RAW ALU & DRAM BANDWIDTH CEILINGS ===\n");
    size_t bw_bytes = 64ULL * 1024 * 1024;
    VBuf bin0 = mk_vbuf_mt(bw_bytes, 0); // DEVICE_LOCAL only
    VBuf bin1 = mk_vbuf_mt(bw_bytes, 1); // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
    memset(bin1.map, 0x55, bw_bytes);
    VBuf bout = mk_vbuf_mt(4096, 1);
    VBuf *a0[2] = { &bin0, &bout };
    VBuf *a1[2] = { &bin1, &bout };
    char spv_peak[1280];
    if (!tripi_resolve_spv_file(NULL, "valhall_peak_probe.spv", spv_peak, sizeof(spv_peak))) {
        fprintf(stderr, "SPIR-V shader dir not found (set TRIPI_SPV_DIR)\n");
        exit(1);
    }
    VPipe p0 = mk_vpipe(spv_peak, 2, a0, 16);
    VPipe p1 = mk_vpipe(spv_peak, 2, a1, 16);

    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
    VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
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
        for (int w = 0; w < 3; w++) { VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence)); VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(dev, 1, &fence)); }
        double t0 = now_s();
        for (int r = 0; r < 10; r++) { VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence)); while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) {} VK_CHECK(vkResetFences(dev, 1, &fence)); }
        double ms = (now_s() - t0) * 1e3 / 10;
        double ops = (double)wgs * 128.0 * iters * 32.0;
        printf("  %s : %6.3f ms | %7.1f GOPS\n", names[m], ms, ops / (ms * 1e6));
    }
    for (int mt = 0; mt < 2; mt++) {
        VPipe *vp = (mt == 0) ? &p0 : &p1;
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vp->pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vp->pl, 0, 1, &vp->ds, 0, NULL);
        uint32_t pc[4] = { 3, 0, (uint32_t)(bw_bytes / 16), 0 };
        vkCmdPushConstants(cb, vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cb, 256, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cb));
        for (int w = 0; w < 3; w++) { VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence)); VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(dev, 1, &fence)); }
        double t0 = now_s();
        for (int r = 0; r < 20; r++) { VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence)); while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) {} VK_CHECK(vkResetFences(dev, 1, &fence)); }
        double ms = (now_s() - t0) * 1e3 / 20;
        printf("  DRAM Read 64MB (mt=%d %s) : %6.3f ms | %6.2f GB/s\n",
               mt, mt == 0 ? "DEV_LOCAL  " : "HOST_COHER ", ms, (double)bw_bytes / (ms * 1e6));
    }
    vkFreeCommandBuffers(dev, pool, 1, &cb);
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
    VBuf bwq_s = mk_vbuf_mt((size_t)N * K / 2, 1);
    VBuf bws_s = mk_vbuf_mt((size_t)N * ng * 2, 1);
    VBuf bxq   = mk_vbuf_mt((size_t)maxM * K, 1);
    VBuf bxs   = mk_vbuf_mt((size_t)maxM * ng * 8, 1);
    VBuf bxf   = mk_vbuf_mt((size_t)maxM * K * 2, 1);
    VBuf bout  = mk_vbuf_mt((size_t)SK * maxM * N * 4, 1);

    uint8_t *u_nk = malloc((size_t)N * K);
    __fp16  *s_ng = malloc((size_t)N * ng * 2);
    for (size_t i = 0; i < (size_t)N * K; i++) u_nk[i] = (uint8_t)((i * 7 + 3) % 15 + 1);
    for (size_t i = 0; i < (size_t)N * ng; i++) s_ng[i] = (__fp16)(0.02f + 0.005f * (float)(i % 5));
    pack_q4(N, K, u_nk, s_ng, (uint32_t *)bwq_s.map, (__fp16 *)bws_s.map);

    VBuf bwq_d = {0}, bws_d = {0};
    VBuf *bwq_use = &bwq_s, *bws_use = &bws_s;
    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
    VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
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
        VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));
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

    VBuf *ai_arr[5] = { bwq_use, bws_use, &bxq, &bxs, &bout };
    char spv_v14[1280], spv_v15[1280], spv_v16[1280], spv_v17[1280];
    if (!tripi_resolve_spv_file(NULL, "valhall_q4_v14_sg_4x2_iacc.spv", spv_v14, sizeof(spv_v14)) ||
        !tripi_resolve_spv_file(NULL, "valhall_q4_v15_sg_8x2_iacc.spv", spv_v15, sizeof(spv_v15)) ||
        !tripi_resolve_spv_file(NULL, "valhall_q4_v16_sg_4x3_iacc.spv", spv_v16, sizeof(spv_v16)) ||
        !tripi_resolve_spv_file(NULL, "valhall_q4_v17_sg_6x2_iacc.spv", spv_v17, sizeof(spv_v17))) {
        fprintf(stderr, "SPIR-V shader dir not found (set TRIPI_SPV_DIR)\n");
        exit(1);
    }
    VPipe p_v14 = mk_vpipe(spv_v14, 5, ai_arr, 16);
    VPipe p_v15 = mk_vpipe(spv_v15, 5, ai_arr, 16);
    VPipe p_v16 = mk_vpipe(spv_v16, 5, ai_arr, 16);
    VPipe p_v17 = mk_vpipe(spv_v17, 5, ai_arr, 16);

    uint32_t Ms[4] = { 8, 12, 24, 48 };
    const char *knames[4] = { "V14_4x2_I ", "V15_8x2_I ", "V16_4x3_I ", "V17_6x2_I " };
    VPipe *pipes[4] = { &p_v14, &p_v15, &p_v16, &p_v17 };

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
            for (int w = 0; w < 4; w++) { VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence)); VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(dev, 1, &fence)); }

            float max_err = 0.0f;
            const float *oy = (const float *)bout.map;
            for (uint32_t m = 0; m < M; m++)
                for (uint32_t n = 0; n < 8; n++) {
                    float v = 0.0f;
                    for (uint32_t sk = 0; sk < SK; sk++) v += oy[(size_t)(sk * M + m) * N + n];
                    float e = fabsf(v - ref[m][n]); if (e > max_err) max_err = e;
                }

            int iters = (ops > 5e8) ? 20 : 40;
            double t0 = now_s();
            for (int it = 0; it < iters; it++) {
                VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence));
                while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) {}
                VK_CHECK(vkResetFences(dev, 1, &fence));
            }
            double ms = (now_s() - t0) * 1e3 / iters;
            printf("  M=%2u %-10s (%3ux%ux%u): %6.3f ms | %6.1f GOPS | %5.2f GB/s | err=%.4f\n",
                   M, knames[ki], gx, gy, SK, ms, ops / (ms * 1e6), bytes / (ms * 1e6), max_err);
        }
    }
    vkFreeCommandBuffers(dev, pool, 1, &cb);
    free_vbuf(&bwq_s); free_vbuf(&bws_s); free_vbuf(&bxq); free_vbuf(&bxs); free_vbuf(&bxf); free_vbuf(&bout);
    if (use_mt0) { free_vbuf(&bwq_d); free_vbuf(&bws_d); }
}

int main(void) {
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(11, &cs);
    sched_setaffinity(0, sizeof(cs), &cs);
    init_vk();
    bench_kernels("gu_L15 25pct (mt=1)", 6144, 1536, 1, 0);
    bench_kernels("gu_L15 full  (mt=1)", 24576, 1536, 1, 0);
    bench_kernels("dn_L15 50pct SK=8  ", 768, 12288, 8, 0);
    bench_kernels("dn_L15 33pct SK=8  ", 512, 12288, 8, 0);
    vkDeviceWaitIdle(dev);
    return 0;
}
