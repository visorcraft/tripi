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

#define VK_CHECK(x) do { VkResult r = (x); if (r) { fprintf(stderr, "VK ERR %d at line %d\n", r, __LINE__); exit(1); } } while(0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; size_t sz; } VBuf;
typedef struct { VkShaderModule sm; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkDescriptorSet ds; } VPipe;

static VkInstance inst; static VkPhysicalDevice phys; static VkDevice dev; static VkQueue q;
static uint32_t qf; static VkCommandPool pool; static VkDescriptorPool dpool;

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
    VkDescriptorPoolSize dps = { .type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=128 };
    VkDescriptorPoolCreateInfo dpci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets=32, .poolSizeCount=1, .pPoolSizes=&dps };
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
}

int main(void) {
    const uint32_t K = 1536, ng = K / 128, nb = K / 32;
    const uint32_t MAX_GPU_N = 98304;
    const uint32_t MAX_CPU_N = 225280;

    init_vk();
    VBuf bwq   = mk_vbuf((size_t)MAX_GPU_N * K / 2);
    VBuf bws   = mk_vbuf((size_t)MAX_GPU_N * ng * 2);
    VBuf bxq   = mk_vbuf((size_t)12 * K);
    VBuf bxs   = mk_vbuf((size_t)12 * ng * 8);
    uint32_t max_nsg = (MAX_GPU_N + 31) / 32;
    VBuf bomax = mk_vbuf((size_t)12 * max_nsg * 4);
    VBuf boid  = mk_vbuf((size_t)12 * max_nsg * 4);
    VBuf bfmax = mk_vbuf(64);
    VBuf bfid  = mk_vbuf(64);
    VBuf bflag = mk_vbuf(64);
    memset(bwq.map, 0x77, bwq.sz);
    memset(bws.map, 0x2c, bws.sz);
    memset(bxq.map, 3, bxq.sz);
    float *xs = (float *)bxs.map;
    for (size_t i = 0; i < 12 * ng; i++) { xs[i * 2] = 0.01f; xs[i * 2 + 1] = -0.1f; }

    VBuf *hb[6] = { &bwq, &bws, &bxq, &bxs, &bomax, &boid };
    VBuf *rb[4] = { &bomax, &boid, &bfmax, &bfid };
    VBuf *fb[1] = { &bflag };
    char p_head_path[1280], p_red_path[1280], p_nop_path[1280];
    if (!tripi_resolve_spv_file(NULL, "valhall_head_q4_g128_m8.spv", p_head_path, sizeof(p_head_path)) ||
        !tripi_resolve_spv_file(NULL, "valhall_head_reduce.spv",     p_red_path,  sizeof(p_red_path))  ||
        !tripi_resolve_spv_file(NULL, "valhall_nop.spv",             p_nop_path,  sizeof(p_nop_path))) {
        fprintf(stderr, "SPIR-V shader dir not found (set TRIPI_SPV_DIR)\n");
        return 1;
    }
    VPipe p_head = mk_vpipe(p_head_path, 6, hb, 24);
    VPipe p_red  = mk_vpipe(p_red_path,  4, rb, 8);
    VPipe p_nop  = mk_vpipe(p_nop_path,  1, fb, 4);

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
    VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
    VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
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
                for (int w = 0; w < 3; w++) { *gflag = 0; __asm__ volatile("dsb sy":::"memory"); VK_CHECK(vkQueueSubmit(q, 1, &sbi, VK_NULL_HANDLE)); while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77) {} }
                double t0 = now_s();
                for (int r = 0; r < 10; r++) { *gflag = 0; __asm__ volatile("dsb sy":::"memory"); VK_CHECK(vkQueueSubmit(q, 1, &sbi, VK_NULL_HANDLE)); while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77) {} }
                gpu_solo_ms = (now_s() - t0) * 1e3 / 10;
            }

            float gmax[12], cmax[12]; int32_t gid[12], cid[12]; double gms, cms;
            for (int w = 0; w < 3; w++) {
                if (gN > 0) { *gflag = 0; __asm__ volatile("dsb sy":::"memory"); VK_CHECK(vkQueueSubmit(q, 1, &sbi, VK_NULL_HANDLE)); }
                tripi_head_launch(h_raw, w_out, 1e-6f, (int)M);
                tripi_head_wait((int)M, gmax, gid, cmax, cid, &gms, &cms);
                if (gN > 0) while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77) {}
            }

            int reps = 15;
            double cpu_sum = 0.0, wall_sum = 0.0, gwait_sum = 0.0;
            for (int r = 0; r < reps; r++) {
                double t0 = now_s();
                if (gN > 0) { *gflag = 0; __asm__ volatile("dsb sy":::"memory"); VK_CHECK(vkQueueSubmit(q, 1, &sbi, VK_NULL_HANDLE)); }
                tripi_head_launch(h_raw, w_out, 1e-6f, (int)M);
                tripi_head_wait((int)M, gmax, gid, cmax, cid, &gms, &cms);
                double t1 = now_s();
                if (gN > 0) while (__atomic_load_n(gflag, __ATOMIC_ACQUIRE) != 77) {}
                double t2 = now_s();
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
    vkDeviceWaitIdle(dev);
    return 0;
}
