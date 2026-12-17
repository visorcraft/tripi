#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>
#include <time.h>
#include <sched.h>
#include <vulkan/vulkan.h>
#include "tripi_paths.h"

#define VK_CHECK(x) do { VkResult r = (x); if (r) { fprintf(stderr, "VK ERR %d at line %d\n", r, __LINE__); exit(1); } } while(0)

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int s) { (void)s; g_stop = 1; }

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; size_t sz; } VBuf;

static VBuf mk_vbuf(VkDevice dev, size_t sz, uint32_t mt) {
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

static void free_vbuf(VkDevice dev, VBuf *b) {
    if (b->map) vkUnmapMemory(dev, b->mem);
    if (b->mem) vkFreeMemory(dev, b->mem, NULL);
    if (b->buf) vkDestroyBuffer(dev, b->buf, NULL);
    memset(b, 0, sizeof(*b));
}

int main(int argc, char **argv) {
    int pin_cpu = 1;          /* default: Cortex-A520 eco core cpu1 (zero A720 contention!) */
    int M = 48, N = 12288, K = 1536;
    double max_secs = 0.0;    /* 0 = run until SIGTERM */
    int sleep_us = 0;         /* pacing delay between batches (us) */
    const char *spv_path = NULL;
    char spv_buf[1280];

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu") && i + 1 < argc) pin_cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--M") && i + 1 < argc) M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--N") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--K") && i + 1 < argc) K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--secs") && i + 1 < argc) max_secs = atof(argv[++i]);
        else if (!strcmp(argv[i], "--sleep-us") && i + 1 < argc) sleep_us = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--spv") && i + 1 < argc) spv_path = argv[++i];
    }
    if (!spv_path) {
        spv_path = tripi_resolve_spv_file(NULL, "valhall_q4_v10_sg_8x2_lr.spv", spv_buf, sizeof(spv_buf));
        if (!spv_path) {
            fprintf(stderr, "SPIR-V shader dir not found (pass --spv or set TRIPI_SPV_DIR)\n");
            return 1;
        }
    }

    if (pin_cpu >= 0) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(pin_cpu, &cs);
        (void)sched_setaffinity(0, sizeof(cs), &cs);
    }

    struct sigaction sa = {0};
    sa.sa_handler = on_sig;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    VkInstance inst; VkPhysicalDevice phys = VK_NULL_HANDLE; VkDevice dev; VkQueue q;
    uint32_t qf = 0;
    VkApplicationInfo app = { .sType=VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion=VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo=&app };
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, NULL);
    VkPhysicalDevice devs[8]; vkEnumeratePhysicalDevices(inst, &nd, devs);
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { phys = devs[i]; break; }
    }
    if (!phys) { fprintf(stderr, "no integrated GPU found\n"); return 1; }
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

    VkCommandPool pool;
    VkCommandPoolCreateInfo cpci = { .sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex=qf, .flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
    VkDescriptorPool dpool;
    VkDescriptorPoolSize dps = { .type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=16 };
    VkDescriptorPoolCreateInfo dpci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets=4, .poolSizeCount=1, .pPoolSizes=&dps };
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
    VkFence fence;
    VkFenceCreateInfo fci = { .sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));

    int ng = K / 128;
    VBuf bxq = mk_vbuf(dev, (size_t)M * K, 1);
    VBuf bxs = mk_vbuf(dev, (size_t)M * ng * 8, 1);  /* vec2 per (m, g) */
    VBuf bwq = mk_vbuf(dev, (size_t)N * (K / 2), 1);
    VBuf bws = mk_vbuf(dev, (size_t)N * ng * 2, 1);
    VBuf bout = mk_vbuf(dev, (size_t)M * N * 4, 1);
    memset(bxq.map, 0x11, bxq.sz);
    memset(bxs.map, 0x00, bxs.sz);
    memset(bwq.map, 0x55, bwq.sz);
    memset(bws.map, 0x3c, bws.sz);

    VkDescriptorSetLayoutBinding bs[5] = {0};
    for (int i = 0; i < 5; i++) {
        bs[i].binding = i; bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bs[i].descriptorCount = 1; bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayout dsl;
    VkDescriptorSetLayoutCreateInfo dslci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount=5, .pBindings=bs };
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
    VkPushConstantRange pcr = { .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT, .offset=0, .size=16 };
    VkPipelineLayout pl;
    VkPipelineLayoutCreateInfo lci = { .sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount=1, .pSetLayouts=&dsl, .pushConstantRangeCount=1, .pPushConstantRanges=&pcr };
    VK_CHECK(vkCreatePipelineLayout(dev, &lci, NULL, &pl));

    FILE *f = fopen(spv_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", spv_path); return 1; }
    fseek(f, 0, SEEK_END); size_t len = (size_t)ftell(f); rewind(f);
    uint32_t *code = malloc(len);
    if (fread(code, 1, len, f) != len) return 1;
    fclose(f);
    VkShaderModule sm;
    VkShaderModuleCreateInfo smci = { .sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize=len, .pCode=code };
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    free(code);

    VkPipeline pipe;
    VkComputePipelineCreateInfo pci = { .sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage=VK_SHADER_STAGE_COMPUTE_BIT, .module=sm, .pName="main" }, .layout=pl };
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe));

    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo dsai = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool=dpool, .descriptorSetCount=1, .pSetLayouts=&dsl };
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    /* V10_8x2_LR exact binding order: 0=Wq, 1=Ws, 2=Xq, 3=Xs, 4=Out */
    VBuf *arr[5] = { &bwq, &bws, &bxq, &bxs, &bout };
    VkDescriptorBufferInfo bis[5]; VkWriteDescriptorSet ws[5] = {0};
    for (int i = 0; i < 5; i++) {
        bis[i] = (VkDescriptorBufferInfo){ .buffer=arr[i]->buf, .offset=0, .range=arr[i]->sz };
        ws[i] = (VkWriteDescriptorSet){ .sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet=ds, .dstBinding=i, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&bis[i] };
    }
    vkUpdateDescriptorSets(dev, 5, ws, 0, NULL);

    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo cbai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    /* V10_8x2_LR exact push constants: { N, K, M, SK } */
    uint32_t pc[4] = { (uint32_t)N, (uint32_t)K, (uint32_t)M, 1u };
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    /* V10_8x2_LR: local_size_x=64, 4 subgroups * 32 cols = 128 cols/WG, 8 rows/WG */
    vkCmdDispatch(cb, (uint32_t)((N + 127) / 128), (uint32_t)((M + 7) / 8), 1);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkSubmitInfo si = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cb };
    /* Warmup */
    for (int w = 0; w < 3; w++) {
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VK_CHECK(vkQueueSubmit(q, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    printf("READY\n");
    fflush(stdout);

    double t0 = now_s();
    uint64_t iters = 0;
    while (!g_stop) {
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VK_CHECK(vkQueueSubmit(q, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        iters++;
        if (sleep_us > 0 && !g_stop) usleep((useconds_t)sleep_us);
        if (max_secs > 0.0 && (now_s() - t0) >= max_secs) break;
    }
    double dt = now_s() - t0;
    VK_CHECK(vkQueueWaitIdle(q));

    double flops_per_iter = 2.0 * (double)M * (double)N * (double)K;
    double bytes_per_iter = (double)N * (double)K * 0.5 + (double)N * (double)ng * 2.0;
    double gops = (dt > 0.0) ? (iters * flops_per_iter / dt / 1e9) : 0.0;
    double gbs  = (dt > 0.0) ? (iters * bytes_per_iter / dt / 1e9) : 0.0;
    printf("{\"iters\": %llu, \"elapsed_s\": %.4f, \"ms_per_iter\": %.3f, \"gops\": %.2f, \"gbs\": %.2f, \"cpu\": %d, \"M\": %d, \"N\": %d, \"K\": %d, \"sleep_us\": %d}\n",
           (unsigned long long)iters, dt, iters ? (dt * 1e3 / iters) : 0.0, gops, gbs, pin_cpu, M, N, K, sleep_us);
    fflush(stdout);

    vkDestroyFence(dev, fence, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    free_vbuf(dev, &bxq); free_vbuf(dev, &bxs); free_vbuf(dev, &bwq); free_vbuf(dev, &bws); free_vbuf(dev, &bout);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
