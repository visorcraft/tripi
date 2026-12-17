// Iter 179 Permanent Probe: Direct /dev/aipu <-> Mali-G720 PanVK dma-buf Zero-Copy C-Tile Interop & Coherence Test!
// Empirically tests:
//   (1) AIPU_IOCTL_ALLOC_DMA_BUF (ASID_0 NPU buffer -> dma-buf fd) -> PanVK VK_EXT_external_memory_dma_buf import
//   (2) Real valhall_chain_sk_red.spv C-tile write directly into imported NPU dma-buf + coherence & timing check
//   (3) Reverse direction: PanVK vkGetMemoryFdKHR export -> AIPU_IOCTL_ATTACH_DMA_BUF
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include "tripi_paths.h"

#define AIPU_IOCTL_MAGIC 'A'
struct aipu_dma_buf_request { int fd; uint64_t bytes; uint64_t exec_id; };
struct aipu_dma_buf { int fd; uint64_t pa; uint64_t bytes; uint64_t exec_id; };
#define AIPU_IOCTL_ALLOC_DMA_BUF    _IOR(AIPU_IOCTL_MAGIC, 15, struct aipu_dma_buf_request)
#define AIPU_IOCTL_FREE_DMA_BUF     _IOW(AIPU_IOCTL_MAGIC, 16, int)
#define AIPU_IOCTL_GET_DMA_BUF_INFO _IOWR(AIPU_IOCTL_MAGIC, 17, struct aipu_dma_buf)
#define AIPU_IOCTL_ATTACH_DMA_BUF   _IOWR(AIPU_IOCTL_MAGIC, 19, struct aipu_dma_buf)
#define AIPU_IOCTL_DETACH_DMA_BUF   _IOW(AIPU_IOCTL_MAGIC, 20, int)

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline void inval_range(void *p, size_t n) {
    uintptr_t a = (uintptr_t)p & ~63ULL, e = (uintptr_t)p + n;
    for (; a < e; a += 64) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

static uint32_t *load_spv(const char *path, size_t *sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = malloc((size_t)n);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *sz = (size_t)n;
    return buf;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Iter 179 Direct /dev/aipu <-> PanVK dma-buf Zero-Copy C-Tile Probe ===\n");
    int aipu_fd = open("/dev/aipu", O_RDWR);
    if (aipu_fd < 0) {
        printf("  FAIL open(/dev/aipu): %s\n", strerror(errno));
        return 1;
    }

    // 1. Initialize Vulkan with VK_KHR_external_memory_fd + VK_EXT_external_memory_dma_buf
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("  FAIL vkCreateInstance\n"); return 1; }
    uint32_t nd = 1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    vkEnumeratePhysicalDevices(inst, &nd, &phys);

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, NULL);
    VkQueueFamilyProperties *qfp = calloc(qfc, sizeof(*qfp));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfc, qfp);
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qfc; i++) if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    free(qfp);

    const char *exts[] = { VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 2, .ppEnabledExtensionNames = exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VkResult vr = vkCreateDevice(phys, &dci, NULL, &dev);
    if (vr != VK_SUCCESS) {
        printf("  FAIL vkCreateDevice with dma-buf exts: %d\n", (int)vr);
        return 1;
    }
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0, &q);

    PFN_vkGetMemoryFdPropertiesKHR pGetMemFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");
    PFN_vkGetMemoryFdKHR pGetMemFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdKHR");
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    printf("  Vulkan device ready: %u memory types, GetMemFdProps=%p, GetMemFd=%p\n",
           mp.memoryTypeCount, (void *)pGetMemFdProps, (void *)pGetMemFd);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        printf("    memType[%u]: flags=0x%x\n", i, mp.memoryTypes[i].propertyFlags);
    }

    // -----------------------------------------------------------------------
    // TEST 1: AIPU_IOCTL_ALLOC_DMA_BUF -> PanVK VK_EXT_external_memory_dma_buf
    // -----------------------------------------------------------------------
    const size_t SZ = 2 * 1024 * 1024; // 2 MB (>= M=48 GPU ct_gu slice 20*2304*4 = 184 KB)
    struct aipu_dma_buf_request req = { .fd = -1, .bytes = SZ };
    int rc = ioctl(aipu_fd, AIPU_IOCTL_ALLOC_DMA_BUF, &req);
    printf("\n[Test 1] AIPU_IOCTL_ALLOC_DMA_BUF(2MB): rc=%d fd=%d errno=%d\n", rc, req.fd, rc < 0 ? errno : 0);
    if (rc == 0 && req.fd >= 0) {
        struct aipu_dma_buf info = { .fd = req.fd, .pa = 0, .bytes = 0 };
        int rc2 = ioctl(aipu_fd, AIPU_IOCTL_GET_DMA_BUF_INFO, &info);
        printf("  AIPU_IOCTL_GET_DMA_BUF_INFO: rc=%d pa=0x%llx bytes=%llu\n",
               rc2, (unsigned long long)info.pa, (unsigned long long)info.bytes);

        void *cpu_map = mmap(NULL, info.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, req.fd, 0);
        printf("  mmap(aipu dma_buf): %p (errno=%d)\n", cpu_map, cpu_map == MAP_FAILED ? errno : 0);

        VkMemoryFdPropertiesKHR fd_props = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
        vr = pGetMemFdProps(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, req.fd, &fd_props);
        printf("  vkGetMemoryFdPropertiesKHR: vr=%d memoryTypeBits=0x%x\n", (int)vr, fd_props.memoryTypeBits);

        if (vr == VK_SUCCESS && fd_props.memoryTypeBits != 0) {
            VkExternalMemoryBufferCreateInfo emb = {
                .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
                .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            VkBufferCreateInfo bci = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &emb,
                .size = info.bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            VkBuffer imp_buf = VK_NULL_HANDLE;
            vr = vkCreateBuffer(dev, &bci, NULL, &imp_buf);
            VkMemoryRequirements mreq;
            vkGetBufferMemoryRequirements(dev, imp_buf, &mreq);
            uint32_t valid = mreq.memoryTypeBits & fd_props.memoryTypeBits;
            uint32_t mt = 0;
            while (mt < mp.memoryTypeCount && !(valid & (1u << mt))) mt++;
            printf("  Buffer reqs: sz=%llu align=%llu valid_bits=0x%x chosen_mt=%u\n",
                   (unsigned long long)mreq.size, (unsigned long long)mreq.alignment, valid, mt);

            int dup_fd = dup(req.fd);
            VkImportMemoryFdInfoKHR imp_fd = {
                .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
                .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                .fd = dup_fd,
            };
            VkMemoryAllocateInfo mai = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &imp_fd,
                .allocationSize = info.bytes, .memoryTypeIndex = mt,
            };
            VkDeviceMemory imp_mem = VK_NULL_HANDLE;
            vr = vkAllocateMemory(dev, &mai, NULL, &imp_mem);
            printf("  vkAllocateMemory(import aipu dma_buf): vr=%d\n", (int)vr);
            if (vr == VK_SUCCESS) {
                vr = vkBindBufferMemory(dev, imp_buf, imp_mem, 0);
                printf("  vkBindBufferMemory: vr=%d\n", (int)vr);

                // Run real valhall_chain_sk_red.spv writing 20*48*48 = 46,080 floats (184 KB) directly into imported NPU dma_buf!
                size_t spv_sz = 0;
                char spv_path[1280];
                const char *spv_file = tripi_resolve_spv_file(NULL, "valhall_chain_sk_red.spv", spv_path, sizeof(spv_path));
                uint32_t *spv = spv_file ? load_spv(spv_file, &spv_sz) : NULL;
                if (spv && cpu_map != MAP_FAILED) {
                    const uint32_t M = 48, N_run = 960, SK = 2, gstride = 2304;
                    const size_t part_bytes = (size_t)SK * M * N_run * 4;
                    // Create host-coherent input PartBuf
                    VkBufferCreateInfo pbi = {
                        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = part_bytes,
                        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    };
                    VkBuffer pbuf; vkCreateBuffer(dev, &pbi, NULL, &pbuf);
                    VkMemoryRequirements preq; vkGetBufferMemoryRequirements(dev, pbuf, &preq);
                    uint32_t pmt = 0;
                    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
                        if ((preq.memoryTypeBits & (1u << i)) &&
                            (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { pmt = i; break; }
                    }
                    VkMemoryAllocateInfo pmai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = preq.size, .memoryTypeIndex = pmt };
                    VkDeviceMemory pmem; vkAllocateMemory(dev, &pmai, NULL, &pmem);
                    vkBindBufferMemory(dev, pbuf, pmem, 0);
                    float *pmap = NULL; vkMapMemory(dev, pmem, 0, part_bytes, 0, (void **)&pmap);
                    for (uint32_t i = 0; i < M * N_run; i++) {
                        pmap[i] = 1.25f + (float)(i % 97) * 0.5f;
                        pmap[M * N_run + i] = 0.75f + (float)(i % 53) * 0.25f;
                    }
                    memset(cpu_map, 0, (size_t)(N_run / 48) * gstride * 4);
                    // Clean CPU cache on aipu_map before GPU writes
                    {
                        uintptr_t a = (uintptr_t)cpu_map & ~63ULL, e = (uintptr_t)cpu_map + (size_t)(N_run / 48) * gstride * 4;
                        for (; a < e; a += 64) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
                        __asm__ volatile("dsb sy" ::: "memory");
                    }

                    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = spv };
                    VkShaderModule sm; vkCreateShaderModule(dev, &smci, NULL, &sm);
                    VkDescriptorSetLayoutBinding bnd[2] = {
                        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    };
                    VkDescriptorSetLayoutCreateInfo dslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bnd };
                    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl);
                    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 16 };
                    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
                    VkPipelineLayout pl; vkCreatePipelineLayout(dev, &plci, NULL, &pl);
                    VkComputePipelineCreateInfo cpci = {
                        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
                        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
                    };
                    VkPipeline pipe; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
                    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 };
                    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps };
                    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &dpci, NULL, &dp);
                    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl };
                    VkDescriptorSet ds; vkAllocateDescriptorSets(dev, &dsai, &ds);
                    VkDescriptorBufferInfo bi0 = { .buffer = pbuf, .offset = 0, .range = VK_WHOLE_SIZE };
                    VkDescriptorBufferInfo bi1 = { .buffer = imp_buf, .offset = 0, .range = VK_WHOLE_SIZE };
                    VkWriteDescriptorSet wds[2] = {
                        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi0 },
                        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi1 },
                    };
                    vkUpdateDescriptorSets(dev, 2, wds, 0, NULL);

                    VkCommandPoolCreateInfo cmdpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qf };
                    VkCommandPool cp; vkCreateCommandPool(dev, &cmdpci, NULL, &cp);
                    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
                    VkCommandBuffer cb; vkAllocateCommandBuffers(dev, &cbai, &cb);
                    VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                    vkBeginCommandBuffer(cb, &cbbi);
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
                    uint32_t pc[4] = { N_run, M, SK, gstride };
                    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
                    vkCmdDispatch(cb, (M * N_run + 127) / 128, 1, 1);
                    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
                    vkEndCommandBuffer(cb);

                    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
                    VkFence fen; vkCreateFence(dev, &fci, NULL, &fen);
                    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };

                    double t0 = now_us();
                    vkQueueSubmit(q, 1, &si, fen);
                    vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX);
                    double t_gpu = now_us() - t0;

                    // Test A: read directly with dc ivac (no DMA_BUF_IOCTL_SYNC)
                    inval_range(cpu_map, (size_t)(N_run / 48) * gstride * 4);
                    const float *out_f = (const float *)cpu_map;
                    int mismatches_raw = 0;
                    for (uint32_t m = 0; m < M; m++) {
                        for (uint32_t c = 0; c < N_run; c++) {
                            uint32_t gl = c / 48u, cm = c - gl * 48u, s3 = cm >> 4, c16 = cm & 15u, q4 = c16 >> 2, c4 = c16 & 3u;
                            uint32_t rb = m / 12u, mm = m - rb * 12u, rq = mm >> 2, r4 = mm & 3u;
                            uint32_t dst = gl * gstride + rb * 576u + s3 * 192u + rq * 64u + q4 * 16u + r4 * 4u + c4;
                            uint32_t idx = m * N_run + c;
                            float exp_v = pmap[idx] + pmap[M * N_run + idx];
                            if (out_f[dst] != exp_v) mismatches_raw++;
                        }
                    }
                    // Measure DMA_BUF_IOCTL_SYNC overhead
                    double ts0 = now_us();
                    struct dma_buf_sync sy = { .flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ };
                    int rcs = ioctl(req.fd, DMA_BUF_IOCTL_SYNC, &sy);
                    sy.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
                    ioctl(req.fd, DMA_BUF_IOCTL_SYNC, &sy);
                    double t_sync = now_us() - ts0;

                    // Benchmark 20 iterations of direct GPU write latency
                    double sum_us = 0.0;
                    for (int it = 0; it < 20; it++) {
                        vkResetFences(dev, 1, &fen);
                        double ta = now_us();
                        vkQueueSubmit(q, 1, &si, fen);
                        vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX);
                        sum_us += now_us() - ta;
                    }
                    printf("  DIRECT ZERO-COPY C-TILE VERIFY (46,080 floats = 184 KB): mismatches_raw=%d (0=BIT-EXACT!)\n", mismatches_raw);
                    printf("  Timing: 1st=%.1f us, avg20=%.1f us, DMA_BUF_IOCTL_SYNC(rc=%d)=%.1f us\n",
                           t_gpu, sum_us / 20.0, rcs, t_sync);

                    vkDestroyFence(dev, fen, NULL);
                    vkDestroyCommandPool(dev, cp, NULL);
                    vkDestroyDescriptorPool(dev, dp, NULL);
                    vkDestroyPipeline(dev, pipe, NULL);
                    vkDestroyPipelineLayout(dev, pl, NULL);
                    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
                    vkDestroyShaderModule(dev, sm, NULL);
                    vkUnmapMemory(dev, pmem);
                    vkDestroyBuffer(dev, pbuf, NULL);
                    vkFreeMemory(dev, pmem, NULL);
                    free(spv);
                }
                vkFreeMemory(dev, imp_mem, NULL);
            } else {
                close(dup_fd);
            }
            vkDestroyBuffer(dev, imp_buf, NULL);
        }
        if (cpu_map != MAP_FAILED) munmap(cpu_map, info.bytes);
        ioctl(aipu_fd, AIPU_IOCTL_FREE_DMA_BUF, &req.fd);
        close(req.fd);
    }

    // -----------------------------------------------------------------------
    // TEST 2: Reverse Direction - PanVK export dma-buf -> AIPU_IOCTL_ATTACH_DMA_BUF
    // -----------------------------------------------------------------------
    printf("\n[Test 2] PanVK vkGetMemoryFdKHR export -> AIPU_IOCTL_ATTACH_DMA_BUF:\n");
    if (pGetMemFd) {
        VkExternalMemoryBufferCreateInfo emb2 = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkBufferCreateInfo bci2 = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &emb2,
            .size = SZ, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        VkBuffer ebuf = VK_NULL_HANDLE;
        vr = vkCreateBuffer(dev, &bci2, NULL, &ebuf);
        VkMemoryRequirements ereq;
        vkGetBufferMemoryRequirements(dev, ebuf, &ereq);
        uint32_t emt = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((ereq.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { emt = i; break; }
        }
        VkExportMemoryAllocateInfo emai = {
            .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkMemoryAllocateInfo mai2 = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &emai,
            .allocationSize = ereq.size, .memoryTypeIndex = emt,
        };
        VkDeviceMemory emem = VK_NULL_HANDLE;
        vr = vkAllocateMemory(dev, &mai2, NULL, &emem);
        printf("  vkAllocateMemory(exportable 2MB): vr=%d\n", (int)vr);
        if (vr == VK_SUCCESS) {
            vkBindBufferMemory(dev, ebuf, emem, 0);
            VkMemoryGetFdInfoKHR gfi = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
                .memory = emem, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            int efd = -1;
            vr = pGetMemFd(dev, &gfi, &efd);
            printf("  vkGetMemoryFdKHR: vr=%d fd=%d\n", (int)vr, efd);
            if (vr == VK_SUCCESS && efd >= 0) {
                struct aipu_dma_buf att = { .fd = efd, .pa = 0, .bytes = 0 };
                int rca = ioctl(aipu_fd, AIPU_IOCTL_ATTACH_DMA_BUF, &att);
                printf("  AIPU_IOCTL_ATTACH_DMA_BUF: rc=%d pa=0x%llx bytes=%llu errno=%d\n",
                       rca, (unsigned long long)att.pa, (unsigned long long)att.bytes, rca < 0 ? errno : 0);
                if (rca == 0) {
                    ioctl(aipu_fd, AIPU_IOCTL_DETACH_DMA_BUF, &efd);
                }
                close(efd);
            }
            vkFreeMemory(dev, emem, NULL);
        }
        vkDestroyBuffer(dev, ebuf, NULL);
    }

    vkDeviceWaitIdle(dev);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    close(aipu_fd);
    return 0;
}
