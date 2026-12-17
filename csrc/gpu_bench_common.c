#define _GNU_SOURCE
#include "gpu_bench_common.h"

#include <string.h>

void gpu_bench_vk_init(GpuBenchVk *vk, uint32_t desc_count, uint32_t max_sets,
                       int create_fence, int verbose) {
    memset(vk, 0, sizeof(*vk));

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    GPU_BENCH_VK_CHECK(vkCreateInstance(&ici, NULL, &vk->inst));

    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(vk->inst, &nd, NULL);
    if (nd > 8) nd = 8;
    VkPhysicalDevice devs[8];
    vkEnumeratePhysicalDevices(vk->inst, &nd, devs);
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            vk->phys = devs[i];
            if (verbose) {
                printf("GPU: %s (driver 0x%x, api %u.%u.%u)\n", p.deviceName, p.driverVersion,
                       VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion),
                       VK_VERSION_PATCH(p.apiVersion));
            }
            break;
        }
    }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &nq, NULL);
    if (nq > 8) nq = 8;
    VkQueueFamilyProperties qps[8];
    vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &nq, qps);
    for (uint32_t i = 0; i < nq; i++) {
        if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            vk->qf = i;
            if (verbose) {
                printf("Queue family %u: count=%u flags=0x%x\n", i,
                       qps[i].queueCount, qps[i].queueFlags);
            }
            break;
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = vk->qf,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .shaderIntegerDotProduct = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &f13,
        .shaderFloat16 = VK_TRUE,
        .shaderInt8 = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features f11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &f12,
        .storageBuffer16BitAccess = VK_TRUE,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f11,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    GPU_BENCH_VK_CHECK(vkCreateDevice(vk->phys, &dci, NULL, &vk->dev));
    vkGetDeviceQueue(vk->dev, vk->qf, 0, &vk->q);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = vk->qf,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    GPU_BENCH_VK_CHECK(vkCreateCommandPool(vk->dev, &cpci, NULL, &vk->pool));

    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = desc_count,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = max_sets,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    GPU_BENCH_VK_CHECK(vkCreateDescriptorPool(vk->dev, &dpci, NULL, &vk->dpool));

    if (create_fence) {
        VkFenceCreateInfo fci = {
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        };
        GPU_BENCH_VK_CHECK(vkCreateFence(vk->dev, &fci, NULL, &vk->fence));
    }
}

GpuBenchBuf gpu_bench_buf_create(VkDevice dev, size_t sz,
                                 VkBufferUsageFlags usage,
                                 uint32_t mem_type_index, int map_memory) {
    GpuBenchBuf b = {0};
    b.sz = sz;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sz,
        .usage = usage,
    };
    GPU_BENCH_VK_CHECK(vkCreateBuffer(dev, &bi, NULL, &b.buf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_type_index,
    };
    GPU_BENCH_VK_CHECK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
    GPU_BENCH_VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (map_memory) {
        GPU_BENCH_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.map));
    }
    return b;
}

void gpu_bench_buf_destroy(VkDevice dev, GpuBenchBuf *b) {
    if (b->map) vkUnmapMemory(dev, b->mem);
    if (b->mem) vkFreeMemory(dev, b->mem, NULL);
    if (b->buf) vkDestroyBuffer(dev, b->buf, NULL);
    memset(b, 0, sizeof(*b));
}

GpuBenchPipe gpu_bench_pipe_create(VkDevice dev, VkDescriptorPool dpool,
                                   const char *spv_path, int num_bufs,
                                   GpuBenchBuf *const *bufs,
                                   uint32_t push_const_bytes) {
    GpuBenchPipe p = {0};
    if (num_bufs < 0 || num_bufs > 8) {
        fprintf(stderr, "invalid descriptor binding count %d\n", num_bufs);
        exit(1);
    }

    VkDescriptorSetLayoutBinding bs[8] = {0};
    for (int i = 0; i < num_bufs; i++) {
        bs[i].binding = (uint32_t)i;
        bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bs[i].descriptorCount = 1;
        bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = (uint32_t)num_bufs,
        .pBindings = bs,
    };
    GPU_BENCH_VK_CHECK(vkCreateDescriptorSetLayout(dev, &dci, NULL, &p.dsl));

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_const_bytes,
    };
    VkPipelineLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &p.dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    GPU_BENCH_VK_CHECK(vkCreatePipelineLayout(dev, &lci, NULL, &p.pl));

    FILE *f = fopen(spv_path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", spv_path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long flen = ftell(f);
    if (flen <= 0) {
        fprintf(stderr, "empty or unreadable %s\n", spv_path);
        fclose(f);
        exit(1);
    }
    size_t len = (size_t)flen;
    rewind(f);
    uint32_t *code = malloc(len);
    if (!code || fread(code, 1, len, f) != len) {
        fprintf(stderr, "short read %s\n", spv_path);
        free(code);
        fclose(f);
        exit(1);
    }
    fclose(f);

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = len,
        .pCode = code,
    };
    GPU_BENCH_VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &p.sm));
    free(code);

    VkComputePipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = p.sm,
            .pName = "main",
        },
        .layout = p.pl,
    };
    GPU_BENCH_VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &p.pipe));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &p.dsl,
    };
    GPU_BENCH_VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &p.ds));

    VkDescriptorBufferInfo bis[8];
    VkWriteDescriptorSet ws[8] = {0};
    for (int i = 0; i < num_bufs; i++) {
        bis[i] = (VkDescriptorBufferInfo){
            .buffer = bufs[i]->buf,
            .offset = 0,
            .range = bufs[i]->sz,
        };
        ws[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = p.ds,
            .dstBinding = (uint32_t)i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &bis[i],
        };
    }
    vkUpdateDescriptorSets(dev, (uint32_t)num_bufs, ws, 0, NULL);
    return p;
}
