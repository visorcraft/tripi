/*
 * tripi_vk_common.c - R8 Shared Vulkan Device / Buffer / Shader Layer implementation.
 *
 * Strictly propagates all errors via TriPiVkStatus + TriPiVkError (zero abort()/exit()).
 */
#define _GNU_SOURCE
#include "tripi_vk_common.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(TRIPI_HAS_VULKAN) || (defined(__has_include) && __has_include(<vulkan/vulkan.h>))
#define TRIPI_VK_NATIVE 1
#include <vulkan/vulkan.h>
#else
#define TRIPI_VK_NATIVE 0
#endif

struct TriPiVkContext {
    TriPiVkDeviceInfo  info;
    TriPiMemLedger    *ledger;
    uint64_t           allocated_bytes;
    bool               use_custom_ops;
    TriPiVkBackendOps  ops;
    void              *dev_handle;
#if TRIPI_VK_NATIVE
    VkInstance         inst;
    VkPhysicalDevice   phys;
    VkDevice           dev;
    VkQueue            queue;
    VkDescriptorPool   dpool;
    VkCommandPool      cpool;
#endif
};

void tripi_vk_err_clear(TriPiVkError *err) {
    if (!err) return;
    err->code      = TRIPI_VK_OK;
    err->vk_result = 0;
    err->msg[0]    = '\0';
}

static TriPiVkStatus vk_set_err(TriPiVkError *err, TriPiVkStatus code, int32_t vk_res, const char *fmt, ...) {
    if (err) {
        err->code      = code;
        err->vk_result = vk_res;
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err->msg, sizeof(err->msg), fmt, ap);
        va_end(ap);
    }
    return code;
}

const char *tripi_vk_status_str(TriPiVkStatus code) {
    switch (code) {
        case TRIPI_VK_OK:              return "OK";
        case TRIPI_VK_ERR_INVALID_ARG: return "INVALID_ARG";
        case TRIPI_VK_ERR_NO_VULKAN:   return "NO_VULKAN";
        case TRIPI_VK_ERR_NO_DEVICE:   return "NO_DEVICE";
        case TRIPI_VK_ERR_NO_QUEUE:    return "NO_QUEUE";
        case TRIPI_VK_ERR_OOM:         return "OOM";
        case TRIPI_VK_ERR_NO_MEM_TYPE: return "NO_MEM_TYPE";
        case TRIPI_VK_ERR_MAP_FAILED:  return "MAP_FAILED";
        case TRIPI_VK_ERR_SPV_IO:      return "SPV_IO";
        case TRIPI_VK_ERR_SPV_INVALID: return "SPV_INVALID";
        case TRIPI_VK_ERR_PIPELINE:    return "PIPELINE";
        case TRIPI_VK_ERR_VK_CALL:     return "VK_CALL";
    }
    return "UNKNOWN";
}

TriPiVkStatus tripi_vk_load_spv_file(const char *spv_path, uint32_t **out_words,
                                     size_t *out_bytes, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (out_words) *out_words = NULL;
    if (out_bytes) *out_bytes = 0;
    if (!spv_path || !spv_path[0] || !out_words || !out_bytes) {
        return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_load_spv_file: invalid arguments");
    }

    FILE *f = fopen(spv_path, "rb");
    if (!f) {
        return vk_set_err(err, TRIPI_VK_ERR_SPV_IO, 0, "cannot open SPIR-V '%s': %s", spv_path, strerror(errno));
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return vk_set_err(err, TRIPI_VK_ERR_SPV_IO, 0, "fseek failed on '%s'", spv_path);
    }
    long flen = ftell(f);
    if (flen <= 0) {
        fclose(f);
        return vk_set_err(err, TRIPI_VK_ERR_SPV_INVALID, 0, "SPIR-V '%s' is empty", spv_path);
    }
    size_t sz = (size_t)flen;
    if (sz > TRIPI_VK_MAX_SPV_BYTES || (sz & 3u) != 0u || sz < 20u) {
        fclose(f);
        return vk_set_err(err, TRIPI_VK_ERR_SPV_INVALID, 0,
                          "SPIR-V '%s' invalid size %zu (must be 20..%u and 4-byte aligned)",
                          spv_path, sz, TRIPI_VK_MAX_SPV_BYTES);
    }
    rewind(f);

    uint32_t *words = (uint32_t *)malloc(sz);
    if (!words) {
        fclose(f);
        return vk_set_err(err, TRIPI_VK_ERR_OOM, 0, "OOM allocating %zu bytes for '%s'", sz, spv_path);
    }
    size_t got = fread(words, 1, sz, f);
    fclose(f);
    if (got != sz) {
        free(words);
        return vk_set_err(err, TRIPI_VK_ERR_SPV_IO, 0, "short read on '%s' (%zu/%zu)", spv_path, got, sz);
    }
    if (words[0] != TRIPI_VK_SPIRV_MAGIC) {
        uint32_t bad = words[0];
        free(words);
        return vk_set_err(err, TRIPI_VK_ERR_SPV_INVALID, 0,
                          "SPIR-V '%s' bad magic 0x%08x (expected 0x%08x)",
                          spv_path, bad, TRIPI_VK_SPIRV_MAGIC);
    }

    *out_words = words;
    *out_bytes = sz;
    return TRIPI_VK_OK;
}

#if TRIPI_VK_NATIVE
static int vk_native_find_mem_type(VkPhysicalDevice phys, uint32_t type_bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) {
            return (int)i;
        }
    }
    return -1;
}

static TriPiVkStatus vk_native_init(TriPiVkContext *ctx, bool prefer_integrated, TriPiVkError *err) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkResult vr = vkCreateInstance(&ici, NULL, &ctx->inst);
    if (vr != VK_SUCCESS) {
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkCreateInstance failed (%d)", (int)vr);
    }

    uint32_t nd = 0;
    vr = vkEnumeratePhysicalDevices(ctx->inst, &nd, NULL);
    if (vr != VK_SUCCESS || nd == 0) {
        vkDestroyInstance(ctx->inst, NULL);
        ctx->inst = VK_NULL_HANDLE;
        return vk_set_err(err, TRIPI_VK_ERR_NO_DEVICE, (int32_t)vr, "no Vulkan physical devices found");
    }
    if (nd > 16) nd = 16;
    VkPhysicalDevice devs[16];
    vkEnumeratePhysicalDevices(ctx->inst, &nd, devs);

    ctx->phys = devs[0];
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (prefer_integrated && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            ctx->phys = devs[i];
            break;
        }
    }

    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_cnt, NULL);
    if (qf_cnt == 0) {
        vkDestroyInstance(ctx->inst, NULL);
        ctx->inst = VK_NULL_HANDLE;
        return vk_set_err(err, TRIPI_VK_ERR_NO_QUEUE, 0, "no queue families");
    }
    if (qf_cnt > 16) qf_cnt = 16;
    VkQueueFamilyProperties qfps[16];
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_cnt, qfps);
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < qf_cnt; i++) {
        if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    }
    if (qfi == UINT32_MAX) {
        vkDestroyInstance(ctx->inst, NULL);
        ctx->inst = VK_NULL_HANDLE;
        return vk_set_err(err, TRIPI_VK_ERR_NO_QUEUE, 0, "no compute queue family");
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfi,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    vr = vkCreateDevice(ctx->phys, &dci, NULL, &ctx->dev);
    if (vr != VK_SUCCESS) {
        vkDestroyInstance(ctx->inst, NULL);
        ctx->inst = VK_NULL_HANDLE;
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkCreateDevice failed (%d)", (int)vr);
    }
    vkGetDeviceQueue(ctx->dev, qfi, 0, &ctx->queue);

    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1024 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets = 256,
        .poolSizeCount = 1,
        .pPoolSizes = &ps,
    };
    vr = vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &ctx->dpool);
    if (vr != VK_SUCCESS) {
        vkDestroyDevice(ctx->dev, NULL);
        vkDestroyInstance(ctx->inst, NULL);
        ctx->dev = VK_NULL_HANDLE;
        ctx->inst = VK_NULL_HANDLE;
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkCreateDescriptorPool failed (%d)", (int)vr);
    }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx->phys, &props);
    snprintf(ctx->info.device_name, sizeof(ctx->info.device_name), "%.*s",
             (int)(sizeof(ctx->info.device_name) - 1u), props.deviceName);
    ctx->info.api_version          = props.apiVersion;
    ctx->info.vendor_id            = props.vendorID;
    ctx->info.device_id            = props.deviceID;
    ctx->info.compute_queue_family = qfi;
    ctx->info.prefer_integrated    = prefer_integrated;
    return TRIPI_VK_OK;
}
#endif

TriPiVkStatus tripi_vk_ctx_create(const TriPiVkContextConfig *cfg,
                                  TriPiVkContext **out_ctx, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (out_ctx) *out_ctx = NULL;
    if (!out_ctx) return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "out_ctx is NULL");

    TriPiVkContext *ctx = (TriPiVkContext *)calloc(1, sizeof(TriPiVkContext));
    if (!ctx) return vk_set_err(err, TRIPI_VK_ERR_OOM, 0, "OOM allocating TriPiVkContext");

    bool prefer_igpu = cfg ? cfg->prefer_integrated : true;
    ctx->ledger      = cfg ? cfg->ledger : NULL;

    if (cfg && cfg->ops) {
        ctx->use_custom_ops = true;
        ctx->ops            = *cfg->ops;
        if (!ctx->ops.init_device) {
            free(ctx);
            return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "custom ops missing init_device");
        }
        TriPiVkStatus st = ctx->ops.init_device(ctx->ops.user, prefer_igpu, &ctx->info, &ctx->dev_handle, err);
        if (st != TRIPI_VK_OK) {
            free(ctx);
            return st;
        }
        *out_ctx = ctx;
        return TRIPI_VK_OK;
    }

#if TRIPI_VK_NATIVE
    TriPiVkStatus st = vk_native_init(ctx, prefer_igpu, err);
    if (st != TRIPI_VK_OK) {
        free(ctx);
        return st;
    }
    *out_ctx = ctx;
    return TRIPI_VK_OK;
#else
    free(ctx);
    return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "Vulkan headers not available in this host build");
#endif
}

void tripi_vk_ctx_destroy(TriPiVkContext *ctx) {
    if (!ctx) return;
    if (ctx->use_custom_ops) {
        if (ctx->ops.destroy_device) ctx->ops.destroy_device(ctx->ops.user, ctx->dev_handle);
    } else {
#if TRIPI_VK_NATIVE
        if (ctx->dev) {
            vkDeviceWaitIdle(ctx->dev);
            if (ctx->dpool) vkDestroyDescriptorPool(ctx->dev, ctx->dpool, NULL);
            vkDestroyDevice(ctx->dev, NULL);
        }
        if (ctx->inst) vkDestroyInstance(ctx->inst, NULL);
#endif
    }
    if (ctx->ledger && ctx->allocated_bytes > 0) {
        if (ctx->ledger->vk_device_bytes >= ctx->allocated_bytes) {
            ctx->ledger->vk_device_bytes -= ctx->allocated_bytes;
        } else {
            ctx->ledger->vk_device_bytes = 0;
        }
    }
    free(ctx);
}

void tripi_vk_ctx_device_info(const TriPiVkContext *ctx, TriPiVkDeviceInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (ctx) *out = ctx->info;
}

uint64_t tripi_vk_ctx_allocated_bytes(const TriPiVkContext *ctx) {
    return ctx ? ctx->allocated_bytes : 0u;
}

TriPiVkStatus tripi_vk_buf_create(TriPiVkContext *ctx, size_t size_bytes,
                                  TriPiVkBuffer *out_buf, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (out_buf) memset(out_buf, 0, sizeof(*out_buf));
    if (!ctx || !out_buf || size_bytes == 0) {
        return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_buf_create: invalid args");
    }

    if (ctx->use_custom_ops) {
        if (!ctx->ops.alloc_buffer) {
            return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "custom ops missing alloc_buffer");
        }
        TriPiVkStatus st = ctx->ops.alloc_buffer(ctx->ops.user, ctx->dev_handle, size_bytes, out_buf, err);
        if (st == TRIPI_VK_OK) {
            size_t charged = out_buf->alloc_bytes ? out_buf->alloc_bytes : size_bytes;
            out_buf->alloc_bytes = charged;
            ctx->allocated_bytes += (uint64_t)charged;
            if (ctx->ledger) ctx->ledger->vk_device_bytes += (uint64_t)charged;
        }
        return st;
    }

#if TRIPI_VK_NATIVE
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *mapped = NULL;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size  = size_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    VkResult vr = vkCreateBuffer(ctx->dev, &bi, NULL, &buf);
    if (vr != VK_SUCCESS) {
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkCreateBuffer(%zu) failed (%d)", size_bytes, (int)vr);
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->dev, buf, &req);
    int mt = vk_native_find_mem_type(ctx->phys, req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt < 0) {
        vkDestroyBuffer(ctx->dev, buf, NULL);
        return vk_set_err(err, TRIPI_VK_ERR_NO_MEM_TYPE, 0, "no host-coherent memory type for buffer");
    }
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    vr = vkAllocateMemory(ctx->dev, &ai, NULL, &mem);
    if (vr != VK_SUCCESS) {
        vkDestroyBuffer(ctx->dev, buf, NULL);
        return vk_set_err(err, TRIPI_VK_ERR_OOM, (int32_t)vr, "vkAllocateMemory(%zu) failed (%d)", (size_t)req.size, (int)vr);
    }
    vr = vkBindBufferMemory(ctx->dev, buf, mem, 0);
    if (vr != VK_SUCCESS) {
        vkFreeMemory(ctx->dev, mem, NULL);
        vkDestroyBuffer(ctx->dev, buf, NULL);
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkBindBufferMemory failed (%d)", (int)vr);
    }
    vr = vkMapMemory(ctx->dev, mem, 0, size_bytes, 0, &mapped);
    if (vr != VK_SUCCESS) {
        vkFreeMemory(ctx->dev, mem, NULL);
        vkDestroyBuffer(ctx->dev, buf, NULL);
        return vk_set_err(err, TRIPI_VK_ERR_MAP_FAILED, (int32_t)vr, "vkMapMemory failed (%d)", (int)vr);
    }
    out_buf->handle_buf  = (void *)(uintptr_t)buf;
    out_buf->handle_mem  = (void *)(uintptr_t)mem;
    out_buf->mapped      = mapped;
    out_buf->size_bytes  = size_bytes;
    out_buf->alloc_bytes = (size_t)req.size;
    ctx->allocated_bytes += (uint64_t)req.size;
    if (ctx->ledger) ctx->ledger->vk_device_bytes += (uint64_t)req.size;
    return TRIPI_VK_OK;
#else
    return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "Vulkan not available");
#endif
}

void tripi_vk_buf_destroy(TriPiVkContext *ctx, TriPiVkBuffer *buf) {
    if (!ctx || !buf) return;
    size_t charged = buf->alloc_bytes;
    if (ctx->use_custom_ops) {
        if (ctx->ops.free_buffer) ctx->ops.free_buffer(ctx->ops.user, ctx->dev_handle, buf);
    } else {
#if TRIPI_VK_NATIVE
        if (buf->handle_mem) {
            VkDeviceMemory mem = (VkDeviceMemory)(uintptr_t)buf->handle_mem;
            vkUnmapMemory(ctx->dev, mem);
            if (buf->handle_buf) vkDestroyBuffer(ctx->dev, (VkBuffer)(uintptr_t)buf->handle_buf, NULL);
            vkFreeMemory(ctx->dev, mem, NULL);
        }
#endif
    }
    if (charged > 0) {
        ctx->allocated_bytes = (ctx->allocated_bytes >= charged) ? (ctx->allocated_bytes - charged) : 0u;
        if (ctx->ledger) {
            ctx->ledger->vk_device_bytes = (ctx->ledger->vk_device_bytes >= charged)
                                         ? (ctx->ledger->vk_device_bytes - charged) : 0u;
        }
    }
    memset(buf, 0, sizeof(*buf));
}

TriPiVkStatus tripi_vk_pipe_create_from_file(TriPiVkContext *ctx, const char *spv_path,
                                             int n_bindings, const TriPiVkBuffer *const *bindings,
                                             uint32_t push_const_bytes,
                                             TriPiVkPipeline *out_pipe, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (out_pipe) memset(out_pipe, 0, sizeof(*out_pipe));
    if (!ctx || !out_pipe || !spv_path || n_bindings < 0 || n_bindings > TRIPI_VK_MAX_BINDINGS) {
        return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_pipe_create_from_file: invalid args");
    }

    uint32_t *words = NULL;
    size_t spv_bytes = 0;
    TriPiVkStatus st = tripi_vk_load_spv_file(spv_path, &words, &spv_bytes, err);
    if (st != TRIPI_VK_OK) return st;

    if (ctx->use_custom_ops) {
        if (!ctx->ops.create_pipeline) {
            free(words);
            return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "custom ops missing create_pipeline");
        }
        st = ctx->ops.create_pipeline(ctx->ops.user, ctx->dev_handle, words, spv_bytes,
                                      n_bindings, bindings, push_const_bytes, out_pipe, err);
        free(words);
        if (st == TRIPI_VK_OK) {
            out_pipe->n_bindings       = n_bindings;
            out_pipe->push_const_bytes = push_const_bytes;
        }
        return st;
    }

#if TRIPI_VK_NATIVE
    VkDescriptorSetLayoutBinding bs[TRIPI_VK_MAX_BINDINGS];
    memset(bs, 0, sizeof(bs));
    for (int i = 0; i < n_bindings; i++) {
        bs[i].binding         = (uint32_t)i;
        bs[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bs[i].descriptorCount = 1;
        bs[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = (uint32_t)n_bindings,
        .pBindings = bs,
    };
    VkResult vr = vkCreateDescriptorSetLayout(ctx->dev, &dci, NULL, &dsl);
    if (vr != VK_SUCCESS) {
        free(words);
        return vk_set_err(err, TRIPI_VK_ERR_PIPELINE, (int32_t)vr, "vkCreateDescriptorSetLayout failed (%d)", (int)vr);
    }

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = push_const_bytes };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = push_const_bytes ? 1u : 0u,
        .pPushConstantRanges = push_const_bytes ? &pcr : NULL,
    };
    vr = vkCreatePipelineLayout(ctx->dev, &lci, NULL, &pl);
    if (vr != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(ctx->dev, dsl, NULL);
        free(words);
        return vk_set_err(err, TRIPI_VK_ERR_PIPELINE, (int32_t)vr, "vkCreatePipelineLayout failed (%d)", (int)vr);
    }

    VkShaderModule sm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes,
        .pCode = words,
    };
    vr = vkCreateShaderModule(ctx->dev, &smci, NULL, &sm);
    free(words);
    if (vr != VK_SUCCESS) {
        vkDestroyPipelineLayout(ctx->dev, pl, NULL);
        vkDestroyDescriptorSetLayout(ctx->dev, dsl, NULL);
        return vk_set_err(err, TRIPI_VK_ERR_PIPELINE, (int32_t)vr, "vkCreateShaderModule failed (%d)", (int)vr);
    }

    VkPipeline pipe = VK_NULL_HANDLE;
    VkComputePipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
        .layout = pl,
    };
    vr = vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe);
    if (vr != VK_SUCCESS) {
        vkDestroyShaderModule(ctx->dev, sm, NULL);
        vkDestroyPipelineLayout(ctx->dev, pl, NULL);
        vkDestroyDescriptorSetLayout(ctx->dev, dsl, NULL);
        return vk_set_err(err, TRIPI_VK_ERR_PIPELINE, (int32_t)vr, "vkCreateComputePipelines failed (%d)", (int)vr);
    }

    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (bindings && n_bindings > 0) {
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = ctx->dpool,
            .descriptorSetCount = 1,
            .pSetLayouts = &dsl,
        };
        vr = vkAllocateDescriptorSets(ctx->dev, &dsai, &ds);
        if (vr != VK_SUCCESS) {
            vkDestroyPipeline(ctx->dev, pipe, NULL);
            vkDestroyShaderModule(ctx->dev, sm, NULL);
            vkDestroyPipelineLayout(ctx->dev, pl, NULL);
            vkDestroyDescriptorSetLayout(ctx->dev, dsl, NULL);
            return vk_set_err(err, TRIPI_VK_ERR_PIPELINE, (int32_t)vr, "vkAllocateDescriptorSets failed (%d)", (int)vr);
        }
        VkDescriptorBufferInfo bis[TRIPI_VK_MAX_BINDINGS];
        VkWriteDescriptorSet ws[TRIPI_VK_MAX_BINDINGS];
        memset(ws, 0, sizeof(ws));
        for (int i = 0; i < n_bindings; i++) {
            bis[i].buffer = (VkBuffer)(uintptr_t)bindings[i]->handle_buf;
            bis[i].offset = 0;
            bis[i].range  = bindings[i]->size_bytes;
            ws[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet          = ds;
            ws[i].dstBinding      = (uint32_t)i;
            ws[i].descriptorCount = 1;
            ws[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo     = &bis[i];
        }
        vkUpdateDescriptorSets(ctx->dev, (uint32_t)n_bindings, ws, 0, NULL);
    }

    out_pipe->handle_dsl       = (void *)(uintptr_t)dsl;
    out_pipe->handle_pl        = (void *)(uintptr_t)pl;
    out_pipe->handle_sm        = (void *)(uintptr_t)sm;
    out_pipe->handle_pipe      = (void *)(uintptr_t)pipe;
    out_pipe->handle_ds        = (void *)(uintptr_t)ds;
    out_pipe->n_bindings       = n_bindings;
    out_pipe->push_const_bytes = push_const_bytes;
    return TRIPI_VK_OK;
#else
    free(words);
    return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "Vulkan not available");
#endif
}

void tripi_vk_pipe_destroy(TriPiVkContext *ctx, TriPiVkPipeline *pipe) {
    if (!ctx || !pipe) return;
    if (ctx->use_custom_ops) {
        if (ctx->ops.destroy_pipeline) ctx->ops.destroy_pipeline(ctx->ops.user, ctx->dev_handle, pipe);
    } else {
#if TRIPI_VK_NATIVE
        if (pipe->handle_ds) {
            VkDescriptorSet ds = (VkDescriptorSet)(uintptr_t)pipe->handle_ds;
            vkFreeDescriptorSets(ctx->dev, ctx->dpool, 1, &ds);
        }
        if (pipe->handle_pipe) vkDestroyPipeline(ctx->dev, (VkPipeline)(uintptr_t)pipe->handle_pipe, NULL);
        if (pipe->handle_sm)   vkDestroyShaderModule(ctx->dev, (VkShaderModule)(uintptr_t)pipe->handle_sm, NULL);
        if (pipe->handle_pl)   vkDestroyPipelineLayout(ctx->dev, (VkPipelineLayout)(uintptr_t)pipe->handle_pl, NULL);
        if (pipe->handle_dsl)  vkDestroyDescriptorSetLayout(ctx->dev, (VkDescriptorSetLayout)(uintptr_t)pipe->handle_dsl, NULL);
#endif
    }
    memset(pipe, 0, sizeof(*pipe));
}
