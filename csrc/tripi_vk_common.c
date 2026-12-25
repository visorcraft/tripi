/*
 * tripi_vk_common.c - Explicit TriPiVkContext Compute Handle & Shared Vulkan Layer.
 *
 * Strictly propagates all errors via TriPiVkStatus + TriPiVkError (zero abort()/exit()).
 * Enforces per-context queue mutex serialization and irreversible atomic quarantine
 * latching on timeout/submit errors without freeing or reusing uncertain GPU buffers.
 */
#define _GNU_SOURCE

#if defined(TRIPI_HAS_VULKAN) || (defined(__has_include) && __has_include(<vulkan/vulkan.h>))
#define TRIPI_VK_NATIVE 1
#include <vulkan/vulkan.h>
#else
#define TRIPI_VK_NATIVE 0
#endif

#include "tripi_vk_common.h"

#include <errno.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct TriPiVkContext {
    TriPiVkDeviceInfo    info;
    TriPiMemLedger      *ledger;
    uint64_t             allocated_bytes;
    bool                 use_custom_ops;
    TriPiVkBackendOps    ops;
    void                *dev_handle;

    /* Lock order: queue_mu -> state_mu (never invert). */
    pthread_mutex_t      queue_mu;
    pthread_mutex_t      state_mu;

    _Atomic bool         faulted;
    TriPiVkFaultInfo     fault_info;
    TriPiVkFaultCallback fault_cb;
    void                *fault_cb_user;
    uint32_t             fault_domain_mask;

#if TRIPI_VK_NATIVE
    VkInstance           inst;
    VkPhysicalDevice     phys;
    VkDevice             dev;
    VkQueue              queue;
    uint32_t             queue_family;
    VkDescriptorPool     dpool;
    VkCommandPool        cpool;
    VkFence              submit_fence;
#endif
};

static uint64_t vk_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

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
        case TRIPI_VK_ERR_TIMEOUT:     return "TIMEOUT";
        case TRIPI_VK_ERR_QUARANTINED: return "QUARANTINED";
        case TRIPI_VK_ERR_SUBMIT:      return "SUBMIT";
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

bool tripi_vk_ctx_is_faulted(const TriPiVkContext *ctx) {
    if (!ctx) return false;
    return atomic_load_explicit(&ctx->faulted, memory_order_acquire);
}

void tripi_vk_ctx_record_fault(TriPiVkContext *ctx, uint32_t domain_mask,
                               int reason, int32_t vk_result, const char *detail) {
    if (!ctx) return;
    uint64_t now = vk_now_ns();
    TriPiVkFaultCallback cb = NULL;
    void *cb_user = NULL;
    uint32_t eff_dom = domain_mask;
    char detail_copy[128];

    pthread_mutex_lock(&ctx->state_mu);
    atomic_store_explicit(&ctx->faulted, true, memory_order_release);
    if (eff_dom == 0u) eff_dom = ctx->fault_domain_mask;
    if (!ctx->fault_info.faulted) {
        ctx->fault_info.faulted        = true;
        ctx->fault_info.first_fault_ns = now;
        ctx->fault_info.reason         = reason;
        ctx->fault_info.vk_result      = vk_result;
    }
    ctx->fault_info.domain_mask  |= eff_dom;
    ctx->fault_info.last_fault_ns = now;
    ctx->fault_info.fault_count++;
    if (detail && detail[0]) {
        snprintf(ctx->fault_info.detail, sizeof(ctx->fault_info.detail), "%s", detail);
    } else if (!ctx->fault_info.detail[0]) {
        snprintf(ctx->fault_info.detail, sizeof(ctx->fault_info.detail), "vulkan fault");
    }
    snprintf(detail_copy, sizeof(detail_copy), "%s", ctx->fault_info.detail);
    cb      = ctx->fault_cb;
    cb_user = ctx->fault_cb_user;
    pthread_mutex_unlock(&ctx->state_mu);

    if (cb) {
        cb(cb_user, eff_dom, reason, detail_copy);
    }
}

void tripi_vk_ctx_get_fault_info(const TriPiVkContext *ctx, TriPiVkFaultInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ctx) return;
    TriPiVkContext *mctx = (TriPiVkContext *)ctx;
    pthread_mutex_lock(&mctx->state_mu);
    *out = mctx->fault_info;
    out->faulted = atomic_load_explicit(&mctx->faulted, memory_order_acquire);
    pthread_mutex_unlock(&mctx->state_mu);
}

void tripi_vk_ctx_set_fault_callback(TriPiVkContext *ctx,
                                     TriPiVkFaultCallback cb, void *user,
                                     uint32_t default_domain_mask) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->state_mu);
    ctx->fault_cb          = cb;
    ctx->fault_cb_user     = user;
    ctx->fault_domain_mask = default_domain_mask;
    pthread_mutex_unlock(&ctx->state_mu);
}

int tripi_vk_ctx_lock_queue(TriPiVkContext *ctx) {
    if (!ctx) return -EINVAL;
    return pthread_mutex_lock(&ctx->queue_mu);
}

int tripi_vk_ctx_unlock_queue(TriPiVkContext *ctx) {
    if (!ctx) return -EINVAL;
    return pthread_mutex_unlock(&ctx->queue_mu);
}

#if TRIPI_VK_NATIVE
static int vk_native_find_mem_type(VkPhysicalDevice phys, uint32_t type_bits, VkMemoryPropertyFlags req) {
    if (!phys) return -1;
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) {
            return (int)i;
        }
    }
    return -1;
}

static void vk_native_teardown_partial(TriPiVkContext *ctx) {
    if (ctx->dev) {
        if (ctx->submit_fence) {
            vkDestroyFence(ctx->dev, ctx->submit_fence, NULL);
            ctx->submit_fence = VK_NULL_HANDLE;
        }
        if (ctx->dpool) {
            vkDestroyDescriptorPool(ctx->dev, ctx->dpool, NULL);
            ctx->dpool = VK_NULL_HANDLE;
        }
        if (ctx->cpool) {
            vkDestroyCommandPool(ctx->dev, ctx->cpool, NULL);
            ctx->cpool = VK_NULL_HANDLE;
        }
        vkDestroyDevice(ctx->dev, NULL);
        ctx->dev   = VK_NULL_HANDLE;
        ctx->queue = VK_NULL_HANDLE;
    }
    if (ctx->inst) {
        vkDestroyInstance(ctx->inst, NULL);
        ctx->inst = VK_NULL_HANDLE;
    }
    ctx->phys = VK_NULL_HANDLE;
}

static TriPiVkStatus vk_native_init(TriPiVkContext *ctx, const TriPiVkContextConfig *cfg,
                                    bool prefer_integrated, TriPiVkError *err) {
    bool require_igpu    = cfg ? cfg->require_integrated : false;
    bool enable_v13      = cfg ? cfg->enable_v13_features : false;
    bool require_dot     = cfg ? cfg->require_shader_dot_prod : false;
    uint32_t max_sets    = (cfg && cfg->descriptor_max_sets > 0u) ? cfg->descriptor_max_sets : 256u;
    uint32_t desc_count  = (cfg && cfg->descriptor_count > 0u) ? cfg->descriptor_count : 1024u;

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
        vk_native_teardown_partial(ctx);
        return vk_set_err(err, TRIPI_VK_ERR_NO_DEVICE, (int32_t)vr, "no Vulkan physical devices found");
    }
    if (nd > 16) nd = 16;
    VkPhysicalDevice devs[16];
    vr = vkEnumeratePhysicalDevices(ctx->inst, &nd, devs);
    if (vr != VK_SUCCESS || nd == 0) {
        vk_native_teardown_partial(ctx);
        return vk_set_err(err, TRIPI_VK_ERR_NO_DEVICE, (int32_t)vr, "vkEnumeratePhysicalDevices failed (%d)", (int)vr);
    }

    ctx->phys = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if ((prefer_integrated || require_igpu) &&
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            ctx->phys = devs[i];
            break;
        }
    }
    if (!ctx->phys) {
        if (require_igpu) {
            vk_native_teardown_partial(ctx);
            return vk_set_err(err, TRIPI_VK_ERR_NO_DEVICE, 0, "no integrated Vulkan GPU found");
        }
        ctx->phys = devs[0];
    }

    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_cnt, NULL);
    if (qf_cnt == 0) {
        vk_native_teardown_partial(ctx);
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
        vk_native_teardown_partial(ctx);
        return vk_set_err(err, TRIPI_VK_ERR_NO_QUEUE, 0, "no compute queue family");
    }
    ctx->queue_family = qfi;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfi,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };

    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13 };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12 };
    VkPhysicalDeviceFeatures2 f2         = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };

    if (enable_v13) {
        VkPhysicalDeviceVulkan13Features qf13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
        VkPhysicalDeviceVulkan12Features qf12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &qf13 };
        VkPhysicalDeviceVulkan11Features qf11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &qf12 };
        VkPhysicalDeviceFeatures2 qf2         = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &qf11 };
        vkGetPhysicalDeviceFeatures2(ctx->phys, &qf2);

        if (require_dot && !qf13.shaderIntegerDotProduct) {
            vk_native_teardown_partial(ctx);
            return vk_set_err(err, TRIPI_VK_ERR_NO_DEVICE, 0, "shaderIntegerDotProduct not supported");
        }
        f13.shaderIntegerDotProduct = qf13.shaderIntegerDotProduct;
        f12.shaderFloat16           = qf12.shaderFloat16;
        f12.shaderInt8              = qf12.shaderInt8;
        f12.storageBuffer8BitAccess = qf12.storageBuffer8BitAccess;
        f11.storageBuffer16BitAccess = qf11.storageBuffer16BitAccess;
        f2.pNext = &f11;
        dci.pNext = &f2;
    } else if (require_dot) {
        f13.shaderIntegerDotProduct = VK_TRUE;
        f2.pNext = &f13;
        dci.pNext = &f2;
    }

    vr = vkCreateDevice(ctx->phys, &dci, NULL, &ctx->dev);
    if (vr != VK_SUCCESS) {
        vk_native_teardown_partial(ctx);
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkCreateDevice failed (%d)", (int)vr);
    }
    vkGetDeviceQueue(ctx->dev, qfi, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qfi,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    vr = vkCreateCommandPool(ctx->dev, &cpci, NULL, &ctx->cpool);
    if (vr != VK_SUCCESS) {
        vk_native_teardown_partial(ctx);
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkCreateCommandPool failed (%d)", (int)vr);
    }

    VkDescriptorPoolSize ps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = desc_count,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets = max_sets,
        .poolSizeCount = 1,
        .pPoolSizes = &ps,
    };
    vr = vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &ctx->dpool);
    if (vr != VK_SUCCESS) {
        vk_native_teardown_partial(ctx);
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkCreateDescriptorPool failed (%d)", (int)vr);
    }

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vr = vkCreateFence(ctx->dev, &fci, NULL, &ctx->submit_fence);
    if (vr != VK_SUCCESS) {
        vk_native_teardown_partial(ctx);
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkCreateFence failed (%d)", (int)vr);
    }

    VkPhysicalDeviceSubgroupProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg_props,
    };
    vkGetPhysicalDeviceProperties2(ctx->phys, &props2);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &mp);
    uint64_t coherent_max = 0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        VkMemoryPropertyFlags fl = mp.memoryTypes[i].propertyFlags;
        if ((fl & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            uint64_t hsz = mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size;
            if (hsz > coherent_max) coherent_max = hsz;
        }
    }

    snprintf(ctx->info.device_name, sizeof(ctx->info.device_name), "%.*s",
             (int)(sizeof(ctx->info.device_name) - 1u), props2.properties.deviceName);
    ctx->info.api_version          = props2.properties.apiVersion;
    ctx->info.vendor_id            = props2.properties.vendorID;
    ctx->info.device_id            = props2.properties.deviceID;
    ctx->info.compute_queue_family = qfi;
    ctx->info.subgroup_size        = sg_props.subgroupSize;
    ctx->info.coherent_heap_bytes  = coherent_max;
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

    if (pthread_mutex_init(&ctx->queue_mu, NULL) != 0) {
        free(ctx);
        return vk_set_err(err, TRIPI_VK_ERR_OOM, 0, "pthread_mutex_init(queue_mu) failed");
    }
    if (pthread_mutex_init(&ctx->state_mu, NULL) != 0) {
        pthread_mutex_destroy(&ctx->queue_mu);
        free(ctx);
        return vk_set_err(err, TRIPI_VK_ERR_OOM, 0, "pthread_mutex_init(state_mu) failed");
    }
    atomic_init(&ctx->faulted, false);

    bool prefer_igpu       = cfg ? cfg->prefer_integrated : true;
    ctx->ledger            = cfg ? cfg->ledger : NULL;
    ctx->fault_cb          = cfg ? cfg->fault_cb : NULL;
    ctx->fault_cb_user     = cfg ? cfg->fault_cb_user : NULL;
    ctx->fault_domain_mask = cfg ? cfg->fault_domain_mask : 0u;

    if (cfg && cfg->ops) {
        ctx->use_custom_ops = true;
        ctx->ops            = *cfg->ops;
        if (!ctx->ops.init_device) {
            pthread_mutex_destroy(&ctx->state_mu);
            pthread_mutex_destroy(&ctx->queue_mu);
            free(ctx);
            return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "custom ops missing init_device");
        }
        TriPiVkStatus st = ctx->ops.init_device(ctx->ops.user, prefer_igpu, &ctx->info, &ctx->dev_handle, err);
        if (st != TRIPI_VK_OK) {
            pthread_mutex_destroy(&ctx->state_mu);
            pthread_mutex_destroy(&ctx->queue_mu);
            free(ctx);
            return st;
        }
        *out_ctx = ctx;
        return TRIPI_VK_OK;
    }

#if TRIPI_VK_NATIVE
    TriPiVkStatus st = vk_native_init(ctx, cfg, prefer_igpu, err);
    if (st != TRIPI_VK_OK) {
        pthread_mutex_destroy(&ctx->state_mu);
        pthread_mutex_destroy(&ctx->queue_mu);
        free(ctx);
        return st;
    }
    *out_ctx = ctx;
    return TRIPI_VK_OK;
#else
    pthread_mutex_destroy(&ctx->state_mu);
    pthread_mutex_destroy(&ctx->queue_mu);
    free(ctx);
    return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "Vulkan headers not available in this host build");
#endif
}

void tripi_vk_ctx_destroy(TriPiVkContext *ctx) {
    if (!ctx) return;

    const bool is_faulted = tripi_vk_ctx_is_faulted(ctx);
    if (!is_faulted) {
        if (ctx->use_custom_ops) {
            if (ctx->ops.destroy_device) {
                ctx->ops.destroy_device(ctx->ops.user, ctx->dev_handle);
            }
        } else {
#if TRIPI_VK_NATIVE
            if (ctx->dev) {
                pthread_mutex_lock(&ctx->queue_mu);
                vkDeviceWaitIdle(ctx->dev);
                if (ctx->submit_fence) {
                    vkDestroyFence(ctx->dev, ctx->submit_fence, NULL);
                    ctx->submit_fence = VK_NULL_HANDLE;
                }
                if (ctx->dpool) {
                    vkDestroyDescriptorPool(ctx->dev, ctx->dpool, NULL);
                    ctx->dpool = VK_NULL_HANDLE;
                }
                if (ctx->cpool) {
                    vkDestroyCommandPool(ctx->dev, ctx->cpool, NULL);
                    ctx->cpool = VK_NULL_HANDLE;
                }
                pthread_mutex_unlock(&ctx->queue_mu);
                vkDestroyDevice(ctx->dev, NULL);
                ctx->dev   = VK_NULL_HANDLE;
                ctx->queue = VK_NULL_HANDLE;
            }
            if (ctx->inst) {
                vkDestroyInstance(ctx->inst, NULL);
                ctx->inst = VK_NULL_HANDLE;
            }
#endif
        }
    }
    /* When faulted: intentionally skip vkDeviceWaitIdle / device/pool teardown so
     * uncertain in-flight GPU work never causes PanVK hang or UAF. Still release
     * host-side ledger balance, mutexes, and struct memory (zero host leaks). */

    pthread_mutex_lock(&ctx->state_mu);
    if (ctx->ledger && ctx->allocated_bytes > 0u) {
        if (ctx->ledger->vk_device_bytes >= ctx->allocated_bytes) {
            ctx->ledger->vk_device_bytes -= ctx->allocated_bytes;
        } else {
            ctx->ledger->vk_device_bytes = 0u;
        }
        ctx->allocated_bytes = 0u;
    }
    pthread_mutex_unlock(&ctx->state_mu);

    pthread_mutex_destroy(&ctx->state_mu);
    pthread_mutex_destroy(&ctx->queue_mu);
    free(ctx);
}

void tripi_vk_ctx_device_info(const TriPiVkContext *ctx, TriPiVkDeviceInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (ctx) *out = ctx->info;
}

uint64_t tripi_vk_ctx_allocated_bytes(const TriPiVkContext *ctx) {
    if (!ctx) return 0u;
    TriPiVkContext *mctx = (TriPiVkContext *)ctx;
    pthread_mutex_lock(&mctx->state_mu);
    uint64_t bytes = mctx->allocated_bytes;
    pthread_mutex_unlock(&mctx->state_mu);
    return bytes;
}

TriPiVkStatus tripi_vk_buf_create(TriPiVkContext *ctx, size_t size_bytes,
                                  TriPiVkBuffer *out_buf, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (out_buf) memset(out_buf, 0, sizeof(*out_buf));
    if (!ctx || !out_buf || size_bytes == 0) {
        return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_buf_create: invalid args");
    }
    if (tripi_vk_ctx_is_faulted(ctx)) {
        return vk_set_err(err, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_buf_create: context quarantined");
    }

    if (ctx->use_custom_ops) {
        if (!ctx->ops.alloc_buffer) {
            return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "custom ops missing alloc_buffer");
        }
        TriPiVkStatus st = ctx->ops.alloc_buffer(ctx->ops.user, ctx->dev_handle, size_bytes, out_buf, err);
        if (st == TRIPI_VK_OK) {
            size_t charged = out_buf->alloc_bytes ? out_buf->alloc_bytes : size_bytes;
            out_buf->alloc_bytes = charged;
            pthread_mutex_lock(&ctx->state_mu);
            ctx->allocated_bytes += (uint64_t)charged;
            if (ctx->ledger) ctx->ledger->vk_device_bytes += (uint64_t)charged;
            pthread_mutex_unlock(&ctx->state_mu);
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
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0) {
        mt = vk_native_find_mem_type(ctx->phys, req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt < 0) {
        vkDestroyBuffer(ctx->dev, buf, NULL);
        return vk_set_err(err, TRIPI_VK_ERR_NO_MEM_TYPE, 0,
                          "no host-coherent memory type for buffer (bits=0x%x)", req.memoryTypeBits);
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
    pthread_mutex_lock(&ctx->state_mu);
    ctx->allocated_bytes += (uint64_t)req.size;
    if (ctx->ledger) ctx->ledger->vk_device_bytes += (uint64_t)req.size;
    pthread_mutex_unlock(&ctx->state_mu);
    return TRIPI_VK_OK;
#else
    return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "Vulkan not available");
#endif
}

void tripi_vk_buf_destroy(TriPiVkContext *ctx, TriPiVkBuffer *buf) {
    if (!ctx || !buf) return;
    size_t charged = buf->alloc_bytes;
    if (!tripi_vk_ctx_is_faulted(ctx)) {
        if (ctx->use_custom_ops) {
            if (ctx->ops.free_buffer) ctx->ops.free_buffer(ctx->ops.user, ctx->dev_handle, buf);
        } else {
#if TRIPI_VK_NATIVE
            if (buf->handle_mem) {
                VkDeviceMemory mem = (VkDeviceMemory)(uintptr_t)buf->handle_mem;
                if (buf->mapped) vkUnmapMemory(ctx->dev, mem);
                if (buf->handle_buf) vkDestroyBuffer(ctx->dev, (VkBuffer)(uintptr_t)buf->handle_buf, NULL);
                vkFreeMemory(ctx->dev, mem, NULL);
            } else if (buf->handle_buf) {
                vkDestroyBuffer(ctx->dev, (VkBuffer)(uintptr_t)buf->handle_buf, NULL);
            }
#endif
        }
    }
    if (charged > 0u) {
        pthread_mutex_lock(&ctx->state_mu);
        ctx->allocated_bytes = (ctx->allocated_bytes >= charged) ? (ctx->allocated_bytes - charged) : 0u;
        if (ctx->ledger) {
            ctx->ledger->vk_device_bytes = (ctx->ledger->vk_device_bytes >= charged)
                                         ? (ctx->ledger->vk_device_bytes - charged) : 0u;
        }
        pthread_mutex_unlock(&ctx->state_mu);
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
    if (tripi_vk_ctx_is_faulted(ctx)) {
        return vk_set_err(err, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_pipe_create_from_file: context quarantined");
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
        for (int i = 0; i < n_bindings; i++) {
            if (!bindings[i] || !bindings[i]->handle_buf) {
                vkDestroyPipeline(ctx->dev, pipe, NULL);
                vkDestroyShaderModule(ctx->dev, sm, NULL);
                vkDestroyPipelineLayout(ctx->dev, pl, NULL);
                vkDestroyDescriptorSetLayout(ctx->dev, dsl, NULL);
                return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "binding %d is NULL", i);
            }
        }
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = ctx->dpool,
            .descriptorSetCount = 1,
            .pSetLayouts = &dsl,
        };
        pthread_mutex_lock(&ctx->queue_mu);
        vr = vkAllocateDescriptorSets(ctx->dev, &dsai, &ds);
        pthread_mutex_unlock(&ctx->queue_mu);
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
    if (!tripi_vk_ctx_is_faulted(ctx)) {
        if (ctx->use_custom_ops) {
            if (ctx->ops.destroy_pipeline) ctx->ops.destroy_pipeline(ctx->ops.user, ctx->dev_handle, pipe);
        } else {
#if TRIPI_VK_NATIVE
            if (pipe->handle_ds && ctx->dpool) {
                VkDescriptorSet ds = (VkDescriptorSet)(uintptr_t)pipe->handle_ds;
                pthread_mutex_lock(&ctx->queue_mu);
                vkFreeDescriptorSets(ctx->dev, ctx->dpool, 1, &ds);
                pthread_mutex_unlock(&ctx->queue_mu);
            }
            if (pipe->handle_pipe) vkDestroyPipeline(ctx->dev, (VkPipeline)(uintptr_t)pipe->handle_pipe, NULL);
            if (pipe->handle_sm)   vkDestroyShaderModule(ctx->dev, (VkShaderModule)(uintptr_t)pipe->handle_sm, NULL);
            if (pipe->handle_pl)   vkDestroyPipelineLayout(ctx->dev, (VkPipelineLayout)(uintptr_t)pipe->handle_pl, NULL);
            if (pipe->handle_dsl)  vkDestroyDescriptorSetLayout(ctx->dev, (VkDescriptorSetLayout)(uintptr_t)pipe->handle_dsl, NULL);
#endif
        }
    }
    memset(pipe, 0, sizeof(*pipe));
}

TriPiVkStatus tripi_vk_ctx_cmd_alloc(TriPiVkContext *ctx, void **out_cmd, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (out_cmd) *out_cmd = NULL;
    if (!ctx || !out_cmd) {
        return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_ctx_cmd_alloc: invalid args");
    }
    if (tripi_vk_ctx_is_faulted(ctx)) {
        return vk_set_err(err, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_cmd_alloc: context quarantined");
    }
    if (ctx->use_custom_ops) {
        if (!ctx->ops.alloc_cmd) {
            return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "custom ops missing alloc_cmd");
        }
        pthread_mutex_lock(&ctx->queue_mu);
        if (tripi_vk_ctx_is_faulted(ctx)) {
            pthread_mutex_unlock(&ctx->queue_mu);
            return vk_set_err(err, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_cmd_alloc: context quarantined");
        }
        TriPiVkStatus st = ctx->ops.alloc_cmd(ctx->ops.user, ctx->dev_handle, out_cmd, err);
        pthread_mutex_unlock(&ctx->queue_mu);
        return st;
    }
#if TRIPI_VK_NATIVE
    VkCommandBuffer cb = VK_NULL_HANDLE;
    TriPiVkStatus st = tripi_vk_ctx_alloc_cmd_buf(ctx, &cb, err);
    if (st == TRIPI_VK_OK) *out_cmd = (void *)(uintptr_t)cb;
    return st;
#else
    return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "Vulkan not available");
#endif
}

void tripi_vk_ctx_cmd_free(TriPiVkContext *ctx, void *cmd) {
    if (!ctx || !cmd) return;
    if (tripi_vk_ctx_is_faulted(ctx)) return;
    if (ctx->use_custom_ops) {
        if (ctx->ops.free_cmd) {
            pthread_mutex_lock(&ctx->queue_mu);
            if (!tripi_vk_ctx_is_faulted(ctx)) {
                ctx->ops.free_cmd(ctx->ops.user, ctx->dev_handle, cmd);
            }
            pthread_mutex_unlock(&ctx->queue_mu);
        }
        return;
    }
#if TRIPI_VK_NATIVE
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)cmd;
    tripi_vk_ctx_free_cmd_buf(ctx, &cb);
#endif
}

TriPiVkStatus tripi_vk_ctx_submit_wait(TriPiVkContext *ctx, void *cmd,
                                       uint64_t timeout_ns,
                                       uint32_t fault_domain_mask, int fault_reason,
                                       TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (!ctx || !cmd) {
        return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_ctx_submit_wait: invalid args");
    }
    if (tripi_vk_ctx_is_faulted(ctx)) {
        return vk_set_err(err, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_submit_wait: context quarantined");
    }

    if (ctx->use_custom_ops) {
        if (!ctx->ops.submit_wait) {
            return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "custom ops missing submit_wait");
        }
        TriPiVkError local_err;
        tripi_vk_err_clear(&local_err);
        TriPiVkError *e = err ? err : &local_err;

        pthread_mutex_lock(&ctx->queue_mu);
        if (tripi_vk_ctx_is_faulted(ctx)) {
            pthread_mutex_unlock(&ctx->queue_mu);
            return vk_set_err(e, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_submit_wait: context quarantined");
        }
        TriPiVkStatus st = ctx->ops.submit_wait(ctx->ops.user, ctx->dev_handle, cmd, timeout_ns, e);
        if (st != TRIPI_VK_OK) {
            /* Latch quarantine atomically BEFORE releasing queue_mu so no waiter
             * on queue_mu can submit another command to a faulted queue. */
            atomic_store_explicit(&ctx->faulted, true, memory_order_release);
        }
        pthread_mutex_unlock(&ctx->queue_mu);

        if (st != TRIPI_VK_OK) {
            const char *detail = e->msg[0] ? e->msg : tripi_vk_status_str(st);
            tripi_vk_ctx_record_fault(ctx, fault_domain_mask, fault_reason, e->vk_result, detail);
        }
        return st;
    }

#if TRIPI_VK_NATIVE
    return tripi_vk_ctx_submit_wait_native(ctx, (VkCommandBuffer)(uintptr_t)cmd,
                                           VK_NULL_HANDLE, timeout_ns, false,
                                           fault_domain_mask, fault_reason, err);
#else
    (void)timeout_ns; (void)fault_domain_mask; (void)fault_reason;
    return vk_set_err(err, TRIPI_VK_ERR_NO_VULKAN, 0, "Vulkan not available");
#endif
}

#if TRIPI_VK_NATIVE
TriPiVkStatus tripi_vk_ctx_native_handles(TriPiVkContext *ctx, TriPiVkNativeHandles *out) {
    if (!ctx || !out) return TRIPI_VK_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (ctx->use_custom_ops || !ctx->dev) return TRIPI_VK_ERR_NO_VULKAN;
    out->inst         = ctx->inst;
    out->phys         = ctx->phys;
    out->dev          = ctx->dev;
    out->queue        = ctx->queue;
    out->queue_family = ctx->queue_family;
    out->cpool        = ctx->cpool;
    out->dpool        = ctx->dpool;
    out->queue_mu     = &ctx->queue_mu;
    return TRIPI_VK_OK;
}

int tripi_vk_ctx_find_mem_type(const TriPiVkContext *ctx,
                               uint32_t type_bits,
                               VkMemoryPropertyFlags req) {
    if (!ctx || ctx->use_custom_ops || !ctx->phys) return -1;
    return vk_native_find_mem_type(ctx->phys, type_bits, req);
}

TriPiVkStatus tripi_vk_ctx_alloc_cmd_buf(TriPiVkContext *ctx, VkCommandBuffer *out_cb,
                                         TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (out_cb) *out_cb = VK_NULL_HANDLE;
    if (!ctx || !out_cb || ctx->use_custom_ops || !ctx->dev || !ctx->cpool) {
        return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_ctx_alloc_cmd_buf: invalid args");
    }
    if (tripi_vk_ctx_is_faulted(ctx)) {
        return vk_set_err(err, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_alloc_cmd_buf: context quarantined");
    }
    VkCommandBufferAllocateInfo cai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = ctx->cpool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    pthread_mutex_lock(&ctx->queue_mu);
    if (tripi_vk_ctx_is_faulted(ctx)) {
        pthread_mutex_unlock(&ctx->queue_mu);
        return vk_set_err(err, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_alloc_cmd_buf: context quarantined");
    }
    VkResult vr = vkAllocateCommandBuffers(ctx->dev, &cai, out_cb);
    pthread_mutex_unlock(&ctx->queue_mu);
    if (vr != VK_SUCCESS) {
        *out_cb = VK_NULL_HANDLE;
        return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)vr, "vkAllocateCommandBuffers failed (%d)", (int)vr);
    }
    return TRIPI_VK_OK;
}

void tripi_vk_ctx_free_cmd_buf(TriPiVkContext *ctx, VkCommandBuffer *cb) {
    if (!ctx || !cb || !*cb) return;
    if (!tripi_vk_ctx_is_faulted(ctx) && !ctx->use_custom_ops && ctx->dev && ctx->cpool) {
        pthread_mutex_lock(&ctx->queue_mu);
        if (!tripi_vk_ctx_is_faulted(ctx)) {
            vkFreeCommandBuffers(ctx->dev, ctx->cpool, 1, cb);
        }
        pthread_mutex_unlock(&ctx->queue_mu);
    }
    *cb = VK_NULL_HANDLE;
}

TriPiVkStatus tripi_vk_ctx_alloc_desc_set(TriPiVkContext *ctx, VkDescriptorSetLayout dsl,
                                          VkDescriptorSet *out_ds, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (out_ds) *out_ds = VK_NULL_HANDLE;
    if (!ctx || !dsl || !out_ds || ctx->use_custom_ops || !ctx->dev || !ctx->dpool) {
        return vk_set_err(err, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_ctx_alloc_desc_set: invalid args");
    }
    if (tripi_vk_ctx_is_faulted(ctx)) {
        return vk_set_err(err, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_alloc_desc_set: context quarantined");
    }
    VkDescriptorSetAllocateInfo dsai = {
        .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool     = ctx->dpool,
        .descriptorSetCount = 1,
        .pSetLayouts        = &dsl,
    };
    pthread_mutex_lock(&ctx->queue_mu);
    if (tripi_vk_ctx_is_faulted(ctx)) {
        pthread_mutex_unlock(&ctx->queue_mu);
        return vk_set_err(err, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_alloc_desc_set: context quarantined");
    }
    VkResult vr = vkAllocateDescriptorSets(ctx->dev, &dsai, out_ds);
    pthread_mutex_unlock(&ctx->queue_mu);
    if (vr != VK_SUCCESS) {
        *out_ds = VK_NULL_HANDLE;
        return vk_set_err(err, TRIPI_VK_ERR_PIPELINE, (int32_t)vr, "vkAllocateDescriptorSets failed (%d)", (int)vr);
    }
    return TRIPI_VK_OK;
}

void tripi_vk_ctx_free_desc_set(TriPiVkContext *ctx, VkDescriptorSet *ds) {
    if (!ctx || !ds || !*ds) return;
    if (!tripi_vk_ctx_is_faulted(ctx) && !ctx->use_custom_ops && ctx->dev && ctx->dpool) {
        pthread_mutex_lock(&ctx->queue_mu);
        if (!tripi_vk_ctx_is_faulted(ctx)) {
            vkFreeDescriptorSets(ctx->dev, ctx->dpool, 1, ds);
        }
        pthread_mutex_unlock(&ctx->queue_mu);
    }
    *ds = VK_NULL_HANDLE;
}

static TriPiVkStatus vk_native_wait_fence_impl(TriPiVkContext *ctx, VkFence fence,
                                               uint64_t timeout_ns, bool spin_poll,
                                               TriPiVkError *err) {
    if (spin_poll) {
        uint64_t t0 = vk_now_ns();
        for (;;) {
            VkResult fr = vkGetFenceStatus(ctx->dev, fence);
            if (fr == VK_SUCCESS) return TRIPI_VK_OK;
            if (fr != VK_NOT_READY) {
                return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)fr,
                                  "vkGetFenceStatus failed (%d)", (int)fr);
            }
            if (timeout_ns > 0u && (vk_now_ns() - t0) >= timeout_ns) {
                return vk_set_err(err, TRIPI_VK_ERR_TIMEOUT, (int32_t)VK_TIMEOUT,
                                  "Vulkan fence spin-wait timed out after %.3fs",
                                  (double)timeout_ns * 1e-9);
            }
            sched_yield();
        }
    }
    VkResult wr = vkWaitForFences(ctx->dev, 1, &fence, VK_TRUE, timeout_ns);
    if (wr == VK_SUCCESS) return TRIPI_VK_OK;
    if (wr == VK_TIMEOUT) {
        return vk_set_err(err, TRIPI_VK_ERR_TIMEOUT, (int32_t)wr,
                          "vkWaitForFences timed out after %.3fs",
                          (double)timeout_ns * 1e-9);
    }
    return vk_set_err(err, TRIPI_VK_ERR_VK_CALL, (int32_t)wr,
                      "vkWaitForFences failed (%d)", (int)wr);
}

TriPiVkStatus tripi_vk_ctx_submit_wait_native(TriPiVkContext *ctx,
                                              VkCommandBuffer cb,
                                              VkFence fence,
                                              uint64_t timeout_ns,
                                              bool spin_poll,
                                              uint32_t fault_domain_mask,
                                              int fault_reason,
                                              TriPiVkError *err) {
    TriPiVkError local_err;
    tripi_vk_err_clear(&local_err);
    TriPiVkError *e = err ? err : &local_err;
    tripi_vk_err_clear(e);

    if (!ctx || !cb || ctx->use_custom_ops || !ctx->dev) {
        return vk_set_err(e, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_ctx_submit_wait_native: invalid args");
    }
    if (tripi_vk_ctx_is_faulted(ctx)) {
        return vk_set_err(e, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_submit_wait_native: context quarantined");
    }

    VkFence use_fence = fence ? fence : ctx->submit_fence;
    if (!use_fence) {
        return vk_set_err(e, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_ctx_submit_wait_native: no fence");
    }

    TriPiVkStatus st = TRIPI_VK_OK;
    pthread_mutex_lock(&ctx->queue_mu);
    if (tripi_vk_ctx_is_faulted(ctx)) {
        pthread_mutex_unlock(&ctx->queue_mu);
        return vk_set_err(e, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_submit_wait_native: context quarantined");
    }
    VkResult vr = vkResetFences(ctx->dev, 1, &use_fence);
    if (vr != VK_SUCCESS) {
        st = vk_set_err(e, TRIPI_VK_ERR_SUBMIT, (int32_t)vr, "vkResetFences failed (%d)", (int)vr);
    } else {
        VkSubmitInfo si = {
            .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers    = &cb,
        };
        vr = vkQueueSubmit(ctx->queue, 1, &si, use_fence);
        if (vr != VK_SUCCESS) {
            st = vk_set_err(e, TRIPI_VK_ERR_SUBMIT, (int32_t)vr, "vkQueueSubmit failed (%d)", (int)vr);
        } else {
            st = vk_native_wait_fence_impl(ctx, use_fence, timeout_ns, spin_poll, e);
        }
    }
    if (st != TRIPI_VK_OK) {
        atomic_store_explicit(&ctx->faulted, true, memory_order_release);
    }
    pthread_mutex_unlock(&ctx->queue_mu);

    if (st != TRIPI_VK_OK) {
        tripi_vk_ctx_record_fault(ctx, fault_domain_mask, fault_reason, e->vk_result,
                                  e->msg[0] ? e->msg : tripi_vk_status_str(st));
    }
    return st;
}

TriPiVkStatus tripi_vk_ctx_submit_async_native(TriPiVkContext *ctx,
                                               VkCommandBuffer cb,
                                               VkFence fence,
                                               uint32_t fault_domain_mask,
                                               int fault_reason,
                                               TriPiVkError *err) {
    TriPiVkError local_err;
    tripi_vk_err_clear(&local_err);
    TriPiVkError *e = err ? err : &local_err;
    tripi_vk_err_clear(e);

    if (!ctx || !cb || ctx->use_custom_ops || !ctx->dev) {
        return vk_set_err(e, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_ctx_submit_async_native: invalid args");
    }
    if (tripi_vk_ctx_is_faulted(ctx)) {
        return vk_set_err(e, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_submit_async_native: context quarantined");
    }

    TriPiVkStatus st = TRIPI_VK_OK;
    pthread_mutex_lock(&ctx->queue_mu);
    if (tripi_vk_ctx_is_faulted(ctx)) {
        pthread_mutex_unlock(&ctx->queue_mu);
        return vk_set_err(e, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_submit_async_native: context quarantined");
    }
    VkResult vr = VK_SUCCESS;
    if (fence != VK_NULL_HANDLE) {
        vr = vkResetFences(ctx->dev, 1, &fence);
    }
    if (vr != VK_SUCCESS) {
        st = vk_set_err(e, TRIPI_VK_ERR_SUBMIT, (int32_t)vr, "vkResetFences failed (%d)", (int)vr);
    } else {
        VkSubmitInfo si = {
            .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers    = &cb,
        };
        vr = vkQueueSubmit(ctx->queue, 1, &si, fence);
        if (vr != VK_SUCCESS) {
            st = vk_set_err(e, TRIPI_VK_ERR_SUBMIT, (int32_t)vr, "vkQueueSubmit failed (%d)", (int)vr);
        }
    }
    if (st != TRIPI_VK_OK) {
        atomic_store_explicit(&ctx->faulted, true, memory_order_release);
    }
    pthread_mutex_unlock(&ctx->queue_mu);

    if (st != TRIPI_VK_OK) {
        tripi_vk_ctx_record_fault(ctx, fault_domain_mask, fault_reason, e->vk_result,
                                  e->msg[0] ? e->msg : tripi_vk_status_str(st));
    }
    return st;
}

TriPiVkStatus tripi_vk_ctx_wait_fence_native(TriPiVkContext *ctx,
                                             VkFence fence,
                                             uint64_t timeout_ns,
                                             bool spin_poll,
                                             uint32_t fault_domain_mask,
                                             int fault_reason,
                                             TriPiVkError *err) {
    TriPiVkError local_err;
    tripi_vk_err_clear(&local_err);
    TriPiVkError *e = err ? err : &local_err;
    tripi_vk_err_clear(e);

    if (!ctx || !fence || ctx->use_custom_ops || !ctx->dev) {
        return vk_set_err(e, TRIPI_VK_ERR_INVALID_ARG, 0, "tripi_vk_ctx_wait_fence_native: invalid args");
    }
    if (tripi_vk_ctx_is_faulted(ctx)) {
        return vk_set_err(e, TRIPI_VK_ERR_QUARANTINED, 0, "tripi_vk_ctx_wait_fence_native: context quarantined");
    }

    TriPiVkStatus st = vk_native_wait_fence_impl(ctx, fence, timeout_ns, spin_poll, e);
    if (st != TRIPI_VK_OK) {
        tripi_vk_ctx_record_fault(ctx, fault_domain_mask, fault_reason, e->vk_result,
                                  e->msg[0] ? e->msg : tripi_vk_status_str(st));
    }
    return st;
}
#endif /* TRIPI_VK_NATIVE */
