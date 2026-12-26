// TriPi v4 Phase 9: Mali-G720 Runtime Capability Discovery, Split-K Long-Context Attention,
// and Shared-Expert / Dense Projection Vulkan Offload.
// All mutable Vulkan/sub-system state lives in the explicit TriPiCixCtx handle (zero file-scope singletons).
#ifndef TRIPI_GPU_V4_INC
#define TRIPI_GPU_V4_INC

static _Atomic uint64_t g_shb_next_owner = 0u;

static inline int v4_gpu_find_mem_type(const TriPiCixCtx *ctx, uint32_t type_bits, VkMemoryPropertyFlags req) {
    return (ctx && ctx->vk) ? tripi_vk_ctx_find_mem_type(ctx->vk, type_bits, req) : -1;
}

static inline TriPiVkStatus v4_mk_vbuf(TriPiCixCtx *ctx, size_t sz, VBuf *out, TriPiVkError *err) {
    return mk_vbuf(ctx, sz ? sz : 64u, out, err);
}

static inline void v4_free_vbuf(TriPiCixCtx *ctx, VBuf *b) {
    free_vbuf(ctx, b);
}

static inline void v4_free_vpipe(TriPiCixCtx *ctx, VPipe *p) {
    free_vpipe(ctx, p);
}

int tripi_cix_ctx_gpu_query_caps(TriPiCixCtx *ctx, TriPiGpuCaps *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    VkInstance inst = VK_NULL_HANDLE;
    int own_inst = 0;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    if (ctx && ctx->vk_ready && ctx->vkh.phys) {
        phys = ctx->vkh.phys;
    } else {
        VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
        VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
        if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return -2;
        own_inst = 1;
        uint32_t nd = 0;
        vkEnumeratePhysicalDevices(inst, &nd, NULL);
        if (nd == 0) { vkDestroyInstance(inst, NULL); return -3; }
        VkPhysicalDevice devs[8];
        if (nd > 8) nd = 8;
        vkEnumeratePhysicalDevices(inst, &nd, devs);
        for (uint32_t i = 0; i < nd; i++) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { phys = devs[i]; break; }
        }
        if (!phys) phys = devs[0];
    }

    VkPhysicalDeviceShaderIntegerDotProductProperties dot_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES,
    };
    VkPhysicalDeviceSubgroupProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        .pNext = &dot_props,
    };
    VkPhysicalDeviceProperties2 p2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg_props,
    };
    vkGetPhysicalDeviceProperties2(phys, &p2);

    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13 };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12 };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11 };
    vkGetPhysicalDeviceFeatures2(phys, &f2);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint64_t coherent_max = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        VkMemoryPropertyFlags fl = mp.memoryTypes[i].propertyFlags;
        if ((fl & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            uint64_t hsz = mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size;
            if (hsz > coherent_max) coherent_max = hsz;
        }
    }

    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(phys, NULL, &ext_cnt, NULL);
    int has_dmabuf = 0, has_ext_fd = 0;
    if (ext_cnt > 0) {
        VkExtensionProperties *exts = (VkExtensionProperties *)calloc(ext_cnt, sizeof(VkExtensionProperties));
        if (exts) {
            vkEnumerateDeviceExtensionProperties(phys, NULL, &ext_cnt, exts);
            for (uint32_t i = 0; i < ext_cnt; i++) {
                if (strcmp(exts[i].extensionName, "VK_EXT_external_memory_dma_buf") == 0) has_dmabuf = 1;
                if (strcmp(exts[i].extensionName, "VK_KHR_external_memory_fd") == 0) has_ext_fd = 1;
            }
            free(exts);
        }
    }

    {
        size_t n = strnlen(p2.properties.deviceName, sizeof(out->device_name) - 1);
        memcpy(out->device_name, p2.properties.deviceName, n);
        out->device_name[n] = '\0';
    }
    out->api_version = p2.properties.apiVersion;
    out->vendor_id = p2.properties.vendorID;
    out->device_id = p2.properties.deviceID;
    out->subgroup_size = sg_props.subgroupSize;
    out->subgroup_ops = sg_props.supportedOperations;
    out->has_fp16 = f12.shaderFloat16 ? 1u : 0u;
    out->has_int8 = f12.shaderInt8 ? 1u : 0u;
    out->has_storage_16bit = f11.storageBuffer16BitAccess ? 1u : 0u;
    out->has_storage_8bit = f12.storageBuffer8BitAccess ? 1u : 0u;
    out->has_dot_product = f13.shaderIntegerDotProduct ? 1u : 0u;
    out->dot_4x8_signed_accel = dot_props.integerDotProduct4x8BitPackedSignedAccelerated ? 1u : 0u;
    out->has_timestamps = p2.properties.limits.timestampComputeAndGraphics ? 1u : 0u;
    out->has_dmabuf = (has_dmabuf && has_ext_fd) ? 1u : 0u;
    out->max_storage_buffer_range = p2.properties.limits.maxStorageBufferRange;
    out->min_storage_offset_align = (uint32_t)p2.properties.limits.minStorageBufferOffsetAlignment;
    out->max_wg_invocations = p2.properties.limits.maxComputeWorkGroupInvocations;
    out->coherent_heap_bytes = coherent_max;

    if (own_inst) vkDestroyInstance(inst, NULL);
    return 0;
}

int tripi_gpu_query_caps(TriPiGpuCaps *out) {
    return tripi_cix_ctx_gpu_query_caps(cix_default_ctx_peek(), out);
}

// =========================================================================
// Phase 9 Experiment A: Valhall Split-K Long-Context GQA Attention
// =========================================================================
typedef struct {
    uint32_t NH, NKV, HD, M, pos0, tile_len, n_tiles, first_head;
    float    scale;
} GAttnPartPC;

typedef struct {
    uint32_t NH, HD, M, n_tiles, first_head, head_count;
} GAttnMergePC;

static void cix_gpu_attn_free_locked(TriPiCixCtx *ctx) {
    if (!ctx) return;
    TriPiGpuAttnState *ga = &ctx->gpu_attn;
    if (__atomic_load_n(&ga->faulted, __ATOMIC_ACQUIRE) || tripi_vk_ctx_is_faulted(ctx->vk)) {
        ga->ready = 0;
        return;
    }
    if (ctx->vk_ready && ctx->vkh.dev) {
        if (ga->ready) {
            tripi_vk_ctx_lock_queue(ctx->vk);
            vkDeviceWaitIdle(ctx->vkh.dev);
            tripi_vk_ctx_unlock_queue(ctx->vk);
        }
        tripi_vk_ctx_free_cmd_buf(ctx->vk, &ga->cb);
        if (ga->fence) vkDestroyFence(ctx->vkh.dev, ga->fence, NULL);
        v4_free_vpipe(ctx, &ga->p_part);
        v4_free_vpipe(ctx, &ga->p_merge);
        v4_free_vbuf(ctx, &ga->b_q);
        v4_free_vbuf(ctx, &ga->b_k);
        v4_free_vbuf(ctx, &ga->b_v);
        v4_free_vbuf(ctx, &ga->b_ks);
        v4_free_vbuf(ctx, &ga->b_vs);
        v4_free_vbuf(ctx, &ga->b_pm);
        v4_free_vbuf(ctx, &ga->b_pl);
        v4_free_vbuf(ctx, &ga->b_po);
        v4_free_vbuf(ctx, &ga->b_out);
    }
    memset(ga, 0, sizeof(*ga));
}

static void cix_gpu_attn_free(TriPiCixCtx *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->attn_mu);
    cix_gpu_attn_free_locked(ctx);
    pthread_mutex_unlock(&ctx->attn_mu);
}

void tripi_gpu_attn_free(void) {
    cix_gpu_attn_free(cix_default_ctx_peek());
}

static int cix_gpu_attn_init(
    TriPiCixCtx *ctx,
    const char *spv_dir, uint32_t NH, uint32_t NKV, uint32_t HD,
    uint32_t max_ctx, uint32_t max_M, uint32_t kv_fmt, uint32_t tile_len
) {
    if (!ctx || !spv_dir || NH == 0 || NKV == 0 || (NH % NKV) != 0 ||
        !(HD == 64u || HD == 128u || HD == 256u)) return -1;
    if (kv_fmt > 1u || max_ctx == 0 || max_M == 0) return -1;
    if (tile_len == 0) tile_len = 256;
    TriPiGpuAttnState *ga = &ctx->gpu_attn;
    pthread_mutex_lock(&ctx->attn_mu);
    if (__atomic_load_n(&ga->faulted, __ATOMIC_ACQUIRE) ||
        tripi_vk_ctx_is_faulted(ctx->vk) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u)) {
        pthread_mutex_unlock(&ctx->attn_mu);
        return -4;
    }
    if (ensure_vk_init(ctx) != 0) {
        pthread_mutex_unlock(&ctx->attn_mu);
        return -2;
    }

    TriPiGpuCaps caps;
    if (tripi_cix_ctx_gpu_query_caps(ctx, &caps) != 0 || caps.subgroup_size != 16u) {
        pthread_mutex_unlock(&ctx->attn_mu);
        return -3;
    }
    if (kv_fmt == 1u && !caps.has_storage_8bit) {
        pthread_mutex_unlock(&ctx->attn_mu);
        return -4;
    }

    if (ga->ready) cix_gpu_attn_free_locked(ctx);
    ga->NH = NH; ga->NKV = NKV; ga->HD = HD;
    ga->max_ctx = max_ctx; ga->max_M = max_M;
    ga->kv_fmt = kv_fmt; ga->tile_len = tile_len;
    ga->max_tiles = (max_ctx + tile_len - 1u) / tile_len;

    TriPiVkError vk_err;
    const size_t q_bytes = (size_t)max_M * NH * HD * sizeof(float);
    const size_t part_slots = (size_t)max_M * NH * ga->max_tiles;
    if (v4_mk_vbuf(ctx, q_bytes,                      &ga->b_q,   &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, q_bytes,                      &ga->b_out, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, part_slots * sizeof(float),   &ga->b_pm,  &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, part_slots * sizeof(float),   &ga->b_pl,  &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, part_slots * HD * sizeof(float), &ga->b_po, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] attn buffer init failed: %s\n", vk_err.msg);
        cix_gpu_attn_free_locked(ctx);
        pthread_mutex_unlock(&ctx->attn_mu);
        return -1;
    }

    char spv_part[512], spv_merge[512];
    snprintf(spv_merge, sizeof(spv_merge), "%s/valhall_attn_merge.spv", spv_dir);

    if (kv_fmt == 0u) {
        size_t kv_bytes = (size_t)max_ctx * NKV * HD * 2u;
        if (v4_mk_vbuf(ctx, kv_bytes, &ga->b_k, &vk_err) != TRIPI_VK_OK ||
            v4_mk_vbuf(ctx, kv_bytes, &ga->b_v, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_gpu_v4] attn f16 kv buffer init failed: %s\n", vk_err.msg);
            cix_gpu_attn_free_locked(ctx);
            pthread_mutex_unlock(&ctx->attn_mu);
            return -1;
        }
        snprintf(spv_part, sizeof(spv_part), "%s/valhall_attn_partial_f16.spv", spv_dir);
        VBuf *pb[6] = { &ga->b_q, &ga->b_k, &ga->b_v, &ga->b_pm, &ga->b_pl, &ga->b_po };
        if (mk_vpipe(ctx, spv_part, 6, pb, sizeof(GAttnPartPC), &ga->p_part, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_gpu_v4] attn f16 pipeline init failed: %s\n", vk_err.msg);
            cix_gpu_attn_free_locked(ctx);
            pthread_mutex_unlock(&ctx->attn_mu);
            return -1;
        }
    } else {
        size_t q_sz = (size_t)max_ctx * NKV * HD;
        size_t s_sz = (size_t)max_ctx * NKV * (HD / 32u) * 2u;
        if (v4_mk_vbuf(ctx, q_sz, &ga->b_k,  &vk_err) != TRIPI_VK_OK ||
            v4_mk_vbuf(ctx, s_sz, &ga->b_ks, &vk_err) != TRIPI_VK_OK ||
            v4_mk_vbuf(ctx, q_sz, &ga->b_v,  &vk_err) != TRIPI_VK_OK ||
            v4_mk_vbuf(ctx, s_sz, &ga->b_vs, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_gpu_v4] attn q8 kv buffer init failed: %s\n", vk_err.msg);
            cix_gpu_attn_free_locked(ctx);
            pthread_mutex_unlock(&ctx->attn_mu);
            return -1;
        }
        snprintf(spv_part, sizeof(spv_part), "%s/valhall_attn_partial_q8.spv", spv_dir);
        VBuf *pb[8] = {
            &ga->b_q, &ga->b_k, &ga->b_ks, &ga->b_v, &ga->b_vs,
            &ga->b_pm, &ga->b_pl, &ga->b_po
        };
        if (mk_vpipe(ctx, spv_part, 8, pb, sizeof(GAttnPartPC), &ga->p_part, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_gpu_v4] attn q8 pipeline init failed: %s\n", vk_err.msg);
            cix_gpu_attn_free_locked(ctx);
            pthread_mutex_unlock(&ctx->attn_mu);
            return -1;
        }
    }
    VBuf *mb[4] = { &ga->b_pm, &ga->b_pl, &ga->b_po, &ga->b_out };
    if (mk_vpipe(ctx, spv_merge, 4, mb, sizeof(GAttnMergePC), &ga->p_merge, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] attn merge pipeline init failed: %s\n", vk_err.msg);
        cix_gpu_attn_free_locked(ctx);
        pthread_mutex_unlock(&ctx->attn_mu);
        return -1;
    }

    if (tripi_vk_ctx_alloc_cmd_buf(ctx->vk, &ga->cb, &vk_err) != TRIPI_VK_OK) {
        cix_vk_log(vk_err.code, (VkResult)vk_err.vk_result, "vkAllocateCommandBuffers(attn)", __LINE__);
        cix_gpu_attn_free_locked(ctx);
        pthread_mutex_unlock(&ctx->attn_mu);
        return -1;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkResult vr = vkCreateFence(ctx->vkh.dev, &fci, NULL, &ga->fence);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateFence(attn)", __LINE__);
        cix_gpu_attn_free_locked(ctx);
        pthread_mutex_unlock(&ctx->attn_mu);
        return -1;
    }
    ga->ready = 1;
    pthread_mutex_unlock(&ctx->attn_mu);
    return 0;
}

int tripi_gpu_attn_init(
    const char *spv_dir, uint32_t NH, uint32_t NKV, uint32_t HD,
    uint32_t max_ctx, uint32_t max_M, uint32_t kv_fmt, uint32_t tile_len
) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    return ctx ? cix_gpu_attn_init(ctx, spv_dir, NH, NKV, HD, max_ctx, max_M, kv_fmt, tile_len) : -1;
}

static int cix_gpu_attn_write_kv(TriPiCixCtx *ctx, uint32_t pos, const float *k_f32, const float *v_f32) {
    if (!ctx || !k_f32 || !v_f32) return -1;
    TriPiGpuAttnState *ga = &ctx->gpu_attn;
    pthread_mutex_lock(&ctx->attn_mu);
    if (!ga->ready || pos >= ga->max_ctx) {
        pthread_mutex_unlock(&ctx->attn_mu);
        return -1;
    }
    const uint32_t NKV = ga->NKV, HD = ga->HD;
    const uint32_t elems = NKV * HD;
    if (ga->kv_fmt == 0u) {
        __fp16 *kd = ((__fp16 *)ga->b_k.map) + (size_t)pos * elems;
        __fp16 *vd = ((__fp16 *)ga->b_v.map) + (size_t)pos * elems;
        for (uint32_t i = 0; i < elems; i++) {
            kd[i] = (__fp16)k_f32[i];
            vd[i] = (__fp16)v_f32[i];
        }
    } else {
        const uint32_t nb_h = HD / 32u;
        int8_t *kq = ((int8_t *)ga->b_k.map) + (size_t)pos * elems;
        __fp16 *ks = ((__fp16 *)ga->b_ks.map) + (size_t)pos * NKV * nb_h;
        int8_t *vq = ((int8_t *)ga->b_v.map) + (size_t)pos * elems;
        __fp16 *vs = ((__fp16 *)ga->b_vs.map) + (size_t)pos * NKV * nb_h;
        for (uint32_t h = 0; h < NKV; h++) {
            for (uint32_t b = 0; b < nb_h; b++) {
                const float *xk = k_f32 + (size_t)(h * HD + b * 32u);
                const float *xv = v_f32 + (size_t)(h * HD + b * 32u);
                float mk = 0.0f, mv = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float ak = fabsf(xk[i]), av = fabsf(xv[i]);
                    if (ak > mk) mk = ak;
                    if (av > mv) mv = av;
                }
                float dk = mk / 127.0f, dv = mv / 127.0f;
                float ik = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
                float iv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
                ks[h * nb_h + b] = (__fp16)dk;
                vs[h * nb_h + b] = (__fp16)dv;
                int8_t *dkq = kq + (size_t)(h * HD + b * 32u);
                int8_t *dvq = vq + (size_t)(h * HD + b * 32u);
                for (int i = 0; i < 32; i++) {
                    int qk = (int)lrintf(xk[i] * ik);
                    int qv = (int)lrintf(xv[i] * iv);
                    if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
                    if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
                    dkq[i] = (int8_t)qk;
                    dvq[i] = (int8_t)qv;
                }
            }
        }
    }
    pthread_mutex_unlock(&ctx->attn_mu);
    return 0;
}

int tripi_gpu_attn_write_kv(uint32_t pos, const float *k_f32, const float *v_f32) {
    return cix_gpu_attn_write_kv(cix_default_ctx_peek(), pos, k_f32, v_f32);
}

static int cix_gpu_attn_run(
    TriPiCixCtx *ctx,
    const float *q_all, uint32_t M, uint32_t pos0,
    uint32_t first_head, uint32_t head_count,
    float scale, float *out_all, double *out_ms
) {
    if (!ctx || !q_all || !out_all || M == 0) return -1;
    TriPiGpuAttnState *ga = &ctx->gpu_attn;
    pthread_mutex_lock(&ctx->attn_mu);
    if (!ga->ready || __atomic_load_n(&ga->faulted, __ATOMIC_ACQUIRE) ||
        tripi_vk_ctx_is_faulted(ctx->vk) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u) ||
        M > ga->max_M) {
        pthread_mutex_unlock(&ctx->attn_mu);
        return -1;
    }
    if (first_head + head_count > ga->NH || pos0 + M > ga->max_ctx) {
        pthread_mutex_unlock(&ctx->attn_mu);
        return -1;
    }
    const uint32_t qpos_max = pos0 + M - 1u;
    const uint32_t n_tiles = (qpos_max + 1u + ga->tile_len - 1u) / ga->tile_len;
    if (n_tiles > ga->max_tiles) {
        pthread_mutex_unlock(&ctx->attn_mu);
        return -1;
    }

    double t0 = now_s() * 1e3;
    const size_t q_bytes = (size_t)M * ga->NH * ga->HD * sizeof(float);
    memcpy(ga->b_q.map, q_all, q_bytes);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    tripi_vk_ctx_lock_queue(ctx->vk);
    if (vkResetCommandBuffer(ga->cb, 0) != VK_SUCCESS ||
        vkBeginCommandBuffer(ga->cb, &bi) != VK_SUCCESS) {
        tripi_vk_ctx_unlock_queue(ctx->vk);
        __atomic_store_n(&ga->faulted, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&ctx->attn_mu);
        cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, 0,
                                 "vkBeginCommandBuffer(attn) error");
        return -2;
    }

    GAttnPartPC ppc = { ga->NH, ga->NKV, ga->HD, M, pos0, ga->tile_len, n_tiles, first_head, scale };
    vkCmdBindPipeline(ga->cb, VK_PIPELINE_BIND_POINT_COMPUTE, ga->p_part.pipe);
    vkCmdBindDescriptorSets(ga->cb, VK_PIPELINE_BIND_POINT_COMPUTE, ga->p_part.pl, 0, 1, &ga->p_part.ds, 0, NULL);
    vkCmdPushConstants(ga->cb, ga->p_part.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
    vkCmdDispatch(ga->cb, n_tiles, head_count, M);

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };
    vkCmdPipelineBarrier(ga->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GAttnMergePC mpc = { ga->NH, ga->HD, M, n_tiles, first_head, head_count };
    vkCmdBindPipeline(ga->cb, VK_PIPELINE_BIND_POINT_COMPUTE, ga->p_merge.pipe);
    vkCmdBindDescriptorSets(ga->cb, VK_PIPELINE_BIND_POINT_COMPUTE, ga->p_merge.pl, 0, 1, &ga->p_merge.ds, 0, NULL);
    vkCmdPushConstants(ga->cb, ga->p_merge.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
    vkCmdDispatch(ga->cb, head_count, M, 1);

    VkResult end_vr = vkEndCommandBuffer(ga->cb);
    tripi_vk_ctx_unlock_queue(ctx->vk);
    if (end_vr != VK_SUCCESS) {
        __atomic_store_n(&ga->faulted, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&ctx->attn_mu);
        cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO,
                                 (int32_t)end_vr, "vkEndCommandBuffer(attn) error");
        return -2;
    }
    TriPiVkError werr;
    if (tripi_vk_ctx_submit_async_native(ctx->vk, ga->cb, ga->fence,
                                         CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, &werr) != TRIPI_VK_OK ||
        tripi_vk_ctx_wait_fence_native(ctx->vk, ga->fence, 5000000000ULL, false,
                                       CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, &werr) != TRIPI_VK_OK) {
        __atomic_store_n(&ga->faulted, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&ctx->attn_mu);
        return -2;
    }

    // Copy only the computed head slice [first_head .. first_head + head_count) so CPU heads stay intact!
    const float *src_all = (const float *)ga->b_out.map;
    for (uint32_t m = 0; m < M; m++) {
        size_t off = ((size_t)m * ga->NH + first_head) * ga->HD;
        memcpy(out_all + off, src_all + off, (size_t)head_count * ga->HD * sizeof(float));
    }
    pthread_mutex_unlock(&ctx->attn_mu);
    if (out_ms) *out_ms = now_s() * 1e3 - t0;
    return 0;
}

int tripi_gpu_attn_run(
    const float *q_all, uint32_t M, uint32_t pos0,
    uint32_t first_head, uint32_t head_count,
    float scale, float *out_all, double *out_ms
) {
    return cix_gpu_attn_run(cix_default_ctx_peek(), q_all, M, pos0, first_head, head_count, scale, out_all, out_ms);
}

// =========================================================================
// Phase 9 Experiment B/C: Valhall Shared-Expert / Dense FFN Offload
// =========================================================================
typedef struct { uint32_t N, K, M; } GShGuPC;
typedef struct { uint32_t FF, M; } GShSwPC;
typedef struct { uint32_t H, FF, M, use_scale; } GShDnPC;

static inline float v4_f16_to_f32_exact(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x3FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            /* Subnormal FP16 -> exact normal FP32 (never flushed to zero) */
            float f = ldexpf((float)mant, -24);
            return sign ? -f : f;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static void v4_repack_q8_coalesced_f32s(
    const int8_t *wq_in, const float *ws_in, uint32_t N, uint32_t K,
    int8_t *wq_out, float *ws_out
) {
    const uint32_t n_v4 = K / 16u;
    const uint32_t n_blk = K / 32u;
    for (uint32_t r = 0; r < N; r++) {
        for (uint32_t vi = 0; vi < n_v4; vi++) {
            memcpy(wq_out + ((size_t)vi * N + r) * 16u, wq_in + (size_t)r * K + (size_t)vi * 16u, 16u);
        }
        for (uint32_t b = 0; b < n_blk; b++) {
            ws_out[(size_t)b * N + r] = ws_in[(size_t)r * n_blk + b];
        }
    }
}

static void v4_repack_q8_coalesced_f16_to_f32s(
    const int8_t *wq_in, const uint16_t *ws_in, uint32_t N, uint32_t K,
    int8_t *wq_out, float *ws_out
) {
    const uint32_t n_v4 = K / 16u;
    const uint32_t n_blk = K / 32u;
    for (uint32_t r = 0; r < N; r++) {
        for (uint32_t vi = 0; vi < n_v4; vi++) {
            memcpy(wq_out + ((size_t)vi * N + r) * 16u, wq_in + (size_t)r * K + (size_t)vi * 16u, 16u);
        }
        for (uint32_t b = 0; b < n_blk; b++) {
            ws_out[(size_t)b * N + r] = v4_f16_to_f32_exact(ws_in[(size_t)r * n_blk + b]);
        }
    }
}

static void cix_gpu_shared_free_locked(TriPiCixCtx *ctx) {
    if (!ctx) return;
    TriPiGpuSharedState *gs = &ctx->gpu_sh;
    if (__atomic_load_n(&gs->faulted, __ATOMIC_ACQUIRE) || tripi_vk_ctx_is_faulted(ctx->vk)) {
        gs->ready = 0;
        return;
    }
    if (ctx->vk_ready && ctx->vkh.dev) {
        if (gs->ready) {
            tripi_vk_ctx_lock_queue(ctx->vk);
            vkDeviceWaitIdle(ctx->vkh.dev);
            tripi_vk_ctx_unlock_queue(ctx->vk);
        }
        tripi_vk_ctx_free_cmd_buf(ctx->vk, &gs->cb);
        if (gs->fence) vkDestroyFence(ctx->vkh.dev, gs->fence, NULL);
        v4_free_vpipe(ctx, &gs->p_gu);
        v4_free_vpipe(ctx, &gs->p_sw);
        v4_free_vpipe(ctx, &gs->p_dn);
        v4_free_vbuf(ctx, &gs->b_wgq); v4_free_vbuf(ctx, &gs->b_wgs);
        v4_free_vbuf(ctx, &gs->b_wuq); v4_free_vbuf(ctx, &gs->b_wus);
        v4_free_vbuf(ctx, &gs->b_wdq); v4_free_vbuf(ctx, &gs->b_wds);
        v4_free_vbuf(ctx, &gs->b_xq);  v4_free_vbuf(ctx, &gs->b_xs);
        v4_free_vbuf(ctx, &gs->b_og);  v4_free_vbuf(ctx, &gs->b_ou);
        v4_free_vbuf(ctx, &gs->b_mq);  v4_free_vbuf(ctx, &gs->b_ms);
        v4_free_vbuf(ctx, &gs->b_rscale); v4_free_vbuf(ctx, &gs->b_out);
    }
    memset(gs, 0, sizeof(*gs));
}

static void cix_gpu_shared_free(TriPiCixCtx *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->sh_mu);
    cix_gpu_shared_free_locked(ctx);
    pthread_mutex_unlock(&ctx->sh_mu);
}

void tripi_gpu_shared_free(void) {
    cix_gpu_shared_free(cix_default_ctx_peek());
}

static int v4_gpu_shared_init_impl(
    TriPiCixCtx *ctx,
    const char *spv_dir, uint32_t H, uint32_t FF, uint32_t max_M,
    const int8_t *wg_q, const void *wg_s,
    const int8_t *wu_q, const void *wu_s,
    const int8_t *wd_q, const void *wd_s,
    int scales_are_f32
) {
    if (!ctx || !spv_dir || H == 0 || FF == 0 || (H % 32u) != 0 || (FF % 32u) != 0 || max_M == 0) return -1;
    if (!wg_q || !wg_s || !wu_q || !wu_s || !wd_q || !wd_s) return -1;
    TriPiGpuSharedState *gs = &ctx->gpu_sh;
    pthread_mutex_lock(&ctx->sh_mu);
    if (__atomic_load_n(&gs->faulted, __ATOMIC_ACQUIRE) ||
        tripi_vk_ctx_is_faulted(ctx->vk) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u)) {
        pthread_mutex_unlock(&ctx->sh_mu);
        return -4;
    }
    if (ensure_vk_init(ctx) != 0) {
        pthread_mutex_unlock(&ctx->sh_mu);
        return -2;
    }

    TriPiGpuCaps caps;
    if (tripi_cix_ctx_gpu_query_caps(ctx, &caps) != 0 || caps.subgroup_size != 16u || !caps.has_dot_product) {
        pthread_mutex_unlock(&ctx->sh_mu);
        return -3;
    }

    if (gs->ready) cix_gpu_shared_free_locked(ctx);
    gs->H = H; gs->FF = FF; gs->max_M = max_M;

    TriPiVkError vk_err;
    if (v4_mk_vbuf(ctx, (size_t)FF * H,                      &gs->b_wgq, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)FF * (H / 32u) * sizeof(float), &gs->b_wgs, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)FF * H,                      &gs->b_wuq, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)FF * (H / 32u) * sizeof(float), &gs->b_wus, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)H * FF,                      &gs->b_wdq, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)H * (FF / 32u) * sizeof(float), &gs->b_wds, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] shared weight buffer init failed: %s\n", vk_err.msg);
        cix_gpu_shared_free_locked(ctx);
        pthread_mutex_unlock(&ctx->sh_mu);
        return -1;
    }

    if (scales_are_f32) {
        v4_repack_q8_coalesced_f32s(wg_q, (const float *)wg_s, FF, H,  (int8_t *)gs->b_wgq.map, (float *)gs->b_wgs.map);
        v4_repack_q8_coalesced_f32s(wu_q, (const float *)wu_s, FF, H,  (int8_t *)gs->b_wuq.map, (float *)gs->b_wus.map);
        v4_repack_q8_coalesced_f32s(wd_q, (const float *)wd_s, H,  FF, (int8_t *)gs->b_wdq.map, (float *)gs->b_wds.map);
    } else {
        v4_repack_q8_coalesced_f16_to_f32s(wg_q, (const uint16_t *)wg_s, FF, H,  (int8_t *)gs->b_wgq.map, (float *)gs->b_wgs.map);
        v4_repack_q8_coalesced_f16_to_f32s(wu_q, (const uint16_t *)wu_s, FF, H,  (int8_t *)gs->b_wuq.map, (float *)gs->b_wus.map);
        v4_repack_q8_coalesced_f16_to_f32s(wd_q, (const uint16_t *)wd_s, H,  FF, (int8_t *)gs->b_wdq.map, (float *)gs->b_wds.map);
    }

    if (v4_mk_vbuf(ctx, (size_t)max_M * H,                         &gs->b_xq,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * (H / 32u) * sizeof(float), &gs->b_xs,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * FF * sizeof(float),        &gs->b_og,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * FF * sizeof(float),        &gs->b_ou,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * FF,                        &gs->b_mq,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * (FF / 32u) * sizeof(float),&gs->b_ms,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * sizeof(float),             &gs->b_rscale, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * H * sizeof(float),         &gs->b_out,    &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] shared act buffer init failed: %s\n", vk_err.msg);
        cix_gpu_shared_free_locked(ctx);
        pthread_mutex_unlock(&ctx->sh_mu);
        return -1;
    }

    char s_gu[512], s_sw[512], s_dn[512];
    snprintf(s_gu, sizeof(s_gu), "%s/valhall_shared_gu.spv", spv_dir);
    snprintf(s_sw, sizeof(s_sw), "%s/valhall_shared_swiglu.spv", spv_dir);
    snprintf(s_dn, sizeof(s_dn), "%s/valhall_shared_dn.spv", spv_dir);

    VBuf *bgu[8] = { &gs->b_wgq, &gs->b_wgs, &gs->b_wuq, &gs->b_wus, &gs->b_xq, &gs->b_xs, &gs->b_og, &gs->b_ou };
    VBuf *bsw[4] = { &gs->b_og, &gs->b_ou, &gs->b_mq, &gs->b_ms };
    VBuf *bdn[6] = { &gs->b_wdq, &gs->b_wds, &gs->b_mq, &gs->b_ms, &gs->b_rscale, &gs->b_out };
    if (mk_vpipe(ctx, s_gu, 8, bgu, sizeof(GShGuPC), &gs->p_gu, &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(ctx, s_sw, 4, bsw, sizeof(GShSwPC), &gs->p_sw, &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(ctx, s_dn, 6, bdn, sizeof(GShDnPC), &gs->p_dn, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] shared pipeline init failed: %s\n", vk_err.msg);
        cix_gpu_shared_free_locked(ctx);
        pthread_mutex_unlock(&ctx->sh_mu);
        return -1;
    }

    if (tripi_vk_ctx_alloc_cmd_buf(ctx->vk, &gs->cb, &vk_err) != TRIPI_VK_OK) {
        cix_vk_log(vk_err.code, (VkResult)vk_err.vk_result, "vkAllocateCommandBuffers(shared)", __LINE__);
        cix_gpu_shared_free_locked(ctx);
        pthread_mutex_unlock(&ctx->sh_mu);
        return -1;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkResult vr = vkCreateFence(ctx->vkh.dev, &fci, NULL, &gs->fence);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateFence(shared)", __LINE__);
        cix_gpu_shared_free_locked(ctx);
        pthread_mutex_unlock(&ctx->sh_mu);
        return -1;
    }
    gs->ready = 1;
    pthread_mutex_unlock(&ctx->sh_mu);
    return 0;
}

int tripi_gpu_shared_init(
    const char *spv_dir, uint32_t H, uint32_t FF, uint32_t max_M,
    const int8_t *wg_q, const uint16_t *wg_s,
    const int8_t *wu_q, const uint16_t *wu_s,
    const int8_t *wd_q, const uint16_t *wd_s
) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    return ctx ? v4_gpu_shared_init_impl(ctx, spv_dir, H, FF, max_M, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, 0) : -1;
}

int tripi_gpu_shared_init_f32s(
    const char *spv_dir, uint32_t H, uint32_t FF, uint32_t max_M,
    const int8_t *wg_q, const float *wg_s,
    const int8_t *wu_q, const float *wu_s,
    const int8_t *wd_q, const float *wd_s
) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    return ctx ? v4_gpu_shared_init_impl(ctx, spv_dir, H, FF, max_M, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, 1) : -1;
}

static int cix_gpu_shared_run(
    TriPiCixCtx *ctx,
    const float *x_in, const float *row_scale_opt, uint32_t M,
    float *out_y, double *out_ms
) {
    if (!ctx || !x_in || !out_y || M == 0) return -1;
    TriPiGpuSharedState *gs = &ctx->gpu_sh;
    pthread_mutex_lock(&ctx->sh_mu);
    if (!gs->ready || M > gs->max_M) {
        pthread_mutex_unlock(&ctx->sh_mu);
        return -1;
    }
    if (__atomic_load_n(&gs->faulted, __ATOMIC_ACQUIRE) ||
        tripi_vk_ctx_is_faulted(ctx->vk) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u)) {
        pthread_mutex_unlock(&ctx->sh_mu);
        return -2;
    }
    double t0 = now_s() * 1e3;
    const uint32_t H = gs->H, FF = gs->FF, nb_H = H / 32u;

    int8_t *xq = (int8_t *)gs->b_xq.map;
    float  *xs = (float  *)gs->b_xs.map;
    for (uint32_t m = 0; m < M; m++) {
        const float *xm = x_in + (size_t)m * H;
        for (uint32_t b = 0; b < nb_H; b++) {
            const float *xb = xm + (size_t)b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) { float ax = fabsf(xb[i]); if (ax > amax) amax = ax; }
            float d = amax / 127.0f;
            float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;
            xs[(size_t)m * nb_H + b] = d;
            int8_t *dq = xq + (size_t)m * H + (size_t)b * 32u;
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(xb[i] * id);
                if (q > 127) q = 127; else if (q < -127) q = -127;
                dq[i] = (int8_t)q;
            }
        }
    }
    if (row_scale_opt) memcpy(gs->b_rscale.map, row_scale_opt, (size_t)M * sizeof(float));

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    tripi_vk_ctx_lock_queue(ctx->vk);
    if (vkResetCommandBuffer(gs->cb, 0) != VK_SUCCESS ||
        vkBeginCommandBuffer(gs->cb, &bi) != VK_SUCCESS) {
        tripi_vk_ctx_unlock_queue(ctx->vk);
        __atomic_store_n(&gs->faulted, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&ctx->sh_mu);
        cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, 0,
                                 "vkBeginCommandBuffer(shared) error");
        return -2;
    }

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };

    GShGuPC gpc = { FF, H, M };
    vkCmdBindPipeline(gs->cb, VK_PIPELINE_BIND_POINT_COMPUTE, gs->p_gu.pipe);
    vkCmdBindDescriptorSets(gs->cb, VK_PIPELINE_BIND_POINT_COMPUTE, gs->p_gu.pl, 0, 1, &gs->p_gu.ds, 0, NULL);
    vkCmdPushConstants(gs->cb, gs->p_gu.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gpc), &gpc);
    vkCmdDispatch(gs->cb, (FF + 15u) / 16u, (M + 7u) / 8u, 1);

    vkCmdPipelineBarrier(gs->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GShSwPC spc = { FF, M };
    vkCmdBindPipeline(gs->cb, VK_PIPELINE_BIND_POINT_COMPUTE, gs->p_sw.pipe);
    vkCmdBindDescriptorSets(gs->cb, VK_PIPELINE_BIND_POINT_COMPUTE, gs->p_sw.pl, 0, 1, &gs->p_sw.ds, 0, NULL);
    vkCmdPushConstants(gs->cb, gs->p_sw.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
    vkCmdDispatch(gs->cb, FF / 32u, M, 1);

    vkCmdPipelineBarrier(gs->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GShDnPC dpc = { H, FF, M, row_scale_opt ? 1u : 0u };
    vkCmdBindPipeline(gs->cb, VK_PIPELINE_BIND_POINT_COMPUTE, gs->p_dn.pipe);
    vkCmdBindDescriptorSets(gs->cb, VK_PIPELINE_BIND_POINT_COMPUTE, gs->p_dn.pl, 0, 1, &gs->p_dn.ds, 0, NULL);
    vkCmdPushConstants(gs->cb, gs->p_dn.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
    vkCmdDispatch(gs->cb, (H + 15u) / 16u, (M + 7u) / 8u, 1);

    VkResult end_vr = vkEndCommandBuffer(gs->cb);
    tripi_vk_ctx_unlock_queue(ctx->vk);
    if (end_vr != VK_SUCCESS) {
        __atomic_store_n(&gs->faulted, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&ctx->sh_mu);
        cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO,
                                 (int32_t)end_vr, "vkEndCommandBuffer(shared) error");
        return -2;
    }
    TriPiVkError werr;
    if (tripi_vk_ctx_submit_async_native(ctx->vk, gs->cb, gs->fence,
                                         CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, &werr) != TRIPI_VK_OK ||
        tripi_vk_ctx_wait_fence_native(ctx->vk, gs->fence, 5000000000ULL, false,
                                       CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, &werr) != TRIPI_VK_OK) {
        __atomic_store_n(&gs->faulted, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&ctx->sh_mu);
        return -2;
    }

    memcpy(out_y, gs->b_out.map, (size_t)M * H * sizeof(float));
    pthread_mutex_unlock(&ctx->sh_mu);
    if (out_ms) *out_ms = now_s() * 1e3 - t0;
    return 0;
}

int tripi_gpu_shared_run(
    const float *x_in, const float *row_scale_opt, uint32_t M,
    float *out_y, double *out_ms
) {
    return cix_gpu_shared_run(cix_default_ctx_peek(), x_in, row_scale_opt, M, out_y, out_ms);
}

// =========================================================================
// Multi-Layer Async Mali-G720 Shared-Expert Bank (Qwen4 / Qwen3.5 Overlap)
// =========================================================================
static inline size_t v4_align256(size_t n) { return (n + 255u) & ~(size_t)255u; }

static inline TriPiVkStatus v4_mk_vpipe_only(TriPiCixCtx *ctx, const char *spv_path,
                                             int n_bind, uint32_t pc_bytes,
                                             VPipe *out, TriPiVkError *err) {
    /* Pass bindings = NULL so TriPiVkCommon skips ctx->dpool allocation; G_SHB uses its own dpool. */
    return mk_vpipe(ctx, spv_path, n_bind, NULL, pc_bytes, out, err);
}

static void v4_gpu_shared_bank_destroy_locked(TriPiCixCtx *ctx) {
    TriPiGpuSharedBankState *shb = &ctx->gpu_shb;
    if (ctx->vk_ready && ctx->vkh.dev) {
        tripi_vk_ctx_free_cmd_buf(ctx->vk, &shb->cb);
        if (shb->fence) {
            vkDestroyFence(ctx->vkh.dev, shb->fence, NULL);
            shb->fence = VK_NULL_HANDLE;
        }
        if (shb->dpool) {
            vkDestroyDescriptorPool(ctx->vkh.dev, shb->dpool, NULL);
            shb->dpool = VK_NULL_HANDLE;
        }
        shb->p_gu.ds = VK_NULL_HANDLE; shb->p_gu.vk.handle_ds = NULL;
        shb->p_sw.ds = VK_NULL_HANDLE; shb->p_sw.vk.handle_ds = NULL;
        shb->p_dn.ds = VK_NULL_HANDLE; shb->p_dn.vk.handle_ds = NULL;
        v4_free_vpipe(ctx, &shb->p_gu);
        v4_free_vpipe(ctx, &shb->p_sw);
        v4_free_vpipe(ctx, &shb->p_dn);
        v4_free_vbuf(ctx, &shb->b_wgq); v4_free_vbuf(ctx, &shb->b_wgs);
        v4_free_vbuf(ctx, &shb->b_wuq); v4_free_vbuf(ctx, &shb->b_wus);
        v4_free_vbuf(ctx, &shb->b_wdq); v4_free_vbuf(ctx, &shb->b_wds);
        v4_free_vbuf(ctx, &shb->b_xq);  v4_free_vbuf(ctx, &shb->b_xs);
        v4_free_vbuf(ctx, &shb->b_og);  v4_free_vbuf(ctx, &shb->b_ou);
        v4_free_vbuf(ctx, &shb->b_mq);  v4_free_vbuf(ctx, &shb->b_ms);
        v4_free_vbuf(ctx, &shb->b_rscale); v4_free_vbuf(ctx, &shb->b_out);
    }
    for (uint32_t l = 0; l < G_SHB_MAX_LAYERS; l++) {
        free(shb->gate_inp[l]);
    }
    memset(shb, 0, sizeof(*shb));
}

static void v4_gpu_shared_bank_free_locked(TriPiCixCtx *ctx) {
    TriPiGpuSharedBankState *shb = &ctx->gpu_shb;
    if (!shb->ready) return;
    if (ctx->vk_ready && ctx->vkh.dev) {
        if (shb->in_flight && shb->fence) {
            VkResult wr = vkWaitForFences(ctx->vkh.dev, 1, &shb->fence, VK_TRUE, 5000000000ULL);
            if (wr != VK_SUCCESS) {
                /* Fence timed out or failed: GPU work may still reference buffers.
                 * Quarantine permanently instead of freeing in-flight GPU memory! */
                shb->faulted = 1;
                shb->ready = 0;
                shb->owner_token = 0;
                cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO,
                                         (int32_t)wr, "vkWaitForFences(shb_free) timeout/error");
                return;
            }
            shb->in_flight = 0;
        }
        if (shb->faulted || tripi_vk_ctx_is_faulted(ctx->vk)) {
            shb->faulted = 1;
            shb->ready = 0;
            shb->owner_token = 0;
            return;
        }
        tripi_vk_ctx_lock_queue(ctx->vk);
        vkDeviceWaitIdle(ctx->vkh.dev);
        tripi_vk_ctx_unlock_queue(ctx->vk);
    }
    v4_gpu_shared_bank_destroy_locked(ctx);
}

static int tripi_gpu_shared_bank_begin_shutdown(TriPiCixCtx *ctx) {
    if (!ctx) return 0;
    pthread_mutex_lock(&ctx->shb_mu);
    if (ctx->gpu_shb.owner_token != 0ULL) {
        ctx->vk_shutdown_deferred = 1;
        pthread_mutex_unlock(&ctx->shb_mu);
        return 1; /* Defer teardown until active owner releases shared bank */
    }
    if (ctx->vk_shutting_down) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return 1; /* Teardown already in progress on another thread */
    }
    ctx->vk_shutting_down = 1;
    if (ctx->gpu_shb.ready) {
        v4_gpu_shared_bank_free_locked(ctx);
    }
    pthread_mutex_unlock(&ctx->shb_mu);
    return 0;
}

static void tripi_gpu_shared_bank_end_shutdown(TriPiCixCtx *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->shb_mu);
    ctx->vk_shutting_down = 0;
    pthread_mutex_unlock(&ctx->shb_mu);
}

uint64_t tripi_gpu_shared_bank_owner(void) {
    pthread_mutex_lock(&g_default_cix_mu);
    TriPiCixCtx *ctx = g_default_cix;
    if (!ctx) {
        pthread_mutex_unlock(&g_default_cix_mu);
        return 0ULL;
    }
    pthread_mutex_lock(&ctx->shb_mu);
    pthread_mutex_unlock(&g_default_cix_mu);
    uint64_t tok = ctx->gpu_shb.owner_token;
    pthread_mutex_unlock(&ctx->shb_mu);
    return tok;
}

uint64_t tripi_gpu_shared_bank_claim_owner(void) {
    pthread_mutex_lock(&g_default_cix_mu);
    TriPiCixCtx *ctx = g_default_cix;
    if (!ctx) {
        pthread_mutex_unlock(&g_default_cix_mu);
        return 0ULL;
    }
    pthread_mutex_lock(&ctx->shb_mu);
    pthread_mutex_unlock(&g_default_cix_mu);
    if (!ctx->gpu_shb.ready || ctx->gpu_shb.owner_token != 0ULL || ctx->vk_shutting_down) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return 0ULL;
    }
    uint64_t tok = atomic_fetch_add_explicit(&g_shb_next_owner, 1ULL, memory_order_relaxed) + 1ULL;
    if (tok == 0ULL) tok = atomic_fetch_add_explicit(&g_shb_next_owner, 1ULL, memory_order_relaxed) + 1ULL;
    ctx->gpu_shb.owner_token = tok;
    pthread_mutex_unlock(&ctx->shb_mu);
    return tok;
}

void tripi_cix_ctx_gpu_shared_bank_free_owned(TriPiCixCtx *ctx, uint64_t owner_token) {
    if (!ctx) return;
    int run_deferred = 0;
    pthread_mutex_lock(&ctx->shb_mu);
    if (owner_token == 0 || !ctx->gpu_shb.ready || owner_token != ctx->gpu_shb.owner_token) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return;
    }
    v4_gpu_shared_bank_free_locked(ctx);
    if (ctx->vk_shutdown_deferred) {
        ctx->vk_shutdown_deferred = 0;
        run_deferred = 1;
    }
    pthread_mutex_unlock(&ctx->shb_mu);
    if (run_deferred && cix_default_ctx_peek() == ctx) {
        tripi_shutdown();
    }
}

void tripi_gpu_shared_bank_free_owned(uint64_t owner_token) {
    int run_deferred = 0;
    pthread_mutex_lock(&g_default_cix_mu);
    TriPiCixCtx *ctx = g_default_cix;
    if (!ctx) {
        pthread_mutex_unlock(&g_default_cix_mu);
        return;
    }
    pthread_mutex_lock(&ctx->shb_mu);
    pthread_mutex_unlock(&g_default_cix_mu);
    if (owner_token == 0 || !ctx->gpu_shb.ready || owner_token != ctx->gpu_shb.owner_token) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return;
    }
    v4_gpu_shared_bank_free_locked(ctx);
    if (ctx->vk_shutdown_deferred) {
        ctx->vk_shutdown_deferred = 0;
        run_deferred = 1;
    }
    pthread_mutex_unlock(&ctx->shb_mu);
    /* P0-2: Run deferred global CIX/Vulkan shutdown once the active owner releases G_SHB. */
    if (run_deferred) {
        tripi_shutdown();
    }
}

static void cix_gpu_shared_bank_free(TriPiCixCtx *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->shb_mu);
    /* Refuse to tear down an active engine's shared-expert bank from global CIX shutdown! */
    if (!ctx->gpu_shb.ready || ctx->gpu_shb.owner_token != 0ULL) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return;
    }
    v4_gpu_shared_bank_free_locked(ctx);
    pthread_mutex_unlock(&ctx->shb_mu);
}

void tripi_gpu_shared_bank_free(void) {
    pthread_mutex_lock(&g_default_cix_mu);
    TriPiCixCtx *ctx = g_default_cix;
    if (!ctx) {
        pthread_mutex_unlock(&g_default_cix_mu);
        return;
    }
    pthread_mutex_lock(&ctx->shb_mu);
    pthread_mutex_unlock(&g_default_cix_mu);
    if (!ctx->gpu_shb.ready || ctx->gpu_shb.owner_token != 0ULL) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return;
    }
    v4_gpu_shared_bank_free_locked(ctx);
    pthread_mutex_unlock(&ctx->shb_mu);
}

static int v4_gpu_shared_bank_init_impl(
    TriPiCixCtx *ctx,
    const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M,
    int claim_owner, uint64_t *out_token
) {
    if (out_token) *out_token = 0ULL;
    if (!ctx || !spv_dir || n_layers == 0 || n_layers > G_SHB_MAX_LAYERS) return -1;
    if (H == 0 || FF == 0 || (H % 32u) != 0 || (FF % 32u) != 0 || max_M == 0) return -1;
    if (claim_owner && !out_token) return -1;

    TriPiGpuSharedBankState *shb = &ctx->gpu_shb;
    pthread_mutex_lock(&ctx->shb_mu);
    if (shb->faulted || tripi_vk_ctx_is_faulted(ctx->vk)) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return -4; /* Quarantined after prior GPU timeout/fault */
    }
    /* P0-2 / P0-3: Check shutting-down and live-bank state under shb_mu BEFORE ensure_vk_init(). */
    if (shb->ready || shb->owner_token != 0ULL || ctx->vk_shutting_down) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return -5;
    }
    if (ensure_vk_init(ctx) != 0) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return -2;
    }

    TriPiGpuCaps caps;
    if (tripi_cix_ctx_gpu_query_caps(ctx, &caps) != 0 || caps.subgroup_size != 16u || !caps.has_dot_product) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return -3;
    }
    shb->n_layers = n_layers; shb->H = H; shb->FF = FF; shb->max_M = max_M;

    const size_t sz_wq_gu = (size_t)FF * H;
    const size_t sz_ws_gu = (size_t)FF * (H / 32u) * sizeof(float);
    const size_t sz_wq_dn = (size_t)H * FF;
    const size_t sz_ws_dn = (size_t)H * (FF / 32u) * sizeof(float);
    shb->str_wq_gu = v4_align256(sz_wq_gu);
    shb->str_ws_gu = v4_align256(sz_ws_gu);
    shb->str_wq_dn = v4_align256(sz_wq_dn);
    shb->str_ws_dn = v4_align256(sz_ws_dn);

    TriPiVkError vk_err;
    if (v4_mk_vbuf(ctx, shb->str_wq_gu * n_layers,               &shb->b_wgq,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, shb->str_ws_gu * n_layers,               &shb->b_wgs,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, shb->str_wq_gu * n_layers,               &shb->b_wuq,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, shb->str_ws_gu * n_layers,               &shb->b_wus,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, shb->str_wq_dn * n_layers,               &shb->b_wdq,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, shb->str_ws_dn * n_layers,               &shb->b_wds,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * H,                       &shb->b_xq,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * (H / 32u) * sizeof(float),&shb->b_xs,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * FF * sizeof(float),      &shb->b_og,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * FF * sizeof(float),      &shb->b_ou,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * FF,                      &shb->b_mq,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * (FF / 32u) * sizeof(float),&shb->b_ms,   &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * sizeof(float),           &shb->b_rscale, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, (size_t)max_M * H * sizeof(float),       &shb->b_out,    &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] shared bank buffer init failed: %s\n", vk_err.msg);
        goto init_fail;
    }

    char s_gu[512], s_sw[512], s_dn[512];
    snprintf(s_gu, sizeof(s_gu), "%s/valhall_shared_gu.spv", spv_dir);
    snprintf(s_sw, sizeof(s_sw), "%s/valhall_shared_swiglu.spv", spv_dir);
    snprintf(s_dn, sizeof(s_dn), "%s/valhall_shared_dn.spv", spv_dir);

    /* P1-1: Allocate p_sw descriptor set from shb->dpool (never ctx->vk dpool) so destroy frees it cleanly. */
    if (v4_mk_vpipe_only(ctx, s_gu, 8, sizeof(GShGuPC), &shb->p_gu, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vpipe_only(ctx, s_dn, 6, sizeof(GShDnPC), &shb->p_dn, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vpipe_only(ctx, s_sw, 4, sizeof(GShSwPC), &shb->p_sw, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] shared bank pipeline init failed: %s\n", vk_err.msg);
        goto init_fail;
    }

    VkDescriptorPoolSize ps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = n_layers * 14u + 4u,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = n_layers * 2u + 1u,
        .poolSizeCount = 1, .pPoolSizes = &ps,
    };
    if (vkCreateDescriptorPool(ctx->vkh.dev, &dpci, NULL, &shb->dpool) != VK_SUCCESS) {
        goto init_fail;
    }

    {
        VkDescriptorSetAllocateInfo ai_sw = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = shb->dpool, .descriptorSetCount = 1, .pSetLayouts = &shb->p_sw.dsl,
        };
        if (vkAllocateDescriptorSets(ctx->vkh.dev, &ai_sw, &shb->p_sw.ds) != VK_SUCCESS) {
            goto init_fail;
        }
        VkDescriptorBufferInfo bi_sw[4] = {
            { shb->b_og.buf, 0, shb->b_og.sz },
            { shb->b_ou.buf, 0, shb->b_ou.sz },
            { shb->b_mq.buf, 0, shb->b_mq.sz },
            { shb->b_ms.buf, 0, shb->b_ms.sz },
        };
        VkWriteDescriptorSet w_sw[4] = {0};
        for (uint32_t i = 0; i < 4u; i++) {
            w_sw[i] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = shb->p_sw.ds, .dstBinding = i, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_sw[i],
            };
        }
        vkUpdateDescriptorSets(ctx->vkh.dev, 4u, w_sw, 0, NULL);
    }

    for (uint32_t l = 0; l < n_layers; l++) {
        VkDescriptorSetAllocateInfo ai_gu = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = shb->dpool, .descriptorSetCount = 1, .pSetLayouts = &shb->p_gu.dsl,
        };
        if (vkAllocateDescriptorSets(ctx->vkh.dev, &ai_gu, &shb->ds_gu[l]) != VK_SUCCESS) {
            goto init_fail;
        }
        VkDescriptorBufferInfo bi_gu[8] = {
            { shb->b_wgq.buf, l * shb->str_wq_gu, sz_wq_gu },
            { shb->b_wgs.buf, l * shb->str_ws_gu, sz_ws_gu },
            { shb->b_wuq.buf, l * shb->str_wq_gu, sz_wq_gu },
            { shb->b_wus.buf, l * shb->str_ws_gu, sz_ws_gu },
            { shb->b_xq.buf,  0, shb->b_xq.sz },
            { shb->b_xs.buf,  0, shb->b_xs.sz },
            { shb->b_og.buf,  0, shb->b_og.sz },
            { shb->b_ou.buf,  0, shb->b_ou.sz },
        };
        VkWriteDescriptorSet w_gu[8] = {0};
        for (uint32_t i = 0; i < 8u; i++) {
            w_gu[i] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = shb->ds_gu[l], .dstBinding = i, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gu[i],
            };
        }
        vkUpdateDescriptorSets(ctx->vkh.dev, 8u, w_gu, 0, NULL);

        VkDescriptorSetAllocateInfo ai_dn = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = shb->dpool, .descriptorSetCount = 1, .pSetLayouts = &shb->p_dn.dsl,
        };
        if (vkAllocateDescriptorSets(ctx->vkh.dev, &ai_dn, &shb->ds_dn[l]) != VK_SUCCESS) {
            goto init_fail;
        }
        VkDescriptorBufferInfo bi_dn[6] = {
            { shb->b_wdq.buf, l * shb->str_wq_dn, sz_wq_dn },
            { shb->b_wds.buf, l * shb->str_ws_dn, sz_ws_dn },
            { shb->b_mq.buf,     0, shb->b_mq.sz },
            { shb->b_ms.buf,     0, shb->b_ms.sz },
            { shb->b_rscale.buf, 0, shb->b_rscale.sz },
            { shb->b_out.buf,    0, shb->b_out.sz },
        };
        VkWriteDescriptorSet w_dn[6] = {0};
        for (uint32_t i = 0; i < 6u; i++) {
            w_dn[i] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = shb->ds_dn[l], .dstBinding = i, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_dn[i],
            };
        }
        vkUpdateDescriptorSets(ctx->vkh.dev, 6u, w_dn, 0, NULL);
    }

    if (tripi_vk_ctx_alloc_cmd_buf(ctx->vk, &shb->cb, &vk_err) != TRIPI_VK_OK) {
        goto init_fail;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(ctx->vkh.dev, &fci, NULL, &shb->fence) != VK_SUCCESS) {
        goto init_fail;
    }
    /* P0-3 / P1-2: Legacy init() stays unowned (owner_token=0); init_owned() atomically assigns a non-zero token. */
    uint64_t tok = 0ULL;
    if (claim_owner) {
        tok = atomic_fetch_add_explicit(&g_shb_next_owner, 1ULL, memory_order_relaxed) + 1ULL;
        if (tok == 0ULL) tok = atomic_fetch_add_explicit(&g_shb_next_owner, 1ULL, memory_order_relaxed) + 1ULL;
    }
    shb->owner_token = tok;
    shb->faulted = 0;
    shb->ready = 1;
    if (out_token) *out_token = tok;
    pthread_mutex_unlock(&ctx->shb_mu);
    return 0;

init_fail:
    /* Cleanly destroy all partially allocated Vulkan resources on error exit (zero leaks) */
    v4_gpu_shared_bank_destroy_locked(ctx);
    pthread_mutex_unlock(&ctx->shb_mu);
    return -1;
}

int tripi_cix_ctx_gpu_shared_bank_init_owned(
    TriPiCixCtx *ctx, const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M,
    uint64_t *out_token
) {
    return v4_gpu_shared_bank_init_impl(ctx, spv_dir, n_layers, H, FF, max_M, 1, out_token);
}

int tripi_gpu_shared_bank_init(
    const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M
) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    return ctx ? v4_gpu_shared_bank_init_impl(ctx, spv_dir, n_layers, H, FF, max_M, 0, NULL) : -1;
}

int tripi_gpu_shared_bank_init_owned(
    const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M,
    uint64_t *out_token
) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    return ctx ? v4_gpu_shared_bank_init_impl(ctx, spv_dir, n_layers, H, FF, max_M, 1, out_token) : -1;
}

static int v4_gpu_shared_bank_set_layer_impl(
    TriPiCixCtx *ctx,
    uint32_t layer,
    const int8_t *wg_q, const void *wg_s,
    const int8_t *wu_q, const void *wu_s,
    const int8_t *wd_q, const void *wd_s,
    const float *gate_inp_opt,
    int scales_are_f32
) {
    if (!ctx || !wg_q || !wg_s || !wu_q || !wu_s || !wd_q || !wd_s) return -1;
    TriPiGpuSharedBankState *shb = &ctx->gpu_shb;
    pthread_mutex_lock(&ctx->shb_mu);
    if (!shb->ready || shb->faulted || layer >= shb->n_layers) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return -1;
    }
    const uint32_t H = shb->H, FF = shb->FF;
    int8_t *dgq = (int8_t *)((uint8_t *)shb->b_wgq.map + layer * shb->str_wq_gu);
    float  *dgs = (float  *)((uint8_t *)shb->b_wgs.map + layer * shb->str_ws_gu);
    int8_t *duq = (int8_t *)((uint8_t *)shb->b_wuq.map + layer * shb->str_wq_gu);
    float  *dus = (float  *)((uint8_t *)shb->b_wus.map + layer * shb->str_ws_gu);
    int8_t *ddq = (int8_t *)((uint8_t *)shb->b_wdq.map + layer * shb->str_wq_dn);
    float  *dds = (float  *)((uint8_t *)shb->b_wds.map + layer * shb->str_ws_dn);
    if (scales_are_f32) {
        v4_repack_q8_coalesced_f32s(wg_q, (const float *)wg_s, FF, H,  dgq, dgs);
        v4_repack_q8_coalesced_f32s(wu_q, (const float *)wu_s, FF, H,  duq, dus);
        v4_repack_q8_coalesced_f32s(wd_q, (const float *)wd_s, H,  FF, ddq, dds);
    } else {
        v4_repack_q8_coalesced_f16_to_f32s(wg_q, (const uint16_t *)wg_s, FF, H,  dgq, dgs);
        v4_repack_q8_coalesced_f16_to_f32s(wu_q, (const uint16_t *)wu_s, FF, H,  duq, dus);
        v4_repack_q8_coalesced_f16_to_f32s(wd_q, (const uint16_t *)wd_s, H,  FF, ddq, dds);
    }
    free(shb->gate_inp[layer]);
    shb->gate_inp[layer] = NULL;
    if (gate_inp_opt) {
        shb->gate_inp[layer] = (float *)malloc((size_t)H * sizeof(float));
        if (!shb->gate_inp[layer]) {
            pthread_mutex_unlock(&ctx->shb_mu);
            return -2;
        }
        memcpy(shb->gate_inp[layer], gate_inp_opt, (size_t)H * sizeof(float));
    }
    shb->layer_set[layer] = 1;
    pthread_mutex_unlock(&ctx->shb_mu);
    return 0;
}

int tripi_gpu_shared_bank_set_layer(
    uint32_t layer,
    const int8_t *wg_q, const uint16_t *wg_s,
    const int8_t *wu_q, const uint16_t *wu_s,
    const int8_t *wd_q, const uint16_t *wd_s,
    const float *gate_inp_opt
) {
    return v4_gpu_shared_bank_set_layer_impl(cix_default_ctx_peek(), layer, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, gate_inp_opt, 0);
}

int tripi_gpu_shared_bank_set_layer_f32s(
    uint32_t layer,
    const int8_t *wg_q, const float *wg_s,
    const int8_t *wu_q, const float *wu_s,
    const int8_t *wd_q, const float *wd_s,
    const float *gate_inp_opt
) {
    return v4_gpu_shared_bank_set_layer_impl(cix_default_ctx_peek(), layer, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, gate_inp_opt, 1);
}

int tripi_cix_ctx_gpu_shared_bank_submit(TriPiCixCtx *ctx, int layer, const float *h_in, int M_in) {
    if (!ctx || !h_in || layer < 0 || M_in <= 0) return -1;
    TriPiGpuSharedBankState *shb = &ctx->gpu_shb;
    pthread_mutex_lock(&ctx->shb_mu);
    if (!shb->ready || shb->faulted || shb->in_flight ||
        tripi_vk_ctx_is_faulted(ctx->vk) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u) ||
        (uint32_t)layer >= shb->n_layers || !shb->layer_set[layer] || (uint32_t)M_in > shb->max_M) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return -1;
    }

    const uint32_t M = (uint32_t)M_in, H = shb->H, FF = shb->FF, nb_H = H / 32u;
    int8_t *xq = (int8_t *)shb->b_xq.map;
    float  *xs = (float  *)shb->b_xs.map;
    const float *ginp = shb->gate_inp[layer];
    float *rscale = (float *)shb->b_rscale.map;

    for (uint32_t m = 0; m < M; m++) {
        const float *xm = h_in + (size_t)m * H;
        if (ginp) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (uint32_t i = 0; i < H; i += 8u) {
                a0 = vfmaq_f32(a0, vld1q_f32(xm + i),      vld1q_f32(ginp + i));
                a1 = vfmaq_f32(a1, vld1q_f32(xm + i + 4u), vld1q_f32(ginp + i + 4u));
            }
            float dot = vaddvq_f32(vaddq_f32(a0, a1));
            rscale[m] = 1.0f / (1.0f + expf(-dot));
        }
        int8_t *dq_row = xq + (size_t)m * H;
        float  *ds_row = xs + (size_t)m * nb_H;
        for (uint32_t b = 0; b < nb_H; b++) {
            const float *xb = xm + (size_t)b * 32u;
            float32x4_t v0 = vld1q_f32(xb),      v1 = vld1q_f32(xb + 4u);
            float32x4_t v2 = vld1q_f32(xb + 8u), v3 = vld1q_f32(xb + 12u);
            float32x4_t v4 = vld1q_f32(xb + 16u),v5 = vld1q_f32(xb + 20u);
            float32x4_t v6 = vld1q_f32(xb + 24u),v7 = vld1q_f32(xb + 28u);
            float32x4_t mx = vmaxq_f32(
                vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3))),
                vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)), vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)))
            );
            float amax = vmaxvq_f32(mx);
            float d = amax / 127.0f;
            float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;
            ds_row[b] = d;
            float32x4_t vid = vdupq_n_f32(id);
            int8_t *dq = dq_row + (size_t)b * 32u;
            int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vid))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vid))));
            int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vid))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vid))));
            int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, vid))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, vid))));
            int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, vid))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, vid))));
            vst1q_s8(dq,       vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
            vst1q_s8(dq + 16u, vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67)));
        }
    }

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    tripi_vk_ctx_lock_queue(ctx->vk);
    if (vkResetCommandBuffer(shb->cb, 0) != VK_SUCCESS ||
        vkBeginCommandBuffer(shb->cb, &bi) != VK_SUCCESS) {
        tripi_vk_ctx_unlock_queue(ctx->vk);
        shb->faulted = 1;
        pthread_mutex_unlock(&ctx->shb_mu);
        cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, 0,
                                 "vkBeginCommandBuffer(shb) error");
        return -2;
    }

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };

    GShGuPC gpc = { FF, H, M };
    vkCmdBindPipeline(shb->cb, VK_PIPELINE_BIND_POINT_COMPUTE, shb->p_gu.pipe);
    vkCmdBindDescriptorSets(shb->cb, VK_PIPELINE_BIND_POINT_COMPUTE, shb->p_gu.pl, 0, 1, &shb->ds_gu[layer], 0, NULL);
    vkCmdPushConstants(shb->cb, shb->p_gu.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gpc), &gpc);
    vkCmdDispatch(shb->cb, (FF + 15u) / 16u, (M + 7u) / 8u, 1);

    vkCmdPipelineBarrier(shb->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GShSwPC spc = { FF, M };
    vkCmdBindPipeline(shb->cb, VK_PIPELINE_BIND_POINT_COMPUTE, shb->p_sw.pipe);
    vkCmdBindDescriptorSets(shb->cb, VK_PIPELINE_BIND_POINT_COMPUTE, shb->p_sw.pl, 0, 1, &shb->p_sw.ds, 0, NULL);
    vkCmdPushConstants(shb->cb, shb->p_sw.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
    vkCmdDispatch(shb->cb, FF / 32u, M, 1);

    vkCmdPipelineBarrier(shb->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GShDnPC dpc = { H, FF, M, ginp ? 1u : 0u };
    vkCmdBindPipeline(shb->cb, VK_PIPELINE_BIND_POINT_COMPUTE, shb->p_dn.pipe);
    vkCmdBindDescriptorSets(shb->cb, VK_PIPELINE_BIND_POINT_COMPUTE, shb->p_dn.pl, 0, 1, &shb->ds_dn[layer], 0, NULL);
    vkCmdPushConstants(shb->cb, shb->p_dn.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
    vkCmdDispatch(shb->cb, (H + 15u) / 16u, (M + 7u) / 8u, 1);

    /* Explicit compute-to-host memory barrier for b_out visibility before CPU readback */
    VkBufferMemoryBarrier bmb_host = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = shb->b_out.buf,
        .offset = 0,
        .size   = (VkDeviceSize)((size_t)M * H * sizeof(float)),
    };
    vkCmdPipelineBarrier(shb->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 0, NULL, 1, &bmb_host, 0, NULL);

    VkResult end_vr = vkEndCommandBuffer(shb->cb);
    tripi_vk_ctx_unlock_queue(ctx->vk);
    if (end_vr != VK_SUCCESS) {
        shb->faulted = 1;
        pthread_mutex_unlock(&ctx->shb_mu);
        cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO,
                                 (int32_t)end_vr, "vkEndCommandBuffer(shb) error");
        return -2;
    }
    TriPiVkError serr;
    if (tripi_vk_ctx_submit_async_native(ctx->vk, shb->cb, shb->fence,
                                         CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, &serr) != TRIPI_VK_OK) {
        shb->faulted = 1;
        pthread_mutex_unlock(&ctx->shb_mu);
        return -2;
    }
    shb->in_flight = 1;
    pthread_mutex_unlock(&ctx->shb_mu);
    return 0;
}

int tripi_gpu_shared_bank_submit(int layer, const float *h_in, int M_in) {
    return tripi_cix_ctx_gpu_shared_bank_submit(cix_default_ctx_peek(), layer, h_in, M_in);
}

int tripi_cix_ctx_gpu_shared_bank_wait_add(TriPiCixCtx *ctx, int M_in, float *out_accum) {
    if (!ctx || !out_accum || M_in <= 0) return -1;
    TriPiGpuSharedBankState *shb = &ctx->gpu_shb;
    pthread_mutex_lock(&ctx->shb_mu);
    if (!shb->ready || shb->faulted || !shb->in_flight || (uint32_t)M_in > shb->max_M) {
        pthread_mutex_unlock(&ctx->shb_mu);
        return -1;
    }
    VkResult wr = vkWaitForFences(ctx->vkh.dev, 1, &shb->fence, VK_TRUE, 5000000000ULL);
    if (wr != VK_SUCCESS) {
        /* Do NOT clear in_flight on fence error/timeout; quarantine so buffers are never reused/freed */
        shb->faulted = 1;
        pthread_mutex_unlock(&ctx->shb_mu);
        cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, (int32_t)wr,
                                 "vkWaitForFences(shb) timeout/error");
        return -2;
    }
    shb->in_flight = 0;

    const size_t total = (size_t)M_in * shb->H;
    const float *src = (const float *)shb->b_out.map;
    size_t i = 0;
    for (; i + 8u <= total; i += 8u) {
        vst1q_f32(out_accum + i,      vaddq_f32(vld1q_f32(out_accum + i),      vld1q_f32(src + i)));
        vst1q_f32(out_accum + i + 4u, vaddq_f32(vld1q_f32(out_accum + i + 4u), vld1q_f32(src + i + 4u)));
    }
    for (; i < total; i++) out_accum[i] += src[i];
    pthread_mutex_unlock(&ctx->shb_mu);
    return 0;
}

int tripi_gpu_shared_bank_wait_add(int M_in, float *out_accum) {
    return tripi_cix_ctx_gpu_shared_bank_wait_add(cix_default_ctx_peek(), M_in, out_accum);
}

// =========================================================================
// Anima DiT Bidirectional FP16 Flash-Attention (Mali-G720, NH=16, HD=128)
// =========================================================================
typedef struct {
    uint32_t NH, HD, M;
    float    scale;
    uint32_t q_off;
    uint32_t first_head;
} GAnimaAttnPC;

static void cix_gpu_anima_attn_free_locked(TriPiCixCtx *ctx) {
    if (!ctx) return;
    TriPiGpuAnimaAttnState *aa = &ctx->gpu_anima;
    if (__atomic_load_n(&aa->faulted, __ATOMIC_ACQUIRE) || aa->in_flight ||
        tripi_vk_ctx_is_faulted(ctx->vk)) {
        /* Quarantine permanently if a fence/submit faulted so in-flight GPU buffers are never freed. */
        aa->ready = 0;
        return;
    }
    if (ctx->vk_ready && ctx->vkh.dev) {
        if (aa->ready) {
            tripi_vk_ctx_lock_queue(ctx->vk);
            vkDeviceWaitIdle(ctx->vkh.dev);
            tripi_vk_ctx_unlock_queue(ctx->vk);
        }
        tripi_vk_ctx_free_cmd_buf(ctx->vk, &aa->cb);
        if (aa->fence) vkDestroyFence(ctx->vkh.dev, aa->fence, NULL);
        v4_free_vpipe(ctx, &aa->p_attn);
        v4_free_vbuf(ctx, &aa->b_q);
        v4_free_vbuf(ctx, &aa->b_k);
        v4_free_vbuf(ctx, &aa->b_v);
        v4_free_vbuf(ctx, &aa->b_out);
    }
    memset(aa, 0, sizeof(*aa));
}

static void cix_gpu_anima_attn_free(TriPiCixCtx *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->anima_mu);
    cix_gpu_anima_attn_free_locked(ctx);
    pthread_mutex_unlock(&ctx->anima_mu);
}

void tripi_gpu_anima_attn_free(void) {
    cix_gpu_anima_attn_free(cix_default_ctx_peek());
}

static int cix_gpu_anima_attn_init(TriPiCixCtx *ctx, const char *spv_dir,
                                   uint32_t NH, uint32_t HD, uint32_t max_M) {
    if (!ctx || !spv_dir || NH == 0 || HD != 128u || max_M == 0) return -1;
    TriPiGpuAnimaAttnState *aa = &ctx->gpu_anima;
    pthread_mutex_lock(&ctx->anima_mu);
    if (__atomic_load_n(&aa->faulted, __ATOMIC_ACQUIRE) ||
        tripi_vk_ctx_is_faulted(ctx->vk) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u)) {
        pthread_mutex_unlock(&ctx->anima_mu);
        return -4;
    }
    /* Reject reinit while a GPU attention dispatch is still in flight (Codex New #6). */
    if (aa->in_flight) {
        pthread_mutex_unlock(&ctx->anima_mu);
        return -5;
    }
    if (ensure_vk_init(ctx) != 0) {
        pthread_mutex_unlock(&ctx->anima_mu);
        return -2;
    }

    TriPiGpuCaps caps;
    if (tripi_cix_ctx_gpu_query_caps(ctx, &caps) != 0 || caps.subgroup_size != 16u || !caps.has_storage_16bit) {
        pthread_mutex_unlock(&ctx->anima_mu);
        return -3;
    }

    char spv_path[512];
    snprintf(spv_path, sizeof(spv_path), "%s/valhall_anima_attn.spv", spv_dir);
    FILE *fp = fopen(spv_path, "rb");
    if (!fp) {
        pthread_mutex_unlock(&ctx->anima_mu);
        return -4;
    }
    fclose(fp);

    if (aa->ready) cix_gpu_anima_attn_free_locked(ctx);
    aa->NH = NH;
    aa->HD = HD;
    aa->max_M = max_M;

    TriPiVkError vk_err;
    const size_t f16_bytes = (size_t)max_M * NH * HD * 2u;
    const size_t f32_bytes = (size_t)max_M * NH * HD * 4u;
    if (v4_mk_vbuf(ctx, f16_bytes, &aa->b_q,   &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, f16_bytes, &aa->b_k,   &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, f16_bytes, &aa->b_v,   &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(ctx, f32_bytes, &aa->b_out, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] anima attn buffer init failed: %s\n", vk_err.msg);
        cix_gpu_anima_attn_free_locked(ctx);
        pthread_mutex_unlock(&ctx->anima_mu);
        return -1;
    }

    VBuf *bs[4] = { &aa->b_q, &aa->b_k, &aa->b_v, &aa->b_out };
    if (mk_vpipe(ctx, spv_path, 4, bs, sizeof(GAnimaAttnPC), &aa->p_attn, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] anima attn pipeline init failed: %s\n", vk_err.msg);
        cix_gpu_anima_attn_free_locked(ctx);
        pthread_mutex_unlock(&ctx->anima_mu);
        return -1;
    }

    if (tripi_vk_ctx_alloc_cmd_buf(ctx->vk, &aa->cb, &vk_err) != TRIPI_VK_OK) {
        cix_vk_log(vk_err.code, (VkResult)vk_err.vk_result, "vkAllocateCommandBuffers(anima_attn)", __LINE__);
        cix_gpu_anima_attn_free_locked(ctx);
        pthread_mutex_unlock(&ctx->anima_mu);
        return -1;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkResult vr = vkCreateFence(ctx->vkh.dev, &fci, NULL, &aa->fence);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateFence(anima_attn)", __LINE__);
        cix_gpu_anima_attn_free_locked(ctx);
        pthread_mutex_unlock(&ctx->anima_mu);
        return -1;
    }
    aa->ready = 1;
    pthread_mutex_unlock(&ctx->anima_mu);
    return 0;
}

int tripi_gpu_anima_attn_init(const char *spv_dir, uint32_t NH, uint32_t HD, uint32_t max_M) {
    TriPiCixCtx *ctx = cix_default_ctx_get_or_create();
    return ctx ? cix_gpu_anima_attn_init(ctx, spv_dir, NH, HD, max_M) : -1;
}

static int cix_gpu_anima_attn_submit_locked(
    TriPiCixCtx *ctx,
    const float *q_f32, const float *k_f32, const float *v_f32,
    uint32_t M, uint32_t first_head, uint32_t head_count, float scale
) {
    TriPiGpuAnimaAttnState *aa = &ctx->gpu_anima;
    if (!aa->ready || __atomic_load_n(&aa->faulted, __ATOMIC_ACQUIRE) ||
        tripi_vk_ctx_is_faulted(ctx->vk) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u) ||
        aa->in_flight ||
        !q_f32 || !k_f32 || !v_f32 ||
        M == 0 || M > aa->max_M || head_count == 0 ||
        first_head + head_count > aa->NH) return -1;

    const uint32_t NH = aa->NH;
    const uint32_t HD = aa->HD;
    __fp16 *qd = (__fp16 *)aa->b_q.map;
    __fp16 *kd = (__fp16 *)aa->b_k.map;
    __fp16 *vd = (__fp16 *)aa->b_v.map;

    /* Transpose only [first_head .. first_head+head_count) -> contiguous head-major FP16 */
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t hl = 0; hl < head_count; hl++) {
            uint32_t h = first_head + hl;
            const float *qs = q_f32 + ((size_t)m * NH + h) * HD;
            const float *ks = k_f32 + ((size_t)m * NH + h) * HD;
            const float *vs = v_f32 + ((size_t)m * NH + h) * HD;
            __fp16 *qt = qd + ((size_t)hl * M + m) * HD;
            __fp16 *kt = kd + ((size_t)hl * M + m) * HD;
            __fp16 *vt = vd + ((size_t)hl * M + m) * HD;
            for (uint32_t d = 0; d < HD; d += 8u) {
                vst1q_f16(qt + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(qs + d)), vcvt_f16_f32(vld1q_f32(qs + d + 4u))));
                vst1q_f16(kt + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(ks + d)), vcvt_f16_f32(vld1q_f32(ks + d + 4u))));
                vst1q_f16(vt + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(vs + d)), vcvt_f16_f32(vld1q_f32(vs + d + 4u))));
            }
        }
    }

    const float scale_log2e = scale * 1.4426950408889634f;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    tripi_vk_ctx_lock_queue(ctx->vk);
    if (vkResetCommandBuffer(aa->cb, 0) != VK_SUCCESS ||
        vkBeginCommandBuffer(aa->cb, &bi) != VK_SUCCESS) {
        tripi_vk_ctx_unlock_queue(ctx->vk);
        __atomic_store_n(&aa->faulted, 1, __ATOMIC_RELEASE);
        cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, 0,
                                 "vkBeginCommandBuffer(anima_attn) error");
        return -2;
    }
    GAnimaAttnPC pc = { NH, HD, M, scale_log2e, 0u, first_head };
    vkCmdBindPipeline(aa->cb, VK_PIPELINE_BIND_POINT_COMPUTE, aa->p_attn.pipe);
    vkCmdBindDescriptorSets(aa->cb, VK_PIPELINE_BIND_POINT_COMPUTE, aa->p_attn.pl,
                            0, 1, &aa->p_attn.ds, 0, NULL);
    vkCmdPushConstants(aa->cb, aa->p_attn.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(aa->cb, (M + 3u) / 4u, head_count, 1);
    VkResult end_vr = vkEndCommandBuffer(aa->cb);
    tripi_vk_ctx_unlock_queue(ctx->vk);
    if (end_vr != VK_SUCCESS) {
        __atomic_store_n(&aa->faulted, 1, __ATOMIC_RELEASE);
        cix_record_ctx_gpu_fault(ctx, CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO,
                                 (int32_t)end_vr, "vkEndCommandBuffer(anima_attn) error");
        return -2;
    }
    TriPiVkError serr;
    if (tripi_vk_ctx_submit_async_native(ctx->vk, aa->cb, aa->fence,
                                         CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, &serr) != TRIPI_VK_OK) {
        __atomic_store_n(&aa->faulted, 1, __ATOMIC_RELEASE);
        return -2;
    }
    aa->in_flight = 1;
    return 0;
}

static int cix_gpu_anima_attn_submit(
    TriPiCixCtx *ctx,
    const float *q_f32, const float *k_f32, const float *v_f32,
    uint32_t M, uint32_t first_head, uint32_t head_count, float scale
) {
    if (!ctx) return -1;
    pthread_mutex_lock(&ctx->anima_mu);
    int rc = cix_gpu_anima_attn_submit_locked(ctx, q_f32, k_f32, v_f32, M, first_head, head_count, scale);
    pthread_mutex_unlock(&ctx->anima_mu);
    return rc;
}

int tripi_gpu_anima_attn_submit(
    const float *q_f32, const float *k_f32, const float *v_f32,
    uint32_t M, uint32_t first_head, uint32_t head_count, float scale
) {
    return cix_gpu_anima_attn_submit(cix_default_ctx_peek(), q_f32, k_f32, v_f32, M, first_head, head_count, scale);
}

static int cix_gpu_anima_attn_wait_locked(
    TriPiCixCtx *ctx,
    float *out_f32, uint32_t M, uint32_t first_head, uint32_t head_count
) {
    TriPiGpuAnimaAttnState *aa = &ctx->gpu_anima;
    if (!aa->ready || __atomic_load_n(&aa->faulted, __ATOMIC_ACQUIRE) ||
        !aa->in_flight || !out_f32 || M == 0 || M > aa->max_M ||
        head_count == 0 || first_head + head_count > aa->NH) return -1;
    TriPiVkError werr;
    if (tripi_vk_ctx_wait_fence_native(ctx->vk, aa->fence, 5000000000ULL, false,
                                       CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, &werr) != TRIPI_VK_OK) {
        __atomic_store_n(&aa->faulted, 1, __ATOMIC_RELEASE);
        return -2;
    }

    const uint32_t NH = aa->NH;
    const uint32_t HD = aa->HD;
    const float *src = (const float *)aa->b_out.map;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t hl = 0; hl < head_count; hl++) {
            uint32_t h = first_head + hl;
            memcpy(out_f32 + ((size_t)m * NH + h) * HD,
                   src + ((size_t)hl * M + m) * HD,
                   HD * sizeof(float));
        }
    }
    /* Hold in_flight=1 until mapped output copy finishes (Codex New #7). */
    aa->in_flight = 0;
    return 0;
}

static int cix_gpu_anima_attn_wait(
    TriPiCixCtx *ctx,
    float *out_f32, uint32_t M, uint32_t first_head, uint32_t head_count
) {
    if (!ctx) return -1;
    pthread_mutex_lock(&ctx->anima_mu);
    int rc = cix_gpu_anima_attn_wait_locked(ctx, out_f32, M, first_head, head_count);
    pthread_mutex_unlock(&ctx->anima_mu);
    return rc;
}

int tripi_gpu_anima_attn_wait(
    float *out_f32, uint32_t M, uint32_t first_head, uint32_t head_count
) {
    return cix_gpu_anima_attn_wait(cix_default_ctx_peek(), out_f32, M, first_head, head_count);
}

int tripi_gpu_anima_attn_run(
    const float *q_f32, const float *k_f32, const float *v_f32,
    uint32_t M, float scale, float *out_f32, double *out_ms
) {
    TriPiCixCtx *ctx = cix_default_ctx_peek();
    if (!ctx || !q_f32 || !k_f32 || !v_f32 || !out_f32 || M == 0) return -1;
    pthread_mutex_lock(&ctx->anima_mu);
    TriPiGpuAnimaAttnState *aa = &ctx->gpu_anima;
    if (!aa->ready || M > aa->max_M) {
        pthread_mutex_unlock(&ctx->anima_mu);
        return -1;
    }
    uint32_t nh = aa->NH;
    double t0 = now_s() * 1e3;
    if (cix_gpu_anima_attn_submit_locked(ctx, q_f32, k_f32, v_f32, M, 0u, nh, scale) != 0) {
        pthread_mutex_unlock(&ctx->anima_mu);
        return -2;
    }
    if (cix_gpu_anima_attn_wait_locked(ctx, out_f32, M, 0u, nh) != 0) {
        pthread_mutex_unlock(&ctx->anima_mu);
        return -3;
    }
    pthread_mutex_unlock(&ctx->anima_mu);
    if (out_ms) *out_ms = now_s() * 1e3 - t0;
    return 0;
}

#endif // TRIPI_GPU_V4_INC
