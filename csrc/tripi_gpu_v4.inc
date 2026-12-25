// TriPi v4 Phase 9: Mali-G720 Runtime Capability Discovery, Split-K Long-Context Attention,
// and Shared-Expert / Dense Projection Vulkan Offload.
#ifndef TRIPI_GPU_V4_INC
#define TRIPI_GPU_V4_INC

static int v4_gpu_find_mem_type(VkPhysicalDevice phys, uint32_t type_bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) {
            return (int)i;
        }
    }
    return -1;
}

static TriPiVkStatus v4_mk_vbuf(size_t sz, VBuf *out, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (!out || !S.dev) {
        if (err) { err->code = TRIPI_VK_ERR_INVALID_ARG; snprintf(err->msg, sizeof(err->msg), "v4_mk_vbuf: invalid args"); }
        return TRIPI_VK_ERR_INVALID_ARG;
    }
    VBuf b = {0};
    if (sz == 0) sz = 64;
    b.sz = sz;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size  = sz,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    VkResult vr = vkCreateBuffer(S.dev, &bi, NULL, &b.buf);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "v4_mk_vbuf:vkCreateBuffer", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_VK_CALL; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreateBuffer(%zu) failed (%d)", sz, (int)vr); }
        return TRIPI_VK_ERR_VK_CALL;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(S.dev, b.buf, &req);
    int mt = v4_gpu_find_mem_type(
        S.phys, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
    );
    if (mt < 0) {
        cix_vk_log(TRIPI_VK_ERR_OOM, VK_ERROR_FEATURE_NOT_PRESENT, "v4_mk_vbuf:v4_gpu_find_mem_type", __LINE__);
        free_vbuf(&b);
        if (err) {
            err->code = TRIPI_VK_ERR_OOM;
            err->vk_result = (int32_t)VK_ERROR_FEATURE_NOT_PRESENT;
            snprintf(err->msg, sizeof(err->msg), "no HOST_VISIBLE|HOST_COHERENT memory type (bits=0x%x)", req.memoryTypeBits);
        }
        return TRIPI_VK_ERR_OOM;
    }
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    vr = vkAllocateMemory(S.dev, &ai, NULL, &b.mem);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_OOM, vr, "v4_mk_vbuf:vkAllocateMemory", __LINE__);
        free_vbuf(&b);
        if (err) { err->code = TRIPI_VK_ERR_OOM; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkAllocateMemory(%zu) failed (%d)", (size_t)req.size, (int)vr); }
        return TRIPI_VK_ERR_OOM;
    }
    vr = vkBindBufferMemory(S.dev, b.buf, b.mem, 0);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "v4_mk_vbuf:vkBindBufferMemory", __LINE__);
        free_vbuf(&b);
        if (err) { err->code = TRIPI_VK_ERR_VK_CALL; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkBindBufferMemory failed (%d)", (int)vr); }
        return TRIPI_VK_ERR_VK_CALL;
    }
    vr = vkMapMemory(S.dev, b.mem, 0, sz, 0, &b.map);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_MAP_FAILED, vr, "v4_mk_vbuf:vkMapMemory", __LINE__);
        free_vbuf(&b);
        if (err) { err->code = TRIPI_VK_ERR_MAP_FAILED; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkMapMemory(%zu) failed (%d)", sz, (int)vr); }
        return TRIPI_VK_ERR_MAP_FAILED;
    }
    *out = b;
    return TRIPI_VK_OK;
}

static void v4_free_vbuf(VBuf *b) {
    if (!b || (!b->mem && !b->buf)) return;
    if (S.dev) {
        if (b->mem && b->map) vkUnmapMemory(S.dev, b->mem);
        if (b->buf) vkDestroyBuffer(S.dev, b->buf, NULL);
        if (b->mem) vkFreeMemory(S.dev, b->mem, NULL);
    }
    memset(b, 0, sizeof(*b));
}

static void v4_free_vpipe(VPipe *p) {
    if (!p) return;
    if (S.dev) {
        if (p->ds && S.dpool) {
            pthread_mutex_lock(&g_vk_q_mu);
            vkFreeDescriptorSets(S.dev, S.dpool, 1, &p->ds);
            pthread_mutex_unlock(&g_vk_q_mu);
        }
        if (p->pipe) vkDestroyPipeline(S.dev, p->pipe, NULL);
        if (p->sm)   vkDestroyShaderModule(S.dev, p->sm, NULL);
        if (p->pl)   vkDestroyPipelineLayout(S.dev, p->pl, NULL);
        if (p->dsl)  vkDestroyDescriptorSetLayout(S.dev, p->dsl, NULL);
    }
    memset(p, 0, sizeof(*p));
}

int tripi_gpu_query_caps(TriPiGpuCaps *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    VkInstance inst = VK_NULL_HANDLE;
    int own_inst = 0;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    if (S.vk_ready && S.phys) {
        phys = S.phys;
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

// =========================================================================
// Phase 9 Experiment A: Valhall Split-K Long-Context GQA Attention
// =========================================================================
static struct {
    int      ready;
    int      faulted;
    uint32_t NH, NKV, HD, max_ctx, max_M, kv_fmt, tile_len, max_tiles;
    VBuf     b_q, b_k, b_v, b_ks, b_vs, b_pm, b_pl, b_po, b_out;
    VPipe    p_part, p_merge;
    VkCommandBuffer cb;
    VkFence  fence;
} G_ATTN;

typedef struct {
    uint32_t NH, NKV, HD, M, pos0, tile_len, n_tiles, first_head;
    float    scale;
} GAttnPartPC;

typedef struct {
    uint32_t NH, HD, M, n_tiles, first_head, head_count;
} GAttnMergePC;

void tripi_gpu_attn_free(void) {
    if (__atomic_load_n(&G_ATTN.faulted, __ATOMIC_ACQUIRE)) {
        G_ATTN.ready = 0;
        return;
    }
    if (S.vk_ready && S.dev) {
        pthread_mutex_lock(&g_vk_q_mu);
        if (G_ATTN.ready) vkDeviceWaitIdle(S.dev);
        if (G_ATTN.cb && S.pool) {
            vkFreeCommandBuffers(S.dev, S.pool, 1, &G_ATTN.cb);
            G_ATTN.cb = VK_NULL_HANDLE;
        }
        pthread_mutex_unlock(&g_vk_q_mu);
        if (G_ATTN.fence) vkDestroyFence(S.dev, G_ATTN.fence, NULL);
        v4_free_vpipe(&G_ATTN.p_part);
        v4_free_vpipe(&G_ATTN.p_merge);
        v4_free_vbuf(&G_ATTN.b_q);
        v4_free_vbuf(&G_ATTN.b_k);
        v4_free_vbuf(&G_ATTN.b_v);
        v4_free_vbuf(&G_ATTN.b_ks);
        v4_free_vbuf(&G_ATTN.b_vs);
        v4_free_vbuf(&G_ATTN.b_pm);
        v4_free_vbuf(&G_ATTN.b_pl);
        v4_free_vbuf(&G_ATTN.b_po);
        v4_free_vbuf(&G_ATTN.b_out);
    }
    memset(&G_ATTN, 0, sizeof(G_ATTN));
}

int tripi_gpu_attn_init(
    const char *spv_dir, uint32_t NH, uint32_t NKV, uint32_t HD,
    uint32_t max_ctx, uint32_t max_M, uint32_t kv_fmt, uint32_t tile_len
) {
    if (!spv_dir || NH == 0 || NKV == 0 || (NH % NKV) != 0 || !(HD == 64u || HD == 128u || HD == 256u)) return -1;
    if (kv_fmt > 1u || max_ctx == 0 || max_M == 0) return -1;
    if (tile_len == 0) tile_len = 256;
    if (__atomic_load_n(&G_ATTN.faulted, __ATOMIC_ACQUIRE) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u)) return -4;
    if (ensure_vk_init() != 0) return -2;

    TriPiGpuCaps caps;
    if (tripi_gpu_query_caps(&caps) != 0 || caps.subgroup_size != 16u) return -3;
    if (kv_fmt == 1u && !caps.has_storage_8bit) return -4;

    if (G_ATTN.ready) tripi_gpu_attn_free();
    G_ATTN.NH = NH; G_ATTN.NKV = NKV; G_ATTN.HD = HD;
    G_ATTN.max_ctx = max_ctx; G_ATTN.max_M = max_M;
    G_ATTN.kv_fmt = kv_fmt; G_ATTN.tile_len = tile_len;
    G_ATTN.max_tiles = (max_ctx + tile_len - 1u) / tile_len;

    TriPiVkError vk_err;
    const size_t q_bytes = (size_t)max_M * NH * HD * sizeof(float);
    const size_t part_slots = (size_t)max_M * NH * G_ATTN.max_tiles;
    if (v4_mk_vbuf(q_bytes,                      &G_ATTN.b_q,   &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(q_bytes,                      &G_ATTN.b_out, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(part_slots * sizeof(float),   &G_ATTN.b_pm,  &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(part_slots * sizeof(float),   &G_ATTN.b_pl,  &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(part_slots * HD * sizeof(float), &G_ATTN.b_po, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] attn buffer init failed: %s\n", vk_err.msg);
        tripi_gpu_attn_free();
        return -1;
    }

    char spv_part[512], spv_merge[512];
    snprintf(spv_merge, sizeof(spv_merge), "%s/valhall_attn_merge.spv", spv_dir);

    if (kv_fmt == 0u) {
        size_t kv_bytes = (size_t)max_ctx * NKV * HD * 2u;
        if (v4_mk_vbuf(kv_bytes, &G_ATTN.b_k, &vk_err) != TRIPI_VK_OK ||
            v4_mk_vbuf(kv_bytes, &G_ATTN.b_v, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_gpu_v4] attn f16 kv buffer init failed: %s\n", vk_err.msg);
            tripi_gpu_attn_free();
            return -1;
        }
        snprintf(spv_part, sizeof(spv_part), "%s/valhall_attn_partial_f16.spv", spv_dir);
        VBuf *pb[6] = { &G_ATTN.b_q, &G_ATTN.b_k, &G_ATTN.b_v, &G_ATTN.b_pm, &G_ATTN.b_pl, &G_ATTN.b_po };
        if (mk_vpipe(spv_part, 6, pb, sizeof(GAttnPartPC), &G_ATTN.p_part, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_gpu_v4] attn f16 pipeline init failed: %s\n", vk_err.msg);
            tripi_gpu_attn_free();
            return -1;
        }
    } else {
        size_t q_sz = (size_t)max_ctx * NKV * HD;
        size_t s_sz = (size_t)max_ctx * NKV * (HD / 32u) * 2u;
        if (v4_mk_vbuf(q_sz, &G_ATTN.b_k,  &vk_err) != TRIPI_VK_OK ||
            v4_mk_vbuf(s_sz, &G_ATTN.b_ks, &vk_err) != TRIPI_VK_OK ||
            v4_mk_vbuf(q_sz, &G_ATTN.b_v,  &vk_err) != TRIPI_VK_OK ||
            v4_mk_vbuf(s_sz, &G_ATTN.b_vs, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_gpu_v4] attn q8 kv buffer init failed: %s\n", vk_err.msg);
            tripi_gpu_attn_free();
            return -1;
        }
        snprintf(spv_part, sizeof(spv_part), "%s/valhall_attn_partial_q8.spv", spv_dir);
        VBuf *pb[8] = {
            &G_ATTN.b_q, &G_ATTN.b_k, &G_ATTN.b_ks, &G_ATTN.b_v, &G_ATTN.b_vs,
            &G_ATTN.b_pm, &G_ATTN.b_pl, &G_ATTN.b_po
        };
        if (mk_vpipe(spv_part, 8, pb, sizeof(GAttnPartPC), &G_ATTN.p_part, &vk_err) != TRIPI_VK_OK) {
            fprintf(stderr, "[tripi_gpu_v4] attn q8 pipeline init failed: %s\n", vk_err.msg);
            tripi_gpu_attn_free();
            return -1;
        }
    }
    VBuf *mb[4] = { &G_ATTN.b_pm, &G_ATTN.b_pl, &G_ATTN.b_po, &G_ATTN.b_out };
    if (mk_vpipe(spv_merge, 4, mb, sizeof(GAttnMergePC), &G_ATTN.p_merge, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] attn merge pipeline init failed: %s\n", vk_err.msg);
        tripi_gpu_attn_free();
        return -1;
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = S.pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    pthread_mutex_lock(&g_vk_q_mu);
    VkResult vr = vkAllocateCommandBuffers(S.dev, &cbai, &G_ATTN.cb);
    pthread_mutex_unlock(&g_vk_q_mu);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkAllocateCommandBuffers(attn)", __LINE__);
        tripi_gpu_attn_free();
        return -1;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vr = vkCreateFence(S.dev, &fci, NULL, &G_ATTN.fence);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateFence(attn)", __LINE__);
        tripi_gpu_attn_free();
        return -1;
    }
    G_ATTN.ready = 1;
    return 0;
}

int tripi_gpu_attn_write_kv(uint32_t pos, const float *k_f32, const float *v_f32) {
    if (!G_ATTN.ready || pos >= G_ATTN.max_ctx || !k_f32 || !v_f32) return -1;
    const uint32_t NKV = G_ATTN.NKV, HD = G_ATTN.HD;
    const uint32_t elems = NKV * HD;
    if (G_ATTN.kv_fmt == 0u) {
        __fp16 *kd = ((__fp16 *)G_ATTN.b_k.map) + (size_t)pos * elems;
        __fp16 *vd = ((__fp16 *)G_ATTN.b_v.map) + (size_t)pos * elems;
        for (uint32_t i = 0; i < elems; i++) {
            kd[i] = (__fp16)k_f32[i];
            vd[i] = (__fp16)v_f32[i];
        }
    } else {
        const uint32_t nb_h = HD / 32u;
        int8_t *kq = ((int8_t *)G_ATTN.b_k.map) + (size_t)pos * elems;
        __fp16 *ks = ((__fp16 *)G_ATTN.b_ks.map) + (size_t)pos * NKV * nb_h;
        int8_t *vq = ((int8_t *)G_ATTN.b_v.map) + (size_t)pos * elems;
        __fp16 *vs = ((__fp16 *)G_ATTN.b_vs.map) + (size_t)pos * NKV * nb_h;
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
    return 0;
}

int tripi_gpu_attn_run(
    const float *q_all, uint32_t M, uint32_t pos0,
    uint32_t first_head, uint32_t head_count,
    float scale, float *out_all, double *out_ms
) {
    if (!G_ATTN.ready || __atomic_load_n(&G_ATTN.faulted, __ATOMIC_ACQUIRE) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u) ||
        !q_all || !out_all || M == 0 || M > G_ATTN.max_M) return -1;
    if (first_head + head_count > G_ATTN.NH || pos0 + M > G_ATTN.max_ctx) return -1;
    const uint32_t qpos_max = pos0 + M - 1u;
    const uint32_t n_tiles = (qpos_max + 1u + G_ATTN.tile_len - 1u) / G_ATTN.tile_len;
    if (n_tiles > G_ATTN.max_tiles) return -1;

    double t0 = now_s() * 1e3;
    const size_t q_bytes = (size_t)M * G_ATTN.NH * G_ATTN.HD * sizeof(float);
    memcpy(G_ATTN.b_q.map, q_all, q_bytes);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    pthread_mutex_lock(&g_vk_q_mu);
    if (vkResetCommandBuffer(G_ATTN.cb, 0) != VK_SUCCESS ||
        vkBeginCommandBuffer(G_ATTN.cb, &bi) != VK_SUCCESS) {
        pthread_mutex_unlock(&g_vk_q_mu);
        __atomic_store_n(&G_ATTN.faulted, 1, __ATOMIC_RELEASE);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkBeginCommandBuffer(attn) error");
        return -2;
    }

    GAttnPartPC ppc = { G_ATTN.NH, G_ATTN.NKV, G_ATTN.HD, M, pos0, G_ATTN.tile_len, n_tiles, first_head, scale };
    vkCmdBindPipeline(G_ATTN.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_ATTN.p_part.pipe);
    vkCmdBindDescriptorSets(G_ATTN.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_ATTN.p_part.pl, 0, 1, &G_ATTN.p_part.ds, 0, NULL);
    vkCmdPushConstants(G_ATTN.cb, G_ATTN.p_part.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
    vkCmdDispatch(G_ATTN.cb, n_tiles, head_count, M);

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };
    vkCmdPipelineBarrier(G_ATTN.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GAttnMergePC mpc = { G_ATTN.NH, G_ATTN.HD, M, n_tiles, first_head, head_count };
    vkCmdBindPipeline(G_ATTN.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_ATTN.p_merge.pipe);
    vkCmdBindDescriptorSets(G_ATTN.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_ATTN.p_merge.pl, 0, 1, &G_ATTN.p_merge.ds, 0, NULL);
    vkCmdPushConstants(G_ATTN.cb, G_ATTN.p_merge.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
    vkCmdDispatch(G_ATTN.cb, head_count, M, 1);

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G_ATTN.cb };
    int sub_fail = (vkEndCommandBuffer(G_ATTN.cb) != VK_SUCCESS ||
                    vkResetFences(S.dev, 1, &G_ATTN.fence) != VK_SUCCESS ||
                    vkQueueSubmit(S.q, 1, &si, G_ATTN.fence) != VK_SUCCESS);
    pthread_mutex_unlock(&g_vk_q_mu);
    if (sub_fail) {
        __atomic_store_n(&G_ATTN.faulted, 1, __ATOMIC_RELEASE);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkQueueSubmit(attn) error");
        return -2;
    }
    if (vkWaitForFences(S.dev, 1, &G_ATTN.fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
        __atomic_store_n(&G_ATTN.faulted, 1, __ATOMIC_RELEASE);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkWaitForFences(attn) timeout/error");
        return -2;
    }

    // Copy only the computed head slice [first_head .. first_head + head_count) so CPU heads stay intact!
    const float *src_all = (const float *)G_ATTN.b_out.map;
    for (uint32_t m = 0; m < M; m++) {
        size_t off = ((size_t)m * G_ATTN.NH + first_head) * G_ATTN.HD;
        memcpy(out_all + off, src_all + off, (size_t)head_count * G_ATTN.HD * sizeof(float));
    }
    if (out_ms) *out_ms = now_s() * 1e3 - t0;
    return 0;
}

// =========================================================================
// Phase 9 Experiment B/C: Valhall Shared-Expert / Dense FFN Offload
// =========================================================================
static struct {
    int      ready;
    int      faulted;
    uint32_t H, FF, max_M;
    VBuf     b_wgq, b_wgs, b_wuq, b_wus, b_wdq, b_wds;
    VBuf     b_xq, b_xs, b_og, b_ou, b_mq, b_ms, b_rscale, b_out;
    VPipe    p_gu, p_sw, p_dn;
    VkCommandBuffer cb;
    VkFence  fence;
} G_SH;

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
    // Repack row-major [N, K] -> coalesced [K/16, N, 16] and [K/32, N] FP32 scales.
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

void tripi_gpu_shared_free(void) {
    if (__atomic_load_n(&G_SH.faulted, __ATOMIC_ACQUIRE)) {
        G_SH.ready = 0;
        return;
    }
    if (S.vk_ready && S.dev) {
        pthread_mutex_lock(&g_vk_q_mu);
        if (G_SH.ready) vkDeviceWaitIdle(S.dev);
        if (G_SH.cb && S.pool) {
            vkFreeCommandBuffers(S.dev, S.pool, 1, &G_SH.cb);
            G_SH.cb = VK_NULL_HANDLE;
        }
        pthread_mutex_unlock(&g_vk_q_mu);
        if (G_SH.fence) vkDestroyFence(S.dev, G_SH.fence, NULL);
        v4_free_vpipe(&G_SH.p_gu);
        v4_free_vpipe(&G_SH.p_sw);
        v4_free_vpipe(&G_SH.p_dn);
        v4_free_vbuf(&G_SH.b_wgq); v4_free_vbuf(&G_SH.b_wgs);
        v4_free_vbuf(&G_SH.b_wuq); v4_free_vbuf(&G_SH.b_wus);
        v4_free_vbuf(&G_SH.b_wdq); v4_free_vbuf(&G_SH.b_wds);
        v4_free_vbuf(&G_SH.b_xq);  v4_free_vbuf(&G_SH.b_xs);
        v4_free_vbuf(&G_SH.b_og);  v4_free_vbuf(&G_SH.b_ou);
        v4_free_vbuf(&G_SH.b_mq);  v4_free_vbuf(&G_SH.b_ms);
        v4_free_vbuf(&G_SH.b_rscale); v4_free_vbuf(&G_SH.b_out);
    }
    memset(&G_SH, 0, sizeof(G_SH));
}

static int v4_gpu_shared_init_impl(
    const char *spv_dir, uint32_t H, uint32_t FF, uint32_t max_M,
    const int8_t *wg_q, const void *wg_s,
    const int8_t *wu_q, const void *wu_s,
    const int8_t *wd_q, const void *wd_s,
    int scales_are_f32
) {
    if (!spv_dir || H == 0 || FF == 0 || (H % 32u) != 0 || (FF % 32u) != 0 || max_M == 0) return -1;
    if (!wg_q || !wg_s || !wu_q || !wu_s || !wd_q || !wd_s) return -1;
    if (__atomic_load_n(&G_SH.faulted, __ATOMIC_ACQUIRE) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u)) return -4;
    if (ensure_vk_init() != 0) return -2;

    TriPiGpuCaps caps;
    if (tripi_gpu_query_caps(&caps) != 0 || caps.subgroup_size != 16u || !caps.has_dot_product) return -3;

    if (G_SH.ready) tripi_gpu_shared_free();
    G_SH.H = H; G_SH.FF = FF; G_SH.max_M = max_M;

    TriPiVkError vk_err;
    if (v4_mk_vbuf((size_t)FF * H,                      &G_SH.b_wgq, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)FF * (H / 32u) * sizeof(float), &G_SH.b_wgs, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)FF * H,                      &G_SH.b_wuq, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)FF * (H / 32u) * sizeof(float), &G_SH.b_wus, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)H * FF,                      &G_SH.b_wdq, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)H * (FF / 32u) * sizeof(float), &G_SH.b_wds, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] shared weight buffer init failed: %s\n", vk_err.msg);
        tripi_gpu_shared_free();
        return -1;
    }

    if (scales_are_f32) {
        v4_repack_q8_coalesced_f32s(wg_q, (const float *)wg_s, FF, H,  (int8_t *)G_SH.b_wgq.map, (float *)G_SH.b_wgs.map);
        v4_repack_q8_coalesced_f32s(wu_q, (const float *)wu_s, FF, H,  (int8_t *)G_SH.b_wuq.map, (float *)G_SH.b_wus.map);
        v4_repack_q8_coalesced_f32s(wd_q, (const float *)wd_s, H,  FF, (int8_t *)G_SH.b_wdq.map, (float *)G_SH.b_wds.map);
    } else {
        v4_repack_q8_coalesced_f16_to_f32s(wg_q, (const uint16_t *)wg_s, FF, H,  (int8_t *)G_SH.b_wgq.map, (float *)G_SH.b_wgs.map);
        v4_repack_q8_coalesced_f16_to_f32s(wu_q, (const uint16_t *)wu_s, FF, H,  (int8_t *)G_SH.b_wuq.map, (float *)G_SH.b_wus.map);
        v4_repack_q8_coalesced_f16_to_f32s(wd_q, (const uint16_t *)wd_s, H,  FF, (int8_t *)G_SH.b_wdq.map, (float *)G_SH.b_wds.map);
    }

    if (v4_mk_vbuf((size_t)max_M * H,                         &G_SH.b_xq,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * (H / 32u) * sizeof(float), &G_SH.b_xs,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * FF * sizeof(float),        &G_SH.b_og,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * FF * sizeof(float),        &G_SH.b_ou,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * FF,                        &G_SH.b_mq,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * (FF / 32u) * sizeof(float),&G_SH.b_ms,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * sizeof(float),             &G_SH.b_rscale, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * H * sizeof(float),         &G_SH.b_out,    &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] shared act buffer init failed: %s\n", vk_err.msg);
        tripi_gpu_shared_free();
        return -1;
    }

    char s_gu[512], s_sw[512], s_dn[512];
    snprintf(s_gu, sizeof(s_gu), "%s/valhall_shared_gu.spv", spv_dir);
    snprintf(s_sw, sizeof(s_sw), "%s/valhall_shared_swiglu.spv", spv_dir);
    snprintf(s_dn, sizeof(s_dn), "%s/valhall_shared_dn.spv", spv_dir);

    VBuf *bgu[8] = { &G_SH.b_wgq, &G_SH.b_wgs, &G_SH.b_wuq, &G_SH.b_wus, &G_SH.b_xq, &G_SH.b_xs, &G_SH.b_og, &G_SH.b_ou };
    VBuf *bsw[4] = { &G_SH.b_og, &G_SH.b_ou, &G_SH.b_mq, &G_SH.b_ms };
    VBuf *bdn[6] = { &G_SH.b_wdq, &G_SH.b_wds, &G_SH.b_mq, &G_SH.b_ms, &G_SH.b_rscale, &G_SH.b_out };
    if (mk_vpipe(s_gu, 8, bgu, sizeof(GShGuPC), &G_SH.p_gu, &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(s_sw, 4, bsw, sizeof(GShSwPC), &G_SH.p_sw, &vk_err) != TRIPI_VK_OK ||
        mk_vpipe(s_dn, 6, bdn, sizeof(GShDnPC), &G_SH.p_dn, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] shared pipeline init failed: %s\n", vk_err.msg);
        tripi_gpu_shared_free();
        return -1;
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = S.pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    pthread_mutex_lock(&g_vk_q_mu);
    VkResult vr = vkAllocateCommandBuffers(S.dev, &cbai, &G_SH.cb);
    pthread_mutex_unlock(&g_vk_q_mu);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkAllocateCommandBuffers(shared)", __LINE__);
        tripi_gpu_shared_free();
        return -1;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vr = vkCreateFence(S.dev, &fci, NULL, &G_SH.fence);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateFence(shared)", __LINE__);
        tripi_gpu_shared_free();
        return -1;
    }
    G_SH.ready = 1;
    return 0;
}

int tripi_gpu_shared_init(
    const char *spv_dir, uint32_t H, uint32_t FF, uint32_t max_M,
    const int8_t *wg_q, const uint16_t *wg_s,
    const int8_t *wu_q, const uint16_t *wu_s,
    const int8_t *wd_q, const uint16_t *wd_s
) {
    return v4_gpu_shared_init_impl(spv_dir, H, FF, max_M, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, 0);
}

int tripi_gpu_shared_init_f32s(
    const char *spv_dir, uint32_t H, uint32_t FF, uint32_t max_M,
    const int8_t *wg_q, const float *wg_s,
    const int8_t *wu_q, const float *wu_s,
    const int8_t *wd_q, const float *wd_s
) {
    return v4_gpu_shared_init_impl(spv_dir, H, FF, max_M, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, 1);
}

int tripi_gpu_shared_run(
    const float *x_in, const float *row_scale_opt, uint32_t M,
    float *out_y, double *out_ms
) {
    if (!G_SH.ready || !x_in || !out_y || M == 0 || M > G_SH.max_M) return -1;
    if (__atomic_load_n(&G_SH.faulted, __ATOMIC_ACQUIRE) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u)) return -2;
    double t0 = now_s() * 1e3;
    const uint32_t H = G_SH.H, FF = G_SH.FF, nb_H = H / 32u;

    int8_t *xq = (int8_t *)G_SH.b_xq.map;
    float  *xs = (float  *)G_SH.b_xs.map;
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
    if (row_scale_opt) memcpy(G_SH.b_rscale.map, row_scale_opt, (size_t)M * sizeof(float));

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    pthread_mutex_lock(&g_vk_q_mu);
    if (vkResetCommandBuffer(G_SH.cb, 0) != VK_SUCCESS ||
        vkBeginCommandBuffer(G_SH.cb, &bi) != VK_SUCCESS) {
        pthread_mutex_unlock(&g_vk_q_mu);
        __atomic_store_n(&G_SH.faulted, 1, __ATOMIC_RELEASE);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkBeginCommandBuffer(shared) error");
        return -2;
    }

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };

    GShGuPC gpc = { FF, H, M };
    vkCmdBindPipeline(G_SH.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SH.p_gu.pipe);
    vkCmdBindDescriptorSets(G_SH.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SH.p_gu.pl, 0, 1, &G_SH.p_gu.ds, 0, NULL);
    vkCmdPushConstants(G_SH.cb, G_SH.p_gu.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gpc), &gpc);
    vkCmdDispatch(G_SH.cb, (FF + 15u) / 16u, (M + 7u) / 8u, 1);

    vkCmdPipelineBarrier(G_SH.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GShSwPC spc = { FF, M };
    vkCmdBindPipeline(G_SH.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SH.p_sw.pipe);
    vkCmdBindDescriptorSets(G_SH.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SH.p_sw.pl, 0, 1, &G_SH.p_sw.ds, 0, NULL);
    vkCmdPushConstants(G_SH.cb, G_SH.p_sw.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
    vkCmdDispatch(G_SH.cb, FF / 32u, M, 1);

    vkCmdPipelineBarrier(G_SH.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GShDnPC dpc = { H, FF, M, row_scale_opt ? 1u : 0u };
    vkCmdBindPipeline(G_SH.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SH.p_dn.pipe);
    vkCmdBindDescriptorSets(G_SH.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SH.p_dn.pl, 0, 1, &G_SH.p_dn.ds, 0, NULL);
    vkCmdPushConstants(G_SH.cb, G_SH.p_dn.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
    vkCmdDispatch(G_SH.cb, (H + 15u) / 16u, (M + 7u) / 8u, 1);

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G_SH.cb };
    int sub_fail = (vkEndCommandBuffer(G_SH.cb) != VK_SUCCESS ||
                    vkResetFences(S.dev, 1, &G_SH.fence) != VK_SUCCESS ||
                    vkQueueSubmit(S.q, 1, &si, G_SH.fence) != VK_SUCCESS);
    pthread_mutex_unlock(&g_vk_q_mu);
    if (sub_fail) {
        __atomic_store_n(&G_SH.faulted, 1, __ATOMIC_RELEASE);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkQueueSubmit(shared) error");
        return -2;
    }
    if (vkWaitForFences(S.dev, 1, &G_SH.fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
        __atomic_store_n(&G_SH.faulted, 1, __ATOMIC_RELEASE);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkWaitForFences(shared) timeout/error");
        return -2;
    }

    memcpy(out_y, G_SH.b_out.map, (size_t)M * H * sizeof(float));
    if (out_ms) *out_ms = now_s() * 1e3 - t0;
    return 0;
}

// =========================================================================
// Multi-Layer Async Mali-G720 Shared-Expert Bank (Qwen4 / Qwen3.5 Overlap)
// =========================================================================
#define G_SHB_MAX_LAYERS 96

static struct {
    int             ready;
    int             in_flight;
    int             faulted;        /* 1 = quarantined after fence timeout/error; never reuse/free in-flight buffers */
    uint64_t        owner_token;    /* non-zero while actively owned by an engine */
    uint32_t        n_layers, H, FF, max_M;
    size_t          str_wq_gu, str_ws_gu, str_wq_dn, str_ws_dn;
    VBuf            b_wgq, b_wgs, b_wuq, b_wus, b_wdq, b_wds;
    VBuf            b_xq, b_xs, b_og, b_ou, b_mq, b_ms, b_rscale, b_out;
    VPipe           p_gu, p_sw, p_dn;
    VkDescriptorPool dpool;
    VkDescriptorSet ds_gu[G_SHB_MAX_LAYERS];
    VkDescriptorSet ds_dn[G_SHB_MAX_LAYERS];
    float          *gate_inp[G_SHB_MAX_LAYERS];
    uint8_t         layer_set[G_SHB_MAX_LAYERS];
    VkCommandBuffer cb;
    VkFence         fence;
} G_SHB;

static pthread_mutex_t g_shb_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t        g_shb_next_owner = 0;

static inline size_t v4_align256(size_t n) { return (n + 255u) & ~(size_t)255u; }

static TriPiVkStatus v4_mk_vpipe_only(const char *spv_path, int n_bind, uint32_t pc_bytes,
                                      VPipe *out, TriPiVkError *err) {
    tripi_vk_err_clear(err);
    if (!out || !spv_path || n_bind < 0 || n_bind > 8 || !S.dev) {
        if (err) { err->code = TRIPI_VK_ERR_INVALID_ARG; snprintf(err->msg, sizeof(err->msg), "v4_mk_vpipe_only: invalid args"); }
        return TRIPI_VK_ERR_INVALID_ARG;
    }
    uint32_t *code = NULL;
    size_t len = 0;
    TriPiVkStatus st = tripi_vk_load_spv_file(spv_path, &code, &len, err);
    if (st != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] SPIR-V load failed (%s): %s\n",
                tripi_vk_status_str(st), err ? err->msg : spv_path);
        return st;
    }
    VPipe p = {0};
    VkDescriptorSetLayoutBinding bs[8] = {0};
    for (int i = 0; i < n_bind; i++) {
        bs[i].binding = (uint32_t)i;
        bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bs[i].descriptorCount = 1;
        bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = (uint32_t)n_bind, .pBindings = bs,
    };
    VkResult vr = vkCreateDescriptorSetLayout(S.dev, &dci, NULL, &p.dsl);
    if (vr != VK_SUCCESS) {
        free(code);
        cix_vk_log(TRIPI_VK_ERR_PIPELINE, vr, "v4_mk_vpipe_only:vkCreateDescriptorSetLayout", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_PIPELINE; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreateDescriptorSetLayout failed (%d)", (int)vr); }
        return TRIPI_VK_ERR_PIPELINE;
    }
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = pc_bytes };
    VkPipelineLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &p.dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
    };
    vr = vkCreatePipelineLayout(S.dev, &lci, NULL, &p.pl);
    if (vr != VK_SUCCESS) {
        free(code);
        free_vpipe(&p);
        cix_vk_log(TRIPI_VK_ERR_PIPELINE, vr, "v4_mk_vpipe_only:vkCreatePipelineLayout", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_PIPELINE; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreatePipelineLayout failed (%d)", (int)vr); }
        return TRIPI_VK_ERR_PIPELINE;
    }

    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = len, .pCode = code };
    vr = vkCreateShaderModule(S.dev, &smci, NULL, &p.sm);
    free(code);
    if (vr != VK_SUCCESS) {
        free_vpipe(&p);
        cix_vk_log(TRIPI_VK_ERR_PIPELINE, vr, "v4_mk_vpipe_only:vkCreateShaderModule", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_PIPELINE; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreateShaderModule(%s) failed (%d)", spv_path, (int)vr); }
        return TRIPI_VK_ERR_PIPELINE;
    }

    VkComputePipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = p.sm, .pName = "main" },
        .layout = p.pl,
    };
    vr = vkCreateComputePipelines(S.dev, VK_NULL_HANDLE, 1, &pci, NULL, &p.pipe);
    if (vr != VK_SUCCESS) {
        free_vpipe(&p);
        cix_vk_log(TRIPI_VK_ERR_PIPELINE, vr, "v4_mk_vpipe_only:vkCreateComputePipelines", __LINE__);
        if (err) { err->code = TRIPI_VK_ERR_PIPELINE; err->vk_result = (int32_t)vr; snprintf(err->msg, sizeof(err->msg), "vkCreateComputePipelines(%s) failed (%d)", spv_path, (int)vr); }
        return TRIPI_VK_ERR_PIPELINE;
    }
    *out = p;
    return TRIPI_VK_OK;
}

static void v4_gpu_shared_bank_destroy_locked(void) {
    if (S.vk_ready) {
        if (G_SHB.cb && S.pool) {
            pthread_mutex_lock(&g_vk_q_mu);
            vkFreeCommandBuffers(S.dev, S.pool, 1, &G_SHB.cb);
            pthread_mutex_unlock(&g_vk_q_mu);
            G_SHB.cb = VK_NULL_HANDLE;
        }
        if (G_SHB.fence) {
            vkDestroyFence(S.dev, G_SHB.fence, NULL);
            G_SHB.fence = VK_NULL_HANDLE;
        }
        if (G_SHB.dpool) {
            vkDestroyDescriptorPool(S.dev, G_SHB.dpool, NULL);
            G_SHB.dpool = VK_NULL_HANDLE;
        }
        G_SHB.p_gu.ds = VK_NULL_HANDLE;
        G_SHB.p_sw.ds = VK_NULL_HANDLE;
        G_SHB.p_dn.ds = VK_NULL_HANDLE;
        v4_free_vpipe(&G_SHB.p_gu);
        v4_free_vpipe(&G_SHB.p_sw);
        v4_free_vpipe(&G_SHB.p_dn);
        v4_free_vbuf(&G_SHB.b_wgq); v4_free_vbuf(&G_SHB.b_wgs);
        v4_free_vbuf(&G_SHB.b_wuq); v4_free_vbuf(&G_SHB.b_wus);
        v4_free_vbuf(&G_SHB.b_wdq); v4_free_vbuf(&G_SHB.b_wds);
        v4_free_vbuf(&G_SHB.b_xq);  v4_free_vbuf(&G_SHB.b_xs);
        v4_free_vbuf(&G_SHB.b_og);  v4_free_vbuf(&G_SHB.b_ou);
        v4_free_vbuf(&G_SHB.b_mq);  v4_free_vbuf(&G_SHB.b_ms);
        v4_free_vbuf(&G_SHB.b_rscale); v4_free_vbuf(&G_SHB.b_out);
    }
    for (uint32_t l = 0; l < G_SHB_MAX_LAYERS; l++) {
        free(G_SHB.gate_inp[l]);
    }
    memset(&G_SHB, 0, sizeof(G_SHB));
}

static void v4_gpu_shared_bank_free_locked(void) {
    if (!G_SHB.ready) return;
    if (S.vk_ready) {
        if (G_SHB.in_flight && G_SHB.fence) {
            VkResult wr = vkWaitForFences(S.dev, 1, &G_SHB.fence, VK_TRUE, 5000000000ULL);
            if (wr != VK_SUCCESS) {
                /* Fence timed out or failed: GPU work may still reference buffers.
                 * Quarantine permanently instead of freeing in-flight GPU memory! */
                G_SHB.faulted = 1;
                G_SHB.ready = 0;
                G_SHB.owner_token = 0;
                cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO,
                                     "vkWaitForFences(shb_free) timeout/error");
                return;
            }
            G_SHB.in_flight = 0;
        }
        if (G_SHB.faulted) {
            G_SHB.ready = 0;
            G_SHB.owner_token = 0;
            return;
        }
        pthread_mutex_lock(&g_vk_q_mu);
        vkDeviceWaitIdle(S.dev);
        pthread_mutex_unlock(&g_vk_q_mu);
    }
    v4_gpu_shared_bank_destroy_locked();
}

static int g_vk_shutting_down = 0;

static int tripi_gpu_shared_bank_begin_shutdown(void) {
    pthread_mutex_lock(&g_shb_mu);
    if (G_SHB.owner_token != 0ULL) {
        g_vk_shutdown_deferred = 1;
        pthread_mutex_unlock(&g_shb_mu);
        return 1; /* Defer teardown until active owner releases G_SHB */
    }
    if (g_vk_shutting_down) {
        pthread_mutex_unlock(&g_shb_mu);
        return 1; /* Teardown already in progress on another thread */
    }
    g_vk_shutting_down = 1;
    if (G_SHB.ready) {
        v4_gpu_shared_bank_free_locked();
    }
    pthread_mutex_unlock(&g_shb_mu);
    return 0;
}

static void tripi_gpu_shared_bank_end_shutdown(void) {
    pthread_mutex_lock(&g_shb_mu);
    g_vk_shutting_down = 0;
    pthread_mutex_unlock(&g_shb_mu);
}

uint64_t tripi_gpu_shared_bank_owner(void) {
    pthread_mutex_lock(&g_shb_mu);
    uint64_t tok = G_SHB.owner_token;
    pthread_mutex_unlock(&g_shb_mu);
    return tok;
}

uint64_t tripi_gpu_shared_bank_claim_owner(void) {
    pthread_mutex_lock(&g_shb_mu);
    if (!G_SHB.ready || G_SHB.owner_token != 0ULL || g_vk_shutting_down) {
        pthread_mutex_unlock(&g_shb_mu);
        return 0ULL;
    }
    uint64_t tok = ++g_shb_next_owner;
    if (tok == 0ULL) tok = ++g_shb_next_owner;
    G_SHB.owner_token = tok;
    pthread_mutex_unlock(&g_shb_mu);
    return tok;
}

void tripi_gpu_shared_bank_free_owned(uint64_t owner_token) {
    int run_deferred = 0;
    pthread_mutex_lock(&g_shb_mu);
    if (owner_token == 0 || !G_SHB.ready || owner_token != G_SHB.owner_token) {
        pthread_mutex_unlock(&g_shb_mu);
        return;
    }
    v4_gpu_shared_bank_free_locked();
    if (g_vk_shutdown_deferred) {
        g_vk_shutdown_deferred = 0;
        run_deferred = 1;
    }
    pthread_mutex_unlock(&g_shb_mu);
    /* P0-2: Run deferred global CIX/Vulkan shutdown once the active owner releases G_SHB. */
    if (run_deferred) {
        tripi_shutdown();
    }
}

void tripi_gpu_shared_bank_free(void) {
    pthread_mutex_lock(&g_shb_mu);
    /* Refuse to tear down an active engine's shared-expert bank from global CIX shutdown! */
    if (!G_SHB.ready || G_SHB.owner_token != 0) {
        pthread_mutex_unlock(&g_shb_mu);
        return;
    }
    v4_gpu_shared_bank_free_locked();
    pthread_mutex_unlock(&g_shb_mu);
}

static int v4_gpu_shared_bank_init_impl(
    const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M,
    int claim_owner, uint64_t *out_token
) {
    if (out_token) *out_token = 0ULL;
    if (!spv_dir || n_layers == 0 || n_layers > G_SHB_MAX_LAYERS) return -1;
    if (H == 0 || FF == 0 || (H % 32u) != 0 || (FF % 32u) != 0 || max_M == 0) return -1;
    if (claim_owner && !out_token) return -1;

    pthread_mutex_lock(&g_shb_mu);
    if (G_SHB.faulted) {
        pthread_mutex_unlock(&g_shb_mu);
        return -4; /* Quarantined after prior GPU timeout/fault */
    }
    /* P0-2 / P0-3: Check shutting-down and live-bank state under g_shb_mu BEFORE ensure_vk_init(). */
    if (G_SHB.ready || G_SHB.owner_token != 0ULL || g_vk_shutting_down) {
        pthread_mutex_unlock(&g_shb_mu);
        return -5;
    }
    if (ensure_vk_init() != 0) {
        pthread_mutex_unlock(&g_shb_mu);
        return -2;
    }

    TriPiGpuCaps caps;
    if (tripi_gpu_query_caps(&caps) != 0 || caps.subgroup_size != 16u || !caps.has_dot_product) {
        pthread_mutex_unlock(&g_shb_mu);
        return -3;
    }
    G_SHB.n_layers = n_layers; G_SHB.H = H; G_SHB.FF = FF; G_SHB.max_M = max_M;

    const size_t sz_wq_gu = (size_t)FF * H;
    const size_t sz_ws_gu = (size_t)FF * (H / 32u) * sizeof(float);
    const size_t sz_wq_dn = (size_t)H * FF;
    const size_t sz_ws_dn = (size_t)H * (FF / 32u) * sizeof(float);
    G_SHB.str_wq_gu = v4_align256(sz_wq_gu);
    G_SHB.str_ws_gu = v4_align256(sz_ws_gu);
    G_SHB.str_wq_dn = v4_align256(sz_wq_dn);
    G_SHB.str_ws_dn = v4_align256(sz_ws_dn);

    TriPiVkError vk_err;
    if (v4_mk_vbuf(G_SHB.str_wq_gu * n_layers,               &G_SHB.b_wgq,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(G_SHB.str_ws_gu * n_layers,               &G_SHB.b_wgs,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(G_SHB.str_wq_gu * n_layers,               &G_SHB.b_wuq,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(G_SHB.str_ws_gu * n_layers,               &G_SHB.b_wus,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(G_SHB.str_wq_dn * n_layers,               &G_SHB.b_wdq,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(G_SHB.str_ws_dn * n_layers,               &G_SHB.b_wds,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * H,                        &G_SHB.b_xq,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * (H / 32u) * sizeof(float),&G_SHB.b_xs,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * FF * sizeof(float),       &G_SHB.b_og,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * FF * sizeof(float),       &G_SHB.b_ou,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * FF,                       &G_SHB.b_mq,     &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * (FF / 32u) * sizeof(float),&G_SHB.b_ms,    &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * sizeof(float),            &G_SHB.b_rscale, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf((size_t)max_M * H * sizeof(float),        &G_SHB.b_out,    &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] shared bank buffer init failed: %s\n", vk_err.msg);
        goto init_fail;
    }

    char s_gu[512], s_sw[512], s_dn[512];
    snprintf(s_gu, sizeof(s_gu), "%s/valhall_shared_gu.spv", spv_dir);
    snprintf(s_sw, sizeof(s_sw), "%s/valhall_shared_swiglu.spv", spv_dir);
    snprintf(s_dn, sizeof(s_dn), "%s/valhall_shared_dn.spv", spv_dir);

    /* P1-1: Allocate p_sw descriptor set from G_SHB.dpool (never global S.dpool) so destroy frees it cleanly. */
    if (v4_mk_vpipe_only(s_gu, 8, sizeof(GShGuPC), &G_SHB.p_gu, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vpipe_only(s_dn, 6, sizeof(GShDnPC), &G_SHB.p_dn, &vk_err) != TRIPI_VK_OK ||
        v4_mk_vpipe_only(s_sw, 4, sizeof(GShSwPC), &G_SHB.p_sw, &vk_err) != TRIPI_VK_OK) {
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
    if (vkCreateDescriptorPool(S.dev, &dpci, NULL, &G_SHB.dpool) != VK_SUCCESS) {
        goto init_fail;
    }

    {
        VkDescriptorSetAllocateInfo ai_sw = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = G_SHB.dpool, .descriptorSetCount = 1, .pSetLayouts = &G_SHB.p_sw.dsl,
        };
        if (vkAllocateDescriptorSets(S.dev, &ai_sw, &G_SHB.p_sw.ds) != VK_SUCCESS) {
            goto init_fail;
        }
        VkDescriptorBufferInfo bi_sw[4] = {
            { G_SHB.b_og.buf, 0, G_SHB.b_og.sz },
            { G_SHB.b_ou.buf, 0, G_SHB.b_ou.sz },
            { G_SHB.b_mq.buf, 0, G_SHB.b_mq.sz },
            { G_SHB.b_ms.buf, 0, G_SHB.b_ms.sz },
        };
        VkWriteDescriptorSet w_sw[4] = {0};
        for (uint32_t i = 0; i < 4u; i++) {
            w_sw[i] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = G_SHB.p_sw.ds, .dstBinding = i, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_sw[i],
            };
        }
        vkUpdateDescriptorSets(S.dev, 4u, w_sw, 0, NULL);
    }

    for (uint32_t l = 0; l < n_layers; l++) {
        VkDescriptorSetAllocateInfo ai_gu = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = G_SHB.dpool, .descriptorSetCount = 1, .pSetLayouts = &G_SHB.p_gu.dsl,
        };
        if (vkAllocateDescriptorSets(S.dev, &ai_gu, &G_SHB.ds_gu[l]) != VK_SUCCESS) {
            goto init_fail;
        }
        VkDescriptorBufferInfo bi_gu[8] = {
            { G_SHB.b_wgq.buf, l * G_SHB.str_wq_gu, sz_wq_gu },
            { G_SHB.b_wgs.buf, l * G_SHB.str_ws_gu, sz_ws_gu },
            { G_SHB.b_wuq.buf, l * G_SHB.str_wq_gu, sz_wq_gu },
            { G_SHB.b_wus.buf, l * G_SHB.str_ws_gu, sz_ws_gu },
            { G_SHB.b_xq.buf,  0, G_SHB.b_xq.sz },
            { G_SHB.b_xs.buf,  0, G_SHB.b_xs.sz },
            { G_SHB.b_og.buf,  0, G_SHB.b_og.sz },
            { G_SHB.b_ou.buf,  0, G_SHB.b_ou.sz },
        };
        VkWriteDescriptorSet w_gu[8] = {0};
        for (uint32_t i = 0; i < 8u; i++) {
            w_gu[i] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = G_SHB.ds_gu[l], .dstBinding = i, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gu[i],
            };
        }
        vkUpdateDescriptorSets(S.dev, 8u, w_gu, 0, NULL);

        VkDescriptorSetAllocateInfo ai_dn = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = G_SHB.dpool, .descriptorSetCount = 1, .pSetLayouts = &G_SHB.p_dn.dsl,
        };
        if (vkAllocateDescriptorSets(S.dev, &ai_dn, &G_SHB.ds_dn[l]) != VK_SUCCESS) {
            goto init_fail;
        }
        VkDescriptorBufferInfo bi_dn[6] = {
            { G_SHB.b_wdq.buf, l * G_SHB.str_wq_dn, sz_wq_dn },
            { G_SHB.b_wds.buf, l * G_SHB.str_ws_dn, sz_ws_dn },
            { G_SHB.b_mq.buf,     0, G_SHB.b_mq.sz },
            { G_SHB.b_ms.buf,     0, G_SHB.b_ms.sz },
            { G_SHB.b_rscale.buf, 0, G_SHB.b_rscale.sz },
            { G_SHB.b_out.buf,    0, G_SHB.b_out.sz },
        };
        VkWriteDescriptorSet w_dn[6] = {0};
        for (uint32_t i = 0; i < 6u; i++) {
            w_dn[i] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = G_SHB.ds_dn[l], .dstBinding = i, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_dn[i],
            };
        }
        vkUpdateDescriptorSets(S.dev, 6u, w_dn, 0, NULL);
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = S.pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    pthread_mutex_lock(&g_vk_q_mu);
    VkResult cbvr = vkAllocateCommandBuffers(S.dev, &cbai, &G_SHB.cb);
    pthread_mutex_unlock(&g_vk_q_mu);
    if (cbvr != VK_SUCCESS) {
        goto init_fail;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(S.dev, &fci, NULL, &G_SHB.fence) != VK_SUCCESS) {
        goto init_fail;
    }
    /* P0-3 / P1-2: Legacy init() stays unowned (owner_token=0); init_owned() atomically assigns a non-zero token. */
    uint64_t tok = 0ULL;
    if (claim_owner) {
        tok = ++g_shb_next_owner;
        if (tok == 0ULL) tok = ++g_shb_next_owner;
    }
    G_SHB.owner_token = tok;
    G_SHB.faulted = 0;
    G_SHB.ready = 1;
    if (out_token) *out_token = tok;
    pthread_mutex_unlock(&g_shb_mu);
    return 0;

init_fail:
    /* Cleanly destroy all partially allocated Vulkan resources on error exit (zero leaks) */
    v4_gpu_shared_bank_destroy_locked();
    pthread_mutex_unlock(&g_shb_mu);
    return -1;
}

int tripi_gpu_shared_bank_init(
    const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M
) {
    return v4_gpu_shared_bank_init_impl(spv_dir, n_layers, H, FF, max_M, 0, NULL);
}

int tripi_gpu_shared_bank_init_owned(
    const char *spv_dir, uint32_t n_layers, uint32_t H, uint32_t FF, uint32_t max_M,
    uint64_t *out_token
) {
    return v4_gpu_shared_bank_init_impl(spv_dir, n_layers, H, FF, max_M, 1, out_token);
}

static int v4_gpu_shared_bank_set_layer_impl(
    uint32_t layer,
    const int8_t *wg_q, const void *wg_s,
    const int8_t *wu_q, const void *wu_s,
    const int8_t *wd_q, const void *wd_s,
    const float *gate_inp_opt,
    int scales_are_f32
) {
    if (!wg_q || !wg_s || !wu_q || !wu_s || !wd_q || !wd_s) return -1;
    pthread_mutex_lock(&g_shb_mu);
    if (!G_SHB.ready || G_SHB.faulted || layer >= G_SHB.n_layers) {
        pthread_mutex_unlock(&g_shb_mu);
        return -1;
    }
    const uint32_t H = G_SHB.H, FF = G_SHB.FF;
    int8_t *dgq = (int8_t *)((uint8_t *)G_SHB.b_wgq.map + layer * G_SHB.str_wq_gu);
    float  *dgs = (float  *)((uint8_t *)G_SHB.b_wgs.map + layer * G_SHB.str_ws_gu);
    int8_t *duq = (int8_t *)((uint8_t *)G_SHB.b_wuq.map + layer * G_SHB.str_wq_gu);
    float  *dus = (float  *)((uint8_t *)G_SHB.b_wus.map + layer * G_SHB.str_ws_gu);
    int8_t *ddq = (int8_t *)((uint8_t *)G_SHB.b_wdq.map + layer * G_SHB.str_wq_dn);
    float  *dds = (float  *)((uint8_t *)G_SHB.b_wds.map + layer * G_SHB.str_ws_dn);
    if (scales_are_f32) {
        v4_repack_q8_coalesced_f32s(wg_q, (const float *)wg_s, FF, H,  dgq, dgs);
        v4_repack_q8_coalesced_f32s(wu_q, (const float *)wu_s, FF, H,  duq, dus);
        v4_repack_q8_coalesced_f32s(wd_q, (const float *)wd_s, H,  FF, ddq, dds);
    } else {
        v4_repack_q8_coalesced_f16_to_f32s(wg_q, (const uint16_t *)wg_s, FF, H,  dgq, dgs);
        v4_repack_q8_coalesced_f16_to_f32s(wu_q, (const uint16_t *)wu_s, FF, H,  duq, dus);
        v4_repack_q8_coalesced_f16_to_f32s(wd_q, (const uint16_t *)wd_s, H,  FF, ddq, dds);
    }
    free(G_SHB.gate_inp[layer]);
    G_SHB.gate_inp[layer] = NULL;
    if (gate_inp_opt) {
        G_SHB.gate_inp[layer] = (float *)malloc((size_t)H * sizeof(float));
        if (!G_SHB.gate_inp[layer]) {
            pthread_mutex_unlock(&g_shb_mu);
            return -2;
        }
        memcpy(G_SHB.gate_inp[layer], gate_inp_opt, (size_t)H * sizeof(float));
    }
    G_SHB.layer_set[layer] = 1;
    pthread_mutex_unlock(&g_shb_mu);
    return 0;
}

int tripi_gpu_shared_bank_set_layer(
    uint32_t layer,
    const int8_t *wg_q, const uint16_t *wg_s,
    const int8_t *wu_q, const uint16_t *wu_s,
    const int8_t *wd_q, const uint16_t *wd_s,
    const float *gate_inp_opt
) {
    return v4_gpu_shared_bank_set_layer_impl(layer, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, gate_inp_opt, 0);
}

int tripi_gpu_shared_bank_set_layer_f32s(
    uint32_t layer,
    const int8_t *wg_q, const float *wg_s,
    const int8_t *wu_q, const float *wu_s,
    const int8_t *wd_q, const float *wd_s,
    const float *gate_inp_opt
) {
    return v4_gpu_shared_bank_set_layer_impl(layer, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, gate_inp_opt, 1);
}

int tripi_gpu_shared_bank_submit(int layer, const float *h_in, int M_in) {
    if (!h_in || layer < 0 || M_in <= 0) return -1;
    pthread_mutex_lock(&g_shb_mu);
    if (!G_SHB.ready || G_SHB.faulted || G_SHB.in_flight ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u) ||
        (uint32_t)layer >= G_SHB.n_layers || !G_SHB.layer_set[layer] || (uint32_t)M_in > G_SHB.max_M) {
        pthread_mutex_unlock(&g_shb_mu);
        return -1;
    }

    const uint32_t M = (uint32_t)M_in, H = G_SHB.H, FF = G_SHB.FF, nb_H = H / 32u;
    int8_t *xq = (int8_t *)G_SHB.b_xq.map;
    float  *xs = (float  *)G_SHB.b_xs.map;
    const float *ginp = G_SHB.gate_inp[layer];
    float *rscale = (float *)G_SHB.b_rscale.map;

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
    pthread_mutex_lock(&g_vk_q_mu);
    if (vkResetCommandBuffer(G_SHB.cb, 0) != VK_SUCCESS ||
        vkBeginCommandBuffer(G_SHB.cb, &bi) != VK_SUCCESS) {
        pthread_mutex_unlock(&g_vk_q_mu);
        G_SHB.faulted = 1;
        pthread_mutex_unlock(&g_shb_mu);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkBeginCommandBuffer(shb) error");
        return -2;
    }

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };

    GShGuPC gpc = { FF, H, M };
    vkCmdBindPipeline(G_SHB.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SHB.p_gu.pipe);
    vkCmdBindDescriptorSets(G_SHB.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SHB.p_gu.pl, 0, 1, &G_SHB.ds_gu[layer], 0, NULL);
    vkCmdPushConstants(G_SHB.cb, G_SHB.p_gu.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gpc), &gpc);
    vkCmdDispatch(G_SHB.cb, (FF + 15u) / 16u, (M + 7u) / 8u, 1);

    vkCmdPipelineBarrier(G_SHB.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GShSwPC spc = { FF, M };
    vkCmdBindPipeline(G_SHB.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SHB.p_sw.pipe);
    vkCmdBindDescriptorSets(G_SHB.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SHB.p_sw.pl, 0, 1, &G_SHB.p_sw.ds, 0, NULL);
    vkCmdPushConstants(G_SHB.cb, G_SHB.p_sw.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
    vkCmdDispatch(G_SHB.cb, FF / 32u, M, 1);

    vkCmdPipelineBarrier(G_SHB.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);

    GShDnPC dpc = { H, FF, M, ginp ? 1u : 0u };
    vkCmdBindPipeline(G_SHB.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SHB.p_dn.pipe);
    vkCmdBindDescriptorSets(G_SHB.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_SHB.p_dn.pl, 0, 1, &G_SHB.ds_dn[layer], 0, NULL);
    vkCmdPushConstants(G_SHB.cb, G_SHB.p_dn.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
    vkCmdDispatch(G_SHB.cb, (H + 15u) / 16u, (M + 7u) / 8u, 1);

    /* Explicit compute-to-host memory barrier for b_out visibility before CPU readback */
    VkBufferMemoryBarrier bmb_host = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = G_SHB.b_out.buf,
        .offset = 0,
        .size   = (VkDeviceSize)((size_t)M * H * sizeof(float)),
    };
    vkCmdPipelineBarrier(G_SHB.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 0, NULL, 1, &bmb_host, 0, NULL);

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G_SHB.cb };
    int sub_fail = (vkEndCommandBuffer(G_SHB.cb) != VK_SUCCESS ||
                    vkResetFences(S.dev, 1, &G_SHB.fence) != VK_SUCCESS ||
                    vkQueueSubmit(S.q, 1, &si, G_SHB.fence) != VK_SUCCESS);
    pthread_mutex_unlock(&g_vk_q_mu);
    if (sub_fail) {
        G_SHB.faulted = 1;
        pthread_mutex_unlock(&g_shb_mu);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkQueueSubmit(shb) error");
        return -2;
    }
    G_SHB.in_flight = 1;
    pthread_mutex_unlock(&g_shb_mu);
    return 0;
}

int tripi_gpu_shared_bank_wait_add(int M_in, float *out_accum) {
    if (!out_accum || M_in <= 0) return -1;
    pthread_mutex_lock(&g_shb_mu);
    if (!G_SHB.ready || G_SHB.faulted || !G_SHB.in_flight || (uint32_t)M_in > G_SHB.max_M) {
        pthread_mutex_unlock(&g_shb_mu);
        return -1;
    }
    VkResult wr = vkWaitForFences(S.dev, 1, &G_SHB.fence, VK_TRUE, 5000000000ULL);
    if (wr != VK_SUCCESS) {
        /* Do NOT clear in_flight on fence error/timeout; quarantine so buffers are never reused/freed */
        G_SHB.faulted = 1;
        pthread_mutex_unlock(&g_shb_mu);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkWaitForFences(shb) timeout/error");
        return -2;
    }
    G_SHB.in_flight = 0;

    const size_t total = (size_t)M_in * G_SHB.H;
    const float *src = (const float *)G_SHB.b_out.map;
    size_t i = 0;
    for (; i + 8u <= total; i += 8u) {
        vst1q_f32(out_accum + i,      vaddq_f32(vld1q_f32(out_accum + i),      vld1q_f32(src + i)));
        vst1q_f32(out_accum + i + 4u, vaddq_f32(vld1q_f32(out_accum + i + 4u), vld1q_f32(src + i + 4u)));
    }
    for (; i < total; i++) out_accum[i] += src[i];
    pthread_mutex_unlock(&g_shb_mu);
    return 0;
}

// =========================================================================
// Anima DiT Bidirectional FP16 Flash-Attention (Mali-G720, NH=16, HD=128)
// =========================================================================
static struct {
    int      ready;
    int      faulted;
    int      in_flight;
    uint32_t NH, HD, max_M;
    VBuf     b_q, b_k, b_v, b_out;
    VPipe    p_attn;
    VkCommandBuffer cb;
    VkFence  fence;
} G_ANIMA_ATTN;

typedef struct {
    uint32_t NH, HD, M;
    float    scale;
    uint32_t q_off;
    uint32_t first_head;
} GAnimaAttnPC;

void tripi_gpu_anima_attn_free(void) {
    if (__atomic_load_n(&G_ANIMA_ATTN.faulted, __ATOMIC_ACQUIRE) || G_ANIMA_ATTN.in_flight) {
        /* Quarantine permanently if a fence/submit faulted so in-flight GPU buffers are never freed. */
        G_ANIMA_ATTN.ready = 0;
        return;
    }
    if (S.vk_ready && S.dev) {
        pthread_mutex_lock(&g_vk_q_mu);
        if (G_ANIMA_ATTN.ready) vkDeviceWaitIdle(S.dev);
        if (G_ANIMA_ATTN.cb && S.pool) {
            vkFreeCommandBuffers(S.dev, S.pool, 1, &G_ANIMA_ATTN.cb);
            G_ANIMA_ATTN.cb = VK_NULL_HANDLE;
        }
        pthread_mutex_unlock(&g_vk_q_mu);
        if (G_ANIMA_ATTN.fence) vkDestroyFence(S.dev, G_ANIMA_ATTN.fence, NULL);
        v4_free_vpipe(&G_ANIMA_ATTN.p_attn);
        v4_free_vbuf(&G_ANIMA_ATTN.b_q);
        v4_free_vbuf(&G_ANIMA_ATTN.b_k);
        v4_free_vbuf(&G_ANIMA_ATTN.b_v);
        v4_free_vbuf(&G_ANIMA_ATTN.b_out);
    }
    memset(&G_ANIMA_ATTN, 0, sizeof(G_ANIMA_ATTN));
}

int tripi_gpu_anima_attn_init(const char *spv_dir, uint32_t NH, uint32_t HD, uint32_t max_M) {
    if (!spv_dir || NH == 0 || HD != 128u || max_M == 0) return -1;
    if (__atomic_load_n(&G_ANIMA_ATTN.faulted, __ATOMIC_ACQUIRE) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u)) return -4;
    if (ensure_vk_init() != 0) return -2;

    TriPiGpuCaps caps;
    if (tripi_gpu_query_caps(&caps) != 0 || caps.subgroup_size != 16u || !caps.has_storage_16bit) return -3;

    char spv_path[512];
    snprintf(spv_path, sizeof(spv_path), "%s/valhall_anima_attn.spv", spv_dir);
    FILE *fp = fopen(spv_path, "rb");
    if (!fp) return -4;
    fclose(fp);

    if (G_ANIMA_ATTN.ready) tripi_gpu_anima_attn_free();
    G_ANIMA_ATTN.NH = NH;
    G_ANIMA_ATTN.HD = HD;
    G_ANIMA_ATTN.max_M = max_M;

    TriPiVkError vk_err;
    const size_t f16_bytes = (size_t)max_M * NH * HD * 2u;
    const size_t f32_bytes = (size_t)max_M * NH * HD * 4u;
    if (v4_mk_vbuf(f16_bytes, &G_ANIMA_ATTN.b_q,   &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(f16_bytes, &G_ANIMA_ATTN.b_k,   &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(f16_bytes, &G_ANIMA_ATTN.b_v,   &vk_err) != TRIPI_VK_OK ||
        v4_mk_vbuf(f32_bytes, &G_ANIMA_ATTN.b_out, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] anima attn buffer init failed: %s\n", vk_err.msg);
        tripi_gpu_anima_attn_free();
        return -1;
    }

    VBuf *bs[4] = { &G_ANIMA_ATTN.b_q, &G_ANIMA_ATTN.b_k, &G_ANIMA_ATTN.b_v, &G_ANIMA_ATTN.b_out };
    if (mk_vpipe(spv_path, 4, bs, sizeof(GAnimaAttnPC), &G_ANIMA_ATTN.p_attn, &vk_err) != TRIPI_VK_OK) {
        fprintf(stderr, "[tripi_gpu_v4] anima attn pipeline init failed: %s\n", vk_err.msg);
        tripi_gpu_anima_attn_free();
        return -1;
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = S.pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    pthread_mutex_lock(&g_vk_q_mu);
    VkResult vr = vkAllocateCommandBuffers(S.dev, &cbai, &G_ANIMA_ATTN.cb);
    pthread_mutex_unlock(&g_vk_q_mu);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkAllocateCommandBuffers(anima_attn)", __LINE__);
        tripi_gpu_anima_attn_free();
        return -1;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vr = vkCreateFence(S.dev, &fci, NULL, &G_ANIMA_ATTN.fence);
    if (vr != VK_SUCCESS) {
        cix_vk_log(TRIPI_VK_ERR_VK_CALL, vr, "vkCreateFence(anima_attn)", __LINE__);
        tripi_gpu_anima_attn_free();
        return -1;
    }
    G_ANIMA_ATTN.ready = 1;
    return 0;
}

int tripi_gpu_anima_attn_submit(
    const float *q_f32, const float *k_f32, const float *v_f32,
    uint32_t M, uint32_t first_head, uint32_t head_count, float scale
) {
    if (!G_ANIMA_ATTN.ready || __atomic_load_n(&G_ANIMA_ATTN.faulted, __ATOMIC_ACQUIRE) ||
        (__atomic_load_n(&g_cix_fault_mask, __ATOMIC_ACQUIRE) != 0u) ||
        G_ANIMA_ATTN.in_flight ||
        !q_f32 || !k_f32 || !v_f32 ||
        M == 0 || M > G_ANIMA_ATTN.max_M || head_count == 0 ||
        first_head + head_count > G_ANIMA_ATTN.NH) return -1;

    const uint32_t NH = G_ANIMA_ATTN.NH;
    const uint32_t HD = G_ANIMA_ATTN.HD;
    __fp16 *qd = (__fp16 *)G_ANIMA_ATTN.b_q.map;
    __fp16 *kd = (__fp16 *)G_ANIMA_ATTN.b_k.map;
    __fp16 *vd = (__fp16 *)G_ANIMA_ATTN.b_v.map;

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
    pthread_mutex_lock(&g_vk_q_mu);
    if (vkResetCommandBuffer(G_ANIMA_ATTN.cb, 0) != VK_SUCCESS ||
        vkBeginCommandBuffer(G_ANIMA_ATTN.cb, &bi) != VK_SUCCESS) {
        pthread_mutex_unlock(&g_vk_q_mu);
        __atomic_store_n(&G_ANIMA_ATTN.faulted, 1, __ATOMIC_RELEASE);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkBeginCommandBuffer(anima_attn) error");
        return -2;
    }
    GAnimaAttnPC pc = { NH, HD, M, scale_log2e, 0u, first_head };
    vkCmdBindPipeline(G_ANIMA_ATTN.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_ANIMA_ATTN.p_attn.pipe);
    vkCmdBindDescriptorSets(G_ANIMA_ATTN.cb, VK_PIPELINE_BIND_POINT_COMPUTE, G_ANIMA_ATTN.p_attn.pl,
                            0, 1, &G_ANIMA_ATTN.p_attn.ds, 0, NULL);
    vkCmdPushConstants(G_ANIMA_ATTN.cb, G_ANIMA_ATTN.p_attn.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(G_ANIMA_ATTN.cb, (M + 3u) / 4u, head_count, 1);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &G_ANIMA_ATTN.cb,
    };
    int sub_fail = (vkEndCommandBuffer(G_ANIMA_ATTN.cb) != VK_SUCCESS ||
                    vkResetFences(S.dev, 1, &G_ANIMA_ATTN.fence) != VK_SUCCESS ||
                    vkQueueSubmit(S.q, 1, &si, G_ANIMA_ATTN.fence) != VK_SUCCESS);
    pthread_mutex_unlock(&g_vk_q_mu);
    if (sub_fail) {
        __atomic_store_n(&G_ANIMA_ATTN.faulted, 1, __ATOMIC_RELEASE);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkQueueSubmit(anima_attn) error");
        return -2;
    }
    G_ANIMA_ATTN.in_flight = 1;
    return 0;
}

int tripi_gpu_anima_attn_wait(
    float *out_f32, uint32_t M, uint32_t first_head, uint32_t head_count
) {
    if (!G_ANIMA_ATTN.ready || __atomic_load_n(&G_ANIMA_ATTN.faulted, __ATOMIC_ACQUIRE) ||
        !G_ANIMA_ATTN.in_flight || !out_f32) return -1;
    VkResult wr = vkWaitForFences(S.dev, 1, &G_ANIMA_ATTN.fence, VK_TRUE, 5000000000ULL);
    if (wr != VK_SUCCESS) {
        __atomic_store_n(&G_ANIMA_ATTN.faulted, 1, __ATOMIC_RELEASE);
        cix_record_gpu_fault(CIX_DEV_GPU_ALL_BITS, CIX_FAULT_GPU_SHARED_TO, "vkWaitForFences(anima_attn) timeout/error");
        return -2;
    }
    G_ANIMA_ATTN.in_flight = 0;

    const uint32_t NH = G_ANIMA_ATTN.NH;
    const uint32_t HD = G_ANIMA_ATTN.HD;
    const float *src = (const float *)G_ANIMA_ATTN.b_out.map;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t hl = 0; hl < head_count; hl++) {
            uint32_t h = first_head + hl;
            memcpy(out_f32 + ((size_t)m * NH + h) * HD,
                   src + ((size_t)hl * M + m) * HD,
                   HD * sizeof(float));
        }
    }
    return 0;
}

int tripi_gpu_anima_attn_run(
    const float *q_f32, const float *k_f32, const float *v_f32,
    uint32_t M, float scale, float *out_f32, double *out_ms
) {
    if (!G_ANIMA_ATTN.ready || !q_f32 || !k_f32 || !v_f32 || !out_f32 ||
        M == 0 || M > G_ANIMA_ATTN.max_M) return -1;
    double t0 = now_s() * 1e3;
    if (tripi_gpu_anima_attn_submit(q_f32, k_f32, v_f32, M, 0u, G_ANIMA_ATTN.NH, scale) != 0) return -2;
    if (tripi_gpu_anima_attn_wait(out_f32, M, 0u, G_ANIMA_ATTN.NH) != 0) return -3;
    if (out_ms) *out_ms = now_s() * 1e3 - t0;
    return 0;
}

#endif // TRIPI_GPU_V4_INC
