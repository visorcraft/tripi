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

static void free_vbuf(VBuf *b) {
    if (b->mem) { vkUnmapMemory(dev, b->mem); vkFreeMemory(dev, b->mem, NULL); }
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
    if (fread(code, 1, len, f) != len) { fprintf(stderr, "short read %s\n", spv); exit(1); }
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
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            phys = devs[i];
            printf("GPU: %s (driver 0x%x, api %u.%u.%u)\n", p.deviceName, p.driverVersion,
                   VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
            break;
        }
    }
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    VkQueueFamilyProperties qps[8]; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qps);
    for (uint32_t i = 0; i < nq; i++) {
        if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qf = i;
            printf("Queue family %u: count=%u flags=0x%x\n", i, qps[i].queueCount, qps[i].queueFlags);
            break;
        }
    }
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
    VkDescriptorPoolSize dps = { .type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=256 };
    VkDescriptorPoolCreateInfo dpci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets=64, .poolSizeCount=1, .pPoolSizes=&dps };
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
    VkFenceCreateInfo fci = { .sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
}

// =========================================================================
// BENCH 1: Pure PanVK submit + completion latency (3 wait methods)
// =========================================================================
static void bench_submit_latency(void) {
    printf("\n=== [1] PANVK SUBMIT + COMPLETION LATENCY (empty 1-thread shader) ===\n");
    VBuf bflag = mk_vbuf(64);
    volatile uint32_t *flag = (volatile uint32_t *)bflag.map;
    *flag = 0;
    VBuf *arr[1] = { &bflag };
    char spv_nop[1280];
    if (!tripi_resolve_spv_file(NULL, "valhall_nop.spv", spv_nop, sizeof(spv_nop))) {
        fprintf(stderr, "SPIR-V shader dir not found (set TRIPI_SPV_DIR)\n");
        exit(1);
    }
    VPipe p_nop = mk_vpipe(spv_nop, 1, arr, 4);

    VkCommandBuffer cbs[2];
    VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=2 };
    VK_CHECK(vkAllocateCommandBuffers(dev, &ai, cbs));

    for (uint32_t k = 0; k < 2; k++) {
        VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cbs[k], &bi));
        vkCmdBindPipeline(cbs[k], VK_PIPELINE_BIND_POINT_COMPUTE, p_nop.pipe);
        vkCmdBindDescriptorSets(cbs[k], VK_PIPELINE_BIND_POINT_COMPUTE, p_nop.pl, 0, 1, &p_nop.ds, 0, NULL);
        uint32_t seq = k + 1;
        vkCmdPushConstants(cbs[k], p_nop.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &seq);
        vkCmdDispatch(cbs[k], 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cbs[k]));
    }

    VkSubmitInfo sbi0 = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cbs[0] };
    // Warmup
    for (int w = 0; w < 20; w++) {
        VK_CHECK(vkQueueSubmit(q, 1, &sbi0, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));
    }

    int N = 200;
    // Method A: vkWaitForFences (blocking kernel wait)
    double t0 = now_s();
    for (int i = 0; i < N; i++) {
        VK_CHECK(vkQueueSubmit(q, 1, &sbi0, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));
    }
    double us_fence = (now_s() - t0) * 1e6 / N;

    // Method B: vkGetFenceStatus spin-poll
    t0 = now_s();
    for (int i = 0; i < N; i++) {
        VK_CHECK(vkQueueSubmit(q, 1, &sbi0, fence));
        while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) {}
        VK_CHECK(vkResetFences(dev, 1, &fence));
    }
    double us_poll = (now_s() - t0) * 1e6 / N;

    // Method C: Coherent flag spin-poll (NO fence, NO reset!)
    *flag = 0;
    double sub_sum = 0.0;
    t0 = now_s();
    for (int i = 0; i < N; i++) {
        uint32_t want = (uint32_t)((i & 1) + 1);
        VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cbs[i & 1] };
        double ts0 = now_s();
        VK_CHECK(vkQueueSubmit(q, 1, &sbi, VK_NULL_HANDLE));
        sub_sum += (now_s() - ts0) * 1e6;
        while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != want) {}
    }
    double us_coh = (now_s() - t0) * 1e6 / N;
    vkQueueWaitIdle(q);

    printf("  Method A (vkWaitForFences)      : %6.1f us/submit\n", us_fence);
    printf("  Method B (vkGetFenceStatus spin): %6.1f us/submit\n", us_poll);
    printf("  Method C (coherent flag spin)   : %6.1f us/submit (vkQueueSubmit alone: %.1f us)\n", us_coh, sub_sum / N);

    vkFreeCommandBuffers(dev, pool, 2, cbs);
    free_vbuf(&bflag);
}

// =========================================================================
// BENCH 2: Q4_g128 GEMM (IDOT vs FP16) on Gemma 4 E2B gu & dn shapes
// =========================================================================
static void pack_q4_g128_test(uint32_t N, uint32_t K, const uint8_t *u_nk, const __fp16 *s_ng, uint32_t *wq_dst, __fp16 *ws_dst) {
    // wq_dst layout: uvec4[(K/128)*4, N] -> uint[(K/128)*4 * N * 4]
    // Each uvec4 has 4 uints = 16 bytes; byte j in [0..15] packs u[s*32+j] | (u[s*32+16+j]<<4)
    uint32_t ng = K / 128;
    for (uint32_t g = 0; g < ng; g++) {
        for (uint32_t n = 0; n < N; n++) {
            ws_dst[g * N + n] = s_ng[n * ng + g];
            for (uint32_t s = 0; s < 4; s++) {
                const uint8_t *src = u_nk + (size_t)n * K + g * 128 + s * 32;
                uint8_t *dst = (uint8_t *)(wq_dst + ((size_t)(g * 4 + s) * N + n) * 4);
                for (int j = 0; j < 16; j++) {
                    dst[j] = (uint8_t)((src[j] & 15) | ((src[16 + j] & 15) << 4));
                }
            }
        }
    }
}

static void bench_q4_gemm_shape(const char *label, uint32_t N, uint32_t K, const uint32_t *Ms, int nM, uint32_t SK) {
    printf("\n=== [2] %s [N=%u, K=%u, SK=%u] (W=%.2f MB) ===\n",
           label, N, K, SK, ((double)N * K * 0.515625) / (1024.0 * 1024.0));
    uint32_t ng = K / 128;
    uint32_t maxM = 48;

    VBuf bwq   = mk_vbuf((size_t)N * K / 2);
    VBuf bws   = mk_vbuf((size_t)N * ng * 2);
    VBuf bxq   = mk_vbuf((size_t)maxM * K);
    VBuf bxs   = mk_vbuf((size_t)maxM * ng * 8);
    VBuf bxf   = mk_vbuf((size_t)maxM * K * 2);
    VBuf bout  = mk_vbuf((size_t)SK * maxM * N * 4);

    // Deterministic weights & activations + exact CPU reference for first 8 cols & rows
    uint8_t *u_nk = malloc((size_t)N * K);
    __fp16  *s_ng = malloc((size_t)N * ng * 2);
    for (size_t i = 0; i < (size_t)N * K; i++) u_nk[i] = (uint8_t)((i * 7 + 3) % 15 + 1); // 1..15
    for (size_t i = 0; i < (size_t)N * ng; i++) s_ng[i] = (__fp16)(0.02f + 0.005f * (float)(i % 5));
    pack_q4_g128_test(N, K, u_nk, s_ng, (uint32_t *)bwq.map, (__fp16 *)bws.map);

    int8_t *xq = (int8_t *)bxq.map;
    float  *xs = (float  *)bxs.map;
    __fp16 *xf = (__fp16 *)bxf.map;
    float  *xf32 = malloc((size_t)maxM * K * 4);
    for (uint32_t m = 0; m < maxM; m++) {
        for (uint32_t g = 0; g < ng; g++) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 128; j++) {
                uint32_t k = g * 128 + j;
                float v = sinf((float)(m * 31 + k * 13 + 5)) * 1.5f;
                xf32[(size_t)m * K + k] = v;
                xf[(size_t)m * K + k] = (__fp16)v;
                float av = fabsf(v); if (av > amax) amax = av;
            }
            float sc = amax / 127.0f + 1e-12f;
            float inv = 1.0f / sc;
            int32_t ssum = 0;
            for (uint32_t j = 0; j < 128; j++) {
                uint32_t k = g * 128 + j;
                int qi = (int)lrintf(xf32[(size_t)m * K + k] * inv);
                if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
                xq[(size_t)m * K + k] = (int8_t)qi;
                ssum += qi;
            }
            xs[((size_t)m * ng + g) * 2 + 0] = sc;
            xs[((size_t)m * ng + g) * 2 + 1] = -8.0f * (float)ssum * sc;
        }
    }

    // Reference y[m, n] for m in 0..maxM, n in 0..8
    float ref[48][8];
    for (uint32_t m = 0; m < maxM; m++) {
        for (uint32_t n = 0; n < 8; n++) {
            double acc = 0.0;
            for (uint32_t g = 0; g < ng; g++) {
                double wsc = (double)(float)s_ng[n * ng + g];
                for (uint32_t j = 0; j < 128; j++) {
                    uint32_t k = g * 128 + j;
                    double w = ((double)u_nk[(size_t)n * K + k] - 8.0) * wsc;
                    acc += w * (double)xf32[(size_t)m * K + k];
                }
            }
            ref[m][n] = (float)acc;
        }
    }
    free(u_nk); free(s_ng); free(xf32);

    VBuf *arr_i[5] = { &bwq, &bws, &bxq, &bxs, &bout };
    VBuf *arr_f[4] = { &bwq, &bws, &bxf, &bout };
    char spv_idot[1280], spv_fp16[1280];
    if (!tripi_resolve_spv_file(NULL, "valhall_q4_g128_idot.spv", spv_idot, sizeof(spv_idot)) ||
        !tripi_resolve_spv_file(NULL, "valhall_q4_g128_fp16.spv", spv_fp16, sizeof(spv_fp16))) {
        fprintf(stderr, "SPIR-V shader dir not found (set TRIPI_SPV_DIR)\n");
        exit(1);
    }
    VPipe p_idot = mk_vpipe(spv_idot, 5, arr_i, 16);
    VPipe p_fp16 = mk_vpipe(spv_fp16, 4, arr_f, 16);

    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo ai = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1 };
    VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));

    for (int mi = 0; mi < nM; mi++) {
        uint32_t M = Ms[mi];
        double ops = 2.0 * (double)M * N * K;
        double bytes = (double)N * K * 0.515625 + (double)M * N * 4.0;

        for (int mode = 0; mode < 2; mode++) {
            VPipe *vp = (mode == 0) ? &p_idot : &p_fp16;
            const char *mname = (mode == 0) ? "IDOT" : "FP16";

            VK_CHECK(vkResetCommandBuffer(cb, 0));
            VkCommandBufferBeginInfo bi = { .sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vp->pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vp->pl, 0, 1, &vp->ds, 0, NULL);
            uint32_t pc[4] = { N, K, M, SK };
            vkCmdPushConstants(cb, vp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, (N + 63) / 64, 1, SK);
            VK_CHECK(vkEndCommandBuffer(cb));

            VkSubmitInfo sbi = { .sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cb };
            for (int w = 0; w < 5; w++) {
                VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence));
                VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
                VK_CHECK(vkResetFences(dev, 1, &fence));
            }

            // Accuracy check (sum across SK partials)
            float max_err = 0.0f;
            const float *oy = (const float *)bout.map;
            for (uint32_t m = 0; m < M; m++) {
                for (uint32_t n = 0; n < 8; n++) {
                    float v = 0.0f;
                    for (uint32_t sk = 0; sk < SK; sk++) v += oy[(size_t)(sk * M + m) * N + n];
                    float e = fabsf(v - ref[m][n]);
                    if (e > max_err) max_err = e;
                }
            }

            int iters = (ops > 5e8) ? 20 : 40;
            double t0 = now_s();
            for (int it = 0; it < iters; it++) {
                VK_CHECK(vkQueueSubmit(q, 1, &sbi, fence));
                while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) {}
                VK_CHECK(vkResetFences(dev, 1, &fence));
            }
            double ms = (now_s() - t0) * 1e3 / iters;
            printf("  M=%2u %-4s (%3ux%u WGs): %6.3f ms | %6.1f GOPS | %5.2f GB/s | max_err=%.4f\n",
                   M, mname, (N + 63) / 64, SK, ms, ops / (ms * 1e6), bytes / (ms * 1e6), max_err);
        }
    }

    vkFreeCommandBuffers(dev, pool, 1, &cb);
    free_vbuf(&bwq); free_vbuf(&bws); free_vbuf(&bxq); free_vbuf(&bxs); free_vbuf(&bxf); free_vbuf(&bout);
}

int main(void) {
    // Pin host to big core cpu11 for clean submit timing
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(11, &cs);
    sched_setaffinity(0, sizeof(cs), &cs);

    init_vk();
    bench_submit_latency();

    uint32_t Ms_all[4] = { 8, 12, 24, 48 };
    bench_q4_gemm_shape("gu_L15 full",   24576, 1536, Ms_all, 4, 1);
    bench_q4_gemm_shape("gu_L15 33pct",   8192, 1536, Ms_all, 4, 1);
    bench_q4_gemm_shape("gu_L15 25pct",   6144, 1536, Ms_all, 4, 1);
    bench_q4_gemm_shape("gu_L15 17pct",   4096, 1536, Ms_all, 4, 1);
    bench_q4_gemm_shape("dn_L15 50pct SK=4", 768, 12288, Ms_all, 4, 4);
    bench_q4_gemm_shape("dn_L15 50pct SK=8", 768, 12288, Ms_all, 4, 8);
    bench_q4_gemm_shape("dn_L15 33pct SK=8", 512, 12288, Ms_all, 4, 8);
    bench_q4_gemm_shape("head 25pct",    65536, 1536, Ms_all, 2, 1);

    vkDeviceWaitIdle(dev);
    return 0;
}
