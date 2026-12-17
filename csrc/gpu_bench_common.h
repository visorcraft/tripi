#ifndef TRIPI_GPU_BENCH_COMMON_H
#define TRIPI_GPU_BENCH_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define GPU_BENCH_VK_CHECK(x) do { \
    VkResult r_ = (x); \
    if (r_) { \
        fprintf(stderr, "VK ERR %d at line %d\n", r_, __LINE__); \
        exit(1); \
    } \
} while (0)

static inline double gpu_bench_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *map;
    size_t sz;
} GpuBenchBuf;

typedef struct {
    VkShaderModule sm;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    VkDescriptorSet ds;
} GpuBenchPipe;

typedef struct {
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue q;
    uint32_t qf;
    VkCommandPool pool;
    VkDescriptorPool dpool;
    VkFence fence;
} GpuBenchVk;

void gpu_bench_vk_init(GpuBenchVk *vk, uint32_t desc_count, uint32_t max_sets,
                       int create_fence, int verbose);

GpuBenchBuf gpu_bench_buf_create(VkDevice dev, size_t sz,
                                 VkBufferUsageFlags usage,
                                 uint32_t mem_type_index, int map_memory);

void gpu_bench_buf_destroy(VkDevice dev, GpuBenchBuf *b);

GpuBenchPipe gpu_bench_pipe_create(VkDevice dev, VkDescriptorPool dpool,
                                   const char *spv_path, int num_bufs,
                                   GpuBenchBuf *const *bufs,
                                   uint32_t push_const_bytes);

#endif /* TRIPI_GPU_BENCH_COMMON_H */
