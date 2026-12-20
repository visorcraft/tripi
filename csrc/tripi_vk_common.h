/*
 * tripi_vk_common.h - R8 Shared Vulkan Device / Buffer / Shader Layer.
 *
 * Unifies Vulkan device discovery, host-coherent buffer allocation, SPIR-V shader/pipeline
 * loading, and structured error propagation (zero library abort()/exit() calls) across
 * libtripi_cix and libtripi_vision. Supports an injectable ops table for deterministic
 * host unit testing without a live GPU.
 */
#ifndef TRIPI_VK_COMMON_H
#define TRIPI_VK_COMMON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_planner.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_VK_SPIRV_MAGIC   0x07230203u
#define TRIPI_VK_MAX_SPV_BYTES (16u * 1024u * 1024u)
#define TRIPI_VK_MAX_BINDINGS  16

typedef enum {
    TRIPI_VK_OK              =  0,
    TRIPI_VK_ERR_INVALID_ARG = -1,
    TRIPI_VK_ERR_NO_VULKAN   = -2,
    TRIPI_VK_ERR_NO_DEVICE   = -3,
    TRIPI_VK_ERR_NO_QUEUE    = -4,
    TRIPI_VK_ERR_OOM         = -5,
    TRIPI_VK_ERR_NO_MEM_TYPE = -6,
    TRIPI_VK_ERR_MAP_FAILED  = -7,
    TRIPI_VK_ERR_SPV_IO      = -8,
    TRIPI_VK_ERR_SPV_INVALID = -9,
    TRIPI_VK_ERR_PIPELINE    = -10,
    TRIPI_VK_ERR_VK_CALL     = -11,
} TriPiVkStatus;

typedef struct {
    TriPiVkStatus code;
    int32_t       vk_result; /* Underlying VkResult when code == TRIPI_VK_ERR_VK_CALL, else 0 */
    char          msg[256];
} TriPiVkError;

typedef struct {
    char     device_name[128];
    uint32_t api_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t compute_queue_family;
    uint32_t subgroup_size;
    uint64_t coherent_heap_bytes;
    bool     prefer_integrated;
} TriPiVkDeviceInfo;

typedef struct {
    void     *handle_buf;  /* VkBuffer or backend handle */
    void     *handle_mem;  /* VkDeviceMemory or backend handle */
    void     *mapped;      /* Host-visible mapped pointer */
    size_t    size_bytes;
    size_t    alloc_bytes; /* Actual backing allocation size charged to ledger */
} TriPiVkBuffer;

typedef struct {
    void     *handle_dsl;  /* VkDescriptorSetLayout */
    void     *handle_pl;   /* VkPipelineLayout */
    void     *handle_sm;   /* VkShaderModule */
    void     *handle_pipe; /* VkPipeline */
    void     *handle_ds;   /* Optional bound VkDescriptorSet */
    int       n_bindings;
    uint32_t  push_const_bytes;
} TriPiVkPipeline;

/* Optional injectable backend operations (used when Vulkan SDK is absent or in unit tests). */
typedef struct {
    void *user;
    TriPiVkStatus (*init_device)(void *user, bool prefer_integrated, TriPiVkDeviceInfo *out_info,
                                 void **out_dev_handle, TriPiVkError *err);
    void          (*destroy_device)(void *user, void *dev_handle);
    TriPiVkStatus (*alloc_buffer)(void *user, void *dev_handle, size_t size_bytes,
                                  TriPiVkBuffer *out_buf, TriPiVkError *err);
    void          (*free_buffer)(void *user, void *dev_handle, TriPiVkBuffer *buf);
    TriPiVkStatus (*create_pipeline)(void *user, void *dev_handle,
                                     const uint32_t *spv_words, size_t spv_bytes,
                                     int n_bindings, const TriPiVkBuffer *const *bindings,
                                     uint32_t push_const_bytes,
                                     TriPiVkPipeline *out_pipe, TriPiVkError *err);
    void          (*destroy_pipeline)(void *user, void *dev_handle, TriPiVkPipeline *pipe);
} TriPiVkBackendOps;

typedef struct {
    bool                     prefer_integrated;
    TriPiMemLedger          *ledger;     /* Optional physical memory ledger (vk_device_bytes) */
    const TriPiVkBackendOps *ops;        /* NULL = native Vulkan (when compiled with vulkan.h) */
} TriPiVkContextConfig;

typedef struct TriPiVkContext TriPiVkContext;

void            tripi_vk_err_clear(TriPiVkError *err);
const char     *tripi_vk_status_str(TriPiVkStatus code);

/* Load and validate a SPIR-V binary file (4-byte aligned, magic 0x07230203, <= 16 MiB).
 * Caller frees *out_words via free(). Never calls abort(). */
TriPiVkStatus   tripi_vk_load_spv_file(const char *spv_path, uint32_t **out_words,
                                       size_t *out_bytes, TriPiVkError *err);

/* Context lifecycle */
TriPiVkStatus   tripi_vk_ctx_create(const TriPiVkContextConfig *cfg,
                                    TriPiVkContext **out_ctx, TriPiVkError *err);
void            tripi_vk_ctx_destroy(TriPiVkContext *ctx);
void            tripi_vk_ctx_device_info(const TriPiVkContext *ctx, TriPiVkDeviceInfo *out);
uint64_t        tripi_vk_ctx_allocated_bytes(const TriPiVkContext *ctx);

/* Host-coherent storage buffer lifecycle (updates ledger->vk_device_bytes if attached). */
TriPiVkStatus   tripi_vk_buf_create(TriPiVkContext *ctx, size_t size_bytes,
                                    TriPiVkBuffer *out_buf, TriPiVkError *err);
void            tripi_vk_buf_destroy(TriPiVkContext *ctx, TriPiVkBuffer *buf);

/* Compute pipeline creation from a SPIR-V path (never aborts on I/O, corrupt SPV, or VK errors). */
TriPiVkStatus   tripi_vk_pipe_create_from_file(TriPiVkContext *ctx, const char *spv_path,
                                               int n_bindings, const TriPiVkBuffer *const *bindings,
                                               uint32_t push_const_bytes,
                                               TriPiVkPipeline *out_pipe, TriPiVkError *err);
void            tripi_vk_pipe_destroy(TriPiVkContext *ctx, TriPiVkPipeline *pipe);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_VK_COMMON_H */
