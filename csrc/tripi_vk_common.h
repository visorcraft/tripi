/*
 * tripi_vk_common.h - Explicit TriPiVkContext Compute Handle & Shared Vulkan Layer.
 *
 * Unifies Vulkan device discovery, host-coherent buffer allocation with TriPiMemLedger
 * accounting, SPIR-V shader/pipeline loading, per-context queue mutex serialization,
 * atomic timeout/error quarantine latching, and structured error propagation (zero
 * library abort()/exit() calls) across libtripi_cix and libtripi_vision.
 *
 * Supports an injectable TriPiVkBackendOps table for deterministic host unit testing
 * (ASan+UBSan+LSan + TSan) without a live GPU or Vulkan headers.
 *
 * Note: This header intentionally omits the Vulkan SDK header so host builds
 * and cross-checks without Vulkan headers parse it cleanly. Native callers
 * include the Vulkan header before "tripi_vk_common.h" to unlock the typed
 * Vulkan handle helpers gated on VK_VERSION_1_0.
 */
#ifndef TRIPI_VK_COMMON_H
#define TRIPI_VK_COMMON_H

#include <pthread.h>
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
    TRIPI_VK_ERR_TIMEOUT     = -12,
    TRIPI_VK_ERR_QUARANTINED = -13,
    TRIPI_VK_ERR_SUBMIT      = -14,
} TriPiVkStatus;

typedef struct {
    TriPiVkStatus code;
    int32_t       vk_result; /* Underlying VkResult when applicable, else 0 */
    char          msg[256];
} TriPiVkError;

/* Optional quarantine/fault callback compatible with TriPiDevFaultReason /
 * TriPiLeaseDeviceDomain (tripi_device_lease.h) without coupling headers. */
typedef void (*TriPiVkFaultCallback)(void *user, uint32_t domain_mask,
                                     int reason, const char *detail);

typedef struct {
    bool     faulted;
    uint32_t domain_mask;
    int      reason;
    int32_t  vk_result;
    uint64_t first_fault_ns;
    uint64_t last_fault_ns;
    uint32_t fault_count;
    char     detail[128];
} TriPiVkFaultInfo;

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

/* Optional injectable backend operations (used when Vulkan SDK is absent or in unit tests).
 * Trailing v2 hooks (alloc_cmd, free_cmd, submit_wait) are optional and default to NULL. */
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
    /* Optional v2 command buffer & synchronized submit hooks */
    TriPiVkStatus (*alloc_cmd)(void *user, void *dev_handle, void **out_cmd, TriPiVkError *err);
    void          (*free_cmd)(void *user, void *dev_handle, void *cmd);
    TriPiVkStatus (*submit_wait)(void *user, void *dev_handle, void *cmd,
                                 uint64_t timeout_ns, TriPiVkError *err);
} TriPiVkBackendOps;

typedef struct {
    bool                     prefer_integrated;
    TriPiMemLedger          *ledger;     /* Optional physical memory ledger (vk_device_bytes) */
    const TriPiVkBackendOps *ops;        /* NULL = native Vulkan (when compiled with vulkan.h) */
    /* Optional v2 native initialization & quarantine configuration (zero-init safe). */
    bool                     require_integrated;      /* Fail if no INTEGRATED_GPU is present */
    bool                     enable_v13_features;     /* Query & enable VK 1.1/1.2/1.3 compute features */
    bool                     require_shader_dot_prod; /* Require VK 1.3 shaderIntegerDotProduct */
    uint32_t                 descriptor_max_sets;     /* 0 = default (256) */
    uint32_t                 descriptor_count;        /* 0 = default (1024) */
    TriPiVkFaultCallback     fault_cb;                /* Optional quarantine callback */
    void                    *fault_cb_user;
    uint32_t                 fault_domain_mask;       /* Default domain mask for auto-quarantine */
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

/* Atomic quarantine latch & fault metadata */
bool            tripi_vk_ctx_is_faulted(const TriPiVkContext *ctx);
void            tripi_vk_ctx_record_fault(TriPiVkContext *ctx, uint32_t domain_mask,
                                          int reason, int32_t vk_result, const char *detail);
void            tripi_vk_ctx_get_fault_info(const TriPiVkContext *ctx, TriPiVkFaultInfo *out);
void            tripi_vk_ctx_set_fault_callback(TriPiVkContext *ctx,
                                                TriPiVkFaultCallback cb, void *user,
                                                uint32_t default_domain_mask);

/* Per-context queue serialization mutex (strictly ordered above internal state_mu). */
int             tripi_vk_ctx_lock_queue(TriPiVkContext *ctx);
int             tripi_vk_ctx_unlock_queue(TriPiVkContext *ctx);

/* Portable command & bounded-timeout submit/wait helpers (native Vulkan & injectable ops).
 * Acquires ctx->queue_mu, rejects quarantined contexts, and latches ctx->faulted = true
 * on any submit error or timeout without freeing/reusing uncertain GPU buffers. */
TriPiVkStatus   tripi_vk_ctx_cmd_alloc(TriPiVkContext *ctx, void **out_cmd, TriPiVkError *err);
void            tripi_vk_ctx_cmd_free(TriPiVkContext *ctx, void *cmd);
TriPiVkStatus   tripi_vk_ctx_submit_wait(TriPiVkContext *ctx, void *cmd,
                                         uint64_t timeout_ns,
                                         uint32_t fault_domain_mask, int fault_reason,
                                         TriPiVkError *err);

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

#if defined(VK_VERSION_1_0)
typedef struct {
    VkInstance       inst;
    VkPhysicalDevice phys;
    VkDevice         dev;
    VkQueue          queue;
    uint32_t         queue_family;
    VkCommandPool    cpool;
    VkDescriptorPool dpool;
    pthread_mutex_t *queue_mu;
} TriPiVkNativeHandles;

TriPiVkStatus   tripi_vk_ctx_native_handles(TriPiVkContext *ctx, TriPiVkNativeHandles *out);

/* Returns matching Vulkan memory type index >= 0, or -1 on failure (never returns 0 on failure). */
int             tripi_vk_ctx_find_mem_type(const TriPiVkContext *ctx,
                                           uint32_t type_bits,
                                           VkMemoryPropertyFlags req);

/* Serialized primary command buffer & descriptor set allocation/free helpers. */
TriPiVkStatus   tripi_vk_ctx_alloc_cmd_buf(TriPiVkContext *ctx, VkCommandBuffer *out_cb,
                                           TriPiVkError *err);
void            tripi_vk_ctx_free_cmd_buf(TriPiVkContext *ctx, VkCommandBuffer *cb);
TriPiVkStatus   tripi_vk_ctx_alloc_desc_set(TriPiVkContext *ctx, VkDescriptorSetLayout dsl,
                                            VkDescriptorSet *out_ds, TriPiVkError *err);
void            tripi_vk_ctx_free_desc_set(TriPiVkContext *ctx, VkDescriptorSet *ds);

/* Native fence submit & bounded-timeout wait helpers.
 * - submit_wait_native acquires ctx->queue_mu across reset+submit+wait (if fence == VK_NULL_HANDLE,
 *   uses the context's internal submit fence).
 * - submit_async_native acquires ctx->queue_mu across reset (when fence != VK_NULL_HANDLE) +
 *   submit only, allowing concurrent CPU/NPU overlap before calling wait_fence_native on the
 *   caller's dedicated VkFence (or polling a GPU completion flag when fence == VK_NULL_HANDLE).
 * Any submit/reset/wait error or timeout latches ctx->faulted = true and invokes fault_cb. */
TriPiVkStatus   tripi_vk_ctx_submit_wait_native(TriPiVkContext *ctx,
                                                VkCommandBuffer cb,
                                                VkFence fence,
                                                uint64_t timeout_ns,
                                                bool spin_poll,
                                                uint32_t fault_domain_mask,
                                                int fault_reason,
                                                TriPiVkError *err);
TriPiVkStatus   tripi_vk_ctx_submit_async_native(TriPiVkContext *ctx,
                                                 VkCommandBuffer cb,
                                                 VkFence fence,
                                                 uint32_t fault_domain_mask,
                                                 int fault_reason,
                                                 TriPiVkError *err);
TriPiVkStatus   tripi_vk_ctx_wait_fence_native(TriPiVkContext *ctx,
                                               VkFence fence,
                                               uint64_t timeout_ns,
                                               bool spin_poll,
                                               uint32_t fault_domain_mask,
                                               int fault_reason,
                                               TriPiVkError *err);
#endif /* defined(VK_VERSION_1_0) */

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_VK_COMMON_H */
