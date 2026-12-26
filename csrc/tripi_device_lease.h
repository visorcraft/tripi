/*
 * tripi_device_lease.h - Process-wide per-domain accelerator reservation, ownership,
 *                        in-flight job tracking, deferred shared-bank teardown,
 *                        and timeout quarantine registry (S2 / Phase 3A-3).
 *
 * Isolation & safety contracts:
 *   - Multiple independent CPU-only engines (TRIPI_LEASE_DEV_CPU) may hold
 *     concurrent leases (unlimited CPU co-residency).
 *   - Independent per-domain ownership across the 4 physical hardware classes:
 *       1. NPU:         TRIPI_LEASE_DEV_NPU
 *       2. GPU:         TRIPI_LEASE_DEV_GPU_HEAD | TRIPI_LEASE_DEV_GPU_CHAIN |
 *                       TRIPI_LEASE_DEV_GPU_VISION | TRIPI_LEASE_DEV_GPU_AUX
 *       3. SHARED_BANK: TRIPI_LEASE_DEV_GPU_SHARED (independent shared-bank token +
 *                       deferred Vulkan shared-bank teardown window)
 *       4. VPU:         TRIPI_LEASE_DEV_VPU
 *     Disjoint domains coexist simultaneously (e.g., Model A on NPU + Model B on
 *     GPU + Model C on VPU). Only overlapping classes (or GPU/SHARED_BANK during
 *     Vulkan shared-bank teardown) conflict with TRIPI_DEV_LEASE_ERR_BUSY.
 *   - Quarantined accelerator domains (after GPU mid-chain timeout, GPU head
 *     timeout, vision GPU timeout, NPU fault, VPU fault, or teardown hang) are
 *     permanently blocked from reacquisition for the lifetime of the process,
 *     strictly isolated per domain (faulting GPU never blocks NPU, VPU, or CPU).
 *   - Library code never calls abort() or exit(); all failures return typed
 *     TriPiDevLeaseStatus codes and leave registry state consistent.
 */
#ifndef TRIPI_DEVICE_LEASE_H
#define TRIPI_DEVICE_LEASE_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bitmask of logical compute / accelerator domains managed by the registry. */
typedef enum {
    TRIPI_LEASE_DEV_NONE       = 0u,
    TRIPI_LEASE_DEV_CPU        = (1u << 0),
    TRIPI_LEASE_DEV_NPU        = (1u << 1),
    TRIPI_LEASE_DEV_GPU_HEAD   = (1u << 2),
    TRIPI_LEASE_DEV_GPU_SHARED = (1u << 3),
    TRIPI_LEASE_DEV_GPU_CHAIN  = (1u << 4),
    TRIPI_LEASE_DEV_GPU_VISION = (1u << 5),
    TRIPI_LEASE_DEV_GPU_AUX    = (1u << 6), /* Auxiliary GPU compute (ZAYA / Anima / Ideogram4) */
    TRIPI_LEASE_DEV_VPU        = (1u << 7),
} TriPiLeaseDeviceDomain;

#define TRIPI_LEASE_DEV_GPU_MASK   (TRIPI_LEASE_DEV_GPU_HEAD | TRIPI_LEASE_DEV_GPU_SHARED | \
                                    TRIPI_LEASE_DEV_GPU_CHAIN | TRIPI_LEASE_DEV_GPU_VISION | TRIPI_LEASE_DEV_GPU_AUX)
#define TRIPI_LEASE_DEV_ACCEL_MASK (TRIPI_LEASE_DEV_NPU | TRIPI_LEASE_DEV_GPU_MASK | TRIPI_LEASE_DEV_VPU)
#define TRIPI_LEASE_DEV_ALL_MASK   (TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_ACCEL_MASK)

/* Independent physical hardware reservation class masks (Phase 3A-3). */
#define TRIPI_LEASE_DEV_CLASS_NPU_MASK         (TRIPI_LEASE_DEV_NPU)
#define TRIPI_LEASE_DEV_CLASS_GPU_MASK         (TRIPI_LEASE_DEV_GPU_HEAD | TRIPI_LEASE_DEV_GPU_CHAIN | \
                                                TRIPI_LEASE_DEV_GPU_VISION | TRIPI_LEASE_DEV_GPU_AUX)
#define TRIPI_LEASE_DEV_CLASS_SHARED_BANK_MASK (TRIPI_LEASE_DEV_GPU_SHARED)
#define TRIPI_LEASE_DEV_CLASS_VPU_MASK         (TRIPI_LEASE_DEV_VPU)

#define TRIPI_DEV_DOMAIN_BITS 8
#define TRIPI_DEV_LEASE_MAX_OWNERS 64

typedef enum {
    TRIPI_DEV_LEASE_OK              =  0,
    TRIPI_DEV_LEASE_ERR_INVAL       = -1,
    TRIPI_DEV_LEASE_ERR_BUSY        = -2,
    TRIPI_DEV_LEASE_ERR_QUARANTINED = -3,
    TRIPI_DEV_LEASE_ERR_INFLIGHT    = -4,
    TRIPI_DEV_LEASE_ERR_NOT_OWNER   = -5,
    TRIPI_DEV_LEASE_ERR_TIMEOUT     = -6,
} TriPiDevLeaseStatus;

typedef enum {
    TRIPI_DEV_FAULT_NONE = 0,
    TRIPI_DEV_FAULT_GPU_CHAIN_TIMEOUT,
    TRIPI_DEV_FAULT_GPU_HEAD_TIMEOUT,
    TRIPI_DEV_FAULT_GPU_SHARED_TIMEOUT,
    TRIPI_DEV_FAULT_GPU_VISION_TIMEOUT,
    TRIPI_DEV_FAULT_GPU_AUX_TIMEOUT,
    TRIPI_DEV_FAULT_NPU_TIMEOUT,
    TRIPI_DEV_FAULT_VPU_TIMEOUT,
    TRIPI_DEV_FAULT_TEARDOWN_HANG,
    TRIPI_DEV_FAULT_HW_ERROR,
} TriPiDevFaultReason;

typedef struct {
    bool                quarantined;
    TriPiDevFaultReason reason;
    uint64_t            first_fault_ns;
    uint64_t            last_fault_ns;
    uint32_t            fault_count;
    char                detail[128];
} TriPiDevFaultInfo;

typedef struct {
    uint64_t id;
    uint32_t domains;
    uint32_t inflight_jobs;
    bool     active;
    bool     tearing_down;
    char     owner_tag[64];
} TriPiDevLeaseOwnerSlot;

typedef struct TriPiDeviceLeaseRegistry {
    pthread_mutex_t        mu;
    pthread_cond_t         cv;
    bool                   initialized;
    uint64_t               next_lease_id;
    uint64_t               next_shb_token;
    uint64_t               accel_owner_id;       /* Legacy summary: first active accel owner ID (0 if none) */
    uint32_t               active_accel_domains; /* Bitwise OR of all active accelerated domains */
    uint32_t               active_cpu_owners;
    uint64_t               shared_bank_owner_id; /* Active shared-bank token holder */
    uint64_t               shared_bank_token;
    bool                   vk_shutdown_deferred;
    bool                   vk_shutting_down;
    uint32_t               quarantined_mask;
    TriPiDevFaultInfo      faults[TRIPI_DEV_DOMAIN_BITS];
    TriPiDevLeaseOwnerSlot owners[TRIPI_DEV_LEASE_MAX_OWNERS];
    /* Independent per-domain hardware class owners (Phase 3A-3) */
    uint64_t               npu_owner_id;
    uint64_t               gpu_owner_id;
    uint64_t               gpu_shared_owner_id;
    uint64_t               vpu_owner_id;
    uint32_t               active_accel_owners;
} TriPiDeviceLeaseRegistry;

typedef struct {
    TriPiDeviceLeaseRegistry *registry; /* NULL means process-wide singleton */
    uint64_t                  id;
    uint32_t                  domains;
    bool                      active;
} TriPiDeviceLease;

typedef struct {
    uint32_t active_cpu_owners;
    uint32_t active_accel_owners;
    uint64_t accel_owner_id;
    uint32_t active_accel_domains;
    uint32_t total_inflight_jobs;
    uint64_t shared_bank_owner_id;
    bool     vk_shutdown_deferred;
    bool     vk_shutting_down;
    uint32_t quarantined_mask;
    /* Independent per-domain owner IDs (Phase 3A-3 append-only) */
    uint64_t npu_owner_id;
    uint64_t gpu_owner_id;
    uint64_t gpu_shared_owner_id;
    uint64_t vpu_owner_id;
} TriPiDevLeaseSnapshot;

/* Weak linkage when consumed by partial-linkage host unit tests that do not
 * compile tripi_device_lease.c; strongly defined in tripi_device_lease.c. */
#if defined(__GNUC__) && !defined(TRIPI_DEVICE_LEASE_IMPL)
#define TRIPI_DEV_LEASE_DECL __attribute__((weak))
#else
#define TRIPI_DEV_LEASE_DECL
#endif

/* Registry lifecycle (primarily for isolated unit tests; production uses tripi_dev_lease_global()). */
int  tripi_dev_lease_registry_init(TriPiDeviceLeaseRegistry *reg) TRIPI_DEV_LEASE_DECL;
void tripi_dev_lease_registry_destroy(TriPiDeviceLeaseRegistry *reg) TRIPI_DEV_LEASE_DECL;
TriPiDeviceLeaseRegistry *tripi_dev_lease_global(void) TRIPI_DEV_LEASE_DECL;

/* Explicit-registry operations (*_in). */
TriPiDevLeaseStatus tripi_dev_lease_acquire_in(TriPiDeviceLeaseRegistry *reg,
                                               uint32_t domains,
                                               const char *owner_tag,
                                               TriPiDeviceLease *out_lease,
                                               char *err, size_t err_cap) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_expand_in(TriPiDeviceLease *lease,
                                              uint32_t add_domains,
                                              char *err, size_t err_cap) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_downgrade_to_cpu_in(TriPiDeviceLease *lease) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_release_in(TriPiDeviceLease *lease) TRIPI_DEV_LEASE_DECL;

/* In-flight job tracking & bounded teardown drain. */
TriPiDevLeaseStatus tripi_dev_lease_job_begin(TriPiDeviceLease *lease, uint32_t domain_mask) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_job_end(TriPiDeviceLease *lease) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_wait_idle(TriPiDeviceLease *lease, uint32_t timeout_ms) TRIPI_DEV_LEASE_DECL;

/* Deferred Vulkan shared-bank teardown coordination. */
TriPiDevLeaseStatus tripi_dev_lease_shared_bank_acquire(TriPiDeviceLease *lease,
                                                        uint64_t *out_token) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_request_vk_shutdown_in(TriPiDeviceLeaseRegistry *reg,
                                                           bool *out_should_shutdown_now) TRIPI_DEV_LEASE_DECL;
void                tripi_dev_lease_finish_vk_shutdown_in(TriPiDeviceLeaseRegistry *reg) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_shared_bank_release(TriPiDeviceLease *lease,
                                                        uint64_t token,
                                                        bool *out_run_deferred_vk_shutdown) TRIPI_DEV_LEASE_DECL;

/* Irreversible timeout / fault quarantine registry. */
void     tripi_dev_lease_quarantine_in(TriPiDeviceLeaseRegistry *reg,
                                       uint32_t domains,
                                       TriPiDevFaultReason reason,
                                       const char *detail) TRIPI_DEV_LEASE_DECL;
uint32_t tripi_dev_lease_quarantined_mask_in(TriPiDeviceLeaseRegistry *reg) TRIPI_DEV_LEASE_DECL;
bool     tripi_dev_lease_is_quarantined_in(TriPiDeviceLeaseRegistry *reg, uint32_t domains) TRIPI_DEV_LEASE_DECL;
bool     tripi_dev_lease_fault_info_in(TriPiDeviceLeaseRegistry *reg,
                                       TriPiLeaseDeviceDomain domain,
                                       TriPiDevFaultInfo *out) TRIPI_DEV_LEASE_DECL;
void     tripi_dev_lease_snapshot_in(TriPiDeviceLeaseRegistry *reg,
                                     TriPiDevLeaseSnapshot *out) TRIPI_DEV_LEASE_DECL;

/* Process-wide singleton convenience wrappers. */
TriPiDevLeaseStatus tripi_dev_lease_acquire(uint32_t domains,
                                            const char *owner_tag,
                                            TriPiDeviceLease *out_lease,
                                            char *err, size_t err_cap) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_expand(TriPiDeviceLease *lease,
                                           uint32_t add_domains,
                                           char *err, size_t err_cap) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_downgrade_to_cpu(TriPiDeviceLease *lease) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_release(TriPiDeviceLease *lease) TRIPI_DEV_LEASE_DECL;
TriPiDevLeaseStatus tripi_dev_lease_request_vk_shutdown(bool *out_should_shutdown_now) TRIPI_DEV_LEASE_DECL;
void                tripi_dev_lease_finish_vk_shutdown(void) TRIPI_DEV_LEASE_DECL;
void                tripi_dev_lease_quarantine(uint32_t domains,
                                               TriPiDevFaultReason reason,
                                               const char *detail) TRIPI_DEV_LEASE_DECL;
uint32_t            tripi_dev_lease_quarantined_mask(void) TRIPI_DEV_LEASE_DECL;
bool                tripi_dev_lease_is_quarantined(uint32_t domains) TRIPI_DEV_LEASE_DECL;
bool                tripi_dev_lease_fault_info(TriPiLeaseDeviceDomain domain, TriPiDevFaultInfo *out) TRIPI_DEV_LEASE_DECL;
void                tripi_dev_lease_snapshot(TriPiDevLeaseSnapshot *out) TRIPI_DEV_LEASE_DECL;

/* Diagnostic string formatters (never return NULL). */
const char *tripi_dev_lease_status_str(TriPiDevLeaseStatus st) TRIPI_DEV_LEASE_DECL;
const char *tripi_dev_lease_fault_reason_str(TriPiDevFaultReason reason) TRIPI_DEV_LEASE_DECL;
const char *tripi_dev_lease_domains_str(uint32_t domains, char *buf, size_t cap) TRIPI_DEV_LEASE_DECL;

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_DEVICE_LEASE_H */
