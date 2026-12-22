/*
 * tripi_device_lease.c - Process-wide accelerator reservation, ownership,
 *                        in-flight job tracking, deferred shared-bank teardown,
 *                        and timeout quarantine registry (S2).
 */
#define _GNU_SOURCE
#define TRIPI_DEVICE_LEASE_IMPL 1
#include "tripi_device_lease.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static TriPiDeviceLeaseRegistry g_dev_lease_global;
static pthread_once_t           g_dev_lease_once = PTHREAD_ONCE_INIT;

static uint64_t lease_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void lease_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "unknown error");
}

static void lease_init_global_once(void) {
    (void)tripi_dev_lease_registry_init(&g_dev_lease_global);
}

TriPiDeviceLeaseRegistry *tripi_dev_lease_global(void) {
    pthread_once(&g_dev_lease_once, lease_init_global_once);
    return &g_dev_lease_global;
}

int tripi_dev_lease_registry_init(TriPiDeviceLeaseRegistry *reg) {
    if (!reg) return TRIPI_DEV_LEASE_ERR_INVAL;
    memset(reg, 0, sizeof(*reg));
    if (pthread_mutex_init(&reg->mu, NULL) != 0) {
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) != 0) {
        pthread_mutex_destroy(&reg->mu);
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    (void)pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    int crc = pthread_cond_init(&reg->cv, &attr);
    pthread_condattr_destroy(&attr);
    if (crc != 0) {
        pthread_mutex_destroy(&reg->mu);
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    reg->next_lease_id  = 1ULL;
    reg->next_shb_token = 1ULL;
    reg->initialized    = true;
    return TRIPI_DEV_LEASE_OK;
}

void tripi_dev_lease_registry_destroy(TriPiDeviceLeaseRegistry *reg) {
    if (!reg || !reg->initialized) return;
    pthread_mutex_lock(&reg->mu);
    reg->initialized = false;
    pthread_cond_broadcast(&reg->cv);
    pthread_mutex_unlock(&reg->mu);
    pthread_cond_destroy(&reg->cv);
    pthread_mutex_destroy(&reg->mu);
    memset(reg, 0, sizeof(*reg));
}

static TriPiDeviceLeaseRegistry *lease_resolve_reg(TriPiDeviceLeaseRegistry *reg) {
    return reg ? reg : tripi_dev_lease_global();
}

static TriPiDevLeaseOwnerSlot *lease_find_slot_locked(TriPiDeviceLeaseRegistry *reg, uint64_t id) {
    if (!reg || id == 0ULL) return NULL;
    for (int i = 0; i < TRIPI_DEV_LEASE_MAX_OWNERS; i++) {
        if (reg->owners[i].active && reg->owners[i].id == id) {
            return &reg->owners[i];
        }
    }
    return NULL;
}

static TriPiDevLeaseOwnerSlot *lease_alloc_slot_locked(TriPiDeviceLeaseRegistry *reg) {
    for (int i = 0; i < TRIPI_DEV_LEASE_MAX_OWNERS; i++) {
        if (!reg->owners[i].active) return &reg->owners[i];
    }
    return NULL;
}

static void lease_quarantine_locked(TriPiDeviceLeaseRegistry *reg,
                                    uint32_t domains,
                                    TriPiDevFaultReason reason,
                                    const char *detail) {
    uint32_t accel = domains & TRIPI_LEASE_DEV_ACCEL_MASK;
    if (accel == 0u) return;
    uint64_t now = lease_now_ns();
    reg->quarantined_mask |= accel;
    for (int b = 0; b < TRIPI_DEV_DOMAIN_BITS; b++) {
        uint32_t bit = (1u << b);
        if ((accel & bit) == 0u) continue;
        TriPiDevFaultInfo *fi = &reg->faults[b];
        if (!fi->quarantined) {
            fi->quarantined    = true;
            fi->reason         = reason;
            fi->first_fault_ns = now;
            if (detail && detail[0]) {
                snprintf(fi->detail, sizeof(fi->detail), "%s", detail);
            } else {
                snprintf(fi->detail, sizeof(fi->detail), "%s",
                         tripi_dev_lease_fault_reason_str(reason));
            }
        }
        fi->last_fault_ns = now;
        fi->fault_count++;
    }
    pthread_cond_broadcast(&reg->cv);
}

const char *tripi_dev_lease_status_str(TriPiDevLeaseStatus st) {
    switch (st) {
        case TRIPI_DEV_LEASE_OK:              return "ok";
        case TRIPI_DEV_LEASE_ERR_INVAL:       return "invalid argument";
        case TRIPI_DEV_LEASE_ERR_BUSY:        return "accelerator busy";
        case TRIPI_DEV_LEASE_ERR_QUARANTINED: return "accelerator quarantined";
        case TRIPI_DEV_LEASE_ERR_INFLIGHT:    return "jobs still in flight";
        case TRIPI_DEV_LEASE_ERR_NOT_OWNER:   return "not lease owner";
        case TRIPI_DEV_LEASE_ERR_TIMEOUT:     return "teardown wait timed out";
    }
    return "unknown";
}

const char *tripi_dev_lease_fault_reason_str(TriPiDevFaultReason reason) {
    switch (reason) {
        case TRIPI_DEV_FAULT_NONE:               return "none";
        case TRIPI_DEV_FAULT_GPU_CHAIN_TIMEOUT:  return "gpu_chain_timeout";
        case TRIPI_DEV_FAULT_GPU_HEAD_TIMEOUT:   return "gpu_head_timeout";
        case TRIPI_DEV_FAULT_GPU_SHARED_TIMEOUT: return "gpu_shared_timeout";
        case TRIPI_DEV_FAULT_GPU_VISION_TIMEOUT: return "gpu_vision_timeout";
        case TRIPI_DEV_FAULT_GPU_AUX_TIMEOUT:    return "gpu_aux_timeout";
        case TRIPI_DEV_FAULT_NPU_TIMEOUT:        return "npu_timeout";
        case TRIPI_DEV_FAULT_VPU_TIMEOUT:        return "vpu_timeout";
        case TRIPI_DEV_FAULT_TEARDOWN_HANG:      return "teardown_hang";
        case TRIPI_DEV_FAULT_HW_ERROR:           return "hw_error";
    }
    return "unknown";
}

const char *tripi_dev_lease_domains_str(uint32_t domains, char *buf, size_t cap) {
    if (!buf || cap == 0) return "";
    if ((domains & TRIPI_LEASE_DEV_ALL_MASK) == 0u) {
        snprintf(buf, cap, "none");
        return buf;
    }
    static const struct {
        uint32_t    bit;
        const char *name;
    } kNames[TRIPI_DEV_DOMAIN_BITS] = {
        { TRIPI_LEASE_DEV_CPU,        "cpu" },
        { TRIPI_LEASE_DEV_NPU,        "npu" },
        { TRIPI_LEASE_DEV_GPU_HEAD,   "gpu_head" },
        { TRIPI_LEASE_DEV_GPU_SHARED, "gpu_shared" },
        { TRIPI_LEASE_DEV_GPU_CHAIN,  "gpu_chain" },
        { TRIPI_LEASE_DEV_GPU_VISION, "gpu_vision" },
        { TRIPI_LEASE_DEV_GPU_AUX,    "gpu_aux" },
        { TRIPI_LEASE_DEV_VPU,        "vpu" },
    };
    size_t pos = 0;
    buf[0] = '\0';
    for (int i = 0; i < TRIPI_DEV_DOMAIN_BITS; i++) {
        if ((domains & kNames[i].bit) == 0u) continue;
        int w = snprintf(buf + pos, cap - pos, "%s%s", (pos > 0) ? "|" : "", kNames[i].name);
        if (w < 0) break;
        if ((size_t)w >= cap - pos) {
            pos = cap - 1;
            break;
        }
        pos += (size_t)w;
    }
    return buf;
}

TriPiDevLeaseStatus tripi_dev_lease_acquire_in(TriPiDeviceLeaseRegistry *reg,
                                               uint32_t domains,
                                               const char *owner_tag,
                                               TriPiDeviceLease *out_lease,
                                               char *err, size_t err_cap) {
    if (!out_lease) {
        lease_set_err(err, err_cap, "null out_lease");
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    memset(out_lease, 0, sizeof(*out_lease));
    if ((domains & ~TRIPI_LEASE_DEV_ALL_MASK) != 0u) {
        lease_set_err(err, err_cap, "unknown device domain bits");
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    /* Every engine implicitly leases CPU; normalize 0 -> TRIPI_LEASE_DEV_CPU. */
    uint32_t req = domains ? (domains | TRIPI_LEASE_DEV_CPU) : TRIPI_LEASE_DEV_CPU;
    uint32_t accel = req & TRIPI_LEASE_DEV_ACCEL_MASK;

    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(reg);
    if (!r || !r->initialized) {
        lease_set_err(err, err_cap, "device lease registry not initialized");
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }

    pthread_mutex_lock(&r->mu);
    if (accel != 0u) {
        uint32_t qhit = accel & r->quarantined_mask;
        if (qhit != 0u) {
            char dbuf[128];
            if (err && err_cap > 0) {
                snprintf(err, err_cap,
                         "accelerator domain(s) [%s] quarantined after prior fault/timeout; reacquisition blocked",
                         tripi_dev_lease_domains_str(qhit, dbuf, sizeof(dbuf)));
            }
            pthread_mutex_unlock(&r->mu);
            return TRIPI_DEV_LEASE_ERR_QUARANTINED;
        }
        if (r->accel_owner_id != 0ULL || r->shared_bank_owner_id != 0ULL || r->vk_shutting_down) {
            char req_buf[128], held_buf[128];
            const char *holder_tag = "unknown";
            TriPiDevLeaseOwnerSlot *holder = lease_find_slot_locked(r, r->accel_owner_id);
            if (!holder && r->shared_bank_owner_id != 0ULL) {
                holder = lease_find_slot_locked(r, r->shared_bank_owner_id);
            }
            if (holder && holder->owner_tag[0]) holder_tag = holder->owner_tag;
            if (err && err_cap > 0) {
                snprintf(err, err_cap,
                         "cannot acquire accelerator [%s]: already owned by '%s' (id=%llu, held=[%s], vk_shutdown=%d)",
                         tripi_dev_lease_domains_str(accel, req_buf, sizeof(req_buf)),
                         holder_tag,
                         (unsigned long long)(r->accel_owner_id ? r->accel_owner_id : r->shared_bank_owner_id),
                         tripi_dev_lease_domains_str(r->active_accel_domains, held_buf, sizeof(held_buf)),
                         r->vk_shutting_down ? 1 : 0);
            }
            pthread_mutex_unlock(&r->mu);
            return TRIPI_DEV_LEASE_ERR_BUSY;
        }
    }

    TriPiDevLeaseOwnerSlot *slot = lease_alloc_slot_locked(r);
    if (!slot) {
        lease_set_err(err, err_cap, "device lease owner table full");
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_BUSY;
    }

    uint64_t lid = r->next_lease_id++;
    if (lid == 0ULL) lid = r->next_lease_id++;
    memset(slot, 0, sizeof(*slot));
    slot->id           = lid;
    slot->domains      = req;
    slot->inflight_jobs = 0u;
    slot->active       = true;
    slot->tearing_down = false;
    snprintf(slot->owner_tag, sizeof(slot->owner_tag), "%s",
             (owner_tag && owner_tag[0]) ? owner_tag : "engine");

    if (accel != 0u) {
        r->accel_owner_id       = lid;
        r->active_accel_domains = accel;
    } else {
        r->active_cpu_owners++;
    }

    out_lease->registry = r;
    out_lease->id       = lid;
    out_lease->domains  = req;
    out_lease->active   = true;
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

TriPiDevLeaseStatus tripi_dev_lease_expand_in(TriPiDeviceLease *lease,
                                              uint32_t add_domains,
                                              char *err, size_t err_cap) {
    if (!lease || !lease->active || lease->id == 0ULL) {
        lease_set_err(err, err_cap, "inactive device lease");
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    if ((add_domains & ~TRIPI_LEASE_DEV_ALL_MASK) != 0u) {
        lease_set_err(err, err_cap, "unknown device domain bits");
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(lease->registry);
    if (!r || !r->initialized) return TRIPI_DEV_LEASE_ERR_INVAL;

    uint32_t add_accel = add_domains & TRIPI_LEASE_DEV_ACCEL_MASK;
    pthread_mutex_lock(&r->mu);
    TriPiDevLeaseOwnerSlot *slot = lease_find_slot_locked(r, lease->id);
    if (!slot || slot->tearing_down) {
        lease_set_err(err, err_cap, "lease not active or tearing down");
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    if (add_accel != 0u) {
        uint32_t qhit = add_accel & r->quarantined_mask;
        if (qhit != 0u) {
            char dbuf[128];
            if (err && err_cap > 0) {
                snprintf(err, err_cap, "cannot expand into quarantined domain(s) [%s]",
                         tripi_dev_lease_domains_str(qhit, dbuf, sizeof(dbuf)));
            }
            pthread_mutex_unlock(&r->mu);
            return TRIPI_DEV_LEASE_ERR_QUARANTINED;
        }
        if ((r->accel_owner_id != 0ULL && r->accel_owner_id != slot->id) ||
            (r->shared_bank_owner_id != 0ULL && r->shared_bank_owner_id != slot->id) ||
            r->vk_shutting_down) {
            lease_set_err(err, err_cap, "accelerator already owned by another engine");
            pthread_mutex_unlock(&r->mu);
            return TRIPI_DEV_LEASE_ERR_BUSY;
        }
        bool was_cpu_only = ((slot->domains & TRIPI_LEASE_DEV_ACCEL_MASK) == 0u);
        slot->domains |= add_domains;
        if (was_cpu_only && r->active_cpu_owners > 0u) r->active_cpu_owners--;
        r->accel_owner_id       = slot->id;
        r->active_accel_domains = slot->domains & TRIPI_LEASE_DEV_ACCEL_MASK;
    } else {
        slot->domains |= add_domains;
    }
    lease->domains = slot->domains;
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

TriPiDevLeaseStatus tripi_dev_lease_downgrade_to_cpu_in(TriPiDeviceLease *lease) {
    if (!lease || !lease->active || lease->id == 0ULL) return TRIPI_DEV_LEASE_ERR_INVAL;
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(lease->registry);
    if (!r || !r->initialized) return TRIPI_DEV_LEASE_ERR_INVAL;

    pthread_mutex_lock(&r->mu);
    TriPiDevLeaseOwnerSlot *slot = lease_find_slot_locked(r, lease->id);
    if (!slot) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    if ((slot->domains & TRIPI_LEASE_DEV_ACCEL_MASK) == 0u) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_OK;
    }
    if (slot->inflight_jobs > 0u || r->shared_bank_owner_id == slot->id) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_INFLIGHT;
    }
    if (r->accel_owner_id == slot->id) {
        r->accel_owner_id       = 0ULL;
        r->active_accel_domains = 0u;
    }
    slot->domains  = TRIPI_LEASE_DEV_CPU;
    lease->domains = TRIPI_LEASE_DEV_CPU;
    r->active_cpu_owners++;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

TriPiDevLeaseStatus tripi_dev_lease_release_in(TriPiDeviceLease *lease) {
    if (!lease || !lease->active || lease->id == 0ULL) return TRIPI_DEV_LEASE_OK;
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(lease->registry);
    if (!r || !r->initialized) {
        memset(lease, 0, sizeof(*lease));
        return TRIPI_DEV_LEASE_OK;
    }

    pthread_mutex_lock(&r->mu);
    TriPiDevLeaseOwnerSlot *slot = lease_find_slot_locked(r, lease->id);
    if (!slot) {
        memset(lease, 0, sizeof(*lease));
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    if (slot->inflight_jobs > 0u) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_INFLIGHT;
    }
    if (r->shared_bank_owner_id == slot->id) {
        /* Caller failed to release shared bank before releasing lease; refuse premature release. */
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_INFLIGHT;
    }
    if ((slot->domains & TRIPI_LEASE_DEV_ACCEL_MASK) != 0u) {
        if (r->accel_owner_id == slot->id) {
            r->accel_owner_id       = 0ULL;
            r->active_accel_domains = 0u;
        }
    } else if (r->active_cpu_owners > 0u) {
        r->active_cpu_owners--;
    }
    memset(slot, 0, sizeof(*slot));
    memset(lease, 0, sizeof(*lease));
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

TriPiDevLeaseStatus tripi_dev_lease_job_begin(TriPiDeviceLease *lease, uint32_t domain_mask) {
    if (!lease || !lease->active || lease->id == 0ULL || domain_mask == 0u) {
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(lease->registry);
    if (!r || !r->initialized) return TRIPI_DEV_LEASE_ERR_INVAL;

    pthread_mutex_lock(&r->mu);
    TriPiDevLeaseOwnerSlot *slot = lease_find_slot_locked(r, lease->id);
    if (!slot) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    if (slot->tearing_down) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_BUSY;
    }
    if ((slot->domains & domain_mask) != domain_mask) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    if (((domain_mask & TRIPI_LEASE_DEV_ACCEL_MASK) & r->quarantined_mask) != 0u) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_QUARANTINED;
    }
    slot->inflight_jobs++;
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

TriPiDevLeaseStatus tripi_dev_lease_job_end(TriPiDeviceLease *lease) {
    if (!lease || !lease->active || lease->id == 0ULL) return TRIPI_DEV_LEASE_ERR_INVAL;
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(lease->registry);
    if (!r || !r->initialized) return TRIPI_DEV_LEASE_ERR_INVAL;

    pthread_mutex_lock(&r->mu);
    TriPiDevLeaseOwnerSlot *slot = lease_find_slot_locked(r, lease->id);
    if (!slot) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    if (slot->inflight_jobs > 0u) {
        slot->inflight_jobs--;
        if (slot->inflight_jobs == 0u) {
            pthread_cond_broadcast(&r->cv);
        }
    }
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

TriPiDevLeaseStatus tripi_dev_lease_wait_idle(TriPiDeviceLease *lease, uint32_t timeout_ms) {
    if (!lease || !lease->active || lease->id == 0ULL) return TRIPI_DEV_LEASE_OK;
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(lease->registry);
    if (!r || !r->initialized) return TRIPI_DEV_LEASE_OK;

    pthread_mutex_lock(&r->mu);
    TriPiDevLeaseOwnerSlot *slot = lease_find_slot_locked(r, lease->id);
    if (!slot) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    slot->tearing_down = true;
    if (slot->inflight_jobs == 0u) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_OK;
    }

    struct timespec dl;
    clock_gettime(CLOCK_MONOTONIC, &dl);
    uint64_t add_ns = (uint64_t)timeout_ms * 1000000ULL;
    dl.tv_sec  += (time_t)(add_ns / 1000000000ULL);
    dl.tv_nsec += (long)(add_ns % 1000000000ULL);
    if (dl.tv_nsec >= 1000000000L) {
        dl.tv_sec  += 1;
        dl.tv_nsec -= 1000000000L;
    }

    int wrc = 0;
    while (slot->inflight_jobs > 0u && wrc == 0) {
        if (timeout_ms == 0u) {
            wrc = ETIMEDOUT;
            break;
        }
        wrc = pthread_cond_timedwait(&r->cv, &r->mu, &dl);
    }

    if (slot->inflight_jobs > 0u) {
        /* Uncertain hardware state: quarantine all held accelerated domains permanently. */
        uint32_t accel = slot->domains & TRIPI_LEASE_DEV_ACCEL_MASK;
        if (accel != 0u) {
            lease_quarantine_locked(r, accel, TRIPI_DEV_FAULT_TEARDOWN_HANG,
                                    "in-flight accelerator job failed to drain before teardown deadline");
        }
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_TIMEOUT;
    }
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

TriPiDevLeaseStatus tripi_dev_lease_shared_bank_acquire(TriPiDeviceLease *lease,
                                                        uint64_t *out_token) {
    if (!lease || !lease->active || lease->id == 0ULL || !out_token) {
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    *out_token = 0ULL;
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(lease->registry);
    if (!r || !r->initialized) return TRIPI_DEV_LEASE_ERR_INVAL;

    pthread_mutex_lock(&r->mu);
    TriPiDevLeaseOwnerSlot *slot = lease_find_slot_locked(r, lease->id);
    if (!slot || slot->tearing_down) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    if ((slot->domains & TRIPI_LEASE_DEV_GPU_SHARED) == 0u) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    if ((r->quarantined_mask & TRIPI_LEASE_DEV_GPU_SHARED) != 0u) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_QUARANTINED;
    }
    if (r->shared_bank_owner_id != 0ULL || r->vk_shutting_down) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_BUSY;
    }
    uint64_t tok = r->next_shb_token++;
    if (tok == 0ULL) tok = r->next_shb_token++;
    r->shared_bank_owner_id = slot->id;
    r->shared_bank_token    = tok;
    r->vk_shutdown_deferred = false;
    *out_token = tok;
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

TriPiDevLeaseStatus tripi_dev_lease_request_vk_shutdown_in(TriPiDeviceLeaseRegistry *reg,
                                                           bool *out_should_shutdown_now) {
    if (!out_should_shutdown_now) return TRIPI_DEV_LEASE_ERR_INVAL;
    *out_should_shutdown_now = false;
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(reg);
    if (!r || !r->initialized) return TRIPI_DEV_LEASE_ERR_INVAL;

    pthread_mutex_lock(&r->mu);
    if (r->shared_bank_owner_id != 0ULL) {
        r->vk_shutdown_deferred  = true;
        *out_should_shutdown_now = false;
    } else if (r->vk_shutting_down) {
        *out_should_shutdown_now = false;
    } else {
        r->vk_shutting_down      = true;
        *out_should_shutdown_now = true;
    }
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

void tripi_dev_lease_finish_vk_shutdown_in(TriPiDeviceLeaseRegistry *reg) {
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(reg);
    if (!r || !r->initialized) return;
    pthread_mutex_lock(&r->mu);
    r->vk_shutting_down = false;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
}

TriPiDevLeaseStatus tripi_dev_lease_shared_bank_release(TriPiDeviceLease *lease,
                                                        uint64_t token,
                                                        bool *out_run_deferred_vk_shutdown) {
    if (out_run_deferred_vk_shutdown) *out_run_deferred_vk_shutdown = false;
    if (!lease || !lease->active || lease->id == 0ULL || token == 0ULL) {
        return TRIPI_DEV_LEASE_ERR_INVAL;
    }
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(lease->registry);
    if (!r || !r->initialized) return TRIPI_DEV_LEASE_ERR_INVAL;

    pthread_mutex_lock(&r->mu);
    if (r->shared_bank_owner_id != lease->id || r->shared_bank_token != token) {
        pthread_mutex_unlock(&r->mu);
        return TRIPI_DEV_LEASE_ERR_NOT_OWNER;
    }
    r->shared_bank_owner_id = 0ULL;
    r->shared_bank_token    = 0ULL;
    bool run_deferred = false;
    if (r->vk_shutdown_deferred) {
        r->vk_shutdown_deferred = false;
        r->vk_shutting_down     = true;
        run_deferred = true;
    }
    if (out_run_deferred_vk_shutdown) *out_run_deferred_vk_shutdown = run_deferred;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
    return TRIPI_DEV_LEASE_OK;
}

void tripi_dev_lease_quarantine_in(TriPiDeviceLeaseRegistry *reg,
                                   uint32_t domains,
                                   TriPiDevFaultReason reason,
                                   const char *detail) {
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(reg);
    if (!r || !r->initialized) return;
    pthread_mutex_lock(&r->mu);
    lease_quarantine_locked(r, domains, reason, detail);
    pthread_mutex_unlock(&r->mu);
}

uint32_t tripi_dev_lease_quarantined_mask_in(TriPiDeviceLeaseRegistry *reg) {
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(reg);
    if (!r || !r->initialized) return 0u;
    pthread_mutex_lock(&r->mu);
    uint32_t m = r->quarantined_mask;
    pthread_mutex_unlock(&r->mu);
    return m;
}

bool tripi_dev_lease_is_quarantined_in(TriPiDeviceLeaseRegistry *reg, uint32_t domains) {
    uint32_t accel = domains & TRIPI_LEASE_DEV_ACCEL_MASK;
    if (accel == 0u) return false;
    return (tripi_dev_lease_quarantined_mask_in(reg) & accel) != 0u;
}

bool tripi_dev_lease_fault_info_in(TriPiDeviceLeaseRegistry *reg,
                                   TriPiLeaseDeviceDomain domain,
                                   TriPiDevFaultInfo *out) {
    if (out) memset(out, 0, sizeof(*out));
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(reg);
    if (!r || !r->initialized) return false;
    int bit_idx = -1;
    for (int b = 0; b < TRIPI_DEV_DOMAIN_BITS; b++) {
        if ((uint32_t)domain == (1u << b)) { bit_idx = b; break; }
    }
    if (bit_idx < 0) return false;
    pthread_mutex_lock(&r->mu);
    TriPiDevFaultInfo fi = r->faults[bit_idx];
    pthread_mutex_unlock(&r->mu);
    if (out) *out = fi;
    return fi.quarantined;
}

void tripi_dev_lease_snapshot_in(TriPiDeviceLeaseRegistry *reg,
                                 TriPiDevLeaseSnapshot *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    TriPiDeviceLeaseRegistry *r = lease_resolve_reg(reg);
    if (!r || !r->initialized) return;

    pthread_mutex_lock(&r->mu);
    out->active_cpu_owners    = r->active_cpu_owners;
    out->active_accel_owners  = (r->accel_owner_id != 0ULL) ? 1u : 0u;
    out->accel_owner_id       = r->accel_owner_id;
    out->active_accel_domains = r->active_accel_domains;
    out->shared_bank_owner_id = r->shared_bank_owner_id;
    out->vk_shutdown_deferred = r->vk_shutdown_deferred;
    out->vk_shutting_down     = r->vk_shutting_down;
    out->quarantined_mask     = r->quarantined_mask;
    uint32_t inflight = 0u;
    for (int i = 0; i < TRIPI_DEV_LEASE_MAX_OWNERS; i++) {
        if (r->owners[i].active) inflight += r->owners[i].inflight_jobs;
    }
    out->total_inflight_jobs = inflight;
    pthread_mutex_unlock(&r->mu);
}

/* Process-wide singleton convenience wrappers */
TriPiDevLeaseStatus tripi_dev_lease_acquire(uint32_t domains,
                                            const char *owner_tag,
                                            TriPiDeviceLease *out_lease,
                                            char *err, size_t err_cap) {
    return tripi_dev_lease_acquire_in(NULL, domains, owner_tag, out_lease, err, err_cap);
}

TriPiDevLeaseStatus tripi_dev_lease_expand(TriPiDeviceLease *lease,
                                           uint32_t add_domains,
                                           char *err, size_t err_cap) {
    return tripi_dev_lease_expand_in(lease, add_domains, err, err_cap);
}

TriPiDevLeaseStatus tripi_dev_lease_downgrade_to_cpu(TriPiDeviceLease *lease) {
    return tripi_dev_lease_downgrade_to_cpu_in(lease);
}

TriPiDevLeaseStatus tripi_dev_lease_release(TriPiDeviceLease *lease) {
    return tripi_dev_lease_release_in(lease);
}

TriPiDevLeaseStatus tripi_dev_lease_request_vk_shutdown(bool *out_should_shutdown_now) {
    return tripi_dev_lease_request_vk_shutdown_in(NULL, out_should_shutdown_now);
}

void tripi_dev_lease_finish_vk_shutdown(void) {
    tripi_dev_lease_finish_vk_shutdown_in(NULL);
}

void tripi_dev_lease_quarantine(uint32_t domains,
                                TriPiDevFaultReason reason,
                                const char *detail) {
    tripi_dev_lease_quarantine_in(NULL, domains, reason, detail);
}

uint32_t tripi_dev_lease_quarantined_mask(void) {
    return tripi_dev_lease_quarantined_mask_in(NULL);
}

bool tripi_dev_lease_is_quarantined(uint32_t domains) {
    return tripi_dev_lease_is_quarantined_in(NULL, domains);
}

bool tripi_dev_lease_fault_info(TriPiLeaseDeviceDomain domain, TriPiDevFaultInfo *out) {
    return tripi_dev_lease_fault_info_in(NULL, domain, out);
}

void tripi_dev_lease_snapshot(TriPiDevLeaseSnapshot *out) {
    tripi_dev_lease_snapshot_in(NULL, out);
}
