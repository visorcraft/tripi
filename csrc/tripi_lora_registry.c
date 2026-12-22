/*
 * tripi_lora_registry.c - Bounded Authorized Request-Selected LoRA Registry,
 *                         Canonical Composition Digests, Refcounted Leases,
 *                         Quiescent Owner Switching & Batching Rules (S7).
 *
 * Pure GNU C11 server/runtime module. Zero abort()/exit() calls.
 */
#define _GNU_SOURCE
#include "tripi_lora_registry.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* ============================================================================
 * Internal Helpers & Structs
 * ============================================================================ */

static void lreg_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static uint32_t canonical_f32_bits(float v) {
    if (v == 0.0f) v = 0.0f; /* normalize -0.0f -> +0.0f */
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static void sha_u32_le(TriPiSha256 *h, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu),
        (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu),
        (uint8_t)((v >> 24) & 0xFFu),
    };
    tripi_sha256_update(h, b, sizeof(b));
}

static void sha_str_lp(TriPiSha256 *h, const char *s) {
    if (!s || !s[0]) {
        sha_u32_le(h, 0u);
        return;
    }
    size_t len = strlen(s);
    uint32_t ulen = (len > 0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)len;
    sha_u32_le(h, ulen);
    tripi_sha256_update(h, s, (size_t)ulen);
}

static int lora_sha256_file_full(const char *path, char out_hex[TRIPI_SHA256_HEX]) {
    if (!path || !out_hex) return -1;
    out_hex[0] = '\0';
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    TriPiSha256 h;
    tripi_sha256_init(&h);
    uint8_t buf[16384];
    for (;;) {
        size_t n = fread(buf, 1u, sizeof(buf), f);
        if (n > 0u) tripi_sha256_update(&h, buf, n);
        if (n < sizeof(buf)) {
            if (ferror(f)) {
                fclose(f);
                return -1;
            }
            break;
        }
    }
    fclose(f);
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&h, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}

static bool ascii_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    size_t hlen = strlen(hay);
    if (nlen > hlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; i++) {
        size_t k = 0u;
        for (; k < nlen; k++) {
            if (tolower((unsigned char)hay[i + k]) != tolower((unsigned char)needle[k])) break;
        }
        if (k == nlen) return true;
    }
    return false;
}

typedef struct {
    TriPiLoraEntryState state;
    TriPiLoraRegSpec    spec;
    uint64_t            generation;
    uint32_t            refcount;
    void               *loaded_handle;
    uint64_t            loaded_bytes;
    uint64_t            reserved_bytes;
    uint64_t            last_used_tick;
    uint64_t            total_loads;
    uint64_t            total_evictions;
    uint64_t            total_acquires;
    bool                pending_unload;
    bool                pending_remove;
} LoraRegSlot;

typedef struct {
    TriPiLoraRegSpec spec;
    void            *handle;
} DetachedUnload;

struct TriPiLoraRegistry {
    pthread_mutex_t         mu;
    pthread_cond_t          cv;
    TriPiLoraRegistryConfig cfg;
    LoraRegSlot             slots[TRIPI_LORA_REG_MAX_ADAPTERS];
    size_t                  registered_count;
    uint64_t                ram_used_bytes;
    uint64_t                lru_clock;
    uint64_t                total_loads;
    uint64_t                total_unloads;
    uint64_t                total_deferred_unloads;
    uint64_t                total_lru_evictions;
    uint64_t                total_acquires;
    uint64_t                total_releases;
    uint64_t                total_budget_rejections;
    uint64_t                total_auth_rejections;
    uint64_t                total_family_rejections;
    bool                    shutting_down;
};

/* ============================================================================
 * Config, Status & Validators
 * ============================================================================ */

void tripi_lora_registry_config_default(TriPiLoraRegistryConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->ram_budget_bytes        = TRIPI_LORA_REG_DEFAULT_RAM_BUDGET;
    cfg->max_scale               = TRIPI_LORA_REG_DEFAULT_MAX_SCALE;
    cfg->verify_file_on_register = false;
    cfg->verify_digest_on_load   = false;
}

const char *tripi_lora_reg_status_name(TriPiLoraRegStatus st) {
    switch (st) {
        case TRIPI_LORA_REG_OK:                     return "ok";
        case TRIPI_LORA_REG_DEFERRED:               return "deferred";
        case TRIPI_LORA_REG_ERR_INVALID:            return "invalid";
        case TRIPI_LORA_REG_ERR_AMBIGUOUS:          return "ambiguous";
        case TRIPI_LORA_REG_ERR_UNAUTHENTICATED:    return "unauthenticated";
        case TRIPI_LORA_REG_ERR_FORBIDDEN:          return "forbidden";
        case TRIPI_LORA_REG_ERR_NOT_FOUND:          return "not_found";
        case TRIPI_LORA_REG_ERR_DUPLICATE_ID:       return "duplicate_id";
        case TRIPI_LORA_REG_ERR_CAPACITY:           return "capacity_exceeded";
        case TRIPI_LORA_REG_ERR_BUDGET_EXCEEDED:    return "budget_exceeded";
        case TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY: return "unsupported_family";
        case TRIPI_LORA_REG_ERR_DIGEST_MISMATCH:    return "digest_mismatch";
        case TRIPI_LORA_REG_ERR_LOAD_FAILED:        return "load_failed";
        case TRIPI_LORA_REG_ERR_ATTACH_FAILED:      return "attach_failed";
        case TRIPI_LORA_REG_ERR_NOT_QUIESCENT:      return "not_quiescent";
        case TRIPI_LORA_REG_ERR_UNLOADING:          return "unloading";
        case TRIPI_LORA_REG_ERR_SHUTDOWN:           return "shutdown";
        case TRIPI_LORA_REG_ERR_OOM:                return "oom";
        default:                                    return "unknown";
    }
}

int tripi_lora_reg_status_http(TriPiLoraRegStatus st) {
    switch (st) {
        case TRIPI_LORA_REG_OK:                     return 200;
        case TRIPI_LORA_REG_DEFERRED:               return 202;
        case TRIPI_LORA_REG_ERR_INVALID:
        case TRIPI_LORA_REG_ERR_AMBIGUOUS:
        case TRIPI_LORA_REG_ERR_CAPACITY:
        case TRIPI_LORA_REG_ERR_BUDGET_EXCEEDED:
        case TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY: return 400;
        case TRIPI_LORA_REG_ERR_UNAUTHENTICATED:    return 401;
        case TRIPI_LORA_REG_ERR_FORBIDDEN:          return 403;
        case TRIPI_LORA_REG_ERR_NOT_FOUND:          return 404;
        case TRIPI_LORA_REG_ERR_DUPLICATE_ID:
        case TRIPI_LORA_REG_ERR_UNLOADING:          return 409;
        case TRIPI_LORA_REG_ERR_NOT_QUIESCENT:
        case TRIPI_LORA_REG_ERR_SHUTDOWN:           return 503;
        case TRIPI_LORA_REG_ERR_DIGEST_MISMATCH:
        case TRIPI_LORA_REG_ERR_LOAD_FAILED:
        case TRIPI_LORA_REG_ERR_ATTACH_FAILED:
        case TRIPI_LORA_REG_ERR_OOM:
        default:                                    return 500;
    }
}

/* Adapter ID: [A-Za-z0-9][A-Za-z0-9._-]{0,62}; explicitly forbids '+', '/', '..', whitespace, NUL. */
bool tripi_lora_adapter_id_valid(const char *id, size_t len) {
    if (!id || len == 0u || len > TRIPI_LORA_REG_MAX_ID_LEN) return false;
    if (!isalnum((unsigned char)id[0])) return false;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)id[i];
        if (!(isalnum(c) || c == '.' || c == '_' || c == '-')) return false;
        if (i + 1u < len && c == '.' && id[i + 1u] == '.') return false;
    }
    return true;
}

/* Absolute filesystem path with zero '..' traversal segments or control characters. */
bool tripi_lora_path_valid(const char *path, size_t len) {
    if (!path || len < 2u || len > TRIPI_LORA_REG_MAX_PATH_LEN) return false;
    if (path[0] != '/') return false;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)path[i];
        if (c < 0x20u || c == 0x7Fu) return false;
    }
    /* Reject any '..' path component */
    size_t i = 0u;
    while (i < len) {
        while (i < len && path[i] == '/') i++;
        size_t start = i;
        while (i < len && path[i] != '/') i++;
        size_t clen = i - start;
        if (clen == 2u && path[start] == '.' && path[start + 1u] == '.') return false;
    }
    return true;
}

bool tripi_lora_sha256_hex_valid(const char *hex, size_t len) {
    if (!hex || len != 64u) return false;
    for (size_t i = 0u; i < 64u; i++) {
        if (!isxdigit((unsigned char)hex[i])) return false;
    }
    return true;
}

static void normalize_hex_lower(const char *in, char out[TRIPI_SHA256_HEX]) {
    for (size_t i = 0u; i < 64u; i++) {
        out[i] = (char)tolower((unsigned char)in[i]);
    }
    out[64] = '\0';
}

/* ============================================================================
 * Family & Accelerator Support Gate (Pre-Attach)
 * ============================================================================ */

void tripi_lora_backend_target_from_info(
    const TriPiEngineInfo *info,
    const char *base_model_id,
    bool is_dense27b_npu,
    TriPiLoraBackendTarget *out
) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (base_model_id && base_model_id[0]) {
        snprintf(out->base_model_id, sizeof(out->base_model_id), "%s", base_model_id);
    }
    if (!info) return;
    out->family             = info->family;
    snprintf(out->arch, sizeof(out->arch), "%s", info->arch);
    out->has_npu            = info->has_npu;
    out->is_dense27b_npu    = is_dense27b_npu;
    out->has_fused_npu_proj = (info->family == TRIPI_FAMILY_GEMMA4) ||
                              (is_dense27b_npu && info->has_npu);
    out->nl                 = info->nl;
    out->H                  = info->H;
    out->FF                 = info->FF;
}

TriPiLoraRegStatus tripi_lora_check_family_support(
    const TriPiLoraBackendTarget *target,
    char *err_buf,
    size_t err_cap
) {
    if (!target) {
        lreg_set_err(err_buf, err_cap, "missing backend target descriptor");
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    switch (target->family) {
        case TRIPI_FAMILY_GEMMA4:
            lreg_set_err(err_buf, err_cap,
                         "runtime LoRA is unsupported on Gemma-4 (fused TNPU binary graphs; use offline-merged GGUF)");
            return TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY;
        case TRIPI_FAMILY_PIXELLM:
            lreg_set_err(err_buf, err_cap,
                         "runtime LoRA is unsupported on PixelLM");
            return TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY;
        case TRIPI_FAMILY_NEMOTRON_H:
            lreg_set_err(err_buf, err_cap,
                         "runtime LoRA is unsupported on Nemotron-H");
            return TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY;
        case TRIPI_FAMILY_DENSE:
        case TRIPI_FAMILY_MOE:
        case TRIPI_FAMILY_QWEN4:
        case TRIPI_FAMILY_GPTOSS:
        case TRIPI_FAMILY_FLUNG:
            break;
        default:
            lreg_set_err(err_buf, err_cap, "runtime LoRA is unsupported on unknown model family");
            return TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY;
    }

    if (target->is_dense27b_npu || target->has_fused_npu_proj) {
        lreg_set_err(err_buf, err_cap,
                     "runtime LoRA is excluded on dense-27B NPU / fused NPU projection paths "
                     "(use CPU projection path or offline-merged GGUF)");
        return TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY;
    }
    if (ascii_contains_ci(target->arch, "gemma4") ||
        ascii_contains_ci(target->arch, "pixellm") ||
        ascii_contains_ci(target->arch, "nemotron")) {
        lreg_set_err(err_buf, err_cap,
                     "runtime LoRA is unsupported for arch '%s'", target->arch);
        return TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY;
    }
    return TRIPI_LORA_REG_OK;
}

/* ============================================================================
 * Registry Lifecycle, Registration, Unload & Unregister
 * ============================================================================ */

TriPiLoraRegistry *tripi_lora_registry_create(const TriPiLoraRegistryConfig *cfg) {
    TriPiLoraRegistry *reg = (TriPiLoraRegistry *)calloc(1u, sizeof(*reg));
    if (!reg) return NULL;
    tripi_lora_registry_config_default(&reg->cfg);
    if (cfg) {
        reg->cfg = *cfg;
        if (reg->cfg.ram_budget_bytes == 0ULL) {
            reg->cfg.ram_budget_bytes = TRIPI_LORA_REG_DEFAULT_RAM_BUDGET;
        }
        if (!isfinite(reg->cfg.max_scale) || reg->cfg.max_scale <= 0.0f) {
            reg->cfg.max_scale = TRIPI_LORA_REG_DEFAULT_MAX_SCALE;
        }
    }
    if (pthread_mutex_init(&reg->mu, NULL) != 0) {
        free(reg);
        return NULL;
    }
    if (pthread_cond_init(&reg->cv, NULL) != 0) {
        pthread_mutex_destroy(&reg->mu);
        free(reg);
        return NULL;
    }
    return reg;
}

static void invoke_detached_unloads(const TriPiLoraLoaderOps *ops,
                                    const DetachedUnload *items,
                                    size_t n) {
    if (!ops || !ops->unload_adapter || !items) return;
    for (size_t i = 0u; i < n; i++) {
        if (items[i].handle != NULL) {
            ops->unload_adapter(&items[i].spec, items[i].handle, ops->user);
        }
    }
}

void tripi_lora_registry_destroy(TriPiLoraRegistry *reg) {
    if (!reg) return;
    DetachedUnload to_free[TRIPI_LORA_REG_MAX_ADAPTERS];
    size_t n_free = 0u;
    TriPiLoraLoaderOps ops_copy;

    pthread_mutex_lock(&reg->mu);
    reg->shutting_down = true;
    pthread_cond_broadcast(&reg->cv);
    ops_copy = reg->cfg.ops;

    for (size_t i = 0u; i < TRIPI_LORA_REG_MAX_ADAPTERS; i++) {
        LoraRegSlot *s = &reg->slots[i];
        while (s->state == TRIPI_LORA_STATE_LOADING) {
            pthread_cond_wait(&reg->cv, &reg->mu);
        }
        if (s->loaded_handle != NULL) {
            to_free[n_free].spec   = s->spec;
            to_free[n_free].handle = s->loaded_handle;
            n_free++;
            s->loaded_handle = NULL;
        }
        s->state = TRIPI_LORA_STATE_EMPTY;
        s->loaded_bytes = 0ULL;
        s->refcount = 0u;
    }
    reg->ram_used_bytes = 0ULL;
    reg->registered_count = 0u;
    pthread_mutex_unlock(&reg->mu);

    invoke_detached_unloads(&ops_copy, to_free, n_free);

    pthread_cond_destroy(&reg->cv);
    pthread_mutex_destroy(&reg->mu);
    free(reg);
}

static int find_slot_by_id_locked(const TriPiLoraRegistry *reg, const char *id) {
    for (size_t i = 0u; i < TRIPI_LORA_REG_MAX_ADAPTERS; i++) {
        if (reg->slots[i].state != TRIPI_LORA_STATE_EMPTY &&
            strcmp(reg->slots[i].spec.id, id) == 0) {
            return (int)i;
        }
    }
    return -1;
}

TriPiLoraRegStatus tripi_lora_registry_register(
    TriPiLoraRegistry *reg,
    const TriPiLoraRegSpec *spec,
    char *err_buf,
    size_t err_cap
) {
    if (!reg || !spec) {
        lreg_set_err(err_buf, err_cap, "invalid registry or adapter specification");
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    if (!tripi_lora_adapter_id_valid(spec->id, strlen(spec->id))) {
        lreg_set_err(err_buf, err_cap, "invalid adapter id '%s' (must match [A-Za-z0-9][A-Za-z0-9._-]{0,62}, no '+')",
                     spec->id);
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    if (!tripi_lora_path_valid(spec->path, strlen(spec->path))) {
        lreg_set_err(err_buf, err_cap, "adapter '%s' path must be an absolute path without '..'", spec->id);
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    if (!tripi_lora_sha256_hex_valid(spec->sha256_hex, strlen(spec->sha256_hex))) {
        lreg_set_err(err_buf, err_cap, "adapter '%s' requires a valid 64-hex immutable SHA-256 digest", spec->id);
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    float def_scale = (spec->default_scale == 0.0f) ? 1.0f : spec->default_scale;
    if (!isfinite(def_scale) || def_scale <= 0.0f || def_scale > reg->cfg.max_scale) {
        lreg_set_err(err_buf, err_cap, "adapter '%s' default_scale must be finite in (0, %.2f]",
                     spec->id, (double)reg->cfg.max_scale);
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    if (spec->ram_bytes == 0ULL) {
        lreg_set_err(err_buf, err_cap, "adapter '%s' requires positive ram_bytes cost", spec->id);
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    if (spec->n_authorized_tenants > TRIPI_LORA_REG_MAX_TENANTS) {
        lreg_set_err(err_buf, err_cap, "adapter '%s' exceeds max authorized tenants (%u)",
                     spec->id, TRIPI_LORA_REG_MAX_TENANTS);
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    for (size_t i = 0u; i < spec->n_authorized_tenants; i++) {
        size_t tlen = strlen(spec->authorized_tenants[i]);
        if (!tripi_auth_tenant_id_valid(spec->authorized_tenants[i], tlen)) {
            lreg_set_err(err_buf, err_cap, "adapter '%s' has invalid tenant id at index %zu", spec->id, i);
            return TRIPI_LORA_REG_ERR_INVALID;
        }
    }
    if (reg->cfg.verify_file_on_register) {
        struct stat st;
        if (stat(spec->path, &st) != 0 || (!S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode))) {
            lreg_set_err(err_buf, err_cap, "adapter '%s' path does not exist: %s", spec->id, spec->path);
            return TRIPI_LORA_REG_ERR_INVALID;
        }
    }

    TriPiLoraRegSpec norm = *spec;
    norm.default_scale = def_scale;
    normalize_hex_lower(spec->sha256_hex, norm.sha256_hex);
    if (norm.required_scopes == TRIPI_AUTH_SCOPE_NONE) {
        norm.required_scopes = TRIPI_AUTH_SCOPE_INFERENCE;
    }

    pthread_mutex_lock(&reg->mu);
    if (reg->shutting_down) {
        pthread_mutex_unlock(&reg->mu);
        lreg_set_err(err_buf, err_cap, "registry is shutting down");
        return TRIPI_LORA_REG_ERR_SHUTDOWN;
    }
    if (find_slot_by_id_locked(reg, norm.id) >= 0) {
        pthread_mutex_unlock(&reg->mu);
        lreg_set_err(err_buf, err_cap, "adapter id '%s' is already registered", norm.id);
        return TRIPI_LORA_REG_ERR_DUPLICATE_ID;
    }
    int free_idx = -1;
    for (size_t i = 0u; i < TRIPI_LORA_REG_MAX_ADAPTERS; i++) {
        if (reg->slots[i].state == TRIPI_LORA_STATE_EMPTY) {
            free_idx = (int)i;
            break;
        }
    }
    if (free_idx < 0) {
        pthread_mutex_unlock(&reg->mu);
        lreg_set_err(err_buf, err_cap, "adapter registry is full (max %u adapters)",
                     TRIPI_LORA_REG_MAX_ADAPTERS);
        return TRIPI_LORA_REG_ERR_CAPACITY;
    }

    LoraRegSlot *s = &reg->slots[free_idx];
    memset(s, 0, sizeof(*s));
    s->state = TRIPI_LORA_STATE_UNLOADED;
    s->spec  = norm;
    reg->registered_count++;
    pthread_mutex_unlock(&reg->mu);
    return TRIPI_LORA_REG_OK;
}

static TriPiLoraRegStatus unload_or_unregister_impl(
    TriPiLoraRegistry *reg,
    const char *adapter_id,
    bool do_remove,
    char *err_buf,
    size_t err_cap
) {
    if (!reg || !adapter_id || !adapter_id[0]) {
        lreg_set_err(err_buf, err_cap, "invalid adapter id");
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    DetachedUnload det;
    memset(&det, 0, sizeof(det));
    bool has_det = false;
    TriPiLoraLoaderOps ops_copy;
    TriPiLoraRegStatus rc = TRIPI_LORA_REG_OK;

    pthread_mutex_lock(&reg->mu);
    ops_copy = reg->cfg.ops;
    int idx = find_slot_by_id_locked(reg, adapter_id);
    if (idx < 0) {
        pthread_mutex_unlock(&reg->mu);
        lreg_set_err(err_buf, err_cap, "adapter '%s' not found", adapter_id);
        return TRIPI_LORA_REG_ERR_NOT_FOUND;
    }
    LoraRegSlot *s = &reg->slots[idx];
    while (s->state == TRIPI_LORA_STATE_LOADING) {
        pthread_cond_wait(&reg->cv, &reg->mu);
        /* Re-validate slot still matches this adapter after waking */
        if (s->state == TRIPI_LORA_STATE_EMPTY || strcmp(s->spec.id, adapter_id) != 0) {
            pthread_mutex_unlock(&reg->mu);
            lreg_set_err(err_buf, err_cap, "adapter '%s' was removed concurrently", adapter_id);
            return TRIPI_LORA_REG_ERR_NOT_FOUND;
        }
    }

    if (s->refcount > 0u) {
        /* Active leases held -> defer teardown until last lease releases! Zero UAF. */
        if (do_remove) {
            s->pending_remove = true;
            s->pending_unload = true;
            s->state          = TRIPI_LORA_STATE_REMOVING;
        } else {
            s->pending_unload = true;
            if (s->state != TRIPI_LORA_STATE_REMOVING) {
                s->state = TRIPI_LORA_STATE_UNLOAD_PENDING;
            }
        }
        rc = TRIPI_LORA_REG_DEFERRED;
        pthread_cond_broadcast(&reg->cv);
        pthread_mutex_unlock(&reg->mu);
        return rc;
    }

    /* refcount == 0 -> detach immediately and teardown outside lock */
    if (s->loaded_handle != NULL) {
        det.spec   = s->spec;
        det.handle = s->loaded_handle;
        has_det    = true;
        s->loaded_handle = NULL;
        if (reg->ram_used_bytes >= s->loaded_bytes) reg->ram_used_bytes -= s->loaded_bytes;
        else reg->ram_used_bytes = 0ULL;
        s->loaded_bytes = 0ULL;
        reg->total_unloads++;
    }
    if (do_remove) {
        memset(s, 0, sizeof(*s));
        s->state = TRIPI_LORA_STATE_EMPTY;
        if (reg->registered_count > 0u) reg->registered_count--;
    } else {
        s->state          = TRIPI_LORA_STATE_UNLOADED;
        s->pending_unload = false;
        s->pending_remove = false;
    }
    pthread_cond_broadcast(&reg->cv);
    pthread_mutex_unlock(&reg->mu);

    if (has_det) invoke_detached_unloads(&ops_copy, &det, 1u);
    return TRIPI_LORA_REG_OK;
}

TriPiLoraRegStatus tripi_lora_registry_unload(
    TriPiLoraRegistry *reg,
    const char *adapter_id,
    char *err_buf,
    size_t err_cap
) {
    return unload_or_unregister_impl(reg, adapter_id, false, err_buf, err_cap);
}

TriPiLoraRegStatus tripi_lora_registry_unregister(
    TriPiLoraRegistry *reg,
    const char *adapter_id,
    char *err_buf,
    size_t err_cap
) {
    return unload_or_unregister_impl(reg, adapter_id, true, err_buf, err_cap);
}

TriPiLoraRegStatus tripi_lora_registry_get_snapshot(
    TriPiLoraRegistry *reg,
    const char *adapter_id,
    TriPiLoraEntrySnapshot *out
) {
    if (!reg || !adapter_id || !out) return TRIPI_LORA_REG_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&reg->mu);
    int idx = find_slot_by_id_locked(reg, adapter_id);
    if (idx < 0) {
        pthread_mutex_unlock(&reg->mu);
        return TRIPI_LORA_REG_ERR_NOT_FOUND;
    }
    const LoraRegSlot *s = &reg->slots[idx];
    out->spec            = s->spec;
    out->state           = s->state;
    out->generation      = s->generation;
    out->refcount        = s->refcount;
    out->loaded_bytes    = s->loaded_bytes;
    out->last_used_tick  = s->last_used_tick;
    out->total_loads     = s->total_loads;
    out->total_evictions = s->total_evictions;
    out->total_acquires  = s->total_acquires;
    out->pending_unload  = s->pending_unload;
    out->pending_remove  = s->pending_remove;
    pthread_mutex_unlock(&reg->mu);
    return TRIPI_LORA_REG_OK;
}

void tripi_lora_registry_stats(TriPiLoraRegistry *reg, TriPiLoraRegistryStats *out) {
    if (!reg || !out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&reg->mu);
    out->registered_count        = reg->registered_count;
    out->ram_budget_bytes        = reg->cfg.ram_budget_bytes;
    out->ram_used_bytes          = reg->ram_used_bytes;
    out->total_loads             = reg->total_loads;
    out->total_unloads           = reg->total_unloads;
    out->total_deferred_unloads  = reg->total_deferred_unloads;
    out->total_lru_evictions     = reg->total_lru_evictions;
    out->total_acquires          = reg->total_acquires;
    out->total_releases          = reg->total_releases;
    out->total_budget_rejections = reg->total_budget_rejections;
    out->total_auth_rejections   = reg->total_auth_rejections;
    out->total_family_rejections = reg->total_family_rejections;
    for (size_t i = 0u; i < TRIPI_LORA_REG_MAX_ADAPTERS; i++) {
        if (reg->slots[i].state == TRIPI_LORA_STATE_LOADED) out->loaded_count++;
        else if (reg->slots[i].state == TRIPI_LORA_STATE_UNLOAD_PENDING ||
                 reg->slots[i].state == TRIPI_LORA_STATE_REMOVING) {
            out->unload_pending_count++;
        }
    }
    pthread_mutex_unlock(&reg->mu);
}

/* ============================================================================
 * Composition Digests, Post-Auth Selection Resolution, E2 & MKKV Integration
 * ============================================================================ */

static int cmp_sel_item_canonical(const void *pa, const void *pb) {
    const TriPiLoraSelectionItem *a = (const TriPiLoraSelectionItem *)pa;
    const TriPiLoraSelectionItem *b = (const TriPiLoraSelectionItem *)pb;
    int c = strcmp(a->id, b->id);
    if (c != 0) return c;
    c = strcmp(a->sha256_hex, b->sha256_hex);
    if (c != 0) return c;
    uint32_t ba = canonical_f32_bits(a->scale);
    uint32_t bb = canonical_f32_bits(b->scale);
    return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
}

void tripi_lora_selection_compute_digests(TriPiLoraSelection *sel) {
    if (!sel) return;
    sel->adapter_digest[0]          = '\0';
    sel->adapter_scale_digest[0]    = '\0';
    sel->canonical_sorted_digest[0] = '\0';
    sel->disable_mkkv_reuse         = (sel->n_items > 0u);
    if (sel->n_items == 0u) return;

    /* 1. Ordered weight-only digest */
    {
        TriPiSha256 h;
        tripi_sha256_init(&h);
        static const char k_dom[] = "tripi.lora.weights.v1";
        tripi_sha256_update(&h, k_dom, sizeof(k_dom));
        sha_u32_le(&h, (uint32_t)sel->n_items);
        for (size_t i = 0u; i < sel->n_items; i++) {
            sha_str_lp(&h, sel->items[i].id);
            sha_str_lp(&h, sel->items[i].sha256_hex);
        }
        uint8_t dig[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&h, dig);
        tripi_sha256_hex(dig, sel->adapter_digest);
    }

    /* 2. Ordered weight + canonical float32 scale digest */
    {
        TriPiSha256 h;
        tripi_sha256_init(&h);
        static const char k_dom[] = "tripi.lora.composition.v1";
        tripi_sha256_update(&h, k_dom, sizeof(k_dom));
        sha_u32_le(&h, (uint32_t)sel->n_items);
        for (size_t i = 0u; i < sel->n_items; i++) {
            sha_str_lp(&h, sel->items[i].id);
            sha_str_lp(&h, sel->items[i].sha256_hex);
            sha_u32_le(&h, canonical_f32_bits(sel->items[i].scale));
        }
        uint8_t dig[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&h, dig);
        tripi_sha256_hex(dig, sel->adapter_scale_digest);
    }

    /* 3. Canonical sorted digest (order-independent diagnostic/identity check) */
    {
        TriPiLoraSelectionItem sorted[TRIPI_LORA_REG_MAX_SELECT];
        memcpy(sorted, sel->items, sel->n_items * sizeof(TriPiLoraSelectionItem));
        qsort(sorted, sel->n_items, sizeof(TriPiLoraSelectionItem), cmp_sel_item_canonical);

        TriPiSha256 h;
        tripi_sha256_init(&h);
        static const char k_dom[] = "tripi.lora.sorted.v1";
        tripi_sha256_update(&h, k_dom, sizeof(k_dom));
        sha_u32_le(&h, (uint32_t)sel->n_items);
        for (size_t i = 0u; i < sel->n_items; i++) {
            sha_str_lp(&h, sorted[i].id);
            sha_str_lp(&h, sorted[i].sha256_hex);
            sha_u32_le(&h, canonical_f32_bits(sorted[i].scale));
        }
        uint8_t dig[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&h, dig);
        tripi_sha256_hex(dig, sel->canonical_sorted_digest);
    }
}

typedef struct {
    char  id[TRIPI_LORA_REG_MAX_ID_LEN + 1u];
    bool  has_scale;
    float scale;
} ParsedAdapterReq;

static bool tenant_is_authorized_for_spec(const TriPiLoraRegSpec *spec,
                                          TriPiAuthMode auth_mode,
                                          const TriPiAuthPrincipal *principal) {
    if (auth_mode == TRIPI_AUTH_MODE_NONE) {
        return true;
    }
    if (!principal || !principal->authenticated) return false;
    if (auth_mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        /* Legacy single key cannot elevate past tenant-restricted adapters unless allow_all_tenants */
        if (spec->allow_all_tenants) return true;
        if (spec->n_authorized_tenants == 0u) return false;
        if (!principal->tenant_id[0]) return false;
        for (size_t i = 0u; i < spec->n_authorized_tenants; i++) {
            if (strcmp(spec->authorized_tenants[i], principal->tenant_id) == 0) return true;
        }
        return false;
    }
    /* Scoped auth mode: enforce BOTH scope and tenant allowlist */
    if ((principal->scopes & spec->required_scopes) != spec->required_scopes) {
        return false;
    }
    if (spec->allow_all_tenants) return true;
    if (!principal->tenant_id[0]) return false;
    for (size_t i = 0u; i < spec->n_authorized_tenants; i++) {
        if (strcmp(spec->authorized_tenants[i], principal->tenant_id) == 0) return true;
    }
    return false;
}

TriPiLoraRegStatus tripi_lora_registry_resolve(
    TriPiLoraRegistry *reg,
    TriPiAuthMode auth_mode,
    const TriPiAuthPrincipal *principal,
    const char *model_field,
    const TriPiJson *jadapters_opt,
    const TriPiLoraBackendTarget *target,
    TriPiLoraKnownModelFn known_model_fn_opt,
    void *known_model_user_opt,
    TriPiLoraSelection *out_sel,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (out_http_status) *out_http_status = 400;
    if (out_sel) memset(out_sel, 0, sizeof(*out_sel));
    if (!reg || !out_sel) {
        lreg_set_err(err_buf, err_cap, "invalid registry or selection output");
        return TRIPI_LORA_REG_ERR_INVALID;
    }

    /* 1. Authenticate FIRST: never resolve/probe adapter registry before auth! */
    if (auth_mode != TRIPI_AUTH_MODE_NONE) {
        if (!principal || !principal->authenticated) {
            pthread_mutex_lock(&reg->mu);
            reg->total_auth_rejections++;
            pthread_mutex_unlock(&reg->mu);
            if (out_http_status) *out_http_status = 401;
            lreg_set_err(err_buf, err_cap, "authentication required before LoRA adapter selection");
            return TRIPI_LORA_REG_ERR_UNAUTHENTICATED;
        }
    }

    const char *mf = model_field ? model_field : "";
    const char *plus = strchr(mf, '+');
    bool has_plus = (plus != NULL);

    /* Validate optional structured adapters JSON */
    bool has_jadapters = false;
    if (jadapters_opt && jadapters_opt->type != TRIPI_JSON_NULL) {
        if (jadapters_opt->type != TRIPI_JSON_ARRAY) {
            lreg_set_err(err_buf, err_cap, "'adapters' must be a JSON array of {id, scale?} objects");
            return TRIPI_LORA_REG_ERR_INVALID;
        }
        has_jadapters = (jadapters_opt->v.arr.len > 0u);
    }

    /* 2. Reject ambiguous dual selectors or catalog model name containing '+' */
    if (has_plus && has_jadapters) {
        lreg_set_err(err_buf, err_cap,
                     "ambiguous LoRA selection: cannot specify both 'base+adapter' model syntax and 'adapters' array");
        return TRIPI_LORA_REG_ERR_AMBIGUOUS;
    }
    if (has_plus && known_model_fn_opt && known_model_fn_opt(mf, known_model_user_opt)) {
        lreg_set_err(err_buf, err_cap,
                     "ambiguous model selector '%s': matches both a catalog model ID and base+adapter syntax",
                     mf);
        return TRIPI_LORA_REG_ERR_AMBIGUOUS;
    }

    ParsedAdapterReq parsed[TRIPI_LORA_REG_MAX_SELECT];
    size_t n_parsed = 0u;
    char base_name[128] = {0};

    if (has_plus) {
        size_t blen = (size_t)(plus - mf);
        if (blen == 0u || blen >= sizeof(base_name)) {
            lreg_set_err(err_buf, err_cap, "invalid base model segment in '%s'", mf);
            return TRIPI_LORA_REG_ERR_INVALID;
        }
        memcpy(base_name, mf, blen);
        base_name[blen] = '\0';

        const char *cur = plus + 1;
        while (true) {
            const char *next = strchr(cur, '+');
            size_t alen = next ? (size_t)(next - cur) : strlen(cur);
            if (alen == 0u) {
                lreg_set_err(err_buf, err_cap, "empty adapter segment in '%s'", mf);
                return TRIPI_LORA_REG_ERR_INVALID;
            }
            if (!tripi_lora_adapter_id_valid(cur, alen)) {
                lreg_set_err(err_buf, err_cap, "invalid adapter id '%.*s' in '%s'", (int)alen, cur, mf);
                return TRIPI_LORA_REG_ERR_INVALID;
            }
            if (n_parsed >= TRIPI_LORA_REG_MAX_SELECT) {
                lreg_set_err(err_buf, err_cap, "too many stacked adapters (max %zu)", TRIPI_LORA_REG_MAX_SELECT);
                return TRIPI_LORA_REG_ERR_INVALID;
            }
            memcpy(parsed[n_parsed].id, cur, alen);
            parsed[n_parsed].id[alen] = '\0';
            parsed[n_parsed].has_scale = false;
            parsed[n_parsed].scale     = 1.0f;
            n_parsed++;
            if (!next) break;
            cur = next + 1;
        }
    } else {
        snprintf(base_name, sizeof(base_name), "%s",
                 mf[0] ? mf : (target ? target->base_model_id : ""));
        if (has_jadapters) {
            if (jadapters_opt->v.arr.len > TRIPI_LORA_REG_MAX_SELECT) {
                lreg_set_err(err_buf, err_cap, "too many stacked adapters in 'adapters' (max %zu)",
                             TRIPI_LORA_REG_MAX_SELECT);
                return TRIPI_LORA_REG_ERR_INVALID;
            }
            for (size_t i = 0u; i < jadapters_opt->v.arr.len; i++) {
                const TriPiJson *item = jadapters_opt->v.arr.items[i];
                if (!item || item->type != TRIPI_JSON_OBJECT) {
                    lreg_set_err(err_buf, err_cap, "adapters[%zu] must be an object", i);
                    return TRIPI_LORA_REG_ERR_INVALID;
                }
                /* Reject unknown keys in adapter object */
                for (size_t k = 0u; k < item->v.obj.len; k++) {
                    const char *kn = item->v.obj.keys[k];
                    if (strcmp(kn, "id") != 0 && strcmp(kn, "scale") != 0) {
                        lreg_set_err(err_buf, err_cap, "adapters[%zu] has unknown field '%s'", i, kn);
                        return TRIPI_LORA_REG_ERR_INVALID;
                    }
                }
                const TriPiJson *jid = tripi_json_get(item, "id");
                if (!jid || jid->type != TRIPI_JSON_STRING ||
                    !tripi_lora_adapter_id_valid(jid->v.str.s, jid->v.str.len)) {
                    lreg_set_err(err_buf, err_cap, "adapters[%zu] requires valid string 'id'", i);
                    return TRIPI_LORA_REG_ERR_INVALID;
                }
                memcpy(parsed[n_parsed].id, jid->v.str.s, jid->v.str.len);
                parsed[n_parsed].id[jid->v.str.len] = '\0';
                parsed[n_parsed].has_scale = false;
                parsed[n_parsed].scale     = 1.0f;

                const TriPiJson *jsc = tripi_json_get(item, "scale");
                if (jsc && jsc->type != TRIPI_JSON_NULL) {
                    double dsc = 0.0;
                    if (!tripi_json_as_f64_finite(jsc, &dsc)) {
                        lreg_set_err(err_buf, err_cap, "adapters[%zu] 'scale' must be a finite number", i);
                        return TRIPI_LORA_REG_ERR_INVALID;
                    }
                    float fsc = (float)dsc;
                    if (!isfinite(fsc) || fsc <= 0.0f || fsc > reg->cfg.max_scale) {
                        lreg_set_err(err_buf, err_cap,
                                     "adapters[%zu] 'scale' (%.4g) out of allowed range (0, %.2f]",
                                     i, dsc, (double)reg->cfg.max_scale);
                        return TRIPI_LORA_REG_ERR_INVALID;
                    }
                    parsed[n_parsed].has_scale = true;
                    parsed[n_parsed].scale     = fsc;
                }
                n_parsed++;
            }
        }
    }

    /* 3. Reject duplicate adapter IDs in the same request */
    for (size_t i = 0u; i < n_parsed; i++) {
        for (size_t j = i + 1u; j < n_parsed; j++) {
            if (strcmp(parsed[i].id, parsed[j].id) == 0) {
                lreg_set_err(err_buf, err_cap, "duplicate adapter id '%s' in selection", parsed[i].id);
                return TRIPI_LORA_REG_ERR_INVALID;
            }
        }
    }

    snprintf(out_sel->base_model_id, sizeof(out_sel->base_model_id), "%s", base_name);

    /* Pure base model (zero adapters): always allowed without family LoRA restrictions */
    if (n_parsed == 0u) {
        out_sel->n_items = 0u;
        tripi_lora_selection_compute_digests(out_sel);
        if (out_http_status) *out_http_status = 200;
        return TRIPI_LORA_REG_OK;
    }

    /* 4. Lookup each adapter, check authorization (403), base model, and family support (400) */
    pthread_mutex_lock(&reg->mu);
    if (reg->shutting_down) {
        pthread_mutex_unlock(&reg->mu);
        if (out_http_status) *out_http_status = 503;
        lreg_set_err(err_buf, err_cap, "LoRA registry is shutting down");
        return TRIPI_LORA_REG_ERR_SHUTDOWN;
    }

    for (size_t i = 0u; i < n_parsed; i++) {
        int idx = find_slot_by_id_locked(reg, parsed[i].id);
        if (idx < 0 || reg->slots[idx].state == TRIPI_LORA_STATE_REMOVING) {
            pthread_mutex_unlock(&reg->mu);
            if (out_http_status) *out_http_status = 404;
            lreg_set_err(err_buf, err_cap, "unknown LoRA adapter '%s'", parsed[i].id);
            return TRIPI_LORA_REG_ERR_NOT_FOUND;
        }
        const TriPiLoraRegSpec *sp = &reg->slots[idx].spec;

        if (!tenant_is_authorized_for_spec(sp, auth_mode, principal)) {
            reg->total_auth_rejections++;
            pthread_mutex_unlock(&reg->mu);
            if (out_http_status) *out_http_status = 403;
            lreg_set_err(err_buf, err_cap,
                         "tenant '%s' is not authorized to use LoRA adapter '%s'",
                         (principal && principal->tenant_id[0]) ? principal->tenant_id : "anonymous",
                         sp->id);
            return TRIPI_LORA_REG_ERR_FORBIDDEN;
        }

        const char *eff_base = base_name[0] ? base_name : (target ? target->base_model_id : "");
        if (sp->base_model_id[0] && eff_base[0] && strcmp(sp->base_model_id, eff_base) != 0) {
            pthread_mutex_unlock(&reg->mu);
            if (out_http_status) *out_http_status = 400;
            lreg_set_err(err_buf, err_cap,
                         "LoRA adapter '%s' is bound to base model '%s', incompatible with '%s'",
                         sp->id, sp->base_model_id, eff_base);
            return TRIPI_LORA_REG_ERR_INVALID;
        }

        TriPiLoraSelectionItem *it = &out_sel->items[i];
        snprintf(it->id, sizeof(it->id), "%s", sp->id);
        snprintf(it->sha256_hex, sizeof(it->sha256_hex), "%s", sp->sha256_hex);
        it->scale       = parsed[i].has_scale ? parsed[i].scale : sp->default_scale;
        it->order_index = (uint32_t)i;
    }
    pthread_mutex_unlock(&reg->mu);

    /* 5. Check backend family eligibility BEFORE attach (Gemma-4 / PixelLM / Nemotron-H / dense-27B NPU) */
    if (target) {
        TriPiLoraRegStatus fst = tripi_lora_check_family_support(target, err_buf, err_cap);
        if (fst != TRIPI_LORA_REG_OK) {
            pthread_mutex_lock(&reg->mu);
            reg->total_family_rejections++;
            pthread_mutex_unlock(&reg->mu);
            memset(out_sel, 0, sizeof(*out_sel));
            if (out_http_status) *out_http_status = tripi_lora_reg_status_http(fst);
            return fst;
        }
    }

    out_sel->n_items = n_parsed;
    tripi_lora_selection_compute_digests(out_sel);
    if (out_http_status) *out_http_status = 200;
    return TRIPI_LORA_REG_OK;
}

int tripi_lora_selection_apply_req_opts(
    const TriPiLoraSelection *sel,
    TriPiReqOptions *opts
) {
    if (!sel || !opts) return -1;

    /* Clear any existing adapter specs on opts first */
    if (opts->adapters) {
        for (size_t i = 0u; i < opts->n_adapters; i++) {
            free(opts->adapters[i].adapter_digest);
        }
        free(opts->adapters);
        opts->adapters   = NULL;
        opts->n_adapters = 0u;
    }

    for (size_t i = 0u; i < sel->n_items; i++) {
        char combined[160];
        snprintf(combined, sizeof(combined), "%s:%s",
                 sel->items[i].id, sel->items[i].sha256_hex);
        if (tripi_req_opts_add_adapter(opts, combined, sel->items[i].scale) != 0) {
            return -1;
        }
    }
    return 0;
}

bool tripi_lora_selection_compatible_with_mkkv(
    const TriPiLoraSelection *sel,
    const char *page_adapter_digest_opt
) {
    if (!sel) return false;
    /* Whenever ANY runtime LoRA adapter is active, automatically disable resident MKKV reuse */
    if (sel->n_items > 0u || sel->disable_mkkv_reuse) {
        return false;
    }
    /* Base model request: compatible only with a base-model MKKV page (no adapter digest) */
    if (page_adapter_digest_opt && page_adapter_digest_opt[0] != '\0') {
        return false;
    }
    return true;
}

/* ============================================================================
 * Refcounted Lease Acquisition, LRU Eviction & Deferred Teardown
 * ============================================================================ */

static void rollback_acquired_slots_locked(TriPiLoraRegistry *reg,
                                           const uint32_t *slot_indices,
                                           size_t count,
                                           DetachedUnload *out_det,
                                           size_t *io_n_det) {
    for (size_t k = 0u; k < count; k++) {
        LoraRegSlot *s = &reg->slots[slot_indices[k]];
        if (s->refcount > 0u) s->refcount--;
        if (s->refcount == 0u && (s->pending_unload || s->pending_remove)) {
            if (s->loaded_handle != NULL && *io_n_det < TRIPI_LORA_REG_MAX_ADAPTERS) {
                out_det[*io_n_det].spec   = s->spec;
                out_det[*io_n_det].handle = s->loaded_handle;
                (*io_n_det)++;
                s->loaded_handle = NULL;
                if (reg->ram_used_bytes >= s->loaded_bytes) reg->ram_used_bytes -= s->loaded_bytes;
                else reg->ram_used_bytes = 0ULL;
                s->loaded_bytes = 0ULL;
                reg->total_unloads++;
                reg->total_deferred_unloads++;
            }
            if (s->pending_remove) {
                memset(s, 0, sizeof(*s));
                s->state = TRIPI_LORA_STATE_EMPTY;
                if (reg->registered_count > 0u) reg->registered_count--;
            } else {
                s->state          = TRIPI_LORA_STATE_UNLOADED;
                s->pending_unload = false;
            }
            pthread_cond_broadcast(&reg->cv);
        }
    }
}

/* Check whether evicting idle (LOADED && refcount == 0) slots can accommodate `needed_bytes`,
 * and if so detach minimum LRU victims into `out_victims`. Caller holds `reg->mu`. */
static bool try_evict_lru_for_bytes_locked(TriPiLoraRegistry *reg,
                                           uint32_t skip_slot,
                                           uint64_t needed_bytes,
                                           DetachedUnload *out_victims,
                                           size_t *out_n_victims) {
    *out_n_victims = 0u;
    if (needed_bytes > reg->cfg.ram_budget_bytes) return false;
    if (reg->ram_used_bytes <= reg->cfg.ram_budget_bytes - needed_bytes) return true;

    uint64_t evictable = 0ULL;
    for (size_t i = 0u; i < TRIPI_LORA_REG_MAX_ADAPTERS; i++) {
        if ((uint32_t)i == skip_slot) continue;
        const LoraRegSlot *s = &reg->slots[i];
        if (s->state == TRIPI_LORA_STATE_LOADED && s->refcount == 0u) {
            evictable += s->loaded_bytes;
        }
    }
    uint64_t deficit = reg->ram_used_bytes - (reg->cfg.ram_budget_bytes - needed_bytes);
    if (evictable < deficit) return false;

    /* Evict smallest last_used_tick first until deficit is cleared */
    while (reg->ram_used_bytes > reg->cfg.ram_budget_bytes - needed_bytes) {
        int best = -1;
        uint64_t best_tick = UINT64_MAX;
        for (size_t i = 0u; i < TRIPI_LORA_REG_MAX_ADAPTERS; i++) {
            if ((uint32_t)i == skip_slot) continue;
            const LoraRegSlot *s = &reg->slots[i];
            if (s->state == TRIPI_LORA_STATE_LOADED && s->refcount == 0u &&
                s->last_used_tick < best_tick) {
                best_tick = s->last_used_tick;
                best      = (int)i;
            }
        }
        if (best < 0) return false;
        LoraRegSlot *v = &reg->slots[best];
        if (v->loaded_handle != NULL && *out_n_victims < TRIPI_LORA_REG_MAX_ADAPTERS) {
            out_victims[*out_n_victims].spec   = v->spec;
            out_victims[*out_n_victims].handle = v->loaded_handle;
            (*out_n_victims)++;
            v->loaded_handle = NULL;
        }
        if (reg->ram_used_bytes >= v->loaded_bytes) reg->ram_used_bytes -= v->loaded_bytes;
        else reg->ram_used_bytes = 0ULL;
        v->loaded_bytes = 0ULL;
        v->state = TRIPI_LORA_STATE_UNLOADED;
        v->total_evictions++;
        reg->total_lru_evictions++;
        reg->total_unloads++;
    }
    return true;
}

typedef struct {
    uint32_t slot_idx;
    size_t   item_idx;
} AcquireSlotRef;

static int cmp_acquire_slot_asc(const void *pa, const void *pb) {
    const AcquireSlotRef *a = (const AcquireSlotRef *)pa;
    const AcquireSlotRef *b = (const AcquireSlotRef *)pb;
    return (a->slot_idx < b->slot_idx) ? -1 : ((a->slot_idx > b->slot_idx) ? 1 : 0);
}

TriPiLoraRegStatus tripi_lora_registry_acquire(
    TriPiLoraRegistry *reg,
    const TriPiLoraSelection *sel,
    TriPiLoraLease *out_lease,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (out_http_status) *out_http_status = 400;
    if (out_lease) memset(out_lease, 0, sizeof(*out_lease));
    if (!reg || !sel || !out_lease) {
        lreg_set_err(err_buf, err_cap, "invalid arguments to tripi_lora_registry_acquire");
        return TRIPI_LORA_REG_ERR_INVALID;
    }

    /* Base-only selection needs no adapter slots */
    if (sel->n_items == 0u) {
        out_lease->reg       = reg;
        out_lease->active    = true;
        out_lease->selection = *sel;
        out_lease->n_entries = 0u;
        tripi_lora_selection_compute_digests(&out_lease->selection);
        if (out_http_status) *out_http_status = 200;
        return TRIPI_LORA_REG_OK;
    }
    if (sel->n_items > TRIPI_LORA_REG_MAX_SELECT) {
        lreg_set_err(err_buf, err_cap, "too many adapters in selection");
        return TRIPI_LORA_REG_ERR_INVALID;
    }

    uint32_t req_slots[TRIPI_LORA_REG_MAX_SELECT];
    AcquireSlotRef sorted_slots[TRIPI_LORA_REG_MAX_SELECT];
    uint32_t acquired_slots[TRIPI_LORA_REG_MAX_SELECT];
    size_t n_acquired = 0u;
    TriPiLoraLoaderOps ops_copy;
    bool verify_digest = false;

    pthread_mutex_lock(&reg->mu);
    if (reg->shutting_down) {
        pthread_mutex_unlock(&reg->mu);
        if (out_http_status) *out_http_status = 503;
        lreg_set_err(err_buf, err_cap, "LoRA registry is shutting down");
        return TRIPI_LORA_REG_ERR_SHUTDOWN;
    }
    ops_copy      = reg->cfg.ops;
    verify_digest = reg->cfg.verify_digest_on_load;

    /* Locate all requested slots and verify immutable digest alignment */
    for (size_t i = 0u; i < sel->n_items; i++) {
        int idx = find_slot_by_id_locked(reg, sel->items[i].id);
        if (idx < 0 || reg->slots[idx].state == TRIPI_LORA_STATE_REMOVING) {
            pthread_mutex_unlock(&reg->mu);
            if (out_http_status) *out_http_status = 404;
            lreg_set_err(err_buf, err_cap, "LoRA adapter '%s' not found", sel->items[i].id);
            return TRIPI_LORA_REG_ERR_NOT_FOUND;
        }
        if (sel->items[i].sha256_hex[0] &&
            strcmp(reg->slots[idx].spec.sha256_hex, sel->items[i].sha256_hex) != 0) {
            pthread_mutex_unlock(&reg->mu);
            if (out_http_status) *out_http_status = 500;
            lreg_set_err(err_buf, err_cap, "LoRA adapter '%s' digest mismatch", sel->items[i].id);
            return TRIPI_LORA_REG_ERR_DIGEST_MISMATCH;
        }
        req_slots[i]             = (uint32_t)idx;
        sorted_slots[i].slot_idx = (uint32_t)idx;
        sorted_slots[i].item_idx = i;
    }

    /* Deduplicate check & canonical ascending slot order for deadlock-free loading */
    qsort(sorted_slots, sel->n_items, sizeof(AcquireSlotRef), cmp_acquire_slot_asc);
    for (size_t i = 1u; i < sel->n_items; i++) {
        if (sorted_slots[i].slot_idx == sorted_slots[i - 1u].slot_idx) {
            pthread_mutex_unlock(&reg->mu);
            lreg_set_err(err_buf, err_cap, "duplicate adapter in selection");
            return TRIPI_LORA_REG_ERR_INVALID;
        }
    }

    TriPiLoraRegStatus fail_st = TRIPI_LORA_REG_OK;

    for (size_t i = 0u; i < sel->n_items; i++) {
        uint32_t sidx     = sorted_slots[i].slot_idx;
        size_t   item_idx = sorted_slots[i].item_idx;
        LoraRegSlot *s    = &reg->slots[sidx];

        for (;;) {
            if (reg->shutting_down) {
                fail_st = TRIPI_LORA_REG_ERR_SHUTDOWN;
                lreg_set_err(err_buf, err_cap, "LoRA registry shutting down");
                break;
            }
            if (s->state == TRIPI_LORA_STATE_LOADING) {
                pthread_cond_wait(&reg->cv, &reg->mu);
                continue;
            }
            /* Re-verify slot identity & immutable SHA-256 after any wait/unlock */
            if (s->state == TRIPI_LORA_STATE_EMPTY || s->state == TRIPI_LORA_STATE_REMOVING ||
                strcmp(s->spec.id, sel->items[item_idx].id) != 0) {
                fail_st = TRIPI_LORA_REG_ERR_NOT_FOUND;
                lreg_set_err(err_buf, err_cap, "LoRA adapter '%s' removed or replaced during acquire",
                             sel->items[item_idx].id);
                break;
            }
            if (sel->items[item_idx].sha256_hex[0] &&
                strcmp(s->spec.sha256_hex, sel->items[item_idx].sha256_hex) != 0) {
                fail_st = TRIPI_LORA_REG_ERR_DIGEST_MISMATCH;
                lreg_set_err(err_buf, err_cap, "LoRA adapter '%s' digest changed during acquire",
                             sel->items[item_idx].id);
                break;
            }
            if (s->state == TRIPI_LORA_STATE_UNLOAD_PENDING) {
                fail_st = TRIPI_LORA_REG_ERR_UNLOADING;
                lreg_set_err(err_buf, err_cap, "LoRA adapter '%s' is pending unload", s->spec.id);
                break;
            }
            if (s->state == TRIPI_LORA_STATE_LOADED) {
                s->refcount++;
                s->last_used_tick = ++reg->lru_clock;
                s->total_acquires++;
                acquired_slots[n_acquired++] = sidx;
                break;
            }

            /* s->state == TRIPI_LORA_STATE_UNLOADED -> check RAM budget + evict LRU idle */
            DetachedUnload victims[TRIPI_LORA_REG_MAX_ADAPTERS];
            size_t n_victims = 0u;
            uint64_t est_bytes = s->spec.ram_bytes;
            if (!try_evict_lru_for_bytes_locked(reg, sidx, est_bytes, victims, &n_victims)) {
                reg->total_budget_rejections++;
                fail_st = TRIPI_LORA_REG_ERR_BUDGET_EXCEEDED;
                lreg_set_err(err_buf, err_cap,
                             "LoRA RAM budget exceeded loading '%s' (need %llu B, used %llu / %llu B)",
                             s->spec.id,
                             (unsigned long long)est_bytes,
                             (unsigned long long)reg->ram_used_bytes,
                             (unsigned long long)reg->cfg.ram_budget_bytes);
                break;
            }

            /* Reserve estimated RAM and enter LOADING state */
            reg->ram_used_bytes += est_bytes;
            s->reserved_bytes    = est_bytes;
            s->state             = TRIPI_LORA_STATE_LOADING;
            TriPiLoraRegSpec spec_copy = s->spec;
            pthread_mutex_unlock(&reg->mu);

            /* Unload evicted LRU victims outside registry lock */
            invoke_detached_unloads(&ops_copy, victims, n_victims);

            /* Fail-closed on-disk SHA-256 verification before load */
            bool digest_ok = true;
            if (verify_digest) {
                struct stat st;
                char actual_hex[TRIPI_SHA256_HEX];
                if (stat(spec_copy.path, &st) != 0 || !S_ISREG(st.st_mode)) {
                    digest_ok = false;
                    lreg_set_err(err_buf, err_cap,
                                 "LoRA adapter '%s' missing or non-regular file during SHA-256 check",
                                 spec_copy.id);
                } else if (lora_sha256_file_full(spec_copy.path, actual_hex) != 0 ||
                           strcmp(actual_hex, spec_copy.sha256_hex) != 0) {
                    digest_ok = false;
                    lreg_set_err(err_buf, err_cap,
                                 "LoRA adapter '%s' SHA-256 verification failed", spec_copy.id);
                }
            }

            void *handle = NULL;
            uint64_t actual_bytes = est_bytes;
            int lrc = 0;
            if (digest_ok) {
                if (ops_copy.load_adapter) {
                    lrc = ops_copy.load_adapter(&spec_copy, &handle, &actual_bytes,
                                                err_buf, err_cap, ops_copy.user);
                } else {
                    /* Synthetic non-NULL sentinel handle when no external loader is installed */
                    handle = (void *)(uintptr_t)(sidx + 1u);
                }
                if (lrc == 0 && actual_bytes == 0ULL) actual_bytes = est_bytes;
            }

            pthread_mutex_lock(&reg->mu);
            /* Release temporary reservation before committing actual_bytes */
            if (reg->ram_used_bytes >= est_bytes) reg->ram_used_bytes -= est_bytes;
            else reg->ram_used_bytes = 0ULL;
            s->reserved_bytes = 0ULL;

            /* Never publish a freshly loaded handle if registry shutdown began during load.
             * Roll back any prior acquired slots while s->state is still LOADING (holding off
             * destroy()), then transition to UNLOADED, unlock, unload outside lock, and return
             * immediately without ever touching `reg` again! */
            if (reg->shutting_down) {
                DetachedUnload deferred[TRIPI_LORA_REG_MAX_ADAPTERS];
                size_t n_deferred = 0u;
                rollback_acquired_slots_locked(reg, acquired_slots, n_acquired, deferred, &n_deferred);
                s->state = TRIPI_LORA_STATE_UNLOADED;
                pthread_cond_broadcast(&reg->cv);
                pthread_mutex_unlock(&reg->mu);
                if (digest_ok && lrc == 0 && handle != NULL) {
                    DetachedUnload disc = { spec_copy, handle };
                    invoke_detached_unloads(&ops_copy, &disc, 1u);
                }
                invoke_detached_unloads(&ops_copy, deferred, n_deferred);
                lreg_set_err(err_buf, err_cap, "LoRA registry shutting down during load of '%s'",
                             spec_copy.id);
                if (out_http_status) *out_http_status = 503;
                return TRIPI_LORA_REG_ERR_SHUTDOWN;
            }

            if (!digest_ok || lrc != 0) {
                s->state = TRIPI_LORA_STATE_UNLOADED;
                pthread_cond_broadcast(&reg->cv);
                fail_st = !digest_ok ? TRIPI_LORA_REG_ERR_DIGEST_MISMATCH : TRIPI_LORA_REG_ERR_LOAD_FAILED;
                if (err_buf && !err_buf[0]) {
                    lreg_set_err(err_buf, err_cap, "failed to load LoRA adapter '%s'", spec_copy.id);
                }
                break;
            }

            /* Check actual_bytes against budget if loader reported larger size than estimate */
            if (actual_bytes > reg->cfg.ram_budget_bytes ||
                reg->ram_used_bytes > reg->cfg.ram_budget_bytes - actual_bytes) {
                DetachedUnload deferred[TRIPI_LORA_REG_MAX_ADAPTERS];
                size_t n_deferred = 0u;
                rollback_acquired_slots_locked(reg, acquired_slots, n_acquired, deferred, &n_deferred);
                s->state = TRIPI_LORA_STATE_UNLOADED;
                reg->total_budget_rejections++;
                pthread_cond_broadcast(&reg->cv);
                pthread_mutex_unlock(&reg->mu);
                DetachedUnload over = { spec_copy, handle };
                invoke_detached_unloads(&ops_copy, &over, 1u);
                invoke_detached_unloads(&ops_copy, deferred, n_deferred);
                lreg_set_err(err_buf, err_cap,
                             "LoRA adapter '%s' actual RAM (%llu B) exceeds budget",
                             spec_copy.id, (unsigned long long)actual_bytes);
                if (out_http_status) *out_http_status = 400;
                return TRIPI_LORA_REG_ERR_BUDGET_EXCEEDED;
            }

            reg->ram_used_bytes += actual_bytes;
            s->loaded_handle     = handle;
            s->loaded_bytes      = actual_bytes;
            s->generation++;
            s->total_loads++;
            reg->total_loads++;
            s->state             = TRIPI_LORA_STATE_LOADED;
            s->refcount          = 1u;
            s->last_used_tick    = ++reg->lru_clock;
            s->total_acquires++;
            acquired_slots[n_acquired++] = sidx;
            pthread_cond_broadcast(&reg->cv);
            break;
        }

        if (fail_st != TRIPI_LORA_REG_OK) break;
    }

    if (fail_st != TRIPI_LORA_REG_OK) {
        DetachedUnload deferred[TRIPI_LORA_REG_MAX_ADAPTERS];
        size_t n_deferred = 0u;
        rollback_acquired_slots_locked(reg, acquired_slots, n_acquired, deferred, &n_deferred);
        pthread_mutex_unlock(&reg->mu);
        invoke_detached_unloads(&ops_copy, deferred, n_deferred);
        if (out_http_status) *out_http_status = tripi_lora_reg_status_http(fail_st);
        return fail_st;
    }

    /* Populate lease in caller's exact selection order */
    out_lease->reg       = reg;
    out_lease->active    = true;
    out_lease->selection = *sel;
    out_lease->n_entries = sel->n_items;
    for (size_t i = 0u; i < sel->n_items; i++) {
        uint32_t sidx = req_slots[i];
        const LoraRegSlot *s = &reg->slots[sidx];
        out_lease->slot_indices[i] = sidx;
        out_lease->generations[i]  = s->generation;
        out_lease->handles[i]      = s->loaded_handle;
    }
    tripi_lora_selection_compute_digests(&out_lease->selection);
    reg->total_acquires++;
    pthread_mutex_unlock(&reg->mu);

    if (out_http_status) *out_http_status = 200;
    return TRIPI_LORA_REG_OK;
}

void tripi_lora_registry_release(TriPiLoraLease *lease) {
    if (!lease || !lease->active || !lease->reg) return;
    TriPiLoraRegistry *reg = lease->reg;
    DetachedUnload deferred[TRIPI_LORA_REG_MAX_ADAPTERS];
    size_t n_deferred = 0u;
    TriPiLoraLoaderOps ops_copy;

    pthread_mutex_lock(&reg->mu);
    ops_copy = reg->cfg.ops;
    rollback_acquired_slots_locked(reg, lease->slot_indices, lease->n_entries, deferred, &n_deferred);
    if (lease->n_entries > 0u) reg->total_releases++;
    pthread_mutex_unlock(&reg->mu);

    invoke_detached_unloads(&ops_copy, deferred, n_deferred);
    memset(lease, 0, sizeof(*lease));
}

/* ============================================================================
 * Batching Compatibility Predicate
 * ============================================================================ */

bool tripi_lora_can_batch_together(
    const TriPiLoraSelection *a,
    const TriPiLoraSelection *b
) {
    if (!a || !b) return false;
    if (a->n_items != b->n_items) return false;
    for (size_t i = 0u; i < a->n_items; i++) {
        if (strcmp(a->items[i].id, b->items[i].id) != 0) return false;
        if (strcmp(a->items[i].sha256_hex, b->items[i].sha256_hex) != 0) return false;
        if (canonical_f32_bits(a->items[i].scale) != canonical_f32_bits(b->items[i].scale)) {
            return false;
        }
    }
    return true;
}

bool tripi_lora_can_batch_leases(
    const TriPiLoraLease *a,
    const TriPiLoraLease *b
) {
    if (!a || !b || !a->active || !b->active) return false;
    if (a->n_entries != b->n_entries) return false;
    if (!tripi_lora_can_batch_together(&a->selection, &b->selection)) return false;
    for (size_t i = 0u; i < a->n_entries; i++) {
        if (a->slot_indices[i] != b->slot_indices[i] ||
            a->generations[i] != b->generations[i]) {
            return false;
        }
    }
    return true;
}

/* ============================================================================
 * Quiescent Owner Boundary Switching
 * ============================================================================ */

int tripi_lora_owner_init(
    TriPiLoraOwnerCtx *owner,
    void *exec_ctx,
    const TriPiLoraBackendTarget *target,
    const TriPiLoraLoaderOps *ops
) {
    if (!owner || !target) return -1;
    memset(owner, 0, sizeof(*owner));
    if (pthread_mutex_init(&owner->mu, NULL) != 0) return -1;
    owner->inited   = true;
    owner->exec_ctx = exec_ctx;
    owner->target   = *target;
    if (ops) owner->ops = *ops;
    /* Starts cleanly bound to base model (n_items == 0) */
    owner->has_active_binding = true;
    snprintf(owner->active_selection.base_model_id,
             sizeof(owner->active_selection.base_model_id), "%s", target->base_model_id);
    tripi_lora_selection_compute_digests(&owner->active_selection);
    return 0;
}

void tripi_lora_owner_destroy(TriPiLoraOwnerCtx *owner) {
    if (!owner || !owner->inited) return;
    pthread_mutex_lock(&owner->mu);
    if (owner->has_active_binding && owner->active_selection.n_items > 0u &&
        owner->ops.detach_selection) {
        owner->ops.detach_selection(owner->exec_ctx, owner->ops.user);
    }
    owner->has_active_binding = false;
    owner->in_flight_requests = 0u;
    pthread_mutex_unlock(&owner->mu);
    pthread_mutex_destroy(&owner->mu);
    owner->inited = false;
}

TriPiLoraRegStatus tripi_lora_owner_switch_quiescent(
    TriPiLoraOwnerCtx *owner,
    const TriPiLoraLease *lease,
    bool *out_caches_invalidated,
    char *err_buf,
    size_t err_cap
) {
    if (out_caches_invalidated) *out_caches_invalidated = false;
    if (!owner || !owner->inited || !lease || !lease->active) {
        lreg_set_err(err_buf, err_cap, "invalid owner context or inactive LoRA lease");
        return TRIPI_LORA_REG_ERR_INVALID;
    }

    pthread_mutex_lock(&owner->mu);

    /* Byte-identical adapter set already bound -> no switch, preserve caches */
    if (owner->has_active_binding &&
        tripi_lora_can_batch_together(&owner->active_selection, &lease->selection)) {
        pthread_mutex_unlock(&owner->mu);
        return TRIPI_LORA_REG_OK;
    }

    /* Enforce quiescent owner boundary: NEVER switch while requests are in flight */
    if (owner->in_flight_requests > 0u) {
        owner->total_quiescence_rejects++;
        pthread_mutex_unlock(&owner->mu);
        lreg_set_err(err_buf, err_cap,
                     "cannot switch LoRA adapter while %u request(s) are in flight on owner",
                     owner->in_flight_requests);
        return TRIPI_LORA_REG_ERR_NOT_QUIESCENT;
    }

    /* Enforce family eligibility BEFORE attach when activating any adapter */
    if (lease->selection.n_items > 0u) {
        TriPiLoraRegStatus fst = tripi_lora_check_family_support(&owner->target, err_buf, err_cap);
        if (fst != TRIPI_LORA_REG_OK) {
            pthread_mutex_unlock(&owner->mu);
            return fst;
        }
    }

    /* Always detach previous adapter binding first */
    if (owner->has_active_binding && owner->active_selection.n_items > 0u &&
        owner->ops.detach_selection) {
        owner->ops.detach_selection(owner->exec_ctx, owner->ops.user);
    }

    if (lease->selection.n_items > 0u && owner->ops.attach_selection) {
        int arc = owner->ops.attach_selection(owner->exec_ctx,
                                              &lease->selection,
                                              lease->handles,
                                              lease->n_entries,
                                              err_buf,
                                              err_cap,
                                              owner->ops.user);
        if (arc != 0) {
            /* Failed attach cleanup: force clean base state so zero stale/partial state persists */
            if (owner->ops.detach_selection) {
                owner->ops.detach_selection(owner->exec_ctx, owner->ops.user);
            }
            memset(&owner->active_selection, 0, sizeof(owner->active_selection));
            snprintf(owner->active_selection.base_model_id,
                     sizeof(owner->active_selection.base_model_id), "%s",
                     owner->target.base_model_id);
            tripi_lora_selection_compute_digests(&owner->active_selection);
            owner->has_active_binding = true;
            owner->total_attach_failures++;
            owner->total_cache_invalidations++;
            if (out_caches_invalidated) *out_caches_invalidated = true;
            pthread_mutex_unlock(&owner->mu);
            if (err_buf && !err_buf[0]) {
                lreg_set_err(err_buf, err_cap, "backend failed to attach LoRA adapter selection");
            }
            return TRIPI_LORA_REG_ERR_ATTACH_FAILED;
        }
    }

    owner->active_selection = lease->selection;
    owner->has_active_binding = true;
    owner->total_switches++;
    owner->total_cache_invalidations++;
    if (out_caches_invalidated) *out_caches_invalidated = true;
    pthread_mutex_unlock(&owner->mu);
    return TRIPI_LORA_REG_OK;
}

TriPiLoraRegStatus tripi_lora_owner_begin_request(
    TriPiLoraOwnerCtx *owner,
    const TriPiLoraLease *lease,
    char *err_buf,
    size_t err_cap
) {
    if (!owner || !owner->inited || !lease || !lease->active) {
        lreg_set_err(err_buf, err_cap, "invalid owner context or inactive lease");
        return TRIPI_LORA_REG_ERR_INVALID;
    }
    pthread_mutex_lock(&owner->mu);
    if (!owner->has_active_binding ||
        !tripi_lora_can_batch_together(&owner->active_selection, &lease->selection)) {
        pthread_mutex_unlock(&owner->mu);
        lreg_set_err(err_buf, err_cap,
                     "request LoRA selection is incompatible with owner's currently active batch binding");
        return TRIPI_LORA_REG_ERR_NOT_QUIESCENT;
    }
    owner->in_flight_requests++;
    pthread_mutex_unlock(&owner->mu);
    return TRIPI_LORA_REG_OK;
}

void tripi_lora_owner_end_request(TriPiLoraOwnerCtx *owner) {
    if (!owner || !owner->inited) return;
    pthread_mutex_lock(&owner->mu);
    if (owner->in_flight_requests > 0u) owner->in_flight_requests--;
    pthread_mutex_unlock(&owner->mu);
}
