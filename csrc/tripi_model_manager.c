/*
 * tripi_model_manager.c - Owned Model Catalog Parser (S3) & Runtime Lease/Eviction Manager (S4).
 *
 * S3: Built strictly on tripi_strict_cfg.{h,c} (A5) with zero engine DSO link dependency.
 * Every parsed or synthesized string is individually heap-allocated and owned by its
 * TriPiCatalogModelSpec so freeing source JSON or moving structs never dangles a pointer.
 *
 * S4: Generation-checked leases, memory/device admission, LRU eviction, monotonic TTL background
 * reaping, off-listener slow destruction queue, drain/reload semantics, and clean shutdown.
 */
#define _GNU_SOURCE
#include "tripi_model_manager.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "tripi_strict_cfg.h"

/* ============================================================================
 * Internal Error & Allocation Helpers
 * ============================================================================ */

static void mm_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static char *mm_strndup_owned(const char *s, size_t len) {
    if (!s) return NULL;
    char *copy = (char *)malloc(len + 1u);
    if (!copy) return NULL;
    if (len > 0) memcpy(copy, s, len);
    copy[len] = '\0';
    return copy;
}

static char *mm_strdup_owned(const char *s) {
    if (!s) return NULL;
    return mm_strndup_owned(s, strlen(s));
}

static uint64_t mm_fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* ============================================================================
 * Enum Name & Parse Helpers
 * ============================================================================ */

const char *tripi_model_role_name(TriPiModelRole role) {
    switch (role) {
        case TRIPI_MODEL_ROLE_CHAT:         return "chat";
        case TRIPI_MODEL_ROLE_COMPLETION:   return "completion";
        case TRIPI_MODEL_ROLE_EMBED_STATIC: return "embed_static";
        case TRIPI_MODEL_ROLE_EMBED:        return "embed";
        case TRIPI_MODEL_ROLE_RERANK:       return "rerank";
        case TRIPI_MODEL_ROLE_VISION:       return "vision";
        case TRIPI_MODEL_ROLE_IMAGE:        return "image";
        case TRIPI_MODEL_ROLE_DETECT:       return "detect";
    }
    return "unknown";
}

int tripi_model_role_parse(const char *s, TriPiModelRole *out) {
    if (!s || !s[0]) return -1;
    TriPiModelRole r;
    if      (strcmp(s, "chat") == 0)         r = TRIPI_MODEL_ROLE_CHAT;
    else if (strcmp(s, "completion") == 0)   r = TRIPI_MODEL_ROLE_COMPLETION;
    else if (strcmp(s, "embed_static") == 0) r = TRIPI_MODEL_ROLE_EMBED_STATIC;
    else if (strcmp(s, "embed") == 0)        r = TRIPI_MODEL_ROLE_EMBED;
    else if (strcmp(s, "rerank") == 0)       r = TRIPI_MODEL_ROLE_RERANK;
    else if (strcmp(s, "vision") == 0)       r = TRIPI_MODEL_ROLE_VISION;
    else if (strcmp(s, "image") == 0)        r = TRIPI_MODEL_ROLE_IMAGE;
    else if (strcmp(s, "detect") == 0)       r = TRIPI_MODEL_ROLE_DETECT;
    else return -1;
    if (out) *out = r;
    return 0;
}

const char *tripi_device_policy_name(TriPiDevicePolicy policy) {
    switch (policy) {
        case TRIPI_DEV_POLICY_AUTO:  return "auto";
        case TRIPI_DEV_POLICY_CPU:   return "cpu";
        case TRIPI_DEV_POLICY_NPU:   return "npu";
        case TRIPI_DEV_POLICY_GPU:   return "gpu";
        case TRIPI_DEV_POLICY_ACCEL: return "accel";
    }
    return "unknown";
}

int tripi_device_policy_parse(const char *s, TriPiDevicePolicy *out) {
    if (!s || !s[0]) return -1;
    TriPiDevicePolicy p;
    if      (strcmp(s, "auto") == 0)  p = TRIPI_DEV_POLICY_AUTO;
    else if (strcmp(s, "cpu") == 0)   p = TRIPI_DEV_POLICY_CPU;
    else if (strcmp(s, "npu") == 0)   p = TRIPI_DEV_POLICY_NPU;
    else if (strcmp(s, "gpu") == 0)   p = TRIPI_DEV_POLICY_GPU;
    else if (strcmp(s, "accel") == 0) p = TRIPI_DEV_POLICY_ACCEL;
    else return -1;
    if (out) *out = p;
    return 0;
}

uint32_t tripi_model_spec_default_domains(const TriPiCatalogModelSpec *spec) {
    if (!spec) return TRIPI_LEASE_DEV_CPU;
    if (spec->role == TRIPI_MODEL_ROLE_EMBED_STATIC) return TRIPI_LEASE_DEV_CPU;
    switch (spec->device_policy) {
        case TRIPI_DEV_POLICY_CPU:
            return TRIPI_LEASE_DEV_CPU;
        case TRIPI_DEV_POLICY_NPU:
            return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU;
        case TRIPI_DEV_POLICY_GPU: {
            uint32_t d = TRIPI_LEASE_DEV_CPU;
            if (spec->role == TRIPI_MODEL_ROLE_VISION ||
                (spec->mmproj_path && spec->mmproj_path[0])) {
                d |= TRIPI_LEASE_DEV_GPU_HEAD | TRIPI_LEASE_DEV_GPU_VISION;
            } else if (spec->role == TRIPI_MODEL_ROLE_IMAGE) {
                d |= TRIPI_LEASE_DEV_GPU_AUX;
            } else {
                d |= TRIPI_LEASE_DEV_GPU_HEAD;
            }
            return d;
        }
        case TRIPI_DEV_POLICY_ACCEL: {
            uint32_t d = TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU | TRIPI_LEASE_DEV_GPU_HEAD;
            if (spec->role == TRIPI_MODEL_ROLE_VISION ||
                (spec->mmproj_path && spec->mmproj_path[0])) {
                d |= TRIPI_LEASE_DEV_GPU_VISION;
            }
            return d;
        }
        case TRIPI_DEV_POLICY_AUTO:
        default: {
            uint32_t d = TRIPI_LEASE_DEV_CPU;
            bool has_lora   = (spec->lora_path != NULL && spec->lora_path[0] != '\0');
            bool has_stream = (spec->stream_path != NULL && spec->stream_path[0] != '\0');
            if (spec->npu_policy == TRIPI_POLICY_ON) {
                d |= TRIPI_LEASE_DEV_NPU;
            } else if (spec->npu_policy == TRIPI_POLICY_AUTO && !has_lora && !has_stream) {
                if (spec->role == TRIPI_MODEL_ROLE_CHAT ||
                    spec->role == TRIPI_MODEL_ROLE_COMPLETION ||
                    spec->role == TRIPI_MODEL_ROLE_VISION ||
                    spec->role == TRIPI_MODEL_ROLE_IMAGE ||
                    spec->role == TRIPI_MODEL_ROLE_DETECT ||
                    (spec->tnpu_path && spec->tnpu_path[0]) ||
                    (spec->npu_cache_dir && spec->npu_cache_dir[0])) {
                    d |= TRIPI_LEASE_DEV_NPU;
                }
            }
            if (spec->gpu_head_policy == TRIPI_POLICY_ON ||
                spec->gpu_head_policy == TRIPI_POLICY_AUTO ||
                spec->gpu_head_frac > 0.0f) {
                d |= TRIPI_LEASE_DEV_GPU_HEAD;
            }
            if (spec->role == TRIPI_MODEL_ROLE_VISION ||
                (spec->mmproj_path && spec->mmproj_path[0])) {
                d |= TRIPI_LEASE_DEV_GPU_VISION;
            }
            if (spec->role == TRIPI_MODEL_ROLE_IMAGE &&
                spec->gpu_head_policy != TRIPI_POLICY_OFF) {
                d |= TRIPI_LEASE_DEV_GPU_AUX;
            }
            return d;
        }
    }
}

const char *tripi_model_state_name(TriPiModelState state) {
    switch (state) {
        case TRIPI_MODEL_STATE_EMPTY:     return "EMPTY";
        case TRIPI_MODEL_STATE_LOADING:   return "LOADING";
        case TRIPI_MODEL_STATE_READY:     return "READY";
        case TRIPI_MODEL_STATE_DRAINING:  return "DRAINING";
        case TRIPI_MODEL_STATE_RELOADING: return "RELOADING";
        case TRIPI_MODEL_STATE_FAULTED:   return "FAULTED";
    }
    return "UNKNOWN";
}

const char *tripi_model_policy_name(TriPiPolicy p) {
    if (p == TRIPI_POLICY_AUTO) return "auto";
    if (p == TRIPI_POLICY_OFF)  return "off";
    if (p == TRIPI_POLICY_ON)   return "on";
    return "invalid";
}

int tripi_model_policy_parse(const char *s, bool allow_kv_words, TriPiPolicy *out) {
    if (!s || !s[0]) return -1;
    TriPiPolicy p;
    if      (strcmp(s, "auto") == 0) p = TRIPI_POLICY_AUTO;
    else if (strcmp(s, "off") == 0)  p = TRIPI_POLICY_OFF;
    else if (strcmp(s, "on") == 0)   p = TRIPI_POLICY_ON;
    else if (allow_kv_words && strcmp(s, "exact") == 0)   p = TRIPI_POLICY_OFF;
    else if (allow_kv_words && strcmp(s, "bounded") == 0) p = TRIPI_POLICY_ON;
    else return -1;
    if (out) *out = p;
    return 0;
}

/* ============================================================================
 * Strict Identifier, Template & Path Validation
 * ============================================================================ */

static bool mm_is_id_char(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ||
           (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') ||
           c == '.' || c == '_' || c == ':' || c == '/' || c == '-';
}

static bool mm_is_template_char(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ||
           (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') ||
           c == '.' || c == '_' || c == '-';
}

int tripi_model_id_validate(const char *id, size_t len, char *err_buf, size_t err_cap) {
    if (!id || len == 0) {
        mm_set_err(err_buf, err_cap, "model ID must not be empty");
        return -1;
    }
    if (len > TRIPI_CATALOG_ID_MAX_LEN) {
        mm_set_err(err_buf, err_cap, "model ID length %zu exceeds maximum %u",
                   len, (unsigned)TRIPI_CATALOG_ID_MAX_LEN);
        return -1;
    }
    if (id[0] == '/' || id[len - 1u] == '/') {
        mm_set_err(err_buf, err_cap, "model ID must not start or end with '/'");
        return -1;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)id[i];
        if (!mm_is_id_char(c)) {
            if (c == '\0') {
                mm_set_err(err_buf, err_cap, "embedded NUL byte not allowed in model ID");
            } else if (c <= 0x20u || c == 0x7Fu) {
                mm_set_err(err_buf, err_cap, "whitespace or control character not allowed in model ID");
            } else {
                mm_set_err(err_buf, err_cap, "invalid character 0x%02x in model ID (allowed: [A-Za-z0-9._:/-])",
                           (unsigned)c);
            }
            return -1;
        }
        if (c == '.' && i + 1u < len && id[i + 1u] == '.') {
            mm_set_err(err_buf, err_cap, "path traversal sequence '..' not allowed in model ID");
            return -1;
        }
        if (c == '/' && i + 1u < len && id[i + 1u] == '/') {
            mm_set_err(err_buf, err_cap, "consecutive '//' not allowed in model ID");
            return -1;
        }
    }
    /* Reject bare "." or any '/' path segment equal to "." or ".." */
    size_t seg_start = 0;
    for (size_t i = 0; i <= len; i++) {
        if (i == len || id[i] == '/') {
            size_t seg_len = i - seg_start;
            if ((seg_len == 1u && id[seg_start] == '.') ||
                (seg_len == 2u && id[seg_start] == '.' && id[seg_start + 1u] == '.')) {
                mm_set_err(err_buf, err_cap, "path traversal segment not allowed in model ID");
                return -1;
            }
            seg_start = i + 1u;
        }
    }
    return 0;
}

int tripi_model_path_validate(const char *path, size_t len, char *err_buf, size_t err_cap) {
    if (!path || len == 0) {
        mm_set_err(err_buf, err_cap, "path must not be empty");
        return -1;
    }
    if (len > TRIPI_CATALOG_PATH_MAX_LEN) {
        mm_set_err(err_buf, err_cap, "path length %zu exceeds maximum %u",
                   len, (unsigned)TRIPI_CATALOG_PATH_MAX_LEN);
        return -1;
    }
    if (path[0] != '/') {
        mm_set_err(err_buf, err_cap, "path must be absolute (must start with '/')");
        return -1;
    }
    if (len == 1u) {
        mm_set_err(err_buf, err_cap, "path must not be bare root '/'");
        return -1;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)path[i];
        if (c == '\0') {
            mm_set_err(err_buf, err_cap, "embedded NUL byte not allowed in path");
            return -1;
        }
        if (c < 0x20u || c == 0x7Fu) {
            mm_set_err(err_buf, err_cap, "control character 0x%02x not allowed in path", (unsigned)c);
            return -1;
        }
    }
    /* Reject any '..' path traversal segment */
    size_t seg_start = 0;
    for (size_t i = 0; i <= len; i++) {
        if (i == len || path[i] == '/') {
            size_t seg_len = i - seg_start;
            if (seg_len == 2u && path[seg_start] == '.' && path[seg_start + 1u] == '.') {
                mm_set_err(err_buf, err_cap, "path traversal segment '..' not allowed in path");
                return -1;
            }
            seg_start = i + 1u;
        }
    }
    return 0;
}

static int mm_validate_template_name(const char *tmpl, size_t len, char *err_buf, size_t err_cap) {
    if (!tmpl || len == 0) {
        mm_set_err(err_buf, err_cap, "template name must not be empty");
        return -1;
    }
    if (len > TRIPI_CATALOG_TEMPLATE_MAX_LEN) {
        mm_set_err(err_buf, err_cap, "template name length %zu exceeds maximum %u",
                   len, (unsigned)TRIPI_CATALOG_TEMPLATE_MAX_LEN);
        return -1;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)tmpl[i];
        if (!mm_is_template_char(c)) {
            mm_set_err(err_buf, err_cap, "invalid character in template name (allowed: [A-Za-z0-9._-])");
            return -1;
        }
    }
    return 0;
}

int tripi_model_catalog_validate_cli_flags(const char *models_catalog_path,
                                           const char *legacy_model_path,
                                           char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    bool has_models = (models_catalog_path != NULL && models_catalog_path[0] != '\0');
    bool has_legacy = (legacy_model_path != NULL && legacy_model_path[0] != '\0');
    if (has_models && has_legacy) {
        mm_set_err(err_buf, err_cap,
                   "conflicting flags: --models and -m/--model cannot be specified together");
        return -1;
    }
    if (!has_models && !has_legacy) {
        mm_set_err(err_buf, err_cap,
                   "missing model configuration: specify either --models <catalog.json> or -m/--model <path>");
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Spec & Catalog Ownership / Move / Clone / Free
 * ============================================================================ */

static void mm_spec_apply_defaults(TriPiCatalogModelSpec *spec, bool is_legacy) {
    memset(spec, 0, sizeof(*spec));
    spec->role                   = TRIPI_MODEL_ROLE_CHAT;
    spec->device_policy          = TRIPI_DEV_POLICY_AUTO;
    spec->preload                = is_legacy ? true : false;
    spec->pinned                 = is_legacy ? true : false;
    spec->ttl_seconds            = is_legacy ? -1LL : TRIPI_CATALOG_DEFAULT_TTL_S;
    spec->n_threads              = 0;
    spec->prefill_threads        = 0;
    spec->decode_threads         = 0;
    spec->tmax                   = TRIPI_CATALOG_DEFAULT_TMAX;
    spec->kv_type                = -1;
    spec->kv_window              = 0;
    spec->kv_sinks               = 0;
    spec->gpu_head_frac          = 0.0f;
    spec->max_batch              = TRIPI_CATALOG_DEFAULT_MAX_BATCH;
    spec->max_queued             = TRIPI_CATALOG_DEFAULT_MAX_QUEUED;
    spec->max_queued_per_tenant  = TRIPI_CATALOG_DEFAULT_MAX_QUEUED_TENANT;
    spec->queue_timeout_ms       = 0;
    spec->default_max_tokens     = TRIPI_CATALOG_DEFAULT_MAX_TOKENS;
    spec->default_temperature    = 0.0f;
    spec->default_top_k          = TRIPI_CATALOG_DEFAULT_TOP_K;
    spec->default_top_p          = TRIPI_CATALOG_DEFAULT_TOP_P;
    spec->default_repeat_penalty = TRIPI_CATALOG_DEFAULT_REPEAT_PENALTY;
    spec->npu_policy             = TRIPI_POLICY_AUTO;
    spec->gpu_head_policy        = TRIPI_POLICY_OFF;
    spec->bounded_kv_policy      = TRIPI_POLICY_OFF;
}

void tripi_catalog_spec_init(TriPiCatalogModelSpec *spec) {
    if (!spec) return;
    mm_spec_apply_defaults(spec, false);
}

void tripi_catalog_spec_free(TriPiCatalogModelSpec *spec) {
    if (!spec) return;
    free(spec->id);
    if (spec->aliases) {
        for (size_t i = 0; i < spec->n_aliases; i++) {
            free(spec->aliases[i]);
        }
        free(spec->aliases);
    }
    free(spec->model_path);
    free(spec->drafter_path);
    free(spec->lora_path);
    free(spec->stream_path);
    free(spec->checkpoint_dir);
    free(spec->mmproj_path);
    free(spec->tnpu_path);
    free(spec->npu_cache_dir);
    free(spec->spv_dir);
    free(spec->template_name);
    memset(spec, 0, sizeof(*spec));
}

void tripi_catalog_spec_move(TriPiCatalogModelSpec *dst, TriPiCatalogModelSpec *src) {
    if (!dst || !src || dst == src) return;
    tripi_catalog_spec_free(dst);
    *dst = *src;
    memset(src, 0, sizeof(*src));
}

static int mm_dup_opt_str(char **dst, const char *src, char *err_buf, size_t err_cap) {
    *dst = NULL;
    if (!src) return 0;
    *dst = mm_strdup_owned(src);
    if (!*dst) {
        mm_set_err(err_buf, err_cap, "OOM duplicating catalog string");
        return -1;
    }
    return 0;
}

int tripi_catalog_spec_clone(TriPiCatalogModelSpec *dst, const TriPiCatalogModelSpec *src,
                             char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!dst || !src) {
        mm_set_err(err_buf, err_cap, "null argument to tripi_catalog_spec_clone");
        return -1;
    }
    if (dst == src) return 0;

    TriPiCatalogModelSpec tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp = *src;
    /* Clear all pointer fields in tmp so partial cleanup only frees new copies */
    tmp.id             = NULL;
    tmp.aliases        = NULL;
    tmp.n_aliases      = 0;
    tmp.model_path     = NULL;
    tmp.drafter_path   = NULL;
    tmp.lora_path      = NULL;
    tmp.stream_path    = NULL;
    tmp.checkpoint_dir = NULL;
    tmp.mmproj_path    = NULL;
    tmp.tnpu_path      = NULL;
    tmp.npu_cache_dir  = NULL;
    tmp.spv_dir        = NULL;
    tmp.template_name  = NULL;

    if (mm_dup_opt_str(&tmp.id, src->id, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.model_path, src->model_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.drafter_path, src->drafter_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.lora_path, src->lora_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.stream_path, src->stream_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.checkpoint_dir, src->checkpoint_dir, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.mmproj_path, src->mmproj_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.tnpu_path, src->tnpu_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.npu_cache_dir, src->npu_cache_dir, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.spv_dir, src->spv_dir, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&tmp.template_name, src->template_name, err_buf, err_cap) != 0) {
        tripi_catalog_spec_free(&tmp);
        return -1;
    }

    if (src->n_aliases > 0 && src->aliases) {
        tmp.aliases = (char **)calloc(src->n_aliases, sizeof(char *));
        if (!tmp.aliases) {
            tripi_catalog_spec_free(&tmp);
            mm_set_err(err_buf, err_cap, "OOM cloning model aliases");
            return -1;
        }
        for (size_t i = 0; i < src->n_aliases; i++) {
            if (mm_dup_opt_str(&tmp.aliases[i], src->aliases[i], err_buf, err_cap) != 0) {
                tmp.n_aliases = i;
                tripi_catalog_spec_free(&tmp);
                return -1;
            }
            tmp.n_aliases = i + 1u;
        }
    }

    tripi_catalog_spec_move(dst, &tmp);
    return 0;
}

void tripi_model_catalog_init(TriPiModelCatalog *cat) {
    if (!cat) return;
    memset(cat, 0, sizeof(*cat));
}

void tripi_model_catalog_free(TriPiModelCatalog *cat) {
    if (!cat) return;
    if (cat->models) {
        for (size_t i = 0; i < cat->n_models; i++) {
            tripi_catalog_spec_free(&cat->models[i]);
        }
        free(cat->models);
    }
    memset(cat, 0, sizeof(*cat));
}

void tripi_model_catalog_move(TriPiModelCatalog *dst, TriPiModelCatalog *src) {
    if (!dst || !src || dst == src) return;
    tripi_model_catalog_free(dst);
    *dst = *src;
    memset(src, 0, sizeof(*src));
}

int tripi_model_catalog_clone(TriPiModelCatalog *dst, const TriPiModelCatalog *src,
                              char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!dst || !src) {
        mm_set_err(err_buf, err_cap, "null argument to tripi_model_catalog_clone");
        return -1;
    }
    if (dst == src) return 0;

    TriPiModelCatalog tmp;
    tripi_model_catalog_init(&tmp);
    tmp.ram_budget_bytes = src->ram_budget_bytes;
    tmp.is_legacy_single = src->is_legacy_single;

    if (src->n_models > 0) {
        if (!src->models || src->n_models > TRIPI_CATALOG_MAX_MODELS) {
            mm_set_err(err_buf, err_cap, "invalid source catalog model count %zu", src->n_models);
            return -1;
        }
        tmp.models = (TriPiCatalogModelSpec *)calloc(src->n_models, sizeof(TriPiCatalogModelSpec));
        if (!tmp.models) {
            mm_set_err(err_buf, err_cap, "OOM cloning model catalog");
            return -1;
        }
        for (size_t i = 0; i < src->n_models; i++) {
            if (tripi_catalog_spec_clone(&tmp.models[i], &src->models[i], err_buf, err_cap) != 0) {
                tmp.n_models = i;
                tripi_model_catalog_free(&tmp);
                return -1;
            }
            tmp.n_models = i + 1u;
        }
    }

    tripi_model_catalog_move(dst, &tmp);
    return 0;
}

int tripi_model_catalog_find_index(const TriPiModelCatalog *cat,
                                   const char *id_or_alias,
                                   size_t *out_index) {
    if (!cat || !cat->models || !id_or_alias || !id_or_alias[0]) return -1;
    for (size_t i = 0; i < cat->n_models; i++) {
        const TriPiCatalogModelSpec *sp = &cat->models[i];
        if (sp->id && strcmp(sp->id, id_or_alias) == 0) {
            if (out_index) *out_index = i;
            return 0;
        }
        for (size_t a = 0; a < sp->n_aliases; a++) {
            if (sp->aliases[a] && strcmp(sp->aliases[a], id_or_alias) == 0) {
                if (out_index) *out_index = i;
                return 0;
            }
        }
    }
    return -1;
}

const TriPiCatalogModelSpec *tripi_model_catalog_find_by_id(const TriPiModelCatalog *cat,
                                                            const char *id_or_alias) {
    size_t idx = 0;
    if (tripi_model_catalog_find_index(cat, id_or_alias, &idx) != 0) return NULL;
    return &cat->models[idx];
}

/* ============================================================================
 * Shared Cross-Field Semantic Validation (Catalog JSON & Legacy Synthesis)
 * ============================================================================ */

static int mm_validate_and_finalize_spec(TriPiCatalogModelSpec *sp,
                                         bool has_explicit_npu,
                                         bool has_explicit_gpu,
                                         bool has_explicit_bkv,
                                         bool has_explicit_pinned,
                                         bool has_explicit_ttl,
                                         bool has_explicit_mq_tenant,
                                         char *err_buf, size_t err_cap) {
    if (!sp->id || tripi_model_id_validate(sp->id, strlen(sp->id), err_buf, err_cap) != 0) {
        return -1;
    }
    if (!sp->model_path ||
        tripi_model_path_validate(sp->model_path, strlen(sp->model_path), err_buf, err_cap) != 0) {
        return -1;
    }
    if (sp->resident_bytes == 0ULL) {
        mm_set_err(err_buf, err_cap, "model '%s': resident_bytes must be > 0", sp->id);
        return -1;
    }

    /* Validate optional paths and template */
    const struct { const char *name; const char *val; } opt_paths[] = {
        { "drafter_path",   sp->drafter_path },
        { "lora_path",      sp->lora_path },
        { "stream_path",    sp->stream_path },
        { "checkpoint_dir", sp->checkpoint_dir },
        { "mmproj_path",    sp->mmproj_path },
        { "tnpu_path",      sp->tnpu_path },
        { "npu_cache_dir",  sp->npu_cache_dir },
        { "spv_dir",        sp->spv_dir },
    };
    for (size_t i = 0; i < sizeof(opt_paths) / sizeof(opt_paths[0]); i++) {
        if (opt_paths[i].val) {
            char sub[192] = {0};
            if (tripi_model_path_validate(opt_paths[i].val, strlen(opt_paths[i].val),
                                          sub, sizeof(sub)) != 0) {
                mm_set_err(err_buf, err_cap, "model '%s': %s: %s", sp->id, opt_paths[i].name, sub);
                return -1;
            }
        }
    }
    if (sp->template_name) {
        char sub[192] = {0};
        if (mm_validate_template_name(sp->template_name, strlen(sp->template_name),
                                      sub, sizeof(sub)) != 0) {
            mm_set_err(err_buf, err_cap, "model '%s': template: %s", sp->id, sub);
            return -1;
        }
    }

    /* Reconcile pinned <-> ttl_seconds */
    if (sp->ttl_seconds < -1LL || sp->ttl_seconds > TRIPI_CATALOG_MAX_TTL_S) {
        mm_set_err(err_buf, err_cap, "model '%s': ttl_seconds %" PRId64 " out of range [-1, %" PRId64 "]",
                   sp->id, sp->ttl_seconds, (int64_t)TRIPI_CATALOG_MAX_TTL_S);
        return -1;
    }
    if (has_explicit_pinned && has_explicit_ttl) {
        if (sp->pinned && sp->ttl_seconds != -1LL) {
            mm_set_err(err_buf, err_cap,
                       "model '%s': contradictory pinned=true with ttl_seconds=%" PRId64 " (expected -1)",
                       sp->id, sp->ttl_seconds);
            return -1;
        }
        if (!sp->pinned && sp->ttl_seconds == -1LL) {
            mm_set_err(err_buf, err_cap,
                       "model '%s': contradictory pinned=false with ttl_seconds=-1", sp->id);
            return -1;
        }
    } else if (has_explicit_pinned && !has_explicit_ttl) {
        if (sp->pinned) sp->ttl_seconds = -1LL;
    } else if (!has_explicit_pinned && has_explicit_ttl) {
        sp->pinned = (sp->ttl_seconds == -1LL);
    }

    /* Validate integer/float ranges */
    if (sp->n_threads < 0 || sp->n_threads > TRIPI_CATALOG_MAX_THREADS) {
        mm_set_err(err_buf, err_cap, "model '%s': n_threads %d out of range [0, %d]",
                   sp->id, (int)sp->n_threads, TRIPI_CATALOG_MAX_THREADS);
        return -1;
    }
    if (sp->prefill_threads < 0 || sp->prefill_threads > TRIPI_CATALOG_MAX_THREADS) {
        mm_set_err(err_buf, err_cap, "model '%s': prefill_threads %d out of range [0, %d]",
                   sp->id, (int)sp->prefill_threads, TRIPI_CATALOG_MAX_THREADS);
        return -1;
    }
    if (sp->decode_threads < 0 || sp->decode_threads > TRIPI_CATALOG_MAX_THREADS) {
        mm_set_err(err_buf, err_cap, "model '%s': decode_threads %d out of range [0, %d]",
                   sp->id, (int)sp->decode_threads, TRIPI_CATALOG_MAX_THREADS);
        return -1;
    }
    if (sp->n_threads > 0) {
        if (sp->prefill_threads > sp->n_threads) {
            mm_set_err(err_buf, err_cap, "model '%s': prefill_threads (%d) exceeds n_threads (%d)",
                       sp->id, (int)sp->prefill_threads, (int)sp->n_threads);
            return -1;
        }
        if (sp->decode_threads > sp->n_threads) {
            mm_set_err(err_buf, err_cap, "model '%s': decode_threads (%d) exceeds n_threads (%d)",
                       sp->id, (int)sp->decode_threads, (int)sp->n_threads);
            return -1;
        }
    }
    if (sp->tmax < 1 || sp->tmax > TRIPI_CATALOG_MAX_TMAX) {
        mm_set_err(err_buf, err_cap, "model '%s': tmax %d out of range [1, %d]",
                   sp->id, (int)sp->tmax, TRIPI_CATALOG_MAX_TMAX);
        return -1;
    }
    if (sp->kv_type < -1 || sp->kv_type > 1) {
        mm_set_err(err_buf, err_cap, "model '%s': invalid kv_type %d", sp->id, (int)sp->kv_type);
        return -1;
    }
    if (sp->kv_window < 0 || sp->kv_window > TRIPI_CATALOG_MAX_TMAX) {
        mm_set_err(err_buf, err_cap, "model '%s': kv_window %d out of range [0, %d]",
                   sp->id, (int)sp->kv_window, TRIPI_CATALOG_MAX_TMAX);
        return -1;
    }
    if (sp->kv_sinks < 0 || sp->kv_sinks > TRIPI_CATALOG_MAX_KV_SINKS) {
        mm_set_err(err_buf, err_cap, "model '%s': kv_sinks %d out of range [0, %d]",
                   sp->id, (int)sp->kv_sinks, TRIPI_CATALOG_MAX_KV_SINKS);
        return -1;
    }
    if (sp->kv_sinks > 0 && sp->kv_window == 0) {
        mm_set_err(err_buf, err_cap, "model '%s': kv_sinks > 0 requires kv_window > 0", sp->id);
        return -1;
    }
    if (sp->kv_window > 0 && sp->kv_sinks >= sp->kv_window) {
        mm_set_err(err_buf, err_cap, "model '%s': kv_sinks (%d) must be strictly less than kv_window (%d)",
                   sp->id, (int)sp->kv_sinks, (int)sp->kv_window);
        return -1;
    }
    if (!isfinite(sp->gpu_head_frac) || sp->gpu_head_frac < 0.0f || sp->gpu_head_frac > 1.0f) {
        mm_set_err(err_buf, err_cap, "model '%s': gpu_head_frac must be finite in [0.0, 1.0]", sp->id);
        return -1;
    }
    if (sp->max_batch < 1 || sp->max_batch > TRIPI_CATALOG_MAX_BATCH) {
        mm_set_err(err_buf, err_cap, "model '%s': max_batch %d out of range [1, %d]",
                   sp->id, (int)sp->max_batch, TRIPI_CATALOG_MAX_BATCH);
        return -1;
    }
    if (sp->max_queued < 1 || sp->max_queued > TRIPI_CATALOG_MAX_QUEUED) {
        mm_set_err(err_buf, err_cap, "model '%s': max_queued %d out of range [1, %d]",
                   sp->id, (int)sp->max_queued, TRIPI_CATALOG_MAX_QUEUED);
        return -1;
    }
    if (!has_explicit_mq_tenant && sp->max_queued_per_tenant > sp->max_queued) {
        sp->max_queued_per_tenant = sp->max_queued;
    }
    if (sp->max_queued_per_tenant < 1 || sp->max_queued_per_tenant > TRIPI_CATALOG_MAX_QUEUED_TENANT) {
        mm_set_err(err_buf, err_cap, "model '%s': max_queued_per_tenant %d out of range [1, %d]",
                   sp->id, (int)sp->max_queued_per_tenant, TRIPI_CATALOG_MAX_QUEUED_TENANT);
        return -1;
    }
    if (sp->max_queued_per_tenant > sp->max_queued) {
        mm_set_err(err_buf, err_cap,
                   "model '%s': max_queued_per_tenant (%d) exceeds max_queued (%d)",
                   sp->id, (int)sp->max_queued_per_tenant, (int)sp->max_queued);
        return -1;
    }
    if (sp->queue_timeout_ms < 0 || sp->queue_timeout_ms > TRIPI_CATALOG_MAX_QUEUE_TIMEOUT_MS) {
        mm_set_err(err_buf, err_cap, "model '%s': queue_timeout_ms %d out of range [0, %d]",
                   sp->id, (int)sp->queue_timeout_ms, TRIPI_CATALOG_MAX_QUEUE_TIMEOUT_MS);
        return -1;
    }
    if (sp->default_max_tokens < 1 || sp->default_max_tokens > TRIPI_CATALOG_MAX_TMAX) {
        mm_set_err(err_buf, err_cap, "model '%s': default_max_tokens %d out of range [1, %d]",
                   sp->id, (int)sp->default_max_tokens, TRIPI_CATALOG_MAX_TMAX);
        return -1;
    }
    if (!isfinite(sp->default_temperature) || sp->default_temperature < 0.0f || sp->default_temperature > 100.0f) {
        mm_set_err(err_buf, err_cap, "model '%s': default_temperature must be finite in [0.0, 100.0]", sp->id);
        return -1;
    }
    if (sp->default_top_k < 0 || sp->default_top_k > TRIPI_CATALOG_MAX_TMAX) {
        mm_set_err(err_buf, err_cap, "model '%s': default_top_k %d out of range [0, %d]",
                   sp->id, (int)sp->default_top_k, TRIPI_CATALOG_MAX_TMAX);
        return -1;
    }
    if (!isfinite(sp->default_top_p) || sp->default_top_p <= 0.0f || sp->default_top_p > 1.0f) {
        mm_set_err(err_buf, err_cap, "model '%s': default_top_p must be finite in (0.0, 1.0]", sp->id);
        return -1;
    }
    if (!isfinite(sp->default_repeat_penalty) || sp->default_repeat_penalty < 1.0f || sp->default_repeat_penalty > 100.0f) {
        mm_set_err(err_buf, err_cap, "model '%s': default_repeat_penalty must be finite in [1.0, 100.0]", sp->id);
        return -1;
    }

    /* Validate TriPiPolicy enums */
    if (!tripi_policy_valid(sp->npu_policy) ||
        !tripi_policy_valid(sp->gpu_head_policy) ||
        !tripi_policy_valid(sp->bounded_kv_policy)) {
        mm_set_err(err_buf, err_cap, "model '%s': invalid TriPiPolicy value", sp->id);
        return -1;
    }

    /* Reconcile device_policy <-> npu_policy / gpu_head_policy / gpu_head_frac */
    switch (sp->device_policy) {
        case TRIPI_DEV_POLICY_CPU:
            if (has_explicit_npu && sp->npu_policy != TRIPI_POLICY_OFF) {
                mm_set_err(err_buf, err_cap,
                           "model '%s': device_policy='cpu' conflicts with npu_policy='%s'",
                           sp->id, tripi_model_policy_name(sp->npu_policy));
                return -1;
            }
            if ((has_explicit_gpu && sp->gpu_head_policy != TRIPI_POLICY_OFF) || sp->gpu_head_frac > 0.0f) {
                mm_set_err(err_buf, err_cap, "model '%s': device_policy='cpu' conflicts with GPU head offload", sp->id);
                return -1;
            }
            if (!has_explicit_npu) sp->npu_policy = TRIPI_POLICY_OFF;
            if (!has_explicit_gpu) sp->gpu_head_policy = TRIPI_POLICY_OFF;
            break;
        case TRIPI_DEV_POLICY_NPU:
            if (has_explicit_npu && sp->npu_policy == TRIPI_POLICY_OFF) {
                mm_set_err(err_buf, err_cap, "model '%s': device_policy='npu' conflicts with npu_policy='off'", sp->id);
                return -1;
            }
            if ((has_explicit_gpu && sp->gpu_head_policy != TRIPI_POLICY_OFF) || sp->gpu_head_frac > 0.0f) {
                mm_set_err(err_buf, err_cap, "model '%s': device_policy='npu' conflicts with GPU head offload", sp->id);
                return -1;
            }
            if (!has_explicit_npu) sp->npu_policy = TRIPI_POLICY_ON;
            if (!has_explicit_gpu) sp->gpu_head_policy = TRIPI_POLICY_OFF;
            break;
        case TRIPI_DEV_POLICY_GPU:
            if (has_explicit_npu && sp->npu_policy != TRIPI_POLICY_OFF) {
                mm_set_err(err_buf, err_cap,
                           "model '%s': device_policy='gpu' conflicts with npu_policy='%s'",
                           sp->id, tripi_model_policy_name(sp->npu_policy));
                return -1;
            }
            if (has_explicit_gpu && sp->gpu_head_policy == TRIPI_POLICY_OFF) {
                mm_set_err(err_buf, err_cap, "model '%s': device_policy='gpu' conflicts with gpu_head_policy='off'", sp->id);
                return -1;
            }
            if (!has_explicit_npu) sp->npu_policy = TRIPI_POLICY_OFF;
            if (!has_explicit_gpu) {
                sp->gpu_head_policy = (sp->gpu_head_frac > 0.0f) ? TRIPI_POLICY_ON : TRIPI_POLICY_AUTO;
            }
            break;
        case TRIPI_DEV_POLICY_ACCEL:
            if (!has_explicit_npu) sp->npu_policy = TRIPI_POLICY_AUTO;
            if (!has_explicit_gpu) {
                sp->gpu_head_policy = (sp->gpu_head_frac > 0.0f) ? TRIPI_POLICY_ON : TRIPI_POLICY_AUTO;
            }
            break;
        case TRIPI_DEV_POLICY_AUTO:
            if (!has_explicit_npu) sp->npu_policy = TRIPI_POLICY_AUTO;
            if (!has_explicit_gpu) {
                sp->gpu_head_policy = (sp->gpu_head_frac > 0.0f) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
            }
            break;
        default:
            mm_set_err(err_buf, err_cap, "model '%s': invalid device_policy %d", sp->id, (int)sp->device_policy);
            return -1;
    }

    if (sp->gpu_head_frac == 0.0f) sp->gpu_head_frac = 0.0f; /* normalize -0.0f */
    if (sp->default_temperature == 0.0f) sp->default_temperature = 0.0f;

    if (has_explicit_gpu && sp->gpu_head_policy == TRIPI_POLICY_OFF && sp->gpu_head_frac > 0.0f) {
        mm_set_err(err_buf, err_cap, "model '%s': gpu_head_policy='off' conflicts with positive gpu_head_frac", sp->id);
        return -1;
    }
    if (sp->kv_window > 0) {
        if (has_explicit_bkv && sp->bounded_kv_policy == TRIPI_POLICY_OFF) {
            mm_set_err(err_buf, err_cap, "model '%s': bounded_kv_policy='off' conflicts with kv_window > 0", sp->id);
            return -1;
        }
        if (!has_explicit_bkv) sp->bounded_kv_policy = TRIPI_POLICY_ON;
    }

    return 0;
}

/* ============================================================================
 * Strict JSON Catalog Parser (tripi_strict_cfg)
 * ============================================================================ */

#define MM_IDENT_MAX   (TRIPI_CATALOG_MAX_MODELS * (1u + TRIPI_CATALOG_MAX_ALIASES))
#define MM_IDENT_BUCKETS 2048u /* power of 2 > MM_IDENT_MAX * 1.9 */

typedef struct {
    TriPiModelCatalog *cat;
    const char        *idents[MM_IDENT_MAX];
    size_t             n_idents;
    uint16_t           slots[MM_IDENT_BUCKETS]; /* 1-based index into idents[] */
} CatalogParseCtx;

static int mm_register_unique_ident(CatalogParseCtx *pctx, const char *ident,
                                    const char *kind, char *err_buf, size_t err_cap) {
    if (!ident || !ident[0]) {
        mm_set_err(err_buf, err_cap, "empty model %s", kind);
        return -1;
    }
    if (pctx->n_idents >= MM_IDENT_MAX) {
        mm_set_err(err_buf, err_cap, "too many model IDs and aliases across catalog");
        return -1;
    }
    size_t len = strlen(ident);
    size_t mask = MM_IDENT_BUCKETS - 1u;
    size_t sl = (size_t)mm_fnv1a(ident, len) & mask;
    while (pctx->slots[sl] != 0u) {
        const char *existing = pctx->idents[pctx->slots[sl] - 1u];
        if (strcmp(existing, ident) == 0) {
            mm_set_err(err_buf, err_cap, "duplicate/colliding model %s '%s'", kind, ident);
            return -1;
        }
        sl = (sl + 1u) & mask;
    }
    pctx->idents[pctx->n_idents] = ident;
    pctx->slots[sl] = (uint16_t)(pctx->n_idents + 1u);
    pctx->n_idents++;
    return 0;
}

typedef struct {
    TriPiCatalogModelSpec *spec;
    CatalogParseCtx       *pctx;
} AliasParseCtx;

static int mm_parse_alias_elem(size_t idx, const TriPiJson *elem, void *ctx,
                               char *err_buf, size_t err_cap) {
    AliasParseCtx *actx = (AliasParseCtx *)ctx;
    const char *s = NULL;
    size_t slen = 0;
    char sub[192] = {0};
    if (tripi_strict_cfg_as_str(elem, 1u, TRIPI_CATALOG_ID_MAX_LEN, &s, &slen, sub, sizeof(sub)) != 0) {
        mm_set_err(err_buf, err_cap, "aliases[%zu]: %s", idx, sub);
        return -1;
    }
    if (tripi_model_id_validate(s, slen, sub, sizeof(sub)) != 0) {
        mm_set_err(err_buf, err_cap, "aliases[%zu]: %s", idx, sub);
        return -1;
    }
    char *owned = mm_strndup_owned(s, slen);
    if (!owned) {
        mm_set_err(err_buf, err_cap, "OOM copying alias[%zu]", idx);
        return -1;
    }
    actx->spec->aliases[actx->spec->n_aliases++] = owned;
    return 0;
}

static int mm_parse_aliases_field(const char *key, const TriPiJson *val, void *ctx,
                                  char *err_buf, size_t err_cap) {
    (void)key;
    AliasParseCtx *actx = (AliasParseCtx *)ctx;
    if (!val || val->type == TRIPI_JSON_NULL) return 0;
    if (val->type != TRIPI_JSON_ARRAY) {
        mm_set_err(err_buf, err_cap, "key 'aliases': expected array");
        return -1;
    }
    size_t n = val->v.arr.len;
    if (n > TRIPI_CATALOG_MAX_ALIASES) {
        mm_set_err(err_buf, err_cap, "key 'aliases': length %zu exceeds maximum %u",
                   n, (unsigned)TRIPI_CATALOG_MAX_ALIASES);
        return -1;
    }
    if (n == 0) return 0;
    actx->spec->aliases = (char **)calloc(n, sizeof(char *));
    if (!actx->spec->aliases) {
        mm_set_err(err_buf, err_cap, "OOM allocating aliases array");
        return -1;
    }
    return tripi_strict_cfg_validate_array(val, 0u, TRIPI_CATALOG_MAX_ALIASES,
                                           mm_parse_alias_elem, actx, err_buf, err_cap);
}

static int mm_parse_model_elem(size_t idx, const TriPiJson *elem, void *ctx,
                               char *err_buf, size_t err_cap) {
    CatalogParseCtx *pctx = (CatalogParseCtx *)ctx;
    if (!elem || elem->type != TRIPI_JSON_OBJECT) {
        mm_set_err(err_buf, err_cap, "models[%zu]: expected JSON object", idx);
        return -1;
    }
    if (idx >= TRIPI_CATALOG_MAX_MODELS) {
        mm_set_err(err_buf, err_cap, "catalog exceeds maximum of %u models",
                   (unsigned)TRIPI_CATALOG_MAX_MODELS);
        return -1;
    }

    TriPiCatalogModelSpec *sp = &pctx->cat->models[idx];
    mm_spec_apply_defaults(sp, false);

    /* Temporary borrowed pointers / raw scalars populated by tripi_strict_cfg_validate_object */
    const char *raw_id             = NULL;
    const char *raw_model_path     = NULL;
    const char *raw_gguf_path      = NULL;
    const char *raw_drafter_path   = NULL;
    const char *raw_lora_path      = NULL;
    const char *raw_stream_path    = NULL;
    const char *raw_checkpoint_dir = NULL;
    const char *raw_mmproj_path    = NULL;
    const char *raw_tnpu_path      = NULL;
    const char *raw_npu_cache_dir  = NULL;
    const char *raw_spv_dir        = NULL;
    const char *raw_role           = NULL;
    const char *raw_template       = NULL;
    const char *raw_dev_policy     = NULL;
    const char *raw_kv_type        = NULL;
    const char *raw_npu_policy     = NULL;
    const char *raw_gpu_policy     = NULL;
    const char *raw_bkv_policy     = NULL;

    uint64_t raw_resident_bytes    = 0;
    bool     raw_preload           = false;
    bool     raw_pinned            = false;
    int64_t  raw_ttl               = TRIPI_CATALOG_DEFAULT_TTL_S;
    int64_t  raw_n_threads         = 0;
    int64_t  raw_prefill_threads   = 0;
    int64_t  raw_decode_threads    = 0;
    int64_t  raw_tmax              = TRIPI_CATALOG_DEFAULT_TMAX;
    int64_t  raw_kv_window         = 0;
    int64_t  raw_kv_sinks          = 0;
    double   raw_gpu_head_frac     = 0.0;
    int64_t  raw_max_batch         = TRIPI_CATALOG_DEFAULT_MAX_BATCH;
    int64_t  raw_max_queued        = TRIPI_CATALOG_DEFAULT_MAX_QUEUED;
    int64_t  raw_max_queued_tenant = TRIPI_CATALOG_DEFAULT_MAX_QUEUED_TENANT;
    int64_t  raw_queue_timeout_ms  = 0;
    int64_t  raw_default_max_tok   = TRIPI_CATALOG_DEFAULT_MAX_TOKENS;
    double   raw_default_temp      = 0.0;
    int64_t  raw_default_top_k     = TRIPI_CATALOG_DEFAULT_TOP_K;
    double   raw_default_top_p     = (double)TRIPI_CATALOG_DEFAULT_TOP_P;
    double   raw_default_rep_pen   = (double)TRIPI_CATALOG_DEFAULT_REPEAT_PENALTY;

    bool saw_model_path = false, saw_gguf_path = false;
    bool saw_role = false, saw_dev_policy = false, saw_preload = false;
    bool saw_pinned = false, saw_ttl = false;
    bool saw_n_threads = false, saw_prefill_threads = false, saw_decode_threads = false;
    bool saw_tmax = false, saw_kv_type = false;
    bool saw_kv_window = false, saw_kv_sinks = false, saw_gpu_frac = false;
    bool saw_max_batch = false, saw_max_queued = false, saw_mq_tenant = false;
    bool saw_q_timeout = false, saw_max_tok = false, saw_temp = false;
    bool saw_top_k = false, saw_top_p = false, saw_rep_pen = false;
    bool saw_npu_pol = false, saw_gpu_pol = false, saw_bkv_pol = false;

    AliasParseCtx actx = { .spec = sp, .pctx = pctx };

    const TriPiCfgField fields[] = {
        TRIPI_CFG_STR("id", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_id, NULL, 1u, TRIPI_CATALOG_ID_MAX_LEN),
        TRIPI_CFG_ARR("aliases", TRIPI_CFG_FLAG_NULLABLE,
                      NULL, NULL, TRIPI_CATALOG_MAX_ALIASES, mm_parse_aliases_field),
        TRIPI_CFG_STR("model_path", TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_model_path, &saw_model_path, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("gguf_path", TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_gguf_path, &saw_gguf_path, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("drafter_path", TRIPI_CFG_FLAG_NULLABLE | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_drafter_path, NULL, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("lora_path", TRIPI_CFG_FLAG_NULLABLE | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_lora_path, NULL, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("stream_path", TRIPI_CFG_FLAG_NULLABLE | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_stream_path, NULL, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("checkpoint_dir", TRIPI_CFG_FLAG_NULLABLE | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_checkpoint_dir, NULL, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("mmproj_path", TRIPI_CFG_FLAG_NULLABLE | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_mmproj_path, NULL, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("tnpu_path", TRIPI_CFG_FLAG_NULLABLE | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_tnpu_path, NULL, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("npu_cache_dir", TRIPI_CFG_FLAG_NULLABLE | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_npu_cache_dir, NULL, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("spv_dir", TRIPI_CFG_FLAG_NULLABLE | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_spv_dir, NULL, 2u, TRIPI_CATALOG_PATH_MAX_LEN),
        TRIPI_CFG_STR("role", TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_role, &saw_role, 1u, 32u),
        TRIPI_CFG_STR("template", TRIPI_CFG_FLAG_NULLABLE | TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_template, NULL, 1u, TRIPI_CATALOG_TEMPLATE_MAX_LEN),
        TRIPI_CFG_U64("resident_bytes", TRIPI_CFG_FLAG_REQUIRED,
                      &raw_resident_bytes, NULL, 1ULL, UINT64_MAX),
        TRIPI_CFG_BOOL("preload", 0u, &raw_preload, &saw_preload),
        TRIPI_CFG_BOOL("pinned",  0u, &raw_pinned,  &saw_pinned),
        TRIPI_CFG_STR("device_policy", TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_dev_policy, &saw_dev_policy, 1u, 16u),
        TRIPI_CFG_I64("ttl_seconds", 0u, &raw_ttl, &saw_ttl, -1LL, TRIPI_CATALOG_MAX_TTL_S),
        TRIPI_CFG_I64("n_threads", 0u, &raw_n_threads, &saw_n_threads, 0LL, TRIPI_CATALOG_MAX_THREADS),
        TRIPI_CFG_I64("prefill_threads", 0u, &raw_prefill_threads, &saw_prefill_threads, 1LL, TRIPI_CATALOG_MAX_THREADS),
        TRIPI_CFG_I64("decode_threads", 0u, &raw_decode_threads, &saw_decode_threads, 1LL, TRIPI_CATALOG_MAX_THREADS),
        TRIPI_CFG_I64("tmax", 0u, &raw_tmax, &saw_tmax, 1LL, TRIPI_CATALOG_MAX_TMAX),
        TRIPI_CFG_STR("kv_type", TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_kv_type, &saw_kv_type, 1u, 16u),
        TRIPI_CFG_I64("kv_window", 0u, &raw_kv_window, &saw_kv_window, 0LL, TRIPI_CATALOG_MAX_TMAX),
        TRIPI_CFG_I64("kv_sinks", 0u, &raw_kv_sinks, &saw_kv_sinks, 0LL, TRIPI_CATALOG_MAX_KV_SINKS),
        TRIPI_CFG_F64("gpu_head_frac", 0u, &raw_gpu_head_frac, &saw_gpu_frac, 0.0, 1.0),
        TRIPI_CFG_I64("max_batch", 0u, &raw_max_batch, &saw_max_batch, 1LL, TRIPI_CATALOG_MAX_BATCH),
        TRIPI_CFG_I64("max_queued", 0u, &raw_max_queued, &saw_max_queued, 1LL, TRIPI_CATALOG_MAX_QUEUED),
        TRIPI_CFG_I64("max_queued_per_tenant", 0u, &raw_max_queued_tenant, &saw_mq_tenant,
                      1LL, TRIPI_CATALOG_MAX_QUEUED_TENANT),
        TRIPI_CFG_I64("queue_timeout_ms", 0u, &raw_queue_timeout_ms, &saw_q_timeout,
                      0LL, TRIPI_CATALOG_MAX_QUEUE_TIMEOUT_MS),
        TRIPI_CFG_I64("default_max_tokens", 0u, &raw_default_max_tok, &saw_max_tok,
                      1LL, TRIPI_CATALOG_MAX_TMAX),
        TRIPI_CFG_F64("default_temperature", 0u, &raw_default_temp, &saw_temp, 0.0, 100.0),
        TRIPI_CFG_I64("default_top_k", 0u, &raw_default_top_k, &saw_top_k,
                      0LL, TRIPI_CATALOG_MAX_TMAX),
        TRIPI_CFG_F64("default_top_p", 0u, &raw_default_top_p, &saw_top_p, 0.0, 1.0),
        TRIPI_CFG_F64("default_repeat_penalty", 0u, &raw_default_rep_pen, &saw_rep_pen, 1.0, 100.0),
        TRIPI_CFG_STR("npu_policy", TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_npu_policy, &saw_npu_pol, 1u, 16u),
        TRIPI_CFG_STR("gpu_head_policy", TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_gpu_policy, &saw_gpu_pol, 1u, 16u),
        TRIPI_CFG_STR("bounded_kv_policy", TRIPI_CFG_FLAG_NONEMPTY,
                      &raw_bkv_policy, &saw_bkv_pol, 1u, 16u),
    };

    char sub[256] = {0};
    if (tripi_strict_cfg_validate_object(elem, fields, sizeof(fields) / sizeof(fields[0]),
                                         &actx, sub, sizeof(sub)) != 0) {
        mm_set_err(err_buf, err_cap, "models[%zu]: %s", idx, sub);
        return -1;
    }

    /* Require exactly one of model_path or gguf_path */
    if (!saw_model_path && !saw_gguf_path) {
        mm_set_err(err_buf, err_cap, "models[%zu]: missing required key 'model_path' (or 'gguf_path')", idx);
        return -1;
    }
    if (saw_model_path && saw_gguf_path) {
        mm_set_err(err_buf, err_cap,
                   "models[%zu]: conflicting keys 'model_path' and 'gguf_path' cannot both be specified", idx);
        return -1;
    }
    const char *primary_path = saw_model_path ? raw_model_path : raw_gguf_path;

    /* Parse string enums strictly */
    if (saw_role) {
        if (tripi_model_role_parse(raw_role, &sp->role) != 0) {
            mm_set_err(err_buf, err_cap, "models[%zu]: unknown role '%s'", idx, raw_role);
            return -1;
        }
        sp->explicit_mask |= TRIPI_SPEC_EXP_ROLE;
    }
    if (saw_dev_policy) {
        if (tripi_device_policy_parse(raw_dev_policy, &sp->device_policy) != 0) {
            mm_set_err(err_buf, err_cap, "models[%zu]: unknown device_policy '%s'", idx, raw_dev_policy);
            return -1;
        }
        sp->explicit_mask |= TRIPI_SPEC_EXP_DEVICE_POLICY;
    }
    if (saw_kv_type) {
        if      (strcmp(raw_kv_type, "auto") == 0) sp->kv_type = -1;
        else if (strcmp(raw_kv_type, "f16") == 0)  sp->kv_type = 0;
        else if (strcmp(raw_kv_type, "q8_0") == 0) sp->kv_type = 1;
        else {
            mm_set_err(err_buf, err_cap, "models[%zu]: unknown kv_type '%s' (expected auto, f16, or q8_0)",
                       idx, raw_kv_type);
            return -1;
        }
        sp->explicit_mask |= TRIPI_SPEC_EXP_KV_TYPE;
    }
    if (saw_npu_pol) {
        if (tripi_model_policy_parse(raw_npu_policy, false, &sp->npu_policy) != 0) {
            mm_set_err(err_buf, err_cap, "models[%zu]: invalid npu_policy '%s'", idx, raw_npu_policy);
            return -1;
        }
        sp->explicit_mask |= TRIPI_SPEC_EXP_NPU_POLICY;
    }
    if (saw_gpu_pol) {
        if (tripi_model_policy_parse(raw_gpu_policy, false, &sp->gpu_head_policy) != 0) {
            mm_set_err(err_buf, err_cap, "models[%zu]: invalid gpu_head_policy '%s'", idx, raw_gpu_policy);
            return -1;
        }
        sp->explicit_mask |= TRIPI_SPEC_EXP_GPU_HEAD_POLICY;
    }
    if (saw_bkv_pol) {
        if (tripi_model_policy_parse(raw_bkv_policy, true, &sp->bounded_kv_policy) != 0) {
            mm_set_err(err_buf, err_cap, "models[%zu]: invalid bounded_kv_policy '%s'", idx, raw_bkv_policy);
            return -1;
        }
        sp->explicit_mask |= TRIPI_SPEC_EXP_BOUNDED_KV_POLICY;
    }

    /* Check float narrow bounds (guarding against double->float subnormal underflow on top_p) */
    if (saw_top_p && (raw_default_top_p <= 0.0 || (float)raw_default_top_p <= 0.0f || (float)raw_default_top_p > 1.0f)) {
        mm_set_err(err_buf, err_cap, "models[%zu]: default_top_p must be in (0.0, 1.0]", idx);
        return -1;
    }

    /* Copy all scalar fields & explicit bitmask */
    sp->resident_bytes         = raw_resident_bytes;
    sp->preload                = raw_preload;
    sp->pinned                 = raw_pinned;
    sp->ttl_seconds            = raw_ttl;
    sp->n_threads              = (int32_t)raw_n_threads;
    sp->prefill_threads        = saw_prefill_threads ? (int32_t)raw_prefill_threads : 0;
    sp->decode_threads         = saw_decode_threads  ? (int32_t)raw_decode_threads  : 0;
    sp->tmax                   = (int32_t)raw_tmax;
    sp->kv_window              = (int32_t)raw_kv_window;
    sp->kv_sinks               = (int32_t)raw_kv_sinks;
    sp->gpu_head_frac          = (float)raw_gpu_head_frac;
    sp->max_batch              = (int32_t)raw_max_batch;
    sp->max_queued             = (int32_t)raw_max_queued;
    sp->max_queued_per_tenant  = (int32_t)raw_max_queued_tenant;
    sp->queue_timeout_ms       = (int32_t)raw_queue_timeout_ms;
    sp->default_max_tokens     = (int32_t)raw_default_max_tok;
    sp->default_temperature    = (float)raw_default_temp;
    sp->default_top_k          = (int32_t)raw_default_top_k;
    sp->default_top_p          = (float)raw_default_top_p;
    sp->default_repeat_penalty = (float)raw_default_rep_pen;

    if (saw_preload)   sp->explicit_mask |= TRIPI_SPEC_EXP_PRELOAD;
    if (saw_pinned)    sp->explicit_mask |= TRIPI_SPEC_EXP_PINNED;
    if (saw_ttl)       sp->explicit_mask |= TRIPI_SPEC_EXP_TTL;
    if (saw_n_threads)       sp->explicit_mask |= TRIPI_SPEC_EXP_N_THREADS;
    if (saw_prefill_threads) sp->explicit_mask |= TRIPI_SPEC_EXP_PREFILL_THREADS;
    if (saw_decode_threads)  sp->explicit_mask |= TRIPI_SPEC_EXP_DECODE_THREADS;
    if (saw_tmax)            sp->explicit_mask |= TRIPI_SPEC_EXP_TMAX;
    if (saw_kv_window) sp->explicit_mask |= TRIPI_SPEC_EXP_KV_WINDOW;
    if (saw_kv_sinks)  sp->explicit_mask |= TRIPI_SPEC_EXP_KV_SINKS;
    if (saw_gpu_frac)  sp->explicit_mask |= TRIPI_SPEC_EXP_GPU_HEAD_FRAC;
    if (saw_max_batch) sp->explicit_mask |= TRIPI_SPEC_EXP_MAX_BATCH;
    if (saw_max_queued)sp->explicit_mask |= TRIPI_SPEC_EXP_MAX_QUEUED;
    if (saw_mq_tenant) sp->explicit_mask |= TRIPI_SPEC_EXP_MAX_QUEUED_TENANT;
    if (saw_q_timeout) sp->explicit_mask |= TRIPI_SPEC_EXP_QUEUE_TIMEOUT_MS;
    if (saw_max_tok)   sp->explicit_mask |= TRIPI_SPEC_EXP_DEFAULT_MAX_TOKENS;
    if (saw_temp)      sp->explicit_mask |= TRIPI_SPEC_EXP_DEFAULT_TEMP;
    if (saw_top_k)     sp->explicit_mask |= TRIPI_SPEC_EXP_DEFAULT_TOP_K;
    if (saw_top_p)     sp->explicit_mask |= TRIPI_SPEC_EXP_DEFAULT_TOP_P;
    if (saw_rep_pen)   sp->explicit_mask |= TRIPI_SPEC_EXP_DEFAULT_REP_PEN;

    /* Take independent heap ownership of EVERY string so zero pointers borrow from TriPiJson */
    if (mm_dup_opt_str(&sp->id, raw_id, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->model_path, primary_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->drafter_path, raw_drafter_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->lora_path, raw_lora_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->stream_path, raw_stream_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->checkpoint_dir, raw_checkpoint_dir, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->mmproj_path, raw_mmproj_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->tnpu_path, raw_tnpu_path, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->npu_cache_dir, raw_npu_cache_dir, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->spv_dir, raw_spv_dir, err_buf, err_cap) != 0 ||
        mm_dup_opt_str(&sp->template_name, raw_template, err_buf, err_cap) != 0) {
        return -1;
    }

    /* Semantic & cross-field validation */
    if (mm_validate_and_finalize_spec(sp, saw_npu_pol, saw_gpu_pol, saw_bkv_pol,
                                      saw_pinned, saw_ttl, saw_mq_tenant,
                                      err_buf, err_cap) != 0) {
        return -1;
    }

    /* Enforce global uniqueness across ALL model IDs and ALL aliases */
    if (mm_register_unique_ident(pctx, sp->id, "id", err_buf, err_cap) != 0) {
        return -1;
    }
    for (size_t a = 0; a < sp->n_aliases; a++) {
        if (mm_register_unique_ident(pctx, sp->aliases[a], "alias", err_buf, err_cap) != 0) {
            return -1;
        }
    }

    return 0;
}

static int mm_parse_models_field(const char *key, const TriPiJson *val, void *ctx,
                                 char *err_buf, size_t err_cap) {
    (void)key;
    CatalogParseCtx *pctx = (CatalogParseCtx *)ctx;
    if (!val || val->type != TRIPI_JSON_ARRAY) {
        mm_set_err(err_buf, err_cap, "key 'models': expected array");
        return -1;
    }
    size_t n = val->v.arr.len;
    if (n == 0) {
        mm_set_err(err_buf, err_cap, "key 'models': catalog must contain at least 1 model");
        return -1;
    }
    if (n > TRIPI_CATALOG_MAX_MODELS) {
        mm_set_err(err_buf, err_cap, "key 'models': model count %zu exceeds maximum %u",
                   n, (unsigned)TRIPI_CATALOG_MAX_MODELS);
        return -1;
    }
    pctx->cat->models = (TriPiCatalogModelSpec *)calloc(n, sizeof(TriPiCatalogModelSpec));
    if (!pctx->cat->models) {
        mm_set_err(err_buf, err_cap, "OOM allocating %zu model specs", n);
        return -1;
    }
    pctx->cat->n_models = n;
    return tripi_strict_cfg_validate_array(val, 1u, TRIPI_CATALOG_MAX_MODELS,
                                           mm_parse_model_elem, pctx, err_buf, err_cap);
}

static int mm_parse_root_tree(const TriPiJson *root, TriPiModelCatalog *out,
                              char *err_buf, size_t err_cap) {
    if (!root || !out) {
        mm_set_err(err_buf, err_cap, "null argument parsing model catalog");
        return -1;
    }
    if (root->type != TRIPI_JSON_OBJECT) {
        mm_set_err(err_buf, err_cap, "model catalog root must be a JSON object");
        return -1;
    }

    TriPiModelCatalog tmp;
    tripi_model_catalog_init(&tmp);

    CatalogParseCtx *pctx = (CatalogParseCtx *)calloc(1, sizeof(CatalogParseCtx));
    if (!pctx) {
        mm_set_err(err_buf, err_cap, "OOM allocating catalog parse context");
        return -1;
    }
    pctx->cat = &tmp;

    const TriPiCfgField top_fields[] = {
        TRIPI_CFG_U64("ram_budget_bytes", TRIPI_CFG_FLAG_REQUIRED,
                      &tmp.ram_budget_bytes, NULL, 1ULL, UINT64_MAX),
        TRIPI_CFG_ARR("models", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY,
                      NULL, NULL, TRIPI_CATALOG_MAX_MODELS, mm_parse_models_field),
    };

    int rc = tripi_strict_cfg_validate_object(root, top_fields, sizeof(top_fields) / sizeof(top_fields[0]),
                                              pctx, err_buf, err_cap);
    free(pctx);
    if (rc != 0) {
        tripi_model_catalog_free(&tmp);
        return -1;
    }

    tripi_model_catalog_move(out, &tmp);
    return 0;
}

int tripi_model_catalog_parse_json(const char *src, size_t len,
                                   TriPiModelCatalog *out,
                                   char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!out) {
        mm_set_err(err_buf, err_cap, "null output catalog pointer");
        return -1;
    }
    TriPiJson *root = tripi_strict_cfg_parse(src, len, TRIPI_CATALOG_MAX_BYTES, err_buf, err_cap);
    if (!root) return -1;

    int rc = mm_parse_root_tree(root, out, err_buf, err_cap);
    tripi_json_free(root);
    return rc;
}

int tripi_model_catalog_parse_file(const char *path,
                                   TriPiModelCatalog *out,
                                   char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!out) {
        mm_set_err(err_buf, err_cap, "null output catalog pointer");
        return -1;
    }
    TriPiJson *root = tripi_strict_cfg_parse_file(path, TRIPI_CATALOG_MAX_BYTES, err_buf, err_cap);
    if (!root) return -1;

    int rc = mm_parse_root_tree(root, out, err_buf, err_cap);
    tripi_json_free(root);
    return rc;
}

/* ============================================================================
 * Legacy Single-Model Catalog Synthesis (-m <path> + --alias <id> + defaults)
 * ============================================================================ */

void tripi_legacy_model_opts_default(TriPiLegacyModelOpts *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->role                   = TRIPI_MODEL_ROLE_CHAT;
    opts->device_policy          = TRIPI_DEV_POLICY_AUTO;
    opts->n_threads              = 0;
    opts->prefill_threads        = 0;
    opts->decode_threads         = 0;
    opts->tmax                   = TRIPI_CATALOG_DEFAULT_TMAX;
    opts->kv_type                = -1;
    opts->kv_window              = 0;
    opts->kv_sinks               = 0;
    opts->gpu_head_frac          = 0.0f;
    opts->max_batch              = TRIPI_CATALOG_DEFAULT_MAX_BATCH;
    opts->max_queued             = TRIPI_CATALOG_DEFAULT_MAX_QUEUED;
    opts->max_queued_per_tenant  = TRIPI_CATALOG_DEFAULT_MAX_QUEUED_TENANT;
    opts->queue_timeout_ms       = 0;
    opts->default_max_tokens     = TRIPI_CATALOG_DEFAULT_MAX_TOKENS;
    opts->default_temperature    = 0.0f;
    opts->default_top_k          = TRIPI_CATALOG_DEFAULT_TOP_K;
    opts->default_top_p          = TRIPI_CATALOG_DEFAULT_TOP_P;
    opts->default_repeat_penalty = TRIPI_CATALOG_DEFAULT_REPEAT_PENALTY;
    opts->npu_policy             = TRIPI_POLICY_AUTO;
    opts->gpu_head_policy        = TRIPI_POLICY_OFF;
    opts->bounded_kv_policy      = TRIPI_POLICY_OFF;
}

static int mm_derive_legacy_id(const char *model_path, const char *alias,
                               char **out_id, char *err_buf, size_t err_cap) {
    if (alias && alias[0]) {
        size_t alen = strlen(alias);
        if (tripi_model_id_validate(alias, alen, err_buf, err_cap) != 0) return -1;
        *out_id = mm_strndup_owned(alias, alen);
        if (!*out_id) {
            mm_set_err(err_buf, err_cap, "OOM copying legacy model alias");
            return -1;
        }
        return 0;
    }

    /* Derive ID from basename of model_path (stripping trailing slashes) */
    size_t plen = strlen(model_path);
    while (plen > 1u && model_path[plen - 1u] == '/') plen--;
    const char *base = model_path;
    for (size_t i = plen; i > 0; i--) {
        if (model_path[i - 1u] == '/') {
            base = model_path + i;
            break;
        }
    }
    size_t blen = (size_t)((model_path + plen) - base);
    if (tripi_model_id_validate(base, blen, err_buf, err_cap) != 0) {
        return -1;
    }
    *out_id = mm_strndup_owned(base, blen);
    if (!*out_id) {
        mm_set_err(err_buf, err_cap, "OOM copying derived legacy model ID");
        return -1;
    }
    return 0;
}

int tripi_model_catalog_synth_legacy(const TriPiLegacyModelOpts *opts,
                                     TriPiModelCatalog *out,
                                     char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!opts || !out) {
        mm_set_err(err_buf, err_cap, "null argument to tripi_model_catalog_synth_legacy");
        return -1;
    }
    if (!opts->model_path || !opts->model_path[0]) {
        mm_set_err(err_buf, err_cap, "legacy model_path is required");
        return -1;
    }
    if (tripi_model_path_validate(opts->model_path, strlen(opts->model_path), err_buf, err_cap) != 0) {
        return -1;
    }

    TriPiModelCatalog tmp;
    tripi_model_catalog_init(&tmp);
    tmp.is_legacy_single = true;
    tmp.models = (TriPiCatalogModelSpec *)calloc(1u, sizeof(TriPiCatalogModelSpec));
    if (!tmp.models) {
        mm_set_err(err_buf, err_cap, "OOM allocating legacy catalog entry");
        return -1;
    }
    tmp.n_models = 1u;

    TriPiCatalogModelSpec *sp = &tmp.models[0];
    mm_spec_apply_defaults(sp, true);

    if (mm_derive_legacy_id(opts->model_path, opts->alias, &sp->id, err_buf, err_cap) != 0) {
        tripi_model_catalog_free(&tmp);
        return -1;
    }

    /* Own primary and optional auxiliary strings (treat empty optional strings as invalid) */
    const struct { const char *name; const char *in; char **dst; } paths[] = {
        { "model_path",     opts->model_path,     &sp->model_path },
        { "drafter_path",   opts->drafter_path,   &sp->drafter_path },
        { "lora_path",      opts->lora_path,      &sp->lora_path },
        { "stream_path",    opts->stream_path,    &sp->stream_path },
        { "checkpoint_dir", opts->checkpoint_dir, &sp->checkpoint_dir },
        { "mmproj_path",    opts->mmproj_path,    &sp->mmproj_path },
        { "tnpu_path",      opts->tnpu_path,      &sp->tnpu_path },
        { "npu_cache_dir",  opts->npu_cache_dir,  &sp->npu_cache_dir },
        { "spv_dir",        opts->spv_dir,        &sp->spv_dir },
    };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
        if (paths[i].in != NULL) {
            if (paths[i].in[0] == '\0') {
                mm_set_err(err_buf, err_cap, "legacy %s must not be empty string", paths[i].name);
                tripi_model_catalog_free(&tmp);
                return -1;
            }
            if (mm_dup_opt_str(paths[i].dst, paths[i].in, err_buf, err_cap) != 0) {
                tripi_model_catalog_free(&tmp);
                return -1;
            }
        }
    }
    if (opts->template_name != NULL) {
        if (opts->template_name[0] == '\0') {
            mm_set_err(err_buf, err_cap, "legacy template_name must not be empty string");
            tripi_model_catalog_free(&tmp);
            return -1;
        }
        if (mm_dup_opt_str(&sp->template_name, opts->template_name, err_buf, err_cap) != 0) {
            tripi_model_catalog_free(&tmp);
            return -1;
        }
    }

    /* Validate role & device_policy enum ranges */
    if (strcmp(tripi_model_role_name(opts->role), "unknown") == 0) {
        mm_set_err(err_buf, err_cap, "invalid legacy model role %d", (int)opts->role);
        tripi_model_catalog_free(&tmp);
        return -1;
    }
    if (strcmp(tripi_device_policy_name(opts->device_policy), "unknown") == 0) {
        mm_set_err(err_buf, err_cap, "invalid legacy device_policy %d", (int)opts->device_policy);
        tripi_model_catalog_free(&tmp);
        return -1;
    }

    sp->role          = opts->role;
    sp->device_policy = opts->device_policy;
    sp->preload       = true;
    sp->pinned        = true;
    sp->ttl_seconds   = -1LL;

    /* Resolve resident_bytes: explicit > stat(regular file) > safe fallback */
    uint64_t rbytes = opts->resident_bytes;
    if (rbytes == 0ULL) {
        struct stat st;
        if (stat(opts->model_path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
            rbytes = (uint64_t)st.st_size;
        } else {
            rbytes = TRIPI_CATALOG_LEGACY_FALLBACK_BYTES;
        }
    }
    sp->resident_bytes = rbytes;
    tmp.ram_budget_bytes = (opts->ram_budget_bytes > 0ULL) ? opts->ram_budget_bytes : rbytes;

    /* Populate overrides: substitute legacy defaults ONLY for zero-initialized positive-only fields */
    sp->n_threads             = opts->n_threads;
    sp->prefill_threads       = opts->prefill_threads;
    sp->decode_threads        = opts->decode_threads;
    if (opts->prefill_threads > 0) sp->explicit_mask |= TRIPI_SPEC_EXP_PREFILL_THREADS;
    if (opts->decode_threads  > 0) sp->explicit_mask |= TRIPI_SPEC_EXP_DECODE_THREADS;
    sp->tmax                  = (opts->tmax == 0) ? TRIPI_CATALOG_DEFAULT_TMAX : opts->tmax;
    sp->kv_type               = opts->kv_type;
    sp->kv_window             = opts->kv_window;
    sp->kv_sinks              = opts->kv_sinks;
    sp->gpu_head_frac         = opts->gpu_head_frac;
    sp->max_batch             = (opts->max_batch == 0) ? TRIPI_CATALOG_DEFAULT_MAX_BATCH : opts->max_batch;
    sp->max_queued            = (opts->max_queued == 0) ? TRIPI_CATALOG_DEFAULT_MAX_QUEUED : opts->max_queued;
    bool has_explicit_mqt     = (opts->max_queued_per_tenant != 0);
    sp->max_queued_per_tenant = has_explicit_mqt ? opts->max_queued_per_tenant
                                                 : TRIPI_CATALOG_DEFAULT_MAX_QUEUED_TENANT;
    sp->queue_timeout_ms      = opts->queue_timeout_ms;
    sp->default_max_tokens    = (opts->default_max_tokens == 0) ? TRIPI_CATALOG_DEFAULT_MAX_TOKENS
                                                                : opts->default_max_tokens;
    sp->default_temperature   = opts->default_temperature;
    sp->default_top_k         = opts->default_top_k;
    sp->default_top_p         = (opts->default_top_p == 0.0f) ? TRIPI_CATALOG_DEFAULT_TOP_P
                                                              : opts->default_top_p;
    sp->default_repeat_penalty = (opts->default_repeat_penalty == 0.0f) ? TRIPI_CATALOG_DEFAULT_REPEAT_PENALTY
                                                                        : opts->default_repeat_penalty;

    sp->npu_policy        = opts->npu_policy;
    sp->gpu_head_policy   = opts->gpu_head_policy;
    sp->bounded_kv_policy = opts->bounded_kv_policy;

    /* Match legacy CLI semantics:
     * - Under AUTO, preserve explicit --no-npu (OFF) / AUTO / --npu-force (ON).
     * - Under CPU/GPU/NPU/ACCEL, treat non-default policy values as explicit so conflicts
     *   (e.g. CPU + npu=ON, NPU + npu=OFF) are caught while default AUTO resolves cleanly.
     * - Positive --gpu-head-frac promotes gpu_head_policy=ON unless CPU/NPU device_policy forbids it. */
    bool explicit_npu = (sp->device_policy == TRIPI_DEV_POLICY_AUTO)
                      ? true
                      : (sp->npu_policy != TRIPI_POLICY_AUTO);
    bool explicit_gpu = (sp->gpu_head_policy != TRIPI_POLICY_OFF);
    if (sp->gpu_head_frac > 0.0f && sp->gpu_head_policy == TRIPI_POLICY_OFF &&
        sp->device_policy != TRIPI_DEV_POLICY_CPU && sp->device_policy != TRIPI_DEV_POLICY_NPU) {
        sp->gpu_head_policy = TRIPI_POLICY_ON;
        explicit_gpu = true;
    }
    bool explicit_bkv = (sp->bounded_kv_policy != TRIPI_POLICY_OFF);

    if (mm_validate_and_finalize_spec(sp, explicit_npu, explicit_gpu, explicit_bkv,
                                      true, true, has_explicit_mqt,
                                      err_buf, err_cap) != 0) {
        tripi_model_catalog_free(&tmp);
        return -1;
    }

    tripi_model_catalog_move(out, &tmp);
    return 0;
}

/* ============================================================================
 * S4 Runtime: Model Manager, Generation-Checked Leases, Admission & Eviction
 * ============================================================================ */

#define MM_INLINE_LEASE_IDS 32u

typedef struct {
    uint64_t  inline_ids[MM_INLINE_LEASE_IDS];
    uint64_t *heap_ids;
    size_t    count;
    size_t    cap;
} MMLeaseIdSet;

typedef struct {
    TriPiModelState     state;
    uint64_t            generation;
    void               *runtime;
    void               *dev_handle;
    bool                has_dev_handle;    /* true iff dev_handle requires device_release() */
    uint32_t            reserved_domains;  /* granted TRIPI_LEASE_DEV_* mask */

    /* Memory accounting (all guarded by m->mu) */
    uint64_t            reserved_bytes;
    uint64_t            steady_reserved_bytes;
    uint64_t            loading_peak_bytes;
    uint64_t            reserved_high_water_bytes;
    uint64_t            observed_bytes;
    uint64_t            observed_high_water_bytes;

    /* Residency & LRU */
    bool                pinned;
    int64_t             ttl_ms;            /* -1 = pinned, 0 = immediate unload, >0 = idle TTL ms */
    uint64_t            last_used_ns;
    uint64_t            lru_seq;
    uint64_t            pending_evict_gen; /* non-zero: sticky immediate unload on that gen */
    bool                preload_pin;       /* shields already-preloaded entries during preload_all */

    /* Leases & coalescing */
    uint32_t            active_leases;     /* invariant: always == lease_ids.count */
    MMLeaseIdSet        lease_ids;
    uint32_t            coalesced_waiters;
    uint64_t            load_epoch;
    uint64_t            last_load_epoch;
    uint64_t            last_load_gen;
    TriPiModelMgrStatus last_load_status;
    char                last_load_error[256];

    /* Teardown tracking */
    bool                destroying;

    /* Telemetry counters */
    uint64_t            load_count;
    uint64_t            reload_count;
    uint64_t            evict_count;
    uint64_t            lru_evict_count;
    uint64_t            ttl_evict_count;
    uint64_t            unload_count;
    uint64_t            fault_count;
    char                last_error[256];
} MMModelEntry;

typedef struct {
    size_t   entry_index;
    void    *runtime;
    void    *dev_handle;
    bool     has_dev_handle;
    uint64_t reserved_bytes;
    uint64_t observed_bytes;
} MMDestroyJob;

struct TriPiModelManager {
    TriPiModelCatalog       catalog; /* immutable owned deep copy */
    TriPiModelRuntimeOps    ops;
    TriPiModelManagerConfig cfg;

    pthread_mutex_t mu;
    pthread_cond_t  state_cv;   /* CLOCK_MONOTONIC */
    pthread_cond_t  reaper_cv;  /* CLOCK_MONOTONIC */
    pthread_cond_t  destroy_cv; /* CLOCK_MONOTONIC */

    MMModelEntry    entries[TRIPI_CATALOG_MAX_MODELS];
    size_t          n_entries;

    uint64_t        lru_clock;
    uint64_t        next_lease_id;

    /* Shared RAM budget & telemetry */
    uint64_t        ram_budget_bytes;
    uint64_t        server_headroom_bytes;
    uint64_t        total_reserved_bytes;
    uint64_t        reserved_high_water_bytes;
    uint64_t        total_observed_bytes;
    uint64_t        observed_high_water_bytes;
    uint64_t        ram_overrun_count;

    uint64_t        total_loads;
    uint64_t        total_load_failures;
    uint64_t        total_evictions;
    uint64_t        total_lru_evictions;
    uint64_t        total_ttl_evictions;
    uint64_t        total_reloads;
    uint64_t        total_capacity_rejections;
    uint64_t        total_device_rejections;
    uint64_t        total_stale_lease_rejections;
    uint64_t        total_duplicate_lease_rejections;

    /* Bounded off-listener slow destruction ring (max 1 in-flight per slot <= 32) */
    MMDestroyJob    destroy_ring[TRIPI_CATALOG_MAX_MODELS];
    size_t          destroy_head;
    size_t          destroy_tail;
    size_t          destroy_count;
    uint32_t        active_destroys; /* queued + running destructors (bg + inline) */

    /* Background threads */
    pthread_t       reaper_thread;
    bool            reaper_started;
    bool            reaper_joined;
    pthread_t       destructor_thread;
    bool            destructor_started;
    bool            destructor_joined;

    /* Lifecycle coordination */
    bool            preloading;
    bool            shutting_down;
    bool            shutdown_in_progress;
    bool            stop_destructor;
    bool            shutdown_complete;
    uint32_t        active_ops; /* live loaders, coalesced waiters, unloaders, reloaders, preloaders */
};

/* ---- Internal S4 utility helpers ---- */

static int mm_add_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return -1;
    *out = a + b;
    return 0;
}

static void mm_copy_cstr(char *dst, size_t dst_cap, const char *src) {
    if (!dst || dst_cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = strnlen(src, dst_cap - 1u);
    if (len > 0) memcpy(dst, src, len);
    dst[len] = '\0';
}

static uint64_t mm_now_mono_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    if (ts.tv_sec < 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static struct timespec mm_ns_to_timespec(uint64_t ns) {
    struct timespec ts;
    uint64_t sec = ns / 1000000000ULL;
    uint64_t rem = ns % 1000000000ULL;
    /* Clamp safely against signed time_t overflow on 32-bit/64-bit targets */
    uint64_t max_sec = (uint64_t)(~(uint64_t)0 >> 1) - 1ULL;
    if (sizeof(time_t) == 4) {
        max_sec = 0x7FFFFFFEULL;
    }
    if (sec > max_sec) {
        sec = max_sec;
        rem = 0ULL;
    }
    ts.tv_sec  = (time_t)sec;
    ts.tv_nsec = (long)rem;
    return ts;
}

static uint64_t mm_deadline_ns_from_ms(uint64_t now_ns, uint32_t timeout_ms) {
    uint64_t delta_ns = (uint64_t)timeout_ms * 1000000ULL;
    if (UINT64_MAX - now_ns < delta_ns) return UINT64_MAX;
    return now_ns + delta_ns;
}

static int mm_cond_init_mono(pthread_cond_t *cv) {
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) != 0) return -1;
    int rc = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    if (rc == 0) {
        rc = pthread_cond_init(cv, &attr);
    }
    pthread_condattr_destroy(&attr);
    return (rc == 0) ? 0 : -1;
}

static int mm_lease_set_add(MMLeaseIdSet *set, uint64_t id) {
    if (!set->heap_ids) {
        if (set->count < MM_INLINE_LEASE_IDS) {
            set->inline_ids[set->count++] = id;
            return 0;
        }
        size_t new_cap = MM_INLINE_LEASE_IDS * 2u;
        uint64_t *arr = (uint64_t *)malloc(new_cap * sizeof(uint64_t));
        if (!arr) return -1;
        memcpy(arr, set->inline_ids, set->count * sizeof(uint64_t));
        set->heap_ids = arr;
        set->cap = new_cap;
        set->heap_ids[set->count++] = id;
        return 0;
    }
    if (set->count == set->cap) {
        if (set->cap > (SIZE_MAX / 2u) / sizeof(uint64_t)) return -1;
        size_t new_cap = set->cap * 2u;
        uint64_t *arr = (uint64_t *)realloc(set->heap_ids, new_cap * sizeof(uint64_t));
        if (!arr) return -1;
        set->heap_ids = arr;
        set->cap = new_cap;
    }
    set->heap_ids[set->count++] = id;
    return 0;
}

static bool mm_lease_set_remove(MMLeaseIdSet *set, uint64_t id) {
    uint64_t *arr = set->heap_ids ? set->heap_ids : set->inline_ids;
    for (size_t i = 0; i < set->count; i++) {
        if (arr[i] == id) {
            arr[i] = arr[set->count - 1u];
            set->count--;
            return true;
        }
    }
    return false;
}

static void mm_lease_set_free(MMLeaseIdSet *set) {
    free(set->heap_ids);
    memset(set, 0, sizeof(*set));
}

static uint32_t mm_total_active_leases_locked(const TriPiModelManager *m) {
    uint32_t sum = 0;
    for (size_t i = 0; i < m->n_entries; i++) {
        sum += m->entries[i].active_leases;
    }
    return sum;
}

static void mm_release_entry_mem_locked(TriPiModelManager *m, MMModelEntry *e,
                                        uint64_t res_bytes, uint64_t obs_bytes) {
    if (m->total_reserved_bytes >= res_bytes) {
        m->total_reserved_bytes -= res_bytes;
    } else {
        m->total_reserved_bytes = m->server_headroom_bytes;
    }
    if (m->total_reserved_bytes < m->server_headroom_bytes) {
        m->total_reserved_bytes = m->server_headroom_bytes;
    }

    if (m->total_observed_bytes >= obs_bytes) {
        m->total_observed_bytes -= obs_bytes;
    } else {
        m->total_observed_bytes = m->server_headroom_bytes;
    }
    if (m->total_observed_bytes < m->server_headroom_bytes) {
        m->total_observed_bytes = m->server_headroom_bytes;
    }

    if (e->reserved_bytes >= res_bytes) e->reserved_bytes -= res_bytes;
    else e->reserved_bytes = 0;
    if (e->observed_bytes >= obs_bytes) e->observed_bytes -= obs_bytes;
    else e->observed_bytes = 0;
    e->steady_reserved_bytes = 0;
    e->loading_peak_bytes    = 0;
}

static void mm_reset_entry_residency_to_spec_locked(TriPiModelManager *m, size_t idx) {
    const TriPiCatalogModelSpec *sp = &m->catalog.models[idx];
    MMModelEntry *e = &m->entries[idx];
    e->pinned            = sp->pinned || (sp->ttl_seconds < 0);
    e->ttl_ms            = e->pinned ? -1LL : (sp->ttl_seconds * 1000LL);
    e->pending_evict_gen = 0;
}

static void mm_enqueue_destroy_locked(TriPiModelManager *m, size_t idx,
                                      bool is_eviction, bool is_ttl) {
    MMModelEntry *e = &m->entries[idx];
    MMDestroyJob job;
    memset(&job, 0, sizeof(job));
    job.entry_index    = idx;
    job.runtime        = e->runtime;
    job.dev_handle     = e->dev_handle;
    job.has_dev_handle = e->has_dev_handle;
    job.reserved_bytes = e->reserved_bytes;
    job.observed_bytes = e->observed_bytes;

    e->runtime           = NULL;
    e->dev_handle        = NULL;
    e->has_dev_handle    = false;
    e->reserved_domains  = 0u;
    e->pending_evict_gen = 0;
    e->state             = TRIPI_MODEL_STATE_DRAINING;
    e->destroying        = true;

    if (is_eviction) {
        e->evict_count++;
        m->total_evictions++;
        if (is_ttl) {
            e->ttl_evict_count++;
            m->total_ttl_evictions++;
        } else {
            e->lru_evict_count++;
            m->total_lru_evictions++;
        }
    }

    /* Ring capacity == TRIPI_CATALOG_MAX_MODELS; at most 1 job per entry can be live */
    m->destroy_ring[m->destroy_tail] = job;
    m->destroy_tail = (m->destroy_tail + 1u) % TRIPI_CATALOG_MAX_MODELS;
    m->destroy_count++;
    m->active_destroys++;

    pthread_cond_signal(&m->destroy_cv);
    pthread_cond_broadcast(&m->state_cv);
}

/* Map a logical TRIPI_LEASE_DEV_* mask onto the 4 independent physical accelerator
 * reservation classes (NPU, GPU, SHARED_BANK, VPU). CPU-only maps to 0. */
static uint32_t mm_accel_class_mask(uint32_t domains) {
    uint32_t c = 0u;
    if ((domains & TRIPI_LEASE_DEV_CLASS_NPU_MASK) != 0u)         c |= (1u << 0);
    if ((domains & TRIPI_LEASE_DEV_CLASS_GPU_MASK) != 0u)         c |= (1u << 1);
    if ((domains & TRIPI_LEASE_DEV_CLASS_SHARED_BANK_MASK) != 0u) c |= (1u << 2);
    if ((domains & TRIPI_LEASE_DEV_CLASS_VPU_MASK) != 0u)         c |= (1u << 3);
    return c;
}

/* Return true if any other slot holding an overlapping physical accelerator class is
 * currently non-evictable (actively leased, coalesced waiters, pinned, preload-pinned,
 * or mid-load/reload). Also sets *out_any_overlapping if any slot overlaps req_classes. */
static bool mm_has_non_evictable_domain_holder_locked(const TriPiModelManager *m,
                                                      size_t self_idx,
                                                      uint32_t req_classes,
                                                      bool *out_any_overlapping) {
    if (out_any_overlapping) *out_any_overlapping = false;
    if (req_classes == 0u) return false;
    bool blocked = false;
    for (size_t i = 0; i < m->n_entries; i++) {
        if (i == self_idx) continue;
        const MMModelEntry *e = &m->entries[i];
        uint32_t held_classes = mm_accel_class_mask(e->reserved_domains);
        if ((held_classes & req_classes) == 0u) continue;
        if (out_any_overlapping) *out_any_overlapping = true;
        if (e->state == TRIPI_MODEL_STATE_LOADING ||
            e->state == TRIPI_MODEL_STATE_RELOADING ||
            e->state == TRIPI_MODEL_STATE_DRAINING ||
            e->destroying) {
            blocked = true;
            continue;
        }
        if (e->state == TRIPI_MODEL_STATE_READY) {
            if (e->active_leases > 0 || e->coalesced_waiters > 0 ||
                e->pinned || e->ttl_ms < 0 || e->preload_pin) {
                blocked = true;
            }
        }
    }
    return blocked;
}

/* Pick LRU eligible idle, unpinned READY entry (excluding self_idx).
 * When req_classes != 0, strictly restrict candidates to slots whose reserved_domains
 * overlap req_classes so co-resident models holding disjoint domains are NEVER evicted! */
static bool mm_find_lru_victim_locked(const TriPiModelManager *m, size_t self_idx,
                                      bool require_device, bool require_non_cpu,
                                      uint32_t req_classes,
                                      size_t *out_idx) {
    bool     found = false;
    size_t   best  = 0;
    uint64_t best_seq = UINT64_MAX;

    for (size_t i = 0; i < m->n_entries; i++) {
        if (i == self_idx) continue;
        const MMModelEntry *e = &m->entries[i];
        if (e->state != TRIPI_MODEL_STATE_READY) continue;
        if (e->active_leases > 0 || e->coalesced_waiters > 0) continue;
        if (e->pinned || e->ttl_ms < 0 || e->preload_pin) continue;
        if (e->destroying) continue;
        if (require_device && !e->has_dev_handle) continue;
        if (req_classes != 0u) {
            if ((mm_accel_class_mask(e->reserved_domains) & req_classes) == 0u) continue;
        } else if (require_non_cpu) {
            if ((e->reserved_domains & TRIPI_LEASE_DEV_ACCEL_MASK) == 0u) continue;
        }

        if (!found || e->lru_seq < best_seq) {
            found    = true;
            best     = i;
            best_seq = e->lru_seq;
        }
    }

    if (found) {
        *out_idx = best;
        return true;
    }
    return false;
}

/* Synchronously evict & destroy a READY idle victim OUTSIDE m->mu.
 * Caller holds m->mu on entry and holds m->mu on return. */
static void mm_evict_victim_inline_locked(TriPiModelManager *m, size_t victim_idx) {
    MMModelEntry *v = &m->entries[victim_idx];
    const TriPiCatalogModelSpec *vspec = &m->catalog.models[victim_idx];

    void    *v_rt      = v->runtime;
    void    *v_dev     = v->dev_handle;
    bool     v_has_dev = v->has_dev_handle;
    uint64_t v_res     = v->reserved_bytes;
    uint64_t v_obs     = v->observed_bytes;

    v->runtime           = NULL;
    v->dev_handle        = NULL;
    v->has_dev_handle    = false;
    v->reserved_domains  = 0u;
    v->pending_evict_gen = 0;
    v->state             = TRIPI_MODEL_STATE_DRAINING;
    v->destroying        = true;
    v->evict_count++;
    v->lru_evict_count++;
    m->total_evictions++;
    m->total_lru_evictions++;
    m->active_destroys++;
    pthread_cond_broadcast(&m->state_cv);

    pthread_mutex_unlock(&m->mu);

    if (v_rt != NULL && m->ops.destroy != NULL) {
        m->ops.destroy(vspec, v_rt, m->ops.user);
    }
    if (v_has_dev && m->ops.device_release != NULL) {
        m->ops.device_release(vspec, v_dev, m->ops.user);
    }

    pthread_mutex_lock(&m->mu);

    mm_release_entry_mem_locked(m, v, v_res, v_obs);
    v->destroying = false;
    if (v->state == TRIPI_MODEL_STATE_DRAINING) {
        v->state = TRIPI_MODEL_STATE_EMPTY;
        mm_reset_entry_residency_to_spec_locked(m, victim_idx);
    }
    if (m->active_destroys > 0) m->active_destroys--;
    pthread_cond_broadcast(&m->destroy_cv);
    pthread_cond_broadcast(&m->state_cv);
}

/* Background off-listener destructor worker thread. */
static void *mm_destructor_thread(void *arg) {
    TriPiModelManager *m = (TriPiModelManager *)arg;
    pthread_mutex_lock(&m->mu);
    for (;;) {
        while (m->destroy_count == 0 && !m->stop_destructor) {
            pthread_cond_wait(&m->destroy_cv, &m->mu);
        }
        if (m->destroy_count == 0 && m->stop_destructor) {
            break;
        }
        MMDestroyJob job = m->destroy_ring[m->destroy_head];
        m->destroy_head = (m->destroy_head + 1u) % TRIPI_CATALOG_MAX_MODELS;
        m->destroy_count--;
        const TriPiCatalogModelSpec *spec = &m->catalog.models[job.entry_index];
        pthread_mutex_unlock(&m->mu);

        if (job.runtime != NULL && m->ops.destroy != NULL) {
            m->ops.destroy(spec, job.runtime, m->ops.user);
        }
        if (job.has_dev_handle && m->ops.device_release != NULL) {
            m->ops.device_release(spec, job.dev_handle, m->ops.user);
        }

        pthread_mutex_lock(&m->mu);
        MMModelEntry *e = &m->entries[job.entry_index];
        mm_release_entry_mem_locked(m, e, job.reserved_bytes, job.observed_bytes);
        e->destroying = false;
        if (e->state == TRIPI_MODEL_STATE_DRAINING) {
            e->state = TRIPI_MODEL_STATE_EMPTY;
            mm_reset_entry_residency_to_spec_locked(m, job.entry_index);
        }
        if (m->active_destroys > 0) m->active_destroys--;
        pthread_cond_broadcast(&m->destroy_cv);
        pthread_cond_broadcast(&m->state_cv);
    }
    pthread_mutex_unlock(&m->mu);
    return NULL;
}

static size_t mm_reap_expired_scan_locked(TriPiModelManager *m, uint64_t now_ns,
                                          uint64_t *out_next_wake_ns) {
    size_t reaped = 0;
    uint64_t next_wake_ns = 0;

    for (size_t i = 0; i < m->n_entries; i++) {
        MMModelEntry *e = &m->entries[i];
        if (e->state != TRIPI_MODEL_STATE_READY) continue;
        if (e->active_leases > 0 || e->coalesced_waiters > 0) continue;
        if (e->pinned || e->ttl_ms <= 0 || e->preload_pin) continue;
        if (e->destroying) continue;

        uint64_t ttl_ns = (uint64_t)e->ttl_ms * 1000000ULL;
        uint64_t expire_ns = (UINT64_MAX - e->last_used_ns < ttl_ns)
                           ? UINT64_MAX
                           : (e->last_used_ns + ttl_ns);
        if (now_ns >= expire_ns) {
            mm_enqueue_destroy_locked(m, i, /*is_eviction=*/true, /*is_ttl=*/true);
            reaped++;
        } else if (next_wake_ns == 0 || expire_ns < next_wake_ns) {
            next_wake_ns = expire_ns;
        }
    }

    if (out_next_wake_ns) *out_next_wake_ns = next_wake_ns;
    return reaped;
}

/* Background monotonic TTL reaper thread (runs even with zero incoming traffic). */
static void *mm_reaper_thread(void *arg) {
    TriPiModelManager *m = (TriPiModelManager *)arg;
    pthread_mutex_lock(&m->mu);
    while (!m->shutting_down) {
        uint64_t now_ns = mm_now_mono_ns();
        uint64_t next_wake_ns = 0;
        (void)mm_reap_expired_scan_locked(m, now_ns, &next_wake_ns);

        if (m->shutting_down) break;

        if (next_wake_ns == 0) {
            if (m->cfg.reaper_interval_ms > 0) {
                uint64_t wake_ns = mm_deadline_ns_from_ms(now_ns, m->cfg.reaper_interval_ms);
                struct timespec dl = mm_ns_to_timespec(wake_ns);
                (void)pthread_cond_timedwait(&m->reaper_cv, &m->mu, &dl);
            } else {
                (void)pthread_cond_wait(&m->reaper_cv, &m->mu);
            }
        } else {
            uint64_t wake_ns = next_wake_ns;
            if (m->cfg.reaper_interval_ms > 0) {
                uint64_t cap_ns = mm_deadline_ns_from_ms(now_ns, m->cfg.reaper_interval_ms);
                if (cap_ns < wake_ns) wake_ns = cap_ns;
            }
            struct timespec dl = mm_ns_to_timespec(wake_ns);
            (void)pthread_cond_timedwait(&m->reaper_cv, &m->mu, &dl);
        }
    }
    pthread_mutex_unlock(&m->mu);
    return NULL;
}

/* Core load path shared by lazy acquire, preload_all, reload, and retry.
 * Preconditions:
 *   - Caller holds m->mu and has already incremented m->active_ops++.
 *   - entry->state is LOADING or RELOADING, entry->runtime == NULL, entry->reserved_bytes == 0.
 * Postconditions (still holding m->mu):
 *   - On TRIPI_MM_OK: entry->state == READY, entry->generation incremented, runtime & dev published,
 *     steady RAM reserved (loading peak released), observed RAM recorded, stats incremented.
 *   - On error: entry->runtime == NULL, entry->reserved_bytes == 0, dev released; caller decides
 *     final state (EMPTY vs FAULTED) and broadcasts state_cv. */
static TriPiModelMgrStatus mm_perform_load_locked(TriPiModelManager *m,
                                                  size_t idx,
                                                  char *err_buf, size_t err_cap) {
    MMModelEntry *e = &m->entries[idx];
    const TriPiCatalogModelSpec *spec = &m->catalog.models[idx];
    char local_err[256] = {0};

    /* 1. Probe pre-load memory breakdown strictly OUTSIDE m->mu */
    pthread_mutex_unlock(&m->mu);

    TriPiModelMemEstimate est;
    memset(&est, 0, sizeof(est));
    est.model_resident_bytes = spec->resident_bytes;

    int probe_rc = 0;
    if (m->ops.probe_ram) {
        probe_rc = m->ops.probe_ram(spec, m->ops.user, &est, local_err, sizeof(local_err));
    }

    uint64_t steady_bytes = 0;
    uint64_t peak_bytes   = 0;
    int est_rc = 0;
    if (probe_rc == 0) {
        est_rc = (tripi_model_mem_estimate_steady(&est, &steady_bytes) == 0 &&
                  tripi_model_mem_estimate_peak(&est, &peak_bytes) == 0 &&
                  steady_bytes > 0ULL && peak_bytes >= steady_bytes)
               ? 0 : -1;
    }

    pthread_mutex_lock(&m->mu);

    if (m->shutting_down) {
        mm_set_err(err_buf, err_cap, "model manager is shutting down");
        return TRIPI_MM_ERR_SHUTDOWN;
    }
    if (probe_rc != 0) {
        mm_set_err(err_buf, err_cap, "%s",
                   local_err[0] ? local_err : "RAM probe callback failed");
        return TRIPI_MM_ERR_CAPACITY;
    }
    if (est_rc != 0) {
        m->total_capacity_rejections++;
        mm_set_err(err_buf, err_cap, "model '%s': invalid or overflowing RAM estimate", spec->id);
        return TRIPI_MM_ERR_CAPACITY;
    }

    /* 2. RAM admission + LRU eviction of idle unpinned READY entries */
    uint64_t avail_budget = (m->ram_budget_bytes > m->server_headroom_bytes)
                          ? (m->ram_budget_bytes - m->server_headroom_bytes)
                          : 0ULL;
    if (peak_bytes > avail_budget) {
        m->total_capacity_rejections++;
        mm_set_err(err_buf, err_cap,
                   "model '%s' peak RAM %" PRIu64 " exceeds available budget %" PRIu64,
                   spec->id, peak_bytes, avail_budget);
        return TRIPI_MM_ERR_CAPACITY;
    }

    for (;;) {
        if (m->shutting_down) {
            mm_set_err(err_buf, err_cap, "model manager is shutting down");
            return TRIPI_MM_ERR_SHUTDOWN;
        }
        if (m->total_reserved_bytes <= m->ram_budget_bytes &&
            peak_bytes <= (m->ram_budget_bytes - m->total_reserved_bytes)) {
            break;
        }

        /* First let any in-flight destructions complete so their RAM is recovered */
        if (m->active_destroys > 0) {
            (void)pthread_cond_wait(&m->destroy_cv, &m->mu);
            continue;
        }

        /* Otherwise evict LRU idle unpinned READY victim */
        size_t victim_idx = 0;
        if (mm_find_lru_victim_locked(m, idx, /*require_device=*/false,
                                      /*require_non_cpu=*/false, 0u, &victim_idx)) {
            mm_evict_victim_inline_locked(m, victim_idx);
            continue;
        }

        m->total_capacity_rejections++;
        mm_set_err(err_buf, err_cap,
                   "RAM budget exhausted for model '%s' (need %" PRIu64 ", reserved %" PRIu64 "/%" PRIu64 ")",
                   spec->id, peak_bytes, m->total_reserved_bytes, m->ram_budget_bytes);
        return TRIPI_MM_ERR_CAPACITY;
    }

    /* Reserve peak_bytes atomically under m->mu */
    e->reserved_bytes        = peak_bytes;
    e->steady_reserved_bytes = steady_bytes;
    e->loading_peak_bytes    = peak_bytes - steady_bytes;
    if (peak_bytes > e->reserved_high_water_bytes) {
        e->reserved_high_water_bytes = peak_bytes;
    }
    m->total_reserved_bytes += peak_bytes;
    if (m->total_reserved_bytes > m->reserved_high_water_bytes) {
        m->reserved_high_water_bytes = m->total_reserved_bytes;
    }

    /* 3. Per-domain device resolution, per-domain idle LRU eviction, AUTO->CPU fallback,
     *    and device reservation (strictly outside m->mu). */
    void    *dev_handle       = NULL;
    bool     has_dev_handle   = false;
    uint32_t granted_domains  = TRIPI_LEASE_DEV_CPU;
    TriPiCatalogModelSpec eff_spec = *spec;

    if (m->ops.device_reserve_domains != NULL || m->ops.device_reserve != NULL) {
        uint32_t req_domains = TRIPI_LEASE_DEV_CPU;
        pthread_mutex_unlock(&m->mu);
        if (m->ops.resolve_domains) {
            req_domains = m->ops.resolve_domains(spec, m->ops.user);
        } else {
            req_domains = tripi_model_spec_default_domains(spec);
        }
        pthread_mutex_lock(&m->mu);

        req_domains = (req_domains & TRIPI_LEASE_DEV_ALL_MASK) | TRIPI_LEASE_DEV_CPU;
        uint32_t effective_domains = req_domains;
        bool is_auto = (spec->device_policy == TRIPI_DEV_POLICY_AUTO);
        bool fell_back_to_cpu = false;

        size_t evict_rounds = 0;
        size_t wait_rounds  = 0;
        for (;;) {
            if (m->shutting_down) {
                mm_release_entry_mem_locked(m, e, e->reserved_bytes, 0);
                pthread_cond_broadcast(&m->destroy_cv);
                mm_set_err(err_buf, err_cap, "model manager is shutting down");
                return TRIPI_MM_ERR_SHUTDOWN;
            }

            local_err[0] = '\0';
            void *cand_dev = NULL;
            uint32_t cand_granted = effective_domains;
            uint32_t eff_classes = mm_accel_class_mask(effective_domains);

            pthread_mutex_unlock(&m->mu);
            int drc = 0;
            if (m->ops.device_reserve_domains) {
                drc = m->ops.device_reserve_domains(&eff_spec, effective_domains, m->ops.user,
                                                    &cand_dev, &cand_granted, local_err, sizeof(local_err));
            } else {
                drc = m->ops.device_reserve(&eff_spec, m->ops.user, &cand_dev, local_err, sizeof(local_err));
            }
            pthread_mutex_lock(&m->mu);

            if (drc == 0) {
                dev_handle      = cand_dev;
                has_dev_handle  = true;
                granted_domains = (cand_granted & TRIPI_LEASE_DEV_ALL_MASK) | TRIPI_LEASE_DEV_CPU;
                if (m->shutting_down) {
                    pthread_mutex_unlock(&m->mu);
                    if (m->ops.device_release) {
                        m->ops.device_release(spec, dev_handle, m->ops.user);
                    }
                    pthread_mutex_lock(&m->mu);
                    mm_release_entry_mem_locked(m, e, e->reserved_bytes, 0);
                    pthread_cond_broadcast(&m->destroy_cv);
                    mm_set_err(err_buf, err_cap, "model manager is shutting down");
                    return TRIPI_MM_ERR_SHUTDOWN;
                }
                e->reserved_domains = granted_domains;
                break;
            }

            if (drc == TRIPI_MM_ERR_DEVICE_BUSY && eff_classes != 0u) {
                if (m->active_destroys > 0 && wait_rounds < (m->n_entries * 2u + 4u)) {
                    wait_rounds++;
                    (void)pthread_cond_wait(&m->destroy_cv, &m->mu);
                    continue;
                }

                /* Never evict innocent or partial holders if any conflicting holder is
                 * actively leased, pinned, or in-flight! */
                bool any_overlap = false;
                bool has_blocked_holder = mm_has_non_evictable_domain_holder_locked(
                    m, idx, eff_classes, &any_overlap);

                if (!has_blocked_holder && evict_rounds < m->n_entries) {
                    size_t victim_idx = 0;
                    bool found_victim = mm_find_lru_victim_locked(
                        m, idx, /*require_device=*/true, /*require_non_cpu=*/true,
                        eff_classes, &victim_idx);
                    if (!found_victim && !any_overlap && !m->ops.device_reserve_domains) {
                        /* Legacy single-slot mock fallback when no tracked domain classes overlap */
                        found_victim = mm_find_lru_victim_locked(
                            m, idx, /*require_device=*/true, /*require_non_cpu=*/true,
                            0u, &victim_idx);
                    }
                    if (found_victim) {
                        evict_rounds++;
                        mm_evict_victim_inline_locked(m, victim_idx);
                        continue;
                    }
                }

                /* Conflicting holder is actively held (or pinned): AUTO falls back cleanly
                 * to CPU-only; mandatory policy (NPU/GPU/ACCEL) rejects with DEVICE_BUSY (503). */
                if (is_auto && !fell_back_to_cpu) {
                    fell_back_to_cpu         = true;
                    effective_domains        = TRIPI_LEASE_DEV_CPU;
                    eff_spec.device_policy   = TRIPI_DEV_POLICY_CPU;
                    eff_spec.npu_policy      = TRIPI_POLICY_OFF;
                    eff_spec.gpu_head_policy = TRIPI_POLICY_OFF;
                    eff_spec.gpu_head_frac   = 0.0f;
                    continue;
                }
            } else if (is_auto && !fell_back_to_cpu && eff_classes != 0u) {
                /* Quarantined/unavailable accelerator under AUTO policy degrades cleanly to CPU. */
                fell_back_to_cpu         = true;
                effective_domains        = TRIPI_LEASE_DEV_CPU;
                eff_spec.device_policy   = TRIPI_DEV_POLICY_CPU;
                eff_spec.npu_policy      = TRIPI_POLICY_OFF;
                eff_spec.gpu_head_policy = TRIPI_POLICY_OFF;
                eff_spec.gpu_head_frac   = 0.0f;
                continue;
            }

            m->total_device_rejections++;
            mm_release_entry_mem_locked(m, e, e->reserved_bytes, 0);
            pthread_cond_broadcast(&m->destroy_cv);
            mm_set_err(err_buf, err_cap, "%s",
                       local_err[0] ? local_err : "device reservation unavailable");
            return TRIPI_MM_ERR_DEVICE_BUSY;
        }
    }

    /* 4. Invoke backend load callback strictly OUTSIDE m->mu (never cancelled!) */
    if (m->shutting_down) {
        e->reserved_domains = 0u;
        if (has_dev_handle && m->ops.device_release) {
            pthread_mutex_unlock(&m->mu);
            m->ops.device_release(spec, dev_handle, m->ops.user);
            pthread_mutex_lock(&m->mu);
        }
        mm_release_entry_mem_locked(m, e, e->reserved_bytes, 0);
        pthread_cond_broadcast(&m->destroy_cv);
        mm_set_err(err_buf, err_cap, "model manager is shutting down");
        return TRIPI_MM_ERR_SHUTDOWN;
    }

    uint64_t actual_bytes = 0;
    local_err[0] = '\0';
    pthread_mutex_unlock(&m->mu);

    void *rt = NULL;
    if (m->ops.load_with_domains) {
        rt = m->ops.load_with_domains(&eff_spec, dev_handle, granted_domains, m->ops.user,
                                      &actual_bytes, local_err, sizeof(local_err));
    } else if (m->ops.load_with_device) {
        rt = m->ops.load_with_device(&eff_spec, dev_handle, m->ops.user,
                                     &actual_bytes, local_err, sizeof(local_err));
    } else {
        rt = m->ops.load(&eff_spec, m->ops.user, &actual_bytes, local_err, sizeof(local_err));
    }

    pthread_mutex_lock(&m->mu);

    /* If shutdown began during the slow load, wait completed cleanly -> unwind runtime & device */
    if (m->shutting_down) {
        e->reserved_domains = 0u;
        if (rt != NULL || has_dev_handle) {
            e->destroying = true;
            m->active_destroys++;
            pthread_mutex_unlock(&m->mu);
            if (rt != NULL && m->ops.destroy != NULL) {
                m->ops.destroy(spec, rt, m->ops.user);
            }
            if (has_dev_handle && m->ops.device_release != NULL) {
                m->ops.device_release(spec, dev_handle, m->ops.user);
            }
            pthread_mutex_lock(&m->mu);
            e->destroying = false;
            if (m->active_destroys > 0) m->active_destroys--;
        }
        mm_release_entry_mem_locked(m, e, e->reserved_bytes, 0);
        pthread_cond_broadcast(&m->destroy_cv);
        mm_set_err(err_buf, err_cap, "model manager shut down during load");
        return TRIPI_MM_ERR_SHUTDOWN;
    }

    if (rt == NULL) {
        e->reserved_domains = 0u;
        if (has_dev_handle && m->ops.device_release != NULL) {
            pthread_mutex_unlock(&m->mu);
            m->ops.device_release(spec, dev_handle, m->ops.user);
            pthread_mutex_lock(&m->mu);
        }
        mm_release_entry_mem_locked(m, e, e->reserved_bytes, 0);
        pthread_cond_broadcast(&m->destroy_cv);
        mm_set_err(err_buf, err_cap, "%s",
                   local_err[0] ? local_err : "model load failed");
        return TRIPI_MM_ERR_LOAD_FAILED;
    }

    /* 5. Publish complete runtime atomically under m->mu */
    uint64_t peak_delta = (e->reserved_bytes > steady_bytes)
                        ? (e->reserved_bytes - steady_bytes)
                        : 0ULL;
    if (peak_delta > 0ULL) {
        if (m->total_reserved_bytes >= peak_delta) m->total_reserved_bytes -= peak_delta;
        else m->total_reserved_bytes = m->server_headroom_bytes;
        e->reserved_bytes = steady_bytes;
        e->loading_peak_bytes = 0;
        pthread_cond_broadcast(&m->destroy_cv);
    }

    uint64_t obs = (actual_bytes > 0ULL) ? actual_bytes : steady_bytes;
    e->observed_bytes = obs;
    if (obs > e->observed_high_water_bytes) {
        e->observed_high_water_bytes = obs;
    }
    if (mm_add_u64_checked(m->total_observed_bytes, obs, &m->total_observed_bytes) != 0) {
        m->total_observed_bytes = UINT64_MAX;
    }
    if (m->total_observed_bytes > m->observed_high_water_bytes) {
        m->observed_high_water_bytes = m->total_observed_bytes;
    }
    if (obs > steady_bytes) {
        m->ram_overrun_count++;
    }

    e->runtime           = rt;
    e->dev_handle        = dev_handle;
    e->has_dev_handle    = has_dev_handle;
    e->reserved_domains  = granted_domains;
    e->generation++;
    e->load_count++;
    m->total_loads++;
    e->last_error[0]     = '\0';
    e->pending_evict_gen = 0;
    e->last_used_ns      = mm_now_mono_ns();
    e->lru_seq           = ++m->lru_clock;
    e->state             = TRIPI_MODEL_STATE_READY;

    if (!e->pinned && e->ttl_ms > 0) {
        pthread_cond_signal(&m->reaper_cv);
    }
    return TRIPI_MM_OK;
}

static TriPiModelMgrStatus mm_grant_lease_locked(TriPiModelManager *m, size_t idx,
                                                 TriPiModelLease *out_lease) {
    MMModelEntry *e = &m->entries[idx];
    uint64_t lid = ++m->next_lease_id;
    if (lid == 0) lid = ++m->next_lease_id;
    if (mm_lease_set_add(&e->lease_ids, lid) != 0) {
        return TRIPI_MM_ERR_OOM;
    }
    e->active_leases = (uint32_t)e->lease_ids.count;
    e->last_used_ns  = mm_now_mono_ns();
    e->lru_seq       = ++m->lru_clock;

    out_lease->manager     = m;
    out_lease->entry_index = idx;
    out_lease->generation  = e->generation;
    out_lease->runtime     = e->runtime;
    out_lease->active      = true;
    out_lease->lease_id    = lid;
    return TRIPI_MM_OK;
}

static void mm_fill_snapshot_locked(const TriPiModelManager *m, size_t idx,
                                    TriPiModelSnapshot *out) {
    const TriPiCatalogModelSpec *spec = &m->catalog.models[idx];
    const MMModelEntry *e = &m->entries[idx];
    memset(out, 0, sizeof(*out));
    mm_copy_cstr(out->id, sizeof(out->id), spec->id);
    out->role                      = spec->role;
    out->device_policy             = spec->device_policy;
    out->state                     = e->state;
    out->generation                = e->generation;
    bool pe = (e->pending_evict_gen != 0 && e->pending_evict_gen == e->generation);
    out->resident_bytes            = spec->resident_bytes;
    out->reserved_bytes            = e->reserved_bytes;
    out->preload                   = spec->preload;
    out->active_leases             = e->active_leases;
    out->load_count                = e->load_count;
    out->evict_count               = e->evict_count;
    out->fault_count               = e->fault_count;
    mm_copy_cstr(out->last_error, sizeof(out->last_error), e->last_error);
    out->steady_reserved_bytes     = e->steady_reserved_bytes;
    out->reserved_high_water_bytes = e->reserved_high_water_bytes;
    out->observed_bytes            = e->observed_bytes;
    out->observed_high_water_bytes = e->observed_high_water_bytes;
    out->reload_count              = e->reload_count;
    out->lru_evict_count           = e->lru_evict_count;
    out->ttl_evict_count           = e->ttl_evict_count;
    out->unload_count              = e->unload_count;
    out->last_used_ns              = e->last_used_ns;
    out->reserved_domains          = e->reserved_domains;
    /* Only count real accelerator reservations (NPU/GPU/VPU); CPU-only models must NOT inflate! */
    out->has_device_reservation    = (e->has_dev_handle &&
                                      ((e->reserved_domains & TRIPI_LEASE_DEV_ACCEL_MASK) != 0u));
    out->pending_evict             = pe;
    if (pe) {
        out->pinned      = false;
        out->ttl_ms      = 0LL;
        out->ttl_seconds = 0LL;
    } else {
        out->pinned      = e->pinned;
        out->ttl_ms      = e->ttl_ms;
        out->ttl_seconds = (e->ttl_ms < 0) ? -1LL : (e->ttl_ms / 1000LL);
    }
}

/* ---- Public S4 Functions ---- */

const char *tripi_model_mgr_status_name(TriPiModelMgrStatus st) {
    switch (st) {
        case TRIPI_MM_OK:                return "OK";
        case TRIPI_MM_ERR_INVAL:         return "ERR_INVAL";
        case TRIPI_MM_ERR_NOT_FOUND:     return "ERR_NOT_FOUND";
        case TRIPI_MM_ERR_CAPACITY:      return "ERR_CAPACITY";
        case TRIPI_MM_ERR_DEVICE_BUSY:   return "ERR_DEVICE_BUSY";
        case TRIPI_MM_ERR_LOAD_FAILED:   return "ERR_LOAD_FAILED";
        case TRIPI_MM_ERR_DRAINING:      return "ERR_DRAINING";
        case TRIPI_MM_ERR_TIMEOUT:       return "ERR_TIMEOUT";
        case TRIPI_MM_ERR_ALREADY_EMPTY: return "ERR_ALREADY_EMPTY";
        case TRIPI_MM_ERR_BUSY:          return "ERR_BUSY";
        case TRIPI_MM_ERR_SHUTDOWN:      return "ERR_SHUTDOWN";
        case TRIPI_MM_ERR_OOM:           return "ERR_OOM";
        case TRIPI_MM_ERR_STALE_LEASE:   return "ERR_STALE_LEASE";
        case TRIPI_MM_ERR_FAULTED:       return "ERR_FAULTED";
        case TRIPI_MM_ERR_FORBIDDEN:     return "ERR_FORBIDDEN";
    }
    return "ERR_UNKNOWN";
}

int tripi_model_mem_estimate_steady(const TriPiModelMemEstimate *est, uint64_t *out_bytes) {
    if (!est || !out_bytes) return -1;
    uint64_t sum = 0;
    const uint64_t parts[] = {
        est->model_resident_bytes,
        est->kv_slots_bytes,
        est->tokenizer_bytes,
        est->mkkv_bytes,
        est->stream_hot_bytes,
        est->device_pinned_bytes,
        est->aux_engines_bytes,
        est->queue_overhead_bytes,
    };
    for (size_t i = 0; i < sizeof(parts) / sizeof(parts[0]); i++) {
        if (mm_add_u64_checked(sum, parts[i], &sum) != 0) return -1;
    }
    *out_bytes = sum;
    return 0;
}

int tripi_model_mem_estimate_peak(const TriPiModelMemEstimate *est, uint64_t *out_bytes) {
    if (!est || !out_bytes) return -1;
    uint64_t steady = 0;
    if (tripi_model_mem_estimate_steady(est, &steady) != 0) return -1;
    if (mm_add_u64_checked(steady, est->loading_peak_bytes, out_bytes) != 0) return -1;
    return 0;
}

void tripi_model_manager_config_default(TriPiModelManagerConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->server_headroom_bytes     = 0ULL;
    cfg->default_drain_timeout_ms  = TRIPI_MM_DEFAULT_DRAIN_TIMEOUT_MS;
    cfg->shutdown_drain_timeout_ms = TRIPI_MM_DEFAULT_SHUTDOWN_DRAIN_MS;
    cfg->reaper_interval_ms        = TRIPI_MM_DEFAULT_REAPER_INTERVAL_MS;
    cfg->disable_reaper_thread     = false;
}

TriPiModelManager *tripi_model_manager_create(const TriPiModelCatalog *catalog,
                                              const TriPiModelRuntimeOps *ops,
                                              const TriPiModelManagerConfig *cfg,
                                              char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!catalog || !catalog->models || catalog->n_models == 0 ||
        catalog->n_models > TRIPI_CATALOG_MAX_MODELS || catalog->ram_budget_bytes == 0ULL) {
        mm_set_err(err_buf, err_cap, "invalid model catalog passed to tripi_model_manager_create");
        return NULL;
    }
    if (!ops || (!ops->load && !ops->load_with_device && !ops->load_with_domains) || !ops->destroy) {
        mm_set_err(err_buf, err_cap, "TriPiModelRuntimeOps requires load (or load_with_device/load_with_domains) and destroy");
        return NULL;
    }

    TriPiModelManagerConfig eff_cfg;
    tripi_model_manager_config_default(&eff_cfg);
    if (cfg) {
        eff_cfg = *cfg;
        if (eff_cfg.default_drain_timeout_ms == 0) {
            eff_cfg.default_drain_timeout_ms = TRIPI_MM_DEFAULT_DRAIN_TIMEOUT_MS;
        }
        if (eff_cfg.shutdown_drain_timeout_ms == 0) {
            eff_cfg.shutdown_drain_timeout_ms = TRIPI_MM_DEFAULT_SHUTDOWN_DRAIN_MS;
        }
    }
    if (eff_cfg.server_headroom_bytes > catalog->ram_budget_bytes) {
        mm_set_err(err_buf, err_cap,
                   "server_headroom_bytes (%" PRIu64 ") exceeds ram_budget_bytes (%" PRIu64 ")",
                   eff_cfg.server_headroom_bytes, catalog->ram_budget_bytes);
        return NULL;
    }

    TriPiModelManager *m = (TriPiModelManager *)calloc(1u, sizeof(TriPiModelManager));
    if (!m) {
        mm_set_err(err_buf, err_cap, "OOM allocating TriPiModelManager");
        return NULL;
    }

    tripi_model_catalog_init(&m->catalog);
    if (tripi_model_catalog_clone(&m->catalog, catalog, err_buf, err_cap) != 0) {
        free(m);
        return NULL;
    }

    m->ops                       = *ops;
    m->cfg                       = eff_cfg;
    m->n_entries                 = m->catalog.n_models;
    m->ram_budget_bytes          = m->catalog.ram_budget_bytes;
    m->server_headroom_bytes     = eff_cfg.server_headroom_bytes;
    m->total_reserved_bytes      = eff_cfg.server_headroom_bytes;
    m->reserved_high_water_bytes = eff_cfg.server_headroom_bytes;
    m->total_observed_bytes      = eff_cfg.server_headroom_bytes;
    m->observed_high_water_bytes = eff_cfg.server_headroom_bytes;

    for (size_t i = 0; i < m->n_entries; i++) {
        const TriPiCatalogModelSpec *sp = &m->catalog.models[i];
        MMModelEntry *e = &m->entries[i];
        e->state  = TRIPI_MODEL_STATE_EMPTY;
        e->pinned = sp->pinned || (sp->ttl_seconds < 0);
        if (e->pinned) {
            e->ttl_ms = -1LL;
        } else {
            e->ttl_ms = sp->ttl_seconds * 1000LL;
        }
    }

    bool mu_ok = false, st_ok = false, rp_ok = false, ds_ok = false;
    if (pthread_mutex_init(&m->mu, NULL) != 0) {
        mm_set_err(err_buf, err_cap, "pthread_mutex_init failed");
        goto fail;
    }
    mu_ok = true;
    if (mm_cond_init_mono(&m->state_cv) != 0) {
        mm_set_err(err_buf, err_cap, "pthread_cond_init(state_cv) failed");
        goto fail;
    }
    st_ok = true;
    if (mm_cond_init_mono(&m->reaper_cv) != 0) {
        mm_set_err(err_buf, err_cap, "pthread_cond_init(reaper_cv) failed");
        goto fail;
    }
    rp_ok = true;
    if (mm_cond_init_mono(&m->destroy_cv) != 0) {
        mm_set_err(err_buf, err_cap, "pthread_cond_init(destroy_cv) failed");
        goto fail;
    }
    ds_ok = true;

    if (pthread_create(&m->destructor_thread, NULL, mm_destructor_thread, m) != 0) {
        mm_set_err(err_buf, err_cap, "failed to spawn destructor worker thread");
        goto fail;
    }
    m->destructor_started = true;

    if (!m->cfg.disable_reaper_thread) {
        if (pthread_create(&m->reaper_thread, NULL, mm_reaper_thread, m) != 0) {
            mm_set_err(err_buf, err_cap, "failed to spawn TTL reaper thread");
            pthread_mutex_lock(&m->mu);
            m->shutting_down   = true;
            m->stop_destructor = true;
            pthread_cond_broadcast(&m->destroy_cv);
            pthread_mutex_unlock(&m->mu);
            pthread_join(m->destructor_thread, NULL);
            m->destructor_joined = true;
            goto fail;
        }
        m->reaper_started = true;
    }

    return m;

fail:
    if (ds_ok) pthread_cond_destroy(&m->destroy_cv);
    if (rp_ok) pthread_cond_destroy(&m->reaper_cv);
    if (st_ok) pthread_cond_destroy(&m->state_cv);
    if (mu_ok) pthread_mutex_destroy(&m->mu);
    tripi_model_catalog_free(&m->catalog);
    free(m);
    return NULL;
}

TriPiModelMgrStatus tripi_model_manager_preload_all(TriPiModelManager *mgr,
                                                    char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!mgr) {
        mm_set_err(err_buf, err_cap, "null TriPiModelManager");
        return TRIPI_MM_ERR_INVAL;
    }

    bool     loaded_by_us[TRIPI_CATALOG_MAX_MODELS];
    uint64_t loaded_gen[TRIPI_CATALOG_MAX_MODELS];
    memset(loaded_by_us, 0, sizeof(loaded_by_us));
    memset(loaded_gen, 0, sizeof(loaded_gen));

    pthread_mutex_lock(&mgr->mu);
    if (mgr->shutting_down) {
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model manager is shutting down");
        return TRIPI_MM_ERR_SHUTDOWN;
    }
    if (mgr->preloading) {
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "preload_all already in progress");
        return TRIPI_MM_ERR_BUSY;
    }
    mgr->preloading = true;
    mgr->active_ops++;

    TriPiModelMgrStatus fail_st = TRIPI_MM_OK;
    char fail_err[256] = {0};

    for (size_t i = 0; i < mgr->n_entries; i++) {
        if (!mgr->catalog.models[i].preload) continue;
        if (mgr->shutting_down) {
            fail_st = TRIPI_MM_ERR_SHUTDOWN;
            mm_copy_cstr(fail_err, sizeof(fail_err), "model manager shut down during preload");
            break;
        }

        MMModelEntry *e = &mgr->entries[i];
        if (e->state == TRIPI_MODEL_STATE_READY) {
            continue;
        }
        if (e->state != TRIPI_MODEL_STATE_EMPTY) {
            fail_st = TRIPI_MM_ERR_BUSY;
            snprintf(fail_err, sizeof(fail_err),
                     "preload model '%s' in non-EMPTY state %s",
                     mgr->catalog.models[i].id, tripi_model_state_name(e->state));
            break;
        }

        e->state = TRIPI_MODEL_STATE_LOADING;
        uint64_t my_epoch = ++e->load_epoch;

        char load_err[256] = {0};
        TriPiModelMgrStatus st = mm_perform_load_locked(mgr, i, load_err, sizeof(load_err));
        if (st == TRIPI_MM_OK) {
            e->preload_pin      = true;
            e->last_load_epoch  = my_epoch;
            e->last_load_gen    = e->generation;
            e->last_load_status = TRIPI_MM_OK;
            e->last_load_error[0] = '\0';
            loaded_by_us[i] = true;
            loaded_gen[i]   = e->generation;
            pthread_cond_broadcast(&mgr->state_cv);
        } else {
            e->state = TRIPI_MODEL_STATE_EMPTY;
            if (st != TRIPI_MM_ERR_SHUTDOWN) {
                e->fault_count++;
                mgr->total_load_failures++;
            }
            mm_copy_cstr(e->last_error, sizeof(e->last_error), load_err);
            e->last_load_epoch  = my_epoch;
            e->last_load_gen    = 0;
            e->last_load_status = st;
            mm_copy_cstr(e->last_load_error, sizeof(e->last_load_error), load_err);
            pthread_cond_broadcast(&mgr->state_cv);
            fail_st = st;
            mm_copy_cstr(fail_err, sizeof(fail_err), load_err);
            break;
        }
    }

    if (fail_st != TRIPI_MM_OK) {
        /* Unwind completely in reverse order */
        for (size_t k = mgr->n_entries; k > 0; k--) {
            size_t j = k - 1u;
            if (!loaded_by_us[j]) continue;
            MMModelEntry *e = &mgr->entries[j];
            e->preload_pin = false;
            if (e->state == TRIPI_MODEL_STATE_READY && e->generation == loaded_gen[j]) {
                e->state = TRIPI_MODEL_STATE_DRAINING;
                pthread_cond_broadcast(&mgr->state_cv);
                while (e->active_leases > 0 || e->coalesced_waiters > 0) {
                    (void)pthread_cond_wait(&mgr->state_cv, &mgr->mu);
                }
                void    *rt      = e->runtime;
                void    *dev     = e->dev_handle;
                bool     has_dev = e->has_dev_handle;
                uint64_t res     = e->reserved_bytes;
                uint64_t obs     = e->observed_bytes;
                const TriPiCatalogModelSpec *sp = &mgr->catalog.models[j];

                e->runtime          = NULL;
                e->dev_handle       = NULL;
                e->has_dev_handle   = false;
                e->reserved_domains = 0u;
                e->destroying       = true;
                mgr->active_destroys++;
                pthread_mutex_unlock(&mgr->mu);

                if (rt != NULL && mgr->ops.destroy != NULL) {
                    mgr->ops.destroy(sp, rt, mgr->ops.user);
                }
                if (has_dev && mgr->ops.device_release != NULL) {
                    mgr->ops.device_release(sp, dev, mgr->ops.user);
                }

                pthread_mutex_lock(&mgr->mu);
                mm_release_entry_mem_locked(mgr, e, res, obs);
                e->destroying = false;
                e->state      = TRIPI_MODEL_STATE_EMPTY;
                mm_reset_entry_residency_to_spec_locked(mgr, j);
                if (mgr->active_destroys > 0) mgr->active_destroys--;
                pthread_cond_broadcast(&mgr->destroy_cv);
                pthread_cond_broadcast(&mgr->state_cv);
            }
        }
        mgr->preloading = false;
        mgr->active_ops--;
        pthread_cond_broadcast(&mgr->state_cv);
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "%s", fail_err);
        return fail_st;
    }

    /* Success: clear temporary preload_pin and refresh idle timestamps */
    uint64_t now_ns = mm_now_mono_ns();
    bool signal_reaper = false;
    for (size_t i = 0; i < mgr->n_entries; i++) {
        if (loaded_by_us[i]) {
            MMModelEntry *e = &mgr->entries[i];
            e->preload_pin = false;
            if (e->active_leases == 0) {
                e->last_used_ns = now_ns;
                if (!e->pinned && e->ttl_ms > 0) signal_reaper = true;
            }
        }
    }
    if (signal_reaper) pthread_cond_signal(&mgr->reaper_cv);

    mgr->preloading = false;
    mgr->active_ops--;
    pthread_cond_broadcast(&mgr->state_cv);
    pthread_mutex_unlock(&mgr->mu);
    return TRIPI_MM_OK;
}

TriPiModelMgrStatus tripi_model_manager_acquire_index(TriPiModelManager *mgr,
                                                      size_t entry_index,
                                                      uint32_t wait_timeout_ms,
                                                      TriPiModelLease *out_lease,
                                                      char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (out_lease) memset(out_lease, 0, sizeof(*out_lease));
    if (!mgr || !out_lease) {
        mm_set_err(err_buf, err_cap, "null argument to tripi_model_manager_acquire");
        return TRIPI_MM_ERR_INVAL;
    }
    if (entry_index >= mgr->n_entries) {
        mm_set_err(err_buf, err_cap, "model entry index %zu out of range", entry_index);
        return TRIPI_MM_ERR_NOT_FOUND;
    }

    pthread_mutex_lock(&mgr->mu);
    if (mgr->shutting_down) {
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model manager is shutting down");
        return TRIPI_MM_ERR_SHUTDOWN;
    }

    MMModelEntry *e = &mgr->entries[entry_index];
    const TriPiCatalogModelSpec *spec = &mgr->catalog.models[entry_index];

    /* Fast path: READY */
    if (e->state == TRIPI_MODEL_STATE_READY) {
        if (e->pending_evict_gen != 0 && e->pending_evict_gen == e->generation) {
            pthread_mutex_unlock(&mgr->mu);
            mm_set_err(err_buf, err_cap, "model '%s' is pending immediate eviction", spec->id);
            return TRIPI_MM_ERR_DRAINING;
        }
        TriPiModelMgrStatus st = mm_grant_lease_locked(mgr, entry_index, out_lease);
        pthread_mutex_unlock(&mgr->mu);
        if (st != TRIPI_MM_OK) {
            mm_set_err(err_buf, err_cap, "OOM tracking active lease for model '%s'", spec->id);
        }
        return st;
    }

    /* Reject draining / reloading / faulted immediately */
    if (e->state == TRIPI_MODEL_STATE_DRAINING || e->state == TRIPI_MODEL_STATE_RELOADING) {
        TriPiModelState cur = e->state;
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model '%s' is %s", spec->id, tripi_model_state_name(cur));
        return TRIPI_MM_ERR_DRAINING;
    }
    if (e->state == TRIPI_MODEL_STATE_FAULTED) {
        mm_set_err(err_buf, err_cap, "model '%s' is FAULTED: %s",
                   spec->id, e->last_error[0] ? e->last_error : "reload failed");
        pthread_mutex_unlock(&mgr->mu);
        return TRIPI_MM_ERR_FAULTED;
    }

    /* Coalesced waiter path: already LOADING */
    if (e->state == TRIPI_MODEL_STATE_LOADING) {
        uint64_t wait_epoch = e->load_epoch;
        e->coalesced_waiters++;
        mgr->active_ops++;

        bool timed_out = false;
        uint64_t dl_ns = 0;
        if (wait_timeout_ms > 0) {
            dl_ns = mm_deadline_ns_from_ms(mm_now_mono_ns(), wait_timeout_ms);
        }

        while (e->state == TRIPI_MODEL_STATE_LOADING &&
               e->load_epoch == wait_epoch &&
               !mgr->shutting_down) {
            if (wait_timeout_ms > 0) {
                struct timespec dl = mm_ns_to_timespec(dl_ns);
                int wrc = pthread_cond_timedwait(&mgr->state_cv, &mgr->mu, &dl);
                if (wrc == ETIMEDOUT) {
                    timed_out = true;
                    break;
                }
            } else {
                (void)pthread_cond_wait(&mgr->state_cv, &mgr->mu);
            }
        }

        TriPiModelMgrStatus result = TRIPI_MM_ERR_LOAD_FAILED;
        if (mgr->shutting_down) {
            mm_set_err(err_buf, err_cap, "model manager is shutting down");
            result = TRIPI_MM_ERR_SHUTDOWN;
        } else if (timed_out && e->state == TRIPI_MODEL_STATE_LOADING && e->load_epoch == wait_epoch) {
            mm_set_err(err_buf, err_cap, "timed out waiting for coalesced load of '%s'", spec->id);
            result = TRIPI_MM_ERR_TIMEOUT;
        } else if (e->last_load_epoch == wait_epoch && e->last_load_status != TRIPI_MM_OK) {
            mm_set_err(err_buf, err_cap, "%s",
                       e->last_load_error[0] ? e->last_load_error : "coalesced load failed");
            result = e->last_load_status;
        } else if (e->state == TRIPI_MODEL_STATE_READY &&
                   e->generation == e->last_load_gen &&
                   !(e->pending_evict_gen != 0 && e->pending_evict_gen == e->generation)) {
            result = mm_grant_lease_locked(mgr, entry_index, out_lease);
            if (result != TRIPI_MM_OK) {
                mm_set_err(err_buf, err_cap, "OOM tracking active lease for model '%s'", spec->id);
            }
        } else if (e->state == TRIPI_MODEL_STATE_FAULTED) {
            mm_set_err(err_buf, err_cap, "model '%s' is FAULTED", spec->id);
            result = TRIPI_MM_ERR_FAULTED;
        } else {
            mm_set_err(err_buf, err_cap, "model '%s' became unavailable (%s)",
                       spec->id, tripi_model_state_name(e->state));
            result = TRIPI_MM_ERR_DRAINING;
        }

        e->coalesced_waiters--;
        /* If loader already released a ttl==0 or pending_evict model while we were waiting, trigger teardown now */
        if (e->coalesced_waiters == 0 && e->active_leases == 0 &&
            !mgr->shutting_down && e->state == TRIPI_MODEL_STATE_READY && !e->preload_pin) {
            if ((e->pending_evict_gen != 0 && e->pending_evict_gen == e->generation) ||
                (!e->pinned && e->ttl_ms == 0)) {
                mm_enqueue_destroy_locked(mgr, entry_index, /*is_eviction=*/true, /*is_ttl=*/true);
            } else if (!e->pinned && e->ttl_ms > 0) {
                pthread_cond_signal(&mgr->reaper_cv);
            }
        }

        mgr->active_ops--;
        pthread_cond_broadcast(&mgr->state_cv);
        pthread_mutex_unlock(&mgr->mu);
        return result;
    }

    /* Initial lazy load path: EMPTY -> LOADING */
    e->state = TRIPI_MODEL_STATE_LOADING;
    uint64_t my_epoch = ++e->load_epoch;
    mgr->active_ops++;

    char load_err[256] = {0};
    TriPiModelMgrStatus st = mm_perform_load_locked(mgr, entry_index, load_err, sizeof(load_err));
    if (st == TRIPI_MM_OK) {
        e->last_load_epoch    = my_epoch;
        e->last_load_gen      = e->generation;
        e->last_load_status   = TRIPI_MM_OK;
        e->last_load_error[0] = '\0';

        st = mm_grant_lease_locked(mgr, entry_index, out_lease);
        if (st != TRIPI_MM_OK) {
            mm_set_err(err_buf, err_cap, "OOM tracking active lease for model '%s'", spec->id);
        }
    } else {
        /* Initial lazy load failure from EMPTY returns cleanly to EMPTY! */
        e->state = TRIPI_MODEL_STATE_EMPTY;
        if (st != TRIPI_MM_ERR_SHUTDOWN) {
            e->fault_count++;
            mgr->total_load_failures++;
        }
        mm_copy_cstr(e->last_error, sizeof(e->last_error), load_err);
        e->last_load_epoch  = my_epoch;
        e->last_load_gen    = 0;
        e->last_load_status = st;
        mm_copy_cstr(e->last_load_error, sizeof(e->last_load_error), load_err);
        mm_set_err(err_buf, err_cap, "%s", load_err);
    }

    mgr->active_ops--;
    pthread_cond_broadcast(&mgr->state_cv);
    pthread_mutex_unlock(&mgr->mu);
    return st;
}

TriPiModelMgrStatus tripi_model_manager_acquire_ex(TriPiModelManager *mgr,
                                                   const char *id_or_alias,
                                                   uint32_t wait_timeout_ms,
                                                   TriPiModelLease *out_lease,
                                                   char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (out_lease) memset(out_lease, 0, sizeof(*out_lease));
    if (!mgr || !id_or_alias || !id_or_alias[0] || !out_lease) {
        mm_set_err(err_buf, err_cap, "invalid argument to tripi_model_manager_acquire");
        return TRIPI_MM_ERR_INVAL;
    }
    size_t idx = 0;
    if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) {
        mm_set_err(err_buf, err_cap, "unknown model '%s'", id_or_alias);
        return TRIPI_MM_ERR_NOT_FOUND;
    }
    return tripi_model_manager_acquire_index(mgr, idx, wait_timeout_ms, out_lease, err_buf, err_cap);
}

TriPiModelMgrStatus tripi_model_manager_acquire(TriPiModelManager *mgr,
                                                const char *id_or_alias,
                                                TriPiModelLease *out_lease,
                                                char *err_buf, size_t err_cap) {
    return tripi_model_manager_acquire_ex(mgr, id_or_alias, 0u, out_lease, err_buf, err_cap);
}

TriPiModelMgrStatus tripi_model_lease_release(TriPiModelLease *lease) {
    if (!lease || !lease->active || !lease->manager || lease->lease_id == 0) {
        if (lease) {
            lease->active   = false;
            lease->runtime  = NULL;
            lease->lease_id = 0;
        }
        return TRIPI_MM_ERR_STALE_LEASE;
    }

    TriPiModelManager *m = lease->manager;
    size_t   idx         = lease->entry_index;
    uint64_t gen         = lease->generation;
    uint64_t lid         = lease->lease_id;

    pthread_mutex_lock(&m->mu);

    if (idx >= m->n_entries) {
        m->total_stale_lease_rejections++;
        pthread_mutex_unlock(&m->mu);
        lease->active   = false;
        lease->runtime  = NULL;
        lease->lease_id = 0;
        return TRIPI_MM_ERR_INVAL;
    }

    MMModelEntry *e = &m->entries[idx];

    /* Generation check FIRST: never decrement a newer generation! */
    if (e->generation != gen || gen == 0) {
        m->total_stale_lease_rejections++;
        pthread_mutex_unlock(&m->mu);
        lease->active     = false;
        lease->runtime    = NULL;
        lease->lease_id   = 0;
        lease->generation = 0;
        lease->manager    = NULL;
        return TRIPI_MM_ERR_STALE_LEASE;
    }

    /* Exact-once lease token check: catches by-value copied duplicate releases on SAME generation! */
    if (!mm_lease_set_remove(&e->lease_ids, lid)) {
        m->total_duplicate_lease_rejections++;
        pthread_mutex_unlock(&m->mu);
        lease->active     = false;
        lease->runtime    = NULL;
        lease->lease_id   = 0;
        lease->generation = 0;
        lease->manager    = NULL;
        return TRIPI_MM_ERR_STALE_LEASE;
    }

    e->active_leases = (uint32_t)e->lease_ids.count;
    e->last_used_ns  = mm_now_mono_ns();
    e->lru_seq       = ++m->lru_clock;

    lease->active     = false;
    lease->runtime    = NULL;
    lease->lease_id   = 0;
    lease->generation = 0;
    lease->manager    = NULL;

    if (e->active_leases == 0) {
        pthread_cond_broadcast(&m->state_cv);

        if (!m->shutting_down &&
            e->state == TRIPI_MODEL_STATE_READY &&
            e->coalesced_waiters == 0 &&
            !e->preload_pin) {
            if ((e->pending_evict_gen != 0 && e->pending_evict_gen == e->generation) ||
                (!e->pinned && e->ttl_ms == 0)) {
                /* Off-listener slow destruction: never block lease_release() on destroy_fn! */
                mm_enqueue_destroy_locked(m, idx, /*is_eviction=*/true, /*is_ttl=*/true);
            } else if (!e->pinned && e->ttl_ms > 0) {
                pthread_cond_signal(&m->reaper_cv);
            }
        }
    }

    pthread_mutex_unlock(&m->mu);
    return TRIPI_MM_OK;
}

TriPiModelMgrStatus tripi_model_manager_unload(TriPiModelManager *mgr,
                                               const char *id_or_alias,
                                               int32_t drain_timeout_ms,
                                               char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!mgr || !id_or_alias || !id_or_alias[0]) {
        mm_set_err(err_buf, err_cap, "invalid argument to tripi_model_manager_unload");
        return TRIPI_MM_ERR_INVAL;
    }

    size_t idx = 0;
    if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) {
        mm_set_err(err_buf, err_cap, "unknown model '%s'", id_or_alias);
        return TRIPI_MM_ERR_NOT_FOUND;
    }

    uint32_t timeout_ms = (drain_timeout_ms < 0)
                        ? mgr->cfg.default_drain_timeout_ms
                        : (uint32_t)drain_timeout_ms;

    pthread_mutex_lock(&mgr->mu);
    if (mgr->shutting_down) {
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model manager is shutting down");
        return TRIPI_MM_ERR_SHUTDOWN;
    }

    MMModelEntry *e = &mgr->entries[idx];
    const TriPiCatalogModelSpec *spec = &mgr->catalog.models[idx];

    if (e->state == TRIPI_MODEL_STATE_EMPTY || e->state == TRIPI_MODEL_STATE_FAULTED) {
        TriPiModelState cur = e->state;
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model '%s' is already %s", spec->id, tripi_model_state_name(cur));
        return TRIPI_MM_ERR_ALREADY_EMPTY;
    }
    if (e->state != TRIPI_MODEL_STATE_READY) {
        TriPiModelState cur = e->state;
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model '%s' is busy (%s)", spec->id, tripi_model_state_name(cur));
        return TRIPI_MM_ERR_BUSY;
    }

    /* Transition READY -> DRAINING; reject new leases immediately */
    e->state = TRIPI_MODEL_STATE_DRAINING;
    mgr->active_ops++;
    pthread_cond_broadcast(&mgr->state_cv);

    uint64_t dl_ns = mm_deadline_ns_from_ms(mm_now_mono_ns(), timeout_ms);
    while ((e->active_leases > 0 || e->coalesced_waiters > 0) && !mgr->shutting_down) {
        if (timeout_ms == 0) break;
        struct timespec dl = mm_ns_to_timespec(dl_ns);
        int wrc = pthread_cond_timedwait(&mgr->state_cv, &mgr->mu, &dl);
        if (wrc == ETIMEDOUT) break;
    }

    if (e->active_leases > 0 || e->coalesced_waiters > 0) {
        /* Drain timed out (or shutdown interrupted) BEFORE destructive work:
         * restore old READY generation cleanly with ZERO disruption! */
        e->state = TRIPI_MODEL_STATE_READY;
        TriPiModelMgrStatus st = mgr->shutting_down ? TRIPI_MM_ERR_SHUTDOWN : TRIPI_MM_ERR_TIMEOUT;
        mm_set_err(err_buf, err_cap,
                   mgr->shutting_down
                       ? "model manager shutting down during unload drain"
                       : "unload drain timed out for model '%s' (%u active leases); old generation %" PRIu64 " restored",
                   spec->id, e->active_leases, e->generation);
        mgr->active_ops--;
        pthread_cond_broadcast(&mgr->state_cv);
        pthread_mutex_unlock(&mgr->mu);
        return st;
    }

    /* Drain complete: detach runtime & destroy strictly OUTSIDE m->mu */
    void    *rt      = e->runtime;
    void    *dev     = e->dev_handle;
    bool     has_dev = e->has_dev_handle;
    uint64_t res     = e->reserved_bytes;
    uint64_t obs     = e->observed_bytes;

    e->runtime           = NULL;
    e->dev_handle        = NULL;
    e->has_dev_handle    = false;
    e->reserved_domains  = 0u;
    e->pending_evict_gen = 0;
    e->destroying        = true;
    mgr->active_destroys++;

    pthread_mutex_unlock(&mgr->mu);

    if (rt != NULL && mgr->ops.destroy != NULL) {
        mgr->ops.destroy(spec, rt, mgr->ops.user);
    }
    if (has_dev && mgr->ops.device_release != NULL) {
        mgr->ops.device_release(spec, dev, mgr->ops.user);
    }

    pthread_mutex_lock(&mgr->mu);

    mm_release_entry_mem_locked(mgr, e, res, obs);
    e->destroying = false;
    e->state      = TRIPI_MODEL_STATE_EMPTY;
    mm_reset_entry_residency_to_spec_locked(mgr, idx);
    e->unload_count++;
    if (mgr->active_destroys > 0) mgr->active_destroys--;
    mgr->active_ops--;
    pthread_cond_broadcast(&mgr->destroy_cv);
    pthread_cond_broadcast(&mgr->state_cv);
    pthread_mutex_unlock(&mgr->mu);
    return TRIPI_MM_OK;
}

static TriPiModelMgrStatus mm_reload_impl(TriPiModelManager *mgr,
                                          size_t idx,
                                          int32_t drain_timeout_ms,
                                          bool faulted_only,
                                          uint64_t *out_new_generation,
                                          char *err_buf, size_t err_cap) {
    if (out_new_generation) *out_new_generation = 0;

    uint32_t timeout_ms = (drain_timeout_ms < 0)
                        ? mgr->cfg.default_drain_timeout_ms
                        : (uint32_t)drain_timeout_ms;

    pthread_mutex_lock(&mgr->mu);
    if (mgr->shutting_down) {
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model manager is shutting down");
        return TRIPI_MM_ERR_SHUTDOWN;
    }

    MMModelEntry *e = &mgr->entries[idx];
    const TriPiCatalogModelSpec *spec = &mgr->catalog.models[idx];

    if (faulted_only && e->state != TRIPI_MODEL_STATE_FAULTED) {
        TriPiModelState cur = e->state;
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model '%s' is %s (retry requires FAULTED)",
                   spec->id, tripi_model_state_name(cur));
        return TRIPI_MM_ERR_INVAL;
    }

    bool started_from_ready   = (e->state == TRIPI_MODEL_STATE_READY);
    bool started_from_faulted = (e->state == TRIPI_MODEL_STATE_FAULTED);
    bool started_from_empty   = (e->state == TRIPI_MODEL_STATE_EMPTY);

    if (!started_from_ready && !started_from_faulted && !started_from_empty) {
        TriPiModelState cur = e->state;
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model '%s' is busy (%s)", spec->id, tripi_model_state_name(cur));
        return TRIPI_MM_ERR_BUSY;
    }

    /* Take exclusive RELOADING ownership continuously through drain -> teardown -> recreation */
    e->state = TRIPI_MODEL_STATE_RELOADING;
    mgr->active_ops++;
    pthread_cond_broadcast(&mgr->state_cv);

    bool destroyed_old = false;

    if (started_from_ready) {
        uint64_t dl_ns = mm_deadline_ns_from_ms(mm_now_mono_ns(), timeout_ms);
        while ((e->active_leases > 0 || e->coalesced_waiters > 0) && !mgr->shutting_down) {
            if (timeout_ms == 0) break;
            struct timespec dl = mm_ns_to_timespec(dl_ns);
            int wrc = pthread_cond_timedwait(&mgr->state_cv, &mgr->mu, &dl);
            if (wrc == ETIMEDOUT) break;
        }

        if (e->active_leases > 0 || e->coalesced_waiters > 0) {
            /* Timeout BEFORE teardown: restore old READY generation with ZERO disruption! */
            e->state = TRIPI_MODEL_STATE_READY;
            TriPiModelMgrStatus st = mgr->shutting_down ? TRIPI_MM_ERR_SHUTDOWN : TRIPI_MM_ERR_TIMEOUT;
            mm_set_err(err_buf, err_cap,
                       mgr->shutting_down
                           ? "model manager shutting down during reload drain"
                           : "reload drain timed out for model '%s' (%u active leases); old generation %" PRIu64 " restored",
                       spec->id, e->active_leases, e->generation);
            mgr->active_ops--;
            pthread_cond_broadcast(&mgr->state_cv);
            pthread_mutex_unlock(&mgr->mu);
            return st;
        }

        /* Drain succeeded: teardown old runtime strictly outside m->mu while STAYING in RELOADING */
        void    *old_rt      = e->runtime;
        void    *old_dev     = e->dev_handle;
        bool     old_has_dev = e->has_dev_handle;
        uint64_t old_res     = e->reserved_bytes;
        uint64_t old_obs     = e->observed_bytes;

        e->runtime           = NULL;
        e->dev_handle        = NULL;
        e->has_dev_handle    = false;
        e->reserved_domains  = 0u;
        e->pending_evict_gen = 0;
        e->destroying        = true;
        mgr->active_destroys++;

        pthread_mutex_unlock(&mgr->mu);

        if (old_rt != NULL && mgr->ops.destroy != NULL) {
            mgr->ops.destroy(spec, old_rt, mgr->ops.user);
        }
        if (old_has_dev && mgr->ops.device_release != NULL) {
            mgr->ops.device_release(spec, old_dev, mgr->ops.user);
        }

        pthread_mutex_lock(&mgr->mu);

        mm_release_entry_mem_locked(mgr, e, old_res, old_obs);
        mm_reset_entry_residency_to_spec_locked(mgr, idx);
        e->destroying = false;
        if (mgr->active_destroys > 0) mgr->active_destroys--;
        destroyed_old = true;
        pthread_cond_broadcast(&mgr->destroy_cv);
    }

    if (mgr->shutting_down) {
        e->state = TRIPI_MODEL_STATE_EMPTY;
        mgr->active_ops--;
        pthread_cond_broadcast(&mgr->state_cv);
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model manager shutting down during reload");
        return TRIPI_MM_ERR_SHUTDOWN;
    }

    /* Recreation phase (STILL exclusively in RELOADING) */
    char load_err[256] = {0};
    TriPiModelMgrStatus st = mm_perform_load_locked(mgr, idx, load_err, sizeof(load_err));
    if (st == TRIPI_MM_OK) {
        e->reload_count++;
        mgr->total_reloads++;
        if (out_new_generation) *out_new_generation = e->generation;
    } else if (st == TRIPI_MM_ERR_SHUTDOWN) {
        e->state = TRIPI_MODEL_STATE_EMPTY;
        mm_set_err(err_buf, err_cap, "%s", load_err);
    } else {
        /* Failure AFTER teardown (or retrying FAULTED) -> FAULTED with safe resources released! */
        if (destroyed_old || started_from_faulted) {
            e->state = TRIPI_MODEL_STATE_FAULTED;
        } else {
            e->state = TRIPI_MODEL_STATE_EMPTY;
        }
        e->fault_count++;
        mgr->total_load_failures++;
        mm_copy_cstr(e->last_error, sizeof(e->last_error), load_err);
        mm_set_err(err_buf, err_cap, "%s", load_err);
    }

    mgr->active_ops--;
    pthread_cond_broadcast(&mgr->state_cv);
    pthread_mutex_unlock(&mgr->mu);
    return st;
}

TriPiModelMgrStatus tripi_model_manager_reload(TriPiModelManager *mgr,
                                               const char *id_or_alias,
                                               int32_t drain_timeout_ms,
                                               uint64_t *out_new_generation,
                                               char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!mgr || !id_or_alias || !id_or_alias[0]) {
        mm_set_err(err_buf, err_cap, "invalid argument to tripi_model_manager_reload");
        return TRIPI_MM_ERR_INVAL;
    }
    size_t idx = 0;
    if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) {
        mm_set_err(err_buf, err_cap, "unknown model '%s'", id_or_alias);
        return TRIPI_MM_ERR_NOT_FOUND;
    }
    return mm_reload_impl(mgr, idx, drain_timeout_ms, /*faulted_only=*/false,
                          out_new_generation, err_buf, err_cap);
}

TriPiModelMgrStatus tripi_model_manager_retry(TriPiModelManager *mgr,
                                              const char *id_or_alias,
                                              uint64_t *out_new_generation,
                                              char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!mgr || !id_or_alias || !id_or_alias[0]) {
        mm_set_err(err_buf, err_cap, "invalid argument to tripi_model_manager_retry");
        return TRIPI_MM_ERR_INVAL;
    }
    size_t idx = 0;
    if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) {
        mm_set_err(err_buf, err_cap, "unknown model '%s'", id_or_alias);
        return TRIPI_MM_ERR_NOT_FOUND;
    }
    return mm_reload_impl(mgr, idx, -1, /*faulted_only=*/true,
                          out_new_generation, err_buf, err_cap);
}

TriPiModelMgrStatus tripi_model_manager_reset_fault(TriPiModelManager *mgr,
                                                    const char *id_or_alias,
                                                    char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!mgr || !id_or_alias || !id_or_alias[0]) {
        mm_set_err(err_buf, err_cap, "invalid argument to tripi_model_manager_reset_fault");
        return TRIPI_MM_ERR_INVAL;
    }
    size_t idx = 0;
    if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) {
        mm_set_err(err_buf, err_cap, "unknown model '%s'", id_or_alias);
        return TRIPI_MM_ERR_NOT_FOUND;
    }
    pthread_mutex_lock(&mgr->mu);
    if (mgr->shutting_down) {
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model manager is shutting down");
        return TRIPI_MM_ERR_SHUTDOWN;
    }
    MMModelEntry *e = &mgr->entries[idx];
    if (e->state != TRIPI_MODEL_STATE_FAULTED) {
        TriPiModelState cur = e->state;
        pthread_mutex_unlock(&mgr->mu);
        mm_set_err(err_buf, err_cap, "model '%s' is %s (not FAULTED)",
                   mgr->catalog.models[idx].id, tripi_model_state_name(cur));
        return TRIPI_MM_ERR_INVAL;
    }
    e->state         = TRIPI_MODEL_STATE_EMPTY;
    e->last_error[0] = '\0';
    pthread_cond_broadcast(&mgr->state_cv);
    pthread_mutex_unlock(&mgr->mu);
    return TRIPI_MM_OK;
}

static void mm_fill_keep_alive_result_locked(const MMModelEntry *e,
                                             bool eviction_enqueued,
                                             bool ignored_stale_gen,
                                             bool overridden_sticky_zero,
                                             TriPiKeepAliveResult *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!e) return;
    bool pe = eviction_enqueued ||
              (e->pending_evict_gen != 0 && e->pending_evict_gen == e->generation);
    out->state                     = e->state;
    out->generation                = e->generation;
    out->pending_evict             = pe;
    out->pinned                    = pe ? false : e->pinned;
    out->effective_ttl_ms          = pe ? 0LL : e->ttl_ms;
    out->eviction_enqueued         = eviction_enqueued;
    out->ignored_stale_generation  = ignored_stale_gen;
    out->overridden_by_sticky_zero = overridden_sticky_zero;
}

static TriPiModelMgrStatus mm_check_keep_alive_policy_locked(
    const MMModelEntry *e,
    const TriPiCatalogModelSpec *spec,
    int64_t ttl_ms,
    const TriPiKeepAlivePolicyCtx *policy,
    char *err_buf, size_t err_cap
) {
    if (!policy || !policy->shared_scoped_deployment || policy->has_policy_mutation_scope) {
        return TRIPI_MM_OK;
    }
    const char *mid = (spec && spec->id) ? spec->id : "(unknown)";
    if (ttl_ms == 0LL) {
        mm_set_err(err_buf, err_cap,
                   "evicting shared model '%s' (keep_alive=0) requires explicit admin/policy-mutation scope",
                   mid);
        return TRIPI_MM_ERR_FORBIDDEN;
    }
    if (ttl_ms < 0LL) {
        mm_set_err(err_buf, err_cap,
                   "pinning shared model '%s' (keep_alive=-1) requires explicit admin/policy-mutation scope",
                   mid);
        return TRIPI_MM_ERR_FORBIDDEN;
    }
    if (e && e->pinned) {
        mm_set_err(err_buf, err_cap,
                   "unpinning shared model '%s' requires explicit admin/policy-mutation scope",
                   mid);
        return TRIPI_MM_ERR_FORBIDDEN;
    }
    return TRIPI_MM_OK;
}

static TriPiModelMgrStatus mm_apply_keep_alive_locked(
    TriPiModelManager *mgr,
    size_t idx,
    uint64_t target_generation,
    int64_t ttl_ms,
    const TriPiKeepAlivePolicyCtx *policy,
    bool allow_empty_zero_config,
    TriPiKeepAliveResult *out_res,
    char *err_buf, size_t err_cap
) {
    MMModelEntry *e = &mgr->entries[idx];
    const TriPiCatalogModelSpec *spec = &mgr->catalog.models[idx];

    if (mgr->shutting_down) {
        mm_fill_keep_alive_result_locked(e, false, false, false, out_res);
        mm_set_err(err_buf, err_cap, "model manager is shutting down");
        return TRIPI_MM_ERR_SHUTDOWN;
    }
    if (ttl_ms < -1LL || ttl_ms > TRIPI_CATALOG_MAX_TTL_S * 1000LL) {
        mm_fill_keep_alive_result_locked(e, false, false, false, out_res);
        mm_set_err(err_buf, err_cap, "ttl_ms %" PRId64 " out of range", ttl_ms);
        return TRIPI_MM_ERR_INVAL;
    }

    TriPiModelMgrStatus pst = mm_check_keep_alive_policy_locked(e, spec, ttl_ms, policy, err_buf, err_cap);
    if (pst != TRIPI_MM_OK) {
        mm_fill_keep_alive_result_locked(e, false, false, false, out_res);
        return pst;
    }

    if (target_generation != 0u) {
        if (e->state != TRIPI_MODEL_STATE_READY || e->generation != target_generation) {
            mm_fill_keep_alive_result_locked(e, false, true, false, out_res);
            mm_set_err(err_buf, err_cap,
                       "stale generation %" PRIu64 " ignored for model '%s' (current %" PRIu64 ", state %s)",
                       target_generation, spec->id, e->generation, tripi_model_state_name(e->state));
            return TRIPI_MM_ERR_STALE_LEASE;
        }
    } else {
        if (e->state == TRIPI_MODEL_STATE_EMPTY || e->state == TRIPI_MODEL_STATE_FAULTED) {
            if (ttl_ms < 0LL) {
                e->pinned            = true;
                e->ttl_ms            = -1LL;
                e->pending_evict_gen = 0;
            } else if (ttl_ms > 0LL) {
                e->pinned            = false;
                e->ttl_ms            = ttl_ms;
                e->pending_evict_gen = 0;
            } else if (allow_empty_zero_config) {
                e->pinned            = false;
                e->ttl_ms            = 0LL;
                e->pending_evict_gen = 0;
            }
            mm_fill_keep_alive_result_locked(e, false, false, false, out_res);
            pthread_cond_broadcast(&mgr->state_cv);
            return TRIPI_MM_OK;
        }
        if (e->state == TRIPI_MODEL_STATE_DRAINING) {
            mm_fill_keep_alive_result_locked(e, false, false, false, out_res);
            if (ttl_ms == 0LL) {
                return TRIPI_MM_OK;
            }
            mm_set_err(err_buf, err_cap, "model '%s' is DRAINING", spec->id);
            return TRIPI_MM_ERR_DRAINING;
        }
        if (e->state == TRIPI_MODEL_STATE_LOADING || e->state == TRIPI_MODEL_STATE_RELOADING) {
            mm_fill_keep_alive_result_locked(e, false, false, false, out_res);
            mm_set_err(err_buf, err_cap, "model '%s' is busy (%s)",
                       spec->id, tripi_model_state_name(e->state));
            return TRIPI_MM_ERR_BUSY;
        }
    }

    /* Entry is READY (and generation matches when target_generation != 0) */
    bool eviction_enqueued = false;
    bool overridden_sticky = false;

    if (ttl_ms == 0LL) {
        /* Sticky immediate eviction on THIS generation only (never poisons replacement gen!) */
        e->pending_evict_gen = e->generation;
        if (!e->preload_pin && e->active_leases == 0 && e->coalesced_waiters == 0) {
            mm_enqueue_destroy_locked(mgr, idx, /*is_eviction=*/true, /*is_ttl=*/true);
            eviction_enqueued = true;
        }
    } else if (e->pending_evict_gen != 0 && e->pending_evict_gen == e->generation) {
        /* Sticky 0 already active on this generation: overlapping positive/pinned policies MUST NOT clear it! */
        overridden_sticky = true;
    } else if (ttl_ms < 0LL) {
        e->pinned       = true;
        e->ttl_ms       = -1LL;
        e->last_used_ns = mm_now_mono_ns();
    } else {
        e->pinned       = false;
        e->ttl_ms       = ttl_ms;
        e->last_used_ns = mm_now_mono_ns();
        if (e->active_leases == 0) {
            pthread_cond_signal(&mgr->reaper_cv);
        }
    }

    mm_fill_keep_alive_result_locked(e, eviction_enqueued, false, overridden_sticky, out_res);
    pthread_cond_broadcast(&mgr->state_cv);
    return TRIPI_MM_OK;
}

TriPiModelMgrStatus tripi_model_manager_check_keep_alive_policy(
    TriPiModelManager *mgr,
    const char *id_or_alias,
    int64_t ttl_ms,
    const TriPiKeepAlivePolicyCtx *policy,
    char *err_buf, size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (ttl_ms < -1LL || ttl_ms > TRIPI_CATALOG_MAX_TTL_S * 1000LL) {
        mm_set_err(err_buf, err_cap, "ttl_ms %" PRId64 " out of range", ttl_ms);
        return TRIPI_MM_ERR_INVAL;
    }
    if (!policy || !policy->shared_scoped_deployment || policy->has_policy_mutation_scope) {
        return TRIPI_MM_OK;
    }
    if (mgr && id_or_alias && id_or_alias[0]) {
        size_t idx = 0u;
        if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) {
            mm_set_err(err_buf, err_cap, "unknown model '%s'", id_or_alias);
            return TRIPI_MM_ERR_NOT_FOUND;
        }
        pthread_mutex_lock(&mgr->mu);
        TriPiModelMgrStatus st = mm_check_keep_alive_policy_locked(
            &mgr->entries[idx], &mgr->catalog.models[idx], ttl_ms, policy, err_buf, err_cap);
        pthread_mutex_unlock(&mgr->mu);
        return st;
    }
    return mm_check_keep_alive_policy_locked(NULL, NULL, ttl_ms, policy, err_buf, err_cap);
}

TriPiModelMgrStatus tripi_model_manager_apply_keep_alive_ms(
    TriPiModelManager *mgr,
    const char *id_or_alias,
    uint64_t target_generation,
    int64_t ttl_ms,
    const TriPiKeepAlivePolicyCtx *policy,
    TriPiKeepAliveResult *out_res,
    char *err_buf, size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!mgr || !id_or_alias || !id_or_alias[0]) {
        mm_set_err(err_buf, err_cap, "invalid argument to tripi_model_manager_apply_keep_alive");
        return TRIPI_MM_ERR_INVAL;
    }
    size_t idx = 0u;
    if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) {
        mm_set_err(err_buf, err_cap, "unknown model '%s'", id_or_alias);
        return TRIPI_MM_ERR_NOT_FOUND;
    }
    pthread_mutex_lock(&mgr->mu);
    TriPiModelMgrStatus st = mm_apply_keep_alive_locked(
        mgr, idx, target_generation, ttl_ms, policy,
        /*allow_empty_zero_config=*/false, out_res, err_buf, err_cap);
    pthread_mutex_unlock(&mgr->mu);
    return st;
}

TriPiModelMgrStatus tripi_model_manager_apply_keep_alive(
    TriPiModelManager *mgr,
    const char *id_or_alias,
    uint64_t target_generation,
    int64_t ttl_seconds,
    const TriPiKeepAlivePolicyCtx *policy,
    TriPiKeepAliveResult *out_res,
    char *err_buf, size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (ttl_seconds < -1LL || ttl_seconds > TRIPI_CATALOG_MAX_TTL_S) {
        mm_set_err(err_buf, err_cap, "ttl_seconds %" PRId64 " out of range", ttl_seconds);
        return TRIPI_MM_ERR_INVAL;
    }
    int64_t ttl_ms = (ttl_seconds < 0LL) ? -1LL : (ttl_seconds * 1000LL);
    return tripi_model_manager_apply_keep_alive_ms(
        mgr, id_or_alias, target_generation, ttl_ms, policy, out_res, err_buf, err_cap);
}

TriPiModelMgrStatus tripi_model_manager_apply_keep_alive_and_release_ms(
    TriPiModelLease *lease,
    int64_t ttl_ms,
    const TriPiKeepAlivePolicyCtx *policy,
    TriPiKeepAliveResult *out_res,
    char *err_buf, size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!lease || !lease->active || !lease->manager || lease->lease_id == 0u) {
        if (lease) {
            lease->active   = false;
            lease->runtime  = NULL;
            lease->lease_id = 0u;
        }
        mm_set_err(err_buf, err_cap, "invalid or inactive model lease");
        return TRIPI_MM_ERR_STALE_LEASE;
    }

    TriPiModelManager *m = lease->manager;
    size_t   idx         = lease->entry_index;
    uint64_t gen         = lease->generation;
    uint64_t lid         = lease->lease_id;

    pthread_mutex_lock(&m->mu);

    if (idx >= m->n_entries) {
        m->total_stale_lease_rejections++;
        pthread_mutex_unlock(&m->mu);
        lease->active     = false;
        lease->runtime    = NULL;
        lease->lease_id   = 0u;
        lease->generation = 0u;
        lease->manager    = NULL;
        mm_set_err(err_buf, err_cap, "lease entry_index out of range");
        return TRIPI_MM_ERR_INVAL;
    }

    MMModelEntry *e = &m->entries[idx];
    const TriPiCatalogModelSpec *spec = &m->catalog.models[idx];

    /* Generation check FIRST: never mutate or decrement a newer generation! */
    if (e->generation != gen || gen == 0u) {
        m->total_stale_lease_rejections++;
        mm_fill_keep_alive_result_locked(e, false, true, false, out_res);
        pthread_mutex_unlock(&m->mu);
        lease->active     = false;
        lease->runtime    = NULL;
        lease->lease_id   = 0u;
        lease->generation = 0u;
        lease->manager    = NULL;
        mm_set_err(err_buf, err_cap, "stale lease generation");
        return TRIPI_MM_ERR_STALE_LEASE;
    }

    if (!mm_lease_set_remove(&e->lease_ids, lid)) {
        m->total_duplicate_lease_rejections++;
        mm_fill_keep_alive_result_locked(e, false, true, false, out_res);
        pthread_mutex_unlock(&m->mu);
        lease->active     = false;
        lease->runtime    = NULL;
        lease->lease_id   = 0u;
        lease->generation = 0u;
        lease->manager    = NULL;
        mm_set_err(err_buf, err_cap, "duplicate lease release rejected");
        return TRIPI_MM_ERR_STALE_LEASE;
    }

    /* Lease is now released atomically under m->mu */
    e->active_leases  = (uint32_t)e->lease_ids.count;
    e->last_used_ns   = mm_now_mono_ns();
    e->lru_seq        = ++m->lru_clock;

    lease->active     = false;
    lease->runtime    = NULL;
    lease->lease_id   = 0u;
    lease->generation = 0u;
    lease->manager    = NULL;

    /* Apply keep_alive policy atomically under the SAME mutex hold */
    TriPiModelMgrStatus ret = TRIPI_MM_OK;
    bool overridden_sticky  = false;
    bool eviction_enqueued  = false;

    if (ttl_ms < -1LL || ttl_ms > TRIPI_CATALOG_MAX_TTL_S * 1000LL) {
        mm_set_err(err_buf, err_cap, "ttl_ms %" PRId64 " out of range", ttl_ms);
        ret = TRIPI_MM_ERR_INVAL;
    } else {
        TriPiModelMgrStatus pst = mm_check_keep_alive_policy_locked(
            e, spec, ttl_ms, policy, err_buf, err_cap);
        if (pst != TRIPI_MM_OK) {
            ret = pst;
        } else if (e->state == TRIPI_MODEL_STATE_READY) {
            if (ttl_ms == 0LL) {
                e->pending_evict_gen = e->generation;
            } else if (e->pending_evict_gen != 0 && e->pending_evict_gen == e->generation) {
                overridden_sticky = true;
            } else if (ttl_ms < 0LL) {
                e->pinned = true;
                e->ttl_ms = -1LL;
            } else {
                e->pinned = false;
                e->ttl_ms = ttl_ms;
            }
        }
    }

    /* Final matching lease release trigger */
    if (e->active_leases == 0) {
        pthread_cond_broadcast(&m->state_cv);
        if (!m->shutting_down &&
            e->state == TRIPI_MODEL_STATE_READY &&
            e->coalesced_waiters == 0 &&
            !e->preload_pin) {
            if ((e->pending_evict_gen != 0 && e->pending_evict_gen == e->generation) ||
                (!e->pinned && e->ttl_ms == 0LL)) {
                mm_enqueue_destroy_locked(m, idx, /*is_eviction=*/true, /*is_ttl=*/true);
                eviction_enqueued = true;
            } else if (!e->pinned && e->ttl_ms > 0LL) {
                pthread_cond_signal(&m->reaper_cv);
            }
        }
    }

    mm_fill_keep_alive_result_locked(e, eviction_enqueued, false, overridden_sticky, out_res);
    pthread_mutex_unlock(&m->mu);
    return ret;
}

TriPiModelMgrStatus tripi_model_manager_apply_keep_alive_and_release(
    TriPiModelLease *lease,
    int64_t ttl_seconds,
    const TriPiKeepAlivePolicyCtx *policy,
    TriPiKeepAliveResult *out_res,
    char *err_buf, size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (ttl_seconds < -1LL || ttl_seconds > TRIPI_CATALOG_MAX_TTL_S) {
        /* Release valid lease so caller never leaks even on invalid ttl_seconds */
        if (lease && lease->active) (void)tripi_model_lease_release(lease);
        mm_set_err(err_buf, err_cap, "ttl_seconds %" PRId64 " out of range", ttl_seconds);
        return TRIPI_MM_ERR_INVAL;
    }
    int64_t ttl_ms = (ttl_seconds < 0LL) ? -1LL : (ttl_seconds * 1000LL);
    return tripi_model_manager_apply_keep_alive_and_release_ms(
        lease, ttl_ms, policy, out_res, err_buf, err_cap);
}

TriPiModelMgrStatus tripi_model_manager_set_residency_ms(TriPiModelManager *mgr,
                                                         const char *id_or_alias,
                                                         int64_t ttl_ms,
                                                         char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!mgr || !id_or_alias || !id_or_alias[0]) {
        mm_set_err(err_buf, err_cap, "invalid argument to tripi_model_manager_set_residency_ms");
        return TRIPI_MM_ERR_INVAL;
    }
    if (ttl_ms < -1LL || ttl_ms > TRIPI_CATALOG_MAX_TTL_S * 1000LL) {
        mm_set_err(err_buf, err_cap, "ttl_ms %" PRId64 " out of range", ttl_ms);
        return TRIPI_MM_ERR_INVAL;
    }
    size_t idx = 0;
    if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) {
        mm_set_err(err_buf, err_cap, "unknown model '%s'", id_or_alias);
        return TRIPI_MM_ERR_NOT_FOUND;
    }

    pthread_mutex_lock(&mgr->mu);
    TriPiModelMgrStatus st = mm_apply_keep_alive_locked(
        mgr, idx, /*target_generation=*/0u, ttl_ms, /*policy=*/NULL,
        /*allow_empty_zero_config=*/true, /*out_res=*/NULL, err_buf, err_cap);
    pthread_mutex_unlock(&mgr->mu);
    return st;
}

TriPiModelMgrStatus tripi_model_manager_set_residency(TriPiModelManager *mgr,
                                                      const char *id_or_alias,
                                                      int64_t ttl_seconds,
                                                      char *err_buf, size_t err_cap) {
    if (ttl_seconds < -1LL || ttl_seconds > TRIPI_CATALOG_MAX_TTL_S) {
        mm_set_err(err_buf, err_cap, "ttl_seconds %" PRId64 " out of range", ttl_seconds);
        return TRIPI_MM_ERR_INVAL;
    }
    int64_t ttl_ms = (ttl_seconds < 0) ? -1LL : (ttl_seconds * 1000LL);
    return tripi_model_manager_set_residency_ms(mgr, id_or_alias, ttl_ms, err_buf, err_cap);
}

TriPiModelMgrStatus tripi_model_manager_update_observed_bytes(TriPiModelManager *mgr,
                                                              size_t entry_index,
                                                              uint64_t generation,
                                                              uint64_t observed_bytes) {
    if (!mgr || entry_index >= mgr->n_entries || generation == 0) {
        return TRIPI_MM_ERR_INVAL;
    }
    pthread_mutex_lock(&mgr->mu);
    MMModelEntry *e = &mgr->entries[entry_index];
    if (e->state != TRIPI_MODEL_STATE_READY || e->generation != generation) {
        pthread_mutex_unlock(&mgr->mu);
        return TRIPI_MM_ERR_STALE_LEASE;
    }

    uint64_t old_obs = e->observed_bytes;
    if (mgr->total_observed_bytes >= old_obs) {
        mgr->total_observed_bytes -= old_obs;
    } else {
        mgr->total_observed_bytes = mgr->server_headroom_bytes;
    }
    e->observed_bytes = observed_bytes;
    if (observed_bytes > e->observed_high_water_bytes) {
        e->observed_high_water_bytes = observed_bytes;
    }
    if (mm_add_u64_checked(mgr->total_observed_bytes, observed_bytes, &mgr->total_observed_bytes) != 0) {
        mgr->total_observed_bytes = UINT64_MAX;
    }
    if (mgr->total_observed_bytes > mgr->observed_high_water_bytes) {
        mgr->observed_high_water_bytes = mgr->total_observed_bytes;
    }
    if (observed_bytes > e->steady_reserved_bytes) {
        mgr->ram_overrun_count++;
    }
    pthread_mutex_unlock(&mgr->mu);
    return TRIPI_MM_OK;
}

size_t tripi_model_manager_reap_expired(TriPiModelManager *mgr) {
    if (!mgr) return 0;
    pthread_mutex_lock(&mgr->mu);
    size_t n = 0;
    if (!mgr->shutting_down) {
        n = mm_reap_expired_scan_locked(mgr, mm_now_mono_ns(), NULL);
    }
    pthread_mutex_unlock(&mgr->mu);
    return n;
}

TriPiModelMgrStatus tripi_model_manager_wait_destroys(TriPiModelManager *mgr,
                                                      int32_t timeout_ms) {
    if (!mgr) return TRIPI_MM_ERR_INVAL;
    pthread_mutex_lock(&mgr->mu);
    if (timeout_ms < 0) {
        while (mgr->active_destroys > 0) {
            (void)pthread_cond_wait(&mgr->destroy_cv, &mgr->mu);
        }
    } else if (timeout_ms == 0) {
        /* non-blocking check */
    } else {
        uint64_t dl_ns = mm_deadline_ns_from_ms(mm_now_mono_ns(), (uint32_t)timeout_ms);
        while (mgr->active_destroys > 0) {
            struct timespec dl = mm_ns_to_timespec(dl_ns);
            int wrc = pthread_cond_timedwait(&mgr->destroy_cv, &mgr->mu, &dl);
            if (wrc == ETIMEDOUT) break;
        }
    }
    TriPiModelMgrStatus st = (mgr->active_destroys == 0) ? TRIPI_MM_OK : TRIPI_MM_ERR_TIMEOUT;
    pthread_mutex_unlock(&mgr->mu);
    return st;
}

TriPiModelMgrStatus tripi_model_manager_snapshot_by_index(TriPiModelManager *mgr,
                                                          size_t entry_index,
                                                          TriPiModelSnapshot *out) {
    if (!mgr || !out) return TRIPI_MM_ERR_INVAL;
    if (entry_index >= mgr->n_entries) return TRIPI_MM_ERR_NOT_FOUND;
    pthread_mutex_lock(&mgr->mu);
    mm_fill_snapshot_locked(mgr, entry_index, out);
    pthread_mutex_unlock(&mgr->mu);
    return TRIPI_MM_OK;
}

TriPiModelMgrStatus tripi_model_manager_snapshot(TriPiModelManager *mgr,
                                                 const char *id_or_alias,
                                                 TriPiModelSnapshot *out) {
    if (!mgr || !id_or_alias || !id_or_alias[0] || !out) return TRIPI_MM_ERR_INVAL;
    size_t idx = 0;
    if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) {
        return TRIPI_MM_ERR_NOT_FOUND;
    }
    return tripi_model_manager_snapshot_by_index(mgr, idx, out);
}

size_t tripi_model_manager_snapshot_all(TriPiModelManager *mgr,
                                        TriPiModelSnapshot *out,
                                        size_t cap) {
    if (!mgr) return 0;
    pthread_mutex_lock(&mgr->mu);
    size_t n = mgr->n_entries;
    if (out && cap > 0) {
        size_t copy_n = (n < cap) ? n : cap;
        for (size_t i = 0; i < copy_n; i++) {
            mm_fill_snapshot_locked(mgr, i, &out[i]);
        }
    }
    pthread_mutex_unlock(&mgr->mu);
    return n;
}

TriPiModelMgrStatus tripi_model_manager_stats(TriPiModelManager *mgr,
                                              TriPiModelManagerStats *out) {
    if (!mgr || !out) return TRIPI_MM_ERR_INVAL;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&mgr->mu);
    out->n_models                        = mgr->n_entries;
    out->ram_budget_bytes                = mgr->ram_budget_bytes;
    out->server_headroom_bytes           = mgr->server_headroom_bytes;
    out->total_reserved_bytes            = mgr->total_reserved_bytes;
    out->reserved_high_water_bytes       = mgr->reserved_high_water_bytes;
    out->total_observed_bytes            = mgr->total_observed_bytes;
    out->observed_high_water_bytes       = mgr->observed_high_water_bytes;
    out->ram_overrun_count               = mgr->ram_overrun_count;
    out->pending_destroys                = mgr->active_destroys;
    out->total_loads                     = mgr->total_loads;
    out->total_load_failures             = mgr->total_load_failures;
    out->total_evictions                 = mgr->total_evictions;
    out->total_lru_evictions             = mgr->total_lru_evictions;
    out->total_ttl_evictions             = mgr->total_ttl_evictions;
    out->total_reloads                   = mgr->total_reloads;
    out->total_capacity_rejections       = mgr->total_capacity_rejections;
    out->total_device_rejections         = mgr->total_device_rejections;
    out->total_stale_lease_rejections    = mgr->total_stale_lease_rejections;
    out->total_duplicate_lease_rejections = mgr->total_duplicate_lease_rejections;
    out->shutting_down                   = mgr->shutting_down;

    for (size_t i = 0; i < mgr->n_entries; i++) {
        const MMModelEntry *e = &mgr->entries[i];
        out->total_active_leases += e->active_leases;
        switch (e->state) {
            case TRIPI_MODEL_STATE_EMPTY:     out->empty_count++;     break;
            case TRIPI_MODEL_STATE_LOADING:   out->loading_count++;   break;
            case TRIPI_MODEL_STATE_READY:     out->ready_count++;     break;
            case TRIPI_MODEL_STATE_DRAINING:  out->draining_count++;  break;
            case TRIPI_MODEL_STATE_RELOADING: out->reloading_count++; break;
            case TRIPI_MODEL_STATE_FAULTED:   out->faulted_count++;   break;
        }
    }
    pthread_mutex_unlock(&mgr->mu);
    return TRIPI_MM_OK;
}

size_t tripi_model_manager_model_count(const TriPiModelManager *mgr) {
    return mgr ? mgr->n_entries : 0;
}

const TriPiCatalogModelSpec *tripi_model_manager_spec_by_index(const TriPiModelManager *mgr,
                                                               size_t entry_index) {
    if (!mgr || entry_index >= mgr->n_entries) return NULL;
    return &mgr->catalog.models[entry_index];
}

const TriPiCatalogModelSpec *tripi_model_manager_spec_find(const TriPiModelManager *mgr,
                                                           const char *id_or_alias,
                                                           size_t *out_index) {
    if (!mgr || !id_or_alias || !id_or_alias[0]) return NULL;
    size_t idx = 0;
    if (tripi_model_catalog_find_index(&mgr->catalog, id_or_alias, &idx) != 0) return NULL;
    if (out_index) *out_index = idx;
    return &mgr->catalog.models[idx];
}

TriPiModelMgrStatus tripi_model_manager_shutdown(TriPiModelManager *mgr,
                                                 int32_t drain_timeout_ms) {
    if (!mgr) return TRIPI_MM_ERR_INVAL;

    uint32_t timeout_ms = (drain_timeout_ms < 0)
                        ? mgr->cfg.shutdown_drain_timeout_ms
                        : (uint32_t)drain_timeout_ms;

    pthread_mutex_lock(&mgr->mu);

    if (mgr->shutdown_complete) {
        pthread_mutex_unlock(&mgr->mu);
        return TRIPI_MM_OK;
    }

    /* Serialize concurrent shutdown callers */
    while (mgr->shutdown_in_progress) {
        (void)pthread_cond_wait(&mgr->state_cv, &mgr->mu);
    }
    if (mgr->shutdown_complete) {
        pthread_mutex_unlock(&mgr->mu);
        return TRIPI_MM_OK;
    }
    mgr->shutdown_in_progress = true;

    /* Phase 1: Stop all new acquisitions & transitions, wake all waiters */
    mgr->shutting_down = true;
    pthread_cond_broadcast(&mgr->state_cv);
    pthread_cond_broadcast(&mgr->reaper_cv);
    pthread_cond_broadcast(&mgr->destroy_cv);

    /* Phase 2: Join TTL reaper thread outside lock */
    if (mgr->reaper_started && !mgr->reaper_joined) {
        pthread_mutex_unlock(&mgr->mu);
        (void)pthread_join(mgr->reaper_thread, NULL);
        pthread_mutex_lock(&mgr->mu);
        mgr->reaper_joined = true;
    }

    /* Phase 3: Bounded drain wait for active leases (SEPARATE from loader/device completion!) */
    uint64_t dl_ns = mm_deadline_ns_from_ms(mm_now_mono_ns(), timeout_ms);
    while (mm_total_active_leases_locked(mgr) > 0) {
        if (timeout_ms == 0) break;
        struct timespec dl = mm_ns_to_timespec(dl_ns);
        int wrc = pthread_cond_timedwait(&mgr->state_cv, &mgr->mu, &dl);
        if (wrc == ETIMEDOUT) break;
    }

    /* Phase 4: Wait (unbounded) for ALL in-progress loaders, coalesced waiters,
     * unloaders, reloaders, and preloaders to finish cleanly (NEVER forcibly cancel a loader!) */
    while (mgr->active_ops > 0) {
        (void)pthread_cond_wait(&mgr->state_cv, &mgr->mu);
    }

    /* Phase 5: Enqueue all remaining idle READY runtimes for teardown & wait for ALL destroys */
    for (size_t i = 0; i < mgr->n_entries; i++) {
        MMModelEntry *e = &mgr->entries[i];
        if (e->state == TRIPI_MODEL_STATE_READY && e->active_leases == 0 && !e->destroying) {
            mm_enqueue_destroy_locked(mgr, i, /*is_eviction=*/false, /*is_ttl=*/false);
        }
    }
    while (mgr->active_destroys > 0) {
        (void)pthread_cond_wait(&mgr->destroy_cv, &mgr->mu);
    }

    uint32_t remaining_leases = mm_total_active_leases_locked(mgr);
    if (remaining_leases > 0) {
        /* Do NOT free runtimes with live active leases; allow caller to release & retry shutdown */
        mgr->shutdown_in_progress = false;
        pthread_cond_broadcast(&mgr->state_cv);
        pthread_mutex_unlock(&mgr->mu);
        return TRIPI_MM_ERR_TIMEOUT;
    }

    /* Phase 6: Stop and join off-listener destructor thread */
    if (mgr->destructor_started && !mgr->destructor_joined) {
        mgr->stop_destructor = true;
        pthread_cond_broadcast(&mgr->destroy_cv);
        pthread_mutex_unlock(&mgr->mu);
        (void)pthread_join(mgr->destructor_thread, NULL);
        pthread_mutex_lock(&mgr->mu);
        mgr->destructor_joined = true;
    }

    mgr->shutdown_complete    = true;
    mgr->shutdown_in_progress = false;
    pthread_cond_broadcast(&mgr->state_cv);
    pthread_mutex_unlock(&mgr->mu);
    return TRIPI_MM_OK;
}

void tripi_model_manager_destroy(TriPiModelManager *mgr) {
    if (!mgr) return;

    (void)tripi_model_manager_shutdown(mgr, -1);

    /* Deterministic cleanup even if shutdown drain timed out on an abandoned lease:
     * finish all in-flight ops/destroys, reclaim any remaining runtimes + device
     * handles cleanly (destroy strictly before device_release), then join all
     * background threads before tearing down synchronization primitives & heap. */
    pthread_mutex_lock(&mgr->mu);
    mgr->shutting_down = true;
    pthread_cond_broadcast(&mgr->reaper_cv);
    pthread_cond_broadcast(&mgr->destroy_cv);
    pthread_cond_broadcast(&mgr->state_cv);

    while (mgr->active_ops > 0) {
        (void)pthread_cond_wait(&mgr->state_cv, &mgr->mu);
    }
    while (mgr->active_destroys > 0) {
        (void)pthread_cond_wait(&mgr->destroy_cv, &mgr->mu);
    }

    for (size_t i = 0; i < mgr->n_entries; i++) {
        MMModelEntry *e = &mgr->entries[i];
        if (e->runtime != NULL || e->has_dev_handle) {
            void    *rt      = e->runtime;
            void    *dev     = e->dev_handle;
            bool     has_dev = e->has_dev_handle;
            uint64_t res     = e->reserved_bytes;
            uint64_t obs     = e->observed_bytes;
            const TriPiCatalogModelSpec *sp = &mgr->catalog.models[i];

            e->runtime           = NULL;
            e->dev_handle        = NULL;
            e->has_dev_handle    = false;
            e->reserved_domains  = 0u;
            e->pending_evict_gen = 0;
            e->active_leases     = 0;
            e->lease_ids.count   = 0;
            e->destroying        = true;
            e->state             = TRIPI_MODEL_STATE_DRAINING;
            pthread_mutex_unlock(&mgr->mu);

            if (rt != NULL && mgr->ops.destroy != NULL) {
                mgr->ops.destroy(sp, rt, mgr->ops.user);
            }
            if (has_dev && mgr->ops.device_release != NULL) {
                mgr->ops.device_release(sp, dev, mgr->ops.user);
            }

            pthread_mutex_lock(&mgr->mu);
            mm_release_entry_mem_locked(mgr, e, res, obs);
            e->destroying = false;
            e->state      = TRIPI_MODEL_STATE_EMPTY;
        }
    }

    bool need_reaper_join = (mgr->reaper_started && !mgr->reaper_joined);
    bool need_dest_join   = (mgr->destructor_started && !mgr->destructor_joined);
    mgr->stop_destructor  = true;
    pthread_cond_broadcast(&mgr->reaper_cv);
    pthread_cond_broadcast(&mgr->destroy_cv);
    pthread_cond_broadcast(&mgr->state_cv);
    pthread_mutex_unlock(&mgr->mu);

    if (need_reaper_join) {
        (void)pthread_join(mgr->reaper_thread, NULL);
        mgr->reaper_joined = true;
    }
    if (need_dest_join) {
        (void)pthread_join(mgr->destructor_thread, NULL);
        mgr->destructor_joined = true;
    }

    for (size_t i = 0; i < mgr->n_entries; i++) {
        mm_lease_set_free(&mgr->entries[i].lease_ids);
    }
    tripi_model_catalog_free(&mgr->catalog);

    /* Destroy synchronization primitives LAST */
    pthread_cond_destroy(&mgr->destroy_cv);
    pthread_cond_destroy(&mgr->reaper_cv);
    pthread_cond_destroy(&mgr->state_cv);
    pthread_mutex_destroy(&mgr->mu);
    free(mgr);
}
