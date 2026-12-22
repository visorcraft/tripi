/*
 * tripi_model_manager.c - Owned Model Catalog Configuration & Strict Parser (S3).
 *
 * Built strictly on tripi_strict_cfg.{h,c} (A5) with zero engine DSO link dependency.
 * Every parsed or synthesized string is individually heap-allocated and owned by its
 * TriPiCatalogModelSpec so freeing source JSON or moving structs never dangles a pointer.
 */
#define _GNU_SOURCE
#include "tripi_model_manager.h"

#include <ctype.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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
    bool saw_n_threads = false, saw_tmax = false, saw_kv_type = false;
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
    if (saw_n_threads) sp->explicit_mask |= TRIPI_SPEC_EXP_N_THREADS;
    if (saw_tmax)      sp->explicit_mask |= TRIPI_SPEC_EXP_TMAX;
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
