/*
 * tripi_strict_cfg.c - Shared Strict JSON Configuration Reader (A5: auth H2 & catalog S3).
 *
 * Intentionally depends ONLY on tripi_json_parse() and tripi_json_free() from tripi_json
 * (both already exported in libtripi_engine.map) so server/utility binaries can link
 * tripi_strict_cfg.o cleanly without modifying libtripi_engine's export map.
 */
#define _GNU_SOURCE
#include "tripi_strict_cfg.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CFG_MAX_DEPTH 64

static void cfg_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static uint64_t cfg_fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool cfg_valid_utf8(const char *s, size_t len) {
    const unsigned char *b = (const unsigned char *)s;
    size_t i = 0;
    while (i < len) {
        unsigned char c0 = b[i];
        if (c0 < 0x80u) {
            i++;
        } else if ((c0 & 0xE0u) == 0xC0u) {
            if (i + 1 >= len || (b[i + 1] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(b[i + 1] & 0x3Fu);
            if (cp < 0x80u) return false;
            i += 2;
        } else if ((c0 & 0xF0u) == 0xE0u) {
            if (i + 2 >= len || (b[i + 1] & 0xC0u) != 0x80u || (b[i + 2] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                          ((uint32_t)(b[i + 1] & 0x3Fu) << 6) |
                          (uint32_t)(b[i + 2] & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            i += 3;
        } else if ((c0 & 0xF8u) == 0xF0u) {
            if (i + 3 >= len || (b[i + 1] & 0xC0u) != 0x80u ||
                (b[i + 2] & 0xC0u) != 0x80u || (b[i + 3] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                          ((uint32_t)(b[i + 1] & 0x3Fu) << 12) |
                          ((uint32_t)(b[i + 2] & 0x3Fu) << 6) |
                          (uint32_t)(b[i + 3] & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

static int cfg_check_no_dup_keys(const TriPiJson *obj, char *err_buf, size_t err_cap) {
    if (!obj || obj->type != TRIPI_JSON_OBJECT) {
        cfg_set_err(err_buf, err_cap, "expected JSON object");
        return -1;
    }
    size_t n = obj->v.obj.len;
    if (n <= 16) {
        for (size_t i = 0; i < n; i++) {
            const char *ki = obj->v.obj.keys[i];
            if (!ki) {
                cfg_set_err(err_buf, err_cap, "null object key");
                return -1;
            }
            for (size_t j = i + 1; j < n; j++) {
                const char *kj = obj->v.obj.keys[j];
                if (!kj) {
                    cfg_set_err(err_buf, err_cap, "null object key");
                    return -1;
                }
                if (strcmp(ki, kj) == 0) {
                    cfg_set_err(err_buf, err_cap, "duplicate JSON key '%s'", ki);
                    return -1;
                }
            }
        }
        return 0;
    }

    size_t cap = 64;
    while (cap < n * 2u) {
        if (cap > SIZE_MAX / 2u) {
            cfg_set_err(err_buf, err_cap, "object key count overflow");
            return -1;
        }
        cap <<= 1;
    }
    if (cap > SIZE_MAX / sizeof(size_t)) {
        cfg_set_err(err_buf, err_cap, "OOM checking duplicate keys");
        return -1;
    }
    size_t *slots = (size_t *)calloc(cap, sizeof(size_t));
    if (!slots) {
        cfg_set_err(err_buf, err_cap, "OOM checking duplicate keys");
        return -1;
    }
    size_t mask = cap - 1;
    for (size_t i = 0; i < n; i++) {
        const char *k = obj->v.obj.keys[i];
        if (!k) {
            free(slots);
            cfg_set_err(err_buf, err_cap, "null object key");
            return -1;
        }
        size_t sl = (size_t)cfg_fnv1a(k, strlen(k)) & mask;
        while (slots[sl] != 0) {
            if (strcmp(obj->v.obj.keys[slots[sl] - 1], k) == 0) {
                free(slots);
                cfg_set_err(err_buf, err_cap, "duplicate JSON key '%s'", k);
                return -1;
            }
            sl = (sl + 1) & mask;
        }
        slots[sl] = i + 1;
    }
    free(slots);
    return 0;
}

static int cfg_validate_tree_rec(const TriPiJson *node, int depth, char *err_buf, size_t err_cap) {
    if (!node) {
        cfg_set_err(err_buf, err_cap, "null JSON node");
        return -1;
    }
    if (depth > CFG_MAX_DEPTH) {
        cfg_set_err(err_buf, err_cap, "JSON nesting depth exceeds %d", CFG_MAX_DEPTH);
        return -1;
    }
    switch (node->type) {
        case TRIPI_JSON_NULL:
        case TRIPI_JSON_BOOL:
            return 0;
        case TRIPI_JSON_NUMBER:
            if (node->num_flags & TRIPI_JSON_NUM_LEAD_ZERO) {
                cfg_set_err(err_buf, err_cap, "leading zeros are not allowed in JSON numbers");
                return -1;
            }
            if ((node->num_flags & TRIPI_JSON_NUM_F64_OVERFLOW) || !isfinite(node->v.num)) {
                cfg_set_err(err_buf, err_cap, "non-finite or overflowing JSON number");
                return -1;
            }
            return 0;
        case TRIPI_JSON_STRING:
            if (!node->v.str.s) {
                cfg_set_err(err_buf, err_cap, "null JSON string buffer");
                return -1;
            }
            if (tripi_json_str_has_nul(node)) {
                cfg_set_err(err_buf, err_cap, "embedded NUL byte not allowed in JSON string value");
                return -1;
            }
            if (!cfg_valid_utf8(node->v.str.s, node->v.str.len)) {
                cfg_set_err(err_buf, err_cap, "invalid UTF-8 sequence in JSON string value");
                return -1;
            }
            return 0;
        case TRIPI_JSON_ARRAY:
            for (size_t i = 0; i < node->v.arr.len; i++) {
                if (cfg_validate_tree_rec(node->v.arr.items[i], depth + 1, err_buf, err_cap) != 0) {
                    return -1;
                }
            }
            return 0;
        case TRIPI_JSON_OBJECT:
            if (cfg_check_no_dup_keys(node, err_buf, err_cap) != 0) return -1;
            for (size_t i = 0; i < node->v.obj.len; i++) {
                const char *k = node->v.obj.keys[i];
                if (!k || !cfg_valid_utf8(k, strlen(k))) {
                    cfg_set_err(err_buf, err_cap, "invalid UTF-8 in JSON object key");
                    return -1;
                }
                if (cfg_validate_tree_rec(node->v.obj.vals[i], depth + 1, err_buf, err_cap) != 0) {
                    return -1;
                }
            }
            return 0;
    }
    cfg_set_err(err_buf, err_cap, "unknown JSON node type %d", (int)node->type);
    return -1;
}

int tripi_strict_cfg_validate_tree(const TriPiJson *root, char *err_buf, size_t err_cap) {
    return cfg_validate_tree_rec(root, 0, err_buf, err_cap);
}

TriPiJson *tripi_strict_cfg_parse(const char *src, size_t len, size_t max_bytes,
                                  char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    size_t limit = max_bytes ? max_bytes : TRIPI_STRICT_CFG_DEFAULT_MAX_BYTES;
    if (!src || len == 0) {
        cfg_set_err(err_buf, err_cap, "empty configuration input");
        return NULL;
    }
    if (len > limit) {
        cfg_set_err(err_buf, err_cap, "configuration size %zu exceeds limit %zu bytes", len, limit);
        return NULL;
    }
    if (memchr(src, '\0', len) != NULL) {
        cfg_set_err(err_buf, err_cap, "embedded NUL byte not allowed in configuration input");
        return NULL;
    }

    TriPiJson *root = tripi_json_parse(src, len);
    if (!root) {
        cfg_set_err(err_buf, err_cap,
                    "invalid JSON syntax, embedded NUL key, or trailing data in configuration");
        return NULL;
    }
    if (cfg_validate_tree_rec(root, 0, err_buf, err_cap) != 0) {
        tripi_json_free(root);
        return NULL;
    }
    return root;
}

TriPiJson *tripi_strict_cfg_parse_file(const char *path, size_t max_bytes,
                                       char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    size_t limit = max_bytes ? max_bytes : TRIPI_STRICT_CFG_DEFAULT_MAX_BYTES;
    if (!path || !path[0]) {
        cfg_set_err(err_buf, err_cap, "empty configuration file path");
        return NULL;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        cfg_set_err(err_buf, err_cap, "cannot open configuration file '%s': %s", path, strerror(errno));
        return NULL;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0) {
        int e = errno;
        close(fd);
        cfg_set_err(err_buf, err_cap, "cannot stat configuration file '%s': %s", path, strerror(e));
        return NULL;
    }
    if (!S_ISREG(sb.st_mode)) {
        close(fd);
        cfg_set_err(err_buf, err_cap, "configuration path '%s' is not a regular file", path);
        return NULL;
    }
    if (sb.st_size < 0 || (uint64_t)sb.st_size > (uint64_t)limit) {
        close(fd);
        cfg_set_err(err_buf, err_cap, "configuration file '%s' size %lld exceeds limit %zu bytes",
                    path, (long long)sb.st_size, limit);
        return NULL;
    }

    size_t cap = (size_t)sb.st_size + 1u;
    if (cap < 256u) cap = 256u;
    if (cap > limit + 1u) cap = limit + 1u;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        close(fd);
        cfg_set_err(err_buf, err_cap, "OOM reading configuration file '%s'", path);
        return NULL;
    }

    size_t total = 0;
    for (;;) {
        if (total == cap) {
            if (total > limit) {
                free(buf);
                close(fd);
                cfg_set_err(err_buf, err_cap, "configuration file '%s' exceeded limit %zu bytes", path, limit);
                return NULL;
            }
            size_t ncap = (cap <= (limit + 1u) / 2u) ? (cap * 2u) : (limit + 1u);
            char *nb = (char *)realloc(buf, ncap);
            if (!nb) {
                free(buf);
                close(fd);
                cfg_set_err(err_buf, err_cap, "OOM reading configuration file '%s'", path);
                return NULL;
            }
            buf = nb;
            cap = ncap;
        }
        ssize_t got = read(fd, buf + total, cap - total);
        if (got < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            free(buf);
            close(fd);
            cfg_set_err(err_buf, err_cap, "read error on '%s': %s", path, strerror(e));
            return NULL;
        }
        if (got == 0) break;
        total += (size_t)got;
        if (total > limit) {
            free(buf);
            close(fd);
            cfg_set_err(err_buf, err_cap, "configuration file '%s' exceeded limit %zu bytes", path, limit);
            return NULL;
        }
    }
    close(fd);

    TriPiJson *root = tripi_strict_cfg_parse(buf, total, limit, err_buf, err_cap);
    free(buf);
    return root;
}

int tripi_strict_cfg_as_bool(const TriPiJson *val, bool *out, char *err_buf, size_t err_cap) {
    if (!val || val->type != TRIPI_JSON_BOOL) {
        cfg_set_err(err_buf, err_cap, "expected boolean value");
        return -1;
    }
    if (out) *out = val->v.b;
    return 0;
}

int tripi_strict_cfg_as_i64(const TriPiJson *val, int64_t min_val, int64_t max_val,
                            int64_t *out, char *err_buf, size_t err_cap) {
    if (!val || val->type != TRIPI_JSON_NUMBER) {
        cfg_set_err(err_buf, err_cap, "expected integer value");
        return -1;
    }
    if (val->num_flags & TRIPI_JSON_NUM_LEAD_ZERO) {
        cfg_set_err(err_buf, err_cap, "leading zero in integer value");
        return -1;
    }
    if (val->num_flags & (TRIPI_JSON_NUM_HAS_FRAC | TRIPI_JSON_NUM_HAS_EXP)) {
        cfg_set_err(err_buf, err_cap, "expected exact integer (fractional/exponent notation not allowed)");
        return -1;
    }
    int64_t v = 0;
    if (!tripi_json_as_i64_exact(val, &v)) {
        cfg_set_err(err_buf, err_cap, "integer value overflows signed 64-bit range");
        return -1;
    }
    if (v < min_val || v > max_val) {
        cfg_set_err(err_buf, err_cap, "integer %" PRId64 " outside allowed range [%" PRId64 ", %" PRId64 "]",
                    v, min_val, max_val);
        return -1;
    }
    if (out) *out = v;
    return 0;
}

int tripi_strict_cfg_as_u64(const TriPiJson *val, uint64_t min_val, uint64_t max_val,
                            uint64_t *out, char *err_buf, size_t err_cap) {
    if (!val || val->type != TRIPI_JSON_NUMBER) {
        cfg_set_err(err_buf, err_cap, "expected unsigned integer value");
        return -1;
    }
    if (val->num_flags & TRIPI_JSON_NUM_LEAD_ZERO) {
        cfg_set_err(err_buf, err_cap, "leading zero in unsigned integer value");
        return -1;
    }
    if (val->num_flags & TRIPI_JSON_NUM_NEGATIVE) {
        cfg_set_err(err_buf, err_cap, "negative value not allowed for unsigned integer");
        return -1;
    }
    if (val->num_flags & (TRIPI_JSON_NUM_HAS_FRAC | TRIPI_JSON_NUM_HAS_EXP)) {
        cfg_set_err(err_buf, err_cap, "expected exact unsigned integer (fractional/exponent notation not allowed)");
        return -1;
    }
    uint64_t v = 0;
    if (!tripi_json_as_u64_exact(val, &v)) {
        cfg_set_err(err_buf, err_cap, "integer value overflows unsigned 64-bit range");
        return -1;
    }
    if (v < min_val || v > max_val) {
        cfg_set_err(err_buf, err_cap, "unsigned integer %" PRIu64 " outside allowed range [%" PRIu64 ", %" PRIu64 "]",
                    v, min_val, max_val);
        return -1;
    }
    if (out) *out = v;
    return 0;
}

int tripi_strict_cfg_as_f64(const TriPiJson *val, double min_val, double max_val,
                            double *out, char *err_buf, size_t err_cap) {
    if (!val || val->type != TRIPI_JSON_NUMBER) {
        cfg_set_err(err_buf, err_cap, "expected numeric value");
        return -1;
    }
    double v = 0.0;
    if (!tripi_json_as_f64_finite(val, &v) || !isfinite(v)) {
        cfg_set_err(err_buf, err_cap, "non-finite or malformed numeric value");
        return -1;
    }
    if (!isnan(min_val) && v < min_val) {
        cfg_set_err(err_buf, err_cap, "number %.17g below minimum %.17g", v, min_val);
        return -1;
    }
    if (!isnan(max_val) && v > max_val) {
        cfg_set_err(err_buf, err_cap, "number %.17g above maximum %.17g", v, max_val);
        return -1;
    }
    if (out) *out = v;
    return 0;
}

int tripi_strict_cfg_as_str(const TriPiJson *val, size_t min_len, size_t max_len,
                            const char **out_str, size_t *out_len,
                            char *err_buf, size_t err_cap) {
    if (!val || val->type != TRIPI_JSON_STRING || !val->v.str.s) {
        cfg_set_err(err_buf, err_cap, "expected string value");
        return -1;
    }
    if (tripi_json_str_has_nul(val)) {
        cfg_set_err(err_buf, err_cap, "embedded NUL byte not allowed in string value");
        return -1;
    }
    if (!cfg_valid_utf8(val->v.str.s, val->v.str.len)) {
        cfg_set_err(err_buf, err_cap, "invalid UTF-8 sequence in string value");
        return -1;
    }
    if (val->v.str.len < min_len) {
        cfg_set_err(err_buf, err_cap, "string length %zu below minimum %zu", val->v.str.len, min_len);
        return -1;
    }
    if (max_len > 0 && val->v.str.len > max_len) {
        cfg_set_err(err_buf, err_cap, "string length %zu exceeds maximum %zu", val->v.str.len, max_len);
        return -1;
    }
    if (out_str) *out_str = val->v.str.s;
    if (out_len) *out_len = val->v.str.len;
    return 0;
}

int tripi_strict_cfg_check_allowed_keys(const TriPiJson *obj,
                                        const char *const *allowed_keys, size_t n_allowed,
                                        char *err_buf, size_t err_cap) {
    if (cfg_check_no_dup_keys(obj, err_buf, err_cap) != 0) return -1;
    for (size_t i = 0; i < obj->v.obj.len; i++) {
        const char *k = obj->v.obj.keys[i];
        if (!k || !cfg_valid_utf8(k, strlen(k))) {
            cfg_set_err(err_buf, err_cap, "invalid UTF-8 in JSON object key");
            return -1;
        }
        bool found = false;
        for (size_t j = 0; j < n_allowed; j++) {
            if (allowed_keys && allowed_keys[j] && strcmp(k, allowed_keys[j]) == 0) {
                found = true;
                break;
            }
        }
        if (!found) {
            cfg_set_err(err_buf, err_cap, "unknown configuration key '%s'", k);
            return -1;
        }
    }
    return 0;
}

int tripi_strict_cfg_validate_object(const TriPiJson *obj,
                                     const TriPiCfgField *fields, size_t n_fields,
                                     void *ctx, char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!obj || obj->type != TRIPI_JSON_OBJECT) {
        cfg_set_err(err_buf, err_cap, "expected JSON object");
        return -1;
    }
    if (n_fields > 0 && !fields) {
        cfg_set_err(err_buf, err_cap, "null schema field table");
        return -1;
    }
    if (cfg_check_no_dup_keys(obj, err_buf, err_cap) != 0) return -1;

    bool stack_seen[64];
    bool *seen = stack_seen;
    if (n_fields > sizeof(stack_seen) / sizeof(stack_seen[0])) {
        seen = (bool *)calloc(n_fields, sizeof(bool));
        if (!seen) {
            cfg_set_err(err_buf, err_cap, "OOM validating schema");
            return -1;
        }
    } else if (n_fields > 0) {
        memset(seen, 0, n_fields * sizeof(bool));
    }

    for (size_t f = 0; f < n_fields; f++) {
        if (fields[f].present_out) *fields[f].present_out = false;
    }

    int rc = 0;
    for (size_t i = 0; i < obj->v.obj.len; i++) {
        const char *key = obj->v.obj.keys[i];
        const TriPiJson *val = obj->v.obj.vals[i];
        if (!key || !cfg_valid_utf8(key, strlen(key))) {
            cfg_set_err(err_buf, err_cap, "invalid UTF-8 in configuration key");
            rc = -1;
            break;
        }

        size_t fidx = n_fields;
        for (size_t f = 0; f < n_fields; f++) {
            if (fields[f].name && strcmp(fields[f].name, key) == 0) {
                fidx = f;
                break;
            }
        }
        if (fidx == n_fields) {
            cfg_set_err(err_buf, err_cap, "unknown configuration key '%s'", key);
            rc = -1;
            break;
        }
        if (seen[fidx]) {
            cfg_set_err(err_buf, err_cap, "duplicate configuration key '%s'", key);
            rc = -1;
            break;
        }
        seen[fidx] = true;

        const TriPiCfgField *fld = &fields[fidx];
        if (!val) {
            cfg_set_err(err_buf, err_cap, "null node for key '%s'", key);
            rc = -1;
            break;
        }
        if (val->type == TRIPI_JSON_NULL) {
            if ((fld->flags & TRIPI_CFG_FLAG_NULLABLE) == 0u) {
                cfg_set_err(err_buf, err_cap, "key '%s' must not be null", key);
                rc = -1;
                break;
            }
            if (fld->kind == TRIPI_CFG_FIELD_CUSTOM && fld->cb) {
                if (fld->cb(key, val, ctx, err_buf, err_cap) != 0) {
                    rc = -1;
                    break;
                }
            }
            continue;
        }

        char sub_err[256] = {0};
        switch (fld->kind) {
            case TRIPI_CFG_FIELD_BOOL: {
                bool b = false;
                if (tripi_strict_cfg_as_bool(val, &b, sub_err, sizeof(sub_err)) != 0) {
                    cfg_set_err(err_buf, err_cap, "key '%s': %s", key, sub_err);
                    rc = -1;
                } else if (fld->dst) {
                    *(bool *)fld->dst = b;
                }
                break;
            }
            case TRIPI_CFG_FIELD_I64: {
                int64_t lo = fld->check_range ? fld->i64_min : INT64_MIN;
                int64_t hi = fld->check_range ? fld->i64_max : INT64_MAX;
                int64_t v = 0;
                if (tripi_strict_cfg_as_i64(val, lo, hi, &v, sub_err, sizeof(sub_err)) != 0) {
                    cfg_set_err(err_buf, err_cap, "key '%s': %s", key, sub_err);
                    rc = -1;
                } else if (fld->dst) {
                    *(int64_t *)fld->dst = v;
                }
                break;
            }
            case TRIPI_CFG_FIELD_U64: {
                uint64_t lo = fld->check_range ? fld->u64_min : 0ULL;
                uint64_t hi = fld->check_range ? fld->u64_max : UINT64_MAX;
                uint64_t v = 0;
                if (tripi_strict_cfg_as_u64(val, lo, hi, &v, sub_err, sizeof(sub_err)) != 0) {
                    cfg_set_err(err_buf, err_cap, "key '%s': %s", key, sub_err);
                    rc = -1;
                } else if (fld->dst) {
                    *(uint64_t *)fld->dst = v;
                }
                break;
            }
            case TRIPI_CFG_FIELD_F64: {
                double lo = fld->check_range ? fld->f64_min : -INFINITY;
                double hi = fld->check_range ? fld->f64_max : INFINITY;
                double v = 0.0;
                if (tripi_strict_cfg_as_f64(val, lo, hi, &v, sub_err, sizeof(sub_err)) != 0) {
                    cfg_set_err(err_buf, err_cap, "key '%s': %s", key, sub_err);
                    rc = -1;
                } else if (fld->dst) {
                    *(double *)fld->dst = v;
                }
                break;
            }
            case TRIPI_CFG_FIELD_STRING: {
                size_t min_l = fld->str_min_len;
                if ((fld->flags & TRIPI_CFG_FLAG_NONEMPTY) && min_l < 1u) min_l = 1u;
                const char *s = NULL;
                if (tripi_strict_cfg_as_str(val, min_l, fld->str_max_len, &s, NULL,
                                            sub_err, sizeof(sub_err)) != 0) {
                    cfg_set_err(err_buf, err_cap, "key '%s': %s", key, sub_err);
                    rc = -1;
                } else if (fld->dst) {
                    *(const char **)fld->dst = s;
                }
                break;
            }
            case TRIPI_CFG_FIELD_ARRAY: {
                if (val->type != TRIPI_JSON_ARRAY) {
                    cfg_set_err(err_buf, err_cap, "key '%s': expected array", key);
                    rc = -1;
                } else if ((fld->flags & TRIPI_CFG_FLAG_NONEMPTY) && val->v.arr.len == 0) {
                    cfg_set_err(err_buf, err_cap, "key '%s': array must not be empty", key);
                    rc = -1;
                } else if (fld->max_items > 0 && val->v.arr.len > fld->max_items) {
                    cfg_set_err(err_buf, err_cap, "key '%s': array length %zu exceeds maximum %zu",
                                key, val->v.arr.len, fld->max_items);
                    rc = -1;
                } else if (fld->dst) {
                    *(const TriPiJson **)fld->dst = val;
                }
                break;
            }
            case TRIPI_CFG_FIELD_OBJECT: {
                if (val->type != TRIPI_JSON_OBJECT) {
                    cfg_set_err(err_buf, err_cap, "key '%s': expected object", key);
                    rc = -1;
                } else if ((fld->flags & TRIPI_CFG_FLAG_NONEMPTY) && val->v.obj.len == 0) {
                    cfg_set_err(err_buf, err_cap, "key '%s': object must not be empty", key);
                    rc = -1;
                } else if (cfg_check_no_dup_keys(val, sub_err, sizeof(sub_err)) != 0) {
                    cfg_set_err(err_buf, err_cap, "key '%s': %s", key, sub_err);
                    rc = -1;
                } else if (fld->dst) {
                    *(const TriPiJson **)fld->dst = val;
                }
                break;
            }
            case TRIPI_CFG_FIELD_CUSTOM:
                if (!fld->cb) {
                    cfg_set_err(err_buf, err_cap, "key '%s': custom field missing validator callback", key);
                    rc = -1;
                }
                break;
            default:
                cfg_set_err(err_buf, err_cap, "key '%s': invalid schema field kind %d", key, (int)fld->kind);
                rc = -1;
                break;
        }
        if (rc != 0) break;

        if (fld->present_out) *fld->present_out = true;
        if (fld->cb) {
            if (fld->cb(key, val, ctx, err_buf, err_cap) != 0) {
                if (err_buf && err_cap > 0 && err_buf[0] == '\0') {
                    cfg_set_err(err_buf, err_cap, "key '%s': validation failed", key);
                }
                rc = -1;
                break;
            }
        }
    }

    if (rc == 0) {
        for (size_t f = 0; f < n_fields; f++) {
            if ((fields[f].flags & TRIPI_CFG_FLAG_REQUIRED) && !seen[f]) {
                cfg_set_err(err_buf, err_cap, "missing required configuration key '%s'",
                            fields[f].name ? fields[f].name : "<unnamed>");
                rc = -1;
                break;
            }
        }
    }

    if (seen != stack_seen) free(seen);
    return rc;
}

int tripi_strict_cfg_validate_array(const TriPiJson *arr, size_t min_items, size_t max_items,
                                    TriPiCfgElemFn cb, void *ctx,
                                    char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!arr || arr->type != TRIPI_JSON_ARRAY) {
        cfg_set_err(err_buf, err_cap, "expected JSON array");
        return -1;
    }
    if (arr->v.arr.len < min_items) {
        cfg_set_err(err_buf, err_cap, "array length %zu below minimum %zu", arr->v.arr.len, min_items);
        return -1;
    }
    if (max_items > 0 && arr->v.arr.len > max_items) {
        cfg_set_err(err_buf, err_cap, "array length %zu exceeds maximum %zu", arr->v.arr.len, max_items);
        return -1;
    }
    if (cb) {
        for (size_t i = 0; i < arr->v.arr.len; i++) {
            if (cb(i, arr->v.arr.items[i], ctx, err_buf, err_cap) != 0) {
                if (err_buf && err_cap > 0 && err_buf[0] == '\0') {
                    cfg_set_err(err_buf, err_cap, "array element [%zu] validation failed", i);
                }
                return -1;
            }
        }
    }
    return 0;
}
