/*
 * tripi_strict_cfg.h - Shared Strict JSON Configuration Reader (A5: auth H2 & catalog S3).
 *
 * Built directly on tripi_json (using only symbols already exported by libtripi_engine),
 * enforcing fail-closed configuration invariants:
 *   - Bounded reads (default 1 MiB) and zero trailing non-whitespace bytes
 *   - Duplicate-key rejection at EVERY object level in the document
 *   - Unknown-key rejection via caller-provided declarative field schemas
 *   - Embedded NUL rejection in both object keys (parse-time) and string values
 *   - Strict UTF-8 validation (no lone UTF-16 surrogates or invalid byte sequences)
 *   - Exact 64-bit integer lexeme extraction (rejects fractional, scientific,
 *     leading-zero, negative-unsigned, and overflowing integers; never lossy double casts)
 *   - Clean typed field descriptors and per-field/per-element callbacks so schema
 *     checks remain local to each configuration format.
 */
#ifndef TRIPI_STRICT_CFG_H
#define TRIPI_STRICT_CFG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "tripi_json.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_STRICT_CFG_DEFAULT_MAX_BYTES (1024u * 1024u) /* 1 MiB */

typedef enum {
    TRIPI_CFG_FIELD_BOOL   = 1,
    TRIPI_CFG_FIELD_I64    = 2,
    TRIPI_CFG_FIELD_U64    = 3,
    TRIPI_CFG_FIELD_F64    = 4,
    TRIPI_CFG_FIELD_STRING = 5,
    TRIPI_CFG_FIELD_ARRAY  = 6,
    TRIPI_CFG_FIELD_OBJECT = 7,
    TRIPI_CFG_FIELD_CUSTOM = 8,
} TriPiCfgFieldKind;

enum {
    TRIPI_CFG_FLAG_REQUIRED = 1u << 0, /* key must appear in object (and be non-null unless NULLABLE) */
    TRIPI_CFG_FLAG_NONEMPTY = 1u << 1, /* for STRING/ARRAY/OBJECT: len must be >= 1 */
    TRIPI_CFG_FLAG_NULLABLE = 1u << 2, /* permit explicit JSON null without type error */
};

/* Callback invoked for a matched field after base type/bounds validation succeeds.
 * Return 0 on success, -1 on error (writing diagnostic into err_buf). */
typedef int (*TriPiCfgFieldFn)(const char *key, const TriPiJson *val, void *ctx,
                               char *err_buf, size_t err_cap);

/* Callback invoked for each element of an array in tripi_strict_cfg_validate_array(). */
typedef int (*TriPiCfgElemFn)(size_t index, const TriPiJson *elem, void *ctx,
                              char *err_buf, size_t err_cap);

typedef struct {
    const char       *name;        /* exact allowed JSON object key */
    TriPiCfgFieldKind kind;
    unsigned          flags;       /* TRIPI_CFG_FLAG_* */
    /* Optional direct output pointer (typed by kind):
     *   BOOL   -> bool *
     *   I64    -> int64_t *
     *   U64    -> uint64_t *
     *   F64    -> double *
     *   STRING -> const char ** (borrowed pointer valid while root TriPiJson lives)
     *   ARRAY  -> const TriPiJson **
     *   OBJECT -> const TriPiJson **
     */
    void             *dst;
    bool             *present_out; /* optional: set true if key appeared with non-null value */
    bool              check_range; /* when true, enforce i64/u64/f64 min..max inclusive */
    int64_t           i64_min;
    int64_t           i64_max;
    uint64_t          u64_min;
    uint64_t          u64_max;
    double            f64_min;
    double            f64_max;
    size_t            str_min_len;
    size_t            str_max_len; /* 0 = no per-field cap (bounded by document max_bytes) */
    size_t            max_items;   /* for ARRAY: 0 = no per-field cap */
    TriPiCfgFieldFn   cb;          /* optional custom validator / sub-object parser */
} TriPiCfgField;

/* Parse and strictly validate a JSON config buffer.
 * max_bytes == 0 defaults to TRIPI_STRICT_CFG_DEFAULT_MAX_BYTES (1 MiB).
 * Returns owned TriPiJson* (free via tripi_json_free) or NULL with diagnostic in err_buf. */
TriPiJson *tripi_strict_cfg_parse(const char *src, size_t len, size_t max_bytes,
                                  char *err_buf, size_t err_cap);

/* Bounded regular-file read + strict JSON config parse. */
TriPiJson *tripi_strict_cfg_parse_file(const char *path, size_t max_bytes,
                                       char *err_buf, size_t err_cap);

/* Recursively verify strict document invariants (no duplicate keys at any object level,
 * no embedded NULs, valid UTF-8, no leading-zero or non-finite numbers) on an existing tree. */
int tripi_strict_cfg_validate_tree(const TriPiJson *root, char *err_buf, size_t err_cap);

/* Exact typed scalar extractors (return 0 on success, -1 with diagnostic on mismatch). */
int tripi_strict_cfg_as_bool(const TriPiJson *val, bool *out, char *err_buf, size_t err_cap);
int tripi_strict_cfg_as_i64(const TriPiJson *val, int64_t min_val, int64_t max_val,
                            int64_t *out, char *err_buf, size_t err_cap);
int tripi_strict_cfg_as_u64(const TriPiJson *val, uint64_t min_val, uint64_t max_val,
                            uint64_t *out, char *err_buf, size_t err_cap);
int tripi_strict_cfg_as_f64(const TriPiJson *val, double min_val, double max_val,
                            double *out, char *err_buf, size_t err_cap);
int tripi_strict_cfg_as_str(const TriPiJson *val, size_t min_len, size_t max_len,
                            const char **out_str, size_t *out_len,
                            char *err_buf, size_t err_cap);

/* Lightweight allowed-key + duplicate-key check for objects without full field descriptors. */
int tripi_strict_cfg_check_allowed_keys(const TriPiJson *obj,
                                        const char *const *allowed_keys, size_t n_allowed,
                                        char *err_buf, size_t err_cap);

/* Validate an object against a caller-local schema descriptor table.
 * Rejects unknown keys, duplicate keys, missing required keys, null violations,
 * type mismatches, out-of-range values, and callback failures. */
int tripi_strict_cfg_validate_object(const TriPiJson *obj,
                                     const TriPiCfgField *fields, size_t n_fields,
                                     void *ctx, char *err_buf, size_t err_cap);

/* Validate a JSON array length and invoke cb for each element. */
int tripi_strict_cfg_validate_array(const TriPiJson *arr, size_t min_items, size_t max_items,
                                    TriPiCfgElemFn cb, void *ctx,
                                    char *err_buf, size_t err_cap);

/* Concise declarative schema field helpers */
#define TRIPI_CFG_BOOL(k, fl, dst_ptr, pres_ptr) \
    { .name = (k), .kind = TRIPI_CFG_FIELD_BOOL, .flags = (fl), .dst = (dst_ptr), .present_out = (pres_ptr) }

#define TRIPI_CFG_I64(k, fl, dst_ptr, pres_ptr, lo, hi) \
    { .name = (k), .kind = TRIPI_CFG_FIELD_I64, .flags = (fl), .dst = (dst_ptr), .present_out = (pres_ptr), \
      .check_range = true, .i64_min = (lo), .i64_max = (hi) }

#define TRIPI_CFG_U64(k, fl, dst_ptr, pres_ptr, lo, hi) \
    { .name = (k), .kind = TRIPI_CFG_FIELD_U64, .flags = (fl), .dst = (dst_ptr), .present_out = (pres_ptr), \
      .check_range = true, .u64_min = (lo), .u64_max = (hi) }

#define TRIPI_CFG_F64(k, fl, dst_ptr, pres_ptr, lo, hi) \
    { .name = (k), .kind = TRIPI_CFG_FIELD_F64, .flags = (fl), .dst = (dst_ptr), .present_out = (pres_ptr), \
      .check_range = true, .f64_min = (lo), .f64_max = (hi) }

#define TRIPI_CFG_STR(k, fl, dst_ptr, pres_ptr, min_l, max_l) \
    { .name = (k), .kind = TRIPI_CFG_FIELD_STRING, .flags = (fl), .dst = (dst_ptr), .present_out = (pres_ptr), \
      .str_min_len = (min_l), .str_max_len = (max_l) }

#define TRIPI_CFG_ARR(k, fl, dst_ptr, pres_ptr, max_n, fn) \
    { .name = (k), .kind = TRIPI_CFG_FIELD_ARRAY, .flags = (fl), .dst = (dst_ptr), .present_out = (pres_ptr), \
      .max_items = (max_n), .cb = (fn) }

#define TRIPI_CFG_OBJ(k, fl, dst_ptr, pres_ptr, fn) \
    { .name = (k), .kind = TRIPI_CFG_FIELD_OBJECT, .flags = (fl), .dst = (dst_ptr), .present_out = (pres_ptr), \
      .cb = (fn) }

#define TRIPI_CFG_CUSTOM(k, fl, pres_ptr, fn) \
    { .name = (k), .kind = TRIPI_CFG_FIELD_CUSTOM, .flags = (fl), .present_out = (pres_ptr), .cb = (fn) }

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_STRICT_CFG_H */
