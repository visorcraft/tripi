/*
 * fuzz_json.c - Fuzz target for tripi_json (lenient + strict + writer round-trip)
 *               and tripi_strict_cfg (A5 shared strict config reader).
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_json.c csrc/tripi_json.c csrc/tripi_strict_cfg.c -lm
 */
#define _GNU_SOURCE

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tripi_json.h"
#include "tripi_strict_cfg.h"

#define FUZZ_JSON_MAX_BYTES (256u * 1024u)

static void exercise_tree(const TriPiJson *j, int depth) {
    if (!j || depth > 64) return;
    (void)tripi_json_len(j);
    switch (j->type) {
        case TRIPI_JSON_NULL:
        case TRIPI_JSON_BOOL:
            break;
        case TRIPI_JSON_NUMBER: {
            int64_t iv = 0;
            uint64_t uv = 0;
            double dv = 0.0;
            (void)tripi_json_as_i64_exact(j, &iv);
            (void)tripi_json_as_u64_exact(j, &uv);
            (void)tripi_json_as_f64_finite(j, &dv);
            break;
        }
        case TRIPI_JSON_STRING:
            (void)tripi_json_str_has_nul(j);
            break;
        case TRIPI_JSON_ARRAY:
            for (size_t i = 0; i < j->v.arr.len && i < 64u; i++) {
                exercise_tree(tripi_json_at(j, i), depth + 1);
            }
            break;
        case TRIPI_JSON_OBJECT:
            for (size_t i = 0; i < j->v.obj.len && i < 64u; i++) {
                const char *k = j->v.obj.keys[i];
                if (k) {
                    (void)tripi_json_get(j, k);
                    (void)tripi_json_get_str(j, k, "");
                    (void)tripi_json_get_i64(j, k, 0);
                    (void)tripi_json_get_num(j, k, 0.0);
                    (void)tripi_json_get_bool(j, k, false);
                }
                exercise_tree(j->v.obj.vals[i], depth + 1);
            }
            break;
    }
}

static int fuzz_elem_cb(size_t idx, const TriPiJson *elem, void *ctx, char *err, size_t err_cap) {
    (void)idx;
    (void)ctx;
    if (elem && elem->type == TRIPI_JSON_OBJECT) {
        const char *id = NULL;
        uint64_t bytes = 0;
        int64_t ttl = 0;
        bool preload = false;
        const TriPiCfgField f[] = {
            TRIPI_CFG_STR("id", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY, &id, NULL, 1, 128),
            TRIPI_CFG_U64("resident_bytes", 0, &bytes, NULL, 1, UINT64_MAX),
            TRIPI_CFG_I64("ttl_s", 0, &ttl, NULL, -1, 86400),
            TRIPI_CFG_BOOL("preload", 0, &preload, NULL),
        };
        return tripi_strict_cfg_validate_object(elem, f, sizeof(f) / sizeof(f[0]), NULL, err, err_cap);
    }
    const char *s = NULL;
    return tripi_strict_cfg_as_str(elem, 0, 256, &s, NULL, err, err_cap);
}

static int fuzz_arr_cb(const char *key, const TriPiJson *val, void *ctx, char *err, size_t err_cap) {
    (void)key;
    return tripi_strict_cfg_validate_array(val, 0, 64, fuzz_elem_cb, ctx, err, err_cap);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > FUZZ_JSON_MAX_BYTES) return 0;
    const char *src = (const char *)data;
    char err[128] = {0};

    /* 1. Lenient parser + accessor walk + writer round-trip */
    TriPiJson *j = tripi_json_parse(src, size);
    if (j) {
        exercise_tree(j, 0);
        if (size <= 16384u) {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 128);
            tripi_jb_json(&jb, j);
            if (jb.buf) {
                TriPiJson *rt = tripi_json_parse(jb.buf, jb.len);
                tripi_json_free(rt);
            }
            tripi_jb_free(&jb);
        }
        tripi_json_free(j);
    }

    /* 2. Strict JSON parser (exercises SipHash KeySet, >=128-char finite numbers, strict UTF-8/NUL) */
    TriPiJson *js = tripi_json_parse_ex(src, size, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
    if (js) {
        exercise_tree(js, 0);
        tripi_json_free(js);
    }

    /* 3. Shared strict config reader + declarative schema validation */
    TriPiJson *cfg = tripi_strict_cfg_parse(src, size, FUZZ_JSON_MAX_BYTES, err, sizeof(err));
    if (cfg) {
        if (cfg->type == TRIPI_JSON_OBJECT) {
            uint64_t budget = 0;
            int64_t limit = 0;
            double ratio = 0.0;
            bool enabled = false;
            const char *name = NULL;
            const TriPiCfgField fields[] = {
                TRIPI_CFG_U64("ram_budget_bytes", 0, &budget, NULL, 0, UINT64_MAX),
                TRIPI_CFG_I64("limit",            0, &limit,  NULL, INT64_MIN, INT64_MAX),
                TRIPI_CFG_F64("ratio",            0, &ratio,  NULL, -1e9, 1e9),
                TRIPI_CFG_BOOL("enabled",         0, &enabled, NULL),
                TRIPI_CFG_STR("name",             TRIPI_CFG_FLAG_NULLABLE, &name, NULL, 0, 256),
                TRIPI_CFG_ARR("models",           0, NULL, NULL, 32, fuzz_arr_cb),
                TRIPI_CFG_ARR("keys",             0, NULL, NULL, 64, fuzz_arr_cb),
            };
            (void)tripi_strict_cfg_validate_object(cfg, fields, sizeof(fields) / sizeof(fields[0]),
                                                   NULL, err, sizeof(err));
        }
        tripi_json_free(cfg);
    }

    return 0;
}
