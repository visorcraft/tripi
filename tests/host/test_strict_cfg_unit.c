/*
 * test_strict_cfg_unit.c - Host-native ASan+UBSan+LSan unit tests for A5 strict JSON
 *                          config reader (tripi_json + tripi_strict_cfg).
 */
#define _GNU_SOURCE

#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_json.h"
#include "tripi_strict_cfg.h"

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

static void test_json_nul_key_parse_time(void) {
    /* 1. Embedded NUL in object key via \u0000 MUST be rejected at parse time by tripi_json_parse */
    const char *nul_key_1 = "{\"a\\u0000b\": 1}";
    CHECK(tripi_json_parse(nul_key_1, strlen(nul_key_1)) == NULL,
          "tripi_json_parse must reject \\u0000 in object key");

    const char *nul_key_2 = "{\"\\u0000\": true}";
    CHECK(tripi_json_parse(nul_key_2, strlen(nul_key_2)) == NULL,
          "tripi_json_parse must reject sole \\u0000 key");

    const char *nul_key_nested = "{\"outer\": {\"k\\u0000z\": 42}}";
    CHECK(tripi_json_parse(nul_key_nested, strlen(nul_key_nested)) == NULL,
          "tripi_json_parse must reject nested \\u0000 key");

    /* Raw 0x00 inside object key */
    const char raw_nul_key[] = { '{', '"', 'a', '\0', 'b', '"', ':', '1', '}' };
    CHECK(tripi_json_parse(raw_nul_key, sizeof(raw_nul_key)) == NULL,
          "tripi_json_parse must reject raw NUL in object key");

    /* String value with \u0000: legacy tripi_json_parse preserves len & detects via helper,
     * while strict mode and tripi_strict_cfg reject it! */
    const char *nul_val = "{\"msg\": \"hi\\u0000there\"}";
    TriPiJson *j_legacy = tripi_json_parse(nul_val, strlen(nul_val));
    CHECK(j_legacy != NULL, "legacy tripi_json_parse preserves \\u0000 string value");
    if (j_legacy) {
        const TriPiJson *m = tripi_json_get(j_legacy, "msg");
        CHECK(m != NULL && m->type == TRIPI_JSON_STRING && m->v.str.len == 8,
              "legacy string length preserves bytes past NUL");
        CHECK(tripi_json_str_has_nul(m), "tripi_json_str_has_nul detects embedded NUL");
        tripi_json_free(j_legacy);
    }

    char err[256] = {0};
    CHECK(tripi_json_parse_ex(nul_val, strlen(nul_val), TRIPI_JSON_PARSE_NO_STRING_NUL, err, sizeof(err)) == NULL,
          "tripi_json_parse_ex(NO_STRING_NUL) must reject \\u0000 in string value");
    CHECK(err[0] != '\0', "error diagnostic populated for string NUL");

    err[0] = '\0';
    CHECK(tripi_strict_cfg_parse(nul_val, strlen(nul_val), 0, err, sizeof(err)) == NULL,
          "tripi_strict_cfg_parse must reject \\u0000 in string value");
    CHECK(err[0] != '\0', "strict_cfg diagnostic populated for string NUL");

    /* Embedded NUL in string inside array */
    const char *nul_arr = "{\"tags\": [\"ok\", \"bad\\u0000tag\"]}";
    CHECK(tripi_strict_cfg_parse(nul_arr, strlen(nul_arr), 0, err, sizeof(err)) == NULL,
          "tripi_strict_cfg_parse must reject \\u0000 in array string");

    /* Raw NUL byte in trailing input */
    const char raw_trail[] = { '{', '}', '\0' };
    CHECK(tripi_json_parse(raw_trail, sizeof(raw_trail)) == NULL,
          "tripi_json_parse must reject trailing raw NUL");
    CHECK(tripi_strict_cfg_parse(raw_trail, sizeof(raw_trail), 0, err, sizeof(err)) == NULL,
          "tripi_strict_cfg_parse must reject trailing raw NUL");

    printf("ok (1) embedded NUL rejection in keys, values, and raw buffers\n");
}

static void test_duplicate_keys_all_levels(void) {
    char err[256] = {0};

    const char *dup_top = "{\"a\": 1, \"b\": 2, \"a\": 3}";
    CHECK(tripi_strict_cfg_parse(dup_top, strlen(dup_top), 0, err, sizeof(err)) == NULL,
          "top-level duplicate key rejected");
    CHECK(strstr(err, "duplicate") != NULL, "duplicate error mentions duplicate: %s", err);

    CHECK(tripi_json_parse_ex(dup_top, strlen(dup_top), TRIPI_JSON_PARSE_STRICT_KEYS, err, sizeof(err)) == NULL,
          "tripi_json_parse_ex(STRICT_KEYS) rejects top-level duplicate");

    const char *dup_nested = "{\"outer\": {\"x\": 1, \"y\": 2, \"x\": 3}}";
    CHECK(tripi_strict_cfg_parse(dup_nested, strlen(dup_nested), 0, err, sizeof(err)) == NULL,
          "nested object duplicate key rejected");

    const char *dup_in_arr = "{\"items\": [{\"id\": \"a\"}, {\"id\": \"b\", \"id\": \"c\"}]}";
    CHECK(tripi_strict_cfg_parse(dup_in_arr, strlen(dup_in_arr), 0, err, sizeof(err)) == NULL,
          "duplicate key inside array object rejected");

    /* Escaped duplicate key (\u0061 == "a") */
    const char *dup_esc = "{\"\\u0061\": 1, \"a\": 2}";
    CHECK(tripi_strict_cfg_parse(dup_esc, strlen(dup_esc), 0, err, sizeof(err)) == NULL,
          "escaped duplicate key rejected");
    CHECK(tripi_json_parse_ex(dup_esc, strlen(dup_esc), TRIPI_JSON_PARSE_STRICT_KEYS, err, sizeof(err)) == NULL,
          "parse_ex rejects escaped duplicate key");

    /* Large object (> 32 keys) exercises hash-table duplicate detector */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    tripi_jb_putc(&jb, '{');
    for (int i = 0; i < 40; i++) {
        if (i > 0) tripi_jb_putc(&jb, ',');
        tripi_jb_printf(&jb, "\"k_%02d\":%d", i, i);
    }
    tripi_jb_putc(&jb, '}');
    TriPiJson *ok40 = tripi_strict_cfg_parse(jb.buf, jb.len, 0, err, sizeof(err));
    CHECK(ok40 != NULL, "40 unique keys accepted: %s", err);
    tripi_json_free(ok40);

    TriPiJson *ok40_ex = tripi_json_parse_ex(jb.buf, jb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
    CHECK(ok40_ex != NULL, "40 unique keys accepted by parse_ex: %s", err);
    tripi_json_free(ok40_ex);

    /* Append a duplicate of key 17 to the 40-key object */
    jb.len--; /* drop '}' */
    tripi_jb_puts(&jb, ",\"k_17\":999}");
    CHECK(tripi_strict_cfg_parse(jb.buf, jb.len, 0, err, sizeof(err)) == NULL,
          "40-key object with late duplicate rejected by strict_cfg");
    CHECK(tripi_json_parse_ex(jb.buf, jb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err)) == NULL,
          "40-key object with late duplicate rejected by parse_ex");
    tripi_jb_free(&jb);

    printf("ok (2) duplicate key rejection at all levels (small & hash-table paths)\n");
}

static void test_exact_64bit_numbers_and_rejections(void) {
    char err[256] = {0};

    /* 2^53 + 1 = 9007199254740993 is NOT exactly representable as IEEE-754 double! */
    const char *exact_json =
        "{"
        "\"p53p1\": 9007199254740993,"
        "\"n53p1\": -9007199254740993,"
        "\"i64max\": 9223372036854775807,"
        "\"i64min\": -9223372036854775808,"
        "\"i64max_p1\": 9223372036854775808,"
        "\"u64max\": 18446744073709551615,"
        "\"u64_ovf\": 18446744073709551616,"
        "\"i64_udf\": -9223372036854775809,"
        "\"zero\": 0,"
        "\"neg_zero\": -0,"
        "\"frac_int\": 1.0,"
        "\"frac_half\": 1.5,"
        "\"frac_big\": 9007199254740992.0,"
        "\"sci_int\": 1e3,"
        "\"sci_zero\": 1E0,"
        "\"sci_big\": 1e20,"
        "\"f64_ok\": 0.125"
        "}";

    TriPiJson *root = tripi_strict_cfg_parse(exact_json, strlen(exact_json), 0, err, sizeof(err));
    CHECK(root != NULL, "parse exact numbers doc: %s", err);
    if (!root) return;

    int64_t  iv = 0;
    uint64_t uv = 0;
    double   dv = 0.0;

    /* Exact > 2^53 integers */
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "p53p1"), INT64_MIN, INT64_MAX, &iv, err, sizeof(err)) == 0 &&
          iv == 9007199254740993LL, "p53p1 exact i64 (got %" PRId64 ")", iv);
    CHECK(tripi_strict_cfg_as_u64(tripi_json_get(root, "p53p1"), 0, UINT64_MAX, &uv, err, sizeof(err)) == 0 &&
          uv == 9007199254740993ULL, "p53p1 exact u64 (got %" PRIu64 ")", uv);
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "n53p1"), INT64_MIN, INT64_MAX, &iv, err, sizeof(err)) == 0 &&
          iv == -9007199254740993LL, "n53p1 exact i64");
    CHECK(tripi_strict_cfg_as_u64(tripi_json_get(root, "n53p1"), 0, UINT64_MAX, &uv, err, sizeof(err)) != 0,
          "negative rejected for u64");

    /* INT64_MAX / INT64_MIN / INT64_MAX+1 / UINT64_MAX */
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "i64max"), INT64_MIN, INT64_MAX, &iv, err, sizeof(err)) == 0 &&
          iv == INT64_MAX, "INT64_MAX exact");
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "i64min"), INT64_MIN, INT64_MAX, &iv, err, sizeof(err)) == 0 &&
          iv == INT64_MIN, "INT64_MIN exact");
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "i64max_p1"), INT64_MIN, INT64_MAX, &iv, err, sizeof(err)) != 0,
          "INT64_MAX+1 rejected for i64");
    CHECK(tripi_strict_cfg_as_u64(tripi_json_get(root, "i64max_p1"), 0, UINT64_MAX, &uv, err, sizeof(err)) == 0 &&
          uv == 9223372036854775808ULL, "INT64_MAX+1 exact for u64");
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "u64max"), INT64_MIN, INT64_MAX, &iv, err, sizeof(err)) != 0,
          "UINT64_MAX rejected for i64");
    CHECK(tripi_strict_cfg_as_u64(tripi_json_get(root, "u64max"), 0, UINT64_MAX, &uv, err, sizeof(err)) == 0 &&
          uv == UINT64_MAX, "UINT64_MAX exact for u64");

    /* Overflows beyond 64 bits */
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "u64_ovf"), INT64_MIN, INT64_MAX, &iv, err, sizeof(err)) != 0,
          "UINT64_MAX+1 rejected for i64");
    CHECK(tripi_strict_cfg_as_u64(tripi_json_get(root, "u64_ovf"), 0, UINT64_MAX, &uv, err, sizeof(err)) != 0,
          "UINT64_MAX+1 rejected for u64");
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "i64_udf"), INT64_MIN, INT64_MAX, &iv, err, sizeof(err)) != 0,
          "INT64_MIN-1 rejected for i64");
    CHECK(tripi_strict_cfg_as_u64(tripi_json_get(root, "i64_udf"), 0, UINT64_MAX, &uv, err, sizeof(err)) != 0,
          "INT64_MIN-1 rejected for u64");

    /* Zero vs negative zero */
    CHECK(tripi_strict_cfg_as_u64(tripi_json_get(root, "zero"), 0, 10, &uv, err, sizeof(err)) == 0 && uv == 0,
          "0 accepted for u64");
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "neg_zero"), -10, 10, &iv, err, sizeof(err)) == 0 && iv == 0,
          "-0 accepted as 0 for i64");
    CHECK(tripi_strict_cfg_as_u64(tripi_json_get(root, "neg_zero"), 0, 10, &uv, err, sizeof(err)) != 0,
          "-0 rejected for u64");

    /* Fractional & scientific notation rejected for integer fields */
    const char *non_int_keys[] = { "frac_int", "frac_half", "frac_big", "sci_int", "sci_zero", "sci_big" };
    for (size_t i = 0; i < sizeof(non_int_keys) / sizeof(non_int_keys[0]); i++) {
        const TriPiJson *n = tripi_json_get(root, non_int_keys[i]);
        CHECK(tripi_strict_cfg_as_i64(n, INT64_MIN, INT64_MAX, &iv, err, sizeof(err)) != 0,
              "%s rejected for i64", non_int_keys[i]);
        CHECK(tripi_strict_cfg_as_u64(n, 0, UINT64_MAX, &uv, err, sizeof(err)) != 0,
              "%s rejected for u64", non_int_keys[i]);
    }

    /* Finite float accepted for f64 */
    CHECK(tripi_strict_cfg_as_f64(tripi_json_get(root, "f64_ok"), 0.0, 1.0, &dv, err, sizeof(err)) == 0 &&
          fabs(dv - 0.125) < 1e-12, "f64_ok accepted");
    CHECK(tripi_strict_cfg_as_f64(tripi_json_get(root, "f64_ok"), 0.5, 1.0, &dv, err, sizeof(err)) != 0,
          "f64 out-of-range rejected");

    /* Range checks for integers */
    CHECK(tripi_strict_cfg_as_i64(tripi_json_get(root, "zero"), 1, 10, &iv, err, sizeof(err)) != 0,
          "i64 below min rejected");
    CHECK(tripi_strict_cfg_as_u64(tripi_json_get(root, "p53p1"), 0, 100, &uv, err, sizeof(err)) != 0,
          "u64 above max rejected");

    /* Bool strictness (1/0 must NOT coerce to bool!) */
    bool bv = false;
    CHECK(tripi_strict_cfg_as_bool(tripi_json_get(root, "zero"), &bv, err, sizeof(err)) != 0,
          "numeric 0 must not coerce to bool");

    /* Builder round-trip preserves exact > 2^53 integers */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_json(&jb, root);
    TriPiJson *rt = tripi_strict_cfg_parse(jb.buf, jb.len, 0, err, sizeof(err));
    CHECK(rt != NULL, "round-trip serialized exact numbers");
    if (rt) {
        CHECK(tripi_json_as_i64_exact(tripi_json_get(rt, "p53p1"), &iv) && iv == 9007199254740993LL,
              "round-trip preserved 2^53+1 exactly");
        CHECK(tripi_json_as_u64_exact(tripi_json_get(rt, "u64max"), &uv) && uv == UINT64_MAX,
              "round-trip preserved UINT64_MAX exactly");
        CHECK(tripi_json_as_i64_exact(tripi_json_get(rt, "i64min"), &iv) && iv == INT64_MIN,
              "round-trip preserved INT64_MIN exactly");
        tripi_json_free(rt);
    }
    tripi_jb_free(&jb);
    tripi_json_free(root);

    /* Leading zeros & non-finite double overflow rejected */
    const char *bad_nums[] = {
        "{\"x\": 01}",
        "{\"x\": 00}",
        "{\"x\": -01}",
        "{\"x\": 1e999}",
        "{\"x\": -1e999}",
        "{\"x\": 1.}",
        "{\"x\": .5}",
        "{\"x\": +1}",
        "{\"x\": 1e}",
    };
    for (size_t i = 0; i < sizeof(bad_nums) / sizeof(bad_nums[0]); i++) {
        CHECK(tripi_strict_cfg_parse(bad_nums[i], strlen(bad_nums[i]), 0, err, sizeof(err)) == NULL,
              "bad number %s rejected", bad_nums[i]);
        CHECK(tripi_json_parse_ex(bad_nums[i], strlen(bad_nums[i]), TRIPI_JSON_PARSE_STRICT, err, sizeof(err)) == NULL,
              "parse_ex rejects bad number %s", bad_nums[i]);
    }

    printf("ok (3) exact 64-bit integer lexemes (>2^53), fractional/overflow/leading-zero rejections\n");
}

static void test_trailing_data_and_utf8(void) {
    char err[256] = {0};

    const char *bad_trailing[] = {
        "{\"a\": 1} trailing",
        "{\"a\": 1}{\"b\": 2}",
        "{\"a\": 1},",
        "{\"a\": 1} 0",
        "[] extra",
        "true false",
        "",
        "   \t\n  ",
    };
    for (size_t i = 0; i < sizeof(bad_trailing) / sizeof(bad_trailing[0]); i++) {
        CHECK(tripi_strict_cfg_parse(bad_trailing[i], strlen(bad_trailing[i]), 0, err, sizeof(err)) == NULL,
              "trailing/empty case %zu rejected", i);
    }

    /* Valid trailing whitespace accepted */
    const char *ok_ws = "  { \"a\" : 1 } \r\n\t ";
    TriPiJson *j = tripi_strict_cfg_parse(ok_ws, strlen(ok_ws), 0, err, sizeof(err));
    CHECK(j != NULL, "trailing whitespace accepted: %s", err);
    tripi_json_free(j);

    /* Lone UTF-16 surrogates rejected; valid surrogate pair accepted */
    const char *lone_hi  = "{\"s\": \"\\uD800\"}";
    const char *lone_lo  = "{\"s\": \"\\uDC00\"}";
    const char *lone_key = "{\"\\uD800\": 1}";
    const char *good_sur = "{\"s\": \"\\uD83D\\uDE00\"}";
    CHECK(tripi_strict_cfg_parse(lone_hi, strlen(lone_hi), 0, err, sizeof(err)) == NULL, "lone high surrogate rejected");
    CHECK(tripi_strict_cfg_parse(lone_lo, strlen(lone_lo), 0, err, sizeof(err)) == NULL, "lone low surrogate rejected");
    CHECK(tripi_strict_cfg_parse(lone_key, strlen(lone_key), 0, err, sizeof(err)) == NULL, "lone surrogate key rejected");
    j = tripi_strict_cfg_parse(good_sur, strlen(good_sur), 0, err, sizeof(err));
    CHECK(j != NULL, "valid surrogate pair accepted: %s", err);
    if (j) {
        const char *s = tripi_json_get_str(j, "s", "");
        CHECK(strcmp(s, "\xF0\x9F\x98\x80") == 0, "surrogate pair decoded to UTF-8 U+1F600");
        tripi_json_free(j);
    }

    /* Invalid raw UTF-8 bytes */
    const char bad_u8[] = "{\"s\": \"bad\xFF\"}";
    CHECK(tripi_strict_cfg_parse(bad_u8, sizeof(bad_u8) - 1, 0, err, sizeof(err)) == NULL,
          "invalid raw UTF-8 byte rejected");
    const char overlong_u8[] = "{\"s\": \"\xC0\xAF\"}";
    CHECK(tripi_strict_cfg_parse(overlong_u8, sizeof(overlong_u8) - 1, 0, err, sizeof(err)) == NULL,
          "overlong UTF-8 rejected");

    printf("ok (4) trailing data, whitespace, UTF-8, and surrogate validation\n");
}

/* ---- Realistic H2 (Auth) and S3 (Model Catalog) local schema tests ---- */

typedef struct {
    int  n_keys;
    char tenants[4][64];
    int64_t rpm[4];
} MockAuthCfg;

static int parse_scope_elem(size_t idx, const TriPiJson *elem, void *ctx, char *err, size_t err_cap) {
    (void)idx;
    (void)ctx;
    const char *sc = NULL;
    if (tripi_strict_cfg_as_str(elem, 1, 32, &sc, NULL, err, err_cap) != 0) return -1;
    if (strcmp(sc, "inference") != 0 && strcmp(sc, "metrics") != 0 && strcmp(sc, "admin") != 0) {
        snprintf(err, err_cap, "unknown auth scope '%s'", sc);
        return -1;
    }
    return 0;
}

static int parse_scopes_field(const char *key, const TriPiJson *val, void *ctx, char *err, size_t err_cap) {
    (void)key;
    return tripi_strict_cfg_validate_array(val, 1, 3, parse_scope_elem, ctx, err, err_cap);
}

static int parse_auth_entry(size_t idx, const TriPiJson *elem, void *ctx, char *err, size_t err_cap) {
    MockAuthCfg *cfg = (MockAuthCfg *)ctx;
    if (idx >= 4) { snprintf(err, err_cap, "too many entries"); return -1; }
    const char *digest = NULL;
    const char *tenant = NULL;
    int64_t rpm = 60;
    const TriPiCfgField fields[] = {
        TRIPI_CFG_STR("key_sha256", TRIPI_CFG_FLAG_REQUIRED, &digest, NULL, 64, 64),
        TRIPI_CFG_STR("tenant_id",  TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY, &tenant, NULL, 1, 63),
        TRIPI_CFG_I64("rpm_limit",  0, &rpm, NULL, 1, 100000),
        TRIPI_CFG_ARR("scopes",     TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY, NULL, NULL, 3, parse_scopes_field),
    };
    if (tripi_strict_cfg_validate_object(elem, fields, sizeof(fields) / sizeof(fields[0]),
                                         cfg, err, err_cap) != 0) {
        return -1;
    }
    snprintf(cfg->tenants[cfg->n_keys], sizeof(cfg->tenants[0]), "%s", tenant);
    cfg->rpm[cfg->n_keys] = rpm;
    cfg->n_keys++;
    return 0;
}

static int parse_auth_keys_cb(const char *key, const TriPiJson *val, void *ctx, char *err, size_t err_cap) {
    (void)key;
    return tripi_strict_cfg_validate_array(val, 1, 64, parse_auth_entry, ctx, err, err_cap);
}

static void test_schema_validation_and_file_io(void) {
    char err[256] = {0};

    /* Valid H2-style auth config */
    const char *auth_ok =
        "{"
        "  \"keys\": ["
        "    {"
        "      \"key_sha256\": \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\","
        "      \"tenant_id\": \"team-a\","
        "      \"rpm_limit\": 120,"
        "      \"scopes\": [\"inference\", \"metrics\"]"
        "    }"
        "  ],"
        "  \"strict_mode\": true,"
        "  \"optional_note\": null"
        "}";

    TriPiJson *root = tripi_strict_cfg_parse(auth_ok, strlen(auth_ok), 0, err, sizeof(err));
    CHECK(root != NULL, "parse valid auth cfg: %s", err);
    if (root) {
        MockAuthCfg auth = {0};
        bool strict_mode = false, saw_strict = false, saw_note = false;
        const char *note = "default";
        const TriPiCfgField top_fields[] = {
            TRIPI_CFG_ARR("keys", TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY, NULL, NULL, 64, parse_auth_keys_cb),
            TRIPI_CFG_BOOL("strict_mode", 0, &strict_mode, &saw_strict),
            TRIPI_CFG_STR("optional_note", TRIPI_CFG_FLAG_NULLABLE, &note, &saw_note, 0, 128),
        };
        CHECK(tripi_strict_cfg_validate_object(root, top_fields, sizeof(top_fields) / sizeof(top_fields[0]),
                                               &auth, err, sizeof(err)) == 0,
              "validate valid auth schema: %s", err);
        CHECK(auth.n_keys == 1 && strcmp(auth.tenants[0], "team-a") == 0 && auth.rpm[0] == 120,
              "extracted auth fields");
        CHECK(strict_mode == true && saw_strict == true, "extracted bool + present");
        CHECK(strcmp(note, "default") == 0 && saw_note == false, "nullable null preserves default");

        /* Allowed-key helper check */
        const char *allowed[] = { "keys", "strict_mode", "optional_note" };
        CHECK(tripi_strict_cfg_check_allowed_keys(root, allowed, 3, err, sizeof(err)) == 0,
              "check_allowed_keys passes on valid object");
        const char *allowed_short[] = { "keys", "strict_mode" };
        CHECK(tripi_strict_cfg_check_allowed_keys(root, allowed_short, 2, err, sizeof(err)) != 0,
              "check_allowed_keys rejects extra key");
        tripi_json_free(root);
    }

    /* Unknown field (e.g. plaintext api_key smuggling) rejected */
    const char *auth_unknown =
        "{"
        "  \"keys\": ["
        "    {"
        "      \"key_sha256\": \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\","
        "      \"api_key\": \"plaintext-secret\","
        "      \"tenant_id\": \"team-a\","
        "      \"scopes\": [\"inference\"]"
        "    }"
        "  ]"
        "}";
    root = tripi_strict_cfg_parse(auth_unknown, strlen(auth_unknown), 0, err, sizeof(err));
    CHECK(root != NULL, "syntax ok before schema");
    if (root) {
        MockAuthCfg auth = {0};
        const TriPiCfgField top_fields[] = {
            TRIPI_CFG_ARR("keys", TRIPI_CFG_FLAG_REQUIRED, NULL, NULL, 64, parse_auth_keys_cb),
        };
        CHECK(tripi_strict_cfg_validate_object(root, top_fields, 1, &auth, err, sizeof(err)) != 0,
              "unknown key 'api_key' must be rejected");
        CHECK(strstr(err, "api_key") != NULL, "error names unknown key: %s", err);
        tripi_json_free(root);
    }

    /* Missing required field rejected */
    const char *auth_missing = "{}";
    root = tripi_strict_cfg_parse(auth_missing, strlen(auth_missing), 0, err, sizeof(err));
    CHECK(root != NULL, "parse empty obj");
    if (root) {
        MockAuthCfg auth = {0};
        const TriPiCfgField top_fields[] = {
            TRIPI_CFG_ARR("keys", TRIPI_CFG_FLAG_REQUIRED, NULL, NULL, 64, parse_auth_keys_cb),
        };
        CHECK(tripi_strict_cfg_validate_object(root, top_fields, 1, &auth, err, sizeof(err)) != 0,
              "missing required 'keys' rejected");
        tripi_json_free(root);
    }

    /* S3-style catalog with 64-bit ram_budget_bytes > 2^53 & bounded file read */
    const char *s3_ok =
        "{"
        "  \"ram_budget_bytes\": 9007199254740993,"
        "  \"default_ttl_s\": 300,"
        "  \"preload\": true,"
        "  \"temp\": 0.7"
        "}";
    char tmpl[] = "/tmp/tripi_strict_cfg_test_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp");
    if (fd >= 0) {
        ssize_t nw = write(fd, s3_ok, strlen(s3_ok));
        close(fd);
        CHECK(nw == (ssize_t)strlen(s3_ok), "write temp cfg");

        /* Over-limit rejected */
        CHECK(tripi_strict_cfg_parse_file(tmpl, 16, err, sizeof(err)) == NULL,
              "oversized config file rejected by max_bytes");

        /* Within limit accepted */
        TriPiJson *froot = tripi_strict_cfg_parse_file(tmpl, 4096, err, sizeof(err));
        CHECK(froot != NULL, "parse_file succeeded: %s", err);
        if (froot) {
            uint64_t ram_budget = 0;
            int64_t ttl = 0;
            bool preload = false;
            double temp = 0.0;
            const TriPiCfgField s3_fields[] = {
                TRIPI_CFG_U64("ram_budget_bytes", TRIPI_CFG_FLAG_REQUIRED, &ram_budget, NULL, 1, UINT64_MAX),
                TRIPI_CFG_I64("default_ttl_s",    0, &ttl, NULL, -1, 86400),
                TRIPI_CFG_BOOL("preload",         0, &preload, NULL),
                TRIPI_CFG_F64("temp",             0, &temp, NULL, 0.0, 2.0),
            };
            CHECK(tripi_strict_cfg_validate_object(froot, s3_fields, 4, NULL, err, sizeof(err)) == 0,
                  "S3 schema validation passed: %s", err);
            CHECK(ram_budget == 9007199254740993ULL && ttl == 300 && preload && fabs(temp - 0.7) < 1e-12,
                  "S3 exact values preserved");
            tripi_json_free(froot);
        }
        unlink(tmpl);
    }

    /* Non-regular file (directory) and missing file rejected */
    CHECK(tripi_strict_cfg_parse_file("/tmp", 4096, err, sizeof(err)) == NULL, "directory rejected");
    CHECK(tripi_strict_cfg_parse_file("/tmp/tripi_does_not_exist_99999.json", 4096, err, sizeof(err)) == NULL,
          "missing file rejected");

    printf("ok (5) H2/S3 declarative schemas, callbacks, and bounded file I/O\n");
}

int main(void) {
    test_json_nul_key_parse_time();
    test_duplicate_keys_all_levels();
    test_exact_64bit_numbers_and_rejections();
    test_trailing_data_and_utf8();
    test_schema_validation_and_file_io();

    if (g_failures != 0) {
        fprintf(stderr, "test_strict_cfg_unit: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    printf("test_strict_cfg_unit: ALL PASS\n");
    return 0;
}
