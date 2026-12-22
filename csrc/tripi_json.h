/*
 * tripi_json.h - Minimal, zero-dependency, fuzz-safe JSON parser & writer for Pure-C TriPi.
 */
#ifndef TRIPI_JSON_H
#define TRIPI_JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_JSON_NULL   = 0,
    TRIPI_JSON_BOOL   = 1,
    TRIPI_JSON_NUMBER = 2,
    TRIPI_JSON_STRING = 3,
    TRIPI_JSON_ARRAY  = 4,
    TRIPI_JSON_OBJECT = 5,
} TriPiJsonType;

/* Exact number lexeme metadata flags stored on TRIPI_JSON_NUMBER nodes. */
enum {
    TRIPI_JSON_NUM_HAS_INT64    = 1u << 0, /* exact signed 64-bit integer lexeme (no frac/exp/lead-zero, fits int64_t) */
    TRIPI_JSON_NUM_HAS_UINT64   = 1u << 1, /* exact unsigned 64-bit integer lexeme (no frac/exp/lead-zero/minus, fits uint64_t) */
    TRIPI_JSON_NUM_HAS_FRAC     = 1u << 2, /* lexeme contained decimal point '.' */
    TRIPI_JSON_NUM_HAS_EXP      = 1u << 3, /* lexeme contained exponent 'e' or 'E' */
    TRIPI_JSON_NUM_NEGATIVE     = 1u << 4, /* lexeme started with '-' */
    TRIPI_JSON_NUM_LEAD_ZERO    = 1u << 5, /* lexeme had non-RFC-8259 leading zero (e.g. 01, -00) */
    TRIPI_JSON_NUM_INT_OVERFLOW = 1u << 6, /* integer lexeme exceeded signed/unsigned 64-bit range */
    TRIPI_JSON_NUM_F64_OVERFLOW = 1u << 7, /* double conversion overflowed to non-finite */
};

/* Optional strict parsing flags for tripi_json_parse_ex(). */
enum {
    TRIPI_JSON_PARSE_STRICT_KEYS    = 1u << 0, /* reject duplicate keys at any object level */
    TRIPI_JSON_PARSE_NO_STRING_NUL  = 1u << 1, /* reject embedded NUL (\u0000) in string values */
    TRIPI_JSON_PARSE_STRICT_NUMBERS = 1u << 2, /* reject leading zeros and non-finite double overflow */
    TRIPI_JSON_PARSE_STRICT_UTF8    = 1u << 3, /* reject lone UTF-16 surrogates and invalid UTF-8 */
    TRIPI_JSON_PARSE_STRICT         = (TRIPI_JSON_PARSE_STRICT_KEYS |
                                       TRIPI_JSON_PARSE_NO_STRING_NUL |
                                       TRIPI_JSON_PARSE_STRICT_NUMBERS |
                                       TRIPI_JSON_PARSE_STRICT_UTF8),
};

typedef struct TriPiJson TriPiJson;

struct TriPiJson {
    TriPiJsonType type;
    uint32_t      num_flags; /* TRIPI_JSON_NUM_* for TRIPI_JSON_NUMBER */
    union {
        bool   b;
        double num;
        struct { char *s; size_t len; } str;
        struct { TriPiJson **items; size_t len; size_t cap; } arr;
        struct { char **keys; TriPiJson **vals; size_t len; size_t cap; } obj;
    } v;
    /* Exact integer values parsed directly from raw lexeme (valid per num_flags). */
    struct {
        int64_t  i64;
        uint64_t u64;
    } num_exact;
};

/* Parse UTF-8 JSON buffer into a TriPiJson tree. Returns NULL on syntax error.
 * Always rejects embedded NUL bytes inside JSON object keys at parse time. */
TriPiJson *tripi_json_parse(const char *src, size_t len);
TriPiJson *tripi_json_parse_ex(const char *src, size_t len, unsigned flags,
                               char *err_buf, size_t err_cap);
TriPiJson *tripi_json_parse_file(const char *path);
void       tripi_json_free(TriPiJson *j);

/* Exact lexeme/string helpers (header-inline so callers need no extra DSO exports). */
static inline bool tripi_json_as_i64_exact(const TriPiJson *j, int64_t *out) {
    if (!j || j->type != TRIPI_JSON_NUMBER) return false;
    if ((j->num_flags & TRIPI_JSON_NUM_HAS_INT64) == 0u) return false;
    if (out) *out = j->num_exact.i64;
    return true;
}

static inline bool tripi_json_as_u64_exact(const TriPiJson *j, uint64_t *out) {
    if (!j || j->type != TRIPI_JSON_NUMBER) return false;
    if ((j->num_flags & TRIPI_JSON_NUM_HAS_UINT64) == 0u) return false;
    if (out) *out = j->num_exact.u64;
    return true;
}

static inline bool tripi_json_as_f64_finite(const TriPiJson *j, double *out) {
    if (!j || j->type != TRIPI_JSON_NUMBER) return false;
    if ((j->num_flags & (TRIPI_JSON_NUM_LEAD_ZERO | TRIPI_JSON_NUM_F64_OVERFLOW)) != 0u) return false;
    if (j->v.num != j->v.num) return false; /* NaN guard */
    if (out) *out = j->v.num;
    return true;
}

static inline bool tripi_json_str_has_nul(const TriPiJson *j) {
    if (!j || j->type != TRIPI_JSON_STRING || !j->v.str.s) return false;
    for (size_t i = 0; i < j->v.str.len; i++) {
        if (j->v.str.s[i] == '\0') return true;
    }
    return false;
}

/* Safe accessors */
const TriPiJson *tripi_json_get(const TriPiJson *obj, const char *key);
const char      *tripi_json_get_str(const TriPiJson *obj, const char *key, const char *def);
double           tripi_json_get_num(const TriPiJson *obj, const char *key, double def);
int64_t          tripi_json_get_i64(const TriPiJson *obj, const char *key, int64_t def);
bool             tripi_json_get_bool(const TriPiJson *obj, const char *key, bool def);
size_t           tripi_json_len(const TriPiJson *j);
const TriPiJson *tripi_json_at(const TriPiJson *arr, size_t idx);

/* Dynamic JSON string builder with RFC 8259 string escaping */
typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} TriPiJsonBuf;

void tripi_jb_init(TriPiJsonBuf *jb, size_t init_cap);
void tripi_jb_free(TriPiJsonBuf *jb);
void tripi_jb_raw(TriPiJsonBuf *jb, const char *s, size_t n);
void tripi_jb_puts(TriPiJsonBuf *jb, const char *s);
void tripi_jb_putc(TriPiJsonBuf *jb, char c);
void tripi_jb_printf(TriPiJsonBuf *jb, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void tripi_jb_str(TriPiJsonBuf *jb, const char *s, size_t n);
void tripi_jb_cstr(TriPiJsonBuf *jb, const char *s);
void tripi_jb_json(TriPiJsonBuf *jb, const TriPiJson *j);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_JSON_H */
