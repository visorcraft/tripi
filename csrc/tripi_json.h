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

typedef struct TriPiJson TriPiJson;

struct TriPiJson {
    TriPiJsonType type;
    union {
        bool   b;
        double num;
        struct { char *s; size_t len; } str;
        struct { TriPiJson **items; size_t len; size_t cap; } arr;
        struct { char **keys; TriPiJson **vals; size_t len; size_t cap; } obj;
    } v;
};

/* Parse UTF-8 JSON buffer into a TriPiJson tree. Returns NULL on syntax error. */
TriPiJson *tripi_json_parse(const char *src, size_t len);
TriPiJson *tripi_json_parse_file(const char *path);
void       tripi_json_free(TriPiJson *j);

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
