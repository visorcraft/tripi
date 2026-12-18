/*
 * tripi_json.c - Minimal, zero-dependency, fuzz-safe JSON parser & writer for Pure-C TriPi.
 */
#define _GNU_SOURCE
#include "tripi_json.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JSON_MAX_DEPTH 64

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
    int         depth;
} Parser;

static void skip_ws(Parser *p) {
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') p->pos++;
        else break;
    }
}

static TriPiJson *new_node(TriPiJsonType t) {
    TriPiJson *j = (TriPiJson *)calloc(1, sizeof(TriPiJson));
    if (j) j->type = t;
    return j;
}

void tripi_json_free(TriPiJson *j) {
    if (!j) return;
    if (j->type == TRIPI_JSON_STRING) {
        free(j->v.str.s);
    } else if (j->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < j->v.arr.len; i++) tripi_json_free(j->v.arr.items[i]);
        free(j->v.arr.items);
    } else if (j->type == TRIPI_JSON_OBJECT) {
        for (size_t i = 0; i < j->v.obj.len; i++) {
            free(j->v.obj.keys[i]);
            tripi_json_free(j->v.obj.vals[i]);
        }
        free(j->v.obj.keys);
        free(j->v.obj.vals);
    }
    free(j);
}

static int parse_hex4(const char *s, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(10 + c - 'A');
        else return -1;
    }
    *out = v;
    return 0;
}

static void sb_append_utf8(TriPiJsonBuf *jb, uint32_t cp) {
    char tmp[4];
    if (cp < 0x80) {
        tmp[0] = (char)cp;
        tripi_jb_raw(jb, tmp, 1);
    } else if (cp < 0x800) {
        tmp[0] = (char)(0xC0u | (cp >> 6));
        tmp[1] = (char)(0x80u | (cp & 0x3Fu));
        tripi_jb_raw(jb, tmp, 2);
    } else if (cp < 0x10000) {
        tmp[0] = (char)(0xE0u | (cp >> 12));
        tmp[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[2] = (char)(0x80u | (cp & 0x3Fu));
        tripi_jb_raw(jb, tmp, 3);
    } else {
        tmp[0] = (char)(0xF0u | (cp >> 18));
        tmp[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        tmp[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[3] = (char)(0x80u | (cp & 0x3Fu));
        tripi_jb_raw(jb, tmp, 4);
    }
}

static int parse_raw_string(Parser *p, char **out_s, size_t *out_len) {
    if (p->pos >= p->len || p->s[p->pos] != '"') return -1;
    p->pos++;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 64);
    while (p->pos < p->len) {
        char c = p->s[p->pos++];
        if (c == '"') {
            *out_s = jb.buf ? jb.buf : strdup("");
            if (out_len) *out_len = jb.len;
            return 0;
        }
        if ((unsigned char)c < 0x20) {
            tripi_jb_free(&jb);
            return -1;
        }
        if (c == '\\') {
            if (p->pos >= p->len) { tripi_jb_free(&jb); return -1; }
            char e = p->s[p->pos++];
            switch (e) {
                case '"':  tripi_jb_putc(&jb, '"');  break;
                case '\\': tripi_jb_putc(&jb, '\\'); break;
                case '/':  tripi_jb_putc(&jb, '/');  break;
                case 'b':  tripi_jb_putc(&jb, '\b'); break;
                case 'f':  tripi_jb_putc(&jb, '\f'); break;
                case 'n':  tripi_jb_putc(&jb, '\n'); break;
                case 'r':  tripi_jb_putc(&jb, '\r'); break;
                case 't':  tripi_jb_putc(&jb, '\t'); break;
                case 'u': {
                    if (p->pos + 4 > p->len) { tripi_jb_free(&jb); return -1; }
                    uint32_t cp = 0;
                    if (parse_hex4(p->s + p->pos, &cp) != 0) { tripi_jb_free(&jb); return -1; }
                    p->pos += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF &&
                        p->pos + 6 <= p->len && p->s[p->pos] == '\\' && p->s[p->pos + 1] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(p->s + p->pos + 2, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                            p->pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    sb_append_utf8(&jb, cp);
                    break;
                }
                default:
                    tripi_jb_free(&jb);
                    return -1;
            }
        } else {
            tripi_jb_putc(&jb, c);
        }
    }
    tripi_jb_free(&jb);
    return -1;
}

static TriPiJson *parse_value(Parser *p);

static TriPiJson *parse_array(Parser *p) {
    if (p->depth >= JSON_MAX_DEPTH) return NULL;
    p->depth++;
    p->pos++; /* skip '[' */
    TriPiJson *arr = new_node(TRIPI_JSON_ARRAY);
    if (!arr) { p->depth--; return NULL; }
    skip_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') {
        p->pos++;
        p->depth--;
        return arr;
    }
    while (p->pos < p->len) {
        TriPiJson *item = parse_value(p);
        if (!item) { tripi_json_free(arr); p->depth--; return NULL; }
        if (arr->v.arr.len >= arr->v.arr.cap) {
            size_t ncap = arr->v.arr.cap ? arr->v.arr.cap * 2 : 8;
            TriPiJson **ni = (TriPiJson **)realloc(arr->v.arr.items, ncap * sizeof(TriPiJson *));
            if (!ni) { tripi_json_free(item); tripi_json_free(arr); p->depth--; return NULL; }
            arr->v.arr.items = ni;
            arr->v.arr.cap = ncap;
        }
        arr->v.arr.items[arr->v.arr.len++] = item;
        skip_ws(p);
        if (p->pos < p->len && p->s[p->pos] == ',') {
            p->pos++;
            skip_ws(p);
            continue;
        }
        if (p->pos < p->len && p->s[p->pos] == ']') {
            p->pos++;
            p->depth--;
            return arr;
        }
        break;
    }
    tripi_json_free(arr);
    p->depth--;
    return NULL;
}

static TriPiJson *parse_object(Parser *p) {
    if (p->depth >= JSON_MAX_DEPTH) return NULL;
    p->depth++;
    p->pos++; /* skip '{' */
    TriPiJson *obj = new_node(TRIPI_JSON_OBJECT);
    if (!obj) { p->depth--; return NULL; }
    skip_ws(p);
    if (p->pos < p->len && p->s[p->pos] == '}') {
        p->pos++;
        p->depth--;
        return obj;
    }
    while (p->pos < p->len) {
        skip_ws(p);
        char *key = NULL;
        size_t klen = 0;
        if (parse_raw_string(p, &key, &klen) != 0) { tripi_json_free(obj); p->depth--; return NULL; }
        skip_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != ':') { free(key); tripi_json_free(obj); p->depth--; return NULL; }
        p->pos++;
        TriPiJson *val = parse_value(p);
        if (!val) { free(key); tripi_json_free(obj); p->depth--; return NULL; }
        if (obj->v.obj.len >= obj->v.obj.cap) {
            size_t ncap = obj->v.obj.cap ? obj->v.obj.cap * 2 : 8;
            char **nk = (char **)realloc(obj->v.obj.keys, ncap * sizeof(char *));
            TriPiJson **nv = (TriPiJson **)realloc(obj->v.obj.vals, ncap * sizeof(TriPiJson *));
            if (!nk || !nv) {
                if (nk) obj->v.obj.keys = nk;
                if (nv) obj->v.obj.vals = nv;
                free(key); tripi_json_free(val); tripi_json_free(obj); p->depth--; return NULL;
            }
            obj->v.obj.keys = nk;
            obj->v.obj.vals = nv;
            obj->v.obj.cap  = ncap;
        }
        obj->v.obj.keys[obj->v.obj.len] = key;
        obj->v.obj.vals[obj->v.obj.len] = val;
        obj->v.obj.len++;
        skip_ws(p);
        if (p->pos < p->len && p->s[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->pos < p->len && p->s[p->pos] == '}') {
            p->pos++;
            p->depth--;
            return obj;
        }
        break;
    }
    tripi_json_free(obj);
    p->depth--;
    return NULL;
}

static TriPiJson *parse_number(Parser *p) {
    size_t start = p->pos;
    if (p->pos < p->len && p->s[p->pos] == '-') p->pos++;
    if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) return NULL;
    while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    if (p->pos < p->len && p->s[p->pos] == '.') {
        p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) return NULL;
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    }
    if (p->pos < p->len && (p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
        p->pos++;
        if (p->pos < p->len && (p->s[p->pos] == '+' || p->s[p->pos] == '-')) p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) return NULL;
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    }
    size_t n = p->pos - start;
    char tmp[128];
    if (n >= sizeof(tmp)) return NULL;
    memcpy(tmp, p->s + start, n);
    tmp[n] = '\0';
    char *endp = NULL;
    double val = strtod(tmp, &endp);
    if (endp != tmp + n) return NULL;
    TriPiJson *j = new_node(TRIPI_JSON_NUMBER);
    if (j) j->v.num = val;
    return j;
}

static TriPiJson *parse_value(Parser *p) {
    skip_ws(p);
    if (p->pos >= p->len) return NULL;
    char c = p->s[p->pos];
    if (c == '{') return parse_object(p);
    if (c == '[') return parse_array(p);
    if (c == '"') {
        char *s = NULL;
        size_t sl = 0;
        if (parse_raw_string(p, &s, &sl) != 0) return NULL;
        TriPiJson *j = new_node(TRIPI_JSON_STRING);
        if (!j) { free(s); return NULL; }
        j->v.str.s = s;
        j->v.str.len = sl;
        return j;
    }
    if (c == '-' || isdigit((unsigned char)c)) return parse_number(p);
    if (p->pos + 4 <= p->len && memcmp(p->s + p->pos, "true", 4) == 0) {
        p->pos += 4;
        TriPiJson *j = new_node(TRIPI_JSON_BOOL);
        if (j) j->v.b = true;
        return j;
    }
    if (p->pos + 5 <= p->len && memcmp(p->s + p->pos, "false", 5) == 0) {
        p->pos += 5;
        TriPiJson *j = new_node(TRIPI_JSON_BOOL);
        if (j) j->v.b = false;
        return j;
    }
    if (p->pos + 4 <= p->len && memcmp(p->s + p->pos, "null", 4) == 0) {
        p->pos += 4;
        return new_node(TRIPI_JSON_NULL);
    }
    return NULL;
}

TriPiJson *tripi_json_parse(const char *src, size_t len) {
    if (!src) return NULL;
    Parser p = { src, len, 0, 0 };
    TriPiJson *j = parse_value(&p);
    if (!j) return NULL;
    skip_ws(&p);
    if (p.pos != p.len) {
        tripi_json_free(j);
        return NULL;
    }
    return j;
}

TriPiJson *tripi_json_parse_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0 || sz > (256L * 1024L * 1024L)) { fclose(fp); return NULL; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    TriPiJson *j = tripi_json_parse(buf, got);
    free(buf);
    return j;
}

const TriPiJson *tripi_json_get(const TriPiJson *obj, const char *key) {
    if (!obj || obj->type != TRIPI_JSON_OBJECT || !key) return NULL;
    for (size_t i = 0; i < obj->v.obj.len; i++) {
        if (strcmp(obj->v.obj.keys[i], key) == 0) return obj->v.obj.vals[i];
    }
    return NULL;
}

const char *tripi_json_get_str(const TriPiJson *obj, const char *key, const char *def) {
    const TriPiJson *v = tripi_json_get(obj, key);
    return (v && v->type == TRIPI_JSON_STRING && v->v.str.s) ? v->v.str.s : def;
}

double tripi_json_get_num(const TriPiJson *obj, const char *key, double def) {
    const TriPiJson *v = tripi_json_get(obj, key);
    return (v && v->type == TRIPI_JSON_NUMBER) ? v->v.num : def;
}

int64_t tripi_json_get_i64(const TriPiJson *obj, const char *key, int64_t def) {
    const TriPiJson *v = tripi_json_get(obj, key);
    return (v && v->type == TRIPI_JSON_NUMBER) ? (int64_t)llround(v->v.num) : def;
}

bool tripi_json_get_bool(const TriPiJson *obj, const char *key, bool def) {
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v) return def;
    if (v->type == TRIPI_JSON_BOOL) return v->v.b;
    if (v->type == TRIPI_JSON_NUMBER) return v->v.num != 0.0;
    return def;
}

size_t tripi_json_len(const TriPiJson *j) {
    if (!j) return 0;
    if (j->type == TRIPI_JSON_ARRAY)  return j->v.arr.len;
    if (j->type == TRIPI_JSON_OBJECT) return j->v.obj.len;
    if (j->type == TRIPI_JSON_STRING) return j->v.str.len;
    return 0;
}

const TriPiJson *tripi_json_at(const TriPiJson *arr, size_t idx) {
    if (!arr || arr->type != TRIPI_JSON_ARRAY || idx >= arr->v.arr.len) return NULL;
    return arr->v.arr.items[idx];
}

/* ============================================================================
 * Dynamic JSON String Builder
 * ============================================================================ */
void tripi_jb_init(TriPiJsonBuf *jb, size_t init_cap) {
    jb->len = 0;
    jb->cap = init_cap ? init_cap : 256;
    jb->buf = (char *)malloc(jb->cap);
    if (jb->buf) jb->buf[0] = '\0';
}

void tripi_jb_free(TriPiJsonBuf *jb) {
    if (!jb) return;
    free(jb->buf);
    jb->buf = NULL;
    jb->len = jb->cap = 0;
}

static void jb_ensure(TriPiJsonBuf *jb, size_t extra) {
    if (!jb || !jb->buf) return;
    if (extra > SIZE_MAX - jb->len - 1u) {
        free(jb->buf);
        jb->buf = NULL;
        jb->len = jb->cap = 0;
        return;
    }
    if (jb->len + extra + 1 <= jb->cap) return;
    size_t ncap = jb->cap ? jb->cap : 256;
    while (jb->len + extra + 1 > ncap) {
        if (ncap > SIZE_MAX / 2u) {
            free(jb->buf);
            jb->buf = NULL;
            jb->len = jb->cap = 0;
            return;
        }
        ncap *= 2;
    }
    char *nb = (char *)realloc(jb->buf, ncap);
    if (!nb) {
        free(jb->buf);
        jb->buf = NULL;
        jb->len = jb->cap = 0;
        return;
    }
    jb->buf = nb;
    jb->cap = ncap;
}

void tripi_jb_raw(TriPiJsonBuf *jb, const char *s, size_t n) {
    if (!jb || !s || n == 0) return;
    jb_ensure(jb, n);
    if (!jb->buf) return;
    memcpy(jb->buf + jb->len, s, n);
    jb->len += n;
    jb->buf[jb->len] = '\0';
}

void tripi_jb_puts(TriPiJsonBuf *jb, const char *s) {
    if (s) tripi_jb_raw(jb, s, strlen(s));
}

void tripi_jb_putc(TriPiJsonBuf *jb, char c) {
    jb_ensure(jb, 1);
    if (!jb->buf) return;
    jb->buf[jb->len++] = c;
    jb->buf[jb->len] = '\0';
}

void tripi_jb_printf(TriPiJsonBuf *jb, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((size_t)n < sizeof(tmp)) {
        tripi_jb_raw(jb, tmp, (size_t)n);
    } else {
        char *big = (char *)malloc((size_t)n + 1);
        if (!big) {
            free(jb->buf);
            jb->buf = NULL;
            jb->len = jb->cap = 0;
            return;
        }
        va_start(ap, fmt);
        vsnprintf(big, (size_t)n + 1, fmt, ap);
        va_end(ap);
        tripi_jb_raw(jb, big, (size_t)n);
        free(big);
    }
}

void tripi_jb_str(TriPiJsonBuf *jb, const char *s, size_t n) {
    tripi_jb_putc(jb, '"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  tripi_jb_raw(jb, "\\\"", 2); break;
            case '\\': tripi_jb_raw(jb, "\\\\", 2); break;
            case '\b': tripi_jb_raw(jb, "\\b", 2);  break;
            case '\f': tripi_jb_raw(jb, "\\f", 2);  break;
            case '\n': tripi_jb_raw(jb, "\\n", 2);  break;
            case '\r': tripi_jb_raw(jb, "\\r", 2);  break;
            case '\t': tripi_jb_raw(jb, "\\t", 2);  break;
            default:
                if (c < 0x20) {
                    tripi_jb_printf(jb, "\\u%04x", (unsigned)c);
                } else {
                    tripi_jb_putc(jb, (char)c);
                }
                break;
        }
    }
    tripi_jb_putc(jb, '"');
}

void tripi_jb_cstr(TriPiJsonBuf *jb, const char *s) {
    tripi_jb_str(jb, s ? s : "", s ? strlen(s) : 0);
}

static void jb_json_rec(TriPiJsonBuf *jb, const TriPiJson *j, int depth) {
    if (!jb || !jb->buf) return;
    if (!j || depth > 128) {
        tripi_jb_raw(jb, "null", 4);
        return;
    }
    switch (j->type) {
        case TRIPI_JSON_NULL:
            tripi_jb_raw(jb, "null", 4);
            break;
        case TRIPI_JSON_BOOL:
            if (j->v.b) tripi_jb_raw(jb, "true", 4);
            else        tripi_jb_raw(jb, "false", 5);
            break;
        case TRIPI_JSON_NUMBER: {
            double d = j->v.num;
            if (!isfinite(d)) {
                tripi_jb_raw(jb, "null", 4);
            } else if (d == 0.0) {
                tripi_jb_putc(jb, '0');
            } else if (trunc(d) == d && fabs(d) < 9007199254740992.0) {
                tripi_jb_printf(jb, "%lld", (long long)d);
            } else {
                tripi_jb_printf(jb, "%.15g", d);
            }
            break;
        }
        case TRIPI_JSON_STRING:
            tripi_jb_str(jb, j->v.str.s ? j->v.str.s : "", j->v.str.len);
            break;
        case TRIPI_JSON_ARRAY:
            tripi_jb_putc(jb, '[');
            for (size_t i = 0; i < j->v.arr.len; i++) {
                if (i > 0) tripi_jb_putc(jb, ',');
                jb_json_rec(jb, j->v.arr.items[i], depth + 1);
            }
            tripi_jb_putc(jb, ']');
            break;
        case TRIPI_JSON_OBJECT:
            tripi_jb_putc(jb, '{');
            for (size_t i = 0; i < j->v.obj.len; i++) {
                if (i > 0) tripi_jb_putc(jb, ',');
                tripi_jb_cstr(jb, j->v.obj.keys[i] ? j->v.obj.keys[i] : "");
                tripi_jb_putc(jb, ':');
                jb_json_rec(jb, j->v.obj.vals[i], depth + 1);
            }
            tripi_jb_putc(jb, '}');
            break;
    }
}

void tripi_jb_json(TriPiJsonBuf *jb, const TriPiJson *j) {
    jb_json_rec(jb, j, 0);
}
