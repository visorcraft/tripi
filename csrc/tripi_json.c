/*
 * tripi_json.c - Minimal, zero-dependency, fuzz-safe JSON parser & writer for Pure-C TriPi.
 */
#define _GNU_SOURCE
#include "tripi_json.h"
#include "tripi_siphash.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define JSON_MAX_DEPTH   64
#define JSON_MAX_NUM_LEN 4096u

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
    int         depth;
    unsigned    flags;
    char       *err_buf;
    size_t      err_cap;
    uint64_t    hash_k0;
    uint64_t    hash_k1;
    bool        hash_key_init;
} Parser;

static void parser_set_err(Parser *p, const char *fmt, ...) {
    if (!p || !p->err_buf || p->err_cap == 0 || p->err_buf[0] != '\0') return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p->err_buf, p->err_cap, fmt, ap);
    va_end(ap);
}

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

static bool valid_utf8_bytes(const char *s, size_t len) {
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

static int parse_raw_string(Parser *p, char **out_s, size_t *out_len, bool reject_nul) {
    if (p->pos >= p->len || p->s[p->pos] != '"') {
        parser_set_err(p, "expected '\"' to start JSON string");
        return -1;
    }
    p->pos++;
    size_t start = p->pos;
    size_t scan = start;
    while (scan < p->len) {
        unsigned char uc = (unsigned char)p->s[scan];
        if (uc == '"') {
            size_t slen = scan - start;
            char *buf = (char *)malloc(slen + 1u);
            if (!buf) {
                parser_set_err(p, "OOM allocating JSON string buffer");
                return -1;
            }
            if (slen > 0u) memcpy(buf, p->s + start, slen);
            buf[slen] = '\0';
            p->pos = scan + 1u;
            *out_s = buf;
            if (out_len) *out_len = slen;
            return 0;
        }
        if (uc == '\\' || uc < 0x20u || uc >= 0x80u) break;
        scan++;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 64);
    if (!jb.buf) {
        parser_set_err(p, "OOM allocating JSON string buffer");
        return -1;
    }
    while (p->pos < p->len) {
        char c = p->s[p->pos++];
        if (c == '"') {
            if (!jb.buf) {
                parser_set_err(p, "OOM growing JSON string buffer");
                return -1;
            }
            if (reject_nul && memchr(jb.buf, '\0', jb.len) != NULL) {
                tripi_jb_free(&jb);
                parser_set_err(p, "embedded NUL byte not allowed in JSON string");
                return -1;
            }
            if ((p->flags & TRIPI_JSON_PARSE_STRICT_UTF8) && !valid_utf8_bytes(jb.buf, jb.len)) {
                tripi_jb_free(&jb);
                parser_set_err(p, "invalid UTF-8 sequence in JSON string");
                return -1;
            }
            *out_s = jb.buf;
            if (out_len) *out_len = jb.len;
            return 0;
        }
        if ((unsigned char)c < 0x20) {
            tripi_jb_free(&jb);
            parser_set_err(p, "unescaped control character in JSON string");
            return -1;
        }
        if (c == '\\') {
            if (p->pos >= p->len) {
                tripi_jb_free(&jb);
                parser_set_err(p, "unterminated escape sequence in JSON string");
                return -1;
            }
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
                    if (p->pos + 4 > p->len) {
                        tripi_jb_free(&jb);
                        parser_set_err(p, "truncated \\uXXXX escape");
                        return -1;
                    }
                    uint32_t cp = 0;
                    if (parse_hex4(p->s + p->pos, &cp) != 0) {
                        tripi_jb_free(&jb);
                        parser_set_err(p, "invalid hex digits in \\uXXXX escape");
                        return -1;
                    }
                    p->pos += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        bool paired = false;
                        if (p->pos + 6 <= p->len && p->s[p->pos] == '\\' && p->s[p->pos + 1] == 'u') {
                            uint32_t lo = 0;
                            if (parse_hex4(p->s + p->pos + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                p->pos += 6;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                paired = true;
                            }
                        }
                        if (!paired && (p->flags & TRIPI_JSON_PARSE_STRICT_UTF8)) {
                            tripi_jb_free(&jb);
                            parser_set_err(p, "unpaired high UTF-16 surrogate in JSON string");
                            return -1;
                        }
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        if (p->flags & TRIPI_JSON_PARSE_STRICT_UTF8) {
                            tripi_jb_free(&jb);
                            parser_set_err(p, "unpaired low UTF-16 surrogate in JSON string");
                            return -1;
                        }
                    }
                    if (cp == 0u && reject_nul) {
                        tripi_jb_free(&jb);
                        parser_set_err(p, "embedded NUL (\\u0000) not allowed in JSON string");
                        return -1;
                    }
                    sb_append_utf8(&jb, cp);
                    break;
                }
                default:
                    tripi_jb_free(&jb);
                    parser_set_err(p, "invalid escape character '\\%c' in JSON string", e);
                    return -1;
            }
        } else {
            tripi_jb_putc(&jb, c);
        }
        if (!jb.buf) {
            parser_set_err(p, "OOM growing JSON string buffer");
            return -1;
        }
    }
    tripi_jb_free(&jb);
    parser_set_err(p, "unterminated JSON string");
    return -1;
}

typedef struct {
    size_t  *slots; /* 1-based index into obj->v.obj.keys, 0 = empty */
    size_t   cap;   /* power of 2 */
    uint64_t k0;
    uint64_t k1;
} KeySet;

static int keyset_rebuild(KeySet *ks, char *const *keys, size_t count, size_t min_cap) {
    size_t cap = 32;
    while (cap < min_cap) {
        if (cap > SIZE_MAX / 2u) return -1;
        cap <<= 1;
    }
    if (cap > SIZE_MAX / sizeof(size_t)) return -1;
    size_t *slots = (size_t *)calloc(cap, sizeof(size_t));
    if (!slots) return -1;
    size_t mask = cap - 1;
    for (size_t i = 0; i < count; i++) {
        size_t sl = (size_t)tripi_siphash24(keys[i], strlen(keys[i]), ks->k0, ks->k1) & mask;
        while (slots[sl] != 0) sl = (sl + 1) & mask;
        slots[sl] = i + 1;
    }
    free(ks->slots);
    ks->slots = slots;
    ks->cap   = cap;
    return 0;
}

static int keyset_check_and_insert(KeySet *ks, Parser *p, char *const *keys, size_t cur_len,
                                   const char *key, size_t klen) {
    if (cur_len < 16 && !ks->slots) {
        for (size_t i = 0; i < cur_len; i++) {
            if (strcmp(keys[i], key) == 0) return 1; /* duplicate */
        }
        return 0;
    }
    if (!ks->slots) {
        if (!p->hash_key_init) {
            tripi_siphash24_random_key(&p->hash_k0, &p->hash_k1);
            p->hash_key_init = true;
        }
        ks->k0 = p->hash_k0;
        ks->k1 = p->hash_k1;
    }
    if (!ks->slots || cur_len >= (SIZE_MAX / 4u) - 1u || (cur_len + 1) * 2 >= ks->cap) {
        if (cur_len >= (SIZE_MAX / 4u) - 1u) return -1;
        size_t want = (cur_len + 1) * 4;
        if (want < 64) want = 64;
        if (keyset_rebuild(ks, keys, cur_len, want) != 0) return -1;
    }
    size_t mask = ks->cap - 1;
    size_t sl = (size_t)tripi_siphash24(key, klen, ks->k0, ks->k1) & mask;
    while (ks->slots[sl] != 0) {
        if (strcmp(keys[ks->slots[sl] - 1], key) == 0) return 1; /* duplicate */
        sl = (sl + 1) & mask;
    }
    ks->slots[sl] = cur_len + 1;
    return 0;
}

static TriPiJson *parse_value(Parser *p);

static TriPiJson *parse_array(Parser *p) {
    if (p->depth >= JSON_MAX_DEPTH) {
        parser_set_err(p, "maximum JSON nesting depth (%d) exceeded", JSON_MAX_DEPTH);
        return NULL;
    }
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
            if (arr->v.arr.cap > SIZE_MAX / (2u * sizeof(TriPiJson *))) {
                tripi_json_free(item); tripi_json_free(arr); p->depth--; return NULL;
            }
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
        parser_set_err(p, "expected ',' or ']' in JSON array");
        break;
    }
    parser_set_err(p, "unterminated JSON array");
    tripi_json_free(arr);
    p->depth--;
    return NULL;
}

static TriPiJson *parse_object(Parser *p) {
    if (p->depth >= JSON_MAX_DEPTH) {
        parser_set_err(p, "maximum JSON nesting depth (%d) exceeded", JSON_MAX_DEPTH);
        return NULL;
    }
    p->depth++;
    p->pos++; /* skip '{' */
    TriPiJson *obj = new_node(TRIPI_JSON_OBJECT);
    if (!obj) { p->depth--; return NULL; }
    KeySet ks = { NULL, 0, 0, 0 };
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
        /* Always reject embedded NUL bytes inside JSON object keys at parse time
         * before key length is discarded (obj.keys stores NUL-terminated C strings). */
        if (parse_raw_string(p, &key, &klen, true) != 0) {
            free(ks.slots);
            tripi_json_free(obj);
            p->depth--;
            return NULL;
        }
        if (p->flags & TRIPI_JSON_PARSE_STRICT_KEYS) {
            int dup_rc = keyset_check_and_insert(&ks, p, obj->v.obj.keys, obj->v.obj.len, key, klen);
            if (dup_rc != 0) {
                if (dup_rc > 0) parser_set_err(p, "duplicate JSON object key '%s'", key);
                else parser_set_err(p, "OOM checking duplicate JSON keys");
                free(key);
                free(ks.slots);
                tripi_json_free(obj);
                p->depth--;
                return NULL;
            }
        }
        skip_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != ':') {
            parser_set_err(p, "expected ':' after JSON object key '%s'", key);
            free(key);
            free(ks.slots);
            tripi_json_free(obj);
            p->depth--;
            return NULL;
        }
        p->pos++;
        TriPiJson *val = parse_value(p);
        if (!val) {
            free(key);
            free(ks.slots);
            tripi_json_free(obj);
            p->depth--;
            return NULL;
        }
        if (obj->v.obj.len >= obj->v.obj.cap) {
            if (obj->v.obj.cap > SIZE_MAX / (2u * sizeof(char *))) {
                free(key); tripi_json_free(val); free(ks.slots); tripi_json_free(obj); p->depth--; return NULL;
            }
            size_t ncap = obj->v.obj.cap ? obj->v.obj.cap * 2 : 8;
            char **nk = (char **)realloc(obj->v.obj.keys, ncap * sizeof(char *));
            TriPiJson **nv = (TriPiJson **)realloc(obj->v.obj.vals, ncap * sizeof(TriPiJson *));
            if (!nk || !nv) {
                if (nk) obj->v.obj.keys = nk;
                if (nv) obj->v.obj.vals = nv;
                free(key); tripi_json_free(val); free(ks.slots); tripi_json_free(obj); p->depth--; return NULL;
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
            free(ks.slots);
            p->depth--;
            return obj;
        }
        parser_set_err(p, "expected ',' or '}' in JSON object");
        break;
    }
    parser_set_err(p, "unterminated JSON object");
    free(ks.slots);
    tripi_json_free(obj);
    p->depth--;
    return NULL;
}

static TriPiJson *parse_number(Parser *p) {
    size_t start = p->pos;
    uint32_t flags = 0;
    bool neg = false;
    if (p->pos < p->len && p->s[p->pos] == '-') {
        neg = true;
        flags |= TRIPI_JSON_NUM_NEGATIVE;
        p->pos++;
    }
    if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) {
        parser_set_err(p, "invalid JSON number");
        return NULL;
    }
    size_t int_start = p->pos;
    while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    size_t int_end = p->pos;
    if (int_end - int_start > 1u && p->s[int_start] == '0') {
        flags |= TRIPI_JSON_NUM_LEAD_ZERO;
        if (p->flags & TRIPI_JSON_PARSE_STRICT_NUMBERS) {
            parser_set_err(p, "leading zeros are not allowed in JSON numbers");
            return NULL;
        }
    }
    if (p->pos < p->len && p->s[p->pos] == '.') {
        flags |= TRIPI_JSON_NUM_HAS_FRAC;
        p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) {
            parser_set_err(p, "invalid fractional JSON number");
            return NULL;
        }
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    }
    if (p->pos < p->len && (p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
        flags |= TRIPI_JSON_NUM_HAS_EXP;
        p->pos++;
        if (p->pos < p->len && (p->s[p->pos] == '+' || p->s[p->pos] == '-')) p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) {
            parser_set_err(p, "invalid exponent in JSON number");
            return NULL;
        }
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    }
    size_t n = p->pos - start;
    if (n > JSON_MAX_NUM_LEN) {
        parser_set_err(p, "JSON number lexeme exceeds maximum length (%u)", (unsigned)JSON_MAX_NUM_LEN);
        return NULL;
    }
    char stack_tmp[256];
    char *heap_tmp = NULL;
    char *nbuf = stack_tmp;
    if (n >= sizeof(stack_tmp)) {
        heap_tmp = (char *)malloc(n + 1u);
        if (!heap_tmp) {
            parser_set_err(p, "OOM allocating JSON number buffer");
            return NULL;
        }
        nbuf = heap_tmp;
    }
    memcpy(nbuf, p->s + start, n);
    nbuf[n] = '\0';
    errno = 0;
    char *endp = NULL;
    double val = strtod(nbuf, &endp);
    bool bad_num = (endp != nbuf + n);
    free(heap_tmp);
    if (bad_num) {
        parser_set_err(p, "malformed JSON number");
        return NULL;
    }
    if (!isfinite(val)) {
        flags |= TRIPI_JSON_NUM_F64_OVERFLOW;
        if (p->flags & TRIPI_JSON_PARSE_STRICT_NUMBERS) {
            parser_set_err(p, "JSON number overflows finite double range");
            return NULL;
        }
    }

    int64_t  exact_i64 = 0;
    uint64_t exact_u64 = 0;
    if ((flags & (TRIPI_JSON_NUM_HAS_FRAC | TRIPI_JSON_NUM_HAS_EXP | TRIPI_JSON_NUM_LEAD_ZERO)) == 0u) {
        uint64_t mag = 0;
        bool ovf = false;
        for (size_t i = int_start; i < int_end; i++) {
            uint64_t d = (uint64_t)(p->s[i] - '0');
            if (mag > (UINT64_MAX - d) / 10ULL) {
                ovf = true;
                break;
            }
            mag = mag * 10ULL + d;
        }
        if (ovf) {
            flags |= TRIPI_JSON_NUM_INT_OVERFLOW;
        } else if (neg) {
            const uint64_t max_neg_mag = (uint64_t)INT64_MAX + 1ULL;
            if (mag == 0ULL) {
                flags |= TRIPI_JSON_NUM_HAS_INT64;
                exact_i64 = 0;
            } else if (mag < max_neg_mag) {
                flags |= TRIPI_JSON_NUM_HAS_INT64;
                exact_i64 = -(int64_t)mag;
            } else if (mag == max_neg_mag) {
                flags |= TRIPI_JSON_NUM_HAS_INT64;
                exact_i64 = INT64_MIN;
            } else {
                flags |= TRIPI_JSON_NUM_INT_OVERFLOW;
            }
        } else {
            flags |= TRIPI_JSON_NUM_HAS_UINT64;
            exact_u64 = mag;
            if (mag <= (uint64_t)INT64_MAX) {
                flags |= TRIPI_JSON_NUM_HAS_INT64;
                exact_i64 = (int64_t)mag;
            }
        }
    }

    TriPiJson *j = new_node(TRIPI_JSON_NUMBER);
    if (!j) return NULL;
    j->v.num         = val;
    j->num_flags     = flags;
    j->num_exact.i64 = exact_i64;
    j->num_exact.u64 = exact_u64;
    return j;
}

static TriPiJson *parse_value(Parser *p) {
    skip_ws(p);
    if (p->pos >= p->len) {
        parser_set_err(p, "unexpected end of JSON input");
        return NULL;
    }
    char c = p->s[p->pos];
    if (c == '{') return parse_object(p);
    if (c == '[') return parse_array(p);
    if (c == '"') {
        char *s = NULL;
        size_t sl = 0;
        bool reject_nul = (p->flags & TRIPI_JSON_PARSE_NO_STRING_NUL) != 0u;
        if (parse_raw_string(p, &s, &sl, reject_nul) != 0) return NULL;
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
    parser_set_err(p, "unexpected token at offset %zu", p->pos);
    return NULL;
}

TriPiJson *tripi_json_parse_ex(const char *src, size_t len, unsigned flags,
                               char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!src) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "null JSON input");
        return NULL;
    }
    Parser p = { src, len, 0, 0, flags, err_buf, err_cap, 0, 0, false };
    TriPiJson *j = parse_value(&p);
    if (!j) return NULL;
    skip_ws(&p);
    if (p.pos != p.len) {
        parser_set_err(&p, "trailing data after JSON value at offset %zu", p.pos);
        tripi_json_free(j);
        return NULL;
    }
    return j;
}

TriPiJson *tripi_json_parse(const char *src, size_t len) {
    return tripi_json_parse_ex(src, len, 0u, NULL, 0);
}

TriPiJson *tripi_json_parse_file(const char *path) {
    if (!path || !path[0]) return NULL;
    int fd = -1;
    do {
        fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < 0 || st.st_size > (off_t)(256LL * 1024LL * 1024LL)) {
        close(fd);
        return NULL;
    }
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0 && (fl & O_NONBLOCK)) (void)fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
    FILE *fp = fdopen(fd, "rb");
    if (!fp) {
        close(fd);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    char *buf = (char *)malloc(sz + 1u);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t got = (sz > 0u) ? fread(buf, 1, sz, fp) : 0u;
    int io_err = ferror(fp);
    int extra = (!io_err && got == sz) ? fgetc(fp) : EOF;
    fclose(fp);
    if (io_err || got != sz || extra != EOF) {
        free(buf);
        return NULL;
    }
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
    if (!v || v->type != TRIPI_JSON_NUMBER) return def;
    if (v->num_flags & TRIPI_JSON_NUM_HAS_INT64) return v->num_exact.i64;
    if (!isfinite(v->v.num)) return def;
    if (v->v.num >= 9223372036854774784.0) return INT64_MAX;
    if (v->v.num <= -9223372036854775808.0) return INT64_MIN;
    return (int64_t)llround(v->v.num);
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
    if (!jb || (!s && n > 0)) return;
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
            if (j->num_flags & TRIPI_JSON_NUM_HAS_INT64) {
                tripi_jb_printf(jb, "%lld", (long long)j->num_exact.i64);
            } else if (j->num_flags & TRIPI_JSON_NUM_HAS_UINT64) {
                tripi_jb_printf(jb, "%llu", (unsigned long long)j->num_exact.u64);
            } else {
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
