/*
 * tripi_safetensors.c - Strict Zero-Copy Safetensors Reader (Pure GNU C11).
 */
#define _GNU_SOURCE

#include "tripi_safetensors.h"
#include "tripi_siphash.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define TRIPI_ST_MAX_HEADER_BYTES (64ULL * 1024ULL * 1024ULL)

typedef struct {
    uint8_t *base;
    size_t   size;
    bool     is_mmap;
} StShard;

struct TriPiSafetensors {
    StShard       *shards;
    int            n_shards;
    TriPiStTensor *tensors;
    uint64_t       n_tensors;
    uint64_t       cap_tensors;
    /* Open-addressing hash table for O(1) lookup + duplicate-key rejection */
    int64_t       *ht;
    uint64_t       ht_mask;
    uint64_t       hash_k0;
    uint64_t       hash_k1;
};

static void st_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static inline uint64_t st_hash_name(const TriPiSafetensors *st, const char *s) {
    return tripi_siphash24(s, strlen(s), st->hash_k0, st->hash_k1);
}

static size_t dtype_elem_bytes(TriPiStDtype dt) {
    switch (dt) {
        case TRIPI_ST_F32:  return 4;
        case TRIPI_ST_F16:  return 2;
        case TRIPI_ST_BF16: return 2;
        case TRIPI_ST_I32:  return 4;
        case TRIPI_ST_I64:  return 8;
        case TRIPI_ST_I8:   return 1;
        case TRIPI_ST_U8:   return 1;
        case TRIPI_ST_BOOL: return 1;
        default:            return 0;
    }
}

static TriPiStDtype parse_dtype_str(const char *s, size_t len) {
    if (len == 3 && memcmp(s, "F32", 3) == 0) return TRIPI_ST_F32;
    if (len == 3 && memcmp(s, "F16", 3) == 0) return TRIPI_ST_F16;
    if (len == 4 && memcmp(s, "BF16", 4) == 0) return TRIPI_ST_BF16;
    if (len == 3 && memcmp(s, "I32", 3) == 0) return TRIPI_ST_I32;
    if (len == 3 && memcmp(s, "I64", 3) == 0) return TRIPI_ST_I64;
    if (len == 2 && memcmp(s, "I8", 2) == 0)  return TRIPI_ST_I8;
    if (len == 2 && memcmp(s, "U8", 2) == 0)  return TRIPI_ST_U8;
    if (len == 4 && memcmp(s, "BOOL", 4) == 0) return TRIPI_ST_BOOL;
    return TRIPI_ST_UNKNOWN;
}

static int st_ht_rebuild(TriPiSafetensors *st, uint64_t new_cap) {
    if (new_cap > (1ULL << 28)) return -1;
    uint64_t cap = 64;
    while (cap < new_cap * 2ULL) cap <<= 1;
    if (cap > (uint64_t)(SIZE_MAX / sizeof(int64_t))) return -1;
    int64_t *ht = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    if (!ht) return -1;
    for (uint64_t i = 0; i < cap; i++) ht[i] = -1;
    uint64_t mask = cap - 1;
    for (uint64_t i = 0; i < st->n_tensors; i++) {
        uint64_t slot = st_hash_name(st, st->tensors[i].name) & mask;
        while (ht[slot] >= 0) slot = (slot + 1) & mask;
        ht[slot] = (int64_t)i;
    }
    free(st->ht);
    st->ht = ht;
    st->ht_mask = mask;
    return 0;
}

static int st_insert_tensor(TriPiSafetensors *st, const TriPiStTensor *t, char *err, size_t err_cap) {
    if (st->ht) {
        uint64_t slot = st_hash_name(st, t->name) & st->ht_mask;
        while (st->ht[slot] >= 0) {
            if (strcmp(st->tensors[st->ht[slot]].name, t->name) == 0) {
                st_set_err(err, err_cap, "duplicate safetensors key: %s", t->name);
                return -1;
            }
            slot = (slot + 1) & st->ht_mask;
        }
    }
    if (st->n_tensors == st->cap_tensors) {
        if (st->cap_tensors > (uint64_t)(SIZE_MAX / (2u * sizeof(TriPiStTensor)))) {
            st_set_err(err, err_cap, "tensor table capacity overflow");
            return -1;
        }
        uint64_t ncap = st->cap_tensors ? (st->cap_tensors * 2ULL) : 128ULL;
        TriPiStTensor *nt = (TriPiStTensor *)realloc(st->tensors, (size_t)ncap * sizeof(TriPiStTensor));
        if (!nt) { st_set_err(err, err_cap, "OOM growing tensor table"); return -1; }
        st->tensors = nt;
        st->cap_tensors = ncap;
    }
    if (!st->ht || (st->n_tensors + 1ULL) * 2ULL >= (st->ht_mask + 1ULL)) {
        if (st_ht_rebuild(st, st->n_tensors + 33ULL) != 0) {
            st_set_err(err, err_cap, "OOM rebuilding hash table");
            return -1;
        }
    }
    st->tensors[st->n_tensors] = *t;
    uint64_t slot = st_hash_name(st, t->name) & st->ht_mask;
    while (st->ht[slot] >= 0) slot = (slot + 1) & st->ht_mask;
    st->ht[slot] = (int64_t)st->n_tensors;
    st->n_tensors++;
    return 0;
}

/* ============================================================================
 * Strict Zero-Float Safetensors JSON Header Parser (Exact 64-bit Integers!)
 * ============================================================================ */
typedef struct {
    const char *p;
    const char *end;
} StCursor;

static void skip_ws(StCursor *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n')) c->p++;
}

static bool expect_ch(StCursor *c, char ch) {
    skip_ws(c);
    if (c->p < c->end && *c->p == ch) { c->p++; return true; }
    return false;
}

static int parse_hex4(const char *s, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char ch = s[i];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= (uint32_t)(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= (uint32_t)(10 + ch - 'a');
        else if (ch >= 'A' && ch <= 'F') v |= (uint32_t)(10 + ch - 'A');
        else return -1;
    }
    *out = v;
    return 0;
}

static bool append_buf_bytes(char **buf, size_t *len, size_t *cap, const char *src, size_t n) {
    if (n > SIZE_MAX - *len - 2u) return false;
    while (*len + n + 1u > *cap) {
        if (*cap > SIZE_MAX / 2u) return false;
        size_t ncap = (*cap) * 2u;
        char *nb = (char *)realloc(*buf, ncap);
        if (!nb) return false;
        *buf = nb;
        *cap = ncap;
    }
    memcpy(*buf + *len, src, n);
    *len += n;
    return true;
}

static char *parse_json_string(StCursor *c, size_t *out_len) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return NULL;
    c->p++;
    size_t cap = 64, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    while (c->p < c->end) {
        unsigned char uch = (unsigned char)(*c->p++);
        if (uch == '"') {
            buf[len] = '\0';
            if (out_len) *out_len = len;
            return buf;
        }
        if (uch < 0x20u) {
            /* Reject raw control characters including embedded NUL */
            free(buf);
            return NULL;
        }
        if (uch == '\\') {
            if (c->p >= c->end) { free(buf); return NULL; }
            char esc = *c->p++;
            char out_ch = 0;
            switch (esc) {
                case '"':  out_ch = '"';  break;
                case '\\': out_ch = '\\'; break;
                case '/':  out_ch = '/';  break;
                case 'b':  out_ch = '\b'; break;
                case 'f':  out_ch = '\f'; break;
                case 'n':  out_ch = '\n'; break;
                case 'r':  out_ch = '\r'; break;
                case 't':  out_ch = '\t'; break;
                case 'u': {
                    if (c->end - c->p < 4) { free(buf); return NULL; }
                    uint32_t cp = 0;
                    if (parse_hex4(c->p, &cp) != 0) { free(buf); return NULL; }
                    c->p += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (c->end - c->p >= 6 && c->p[0] == '\\' && c->p[1] == 'u') {
                            uint32_t lo = 0;
                            if (parse_hex4(c->p + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                c->p += 6;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                free(buf);
                                return NULL;
                            }
                        } else {
                            free(buf);
                            return NULL;
                        }
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        free(buf);
                        return NULL;
                    }
                    if (cp == 0u) {
                        /* Reject embedded NUL (\u0000) before lengths are discarded */
                        free(buf);
                        return NULL;
                    }
                    char u8[4];
                    size_t u8n = 0;
                    if (cp < 0x80u) {
                        u8[0] = (char)cp; u8n = 1;
                    } else if (cp < 0x800u) {
                        u8[0] = (char)(0xC0u | (cp >> 6));
                        u8[1] = (char)(0x80u | (cp & 0x3Fu));
                        u8n = 2;
                    } else if (cp < 0x10000u) {
                        u8[0] = (char)(0xE0u | (cp >> 12));
                        u8[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        u8[2] = (char)(0x80u | (cp & 0x3Fu));
                        u8n = 3;
                    } else {
                        u8[0] = (char)(0xF0u | (cp >> 18));
                        u8[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
                        u8[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        u8[3] = (char)(0x80u | (cp & 0x3Fu));
                        u8n = 4;
                    }
                    if (!append_buf_bytes(&buf, &len, &cap, u8, u8n)) { free(buf); return NULL; }
                    continue;
                }
                default:
                    free(buf);
                    return NULL;
            }
            if (!append_buf_bytes(&buf, &len, &cap, &out_ch, 1u)) { free(buf); return NULL; }
            continue;
        }
        if (uch >= 0x80u) {
            /* Strict RFC 3629 UTF-8 validation for multi-byte raw sequences */
            char u8[4];
            size_t u8n = 0;
            if (uch >= 0xC2u && uch <= 0xDFu) {
                if (c->end - c->p < 1) { free(buf); return NULL; }
                unsigned char b1 = (unsigned char)c->p[0];
                if ((b1 & 0xC0u) != 0x80u) { free(buf); return NULL; }
                u8[0] = (char)uch;
                u8[1] = (char)b1;
                u8n = 2;
                c->p += 1;
            } else if (uch >= 0xE0u && uch <= 0xEFu) {
                if (c->end - c->p < 2) { free(buf); return NULL; }
                unsigned char b1 = (unsigned char)c->p[0];
                unsigned char b2 = (unsigned char)c->p[1];
                if ((b2 & 0xC0u) != 0x80u) { free(buf); return NULL; }
                if (uch == 0xE0u) {
                    if (b1 < 0xA0u || b1 > 0xBFu) { free(buf); return NULL; }
                } else if (uch == 0xEDu) {
                    if (b1 < 0x80u || b1 > 0x9Fu) { free(buf); return NULL; }
                } else {
                    if ((b1 & 0xC0u) != 0x80u) { free(buf); return NULL; }
                }
                u8[0] = (char)uch;
                u8[1] = (char)b1;
                u8[2] = (char)b2;
                u8n = 3;
                c->p += 2;
            } else if (uch >= 0xF0u && uch <= 0xF4u) {
                if (c->end - c->p < 3) { free(buf); return NULL; }
                unsigned char b1 = (unsigned char)c->p[0];
                unsigned char b2 = (unsigned char)c->p[1];
                unsigned char b3 = (unsigned char)c->p[2];
                if ((b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) { free(buf); return NULL; }
                if (uch == 0xF0u) {
                    if (b1 < 0x90u || b1 > 0xBFu) { free(buf); return NULL; }
                } else if (uch == 0xF4u) {
                    if (b1 < 0x80u || b1 > 0x8Fu) { free(buf); return NULL; }
                } else {
                    if ((b1 & 0xC0u) != 0x80u) { free(buf); return NULL; }
                }
                u8[0] = (char)uch;
                u8[1] = (char)b1;
                u8[2] = (char)b2;
                u8[3] = (char)b3;
                u8n = 4;
                c->p += 3;
            } else {
                free(buf);
                return NULL;
            }
            if (!append_buf_bytes(&buf, &len, &cap, u8, u8n)) { free(buf); return NULL; }
            continue;
        }
        char ch = (char)uch;
        if (!append_buf_bytes(&buf, &len, &cap, &ch, 1u)) { free(buf); return NULL; }
    }
    free(buf);
    return NULL;
}

static bool parse_u64_exact(StCursor *c, uint64_t *out) {
    skip_ws(c);
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
    uint64_t val = 0;
    const char *start = c->p;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (val > (UINT64_MAX - d) / 10ULL) return false; /* overflow */
        val = val * 10ULL + d;
        c->p++;
    }
    if (c->p == start) return false;
    if (c->p - start > 1 && *start == '0') return false; /* leading zero */
    /* Reject fractional or exponent suffixes (integers only!) */
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) return false;
    *out = val;
    return true;
}

static bool skip_json_value(StCursor *c, int depth) {
    if (depth > 32) return false;
    skip_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        char *s = parse_json_string(c, NULL);
        if (!s) return false;
        free(s);
        return true;
    }
    if (ch == '{') {
        c->p++;
        skip_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return true; }
        for (;;) {
            char *k = parse_json_string(c, NULL);
            if (!k) return false;
            free(k);
            if (!expect_ch(c, ':')) return false;
            if (!skip_json_value(c, depth + 1)) return false;
            skip_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            return expect_ch(c, '}');
        }
    }
    if (ch == '[') {
        c->p++;
        skip_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return true; }
        for (;;) {
            if (!skip_json_value(c, depth + 1)) return false;
            skip_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            return expect_ch(c, ']');
        }
    }
    if (ch == '-' || isdigit((unsigned char)ch)) {
        if (*c->p == '-') c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        if (c->p < c->end && *c->p == '.') {
            c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
            c->p++;
            if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        return true;
    }
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0)  { c->p += 4; return true; }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; return true; }
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0)  { c->p += 4; return true; }
    return false;
}

static bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static int parse_shard_buffer(TriPiSafetensors *st, const uint8_t *base, size_t size,
                              char *err, size_t err_cap) {
    if (!base || size < 8) {
        st_set_err(err, err_cap, "safetensors file too small (%zu bytes)", size);
        return -1;
    }
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, base, 8);
    if (hdr_len == 0 || hdr_len > TRIPI_ST_MAX_HEADER_BYTES || hdr_len > (uint64_t)(size - 8)) {
        st_set_err(err, err_cap, "invalid safetensors header length %llu (file=%zu)",
                   (unsigned long long)hdr_len, size);
        return -1;
    }
    const uint8_t *data_base = base + 8 + hdr_len;
    uint64_t data_size = (uint64_t)(size - 8 - hdr_len);

    StCursor cur = { (const char *)(base + 8), (const char *)(base + 8 + hdr_len) };
    if (!expect_ch(&cur, '{')) {
        st_set_err(err, err_cap, "safetensors header missing opening '{'");
        return -1;
    }
    skip_ws(&cur);
    if (cur.p < cur.end && *cur.p == '}') {
        cur.p++;
        skip_ws(&cur);
        if (cur.p != cur.end) {
            st_set_err(err, err_cap, "trailing data in safetensors JSON header");
            return -1;
        }
        return 0;
    }

    bool saw_metadata = false;
    for (;;) {
        size_t klen = 0;
        char *key = parse_json_string(&cur, &klen);
        if (!key) { st_set_err(err, err_cap, "invalid JSON key in safetensors header"); return -1; }
        if (!expect_ch(&cur, ':')) { free(key); st_set_err(err, err_cap, "expected ':' after key"); return -1; }

        if (strcmp(key, "__metadata__") == 0) {
            free(key);
            if (saw_metadata) {
                st_set_err(err, err_cap, "duplicate __metadata__ key in safetensors header");
                return -1;
            }
            saw_metadata = true;
            if (!skip_json_value(&cur, 0)) { st_set_err(err, err_cap, "malformed __metadata__"); return -1; }
        } else {
            if (!expect_ch(&cur, '{')) { free(key); st_set_err(err, err_cap, "expected tensor object"); return -1; }
            TriPiStTensor t;
            memset(&t, 0, sizeof(t));
            t.name = key;
            bool got_dtype = false, got_shape = false, got_off = false;
            uint64_t off0 = 0, off1 = 0;

            for (;;) {
                size_t flen = 0;
                char *fld = parse_json_string(&cur, &flen);
                if (!fld || !expect_ch(&cur, ':')) {
                    free(fld); free(t.name);
                    st_set_err(err, err_cap, "malformed field in tensor descriptor");
                    return -1;
                }
                if (strcmp(fld, "dtype") == 0) {
                    if (got_dtype) {
                        st_set_err(err, err_cap, "duplicate dtype field in %s", t.name);
                        free(fld); free(t.name);
                        return -1;
                    }
                    size_t dlen = 0;
                    char *ds = parse_json_string(&cur, &dlen);
                    if (!ds) {
                        st_set_err(err, err_cap, "bad dtype string in %s", t.name);
                        free(fld); free(t.name);
                        return -1;
                    }
                    t.dtype = parse_dtype_str(ds, dlen);
                    free(ds);
                    got_dtype = true;
                } else if (strcmp(fld, "shape") == 0) {
                    if (got_shape) {
                        st_set_err(err, err_cap, "duplicate shape field in %s", t.name);
                        free(fld); free(t.name);
                        return -1;
                    }
                    if (!expect_ch(&cur, '[')) {
                        st_set_err(err, err_cap, "bad shape in %s", t.name);
                        free(fld); free(t.name);
                        return -1;
                    }
                    skip_ws(&cur);
                    t.ndims = 0;
                    if (cur.p < cur.end && *cur.p == ']') {
                        cur.p++;
                    } else {
                        for (;;) {
                            uint64_t dim = 0;
                            if (!parse_u64_exact(&cur, &dim) || t.ndims >= 8) {
                                st_set_err(err, err_cap, "invalid/oversized shape in %s", t.name);
                                free(fld); free(t.name);
                                return -1;
                            }
                            t.dims[t.ndims++] = dim;
                            skip_ws(&cur);
                            if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
                            if (!expect_ch(&cur, ']')) {
                                st_set_err(err, err_cap, "unclosed shape in %s", t.name);
                                free(fld); free(t.name);
                                return -1;
                            }
                            break;
                        }
                    }
                    got_shape = true;
                } else if (strcmp(fld, "data_offsets") == 0) {
                    if (got_off) {
                        st_set_err(err, err_cap, "duplicate data_offsets field in %s", t.name);
                        free(fld); free(t.name);
                        return -1;
                    }
                    if (!expect_ch(&cur, '[') || !parse_u64_exact(&cur, &off0) ||
                        !expect_ch(&cur, ',') || !parse_u64_exact(&cur, &off1) ||
                        !expect_ch(&cur, ']')) {
                        st_set_err(err, err_cap, "invalid 64-bit data_offsets in %s", t.name);
                        free(fld); free(t.name);
                        return -1;
                    }
                    got_off = true;
                } else {
                    if (!skip_json_value(&cur, 0)) {
                        st_set_err(err, err_cap, "malformed extra field in %s", t.name);
                        free(fld); free(t.name);
                        return -1;
                    }
                }
                free(fld);
                skip_ws(&cur);
                if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
                if (!expect_ch(&cur, '}')) {
                    st_set_err(err, err_cap, "unclosed tensor object in %s", t.name);
                    free(t.name);
                    return -1;
                }
                break;
            }

            if (!got_dtype || !got_shape || !got_off || t.dtype == TRIPI_ST_UNKNOWN) {
                st_set_err(err, err_cap, "incomplete/unknown tensor descriptor: %s", t.name);
                free(t.name);
                return -1;
            }
            if (off0 > off1 || off1 > data_size) {
                st_set_err(err, err_cap, "data_offsets [%llu, %llu) out of bounds (data=%llu) for %s",
                           (unsigned long long)off0, (unsigned long long)off1,
                           (unsigned long long)data_size, t.name);
                free(t.name);
                return -1;
            }
            uint64_t ne = 1;
            for (int d = 0; d < t.ndims; d++) {
                if (!checked_mul_u64(ne, t.dims[d], &ne)) {
                    st_set_err(err, err_cap, "shape element count overflow for %s", t.name);
                    free(t.name);
                    return -1;
                }
            }
            uint64_t exp_bytes = 0;
            if (!checked_mul_u64(ne, (uint64_t)dtype_elem_bytes(t.dtype), &exp_bytes)) {
                st_set_err(err, err_cap, "shape byte-size overflow for %s", t.name);
                free(t.name);
                return -1;
            }
            if (off1 - off0 != exp_bytes) {
                st_set_err(err, err_cap, "byte-length mismatch for %s (offsets=%llu, shape=%llu)",
                           t.name, (unsigned long long)(off1 - off0), (unsigned long long)exp_bytes);
                free(t.name);
                return -1;
            }
            t.n_elems = ne;
            t.nbytes  = exp_bytes;
            t.ptr     = data_base + off0;
            if (st_insert_tensor(st, &t, err, err_cap) != 0) {
                free(t.name);
                return -1;
            }
        }

        skip_ws(&cur);
        if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
        if (!expect_ch(&cur, '}')) { st_set_err(err, err_cap, "missing closing '}' in safetensors header"); return -1; }
        break;
    }

    skip_ws(&cur);
    if (cur.p != cur.end) {
        st_set_err(err, err_cap, "trailing data in safetensors JSON header");
        return -1;
    }
    return 0;
}

static int add_fd_shard(TriPiSafetensors *st, int fd, const char *path,
                        const struct stat *sb, char *err, size_t err_cap) {
    if (!S_ISREG(sb->st_mode) || sb->st_size < 8 || (uint64_t)sb->st_size > (uint64_t)SIZE_MAX) {
        close(fd);
        st_set_err(err, err_cap, "invalid or non-regular safetensors file: %s", path);
        return -1;
    }
    size_t sz = (size_t)sb->st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, sz, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) { st_set_err(err, err_cap, "mmap failed on %s", path); return -1; }

    StShard *ns = (StShard *)realloc(st->shards, (size_t)(st->n_shards + 1) * sizeof(StShard));
    if (!ns) { munmap(base, sz); st_set_err(err, err_cap, "OOM"); return -1; }
    st->shards = ns;
    st->shards[st->n_shards].base    = base;
    st->shards[st->n_shards].size    = sz;
    st->shards[st->n_shards].is_mmap = true;
    st->n_shards++;

    return parse_shard_buffer(st, base, sz, err, err_cap);
}

static int add_file_shard(TriPiSafetensors *st, const char *path, char *err, size_t err_cap) {
    /* Allow symlinks to regular shard files (e.g. HuggingFace Hub snapshot -> blob links);
     * O_NONBLOCK + fstat(S_ISREG) rejects FIFOs, devices, sockets, and dirs TOCTOU-free. */
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) { st_set_err(err, err_cap, "cannot open %s: %s", path, strerror(errno)); return -1; }
    struct stat sb;
    if (fstat(fd, &sb) != 0) {
        close(fd);
        st_set_err(err, err_cap, "fstat failed on %s: %s", path, strerror(errno));
        return -1;
    }
    return add_fd_shard(st, fd, path, &sb, err, err_cap);
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

TriPiSafetensors *tripi_st_open(const char *path, char *err_buf, size_t err_cap) {
    if (!path || !path[0]) { st_set_err(err_buf, err_cap, "empty path"); return NULL; }
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) { st_set_err(err_buf, err_cap, "cannot open %s: %s", path, strerror(errno)); return NULL; }
    struct stat sb;
    if (fstat(fd, &sb) != 0) {
        close(fd);
        st_set_err(err_buf, err_cap, "fstat failed: %s", path);
        return NULL;
    }

    TriPiSafetensors *st = (TriPiSafetensors *)calloc(1, sizeof(TriPiSafetensors));
    if (!st) { close(fd); return NULL; }
    tripi_siphash24_random_key(&st->hash_k0, &st->hash_k1);

    if (S_ISREG(sb.st_mode)) {
        if (add_fd_shard(st, fd, path, &sb, err_buf, err_cap) != 0) { tripi_st_close(st); return NULL; }
        return st;
    }
    if (!S_ISDIR(sb.st_mode)) {
        close(fd);
        tripi_st_close(st);
        st_set_err(err_buf, err_cap, "not a regular file or directory: %s", path);
        return NULL;
    }

    /* Scan directory for sorted *.safetensors files */
    DIR *dp = fdopendir(fd);
    if (!dp) {
        close(fd);
        tripi_st_close(st);
        st_set_err(err_buf, err_cap, "fdopendir failed: %s", path);
        return NULL;
    }
    char **files = NULL;
    int nf = 0, capf = 0;
    bool oom = false;
    bool path_too_long = false;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l > 12 && strcmp(de->d_name + l - 12, ".safetensors") == 0) {
            if (nf == capf) {
                int ncap = capf ? capf * 2 : 16;
                char **nfiles = (char **)realloc(files, (size_t)ncap * sizeof(char *));
                if (!nfiles) { oom = true; break; }
                files = nfiles;
                capf = ncap;
            }
            char full[1024];
            int fn = snprintf(full, sizeof(full), "%s/%s", path, de->d_name);
            if (fn < 0 || (size_t)fn >= sizeof(full)) {
                path_too_long = true;
                break;
            }
            char *dup = strdup(full);
            if (!dup) { oom = true; break; }
            files[nf++] = dup;
        }
    }
    closedir(dp);
    if (path_too_long) {
        for (int i = 0; i < nf; i++) free(files[i]);
        free(files);
        tripi_st_close(st);
        st_set_err(err_buf, err_cap, "safetensors shard path truncated/too long in %s", path);
        return NULL;
    }
    if (oom) {
        for (int i = 0; i < nf; i++) free(files[i]);
        free(files);
        tripi_st_close(st);
        st_set_err(err_buf, err_cap, "OOM listing directory: %s", path);
        return NULL;
    }
    if (nf == 0) {
        free(files);
        tripi_st_close(st);
        st_set_err(err_buf, err_cap, "no .safetensors files in %s", path);
        return NULL;
    }
    qsort(files, (size_t)nf, sizeof(char *), cmp_str_ptr);
    int rc = 0;
    for (int i = 0; i < nf; i++) {
        if (rc == 0) rc = add_file_shard(st, files[i], err_buf, err_cap);
        free(files[i]);
    }
    free(files);
    if (rc != 0) { tripi_st_close(st); return NULL; }
    return st;
}

TriPiSafetensors *tripi_st_open_buffer(const uint8_t *buf, size_t size, char *err_buf, size_t err_cap) {
    TriPiSafetensors *st = (TriPiSafetensors *)calloc(1, sizeof(TriPiSafetensors));
    if (!st) return NULL;
    tripi_siphash24_random_key(&st->hash_k0, &st->hash_k1);
    if (parse_shard_buffer(st, buf, size, err_buf, err_cap) != 0) {
        tripi_st_close(st);
        return NULL;
    }
    return st;
}

void tripi_st_close(TriPiSafetensors *st) {
    if (!st) return;
    for (uint64_t i = 0; i < st->n_tensors; i++) free(st->tensors[i].name);
    free(st->tensors);
    free(st->ht);
    for (int i = 0; i < st->n_shards; i++) {
        if (st->shards[i].is_mmap && st->shards[i].base && st->shards[i].size > 0) {
            munmap(st->shards[i].base, st->shards[i].size);
        }
    }
    free(st->shards);
    free(st);
}

uint64_t tripi_st_num_tensors(const TriPiSafetensors *st) {
    return st ? st->n_tensors : 0;
}

const TriPiStTensor *tripi_st_tensor_at(const TriPiSafetensors *st, uint64_t idx) {
    if (!st || idx >= st->n_tensors) return NULL;
    return &st->tensors[idx];
}

const TriPiStTensor *tripi_st_find(const TriPiSafetensors *st, const char *name) {
    if (!st || !st->ht || !name) return NULL;
    uint64_t slot = st_hash_name(st, name) & st->ht_mask;
    while (st->ht[slot] >= 0) {
        const TriPiStTensor *t = &st->tensors[st->ht[slot]];
        if (strcmp(t->name, name) == 0) return t;
        slot = (slot + 1) & st->ht_mask;
    }
    return NULL;
}

const TriPiStTensor *tripi_st_find_fmt(const TriPiSafetensors *st, const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof(buf)) return NULL;
    return tripi_st_find(st, buf);
}

/* ============================================================================
 * Portable IEEE-754 Binary16 <-> Binary32 Conversion (A7)
 *
 * Always compiled so unit tests can exhaustively verify bit-for-bit IEEE-754
 * semantics (subnormals, finite limits, signed zeros, +/-Inf, quiet/signaling
 * NaNs, RNE ties) on both x86_64 and ARM64 (comparing directly against hardware
 * __fp16 FCVT on ARM64). Production paths keep native __fp16 on ARM64/FP16.
 * ============================================================================ */
float tripi_st_fp16_to_f32_portable(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;

    if (exp == 0u) {
        if (mant == 0u) {
            /* Signed zero (+0.0 / -0.0) */
            bits = sign;
        } else {
            /* Subnormal FP16 -> normalized FP32 */
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        if (mant == 0u) {
            /* +/-Infinity */
            bits = sign | 0x7F800000u;
        } else {
            /* Quiet or signaling NaN -> quiet FP32 NaN preserving sign & payload (matches IEEE-754 & ARM FCVT) */
            bits = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        /* Normal finite FP16 */
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t tripi_st_f32_to_fp16_portable(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint16_t sign    = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp_raw = (u >> 23) & 0xFFu;
    uint32_t mant    = u & 0x007FFFFFu;

    if (exp_raw == 0xFFu) {
        if (mant == 0u) {
            return (uint16_t)(sign | 0x7C00u); /* +/-Inf */
        }
        /* Quiet or signaling NaN -> quiet FP16 NaN preserving sign & top payload bits */
        return (uint16_t)(sign | 0x7E00u | ((uint16_t)(mant >> 13) & 0x03FFu));
    }

    int32_t exp = (int32_t)exp_raw - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) {
            return sign; /* underflow to signed zero */
        }
        /* Subnormal FP16 with IEEE-754 round-to-nearest-even */
        uint32_t sig       = mant | 0x00800000u;
        uint32_t shift     = (uint32_t)(14 - exp); /* in [14, 24] */
        uint32_t round_bit = 1u << (shift - 1u);   /* in [2^13, 2^23] */
        uint32_t sticky    = sig & (round_bit - 1u);
        uint32_t half_m    = sig >> shift;
        if ((sig & round_bit) && (sticky || (half_m & 1u))) {
            half_m++; /* 0x03FF + 1 = 0x0400 seamlessly carries into min normal exp=1, mant=0 */
        }
        return (uint16_t)(sign | (uint16_t)half_m);
    }

    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u); /* overflow to +/-Inf */
    }

    /* Normal finite FP16 with IEEE-754 round-to-nearest-even */
    uint32_t round_bit = 0x00001000u;
    uint32_t sticky    = mant & 0x00000FFFu;
    uint32_t half_m    = mant >> 13;
    if ((mant & round_bit) && (sticky || (half_m & 1u))) {
        half_m++;
        if (half_m == 0x0400u) {
            half_m = 0u;
            exp++;
            if (exp >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)half_m);
}

static inline float fp16_to_f32_sw(uint16_t h) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
#else
    return tripi_st_fp16_to_f32_portable(h);
#endif
}

static inline uint16_t f32_to_fp16_sw(float f) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
#else
    return tripi_st_f32_to_fp16_portable(f);
#endif
}

float *tripi_st_alloc_f32(const TriPiStTensor *t) {
    if (!t || !t->ptr || t->n_elems == 0) return NULL;
    if (t->n_elems > (uint64_t)((SIZE_MAX - 64u) / sizeof(float))) return NULL;
    size_t nb = ((size_t)t->n_elems * sizeof(float) + 63u) & ~63u;
    float *out = (float *)aligned_alloc(64, nb);
    if (!out) return NULL;
    if (t->dtype == TRIPI_ST_F32) {
        memcpy(out, t->ptr, (size_t)t->n_elems * sizeof(float));
    } else if (t->dtype == TRIPI_ST_BF16) {
        for (uint64_t i = 0; i < t->n_elems; i++) {
            uint16_t raw = 0;
            memcpy(&raw, t->ptr + (size_t)i * 2u, 2);
            uint32_t u = (uint32_t)raw << 16;
            memcpy(&out[i], &u, 4);
        }
    } else if (t->dtype == TRIPI_ST_F16) {
        for (uint64_t i = 0; i < t->n_elems; i++) {
            uint16_t raw = 0;
            memcpy(&raw, t->ptr + (size_t)i * 2u, 2);
            out[i] = fp16_to_f32_sw(raw);
        }
    } else {
        free(out);
        return NULL;
    }
    return out;
}

int tripi_st_quant_q8_0(const TriPiStTensor *t, int8_t **out_wq, uint16_t **out_ws) {
    if (!t || !out_wq || !out_ws || t->ndims != 2 || (t->dims[1] & 31ULL) != 0) return -1;
    uint64_t N = t->dims[0], K = t->dims[1];
    if (N == 0 || K == 0 || N > (uint64_t)((SIZE_MAX - 64u) / K)) return -1;
    uint64_t nb = K / 32ULL;
    float *f = tripi_st_alloc_f32(t);
    if (!f) return -1;
    size_t qsz = ((size_t)(N * K) + 63u) & ~63u;
    size_t ssz = ((size_t)(N * nb * 2ULL) + 63u) & ~63u;
    int8_t   *wq = (int8_t *)aligned_alloc(64, qsz);
    uint16_t *ws = (uint16_t *)aligned_alloc(64, ssz);
    if (!wq || !ws) { free(f); free(wq); free(ws); return -1; }
    for (uint64_t r = 0; r < N; r++) {
        const float *row = f + r * K;
        int8_t *qr = wq + r * K;
        uint16_t *sr = ws + r * nb;
        for (uint64_t b = 0; b < nb; b++) {
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = fabsf(row[b * 32 + j]);
                if (isfinite(a) && a > amax) amax = a;
            }
            float sc = amax / 127.0f;
            float inv = (sc > 0.0f && isfinite(sc)) ? (1.0f / sc) : 0.0f;
            sr[b] = f32_to_fp16_sw(sc);
            for (int j = 0; j < 32; j++) {
                float scaled = row[b * 32 + j] * inv;
                int v = 0;
                if (isfinite(scaled)) {
                    if (scaled >= 127.0f) v = 127;
                    else if (scaled <= -127.0f) v = -127;
                    else v = (int)lrintf(scaled);
                }
                qr[b * 32 + j] = (int8_t)v;
            }
        }
    }
    free(f);
    *out_wq = wq;
    *out_ws = ws;
    return 0;
}
