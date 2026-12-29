/*
 * tripi_gguf.c - Zero-copy mmap GGUF v2/v3 reader (single and split shards) for Pure-C TriPi.
 */
#define _GNU_SOURCE
#include "tripi_gguf.h"
#include "tripi_hash.h"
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
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    int            fd;
    uint8_t       *map;
    uint64_t       size;
    char          *path;
} TriPiGgufShard;

struct TriPiGguf {
    char            *base_path;
    int              n_shards;
    TriPiGgufShard   shards[TRIPI_GGUF_MAX_SHARDS];

    TriPiGgufKv     *kvs;
    uint64_t         n_kvs;
    uint32_t        *kv_hash;
    uint32_t         kv_hash_mask;

    TriPiGgufTensor *tensors;
    uint64_t         n_tensors;
    uint64_t         cap_tensors;
    uint32_t        *t_hash;
    uint32_t         t_hash_mask;

    uint64_t         hash_k0;
    uint64_t         hash_k1;

    uint64_t         meta_bytes;
    char             arch[64];
};

static uint32_t next_pow2_u32(uint64_t v) {
    uint64_t p = 16;
    while (p < v && p < (1ULL << 30)) p <<= 1;
    return (uint32_t)p;
}

static inline float fp16_to_f32_scalar(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

int tripi_ggml_type_info(int32_t ggml_type, const char **out_name, uint32_t *out_blk_e, uint32_t *out_blk_b) {
    const char *nm = "UNKNOWN";
    uint32_t be = 1, bb = 0;
    switch (ggml_type) {
        case 0:   nm = "F32";     be = 1;   bb = 4;   break;
        case 1:   nm = "F16";     be = 1;   bb = 2;   break;
        case 2:   nm = "Q4_0";    be = 32;  bb = 18;  break;
        case 3:   nm = "Q4_1";    be = 32;  bb = 20;  break;
        case 6:   nm = "Q5_0";    be = 32;  bb = 22;  break;
        case 7:   nm = "Q5_1";    be = 32;  bb = 24;  break;
        case 8:   nm = "Q8_0";    be = 32;  bb = 34;  break;
        case 9:   nm = "Q8_1";    be = 32;  bb = 36;  break;
        case 10:  nm = "Q2_K";    be = 256; bb = 84;  break;
        case 11:  nm = "Q3_K";    be = 256; bb = 110; break;
        case 12:  nm = "Q4_K";    be = 256; bb = 144; break;
        case 13:  nm = "Q5_K";    be = 256; bb = 176; break;
        case 14:  nm = "Q6_K";    be = 256; bb = 210; break;
        case 15:  nm = "Q8_K";    be = 256; bb = 292; break;
        case 16:  nm = "IQ2_XXS"; be = 256; bb = 66;  break;
        case 17:  nm = "IQ2_XS";  be = 256; bb = 74;  break;
        case 18:  nm = "IQ3_XXS"; be = 256; bb = 98;  break;
        case 19:  nm = "IQ1_S";   be = 256; bb = 50;  break;
        case 20:  nm = "IQ4_NL";  be = 32;  bb = 18;  break;
        case 21:  nm = "IQ3_S";   be = 256; bb = 110; break;
        case 22:  nm = "IQ2_S";   be = 256; bb = 82;  break;
        case 23:  nm = "IQ4_XS";  be = 256; bb = 136; break;
        case 24:  nm = "I8";      be = 1;   bb = 1;   break;
        case 25:  nm = "I16";     be = 1;   bb = 2;   break;
        case 26:  nm = "I32";     be = 1;   bb = 4;   break;
        case 27:  nm = "I64";     be = 1;   bb = 8;   break;
        case 28:  nm = "F64";     be = 1;   bb = 8;   break;
        case 29:  nm = "IQ1_M";   be = 256; bb = 56;  break;
        case 30:  nm = "BF16";    be = 1;   bb = 2;   break;
        case 34:  nm = "TQ1_0";   be = 256; bb = 54;  break;
        case 39:  nm = "MXFP4";   be = 32;  bb = 17;  break;
        case 42:  nm = "Q2_0";    be = 64;  bb = 18;  break;
        case 142: nm = "PQ2_0";   be = 128; bb = 34;  break;
        default:
            return -1;
    }
    if (out_name)  *out_name  = nm;
    if (out_blk_e) *out_blk_e = be;
    if (out_blk_b) *out_blk_b = bb;
    return 0;
}

static size_t gguf_scalar_size(uint32_t vtype) {
    switch (vtype) {
        case TRIPI_GGUF_TYPE_UINT8:
        case TRIPI_GGUF_TYPE_INT8:
        case TRIPI_GGUF_TYPE_BOOL:    return 1;
        case TRIPI_GGUF_TYPE_UINT16:
        case TRIPI_GGUF_TYPE_INT16:   return 2;
        case TRIPI_GGUF_TYPE_UINT32:
        case TRIPI_GGUF_TYPE_INT32:
        case TRIPI_GGUF_TYPE_FLOAT32: return 4;
        case TRIPI_GGUF_TYPE_UINT64:
        case TRIPI_GGUF_TYPE_INT64:
        case TRIPI_GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

typedef struct {
    const uint8_t *base;
    uint64_t       size;
    uint64_t       off;
    uint64_t      *meta_bytes;
    uint64_t       meta_limit;
} BufReader;

static int br_charge_meta(BufReader *r, uint64_t bytes) {
    if (!r->meta_bytes) return 0;
    uint64_t next = 0;
    if (__builtin_add_overflow(*r->meta_bytes, bytes, &next) || next > r->meta_limit) {
        return -1;
    }
    *r->meta_bytes = next;
    return 0;
}

static int br_read(BufReader *r, void *dst, size_t n) {
    if (r->off > r->size || n > r->size - r->off) return -1;
    memcpy(dst, r->base + r->off, n);
    r->off += n;
    return 0;
}

static int br_u32(BufReader *r, uint32_t *out) { return br_read(r, out, 4); }
static int br_u64(BufReader *r, uint64_t *out) { return br_read(r, out, 8); }

static int br_str(BufReader *r, char **out_s, uint32_t *out_len, int alloc_str) {
    uint64_t n = 0;
    if (br_u64(r, &n) != 0) return -1;
    if (n > (1ULL << 30) || r->off > r->size || n > r->size - r->off) return -1;
    if (alloc_str) {
        uint64_t alloc_sz = 0;
        uint64_t charge = 0;
        if (__builtin_add_overflow(n, 1ULL, &alloc_sz) ||
            alloc_sz > (uint64_t)SIZE_MAX ||
            __builtin_add_overflow(alloc_sz, 16ULL, &charge) ||
            br_charge_meta(r, charge) != 0) {
            return -1;
        }
        char *s = (char *)malloc((size_t)alloc_sz);
        if (!s) return -1;
        if (n > 0) memcpy(s, r->base + r->off, (size_t)n);
        s[n] = '\0';
        *out_s = s;
        if (out_len) *out_len = (uint32_t)n;
    }
    r->off += n;
    return 0;
}

static void free_kv(TriPiGgufKv *kv) {
    free(kv->key);
    if (kv->vtype == TRIPI_GGUF_TYPE_STRING) {
        free(kv->v.str.data);
    } else if (kv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        if (kv->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING && kv->v.arr.data.strs) {
            for (uint64_t i = 0; i < kv->v.arr.count; i++) {
                free(kv->v.arr.data.strs[i].data);
            }
            free(kv->v.arr.data.strs);
        } else {
            free(kv->v.arr.data.raw);
        }
    }
}

static int br_val(BufReader *r, uint32_t vtype, TriPiGgufKv *kv, int store) {
    if (vtype == TRIPI_GGUF_TYPE_STRING) {
        char *s = NULL;
        uint32_t len = 0;
        if (br_str(r, &s, &len, store) != 0) return -1;
        if (store) {
            kv->v.str.data = s;
            kv->v.str.len  = len;
        }
        return 0;
    }
    if (vtype == TRIPI_GGUF_TYPE_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (br_u32(r, &et) != 0 || br_u64(r, &cnt) != 0) return -1;
        uint64_t rem = (r->off <= r->size) ? (r->size - r->off) : 0ULL;
        if (et == TRIPI_GGUF_TYPE_STRING) {
            /* Each serialized GGUF string consumes at least 8 bytes for its uint64 length. */
            if (cnt > (1ULL << 26) || cnt > rem / 8ULL ||
                cnt > (uint64_t)(SIZE_MAX / sizeof(TriPiGgufStr))) {
                return -1;
            }
            TriPiGgufStr *arr = NULL;
            if (store && cnt > 0) {
                uint64_t arr_bytes = 0;
                uint64_t min_elem_bytes = 0;
                if (__builtin_mul_overflow(cnt, (uint64_t)sizeof(TriPiGgufStr), &arr_bytes) ||
                    br_charge_meta(r, arr_bytes) != 0) {
                    return -1;
                }
                /* Fast-fail before allocating arr if minimal per-element overhead exceeds cap */
                if (__builtin_mul_overflow(cnt, 17ULL, &min_elem_bytes) ||
                    (r->meta_bytes && min_elem_bytes > r->meta_limit - *r->meta_bytes)) {
                    return -1;
                }
                arr = (TriPiGgufStr *)calloc((size_t)cnt, sizeof(TriPiGgufStr));
                if (!arr) return -1;
            }
            for (uint64_t i = 0; i < cnt; i++) {
                char *s = NULL;
                uint32_t sl = 0;
                if (br_str(r, &s, &sl, store) != 0) {
                    if (arr) {
                        for (uint64_t j = 0; j < i; j++) free(arr[j].data);
                        free(arr);
                    }
                    return -1;
                }
                if (arr) {
                    arr[i].data = s;
                    arr[i].len  = sl;
                }
            }
            if (store) {
                kv->v.arr.elem_type = et;
                kv->v.arr.count     = cnt;
                kv->v.arr.data.strs = arr;
            }
            return 0;
        }
        size_t esz = gguf_scalar_size(et);
        if (esz == 0) return -1;
        uint64_t total_bytes = 0;
        if (cnt > (1ULL << 30) || cnt > rem / (uint64_t)esz ||
            __builtin_mul_overflow(cnt, (uint64_t)esz, &total_bytes) ||
            total_bytes > (uint64_t)SIZE_MAX) {
            return -1;
        }
        if (store) {
            void *buf = NULL;
            if (cnt > 0) {
                if (br_charge_meta(r, total_bytes) != 0) return -1;
                buf = malloc((size_t)total_bytes);
                if (!buf) return -1;
                memcpy(buf, r->base + r->off, (size_t)total_bytes);
            }
            kv->v.arr.elem_type = et;
            kv->v.arr.count     = cnt;
            kv->v.arr.data.raw  = buf;
        }
        r->off += total_bytes;
        return 0;
    }

    uint8_t raw[8] = {0};
    size_t sz = gguf_scalar_size(vtype);
    if (sz == 0) return -1;
    if (br_read(r, raw, sz) != 0) return -1;
    if (!store) return 0;

    switch (vtype) {
        case TRIPI_GGUF_TYPE_UINT8:   kv->v.u64 = raw[0]; break;
        case TRIPI_GGUF_TYPE_INT8:    kv->v.i64 = (int8_t)raw[0]; break;
        case TRIPI_GGUF_TYPE_BOOL:    kv->v.b   = (raw[0] != 0); break;
        case TRIPI_GGUF_TYPE_UINT16:  { uint16_t v; memcpy(&v, raw, 2); kv->v.u64 = v; break; }
        case TRIPI_GGUF_TYPE_INT16:   { int16_t  v; memcpy(&v, raw, 2); kv->v.i64 = v; break; }
        case TRIPI_GGUF_TYPE_UINT32:  { uint32_t v; memcpy(&v, raw, 4); kv->v.u64 = v; break; }
        case TRIPI_GGUF_TYPE_INT32:   { int32_t  v; memcpy(&v, raw, 4); kv->v.i64 = v; break; }
        case TRIPI_GGUF_TYPE_UINT64:  { uint64_t v; memcpy(&v, raw, 8); kv->v.u64 = v; break; }
        case TRIPI_GGUF_TYPE_INT64:   { int64_t  v; memcpy(&v, raw, 8); kv->v.i64 = v; break; }
        case TRIPI_GGUF_TYPE_FLOAT32: { float    v; memcpy(&v, raw, 4); kv->v.f64 = (double)v; break; }
        case TRIPI_GGUF_TYPE_FLOAT64: { double   v; memcpy(&v, raw, 8); kv->v.f64 = v; break; }
        default: return -1;
    }
    return 0;
}

static int parse_shard(TriPiGguf *g, int sidx, int parse_meta) {
    TriPiGgufShard *sh = &g->shards[sidx];
    BufReader r = { sh->map, sh->size, 0, &g->meta_bytes, TRIPI_GGUF_MAX_META_BYTES };
    uint8_t magic[4];
    if (br_read(&r, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "tripi_gguf: invalid GGUF magic in %s\n", sh->path);
        return -1;
    }
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (br_u32(&r, &ver) != 0 || br_u64(&r, &n_tensors) != 0 || br_u64(&r, &n_kv) != 0) return -1;
    if (ver != 2 && ver != 3) {
        fprintf(stderr, "tripi_gguf: unsupported GGUF version %u\n", ver);
        return -1;
    }

    /* Bound header counts against remaining file size (min 13B/KV, 24B/tensor) and safe caps */
    uint64_t rem = (r.off <= sh->size) ? (sh->size - r.off) : 0ULL;
    if (n_kv > (1ULL << 22) || n_kv > rem / 13ULL ||
        n_tensors > (1ULL << 22) || n_tensors > rem / 24ULL) {
        return -1;
    }

    uint64_t align = 32;
    if (parse_meta && n_kv > 0) {
        uint64_t kv_bytes = 0;
        if (__builtin_mul_overflow(n_kv, (uint64_t)sizeof(TriPiGgufKv), &kv_bytes) ||
            kv_bytes > (uint64_t)SIZE_MAX ||
            br_charge_meta(&r, kv_bytes) != 0) {
            return -1;
        }
        g->kvs = (TriPiGgufKv *)calloc((size_t)n_kv, sizeof(TriPiGgufKv));
        if (!g->kvs) return -1;
    }

    for (uint64_t i = 0; i < n_kv; i++) {
        char *k = NULL;
        uint32_t klen = 0;
        uint32_t vt = 0;
        if (br_str(&r, &k, &klen, 1) != 0 || br_u32(&r, &vt) != 0) {
            free(k);
            return -1;
        }
        int is_align = (klen == 17 && memcmp(k, "general.alignment", 17) == 0);
        TriPiGgufKv tmp;
        memset(&tmp, 0, sizeof(tmp));
        TriPiGgufKv *dst = parse_meta ? &g->kvs[g->n_kvs] : &tmp;
        dst->key     = k;
        dst->key_len = klen;
        dst->vtype   = vt;
        if (br_val(&r, vt, dst, parse_meta || is_align) != 0) {
            free_kv(dst);
            return -1;
        }
        if (is_align) {
            uint64_t a = 32;
            if (vt == TRIPI_GGUF_TYPE_UINT32 || vt == TRIPI_GGUF_TYPE_UINT64 ||
                vt == TRIPI_GGUF_TYPE_UINT16 || vt == TRIPI_GGUF_TYPE_UINT8) {
                a = dst->v.u64;
            } else if (vt == TRIPI_GGUF_TYPE_INT32 || vt == TRIPI_GGUF_TYPE_INT64) {
                a = (dst->v.i64 > 0) ? (uint64_t)dst->v.i64 : 32;
            }
            if (a > 0 && a <= (64ULL * 1024ULL * 1024ULL)) align = a;
        }
        if (parse_meta) {
            g->n_kvs++;
        } else {
            free_kv(&tmp);
        }
    }

    /* Ensure tensor array capacity with overflow & remaining-bytes checks */
    uint64_t rem_t = (r.off <= sh->size) ? (sh->size - r.off) : 0ULL;
    if (n_tensors > rem_t / 24ULL || n_tensors > UINT64_MAX - g->n_tensors) return -1;
    if (g->n_tensors + n_tensors > g->cap_tensors) {
        uint64_t ncap = g->n_tensors + n_tensors;
        if (ncap > (1ULL << 22) || ncap > (uint64_t)(SIZE_MAX / sizeof(TriPiGgufTensor))) return -1;
        TriPiGgufTensor *nt = (TriPiGgufTensor *)realloc(g->tensors, (size_t)ncap * sizeof(TriPiGgufTensor));
        if (!nt) return -1;
        g->tensors = nt;
        g->cap_tensors = ncap;
    }

    uint64_t t_start = g->n_tensors;
    for (uint64_t i = 0; i < n_tensors; i++) {
        TriPiGgufTensor *t = &g->tensors[g->n_tensors];
        memset(t, 0, sizeof(*t));
        if (br_str(&r, &t->name, &t->name_len, 1) != 0) return -1;
        if (br_u32(&r, &t->ndims) != 0 || t->ndims == 0 || t->ndims > 4) {
            free(t->name);
            return -1;
        }
        for (uint32_t d = 0; d < t->ndims; d++) {
            if (br_u64(&r, &t->dims[d]) != 0 || t->dims[d] == 0) {
                free(t->name);
                return -1;
            }
        }
        /* Normalize trailing singleton (=1) dimensions to canonical rank >= 1
         * (llama.cpp/GGML parity for stock llama-quantize 4D-padded descriptors
         * such as [d0,1,1,1], [K,N,1,1], [K,N,NE,1]). */
        while (t->ndims > 1u && t->dims[t->ndims - 1u] == 1ULL) {
            t->dims[t->ndims - 1u] = 0ULL;
            t->ndims--;
        }
        uint32_t gt = 0;
        uint64_t rel_off = 0;
        if (br_u32(&r, &gt) != 0 || br_u64(&r, &rel_off) != 0 || gt > (uint32_t)INT32_MAX) {
            free(t->name);
            return -1;
        }
        uint32_t be_chk = 0, bb_chk = 0;
        if (tripi_ggml_type_info((int32_t)gt, NULL, &be_chk, &bb_chk) != 0 ||
            be_chk == 0 || bb_chk == 0) {
            free(t->name);
            return -1;
        }
        t->ggml_type = (int32_t)gt;
        t->shard_idx = sidx;
        t->fd        = sh->fd;
        t->file_off  = rel_off; /* adjusted below once data_off is known */
        g->n_tensors++;
    }

    uint64_t aligned_off = 0;
    if (align == 0ULL || __builtin_add_overflow(r.off, align - 1ULL, &aligned_off)) return -1;
    uint64_t data_off = (aligned_off / align) * align;
    if (g->n_tensors > t_start && data_off > sh->size) return -1;
    for (uint64_t i = t_start; i < g->n_tensors; i++) {
        TriPiGgufTensor *t = &g->tensors[i];
        if (__builtin_add_overflow(t->file_off, data_off, &t->file_off)) return -1;
        uint32_t be = 0, bb = 0;
        if (tripi_ggml_type_info(t->ggml_type, NULL, &be, &bb) != 0 || be == 0 || bb == 0) {
            return -1;
        }
        uint64_t ne = 1;
        for (uint32_t d = 0; d < t->ndims; d++) {
            if (t->dims[d] == 0 || __builtin_mul_overflow(ne, t->dims[d], &ne)) return -1;
        }
        if ((t->dims[0] % (uint64_t)be) != 0ULL || (ne % (uint64_t)be) != 0ULL) {
            fprintf(stderr, "tripi_gguf: unaligned tensor %s (dims[0]=%llu, ne=%llu, ggml_type=%d, blk=%u)\n",
                    t->name, (unsigned long long)t->dims[0], (unsigned long long)ne,
                    t->ggml_type, be);
            return -1;
        }
        uint64_t nblk = ne / (uint64_t)be;
        uint64_t row_blks = t->dims[0] / (uint64_t)be;
        if (__builtin_mul_overflow(nblk, (uint64_t)bb, &t->nbytes) ||
            __builtin_mul_overflow(row_blks, (uint64_t)bb, &t->row_bytes)) {
            return -1;
        }
        if (t->file_off > sh->size || t->nbytes > sh->size - t->file_off) {
            return -1;
        }
        t->ptr = sh->map + t->file_off;
    }
    return 0;
}

static int build_hash_tables(TriPiGguf *g) {
    /* Fresh per-open CSPRNG 128-bit SipHash-2-4 key for KV & tensor tables. */
    tripi_siphash24_random_key(&g->hash_k0, &g->hash_k1);

    /* KV hash table (1-based indices, 0 = empty); reject duplicate KV keys */
    uint32_t ksz = next_pow2_u32(g->n_kvs * 2 + 16);
    g->kv_hash = (uint32_t *)calloc(ksz, sizeof(uint32_t));
    if (!g->kv_hash) return -1;
    g->kv_hash_mask = ksz - 1;
    for (uint64_t i = 0; i < g->n_kvs; i++) {
        uint32_t slot = (uint32_t)tripi_siphash24(g->kvs[i].key, g->kvs[i].key_len,
                                                  g->hash_k0, g->hash_k1) & g->kv_hash_mask;
        while (g->kv_hash[slot] != 0) {
            const TriPiGgufKv *prev = &g->kvs[g->kv_hash[slot] - 1];
            if (prev->key_len == g->kvs[i].key_len &&
                memcmp(prev->key, g->kvs[i].key, prev->key_len) == 0) {
                fprintf(stderr, "tripi_gguf: duplicate KV key: %.*s\n",
                        (int)prev->key_len, prev->key);
                return -1;
            }
            slot = (slot + 1) & g->kv_hash_mask;
        }
        g->kv_hash[slot] = (uint32_t)(i + 1);
    }

    /* Tensor hash table; reject duplicate tensor names */
    uint32_t tsz = next_pow2_u32(g->n_tensors * 2 + 16);
    g->t_hash = (uint32_t *)calloc(tsz, sizeof(uint32_t));
    if (!g->t_hash) return -1;
    g->t_hash_mask = tsz - 1;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        uint32_t slot = (uint32_t)tripi_siphash24(g->tensors[i].name, g->tensors[i].name_len,
                                                  g->hash_k0, g->hash_k1) & g->t_hash_mask;
        while (g->t_hash[slot] != 0) {
            const TriPiGgufTensor *prev = &g->tensors[g->t_hash[slot] - 1];
            if (prev->name_len == g->tensors[i].name_len &&
                memcmp(prev->name, g->tensors[i].name, prev->name_len) == 0) {
                fprintf(stderr, "tripi_gguf: duplicate tensor name: %.*s\n",
                        (int)prev->name_len, prev->name);
                return -1;
            }
            slot = (slot + 1) & g->t_hash_mask;
        }
        g->t_hash[slot] = (uint32_t)(i + 1);
    }
    return 0;
}

/* Detect `-NNNNN-of-MMMMM.gguf` split pattern */
static int detect_split_pattern(const char *path, char *prefix_out, size_t prefix_cap, int *out_total) {
    size_t len = strlen(path);
    /* Suffix "-00001-of-00002.gguf" is exactly 20 characters */
    if (len <= 20) return 0;
    const char *suf = path + len - 20;
    if (suf[0] != '-' || memcmp(suf + 6, "-of-", 4) != 0 || memcmp(suf + 15, ".gguf", 5) != 0) {
        return 0;
    }
    for (int i = 1; i <= 5; i++) {
        if (!isdigit((unsigned char)suf[i]) || !isdigit((unsigned char)suf[9 + i])) return 0;
    }
    int total = atoi(suf + 10);
    if (total <= 0 || total > TRIPI_GGUF_MAX_SHARDS) return 0;
    size_t plen = len - 20;
    if (plen + 1 > prefix_cap) return 0;
    memcpy(prefix_out, path, plen);
    prefix_out[plen] = '\0';
    *out_total = total;
    return 1;
}

static int open_and_mmap_shard(TriPiGgufShard *sh, const char *path) {
    /* Allow symlinks to regular model files (e.g. HF cache blobs, shared shards);
     * O_NONBLOCK + fstat(S_ISREG) rejects FIFOs, devices, sockets, and dirs TOCTOU-free. */
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        fprintf(stderr, "tripi_gguf: failed to open %s: %s\n", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        (uint64_t)st.st_size > (uint64_t)SIZE_MAX) {
        fprintf(stderr, "tripi_gguf: invalid or non-regular file %s\n", path);
        close(fd);
        return -1;
    }
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0 && (fl & O_NONBLOCK)) (void)fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
        fprintf(stderr, "tripi_gguf: mmap failed on %s: %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }
    char *pdup = strdup(path);
    if (!pdup) {
        munmap(m, (size_t)st.st_size);
        close(fd);
        return -1;
    }
    sh->fd   = fd;
    sh->map  = (uint8_t *)m;
    sh->size = (uint64_t)st.st_size;
    sh->path = pdup;
    return 0;
}

TriPiGguf *tripi_gguf_open(const char *path) {
    if (!path || !path[0]) return NULL;
    TriPiGguf *g = (TriPiGguf *)calloc(1, sizeof(TriPiGguf));
    if (!g) return NULL;
    for (int i = 0; i < TRIPI_GGUF_MAX_SHARDS; i++) g->shards[i].fd = -1;
    g->base_path = strdup(path);
    if (!g->base_path) {
        free(g);
        return NULL;
    }

    char prefix[4096];
    int total_shards = 1;
    int is_split = detect_split_pattern(path, prefix, sizeof(prefix), &total_shards);

    for (int s = 0; s < total_shards; s++) {
        char spath[4200];
        int sn;
        if (is_split) {
            sn = snprintf(spath, sizeof(spath), "%s-%05d-of-%05d.gguf", prefix, s + 1, total_shards);
        } else {
            sn = snprintf(spath, sizeof(spath), "%s", path);
        }
        if (sn < 0 || (size_t)sn >= sizeof(spath)) {
            tripi_gguf_close(g);
            return NULL;
        }
        if (open_and_mmap_shard(&g->shards[s], spath) != 0) {
            tripi_gguf_close(g);
            return NULL;
        }
        g->n_shards = s + 1;
        if (parse_shard(g, s, (s == 0)) != 0) {
            tripi_gguf_close(g);
            return NULL;
        }
    }

    if (build_hash_tables(g) != 0) {
        tripi_gguf_close(g);
        return NULL;
    }

    const char *arch = tripi_gguf_get_str(g, "general.architecture", "");
    snprintf(g->arch, sizeof(g->arch), "%s", arch);
    return g;
}

void tripi_gguf_close(TriPiGguf *g) {
    if (!g) return;
    for (uint64_t i = 0; i < g->n_kvs; i++) free_kv(&g->kvs[i]);
    free(g->kvs);
    free(g->kv_hash);
    for (uint64_t i = 0; i < g->n_tensors; i++) free(g->tensors[i].name);
    free(g->tensors);
    free(g->t_hash);
    for (int i = 0; i < g->n_shards; i++) {
        if (g->shards[i].map && g->shards[i].size > 0) {
            munmap(g->shards[i].map, (size_t)g->shards[i].size);
        }
        if (g->shards[i].fd >= 0) close(g->shards[i].fd);
        free(g->shards[i].path);
    }
    free(g->base_path);
    free(g);
}

int         tripi_gguf_num_shards(const TriPiGguf *g) { return g ? g->n_shards : 0; }
int         tripi_gguf_shard_fd(const TriPiGguf *g, int idx) { return (g && idx >= 0 && idx < g->n_shards) ? g->shards[idx].fd : -1; }
uint64_t    tripi_gguf_shard_size(const TriPiGguf *g, int idx) { return (g && idx >= 0 && idx < g->n_shards) ? g->shards[idx].size : 0; }
const char *tripi_gguf_path(const TriPiGguf *g) { return g ? g->base_path : ""; }

void tripi_gguf_fadvise_dontneed_all(const TriPiGguf *g) {
    if (!g) return;
    for (int i = 0; i < g->n_shards; i++) {
        if (g->shards[i].fd >= 0) {
            (void)posix_fadvise(g->shards[i].fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
}

void tripi_gguf_fadvise_tensor(const TriPiGguf *g, const TriPiGgufTensor *t, int advice) {
    if (!g || !t || t->fd < 0) return;
    (void)posix_fadvise(t->fd, (off_t)t->file_off, (off_t)t->nbytes, advice);
}

const TriPiGgufKv *tripi_gguf_find_kv(const TriPiGguf *g, const char *key) {
    if (!g || !key || !g->kv_hash) return NULL;
    size_t len = strlen(key);
    uint32_t slot = (uint32_t)tripi_siphash24(key, len, g->hash_k0, g->hash_k1) & g->kv_hash_mask;
    while (g->kv_hash[slot] != 0) {
        const TriPiGgufKv *kv = &g->kvs[g->kv_hash[slot] - 1];
        if (kv->key_len == len && memcmp(kv->key, key, len) == 0) return kv;
        slot = (slot + 1) & g->kv_hash_mask;
    }
    return NULL;
}

const char *tripi_gguf_arch(const TriPiGguf *g) { return g ? g->arch : ""; }

bool tripi_gguf_has_kv(const TriPiGguf *g, const char *key) {
    return tripi_gguf_find_kv(g, key) != NULL;
}

const char *tripi_gguf_get_str(const TriPiGguf *g, const char *key, const char *def) {
    const TriPiGgufKv *kv = tripi_gguf_find_kv(g, key);
    if (!kv || kv->vtype != TRIPI_GGUF_TYPE_STRING || !kv->v.str.data) return def;
    return kv->v.str.data;
}

static int64_t gguf_f64_to_i64_safe(double v, int64_t def) {
    /* -2^63 (-9223372036854775808.0) and +2^63 (9223372036854775808.0) are exact in IEEE-754 double.
     * Any finite value strictly below +2^63 and >= -2^63 converts to int64_t without UB. */
    if (!isfinite(v) || v < -9223372036854775808.0 || v >= 9223372036854775808.0) {
        return def;
    }
    return (int64_t)v;
}

int64_t tripi_gguf_get_i64(const TriPiGguf *g, const char *key, int64_t def) {
    const TriPiGgufKv *kv = tripi_gguf_find_kv(g, key);
    if (!kv) return def;
    switch (kv->vtype) {
        case TRIPI_GGUF_TYPE_UINT8:
        case TRIPI_GGUF_TYPE_UINT16:
        case TRIPI_GGUF_TYPE_UINT32:
        case TRIPI_GGUF_TYPE_UINT64: return (int64_t)kv->v.u64;
        case TRIPI_GGUF_TYPE_INT8:
        case TRIPI_GGUF_TYPE_INT16:
        case TRIPI_GGUF_TYPE_INT32:
        case TRIPI_GGUF_TYPE_INT64:  return kv->v.i64;
        case TRIPI_GGUF_TYPE_BOOL:   return kv->v.b ? 1 : 0;
        case TRIPI_GGUF_TYPE_FLOAT32:
        case TRIPI_GGUF_TYPE_FLOAT64: return gguf_f64_to_i64_safe(kv->v.f64, def);
        default: return def;
    }
}

uint64_t tripi_gguf_get_u64(const TriPiGguf *g, const char *key, uint64_t def) {
    const TriPiGgufKv *kv = tripi_gguf_find_kv(g, key);
    if (!kv) return def;
    switch (kv->vtype) {
        case TRIPI_GGUF_TYPE_UINT8:
        case TRIPI_GGUF_TYPE_UINT16:
        case TRIPI_GGUF_TYPE_UINT32:
        case TRIPI_GGUF_TYPE_UINT64: return kv->v.u64;
        case TRIPI_GGUF_TYPE_INT8:
        case TRIPI_GGUF_TYPE_INT16:
        case TRIPI_GGUF_TYPE_INT32:
        case TRIPI_GGUF_TYPE_INT64:  return (uint64_t)kv->v.i64;
        case TRIPI_GGUF_TYPE_BOOL:   return kv->v.b ? 1ULL : 0ULL;
        default: return def;
    }
}

double tripi_gguf_get_f64(const TriPiGguf *g, const char *key, double def) {
    const TriPiGgufKv *kv = tripi_gguf_find_kv(g, key);
    if (!kv) return def;
    switch (kv->vtype) {
        case TRIPI_GGUF_TYPE_FLOAT32:
        case TRIPI_GGUF_TYPE_FLOAT64: return kv->v.f64;
        case TRIPI_GGUF_TYPE_UINT8:
        case TRIPI_GGUF_TYPE_UINT16:
        case TRIPI_GGUF_TYPE_UINT32:
        case TRIPI_GGUF_TYPE_UINT64:  return (double)kv->v.u64;
        case TRIPI_GGUF_TYPE_INT8:
        case TRIPI_GGUF_TYPE_INT16:
        case TRIPI_GGUF_TYPE_INT32:
        case TRIPI_GGUF_TYPE_INT64:   return (double)kv->v.i64;
        case TRIPI_GGUF_TYPE_BOOL:    return kv->v.b ? 1.0 : 0.0;
        default: return def;
    }
}

bool tripi_gguf_get_bool(const TriPiGguf *g, const char *key, bool def) {
    const TriPiGgufKv *kv = tripi_gguf_find_kv(g, key);
    if (!kv) return def;
    if (kv->vtype == TRIPI_GGUF_TYPE_BOOL) return kv->v.b;
    return tripi_gguf_get_i64(g, key, def ? 1 : 0) != 0;
}

const TriPiGgufKv *tripi_gguf_arch_kv(const TriPiGguf *g, const char *suffix) {
    if (!g || !suffix) return NULL;
    char key[256];
    snprintf(key, sizeof(key), "%s.%s", g->arch, suffix);
    return tripi_gguf_find_kv(g, key);
}

int64_t tripi_gguf_arch_i64(const TriPiGguf *g, const char *suffix, int64_t def) {
    char key[256];
    snprintf(key, sizeof(key), "%s.%s", g->arch, suffix);
    return tripi_gguf_get_i64(g, key, def);
}

double tripi_gguf_arch_f64(const TriPiGguf *g, const char *suffix, double def) {
    char key[256];
    snprintf(key, sizeof(key), "%s.%s", g->arch, suffix);
    return tripi_gguf_get_f64(g, key, def);
}

bool tripi_gguf_arch_bool(const TriPiGguf *g, const char *suffix, bool def) {
    char key[256];
    snprintf(key, sizeof(key), "%s.%s", g->arch, suffix);
    return tripi_gguf_get_bool(g, key, def);
}

int64_t tripi_gguf_arr_i64(const TriPiGgufArray *arr, uint64_t idx) {
    if (!arr || idx >= arr->count) return 0;
    switch (arr->elem_type) {
        case TRIPI_GGUF_TYPE_UINT8:
        case TRIPI_GGUF_TYPE_BOOL:    return (int64_t)arr->data.u8[idx];
        case TRIPI_GGUF_TYPE_INT8:    return (int64_t)arr->data.i8[idx];
        case TRIPI_GGUF_TYPE_UINT16:  return (int64_t)arr->data.u16[idx];
        case TRIPI_GGUF_TYPE_INT16:   return (int64_t)arr->data.i16[idx];
        case TRIPI_GGUF_TYPE_UINT32:  return (int64_t)arr->data.u32[idx];
        case TRIPI_GGUF_TYPE_INT32:   return (int64_t)arr->data.i32[idx];
        case TRIPI_GGUF_TYPE_UINT64:  return (int64_t)arr->data.u64[idx];
        case TRIPI_GGUF_TYPE_INT64:   return arr->data.i64[idx];
        case TRIPI_GGUF_TYPE_FLOAT32: return gguf_f64_to_i64_safe((double)arr->data.f32[idx], 0);
        case TRIPI_GGUF_TYPE_FLOAT64: return gguf_f64_to_i64_safe(arr->data.f64[idx], 0);
        default: return 0;
    }
}

double tripi_gguf_arr_f64(const TriPiGgufArray *arr, uint64_t idx) {
    if (!arr || idx >= arr->count) return 0.0;
    switch (arr->elem_type) {
        case TRIPI_GGUF_TYPE_FLOAT32: return (double)arr->data.f32[idx];
        case TRIPI_GGUF_TYPE_FLOAT64: return arr->data.f64[idx];
        default: return (double)tripi_gguf_arr_i64(arr, idx);
    }
}

uint64_t tripi_gguf_num_tensors(const TriPiGguf *g) { return g ? g->n_tensors : 0; }

const TriPiGgufTensor *tripi_gguf_tensor_at(const TriPiGguf *g, uint64_t idx) {
    if (!g || idx >= g->n_tensors) return NULL;
    return &g->tensors[idx];
}

const TriPiGgufTensor *tripi_gguf_find_tensor(const TriPiGguf *g, const char *name) {
    if (!g || !name || !g->t_hash) return NULL;
    size_t len = strlen(name);
    uint32_t slot = (uint32_t)tripi_siphash24(name, len, g->hash_k0, g->hash_k1) & g->t_hash_mask;
    while (g->t_hash[slot] != 0) {
        const TriPiGgufTensor *t = &g->tensors[g->t_hash[slot] - 1];
        if (t->name_len == len && memcmp(t->name, name, len) == 0) return t;
        slot = (slot + 1) & g->t_hash_mask;
    }
    return NULL;
}

const TriPiGgufTensor *tripi_gguf_find_tensor_fmt(const TriPiGguf *g, const char *fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof(buf)) return NULL;
    return tripi_gguf_find_tensor(g, buf);
}

/* ============================================================================
 * Exact GGML FP32 Dequantizers (for norms, routers, biases, conv1d, small tensors)
 * ============================================================================ */

static const float KVALUES_MXFP4_F32[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

static const int8_t KVALUES_IQ4NL_I8[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static void decode_k_scales_one(const uint8_t *sc, uint8_t scales[8], uint8_t mins[8]) {
    for (int j = 0; j < 4; j++) {
        scales[j] = sc[j] & 63;
        mins[j]   = sc[j + 4] & 63;
    }
    for (int j = 4; j < 8; j++) {
        scales[j] = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        mins[j]   = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
    }
}

int tripi_gguf_dequant_f32(const TriPiGgufTensor *t, float *out) {
    if (!t || !t->ptr || !out || t->ndims == 0 || t->ndims > 4) return -1;
    uint64_t ne = 1;
    for (uint32_t d = 0; d < t->ndims; d++) {
        if (t->dims[d] == 0 || __builtin_mul_overflow(ne, t->dims[d], &ne)) return -1;
    }
    uint32_t be = 0, bb = 0;
    if (tripi_ggml_type_info(t->ggml_type, NULL, &be, &bb) != 0 || be == 0 || bb == 0) return -1;
    if ((t->dims[0] % (uint64_t)be) != 0ULL || (ne % (uint64_t)be) != 0ULL) return -1;
    uint64_t nblk = ne / (uint64_t)be;
    uint64_t exp_bytes = 0;
    if (__builtin_mul_overflow(nblk, (uint64_t)bb, &exp_bytes) ||
        (t->nbytes != 0 && exp_bytes > t->nbytes)) {
        return -1;
    }
    const uint8_t *p = t->ptr;

    switch (t->ggml_type) {
        case 0: { /* F32 */
            size_t copy_bytes = 0;
            if (ne > (uint64_t)SIZE_MAX ||
                __builtin_mul_overflow((size_t)ne, sizeof(float), &copy_bytes)) {
                return -1;
            }
            memcpy(out, p, copy_bytes);
            return 0;
        }
        case 1: /* F16 */
            for (uint64_t i = 0; i < ne; i++) {
                uint16_t h;
                memcpy(&h, p + i * 2, 2);
                out[i] = fp16_to_f32_scalar(h);
            }
            return 0;
        case 30: /* BF16 */
            for (uint64_t i = 0; i < ne; i++) {
                uint16_t b;
                memcpy(&b, p + i * 2, 2);
                out[i] = bf16_to_f32_scalar(b);
            }
            return 0;
        case 8: { /* Q8_0 (32 elems, 34B) */
            uint64_t nb = ne / 32;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 34;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float d = fp16_to_f32_scalar(dh);
                const int8_t *qs = (const int8_t *)(blk + 2);
                float *dst = out + b * 32;
                for (int i = 0; i < 32; i++) dst[i] = d * (float)qs[i];
            }
            return 0;
        }
        case 2: { /* Q4_0 (32 elems, 18B) */
            uint64_t nb = ne / 32;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 18;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float d = fp16_to_f32_scalar(dh);
                const uint8_t *qs = blk + 2;
                float *dst = out + b * 32;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * (float)((int)(qs[i] & 0x0F) - 8);
                    dst[i + 16] = d * (float)((int)(qs[i] >> 4)   - 8);
                }
            }
            return 0;
        }
        case 20: { /* IQ4_NL (32 elems, 18B) */
            uint64_t nb = ne / 32;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 18;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float d = fp16_to_f32_scalar(dh);
                const uint8_t *qs = blk + 2;
                float *dst = out + b * 32;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * (float)KVALUES_IQ4NL_I8[qs[i] & 0x0F];
                    dst[i + 16] = d * (float)KVALUES_IQ4NL_I8[qs[i] >> 4];
                }
            }
            return 0;
        }
        case 39: { /* MXFP4 (32 elems, 17B) */
            uint64_t nb = ne / 32;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 17;
                uint32_t e = blk[0];
                uint32_t bits = (e == 255) ? 0u : ((e < 2) ? (0x00200000u << e) : ((e - 1u) << 23));
                float d;
                memcpy(&d, &bits, 4);
                const uint8_t *qs = blk + 1;
                float *dst = out + b * 32;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * KVALUES_MXFP4_F32[qs[i] & 0x0F];
                    dst[i + 16] = d * KVALUES_MXFP4_F32[qs[i] >> 4];
                }
            }
            return 0;
        }
        case 34: { /* TQ1_0 (256 elems, 54B: qs[48] + qh[4] + fp16 d) */
            static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
            uint64_t nb = ne / 256u;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 54u;
                const uint8_t *qs  = blk;
                const uint8_t *qh  = blk + 48;
                uint16_t dh;
                memcpy(&dh, blk + 52, 2);
                float d = fp16_to_f32_scalar(dh);
                float *dst = out + b * 256u;
                for (int r = 0; r < 160; r++) {
                    uint8_t q = (uint8_t)(qs[r & 31] * pow3[r >> 5]);
                    dst[r] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
                for (int s = 0; s < 80; s++) {
                    uint8_t q = (uint8_t)(qs[32 + (s & 15)] * pow3[s >> 4]);
                    dst[160 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
                for (int s = 0; s < 16; s++) {
                    uint8_t q = (uint8_t)(qh[s & 3] * pow3[s >> 2]);
                    dst[240 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
            }
            return 0;
        }
        case 42:
        case 142: { /* Q2_0 (64, 18B) / PQ2_0 (128, 34B) */
            uint32_t qk = (t->ggml_type == 42) ? 64u : 128u;
            uint32_t bb = (t->ggml_type == 42) ? 18u : 34u;
            uint64_t nb = ne / qk;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * bb;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float d = fp16_to_f32_scalar(dh);
                const uint8_t *qs = blk + 2;
                float *dst = out + b * qk;
                for (uint32_t i = 0; i < qk / 4; i++) {
                    uint8_t v = qs[i];
                    dst[i * 4 + 0] = d * (float)((int)(v & 0x03) - 1);
                    dst[i * 4 + 1] = d * (float)((int)((v >> 2) & 0x03) - 1);
                    dst[i * 4 + 2] = d * (float)((int)((v >> 4) & 0x03) - 1);
                    dst[i * 4 + 3] = d * (float)((int)((v >> 6) & 0x03) - 1);
                }
            }
            return 0;
        }
        case 12: { /* Q4_K (256 elems, 144B) */
            uint64_t nb = ne / 256;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 144;
                uint16_t dh, dminh;
                memcpy(&dh, blk, 2);
                memcpy(&dminh, blk + 2, 2);
                float d = fp16_to_f32_scalar(dh);
                float dmin = fp16_to_f32_scalar(dminh);
                uint8_t sc[8], mn[8];
                decode_k_scales_one(blk + 4, sc, mn);
                const uint8_t *qs = blk + 16;
                float *dst = out + b * 256;
                for (int g = 0; g < 4; g++) {
                    float d1 = d * sc[2 * g],     m1 = dmin * mn[2 * g];
                    float d2 = d * sc[2 * g + 1], m2 = dmin * mn[2 * g + 1];
                    const uint8_t *q = qs + g * 32;
                    for (int i = 0; i < 32; i++) {
                        dst[g * 64 + i]      = d1 * (float)(q[i] & 0x0F) - m1;
                        dst[g * 64 + 32 + i] = d2 * (float)(q[i] >> 4)   - m2;
                    }
                }
            }
            return 0;
        }
        case 13: { /* Q5_K (256 elems, 176B) */
            uint64_t nb = ne / 256;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 176;
                uint16_t dh, dminh;
                memcpy(&dh, blk, 2);
                memcpy(&dminh, blk + 2, 2);
                float d = fp16_to_f32_scalar(dh);
                float dmin = fp16_to_f32_scalar(dminh);
                uint8_t sc[8], mn[8];
                decode_k_scales_one(blk + 4, sc, mn);
                const uint8_t *qh = blk + 16;
                const uint8_t *qs = blk + 48;
                float *dst = out + b * 256;
                for (int g = 0; g < 4; g++) {
                    float d1 = d * sc[2 * g],     m1 = dmin * mn[2 * g];
                    float d2 = d * sc[2 * g + 1], m2 = dmin * mn[2 * g + 1];
                    const uint8_t *q = qs + g * 32;
                    uint8_t u1 = (uint8_t)(1u << (2 * g));
                    uint8_t u2 = (uint8_t)(1u << (2 * g + 1));
                    for (int i = 0; i < 32; i++) {
                        int q1 = (q[i] & 0x0F) + ((qh[i] & u1) ? 16 : 0);
                        int q2 = (q[i] >> 4)   + ((qh[i] & u2) ? 16 : 0);
                        dst[g * 64 + i]      = d1 * (float)q1 - m1;
                        dst[g * 64 + 32 + i] = d2 * (float)q2 - m2;
                    }
                }
            }
            return 0;
        }
        case 14: { /* Q6_K (256 elems, 210B) */
            uint64_t nb = ne / 256;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = p + b * 210;
                const uint8_t *ql = blk;
                const uint8_t *qh = blk + 128;
                const int8_t  *sc = (const int8_t *)(blk + 192);
                uint16_t dh;
                memcpy(&dh, blk + 208, 2);
                float d = fp16_to_f32_scalar(dh);
                float *dst = out + b * 256;
                for (int n = 0; n < 2; n++) {
                    const uint8_t *qln = ql + n * 64;
                    const uint8_t *qhn = qh + n * 32;
                    const int8_t  *scn = sc + n * 8;
                    float *y = dst + n * 128;
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int q1 = (int)((qln[l]      & 0x0F) | (((qhn[l] >> 0) & 3) << 4)) - 32;
                        int q2 = (int)((qln[l + 32] & 0x0F) | (((qhn[l] >> 2) & 3) << 4)) - 32;
                        int q3 = (int)((qln[l]      >> 4)   | (((qhn[l] >> 4) & 3) << 4)) - 32;
                        int q4 = (int)((qln[l + 32] >> 4)   | (((qhn[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * (float)scn[is + 0] * (float)q1;
                        y[l + 32] = d * (float)scn[is + 2] * (float)q2;
                        y[l + 64] = d * (float)scn[is + 4] * (float)q3;
                        y[l + 96] = d * (float)scn[is + 6] * (float)q4;
                    }
                }
            }
            return 0;
        }
        default:
            fprintf(stderr, "tripi_gguf: unsupported f32 dequant type %d for tensor %s\n", t->ggml_type, t->name);
            return -1;
    }
}

int tripi_gguf_base_block_count(const TriPiGguf *g, int *out_n_mtp) {
    if (out_n_mtp) *out_n_mtp = 0;
    if (!g) return 0;
    int64_t raw_nl64 = tripi_gguf_arch_i64(g, "block_count", 0);
    int64_t n_mtp64  = tripi_gguf_arch_i64(g, "nextn_predict_layers", 0);
    int raw_nl = (raw_nl64 >= 0 && raw_nl64 <= INT_MAX) ? (int)raw_nl64 : 0;
    int n_mtp  = (n_mtp64  >= 0 && n_mtp64  <= INT_MAX) ? (int)n_mtp64  : 0;
    if (n_mtp <= 0 && raw_nl > 1 &&
        tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.eh_proj.weight", raw_nl - 1) != NULL) {
        n_mtp = 1;
    }
    int nl = raw_nl;
    if (n_mtp > 0 && raw_nl > n_mtp) {
        int cand = raw_nl - n_mtp;
        if (tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.eh_proj.weight", cand) != NULL ||
            (tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_norm.weight", cand) == NULL &&
             tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_exps.weight", cand) == NULL)) {
            nl = cand;
        }
    }
    if (out_n_mtp) *out_n_mtp = n_mtp;
    return nl;
}

float *tripi_gguf_alloc_f32(const TriPiGguf *g, const char *name, size_t *out_ne) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t || t->ndims == 0 || t->ndims > 4) return NULL;
    uint64_t ne64 = 1;
    for (uint32_t d = 0; d < t->ndims; d++) {
        if (t->dims[d] == 0 || __builtin_mul_overflow(ne64, t->dims[d], &ne64)) return NULL;
    }
    if (ne64 > (uint64_t)SIZE_MAX) return NULL;
    size_t ne = (size_t)ne64;
    size_t bytes = 0;
    if (__builtin_mul_overflow(ne, sizeof(float), &bytes)) return NULL;
    size_t padded = 0;
    if (__builtin_add_overflow(bytes, (size_t)63u, &padded)) return NULL;
    size_t alloc_bytes = (padded / 64u) * 64u;
    if (alloc_bytes == 0) alloc_bytes = 64u;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, alloc_bytes) != 0) return NULL;
    if (tripi_gguf_dequant_f32(t, (float *)ptr) != 0) {
        free(ptr);
        return NULL;
    }
    if (out_ne) *out_ne = ne;
    return (float *)ptr;
}

float *tripi_gguf_alloc_f32_fmt(const TriPiGguf *g, size_t *out_ne, const char *fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof(buf)) return NULL;
    return tripi_gguf_alloc_f32(g, buf, out_ne);
}

float *tripi_gguf_alloc_f32_transpose(const TriPiGguf *g, const char *name, size_t *out_rows, size_t *out_cols) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t || tripi_gguf_tensor_eff_ndims(t) != 2u) return NULL;
    /* In GGUF, dims[0] is fastest-varying (cols), dims[1] is rows (shape in C/NumPy is [dims[1], dims[0]]). */
    if (t->dims[0] == 0 || t->dims[1] == 0 ||
        t->dims[0] > (uint64_t)SIZE_MAX || t->dims[1] > (uint64_t)SIZE_MAX) {
        return NULL;
    }
    size_t cols = (size_t)t->dims[0];
    size_t rows = (size_t)t->dims[1];
    size_t ne = 0;
    if (__builtin_mul_overflow(rows, cols, &ne)) return NULL;
    size_t raw_bytes = 0;
    if (__builtin_mul_overflow(ne, sizeof(float), &raw_bytes)) return NULL;
    size_t padded = 0;
    if (__builtin_add_overflow(raw_bytes, (size_t)63u, &padded)) return NULL;
    size_t alloc_bytes = (padded / 64u) * 64u;
    if (alloc_bytes == 0) alloc_bytes = 64u;

    float *tmp = (float *)malloc(raw_bytes);
    if (!tmp) return NULL;
    if (tripi_gguf_dequant_f32(t, tmp) != 0) {
        free(tmp);
        return NULL;
    }
    void *out = NULL;
    if (posix_memalign(&out, 64, alloc_bytes) != 0) {
        free(tmp);
        return NULL;
    }
    float *dst = (float *)out;
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            dst[c * rows + r] = tmp[r * cols + c];
        }
    }
    free(tmp);
    if (out_rows) *out_rows = cols; /* transposed rows */
    if (out_cols) *out_cols = rows; /* transposed cols */
    return dst;
}

int tripi_hash_gguf_model(const TriPiGguf *g, int full_sha256, char out_hex[TRIPI_SHA256_HEX]) {
    if (!g || !out_hex) return -1;
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);

    const char *tag = full_sha256 ? "TRIPI_GGUF_FULL_V1" : "TRIPI_GGUF_FAST_V1";
    tripi_sha256_update(&ctx, tag, strlen(tag));
    const char *arch = tripi_gguf_arch(g);
    tripi_sha256_update(&ctx, arch, strlen(arch) + 1);

    int n_shards = tripi_gguf_num_shards(g);
    tripi_sha256_update(&ctx, &n_shards, sizeof(n_shards));
    for (int s = 0; s < n_shards; s++) {
        int fd = tripi_gguf_shard_fd(g, s);
        uint64_t sz = tripi_gguf_shard_size(g, s);
        if (fd < 0) return -1;
        char shex[TRIPI_SHA256_HEX];
        if (full_sha256) {
            if (tripi_sha256_file_full(g->shards[s].path, shex) != 0) return -1;
        } else {
            if (tripi_sha256_fd_fast(fd, sz, shex) != 0) return -1;
        }
        tripi_sha256_update(&ctx, &sz, sizeof(sz));
        tripi_sha256_update(&ctx, shex, 64);
    }

    uint64_t nt = tripi_gguf_num_tensors(g);
    tripi_sha256_update(&ctx, &nt, sizeof(nt));
    for (uint64_t i = 0; i < nt; i++) {
        const TriPiGgufTensor *t = tripi_gguf_tensor_at(g, i);
        if (!t) continue;
        tripi_sha256_update(&ctx, t->name, t->name_len + 1);
        tripi_sha256_update(&ctx, &t->ndims, sizeof(t->ndims));
        tripi_sha256_update(&ctx, t->dims, sizeof(t->dims));
        tripi_sha256_update(&ctx, &t->ggml_type, sizeof(t->ggml_type));
        tripi_sha256_update(&ctx, &t->shard_idx, sizeof(t->shard_idx));
        tripi_sha256_update(&ctx, &t->file_off, sizeof(t->file_off));
        tripi_sha256_update(&ctx, &t->nbytes, sizeof(t->nbytes));
    }

    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&ctx, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}
