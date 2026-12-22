/*
 * tripi_hf_convert.c - Pure-C11 HuggingFace SafeTensors validator, load-plan API,
 *                      streaming GGUF v3 converter, and deterministic quantizer (V6).
 *
 * Library safety invariants:
 *   - NEVER calls abort() or exit().
 *   - NEVER executes model-provided code (`trust_remote_code` / `auto_map` rejected).
 *   - Pure portable GNU C11 (zero NEON/Vulkan/NPU dependencies; compiles identically
 *     on x86_64 host sanitizers and AArch64 Cortex-A720 targets).
 *   - Strictly bounded per-tensor row/chunk working memory + atomic temp+fsync+rename.
 */
#define _GNU_SOURCE

#include "tripi_hf_convert.h"
#include "tripi_io.h"
#include "tripi_json.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

/* Portable IEEE-754 Binary16 helpers exported by csrc/tripi_safetensors.c (A7). */
extern float    tripi_st_fp16_to_f32_portable(uint16_t h);
extern uint16_t tripi_st_f32_to_fp16_portable(float f);

#define HF_MAX_CONFIG_BYTES    (4ULL * 1024ULL * 1024ULL)
#define HF_MAX_INDEX_BYTES     (32ULL * 1024ULL * 1024ULL)
#define HF_MAX_TOKENIZER_BYTES (128ULL * 1024ULL * 1024ULL)
#define HF_MAX_RECIPE_BYTES    (4ULL * 1024ULL * 1024ULL)
#define HF_MAX_IMATRIX_BYTES   (128ULL * 1024ULL * 1024ULL)
#define HF_MAX_SHARDS          256u
#define HF_MAX_LAYERS          512u
#define HF_MAX_DIM             65536u
#define HF_MAX_HEADS           512u
#define HF_MAX_VOCAB           1000000u
#define HF_MAX_CTX             16777216u
#define HF_GGUF_ALIGN          32ULL
#define HF_STREAM_CHUNK_BYTES  (1024ULL * 1024ULL) /* 1 MiB bounded row-chunk buffer */
#define HF_STREAM_MAX_ROWS     64u

/* ============================================================================
 * Utilities & Portable Numeric Conversions
 * ============================================================================ */

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool checked_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    if (a <= 1ULL) return v;
    uint64_t rem = v % a;
    if (rem == 0ULL) return v;
    uint64_t add = a - rem;
    return (v <= UINT64_MAX - add) ? (v + add) : UINT64_MAX;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        /* NaN -> quiet BF16 NaN preserving sign and payload */
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x00007FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

static inline int round_clamp_i32(float v, int lo, int hi) {
    if (!isfinite(v)) return 0;
    if (v <= (float)lo) return lo;
    if (v >= (float)hi) return hi;
    int r = (v >= 0.0f) ? (int)floorf(v + 0.5f) : -(int)floorf(-v + 0.5f);
    if (r < lo) r = lo;
    if (r > hi) r = hi;
    return r;
}

static bool is_reg_file(const char *path) {
    struct stat sb;
    return path && path[0] && stat(path, &sb) == 0 && S_ISREG(sb.st_mode);
}

static bool is_dir_path(const char *path) {
    struct stat sb;
    return path && path[0] && stat(path, &sb) == 0 && S_ISDIR(sb.st_mode);
}

static int read_file_bounded(const char *path, uint64_t max_bytes,
                             uint8_t **out_buf, size_t *out_len,
                             char *err, size_t err_cap) {
    if (!path || !path[0] || !out_buf || !out_len) {
        set_err(err, err_cap, "invalid arguments to read_file_bounded");
        return -1;
    }
    *out_buf = NULL;
    *out_len = 0;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        set_err(err, err_cap, "cannot open '%s': %s", path, strerror(errno));
        return -1;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0) {
        int saved = errno;
        close(fd);
        set_err(err, err_cap, "fstat failed on '%s': %s", path, strerror(saved));
        return -1;
    }
    if (!S_ISREG(sb.st_mode)) {
        close(fd);
        set_err(err, err_cap, "not a regular file: '%s'", path);
        return -1;
    }
    if (sb.st_size < 0 || (uint64_t)sb.st_size > max_bytes ||
        (uint64_t)sb.st_size > (uint64_t)(SIZE_MAX - 2u)) {
        close(fd);
        set_err(err, err_cap, "file '%s' exceeds size limit (%llu > %llu bytes)",
                path, (unsigned long long)sb.st_size, (unsigned long long)max_bytes);
        return -1;
    }

    size_t sz = (size_t)sb.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz + 1u);
    if (!buf) {
        close(fd);
        set_err(err, err_cap, "out of memory reading '%s' (%zu bytes)", path, sz);
        return -1;
    }

    size_t got = 0;
    while (got < sz) {
        ssize_t r = read(fd, buf + got, sz - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            int saved = errno;
            free(buf);
            close(fd);
            set_err(err, err_cap, "read failed on '%s': %s", path, strerror(saved));
            return -1;
        }
        if (r == 0) {
            free(buf);
            close(fd);
            set_err(err, err_cap, "unexpected EOF reading '%s' (%zu/%zu bytes)", path, got, sz);
            return -1;
        }
        got += (size_t)r;
    }
    close(fd);
    buf[sz] = '\0';
    *out_buf = buf;
    *out_len = sz;
    return 0;
}

static TriPiJson *parse_json_file_strict(const char *path, uint64_t max_bytes,
                                         char *err, size_t err_cap) {
    uint8_t *raw = NULL;
    size_t len = 0;
    if (read_file_bounded(path, max_bytes, &raw, &len, err, err_cap) != 0) {
        return NULL;
    }
    char jerr[256] = {0};
    TriPiJson *j = tripi_json_parse_ex((const char *)raw, len, TRIPI_JSON_PARSE_STRICT,
                                       jerr, sizeof(jerr));
    free(raw);
    if (!j) {
        set_err(err, err_cap, "strict JSON parse error in '%s': %s",
                path, jerr[0] ? jerr : "malformed JSON");
        return NULL;
    }
    return j;
}

static bool safe_join_path(char *dst, size_t cap, const char *dir, const char *name) {
    if (!dst || cap == 0 || !dir || !dir[0] || !name || !name[0]) return false;
    size_t dlen = strlen(dir);
    while (dlen > 1 && dir[dlen - 1] == '/') dlen--;
    int n = snprintf(dst, cap, "%.*s/%s", (int)dlen, dir, name);
    return (n > 0 && (size_t)n < cap);
}

static bool valid_shard_basename(const char *name) {
    if (!name || !name[0]) return false;
    size_t len = strlen(name);
    if (len <= 12 || strcmp(name + len - 12, ".safetensors") != 0) return false;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)name[i];
        if (c == '/' || c == '\\' || c < 0x20u) return false;
        if (i + 1 < len && c == '.' && name[i + 1] == '.') return false;
    }
    return true;
}

static const char *path_basename_ptr(const char *path) {
    if (!path || !path[0]) return "model";
    size_t len = strlen(path);
    while (len > 1 && path[len - 1] == '/') len--;
    const char *p = path + len;
    while (p > path && *(p - 1) != '/') p--;
    return (*p && *p != '/') ? p : "model";
}

/* ============================================================================
 * Quant Type & RoPE Permutation Helpers
 * ============================================================================ */

int tripi_hf_quant_type_parse(const char *name, TriPiHfQuantType *out) {
    if (!name || !name[0] || !out) return -1;
    if (strcasecmp(name, "auto") == 0) { *out = TRIPI_HF_QUANT_AUTO; return 0; }
    if (strcasecmp(name, "f32") == 0 || strcasecmp(name, "fp32") == 0) {
        *out = TRIPI_HF_QUANT_F32; return 0;
    }
    if (strcasecmp(name, "f16") == 0 || strcasecmp(name, "fp16") == 0) {
        *out = TRIPI_HF_QUANT_F16; return 0;
    }
    if (strcasecmp(name, "bf16") == 0) { *out = TRIPI_HF_QUANT_BF16; return 0; }
    if (strcasecmp(name, "q8_0") == 0 || strcasecmp(name, "q8") == 0) {
        *out = TRIPI_HF_QUANT_Q8_0; return 0;
    }
    if (strcasecmp(name, "q4_k") == 0 || strcasecmp(name, "q4k") == 0 ||
        strcasecmp(name, "q4_k_m") == 0 || strcasecmp(name, "q4_k_s") == 0) {
        *out = TRIPI_HF_QUANT_Q4_K; return 0;
    }
    return -1;
}

const char *tripi_hf_quant_type_name(TriPiHfQuantType qt) {
    switch (qt) {
        case TRIPI_HF_QUANT_AUTO: return "auto";
        case TRIPI_HF_QUANT_F32:  return "F32";
        case TRIPI_HF_QUANT_F16:  return "F16";
        case TRIPI_HF_QUANT_BF16: return "BF16";
        case TRIPI_HF_QUANT_Q8_0: return "Q8_0";
        case TRIPI_HF_QUANT_Q4_K: return "Q4_K";
        default:                  return "UNKNOWN";
    }
}

const char *tripi_hf_dtype_name(TriPiStDtype dt) {
    switch (dt) {
        case TRIPI_ST_F32:  return "F32";
        case TRIPI_ST_F16:  return "F16";
        case TRIPI_ST_BF16: return "BF16";
        case TRIPI_ST_I32:  return "I32";
        case TRIPI_ST_I64:  return "I64";
        case TRIPI_ST_I8:   return "I8";
        case TRIPI_ST_U8:   return "U8";
        case TRIPI_ST_BOOL: return "BOOL";
        default:            return "UNKNOWN";
    }
}

static TriPiHfQuantType st_dtype_to_quant(TriPiStDtype dt) {
    switch (dt) {
        case TRIPI_ST_F32:  return TRIPI_HF_QUANT_F32;
        case TRIPI_ST_F16:  return TRIPI_HF_QUANT_F16;
        case TRIPI_ST_BF16: return TRIPI_HF_QUANT_BF16;
        default:            return TRIPI_HF_QUANT_F32;
    }
}

static int quant_type_geom(TriPiHfQuantType qt, uint32_t *out_be, uint32_t *out_bb) {
    switch (qt) {
        case TRIPI_HF_QUANT_F32:  *out_be = 1;   *out_bb = 4;   return 0;
        case TRIPI_HF_QUANT_F16:  *out_be = 1;   *out_bb = 2;   return 0;
        case TRIPI_HF_QUANT_BF16: *out_be = 1;   *out_bb = 2;   return 0;
        case TRIPI_HF_QUANT_Q8_0: *out_be = 32;  *out_bb = 34;  return 0;
        case TRIPI_HF_QUANT_Q4_K: *out_be = 256; *out_bb = 144; return 0;
        default: return -1;
    }
}

static bool quant_type_is_quantized(TriPiHfQuantType qt) {
    return (qt == TRIPI_HF_QUANT_Q8_0 || qt == TRIPI_HF_QUANT_Q4_K);
}

/* HF Llama split-half RoPE -> GGUF NORM interleaved RoPE row index mapping.
 * Destination row r = h*HD + d (d = 2*i + p, p in {0,1}):
 *   src_row = h*HD + p*(HD/2) + i
 */
uint64_t tripi_hf_permute_rope_src_row(uint64_t dst_row, uint32_t n_heads, uint32_t head_dim) {
    if (n_heads == 0 || head_dim == 0 || (head_dim & 1u) != 0) return dst_row;
    uint64_t total = (uint64_t)n_heads * (uint64_t)head_dim;
    if (dst_row >= total) return dst_row;
    uint64_t h = dst_row / (uint64_t)head_dim;
    uint64_t d = dst_row % (uint64_t)head_dim;
    uint64_t half = (uint64_t)(head_dim / 2u);
    uint64_t src_d = ((d & 1ULL) == 0ULL) ? (d >> 1) : (half + (d >> 1));
    return h * (uint64_t)head_dim + src_d;
}

/* ============================================================================
 * Deterministic Portable Row Quantizers: Q8_0 (34B/32) and Q4_K (144B/256)
 * ============================================================================ */

int tripi_hf_quant_row_q8_0(const float *src, uint32_t K, const float *imp_opt, uint8_t *dst) {
    if (!src || !dst || K == 0 || (K & 31u) != 0) return -1;
    uint32_t nb = K / 32u;

    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = src + (size_t)b * 32u;
        const float *wb = imp_opt ? (imp_opt + (size_t)b * 32u) : NULL;
        uint8_t *blk = dst + (size_t)b * 34u;

        float amax = 0.0f;
        double w_sum = 0.0;
        for (int i = 0; i < 32; i++) {
            if (!isfinite(xb[i])) return -1;
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
            if (wb) {
                if (!isfinite(wb[i]) || wb[i] < 0.0f) return -1;
                w_sum += (double)wb[i];
            }
        }
        if (amax == 0.0f) {
            memset(blk, 0, 34u);
            continue;
        }

        float d0 = amax / 127.0f;
        uint16_t best_dh = tripi_st_f32_to_fp16_portable(d0);
        float best_dq = tripi_st_fp16_to_f32_portable(best_dh);
        if (best_dq <= 0.0f || !isfinite(best_dq)) {
            memset(blk, 0, 34u);
            continue;
        }
        int8_t best_q[32];
        float id0 = 1.0f / best_dq;
        for (int i = 0; i < 32; i++) {
            best_q[i] = (int8_t)round_clamp_i32(xb[i] * id0, -127, 127);
        }

        /* When importance weights are supplied, refine scale to minimize weighted MSE */
        if (wb && w_sum > 0.0) {
            double w_floor = (w_sum / 32.0) * 1e-6;
            double best_err = 0.0;
            for (int i = 0; i < 32; i++) {
                double wi = (double)wb[i] + w_floor;
                double diff = (double)xb[i] - (double)best_dq * (double)best_q[i];
                best_err += wi * diff * diff;
            }

            /* Evaluate WLS-refined scale + mild clipping grid (clips low-importance outliers) */
            static const float k_fracs[7] = { 1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.75f };
            for (int fidx = 0; fidx < 7; fidx++) {
                float cand_d = d0 * k_fracs[fidx];
                if (cand_d <= 0.0f || !isfinite(cand_d)) continue;
                int8_t cq[32];
                for (int it = 0; it < 2; it++) {
                    uint16_t ch = tripi_st_f32_to_fp16_portable(cand_d);
                    float cdq = tripi_st_fp16_to_f32_portable(ch);
                    if (cdq <= 0.0f || !isfinite(cdq)) break;
                    float cid = 1.0f / cdq;
                    double num = 0.0, den = 0.0, err = 0.0;
                    for (int i = 0; i < 32; i++) {
                        int qv = round_clamp_i32(xb[i] * cid, -127, 127);
                        cq[i] = (int8_t)qv;
                        double wi = (double)wb[i] + w_floor;
                        double qd = (double)qv;
                        num += wi * (double)xb[i] * qd;
                        den += wi * qd * qd;
                        double diff = (double)xb[i] - (double)cdq * qd;
                        err += wi * diff * diff;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_dh  = ch;
                        memcpy(best_q, cq, 32u);
                    }
                    if (den <= 1e-18 || num <= 0.0) break;
                    cand_d = (float)(num / den);
                }
            }
        }

        memcpy(blk, &best_dh, 2u);
        memcpy(blk + 2u, best_q, 32u);
    }
    return 0;
}

static void q4k_fit_subblock(const float *x, const float *w,
                             float *out_scale, float *out_min) {
    float xmin = x[0], xmax = x[0];
    double w_sum_raw = 0.0;
    for (int i = 0; i < 32; i++) {
        float v = x[i];
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
        if (w) w_sum_raw += (double)w[i];
    }
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax < 0.0f) xmax = 0.0f;
    if (xmax == xmin) {
        *out_scale = 0.0f;
        *out_min   = -xmin;
        return;
    }

    bool use_w = (w != NULL && w_sum_raw > 0.0);
    double w_floor = use_w ? ((w_sum_raw / 32.0) * 1e-6) : 0.0;
    double sum_w = 0.0, sum_x = 0.0;
    double weff[32];
    for (int i = 0; i < 32; i++) {
        weff[i] = use_w ? ((double)w[i] + w_floor) : 1.0;
        sum_w += weff[i];
        sum_x += weff[i] * (double)x[i];
    }

    float best_scale = (xmax - xmin) / 15.0f;
    float best_min   = -xmin;
    double best_err  = DBL_MAX;
    float xmean = (sum_w > 0.0) ? (float)(sum_x / sum_w) : 0.0f;

    /* Search 17 clipping factors (symmetrically around weighted mean) x 2 WLS iterations */
    const int n_steps = 16;
    for (int step = 0; step <= n_steps; step++) {
        float frac = 1.0f - 0.025f * (float)step;
        float lo = (step == 0) ? xmin : (xmean + frac * (xmin - xmean));
        float hi = (step == 0) ? xmax : (xmean + frac * (xmax - xmean));
        if (lo > 0.0f) lo = 0.0f;
        if (hi < 0.0f) hi = 0.0f;
        float span = hi - lo;
        if (span <= 0.0f) continue;
        float iscale  = 15.0f / span;
        float cur_min = -lo;
        uint8_t L[32];

        for (int it = 0; it < 2; it++) {
            double s_l = 0.0, s_ll = 0.0, s_lx = 0.0;
            for (int i = 0; i < 32; i++) {
                int qi = round_clamp_i32((x[i] + cur_min) * iscale, 0, 15);
                L[i] = (uint8_t)qi;
                double wi = weff[i];
                double li = (double)qi;
                s_l  += wi * li;
                s_ll += wi * li * li;
                s_lx += wi * li * (double)x[i];
            }
            double D = sum_w * s_ll - s_l * s_l;
            double sc = 0.0, mn = 0.0;
            if (D > 1e-12) {
                sc = (sum_w * s_lx - s_l * sum_x) / D;
                mn = (s_l * s_lx - s_ll * sum_x) / D;
            } else {
                sc = (double)span / 15.0;
                mn = (double)(-lo);
            }
            if (mn < 0.0) {
                mn = 0.0;
                sc = (s_ll > 1e-12) ? (s_lx / s_ll) : 0.0;
            }
            if (sc < 0.0) sc = 0.0;

            double err = 0.0;
            for (int i = 0; i < 32; i++) {
                double diff = sc * (double)L[i] - mn - (double)x[i];
                err += weff[i] * diff * diff;
            }
            if (isfinite(err) && err < best_err) {
                best_err   = err;
                best_scale = (float)sc;
                best_min   = (float)mn;
            }
            if (sc <= 1e-12) break;
            iscale  = (float)(1.0 / sc);
            cur_min = (float)mn;
        }
    }

    *out_scale = best_scale;
    *out_min   = best_min;
}

/* Exact inverse of decode_k_scales_one() in csrc/tripi_gguf.c and
 * tripi_q4k_unpack_sc() in csrc/tripi_quant.inc. */
static void encode_k_scales_one(const uint8_t s[8], const uint8_t m[8], uint8_t sc[12]) {
    for (int j = 0; j < 4; j++) {
        sc[j]     = (uint8_t)((s[j] & 63u) | ((s[j + 4] & 0x30u) << 2));
        sc[j + 4] = (uint8_t)((m[j] & 63u) | ((m[j + 4] & 0x30u) << 2));
        sc[j + 8] = (uint8_t)((s[j + 4] & 0x0Fu) | ((m[j + 4] & 0x0Fu) << 4));
    }
}

int tripi_hf_quant_row_q4_k(const float *src, uint32_t K, const float *imp_opt, uint8_t *dst) {
    if (!src || !dst || K == 0 || (K & 255u) != 0) return -1;
    uint32_t nb = K / 256u;

    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = src + (size_t)b * 256u;
        const float *wb = imp_opt ? (imp_opt + (size_t)b * 256u) : NULL;
        uint8_t *blk = dst + (size_t)b * 144u;

        for (int i = 0; i < 256; i++) {
            if (!isfinite(xb[i])) return -1;
            if (wb && (!isfinite(wb[i]) || wb[i] < 0.0f)) return -1;
        }

        float scales_f[8], mins_f[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int sb = 0; sb < 8; sb++) {
            q4k_fit_subblock(xb + sb * 32, wb ? (wb + sb * 32) : NULL,
                             &scales_f[sb], &mins_f[sb]);
            if (scales_f[sb] > max_scale) max_scale = scales_f[sb];
            if (mins_f[sb]   > max_min)   max_min   = mins_f[sb];
        }

        uint16_t dh    = (max_scale > 0.0f) ? tripi_st_f32_to_fp16_portable(max_scale / 63.0f) : 0u;
        uint16_t dminh = (max_min   > 0.0f) ? tripi_st_f32_to_fp16_portable(max_min   / 63.0f) : 0u;
        float d_q    = tripi_st_fp16_to_f32_portable(dh);
        float dmin_q = tripi_st_fp16_to_f32_portable(dminh);

        uint8_t sc_q[8], mn_q[8];
        for (int sb = 0; sb < 8; sb++) {
            sc_q[sb] = (d_q > 0.0f)
                     ? (uint8_t)round_clamp_i32(scales_f[sb] / d_q, 0, 63)
                     : 0u;
            mn_q[sb] = (dmin_q > 0.0f)
                     ? (uint8_t)round_clamp_i32(mins_f[sb] / dmin_q, 0, 63)
                     : 0u;
        }

        memcpy(blk + 0u, &dh, 2u);
        memcpy(blk + 2u, &dminh, 2u);
        encode_k_scales_one(sc_q, mn_q, blk + 4u);

        uint8_t *qs = blk + 16u;
        for (int g = 0; g < 4; g++) {
            float d1 = d_q * (float)sc_q[2 * g];
            float m1 = dmin_q * (float)mn_q[2 * g];
            float d2 = d_q * (float)sc_q[2 * g + 1];
            float m2 = dmin_q * (float)mn_q[2 * g + 1];
            float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
            float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
            const float *x1 = xb + g * 64;
            const float *x2 = xb + g * 64 + 32;
            uint8_t *qg = qs + g * 32;
            for (int i = 0; i < 32; i++) {
                uint8_t q1 = (d1 > 0.0f) ? (uint8_t)round_clamp_i32((x1[i] + m1) * id1, 0, 15) : 0u;
                uint8_t q2 = (d2 > 0.0f) ? (uint8_t)round_clamp_i32((x2[i] + m2) * id2, 0, 15) : 0u;
                qg[i] = (uint8_t)(q1 | (uint8_t)(q2 << 4));
            }
        }
    }
    return 0;
}

/* ============================================================================
 * Mixed-Precision JSON Recipe (TriPi RCO/GSQ compatible concepts)
 * ============================================================================ */

typedef struct {
    char             key[128];
    TriPiHfQuantType qtype;
} RecipeKV;

struct TriPiQuantRecipe {
    char             name[128];
    char             description[256];
    bool             has_default;
    TriPiHfQuantType default_type;
    bool             has_embd;
    TriPiHfQuantType embd_type;
    bool             has_head;
    TriPiHfQuantType head_type;

    RecipeKV        *by_linear;
    size_t           n_by_linear;
    RecipeKV        *overrides;
    size_t           n_overrides;
};

static bool recipe_parse_qtype_strict(const TriPiJson *v, TriPiHfQuantType *out) {
    if (!v || v->type != TRIPI_JSON_STRING || !v->v.str.s || v->v.str.len == 0) return false;
    TriPiHfQuantType qt = TRIPI_HF_QUANT_AUTO;
    if (tripi_hf_quant_type_parse(v->v.str.s, &qt) != 0) return false;
    if (qt == TRIPI_HF_QUANT_AUTO) return false;
    *out = qt;
    return true;
}

static bool valid_linear_role_key(const char *k) {
    if (!k || !k[0]) return false;
    return strcmp(k, "q") == 0    || strcmp(k, "k") == 0   || strcmp(k, "v") == 0    ||
           strcmp(k, "qkv") == 0  || strcmp(k, "o") == 0   || strcmp(k, "gate") == 0 ||
           strcmp(k, "up") == 0   || strcmp(k, "gu") == 0  || strcmp(k, "down") == 0 ||
           strcmp(k, "dn") == 0;
}

static bool valid_override_key(const char *k) {
    if (!k || !k[0] || strlen(k) >= 128) return false;
    if (strcmp(k, "token_embd.weight") == 0 || strcmp(k, "output.weight") == 0 ||
        strcmp(k, "output_norm.weight") == 0) {
        return true;
    }
    /* RCO shorthand: L<digits>_<role> */
    if (k[0] == 'L' && isdigit((unsigned char)k[1])) {
        const char *p = k + 1;
        if (*p == '0' && isdigit((unsigned char)p[1])) return false;
        while (isdigit((unsigned char)*p)) p++;
        if (*p != '_') return false;
        return valid_linear_role_key(p + 1);
    }
    /* Full GGUF tensor name: blk.<digits>.<suffix> */
    if (strncmp(k, "blk.", 4) == 0 && isdigit((unsigned char)k[4])) {
        const char *p = k + 4;
        if (*p == '0' && isdigit((unsigned char)p[1])) return false;
        while (isdigit((unsigned char)*p)) p++;
        if (*p != '.' || p[1] == '\0') return false;
        return true;
    }
    return false;
}

static const RecipeKV *recipe_find_kv(const RecipeKV *arr, size_t n, const char *key) {
    for (size_t i = 0; i < n; i++) {
        if (strcmp(arr[i].key, key) == 0) return &arr[i];
    }
    return NULL;
}

TriPiQuantRecipe *tripi_quant_recipe_parse(const char *json_str, size_t len,
                                           char *err, size_t err_cap) {
    if (!json_str || len == 0) {
        set_err(err, err_cap, "empty recipe JSON");
        return NULL;
    }
    char jerr[256] = {0};
    TriPiJson *root = tripi_json_parse_ex(json_str, len, TRIPI_JSON_PARSE_STRICT, jerr, sizeof(jerr));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        set_err(err, err_cap, "invalid recipe JSON: %s", jerr[0] ? jerr : "expected object");
        tripi_json_free(root);
        return NULL;
    }

    TriPiQuantRecipe *r = (TriPiQuantRecipe *)calloc(1, sizeof(*r));
    if (!r) {
        tripi_json_free(root);
        set_err(err, err_cap, "OOM allocating recipe");
        return NULL;
    }

    for (size_t i = 0; i < root->v.obj.len; i++) {
        const char *k = root->v.obj.keys[i];
        const TriPiJson *v = root->v.obj.vals[i];
        if (!k || !v) continue;

        if (strcmp(k, "name") == 0) {
            if (v->type != TRIPI_JSON_STRING || !v->v.str.s) {
                set_err(err, err_cap, "recipe 'name' must be a string");
                goto fail;
            }
            snprintf(r->name, sizeof(r->name), "%s", v->v.str.s);
        } else if (strcmp(k, "description") == 0) {
            if (v->type != TRIPI_JSON_STRING || !v->v.str.s) {
                set_err(err, err_cap, "recipe 'description' must be a string");
                goto fail;
            }
            snprintf(r->description, sizeof(r->description), "%s", v->v.str.s);
        } else if (strcmp(k, "default") == 0) {
            if (!recipe_parse_qtype_strict(v, &r->default_type)) {
                set_err(err, err_cap, "recipe 'default' has invalid quant type");
                goto fail;
            }
            r->has_default = true;
        } else if (strcmp(k, "embd") == 0 || strcmp(k, "token_embd") == 0) {
            if (r->has_embd) {
                set_err(err, err_cap, "recipe specifies both 'embd' and 'token_embd'");
                goto fail;
            }
            if (!recipe_parse_qtype_strict(v, &r->embd_type)) {
                set_err(err, err_cap, "recipe '%s' has invalid quant type", k);
                goto fail;
            }
            r->has_embd = true;
        } else if (strcmp(k, "head") == 0 || strcmp(k, "output") == 0) {
            if (r->has_head) {
                set_err(err, err_cap, "recipe specifies both 'head' and 'output'");
                goto fail;
            }
            if (!recipe_parse_qtype_strict(v, &r->head_type)) {
                set_err(err, err_cap, "recipe '%s' has invalid quant type", k);
                goto fail;
            }
            r->has_head = true;
        } else if (strcmp(k, "by_linear") == 0) {
            if (v->type != TRIPI_JSON_OBJECT) {
                set_err(err, err_cap, "recipe 'by_linear' must be a JSON object");
                goto fail;
            }
            if (v->v.obj.len > 0) {
                r->by_linear = (RecipeKV *)calloc(v->v.obj.len, sizeof(RecipeKV));
                if (!r->by_linear) { set_err(err, err_cap, "OOM"); goto fail; }
                for (size_t j = 0; j < v->v.obj.len; j++) {
                    const char *lk = v->v.obj.keys[j];
                    const TriPiJson *lv = v->v.obj.vals[j];
                    if (!valid_linear_role_key(lk)) {
                        set_err(err, err_cap, "recipe 'by_linear' has unknown linear role '%s'",
                                lk ? lk : "");
                        goto fail;
                    }
                    TriPiHfQuantType lqt = TRIPI_HF_QUANT_AUTO;
                    if (!recipe_parse_qtype_strict(lv, &lqt)) {
                        set_err(err, err_cap, "recipe by_linear['%s'] has invalid quant type", lk);
                        goto fail;
                    }
                    snprintf(r->by_linear[r->n_by_linear].key,
                             sizeof(r->by_linear[r->n_by_linear].key), "%s", lk);
                    r->by_linear[r->n_by_linear].qtype = lqt;
                    r->n_by_linear++;
                }
            }
        } else if (strcmp(k, "overrides") == 0) {
            if (v->type != TRIPI_JSON_OBJECT) {
                set_err(err, err_cap, "recipe 'overrides' must be a JSON object");
                goto fail;
            }
            if (v->v.obj.len > 0) {
                r->overrides = (RecipeKV *)calloc(v->v.obj.len, sizeof(RecipeKV));
                if (!r->overrides) { set_err(err, err_cap, "OOM"); goto fail; }
                for (size_t j = 0; j < v->v.obj.len; j++) {
                    const char *ok = v->v.obj.keys[j];
                    const TriPiJson *ov = v->v.obj.vals[j];
                    if (!valid_override_key(ok)) {
                        set_err(err, err_cap, "recipe 'overrides' has invalid key '%s'",
                                ok ? ok : "");
                        goto fail;
                    }
                    TriPiHfQuantType oqt = TRIPI_HF_QUANT_AUTO;
                    if (!recipe_parse_qtype_strict(ov, &oqt)) {
                        set_err(err, err_cap, "recipe overrides['%s'] has invalid quant type", ok);
                        goto fail;
                    }
                    snprintf(r->overrides[r->n_overrides].key,
                             sizeof(r->overrides[r->n_overrides].key), "%s", ok);
                    r->overrides[r->n_overrides].qtype = oqt;
                    r->n_overrides++;
                }
            }
        } else {
            set_err(err, err_cap, "recipe has unknown top-level key '%s'", k);
            goto fail;
        }
    }

    tripi_json_free(root);
    return r;

fail:
    tripi_json_free(root);
    tripi_quant_recipe_free(r);
    return NULL;
}

TriPiQuantRecipe *tripi_quant_recipe_load(const char *path, char *err, size_t err_cap) {
    uint8_t *raw = NULL;
    size_t len = 0;
    if (read_file_bounded(path, HF_MAX_RECIPE_BYTES, &raw, &len, err, err_cap) != 0) {
        return NULL;
    }
    TriPiQuantRecipe *r = tripi_quant_recipe_parse((const char *)raw, len, err, err_cap);
    free(raw);
    return r;
}

void tripi_quant_recipe_free(TriPiQuantRecipe *r) {
    if (!r) return;
    free(r->by_linear);
    free(r->overrides);
    free(r);
}

const char *tripi_quant_recipe_name(const TriPiQuantRecipe *r) {
    return (r && r->name[0]) ? r->name : "";
}

bool tripi_quant_recipe_has_default(const TriPiQuantRecipe *r) {
    return r ? r->has_default : false;
}

TriPiHfQuantType tripi_quant_recipe_default(const TriPiQuantRecipe *r) {
    return (r && r->has_default) ? r->default_type : TRIPI_HF_QUANT_AUTO;
}

static bool parse_gguf_layer_role(const char *gguf_name, int *out_layer,
                                  const char **out_role_spec, const char **out_role_alt,
                                  const char **out_role_group) {
    *out_layer      = -1;
    *out_role_spec  = NULL;
    *out_role_alt   = NULL;
    *out_role_group = NULL;
    if (!gguf_name || strncmp(gguf_name, "blk.", 4) != 0) return false;
    const char *p = gguf_name + 4;
    if (!isdigit((unsigned char)*p)) return false;
    int l = 0;
    while (isdigit((unsigned char)*p)) {
        if (l > 100000) return false;
        l = l * 10 + (*p - '0');
        p++;
    }
    if (*p != '.') return false;
    const char *suf = p + 1;
    *out_layer = l;

    if (strcmp(suf, "attn_q.weight") == 0) {
        *out_role_spec = "q"; *out_role_group = "qkv"; return true;
    }
    if (strcmp(suf, "attn_k.weight") == 0) {
        *out_role_spec = "k"; *out_role_group = "qkv"; return true;
    }
    if (strcmp(suf, "attn_v.weight") == 0) {
        *out_role_spec = "v"; *out_role_group = "qkv"; return true;
    }
    if (strcmp(suf, "attn_output.weight") == 0) {
        *out_role_spec = "o"; return true;
    }
    if (strcmp(suf, "ffn_gate.weight") == 0) {
        *out_role_spec = "gate"; *out_role_group = "gu"; return true;
    }
    if (strcmp(suf, "ffn_up.weight") == 0) {
        *out_role_spec = "up"; *out_role_group = "gu"; return true;
    }
    if (strcmp(suf, "ffn_down.weight") == 0) {
        *out_role_spec = "down"; *out_role_alt = "dn"; return true;
    }
    return false;
}

int tripi_quant_recipe_resolve(const TriPiQuantRecipe *r,
                               const char *gguf_name,
                               uint32_t ndims,
                               bool is_tied_embd,
                               TriPiHfQuantType fallback,
                               TriPiHfQuantType *out_type,
                               char *err, size_t err_cap) {
    if (!gguf_name || !out_type) {
        set_err(err, err_cap, "invalid arguments to recipe resolve");
        return -1;
    }

    /* 1D tensors (norms/biases): never block-quantized; check exact override only */
    if (ndims <= 1) {
        if (r) {
            const RecipeKV *ov = recipe_find_kv(r->overrides, r->n_overrides, gguf_name);
            if (ov) {
                if (quant_type_is_quantized(ov->qtype)) {
                    set_err(err, err_cap,
                            "recipe cannot block-quantize 1D tensor '%s' to %s",
                            gguf_name, tripi_hf_quant_type_name(ov->qtype));
                    return -1;
                }
                *out_type = ov->qtype;
                return 0;
            }
        }
        /* For quantized targets keep 1D norms in F32 for numerical fidelity */
        if (quant_type_is_quantized(fallback) || (r && r->has_default && quant_type_is_quantized(r->default_type))) {
            *out_type = TRIPI_HF_QUANT_F32;
        } else {
            *out_type = fallback;
        }
        return 0;
    }

    if (r) {
        /* 1. Exact GGUF tensor name override */
        const RecipeKV *ov = recipe_find_kv(r->overrides, r->n_overrides, gguf_name);
        if (ov) { *out_type = ov->qtype; return 0; }

        /* 2. Special global weights */
        if (strcmp(gguf_name, "token_embd.weight") == 0) {
            if (r->has_embd) { *out_type = r->embd_type; return 0; }
            if (is_tied_embd && r->has_head) { *out_type = r->head_type; return 0; }
            if (r->has_default) { *out_type = r->default_type; return 0; }
            *out_type = fallback;
            return 0;
        }
        if (strcmp(gguf_name, "output.weight") == 0) {
            if (r->has_head) { *out_type = r->head_type; return 0; }
            if (r->has_default) { *out_type = r->default_type; return 0; }
            *out_type = fallback;
            return 0;
        }

        /* 3. Layer shorthand override (L<l>_<spec> > L<l>_<alt> > L<l>_<group>) */
        int layer = -1;
        const char *spec = NULL, *alt = NULL, *grp = NULL;
        if (parse_gguf_layer_role(gguf_name, &layer, &spec, &alt, &grp)) {
            char skey[64];
            if (spec) {
                snprintf(skey, sizeof(skey), "L%d_%s", layer, spec);
                ov = recipe_find_kv(r->overrides, r->n_overrides, skey);
                if (ov) { *out_type = ov->qtype; return 0; }
            }
            if (alt) {
                snprintf(skey, sizeof(skey), "L%d_%s", layer, alt);
                ov = recipe_find_kv(r->overrides, r->n_overrides, skey);
                if (ov) { *out_type = ov->qtype; return 0; }
            }
            if (grp) {
                snprintf(skey, sizeof(skey), "L%d_%s", layer, grp);
                ov = recipe_find_kv(r->overrides, r->n_overrides, skey);
                if (ov) { *out_type = ov->qtype; return 0; }
            }

            /* 4. by_linear role (specific > alt > group) */
            if (spec) {
                ov = recipe_find_kv(r->by_linear, r->n_by_linear, spec);
                if (ov) { *out_type = ov->qtype; return 0; }
            }
            if (alt) {
                ov = recipe_find_kv(r->by_linear, r->n_by_linear, alt);
                if (ov) { *out_type = ov->qtype; return 0; }
            }
            if (grp) {
                ov = recipe_find_kv(r->by_linear, r->n_by_linear, grp);
                if (ov) { *out_type = ov->qtype; return 0; }
            }
        }

        /* 5. Recipe default */
        if (r->has_default) {
            *out_type = r->default_type;
            return 0;
        }
    }

    *out_type = fallback;
    return 0;
}

/* ============================================================================
 * Importance Matrix (imatrix) Loader: JSON or Binary (TPIM / llama.cpp .dat)
 * ============================================================================ */

typedef struct {
    char    *name;
    uint32_t len;
    float   *values;
} ImatrixEntry;

struct TriPiImatrix {
    ImatrixEntry *entries;
    uint32_t      n_entries;
    uint32_t      cap_entries;
};

static int imatrix_push(TriPiImatrix *im, const char *name, float *vals, uint32_t len,
                        char *err, size_t err_cap) {
    if (!name || !name[0] || !vals || len == 0) {
        set_err(err, err_cap, "invalid imatrix entry");
        return -1;
    }
    for (uint32_t i = 0; i < im->n_entries; i++) {
        if (strcmp(im->entries[i].name, name) == 0) {
            set_err(err, err_cap, "duplicate imatrix tensor entry '%s'", name);
            return -1;
        }
    }
    if (im->n_entries == im->cap_entries) {
        uint32_t ncap = im->cap_entries ? (im->cap_entries * 2u) : 64u;
        ImatrixEntry *ne = (ImatrixEntry *)realloc(im->entries, (size_t)ncap * sizeof(ImatrixEntry));
        if (!ne) {
            set_err(err, err_cap, "OOM growing imatrix table");
            return -1;
        }
        im->entries = ne;
        im->cap_entries = ncap;
    }
    char *dup = strdup(name);
    if (!dup) {
        set_err(err, err_cap, "OOM duplicating imatrix tensor name");
        return -1;
    }
    im->entries[im->n_entries].name   = dup;
    im->entries[im->n_entries].len    = len;
    im->entries[im->n_entries].values = vals;
    im->n_entries++;
    return 0;
}

static int parse_imatrix_json_array(const TriPiJson *arr, double ncall_div,
                                    float **out_vals, uint32_t *out_len,
                                    char *err, size_t err_cap, const char *tname) {
    if (!arr || arr->type != TRIPI_JSON_ARRAY || arr->v.arr.len == 0 ||
        arr->v.arr.len > 131072u) {
        set_err(err, err_cap, "imatrix tensor '%s' must have a non-empty array (<=131072)", tname);
        return -1;
    }
    uint32_t n = (uint32_t)arr->v.arr.len;
    float *vals = (float *)malloc((size_t)n * sizeof(float));
    if (!vals) {
        set_err(err, err_cap, "OOM allocating imatrix values for '%s'", tname);
        return -1;
    }
    double scale = (ncall_div > 0.0) ? (1.0 / ncall_div) : 1.0;
    for (uint32_t i = 0; i < n; i++) {
        double dv = 0.0;
        if (!tripi_json_as_f64_finite(arr->v.arr.items[i], &dv) || dv < 0.0) {
            free(vals);
            set_err(err, err_cap, "imatrix tensor '%s'[%u] must be a finite non-negative number",
                    tname, i);
            return -1;
        }
        double scaled = dv * scale;
        if (!isfinite(scaled) || scaled > (double)FLT_MAX) {
            free(vals);
            set_err(err, err_cap, "imatrix tensor '%s'[%u] overflows float32", tname, i);
            return -1;
        }
        vals[i] = (float)scaled;
    }
    *out_vals = vals;
    *out_len  = n;
    return 0;
}

static TriPiImatrix *load_imatrix_json(const uint8_t *raw, size_t len, char *err, size_t err_cap) {
    char jerr[256] = {0};
    TriPiJson *root = tripi_json_parse_ex((const char *)raw, len, TRIPI_JSON_PARSE_STRICT,
                                          jerr, sizeof(jerr));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        set_err(err, err_cap, "invalid imatrix JSON: %s", jerr[0] ? jerr : "expected object");
        tripi_json_free(root);
        return NULL;
    }

    TriPiImatrix *im = (TriPiImatrix *)calloc(1, sizeof(*im));
    if (!im) {
        tripi_json_free(root);
        set_err(err, err_cap, "OOM allocating imatrix");
        return NULL;
    }

    double global_ncall = 0.0;
    const TriPiJson *j_ncall = tripi_json_get(root, "ncall");
    if (j_ncall) {
        int64_t nc = 0;
        if (!tripi_json_as_i64_exact(j_ncall, &nc) || nc < 0) {
            set_err(err, err_cap, "imatrix 'ncall' must be a non-negative integer");
            goto fail;
        }
        global_ncall = (double)nc;
    }

    const TriPiJson *tensors = tripi_json_get(root, "tensors");
    if (tensors) {
        if (tensors->type != TRIPI_JSON_OBJECT) {
            set_err(err, err_cap, "imatrix 'tensors' must be a JSON object");
            goto fail;
        }
    } else {
        tensors = root;
    }

    for (size_t i = 0; i < tensors->v.obj.len; i++) {
        const char *k = tensors->v.obj.keys[i];
        const TriPiJson *v = tensors->v.obj.vals[i];
        if (!k || !v) continue;
        if (tensors == root &&
            (strcmp(k, "version") == 0 || strcmp(k, "ncall") == 0 || strcmp(k, "dataset") == 0)) {
            continue;
        }
        const TriPiJson *arr = NULL;
        double ncall = global_ncall;
        if (v->type == TRIPI_JSON_ARRAY) {
            arr = v;
        } else if (v->type == TRIPI_JSON_OBJECT) {
            arr = tripi_json_get(v, "values");
            const TriPiJson *enc = tripi_json_get(v, "ncall");
            if (enc) {
                int64_t nc = 0;
                if (!tripi_json_as_i64_exact(enc, &nc) || nc < 0) {
                    set_err(err, err_cap, "imatrix tensor '%s' has invalid ncall", k);
                    goto fail;
                }
                ncall = (double)nc;
            }
        } else {
            set_err(err, err_cap, "imatrix entry '%s' must be an array or {values, ncall} object", k);
            goto fail;
        }
        float *vals = NULL;
        uint32_t vlen = 0;
        if (parse_imatrix_json_array(arr, ncall, &vals, &vlen, err, err_cap, k) != 0) {
            goto fail;
        }
        if (imatrix_push(im, k, vals, vlen, err, err_cap) != 0) {
            free(vals);
            goto fail;
        }
    }

    if (im->n_entries == 0) {
        set_err(err, err_cap, "imatrix JSON contains zero tensor entries");
        goto fail;
    }
    tripi_json_free(root);
    return im;

fail:
    tripi_json_free(root);
    tripi_imatrix_free(im);
    return NULL;
}

static bool bin_read_exact(const uint8_t *raw, size_t len, size_t *off, void *dst, size_t n) {
    if (*off > len || n > len - *off) return false;
    memcpy(dst, raw + *off, n);
    *off += n;
    return true;
}

static TriPiImatrix *load_imatrix_binary(const uint8_t *raw, size_t len, char *err, size_t err_cap) {
    size_t off = 0;
    uint32_t n_entries = 0;
    bool is_tpim = false;

    if (len >= 12 && memcmp(raw, "TPIM", 4) == 0) {
        is_tpim = true;
        off = 4;
        uint32_t ver = 0;
        if (!bin_read_exact(raw, len, &off, &ver, 4) || ver != 1u) {
            set_err(err, err_cap, "unsupported TPIM binary imatrix version %u", ver);
            return NULL;
        }
        if (!bin_read_exact(raw, len, &off, &n_entries, 4)) {
            set_err(err, err_cap, "truncated TPIM binary imatrix header");
            return NULL;
        }
    } else {
        int32_t ne_i = 0;
        if (!bin_read_exact(raw, len, &off, &ne_i, 4) || ne_i <= 0) {
            set_err(err, err_cap, "invalid binary imatrix entry count (%d)", ne_i);
            return NULL;
        }
        n_entries = (uint32_t)ne_i;
    }

    if (n_entries == 0 || n_entries > 65536u) {
        set_err(err, err_cap, "binary imatrix entry count out of range (%u)", n_entries);
        return NULL;
    }

    TriPiImatrix *im = (TriPiImatrix *)calloc(1, sizeof(*im));
    if (!im) {
        set_err(err, err_cap, "OOM allocating imatrix");
        return NULL;
    }

    for (uint32_t i = 0; i < n_entries; i++) {
        int32_t name_len_i = 0;
        if (!bin_read_exact(raw, len, &off, &name_len_i, 4) ||
            name_len_i <= 0 || name_len_i > 512) {
            set_err(err, err_cap, "invalid binary imatrix tensor name length (%d) at entry %u",
                    name_len_i, i);
            goto fail;
        }
        char name[513];
        if (!bin_read_exact(raw, len, &off, name, (size_t)name_len_i)) {
            set_err(err, err_cap, "truncated binary imatrix tensor name at entry %u", i);
            goto fail;
        }
        name[name_len_i] = '\0';
        for (int32_t c = 0; c < name_len_i; c++) {
            if (name[c] == '\0') {
                set_err(err, err_cap, "embedded NUL in binary imatrix tensor name");
                goto fail;
            }
        }

        int32_t ncall_i = 0, nval_i = 0;
        if (!bin_read_exact(raw, len, &off, &ncall_i, 4) ||
            !bin_read_exact(raw, len, &off, &nval_i, 4)) {
            set_err(err, err_cap, "truncated binary imatrix entry header for '%s'", name);
            goto fail;
        }
        if (ncall_i < 0 || nval_i <= 0 || nval_i > 131072) {
            set_err(err, err_cap, "invalid binary imatrix ncall=%d or nval=%d for '%s'",
                    ncall_i, nval_i, name);
            goto fail;
        }
        size_t fbytes = (size_t)nval_i * sizeof(float);
        float *vals = (float *)malloc(fbytes);
        if (!vals) {
            set_err(err, err_cap, "OOM reading binary imatrix '%s'", name);
            goto fail;
        }
        if (!bin_read_exact(raw, len, &off, vals, fbytes)) {
            free(vals);
            set_err(err, err_cap, "truncated binary imatrix values for '%s'", name);
            goto fail;
        }
        double scale = (ncall_i > 0) ? (1.0 / (double)ncall_i) : 1.0;
        for (int32_t k = 0; k < nval_i; k++) {
            if (!isfinite(vals[k]) || vals[k] < 0.0f) {
                free(vals);
                set_err(err, err_cap, "invalid non-finite/negative binary imatrix value in '%s'[%d]",
                        name, k);
                goto fail;
            }
            vals[k] = (float)((double)vals[k] * scale);
        }
        if (imatrix_push(im, name, vals, (uint32_t)nval_i, err, err_cap) != 0) {
            free(vals);
            goto fail;
        }
    }

    /* Validate clean EOF or optional llama.cpp legacy trailing dataset metadata */
    if (is_tpim) {
        if (off != len) {
            set_err(err, err_cap, "unexpected trailing bytes (%zu) in TPIM binary imatrix",
                    len - off);
            goto fail;
        }
    } else if (off < len) {
        int32_t last_call = 0, ds_len = 0;
        if (!bin_read_exact(raw, len, &off, &last_call, 4) ||
            !bin_read_exact(raw, len, &off, &ds_len, 4) ||
            ds_len < 0 || (size_t)ds_len != (len - off)) {
            set_err(err, err_cap, "corrupt trailing metadata in binary imatrix");
            goto fail;
        }
    }

    return im;

fail:
    tripi_imatrix_free(im);
    return NULL;
}

TriPiImatrix *tripi_imatrix_load(const char *path, char *err, size_t err_cap) {
    uint8_t *raw = NULL;
    size_t len = 0;
    if (read_file_bounded(path, HF_MAX_IMATRIX_BYTES, &raw, &len, err, err_cap) != 0) {
        return NULL;
    }
    if (len == 0) {
        free(raw);
        set_err(err, err_cap, "empty imatrix file '%s'", path);
        return NULL;
    }
    size_t p = 0;
    while (p < len && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\r' || raw[p] == '\n')) p++;
    TriPiImatrix *im = NULL;
    if (p < len && raw[p] == '{') {
        im = load_imatrix_json(raw, len, err, err_cap);
    } else {
        im = load_imatrix_binary(raw, len, err, err_cap);
    }
    free(raw);
    return im;
}

void tripi_imatrix_free(TriPiImatrix *im) {
    if (!im) return;
    for (uint32_t i = 0; i < im->n_entries; i++) {
        free(im->entries[i].name);
        free(im->entries[i].values);
    }
    free(im->entries);
    free(im);
}

uint32_t tripi_imatrix_count(const TriPiImatrix *im) {
    return im ? im->n_entries : 0u;
}

const float *tripi_imatrix_find(const TriPiImatrix *im, const char *name, uint32_t *out_len) {
    if (out_len) *out_len = 0;
    if (!im || !name || !name[0]) return NULL;
    for (uint32_t i = 0; i < im->n_entries; i++) {
        if (strcmp(im->entries[i].name, name) == 0) {
            if (out_len) *out_len = im->entries[i].len;
            return im->entries[i].values;
        }
    }
    return NULL;
}

/* ============================================================================
 * Shared HuggingFace SafeTensors Directory Validator & Load-Plan (TriPiHfModel)
 * ============================================================================ */

struct TriPiHfModel {
    char                 dir_path[1024];
    TriPiHfConfig        cfg;
    TriPiHfTokenizerMeta tok;

    char               **shard_names;
    TriPiSafetensors   **shards;
    uint32_t             n_shards;

    TriPiHfTensorEntry  *tensors;
    uint32_t             n_tensors;
    uint64_t             total_src_bytes;
};

static void hf_tok_meta_free(TriPiHfTokenizerMeta *tok) {
    if (!tok) return;
    if (tok->tokens) {
        for (uint32_t i = 0; i < tok->vocab_size; i++) free(tok->tokens[i]);
        free(tok->tokens);
    }
    free(tok->token_types);
    free(tok->scores);
    if (tok->merges) {
        for (uint32_t i = 0; i < tok->n_merges; i++) free(tok->merges[i]);
        free(tok->merges);
    }
    free(tok->chat_template);
    memset(tok, 0, sizeof(*tok));
}

void tripi_hf_close(TriPiHfModel *m) {
    if (!m) return;
    hf_tok_meta_free(&m->tok);
    for (uint32_t i = 0; i < m->n_shards; i++) {
        if (m->shards) tripi_st_close(m->shards[i]);
        if (m->shard_names) free(m->shard_names[i]);
    }
    free(m->shards);
    free(m->shard_names);
    free(m->tensors);
    free(m);
}

static int json_req_u32_range(const TriPiJson *obj, const char *key,
                              uint32_t lo, uint32_t hi, uint32_t *out,
                              char *err, size_t err_cap) {
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v) {
        set_err(err, err_cap, "config.json missing required integer '%s'", key);
        return -1;
    }
    int64_t iv = 0;
    if (!tripi_json_as_i64_exact(v, &iv) || iv < (int64_t)lo || iv > (int64_t)hi) {
        set_err(err, err_cap, "config.json invalid '%s' (expected exact int in [%u, %u])",
                key, lo, hi);
        return -1;
    }
    *out = (uint32_t)iv;
    return 0;
}

static int json_opt_u32_range(const TriPiJson *obj, const char *key,
                              uint32_t lo, uint32_t hi, uint32_t def, uint32_t *out,
                              char *err, size_t err_cap) {
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v || v->type == TRIPI_JSON_NULL) {
        *out = def;
        return 0;
    }
    int64_t iv = 0;
    if (!tripi_json_as_i64_exact(v, &iv) || iv < (int64_t)lo || iv > (int64_t)hi) {
        set_err(err, err_cap, "config.json invalid '%s' (expected exact int in [%u, %u])",
                key, lo, hi);
        return -1;
    }
    *out = (uint32_t)iv;
    return 0;
}

static int json_opt_pos_f32(const TriPiJson *obj, const char *key, float def, float *out,
                            char *err, size_t err_cap) {
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v || v->type == TRIPI_JSON_NULL) {
        *out = def;
        return 0;
    }
    double dv = 0.0;
    if (!tripi_json_as_f64_finite(v, &dv) || dv <= 0.0 || dv > (double)FLT_MAX) {
        set_err(err, err_cap, "config.json invalid positive float '%s'", key);
        return -1;
    }
    *out = (float)dv;
    return 0;
}

static int parse_opt_token_id_field(const TriPiJson *v, uint32_t vocab_size,
                                    int32_t *out_primary, int32_t *out_secondary,
                                    const char *field_name, char *err, size_t err_cap) {
    if (!v || v->type == TRIPI_JSON_NULL) return 0;
    if (v->type == TRIPI_JSON_NUMBER) {
        int64_t id = 0;
        if (!tripi_json_as_i64_exact(v, &id) || id < 0 || (uint64_t)id >= vocab_size) {
            set_err(err, err_cap, "config.json invalid token id in '%s'", field_name);
            return -1;
        }
        *out_primary = (int32_t)id;
        return 0;
    }
    if (v->type == TRIPI_JSON_ARRAY && v->v.arr.len > 0) {
        for (size_t i = 0; i < v->v.arr.len; i++) {
            int64_t id = 0;
            if (!tripi_json_as_i64_exact(v->v.arr.items[i], &id) ||
                id < 0 || (uint64_t)id >= vocab_size) {
                set_err(err, err_cap, "config.json invalid token id in array '%s'[%zu]",
                        field_name, i);
                return -1;
            }
            if (i == 0) *out_primary = (int32_t)id;
            else if (i == 1 && out_secondary) *out_secondary = (int32_t)id;
        }
        return 0;
    }
    set_err(err, err_cap, "config.json invalid type for '%s'", field_name);
    return -1;
}

static int hf_parse_config(const char *hf_dir, TriPiHfConfig *cfg, char *err, size_t err_cap) {
    char path[1536];
    if (!safe_join_path(path, sizeof(path), hf_dir, "config.json")) {
        set_err(err, err_cap, "config.json path too long");
        return -1;
    }
    TriPiJson *root = parse_json_file_strict(path, HF_MAX_CONFIG_BYTES, err, err_cap);
    if (!root) return -1;
    if (root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        set_err(err, err_cap, "config.json root must be a JSON object");
        return -1;
    }

    memset(cfg, 0, sizeof(*cfg));
    cfg->bos_token_id = -1;
    cfg->eos_token_id = -1;
    cfg->eot_token_id = -1;
    cfg->pad_token_id = -1;
    cfg->unk_token_id = -1;

    /* Strictly forbid trust_remote_code hooks (auto_map) and pre-quantized HF configs */
    const TriPiJson *auto_map = tripi_json_get(root, "auto_map");
    if (auto_map && auto_map->type != TRIPI_JSON_NULL) {
        set_err(err, err_cap,
                "config.json contains 'auto_map' (trust_remote_code is strictly forbidden)");
        goto fail;
    }
    const TriPiJson *qcfg = tripi_json_get(root, "quantization_config");
    if (qcfg && qcfg->type != TRIPI_JSON_NULL) {
        set_err(err, err_cap,
                "config.json contains 'quantization_config' (pre-quantized HF weights unsupported)");
        goto fail;
    }

    /* Architectures (strictly whitelisted dense causal LMs) */
    const TriPiJson *archs = tripi_json_get(root, "architectures");
    if (!archs || archs->type != TRIPI_JSON_ARRAY || archs->v.arr.len == 0 ||
        !archs->v.arr.items[0] || archs->v.arr.items[0]->type != TRIPI_JSON_STRING ||
        !archs->v.arr.items[0]->v.str.s) {
        set_err(err, err_cap, "config.json missing valid 'architectures' string array");
        goto fail;
    }
    const char *hf_arch = archs->v.arr.items[0]->v.str.s;
    if (strcmp(hf_arch, "Qwen3ForCausalLM") == 0) {
        cfg->arch = TRIPI_HF_ARCH_QWEN3;
        snprintf(cfg->gguf_arch, sizeof(cfg->gguf_arch), "qwen3");
    } else if (strcmp(hf_arch, "LlamaForCausalLM") == 0) {
        cfg->arch = TRIPI_HF_ARCH_LLAMA;
        snprintf(cfg->gguf_arch, sizeof(cfg->gguf_arch), "llama");
    } else if (strcmp(hf_arch, "Qwen2ForCausalLM") == 0) {
        cfg->arch = TRIPI_HF_ARCH_QWEN2;
        snprintf(cfg->gguf_arch, sizeof(cfg->gguf_arch), "qwen2");
    } else {
        set_err(err, err_cap,
                "unsupported HF architecture '%s' (supported: Qwen3ForCausalLM, LlamaForCausalLM, Qwen2ForCausalLM)",
                hf_arch);
        goto fail;
    }
    snprintf(cfg->hf_arch_name, sizeof(cfg->hf_arch_name), "%s", hf_arch);

    /* Optional model_type cross-check */
    const TriPiJson *j_mt = tripi_json_get(root, "model_type");
    if (j_mt && j_mt->type != TRIPI_JSON_NULL) {
        if (j_mt->type != TRIPI_JSON_STRING || !j_mt->v.str.s ||
            strcmp(j_mt->v.str.s, cfg->gguf_arch) != 0) {
            set_err(err, err_cap, "config.json model_type '%s' disagrees with architecture '%s'",
                    (j_mt->type == TRIPI_JSON_STRING && j_mt->v.str.s) ? j_mt->v.str.s : "(non-string)",
                    hf_arch);
            goto fail;
        }
    }

    /* Reject MoE / attention-bias / sliding-window / RoPE-scaling / non-SiLU */
    static const char *const k_moe_keys[4] = {
        "num_local_experts", "num_experts", "n_routed_experts", "num_experts_per_tok"
    };
    for (int i = 0; i < 4; i++) {
        const TriPiJson *mv = tripi_json_get(root, k_moe_keys[i]);
        if (mv && mv->type != TRIPI_JSON_NULL) {
            int64_t iv = 0;
            if (!tripi_json_as_i64_exact(mv, &iv) || iv > 0) {
                set_err(err, err_cap, "MoE field '%s' is not supported by dense HF converter",
                        k_moe_keys[i]);
                goto fail;
            }
        }
    }

    const TriPiJson *j_ab = tripi_json_get(root, "attention_bias");
    if (j_ab && j_ab->type != TRIPI_JSON_NULL) {
        if (j_ab->type != TRIPI_JSON_BOOL) {
            set_err(err, err_cap, "config.json 'attention_bias' must be a boolean");
            goto fail;
        }
        if (j_ab->v.b) {
            set_err(err, err_cap, "attention_bias=true is unsupported by TriPi dense GQA backend");
            goto fail;
        }
    }
    const TriPiJson *j_mb = tripi_json_get(root, "mlp_bias");
    if (j_mb && j_mb->type != TRIPI_JSON_NULL) {
        if (j_mb->type != TRIPI_JSON_BOOL || j_mb->v.b) {
            set_err(err, err_cap, "mlp_bias=true is unsupported by TriPi dense GQA backend");
            goto fail;
        }
    }
    const TriPiJson *j_usw = tripi_json_get(root, "use_sliding_window");
    if (j_usw && j_usw->type == TRIPI_JSON_BOOL && j_usw->v.b) {
        set_err(err, err_cap, "sliding-window attention is unsupported by TriPi dense GQA backend");
        goto fail;
    }
    const TriPiJson *j_sw = tripi_json_get(root, "sliding_window");
    if (j_sw && j_sw->type != TRIPI_JSON_NULL) {
        int64_t swv = 0;
        if (!tripi_json_as_i64_exact(j_sw, &swv) || swv > 0) {
            set_err(err, err_cap, "sliding_window is unsupported by TriPi dense GQA backend");
            goto fail;
        }
    }
    const TriPiJson *j_act = tripi_json_get(root, "hidden_act");
    if (j_act && j_act->type != TRIPI_JSON_NULL) {
        if (j_act->type != TRIPI_JSON_STRING || !j_act->v.str.s ||
            strcmp(j_act->v.str.s, "silu") != 0) {
            set_err(err, err_cap, "unsupported hidden_act (dense GQA requires 'silu')");
            goto fail;
        }
    }
    const TriPiJson *j_prf = tripi_json_get(root, "partial_rotary_factor");
    if (j_prf && j_prf->type != TRIPI_JSON_NULL) {
        double prf = 0.0;
        if (!tripi_json_as_f64_finite(j_prf, &prf) || fabs(prf - 1.0) > 1e-6) {
            set_err(err, err_cap, "partial RoPE (partial_rotary_factor != 1.0) is unsupported");
            goto fail;
        }
    }
    const TriPiJson *j_rs = tripi_json_get(root, "rope_scaling");
    if (j_rs && j_rs->type != TRIPI_JSON_NULL) {
        if (j_rs->type != TRIPI_JSON_OBJECT) {
            set_err(err, err_cap, "config.json 'rope_scaling' must be null or object");
            goto fail;
        }
        const char *rt = tripi_json_get_str(j_rs, "rope_type", NULL);
        if (!rt) rt = tripi_json_get_str(j_rs, "type", NULL);
        bool benign_type = (!rt || strcmp(rt, "default") == 0 || strcmp(rt, "none") == 0);
        const TriPiJson *j_fac = tripi_json_get(j_rs, "factor");
        bool benign_fac = true;
        if (j_fac && j_fac->type != TRIPI_JSON_NULL) {
            double fv = 0.0;
            benign_fac = tripi_json_as_f64_finite(j_fac, &fv) && fabs(fv - 1.0) <= 1e-6;
        }
        if (!benign_type || !benign_fac) {
            set_err(err, err_cap, "non-trivial rope_scaling is unsupported by TriPi dense GQA backend");
            goto fail;
        }
    }

    /* Core geometry */
    if (json_req_u32_range(root, "num_hidden_layers", 1u, HF_MAX_LAYERS,
                           &cfg->num_hidden_layers, err, err_cap) != 0) goto fail;
    if (json_req_u32_range(root, "hidden_size", 4u, HF_MAX_DIM,
                           &cfg->hidden_size, err, err_cap) != 0) goto fail;
    if ((cfg->hidden_size & 3u) != 0u) {
        set_err(err, err_cap, "config.json hidden_size=%u must be a multiple of 4", cfg->hidden_size);
        goto fail;
    }
    if (json_req_u32_range(root, "num_attention_heads", 1u, HF_MAX_HEADS,
                           &cfg->num_attention_heads, err, err_cap) != 0) goto fail;
    if (json_opt_u32_range(root, "num_key_value_heads", 1u, cfg->num_attention_heads,
                           cfg->num_attention_heads, &cfg->num_key_value_heads,
                           err, err_cap) != 0) goto fail;
    if ((cfg->num_attention_heads % cfg->num_key_value_heads) != 0u) {
        set_err(err, err_cap, "config.json num_attention_heads (%u) not divisible by num_key_value_heads (%u)",
                cfg->num_attention_heads, cfg->num_key_value_heads);
        goto fail;
    }

    const TriPiJson *j_hd = tripi_json_get(root, "head_dim");
    if (j_hd && j_hd->type != TRIPI_JSON_NULL) {
        if (json_req_u32_range(root, "head_dim", 8u, HF_MAX_DIM,
                               &cfg->head_dim, err, err_cap) != 0) goto fail;
    } else {
        if ((cfg->hidden_size % cfg->num_attention_heads) != 0u) {
            set_err(err, err_cap, "config.json missing head_dim and hidden_size (%u) not divisible by num_attention_heads (%u)",
                    cfg->hidden_size, cfg->num_attention_heads);
            goto fail;
        }
        cfg->head_dim = cfg->hidden_size / cfg->num_attention_heads;
    }
    if (cfg->head_dim < 8u || (cfg->head_dim & 7u) != 0u ||
        (uint64_t)cfg->num_attention_heads * (uint64_t)cfg->head_dim > HF_MAX_DIM) {
        set_err(err, err_cap, "config.json invalid head_dim=%u for num_attention_heads=%u (must be multiple of 8)",
                cfg->head_dim, cfg->num_attention_heads);
        goto fail;
    }

    if (json_req_u32_range(root, "intermediate_size", 1u, HF_MAX_DIM,
                           &cfg->intermediate_size, err, err_cap) != 0) goto fail;
    if (json_req_u32_range(root, "vocab_size", 1u, HF_MAX_VOCAB,
                           &cfg->vocab_size, err, err_cap) != 0) goto fail;
    if (json_opt_u32_range(root, "max_position_embeddings", 1u, HF_MAX_CTX, 4096u,
                           &cfg->max_position_embeddings, err, err_cap) != 0) goto fail;

    float def_eps   = (cfg->arch == TRIPI_HF_ARCH_LLAMA) ? 1e-5f : 1e-6f;
    float def_theta = (cfg->arch == TRIPI_HF_ARCH_LLAMA) ? 10000.0f : 1000000.0f;
    if (json_opt_pos_f32(root, "rms_norm_eps", def_eps, &cfg->rms_norm_eps, err, err_cap) != 0) {
        goto fail;
    }
    if (tripi_json_get(root, "rope_theta") != NULL) {
        if (json_opt_pos_f32(root, "rope_theta", def_theta, &cfg->rope_theta, err, err_cap) != 0) {
            goto fail;
        }
    } else {
        const TriPiJson *rp = tripi_json_get(root, "rope_parameters");
        if (rp && rp->type == TRIPI_JSON_OBJECT && tripi_json_get(rp, "rope_theta") != NULL) {
            if (json_opt_pos_f32(rp, "rope_theta", def_theta, &cfg->rope_theta, err, err_cap) != 0) {
                goto fail;
            }
        } else {
            cfg->rope_theta = def_theta;
        }
    }

    const TriPiJson *j_tie = tripi_json_get(root, "tie_word_embeddings");
    if (j_tie && j_tie->type != TRIPI_JSON_NULL) {
        if (j_tie->type != TRIPI_JSON_BOOL) {
            set_err(err, err_cap, "config.json 'tie_word_embeddings' must be a boolean");
            goto fail;
        }
        cfg->tie_word_embeddings = j_tie->v.b;
    }

    if (parse_opt_token_id_field(tripi_json_get(root, "bos_token_id"), cfg->vocab_size,
                                 &cfg->bos_token_id, NULL, "bos_token_id", err, err_cap) != 0) goto fail;
    if (parse_opt_token_id_field(tripi_json_get(root, "eos_token_id"), cfg->vocab_size,
                                 &cfg->eos_token_id, &cfg->eot_token_id, "eos_token_id",
                                 err, err_cap) != 0) goto fail;
    if (parse_opt_token_id_field(tripi_json_get(root, "pad_token_id"), cfg->vocab_size,
                                 &cfg->pad_token_id, NULL, "pad_token_id", err, err_cap) != 0) goto fail;
    if (parse_opt_token_id_field(tripi_json_get(root, "unk_token_id"), cfg->vocab_size,
                                 &cfg->unk_token_id, NULL, "unk_token_id", err, err_cap) != 0) goto fail;

    tripi_json_free(root);
    return 0;

fail:
    tripi_json_free(root);
    return -1;
}

static bool is_hex_byte_tok_str(const char *s) {
    if (!s || strlen(s) != 6) return false;
    if (s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return false;
    return isxdigit((unsigned char)s[3]) && isxdigit((unsigned char)s[4]);
}

static int32_t find_tok_str_id(const TriPiHfTokenizerMeta *tok, const char *s) {
    if (!tok || !s || !s[0]) return -1;
    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        if (tok->tokens[i] && strcmp(tok->tokens[i], s) == 0) return (int32_t)i;
    }
    return -1;
}

static const char *extract_tok_cfg_str(const TriPiJson *obj, const char *key) {
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v || v->type == TRIPI_JSON_NULL) return NULL;
    if (v->type == TRIPI_JSON_STRING && v->v.str.s && v->v.str.s[0]) return v->v.str.s;
    if (v->type == TRIPI_JSON_OBJECT) {
        const char *c = tripi_json_get_str(v, "content", NULL);
        if (c && c[0]) return c;
    }
    return NULL;
}

static int hf_parse_tokenizer(const char *hf_dir, const TriPiHfConfig *cfg,
                              TriPiHfTokenizerMeta *tok, char *err, size_t err_cap) {
    memset(tok, 0, sizeof(*tok));
    tok->bos_id = cfg->bos_token_id;
    tok->eos_id = cfg->eos_token_id;
    tok->eot_id = cfg->eot_token_id;
    tok->pad_id = cfg->pad_token_id;
    tok->unk_id = cfg->unk_token_id;

    char tok_path[1536];
    if (!safe_join_path(tok_path, sizeof(tok_path), hf_dir, "tokenizer.json")) {
        set_err(err, err_cap, "tokenizer.json path too long");
        return -1;
    }
    TriPiJson *root = parse_json_file_strict(tok_path, HF_MAX_TOKENIZER_BYTES, err, err_cap);
    if (!root) return -1;
    if (root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        set_err(err, err_cap, "tokenizer.json root must be a JSON object");
        return -1;
    }

    const TriPiJson *model = tripi_json_get(root, "model");
    if (!model || model->type != TRIPI_JSON_OBJECT) {
        set_err(err, err_cap, "tokenizer.json missing 'model' object");
        goto fail;
    }
    const char *mtype = tripi_json_get_str(model, "type", "");
    bool is_bpe = (strcmp(mtype, "BPE") == 0);
    bool is_uni = (strcmp(mtype, "Unigram") == 0);
    if (!is_bpe && !is_uni) {
        set_err(err, err_cap, "unsupported tokenizer.json model.type '%s' (expected BPE or Unigram)",
                mtype);
        goto fail;
    }

    snprintf(tok->ggml_model, sizeof(tok->ggml_model), "%s", is_bpe ? "gpt2" : "llama");
    if (is_bpe) {
        if (cfg->arch == TRIPI_HF_ARCH_QWEN3 || cfg->arch == TRIPI_HF_ARCH_QWEN2) {
            snprintf(tok->ggml_pre, sizeof(tok->ggml_pre), "qwen2");
        } else {
            snprintf(tok->ggml_pre, sizeof(tok->ggml_pre), "llama-bpe");
        }
    }

    /* Check Metaspace pre_tokenizer for add_space_prefix */
    const TriPiJson *pre = tripi_json_get(root, "pre_tokenizer");
    if (pre && pre->type == TRIPI_JSON_OBJECT) {
        const char *pt = tripi_json_get_str(pre, "type", "");
        if (strcmp(pt, "Metaspace") == 0) {
            tok->has_add_space_prefix = true;
            tok->add_space_prefix = tripi_json_get_bool(pre, "add_prefix_space", true);
        }
    }

    /* Pass 1: determine max token ID across model.vocab and added_tokens */
    const TriPiJson *jvocab = tripi_json_get(model, "vocab");
    int64_t max_id = -1;
    if (is_bpe) {
        if (!jvocab || jvocab->type != TRIPI_JSON_OBJECT || jvocab->v.obj.len == 0) {
            set_err(err, err_cap, "tokenizer.json BPE model.vocab must be a non-empty object");
            goto fail;
        }
        for (size_t i = 0; i < jvocab->v.obj.len; i++) {
            int64_t id = -1;
            if (!tripi_json_as_i64_exact(jvocab->v.obj.vals[i], &id) ||
                id < 0 || (uint64_t)id >= cfg->vocab_size) {
                set_err(err, err_cap, "tokenizer.json BPE vocab ID out of range [0, %u)",
                        cfg->vocab_size);
                goto fail;
            }
            if (id > max_id) max_id = id;
        }
    } else {
        if (!jvocab || jvocab->type != TRIPI_JSON_ARRAY || jvocab->v.arr.len == 0 ||
            jvocab->v.arr.len > cfg->vocab_size) {
            set_err(err, err_cap, "tokenizer.json Unigram model.vocab invalid or exceeds vocab_size");
            goto fail;
        }
        max_id = (int64_t)jvocab->v.arr.len - 1;
    }

    const TriPiJson *added = tripi_json_get(root, "added_tokens");
    if (added && added->type != TRIPI_JSON_NULL) {
        if (added->type != TRIPI_JSON_ARRAY) {
            set_err(err, err_cap, "tokenizer.json 'added_tokens' must be an array");
            goto fail;
        }
        for (size_t i = 0; i < added->v.arr.len; i++) {
            const TriPiJson *it = added->v.arr.items[i];
            if (!it || it->type != TRIPI_JSON_OBJECT) {
                set_err(err, err_cap, "tokenizer.json added_tokens[%zu] must be an object", i);
                goto fail;
            }
            int64_t id = -1;
            if (!tripi_json_as_i64_exact(tripi_json_get(it, "id"), &id) ||
                id < 0 || (uint64_t)id >= cfg->vocab_size) {
                set_err(err, err_cap, "tokenizer.json added_tokens[%zu].id out of range [0, %u)",
                        i, cfg->vocab_size);
                goto fail;
            }
            const TriPiJson *jc = tripi_json_get(it, "content");
            if (!jc || jc->type != TRIPI_JSON_STRING || !jc->v.str.s) {
                set_err(err, err_cap, "tokenizer.json added_tokens[%zu] missing string 'content'", i);
                goto fail;
            }
            if (id > max_id) max_id = id;
        }
    }

    if (max_id < 0 || (uint64_t)(max_id + 1) > cfg->vocab_size) {
        set_err(err, err_cap, "tokenizer.json empty or exceeds config vocab_size");
        goto fail;
    }

    uint32_t V = (uint32_t)(max_id + 1);
    tok->vocab_size  = V;
    tok->tokens      = (char **)calloc(V, sizeof(char *));
    tok->token_types = (int32_t *)calloc(V, sizeof(int32_t));
    if (is_uni) tok->scores = (float *)calloc(V, sizeof(float));
    if (!tok->tokens || !tok->token_types || (is_uni && !tok->scores)) {
        set_err(err, err_cap, "OOM allocating tokenizer vocab (%u entries)", V);
        goto fail;
    }
    for (uint32_t i = 0; i < V; i++) tok->token_types[i] = 5; /* unused until populated */

    /* Pass 2: populate model.vocab */
    if (is_bpe) {
        for (size_t i = 0; i < jvocab->v.obj.len; i++) {
            const char *tstr = jvocab->v.obj.keys[i];
            int64_t id = 0;
            (void)tripi_json_as_i64_exact(jvocab->v.obj.vals[i], &id);
            if (tok->tokens[id] != NULL) {
                set_err(err, err_cap, "tokenizer.json duplicate vocab ID %lld", (long long)id);
                goto fail;
            }
            tok->tokens[id] = strdup(tstr ? tstr : "");
            if (!tok->tokens[id]) { set_err(err, err_cap, "OOM"); goto fail; }
            tok->token_types[id] = is_hex_byte_tok_str(tok->tokens[id]) ? 6 : 1;
        }
    } else {
        for (size_t i = 0; i < jvocab->v.arr.len; i++) {
            const TriPiJson *pair = jvocab->v.arr.items[i];
            if (!pair || pair->type != TRIPI_JSON_ARRAY || pair->v.arr.len != 2 ||
                pair->v.arr.items[0]->type != TRIPI_JSON_STRING ||
                !pair->v.arr.items[0]->v.str.s) {
                set_err(err, err_cap, "tokenizer.json malformed Unigram vocab[%zu]", i);
                goto fail;
            }
            double sc = 0.0;
            if (!tripi_json_as_f64_finite(pair->v.arr.items[1], &sc)) {
                set_err(err, err_cap, "tokenizer.json non-finite score at Unigram vocab[%zu]", i);
                goto fail;
            }
            tok->tokens[i] = strdup(pair->v.arr.items[0]->v.str.s);
            if (!tok->tokens[i]) { set_err(err, err_cap, "OOM"); goto fail; }
            tok->scores[i] = (float)sc;
            tok->token_types[i] = is_hex_byte_tok_str(tok->tokens[i]) ? 6 : 1;
        }
        const TriPiJson *j_unk = tripi_json_get(model, "unk_id");
        if (j_unk && j_unk->type != TRIPI_JSON_NULL) {
            int64_t uid = 0;
            if (tripi_json_as_i64_exact(j_unk, &uid) && uid >= 0 && uid < (int64_t)V &&
                tok->unk_id < 0) {
                tok->unk_id = (int32_t)uid;
            }
        }
    }

    /* Overlay added_tokens */
    if (added && added->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < added->v.arr.len; i++) {
            const TriPiJson *it = added->v.arr.items[i];
            int64_t id = 0;
            (void)tripi_json_as_i64_exact(tripi_json_get(it, "id"), &id);
            const char *content = tripi_json_get_str(it, "content", "");
            bool is_sp = tripi_json_get_bool(it, "special", false);
            if (tok->tokens[id] != NULL) {
                if (strcmp(tok->tokens[id], content) != 0) {
                    set_err(err, err_cap,
                            "tokenizer.json added_tokens[%zu] conflicts with vocab[%lld]",
                            i, (long long)id);
                    goto fail;
                }
            } else {
                tok->tokens[id] = strdup(content);
                if (!tok->tokens[id]) { set_err(err, err_cap, "OOM"); goto fail; }
            }
            tok->token_types[id] = is_sp ? 3 : 4;
        }
    }

    /* Fill any sparse gaps with empty string */
    for (uint32_t i = 0; i < V; i++) {
        if (!tok->tokens[i]) {
            tok->tokens[i] = strdup("");
            if (!tok->tokens[i]) { set_err(err, err_cap, "OOM"); goto fail; }
        }
    }

    /* BPE merges (support both "a b" string form and ["a", "b"] array form) */
    if (is_bpe) {
        const TriPiJson *jmerges = tripi_json_get(model, "merges");
        if (jmerges && jmerges->type != TRIPI_JSON_NULL) {
            if (jmerges->type != TRIPI_JSON_ARRAY) {
                set_err(err, err_cap, "tokenizer.json BPE model.merges must be an array");
                goto fail;
            }
            if (jmerges->v.arr.len > 0) {
                tok->merges = (char **)calloc(jmerges->v.arr.len, sizeof(char *));
                if (!tok->merges) { set_err(err, err_cap, "OOM"); goto fail; }
                for (size_t i = 0; i < jmerges->v.arr.len; i++) {
                    const TriPiJson *mi = jmerges->v.arr.items[i];
                    if (mi && mi->type == TRIPI_JSON_STRING && mi->v.str.s && mi->v.str.len > 0) {
                        const char *sp = strchr(mi->v.str.s, ' ');
                        if (!sp || sp == mi->v.str.s || sp[1] == '\0' || strchr(sp + 1, ' ') != NULL) {
                            set_err(err, err_cap, "tokenizer.json malformed BPE merge[%zu]", i);
                            goto fail;
                        }
                        tok->merges[tok->n_merges] = strdup(mi->v.str.s);
                        if (!tok->merges[tok->n_merges]) { set_err(err, err_cap, "OOM"); goto fail; }
                        tok->n_merges++;
                    } else if (mi && mi->type == TRIPI_JSON_ARRAY && mi->v.arr.len == 2 &&
                               mi->v.arr.items[0]->type == TRIPI_JSON_STRING &&
                               mi->v.arr.items[1]->type == TRIPI_JSON_STRING &&
                               mi->v.arr.items[0]->v.str.len > 0 &&
                               mi->v.arr.items[1]->v.str.len > 0) {
                        size_t la = mi->v.arr.items[0]->v.str.len;
                        size_t lb = mi->v.arr.items[1]->v.str.len;
                        char *joined = (char *)malloc(la + 1u + lb + 1u);
                        if (!joined) { set_err(err, err_cap, "OOM"); goto fail; }
                        memcpy(joined, mi->v.arr.items[0]->v.str.s, la);
                        joined[la] = ' ';
                        memcpy(joined + la + 1u, mi->v.arr.items[1]->v.str.s, lb);
                        joined[la + 1u + lb] = '\0';
                        tok->merges[tok->n_merges++] = joined;
                    } else {
                        set_err(err, err_cap, "tokenizer.json invalid merge entry at index %zu", i);
                        goto fail;
                    }
                }
            }
        }
    }

    tripi_json_free(root);
    root = NULL;

    /* Optional tokenizer_config.json (strictly validated if present) */
    char tcfg_path[1536];
    if (safe_join_path(tcfg_path, sizeof(tcfg_path), hf_dir, "tokenizer_config.json") &&
        is_reg_file(tcfg_path)) {
        TriPiJson *tcfg = parse_json_file_strict(tcfg_path, HF_MAX_CONFIG_BYTES, err, err_cap);
        if (!tcfg) goto fail;
        if (tcfg->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(tcfg);
            set_err(err, err_cap, "tokenizer_config.json root must be a JSON object");
            goto fail;
        }

        const char *bos_s = extract_tok_cfg_str(tcfg, "bos_token");
        const char *eos_s = extract_tok_cfg_str(tcfg, "eos_token");
        const char *pad_s = extract_tok_cfg_str(tcfg, "pad_token");
        const char *unk_s = extract_tok_cfg_str(tcfg, "unk_token");

        if (tok->bos_id < 0 && bos_s) tok->bos_id = find_tok_str_id(tok, bos_s);
        if (tok->eos_id < 0 && eos_s) tok->eos_id = find_tok_str_id(tok, eos_s);
        if (tok->pad_id < 0 && pad_s) tok->pad_id = find_tok_str_id(tok, pad_s);
        if (tok->unk_id < 0 && unk_s) tok->unk_id = find_tok_str_id(tok, unk_s);

        const TriPiJson *j_abos = tripi_json_get(tcfg, "add_bos_token");
        if (j_abos && j_abos->type == TRIPI_JSON_BOOL) {
            tok->has_add_bos = true;
            tok->add_bos = j_abos->v.b;
        }
        const TriPiJson *j_aeos = tripi_json_get(tcfg, "add_eos_token");
        if (j_aeos && j_aeos->type == TRIPI_JSON_BOOL) {
            tok->has_add_eos = true;
            tok->add_eos = j_aeos->v.b;
        }
        const TriPiJson *j_ct = tripi_json_get(tcfg, "chat_template");
        if (j_ct && j_ct->type == TRIPI_JSON_STRING && j_ct->v.str.s && j_ct->v.str.len > 0) {
            tok->chat_template = strdup(j_ct->v.str.s);
            if (!tok->chat_template) {
                tripi_json_free(tcfg);
                set_err(err, err_cap, "OOM duplicating chat_template");
                goto fail;
            }
        }
        tripi_json_free(tcfg);
    }

    if (!tok->has_add_bos) {
        tok->has_add_bos = true;
        tok->add_bos = (cfg->arch == TRIPI_HF_ARCH_LLAMA && tok->bos_id >= 0);
    }
    return 0;

fail:
    tripi_json_free(root);
    hf_tok_meta_free(tok);
    return -1;
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int map_hf_tensor_spec(const TriPiHfConfig *cfg, const char *hf_name,
                              TriPiHfTensorEntry *ent, char *err, size_t err_cap) {
    memset(ent, 0, sizeof(*ent));
    ent->layer_idx = -1;
    snprintf(ent->hf_name, sizeof(ent->hf_name), "%s", hf_name);

    uint64_t H      = cfg->hidden_size;
    uint64_t V      = cfg->vocab_size;
    uint64_t FF     = cfg->intermediate_size;
    uint64_t HD     = cfg->head_dim;
    uint64_t q_dim  = (uint64_t)cfg->num_attention_heads * HD;
    uint64_t kv_dim = (uint64_t)cfg->num_key_value_heads * HD;

    if (strcmp(hf_name, "model.embed_tokens.weight") == 0) {
        snprintf(ent->gguf_name, sizeof(ent->gguf_name), "token_embd.weight");
        ent->role = TRIPI_HF_ROLE_EMBD;
        ent->ndims = 2;
        ent->hf_dims[0] = V;   ent->hf_dims[1] = H;
        ent->gguf_dims[0] = H; ent->gguf_dims[1] = V;
        return 0;
    }
    if (strcmp(hf_name, "model.norm.weight") == 0) {
        snprintf(ent->gguf_name, sizeof(ent->gguf_name), "output_norm.weight");
        ent->role = TRIPI_HF_ROLE_OUT_NORM;
        ent->ndims = 1;
        ent->hf_dims[0] = H;
        ent->gguf_dims[0] = H;
        return 0;
    }
    if (strcmp(hf_name, "lm_head.weight") == 0) {
        snprintf(ent->gguf_name, sizeof(ent->gguf_name), "output.weight");
        ent->role = TRIPI_HF_ROLE_OUTPUT;
        ent->ndims = 2;
        ent->hf_dims[0] = V;   ent->hf_dims[1] = H;
        ent->gguf_dims[0] = H; ent->gguf_dims[1] = V;
        return 0;
    }

    if (strncmp(hf_name, "model.layers.", 13) == 0) {
        const char *p = hf_name + 13;
        if (!isdigit((unsigned char)*p)) goto unknown;
        if (*p == '0' && isdigit((unsigned char)p[1])) goto unknown;
        uint32_t l = 0;
        while (isdigit((unsigned char)*p)) {
            if (l > HF_MAX_LAYERS) goto unknown;
            l = l * 10u + (uint32_t)(*p - '0');
            p++;
        }
        if (*p != '.' || l >= cfg->num_hidden_layers) goto unknown;
        const char *suf = p + 1;
        ent->layer_idx = (int32_t)l;

        if (strcmp(suf, "input_layernorm.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.attn_norm.weight", l);
            ent->role = TRIPI_HF_ROLE_ATTN_NORM;
            ent->ndims = 1; ent->hf_dims[0] = H; ent->gguf_dims[0] = H;
            return 0;
        }
        if (strcmp(suf, "post_attention_layernorm.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.ffn_norm.weight", l);
            ent->role = TRIPI_HF_ROLE_FFN_NORM;
            ent->ndims = 1; ent->hf_dims[0] = H; ent->gguf_dims[0] = H;
            return 0;
        }
        if (strcmp(suf, "self_attn.q_norm.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.attn_q_norm.weight", l);
            ent->role = TRIPI_HF_ROLE_Q_NORM;
            ent->ndims = 1; ent->hf_dims[0] = HD; ent->gguf_dims[0] = HD;
            return 0;
        }
        if (strcmp(suf, "self_attn.k_norm.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.attn_k_norm.weight", l);
            ent->role = TRIPI_HF_ROLE_K_NORM;
            ent->ndims = 1; ent->hf_dims[0] = HD; ent->gguf_dims[0] = HD;
            return 0;
        }
        if (strcmp(suf, "self_attn.q_proj.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.attn_q.weight", l);
            ent->role = TRIPI_HF_ROLE_ATTN_Q;
            ent->ndims = 2;
            ent->hf_dims[0] = q_dim; ent->hf_dims[1] = H;
            ent->gguf_dims[0] = H;   ent->gguf_dims[1] = q_dim;
            if (cfg->arch == TRIPI_HF_ARCH_LLAMA) {
                ent->permute_rope_norm = true;
                ent->rope_heads    = cfg->num_attention_heads;
                ent->rope_head_dim = cfg->head_dim;
            }
            return 0;
        }
        if (strcmp(suf, "self_attn.k_proj.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.attn_k.weight", l);
            ent->role = TRIPI_HF_ROLE_ATTN_K;
            ent->ndims = 2;
            ent->hf_dims[0] = kv_dim; ent->hf_dims[1] = H;
            ent->gguf_dims[0] = H;    ent->gguf_dims[1] = kv_dim;
            if (cfg->arch == TRIPI_HF_ARCH_LLAMA) {
                ent->permute_rope_norm = true;
                ent->rope_heads    = cfg->num_key_value_heads;
                ent->rope_head_dim = cfg->head_dim;
            }
            return 0;
        }
        if (strcmp(suf, "self_attn.v_proj.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.attn_v.weight", l);
            ent->role = TRIPI_HF_ROLE_ATTN_V;
            ent->ndims = 2;
            ent->hf_dims[0] = kv_dim; ent->hf_dims[1] = H;
            ent->gguf_dims[0] = H;    ent->gguf_dims[1] = kv_dim;
            return 0;
        }
        if (strcmp(suf, "self_attn.o_proj.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.attn_output.weight", l);
            ent->role = TRIPI_HF_ROLE_ATTN_O;
            ent->ndims = 2;
            ent->hf_dims[0] = H;      ent->hf_dims[1] = q_dim;
            ent->gguf_dims[0] = q_dim; ent->gguf_dims[1] = H;
            return 0;
        }
        if (strcmp(suf, "mlp.gate_proj.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.ffn_gate.weight", l);
            ent->role = TRIPI_HF_ROLE_FFN_GATE;
            ent->ndims = 2;
            ent->hf_dims[0] = FF; ent->hf_dims[1] = H;
            ent->gguf_dims[0] = H; ent->gguf_dims[1] = FF;
            return 0;
        }
        if (strcmp(suf, "mlp.up_proj.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.ffn_up.weight", l);
            ent->role = TRIPI_HF_ROLE_FFN_UP;
            ent->ndims = 2;
            ent->hf_dims[0] = FF; ent->hf_dims[1] = H;
            ent->gguf_dims[0] = H; ent->gguf_dims[1] = FF;
            return 0;
        }
        if (strcmp(suf, "mlp.down_proj.weight") == 0) {
            snprintf(ent->gguf_name, sizeof(ent->gguf_name), "blk.%u.ffn_down.weight", l);
            ent->role = TRIPI_HF_ROLE_FFN_DOWN;
            ent->ndims = 2;
            ent->hf_dims[0] = H;  ent->hf_dims[1] = FF;
            ent->gguf_dims[0] = FF; ent->gguf_dims[1] = H;
            return 0;
        }
    }

unknown:
    set_err(err, err_cap, "unknown/unmapped HF tensor '%s' for %s", hf_name, cfg->hf_arch_name);
    return -1;
}

static int role_sort_key(const TriPiHfTensorEntry *e) {
    if (e->role == TRIPI_HF_ROLE_EMBD) return 0;
    if (e->layer_idx >= 0) {
        int sub = 0;
        switch (e->role) {
            case TRIPI_HF_ROLE_ATTN_NORM: sub = 0;  break;
            case TRIPI_HF_ROLE_Q_NORM:    sub = 1;  break;
            case TRIPI_HF_ROLE_K_NORM:    sub = 2;  break;
            case TRIPI_HF_ROLE_ATTN_Q:    sub = 3;  break;
            case TRIPI_HF_ROLE_ATTN_K:    sub = 4;  break;
            case TRIPI_HF_ROLE_ATTN_V:    sub = 5;  break;
            case TRIPI_HF_ROLE_ATTN_O:    sub = 6;  break;
            case TRIPI_HF_ROLE_FFN_NORM:  sub = 7;  break;
            case TRIPI_HF_ROLE_FFN_GATE:  sub = 8;  break;
            case TRIPI_HF_ROLE_FFN_UP:    sub = 9;  break;
            case TRIPI_HF_ROLE_FFN_DOWN:  sub = 10; break;
            default:                      sub = 11; break;
        }
        return 100 + e->layer_idx * 16 + sub;
    }
    if (e->role == TRIPI_HF_ROLE_OUT_NORM) return 1000000;
    if (e->role == TRIPI_HF_ROLE_OUTPUT)   return 1000001;
    return 2000000;
}

static int cmp_hf_tensor_entry(const void *pa, const void *pb) {
    const TriPiHfTensorEntry *a = (const TriPiHfTensorEntry *)pa;
    const TriPiHfTensorEntry *b = (const TriPiHfTensorEntry *)pb;
    int ka = role_sort_key(a);
    int kb = role_sort_key(b);
    if (ka != kb) return (ka < kb) ? -1 : 1;
    return strcmp(a->gguf_name, b->gguf_name);
}

TriPiHfModel *tripi_hf_open(const char *hf_dir, char *err, size_t err_cap) {
    if (!hf_dir || !hf_dir[0] || !is_dir_path(hf_dir)) {
        set_err(err, err_cap, "HF model directory does not exist: '%s'", hf_dir ? hf_dir : "(null)");
        return NULL;
    }

    TriPiHfModel *m = (TriPiHfModel *)calloc(1, sizeof(*m));
    if (!m) {
        set_err(err, err_cap, "OOM allocating TriPiHfModel");
        return NULL;
    }
    snprintf(m->dir_path, sizeof(m->dir_path), "%s", hf_dir);

    if (hf_parse_config(hf_dir, &m->cfg, err, err_cap) != 0) goto fail;
    if (hf_parse_tokenizer(hf_dir, &m->cfg, &m->tok, err, err_cap) != 0) goto fail;

    /* Discover shards: model.safetensors.index.json OR single model.safetensors */
    char idx_path[1536];
    if (!safe_join_path(idx_path, sizeof(idx_path), hf_dir, "model.safetensors.index.json")) {
        set_err(err, err_cap, "index path too long");
        goto fail;
    }

    TriPiJson *idx_root = NULL;
    const TriPiJson *weight_map = NULL;
    if (is_reg_file(idx_path)) {
        idx_root = parse_json_file_strict(idx_path, HF_MAX_INDEX_BYTES, err, err_cap);
        if (!idx_root) goto fail;
        if (idx_root->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(idx_root);
            set_err(err, err_cap, "model.safetensors.index.json root must be an object");
            goto fail;
        }
        weight_map = tripi_json_get(idx_root, "weight_map");
        if (!weight_map || weight_map->type != TRIPI_JSON_OBJECT || weight_map->v.obj.len == 0) {
            tripi_json_free(idx_root);
            set_err(err, err_cap, "model.safetensors.index.json missing non-empty 'weight_map'");
            goto fail;
        }
        /* Collect unique validated shard filenames */
        char **snames = (char **)calloc(HF_MAX_SHARDS, sizeof(char *));
        if (!snames) { tripi_json_free(idx_root); set_err(err, err_cap, "OOM"); goto fail; }
        uint32_t ns = 0;
        for (size_t i = 0; i < weight_map->v.obj.len; i++) {
            const TriPiJson *sv = weight_map->v.obj.vals[i];
            if (!sv || sv->type != TRIPI_JSON_STRING || !sv->v.str.s ||
                !valid_shard_basename(sv->v.str.s)) {
                for (uint32_t k = 0; k < ns; k++) free(snames[k]);
                free(snames);
                tripi_json_free(idx_root);
                set_err(err, err_cap, "invalid shard filename in model.safetensors.index.json");
                goto fail;
            }
            bool seen = false;
            for (uint32_t k = 0; k < ns; k++) {
                if (strcmp(snames[k], sv->v.str.s) == 0) { seen = true; break; }
            }
            if (!seen) {
                if (ns >= HF_MAX_SHARDS) {
                    for (uint32_t k = 0; k < ns; k++) free(snames[k]);
                    free(snames);
                    tripi_json_free(idx_root);
                    set_err(err, err_cap, "too many shards in index.json (>%u)", HF_MAX_SHARDS);
                    goto fail;
                }
                snames[ns] = strdup(sv->v.str.s);
                if (!snames[ns]) {
                    for (uint32_t k = 0; k < ns; k++) free(snames[k]);
                    free(snames);
                    tripi_json_free(idx_root);
                    set_err(err, err_cap, "OOM");
                    goto fail;
                }
                ns++;
            }
        }
        qsort(snames, ns, sizeof(char *), cmp_str_ptr);
        m->shard_names = snames;
        m->n_shards    = ns;
    } else {
        char single_path[1536];
        if (!safe_join_path(single_path, sizeof(single_path), hf_dir, "model.safetensors") ||
            !is_reg_file(single_path)) {
            set_err(err, err_cap,
                    "HF directory missing both model.safetensors.index.json and model.safetensors");
            goto fail;
        }
        m->shard_names = (char **)calloc(1, sizeof(char *));
        if (!m->shard_names) { set_err(err, err_cap, "OOM"); goto fail; }
        m->shard_names[0] = strdup("model.safetensors");
        if (!m->shard_names[0]) { set_err(err, err_cap, "OOM"); goto fail; }
        m->n_shards = 1;
    }

    m->shards = (TriPiSafetensors **)calloc(m->n_shards, sizeof(TriPiSafetensors *));
    if (!m->shards) {
        tripi_json_free(idx_root);
        set_err(err, err_cap, "OOM allocating shard handles");
        goto fail;
    }

    uint64_t total_tensors = 0;
    for (uint32_t s = 0; s < m->n_shards; s++) {
        char spath[1536];
        if (!safe_join_path(spath, sizeof(spath), hf_dir, m->shard_names[s])) {
            tripi_json_free(idx_root);
            set_err(err, err_cap, "shard path too long");
            goto fail;
        }
        if (!is_reg_file(spath)) {
            tripi_json_free(idx_root);
            set_err(err, err_cap, "missing SafeTensors shard '%s'", m->shard_names[s]);
            goto fail;
        }
        char st_err[256] = {0};
        m->shards[s] = tripi_st_open(spath, st_err, sizeof(st_err));
        if (!m->shards[s]) {
            tripi_json_free(idx_root);
            set_err(err, err_cap, "failed to open SafeTensors shard '%s': %s",
                    m->shard_names[s], st_err[0] ? st_err : "corrupt shard");
            goto fail;
        }
        uint64_t nt = tripi_st_num_tensors(m->shards[s]);
        if (nt == 0 || nt > 65536ULL || total_tensors > 65536ULL - nt) {
            tripi_json_free(idx_root);
            set_err(err, err_cap, "invalid tensor count (%llu) in shard '%s'",
                    (unsigned long long)nt, m->shard_names[s]);
            goto fail;
        }
        total_tensors += nt;
    }

    /* If index.json exists, verify exact 1-to-1 match between weight_map and shard contents */
    if (weight_map) {
        if (weight_map->v.obj.len != (size_t)total_tensors) {
            tripi_json_free(idx_root);
            set_err(err, err_cap,
                    "weight_map entry count (%zu) != total tensors across shards (%llu)",
                    weight_map->v.obj.len, (unsigned long long)total_tensors);
            goto fail;
        }
        for (size_t i = 0; i < weight_map->v.obj.len; i++) {
            const char *tname = weight_map->v.obj.keys[i];
            const char *sname = weight_map->v.obj.vals[i]->v.str.s;
            int found_s = -1;
            for (uint32_t s = 0; s < m->n_shards; s++) {
                if (strcmp(m->shard_names[s], sname) == 0) { found_s = (int)s; break; }
            }
            if (found_s < 0 || !tripi_st_find(m->shards[found_s], tname)) {
                tripi_json_free(idx_root);
                set_err(err, err_cap, "tensor '%s' declared in index.json missing from shard '%s'",
                        tname ? tname : "", sname ? sname : "");
                goto fail;
            }
        }
        tripi_json_free(idx_root);
        idx_root = NULL;
    }

    /* Validate every tensor: mapping, dtype, shape, duplicates */
    m->tensors = (TriPiHfTensorEntry *)calloc((size_t)total_tensors, sizeof(TriPiHfTensorEntry));
    if (!m->tensors) {
        set_err(err, err_cap, "OOM allocating tensor plan (%llu entries)",
                (unsigned long long)total_tensors);
        goto fail;
    }

    uint32_t nl = m->cfg.num_hidden_layers;
    uint32_t *layer_mask = (uint32_t *)calloc(nl, sizeof(uint32_t));
    if (!layer_mask) { set_err(err, err_cap, "OOM"); goto fail; }
    bool saw_embd = false, saw_out_norm = false, saw_output = false;

    for (uint32_t s = 0; s < m->n_shards; s++) {
        uint64_t nt = tripi_st_num_tensors(m->shards[s]);
        for (uint64_t i = 0; i < nt; i++) {
            const TriPiStTensor *st = tripi_st_tensor_at(m->shards[s], i);
            if (!st || !st->name || !st->ptr) {
                free(layer_mask);
                set_err(err, err_cap, "corrupt tensor entry in shard '%s'", m->shard_names[s]);
                goto fail;
            }
            /* Only F32 / F16 / BF16 floating-point weights are valid */
            if (st->dtype != TRIPI_ST_F32 && st->dtype != TRIPI_ST_F16 &&
                st->dtype != TRIPI_ST_BF16) {
                free(layer_mask);
                set_err(err, err_cap, "unsupported dtype '%s' on HF tensor '%s' (expected F32/F16/BF16)",
                        tripi_hf_dtype_name(st->dtype), st->name);
                goto fail;
            }
            TriPiHfTensorEntry ent;
            if (map_hf_tensor_spec(&m->cfg, st->name, &ent, err, err_cap) != 0) {
                free(layer_mask);
                goto fail;
            }
            /* Check duplicate tensor across shards */
            for (uint32_t prev = 0; prev < m->n_tensors; prev++) {
                if (strcmp(m->tensors[prev].gguf_name, ent.gguf_name) == 0) {
                    free(layer_mask);
                    set_err(err, err_cap, "duplicate HF tensor '%s' across shards", st->name);
                    goto fail;
                }
            }
            /* Strict ndims & shape validation */
            if ((uint32_t)st->ndims != ent.ndims) {
                free(layer_mask);
                set_err(err, err_cap, "rank mismatch on '%s': got %dD, expected %uD",
                        st->name, st->ndims, ent.ndims);
                goto fail;
            }
            for (uint32_t d = 0; d < ent.ndims; d++) {
                if (st->dims[d] != ent.hf_dims[d]) {
                    free(layer_mask);
                    set_err(err, err_cap,
                            "shape mismatch on '%s' dim[%u]: got %llu, expected %llu",
                            st->name, d, (unsigned long long)st->dims[d],
                            (unsigned long long)ent.hf_dims[d]);
                    goto fail;
                }
            }
            ent.shard_idx  = (int32_t)s;
            ent.src_dtype  = st->dtype;
            ent.n_elems    = st->n_elems;
            ent.src_nbytes = st->nbytes;
            ent.st_tensor  = st;
            m->tensors[m->n_tensors++] = ent;
            if (!checked_add_u64(m->total_src_bytes, st->nbytes, &m->total_src_bytes)) {
                free(layer_mask);
                set_err(err, err_cap, "total tensor byte size overflow");
                goto fail;
            }

            if (ent.role == TRIPI_HF_ROLE_EMBD)     saw_embd = true;
            if (ent.role == TRIPI_HF_ROLE_OUT_NORM) saw_out_norm = true;
            if (ent.role == TRIPI_HF_ROLE_OUTPUT)   saw_output = true;
            if (ent.layer_idx >= 0) {
                layer_mask[ent.layer_idx] |= (1u << (unsigned)ent.role);
            }
        }
    }

    /* Completeness check: global + every layer */
    if (!saw_embd) {
        free(layer_mask);
        set_err(err, err_cap, "missing required HF tensor 'model.embed_tokens.weight'");
        goto fail;
    }
    if (!saw_out_norm) {
        free(layer_mask);
        set_err(err, err_cap, "missing required HF tensor 'model.norm.weight'");
        goto fail;
    }
    if (!saw_output && !m->cfg.tie_word_embeddings) {
        free(layer_mask);
        set_err(err, err_cap, "missing 'lm_head.weight' with tie_word_embeddings=false");
        goto fail;
    }
    m->cfg.has_output_weight = saw_output;

    const uint32_t req_layer_bits =
        (1u << (unsigned)TRIPI_HF_ROLE_ATTN_NORM) |
        (1u << (unsigned)TRIPI_HF_ROLE_FFN_NORM)  |
        (1u << (unsigned)TRIPI_HF_ROLE_ATTN_Q)    |
        (1u << (unsigned)TRIPI_HF_ROLE_ATTN_K)    |
        (1u << (unsigned)TRIPI_HF_ROLE_ATTN_V)    |
        (1u << (unsigned)TRIPI_HF_ROLE_ATTN_O)    |
        (1u << (unsigned)TRIPI_HF_ROLE_FFN_GATE)  |
        (1u << (unsigned)TRIPI_HF_ROLE_FFN_UP)    |
        (1u << (unsigned)TRIPI_HF_ROLE_FFN_DOWN);
    const uint32_t qk_bits =
        (1u << (unsigned)TRIPI_HF_ROLE_Q_NORM) |
        (1u << (unsigned)TRIPI_HF_ROLE_K_NORM);

    bool expect_qk = ((layer_mask[0] & qk_bits) != 0u);
    for (uint32_t l = 0; l < nl; l++) {
        if ((layer_mask[l] & req_layer_bits) != req_layer_bits) {
            free(layer_mask);
            set_err(err, err_cap, "layer %u is missing one or more required attention/MLP tensors", l);
            goto fail;
        }
        uint32_t qkm = layer_mask[l] & qk_bits;
        if (expect_qk ? (qkm != qk_bits) : (qkm != 0u)) {
            free(layer_mask);
            set_err(err, err_cap,
                    "inconsistent q_norm/k_norm presence at layer %u (must be paired across all layers or absent)",
                    l);
            goto fail;
        }
    }
    m->cfg.has_qk_norm = expect_qk;
    free(layer_mask);

    /* Canonical deterministic order */
    qsort(m->tensors, m->n_tensors, sizeof(TriPiHfTensorEntry), cmp_hf_tensor_entry);
    return m;

fail:
    tripi_hf_close(m);
    return NULL;
}

const TriPiHfConfig *tripi_hf_config(const TriPiHfModel *m) {
    return m ? &m->cfg : NULL;
}

const TriPiHfTokenizerMeta *tripi_hf_tokenizer(const TriPiHfModel *m) {
    return m ? &m->tok : NULL;
}

uint32_t tripi_hf_num_shards(const TriPiHfModel *m) {
    return m ? m->n_shards : 0u;
}

const char *tripi_hf_shard_name(const TriPiHfModel *m, uint32_t idx) {
    if (!m || idx >= m->n_shards) return NULL;
    return m->shard_names[idx];
}

uint32_t tripi_hf_num_tensors(const TriPiHfModel *m) {
    return m ? m->n_tensors : 0u;
}

const TriPiHfTensorEntry *tripi_hf_tensor_at(const TriPiHfModel *m, uint32_t idx) {
    if (!m || idx >= m->n_tensors) return NULL;
    return &m->tensors[idx];
}

const TriPiHfTensorEntry *tripi_hf_find_by_gguf(const TriPiHfModel *m, const char *gguf_name) {
    if (!m || !gguf_name) return NULL;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        if (strcmp(m->tensors[i].gguf_name, gguf_name) == 0) return &m->tensors[i];
    }
    return NULL;
}

const TriPiHfTensorEntry *tripi_hf_find_by_hf(const TriPiHfModel *m, const char *hf_name) {
    if (!m || !hf_name) return NULL;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        if (strcmp(m->tensors[i].hf_name, hf_name) == 0) return &m->tensors[i];
    }
    return NULL;
}

uint64_t tripi_hf_total_src_bytes(const TriPiHfModel *m) {
    return m ? m->total_src_bytes : 0ULL;
}

/* ============================================================================
 * Atomic Streaming GGUF v3 Writer (Header Buffer + Sequential Row Streaming)
 * ============================================================================ */

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} ByteBuf;

static void bb_free(ByteBuf *b) {
    if (!b) return;
    free(b->data);
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

static int bb_reserve(ByteBuf *b, size_t extra) {
    if (extra > SIZE_MAX - b->len) return -1;
    size_t need = b->len + extra;
    if (need <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : 4096u;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) { ncap = need; break; }
        ncap *= 2u;
    }
    uint8_t *nd = (uint8_t *)realloc(b->data, ncap);
    if (!nd) return -1;
    b->data = nd;
    b->cap  = ncap;
    return 0;
}

static int bb_append(ByteBuf *b, const void *src, size_t n) {
    if (n == 0) return 0;
    if (bb_reserve(b, n) != 0) return -1;
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static int bb_u8(ByteBuf *b, uint8_t v)   { return bb_append(b, &v, 1u); }
static int bb_u32(ByteBuf *b, uint32_t v) { return bb_append(b, &v, 4u); }
static int bb_i32(ByteBuf *b, int32_t v)  { return bb_append(b, &v, 4u); }
static int bb_f32(ByteBuf *b, float v)    { return bb_append(b, &v, 4u); }
static int bb_u64(ByteBuf *b, uint64_t v) { return bb_append(b, &v, 8u); }

static int bb_gguf_str(ByteBuf *b, const char *s) {
    size_t l = s ? strlen(s) : 0u;
    if (bb_u64(b, (uint64_t)l) != 0) return -1;
    return (l > 0) ? bb_append(b, s, l) : 0;
}

static int bb_kv_str(ByteBuf *b, uint64_t *n_kv, const char *k, const char *v) {
    if (bb_gguf_str(b, k) != 0 || bb_u32(b, TRIPI_GGUF_TYPE_STRING) != 0 ||
        bb_gguf_str(b, v) != 0) return -1;
    (*n_kv)++;
    return 0;
}

static int bb_kv_u32(ByteBuf *b, uint64_t *n_kv, const char *k, uint32_t v) {
    if (bb_gguf_str(b, k) != 0 || bb_u32(b, TRIPI_GGUF_TYPE_UINT32) != 0 ||
        bb_u32(b, v) != 0) return -1;
    (*n_kv)++;
    return 0;
}

static int bb_kv_f32(ByteBuf *b, uint64_t *n_kv, const char *k, float v) {
    if (bb_gguf_str(b, k) != 0 || bb_u32(b, TRIPI_GGUF_TYPE_FLOAT32) != 0 ||
        bb_f32(b, v) != 0) return -1;
    (*n_kv)++;
    return 0;
}

static int bb_kv_bool(ByteBuf *b, uint64_t *n_kv, const char *k, bool v) {
    if (bb_gguf_str(b, k) != 0 || bb_u32(b, TRIPI_GGUF_TYPE_BOOL) != 0 ||
        bb_u8(b, v ? 1u : 0u) != 0) return -1;
    (*n_kv)++;
    return 0;
}

static int bb_kv_str_arr(ByteBuf *b, uint64_t *n_kv, const char *k,
                         char *const *vals, uint32_t count) {
    if (bb_gguf_str(b, k) != 0 || bb_u32(b, TRIPI_GGUF_TYPE_ARRAY) != 0 ||
        bb_u32(b, TRIPI_GGUF_TYPE_STRING) != 0 || bb_u64(b, (uint64_t)count) != 0) return -1;
    for (uint32_t i = 0; i < count; i++) {
        if (bb_gguf_str(b, vals[i] ? vals[i] : "") != 0) return -1;
    }
    (*n_kv)++;
    return 0;
}

static int bb_kv_i32_arr(ByteBuf *b, uint64_t *n_kv, const char *k,
                         const int32_t *vals, uint32_t count) {
    if (bb_gguf_str(b, k) != 0 || bb_u32(b, TRIPI_GGUF_TYPE_ARRAY) != 0 ||
        bb_u32(b, TRIPI_GGUF_TYPE_INT32) != 0 || bb_u64(b, (uint64_t)count) != 0) return -1;
    for (uint32_t i = 0; i < count; i++) {
        if (bb_i32(b, vals[i]) != 0) return -1;
    }
    (*n_kv)++;
    return 0;
}

static int bb_kv_f32_arr(ByteBuf *b, uint64_t *n_kv, const char *k,
                         const float *vals, uint32_t count) {
    if (bb_gguf_str(b, k) != 0 || bb_u32(b, TRIPI_GGUF_TYPE_ARRAY) != 0 ||
        bb_u32(b, TRIPI_GGUF_TYPE_FLOAT32) != 0 || bb_u64(b, (uint64_t)count) != 0) return -1;
    for (uint32_t i = 0; i < count; i++) {
        if (bb_f32(b, vals[i]) != 0) return -1;
    }
    (*n_kv)++;
    return 0;
}

typedef struct {
    int      fd;
    char     out_path[1536];
    char     tmp_path[1600];
    uint64_t written;
    uint64_t max_bytes;
} AtomicStreamFile;

static unsigned long g_tmp_seq = 0;

static int asf_open(AtomicStreamFile *f, const char *out_path, uint64_t max_bytes,
                    char *err, size_t err_cap) {
    memset(f, 0, sizeof(*f));
    f->fd = -1;
    f->max_bytes = max_bytes;

    if (!out_path || !out_path[0]) {
        set_err(err, err_cap, "empty output GGUF path");
        return -1;
    }
    size_t plen = strlen(out_path);
    if (out_path[plen - 1] == '/' || plen >= sizeof(f->out_path)) {
        set_err(err, err_cap, "invalid output GGUF path '%s'", out_path);
        return -1;
    }
    snprintf(f->out_path, sizeof(f->out_path), "%s", out_path);

    /* Create exclusive sibling temporary file so partial writes never touch out_path */
    unsigned long pid = (unsigned long)getpid();
    for (int attempt = 0; attempt < 64; attempt++) {
        unsigned long seq = __sync_add_and_fetch(&g_tmp_seq, 1UL);
        int n = snprintf(f->tmp_path, sizeof(f->tmp_path), "%s.tmp.%lu.%lu",
                         out_path, pid, seq);
        if (n < 0 || (size_t)n >= sizeof(f->tmp_path)) {
            set_err(err, err_cap, "temporary output path too long");
            return -1;
        }
        int fd = open(f->tmp_path, O_CREAT | O_EXCL | O_WRONLY, 0644);
        if (fd >= 0) {
            f->fd = fd;
            return 0;
        }
        if (errno != EEXIST) {
            set_err(err, err_cap, "cannot create temp output '%s': %s",
                    f->tmp_path, strerror(errno));
            f->tmp_path[0] = '\0';
            return -1;
        }
    }
    set_err(err, err_cap, "failed to allocate unique temp output next to '%s'", out_path);
    f->tmp_path[0] = '\0';
    return -1;
}

static void asf_abort(AtomicStreamFile *f) {
    if (!f) return;
    if (f->fd >= 0) {
        (void)close(f->fd);
        f->fd = -1;
    }
    if (f->tmp_path[0]) {
        (void)unlink(f->tmp_path);
        f->tmp_path[0] = '\0';
    }
}

static int asf_write(AtomicStreamFile *f, const void *buf, size_t n,
                     char *err, size_t err_cap) {
    if (n == 0) return 0;
    if (f->max_bytes > 0 && (n > f->max_bytes || f->written > f->max_bytes - (uint64_t)n)) {
        set_err(err, err_cap,
                "output write exceeds max_output_bytes limit (%llu + %zu > %llu); aborting cleanly",
                (unsigned long long)f->written, n, (unsigned long long)f->max_bytes);
        return -1;
    }
    if (tripi_io_write_all_fd(f->fd, buf, n) != 0) {
        set_err(err, err_cap, "write failed on '%s': %s", f->tmp_path, strerror(errno));
        return -1;
    }
    f->written += (uint64_t)n;
    return 0;
}

static int asf_write_zeros(AtomicStreamFile *f, uint64_t n, char *err, size_t err_cap) {
    static const uint8_t k_zeros[64] = {0};
    while (n > 0) {
        size_t chunk = (n > sizeof(k_zeros)) ? sizeof(k_zeros) : (size_t)n;
        if (asf_write(f, k_zeros, chunk, err, err_cap) != 0) return -1;
        n -= (uint64_t)chunk;
    }
    return 0;
}

static int asf_commit(AtomicStreamFile *f, char *err, size_t err_cap) {
    if (fsync(f->fd) != 0) {
        int saved = errno;
        asf_abort(f);
        set_err(err, err_cap, "fsync failed on '%s': %s", f->out_path, strerror(saved));
        return -1;
    }
    if (close(f->fd) != 0) {
        int saved = errno;
        f->fd = -1;
        asf_abort(f);
        set_err(err, err_cap, "close failed on '%s': %s", f->out_path, strerror(saved));
        return -1;
    }
    f->fd = -1;
    if (rename(f->tmp_path, f->out_path) != 0) {
        int saved = errno;
        asf_abort(f);
        set_err(err, err_cap, "atomic rename failed for '%s': %s", f->out_path, strerror(saved));
        return -1;
    }
    f->tmp_path[0] = '\0';

    /* Best-effort parent directory fsync for crash durability */
    const char *slash = strrchr(f->out_path, '/');
    char dir[1536];
    if (slash && slash != f->out_path) {
        size_t dlen = (size_t)(slash - f->out_path);
        if (dlen < sizeof(dir)) {
            memcpy(dir, f->out_path, dlen);
            dir[dlen] = '\0';
            int dfd = open(dir, O_RDONLY | O_DIRECTORY);
            if (dfd >= 0) { (void)fsync(dfd); close(dfd); }
        }
    } else if (!slash) {
        int dfd = open(".", O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) { (void)fsync(dfd); close(dfd); }
    }
    return 0;
}

/* ============================================================================
 * Target Type Resolution & Row Conversion Helpers
 * ============================================================================ */

typedef struct {
    TriPiHfQuantType target_type;
    uint64_t         out_row_bytes;
    uint64_t         out_nbytes;
    uint64_t         rel_off;
    const float     *imp_weights; /* optional [K], validated length == K */
} PlannedTensorOut;

static bool recipe_has_explicit_override_for(const TriPiQuantRecipe *r, const char *gguf_name) {
    if (!r || !gguf_name) return false;
    if (recipe_find_kv(r->overrides, r->n_overrides, gguf_name) != NULL) return true;
    int layer = -1;
    const char *spec = NULL, *alt = NULL, *grp = NULL;
    if (parse_gguf_layer_role(gguf_name, &layer, &spec, &alt, &grp)) {
        char skey[64];
        if (spec) {
            snprintf(skey, sizeof(skey), "L%d_%s", layer, spec);
            if (recipe_find_kv(r->overrides, r->n_overrides, skey) != NULL) return true;
        }
        if (alt) {
            snprintf(skey, sizeof(skey), "L%d_%s", layer, alt);
            if (recipe_find_kv(r->overrides, r->n_overrides, skey) != NULL) return true;
        }
        if (grp) {
            snprintf(skey, sizeof(skey), "L%d_%s", layer, grp);
            if (recipe_find_kv(r->overrides, r->n_overrides, skey) != NULL) return true;
        }
    }
    return false;
}

static int resolve_tensor_target(const char *gguf_name,
                                 const char *hf_name_opt,
                                 uint32_t ndims,
                                 uint64_t K,
                                 uint64_t n_rows,
                                 TriPiHfQuantType native_type,
                                 bool is_tied_embd,
                                 const TriPiHfConvertOpts *opts,
                                 PlannedTensorOut *out,
                                 char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    TriPiHfQuantType fallback = (opts->out_type == TRIPI_HF_QUANT_AUTO)
                              ? native_type
                              : opts->out_type;

    TriPiHfQuantType qt = fallback;
    if (tripi_quant_recipe_resolve(opts->recipe, gguf_name, ndims, is_tied_embd,
                                   fallback, &qt, err, err_cap) != 0) {
        return -1;
    }

    /* Check block alignment for quantized formats */
    uint32_t be = 1, bb = 4;
    if (quant_type_geom(qt, &be, &bb) != 0) {
        set_err(err, err_cap, "unsupported target quant type %d for '%s'", (int)qt, gguf_name);
        return -1;
    }
    if ((K % (uint64_t)be) != 0ULL) {
        /* Explicit recipe override with incompatible K is a hard error;
         * default Q4_K on non-256-aligned K cleanly falls back to Q8_0 (if %32) or F16,
         * unless the user has no compatible alignment. */
        bool has_explicit_override = recipe_has_explicit_override_for(opts->recipe, gguf_name);
        if (has_explicit_override || qt != TRIPI_HF_QUANT_Q4_K) {
            set_err(err, err_cap,
                    "tensor '%s' row dimension K=%llu is not divisible by %s block size %u",
                    gguf_name, (unsigned long long)K, tripi_hf_quant_type_name(qt), be);
            return -1;
        }
        if ((K % 32ULL) == 0ULL) {
            qt = TRIPI_HF_QUANT_Q8_0;
            be = 32; bb = 34;
        } else {
            qt = TRIPI_HF_QUANT_F16;
            be = 1; bb = 2;
        }
    }

    uint64_t row_b = 0, tot_b = 0;
    if (!checked_mul_u64(K / (uint64_t)be, (uint64_t)bb, &row_b) ||
        !checked_mul_u64(row_b, n_rows, &tot_b)) {
        set_err(err, err_cap, "output byte-size overflow for tensor '%s'", gguf_name);
        return -1;
    }

    /* Resolve optional importance matrix entry & verify exact K length */
    if (opts->imatrix && quant_type_is_quantized(qt) && ndims >= 2) {
        uint32_t im_len = 0;
        const float *imp = tripi_imatrix_find(opts->imatrix, gguf_name, &im_len);
        if (!imp && hf_name_opt) {
            imp = tripi_imatrix_find(opts->imatrix, hf_name_opt, &im_len);
        }
        if (imp) {
            if ((uint64_t)im_len != K) {
                set_err(err, err_cap,
                        "imatrix length mismatch for '%s': imatrix has %u values, expected K=%llu",
                        gguf_name, im_len, (unsigned long long)K);
                return -1;
            }
            out->imp_weights = imp;
        }
    }

    out->target_type   = qt;
    out->out_row_bytes = row_b;
    out->out_nbytes    = tot_b;
    return 0;
}

static uint32_t infer_gguf_file_type(const TriPiHfConvertStats *st) {
    if (st->count_q4_k > 0) return (st->count_q8_0 > 0) ? 15u : 14u; /* MOSTLY_Q4_K_M / S */
    if (st->count_q8_0 > 0) return 7u;  /* MOSTLY_Q8_0 */
    if (st->count_bf16 > 0 && st->count_f16 == 0) return 32u; /* MOSTLY_BF16 */
    if (st->count_f16 > 0)  return 1u;  /* MOSTLY_F16 */
    return 0u; /* ALL_F32 */
}

static void record_type_stat(TriPiHfConvertStats *st, TriPiHfQuantType qt) {
    switch (qt) {
        case TRIPI_HF_QUANT_F32:  st->count_f32++;  break;
        case TRIPI_HF_QUANT_F16:  st->count_f16++;  break;
        case TRIPI_HF_QUANT_BF16: st->count_bf16++; break;
        case TRIPI_HF_QUANT_Q8_0: st->count_q8_0++; break;
        case TRIPI_HF_QUANT_Q4_K: st->count_q4_k++; break;
        default: break;
    }
}

static void decode_st_row_f32(const uint8_t *src, TriPiStDtype dt, uint32_t K, float *dst) {
    if (dt == TRIPI_ST_F32) {
        memcpy(dst, src, (size_t)K * sizeof(float));
    } else if (dt == TRIPI_ST_F16) {
        for (uint32_t i = 0; i < K; i++) {
            uint16_t h = 0;
            memcpy(&h, src + (size_t)i * 2u, 2u);
            dst[i] = tripi_st_fp16_to_f32_portable(h);
        }
    } else if (dt == TRIPI_ST_BF16) {
        for (uint32_t i = 0; i < K; i++) {
            uint16_t b = 0;
            memcpy(&b, src + (size_t)i * 2u, 2u);
            dst[i] = bf16_to_f32(b);
        }
    }
}

static int encode_f32_row(const float *src, uint32_t K, TriPiHfQuantType qt,
                          const float *imp_opt, uint8_t *dst) {
    switch (qt) {
        case TRIPI_HF_QUANT_F32:
            memcpy(dst, src, (size_t)K * sizeof(float));
            return 0;
        case TRIPI_HF_QUANT_F16:
            for (uint32_t i = 0; i < K; i++) {
                uint16_t h = tripi_st_f32_to_fp16_portable(src[i]);
                memcpy(dst + (size_t)i * 2u, &h, 2u);
            }
            return 0;
        case TRIPI_HF_QUANT_BF16:
            for (uint32_t i = 0; i < K; i++) {
                uint16_t b = f32_to_bf16_rne(src[i]);
                memcpy(dst + (size_t)i * 2u, &b, 2u);
            }
            return 0;
        case TRIPI_HF_QUANT_Q8_0:
            return tripi_hf_quant_row_q8_0(src, K, imp_opt, dst);
        case TRIPI_HF_QUANT_Q4_K:
            return tripi_hf_quant_row_q4_k(src, K, imp_opt, dst);
        default:
            return -1;
    }
}

/* ============================================================================
 * Public Estimate & Conversion APIs
 * ============================================================================ */

void tripi_hf_convert_opts_default(TriPiHfConvertOpts *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->out_type = TRIPI_HF_QUANT_AUTO;
}

int tripi_hf_plan_tensor_type(const TriPiHfModel *m,
                              uint32_t tensor_idx,
                              TriPiHfQuantType out_type,
                              const TriPiQuantRecipe *recipe,
                              TriPiHfQuantType *out_resolved,
                              char *err_buf, size_t err_cap) {
    if (!m || tensor_idx >= m->n_tensors || !out_resolved) {
        set_err(err_buf, err_cap, "invalid arguments to tripi_hf_plan_tensor_type");
        return -1;
    }
    TriPiHfConvertOpts opts;
    tripi_hf_convert_opts_default(&opts);
    opts.out_type = out_type;
    opts.recipe   = recipe;

    const TriPiHfTensorEntry *e = &m->tensors[tensor_idx];
    uint64_t K = e->gguf_dims[0];
    uint64_t R = (e->ndims >= 2) ? e->gguf_dims[1] : 1ULL;
    PlannedTensorOut po;
    if (resolve_tensor_target(e->gguf_name, e->hf_name, e->ndims, K, R,
                              st_dtype_to_quant(e->src_dtype),
                              !m->cfg.has_output_weight, &opts,
                              &po, err_buf, err_cap) != 0) {
        return -1;
    }
    *out_resolved = po.target_type;
    return 0;
}

uint64_t tripi_hf_estimate_gguf_bytes(const TriPiHfModel *m,
                                      TriPiHfQuantType out_type,
                                      const TriPiQuantRecipe *recipe) {
    if (!m) return 0ULL;
    TriPiHfConvertOpts opts;
    tripi_hf_convert_opts_default(&opts);
    opts.out_type = out_type;
    opts.recipe   = recipe;

    uint64_t data_bytes = 0;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        const TriPiHfTensorEntry *e = &m->tensors[i];
        uint64_t K = e->gguf_dims[0];
        uint64_t R = (e->ndims >= 2) ? e->gguf_dims[1] : 1ULL;
        PlannedTensorOut po;
        char dummy[8];
        if (resolve_tensor_target(e->gguf_name, e->hf_name, e->ndims, K, R,
                                  st_dtype_to_quant(e->src_dtype),
                                  !m->cfg.has_output_weight, &opts,
                                  &po, dummy, sizeof(dummy)) != 0) {
            return 0ULL;
        }
        uint64_t aligned = align_up_u64(po.out_nbytes, HF_GGUF_ALIGN);
        if (!checked_add_u64(data_bytes, aligned, &data_bytes)) return 0ULL;
    }

    /* Rough metadata + tokenizer overhead estimate */
    uint64_t meta_est = 4096ULL + (uint64_t)m->n_tensors * 128ULL;
    for (uint32_t i = 0; i < m->tok.vocab_size; i++) {
        meta_est += 16ULL + (m->tok.tokens[i] ? (uint64_t)strlen(m->tok.tokens[i]) : 0ULL);
    }
    for (uint32_t i = 0; i < m->tok.n_merges; i++) {
        meta_est += 8ULL + (m->tok.merges[i] ? (uint64_t)strlen(m->tok.merges[i]) : 0ULL);
    }
    return data_bytes + align_up_u64(meta_est, HF_GGUF_ALIGN);
}

static int serialize_hf_kvs(ByteBuf *kv_buf, uint64_t *n_kv, const TriPiHfModel *m,
                            uint32_t file_type, const char *model_name_opt) {
    const TriPiHfConfig *c = &m->cfg;
    const TriPiHfTokenizerMeta *t = &m->tok;
    const char *mname = (model_name_opt && model_name_opt[0])
                      ? model_name_opt
                      : path_basename_ptr(m->dir_path);

    char key[128];
    if (bb_kv_str(kv_buf, n_kv, "general.architecture", c->gguf_arch) != 0) return -1;
    if (bb_kv_str(kv_buf, n_kv, "general.type", "model") != 0) return -1;
    if (bb_kv_str(kv_buf, n_kv, "general.name", mname) != 0) return -1;
    if (bb_kv_u32(kv_buf, n_kv, "general.alignment", (uint32_t)HF_GGUF_ALIGN) != 0) return -1;
    if (bb_kv_u32(kv_buf, n_kv, "general.file_type", file_type) != 0) return -1;
    if (bb_kv_u32(kv_buf, n_kv, "general.quantization_version", 2u) != 0) return -1;

    snprintf(key, sizeof(key), "%s.block_count", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->num_hidden_layers) != 0) return -1;
    snprintf(key, sizeof(key), "%s.context_length", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->max_position_embeddings) != 0) return -1;
    snprintf(key, sizeof(key), "%s.embedding_length", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->hidden_size) != 0) return -1;
    snprintf(key, sizeof(key), "%s.feed_forward_length", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->intermediate_size) != 0) return -1;
    snprintf(key, sizeof(key), "%s.attention.head_count", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->num_attention_heads) != 0) return -1;
    snprintf(key, sizeof(key), "%s.attention.head_count_kv", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->num_key_value_heads) != 0) return -1;
    snprintf(key, sizeof(key), "%s.attention.key_length", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->head_dim) != 0) return -1;
    snprintf(key, sizeof(key), "%s.attention.value_length", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->head_dim) != 0) return -1;
    snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", c->gguf_arch);
    if (bb_kv_f32(kv_buf, n_kv, key, c->rms_norm_eps) != 0) return -1;
    snprintf(key, sizeof(key), "%s.rope.dimension_count", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->head_dim) != 0) return -1;
    snprintf(key, sizeof(key), "%s.rope.freq_base", c->gguf_arch);
    if (bb_kv_f32(kv_buf, n_kv, key, c->rope_theta) != 0) return -1;
    snprintf(key, sizeof(key), "%s.vocab_size", c->gguf_arch);
    if (bb_kv_u32(kv_buf, n_kv, key, c->vocab_size) != 0) return -1;

    /* Tokenizer KVs matching csrc/tripi_tokenizer.c */
    if (bb_kv_str(kv_buf, n_kv, "tokenizer.ggml.model", t->ggml_model) != 0) return -1;
    if (t->ggml_pre[0]) {
        if (bb_kv_str(kv_buf, n_kv, "tokenizer.ggml.pre", t->ggml_pre) != 0) return -1;
    }
    if (bb_kv_str_arr(kv_buf, n_kv, "tokenizer.ggml.tokens", t->tokens, t->vocab_size) != 0) return -1;
    if (bb_kv_i32_arr(kv_buf, n_kv, "tokenizer.ggml.token_type", t->token_types, t->vocab_size) != 0) return -1;
    if (t->scores) {
        if (bb_kv_f32_arr(kv_buf, n_kv, "tokenizer.ggml.scores", t->scores, t->vocab_size) != 0) return -1;
    }
    if (t->merges && t->n_merges > 0) {
        if (bb_kv_str_arr(kv_buf, n_kv, "tokenizer.ggml.merges", t->merges, t->n_merges) != 0) return -1;
    }
    if (t->bos_id >= 0) {
        if (bb_kv_u32(kv_buf, n_kv, "tokenizer.ggml.bos_token_id", (uint32_t)t->bos_id) != 0) return -1;
    }
    if (t->eos_id >= 0) {
        if (bb_kv_u32(kv_buf, n_kv, "tokenizer.ggml.eos_token_id", (uint32_t)t->eos_id) != 0) return -1;
    }
    if (t->eot_id >= 0) {
        if (bb_kv_u32(kv_buf, n_kv, "tokenizer.ggml.eot_token_id", (uint32_t)t->eot_id) != 0) return -1;
    }
    if (t->pad_id >= 0) {
        if (bb_kv_u32(kv_buf, n_kv, "tokenizer.ggml.padding_token_id", (uint32_t)t->pad_id) != 0) return -1;
    }
    if (t->unk_id >= 0) {
        if (bb_kv_u32(kv_buf, n_kv, "tokenizer.ggml.unknown_token_id", (uint32_t)t->unk_id) != 0) return -1;
    }
    if (t->has_add_bos) {
        if (bb_kv_bool(kv_buf, n_kv, "tokenizer.ggml.add_bos_token", t->add_bos) != 0) return -1;
    }
    if (t->has_add_eos) {
        if (bb_kv_bool(kv_buf, n_kv, "tokenizer.ggml.add_eos_token", t->add_eos) != 0) return -1;
    }
    if (t->has_add_space_prefix) {
        if (bb_kv_bool(kv_buf, n_kv, "tokenizer.ggml.add_space_prefix", t->add_space_prefix) != 0) return -1;
    }
    if (t->chat_template) {
        if (bb_kv_str(kv_buf, n_kv, "tokenizer.chat_template", t->chat_template) != 0) return -1;
    }
    return 0;
}

int tripi_hf_convert_to_gguf(const char *hf_dir,
                             const char *out_gguf_path,
                             const TriPiHfConvertOpts *opts_in,
                             TriPiHfConvertStats *out_stats,
                             char *err, size_t err_cap) {
    TriPiHfConvertOpts opts;
    if (opts_in) opts = *opts_in;
    else tripi_hf_convert_opts_default(&opts);

    TriPiHfModel *m = tripi_hf_open(hf_dir, err, err_cap);
    if (!m) return -1;

    TriPiHfConvertStats stats;
    memset(&stats, 0, sizeof(stats));
    stats.n_tensors   = m->n_tensors;
    stats.input_bytes = m->total_src_bytes;

    PlannedTensorOut *plan = (PlannedTensorOut *)calloc(m->n_tensors, sizeof(PlannedTensorOut));
    if (!plan) {
        tripi_hf_close(m);
        set_err(err, err_cap, "OOM allocating conversion plan");
        return -1;
    }

    uint64_t rel_off = 0;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        const TriPiHfTensorEntry *e = &m->tensors[i];
        uint64_t K = e->gguf_dims[0];
        uint64_t R = (e->ndims >= 2) ? e->gguf_dims[1] : 1ULL;
        if (resolve_tensor_target(e->gguf_name, e->hf_name, e->ndims, K, R,
                                  st_dtype_to_quant(e->src_dtype),
                                  !m->cfg.has_output_weight, &opts,
                                  &plan[i], err, err_cap) != 0) {
            free(plan);
            tripi_hf_close(m);
            return -1;
        }
        plan[i].rel_off = rel_off;
        uint64_t step = align_up_u64(plan[i].out_nbytes, HF_GGUF_ALIGN);
        if (step == UINT64_MAX || !checked_add_u64(rel_off, step, &rel_off)) {
            free(plan);
            tripi_hf_close(m);
            set_err(err, err_cap, "GGUF tensor offset overflow");
            return -1;
        }
        record_type_stat(&stats, plan[i].target_type);
        if (plan[i].imp_weights) stats.count_imatrix_used++;
    }

    /* Serialize header + KV metadata + tensor info table into memory */
    ByteBuf kv_buf = {0};
    ByteBuf hdr_buf = {0};
    AtomicStreamFile asf;
    memset(&asf, 0, sizeof(asf));
    asf.fd = -1;
    float *row_f32 = NULL;
    uint8_t *chunk_out = NULL;

    uint64_t n_kv = 0;
    uint32_t file_type = infer_gguf_file_type(&stats);
    if (serialize_hf_kvs(&kv_buf, &n_kv, m, file_type, opts.model_name) != 0) {
        set_err(err, err_cap, "OOM serializing GGUF metadata");
        goto fail;
    }
    stats.n_kvs = n_kv;

    if (bb_append(&hdr_buf, "GGUF", 4u) != 0 ||
        bb_u32(&hdr_buf, 3u) != 0 ||
        bb_u64(&hdr_buf, (uint64_t)m->n_tensors) != 0 ||
        bb_u64(&hdr_buf, n_kv) != 0 ||
        bb_append(&hdr_buf, kv_buf.data, kv_buf.len) != 0) {
        set_err(err, err_cap, "OOM building GGUF header");
        goto fail;
    }
    bb_free(&kv_buf);

    for (uint32_t i = 0; i < m->n_tensors; i++) {
        const TriPiHfTensorEntry *e = &m->tensors[i];
        if (bb_gguf_str(&hdr_buf, e->gguf_name) != 0 ||
            bb_u32(&hdr_buf, e->ndims) != 0) {
            set_err(err, err_cap, "OOM building GGUF tensor table");
            goto fail;
        }
        for (uint32_t d = 0; d < e->ndims; d++) {
            if (bb_u64(&hdr_buf, e->gguf_dims[d]) != 0) {
                set_err(err, err_cap, "OOM building GGUF tensor dims");
                goto fail;
            }
        }
        if (bb_u32(&hdr_buf, (uint32_t)plan[i].target_type) != 0 ||
            bb_u64(&hdr_buf, plan[i].rel_off) != 0) {
            set_err(err, err_cap, "OOM building GGUF tensor footer");
            goto fail;
        }
    }

    uint64_t hdr_aligned = align_up_u64((uint64_t)hdr_buf.len, HF_GGUF_ALIGN);
    uint64_t hdr_pad = hdr_aligned - (uint64_t)hdr_buf.len;

    if (asf_open(&asf, out_gguf_path, opts.max_output_bytes, err, err_cap) != 0) goto fail;
    if (asf_write(&asf, hdr_buf.data, hdr_buf.len, err, err_cap) != 0) goto fail;
    if (asf_write_zeros(&asf, hdr_pad, err, err_cap) != 0) goto fail;
    bb_free(&hdr_buf);

    /* Stream tensors row-by-row in bounded working chunks */
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        const TriPiHfTensorEntry *e = &m->tensors[i];
        const PlannedTensorOut *po = &plan[i];
        uint32_t K = (uint32_t)e->gguf_dims[0];
        uint64_t n_rows = (e->ndims >= 2) ? e->gguf_dims[1] : 1ULL;
        size_t src_elem_b = (e->src_dtype == TRIPI_ST_F32) ? 4u : 2u;
        size_t src_row_b  = (size_t)K * src_elem_b;
        size_t dst_row_b  = (size_t)po->out_row_bytes;

        uint64_t chunk_rows = HF_STREAM_CHUNK_BYTES / (dst_row_b ? dst_row_b : 1u);
        if (chunk_rows < 1ULL) chunk_rows = 1ULL;
        if (chunk_rows > HF_STREAM_MAX_ROWS) chunk_rows = HF_STREAM_MAX_ROWS;
        if (chunk_rows > n_rows) chunk_rows = n_rows;

        bool exact_copy = (!quant_type_is_quantized(po->target_type) &&
                           st_dtype_to_quant(e->src_dtype) == po->target_type);
        size_t f32_need = exact_copy ? 0u : ((size_t)K * sizeof(float));
        size_t out_need = (size_t)chunk_rows * dst_row_b;
        uint64_t work_now = (uint64_t)f32_need + (uint64_t)out_need;
        if (work_now > stats.peak_work_bytes) stats.peak_work_bytes = work_now;

        if (f32_need > 0) {
            row_f32 = (float *)malloc(f32_need);
            if (!row_f32) { set_err(err, err_cap, "OOM allocating row buffer"); goto fail; }
        }
        chunk_out = (uint8_t *)malloc(out_need ? out_need : 1u);
        if (!chunk_out) { set_err(err, err_cap, "OOM allocating output chunk buffer"); goto fail; }

        if (opts.verbose) {
            fprintf(stderr, "tripi-quantize: [%u/%u] %s (%s -> %s, %llux%u%s%s)\n",
                    i + 1, m->n_tensors, e->gguf_name,
                    tripi_hf_dtype_name(e->src_dtype),
                    tripi_hf_quant_type_name(po->target_type),
                    (unsigned long long)n_rows, K,
                    e->permute_rope_norm ? ", rope-norm-permute" : "",
                    po->imp_weights ? ", imatrix" : "");
        }

        for (uint64_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
            uint64_t rc = (r0 + chunk_rows <= n_rows) ? chunk_rows : (n_rows - r0);
            for (uint64_t j = 0; j < rc; j++) {
                uint64_t dst_r = r0 + j;
                uint64_t src_r = e->permute_rope_norm
                               ? tripi_hf_permute_rope_src_row(dst_r, e->rope_heads, e->rope_head_dim)
                               : dst_r;
                const uint8_t *sptr = e->st_tensor->ptr + src_r * (uint64_t)src_row_b;
                uint8_t *dptr = chunk_out + (size_t)j * dst_row_b;

                if (exact_copy) {
                    memcpy(dptr, sptr, dst_row_b);
                } else {
                    decode_st_row_f32(sptr, e->src_dtype, K, row_f32);
                    if (encode_f32_row(row_f32, K, po->target_type, po->imp_weights, dptr) != 0) {
                        set_err(err, err_cap,
                                "failed to quantize/encode tensor '%s' at row %llu (non-finite weight?)",
                                e->gguf_name, (unsigned long long)dst_r);
                        goto fail;
                    }
                }
            }
            if (asf_write(&asf, chunk_out, (size_t)rc * dst_row_b, err, err_cap) != 0) goto fail;
        }

        free(row_f32);   row_f32 = NULL;
        free(chunk_out); chunk_out = NULL;

        uint64_t t_aligned = align_up_u64(po->out_nbytes, HF_GGUF_ALIGN);
        if (t_aligned > po->out_nbytes) {
            if (asf_write_zeros(&asf, t_aligned - po->out_nbytes, err, err_cap) != 0) goto fail;
        }
    }

    stats.output_bytes = asf.written;
    if (asf_commit(&asf, err, err_cap) != 0) goto fail;

    free(plan);
    tripi_hf_close(m);
    if (out_stats) *out_stats = stats;
    return 0;

fail:
    free(row_f32);
    free(chunk_out);
    bb_free(&kv_buf);
    bb_free(&hdr_buf);
    asf_abort(&asf);
    free(plan);
    tripi_hf_close(m);
    return -1;
}

/* ============================================================================
 * Raw GGUF KV Header Copier (preserves all source KVs verbatim in `quantize`)
 * ============================================================================ */

static size_t raw_gguf_scalar_size(uint32_t vtype) {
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

static int pread_exact_u32(int fd, uint64_t *off, uint64_t fsz, uint32_t *out) {
    if (*off > fsz || 4ULL > fsz - *off) return -1;
    if (tripi_io_pread_all_fd(fd, out, 4ULL, *off) != 0) return -1;
    *off += 4ULL;
    return 0;
}

static int pread_exact_u64(int fd, uint64_t *off, uint64_t fsz, uint64_t *out) {
    if (*off > fsz || 8ULL > fsz - *off) return -1;
    if (tripi_io_pread_all_fd(fd, out, 8ULL, *off) != 0) return -1;
    *off += 8ULL;
    return 0;
}

static int skip_or_measure_gguf_val(int fd, uint64_t *off, uint64_t fsz, uint32_t vtype) {
    if (vtype == TRIPI_GGUF_TYPE_STRING) {
        uint64_t sl = 0;
        if (pread_exact_u64(fd, off, fsz, &sl) != 0) return -1;
        if (sl > fsz - *off) return -1;
        *off += sl;
        return 0;
    }
    if (vtype == TRIPI_GGUF_TYPE_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (pread_exact_u32(fd, off, fsz, &et) != 0 ||
            pread_exact_u64(fd, off, fsz, &cnt) != 0) return -1;
        if (et == TRIPI_GGUF_TYPE_STRING) {
            for (uint64_t i = 0; i < cnt; i++) {
                uint64_t sl = 0;
                if (pread_exact_u64(fd, off, fsz, &sl) != 0 || sl > fsz - *off) return -1;
                *off += sl;
            }
            return 0;
        }
        size_t esz = raw_gguf_scalar_size(et);
        if (esz == 0) return -1;
        uint64_t tot = 0;
        if (!checked_mul_u64(cnt, (uint64_t)esz, &tot) || tot > fsz - *off) return -1;
        *off += tot;
        return 0;
    }
    size_t sz = raw_gguf_scalar_size(vtype);
    if (sz == 0 || (uint64_t)sz > fsz - *off) return -1;
    *off += (uint64_t)sz;
    return 0;
}

/* Copies every KV from shard 0 of g into kv_buf, replacing general.alignment,
 * general.file_type, and general.quantization_version deterministically. */
static int copy_gguf_kvs_updated(const TriPiGguf *g, uint32_t file_type,
                                 ByteBuf *kv_buf, uint64_t *out_n_kv,
                                 char *err, size_t err_cap) {
    int fd = tripi_gguf_shard_fd(g, 0);
    uint64_t fsz = tripi_gguf_shard_size(g, 0);
    if (fd < 0 || fsz < 24ULL) {
        set_err(err, err_cap, "invalid source GGUF shard 0");
        return -1;
    }

    uint64_t off = 0;
    uint8_t magic[4];
    if (tripi_io_pread_all_fd(fd, magic, 4ULL, 0ULL) != 0 || memcmp(magic, "GGUF", 4) != 0) {
        set_err(err, err_cap, "source GGUF magic check failed");
        return -1;
    }
    off = 4ULL;
    uint32_t ver = 0;
    uint64_t n_tensors = 0, src_n_kv = 0;
    if (pread_exact_u32(fd, &off, fsz, &ver) != 0 ||
        pread_exact_u64(fd, &off, fsz, &n_tensors) != 0 ||
        pread_exact_u64(fd, &off, fsz, &src_n_kv) != 0) {
        set_err(err, err_cap, "failed reading source GGUF header");
        return -1;
    }
    (void)ver;
    (void)n_tensors;

    uint64_t n_kv = 0;
    for (uint64_t i = 0; i < src_n_kv; i++) {
        uint64_t entry_start = off;
        uint64_t klen = 0;
        if (pread_exact_u64(fd, &off, fsz, &klen) != 0 || klen > 4096ULL || klen > fsz - off) {
            set_err(err, err_cap, "corrupt source GGUF KV key length");
            return -1;
        }
        char kbuf[4097];
        if (klen > 0 && tripi_io_pread_all_fd(fd, kbuf, klen, off) != 0) {
            set_err(err, err_cap, "failed reading source GGUF KV key");
            return -1;
        }
        kbuf[klen] = '\0';
        off += klen;

        uint32_t vt = 0;
        if (pread_exact_u32(fd, &off, fsz, &vt) != 0) {
            set_err(err, err_cap, "failed reading source GGUF KV type");
            return -1;
        }
        if (skip_or_measure_gguf_val(fd, &off, fsz, vt) != 0) {
            set_err(err, err_cap, "failed scanning source GGUF KV value for '%s'", kbuf);
            return -1;
        }
        uint64_t entry_len = off - entry_start;

        /* Skip keys we emit authoritatively below */
        if (strcmp(kbuf, "general.alignment") == 0 ||
            strcmp(kbuf, "general.file_type") == 0 ||
            strcmp(kbuf, "general.quantization_version") == 0) {
            continue;
        }

        if (entry_len > (uint64_t)(SIZE_MAX - 1u) ||
            bb_reserve(kv_buf, (size_t)entry_len) != 0) {
            set_err(err, err_cap, "OOM copying source GGUF KV '%s'", kbuf);
            return -1;
        }
        if (tripi_io_pread_all_fd(fd, kv_buf->data + kv_buf->len, entry_len, entry_start) != 0) {
            set_err(err, err_cap, "failed copying source GGUF KV '%s'", kbuf);
            return -1;
        }
        kv_buf->len += (size_t)entry_len;
        n_kv++;
    }

    if (bb_kv_u32(kv_buf, &n_kv, "general.alignment", (uint32_t)HF_GGUF_ALIGN) != 0 ||
        bb_kv_u32(kv_buf, &n_kv, "general.file_type", file_type) != 0 ||
        bb_kv_u32(kv_buf, &n_kv, "general.quantization_version", 2u) != 0) {
        set_err(err, err_cap, "OOM appending updated general metadata KVs");
        return -1;
    }
    *out_n_kv = n_kv;
    return 0;
}

static TriPiHfQuantType ggml_type_to_native_quant(int32_t ggml_type) {
    switch (ggml_type) {
        case 0:  return TRIPI_HF_QUANT_F32;
        case 1:  return TRIPI_HF_QUANT_F16;
        case 30: return TRIPI_HF_QUANT_BF16;
        case 8:  return TRIPI_HF_QUANT_Q8_0;
        case 12: return TRIPI_HF_QUANT_Q4_K;
        default: return TRIPI_HF_QUANT_F32;
    }
}

int tripi_gguf_quantize_file(const char *in_gguf_path,
                             const char *out_gguf_path,
                             const TriPiHfConvertOpts *opts_in,
                             TriPiHfConvertStats *out_stats,
                             char *err, size_t err_cap) {
    if (!in_gguf_path || !in_gguf_path[0]) {
        set_err(err, err_cap, "empty input GGUF path");
        return -1;
    }
    TriPiHfConvertOpts opts;
    if (opts_in) opts = *opts_in;
    else tripi_hf_convert_opts_default(&opts);

    TriPiGguf *g = tripi_gguf_open(in_gguf_path);
    if (!g) {
        set_err(err, err_cap, "failed to open input GGUF '%s'", in_gguf_path);
        return -1;
    }

    uint64_t n_tensors = tripi_gguf_num_tensors(g);
    if (n_tensors == 0 || n_tensors > 1000000ULL) {
        tripi_gguf_close(g);
        set_err(err, err_cap, "input GGUF has invalid tensor count (%llu)",
                (unsigned long long)n_tensors);
        return -1;
    }

    bool is_tied_embd = (tripi_gguf_find_tensor(g, "output.weight") == NULL);

    TriPiHfConvertStats stats;
    memset(&stats, 0, sizeof(stats));
    stats.n_tensors = n_tensors;

    PlannedTensorOut *plan = (PlannedTensorOut *)calloc((size_t)n_tensors, sizeof(PlannedTensorOut));
    if (!plan) {
        tripi_gguf_close(g);
        set_err(err, err_cap, "OOM allocating quantize plan");
        return -1;
    }

    uint64_t rel_off = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        const TriPiGgufTensor *t = tripi_gguf_tensor_at(g, i);
        if (!t || !t->name || !t->ptr || t->ndims == 0 || t->ndims > 4) {
            free(plan);
            tripi_gguf_close(g);
            set_err(err, err_cap, "corrupt tensor entry %llu in input GGUF", (unsigned long long)i);
            return -1;
        }
        uint64_t K = t->dims[0];
        uint64_t n_rows = 1ULL;
        for (uint32_t d = 1; d < t->ndims; d++) {
            if (!checked_mul_u64(n_rows, t->dims[d], &n_rows)) {
                free(plan);
                tripi_gguf_close(g);
                set_err(err, err_cap, "shape overflow on tensor '%s'", t->name);
                return -1;
            }
        }
        if (K == 0 || K > (uint64_t)UINT32_MAX || n_rows == 0) {
            free(plan);
            tripi_gguf_close(g);
            set_err(err, err_cap, "invalid dimensions on tensor '%s'", t->name);
            return -1;
        }
        if (!checked_add_u64(stats.input_bytes, t->nbytes, &stats.input_bytes)) {
            free(plan);
            tripi_gguf_close(g);
            set_err(err, err_cap, "input byte size overflow");
            return -1;
        }

        if (resolve_tensor_target(t->name, NULL, t->ndims, K, n_rows,
                                  ggml_type_to_native_quant(t->ggml_type),
                                  is_tied_embd, &opts,
                                  &plan[i], err, err_cap) != 0) {
            free(plan);
            tripi_gguf_close(g);
            return -1;
        }
        plan[i].rel_off = rel_off;
        uint64_t step = align_up_u64(plan[i].out_nbytes, HF_GGUF_ALIGN);
        if (step == UINT64_MAX || !checked_add_u64(rel_off, step, &rel_off)) {
            free(plan);
            tripi_gguf_close(g);
            set_err(err, err_cap, "GGUF output tensor offset overflow");
            return -1;
        }
        record_type_stat(&stats, plan[i].target_type);
        if (plan[i].imp_weights) stats.count_imatrix_used++;
    }

    ByteBuf kv_buf = {0};
    ByteBuf hdr_buf = {0};
    AtomicStreamFile asf;
    memset(&asf, 0, sizeof(asf));
    asf.fd = -1;
    float *row_f32 = NULL;
    uint8_t *chunk_out = NULL;

    uint64_t n_kv = 0;
    uint32_t file_type = infer_gguf_file_type(&stats);
    if (copy_gguf_kvs_updated(g, file_type, &kv_buf, &n_kv, err, err_cap) != 0) goto fail;
    stats.n_kvs = n_kv;

    if (bb_append(&hdr_buf, "GGUF", 4u) != 0 ||
        bb_u32(&hdr_buf, 3u) != 0 ||
        bb_u64(&hdr_buf, n_tensors) != 0 ||
        bb_u64(&hdr_buf, n_kv) != 0 ||
        bb_append(&hdr_buf, kv_buf.data, kv_buf.len) != 0) {
        set_err(err, err_cap, "OOM building quantized GGUF header");
        goto fail;
    }
    bb_free(&kv_buf);

    for (uint64_t i = 0; i < n_tensors; i++) {
        const TriPiGgufTensor *t = tripi_gguf_tensor_at(g, i);
        if (bb_gguf_str(&hdr_buf, t->name) != 0 ||
            bb_u32(&hdr_buf, t->ndims) != 0) {
            set_err(err, err_cap, "OOM building quantized GGUF tensor table");
            goto fail;
        }
        for (uint32_t d = 0; d < t->ndims; d++) {
            if (bb_u64(&hdr_buf, t->dims[d]) != 0) {
                set_err(err, err_cap, "OOM building quantized GGUF tensor dims");
                goto fail;
            }
        }
        if (bb_u32(&hdr_buf, (uint32_t)plan[i].target_type) != 0 ||
            bb_u64(&hdr_buf, plan[i].rel_off) != 0) {
            set_err(err, err_cap, "OOM building quantized GGUF tensor footer");
            goto fail;
        }
    }

    uint64_t hdr_aligned = align_up_u64((uint64_t)hdr_buf.len, HF_GGUF_ALIGN);
    uint64_t hdr_pad = hdr_aligned - (uint64_t)hdr_buf.len;

    if (asf_open(&asf, out_gguf_path, opts.max_output_bytes, err, err_cap) != 0) goto fail;
    if (asf_write(&asf, hdr_buf.data, hdr_buf.len, err, err_cap) != 0) goto fail;
    if (asf_write_zeros(&asf, hdr_pad, err, err_cap) != 0) goto fail;
    bb_free(&hdr_buf);

    /* Stream tensors row-by-row from source GGUF with bounded working memory */
    for (uint64_t i = 0; i < n_tensors; i++) {
        const TriPiGgufTensor *t = tripi_gguf_tensor_at(g, i);
        const PlannedTensorOut *po = &plan[i];
        uint32_t K = (uint32_t)t->dims[0];
        uint64_t n_rows = 1ULL;
        for (uint32_t d = 1; d < t->ndims; d++) n_rows *= t->dims[d];

        uint32_t src_be = 1, src_bb = 0;
        if (tripi_ggml_type_info(t->ggml_type, NULL, &src_be, &src_bb) != 0 ||
            src_be == 0 || (K % src_be) != 0) {
            set_err(err, err_cap, "unsupported source ggml_type %d on tensor '%s'",
                    t->ggml_type, t->name);
            goto fail;
        }
        uint64_t src_row_b = ((uint64_t)K / (uint64_t)src_be) * (uint64_t)src_bb;
        size_t dst_row_b = (size_t)po->out_row_bytes;

        /* Passthrough byte copy when source and target types match and no imatrix re-quantization */
        bool passthrough = (t->ggml_type == (int32_t)po->target_type && !po->imp_weights);

        uint64_t chunk_rows = HF_STREAM_CHUNK_BYTES / (dst_row_b ? dst_row_b : 1u);
        if (chunk_rows < 1ULL) chunk_rows = 1ULL;
        if (chunk_rows > HF_STREAM_MAX_ROWS) chunk_rows = HF_STREAM_MAX_ROWS;
        if (chunk_rows > n_rows) chunk_rows = n_rows;

        size_t f32_need = passthrough ? 0u : ((size_t)K * sizeof(float));
        size_t out_need = passthrough ? 0u : ((size_t)chunk_rows * dst_row_b);
        uint64_t work_now = (uint64_t)f32_need + (uint64_t)out_need;
        if (work_now > stats.peak_work_bytes) stats.peak_work_bytes = work_now;

        if (opts.verbose) {
            const char *src_nm = "UNKNOWN";
            (void)tripi_ggml_type_info(t->ggml_type, &src_nm, NULL, NULL);
            fprintf(stderr, "tripi-quantize: [%llu/%llu] %s (%s -> %s, %llux%u%s)\n",
                    (unsigned long long)(i + 1), (unsigned long long)n_tensors, t->name,
                    src_nm, tripi_hf_quant_type_name(po->target_type),
                    (unsigned long long)n_rows, K,
                    po->imp_weights ? ", imatrix" : "");
        }

        if (passthrough) {
            uint64_t sent = 0;
            while (sent < t->nbytes) {
                size_t csz = (t->nbytes - sent > HF_STREAM_CHUNK_BYTES)
                           ? (size_t)HF_STREAM_CHUNK_BYTES
                           : (size_t)(t->nbytes - sent);
                if (asf_write(&asf, t->ptr + sent, csz, err, err_cap) != 0) goto fail;
                sent += (uint64_t)csz;
            }
        } else {
            row_f32   = (float *)malloc(f32_need);
            chunk_out = (uint8_t *)malloc(out_need ? out_need : 1u);
            if (!row_f32 || !chunk_out) {
                set_err(err, err_cap, "OOM allocating streaming quant buffers");
                goto fail;
            }

            TriPiGgufTensor row_view;
            memset(&row_view, 0, sizeof(row_view));
            row_view.name      = t->name;
            row_view.name_len  = t->name_len;
            row_view.ndims     = 1u;
            row_view.dims[0]   = (uint64_t)K;
            row_view.ggml_type = t->ggml_type;
            row_view.nbytes    = src_row_b;
            row_view.row_bytes = src_row_b;

            for (uint64_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
                uint64_t rc = (r0 + chunk_rows <= n_rows) ? chunk_rows : (n_rows - r0);
                for (uint64_t j = 0; j < rc; j++) {
                    row_view.ptr = t->ptr + (r0 + j) * src_row_b;
                    if (tripi_gguf_dequant_f32(&row_view, row_f32) != 0) {
                        set_err(err, err_cap,
                                "failed dequantizing source tensor '%s' (type=%d) at row %llu",
                                t->name, t->ggml_type, (unsigned long long)(r0 + j));
                        goto fail;
                    }
                    uint8_t *dptr = chunk_out + (size_t)j * dst_row_b;
                    if (encode_f32_row(row_f32, K, po->target_type, po->imp_weights, dptr) != 0) {
                        set_err(err, err_cap,
                                "failed quantizing tensor '%s' at row %llu (non-finite weight?)",
                                t->name, (unsigned long long)(r0 + j));
                        goto fail;
                    }
                }
                if (asf_write(&asf, chunk_out, (size_t)rc * dst_row_b, err, err_cap) != 0) goto fail;
            }

            free(row_f32);   row_f32 = NULL;
            free(chunk_out); chunk_out = NULL;
        }

        /* Advise kernel that completed source pages can be evicted to keep RSS bounded */
        tripi_gguf_fadvise_tensor(g, t, POSIX_FADV_DONTNEED);

        uint64_t t_aligned = align_up_u64(po->out_nbytes, HF_GGUF_ALIGN);
        if (t_aligned > po->out_nbytes) {
            if (asf_write_zeros(&asf, t_aligned - po->out_nbytes, err, err_cap) != 0) goto fail;
        }
    }

    stats.output_bytes = asf.written;
    if (asf_commit(&asf, err, err_cap) != 0) goto fail;

    free(plan);
    tripi_gguf_close(g);
    if (out_stats) *out_stats = stats;
    return 0;

fail:
    free(row_f32);
    free(chunk_out);
    bb_free(&kv_buf);
    bb_free(&hdr_buf);
    asf_abort(&asf);
    free(plan);
    tripi_gguf_close(g);
    return -1;
}
