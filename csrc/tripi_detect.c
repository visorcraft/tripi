/*
 * tripi_detect.c - EcoSlop-9B (dualdet-v3-9b) MultiScalePool + 3-Head AI Detector (Pure GNU C11).
 */
#define _GNU_SOURCE
#include "tripi_detect.h"
#include "tripi_safetensors.h"
#include "tripi_hash.h"
#ifndef TRIPI_DETECT_STANDALONE
#include "tripi_engine_c.h"
#include "tripi_tokenizer.h"
#endif

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define DETECT_MAX_UTF16_UNITS 24000
#define DETECT_MAX_WORDS       4000
#define DETECT_HUMAN_THRESH    0.70
#define DETECT_AI_THRESH       0.35
#define DETECT_LN_EPS          1e-5

struct TriPiDetector {
    TriPiDetectCalibration cal;
    int32_t H;
    int32_t attn_mid;
    int32_t gz5_mid;
    int32_t pg41_mid;
    int32_t origin_mid;

    /* pool.attn_proj */
    float *attn_ln_w;  /* [H] */
    float *attn_ln_b;  /* [H] */
    float *attn_l1_w;  /* [attn_mid, H] */
    float *attn_l1_b;  /* [attn_mid] */
    float *attn_l2_w;  /* [1, attn_mid] */
    float *attn_l2_b;  /* [1] */

    /* pool.fuse */
    float *fuse_ln0_w; /* [3*H] */
    float *fuse_ln0_b; /* [3*H] */
    float *fuse_l1_w;  /* [H, 3*H] */
    float *fuse_l1_b;  /* [H] */
    float *fuse_ln1_w; /* [H] */
    float *fuse_ln1_b; /* [H] */

    /* head_gz5 */
    float *gz5_l1_w;   /* [gz5_mid, H] */
    float *gz5_l1_b;   /* [gz5_mid] */
    float *gz5_l2_w;   /* [1, gz5_mid] */
    float *gz5_l2_b;   /* [1] */

    /* head_pg41 */
    float *pg41_l1_w;  /* [pg41_mid, H] */
    float *pg41_l1_b;  /* [pg41_mid] */
    float *pg41_l2_w;  /* [1, pg41_mid] */
    float *pg41_l2_b;  /* [1] */

    /* head_origin */
    float *orig_l1_w;  /* [origin_mid, H] */
    float *orig_l1_b;  /* [origin_mid] */
    float *orig_l2_w;  /* [3, origin_mid] */
    float *orig_l2_b;  /* [3] */
};

static void det_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static int file_is_regular(const char *path) {
    struct stat st;
    return (path && stat(path, &st) == 0 && S_ISREG(st.st_mode));
}

#ifndef TRIPI_DETECT_STANDALONE
static double det_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

void tripi_detect_calibration_default(TriPiDetectCalibration *cal) {
    if (!cal) return;
    memset(cal, 0, sizeof(*cal));
    cal->platt_gz5_a  = 0.69712;
    cal->platt_gz5_b  = 0.40658;
    cal->platt_pg41_a = 0.37976;
    cal->platt_pg41_b = 0.21353;
    cal->tau_gz5      = -0.7615;
    cal->tau_pg41     = -2.241;
    cal->max_len      = 1536;
    cal->eos_id       = 248044;
    snprintf(cal->model_id, sizeof(cal->model_id), "%s", "dualdet-v3-9b");
}

static void load_meta_calibration(const char *meta_path, TriPiDetectCalibration *cal) {
    if (!meta_path || !file_is_regular(meta_path)) return;
    TriPiJson *j = tripi_json_parse_file(meta_path);
    if (!j) return;

    const TriPiJson *pgz5 = tripi_json_get(j, "platt_gz5");
    if (pgz5 && pgz5->type == TRIPI_JSON_ARRAY && tripi_json_len(pgz5) >= 2) {
        const TriPiJson *a = tripi_json_at(pgz5, 0);
        const TriPiJson *b = tripi_json_at(pgz5, 1);
        if (a && a->type == TRIPI_JSON_NUMBER && b && b->type == TRIPI_JSON_NUMBER) {
            cal->platt_gz5_a = a->v.num;
            cal->platt_gz5_b = b->v.num;
        }
    } else if (pgz5 && pgz5->type == TRIPI_JSON_OBJECT) {
        cal->platt_gz5_a = tripi_json_get_num(pgz5, "a", cal->platt_gz5_a);
        cal->platt_gz5_b = tripi_json_get_num(pgz5, "b", cal->platt_gz5_b);
    }

    const TriPiJson *ppg41 = tripi_json_get(j, "platt_pg41");
    if (ppg41 && ppg41->type == TRIPI_JSON_ARRAY && tripi_json_len(ppg41) >= 2) {
        const TriPiJson *a = tripi_json_at(ppg41, 0);
        const TriPiJson *b = tripi_json_at(ppg41, 1);
        if (a && a->type == TRIPI_JSON_NUMBER && b && b->type == TRIPI_JSON_NUMBER) {
            cal->platt_pg41_a = a->v.num;
            cal->platt_pg41_b = b->v.num;
        }
    } else if (ppg41 && ppg41->type == TRIPI_JSON_OBJECT) {
        cal->platt_pg41_a = tripi_json_get_num(ppg41, "a", cal->platt_pg41_a);
        cal->platt_pg41_b = tripi_json_get_num(ppg41, "b", cal->platt_pg41_b);
    }

    cal->tau_gz5  = tripi_json_get_num(j, "tau_gz5", cal->tau_gz5);
    cal->tau_pg41 = tripi_json_get_num(j, "tau_pg41", cal->tau_pg41);
    int64_t ml    = tripi_json_get_i64(j, "max_len", cal->max_len);
    if (ml >= 8 && ml <= 32768) cal->max_len = (int)ml;
    int64_t eos   = tripi_json_get_i64(j, "eos_token_id", cal->eos_id);
    if (eos >= 0 && eos <= INT_MAX) cal->eos_id = (int32_t)eos;
    const char *mid = tripi_json_get_str(j, "model_id", NULL);
    if (!mid || !mid[0]) mid = tripi_json_get_str(j, "model_name", NULL);
    if (!mid || !mid[0]) mid = tripi_json_get_str(j, "model", NULL);
    if (mid && mid[0]) {
        snprintf(cal->model_id, sizeof(cal->model_id), "%s", mid);
    }

    tripi_json_free(j);
}

static float *load_st_1d(const TriPiSafetensors *st, const char *name, uint64_t dim0,
                         char *err_buf, size_t err_cap) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (!t) {
        det_set_err(err_buf, err_cap, "tripi_detect: missing tensor '%s'", name);
        return NULL;
    }
    if (t->ndims != 1 || t->dims[0] != dim0) {
        det_set_err(err_buf, err_cap, "tripi_detect: tensor '%s' shape mismatch (got ndims=%d [%llu], expected [%llu])",
                    name, t->ndims, (unsigned long long)t->dims[0], (unsigned long long)dim0);
        return NULL;
    }
    float *f = tripi_st_alloc_f32(t);
    if (!f) det_set_err(err_buf, err_cap, "tripi_detect: OOM or unsupported dtype for '%s'", name);
    return f;
}

static float *load_st_2d(const TriPiSafetensors *st, const char *name, uint64_t dim0, uint64_t dim1,
                         char *err_buf, size_t err_cap) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (!t) {
        det_set_err(err_buf, err_cap, "tripi_detect: missing tensor '%s'", name);
        return NULL;
    }
    if (t->ndims != 2 || t->dims[0] != dim0 || t->dims[1] != dim1) {
        det_set_err(err_buf, err_cap,
                    "tripi_detect: tensor '%s' shape mismatch (got ndims=%d [%llu,%llu], expected [%llu,%llu])",
                    name, t->ndims,
                    (unsigned long long)t->dims[0], (unsigned long long)t->dims[1],
                    (unsigned long long)dim0, (unsigned long long)dim1);
        return NULL;
    }
    float *f = tripi_st_alloc_f32(t);
    if (!f) det_set_err(err_buf, err_cap, "tripi_detect: OOM or unsupported dtype for '%s'", name);
    return f;
}

static TriPiDetector *detect_build_from_st(const TriPiSafetensors *st,
                                           const TriPiDetectCalibration *cal,
                                           int expected_H,
                                           char *err_buf, size_t err_cap) {
    const TriPiStTensor *t_attn_ln = tripi_st_find(st, "pool.attn_proj.0.weight");
    const TriPiStTensor *t_attn_l1 = tripi_st_find(st, "pool.attn_proj.1.weight");
    const TriPiStTensor *t_gz5_l1  = tripi_st_find(st, "head_gz5.net.0.weight");
    const TriPiStTensor *t_pg41_l1 = tripi_st_find(st, "head_pg41.net.0.weight");
    const TriPiStTensor *t_orig_l1 = tripi_st_find(st, "head_origin.net.0.weight");
    if (!t_attn_ln || !t_attn_l1 || !t_gz5_l1 || !t_pg41_l1 || !t_orig_l1) {
        det_set_err(err_buf, err_cap, "tripi_detect: missing required pool/head tensors in safetensors");
        return NULL;
    }
    if (t_attn_ln->ndims != 1 || t_attn_l1->ndims != 2 ||
        t_gz5_l1->ndims != 2 || t_pg41_l1->ndims != 2 || t_orig_l1->ndims != 2) {
        det_set_err(err_buf, err_cap, "tripi_detect: invalid tensor ranks for pool/head weights");
        return NULL;
    }

    uint64_t H        = t_attn_ln->dims[0];
    uint64_t attn_mid = t_attn_l1->dims[0];
    uint64_t gz5_mid  = t_gz5_l1->dims[0];
    uint64_t pg41_mid = t_pg41_l1->dims[0];
    uint64_t orig_mid = t_orig_l1->dims[0];

    if (H == 0 || H > 65536 || attn_mid == 0 || gz5_mid == 0 || pg41_mid == 0 || orig_mid == 0) {
        det_set_err(err_buf, err_cap, "tripi_detect: invalid hidden/intermediate dimensions");
        return NULL;
    }
    if (expected_H > 0 && (uint64_t)expected_H != H) {
        det_set_err(err_buf, err_cap, "tripi_detect: hidden dim H=%llu != expected %d",
                    (unsigned long long)H, expected_H);
        return NULL;
    }

    TriPiDetector *det = (TriPiDetector *)calloc(1, sizeof(*det));
    if (!det) {
        det_set_err(err_buf, err_cap, "tripi_detect: OOM");
        return NULL;
    }
    if (cal) det->cal = *cal;
    else tripi_detect_calibration_default(&det->cal);

    det->H          = (int32_t)H;
    det->attn_mid   = (int32_t)attn_mid;
    det->gz5_mid    = (int32_t)gz5_mid;
    det->pg41_mid   = (int32_t)pg41_mid;
    det->origin_mid = (int32_t)orig_mid;

    /* Load all 24 pool/head tensors */
    if (!(det->attn_ln_w  = load_st_1d(st, "pool.attn_proj.0.weight", H, err_buf, err_cap))) goto fail;
    if (!(det->attn_ln_b  = load_st_1d(st, "pool.attn_proj.0.bias",   H, err_buf, err_cap))) goto fail;
    if (!(det->attn_l1_w  = load_st_2d(st, "pool.attn_proj.1.weight", attn_mid, H, err_buf, err_cap))) goto fail;
    if (!(det->attn_l1_b  = load_st_1d(st, "pool.attn_proj.1.bias",   attn_mid, err_buf, err_cap))) goto fail;
    if (!(det->attn_l2_w  = load_st_2d(st, "pool.attn_proj.3.weight", 1, attn_mid, err_buf, err_cap))) goto fail;
    if (!(det->attn_l2_b  = load_st_1d(st, "pool.attn_proj.3.bias",   1, err_buf, err_cap))) goto fail;

    if (!(det->fuse_ln0_w = load_st_1d(st, "pool.fuse.0.weight", 3 * H, err_buf, err_cap))) goto fail;
    if (!(det->fuse_ln0_b = load_st_1d(st, "pool.fuse.0.bias",   3 * H, err_buf, err_cap))) goto fail;
    if (!(det->fuse_l1_w  = load_st_2d(st, "pool.fuse.1.weight", H, 3 * H, err_buf, err_cap))) goto fail;
    if (!(det->fuse_l1_b  = load_st_1d(st, "pool.fuse.1.bias",   H, err_buf, err_cap))) goto fail;
    if (!(det->fuse_ln1_w = load_st_1d(st, "pool.fuse.4.weight", H, err_buf, err_cap))) goto fail;
    if (!(det->fuse_ln1_b = load_st_1d(st, "pool.fuse.4.bias",   H, err_buf, err_cap))) goto fail;

    if (!(det->gz5_l1_w   = load_st_2d(st, "head_gz5.net.0.weight", gz5_mid, H, err_buf, err_cap))) goto fail;
    if (!(det->gz5_l1_b   = load_st_1d(st, "head_gz5.net.0.bias",   gz5_mid, err_buf, err_cap))) goto fail;
    if (!(det->gz5_l2_w   = load_st_2d(st, "head_gz5.net.3.weight", 1, gz5_mid, err_buf, err_cap))) goto fail;
    if (!(det->gz5_l2_b   = load_st_1d(st, "head_gz5.net.3.bias",   1, err_buf, err_cap))) goto fail;

    if (!(det->pg41_l1_w  = load_st_2d(st, "head_pg41.net.0.weight", pg41_mid, H, err_buf, err_cap))) goto fail;
    if (!(det->pg41_l1_b  = load_st_1d(st, "head_pg41.net.0.bias",   pg41_mid, err_buf, err_cap))) goto fail;
    if (!(det->pg41_l2_w  = load_st_2d(st, "head_pg41.net.3.weight", 1, pg41_mid, err_buf, err_cap))) goto fail;
    if (!(det->pg41_l2_b  = load_st_1d(st, "head_pg41.net.3.bias",   1, err_buf, err_cap))) goto fail;

    if (!(det->orig_l1_w  = load_st_2d(st, "head_origin.net.0.weight", orig_mid, H, err_buf, err_cap))) goto fail;
    if (!(det->orig_l1_b  = load_st_1d(st, "head_origin.net.0.bias",   orig_mid, err_buf, err_cap))) goto fail;
    if (!(det->orig_l2_w  = load_st_2d(st, "head_origin.net.3.weight", 3, orig_mid, err_buf, err_cap))) goto fail;
    if (!(det->orig_l2_b  = load_st_1d(st, "head_origin.net.3.bias",   3, err_buf, err_cap))) goto fail;

    return det;

fail:
    tripi_detect_close(det);
    return NULL;
}

TriPiDetector *tripi_detect_open(const char *weights_or_dir, const char *meta_json_opt,
                                 int expected_H, char *err_buf, size_t err_cap) {
    if (!weights_or_dir || !weights_or_dir[0]) {
        det_set_err(err_buf, err_cap, "tripi_detect: empty weights path");
        return NULL;
    }

    struct stat st_info;
    if (stat(weights_or_dir, &st_info) != 0) {
        det_set_err(err_buf, err_cap, "tripi_detect: cannot stat '%s'", weights_or_dir);
        return NULL;
    }

    char st_path[PATH_MAX];
    char meta_dir[PATH_MAX];
    if (S_ISDIR(st_info.st_mode)) {
        snprintf(meta_dir, sizeof(meta_dir), "%s", weights_or_dir);
        static const char *const k_cands[] = {
            "dualdet_v3.safetensors",
            "heads.safetensors",
            "model.safetensors",
        };
        st_path[0] = '\0';
        for (size_t i = 0; i < sizeof(k_cands) / sizeof(k_cands[0]); i++) {
            char cand[PATH_MAX];
            int n = snprintf(cand, sizeof(cand), "%s/%s", weights_or_dir, k_cands[i]);
            if (n > 0 && (size_t)n < sizeof(cand) && file_is_regular(cand)) {
                snprintf(st_path, sizeof(st_path), "%s", cand);
                break;
            }
        }
        if (!st_path[0]) snprintf(st_path, sizeof(st_path), "%s", weights_or_dir);
    } else {
        snprintf(st_path, sizeof(st_path), "%s", weights_or_dir);
        const char *slash = strrchr(weights_or_dir, '/');
        if (slash && slash > weights_or_dir) {
            size_t dlen = (size_t)(slash - weights_or_dir);
            if (dlen >= sizeof(meta_dir)) dlen = sizeof(meta_dir) - 1;
            memcpy(meta_dir, weights_or_dir, dlen);
            meta_dir[dlen] = '\0';
        } else if (slash == weights_or_dir) {
            snprintf(meta_dir, sizeof(meta_dir), "/");
        } else {
            snprintf(meta_dir, sizeof(meta_dir), ".");
        }
    }

    TriPiDetectCalibration cal;
    tripi_detect_calibration_default(&cal);
    if (meta_json_opt && meta_json_opt[0]) {
        load_meta_calibration(meta_json_opt, &cal);
    } else {
        char sibling[PATH_MAX];
        int n = snprintf(sibling, sizeof(sibling), "%s/meta.json", meta_dir);
        if (n > 0 && (size_t)n < sizeof(sibling)) {
            load_meta_calibration(sibling, &cal);
        }
    }

    TriPiSafetensors *st = tripi_st_open(st_path, err_buf, err_cap);
    if (!st) return NULL;

    TriPiDetector *det = detect_build_from_st(st, &cal, expected_H, err_buf, err_cap);
    tripi_st_close(st);
    return det;
}

TriPiDetector *tripi_detect_open_buffer(const uint8_t *st_buf, size_t st_size,
                                        const TriPiDetectCalibration *cal_opt,
                                        int expected_H, char *err_buf, size_t err_cap) {
    TriPiSafetensors *st = tripi_st_open_buffer(st_buf, st_size, err_buf, err_cap);
    if (!st) return NULL;
    TriPiDetector *det = detect_build_from_st(st, cal_opt, expected_H, err_buf, err_cap);
    tripi_st_close(st);
    return det;
}

void tripi_detect_close(TriPiDetector *det) {
    if (!det) return;
    free(det->attn_ln_w);  free(det->attn_ln_b);
    free(det->attn_l1_w);  free(det->attn_l1_b);
    free(det->attn_l2_w);  free(det->attn_l2_b);
    free(det->fuse_ln0_w); free(det->fuse_ln0_b);
    free(det->fuse_l1_w);  free(det->fuse_l1_b);
    free(det->fuse_ln1_w); free(det->fuse_ln1_b);
    free(det->gz5_l1_w);   free(det->gz5_l1_b);
    free(det->gz5_l2_w);   free(det->gz5_l2_b);
    free(det->pg41_l1_w);  free(det->pg41_l1_b);
    free(det->pg41_l2_w);  free(det->pg41_l2_b);
    free(det->orig_l1_w);  free(det->orig_l1_b);
    free(det->orig_l2_w);  free(det->orig_l2_b);
    free(det);
}

const TriPiDetectCalibration *tripi_detect_calibration(const TriPiDetector *det) {
    return det ? &det->cal : NULL;
}

int tripi_detect_hidden_dim(const TriPiDetector *det) {
    return det ? (int)det->H : 0;
}

/* ============================================================================
 * Strict UTF-8 & Input Validation
 * ============================================================================ */

static int is_unicode_ws(uint32_t cp) {
    if (cp <= 0x20) {
        return cp == 0x20 || cp == 0x09 || cp == 0x0A || cp == 0x0B || cp == 0x0C || cp == 0x0D;
    }
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
        (cp >= 0x2000 && cp <= 0x200A) ||
        cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
        cp == 0x205F || cp == 0x3000 || cp == 0xFEFF) {
        return 1;
    }
    return 0;
}

int tripi_detect_validate_text(const char *utf8, size_t len, char *err_buf, size_t err_cap) {
    if (!utf8 || len == 0) {
        det_set_err(err_buf, err_cap, "text must not be empty");
        return -1;
    }

    size_t utf16_units = 0;
    size_t words = 0;
    int in_word = 0;
    size_t i = 0;
    const unsigned char *s = (const unsigned char *)utf8;

    while (i < len) {
        uint32_t cp = 0;
        unsigned char c0 = s[i];
        if (c0 < 0x80) {
            cp = c0;
            i += 1;
        } else if ((c0 & 0xE0) == 0xC0) {
            if (i + 1 >= len || (s[i + 1] & 0xC0) != 0x80) {
                det_set_err(err_buf, err_cap, "invalid UTF-8 byte sequence");
                return -1;
            }
            cp = ((uint32_t)(c0 & 0x1F) << 6) | (uint32_t)(s[i + 1] & 0x3F);
            if (cp < 0x80) {
                det_set_err(err_buf, err_cap, "overlong UTF-8 sequence");
                return -1;
            }
            i += 2;
        } else if ((c0 & 0xF0) == 0xE0) {
            if (i + 2 >= len || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80) {
                det_set_err(err_buf, err_cap, "invalid UTF-8 byte sequence");
                return -1;
            }
            cp = ((uint32_t)(c0 & 0x0F) << 12) |
                 ((uint32_t)(s[i + 1] & 0x3F) << 6) |
                 (uint32_t)(s[i + 2] & 0x3F);
            if (cp < 0x800) {
                det_set_err(err_buf, err_cap, "overlong UTF-8 sequence");
                return -1;
            }
            i += 3;
        } else if ((c0 & 0xF8) == 0xF0) {
            if (i + 3 >= len || (s[i + 1] & 0xC0) != 0x80 ||
                (s[i + 2] & 0xC0) != 0x80 || (s[i + 3] & 0xC0) != 0x80) {
                det_set_err(err_buf, err_cap, "invalid UTF-8 byte sequence");
                return -1;
            }
            cp = ((uint32_t)(c0 & 0x07) << 18) |
                 ((uint32_t)(s[i + 1] & 0x3F) << 12) |
                 ((uint32_t)(s[i + 2] & 0x3F) << 6) |
                 (uint32_t)(s[i + 3] & 0x3F);
            if (cp < 0x10000 || cp > 0x10FFFF) {
                det_set_err(err_buf, err_cap, "invalid Unicode codepoint");
                return -1;
            }
            i += 4;
        } else {
            det_set_err(err_buf, err_cap, "invalid UTF-8 lead byte");
            return -1;
        }

        if (cp >= 0xD800 && cp <= 0xDFFF) {
            det_set_err(err_buf, err_cap, "UTF-16 surrogate codepoint not allowed");
            return -1;
        }

        utf16_units += (cp >= 0x10000) ? 2u : 1u;
        if (utf16_units > DETECT_MAX_UTF16_UNITS) {
            det_set_err(err_buf, err_cap, "text exceeds maximum length (%d UTF-16 code units)",
                        DETECT_MAX_UTF16_UNITS);
            return -1;
        }

        if (is_unicode_ws(cp)) {
            in_word = 0;
        } else if (!in_word) {
            in_word = 1;
            words++;
            if (words > DETECT_MAX_WORDS) {
                det_set_err(err_buf, err_cap, "text exceeds maximum word count (%d words)",
                            DETECT_MAX_WORDS);
                return -1;
            }
        }
    }

    if (words == 0) {
        det_set_err(err_buf, err_cap, "text must not be empty or whitespace-only");
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Exact FP32 Math Primitives (LayerNorm, erf GELU, NEON / Parallel GEMV)
 * ============================================================================ */

static void det_layernorm(const float *x, const float *w, const float *b, int d, float *out) {
    double sum = 0.0;
    for (int i = 0; i < d; i++) sum += (double)x[i];
    double mean = sum / (double)d;

    double var = 0.0;
    for (int i = 0; i < d; i++) {
        double diff = (double)x[i] - mean;
        var += diff * diff;
    }
    double inv_std = 1.0 / sqrt(var / (double)d + DETECT_LN_EPS);

    for (int i = 0; i < d; i++) {
        double norm = ((double)x[i] - mean) * inv_std;
        out[i] = (float)(norm * (double)w[i] + (double)b[i]);
    }
}

static inline float det_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

static inline float det_dot_f32(const float *a, const float *b, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc0);
#else
    float sum = 0.0f;
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

typedef struct {
    const float *w;
    const float *b;
    const float *x;
    float       *y;
    int          in_dim;
    int          r0;
    int          r1;
    int          act; /* 0 = none, 1 = gelu, 2 = tanh */
} DetGemvJob;

static void det_gemv_4rows(const float *w, const float *b, const float *x,
                           float *y, int in_dim, int r0, int r1, int act) {
    int r = r0;
#if defined(__ARM_NEON)
    for (; r + 4 <= r1; r += 4) {
        const float *w0 = w + (size_t)(r + 0) * (size_t)in_dim;
        const float *w1 = w + (size_t)(r + 1) * (size_t)in_dim;
        const float *w2 = w + (size_t)(r + 2) * (size_t)in_dim;
        const float *w3 = w + (size_t)(r + 3) * (size_t)in_dim;
        float32x4_t a0 = vdupq_n_f32(0.0f), a0b = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f), a1b = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a2b = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f), a3b = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 8 <= in_dim; i += 8) {
            float32x4_t xv0 = vld1q_f32(x + i);
            float32x4_t xv1 = vld1q_f32(x + i + 4);
            a0  = vfmaq_f32(a0,  vld1q_f32(w0 + i),     xv0);
            a0b = vfmaq_f32(a0b, vld1q_f32(w0 + i + 4), xv1);
            a1  = vfmaq_f32(a1,  vld1q_f32(w1 + i),     xv0);
            a1b = vfmaq_f32(a1b, vld1q_f32(w1 + i + 4), xv1);
            a2  = vfmaq_f32(a2,  vld1q_f32(w2 + i),     xv0);
            a2b = vfmaq_f32(a2b, vld1q_f32(w2 + i + 4), xv1);
            a3  = vfmaq_f32(a3,  vld1q_f32(w3 + i),     xv0);
            a3b = vfmaq_f32(a3b, vld1q_f32(w3 + i + 4), xv1);
        }
        a0 = vaddq_f32(a0, a0b);
        a1 = vaddq_f32(a1, a1b);
        a2 = vaddq_f32(a2, a2b);
        a3 = vaddq_f32(a3, a3b);
        for (; i + 4 <= in_dim; i += 4) {
            float32x4_t xv = vld1q_f32(x + i);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + i), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + i), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + i), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + i), xv);
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        for (; i < in_dim; i++) {
            float xv = x[i];
            s0 += w0[i] * xv; s1 += w1[i] * xv; s2 += w2[i] * xv; s3 += w3[i] * xv;
        }
        s0 += b[r + 0]; s1 += b[r + 1]; s2 += b[r + 2]; s3 += b[r + 3];
        if (act == 1) {
            s0 = det_gelu_erf(s0); s1 = det_gelu_erf(s1);
            s2 = det_gelu_erf(s2); s3 = det_gelu_erf(s3);
        } else if (act == 2) {
            s0 = tanhf(s0); s1 = tanhf(s1); s2 = tanhf(s2); s3 = tanhf(s3);
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
#endif
    for (; r < r1; r++) {
        float v = det_dot_f32(w + (size_t)r * (size_t)in_dim, x, in_dim) + b[r];
        if (act == 1)      v = det_gelu_erf(v);
        else if (act == 2) v = tanhf(v);
        y[r] = v;
    }
}

static void *det_gemv_worker(void *arg) {
    DetGemvJob *j = (DetGemvJob *)arg;
    det_gemv_4rows(j->w, j->b, j->x, j->y, j->in_dim, j->r0, j->r1, j->act);
    return NULL;
}

static void det_linear_act(const float *w, const float *b, const float *x,
                           int out_dim, int in_dim, int act, float *y) {
    const int k_threads = 8;
    if ((size_t)out_dim * (size_t)in_dim >= (size_t)1024 * 2048 && out_dim >= k_threads * 4) {
        pthread_t th[k_threads - 1];
        DetGemvJob jobs[k_threads];
        int chunk = (out_dim + k_threads - 1) / k_threads;
        int n_spawned = 0;
        for (int t = 0; t < k_threads; t++) {
            int r0 = t * chunk;
            int r1 = r0 + chunk;
            if (r1 > out_dim) r1 = out_dim;
            jobs[t].w = w; jobs[t].b = b; jobs[t].x = x; jobs[t].y = y;
            jobs[t].in_dim = in_dim; jobs[t].r0 = r0; jobs[t].r1 = r1; jobs[t].act = act;
            if (t > 0 && r0 < r1) {
                if (pthread_create(&th[n_spawned], NULL, det_gemv_worker, &jobs[t]) == 0) {
                    n_spawned++;
                } else {
                    det_gemv_worker(&jobs[t]);
                }
            }
        }
        det_gemv_worker(&jobs[0]);
        for (int t = 0; t < n_spawned; t++) {
            pthread_join(th[t], NULL);
        }
        return;
    }

    det_gemv_4rows(w, b, x, y, in_dim, 0, out_dim, act);
}

/* Weight-stationary tiled attention score worker:
 * Streams attn_l1_w [attn_mid, H] ONCE across all seq_len tokens (4 rows x 4 tokens in NEON),
 * fusing tanh + attn_l2_w accumulation into per-thread partial_scores[seq_len]. */
typedef struct {
    const TriPiDetector *det;
    const float         *h_ln_all;       /* [seq_len, H] */
    float               *partial_scores; /* [seq_len], zeroed by worker */
    int                  seq_len;
    int                  r0;
    int                  r1;
} DetAttnWSJob;

typedef struct {
    const TriPiDetector *det;
    const float         *h_all;
    float               *h_ln_all;
    int                  t0;
    int                  t1;
} DetLnJob;

static void *det_ln_worker(void *arg) {
    DetLnJob *j = (DetLnJob *)arg;
    int H = j->det->H;
    for (int t = j->t0; t < j->t1; t++) {
        det_layernorm(j->h_all + (size_t)t * (size_t)H, j->det->attn_ln_w, j->det->attn_ln_b,
                      H, j->h_ln_all + (size_t)t * (size_t)H);
    }
    return NULL;
}

static void *det_attn_ws_worker(void *arg) {
    DetAttnWSJob *j = (DetAttnWSJob *)arg;
    const TriPiDetector *d = j->det;
    int H = d->H;
    int L = j->seq_len;
    const float *W = d->attn_l1_w;
    const float *B = d->attn_l1_b;
    const float *W2 = d->attn_l2_w;
    const float *X = j->h_ln_all;
    float *ps = j->partial_scores;
    memset(ps, 0, (size_t)L * sizeof(float));

    /* Outer token-block tiling (BT=128 -> ~2 MB X slice stays L3-resident across all threads) */
    const int BT = 128;
    for (int t0 = 0; t0 < L; t0 += BT) {
        int t1 = (t0 + BT < L) ? (t0 + BT) : L;
        int r = j->r0;
#if defined(__ARM_NEON)
        for (; r + 4 <= j->r1; r += 4) {
            const float *w0 = W + (size_t)(r + 0) * (size_t)H;
            const float *w1 = W + (size_t)(r + 1) * (size_t)H;
            const float *w2 = W + (size_t)(r + 2) * (size_t)H;
            const float *w3 = W + (size_t)(r + 3) * (size_t)H;
            float b0 = B[r + 0], b1 = B[r + 1], b2 = B[r + 2], b3 = B[r + 3];
            float u0 = W2[r + 0], u1 = W2[r + 1], u2 = W2[r + 2], u3 = W2[r + 3];

            int t = t0;
            for (; t + 4 <= t1; t += 4) {
                const float *x0 = X + (size_t)(t + 0) * (size_t)H;
                const float *x1 = X + (size_t)(t + 1) * (size_t)H;
                const float *x2 = X + (size_t)(t + 2) * (size_t)H;
                const float *x3 = X + (size_t)(t + 3) * (size_t)H;
                float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 4 <= H; k += 4) {
                    float32x4_t wv0 = vld1q_f32(w0 + k);
                    float32x4_t wv1 = vld1q_f32(w1 + k);
                    float32x4_t wv2 = vld1q_f32(w2 + k);
                    float32x4_t wv3 = vld1q_f32(w3 + k);
                    float32x4_t xv0 = vld1q_f32(x0 + k);
                    float32x4_t xv1 = vld1q_f32(x1 + k);
                    float32x4_t xv2 = vld1q_f32(x2 + k);
                    float32x4_t xv3 = vld1q_f32(x3 + k);
                    c00 = vfmaq_f32(c00, wv0, xv0); c01 = vfmaq_f32(c01, wv0, xv1);
                    c02 = vfmaq_f32(c02, wv0, xv2); c03 = vfmaq_f32(c03, wv0, xv3);
                    c10 = vfmaq_f32(c10, wv1, xv0); c11 = vfmaq_f32(c11, wv1, xv1);
                    c12 = vfmaq_f32(c12, wv1, xv2); c13 = vfmaq_f32(c13, wv1, xv3);
                    c20 = vfmaq_f32(c20, wv2, xv0); c21 = vfmaq_f32(c21, wv2, xv1);
                    c22 = vfmaq_f32(c22, wv2, xv2); c23 = vfmaq_f32(c23, wv2, xv3);
                    c30 = vfmaq_f32(c30, wv3, xv0); c31 = vfmaq_f32(c31, wv3, xv1);
                    c32 = vfmaq_f32(c32, wv3, xv2); c33 = vfmaq_f32(c33, wv3, xv3);
                }
                float s00 = vaddvq_f32(c00), s01 = vaddvq_f32(c01), s02 = vaddvq_f32(c02), s03 = vaddvq_f32(c03);
                float s10 = vaddvq_f32(c10), s11 = vaddvq_f32(c11), s12 = vaddvq_f32(c12), s13 = vaddvq_f32(c13);
                float s20 = vaddvq_f32(c20), s21 = vaddvq_f32(c21), s22 = vaddvq_f32(c22), s23 = vaddvq_f32(c23);
                float s30 = vaddvq_f32(c30), s31 = vaddvq_f32(c31), s32 = vaddvq_f32(c32), s33 = vaddvq_f32(c33);
                for (; k < H; k++) {
                    float a0 = w0[k], a1 = w1[k], a2 = w2[k], a3 = w3[k];
                    float v0 = x0[k], v1 = x1[k], v2 = x2[k], v3 = x3[k];
                    s00 += a0 * v0; s01 += a0 * v1; s02 += a0 * v2; s03 += a0 * v3;
                    s10 += a1 * v0; s11 += a1 * v1; s12 += a1 * v2; s13 += a1 * v3;
                    s20 += a2 * v0; s21 += a2 * v1; s22 += a2 * v2; s23 += a2 * v3;
                    s30 += a3 * v0; s31 += a3 * v1; s32 += a3 * v2; s33 += a3 * v3;
                }
                ps[t + 0] += u0 * tanhf(s00 + b0) + u1 * tanhf(s10 + b1) + u2 * tanhf(s20 + b2) + u3 * tanhf(s30 + b3);
                ps[t + 1] += u0 * tanhf(s01 + b0) + u1 * tanhf(s11 + b1) + u2 * tanhf(s21 + b2) + u3 * tanhf(s31 + b3);
                ps[t + 2] += u0 * tanhf(s02 + b0) + u1 * tanhf(s12 + b1) + u2 * tanhf(s22 + b2) + u3 * tanhf(s32 + b3);
                ps[t + 3] += u0 * tanhf(s03 + b0) + u1 * tanhf(s13 + b1) + u2 * tanhf(s23 + b2) + u3 * tanhf(s33 + b3);
            }
            for (; t < t1; t++) {
                const float *xt = X + (size_t)t * (size_t)H;
                ps[t] += u0 * tanhf(det_dot_f32(w0, xt, H) + b0)
                       + u1 * tanhf(det_dot_f32(w1, xt, H) + b1)
                       + u2 * tanhf(det_dot_f32(w2, xt, H) + b2)
                       + u3 * tanhf(det_dot_f32(w3, xt, H) + b3);
            }
        }
#endif
        for (; r < j->r1; r++) {
            const float *wr = W + (size_t)r * (size_t)H;
            float br = B[r];
            float ur = W2[r];
            for (int t = t0; t < t1; t++) {
                const float *xt = X + (size_t)t * (size_t)H;
                ps[t] += ur * tanhf(det_dot_f32(wr, xt, H) + br);
            }
        }
    }
    return NULL;
}

int tripi_detect_forward_hidden(const TriPiDetector *det, const float *h_all, int seq_len,
                                float *out_gz5_logit, float *out_pg41_logit, float out_origin[3]) {
    if (!det || !h_all || seq_len <= 0 || !out_gz5_logit || !out_pg41_logit || !out_origin) {
        return -1;
    }

    int H = det->H;
    int M = det->attn_mid;
    float *h_ln_all = (float *)malloc((size_t)seq_len * (size_t)H * sizeof(float));
    float *scores = (float *)malloc((size_t)seq_len * sizeof(float));
    float *concat = (float *)calloc((size_t)3 * (size_t)H, sizeof(float));
    float *fuse_in = (float *)malloc((size_t)3 * (size_t)H * sizeof(float));
    float *fuse_mid = (float *)malloc((size_t)H * sizeof(float));
    float *feat = (float *)malloc((size_t)H * sizeof(float));
    int max_hmid = det->gz5_mid;
    if (det->pg41_mid > max_hmid) max_hmid = det->pg41_mid;
    if (det->origin_mid > max_hmid) max_hmid = det->origin_mid;
    float *head_tmp = (float *)malloc((size_t)max_hmid * sizeof(float));

    if (!h_ln_all || !scores || !concat || !fuse_in || !fuse_mid || !feat || !head_tmp) {
        free(h_ln_all); free(scores); free(concat); free(fuse_in); free(fuse_mid); free(feat); free(head_tmp);
        return -1;
    }

    /* 1. LayerNorm all tokens once (parallel for seq_len >= 64), then cache-tiled attention scoring */
    const int k_threads = 8;
    if (seq_len >= 64) {
        pthread_t lth[k_threads - 1];
        DetLnJob ljobs[k_threads];
        int lchunk = (seq_len + k_threads - 1) / k_threads;
        int ln_spawned = 0;
        for (int i = 0; i < k_threads; i++) {
            int t0 = i * lchunk;
            int t1 = t0 + lchunk;
            if (t1 > seq_len) t1 = seq_len;
            ljobs[i].det = det; ljobs[i].h_all = h_all; ljobs[i].h_ln_all = h_ln_all;
            ljobs[i].t0 = t0; ljobs[i].t1 = t1;
            if (i > 0 && t0 < t1) {
                if (pthread_create(&lth[ln_spawned], NULL, det_ln_worker, &ljobs[i]) == 0) {
                    ln_spawned++;
                } else {
                    det_ln_worker(&ljobs[i]);
                }
            }
        }
        det_ln_worker(&ljobs[0]);
        for (int i = 0; i < ln_spawned; i++) pthread_join(lth[i], NULL);
    } else {
        for (int t = 0; t < seq_len; t++) {
            det_layernorm(h_all + (size_t)t * (size_t)H, det->attn_ln_w, det->attn_ln_b,
                          H, h_ln_all + (size_t)t * (size_t)H);
        }
    }
    if ((size_t)seq_len * (size_t)H * (size_t)M >= (size_t)1024 * 1024 && M >= k_threads * 4) {
        float *partials = (float *)malloc((size_t)k_threads * (size_t)seq_len * sizeof(float));
        if (!partials) {
            free(h_ln_all); free(scores); free(concat); free(fuse_in); free(fuse_mid); free(feat); free(head_tmp);
            return -1;
        }
        pthread_t th[k_threads - 1];
        DetAttnWSJob jobs[k_threads];
        int chunk = (M + k_threads - 1) / k_threads;
        int n_spawned = 0;
        int active = 0;
        for (int i = 0; i < k_threads; i++) {
            int r0 = i * chunk;
            int r1 = r0 + chunk;
            if (r1 > M) r1 = M;
            jobs[i].det = det;
            jobs[i].h_ln_all = h_ln_all;
            jobs[i].partial_scores = partials + (size_t)i * (size_t)seq_len;
            jobs[i].seq_len = seq_len;
            jobs[i].r0 = r0;
            jobs[i].r1 = r1;
            if (r0 < r1) active++;
            if (i > 0 && r0 < r1) {
                if (pthread_create(&th[n_spawned], NULL, det_attn_ws_worker, &jobs[i]) == 0) {
                    n_spawned++;
                } else {
                    det_attn_ws_worker(&jobs[i]);
                }
            }
        }
        det_attn_ws_worker(&jobs[0]);
        for (int i = 0; i < n_spawned; i++) {
            pthread_join(th[i], NULL);
        }
        float b2 = det->attn_l2_b[0];
        for (int t = 0; t < seq_len; t++) {
            double s = (double)b2;
            for (int i = 0; i < active; i++) {
                s += (double)partials[(size_t)i * (size_t)seq_len + (size_t)t];
            }
            scores[t] = (float)s;
        }
        free(partials);
    } else {
        DetAttnWSJob job = { det, h_ln_all, scores, seq_len, 0, M };
        det_attn_ws_worker(&job);
        float b2 = det->attn_l2_b[0];
        for (int t = 0; t < seq_len; t++) scores[t] += b2;
    }
    free(h_ln_all);

    /* 2. Stable softmax over seq_len -> weighted attn_pool[0..H), mean_pool[H..2H), last_pool[2H..3H) */
    double max_s = (double)scores[0];
    for (int t = 1; t < seq_len; t++) {
        if ((double)scores[t] > max_s) max_s = (double)scores[t];
    }
    double sum_exp = 0.0;
    for (int t = 0; t < seq_len; t++) {
        double e = exp((double)scores[t] - max_s);
        scores[t] = (float)e;
        sum_exp += e;
    }
    double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / (double)seq_len);
    float *attn_pool = concat;
    float *mean_pool = concat + H;
    float *last_pool = concat + 2 * H;

    for (int t = 0; t < seq_len; t++) {
        float w_t = (float)((double)scores[t] * inv_sum);
        const float *ht = h_all + (size_t)t * (size_t)H;
        int c = 0;
#if defined(__ARM_NEON)
        float32x4_t wv = vdupq_n_f32(w_t);
        for (; c + 8 <= H; c += 8) {
            float32x4_t h0 = vld1q_f32(ht + c);
            float32x4_t h1 = vld1q_f32(ht + c + 4);
            vst1q_f32(attn_pool + c,     vfmaq_f32(vld1q_f32(attn_pool + c),     h0, wv));
            vst1q_f32(attn_pool + c + 4, vfmaq_f32(vld1q_f32(attn_pool + c + 4), h1, wv));
            vst1q_f32(mean_pool + c,     vaddq_f32(vld1q_f32(mean_pool + c),     h0));
            vst1q_f32(mean_pool + c + 4, vaddq_f32(vld1q_f32(mean_pool + c + 4), h1));
        }
#endif
        for (; c < H; c++) {
            attn_pool[c] += w_t * ht[c];
            mean_pool[c] += ht[c];
        }
    }
    float inv_len = 1.0f / (float)seq_len;
    for (int c = 0; c < H; c++) mean_pool[c] *= inv_len;
    memcpy(last_pool, h_all + (size_t)(seq_len - 1) * (size_t)H, (size_t)H * sizeof(float));

    /* 3. pool.fuse: LN(3H) -> Linear(3H->H) + erf GELU -> LN(H) */
    det_layernorm(concat, det->fuse_ln0_w, det->fuse_ln0_b, 3 * H, fuse_in);
    det_linear_act(det->fuse_l1_w, det->fuse_l1_b, fuse_in, H, 3 * H, 1 /* gelu */, fuse_mid);
    det_layernorm(fuse_mid, det->fuse_ln1_w, det->fuse_ln1_b, H, feat);

    /* 4. Three MLP heads: Linear(H->mid) + erf GELU -> Linear(mid->out) */
    det_linear_act(det->gz5_l1_w, det->gz5_l1_b, feat, det->gz5_mid, H, 1, head_tmp);
    *out_gz5_logit = det_dot_f32(det->gz5_l2_w, head_tmp, det->gz5_mid) + det->gz5_l2_b[0];

    det_linear_act(det->pg41_l1_w, det->pg41_l1_b, feat, det->pg41_mid, H, 1, head_tmp);
    *out_pg41_logit = det_dot_f32(det->pg41_l2_w, head_tmp, det->pg41_mid) + det->pg41_l2_b[0];

    det_linear_act(det->orig_l1_w, det->orig_l1_b, feat, det->origin_mid, H, 1, head_tmp);
    for (int r = 0; r < 3; r++) {
        out_origin[r] = det_dot_f32(det->orig_l2_w + (size_t)r * (size_t)det->origin_mid,
                                    head_tmp, det->origin_mid) + det->orig_l2_b[r];
    }

    free(scores);
    free(concat);
    free(fuse_in);
    free(fuse_mid);
    free(feat);
    free(head_tmp);
    return 0;
}

/* ============================================================================
 * Calibration, Scoring, and JSON Formatting
 * ============================================================================ */

static double det_sigmoid_clamped(double x) {
    if (x > 30.0) x = 30.0;
    if (x < -30.0) x = -30.0;
    return 1.0 / (1.0 + exp(-x));
}

void tripi_detect_calibrate(const TriPiDetectCalibration *cal,
                            float gz5_logit, float pg41_logit, const float origin_logits[3],
                            const char *raw_text, size_t raw_len,
                            const char *precision_tag, TriPiDetectResult *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));

    TriPiDetectCalibration def_cal;
    if (!cal) {
        tripi_detect_calibration_default(&def_cal);
        cal = &def_cal;
    }

    snprintf(out->model, sizeof(out->model), "%s", cal->model_id[0] ? cal->model_id : "dualdet-v3-9b");
    snprintf(out->precision, sizeof(out->precision), "%s",
             (precision_tag && precision_tag[0]) ? precision_tag : "unknown");

    double gz5  = (double)gz5_logit;
    double pg41 = (double)pg41_logit;
    out->gz5_logit  = gz5;
    out->pg41_logit = pg41;

    out->p_gz5_human  = det_sigmoid_clamped(cal->platt_gz5_a  * gz5  + cal->platt_gz5_b);
    out->p_pg41_human = det_sigmoid_clamped(cal->platt_pg41_a * pg41 + cal->platt_pg41_b);
    out->p_human      = (out->p_gz5_human < out->p_pg41_human) ? out->p_gz5_human : out->p_pg41_human;
    out->p_ai         = 1.0 - out->p_human;

    /* Clamped 3-way softmax for origin head */
    double o[3];
    for (int i = 0; i < 3; i++) {
        double v = origin_logits ? (double)origin_logits[i] : 0.0;
        if (v > 60.0) v = 60.0;
        if (v < -60.0) v = -60.0;
        o[i] = v;
    }
    double omax = o[0];
    if (o[1] > omax) omax = o[1];
    if (o[2] > omax) omax = o[2];
    double e0 = exp(o[0] - omax);
    double e1 = exp(o[1] - omax);
    double e2 = exp(o[2] - omax);
    double esum = e0 + e1 + e2;
    out->origin_probs[0] = e0 / esum;
    out->origin_probs[1] = e1 / esum;
    out->origin_probs[2] = e2 / esum;
    out->p_origin_human  = out->origin_probs[0];

    out->passes_gz5  = (gz5  >= cal->tau_gz5);
    out->passes_pg41 = (pg41 >= cal->tau_pg41);
    out->passes_both = (out->passes_gz5 && out->passes_pg41);

    if (out->p_human >= DETECT_HUMAN_THRESH) {
        snprintf(out->label, sizeof(out->label), "human");
    } else if (out->p_human <= DETECT_AI_THRESH) {
        snprintf(out->label, sizeof(out->label), "ai");
    } else {
        snprintf(out->label, sizeof(out->label), "mixed");
    }

    /* SHA-256 of raw unstripped UTF-8 input */
    tripi_sha256_bytes_hex(raw_text ? raw_text : "", raw_text ? raw_len : 0, out->text_sha256);
}

#ifndef TRIPI_DETECT_STANDALONE
int tripi_detect_score_text(struct TriPiEngine *eng, const TriPiDetector *det,
                            const char *text, size_t text_len,
                            const char *precision_tag,
                            TriPiDetectResult *out, char *err_buf, size_t err_cap) {
    if (!eng || !det || !out) {
        det_set_err(err_buf, err_cap, "tripi_detect: invalid arguments");
        return -1;
    }
    if (tripi_detect_validate_text(text, text_len, err_buf, err_cap) != 0) {
        return -1;
    }

    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);
    if (info.H != det->H) {
        det_set_err(err_buf, err_cap, "tripi_detect: engine H=%d != detector H=%d", info.H, det->H);
        return -1;
    }

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    if (!tok) {
        det_set_err(err_buf, err_cap, "tripi_detect: engine has no tokenizer");
        return -1;
    }

    /* Trim leading/trailing ASCII whitespace before tokenization (text_sha256 uses raw text) */
    size_t s0 = 0, s1 = text_len;
    while (s0 < s1 && isspace((unsigned char)text[s0])) s0++;
    while (s1 > s0 && isspace((unsigned char)text[s1 - 1])) s1--;
    const char *clean = (s1 > s0) ? (text + s0) : "empty";
    size_t clean_len  = (s1 > s0) ? (s1 - s0)   : 5;

    int32_t *raw_ids = NULL;
    int32_t n_raw = tripi_tok_encode(tok, clean, clean_len, /*add_bos=*/0, /*allow_special=*/false, &raw_ids);
    if (n_raw < 0) {
        det_set_err(err_buf, err_cap, "tripi_detect: tokenization failed");
        return -1;
    }

    int max_body = det->cal.max_len > 1 ? (det->cal.max_len - 1) : 1;
    int n_body = (n_raw > max_body) ? max_body : n_raw;
    int L = n_body + 1;

    int32_t *seq = (int32_t *)malloc((size_t)L * sizeof(int32_t));
    if (!seq) {
        free(raw_ids);
        det_set_err(err_buf, err_cap, "tripi_detect: OOM allocating token buffer");
        return -1;
    }
    if (n_body > 0) memcpy(seq, raw_ids, (size_t)n_body * sizeof(int32_t));
    free(raw_ids);
    seq[n_body] = (det->cal.eos_id >= 0) ? det->cal.eos_id : tripi_tok_eos_id(tok);

    float *h_all = NULL;
    if (posix_memalign((void **)&h_all, 64, (size_t)L * (size_t)det->H * sizeof(float)) != 0 || !h_all) {
        free(seq);
        det_set_err(err_buf, err_cap, "tripi_detect: OOM allocating hidden states (%d x %d)", L, det->H);
        return -1;
    }

    tripi_engine_reset(eng);
    double t0 = det_now_ms();
    int rc = tripi_engine_prefill_all_h_ex(eng, seq, L, 0, h_all);
    double t1 = det_now_ms();
    free(seq);
    if (rc != 0) {
        free(h_all);
        det_set_err(err_buf, err_cap, "tripi_detect: backbone prefill failed (rc=%d)", rc);
        return -1;
    }

    float gz5_logit = 0.0f, pg41_logit = 0.0f, origin_logits[3] = {0.0f, 0.0f, 0.0f};
    double t2 = det_now_ms();
    rc = tripi_detect_forward_hidden(det, h_all, L, &gz5_logit, &pg41_logit, origin_logits);
    double t3 = det_now_ms();
    free(h_all);
    if (rc != 0) {
        det_set_err(err_buf, err_cap, "tripi_detect: pool/head forward failed");
        return -1;
    }

    tripi_detect_calibrate(&det->cal, gz5_logit, pg41_logit, origin_logits,
                           text, text_len, precision_tag, out);
    out->n_tokens   = L;
    out->prefill_ms = t1 - t0;
    out->head_ms    = t3 - t2;
    return 0;
}
#endif /* TRIPI_DETECT_STANDALONE */

static double round4(double v) {
    return floor(v * 10000.0 + 0.5) / 10000.0;
}

void tripi_detect_format_json(TriPiJsonBuf *jb, const TriPiDetectResult *r, bool include_stats) {
    if (!jb || !r) return;
    tripi_jb_puts(jb, "{\"model\":");
    tripi_jb_cstr(jb, r->model);
    tripi_jb_puts(jb, ",\"precision\":");
    tripi_jb_cstr(jb, r->precision);
    tripi_jb_puts(jb, ",\"label\":");
    tripi_jb_cstr(jb, r->label);
    tripi_jb_printf(jb, ",\"p_human\":%.4f,\"p_ai\":%.4f,\"p_gz5_human\":%.4f,\"p_pg41_human\":%.4f,\"p_origin_human\":%.4f",
                    round4(r->p_human), round4(r->p_ai),
                    round4(r->p_gz5_human), round4(r->p_pg41_human), round4(r->p_origin_human));
    tripi_jb_printf(jb, ",\"origin_probs\":{\"human\":%.4f,\"raw_ai\":%.4f,\"humanized_ai\":%.4f}",
                    round4(r->origin_probs[0]), round4(r->origin_probs[1]), round4(r->origin_probs[2]));
    tripi_jb_printf(jb, ",\"passes_gz5\":%s,\"passes_pg41\":%s,\"passes_both\":%s",
                    r->passes_gz5 ? "true" : "false",
                    r->passes_pg41 ? "true" : "false",
                    r->passes_both ? "true" : "false");
    tripi_jb_printf(jb, ",\"gz5_logit\":%.4f,\"pg41_logit\":%.4f",
                    round4(r->gz5_logit), round4(r->pg41_logit));
    tripi_jb_puts(jb, ",\"text_sha256\":");
    tripi_jb_cstr(jb, r->text_sha256);
    if (include_stats) {
        tripi_jb_printf(jb, ",\"n_tokens\":%d,\"prefill_ms\":%.2f,\"head_ms\":%.2f",
                        r->n_tokens, r->prefill_ms, r->head_ms);
    }
    tripi_jb_putc(jb, '}');
}
