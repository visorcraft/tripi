/*
 * test_metrics_unit.c - Host-native ASan+UBSan+LSan AND TSan verification suite for
 *                       Wave 3 Task H3 (csrc/tripi_metrics.{h,c}).
 *
 * Covers:
 *   1. Strict Prometheus 0.0.4 text exposition format parser + negative self-tests.
 *   2. Fixed-snapshot golden verification, optional build_revision omission/inclusion,
 *      Prometheus label escaping (\\, \", \n), deterministic ordering, and exact snprintf
 *      overflow required-size reporting.
 *   3. Exact histogram bucket boundaries (standard 13 + ITL 12 + +Inf), exact _sum/_count,
 *      and NaN/+Inf/-Inf/negative observation rejection.
 *   4. Single-observation guard across OpenAI/Ollama/Anthropic/Gemini adapters (zero double
 *      counting), transport vs inference outcome separation, inference vs wire timing, and
 *      true committed ITL vs wire chunk intervals.
 *   5. Bounded cardinality stress under 250+ model catalog churns and 100+ raw/secret URLs.
 *   6. Extensible S5 model-slot lifecycle gauges and legacy JSON /metrics compatibility.
 *   7. Multi-threaded writer + concurrent scrape TSan stress test.
 *   8. Opt-in OTLP/HTTP JSON trace exporter: tracing OFF vs ON against BOTH a live local
 *      loopback mock collector (verifying OTLP JSON schema & prompt/secret redaction) AND
 *      a deliberately stalled loopback socket (verifying zero inference blocking, bounded
 *      queue backpressure, tripi_otel_spans_dropped_total, and bounded shutdown).
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "tripi_json.h"
#include "tripi_metrics.h"
#include "tripi_version.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        exit(1); \
    } \
} while (0)

#define CHECKF(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, __VA_ARGS__); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Strict Prometheus 0.0.4 Text Exposition Validator
 * ============================================================================ */

typedef enum {
    PROM_TYPE_UNKNOWN = 0,
    PROM_TYPE_COUNTER = 1,
    PROM_TYPE_GAUGE   = 2,
    PROM_TYPE_HIST    = 3,
} PromType;

typedef struct {
    char     name[128];
    bool     has_help;
    bool     has_type;
    PromType type;
    /* Histogram tracking */
    bool     seen_bucket;
    bool     seen_inf;
    bool     seen_sum;
    bool     seen_count;
    double   prev_le;
    uint64_t prev_bucket_val;
    uint64_t inf_bucket_val;
    uint64_t count_val;
    double   sum_val;
} PromFamily;

typedef struct {
    PromFamily families[256];
    size_t     n_families;
    char     **sample_keys;
    size_t     n_sample_keys;
    size_t     cap_sample_keys;
    size_t     total_samples;
} PromParseState;

static void prom_state_free(PromParseState *st) {
    for (size_t i = 0u; i < st->n_sample_keys; i++) free(st->sample_keys[i]);
    free(st->sample_keys);
    memset(st, 0, sizeof(*st));
}

static bool valid_metric_name(const char *s, size_t n) {
    if (n == 0u) return false;
    unsigned char c0 = (unsigned char)s[0];
    if (!(isalpha(c0) || c0 == '_' || c0 == ':')) return false;
    for (size_t i = 1u; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!(isalnum(c) || c == '_' || c == ':')) return false;
    }
    return true;
}

static bool valid_label_name(const char *s, size_t n) {
    if (n == 0u) return false;
    unsigned char c0 = (unsigned char)s[0];
    if (!(isalpha(c0) || c0 == '_')) return false;
    for (size_t i = 1u; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!(isalnum(c) || c == '_')) return false;
    }
    return true;
}

static PromFamily *prom_find_or_add_family(PromParseState *st, const char *name, bool create) {
    for (size_t i = 0u; i < st->n_families; i++) {
        if (strcmp(st->families[i].name, name) == 0) return &st->families[i];
    }
    if (!create || st->n_families >= 256u) return NULL;
    PromFamily *f = &st->families[st->n_families++];
    memset(f, 0, sizeof(*f));
    strncpy(f->name, name, sizeof(f->name) - 1u);
    f->prev_le = -1.0;
    return f;
}

static bool prom_record_sample_key(PromParseState *st, const char *key, size_t klen) {
    for (size_t i = 0u; i < st->n_sample_keys; i++) {
        if (strlen(st->sample_keys[i]) == klen && memcmp(st->sample_keys[i], key, klen) == 0) {
            return false; /* duplicate sample! */
        }
    }
    if (st->n_sample_keys >= st->cap_sample_keys) {
        size_t ncap = st->cap_sample_keys ? st->cap_sample_keys * 2u : 256u;
        char **nv = (char **)realloc(st->sample_keys, ncap * sizeof(char *));
        if (!nv) return false;
        st->sample_keys     = nv;
        st->cap_sample_keys = ncap;
    }
    char *copy = (char *)malloc(klen + 1u);
    if (!copy) return false;
    memcpy(copy, key, klen);
    copy[klen] = '\0';
    st->sample_keys[st->n_sample_keys++] = copy;
    return true;
}

static bool ends_with(const char *s, size_t slen, const char *sfx) {
    size_t flen = strlen(sfx);
    return slen > flen && memcmp(s + slen - flen, sfx, flen) == 0;
}

/* Returns 0 on strictly valid Prometheus 0.0.4 payload, -1 with diagnostic in err_buf. */
static int validate_prometheus_text(const char *text, size_t len,
                                    const char *const *forbidden, size_t n_forbidden,
                                    char *err_buf, size_t err_cap,
                                    size_t *out_families, size_t *out_samples) {
    if (!text || len == 0u) {
        snprintf(err_buf, err_cap, "empty prometheus payload");
        return -1;
    }
    if (text[len - 1u] != '\n') {
        snprintf(err_buf, err_cap, "missing trailing newline");
        return -1;
    }
    if (memchr(text, '\r', len) != NULL) {
        snprintf(err_buf, err_cap, "unexpected CR byte in prometheus text");
        return -1;
    }
    for (size_t i = 0u; i < n_forbidden; i++) {
        if (forbidden[i] && forbidden[i][0] && strstr(text, forbidden[i]) != NULL) {
            snprintf(err_buf, err_cap, "forbidden substring leaked: '%s'", forbidden[i]);
            return -1;
        }
    }

    PromParseState st;
    memset(&st, 0, sizeof(st));

    const char *p = text;
    const char *end = text + len;
    size_t lineno = 0u;
    int rc = 0;

    while (p < end) {
        lineno++;
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        if (!nl) {
            snprintf(err_buf, err_cap, "line %zu: unterminated line", lineno);
            rc = -1;
            break;
        }
        size_t llen = (size_t)(nl - p);
        if (llen == 0u) {
            p = nl + 1;
            continue;
        }

        if (p[0] == '#') {
            if (llen >= 7u && memcmp(p, "# HELP ", 7u) == 0) {
                const char *s = p + 7;
                const char *sp = (const char *)memchr(s, ' ', (size_t)(nl - s));
                if (!sp || sp == s) {
                    snprintf(err_buf, err_cap, "line %zu: malformed # HELP", lineno);
                    rc = -1;
                    break;
                }
                size_t nlen = (size_t)(sp - s);
                if (!valid_metric_name(s, nlen) || nlen >= 128u) {
                    snprintf(err_buf, err_cap, "line %zu: invalid metric name in # HELP", lineno);
                    rc = -1;
                    break;
                }
                char mname[128];
                memcpy(mname, s, nlen);
                mname[nlen] = '\0';
                PromFamily *f = prom_find_or_add_family(&st, mname, true);
                if (!f || f->has_help) {
                    snprintf(err_buf, err_cap, "line %zu: duplicate # HELP for %s", lineno, mname);
                    rc = -1;
                    break;
                }
                f->has_help = true;
            } else if (llen >= 7u && memcmp(p, "# TYPE ", 7u) == 0) {
                const char *s = p + 7;
                const char *sp = (const char *)memchr(s, ' ', (size_t)(nl - s));
                if (!sp || sp == s) {
                    snprintf(err_buf, err_cap, "line %zu: malformed # TYPE", lineno);
                    rc = -1;
                    break;
                }
                size_t nlen = (size_t)(sp - s);
                if (!valid_metric_name(s, nlen) || nlen >= 128u) {
                    snprintf(err_buf, err_cap, "line %zu: invalid metric name in # TYPE", lineno);
                    rc = -1;
                    break;
                }
                char mname[128];
                memcpy(mname, s, nlen);
                mname[nlen] = '\0';
                const char *tstr = sp + 1;
                size_t tlen = (size_t)(nl - tstr);
                PromType pt = PROM_TYPE_UNKNOWN;
                if (tlen == 7u && memcmp(tstr, "counter", 7u) == 0) pt = PROM_TYPE_COUNTER;
                else if (tlen == 5u && memcmp(tstr, "gauge", 5u) == 0) pt = PROM_TYPE_GAUGE;
                else if (tlen == 9u && memcmp(tstr, "histogram", 9u) == 0) pt = PROM_TYPE_HIST;
                else {
                    snprintf(err_buf, err_cap, "line %zu: unsupported # TYPE '%.*s'", lineno, (int)tlen, tstr);
                    rc = -1;
                    break;
                }
                PromFamily *f = prom_find_or_add_family(&st, mname, true);
                if (!f || f->has_type) {
                    snprintf(err_buf, err_cap, "line %zu: duplicate # TYPE for %s", lineno, mname);
                    rc = -1;
                    break;
                }
                f->has_type = true;
                f->type     = pt;
            }
            p = nl + 1;
            continue;
        }

        /* Sample line: <metric_name>[{labels}] <value> */
        const char *cur = p;
        while (cur < nl && *cur != '{' && *cur != ' ') cur++;
        size_t sname_len = (size_t)(cur - p);
        if (!valid_metric_name(p, sname_len) || sname_len >= 128u) {
            snprintf(err_buf, err_cap, "line %zu: invalid sample metric name", lineno);
            rc = -1;
            break;
        }
        char sname[128];
        memcpy(sname, p, sname_len);
        sname[sname_len] = '\0';

        /* Parse optional label set */
        bool has_le = false;
        char le_val[64];
        le_val[0] = '\0';
        const char *sample_key_end = cur;

        if (cur < nl && *cur == '{') {
            cur++;
            char seen_lkeys[16][64];
            size_t n_lkeys = 0u;
            bool expect_more = false;
            while (cur < nl && *cur != '}') {
                const char *lk_start = cur;
                while (cur < nl && *cur != '=' && *cur != '}' && *cur != ',') cur++;
                size_t lk_len = (size_t)(cur - lk_start);
                if (!valid_label_name(lk_start, lk_len) || lk_len >= 64u || cur >= nl || *cur != '=') {
                    snprintf(err_buf, err_cap, "line %zu: invalid label key", lineno);
                    rc = -1;
                    break;
                }
                char lk[64];
                memcpy(lk, lk_start, lk_len);
                lk[lk_len] = '\0';
                for (size_t i = 0u; i < n_lkeys; i++) {
                    if (strcmp(seen_lkeys[i], lk) == 0) {
                        snprintf(err_buf, err_cap, "line %zu: duplicate label '%s'", lineno, lk);
                        rc = -1;
                        break;
                    }
                }
                if (rc != 0) break;
                if (n_lkeys < 16u) strcpy(seen_lkeys[n_lkeys++], lk);

                cur++; /* skip '=' */
                if (cur >= nl || *cur != '"') {
                    snprintf(err_buf, err_cap, "line %zu: label value missing opening quote", lineno);
                    rc = -1;
                    break;
                }
                cur++; /* skip '"' */
                char lval[256];
                size_t lpos = 0u;
                bool closed = false;
                while (cur < nl) {
                    if (*cur == '"') {
                        closed = true;
                        cur++;
                        break;
                    }
                    if (*cur == '\\') {
                        cur++;
                        if (cur >= nl || (*cur != '\\' && *cur != '"' && *cur != 'n')) {
                            snprintf(err_buf, err_cap, "line %zu: invalid escape in label value", lineno);
                            rc = -1;
                            break;
                        }
                        if (lpos + 2u < sizeof(lval)) {
                            lval[lpos++] = '\\';
                            lval[lpos++] = *cur;
                        }
                        cur++;
                    } else {
                        if (lpos + 1u < sizeof(lval)) lval[lpos++] = *cur;
                        cur++;
                    }
                }
                if (rc != 0) break;
                if (!closed) {
                    snprintf(err_buf, err_cap, "line %zu: unterminated label value", lineno);
                    rc = -1;
                    break;
                }
                lval[lpos] = '\0';
                if (strcmp(lk, "le") == 0) {
                    has_le = true;
                    strncpy(le_val, lval, sizeof(le_val) - 1u);
                    le_val[sizeof(le_val) - 1u] = '\0';
                }
                expect_more = false;
                if (cur < nl && *cur == ',') {
                    cur++;
                    expect_more = true;
                } else if (cur < nl && *cur != '}') {
                    snprintf(err_buf, err_cap, "line %zu: unexpected char after label value", lineno);
                    rc = -1;
                    break;
                }
            }
            if (rc != 0) break;
            if (expect_more || cur >= nl || *cur != '}') {
                snprintf(err_buf, err_cap, "line %zu: malformed closing brace in labels", lineno);
                rc = -1;
                break;
            }
            cur++; /* skip '}' */
            sample_key_end = cur;
        }

        if (cur >= nl || *cur != ' ') {
            snprintf(err_buf, err_cap, "line %zu: missing space before sample value", lineno);
            rc = -1;
            break;
        }
        if (!prom_record_sample_key(&st, p, (size_t)(sample_key_end - p))) {
            snprintf(err_buf, err_cap, "line %zu: duplicate sample key '%.*s'",
                     lineno, (int)(sample_key_end - p), p);
            rc = -1;
            break;
        }

        cur++; /* skip ' ' */
        size_t vlen = (size_t)(nl - cur);
        if (vlen == 0u || vlen >= 64u) {
            snprintf(err_buf, err_cap, "line %zu: missing or oversized value", lineno);
            rc = -1;
            break;
        }
        char vstr[64];
        memcpy(vstr, cur, vlen);
        vstr[vlen] = '\0';
        for (size_t i = 0u; i < vlen; i++) {
            if (isalpha((unsigned char)vstr[i]) && vstr[i] != 'e' && vstr[i] != 'E') {
                snprintf(err_buf, err_cap, "line %zu: non-finite or alphabetic value '%s'", lineno, vstr);
                rc = -1;
                break;
            }
        }
        if (rc != 0) break;
        char *vend = NULL;
        double dval = strtod(vstr, &vend);
        if (!vend || *vend != '\0' || !isfinite(dval)) {
            snprintf(err_buf, err_cap, "line %zu: unparseable/non-finite value '%s'", lineno, vstr);
            rc = -1;
            break;
        }

        /* Match sample to declared family and enforce histogram invariants */
        PromFamily *fam = prom_find_or_add_family(&st, sname, false);
        int hist_kind = 0; /* 1=bucket, 2=sum, 3=count */
        if (!fam) {
            char base[128];
            if (ends_with(sname, sname_len, "_bucket")) {
                size_t blen = sname_len - 7u;
                memcpy(base, sname, blen);
                base[blen] = '\0';
                fam = prom_find_or_add_family(&st, base, false);
                hist_kind = 1;
            } else if (ends_with(sname, sname_len, "_sum")) {
                size_t blen = sname_len - 4u;
                memcpy(base, sname, blen);
                base[blen] = '\0';
                fam = prom_find_or_add_family(&st, base, false);
                hist_kind = 2;
            } else if (ends_with(sname, sname_len, "_count")) {
                size_t blen = sname_len - 6u;
                memcpy(base, sname, blen);
                base[blen] = '\0';
                fam = prom_find_or_add_family(&st, base, false);
                hist_kind = 3;
            }
        }
        if (!fam || !fam->has_help || !fam->has_type) {
            snprintf(err_buf, err_cap, "line %zu: sample '%s' missing prior # HELP / # TYPE", lineno, sname);
            rc = -1;
            break;
        }
        if (fam->type == PROM_TYPE_HIST) {
            if (hist_kind == 1) {
                if (!has_le) {
                    snprintf(err_buf, err_cap, "line %zu: histogram bucket missing 'le'", lineno);
                    rc = -1;
                    break;
                }
                uint64_t bcnt = (uint64_t)strtoull(vstr, NULL, 10);
                if (fam->seen_bucket && bcnt < fam->prev_bucket_val) {
                    snprintf(err_buf, err_cap, "line %zu: non-monotonic histogram bucket %llu < %llu",
                             lineno, (unsigned long long)bcnt, (unsigned long long)fam->prev_bucket_val);
                    rc = -1;
                    break;
                }
                if (strcmp(le_val, "+Inf") == 0) {
                    fam->seen_inf       = true;
                    fam->inf_bucket_val = bcnt;
                } else {
                    if (fam->seen_inf) {
                        snprintf(err_buf, err_cap, "line %zu: finite bucket after +Inf", lineno);
                        rc = -1;
                        break;
                    }
                    char *le_end = NULL;
                    double le_num = strtod(le_val, &le_end);
                    if (!le_end || *le_end != '\0' || !isfinite(le_num) || le_num <= fam->prev_le) {
                        snprintf(err_buf, err_cap, "line %zu: invalid/non-increasing le='%s'", lineno, le_val);
                        rc = -1;
                        break;
                    }
                    fam->prev_le = le_num;
                }
                fam->seen_bucket     = true;
                fam->prev_bucket_val = bcnt;
            } else if (hist_kind == 2) {
                if (dval < 0.0) {
                    snprintf(err_buf, err_cap, "line %zu: negative histogram _sum", lineno);
                    rc = -1;
                    break;
                }
                fam->seen_sum = true;
                fam->sum_val  = dval;
            } else if (hist_kind == 3) {
                fam->seen_count = true;
                fam->count_val  = (uint64_t)strtoull(vstr, NULL, 10);
            } else {
                snprintf(err_buf, err_cap, "line %zu: invalid sample suffix for histogram '%s'", lineno, sname);
                rc = -1;
                break;
            }
        }

        st.total_samples++;
        p = nl + 1;
    }

    if (rc == 0) {
        for (size_t i = 0u; i < st.n_families; i++) {
            PromFamily *f = &st.families[i];
            if (!f->has_help || !f->has_type) {
                snprintf(err_buf, err_cap, "family '%s' missing # HELP or # TYPE", f->name);
                rc = -1;
                break;
            }
            if (f->type == PROM_TYPE_HIST) {
                if (!f->seen_inf || !f->seen_sum || !f->seen_count) {
                    snprintf(err_buf, err_cap, "histogram '%s' incomplete (missing +Inf/_sum/_count)", f->name);
                    rc = -1;
                    break;
                }
                if (f->inf_bucket_val != f->count_val) {
                    snprintf(err_buf, err_cap, "histogram '%s' +Inf (%llu) != _count (%llu)",
                             f->name, (unsigned long long)f->inf_bucket_val,
                             (unsigned long long)f->count_val);
                    rc = -1;
                    break;
                }
            }
        }
    }

    if (out_families) *out_families = st.n_families;
    if (out_samples)  *out_samples  = st.total_samples;
    prom_state_free(&st);
    return rc;
}

static char *format_prom_alloc(const TriPiMetricsSnapshot *snap, size_t *out_len) {
    size_t need = tripi_metrics_format_prometheus(snap, NULL, 0u);
    char *buf = (char *)malloc(need + 1u);
    CHECK(buf != NULL, "oom prom");
    size_t wrote = tripi_metrics_format_prometheus(snap, buf, need + 1u);
    CHECK(wrote == need, "prom format returned exact length");
    CHECK(buf[need] == '\0', "prom NUL terminated");
    if (out_len) *out_len = need;
    return buf;
}

static void assert_prom_valid(const char *prom, size_t len,
                              const char *const *forbidden, size_t n_forbidden) {
    char err[256];
    err[0] = '\0';
    size_t nf = 0u, ns = 0u;
    int rc = validate_prometheus_text(prom, len, forbidden, n_forbidden, err, sizeof(err), &nf, &ns);
    CHECKF(rc == 0, "prometheus validation failed: %s", err);
    CHECK(nf > 0u && ns > 0u, "non-empty families and samples");
}

/* ============================================================================
 * Test 0: Prometheus Validator Negative Self-Tests
 * ============================================================================ */

static void test_prometheus_validator_negative(void) {
    char err[256];
    const char *bad_cases[] = {
        /* 1. Missing # HELP */
        "# TYPE foo counter\nfoo 1\n",
        /* 2. NaN value */
        "# HELP foo test\n# TYPE foo gauge\nfoo NaN\n",
        /* 3. Non-monotonic histogram buckets */
        "# HELP h test\n# TYPE h histogram\nh_bucket{le=\"0.1\"} 5\nh_bucket{le=\"+Inf\"} 4\nh_sum 1\nh_count 4\n",
        /* 4. +Inf != _count */
        "# HELP h test\n# TYPE h histogram\nh_bucket{le=\"0.1\"} 2\nh_bucket{le=\"+Inf\"} 2\nh_sum 0.1\nh_count 3\n",
        /* 5. Bad escape in label */
        "# HELP foo test\n# TYPE foo counter\nfoo{a=\"bad\\x\"} 1\n",
        /* 6. Duplicate sample */
        "# HELP foo test\n# TYPE foo counter\nfoo{a=\"1\"} 1\nfoo{a=\"1\"} 2\n",
    };
    for (size_t i = 0u; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
        int rc = validate_prometheus_text(bad_cases[i], strlen(bad_cases[i]),
                                          NULL, 0u, err, sizeof(err), NULL, NULL);
        CHECKF(rc != 0, "validator should have rejected bad case %zu", i);
    }
    printf("  [PASS] test_prometheus_validator_negative (6 negative cases rejected)\n");
}

/* ============================================================================
 * Test 1: Fixed-Snapshot Golden, Build Revision, Label Escaping & Overflow
 * ============================================================================ */

static void test_fixed_snapshot_golden_and_overflow(void) {
    /* 1A. Build revision omitted when NULL or empty */
    TriPiMetricsConfig cfg0;
    tripi_metrics_config_default(&cfg0);
    cfg0.start_mono_ns = 1000000000ULL;
    TriPiMetrics *m0 = tripi_metrics_create(&cfg0);
    CHECK(m0 != NULL, "metrics create default");

    TriPiMetricsSnapshot s0;
    tripi_metrics_snapshot_at_ns(m0, 2500000000ULL, &s0);
    CHECK(!s0.has_build_revision, "no build revision when omitted");
    size_t len0 = 0u;
    char *p0 = format_prom_alloc(&s0, &len0);
    assert_prom_valid(p0, len0, NULL, 0u);
    char expected_build[128];
    snprintf(expected_build, sizeof(expected_build),
             "tripi_build_info{version=\"%s\"} 1\n", TRIPI_VERSION);
    CHECK(strstr(p0, expected_build) != NULL, "build_info without revision label");
    CHECK(strstr(p0, "revision=\"") == NULL, "revision label absent when not supplied");
    CHECK(strstr(p0, "tripi_process_uptime_seconds 1.5\n") != NULL, "exact uptime 1.5s");
    free(p0);
    tripi_metrics_destroy(m0);

    /* 1B. Explicit label escaping unit test + snprintf overflow semantics */
    const char *raw_lbl = "qwen\"4\\slash\nnewline\rctrl";
    size_t esc_need = tripi_metrics_escape_prom_label(raw_lbl, NULL, 0u);
    const char *esc_exp = "qwen\\\"4\\\\slash\\nnewline_ctrl";
    CHECK(esc_need == strlen(esc_exp), "escape required size matches");
    char esc_small[12];
    memset(esc_small, 0x5a, sizeof(esc_small));
    size_t r_small = tripi_metrics_escape_prom_label(raw_lbl, esc_small, 8u);
    CHECK(r_small == esc_need, "escape overflow reports exact required length");
    CHECK(esc_small[7] == '\0', "escape NUL-terminated at cap-1");
    CHECK(esc_small[8] == 0x5a, "escape did not overwrite past cap");
    char esc_full[64];
    size_t r_full = tripi_metrics_escape_prom_label(raw_lbl, esc_full, sizeof(esc_full));
    CHECK(r_full == esc_need && strcmp(esc_full, esc_exp) == 0, "exact escaped label string");

    /* 1C. Fixed snapshot with build_revision containing escapable chars + rich golden check */
    TriPiMetricsConfig cfg1;
    tripi_metrics_config_default(&cfg1);
    cfg1.build_revision = "rev\"a\\b\nc";
    cfg1.start_mono_ns  = 10000000000ULL;
    cfg1.server_ram_budget_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    TriPiMetrics *m1 = tripi_metrics_create(&cfg1);
    CHECK(m1 != NULL, "metrics create with revision");

    TriPiMetricsGuard g;
    tripi_metrics_guard_begin_at_ns(&g, m1, "/v1/chat/completions",
                                    TRIPI_METRICS_API_OPENAI, "req-golden-1",
                                    11000000000ULL, 1700000000000000000ULL);
    tripi_metrics_guard_set_model(&g, "gemma-4-e2b");
    tripi_metrics_guard_on_enqueue_at_ns(&g, 11010000000ULL);
    tripi_metrics_guard_on_admit_at_ns(&g, 11035000000ULL);        /* queue_wait = 0.025s */
    tripi_metrics_guard_on_prefill_start_at_ns(&g, 11040000000ULL);
    tripi_metrics_guard_on_first_token_at_ns(&g, 11140000000ULL);  /* prefill = 0.1s, infer_ttft = 0.13s */
    tripi_metrics_guard_on_wire_chunk_at_ns(&g, 64u, 11150000000ULL); /* wire_ttft = 0.15s */
    tripi_metrics_guard_on_committed_tokens_at_ns(&g, 1u, 11155000000ULL); /* ITL = 0.015s */
    tripi_metrics_guard_on_wire_chunk_at_ns(&g, 48u, 11175000000ULL); /* chunk = 0.025s */
    TriPiMetricsInferResult ir;
    memset(&ir, 0, sizeof(ir));
    ir.outcome = TRIPI_METRICS_INFER_OK;
    ir.prompt_tokens = 128u;
    ir.generated_tokens = 2u;
    ir.cached_tokens = 64u;
    ir.spec_drafted_tokens = 4u;
    ir.spec_accepted_tokens = 3u;
    ir.spec_committed_tokens = 4u;
    ir.spec_passes = 2u;
    ir.pp_tps = 500.0;
    ir.dec_tps = 40.0;
    ir.count_in_tps_avg = true;
    CHECK(tripi_metrics_guard_on_infer_complete_at_ns(&g, &ir, 11235000000ULL), "infer complete");
    CHECK(tripi_metrics_guard_finish_at_ns(&g, 200, TRIPI_METRICS_TRANSPORT_OK, 11250000000ULL), "http finish");

    tripi_metrics_inc_prefix_hit(m1, 3u);
    tripi_metrics_inc_prefix_miss(m1, 1u);
    tripi_metrics_inc_disk_ckpt_hit(m1, 2u);
    tripi_metrics_inc_disk_ckpt_miss(m1, 4u);
    tripi_metrics_inc_stream_stall(m1, 5u);
    tripi_metrics_inc_recall_query(m1, true, 180u);
    tripi_metrics_inc_recall_skipped(m1, 2u);
    tripi_metrics_observe_recall_query_duration(m1, 0.012);

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot_at_ns(m1, 133500000000ULL, &snap); /* uptime = 123.5s */
    size_t plen = 0u;
    char *prom = format_prom_alloc(&snap, &plen);
    const char *forbidden[] = { "req-golden-1" };
    assert_prom_valid(prom, plen, forbidden, 1u);

    char exp_rev[192];
    snprintf(exp_rev, sizeof(exp_rev),
             "tripi_build_info{version=\"%s\",revision=\"rev\\\"a\\\\b\\nc\"} 1\n",
             TRIPI_VERSION);
    CHECK(strstr(prom, exp_rev) != NULL, "escaped revision label present in golden");
    CHECK(strstr(prom, "tripi_process_uptime_seconds 123.5\n") != NULL, "golden uptime");
    CHECK(strstr(prom, "tripi_http_requests_total{route=\"/v1/chat/completions\",api=\"openai\",status=\"200\",transport_outcome=\"ok\"} 1\n") != NULL,
          "golden http request counter");
    CHECK(strstr(prom, "tripi_inference_completions_total{model=\"gemma-4-e2b\",api=\"openai\",outcome=\"ok\"} 1\n") != NULL,
          "golden inference completion counter");
    CHECK(strstr(prom, "tripi_inference_tokens_total{model=\"gemma-4-e2b\",type=\"prompt\"} 128\n") != NULL, "golden prompt tokens");
    CHECK(strstr(prom, "tripi_inference_tokens_total{model=\"gemma-4-e2b\",type=\"generated\"} 2\n") != NULL, "golden gen tokens");
    CHECK(strstr(prom, "tripi_inference_tokens_total{model=\"gemma-4-e2b\",type=\"cached\"} 64\n") != NULL, "golden cached tokens");
    CHECK(strstr(prom, "tripi_inference_tokens_total{model=\"gemma-4-e2b\",type=\"uncached_prompt\"} 64\n") != NULL, "golden uncached prompt tokens");
    CHECK(strstr(prom, "tripi_inference_queue_wait_seconds_bucket{le=\"0.01\"} 0\n") != NULL, "golden queue_wait le=0.01");
    CHECK(strstr(prom, "tripi_inference_queue_wait_seconds_bucket{le=\"0.025\"} 1\n") != NULL, "golden queue_wait le=0.025");
    CHECK(strstr(prom, "tripi_inference_queue_wait_seconds_sum 0.025\n") != NULL, "golden queue_wait sum");
    CHECK(strstr(prom, "tripi_inference_queue_wait_seconds_count 1\n") != NULL, "golden queue_wait count");
    CHECK(strstr(prom, "tripi_inference_itl_seconds_bucket{le=\"0.01\"} 0\n") != NULL, "golden itl le=0.01");
    CHECK(strstr(prom, "tripi_inference_itl_seconds_bucket{le=\"0.015\"} 1\n") != NULL, "golden itl le=0.015");
    CHECK(strstr(prom, "tripi_wire_chunk_interval_seconds_bucket{le=\"0.015\"} 0\n") != NULL, "golden wire chunk le=0.015");
    CHECK(strstr(prom, "tripi_wire_chunk_interval_seconds_bucket{le=\"0.025\"} 1\n") != NULL, "golden wire chunk le=0.025");
    CHECK(strstr(prom, "tripi_speculation_tokens_total{type=\"drafted\"} 4\n") != NULL, "golden spec drafted");
    CHECK(strstr(prom, "tripi_speculation_tokens_total{type=\"accepted\"} 3\n") != NULL, "golden spec accepted");
    CHECK(strstr(prom, "tripi_speculation_passes_total 2\n") != NULL, "golden spec passes");
    CHECK(strstr(prom, "tripi_prefix_cache_events_total{result=\"hit\"} 3\n") != NULL, "golden prefix hit");
    CHECK(strstr(prom, "tripi_disk_checkpoint_events_total{result=\"miss\"} 4\n") != NULL, "golden disk miss");
    CHECK(strstr(prom, "tripi_stream_stalls_total 5\n") != NULL, "golden stream stalls");
    CHECK(strstr(prom, "tripi_recall_injected_tokens_total 180\n") != NULL, "golden recall injected tokens");
    CHECK(strstr(prom, "tripi_recall_events_total{type=\"skipped\"} 2\n") != NULL, "golden recall skipped");

    /* 1D. Overflow exact required-size tests across boundary capacities */
    size_t caps[] = { 0u, 1u, 17u, plen / 2u, plen - 1u, plen, plen + 1u };
    for (size_t i = 0u; i < sizeof(caps) / sizeof(caps[0]); i++) {
        size_t c = caps[i];
        size_t alloc_sz = c + 16u;
        char *buf = (char *)malloc(alloc_sz);
        CHECK(buf != NULL, "oom overflow buf");
        memset(buf, 0x77, alloc_sz);
        size_t ret = tripi_metrics_format_prometheus(&snap, c == 0u ? NULL : buf, c);
        CHECKF(ret == plen, "prom overflow cap=%zu returned %zu != %zu", c, ret, plen);
        if (c > 0u) {
            size_t expect_len = (plen < c - 1u) ? plen : (c - 1u);
            CHECK(buf[expect_len] == '\0', "NUL terminator at expected index");
            CHECK(memcmp(buf, prom, expect_len) == 0, "prefix bytes match exact full output");
            for (size_t k = c; k < alloc_sz; k++) {
                CHECK(buf[k] == 0x77, "canary bytes untouched past cap");
            }
        }
        free(buf);
    }

    /* 1E. Deterministic ordering check (opposite insertion order -> identical bytes) */
    TriPiMetrics *ma = tripi_metrics_create(&cfg0);
    TriPiMetrics *mb = tripi_metrics_create(&cfg0);
    tripi_metrics_register_model(ma, "model-zeta");
    tripi_metrics_register_model(ma, "model-alpha");
    tripi_metrics_register_model(mb, "model-alpha");
    tripi_metrics_register_model(mb, "model-zeta");
    TriPiMetricsSnapshot sa, sb;
    tripi_metrics_snapshot_at_ns(ma, 5000000000ULL, &sa);
    tripi_metrics_snapshot_at_ns(mb, 5000000000ULL, &sb);
    size_t la = 0u, lb = 0u;
    char *pa = format_prom_alloc(&sa, &la);
    char *pb = format_prom_alloc(&sb, &lb);
    CHECK(la == lb && memcmp(pa, pb, la) == 0, "deterministic output independent of registration order");
    free(pa);
    free(pb);
    tripi_metrics_destroy(ma);
    tripi_metrics_destroy(mb);

    /* 1F. Model ID containing escapable characters (", \, \n) stays valid Prometheus 0.0.4 */
    {
        TriPiMetrics *me = tripi_metrics_create(&cfg0);
        TriPiMetricsGuard ge;
        tripi_metrics_guard_begin_at_ns(&ge, me, "/v1/completions", TRIPI_METRICS_API_OPENAI,
                                        NULL, 1000000000ULL, 1700000000000000000ULL);
        tripi_metrics_guard_set_model(&ge, "custom\"model\\v1\nline2");
        TriPiMetricsInferResult ire;
        memset(&ire, 0, sizeof(ire));
        ire.outcome = TRIPI_METRICS_INFER_OK;
        ire.prompt_tokens = 8u;
        ire.generated_tokens = 4u;
        CHECK(tripi_metrics_guard_on_infer_complete_at_ns(&ge, &ire, 1010000000ULL), "esc model infer");
        CHECK(tripi_metrics_guard_finish_at_ns(&ge, 200, TRIPI_METRICS_TRANSPORT_OK, 1020000000ULL), "esc model finish");
        tripi_metrics_inc_model_slot_load(me, "custom\"model\\v1\nline2");
        TriPiMetricsSnapshot se;
        tripi_metrics_snapshot_at_ns(me, 2000000000ULL, &se);
        size_t le = 0u;
        char *pe = format_prom_alloc(&se, &le);
        assert_prom_valid(pe, le, NULL, 0u);
        CHECK(strstr(pe, "tripi_inference_completions_total{model=\"custom\\\"model\\\\v1\\nline2\",api=\"openai\",outcome=\"ok\"} 1\n") != NULL,
              "escaped model label in inference counter");
        CHECK(strstr(pe, "tripi_model_slot_loads_total{model=\"custom\\\"model\\\\v1\\nline2\"} 1\n") != NULL,
              "escaped model label in slot counter");
        free(pe);
        tripi_metrics_destroy(me);
    }

    free(prom);
    tripi_metrics_destroy(m1);
    printf("  [PASS] test_fixed_snapshot_golden_and_overflow (golden, escaping, revision, overflow)\n");
}

/* ============================================================================
 * Test 2: Exact Histogram Bucket Boundaries & NaN/Inf/Negative Rejection
 * ============================================================================ */

static void test_histogram_boundaries_and_hygiene(void) {
    TriPiMetricsConfig cfg;
    tripi_metrics_config_default(&cfg);
    cfg.start_mono_ns = 1000ULL;
    TriPiMetrics *m = tripi_metrics_create(&cfg);
    CHECK(m != NULL, "metrics create");

    /* Standard latency boundaries: 0.005..60.0 + >60s -> +Inf */
    const double std_samples[] = {
        0.0, -0.0, 0.005, 0.0050001, 0.01, 0.025, 0.05, 0.1,
        0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 60.0001, 120.0
    };
    double expected_std_sum = 0.0;
    for (size_t i = 0u; i < sizeof(std_samples) / sizeof(std_samples[0]); i++) {
        tripi_metrics_observe_http_duration(m, std_samples[i]);
        expected_std_sum += (std_samples[i] == 0.0 ? 0.0 : std_samples[i]);
    }
    /* Non-finite & negative values MUST be rejected */
    tripi_metrics_observe_http_duration(m, NAN);
    tripi_metrics_observe_http_duration(m, INFINITY);
    tripi_metrics_observe_http_duration(m, -INFINITY);
    tripi_metrics_observe_http_duration(m, -0.001);
    tripi_metrics_observe_http_duration(m, -1e9);

    /* ITL boundaries: 0.002..5.0 + >5.0s -> +Inf */
    const double itl_samples[] = {
        0.0, 0.002, 0.0020001, 0.005, 0.01, 0.015, 0.025, 0.05,
        0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 5.0001, 9.0
    };
    double expected_itl_sum = 0.0;
    for (size_t i = 0u; i < sizeof(itl_samples) / sizeof(itl_samples[0]); i++) {
        tripi_metrics_observe_infer_itl(m, itl_samples[i]);
        expected_itl_sum += itl_samples[i];
    }
    tripi_metrics_observe_infer_itl(m, NAN);
    tripi_metrics_observe_infer_itl(m, INFINITY);
    tripi_metrics_observe_infer_itl(m, -0.05);

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot_at_ns(m, 2000ULL, &snap);

    CHECK(snap.invalid_observations_total == 8u, "all 8 NaN/Inf/negative observations rejected");
    CHECK(snap.hist_http_duration.count == 18u, "exact std count = 18");
    CHECK(fabs(snap.hist_http_duration.sum - expected_std_sum) < 1e-9, "exact std sum");
    CHECK(snap.hist_infer_itl.count == 16u, "exact itl count = 16");
    CHECK(fabs(snap.hist_infer_itl.sum - expected_itl_sum) < 1e-9, "exact itl sum");

    /* Verify exact cumulative counts per bucket in formatted Prometheus text */
    size_t plen = 0u;
    char *prom = format_prom_alloc(&snap, &plen);
    assert_prom_valid(prom, plen, NULL, 0u);

    /* Std samples cumulative expectations:
     * le=0.005: {0, -0, 0.005} -> 3
     * le=0.01:  +{0.0050001, 0.01} -> 5
     * le=0.025: +1 -> 6 ... le=60: 16, le=+Inf: 18 (+60.0001, +120.0) */
    CHECK(strstr(prom, "tripi_http_request_duration_seconds_bucket{le=\"0.005\"} 3\n") != NULL, "std le=0.005 == 3");
    CHECK(strstr(prom, "tripi_http_request_duration_seconds_bucket{le=\"0.01\"} 5\n") != NULL, "std le=0.01 == 5");
    CHECK(strstr(prom, "tripi_http_request_duration_seconds_bucket{le=\"60\"} 16\n") != NULL, "std le=60 == 16");
    CHECK(strstr(prom, "tripi_http_request_duration_seconds_bucket{le=\"+Inf\"} 18\n") != NULL, "std le=+Inf == 18");
    CHECK(strstr(prom, "tripi_http_request_duration_seconds_count 18\n") != NULL, "std count == 18");

    /* ITL samples cumulative expectations:
     * le=0.002: {0, 0.002} -> 2
     * le=0.005: +{0.0020001, 0.005} -> 4
     * le=5:     14, le=+Inf: 16 */
    CHECK(strstr(prom, "tripi_inference_itl_seconds_bucket{le=\"0.002\"} 2\n") != NULL, "itl le=0.002 == 2");
    CHECK(strstr(prom, "tripi_inference_itl_seconds_bucket{le=\"0.005\"} 4\n") != NULL, "itl le=0.005 == 4");
    CHECK(strstr(prom, "tripi_inference_itl_seconds_bucket{le=\"5\"} 14\n") != NULL, "itl le=5 == 14");
    CHECK(strstr(prom, "tripi_inference_itl_seconds_bucket{le=\"+Inf\"} 16\n") != NULL, "itl le=+Inf == 16");
    CHECK(strstr(prom, "tripi_metrics_invalid_observations_total 8\n") != NULL, "invalid obs == 8");

    free(prom);
    tripi_metrics_destroy(m);
    printf("  [PASS] test_histogram_boundaries_and_hygiene (std+ITL boundaries, NaN/Inf/neg guard)\n");
}

/* ============================================================================
 * Test 3: Single-Observation Guard, Adapter Wrapping & Timing Separation
 * ============================================================================ */

static void test_single_observation_and_timing_separation(void) {
    TriPiMetricsConfig cfg;
    tripi_metrics_config_default(&cfg);
    cfg.start_mono_ns = 1000000000ULL;
    TriPiMetrics *m = tripi_metrics_create(&cfg);
    CHECK(m != NULL, "metrics create");

    /* Req 1: OpenAI streaming request with speculative burst + coalesced wire chunks + duplicate finish attempts */
    TriPiMetricsGuard g1;
    tripi_metrics_guard_begin_at_ns(&g1, m, "/v1/chat/completions",
                                    TRIPI_METRICS_API_UNKNOWN, "req-1",
                                    1000000000ULL, 1700000000000000000ULL);
    /* Adapter refines API & model on same guard (never creates a second observation) */
    tripi_metrics_guard_set_adapter(&g1, TRIPI_METRICS_API_OPENAI, "/v1/chat/completions");
    tripi_metrics_guard_set_model(&g1, "qwen4-35b-a3b");
    tripi_metrics_guard_on_headers_done_at_ns(&g1, 1005000000ULL);
    tripi_metrics_guard_on_body_done_at_ns(&g1, 1008000000ULL);
    tripi_metrics_guard_on_enqueue_at_ns(&g1, 1010000000ULL);
    tripi_metrics_guard_on_admit_at_ns(&g1, 1040000000ULL);         /* queue_wait = 0.030s */
    tripi_metrics_guard_on_prefill_start_at_ns(&g1, 1045000000ULL);
    tripi_metrics_guard_on_first_token_at_ns(&g1, 1145000000ULL);   /* prefill = 0.100s, infer_ttft = 0.135s */
    /* Duplicate first_token call must be idempotent */
    tripi_metrics_guard_on_first_token_at_ns(&g1, 1150000000ULL);
    tripi_metrics_guard_on_wire_chunk_at_ns(&g1, 80u, 1160000000ULL); /* wire_ttft = 0.160s */
    /* Speculative verify commits 3 tokens in 30ms (3 x 0.010s ITL) + 1 token in 20ms (0.020s ITL) */
    tripi_metrics_guard_on_committed_tokens_at_ns(&g1, 3u, 1175000000ULL);
    tripi_metrics_guard_on_committed_tokens_at_ns(&g1, 1u, 1195000000ULL);
    /* All 4 tokens coalesced into 1 wire chunk at 1205ms (wire chunk interval = 0.045s) */
    tripi_metrics_guard_on_wire_chunk_at_ns(&g1, 200u, 1205000000ULL);

    TriPiMetricsInferResult r1;
    memset(&r1, 0, sizeof(r1));
    r1.outcome = TRIPI_METRICS_INFER_OK;
    r1.prompt_tokens = 256u;
    r1.generated_tokens = 5u;
    r1.cached_tokens = 128u;
    CHECK(tripi_metrics_guard_on_infer_complete_at_ns(&g1, &r1, 1200000000ULL), "first infer complete succeeds");
    CHECK(!tripi_metrics_guard_on_infer_complete_at_ns(&g1, &r1, 1201000000ULL), "duplicate infer complete blocked");

    CHECK(tripi_metrics_guard_finish_at_ns(&g1, 200, TRIPI_METRICS_TRANSPORT_OK, 1250000000ULL), "first finish succeeds");
    CHECK(!tripi_metrics_guard_finish_at_ns(&g1, 200, TRIPI_METRICS_TRANSPORT_OK, 1260000000ULL), "duplicate finish blocked");
    /* Cleanup hook after normal finish MUST be a no-op */
    tripi_metrics_guard_cleanup_cb(&g1);

    /* Req 2: Ollama adapter completes inference OK, then client disconnects mid-flush */
    TriPiMetricsGuard g2;
    tripi_metrics_guard_begin_at_ns(&g2, m, "/api/chat", TRIPI_METRICS_API_OLLAMA, "req-2",
                                    2000000000ULL, 1700000001000000000ULL);
    tripi_metrics_guard_set_model(&g2, "qwen4-35b-a3b");
    TriPiMetricsInferResult r2;
    memset(&r2, 0, sizeof(r2));
    r2.outcome = TRIPI_METRICS_INFER_OK;
    r2.prompt_tokens = 50u;
    r2.generated_tokens = 20u;
    CHECK(tripi_metrics_guard_on_infer_complete_at_ns(&g2, &r2, 2100000000ULL), "ollama infer ok");
    CHECK(tripi_metrics_guard_finish_at_ns(&g2, 200, TRIPI_METRICS_TRANSPORT_CLIENT_DISCONNECT, 2120000000ULL),
          "ollama disconnect finish");

    /* Req 3: Anthropic adapter hits max_tokens (LENGTH) with clean HTTP 200 */
    TriPiMetricsGuard g3;
    tripi_metrics_guard_begin_at_ns(&g3, m, "/v1/messages", TRIPI_METRICS_API_ANTHROPIC, "req-3",
                                    3000000000ULL, 1700000002000000000ULL);
    tripi_metrics_guard_set_model(&g3, "gemma-4-e2b");
    TriPiMetricsInferResult r3;
    memset(&r3, 0, sizeof(r3));
    r3.outcome = TRIPI_METRICS_INFER_LENGTH;
    r3.prompt_tokens = 40u;
    r3.generated_tokens = 64u;
    CHECK(tripi_metrics_guard_on_infer_complete_at_ns(&g3, &r3, 3200000000ULL), "anthropic length");
    CHECK(tripi_metrics_guard_finish_at_ns(&g3, 200, TRIPI_METRICS_TRANSPORT_OK, 3210000000ULL), "anthropic finish");

    /* Req 4: Gemini adapter cancelled via cleanup hook fallback */
    TriPiMetricsGuard g4;
    tripi_metrics_guard_begin_at_ns(&g4, m, "/v1beta/models/gemma-4-e2b:streamGenerateContent",
                                    TRIPI_METRICS_API_GEMINI, "req-4",
                                    4000000000ULL, 1700000003000000000ULL);
    tripi_metrics_guard_set_model(&g4, "gemma-4-e2b");
    tripi_metrics_guard_set_default_outcome(&g4, 200, TRIPI_METRICS_TRANSPORT_CLIENT_DISCONNECT);
    TriPiMetricsInferResult r4;
    memset(&r4, 0, sizeof(r4));
    r4.outcome = TRIPI_METRICS_INFER_CANCELLED;
    r4.prompt_tokens = 16u;
    r4.generated_tokens = 3u;
    CHECK(tripi_metrics_guard_on_infer_complete_at_ns(&g4, &r4, 4050000000ULL), "gemini cancelled");
    tripi_metrics_guard_cleanup_cb(&g4); /* fires once */
    tripi_metrics_guard_cleanup_cb(&g4); /* second call must be no-op */

    /* Req 5: HTTP 400 validation error BEFORE inference (0 inference completions added) */
    TriPiMetricsGuard g5;
    tripi_metrics_guard_begin_at_ns(&g5, m, "/v1/chat/completions", TRIPI_METRICS_API_OPENAI, "req-5",
                                    5000000000ULL, 1700000004000000000ULL);
    CHECK(tripi_metrics_guard_finish_at_ns(&g5, 400, TRIPI_METRICS_TRANSPORT_CLIENT_ERROR, 5002000000ULL),
          "400 client error");

    TriPiMetricsSnapshot s1;
    tripi_metrics_snapshot_at_ns(m, 6000000000ULL, &s1);

    CHECK(s1.http_requests_total == 5u, "exactly 5 HTTP requests observed (zero double counting)");
    CHECK(s1.http_requests_ok == 2u, "2 clean 200 OK transport completions");
    CHECK(s1.http_requests_err == 3u, "3 non-OK transport completions (2 disconnects + 1 400)");
    CHECK(s1.http_requests_in_flight == 0, "in-flight returns to exact 0");

    /* Verify inference vs wire timing distinction on Req 1 */
    CHECK(s1.hist_queue_wait.count == 1u && fabs(s1.hist_queue_wait.sum - 0.030) < 1e-9, "queue wait 30ms");
    CHECK(s1.hist_prefill_duration.count == 1u && fabs(s1.hist_prefill_duration.sum - 0.100) < 1e-9, "prefill 100ms");
    CHECK(s1.hist_infer_ttft.count == 1u && fabs(s1.hist_infer_ttft.sum - 0.135) < 1e-9, "infer TTFT 135ms");
    CHECK(s1.hist_wire_ttft.count == 1u && fabs(s1.hist_wire_ttft.sum - 0.160) < 1e-9, "wire TTFT 160ms");
    /* True ITL: 3x10ms + 1x20ms = 4 samples summing to 50ms vs wire chunk: 1 sample = 45ms */
    CHECK(s1.hist_infer_itl.count == 4u && fabs(s1.hist_infer_itl.sum - 0.050) < 1e-9, "true ITL 4 samples 50ms");
    CHECK(s1.hist_wire_chunk_interval.count == 1u && fabs(s1.hist_wire_chunk_interval.sum - 0.045) < 1e-9,
          "wire chunk interval 1 sample 45ms");
    /* Req 1 infer_duration = 160ms (1200-1040) vs http_duration = 250ms (1250-1000) */
    CHECK(s1.hist_infer_duration.count == 4u, "4 inference executions recorded (not 5)");
    CHECK(s1.hist_http_duration.count == 5u, "5 HTTP durations recorded");

    size_t plen = 0u;
    char *prom = format_prom_alloc(&s1, &plen);
    assert_prom_valid(prom, plen, NULL, 0u);
    CHECK(strstr(prom, "tripi_http_requests_total{route=\"/api/chat\",api=\"ollama\",status=\"200\",transport_outcome=\"client_disconnect\"} 1\n") != NULL,
          "ollama transport client_disconnect separated from infer ok");
    CHECK(strstr(prom, "tripi_inference_completions_total{model=\"qwen4-35b-a3b\",api=\"ollama\",outcome=\"ok\"} 1\n") != NULL,
          "ollama inference outcome ok");
    CHECK(strstr(prom, "tripi_inference_completions_total{model=\"gemma-4-e2b\",api=\"anthropic\",outcome=\"length\"} 1\n") != NULL,
          "anthropic inference outcome length");
    CHECK(strstr(prom, "tripi_http_requests_total{route=\"/v1beta/models/{id}\",api=\"gemini\",status=\"200\",transport_outcome=\"client_disconnect\"} 1\n") != NULL,
          "gemini route normalized to template");
    CHECK(strstr(prom, "tripi_inference_completions_total{model=\"gemma-4-e2b\",api=\"gemini\",outcome=\"cancelled\"} 1\n") != NULL,
          "gemini inference outcome cancelled");
    free(prom);

    /* Monotonicity check + first-burst multi-token ITL + backwards timestamp rejection */
    TriPiMetricsGuard g6;
    tripi_metrics_guard_begin_at_ns(&g6, m, "/v1/completions", TRIPI_METRICS_API_OPENAI, NULL,
                                    7000000000ULL, 1700000006000000000ULL);
    tripi_metrics_guard_set_model(&g6, "gemma-4-e2b");
    /* Burst of 3 tokens on the very first commit -> first sets t_first_token, 2 x 0.0 ITL */
    tripi_metrics_guard_on_committed_tokens_at_ns(&g6, 3u, 7050000000ULL);
    /* Backwards monotonic timestamp MUST be rejected (not corrupt ITL histogram) */
    tripi_metrics_guard_on_committed_tokens_at_ns(&g6, 1u, 7040000000ULL);
    /* Backwards finish timestamp MUST be rejected and counted in invalid_observations_total */
    CHECK(tripi_metrics_guard_finish_at_ns(&g6, 200, TRIPI_METRICS_TRANSPORT_OK, 6999000000ULL), "backwards finish guarded");

    TriPiMetricsSnapshot s2;
    tripi_metrics_snapshot_at_ns(m, 8000000000ULL, &s2);
    CHECK(s2.http_requests_total == s1.http_requests_total + 1u, "monotonic http total");
    CHECK(s2.prompt_tokens_total >= s1.prompt_tokens_total, "monotonic prompt tokens");
    CHECK(s2.generated_tokens_total >= s1.generated_tokens_total, "monotonic gen tokens");
    CHECK(s2.hist_infer_itl.count == s1.hist_infer_itl.count + 2u, "first-burst 3 tokens added 2 zero-delta ITLs");
    CHECK(s2.invalid_observations_total == 2u, "backwards ITL and backwards HTTP finish rejected");

    tripi_metrics_destroy(m);
    printf("  [PASS] test_single_observation_and_timing_separation (4 adapters, zero double-count, ITL vs chunk)\n");
}

/* ============================================================================
 * Test 4: Bounded Cardinality Under 250+ Model Churn & Dirty URLs
 * ============================================================================ */

static size_t count_distinct_label_values(const char *prom, const char *metric_prefix,
                                          const char *label_key) {
    char seen[128][160];
    size_t n_seen = 0u;
    size_t mp_len = strlen(metric_prefix);
    char lpat[64];
    snprintf(lpat, sizeof(lpat), "%s=\"", label_key);
    size_t lp_len = strlen(lpat);

    const char *p = prom;
    while (*p) {
        const char *nl = strchr(p, '\n');
        if (!nl) break;
        if ((size_t)(nl - p) > mp_len && memcmp(p, metric_prefix, mp_len) == 0 && p[mp_len] == '{') {
            const char *lp = strstr(p, lpat);
            if (lp && lp < nl) {
                const char *vs = lp + lp_len;
                const char *ve = vs;
                while (ve < nl && *ve != '"') {
                    if (*ve == '\\' && ve + 1 < nl) ve += 2;
                    else ve++;
                }
                size_t vlen = (size_t)(ve - vs);
                if (vlen < 160u) {
                    char val[160];
                    memcpy(val, vs, vlen);
                    val[vlen] = '\0';
                    bool found = false;
                    for (size_t i = 0u; i < n_seen; i++) {
                        if (strcmp(seen[i], val) == 0) { found = true; break; }
                    }
                    if (!found && n_seen < 128u) {
                        strcpy(seen[n_seen++], val);
                    }
                }
            }
        }
        p = nl + 1;
    }
    return n_seen;
}

static void test_bounded_cardinality_and_hygiene(void) {
    TriPiMetricsConfig cfg;
    tripi_metrics_config_default(&cfg);
    TriPiMetrics *m = tripi_metrics_create(&cfg);
    CHECK(m != NULL, "metrics create");

    /* 1. Simulate 250 distinct models churning through catalog + inference */
    for (int i = 0; i < 250; i++) {
        char mid[64];
        snprintf(mid, sizeof(mid), "catalog-model-%03d", i);
        TriPiMetricsModelSlotUpdate upd;
        memset(&upd, 0, sizeof(upd));
        upd.state = TRIPI_METRICS_MODEL_STATE_READY;
        upd.generation = (uint64_t)(i + 1);
        upd.loads_total = 1u;
        upd.active_leases = 1u;
        upd.ram_reserved_bytes = 1024ULL * 1024ULL * 1024ULL;
        upd.ram_actual_bytes   = 900ULL * 1024ULL * 1024ULL;
        tripi_metrics_update_model_slot(m, mid, &upd);

        TriPiMetricsGuard g;
        tripi_metrics_guard_begin(&g, m, "/v1/chat/completions", TRIPI_METRICS_API_OPENAI, "req-secret-999");
        tripi_metrics_guard_set_model(&g, mid);
        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome = TRIPI_METRICS_INFER_OK;
        ir.prompt_tokens = 10u;
        ir.generated_tokens = 5u;
        CHECK(tripi_metrics_guard_on_infer_complete(&g, &ir), "infer complete");
        CHECK(tripi_metrics_guard_finish(&g, 200, TRIPI_METRICS_TRANSPORT_OK), "http finish");
    }

    /* 2. Feed 100+ raw/secret/dynamic URLs AND >32 canonical routes */
    const char *dirty_urls[] = {
        "/v1/models/secret-model-42?api_key=sk-leaktest999999",
        "/v1/mongrelkv/pages/handle-tenant-alpha-777?token=bearer_secret_xyz",
        "/v1/admin/models/private-model/reload?password=hunter2",
        "/v1/admin/models/private-model/unload#frag_secret",
        "/v1beta/models/gemini-custom-99:generateContent?key=AIzaSecret123",
        "/wp-admin/install.php?user=admin",
        "/etc/passwd",
        "/arbitrary/tenant_beta/secret-path-1",
    };
    for (size_t i = 0u; i < sizeof(dirty_urls) / sizeof(dirty_urls[0]); i++) {
        TriPiMetricsGuard g;
        tripi_metrics_guard_begin(&g, m, dirty_urls[i], TRIPI_METRICS_API_OPENAI, "req-dirty-id");
        CHECK(tripi_metrics_guard_finish(&g, 404, TRIPI_METRICS_TRANSPORT_CLIENT_ERROR), "dirty finish");
    }
    /* Hit 40 distinct canonical routes to verify route table also caps at 32 + _other */
    const char *many_routes[] = {
        "/health", "/ready", "/metrics", "/metrics/prometheus", "/props", "/slots",
        "/tokenize", "/detokenize", "/infill", "/embedding", "/rerank", "/v1/models",
        "/v1/models/abc", "/v1/chat/completions", "/v1/completions", "/v1/responses",
        "/v1/messages", "/v1/messages/count_tokens", "/v1/embeddings", "/v1/rerank",
        "/v1/images/generations", "/v1/images/edits", "/v1/images/variations", "/v1/detect",
        "/v1/recall/ingest", "/v1/recall/query", "/v1/recall/compress", "/v1/recall/range",
        "/v1/recall/reindex", "/v1/mongrelkv/pages", "/v1/mongrelkv/pages/p1", "/v1/memory/session",
        "/v1/files", "/v1/batches", "/v1/admin/drain", "/v1/admin/resume",
        "/api/version", "/api/tags", "/api/ps", "/api/show"
    };
    for (size_t i = 0u; i < sizeof(many_routes) / sizeof(many_routes[0]); i++) {
        TriPiMetricsGuard g;
        tripi_metrics_guard_begin(&g, m, many_routes[i], TRIPI_METRICS_API_SYSTEM, NULL);
        CHECK(tripi_metrics_guard_finish(&g, 200, TRIPI_METRICS_TRANSPORT_OK), "route finish");
    }

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(m, &snap);
    CHECK(snap.n_models == TRIPI_METRICS_MAX_MODEL_SLOTS, "models strictly capped at 32");
    CHECK(snap.n_routes == TRIPI_METRICS_MAX_ROUTE_SLOTS, "routes strictly capped at 32");
    CHECK(snap.overflow_models_total >= 218u, "model overflow counter incremented");
    CHECK(snap.overflow_routes_total >= 8u, "route overflow counter incremented");
    CHECK(snap.prompt_tokens_total == 2500u, "all 250 models tokens preserved via _other");
    CHECK(snap.generated_tokens_total == 1250u, "all 250 models gen tokens preserved via _other");

    size_t plen = 0u;
    char *prom = format_prom_alloc(&snap, &plen);
    const char *forbidden[] = {
        "sk-leaktest999999",
        "bearer_secret_xyz",
        "hunter2",
        "frag_secret",
        "AIzaSecret123",
        "wp-admin",
        "/etc/passwd",
        "tenant_beta",
        "req-secret-999",
        "req-dirty-id",
        "catalog-model-249",
        "secret-model-42",
        "handle-tenant-alpha-777",
    };
    assert_prom_valid(prom, plen, forbidden, sizeof(forbidden) / sizeof(forbidden[0]));

    size_t distinct_models = count_distinct_label_values(prom, "tripi_inference_completions_total", "model");
    size_t distinct_slot_models = count_distinct_label_values(prom, "tripi_model_slot_state", "model");
    size_t distinct_routes = count_distinct_label_values(prom, "tripi_http_requests_total", "route");
    CHECKF(distinct_models == 33u, "distinct infer models = %zu (expected 33: 32 + _other)", distinct_models);
    CHECKF(distinct_slot_models == 33u, "distinct slot models = %zu (expected 33: 32 + _other)", distinct_slot_models);
    CHECKF(distinct_routes == 33u, "distinct routes = %zu (expected 33: 32 + _other)", distinct_routes);
    CHECK(strstr(prom, "model=\"_other\"") != NULL, "_other model bucket emitted");
    CHECK(strstr(prom, "route=\"_other\"") != NULL, "_other route bucket emitted");

    free(prom);
    tripi_metrics_destroy(m);
    printf("  [PASS] test_bounded_cardinality_and_hygiene (250 models -> 33 series, 40+ routes -> 33 series, zero leaks)\n");
}

/* ============================================================================
 * Test 5: S5 Model-Slot Lifecycle & Legacy JSON /metrics Compatibility
 * ============================================================================ */

static void test_s5_slots_and_json_compat(void) {
    TriPiMetricsConfig cfg;
    tripi_metrics_config_default(&cfg);
    cfg.build_revision = "v1.15.2-h3";
    cfg.start_mono_ns  = 1000000000ULL;
    cfg.server_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
    TriPiMetrics *m = tripi_metrics_create(&cfg);
    CHECK(m != NULL, "metrics create");

    /* Exercise S5 slot transitions */
    TriPiMetricsModelSlotUpdate u;
    memset(&u, 0, sizeof(u));
    u.state = TRIPI_METRICS_MODEL_STATE_LOADING;
    u.generation = 1u;
    u.ram_reserved_bytes = 18ULL * 1024ULL * 1024ULL * 1024ULL;
    tripi_metrics_update_model_slot(m, "qwen4-35b-a3b", &u);

    u.state = TRIPI_METRICS_MODEL_STATE_READY;
    u.loads_total = 1u;
    u.active_leases = 3u;
    u.ram_actual_bytes = 17ULL * 1024ULL * 1024ULL * 1024ULL;
    u.kv_bytes = 512ULL * 1024ULL * 1024ULL;
    u.queue_depth = 2;
    u.queue_capacity = 64;
    u.queue_rejections_total = 1u;
    u.queue_timeouts_total = 0u;
    tripi_metrics_update_model_slot(m, "qwen4-35b-a3b", &u);

    u.state = TRIPI_METRICS_MODEL_STATE_FAULTED;
    u.generation = 2u;
    u.faults_total = 1u;
    u.active_leases = 0u;
    u.ram_actual_bytes = 0u;
    tripi_metrics_update_model_slot(m, "gemma-4-e2b", &u);

    /* Sync runtime gauges matching tripi_server.c legacy fields */
    TriPiMetricsRuntimeGauges rg;
    memset(&rg, 0, sizeof(rg));
    rg.load_ms = 1420.5;
    rg.rss_mib = 18432.25;
    rg.hwm_mib = 19000.0;
    rg.kv_used_bytes = 512ULL * 1024ULL * 1024ULL;
    rg.kv_capacity_bytes = 2048ULL * 1024ULL * 1024ULL;
    rg.effective_batch_cap = 4;
    rg.compat_batch_cap = 8;
    rg.active_requests = 2;
    rg.queued_requests = 1;
    rg.queue_capacity = 64;
    rg.max_observed_batch = 4;
    rg.spec_k_current = 6;
    rg.batched_steps = 120u;
    rg.batched_tokens = 420u;
    rg.single_to_batch_migrations = 3u;
    rg.mixed_prefill_decode_steps = 15u;
    rg.meminfo_reads = 9u;
    rg.meminfo_cache_hits = 80u;
    rg.prefix_entries = 4;
    rg.prefix_pinned = 1;
    rg.disk_ckpt_last_bytes = 4194304u;
    rg.recall_chunks = 312u;
    rg.recall_embed_dim = 1024;
    rg.recall_auto = true;
    rg.adaptive_b_enabled = 1;
    rg.adaptive_b_class = 2;
    rg.adaptive_b_switches = 5u;
    rg.adaptive_b_mean_b[0] = 1.0;
    rg.adaptive_b_mean_b[1] = 2.0;
    rg.adaptive_b_mean_b[2] = 3.5;
    rg.adaptive_b_mean_b[3] = 6.0;
    rg.adaptive_b_samples[0] = 10u;
    rg.adaptive_b_samples[1] = 12u;
    rg.adaptive_b_samples[2] = 14u;
    rg.adaptive_b_samples[3] = 8u;
    rg.spec_gate_ratio_x1000 = 1385.5;
    rg.server_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
    rg.server_ram_reserved_bytes = 18ULL * 1024ULL * 1024ULL * 1024ULL;
    rg.server_state = TRIPI_METRICS_SERVER_READY;
    tripi_metrics_set_runtime_gauges(m, &rg);

    tripi_metrics_add_spec_stats(m, 60u, 45u, 55u, 10u, 2u, 1u, 0u);
    tripi_metrics_inc_spec_bypass(m, TRIPI_METRICS_SPEC_BYPASS_POLICY);
    tripi_metrics_inc_queue_rejection(m, TRIPI_METRICS_QREJECT_TENANT_LIMIT);
    tripi_metrics_inc_queue_timeout(m);

    /* Regression: JSON /metrics requests_ok/requests_err count ONLY inference completions
     * (matching legacy tripi_server.c contract), NOT /health, /metrics, /v1/models, or recall
     * endpoints, while http_requests_ok/err and Prometheus tripi_http_requests_total count all HTTP. */
    {
        const struct {
            const char                  *route;
            TriPiMetricsApi              api;
            int                          status;
            TriPiMetricsTransportOutcome transport;
        } non_infer[] = {
            { "/health",          TRIPI_METRICS_API_SYSTEM, 200, TRIPI_METRICS_TRANSPORT_OK },
            { "/v1/models",       TRIPI_METRICS_API_OPENAI, 401, TRIPI_METRICS_TRANSPORT_CLIENT_ERROR },
            { "/v1/models",       TRIPI_METRICS_API_OPENAI, 200, TRIPI_METRICS_TRANSPORT_OK },
            { "/v1/recall/ingest",TRIPI_METRICS_API_OPENAI, 200, TRIPI_METRICS_TRANSPORT_OK },
            { "/v1/recall/query", TRIPI_METRICS_API_OPENAI, 200, TRIPI_METRICS_TRANSPORT_OK },
            { "/metrics",         TRIPI_METRICS_API_SYSTEM, 200, TRIPI_METRICS_TRANSPORT_OK },
        };
        for (size_t i = 0u; i < sizeof(non_infer) / sizeof(non_infer[0]); i++) {
            TriPiMetricsGuard ng;
            tripi_metrics_guard_begin(&ng, m, non_infer[i].route, non_infer[i].api, NULL);
            CHECK(tripi_metrics_guard_finish(&ng, non_infer[i].status, non_infer[i].transport),
                  "non-infer http finish");
        }
        const struct {
            TriPiMetricsInferOutcome     outcome;
            int                          status;
            TriPiMetricsTransportOutcome transport;
        } infer_cases[] = {
            { TRIPI_METRICS_INFER_OK,       200, TRIPI_METRICS_TRANSPORT_OK },
            { TRIPI_METRICS_INFER_OK,       200, TRIPI_METRICS_TRANSPORT_OK },
            { TRIPI_METRICS_INFER_LENGTH,   200, TRIPI_METRICS_TRANSPORT_OK },
            { TRIPI_METRICS_INFER_ERROR,    500, TRIPI_METRICS_TRANSPORT_SERVER_ERROR },
            { TRIPI_METRICS_INFER_REJECTED, 429, TRIPI_METRICS_TRANSPORT_CLIENT_ERROR },
        };
        for (size_t i = 0u; i < sizeof(infer_cases) / sizeof(infer_cases[0]); i++) {
            TriPiMetricsGuard ig;
            tripi_metrics_guard_begin(&ig, m, "/v1/chat/completions", TRIPI_METRICS_API_OPENAI, NULL);
            tripi_metrics_guard_set_model(&ig, "qwen4-35b-a3b");
            TriPiMetricsInferResult ir;
            memset(&ir, 0, sizeof(ir));
            ir.outcome = infer_cases[i].outcome;
            CHECK(tripi_metrics_guard_on_infer_complete(&ig, &ir), "infer complete");
            CHECK(tripi_metrics_guard_finish(&ig, infer_cases[i].status, infer_cases[i].transport),
                  "infer http finish");
        }
    }

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot_at_ns(m, 61000000000ULL, &snap); /* uptime = 60.0s */

    /* Verify JSON /metrics exact required-size overflow semantics & strict JSON parse */
    const char *cfg_frag = "{\"threads\":8,\"npu\":\"auto\"}";
    size_t jneed = tripi_metrics_format_json(&snap, cfg_frag, NULL, 0u);
    char small[32];
    size_t jsmall = tripi_metrics_format_json(&snap, cfg_frag, small, sizeof(small));
    CHECK(jsmall == jneed && small[31] == '\0', "JSON overflow returns exact required length");

    char *jbuf = (char *)malloc(jneed + 1u);
    CHECK(jbuf != NULL, "oom json");
    size_t jwrote = tripi_metrics_format_json(&snap, cfg_frag, jbuf, jneed + 1u);
    CHECK(jwrote == jneed, "JSON exact write");

    char jerr[128];
    TriPiJson *root = tripi_json_parse_ex(jbuf, jneed, TRIPI_JSON_PARSE_STRICT, jerr, sizeof(jerr));
    CHECKF(root != NULL && root->type == TRIPI_JSON_OBJECT, "JSON parse failed: %s", jerr);

    /* Assert EVERY legacy JSON field from csrc/tripi_server.c exists with expected value */
    CHECK(strcmp(tripi_json_get_str(root, "engine", ""), "tripi-pure-c") == 0, "engine");
    CHECK(fabs(tripi_json_get_num(root, "uptime_s", -1.0) - 60.0) < 0.01, "uptime_s");
    CHECK(fabs(tripi_json_get_num(root, "load_ms", -1.0) - 1420.5) < 0.01, "load_ms");
    CHECK(tripi_json_get_i64(root, "requests_total", -1) == 11, "requests_total counts all HTTP requests");
    CHECK(tripi_json_get_i64(root, "requests_ok", -1) == 3,
          "legacy requests_ok counts ONLY inference OK+LENGTH (not /health, /v1/models, /metrics)");
    CHECK(tripi_json_get_i64(root, "requests_err", -1) == 2,
          "legacy requests_err counts ONLY inference errors/rejections (not HTTP 401 on /v1/models)");
    CHECK(tripi_json_get_i64(root, "http_requests_ok", -1) == 8,
          "additive http_requests_ok counts all 2xx/3xx HTTP requests");
    CHECK(tripi_json_get_i64(root, "http_requests_err", -1) == 3,
          "additive http_requests_err counts all non-OK HTTP requests");
    CHECK(tripi_json_get(root, "prompt_tokens_total") != NULL, "prompt_tokens_total");
    CHECK(tripi_json_get(root, "generated_tokens_total") != NULL, "generated_tokens_total");
    CHECK(tripi_json_get(root, "avg_pp_tps") != NULL, "avg_pp_tps");
    CHECK(tripi_json_get(root, "avg_decode_tps") != NULL, "avg_decode_tps");
    CHECK(tripi_json_get_i64(root, "effective_batch_cap", 0) == 4, "effective_batch_cap");
    CHECK(tripi_json_get_i64(root, "compat_batch_cap", 0) == 8, "compat_batch_cap");
    CHECK(tripi_json_get_i64(root, "active_requests", 0) == 2, "active_requests");
    CHECK(tripi_json_get_i64(root, "queued_requests", 0) == 1, "queued_requests");
    CHECK(tripi_json_get_i64(root, "batched_steps", 0) == 120, "batched_steps");
    CHECK(tripi_json_get_i64(root, "batched_tokens", 0) == 420, "batched_tokens");
    CHECK(tripi_json_get_i64(root, "max_observed_batch", 0) == 4, "max_observed_batch");
    CHECK(tripi_json_get_i64(root, "spec_k_current", 0) == 6, "spec_k_current");
    CHECK(tripi_json_get_i64(root, "single_to_batch_migrations", 0) == 3, "single_to_batch_migrations");
    CHECK(tripi_json_get_i64(root, "mixed_prefill_decode_steps", 0) == 15, "mixed_prefill_decode_steps");
    CHECK(tripi_json_get_i64(root, "meminfo_reads", 0) == 9, "meminfo_reads");
    CHECK(tripi_json_get_i64(root, "meminfo_cache_hits", 0) == 80, "meminfo_cache_hits");
    CHECK(tripi_json_get(root, "prefix_hits") != NULL && tripi_json_get(root, "prefix_misses") != NULL, "prefix");
    CHECK(tripi_json_get(root, "prefix_saves") != NULL && tripi_json_get(root, "prefix_tok_hits") != NULL, "prefix2");
    CHECK(tripi_json_get(root, "prefix_tok_misses") != NULL && tripi_json_get(root, "disk_ckpt_hits") != NULL, "disk");
    CHECK(tripi_json_get(root, "disk_ckpt_saves") != NULL && tripi_json_get(root, "disk_ckpt_rejects") != NULL, "disk2");
    CHECK(tripi_json_get_i64(root, "disk_ckpt_last_bytes", 0) == 4194304, "disk_ckpt_last_bytes");
    CHECK(tripi_json_get_i64(root, "prefix_entries", 0) == 4, "prefix_entries");
    CHECK(tripi_json_get_i64(root, "prefix_pinned", 0) == 1, "prefix_pinned");
    CHECK(tripi_json_get(root, "prefix_evictions") != NULL && tripi_json_get(root, "prefix_evict_blocked") != NULL, "evict");
    CHECK(tripi_json_get(root, "sse_pauses") != NULL && tripi_json_get(root, "sse_cancels") != NULL, "sse");
    CHECK(tripi_json_get_i64(root, "recall_chunks", 0) == 312, "recall_chunks");
    CHECK(tripi_json_get_i64(root, "recall_embed_dim", 0) == 1024, "recall_embed_dim");
    CHECK(tripi_json_get_bool(root, "recall_auto", false) == true, "recall_auto");
    CHECK(tripi_json_get(root, "recall_ingests") != NULL && tripi_json_get(root, "recall_queries") != NULL, "recall");
    CHECK(tripi_json_get(root, "recall_compresses") != NULL && tripi_json_get(root, "recall_auto_injects") != NULL, "recall2");
    CHECK(tripi_json_get(root, "recall_auto_skips") != NULL, "recall_auto_skips");
    CHECK(fabs(tripi_json_get_num(root, "kv_mib", 0.0) - 512.0) < 0.01, "kv_mib");
    CHECK(fabs(tripi_json_get_num(root, "rss_mib", 0.0) - 18432.25) < 0.01, "rss_mib");
    CHECK(fabs(tripi_json_get_num(root, "hwm_mib", 0.0) - 19000.0) < 0.01, "hwm_mib");
    CHECK(tripi_json_get_i64(root, "adaptive_b_enabled", 0) == 1, "adaptive_b_enabled");
    CHECK(tripi_json_get_i64(root, "adaptive_b_class", -1) == 2, "adaptive_b_class");
    CHECK(tripi_json_get_i64(root, "adaptive_b_switches", 0) == 5, "adaptive_b_switches");
    CHECK(tripi_json_len(tripi_json_get(root, "adaptive_b_mean_b")) == 4u, "adaptive_b_mean_b len");
    CHECK(tripi_json_len(tripi_json_get(root, "adaptive_b_samples")) == 4u, "adaptive_b_samples len");
    CHECK(tripi_json_get_i64(root, "spec_passes", 0) == 10, "spec_passes");
    CHECK(tripi_json_get_i64(root, "spec_committed", 0) == 55, "spec_committed");
    CHECK(fabs(tripi_json_get_num(root, "spec_tau", 0.0) - 5.5) < 0.001, "spec_tau");
    CHECK(tripi_json_get_i64(root, "spec_skipped_steps", 0) == 2, "spec_skipped_steps");
    CHECK(tripi_json_get_i64(root, "spec_reprobes", 0) == 1, "spec_reprobes");
    CHECK(tripi_json_get_i64(root, "spec_off_events", 0) == 0, "spec_off_events");
    CHECK(fabs(tripi_json_get_num(root, "spec_gate_ratio_x1000", 0.0) - 1385.5) < 0.1, "spec_gate_ratio_x1000");
    CHECK(tripi_json_get_i64(root, "queue_rejections_total", 0) == 1, "queue_rejections_total");
    CHECK(tripi_json_get_i64(root, "queue_timeouts_total", 0) == 1, "queue_timeouts_total");
    CHECK(tripi_json_get_i64(root, "spec_drafted", 0) == 60, "spec_drafted");
    CHECK(tripi_json_get_i64(root, "spec_accepted", 0) == 45, "spec_accepted");
    CHECK(tripi_json_get_i64(root, "spec_bypass", 0) == 1, "spec_bypass");
    CHECK(strcmp(tripi_json_get_str(root, "build_revision", ""), "v1.15.2-h3") == 0, "build_revision");
    CHECK(tripi_json_get_i64(tripi_json_get(root, "resolved_config"), "threads", 0) == 8, "resolved_config");

    /* Check S5 model-slot gauges in Prometheus output */
    size_t plen = 0u;
    char *prom = format_prom_alloc(&snap, &plen);
    assert_prom_valid(prom, plen, NULL, 0u);
    CHECK(strstr(prom, "tripi_model_slot_state{model=\"qwen4-35b-a3b\"} 2\n") != NULL, "s5 state ready=2");
    CHECK(strstr(prom, "tripi_model_slot_state{model=\"gemma-4-e2b\"} 5\n") != NULL, "s5 state faulted=5");
    CHECK(strstr(prom, "tripi_model_slot_active_leases{model=\"qwen4-35b-a3b\"} 3\n") != NULL, "s5 leases");
    CHECK(strstr(prom, "tripi_model_slot_loads_total{model=\"qwen4-35b-a3b\"} 1\n") != NULL, "s5 loads");
    CHECK(strstr(prom, "tripi_model_slot_faults_total{model=\"gemma-4-e2b\"} 1\n") != NULL, "s5 faults");
    CHECK(strstr(prom, "tripi_server_lifecycle_state 1\n") != NULL, "server ready=1");
    /* Prometheus counters remain strictly intact: all HTTP routes + all inference outcomes */
    CHECK(strstr(prom, "tripi_http_requests_total{route=\"/health\",api=\"system\",status=\"200\",transport_outcome=\"ok\"} 1\n") != NULL,
          "prom http /health");
    CHECK(strstr(prom, "tripi_http_requests_total{route=\"/metrics\",api=\"system\",status=\"200\",transport_outcome=\"ok\"} 1\n") != NULL,
          "prom http /metrics");
    CHECK(strstr(prom, "tripi_http_requests_total{route=\"/v1/models\",api=\"openai\",status=\"200\",transport_outcome=\"ok\"} 1\n") != NULL,
          "prom http /v1/models 200");
    CHECK(strstr(prom, "tripi_http_requests_total{route=\"/v1/models\",api=\"openai\",status=\"401\",transport_outcome=\"client_error\"} 1\n") != NULL,
          "prom http /v1/models 401");
    CHECK(strstr(prom, "tripi_http_requests_total{route=\"/v1/chat/completions\",api=\"openai\",status=\"200\",transport_outcome=\"ok\"} 3\n") != NULL,
          "prom http /v1/chat/completions 200");
    CHECK(strstr(prom, "tripi_inference_completions_total{model=\"qwen4-35b-a3b\",api=\"openai\",outcome=\"ok\"} 2\n") != NULL,
          "prom infer ok=2");
    CHECK(strstr(prom, "tripi_inference_completions_total{model=\"qwen4-35b-a3b\",api=\"openai\",outcome=\"length\"} 1\n") != NULL,
          "prom infer length=1");
    CHECK(strstr(prom, "tripi_inference_completions_total{model=\"qwen4-35b-a3b\",api=\"openai\",outcome=\"error\"} 1\n") != NULL,
          "prom infer error=1");
    CHECK(strstr(prom, "tripi_inference_completions_total{model=\"qwen4-35b-a3b\",api=\"openai\",outcome=\"rejected\"} 1\n") != NULL,
          "prom infer rejected=1");

    free(prom);
    tripi_json_free(root);
    free(jbuf);
    tripi_metrics_destroy(m);
    printf("  [PASS] test_s5_slots_and_json_compat (S5 slot gauges + all legacy JSON /metrics fields)\n");
}

/* ============================================================================
 * Test 6: Concurrent Multi-Threaded Writers + Concurrent Scrapers (TSan Stress)
 * ============================================================================ */

typedef struct {
    TriPiMetrics *m;
    int           tid;
    int           iters;
    _Atomic int  *stop_scrapers;
    _Atomic int  *scrapes_done;
} StressCtx;

static void *writer_thread_fn(void *arg) {
    StressCtx *ctx = (StressCtx *)arg;
    const char *routes[4] = {
        "/v1/chat/completions", "/api/chat", "/v1/messages", "/v1beta/models/gemma-4-e2b"
    };
    const TriPiMetricsApi apis[4] = {
        TRIPI_METRICS_API_OPENAI, TRIPI_METRICS_API_OLLAMA,
        TRIPI_METRICS_API_ANTHROPIC, TRIPI_METRICS_API_GEMINI
    };
    for (int i = 0; i < ctx->iters; i++) {
        char mid[32];
        snprintf(mid, sizeof(mid), "stress-model-%02d", (ctx->tid * 7 + i) % 40);
        int r = (ctx->tid + i) & 3;
        TriPiMetricsGuard g;
        tripi_metrics_guard_begin(&g, ctx->m, routes[r], apis[r], "stress-req-id");
        tripi_metrics_guard_set_model(&g, mid);
        tripi_metrics_guard_on_enqueue(&g);
        tripi_metrics_guard_on_admit(&g);
        tripi_metrics_guard_on_prefill_start(&g);
        tripi_metrics_guard_on_first_token(&g);
        tripi_metrics_guard_on_committed_tokens(&g, 2u);
        tripi_metrics_guard_on_wire_chunk(&g, 64u);
        tripi_metrics_guard_on_wire_chunk(&g, 64u);

        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome = TRIPI_METRICS_INFER_OK;
        ir.prompt_tokens = 16u;
        ir.generated_tokens = 3u;
        ir.cached_tokens = 4u;
        ir.spec_drafted_tokens = 2u;
        ir.spec_accepted_tokens = 1u;
        ir.spec_committed_tokens = 2u;
        ir.spec_passes = 1u;
        (void)tripi_metrics_guard_on_infer_complete(&g, &ir);
        (void)tripi_metrics_guard_finish(&g, 200, TRIPI_METRICS_TRANSPORT_OK);

        if ((i & 7) == 0) {
            TriPiMetricsModelSlotUpdate u;
            memset(&u, 0, sizeof(u));
            u.state = TRIPI_METRICS_MODEL_STATE_READY;
            u.generation = (uint64_t)(i + 1);
            u.loads_total = 1u;
            u.active_leases = (uint32_t)(ctx->tid + 1);
            tripi_metrics_update_model_slot(ctx->m, mid, &u);
            tripi_metrics_inc_prefix_hit(ctx->m, 1u);
            tripi_metrics_inc_recall_query(ctx->m, (i & 1) == 0, 10u);
        }
    }
    return NULL;
}

static void *scraper_thread_fn(void *arg) {
    StressCtx *ctx = (StressCtx *)arg;
    TriPiMetricsSnapshot *snap = (TriPiMetricsSnapshot *)malloc(sizeof(TriPiMetricsSnapshot));
    CHECK(snap != NULL, "oom snap");
    int count = 0;
    while (!atomic_load(ctx->stop_scrapers) || count < 5) {
        tripi_metrics_snapshot(ctx->m, snap);
        size_t plen = 0u;
        char *prom = format_prom_alloc(snap, &plen);
        if ((count & 3) == 0) {
            const char *forb[] = { "stress-req-id" };
            assert_prom_valid(prom, plen, forb, 1u);
        }
        free(prom);
        size_t jlen = tripi_metrics_format_json(snap, NULL, NULL, 0u);
        char *jbuf = (char *)malloc(jlen + 1u);
        CHECK(jbuf != NULL, "oom json scrape");
        CHECK(tripi_metrics_format_json(snap, NULL, jbuf, jlen + 1u) == jlen, "json scrape len");
        free(jbuf);
        count++;
        if (atomic_load(ctx->stop_scrapers) && count >= 5) break;
    }
    atomic_fetch_add(ctx->scrapes_done, count);
    free(snap);
    return NULL;
}

static void test_concurrent_writers_and_scrapes(void) {
    TriPiMetricsConfig cfg;
    tripi_metrics_config_default(&cfg);
    TriPiMetrics *m = tripi_metrics_create(&cfg);
    CHECK(m != NULL, "metrics create");

    const int n_writers = 6;
    const int n_scrapers = 2;
    const int iters = 150;
    _Atomic int stop_scrapers = 0;
    _Atomic int scrapes_done = 0;

    pthread_t wthreads[6], sthreads[2];
    StressCtx wctx[6], sctx[2];

    for (int i = 0; i < n_scrapers; i++) {
        sctx[i].m = m;
        sctx[i].tid = i;
        sctx[i].stop_scrapers = &stop_scrapers;
        sctx[i].scrapes_done = &scrapes_done;
        CHECK(pthread_create(&sthreads[i], NULL, scraper_thread_fn, &sctx[i]) == 0, "spawn scraper");
    }
    for (int i = 0; i < n_writers; i++) {
        wctx[i].m = m;
        wctx[i].tid = i;
        wctx[i].iters = iters;
        wctx[i].stop_scrapers = &stop_scrapers;
        wctx[i].scrapes_done = &scrapes_done;
        CHECK(pthread_create(&wthreads[i], NULL, writer_thread_fn, &wctx[i]) == 0, "spawn writer");
    }

    for (int i = 0; i < n_writers; i++) pthread_join(wthreads[i], NULL);
    atomic_store(&stop_scrapers, 1);
    for (int i = 0; i < n_scrapers; i++) pthread_join(sthreads[i], NULL);

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(m, &snap);
    uint64_t expected_reqs = (uint64_t)(n_writers * iters);
    CHECKF(snap.http_requests_total == expected_reqs, "expected %llu reqs, got %llu",
           (unsigned long long)expected_reqs, (unsigned long long)snap.http_requests_total);
    CHECK(snap.http_requests_in_flight == 0, "in-flight == 0 after writers join");
    CHECK(snap.prompt_tokens_total == expected_reqs * 16u, "exact concurrent prompt tokens");
    CHECK(snap.generated_tokens_total == expected_reqs * 3u, "exact concurrent gen tokens");
    CHECK(snap.cached_tokens_total == expected_reqs * 4u, "exact concurrent cached tokens");
    CHECK(snap.hist_http_duration.count == expected_reqs, "exact concurrent http hist count");
    CHECK(snap.hist_infer_itl.count == expected_reqs * 2u, "exact concurrent itl hist count");
    CHECK(snap.n_models == TRIPI_METRICS_MAX_MODEL_SLOTS, "bounded 32 named models under concurrent churn");
    CHECK(atomic_load(&scrapes_done) >= 10, "concurrent scrapes completed");

    size_t plen = 0u;
    char *prom = format_prom_alloc(&snap, &plen);
    assert_prom_valid(prom, plen, NULL, 0u);
    free(prom);
    tripi_metrics_destroy(m);
    printf("  [PASS] test_concurrent_writers_and_scrapes (%d writers x %d reqs, %d concurrent scrapes)\n",
           n_writers, iters, atomic_load(&scrapes_done));
}

/* ============================================================================
 * Loopback Mock OTLP Collector & Deliberately Stalled Tarpit Socket Helpers
 * ============================================================================ */

static int bind_loopback_listener(uint16_t *out_port) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    CHECK(fd >= 0, "socket listen");
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0; /* ephemeral port */
    CHECK(bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0, "bind loopback");
    CHECK(listen(fd, 64) == 0, "listen loopback");
    socklen_t alen = sizeof(addr);
    CHECK(getsockname(fd, (struct sockaddr *)&addr, &alen) == 0, "getsockname");
    *out_port = ntohs(addr.sin_port);
    return fd;
}

typedef struct {
    int             listen_fd;
    _Atomic int     stop;
    pthread_mutex_t mu;
    char           *bodies[64];
    size_t          body_lens[64];
    int             n_requests;
    int             auth_matches;
    int             ct_matches;
    const char     *expected_auth;
} MockCollector;

static void *mock_collector_main(void *arg) {
    MockCollector *mc = (MockCollector *)arg;
    while (!atomic_load(&mc->stop)) {
        struct pollfd pfd;
        pfd.fd = mc->listen_fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, 20);
        if (pr <= 0) continue;

        int cfd = accept(mc->listen_fd, NULL, NULL);
        if (cfd < 0) continue;

        size_t cap = 16384u, len = 0u;
        char *buf = (char *)malloc(cap);
        if (!buf) { close(cfd); continue; }

        size_t hdr_end = 0u, content_len = 0u;
        bool have_hdr = false;
        uint64_t deadline = tripi_metrics_now_mono_ns() + 2000000000ULL;

        while (tripi_metrics_now_mono_ns() < deadline) {
            struct pollfd rp;
            rp.fd = cfd;
            rp.events = POLLIN;
            rp.revents = 0;
            if (poll(&rp, 1, 50) <= 0) continue;
            if (len + 2048u >= cap) {
                cap *= 2u;
                char *nb = (char *)realloc(buf, cap);
                if (!nb) break;
                buf = nb;
            }
            ssize_t n = recv(cfd, buf + len, cap - len - 1u, 0);
            if (n <= 0) break;
            len += (size_t)n;
            buf[len] = '\0';
            if (!have_hdr) {
                char *sep = strstr(buf, "\r\n\r\n");
                if (sep) {
                    have_hdr = true;
                    hdr_end = (size_t)(sep - buf) + 4u;
                    char *cl = strcasestr(buf, "Content-Length:");
                    if (cl && cl < sep) content_len = (size_t)strtoull(cl + 15, NULL, 10);
                }
            }
            if (have_hdr && len >= hdr_end + content_len) break;
        }

        const char *resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        ssize_t w = send(cfd, resp, strlen(resp), MSG_NOSIGNAL);
        (void)w;
        close(cfd);

        if (have_hdr && len >= hdr_end + content_len) {
            pthread_mutex_lock(&mc->mu);
            if (mc->n_requests < 64) {
                char *bcopy = (char *)malloc(content_len + 1u);
                if (bcopy) {
                    memcpy(bcopy, buf + hdr_end, content_len);
                    bcopy[content_len] = '\0';
                    mc->bodies[mc->n_requests] = bcopy;
                    mc->body_lens[mc->n_requests] = content_len;
                }
            }
            if (strstr(buf, "Content-Type: application/json\r\n") != NULL) mc->ct_matches++;
            if (mc->expected_auth && strstr(buf, mc->expected_auth) != NULL) mc->auth_matches++;
            mc->n_requests++;
            pthread_mutex_unlock(&mc->mu);
        }
        free(buf);
    }
    return NULL;
}

typedef struct {
    int         listen_fd;
    _Atomic int stop;
    int         accepted_fds[64];
    int         n_accepted;
} StalledCollector;

static void *stalled_collector_main(void *arg) {
    StalledCollector *sc = (StalledCollector *)arg;
    while (!atomic_load(&sc->stop)) {
        struct pollfd pfd;
        pfd.fd = sc->listen_fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        if (poll(&pfd, 1, 20) <= 0) continue;
        int cfd = accept(sc->listen_fd, NULL, NULL);
        if (cfd >= 0) {
            /* Intentionally NEVER read or write: simulate a completely frozen collector! */
            if (sc->n_accepted < 64) sc->accepted_fds[sc->n_accepted++] = cfd;
            else close(cfd);
        }
    }
    for (int i = 0; i < sc->n_accepted; i++) close(sc->accepted_fds[i]);
    return NULL;
}

/* ============================================================================
 * Test 7: Opt-In OTLP Exporter — OFF vs ON, Live Mock Collector & Redaction
 * ============================================================================ */

static void test_otel_off_and_live_collector(void) {
    /* 7A. Default OFF mode: zero threads, zero spans exported/dropped */
    TriPiOtelConfig off_cfg;
    tripi_otel_config_default(&off_cfg);
    CHECK(!off_cfg.enabled, "OTel default is OFF");
    TriPiOtelExporter *off_exp = tripi_otel_exporter_create(&off_cfg);
    CHECK(off_exp != NULL && !tripi_otel_exporter_is_enabled(off_exp), "OFF exporter created");

    TriPiMetricsConfig mcfg;
    tripi_metrics_config_default(&mcfg);
    TriPiMetrics *m_off = tripi_metrics_create(&mcfg);
    tripi_metrics_attach_otel(m_off, off_exp);

    uint64_t t_off_0 = tripi_metrics_now_mono_ns();
    for (int i = 0; i < 20; i++) {
        TriPiMetricsGuard g;
        tripi_metrics_guard_begin(&g, m_off, "/v1/chat/completions", TRIPI_METRICS_API_OPENAI, "off-req");
        CHECK(tripi_metrics_guard_finish(&g, 200, TRIPI_METRICS_TRANSPORT_OK), "off finish");
    }
    uint64_t off_dur_us = (tripi_metrics_now_mono_ns() - t_off_0) / 1000ULL;

    TriPiMetricsSnapshot s_off;
    tripi_metrics_snapshot(m_off, &s_off);
    CHECK(s_off.otel_spans_enqueued_total == 0u, "OFF enqueued == 0");
    CHECK(s_off.otel_spans_exported_total == 0u, "OFF exported == 0");
    CHECK(s_off.otel_spans_dropped_total == 0u, "OFF dropped == 0");
    CHECK(s_off.otel_queue_capacity == 0u, "OFF queue_cap == 0");
    tripi_metrics_destroy(m_off);
    tripi_otel_exporter_destroy(off_exp);

    /* 7B. Invalid OTel endpoints / header injection cleanly rejected */
    const char *bad_urls[] = {
        NULL, "", "https://127.0.0.1:4318/v1/traces", "ftp://127.0.0.1/x",
        "http://127.0.0.1:99999/v1/traces", "http://127.0.0.1:0/v1/traces",
        "http://127.0.0.1:4318/bad\r\nInject: 1"
    };
    for (size_t i = 0u; i < sizeof(bad_urls) / sizeof(bad_urls[0]); i++) {
        TriPiOtelConfig bc;
        tripi_otel_config_default(&bc);
        bc.enabled = true;
        bc.endpoint = bad_urls[i];
        CHECK(tripi_otel_exporter_create(&bc) == NULL, "invalid OTel URL rejected");
    }
    {
        TriPiOtelConfig bc;
        tripi_otel_config_default(&bc);
        bc.enabled = true;
        bc.endpoint = "http://127.0.0.1:4318/v1/traces";
        bc.auth_header = "Bearer ok\r\nX-Evil: 1";
        CHECK(tripi_otel_exporter_create(&bc) == NULL, "CRLF auth_header rejected");
    }

    /* 7C. Live local loopback mock OTLP collector + strict redaction verification */
    uint16_t port = 0u;
    int lfd = bind_loopback_listener(&port);
    MockCollector mc;
    memset(&mc, 0, sizeof(mc));
    mc.listen_fd = lfd;
    mc.expected_auth = "Authorization: Bearer collector-ingest-secret\r\n";
    pthread_mutex_init(&mc.mu, NULL);
    pthread_t mct;
    CHECK(pthread_create(&mct, NULL, mock_collector_main, &mc) == 0, "start mock collector");

    char endpoint[128];
    snprintf(endpoint, sizeof(endpoint), "http://127.0.0.1:%u/v1/traces", (unsigned)port);

    TriPiOtelConfig on_cfg;
    tripi_otel_config_default(&on_cfg);
    on_cfg.enabled            = true;
    on_cfg.endpoint           = endpoint;
    on_cfg.service_name       = "tripi-test-server";
    on_cfg.build_revision     = "rev-otel-test";
    on_cfg.auth_header        = "Bearer collector-ingest-secret";
    on_cfg.queue_capacity     = 64u;
    on_cfg.batch_size         = 4u;
    on_cfg.flush_interval_ms  = 25;
    on_cfg.connect_timeout_ms = 500;
    on_cfg.write_timeout_ms   = 500;
    on_cfg.read_timeout_ms    = 500;
    on_cfg.shutdown_drain_ms  = 1000;
    on_cfg.sample_rate        = 1.0;

    TriPiOtelExporter *exp = tripi_otel_exporter_create(&on_cfg);
    CHECK(exp != NULL && tripi_otel_exporter_is_enabled(exp), "ON exporter created");

    TriPiMetrics *m = tripi_metrics_create(&mcfg);
    tripi_metrics_attach_otel(m, exp);

    for (int i = 0; i < 12; i++) {
        char rid[48];
        snprintf(rid, sizeof(rid), "trace-req-%02d", i);
        TriPiMetricsGuard g;
        tripi_metrics_guard_begin(&g, m, "/v1/chat/completions?api_key=sk-urlsecret12345",
                                  TRIPI_METRICS_API_OPENAI, rid);
        tripi_metrics_guard_set_model(&g, "gemma-4-e2b");
        /* Deliberately attach sensitive prompts & secrets to prove strict redaction! */
        tripi_metrics_guard_add_trace_attr(&g, "prompt", "SUPER_SECRET_USER_PROMPT_DO_NOT_LEAK");
        tripi_metrics_guard_add_trace_attr(&g, "messages", "PRIVATE_CHAT_HISTORY_XYZ");
        tripi_metrics_guard_add_trace_attr(&g, "authorization", "Bearer sk-user-secret-987654321");
        tripi_metrics_guard_add_trace_attr(&g, "x-api-key", "api-key-value-secret-111");
        tripi_metrics_guard_add_trace_attr(&g, "safe.note",
                                           "diag Bearer sk-embedded-token-555555&api_key=mysecretkey");

        tripi_metrics_guard_on_enqueue(&g);
        tripi_metrics_guard_on_admit(&g);
        tripi_metrics_guard_on_prefill_start(&g);
        tripi_metrics_guard_on_first_token(&g);
        tripi_metrics_guard_on_wire_chunk(&g, 32u);

        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome = (i == 11) ? TRIPI_METRICS_INFER_ERROR : TRIPI_METRICS_INFER_OK;
        ir.prompt_tokens = 100u;
        ir.generated_tokens = 12u;
        ir.cached_tokens = 40u;
        if (i == 11) {
            ir.error_message = "upstream rejected sk-errortoken123456 password=topsecret";
        }
        CHECK(tripi_metrics_guard_on_infer_complete(&g, &ir), "otel infer complete");
        CHECK(tripi_metrics_guard_finish(&g, i == 11 ? 500 : 200,
                                         i == 11 ? TRIPI_METRICS_TRANSPORT_SERVER_ERROR
                                                 : TRIPI_METRICS_TRANSPORT_OK),
              "otel http finish");
    }

    CHECK(tripi_otel_exporter_flush(exp, 2000) == 0, "live OTLP collector flush succeeded");

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(m, &snap);
    CHECKF(snap.otel_spans_enqueued_total == 12u, "enqueued=%llu", (unsigned long long)snap.otel_spans_enqueued_total);
    CHECKF(snap.otel_spans_exported_total == 12u, "exported=%llu", (unsigned long long)snap.otel_spans_exported_total);
    CHECK(snap.otel_spans_dropped_total == 0u, "dropped == 0 on healthy collector");
    CHECK(snap.otel_export_errors_total == 0u, "errors == 0 on healthy collector");
    CHECK(snap.otel_queue_capacity == 64u, "queue capacity reported");

    /* Validate Prometheus includes OTel counters cleanly */
    size_t plen = 0u;
    char *prom = format_prom_alloc(&snap, &plen);
    assert_prom_valid(prom, plen, NULL, 0u);
    CHECK(strstr(prom, "tripi_otel_spans_exported_total 12\n") != NULL, "prom otel exported == 12");
    CHECK(strstr(prom, "tripi_otel_spans_dropped_total 0\n") != NULL, "prom otel dropped == 0");
    free(prom);

    /* Destroy exporter BEFORE stopping collector to test clean drain shutdown */
    tripi_metrics_attach_otel(m, NULL);
    tripi_otel_exporter_destroy(exp);
    tripi_metrics_destroy(m);

    atomic_store(&mc.stop, 1);
    pthread_join(mct, NULL);
    close(lfd);

    /* Inspect every captured OTLP JSON payload */
    CHECK(mc.n_requests >= 1, "mock collector received >= 1 HTTP POST batch");
    CHECK(mc.ct_matches == mc.n_requests, "all batches sent Content-Type: application/json");
    CHECK(mc.auth_matches == mc.n_requests, "all batches sent collector Authorization header");

    const char *must_not_leak[] = {
        "SUPER_SECRET_USER_PROMPT_DO_NOT_LEAK",
        "PRIVATE_CHAT_HISTORY_XYZ",
        "sk-user-secret-987654321",
        "api-key-value-secret-111",
        "sk-embedded-token-555555",
        "mysecretkey",
        "sk-errortoken123456",
        "topsecret",
        "sk-urlsecret12345",
        "collector-ingest-secret",
    };

    size_t total_received_spans = 0u;
    bool saw_redacted_marker = false;
    for (int r = 0; r < mc.n_requests && r < 64; r++) {
        CHECK(mc.bodies[r] != NULL, "captured body non-null");
        for (size_t k = 0u; k < sizeof(must_not_leak) / sizeof(must_not_leak[0]); k++) {
            CHECKF(strstr(mc.bodies[r], must_not_leak[k]) == NULL,
                   "OTLP payload leaked secret/prompt '%s'", must_not_leak[k]);
        }
        if (strstr(mc.bodies[r], "[REDACTED]") != NULL) saw_redacted_marker = true;

        char jerr[128];
        TriPiJson *j = tripi_json_parse_ex(mc.bodies[r], mc.body_lens[r],
                                           TRIPI_JSON_PARSE_STRICT, jerr, sizeof(jerr));
        CHECKF(j != NULL, "invalid OTLP JSON in batch %d: %s", r, jerr);
        const TriPiJson *rs = tripi_json_at(tripi_json_get(j, "resourceSpans"), 0u);
        CHECK(rs != NULL, "resourceSpans[0] present");
        const TriPiJson *ss = tripi_json_at(tripi_json_get(rs, "scopeSpans"), 0u);
        CHECK(ss != NULL, "scopeSpans[0] present");
        const TriPiJson *spans = tripi_json_get(ss, "spans");
        CHECK(spans != NULL && spans->type == TRIPI_JSON_ARRAY, "spans array present");
        size_t ns = tripi_json_len(spans);
        for (size_t s = 0u; s < ns; s++) {
            const TriPiJson *sp = tripi_json_at(spans, s);
            const char *tid = tripi_json_get_str(sp, "traceId", "");
            const char *sid = tripi_json_get_str(sp, "spanId", "");
            CHECK(strlen(tid) == 32u, "32-hex traceId");
            CHECK(strlen(sid) == 16u, "16-hex spanId");
            CHECK(tripi_json_get(sp, "startTimeUnixNano") != NULL, "startTimeUnixNano");
            CHECK(tripi_json_get(sp, "endTimeUnixNano") != NULL, "endTimeUnixNano");
        }
        total_received_spans += ns;
        tripi_json_free(j);
        free(mc.bodies[r]);
    }
    CHECKF(total_received_spans == 12u, "collector received exact 12 spans (got %zu)", total_received_spans);
    CHECK(saw_redacted_marker, "redacted marker present in OTLP spans");
    pthread_mutex_destroy(&mc.mu);

    /* 7D. sample_rate = 0.0 emits zero spans even when enabled */
    {
        TriPiOtelConfig zcfg;
        tripi_otel_config_default(&zcfg);
        zcfg.enabled     = true;
        zcfg.endpoint    = "http://127.0.0.1:4318/v1/traces";
        zcfg.sample_rate = 0.0;
        TriPiOtelExporter *zexp = tripi_otel_exporter_create(&zcfg);
        CHECK(zexp != NULL, "sample_rate=0 exporter created");
        TriPiMetrics *mz = tripi_metrics_create(&mcfg);
        tripi_metrics_attach_otel(mz, zexp);
        for (int i = 0; i < 10; i++) {
            TriPiMetricsGuard gz;
            tripi_metrics_guard_begin(&gz, mz, "/health", TRIPI_METRICS_API_SYSTEM, "unsampled");
            CHECK(tripi_metrics_guard_finish(&gz, 200, TRIPI_METRICS_TRANSPORT_OK), "unsampled finish");
        }
        TriPiOtelStats zs;
        tripi_otel_exporter_stats(zexp, &zs);
        CHECK(zs.spans_enqueued == 0u && zs.spans_exported == 0u && zs.spans_dropped == 0u,
              "sample_rate=0.0 enqueues zero spans");
        tripi_metrics_attach_otel(mz, NULL);
        tripi_otel_exporter_destroy(zexp);
        tripi_metrics_destroy(mz);
    }

    printf("  [PASS] test_otel_off_and_live_collector (OFF=%llu us/20req, ON=12/12 exported, 0 leaks, strict OTLP JSON)\n",
           (unsigned long long)off_dur_us);
}

/* ============================================================================
 * Test 8: Deliberately Stalled Loopback Collector — Zero Blocking & Backpressure
 * ============================================================================ */

static void test_otel_stalled_collector_backpressure(void) {
    uint16_t port = 0u;
    int lfd = bind_loopback_listener(&port);
    StalledCollector sc;
    memset(&sc, 0, sizeof(sc));
    sc.listen_fd = lfd;
    pthread_t sct;
    CHECK(pthread_create(&sct, NULL, stalled_collector_main, &sc) == 0, "start stalled collector");

    char endpoint[128];
    snprintf(endpoint, sizeof(endpoint), "http://127.0.0.1:%u/v1/traces", (unsigned)port);

    TriPiOtelConfig cfg;
    tripi_otel_config_default(&cfg);
    cfg.enabled            = true;
    cfg.endpoint           = endpoint;
    cfg.queue_capacity     = 16u;
    cfg.batch_size         = 4u;
    cfg.flush_interval_ms  = 15;
    cfg.connect_timeout_ms = 80;
    cfg.write_timeout_ms   = 80;
    cfg.read_timeout_ms    = 80;
    cfg.shutdown_drain_ms  = 120;
    cfg.sample_rate        = 1.0;

    TriPiOtelExporter *exp = tripi_otel_exporter_create(&cfg);
    CHECK(exp != NULL, "stalled test exporter created");

    TriPiMetricsConfig mcfg;
    tripi_metrics_config_default(&mcfg);
    TriPiMetrics *m = tripi_metrics_create(&mcfg);
    tripi_metrics_attach_otel(m, exp);

    /* Flood 200 inference requests rapidly while collector is completely stalled! */
    uint64_t t0 = tripi_metrics_now_mono_ns();
    uint64_t max_single_us = 0u;
    for (int i = 0; i < 200; i++) {
        uint64_t r0 = tripi_metrics_now_mono_ns();
        TriPiMetricsGuard g;
        tripi_metrics_guard_begin(&g, m, "/v1/chat/completions", TRIPI_METRICS_API_OPENAI, "stalled-req");
        tripi_metrics_guard_set_model(&g, "gemma-4-e2b");
        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome = TRIPI_METRICS_INFER_OK;
        ir.prompt_tokens = 32u;
        ir.generated_tokens = 8u;
        CHECK(tripi_metrics_guard_on_infer_complete(&g, &ir), "stalled infer complete");
        CHECK(tripi_metrics_guard_finish(&g, 200, TRIPI_METRICS_TRANSPORT_OK), "stalled finish");
        uint64_t rus = (tripi_metrics_now_mono_ns() - r0) / 1000ULL;
        if (rus > max_single_us) max_single_us = rus;
    }
    uint64_t flood_ms = (tripi_metrics_now_mono_ns() - t0) / 1000000ULL;
    /* All 200 request finishes must be strictly non-blocking (never waiting on 80ms socket timeout!) */
    CHECKF(flood_ms < 250u, "stalled collector blocked request path! flood took %llu ms",
           (unsigned long long)flood_ms);

    /* Allow at least one worker read timeout (80ms) to fire */
    struct timespec nap = { 0, 140 * 1000 * 1000L };
    nanosleep(&nap, NULL);

    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(m, &snap);
    CHECK(snap.http_requests_total == 200u, "all 200 HTTP requests observed");
    CHECK(snap.otel_spans_exported_total == 0u, "0 spans exported to stalled collector");
    CHECKF(snap.otel_spans_dropped_total >= 150u,
           "expected >= 150 dropped spans under queue_cap=16 backpressure, got %llu",
           (unsigned long long)snap.otel_spans_dropped_total);
    CHECKF(snap.otel_export_errors_total >= 1u,
           "expected >= 1 bounded export timeout error, got %llu",
           (unsigned long long)snap.otel_export_errors_total);

    size_t plen = 0u;
    char *prom = format_prom_alloc(&snap, &plen);
    assert_prom_valid(prom, plen, NULL, 0u);
    char drop_line[96];
    snprintf(drop_line, sizeof(drop_line), "tripi_otel_spans_dropped_total %llu\n",
             (unsigned long long)snap.otel_spans_dropped_total);
    CHECK(strstr(prom, drop_line) != NULL, "Prometheus exposes exact tripi_otel_spans_dropped_total");
    free(prom);

    /* Verify bounded clean shutdown even while worker is mid-timeout on stalled socket */
    tripi_metrics_attach_otel(m, NULL);
    uint64_t sd0 = tripi_metrics_now_mono_ns();
    tripi_otel_exporter_destroy(exp);
    uint64_t sd_ms = (tripi_metrics_now_mono_ns() - sd0) / 1000000ULL;
    CHECKF(sd_ms < 600u, "exporter shutdown hung on stalled collector (%llu ms)", (unsigned long long)sd_ms);

    tripi_metrics_destroy(m);

    /* 8B. Verify stop_efd interrupts a long 5000ms stalled-socket poll within shutdown_drain_ms! */
    {
        TriPiOtelConfig lcfg;
        tripi_otel_config_default(&lcfg);
        lcfg.enabled            = true;
        lcfg.endpoint           = endpoint;
        lcfg.queue_capacity     = 8u;
        lcfg.batch_size         = 1u;
        lcfg.flush_interval_ms  = 10;
        lcfg.connect_timeout_ms = 5000;
        lcfg.write_timeout_ms   = 5000;
        lcfg.read_timeout_ms    = 5000;
        lcfg.shutdown_drain_ms  = 100;
        TriPiOtelExporter *lexp = tripi_otel_exporter_create(&lcfg);
        CHECK(lexp != NULL, "long-timeout exporter created");
        TriPiOtelSpan sp;
        memset(&sp, 0, sizeof(sp));
        sp.trace_id[0] = 1u;
        sp.span_id[0]  = 1u;
        strcpy(sp.route, "/v1/chat/completions");
        CHECK(tripi_otel_exporter_enqueue(lexp, &sp) == 0, "enqueue span to stall worker");
        /* Let worker connect and block inside 5000ms read poll */
        struct timespec wnap = { 0, 40 * 1000 * 1000L };
        nanosleep(&wnap, NULL);
        uint64_t t_int0 = tripi_metrics_now_mono_ns();
        tripi_otel_exporter_destroy(lexp);
        uint64_t t_int_ms = (tripi_metrics_now_mono_ns() - t_int0) / 1000000ULL;
        CHECKF(t_int_ms < 500u, "stop_efd failed to interrupt 5000ms stalled poll (took %llu ms)",
               (unsigned long long)t_int_ms);
    }

    atomic_store(&sc.stop, 1);
    pthread_join(sct, NULL);
    close(lfd);

    printf("  [PASS] test_otel_stalled_collector_backpressure (200 reqs in %llu ms, max=%llu us, dropped=%llu, errors=%llu, shutdown=%llu ms)\n",
           (unsigned long long)flood_ms, (unsigned long long)max_single_us,
           (unsigned long long)snap.otel_spans_dropped_total,
           (unsigned long long)snap.otel_export_errors_total,
           (unsigned long long)sd_ms);
}

static void test_concurrent_otel_and_scrape(void) {
    uint16_t port = 0u;
    int lfd = bind_loopback_listener(&port);
    MockCollector mc;
    memset(&mc, 0, sizeof(mc));
    mc.listen_fd = lfd;
    pthread_mutex_init(&mc.mu, NULL);
    pthread_t mct;
    CHECK(pthread_create(&mct, NULL, mock_collector_main, &mc) == 0, "start concurrent mock collector");

    char endpoint[128];
    snprintf(endpoint, sizeof(endpoint), "http://127.0.0.1:%u/v1/traces", (unsigned)port);

    TriPiOtelConfig ocfg;
    tripi_otel_config_default(&ocfg);
    ocfg.enabled            = true;
    ocfg.endpoint           = endpoint;
    ocfg.queue_capacity     = 64u;
    ocfg.batch_size         = 8u;
    ocfg.flush_interval_ms  = 20;
    ocfg.connect_timeout_ms = 500;
    ocfg.write_timeout_ms   = 500;
    ocfg.read_timeout_ms    = 500;
    ocfg.shutdown_drain_ms  = 1000;
    ocfg.sample_rate        = 1.0;

    TriPiOtelExporter *exp = tripi_otel_exporter_create(&ocfg);
    CHECK(exp != NULL, "concurrent otel exporter created");

    TriPiMetricsConfig mcfg;
    tripi_metrics_config_default(&mcfg);
    TriPiMetrics *m = tripi_metrics_create(&mcfg);
    CHECK(m != NULL, "concurrent otel metrics created");
    tripi_metrics_attach_otel(m, exp);

    _Atomic int stop_scrapers = 0;
    _Atomic int scrapes_done = 0;
    pthread_t wthreads[4], sthread;
    StressCtx wctx[4], sctx;

    sctx.m = m;
    sctx.tid = 0;
    sctx.stop_scrapers = &stop_scrapers;
    sctx.scrapes_done = &scrapes_done;
    CHECK(pthread_create(&sthread, NULL, scraper_thread_fn, &sctx) == 0, "spawn otel scraper");

    for (int i = 0; i < 4; i++) {
        wctx[i].m = m;
        wctx[i].tid = i;
        wctx[i].iters = 40;
        wctx[i].stop_scrapers = &stop_scrapers;
        wctx[i].scrapes_done = &scrapes_done;
        CHECK(pthread_create(&wthreads[i], NULL, writer_thread_fn, &wctx[i]) == 0, "spawn otel writer");
    }
    for (int i = 0; i < 4; i++) pthread_join(wthreads[i], NULL);
    atomic_store(&stop_scrapers, 1);
    pthread_join(sthread, NULL);

    (void)tripi_otel_exporter_flush(exp, 2000);
    TriPiMetricsSnapshot snap;
    tripi_metrics_snapshot(m, &snap);
    CHECK(snap.http_requests_total == 160u, "exact 160 concurrent requests with OTel attached");
    CHECK(snap.otel_spans_enqueued_total + snap.otel_spans_dropped_total >= 160u,
          "every sampled span either enqueued or accounted as dropped");

    tripi_metrics_attach_otel(m, NULL);
    tripi_otel_exporter_destroy(exp);
    tripi_metrics_destroy(m);

    atomic_store(&mc.stop, 1);
    pthread_join(mct, NULL);
    close(lfd);
    for (int r = 0; r < mc.n_requests && r < 64; r++) free(mc.bodies[r]);
    pthread_mutex_destroy(&mc.mu);

    printf("  [PASS] test_concurrent_otel_and_scrape (160 reqs, exported=%llu, dropped=%llu, scrapes=%d)\n",
           (unsigned long long)snap.otel_spans_exported_total,
           (unsigned long long)snap.otel_spans_dropped_total,
           atomic_load(&scrapes_done));
}

int main(void) {
    printf("=== TriPi H3 Metrics & OTLP Exporter Unit Suite ===\n");
    test_prometheus_validator_negative();
    test_fixed_snapshot_golden_and_overflow();
    test_histogram_boundaries_and_hygiene();
    test_single_observation_and_timing_separation();
    test_bounded_cardinality_and_hygiene();
    test_s5_slots_and_json_compat();
    test_concurrent_writers_and_scrapes();
    test_otel_off_and_live_collector();
    test_otel_stalled_collector_backpressure();
    test_concurrent_otel_and_scrape();
    printf("=== ALL H3 METRICS & OTLP TESTS PASSED ===\n");
    return 0;
}
