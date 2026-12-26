/*
 * tripi_auth.c - Scoped Principal Authentication, Access Policy, CORS Preflight,
 *                Shared Per-Tenant Quotas, and Recall Isolation Guard (H2).
 *
 * Server-only module: depends only on tripi_strict_cfg, tripi_json, tripi_hash,
 * tripi_time, and POSIX pthreads. Zero libtripi_engine.map changes; never terminates process.
 */
#define _GNU_SOURCE

#include "tripi_auth.h"

#include <ctype.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_strict_cfg.h"
#include "tripi_time.h"

/* Atomic state bits on TriPiAuthQuotaLease.state */
enum {
    LEASE_FLAG_ACQUIRED   = 1u << 0,
    LEASE_FLAG_RECONCILED = 1u << 1,
    LEASE_FLAG_RELEASED   = 1u << 2,
};

/* Sentinel tenant_index for no-op leases (legacy mode or bypassed control routes). */
#define LEASE_TENANT_BYPASS UINT32_MAX

/* SHA-256("") = e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 */
static const uint8_t EMPTY_SHA256_DIGEST[TRIPI_SHA256_BYTES] = {
    0xe3u, 0xb0u, 0xc4u, 0x42u, 0x98u, 0xfcu, 0x1cu, 0x14u,
    0x9au, 0xfbu, 0xf4u, 0xc8u, 0x99u, 0x6fu, 0xb9u, 0x24u,
    0x27u, 0xaeu, 0x41u, 0xe4u, 0x64u, 0x9bu, 0x93u, 0x4cu,
    0xa4u, 0x95u, 0x99u, 0x1bu, 0x78u, 0x52u, 0xb8u, 0x55u,
};

typedef struct {
    bool            active;
    uint8_t         digest[TRIPI_SHA256_BYTES];
    uint32_t        tenant_index;
    TriPiAuthScopes scopes;
    char            key_id[TRIPI_AUTH_KEY_ID_MAX_LEN + 1u];
    char            fingerprint[TRIPI_AUTH_FINGERPRINT_HEX_LEN + 1u];
} AuthKeySlot;

/* Sliding-window sub-bucket configuration: 600 buckets x 0.1s = 60.0s window
 * with 0.1s granularity (eliminates fixed-window 2x boundary bursts while keeping
 * exact integer request/token accounting and O(1) amortized updates). */
#define TRIPI_AUTH_SLIDING_SLOTS    600u
#define TRIPI_AUTH_SLIDING_TICK_SEC 0.1

typedef struct {
    uint64_t requests;
    uint64_t tokens;
} AuthWindowSlot;

typedef struct {
    bool                  active;
    char                  tenant_id[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    TriPiAuthTenantLimits limits;
    pthread_mutex_t       mu;
    bool                  mu_init;

    /* Mutable sliding-window quota state (guarded by mu) */
    bool                  window_initialized;
    double                window_start_sec;
    int64_t               cur_tick;          /* floor(now / TRIPI_AUTH_SLIDING_TICK_SEC) */
    uint64_t              window_epoch;
    uint64_t              in_flight;
    uint64_t              requests_in_window;
    uint64_t              tokens_in_window;
    uint64_t              next_lease_id;
    AuthWindowSlot       *ring;              /* TRIPI_AUTH_SLIDING_SLOTS sub-buckets */

    /* Cumulative accounting counters (guarded by mu) */
    uint64_t              total_acquires;
    uint64_t              total_releases;
    uint64_t              total_reconciles;
    uint64_t              total_tokens_reconciled;
    uint64_t              denied_concurrent;
    uint64_t              denied_rpm;
    uint64_t              denied_tpm;
} AuthTenantBucket;

typedef struct {
    char     origins[TRIPI_AUTH_CORS_MAX_ORIGINS][TRIPI_AUTH_CORS_ITEM_MAX_LEN + 1u];
    size_t   n_origins;
    bool     wildcard_origin;
    bool     localhost_default; /* NONE mode default: non-wildcard loopback-only */
    char     methods[TRIPI_AUTH_CORS_MAX_METHODS][32];
    size_t   n_methods;
    char     headers[TRIPI_AUTH_CORS_MAX_HEADERS][128];
    size_t   n_headers;
    bool     allow_credentials;
    uint32_t max_age_seconds;
} AuthCorsState;

struct TriPiAuthImpl {
    TriPiAuthMode    mode;
    bool             admin_enabled;
    uint8_t          legacy_key_digest[TRIPI_SHA256_BYTES];
    char             legacy_bearer_sha256_hex[TRIPI_SHA256_HEX];
    char             legacy_fingerprint[TRIPI_AUTH_FINGERPRINT_HEX_LEN + 1u];

    /* Always allocated at fixed TRIPI_AUTH_MAX_KEYS size for constant-time scan */
    AuthKeySlot      keys[TRIPI_AUTH_MAX_KEYS];
    size_t           n_keys;

    AuthTenantBucket tenants[TRIPI_AUTH_MAX_TENANTS];
    size_t           n_tenants;

    AuthCorsState    cors;

    TriPiAuthClockFn clock_fn;
    void            *clock_ctx;
    uint64_t         bypass_lease_seq; /* atomic via __atomic_add_fetch */
};

/* ============================================================================
 * Internal Security, String & Time Helpers
 * ============================================================================ */

static void auth_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static void auth_secure_zero(void *p, size_t n) {
    if (!p || n == 0u) return;
    volatile unsigned char *vp = (volatile unsigned char *)p;
    for (size_t i = 0; i < n; i++) vp[i] = 0u;
}

static double auth_now_sec(const struct TriPiAuthImpl *impl) {
    if (impl && impl->clock_fn) {
        return impl->clock_fn(impl->clock_ctx);
    }
    return tripi_mono_sec();
}

/* Constant-time 32-byte equality using volatile byte loads and branchless zero test.
 * Returns 1u if equal, 0u otherwise. */
static uint32_t auth_ct_eq32(const uint8_t a[TRIPI_SHA256_BYTES],
                             const uint8_t b[TRIPI_SHA256_BYTES]) {
    const volatile uint8_t *va = (const volatile uint8_t *)a;
    const volatile uint8_t *vb = (const volatile uint8_t *)b;
    uint32_t diff = 0u;
    for (size_t i = 0; i < TRIPI_SHA256_BYTES; i++) {
        diff |= (uint32_t)(va[i] ^ vb[i]);
    }
    return ((diff | (0u - diff)) >> 31) ^ 1u;
}

static bool auth_strncaseeq(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static bool auth_strcaseeq(const char *a, const char *b) {
    if (!a || !b) return false;
    size_t la = strlen(a);
    size_t lb = strlen(b);
    if (la != lb) return false;
    return auth_strncaseeq(a, b, la);
}

static bool auth_is_tchar(unsigned char c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
        return true;
    }
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'':
        case '*': case '+': case '-': case '.': case '^': case '_':
        case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

static bool auth_is_vchar(unsigned char c) {
    return (c >= 0x21u && c <= 0x7Eu);
}

static bool auth_is_safe_id_char(unsigned char c) {
    return ((c >= 'A' && c <= 'Z') ||
            (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') ||
            c == '.' || c == '_' || c == '-');
}

static bool auth_is_alnum(unsigned char c) {
    return ((c >= 'A' && c <= 'Z') ||
            (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9'));
}

static int auth_hex_val(unsigned char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

/* Compute safe 16-hex double-hash fingerprint of a 32-byte digest (never exposes digest). */
static void auth_compute_fingerprint(const uint8_t digest[TRIPI_SHA256_BYTES],
                                     char out_fp[TRIPI_AUTH_FINGERPRINT_HEX_LEN + 1u]) {
    static const char DOMAIN[] = "tripi-auth-fp-v1:";
    TriPiSha256 ctx;
    uint8_t d2[TRIPI_SHA256_BYTES];
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_init(&ctx);
    tripi_sha256_update(&ctx, DOMAIN, sizeof(DOMAIN) - 1u);
    tripi_sha256_update(&ctx, digest, TRIPI_SHA256_BYTES);
    tripi_sha256_final(&ctx, d2);
    tripi_sha256_hex(d2, hex);
    memcpy(out_fp, hex, TRIPI_AUTH_FINGERPRINT_HEX_LEN);
    out_fp[TRIPI_AUTH_FINGERPRINT_HEX_LEN] = '\0';
    auth_secure_zero(d2, sizeof(d2));
    auth_secure_zero(hex, sizeof(hex));
}

static uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
}

/* ============================================================================
 * Public Pure Validators & Safe Redaction
 * ============================================================================ */

bool tripi_auth_ct_digest_eq(const uint8_t a[TRIPI_SHA256_BYTES],
                             const uint8_t b[TRIPI_SHA256_BYTES]) {
    if (!a || !b) return false;
    return auth_ct_eq32(a, b) == 1u;
}

bool tripi_auth_tenant_id_valid(const char *s, size_t len) {
    if (!s || len == 0u || len > TRIPI_AUTH_TENANT_MAX_LEN) return false;
    if (!auth_is_alnum((unsigned char)s[0])) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\0' || !auth_is_safe_id_char(c)) return false;
        if (i + 1u < len && s[i] == '.' && s[i + 1u] == '.') return false;
    }
    return true;
}

bool tripi_auth_conv_id_valid(const char *s, size_t len) {
    if (!s || len == 0u || len > TRIPI_AUTH_CONV_MAX_LEN) return false;
    if (!auth_is_alnum((unsigned char)s[0])) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\0' || !auth_is_safe_id_char(c)) return false;
        if (i + 1u < len && s[i] == '.' && s[i + 1u] == '.') return false;
    }
    return true;
}

static bool auth_key_id_valid(const char *s, size_t len) {
    if (!s || len == 0u || len > TRIPI_AUTH_KEY_ID_MAX_LEN) return false;
    if (!auth_is_alnum((unsigned char)s[0])) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\0' || !auth_is_safe_id_char(c)) return false;
        if (i + 1u < len && s[i] == '.' && s[i + 1u] == '.') return false;
    }
    return true;
}

int tripi_auth_parse_key_sha256(const char *hex, size_t len,
                                uint8_t out_digest[TRIPI_SHA256_BYTES],
                                char *err_buf, size_t err_cap) {
    if (!hex || !out_digest) {
        auth_set_err(err_buf, err_cap, "null key_sha256 argument");
        return -1;
    }
    if (len != TRIPI_AUTH_SHA256_HEX_LEN) {
        auth_set_err(err_buf, err_cap,
                     "key_sha256 must be exactly %u hexadecimal characters (got %zu)",
                     TRIPI_AUTH_SHA256_HEX_LEN, len);
        return -1;
    }
    uint8_t dig[TRIPI_SHA256_BYTES];
    bool seen_byte[256];
    memset(seen_byte, 0, sizeof(seen_byte));
    size_t distinct_bytes = 0u;

    for (size_t i = 0; i < TRIPI_SHA256_BYTES; i++) {
        int hi = auth_hex_val((unsigned char)hex[i * 2u]);
        int lo = auth_hex_val((unsigned char)hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) {
            auth_secure_zero(dig, sizeof(dig));
            auth_set_err(err_buf, err_cap, "key_sha256 contains non-hexadecimal character");
            return -1;
        }
        uint8_t b = (uint8_t)((hi << 4) | lo);
        dig[i] = b;
        if (!seen_byte[b]) {
            seen_byte[b] = true;
            distinct_bytes++;
        }
    }

    /* High-entropy / degenerate digest guard:
     * Reject SHA-256("") and low-entropy/placeholder repeating hex patterns (<12 distinct bytes).
     * A real SHA-256 digest has ~30 distinct bytes; P(<12 distinct bytes) < 1e-21. */
    if (distinct_bytes < 12u) {
        auth_secure_zero(dig, sizeof(dig));
        auth_set_err(err_buf, err_cap,
                     "key_sha256 rejected as low-entropy/placeholder digest (%zu distinct bytes; require >= 12)",
                     distinct_bytes);
        return -1;
    }
    if (auth_ct_eq32(dig, EMPTY_SHA256_DIGEST) == 1u) {
        auth_secure_zero(dig, sizeof(dig));
        auth_set_err(err_buf, err_cap,
                     "key_sha256 matches SHA-256 of empty string and is forbidden");
        return -1;
    }

    memcpy(out_digest, dig, TRIPI_SHA256_BYTES);
    auth_secure_zero(dig, sizeof(dig));
    return 0;
}

void tripi_auth_redact_credential(const char *raw_secret, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    if (!raw_secret || !raw_secret[0]) {
        snprintf(out, out_cap, "<none>");
    } else {
        snprintf(out, out_cap, "[REDACTED]");
    }
}

int tripi_auth_principal_log_id(const TriPiAuthPrincipal *p, char *out, size_t out_cap) {
    if (!p || !out || out_cap < 2u) return -1;
    const char *mode_s = (p->mode == TRIPI_AUTH_MODE_SCOPED)     ? "scoped"
                       : (p->mode == TRIPI_AUTH_MODE_LEGACY_KEY) ? "legacy_key"
                                                                 : "none";
    const char *ten = p->tenant_id[0] ? p->tenant_id : "anonymous";
    const char *kid = p->key_id[0] ? p->key_id : (p->fingerprint[0] ? p->fingerprint : "none");
    int n = snprintf(out, out_cap, "mode=%s auth=%s tenant=%s key=%s scopes=0x%x",
                     mode_s, p->authenticated ? "true" : "false", ten, kid, (unsigned)p->scopes);
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}

/* ============================================================================
 * CORS Validation & Formatting Helpers
 * ============================================================================ */

static bool auth_valid_cors_origin_str(const char *s, size_t len, bool allow_wildcard) {
    if (!s || len == 0u || len > TRIPI_AUTH_CORS_ITEM_MAX_LEN) return false;
    if (len == 1u && s[0] == '*') return allow_wildcard;

    size_t pos = 0u;
    if (len > 7u && memcmp(s, "http://", 7u) == 0) {
        pos = 7u;
    } else if (len > 8u && memcmp(s, "https://", 8u) == 0) {
        pos = 8u;
    } else {
        return false;
    }
    if (pos >= len) return false;

    /* Host[:port] with no path '/', query '?', fragment '#', whitespace, or CTLs */
    if (s[pos] == '[') {
        size_t close = pos + 1u;
        while (close < len && s[close] != ']') {
            unsigned char c = (unsigned char)s[close];
            bool ok = ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                       (c >= 'A' && c <= 'F') || c == ':' || c == '.');
            if (!ok) return false;
            close++;
        }
        if (close <= pos + 1u || close >= len || s[close] != ']') return false;
        pos = close + 1u;
    } else {
        size_t host_start = pos;
        while (pos < len && s[pos] != ':') {
            unsigned char c = (unsigned char)s[pos];
            if (c <= 0x20u || c >= 0x7Fu) return false;
            if (c == '/' || c == '?' || c == '#' || c == '@' || c == '\\' ||
                c == '[' || c == ']' || c == '*' || c == ',') {
                return false;
            }
            pos++;
        }
        if (pos == host_start) return false;
    }

    if (pos == len) return true;
    if (s[pos] != ':') return false;
    pos++;
    if (pos == len || len - pos > 5u) return false;
    uint32_t port = 0u;
    for (size_t i = pos; i < len; i++) {
        if (s[i] < '0' || s[i] > '9') return false;
        port = port * 10u + (uint32_t)(s[i] - '0');
    }
    return (port >= 1u && port <= 65535u);
}

static bool auth_valid_cors_method_str(const char *s, size_t len) {
    if (!s || len == 0u || len >= 16u) return false;
    static const char *const ALLOWED_METHODS[] = {
        "GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"
    };
    for (size_t i = 0; i < sizeof(ALLOWED_METHODS) / sizeof(ALLOWED_METHODS[0]); i++) {
        if (strlen(ALLOWED_METHODS[i]) == len && memcmp(s, ALLOWED_METHODS[i], len) == 0) {
            return true;
        }
    }
    return false;
}

static bool auth_valid_cors_header_str(const char *s, size_t len) {
    if (!s || len == 0u || len >= 128u) return false;
    for (size_t i = 0; i < len; i++) {
        if (!auth_is_tchar((unsigned char)s[i])) return false;
    }
    return true;
}

static bool auth_is_localhost_origin(const char *s, size_t len) {
    if (!auth_valid_cors_origin_str(s, len, false)) return false;
    size_t pos = 0u;
    if (len > 7u && memcmp(s, "http://", 7u) == 0) {
        pos = 7u;
    } else if (len > 8u && memcmp(s, "https://", 8u) == 0) {
        pos = 8u;
    } else {
        return false;
    }
    const char *rest = s + pos;
    size_t rlen = len - pos;
    if (rlen >= 9u && memcmp(rest, "localhost", 9u) == 0 && (rlen == 9u || rest[9] == ':')) {
        return true;
    }
    if (rlen >= 9u && memcmp(rest, "127.0.0.1", 9u) == 0 && (rlen == 9u || rest[9] == ':')) {
        return true;
    }
    if (rlen >= 5u && memcmp(rest, "[::1]", 5u) == 0 && (rlen == 5u || rest[5] == ':')) {
        return true;
    }
    return false;
}

static void auth_cors_init_defaults(AuthCorsState *cs, bool localhost_safe_default) {
    memset(cs, 0, sizeof(*cs));
    cs->localhost_default = localhost_safe_default;
    static const char *const DEF_METHODS[] = { "GET", "POST", "DELETE", "HEAD", "OPTIONS" };
    for (size_t i = 0; i < sizeof(DEF_METHODS) / sizeof(DEF_METHODS[0]); i++) {
        snprintf(cs->methods[i], sizeof(cs->methods[i]), "%s", DEF_METHODS[i]);
    }
    cs->n_methods = sizeof(DEF_METHODS) / sizeof(DEF_METHODS[0]);

    static const char *const DEF_HEADERS[] = {
        "Authorization", "Content-Type", "X-Tenant-Id", "X-TriPi-Tenant", "X-API-Key", "X-Request-ID"
    };
    for (size_t i = 0; i < sizeof(DEF_HEADERS) / sizeof(DEF_HEADERS[0]); i++) {
        snprintf(cs->headers[i], sizeof(cs->headers[i]), "%s", DEF_HEADERS[i]);
    }
    cs->n_headers         = sizeof(DEF_HEADERS) / sizeof(DEF_HEADERS[0]);
    cs->allow_credentials = false;
    cs->max_age_seconds   = TRIPI_AUTH_CORS_MAX_AGE_DEFAULT;
}

static int auth_cors_apply_config(AuthCorsState *dst, const TriPiAuthCorsConfig *cfg,
                                  char *err_buf, size_t err_cap) {
    if (!dst || !cfg) {
        auth_set_err(err_buf, err_cap, "null CORS configuration");
        return -1;
    }
    if (cfg->n_allowed_origins > TRIPI_AUTH_CORS_MAX_ORIGINS) {
        auth_set_err(err_buf, err_cap, "cors.allowed_origins exceeds max %u", TRIPI_AUTH_CORS_MAX_ORIGINS);
        return -1;
    }
    if (cfg->n_allowed_methods > TRIPI_AUTH_CORS_MAX_METHODS) {
        auth_set_err(err_buf, err_cap, "cors.allowed_methods exceeds max %u", TRIPI_AUTH_CORS_MAX_METHODS);
        return -1;
    }
    if (cfg->n_allowed_headers > TRIPI_AUTH_CORS_MAX_HEADERS) {
        auth_set_err(err_buf, err_cap, "cors.allowed_headers exceeds max %u", TRIPI_AUTH_CORS_MAX_HEADERS);
        return -1;
    }
    if (cfg->max_age_seconds > TRIPI_AUTH_CORS_MAX_AGE_MAX) {
        auth_set_err(err_buf, err_cap, "cors.max_age_seconds exceeds max %u", TRIPI_AUTH_CORS_MAX_AGE_MAX);
        return -1;
    }

    AuthCorsState next;
    auth_cors_init_defaults(&next, false);
    next.allow_credentials = cfg->allow_credentials;
    next.max_age_seconds   = cfg->max_age_seconds;

    /* Allowed origins */
    next.n_origins       = 0u;
    next.wildcard_origin = false;
    if (cfg->n_allowed_origins > 0u) {
        if (!cfg->allowed_origins) {
            auth_set_err(err_buf, err_cap, "null cors.allowed_origins array");
            return -1;
        }
        for (size_t i = 0; i < cfg->n_allowed_origins; i++) {
            const char *orig = cfg->allowed_origins[i];
            size_t olen = orig ? strlen(orig) : 0u;
            if (!auth_valid_cors_origin_str(orig, olen, true)) {
                auth_set_err(err_buf, err_cap, "invalid CORS origin at index %zu", i);
                return -1;
            }
            if (olen == 1u && orig[0] == '*') {
                if (cfg->n_allowed_origins > 1u) {
                    auth_set_err(err_buf, err_cap,
                                 "cors.allowed_origins cannot mix wildcard '*' with explicit origins");
                    return -1;
                }
                next.wildcard_origin = true;
            }
            for (size_t j = 0; j < next.n_origins; j++) {
                if (strcmp(next.origins[j], orig) == 0) {
                    auth_set_err(err_buf, err_cap, "duplicate CORS origin '%s'", orig);
                    return -1;
                }
            }
            memcpy(next.origins[next.n_origins], orig, olen + 1u);
            next.n_origins++;
        }
    }
    if (next.wildcard_origin && next.allow_credentials) {
        auth_set_err(err_buf, err_cap,
                     "cors.allow_credentials=true is forbidden with wildcard origin '*'");
        return -1;
    }

    /* Allowed methods (if provided; otherwise keep safe defaults) */
    if (cfg->allowed_methods != NULL) {
        if (cfg->n_allowed_methods == 0u) {
            auth_set_err(err_buf, err_cap, "cors.allowed_methods must not be empty");
            return -1;
        }
        next.n_methods = 0u;
        for (size_t i = 0; i < cfg->n_allowed_methods; i++) {
            const char *m = cfg->allowed_methods[i];
            size_t mlen = m ? strlen(m) : 0u;
            if (!auth_valid_cors_method_str(m, mlen)) {
                auth_set_err(err_buf, err_cap, "invalid or forbidden CORS method at index %zu", i);
                return -1;
            }
            for (size_t j = 0; j < next.n_methods; j++) {
                if (strcmp(next.methods[j], m) == 0) {
                    auth_set_err(err_buf, err_cap, "duplicate CORS method '%s'", m);
                    return -1;
                }
            }
            memcpy(next.methods[next.n_methods], m, mlen + 1u);
            next.n_methods++;
        }
    }

    /* Allowed headers (if provided; otherwise keep safe defaults) */
    if (cfg->allowed_headers != NULL) {
        next.n_headers = 0u;
        for (size_t i = 0; i < cfg->n_allowed_headers; i++) {
            const char *h = cfg->allowed_headers[i];
            size_t hlen = h ? strlen(h) : 0u;
            if (!auth_valid_cors_header_str(h, hlen)) {
                auth_set_err(err_buf, err_cap, "invalid CORS header at index %zu", i);
                return -1;
            }
            for (size_t j = 0; j < next.n_headers; j++) {
                if (auth_strcaseeq(next.headers[j], h)) {
                    auth_set_err(err_buf, err_cap, "duplicate CORS header '%s'", h);
                    return -1;
                }
            }
            memcpy(next.headers[next.n_headers], h, hlen + 1u);
            next.n_headers++;
        }
    }

    *dst = next;
    return 0;
}

/* ============================================================================
 * Strict JSON Auth Config Parser (Built on A5 tripi_strict_cfg)
 * ============================================================================ */

/* Explicitly reject plaintext credential field names before generic unknown-key error. */
static int auth_check_no_plaintext_keys(const TriPiJson *obj, const char *ctx_name,
                                        char *err_buf, size_t err_cap) {
    if (!obj || obj->type != TRIPI_JSON_OBJECT) return 0;
    static const char *const FORBIDDEN[] = {
        "key", "api_key", "secret", "token", "password", "bearer", "plaintext_key", "raw_key"
    };
    for (size_t i = 0; i < obj->v.obj.len; i++) {
        const char *k = obj->v.obj.keys[i];
        if (!k) continue;
        for (size_t j = 0; j < sizeof(FORBIDDEN) / sizeof(FORBIDDEN[0]); j++) {
            if (auth_strcaseeq(k, FORBIDDEN[j])) {
                auth_set_err(err_buf, err_cap,
                             "%s: plaintext credential field '%s' is forbidden; supply SHA-256 hex digest in 'key_sha256'",
                             ctx_name, k);
                return -1;
            }
        }
    }
    return 0;
}

typedef struct {
    AuthCorsState *cors;
    bool           has_origins;
    bool           has_methods;
    bool           has_headers;
    const char    *origins_ptrs[TRIPI_AUTH_CORS_MAX_ORIGINS];
    size_t         n_origins;
    const char    *methods_ptrs[TRIPI_AUTH_CORS_MAX_METHODS];
    size_t         n_methods;
    const char    *headers_ptrs[TRIPI_AUTH_CORS_MAX_HEADERS];
    size_t         n_headers;
    bool           allow_credentials;
    uint64_t       max_age_seconds;
} CorsParseCtx;

static int parse_cors_origin_elem(size_t idx, const TriPiJson *elem, void *vctx,
                                  char *err_buf, size_t err_cap) {
    CorsParseCtx *c = (CorsParseCtx *)vctx;
    const char *s = NULL;
    size_t len = 0u;
    char sub[128] = {0};
    if (tripi_strict_cfg_as_str(elem, 1u, TRIPI_AUTH_CORS_ITEM_MAX_LEN, &s, &len,
                                sub, sizeof(sub)) != 0) {
        auth_set_err(err_buf, err_cap, "cors.allowed_origins[%zu]: %s", idx, sub);
        return -1;
    }
    if (c->n_origins >= TRIPI_AUTH_CORS_MAX_ORIGINS) {
        auth_set_err(err_buf, err_cap, "cors.allowed_origins exceeds max %u", TRIPI_AUTH_CORS_MAX_ORIGINS);
        return -1;
    }
    c->origins_ptrs[c->n_origins++] = s;
    return 0;
}

static int parse_cors_method_elem(size_t idx, const TriPiJson *elem, void *vctx,
                                  char *err_buf, size_t err_cap) {
    CorsParseCtx *c = (CorsParseCtx *)vctx;
    const char *s = NULL;
    size_t len = 0u;
    char sub[128] = {0};
    if (tripi_strict_cfg_as_str(elem, 1u, 15u, &s, &len, sub, sizeof(sub)) != 0) {
        auth_set_err(err_buf, err_cap, "cors.allowed_methods[%zu]: %s", idx, sub);
        return -1;
    }
    if (c->n_methods >= TRIPI_AUTH_CORS_MAX_METHODS) {
        auth_set_err(err_buf, err_cap, "cors.allowed_methods exceeds max %u", TRIPI_AUTH_CORS_MAX_METHODS);
        return -1;
    }
    c->methods_ptrs[c->n_methods++] = s;
    return 0;
}

static int parse_cors_header_elem(size_t idx, const TriPiJson *elem, void *vctx,
                                  char *err_buf, size_t err_cap) {
    CorsParseCtx *c = (CorsParseCtx *)vctx;
    const char *s = NULL;
    size_t len = 0u;
    char sub[128] = {0};
    if (tripi_strict_cfg_as_str(elem, 1u, 127u, &s, &len, sub, sizeof(sub)) != 0) {
        auth_set_err(err_buf, err_cap, "cors.allowed_headers[%zu]: %s", idx, sub);
        return -1;
    }
    if (c->n_headers >= TRIPI_AUTH_CORS_MAX_HEADERS) {
        auth_set_err(err_buf, err_cap, "cors.allowed_headers exceeds max %u", TRIPI_AUTH_CORS_MAX_HEADERS);
        return -1;
    }
    c->headers_ptrs[c->n_headers++] = s;
    return 0;
}

static int parse_cors_origins_cb(const char *key, const TriPiJson *val, void *vctx,
                                 char *err_buf, size_t err_cap) {
    (void)key;
    CorsParseCtx *c = (CorsParseCtx *)vctx;
    c->has_origins = true;
    return tripi_strict_cfg_validate_array(val, 0u, TRIPI_AUTH_CORS_MAX_ORIGINS,
                                           parse_cors_origin_elem, c, err_buf, err_cap);
}

static int parse_cors_methods_cb(const char *key, const TriPiJson *val, void *vctx,
                                 char *err_buf, size_t err_cap) {
    (void)key;
    CorsParseCtx *c = (CorsParseCtx *)vctx;
    c->has_methods = true;
    return tripi_strict_cfg_validate_array(val, 1u, TRIPI_AUTH_CORS_MAX_METHODS,
                                           parse_cors_method_elem, c, err_buf, err_cap);
}

static int parse_cors_headers_cb(const char *key, const TriPiJson *val, void *vctx,
                                 char *err_buf, size_t err_cap) {
    (void)key;
    CorsParseCtx *c = (CorsParseCtx *)vctx;
    c->has_headers = true;
    return tripi_strict_cfg_validate_array(val, 0u, TRIPI_AUTH_CORS_MAX_HEADERS,
                                           parse_cors_header_elem, c, err_buf, err_cap);
}

static int parse_cors_object_cb(const char *key, const TriPiJson *val, void *vctx,
                                char *err_buf, size_t err_cap) {
    (void)key;
    struct TriPiAuthImpl *impl = (struct TriPiAuthImpl *)vctx;
    if (auth_check_no_plaintext_keys(val, "cors", err_buf, err_cap) != 0) return -1;

    CorsParseCtx cctx;
    memset(&cctx, 0, sizeof(cctx));
    cctx.cors            = &impl->cors;
    cctx.max_age_seconds = TRIPI_AUTH_CORS_MAX_AGE_DEFAULT;

    const TriPiCfgField fields[] = {
        TRIPI_CFG_ARR ("allowed_origins",   0u, NULL, NULL, TRIPI_AUTH_CORS_MAX_ORIGINS, parse_cors_origins_cb),
        TRIPI_CFG_ARR ("allowed_methods",   0u, NULL, NULL, TRIPI_AUTH_CORS_MAX_METHODS, parse_cors_methods_cb),
        TRIPI_CFG_ARR ("allowed_headers",   0u, NULL, NULL, TRIPI_AUTH_CORS_MAX_HEADERS, parse_cors_headers_cb),
        TRIPI_CFG_BOOL("allow_credentials", 0u, &cctx.allow_credentials, NULL),
        TRIPI_CFG_U64 ("max_age_seconds",   0u, &cctx.max_age_seconds,   NULL, 0ULL, (uint64_t)TRIPI_AUTH_CORS_MAX_AGE_MAX),
    };
    if (tripi_strict_cfg_validate_object(val, fields, sizeof(fields) / sizeof(fields[0]),
                                         &cctx, err_buf, err_cap) != 0) {
        return -1;
    }

    TriPiAuthCorsConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.allowed_origins   = cctx.has_origins ? cctx.origins_ptrs : NULL;
    cfg.n_allowed_origins = cctx.has_origins ? cctx.n_origins    : 0u;
    cfg.allowed_methods   = cctx.has_methods ? cctx.methods_ptrs : NULL;
    cfg.n_allowed_methods = cctx.has_methods ? cctx.n_methods    : 0u;
    cfg.allowed_headers   = cctx.has_headers ? cctx.headers_ptrs : NULL;
    cfg.n_allowed_headers = cctx.has_headers ? cctx.n_headers    : 0u;
    cfg.allow_credentials = cctx.allow_credentials;
    cfg.max_age_seconds   = (uint32_t)cctx.max_age_seconds;

    return auth_cors_apply_config(&impl->cors, &cfg, err_buf, err_cap);
}

typedef struct {
    TriPiAuthScopes scopes;
    size_t          key_index;
} ScopeParseCtx;

static int parse_scope_elem(size_t idx, const TriPiJson *elem, void *vctx,
                            char *err_buf, size_t err_cap) {
    ScopeParseCtx *sc = (ScopeParseCtx *)vctx;
    const char *s = NULL;
    size_t len = 0u;
    char sub[128] = {0};
    if (tripi_strict_cfg_as_str(elem, 1u, 32u, &s, &len, sub, sizeof(sub)) != 0) {
        auth_set_err(err_buf, err_cap, "keys[%zu].scopes[%zu]: %s", sc->key_index, idx, sub);
        return -1;
    }
    TriPiAuthScopes bit = TRIPI_AUTH_SCOPE_NONE;
    if (strcmp(s, "inference") == 0) {
        bit = TRIPI_AUTH_SCOPE_INFERENCE;
    } else if (strcmp(s, "metrics") == 0) {
        bit = TRIPI_AUTH_SCOPE_METRICS;
    } else if (strcmp(s, "admin") == 0) {
        bit = TRIPI_AUTH_SCOPE_ADMIN;
    } else {
        auth_set_err(err_buf, err_cap,
                     "keys[%zu].scopes[%zu]: unknown scope '%s' (allowed: inference, metrics, admin)",
                     sc->key_index, idx, s);
        return -1;
    }
    if ((sc->scopes & bit) != 0u) {
        auth_set_err(err_buf, err_cap,
                     "keys[%zu].scopes[%zu]: duplicate scope '%s'", sc->key_index, idx, s);
        return -1;
    }
    sc->scopes |= bit;
    return 0;
}

static int parse_scopes_cb(const char *key, const TriPiJson *val, void *vctx,
                           char *err_buf, size_t err_cap) {
    (void)key;
    ScopeParseCtx *sc = (ScopeParseCtx *)vctx;
    return tripi_strict_cfg_validate_array(val, 1u, 3u, parse_scope_elem, sc, err_buf, err_cap);
}

static int auth_find_or_add_tenant(struct TriPiAuthImpl *impl,
                                   const char *tenant_id,
                                   const TriPiAuthTenantLimits *limits,
                                   uint32_t *out_idx,
                                   char *err_buf, size_t err_cap) {
    for (size_t i = 0; i < impl->n_tenants; i++) {
        if (strcmp(impl->tenants[i].tenant_id, tenant_id) == 0) {
            const TriPiAuthTenantLimits *ex = &impl->tenants[i].limits;
            if (ex->rpm != limits->rpm ||
                ex->max_concurrent != limits->max_concurrent ||
                ex->tpm != limits->tpm) {
                auth_set_err(err_buf, err_cap,
                             "inconsistent quota limits for tenant '%s' "
                             "(existing rpm=%" PRIu64 " max_concurrent=%" PRIu64 " tpm=%" PRIu64
                             ", conflicting rpm=%" PRIu64 " max_concurrent=%" PRIu64 " tpm=%" PRIu64 ")",
                             tenant_id,
                             ex->rpm, ex->max_concurrent, ex->tpm,
                             limits->rpm, limits->max_concurrent, limits->tpm);
                return -1;
            }
            *out_idx = (uint32_t)i;
            return 0;
        }
    }

    if (impl->n_tenants >= TRIPI_AUTH_MAX_TENANTS) {
        auth_set_err(err_buf, err_cap, "tenant count exceeds max %u", TRIPI_AUTH_MAX_TENANTS);
        return -1;
    }

    size_t idx = impl->n_tenants;
    AuthTenantBucket *tb = &impl->tenants[idx];
    memset(tb, 0, sizeof(*tb));
    tb->ring = (AuthWindowSlot *)calloc(TRIPI_AUTH_SLIDING_SLOTS, sizeof(AuthWindowSlot));
    if (!tb->ring) {
        auth_set_err(err_buf, err_cap, "OOM allocating tenant sliding window");
        return -1;
    }
    if (pthread_mutex_init(&tb->mu, NULL) != 0) {
        free(tb->ring);
        tb->ring = NULL;
        auth_set_err(err_buf, err_cap, "failed to initialize tenant quota mutex");
        return -1;
    }
    tb->mu_init = true;
    tb->active  = true;
    snprintf(tb->tenant_id, sizeof(tb->tenant_id), "%s", tenant_id);
    tb->limits = *limits;
    impl->n_tenants++;
    *out_idx = (uint32_t)idx;
    return 0;
}

static int parse_key_elem(size_t idx, const TriPiJson *elem, void *vctx,
                          char *err_buf, size_t err_cap) {
    struct TriPiAuthImpl *impl = (struct TriPiAuthImpl *)vctx;
    char ctx_label[32];
    snprintf(ctx_label, sizeof(ctx_label), "keys[%zu]", idx);

    if (!elem || elem->type != TRIPI_JSON_OBJECT) {
        auth_set_err(err_buf, err_cap, "%s: expected JSON object", ctx_label);
        return -1;
    }
    if (auth_check_no_plaintext_keys(elem, ctx_label, err_buf, err_cap) != 0) {
        return -1;
    }
    if (impl->n_keys >= TRIPI_AUTH_MAX_KEYS) {
        auth_set_err(err_buf, err_cap, "key count exceeds maximum %u", TRIPI_AUTH_MAX_KEYS);
        return -1;
    }

    const char *key_sha256_str = NULL;
    const char *tenant_str     = NULL;
    const char *key_id_str     = NULL;
    bool        has_key_id     = false;
    uint64_t    rpm            = 0u;
    uint64_t    max_concurrent = 0u;
    uint64_t    tpm            = 0u;
    ScopeParseCtx sctx;
    memset(&sctx, 0, sizeof(sctx));
    sctx.key_index = idx;

    const TriPiCfgField fields[] = {
        TRIPI_CFG_STR("key_sha256",     TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY,
                      &key_sha256_str, NULL, TRIPI_AUTH_SHA256_HEX_LEN, TRIPI_AUTH_SHA256_HEX_LEN),
        TRIPI_CFG_STR("tenant_id",      TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY,
                      &tenant_str,     NULL, 1u, TRIPI_AUTH_TENANT_MAX_LEN),
        TRIPI_CFG_STR("key_id",         TRIPI_CFG_FLAG_NONEMPTY,
                      &key_id_str,     &has_key_id, 1u, TRIPI_AUTH_KEY_ID_MAX_LEN),
        TRIPI_CFG_ARR("scopes",         TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY,
                      NULL,            NULL, 3u, parse_scopes_cb),
        TRIPI_CFG_U64("rpm",            TRIPI_CFG_FLAG_REQUIRED,
                      &rpm,            NULL, TRIPI_AUTH_RPM_MIN, TRIPI_AUTH_RPM_MAX),
        TRIPI_CFG_U64("max_concurrent", TRIPI_CFG_FLAG_REQUIRED,
                      &max_concurrent, NULL, TRIPI_AUTH_CONCURRENT_MIN, TRIPI_AUTH_CONCURRENT_MAX),
        TRIPI_CFG_U64("tpm",            TRIPI_CFG_FLAG_REQUIRED,
                      &tpm,            NULL, TRIPI_AUTH_TPM_MIN, TRIPI_AUTH_TPM_MAX),
    };

    char sub[256] = {0};
    if (tripi_strict_cfg_validate_object(elem, fields, sizeof(fields) / sizeof(fields[0]),
                                         &sctx, sub, sizeof(sub)) != 0) {
        auth_set_err(err_buf, err_cap, "%s: %s", ctx_label, sub);
        return -1;
    }

    if (!tripi_auth_tenant_id_valid(tenant_str, strlen(tenant_str))) {
        auth_set_err(err_buf, err_cap,
                     "%s: invalid tenant_id '%s' (must match [A-Za-z0-9][A-Za-z0-9._-]{0,62} without '..')",
                     ctx_label, tenant_str);
        return -1;
    }
    if (has_key_id && !auth_key_id_valid(key_id_str, strlen(key_id_str))) {
        auth_set_err(err_buf, err_cap,
                     "%s: invalid key_id '%s' (must match [A-Za-z0-9][A-Za-z0-9._-]{0,62} without '..')",
                     ctx_label, key_id_str);
        return -1;
    }

    uint8_t digest[TRIPI_SHA256_BYTES];
    if (tripi_auth_parse_key_sha256(key_sha256_str, strlen(key_sha256_str), digest,
                                    sub, sizeof(sub)) != 0) {
        auth_set_err(err_buf, err_cap, "%s: %s", ctx_label, sub);
        return -1;
    }

    /* Duplicate key_sha256 check (canonical 32-byte binary digest catches case variants) */
    for (size_t prev = 0; prev < impl->n_keys; prev++) {
        if (auth_ct_eq32(impl->keys[prev].digest, digest) == 1u) {
            auth_secure_zero(digest, sizeof(digest));
            auth_set_err(err_buf, err_cap,
                         "%s: duplicate key_sha256 digest (conflicts with keys[%zu])",
                         ctx_label, prev);
            return -1;
        }
        if (has_key_id && impl->keys[prev].key_id[0] &&
            strcmp(impl->keys[prev].key_id, key_id_str) == 0) {
            auth_secure_zero(digest, sizeof(digest));
            auth_set_err(err_buf, err_cap,
                         "%s: duplicate key_id '%s' (conflicts with keys[%zu])",
                         ctx_label, key_id_str, prev);
            return -1;
        }
    }

    TriPiAuthTenantLimits lim;
    lim.rpm            = rpm;
    lim.max_concurrent = max_concurrent;
    lim.tpm            = tpm;

    uint32_t tenant_idx = 0u;
    if (auth_find_or_add_tenant(impl, tenant_str, &lim, &tenant_idx, err_buf, err_cap) != 0) {
        auth_secure_zero(digest, sizeof(digest));
        return -1;
    }

    AuthKeySlot *slot = &impl->keys[impl->n_keys++];
    memset(slot, 0, sizeof(*slot));
    slot->active       = true;
    slot->tenant_index = tenant_idx;
    slot->scopes       = sctx.scopes;
    memcpy(slot->digest, digest, TRIPI_SHA256_BYTES);
    char fp[TRIPI_AUTH_FINGERPRINT_HEX_LEN + 1u];
    auth_compute_fingerprint(digest, fp);
    memcpy(slot->fingerprint, fp, sizeof(fp));
    if (has_key_id) {
        snprintf(slot->key_id, sizeof(slot->key_id), "%s", key_id_str);
    } else {
        snprintf(slot->key_id, sizeof(slot->key_id), "fp:%s", fp);
    }
    auth_secure_zero(digest, sizeof(digest));
    return 0;
}

static int parse_keys_array_cb(const char *key, const TriPiJson *val, void *vctx,
                               char *err_buf, size_t err_cap) {
    (void)key;
    return tripi_strict_cfg_validate_array(val, 1u, TRIPI_AUTH_MAX_KEYS,
                                           parse_key_elem, vctx, err_buf, err_cap);
}

/* ============================================================================
 * Lifecycle: Init & Destroy
 * ============================================================================ */

static void auth_impl_destroy(struct TriPiAuthImpl *impl) {
    if (!impl) return;
    for (size_t i = 0; i < TRIPI_AUTH_MAX_TENANTS; i++) {
        if (impl->tenants[i].mu_init) {
            (void)pthread_mutex_destroy(&impl->tenants[i].mu);
            impl->tenants[i].mu_init = false;
        }
        free(impl->tenants[i].ring);
        impl->tenants[i].ring = NULL;
    }
    auth_secure_zero(impl->legacy_key_digest, sizeof(impl->legacy_key_digest));
    auth_secure_zero(impl->legacy_bearer_sha256_hex, sizeof(impl->legacy_bearer_sha256_hex));
    for (size_t i = 0; i < TRIPI_AUTH_MAX_KEYS; i++) {
        auth_secure_zero(impl->keys[i].digest, sizeof(impl->keys[i].digest));
    }
    free(impl);
}

void tripi_auth_destroy(TriPiAuth *auth) {
    if (!auth) return;
    auth_impl_destroy(auth->impl);
    auth->impl = NULL;
}

int tripi_auth_init_none(TriPiAuth *auth, char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!auth) {
        auth_set_err(err_buf, err_cap, "null TriPiAuth handle");
        return -1;
    }
    auth->impl = NULL;

    struct TriPiAuthImpl *impl = (struct TriPiAuthImpl *)calloc(1u, sizeof(*impl));
    if (!impl) {
        auth_set_err(err_buf, err_cap, "OOM allocating TriPiAuth");
        return -1;
    }
    impl->mode          = TRIPI_AUTH_MODE_NONE;
    impl->admin_enabled = false;
    /* NONE mode: localhost-safe non-wildcard CORS default unless explicitly configured. */
    auth_cors_init_defaults(&impl->cors, true);
    auth->impl = impl;
    return 0;
}

int tripi_auth_init_legacy_key(TriPiAuth *auth, const char *api_key,
                               char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!auth) {
        auth_set_err(err_buf, err_cap, "null TriPiAuth handle");
        return -1;
    }
    auth->impl = NULL;
    if (!api_key || !api_key[0]) {
        auth_set_err(err_buf, err_cap, "legacy --api-key must not be empty");
        return -1;
    }
    size_t klen = strlen(api_key);
    if (klen > TRIPI_AUTH_TOKEN_MAX_LEN) {
        auth_set_err(err_buf, err_cap, "legacy --api-key exceeds max length %u",
                     TRIPI_AUTH_TOKEN_MAX_LEN);
        return -1;
    }
    for (size_t i = 0; i < klen; i++) {
        if (!auth_is_vchar((unsigned char)api_key[i])) {
            auth_set_err(err_buf, err_cap,
                         "legacy --api-key contains invalid whitespace or control character");
            return -1;
        }
    }

    struct TriPiAuthImpl *impl = (struct TriPiAuthImpl *)calloc(1u, sizeof(*impl));
    if (!impl) {
        auth_set_err(err_buf, err_cap, "OOM allocating TriPiAuth");
        return -1;
    }
    impl->mode          = TRIPI_AUTH_MODE_LEGACY_KEY;
    impl->admin_enabled = false; /* NEVER implicitly elevate legacy key to admin */
    /* Authenticated modes default CORS to disabled (fail-closed) unless explicitly configured. */
    auth_cors_init_defaults(&impl->cors, false);

    /* Hash raw api_key and "Bearer <api_key>" immediately; never store plaintext key! */
    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, api_key, klen);
    tripi_sha256_final(&sha, impl->legacy_key_digest);
    auth_compute_fingerprint(impl->legacy_key_digest, impl->legacy_fingerprint);

    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, "Bearer ", 7u);
    tripi_sha256_update(&sha, api_key, klen);
    uint8_t bdig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&sha, bdig);
    tripi_sha256_hex(bdig, impl->legacy_bearer_sha256_hex);
    auth_secure_zero(bdig, sizeof(bdig));
    auth_secure_zero(&sha, sizeof(sha));

    auth->impl = impl;
    return 0;
}

static int auth_init_from_parsed_tree(TriPiAuth *auth, const TriPiJson *root,
                                      char *err_buf, size_t err_cap) {
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        auth_set_err(err_buf, err_cap, "auth config root must be a JSON object");
        return -1;
    }
    if (auth_check_no_plaintext_keys(root, "root", err_buf, err_cap) != 0) {
        return -1;
    }

    struct TriPiAuthImpl *impl = (struct TriPiAuthImpl *)calloc(1u, sizeof(*impl));
    if (!impl) {
        auth_set_err(err_buf, err_cap, "OOM allocating TriPiAuth");
        return -1;
    }
    impl->mode          = TRIPI_AUTH_MODE_SCOPED;
    impl->admin_enabled = false;
    /* Scoped mode CORS defaults fail-closed (no wildcard origin unless configured). */
    auth_cors_init_defaults(&impl->cors, false);

    uint64_t version = 1u;
    const TriPiCfgField root_fields[] = {
        TRIPI_CFG_U64 ("version",       0u, &version,            NULL, 1ULL, 1ULL),
        TRIPI_CFG_BOOL("admin_enabled", 0u, &impl->admin_enabled, NULL),
        TRIPI_CFG_OBJ ("cors",          0u, NULL,                NULL, parse_cors_object_cb),
        TRIPI_CFG_ARR ("keys",          TRIPI_CFG_FLAG_REQUIRED | TRIPI_CFG_FLAG_NONEMPTY,
                       NULL,            NULL, TRIPI_AUTH_MAX_KEYS, parse_keys_array_cb),
    };

    if (tripi_strict_cfg_validate_object(root, root_fields,
                                         sizeof(root_fields) / sizeof(root_fields[0]),
                                         impl, err_buf, err_cap) != 0) {
        auth_impl_destroy(impl);
        return -1;
    }

    auth->impl = impl;
    return 0;
}

int tripi_auth_init_from_json(TriPiAuth *auth, const char *json, size_t len,
                              char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!auth) {
        auth_set_err(err_buf, err_cap, "null TriPiAuth handle");
        return -1;
    }
    auth->impl = NULL;

    TriPiJson *root = tripi_strict_cfg_parse(json, len, TRIPI_AUTH_MAX_CONFIG_BYTES,
                                             err_buf, err_cap);
    if (!root) return -1;

    int rc = auth_init_from_parsed_tree(auth, root, err_buf, err_cap);
    tripi_json_free(root);
    return rc;
}

int tripi_auth_init_from_file(TriPiAuth *auth, const char *path,
                              char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!auth) {
        auth_set_err(err_buf, err_cap, "null TriPiAuth handle");
        return -1;
    }
    auth->impl = NULL;

    TriPiJson *root = tripi_strict_cfg_parse_file(path, TRIPI_AUTH_MAX_CONFIG_BYTES,
                                                  err_buf, err_cap);
    if (!root) return -1;

    int rc = auth_init_from_parsed_tree(auth, root, err_buf, err_cap);
    tripi_json_free(root);
    return rc;
}

int tripi_auth_init_from_cli(TriPiAuth *auth, const char *auth_config_path,
                             const char *api_key, char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!auth) {
        auth_set_err(err_buf, err_cap, "null TriPiAuth handle");
        return -1;
    }
    auth->impl = NULL;

    if (auth_config_path != NULL && api_key != NULL) {
        auth_set_err(err_buf, err_cap,
                     "--auth-config and --api-key are mutually exclusive");
        return -1;
    }
    if (auth_config_path != NULL) {
        return tripi_auth_init_from_file(auth, auth_config_path, err_buf, err_cap);
    }
    if (api_key != NULL) {
        return tripi_auth_init_legacy_key(auth, api_key, err_buf, err_cap);
    }
    return tripi_auth_init_none(auth, err_buf, err_cap);
}

int tripi_auth_init_from_cli_or_env(TriPiAuth *auth, const char *cli_auth_config,
                                    const char *cli_api_key, char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!auth) {
        auth_set_err(err_buf, err_cap, "null TriPiAuth handle");
        return -1;
    }
    auth->impl = NULL;

    /* Explicit CLI conflict always rejected first */
    if (cli_auth_config != NULL && cli_api_key != NULL) {
        auth_set_err(err_buf, err_cap,
                     "--auth-config and --api-key are mutually exclusive");
        return -1;
    }
    if (cli_auth_config != NULL) {
        return tripi_auth_init_from_file(auth, cli_auth_config, err_buf, err_cap);
    }
    if (cli_api_key != NULL) {
        return tripi_auth_init_legacy_key(auth, cli_api_key, err_buf, err_cap);
    }

    const char *env_cfg = getenv("TRIPI_AUTH_CONFIG");
    const char *env_key = getenv("TRIPI_AUTH_API_KEY");
    if (env_cfg && !env_cfg[0]) env_cfg = NULL;
    if (env_key && !env_key[0]) env_key = NULL;
    if (env_cfg && env_key) {
        auth_set_err(err_buf, err_cap,
                     "TRIPI_AUTH_CONFIG and TRIPI_AUTH_API_KEY are mutually exclusive");
        return -1;
    }
    return tripi_auth_init_from_cli(auth, env_cfg, env_key, err_buf, err_cap);
}

void tripi_auth_set_clock(TriPiAuth *auth, TriPiAuthClockFn fn, void *ctx) {
    if (!auth || !auth->impl) return;
    auth->impl->clock_fn  = fn;
    auth->impl->clock_ctx = ctx;
}

int tripi_auth_set_cors(TriPiAuth *auth, const TriPiAuthCorsConfig *cors,
                        char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!auth || !auth->impl) {
        auth_set_err(err_buf, err_cap, "uninitialized TriPiAuth handle");
        return -1;
    }
    return auth_cors_apply_config(&auth->impl->cors, cors, err_buf, err_cap);
}

int tripi_auth_set_admin_enabled(TriPiAuth *auth, bool enabled) {
    if (!auth || !auth->impl) return -1;
    if (auth->impl->mode != TRIPI_AUTH_MODE_SCOPED) {
        /* Legacy modes can never enable admin endpoints */
        auth->impl->admin_enabled = false;
        return enabled ? -1 : 0;
    }
    auth->impl->admin_enabled = enabled;
    return 0;
}

TriPiAuthMode tripi_auth_mode(const TriPiAuth *auth) {
    return (auth && auth->impl) ? auth->impl->mode : TRIPI_AUTH_MODE_NONE;
}

bool tripi_auth_admin_enabled(const TriPiAuth *auth) {
    return (auth && auth->impl && auth->impl->mode == TRIPI_AUTH_MODE_SCOPED)
         ? auth->impl->admin_enabled : false;
}

size_t tripi_auth_key_count(const TriPiAuth *auth) {
    return (auth && auth->impl) ? auth->impl->n_keys : 0u;
}

size_t tripi_auth_tenant_count(const TriPiAuth *auth) {
    return (auth && auth->impl) ? auth->impl->n_tenants : 0u;
}

/* ============================================================================
 * Credential Header Parsing & Identity Normalization
 * ============================================================================ */

static TriPiAuthCredStatus parse_bearer_token(const char *val, size_t vlen,
                                              uint8_t out_dig[TRIPI_SHA256_BYTES],
                                              char out_bearer_hex[TRIPI_SHA256_HEX]) {
    if (!val || vlen == 0u) return TRIPI_AUTH_CRED_ERR_EMPTY;
    if (memchr(val, '\0', vlen) != NULL) return TRIPI_AUTH_CRED_ERR_MALFORMED;

    /* Canonical scheme: exact "Bearer " (single SP) followed by 1..255 VCHAR token */
    if (vlen < 7u || memcmp(val, "Bearer ", 7u) != 0) {
        return TRIPI_AUTH_CRED_ERR_MALFORMED;
    }
    const char *tok = val + 7u;
    size_t tlen = vlen - 7u;
    if (tlen == 0u) return TRIPI_AUTH_CRED_ERR_EMPTY;
    if (tlen > TRIPI_AUTH_TOKEN_MAX_LEN) return TRIPI_AUTH_CRED_ERR_OVERSIZED;

    for (size_t i = 0; i < tlen; i++) {
        if (!auth_is_vchar((unsigned char)tok[i])) {
            return TRIPI_AUTH_CRED_ERR_MALFORMED;
        }
    }

    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, tok, tlen);
    tripi_sha256_final(&sha, out_dig);

    if (out_bearer_hex) {
        uint8_t bdig[TRIPI_SHA256_BYTES];
        tripi_sha256_init(&sha);
        tripi_sha256_update(&sha, "Bearer ", 7u);
        tripi_sha256_update(&sha, tok, tlen);
        tripi_sha256_final(&sha, bdig);
        tripi_sha256_hex(bdig, out_bearer_hex);
        auth_secure_zero(bdig, sizeof(bdig));
    }
    auth_secure_zero(&sha, sizeof(sha));
    return TRIPI_AUTH_CRED_OK;
}

static TriPiAuthCredStatus parse_api_key_token(const char *val, size_t vlen,
                                               uint8_t out_dig[TRIPI_SHA256_BYTES],
                                               char out_bearer_hex[TRIPI_SHA256_HEX]) {
    if (!val || vlen == 0u) return TRIPI_AUTH_CRED_ERR_EMPTY;
    if (memchr(val, '\0', vlen) != NULL) return TRIPI_AUTH_CRED_ERR_MALFORMED;
    if (vlen > TRIPI_AUTH_TOKEN_MAX_LEN) return TRIPI_AUTH_CRED_ERR_OVERSIZED;

    for (size_t i = 0; i < vlen; i++) {
        if (!auth_is_vchar((unsigned char)val[i])) {
            return TRIPI_AUTH_CRED_ERR_MALFORMED;
        }
    }

    TriPiSha256 sha;
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, val, vlen);
    tripi_sha256_final(&sha, out_dig);

    if (out_bearer_hex) {
        uint8_t bdig[TRIPI_SHA256_BYTES];
        tripi_sha256_init(&sha);
        tripi_sha256_update(&sha, "Bearer ", 7u);
        tripi_sha256_update(&sha, val, vlen);
        tripi_sha256_final(&sha, bdig);
        tripi_sha256_hex(bdig, out_bearer_hex);
        auth_secure_zero(bdig, sizeof(bdig));
    }
    auth_secure_zero(&sha, sizeof(sha));
    return TRIPI_AUTH_CRED_OK;
}

static void trim_ows(const char *s, size_t len, const char **out_p, size_t *out_len) {
    size_t a = 0u;
    while (a < len && (s[a] == ' ' || s[a] == '\t')) a++;
    size_t b = len;
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t')) b--;
    *out_p   = s + a;
    *out_len = b - a;
}

int tripi_auth_parse_raw_headers(const TriPiAuthRawHeader *hdrs, size_t n_hdrs,
                                 TriPiAuthExtractedHeaders *out,
                                 char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!out) {
        auth_set_err(err_buf, err_cap, "null output struct");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->cred_status = TRIPI_AUTH_CRED_NONE;
    if (n_hdrs > 0u && !hdrs) {
        auth_set_err(err_buf, err_cap, "null header array");
        return -1;
    }

    bool    seen_auth   = false;
    bool    auth_ok     = false;
    bool    seen_apikey = false;
    bool    key_ok      = false;
    TriPiAuthCredStatus cred_err = TRIPI_AUTH_CRED_NONE;
    char    cred_err_msg[128] = {0};
    uint8_t auth_dig[TRIPI_SHA256_BYTES];
    uint8_t key_dig[TRIPI_SHA256_BYTES];
    char    auth_bhex[TRIPI_SHA256_HEX];
    char    key_bhex[TRIPI_SHA256_HEX];
    memset(auth_dig, 0, sizeof(auth_dig));
    memset(key_dig, 0, sizeof(key_dig));
    memset(auth_bhex, 0, sizeof(auth_bhex));
    memset(key_bhex, 0, sizeof(key_bhex));

    bool seen_x_tenant_id    = false;
    bool seen_x_tripi_tenant = false;
    int  rc = 0;

    for (size_t i = 0; i < n_hdrs; i++) {
        const char *name = hdrs[i].name;
        size_t      nlen = hdrs[i].name_len;
        const char *val  = hdrs[i].value;
        size_t      vlen = hdrs[i].value_len;

        if (!name || nlen == 0u || memchr(name, '\0', nlen) != NULL) {
            out->header_syntax_error = true;
            if (cred_err == TRIPI_AUTH_CRED_NONE) {
                cred_err = TRIPI_AUTH_CRED_ERR_MALFORMED;
                snprintf(cred_err_msg, sizeof(cred_err_msg),
                         "invalid or NUL-containing header name");
            }
            rc = -1;
            continue;
        }
        if (vlen > 0u && (!val || memchr(val, '\0', vlen) != NULL)) {
            out->header_syntax_error = true;
            if (cred_err == TRIPI_AUTH_CRED_NONE) {
                cred_err = TRIPI_AUTH_CRED_ERR_MALFORMED;
                snprintf(cred_err_msg, sizeof(cred_err_msg),
                         "embedded NUL byte in HTTP header value");
            }
            rc = -1;
            continue;
        }

        const char *tv = "";
        size_t      tlen = 0u;
        if (val && vlen > 0u) trim_ows(val, vlen, &tv, &tlen);

        if (nlen == 13u && auth_strncaseeq(name, "Authorization", 13u)) {
            if (seen_auth) {
                /* Duplicate Authorization header always upgrades to DUPLICATE (400) */
                cred_err = TRIPI_AUTH_CRED_ERR_DUPLICATE;
                snprintf(cred_err_msg, sizeof(cred_err_msg), "duplicate Authorization header");
                auth_ok = false;
                rc = -1;
                continue;
            }
            seen_auth = true;
            TriPiAuthCredStatus cs = parse_bearer_token(tv, tlen, auth_dig, auth_bhex);
            if (cs != TRIPI_AUTH_CRED_OK) {
                if (cred_err == TRIPI_AUTH_CRED_NONE) {
                    cred_err = cs;
                    snprintf(cred_err_msg, sizeof(cred_err_msg), "%s",
                             cs == TRIPI_AUTH_CRED_ERR_EMPTY     ? "empty Authorization Bearer credential" :
                             cs == TRIPI_AUTH_CRED_ERR_OVERSIZED ? "oversized Authorization Bearer credential" :
                                                                   "malformed Authorization header (expected 'Bearer <token>')");
                }
                rc = -1;
                continue;
            }
            auth_ok = true;
        } else if (nlen == 9u && auth_strncaseeq(name, "X-API-Key", 9u)) {
            if (seen_apikey) {
                cred_err = TRIPI_AUTH_CRED_ERR_DUPLICATE;
                snprintf(cred_err_msg, sizeof(cred_err_msg), "duplicate X-API-Key header");
                key_ok = false;
                rc = -1;
                continue;
            }
            seen_apikey = true;
            TriPiAuthCredStatus cs = parse_api_key_token(tv, tlen, key_dig, key_bhex);
            if (cs != TRIPI_AUTH_CRED_OK) {
                if (cred_err == TRIPI_AUTH_CRED_NONE) {
                    cred_err = cs;
                    snprintf(cred_err_msg, sizeof(cred_err_msg), "%s",
                             cs == TRIPI_AUTH_CRED_ERR_EMPTY     ? "empty X-API-Key header" :
                             cs == TRIPI_AUTH_CRED_ERR_OVERSIZED ? "oversized X-API-Key header" :
                                                                   "malformed X-API-Key header");
                }
                rc = -1;
                continue;
            }
            key_ok = true;
        } else if ((nlen == 11u && auth_strncaseeq(name, "X-Tenant-Id", 11u)) ||
                   (nlen == 14u && auth_strncaseeq(name, "X-TriPi-Tenant", 14u))) {
            bool is_tripi_hdr = (nlen == 14u);
            if ((is_tripi_hdr && seen_x_tripi_tenant) || (!is_tripi_hdr && seen_x_tenant_id)) {
                out->has_tenant_hdr         = true;
                out->tenant_hdr_invalid     = true;
                out->tenant_hdr_conflicting = true;
                auth_set_err(err_buf, err_cap, "duplicate tenant header");
                continue;
            }
            if (is_tripi_hdr) seen_x_tripi_tenant = true;
            else              seen_x_tenant_id    = true;

            if (tlen == 0u) {
                if (out->has_tenant_hdr && !out->tenant_hdr_empty) {
                    out->tenant_hdr_invalid     = true;
                    out->tenant_hdr_conflicting = true;
                }
                out->has_tenant_hdr   = true;
                out->tenant_hdr_empty = true;
                continue;
            }
            if (tlen > TRIPI_AUTH_TENANT_MAX_LEN) {
                out->has_tenant_hdr     = true;
                out->tenant_hdr_invalid = true;
                continue;
            }
            bool bad_ch = false;
            for (size_t k = 0; k < tlen; k++) {
                if (!auth_is_vchar((unsigned char)tv[k])) { bad_ch = true; break; }
            }
            if (bad_ch) {
                out->has_tenant_hdr     = true;
                out->tenant_hdr_invalid = true;
                continue;
            }
            if (out->has_tenant_hdr && out->tenant_hdr_empty) {
                out->tenant_hdr_invalid     = true;
                out->tenant_hdr_conflicting = true;
            } else if (out->has_tenant_hdr && !out->tenant_hdr_invalid) {
                /* Both X-Tenant-Id and X-TriPi-Tenant present: must match identically */
                if (strlen(out->tenant_hdr) != tlen || memcmp(out->tenant_hdr, tv, tlen) != 0) {
                    out->tenant_hdr_invalid     = true;
                    out->tenant_hdr_conflicting = true;
                }
            } else if (!out->has_tenant_hdr) {
                out->has_tenant_hdr = true;
                memcpy(out->tenant_hdr, tv, tlen);
                out->tenant_hdr[tlen] = '\0';
            }
        } else if (nlen == 6u && auth_strncaseeq(name, "Origin", 6u)) {
            if (out->has_origin || tlen == 0u || tlen >= sizeof(out->origin)) {
                out->has_origin     = true;
                out->origin_invalid = true;
            } else {
                out->has_origin = true;
                memcpy(out->origin, tv, tlen);
                out->origin[tlen] = '\0';
            }
        } else if (nlen == 29u && auth_strncaseeq(name, "Access-Control-Request-Method", 29u)) {
            if (out->has_cors_req_method || tlen == 0u || tlen >= sizeof(out->cors_req_method)) {
                out->has_cors_req_method     = true;
                out->cors_req_method_invalid = true;
            } else {
                out->has_cors_req_method = true;
                memcpy(out->cors_req_method, tv, tlen);
                out->cors_req_method[tlen] = '\0';
            }
        } else if (nlen == 30u && auth_strncaseeq(name, "Access-Control-Request-Headers", 30u)) {
            if (out->has_cors_req_headers || tlen >= sizeof(out->cors_req_headers)) {
                out->has_cors_req_headers     = true;
                out->cors_req_headers_invalid = true;
            } else {
                out->has_cors_req_headers = true;
                if (tlen > 0u) memcpy(out->cors_req_headers, tv, tlen);
                out->cors_req_headers[tlen] = '\0';
            }
        }
    }

    if (cred_err != TRIPI_AUTH_CRED_NONE) {
        out->cred_status = cred_err;
        if (cred_err_msg[0]) auth_set_err(err_buf, err_cap, "%s", cred_err_msg);
        rc = -1;
    } else if (auth_ok && key_ok) {
        if (auth_ct_eq32(auth_dig, key_dig) != 1u) {
            out->cred_status = TRIPI_AUTH_CRED_ERR_CONFLICTING;
            auth_set_err(err_buf, err_cap,
                         "conflicting Authorization and X-API-Key credentials");
            rc = -1;
        } else {
            out->cred_status = TRIPI_AUTH_CRED_OK;
            memcpy(out->token_digest, auth_dig, TRIPI_SHA256_BYTES);
            memcpy(out->bearer_sha256_hex, auth_bhex, sizeof(out->bearer_sha256_hex));
        }
    } else if (auth_ok) {
        out->cred_status = TRIPI_AUTH_CRED_OK;
        memcpy(out->token_digest, auth_dig, TRIPI_SHA256_BYTES);
        memcpy(out->bearer_sha256_hex, auth_bhex, sizeof(out->bearer_sha256_hex));
    } else if (key_ok) {
        out->cred_status = TRIPI_AUTH_CRED_OK;
        memcpy(out->token_digest, key_dig, TRIPI_SHA256_BYTES);
        memcpy(out->bearer_sha256_hex, key_bhex, sizeof(out->bearer_sha256_hex));
    } else {
        out->cred_status = TRIPI_AUTH_CRED_NONE;
    }
    if (out->header_syntax_error) rc = -1;

    auth_secure_zero(auth_dig, sizeof(auth_dig));
    auth_secure_zero(key_dig, sizeof(key_dig));
    auth_secure_zero(auth_bhex, sizeof(auth_bhex));
    auth_secure_zero(key_bhex, sizeof(key_bhex));
    return rc;
}

int tripi_auth_parse_header_block(const char *block, size_t len,
                                  TriPiAuthExtractedHeaders *out,
                                  char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!out) {
        auth_set_err(err_buf, err_cap, "null output struct");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->cred_status = TRIPI_AUTH_CRED_NONE;

    if (!block || len == 0u) return 0;
    if (len > TRIPI_HTTP_MAX_HEADER_BYTES) {
        out->header_syntax_error = true;
        out->cred_status         = TRIPI_AUTH_CRED_ERR_OVERSIZED;
        auth_set_err(err_buf, err_cap, "header block exceeds 64 KiB limit");
        return -1;
    }
    if (memchr(block, '\0', len) != NULL) {
        out->header_syntax_error = true;
        out->cred_status         = TRIPI_AUTH_CRED_ERR_MALFORMED;
        auth_set_err(err_buf, err_cap, "embedded NUL byte in HTTP header block");
        return -1;
    }

    TriPiAuthRawHeader hdrs[TRIPI_HTTP_MAX_HEADERS];
    size_t n_hdrs = 0u;
    size_t pos    = 0u;

    while (pos < len) {
        size_t line_start = pos;
        while (pos < len && block[pos] != '\r' && block[pos] != '\n') pos++;
        size_t line_len = pos - line_start;

        if (pos < len) {
            if (block[pos] == '\r') {
                if (pos + 1u >= len || block[pos + 1u] != '\n') {
                    out->header_syntax_error = true;
                    out->cred_status         = TRIPI_AUTH_CRED_ERR_MALFORMED;
                    auth_set_err(err_buf, err_cap, "bare CR in header block");
                    return -1;
                }
                pos += 2u;
            } else {
                out->header_syntax_error = true;
                out->cred_status         = TRIPI_AUTH_CRED_ERR_MALFORMED;
                auth_set_err(err_buf, err_cap, "bare LF in header block");
                return -1;
            }
        }

        if (line_len == 0u) break; /* empty line ends header block */

        const char *line = block + line_start;
        if (line[0] == ' ' || line[0] == '\t') {
            out->header_syntax_error = true;
            out->cred_status         = TRIPI_AUTH_CRED_ERR_MALFORMED;
            auth_set_err(err_buf, err_cap, "obsolete header folding forbidden");
            return -1;
        }
        size_t colon = 0u;
        while (colon < line_len && line[colon] != ':') {
            if (!auth_is_tchar((unsigned char)line[colon])) {
                out->header_syntax_error = true;
                out->cred_status         = TRIPI_AUTH_CRED_ERR_MALFORMED;
                auth_set_err(err_buf, err_cap, "invalid header field name");
                return -1;
            }
            colon++;
        }
        if (colon == 0u || colon >= line_len) {
            out->header_syntax_error = true;
            out->cred_status         = TRIPI_AUTH_CRED_ERR_MALFORMED;
            auth_set_err(err_buf, err_cap, "missing ':' in header line");
            return -1;
        }
        if (n_hdrs >= TRIPI_HTTP_MAX_HEADERS) {
            out->header_syntax_error = true;
            out->cred_status         = TRIPI_AUTH_CRED_ERR_OVERSIZED;
            auth_set_err(err_buf, err_cap, "too many HTTP headers");
            return -1;
        }
        hdrs[n_hdrs].name      = line;
        hdrs[n_hdrs].name_len  = colon;
        hdrs[n_hdrs].value     = line + colon + 1u;
        hdrs[n_hdrs].value_len = line_len - (colon + 1u);
        n_hdrs++;
    }

    return tripi_auth_parse_raw_headers(hdrs, n_hdrs, out, err_buf, err_cap);
}

int tripi_auth_extract_http_req(const TriPiHttpReq *req,
                                TriPiAuthExtractedHeaders *out,
                                char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!out) {
        auth_set_err(err_buf, err_cap, "null output struct");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->cred_status = TRIPI_AUTH_CRED_NONE;
    if (!req) return 0;

    TriPiAuthRawHeader hdrs[7];
    size_t n = 0u;

    bool has_auth = req->has_auth_hdr || (req->auth[0] != '\0');
    bool has_key  = req->has_api_key_hdr || (req->api_key_hdr[0] != '\0');
    bool is_gemini_path = (req->path[0] != '\0' && strncmp(req->path, "/v1beta/models/", 15u) == 0);
    bool has_goog_key = is_gemini_path &&
                        (req->has_goog_api_key_hdr || req->goog_api_key_hdr[0] != '\0');

    if (has_goog_key) {
        if (req->goog_api_key_hdr_dup) {
            out->cred_status = TRIPI_AUTH_CRED_ERR_DUPLICATE;
            auth_set_err(err_buf, err_cap, "duplicate x-goog-api-key header");
            return -1;
        }
        if (req->goog_api_key_hdr_truncated) {
            out->cred_status = TRIPI_AUTH_CRED_ERR_OVERSIZED;
            auth_set_err(err_buf, err_cap, "oversized x-goog-api-key header");
            return -1;
        }
    }

    if (has_auth) {
        hdrs[n].name      = "Authorization";
        hdrs[n].name_len  = 13u;
        hdrs[n].value     = req->auth;
        hdrs[n].value_len = strnlen(req->auth, sizeof(req->auth));
        n++;
    }
    if (has_key) {
        if (has_goog_key) {
            size_t kl = strnlen(req->api_key_hdr, sizeof(req->api_key_hdr));
            size_t gl = strnlen(req->goog_api_key_hdr, sizeof(req->goog_api_key_hdr));
            if (kl != gl || (kl > 0u && memcmp(req->api_key_hdr, req->goog_api_key_hdr, kl) != 0)) {
                out->cred_status = TRIPI_AUTH_CRED_ERR_CONFLICTING;
                auth_set_err(err_buf, err_cap, "conflicting X-API-Key and x-goog-api-key credentials");
                return -1;
            }
        }
        hdrs[n].name      = "X-API-Key";
        hdrs[n].name_len  = 9u;
        hdrs[n].value     = req->api_key_hdr;
        hdrs[n].value_len = strnlen(req->api_key_hdr, sizeof(req->api_key_hdr));
        n++;
    } else if (has_goog_key) {
        hdrs[n].name      = "X-API-Key";
        hdrs[n].name_len  = 9u;
        hdrs[n].value     = req->goog_api_key_hdr;
        hdrs[n].value_len = strnlen(req->goog_api_key_hdr, sizeof(req->goog_api_key_hdr));
        n++;
    }
    if (req->has_tenant_hdr || req->tenant_hdr[0] != '\0') {
        hdrs[n].name      = "X-Tenant-Id";
        hdrs[n].name_len  = 11u;
        hdrs[n].value     = req->tenant_hdr;
        hdrs[n].value_len = strnlen(req->tenant_hdr, sizeof(req->tenant_hdr));
        n++;
    }
    if (req->has_origin || req->origin[0] != '\0') {
        if (req->origin_dup || req->origin_truncated || req->origin[0] == '\0') {
            out->has_origin     = true;
            out->origin_invalid = true;
        } else {
            hdrs[n].name      = "Origin";
            hdrs[n].name_len  = 6u;
            hdrs[n].value     = req->origin;
            hdrs[n].value_len = strnlen(req->origin, sizeof(req->origin));
            n++;
        }
    }
    if (req->has_cors_req_method || req->cors_req_method[0] != '\0') {
        if (req->cors_req_method_dup || req->cors_req_method[0] == '\0') {
            out->has_cors_req_method     = true;
            out->cors_req_method_invalid = true;
        } else {
            hdrs[n].name      = "Access-Control-Request-Method";
            hdrs[n].name_len  = 29u;
            hdrs[n].value     = req->cors_req_method;
            hdrs[n].value_len = strnlen(req->cors_req_method, sizeof(req->cors_req_method));
            n++;
        }
    }
    if (req->has_cors_req_headers || req->cors_req_headers[0] != '\0') {
        if (req->cors_req_headers_dup || req->cors_req_headers_truncated) {
            out->has_cors_req_headers     = true;
            out->cors_req_headers_invalid = true;
        } else {
            hdrs[n].name      = "Access-Control-Request-Headers";
            hdrs[n].name_len  = 30u;
            hdrs[n].value     = req->cors_req_headers;
            hdrs[n].value_len = strnlen(req->cors_req_headers, sizeof(req->cors_req_headers));
            n++;
        }
    }

    int rc = tripi_auth_parse_raw_headers(hdrs, n, out, err_buf, err_cap);
    if (req->tenant_hdr_truncated) {
        out->has_tenant_hdr     = true;
        out->tenant_hdr_invalid = true;
    }
    if (req->origin_dup || req->origin_truncated) {
        out->has_origin     = true;
        out->origin_invalid = true;
    }
    if (req->cors_req_method_dup) {
        out->has_cors_req_method     = true;
        out->cors_req_method_invalid = true;
    }
    if (req->cors_req_headers_dup || req->cors_req_headers_truncated) {
        out->has_cors_req_headers     = true;
        out->cors_req_headers_invalid = true;
    }
    return rc;
}

/* ============================================================================
 * Route Classification & CORS Preflight Evaluation
 * ============================================================================ */

/* Normalize path (up to '?') while detecting traversal/smuggling patterns:
 *   - double slashes '//'
 *   - backslashes '\' or '%5c'/'%5C'
 *   - encoded slashes '%2f'/'%2F'
 *   - dot/dotdot segments including case-insensitive '%2e' / '%2E' encodings
 *   - malformed percent escapes or '%00'
 * Populates canonical RFC 3986 dot-segment-resolved path into norm[] so both raw
 * and resolved targets are checked against sensitive route classes (ADMIN/RECALL/METRICS),
 * while PUBLIC routes are NEVER matched when *out_suspicious is true. */
static void auth_normalize_path(const char *path, char *norm, size_t norm_cap,
                                bool *out_suspicious) {
    if (norm && norm_cap > 0u) norm[0] = '\0';
    if (out_suspicious) *out_suspicious = false;
    if (!path || !path[0]) return;

    char decoded[512];
    size_t dlen = 0u;
    bool suspicious = false;

    for (size_t i = 0u; path[i] != '\0' && path[i] != '?'; ) {
        unsigned char ch = (unsigned char)path[i];
        if (ch == '\\') {
            suspicious = true;
            if (dlen + 1u < sizeof(decoded)) decoded[dlen++] = '/';
            i++;
            continue;
        }
        if (ch == '/' && path[i + 1u] == '/') {
            suspicious = true;
        }
        if (ch == '%') {
            int hi = (path[i + 1u] != '\0') ? auth_hex_val((unsigned char)path[i + 1u]) : -1;
            int lo = (hi >= 0 && path[i + 2u] != '\0') ? auth_hex_val((unsigned char)path[i + 2u]) : -1;
            if (hi < 0 || lo < 0) {
                suspicious = true;
                if (dlen + 1u < sizeof(decoded)) decoded[dlen++] = (char)ch;
                i++;
                continue;
            }
            unsigned char byte = (unsigned char)((hi << 4) | lo);
            if (byte == 0u || byte == '/' || byte == '\\') {
                suspicious = true;
                if (byte != 0u && dlen + 1u < sizeof(decoded)) decoded[dlen++] = '/';
                i += 3u;
                continue;
            }
            if (byte == '.') {
                suspicious = true;
                if (dlen + 1u < sizeof(decoded)) decoded[dlen++] = '.';
                i += 3u;
                continue;
            }
            /* Preserve other percent-encodings verbatim (case-normalized not needed) */
            for (size_t k = 0u; k < 3u && dlen + 1u < sizeof(decoded); k++) {
                decoded[dlen++] = path[i + k];
            }
            i += 3u;
            continue;
        }
        if (dlen + 1u < sizeof(decoded)) decoded[dlen++] = (char)ch;
        i++;
    }
    decoded[dlen] = '\0';

    /* Collapse slashes and resolve '.' / '..' segments into norm[] */
    size_t seg_starts[128];
    size_t seg_lens[128];
    size_t n_segs = 0u;
    size_t pos = 0u;
    while (pos < dlen) {
        while (pos < dlen && decoded[pos] == '/') pos++;
        if (pos >= dlen) break;
        size_t start = pos;
        while (pos < dlen && decoded[pos] != '/') pos++;
        size_t slen = pos - start;
        if (slen == 1u && decoded[start] == '.') {
            suspicious = true;
            continue;
        }
        if (slen == 2u && decoded[start] == '.' && decoded[start + 1u] == '.') {
            suspicious = true;
            if (n_segs > 0u) n_segs--;
            continue;
        }
        if (n_segs < sizeof(seg_starts) / sizeof(seg_starts[0])) {
            seg_starts[n_segs] = start;
            seg_lens[n_segs]   = slen;
            n_segs++;
        } else {
            suspicious = true;
        }
    }

    if (out_suspicious) *out_suspicious = suspicious;
    if (!norm || norm_cap == 0u) return;

    if (n_segs == 0u) {
        snprintf(norm, norm_cap, "/");
        return;
    }
    size_t w = 0u;
    for (size_t i = 0u; i < n_segs; i++) {
        if (w + 1u + seg_lens[i] >= norm_cap) break;
        norm[w++] = '/';
        memcpy(norm + w, decoded + seg_starts[i], seg_lens[i]);
        w += seg_lens[i];
    }
    norm[w] = '\0';
}

static bool path_exact_or_query(const char *path, const char *base) {
    size_t blen = strlen(base);
    if (strncmp(path, base, blen) != 0) return false;
    return (path[blen] == '\0' || path[blen] == '?');
}

static bool path_exact_or_prefix(const char *path, const char *base) {
    size_t blen = strlen(base);
    if (strncmp(path, base, blen) != 0) return false;
    return (path[blen] == '\0' || path[blen] == '/' || path[blen] == '?');
}

static bool path_is_admin_prefix(const char *p) {
    return path_exact_or_prefix(p, "/v1/admin") ||
           path_exact_or_prefix(p, "/v1/recall/reindex") ||
           path_exact_or_prefix(p, "/v1/internal/checkpoints") ||
           path_exact_or_prefix(p, "/api/create") ||
           path_exact_or_prefix(p, "/api/copy") ||
           path_exact_or_prefix(p, "/api/delete") ||
           path_exact_or_prefix(p, "/api/pull") ||
           path_exact_or_prefix(p, "/api/push") ||
           path_exact_or_prefix(p, "/api/blobs");
}

TriPiAuthRouteClass tripi_auth_classify_route(const char *method, const char *path,
                                              const TriPiHttpRoute *matched_route) {
    if (method && strcmp(method, "OPTIONS") == 0) {
        return TRIPI_AUTH_ROUTE_PUBLIC;
    }

    const char *p = (path && path[0]) ? path : "";
    char norm[512];
    bool suspicious = false;
    auth_normalize_path(p, norm, sizeof(norm), &suspicious);

    /* Explicit admin flag or admin / model-mutation path prefix (raw OR normalized) always wins */
    if (matched_route && (matched_route->flags & TRIPI_HTTP_ROUTE_ADMIN)) {
        return TRIPI_AUTH_ROUTE_ADMIN;
    }
    if (path_is_admin_prefix(p) || path_is_admin_prefix(norm)) {
        return TRIPI_AUTH_ROUTE_ADMIN;
    }

    /* Public liveness/readiness: strictly GET/HEAD exact /health or /ready, ZERO traversal or '//' */
    if (!suspicious) {
        if (matched_route && (matched_route->flags & TRIPI_HTTP_ROUTE_PUBLIC)) {
            return TRIPI_AUTH_ROUTE_PUBLIC;
        }
        bool is_get_head = (!method || strcmp(method, "GET") == 0 || strcmp(method, "HEAD") == 0);
        if (is_get_head && (path_exact_or_query(p, "/health") || path_exact_or_query(p, "/ready"))) {
            return TRIPI_AUTH_ROUTE_PUBLIC;
        }
    }

    /* Metrics routes (raw OR normalized) */
    if (matched_route && (matched_route->flags & TRIPI_HTTP_ROUTE_METRICS)) {
        return TRIPI_AUTH_ROUTE_METRICS;
    }
    if ((!suspicious && path_exact_or_prefix(p, "/metrics")) ||
        path_exact_or_prefix(norm, "/metrics")) {
        return TRIPI_AUTH_ROUTE_METRICS;
    }

    /* Shared recall & tool archive routes (raw OR normalized) */
    if (path_exact_or_prefix(p, "/v1/recall") || path_exact_or_prefix(norm, "/v1/recall")) {
        return TRIPI_AUTH_ROUTE_RECALL;
    }

    return TRIPI_AUTH_ROUTE_INFERENCE;
}

bool tripi_auth_route_requires_quota(TriPiAuthRouteClass rc) {
    return (rc == TRIPI_AUTH_ROUTE_INFERENCE || rc == TRIPI_AUTH_ROUTE_RECALL);
}

static bool cors_origin_matches(const AuthCorsState *cs, const char *origin,
                                char *out_allow, size_t out_cap, bool *out_vary) {
    if (out_allow && out_cap > 0u) out_allow[0] = '\0';
    if (out_vary) *out_vary = false;
    if (!cs) return false;

    if (cs->wildcard_origin) {
        if (origin && origin[0]) {
            if (!auth_valid_cors_origin_str(origin, strlen(origin), false)) return false;
        }
        if (out_allow && out_cap > 0u) snprintf(out_allow, out_cap, "*");
        return true;
    }
    if (!origin || !origin[0]) return false;
    size_t olen = strlen(origin);
    if (!auth_valid_cors_origin_str(origin, olen, false)) return false;

    if (cs->localhost_default) {
        if (auth_is_localhost_origin(origin, olen)) {
            if (out_allow && out_cap > 0u) snprintf(out_allow, out_cap, "%s", origin);
            if (out_vary) *out_vary = true;
            return true;
        }
        return false;
    }

    for (size_t i = 0; i < cs->n_origins; i++) {
        if (strcmp(cs->origins[i], origin) == 0) {
            if (out_allow && out_cap > 0u) snprintf(out_allow, out_cap, "%s", origin);
            if (out_vary) *out_vary = true;
            return true;
        }
    }
    return false;
}

static bool cors_method_matches(const AuthCorsState *cs, const char *method) {
    if (!cs || !method || !method[0]) return false;
    for (size_t i = 0; i < cs->n_methods; i++) {
        if (strcmp(cs->methods[i], method) == 0) return true;
    }
    return false;
}

static bool cors_header_matches(const AuthCorsState *cs, const char *hdr, size_t hlen) {
    if (!cs || !hdr || hlen == 0u) return false;
    for (size_t i = 0; i < cs->n_headers; i++) {
        if (strlen(cs->headers[i]) == hlen && auth_strncaseeq(cs->headers[i], hdr, hlen)) {
            return true;
        }
    }
    return false;
}

static void cors_join_list(char *dst, size_t cap, const char *src_base, size_t stride, size_t count) {
    if (!dst || cap == 0u) return;
    dst[0] = '\0';
    size_t w = 0u;
    for (size_t i = 0; i < count; i++) {
        const char *item = src_base + i * stride;
        int n = snprintf(dst + w, cap - w, "%s%s", w > 0u ? ", " : "", item);
        if (n < 0 || w + (size_t)n >= cap) break;
        w += (size_t)n;
    }
}

int tripi_auth_eval_cors_preflight_parts(const TriPiAuth *auth,
                                         const char *origin,
                                         const char *req_method,
                                         const char *req_headers,
                                         size_t content_length,
                                         TriPiAuthCorsDecision *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!auth || !auth->impl) {
        out->allowed     = false;
        out->http_status = 500;
        snprintf(out->error_msg, sizeof(out->error_msg), "auth subsystem not initialized");
        return -1;
    }
    const AuthCorsState *cs = &auth->impl->cors;

    if (content_length > 0u) {
        out->allowed     = false;
        out->http_status = 400;
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "OPTIONS preflight must not carry a request body");
        return -1;
    }

    /* Validate Origin */
    bool has_origin = (origin && origin[0] != '\0');
    if (has_origin && !auth_valid_cors_origin_str(origin, strlen(origin), false)) {
        out->allowed     = false;
        out->http_status = 400;
        snprintf(out->error_msg, sizeof(out->error_msg), "malformed Origin header");
        return -1;
    }
    if (!cors_origin_matches(cs, origin, out->allow_origin, sizeof(out->allow_origin),
                             &out->vary_origin)) {
        out->allowed     = false;
        out->http_status = 403;
        snprintf(out->error_msg, sizeof(out->error_msg), "CORS origin not allowed");
        return -1;
    }

    /* Validate Access-Control-Request-Method */
    bool has_req_method = (req_method && req_method[0] != '\0');
    if (!has_req_method) {
        /* In strict non-wildcard mode, a valid CORS preflight must name the requested method */
        if (!cs->wildcard_origin) {
            out->allowed     = false;
            out->http_status = 400;
            snprintf(out->error_msg, sizeof(out->error_msg),
                     "missing Access-Control-Request-Method header");
            return -1;
        }
    } else {
        size_t mlen = strlen(req_method);
        for (size_t i = 0; i < mlen; i++) {
            if (!auth_is_tchar((unsigned char)req_method[i])) {
                out->allowed     = false;
                out->http_status = 400;
                snprintf(out->error_msg, sizeof(out->error_msg),
                         "malformed Access-Control-Request-Method header");
                return -1;
            }
        }
        if (!cors_method_matches(cs, req_method)) {
            out->allowed     = false;
            out->http_status = 405;
            snprintf(out->error_msg, sizeof(out->error_msg),
                     "CORS preflight method not allowed");
            return -1;
        }
    }

    /* Validate Access-Control-Request-Headers (strict comma-separated token list + allowlist) */
    if (req_headers && req_headers[0] != '\0') {
        size_t len = strlen(req_headers);
        size_t pos = 0u;
        while (pos < len) {
            while (pos < len && (req_headers[pos] == ' ' || req_headers[pos] == '\t')) pos++;
            size_t start = pos;
            while (pos < len && req_headers[pos] != ',') pos++;
            size_t end = pos;
            while (end > start && (req_headers[end - 1u] == ' ' || req_headers[end - 1u] == '\t')) end--;
            if (end == start) {
                out->allowed     = false;
                out->http_status = 400;
                snprintf(out->error_msg, sizeof(out->error_msg),
                         "malformed Access-Control-Request-Headers");
                return -1;
            }
            size_t hlen = end - start;
            for (size_t k = start; k < end; k++) {
                if (!auth_is_tchar((unsigned char)req_headers[k])) {
                    out->allowed     = false;
                    out->http_status = 400;
                    snprintf(out->error_msg, sizeof(out->error_msg),
                             "invalid character in Access-Control-Request-Headers");
                    return -1;
                }
            }
            if (!cors_header_matches(cs, req_headers + start, hlen)) {
                out->allowed     = false;
                out->http_status = 403;
                snprintf(out->error_msg, sizeof(out->error_msg),
                         "CORS requested header not allowed");
                return -1;
            }
            if (pos < len && req_headers[pos] == ',') {
                pos++;
                if (pos == len) {
                    /* Trailing comma */
                    out->allowed     = false;
                    out->http_status = 400;
                    snprintf(out->error_msg, sizeof(out->error_msg),
                             "malformed Access-Control-Request-Headers");
                    return -1;
                }
            }
        }
    }

    out->allowed           = true;
    out->http_status       = 204;
    out->allow_credentials = cs->allow_credentials;
    out->max_age_seconds   = cs->max_age_seconds;
    cors_join_list(out->allow_methods, sizeof(out->allow_methods),
                   (const char *)cs->methods, sizeof(cs->methods[0]), cs->n_methods);
    cors_join_list(out->allow_headers, sizeof(out->allow_headers),
                   (const char *)cs->headers, sizeof(cs->headers[0]), cs->n_headers);
    return 0;
}

int tripi_auth_eval_cors_preflight(const TriPiAuth *auth, const TriPiHttpReq *req,
                                   TriPiAuthCorsDecision *out) {
    if (!req) {
        return tripi_auth_eval_cors_preflight_parts(auth, NULL, NULL, NULL, 0u, out);
    }
    return tripi_auth_eval_cors_preflight_parts(auth, req->origin, req->cors_req_method,
                                                req->cors_req_headers, req->content_length, out);
}

int tripi_auth_format_cors_headers(const TriPiAuthCorsDecision *dec,
                                   char *out, size_t out_cap) {
    if (!dec || !dec->allowed || !out || out_cap < 2u) return -1;
    int n = snprintf(out, out_cap,
                     "Access-Control-Allow-Origin: %s\r\n"
                     "%s"
                     "Access-Control-Allow-Methods: %s\r\n"
                     "Access-Control-Allow-Headers: %s\r\n"
                     "%s"
                     "Access-Control-Max-Age: %u\r\n",
                     dec->allow_origin,
                     dec->vary_origin ? "Vary: Origin\r\n" : "",
                     dec->allow_methods,
                     dec->allow_headers,
                     dec->allow_credentials ? "Access-Control-Allow-Credentials: true\r\n" : "",
                     dec->max_age_seconds);
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}

bool tripi_auth_eval_cors_origin(const TriPiAuth *auth, const char *origin,
                                 char *out_allow_origin, size_t out_cap,
                                 bool *out_vary_origin, bool *out_allow_credentials) {
    if (out_allow_origin && out_cap > 0u) out_allow_origin[0] = '\0';
    if (out_vary_origin) *out_vary_origin = false;
    if (out_allow_credentials) *out_allow_credentials = false;
    if (!auth || !auth->impl) return false;
    bool ok = cors_origin_matches(&auth->impl->cors, origin, out_allow_origin, out_cap,
                                  out_vary_origin);
    if (ok && out_allow_credentials) {
        *out_allow_credentials = auth->impl->cors.allow_credentials;
    }
    return ok;
}

/* ============================================================================
 * Constant-Time Principal Resolution & Access Policy Enforcement
 * ============================================================================ */

static void set_decision(TriPiHttpAuthzDecision *dec, TriPiHttpAuthzAction action,
                         int status, const char *status_text, const char *msg,
                         bool authenticated) {
    if (!dec) return;
    memset(dec, 0, sizeof(*dec));
    dec->action        = action;
    dec->status        = status;
    dec->status_text   = status_text;
    dec->message       = msg;
    dec->authenticated = authenticated;
}

/* Constant-time scan over ALL TRIPI_AUTH_MAX_KEYS (64) slots. Zero early exit. */
static bool auth_match_scoped_key_ct(const struct TriPiAuthImpl *impl,
                                     const uint8_t presented_digest[TRIPI_SHA256_BYTES],
                                     uint32_t *out_key_index) {
    uint32_t matched_any = 0u;
    uint32_t matched_idx = 0u;

    for (uint32_t i = 0; i < TRIPI_AUTH_MAX_KEYS; i++) {
        uint32_t eq    = auth_ct_eq32(presented_digest, impl->keys[i].digest);
        uint32_t valid = impl->keys[i].active ? 1u : 0u;
        uint32_t hit   = eq & valid;
        uint32_t mask  = 0u - hit; /* 0xFFFFFFFFu on hit, 0u otherwise */
        matched_any |= hit;
        matched_idx  = (matched_idx & ~mask) | (i & mask);
    }

    if (out_key_index) *out_key_index = matched_any ? matched_idx : UINT32_MAX;
    return (matched_any != 0u);
}

static void populate_legacy_principal(const struct TriPiAuthImpl *impl,
                                      const TriPiAuthExtractedHeaders *ext,
                                      bool authenticated,
                                      TriPiAuthPrincipal *p) {
    memset(p, 0, sizeof(*p));
    p->mode          = impl->mode;
    p->authenticated = authenticated;
    p->key_index     = UINT32_MAX;
    p->tenant_index  = UINT32_MAX;
    /* Legacy modes NEVER receive TRIPI_AUTH_SCOPE_ADMIN! */
    p->scopes        = TRIPI_AUTH_SCOPE_INFERENCE | TRIPI_AUTH_SCOPE_METRICS;

    if (impl->mode == TRIPI_AUTH_MODE_LEGACY_KEY && authenticated) {
        snprintf(p->key_id, sizeof(p->key_id), "legacy_key");
        snprintf(p->fingerprint, sizeof(p->fingerprint), "%s", impl->legacy_fingerprint);
        snprintf(p->tenant_id, sizeof(p->tenant_id), "auth_%.16s", impl->legacy_bearer_sha256_hex);
    } else if (ext && ext->cred_status == TRIPI_AUTH_CRED_OK) {
        snprintf(p->key_id, sizeof(p->key_id), "legacy_anon");
        snprintf(p->tenant_id, sizeof(p->tenant_id), "auth_%.16s", ext->bearer_sha256_hex);
    } else {
        snprintf(p->key_id, sizeof(p->key_id), "legacy_anon");
        snprintf(p->tenant_id, sizeof(p->tenant_id), "default");
    }
}

static void populate_decision_cors_for_origin(const TriPiAuth *auth,
                                              const TriPiAuthExtractedHeaders *ext,
                                              TriPiHttpAuthzDecision *dec) {
    if (!auth || !ext || !dec || dec->action != TRIPI_HTTP_AUTHZ_ALLOW) return;
    if (!ext->has_origin || ext->origin_invalid || ext->origin[0] == '\0') return;
    char allow_orig[TRIPI_AUTH_CORS_ITEM_MAX_LEN + 1u];
    bool vary = false, creds = false;
    if (tripi_auth_eval_cors_origin(auth, ext->origin, allow_orig, sizeof(allow_orig),
                                    &vary, &creds)) {
        snprintf(dec->cors_allow_origin, sizeof(dec->cors_allow_origin), "%s", allow_orig);
        dec->cors_vary_origin       = vary;
        dec->cors_allow_credentials = creds;
    }
}

int tripi_auth_authorize_extracted(const TriPiAuth *auth,
                                   const char *method,
                                   const char *path,
                                   size_t content_length,
                                   const TriPiAuthExtractedHeaders *ext,
                                   const TriPiHttpRoute *matched_route,
                                   TriPiAuthPrincipal *out_principal,
                                   TriPiHttpAuthzDecision *out_decision) {
    TriPiAuthPrincipal local_p;
    memset(&local_p, 0, sizeof(local_p));
    local_p.key_index    = UINT32_MAX;
    local_p.tenant_index = UINT32_MAX;
    if (out_principal) *out_principal = local_p;

    if (!auth || !auth->impl || !method || !path || !ext) {
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 500,
                     "Internal Server Error", "authentication subsystem not initialized", false);
        return -1;
    }

    const struct TriPiAuthImpl *impl = auth->impl;
    TriPiAuthRouteClass rclass = tripi_auth_classify_route(method, path, matched_route);

    /* 0. Structural/framing header errors always fail closed with 400 (including OPTIONS & public) */
    if (ext->header_syntax_error) {
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 400, "Bad Request",
                     "malformed HTTP headers", false);
        return -1;
    }

    /* 1. OPTIONS CORS preflight: narrowly validated without requiring bearer credentials */
    if (strcmp(method, "OPTIONS") == 0) {
        if (ext->origin_invalid || ext->cors_req_method_invalid || ext->cors_req_headers_invalid) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 400, "Bad Request",
                         "malformed or duplicate CORS preflight headers", false);
            return -1;
        }
        TriPiAuthCorsDecision cdec;
        if (tripi_auth_eval_cors_preflight_parts(auth,
                                                 ext->has_origin ? ext->origin : NULL,
                                                 ext->has_cors_req_method ? ext->cors_req_method : NULL,
                                                 ext->has_cors_req_headers ? ext->cors_req_headers : NULL,
                                                 content_length, &cdec) != 0) {
            const char *msg = "CORS preflight rejected";
            const char *st  = "Forbidden";
            if (cdec.http_status == 400) {
                st  = "Bad Request";
                msg = "malformed CORS preflight request";
            } else if (cdec.http_status == 405) {
                st  = "Method Not Allowed";
                msg = "CORS preflight method not allowed";
            }
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, cdec.http_status, st, msg, false);
            return -1;
        }
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_ALLOW, 204, "No Content", NULL, false);
        if (out_decision) {
            snprintf(out_decision->cors_allow_origin, sizeof(out_decision->cors_allow_origin),
                     "%s", cdec.allow_origin);
            out_decision->cors_vary_origin       = cdec.vary_origin;
            out_decision->cors_allow_credentials = cdec.allow_credentials;
            if (tripi_auth_format_cors_headers(&cdec, out_decision->cors_preflight_headers,
                                               sizeof(out_decision->cors_preflight_headers)) < 0) {
                out_decision->cors_preflight_headers[0] = '\0';
            }
        }
        return 0;
    }

    /* 1b. Duplicate or oversized Origin header fails closed on all methods */
    if (ext->origin_invalid) {
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 400, "Bad Request",
                     "malformed, oversized, or duplicate Origin header", false);
        return -1;
    }

    /* 2. Public liveness (/health) and readiness (/ready) probes:
     *    Always allow unauthenticated liveness probes, while ALSO authenticating valid
     *    credentials when presented so authenticated /health callers receive full metadata. */
    if (rclass == TRIPI_AUTH_ROUTE_PUBLIC) {
        bool pub_authed = false;
        local_p.mode = impl->mode;
        snprintf(local_p.key_id, sizeof(local_p.key_id), "public");
        if (ext->cred_status == TRIPI_AUTH_CRED_OK) {
            if (impl->mode == TRIPI_AUTH_MODE_LEGACY_KEY &&
                auth_ct_eq32(ext->token_digest, impl->legacy_key_digest) == 1u) {
                populate_legacy_principal(impl, ext, true, &local_p);
                pub_authed = true;
            } else if (impl->mode == TRIPI_AUTH_MODE_SCOPED) {
                uint32_t kidx = UINT32_MAX;
                if (auth_match_scoped_key_ct(impl, ext->token_digest, &kidx) && kidx < impl->n_keys) {
                    const AuthKeySlot      *ks = &impl->keys[kidx];
                    const AuthTenantBucket *tb = &impl->tenants[ks->tenant_index];
                    local_p.mode          = TRIPI_AUTH_MODE_SCOPED;
                    local_p.authenticated = true;
                    local_p.key_index     = kidx;
                    local_p.tenant_index  = ks->tenant_index;
                    local_p.scopes        = ks->scopes;
                    snprintf(local_p.tenant_id, sizeof(local_p.tenant_id), "%s", tb->tenant_id);
                    snprintf(local_p.key_id, sizeof(local_p.key_id), "%s", ks->key_id);
                    snprintf(local_p.fingerprint, sizeof(local_p.fingerprint), "%s", ks->fingerprint);
                    pub_authed = true;
                }
            }
        }
        if (out_principal) *out_principal = local_p;
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_ALLOW, 200, "OK", NULL, pub_authed);
        populate_decision_cors_for_origin(auth, ext, out_decision);
        return 0;
    }

    /* 3. Check credential header extraction errors */
    if (ext->cred_status != TRIPI_AUTH_CRED_NONE && ext->cred_status != TRIPI_AUTH_CRED_OK) {
        int st = (ext->cred_status == TRIPI_AUTH_CRED_ERR_DUPLICATE ||
                  ext->cred_status == TRIPI_AUTH_CRED_ERR_CONFLICTING) ? 400 : 401;
        const char *st_txt = (st == 400) ? "Bad Request" : "Unauthorized";
        const char *msg =
            (ext->cred_status == TRIPI_AUTH_CRED_ERR_CONFLICTING)
                ? "conflicting Authorization and X-API-Key credentials"
            : (ext->cred_status == TRIPI_AUTH_CRED_ERR_DUPLICATE)
                ? "duplicate credential header"
            : (ext->cred_status == TRIPI_AUTH_CRED_ERR_OVERSIZED)
                ? "oversized credential header"
                : "malformed or empty credential header";
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, st, st_txt, msg, false);
        return -1;
    }

    /* 4. Mode-specific authentication & access policy matrix */
    if (impl->mode == TRIPI_AUTH_MODE_NONE) {
        /* Reject duplicate/conflicting/invalid tenant headers across all modes */
        if (ext->has_tenant_hdr &&
            (ext->tenant_hdr_conflicting || ext->tenant_hdr_invalid || ext->tenant_hdr_empty ||
             !tripi_auth_tenant_id_valid(ext->tenant_hdr, strlen(ext->tenant_hdr)))) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 400, "Bad Request",
                         "invalid, empty, oversized, or conflicting tenant header", false);
            return -1;
        }
        if (rclass == TRIPI_AUTH_ROUTE_ADMIN) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 503, "Service Unavailable",
                         "administration endpoints are disabled; configure --auth-config with admin scope",
                         false);
            return -1;
        }
        populate_legacy_principal(impl, ext, false, &local_p);
        if (out_principal) *out_principal = local_p;
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_ALLOW, 200, "OK", NULL, false);
        populate_decision_cors_for_origin(auth, ext, out_decision);
        return 0;
    }

    if (impl->mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        if (ext->cred_status != TRIPI_AUTH_CRED_OK) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 401, "Unauthorized",
                         "missing Bearer token or X-API-Key", false);
            return -1;
        }
        bool match = (auth_ct_eq32(ext->token_digest, impl->legacy_key_digest) == 1u);
        if (!match) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 401, "Unauthorized",
                         "invalid API key", false);
            return -1;
        }
        populate_legacy_principal(impl, ext, true, &local_p);
        if (out_principal) *out_principal = local_p;

        if (ext->has_tenant_hdr &&
            (ext->tenant_hdr_conflicting || ext->tenant_hdr_invalid || ext->tenant_hdr_empty ||
             !tripi_auth_tenant_id_valid(ext->tenant_hdr, strlen(ext->tenant_hdr)))) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 400, "Bad Request",
                         "invalid, empty, oversized, or conflicting tenant header", true);
            return -1;
        }
        if (rclass == TRIPI_AUTH_ROUTE_ADMIN) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 403, "Forbidden",
                         "legacy --api-key cannot access admin or model mutation routes; explicit admin scope required",
                         true);
            return -1;
        }
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_ALLOW, 200, "OK", NULL, true);
        populate_decision_cors_for_origin(auth, ext, out_decision);
        return 0;
    }

    /* 5. Scoped mode (--auth-config): constant-time scan over ALL 64 slots */
    if (ext->cred_status != TRIPI_AUTH_CRED_OK) {
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 401, "Unauthorized",
                     "missing Bearer token or X-API-Key", false);
        return -1;
    }

    uint32_t kidx = UINT32_MAX;
    bool matched = auth_match_scoped_key_ct(impl, ext->token_digest, &kidx);
    if (!matched || kidx >= impl->n_keys) {
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 401, "Unauthorized",
                     "invalid API credentials", false);
        return -1;
    }

    const AuthKeySlot      *ks = &impl->keys[kidx];
    const AuthTenantBucket *tb = &impl->tenants[ks->tenant_index];

    local_p.mode          = TRIPI_AUTH_MODE_SCOPED;
    local_p.authenticated = true;
    local_p.key_index     = kidx;
    local_p.tenant_index  = ks->tenant_index;
    local_p.scopes        = ks->scopes;
    snprintf(local_p.tenant_id, sizeof(local_p.tenant_id), "%s", tb->tenant_id);
    snprintf(local_p.key_id, sizeof(local_p.key_id), "%s", ks->key_id);
    snprintf(local_p.fingerprint, sizeof(local_p.fingerprint), "%s", ks->fingerprint);
    if (out_principal) *out_principal = local_p;

    /* 5a. Pre-body header tenant spoof check in scoped mode */
    if (ext->has_tenant_hdr) {
        if (ext->tenant_hdr_invalid || ext->tenant_hdr_empty ||
            !tripi_auth_tenant_id_valid(ext->tenant_hdr, strlen(ext->tenant_hdr))) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 400, "Bad Request",
                         "invalid, empty, oversized, or conflicting tenant header", true);
            return -1;
        }
        if (strcmp(ext->tenant_hdr, local_p.tenant_id) != 0) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 403, "Forbidden",
                         "tenant header does not match authenticated principal", true);
            return -1;
        }
    }

    /* 5b. R2 Scoped-mode strictly partitioned recall & tool-archive authorization:
     *     - /v1/recall/reindex targets global trusted repo from filesystem paths ->
     *       requires explicit TRIPI_AUTH_SCOPE_ADMIN + admin_enabled (403 / 503).
     *     - Tenant/conversation partitioned recall endpoints (/v1/recall/query, ingest,
     *       compress, range) require TRIPI_AUTH_SCOPE_INFERENCE + valid authenticated
     *       principal tenant_id (header tenant spoofing was already rejected in 5a). */
    if (rclass == TRIPI_AUTH_ROUTE_RECALL) {
        char norm_rec[512];
        bool rec_susp = false;
        auth_normalize_path(path, norm_rec, sizeof(norm_rec), &rec_susp);
        (void)rec_susp;
        bool is_reindex = path_exact_or_prefix(path, "/v1/recall/reindex") ||
                          path_exact_or_prefix(norm_rec, "/v1/recall/reindex");
        if (is_reindex) {
            if ((local_p.scopes & TRIPI_AUTH_SCOPE_ADMIN) == 0u) {
                set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 403, "Forbidden",
                             "missing required scope: admin (required for /v1/recall/reindex)",
                             true);
                return -1;
            }
            if (!impl->admin_enabled) {
                set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 503, "Service Unavailable",
                             "administration endpoints are disabled by configuration", true);
                return -1;
            }
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_ALLOW, 200, "OK", NULL, true);
            populate_decision_cors_for_origin(auth, ext, out_decision);
            return 0;
        }
        if ((local_p.scopes & TRIPI_AUTH_SCOPE_INFERENCE) == 0u) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 403, "Forbidden",
                         "missing required scope: inference (required for partitioned recall)",
                         true);
            return -1;
        }
        if (!tripi_auth_tenant_id_valid(local_p.tenant_id, strlen(local_p.tenant_id))) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 403, "Forbidden",
                         "authenticated principal lacks a valid tenant_id for partitioned recall",
                         true);
            return -1;
        }
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_ALLOW, 200, "OK", NULL, true);
        populate_decision_cors_for_origin(auth, ext, out_decision);
        return 0;
    }

    /* 5c. Scope & admin_enabled matrix */
    if (rclass == TRIPI_AUTH_ROUTE_ADMIN) {
        if ((local_p.scopes & TRIPI_AUTH_SCOPE_ADMIN) == 0u) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 403, "Forbidden",
                         "missing required scope: admin", true);
            return -1;
        }
        if (!impl->admin_enabled) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 503, "Service Unavailable",
                         "administration endpoints are disabled by configuration", true);
            return -1;
        }
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_ALLOW, 200, "OK", NULL, true);
        populate_decision_cors_for_origin(auth, ext, out_decision);
        return 0;
    }

    if (rclass == TRIPI_AUTH_ROUTE_METRICS) {
        if ((local_p.scopes & TRIPI_AUTH_SCOPE_METRICS) == 0u) {
            set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 403, "Forbidden",
                         "missing required scope: metrics", true);
            return -1;
        }
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_ALLOW, 200, "OK", NULL, true);
        populate_decision_cors_for_origin(auth, ext, out_decision);
        return 0;
    }

    /* Default: TRIPI_AUTH_ROUTE_INFERENCE */
    if ((local_p.scopes & TRIPI_AUTH_SCOPE_INFERENCE) == 0u) {
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 403, "Forbidden",
                     "missing required scope: inference", true);
        return -1;
    }
    set_decision(out_decision, TRIPI_HTTP_AUTHZ_ALLOW, 200, "OK", NULL, true);
    populate_decision_cors_for_origin(auth, ext, out_decision);
    return 0;
}

int tripi_auth_authorize_http(const TriPiAuth *auth,
                              const TriPiHttpReq *req,
                              const TriPiHttpRoute *matched_route,
                              TriPiAuthPrincipal *out_principal,
                              TriPiHttpAuthzDecision *out_decision) {
    if (!auth || !auth->impl || !req) {
        if (out_principal) {
            memset(out_principal, 0, sizeof(*out_principal));
            out_principal->key_index    = UINT32_MAX;
            out_principal->tenant_index = UINT32_MAX;
        }
        set_decision(out_decision, TRIPI_HTTP_AUTHZ_DENY, 500,
                     "Internal Server Error", "authentication subsystem not initialized", false);
        return -1;
    }

    TriPiAuthExtractedHeaders ext;
    char parse_err[128] = {0};
    (void)tripi_auth_extract_http_req(req, &ext, parse_err, sizeof(parse_err));
    int rc = tripi_auth_authorize_extracted(auth, req->method, req->path, req->content_length,
                                            &ext, matched_route, out_principal, out_decision);
    auth_secure_zero(&ext, sizeof(ext));
    return rc;
}

void tripi_auth_http_authz_cb(TriPiHttpConn *conn,
                              const TriPiHttpReq *req,
                              const TriPiHttpRoute *matched_route,
                              TriPiHttpAuthzDecision *decision,
                              void *ctx) {
    (void)conn;
    const TriPiAuth *auth = (const TriPiAuth *)ctx;
    (void)tripi_auth_authorize_http(auth, req, matched_route, NULL, decision);
}

/* ============================================================================
 * Tenant Resolution & Model Mutation Authorization
 * ============================================================================ */

int tripi_auth_resolve_tenant_parts(const TriPiAuth *auth,
                                    const TriPiAuthPrincipal *principal,
                                    const char *hdr_tenant,
                                    size_t hdr_tenant_len,
                                    bool hdr_tenant_truncated,
                                    const char *body_tenant,
                                    size_t body_tenant_len,
                                    const char *legacy_bearer_sha256_hex,
                                    char *out_tenant,
                                    size_t out_cap,
                                    int *out_http_status,
                                    char *err_buf,
                                    size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_http_status) *out_http_status = 200;
    if (!auth || !auth->impl || !out_tenant || out_cap < 40u) {
        if (out_http_status) *out_http_status = 500;
        auth_set_err(err_buf, err_cap, "invalid arguments to tripi_auth_resolve_tenant_parts");
        return -1;
    }

    const struct TriPiAuthImpl *impl = auth->impl;

    /* Common NUL checks */
    if (hdr_tenant_len > 0u &&
        (!hdr_tenant || memchr(hdr_tenant, '\0', hdr_tenant_len) != NULL)) {
        if (out_http_status) *out_http_status = 400;
        auth_set_err(err_buf, err_cap, "tenant header must not contain embedded NUL bytes");
        return -1;
    }
    if (body_tenant_len > 0u &&
        (!body_tenant || memchr(body_tenant, '\0', body_tenant_len) != NULL)) {
        if (out_http_status) *out_http_status = 400;
        auth_set_err(err_buf, err_cap, "tenant_id must not contain embedded NUL bytes");
        return -1;
    }

    /* ---- Scoped mode: principal is authoritative; reject any mismatch ---- */
    if (impl->mode == TRIPI_AUTH_MODE_SCOPED) {
        if (!principal || !principal->authenticated || !principal->tenant_id[0]) {
            if (out_http_status) *out_http_status = 401;
            auth_set_err(err_buf, err_cap, "unauthenticated principal in scoped mode");
            return -1;
        }
        if (hdr_tenant_truncated) {
            if (out_http_status) *out_http_status = 400;
            auth_set_err(err_buf, err_cap, "tenant header exceeds maximum length of 63 bytes");
            return -1;
        }
        if (hdr_tenant_len > 0u) {
            if (hdr_tenant_len > TRIPI_AUTH_TENANT_MAX_LEN ||
                !tripi_auth_tenant_id_valid(hdr_tenant, hdr_tenant_len)) {
                if (out_http_status) *out_http_status = 400;
                auth_set_err(err_buf, err_cap, "invalid tenant header format");
                return -1;
            }
            if (strlen(principal->tenant_id) != hdr_tenant_len ||
                memcmp(principal->tenant_id, hdr_tenant, hdr_tenant_len) != 0) {
                if (out_http_status) *out_http_status = 403;
                auth_set_err(err_buf, err_cap,
                             "tenant header does not match authenticated principal");
                return -1;
            }
        }
        if (body_tenant_len > 0u) {
            if (body_tenant_len > TRIPI_AUTH_TENANT_MAX_LEN ||
                !tripi_auth_tenant_id_valid(body_tenant, body_tenant_len)) {
                if (out_http_status) *out_http_status = 400;
                auth_set_err(err_buf, err_cap,
                             "invalid tenant_id in request body (max 63 chars, safe namespace)");
                return -1;
            }
            if (strlen(principal->tenant_id) != body_tenant_len ||
                memcmp(principal->tenant_id, body_tenant, body_tenant_len) != 0) {
                if (out_http_status) *out_http_status = 403;
                auth_set_err(err_buf, err_cap,
                             "request body tenant_id does not match authenticated principal");
                return -1;
            }
        }
        if (strlen(principal->tenant_id) >= out_cap) {
            if (out_http_status) *out_http_status = 500;
            auth_set_err(err_buf, err_cap, "tenant output buffer too small");
            return -1;
        }
        snprintf(out_tenant, out_cap, "%s", principal->tenant_id);
        return 0;
    }

    /* ---- Legacy modes (NONE / LEGACY_KEY): enforce tripi_auth_tenant_id_valid() across ALL modes ---- */
    if (hdr_tenant_truncated) {
        if (out_http_status) *out_http_status = 400;
        auth_set_err(err_buf, err_cap, "tenant_id exceeds maximum length of 63 bytes");
        return -1;
    }
    if (hdr_tenant_len > 0u && !tripi_auth_tenant_id_valid(hdr_tenant, hdr_tenant_len)) {
        if (out_http_status) *out_http_status = 400;
        auth_set_err(err_buf, err_cap,
                     "invalid tenant header format (must match [A-Za-z0-9][A-Za-z0-9._-]{0,62} without '..')");
        return -1;
    }
    if (body_tenant_len > 0u && !tripi_auth_tenant_id_valid(body_tenant, body_tenant_len)) {
        if (out_http_status) *out_http_status = 400;
        auth_set_err(err_buf, err_cap,
                     "invalid tenant_id in request body (must match [A-Za-z0-9][A-Za-z0-9._-]{0,62} without '..')");
        return -1;
    }

    const char *raw_ten = (body_tenant && body_tenant_len > 0u) ? body_tenant
                        : ((hdr_tenant && hdr_tenant_len > 0u) ? hdr_tenant : "");
    size_t      raw_len = (body_tenant && body_tenant_len > 0u) ? body_tenant_len
                        : ((hdr_tenant && hdr_tenant_len > 0u) ? hdr_tenant_len : 0u);
    if (raw_len > TRIPI_AUTH_TENANT_MAX_LEN || raw_len >= out_cap) {
        if (out_http_status) *out_http_status = 400;
        auth_set_err(err_buf, err_cap, "tenant_id exceeds maximum length of 63 bytes");
        return -1;
    }

    const char *bearer_hex = NULL;
    if (impl->mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        if (!principal || !principal->authenticated) {
            if (out_http_status) *out_http_status = 401;
            auth_set_err(err_buf, err_cap, "unauthenticated legacy principal");
            return -1;
        }
        bearer_hex = impl->legacy_bearer_sha256_hex;
    } else if (legacy_bearer_sha256_hex && legacy_bearer_sha256_hex[0]) {
        bearer_hex = legacy_bearer_sha256_hex;
    }

    if (bearer_hex && bearer_hex[0]) {
        if (raw_len > 0u) {
            char thash[TRIPI_SHA256_HEX];
            tripi_sha256_bytes_hex(raw_ten, raw_len, thash);
            snprintf(out_tenant, out_cap, "auth_%.16s_%.16s", bearer_hex, thash);
        } else {
            snprintf(out_tenant, out_cap, "auth_%.16s", bearer_hex);
        }
    } else if (raw_len > 0u) {
        memcpy(out_tenant, raw_ten, raw_len);
        out_tenant[raw_len] = '\0';
    } else {
        snprintf(out_tenant, out_cap, "default");
    }

    return 0;
}

int tripi_auth_resolve_tenant(const TriPiAuth *auth,
                              const TriPiAuthPrincipal *principal,
                              const TriPiHttpReq *req,
                              const char *body_tenant,
                              size_t body_tenant_len,
                              char *out_tenant,
                              size_t out_cap,
                              int *out_http_status,
                              char *err_buf,
                              size_t err_cap) {
    const char *hdr_ten   = (req && req->tenant_hdr[0]) ? req->tenant_hdr : NULL;
    size_t      hdr_len   = hdr_ten ? strnlen(req->tenant_hdr, sizeof(req->tenant_hdr)) : 0u;
    bool        hdr_trunc = req ? req->tenant_hdr_truncated : false;

    /* In scoped mode, also reject explicit empty X-Tenant-Id header if has_tenant_hdr is true */
    if (auth && auth->impl && auth->impl->mode == TRIPI_AUTH_MODE_SCOPED &&
        req && req->has_tenant_hdr && hdr_len == 0u && !hdr_trunc) {
        if (out_http_status) *out_http_status = 400;
        auth_set_err(err_buf, err_cap, "empty tenant header is invalid in scoped mode");
        return -1;
    }

    TriPiAuthExtractedHeaders ext;
    memset(&ext, 0, sizeof(ext));
    const char *legacy_bhex = NULL;
    if (auth && auth->impl && auth->impl->mode == TRIPI_AUTH_MODE_NONE &&
        req && (req->has_auth_hdr || req->auth[0] || req->has_api_key_hdr || req->api_key_hdr[0] ||
                req->has_goog_api_key_hdr || req->goog_api_key_hdr[0])) {
        if (tripi_auth_extract_http_req(req, &ext, NULL, 0u) == 0 &&
            ext.cred_status == TRIPI_AUTH_CRED_OK) {
            legacy_bhex = ext.bearer_sha256_hex;
        }
    }

    int rc = tripi_auth_resolve_tenant_parts(auth, principal,
                                             hdr_ten, hdr_len, hdr_trunc,
                                             body_tenant, body_tenant_len,
                                             legacy_bhex,
                                             out_tenant, out_cap,
                                             out_http_status, err_buf, err_cap);
    auth_secure_zero(&ext, sizeof(ext));
    return rc;
}

bool tripi_auth_can_mutate_model(const TriPiAuth *auth, const TriPiAuthPrincipal *principal) {
    if (!auth || !auth->impl || !principal) return false;
    if (auth->impl->mode != TRIPI_AUTH_MODE_SCOPED) return false;
    if (!auth->impl->admin_enabled) return false;
    if (!principal->authenticated) return false;
    return ((principal->scopes & TRIPI_AUTH_SCOPE_ADMIN) != 0u);
}

/* ============================================================================
 * R2 Partitioned Recall & Tool-Archive Isolation Policy
 * ============================================================================ */

bool tripi_auth_recall_allowed(const TriPiAuth *auth, int *out_http_status,
                               char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!auth || !auth->impl) {
        if (out_http_status) *out_http_status = 500;
        auth_set_err(err_buf, err_cap, "authentication subsystem not initialized");
        return false;
    }
    if (auth->impl->mode == TRIPI_AUTH_MODE_SCOPED) {
        if (out_http_status) *out_http_status = 403;
        auth_set_err(err_buf, err_cap,
                     "unscoped shared recall is disabled in scoped mode; use R2 tenant/conversation partitioned recall");
        return false;
    }
    if (out_http_status) *out_http_status = 200;
    return true;
}

bool tripi_auth_recall_allowed_for_principal(const TriPiAuth *auth,
                                             const TriPiAuthPrincipal *principal,
                                             TriPiAuthRecallOp op,
                                             int *out_http_status,
                                             char *err_buf,
                                             size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_http_status) *out_http_status = 200;
    if (!auth || !auth->impl) {
        if (out_http_status) *out_http_status = 500;
        auth_set_err(err_buf, err_cap, "authentication subsystem not initialized");
        return false;
    }

    const struct TriPiAuthImpl *impl = auth->impl;
    if (impl->mode == TRIPI_AUTH_MODE_SCOPED) {
        if (!principal || !principal->authenticated) {
            if (out_http_status) *out_http_status = 401;
            auth_set_err(err_buf, err_cap, "authentication required for scoped recall");
            return false;
        }
        if (op == TRIPI_AUTH_RECALL_OP_REINDEX) {
            if ((principal->scopes & TRIPI_AUTH_SCOPE_ADMIN) == 0u) {
                if (out_http_status) *out_http_status = 403;
                auth_set_err(err_buf, err_cap, "missing required scope: admin (required for recall reindex)");
                return false;
            }
            if (!impl->admin_enabled) {
                if (out_http_status) *out_http_status = 503;
                auth_set_err(err_buf, err_cap, "administration endpoints are disabled by configuration");
                return false;
            }
            return true;
        }
        if ((principal->scopes & TRIPI_AUTH_SCOPE_INFERENCE) == 0u) {
            if (out_http_status) *out_http_status = 403;
            auth_set_err(err_buf, err_cap, "missing required scope: inference (required for partitioned recall)");
            return false;
        }
        if (!tripi_auth_tenant_id_valid(principal->tenant_id, strlen(principal->tenant_id))) {
            if (out_http_status) *out_http_status = 403;
            auth_set_err(err_buf, err_cap, "authenticated principal lacks a valid tenant_id");
            return false;
        }
        return true;
    }

    if (impl->mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        if (!principal || !principal->authenticated) {
            if (out_http_status) *out_http_status = 401;
            auth_set_err(err_buf, err_cap, "valid legacy API key required for recall");
            return false;
        }
        if (op == TRIPI_AUTH_RECALL_OP_REINDEX) {
            if (out_http_status) *out_http_status = 403;
            auth_set_err(err_buf, err_cap,
                         "legacy --api-key cannot access /v1/recall/reindex; explicit admin scope required");
            return false;
        }
        return true;
    }

    if (op == TRIPI_AUTH_RECALL_OP_REINDEX) {
        if (out_http_status) *out_http_status = 503;
        auth_set_err(err_buf, err_cap,
                     "administration endpoints (/v1/recall/reindex) are disabled; configure --auth-config with admin scope");
        return false;
    }

    return true;
}

int tripi_auth_resolve_recall_scope(const TriPiAuth *auth,
                                    const TriPiAuthPrincipal *principal,
                                    const TriPiHttpReq *req_opt,
                                    TriPiAuthRecallOp op,
                                    const char *body_tenant_opt,
                                    size_t body_tenant_len,
                                    const char *conv_id_opt,
                                    size_t conv_id_len,
                                    const char *requested_scope_opt,
                                    bool allow_repo_opt,
                                    TriPiAuthRecallScopePolicy *out_policy,
                                    int *out_http_status,
                                    char *err_buf,
                                    size_t err_cap) {
    enum { REQ_SCOPE_AUTO = 0, REQ_SCOPE_REPO = 1, REQ_SCOPE_TENANT = 2, REQ_SCOPE_CONV = 3 };

    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_http_status) *out_http_status = 500;
    if (out_policy) memset(out_policy, 0, sizeof(*out_policy));

    if (!auth || !auth->impl || !out_policy) {
        auth_set_err(err_buf, err_cap, "invalid arguments to tripi_auth_resolve_recall_scope");
        return -1;
    }

    /* 1. Validate optional requested_scope string strictly (fail closed on unknown values) */
    int req_scope = REQ_SCOPE_AUTO;
    if (requested_scope_opt && requested_scope_opt[0] != '\0') {
        if (strcmp(requested_scope_opt, "auto") == 0) {
            req_scope = REQ_SCOPE_AUTO;
        } else if (strcmp(requested_scope_opt, "repo") == 0) {
            req_scope = REQ_SCOPE_REPO;
        } else if (strcmp(requested_scope_opt, "tenant") == 0) {
            req_scope = REQ_SCOPE_TENANT;
        } else if (strcmp(requested_scope_opt, "conversation") == 0) {
            req_scope = REQ_SCOPE_CONV;
        } else {
            if (out_http_status) *out_http_status = 400;
            auth_set_err(err_buf, err_cap,
                         "invalid recall scope '%s' (expected auto, repo, tenant, or conversation)",
                         requested_scope_opt);
            return -1;
        }
    }

    /* 2. Validate optional conversation_id strictly (never fall back on invalid/NUL conv_id) */
    bool has_conv = (conv_id_len > 0u);
    if (has_conv) {
        if (!conv_id_opt || memchr(conv_id_opt, '\0', conv_id_len) != NULL ||
            !tripi_auth_conv_id_valid(conv_id_opt, conv_id_len)) {
            if (out_http_status) *out_http_status = 400;
            auth_set_err(err_buf, err_cap, "invalid conversation_id for recall scope");
            return -1;
        }
    }

    /* 3. Principal & scope gate */
    int p_st = 200;
    if (!tripi_auth_recall_allowed_for_principal(auth, principal, op, &p_st, err_buf, err_cap)) {
        if (out_http_status) *out_http_status = p_st;
        return -1;
    }

    const struct TriPiAuthImpl *impl = auth->impl;
    bool has_hdr_ten  = (req_opt && (req_opt->has_tenant_hdr || req_opt->tenant_hdr[0] != '\0' ||
                                     req_opt->tenant_hdr_truncated));
    bool has_body_ten = (body_tenant_opt != NULL && body_tenant_len > 0u);
    bool has_explicit_ten = (has_hdr_ten || has_body_ten);
    bool is_write = (op == TRIPI_AUTH_RECALL_OP_INGEST ||
                     op == TRIPI_AUTH_RECALL_OP_COMPRESS ||
                     op == TRIPI_AUTH_RECALL_OP_DELETE);

    /* Reject explicit empty X-Tenant-Id header across ALL modes (never fall back to global repo) */
    if (req_opt && req_opt->has_tenant_hdr && req_opt->tenant_hdr[0] == '\0' &&
        !req_opt->tenant_hdr_truncated) {
        if (out_http_status) *out_http_status = 400;
        auth_set_err(err_buf, err_cap, "empty tenant header is invalid for scoped recall");
        return -1;
    }

    /* 4. REINDEX: strictly trusted REPO partition only (never private partitions) */
    if (op == TRIPI_AUTH_RECALL_OP_REINDEX) {
        if (req_scope == REQ_SCOPE_TENANT || req_scope == REQ_SCOPE_CONV || has_conv) {
            if (out_http_status) *out_http_status = 403;
            auth_set_err(err_buf, err_cap,
                         "recall reindex is restricted to trusted repository scope");
            return -1;
        }
        out_policy->partition       = TRIPI_AUTH_RECALL_PART_REPO;
        out_policy->is_private      = false;
        out_policy->allow_repo_read = false;
        if (out_http_status) *out_http_status = 200;
        return 0;
    }

    /* 5. Mode-specific fail-closed partition resolution */
    if (impl->mode == TRIPI_AUTH_MODE_SCOPED) {
        char eff_ten[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
        int  tst = 200;
        if (tripi_auth_resolve_tenant(auth, principal, req_opt,
                                      body_tenant_opt, body_tenant_len,
                                      eff_ten, sizeof(eff_ten), &tst, err_buf, err_cap) != 0) {
            if (out_http_status) *out_http_status = tst;
            return -1;
        }
        if (req_scope == REQ_SCOPE_REPO) {
            if (op != TRIPI_AUTH_RECALL_OP_QUERY) {
                if (out_http_status) *out_http_status = 403;
                auth_set_err(err_buf, err_cap,
                             "scoped principals cannot target global repo scope for write/range/delete recall");
                return -1;
            }
            if (has_conv) {
                if (out_http_status) *out_http_status = 400;
                auth_set_err(err_buf, err_cap,
                             "cannot combine scope='repo' with conversation_id");
                return -1;
            }
            out_policy->partition       = TRIPI_AUTH_RECALL_PART_REPO;
            out_policy->is_private      = false;
            out_policy->allow_repo_read = true;
            if (out_http_status) *out_http_status = 200;
            return 0;
        }
        if (has_conv || req_scope == REQ_SCOPE_CONV) {
            if (!has_conv) {
                if (out_http_status) *out_http_status = 400;
                auth_set_err(err_buf, err_cap,
                             "conversation_id is required when scope='conversation'");
                return -1;
            }
            out_policy->partition = TRIPI_AUTH_RECALL_PART_CONVERSATION;
            snprintf(out_policy->tenant_id, sizeof(out_policy->tenant_id), "%s", eff_ten);
            memcpy(out_policy->conv_id, conv_id_opt, conv_id_len);
            out_policy->conv_id[conv_id_len] = '\0';
            out_policy->is_private      = true;
            out_policy->allow_repo_read = (!is_write && op == TRIPI_AUTH_RECALL_OP_QUERY)
                                        ? allow_repo_opt : false;
            if (out_http_status) *out_http_status = 200;
            return 0;
        }
        out_policy->partition = TRIPI_AUTH_RECALL_PART_TENANT;
        snprintf(out_policy->tenant_id, sizeof(out_policy->tenant_id), "%s", eff_ten);
        out_policy->is_private      = true;
        out_policy->allow_repo_read = (!is_write && op == TRIPI_AUTH_RECALL_OP_QUERY)
                                    ? allow_repo_opt : false;
        if (out_http_status) *out_http_status = 200;
        return 0;
    }

    if (impl->mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        char eff_ten[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
        int  tst = 200;
        if (tripi_auth_resolve_tenant(auth, principal, req_opt,
                                      body_tenant_opt, body_tenant_len,
                                      eff_ten, sizeof(eff_ten), &tst, err_buf, err_cap) != 0) {
            if (out_http_status) *out_http_status = tst;
            return -1;
        }
        if (req_scope == REQ_SCOPE_REPO) {
            if (is_write || has_explicit_ten || has_conv) {
                if (out_http_status) *out_http_status = is_write ? 403 : 400;
                auth_set_err(err_buf, err_cap,
                             "scoped or authenticated legacy-key recall ingests cannot target global repo");
                return -1;
            }
            if (op == TRIPI_AUTH_RECALL_OP_RANGE) {
                if (out_http_status) *out_http_status = 403;
                auth_set_err(err_buf, err_cap,
                             "tool archive range cannot target global repo in legacy-key mode");
                return -1;
            }
            out_policy->partition       = TRIPI_AUTH_RECALL_PART_REPO;
            out_policy->is_private      = false;
            out_policy->allow_repo_read = true;
            if (out_http_status) *out_http_status = 200;
            return 0;
        }
        if (has_conv || req_scope == REQ_SCOPE_CONV) {
            if (!has_conv) {
                if (out_http_status) *out_http_status = 400;
                auth_set_err(err_buf, err_cap,
                             "conversation_id is required when scope='conversation'");
                return -1;
            }
            out_policy->partition = TRIPI_AUTH_RECALL_PART_CONVERSATION;
            snprintf(out_policy->tenant_id, sizeof(out_policy->tenant_id), "%s", eff_ten);
            memcpy(out_policy->conv_id, conv_id_opt, conv_id_len);
            out_policy->conv_id[conv_id_len] = '\0';
            out_policy->is_private      = true;
            out_policy->allow_repo_read = (!is_write && op == TRIPI_AUTH_RECALL_OP_QUERY)
                                        ? allow_repo_opt : false;
            if (out_http_status) *out_http_status = 200;
            return 0;
        }
        /* All LEGACY_KEY ingests, tool-archive ops, deletes, and default queries stay strictly
         * partitioned inside the derived tenant namespace (never leaking into global repo). */
        out_policy->partition = TRIPI_AUTH_RECALL_PART_TENANT;
        snprintf(out_policy->tenant_id, sizeof(out_policy->tenant_id), "%s", eff_ten);
        out_policy->is_private      = true;
        out_policy->allow_repo_read = (!is_write && op == TRIPI_AUTH_RECALL_OP_QUERY)
                                    ? allow_repo_opt : false;
        if (out_http_status) *out_http_status = 200;
        return 0;
    }

    /* TRIPI_AUTH_MODE_NONE:
     * ANY explicit tenant_id, conversation_id, or "tenant"/"conversation" scope MUST resolve
     * to a private partition (or fail closed with 400) and NEVER fall back to global repo! */
    bool scoped_req = (has_explicit_ten || has_conv ||
                       req_scope == REQ_SCOPE_TENANT || req_scope == REQ_SCOPE_CONV);
    if (scoped_req) {
        if (req_scope == REQ_SCOPE_REPO) {
            if (out_http_status) *out_http_status = 400;
            auth_set_err(err_buf, err_cap,
                         "conflicting scope='repo' with explicit tenant or conversation selector");
            return -1;
        }
        if (req_scope == REQ_SCOPE_TENANT && !has_explicit_ten) {
            if (out_http_status) *out_http_status = 400;
            auth_set_err(err_buf, err_cap,
                         "tenant_id is required when scope='tenant' in no-auth mode");
            return -1;
        }
        char eff_ten[TRIPI_AUTH_TENANT_MAX_LEN + 1u];
        int  tst = 200;
        if (tripi_auth_resolve_tenant(auth, principal, req_opt,
                                      body_tenant_opt, body_tenant_len,
                                      eff_ten, sizeof(eff_ten), &tst, err_buf, err_cap) != 0) {
            if (out_http_status) *out_http_status = tst;
            return -1;
        }
        if (has_conv || req_scope == REQ_SCOPE_CONV) {
            if (!has_conv) {
                if (out_http_status) *out_http_status = 400;
                auth_set_err(err_buf, err_cap,
                             "conversation_id is required when scope='conversation'");
                return -1;
            }
            out_policy->partition = TRIPI_AUTH_RECALL_PART_CONVERSATION;
            snprintf(out_policy->tenant_id, sizeof(out_policy->tenant_id), "%s", eff_ten);
            memcpy(out_policy->conv_id, conv_id_opt, conv_id_len);
            out_policy->conv_id[conv_id_len] = '\0';
            out_policy->is_private      = true;
            out_policy->allow_repo_read = (!is_write && op == TRIPI_AUTH_RECALL_OP_QUERY)
                                        ? allow_repo_opt : false;
            if (out_http_status) *out_http_status = 200;
            return 0;
        }
        out_policy->partition = TRIPI_AUTH_RECALL_PART_TENANT;
        snprintf(out_policy->tenant_id, sizeof(out_policy->tenant_id), "%s", eff_ten);
        out_policy->is_private      = true;
        out_policy->allow_repo_read = (!is_write && op == TRIPI_AUTH_RECALL_OP_QUERY)
                                    ? allow_repo_opt : false;
        if (out_http_status) *out_http_status = 200;
        return 0;
    }

    /* Truly unscoped local NONE-mode request */
    if (op == TRIPI_AUTH_RECALL_OP_DELETE) {
        if (out_http_status) *out_http_status = 403;
        auth_set_err(err_buf, err_cap,
                     "cannot delete global repository scope; supply a private tenant or conversation scope");
        return -1;
    }
    out_policy->partition       = TRIPI_AUTH_RECALL_PART_REPO;
    out_policy->is_private      = false;
    out_policy->allow_repo_read = (op == TRIPI_AUTH_RECALL_OP_QUERY);
    if (out_http_status) *out_http_status = 200;
    return 0;
}

int tripi_auth_check_recall_request(const TriPiAuth *auth,
                                    const TriPiAuthPrincipal *principal,
                                    bool explicit_recall_requested,
                                    bool auto_recall_enabled,
                                    bool *out_should_inject,
                                    int *out_http_status,
                                    char *err_buf,
                                    size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_should_inject) *out_should_inject = false;
    if (out_http_status) *out_http_status = 200;

    if (!auth || !auth->impl) {
        if (out_http_status) *out_http_status = 500;
        auth_set_err(err_buf, err_cap, "authentication subsystem not initialized");
        return -1;
    }

    if (auth->impl->mode == TRIPI_AUTH_MODE_SCOPED) {
        bool valid_scoped = (principal != NULL &&
                             principal->authenticated &&
                             (principal->scopes & TRIPI_AUTH_SCOPE_INFERENCE) != 0u &&
                             tripi_auth_tenant_id_valid(principal->tenant_id,
                                                        strlen(principal->tenant_id)));
        if (!valid_scoped) {
            if (out_should_inject) *out_should_inject = false;
            if (explicit_recall_requested) {
                if (out_http_status) *out_http_status = 403;
                auth_set_err(err_buf, err_cap,
                             "scoped recall requires an authenticated principal with inference scope and valid tenant_id");
                return -1;
            }
            return 0;
        }
        if (out_should_inject) {
            *out_should_inject = explicit_recall_requested || auto_recall_enabled;
        }
        return 0;
    }

    if (out_should_inject) {
        *out_should_inject = explicit_recall_requested || auto_recall_enabled;
    }
    return 0;
}

int tripi_auth_validate_startup_recall_config(const TriPiAuth *auth,
                                              bool recall_dir_set,
                                              bool index_dir_set,
                                              bool recall_auto,
                                              bool strict_reject,
                                              bool *out_effective_recall_auto,
                                              char *diag_buf,
                                              size_t diag_cap) {
    if (diag_buf && diag_cap > 0u) diag_buf[0] = '\0';
    if (out_effective_recall_auto) *out_effective_recall_auto = false;
    if (!auth || !auth->impl) {
        auth_set_err(diag_buf, diag_cap, "authentication subsystem not initialized");
        return -1;
    }

    if (auth->impl->mode != TRIPI_AUTH_MODE_SCOPED) {
        if (out_effective_recall_auto) *out_effective_recall_auto = recall_auto;
        return 0;
    }

    /* Scoped mode: global auto-recall is incompatible until R2 tenant isolation lands */
    if (out_effective_recall_auto) *out_effective_recall_auto = false;
    if (recall_auto) {
        if (strict_reject) {
            auth_set_err(diag_buf, diag_cap,
                         "--recall-auto is incompatible with --auth-config scoped mode until R2 tenant isolation lands; remove --recall-auto or disable scoped mode");
            return -1;
        }
        auth_set_err(diag_buf, diag_cap,
                     "WARNING: disabling --recall-auto in --auth-config scoped mode until R2 tenant isolation lands (shared recall & tool archives return 403)");
        return 1;
    }
    if (recall_dir_set || index_dir_set) {
        auth_set_err(diag_buf, diag_cap,
                     "NOTE: --auth-config scoped mode blocks /v1/recall/*, tool archives, and MCP recall calls with 403 until R2 tenant isolation lands");
        return 1;
    }
    return 0;
}

/* ============================================================================
 * Shared Per-Tenant Quotas & Owned Lease Handle
 * ============================================================================ */

void tripi_auth_quota_lease_init(TriPiAuthQuotaLease *lease) {
    if (!lease) return;
    memset(lease, 0, sizeof(*lease));
}

bool tripi_auth_quota_lease_is_active(const TriPiAuthQuotaLease *lease) {
    if (!lease) return false;
    uint32_t st = __atomic_load_n(&lease->state, __ATOMIC_ACQUIRE);
    return ((st & (LEASE_FLAG_ACQUIRED | LEASE_FLAG_RELEASED)) == LEASE_FLAG_ACQUIRED);
}

static int64_t sliding_tick_for_time(double now) {
    if (!isfinite(now) || now <= 0.0) return 0;
    double scaled = floor((now + 1e-9) / TRIPI_AUTH_SLIDING_TICK_SEC);
    if (scaled >= (double)(INT64_MAX / 2)) return INT64_MAX / 2;
    return (int64_t)scaled;
}

static size_t sliding_slot_index(int64_t tick) {
    int64_t m = tick % (int64_t)TRIPI_AUTH_SLIDING_SLOTS;
    if (m < 0) m += (int64_t)TRIPI_AUTH_SLIDING_SLOTS;
    return (size_t)m;
}

static void refresh_window_locked(AuthTenantBucket *tb, double now) {
    int64_t now_tick = sliding_tick_for_time(now);
    if (!tb->window_initialized || now_tick < tb->cur_tick) {
        if (tb->ring) {
            memset(tb->ring, 0, TRIPI_AUTH_SLIDING_SLOTS * sizeof(AuthWindowSlot));
        }
        tb->cur_tick           = now_tick;
        tb->window_start_sec   = now;
        tb->window_epoch++;
        tb->requests_in_window = 0u;
        tb->tokens_in_window   = 0u;
        tb->window_initialized = true;
        return;
    }

    int64_t delta = now_tick - tb->cur_tick;
    if (delta == 0) return;

    if (delta >= (int64_t)TRIPI_AUTH_SLIDING_SLOTS) {
        if (tb->ring) {
            memset(tb->ring, 0, TRIPI_AUTH_SLIDING_SLOTS * sizeof(AuthWindowSlot));
        }
        tb->requests_in_window = 0u;
        tb->tokens_in_window   = 0u;
    } else if (tb->ring) {
        for (int64_t step = 1; step <= delta; step++) {
            size_t idx = sliding_slot_index(tb->cur_tick + step);
            uint64_t old_r = tb->ring[idx].requests;
            uint64_t old_t = tb->ring[idx].tokens;
            tb->requests_in_window = (tb->requests_in_window >= old_r)
                                   ? (tb->requests_in_window - old_r) : 0u;
            tb->tokens_in_window   = (tb->tokens_in_window >= old_t)
                                   ? (tb->tokens_in_window - old_t) : 0u;
            tb->ring[idx].requests = 0u;
            tb->ring[idx].tokens   = 0u;
        }
    }
    tb->cur_tick         = now_tick;
    tb->window_start_sec = (double)(now_tick - (int64_t)TRIPI_AUTH_SLIDING_SLOTS + 1) * TRIPI_AUTH_SLIDING_TICK_SEC;
    if (tb->window_start_sec < 0.0) tb->window_start_sec = 0.0;
    tb->window_epoch++;
}

static int compute_retry_after_sliding(const AuthTenantBucket *tb, double now,
                                       bool for_rpm, uint64_t needed_tokens) {
    if (!tb || !tb->ring) return 1;
    if (!for_rpm && needed_tokens > tb->limits.tpm) return 60;

    int64_t oldest_tick = tb->cur_tick - (int64_t)TRIPI_AUTH_SLIDING_SLOTS + 1;
    uint64_t freed_reqs = 0u;
    uint64_t freed_toks = 0u;

    for (uint32_t offset = 0u; offset < TRIPI_AUTH_SLIDING_SLOTS; offset++) {
        int64_t t = oldest_tick + (int64_t)offset;
        if (t < 0) continue;
        const AuthWindowSlot *sl = &tb->ring[sliding_slot_index(t)];
        if (sl->requests == 0u && sl->tokens == 0u) continue;
        freed_reqs = sat_add_u64(freed_reqs, sl->requests);
        freed_toks = sat_add_u64(freed_toks, sl->tokens);

        bool enough = false;
        if (for_rpm) {
            uint64_t rem_reqs = (tb->requests_in_window > freed_reqs)
                              ? (tb->requests_in_window - freed_reqs) : 0u;
            enough = (rem_reqs < tb->limits.rpm);
        } else {
            uint64_t rem_toks = (tb->tokens_in_window > freed_toks)
                              ? (tb->tokens_in_window - freed_toks) : 0u;
            enough = (rem_toks <= tb->limits.tpm - needed_tokens);
        }
        if (enough) {
            /* Slot `t` ages out at tick `t + TRIPI_AUTH_SLIDING_SLOTS`. */
            double expire_sec = (double)(t + (int64_t)TRIPI_AUTH_SLIDING_SLOTS) * TRIPI_AUTH_SLIDING_TICK_SEC;
            double rem = expire_sec - now;
            int sec = (rem > 0.0) ? (int)ceil(rem) : 1;
            if (sec < 1)  sec = 1;
            if (sec > 60) sec = 60;
            return sec;
        }
    }
    return 60;
}

static void set_quota_res(TriPiAuthQuotaResult *out, TriPiAuthQuotaStatus status,
                          bool allowed, int http_status, int retry_after_s, const char *msg) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->status        = status;
    out->allowed       = allowed;
    out->http_status   = http_status;
    out->retry_after_s = retry_after_s;
    if (msg) snprintf(out->message, sizeof(out->message), "%s", msg);
}

static TriPiAuthQuotaStatus acquire_bypass_lease(TriPiAuth *auth,
                                                 uint64_t reserved_tokens,
                                                 TriPiAuthQuotaLease *lease,
                                                 TriPiAuthQuotaResult *out_result) {
    uint64_t lid = __atomic_add_fetch(&auth->impl->bypass_lease_seq, 1ULL, __ATOMIC_RELAXED);
    lease->auth              = auth;
    lease->tenant_index      = LEASE_TENANT_BYPASS;
    lease->lease_id          = lid;
    lease->window_epoch      = 0u;
    lease->reserved_tokens   = reserved_tokens;
    lease->reconciled_tokens = 0u;
    __atomic_store_n(&lease->state, LEASE_FLAG_ACQUIRED, __ATOMIC_RELEASE);
    set_quota_res(out_result, TRIPI_AUTH_QUOTA_OK, true, 200, 0, NULL);
    return TRIPI_AUTH_QUOTA_OK;
}

TriPiAuthQuotaStatus tripi_auth_quota_acquire(TriPiAuth *auth,
                                              const TriPiAuthPrincipal *principal,
                                              uint64_t reserved_tokens,
                                              TriPiAuthQuotaLease *lease,
                                              TriPiAuthQuotaResult *out_result) {
    if (!auth || !auth->impl || !principal || !lease) {
        set_quota_res(out_result, TRIPI_AUTH_QUOTA_ERR_INVALID, false, 400, 0,
                      "invalid quota acquire arguments");
        return TRIPI_AUTH_QUOTA_ERR_INVALID;
    }

    /* Prevent clobbering an already-active lease */
    uint32_t cur_st = __atomic_load_n(&lease->state, __ATOMIC_ACQUIRE);
    if ((cur_st & (LEASE_FLAG_ACQUIRED | LEASE_FLAG_RELEASED)) == LEASE_FLAG_ACQUIRED) {
        set_quota_res(out_result, TRIPI_AUTH_QUOTA_ERR_INVALID, false, 500, 0,
                      "quota lease handle is already active");
        return TRIPI_AUTH_QUOTA_ERR_INVALID;
    }

    struct TriPiAuthImpl *impl = auth->impl;

    /* Legacy modes have no per-tenant quota limits; still issue an exact-once bypass lease */
    if (impl->mode != TRIPI_AUTH_MODE_SCOPED) {
        return acquire_bypass_lease(auth, reserved_tokens, lease, out_result);
    }

    if (!principal->authenticated || principal->tenant_index >= impl->n_tenants) {
        set_quota_res(out_result, TRIPI_AUTH_QUOTA_ERR_INVALID, false, 401, 0,
                      "unauthenticated or unknown tenant principal");
        return TRIPI_AUTH_QUOTA_ERR_INVALID;
    }

    AuthTenantBucket *tb = &impl->tenants[principal->tenant_index];
    pthread_mutex_lock(&tb->mu);

    double now = auth_now_sec(impl);
    refresh_window_locked(tb, now);

    /* 1. Concurrency check */
    if (tb->in_flight >= tb->limits.max_concurrent) {
        tb->denied_concurrent++;
        pthread_mutex_unlock(&tb->mu);
        tripi_auth_quota_lease_init(lease);
        set_quota_res(out_result, TRIPI_AUTH_QUOTA_DENY_CONCURRENT, false, 429, 1,
                      "tenant concurrency limit exceeded");
        return TRIPI_AUTH_QUOTA_DENY_CONCURRENT;
    }

    /* 2. RPM check (sliding window) */
    if (tb->requests_in_window >= tb->limits.rpm) {
        int retry_s = compute_retry_after_sliding(tb, now, true, 0u);
        tb->denied_rpm++;
        pthread_mutex_unlock(&tb->mu);
        tripi_auth_quota_lease_init(lease);
        set_quota_res(out_result, TRIPI_AUTH_QUOTA_DENY_RPM, false, 429, retry_s,
                      "tenant requests-per-minute (RPM) limit exceeded");
        return TRIPI_AUTH_QUOTA_DENY_RPM;
    }

    /* 3. Bounded token budget (TPM) check (overflow-safe sliding window) */
    if (reserved_tokens > tb->limits.tpm ||
        tb->tokens_in_window > tb->limits.tpm - reserved_tokens) {
        int retry_s = compute_retry_after_sliding(tb, now, false, reserved_tokens);
        tb->denied_tpm++;
        pthread_mutex_unlock(&tb->mu);
        tripi_auth_quota_lease_init(lease);
        set_quota_res(out_result, TRIPI_AUTH_QUOTA_DENY_TPM, false, 429, retry_s,
                      "tenant token-per-minute (TPM) budget exceeded");
        return TRIPI_AUTH_QUOTA_DENY_TPM;
    }

    /* All three checks passed: commit atomically into current sliding sub-bucket */
    tb->in_flight++;
    tb->requests_in_window++;
    tb->tokens_in_window += reserved_tokens;
    if (tb->ring) {
        size_t sidx = sliding_slot_index(tb->cur_tick);
        tb->ring[sidx].requests++;
        tb->ring[sidx].tokens = sat_add_u64(tb->ring[sidx].tokens, reserved_tokens);
    }
    tb->total_acquires++;
    uint64_t lid        = ++tb->next_lease_id;
    uint64_t lease_tick = (uint64_t)(tb->cur_tick >= 0 ? tb->cur_tick : 0);

    pthread_mutex_unlock(&tb->mu);

    lease->auth              = auth;
    lease->tenant_index      = principal->tenant_index;
    lease->lease_id          = lid;
    lease->window_epoch      = lease_tick;
    lease->reserved_tokens   = reserved_tokens;
    lease->reconciled_tokens = 0u;
    __atomic_store_n(&lease->state, LEASE_FLAG_ACQUIRED, __ATOMIC_RELEASE);

    set_quota_res(out_result, TRIPI_AUTH_QUOTA_OK, true, 200, 0, NULL);
    return TRIPI_AUTH_QUOTA_OK;
}

TriPiAuthQuotaStatus tripi_auth_quota_acquire_for_route(TriPiAuth *auth,
                                                        TriPiAuthRouteClass route_class,
                                                        const TriPiAuthPrincipal *principal,
                                                        uint64_t reserved_tokens,
                                                        TriPiAuthQuotaLease *lease,
                                                        TriPiAuthQuotaResult *out_result) {
    if (!auth || !auth->impl || !lease) {
        set_quota_res(out_result, TRIPI_AUTH_QUOTA_ERR_INVALID, false, 400, 0,
                      "invalid quota acquire arguments");
        return TRIPI_AUTH_QUOTA_ERR_INVALID;
    }
    /* Keep control, health, readiness, metrics, and admin usable even under saturation */
    if (!tripi_auth_route_requires_quota(route_class)) {
        uint32_t cur_st = __atomic_load_n(&lease->state, __ATOMIC_ACQUIRE);
        if ((cur_st & (LEASE_FLAG_ACQUIRED | LEASE_FLAG_RELEASED)) == LEASE_FLAG_ACQUIRED) {
            set_quota_res(out_result, TRIPI_AUTH_QUOTA_ERR_INVALID, false, 500, 0,
                          "quota lease handle is already active");
            return TRIPI_AUTH_QUOTA_ERR_INVALID;
        }
        return acquire_bypass_lease(auth, 0u, lease, out_result);
    }
    return tripi_auth_quota_acquire(auth, principal, reserved_tokens, lease, out_result);
}

TriPiAuthQuotaStatus tripi_auth_quota_acquire_for_tenant(TriPiAuth *auth,
                                                         const char *tenant_id,
                                                         uint64_t reserved_tokens,
                                                         TriPiAuthQuotaLease *lease,
                                                         TriPiAuthQuotaResult *out_result) {
    if (!auth || !auth->impl || !lease) {
        set_quota_res(out_result, TRIPI_AUTH_QUOTA_ERR_INVALID, false, 400, 0,
                      "invalid quota acquire arguments");
        return TRIPI_AUTH_QUOTA_ERR_INVALID;
    }
    struct TriPiAuthImpl *impl = auth->impl;
    if (impl->mode != TRIPI_AUTH_MODE_SCOPED) {
        uint32_t cur_st = __atomic_load_n(&lease->state, __ATOMIC_ACQUIRE);
        if ((cur_st & (LEASE_FLAG_ACQUIRED | LEASE_FLAG_RELEASED)) == LEASE_FLAG_ACQUIRED) {
            set_quota_res(out_result, TRIPI_AUTH_QUOTA_ERR_INVALID, false, 500, 0,
                          "quota lease handle is already active");
            return TRIPI_AUTH_QUOTA_ERR_INVALID;
        }
        return acquire_bypass_lease(auth, reserved_tokens, lease, out_result);
    }
    if (!tenant_id || !tenant_id[0]) {
        set_quota_res(out_result, TRIPI_AUTH_QUOTA_ERR_INVALID, false, 401, 0,
                      "missing tenant_id for scoped quota acquire");
        return TRIPI_AUTH_QUOTA_ERR_INVALID;
    }
    for (uint32_t i = 0u; i < impl->n_tenants; i++) {
        if (strcmp(impl->tenants[i].tenant_id, tenant_id) == 0) {
            TriPiAuthPrincipal synth;
            memset(&synth, 0, sizeof(synth));
            synth.mode          = TRIPI_AUTH_MODE_SCOPED;
            synth.authenticated = true;
            synth.key_index     = UINT32_MAX;
            synth.tenant_index  = i;
            synth.scopes        = TRIPI_AUTH_SCOPE_INFERENCE;
            snprintf(synth.tenant_id, sizeof(synth.tenant_id), "%s", tenant_id);
            return tripi_auth_quota_acquire(auth, &synth, reserved_tokens, lease, out_result);
        }
    }
    set_quota_res(out_result, TRIPI_AUTH_QUOTA_ERR_INVALID, false, 401, 0,
                  "unknown tenant_id for scoped quota acquire");
    return TRIPI_AUTH_QUOTA_ERR_INVALID;
}

TriPiAuthLeaseStatus tripi_auth_quota_reconcile(TriPiAuthQuotaLease *lease,
                                                uint64_t actual_prompt_tokens,
                                                uint64_t actual_generated_tokens) {
    if (!lease) return TRIPI_AUTH_LEASE_ERR_INVALID;

    uint32_t old = __atomic_load_n(&lease->state, __ATOMIC_ACQUIRE);
    for (;;) {
        if ((old & LEASE_FLAG_ACQUIRED) == 0u) {
            return TRIPI_AUTH_LEASE_ERR_NOT_ACQUIRED;
        }
        if ((old & LEASE_FLAG_RELEASED) != 0u) {
            return TRIPI_AUTH_LEASE_ERR_ALREADY_RELEASED;
        }
        if ((old & LEASE_FLAG_RECONCILED) != 0u) {
            return TRIPI_AUTH_LEASE_ERR_ALREADY_RECONCILED;
        }
        uint32_t desired = old | LEASE_FLAG_RECONCILED;
        if (__atomic_compare_exchange_n(&lease->state, &old, desired,
                                        false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            break;
        }
    }

    uint64_t actual = sat_add_u64(actual_prompt_tokens, actual_generated_tokens);
    lease->reconciled_tokens = actual;

    if (!lease->auth || !lease->auth->impl || lease->tenant_index == LEASE_TENANT_BYPASS) {
        return TRIPI_AUTH_LEASE_OK;
    }

    struct TriPiAuthImpl *impl = lease->auth->impl;
    if (lease->tenant_index >= impl->n_tenants) {
        return TRIPI_AUTH_LEASE_ERR_INVALID;
    }

    AuthTenantBucket *tb = &impl->tenants[lease->tenant_index];
    pthread_mutex_lock(&tb->mu);

    double now = auth_now_sec(impl);
    refresh_window_locked(tb, now);

    uint64_t reserved = lease->reserved_tokens;
    int64_t  ltick    = (int64_t)lease->window_epoch;
    bool     in_win   = (tb->cur_tick >= ltick &&
                         (tb->cur_tick - ltick) < (int64_t)TRIPI_AUTH_SLIDING_SLOTS);
    if (in_win && tb->ring) {
        size_t sidx = sliding_slot_index(ltick);
        if (actual <= reserved) {
            uint64_t refund = reserved - actual;
            if (refund > tb->ring[sidx].tokens) refund = tb->ring[sidx].tokens;
            tb->ring[sidx].tokens -= refund;
            tb->tokens_in_window   = (tb->tokens_in_window >= refund)
                                   ? (tb->tokens_in_window - refund) : 0u;
        } else {
            uint64_t extra = actual - reserved;
            tb->ring[sidx].tokens = sat_add_u64(tb->ring[sidx].tokens, extra);
            tb->tokens_in_window  = sat_add_u64(tb->tokens_in_window, extra);
        }
    } else {
        /* Lease's acquisition sub-bucket has aged out of the 60s sliding window:
         * Never subtract old reservation from active window; charge only unreserved overrun. */
        if (actual > reserved) {
            uint64_t extra = actual - reserved;
            if (tb->ring) {
                size_t cidx = sliding_slot_index(tb->cur_tick);
                tb->ring[cidx].tokens = sat_add_u64(tb->ring[cidx].tokens, extra);
            }
            tb->tokens_in_window = sat_add_u64(tb->tokens_in_window, extra);
        }
    }
    tb->total_reconciles++;
    tb->total_tokens_reconciled = sat_add_u64(tb->total_tokens_reconciled, actual);

    pthread_mutex_unlock(&tb->mu);
    return TRIPI_AUTH_LEASE_OK;
}

TriPiAuthLeaseStatus tripi_auth_quota_release(TriPiAuthQuotaLease *lease) {
    if (!lease) return TRIPI_AUTH_LEASE_ERR_INVALID;

    uint32_t old = __atomic_load_n(&lease->state, __ATOMIC_ACQUIRE);
    for (;;) {
        if ((old & LEASE_FLAG_ACQUIRED) == 0u) {
            return TRIPI_AUTH_LEASE_ERR_NOT_ACQUIRED;
        }
        if ((old & LEASE_FLAG_RELEASED) != 0u) {
            return TRIPI_AUTH_LEASE_ERR_ALREADY_RELEASED;
        }
        uint32_t desired = old | LEASE_FLAG_RELEASED;
        if (__atomic_compare_exchange_n(&lease->state, &old, desired,
                                        false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            break;
        }
    }

    if (!lease->auth || !lease->auth->impl || lease->tenant_index == LEASE_TENANT_BYPASS) {
        return TRIPI_AUTH_LEASE_OK;
    }

    struct TriPiAuthImpl *impl = lease->auth->impl;
    if (lease->tenant_index >= impl->n_tenants) {
        return TRIPI_AUTH_LEASE_ERR_INVALID;
    }

    AuthTenantBucket *tb = &impl->tenants[lease->tenant_index];
    pthread_mutex_lock(&tb->mu);
    if (tb->in_flight > 0u) {
        tb->in_flight--;
    }
    tb->total_releases++;
    pthread_mutex_unlock(&tb->mu);
    return TRIPI_AUTH_LEASE_OK;
}

void tripi_auth_quota_lease_cleanup_cb(void *ctx) {
    if (!ctx) return;
    (void)tripi_auth_quota_release((TriPiAuthQuotaLease *)ctx);
}

void tripi_auth_quota_lease_cleanup_free_cb(void *ctx) {
    if (!ctx) return;
    TriPiAuthQuotaLease *lease = (TriPiAuthQuotaLease *)ctx;
    (void)tripi_auth_quota_release(lease);
    free(lease);
}

int tripi_auth_tenant_quota_snapshot(const TriPiAuth *auth, const char *tenant_id,
                                     TriPiAuthQuotaSnapshot *out) {
    if (!auth || !auth->impl || !tenant_id || !tenant_id[0] || !out) return -1;
    struct TriPiAuthImpl *impl = auth->impl;

    for (size_t i = 0; i < impl->n_tenants; i++) {
        AuthTenantBucket *tb = &impl->tenants[i];
        if (strcmp(tb->tenant_id, tenant_id) == 0) {
            memset(out, 0, sizeof(*out));
            pthread_mutex_lock(&tb->mu);
            if (tb->window_initialized) {
                refresh_window_locked(tb, auth_now_sec(impl));
            }
            snprintf(out->tenant_id, sizeof(out->tenant_id), "%s", tb->tenant_id);
            out->limits                  = tb->limits;
            out->in_flight               = tb->in_flight;
            out->requests_in_window      = tb->requests_in_window;
            out->tokens_in_window        = tb->tokens_in_window;
            out->window_epoch            = tb->window_epoch;
            out->window_start_sec        = tb->window_start_sec;
            out->total_acquires          = tb->total_acquires;
            out->total_releases          = tb->total_releases;
            out->total_reconciles        = tb->total_reconciles;
            out->total_tokens_reconciled = tb->total_tokens_reconciled;
            out->denied_concurrent       = tb->denied_concurrent;
            out->denied_rpm              = tb->denied_rpm;
            out->denied_tpm              = tb->denied_tpm;
            pthread_mutex_unlock(&tb->mu);
            return 0;
        }
    }
    return -1;
}
