/*
 * tripi_media_fetch.c - Optional Server-Side Guarded Remote Media Fetch Service
 *                       (Phase 10 Task D6).
 *
 * Pure C11, server-only, ZERO abort()/exit(), strictly OFF by default.
 */
#define _GNU_SOURCE

#include "tripi_media_fetch.h"
#include "tripi_time.h"
#include "tripi_tls.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* ============================================================================
 * Internal Helpers & Types
 * ============================================================================ */

#define MFETCH_HDR_BUF_MAX 32768u

/* Weak linkage for tripi_tls so tripi_media_fetch.o links cleanly into BOTH
 * tripi-server (where tripi_tls.o provides strong hardened OpenSSL client symbols)
 * AND standalone host unit suites that omit csrc/tripi_tls.c. */
#if defined(__GNUC__)
extern __typeof__(tripi_tls_client_config_default) tripi_tls_client_config_default __attribute__((weak));
extern __typeof__(tripi_tls_client_connect)        tripi_tls_client_connect        __attribute__((weak));
extern __typeof__(tripi_tls_error_str)             tripi_tls_error_str             __attribute__((weak));
extern __typeof__(tripi_tls_conn_destroy)          tripi_tls_conn_destroy          __attribute__((weak));
extern __typeof__(tripi_transport_init_tls)        tripi_transport_init_tls        __attribute__((weak));
extern __typeof__(tripi_transport_read)            tripi_transport_read            __attribute__((weak));
extern __typeof__(tripi_transport_write)           tripi_transport_write           __attribute__((weak));
extern __typeof__(tripi_transport_shutdown)        tripi_transport_shutdown        __attribute__((weak));
extern __typeof__(tripi_transport_destroy)         tripi_transport_destroy         __attribute__((weak));
#endif

static bool mf_tripi_tls_linked(void) {
    return (tripi_tls_client_config_default != NULL &&
            tripi_tls_client_connect != NULL &&
            tripi_tls_conn_destroy != NULL &&
            tripi_transport_init_tls != NULL &&
            tripi_transport_read != NULL &&
            tripi_transport_write != NULL &&
            tripi_transport_shutdown != NULL &&
            tripi_transport_destroy != NULL);
}

static void mf_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool mf_ascii_ieq(const char *a, size_t a_len, const char *b) {
    size_t b_len = strlen(b);
    if (a_len != b_len) return false;
    for (size_t i = 0u; i < a_len; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static bool mf_ascii_ieq_cstr(const char *a, const char *b) {
    if (!a || !b) return false;
    return mf_ascii_ieq(a, strlen(a), b);
}

static uint16_t mf_read_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint32_t mf_read_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static uint16_t mf_read_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t mf_read_le24(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}

static uint32_t mf_read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

typedef struct {
    bool     has_scheme;
    char     scheme[16];
    bool     is_wildcard_subdomain; /* e.g. "*.cdn.example.com" -> suffix ".cdn.example.com" */
    char     host_pattern[TRIPI_MFETCH_MAX_HOST_LEN + 1u];
    bool     has_port;
    uint16_t port;
} MFetchOriginRule;

struct TriPiMediaFetcher {
    bool                 enabled;
    MFetchOriginRule     origin_rules[TRIPI_MFETCH_MAX_ORIGINS];
    size_t               n_origin_rules;
    uint16_t             allowed_ports[TRIPI_MFETCH_MAX_PORTS];
    size_t               n_allowed_ports;
    uint32_t             max_redirects;
    uint32_t             timeout_ms;
    size_t               max_bytes;
    uint64_t             max_pixels;
    uint32_t             max_dimension;
    uint32_t             allowed_formats;
    bool                 allow_insecure_http_for_test;
    bool                 allow_network_local_paths;
    char                 local_roots[TRIPI_MFETCH_MAX_LOCAL_ROOTS][PATH_MAX];
    char                 local_roots_lex[TRIPI_MFETCH_MAX_LOCAL_ROOTS][PATH_MAX];
    size_t               n_local_roots;
    char                 ca_bundle_path[512];
    char                 user_agent[128];
    TriPiMediaFetchHooks hooks;
};

static double mf_now_mono(const TriPiMediaFetcher *f) {
    if (f && f->hooks.mono_clock_fn) {
        return f->hooks.mono_clock_fn(f->hooks.ctx);
    }
    return tripi_mono_sec();
}

/* ============================================================================
 * Error Mapping & Defaults
 * ============================================================================ */

int tripi_media_fetch_error_http_status(TriPiMediaFetchError err) {
    switch (err) {
        case TRIPI_MFETCH_OK:                     return 200;
        case TRIPI_MFETCH_ERR_DISABLED:           return 403;
        case TRIPI_MFETCH_ERR_INVALID_CONFIG:     return 500;
        case TRIPI_MFETCH_ERR_INVALID_URL:        return 400;
        case TRIPI_MFETCH_ERR_SCHEME_DENIED:      return 400;
        case TRIPI_MFETCH_ERR_ORIGIN_DENIED:      return 403;
        case TRIPI_MFETCH_ERR_PORT_DENIED:        return 403;
        case TRIPI_MFETCH_ERR_SSRF_BLOCKED:       return 403;
        case TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED:  return 403;
        case TRIPI_MFETCH_ERR_DNS_FAILED:         return 502;
        case TRIPI_MFETCH_ERR_TOO_MANY_REDIRECTS: return 502;
        case TRIPI_MFETCH_ERR_BAD_REDIRECT:       return 502;
        case TRIPI_MFETCH_ERR_TIMEOUT:            return 504;
        case TRIPI_MFETCH_ERR_TOO_LARGE:          return 413;
        case TRIPI_MFETCH_ERR_MIME_DENIED:        return 415;
        case TRIPI_MFETCH_ERR_INVALID_MEDIA:      return 400;
        case TRIPI_MFETCH_ERR_PIXEL_LIMIT:        return 413;
        case TRIPI_MFETCH_ERR_CANCELLED:          return 499;
        case TRIPI_MFETCH_ERR_HTTP_STATUS:        return 502;
        case TRIPI_MFETCH_ERR_TLS_REQUIRED:       return 502;
        case TRIPI_MFETCH_ERR_TRANSPORT:          return 502;
        case TRIPI_MFETCH_ERR_OOM:                return 500;
    }
    return 500;
}

const char *tripi_media_fetch_error_str(TriPiMediaFetchError err) {
    switch (err) {
        case TRIPI_MFETCH_OK:                     return "ok";
        case TRIPI_MFETCH_ERR_DISABLED:           return "remote_media_fetch_disabled";
        case TRIPI_MFETCH_ERR_INVALID_CONFIG:     return "invalid_config";
        case TRIPI_MFETCH_ERR_INVALID_URL:        return "invalid_url";
        case TRIPI_MFETCH_ERR_SCHEME_DENIED:      return "scheme_denied";
        case TRIPI_MFETCH_ERR_ORIGIN_DENIED:      return "origin_denied";
        case TRIPI_MFETCH_ERR_PORT_DENIED:        return "port_denied";
        case TRIPI_MFETCH_ERR_SSRF_BLOCKED:       return "ssrf_blocked";
        case TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED:  return "local_path_denied";
        case TRIPI_MFETCH_ERR_DNS_FAILED:         return "dns_failed";
        case TRIPI_MFETCH_ERR_TOO_MANY_REDIRECTS: return "too_many_redirects";
        case TRIPI_MFETCH_ERR_BAD_REDIRECT:       return "bad_redirect";
        case TRIPI_MFETCH_ERR_TIMEOUT:            return "timeout";
        case TRIPI_MFETCH_ERR_TOO_LARGE:          return "payload_too_large";
        case TRIPI_MFETCH_ERR_MIME_DENIED:        return "mime_denied";
        case TRIPI_MFETCH_ERR_INVALID_MEDIA:      return "invalid_media";
        case TRIPI_MFETCH_ERR_PIXEL_LIMIT:        return "decoded_pixel_limit_exceeded";
        case TRIPI_MFETCH_ERR_CANCELLED:          return "cancelled";
        case TRIPI_MFETCH_ERR_HTTP_STATUS:        return "upstream_http_error";
        case TRIPI_MFETCH_ERR_TLS_REQUIRED:       return "verified_tls_required";
        case TRIPI_MFETCH_ERR_TRANSPORT:          return "transport_error";
        case TRIPI_MFETCH_ERR_OOM:                return "out_of_memory";
    }
    return "unknown";
}

void tripi_media_fetch_config_default(TriPiMediaFetchConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled                      = false; /* Strictly OFF by default! */
    cfg->max_redirects                = TRIPI_MFETCH_DEFAULT_MAX_REDIRECTS;
    cfg->timeout_ms                   = TRIPI_MFETCH_DEFAULT_TIMEOUT_MS;
    cfg->max_bytes                    = TRIPI_MFETCH_DEFAULT_MAX_BYTES;
    cfg->max_pixels                   = TRIPI_MFETCH_DEFAULT_MAX_PIXELS;
    cfg->max_dimension                = TRIPI_MFETCH_DEFAULT_MAX_DIM;
    cfg->allowed_formats              = TRIPI_MEDIA_FMT_DEFAULT;
    cfg->allow_insecure_http_for_test = false;
    cfg->allow_network_local_paths    = false;
    cfg->user_agent                   = "TriPi-MediaFetch/1.0";
}

static bool mf_parse_u64_strict(const char *s, uint64_t *out) {
    if (!s || s[0] == '\0') return false;
    uint64_t v = 0u;
    for (size_t i = 0u; s[i] != '\0'; i++) {
        if (s[i] < '0' || s[i] > '9') return false;
        uint64_t d = (uint64_t)(s[i] - '0');
        if (v > (UINT64_MAX - d) / 10u) return false;
        v = v * 10u + d;
    }
    *out = v;
    return true;
}

void tripi_media_fetch_config_from_env(TriPiMediaFetchConfig *cfg) {
    if (!cfg) return;
    const char *v = NULL;
    uint64_t u = 0u;
    if ((v = getenv("TRIPI_MEDIA_FETCH_ENABLED")) != NULL && v[0] != '\0') {
        cfg->enabled = (strcmp(v, "1") == 0 || mf_ascii_ieq_cstr(v, "true"));
    }
    if ((v = getenv("TRIPI_MEDIA_FETCH_TIMEOUT_MS")) != NULL && mf_parse_u64_strict(v, &u)) {
        if (u >= 100u && u <= TRIPI_MFETCH_MAX_TIMEOUT_MS) cfg->timeout_ms = (uint32_t)u;
    }
    if ((v = getenv("TRIPI_MEDIA_FETCH_MAX_BYTES")) != NULL && mf_parse_u64_strict(v, &u)) {
        if (u >= 1024u && u <= TRIPI_MFETCH_HARD_MAX_BYTES) cfg->max_bytes = (size_t)u;
    }
    if ((v = getenv("TRIPI_MEDIA_FETCH_MAX_PIXELS")) != NULL && mf_parse_u64_strict(v, &u)) {
        if (u >= 1u && u <= TRIPI_MFETCH_HARD_MAX_PIXELS) cfg->max_pixels = u;
    }
    if ((v = getenv("TRIPI_MEDIA_FETCH_MAX_REDIRECTS")) != NULL && mf_parse_u64_strict(v, &u)) {
        if (u <= TRIPI_MFETCH_HARD_MAX_REDIRECTS) cfg->max_redirects = (uint32_t)u;
    }
    if ((v = getenv("TRIPI_MEDIA_FETCH_ALLOW_LOCAL_PATHS")) != NULL && v[0] != '\0') {
        cfg->allow_network_local_paths = (strcmp(v, "1") == 0 || mf_ascii_ieq_cstr(v, "true"));
    }
    if ((v = getenv("TRIPI_MEDIA_FETCH_CA_BUNDLE")) != NULL && v[0] != '\0') {
        cfg->ca_bundle_path = v;
    }
}

/* ============================================================================
 * IPv4 / IPv6 SSRF & Public-Range Validation
 * ============================================================================ */

static bool mf_ipv4_u32_is_public(uint32_t ip, char *reason_buf, size_t reason_cap) {
    uint32_t o0 = (ip >> 24) & 0xFFu;
    uint32_t o1 = (ip >> 16) & 0xFFu;
    uint32_t o2 = (ip >> 8) & 0xFFu;

    if (o0 == 0u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 unspecified 0.0.0.0/8");
        return false;
    }
    if (o0 == 10u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 RFC1918 10.0.0.0/8");
        return false;
    }
    if (o0 == 100u && (o1 & 0xC0u) == 64u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 CGNAT 100.64.0.0/10");
        return false;
    }
    if (o0 == 127u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 loopback 127.0.0.0/8");
        return false;
    }
    if (o0 == 169u && o1 == 254u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 link-local/metadata 169.254.0.0/16");
        return false;
    }
    if (o0 == 172u && (o1 & 0xF0u) == 16u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 RFC1918 172.16.0.0/12");
        return false;
    }
    if (o0 == 192u && o1 == 0u && o2 == 0u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 IETF protocol 192.0.0.0/24");
        return false;
    }
    if (o0 == 192u && o1 == 0u && o2 == 2u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 TEST-NET-1 192.0.2.0/24");
        return false;
    }
    if (o0 == 192u && o1 == 88u && o2 == 99u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 6to4 relay 192.88.99.0/24");
        return false;
    }
    if (o0 == 192u && o1 == 168u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 RFC1918 192.168.0.0/16");
        return false;
    }
    if (o0 == 198u && (o1 == 18u || o1 == 19u)) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 benchmark 198.18.0.0/15");
        return false;
    }
    if (o0 == 198u && o1 == 51u && o2 == 100u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 TEST-NET-2 198.51.100.0/24");
        return false;
    }
    if (o0 == 203u && o1 == 0u && o2 == 113u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 TEST-NET-3 203.0.113.0/24");
        return false;
    }
    if ((o0 & 0xF0u) == 0xE0u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 multicast 224.0.0.0/4");
        return false;
    }
    if ((o0 & 0xF0u) == 0xF0u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4 reserved/broadcast 240.0.0.0/4");
        return false;
    }
    return true;
}

static bool mf_ipv6_bytes_is_public(const uint8_t b[16], char *reason_buf, size_t reason_cap) {
    /* ::/128 unspecified & ::1/128 loopback & ::/96 deprecated IPv4-compatible */
    bool first12_zero = true;
    for (int i = 0; i < 12; i++) {
        if (b[i] != 0u) { first12_zero = false; break; }
    }
    if (first12_zero) {
        if (b[12] == 0u && b[13] == 0u && b[14] == 0u && b[15] == 0u) {
            mf_set_err(reason_buf, reason_cap, "blocked IPv6 unspecified ::");
            return false;
        }
        if (b[12] == 0u && b[13] == 0u && b[14] == 0u && b[15] == 1u) {
            mf_set_err(reason_buf, reason_cap, "blocked IPv6 loopback ::1");
            return false;
        }
        mf_set_err(reason_buf, reason_cap, "blocked deprecated IPv4-compatible IPv6 ::/96");
        return false;
    }

    /* ::ffff:0:0/96 IPv4-mapped IPv6 -> validate embedded IPv4 against ALL IPv4 block rules! */
    bool first10_zero = true;
    for (int i = 0; i < 10; i++) {
        if (b[i] != 0u) { first10_zero = false; break; }
    }
    if (first10_zero && b[10] == 0xFFu && b[11] == 0xFFu) {
        uint32_t v4 = ((uint32_t)b[12] << 24) | ((uint32_t)b[13] << 16) |
                      ((uint32_t)b[14] << 8)  | (uint32_t)b[15];
        char v4_reason[96] = {0};
        if (!mf_ipv4_u32_is_public(v4, v4_reason, sizeof(v4_reason))) {
            mf_set_err(reason_buf, reason_cap, "blocked IPv4-mapped IPv6 (%s)", v4_reason);
            return false;
        }
        return true;
    }

    /* ::ffff:0:0:0/96 (IPv4-translated RFC 2765) */
    bool first8_zero = true;
    for (int i = 0; i < 8; i++) {
        if (b[i] != 0u) { first8_zero = false; break; }
    }
    if (first8_zero && b[8] == 0xFFu && b[9] == 0xFFu && b[10] == 0u && b[11] == 0u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv4-translated IPv6 ::ffff:0:0:0/96");
        return false;
    }

    /* 64:ff9b::/96 & 64:ff9b:1::/48 NAT64 (can reach private IPv4 through translator) */
    if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv6 NAT64 prefix 64:ff9b::/32");
        return false;
    }

    /* 100::/64 discard-only */
    if (b[0] == 0x01u && b[1] == 0x00u && b[2] == 0u && b[3] == 0u &&
        b[4] == 0u && b[5] == 0u && b[6] == 0u && b[7] == 0u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv6 discard-only 100::/64");
        return false;
    }

    /* fc00::/7 Unique Local (ULA) */
    if ((b[0] & 0xFEu) == 0xFCu) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv6 ULA fc00::/7");
        return false;
    }

    /* fe80::/10 Link-local */
    if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv6 link-local fe80::/10");
        return false;
    }

    /* fec0::/10 Deprecated site-local */
    if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0xC0u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv6 site-local fec0::/10");
        return false;
    }

    /* ff00::/8 Multicast */
    if (b[0] == 0xFFu) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv6 multicast ff00::/8");
        return false;
    }

    /* 2001:db8::/32 Documentation */
    if (b[0] == 0x20u && b[1] == 0x01u && b[2] == 0x0Du && b[3] == 0xB8u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv6 documentation 2001:db8::/32");
        return false;
    }

    /* 2001:0::/32 Teredo & 2001:2::/48 BMWG & 2001:10::/28 / 2001:20::/28 ORCHID */
    if (b[0] == 0x20u && b[1] == 0x01u) {
        if (b[2] == 0x00u && b[3] == 0x00u) {
            mf_set_err(reason_buf, reason_cap, "blocked IPv6 Teredo 2001::/32");
            return false;
        }
        if (b[2] == 0x00u && b[3] == 0x02u && b[4] == 0x00u && b[5] == 0x00u) {
            mf_set_err(reason_buf, reason_cap, "blocked IPv6 benchmark 2001:2::/48");
            return false;
        }
        if (b[2] == 0x00u && ((b[3] & 0xF0u) == 0x10u || (b[3] & 0xF0u) == 0x20u)) {
            mf_set_err(reason_buf, reason_cap, "blocked IPv6 ORCHID 2001:10::/28");
            return false;
        }
    }

    /* 2002::/16 6to4 (embeds IPv4 in bits 16..47) */
    if (b[0] == 0x20u && b[1] == 0x02u) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv6 6to4 tunnel 2002::/16");
        return false;
    }

    /* Fail closed: only Global Unicast 2000::/3 is publicly routable */
    if ((b[0] & 0xE0u) != 0x20u) {
        mf_set_err(reason_buf, reason_cap, "blocked non-global-unicast IPv6 range");
        return false;
    }
    return true;
}

bool tripi_media_fetch_ip_is_public(const char *ip_str, char *reason_buf, size_t reason_cap) {
    if (!ip_str || ip_str[0] == '\0') {
        mf_set_err(reason_buf, reason_cap, "empty IP address");
        return false;
    }
    if (strchr(ip_str, '%') != NULL) {
        mf_set_err(reason_buf, reason_cap, "blocked IPv6 zone identifier");
        return false;
    }

    struct in_addr v4;
    if (inet_pton(AF_INET, ip_str, &v4) == 1) {
        return mf_ipv4_u32_is_public(ntohl(v4.s_addr), reason_buf, reason_cap);
    }

    struct in6_addr v6;
    if (inet_pton(AF_INET6, ip_str, &v6) == 1) {
        return mf_ipv6_bytes_is_public(v6.s6_addr, reason_buf, reason_cap);
    }

    mf_set_err(reason_buf, reason_cap, "unparseable IP address '%s'", ip_str);
    return false;
}

static bool mf_strict_canonical_ipv4(const char *host) {
    struct in_addr v4;
    if (inet_pton(AF_INET, host, &v4) != 1) return false;
    /* Ensure no leading zeros on multi-digit octets (e.g. reject 0177.0.0.1) */
    char canon[INET_ADDRSTRLEN];
    if (!inet_ntop(AF_INET, &v4, canon, sizeof(canon))) return false;
    return strcmp(host, canon) == 0;
}

static bool mf_host_is_blocked_name(const char *host) {
    if (!host || host[0] == '\0') return true;
    size_t len = strlen(host);
    if (strcmp(host, "localhost") == 0 ||
        strcmp(host, "ip6-localhost") == 0 ||
        strcmp(host, "ip6-loopback") == 0 ||
        strcmp(host, "instance-data") == 0 ||
        strcmp(host, "metadata.google.internal") == 0) {
        return true;
    }
    static const char *const kBlockedSuffixes[] = {
        ".localhost", ".local", ".localdomain", ".internal", ".arpa",
    };
    for (size_t i = 0u; i < sizeof(kBlockedSuffixes) / sizeof(kBlockedSuffixes[0]); i++) {
        size_t slen = strlen(kBlockedSuffixes[i]);
        if (len > slen && strcmp(host + len - slen, kBlockedSuffixes[i]) == 0) {
            return true;
        }
    }
    return false;
}

/* ============================================================================
 * URL Parsing, Ref Classification & Local-Path Guard
 * ============================================================================ */

TriPiMediaRefKind tripi_media_fetch_classify_ref(const char *ref) {
    if (!ref) return TRIPI_MEDIA_REF_UNKNOWN;
    while (*ref && isspace((unsigned char)*ref)) ref++;
    if (*ref == '\0') return TRIPI_MEDIA_REF_UNKNOWN;

    if (strncasecmp(ref, "data:", 5u) == 0) return TRIPI_MEDIA_REF_DATA_URI;
    if (strncasecmp(ref, "https://", 8u) == 0 || strncasecmp(ref, "http://", 7u) == 0) {
        return TRIPI_MEDIA_REF_REMOTE_HTTP;
    }
    if (strncasecmp(ref, "file://", 7u) == 0) return TRIPI_MEDIA_REF_LOCAL_PATH;

    /* Check if another explicit URI scheme is present (ftp://, gopher://, javascript:, etc.) */
    const char *colon = strchr(ref, ':');
    if (colon && colon > ref) {
        bool valid_scheme = isalpha((unsigned char)ref[0]) != 0;
        for (const char *p = ref + 1; p < colon && valid_scheme; p++) {
            unsigned char c = (unsigned char)*p;
            if (!isalnum(c) && c != '+' && c != '-' && c != '.') valid_scheme = false;
        }
        /* Single-letter Windows drive path like C:\foo is treated as local path */
        if (valid_scheme && (size_t)(colon - ref) == 1u &&
            (colon[1] == '\\' || colon[1] == '/')) {
            return TRIPI_MEDIA_REF_LOCAL_PATH;
        }
        if (valid_scheme) return TRIPI_MEDIA_REF_UNKNOWN;
    }

    /* Otherwise bare filesystem path (/..., ./..., ../..., ~/..., img.png) */
    return TRIPI_MEDIA_REF_LOCAL_PATH;
}

TriPiMediaFetchError tripi_media_fetch_guard_local_path(const TriPiMediaFetcher *fetcher,
                                                        const char *ref,
                                                        TriPiMediaClientSource client_source,
                                                        char *out_canonical_path,
                                                        size_t out_cap,
                                                        char *err_buf, size_t err_cap) {
    if (out_canonical_path && out_cap > 0u) out_canonical_path[0] = '\0';
    if (!ref || ref[0] == '\0') {
        mf_set_err(err_buf, err_cap, "empty local media path");
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }
    TriPiMediaRefKind rk = tripi_media_fetch_classify_ref(ref);
    if (rk != TRIPI_MEDIA_REF_LOCAL_PATH) {
        mf_set_err(err_buf, err_cap, "reference is not a local path");
        return TRIPI_MFETCH_ERR_SCHEME_DENIED;
    }

    const char *raw_path = ref;
    if (strncasecmp(ref, "file://", 7u) == 0) {
        raw_path = ref + 7u;
        if (strncasecmp(raw_path, "localhost/", 10u) == 0) raw_path += 9u;
        if (raw_path[0] != '/') {
            mf_set_err(err_buf, err_cap, "file:// URI must specify an absolute local path");
            return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
        }
    }

    if (client_source == TRIPI_MEDIA_CLIENT_NETWORK_HTTP) {
        if (!fetcher || !fetcher->allow_network_local_paths || fetcher->n_local_roots == 0u) {
            mf_set_err(err_buf, err_cap,
                       "local filesystem paths and file:// URIs are forbidden for network HTTP clients");
            return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
        }
        char resolved[PATH_MAX];
        if (!realpath(raw_path, resolved)) {
            mf_set_err(err_buf, err_cap, "local media path cannot be resolved");
            return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
        }
        bool allowed = false;
        size_t rlen = strlen(resolved);
        for (size_t i = 0u; i < fetcher->n_local_roots; i++) {
            const char *root = fetcher->local_roots[i];
            size_t root_len = strlen(root);
            if (root_len == 0u) continue;
            if (rlen >= root_len && memcmp(resolved, root, root_len) == 0 &&
                (rlen == root_len || root[root_len - 1u] == '/' || resolved[root_len] == '/')) {
                allowed = true;
                break;
            }
        }
        if (!allowed) {
            mf_set_err(err_buf, err_cap, "local media path is outside authorized local roots");
            return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
        }
        if (out_canonical_path && out_cap > 0u) {
            if (rlen >= out_cap) {
                mf_set_err(err_buf, err_cap, "canonical path buffer too small");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
            memcpy(out_canonical_path, resolved, rlen + 1u);
        }
        return TRIPI_MFETCH_OK;
    }

    /* Local CLI client: pass through local path */
    if (out_canonical_path && out_cap > 0u) {
        size_t plen = strlen(raw_path);
        if (plen >= out_cap) {
            mf_set_err(err_buf, err_cap, "local path exceeds buffer");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
        memcpy(out_canonical_path, raw_path, plen + 1u);
    }
    return TRIPI_MFETCH_OK;
}

static bool mf_normalize_path_lexical(const char *raw_path, char out[PATH_MAX]) {
    if (!raw_path || raw_path[0] == '\0') return false;
    char combined[PATH_MAX];
    if (raw_path[0] == '/') {
        size_t n = strlen(raw_path);
        if (n >= sizeof(combined)) return false;
        memcpy(combined, raw_path, n + 1u);
    } else {
        char cwd[PATH_MAX];
        if (!getcwd(cwd, sizeof(cwd))) return false;
        int n = snprintf(combined, sizeof(combined), "%s/%s", cwd, raw_path);
        if (n <= 0 || (size_t)n >= sizeof(combined)) return false;
    }

    const char *segs[256];
    size_t      lens[256];
    size_t      depth = 0u;

    const char *p = combined;
    while (*p != '\0') {
        while (*p == '/') p++;
        if (*p == '\0') break;
        const char *start = p;
        while (*p != '\0' && *p != '/') p++;
        size_t slen = (size_t)(p - start);
        if (slen == 1u && start[0] == '.') continue;
        if (slen == 2u && start[0] == '.' && start[1] == '.') {
            if (depth > 0u) depth--;
            continue;
        }
        if (depth >= 256u) return false;
        segs[depth] = start;
        lens[depth] = slen;
        depth++;
    }

    if (depth == 0u) {
        out[0] = '/';
        out[1] = '\0';
        return true;
    }
    size_t pos = 0u;
    for (size_t i = 0u; i < depth; i++) {
        if (pos + 1u + lens[i] >= PATH_MAX) return false;
        out[pos++] = '/';
        memcpy(out + pos, segs[i], lens[i]);
        pos += lens[i];
    }
    out[pos] = '\0';
    return true;
}

static bool mf_path_strip_root_prefix(const char *norm, const char *root, const char **out_rel) {
    if (!norm || !root || root[0] == '\0') return false;
    size_t rlen = strlen(root);
    size_t nlen = strlen(norm);
    if (rlen == 1u && root[0] == '/') {
        if (nlen <= 1u || norm[0] != '/') return false;
        *out_rel = norm + 1u;
        return (*out_rel)[0] != '\0';
    }
    while (rlen > 1u && root[rlen - 1u] == '/') rlen--;
    if (nlen <= rlen + 1u) return false;
    if (memcmp(norm, root, rlen) != 0 || norm[rlen] != '/') return false;
    *out_rel = norm + rlen + 1u;
    return (*out_rel)[0] != '\0';
}

TriPiMediaFetchError tripi_media_fetch_open_local_guarded(const TriPiMediaFetcher *fetcher,
                                                          const char *ref,
                                                          TriPiMediaClientSource client_source,
                                                          int *out_fd,
                                                          char *out_canonical_path,
                                                          size_t out_cap,
                                                          char *err_buf, size_t err_cap) {
    if (out_fd) *out_fd = -1;
    if (out_canonical_path && out_cap > 0u) out_canonical_path[0] = '\0';
    if (!out_fd || !ref || ref[0] == '\0') {
        mf_set_err(err_buf, err_cap, "invalid arguments to tripi_media_fetch_open_local_guarded");
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }
    TriPiMediaRefKind rk = tripi_media_fetch_classify_ref(ref);
    if (rk != TRIPI_MEDIA_REF_LOCAL_PATH) {
        mf_set_err(err_buf, err_cap, "reference is not a local path");
        return TRIPI_MFETCH_ERR_SCHEME_DENIED;
    }

    const char *raw_path = ref;
    if (strncasecmp(ref, "file://", 7u) == 0) {
        raw_path = ref + 7u;
        if (strncasecmp(raw_path, "localhost/", 10u) == 0) raw_path += 9u;
        if (raw_path[0] != '/') {
            mf_set_err(err_buf, err_cap, "file:// URI must specify an absolute local path");
            return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
        }
    }
    size_t raw_len = strlen(raw_path);
    if (raw_len == 0u || raw_path[raw_len - 1u] == '/') {
        mf_set_err(err_buf, err_cap, "local media path must refer to a regular file");
        return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
    }

    if (client_source == TRIPI_MEDIA_CLIENT_LOCAL_CLI) {
        int fd = open(raw_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) {
            mf_set_err(err_buf, err_cap, "failed opening local media file: %s", strerror(errno));
            return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            (void)close(fd);
            mf_set_err(err_buf, err_cap, "local media path is not a regular file");
            return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
        }
        if (out_canonical_path && out_cap > 0u) {
            char norm[PATH_MAX];
            const char *src = mf_normalize_path_lexical(raw_path, norm) ? norm : raw_path;
            size_t slen = strlen(src);
            if (slen >= out_cap) {
                (void)close(fd);
                mf_set_err(err_buf, err_cap, "canonical path buffer too small");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
            memcpy(out_canonical_path, src, slen + 1u);
        }
        *out_fd = fd;
        return TRIPI_MFETCH_OK;
    }

    /* Network HTTP client: strictly require allowed_local_roots + component-wise O_NOFOLLOW walk */
    if (!fetcher || !fetcher->allow_network_local_paths || fetcher->n_local_roots == 0u) {
        mf_set_err(err_buf, err_cap,
                   "local filesystem paths and file:// URIs are forbidden for network HTTP clients");
        return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
    }

    char norm[PATH_MAX];
    if (!mf_normalize_path_lexical(raw_path, norm)) {
        mf_set_err(err_buf, err_cap, "local media path cannot be normalized");
        return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
    }

    size_t matched_idx = SIZE_MAX;
    const char *rel = NULL;
    for (size_t i = 0u; i < fetcher->n_local_roots; i++) {
        if (mf_path_strip_root_prefix(norm, fetcher->local_roots[i], &rel) ||
            mf_path_strip_root_prefix(norm, fetcher->local_roots_lex[i], &rel)) {
            matched_idx = i;
            break;
        }
    }
    if (matched_idx == SIZE_MAX || !rel || rel[0] == '\0') {
        mf_set_err(err_buf, err_cap, "local media path is outside authorized local roots");
        return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
    }

    const char *root = fetcher->local_roots[matched_idx];
    int dir_fd = open(root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) {
        mf_set_err(err_buf, err_cap, "failed opening authorized local root directory");
        return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
    }

    int fd = -1;
    const char *p = rel;
    for (;;) {
        const char *slash = strchr(p, '/');
        if (!slash) {
            if (p[0] == '\0' || strcmp(p, ".") == 0 || strcmp(p, "..") == 0) {
                (void)close(dir_fd);
                mf_set_err(err_buf, err_cap, "invalid leaf filename in local media path");
                return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
            }
            fd = openat(dir_fd, p, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
            (void)close(dir_fd);
            if (fd < 0) {
                mf_set_err(err_buf, err_cap,
                           "failed to open local media file safely (symlink/missing): %s",
                           strerror(errno));
                return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
            }
            break;
        }
        size_t clen = (size_t)(slash - p);
        if (clen == 0u || clen >= NAME_MAX + 1u ||
            (clen == 1u && p[0] == '.') || (clen == 2u && p[0] == '.' && p[1] == '.')) {
            (void)close(dir_fd);
            mf_set_err(err_buf, err_cap, "invalid directory segment in local media path");
            return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
        }
        char comp[NAME_MAX + 1u];
        memcpy(comp, p, clen);
        comp[clen] = '\0';
        int next_fd = openat(dir_fd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        (void)close(dir_fd);
        if (next_fd < 0) {
            mf_set_err(err_buf, err_cap,
                       "blocked symlink or invalid directory component in local media path: %s",
                       strerror(errno));
            return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
        }
        dir_fd = next_fd;
        p = slash + 1u;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)close(fd);
        mf_set_err(err_buf, err_cap, "local media path is not a regular file");
        return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
    }

    /* Belt-and-suspenders Linux /proc/self/fd containment verification on the open FD */
    char final_path[PATH_MAX];
    final_path[0] = '\0';
    {
        char proc_link[64], live_path[PATH_MAX];
        (void)snprintf(proc_link, sizeof(proc_link), "/proc/self/fd/%d", fd);
        ssize_t nlink = readlink(proc_link, live_path, sizeof(live_path) - 1u);
        if (nlink > 0) {
            live_path[(size_t)nlink] = '\0';
            size_t rlen = strlen(root);
            while (rlen > 1u && root[rlen - 1u] == '/') rlen--;
            bool inside = ((size_t)nlink > rlen &&
                           memcmp(live_path, root, rlen) == 0 &&
                           (rlen == 1u ? live_path[0] == '/' : live_path[rlen] == '/'));
            if (!inside) {
                (void)close(fd);
                mf_set_err(err_buf, err_cap, "open local media FD escaped authorized root");
                return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
            }
            memcpy(final_path, live_path, (size_t)nlink + 1u);
        }
    }

    if (out_canonical_path && out_cap > 0u) {
        if (final_path[0] == '\0') {
            int n = (strcmp(root, "/") == 0)
                ? snprintf(final_path, sizeof(final_path), "/%s", rel)
                : snprintf(final_path, sizeof(final_path), "%s/%s", root, rel);
            if (n <= 0 || (size_t)n >= sizeof(final_path)) {
                (void)close(fd);
                mf_set_err(err_buf, err_cap, "canonical local path overflow");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
        }
        size_t flen = strlen(final_path);
        if (flen >= out_cap) {
            (void)close(fd);
            mf_set_err(err_buf, err_cap, "canonical path buffer too small");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
        memcpy(out_canonical_path, final_path, flen + 1u);
    }

    *out_fd = fd;
    return TRIPI_MFETCH_OK;
}

TriPiMediaFetchError tripi_media_fetch_parse_url(const char *url,
                                                 TriPiMediaParsedUrl *out,
                                                 char *err_buf, size_t err_cap) {
    if (!url || !out) {
        mf_set_err(err_buf, err_cap, "null URL argument");
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }
    memset(out, 0, sizeof(*out));
    size_t ulen = strlen(url);
    if (ulen == 0u || ulen >= TRIPI_MFETCH_MAX_URL_LEN) {
        mf_set_err(err_buf, err_cap, "URL empty or exceeds max length %u", TRIPI_MFETCH_MAX_URL_LEN);
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }
    /* Reject control characters, whitespace, backslash, and non-ASCII bytes */
    for (size_t i = 0u; i < ulen; i++) {
        unsigned char c = (unsigned char)url[i];
        if (c <= 0x20u || c >= 0x7Fu || c == '\\') {
            mf_set_err(err_buf, err_cap, "URL contains forbidden control/whitespace/backslash character");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
    }

    const char *sep = strstr(url, "://");
    if (!sep || sep == url) {
        mf_set_err(err_buf, err_cap, "URL missing scheme:// delimiter");
        return TRIPI_MFETCH_ERR_SCHEME_DENIED;
    }
    size_t slen = (size_t)(sep - url);
    if (slen >= sizeof(out->scheme)) {
        mf_set_err(err_buf, err_cap, "URL scheme too long");
        return TRIPI_MFETCH_ERR_SCHEME_DENIED;
    }
    for (size_t i = 0u; i < slen; i++) {
        out->scheme[i] = (char)tolower((unsigned char)url[i]);
    }
    out->scheme[slen] = '\0';
    if (strcmp(out->scheme, "https") != 0 && strcmp(out->scheme, "http") != 0) {
        mf_set_err(err_buf, err_cap, "disallowed URL scheme '%s'", out->scheme);
        return TRIPI_MFETCH_ERR_SCHEME_DENIED;
    }

    const char *auth_start = sep + 3u;
    const char *path_start = auth_start;
    while (*path_start != '\0' && *path_start != '/' && *path_start != '?' && *path_start != '#') {
        path_start++;
    }
    size_t auth_len = (size_t)(path_start - auth_start);
    if (auth_len == 0u) {
        mf_set_err(err_buf, err_cap, "URL missing authority/host");
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }
    /* Unconditionally forbid userinfo (user:pass@host) to prevent credential smuggling & parser splits */
    if (memchr(auth_start, '@', auth_len) != NULL) {
        mf_set_err(err_buf, err_cap, "URL userinfo (user:pass@) is forbidden");
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }

    const char *host_p = auth_start;
    size_t host_len = 0u;
    const char *port_p = NULL;
    size_t port_len = 0u;

    if (auth_start[0] == '[') {
        const char *rb = (const char *)memchr(auth_start + 1u, ']', auth_len - 1u);
        if (!rb) {
            mf_set_err(err_buf, err_cap, "unterminated IPv6 bracket in URL");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
        host_p = auth_start + 1u;
        host_len = (size_t)(rb - host_p);
        out->is_ipv6_literal = true;
        const char *after = rb + 1u;
        if (after < path_start) {
            if (*after != ':') {
                mf_set_err(err_buf, err_cap, "unexpected characters after IPv6 bracket");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
            port_p = after + 1u;
            port_len = (size_t)(path_start - port_p);
        }
    } else {
        const char *colon = (const char *)memchr(auth_start, ':', auth_len);
        if (colon) {
            /* Reject multiple colons outside IPv6 brackets */
            if (memchr(colon + 1u, ':', (size_t)(path_start - (colon + 1u))) != NULL) {
                mf_set_err(err_buf, err_cap, "invalid host/port syntax");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
            host_len = (size_t)(colon - auth_start);
            port_p = colon + 1u;
            port_len = (size_t)(path_start - port_p);
        } else {
            host_len = auth_len;
        }
    }

    if (host_len == 0u || host_len > TRIPI_MFETCH_MAX_HOST_LEN) {
        mf_set_err(err_buf, err_cap, "URL host empty or exceeds %u bytes", TRIPI_MFETCH_MAX_HOST_LEN);
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }
    for (size_t i = 0u; i < host_len; i++) {
        out->host[i] = (char)tolower((unsigned char)host_p[i]);
    }
    out->host[host_len] = '\0';

    if (out->is_ipv6_literal) {
        if (strchr(out->host, '%') != NULL) {
            mf_set_err(err_buf, err_cap, "IPv6 zone ID forbidden in URL");
            return TRIPI_MFETCH_ERR_SSRF_BLOCKED;
        }
        struct in6_addr v6;
        if (inet_pton(AF_INET6, out->host, &v6) != 1) {
            mf_set_err(err_buf, err_cap, "invalid IPv6 literal in URL");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
    } else {
        /* Validate RFC 1123 host characters, reject trailing dot / empty labels ("..") */
        if (out->host[0] == '.' || out->host[host_len - 1u] == '.' ||
            out->host[0] == '-' || out->host[host_len - 1u] == '-') {
            mf_set_err(err_buf, err_cap, "invalid leading/trailing host character");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
        for (size_t i = 0u; i < host_len; i++) {
            unsigned char c = (unsigned char)out->host[i];
            if (!isalnum(c) && c != '.' && c != '-') {
                mf_set_err(err_buf, err_cap, "invalid character in URL host");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
            if (c == '.' && i + 1u < host_len && out->host[i + 1u] == '.') {
                mf_set_err(err_buf, err_cap, "empty DNS label in URL host");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
        }
        /* Reject obfuscated numeric IPv4 forms (2130706433, 0x7f000001, 0177.0.0.1, 127.1):
         * If the final label starts with a digit, the host MUST be a strict canonical dotted-quad IPv4. */
        const char *last_dot = strrchr(out->host, '.');
        const char *last_lbl = last_dot ? (last_dot + 1u) : out->host;
        if (isdigit((unsigned char)last_lbl[0])) {
            if (!mf_strict_canonical_ipv4(out->host)) {
                mf_set_err(err_buf, err_cap,
                           "non-canonical numeric IPv4 host '%s' rejected", out->host);
                return TRIPI_MFETCH_ERR_SSRF_BLOCKED;
            }
        }
    }

    if (port_p != NULL) {
        if (port_len == 0u || port_len > 5u) {
            mf_set_err(err_buf, err_cap, "invalid URL port");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
        uint32_t pv = 0u;
        for (size_t i = 0u; i < port_len; i++) {
            if (!isdigit((unsigned char)port_p[i])) {
                mf_set_err(err_buf, err_cap, "non-numeric URL port");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
            pv = pv * 10u + (uint32_t)(port_p[i] - '0');
        }
        if (pv == 0u || pv > 65535u) {
            mf_set_err(err_buf, err_cap, "URL port out of range 1..65535");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
        out->port = (uint16_t)pv;
    } else {
        out->port = (strcmp(out->scheme, "https") == 0) ? 443u : 80u;
    }

    /* Extract path and query, stripping optional #fragment */
    const char *frag = strchr(path_start, '#');
    size_t pq_len = frag ? (size_t)(frag - path_start) : strlen(path_start);
    if (pq_len == 0u) {
        out->path_and_query[0] = '/';
        out->path_and_query[1] = '\0';
    } else if (path_start[0] == '?') {
        if (pq_len + 2u > sizeof(out->path_and_query)) {
            mf_set_err(err_buf, err_cap, "URL path/query overflow");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
        out->path_and_query[0] = '/';
        memcpy(out->path_and_query + 1u, path_start, pq_len);
        out->path_and_query[pq_len + 1u] = '\0';
    } else {
        if (pq_len + 1u > sizeof(out->path_and_query)) {
            mf_set_err(err_buf, err_cap, "URL path/query overflow");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
        memcpy(out->path_and_query, path_start, pq_len);
        out->path_and_query[pq_len] = '\0';
    }
    return TRIPI_MFETCH_OK;
}

/* ============================================================================
 * Allowlist Rule Parsing & Config Validation
 * ============================================================================ */

static TriPiMediaFetchError mf_parse_origin_rule(const char *raw,
                                                 bool allow_http_test,
                                                 MFetchOriginRule *out,
                                                 char *err_buf, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    if (!raw || raw[0] == '\0') {
        mf_set_err(err_buf, err_cap, "empty allowed_origins entry");
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    const char *p = raw;
    const char *sep = strstr(raw, "://");
    if (sep) {
        size_t slen = (size_t)(sep - raw);
        if (slen == 0u || slen >= sizeof(out->scheme)) {
            mf_set_err(err_buf, err_cap, "invalid scheme in allowed_origins entry '%s'", raw);
            return TRIPI_MFETCH_ERR_INVALID_CONFIG;
        }
        for (size_t i = 0u; i < slen; i++) out->scheme[i] = (char)tolower((unsigned char)raw[i]);
        out->scheme[slen] = '\0';
        if (strcmp(out->scheme, "https") != 0 &&
            !(allow_http_test && strcmp(out->scheme, "http") == 0)) {
            mf_set_err(err_buf, err_cap,
                       "allowed_origins entry '%s' uses disallowed scheme", raw);
            return TRIPI_MFETCH_ERR_INVALID_CONFIG;
        }
        out->has_scheme = true;
        p = sep + 3u;
    }

    if (strchr(p, '/') != NULL || strchr(p, '@') != NULL ||
        strchr(p, '?') != NULL || strchr(p, '#') != NULL) {
        mf_set_err(err_buf, err_cap, "allowed_origins entry '%s' must not contain path/userinfo", raw);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }

    const char *host_start = p;
    size_t host_len = strlen(p);
    const char *port_start = NULL;

    if (p[0] == '[') {
        const char *rb = strchr(p + 1u, ']');
        if (!rb) {
            mf_set_err(err_buf, err_cap, "malformed IPv6 in allowed_origins entry '%s'", raw);
            return TRIPI_MFETCH_ERR_INVALID_CONFIG;
        }
        host_start = p + 1u;
        host_len = (size_t)(rb - host_start);
        if (rb[1] == ':') port_start = rb + 2u;
        else if (rb[1] != '\0') {
            mf_set_err(err_buf, err_cap, "malformed IPv6 port in allowed_origins entry '%s'", raw);
            return TRIPI_MFETCH_ERR_INVALID_CONFIG;
        }
    } else {
        const char *colon = strchr(p, ':');
        if (colon) {
            host_len = (size_t)(colon - p);
            port_start = colon + 1u;
        }
    }

    if (host_len == 0u || host_len > TRIPI_MFETCH_MAX_HOST_LEN) {
        mf_set_err(err_buf, err_cap, "invalid host length in allowed_origins entry '%s'", raw);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    char hbuf[TRIPI_MFETCH_MAX_HOST_LEN + 1u];
    for (size_t i = 0u; i < host_len; i++) hbuf[i] = (char)tolower((unsigned char)host_start[i]);
    hbuf[host_len] = '\0';

    /* Strictly reject bare wildcards ("*", "*.*", "*.com") */
    if (strcmp(hbuf, "*") == 0 || strcmp(hbuf, "*.*") == 0) {
        mf_set_err(err_buf, err_cap, "wildcard-all origin '%s' is forbidden", raw);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    if (hbuf[0] == '*' && hbuf[1] == '.') {
        const char *suffix = hbuf + 1u; /* ".example.com" */
        if (strchr(suffix + 1u, '*') != NULL || strchr(suffix + 1u, '.') == NULL) {
            mf_set_err(err_buf, err_cap,
                       "wildcard subdomain '%s' must have at least two concrete labels", raw);
            return TRIPI_MFETCH_ERR_INVALID_CONFIG;
        }
        out->is_wildcard_subdomain = true;
        (void)snprintf(out->host_pattern, sizeof(out->host_pattern), "%s", suffix);
    } else {
        if (strchr(hbuf, '*') != NULL) {
            mf_set_err(err_buf, err_cap, "unsupported wildcard position in '%s'", raw);
            return TRIPI_MFETCH_ERR_INVALID_CONFIG;
        }
        (void)snprintf(out->host_pattern, sizeof(out->host_pattern), "%s", hbuf);
    }

    if (port_start != NULL) {
        uint64_t pv = 0u;
        if (!mf_parse_u64_strict(port_start, &pv) || pv == 0u || pv > 65535u) {
            mf_set_err(err_buf, err_cap, "invalid port in allowed_origins entry '%s'", raw);
            return TRIPI_MFETCH_ERR_INVALID_CONFIG;
        }
        out->has_port = true;
        out->port = (uint16_t)pv;
    } else if (out->has_scheme) {
        out->has_port = true;
        out->port = (strcmp(out->scheme, "https") == 0) ? 443u : 80u;
    }
    return TRIPI_MFETCH_OK;
}

TriPiMediaFetchError tripi_media_fetch_config_validate(const TriPiMediaFetchConfig *cfg,
                                                       char *err_buf, size_t err_cap) {
    if (!cfg) {
        mf_set_err(err_buf, err_cap, "null media fetch config");
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    if (cfg->n_allowed_origins > TRIPI_MFETCH_MAX_ORIGINS) {
        mf_set_err(err_buf, err_cap, "n_allowed_origins exceeds cap %u", TRIPI_MFETCH_MAX_ORIGINS);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    if (cfg->n_allowed_ports > TRIPI_MFETCH_MAX_PORTS) {
        mf_set_err(err_buf, err_cap, "n_allowed_ports exceeds cap %u", TRIPI_MFETCH_MAX_PORTS);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    if (cfg->n_allowed_local_roots > TRIPI_MFETCH_MAX_LOCAL_ROOTS) {
        mf_set_err(err_buf, err_cap, "n_allowed_local_roots exceeds cap %u", TRIPI_MFETCH_MAX_LOCAL_ROOTS);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    if (cfg->max_redirects > TRIPI_MFETCH_HARD_MAX_REDIRECTS) {
        mf_set_err(err_buf, err_cap, "max_redirects exceeds hard cap %u", TRIPI_MFETCH_HARD_MAX_REDIRECTS);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    if (cfg->timeout_ms > TRIPI_MFETCH_MAX_TIMEOUT_MS) {
        mf_set_err(err_buf, err_cap, "timeout_ms exceeds hard cap %u", TRIPI_MFETCH_MAX_TIMEOUT_MS);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    if (cfg->max_bytes > TRIPI_MFETCH_HARD_MAX_BYTES) {
        mf_set_err(err_buf, err_cap, "max_bytes exceeds hard cap %u", TRIPI_MFETCH_HARD_MAX_BYTES);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    if (cfg->max_pixels > TRIPI_MFETCH_HARD_MAX_PIXELS) {
        mf_set_err(err_buf, err_cap, "max_pixels exceeds hard cap %" PRIu64, TRIPI_MFETCH_HARD_MAX_PIXELS);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    if (cfg->max_dimension > TRIPI_MFETCH_HARD_MAX_DIM) {
        mf_set_err(err_buf, err_cap, "max_dimension exceeds hard cap %u", TRIPI_MFETCH_HARD_MAX_DIM);
        return TRIPI_MFETCH_ERR_INVALID_CONFIG;
    }
    for (size_t i = 0u; i < cfg->n_allowed_origins; i++) {
        MFetchOriginRule tmp;
        TriPiMediaFetchError rerr = mf_parse_origin_rule(cfg->allowed_origins[i],
                                                         cfg->allow_insecure_http_for_test,
                                                         &tmp, err_buf, err_cap);
        if (rerr != TRIPI_MFETCH_OK) return rerr;
    }
    for (size_t i = 0u; i < cfg->n_allowed_ports; i++) {
        if (cfg->allowed_ports[i] == 0u) {
            mf_set_err(err_buf, err_cap, "allowed_ports cannot contain 0");
            return TRIPI_MFETCH_ERR_INVALID_CONFIG;
        }
    }
    if (cfg->user_agent && cfg->user_agent[0] != '\0') {
        size_t ualen = strlen(cfg->user_agent);
        if (ualen >= 128u) {
            mf_set_err(err_buf, err_cap, "user_agent exceeds maximum length (127)");
            return TRIPI_MFETCH_ERR_INVALID_CONFIG;
        }
        for (size_t i = 0u; i < ualen; i++) {
            unsigned char c = (unsigned char)cfg->user_agent[i];
            if (c < 0x20u || c >= 0x7Fu) {
                mf_set_err(err_buf, err_cap,
                           "user_agent contains forbidden CR/LF/control character");
                return TRIPI_MFETCH_ERR_INVALID_CONFIG;
            }
        }
    }
    return TRIPI_MFETCH_OK;
}

TriPiMediaFetcher *tripi_media_fetcher_create(const TriPiMediaFetchConfig *cfg,
                                              TriPiMediaFetchError *out_err,
                                              char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_MFETCH_OK;
    TriPiMediaFetchConfig eff;
    if (cfg) eff = *cfg;
    else tripi_media_fetch_config_default(&eff);

    TriPiMediaFetchError verr = tripi_media_fetch_config_validate(&eff, err_buf, err_cap);
    if (verr != TRIPI_MFETCH_OK) {
        if (out_err) *out_err = verr;
        return NULL;
    }

    TriPiMediaFetcher *f = (TriPiMediaFetcher *)calloc(1u, sizeof(*f));
    if (!f) {
        if (out_err) *out_err = TRIPI_MFETCH_ERR_OOM;
        mf_set_err(err_buf, err_cap, "out of memory allocating media fetcher");
        return NULL;
    }

    f->enabled                      = eff.enabled;
    f->max_redirects                = eff.max_redirects;
    f->timeout_ms                   = eff.timeout_ms ? eff.timeout_ms : TRIPI_MFETCH_DEFAULT_TIMEOUT_MS;
    f->max_bytes                    = eff.max_bytes ? eff.max_bytes : TRIPI_MFETCH_DEFAULT_MAX_BYTES;
    f->max_pixels                   = eff.max_pixels ? eff.max_pixels : TRIPI_MFETCH_DEFAULT_MAX_PIXELS;
    f->max_dimension                = eff.max_dimension ? eff.max_dimension : TRIPI_MFETCH_DEFAULT_MAX_DIM;
    f->allowed_formats              = eff.allowed_formats ? eff.allowed_formats : TRIPI_MEDIA_FMT_DEFAULT;
    f->allow_insecure_http_for_test = eff.allow_insecure_http_for_test;
    f->allow_network_local_paths    = eff.allow_network_local_paths;
    f->hooks                        = eff.hooks;

    for (size_t i = 0u; i < eff.n_allowed_origins; i++) {
        (void)mf_parse_origin_rule(eff.allowed_origins[i], eff.allow_insecure_http_for_test,
                                   &f->origin_rules[f->n_origin_rules++], NULL, 0u);
    }

    if (eff.n_allowed_ports > 0u) {
        for (size_t i = 0u; i < eff.n_allowed_ports; i++) {
            f->allowed_ports[f->n_allowed_ports++] = eff.allowed_ports[i];
        }
    } else {
        f->allowed_ports[f->n_allowed_ports++] = 443u;
        if (eff.allow_insecure_http_for_test) {
            f->allowed_ports[f->n_allowed_ports++] = 80u;
        }
    }

    for (size_t i = 0u; i < eff.n_allowed_local_roots; i++) {
        if (!eff.allowed_local_roots[i] || eff.allowed_local_roots[i][0] == '\0') continue;
        size_t idx = f->n_local_roots++;
        char rp[PATH_MAX];
        if (realpath(eff.allowed_local_roots[i], rp) != NULL) {
            (void)snprintf(f->local_roots[idx], PATH_MAX, "%s", rp);
        } else {
            (void)snprintf(f->local_roots[idx], PATH_MAX, "%s", eff.allowed_local_roots[i]);
        }
        char lex[PATH_MAX];
        if (mf_normalize_path_lexical(eff.allowed_local_roots[i], lex)) {
            (void)snprintf(f->local_roots_lex[idx], PATH_MAX, "%s", lex);
        } else {
            memcpy(f->local_roots_lex[idx], f->local_roots[idx], PATH_MAX);
        }
    }

    if (eff.ca_bundle_path && eff.ca_bundle_path[0] != '\0') {
        (void)snprintf(f->ca_bundle_path, sizeof(f->ca_bundle_path), "%s", eff.ca_bundle_path);
    }
    const char *ua = (eff.user_agent && eff.user_agent[0]) ? eff.user_agent : "TriPi-MediaFetch/1.0";
    (void)snprintf(f->user_agent, sizeof(f->user_agent), "%s", ua);

    return f;
}

void tripi_media_fetcher_destroy(TriPiMediaFetcher *fetcher) {
    free(fetcher);
}

bool tripi_media_fetcher_is_enabled(const TriPiMediaFetcher *fetcher) {
    return fetcher && fetcher->enabled;
}

/* ============================================================================
 * Magic-Byte, MIME & Header-Only Decoded-Pixel Bomb Validator
 * ============================================================================ */

static TriPiMediaFetchError mf_inspect_png(const uint8_t *d, size_t len,
                                           uint32_t eff_dim, uint64_t eff_pix,
                                           uint32_t *out_w, uint32_t *out_h,
                                           char *err_buf, size_t err_cap) {
    static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (len < 29u || memcmp(d, kSig, 8u) != 0) {
        mf_set_err(err_buf, err_cap, "malformed PNG signature");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }
    uint32_t ihdr_len = mf_read_be32(d + 8u);
    if (ihdr_len != 13u || memcmp(d + 12u, "IHDR", 4u) != 0) {
        mf_set_err(err_buf, err_cap, "malformed PNG IHDR header");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }
    uint32_t w = mf_read_be32(d + 16u);
    uint32_t h = mf_read_be32(d + 20u);
    uint8_t bit_depth   = d[24u];
    uint8_t color_type  = d[25u];
    uint8_t compression = d[26u];
    uint8_t filter      = d[27u];
    uint8_t interlace   = d[28u];
    if (w == 0u || h == 0u ||
        (bit_depth != 1u && bit_depth != 2u && bit_depth != 4u &&
         bit_depth != 8u && bit_depth != 16u) ||
        (color_type != 0u && color_type != 2u && color_type != 3u &&
         color_type != 4u && color_type != 6u) ||
        compression != 0u || filter != 0u || interlace > 1u) {
        mf_set_err(err_buf, err_cap, "malformed PNG IHDR header");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }

    uint64_t pixels = (uint64_t)w * (uint64_t)h;
    if (w > eff_dim || h > eff_dim || pixels > eff_pix) {
        mf_set_err(err_buf, err_cap,
                   "image %ux%u (%" PRIu64 " pixels) exceeds cap (max_dim=%u, max_pixels=%" PRIu64 ")",
                   w, h, pixels, eff_dim, eff_pix);
        return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
    }

    /* Walk chunks past IHDR (offset 33) and cap zTXt/iTXt/iCCP compressed metadata bombs */
    if (len > 33u) {
        size_t pos = 33u;
        uint32_t total_chunks = 0u;
        uint32_t comp_meta_chunks = 0u;
        uint64_t comp_meta_bytes = 0u;
        while (pos < len) {
            if (++total_chunks > 4096u) {
                mf_set_err(err_buf, err_cap, "PNG chunk count exceeds hard cap (4096)");
                return TRIPI_MFETCH_ERR_TOO_LARGE;
            }
            if (len - pos < 12u) {
                mf_set_err(err_buf, err_cap, "truncated PNG chunk header");
                return TRIPI_MFETCH_ERR_INVALID_MEDIA;
            }
            uint32_t clen = mf_read_be32(d + pos);
            if ((uint64_t)clen > (uint64_t)(len - pos - 12u)) {
                mf_set_err(err_buf, err_cap, "truncated PNG chunk payload");
                return TRIPI_MFETCH_ERR_INVALID_MEDIA;
            }
            const uint8_t *ctype = d + pos + 4u;
            if (memcmp(ctype, "zTXt", 4u) == 0 ||
                memcmp(ctype, "iTXt", 4u) == 0 ||
                memcmp(ctype, "iCCP", 4u) == 0) {
                if (++comp_meta_chunks > TRIPI_MFETCH_MAX_PNG_COMP_META_CHUNKS) {
                    mf_set_err(err_buf, err_cap,
                               "PNG compressed metadata chunk count exceeds cap (%u)",
                               TRIPI_MFETCH_MAX_PNG_COMP_META_CHUNKS);
                    return TRIPI_MFETCH_ERR_TOO_LARGE;
                }
                if (clen > TRIPI_MFETCH_MAX_PNG_COMP_META_CHUNK_LEN) {
                    mf_set_err(err_buf, err_cap,
                               "PNG %.4s metadata chunk size %u exceeds cap (%u)",
                               (const char *)ctype, clen, TRIPI_MFETCH_MAX_PNG_COMP_META_CHUNK_LEN);
                    return TRIPI_MFETCH_ERR_TOO_LARGE;
                }
                if ((uint64_t)clen > (uint64_t)TRIPI_MFETCH_MAX_PNG_COMP_META_TOTAL_LEN - comp_meta_bytes) {
                    mf_set_err(err_buf, err_cap,
                               "PNG cumulative compressed metadata exceeds cap (%u bytes)",
                               TRIPI_MFETCH_MAX_PNG_COMP_META_TOTAL_LEN);
                    return TRIPI_MFETCH_ERR_TOO_LARGE;
                }
                comp_meta_bytes += (uint64_t)clen;
            } else if (memcmp(ctype, "IEND", 4u) == 0) {
                break;
            }
            pos += 12u + (size_t)clen;
        }
    }

    *out_w = w;
    *out_h = h;
    return TRIPI_MFETCH_OK;
}

static bool mf_parse_jpeg_header(const uint8_t *d, size_t len, uint32_t *out_w, uint32_t *out_h) {
    if (len < 4u || d[0] != 0xFFu || d[1] != 0xD8u) return false;
    size_t pos = 2u;
    uint32_t segs = 0u;
    while (pos + 2u <= len && segs < 4096u) {
        segs++;
        /* Skip fill 0xFF bytes */
        while (pos < len && d[pos] != 0xFFu) pos++;
        while (pos < len && d[pos] == 0xFFu) pos++;
        if (pos >= len) return false;
        uint8_t marker = d[pos++];
        if (marker == 0xD9u || marker == 0xDAu) return false; /* EOI / SOS before SOF */
        if (marker == 0x01u || (marker >= 0xD0u && marker <= 0xD8u)) continue; /* Standalone */
        if (pos + 2u > len) return false;
        uint16_t seg_len = mf_read_be16(d + pos);
        if (seg_len < 2u || pos + (size_t)seg_len > len) return false;

        /* SOF markers (excluding DHT 0xC4, JPG 0xC8, DAC 0xCC) */
        bool is_sof = (marker >= 0xC0u && marker <= 0xCFu &&
                       marker != 0xC4u && marker != 0xC8u && marker != 0xCCu);
        if (is_sof) {
            if (seg_len < 8u) return false;
            uint8_t prec = d[pos + 2u];
            uint16_t h   = mf_read_be16(d + pos + 3u);
            uint16_t w   = mf_read_be16(d + pos + 5u);
            uint8_t comp = d[pos + 7u];
            if ((prec != 8u && prec != 12u && prec != 16u) || comp == 0u || comp > 4u) return false;
            if (w == 0u || h == 0u) return false;
            *out_w = (uint32_t)w;
            *out_h = (uint32_t)h;
            return true;
        }
        pos += (size_t)seg_len;
    }
    return false;
}

static bool mf_parse_webp_vp8_dims(const uint8_t *pay, size_t pay_len,
                                   uint32_t *out_w, uint32_t *out_h) {
    if (pay_len < 10u) return false;
    if ((pay[0] & 0x01u) != 0u) return false; /* Must be keyframe */
    if (pay[3] != 0x9Du || pay[4] != 0x01u || pay[5] != 0x2Au) return false;
    uint32_t w = (uint32_t)(mf_read_le16(pay + 6u) & 0x3FFFu);
    uint32_t h = (uint32_t)(mf_read_le16(pay + 8u) & 0x3FFFu);
    if (w == 0u || h == 0u) return false;
    *out_w = w;
    *out_h = h;
    return true;
}

static bool mf_parse_webp_vp8l_dims(const uint8_t *pay, size_t pay_len,
                                    uint32_t *out_w, uint32_t *out_h) {
    if (pay_len < 5u || pay[0] != 0x2Fu) return false;
    uint32_t bits = mf_read_le32(pay + 1u);
    *out_w = (bits & 0x3FFFu) + 1u;
    *out_h = ((bits >> 14) & 0x3FFFu) + 1u;
    return true;
}

static TriPiMediaFetchError mf_inspect_webp(const uint8_t *d, size_t len,
                                            uint32_t eff_dim, uint64_t eff_pix,
                                            uint32_t *out_w, uint32_t *out_h,
                                            char *err_buf, size_t err_cap) {
    if (len < 20u || memcmp(d, "RIFF", 4u) != 0 || memcmp(d + 8u, "WEBP", 4u) != 0) {
        mf_set_err(err_buf, err_cap, "malformed WebP RIFF container");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }
    uint32_t riff_sz = mf_read_le32(d + 4u);
    if (riff_sz < 4u) {
        mf_set_err(err_buf, err_cap, "invalid WebP RIFF size");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }
    size_t scan_end = len;
    if ((uint64_t)riff_sz + 8u < (uint64_t)scan_end) {
        scan_end = (size_t)riff_sz + 8u;
    }
    if (scan_end < 20u) {
        mf_set_err(err_buf, err_cap, "truncated WebP chunk header");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }

    const uint8_t *chunk = d + 12u;
    uint32_t first_csz = mf_read_le32(chunk + 4u);
    size_t pay_avail = scan_end - 20u;
    if ((uint64_t)first_csz > (uint64_t)pay_avail) {
        mf_set_err(err_buf, err_cap, "truncated WebP primary chunk");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }
    const uint8_t *pay = chunk + 8u;

    if (memcmp(chunk, "VP8 ", 4u) == 0) {
        uint32_t w = 0u, h = 0u;
        if (!mf_parse_webp_vp8_dims(pay, (size_t)first_csz, &w, &h)) {
            mf_set_err(err_buf, err_cap, "malformed WebP VP8 header");
            return TRIPI_MFETCH_ERR_INVALID_MEDIA;
        }
        uint64_t pix = (uint64_t)w * (uint64_t)h;
        if (w > eff_dim || h > eff_dim || pix > eff_pix) {
            mf_set_err(err_buf, err_cap,
                       "WebP %ux%u (%" PRIu64 " pixels) exceeds cap", w, h, pix);
            return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
        }
        *out_w = w;
        *out_h = h;
        return TRIPI_MFETCH_OK;
    }
    if (memcmp(chunk, "VP8L", 4u) == 0) {
        uint32_t w = 0u, h = 0u;
        if (!mf_parse_webp_vp8l_dims(pay, (size_t)first_csz, &w, &h)) {
            mf_set_err(err_buf, err_cap, "malformed WebP VP8L header");
            return TRIPI_MFETCH_ERR_INVALID_MEDIA;
        }
        uint64_t pix = (uint64_t)w * (uint64_t)h;
        if (w > eff_dim || h > eff_dim || pix > eff_pix) {
            mf_set_err(err_buf, err_cap,
                       "WebP %ux%u (%" PRIu64 " pixels) exceeds cap", w, h, pix);
            return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
        }
        *out_w = w;
        *out_h = h;
        return TRIPI_MFETCH_OK;
    }
    if (memcmp(chunk, "VP8X", 4u) == 0) {
        if (first_csz < 10u) {
            mf_set_err(err_buf, err_cap, "malformed WebP VP8X header");
            return TRIPI_MFETCH_ERR_INVALID_MEDIA;
        }
        uint32_t canvas_w = mf_read_le24(pay + 4u) + 1u;
        uint32_t canvas_h = mf_read_le24(pay + 7u) + 1u;
        uint64_t canvas_pix = (uint64_t)canvas_w * (uint64_t)canvas_h;
        if (canvas_w > eff_dim || canvas_h > eff_dim || canvas_pix > eff_pix) {
            mf_set_err(err_buf, err_cap,
                       "WebP VP8X canvas %ux%u (%" PRIu64 " pixels) exceeds cap",
                       canvas_w, canvas_h, canvas_pix);
            return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
        }

        /* Walk all subsequent VP8/VP8L/ANMF chunks to catch sub-chunk dimension spoofing
         * and animated WebP frame / cumulative-pixel bombs. */
        size_t pos = 20u + (size_t)first_csz + ((size_t)first_csz & 1u);
        uint32_t chunks = 0u;
        uint32_t anmf_frames = 0u;
        uint64_t cum_pixels = 0u;
        while (pos < scan_end) {
            if (++chunks > 4096u) {
                mf_set_err(err_buf, err_cap, "WebP chunk count exceeds hard cap (4096)");
                return TRIPI_MFETCH_ERR_TOO_LARGE;
            }
            if (scan_end - pos < 8u) {
                mf_set_err(err_buf, err_cap, "truncated WebP sub-chunk header");
                return TRIPI_MFETCH_ERR_INVALID_MEDIA;
            }
            const uint8_t *sfcc = d + pos;
            uint32_t scsz = mf_read_le32(sfcc + 4u);
            if ((uint64_t)scsz > (uint64_t)(scan_end - pos - 8u)) {
                mf_set_err(err_buf, err_cap, "truncated WebP sub-chunk payload");
                return TRIPI_MFETCH_ERR_INVALID_MEDIA;
            }
            const uint8_t *spay = sfcc + 8u;

            if (memcmp(sfcc, "VP8 ", 4u) == 0 || memcmp(sfcc, "VP8L", 4u) == 0) {
                uint32_t sw = 0u, sh = 0u;
                bool ok = (sfcc[3] == 'L') ? mf_parse_webp_vp8l_dims(spay, (size_t)scsz, &sw, &sh)
                                           : mf_parse_webp_vp8_dims(spay, (size_t)scsz, &sw, &sh);
                if (!ok) {
                    mf_set_err(err_buf, err_cap, "malformed WebP %.4s sub-chunk", (const char *)sfcc);
                    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                }
                uint64_t spix = (uint64_t)sw * (uint64_t)sh;
                if (sw > eff_dim || sh > eff_dim || spix > eff_pix) {
                    mf_set_err(err_buf, err_cap,
                               "WebP %.4s sub-chunk %ux%u exceeds pixel/dimension cap",
                               (const char *)sfcc, sw, sh);
                    return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
                }
                if (sw != canvas_w || sh != canvas_h) {
                    mf_set_err(err_buf, err_cap,
                               "WebP %.4s sub-chunk %ux%u mismatches VP8X canvas %ux%u",
                               (const char *)sfcc, sw, sh, canvas_w, canvas_h);
                    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                }
            } else if (memcmp(sfcc, "ANMF", 4u) == 0) {
                if (scsz < 16u) {
                    mf_set_err(err_buf, err_cap, "truncated WebP ANMF frame header");
                    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                }
                uint32_t fx = mf_read_le24(spay + 0u) * 2u;
                uint32_t fy = mf_read_le24(spay + 3u) * 2u;
                uint32_t fw = mf_read_le24(spay + 6u) + 1u;
                uint32_t fh = mf_read_le24(spay + 9u) + 1u;
                if (fw > eff_dim || fh > eff_dim) {
                    mf_set_err(err_buf, err_cap,
                               "WebP ANMF frame %ux%u exceeds max_dimension %u", fw, fh, eff_dim);
                    return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
                }
                if ((uint64_t)fx + (uint64_t)fw > (uint64_t)canvas_w ||
                    (uint64_t)fy + (uint64_t)fh > (uint64_t)canvas_h) {
                    mf_set_err(err_buf, err_cap,
                               "WebP ANMF frame (%u,%u %ux%u) exceeds VP8X canvas %ux%u",
                               fx, fy, fw, fh, canvas_w, canvas_h);
                    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                }
                if (++anmf_frames > TRIPI_MFETCH_MAX_ANIM_FRAMES) {
                    mf_set_err(err_buf, err_cap,
                               "WebP ANMF animated frame count exceeds cap (%u)",
                               TRIPI_MFETCH_MAX_ANIM_FRAMES);
                    return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
                }
                uint64_t fpix = (uint64_t)fw * (uint64_t)fh;
                uint64_t charge = (fpix > canvas_pix) ? fpix : canvas_pix;
                if (charge > eff_pix || cum_pixels > eff_pix - charge) {
                    mf_set_err(err_buf, err_cap,
                               "WebP ANMF cumulative decoded pixels exceed max_pixels (%" PRIu64 ")",
                               eff_pix);
                    return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
                }
                cum_pixels += charge;

                /* Validate nested VP8/VP8L sub-chunk inside ANMF frame against frame dims */
                size_t npos = 16u;
                size_t nend = (size_t)scsz;
                uint32_t nchunks = 0u;
                while (npos < nend) {
                    if (++nchunks > 16u || nend - npos < 8u) {
                        mf_set_err(err_buf, err_cap, "malformed nested chunk inside WebP ANMF");
                        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                    }
                    const uint8_t *nfcc = spay + npos;
                    uint32_t ncsz = mf_read_le32(nfcc + 4u);
                    if ((uint64_t)ncsz > (uint64_t)(nend - npos - 8u)) {
                        mf_set_err(err_buf, err_cap, "truncated nested chunk inside WebP ANMF");
                        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                    }
                    const uint8_t *npay = nfcc + 8u;
                    if (memcmp(nfcc, "VP8 ", 4u) == 0 || memcmp(nfcc, "VP8L", 4u) == 0) {
                        uint32_t sw = 0u, sh = 0u;
                        bool ok = (nfcc[3] == 'L') ? mf_parse_webp_vp8l_dims(npay, (size_t)ncsz, &sw, &sh)
                                                   : mf_parse_webp_vp8_dims(npay, (size_t)ncsz, &sw, &sh);
                        if (!ok) {
                            mf_set_err(err_buf, err_cap, "malformed nested WebP ANMF bitstream");
                            return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                        }
                        if (sw > eff_dim || sh > eff_dim || (uint64_t)sw * (uint64_t)sh > eff_pix) {
                            mf_set_err(err_buf, err_cap, "WebP ANMF bitstream exceeds pixel cap");
                            return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
                        }
                        if (sw != fw || sh != fh) {
                            mf_set_err(err_buf, err_cap,
                                       "WebP ANMF bitstream %ux%u mismatches frame %ux%u",
                                       sw, sh, fw, fh);
                            return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                        }
                    }
                    size_t nstep = 8u + (size_t)ncsz + ((size_t)ncsz & 1u);
                    if (nstep > nend - npos) npos = nend;
                    else npos += nstep;
                }
            }

            size_t step = 8u + (size_t)scsz + ((size_t)scsz & 1u);
            if (step > scan_end - pos) pos = scan_end;
            else pos += step;
        }

        *out_w = canvas_w;
        *out_h = canvas_h;
        return TRIPI_MFETCH_OK;
    }
    mf_set_err(err_buf, err_cap, "unrecognized WebP primary chunk");
    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
}

static TriPiMediaFetchError mf_gif_skip_subblocks(const uint8_t *d, size_t len, size_t *pos,
                                                  char *err_buf, size_t err_cap) {
    uint32_t sblks = 0u;
    while (*pos < len) {
        if (++sblks > 65536u) {
            mf_set_err(err_buf, err_cap, "GIF sub-block count exceeds cap");
            return TRIPI_MFETCH_ERR_TOO_LARGE;
        }
        uint8_t slen = d[(*pos)++];
        if (slen == 0u) return TRIPI_MFETCH_OK;
        if ((size_t)slen > len - *pos) {
            mf_set_err(err_buf, err_cap, "truncated GIF data sub-block");
            return TRIPI_MFETCH_ERR_INVALID_MEDIA;
        }
        *pos += (size_t)slen;
    }
    mf_set_err(err_buf, err_cap, "unterminated GIF data sub-block chain");
    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
}

static TriPiMediaFetchError mf_inspect_gif(const uint8_t *d, size_t len,
                                           uint32_t eff_dim, uint64_t eff_pix,
                                           uint32_t *out_w, uint32_t *out_h,
                                           char *err_buf, size_t err_cap) {
    if (len < 10u || (memcmp(d, "GIF87a", 6u) != 0 && memcmp(d, "GIF89a", 6u) != 0)) {
        mf_set_err(err_buf, err_cap, "malformed GIF header");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }
    uint32_t w = (uint32_t)mf_read_le16(d + 6u);
    uint32_t h = (uint32_t)mf_read_le16(d + 8u);
    if (w == 0u || h == 0u) {
        mf_set_err(err_buf, err_cap, "malformed GIF dimensions");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }
    uint64_t canvas_pix = (uint64_t)w * (uint64_t)h;
    if (w > eff_dim || h > eff_dim || canvas_pix > eff_pix) {
        mf_set_err(err_buf, err_cap,
                   "GIF %ux%u (%" PRIu64 " pixels) exceeds cap", w, h, canvas_pix);
        return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
    }

    if (len >= 13u) {
        uint8_t packed = d[10u];
        size_t pos = 13u;
        if ((packed & 0x80u) != 0u) {
            size_t gct_bytes = 3u * (1u << ((packed & 0x07u) + 1u));
            if (gct_bytes > len - pos) {
                mf_set_err(err_buf, err_cap, "truncated GIF global color table");
                return TRIPI_MFETCH_ERR_INVALID_MEDIA;
            }
            pos += gct_bytes;
        }

        uint32_t frames = 0u;
        uint64_t cum_pixels = 0u;
        uint32_t blocks = 0u;
        while (pos < len) {
            if (++blocks > 8192u) {
                mf_set_err(err_buf, err_cap, "GIF block count exceeds cap");
                return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
            }
            uint8_t intro = d[pos++];
            if (intro == 0x3Bu) {
                break; /* GIF Trailer */
            } else if (intro == 0x21u) {
                if (pos >= len) {
                    mf_set_err(err_buf, err_cap, "truncated GIF extension header");
                    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                }
                pos++; /* extension label */
                TriPiMediaFetchError serr = mf_gif_skip_subblocks(d, len, &pos, err_buf, err_cap);
                if (serr != TRIPI_MFETCH_OK) return serr;
            } else if (intro == 0x2Cu) {
                if (len - pos < 9u) {
                    mf_set_err(err_buf, err_cap, "truncated GIF image descriptor");
                    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                }
                uint32_t fw = (uint32_t)mf_read_le16(d + pos + 4u);
                uint32_t fh = (uint32_t)mf_read_le16(d + pos + 6u);
                uint8_t ipacked = d[pos + 8u];
                pos += 9u;
                if (fw == 0u || fh == 0u) {
                    mf_set_err(err_buf, err_cap, "zero-dimension GIF frame");
                    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                }
                if (fw > eff_dim || fh > eff_dim) {
                    mf_set_err(err_buf, err_cap,
                               "GIF frame %ux%u exceeds max_dimension %u", fw, fh, eff_dim);
                    return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
                }
                if (++frames > TRIPI_MFETCH_MAX_ANIM_FRAMES) {
                    mf_set_err(err_buf, err_cap,
                               "animated GIF frame count exceeds cap (%u)",
                               TRIPI_MFETCH_MAX_ANIM_FRAMES);
                    return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
                }
                uint64_t fpix = (uint64_t)fw * (uint64_t)fh;
                uint64_t charge = (fpix > canvas_pix) ? fpix : canvas_pix;
                if (charge > eff_pix || cum_pixels > eff_pix - charge) {
                    mf_set_err(err_buf, err_cap,
                               "animated GIF cumulative decoded pixels exceed max_pixels (%" PRIu64 ")",
                               eff_pix);
                    return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
                }
                cum_pixels += charge;

                if ((ipacked & 0x80u) != 0u) {
                    size_t lct_bytes = 3u * (1u << ((ipacked & 0x07u) + 1u));
                    if (lct_bytes > len - pos) {
                        mf_set_err(err_buf, err_cap, "truncated GIF local color table");
                        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                    }
                    pos += lct_bytes;
                }
                if (pos >= len) {
                    mf_set_err(err_buf, err_cap, "truncated GIF LZW minimum code size");
                    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                }
                uint8_t lzw_min = d[pos++];
                if (lzw_min < 2u || lzw_min > 11u) {
                    mf_set_err(err_buf, err_cap, "invalid GIF LZW minimum code size %u", lzw_min);
                    return TRIPI_MFETCH_ERR_INVALID_MEDIA;
                }
                TriPiMediaFetchError serr = mf_gif_skip_subblocks(d, len, &pos, err_buf, err_cap);
                if (serr != TRIPI_MFETCH_OK) return serr;
            } else {
                mf_set_err(err_buf, err_cap, "unexpected GIF block introducer 0x%02x", intro);
                return TRIPI_MFETCH_ERR_INVALID_MEDIA;
            }
        }
    }

    *out_w = w;
    *out_h = h;
    return TRIPI_MFETCH_OK;
}

static bool mf_parse_bmp_header(const uint8_t *d, size_t len, uint32_t *out_w, uint32_t *out_h) {
    if (len < 26u || d[0] != 'B' || d[1] != 'M') return false;
    uint32_t dib_sz = mf_read_le32(d + 14u);
    if (dib_sz < 40u || len < 26u) return false;
    int32_t sw = (int32_t)mf_read_le32(d + 18u);
    int32_t sh = (int32_t)mf_read_le32(d + 22u);
    if (sw <= 0 || sh == 0 || sh == INT32_MIN) return false;
    *out_w = (uint32_t)sw;
    *out_h = (uint32_t)(sh < 0 ? -sh : sh);
    return true;
}

static bool mf_normalize_mime(const char *ct, char out[TRIPI_MFETCH_MIME_MAX]) {
    if (!ct || ct[0] == '\0') return false;
    size_t flen = strlen(ct);
    const char *semi = (const char *)memchr(ct, ';', flen);
    size_t blen = semi ? (size_t)(semi - ct) : flen;
    size_t s = 0u;
    while (s < blen && (ct[s] == ' ' || ct[s] == '\t')) s++;
    while (blen > s && (ct[blen - 1u] == ' ' || ct[blen - 1u] == '\t')) blen--;
    size_t n = blen - s;
    if (n == 0u || n >= TRIPI_MFETCH_MIME_MAX) return false;
    for (size_t i = 0u; i < n; i++) {
        unsigned char c = (unsigned char)ct[s + i];
        if (c < 0x20u || c >= 0x7Fu) return false;
        out[i] = (char)tolower(c);
    }
    out[n] = '\0';
    if (strcmp(out, "image/jpg") == 0) {
        (void)snprintf(out, TRIPI_MFETCH_MIME_MAX, "image/jpeg");
    }
    return true;
}

TriPiMediaFetchError tripi_media_fetch_inspect_image(const uint8_t *data, size_t len,
                                                     const char *declared_content_type,
                                                     uint32_t allowed_formats,
                                                     uint32_t max_dimension,
                                                     uint64_t max_pixels,
                                                     TriPiMediaImageMeta *out_meta,
                                                     char *err_buf, size_t err_cap) {
    if (out_meta) memset(out_meta, 0, sizeof(*out_meta));
    if (!data || len < 4u) {
        mf_set_err(err_buf, err_cap, "media payload empty or truncated");
        return TRIPI_MFETCH_ERR_INVALID_MEDIA;
    }

    uint32_t eff_fmts = allowed_formats ? allowed_formats : TRIPI_MEDIA_FMT_DEFAULT;
    uint32_t eff_dim  = max_dimension ? max_dimension : TRIPI_MFETCH_DEFAULT_MAX_DIM;
    uint64_t eff_pix  = max_pixels ? max_pixels : TRIPI_MFETCH_DEFAULT_MAX_PIXELS;

    uint32_t fmt = TRIPI_MEDIA_FMT_NONE;
    const char *mime = NULL;
    const char *ext = NULL;
    uint32_t w = 0u, h = 0u;

    if (len >= 8u && data[0] == 0x89u && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        fmt = TRIPI_MEDIA_FMT_PNG;
        mime = "image/png";
        ext = "png";
    } else if (data[0] == 0xFFu && data[1] == 0xD8u) {
        fmt = TRIPI_MEDIA_FMT_JPEG;
        mime = "image/jpeg";
        ext = "jpg";
    } else if (len >= 12u && memcmp(data, "RIFF", 4u) == 0 && memcmp(data + 8u, "WEBP", 4u) == 0) {
        fmt = TRIPI_MEDIA_FMT_WEBP;
        mime = "image/webp";
        ext = "webp";
    } else if (len >= 6u && (memcmp(data, "GIF87a", 6u) == 0 || memcmp(data, "GIF89a", 6u) == 0)) {
        fmt = TRIPI_MEDIA_FMT_GIF;
        mime = "image/gif";
        ext = "gif";
    } else if (data[0] == 'B' && data[1] == 'M') {
        fmt = TRIPI_MEDIA_FMT_BMP;
        mime = "image/bmp";
        ext = "bmp";
    } else {
        mf_set_err(err_buf, err_cap, "unrecognized or disallowed media magic bytes");
        return TRIPI_MFETCH_ERR_MIME_DENIED;
    }

    /* Check format bitmask allowlist and declared Content-Type BEFORE deep inspection */
    if ((eff_fmts & fmt) == 0u) {
        mf_set_err(err_buf, err_cap, "media format '%s' is not enabled in allowlist", mime);
        return TRIPI_MFETCH_ERR_MIME_DENIED;
    }
    if (declared_content_type && declared_content_type[0] != '\0') {
        char norm_ct[TRIPI_MFETCH_MIME_MAX];
        if (!mf_normalize_mime(declared_content_type, norm_ct) || strcmp(norm_ct, mime) != 0) {
            mf_set_err(err_buf, err_cap,
                       "declared Content-Type '%s' does not match detected magic MIME '%s'",
                       declared_content_type, mime);
            return TRIPI_MFETCH_ERR_MIME_DENIED;
        }
    }

    if (fmt == TRIPI_MEDIA_FMT_PNG) {
        TriPiMediaFetchError perr = mf_inspect_png(data, len, eff_dim, eff_pix,
                                                   &w, &h, err_buf, err_cap);
        if (perr != TRIPI_MFETCH_OK) return perr;
    } else if (fmt == TRIPI_MEDIA_FMT_JPEG) {
        if (!mf_parse_jpeg_header(data, len, &w, &h)) {
            mf_set_err(err_buf, err_cap, "malformed JPEG header (missing SOF dimensions)");
            return TRIPI_MFETCH_ERR_INVALID_MEDIA;
        }
    } else if (fmt == TRIPI_MEDIA_FMT_WEBP) {
        TriPiMediaFetchError werr = mf_inspect_webp(data, len, eff_dim, eff_pix,
                                                    &w, &h, err_buf, err_cap);
        if (werr != TRIPI_MFETCH_OK) return werr;
    } else if (fmt == TRIPI_MEDIA_FMT_GIF) {
        TriPiMediaFetchError gerr = mf_inspect_gif(data, len, eff_dim, eff_pix,
                                                   &w, &h, err_buf, err_cap);
        if (gerr != TRIPI_MFETCH_OK) return gerr;
    } else if (fmt == TRIPI_MEDIA_FMT_BMP) {
        if (!mf_parse_bmp_header(data, len, &w, &h)) {
            mf_set_err(err_buf, err_cap, "malformed BMP header");
            return TRIPI_MFETCH_ERR_INVALID_MEDIA;
        }
    }

    /* Enforce dimension & decoded-pixel decompression-bomb cap BEFORE any decode! */
    uint64_t pixels = (uint64_t)w * (uint64_t)h;
    if (w > eff_dim || h > eff_dim || pixels > eff_pix) {
        mf_set_err(err_buf, err_cap,
                   "image %ux%u (%" PRIu64 " pixels) exceeds cap (max_dim=%u, max_pixels=%" PRIu64 ")",
                   w, h, pixels, eff_dim, eff_pix);
        return TRIPI_MFETCH_ERR_PIXEL_LIMIT;
    }

    if (out_meta) {
        out_meta->format_bit = fmt;
        (void)snprintf(out_meta->mime, sizeof(out_meta->mime), "%s", mime);
        (void)snprintf(out_meta->ext, sizeof(out_meta->ext), "%s", ext);
        out_meta->width  = w;
        out_meta->height = h;
        out_meta->pixels = pixels;
    }
    return TRIPI_MFETCH_OK;
}

/* ============================================================================
 * Per-Hop Policy Checks, Header Sanitization & Redirect Resolution
 * ============================================================================ */

static bool mf_port_allowed(const TriPiMediaFetcher *f, uint16_t port) {
    for (size_t i = 0u; i < f->n_allowed_ports; i++) {
        if (f->allowed_ports[i] == port) return true;
    }
    return false;
}

static bool mf_origin_allowed(const TriPiMediaFetcher *f, const TriPiMediaParsedUrl *u) {
    /* Fail closed when allowlist is empty */
    if (f->n_origin_rules == 0u) return false;
    size_t hlen = strlen(u->host);
    for (size_t i = 0u; i < f->n_origin_rules; i++) {
        const MFetchOriginRule *r = &f->origin_rules[i];
        if (r->has_scheme && strcmp(r->scheme, u->scheme) != 0) continue;
        if (r->has_port && r->port != u->port) continue;
        if (r->is_wildcard_subdomain) {
            /* r->host_pattern is ".example.com"; require non-empty prefix label */
            size_t plen = strlen(r->host_pattern);
            if (hlen > plen && strcmp(u->host + hlen - plen, r->host_pattern) == 0) {
                return true;
            }
        } else {
            if (strcmp(u->host, r->host_pattern) == 0) return true;
        }
    }
    return false;
}

/* Strict allowlist of benign non-credential headers that may be forwarded.
 * Guarantees Authorization, X-API-Key, Cookie, Proxy-Authorization, X-Tenant-Id,
 * X-TriPi-Tenant, and any custom auth token are NEVER sent on ANY hop or redirect! */
static bool mf_header_safe_to_forward(const char *name, const char *val) {
    if (!name || !val) return false;
    for (const char *p = name; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c <= 0x20u || c >= 0x7Fu) return false;
    }
    for (const char *p = val; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x20u || c >= 0x7Fu) return false;
    }
    return mf_ascii_ieq_cstr(name, "accept-language") ||
           mf_ascii_ieq_cstr(name, "cache-control");
}

static TriPiMediaFetchError mf_resolve_redirect(const TriPiMediaParsedUrl *cur,
                                                const char *location,
                                                char out_url[TRIPI_MFETCH_MAX_URL_LEN],
                                                char *err_buf, size_t err_cap) {
    if (!location || location[0] == '\0') {
        mf_set_err(err_buf, err_cap, "redirect response missing Location header");
        return TRIPI_MFETCH_ERR_BAD_REDIRECT;
    }
    size_t llen = strlen(location);
    if (llen >= TRIPI_MFETCH_MAX_URL_LEN) {
        mf_set_err(err_buf, err_cap, "redirect Location exceeds max URL length");
        return TRIPI_MFETCH_ERR_BAD_REDIRECT;
    }
    for (size_t i = 0u; i < llen; i++) {
        unsigned char c = (unsigned char)location[i];
        if (c <= 0x20u || c >= 0x7Fu) {
            mf_set_err(err_buf, err_cap, "redirect Location contains invalid character");
            return TRIPI_MFETCH_ERR_BAD_REDIRECT;
        }
    }

    const char *scheme_sep = strstr(location, "://");
    bool has_scheme = false;
    if (scheme_sep && scheme_sep > location && isalpha((unsigned char)location[0])) {
        has_scheme = true;
        for (const char *sp = location + 1; sp < scheme_sep; sp++) {
            unsigned char sc = (unsigned char)*sp;
            if (!isalnum(sc) && sc != '+' && sc != '-' && sc != '.') {
                has_scheme = false;
                break;
            }
        }
    }
    if (has_scheme) {
        (void)snprintf(out_url, TRIPI_MFETCH_MAX_URL_LEN, "%s", location);
        return TRIPI_MFETCH_OK;
    }
    if (llen >= 2u && location[0] == '/' && location[1] == '/') {
        int n = snprintf(out_url, TRIPI_MFETCH_MAX_URL_LEN, "%s:%s", cur->scheme, location);
        if (n <= 0 || (size_t)n >= TRIPI_MFETCH_MAX_URL_LEN) {
            mf_set_err(err_buf, err_cap, "resolved redirect URL overflow");
            return TRIPI_MFETCH_ERR_BAD_REDIRECT;
        }
        return TRIPI_MFETCH_OK;
    }

    char origin[TRIPI_MFETCH_MAX_HOST_LEN + 32u];
    bool default_port = (strcmp(cur->scheme, "https") == 0 && cur->port == 443u) ||
                        (strcmp(cur->scheme, "http") == 0 && cur->port == 80u);
    int on = 0;
    if (cur->is_ipv6_literal) {
        on = default_port ? snprintf(origin, sizeof(origin), "%s://[%s]", cur->scheme, cur->host)
                          : snprintf(origin, sizeof(origin), "%s://[%s]:%u", cur->scheme, cur->host, (unsigned)cur->port);
    } else {
        on = default_port ? snprintf(origin, sizeof(origin), "%s://%s", cur->scheme, cur->host)
                          : snprintf(origin, sizeof(origin), "%s://%s:%u", cur->scheme, cur->host, (unsigned)cur->port);
    }
    if (on <= 0 || (size_t)on >= sizeof(origin)) {
        mf_set_err(err_buf, err_cap, "origin formatting overflow during redirect");
        return TRIPI_MFETCH_ERR_BAD_REDIRECT;
    }

    if (location[0] == '/') {
        int n = snprintf(out_url, TRIPI_MFETCH_MAX_URL_LEN, "%s%s", origin, location);
        if (n <= 0 || (size_t)n >= TRIPI_MFETCH_MAX_URL_LEN) {
            mf_set_err(err_buf, err_cap, "resolved redirect URL overflow");
            return TRIPI_MFETCH_ERR_BAD_REDIRECT;
        }
        return TRIPI_MFETCH_OK;
    }

    const char *q = strchr(cur->path_and_query, '?');
    size_t path_only_len = q ? (size_t)(q - cur->path_and_query) : strlen(cur->path_and_query);

    /* Query-only relative redirect (?foo=bar): preserve full current path (RFC 3986 §5.2.2) */
    if (location[0] == '?') {
        int n = (path_only_len > 0u)
            ? snprintf(out_url, TRIPI_MFETCH_MAX_URL_LEN, "%s%.*s%s",
                       origin, (int)path_only_len, cur->path_and_query, location)
            : snprintf(out_url, TRIPI_MFETCH_MAX_URL_LEN, "%s/%s", origin, location);
        if (n <= 0 || (size_t)n >= TRIPI_MFETCH_MAX_URL_LEN) {
            mf_set_err(err_buf, err_cap, "resolved redirect URL overflow");
            return TRIPI_MFETCH_ERR_BAD_REDIRECT;
        }
        return TRIPI_MFETCH_OK;
    }

    /* Relative path against current hop directory */
    size_t dir_len = path_only_len;
    while (dir_len > 0u && cur->path_and_query[dir_len - 1u] != '/') dir_len--;
    if (dir_len == 0u) {
        int n = snprintf(out_url, TRIPI_MFETCH_MAX_URL_LEN, "%s/%s", origin, location);
        if (n <= 0 || (size_t)n >= TRIPI_MFETCH_MAX_URL_LEN) {
            mf_set_err(err_buf, err_cap, "resolved redirect URL overflow");
            return TRIPI_MFETCH_ERR_BAD_REDIRECT;
        }
        return TRIPI_MFETCH_OK;
    }
    int n = snprintf(out_url, TRIPI_MFETCH_MAX_URL_LEN, "%s%.*s%s",
                     origin, (int)dir_len, cur->path_and_query, location);
    if (n <= 0 || (size_t)n >= TRIPI_MFETCH_MAX_URL_LEN) {
        mf_set_err(err_buf, err_cap, "resolved redirect URL overflow");
        return TRIPI_MFETCH_ERR_BAD_REDIRECT;
    }
    return TRIPI_MFETCH_OK;
}

/* ============================================================================
 * Default POSIX DNS Resolver & Pinned-IP Built-In HTTP/1.1 Transport
 * ============================================================================ */

static int mf_default_resolve_sync(const char *host, uint16_t port,
                                   TriPiMediaResolvedAddr *out_addrs,
                                   size_t max_addrs, size_t *out_count, void *ctx) {
    (void)ctx;
    *out_count = 0u;
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = AI_ADDRCONFIG;

    char port_s[16];
    (void)snprintf(port_s, sizeof(port_s), "%u", (unsigned)port);
    struct addrinfo *res = NULL;
    if (getaddrinfo(host, port_s, &hints, &res) != 0 || !res) {
        return -1;
    }
    size_t cnt = 0u;
    for (struct addrinfo *ai = res; ai != NULL && cnt < max_addrs; ai = ai->ai_next) {
        if (ai->ai_family == AF_INET) {
            const struct sockaddr_in *s4 = (const struct sockaddr_in *)ai->ai_addr;
            if (inet_ntop(AF_INET, &s4->sin_addr, out_addrs[cnt].ip_str,
                          sizeof(out_addrs[cnt].ip_str)) != NULL) {
                out_addrs[cnt].family = AF_INET;
                cnt++;
            }
        } else if (ai->ai_family == AF_INET6) {
            const struct sockaddr_in6 *s6 = (const struct sockaddr_in6 *)ai->ai_addr;
            if (inet_ntop(AF_INET6, &s6->sin6_addr, out_addrs[cnt].ip_str,
                          sizeof(out_addrs[cnt].ip_str)) != NULL) {
                out_addrs[cnt].family = AF_INET6;
                cnt++;
            }
        }
    }
    freeaddrinfo(res);
    *out_count = cnt;
    return cnt > 0u ? 0 : -1;
}

#define TRIPI_MFETCH_MAX_INFLIGHT_DNS_THREADS 16u
static _Atomic uint32_t g_mf_dns_inflight = 0u;

typedef struct {
    pthread_mutex_t        mu;
    pthread_cond_t         cv;
    int                    refcount; /* 2 initially: caller + detached helper thread */
    bool                   done;
    int                    rc;
    char                   host[TRIPI_MFETCH_MAX_HOST_LEN + 1u];
    uint16_t               port;
    size_t                 max_addrs;
    TriPiMediaResolveFn    resolve_fn; /* NULL -> mf_default_resolve_sync */
    void                  *resolve_ctx;
    TriPiMediaResolvedAddr addrs[TRIPI_MFETCH_MAX_RESOLVED_IPS];
    size_t                 count;
} MfDnsTask;

static void mf_dns_task_destroy_unlocked(MfDnsTask *task) {
    pthread_cond_destroy(&task->cv);
    pthread_mutex_destroy(&task->mu);
    free(task);
}

static void *mf_dns_worker_thread(void *arg) {
    MfDnsTask *task = (MfDnsTask *)arg;
    TriPiMediaResolvedAddr local_addrs[TRIPI_MFETCH_MAX_RESOLVED_IPS];
    memset(local_addrs, 0, sizeof(local_addrs));
    size_t local_cnt = 0u;
    TriPiMediaResolveFn fn = task->resolve_fn ? task->resolve_fn : mf_default_resolve_sync;
    int rc = fn(task->host, task->port, local_addrs, task->max_addrs,
                &local_cnt, task->resolve_ctx);
    if (local_cnt > task->max_addrs || local_cnt > TRIPI_MFETCH_MAX_RESOLVED_IPS) {
        rc = -1;
        local_cnt = 0u;
    }

    pthread_mutex_lock(&task->mu);
    if (rc == 0 && local_cnt > 0u) {
        memcpy(task->addrs, local_addrs, local_cnt * sizeof(local_addrs[0]));
        task->count = local_cnt;
        task->rc = 0;
    } else {
        task->count = 0u;
        task->rc = -1;
    }
    task->done = true;
    pthread_cond_signal(&task->cv);
    int rem = --task->refcount;
    pthread_mutex_unlock(&task->mu);

    if (rem == 0) {
        mf_dns_task_destroy_unlocked(task);
    }
    atomic_fetch_sub_explicit(&g_mf_dns_inflight, 1u, memory_order_release);
    return NULL;
}

static TriPiMediaFetchError mf_resolve_bounded_deadline(const char *host, uint16_t port,
                                                        const TriPiMediaFetcher *f,
                                                        double deadline_mono,
                                                        const TriPiMediaCancelToken *cancel_tok,
                                                        TriPiMediaResolveFn resolve_fn_opt,
                                                        void *resolve_ctx_opt,
                                                        TriPiMediaResolvedAddr *out_addrs,
                                                        size_t max_addrs,
                                                        size_t *out_count,
                                                        char *err_buf, size_t err_cap) {
    if (out_count) *out_count = 0u;
    if (!host || host[0] == '\0' || !out_addrs || !out_count || max_addrs == 0u) {
        mf_set_err(err_buf, err_cap, "invalid DNS resolution arguments");
        return TRIPI_MFETCH_ERR_DNS_FAILED;
    }
    size_t hlen = strlen(host);
    if (hlen > TRIPI_MFETCH_MAX_HOST_LEN) {
        mf_set_err(err_buf, err_cap, "hostname exceeds max length");
        return TRIPI_MFETCH_ERR_DNS_FAILED;
    }
    if (tripi_media_cancel_is_set(cancel_tok)) {
        mf_set_err(err_buf, err_cap, "DNS resolution cancelled");
        return TRIPI_MFETCH_ERR_CANCELLED;
    }
    if (mf_now_mono(f) >= deadline_mono) {
        mf_set_err(err_buf, err_cap, "DNS resolution timed out before start");
        return TRIPI_MFETCH_ERR_TIMEOUT;
    }

    MfDnsTask *task = (MfDnsTask *)calloc(1u, sizeof(*task));
    if (!task) {
        mf_set_err(err_buf, err_cap, "out of memory starting DNS worker");
        return TRIPI_MFETCH_ERR_OOM;
    }
    if (pthread_mutex_init(&task->mu, NULL) != 0) {
        free(task);
        mf_set_err(err_buf, err_cap, "failed initializing DNS mutex");
        return TRIPI_MFETCH_ERR_DNS_FAILED;
    }
    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        pthread_mutex_destroy(&task->mu);
        free(task);
        mf_set_err(err_buf, err_cap, "failed initializing DNS condattr");
        return TRIPI_MFETCH_ERR_DNS_FAILED;
    }
    (void)pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    int cv_rc = pthread_cond_init(&task->cv, &cattr);
    pthread_condattr_destroy(&cattr);
    if (cv_rc != 0) {
        pthread_mutex_destroy(&task->mu);
        free(task);
        mf_set_err(err_buf, err_cap, "failed initializing DNS condvar");
        return TRIPI_MFETCH_ERR_DNS_FAILED;
    }

    memcpy(task->host, host, hlen + 1u);
    task->port        = port;
    task->max_addrs   = (max_addrs < TRIPI_MFETCH_MAX_RESOLVED_IPS)
                        ? max_addrs : TRIPI_MFETCH_MAX_RESOLVED_IPS;
    task->resolve_fn  = resolve_fn_opt;
    task->resolve_ctx = resolve_ctx_opt;
    task->refcount    = 2;

    /* Reserve a bounded DNS worker slot before spawning a detached thread. */
    uint32_t cur_inflight = atomic_load_explicit(&g_mf_dns_inflight, memory_order_relaxed);
    for (;;) {
        if (cur_inflight >= TRIPI_MFETCH_MAX_INFLIGHT_DNS_THREADS) {
            mf_dns_task_destroy_unlocked(task);
            mf_set_err(err_buf, err_cap,
                       "DNS resolver concurrency limit reached (%u in-flight)",
                       (unsigned)TRIPI_MFETCH_MAX_INFLIGHT_DNS_THREADS);
            return TRIPI_MFETCH_ERR_TIMEOUT;
        }
        if (atomic_compare_exchange_weak_explicit(
                &g_mf_dns_inflight, &cur_inflight, cur_inflight + 1u,
                memory_order_acq_rel, memory_order_relaxed)) {
            break;
        }
    }

    pthread_attr_t tattr;
    if (pthread_attr_init(&tattr) != 0) {
        atomic_fetch_sub_explicit(&g_mf_dns_inflight, 1u, memory_order_release);
        mf_dns_task_destroy_unlocked(task);
        mf_set_err(err_buf, err_cap, "failed initializing DNS thread attr");
        return TRIPI_MFETCH_ERR_DNS_FAILED;
    }
    (void)pthread_attr_setdetachstate(&tattr, PTHREAD_CREATE_DETACHED);
    pthread_t th;
    int prc = pthread_create(&th, &tattr, mf_dns_worker_thread, task);
    pthread_attr_destroy(&tattr);
    if (prc != 0) {
        atomic_fetch_sub_explicit(&g_mf_dns_inflight, 1u, memory_order_release);
        mf_dns_task_destroy_unlocked(task);
        mf_set_err(err_buf, err_cap, "failed spawning DNS worker thread");
        return TRIPI_MFETCH_ERR_DNS_FAILED;
    }

    TriPiMediaFetchError ret = TRIPI_MFETCH_ERR_DNS_FAILED;
    pthread_mutex_lock(&task->mu);
    for (;;) {
        if (task->done) {
            if (task->rc == 0 && task->count > 0u) {
                memcpy(out_addrs, task->addrs, task->count * sizeof(out_addrs[0]));
                *out_count = task->count;
                ret = TRIPI_MFETCH_OK;
            } else {
                mf_set_err(err_buf, err_cap, "DNS resolution failed for '%s'", host);
                ret = TRIPI_MFETCH_ERR_DNS_FAILED;
            }
            break;
        }
        if (tripi_media_cancel_is_set(cancel_tok)) {
            mf_set_err(err_buf, err_cap, "DNS resolution cancelled for '%s'", host);
            ret = TRIPI_MFETCH_ERR_CANCELLED;
            break;
        }
        double rem_s = deadline_mono - mf_now_mono(f);
        if (rem_s <= 0.0) {
            mf_set_err(err_buf, err_cap, "DNS resolution timed out for '%s'", host);
            ret = TRIPI_MFETCH_ERR_TIMEOUT;
            break;
        }
        uint32_t slice_ms = (uint32_t)(rem_s * 1000.0);
        if (slice_ms > 25u) slice_ms = 25u;
        if (slice_ms < 1u) slice_ms = 1u;

        struct timespec ts;
        if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
            mf_set_err(err_buf, err_cap, "clock_gettime(CLOCK_MONOTONIC) failed");
            ret = TRIPI_MFETCH_ERR_TIMEOUT;
            break;
        }
        ts.tv_sec  += (time_t)(slice_ms / 1000u);
        ts.tv_nsec += (long)(slice_ms % 1000u) * 1000000L;
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec  += 1;
            ts.tv_nsec -= 1000000000L;
        }
        (void)pthread_cond_timedwait(&task->cv, &task->mu, &ts);
    }
    int rem = --task->refcount;
    pthread_mutex_unlock(&task->mu);

    if (rem == 0) {
        mf_dns_task_destroy_unlocked(task);
    }
    return ret;
}

TriPiMediaFetchError tripi_media_fetch_resolve_bounded(const char *host, uint16_t port,
                                                       uint32_t timeout_ms,
                                                       const TriPiMediaCancelToken *cancel_token,
                                                       TriPiMediaResolveFn resolve_fn_opt,
                                                       void *resolve_ctx_opt,
                                                       TriPiMediaResolvedAddr *out_addrs,
                                                       size_t max_addrs,
                                                       size_t *out_count,
                                                       char *err_buf, size_t err_cap) {
    uint32_t eff_ms = timeout_ms ? timeout_ms : TRIPI_MFETCH_DEFAULT_TIMEOUT_MS;
    if (eff_ms > TRIPI_MFETCH_MAX_TIMEOUT_MS) eff_ms = TRIPI_MFETCH_MAX_TIMEOUT_MS;
    double deadline = tripi_mono_sec() + (double)eff_ms * 1e-3;
    return mf_resolve_bounded_deadline(host, port, NULL, deadline, cancel_token,
                                       resolve_fn_opt, resolve_ctx_opt,
                                       out_addrs, max_addrs, out_count,
                                       err_buf, err_cap);
}

static int mf_connect_pinned_ip(const TriPiMediaResolvedAddr *addr, uint16_t port,
                                const TriPiMediaFetcher *f, double deadline_mono,
                                const TriPiMediaCancelToken *cancel_tok,
                                TriPiMediaFetchError *out_err,
                                char *err_buf, size_t err_cap) {
    struct sockaddr_storage ss;
    memset(&ss, 0, sizeof(ss));
    socklen_t slen = 0;

    if (addr->family == AF_INET) {
        struct sockaddr_in *s4 = (struct sockaddr_in *)&ss;
        s4->sin_family = AF_INET;
        s4->sin_port   = htons(port);
        if (inet_pton(AF_INET, addr->ip_str, &s4->sin_addr) != 1) {
            *out_err = TRIPI_MFETCH_ERR_SSRF_BLOCKED;
            mf_set_err(err_buf, err_cap, "invalid pinned IPv4 address");
            return -1;
        }
        slen = (socklen_t)sizeof(*s4);
    } else if (addr->family == AF_INET6) {
        struct sockaddr_in6 *s6 = (struct sockaddr_in6 *)&ss;
        s6->sin6_family = AF_INET6;
        s6->sin6_port   = htons(port);
        if (inet_pton(AF_INET6, addr->ip_str, &s6->sin6_addr) != 1) {
            *out_err = TRIPI_MFETCH_ERR_SSRF_BLOCKED;
            mf_set_err(err_buf, err_cap, "invalid pinned IPv6 address");
            return -1;
        }
        slen = (socklen_t)sizeof(*s6);
    } else {
        *out_err = TRIPI_MFETCH_ERR_SSRF_BLOCKED;
        mf_set_err(err_buf, err_cap, "unsupported address family");
        return -1;
    }

    int fd = socket(addr->family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
        mf_set_err(err_buf, err_cap, "socket() failed: %s", strerror(errno));
        return -1;
    }

    int rc = connect(fd, (const struct sockaddr *)&ss, slen);
    if (rc == 0) return fd;
    if (errno != EINPROGRESS) {
        int saved = errno;
        (void)close(fd);
        *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
        mf_set_err(err_buf, err_cap, "connect() failed: %s", strerror(saved));
        return -1;
    }

    for (;;) {
        if (tripi_media_cancel_is_set(cancel_tok)) {
            (void)close(fd);
            *out_err = TRIPI_MFETCH_ERR_CANCELLED;
            mf_set_err(err_buf, err_cap, "fetch cancelled during connect");
            return -1;
        }
        double rem_s = deadline_mono - mf_now_mono(f);
        if (rem_s <= 0.0) {
            (void)close(fd);
            *out_err = TRIPI_MFETCH_ERR_TIMEOUT;
            mf_set_err(err_buf, err_cap, "fetch timed out during connect");
            return -1;
        }
        int wait_ms = (int)(rem_s * 1000.0);
        if (wait_ms > 100) wait_ms = 100;
        if (wait_ms < 1) wait_ms = 1;

        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            int saved = errno;
            (void)close(fd);
            *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
            mf_set_err(err_buf, err_cap, "poll() failed during connect: %s", strerror(saved));
            return -1;
        }
        if (pr == 0) continue;
        int so_err = 0;
        socklen_t elen = (socklen_t)sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &elen) != 0 || so_err != 0) {
            (void)close(fd);
            *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
            mf_set_err(err_buf, err_cap, "connect failed: %s", strerror(so_err ? so_err : errno));
            return -1;
        }
        return fd;
    }
}

typedef struct {
    int                         fd;
    void                       *tls_conn;
    const TriPiMediaTlsOps     *tls_ops;
    const TriPiMediaFetcher    *f;
    double                      deadline_mono;
    const TriPiMediaCancelToken *cancel_tok;
} MFetchWireConn;

static ssize_t mf_wire_write_all(MFetchWireConn *c, const void *buf, size_t len,
                                 TriPiMediaFetchError *out_err,
                                 char *err_buf, size_t err_cap) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        if (tripi_media_cancel_is_set(c->cancel_tok)) {
            *out_err = TRIPI_MFETCH_ERR_CANCELLED;
            mf_set_err(err_buf, err_cap, "fetch cancelled during request write");
            return -1;
        }
        double rem_s = c->deadline_mono - mf_now_mono(c->f);
        if (rem_s <= 0.0) {
            *out_err = TRIPI_MFETCH_ERR_TIMEOUT;
            mf_set_err(err_buf, err_cap, "fetch timed out during request write");
            return -1;
        }
        uint32_t wait_ms = (uint32_t)(rem_s * 1000.0);
        if (wait_ms > 100u) wait_ms = 100u;
        if (wait_ms < 1u) wait_ms = 1u;

        ssize_t w = -1;
        if (c->tls_conn && c->tls_ops && c->tls_ops->write) {
            errno = 0;
            w = c->tls_ops->write(c->tls_conn, p + off, len - off, wait_ms);
            if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                continue;
            }
            if (w <= 0) {
                *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
                mf_set_err(err_buf, err_cap, "TLS write failed");
                return -1;
            }
        } else {
            struct pollfd pfd = { .fd = c->fd, .events = POLLOUT, .revents = 0 };
            int pr = poll(&pfd, 1, (int)wait_ms);
            if (pr == 0) continue;
            if (pr < 0) {
                if (errno == EINTR) continue;
                *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
                mf_set_err(err_buf, err_cap, "poll write error");
                return -1;
            }
            w = send(c->fd, p + off, len - off, MSG_NOSIGNAL);
            if (w < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
                mf_set_err(err_buf, err_cap, "socket write failed: %s", strerror(errno));
                return -1;
            }
            if (w == 0) {
                *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
                return -1;
            }
        }
        off += (size_t)w;
    }
    return (ssize_t)off;
}

static ssize_t mf_wire_read_some(MFetchWireConn *c, void *buf, size_t cap,
                                 TriPiMediaFetchError *out_err,
                                 char *err_buf, size_t err_cap) {
    for (;;) {
        if (tripi_media_cancel_is_set(c->cancel_tok)) {
            *out_err = TRIPI_MFETCH_ERR_CANCELLED;
            mf_set_err(err_buf, err_cap, "fetch cancelled during response read");
            return -1;
        }
        double rem_s = c->deadline_mono - mf_now_mono(c->f);
        if (rem_s <= 0.0) {
            *out_err = TRIPI_MFETCH_ERR_TIMEOUT;
            mf_set_err(err_buf, err_cap, "fetch timed out during response read");
            return -1;
        }
        uint32_t wait_ms = (uint32_t)(rem_s * 1000.0);
        if (wait_ms > 100u) wait_ms = 100u;
        if (wait_ms < 1u) wait_ms = 1u;

        if (c->tls_conn && c->tls_ops && c->tls_ops->read) {
            errno = 0;
            ssize_t r = c->tls_ops->read(c->tls_conn, buf, cap, wait_ms);
            if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                continue;
            }
            if (r < 0) {
                *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
                mf_set_err(err_buf, err_cap, "TLS read failed");
            }
            return r;
        }
        struct pollfd pfd = { .fd = c->fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, (int)wait_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
            mf_set_err(err_buf, err_cap, "poll read error");
            return -1;
        }
        ssize_t r = recv(c->fd, buf, cap, 0);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            *out_err = TRIPI_MFETCH_ERR_TRANSPORT;
            mf_set_err(err_buf, err_cap, "socket read failed: %s", strerror(errno));
            return -1;
        }
        return r;
    }
}

static bool mf_parse_chunk_size_strict(const char *line, uint64_t *out_size) {
    if (!line || line[0] == '\0') return false;
    size_t pos = 0u;
    size_t digits = 0u;
    uint64_t val = 0u;
    while (line[pos] != '\0') {
        unsigned char c = (unsigned char)line[pos];
        int hv = -1;
        if (c >= '0' && c <= '9') hv = c - '0';
        else if (c >= 'a' && c <= 'f') hv = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') hv = 10 + (c - 'A');
        else break;
        digits++;
        if (digits > 16u || val > (UINT64_MAX >> 4)) return false;
        val = (val << 4) | (uint64_t)hv;
        pos++;
    }
    if (digits == 0u) return false;
    while (line[pos] == ' ' || line[pos] == '\t') pos++;
    if (line[pos] != '\0' && line[pos] != ';') return false;
    *out_size = val;
    return true;
}

TriPiMediaFetchError tripi_media_fetch_parse_response_headers(const uint8_t *hdr_bytes,
                                                              size_t hdr_len,
                                                              TriPiMediaHopResponse *out_resp,
                                                              bool *out_is_chunked,
                                                              char *err_buf, size_t err_cap) {
    if (out_is_chunked) *out_is_chunked = false;
    if (!hdr_bytes || !out_resp || hdr_len < 4u || hdr_len > MFETCH_HDR_BUF_MAX) {
        mf_set_err(err_buf, err_cap, "invalid upstream HTTP response header buffer");
        return TRIPI_MFETCH_ERR_TRANSPORT;
    }
    memset(out_resp, 0, sizeof(*out_resp));

    if (memcmp(hdr_bytes + hdr_len - 4u, "\r\n\r\n", 4u) != 0) {
        mf_set_err(err_buf, err_cap, "unterminated upstream HTTP response header block");
        return TRIPI_MFETCH_ERR_TRANSPORT;
    }

    /* Strictly reject embedded NUL bytes anywhere in response headers */
    if (memchr(hdr_bytes, '\0', hdr_len) != NULL) {
        mf_set_err(err_buf, err_cap, "embedded NUL byte in upstream HTTP response headers");
        return TRIPI_MFETCH_ERR_TRANSPORT;
    }

    const uint8_t *first_crlf = (const uint8_t *)memmem(hdr_bytes, hdr_len, "\r\n", 2u);
    if (!first_crlf) {
        mf_set_err(err_buf, err_cap, "malformed upstream HTTP status line");
        return TRIPI_MFETCH_ERR_TRANSPORT;
    }
    size_t slen = (size_t)(first_crlf - hdr_bytes);
    if (memchr(hdr_bytes, '\r', slen) != NULL || memchr(hdr_bytes, '\n', slen) != NULL) {
        mf_set_err(err_buf, err_cap, "bare CR/LF in upstream HTTP status line");
        return TRIPI_MFETCH_ERR_TRANSPORT;
    }
    if (slen < 12u || memcmp(hdr_bytes, "HTTP/1.", 7u) != 0 ||
        (hdr_bytes[7] != '0' && hdr_bytes[7] != '1') || hdr_bytes[8] != ' ' ||
        !isdigit(hdr_bytes[9]) || !isdigit(hdr_bytes[10]) || !isdigit(hdr_bytes[11]) ||
        (slen > 12u && hdr_bytes[12] != ' ')) {
        mf_set_err(err_buf, err_cap, "malformed upstream HTTP/1.x status line");
        return TRIPI_MFETCH_ERR_TRANSPORT;
    }
    for (size_t i = 12u; i < slen; i++) {
        uint8_t c = hdr_bytes[i];
        if ((c < 0x20u && c != '\t') || c == 0x7Fu) {
            mf_set_err(err_buf, err_cap, "control character in upstream HTTP status phrase");
            return TRIPI_MFETCH_ERR_TRANSPORT;
        }
    }
    out_resp->http_status = (hdr_bytes[9] - '0') * 100 +
                            (hdr_bytes[10] - '0') * 10 +
                            (hdr_bytes[11] - '0');

    bool is_chunked = false;
    bool saw_cl = false;
    bool saw_te = false;
    bool saw_loc = false;
    bool saw_ct = false;

    const uint8_t *cur = first_crlf + 2u;
    const uint8_t *end_hdrs = hdr_bytes + hdr_len - 2u; /* Points to final "\r\n" */

    while (cur < end_hdrs) {
        size_t rem = (size_t)(end_hdrs - cur);
        const uint8_t *eol = (const uint8_t *)memmem(cur, rem, "\r\n", 2u);
        if (!eol) {
            mf_set_err(err_buf, err_cap, "malformed upstream HTTP header line ending");
            return TRIPI_MFETCH_ERR_TRANSPORT;
        }
        size_t line_len = (size_t)(eol - cur);
        if (line_len == 0u) break;
        if (memchr(cur, '\r', line_len) != NULL || memchr(cur, '\n', line_len) != NULL) {
            mf_set_err(err_buf, err_cap, "bare CR/LF inside upstream HTTP header line");
            return TRIPI_MFETCH_ERR_TRANSPORT;
        }
        if (cur[0] == ' ' || cur[0] == '\t') {
            mf_set_err(err_buf, err_cap, "obsolete line folding (obs-fold) rejected");
            return TRIPI_MFETCH_ERR_TRANSPORT;
        }

        const uint8_t *colon = (const uint8_t *)memchr(cur, ':', line_len);
        if (!colon || colon == cur) {
            mf_set_err(err_buf, err_cap, "malformed upstream HTTP header (missing colon)");
            return TRIPI_MFETCH_ERR_TRANSPORT;
        }
        size_t nlen = (size_t)(colon - cur);
        for (size_t i = 0u; i < nlen; i++) {
            uint8_t c = cur[i];
            if (c <= 0x20u || c >= 0x7Fu) {
                mf_set_err(err_buf, err_cap, "invalid character in upstream HTTP header name");
                return TRIPI_MFETCH_ERR_TRANSPORT;
            }
        }

        const uint8_t *vp = colon + 1u;
        const uint8_t *ve = eol;
        while (vp < ve && (*vp == ' ' || *vp == '\t')) vp++;
        while (ve > vp && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
        size_t vlen = (size_t)(ve - vp);
        for (size_t i = 0u; i < vlen; i++) {
            uint8_t c = vp[i];
            if ((c < 0x20u && c != '\t') || c == 0x7Fu) {
                mf_set_err(err_buf, err_cap, "control character in upstream HTTP header value");
                return TRIPI_MFETCH_ERR_TRANSPORT;
            }
        }

        if (mf_ascii_ieq((const char *)cur, nlen, "location")) {
            if (saw_loc) {
                mf_set_err(err_buf, err_cap, "duplicate Location header in upstream response");
                return TRIPI_MFETCH_ERR_BAD_REDIRECT;
            }
            if (vlen >= sizeof(out_resp->location)) {
                mf_set_err(err_buf, err_cap, "upstream Location header exceeds max URL length");
                return TRIPI_MFETCH_ERR_BAD_REDIRECT;
            }
            memcpy(out_resp->location, vp, vlen);
            out_resp->location[vlen] = '\0';
            saw_loc = true;
        } else if (mf_ascii_ieq((const char *)cur, nlen, "content-type")) {
            if (saw_ct) {
                mf_set_err(err_buf, err_cap, "duplicate Content-Type header in upstream response");
                return TRIPI_MFETCH_ERR_TRANSPORT;
            }
            const uint8_t *semi = (const uint8_t *)memchr(vp, ';', vlen);
            size_t base_len = semi ? (size_t)(semi - vp) : vlen;
            if (base_len >= sizeof(out_resp->content_type)) {
                mf_set_err(err_buf, err_cap, "upstream Content-Type exceeds buffer");
                return TRIPI_MFETCH_ERR_TRANSPORT;
            }
            size_t cl = (vlen < sizeof(out_resp->content_type) - 1u)
                        ? vlen : (sizeof(out_resp->content_type) - 1u);
            memcpy(out_resp->content_type, vp, cl);
            out_resp->content_type[cl] = '\0';
            saw_ct = true;
        } else if (mf_ascii_ieq((const char *)cur, nlen, "content-length")) {
            if (saw_cl) {
                mf_set_err(err_buf, err_cap, "duplicate Content-Length header in upstream response");
                return TRIPI_MFETCH_ERR_TRANSPORT;
            }
            char clbuf[32];
            if (vlen == 0u || vlen >= sizeof(clbuf)) {
                mf_set_err(err_buf, err_cap, "invalid Content-Length header in upstream response");
                return TRIPI_MFETCH_ERR_TRANSPORT;
            }
            memcpy(clbuf, vp, vlen);
            clbuf[vlen] = '\0';
            uint64_t clv = 0u;
            if (!mf_parse_u64_strict(clbuf, &clv)) {
                mf_set_err(err_buf, err_cap, "non-numeric Content-Length header in upstream response");
                return TRIPI_MFETCH_ERR_TRANSPORT;
            }
            out_resp->has_content_length = true;
            out_resp->content_length = clv;
            saw_cl = true;
        } else if (mf_ascii_ieq((const char *)cur, nlen, "transfer-encoding")) {
            if (saw_te) {
                mf_set_err(err_buf, err_cap, "duplicate Transfer-Encoding header in upstream response");
                return TRIPI_MFETCH_ERR_TRANSPORT;
            }
            if (!mf_ascii_ieq((const char *)vp, vlen, "chunked")) {
                mf_set_err(err_buf, err_cap, "unsupported non-standard Transfer-Encoding in upstream response");
                return TRIPI_MFETCH_ERR_TRANSPORT;
            }
            is_chunked = true;
            saw_te = true;
        }

        cur = eol + 2u;
    }

    if (out_resp->has_content_length && is_chunked) {
        mf_set_err(err_buf, err_cap, "ambiguous Content-Length and Transfer-Encoding response");
        return TRIPI_MFETCH_ERR_TRANSPORT;
    }

    if (out_is_chunked) *out_is_chunked = is_chunked;
    return TRIPI_MFETCH_OK;
}

typedef struct {
    TriPiTransport tp;
} MfTriPiTlsWrap;

static int mf_tripi_tls_connect_verified(int fd, const char *sni_host, const char *ca_path,
                                         uint32_t timeout_ms, void **out_tls_conn,
                                         char *err_buf, size_t err_cap, void *ctx) {
    (void)ctx;
    if (out_tls_conn) *out_tls_conn = NULL;
    if (!mf_tripi_tls_linked() || fd < 0 || !sni_host || sni_host[0] == '\0' || !out_tls_conn) {
        mf_set_err(err_buf, err_cap, "tripi_tls verified client unavailable or missing original hostname");
        return -1;
    }

    TriPiTlsClientConfig tcfg;
    tripi_tls_client_config_default(&tcfg);
    /* Always pass original URL authority hostname so tripi_tls sets SNI + SSL_set1_host()
     * against the requested host even though fd is connected to a pre-resolved pinned IP. */
    tcfg.server_name          = sni_host;
    tcfg.ca_path              = (ca_path && ca_path[0] != '\0') ? ca_path : NULL;
    tcfg.verify_peer          = true;
    tcfg.min_version          = TRIPI_TLS_VER_1_2;
    tcfg.alpn_http11          = true;
    tcfg.handshake_timeout_ms = timeout_ms ? timeout_ms : TRIPI_TLS_DEFAULT_HANDSHAKE_TIMEOUT_MS;

    TriPiTlsConn *conn = NULL;
    TriPiTlsError terr = tripi_tls_client_connect(&tcfg, fd, /*owns_fd=*/false,
                                                  NULL, -1, &conn, err_buf, err_cap);
    if (terr != TRIPI_TLS_OK || !conn) {
        if (err_buf && err_cap > 0u && err_buf[0] == '\0') {
            mf_set_err(err_buf, err_cap, "TLS handshake failed: %s",
                       tripi_tls_error_str ? tripi_tls_error_str(terr) : "tls_error");
        }
        return -1;
    }

    MfTriPiTlsWrap *w = (MfTriPiTlsWrap *)calloc(1u, sizeof(*w));
    if (!w) {
        tripi_tls_conn_destroy(conn);
        mf_set_err(err_buf, err_cap, "OOM allocating TLS transport wrapper");
        return -1;
    }
    if (tripi_transport_init_tls(&w->tp, conn, /*owns_conn=*/true) != 0) {
        tripi_tls_conn_destroy(conn);
        free(w);
        mf_set_err(err_buf, err_cap, "failed initializing TLS transport");
        return -1;
    }
    *out_tls_conn = w;
    return 0;
}

static ssize_t mf_tripi_tls_read(void *tls_conn, void *buf, size_t len, uint32_t timeout_ms) {
    MfTriPiTlsWrap *w = (MfTriPiTlsWrap *)tls_conn;
    if (!w) { errno = EINVAL; return -1; }
    TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
    int tms = (timeout_ms > (uint32_t)INT_MAX) ? INT_MAX : (int)timeout_ms;
    ssize_t n = tripi_transport_read(&w->tp, buf, len, tms, &st);
    if (n > 0) return n;
    if (n == 0 || st == TRIPI_TP_IO_EOF) return 0;
    if (st == TRIPI_TP_IO_TIMEOUT || st == TRIPI_TP_IO_WOULD_BLOCK || st == TRIPI_TP_IO_WANT_WRITE) {
        errno = EAGAIN;
        return -1;
    }
    errno = EIO;
    return -1;
}

static ssize_t mf_tripi_tls_write(void *tls_conn, const void *buf, size_t len, uint32_t timeout_ms) {
    MfTriPiTlsWrap *w = (MfTriPiTlsWrap *)tls_conn;
    if (!w) { errno = EINVAL; return -1; }
    TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
    int tms = (timeout_ms > (uint32_t)INT_MAX) ? INT_MAX : (int)timeout_ms;
    ssize_t n = tripi_transport_write(&w->tp, buf, len, tms, &st);
    if (n > 0) return n;
    if (st == TRIPI_TP_IO_TIMEOUT || st == TRIPI_TP_IO_WOULD_BLOCK || st == TRIPI_TP_IO_WANT_WRITE) {
        errno = EAGAIN;
        return -1;
    }
    errno = EIO;
    return -1;
}

static void mf_tripi_tls_close(void *tls_conn) {
    MfTriPiTlsWrap *w = (MfTriPiTlsWrap *)tls_conn;
    if (!w) return;
    (void)tripi_transport_shutdown(&w->tp, 100);
    tripi_transport_destroy(&w->tp);
    free(w);
}

int tripi_media_fetch_default_tls_ops(TriPiMediaTlsOps *out_ops) {
    if (!out_ops) return -1;
    memset(out_ops, 0, sizeof(*out_ops));
    if (!mf_tripi_tls_linked()) return -1;
    out_ops->connect_verified = mf_tripi_tls_connect_verified;
    out_ops->read             = mf_tripi_tls_read;
    out_ops->write            = mf_tripi_tls_write;
    out_ops->close            = mf_tripi_tls_close;
    out_ops->ctx              = NULL;
    return 0;
}

static TriPiMediaFetchError mf_builtin_transport_hop(const TriPiMediaFetcher *f,
                                                     double deadline_mono,
                                                     const TriPiMediaHopRequest *hop_req,
                                                     TriPiMediaHopResponse *out_resp,
                                                     TriPiMediaBodySinkFn sink_fn,
                                                     void *sink_ctx,
                                                     char *err_buf, size_t err_cap) {
    bool is_https = (strcmp(hop_req->parsed.scheme, "https") == 0);
    TriPiMediaTlsOps builtin_tls;
    const TriPiMediaTlsOps *eff_tls_ops = NULL;
    if (is_https) {
        if (f->hooks.tls_ops.connect_verified && f->hooks.tls_ops.read &&
            f->hooks.tls_ops.write && f->hooks.tls_ops.close) {
            eff_tls_ops = &f->hooks.tls_ops;
        } else if (tripi_media_fetch_default_tls_ops(&builtin_tls) == 0) {
            eff_tls_ops = &builtin_tls;
        } else {
            mf_set_err(err_buf, err_cap,
                       "verified TLS transport ops required for https:// fetch (no plaintext downgrade)");
            return TRIPI_MFETCH_ERR_TLS_REQUIRED;
        }
        if (hop_req->parsed.host[0] == '\0') {
            mf_set_err(err_buf, err_cap, "missing original URL hostname for TLS SNI/host verification");
            return TRIPI_MFETCH_ERR_INVALID_URL;
        }
    }

    TriPiMediaFetchError err = TRIPI_MFETCH_OK;
    int fd = -1;
    if (f->hooks.connect_pinned_fn) {
        double rem_s = deadline_mono - mf_now_mono(f);
        if (rem_s <= 0.0) {
            mf_set_err(err_buf, err_cap, "fetch timed out before connect");
            return TRIPI_MFETCH_ERR_TIMEOUT;
        }
        uint32_t rem_ms = (uint32_t)(rem_s * 1000.0);
        if (rem_ms < 1u) rem_ms = 1u;
        fd = f->hooks.connect_pinned_fn(&hop_req->pinned_addr, hop_req->parsed.port,
                                        rem_ms, hop_req->cancel_token,
                                        err_buf, err_cap, f->hooks.ctx);
        if (fd < 0) return TRIPI_MFETCH_ERR_TRANSPORT;
    } else {
        fd = mf_connect_pinned_ip(&hop_req->pinned_addr, hop_req->parsed.port,
                                  f, deadline_mono, hop_req->cancel_token,
                                  &err, err_buf, err_cap);
        if (fd < 0) return err;
    }

    void *tls_conn = NULL;
    if (is_https) {
        double rem_s = deadline_mono - mf_now_mono(f);
        if (rem_s <= 0.0) {
            (void)close(fd);
            mf_set_err(err_buf, err_cap, "fetch timed out before TLS handshake");
            return TRIPI_MFETCH_ERR_TIMEOUT;
        }
        uint32_t rem_ms = (uint32_t)(rem_s * 1000.0);
        if (rem_ms < 1u) rem_ms = 1u;
        const char *ca = f->ca_bundle_path[0] ? f->ca_bundle_path : NULL;
        /* Pass original URL hostname (hop_req->parsed.host), NEVER hop_req->pinned_addr.ip_str! */
        if (eff_tls_ops->connect_verified(fd, hop_req->parsed.host, ca, rem_ms,
                                          &tls_conn, err_buf, err_cap,
                                          eff_tls_ops->ctx) != 0 || !tls_conn) {
            (void)close(fd);
            return TRIPI_MFETCH_ERR_TRANSPORT;
        }
    }

    MFetchWireConn conn = {
        .fd = fd,
        .tls_conn = tls_conn,
        .tls_ops = is_https ? eff_tls_ops : NULL,
        .f = f,
        .deadline_mono = deadline_mono,
        .cancel_tok = hop_req->cancel_token,
    };

    /* Format strict HTTP/1.1 GET request with ZERO inherited credentials */
    char req_buf[8192];
    bool def_port = (is_https && hop_req->parsed.port == 443u) ||
                    (!is_https && hop_req->parsed.port == 80u);
    int pos = 0;
    if (hop_req->parsed.is_ipv6_literal) {
        pos = def_port
            ? snprintf(req_buf, sizeof(req_buf),
                       "GET %s HTTP/1.1\r\nHost: [%s]\r\nConnection: close\r\n",
                       hop_req->parsed.path_and_query, hop_req->parsed.host)
            : snprintf(req_buf, sizeof(req_buf),
                       "GET %s HTTP/1.1\r\nHost: [%s]:%u\r\nConnection: close\r\n",
                       hop_req->parsed.path_and_query, hop_req->parsed.host,
                       (unsigned)hop_req->parsed.port);
    } else {
        pos = def_port
            ? snprintf(req_buf, sizeof(req_buf),
                       "GET %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n",
                       hop_req->parsed.path_and_query, hop_req->parsed.host)
            : snprintf(req_buf, sizeof(req_buf),
                       "GET %s HTTP/1.1\r\nHost: %s:%u\r\nConnection: close\r\n",
                       hop_req->parsed.path_and_query, hop_req->parsed.host,
                       (unsigned)hop_req->parsed.port);
    }
    for (size_t i = 0u; i < hop_req->n_headers && pos > 0 && (size_t)pos < sizeof(req_buf); i++) {
        int add = snprintf(req_buf + pos, sizeof(req_buf) - (size_t)pos, "%s: %s\r\n",
                           hop_req->headers[i].name, hop_req->headers[i].value);
        if (add < 0) { pos = -1; break; }
        pos += add;
    }
    if (pos <= 0 || (size_t)pos + 3u >= sizeof(req_buf)) {
        if (tls_conn) eff_tls_ops->close(tls_conn);
        (void)close(fd);
        mf_set_err(err_buf, err_cap, "outbound HTTP request overflow");
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }
    req_buf[pos++] = '\r';
    req_buf[pos++] = '\n';
    req_buf[pos] = '\0';

    if (mf_wire_write_all(&conn, req_buf, (size_t)pos, &err, err_buf, err_cap) < 0) {
        if (tls_conn) eff_tls_ops->close(tls_conn);
        (void)close(fd);
        return err;
    }

    /* Read response headers (capped at 32 KiB) */
    uint8_t *hbuf = (uint8_t *)malloc(MFETCH_HDR_BUF_MAX + 1u);
    if (!hbuf) {
        if (tls_conn) eff_tls_ops->close(tls_conn);
        (void)close(fd);
        return TRIPI_MFETCH_ERR_OOM;
    }
    size_t hlen = 0u;
    size_t hdr_end = 0u;
    while (hdr_end == 0u) {
        if (hlen >= MFETCH_HDR_BUF_MAX) {
            free(hbuf);
            if (tls_conn) eff_tls_ops->close(tls_conn);
            (void)close(fd);
            mf_set_err(err_buf, err_cap, "upstream HTTP response headers exceed 32 KiB");
            return TRIPI_MFETCH_ERR_TRANSPORT;
        }
        ssize_t r = mf_wire_read_some(&conn, hbuf + hlen, MFETCH_HDR_BUF_MAX - hlen,
                                      &err, err_buf, err_cap);
        if (r < 0) {
            free(hbuf);
            if (tls_conn) eff_tls_ops->close(tls_conn);
            (void)close(fd);
            return err;
        }
        if (r == 0) {
            free(hbuf);
            if (tls_conn) eff_tls_ops->close(tls_conn);
            (void)close(fd);
            mf_set_err(err_buf, err_cap, "upstream closed connection before end of headers");
            return TRIPI_MFETCH_ERR_TRANSPORT;
        }
        hlen += (size_t)r;
        const uint8_t *end_marker = (const uint8_t *)memmem(hbuf, hlen, "\r\n\r\n", 4u);
        if (end_marker) {
            hdr_end = (size_t)(end_marker - hbuf) + 4u;
        }
    }

    bool is_chunked = false;
    TriPiMediaFetchError herr = tripi_media_fetch_parse_response_headers(
        hbuf, hdr_end, out_resp, &is_chunked, err_buf, err_cap);
    if (herr != TRIPI_MFETCH_OK) {
        free(hbuf);
        if (tls_conn) eff_tls_ops->close(tls_conn);
        (void)close(fd);
        return herr;
    }

    /* Do not download redirect bodies or non-200 error bodies */
    if (out_resp->http_status != 200) {
        free(hbuf);
        if (tls_conn) eff_tls_ops->close(tls_conn);
        (void)close(fd);
        return TRIPI_MFETCH_OK;
    }
    if (out_resp->has_content_length && out_resp->content_length > hop_req->max_bytes) {
        free(hbuf);
        if (tls_conn) eff_tls_ops->close(tls_conn);
        (void)close(fd);
        mf_set_err(err_buf, err_cap,
                   "declared Content-Length %" PRIu64 " exceeds max_bytes %zu",
                   out_resp->content_length, hop_req->max_bytes);
        return TRIPI_MFETCH_ERR_TOO_LARGE;
    }

    /* Stream remaining body bytes into sink_fn */
    TriPiMediaFetchError body_err = TRIPI_MFETCH_OK;
    if (!is_chunked) {
        uint64_t got = 0u;
        if (hlen > hdr_end) {
            size_t extra = hlen - hdr_end;
            body_err = sink_fn(hbuf + hdr_end, extra, sink_ctx);
            got += (uint64_t)extra;
        }
        uint8_t io_buf[16384];
        while (body_err == TRIPI_MFETCH_OK) {
            if (out_resp->has_content_length && got >= out_resp->content_length) break;
            ssize_t r = mf_wire_read_some(&conn, io_buf, sizeof(io_buf), &err, err_buf, err_cap);
            if (r < 0) { body_err = err; break; }
            if (r == 0) break;
            body_err = sink_fn(io_buf, (size_t)r, sink_ctx);
            got += (uint64_t)r;
        }
        if (body_err == TRIPI_MFETCH_OK && out_resp->has_content_length &&
            got != out_resp->content_length) {
            mf_set_err(err_buf, err_cap, "truncated upstream body");
            body_err = TRIPI_MFETCH_ERR_TRANSPORT;
        }
    } else {
        /* Bounded streaming chunked decoder (cbuf sized to MFETCH_HDR_BUF_MAX so
         * excess body bytes already read in hbuf are NEVER truncated). */
        uint8_t *cbuf = (uint8_t *)malloc(MFETCH_HDR_BUF_MAX);
        if (!cbuf) {
            free(hbuf);
            if (tls_conn) eff_tls_ops->close(tls_conn);
            (void)close(fd);
            return TRIPI_MFETCH_ERR_OOM;
        }
        size_t clen = 0u;
        size_t cpos = 0u;
        if (hlen > hdr_end) {
            size_t extra = hlen - hdr_end;
            memcpy(cbuf, hbuf + hdr_end, extra);
            clen = extra;
        }
        bool done = false;
        while (!done && body_err == TRIPI_MFETCH_OK) {
            /* Read chunk-size line ending in \r\n */
            char sline[128];
            size_t sl = 0u;
            bool got_crlf = false;
            while (!got_crlf) {
                if (cpos == clen) {
                    ssize_t r = mf_wire_read_some(&conn, cbuf, MFETCH_HDR_BUF_MAX, &err, err_buf, err_cap);
                    if (r <= 0) { body_err = (r < 0) ? err : TRIPI_MFETCH_ERR_TRANSPORT; break; }
                    clen = (size_t)r;
                    cpos = 0u;
                }
                char ch = (char)cbuf[cpos++];
                if (ch == '\n' && sl > 0u && sline[sl - 1u] == '\r') {
                    sline[sl - 1u] = '\0';
                    got_crlf = true;
                    break;
                }
                if (sl + 1u >= sizeof(sline)) { body_err = TRIPI_MFETCH_ERR_TRANSPORT; break; }
                sline[sl++] = ch;
            }
            if (body_err != TRIPI_MFETCH_OK) break;
            uint64_t csz = 0u;
            if (!mf_parse_chunk_size_strict(sline, &csz)) {
                mf_set_err(err_buf, err_cap, "malformed chunked transfer-encoding size line");
                body_err = TRIPI_MFETCH_ERR_TRANSPORT;
                break;
            }
            if (csz == 0u) { done = true; break; }
            uint64_t rem_chunk = csz;
            while (rem_chunk > 0u && body_err == TRIPI_MFETCH_OK) {
                if (cpos == clen) {
                    ssize_t r = mf_wire_read_some(&conn, cbuf, MFETCH_HDR_BUF_MAX, &err, err_buf, err_cap);
                    if (r <= 0) { body_err = (r < 0) ? err : TRIPI_MFETCH_ERR_TRANSPORT; break; }
                    clen = (size_t)r;
                    cpos = 0u;
                }
                size_t avail = clen - cpos;
                size_t take = rem_chunk < (uint64_t)avail ? (size_t)rem_chunk : avail;
                body_err = sink_fn(cbuf + cpos, take, sink_ctx);
                cpos += take;
                rem_chunk -= (uint64_t)take;
            }
            /* Consume trailing \r\n */
            for (int k = 0; k < 2 && body_err == TRIPI_MFETCH_OK; k++) {
                if (cpos == clen) {
                    ssize_t r = mf_wire_read_some(&conn, cbuf, MFETCH_HDR_BUF_MAX, &err, err_buf, err_cap);
                    if (r <= 0) { body_err = (r < 0) ? err : TRIPI_MFETCH_ERR_TRANSPORT; break; }
                    clen = (size_t)r;
                    cpos = 0u;
                }
                uint8_t expect = (k == 0) ? '\r' : '\n';
                if (cbuf[cpos++] != expect) { body_err = TRIPI_MFETCH_ERR_TRANSPORT; break; }
            }
        }
        free(cbuf);
    }

    free(hbuf);
    if (tls_conn) eff_tls_ops->close(tls_conn);
    (void)close(fd);
    return body_err;
}

/* ============================================================================
 * Guarded Multi-Hop Fetch Orchestrator
 * ============================================================================ */

typedef struct {
    const TriPiMediaFetcher     *f;
    double                       deadline_mono;
    const TriPiMediaCancelToken *cancel_tok;
    size_t                       max_bytes;
    uint8_t                     *buf;
    size_t                       len;
    size_t                       cap;
    char                        *err_buf;
    size_t                       err_cap;
} MFetchBodyAcc;

static TriPiMediaFetchError mf_body_sink(const uint8_t *chunk, size_t len, void *ctx) {
    MFetchBodyAcc *acc = (MFetchBodyAcc *)ctx;
    if (tripi_media_cancel_is_set(acc->cancel_tok)) {
        mf_set_err(acc->err_buf, acc->err_cap, "remote media fetch cancelled");
        return TRIPI_MFETCH_ERR_CANCELLED;
    }
    if (mf_now_mono(acc->f) >= acc->deadline_mono) {
        mf_set_err(acc->err_buf, acc->err_cap, "remote media fetch deadline exceeded");
        return TRIPI_MFETCH_ERR_TIMEOUT;
    }
    if (len == 0u) return TRIPI_MFETCH_OK;
    if (len > acc->max_bytes || acc->len > acc->max_bytes - len) {
        mf_set_err(acc->err_buf, acc->err_cap,
                   "downloaded media exceeds max_bytes limit (%zu)", acc->max_bytes);
        return TRIPI_MFETCH_ERR_TOO_LARGE;
    }
    size_t need = acc->len + len;
    if (need > acc->cap) {
        size_t ncap = acc->cap ? acc->cap * 2u : 16384u;
        while (ncap < need) {
            if (ncap > acc->max_bytes / 2u) { ncap = acc->max_bytes; break; }
            ncap *= 2u;
        }
        if (ncap > acc->max_bytes) ncap = acc->max_bytes;
        uint8_t *nb = (uint8_t *)realloc(acc->buf, ncap);
        if (!nb) {
            mf_set_err(acc->err_buf, acc->err_cap, "out of memory buffering media");
            return TRIPI_MFETCH_ERR_OOM;
        }
        acc->buf = nb;
        acc->cap = ncap;
    }
    memcpy(acc->buf + acc->len, chunk, len);
    acc->len += len;
    return TRIPI_MFETCH_OK;
}

static bool mf_status_is_redirect(int st) {
    return st == 301 || st == 302 || st == 303 || st == 307 || st == 308;
}

TriPiMediaFetchError tripi_media_fetch(TriPiMediaFetcher *fetcher,
                                       const TriPiMediaFetchRequest *req,
                                       TriPiMediaFetchResult *out_res,
                                       char *err_buf, size_t err_cap) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!fetcher || !req || !out_res || !req->url) {
        mf_set_err(err_buf, err_cap, "invalid media fetch arguments");
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }

    /* 1. Local-path guard check BEFORE remote fetch logic */
    TriPiMediaRefKind rk = tripi_media_fetch_classify_ref(req->url);
    if (rk == TRIPI_MEDIA_REF_LOCAL_PATH) {
        mf_set_err(err_buf, err_cap,
                   "local paths and file:// URIs cannot be fetched through remote media fetcher");
        return TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED;
    }
    if (rk != TRIPI_MEDIA_REF_REMOTE_HTTP) {
        mf_set_err(err_buf, err_cap, "unsupported remote media URL scheme");
        return TRIPI_MFETCH_ERR_SCHEME_DENIED;
    }

    /* 2. Fail closed when remote media fetch is OFF (strictly default OFF!) */
    if (!fetcher->enabled) {
        mf_set_err(err_buf, err_cap, "remote media fetch is disabled by default");
        return TRIPI_MFETCH_ERR_DISABLED;
    }

    double start_mono = mf_now_mono(fetcher);
    uint32_t eff_timeout_ms = fetcher->timeout_ms;
    if (req->timeout_ms_override > 0u && req->timeout_ms_override < eff_timeout_ms) {
        eff_timeout_ms = req->timeout_ms_override;
    }
    double deadline_mono = start_mono + (double)eff_timeout_ms * 1e-3;

    size_t eff_max_bytes = fetcher->max_bytes;
    if (req->max_bytes_override > 0u && req->max_bytes_override < eff_max_bytes) {
        eff_max_bytes = req->max_bytes_override;
    }

    char cur_url[TRIPI_MFETCH_MAX_URL_LEN];
    size_t init_ulen = strlen(req->url);
    if (init_ulen == 0u || init_ulen >= sizeof(cur_url)) {
        mf_set_err(err_buf, err_cap, "URL empty or exceeds max length");
        return TRIPI_MFETCH_ERR_INVALID_URL;
    }
    memcpy(cur_url, req->url, init_ulen + 1u);

    /* 3. Per-hop validation & fetch loop (hop 0 .. max_redirects) */
    for (uint32_t hop = 0u; ; hop++) {
        if (tripi_media_cancel_is_set(req->cancel_token)) {
            mf_set_err(err_buf, err_cap, "remote media fetch cancelled");
            return TRIPI_MFETCH_ERR_CANCELLED;
        }
        double now_m = mf_now_mono(fetcher);
        if (now_m >= deadline_mono) {
            mf_set_err(err_buf, err_cap, "remote media fetch cumulative timeout exceeded");
            return TRIPI_MFETCH_ERR_TIMEOUT;
        }

        /* 3a. Parse & validate URL syntax */
        TriPiMediaParsedUrl parsed;
        TriPiMediaFetchError perr = tripi_media_fetch_parse_url(cur_url, &parsed, err_buf, err_cap);
        if (perr != TRIPI_MFETCH_OK) return perr;

        /* 3b. Scheme check: https:// ONLY unless explicit opt-in test flag */
        if (strcmp(parsed.scheme, "https") != 0 &&
            !(fetcher->allow_insecure_http_for_test && strcmp(parsed.scheme, "http") == 0)) {
            mf_set_err(err_buf, err_cap,
                       "insecure scheme '%s://' denied on hop %u (https:// required)",
                       parsed.scheme, hop);
            return TRIPI_MFETCH_ERR_SCHEME_DENIED;
        }

        /* 3c. Port restriction */
        if (!mf_port_allowed(fetcher, parsed.port)) {
            mf_set_err(err_buf, err_cap, "destination port %u denied on hop %u",
                       (unsigned)parsed.port, hop);
            return TRIPI_MFETCH_ERR_PORT_DENIED;
        }

        /* 3d. Pre-DNS SSRF hostname & literal-IP checks BEFORE allowlist so
         * explicit SSRF targets always fail with TRIPI_MFETCH_ERR_SSRF_BLOCKED. */
        if (mf_host_is_blocked_name(parsed.host)) {
            mf_set_err(err_buf, err_cap, "blocked local/internal hostname '%s' (hop %u)",
                       parsed.host, hop);
            return TRIPI_MFETCH_ERR_SSRF_BLOCKED;
        }
        struct in_addr lit4;
        struct in6_addr lit6;
        bool is_lit_v6 = (parsed.is_ipv6_literal && inet_pton(AF_INET6, parsed.host, &lit6) == 1);
        bool is_lit_v4 = (!is_lit_v6 && inet_pton(AF_INET, parsed.host, &lit4) == 1);
        if (is_lit_v6 || is_lit_v4) {
            char ip_reason[128] = {0};
            if (!tripi_media_fetch_ip_is_public(parsed.host, ip_reason, sizeof(ip_reason))) {
                mf_set_err(err_buf, err_cap, "SSRF blocked on hop %u (literal %s): %s",
                           hop, parsed.host, ip_reason);
                return TRIPI_MFETCH_ERR_SSRF_BLOCKED;
            }
        }

        /* 3e. Explicit origin/host allowlist match on EVERY hop */
        if (!mf_origin_allowed(fetcher, &parsed)) {
            mf_set_err(err_buf, err_cap, "origin '%s://%s:%u' not in allowlist (hop %u)",
                       parsed.scheme, parsed.host, (unsigned)parsed.port, hop);
            return TRIPI_MFETCH_ERR_ORIGIN_DENIED;
        }

        /* 3f. Resolve hostname (or pin literal IP) & block ALL non-public IPv4/IPv6 ranges! */
        TriPiMediaResolvedAddr addrs[TRIPI_MFETCH_MAX_RESOLVED_IPS];
        size_t n_addrs = 0u;
        if (is_lit_v6) {
            addrs[0].family = AF_INET6;
            if (!inet_ntop(AF_INET6, &lit6, addrs[0].ip_str, sizeof(addrs[0].ip_str))) {
                mf_set_err(err_buf, err_cap, "failed formatting IPv6 literal");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
            n_addrs = 1u;
        } else if (is_lit_v4) {
            addrs[0].family = AF_INET;
            if (!inet_ntop(AF_INET, &lit4, addrs[0].ip_str, sizeof(addrs[0].ip_str))) {
                mf_set_err(err_buf, err_cap, "failed formatting IPv4 literal");
                return TRIPI_MFETCH_ERR_INVALID_URL;
            }
            n_addrs = 1u;
        } else if (fetcher->hooks.resolve_fn) {
            if (fetcher->hooks.resolve_fn(parsed.host, parsed.port, addrs,
                                          TRIPI_MFETCH_MAX_RESOLVED_IPS,
                                          &n_addrs, fetcher->hooks.ctx) != 0 ||
                n_addrs == 0u || n_addrs > TRIPI_MFETCH_MAX_RESOLVED_IPS) {
                mf_set_err(err_buf, err_cap, "DNS resolution failed or exceeded IP cap for '%s' (hop %u)",
                           parsed.host, hop);
                return TRIPI_MFETCH_ERR_DNS_FAILED;
            }
        } else {
            TriPiMediaFetchError derr = mf_resolve_bounded_deadline(
                parsed.host, parsed.port, fetcher, deadline_mono, req->cancel_token,
                NULL, NULL, addrs, TRIPI_MFETCH_MAX_RESOLVED_IPS, &n_addrs,
                err_buf, err_cap);
            if (derr != TRIPI_MFETCH_OK) return derr;
        }

        /* Fail closed if ANY resolved IP for this host is non-public (prevents dual-A SSRF!) */
        for (size_t i = 0u; i < n_addrs; i++) {
            char ip_reason[128] = {0};
            if (!tripi_media_fetch_ip_is_public(addrs[i].ip_str, ip_reason, sizeof(ip_reason))) {
                mf_set_err(err_buf, err_cap, "SSRF blocked on hop %u (%s -> %s): %s",
                           hop, parsed.host, addrs[i].ip_str, ip_reason);
                return TRIPI_MFETCH_ERR_SSRF_BLOCKED;
            }
        }

        if (tripi_media_cancel_is_set(req->cancel_token)) {
            mf_set_err(err_buf, err_cap, "remote media fetch cancelled");
            return TRIPI_MFETCH_ERR_CANCELLED;
        }
        now_m = mf_now_mono(fetcher);
        if (now_m >= deadline_mono) {
            mf_set_err(err_buf, err_cap, "remote media fetch timed out after DNS");
            return TRIPI_MFETCH_ERR_TIMEOUT;
        }

        /* 3g. Build sanitized outbound hop request (ZERO client credentials!) */
        TriPiMediaHopRequest hreq;
        memset(&hreq, 0, sizeof(hreq));
        hreq.hop_index            = hop;
        hreq.url                  = cur_url;
        hreq.parsed               = parsed;
        hreq.pinned_addr          = addrs[0];
        hreq.max_bytes            = eff_max_bytes;
        hreq.cancel_token         = req->cancel_token;
        uint32_t rem_ms           = (uint32_t)((deadline_mono - now_m) * 1000.0);
        hreq.remaining_timeout_ms = rem_ms ? rem_ms : 1u;

        hreq.headers[hreq.n_headers].name  = "User-Agent";
        hreq.headers[hreq.n_headers].value = fetcher->user_agent;
        hreq.n_headers++;
        hreq.headers[hreq.n_headers].name  = "Accept";
        hreq.headers[hreq.n_headers].value = "image/png, image/jpeg, image/webp";
        hreq.n_headers++;

        if (req->caller_headers && req->n_caller_headers > 0u) {
            for (size_t i = 0u; i < req->n_caller_headers &&
                                hreq.n_headers < TRIPI_MFETCH_MAX_OUTBOUND_HEADERS; i++) {
                if (mf_header_safe_to_forward(req->caller_headers[i].name,
                                              req->caller_headers[i].value)) {
                    hreq.headers[hreq.n_headers++] = req->caller_headers[i];
                }
            }
        }

        /* 3h. Execute hop via injectable transport or built-in pinned-IP HTTP/1.1 client */
        TriPiMediaHopResponse hresp;
        memset(&hresp, 0, sizeof(hresp));
        MFetchBodyAcc acc;
        memset(&acc, 0, sizeof(acc));
        acc.f             = fetcher;
        acc.deadline_mono = deadline_mono;
        acc.cancel_tok    = req->cancel_token;
        acc.max_bytes     = eff_max_bytes;
        acc.err_buf       = err_buf;
        acc.err_cap       = err_cap;

        TriPiMediaFetchError terr = TRIPI_MFETCH_OK;
        if (fetcher->hooks.transport_fn) {
            terr = fetcher->hooks.transport_fn(&hreq, &hresp, mf_body_sink, &acc,
                                               err_buf, err_cap, fetcher->hooks.ctx);
        } else {
            terr = mf_builtin_transport_hop(fetcher, deadline_mono, &hreq, &hresp,
                                            mf_body_sink, &acc, err_buf, err_cap);
        }
        if (terr != TRIPI_MFETCH_OK) {
            free(acc.buf);
            return terr;
        }

        /* Enforce declared Content-Length ceiling even if custom transport ignored it */
        if (hresp.has_content_length && hresp.content_length > eff_max_bytes) {
            free(acc.buf);
            mf_set_err(err_buf, err_cap,
                       "declared Content-Length %" PRIu64 " exceeds max_bytes %zu",
                       hresp.content_length, eff_max_bytes);
            return TRIPI_MFETCH_ERR_TOO_LARGE;
        }

        /* 3i. Handle 301/302/303/307/308 redirects with strict hop cap & re-validation */
        if (mf_status_is_redirect(hresp.http_status)) {
            free(acc.buf);
            if (hop >= fetcher->max_redirects) {
                mf_set_err(err_buf, err_cap,
                           "redirect chain exceeded max_redirects (%u)", fetcher->max_redirects);
                return TRIPI_MFETCH_ERR_TOO_MANY_REDIRECTS;
            }
            char next_url[TRIPI_MFETCH_MAX_URL_LEN];
            TriPiMediaFetchError rerr = mf_resolve_redirect(&parsed, hresp.location,
                                                            next_url, err_buf, err_cap);
            if (rerr != TRIPI_MFETCH_OK) return rerr;
            memcpy(cur_url, next_url, sizeof(cur_url));
            continue;
        }

        if (hresp.http_status != 200) {
            free(acc.buf);
            mf_set_err(err_buf, err_cap, "upstream returned HTTP %d", hresp.http_status);
            return TRIPI_MFETCH_ERR_HTTP_STATUS;
        }

        /* 3j. Final deadline & cancellation check */
        if (tripi_media_cancel_is_set(req->cancel_token)) {
            free(acc.buf);
            mf_set_err(err_buf, err_cap, "remote media fetch cancelled");
            return TRIPI_MFETCH_ERR_CANCELLED;
        }
        if (mf_now_mono(fetcher) >= deadline_mono) {
            free(acc.buf);
            mf_set_err(err_buf, err_cap, "remote media fetch deadline exceeded");
            return TRIPI_MFETCH_ERR_TIMEOUT;
        }

        /* 3k. Magic-byte, MIME cross-check, & header-only pixel-bomb check BEFORE full decode! */
        TriPiMediaImageMeta meta;
        TriPiMediaFetchError ierr = tripi_media_fetch_inspect_image(
            acc.buf, acc.len,
            hresp.content_type[0] ? hresp.content_type : NULL,
            fetcher->allowed_formats, fetcher->max_dimension, fetcher->max_pixels,
            &meta, err_buf, err_cap);
        if (ierr != TRIPI_MFETCH_OK) {
            free(acc.buf);
            return ierr;
        }

        out_res->bytes         = acc.buf;
        out_res->len           = acc.len;
        out_res->meta          = meta;
        out_res->hops_followed = hop;
        out_res->elapsed_ms    = (mf_now_mono(fetcher) - start_mono) * 1000.0;
        (void)snprintf(out_res->final_url, sizeof(out_res->final_url), "%s", cur_url);
        (void)snprintf(out_res->final_ip, sizeof(out_res->final_ip), "%s", addrs[0].ip_str);
        return TRIPI_MFETCH_OK;
    }
}

void tripi_media_fetch_result_free(TriPiMediaFetchResult *res) {
    if (!res) return;
    free(res->bytes);
    memset(res, 0, sizeof(*res));
}
