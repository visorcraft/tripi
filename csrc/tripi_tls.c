/*
 * tripi_tls.c - Optional Runtime-Loaded Native TLS & Unified Transport Ops
 *               Interface (Wave 6 Task H6).
 *
 * Pure C11, server-only, ZERO abort()/exit(), ZERO compile-time OpenSSL
 * headers or link dependency. Loads libssl/libcrypto pairwise via dlopen/dlsym
 * ONLY when TLS is explicitly configured or probed.
 */
#define _GNU_SOURCE

#include "tripi_tls.h"
#include "tripi_time.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Stable OpenSSL 1.1 / 3.x / 4.x ABI Constants (Zero Compile-Time Headers)
 * ============================================================================ */
#define OSSL_FILETYPE_PEM                     1
#define OSSL_VERIFY_NONE                      0x00
#define OSSL_VERIFY_PEER                      0x01
#define OSSL_VERIFY_FAIL_IF_NO_PEER_CERT      0x02

#define OSSL_ERROR_NONE                       0
#define OSSL_ERROR_SSL                        1
#define OSSL_ERROR_WANT_READ                  2
#define OSSL_ERROR_WANT_WRITE                 3
#define OSSL_ERROR_SYSCALL                    5
#define OSSL_ERROR_ZERO_RETURN                6

#define OSSL_CTRL_MODE                        33
#define OSSL_CTRL_SET_TLSEXT_HOSTNAME         55
#define OSSL_CTRL_GET_EXTRA_CHAIN_CERTS       82
#define OSSL_CTRL_SET_MIN_PROTO_VERSION       123
#define OSSL_CTRL_SET_MAX_PROTO_VERSION       124
#define OSSL_TLSEXT_NAMETYPE_HOST_NAME        0

#define OSSL_MODE_ENABLE_PARTIAL_WRITE        0x00000001L
#define OSSL_MODE_ACCEPT_MOVING_WRITE_BUFFER  0x00000002L
#define OSSL_MODE_AUTO_RETRY                  0x00000004L

#define OSSL_OP_NO_COMPRESSION                (1ULL << 17)
#define OSSL_OP_NO_TLSv1                      (1ULL << 26)
#define OSSL_OP_NO_TLSv1_1                    (1ULL << 28)
#define OSSL_OP_NO_RENEGOTIATION              (1ULL << 30)

#define OSSL_NPN_NEGOTIATED                   1
#define OSSL_TLSEXT_ERR_OK                    0
#define OSSL_TLSEXT_ERR_NOACK                 3

/* Opaque OpenSSL forward types */
typedef struct ossl_ssl_method_st        OsslMethod;
typedef struct ossl_ssl_ctx_st           OsslCtx;
typedef struct ossl_ssl_st               OsslSsl;
typedef struct ossl_x509_st              OsslX509;
typedef struct ossl_x509_name_st         OsslX509Name;
typedef struct ossl_asn1_time_st         OsslAsn1Time;
typedef struct ossl_x509_verify_param_st OsslX509VerifyParam;
typedef struct ossl_evp_pkey_st          OsslEvpPkey;
typedef struct ossl_stack_st             OsslStack;

typedef int (*OsslAlpnSelectCb)(OsslSsl *ssl,
                                const unsigned char **out, unsigned char *outlen,
                                const unsigned char *in, unsigned int inlen,
                                void *arg);

typedef struct {
    bool  loaded;
    void *libcrypto_handle;
    void *libssl_handle;
    char  libssl_name[64];
    char  libcrypto_name[64];

    /* libssl entry points */
    int              (*OPENSSL_init_ssl)(uint64_t opts, const void *settings);
    const OsslMethod*(*TLS_server_method)(void);
    const OsslMethod*(*TLS_client_method)(void);
    OsslCtx         *(*SSL_CTX_new)(const OsslMethod *meth);
    void             (*SSL_CTX_free)(OsslCtx *ctx);
    long             (*SSL_CTX_ctrl)(OsslCtx *ctx, int cmd, long larg, void *parg);
    uint64_t         (*SSL_CTX_set_options)(OsslCtx *ctx, uint64_t op);
    int              (*SSL_CTX_use_certificate_chain_file)(OsslCtx *ctx, const char *file);
    int              (*SSL_CTX_use_PrivateKey_file)(OsslCtx *ctx, const char *file, int type);
    int              (*SSL_CTX_check_private_key)(const OsslCtx *ctx);
    int              (*SSL_CTX_load_verify_locations)(OsslCtx *ctx, const char *cafile, const char *capath);
    int              (*SSL_CTX_set_default_verify_paths)(OsslCtx *ctx);
    void             (*SSL_CTX_set_verify)(OsslCtx *ctx, int mode, void *cb);
    OsslX509        *(*SSL_CTX_get0_certificate)(const OsslCtx *ctx);
    void             (*SSL_CTX_set_alpn_select_cb)(OsslCtx *ctx, OsslAlpnSelectCb cb, void *arg);
    int              (*SSL_CTX_set_alpn_protos)(OsslCtx *ctx, const unsigned char *protos, unsigned int len);
    int              (*SSL_select_next_proto)(unsigned char **out, unsigned char *outlen,
                                              const unsigned char *server, unsigned int server_len,
                                              const unsigned char *client, unsigned int client_len);

    OsslSsl         *(*SSL_new)(OsslCtx *ctx);
    void             (*SSL_free)(OsslSsl *ssl);
    int              (*SSL_set_fd)(OsslSsl *ssl, int fd);
    long             (*SSL_ctrl)(OsslSsl *ssl, int cmd, long larg, void *parg);
    int              (*SSL_set1_host)(OsslSsl *ssl, const char *hostname);
    OsslX509VerifyParam *(*SSL_get0_param)(OsslSsl *ssl);
    int              (*SSL_accept)(OsslSsl *ssl);
    int              (*SSL_connect)(OsslSsl *ssl);
    int              (*SSL_read)(OsslSsl *ssl, void *buf, int num);
    int              (*SSL_write)(OsslSsl *ssl, const void *buf, int num);
    int              (*SSL_shutdown)(OsslSsl *ssl);
    int              (*SSL_get_error)(const OsslSsl *ssl, int ret);
    int              (*SSL_pending)(const OsslSsl *ssl);
    const char      *(*SSL_get_version)(const OsslSsl *ssl);
    void             (*SSL_get0_alpn_selected)(const OsslSsl *ssl,
                                               const unsigned char **data, unsigned int *len);
    OsslX509        *(*SSL_get_peer_cert)(const OsslSsl *ssl); /* SSL_get1_peer_certificate or SSL_get_peer_certificate */

    /* libcrypto entry points */
    unsigned long        (*ERR_get_error)(void);
    void                 (*ERR_clear_error)(void);
    void                 (*ERR_error_string_n)(unsigned long e, char *buf, size_t len);
    const OsslAsn1Time  *(*X509_get0_notBefore)(const OsslX509 *x);
    const OsslAsn1Time  *(*X509_get0_notAfter)(const OsslX509 *x);
    int                  (*X509_cmp_current_time)(const OsslAsn1Time *s);
    const OsslX509Name  *(*X509_get_subject_name)(const OsslX509 *x);
    char                *(*X509_NAME_oneline)(const OsslX509Name *a, char *buf, int size);
    void                 (*X509_free)(OsslX509 *x);
    int                  (*X509_VERIFY_PARAM_set1_ip_asc)(OsslX509VerifyParam *param, const char *ipasc);
    int                  (*OPENSSL_sk_num)(const OsslStack *st);
    void                *(*OPENSSL_sk_value)(const OsslStack *st, int idx);
    OsslEvpPkey         *(*X509_get0_pubkey)(const OsslX509 *x);
    int                  (*X509_verify)(OsslX509 *a, OsslEvpPkey *r);
    int                  (*X509_check_issued)(OsslX509 *issuer, OsslX509 *subject);
} OsslApi;

static pthread_mutex_t g_ossl_mu = PTHREAD_MUTEX_INITIALIZER;
static OsslApi         g_ossl;

/* ============================================================================
 * Error & Utility Helpers
 * ============================================================================ */

static void tls_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void tls_format_ossl_err(const OsslApi *api, const char *prefix,
                                char *buf, size_t cap) {
    if (!buf || cap == 0u) return;
    unsigned long e = (api && api->ERR_get_error) ? api->ERR_get_error() : 0UL;
    if (e != 0UL && api->ERR_error_string_n) {
        char ebuf[192];
        ebuf[0] = '\0';
        api->ERR_error_string_n(e, ebuf, sizeof(ebuf));
        (void)snprintf(buf, cap, "%s: %s", prefix, ebuf);
    } else {
        (void)snprintf(buf, cap, "%s", prefix);
    }
    if (api && api->ERR_clear_error) api->ERR_clear_error();
}

static bool tls_is_shutting_down(const volatile sig_atomic_t *flag) {
    return flag != NULL && (*flag != 0);
}

static int tls_set_nonblock(int fd, bool nonblock, int *out_prev_flags) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    if (out_prev_flags) *out_prev_flags = flags;
    int next = nonblock ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
    if (next == flags) return 0;
    return fcntl(fd, F_SETFL, next);
}

static int tls_poll_fd(int fd, short events, int timeout_ms,
                       const volatile sig_atomic_t *shutdown_flag, int stop_efd,
                       short *out_revents) {
    if (out_revents) *out_revents = 0;
    if (tls_is_shutting_down(shutdown_flag)) return -2;

    double deadline = (timeout_ms >= 0) ? (tripi_mono_sec() + (double)timeout_ms * 1e-3) : -1.0;

    for (;;) {
        if (tls_is_shutting_down(shutdown_flag)) return -2;

        int wait_ms = -1;
        if (timeout_ms == 0) {
            wait_ms = 0;
        } else if (deadline >= 0.0) {
            double rem_ms = (deadline - tripi_mono_sec()) * 1000.0;
            if (rem_ms <= 0.0) return 0;
            wait_ms = (rem_ms > (double)INT_MAX) ? INT_MAX : (int)(rem_ms + 0.999);
            if (wait_ms <= 0) wait_ms = 1;
        }

        struct pollfd pfds[2];
        nfds_t nfds = 1u;
        pfds[0].fd = fd;
        pfds[0].events = events;
        pfds[0].revents = 0;
        if (stop_efd >= 0) {
            pfds[1].fd = stop_efd;
            pfds[1].events = POLLIN;
            pfds[1].revents = 0;
            nfds = 2u;
        }

        int rc = poll(pfds, nfds, wait_ms);
        if (rc < 0) {
            if (errno == EINTR) {
                if (tls_is_shutting_down(shutdown_flag)) return -2;
                continue;
            }
            return -1;
        }
        if (rc == 0) return 0;
        if (nfds == 2u && (pfds[1].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) {
            return -2;
        }
        if (out_revents) *out_revents = pfds[0].revents;
        return 1;
    }
}

static int tls_check_regular_readable_file(const char *path, const char *label,
                                           char *err_buf, size_t err_cap) {
    if (!path || path[0] == '\0') {
        tls_set_err(err_buf, err_cap, "missing %s path", label);
        return -1;
    }
    struct stat sb;
    if (stat(path, &sb) != 0) {
        tls_set_err(err_buf, err_cap, "cannot access %s '%s': %s", label, path, strerror(errno));
        return -1;
    }
    if (!S_ISREG(sb.st_mode)) {
        tls_set_err(err_buf, err_cap, "%s '%s' is not a regular file", label, path);
        return -1;
    }
    if (sb.st_size == 0) {
        tls_set_err(err_buf, err_cap, "%s '%s' is empty", label, path);
        return -1;
    }
    if (access(path, R_OK) != 0) {
        tls_set_err(err_buf, err_cap, "%s '%s' is not readable: %s", label, path, strerror(errno));
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Runtime Dynamic OpenSSL Loader (Zero Compile-Time Dependency)
 * ============================================================================ */

static bool tls_resolve_symbols(OsslApi *api, void *ssl_h, void *crypto_h,
                                char *err_buf, size_t err_cap) {
    /* ISO C forbids direct object-pointer -> function-pointer cast under -Wpedantic,
     * memcpy avoids any strict-aliasing/pedantic warning cleanly across gcc/clang/zig. */
    #define LOAD_SYM(handle, field, sym_name) do { \
        void *_sym = dlsym((handle), (sym_name)); \
        if (!_sym) { \
            tls_set_err(err_buf, err_cap, "missing OpenSSL symbol '%s'", (sym_name)); \
            return false; \
        } \
        memcpy(&(api->field), &_sym, sizeof(_sym)); \
    } while (0)

    #define LOAD_OPT_SYM(handle, field, sym_name) do { \
        void *_sym = dlsym((handle), (sym_name)); \
        if (_sym) memcpy(&(api->field), &_sym, sizeof(_sym)); \
    } while (0)

    LOAD_OPT_SYM(ssl_h, OPENSSL_init_ssl, "OPENSSL_init_ssl");
    LOAD_SYM(ssl_h, TLS_server_method, "TLS_server_method");
    LOAD_SYM(ssl_h, TLS_client_method, "TLS_client_method");
    LOAD_SYM(ssl_h, SSL_CTX_new, "SSL_CTX_new");
    LOAD_SYM(ssl_h, SSL_CTX_free, "SSL_CTX_free");
    LOAD_SYM(ssl_h, SSL_CTX_ctrl, "SSL_CTX_ctrl");
    LOAD_SYM(ssl_h, SSL_CTX_set_options, "SSL_CTX_set_options");
    LOAD_SYM(ssl_h, SSL_CTX_use_certificate_chain_file, "SSL_CTX_use_certificate_chain_file");
    LOAD_SYM(ssl_h, SSL_CTX_use_PrivateKey_file, "SSL_CTX_use_PrivateKey_file");
    LOAD_SYM(ssl_h, SSL_CTX_check_private_key, "SSL_CTX_check_private_key");
    LOAD_SYM(ssl_h, SSL_CTX_load_verify_locations, "SSL_CTX_load_verify_locations");
    LOAD_SYM(ssl_h, SSL_CTX_set_default_verify_paths, "SSL_CTX_set_default_verify_paths");
    LOAD_SYM(ssl_h, SSL_CTX_set_verify, "SSL_CTX_set_verify");
    LOAD_SYM(ssl_h, SSL_CTX_get0_certificate, "SSL_CTX_get0_certificate");
    LOAD_SYM(ssl_h, SSL_CTX_set_alpn_select_cb, "SSL_CTX_set_alpn_select_cb");
    LOAD_SYM(ssl_h, SSL_CTX_set_alpn_protos, "SSL_CTX_set_alpn_protos");
    LOAD_SYM(ssl_h, SSL_select_next_proto, "SSL_select_next_proto");

    LOAD_SYM(ssl_h, SSL_new, "SSL_new");
    LOAD_SYM(ssl_h, SSL_free, "SSL_free");
    LOAD_SYM(ssl_h, SSL_set_fd, "SSL_set_fd");
    LOAD_SYM(ssl_h, SSL_ctrl, "SSL_ctrl");
    LOAD_SYM(ssl_h, SSL_set1_host, "SSL_set1_host");
    LOAD_SYM(ssl_h, SSL_get0_param, "SSL_get0_param");
    LOAD_SYM(ssl_h, SSL_accept, "SSL_accept");
    LOAD_SYM(ssl_h, SSL_connect, "SSL_connect");
    LOAD_SYM(ssl_h, SSL_read, "SSL_read");
    LOAD_SYM(ssl_h, SSL_write, "SSL_write");
    LOAD_SYM(ssl_h, SSL_shutdown, "SSL_shutdown");
    LOAD_SYM(ssl_h, SSL_get_error, "SSL_get_error");
    LOAD_SYM(ssl_h, SSL_pending, "SSL_pending");
    LOAD_SYM(ssl_h, SSL_get_version, "SSL_get_version");
    LOAD_SYM(ssl_h, SSL_get0_alpn_selected, "SSL_get0_alpn_selected");

    /* OpenSSL 3+/4+ exports SSL_get1_peer_certificate; 1.1 exports SSL_get_peer_certificate. */
    void *peer_sym = dlsym(ssl_h, "SSL_get1_peer_certificate");
    if (!peer_sym) peer_sym = dlsym(ssl_h, "SSL_get_peer_certificate");
    if (!peer_sym) {
        tls_set_err(err_buf, err_cap, "missing OpenSSL peer certificate symbol");
        return false;
    }
    memcpy(&api->SSL_get_peer_cert, &peer_sym, sizeof(peer_sym));

    void *ch = crypto_h ? crypto_h : ssl_h;
    LOAD_SYM(ch, ERR_get_error, "ERR_get_error");
    LOAD_SYM(ch, ERR_clear_error, "ERR_clear_error");
    LOAD_SYM(ch, ERR_error_string_n, "ERR_error_string_n");
    LOAD_SYM(ch, X509_get0_notBefore, "X509_get0_notBefore");
    LOAD_SYM(ch, X509_get0_notAfter, "X509_get0_notAfter");
    LOAD_SYM(ch, X509_cmp_current_time, "X509_cmp_current_time");
    LOAD_SYM(ch, X509_get_subject_name, "X509_get_subject_name");
    LOAD_SYM(ch, X509_NAME_oneline, "X509_NAME_oneline");
    LOAD_SYM(ch, X509_free, "X509_free");
    LOAD_SYM(ch, X509_VERIFY_PARAM_set1_ip_asc, "X509_VERIFY_PARAM_set1_ip_asc");
    LOAD_SYM(ch, OPENSSL_sk_num, "OPENSSL_sk_num");
    LOAD_SYM(ch, OPENSSL_sk_value, "OPENSSL_sk_value");
    LOAD_SYM(ch, X509_get0_pubkey, "X509_get0_pubkey");
    LOAD_SYM(ch, X509_verify, "X509_verify");
    LOAD_SYM(ch, X509_check_issued, "X509_check_issued");

    #undef LOAD_SYM
    #undef LOAD_OPT_SYM
    return true;
}

static bool tls_try_load_pair(OsslApi *api, const char *ssl_soname, const char *crypto_soname,
                              bool init_ssl, char *err_buf, size_t err_cap) {
    void *ch = NULL;
    if (crypto_soname && crypto_soname[0] != '\0') {
        ch = dlopen(crypto_soname, RTLD_NOW | RTLD_LOCAL);
        if (!ch) {
            const char *de = dlerror();
            tls_set_err(err_buf, err_cap, "dlopen('%s') failed: %s",
                        crypto_soname, de ? de : "unknown");
            return false;
        }
    }
    void *sh = dlopen(ssl_soname, RTLD_NOW | RTLD_LOCAL);
    if (!sh) {
        const char *de = dlerror();
        tls_set_err(err_buf, err_cap, "dlopen('%s') failed: %s",
                    ssl_soname, de ? de : "unknown");
        if (ch) (void)dlclose(ch);
        return false;
    }

    OsslApi tmp;
    memset(&tmp, 0, sizeof(tmp));
    if (!tls_resolve_symbols(&tmp, sh, ch, err_buf, err_cap)) {
        /* Safe to close before OPENSSL_init_ssl has ever been invoked. */
        (void)dlclose(sh);
        if (ch) (void)dlclose(ch);
        return false;
    }

    if (init_ssl && tmp.OPENSSL_init_ssl) {
        (void)tmp.OPENSSL_init_ssl(0u, NULL);
    }
    tmp.loaded = true;
    tmp.libssl_handle = sh;
    tmp.libcrypto_handle = ch;
    (void)snprintf(tmp.libssl_name, sizeof(tmp.libssl_name), "%s", ssl_soname);
    (void)snprintf(tmp.libcrypto_name, sizeof(tmp.libcrypto_name), "%s",
                   crypto_soname ? crypto_soname : ssl_soname);
    *api = tmp;
    return true;
}

static const OsslApi *tls_get_api(const char *override_ssl, const char *override_crypto,
                                  char *err_buf, size_t err_cap) {
    /* If caller passed an explicit library override path, validate it strictly without
     * polluting the cached system loader or leaking dlopen handles. */
    if (override_ssl && override_ssl[0] != '\0') {
        pthread_mutex_lock(&g_ossl_mu);
        if (g_ossl.loaded && strcmp(g_ossl.libssl_name, override_ssl) == 0) {
            pthread_mutex_unlock(&g_ossl_mu);
            return &g_ossl;
        }
        bool need_init = !g_ossl.loaded;
        OsslApi custom;
        memset(&custom, 0, sizeof(custom));
        if (!tls_try_load_pair(&custom, override_ssl, override_crypto, need_init,
                               err_buf, err_cap)) {
            pthread_mutex_unlock(&g_ossl_mu);
            return NULL;
        }
        if (need_init) {
            g_ossl = custom;
            pthread_mutex_unlock(&g_ossl_mu);
            return &g_ossl;
        }
        /* Global OpenSSL is already loaded; release temporary probe handles (OPENSSL_init_ssl
         * was NOT invoked on the probe) so dlopen refcounts never leak. */
        if (custom.libssl_handle) (void)dlclose(custom.libssl_handle);
        if (custom.libcrypto_handle) (void)dlclose(custom.libcrypto_handle);
        pthread_mutex_unlock(&g_ossl_mu);
        return &g_ossl;
    }

    pthread_mutex_lock(&g_ossl_mu);
    if (g_ossl.loaded) {
        pthread_mutex_unlock(&g_ossl_mu);
        return &g_ossl;
    }

    static const struct {
        const char *ssl_so;
        const char *crypto_so;
    } kPairs[] = {
        { "libssl.so.3",   "libcrypto.so.3"   },
        { "libssl.so.4",   "libcrypto.so.4"   },
        { "libssl.so.1.1", "libcrypto.so.1.1" },
    };

    char last_err[256];
    last_err[0] = '\0';
    for (size_t i = 0u; i < sizeof(kPairs) / sizeof(kPairs[0]); i++) {
        if (tls_try_load_pair(&g_ossl, kPairs[i].ssl_so, kPairs[i].crypto_so, true,
                              last_err, sizeof(last_err))) {
            pthread_mutex_unlock(&g_ossl_mu);
            return &g_ossl;
        }
    }

    pthread_mutex_unlock(&g_ossl_mu);
    tls_set_err(err_buf, err_cap,
                "native TLS requires libssl.so.3 / libssl.so.4 / libssl.so.1.1 (%s)",
                last_err[0] ? last_err : "not found");
    return NULL;
}

/* ============================================================================
 * Public Configuration Helpers & Runtime Probe
 * ============================================================================ */

void tripi_tls_config_default(TriPiTlsConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_version          = TRIPI_TLS_VER_1_2;
    cfg->handshake_timeout_ms = TRIPI_TLS_DEFAULT_HANDSHAKE_TIMEOUT_MS;
    cfg->alpn_http11          = true;
}

bool tripi_tls_config_is_enabled(const TriPiTlsConfig *cfg) {
    if (!cfg) return false;
    return (cfg->cert_path && cfg->cert_path[0] != '\0') ||
           (cfg->key_path  && cfg->key_path[0]  != '\0') ||
           (cfg->ca_path   && cfg->ca_path[0]   != '\0') ||
           cfg->require_client_cert;
}

const char *tripi_tls_error_str(TriPiTlsError err) {
    switch (err) {
        case TRIPI_TLS_OK:                     return "ok";
        case TRIPI_TLS_ERR_INVALID_CONFIG:     return "invalid_config";
        case TRIPI_TLS_ERR_NO_LIBRARY:         return "tls_library_unavailable";
        case TRIPI_TLS_ERR_BAD_CERT:           return "bad_certificate";
        case TRIPI_TLS_ERR_BAD_KEY:            return "bad_private_key";
        case TRIPI_TLS_ERR_KEY_MISMATCH:       return "cert_key_mismatch";
        case TRIPI_TLS_ERR_CERT_EXPIRED:       return "certificate_expired";
        case TRIPI_TLS_ERR_CERT_NOT_YET_VALID: return "certificate_not_yet_valid";
        case TRIPI_TLS_ERR_BAD_CA:             return "bad_ca_bundle";
        case TRIPI_TLS_ERR_HANDSHAKE_TIMEOUT:  return "handshake_timeout";
        case TRIPI_TLS_ERR_HANDSHAKE_FAILED:   return "handshake_failed";
        case TRIPI_TLS_ERR_SHUTDOWN:           return "shutdown";
        case TRIPI_TLS_ERR_BUSY:               return "busy";
        case TRIPI_TLS_ERR_IO:                 return "io_error";
        case TRIPI_TLS_ERR_OOM:                return "out_of_memory";
    }
    return "unknown";
}

int tripi_tls_parse_min_version(const char *s, TriPiTlsVersion *out_ver) {
    if (!s || !out_ver || s[0] == '\0') return -1;
    if (strcmp(s, "1.2") == 0 || strcmp(s, "TLS1.2") == 0 ||
        strcmp(s, "TLSv1.2") == 0 || strcmp(s, "tls1.2") == 0) {
        *out_ver = TRIPI_TLS_VER_1_2;
        return 0;
    }
    if (strcmp(s, "1.3") == 0 || strcmp(s, "TLS1.3") == 0 ||
        strcmp(s, "TLSv1.3") == 0 || strcmp(s, "tls1.3") == 0) {
        *out_ver = TRIPI_TLS_VER_1_3;
        return 0;
    }
    return -1;
}

int tripi_tls_parse_handshake_timeout_ms(const char *s, uint32_t *out_ms) {
    if (!s || !out_ms || s[0] == '\0') return -1;
    uint64_t acc = 0u;
    for (size_t i = 0u; s[i] != '\0'; i++) {
        if (s[i] < '0' || s[i] > '9') return -1;
        acc = acc * 10u + (uint64_t)(s[i] - '0');
        if (acc > TRIPI_TLS_MAX_HANDSHAKE_TIMEOUT_MS) return -1;
    }
    if (acc < TRIPI_TLS_MIN_HANDSHAKE_TIMEOUT_MS) return -1;
    *out_ms = (uint32_t)acc;
    return 0;
}

bool tripi_tls_probe_runtime(TriPiTlsRuntimeInfo *out_info) {
    if (out_info) memset(out_info, 0, sizeof(*out_info));
    const OsslApi *api = tls_get_api(NULL, NULL, NULL, 0u);
    if (!api) return false;
    if (out_info) {
        out_info->available = true;
        (void)snprintf(out_info->libssl_loaded, sizeof(out_info->libssl_loaded),
                       "%s", api->libssl_name);
        (void)snprintf(out_info->libcrypto_loaded, sizeof(out_info->libcrypto_loaded),
                       "%s", api->libcrypto_name);
    }
    return true;
}

/* ============================================================================
 * Ref-Counted Immutable Bundle & Server Context
 * ============================================================================ */

typedef struct {
    const OsslApi   *api;
    OsslCtx         *ssl_ctx;
    uint64_t         generation;
    uint32_t         refcount; /* atomic */
    TriPiTlsVersion  min_version;
    uint32_t         handshake_timeout_ms;
    bool             alpn_http11;
    char             cert_subject[TRIPI_TLS_SUBJECT_MAX_LEN];
    char             cert_sha256[TRIPI_SHA256_HEX];
} TriPiTlsBundle;

struct TriPiTlsCtx {
    pthread_mutex_t  mu;
    pthread_mutex_t  reload_mu;    /* serializes concurrent reloads; never held by accept/I/O */
    pthread_cond_t   drain_cv;
    uint32_t         ctx_refcount; /* 1 owner + 1 per active TriPiTlsConn */
    const OsslApi   *api;
    TriPiTlsBundle  *current;
    uint64_t         next_generation;
    uint32_t         active_conns;
    bool             shutting_down;

    /* Stored config copies for path-less reload (tripi_tls_ctx_reload(ctx, NULL, ...)). */
    char             cert_path[TRIPI_TLS_MAX_PATH_LEN];
    char             key_path[TRIPI_TLS_MAX_PATH_LEN];
    char             ca_path[TRIPI_TLS_MAX_PATH_LEN];
    bool             require_client_cert;
    TriPiTlsVersion  min_version;
    uint32_t         handshake_timeout_ms;
    bool             alpn_http11;

    /* Accounting */
    uint64_t         handshakes_ok;
    uint64_t         handshakes_timeout;
    uint64_t         handshakes_failed;
    uint64_t         reloads_ok;
    uint64_t         reloads_failed;
};

struct TriPiTlsConn {
    const OsslApi         *api;
    TriPiTlsCtx           *owner_ctx;   /* NULL for client connections */
    TriPiTlsBundle        *bundle;      /* NULL for client connections (uses client_ctx) */
    OsslCtx               *client_ctx;  /* non-NULL only for client connections */
    OsslSsl               *ssl;
    int                    fd;
    bool                   owns_fd;
    bool                   shutdown_done;
    uint64_t               bundle_generation;
    volatile sig_atomic_t *shutdown_flag;
    int                    stop_efd;
};

static const unsigned char kAlpnHttp11[] = { 8, 'h', 't', 't', 'p', '/', '1', '.', '1' };

static int tls_alpn_select_cb(OsslSsl *ssl,
                              const unsigned char **out, unsigned char *outlen,
                              const unsigned char *in, unsigned int inlen,
                              void *arg) {
    (void)ssl;
    const OsslApi *api = (const OsslApi *)arg;
    if (!api || !api->SSL_select_next_proto || !in || inlen == 0u) {
        return OSSL_TLSEXT_ERR_NOACK;
    }
    unsigned char *sel = NULL;
    unsigned char sel_len = 0u;
    int rc = api->SSL_select_next_proto(&sel, &sel_len,
                                        kAlpnHttp11, (unsigned int)sizeof(kAlpnHttp11),
                                        in, inlen);
    if (rc == OSSL_NPN_NEGOTIATED && sel && sel_len > 0u) {
        *out = sel;
        *outlen = sel_len;
        return OSSL_TLSEXT_ERR_OK;
    }
    return OSSL_TLSEXT_ERR_NOACK;
}

static void tls_bundle_ref(TriPiTlsBundle *b) {
    if (!b) return;
    (void)__atomic_add_fetch(&b->refcount, 1u, __ATOMIC_RELAXED);
}

static void tls_bundle_unref(TriPiTlsBundle *b) {
    if (!b) return;
    if (__atomic_sub_fetch(&b->refcount, 1u, __ATOMIC_ACQ_REL) == 0u) {
        if (b->ssl_ctx && b->api && b->api->SSL_CTX_free) {
            b->api->SSL_CTX_free(b->ssl_ctx);
        }
        free(b);
    }
}

static void tls_ctx_unref_locked_or_free(TriPiTlsCtx *ctx) {
    /* Caller does NOT hold ctx->mu. */
    pthread_mutex_lock(&ctx->mu);
    uint32_t rem = (ctx->ctx_refcount > 0u) ? --ctx->ctx_refcount : 0u;
    TriPiTlsBundle *old_cur = NULL;
    if (rem == 0u) {
        old_cur = ctx->current;
        ctx->current = NULL;
    }
    pthread_mutex_unlock(&ctx->mu);

    if (rem == 0u) {
        if (old_cur) tls_bundle_unref(old_cur);
        pthread_cond_destroy(&ctx->drain_cv);
        pthread_mutex_destroy(&ctx->reload_mu);
        pthread_mutex_destroy(&ctx->mu);
        free(ctx);
    }
}

static TriPiTlsError tls_validate_config(const TriPiTlsConfig *cfg,
                                         char *err_buf, size_t err_cap) {
    if (!cfg) {
        tls_set_err(err_buf, err_cap, "null TLS configuration");
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }
    if (!cfg->cert_path || cfg->cert_path[0] == '\0' ||
        !cfg->key_path  || cfg->key_path[0]  == '\0') {
        tls_set_err(err_buf, err_cap,
                    "both --tls-cert and --tls-key must be specified when TLS is enabled");
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }
    if (strlen(cfg->cert_path) >= TRIPI_TLS_MAX_PATH_LEN ||
        strlen(cfg->key_path)  >= TRIPI_TLS_MAX_PATH_LEN ||
        (cfg->ca_path && strlen(cfg->ca_path) >= TRIPI_TLS_MAX_PATH_LEN)) {
        tls_set_err(err_buf, err_cap, "TLS credential path exceeds maximum length");
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }
    if (cfg->require_client_cert && (!cfg->ca_path || cfg->ca_path[0] == '\0')) {
        tls_set_err(err_buf, err_cap, "require_client_cert requires --tls-ca");
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }
    if (cfg->min_version != TRIPI_TLS_VER_1_2 && cfg->min_version != TRIPI_TLS_VER_1_3) {
        tls_set_err(err_buf, err_cap, "minimum TLS version must be TLS 1.2 or TLS 1.3");
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }
    uint32_t tms = cfg->handshake_timeout_ms
                 ? cfg->handshake_timeout_ms
                 : TRIPI_TLS_DEFAULT_HANDSHAKE_TIMEOUT_MS;
    if (tms < TRIPI_TLS_MIN_HANDSHAKE_TIMEOUT_MS || tms > TRIPI_TLS_MAX_HANDSHAKE_TIMEOUT_MS) {
        tls_set_err(err_buf, err_cap, "handshake_timeout_ms must be in [%u, %u]",
                    TRIPI_TLS_MIN_HANDSHAKE_TIMEOUT_MS, TRIPI_TLS_MAX_HANDSHAKE_TIMEOUT_MS);
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }
    return TRIPI_TLS_OK;
}

static TriPiTlsError tls_validate_x509_time(const OsslApi *api, const OsslX509 *cert,
                                            const char *label,
                                            char *err_buf, size_t err_cap) {
    if (!cert) {
        tls_set_err(err_buf, err_cap, "missing %s certificate", label);
        return TRIPI_TLS_ERR_BAD_CERT;
    }
    const OsslAsn1Time *not_before = api->X509_get0_notBefore(cert);
    const OsslAsn1Time *not_after  = api->X509_get0_notAfter(cert);
    if (!not_before || !not_after) {
        tls_set_err(err_buf, err_cap, "%s certificate missing validity timestamps", label);
        return TRIPI_TLS_ERR_BAD_CERT;
    }
    int cmp_nb = api->X509_cmp_current_time(not_before);
    if (cmp_nb == 0) {
        tls_set_err(err_buf, err_cap, "%s certificate has invalid notBefore timestamp", label);
        return TRIPI_TLS_ERR_BAD_CERT;
    }
    if (cmp_nb > 0) {
        tls_set_err(err_buf, err_cap, "TLS %s certificate is not yet valid (notBefore in future)", label);
        return TRIPI_TLS_ERR_CERT_NOT_YET_VALID;
    }
    int cmp_na = api->X509_cmp_current_time(not_after);
    if (cmp_na == 0) {
        tls_set_err(err_buf, err_cap, "%s certificate has invalid notAfter timestamp", label);
        return TRIPI_TLS_ERR_BAD_CERT;
    }
    if (cmp_na < 0) {
        tls_set_err(err_buf, err_cap, "TLS %s certificate has expired (notAfter in past)", label);
        return TRIPI_TLS_ERR_CERT_EXPIRED;
    }
    return TRIPI_TLS_OK;
}

/* Validate the loaded leaf certificate plus every intermediate in the server certificate chain.
 * When verify_links is true (bundle creation / reload), also validates issuer & cryptographic
 * signature linkage along the chain. When verify_links is false (per-accept ongoing expiry check),
 * re-verifies current validity windows across the entire chain. */
static TriPiTlsError tls_validate_ctx_chain(const OsslApi *api, OsslCtx *sctx,
                                            bool verify_links,
                                            char *err_buf, size_t err_cap) {
    OsslX509 *leaf = api->SSL_CTX_get0_certificate(sctx);
    if (!leaf) {
        tls_set_err(err_buf, err_cap, "failed to inspect loaded leaf certificate");
        return TRIPI_TLS_ERR_BAD_CERT;
    }
    TriPiTlsError err = tls_validate_x509_time(api, leaf, "leaf", err_buf, err_cap);
    if (err != TRIPI_TLS_OK) return err;

    OsslStack *extra = NULL;
    (void)api->SSL_CTX_ctrl(sctx, OSSL_CTRL_GET_EXTRA_CHAIN_CERTS, 0L, &extra);
    if (!extra) return TRIPI_TLS_OK;

    int n_extra = api->OPENSSL_sk_num(extra);
    OsslX509 *prev = leaf;
    for (int i = 0; i < n_extra; i++) {
        OsslX509 *chain_cert = (OsslX509 *)api->OPENSSL_sk_value(extra, i);
        char lbl[32];
        (void)snprintf(lbl, sizeof(lbl), "chain[%d]", i);
        err = tls_validate_x509_time(api, chain_cert, lbl, err_buf, err_cap);
        if (err != TRIPI_TLS_OK) return err;

        if (verify_links) {
            if (api->X509_check_issued(chain_cert, prev) != 0) {
                tls_set_err(err_buf, err_cap,
                            "TLS certificate chain broken at %s (issuer mismatch)", lbl);
                return TRIPI_TLS_ERR_BAD_CERT;
            }
            OsslEvpPkey *pub = api->X509_get0_pubkey(chain_cert);
            if (!pub || api->X509_verify(prev, pub) != 1) {
                tls_format_ossl_err(api, "TLS certificate chain signature verification failed",
                                    err_buf, err_cap);
                return TRIPI_TLS_ERR_BAD_CERT;
            }
        }
        prev = chain_cert;
    }
    return TRIPI_TLS_OK;
}

static TriPiTlsBundle *tls_build_bundle(const OsslApi *api,
                                        const TriPiTlsConfig *cfg,
                                        uint64_t generation,
                                        TriPiTlsError *out_err,
                                        char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_TLS_OK;

    if (tls_check_regular_readable_file(cfg->cert_path, "TLS certificate", err_buf, err_cap) != 0) {
        if (out_err) *out_err = TRIPI_TLS_ERR_BAD_CERT;
        return NULL;
    }
    if (tls_check_regular_readable_file(cfg->key_path, "TLS private key", err_buf, err_cap) != 0) {
        if (out_err) *out_err = TRIPI_TLS_ERR_BAD_KEY;
        return NULL;
    }
    if (cfg->ca_path && cfg->ca_path[0] != '\0') {
        if (tls_check_regular_readable_file(cfg->ca_path, "TLS CA bundle", err_buf, err_cap) != 0) {
            if (out_err) *out_err = TRIPI_TLS_ERR_BAD_CA;
            return NULL;
        }
    }

    api->ERR_clear_error();

    const OsslMethod *meth = api->TLS_server_method();
    if (!meth) {
        tls_format_ossl_err(api, "TLS_server_method failed", err_buf, err_cap);
        if (out_err) *out_err = TRIPI_TLS_ERR_IO;
        return NULL;
    }
    OsslCtx *sctx = api->SSL_CTX_new(meth);
    if (!sctx) {
        tls_format_ossl_err(api, "SSL_CTX_new failed", err_buf, err_cap);
        if (out_err) *out_err = TRIPI_TLS_ERR_OOM;
        return NULL;
    }

    /* Enforce TLS 1.2+ minimum, disable compression, legacy protocols, and renegotiation. */
    (void)api->SSL_CTX_set_options(sctx,
                                   OSSL_OP_NO_COMPRESSION |
                                   OSSL_OP_NO_TLSv1 |
                                   OSSL_OP_NO_TLSv1_1 |
                                   OSSL_OP_NO_RENEGOTIATION);
    if (api->SSL_CTX_ctrl(sctx, OSSL_CTRL_SET_MIN_PROTO_VERSION,
                          (long)cfg->min_version, NULL) != 1L) {
        tls_format_ossl_err(api, "failed to enforce minimum TLS protocol version", err_buf, err_cap);
        api->SSL_CTX_free(sctx);
        if (out_err) *out_err = TRIPI_TLS_ERR_INVALID_CONFIG;
        return NULL;
    }
    (void)api->SSL_CTX_ctrl(sctx, OSSL_CTRL_MODE,
                            OSSL_MODE_ENABLE_PARTIAL_WRITE |
                            OSSL_MODE_ACCEPT_MOVING_WRITE_BUFFER |
                            OSSL_MODE_AUTO_RETRY, NULL);

    /* Load certificate chain and private key. */
    if (api->SSL_CTX_use_certificate_chain_file(sctx, cfg->cert_path) != 1) {
        tls_format_ossl_err(api, "failed to load TLS certificate chain", err_buf, err_cap);
        api->SSL_CTX_free(sctx);
        if (out_err) *out_err = TRIPI_TLS_ERR_BAD_CERT;
        return NULL;
    }
    if (api->SSL_CTX_use_PrivateKey_file(sctx, cfg->key_path, OSSL_FILETYPE_PEM) != 1) {
        char local_err[256];
        local_err[0] = '\0';
        tls_format_ossl_err(api, "failed to load TLS private key", local_err, sizeof(local_err));
        if (err_buf && err_cap > 0u) {
            (void)snprintf(err_buf, err_cap, "%s", local_err);
        }
        api->SSL_CTX_free(sctx);
        /* OpenSSL 3+/4+ validates key-vs-cert match inline inside SSL_CTX_use_PrivateKey_file. */
        if (strstr(local_err, "mismatch") != NULL || strstr(local_err, "MISMATCH") != NULL) {
            if (out_err) *out_err = TRIPI_TLS_ERR_KEY_MISMATCH;
        } else {
            if (out_err) *out_err = TRIPI_TLS_ERR_BAD_KEY;
        }
        return NULL;
    }
    if (api->SSL_CTX_check_private_key(sctx) != 1) {
        tls_format_ossl_err(api, "TLS certificate and private key do not match", err_buf, err_cap);
        api->SSL_CTX_free(sctx);
        if (out_err) *out_err = TRIPI_TLS_ERR_KEY_MISMATCH;
        return NULL;
    }

    /* Fail closed on expired, not-yet-valid, or broken full certificate chain. */
    TriPiTlsError cerr = tls_validate_ctx_chain(api, sctx, true, err_buf, err_cap);
    if (cerr != TRIPI_TLS_OK) {
        api->SSL_CTX_free(sctx);
        if (out_err) *out_err = cerr;
        return NULL;
    }
    OsslX509 *leaf = api->SSL_CTX_get0_certificate(sctx);

    /* Optional CA bundle / mTLS client verification. */
    if (cfg->ca_path && cfg->ca_path[0] != '\0') {
        if (api->SSL_CTX_load_verify_locations(sctx, cfg->ca_path, NULL) != 1) {
            tls_format_ossl_err(api, "failed to load TLS CA bundle", err_buf, err_cap);
            api->SSL_CTX_free(sctx);
            if (out_err) *out_err = TRIPI_TLS_ERR_BAD_CA;
            return NULL;
        }
        if (cfg->require_client_cert) {
            api->SSL_CTX_set_verify(sctx, OSSL_VERIFY_PEER | OSSL_VERIFY_FAIL_IF_NO_PEER_CERT, NULL);
        }
    }

    /* Negotiate ALPN http/1.1 by default. */
    if (cfg->alpn_http11) {
        api->SSL_CTX_set_alpn_select_cb(sctx, tls_alpn_select_cb, (void *)api);
    }

    TriPiTlsBundle *b = (TriPiTlsBundle *)calloc(1u, sizeof(*b));
    if (!b) {
        api->SSL_CTX_free(sctx);
        tls_set_err(err_buf, err_cap, "out of memory allocating TLS bundle");
        if (out_err) *out_err = TRIPI_TLS_ERR_OOM;
        return NULL;
    }
    b->api                  = api;
    b->ssl_ctx              = sctx;
    b->generation           = generation;
    b->refcount             = 1u;
    b->min_version          = cfg->min_version;
    b->handshake_timeout_ms = cfg->handshake_timeout_ms
                            ? cfg->handshake_timeout_ms
                            : TRIPI_TLS_DEFAULT_HANDSHAKE_TIMEOUT_MS;
    b->alpn_http11          = cfg->alpn_http11;

    const OsslX509Name *subj = api->X509_get_subject_name(leaf);
    if (subj) {
        (void)api->X509_NAME_oneline(subj, b->cert_subject, (int)sizeof(b->cert_subject));
        b->cert_subject[sizeof(b->cert_subject) - 1u] = '\0';
    }
    if (tripi_sha256_file_full(cfg->cert_path, b->cert_sha256) != 0) {
        b->cert_sha256[0] = '\0';
    }
    return b;
}

TriPiTlsCtx *tripi_tls_ctx_create(const TriPiTlsConfig *cfg,
                                  TriPiTlsError *out_err,
                                  char *err_buf, size_t err_cap) {
    if (out_err) *out_err = TRIPI_TLS_OK;

    TriPiTlsError verr = tls_validate_config(cfg, err_buf, err_cap);
    if (verr != TRIPI_TLS_OK) {
        if (out_err) *out_err = verr;
        return NULL;
    }

    const OsslApi *api = tls_get_api(cfg->libssl_path, cfg->libcrypto_path, err_buf, err_cap);
    if (!api) {
        if (out_err) *out_err = TRIPI_TLS_ERR_NO_LIBRARY;
        return NULL;
    }

    TriPiTlsError berr = TRIPI_TLS_OK;
    TriPiTlsBundle *bundle = tls_build_bundle(api, cfg, 1u, &berr, err_buf, err_cap);
    if (!bundle) {
        if (out_err) *out_err = berr;
        return NULL;
    }

    TriPiTlsCtx *ctx = (TriPiTlsCtx *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        tls_bundle_unref(bundle);
        if (out_err) *out_err = TRIPI_TLS_ERR_OOM;
        tls_set_err(err_buf, err_cap, "out of memory allocating TLS context");
        return NULL;
    }

    pthread_condattr_t cattr;
    if (pthread_mutex_init(&ctx->mu, NULL) != 0) {
        tls_bundle_unref(bundle);
        free(ctx);
        if (out_err) *out_err = TRIPI_TLS_ERR_OOM;
        return NULL;
    }
    if (pthread_mutex_init(&ctx->reload_mu, NULL) != 0) {
        pthread_mutex_destroy(&ctx->mu);
        tls_bundle_unref(bundle);
        free(ctx);
        if (out_err) *out_err = TRIPI_TLS_ERR_OOM;
        return NULL;
    }
    if (pthread_condattr_init(&cattr) != 0 ||
        pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC) != 0 ||
        pthread_cond_init(&ctx->drain_cv, &cattr) != 0) {
        pthread_condattr_destroy(&cattr);
        pthread_mutex_destroy(&ctx->reload_mu);
        pthread_mutex_destroy(&ctx->mu);
        tls_bundle_unref(bundle);
        free(ctx);
        if (out_err) *out_err = TRIPI_TLS_ERR_OOM;
        return NULL;
    }
    pthread_condattr_destroy(&cattr);

    ctx->ctx_refcount         = 1u;
    ctx->api                  = api;
    ctx->current              = bundle;
    ctx->next_generation      = 2u;
    ctx->require_client_cert  = cfg->require_client_cert;
    ctx->min_version          = cfg->min_version;
    ctx->handshake_timeout_ms = bundle->handshake_timeout_ms;
    ctx->alpn_http11          = cfg->alpn_http11;
    (void)snprintf(ctx->cert_path, sizeof(ctx->cert_path), "%s", cfg->cert_path);
    (void)snprintf(ctx->key_path,  sizeof(ctx->key_path),  "%s", cfg->key_path);
    if (cfg->ca_path) {
        (void)snprintf(ctx->ca_path, sizeof(ctx->ca_path), "%s", cfg->ca_path);
    }
    return ctx;
}

TriPiTlsError tripi_tls_ctx_reload(TriPiTlsCtx *ctx,
                                   const TriPiTlsConfig *new_cfg,
                                   char *err_buf, size_t err_cap) {
    if (!ctx) {
        tls_set_err(err_buf, err_cap, "null TLS context");
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }

    /* Serialize concurrent reloads via reload_mu (never held by accept/active streams)
     * so bundles and config paths always publish in strictly monotonic generation order,
     * while building & validating the candidate bundle completely OUTSIDE ctx->mu. */
    char cert_copy[TRIPI_TLS_MAX_PATH_LEN];
    char key_copy[TRIPI_TLS_MAX_PATH_LEN];
    char ca_copy[TRIPI_TLS_MAX_PATH_LEN];
    TriPiTlsConfig eff;
    tripi_tls_config_default(&eff);

    pthread_mutex_lock(&ctx->reload_mu);

    pthread_mutex_lock(&ctx->mu);
    if (ctx->shutting_down) {
        pthread_mutex_unlock(&ctx->mu);
        pthread_mutex_unlock(&ctx->reload_mu);
        tls_set_err(err_buf, err_cap, "cannot reload TLS context during shutdown");
        return TRIPI_TLS_ERR_SHUTDOWN;
    }
    if (new_cfg) {
        eff = *new_cfg;
        if (eff.handshake_timeout_ms == 0u) eff.handshake_timeout_ms = ctx->handshake_timeout_ms;
    } else {
        (void)snprintf(cert_copy, sizeof(cert_copy), "%s", ctx->cert_path);
        (void)snprintf(key_copy,  sizeof(key_copy),  "%s", ctx->key_path);
        (void)snprintf(ca_copy,   sizeof(ca_copy),   "%s", ctx->ca_path);
        eff.cert_path            = cert_copy;
        eff.key_path             = key_copy;
        eff.ca_path              = ca_copy[0] ? ca_copy : NULL;
        eff.require_client_cert  = ctx->require_client_cert;
        eff.min_version          = ctx->min_version;
        eff.handshake_timeout_ms = ctx->handshake_timeout_ms;
        eff.alpn_http11          = ctx->alpn_http11;
    }
    const OsslApi *api = ctx->api;
    pthread_mutex_unlock(&ctx->mu);

    TriPiTlsError verr = tls_validate_config(&eff, err_buf, err_cap);
    if (verr != TRIPI_TLS_OK) {
        pthread_mutex_lock(&ctx->mu);
        ctx->reloads_failed++;
        pthread_mutex_unlock(&ctx->mu);
        pthread_mutex_unlock(&ctx->reload_mu);
        return verr;
    }

    TriPiTlsError berr = TRIPI_TLS_OK;
    TriPiTlsBundle *candidate = tls_build_bundle(api, &eff, 0u, &berr, err_buf, err_cap);
    if (!candidate) {
        pthread_mutex_lock(&ctx->mu);
        ctx->reloads_failed++;
        pthread_mutex_unlock(&ctx->mu);
        pthread_mutex_unlock(&ctx->reload_mu);
        return berr;
    }

    /* Atomic swap under ctx->mu; old bundle stays alive while any active connection holds a ref. */
    pthread_mutex_lock(&ctx->mu);
    if (ctx->shutting_down) {
        ctx->reloads_failed++;
        pthread_mutex_unlock(&ctx->mu);
        pthread_mutex_unlock(&ctx->reload_mu);
        tls_bundle_unref(candidate);
        tls_set_err(err_buf, err_cap, "TLS context entered shutdown during reload");
        return TRIPI_TLS_ERR_SHUTDOWN;
    }
    candidate->generation = ctx->next_generation++;
    TriPiTlsBundle *old = ctx->current;
    ctx->current = candidate;
    ctx->reloads_ok++;
    (void)snprintf(ctx->cert_path, sizeof(ctx->cert_path), "%s", eff.cert_path);
    (void)snprintf(ctx->key_path,  sizeof(ctx->key_path),  "%s", eff.key_path);
    if (eff.ca_path && eff.ca_path[0] != '\0') {
        (void)snprintf(ctx->ca_path, sizeof(ctx->ca_path), "%s", eff.ca_path);
    } else {
        ctx->ca_path[0] = '\0';
    }
    ctx->require_client_cert  = eff.require_client_cert;
    ctx->min_version          = eff.min_version;
    ctx->handshake_timeout_ms = candidate->handshake_timeout_ms;
    ctx->alpn_http11          = eff.alpn_http11;
    pthread_mutex_unlock(&ctx->mu);
    pthread_mutex_unlock(&ctx->reload_mu);

    if (old) tls_bundle_unref(old);
    return TRIPI_TLS_OK;
}

void tripi_tls_ctx_begin_shutdown(TriPiTlsCtx *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->mu);
    ctx->shutting_down = true;
    pthread_cond_broadcast(&ctx->drain_cv);
    pthread_mutex_unlock(&ctx->mu);
}

TriPiTlsError tripi_tls_ctx_wait_drain(TriPiTlsCtx *ctx, uint32_t timeout_ms) {
    if (!ctx) return TRIPI_TLS_ERR_INVALID_CONFIG;
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return TRIPI_TLS_ERR_IO;
    ts.tv_sec  += (time_t)(timeout_ms / 1000u);
    ts.tv_nsec += (long)((timeout_ms % 1000u) * 1000000u);
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }

    pthread_mutex_lock(&ctx->mu);
    ctx->shutting_down = true;
    while (ctx->active_conns > 0u) {
        int rc = pthread_cond_timedwait(&ctx->drain_cv, &ctx->mu, &ts);
        if (rc == ETIMEDOUT) break;
    }
    bool drained = (ctx->active_conns == 0u);
    pthread_mutex_unlock(&ctx->mu);
    return drained ? TRIPI_TLS_OK : TRIPI_TLS_ERR_BUSY;
}

void tripi_tls_ctx_destroy(TriPiTlsCtx *ctx) {
    if (!ctx) return;
    tripi_tls_ctx_begin_shutdown(ctx);
    tls_ctx_unref_locked_or_free(ctx);
}

void tripi_tls_ctx_get_stats(TriPiTlsCtx *ctx, TriPiTlsStats *out) {
    if (!ctx || !out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&ctx->mu);
    out->active_conns       = ctx->active_conns;
    out->handshakes_ok      = ctx->handshakes_ok;
    out->handshakes_timeout = ctx->handshakes_timeout;
    out->handshakes_failed  = ctx->handshakes_failed;
    out->reloads_ok         = ctx->reloads_ok;
    out->reloads_failed     = ctx->reloads_failed;
    out->shutting_down      = ctx->shutting_down;
    if (ctx->current) {
        out->current_generation  = ctx->current->generation;
        out->current_bundle_refs = __atomic_load_n(&ctx->current->refcount, __ATOMIC_ACQUIRE);
        (void)snprintf(out->cert_subject, sizeof(out->cert_subject), "%s",
                       ctx->current->cert_subject);
        (void)snprintf(out->cert_sha256, sizeof(out->cert_sha256), "%s",
                       ctx->current->cert_sha256);
    }
    pthread_mutex_unlock(&ctx->mu);
}

/* ============================================================================
 * Bounded Handshake Engine (Server Accept & Client Connect)
 * ============================================================================ */

static TriPiTlsError tls_drive_handshake(const OsslApi *api, OsslSsl *ssl, int fd,
                                         bool is_server, uint32_t timeout_ms,
                                         const volatile sig_atomic_t *shutdown_flag,
                                         int stop_efd,
                                         char *err_buf, size_t err_cap) {
    double deadline = tripi_mono_sec() + (double)timeout_ms * 1e-3;
    api->ERR_clear_error();

    for (;;) {
        if (tls_is_shutting_down(shutdown_flag)) {
            tls_set_err(err_buf, err_cap, "TLS handshake aborted by shutdown");
            return TRIPI_TLS_ERR_SHUTDOWN;
        }
        api->ERR_clear_error();
        int rc = is_server ? api->SSL_accept(ssl) : api->SSL_connect(ssl);
        if (rc == 1) {
            return TRIPI_TLS_OK;
        }
        int ssl_err = api->SSL_get_error(ssl, rc);
        if (ssl_err == OSSL_ERROR_WANT_READ || ssl_err == OSSL_ERROR_WANT_WRITE) {
            double rem_ms = (deadline - tripi_mono_sec()) * 1000.0;
            if (rem_ms <= 0.0) {
                tls_set_err(err_buf, err_cap, "TLS handshake timed out after %u ms", timeout_ms);
                return TRIPI_TLS_ERR_HANDSHAKE_TIMEOUT;
            }
            int wait_ms = (rem_ms > (double)INT_MAX) ? INT_MAX : (int)(rem_ms + 0.999);
            if (wait_ms <= 0) wait_ms = 1;
            short ev = (ssl_err == OSSL_ERROR_WANT_READ) ? POLLIN : POLLOUT;
            short rev = 0;
            int pr = tls_poll_fd(fd, ev, wait_ms, shutdown_flag, stop_efd, &rev);
            if (pr == 0) {
                tls_set_err(err_buf, err_cap, "TLS handshake timed out after %u ms", timeout_ms);
                return TRIPI_TLS_ERR_HANDSHAKE_TIMEOUT;
            }
            if (pr == -2) {
                tls_set_err(err_buf, err_cap, "TLS handshake aborted by shutdown");
                return TRIPI_TLS_ERR_SHUTDOWN;
            }
            if (pr < 0) {
                tls_set_err(err_buf, err_cap, "poll error during TLS handshake: %s", strerror(errno));
                return TRIPI_TLS_ERR_HANDSHAKE_FAILED;
            }
            continue;
        }
        tls_format_ossl_err(api, is_server ? "TLS server handshake failed" : "TLS client handshake failed",
                            err_buf, err_cap);
        return TRIPI_TLS_ERR_HANDSHAKE_FAILED;
    }
}

TriPiTlsError tripi_tls_accept(TriPiTlsCtx *ctx, int fd, bool owns_fd,
                               uint32_t timeout_ms_override,
                               volatile sig_atomic_t *shutdown_flag,
                               int stop_efd,
                               TriPiTlsConn **out_conn,
                               char *err_buf, size_t err_cap) {
    if (out_conn) *out_conn = NULL;
    if (!ctx || fd < 0 || !out_conn) {
        tls_set_err(err_buf, err_cap, "invalid tripi_tls_accept arguments");
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }

    pthread_mutex_lock(&ctx->mu);
    if (ctx->shutting_down || !ctx->current) {
        pthread_mutex_unlock(&ctx->mu);
        if (owns_fd) (void)close(fd);
        tls_set_err(err_buf, err_cap, "TLS context is shutting down");
        return TRIPI_TLS_ERR_SHUTDOWN;
    }
    TriPiTlsBundle *bundle = ctx->current;
    tls_bundle_ref(bundle);
    ctx->ctx_refcount++;
    ctx->active_conns++;
    const OsslApi *api = ctx->api;
    pthread_mutex_unlock(&ctx->mu);

    uint32_t tms = timeout_ms_override ? timeout_ms_override : bundle->handshake_timeout_ms;

    /* Ongoing certificate expiry check: fail closed if the active leaf or chain
     * certificate has expired since startup/reload. */
    TriPiTlsError exp_err = tls_validate_ctx_chain(api, bundle->ssl_ctx, false, err_buf, err_cap);
    if (exp_err != TRIPI_TLS_OK) {
        if (owns_fd) (void)close(fd);
        pthread_mutex_lock(&ctx->mu);
        ctx->handshakes_failed++;
        if (ctx->active_conns > 0u) ctx->active_conns--;
        if (ctx->active_conns == 0u) pthread_cond_broadcast(&ctx->drain_cv);
        pthread_mutex_unlock(&ctx->mu);
        tls_bundle_unref(bundle);
        tls_ctx_unref_locked_or_free(ctx);
        return exp_err;
    }

    (void)tls_set_nonblock(fd, true, NULL);

    OsslSsl *ssl = api->SSL_new(bundle->ssl_ctx);
    if (!ssl || api->SSL_set_fd(ssl, fd) != 1) {
        if (ssl) api->SSL_free(ssl);
        if (owns_fd) (void)close(fd);
        pthread_mutex_lock(&ctx->mu);
        ctx->handshakes_failed++;
        if (ctx->active_conns > 0u) ctx->active_conns--;
        if (ctx->active_conns == 0u) pthread_cond_broadcast(&ctx->drain_cv);
        pthread_mutex_unlock(&ctx->mu);
        tls_bundle_unref(bundle);
        tls_ctx_unref_locked_or_free(ctx);
        tls_set_err(err_buf, err_cap, "failed creating SSL connection handle");
        return TRIPI_TLS_ERR_OOM;
    }

    TriPiTlsError herr = tls_drive_handshake(api, ssl, fd, true, tms,
                                             shutdown_flag, stop_efd, err_buf, err_cap);
    if (herr != TRIPI_TLS_OK) {
        api->SSL_free(ssl);
        if (owns_fd) (void)close(fd);
        pthread_mutex_lock(&ctx->mu);
        if (herr == TRIPI_TLS_ERR_HANDSHAKE_TIMEOUT) ctx->handshakes_timeout++;
        else ctx->handshakes_failed++;
        if (ctx->active_conns > 0u) ctx->active_conns--;
        if (ctx->active_conns == 0u) pthread_cond_broadcast(&ctx->drain_cv);
        pthread_mutex_unlock(&ctx->mu);
        tls_bundle_unref(bundle);
        tls_ctx_unref_locked_or_free(ctx);
        return herr;
    }

    TriPiTlsConn *conn = (TriPiTlsConn *)calloc(1u, sizeof(*conn));
    if (!conn) {
        api->SSL_free(ssl);
        if (owns_fd) (void)close(fd);
        pthread_mutex_lock(&ctx->mu);
        ctx->handshakes_failed++;
        if (ctx->active_conns > 0u) ctx->active_conns--;
        if (ctx->active_conns == 0u) pthread_cond_broadcast(&ctx->drain_cv);
        pthread_mutex_unlock(&ctx->mu);
        tls_bundle_unref(bundle);
        tls_ctx_unref_locked_or_free(ctx);
        tls_set_err(err_buf, err_cap, "out of memory allocating TLS connection");
        return TRIPI_TLS_ERR_OOM;
    }

    conn->api               = api;
    conn->owner_ctx         = ctx;
    conn->bundle            = bundle;
    conn->ssl               = ssl;
    conn->fd                = fd;
    conn->owns_fd           = owns_fd;
    conn->bundle_generation = bundle->generation;
    conn->shutdown_flag     = shutdown_flag;
    conn->stop_efd          = stop_efd;

    pthread_mutex_lock(&ctx->mu);
    ctx->handshakes_ok++;
    pthread_mutex_unlock(&ctx->mu);

    *out_conn = conn;
    return TRIPI_TLS_OK;
}

static bool tls_classify_server_name(const char *server_name, char ip_out[64], bool *out_is_ip) {
    if (ip_out) ip_out[0] = '\0';
    if (out_is_ip) *out_is_ip = false;
    if (!server_name || server_name[0] == '\0') return false;
    size_t slen = strlen(server_name);
    if (slen > 255u) return false;
    for (size_t i = 0u; i < slen; i++) {
        unsigned char ch = (unsigned char)server_name[i];
        if (ch <= 0x20u || ch >= 0x7Fu) return false;
    }

    /* Handle optional bracketed IPv6 literal such as "[::1]" */
    const char *cand = server_name;
    char unbracket[64];
    if (server_name[0] == '[') {
        if (slen < 3u || server_name[slen - 1u] != ']' || (slen - 2u) >= sizeof(unbracket)) {
            return false;
        }
        memcpy(unbracket, server_name + 1u, slen - 2u);
        unbracket[slen - 2u] = '\0';
        struct in6_addr v6;
        if (inet_pton(AF_INET6, unbracket, &v6) != 1) return false;
        if (ip_out) (void)snprintf(ip_out, 64u, "%s", unbracket);
        if (out_is_ip) *out_is_ip = true;
        return true;
    }

    struct in_addr v4;
    if (inet_pton(AF_INET, cand, &v4) == 1) {
        if (ip_out) (void)snprintf(ip_out, 64u, "%s", cand);
        if (out_is_ip) *out_is_ip = true;
        return true;
    }
    struct in6_addr v6;
    if (inet_pton(AF_INET6, cand, &v6) == 1) {
        if (ip_out) (void)snprintf(ip_out, 64u, "%s", cand);
        if (out_is_ip) *out_is_ip = true;
        return true;
    }

    /* DNS hostname: disallow brackets, colons, slashes, and path delimiters */
    for (size_t i = 0u; i < slen; i++) {
        char ch = server_name[i];
        if (ch == '[' || ch == ']' || ch == ':' || ch == '/' || ch == '\\' ||
            ch == '?' || ch == '#' || ch == '@') {
            return false;
        }
    }
    return true;
}

void tripi_tls_client_config_default(TriPiTlsClientConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_version          = TRIPI_TLS_VER_1_2;
    cfg->handshake_timeout_ms = TRIPI_TLS_DEFAULT_HANDSHAKE_TIMEOUT_MS;
    cfg->alpn_http11          = true;
    cfg->verify_peer          = true;
}

TriPiTlsError tripi_tls_client_connect(const TriPiTlsClientConfig *cfg,
                                       int fd, bool owns_fd,
                                       volatile sig_atomic_t *shutdown_flag,
                                       int stop_efd,
                                       TriPiTlsConn **out_conn,
                                       char *err_buf, size_t err_cap) {
    if (out_conn) *out_conn = NULL;
    if (fd < 0 || !out_conn) {
        tls_set_err(err_buf, err_cap, "invalid client TLS connect arguments");
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }

    TriPiTlsClientConfig def;
    tripi_tls_client_config_default(&def);
    const TriPiTlsClientConfig *c = cfg ? cfg : &def;

    bool has_sname = (c->server_name && c->server_name[0] != '\0');
    bool sname_is_ip = false;
    char sname_ip[64];
    sname_ip[0] = '\0';
    if (c->verify_peer) {
        if (!has_sname || !tls_classify_server_name(c->server_name, sname_ip, &sname_is_ip)) {
            if (owns_fd) (void)close(fd);
            tls_set_err(err_buf, err_cap,
                        "TLS verify_peer=true requires a valid server_name (hostname or IP literal)");
            return TRIPI_TLS_ERR_INVALID_CONFIG;
        }
    } else if (has_sname) {
        if (!tls_classify_server_name(c->server_name, sname_ip, &sname_is_ip)) {
            if (owns_fd) (void)close(fd);
            tls_set_err(err_buf, err_cap, "invalid TLS client server_name");
            return TRIPI_TLS_ERR_INVALID_CONFIG;
        }
    }

    const OsslApi *api = tls_get_api(NULL, NULL, err_buf, err_cap);
    if (!api) {
        if (owns_fd) (void)close(fd);
        return TRIPI_TLS_ERR_NO_LIBRARY;
    }

    api->ERR_clear_error();
    OsslCtx *cctx = api->SSL_CTX_new(api->TLS_client_method());
    if (!cctx) {
        if (owns_fd) (void)close(fd);
        tls_format_ossl_err(api, "client SSL_CTX_new failed", err_buf, err_cap);
        return TRIPI_TLS_ERR_OOM;
    }
    (void)api->SSL_CTX_set_options(cctx,
                                   OSSL_OP_NO_COMPRESSION |
                                   OSSL_OP_NO_TLSv1 |
                                   OSSL_OP_NO_TLSv1_1 |
                                   OSSL_OP_NO_RENEGOTIATION);
    TriPiTlsVersion min_v = c->min_version ? c->min_version : TRIPI_TLS_VER_1_2;
    if (api->SSL_CTX_ctrl(cctx, OSSL_CTRL_SET_MIN_PROTO_VERSION, (long)min_v, NULL) != 1L) {
        tls_format_ossl_err(api, "client failed to enforce minimum TLS protocol version", err_buf, err_cap);
        api->SSL_CTX_free(cctx);
        if (owns_fd) (void)close(fd);
        return TRIPI_TLS_ERR_INVALID_CONFIG;
    }
    (void)api->SSL_CTX_ctrl(cctx, OSSL_CTRL_MODE,
                            OSSL_MODE_ENABLE_PARTIAL_WRITE |
                            OSSL_MODE_ACCEPT_MOVING_WRITE_BUFFER |
                            OSSL_MODE_AUTO_RETRY, NULL);

    if (c->verify_peer) {
        if (c->ca_path && c->ca_path[0] != '\0') {
            if (api->SSL_CTX_load_verify_locations(cctx, c->ca_path, NULL) != 1) {
                tls_format_ossl_err(api, "client failed loading CA bundle", err_buf, err_cap);
                api->SSL_CTX_free(cctx);
                if (owns_fd) (void)close(fd);
                return TRIPI_TLS_ERR_BAD_CA;
            }
        } else {
            if (api->SSL_CTX_set_default_verify_paths(cctx) != 1) {
                tls_format_ossl_err(api, "client failed loading default system CA trust store",
                                    err_buf, err_cap);
                api->SSL_CTX_free(cctx);
                if (owns_fd) (void)close(fd);
                return TRIPI_TLS_ERR_BAD_CA;
            }
        }
        api->SSL_CTX_set_verify(cctx, OSSL_VERIFY_PEER, NULL);
    } else {
        api->SSL_CTX_set_verify(cctx, OSSL_VERIFY_NONE, NULL);
    }

    if (c->client_cert_path && c->client_cert_path[0] != '\0' &&
        c->client_key_path  && c->client_key_path[0]  != '\0') {
        if (api->SSL_CTX_use_certificate_chain_file(cctx, c->client_cert_path) != 1 ||
            api->SSL_CTX_use_PrivateKey_file(cctx, c->client_key_path, OSSL_FILETYPE_PEM) != 1 ||
            api->SSL_CTX_check_private_key(cctx) != 1) {
            tls_format_ossl_err(api, "client mTLS credentials invalid", err_buf, err_cap);
            api->SSL_CTX_free(cctx);
            if (owns_fd) (void)close(fd);
            return TRIPI_TLS_ERR_BAD_CERT;
        }
    }

    if (c->alpn_http11) {
        (void)api->SSL_CTX_set_alpn_protos(cctx, kAlpnHttp11, (unsigned int)sizeof(kAlpnHttp11));
    }

    (void)tls_set_nonblock(fd, true, NULL);
    OsslSsl *ssl = api->SSL_new(cctx);
    if (!ssl || api->SSL_set_fd(ssl, fd) != 1) {
        if (ssl) api->SSL_free(ssl);
        api->SSL_CTX_free(cctx);
        if (owns_fd) (void)close(fd);
        return TRIPI_TLS_ERR_OOM;
    }

    /* Send SNI for DNS hostnames (never IP literals per RFC 6066 §3). */
    if (has_sname && !sname_is_ip) {
        if (api->SSL_ctrl(ssl, OSSL_CTRL_SET_TLSEXT_HOSTNAME,
                          OSSL_TLSEXT_NAMETYPE_HOST_NAME, (void *)c->server_name) != 1L) {
            tls_format_ossl_err(api, "failed setting TLS SNI server_name", err_buf, err_cap);
            api->SSL_free(ssl);
            api->SSL_CTX_free(cctx);
            if (owns_fd) (void)close(fd);
            return TRIPI_TLS_ERR_INVALID_CONFIG;
        }
    }

    /* Enforce peer hostname or IP identity verification against the server certificate. */
    if (c->verify_peer) {
        if (sname_is_ip) {
            OsslX509VerifyParam *vp = api->SSL_get0_param(ssl);
            if (!vp || api->X509_VERIFY_PARAM_set1_ip_asc(vp, sname_ip) != 1) {
                tls_format_ossl_err(api, "failed configuring TLS IP certificate verification",
                                    err_buf, err_cap);
                api->SSL_free(ssl);
                api->SSL_CTX_free(cctx);
                if (owns_fd) (void)close(fd);
                return TRIPI_TLS_ERR_INVALID_CONFIG;
            }
        } else {
            if (api->SSL_set1_host(ssl, c->server_name) != 1) {
                tls_format_ossl_err(api, "failed configuring TLS hostname verification",
                                    err_buf, err_cap);
                api->SSL_free(ssl);
                api->SSL_CTX_free(cctx);
                if (owns_fd) (void)close(fd);
                return TRIPI_TLS_ERR_INVALID_CONFIG;
            }
        }
    }

    uint32_t tms = c->handshake_timeout_ms
                 ? c->handshake_timeout_ms
                 : TRIPI_TLS_DEFAULT_HANDSHAKE_TIMEOUT_MS;
    TriPiTlsError herr = tls_drive_handshake(api, ssl, fd, false, tms,
                                             shutdown_flag, stop_efd, err_buf, err_cap);
    if (herr != TRIPI_TLS_OK) {
        api->SSL_free(ssl);
        api->SSL_CTX_free(cctx);
        if (owns_fd) (void)close(fd);
        return herr;
    }

    TriPiTlsConn *conn = (TriPiTlsConn *)calloc(1u, sizeof(*conn));
    if (!conn) {
        api->SSL_free(ssl);
        api->SSL_CTX_free(cctx);
        if (owns_fd) (void)close(fd);
        return TRIPI_TLS_ERR_OOM;
    }
    conn->api           = api;
    conn->client_ctx    = cctx;
    conn->ssl           = ssl;
    conn->fd            = fd;
    conn->owns_fd       = owns_fd;
    conn->shutdown_flag = shutdown_flag;
    conn->stop_efd      = stop_efd;
    *out_conn = conn;
    return TRIPI_TLS_OK;
}

uint64_t tripi_tls_conn_bundle_generation(const TriPiTlsConn *conn) {
    return conn ? conn->bundle_generation : 0u;
}

const char *tripi_tls_conn_protocol_version(const TriPiTlsConn *conn) {
    if (!conn || !conn->ssl || !conn->api || !conn->api->SSL_get_version) return "";
    const char *v = conn->api->SSL_get_version(conn->ssl);
    return v ? v : "";
}

void tripi_tls_conn_alpn(const TriPiTlsConn *conn, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    out[0] = '\0';
    if (!conn || !conn->ssl || !conn->api || !conn->api->SSL_get0_alpn_selected) return;
    const unsigned char *proto = NULL;
    unsigned int plen = 0u;
    conn->api->SSL_get0_alpn_selected(conn->ssl, &proto, &plen);
    if (proto && plen > 0u) {
        size_t n = plen < (out_cap - 1u) ? (size_t)plen : (out_cap - 1u);
        memcpy(out, proto, n);
        out[n] = '\0';
    }
}

void tripi_tls_conn_peer_subject(const TriPiTlsConn *conn, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    out[0] = '\0';
    if (!conn || !conn->ssl || !conn->api || !conn->api->SSL_get_peer_cert) return;
    OsslX509 *peer = conn->api->SSL_get_peer_cert(conn->ssl);
    if (!peer) return;
    const OsslX509Name *subj = conn->api->X509_get_subject_name(peer);
    if (subj) {
        (void)conn->api->X509_NAME_oneline(subj, out, (int)out_cap);
        out[out_cap - 1u] = '\0';
    }
    conn->api->X509_free(peer);
}

int tripi_tls_conn_shutdown(TriPiTlsConn *conn, int timeout_ms) {
    if (!conn || !conn->ssl || conn->shutdown_done) return 0;
    conn->shutdown_done = true;

    double deadline = (timeout_ms >= 0) ? (tripi_mono_sec() + (double)timeout_ms * 1e-3) : -1.0;
    for (int step = 0; step < 8; step++) {
        conn->api->ERR_clear_error();
        int rc = conn->api->SSL_shutdown(conn->ssl);
        if (rc == 1) return 0;
        if (rc == 0) {
            /* Unidirectional close_notify sent cleanly; bounded wait for peer alert or return. */
            if (timeout_ms == 0) return 0;
            continue;
        }
        int err = conn->api->SSL_get_error(conn->ssl, rc);
        if (err == OSSL_ERROR_WANT_READ || err == OSSL_ERROR_WANT_WRITE) {
            int rem_ms = 0;
            if (deadline >= 0.0) {
                double d = (deadline - tripi_mono_sec()) * 1000.0;
                if (d <= 0.0) return 0;
                rem_ms = (int)(d + 0.999);
            } else {
                rem_ms = 250;
            }
            short ev = (err == OSSL_ERROR_WANT_READ) ? POLLIN : POLLOUT;
            short rev = 0;
            int pr = tls_poll_fd(conn->fd, ev, rem_ms, conn->shutdown_flag, conn->stop_efd, &rev);
            if (pr <= 0) return 0;
            continue;
        }
        return -1;
    }
    return 0;
}

void tripi_tls_conn_destroy(TriPiTlsConn *conn) {
    if (!conn) return;
    if (conn->ssl && !conn->shutdown_done) {
        /* Best-effort non-blocking close_notify before freeing SSL handle. */
        (void)tripi_tls_conn_shutdown(conn, 0);
    }
    if (conn->ssl && conn->api && conn->api->SSL_free) {
        conn->api->SSL_free(conn->ssl);
        conn->ssl = NULL;
    }
    if (conn->owns_fd && conn->fd >= 0) {
        (void)close(conn->fd);
        conn->fd = -1;
    }
    if (conn->client_ctx && conn->api && conn->api->SSL_CTX_free) {
        conn->api->SSL_CTX_free(conn->client_ctx);
        conn->client_ctx = NULL;
    }
    TriPiTlsBundle *bundle = conn->bundle;
    TriPiTlsCtx *owner = conn->owner_ctx;
    conn->bundle = NULL;
    conn->owner_ctx = NULL;
    free(conn);

    if (bundle) tls_bundle_unref(bundle);
    if (owner) {
        pthread_mutex_lock(&owner->mu);
        if (owner->active_conns > 0u) owner->active_conns--;
        if (owner->active_conns == 0u) pthread_cond_broadcast(&owner->drain_cv);
        pthread_mutex_unlock(&owner->mu);
        tls_ctx_unref_locked_or_free(owner);
    }
}

/* ============================================================================
 * Common Transport Operations: Plaintext Socket Implementation
 * ============================================================================ */

typedef struct {
    int                    fd;
    bool                   owns_fd;
    volatile sig_atomic_t *shutdown_flag;
    int                    stop_efd;
} PlainTransportImpl;

static ssize_t plain_tp_read(void *impl, void *buf, size_t len, int timeout_ms,
                             TriPiTransportIoStatus *out_status) {
    PlainTransportImpl *p = (PlainTransportImpl *)impl;
    if (out_status) *out_status = TRIPI_TP_IO_OK;
    if (!p || p->fd < 0 || (!buf && len > 0u)) {
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
    if (len == 0u) return 0;

    double deadline = (timeout_ms > 0) ? (tripi_mono_sec() + (double)timeout_ms * 1e-3) : -1.0;

    for (;;) {
        if (tls_is_shutting_down(p->shutdown_flag)) {
            if (out_status) *out_status = TRIPI_TP_IO_SHUTDOWN;
            return -1;
        }
        ssize_t n = recv(p->fd, buf, len, MSG_DONTWAIT);
        if (n > 0) return n;
        if (n == 0) {
            if (out_status) *out_status = TRIPI_TP_IO_EOF;
            return 0;
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (timeout_ms == 0) {
                if (out_status) *out_status = TRIPI_TP_IO_WOULD_BLOCK;
                return -1;
            }
            int wait_ms = -1;
            if (deadline >= 0.0) {
                double rem = (deadline - tripi_mono_sec()) * 1000.0;
                if (rem <= 0.0) {
                    if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                    return -1;
                }
                wait_ms = (int)(rem + 0.999);
            }
            short rev = 0;
            int pr = tls_poll_fd(p->fd, POLLIN, wait_ms, p->shutdown_flag, p->stop_efd, &rev);
            if (pr == 0) {
                if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                return -1;
            }
            if (pr == -2) {
                if (out_status) *out_status = TRIPI_TP_IO_SHUTDOWN;
                return -1;
            }
            if (pr < 0) {
                if (out_status) *out_status = TRIPI_TP_IO_ERROR;
                return -1;
            }
            continue;
        }
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
}

static ssize_t plain_tp_write(void *impl, const void *buf, size_t len, int timeout_ms,
                              TriPiTransportIoStatus *out_status) {
    PlainTransportImpl *p = (PlainTransportImpl *)impl;
    if (out_status) *out_status = TRIPI_TP_IO_OK;
    if (!p || p->fd < 0 || (!buf && len > 0u)) {
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
    if (len == 0u) return 0;

    double deadline = (timeout_ms > 0) ? (tripi_mono_sec() + (double)timeout_ms * 1e-3) : -1.0;

    for (;;) {
        if (tls_is_shutting_down(p->shutdown_flag)) {
            if (out_status) *out_status = TRIPI_TP_IO_SHUTDOWN;
            return -1;
        }
        ssize_t n = send(p->fd, buf, len, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) return n;
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (timeout_ms == 0) {
                if (out_status) *out_status = TRIPI_TP_IO_WOULD_BLOCK;
                return -1;
            }
            int wait_ms = -1;
            if (deadline >= 0.0) {
                double rem = (deadline - tripi_mono_sec()) * 1000.0;
                if (rem <= 0.0) {
                    if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                    return -1;
                }
                wait_ms = (int)(rem + 0.999);
            }
            short rev = 0;
            int pr = tls_poll_fd(p->fd, POLLOUT, wait_ms, p->shutdown_flag, p->stop_efd, &rev);
            if (pr == 0) {
                if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                return -1;
            }
            if (pr == -2) {
                if (out_status) *out_status = TRIPI_TP_IO_SHUTDOWN;
                return -1;
            }
            if (pr < 0) {
                if (out_status) *out_status = TRIPI_TP_IO_ERROR;
                return -1;
            }
            continue;
        }
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
}

static int plain_tp_write_all(void *impl, const void *buf, size_t len, int timeout_ms,
                              TriPiTransportIoStatus *out_status) {
    if (out_status) *out_status = TRIPI_TP_IO_OK;
    if (len == 0u) return 0;
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    double deadline = (timeout_ms > 0) ? (tripi_mono_sec() + (double)timeout_ms * 1e-3) : -1.0;

    while (off < len) {
        int rem_ms = timeout_ms;
        if (deadline >= 0.0) {
            double rem = (deadline - tripi_mono_sec()) * 1000.0;
            if (rem <= 0.0) {
                if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                return -1;
            }
            rem_ms = (int)(rem + 0.999);
        }
        TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
        ssize_t n = plain_tp_write(impl, p + off, len - off, rem_ms, &st);
        if (n <= 0) {
            if (out_status) *out_status = st;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

static int plain_tp_poll(void *impl, short events, int timeout_ms, short *out_revents) {
    PlainTransportImpl *p = (PlainTransportImpl *)impl;
    if (!p || p->fd < 0) return -1;
    return tls_poll_fd(p->fd, events, timeout_ms, p->shutdown_flag, p->stop_efd, out_revents);
}

static size_t plain_tp_pending(void *impl) {
    (void)impl;
    return 0u;
}

static int plain_tp_fd(void *impl) {
    PlainTransportImpl *p = (PlainTransportImpl *)impl;
    return p ? p->fd : -1;
}

static bool plain_tp_is_tls(void *impl) {
    (void)impl;
    return false;
}

static int plain_tp_shutdown(void *impl, int timeout_ms) {
    (void)impl;
    (void)timeout_ms;
    return 0;
}

static void plain_tp_destroy(void *impl) {
    PlainTransportImpl *p = (PlainTransportImpl *)impl;
    if (!p) return;
    if (p->owns_fd && p->fd >= 0) {
        (void)close(p->fd);
        p->fd = -1;
    }
    free(p);
}

static const TriPiTransportOps kPlainTransportOps = {
    .read      = plain_tp_read,
    .write     = plain_tp_write,
    .write_all = plain_tp_write_all,
    .poll      = plain_tp_poll,
    .pending   = plain_tp_pending,
    .fd        = plain_tp_fd,
    .is_tls    = plain_tp_is_tls,
    .shutdown  = plain_tp_shutdown,
    .destroy   = plain_tp_destroy,
};

/* ============================================================================
 * Common Transport Operations: TLS Implementation
 * ============================================================================ */

typedef struct {
    TriPiTlsConn *conn;
    bool          owns_conn;
} TlsTransportImpl;

static ssize_t tls_tp_read(void *impl, void *buf, size_t len, int timeout_ms,
                           TriPiTransportIoStatus *out_status) {
    TlsTransportImpl *t = (TlsTransportImpl *)impl;
    if (out_status) *out_status = TRIPI_TP_IO_OK;
    if (!t || !t->conn || !t->conn->ssl || (!buf && len > 0u)) {
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
    if (len == 0u) return 0;

    TriPiTlsConn *c = t->conn;
    int req = (len > (size_t)INT_MAX) ? INT_MAX : (int)len;
    double deadline = (timeout_ms > 0) ? (tripi_mono_sec() + (double)timeout_ms * 1e-3) : -1.0;

    for (;;) {
        if (tls_is_shutting_down(c->shutdown_flag)) {
            if (out_status) *out_status = TRIPI_TP_IO_SHUTDOWN;
            return -1;
        }
        c->api->ERR_clear_error();
        int n = c->api->SSL_read(c->ssl, buf, req);
        if (n > 0) return (ssize_t)n;

        int err = c->api->SSL_get_error(c->ssl, n);
        if (err == OSSL_ERROR_ZERO_RETURN) {
            if (out_status) *out_status = TRIPI_TP_IO_EOF;
            return 0;
        }
        if (err == OSSL_ERROR_WANT_READ || err == OSSL_ERROR_WANT_WRITE) {
            if (timeout_ms == 0) {
                if (out_status) {
                    *out_status = (err == OSSL_ERROR_WANT_WRITE)
                                ? TRIPI_TP_IO_WANT_WRITE : TRIPI_TP_IO_WOULD_BLOCK;
                }
                return -1;
            }
            int wait_ms = -1;
            if (deadline >= 0.0) {
                double rem = (deadline - tripi_mono_sec()) * 1000.0;
                if (rem <= 0.0) {
                    if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                    return -1;
                }
                wait_ms = (int)(rem + 0.999);
            }
            short ev = (err == OSSL_ERROR_WANT_READ) ? POLLIN : POLLOUT;
            short rev = 0;
            int pr = tls_poll_fd(c->fd, ev, wait_ms, c->shutdown_flag, c->stop_efd, &rev);
            if (pr == 0) {
                if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                return -1;
            }
            if (pr == -2) {
                if (out_status) *out_status = TRIPI_TP_IO_SHUTDOWN;
                return -1;
            }
            if (pr < 0) {
                if (out_status) *out_status = TRIPI_TP_IO_ERROR;
                return -1;
            }
            continue;
        }
        if (err == OSSL_ERROR_SYSCALL && n == 0) {
            if (out_status) *out_status = TRIPI_TP_IO_EOF;
            return 0;
        }
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
}

static ssize_t tls_tp_write(void *impl, const void *buf, size_t len, int timeout_ms,
                            TriPiTransportIoStatus *out_status) {
    TlsTransportImpl *t = (TlsTransportImpl *)impl;
    if (out_status) *out_status = TRIPI_TP_IO_OK;
    if (!t || !t->conn || !t->conn->ssl || (!buf && len > 0u)) {
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
    if (len == 0u) return 0;

    TriPiTlsConn *c = t->conn;
    int req = (len > (size_t)INT_MAX) ? INT_MAX : (int)len;
    double deadline = (timeout_ms > 0) ? (tripi_mono_sec() + (double)timeout_ms * 1e-3) : -1.0;

    for (;;) {
        if (tls_is_shutting_down(c->shutdown_flag)) {
            if (out_status) *out_status = TRIPI_TP_IO_SHUTDOWN;
            return -1;
        }
        c->api->ERR_clear_error();
        int n = c->api->SSL_write(c->ssl, buf, req);
        if (n > 0) return (ssize_t)n;

        int err = c->api->SSL_get_error(c->ssl, n);
        if (err == OSSL_ERROR_WANT_READ || err == OSSL_ERROR_WANT_WRITE) {
            if (timeout_ms == 0) {
                if (out_status) {
                    *out_status = (err == OSSL_ERROR_WANT_WRITE)
                                ? TRIPI_TP_IO_WANT_WRITE : TRIPI_TP_IO_WOULD_BLOCK;
                }
                return -1;
            }
            int wait_ms = -1;
            if (deadline >= 0.0) {
                double rem = (deadline - tripi_mono_sec()) * 1000.0;
                if (rem <= 0.0) {
                    if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                    return -1;
                }
                wait_ms = (int)(rem + 0.999);
            }
            short ev = (err == OSSL_ERROR_WANT_READ) ? POLLIN : POLLOUT;
            short rev = 0;
            int pr = tls_poll_fd(c->fd, ev, wait_ms, c->shutdown_flag, c->stop_efd, &rev);
            if (pr == 0) {
                if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                return -1;
            }
            if (pr == -2) {
                if (out_status) *out_status = TRIPI_TP_IO_SHUTDOWN;
                return -1;
            }
            if (pr < 0) {
                if (out_status) *out_status = TRIPI_TP_IO_ERROR;
                return -1;
            }
            continue;
        }
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
}

static int tls_tp_write_all(void *impl, const void *buf, size_t len, int timeout_ms,
                            TriPiTransportIoStatus *out_status) {
    if (out_status) *out_status = TRIPI_TP_IO_OK;
    if (len == 0u) return 0;
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    double deadline = (timeout_ms > 0) ? (tripi_mono_sec() + (double)timeout_ms * 1e-3) : -1.0;

    while (off < len) {
        int rem_ms = timeout_ms;
        if (deadline >= 0.0) {
            double rem = (deadline - tripi_mono_sec()) * 1000.0;
            if (rem <= 0.0) {
                if (out_status) *out_status = TRIPI_TP_IO_TIMEOUT;
                return -1;
            }
            rem_ms = (int)(rem + 0.999);
        }
        TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
        ssize_t n = tls_tp_write(impl, p + off, len - off, rem_ms, &st);
        if (n <= 0) {
            if (out_status) *out_status = st;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

static int tls_tp_poll(void *impl, short events, int timeout_ms, short *out_revents) {
    TlsTransportImpl *t = (TlsTransportImpl *)impl;
    if (!t || !t->conn || !t->conn->ssl) return -1;
    /* Critical TLS invariant: check decrypted buffered bytes in SSL before polling raw fd! */
    if ((events & POLLIN) && t->conn->api->SSL_pending(t->conn->ssl) > 0) {
        if (out_revents) *out_revents = POLLIN;
        return 1;
    }
    return tls_poll_fd(t->conn->fd, events, timeout_ms,
                       t->conn->shutdown_flag, t->conn->stop_efd, out_revents);
}

static size_t tls_tp_pending(void *impl) {
    TlsTransportImpl *t = (TlsTransportImpl *)impl;
    if (!t || !t->conn || !t->conn->ssl) return 0u;
    int p = t->conn->api->SSL_pending(t->conn->ssl);
    return p > 0 ? (size_t)p : 0u;
}

static int tls_tp_fd(void *impl) {
    TlsTransportImpl *t = (TlsTransportImpl *)impl;
    return (t && t->conn) ? t->conn->fd : -1;
}

static bool tls_tp_is_tls(void *impl) {
    (void)impl;
    return true;
}

static int tls_tp_shutdown(void *impl, int timeout_ms) {
    TlsTransportImpl *t = (TlsTransportImpl *)impl;
    if (!t || !t->conn) return 0;
    return tripi_tls_conn_shutdown(t->conn, timeout_ms);
}

static void tls_tp_destroy(void *impl) {
    TlsTransportImpl *t = (TlsTransportImpl *)impl;
    if (!t) return;
    if (t->owns_conn && t->conn) {
        tripi_tls_conn_destroy(t->conn);
        t->conn = NULL;
    }
    free(t);
}

static const TriPiTransportOps kTlsTransportOps = {
    .read      = tls_tp_read,
    .write     = tls_tp_write,
    .write_all = tls_tp_write_all,
    .poll      = tls_tp_poll,
    .pending   = tls_tp_pending,
    .fd        = tls_tp_fd,
    .is_tls    = tls_tp_is_tls,
    .shutdown  = tls_tp_shutdown,
    .destroy   = tls_tp_destroy,
};

/* ============================================================================
 * Public Unified Transport Constructors & Dispatchers
 * ============================================================================ */

int tripi_transport_init_plain(TriPiTransport *tp, int fd, bool owns_fd,
                               volatile sig_atomic_t *shutdown_flag, int stop_efd) {
    if (!tp || fd < 0) return -1;
    PlainTransportImpl *p = (PlainTransportImpl *)calloc(1u, sizeof(*p));
    if (!p) return -1;
    p->fd            = fd;
    p->owns_fd       = owns_fd;
    p->shutdown_flag = shutdown_flag;
    p->stop_efd      = stop_efd;
    tp->ops          = &kPlainTransportOps;
    tp->impl         = p;
    return 0;
}

int tripi_transport_init_tls(TriPiTransport *tp, TriPiTlsConn *conn, bool owns_conn) {
    if (!tp || !conn) return -1;
    TlsTransportImpl *t = (TlsTransportImpl *)calloc(1u, sizeof(*t));
    if (!t) return -1;
    t->conn      = conn;
    t->owns_conn = owns_conn;
    tp->ops      = &kTlsTransportOps;
    tp->impl     = t;
    return 0;
}

ssize_t tripi_transport_read(TriPiTransport *tp, void *buf, size_t len, int timeout_ms,
                             TriPiTransportIoStatus *out_status) {
    if (!tp || !tp->ops || !tp->ops->read) {
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
    return tp->ops->read(tp->impl, buf, len, timeout_ms, out_status);
}

ssize_t tripi_transport_write(TriPiTransport *tp, const void *buf, size_t len, int timeout_ms,
                              TriPiTransportIoStatus *out_status) {
    if (!tp || !tp->ops || !tp->ops->write) {
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
    return tp->ops->write(tp->impl, buf, len, timeout_ms, out_status);
}

int tripi_transport_write_all(TriPiTransport *tp, const void *buf, size_t len, int timeout_ms,
                              TriPiTransportIoStatus *out_status) {
    if (!tp || !tp->ops || !tp->ops->write_all) {
        if (out_status) *out_status = TRIPI_TP_IO_ERROR;
        return -1;
    }
    return tp->ops->write_all(tp->impl, buf, len, timeout_ms, out_status);
}

int tripi_transport_poll(TriPiTransport *tp, short events, int timeout_ms, short *out_revents) {
    if (!tp || !tp->ops || !tp->ops->poll) return -1;
    return tp->ops->poll(tp->impl, events, timeout_ms, out_revents);
}

size_t tripi_transport_pending(const TriPiTransport *tp) {
    if (!tp || !tp->ops || !tp->ops->pending) return 0u;
    return tp->ops->pending(tp->impl);
}

int tripi_transport_fd(const TriPiTransport *tp) {
    if (!tp || !tp->ops || !tp->ops->fd) return -1;
    return tp->ops->fd(tp->impl);
}

bool tripi_transport_is_tls(const TriPiTransport *tp) {
    if (!tp || !tp->ops || !tp->ops->is_tls) return false;
    return tp->ops->is_tls(tp->impl);
}

int tripi_transport_shutdown(TriPiTransport *tp, int timeout_ms) {
    if (!tp || !tp->ops || !tp->ops->shutdown) return 0;
    return tp->ops->shutdown(tp->impl, timeout_ms);
}

void tripi_transport_destroy(TriPiTransport *tp) {
    if (!tp) return;
    if (tp->ops && tp->ops->destroy && tp->impl) {
        tp->ops->destroy(tp->impl);
    }
    tp->ops  = NULL;
    tp->impl = NULL;
}
