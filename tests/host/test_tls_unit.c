/*
 * test_tls_unit.c - Host ASan+UBSan+LSan and TSan unit suite for H6
 *                   (Optional Runtime-Loaded Native TLS & gRPC Gateway Extension).
 *
 * Covers:
 *   1. Strict CLI/env validators (--tls-min-version, --tls-handshake-timeout-ms)
 *   2. Fail-closed startup: partial config, unavailable libssl override, bad/missing/
 *      corrupt/mismatched/expired certs, bad CA bundle
 *   3. Common TriPiTransportOps interface on plaintext sockets (read/write/write_all/
 *      poll/timeout/shutdown_flag cancellation)
 *   4. Real loopback TLS 1.2 & TLS 1.3 handshake + ALPN "http/1.1" + large payload
 *      read/write/partial-write + SSL_pending() poll + clean shutdown (using ephemeral
 *      /tmp certs generated via `openssl` CLI when available)
 *   5. Bounded handshake timeout on stalled peer -> TRIPI_TLS_ERR_HANDSHAKE_TIMEOUT
 *   6. Live certificate context rotation (tripi_tls_ctx_reload):
 *      - Failed reload (mismatch / corrupt / expired) leaves live context completely intact
 *      - Valid reload keeps active TLS stream alive on old SSL_CTX while new client
 *        immediately receives the rotated certificate (generation +1)
 *      - Graceful drain (tripi_tls_ctx_wait_drain) & clean leak-free teardown
 *   7. Concurrent TSan TLS handshakes + live reloads + streaming stress
 *   8. Optional gRPC gateway verification (`python3 tools/grpc_gateway/gateway.py --dry-run`
 *      and `--self-test`)
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tripi_time.h"
#include "tripi_tls.h"

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static void rm_rf(const char *path) {
    struct stat sb;
    if (lstat(path, &sb) != 0) return;
    if (S_ISDIR(sb.st_mode)) {
        DIR *dp = opendir(path);
        if (dp) {
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                char child[1024];
                int n = snprintf(child, sizeof(child), "%s/%s", path, de->d_name);
                if (n > 0 && (size_t)n < sizeof(child)) rm_rf(child);
            }
            closedir(dp);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

static int run_cmd_quiet(const char *cmd) {
    int st = system(cmd);
    if (st < 0 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

static int create_loopback_tcp_pair(int fds[2]) {
    fds[0] = -1;
    fds[1] = -1;
    int lfd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (lfd < 0) return -1;
    int one = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 8) != 0) {
        close(lfd);
        return -1;
    }
    socklen_t alen = sizeof(addr);
    if (getsockname(lfd, (struct sockaddr *)&addr, &alen) != 0) {
        close(lfd);
        return -1;
    }

    int cfd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (cfd < 0) {
        close(lfd);
        return -1;
    }
    if (connect(cfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(cfd);
        close(lfd);
        return -1;
    }
    int sfd = accept(lfd, NULL, NULL);
    close(lfd);
    if (sfd < 0) {
        close(cfd);
        return -1;
    }
    fds[0] = sfd; /* server side */
    fds[1] = cfd; /* client side */
    return 0;
}

/* ============================================================================
 * 1. Config Parsers & Plaintext Transport Ops
 * ============================================================================ */

static int test_config_and_plain_transport(void) {
    TriPiTlsVersion ver = TRIPI_TLS_VER_1_2;
    CHECK(tripi_tls_parse_min_version("1.2", &ver) == 0 && ver == TRIPI_TLS_VER_1_2);
    CHECK(tripi_tls_parse_min_version("TLSv1.2", &ver) == 0 && ver == TRIPI_TLS_VER_1_2);
    CHECK(tripi_tls_parse_min_version("1.3", &ver) == 0 && ver == TRIPI_TLS_VER_1_3);
    CHECK(tripi_tls_parse_min_version("TLS1.3", &ver) == 0 && ver == TRIPI_TLS_VER_1_3);
    CHECK(tripi_tls_parse_min_version("1.0", &ver) != 0);
    CHECK(tripi_tls_parse_min_version("1.1", &ver) != 0);
    CHECK(tripi_tls_parse_min_version("SSLv3", &ver) != 0);
    CHECK(tripi_tls_parse_min_version("", &ver) != 0);

    uint32_t ms = 0u;
    CHECK(tripi_tls_parse_handshake_timeout_ms("100", &ms) == 0 && ms == 100u);
    CHECK(tripi_tls_parse_handshake_timeout_ms("5000", &ms) == 0 && ms == 5000u);
    CHECK(tripi_tls_parse_handshake_timeout_ms("60000", &ms) == 0 && ms == 60000u);
    CHECK(tripi_tls_parse_handshake_timeout_ms("99", &ms) != 0);
    CHECK(tripi_tls_parse_handshake_timeout_ms("60001", &ms) != 0);
    CHECK(tripi_tls_parse_handshake_timeout_ms("500ms", &ms) != 0);

    /* Partial TLS config fails closed */
    TriPiTlsConfig cfg;
    tripi_tls_config_default(&cfg);
    CHECK(!tripi_tls_config_is_enabled(&cfg));

    cfg.cert_path = "/tmp/does_not_exist.pem";
    CHECK(tripi_tls_config_is_enabled(&cfg));
    TriPiTlsError err = TRIPI_TLS_OK;
    char ebuf[256];
    CHECK(tripi_tls_ctx_create(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
    CHECK(err == TRIPI_TLS_ERR_INVALID_CONFIG);

    /* Missing library fail-closed startup via explicit override */
    cfg.key_path = "/tmp/does_not_exist.key";
    cfg.libssl_path = "/nonexistent/libssl.so.999";
    cfg.libcrypto_path = "/nonexistent/libcrypto.so.999";
    CHECK(tripi_tls_ctx_create(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
    CHECK(err == TRIPI_TLS_ERR_NO_LIBRARY);

    /* Plaintext TriPiTransportOps loopback test */
    int sv[2];
    CHECK(create_loopback_tcp_pair(sv) == 0);
    volatile sig_atomic_t shut = 0;
    TriPiTransport tp_s, tp_c;
    CHECK(tripi_transport_init_plain(&tp_s, sv[0], true, &shut, -1) == 0);
    CHECK(tripi_transport_init_plain(&tp_c, sv[1], true, &shut, -1) == 0);
    CHECK(!tripi_transport_is_tls(&tp_s) && tripi_transport_pending(&tp_s) == 0u);
    CHECK(tripi_transport_fd(&tp_s) == sv[0]);

    const char *msg = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK";
    TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
    CHECK(tripi_transport_write_all(&tp_s, msg, strlen(msg), 1000, &st) == 0);

    short rev = 0;
    CHECK(tripi_transport_poll(&tp_c, POLLIN, 1000, &rev) == 1 && (rev & POLLIN));
    char rbuf[128];
    ssize_t got = tripi_transport_read(&tp_c, rbuf, sizeof(rbuf), 1000, &st);
    CHECK(got == (ssize_t)strlen(msg) && memcmp(rbuf, msg, (size_t)got) == 0);

    /* Timeout on idle read */
    got = tripi_transport_read(&tp_c, rbuf, sizeof(rbuf), 40, &st);
    CHECK(got < 0 && st == TRIPI_TP_IO_TIMEOUT);

    /* Shutdown flag cancellation */
    shut = 1;
    got = tripi_transport_read(&tp_c, rbuf, sizeof(rbuf), 500, &st);
    CHECK(got < 0 && st == TRIPI_TP_IO_SHUTDOWN);

    CHECK(tripi_transport_shutdown(&tp_s, 100) == 0);
    tripi_transport_destroy(&tp_s);
    tripi_transport_destroy(&tp_c);
    printf("  [PASS] test_config_and_plain_transport\n");
    return 0;
}

/* ============================================================================
 * Ephemeral Self-Signed Test Cert Generation (Using Host `openssl` CLI)
 * ============================================================================ */

typedef struct {
    char cert_v1[512];
    char key_v1[512];
    char cert_v2[512];
    char key_v2[512];
    char cert_expired[512];
    char key_expired[512];
    char cert_bad_chain[512];
    char corrupt_pem[512];
    bool has_expired;
    bool has_bad_chain;
} TestCerts;

static bool generate_test_certs(const char *dir, TestCerts *tc) {
    memset(tc, 0, sizeof(*tc));
    if (run_cmd_quiet("command -v openssl >/dev/null 2>&1") != 0) {
        return false;
    }
    snprintf(tc->cert_v1, sizeof(tc->cert_v1), "%s/v1.crt", dir);
    snprintf(tc->key_v1,  sizeof(tc->key_v1),  "%s/v1.key", dir);
    snprintf(tc->cert_v2, sizeof(tc->cert_v2), "%s/v2.crt", dir);
    snprintf(tc->key_v2,  sizeof(tc->key_v2),  "%s/v2.key", dir);
    snprintf(tc->cert_expired, sizeof(tc->cert_expired), "%s/exp.crt", dir);
    snprintf(tc->key_expired,  sizeof(tc->key_expired),  "%s/exp.key", dir);
    snprintf(tc->cert_bad_chain, sizeof(tc->cert_bad_chain), "%s/bad_chain.pem", dir);
    snprintf(tc->corrupt_pem,  sizeof(tc->corrupt_pem),  "%s/corrupt.pem", dir);

    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
             "openssl req -x509 -newkey rsa:2048 -nodes -keyout '%s' -out '%s' "
             "-days 2 -subj '/CN=tripi-cert-v1.local' "
             "-addext 'subjectAltName=DNS:tripi-cert-v1.local,IP:127.0.0.1' >/dev/null 2>&1",
             tc->key_v1, tc->cert_v1);
    if (run_cmd_quiet(cmd) != 0) return false;

    snprintf(cmd, sizeof(cmd),
             "openssl req -x509 -newkey rsa:2048 -nodes -keyout '%s' -out '%s' "
             "-days 2 -subj '/CN=tripi-cert-v2.local' "
             "-addext 'subjectAltName=DNS:tripi-cert-v2.local,IP:127.0.0.1' >/dev/null 2>&1",
             tc->key_v2, tc->cert_v2);
    if (run_cmd_quiet(cmd) != 0) return false;

    /* Broken chain: valid leaf v1 concatenated with unrelated cert v2 (not its issuer) */
    snprintf(cmd, sizeof(cmd), "cat '%s' '%s' > '%s'", tc->cert_v1, tc->cert_v2, tc->cert_bad_chain);
    if (run_cmd_quiet(cmd) == 0) {
        tc->has_bad_chain = true;
    }

    /* Create corrupt PEM */
    FILE *cf = fopen(tc->corrupt_pem, "w");
    if (!cf) return false;
    fprintf(cf, "-----BEGIN CERTIFICATE-----\nNOT_VALID_BASE64_DATA\n-----END CERTIFICATE-----\n");
    fclose(cf);

    /* Create genuinely expired X.509 cert via miniature ephemeral CA with past enddate */
    char ca_dir[512], ca_cnf[560], ca_idx[560], ca_ser[560], csr[560];
    snprintf(ca_dir, sizeof(ca_dir), "%s/ca", dir);
    snprintf(ca_cnf, sizeof(ca_cnf), "%s/ca.cnf", ca_dir);
    snprintf(ca_idx, sizeof(ca_idx), "%s/index.txt", ca_dir);
    snprintf(ca_ser, sizeof(ca_ser), "%s/serial", ca_dir);
    snprintf(csr,    sizeof(csr),    "%s/exp.csr", ca_dir);
    if (mkdir(ca_dir, 0700) == 0) {
        FILE *f = fopen(ca_idx, "w");
        if (f) fclose(f);
        f = fopen(ca_ser, "w");
        if (f) { fprintf(f, "01\n"); fclose(f); }
        f = fopen(ca_cnf, "w");
        if (f) {
            fprintf(f,
                    "[ ca ]\n"
                    "default_ca = CA_default\n"
                    "[ CA_default ]\n"
                    "dir = %s\n"
                    "database = $dir/index.txt\n"
                    "new_certs_dir = $dir\n"
                    "serial = $dir/serial\n"
                    "default_md = sha256\n"
                    "policy = policy_any\n"
                    "[ policy_any ]\n"
                    "commonName = supplied\n",
                    ca_dir);
            fclose(f);
        }
        snprintf(cmd, sizeof(cmd),
                 "openssl req -new -newkey rsa:2048 -nodes -keyout '%s' -out '%s' "
                 "-subj '/CN=tripi-expired.local' >/dev/null 2>&1 && "
                 "openssl ca -batch -config '%s' -cert '%s' -keyfile '%s' "
                 "-in '%s' -out '%s' -startdate 20200101000000Z -enddate 20200102000000Z "
                 "2>/dev/null",
                 tc->key_expired, csr, ca_cnf, tc->cert_v1, tc->key_v1, csr, tc->cert_expired);
        if (run_cmd_quiet(cmd) == 0) {
            struct stat sb;
            if (stat(tc->cert_expired, &sb) == 0 && sb.st_size > 0) {
                tc->has_expired = true;
            }
        }
    }
    return true;
}

/* ============================================================================
 * 2. Fail-Closed Credential Startup Validation
 * ============================================================================ */

static int test_tls_fail_closed_creds(const TestCerts *tc) {
    TriPiTlsConfig cfg;
    TriPiTlsError err = TRIPI_TLS_OK;
    char ebuf[256];

    /* Corrupt cert */
    tripi_tls_config_default(&cfg);
    cfg.cert_path = tc->corrupt_pem;
    cfg.key_path  = tc->key_v1;
    CHECK(tripi_tls_ctx_create(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
    CHECK(err == TRIPI_TLS_ERR_BAD_CERT);

    /* Corrupt key */
    tripi_tls_config_default(&cfg);
    cfg.cert_path = tc->cert_v1;
    cfg.key_path  = tc->corrupt_pem;
    CHECK(tripi_tls_ctx_create(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
    CHECK(err == TRIPI_TLS_ERR_BAD_KEY);

    /* Mismatched cert v1 + key v2 */
    tripi_tls_config_default(&cfg);
    cfg.cert_path = tc->cert_v1;
    cfg.key_path  = tc->key_v2;
    CHECK(tripi_tls_ctx_create(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
    CHECK(err == TRIPI_TLS_ERR_KEY_MISMATCH);

    /* Bad CA bundle */
    tripi_tls_config_default(&cfg);
    cfg.cert_path = tc->cert_v1;
    cfg.key_path  = tc->key_v1;
    cfg.ca_path   = tc->corrupt_pem;
    CHECK(tripi_tls_ctx_create(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
    CHECK(err == TRIPI_TLS_ERR_BAD_CA);

    /* Expired certificate rejected at startup */
    if (tc->has_expired) {
        tripi_tls_config_default(&cfg);
        cfg.cert_path = tc->cert_expired;
        cfg.key_path  = tc->key_expired;
        CHECK(tripi_tls_ctx_create(&cfg, &err, ebuf, sizeof(ebuf)) == NULL);
        CHECK(err == TRIPI_TLS_ERR_CERT_EXPIRED);
    }

    printf("  [PASS] test_tls_fail_closed_creds (expired_checked=%d)\n", tc->has_expired ? 1 : 0);
    return 0;
}

/* ============================================================================
 * 3. Loopback TLS 1.2/1.3 Handshake, ALPN, Partial Write & Timeout
 * ============================================================================ */

typedef struct {
    TriPiTlsCtx   *ctx;
    int            fd;
    uint32_t       timeout_ms;
    TriPiTlsConn  *conn;
    TriPiTlsError  err;
} AcceptArg;

static void *accept_thread(void *arg) {
    AcceptArg *a = (AcceptArg *)arg;
    char ebuf[256];
    a->err = tripi_tls_accept(a->ctx, a->fd, false, a->timeout_ms, NULL, -1,
                              &a->conn, ebuf, sizeof(ebuf));
    return NULL;
}

typedef struct {
    TriPiTlsClientConfig cfg;
    int                  fd;
    TriPiTlsConn        *conn;
    TriPiTlsError        err;
} ConnectArg;

static void *connect_thread(void *arg) {
    ConnectArg *a = (ConnectArg *)arg;
    char ebuf[256];
    a->err = tripi_tls_client_connect(&a->cfg, a->fd, false, NULL, -1,
                                      &a->conn, ebuf, sizeof(ebuf));
    return NULL;
}

static int handshake_pair(TriPiTlsCtx *ctx, const char *ca_path, const char *server_name,
                          TriPiTlsVersion client_min_ver,
                          TriPiTlsConn **out_srv, TriPiTlsConn **out_cli, int sv[2]) {
    if (create_loopback_tcp_pair(sv) != 0) return -1;
    AcceptArg sa = { .ctx = ctx, .fd = sv[0], .timeout_ms = 3000u, .conn = NULL, .err = TRIPI_TLS_OK };
    ConnectArg ca;
    memset(&ca, 0, sizeof(ca));
    tripi_tls_client_config_default(&ca.cfg);
    ca.cfg.ca_path = ca_path;
    ca.cfg.server_name = server_name;
    ca.cfg.verify_peer = (ca_path != NULL);
    ca.cfg.min_version = client_min_ver;
    ca.cfg.handshake_timeout_ms = 3000u;
    ca.fd = sv[1];

    pthread_t ts, tc;
    if (pthread_create(&ts, NULL, accept_thread, &sa) != 0) return -1;
    if (pthread_create(&tc, NULL, connect_thread, &ca) != 0) {
        pthread_join(ts, NULL);
        return -1;
    }
    pthread_join(ts, NULL);
    pthread_join(tc, NULL);
    if (sa.err != TRIPI_TLS_OK || ca.err != TRIPI_TLS_OK || !sa.conn || !ca.conn) {
        if (sa.conn) tripi_tls_conn_destroy(sa.conn);
        if (ca.conn) tripi_tls_conn_destroy(ca.conn);
        close(sv[0]);
        close(sv[1]);
        return -1;
    }
    *out_srv = sa.conn;
    *out_cli = ca.conn;
    return 0;
}

typedef struct {
    TriPiTransport *tp;
    const uint8_t  *data;
    size_t          len;
    int             rc;
} WriterArg;

static void *writer_thread(void *arg) {
    WriterArg *w = (WriterArg *)arg;
    TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
    w->rc = tripi_transport_write_all(w->tp, w->data, w->len, 5000, &st);
    return NULL;
}

static int test_tls_handshake_io_and_timeout(const TestCerts *tc) {
    /* Test both TLS 1.2+ and TLS 1.3-only configurations */
    const TriPiTlsVersion vers[2] = { TRIPI_TLS_VER_1_2, TRIPI_TLS_VER_1_3 };
    for (int vi = 0; vi < 2; vi++) {
        TriPiTlsConfig cfg;
        tripi_tls_config_default(&cfg);
        cfg.cert_path = tc->cert_v1;
        cfg.key_path  = tc->key_v1;
        cfg.min_version = vers[vi];
        cfg.handshake_timeout_ms = 2000u;

        TriPiTlsError err = TRIPI_TLS_OK;
        TriPiTlsCtx *ctx = tripi_tls_ctx_create(&cfg, &err, NULL, 0u);
        CHECK(ctx != NULL && err == TRIPI_TLS_OK);

        int sv[2];
        TriPiTlsConn *sc = NULL, *cc = NULL;
        CHECK(handshake_pair(ctx, tc->cert_v1, "tripi-cert-v1.local", vers[vi], &sc, &cc, sv) == 0);

        char alpn[32], subj[256];
        tripi_tls_conn_alpn(sc, alpn, sizeof(alpn));
        CHECK(strcmp(alpn, "http/1.1") == 0);
        tripi_tls_conn_peer_subject(cc, subj, sizeof(subj));
        CHECK(strstr(subj, "tripi-cert-v1.local") != NULL);
        const char *proto = tripi_tls_conn_protocol_version(sc);
        CHECK(strcmp(proto, "TLSv1.3") == 0 || strcmp(proto, "TLSv1.2") == 0);
        if (vers[vi] == TRIPI_TLS_VER_1_3) {
            CHECK(strcmp(proto, "TLSv1.3") == 0);
        }

        /* Transfer 256 KiB via TriPiTransportOps (exercises partial writes & SSL_pending) */
        TriPiTransport tp_s, tp_c;
        CHECK(tripi_transport_init_tls(&tp_s, sc, true) == 0);
        CHECK(tripi_transport_init_tls(&tp_c, cc, true) == 0);
        CHECK(tripi_transport_is_tls(&tp_s) && tripi_transport_is_tls(&tp_c));

        const size_t total = 256u * 1024u;
        uint8_t *tx = (uint8_t *)malloc(total);
        uint8_t *rx = (uint8_t *)malloc(total);
        CHECK(tx != NULL && rx != NULL);
        for (size_t i = 0u; i < total; i++) tx[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);

        WriterArg wa = { .tp = &tp_s, .data = tx, .len = total, .rc = -1 };
        pthread_t wt;
        CHECK(pthread_create(&wt, NULL, writer_thread, &wa) == 0);

        size_t got_total = 0u;
        while (got_total < total) {
            short rev = 0;
            CHECK(tripi_transport_poll(&tp_c, POLLIN, 5000, &rev) == 1);
            TriPiTransportIoStatus st = TRIPI_TP_IO_OK;
            /* Intentionally read small 1000-byte chunks so SSL_pending() is exercised */
            size_t want = (total - got_total < 1000u) ? (total - got_total) : 1000u;
            ssize_t n = tripi_transport_read(&tp_c, rx + got_total, want, 5000, &st);
            CHECK(n > 0);
            got_total += (size_t)n;
        }
        pthread_join(wt, NULL);
        CHECK(wa.rc == 0);
        CHECK(memcmp(tx, rx, total) == 0);

        CHECK(tripi_transport_shutdown(&tp_s, 200) == 0);
        CHECK(tripi_transport_shutdown(&tp_c, 200) == 0);
        tripi_transport_destroy(&tp_s);
        tripi_transport_destroy(&tp_c);
        close(sv[0]);
        close(sv[1]);
        free(tx);
        free(rx);

        /* Bounded handshake timeout on silent stalled peer */
        if (vi == 0) {
            int tv[2];
            CHECK(create_loopback_tcp_pair(tv) == 0);
            double t0 = tripi_mono_sec();
            TriPiTlsConn *stalled = NULL;
            char ebuf[256];
            TriPiTlsError terr = tripi_tls_accept(ctx, tv[0], false, 180u, NULL, -1,
                                                  &stalled, ebuf, sizeof(ebuf));
            double elapsed_ms = (tripi_mono_sec() - t0) * 1000.0;
            CHECK(terr == TRIPI_TLS_ERR_HANDSHAKE_TIMEOUT && stalled == NULL);
            CHECK(elapsed_ms >= 140.0 && elapsed_ms < 2000.0);
            close(tv[0]);
            close(tv[1]);

            TriPiTlsStats st_snap;
            tripi_tls_ctx_get_stats(ctx, &st_snap);
            CHECK(st_snap.handshakes_ok == 1u && st_snap.handshakes_timeout == 1u);
            CHECK(st_snap.active_conns == 0u);
        }

        CHECK(tripi_tls_ctx_wait_drain(ctx, 1000u) == TRIPI_TLS_OK);
        tripi_tls_ctx_destroy(ctx);
    }
    printf("  [PASS] test_tls_handshake_io_and_timeout\n");
    return 0;
}

/* ============================================================================
 * 4. Live Certificate Rotation + Failed Reload Preservation + Clean Drain
 * ============================================================================ */

static int test_tls_live_rotation_and_failed_reload(const TestCerts *tc) {
    TriPiTlsConfig cfg;
    tripi_tls_config_default(&cfg);
    cfg.cert_path = tc->cert_v1;
    cfg.key_path  = tc->key_v1;

    TriPiTlsCtx *ctx = tripi_tls_ctx_create(&cfg, NULL, NULL, 0u);
    CHECK(ctx != NULL);

    /* 1. Open active stream #1 on generation 1 (cert_v1) and keep it open! */
    int sv1[2];
    TriPiTlsConn *srv1 = NULL, *cli1 = NULL;
    CHECK(handshake_pair(ctx, tc->cert_v1, "tripi-cert-v1.local", TRIPI_TLS_VER_1_2, &srv1, &cli1, sv1) == 0);
    CHECK(tripi_tls_conn_bundle_generation(srv1) == 1u);

    char subj1[256];
    tripi_tls_conn_peer_subject(cli1, subj1, sizeof(subj1));
    CHECK(strstr(subj1, "tripi-cert-v1.local") != NULL);

    TriPiTransport tp_s1, tp_c1;
    CHECK(tripi_transport_init_tls(&tp_s1, srv1, true) == 0);
    CHECK(tripi_transport_init_tls(&tp_c1, cli1, true) == 0);

    const char *sse1 = "data: {\"chunk\":1}\n\n";
    CHECK(tripi_transport_write_all(&tp_s1, sse1, strlen(sse1), 1000, NULL) == 0);
    char rbuf[128];
    ssize_t n1 = tripi_transport_read(&tp_c1, rbuf, sizeof(rbuf), 1000, NULL);
    CHECK(n1 == (ssize_t)strlen(sse1) && memcmp(rbuf, sse1, (size_t)n1) == 0);

    /* 2. Failed reload (mismatched key, corrupt cert, expired cert) MUST preserve gen 1 intact */
    TriPiTlsConfig bad_cfg = cfg;
    bad_cfg.cert_path = tc->cert_v2;
    bad_cfg.key_path  = tc->key_v1; /* mismatch! */
    char ebuf[256];
    CHECK(tripi_tls_ctx_reload(ctx, &bad_cfg, ebuf, sizeof(ebuf)) == TRIPI_TLS_ERR_KEY_MISMATCH);

    bad_cfg.cert_path = tc->corrupt_pem;
    bad_cfg.key_path  = tc->key_v1;
    CHECK(tripi_tls_ctx_reload(ctx, &bad_cfg, ebuf, sizeof(ebuf)) == TRIPI_TLS_ERR_BAD_CERT);

    if (tc->has_expired) {
        bad_cfg.cert_path = tc->cert_expired;
        bad_cfg.key_path  = tc->key_expired;
        CHECK(tripi_tls_ctx_reload(ctx, &bad_cfg, ebuf, sizeof(ebuf)) == TRIPI_TLS_ERR_CERT_EXPIRED);
    }

    TriPiTlsStats stats;
    tripi_tls_ctx_get_stats(ctx, &stats);
    CHECK(stats.current_generation == 1u);
    CHECK(stats.reloads_ok == 0u);
    CHECK(stats.reloads_failed >= 2u);
    CHECK(strstr(stats.cert_subject, "tripi-cert-v1.local") != NULL);

    /* 3. Valid live rotation to cert_v2 WHILE stream #1 stays active! */
    TriPiTlsConfig v2_cfg = cfg;
    v2_cfg.cert_path = tc->cert_v2;
    v2_cfg.key_path  = tc->key_v2;
    CHECK(tripi_tls_ctx_reload(ctx, &v2_cfg, ebuf, sizeof(ebuf)) == TRIPI_TLS_OK);

    tripi_tls_ctx_get_stats(ctx, &stats);
    CHECK(stats.reloads_ok == 1u);
    CHECK(stats.current_generation > 1u);
    CHECK(strstr(stats.cert_subject, "tripi-cert-v2.local") != NULL);
    CHECK(stats.active_conns == 1u); /* stream #1 still live */

    /* 3b. Path-less in-place reload (new_cfg == NULL re-reads configured paths on disk) */
    uint64_t gen_after_v2 = stats.current_generation;
    CHECK(tripi_tls_ctx_reload(ctx, NULL, ebuf, sizeof(ebuf)) == TRIPI_TLS_OK);
    tripi_tls_ctx_get_stats(ctx, &stats);
    CHECK(stats.reloads_ok == 2u && stats.current_generation > gen_after_v2);

    /* 4. New client #2 immediately receives rotated cert_v2 */
    int sv2[2];
    TriPiTlsConn *srv2 = NULL, *cli2 = NULL;
    CHECK(handshake_pair(ctx, tc->cert_v2, "tripi-cert-v2.local", TRIPI_TLS_VER_1_2, &srv2, &cli2, sv2) == 0);
    CHECK(tripi_tls_conn_bundle_generation(srv2) == stats.current_generation);

    char subj2[256];
    tripi_tls_conn_peer_subject(cli2, subj2, sizeof(subj2));
    CHECK(strstr(subj2, "tripi-cert-v2.local") != NULL);

    /* 5. Old active stream #1 STILL delivers SSE chunks cleanly on old SSL_CTX! */
    const char *sse2 = "data: {\"chunk\":2}\n\ndata: [DONE]\n\n";
    CHECK(tripi_transport_write_all(&tp_s1, sse2, strlen(sse2), 1000, NULL) == 0);
    ssize_t n2 = tripi_transport_read(&tp_c1, rbuf, sizeof(rbuf), 1000, NULL);
    CHECK(n2 == (ssize_t)strlen(sse2) && memcmp(rbuf, sse2, (size_t)n2) == 0);

    /* 6. Begin shutdown while connections active -> wait_drain(50) reports BUSY,
     *    new accepts & reloads rejected with SHUTDOWN. */
    tripi_tls_ctx_begin_shutdown(ctx);
    CHECK(tripi_tls_ctx_reload(ctx, NULL, ebuf, sizeof(ebuf)) == TRIPI_TLS_ERR_SHUTDOWN);
    CHECK(tripi_tls_ctx_wait_drain(ctx, 30u) == TRIPI_TLS_ERR_BUSY);

    /* Close both active connections -> wait_drain succeeds immediately! */
    tripi_transport_destroy(&tp_s1);
    tripi_transport_destroy(&tp_c1);
    tripi_tls_conn_destroy(srv2);
    tripi_tls_conn_destroy(cli2);
    close(sv1[0]);
    close(sv1[1]);
    close(sv2[0]);
    close(sv2[1]);

    CHECK(tripi_tls_ctx_wait_drain(ctx, 1000u) == TRIPI_TLS_OK);
    tripi_tls_ctx_get_stats(ctx, &stats);
    CHECK(stats.active_conns == 0u);
    tripi_tls_ctx_destroy(ctx);

    printf("  [PASS] test_tls_live_rotation_and_failed_reload\n");
    return 0;
}

/* ============================================================================
 * 5. Concurrent TSan TLS Handshakes + Live Reload Stress
 * ============================================================================ */

typedef struct {
    TriPiTlsCtx     *ctx;
    const TestCerts *tc;
    int              failed;
} TlsStressArg;

static void *tls_client_server_worker(void *arg) {
    TlsStressArg *a = (TlsStressArg *)arg;
    for (int i = 0; i < 6; i++) {
        int sv[2];
        TriPiTlsConn *sc = NULL, *cc = NULL;
        /* Server cert may rotate between v1 and v2; disable CA pin in race loop. */
        if (handshake_pair(a->ctx, NULL, NULL, TRIPI_TLS_VER_1_2, &sc, &cc, sv) != 0) {
            a->failed = 1;
            return NULL;
        }
        TriPiTransport tps, tpc;
        if (tripi_transport_init_tls(&tps, sc, true) != 0 ||
            tripi_transport_init_tls(&tpc, cc, true) != 0) {
            a->failed = 1;
            return NULL;
        }
        const char *msg = "tsan-tls-stream-ping";
        char rbuf[64];
        if (tripi_transport_write_all(&tps, msg, strlen(msg), 2000, NULL) != 0 ||
            tripi_transport_read(&tpc, rbuf, sizeof(rbuf), 2000, NULL) != (ssize_t)strlen(msg) ||
            memcmp(rbuf, msg, strlen(msg)) != 0) {
            a->failed = 1;
        }
        tripi_transport_destroy(&tps);
        tripi_transport_destroy(&tpc);
        close(sv[0]);
        close(sv[1]);
        if (a->failed) return NULL;
    }
    return NULL;
}

static void *tls_reloader_worker(void *arg) {
    TlsStressArg *a = (TlsStressArg *)arg;
    uint64_t last_seen_gen = 0u;
    for (int i = 0; i < 8; i++) {
        TriPiTlsConfig cfg;
        tripi_tls_config_default(&cfg);
        if (i % 3 == 0) {
            /* Deliberate failing reload */
            cfg.cert_path = a->tc->cert_v1;
            cfg.key_path  = a->tc->key_v2;
            (void)tripi_tls_ctx_reload(a->ctx, &cfg, NULL, 0u);
        } else if (i % 2 == 0) {
            cfg.cert_path = a->tc->cert_v2;
            cfg.key_path  = a->tc->key_v2;
            if (tripi_tls_ctx_reload(a->ctx, &cfg, NULL, 0u) != TRIPI_TLS_OK) a->failed = 1;
        } else {
            cfg.cert_path = a->tc->cert_v1;
            cfg.key_path  = a->tc->key_v1;
            if (tripi_tls_ctx_reload(a->ctx, &cfg, NULL, 0u) != TRIPI_TLS_OK) a->failed = 1;
        }
        /* Generation must NEVER regress backwards even under concurrent reloaders. */
        TriPiTlsStats snap;
        tripi_tls_ctx_get_stats(a->ctx, &snap);
        if (snap.current_generation < last_seen_gen) {
            a->failed = 1;
            return NULL;
        }
        last_seen_gen = snap.current_generation;
    }
    return NULL;
}

static int test_tls_concurrent_tsan_stress(const TestCerts *tc) {
    TriPiTlsConfig cfg;
    tripi_tls_config_default(&cfg);
    cfg.cert_path = tc->cert_v1;
    cfg.key_path  = tc->key_v1;

    TriPiTlsCtx *ctx = tripi_tls_ctx_create(&cfg, NULL, NULL, 0u);
    CHECK(ctx != NULL);

    pthread_t workers[4];
    TlsStressArg wargs[4];
    for (int i = 0; i < 4; i++) {
        wargs[i].ctx = ctx;
        wargs[i].tc = tc;
        wargs[i].failed = 0;
        CHECK(pthread_create(&workers[i], NULL, tls_client_server_worker, &wargs[i]) == 0);
    }
    /* Two concurrent reloader threads exercising reload_mu serialization & monotonic generations */
    TlsStressArg rargs[2];
    pthread_t rths[2];
    for (int i = 0; i < 2; i++) {
        rargs[i].ctx = ctx;
        rargs[i].tc = tc;
        rargs[i].failed = 0;
        CHECK(pthread_create(&rths[i], NULL, tls_reloader_worker, &rargs[i]) == 0);
    }

    for (int i = 0; i < 4; i++) {
        pthread_join(workers[i], NULL);
        CHECK(wargs[i].failed == 0);
    }
    for (int i = 0; i < 2; i++) {
        pthread_join(rths[i], NULL);
        CHECK(rargs[i].failed == 0);
    }

    CHECK(tripi_tls_ctx_wait_drain(ctx, 2000u) == TRIPI_TLS_OK);
    TriPiTlsStats st;
    tripi_tls_ctx_get_stats(ctx, &st);
    CHECK(st.active_conns == 0u && st.handshakes_ok == 24u);
    CHECK(st.reloads_ok == 10u && st.current_generation == 11u);
    tripi_tls_ctx_destroy(ctx);
    printf("  [PASS] test_tls_concurrent_tsan_stress (handshakes=%" PRIu64 ", reloads_ok=%" PRIu64 ", gen=%" PRIu64 ")\n",
           st.handshakes_ok, st.reloads_ok, st.current_generation);
    return 0;
}

/* ============================================================================
 * 5b. Phase 1.2 Security: verify_peer Default, SNI/Host/IP Verification & Chain
 * ============================================================================ */

static int test_tls_phase1_security(const TestCerts *tc) {
    /* 1. Default client config fails closed with verify_peer = true */
    TriPiTlsClientConfig dcfg;
    tripi_tls_client_config_default(&dcfg);
    CHECK(dcfg.verify_peer == true);

    /* 2. verify_peer=true without server_name fails closed BEFORE handshake */
    {
        int sv[2];
        CHECK(create_loopback_tcp_pair(sv) == 0);
        TriPiTlsConn *cc = NULL;
        char ebuf[256];
        TriPiTlsError err = tripi_tls_client_connect(&dcfg, sv[1], false, NULL, -1,
                                                     &cc, ebuf, sizeof(ebuf));
        CHECK(err == TRIPI_TLS_ERR_INVALID_CONFIG && cc == NULL);
        close(sv[0]);
        close(sv[1]);
    }

    /* 3. Broken certificate chain rejected at server ctx creation */
    if (tc->has_bad_chain) {
        TriPiTlsConfig bcfg;
        tripi_tls_config_default(&bcfg);
        bcfg.cert_path = tc->cert_bad_chain;
        bcfg.key_path  = tc->key_v1;
        TriPiTlsError berr = TRIPI_TLS_OK;
        char ebuf[256];
        CHECK(tripi_tls_ctx_create(&bcfg, &berr, ebuf, sizeof(ebuf)) == NULL);
        CHECK(berr == TRIPI_TLS_ERR_BAD_CERT);
    }

    /* 4. Hostname verification (SNI + SSL_set1_host) and IP SAN verification */
    TriPiTlsConfig scfg;
    tripi_tls_config_default(&scfg);
    scfg.cert_path = tc->cert_v1;
    scfg.key_path  = tc->key_v1;
    TriPiTlsCtx *ctx = tripi_tls_ctx_create(&scfg, NULL, NULL, 0u);
    CHECK(ctx != NULL);

    /* 4a. Matching DNS SAN succeeds over loopback IP socket */
    {
        int sv[2];
        TriPiTlsConn *sc = NULL, *cc = NULL;
        CHECK(handshake_pair(ctx, tc->cert_v1, "tripi-cert-v1.local", TRIPI_TLS_VER_1_2, &sc, &cc, sv) == 0);
        tripi_tls_conn_destroy(sc);
        tripi_tls_conn_destroy(cc);
        close(sv[0]);
        close(sv[1]);
    }

    /* 4b. Mismatched DNS hostname rejected fail-closed */
    {
        int sv[2];
        TriPiTlsConn *sc = NULL, *cc = NULL;
        CHECK(handshake_pair(ctx, tc->cert_v1, "wrong-host.example.com", TRIPI_TLS_VER_1_2, &sc, &cc, sv) != 0);
        CHECK(sc == NULL && cc == NULL);
    }

    /* 4c. Matching IP SAN (127.0.0.1) succeeds via X509_VERIFY_PARAM_set1_ip_asc */
    {
        int sv[2];
        TriPiTlsConn *sc = NULL, *cc = NULL;
        CHECK(handshake_pair(ctx, tc->cert_v1, "127.0.0.1", TRIPI_TLS_VER_1_2, &sc, &cc, sv) == 0);
        tripi_tls_conn_destroy(sc);
        tripi_tls_conn_destroy(cc);
        close(sv[0]);
        close(sv[1]);
    }

    /* 4d. Mismatched IP literal (127.0.0.2) rejected fail-closed */
    {
        int sv[2];
        TriPiTlsConn *sc = NULL, *cc = NULL;
        CHECK(handshake_pair(ctx, tc->cert_v1, "127.0.0.2", TRIPI_TLS_VER_1_2, &sc, &cc, sv) != 0);
        CHECK(sc == NULL && cc == NULL);
    }

    /* 5. Repeated override_ssl probe after runtime loaded does not leak dlopen handles */
    for (int i = 0; i < 4; i++) {
        TriPiTlsConfig ocfg = scfg;
        ocfg.libssl_path    = "/nonexistent/override_libssl.so";
        ocfg.libcrypto_path = "/nonexistent/override_libcrypto.so";
        TriPiTlsError oerr = TRIPI_TLS_OK;
        CHECK(tripi_tls_ctx_create(&ocfg, &oerr, NULL, 0u) == NULL);
        CHECK(oerr == TRIPI_TLS_ERR_NO_LIBRARY);
    }

    CHECK(tripi_tls_ctx_wait_drain(ctx, 1000u) == TRIPI_TLS_OK);
    tripi_tls_ctx_destroy(ctx);
    printf("  [PASS] test_tls_phase1_security\n");
    return 0;
}

/* ============================================================================
 * 6. Python gRPC Gateway --dry-run & --self-test
 * ============================================================================ */

static int test_grpc_gateway_selftest(void) {
    CHECK(run_cmd_quiet("python3 tools/grpc_gateway/gateway.py --dry-run >/dev/null") == 0);
    CHECK(run_cmd_quiet("python3 tools/grpc_gateway/gateway.py --self-test") == 0);
    if (run_cmd_quiet("python3 -c 'import grpc_tools' >/dev/null 2>&1") == 0) {
        CHECK(run_cmd_quiet("python3 tools/grpc_gateway/gateway.py --check-proto-sync >/dev/null") == 0);
    } else {
        /* Static proto-sync check when optional grpc_tools wheel is not installed */
        CHECK(run_cmd_quiet(
            "python3 -c '"
            "import os, re; "
            "d = \"tools/grpc_gateway\"; "
            "p = open(os.path.join(d, \"tripi_inference.proto\")).read(); "
            "pb = open(os.path.join(d, \"tripi_inference_pb2.py\")).read(); "
            "gr = open(os.path.join(d, \"tripi_inference_pb2_grpc.py\")).read(); "
            "rpcs = re.findall(r\"\\brpc\\s+([A-Za-z0-9_]+)\\s*\\(\", p); "
            "assert len(rpcs) >= 5 and all(r in gr for r in rpcs) and \"tripi_inference.proto\" in pb"
            "'") == 0);
    }
    printf("  [PASS] test_grpc_gateway_selftest\n");
    return 0;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    int rc = test_config_and_plain_transport();
    if (rc != 0) return rc;

    TriPiTlsRuntimeInfo info;
    bool has_tls = tripi_tls_probe_runtime(&info);

    char dir_tmpl[] = "/tmp/tripi_tls_unit.XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    if (!dir) {
        perror("mkdtemp");
        return 1;
    }

    if (has_tls) {
        printf("  [INFO] runtime TLS loaded: %s + %s\n",
               info.libssl_loaded, info.libcrypto_loaded);
        TestCerts tc;
        if (generate_test_certs(dir, &tc)) {
            if (!rc) rc = test_tls_fail_closed_creds(&tc);
            if (!rc) rc = test_tls_handshake_io_and_timeout(&tc);
            if (!rc) rc = test_tls_live_rotation_and_failed_reload(&tc);
            if (!rc) rc = test_tls_concurrent_tsan_stress(&tc);
            if (!rc) rc = test_tls_phase1_security(&tc);
        } else {
            printf("  [INFO] openssl CLI unavailable; deterministic config/transport fallback ran\n");
        }
    } else {
        printf("  [INFO] libssl unavailable on host; deterministic fail-closed & plaintext checks ran\n");
    }

    rm_rf(dir);

    if (!rc) rc = test_grpc_gateway_selftest();
    if (rc == 0) {
        printf("test_tls_unit: ALL PASS\n");
    }
    return rc;
}
