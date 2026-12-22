/*
 * test_anima_serve.c - End-to-end CLI (--image-out, --inspect) and HTTP server
 * (GET /health, GET /v1/models, POST /v1/images/generations) tests for Anima-Gem-2.9B.
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tripi_anima.h"
#include "tripi_json.h"
#include "tripi_png.h"
#include "test_harness.h"

#define STBI_NO_STDIO
#include "third_party/stb_image.h"

static int pick_free_port(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    socklen_t len = sizeof(addr);
    if (getsockname(fd, (struct sockaddr *)&addr, &len) != 0) {
        close(fd);
        return -1;
    }
    int port = ntohs(addr.sin_port);
    close(fd);
    return port;
}

static int http_request(
    int port,
    const char *method,
    const char *path,
    const char *body,
    int *out_status,
    char **out_body,
    size_t *out_body_len
) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }

    size_t blen = body ? strlen(body) : 0;
    char req[1024];
    int rlen = snprintf(req, sizeof(req),
        "%s %s HTTP/1.1\r\n"
        "Host: 127.0.0.1:%d\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        method, path, port, blen);
    if (rlen <= 0 || send(fd, req, (size_t)rlen, 0) != rlen) {
        close(fd);
        return -1;
    }
    if (blen > 0 && send(fd, body, blen, 0) != (ssize_t)blen) {
        close(fd);
        return -1;
    }

    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); return -1; }
    for (;;) {
        if (len + 4096 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(fd); return -1; }
            buf = nb;
        }
        ssize_t n = recv(fd, buf + len, cap - len - 1, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf); close(fd); return -1;
        }
        if (n == 0) break;
        len += (size_t)n;
    }
    close(fd);
    buf[len] = '\0';

    int status = 0;
    if (sscanf(buf, "HTTP/1.%*d %d", &status) != 1) {
        free(buf);
        return -1;
    }
    char *sep = strstr(buf, "\r\n\r\n");
    if (!sep) {
        free(buf);
        return -1;
    }
    sep += 4;
    size_t resp_len = len - (size_t)(sep - buf);
    char *resp = (char *)malloc(resp_len + 1u);
    if (!resp) { free(buf); return -1; }
    memcpy(resp, sep, resp_len);
    resp[resp_len] = '\0';
    free(buf);

    *out_status = status;
    *out_body = resp;
    *out_body_len = resp_len;
    return 0;
}

int test_anima_cli_and_server_board(void) {
    char root[512], model_dir[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(model_dir, sizeof(model_dir), "%s/anima-gem-2.9b", root);

    if (!tripi_anima_is_model_dir(model_dir)) {
        g_skip++;
        return 0;
    }

    char cli_bin[1024], srv_bin[1024];
    test_resolve_bin("tripi-cli", cli_bin, sizeof(cli_bin));
    test_resolve_bin("tripi-server", srv_bin, sizeof(srv_bin));
    EXPECT(cli_bin[0] != '\0' && srv_bin[0] != '\0', "tripi-cli or tripi-server binary not found");

    /* 1. CLI --inspect */
    {
        const char *argv[] = { cli_bin, "-m", model_dir, "--inspect", NULL };
        EXPECT(run_argv_ok(argv, NULL) == 0, "tripi-cli --inspect failed on Anima dir");
    }

    /* 2. CLI --image-out end-to-end 128x128 2-step smoke */
    char png_path[256];
    snprintf(png_path, sizeof(png_path), "/tmp/tripi_test_anima_cli_%d.png", (int)getpid());
    unlink(png_path);
    {
        const char *argv[] = {
            cli_bin, "-m", model_dir,
            "-p", "a glowing lantern in a misty forest",
            "--negative", "blurry",
            "--width", "128", "--height", "128",
            "--steps", "2", "--cfg", "4.5", "--seed", "42",
            "--sampler", "dpmpp2m", "--anima-quant", "q4",
            "--image-out", png_path, "--bench", NULL
        };
        EXPECT(run_argv_ok(argv, NULL) == 0, "tripi-cli --image-out failed");
        EXPECT(path_is_file(png_path), "tripi-cli did not create output PNG");

        FILE *f = fopen(png_path, "rb");
        EXPECT(f != NULL, "failed to open generated PNG");
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        EXPECT(sz > 100, "generated PNG too small: %ld", sz);
        uint8_t *buf = (uint8_t *)malloc((size_t)sz);
        EXPECT(buf != NULL, "OOM reading PNG");
        size_t got = fread(buf, 1, (size_t)sz, f);
        fclose(f);
        unlink(png_path);

        int dw = 0, dh = 0, dch = 0;
        unsigned char *dec = stbi_load_from_memory(buf, (int)got, &dw, &dh, &dch, 3);
        free(buf);
        EXPECT(dec != NULL && dw == 128 && dh == 128 && dch == 3,
               "CLI PNG decode failed (got %dx%dx%d)", dw, dh, dch);
        stbi_image_free(dec);
    }

    /* 3. HTTP Server: /health, /v1/models, POST /v1/images/generations */
    int port = pick_free_port();
    EXPECT(port > 0, "failed to pick free TCP port");
    char port_s[16];
    snprintf(port_s, sizeof(port_s), "%d", port);

    pid_t pid = fork();
    EXPECT(pid >= 0, "fork() failed");
    if (pid == 0) {
        /* Close inherited fds >= 3 so child never holds any parent lock fd */
        for (int fd = 3; fd < 64; fd++) close(fd);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDOUT_FILENO);
            (void)dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        const char *sargv[] = {
            srv_bin, "-m", model_dir,
            "--host", "127.0.0.1", "--port", port_s,
            "--anima-quant", "q4",
            "--shutdown-grace-ms", "2000", NULL
        };
        execv(srv_bin, (char *const *)sargv);
        _exit(127);
    }

    int status = 0;
    char *body = NULL;
    size_t blen = 0;
    bool ready = false;
    for (int tries = 0; tries < 50; tries++) {
        if (http_request(port, "GET", "/health", NULL, &status, &body, &blen) == 0 && status == 200) {
            ready = true;
            break;
        }
        free(body); body = NULL;
        usleep(100000);
    }
    if (!ready) {
        (void)test_stop_server_safe(pid, "tripi-server(anima_ready)", 5000, 3000, NULL, NULL);
        EXPECT(ready, "tripi-server did not become healthy");
    }
    EXPECT(strstr(body, "\"image_gen_ready\":true") != NULL, "health missing image_gen_ready:true: %s", body);
    free(body); body = NULL;

    /* GET /v1/models */
    int rc = http_request(port, "GET", "/v1/models", NULL, &status, &body, &blen);
    if (rc != 0 || status != 200 || !strstr(body, "anima-gem-2.9b")) {
        free(body);
        (void)test_stop_server_safe(pid, "tripi-server(anima_models)", 5000, 3000, NULL, NULL);
        EXPECT(false, "GET /v1/models failed (rc=%d status=%d)", rc, status);
    }
    free(body); body = NULL;

    /* Invalid empty prompt -> 400 */
    rc = http_request(port, "POST", "/v1/images/generations", "{\"prompt\":\"\"}", &status, &body, &blen);
    free(body); body = NULL;
    if (rc != 0 || status != 400) {
        (void)test_stop_server_safe(pid, "tripi-server(anima_400)", 5000, 3000, NULL, NULL);
        EXPECT(false, "expected 400 for empty prompt, got rc=%d status=%d", rc, status);
    }

    /* POST /v1/images/generations -> valid base64 PNG */
    const char *req_json =
        "{\"prompt\":\"a red apple on a wooden table\","
        "\"size\":\"128x128\",\"steps\":2,\"sampler\":\"dpmpp2m\",\"seed\":42}";
    rc = http_request(port, "POST", "/v1/images/generations", req_json, &status, &body, &blen);
    int stop_rc = test_stop_server_safe(pid, "tripi-server(anima)", 5000, 3000, NULL, NULL);
    EXPECT(stop_rc == 0, "tripi-server(anima) did not exit cleanly (stop_rc=%d)", stop_rc);

    EXPECT(rc == 0 && status == 200 && body != NULL,
           "POST /v1/images/generations failed (rc=%d status=%d)", rc, status);

    TriPiJson *j = tripi_json_parse(body, blen);
    free(body);
    EXPECT(j != NULL && j->type == TRIPI_JSON_OBJECT, "invalid JSON response from /v1/images/generations");
    EXPECT(tripi_json_get_i64(j, "created", 0) > 1000000000LL, "missing valid 'created' timestamp");
    const TriPiJson *data = tripi_json_get(j, "data");
    EXPECT(data && data->type == TRIPI_JSON_ARRAY && tripi_json_len(data) == 1, "missing data[0]");
    const char *b64 = tripi_json_get_str(tripi_json_at(data, 0), "b64_json", NULL);
    EXPECT(b64 && strlen(b64) > 100, "missing b64_json");

    uint8_t *png_bytes = NULL;
    size_t png_len = 0;
    EXPECT(tripi_base64_decode(b64, strlen(b64), &png_bytes, &png_len) == 0 && png_len > 100,
           "base64 decode of b64_json failed");
    tripi_json_free(j);

    int dw = 0, dh = 0, dch = 0;
    unsigned char *dec = stbi_load_from_memory(png_bytes, (int)png_len, &dw, &dh, &dch, 3);
    free(png_bytes);
    EXPECT(dec != NULL && dw == 128 && dh == 128 && dch == 3,
           "HTTP b64_json PNG decode failed (got %dx%dx%d)", dw, dh, dch);
    stbi_image_free(dec);
    return 0;
}
