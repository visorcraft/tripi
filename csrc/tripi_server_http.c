/*
 * tripi_server_http.c - Pure-C HTTP/1.1 Transport, Framing, Auth, and Route Dispatch.
 */
#define _GNU_SOURCE

#include "tripi_server_http.h"

#include <ctype.h>
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

#include "tripi_json.h"
#include "tripi_tools.h"

void tripi_http_req_free(TriPiHttpReq *req) {
    if (!req) return;
    free(req->body);
    req->body = NULL;
    req->body_len = 0;
}

bool tripi_http_is_shutting_down(const TriPiHttpTransport *tp) {
    return (tp && tp->shutdown_flag && *tp->shutdown_flag != 0);
}

static bool strncaseeq(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static int poll_readable_or_stop(const TriPiHttpTransport *tp, int fd, int timeout_ms) {
    if (tripi_http_is_shutting_down(tp)) return -1;
    int stop_efd = tp ? tp->stop_efd : -1;
    struct pollfd pfds[2];
    pfds[0].fd = fd;       pfds[0].events = POLLIN; pfds[0].revents = 0;
    pfds[1].fd = stop_efd; pfds[1].events = POLLIN; pfds[1].revents = 0;
    int nfds = (stop_efd >= 0) ? 2 : 1;
    int pr = poll(pfds, (nfds_t)nfds, timeout_ms);
    if (pr <= 0 || tripi_http_is_shutting_down(tp)) return -1;
    if (nfds == 2 && (pfds[1].revents & POLLIN)) return -1;
    if (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) return -1;
    return (pfds[0].revents & POLLIN) ? 1 : -1;
}

int tripi_http_send_all(const TriPiHttpTransport *tp, int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    int stop_efd = tp ? tp->stop_efd : -1;
    size_t sent = 0;
    while (sent < len) {
        if (tripi_http_is_shutting_down(tp)) return -1;
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                struct pollfd pfds[2];
                pfds[0].fd = fd;       pfds[0].events = POLLOUT; pfds[0].revents = 0;
                pfds[1].fd = stop_efd; pfds[1].events = POLLIN;  pfds[1].revents = 0;
                int nfds = (stop_efd >= 0) ? 2 : 1;
                int pr = poll(pfds, (nfds_t)nfds, 1000);
                if (pr <= 0 || tripi_http_is_shutting_down(tp)) return -1;
                if (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) return -1;
                continue;
            }
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

void tripi_http_send_text_ex(const TriPiHttpTransport *tp, int fd, int status,
                             const char *status_text, const char *content_type,
                             const char *extra_headers,
                             const char *body, size_t body_len) {
    char hdr[1536];
    const char *eh = (extra_headers && extra_headers[0]) ? extra_headers : "";
    const char *expose = eh[0] ? "Access-Control-Expose-Headers: X-TriPi-Recall-Sources\r\n" : "";
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Authorization, Content-Type, X-Tenant-Id\r\n"
        "%s%s"
        "Connection: close\r\n\r\n",
        status, status_text, content_type, body_len, expose, eh);
    if (hl > 0) {
        size_t hlen = ((size_t)hl < sizeof(hdr)) ? (size_t)hl : (sizeof(hdr) - 1u);
        (void)tripi_http_send_all(tp, fd, hdr, hlen);
    }
    if (body && body_len > 0) (void)tripi_http_send_all(tp, fd, body, body_len);
}

void tripi_http_send_text(const TriPiHttpTransport *tp, int fd, int status,
                          const char *status_text, const char *content_type,
                          const char *body, size_t body_len) {
    tripi_http_send_text_ex(tp, fd, status, status_text, content_type, NULL, body, body_len);
}

void tripi_http_send_json_ex(const TriPiHttpTransport *tp, int fd, int status,
                             const char *status_text, const char *extra_headers,
                             const char *body, size_t body_len) {
    tripi_http_send_text_ex(tp, fd, status, status_text, "application/json; charset=utf-8",
                            extra_headers, body, body_len);
}

void tripi_http_send_json(const TriPiHttpTransport *tp, int fd, int status,
                          const char *status_text, const char *body, size_t body_len) {
    tripi_http_send_json_ex(tp, fd, status, status_text, NULL, body, body_len);
}

void tripi_http_send_openai_error(const TriPiHttpTransport *tp, int fd, int status,
                                  const char *status_text, const char *msg) {
    const char *type = "invalid_request_error";
    const char *code = NULL;
    if (status == 401) {
        code = "invalid_api_key";
    } else if (status == 404) {
        code = "not_found";
    } else if (status == 413) {
        code = "request_too_large";
    } else if (status == 503) {
        type = "server_error";
        code = "service_unavailable";
    } else if (status >= 500 && status < 600) {
        type = "server_error";
        code = "internal_error";
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256);
    tripi_format_error(&jb, type, code, NULL, msg);
    tripi_http_send_json(tp, fd, status, status_text, jb.buf, jb.len);
    tripi_jb_free(&jb);
}

void tripi_http_send_openai_error_param(const TriPiHttpTransport *tp, int fd, int status,
                                        const char *status_text, const char *param,
                                        const char *msg) {
    const char *code = (param && strcmp(param, "model") == 0)
                     ? "model_not_found" : "unsupported_parameter";
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256);
    tripi_format_error(&jb, "invalid_request_error", code, param, msg);
    tripi_http_send_json(tp, fd, status, status_text, jb.buf, jb.len);
    tripi_jb_free(&jb);
}

void tripi_http_send_ollama_error(const TriPiHttpTransport *tp, int fd, int status,
                                  const char *status_text, const char *msg) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256);
    tripi_jb_puts(&jb, "{\"error\":");
    tripi_jb_cstr(&jb, msg ? msg : "unknown error");
    tripi_jb_putc(&jb, '}');
    tripi_http_send_json(tp, fd, status, status_text, jb.buf, jb.len);
    tripi_jb_free(&jb);
}

int tripi_http_read_request(const TriPiHttpTransport *tp, int fd, TriPiHttpReq *out) {
    memset(out, 0, sizeof(*out));
    size_t max_body = (tp && tp->max_body_bytes > 0) ? tp->max_body_bytes : (32u * 1024u * 1024u);
    size_t cap = 8192, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return -1;

    char *hdr_end = NULL;
    while (!hdr_end) {
        if (len + 1 >= cap) {
            if (cap >= 65536) { free(buf); return -2; }
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return -1; }
            buf = nb;
        }
        if (poll_readable_or_stop(tp, fd, 15000) <= 0) { free(buf); return -1; }
        ssize_t n = recv(fd, buf + len, cap - len - 1, 0);
        if (n <= 0) { free(buf); return -1; }
        len += (size_t)n;
        buf[len] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
    }

    size_t hdr_len = (size_t)(hdr_end - buf) + 4u;
    char *line_end = strstr(buf, "\r\n");
    if (!line_end) { free(buf); return -1; }
    *line_end = '\0';
    char *sp1 = strchr(buf, ' ');
    if (!sp1) { free(buf); return -1; }
    *sp1 = '\0';
    snprintf(out->method, sizeof(out->method), "%s", buf);
    char *pstart = sp1 + 1;
    char *sp2 = strchr(pstart, ' ');
    if (sp2) *sp2 = '\0';
    char *qmark = strchr(pstart, '?');
    if (qmark) *qmark = '\0';
    snprintf(out->path, sizeof(out->path), "%s", pstart);

    size_t content_len = 0;
    bool seen_auth = false;
    bool seen_tenant = false;
    char *cur = line_end + 2;
    while (cur < hdr_end) {
        char *eol = strstr(cur, "\r\n");
        if (!eol || eol == cur) break;
        size_t llen = (size_t)(eol - cur);
        if (llen > 15 && strncaseeq(cur, "Content-Length:", 15)) {
            const char *v = cur + 15;
            while (*v == ' ' || *v == '\t') v++;
            long cl = strtol(v, NULL, 10);
            if (cl > 0) content_len = (size_t)cl;
        } else if (llen >= 14 && strncaseeq(cur, "Authorization:", 14)) {
            const char *v = cur + 14;
            while (*v == ' ' || *v == '\t') v++;
            size_t vl = (size_t)(eol - v);
            if (seen_auth || vl >= sizeof(out->auth)) {
                free(buf);
                tripi_http_req_free(out);
                return -4;
            }
            seen_auth = true;
            memcpy(out->auth, v, vl);
            out->auth[vl] = '\0';
        } else if (llen >= 12 && strncaseeq(cur, "X-Tenant-Id:", 12)) {
            const char *v = cur + 12;
            while (*v == ' ' || *v == '\t') v++;
            size_t vl = (size_t)(eol - v);
            if (seen_tenant || vl >= sizeof(out->tenant_hdr)) {
                free(buf);
                tripi_http_req_free(out);
                return -4;
            }
            seen_tenant = true;
            out->tenant_hdr_truncated = false;
            memcpy(out->tenant_hdr, v, vl);
            out->tenant_hdr[vl] = '\0';
        }
        cur = eol + 2;
    }

    if (content_len > max_body) {
        free(buf);
        return -3;
    }

    if (content_len > 0) {
        out->body = (char *)malloc(content_len + 1u);
        if (!out->body) { free(buf); return -1; }
        size_t already = (len > hdr_len) ? (len - hdr_len) : 0;
        if (already > content_len) already = content_len;
        if (already > 0) memcpy(out->body, buf + hdr_len, already);
        size_t got = already;
        while (got < content_len) {
            if (poll_readable_or_stop(tp, fd, 15000) <= 0) {
                free(buf);
                tripi_http_req_free(out);
                return -1;
            }
            ssize_t n = recv(fd, out->body + got, content_len - got, 0);
            if (n <= 0) {
                free(buf);
                tripi_http_req_free(out);
                return -1;
            }
            got += (size_t)n;
        }
        out->body[content_len] = '\0';
        out->body_len = content_len;
    }

    free(buf);
    return 0;
}

void tripi_http_router_init(TriPiHttpRouter *r, const TriPiHttpTransport *tp) {
    memset(r, 0, sizeof(*r));
    if (tp) {
        r->tp = *tp;
    } else {
        r->tp.stop_efd = -1;
        r->tp.max_body_bytes = 32u * 1024u * 1024u;
    }
}

int tripi_http_router_add(TriPiHttpRouter *r, const char *method, const char *path,
                          bool prefix, TriPiHttpRouteFn handler, void *ctx) {
    if (!r || !method || !path || !handler) return -1;
    if (r->n_routes >= TRIPI_HTTP_MAX_ROUTES) return -1;
    TriPiHttpRoute *rt = &r->routes[r->n_routes++];
    rt->method  = method;
    rt->path    = path;
    rt->prefix  = prefix;
    rt->handler = handler;
    rt->ctx     = ctx;
    return 0;
}

static bool path_is_ollama_api(const char *path) {
    return (path && strncmp(path, "/api/", 5) == 0);
}

int tripi_http_dispatch_fd(const TriPiHttpRouter *r, int fd) {
    if (!r || fd < 0) return -1;
    TriPiHttpReq req;
    memset(&req, 0, sizeof(req));
    int rrc = tripi_http_read_request(&r->tp, fd, &req);
    if (rrc == -4) {
        if (path_is_ollama_api(req.path)) {
            tripi_http_send_ollama_error(&r->tp, fd, 400, "Bad Request",
                                         "invalid, oversized, or duplicate Authorization / X-Tenant-Id header");
        } else {
            tripi_http_send_openai_error(&r->tp, fd, 400, "Bad Request",
                                         "invalid, oversized, or duplicate Authorization / X-Tenant-Id header");
        }
        tripi_http_req_free(&req);
        return 0;
    }
    if (rrc == -3) {
        tripi_http_send_openai_error(&r->tp, fd, 413, "Payload Too Large",
                                     "request body exceeds server limit");
        tripi_http_req_free(&req);
        return 0;
    }
    if (rrc != 0) {
        tripi_http_req_free(&req);
        return -1;
    }

    if (strcmp(req.method, "OPTIONS") == 0) {
        const char *cors =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Authorization, Content-Type, X-Tenant-Id\r\n"
            "Connection: close\r\n\r\n";
        (void)tripi_http_send_all(&r->tp, fd, cors, strlen(cors));
        tripi_http_req_free(&req);
        return 0;
    }

    if (r->tp.api_key && r->tp.api_key[0] && strcmp(req.path, "/health") != 0) {
        char expect[320];
        snprintf(expect, sizeof(expect), "Bearer %s", r->tp.api_key);
        if (strcmp(req.auth, expect) != 0) {
            if (path_is_ollama_api(req.path)) {
                tripi_http_send_ollama_error(&r->tp, fd, 401, "Unauthorized",
                                             "missing or invalid Bearer token");
            } else {
                tripi_http_send_openai_error(&r->tp, fd, 401, "Unauthorized",
                                             "missing or invalid Bearer token");
            }
            tripi_http_req_free(&req);
            return 0;
        }
    }

    if (r->on_request) {
        r->on_request(&req, r->on_request_ctx);
    }

    for (int i = 0; i < r->n_routes; i++) {
        const TriPiHttpRoute *rt = &r->routes[i];
        if (strcmp(req.method, rt->method) != 0) continue;
        bool match = rt->prefix
            ? (strncmp(req.path, rt->path, strlen(rt->path)) == 0)
            : (strcmp(req.path, rt->path) == 0);
        if (match) {
            rt->handler(fd, &req, rt->ctx);
            tripi_http_req_free(&req);
            return 0;
        }
    }

    if (path_is_ollama_api(req.path)) {
        tripi_http_send_ollama_error(&r->tp, fd, 404, "Not Found", "endpoint not found");
    } else {
        tripi_http_send_openai_error(&r->tp, fd, 404, "Not Found", "endpoint not found");
    }
    tripi_http_req_free(&req);
    return 0;
}
