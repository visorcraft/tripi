/*
 * tripi_server_http.h - Pure-C HTTP/1.1 Transport, Framing, Auth, and Route Dispatch.
 *
 * Separates socket/HTTP/CORS/Bearer-auth transport from inference control and
 * API-specific handlers (OpenAI /v1/... and Ollama /api/...).
 */
#ifndef TRIPI_SERVER_HTTP_H
#define TRIPI_SERVER_HTTP_H

#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_HTTP_MAX_ROUTES 64

typedef struct {
    char   method[16];
    char   path[512];
    char   auth[320];
    char   tenant_hdr[64];
    bool   tenant_hdr_truncated;
    char  *body;
    size_t body_len;
} TriPiHttpReq;

typedef struct {
    volatile sig_atomic_t *shutdown_flag; /* optional; NULL -> never shutting down */
    int                    stop_efd;      /* optional eventfd; < 0 if unused */
    size_t                 max_body_bytes;
    const char            *api_key;       /* optional Bearer secret; NULL/"" -> auth disabled */
} TriPiHttpTransport;

typedef void (*TriPiHttpRouteFn)(int fd, const TriPiHttpReq *req, void *ctx);
typedef void (*TriPiHttpHookFn)(const TriPiHttpReq *req, void *ctx);

typedef struct {
    const char      *method;
    const char      *path;
    bool             prefix;
    TriPiHttpRouteFn handler;
    void            *ctx;
} TriPiHttpRoute;

typedef struct {
    TriPiHttpTransport tp;
    TriPiHttpRoute     routes[TRIPI_HTTP_MAX_ROUTES];
    int                n_routes;
    TriPiHttpHookFn    on_request;
    void              *on_request_ctx;
} TriPiHttpRouter;

void tripi_http_req_free(TriPiHttpReq *req);

bool tripi_http_is_shutting_down(const TriPiHttpTransport *tp);
int  tripi_http_send_all(const TriPiHttpTransport *tp, int fd, const void *buf, size_t len);
int  tripi_http_read_request(const TriPiHttpTransport *tp, int fd, TriPiHttpReq *out);

void tripi_http_send_text(const TriPiHttpTransport *tp, int fd, int status,
                          const char *status_text, const char *content_type,
                          const char *body, size_t body_len);
void tripi_http_send_text_ex(const TriPiHttpTransport *tp, int fd, int status,
                             const char *status_text, const char *content_type,
                             const char *extra_headers,
                             const char *body, size_t body_len);
void tripi_http_send_json(const TriPiHttpTransport *tp, int fd, int status,
                          const char *status_text, const char *body, size_t body_len);
void tripi_http_send_json_ex(const TriPiHttpTransport *tp, int fd, int status,
                             const char *status_text, const char *extra_headers,
                             const char *body, size_t body_len);

/* OpenAI-formatted error: {"error":{"message":...,"type":...,"param":...,"code":...}} */
void tripi_http_send_openai_error(const TriPiHttpTransport *tp, int fd, int status,
                                  const char *status_text, const char *msg);
void tripi_http_send_openai_error_param(const TriPiHttpTransport *tp, int fd, int status,
                                        const char *status_text, const char *param,
                                        const char *msg);

/* Ollama-formatted error: {"error":"<message>"} */
void tripi_http_send_ollama_error(const TriPiHttpTransport *tp, int fd, int status,
                                  const char *status_text, const char *msg);

void tripi_http_router_init(TriPiHttpRouter *r, const TriPiHttpTransport *tp);
int  tripi_http_router_add(TriPiHttpRouter *r, const char *method, const char *path,
                           bool prefix, TriPiHttpRouteFn handler, void *ctx);

/* Read one HTTP/1.1 request from fd, handle CORS + Bearer auth, and invoke matching route.
 * Returns 0 if a request was processed (including 4xx responses), -1 on read/transport error. */
int  tripi_http_dispatch_fd(const TriPiHttpRouter *r, int fd);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_HTTP_H */
