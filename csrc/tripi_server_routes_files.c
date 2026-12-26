/*
 * tripi_server_routes_files.c - Phase 4.1 (H7+D4) Streaming Uploads, Tenant-Owned
 *                               Files (/v1/files), Durable Model-Bound Batches
 *                               (/v1/batches), and Phase 4.3 Opt-In Static WebUI.
 *
 * Strictly server-side: NEVER exported through libtripi_engine.map.
 * Zero abort() or exit() calls anywhere in this module.
 */
#define _GNU_SOURCE

#include "tripi_server_routes_int.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tripi_hash.h"
#include "tripi_strict_cfg.h"

/* OpenAI-formatted JSON error helper supporting custom extra headers (e.g. Retry-After). */
static int p4_send_openai_error_ex(TriPiHttpConn *conn, int status,
                                   const char *status_text,
                                   const char *extra_headers,
                                   const char *msg) {
    const char *type = "invalid_request_error";
    const char *code = NULL;
    if (status == 401) {
        type = "authentication_error";
        code = "invalid_api_key";
    } else if (status == 403) {
        type = "permission_error";
        code = "insufficient_permissions";
    } else if (status == 429) {
        type = "rate_limit_error";
        code = "rate_limit_exceeded";
    } else if (status == 503) {
        type = "server_error";
        code = "service_unavailable";
    } else if (status >= 500 && status < 600) {
        type = "server_error";
        code = "internal_error";
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"error\":{\"message\":");
    tripi_jb_cstr(&jb, msg ? msg : "");
    tripi_jb_puts(&jb, ",\"type\":");
    tripi_jb_cstr(&jb, type);
    tripi_jb_puts(&jb, ",\"param\":null,\"code\":");
    if (code) tripi_jb_cstr(&jb, code);
    else tripi_jb_puts(&jb, "null");
    tripi_jb_puts(&jb, "}}");
    int rc = tripi_http_conn_send_json_ex(conn, status, status_text, extra_headers,
                                          jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
    tripi_jb_free(&jb);
    return rc;
}

/* ============================================================================
 * Small URL / Query / Header Parsing Helpers
 * ============================================================================ */

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

/* Extract and percent-decode a query parameter value from `query` (without leading '?'). */
static bool p4_query_get_param(const char *query, const char *key, char *out, size_t out_cap) {
    if (out && out_cap > 0u) out[0] = '\0';
    if (!query || !query[0] || !key || !key[0] || !out || out_cap < 2u) return false;
    size_t klen = strlen(key);
    const char *p = query;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t seg_len = amp ? (size_t)(amp - p) : strlen(p);
        if (seg_len > klen && memcmp(p, key, klen) == 0 && p[klen] == '=') {
            const char *v = p + klen + 1u;
            size_t vlen = seg_len - klen - 1u;
            size_t w = 0u;
            for (size_t i = 0u; i < vlen && w + 1u < out_cap; i++) {
                if (v[i] == '%' && i + 2u < vlen) {
                    int h1 = hex_val(v[i + 1u]);
                    int h2 = hex_val(v[i + 2u]);
                    if (h1 >= 0 && h2 >= 0) {
                        char ch = (char)((h1 << 4) | h2);
                        if (ch == '\0') return false;
                        out[w++] = ch;
                        i += 2u;
                        continue;
                    }
                } else if (v[i] == '+') {
                    out[w++] = ' ';
                    continue;
                }
                out[w++] = v[i];
            }
            out[w] = '\0';
            return true;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return false;
}

static bool p4_get_effective_principal(TriPiServerP4State *p4,
                                       const TriPiHttpConn *conn,
                                       TriPiAuthPrincipal *out_princ) {
    memset(out_princ, 0, sizeof(*out_princ));
    out_princ->key_index    = UINT32_MAX;
    out_princ->tenant_index = UINT32_MAX;
    if (p4 && p4->ops.get_principal && p4->ops.get_principal(conn, out_princ)) {
        return true;
    }
    if (p4 && p4->auth) {
        out_princ->mode = tripi_auth_mode(p4->auth);
    }
    return (out_princ->mode == TRIPI_AUTH_MODE_NONE);
}

static const char *p4_infer_mime_from_filename(const char *fname, TriPiArtifactPurpose purpose) {
    if (fname && fname[0]) {
        const char *dot = strrchr(fname, '.');
        if (dot) {
            if (strcasecmp(dot, ".jsonl") == 0 || strcasecmp(dot, ".ndjson") == 0) return "application/jsonl";
            if (strcasecmp(dot, ".json") == 0) return "application/json";
            if (strcasecmp(dot, ".pdf") == 0)  return "application/pdf";
            if (strcasecmp(dot, ".png") == 0)  return "image/png";
            if (strcasecmp(dot, ".jpg") == 0 || strcasecmp(dot, ".jpeg") == 0) return "image/jpeg";
            if (strcasecmp(dot, ".webp") == 0) return "image/webp";
            if (strcasecmp(dot, ".txt") == 0 || strcasecmp(dot, ".md") == 0) return "text/plain";
            if (strcasecmp(dot, ".csv") == 0)  return "text/csv";
        }
    }
    if (purpose == TRIPI_ARTIFACT_PURPOSE_BATCH) return "application/jsonl";
    if (purpose == TRIPI_ARTIFACT_PURPOSE_VISION ||
        purpose == TRIPI_ARTIFACT_PURPOSE_IMAGE_GEN) return "image/png";
    return "application/octet-stream";
}

static bool p4_parse_multipart_boundary(const char *ct, char *out_boundary, size_t cap) {
    if (out_boundary && cap > 0u) out_boundary[0] = '\0';
    if (!ct || !out_boundary || cap < 4u) return false;
    if (strncasecmp(ct, "multipart/form-data", 19u) != 0) return false;
    const char *p = ct + 19u;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ';') p++;
        if (!*p) break;
        if (strncasecmp(p, "boundary=", 9u) == 0) {
            p += 9u;
            bool quoted = (*p == '"');
            if (quoted) p++;
            size_t w = 0u;
            while (*p && w + 1u < cap) {
                if (quoted) {
                    if (*p == '"') break;
                } else {
                    if (*p == ';' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') break;
                }
                if ((unsigned char)*p < 0x20u || (unsigned char)*p == 0x7Fu) return false;
                out_boundary[w++] = *p++;
            }
            out_boundary[w] = '\0';
            if (quoted && *p != '"') return false;
            return (w >= 1u && w <= 128u);
        }
        while (*p && *p != ';') p++;
    }
    return false;
}

/* Extract a quoted or token parameter (e.g. name="...", filename="...") from Content-Disposition. */
static bool p4_parse_cd_param(const char *line, const char *key, char *out, size_t cap) {
    if (out && cap > 0u) out[0] = '\0';
    if (!line || !key || !out || cap < 2u) return false;
    size_t klen = strlen(key);
    const char *p = line;
    while (*p) {
        while (*p && *p != ';') p++;
        if (!*p) break;
        p++;
        while (*p == ' ' || *p == '\t') p++;
        if (strncasecmp(p, key, klen) == 0 && p[klen] == '=') {
            p += klen + 1u;
            bool quoted = (*p == '"');
            if (quoted) p++;
            size_t w = 0u;
            while (*p && w + 1u < cap) {
                if (quoted) {
                    if (*p == '\\' && p[1] != '\0') {
                        p++;
                        out[w++] = *p++;
                        continue;
                    }
                    if (*p == '"') break;
                } else {
                    if (*p == ';' || *p == '\r' || *p == '\n') break;
                }
                out[w++] = *p++;
            }
            out[w] = '\0';
            return true;
        }
    }
    return false;
}

/* ============================================================================
 * 4.1 (H7 + D4) O(1)-Memory Streaming POST /v1/files Upload Sink
 * ============================================================================ */

typedef enum {
    MP_STATE_PREAMBLE  = 0,
    MP_STATE_PART_HDRS = 1,
    MP_STATE_FIELD_VAL = 2,
    MP_STATE_FILE_BODY = 3,
    MP_STATE_SKIP_PART = 4,
    MP_STATE_EPILOGUE  = 5,
} MpParseState;

typedef struct {
    TriPiServerP4State    *p4;
    TriPiAuthPrincipal     principal;
    bool                   is_multipart;

    /* Active H7/D4 upload session (O(1) bounded 64 KiB write buffer) */
    TriPiArtifactUpload   *upload;
    bool                   upload_started;
    bool                   upload_finished;
    bool                   is_chunked_framing;
    bool                   failed;
    int                    err_http;
    char                   err_msg[256];

    /* Metadata resolved from query or multipart fields */
    TriPiArtifactPurpose   purpose;
    bool                   purpose_set;
    char                   filename[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    char                   content_type[TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN + 1u];
    char                   expected_sha256[128];

    /* Incremental O(1)-memory multipart state */
    MpParseState           mp_state;
    char                   delim[144];       /* "--<boundary>" */
    size_t                 delim_len;
    char                   crlf_delim[148];  /* "\r\n--<boundary>" */
    size_t                 crlf_delim_len;
    char                   part_name[64];
    char                   part_filename[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    char                   part_ctype[TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN + 1u];
    uint8_t               *buf;              /* small bounded sliding window / hdr buf */
    size_t                 buf_len;
    size_t                 buf_cap;
    char                   field_val[256];
    size_t                 field_len;
    bool                   seen_file_part;
    bool                   seen_closing_delim;

    /* Deferred O(1)-RAM spool when multipart 'file' arrives before 'purpose' */
    int                    spool_fd;
    bool                   using_spool;
    uint64_t               spool_bytes;

    /* Running SHA-256 for direct-streaming multipart uploads when 'sha256' arrives after 'file' */
    TriPiSha256            stream_sha_ctx;
    bool                   stream_sha_active;
    bool                   sha256_after_upload;
} FilesUploadStreamCtx;

static void fup_set_err(FilesUploadStreamCtx *c, int http_st, const char *msg) {
    if (!c || c->failed) return;
    c->failed   = true;
    c->err_http = (http_st >= 400 && http_st <= 599) ? http_st : 400;
    snprintf(c->err_msg, sizeof(c->err_msg), "%s", (msg && msg[0]) ? msg : "upload failed");
}

static int fup_buf_append(FilesUploadStreamCtx *c, const uint8_t *data, size_t len, size_t max_cap) {
    if (len == 0u) return 0;
    if (c->buf_len + len > max_cap) return -1;
    if (c->buf_len + len > c->buf_cap) {
        size_t ncap = c->buf_cap ? c->buf_cap * 2u : 4096u;
        while (ncap < c->buf_len + len) ncap *= 2u;
        if (ncap > max_cap) ncap = max_cap;
        uint8_t *nb = (uint8_t *)realloc(c->buf, ncap);
        if (!nb) return -1;
        c->buf     = nb;
        c->buf_cap = ncap;
    }
    memcpy(c->buf + c->buf_len, data, len);
    c->buf_len += len;
    return 0;
}

static void fup_buf_consume(FilesUploadStreamCtx *c, size_t n) {
    if (!c || n == 0u) return;
    if (n >= c->buf_len) {
        c->buf_len = 0u;
        return;
    }
    memmove(c->buf, c->buf + n, c->buf_len - n);
    c->buf_len -= n;
}

static const uint8_t *p4_memmem(const uint8_t *hay, size_t hay_len,
                                const uint8_t *ndl, size_t ndl_len) {
    if (!hay || !ndl || ndl_len == 0u || hay_len < ndl_len) return NULL;
    for (size_t i = 0u; i + ndl_len <= hay_len; i++) {
        if (hay[i] == ndl[0] && memcmp(hay + i, ndl, ndl_len) == 0) {
            return hay + i;
        }
    }
    return NULL;
}

static int fup_begin_artifact_upload(FilesUploadStreamCtx *c,
                                     TriPiUploadFraming framing,
                                     uint64_t declared_size) {
    if (c->upload_started) return 0;

    TriPiArtifactPurpose purpose = c->purpose_set ? c->purpose : TRIPI_ARTIFACT_PURPOSE_USER_DATA;
    const char *raw_fname = c->filename[0] ? c->filename
                          : ((purpose == TRIPI_ARTIFACT_PURPOSE_BATCH) ? "batch.jsonl" : "upload.bin");
    char clean_fname[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
    TriPiUploadError ferr = tripi_upload_validate_filename(raw_fname, strlen(raw_fname),
                                                           clean_fname, sizeof(clean_fname));
    if (ferr != TRIPI_UPLOAD_OK) {
        fup_set_err(c, tripi_upload_error_http_status(ferr), "invalid upload filename");
        return -1;
    }

    const char *raw_ct = c->content_type[0] ? c->content_type
                       : p4_infer_mime_from_filename(clean_fname, purpose);
    /* If caller passed generic application/octet-stream for a .jsonl/.pdf/.png file, infer specific allowed MIME */
    if (strcasecmp(raw_ct, "application/octet-stream") == 0) {
        const char *inferred = p4_infer_mime_from_filename(clean_fname, purpose);
        if (inferred && strcasecmp(inferred, "application/octet-stream") != 0) {
            raw_ct = inferred;
        }
    }

    char exp_sha_norm[TRIPI_SHA256_HEX];
    const char *exp_sha = NULL;
    if (c->expected_sha256[0]) {
        uint8_t dig[TRIPI_SHA256_BYTES];
        TriPiUploadError derr = tripi_upload_parse_digest(c->expected_sha256, strlen(c->expected_sha256),
                                                          dig, exp_sha_norm);
        if (derr != TRIPI_UPLOAD_OK) {
            fup_set_err(c, 400, "invalid expected sha256 digest");
            return -1;
        }
        exp_sha = exp_sha_norm;
    }

    TriPiArtifactUploadReq ureq;
    memset(&ureq, 0, sizeof(ureq));
    ureq.principal       = &c->principal;
    ureq.purpose         = purpose;
    ureq.framing         = framing;
    ureq.declared_size   = declared_size;
    ureq.expected_sha256 = exp_sha;
    ureq.filename        = clean_fname;
    ureq.content_type    = raw_ct;

    char uerr[256] = {0};
    TriPiArtError aerr = tripi_artifact_upload_begin(c->p4->artifacts, &ureq, &c->upload, uerr, sizeof(uerr));
    if (aerr != TRIPI_ART_OK || !c->upload) {
        fup_set_err(c, tripi_artifact_error_http_status(aerr),
                    uerr[0] ? uerr : tripi_artifact_error_str(aerr));
        return -1;
    }
    c->upload_started     = true;
    c->is_chunked_framing = (framing == TRIPI_UPLOAD_FRAMING_CHUNKED);
    return 0;
}

static int fup_feed_chunked_wire(FilesUploadStreamCtx *c, const uint8_t *wire, size_t len) {
    size_t off = 0u;
    while (off < len) {
        size_t consumed = 0u;
        TriPiArtError aerr = TRIPI_ART_OK;
        char uerr[256] = {0};
        TriPiUploadChunkResult cres = tripi_artifact_upload_feed_chunked(
            c->upload, wire + off, len - off, &consumed, &aerr, uerr, sizeof(uerr));
        if (cres == TRIPI_UPLOAD_CHUNK_ERROR || aerr != TRIPI_ART_OK) {
            fup_set_err(c, tripi_artifact_error_http_status(aerr),
                        uerr[0] ? uerr : tripi_artifact_error_str(aerr));
            return -1;
        }
        if (consumed == 0u) {
            fup_set_err(c, 400, "stalled chunked upload stream");
            return -1;
        }
        off += consumed;
    }
    return 0;
}

static int fup_open_spool_fd(FilesUploadStreamCtx *c) {
    char tmpl[1280];
    int fd = -1;
    if (c->p4 && c->p4->artifacts_dir[0]) {
        int n = snprintf(tmpl, sizeof(tmpl), "%s/.tripi_fup_spool_XXXXXX", c->p4->artifacts_dir);
        if (n > 0 && (size_t)n < sizeof(tmpl)) {
            fd = mkostemp(tmpl, O_CLOEXEC);
            if (fd >= 0) {
                (void)unlink(tmpl);
            }
        }
    }
    if (fd < 0) {
        snprintf(tmpl, sizeof(tmpl), "/tmp/tripi_fup_spool_XXXXXX");
        fd = mkostemp(tmpl, O_CLOEXEC);
        if (fd >= 0) {
            (void)unlink(tmpl);
        }
    }
    if (fd < 0) {
        fup_set_err(c, 500, "failed creating temporary multipart spool file");
        return -1;
    }
    c->spool_fd    = fd;
    c->using_spool = true;
    c->spool_bytes = 0u;
    return 0;
}

static int fup_write_spool_bytes(FilesUploadStreamCtx *c, const uint8_t *data, size_t len) {
    if (len == 0u) return 0;
    if (c->spool_fd < 0) {
        fup_set_err(c, 500, "multipart spool file not open");
        return -1;
    }
    uint64_t limit = (c->p4 && c->p4->artifacts_max_file_bytes > 0u)
                   ? c->p4->artifacts_max_file_bytes
                   : TRIPI_ART_DEFAULT_MAX_FILE_BYTES;
    if ((uint64_t)len > limit || c->spool_bytes > limit - (uint64_t)len) {
        fup_set_err(c, 413, "uploaded file exceeds maximum artifact size");
        return -1;
    }
    size_t off = 0u;
    while (off < len) {
        ssize_t w = write(c->spool_fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            fup_set_err(c, (errno == ENOSPC) ? 507 : 500,
                        (errno == ENOSPC) ? "insufficient storage spooling upload"
                                          : "failed writing temporary multipart spool file");
            return -1;
        }
        if (w == 0) {
            fup_set_err(c, 500, "short write to temporary multipart spool file");
            return -1;
        }
        off += (size_t)w;
    }
    c->spool_bytes += (uint64_t)len;
    return 0;
}

static int fup_write_payload_bytes(FilesUploadStreamCtx *c, const uint8_t *data, size_t len) {
    if (len == 0u) return 0;
    if (c->using_spool) {
        return fup_write_spool_bytes(c, data, len);
    }
    if (!c->upload_started || !c->upload) {
        fup_set_err(c, 500, "upload session not started");
        return -1;
    }
    if (c->stream_sha_active) {
        tripi_sha256_update(&c->stream_sha_ctx, data, len);
    }
    if (c->is_chunked_framing) {
        char chdr[32];
        int hn = snprintf(chdr, sizeof(chdr), "%zx\r\n", len);
        if (hn <= 0 || (size_t)hn >= sizeof(chdr)) {
            fup_set_err(c, 500, "chunk header format failed");
            return -1;
        }
        if (fup_feed_chunked_wire(c, (const uint8_t *)chdr, (size_t)hn) != 0 ||
            fup_feed_chunked_wire(c, data, len) != 0 ||
            fup_feed_chunked_wire(c, (const uint8_t *)"\r\n", 2u) != 0) {
            return -1;
        }
        return 0;
    }
    char uerr[256] = {0};
    TriPiArtError aerr = tripi_artifact_upload_write(c->upload, data, len, uerr, sizeof(uerr));
    if (aerr != TRIPI_ART_OK) {
        fup_set_err(c, tripi_artifact_error_http_status(aerr),
                    uerr[0] ? uerr : tripi_artifact_error_str(aerr));
        return -1;
    }
    return 0;
}

static void fup_finish_field(FilesUploadStreamCtx *c) {
    c->field_val[c->field_len] = '\0';
    /* Trim optional leading/trailing whitespace on small control fields */
    char *s = c->field_val;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    size_t sl = strlen(s);
    while (sl > 0u && (s[sl - 1u] == ' ' || s[sl - 1u] == '\t' || s[sl - 1u] == '\r' || s[sl - 1u] == '\n')) {
        s[--sl] = '\0';
    }
    if (strcmp(c->part_name, "purpose") == 0) {
        TriPiArtifactPurpose p = tripi_artifact_parse_purpose(s);
        if (p == TRIPI_ARTIFACT_PURPOSE_NONE) {
            fup_set_err(c, 400, "invalid or unsupported file 'purpose'");
            return;
        }
        if (c->upload_started && c->purpose != p) {
            fup_set_err(c, 400, "conflicting 'purpose' fields in multipart upload");
            return;
        }
        c->purpose     = p;
        c->purpose_set = true;
    } else if (strcmp(c->part_name, "sha256") == 0 || strcmp(c->part_name, "expected_sha256") == 0) {
        snprintf(c->expected_sha256, sizeof(c->expected_sha256), "%.*s",
                 (int)(sizeof(c->expected_sha256) - 1u), s);
        if (c->upload_started) {
            c->sha256_after_upload = true;
        }
    }
    c->field_len = 0u;
}

static int fup_parse_part_headers(FilesUploadStreamCtx *c, const char *hdrs, size_t hlen) {
    c->part_name[0]     = '\0';
    c->part_filename[0] = '\0';
    c->part_ctype[0]    = '\0';

    const char *p = hdrs;
    const char *end = hdrs + hlen;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        size_t llen = nl ? (size_t)(nl - p) : (size_t)(end - p);
        while (llen > 0u && p[llen - 1u] == '\r') llen--;
        if (llen > 0u) {
            char line[1024];
            size_t cp = llen < sizeof(line) - 1u ? llen : sizeof(line) - 1u;
            memcpy(line, p, cp);
            line[cp] = '\0';
            if (strncasecmp(line, "Content-Disposition:", 20u) == 0) {
                (void)p4_parse_cd_param(line + 20u, "name", c->part_name, sizeof(c->part_name));
                (void)p4_parse_cd_param(line + 20u, "filename", c->part_filename, sizeof(c->part_filename));
            } else if (strncasecmp(line, "Content-Type:", 13u) == 0) {
                const char *v = line + 13u;
                while (*v == ' ' || *v == '\t') v++;
                /* Strip optional ; parameters */
                const char *semi = strchr(v, ';');
                size_t vl = semi ? (size_t)(semi - v) : strlen(v);
                while (vl > 0u && (v[vl - 1u] == ' ' || v[vl - 1u] == '\t')) vl--;
                if (vl > 0u && vl < sizeof(c->part_ctype)) {
                    memcpy(c->part_ctype, v, vl);
                    c->part_ctype[vl] = '\0';
                }
            }
        }
        if (!nl) break;
        p = nl + 1;
    }

    if (!c->part_name[0]) {
        fup_set_err(c, 400, "multipart part missing Content-Disposition name");
        return -1;
    }
    if (strcmp(c->part_name, "file") == 0) {
        if (c->seen_file_part) {
            fup_set_err(c, 400, "multiple 'file' parts in multipart upload are not allowed");
            return -1;
        }
        c->seen_file_part = true;
        if (c->part_filename[0]) {
            snprintf(c->filename, sizeof(c->filename), "%s", c->part_filename);
        }
        if (c->part_ctype[0]) {
            snprintf(c->content_type, sizeof(c->content_type), "%s", c->part_ctype);
        }
        if (c->is_multipart && !c->purpose_set) {
            /* 'file' arrived before 'purpose': spool in O(1) RAM to an unlinked temp fd
             * so trailing multipart fields (purpose, sha256) are honored before commit. */
            if (fup_open_spool_fd(c) != 0) {
                return -1;
            }
        } else {
            if (fup_begin_artifact_upload(c, TRIPI_UPLOAD_FRAMING_CHUNKED, 0u) != 0) {
                return -1;
            }
            tripi_sha256_init(&c->stream_sha_ctx);
            c->stream_sha_active = true;
        }
        c->mp_state = MP_STATE_FILE_BODY;
    } else if (strcmp(c->part_name, "purpose") == 0 ||
               strcmp(c->part_name, "sha256") == 0 ||
               strcmp(c->part_name, "expected_sha256") == 0) {
        c->field_len = 0u;
        c->mp_state  = MP_STATE_FIELD_VAL;
    } else {
        c->mp_state  = MP_STATE_SKIP_PART;
    }
    return 0;
}

/* Process buffered multipart bytes incrementally (strictly O(1) memory). */
static int fup_mp_step(FilesUploadStreamCtx *c) {
    for (;;) {
        if (c->failed) return -1;
        if (c->mp_state == MP_STATE_EPILOGUE) {
            c->buf_len = 0u;
            return 0;
        }
        if (c->mp_state == MP_STATE_PREAMBLE) {
            const uint8_t *hit = p4_memmem(c->buf, c->buf_len,
                                           (const uint8_t *)c->delim, c->delim_len);
            if (!hit) {
                /* Retain at most delim_len bytes for cross-chunk match */
                if (c->buf_len > c->delim_len) {
                    fup_buf_consume(c, c->buf_len - c->delim_len);
                }
                return 0;
            }
            size_t off = (size_t)(hit - c->buf) + c->delim_len;
            if (off + 2u > c->buf_len) return 0; /* need \r\n or -- */
            if (c->buf[off] == '-' && c->buf[off + 1u] == '-') {
                c->seen_closing_delim = true;
                c->mp_state = MP_STATE_EPILOGUE;
                c->buf_len = 0u;
                return 0;
            }
            if (c->buf[off] != '\r' || c->buf[off + 1u] != '\n') {
                fup_set_err(c, 400, "malformed multipart boundary delimiter");
                return -1;
            }
            fup_buf_consume(c, off + 2u);
            c->mp_state = MP_STATE_PART_HDRS;
            continue;
        }
        if (c->mp_state == MP_STATE_PART_HDRS) {
            static const uint8_t kCrlf2[4] = { '\r', '\n', '\r', '\n' };
            const uint8_t *end_hdr = p4_memmem(c->buf, c->buf_len, kCrlf2, 4u);
            if (!end_hdr) {
                if (c->buf_len > 8192u) {
                    fup_set_err(c, 400, "multipart part headers exceed 8 KiB limit");
                    return -1;
                }
                return 0;
            }
            size_t hlen = (size_t)(end_hdr - c->buf);
            if (fup_parse_part_headers(c, (const char *)c->buf, hlen) != 0) return -1;
            fup_buf_consume(c, hlen + 4u);
            continue;
        }
        /* MP_STATE_FIELD_VAL, MP_STATE_FILE_BODY, or MP_STATE_SKIP_PART:
         * look for "\r\n--<boundary>" */
        const uint8_t *hit = p4_memmem(c->buf, c->buf_len,
                                       (const uint8_t *)c->crlf_delim, c->crlf_delim_len);
        if (hit) {
            size_t body_n = (size_t)(hit - c->buf);
            size_t after  = body_n + c->crlf_delim_len;
            if (after + 2u > c->buf_len) return 0; /* wait for -- or \r\n */

            if (c->mp_state == MP_STATE_FILE_BODY) {
                if (fup_write_payload_bytes(c, c->buf, body_n) != 0) return -1;
            } else if (c->mp_state == MP_STATE_FIELD_VAL) {
                if (c->field_len + body_n >= sizeof(c->field_val)) {
                    fup_set_err(c, 400, "multipart form field exceeds maximum length");
                    return -1;
                }
                if (body_n > 0u) {
                    memcpy(c->field_val + c->field_len, c->buf, body_n);
                    c->field_len += body_n;
                }
                fup_finish_field(c);
                if (c->failed) return -1;
            }

            bool is_close = (c->buf[after] == '-' && c->buf[after + 1u] == '-');
            if (!is_close && (c->buf[after] != '\r' || c->buf[after + 1u] != '\n')) {
                fup_set_err(c, 400, "malformed multipart boundary terminator");
                return -1;
            }
            fup_buf_consume(c, after + 2u);
            if (is_close) {
                c->seen_closing_delim = true;
                c->mp_state = MP_STATE_EPILOGUE;
                c->buf_len = 0u;
                return 0;
            }
            c->mp_state = MP_STATE_PART_HDRS;
            continue;
        }

        /* No boundary found yet: flush safe prefix leaving (crlf_delim_len + 2) tail bytes */
        size_t keep = c->crlf_delim_len + 2u;
        if (c->buf_len <= keep) return 0;
        size_t safe = c->buf_len - keep;
        if (c->mp_state == MP_STATE_FILE_BODY) {
            if (fup_write_payload_bytes(c, c->buf, safe) != 0) return -1;
        } else if (c->mp_state == MP_STATE_FIELD_VAL) {
            if (c->field_len + safe >= sizeof(c->field_val)) {
                fup_set_err(c, 400, "multipart form field exceeds maximum length");
                return -1;
            }
            memcpy(c->field_val + c->field_len, c->buf, safe);
            c->field_len += safe;
        }
        fup_buf_consume(c, safe);
        return 0;
    }
}

static void fup_ctx_destroy(FilesUploadStreamCtx *c) {
    if (!c) return;
    if (c->spool_fd >= 0) {
        (void)close(c->spool_fd);
        c->spool_fd = -1;
    }
    if (c->upload) {
        if (!c->upload_finished) {
            tripi_artifact_upload_abort(c->upload);
        }
        tripi_artifact_upload_destroy(c->upload);
        c->upload = NULL;
    }
    free(c->buf);
    free(c);
}

static int files_stream_on_begin(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                 void *route_ctx, void **out_stream_ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)route_ctx;
    if (out_stream_ctx) *out_stream_ctx = NULL;
    if (!p4 || !p4->artifacts) {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "file artifacts store is disabled (pass --artifacts-dir to enable /v1/files)");
        return -1;
    }

    FilesUploadStreamCtx *c = (FilesUploadStreamCtx *)calloc(1u, sizeof(FilesUploadStreamCtx));
    if (!c) {
        (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "out of memory");
        return -1;
    }
    c->spool_fd = -1;
    c->p4 = p4;
    if (!p4_get_effective_principal(p4, conn, &c->principal)) {
        fup_ctx_destroy(c);
        (void)tripi_http_conn_send_openai_error(conn, 401, "Unauthorized", "authentication required");
        return -1;
    }

    /* Optional query parameters (work for both raw uploads and multipart fallback) */
    char qval[256];
    if (p4_query_get_param(req->query, "purpose", qval, sizeof(qval)) && qval[0]) {
        TriPiArtifactPurpose p = tripi_artifact_parse_purpose(qval);
        if (p == TRIPI_ARTIFACT_PURPOSE_NONE) {
            fup_ctx_destroy(c);
            (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "purpose",
                                                          "unsupported file purpose");
            return -1;
        }
        c->purpose     = p;
        c->purpose_set = true;
    }
    if (p4_query_get_param(req->query, "filename", qval, sizeof(qval)) && qval[0]) {
        snprintf(c->filename, sizeof(c->filename), "%.*s",
                 (int)(sizeof(c->filename) - 1u), qval);
    }
    if (p4_query_get_param(req->query, "sha256", qval, sizeof(qval)) && qval[0]) {
        snprintf(c->expected_sha256, sizeof(c->expected_sha256), "%.*s",
                 (int)(sizeof(c->expected_sha256) - 1u), qval);
    }

    char boundary[132];
    if (req->has_content_type && p4_parse_multipart_boundary(req->content_type, boundary, sizeof(boundary))) {
        c->is_multipart   = true;
        c->mp_state       = MP_STATE_PREAMBLE;
        c->delim_len      = (size_t)snprintf(c->delim, sizeof(c->delim), "--%s", boundary);
        c->crlf_delim_len = (size_t)snprintf(c->crlf_delim, sizeof(c->crlf_delim), "\r\n--%s", boundary);
    } else {
        c->is_multipart = false;
        if (req->has_content_type && req->content_type[0]) {
            const char *semi = strchr(req->content_type, ';');
            size_t cl = semi ? (size_t)(semi - req->content_type) : strlen(req->content_type);
            while (cl > 0u && (req->content_type[cl - 1u] == ' ' || req->content_type[cl - 1u] == '\t')) cl--;
            if (cl > 0u && cl < sizeof(c->content_type)) {
                memcpy(c->content_type, req->content_type, cl);
                c->content_type[cl] = '\0';
            }
        }
        if (!c->purpose_set) {
            if (strcasecmp(c->content_type, "application/jsonl") == 0 ||
                (c->filename[0] && strstr(c->filename, ".jsonl") != NULL)) {
                c->purpose     = TRIPI_ARTIFACT_PURPOSE_BATCH;
                c->purpose_set = true;
            }
        }
        TriPiUploadFraming fr = req->transfer_encoding_chunked
                              ? TRIPI_UPLOAD_FRAMING_CHUNKED
                              : TRIPI_UPLOAD_FRAMING_FIXED;
        uint64_t decl = req->has_content_length ? (uint64_t)req->content_length : 0u;
        if (fup_begin_artifact_upload(c, fr, decl) != 0) {
            int st = c->err_http;
            char emsg[256];
            snprintf(emsg, sizeof(emsg), "%s", c->err_msg);
            fup_ctx_destroy(c);
            (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st), emsg);
            return -1;
        }
    }

    if (out_stream_ctx) *out_stream_ctx = c;
    return 0;
}

static int files_stream_on_chunk(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                 const uint8_t *data, size_t len,
                                 void *route_ctx, void *stream_ctx) {
    (void)conn; (void)req; (void)route_ctx;
    FilesUploadStreamCtx *c = (FilesUploadStreamCtx *)stream_ctx;
    if (!c || c->failed) return -1;
    if (len == 0u) return 0;

    if (!c->is_multipart) {
        return fup_write_payload_bytes(c, data, len);
    }

    /* Feed multipart parser in bounded <= 16 KiB slices to guarantee O(1) memory */
    size_t off = 0u;
    while (off < len) {
        size_t step = len - off;
        if (step > 16384u) step = 16384u;
        if (fup_buf_append(c, data + off, step, 32768u) != 0) {
            fup_set_err(c, 400, "multipart framing buffer exceeded");
            return -1;
        }
        if (fup_mp_step(c) != 0) return -1;
        off += step;
    }
    return 0;
}

static int fup_flush_spool_to_upload(FilesUploadStreamCtx *c) {
    if (!c || !c->using_spool || c->spool_fd < 0) return -1;
    c->using_spool = false;
    if (fup_begin_artifact_upload(c, TRIPI_UPLOAD_FRAMING_FIXED, c->spool_bytes) != 0) {
        return -1;
    }
    if (lseek(c->spool_fd, 0, SEEK_SET) != 0) {
        fup_set_err(c, 500, "failed rewinding temporary multipart spool file");
        return -1;
    }
    uint8_t chunk[16384];
    uint64_t total_fed = 0u;
    while (total_fed < c->spool_bytes) {
        size_t want = sizeof(chunk);
        uint64_t rem = c->spool_bytes - total_fed;
        if (rem < (uint64_t)want) want = (size_t)rem;
        ssize_t r = read(c->spool_fd, chunk, want);
        if (r < 0) {
            if (errno == EINTR) continue;
            fup_set_err(c, 500, "failed reading temporary multipart spool file");
            return -1;
        }
        if (r == 0) {
            fup_set_err(c, 500, "unexpected EOF reading temporary multipart spool file");
            return -1;
        }
        if (fup_write_payload_bytes(c, chunk, (size_t)r) != 0) {
            return -1;
        }
        total_fed += (uint64_t)r;
    }
    (void)close(c->spool_fd);
    c->spool_fd = -1;
    return 0;
}

static void files_stream_on_finish(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                   size_t total_body_bytes,
                                   void *route_ctx, void *stream_ctx) {
    (void)req; (void)total_body_bytes;
    TriPiServerP4State *p4 = (TriPiServerP4State *)route_ctx;
    FilesUploadStreamCtx *c = (FilesUploadStreamCtx *)stream_ctx;
    if (!c) return;

    if (c->is_multipart && !c->failed) {
        (void)fup_mp_step(c);
        if (!c->failed && (!c->seen_file_part || !c->seen_closing_delim)) {
            fup_set_err(c, 400, "incomplete multipart/form-data upload (missing 'file' part or closing boundary)");
        }
        if (!c->failed && c->using_spool) {
            (void)fup_flush_spool_to_upload(c);
        }
        if (!c->failed && !c->upload_started) {
            fup_set_err(c, 400, "incomplete multipart/form-data upload (missing 'file' part or closing boundary)");
        }
    }

    /* Verify trailing sha256 field on direct-streaming multipart uploads BEFORE commit */
    if (!c->failed && c->sha256_after_upload && c->stream_sha_active) {
        uint8_t exp_dig[TRIPI_SHA256_BYTES];
        char exp_hex[TRIPI_SHA256_HEX];
        if (tripi_upload_parse_digest(c->expected_sha256, strlen(c->expected_sha256),
                                      exp_dig, exp_hex) != TRIPI_UPLOAD_OK) {
            fup_set_err(c, 400, "invalid expected sha256 digest");
        } else {
            uint8_t act_dig[TRIPI_SHA256_BYTES];
            tripi_sha256_final(&c->stream_sha_ctx, act_dig);
            c->stream_sha_active = false;
            volatile uint8_t diff = 0u;
            for (size_t i = 0u; i < TRIPI_SHA256_BYTES; i++) {
                diff |= (uint8_t)(act_dig[i] ^ exp_dig[i]);
            }
            if (diff != 0u) {
                fup_set_err(c, 400, "uploaded file sha256 digest mismatch");
            }
        }
    }

    if (!c->failed && c->is_chunked_framing && c->upload_started && c->upload) {
        (void)fup_feed_chunked_wire(c, (const uint8_t *)"0\r\n\r\n", 5u);
    }

    if (c->failed) {
        int st = c->err_http;
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st), c->err_msg);
        if (p4 && p4->ops.note_req_result) p4->ops.note_req_result(p4->host_ctx, false);
        fup_ctx_destroy(c);
        return;
    }

    TriPiArtifactInfo info;
    char cerr[256] = {0};
    TriPiArtError aerr = tripi_artifact_upload_commit(c->upload, &info, cerr, sizeof(cerr));
    c->upload_finished = true;
    fup_ctx_destroy(c);

    if (aerr != TRIPI_ART_OK) {
        int st = tripi_artifact_error_http_status(aerr);
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                cerr[0] ? cerr : tripi_artifact_error_str(aerr));
        if (p4 && p4->ops.note_req_result) p4->ops.note_req_result(p4->host_ctx, false);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    (void)tripi_artifact_format_file_json(&info, &jb);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
    tripi_jb_free(&jb);
    if (p4 && p4->ops.note_req_result) p4->ops.note_req_result(p4->host_ctx, true);
}

static void files_stream_on_abort(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                  TriPiHttpStreamAbortReason reason,
                                  void *route_ctx, void *stream_ctx) {
    (void)req;
    TriPiServerP4State *p4 = (TriPiServerP4State *)route_ctx;
    FilesUploadStreamCtx *c = (FilesUploadStreamCtx *)stream_ctx;
    if (!c) return;

    if (c->failed && !conn->headers_sent) {
        int st = c->err_http;
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st), c->err_msg);
    } else if (reason == TRIPI_HTTP_STREAM_ABORT_SINK_ERROR && !conn->headers_sent) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "streaming file upload aborted");
    }
    if (p4 && p4->ops.note_req_result) p4->ops.note_req_result(p4->host_ctx, false);
    fup_ctx_destroy(c);
}

static const TriPiHttpStreamSink k_files_upload_stream_sink = {
    .on_begin        = files_stream_on_begin,
    .on_chunk        = files_stream_on_chunk,
    .on_finish       = files_stream_on_finish,
    .on_abort        = files_stream_on_abort,
    .max_chunks      = 0u,
    .max_wire_bytes  = 0u,
    .body_timeout_ms = 300000,
};

/* ============================================================================
 * 4.1 (D4) GET /v1/files, GET /v1/files/{id}, GET /v1/files/{id}/content,
 *          DELETE /v1/files/{id}
 * ============================================================================ */

static void route_files_list(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    if (!p4 || !p4->artifacts) {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "file artifacts store is disabled (pass --artifacts-dir to enable /v1/files)");
        return;
    }
    TriPiAuthPrincipal princ;
    if (!p4_get_effective_principal(p4, conn, &princ)) {
        (void)tripi_http_conn_send_openai_error(conn, 401, "Unauthorized", "authentication required");
        return;
    }

    TriPiArtifactPurpose pfilter = TRIPI_ARTIFACT_PURPOSE_NONE;
    char qval[128];
    if (p4_query_get_param(req->query, "purpose", qval, sizeof(qval)) && qval[0]) {
        pfilter = tripi_artifact_parse_purpose(qval);
        if (pfilter == TRIPI_ARTIFACT_PURPOSE_NONE) {
            (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "purpose",
                                                          "unsupported purpose filter");
            return;
        }
    }
    char after_id[TRIPI_ART_ID_MAX_LEN + 1u] = {0};
    (void)p4_query_get_param(req->query, "after", after_id, sizeof(after_id));
    size_t limit = 100u;
    if (p4_query_get_param(req->query, "limit", qval, sizeof(qval)) && qval[0]) {
        char *ep = NULL;
        unsigned long v = strtoul(qval, &ep, 10);
        if (!ep || *ep != '\0' || v == 0ul || v > 1000ul) {
            (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "limit",
                                                          "limit must be an integer in [1, 1000]");
            return;
        }
        limit = (size_t)v;
    }

    TriPiArtifactInfo *items = (TriPiArtifactInfo *)calloc(limit, sizeof(TriPiArtifactInfo));
    if (!items) {
        (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "out of memory");
        return;
    }
    size_t count = 0u;
    bool has_more = false;
    char err[256] = {0};
    TriPiArtError rc = tripi_artifact_list(p4->artifacts, &princ, pfilter,
                                           after_id[0] ? after_id : NULL, limit,
                                           items, limit, &count, &has_more, err, sizeof(err));
    if (rc != TRIPI_ART_OK) {
        free(items);
        int st = tripi_artifact_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                err[0] ? err : tripi_artifact_error_str(rc));
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u + count * 256u);
    (void)tripi_artifact_format_file_list_json(items, count, has_more, &jb);
    free(items);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
    tripi_jb_free(&jb);
}

static void route_files_get_or_content(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    if (!p4 || !p4->artifacts) {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "file artifacts store is disabled (pass --artifacts-dir to enable /v1/files)");
        return;
    }
    TriPiAuthPrincipal princ;
    if (!p4_get_effective_principal(p4, conn, &princ)) {
        (void)tripi_http_conn_send_openai_error(conn, 401, "Unauthorized", "authentication required");
        return;
    }

    const char *rest = req->path + strlen("/v1/files/");
    if (!rest[0]) {
        (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "missing file id");
        return;
    }

    char file_id[TRIPI_ART_ID_MAX_LEN + 1u];
    bool want_content = false;
    const char *slash = strchr(rest, '/');
    if (slash) {
        if (strcmp(slash, "/content") != 0) {
            (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "unknown /v1/files sub-resource");
            return;
        }
        size_t idlen = (size_t)(slash - rest);
        if (idlen == 0u || idlen >= sizeof(file_id)) {
            (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid file id");
            return;
        }
        memcpy(file_id, rest, idlen);
        file_id[idlen] = '\0';
        want_content = true;
    } else {
        if (strlen(rest) >= sizeof(file_id)) {
            (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid file id");
            return;
        }
        snprintf(file_id, sizeof(file_id), "%s", rest);
    }

    if (!tripi_artifact_id_valid(file_id, NULL)) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "malformed artifact id");
        return;
    }

    char err[256] = {0};
    if (!want_content) {
        TriPiArtifactInfo info;
        TriPiArtError rc = tripi_artifact_get(p4->artifacts, &princ, file_id, &info, err, sizeof(err));
        if (rc != TRIPI_ART_OK) {
            int st = tripi_artifact_error_http_status(rc);
            (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                    err[0] ? err : tripi_artifact_error_str(rc));
            return;
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512u);
        (void)tripi_artifact_format_file_json(&info, &jb);
        (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
        tripi_jb_free(&jb);
        return;
    }

    /* Streaming / verified download for GET /v1/files/{id}/content */
    TriPiArtifactReader *reader = NULL;
    TriPiArtError rc = tripi_artifact_open_download(p4->artifacts, &princ, file_id, &reader, err, sizeof(err));
    if (rc != TRIPI_ART_OK || !reader) {
        int st = tripi_artifact_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                err[0] ? err : tripi_artifact_error_str(rc));
        return;
    }
    TriPiArtifactInfo info;
    tripi_artifact_reader_info(reader, &info);

    const char *ctype = info.content_type[0] ? info.content_type : "application/octet-stream";
    char extra[512];
    snprintf(extra, sizeof(extra),
             "X-Content-Type-Options: nosniff\r\n"
             "Cache-Control: private, no-store\r\n"
             "Content-Disposition: attachment; filename=\"%s\"\r\n"
             "X-TriPi-SHA256: %s\r\n",
             info.filename[0] ? info.filename : "artifact.bin",
             info.sha256_hex);

    if (info.size_bytes <= 16ULL * 1024ULL * 1024ULL) {
        /* Read & verify SHA-256 BEFORE emitting 200 OK headers */
        uint8_t *buf = (uint8_t *)malloc((size_t)info.size_bytes + 1u);
        if (!buf) {
            tripi_artifact_reader_close(reader);
            (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "out of memory");
            return;
        }
        size_t got = 0u;
        TriPiArtError rerr = TRIPI_ART_OK;
        for (;;) {
            ssize_t n = tripi_artifact_reader_read(reader, buf + got,
                                                   (size_t)info.size_bytes - got + (got == info.size_bytes ? 1u : 0u),
                                                   &rerr, err, sizeof(err));
            if (n < 0) {
                free(buf);
                tripi_artifact_reader_close(reader);
                int st = tripi_artifact_error_http_status(rerr);
                (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                        err[0] ? err : tripi_artifact_error_str(rerr));
                return;
            }
            if (n == 0) break;
            got += (size_t)n;
            if (got > (size_t)info.size_bytes) {
                free(buf);
                tripi_artifact_reader_close(reader);
                (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error",
                                                        "artifact size exceeded recorded metadata");
                return;
            }
        }
        tripi_artifact_reader_close(reader);
        (void)tripi_http_conn_send_text_ex(conn, 200, "OK", ctype, extra, (const char *)buf, got);
        free(buf);
        return;
    }

    /* Large file (> 16 MiB): stream incrementally in 64 KiB chunks with O(1) memory */
    char hdr_extra[640];
    snprintf(hdr_extra, sizeof(hdr_extra), "Content-Length: %" PRIu64 "\r\n%s",
             info.size_bytes, extra);
    if (tripi_http_conn_begin_stream(conn, 200, "OK", ctype, hdr_extra, NULL, 0u, NULL) != TRIPI_HTTP_SEND_OK) {
        tripi_artifact_reader_close(reader);
        return;
    }
    uint8_t chunk[65536];
    TriPiArtError rerr = TRIPI_ART_OK;
    for (;;) {
        ssize_t n = tripi_artifact_reader_read(reader, chunk, sizeof(chunk), &rerr, err, sizeof(err));
        if (n <= 0) break;
        if (tripi_http_conn_write_all(conn, chunk, (size_t)n) != TRIPI_HTTP_SEND_OK) break;
    }
    tripi_artifact_reader_close(reader);
}

static void route_files_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    if (!p4 || !p4->artifacts) {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "file artifacts store is disabled (pass --artifacts-dir to enable /v1/files)");
        return;
    }
    TriPiAuthPrincipal princ;
    if (!p4_get_effective_principal(p4, conn, &princ)) {
        (void)tripi_http_conn_send_openai_error(conn, 401, "Unauthorized", "authentication required");
        return;
    }

    const char *file_id = req->path + strlen("/v1/files/");
    if (!file_id[0] || strchr(file_id, '/') != NULL || !tripi_artifact_id_valid(file_id, NULL)) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "malformed artifact id");
        return;
    }

    char err[256] = {0};
    TriPiArtError rc = tripi_artifact_delete(p4->artifacts, &princ, file_id, err, sizeof(err));
    if (rc != TRIPI_ART_OK) {
        int st = tripi_artifact_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                err[0] ? err : tripi_artifact_error_str(rc));
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 160u);
    (void)tripi_artifact_format_delete_json(file_id, true, &jb);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
    tripi_jb_free(&jb);
}

/* ============================================================================
 * 4.1 (D4) Durable /v1/batches Routes + Real Scheduler Background Runner
 * ============================================================================ */

static TriPiServerOpKind p4_op_for_batch_endpoint(const char *ep) {
    if (!ep) return TRIPI_SRV_OP_CHAT;
    if (strcmp(ep, "/v1/embeddings") == 0) return TRIPI_SRV_OP_EMBED;
    if (strcmp(ep, "/v1/completions") == 0) return TRIPI_SRV_OP_COMPLETION;
    return TRIPI_SRV_OP_CHAT;
}

static bool p4_is_valid_sha256_hex(const char *s) {
    if (!s) return false;
    for (size_t i = 0u; i < 64u; i++) {
        if (!isxdigit((unsigned char)s[i])) return false;
    }
    return s[64] == '\0';
}

static int p4_resolve_model_binding(TriPiServerP4State *p4,
                                    const char *req_model_opt,
                                    const char *endpoint,
                                    TriPiBatchModelBinding *out_bind,
                                    int *out_http_status,
                                    char *err_buf, size_t err_cap) {
    memset(out_bind, 0, sizeof(*out_bind));
    if (out_http_status) *out_http_status = 500;
    if (!p4 || !p4->models) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "model manager not initialized");
        return -1;
    }

    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    if (tripi_server_models_resolve_and_acquire(
            p4->models, req_model_opt, p4_op_for_batch_endpoint(endpoint), false,
            &mlease, &mhttp, err_buf, err_cap) != TRIPI_SRV_MODELS_OK) {
        if (out_http_status) *out_http_status = mhttp;
        return -1;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt) {
        (void)tripi_server_models_release_lease(p4->models, &mlease);
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "acquired runtime missing");
        return -1;
    }

    snprintf(out_bind->model_id, sizeof(out_bind->model_id), "%.*s",
             (int)(sizeof(out_bind->model_id) - 1u), rt->model_id);
    out_bind->model_generation = mlease.generation;
    if (p4_is_valid_sha256_hex(rt->digest)) {
        for (size_t i = 0u; i < 64u; i++) {
            out_bind->weights_digest[i] = (char)tolower((unsigned char)rt->digest[i]);
        }
        out_bind->weights_digest[64] = '\0';
    } else {
        tripi_sha256_bytes_hex(rt->model_id, strlen(rt->model_id), out_bind->weights_digest);
    }
    (void)tripi_server_models_release_lease(p4->models, &mlease);
    if (out_http_status) *out_http_status = 200;
    return 0;
}

/* Peek the first JSONL line's body.model when /v1/batches omits top-level model. */
static void p4_peek_jsonl_model(TriPiServerP4State *p4,
                                const TriPiAuthPrincipal *princ,
                                const char *input_file_id,
                                char *out_model, size_t out_cap) {
    if (out_model && out_cap > 0u) out_model[0] = '\0';
    if (!p4 || !p4->artifacts || !input_file_id || !out_model || out_cap < 2u) return;
    TriPiArtifactReader *rd = NULL;
    if (tripi_artifact_open_download(p4->artifacts, princ, input_file_id, &rd, NULL, 0u) != TRIPI_ART_OK || !rd) {
        return;
    }
    char peek[4096];
    TriPiArtError rerr = TRIPI_ART_OK;
    ssize_t n = tripi_artifact_reader_read(rd, peek, sizeof(peek) - 1u, &rerr, NULL, 0u);
    tripi_artifact_reader_close(rd);
    if (n <= 0) return;
    peek[n] = '\0';
    char *nl = strchr(peek, '\n');
    size_t llen = nl ? (size_t)(nl - peek) : (size_t)n;
    while (llen > 0u && peek[llen - 1u] == '\r') llen--;
    TriPiJson *jline = tripi_json_parse_ex(peek, llen, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
    if (jline && jline->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *jb = tripi_json_get(jline, "body");
        if (jb && jb->type == TRIPI_JSON_OBJECT) {
            const char *m = tripi_json_get_str(jb, "model", NULL);
            if (m && m[0]) {
                snprintf(out_model, out_cap, "%.*s", (int)(out_cap - 1u), m);
            }
        }
    }
    tripi_json_free(jline);
}

static TriPiBatchExecOutcome p4_batch_exec_trampoline(const TriPiBatchExecTicket *ticket,
                                                      TriPiBatchItemExecResult *out_res,
                                                      void *exec_ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)exec_ctx;
    if (!p4 || !p4->ops.exec_batch_item) {
        if (out_res) {
            out_res->outcome     = TRIPI_BATCH_EXEC_FATAL_ERR;
            out_res->http_status = 500;
            snprintf(out_res->error_code, sizeof(out_res->error_code), "internal_error");
            snprintf(out_res->error_message, sizeof(out_res->error_message), "batch executor not bound");
        }
        return TRIPI_BATCH_EXEC_FATAL_ERR;
    }
    /* Check shutdown cancellation cleanly between items */
    pthread_mutex_lock(&p4->batch_mu);
    bool stopping = p4->batch_stop;
    pthread_mutex_unlock(&p4->batch_mu);
    if (stopping || (p4->lifecycle && tripi_lifecycle_shutdown_signaled(p4->lifecycle))) {
        if (out_res) {
            out_res->outcome     = TRIPI_BATCH_EXEC_CANCELLED;
            out_res->http_status = 499;
            snprintf(out_res->error_code, sizeof(out_res->error_code), "cancelled");
            snprintf(out_res->error_message, sizeof(out_res->error_message), "server shutting down");
        }
        return TRIPI_BATCH_EXEC_CANCELLED;
    }
    return (TriPiBatchExecOutcome)p4->ops.exec_batch_item(p4->host_ctx, ticket, out_res);
}

static void p4_run_batch_to_completion(TriPiServerP4State *p4,
                                       const char *batch_id,
                                       const char *model_id,
                                       const char *endpoint) {
    if (!p4 || !p4->artifacts || !batch_id || !batch_id[0]) return;
    for (;;) {
        pthread_mutex_lock(&p4->batch_mu);
        bool stopping = p4->batch_stop;
        pthread_mutex_unlock(&p4->batch_mu);
        if (stopping) break;

        TriPiBatchModelBinding cur_bind;
        int mhttp = 500;
        char merr[256] = {0};
        if (p4_resolve_model_binding(p4, model_id[0] ? model_id : NULL, endpoint,
                                     &cur_bind, &mhttp, merr, sizeof(merr)) != 0) {
            /* Model unavailable/unloaded -> pass mismatched binding so batch fails closed cleanly */
            memset(&cur_bind, 0, sizeof(cur_bind));
            snprintf(cur_bind.model_id, sizeof(cur_bind.model_id), "%s", model_id ? model_id : "");
            cur_bind.model_generation = UINT64_MAX;
            memset(cur_bind.weights_digest, '0', 64u);
            cur_bind.weights_digest[64] = '\0';
        }

        TriPiBatchInfo binfo;
        memset(&binfo, 0, sizeof(binfo));
        char serr[256] = {0};
        TriPiArtError rc = tripi_batch_step(p4->artifacts, batch_id, &cur_bind, 1u,
                                            p4_batch_exec_trampoline, p4, &binfo, serr, sizeof(serr));
        if (rc != TRIPI_ART_OK) break;
        if (binfo.status == TRIPI_BATCH_STATUS_COMPLETED ||
            binfo.status == TRIPI_BATCH_STATUS_FAILED ||
            binfo.status == TRIPI_BATCH_STATUS_CANCELLED ||
            binfo.status == TRIPI_BATCH_STATUS_EXPIRED) {
            break;
        }
    }
}

static void *p4_batch_thread_main(void *arg) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)arg;
    for (;;) {
        char batch_id[TRIPI_ART_ID_MAX_LEN + 1u];
        char model_id[TRIPI_ART_MODEL_ID_MAX + 1u];
        char endpoint[TRIPI_ART_ENDPOINT_MAX + 1u];

        pthread_mutex_lock(&p4->batch_mu);
        while (!p4->batch_stop && p4->batch_q_count == 0u) {
            pthread_cond_wait(&p4->batch_cv, &p4->batch_mu);
        }
        if (p4->batch_stop) {
            pthread_mutex_unlock(&p4->batch_mu);
            break;
        }
        snprintf(batch_id, sizeof(batch_id), "%s", p4->batch_queue[p4->batch_q_head]);
        snprintf(model_id, sizeof(model_id), "%s", p4->batch_models[p4->batch_q_head]);
        snprintf(endpoint, sizeof(endpoint), "%s", p4->batch_endpoints[p4->batch_q_head]);
        p4->batch_q_head = (p4->batch_q_head + 1u) % TRIPI_P4_BATCH_QUEUE_CAP;
        p4->batch_q_count--;
        pthread_mutex_unlock(&p4->batch_mu);

        p4_run_batch_to_completion(p4, batch_id, model_id, endpoint);
    }
    return NULL;
}

static void route_batches_create(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    if (!p4 || !p4->artifacts) {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "batch artifacts store is disabled (pass --artifacts-dir to enable /v1/batches)");
        return;
    }
    TriPiAuthPrincipal princ;
    if (!p4_get_effective_principal(p4, conn, &princ)) {
        (void)tripi_http_conn_send_openai_error(conn, 401, "Unauthorized", "authentication required");
        return;
    }
    if (!req->body || req->body_len == 0u || memchr(req->body, '\0', req->body_len) != NULL) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid or empty JSON request body");
        return;
    }

    char perr[256] = {0};
    TriPiJson *j = tripi_strict_cfg_parse(req->body, req->body_len, 64u * 1024u, perr, sizeof(perr));
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request",
                                                perr[0] ? perr : "invalid JSON body");
        return;
    }

    const char *input_file_id = tripi_json_get_str(j, "input_file_id", NULL);
    const char *endpoint      = tripi_json_get_str(j, "endpoint", NULL);
    const char *window        = tripi_json_get_str(j, "completion_window", "24h");
    const char *req_model     = tripi_json_get_str(j, "model", NULL);
    const char *idemp_key     = tripi_json_get_str(j, "idempotency_key", NULL);
    int64_t     max_retries   = tripi_json_get_i64(j, "max_retries", 0);

    if (!input_file_id || !input_file_id[0]) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "input_file_id",
                                                      "missing required 'input_file_id'");
        return;
    }
    if (!endpoint || !tripi_batch_endpoint_allowed(endpoint)) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "endpoint",
                                                      "unsupported or missing batch 'endpoint'");
        return;
    }

    /* S3: Acquire per-tenant submission quota BEFORE batch creation */
    TriPiAuthQuotaLease qlease;
    tripi_auth_quota_lease_init(&qlease);
    if (p4->auth) {
        TriPiAuthQuotaResult qres;
        memset(&qres, 0, sizeof(qres));
        if (tripi_auth_quota_acquire_for_route(p4->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &princ, 1ULL, &qlease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            tripi_json_free(j);
            int qst = (qres.http_status >= 400) ? qres.http_status : 429;
            char extra[64];
            extra[0] = '\0';
            if (qst == 429 || qres.retry_after_s > 0) {
                int retry_s = (qres.retry_after_s > 0) ? qres.retry_after_s : 1;
                snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", retry_s);
            }
            (void)p4_send_openai_error_ex(conn, qst, tripi_p4_http_status_text(qst),
                                          extra[0] ? extra : NULL,
                                          qres.message[0] ? qres.message : "tenant quota exceeded");
            return;
        }
    }

    /* S8: Fail fast before tripi_batch_create() if batch queue is stopped or full */
    if (p4->batch_mu_inited) {
        pthread_mutex_lock(&p4->batch_mu);
        bool queue_avail = (!p4->batch_stop && p4->batch_q_count < TRIPI_P4_BATCH_QUEUE_CAP);
        bool stopping    = p4->batch_stop;
        pthread_mutex_unlock(&p4->batch_mu);
        if (!queue_avail) {
            if (tripi_auth_quota_lease_is_active(&qlease)) {
                (void)tripi_auth_quota_release(&qlease);
            }
            tripi_json_free(j);
            (void)p4_send_openai_error_ex(conn, 503, "Service Unavailable",
                                          "Retry-After: 5\r\n",
                                          stopping ? "batch runner is shutting down; retry later"
                                                   : "batch queue is full; retry later");
            return;
        }
    }

    char peeked_model[TRIPI_ART_MODEL_ID_MAX + 1u] = {0};
    if (!req_model || !req_model[0]) {
        p4_peek_jsonl_model(p4, &princ, input_file_id, peeked_model, sizeof(peeked_model));
        if (peeked_model[0]) req_model = peeked_model;
    }

    TriPiBatchModelBinding binding;
    int mhttp = 500;
    char merr[256] = {0};
    if (p4_resolve_model_binding(p4, req_model, endpoint, &binding, &mhttp, merr, sizeof(merr)) != 0) {
        if (tripi_auth_quota_lease_is_active(&qlease)) {
            (void)tripi_auth_quota_release(&qlease);
        }
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error_param(conn, mhttp, tripi_p4_http_status_text(mhttp), "model",
                                                      merr[0] ? merr : "failed to resolve target batch model");
        return;
    }

    TriPiBatchCreateReq breq;
    memset(&breq, 0, sizeof(breq));
    breq.principal         = &princ;
    breq.input_file_id     = input_file_id;
    breq.endpoint          = endpoint;
    breq.completion_window = window;
    breq.model_binding     = binding;
    breq.idempotency_key   = (idemp_key && idemp_key[0]) ? idemp_key : NULL;
    breq.max_retries       = (max_retries > 0 && max_retries <= (int64_t)TRIPI_ART_HARD_MAX_RETRIES)
                           ? (uint32_t)max_retries : 0u;

    TriPiBatchInfo info;
    bool replayed = false;
    char berr[256] = {0};
    TriPiArtError rc = tripi_batch_create(p4->artifacts, &breq, &info, &replayed, berr, sizeof(berr));
    tripi_json_free(j);
    if (rc != TRIPI_ART_OK) {
        if (tripi_auth_quota_lease_is_active(&qlease)) {
            (void)tripi_auth_quota_release(&qlease);
        }
        int st = tripi_artifact_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                berr[0] ? berr : tripi_artifact_error_str(rc));
        return;
    }

    /* Enqueue for real scheduler execution if newly created & non-terminal;
     * if concurrently saturated/stopped, cancel/rollback so batch is never stranded! */
    if (!replayed && info.status != TRIPI_BATCH_STATUS_COMPLETED &&
        info.status != TRIPI_BATCH_STATUS_FAILED &&
        info.status != TRIPI_BATCH_STATUS_CANCELLED) {
        bool enqueued = false;
        bool stopping = false;
        pthread_mutex_lock(&p4->batch_mu);
        if (!p4->batch_stop && p4->batch_q_count < TRIPI_P4_BATCH_QUEUE_CAP) {
            snprintf(p4->batch_queue[p4->batch_q_tail], sizeof(p4->batch_queue[0]), "%s", info.batch_id);
            snprintf(p4->batch_models[p4->batch_q_tail], sizeof(p4->batch_models[0]), "%s", info.model_binding.model_id);
            snprintf(p4->batch_endpoints[p4->batch_q_tail], sizeof(p4->batch_endpoints[0]), "%s", info.endpoint);
            p4->batch_q_tail = (p4->batch_q_tail + 1u) % TRIPI_P4_BATCH_QUEUE_CAP;
            p4->batch_q_count++;
            pthread_cond_signal(&p4->batch_cv);
            enqueued = true;
        } else {
            stopping = p4->batch_stop;
        }
        pthread_mutex_unlock(&p4->batch_mu);

        if (!enqueued) {
            TriPiBatchInfo cancel_info;
            memset(&cancel_info, 0, sizeof(cancel_info));
            char cerr[256] = {0};
            (void)tripi_batch_cancel(p4->artifacts, &princ, info.batch_id, &cancel_info,
                                     cerr, sizeof(cerr));
            if (tripi_auth_quota_lease_is_active(&qlease)) {
                (void)tripi_auth_quota_release(&qlease);
            }
            (void)p4_send_openai_error_ex(conn, 503, "Service Unavailable",
                                          "Retry-After: 5\r\n",
                                          stopping ? "batch runner is shutting down; retry later"
                                                   : "batch queue is full; retry later");
            return;
        }
    }

    if (tripi_auth_quota_lease_is_active(&qlease)) {
        (void)tripi_auth_quota_release(&qlease);
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    (void)tripi_batch_format_json(&info, &jb);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
    tripi_jb_free(&jb);
}

static void route_batches_list(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    if (!p4 || !p4->artifacts) {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "batch artifacts store is disabled (pass --artifacts-dir to enable /v1/batches)");
        return;
    }
    TriPiAuthPrincipal princ;
    if (!p4_get_effective_principal(p4, conn, &princ)) {
        (void)tripi_http_conn_send_openai_error(conn, 401, "Unauthorized", "authentication required");
        return;
    }

    char after_id[TRIPI_ART_ID_MAX_LEN + 1u] = {0};
    (void)p4_query_get_param(req->query, "after", after_id, sizeof(after_id));
    size_t limit = 20u;
    char qval[64];
    if (p4_query_get_param(req->query, "limit", qval, sizeof(qval)) && qval[0]) {
        char *ep = NULL;
        unsigned long v = strtoul(qval, &ep, 10);
        if (!ep || *ep != '\0' || v == 0ul || v > 100ul) {
            (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "limit",
                                                          "limit must be an integer in [1, 100]");
            return;
        }
        limit = (size_t)v;
    }

    TriPiBatchInfo *items = (TriPiBatchInfo *)calloc(limit, sizeof(TriPiBatchInfo));
    if (!items) {
        (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "out of memory");
        return;
    }
    size_t count = 0u;
    bool has_more = false;
    char err[256] = {0};
    TriPiArtError rc = tripi_batch_list(p4->artifacts, &princ,
                                        after_id[0] ? after_id : NULL, limit,
                                        items, limit, &count, &has_more, err, sizeof(err));
    if (rc != TRIPI_ART_OK) {
        free(items);
        int st = tripi_artifact_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                err[0] ? err : tripi_artifact_error_str(rc));
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u + count * 384u);
    (void)tripi_batch_format_list_json(items, count, has_more, &jb);
    free(items);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
    tripi_jb_free(&jb);
}

static void route_batches_get(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    if (!p4 || !p4->artifacts) {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "batch artifacts store is disabled (pass --artifacts-dir to enable /v1/batches)");
        return;
    }
    TriPiAuthPrincipal princ;
    if (!p4_get_effective_principal(p4, conn, &princ)) {
        (void)tripi_http_conn_send_openai_error(conn, 401, "Unauthorized", "authentication required");
        return;
    }

    const char *batch_id = req->path + strlen("/v1/batches/");
    if (!batch_id[0] || strchr(batch_id, '/') != NULL || !tripi_batch_id_valid(batch_id)) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "malformed batch id");
        return;
    }

    TriPiBatchInfo info;
    char err[256] = {0};
    TriPiArtError rc = tripi_batch_get(p4->artifacts, &princ, batch_id, &info, err, sizeof(err));
    if (rc != TRIPI_ART_OK) {
        int st = tripi_artifact_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                err[0] ? err : tripi_artifact_error_str(rc));
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    (void)tripi_batch_format_json(&info, &jb);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
    tripi_jb_free(&jb);
}

static void route_batches_cancel(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    if (!p4 || !p4->artifacts) {
        (void)tripi_http_conn_send_openai_error(
            conn, 503, "Service Unavailable",
            "batch artifacts store is disabled (pass --artifacts-dir to enable /v1/batches)");
        return;
    }
    TriPiAuthPrincipal princ;
    if (!p4_get_effective_principal(p4, conn, &princ)) {
        (void)tripi_http_conn_send_openai_error(conn, 401, "Unauthorized", "authentication required");
        return;
    }

    const char *rest = req->path + strlen("/v1/batches/");
    const char *slash = strchr(rest, '/');
    if (!slash || strcmp(slash, "/cancel") != 0) {
        (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "unknown /v1/batches action");
        return;
    }
    char batch_id[TRIPI_ART_ID_MAX_LEN + 1u];
    size_t blen = (size_t)(slash - rest);
    if (blen == 0u || blen >= sizeof(batch_id)) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "malformed batch id");
        return;
    }
    memcpy(batch_id, rest, blen);
    batch_id[blen] = '\0';
    if (!tripi_batch_id_valid(batch_id)) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "malformed batch id");
        return;
    }

    TriPiBatchInfo info;
    char err[256] = {0};
    TriPiArtError rc = tripi_batch_cancel(p4->artifacts, &princ, batch_id, &info, err, sizeof(err));
    if (rc != TRIPI_ART_OK) {
        int st = tripi_artifact_error_http_status(rc);
        (void)tripi_http_conn_send_openai_error(conn, st, tripi_p4_http_status_text(st),
                                                err[0] ? err : tripi_artifact_error_str(rc));
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    (void)tripi_batch_format_json(&info, &jb);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf ? jb.buf : "{}", jb.buf ? jb.len : 2u);
    tripi_jb_free(&jb);
}

/* ============================================================================
 * 4.3 Opt-In Static WebUI Serving (GET /, /app.js, /style.css)
 * ============================================================================ */

static const char k_webui_security_headers[] =
    "Content-Security-Policy: default-src 'self'; connect-src 'self'; frame-ancestors 'none'\r\n"
    "X-Frame-Options: DENY\r\n"
    "X-Content-Type-Options: nosniff\r\n"
    "Referrer-Policy: no-referrer\r\n"
    "Cache-Control: no-store\r\n";

static void serve_webui_asset(TriPiServerP4State *p4,
                              TriPiHttpConn *conn,
                              const char *filename,
                              const char *content_type) {
    if (!p4 || !p4->enable_webui) {
        (void)tripi_http_conn_send_openai_error(
            conn, 404, "Not Found",
            "WebUI is disabled (pass --webui to enable)");
        return;
    }

    char fpath[1280];
    int n = snprintf(fpath, sizeof(fpath), "%s/%s", p4->webui_dir, filename);
    if (n <= 0 || (size_t)n >= sizeof(fpath)) {
        (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "invalid webui asset path");
        return;
    }

    int fd = open(fpath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "webui asset not found");
        return;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 0 || sb.st_size > 1024 * 1024) {
        close(fd);
        (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "invalid webui asset");
        return;
    }
    size_t sz = (size_t)sb.st_size;
    char *buf = (char *)malloc(sz + 1u);
    if (!buf) {
        close(fd);
        (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "out of memory");
        return;
    }
    size_t got = 0u;
    while (got < sz) {
        ssize_t r = read(fd, buf + got, sz - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "failed reading webui asset");
            return;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);
    buf[got] = '\0';

    (void)tripi_http_conn_send_text_ex(conn, 200, "OK", content_type,
                                       k_webui_security_headers, buf, got);
    free(buf);
}

static void route_webui_index(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    serve_webui_asset((TriPiServerP4State *)ctx, conn, "index.html", "text/html; charset=utf-8");
}

static void route_webui_js(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    serve_webui_asset((TriPiServerP4State *)ctx, conn, "app.js", "application/javascript; charset=utf-8");
}

static void route_webui_css(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    (void)req;
    serve_webui_asset((TriPiServerP4State *)ctx, conn, "style.css", "text/css; charset=utf-8");
}

/* ============================================================================
 * Lifecycle, Artifact Helpers & Route Registration
 * ============================================================================ */

int tripi_server_p4_files_init(TriPiServerP4State *p4,
                               const char *artifacts_dir,
                               uint64_t max_file_bytes,
                               uint64_t global_quota_bytes,
                               bool cross_tenant_404,
                               bool enable_webui,
                               const char *webui_dir,
                               char *err_buf, size_t err_cap) {
    if (!p4) return -1;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    p4->enable_webui = enable_webui;
    if (enable_webui) {
        if (webui_dir && webui_dir[0]) {
            snprintf(p4->webui_dir, sizeof(p4->webui_dir), "%.*s",
                     (int)(sizeof(p4->webui_dir) - 1u), webui_dir);
        } else {
            struct stat st;
            if (stat("webui/index.html", &st) == 0 && S_ISREG(st.st_mode)) {
                snprintf(p4->webui_dir, sizeof(p4->webui_dir), "webui");
            } else {
#ifdef TRIPI_INSTALL_DATADIR
                snprintf(p4->webui_dir, sizeof(p4->webui_dir), "%s/webui", TRIPI_INSTALL_DATADIR);
#else
                snprintf(p4->webui_dir, sizeof(p4->webui_dir), "webui");
#endif
            }
        }
    }

    if (!artifacts_dir || !artifacts_dir[0]) {
        return 0; /* Opt-in OFF cleanly */
    }

    if (strlen(artifacts_dir) >= sizeof(p4->artifacts_dir)) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "artifacts_dir exceeds max path length");
        return -1;
    }
    snprintf(p4->artifacts_dir, sizeof(p4->artifacts_dir), "%s", artifacts_dir);

    TriPiArtifactStoreConfig acfg;
    tripi_artifact_store_config_default(&acfg, p4->artifacts_dir);
    if (p4->ollama_hub_dir[0]) {
        acfg.model_blobs_dir = p4->ollama_hub_dir;
    }
    if (max_file_bytes > 0u)     acfg.max_file_bytes     = max_file_bytes;
    if (global_quota_bytes > 0u) acfg.global_quota_bytes = global_quota_bytes;
    acfg.cross_tenant_returns_404 = cross_tenant_404;
    acfg.allow_unscoped_local     = true;
    p4->artifacts_max_file_bytes  = acfg.max_file_bytes;

    TriPiArtError aerr = TRIPI_ART_OK;
    p4->artifacts = tripi_artifact_store_open(&acfg, &aerr, err_buf, err_cap);
    if (!p4->artifacts) {
        if (err_buf && err_cap > 0u && !err_buf[0]) {
            snprintf(err_buf, err_cap, "failed to open artifacts store (%s)", tripi_artifact_error_str(aerr));
        }
        return -1;
    }

    pthread_mutex_init(&p4->batch_mu, NULL);
    pthread_cond_init(&p4->batch_cv, NULL);
    p4->batch_mu_inited = true;
    p4->batch_stop      = false;
    p4->batch_q_head    = 0u;
    p4->batch_q_tail    = 0u;
    p4->batch_q_count   = 0u;

    if (pthread_create(&p4->batch_thread, NULL, p4_batch_thread_main, p4) != 0) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "failed to start batch runner thread");
        tripi_server_p4_files_shutdown(p4);
        return -1;
    }
    p4->batch_thread_started = true;
    return 0;
}

void tripi_server_p4_files_stop_workers(TriPiServerP4State *p4) {
    if (!p4 || !p4->batch_mu_inited) return;
    pthread_mutex_lock(&p4->batch_mu);
    p4->batch_stop = true;
    pthread_cond_broadcast(&p4->batch_cv);
    pthread_mutex_unlock(&p4->batch_mu);
    if (p4->batch_thread_started) {
        (void)pthread_join(p4->batch_thread, NULL);
        p4->batch_thread_started = false;
    }
}

void tripi_server_p4_files_shutdown(TriPiServerP4State *p4) {
    if (!p4) return;
    tripi_server_p4_files_stop_workers(p4);
    if (p4->batch_mu_inited) {
        pthread_cond_destroy(&p4->batch_cv);
        pthread_mutex_destroy(&p4->batch_mu);
        p4->batch_mu_inited = false;
    }
    if (p4->artifacts) {
        tripi_artifact_store_close(p4->artifacts);
        p4->artifacts = NULL;
    }
}

int tripi_server_p4_register_files_and_webui_routes(TriPiHttpRouter *router,
                                                    TriPiServerP4State *p4) {
    if (!router || !p4) return -1;

    /* Streaming /v1/files upload cap: use tripi_upload ceiling + 1 MiB multipart framing headroom */
    size_t file_cap = (size_t)(p4->artifacts_max_file_bytes > 0u
                               ? p4->artifacts_max_file_bytes
                               : TRIPI_ART_DEFAULT_MAX_FILE_BYTES);
    if (file_cap <= SIZE_MAX - (1024u * 1024u)) file_cap += 1024u * 1024u;

    /* 4.1 (H7 + D4): /v1/files & /v1/batches */
    if (tripi_http_router_add_stream(router, "POST",   "/v1/files",    false, TRIPI_HTTP_ROUTE_INFERENCE, file_cap, &k_files_upload_stream_sink, p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "GET",    "/v1/files",    false, TRIPI_HTTP_ROUTE_INFERENCE,           route_files_list,            p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "GET",    "/v1/files/",   true,  TRIPI_HTTP_ROUTE_INFERENCE,           route_files_get_or_content,  p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "DELETE", "/v1/files/",   true,  TRIPI_HTTP_ROUTE_INFERENCE,           route_files_delete,          p4) != 0) return -1;

    if (tripi_http_router_add_conn  (router, "POST",   "/v1/batches",  false, TRIPI_HTTP_ROUTE_INFERENCE,           route_batches_create,        p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "GET",    "/v1/batches",  false, TRIPI_HTTP_ROUTE_INFERENCE,           route_batches_list,          p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "GET",    "/v1/batches/", true,  TRIPI_HTTP_ROUTE_INFERENCE,           route_batches_get,           p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "POST",   "/v1/batches/", true,  TRIPI_HTTP_ROUTE_INFERENCE,           route_batches_cancel,        p4) != 0) return -1;

    /* 4.3: Static WebUI (opt-in --webui, default OFF -> 404) */
    if (tripi_http_router_add_conn  (router, "GET",    "/",            false, TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL, route_webui_index, p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "GET",    "/app.js",      false, TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL, route_webui_js,    p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "GET",    "/style.css",   false, TRIPI_HTTP_ROUTE_PUBLIC | TRIPI_HTTP_ROUTE_CONTROL, route_webui_css,   p4) != 0) return -1;

    return 0;
}

int tripi_server_p4_read_artifact_bytes(TriPiServerP4State *p4,
                                        const TriPiAuthPrincipal *principal,
                                        const char *file_id,
                                        size_t max_bytes,
                                        uint8_t **out_bytes,
                                        size_t *out_len,
                                        TriPiArtifactInfo *out_info,
                                        int *out_http_status,
                                        char *err_buf, size_t err_cap) {
    if (out_bytes) *out_bytes = NULL;
    if (out_len) *out_len = 0u;
    if (out_http_status) *out_http_status = 503;
    if (!p4 || !p4->artifacts) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "file_id references require --artifacts-dir");
        }
        return -1;
    }
    TriPiArtError rc = tripi_artifact_read_all(p4->artifacts, principal, file_id, max_bytes,
                                               out_bytes, out_len, out_info, err_buf, err_cap);
    if (rc != TRIPI_ART_OK) {
        if (out_http_status) *out_http_status = tripi_artifact_error_http_status(rc);
        return -1;
    }
    if (out_http_status) *out_http_status = 200;
    return 0;
}

int tripi_server_p4_publish_image_url(TriPiServerP4State *p4,
                                      const TriPiAuthPrincipal *principal,
                                      const uint8_t *png_bytes,
                                      size_t png_len,
                                      int32_t width,
                                      int32_t height,
                                      TriPiArtifactInfo *out_info,
                                      int *out_http_status,
                                      char *err_buf, size_t err_cap) {
    if (out_http_status) *out_http_status = 503;
    if (!p4 || !p4->artifacts) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "response_format='url' requires --artifacts-dir");
        }
        return -1;
    }
    TriPiArtError rc = tripi_artifact_publish_image(p4->artifacts, principal,
                                                    png_bytes, png_len, "image/png",
                                                    width, height, 0.0,
                                                    out_info, err_buf, err_cap);
    if (rc != TRIPI_ART_OK) {
        if (out_http_status) *out_http_status = tripi_artifact_error_http_status(rc);
        return -1;
    }
    if (out_http_status) *out_http_status = 200;
    return 0;
}
