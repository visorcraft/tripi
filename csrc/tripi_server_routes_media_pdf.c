/*
 * tripi_server_routes_media_pdf.c - Phase 4.3 (D6 + D7) Opt-In Guarded Remote
 *                                   Media Fetch & Bounded PDF Extraction Hooks
 *                                   for /v1/chat/completions, /v1/responses,
 *                                   /v1/messages, /v1beta/models/{m}:{a}, and R2
 *                                   Scoped Recall Ingest.
 *
 * Strictly server-side: NEVER exported through libtripi_engine.map.
 * Zero abort() or exit() calls anywhere in this module.
 */
#define _GNU_SOURCE

#include "tripi_server_routes_int.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_png.h"

/* S7 amplification caps: bound total media/PDF parts & rewritten JSON output size */
#define TRIPI_P4_MAX_MEDIA_PDF_PARTS      32u
#define TRIPI_P4_MAX_REWRITTEN_JSON_BYTES (16u * 1024u * 1024u)

static int p4_check_rewritten_size(const TriPiJsonBuf *jb,
                                   int *out_http_status,
                                   char *err_buf, size_t err_cap) {
    if (!jb || !jb->buf) {
        if (out_http_status) *out_http_status = 500;
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "out of memory rewriting media/PDF request payload");
        }
        return -1;
    }
    if (jb->len > TRIPI_P4_MAX_REWRITTEN_JSON_BYTES) {
        if (out_http_status) *out_http_status = 413;
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "rewritten media/PDF request payload exceeds %u byte limit",
                     (unsigned)TRIPI_P4_MAX_REWRITTEN_JSON_BYTES);
        }
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Lifecycle: Guarded Media Fetcher (D6) & Bounded PDF Config (D7)
 * ============================================================================ */

int tripi_server_p4_media_pdf_init(TriPiServerP4State *p4,
                                   bool allow_remote_media,
                                   const char *const *allowed_origins,
                                   size_t n_allowed_origins,
                                   const TriPiMediaFetchConfig *media_cfg_override,
                                   bool enable_pdf,
                                   const TriPiPdfConfig *pdf_cfg_opt,
                                   char *err_buf, size_t err_cap) {
    if (!p4) return -1;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    /* D6: Always construct TriPiMediaFetcher (default enabled=false fails closed!) */
    TriPiMediaFetchConfig mcfg;
    if (media_cfg_override) {
        mcfg = *media_cfg_override;
    } else {
        tripi_media_fetch_config_default(&mcfg);
        mcfg.enabled = allow_remote_media;
        for (size_t i = 0u; i < n_allowed_origins && i < TRIPI_MFETCH_MAX_ORIGINS; i++) {
            if (allowed_origins[i] && allowed_origins[i][0]) {
                mcfg.allowed_origins[mcfg.n_allowed_origins++] = allowed_origins[i];
            }
        }
    }
    if (mcfg.enabled && !mcfg.hooks.transport_fn && !mcfg.hooks.tls_ops.connect_verified) {
        (void)tripi_media_fetch_default_tls_ops(&mcfg.hooks.tls_ops);
    }

    TriPiMediaFetchError merr = TRIPI_MFETCH_OK;
    p4->media_fetcher = tripi_media_fetcher_create(&mcfg, &merr, err_buf, err_cap);
    if (!p4->media_fetcher) {
        if (err_buf && err_cap > 0u && !err_buf[0]) {
            snprintf(err_buf, err_cap, "media fetch config invalid (%s)",
                     tripi_media_fetch_error_str(merr));
        }
        return -1;
    }
    p4->allow_remote_media = tripi_media_fetcher_is_enabled(p4->media_fetcher);

    /* D7: Bounded PDF config (default enabled=false fails closed!) */
    if (pdf_cfg_opt && pdf_cfg_opt->max_file_bytes > 0u) {
        p4->pdf_cfg = *pdf_cfg_opt;
    } else {
        tripi_pdf_config_default(&p4->pdf_cfg);
    }
    p4->pdf_cfg.enabled = enable_pdf || (pdf_cfg_opt && pdf_cfg_opt->enabled);

    TriPiPdfError perr = tripi_pdf_config_validate(&p4->pdf_cfg, err_buf, err_cap);
    if (perr != TRIPI_PDF_OK) {
        tripi_media_fetcher_destroy(p4->media_fetcher);
        p4->media_fetcher = NULL;
        return -1;
    }
    return 0;
}

void tripi_server_p4_media_pdf_shutdown(TriPiServerP4State *p4) {
    if (!p4) return;
    if (p4->media_fetcher) {
        tripi_media_fetcher_destroy(p4->media_fetcher);
        p4->media_fetcher = NULL;
    }
    p4->allow_remote_media = false;
    p4->pdf_cfg.enabled    = false;
}

/* ============================================================================
 * Shared Helpers: Guarded Remote Image Fetch -> Base64 & Bounded PDF -> Text
 * ============================================================================ */

static int p4_fetch_remote_image_b64(TriPiServerP4State *p4,
                                     const char *url,
                                     char **out_b64,
                                     size_t *out_b64_len,
                                     char out_mime[TRIPI_MFETCH_MIME_MAX],
                                     int *out_http_status,
                                     char *err_buf, size_t err_cap) {
    *out_b64     = NULL;
    *out_b64_len = 0u;
    out_mime[0]  = '\0';
    *out_http_status = 400;

    if (!p4 || !p4->media_fetcher || !url || !url[0]) {
        *out_http_status = 403;
        snprintf(err_buf, err_cap, "remote media fetch is disabled");
        return -1;
    }

    TriPiMediaRefKind rkind = tripi_media_fetch_classify_ref(url);
    if (rkind == TRIPI_MEDIA_REF_LOCAL_PATH) {
        char canon[512] = {0};
        TriPiMediaFetchError lerr = tripi_media_fetch_guard_local_path(
            p4->media_fetcher, url, TRIPI_MEDIA_CLIENT_NETWORK_HTTP,
            canon, sizeof(canon), err_buf, err_cap);
        *out_http_status = tripi_media_fetch_error_http_status(lerr);
        if (!err_buf[0]) snprintf(err_buf, err_cap, "%s", tripi_media_fetch_error_str(lerr));
        return -1;
    }

    TriPiMediaFetchRequest freq;
    memset(&freq, 0, sizeof(freq));
    freq.url           = url;
    freq.client_source = TRIPI_MEDIA_CLIENT_NETWORK_HTTP;

    TriPiMediaFetchResult fres;
    memset(&fres, 0, sizeof(fres));
    TriPiMediaFetchError ferr = tripi_media_fetch(p4->media_fetcher, &freq, &fres, err_buf, err_cap);
    if (ferr != TRIPI_MFETCH_OK) {
        *out_http_status = tripi_media_fetch_error_http_status(ferr);
        if (!err_buf[0]) snprintf(err_buf, err_cap, "%s", tripi_media_fetch_error_str(ferr));
        tripi_media_fetch_result_free(&fres);
        return -1;
    }

    char *b64 = tripi_base64_encode(fres.bytes, fres.len, out_b64_len);
    if (!b64) {
        tripi_media_fetch_result_free(&fres);
        *out_http_status = 500;
        snprintf(err_buf, err_cap, "out of memory encoding fetched media");
        return -1;
    }
    snprintf(out_mime, TRIPI_MFETCH_MIME_MAX, "%s",
             fres.meta.mime[0] ? fres.meta.mime : "image/png");
    tripi_media_fetch_result_free(&fres);
    *out_b64 = b64;
    *out_http_status = 200;
    return 0;
}

/* Strip optional "data:application/pdf;base64," prefix before decoding PDF base64. */
static const char *p4_strip_pdf_data_uri(const char *s, size_t len, size_t *out_len) {
    if (len > 5u && strncasecmp(s, "data:", 5u) == 0) {
        const char *comma = (const char *)memchr(s, ',', len);
        if (comma) {
            size_t adv = (size_t)(comma - s) + 1u;
            *out_len = len - adv;
            return s + adv;
        }
    }
    *out_len = len;
    return s;
}

static int p4_extract_pdf_untrusted_text(TriPiServerP4State *p4,
                                         const TriPiAuthPrincipal *principal,
                                         const char *b64_opt, size_t b64_len,
                                         const char *file_id_opt,
                                         const char *label_opt,
                                         char **out_text, size_t *out_len,
                                         int *out_http_status,
                                         char *err_buf, size_t err_cap) {
    *out_text        = NULL;
    *out_len         = 0u;
    *out_http_status = 403;

    /* Fail closed immediately when --enable-pdf is OFF (before decoding/reading!) */
    if (!p4 || !p4->pdf_cfg.enabled) {
        TriPiPdfDocument dummy;
        memset(&dummy, 0, sizeof(dummy));
        TriPiPdfError derr = tripi_pdf_extract((const uint8_t *)"%PDF-1.4", 8u,
                                               p4 ? &p4->pdf_cfg : NULL, &dummy, err_buf, err_cap);
        *out_http_status = tripi_pdf_error_http_status(derr);
        if (!err_buf[0]) snprintf(err_buf, err_cap, "PDF extraction is disabled (pass --enable-pdf)");
        return -1;
    }

    uint8_t *pdf_bytes = NULL;
    size_t   pdf_len   = 0u;
    char eff_label[256];
    snprintf(eff_label, sizeof(eff_label), "%s", (label_opt && label_opt[0]) ? label_opt : "document.pdf");

    if (file_id_opt && file_id_opt[0]) {
        TriPiArtifactInfo ainfo;
        memset(&ainfo, 0, sizeof(ainfo));
        if (tripi_server_p4_read_artifact_bytes(
                p4, principal, file_id_opt, p4->pdf_cfg.max_file_bytes,
                &pdf_bytes, &pdf_len, &ainfo, out_http_status, err_buf, err_cap) != 0) {
            return -1;
        }
        if (ainfo.filename[0] && (!label_opt || !label_opt[0])) {
            snprintf(eff_label, sizeof(eff_label), "%.*s",
                     (int)(sizeof(eff_label) - 1u), ainfo.filename);
        }
    } else if (b64_opt && b64_len > 0u) {
        size_t raw_len = 0u;
        const char *raw_b64 = p4_strip_pdf_data_uri(b64_opt, b64_len, &raw_len);
        if (raw_len == 0u || tripi_base64_decode(raw_b64, raw_len, &pdf_bytes, &pdf_len) != 0) {
            *out_http_status = 400;
            snprintf(err_buf, err_cap, "invalid base64 PDF document payload");
            return -1;
        }
    } else {
        *out_http_status = 400;
        snprintf(err_buf, err_cap, "PDF document block requires base64 'data'/'file_data' or 'file_id'");
        return -1;
    }

    TriPiPdfDocument doc;
    memset(&doc, 0, sizeof(doc));
    TriPiPdfError perr = tripi_pdf_extract(pdf_bytes, pdf_len, &p4->pdf_cfg, &doc, err_buf, err_cap);
    free(pdf_bytes);
    if (perr != TRIPI_PDF_OK) {
        *out_http_status = tripi_pdf_error_http_status(perr);
        if (!err_buf[0]) snprintf(err_buf, err_cap, "%s", tripi_pdf_error_str(perr));
        return -1;
    }

    perr = tripi_pdf_format_untrusted_block(&doc, eff_label, 0u, out_text, out_len, err_buf, err_cap);
    tripi_pdf_document_free(&doc);
    if (perr != TRIPI_PDF_OK) {
        *out_http_status = tripi_pdf_error_http_status(perr);
        return -1;
    }
    *out_http_status = 200;
    return 0;
}

static bool p4_url_needs_guard(const char *url) {
    if (!url || !url[0]) return false;
    TriPiMediaRefKind k = tripi_media_fetch_classify_ref(url);
    return (k == TRIPI_MEDIA_REF_REMOTE_HTTP || k == TRIPI_MEDIA_REF_LOCAL_PATH);
}

/* ============================================================================
 * 1. OpenAI POST /v1/chat/completions Preprocessor (Remote image_url + PDF docs)
 * ============================================================================ */

static int p4_rewrite_openai_part(TriPiServerP4State *p4,
                                  const TriPiAuthPrincipal *princ,
                                  const TriPiJson *part,
                                  TriPiJsonBuf *jb,
                                  bool *io_changed,
                                  int *out_http,
                                  char *err, size_t err_cap) {
    if (!part || part->type != TRIPI_JSON_OBJECT) {
        tripi_jb_json(jb, part);
        return 0;
    }
    const char *ptype = tripi_json_get_str(part, "type", "");

    /* Guarded remote image_url */
    if (strcmp(ptype, "image_url") == 0) {
        const TriPiJson *ju = tripi_json_get(part, "image_url");
        const char *url = NULL;
        if (ju && ju->type == TRIPI_JSON_STRING) url = ju->v.str.s;
        else if (ju && ju->type == TRIPI_JSON_OBJECT) url = tripi_json_get_str(ju, "url", NULL);

        if (url && p4_url_needs_guard(url)) {
            char *b64 = NULL;
            size_t b64_len = 0u;
            char mime[TRIPI_MFETCH_MIME_MAX];
            if (p4_fetch_remote_image_b64(p4, url, &b64, &b64_len, mime, out_http, err, err_cap) != 0) {
                return -1;
            }
            *io_changed = true;
            tripi_jb_puts(jb, "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:");
            tripi_jb_puts(jb, mime);
            tripi_jb_puts(jb, ";base64,");
            tripi_jb_raw(jb, b64, b64_len);
            tripi_jb_puts(jb, "\"}}");
            free(b64);
            return 0;
        }
    }

    /* Bounded PDF document / file part */
    if (strcmp(ptype, "document") == 0 || strcmp(ptype, "file") == 0) {
        const char *b64_data = NULL;
        size_t b64_len = 0u;
        const char *file_id = NULL;
        const char *label = tripi_json_get_str(part, "filename", NULL);
        const TriPiJson *jsrc = tripi_json_get(part, "source");
        const TriPiJson *jfile = tripi_json_get(part, "file");
        if (jsrc && jsrc->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *jd = tripi_json_get(jsrc, "data");
            if (jd && jd->type == TRIPI_JSON_STRING) { b64_data = jd->v.str.s; b64_len = jd->v.str.len; }
            file_id = tripi_json_get_str(jsrc, "file_id", NULL);
        } else if (jfile && jfile->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *jd = tripi_json_get(jfile, "file_data");
            if (jd && jd->type == TRIPI_JSON_STRING) { b64_data = jd->v.str.s; b64_len = jd->v.str.len; }
            file_id = tripi_json_get_str(jfile, "file_id", NULL);
            if (!label) label = tripi_json_get_str(jfile, "filename", NULL);
        } else {
            const TriPiJson *jd = tripi_json_get(part, "file_data");
            if (!jd) jd = tripi_json_get(part, "data");
            if (jd && jd->type == TRIPI_JSON_STRING) { b64_data = jd->v.str.s; b64_len = jd->v.str.len; }
            file_id = tripi_json_get_str(part, "file_id", NULL);
        }

        char *framed = NULL;
        size_t framed_len = 0u;
        if (p4_extract_pdf_untrusted_text(p4, princ, b64_data, b64_len, file_id, label,
                                          &framed, &framed_len, out_http, err, err_cap) != 0) {
            return -1;
        }
        *io_changed = true;
        tripi_jb_puts(jb, "{\"type\":\"text\",\"text\":");
        tripi_jb_str(jb, framed, framed_len);
        tripi_jb_putc(jb, '}');
        free(framed);
        return 0;
    }

    tripi_jb_json(jb, part);
    return 0;
}

int tripi_server_p4_preprocess_openai_chat(TriPiServerP4State *p4,
                                           const TriPiAuthPrincipal *principal,
                                           const char *body, size_t body_len,
                                           char **out_body, size_t *out_len,
                                           int *out_http_status,
                                           char *err_buf, size_t err_cap) {
    *out_body        = NULL;
    *out_len         = 0u;
    *out_http_status = 200;
    if (!body || body_len == 0u) return 0;

    TriPiJson *root = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        return 0; /* Let main handler return exact standard 400 */
    }
    const TriPiJson *jmsgs = tripi_json_get(root, "messages");
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) {
        tripi_json_free(root);
        return 0;
    }

    /* Pre-scan: count total media/PDF parts BEFORE doing any fetches or PDF extraction */
    size_t media_pdf_parts = 0u;
    for (size_t i = 0u; i < jmsgs->v.arr.len; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (!jc || jc->type != TRIPI_JSON_ARRAY) continue;
        for (size_t k = 0u; k < jc->v.arr.len; k++) {
            const TriPiJson *p = jc->v.arr.items[k];
            if (!p || p->type != TRIPI_JSON_OBJECT) continue;
            const char *pt = tripi_json_get_str(p, "type", "");
            if (strcmp(pt, "image_url") == 0 || strcmp(pt, "document") == 0 || strcmp(pt, "file") == 0) {
                media_pdf_parts++;
                if (media_pdf_parts > TRIPI_P4_MAX_MEDIA_PDF_PARTS) {
                    *out_http_status = 400;
                    if (err_buf && err_cap > 0u) {
                        snprintf(err_buf, err_cap,
                                 "too many media/PDF parts in request (max %u)",
                                 (unsigned)TRIPI_P4_MAX_MEDIA_PDF_PARTS);
                    }
                    tripi_json_free(root);
                    return -1;
                }
            }
        }
    }
    if (media_pdf_parts == 0u) {
        tripi_json_free(root);
        return 0;
    }

    bool changed = false;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, body_len + 512u);
    tripi_jb_putc(&jb, '{');
    for (size_t i = 0u; i < root->v.obj.len; i++) {
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, root->v.obj.keys[i]);
        tripi_jb_putc(&jb, ':');
        if (strcmp(root->v.obj.keys[i], "messages") == 0) {
            tripi_jb_putc(&jb, '[');
            for (size_t mi = 0u; mi < jmsgs->v.arr.len; mi++) {
                if (mi > 0u) tripi_jb_putc(&jb, ',');
                const TriPiJson *m = jmsgs->v.arr.items[mi];
                const TriPiJson *jc = (m && m->type == TRIPI_JSON_OBJECT) ? tripi_json_get(m, "content") : NULL;
                if (!jc || jc->type != TRIPI_JSON_ARRAY) {
                    tripi_jb_json(&jb, m);
                    if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                        tripi_jb_free(&jb);
                        tripi_json_free(root);
                        return -1;
                    }
                    continue;
                }
                tripi_jb_putc(&jb, '{');
                for (size_t fi = 0u; fi < m->v.obj.len; fi++) {
                    if (fi > 0u) tripi_jb_putc(&jb, ',');
                    tripi_jb_cstr(&jb, m->v.obj.keys[fi]);
                    tripi_jb_putc(&jb, ':');
                    if (strcmp(m->v.obj.keys[fi], "content") == 0) {
                        tripi_jb_putc(&jb, '[');
                        for (size_t pi = 0u; pi < jc->v.arr.len; pi++) {
                            if (pi > 0u) tripi_jb_putc(&jb, ',');
                            if (p4_rewrite_openai_part(p4, principal, jc->v.arr.items[pi], &jb,
                                                       &changed, out_http_status, err_buf, err_cap) != 0) {
                                tripi_jb_free(&jb);
                                tripi_json_free(root);
                                return -1;
                            }
                            if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                                tripi_jb_free(&jb);
                                tripi_json_free(root);
                                return -1;
                            }
                        }
                        tripi_jb_putc(&jb, ']');
                    } else {
                        tripi_jb_json(&jb, m->v.obj.vals[fi]);
                    }
                }
                tripi_jb_putc(&jb, '}');
                if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                    tripi_jb_free(&jb);
                    tripi_json_free(root);
                    return -1;
                }
            }
            tripi_jb_putc(&jb, ']');
        } else {
            tripi_jb_json(&jb, root->v.obj.vals[i]);
        }
    }
    tripi_jb_putc(&jb, '}');
    tripi_json_free(root);

    if (!changed) {
        tripi_jb_free(&jb);
        return 0;
    }
    if (p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
        tripi_jb_free(&jb);
        return -1;
    }
    *out_body = jb.buf;
    *out_len  = jb.len;
    return 0;
}

/* ============================================================================
 * 2. OpenAI POST /v1/responses Preprocessor (input_image remote URL + input_file PDF)
 * ============================================================================ */

static int p4_rewrite_responses_part(TriPiServerP4State *p4,
                                     const TriPiAuthPrincipal *princ,
                                     const TriPiJson *part,
                                     TriPiJsonBuf *jb,
                                     bool *io_changed,
                                     int *out_http,
                                     char *err, size_t err_cap) {
    if (!part || part->type != TRIPI_JSON_OBJECT) {
        tripi_jb_json(jb, part);
        return 0;
    }
    const char *ptype = tripi_json_get_str(part, "type", "");

    if (strcmp(ptype, "input_image") == 0 || strcmp(ptype, "image_url") == 0) {
        const TriPiJson *ju = tripi_json_get(part, "image_url");
        const char *url = NULL;
        if (ju && ju->type == TRIPI_JSON_STRING) url = ju->v.str.s;
        else if (ju && ju->type == TRIPI_JSON_OBJECT) url = tripi_json_get_str(ju, "url", NULL);

        if (url && p4_url_needs_guard(url)) {
            char *b64 = NULL;
            size_t b64_len = 0u;
            char mime[TRIPI_MFETCH_MIME_MAX];
            if (p4_fetch_remote_image_b64(p4, url, &b64, &b64_len, mime, out_http, err, err_cap) != 0) {
                return -1;
            }
            *io_changed = true;
            tripi_jb_puts(jb, "{\"type\":\"input_image\",\"image_url\":\"data:");
            tripi_jb_puts(jb, mime);
            tripi_jb_puts(jb, ";base64,");
            tripi_jb_raw(jb, b64, b64_len);
            tripi_jb_puts(jb, "\"}");
            free(b64);
            return 0;
        }
    }

    if (strcmp(ptype, "input_file") == 0 || strcmp(ptype, "document") == 0) {
        const TriPiJson *jd = tripi_json_get(part, "file_data");
        if (!jd) jd = tripi_json_get(part, "data");
        const char *b64_data = (jd && jd->type == TRIPI_JSON_STRING) ? jd->v.str.s : NULL;
        size_t      b64_len  = (jd && jd->type == TRIPI_JSON_STRING) ? jd->v.str.len : 0u;
        const char *file_id  = tripi_json_get_str(part, "file_id", NULL);
        const char *label    = tripi_json_get_str(part, "filename", NULL);

        char *framed = NULL;
        size_t framed_len = 0u;
        if (p4_extract_pdf_untrusted_text(p4, princ, b64_data, b64_len, file_id, label,
                                          &framed, &framed_len, out_http, err, err_cap) != 0) {
            return -1;
        }
        *io_changed = true;
        tripi_jb_puts(jb, "{\"type\":\"input_text\",\"text\":");
        tripi_jb_str(jb, framed, framed_len);
        tripi_jb_putc(jb, '}');
        free(framed);
        return 0;
    }

    tripi_jb_json(jb, part);
    return 0;
}

int tripi_server_p4_preprocess_responses(TriPiServerP4State *p4,
                                         const TriPiAuthPrincipal *principal,
                                         const char *body, size_t body_len,
                                         char **out_body, size_t *out_len,
                                         int *out_http_status,
                                         char *err_buf, size_t err_cap) {
    *out_body        = NULL;
    *out_len         = 0u;
    *out_http_status = 200;
    if (!body || body_len == 0u) return 0;

    TriPiJson *root = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        return 0;
    }
    const TriPiJson *jinp = tripi_json_get(root, "input");
    if (!jinp || jinp->type != TRIPI_JSON_ARRAY) {
        tripi_json_free(root);
        return 0;
    }

    /* Pre-scan: count total media/PDF parts BEFORE doing any fetches or PDF extraction */
    size_t media_pdf_parts = 0u;
    for (size_t ii = 0u; ii < jinp->v.arr.len; ii++) {
        const TriPiJson *item = jinp->v.arr.items[ii];
        if (!item || item->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *jc = tripi_json_get(item, "content");
        if (!jc || jc->type != TRIPI_JSON_ARRAY) continue;
        for (size_t pi = 0u; pi < jc->v.arr.len; pi++) {
            const TriPiJson *p = jc->v.arr.items[pi];
            if (!p || p->type != TRIPI_JSON_OBJECT) continue;
            const char *pt = tripi_json_get_str(p, "type", "");
            if (strcmp(pt, "input_image") == 0 || strcmp(pt, "image_url") == 0 ||
                strcmp(pt, "input_file") == 0 || strcmp(pt, "document") == 0) {
                media_pdf_parts++;
                if (media_pdf_parts > TRIPI_P4_MAX_MEDIA_PDF_PARTS) {
                    *out_http_status = 400;
                    if (err_buf && err_cap > 0u) {
                        snprintf(err_buf, err_cap,
                                 "too many media/PDF parts in request (max %u)",
                                 (unsigned)TRIPI_P4_MAX_MEDIA_PDF_PARTS);
                    }
                    tripi_json_free(root);
                    return -1;
                }
            }
        }
    }
    if (media_pdf_parts == 0u) {
        tripi_json_free(root);
        return 0;
    }

    bool changed = false;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, body_len + 512u);
    tripi_jb_putc(&jb, '{');
    for (size_t i = 0u; i < root->v.obj.len; i++) {
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, root->v.obj.keys[i]);
        tripi_jb_putc(&jb, ':');
        if (strcmp(root->v.obj.keys[i], "input") == 0) {
            tripi_jb_putc(&jb, '[');
            for (size_t ii = 0u; ii < jinp->v.arr.len; ii++) {
                if (ii > 0u) tripi_jb_putc(&jb, ',');
                const TriPiJson *item = jinp->v.arr.items[ii];
                const TriPiJson *jc = (item && item->type == TRIPI_JSON_OBJECT)
                                    ? tripi_json_get(item, "content") : NULL;
                if (!jc || jc->type != TRIPI_JSON_ARRAY) {
                    tripi_jb_json(&jb, item);
                    if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                        tripi_jb_free(&jb);
                        tripi_json_free(root);
                        return -1;
                    }
                    continue;
                }
                tripi_jb_putc(&jb, '{');
                for (size_t fi = 0u; fi < item->v.obj.len; fi++) {
                    if (fi > 0u) tripi_jb_putc(&jb, ',');
                    tripi_jb_cstr(&jb, item->v.obj.keys[fi]);
                    tripi_jb_putc(&jb, ':');
                    if (strcmp(item->v.obj.keys[fi], "content") == 0) {
                        tripi_jb_putc(&jb, '[');
                        for (size_t pi = 0u; pi < jc->v.arr.len; pi++) {
                            if (pi > 0u) tripi_jb_putc(&jb, ',');
                            if (p4_rewrite_responses_part(p4, principal, jc->v.arr.items[pi], &jb,
                                                          &changed, out_http_status, err_buf, err_cap) != 0) {
                                tripi_jb_free(&jb);
                                tripi_json_free(root);
                                return -1;
                            }
                            if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                                tripi_jb_free(&jb);
                                tripi_json_free(root);
                                return -1;
                            }
                        }
                        tripi_jb_putc(&jb, ']');
                    } else {
                        tripi_jb_json(&jb, item->v.obj.vals[fi]);
                    }
                }
                tripi_jb_putc(&jb, '}');
                if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                    tripi_jb_free(&jb);
                    tripi_json_free(root);
                    return -1;
                }
            }
            tripi_jb_putc(&jb, ']');
        } else {
            tripi_jb_json(&jb, root->v.obj.vals[i]);
        }
    }
    tripi_jb_putc(&jb, '}');
    tripi_json_free(root);

    if (!changed) {
        tripi_jb_free(&jb);
        return 0;
    }
    if (p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
        tripi_jb_free(&jb);
        return -1;
    }
    *out_body = jb.buf;
    *out_len  = jb.len;
    return 0;
}

/* ============================================================================
 * 3. Anthropic POST /v1/messages Preprocessor (source.type="url" + document PDF)
 * ============================================================================ */

static int p4_rewrite_anthropic_block(TriPiServerP4State *p4,
                                      const TriPiAuthPrincipal *princ,
                                      const TriPiJson *blk,
                                      TriPiJsonBuf *jb,
                                      bool *io_changed,
                                      int *out_http,
                                      char *err, size_t err_cap) {
    if (!blk || blk->type != TRIPI_JSON_OBJECT) {
        tripi_jb_json(jb, blk);
        return 0;
    }
    const char *btype = tripi_json_get_str(blk, "type", "");

    if (strcmp(btype, "image") == 0) {
        const TriPiJson *jsrc = tripi_json_get(blk, "source");
        if (jsrc && jsrc->type == TRIPI_JSON_OBJECT) {
            const char *stype = tripi_json_get_str(jsrc, "type", "");
            if (strcmp(stype, "url") == 0) {
                const char *url = tripi_json_get_str(jsrc, "url", NULL);
                if (!url || !url[0]) {
                    *out_http = 400;
                    snprintf(err, err_cap, "Anthropic image source.type='url' requires 'url'");
                    return -1;
                }
                char *b64 = NULL;
                size_t b64_len = 0u;
                char mime[TRIPI_MFETCH_MIME_MAX];
                if (p4_fetch_remote_image_b64(p4, url, &b64, &b64_len, mime, out_http, err, err_cap) != 0) {
                    return -1;
                }
                *io_changed = true;
                tripi_jb_puts(jb, "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":");
                tripi_jb_cstr(jb, mime);
                tripi_jb_puts(jb, ",\"data\":\"");
                tripi_jb_raw(jb, b64, b64_len);
                tripi_jb_puts(jb, "\"}}");
                free(b64);
                return 0;
            }
        }
    }

    if (strcmp(btype, "document") == 0) {
        const TriPiJson *jsrc = tripi_json_get(blk, "source");
        const char *b64_data = NULL;
        size_t      b64_len  = 0u;
        const char *file_id  = NULL;
        const char *label    = tripi_json_get_str(blk, "title", NULL);
        if (jsrc && jsrc->type == TRIPI_JSON_OBJECT) {
            const char *stype = tripi_json_get_str(jsrc, "type", "");
            const char *mtype = tripi_json_get_str(jsrc, "media_type", "application/pdf");
            if (strcmp(stype, "base64") == 0 && strcmp(mtype, "application/pdf") == 0) {
                const TriPiJson *jd = tripi_json_get(jsrc, "data");
                if (jd && jd->type == TRIPI_JSON_STRING) {
                    b64_data = jd->v.str.s;
                    b64_len  = jd->v.str.len;
                }
            } else if (strcmp(stype, "file") == 0) {
                file_id = tripi_json_get_str(jsrc, "file_id", NULL);
            } else {
                *out_http = 415;
                snprintf(err, err_cap, "Anthropic document blocks only support base64 application/pdf or file_id");
                return -1;
            }
        }

        char *framed = NULL;
        size_t framed_len = 0u;
        if (p4_extract_pdf_untrusted_text(p4, princ, b64_data, b64_len, file_id, label,
                                          &framed, &framed_len, out_http, err, err_cap) != 0) {
            return -1;
        }
        *io_changed = true;
        tripi_jb_puts(jb, "{\"type\":\"text\",\"text\":");
        tripi_jb_str(jb, framed, framed_len);
        tripi_jb_putc(jb, '}');
        free(framed);
        return 0;
    }

    tripi_jb_json(jb, blk);
    return 0;
}

int tripi_server_p4_preprocess_anthropic(TriPiServerP4State *p4,
                                         const TriPiAuthPrincipal *principal,
                                         const char *body, size_t body_len,
                                         char **out_body, size_t *out_len,
                                         int *out_http_status,
                                         char *err_buf, size_t err_cap) {
    *out_body        = NULL;
    *out_len         = 0u;
    *out_http_status = 200;
    if (!body || body_len == 0u) return 0;

    TriPiJson *root = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        return 0;
    }
    const TriPiJson *jmsgs = tripi_json_get(root, "messages");
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) {
        tripi_json_free(root);
        return 0;
    }

    /* Pre-scan: count total media/PDF blocks BEFORE doing any fetches or PDF extraction */
    size_t media_pdf_parts = 0u;
    for (size_t mi = 0u; mi < jmsgs->v.arr.len; mi++) {
        const TriPiJson *m = jmsgs->v.arr.items[mi];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (!jc || jc->type != TRIPI_JSON_ARRAY) continue;
        for (size_t pi = 0u; pi < jc->v.arr.len; pi++) {
            const TriPiJson *blk = jc->v.arr.items[pi];
            if (!blk || blk->type != TRIPI_JSON_OBJECT) continue;
            const char *bt = tripi_json_get_str(blk, "type", "");
            if (strcmp(bt, "image") == 0 || strcmp(bt, "document") == 0) {
                media_pdf_parts++;
                if (media_pdf_parts > TRIPI_P4_MAX_MEDIA_PDF_PARTS) {
                    *out_http_status = 400;
                    if (err_buf && err_cap > 0u) {
                        snprintf(err_buf, err_cap,
                                 "too many media/PDF parts in request (max %u)",
                                 (unsigned)TRIPI_P4_MAX_MEDIA_PDF_PARTS);
                    }
                    tripi_json_free(root);
                    return -1;
                }
            }
        }
    }
    if (media_pdf_parts == 0u) {
        tripi_json_free(root);
        return 0;
    }

    bool changed = false;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, body_len + 512u);
    tripi_jb_putc(&jb, '{');
    for (size_t i = 0u; i < root->v.obj.len; i++) {
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, root->v.obj.keys[i]);
        tripi_jb_putc(&jb, ':');
        if (strcmp(root->v.obj.keys[i], "messages") == 0) {
            tripi_jb_putc(&jb, '[');
            for (size_t mi = 0u; mi < jmsgs->v.arr.len; mi++) {
                if (mi > 0u) tripi_jb_putc(&jb, ',');
                const TriPiJson *m = jmsgs->v.arr.items[mi];
                const TriPiJson *jc = (m && m->type == TRIPI_JSON_OBJECT) ? tripi_json_get(m, "content") : NULL;
                if (!jc || jc->type != TRIPI_JSON_ARRAY) {
                    tripi_jb_json(&jb, m);
                    if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                        tripi_jb_free(&jb);
                        tripi_json_free(root);
                        return -1;
                    }
                    continue;
                }
                tripi_jb_putc(&jb, '{');
                for (size_t fi = 0u; fi < m->v.obj.len; fi++) {
                    if (fi > 0u) tripi_jb_putc(&jb, ',');
                    tripi_jb_cstr(&jb, m->v.obj.keys[fi]);
                    tripi_jb_putc(&jb, ':');
                    if (strcmp(m->v.obj.keys[fi], "content") == 0) {
                        tripi_jb_putc(&jb, '[');
                        for (size_t pi = 0u; pi < jc->v.arr.len; pi++) {
                            if (pi > 0u) tripi_jb_putc(&jb, ',');
                            if (p4_rewrite_anthropic_block(p4, principal, jc->v.arr.items[pi], &jb,
                                                           &changed, out_http_status, err_buf, err_cap) != 0) {
                                tripi_jb_free(&jb);
                                tripi_json_free(root);
                                return -1;
                            }
                            if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                                tripi_jb_free(&jb);
                                tripi_json_free(root);
                                return -1;
                            }
                        }
                        tripi_jb_putc(&jb, ']');
                    } else {
                        tripi_jb_json(&jb, m->v.obj.vals[fi]);
                    }
                }
                tripi_jb_putc(&jb, '}');
                if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                    tripi_jb_free(&jb);
                    tripi_json_free(root);
                    return -1;
                }
            }
            tripi_jb_putc(&jb, ']');
        } else {
            tripi_jb_json(&jb, root->v.obj.vals[i]);
        }
    }
    tripi_jb_putc(&jb, '}');
    tripi_json_free(root);

    if (!changed) {
        tripi_jb_free(&jb);
        return 0;
    }
    if (p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
        tripi_jb_free(&jb);
        return -1;
    }
    *out_body = jb.buf;
    *out_len  = jb.len;
    return 0;
}

/* ============================================================================
 * 4. Gemini POST /v1beta/models/{model}:{action} Preprocessor (fileData URL + inlineData PDF)
 * ============================================================================ */

static int p4_rewrite_gemini_part(TriPiServerP4State *p4,
                                  const TriPiAuthPrincipal *princ,
                                  const TriPiJson *part,
                                  TriPiJsonBuf *jb,
                                  bool *io_changed,
                                  int *out_http,
                                  char *err, size_t err_cap) {
    if (!part || part->type != TRIPI_JSON_OBJECT) {
        tripi_jb_json(jb, part);
        return 0;
    }

    const TriPiJson *jfdata = tripi_json_get(part, "fileData");
    if (!jfdata) jfdata = tripi_json_get(part, "file_data");
    if (jfdata && jfdata->type == TRIPI_JSON_OBJECT) {
        const char *uri = tripi_json_get_str(jfdata, "fileUri", NULL);
        if (!uri) uri = tripi_json_get_str(jfdata, "file_uri", NULL);
        if (uri && uri[0]) {
            char *b64 = NULL;
            size_t b64_len = 0u;
            char mime[TRIPI_MFETCH_MIME_MAX];
            if (p4_fetch_remote_image_b64(p4, uri, &b64, &b64_len, mime, out_http, err, err_cap) != 0) {
                return -1;
            }
            *io_changed = true;
            tripi_jb_puts(jb, "{\"inlineData\":{\"mimeType\":");
            tripi_jb_cstr(jb, mime);
            tripi_jb_puts(jb, ",\"data\":\"");
            tripi_jb_raw(jb, b64, b64_len);
            tripi_jb_puts(jb, "\"}}");
            free(b64);
            return 0;
        }
    }

    const TriPiJson *jind = tripi_json_get(part, "inlineData");
    if (!jind) jind = tripi_json_get(part, "inline_data");
    if (jind && jind->type == TRIPI_JSON_OBJECT) {
        const char *mime = tripi_json_get_str(jind, "mimeType", NULL);
        if (!mime) mime = tripi_json_get_str(jind, "mime_type", NULL);
        if (mime && strcasecmp(mime, "application/pdf") == 0) {
            const TriPiJson *jd = tripi_json_get(jind, "data");
            const char *b64_data = (jd && jd->type == TRIPI_JSON_STRING) ? jd->v.str.s : NULL;
            size_t      b64_len  = (jd && jd->type == TRIPI_JSON_STRING) ? jd->v.str.len : 0u;
            char *framed = NULL;
            size_t framed_len = 0u;
            if (p4_extract_pdf_untrusted_text(p4, princ, b64_data, b64_len, NULL, "gemini.pdf",
                                              &framed, &framed_len, out_http, err, err_cap) != 0) {
                return -1;
            }
            *io_changed = true;
            tripi_jb_puts(jb, "{\"text\":");
            tripi_jb_str(jb, framed, framed_len);
            tripi_jb_putc(jb, '}');
            free(framed);
            return 0;
        }
    }

    tripi_jb_json(jb, part);
    return 0;
}

int tripi_server_p4_preprocess_gemini(TriPiServerP4State *p4,
                                      const TriPiAuthPrincipal *principal,
                                      const char *body, size_t body_len,
                                      char **out_body, size_t *out_len,
                                      int *out_http_status,
                                      char *err_buf, size_t err_cap) {
    *out_body        = NULL;
    *out_len         = 0u;
    *out_http_status = 200;
    if (!body || body_len == 0u) return 0;

    TriPiJson *root = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        return 0;
    }
    const TriPiJson *jcont = tripi_json_get(root, "contents");
    if (!jcont || jcont->type != TRIPI_JSON_ARRAY) {
        tripi_json_free(root);
        return 0;
    }

    /* Pre-scan: count total media/PDF parts BEFORE doing any fetches or PDF extraction */
    size_t media_pdf_parts = 0u;
    for (size_t ci = 0u; ci < jcont->v.arr.len; ci++) {
        const TriPiJson *c = jcont->v.arr.items[ci];
        if (!c || c->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *jparts = tripi_json_get(c, "parts");
        if (!jparts || jparts->type != TRIPI_JSON_ARRAY) continue;
        for (size_t pi = 0u; pi < jparts->v.arr.len; pi++) {
            const TriPiJson *p = jparts->v.arr.items[pi];
            if (!p || p->type != TRIPI_JSON_OBJECT) continue;
            const TriPiJson *jfdata = tripi_json_get(p, "fileData");
            if (!jfdata) jfdata = tripi_json_get(p, "file_data");
            const TriPiJson *jind = tripi_json_get(p, "inlineData");
            if (!jind) jind = tripi_json_get(p, "inline_data");
            if ((jfdata && jfdata->type == TRIPI_JSON_OBJECT) ||
                (jind && jind->type == TRIPI_JSON_OBJECT)) {
                media_pdf_parts++;
                if (media_pdf_parts > TRIPI_P4_MAX_MEDIA_PDF_PARTS) {
                    *out_http_status = 400;
                    if (err_buf && err_cap > 0u) {
                        snprintf(err_buf, err_cap,
                                 "too many media/PDF parts in request (max %u)",
                                 (unsigned)TRIPI_P4_MAX_MEDIA_PDF_PARTS);
                    }
                    tripi_json_free(root);
                    return -1;
                }
            }
        }
    }
    if (media_pdf_parts == 0u) {
        tripi_json_free(root);
        return 0;
    }

    bool changed = false;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, body_len + 512u);
    tripi_jb_putc(&jb, '{');
    for (size_t i = 0u; i < root->v.obj.len; i++) {
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, root->v.obj.keys[i]);
        tripi_jb_putc(&jb, ':');
        if (strcmp(root->v.obj.keys[i], "contents") == 0) {
            tripi_jb_putc(&jb, '[');
            for (size_t ci = 0u; ci < jcont->v.arr.len; ci++) {
                if (ci > 0u) tripi_jb_putc(&jb, ',');
                const TriPiJson *c = jcont->v.arr.items[ci];
                const TriPiJson *jparts = (c && c->type == TRIPI_JSON_OBJECT) ? tripi_json_get(c, "parts") : NULL;
                if (!jparts || jparts->type != TRIPI_JSON_ARRAY) {
                    tripi_jb_json(&jb, c);
                    if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                        tripi_jb_free(&jb);
                        tripi_json_free(root);
                        return -1;
                    }
                    continue;
                }
                tripi_jb_putc(&jb, '{');
                for (size_t fi = 0u; fi < c->v.obj.len; fi++) {
                    if (fi > 0u) tripi_jb_putc(&jb, ',');
                    tripi_jb_cstr(&jb, c->v.obj.keys[fi]);
                    tripi_jb_putc(&jb, ':');
                    if (strcmp(c->v.obj.keys[fi], "parts") == 0) {
                        tripi_jb_putc(&jb, '[');
                        for (size_t pi = 0u; pi < jparts->v.arr.len; pi++) {
                            if (pi > 0u) tripi_jb_putc(&jb, ',');
                            if (p4_rewrite_gemini_part(p4, principal, jparts->v.arr.items[pi], &jb,
                                                       &changed, out_http_status, err_buf, err_cap) != 0) {
                                tripi_jb_free(&jb);
                                tripi_json_free(root);
                                return -1;
                            }
                            if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                                tripi_jb_free(&jb);
                                tripi_json_free(root);
                                return -1;
                            }
                        }
                        tripi_jb_putc(&jb, ']');
                    } else {
                        tripi_jb_json(&jb, c->v.obj.vals[fi]);
                    }
                }
                tripi_jb_putc(&jb, '}');
                if (changed && p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
                    tripi_jb_free(&jb);
                    tripi_json_free(root);
                    return -1;
                }
            }
            tripi_jb_putc(&jb, ']');
        } else {
            tripi_jb_json(&jb, root->v.obj.vals[i]);
        }
    }
    tripi_jb_putc(&jb, '}');
    tripi_json_free(root);

    if (!changed) {
        tripi_jb_free(&jb);
        return 0;
    }
    if (p4_check_rewritten_size(&jb, out_http_status, err_buf, err_cap) != 0) {
        tripi_jb_free(&jb);
        return -1;
    }
    *out_body = jb.buf;
    *out_len  = jb.len;
    return 0;
}

/* ============================================================================
 * 5. R2 Conversation-Scoped PDF Ingest for POST /v1/recall/ingest
 * ============================================================================ */

int tripi_server_p4_ingest_pdf_recall(TriPiServerP4State *p4,
                                      const TriPiRecallScope *scope,
                                      const TriPiAuthPrincipal *principal,
                                      const char *pdf_b64_opt, size_t pdf_b64_len,
                                      const char *pdf_file_id_opt,
                                      const char *doc_label_opt,
                                      int chunk_chars, int overlap_chars,
                                      const TriPiTokenizer *tok_opt,
                                      int *out_chunks,
                                      size_t *out_pages,
                                      int *out_http_status,
                                      char *err_buf, size_t err_cap) {
    if (out_chunks) *out_chunks = 0;
    if (out_pages)  *out_pages  = 0u;
    if (out_http_status) *out_http_status = 403;

    if (!p4 || !p4->recall) {
        if (out_http_status) *out_http_status = 503;
        snprintf(err_buf, err_cap, "recall store not enabled");
        return -1;
    }
    if (!p4->pdf_cfg.enabled) {
        TriPiPdfDocument dummy;
        memset(&dummy, 0, sizeof(dummy));
        TriPiPdfError derr = tripi_pdf_extract((const uint8_t *)"%PDF-1.4", 8u,
                                               &p4->pdf_cfg, &dummy, err_buf, err_cap);
        if (out_http_status) *out_http_status = tripi_pdf_error_http_status(derr);
        if (!err_buf[0]) snprintf(err_buf, err_cap, "PDF extraction is disabled (pass --enable-pdf)");
        return -1;
    }

    /* Enforce strict R2 private conversation scope (rejects REPO and tenant-only!) */
    TriPiRecallScope conv_scope;
    memset(&conv_scope, 0, sizeof(conv_scope));
    if (!scope || scope->mode != TRIPI_RECALL_SCOPE_CONVERSATION) {
        if (out_http_status) *out_http_status = 403;
        snprintf(err_buf, err_cap,
                 "PDF recall ingest requires private conversation scope (tenant_id + conv_id)");
        return -1;
    }
    TriPiPdfError serr = tripi_pdf_make_conversation_scope(
        &conv_scope, scope->tenant_id, scope->conv_id, err_buf, err_cap);
    if (serr != TRIPI_PDF_OK) {
        if (out_http_status) *out_http_status = tripi_pdf_error_http_status(serr);
        return -1;
    }

    uint8_t *pdf_bytes = NULL;
    size_t   pdf_len   = 0u;
    if (pdf_file_id_opt && pdf_file_id_opt[0]) {
        if (tripi_server_p4_read_artifact_bytes(
                p4, principal, pdf_file_id_opt, p4->pdf_cfg.max_file_bytes,
                &pdf_bytes, &pdf_len, NULL, out_http_status, err_buf, err_cap) != 0) {
            return -1;
        }
    } else if (pdf_b64_opt && pdf_b64_len > 0u) {
        size_t raw_len = 0u;
        const char *raw_b64 = p4_strip_pdf_data_uri(pdf_b64_opt, pdf_b64_len, &raw_len);
        if (raw_len == 0u || tripi_base64_decode(raw_b64, raw_len, &pdf_bytes, &pdf_len) != 0) {
            if (out_http_status) *out_http_status = 400;
            snprintf(err_buf, err_cap, "invalid base64 PDF payload");
            return -1;
        }
    } else {
        if (out_http_status) *out_http_status = 400;
        snprintf(err_buf, err_cap, "missing pdf_base64 or pdf_file_id");
        return -1;
    }

    TriPiPdfDocument doc;
    memset(&doc, 0, sizeof(doc));
    TriPiPdfError perr = tripi_pdf_extract(pdf_bytes, pdf_len, &p4->pdf_cfg, &doc, err_buf, err_cap);
    free(pdf_bytes);
    if (perr != TRIPI_PDF_OK) {
        if (out_http_status) *out_http_status = tripi_pdf_error_http_status(perr);
        return -1;
    }
    if (out_pages) *out_pages = doc.page_count;

    TriPiPdfScopedChunkBatch batch;
    memset(&batch, 0, sizeof(batch));
    size_t eff_cc = (chunk_chars > 0) ? (size_t)chunk_chars : TRIPI_PDF_DEFAULT_CHUNK_CHARS;
    size_t eff_ov = (overlap_chars >= 0) ? (size_t)overlap_chars : TRIPI_PDF_DEFAULT_OVERLAP_CHARS;
    perr = tripi_pdf_prepare_scoped_chunks(&doc, &conv_scope, doc_label_opt, eff_cc, eff_ov,
                                           &batch, err_buf, err_cap);
    tripi_pdf_document_free(&doc);
    if (perr != TRIPI_PDF_OK) {
        if (out_http_status) *out_http_status = tripi_pdf_error_http_status(perr);
        return -1;
    }

    int total_ingested = 0;
    for (size_t i = 0u; i < batch.chunk_count; i++) {
        const TriPiPdfScopedChunk *ch = &batch.chunks[i];
        /* Private PDF chunks NEVER enter shared PLD (pld_opt = NULL) */
        int n = tripi_recall_plan_ingest_scoped(
            p4->recall, &conv_scope, ch->doc_id, ch->text, ch->text_len,
            tok_opt, NULL, (int)eff_cc, (int)eff_ov);
        if (n < 0) {
            tripi_pdf_scoped_chunks_free(&batch);
            if (out_http_status) {
                *out_http_status = (n == -EPERM) ? 403 : (n == -ENOSPC ? 507 : 500);
            }
            snprintf(err_buf, err_cap, "%s",
                     (n == -ENOSPC) ? "recall scope partition table full"
                                    : "failed ingesting private PDF recall chunk");
            return -1;
        }
        total_ingested += n;
    }
    tripi_pdf_scoped_chunks_free(&batch);
    (void)tripi_recall_plan_sync_all(p4->recall);

    if (out_chunks) *out_chunks = total_ingested;
    if (out_http_status) *out_http_status = 200;
    return 0;
}
