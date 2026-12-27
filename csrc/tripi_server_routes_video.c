/*
 * tripi_server_routes_video.c - Async-First HTTP Route Module for Wan 2.1
 *                               Video Generation (Phase 5E-Video).
 *
 * Strictly server-side: NEVER exported through libtripi_engine.map.
 * Zero abort() or exit() calls anywhere in this module.
 */
#define _GNU_SOURCE

#include "tripi_server_routes_video.h"

#include "tripi_artifacts.h"
#include "tripi_json.h"
#include "tripi_wan21.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    bool               in_use;
    uint64_t           insert_seq;
    char               job_id[TRIPI_VIDEO_JOB_ID_MAX];
    TriPiAuthPrincipal principal;
} VideoJobPrincipalEntry;

struct TriPiVideoRouteState {
    bool                       configured;
    bool                       allow_ffmpeg_mux;
    bool                       vae_tiling_default;
    char                       model_id[TRIPI_VIDEO_MODEL_ID_MAX];
    char                       output_dir[TRIPI_VIDEO_PATH_MAX];
    uint32_t                   max_width;
    uint32_t                   max_height;
    uint32_t                   max_frames;
    uint32_t                   sync_max_frames;

    TriPiWan21QueueBackendCtx  wan_backend_ctx;
    TriPiVideoJobQueue        *queue;

    struct TriPiArtifactStore *artifacts;
    bool (*get_principal)(const TriPiHttpConn *conn, TriPiAuthPrincipal *out_princ);
    void (*note_req_result)(void *host_ctx, bool ok);
    void *host_ctx;

    /* V1(a,b): Unified TriPiAuth helper for tenant resolution + race-free per-job
     * authentic originating principal table for D4 artifact publication. */
    TriPiAuth                  none_auth;
    bool                       none_auth_inited;
    pthread_mutex_t            princ_mu;
    pthread_cond_t             princ_cv;
    bool                       princ_mu_inited;
    uint32_t                   pending_submits;
    uint64_t                   princ_seq;
    VideoJobPrincipalEntry    *princ_table;
    size_t                     princ_cap;
};

void tripi_server_video_config_default(TriPiVideoRouteConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->model_dir          = NULL;
    cfg->model_id           = "wan2.1-t2v-1.3b";
    cfg->output_dir         = NULL;
    cfg->ffmpeg_bin         = NULL;
    cfg->allow_ffmpeg_mux   = false;
    cfg->vae_tiling_default = true;
    cfg->n_threads          = 0;
    cfg->max_jobs           = 64u;
    cfg->max_queued         = 32u;
    cfg->max_width          = 832u;
    cfg->max_height         = 480u;
    cfg->max_frames         = 81u;
    cfg->sync_max_frames    = 17u;
    tripi_video_model_spec_wan21_1_3b(&cfg->model_spec);
    tripi_video_mem_limits_default(&cfg->mem_limits);
    tripi_video_codec_policy_default(&cfg->codec_policy);
}

static void video_secure_zero(void *p, size_t n) {
    if (!p || n == 0u) return;
    volatile unsigned char *vp = (volatile unsigned char *)p;
    for (size_t i = 0u; i < n; i++) vp[i] = 0u;
}

static const char *video_http_status_text(int status) {
    switch (status) {
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 499: return "Client Closed Request";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default:  return "Internal Server Error";
    }
}

/* V1(a): Unified tenant resolution matching tripi_auth_resolve_tenant() semantics across
 * SCOPED (403 on conflicting X-Tenant-Id, 400 on truncated/empty/invalid), LEGACY_KEY
 * (bearer-hash tenant isolation consistent with /v1/chat/completions), and NONE modes.
 * Also outputs the authentic originating TriPiAuthPrincipal for D4 artifact publication. */
static int video_resolve_tenant(const TriPiVideoRouteState *st,
                                const TriPiHttpConn *conn,
                                const TriPiHttpReq *req,
                                char out_tenant[TRIPI_VIDEO_TENANT_ID_MAX],
                                TriPiAuthPrincipal *out_princ,
                                int *out_http_status,
                                char *err_buf,
                                size_t err_cap) {
    if (out_tenant) out_tenant[0] = '\0';
    if (out_http_status) *out_http_status = 200;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    TriPiAuthPrincipal orig_p;
    memset(&orig_p, 0, sizeof(orig_p));
    orig_p.mode         = TRIPI_AUTH_MODE_NONE;
    orig_p.key_index    = UINT32_MAX;
    orig_p.tenant_index = UINT32_MAX;
    bool has_princ = false;
    if (st && st->get_principal && conn) {
        has_princ = st->get_principal(conn, &orig_p);
    }

    const char *hdr_ten   = (req && req->tenant_hdr[0]) ? req->tenant_hdr : NULL;
    size_t      hdr_len   = hdr_ten ? strnlen(req->tenant_hdr, sizeof(req->tenant_hdr)) : 0u;
    bool        hdr_trunc = req ? req->tenant_hdr_truncated : false;

    if (has_princ && orig_p.mode == TRIPI_AUTH_MODE_SCOPED) {
        if (!orig_p.authenticated || !orig_p.tenant_id[0]) {
            if (out_http_status) *out_http_status = 401;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "unauthenticated principal in scoped mode");
            return -1;
        }
        if (hdr_trunc) {
            if (out_http_status) *out_http_status = 400;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "tenant header exceeds maximum length of 63 bytes");
            return -1;
        }
        if (req && req->has_tenant_hdr && hdr_len == 0u) {
            if (out_http_status) *out_http_status = 400;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "empty tenant header is invalid in scoped mode");
            return -1;
        }
        if (hdr_len > 0u) {
            if (hdr_len > TRIPI_AUTH_TENANT_MAX_LEN || !tripi_auth_tenant_id_valid(hdr_ten, hdr_len)) {
                if (out_http_status) *out_http_status = 400;
                if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid tenant header format");
                return -1;
            }
            if (strlen(orig_p.tenant_id) != hdr_len || memcmp(orig_p.tenant_id, hdr_ten, hdr_len) != 0) {
                if (out_http_status) *out_http_status = 403;
                if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "tenant header does not match authenticated principal");
                return -1;
            }
        }
        if (!tripi_auth_tenant_id_valid(orig_p.tenant_id, strlen(orig_p.tenant_id))) {
            if (out_http_status) *out_http_status = 403;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid authenticated principal tenant_id");
            return -1;
        }
        snprintf(out_tenant, TRIPI_VIDEO_TENANT_ID_MAX, "%s", orig_p.tenant_id);
        if (out_princ) *out_princ = orig_p;
        return 0;
    }

    if (!st || !st->none_auth_inited) {
        if (out_http_status) *out_http_status = 500;
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "video auth resolver not initialized");
        return -1;
    }

    if (has_princ && orig_p.mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        if (!orig_p.authenticated) {
            if (out_http_status) *out_http_status = 401;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "unauthenticated legacy principal");
            return -1;
        }
        TriPiAuthExtractedHeaders ext;
        memset(&ext, 0, sizeof(ext));
        const char *bhex = NULL;
        if (req && tripi_auth_extract_http_req(req, &ext, NULL, 0u) == 0 &&
            ext.cred_status == TRIPI_AUTH_CRED_OK && ext.bearer_sha256_hex[0]) {
            bhex = ext.bearer_sha256_hex;
        } else if (strncmp(orig_p.tenant_id, "auth_", 5u) == 0 && strlen(orig_p.tenant_id) >= 21u) {
            bhex = orig_p.tenant_id + 5u;
        } else {
            video_secure_zero(&ext, sizeof(ext));
            if (out_http_status) *out_http_status = 401;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "unauthenticated legacy principal");
            return -1;
        }
        int rc = tripi_auth_resolve_tenant_parts(&st->none_auth, &orig_p,
                                                 hdr_ten, hdr_len, hdr_trunc,
                                                 "", 0u, bhex,
                                                 out_tenant, TRIPI_VIDEO_TENANT_ID_MAX,
                                                 out_http_status, err_buf, err_cap);
        video_secure_zero(&ext, sizeof(ext));
        if (rc != 0) return -1;
        if (out_princ) *out_princ = orig_p;
        return 0;
    }

    /* TRIPI_AUTH_MODE_NONE (or standalone router without get_principal) */
    if (tripi_auth_resolve_tenant(&st->none_auth, has_princ ? &orig_p : NULL, req,
                                  "", 0u, out_tenant, TRIPI_VIDEO_TENANT_ID_MAX,
                                  out_http_status, err_buf, err_cap) != 0) {
        return -1;
    }
    if (out_princ) {
        if (has_princ) {
            *out_princ = orig_p;
        } else {
            memset(out_princ, 0, sizeof(*out_princ));
            out_princ->mode          = TRIPI_AUTH_MODE_NONE;
            out_princ->authenticated = false;
            out_princ->key_index     = UINT32_MAX;
            out_princ->tenant_index  = UINT32_MAX;
            snprintf(out_princ->tenant_id, sizeof(out_princ->tenant_id), "%s", out_tenant);
        }
    }
    return 0;
}

static void video_register_job_principal_locked(TriPiVideoRouteState *st,
                                                const char *job_id,
                                                const TriPiAuthPrincipal *princ) {
    if (!st || !st->princ_table || st->princ_cap == 0u || !job_id || !job_id[0] || !princ) return;
    size_t slot = st->princ_cap;
    uint64_t oldest_seq = UINT64_MAX;
    size_t oldest_idx = 0u;
    for (size_t i = 0u; i < st->princ_cap; i++) {
        if (!st->princ_table[i].in_use) {
            slot = i;
            break;
        }
        if (strcmp(st->princ_table[i].job_id, job_id) == 0) {
            slot = i;
            break;
        }
        if (st->princ_table[i].insert_seq < oldest_seq) {
            oldest_seq = st->princ_table[i].insert_seq;
            oldest_idx = i;
        }
    }
    if (slot == st->princ_cap) slot = oldest_idx;
    VideoJobPrincipalEntry *e = &st->princ_table[slot];
    e->in_use     = true;
    e->insert_seq = ++st->princ_seq;
    snprintf(e->job_id, sizeof(e->job_id), "%s", job_id);
    e->principal  = *princ;
}

static bool video_take_job_principal(TriPiVideoRouteState *st,
                                     const char *job_id,
                                     TriPiAuthPrincipal *out_princ) {
    if (!st || !st->princ_mu_inited || !job_id || !job_id[0] || !out_princ) return false;
    pthread_mutex_lock(&st->princ_mu);
    for (;;) {
        for (size_t i = 0u; i < st->princ_cap; i++) {
            if (st->princ_table[i].in_use && strcmp(st->princ_table[i].job_id, job_id) == 0) {
                *out_princ = st->princ_table[i].principal;
                memset(&st->princ_table[i], 0, sizeof(st->princ_table[i]));
                pthread_mutex_unlock(&st->princ_mu);
                return true;
            }
        }
        if (st->pending_submits == 0u) break;
        pthread_cond_wait(&st->princ_cv, &st->princ_mu);
    }
    pthread_mutex_unlock(&st->princ_mu);
    return false;
}

static void video_note_result(const TriPiVideoRouteState *st, bool ok) {
    if (st && st->note_req_result) st->note_req_result(st->host_ctx, ok);
}

/* Publish completed video/poster into D4 TriPiArtifactStore when mounted. */
static void video_on_complete_publish(const char *job_id,
                                      const char *tenant_id,
                                      const TriPiVideoAsyncOutput *out,
                                      char artifact_id[TRIPI_VIDEO_JOB_ID_MAX],
                                      char download_url[TRIPI_VIDEO_URL_MAX],
                                      char poster_artifact_id[TRIPI_VIDEO_JOB_ID_MAX],
                                      char poster_url[TRIPI_VIDEO_URL_MAX],
                                      void *user_ctx) {
    (void)tenant_id;
    TriPiVideoRouteState *st = (TriPiVideoRouteState *)user_ctx;
    if (!st || !out) return;

    /* Default direct download fallback URL */
    snprintf(download_url, TRIPI_VIDEO_URL_MAX, "/v1/videos/generations/%s/content",
             job_id ? job_id : "");

    /* V1(b): Consume authentic originating principal (never fabricate TRIPI_AUTH_MODE_SCOPED!). */
    TriPiAuthPrincipal princ;
    memset(&princ, 0, sizeof(princ));
    bool have_princ = video_take_job_principal(st, job_id, &princ);

    if (!st->artifacts || !have_princ) return;

    /* 1. Publish poster frame PNG to D4 (image/png is always allowlisted) */
    if (out->poster_png && out->poster_png_len > 0u) {
        TriPiArtifactInfo pinfo;
        memset(&pinfo, 0, sizeof(pinfo));
        char perr[128] = {0};
        if (tripi_artifact_publish_image(st->artifacts, &princ,
                                         out->poster_png, out->poster_png_len,
                                         "image/png", (int32_t)out->width, (int32_t)out->height,
                                         0.0, &pinfo, perr, sizeof(perr)) == TRIPI_ART_OK) {
            snprintf(poster_artifact_id, TRIPI_VIDEO_JOB_ID_MAX, "%.*s",
                     (int)(TRIPI_VIDEO_JOB_ID_MAX - 1u), pinfo.artifact_id);
            snprintf(poster_url, TRIPI_VIDEO_URL_MAX, "%.*s",
                     (int)(TRIPI_VIDEO_URL_MAX - 1u), pinfo.download_url);
        }
    }

    /* 2. Publish main video/image output to D4 when MIME is accepted by store */
    if (out->data && out->data_len > 0u) {
        TriPiArtifactInfo ainfo;
        memset(&ainfo, 0, sizeof(ainfo));
        char aerr[128] = {0};
        TriPiArtError rc = TRIPI_ART_ERR_UNSUPPORTED_MEDIA;
        if (strcmp(out->content_type, "image/png") == 0) {
            rc = tripi_artifact_publish_image(st->artifacts, &princ,
                                              out->data, out->data_len,
                                              "image/png", (int32_t)out->width, (int32_t)out->height,
                                              0.0, &ainfo, aerr, sizeof(aerr));
        } else {
            TriPiArtifactUploadReq ureq;
            memset(&ureq, 0, sizeof(ureq));
            ureq.principal         = &princ;
            ureq.purpose           = TRIPI_ARTIFACT_PURPOSE_USER_DATA;
            ureq.framing           = TRIPI_UPLOAD_FRAMING_FIXED;
            ureq.declared_size     = (uint64_t)out->data_len;
            ureq.has_expected_size = true;
            ureq.filename          = out->filename[0] ? out->filename : "video.avi";
            ureq.content_type      = out->content_type[0] ? out->content_type : "video/x-msvideo";
            rc = tripi_artifact_put_bytes(st->artifacts, &ureq, out->data, out->data_len,
                                          &ainfo, aerr, sizeof(aerr));
        }
        if (rc == TRIPI_ART_OK && ainfo.artifact_id[0]) {
            snprintf(artifact_id, TRIPI_VIDEO_JOB_ID_MAX, "%.*s",
                     (int)(TRIPI_VIDEO_JOB_ID_MAX - 1u), ainfo.artifact_id);
            if (ainfo.download_url[0]) {
                snprintf(download_url, TRIPI_VIDEO_URL_MAX, "%.*s",
                         (int)(TRIPI_VIDEO_URL_MAX - 1u), ainfo.download_url);
            } else {
                snprintf(download_url, TRIPI_VIDEO_URL_MAX, "/v1/files/%.*s/content",
                         (int)(TRIPI_VIDEO_JOB_ID_MAX - 1u), ainfo.artifact_id);
            }
        }
    }
}

TriPiVideoRouteState *tripi_server_video_create(const TriPiVideoRouteConfig *cfg_in,
                                                char *err_buf,
                                                size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    TriPiVideoRouteConfig cfg;
    if (cfg_in) cfg = *cfg_in;
    else tripi_server_video_config_default(&cfg);

    TriPiVideoRouteState *st = (TriPiVideoRouteState *)calloc(1u, sizeof(*st));
    if (!st) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "OOM allocating video route state");
        return NULL;
    }

    st->allow_ffmpeg_mux   = cfg.allow_ffmpeg_mux;
    st->vae_tiling_default = cfg.vae_tiling_default;
    st->max_width          = cfg.max_width ? cfg.max_width : 832u;
    st->max_height         = cfg.max_height ? cfg.max_height : 480u;
    st->max_frames         = cfg.max_frames ? cfg.max_frames : 81u;
    st->sync_max_frames    = cfg.sync_max_frames ? cfg.sync_max_frames : 17u;
    st->artifacts          = cfg.artifacts;
    st->get_principal      = cfg.get_principal;
    st->note_req_result    = cfg.note_req_result;
    st->host_ctx           = cfg.host_ctx;

    if (tripi_auth_init_none(&st->none_auth, err_buf, err_cap) != 0) {
        free(st);
        return NULL;
    }
    st->none_auth_inited = true;

    pthread_mutex_init(&st->princ_mu, NULL);
    pthread_cond_init(&st->princ_cv, NULL);
    st->princ_mu_inited = true;
    uint32_t eff_max_jobs = cfg.max_jobs ? cfg.max_jobs : 64u;
    st->princ_cap = (size_t)eff_max_jobs * 2u + 16u;
    st->princ_table = (VideoJobPrincipalEntry *)calloc(st->princ_cap, sizeof(VideoJobPrincipalEntry));
    if (!st->princ_table) {
        pthread_cond_destroy(&st->princ_cv);
        pthread_mutex_destroy(&st->princ_mu);
        tripi_auth_destroy(&st->none_auth);
        free(st);
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "OOM allocating video principal table");
        return NULL;
    }

    snprintf(st->model_id, sizeof(st->model_id), "%s",
             (cfg.model_id && cfg.model_id[0]) ? cfg.model_id : "wan2.1-t2v-1.3b");
    if (cfg.output_dir && cfg.output_dir[0]) {
        snprintf(st->output_dir, sizeof(st->output_dir), "%s", cfg.output_dir);
    }

    bool has_model    = (cfg.model_dir && cfg.model_dir[0] != '\0');
    bool has_override = (cfg.backend_override != NULL);
    st->configured    = has_model || has_override;

    if (st->configured) {
        TriPiVideoJobQueueConfig qcfg;
        tripi_video_queue_config_default(&qcfg);
        qcfg.max_jobs        = cfg.max_jobs ? cfg.max_jobs : 64u;
        qcfg.max_queued      = cfg.max_queued ? cfg.max_queued : 32u;
        qcfg.model_spec      = cfg.model_spec;
        qcfg.mem_limits      = cfg.mem_limits;
        qcfg.codec_policy    = cfg.codec_policy;
        qcfg.on_complete_fn  = video_on_complete_publish;
        qcfg.on_complete_ctx = st;

        if (has_override) {
            qcfg.exec_fn     = cfg.backend_override;
            qcfg.backend_ctx = cfg.backend_override_ctx;
        } else {
            memset(&st->wan_backend_ctx, 0, sizeof(st->wan_backend_ctx));
            snprintf(st->wan_backend_ctx.model_dir, sizeof(st->wan_backend_ctx.model_dir),
                     "%s", cfg.model_dir);
            if (st->output_dir[0]) {
                snprintf(st->wan_backend_ctx.default_output_dir,
                         sizeof(st->wan_backend_ctx.default_output_dir), "%s", st->output_dir);
            }
            if (cfg.ffmpeg_bin && cfg.ffmpeg_bin[0]) {
                snprintf(st->wan_backend_ctx.ffmpeg_bin,
                         sizeof(st->wan_backend_ctx.ffmpeg_bin), "%s", cfg.ffmpeg_bin);
            }
            st->wan_backend_ctx.allow_ffmpeg_mux   = cfg.allow_ffmpeg_mux;
            st->wan_backend_ctx.vae_tiling_default = cfg.vae_tiling_default;
            st->wan_backend_ctx.n_threads          = cfg.n_threads;
            st->wan_backend_ctx.mem_limits         = cfg.mem_limits;
            st->wan_backend_ctx.codec_policy       = cfg.codec_policy;
            qcfg.exec_fn     = tripi_wan21_queue_backend_exec;
            qcfg.backend_ctx = &st->wan_backend_ctx;
        }

        st->queue = tripi_video_queue_create(&qcfg, err_buf, err_cap);
        if (!st->queue) {
            free(st->princ_table);
            if (st->princ_mu_inited) {
                pthread_cond_destroy(&st->princ_cv);
                pthread_mutex_destroy(&st->princ_mu);
            }
            if (st->none_auth_inited) tripi_auth_destroy(&st->none_auth);
            free(st);
            return NULL;
        }
    }

    return st;
}

void tripi_server_video_destroy(TriPiVideoRouteState *st) {
    if (!st) return;
    if (st->queue) {
        tripi_video_queue_destroy(st->queue);
        st->queue = NULL;
    }
    free(st->princ_table);
    st->princ_table = NULL;
    if (st->princ_mu_inited) {
        pthread_cond_destroy(&st->princ_cv);
        pthread_mutex_destroy(&st->princ_mu);
        st->princ_mu_inited = false;
    }
    if (st->none_auth_inited) {
        tripi_auth_destroy(&st->none_auth);
        st->none_auth_inited = false;
    }
    free(st);
}

bool tripi_server_video_is_configured(const TriPiVideoRouteState *st) {
    return st && st->configured && st->queue != NULL;
}

/* ============================================================================
 * JSON Serialization
 * ============================================================================ */

static double safe_json_f64(double v) {
    return isfinite(v) ? v : 0.0;
}

static void format_job_snapshot_json(const TriPiVideoJobSnapshot *s, TriPiJsonBuf *jb) {
    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, s->job_id);
    tripi_jb_puts(jb, ",\"object\":\"video.generation\",\"model\":");
    tripi_jb_cstr(jb, s->model_id);
    tripi_jb_puts(jb, ",\"status\":");
    tripi_jb_cstr(jb, tripi_video_job_status_str(s->status));
    tripi_jb_puts(jb, ",\"phase\":");
    tripi_jb_cstr(jb, tripi_video_job_phase_str(s->phase));
    tripi_jb_printf(jb,
                    ",\"progress\":%.4f,\"current_step\":%u,\"total_steps\":%u"
                    ",\"width\":%u,\"height\":%u,\"num_frames\":%u,\"fps\":%u",
                    safe_json_f64(s->progress), s->current_step, s->total_steps,
                    s->width, s->height, s->n_frames, s->fps);
    tripi_jb_puts(jb, ",\"format\":");
    tripi_jb_cstr(jb, tripi_video_format_str(s->format));
    tripi_jb_printf(jb, ",\"created_at\":%" PRId64 ",\"started_at\":%" PRId64 ",\"finished_at\":%" PRId64,
                    s->created_at, s->started_at, s->finished_at);

    if (s->error_message[0]) {
        tripi_jb_puts(jb, ",\"error\":");
        tripi_jb_cstr(jb, s->error_message);
    } else {
        tripi_jb_puts(jb, ",\"error\":null");
    }

    if (s->status == TRIPI_VIDEO_JOB_COMPLETED) {
        tripi_jb_puts(jb, ",\"artifact_id\":");
        if (s->artifact_id[0]) tripi_jb_cstr(jb, s->artifact_id);
        else tripi_jb_puts(jb, "null");
        tripi_jb_puts(jb, ",\"download_url\":");
        tripi_jb_cstr(jb, s->download_url);
        tripi_jb_puts(jb, ",\"poster_artifact_id\":");
        if (s->poster_artifact_id[0]) tripi_jb_cstr(jb, s->poster_artifact_id);
        else tripi_jb_puts(jb, "null");
        tripi_jb_puts(jb, ",\"poster_url\":");
        if (s->poster_url[0]) tripi_jb_cstr(jb, s->poster_url);
        else tripi_jb_puts(jb, "null");
        tripi_jb_puts(jb, ",\"content_type\":");
        tripi_jb_cstr(jb, s->content_type);
        tripi_jb_puts(jb, ",\"filename\":");
        tripi_jb_cstr(jb, s->filename);
        tripi_jb_printf(jb, ",\"size_bytes\":%zu", s->size_bytes);
        tripi_jb_puts(jb, ",\"sha256\":");
        tripi_jb_cstr(jb, s->sha256_hex);
        tripi_jb_printf(jb,
                        ",\"stats\":{\"text_encode_ms\":%.3f,\"dit_ms\":%.3f,\"vae_ms\":%.3f"
                        ",\"mux_ms\":%.3f,\"total_ms\":%.3f,\"steps_executed\":%u,\"teacache_skipped\":%u"
                        ",\"peak_rss_stage1_bytes\":%" PRIu64 ",\"peak_rss_stage2_bytes\":%" PRIu64
                        ",\"peak_rss_stage3_bytes\":%" PRIu64 "}",
                        safe_json_f64(s->text_encode_ms), safe_json_f64(s->dit_ms),
                        safe_json_f64(s->vae_ms), safe_json_f64(s->mux_ms),
                        safe_json_f64(s->total_ms), s->steps_executed, s->teacache_skipped,
                        s->peak_rss_stage1_bytes, s->peak_rss_stage2_bytes,
                        s->peak_rss_stage3_bytes);
    }
    tripi_jb_putc(jb, '}');
}

/* Validate opaque job_id path segment ("vid-<hex>", alphanumeric + '-' + '_'). */
static bool video_job_id_syntax_ok(const char *id) {
    if (!id || !id[0]) return false;
    size_t len = strlen(id);
    if (len < 4u || len >= TRIPI_VIDEO_JOB_ID_MAX) return false;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)id[i];
        if (!isalnum(c) && c != '-' && c != '_') return false;
    }
    return true;
}

/* ============================================================================
 * HTTP Route Handlers
 * ============================================================================ */

static void route_video_create(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiVideoRouteState *st = (TriPiVideoRouteState *)ctx;
    if (!st || !st->configured || !st->queue) {
        (void)tripi_http_conn_send_openai_error(
            conn, 501, "Not Implemented",
            "no video generation model is configured (start server with --video-model <wan2.1-dir>)");
        video_note_result(st, false);
        return;
    }

    if (!req->body || req->body_len == 0u) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request",
                                                "request body must be a JSON object");
        video_note_result(st, false);
        return;
    }

    TriPiJson *root = tripi_json_parse_ex(req->body, req->body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request",
                                                "malformed JSON body");
        video_note_result(st, false);
        return;
    }

    const char *prompt = tripi_json_get_str(root, "prompt", NULL);
    if (!prompt || !prompt[0]) {
        tripi_json_free(root);
        (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "prompt",
                                                      "prompt is required and must be non-empty");
        video_note_result(st, false);
        return;
    }

    const char *neg_prompt = tripi_json_get_str(root, "negative_prompt", "");
    const char *model_str  = tripi_json_get_str(root, "model", st->model_id);
    int64_t width_i  = tripi_json_get_i64(root, "width", 480);
    int64_t height_i = tripi_json_get_i64(root, "height", 320);
    int64_t frames_i = tripi_json_get(root, "num_frames")
                           ? tripi_json_get_i64(root, "num_frames", 17)
                           : tripi_json_get_i64(root, "n_frames", 17);
    int64_t fps_i    = tripi_json_get_i64(root, "fps", 16);
    int64_t steps_i  = tripi_json_get(root, "steps")
                           ? tripi_json_get_i64(root, "steps", 20)
                           : tripi_json_get_i64(root, "num_inference_steps", 20);
    double cfg_d     = tripi_json_get(root, "cfg_scale")
                           ? tripi_json_get_num(root, "cfg_scale", 5.0)
                           : tripi_json_get_num(root, "guidance_scale", 5.0);
    double shift_d   = tripi_json_get_num(root, "flow_shift", 3.0);
    int64_t seed_i   = tripi_json_get_i64(root, "seed", 42);
    double tc_d      = tripi_json_get_num(root, "teacache_thresh", 0.0);
    const char *sampler_s = tripi_json_get_str(root, "sampler", "unipc");
    const char *fmt_s     = tripi_json_get(root, "response_format")
                                ? tripi_json_get_str(root, "response_format", "avi")
                                : tripi_json_get_str(root, "format", "avi");
    bool is_async   = tripi_json_get_bool(root, "async", true); /* DEFAULT ASYNC = TRUE (202 Accepted) */
    bool vae_tiling = tripi_json_get_bool(root, "vae_tiling", st->vae_tiling_default);

    if (width_i <= 0 || width_i > (int64_t)st->max_width || (width_i % 16) != 0 ||
        height_i <= 0 || height_i > (int64_t)st->max_height || (height_i % 16) != 0) {
        tripi_json_free(root);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request",
            "width and height must be positive multiples of 16 within server resolution limits");
        video_note_result(st, false);
        return;
    }
    if (frames_i <= 0 || frames_i > (int64_t)st->max_frames) {
        tripi_json_free(root);
        (void)tripi_http_conn_send_openai_error_param(
            conn, 400, "Bad Request", "num_frames",
            "num_frames must be between 1 and server max_frames");
        video_note_result(st, false);
        return;
    }
    if (!is_async && frames_i > (int64_t)st->sync_max_frames) {
        tripi_json_free(root);
        (void)tripi_http_conn_send_openai_error_param(
            conn, 400, "Bad Request", "async",
            "synchronous mode (async=false) is restricted to short smoke clips; omit async or set async=true");
        video_note_result(st, false);
        return;
    }
    if (fps_i < 1 || fps_i > 60 || steps_i < 1 || steps_i > 100 ||
        cfg_d < 0.0 || cfg_d > 30.0 || shift_d <= 0.0 || shift_d > 20.0) {
        tripi_json_free(root);
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request",
                                                "fps, steps, cfg_scale, or flow_shift out of range");
        video_note_result(st, false);
        return;
    }

    TriPiVideoContainerFormat fmt = TRIPI_VIDEO_FMT_AVI_MJPEG;
    if (strcmp(fmt_s, "avi") == 0 || strcmp(fmt_s, "mjpeg") == 0) {
        fmt = TRIPI_VIDEO_FMT_AVI_MJPEG;
    } else if (strcmp(fmt_s, "png_sequence") == 0 || strcmp(fmt_s, "png") == 0) {
        fmt = TRIPI_VIDEO_FMT_PNG_SEQ;
    } else if (strcmp(fmt_s, "mp4") == 0) {
        if (!st->allow_ffmpeg_mux) {
            tripi_json_free(root);
            (void)tripi_http_conn_send_openai_error_param(
                conn, 400, "Bad Request", "response_format",
                "mp4 format requires server opt-in --allow-ffmpeg-mux (default is avi)");
            video_note_result(st, false);
            return;
        }
        fmt = TRIPI_VIDEO_FMT_MP4_FFMPEG;
    } else {
        tripi_json_free(root);
        (void)tripi_http_conn_send_openai_error_param(
            conn, 400, "Bad Request", "response_format",
            "unsupported response_format (expected 'avi', 'png_sequence', or opt-in 'mp4')");
        video_note_result(st, false);
        return;
    }

    bool use_unipc = true;
    if (strcmp(sampler_s, "euler") == 0) use_unipc = false;
    else if (strcmp(sampler_s, "unipc") != 0) {
        tripi_json_free(root);
        (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "sampler",
                                                      "sampler must be 'unipc' or 'euler'");
        video_note_result(st, false);
        return;
    }

    if (tc_d < 0.0) tc_d = 0.0;
    if (tc_d > 0.5) tc_d = 0.5;

    char tenant[TRIPI_VIDEO_TENANT_ID_MAX];
    TriPiAuthPrincipal orig_princ;
    int thttp = 400;
    char terr[256] = {0};
    if (video_resolve_tenant(st, conn, req, tenant, &orig_princ, &thttp, terr, sizeof(terr)) != 0) {
        tripi_json_free(root);
        (void)tripi_http_conn_send_openai_error(conn, thttp, video_http_status_text(thttp),
                                                terr[0] ? terr : "invalid tenant identity");
        video_note_result(st, false);
        return;
    }

    TriPiVideoAsyncReq areq;
    memset(&areq, 0, sizeof(areq));
    areq.prompt           = prompt;
    areq.negative_prompt  = neg_prompt;
    areq.model_id         = model_str;
    areq.tenant_id        = tenant;
    areq.width            = (uint32_t)width_i;
    areq.height           = (uint32_t)height_i;
    areq.n_frames         = (uint32_t)frames_i;
    areq.fps              = (uint32_t)fps_i;
    areq.steps            = (uint32_t)steps_i;
    areq.cfg_scale        = (float)cfg_d;
    areq.flow_shift       = (float)shift_d;
    areq.seed             = (uint64_t)seed_i;
    areq.teacache_thresh  = (float)tc_d;
    areq.use_unipc        = use_unipc;
    areq.format           = fmt;
    areq.allow_ffmpeg_mux = st->allow_ffmpeg_mux;
    areq.vae_tiling       = vae_tiling;
    areq.output_dir       = st->output_dir[0] ? st->output_dir : NULL;

    TriPiVideoJobSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    char err_msg[256] = {0};

    /* Register originating principal atomically before worker can publish (zero submit/complete race). */
    pthread_mutex_lock(&st->princ_mu);
    st->pending_submits++;
    pthread_mutex_unlock(&st->princ_mu);

    TriPiVideoError rc = tripi_video_queue_submit(st->queue, &areq, &snap, err_msg, sizeof(err_msg));

    pthread_mutex_lock(&st->princ_mu);
    if (rc == TRIPI_VIDEO_OK && snap.job_id[0]) {
        video_register_job_principal_locked(st, snap.job_id, &orig_princ);
    }
    if (st->pending_submits > 0u) st->pending_submits--;
    pthread_cond_broadcast(&st->princ_cv);
    pthread_mutex_unlock(&st->princ_mu);

    tripi_json_free(root);

    if (rc == TRIPI_VIDEO_OK && !is_async) {
        /* Synchronous short smoke clip: wait cleanly for terminal job status. */
        char wait_id[TRIPI_VIDEO_JOB_ID_MAX];
        snprintf(wait_id, sizeof(wait_id), "%s", snap.job_id);
        for (;;) {
            TriPiVideoJobSnapshot cur;
            memset(&cur, 0, sizeof(cur));
            if (tripi_video_queue_get(st->queue, wait_id, tenant, &cur) != TRIPI_VIDEO_OK) {
                rc = TRIPI_VIDEO_ERR_CANCELLED;
                snprintf(err_msg, sizeof(err_msg), "video job evicted before completion");
                break;
            }
            if (cur.status == TRIPI_VIDEO_JOB_COMPLETED ||
                cur.status == TRIPI_VIDEO_JOB_FAILED ||
                cur.status == TRIPI_VIDEO_JOB_CANCELLED) {
                snap = cur;
                if (cur.status == TRIPI_VIDEO_JOB_COMPLETED) {
                    rc = TRIPI_VIDEO_OK;
                } else if (cur.status == TRIPI_VIDEO_JOB_CANCELLED) {
                    rc = TRIPI_VIDEO_ERR_CANCELLED;
                    if (cur.error_message[0]) snprintf(err_msg, sizeof(err_msg), "%s", cur.error_message);
                } else {
                    rc = TRIPI_VIDEO_ERR_BACKEND_FAILED;
                    if (cur.error_message[0]) snprintf(err_msg, sizeof(err_msg), "%s", cur.error_message);
                }
                break;
            }
            struct timespec ts = { 0, 2 * 1000 * 1000 }; /* 2 ms poll */
            nanosleep(&ts, NULL);
        }
    }

    if (rc != TRIPI_VIDEO_OK) {
        int http_st = 500;
        const char *http_txt = "Internal Server Error";
        if (rc == TRIPI_VIDEO_ERR_INVALID_ARG || rc == TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED) {
            http_st = 400; http_txt = "Bad Request";
        } else if (rc == TRIPI_VIDEO_ERR_BUDGET_EXCEEDED) {
            http_st = 503; http_txt = "Service Unavailable";
        } else if (rc == TRIPI_VIDEO_ERR_CANCELLED) {
            http_st = 499; http_txt = "Client Closed Request";
        }
        (void)tripi_http_conn_send_openai_error(conn, http_st, http_txt,
                                                err_msg[0] ? err_msg : tripi_video_strerror(rc));
        video_note_result(st, false);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    format_job_snapshot_json(&snap, &jb);

    if (is_async) {
        char extra_hdr[256];
        snprintf(extra_hdr, sizeof(extra_hdr), "Location: /v1/videos/generations/%s\r\n", snap.job_id);
        (void)tripi_http_conn_send_json_ex(conn, 202, "Accepted", extra_hdr, jb.buf, jb.len);
    } else {
        (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    }
    tripi_jb_free(&jb);
    video_note_result(st, true);
}

static void route_video_list(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiVideoRouteState *st = (TriPiVideoRouteState *)ctx;
    if (!st || !st->configured || !st->queue) {
        (void)tripi_http_conn_send_openai_error(
            conn, 501, "Not Implemented",
            "no video generation model is configured");
        video_note_result(st, false);
        return;
    }

    char tenant[TRIPI_VIDEO_TENANT_ID_MAX];
    int thttp = 400;
    char terr[256] = {0};
    if (video_resolve_tenant(st, conn, req, tenant, NULL, &thttp, terr, sizeof(terr)) != 0) {
        (void)tripi_http_conn_send_openai_error(conn, thttp, video_http_status_text(thttp),
                                                terr[0] ? terr : "invalid tenant identity");
        video_note_result(st, false);
        return;
    }

    TriPiVideoJobSnapshot items[64];
    size_t count = tripi_video_queue_list(st->queue, tenant, items, 64u);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    tripi_jb_puts(&jb, "{\"object\":\"list\",\"data\":[");
    for (size_t i = 0u; i < count; i++) {
        if (i > 0u) tripi_jb_putc(&jb, ',');
        format_job_snapshot_json(&items[i], &jb);
    }
    tripi_jb_puts(&jb, "]}");
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    video_note_result(st, true);
}

static void route_video_get_or_content(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiVideoRouteState *st = (TriPiVideoRouteState *)ctx;
    if (!st || !st->configured || !st->queue) {
        (void)tripi_http_conn_send_openai_error(
            conn, 501, "Not Implemented",
            "no video generation model is configured");
        video_note_result(st, false);
        return;
    }

    static const char PFX[] = "/v1/videos/generations/";
    size_t plen = sizeof(PFX) - 1u;
    if (strncmp(req->path, PFX, plen) != 0) {
        (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "not found");
        video_note_result(st, false);
        return;
    }
    const char *tail = req->path + plen;
    bool want_content = false;
    char job_id[TRIPI_VIDEO_JOB_ID_MAX];
    const char *sl = strchr(tail, '/');
    if (sl) {
        if (strcmp(sl, "/content") != 0) {
            (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "unknown video subpath");
            video_note_result(st, false);
            return;
        }
        size_t idlen = (size_t)(sl - tail);
        if (idlen == 0u || idlen >= sizeof(job_id)) {
            (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid video job id");
            video_note_result(st, false);
            return;
        }
        memcpy(job_id, tail, idlen);
        job_id[idlen] = '\0';
        want_content = true;
    } else {
        if (strlen(tail) >= sizeof(job_id)) {
            (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid video job id");
            video_note_result(st, false);
            return;
        }
        snprintf(job_id, sizeof(job_id), "%s", tail);
    }

    if (!video_job_id_syntax_ok(job_id)) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "malformed video job id");
        video_note_result(st, false);
        return;
    }

    char tenant[TRIPI_VIDEO_TENANT_ID_MAX];
    int thttp = 400;
    char terr[256] = {0};
    if (video_resolve_tenant(st, conn, req, tenant, NULL, &thttp, terr, sizeof(terr)) != 0) {
        (void)tripi_http_conn_send_openai_error(conn, thttp, video_http_status_text(thttp),
                                                terr[0] ? terr : "invalid tenant identity");
        video_note_result(st, false);
        return;
    }

    if (want_content) {
        uint8_t *data = NULL;
        size_t   len  = 0u;
        char ctype[TRIPI_VIDEO_CONTENT_TYPE_MAX] = {0};
        char sha[TRIPI_SHA256_HEX] = {0};
        if (tripi_video_queue_get_content(st->queue, job_id, tenant,
                                          &data, &len, ctype, sha) != TRIPI_VIDEO_OK) {
            (void)tripi_http_conn_send_openai_error(
                conn, 404, "Not Found", "video artifact not found or not yet completed");
            video_note_result(st, false);
            return;
        }
        char extra[160] = {0};
        if (sha[0]) snprintf(extra, sizeof(extra), "X-Content-SHA256: %s\r\n", sha);
        (void)tripi_http_conn_send_text_ex(conn, 200, "OK",
                                           ctype[0] ? ctype : "application/octet-stream",
                                           extra[0] ? extra : NULL,
                                           (const char *)data, len);
        free(data);
        video_note_result(st, true);
        return;
    }

    TriPiVideoJobSnapshot snap;
    if (tripi_video_queue_get(st->queue, job_id, tenant, &snap) != TRIPI_VIDEO_OK) {
        (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "video generation job not found");
        video_note_result(st, false);
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    format_job_snapshot_json(&snap, &jb);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    video_note_result(st, true);
}

static void route_video_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiVideoRouteState *st = (TriPiVideoRouteState *)ctx;
    if (!st || !st->configured || !st->queue) {
        (void)tripi_http_conn_send_openai_error(
            conn, 501, "Not Implemented",
            "no video generation model is configured");
        video_note_result(st, false);
        return;
    }

    static const char PFX[] = "/v1/videos/generations/";
    size_t plen = sizeof(PFX) - 1u;
    if (strncmp(req->path, PFX, plen) != 0) {
        (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "not found");
        video_note_result(st, false);
        return;
    }
    const char *job_id = req->path + plen;
    if (!video_job_id_syntax_ok(job_id)) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "malformed video job id");
        video_note_result(st, false);
        return;
    }

    char tenant[TRIPI_VIDEO_TENANT_ID_MAX];
    int thttp = 400;
    char terr[256] = {0};
    if (video_resolve_tenant(st, conn, req, tenant, NULL, &thttp, terr, sizeof(terr)) != 0) {
        (void)tripi_http_conn_send_openai_error(conn, thttp, video_http_status_text(thttp),
                                                terr[0] ? terr : "invalid tenant identity");
        video_note_result(st, false);
        return;
    }

    TriPiVideoJobSnapshot snap;
    if (tripi_video_queue_cancel(st->queue, job_id, tenant, &snap) != TRIPI_VIDEO_OK) {
        (void)tripi_http_conn_send_openai_error(conn, 404, "Not Found", "video generation job not found");
        video_note_result(st, false);
        return;
    }

    bool cancel_req = (snap.status == TRIPI_VIDEO_JOB_RUNNING ||
                       snap.status == TRIPI_VIDEO_JOB_CANCELLED);
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"id\":");
    tripi_jb_cstr(&jb, snap.job_id);
    tripi_jb_puts(&jb, ",\"object\":\"video.generation\",\"status\":");
    tripi_jb_cstr(&jb, tripi_video_job_status_str(snap.status));
    tripi_jb_printf(&jb, ",\"cancel_requested\":%s}", cancel_req ? "true" : "false");
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
    video_note_result(st, true);
}

int tripi_server_video_register_routes(TriPiHttpRouter *router,
                                       TriPiVideoRouteState *st) {
    if (!router || !st) return -1;
    if (tripi_http_router_add_conn(router, "POST",   "/v1/videos/generations",  false,
                                   TRIPI_HTTP_ROUTE_INFERENCE, route_video_create, st) != 0) return -1;
    if (tripi_http_router_add_conn(router, "GET",    "/v1/videos/generations",  false,
                                   TRIPI_HTTP_ROUTE_INFERENCE, route_video_list, st) != 0) return -1;
    if (tripi_http_router_add_conn(router, "GET",    "/v1/videos/generations/", true,
                                   TRIPI_HTTP_ROUTE_INFERENCE, route_video_get_or_content, st) != 0) return -1;
    if (tripi_http_router_add_conn(router, "DELETE", "/v1/videos/generations/", true,
                                   TRIPI_HTTP_ROUTE_INFERENCE, route_video_delete, st) != 0) return -1;
    return 0;
}
