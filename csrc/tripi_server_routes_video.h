/*
 * tripi_server_routes_video.h - Self-Contained Async-First HTTP Route Module for
 *                               Wan 2.1 Video Generation (Phase 5E-Video).
 *
 * Strictly server-side: NEVER exported through libtripi_engine.map.
 * Zero abort() or exit() calls.
 *
 * Mount API for Wave 5B (csrc/tripi_server_app.c):
 *   1. tripi_server_video_config_default(&vcfg);
 *   2. Populate vcfg.model_dir (or leave NULL/"" for clean 501 unconfigured mode),
 *      vcfg.allow_ffmpeg_mux, vcfg.artifacts (optional D4 TriPiArtifactStore),
 *      vcfg.get_principal, vcfg.note_req_result, vcfg.host_ctx.
 *   3. TriPiVideoRouteState *vst = tripi_server_video_create(&vcfg, err, sizeof(err));
 *   4. tripi_server_video_register_routes(&router, vst);
 *   5. On shutdown: tripi_server_video_destroy(vst);
 *
 * Mounted endpoints:
 *   POST   /v1/videos/generations              (default 202 Accepted; optional "async": false -> 200 OK)
 *   GET    /v1/videos/generations              (list caller's tenant jobs)
 *   GET    /v1/videos/generations/{id}         (job status, phase/step progress, D4/download URL)
 *   GET    /v1/videos/generations/{id}/content (tenant-authorized binary AVI/MP4/PNG download)
 *   DELETE /v1/videos/generations/{id}         (cooperative TriPiVideoCancelToken cancellation)
 */
#ifndef TRIPI_SERVER_ROUTES_VIDEO_H
#define TRIPI_SERVER_ROUTES_VIDEO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_auth.h"
#include "tripi_server_http.h"
#include "tripi_video_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

struct TriPiArtifactStore;
typedef struct TriPiVideoRouteState TriPiVideoRouteState;

typedef struct {
    const char *model_dir;               /* NULL/"" -> unconfigured (routes return 501 cleanly) */
    const char *model_id;                /* Optional display ID (default "wan2.1-t2v-1.3b") */
    const char *output_dir;              /* Optional dir for PNG sequences / temp MP4 */
    const char *ffmpeg_bin;              /* Optional override (default "ffmpeg") */
    bool        allow_ffmpeg_mux;        /* Default FALSE (opt-in --allow-ffmpeg-mux) */
    bool        vae_tiling_default;      /* Default true on 30 GiB CIX P1 */
    int         n_threads;               /* 0 = auto */
    uint32_t    max_jobs;                /* Default 64 */
    uint32_t    max_queued;              /* Default 32 */
    uint32_t    max_width;               /* Default 832 */
    uint32_t    max_height;              /* Default 480 */
    uint32_t    max_frames;              /* Default 81 */
    uint32_t    sync_max_frames;         /* Max frames allowed with "async": false (default 17) */
    TriPiVideoModelSpec   model_spec;    /* Pre-load LPDDR5 model spec (default Wan 2.1 1.3B) */
    TriPiVideoMemLimits   mem_limits;    /* Pre-load LPDDR5 memory limits */
    TriPiVideoCodecPolicy codec_policy;  /* Linlon VPU input-decode-only guard */

    /* Optional borrowed server services (NULL-safe for standalone unit tests) */
    struct TriPiArtifactStore *artifacts;
    bool (*get_principal)(const TriPiHttpConn *conn, TriPiAuthPrincipal *out_princ);
    void (*note_req_result)(void *host_ctx, bool ok);
    void *host_ctx;

    /* Optional backend override (for unit tests without a 28 GB checkpoint on disk) */
    TriPiVideoBackendExecFn backend_override;
    void                   *backend_override_ctx;
} TriPiVideoRouteConfig;

void tripi_server_video_config_default(TriPiVideoRouteConfig *cfg);

TriPiVideoRouteState *tripi_server_video_create(const TriPiVideoRouteConfig *cfg,
                                                char *err_buf,
                                                size_t err_cap);
void tripi_server_video_destroy(TriPiVideoRouteState *st);

bool tripi_server_video_is_configured(const TriPiVideoRouteState *st);

/* Mount all /v1/videos/generations endpoints on router. Returns 0 on success, -1 on error. */
int tripi_server_video_register_routes(TriPiHttpRouter *router,
                                       TriPiVideoRouteState *st);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_ROUTES_VIDEO_H */
