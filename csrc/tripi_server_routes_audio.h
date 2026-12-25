/*
 * tripi_server_routes_audio.h - Self-Contained OpenAI-Compatible /v1/audio/
 *                               HTTP Route Module (Whisper ASR + Kokoro TTS).
 *
 * Mounts:
 *   - POST /v1/audio/transcriptions  (multipart/form-data or raw audio/wav)
 *   - POST /v1/audio/translations    (multipart/form-data or raw audio/wav)
 *   - POST /v1/audio/speech          (JSON; buffered WAV/PCM or chunked streaming)
 *
 * Strictly server-side: NEVER exported through libtripi_engine.map.
 * Zero abort()/exit(); fail-closed 503/501 when ASR or TTS backend is unconfigured;
 * thread-safe for concurrent HTTP worker threads (rwlock-guarded).
 *
 * Wave 5B Integration Summary:
 *   1. TriPiAudioRoutesConfig cfg;
 *      tripi_server_audio_routes_config_default(&cfg);
 *      cfg.whisper = ...; // or NULL
 *      cfg.kokoro  = ...; // or NULL
 *   2. TriPiAudioRoutesState *st = tripi_server_audio_routes_create(&cfg, err, sizeof(err));
 *   3. tripi_server_audio_routes_register(&app->router, st);
 *   4. On shutdown: tripi_server_audio_routes_destroy(st);
 */
#ifndef TRIPI_SERVER_ROUTES_AUDIO_H
#define TRIPI_SERVER_ROUTES_AUDIO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_audio.h"
#include "tripi_kokoro.h"
#include "tripi_server_http.h"
#include "tripi_whisper.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TriPiAudioRoutesConfig {
    /* Borrowed backend handles (caller owns lifetime; may be NULL if unconfigured). */
    const TriPiWhisper       *whisper;
    const TriPiKokoro        *kokoro;

    /* Optional capability overrides; if NULL, auto-derived from whisper/kokoro. */
    const TriPiAsrCapability *asr_cap_opt;
    const TriPiTtsCapability *tts_cap_opt;

    /* Per-route max upload body for transcriptions/translations (0 -> 64 MiB). */
    size_t                    max_audio_upload_bytes;

    /* Per-route max JSON body for /v1/audio/speech (0 -> 256 KiB). */
    size_t                    max_speech_body_bytes;

    /* HTTP status returned when an audio direction is unconfigured (501 or 503; 0 -> 503). */
    int                       unconfigured_http_status;

    /* Optional server telemetry callback (mirrors TriPiServerP4HostOps.note_req_result). */
    void                    (*note_req_result)(void *host_ctx, bool ok);
    void                     *host_ctx;
} TriPiAudioRoutesConfig;

typedef struct TriPiAudioRoutesState TriPiAudioRoutesState;

void tripi_server_audio_routes_config_default(TriPiAudioRoutesConfig *cfg);

TriPiAudioRoutesState *tripi_server_audio_routes_create(const TriPiAudioRoutesConfig *cfg,
                                                        char *err,
                                                        size_t err_cap);

void tripi_server_audio_routes_destroy(TriPiAudioRoutesState *st);

/* Thread-safe hot-swap / reconfigure of borrowed Whisper or Kokoro handles. */
int  tripi_server_audio_routes_set_whisper(TriPiAudioRoutesState *st,
                                           const TriPiWhisper *whisper,
                                           const TriPiAsrCapability *asr_cap_opt);

int  tripi_server_audio_routes_set_kokoro(TriPiAudioRoutesState *st,
                                          const TriPiKokoro *kokoro,
                                          const TriPiTtsCapability *tts_cap_opt);

/* Register POST /v1/audio/transcriptions, /v1/audio/translations, and /v1/audio/speech
 * onto `router`. Returns 0 on success, -1 on failure. */
int  tripi_server_audio_routes_register(TriPiHttpRouter *router,
                                        TriPiAudioRoutesState *st);

/* Bitmask of currently verified & enabled /v1/audio endpoints (TRIPI_AUDIO_EP_*). */
uint32_t tripi_server_audio_routes_advertised_endpoints(const TriPiAudioRoutesState *st);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_ROUTES_AUDIO_H */
