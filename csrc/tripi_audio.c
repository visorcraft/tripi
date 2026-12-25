/*
 * tripi_audio.c - Separate ASR & TTS Prototypes and /v1/audio/ Contracts
 *                 (Phase 10 Task X7).
 *
 * Pure C11; no process-termination calls; composes cleanly atop csrc/tripi_json.h and
 * csrc/tripi_hash.h.
 */
#define _POSIX_C_SOURCE 200809L
#include "tripi_audio.h"
#include "tripi_json.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TRIPI_AUDIO_PI 3.14159265358979323846
#define TRIPI_AUDIO_WER_MAX_WORDS 65536u
#define TRIPI_AUDIO_ASR_CHUNK_TEXT_CAP 16384u

/* ============================================================================
 * Internal Helpers
 * ============================================================================ */

static void set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static double monotonic_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool sz_mul(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool sz_add(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

static uint16_t rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int16_t rd_i16_le(const uint8_t *p) {
    uint16_t u = rd_u16_le(p);
    int16_t s = 0;
    memcpy(&s, &u, sizeof(s));
    return s;
}

static float rd_f32_le(const uint8_t *p) {
    uint32_t u = rd_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void wr_i16_le(uint8_t *p, int16_t v) {
    uint16_t u = 0;
    memcpy(&u, &v, sizeof(u));
    wr_u16_le(p, u);
}

const char *tripi_audio_strerror(TriPiAudioError err) {
    switch (err) {
        case TRIPI_AUDIO_OK:                        return "ok";
        case TRIPI_AUDIO_ERR_INVALID_ARG:           return "invalid argument";
        case TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED: return "audio capability unverified (fail-closed)";
        case TRIPI_AUDIO_ERR_CORRUPT_WAV:           return "corrupt or truncated WAV data";
        case TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT:    return "unsupported audio format";
        case TRIPI_AUDIO_ERR_DURATION_LIMIT:        return "audio duration exceeds configured ceiling";
        case TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT:     return "sample rate outside supported range";
        case TRIPI_AUDIO_ERR_BUFFER_LIMIT:          return "audio buffer exceeds configured byte ceiling";
        case TRIPI_AUDIO_ERR_CANCELLED:             return "audio operation cancelled";
        case TRIPI_AUDIO_ERR_INVALID_JSON:          return "invalid /v1/audio JSON payload";
        case TRIPI_AUDIO_ERR_INVALID_UTF8:          return "invalid UTF-8 or disallowed control bytes";
        case TRIPI_AUDIO_ERR_TEXT_TOO_LONG:         return "TTS text empty or exceeds maximum byte length";
        case TRIPI_AUDIO_ERR_UNKNOWN_VOICE:         return "unknown or unverified TTS voice";
        case TRIPI_AUDIO_ERR_INVALID_SPEED:         return "TTS speed must be finite and in [0.25, 4.0]";
        case TRIPI_AUDIO_ERR_BACKEND_FAILED:        return "audio backend callback failed";
        case TRIPI_AUDIO_ERR_OOM:                   return "out of memory";
        default:                                    return "unknown audio error";
    }
}

bool tripi_audio_is_valid_sha256_hex(const char *hex) {
    if (!hex) return false;
    bool any_nonzero = false;
    for (size_t i = 0; i < 64u; i++) {
        unsigned char c = (unsigned char)hex[i];
        if (c == '\0') return false;
        bool is_hex = (c >= '0' && c <= '9') ||
                      (c >= 'a' && c <= 'f') ||
                      (c >= 'A' && c <= 'F');
        if (!is_hex) return false;
        if (c != '0') any_nonzero = true;
    }
    if (hex[64] != '\0') return false;
    return any_nonzero;
}

TriPiAudioError tripi_audio_compute_rtf(double wall_seconds,
                                        double audio_seconds,
                                        double *out_rtf) {
    if (!out_rtf) return TRIPI_AUDIO_ERR_INVALID_ARG;
    if (!isfinite(wall_seconds) || !isfinite(audio_seconds) ||
        wall_seconds < 0.0 || audio_seconds <= 0.0) {
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    double rtf = wall_seconds / audio_seconds;
    if (!isfinite(rtf)) return TRIPI_AUDIO_ERR_INVALID_ARG;
    *out_rtf = rtf;
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * Separate ASR & TTS Verified-Checkpoint Capability Contracts
 * ============================================================================ */

void tripi_audio_asr_capability_init(TriPiAsrCapability *cap) {
    if (!cap) return;
    memset(cap, 0, sizeof(*cap));
    cap->verified             = false;
    cap->supports_translation = false;
    cap->supports_timestamps  = false;
    cap->target_sample_rate   = TRIPI_AUDIO_ASR_TARGET_SR;
    cap->n_mels               = TRIPI_AUDIO_ASR_MEL_BINS_80;
    cap->max_duration_s       = TRIPI_AUDIO_ASR_DEFAULT_MAX_DUR_S;
    cap->max_sample_rate      = TRIPI_AUDIO_MAX_SAMPLE_RATE;
    cap->max_output_bytes     = TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
}

void tripi_audio_tts_capability_init(TriPiTtsCapability *cap) {
    if (!cap) return;
    memset(cap, 0, sizeof(*cap));
    cap->verified           = false;
    cap->output_sample_rate = TRIPI_AUDIO_TTS_DEFAULT_SR;
    cap->max_text_bytes     = TRIPI_AUDIO_TTS_DEFAULT_MAX_TEXT;
    cap->max_duration_s     = TRIPI_AUDIO_TTS_DEFAULT_MAX_DUR_S;
    cap->max_output_bytes   = TRIPI_AUDIO_TTS_DEFAULT_MAX_BYTES;
    cap->n_voices           = 0;
}

static bool valid_id_token(const char *s, size_t max_len) {
    if (!s || s[0] == '\0') return false;
    size_t n = 0;
    while (s[n] != '\0') {
        unsigned char c = (unsigned char)s[n];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
        if (!ok) return false;
        n++;
        if (n >= max_len) return false;
    }
    return n > 0;
}

TriPiAudioError tripi_audio_tts_register_voice(TriPiTtsCapability *cap,
                                               const char *voice_id,
                                               const char *language,
                                               const char *asset_sha256,
                                               uint32_t sample_rate,
                                               bool verified,
                                               char *err,
                                               size_t err_cap) {
    if (!cap || !voice_id || !language || !asset_sha256) {
        set_err(err, err_cap, "null argument to voice registration");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (!valid_id_token(voice_id, TRIPI_AUDIO_VOICE_ID_MAX)) {
        set_err(err, err_cap, "invalid voice_id '%s'", voice_id);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (!valid_id_token(language, TRIPI_AUDIO_LANG_MAX)) {
        set_err(err, err_cap, "invalid voice language '%s'", language);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (sample_rate < TRIPI_AUDIO_MIN_SAMPLE_RATE || sample_rate > TRIPI_AUDIO_MAX_SAMPLE_RATE) {
        set_err(err, err_cap, "voice sample_rate %u outside [%u, %u]",
                sample_rate, TRIPI_AUDIO_MIN_SAMPLE_RATE, TRIPI_AUDIO_MAX_SAMPLE_RATE);
        return TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT;
    }
    if (verified && !tripi_audio_is_valid_sha256_hex(asset_sha256)) {
        set_err(err, err_cap, "verified voice '%s' requires valid 64-hex SHA-256", voice_id);
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    for (size_t i = 0; i < cap->n_voices; i++) {
        if (strcmp(cap->voices[i].voice_id, voice_id) == 0) {
            set_err(err, err_cap, "duplicate voice_id '%s'", voice_id);
            return TRIPI_AUDIO_ERR_INVALID_ARG;
        }
    }
    if (cap->n_voices >= TRIPI_AUDIO_MAX_VOICES) {
        set_err(err, err_cap, "voice registry full (max %u)", TRIPI_AUDIO_MAX_VOICES);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    TriPiTtsVoiceAsset *v = &cap->voices[cap->n_voices++];
    memset(v, 0, sizeof(*v));
    snprintf(v->voice_id, sizeof(v->voice_id), "%s", voice_id);
    snprintf(v->language, sizeof(v->language), "%s", language);
    if (tripi_audio_is_valid_sha256_hex(asset_sha256)) {
        memcpy(v->asset_sha256, asset_sha256, 65u);
    }
    v->sample_rate = sample_rate;
    v->verified    = verified;
    return TRIPI_AUDIO_OK;
}

const TriPiTtsVoiceAsset *tripi_audio_tts_find_verified_voice(
    const TriPiTtsCapability *cap,
    const char *voice_id) {
    if (!cap || !voice_id || voice_id[0] == '\0') return NULL;
    for (size_t i = 0; i < cap->n_voices && i < TRIPI_AUDIO_MAX_VOICES; i++) {
        const TriPiTtsVoiceAsset *v = &cap->voices[i];
        if (strcmp(v->voice_id, voice_id) == 0) {
            if (v->verified && tripi_audio_is_valid_sha256_hex(v->asset_sha256)) {
                return v;
            }
            return NULL;
        }
    }
    return NULL;
}

TriPiAudioError tripi_audio_asr_route_allowed(const TriPiAsrCapability *cap,
                                              bool is_translation,
                                              char *err,
                                              size_t err_cap) {
    if (!cap || !cap->verified) {
        set_err(err, err_cap, "ASR checkpoint is not verified; /v1/audio/%s refused fail-closed",
                is_translation ? "translations" : "transcriptions");
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    if (cap->model_id[0] == '\0' || !tripi_audio_is_valid_sha256_hex(cap->checkpoint_sha256)) {
        set_err(err, err_cap, "ASR capability missing model_id or valid 64-hex checkpoint_sha256");
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    if (is_translation && !cap->supports_translation) {
        set_err(err, err_cap, "ASR model '%s' is not verified for /v1/audio/translations",
                cap->model_id);
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    if (cap->target_sample_rate < TRIPI_AUDIO_MIN_SAMPLE_RATE ||
        cap->target_sample_rate > TRIPI_AUDIO_MAX_SAMPLE_RATE) {
        set_err(err, err_cap, "ASR target_sample_rate %u out of range", cap->target_sample_rate);
        return TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT;
    }
    if (cap->n_mels != TRIPI_AUDIO_ASR_MEL_BINS_80 &&
        cap->n_mels != TRIPI_AUDIO_ASR_MEL_BINS_128) {
        set_err(err, err_cap, "ASR n_mels must be 80 or 128 (got %u)", cap->n_mels);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (cap->max_duration_s == 0u || cap->max_duration_s > TRIPI_AUDIO_ASR_HARD_MAX_DUR_S) {
        set_err(err, err_cap, "ASR max_duration_s %u exceeds hard cap %us",
                cap->max_duration_s, TRIPI_AUDIO_ASR_HARD_MAX_DUR_S);
        return TRIPI_AUDIO_ERR_DURATION_LIMIT;
    }
    return TRIPI_AUDIO_OK;
}

TriPiAudioError tripi_audio_tts_route_allowed(const TriPiTtsCapability *cap,
                                              char *err,
                                              size_t err_cap) {
    if (!cap || !cap->verified) {
        set_err(err, err_cap, "TTS checkpoint is not verified; /v1/audio/speech refused fail-closed");
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    if (cap->model_id[0] == '\0' || !tripi_audio_is_valid_sha256_hex(cap->checkpoint_sha256)) {
        set_err(err, err_cap, "TTS capability missing model_id or valid 64-hex checkpoint_sha256");
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    if (cap->output_sample_rate < TRIPI_AUDIO_MIN_SAMPLE_RATE ||
        cap->output_sample_rate > TRIPI_AUDIO_MAX_SAMPLE_RATE) {
        set_err(err, err_cap, "TTS output_sample_rate %u out of range", cap->output_sample_rate);
        return TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT;
    }
    if (cap->max_text_bytes == 0u || cap->max_text_bytes > TRIPI_AUDIO_TTS_HARD_MAX_TEXT) {
        set_err(err, err_cap, "TTS max_text_bytes %u exceeds hard cap %u",
                cap->max_text_bytes, TRIPI_AUDIO_TTS_HARD_MAX_TEXT);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (cap->max_duration_s == 0u || cap->max_duration_s > TRIPI_AUDIO_TTS_HARD_MAX_DUR_S) {
        set_err(err, err_cap, "TTS max_duration_s %u exceeds hard cap %us",
                cap->max_duration_s, TRIPI_AUDIO_TTS_HARD_MAX_DUR_S);
        return TRIPI_AUDIO_ERR_DURATION_LIMIT;
    }
    bool has_verified_voice = false;
    for (size_t i = 0; i < cap->n_voices && i < TRIPI_AUDIO_MAX_VOICES; i++) {
        if (cap->voices[i].verified &&
            tripi_audio_is_valid_sha256_hex(cap->voices[i].asset_sha256)) {
            has_verified_voice = true;
            break;
        }
    }
    if (!has_verified_voice) {
        set_err(err, err_cap, "TTS capability '%s' has no verified voice assets", cap->model_id);
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    return TRIPI_AUDIO_OK;
}

uint32_t tripi_audio_advertised_endpoints(const TriPiAsrCapability *asr_cap,
                                          const TriPiTtsCapability *tts_cap) {
    uint32_t mask = TRIPI_AUDIO_EP_NONE;
    if (tripi_audio_asr_route_allowed(asr_cap, false, NULL, 0) == TRIPI_AUDIO_OK) {
        mask |= TRIPI_AUDIO_EP_TRANSCRIPTIONS;
        if (tripi_audio_asr_route_allowed(asr_cap, true, NULL, 0) == TRIPI_AUDIO_OK) {
            mask |= TRIPI_AUDIO_EP_TRANSLATIONS;
        }
    }
    if (tripi_audio_tts_route_allowed(tts_cap, NULL, 0) == TRIPI_AUDIO_OK) {
        mask |= TRIPI_AUDIO_EP_SPEECH;
    }
    return mask;
}

/* ============================================================================
 * X7-A: Strict WAV Parser (PCM16 / IEEE float32)
 * ============================================================================ */

void tripi_audio_wav_limits_default(TriPiWavLimits *limits) {
    if (!limits) return;
    limits->min_sample_rate  = TRIPI_AUDIO_MIN_SAMPLE_RATE;
    limits->max_sample_rate  = TRIPI_AUDIO_MAX_SAMPLE_RATE;
    limits->max_channels     = (uint16_t)TRIPI_AUDIO_MAX_CHANNELS;
    limits->max_duration_s   = TRIPI_AUDIO_ASR_DEFAULT_MAX_DUR_S;
    limits->max_output_bytes = TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
}

void tripi_audio_pcm_free(TriPiAudioPcmBuffer *pcm) {
    if (!pcm) return;
    free(pcm->samples);
    memset(pcm, 0, sizeof(*pcm));
}

static const uint8_t k_wav_guid_pcm[16] = {
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71
};

static const uint8_t k_wav_guid_ieee_float[16] = {
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71
};

TriPiAudioError tripi_audio_wav_parse(const uint8_t *wav_bytes,
                                      size_t wav_len,
                                      const TriPiWavLimits *limits,
                                      const TriPiAudioCancelToken *cancel,
                                      TriPiAudioPcmBuffer *out_pcm,
                                      char *err,
                                      size_t err_cap) {
    if (!out_pcm) {
        set_err(err, err_cap, "out_pcm is NULL");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_pcm, 0, sizeof(*out_pcm));

    if (tripi_audio_cancel_is_set(cancel)) {
        set_err(err, err_cap, "WAV decode cancelled");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }
    if (!wav_bytes || wav_len < 12u) {
        set_err(err, err_cap, "WAV buffer missing or shorter than 12-byte RIFF header");
        return TRIPI_AUDIO_ERR_CORRUPT_WAV;
    }

    TriPiWavLimits lim;
    if (limits) {
        lim = *limits;
    } else {
        tripi_audio_wav_limits_default(&lim);
    }
    if (lim.min_sample_rate < TRIPI_AUDIO_MIN_SAMPLE_RATE) {
        lim.min_sample_rate = TRIPI_AUDIO_MIN_SAMPLE_RATE;
    }
    if (lim.max_sample_rate == 0u || lim.max_sample_rate > TRIPI_AUDIO_MAX_SAMPLE_RATE) {
        lim.max_sample_rate = TRIPI_AUDIO_MAX_SAMPLE_RATE;
    }
    if (lim.max_channels == 0u || lim.max_channels > TRIPI_AUDIO_MAX_CHANNELS) {
        lim.max_channels = (uint16_t)TRIPI_AUDIO_MAX_CHANNELS;
    }
    if (lim.max_duration_s == 0u || lim.max_duration_s > TRIPI_AUDIO_ASR_HARD_MAX_DUR_S) {
        lim.max_duration_s = TRIPI_AUDIO_ASR_HARD_MAX_DUR_S;
    }
    if (lim.max_output_bytes == 0u) {
        lim.max_output_bytes = TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
    }

    if (memcmp(wav_bytes, "RIFF", 4) != 0 || memcmp(wav_bytes + 8, "WAVE", 4) != 0) {
        set_err(err, err_cap, "missing RIFF/WAVE magic");
        return TRIPI_AUDIO_ERR_CORRUPT_WAV;
    }

    uint32_t riff_size = rd_u32_le(wav_bytes + 4);
    if (riff_size < 4u || (size_t)riff_size > wav_len - 8u) {
        set_err(err, err_cap, "RIFF size %u inconsistent with buffer length %zu", riff_size, wav_len);
        return TRIPI_AUDIO_ERR_CORRUPT_WAV;
    }
    size_t riff_end = 8u + (size_t)riff_size;

    bool     has_fmt  = false;
    bool     has_data = false;
    uint16_t eff_fmt  = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t block_align = 0;
    uint16_t bits_per_sample = 0;
    size_t   data_off = 0;
    size_t   data_size = 0;

    size_t pos = 12u;
    while (pos < riff_end) {
        if (riff_end - pos < 8u) {
            set_err(err, err_cap, "truncated WAV subchunk header at offset %zu", pos);
            return TRIPI_AUDIO_ERR_CORRUPT_WAV;
        }
        const uint8_t *cid = wav_bytes + pos;
        uint32_t csize = rd_u32_le(wav_bytes + pos + 4);
        size_t payload_off = pos + 8u;
        if ((size_t)csize > riff_end - payload_off) {
            set_err(err, err_cap, "truncated WAV subchunk payload (need %u, have %zu)",
                    csize, riff_end - payload_off);
            return TRIPI_AUDIO_ERR_CORRUPT_WAV;
        }

        if (memcmp(cid, "fmt ", 4) == 0) {
            if (has_fmt) {
                set_err(err, err_cap, "duplicate fmt chunk in WAV");
                return TRIPI_AUDIO_ERR_CORRUPT_WAV;
            }
            if (csize < 16u) {
                set_err(err, err_cap, "fmt chunk too short (%u < 16)", csize);
                return TRIPI_AUDIO_ERR_CORRUPT_WAV;
            }
            const uint8_t *fp = wav_bytes + payload_off;
            uint16_t audio_fmt = rd_u16_le(fp + 0);
            channels           = rd_u16_le(fp + 2);
            sample_rate        = rd_u32_le(fp + 4);
            uint32_t byte_rate = rd_u32_le(fp + 8);
            block_align        = rd_u16_le(fp + 12);
            bits_per_sample    = rd_u16_le(fp + 14);

            if (audio_fmt == 0xFFFEu) {
                if (csize < 40u) {
                    set_err(err, err_cap, "WAVE_FORMAT_EXTENSIBLE fmt chunk too short (%u < 40)", csize);
                    return TRIPI_AUDIO_ERR_CORRUPT_WAV;
                }
                uint16_t cb_size = rd_u16_le(fp + 16);
                if (cb_size < 22u) {
                    set_err(err, err_cap, "WAVE_FORMAT_EXTENSIBLE cbSize < 22");
                    return TRIPI_AUDIO_ERR_CORRUPT_WAV;
                }
                if (memcmp(fp + 24, k_wav_guid_pcm, 16) == 0) {
                    eff_fmt = 1u;
                } else if (memcmp(fp + 24, k_wav_guid_ieee_float, 16) == 0) {
                    eff_fmt = 3u;
                } else {
                    set_err(err, err_cap, "unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID");
                    return TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT;
                }
            } else if (audio_fmt == 1u || audio_fmt == 3u) {
                eff_fmt = audio_fmt;
            } else {
                set_err(err, err_cap, "unsupported WAV audio format tag 0x%04x", audio_fmt);
                return TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT;
            }

            if ((eff_fmt == 1u && bits_per_sample != 16u) ||
                (eff_fmt == 3u && bits_per_sample != 32u)) {
                set_err(err, err_cap, "unsupported WAV bit depth %u for format %u",
                        bits_per_sample, eff_fmt);
                return TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT;
            }
            if (channels == 0u || channels > lim.max_channels) {
                set_err(err, err_cap, "WAV channel count %u outside [1, %u]",
                        channels, lim.max_channels);
                return TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT;
            }
            if (sample_rate < lim.min_sample_rate || sample_rate > lim.max_sample_rate) {
                set_err(err, err_cap, "WAV sample rate %u outside [%u, %u]",
                        sample_rate, lim.min_sample_rate, lim.max_sample_rate);
                return TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT;
            }

            uint32_t expected_align = (uint32_t)channels * (uint32_t)(bits_per_sample / 8u);
            if ((uint32_t)block_align != expected_align) {
                set_err(err, err_cap, "WAV block_align %u != expected %u", block_align, expected_align);
                return TRIPI_AUDIO_ERR_CORRUPT_WAV;
            }
            uint64_t expected_br = (uint64_t)sample_rate * (uint64_t)expected_align;
            if ((uint64_t)byte_rate != expected_br) {
                set_err(err, err_cap, "WAV byte_rate %u != expected %llu",
                        byte_rate, (unsigned long long)expected_br);
                return TRIPI_AUDIO_ERR_CORRUPT_WAV;
            }
            has_fmt = true;
        } else if (memcmp(cid, "data", 4) == 0) {
            if (has_data) {
                set_err(err, err_cap, "duplicate data chunk in WAV");
                return TRIPI_AUDIO_ERR_CORRUPT_WAV;
            }
            data_off  = payload_off;
            data_size = (size_t)csize;
            has_data  = true;
        }

        size_t pad = ((size_t)csize & 1u);
        size_t adv = 0;
        if (!sz_add(payload_off, (size_t)csize, &adv)) {
            set_err(err, err_cap, "WAV offset overflow");
            return TRIPI_AUDIO_ERR_CORRUPT_WAV;
        }
        if (pad && adv < riff_end) {
            adv += 1u;
        }
        pos = adv;
    }

    if (!has_fmt || !has_data) {
        set_err(err, err_cap, "WAV missing required %s chunk", !has_fmt ? "fmt" : "data");
        return TRIPI_AUDIO_ERR_CORRUPT_WAV;
    }
    if (data_size == 0u || (data_size % (size_t)block_align) != 0u) {
        set_err(err, err_cap, "WAV data size %zu empty or not a multiple of block_align %u",
                data_size, block_align);
        return TRIPI_AUDIO_ERR_CORRUPT_WAV;
    }

    size_t n_frames = data_size / (size_t)block_align;
    uint64_t max_frames = (uint64_t)lim.max_duration_s * (uint64_t)sample_rate;
    if ((uint64_t)n_frames > max_frames) {
        set_err(err, err_cap, "WAV duration %.2fs exceeds max %us",
                (double)n_frames / (double)sample_rate, lim.max_duration_s);
        return TRIPI_AUDIO_ERR_DURATION_LIMIT;
    }

    size_t out_bytes = 0;
    if (!sz_mul(n_frames, sizeof(float), &out_bytes) || out_bytes > lim.max_output_bytes) {
        set_err(err, err_cap, "decoded mono PCM buffer (%zu bytes) exceeds limit %zu",
                out_bytes, lim.max_output_bytes);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    float *mono = (float *)malloc(out_bytes);
    if (!mono) {
        set_err(err, err_cap, "failed to allocate %zu bytes for PCM decode", out_bytes);
        return TRIPI_AUDIO_ERR_OOM;
    }

    const uint8_t *dp = wav_bytes + data_off;
    double inv_ch = 1.0 / (double)channels;
    for (size_t f = 0; f < n_frames; f++) {
        if ((f & 4095u) == 0u && tripi_audio_cancel_is_set(cancel)) {
            free(mono);
            set_err(err, err_cap, "WAV decode cancelled at frame %zu", f);
            return TRIPI_AUDIO_ERR_CANCELLED;
        }
        double acc = 0.0;
        if (eff_fmt == 1u) {
            for (uint16_t ch = 0; ch < channels; ch++) {
                int16_t s = rd_i16_le(dp);
                dp += 2;
                acc += (double)s / 32768.0;
            }
        } else {
            for (uint16_t ch = 0; ch < channels; ch++) {
                float s = rd_f32_le(dp);
                dp += 4;
                if (!isfinite(s)) {
                    free(mono);
                    set_err(err, err_cap, "non-finite IEEE float32 sample at frame %zu", f);
                    return TRIPI_AUDIO_ERR_CORRUPT_WAV;
                }
                if (s > 1.0f) s = 1.0f;
                if (s < -1.0f) s = -1.0f;
                acc += (double)s;
            }
        }
        float v = (float)(acc * inv_ch);
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        mono[f] = v;
    }

    out_pcm->samples              = mono;
    out_pcm->n_samples            = n_frames;
    out_pcm->sample_rate          = sample_rate;
    out_pcm->orig_channels        = channels;
    out_pcm->orig_bits_per_sample = bits_per_sample;
    out_pcm->orig_audio_format    = eff_fmt;
    out_pcm->duration_s           = (double)n_frames / (double)sample_rate;
    tripi_sha256_bytes_hex(wav_bytes, wav_len, out_pcm->wav_sha256);
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * X7-A: Polyphase Windowed-Sinc / Linear Resampler
 * ============================================================================ */

TriPiAudioError tripi_audio_resample_mono(const float *src_samples,
                                          size_t src_len,
                                          uint32_t src_sr,
                                          uint32_t dst_sr,
                                          TriPiAudioResampleMode mode,
                                          size_t max_output_bytes,
                                          const TriPiAudioCancelToken *cancel,
                                          TriPiAudioPcmBuffer *out_pcm,
                                          char *err,
                                          size_t err_cap) {
    if (!out_pcm) {
        set_err(err, err_cap, "out_pcm is NULL");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_pcm, 0, sizeof(*out_pcm));

    if (tripi_audio_cancel_is_set(cancel)) {
        set_err(err, err_cap, "resampling cancelled");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }
    if (!src_samples || src_len == 0u) {
        set_err(err, err_cap, "empty input samples for resampler");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (src_sr < TRIPI_AUDIO_MIN_SAMPLE_RATE || src_sr > TRIPI_AUDIO_MAX_SAMPLE_RATE ||
        dst_sr < TRIPI_AUDIO_MIN_SAMPLE_RATE || dst_sr > TRIPI_AUDIO_MAX_SAMPLE_RATE) {
        set_err(err, err_cap, "resampler sample rate %u -> %u out of [%u, %u]",
                src_sr, dst_sr, TRIPI_AUDIO_MIN_SAMPLE_RATE, TRIPI_AUDIO_MAX_SAMPLE_RATE);
        return TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT;
    }
    if (max_output_bytes == 0u) {
        max_output_bytes = TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
    }

    size_t dst_len = 0;
    if (src_sr == dst_sr) {
        dst_len = src_len;
    } else {
        double scaled = ((double)src_len * (double)dst_sr) / (double)src_sr;
        if (!isfinite(scaled) || scaled < 0.0 || scaled > (double)(SIZE_MAX / sizeof(float))) {
            set_err(err, err_cap, "resampled length overflow");
            return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
        }
        dst_len = (size_t)llround(scaled);
        if (dst_len == 0u) dst_len = 1u;
    }

    size_t out_bytes = 0;
    if (!sz_mul(dst_len, sizeof(float), &out_bytes) || out_bytes > max_output_bytes) {
        set_err(err, err_cap, "resampled output (%zu bytes) exceeds limit %zu",
                out_bytes, max_output_bytes);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    float *dst = (float *)malloc(out_bytes);
    if (!dst) {
        set_err(err, err_cap, "failed to allocate %zu bytes for resampler", out_bytes);
        return TRIPI_AUDIO_ERR_OOM;
    }

    if (src_sr == dst_sr) {
        memcpy(dst, src_samples, out_bytes);
    } else if (mode == TRIPI_AUDIO_RESAMPLE_LINEAR) {
        double ratio = (double)src_sr / (double)dst_sr;
        for (size_t i = 0; i < dst_len; i++) {
            if ((i & 4095u) == 0u && tripi_audio_cancel_is_set(cancel)) {
                free(dst);
                set_err(err, err_cap, "linear resample cancelled");
                return TRIPI_AUDIO_ERR_CANCELLED;
            }
            double pos = (double)i * ratio;
            size_t idx0 = (pos <= 0.0) ? 0u : (size_t)floor(pos);
            if (idx0 >= src_len - 1u) {
                dst[i] = src_samples[src_len - 1u];
            } else {
                double frac = pos - (double)idx0;
                dst[i] = (float)((1.0 - frac) * (double)src_samples[idx0] +
                                 frac * (double)src_samples[idx0 + 1u]);
            }
        }
    } else {
        /* Anti-aliased Blackman-windowed sinc resampler */
        double ratio = (double)src_sr / (double)dst_sr;
        double scale = (dst_sr < src_sr) ? ((double)dst_sr / (double)src_sr) : 1.0;
        double cutoff = (dst_sr < src_sr) ? (scale * 0.96) : 1.0;
        int half_lobes = 8;
        int radius = (int)ceil((double)half_lobes / scale);
        if (radius < 8) radius = 8;
        if (radius > 64) radius = 64;
        double inv_radius = 1.0 / (double)radius;

        for (size_t i = 0; i < dst_len; i++) {
            if ((i & 1023u) == 0u && tripi_audio_cancel_is_set(cancel)) {
                free(dst);
                set_err(err, err_cap, "sinc resample cancelled");
                return TRIPI_AUDIO_ERR_CANCELLED;
            }
            double pos = (double)i * ratio;
            int64_t center = (int64_t)floor(pos);
            double num = 0.0;
            double den = 0.0;
            int64_t j_start = center - (int64_t)radius;
            int64_t j_end   = center + (int64_t)radius;

            for (int64_t j = j_start; j <= j_end; j++) {
                double dx = (double)j - pos;
                double u  = dx * inv_radius;
                if (u < -1.0 || u > 1.0) continue;
                double w = 0.42 + 0.5 * cos(TRIPI_AUDIO_PI * u) +
                           0.08 * cos(2.0 * TRIPI_AUDIO_PI * u);
                double x = dx * cutoff;
                double s = (fabs(x) < 1e-12)
                               ? 1.0
                               : (sin(TRIPI_AUDIO_PI * x) / (TRIPI_AUDIO_PI * x));
                double coeff = w * s;
                size_t clamped_j = 0;
                if (j <= 0) {
                    clamped_j = 0;
                } else if ((uint64_t)j >= (uint64_t)src_len) {
                    clamped_j = src_len - 1u;
                } else {
                    clamped_j = (size_t)j;
                }
                num += coeff * (double)src_samples[clamped_j];
                den += coeff;
            }
            double v = (fabs(den) > 1e-12) ? (num / den) : 0.0;
            if (v > 1.0) v = 1.0;
            if (v < -1.0) v = -1.0;
            dst[i] = (float)v;
        }
    }

    out_pcm->samples              = dst;
    out_pcm->n_samples            = dst_len;
    out_pcm->sample_rate          = dst_sr;
    out_pcm->orig_channels        = 1u;
    out_pcm->orig_bits_per_sample = 32u;
    out_pcm->orig_audio_format    = 3u;
    out_pcm->duration_s           = (double)dst_len / (double)dst_sr;
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * X7-A: Hann-Windowed STFT (Exact Radix-2 + Bluestein FFT) + Mel Filterbank
 * ============================================================================ */

static void fft_radix2(double *re, double *im, size_t n, bool inverse) {
    /* Bit-reversal permutation */
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    double dir = inverse ? 1.0 : -1.0;
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = dir * 2.0 * TRIPI_AUDIO_PI / (double)len;
        double wlen_r = cos(ang);
        double wlen_i = sin(ang);
        size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            double wr = 1.0;
            double wi = 0.0;
            for (size_t j = 0; j < half; j++) {
                double ur = re[i + j];
                double ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j]        = ur + vr;
                im[i + j]        = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }

    if (inverse) {
        double inv_n = 1.0 / (double)n;
        for (size_t i = 0; i < n; i++) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

static bool is_power_of_two(size_t n) {
    return n > 0u && (n & (n - 1u)) == 0u;
}

static size_t next_power_of_two(size_t n) {
    size_t p = 1u;
    while (p < n) p <<= 1;
    return p;
}

/* Slaney Mel scale (matching Whisper / librosa htk=False) */
static double slaney_hz_to_mel(double hz) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (hz < min_log_hz) return hz / f_sp;
    return min_log_mel + log(hz / min_log_hz) / logstep;
}

static double slaney_mel_to_hz(double mel) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (mel < min_log_mel) return mel * f_sp;
    return min_log_hz * exp(logstep * (mel - min_log_mel));
}

void tripi_audio_mel_config_default(TriPiMelConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate        = TRIPI_AUDIO_ASR_TARGET_SR;
    cfg->n_fft              = TRIPI_AUDIO_ASR_DEFAULT_N_FFT;
    cfg->hop_length         = TRIPI_AUDIO_ASR_DEFAULT_HOP;
    cfg->n_mels             = TRIPI_AUDIO_ASR_MEL_BINS_80;
    cfg->f_min_hz           = 0.0;
    cfg->f_max_hz           = 0.0; /* -> sample_rate / 2.0 */
    cfg->whisper_clamp_norm = false;
    cfg->max_output_bytes   = TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
}

void tripi_audio_log_mel_free(TriPiLogMelSpec *spec) {
    if (!spec) return;
    free(spec->data);
    memset(spec, 0, sizeof(*spec));
}

int32_t tripi_audio_hz_to_mel_bin(double freq_hz, const TriPiMelConfig *cfg) {
    if (!cfg || !isfinite(freq_hz) || freq_hz < 0.0 || cfg->n_mels == 0u ||
        cfg->sample_rate == 0u) {
        return -1;
    }
    double f_min = cfg->f_min_hz;
    double f_max = (cfg->f_max_hz > 0.0) ? cfg->f_max_hz : ((double)cfg->sample_rate * 0.5);
    if (f_min < 0.0 || f_max <= f_min || freq_hz < f_min || freq_hz > f_max) return -1;

    double m_min = slaney_hz_to_mel(f_min);
    double m_max = slaney_hz_to_mel(f_max);
    double m_val = slaney_hz_to_mel(freq_hz);
    /* Filter centers are at indices 1..n_mels of (n_mels + 2) uniform mel points */
    double pos = ((m_val - m_min) / (m_max - m_min)) * (double)(cfg->n_mels + 1u) - 1.0;
    long idx = lround(pos);
    if (idx < 0) idx = 0;
    if ((uint32_t)idx >= cfg->n_mels) idx = (long)(cfg->n_mels - 1u);
    return (int32_t)idx;
}

TriPiAudioError tripi_audio_extract_log_mel(const float *samples,
                                            size_t n_samples,
                                            const TriPiMelConfig *cfg,
                                            const TriPiAudioCancelToken *cancel,
                                            TriPiLogMelSpec *out_spec,
                                            char *err,
                                            size_t err_cap) {
    if (!out_spec) {
        set_err(err, err_cap, "out_spec is NULL");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_spec, 0, sizeof(*out_spec));

    if (tripi_audio_cancel_is_set(cancel)) {
        set_err(err, err_cap, "log-mel extraction cancelled");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }
    if (!samples || n_samples == 0u) {
        set_err(err, err_cap, "empty samples for log-mel extraction");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }

    TriPiMelConfig c;
    if (cfg) {
        c = *cfg;
    } else {
        tripi_audio_mel_config_default(&c);
    }
    if (c.sample_rate < TRIPI_AUDIO_MIN_SAMPLE_RATE || c.sample_rate > TRIPI_AUDIO_MAX_SAMPLE_RATE) {
        set_err(err, err_cap, "log-mel sample_rate %u out of range", c.sample_rate);
        return TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT;
    }
    if (c.n_fft < 64u || c.n_fft > 2048u) {
        set_err(err, err_cap, "n_fft %u outside [64, 2048]", c.n_fft);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (c.hop_length == 0u || c.hop_length > c.n_fft) {
        set_err(err, err_cap, "hop_length %u outside [1, %u]", c.hop_length, c.n_fft);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (c.n_mels != TRIPI_AUDIO_ASR_MEL_BINS_80 && c.n_mels != TRIPI_AUDIO_ASR_MEL_BINS_128) {
        set_err(err, err_cap, "n_mels must be 80 or 128 (got %u)", c.n_mels);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    double f_min = c.f_min_hz;
    double f_max = (c.f_max_hz > 0.0) ? c.f_max_hz : ((double)c.sample_rate * 0.5);
    if (!isfinite(f_min) || !isfinite(f_max) || f_min < 0.0 ||
        f_max <= f_min || f_max > (double)c.sample_rate * 0.5 + 1e-6) {
        set_err(err, err_cap, "invalid Mel frequency bounds [%.2f, %.2f]", f_min, f_max);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (c.max_output_bytes == 0u) {
        c.max_output_bytes = TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
    }

    size_t n_frames_sz = (n_samples <= (size_t)c.n_fft)
                             ? 1u
                             : (1u + (n_samples - (size_t)c.n_fft) / (size_t)c.hop_length);
    if (n_frames_sz > (size_t)UINT32_MAX) {
        set_err(err, err_cap, "frame count exceeds uint32");
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    size_t total_elems = 0;
    size_t out_bytes = 0;
    if (!sz_mul((size_t)c.n_mels, n_frames_sz, &total_elems) ||
        !sz_mul(total_elems, sizeof(float), &out_bytes) ||
        out_bytes > c.max_output_bytes) {
        set_err(err, err_cap, "log-mel buffer (%zu bytes) exceeds limit %zu",
                out_bytes, c.max_output_bytes);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    size_t n_fft  = (size_t)c.n_fft;
    size_t n_bins = n_fft / 2u + 1u;
    bool pow2 = is_power_of_two(n_fft);
    size_t m_fft = pow2 ? n_fft : next_power_of_two(2u * n_fft - 1u);

    /* Allocate workspace buffers cleanly so every error path frees everything. */
    float  *spec_data   = (float *)malloc(out_bytes);
    double *hann        = (double *)malloc(n_fft * sizeof(double));
    double *mel_fb      = (double *)calloc((size_t)c.n_mels * n_bins, sizeof(double));
    size_t *mel_k_start = (size_t *)calloc((size_t)c.n_mels, sizeof(size_t));
    size_t *mel_k_end   = (size_t *)calloc((size_t)c.n_mels, sizeof(size_t));
    double *fft_re      = (double *)calloc(m_fft, sizeof(double));
    double *fft_im      = (double *)calloc(m_fft, sizeof(double));
    double *power       = (double *)malloc(n_bins * sizeof(double));
    double *chirp_re    = pow2 ? NULL : (double *)calloc(n_fft, sizeof(double));
    double *chirp_im    = pow2 ? NULL : (double *)calloc(n_fft, sizeof(double));
    double *b_re        = pow2 ? NULL : (double *)calloc(m_fft, sizeof(double));
    double *b_im        = pow2 ? NULL : (double *)calloc(m_fft, sizeof(double));

    if (!spec_data || !hann || !mel_fb || !mel_k_start || !mel_k_end ||
        !fft_re || !fft_im || !power ||
        (!pow2 && (!chirp_re || !chirp_im || !b_re || !b_im))) {
        free(spec_data); free(hann); free(mel_fb); free(mel_k_start); free(mel_k_end);
        free(fft_re); free(fft_im); free(power);
        free(chirp_re); free(chirp_im); free(b_re); free(b_im);
        set_err(err, err_cap, "OOM allocating STFT/Mel workspace");
        return TRIPI_AUDIO_ERR_OOM;
    }

    /* Periodic Hann window */
    for (size_t n = 0; n < n_fft; n++) {
        hann[n] = 0.5 * (1.0 - cos(2.0 * TRIPI_AUDIO_PI * (double)n / (double)n_fft));
    }

    /* Precompute Bluestein chirps when n_fft is not a power of 2 (e.g. 400) */
    if (!pow2) {
        for (size_t n = 0; n < n_fft; n++) {
            double ang = TRIPI_AUDIO_PI * (double)(n * n) / (double)n_fft;
            chirp_re[n] = cos(ang);
            chirp_im[n] = -sin(ang);
        }
        b_re[0] = 1.0;
        b_im[0] = 0.0;
        for (size_t n = 1; n < n_fft; n++) {
            double ang = TRIPI_AUDIO_PI * (double)(n * n) / (double)n_fft;
            double cr = cos(ang);
            double ci = sin(ang);
            b_re[n] = cr;
            b_im[n] = ci;
            b_re[m_fft - n] = cr;
            b_im[m_fft - n] = ci;
        }
        fft_radix2(b_re, b_im, m_fft, false);
    }

    /* Build Slaney triangular Mel filterbank */
    double m_min = slaney_hz_to_mel(f_min);
    double m_max = slaney_hz_to_mel(f_max);
    double f_pts[TRIPI_AUDIO_ASR_MEL_BINS_128 + 2u];
    for (uint32_t i = 0; i < c.n_mels + 2u; i++) {
        double m = m_min + ((m_max - m_min) * (double)i) / (double)(c.n_mels + 1u);
        f_pts[i] = slaney_mel_to_hz(m);
    }
    double bin_hz = (double)c.sample_rate / (double)n_fft;
    for (uint32_t m = 0; m < c.n_mels; m++) {
        double f_left   = f_pts[m];
        double f_center = f_pts[m + 1u];
        double f_right  = f_pts[m + 2u];
        double enorm = (f_right > f_left) ? (2.0 / (f_right - f_left)) : 1.0;
        size_t ks = n_bins;
        size_t ke = 0;
        double *row = mel_fb + (size_t)m * n_bins;
        for (size_t k = 0; k < n_bins; k++) {
            double freq = (double)k * bin_hz;
            double lower = (f_center > f_left) ? ((freq - f_left) / (f_center - f_left)) : 0.0;
            double upper = (f_right > f_center) ? ((f_right - freq) / (f_right - f_center)) : 0.0;
            double w = lower < upper ? lower : upper;
            if (w > 0.0) {
                row[k] = w * enorm;
                if (k < ks) ks = k;
                ke = k + 1u;
            }
        }
        mel_k_start[m] = ks;
        mel_k_end[m]   = ke;
    }

    /* Frame-by-frame STFT + Mel projection */
    float global_min = 1e30f;
    float global_max = -1e30f;

    for (size_t t = 0; t < n_frames_sz; t++) {
        if ((t & 63u) == 0u && tripi_audio_cancel_is_set(cancel)) {
            free(spec_data); free(hann); free(mel_fb); free(mel_k_start); free(mel_k_end);
            free(fft_re); free(fft_im); free(power);
            free(chirp_re); free(chirp_im); free(b_re); free(b_im);
            set_err(err, err_cap, "log-mel cancelled at frame %zu", t);
            return TRIPI_AUDIO_ERR_CANCELLED;
        }

        size_t start = t * (size_t)c.hop_length;
        if (pow2) {
            for (size_t n = 0; n < n_fft; n++) {
                double s = (start + n < n_samples) ? (double)samples[start + n] : 0.0;
                fft_re[n] = s * hann[n];
                fft_im[n] = 0.0;
            }
            fft_radix2(fft_re, fft_im, n_fft, false);
            for (size_t k = 0; k < n_bins; k++) {
                power[k] = fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k];
            }
        } else {
            memset(fft_re, 0, m_fft * sizeof(double));
            memset(fft_im, 0, m_fft * sizeof(double));
            for (size_t n = 0; n < n_fft; n++) {
                double s = (start + n < n_samples) ? (double)samples[start + n] : 0.0;
                double xw = s * hann[n];
                fft_re[n] = xw * chirp_re[n];
                fft_im[n] = xw * chirp_im[n];
            }
            fft_radix2(fft_re, fft_im, m_fft, false);
            for (size_t i = 0; i < m_fft; i++) {
                double ar = fft_re[i];
                double ai = fft_im[i];
                fft_re[i] = ar * b_re[i] - ai * b_im[i];
                fft_im[i] = ar * b_im[i] + ai * b_re[i];
            }
            fft_radix2(fft_re, fft_im, m_fft, true);
            for (size_t k = 0; k < n_bins; k++) {
                double xr = fft_re[k] * chirp_re[k] - fft_im[k] * chirp_im[k];
                double xi = fft_re[k] * chirp_im[k] + fft_im[k] * chirp_re[k];
                power[k] = xr * xr + xi * xi;
            }
        }

        for (uint32_t m = 0; m < c.n_mels; m++) {
            double e = 0.0;
            const double *row = mel_fb + (size_t)m * n_bins;
            for (size_t k = mel_k_start[m]; k < mel_k_end[m]; k++) {
                e += row[k] * power[k];
            }
            if (!(e > 1e-10)) e = 1e-10;
            float lv = (float)log10(e);
            spec_data[(size_t)m * n_frames_sz + t] = lv;
            if (lv < global_min) global_min = lv;
            if (lv > global_max) global_max = lv;
        }
    }

    if (c.whisper_clamp_norm) {
        float floor_val = global_max - 8.0f;
        float nmin = 1e30f;
        float nmax = -1e30f;
        for (size_t i = 0; i < total_elems; i++) {
            float v = spec_data[i];
            if (v < floor_val) v = floor_val;
            v = (v + 4.0f) * 0.25f;
            spec_data[i] = v;
            if (v < nmin) nmin = v;
            if (v > nmax) nmax = v;
        }
        global_min = nmin;
        global_max = nmax;
    }

    free(hann); free(mel_fb); free(mel_k_start); free(mel_k_end);
    free(fft_re); free(fft_im); free(power);
    free(chirp_re); free(chirp_im); free(b_re); free(b_im);

    out_spec->data        = spec_data;
    out_spec->n_mels      = c.n_mels;
    out_spec->n_frames    = (uint32_t)n_frames_sz;
    out_spec->n_fft       = c.n_fft;
    out_spec->hop_length  = c.hop_length;
    out_spec->sample_rate = c.sample_rate;
    out_spec->min_val     = global_min;
    out_spec->max_val     = global_max;
    return TRIPI_AUDIO_OK;
}

/* Reflect index into [0, len - 1] matching PyTorch reflect padding. */
static size_t reflect_index(int64_t idx, size_t len) {
    if (len <= 1u) return 0u;
    int64_t n = (int64_t)len;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return (size_t)idx;
}

TriPiAudioError tripi_audio_extract_whisper_log_mel(const float *samples,
                                                    size_t n_samples,
                                                    uint32_t n_mels,
                                                    uint32_t target_frames,
                                                    const TriPiAudioCancelToken *cancel,
                                                    TriPiLogMelSpec *out_spec,
                                                    char *err,
                                                    size_t err_cap) {
    if (!out_spec) {
        set_err(err, err_cap, "out_spec is NULL");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_spec, 0, sizeof(*out_spec));
    if (tripi_audio_cancel_is_set(cancel)) {
        set_err(err, err_cap, "whisper log-mel cancelled");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }
    if (n_mels != TRIPI_AUDIO_ASR_MEL_BINS_80 && n_mels != TRIPI_AUDIO_ASR_MEL_BINS_128) {
        set_err(err, err_cap, "whisper n_mels must be 80 or 128 (got %u)", n_mels);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (target_frames == 0u) target_frames = 3000u;
    if (target_frames > 30000u) {
        set_err(err, err_cap, "whisper target_frames %u exceeds safety ceiling", target_frames);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    const size_t n_fft  = TRIPI_AUDIO_ASR_DEFAULT_N_FFT; /* 400 */
    const size_t hop    = TRIPI_AUDIO_ASR_DEFAULT_HOP;   /* 160 */
    const size_t pad    = n_fft / 2u;                    /* 200 */
    const size_t n_bins = n_fft / 2u + 1u;               /* 201 */
    const size_t n_frames_sz = (size_t)target_frames;
    const size_t target_samples = n_frames_sz * hop;     /* 480000 for 3000 frames */
    const size_t m_fft = next_power_of_two(2u * n_fft - 1u); /* 1024 */

    size_t total_elems = 0;
    size_t out_bytes   = 0;
    if (!sz_mul((size_t)n_mels, n_frames_sz, &total_elems) ||
        !sz_mul(total_elems, sizeof(float), &out_bytes) ||
        out_bytes > TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES) {
        set_err(err, err_cap, "whisper log-mel buffer exceeds ceiling");
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    float  *padded      = (float *)calloc(target_samples, sizeof(float));
    float  *spec_data   = (float *)malloc(out_bytes);
    double *hann        = (double *)malloc(n_fft * sizeof(double));
    double *mel_fb      = (double *)calloc((size_t)n_mels * n_bins, sizeof(double));
    size_t *mel_k_start = (size_t *)calloc((size_t)n_mels, sizeof(size_t));
    size_t *mel_k_end   = (size_t *)calloc((size_t)n_mels, sizeof(size_t));
    double *fft_re      = (double *)calloc(m_fft, sizeof(double));
    double *fft_im      = (double *)calloc(m_fft, sizeof(double));
    double *power       = (double *)malloc(n_bins * sizeof(double));
    double *chirp_re    = (double *)calloc(n_fft, sizeof(double));
    double *chirp_im    = (double *)calloc(n_fft, sizeof(double));
    double *b_re        = (double *)calloc(m_fft, sizeof(double));
    double *b_im        = (double *)calloc(m_fft, sizeof(double));

    if (!padded || !spec_data || !hann || !mel_fb || !mel_k_start || !mel_k_end ||
        !fft_re || !fft_im || !power || !chirp_re || !chirp_im || !b_re || !b_im) {
        free(padded); free(spec_data); free(hann); free(mel_fb); free(mel_k_start);
        free(mel_k_end); free(fft_re); free(fft_im); free(power);
        free(chirp_re); free(chirp_im); free(b_re); free(b_im);
        set_err(err, err_cap, "OOM allocating Whisper log-mel workspace");
        return TRIPI_AUDIO_ERR_OOM;
    }

    if (samples && n_samples > 0u) {
        size_t copy_n = n_samples < target_samples ? n_samples : target_samples;
        memcpy(padded, samples, copy_n * sizeof(float));
    }

    for (size_t n = 0; n < n_fft; n++) {
        hann[n] = 0.5 * (1.0 - cos(2.0 * TRIPI_AUDIO_PI * (double)n / (double)n_fft));
    }
    for (size_t n = 0; n < n_fft; n++) {
        double ang = TRIPI_AUDIO_PI * (double)(n * n) / (double)n_fft;
        chirp_re[n] = cos(ang);
        chirp_im[n] = -sin(ang);
    }
    b_re[0] = 1.0;
    b_im[0] = 0.0;
    for (size_t n = 1; n < n_fft; n++) {
        double ang = TRIPI_AUDIO_PI * (double)(n * n) / (double)n_fft;
        double cr = cos(ang);
        double ci = sin(ang);
        b_re[n] = cr;
        b_im[n] = ci;
        b_re[m_fft - n] = cr;
        b_im[m_fft - n] = ci;
    }
    fft_radix2(b_re, b_im, m_fft, false);

    double m_min = slaney_hz_to_mel(0.0);
    double m_max = slaney_hz_to_mel(8000.0);
    double f_pts[TRIPI_AUDIO_ASR_MEL_BINS_128 + 2u];
    for (uint32_t i = 0; i < n_mels + 2u; i++) {
        double m = m_min + ((m_max - m_min) * (double)i) / (double)(n_mels + 1u);
        f_pts[i] = slaney_mel_to_hz(m);
    }
    double bin_hz = (double)TRIPI_AUDIO_ASR_TARGET_SR / (double)n_fft;
    for (uint32_t m = 0; m < n_mels; m++) {
        double f_left   = f_pts[m];
        double f_center = f_pts[m + 1u];
        double f_right  = f_pts[m + 2u];
        double enorm = (f_right > f_left) ? (2.0 / (f_right - f_left)) : 1.0;
        size_t ks = n_bins;
        size_t ke = 0;
        double *row = mel_fb + (size_t)m * n_bins;
        for (size_t k = 0; k < n_bins; k++) {
            double freq = (double)k * bin_hz;
            double lower = (f_center > f_left) ? ((freq - f_left) / (f_center - f_left)) : 0.0;
            double upper = (f_right > f_center) ? ((f_right - freq) / (f_right - f_center)) : 0.0;
            double w = lower < upper ? lower : upper;
            if (w > 0.0) {
                row[k] = w * enorm;
                if (k < ks) ks = k;
                ke = k + 1u;
            }
        }
        mel_k_start[m] = ks;
        mel_k_end[m]   = ke;
    }

    float global_max = -1e30f;
    for (size_t t = 0; t < n_frames_sz; t++) {
        if ((t & 63u) == 0u && tripi_audio_cancel_is_set(cancel)) {
            free(padded); free(spec_data); free(hann); free(mel_fb); free(mel_k_start);
            free(mel_k_end); free(fft_re); free(fft_im); free(power);
            free(chirp_re); free(chirp_im); free(b_re); free(b_im);
            set_err(err, err_cap, "whisper log-mel cancelled at frame %zu", t);
            return TRIPI_AUDIO_ERR_CANCELLED;
        }
        int64_t center_start = (int64_t)(t * hop) - (int64_t)pad;
        memset(fft_re, 0, m_fft * sizeof(double));
        memset(fft_im, 0, m_fft * sizeof(double));
        for (size_t n = 0; n < n_fft; n++) {
            size_t si = reflect_index(center_start + (int64_t)n, target_samples);
            double xw = (double)padded[si] * hann[n];
            fft_re[n] = xw * chirp_re[n];
            fft_im[n] = xw * chirp_im[n];
        }
        fft_radix2(fft_re, fft_im, m_fft, false);
        for (size_t i = 0; i < m_fft; i++) {
            double ar = fft_re[i];
            double ai = fft_im[i];
            fft_re[i] = ar * b_re[i] - ai * b_im[i];
            fft_im[i] = ar * b_im[i] + ai * b_re[i];
        }
        fft_radix2(fft_re, fft_im, m_fft, true);
        for (size_t k = 0; k < n_bins; k++) {
            double xr = fft_re[k] * chirp_re[k] - fft_im[k] * chirp_im[k];
            double xi = fft_re[k] * chirp_im[k] + fft_im[k] * chirp_re[k];
            power[k] = xr * xr + xi * xi;
        }
        for (uint32_t m = 0; m < n_mels; m++) {
            double e = 0.0;
            const double *row = mel_fb + (size_t)m * n_bins;
            for (size_t k = mel_k_start[m]; k < mel_k_end[m]; k++) {
                e += row[k] * power[k];
            }
            if (!(e > 1e-10)) e = 1e-10;
            float lv = (float)log10(e);
            spec_data[(size_t)m * n_frames_sz + t] = lv;
            if (lv > global_max) global_max = lv;
        }
    }

    float floor_val = global_max - 8.0f;
    float nmin = 1e30f;
    float nmax = -1e30f;
    for (size_t i = 0; i < total_elems; i++) {
        float v = spec_data[i];
        if (v < floor_val) v = floor_val;
        v = (v + 4.0f) * 0.25f;
        spec_data[i] = v;
        if (v < nmin) nmin = v;
        if (v > nmax) nmax = v;
    }

    free(padded); free(hann); free(mel_fb); free(mel_k_start); free(mel_k_end);
    free(fft_re); free(fft_im); free(power);
    free(chirp_re); free(chirp_im); free(b_re); free(b_im);

    out_spec->data        = spec_data;
    out_spec->n_mels      = n_mels;
    out_spec->n_frames    = (uint32_t)n_frames_sz;
    out_spec->n_fft       = (uint32_t)n_fft;
    out_spec->hop_length  = (uint32_t)hop;
    out_spec->sample_rate = TRIPI_AUDIO_ASR_TARGET_SR;
    out_spec->min_val     = nmin;
    out_spec->max_val     = nmax;
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * X7-A: Bounded 30s ASR Segment Chunking
 * ============================================================================ */

TriPiAudioError tripi_audio_plan_asr_chunks(size_t total_samples,
                                            uint32_t sample_rate,
                                            uint32_t chunk_duration_s,
                                            uint32_t overlap_s,
                                            TriPiAsrChunk *out_chunks,
                                            size_t max_chunks,
                                            size_t *out_n_chunks,
                                            char *err,
                                            size_t err_cap) {
    if (!out_chunks || !out_n_chunks || max_chunks == 0u) {
        set_err(err, err_cap, "invalid output array for ASR chunk planner");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    *out_n_chunks = 0;

    if (total_samples == 0u) {
        set_err(err, err_cap, "total_samples must be > 0");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (sample_rate < TRIPI_AUDIO_MIN_SAMPLE_RATE || sample_rate > TRIPI_AUDIO_MAX_SAMPLE_RATE) {
        set_err(err, err_cap, "sample_rate %u out of bounds", sample_rate);
        return TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT;
    }
    if (chunk_duration_s == 0u || chunk_duration_s > TRIPI_AUDIO_ASR_MAX_CHUNK_S) {
        set_err(err, err_cap, "chunk_duration_s %u must be in [1, %u]",
                chunk_duration_s, TRIPI_AUDIO_ASR_MAX_CHUNK_S);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (overlap_s >= chunk_duration_s || (overlap_s * 2u > chunk_duration_s)) {
        set_err(err, err_cap, "overlap_s %u must be <= chunk_duration_s/2 (%u)",
                overlap_s, chunk_duration_s / 2u);
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    uint64_t max_total_samples = (uint64_t)TRIPI_AUDIO_ASR_HARD_MAX_DUR_S * (uint64_t)sample_rate;
    if ((uint64_t)total_samples > max_total_samples) {
        set_err(err, err_cap, "audio exceeds %us hard duration ceiling",
                TRIPI_AUDIO_ASR_HARD_MAX_DUR_S);
        return TRIPI_AUDIO_ERR_DURATION_LIMIT;
    }

    size_t win_samples  = (size_t)chunk_duration_s * (size_t)sample_rate;
    size_t ov_samples   = (size_t)overlap_s * (size_t)sample_rate;
    size_t step_samples = win_samples - ov_samples;
    size_t half_ov      = ov_samples / 2u;

    size_t count = 0;
    size_t start = 0;
    while (start < total_samples) {
        if (count >= max_chunks || count >= TRIPI_AUDIO_ASR_MAX_CHUNKS) {
            set_err(err, err_cap, "ASR chunk count exceeds capacity %zu", max_chunks);
            return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
        }
        size_t end = start + win_samples;
        if (end > total_samples) end = total_samples;

        TriPiAsrChunk *ch = &out_chunks[count];
        memset(ch, 0, sizeof(*ch));
        ch->chunk_index       = (uint32_t)count;
        ch->start_sample      = start;
        ch->end_sample        = end;
        ch->core_start_sample = (count == 0u) ? 0u : (start + half_ov);
        ch->core_end_sample   = (end >= total_samples) ? total_samples : (end - (ov_samples - half_ov));
        if (ch->core_start_sample > ch->core_end_sample) {
            ch->core_start_sample = ch->core_end_sample;
        }
        ch->start_s      = (double)ch->start_sample / (double)sample_rate;
        ch->end_s        = (double)ch->end_sample / (double)sample_rate;
        ch->core_start_s = (double)ch->core_start_sample / (double)sample_rate;
        ch->core_end_s   = (double)ch->core_end_sample / (double)sample_rate;

        count++;
        if (end >= total_samples) break;
        start += step_samples;
    }

    *out_n_chunks = count;
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * X7-A: Levenshtein Word Error Rate (WER)
 * ============================================================================ */

typedef struct {
    char **words;
    size_t count;
} WordList;

static void word_list_free(WordList *wl) {
    if (!wl) return;
    for (size_t i = 0; i < wl->count; i++) free(wl->words[i]);
    free(wl->words);
    wl->words = NULL;
    wl->count = 0;
}

static bool is_word_char(unsigned char c, bool norm_punct) {
    if (norm_punct) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || (c >= 0x80u);
    }
    return !(c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f');
}

static TriPiAudioError tokenize_words(const char *s, bool norm_punct, WordList *out) {
    memset(out, 0, sizeof(*out));
    if (!s) return TRIPI_AUDIO_ERR_INVALID_ARG;

    size_t cap = 16u;
    out->words = (char **)malloc(cap * sizeof(char *));
    if (!out->words) return TRIPI_AUDIO_ERR_OOM;

    const unsigned char *p = (const unsigned char *)s;
    while (*p != '\0') {
        while (*p != '\0' && !is_word_char(*p, norm_punct)) p++;
        if (*p == '\0') break;
        const unsigned char *start = p;
        while (*p != '\0' && is_word_char(*p, norm_punct)) p++;
        size_t len = (size_t)(p - start);

        if (out->count >= TRIPI_AUDIO_WER_MAX_WORDS) {
            word_list_free(out);
            return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
        }
        if (out->count == cap) {
            size_t new_cap = cap * 2u;
            char **nw = (char **)realloc(out->words, new_cap * sizeof(char *));
            if (!nw) {
                word_list_free(out);
                return TRIPI_AUDIO_ERR_OOM;
            }
            out->words = nw;
            cap = new_cap;
        }
        char *w = (char *)malloc(len + 1u);
        if (!w) {
            word_list_free(out);
            return TRIPI_AUDIO_ERR_OOM;
        }
        for (size_t i = 0; i < len; i++) {
            unsigned char c = start[i];
            if (norm_punct && c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
            w[i] = (char)c;
        }
        w[len] = '\0';
        out->words[out->count++] = w;
    }
    return TRIPI_AUDIO_OK;
}

typedef struct {
    size_t cost;
    size_t sub;
    size_t ins;
    size_t del;
} WerCell;

TriPiAudioError tripi_audio_compute_wer(const char *reference,
                                        const char *hypothesis,
                                        bool normalize_case_punct,
                                        TriPiAsrWerMetrics *out_metrics) {
    if (!reference || !hypothesis || !out_metrics) {
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_metrics, 0, sizeof(*out_metrics));

    WordList ref_wl, hyp_wl;
    TriPiAudioError rc = tokenize_words(reference, normalize_case_punct, &ref_wl);
    if (rc != TRIPI_AUDIO_OK) return rc;
    rc = tokenize_words(hypothesis, normalize_case_punct, &hyp_wl);
    if (rc != TRIPI_AUDIO_OK) {
        word_list_free(&ref_wl);
        return rc;
    }

    size_t r = ref_wl.count;
    size_t h = hyp_wl.count;
    out_metrics->ref_words = r;
    out_metrics->hyp_words = h;

    if (r == 0u && h == 0u) {
        out_metrics->wer = 0.0;
        word_list_free(&ref_wl);
        word_list_free(&hyp_wl);
        return TRIPI_AUDIO_OK;
    }
    if (r == 0u) {
        out_metrics->insertions    = h;
        out_metrics->edit_distance = h;
        out_metrics->wer           = (double)h;
        word_list_free(&ref_wl);
        word_list_free(&hyp_wl);
        return TRIPI_AUDIO_OK;
    }
    if (h == 0u) {
        out_metrics->deletions     = r;
        out_metrics->edit_distance = r;
        out_metrics->wer           = 1.0;
        word_list_free(&ref_wl);
        word_list_free(&hyp_wl);
        return TRIPI_AUDIO_OK;
    }

    WerCell *prev = (WerCell *)calloc(h + 1u, sizeof(WerCell));
    WerCell *curr = (WerCell *)calloc(h + 1u, sizeof(WerCell));
    if (!prev || !curr) {
        free(prev);
        free(curr);
        word_list_free(&ref_wl);
        word_list_free(&hyp_wl);
        return TRIPI_AUDIO_ERR_OOM;
    }

    for (size_t j = 0; j <= h; j++) {
        prev[j].cost = j;
        prev[j].ins  = j;
    }

    for (size_t i = 1; i <= r; i++) {
        curr[0].cost = i;
        curr[0].sub  = 0;
        curr[0].ins  = 0;
        curr[0].del  = i;
        for (size_t j = 1; j <= h; j++) {
            bool eq = (strcmp(ref_wl.words[i - 1u], hyp_wl.words[j - 1u]) == 0);
            WerCell c_sub = prev[j - 1u];
            if (!eq) {
                c_sub.cost += 1u;
                c_sub.sub  += 1u;
            }
            WerCell c_del = prev[j];
            c_del.cost += 1u;
            c_del.del  += 1u;

            WerCell c_ins = curr[j - 1u];
            c_ins.cost += 1u;
            c_ins.ins  += 1u;

            WerCell best = c_sub;
            if (c_del.cost < best.cost) best = c_del;
            if (c_ins.cost < best.cost) best = c_ins;
            curr[j] = best;
        }
        WerCell *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    out_metrics->substitutions = prev[h].sub;
    out_metrics->insertions    = prev[h].ins;
    out_metrics->deletions     = prev[h].del;
    out_metrics->edit_distance = prev[h].cost;
    out_metrics->wer           = (double)prev[h].cost / (double)r;

    free(prev);
    free(curr);
    word_list_free(&ref_wl);
    word_list_free(&hyp_wl);
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * X7-A: ASR Pipeline Runner & /v1/audio/{transcriptions,translations} Serializer
 * ============================================================================ */

TriPiAudioError tripi_audio_parse_asr_response_format(const char *fmt_str,
                                                      TriPiAsrResponseFormat *out_fmt) {
    if (!out_fmt) return TRIPI_AUDIO_ERR_INVALID_ARG;
    if (!fmt_str || fmt_str[0] == '\0' || strcmp(fmt_str, "json") == 0) {
        *out_fmt = TRIPI_AUDIO_ASR_FMT_JSON;
        return TRIPI_AUDIO_OK;
    }
    if (strcmp(fmt_str, "text") == 0) {
        *out_fmt = TRIPI_AUDIO_ASR_FMT_TEXT;
        return TRIPI_AUDIO_OK;
    }
    if (strcmp(fmt_str, "verbose_json") == 0) {
        *out_fmt = TRIPI_AUDIO_ASR_FMT_VERBOSE_JSON;
        return TRIPI_AUDIO_OK;
    }
    return TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT;
}

void tripi_audio_asr_result_free(TriPiAsrResult *res) {
    if (!res) return;
    free(res->text);
    for (size_t i = 0; i < res->n_segments; i++) {
        free(res->segments[i].text);
    }
    free(res->segments);
    memset(res, 0, sizeof(*res));
}

void tripi_audio_asr_run_options_default(TriPiAsrRunOptions *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->is_translation   = false;
    opts->chunk_duration_s = TRIPI_AUDIO_ASR_DEFAULT_CHUNK_S;
    opts->overlap_s        = TRIPI_AUDIO_ASR_DEFAULT_OVERLAP_S;
    opts->resample_mode    = TRIPI_AUDIO_RESAMPLE_POLYPHASE_SINC;
    tripi_audio_mel_config_default(&opts->mel_cfg);
}

TriPiAudioError tripi_audio_asr_run(const TriPiAsrCapability *cap,
                                    const uint8_t *wav_bytes,
                                    size_t wav_len,
                                    const TriPiAsrRunOptions *opts,
                                    TriPiAsrDecodeChunkFn decode_fn,
                                    void *decode_ctx,
                                    const TriPiAudioCancelToken *cancel,
                                    TriPiAsrResult *out_res,
                                    char *err,
                                    size_t err_cap) {
    if (!out_res) {
        set_err(err, err_cap, "out_res is NULL");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));

    TriPiAsrRunOptions opt;
    if (opts) {
        opt = *opts;
    } else {
        tripi_audio_asr_run_options_default(&opt);
    }

    /* 1. Fail-closed capability gate BEFORE touching audio bytes or callbacks */
    TriPiAudioError rc = tripi_audio_asr_route_allowed(cap, opt.is_translation, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;

    if (!decode_fn) {
        set_err(err, err_cap, "ASR decode_fn callback is NULL");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (tripi_audio_cancel_is_set(cancel)) {
        set_err(err, err_cap, "ASR cancelled before WAV decode");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }

    double t0 = monotonic_seconds();

    /* 2. Decode WAV under capability caps */
    TriPiWavLimits wlim;
    tripi_audio_wav_limits_default(&wlim);
    wlim.max_duration_s   = cap->max_duration_s;
    wlim.max_sample_rate  = cap->max_sample_rate ? cap->max_sample_rate : TRIPI_AUDIO_MAX_SAMPLE_RATE;
    wlim.max_output_bytes = cap->max_output_bytes ? cap->max_output_bytes : TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;

    TriPiAudioPcmBuffer raw_pcm;
    rc = tripi_audio_wav_parse(wav_bytes, wav_len, &wlim, cancel, &raw_pcm, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;

    /* 3. Resample to capability target_sample_rate (typically 16 kHz mono) */
    TriPiAudioPcmBuffer resampled;
    memset(&resampled, 0, sizeof(resampled));
    const TriPiAudioPcmBuffer *work_pcm = &raw_pcm;
    if (raw_pcm.sample_rate != cap->target_sample_rate) {
        rc = tripi_audio_resample_mono(raw_pcm.samples, raw_pcm.n_samples,
                                       raw_pcm.sample_rate, cap->target_sample_rate,
                                       opt.resample_mode, wlim.max_output_bytes,
                                       cancel, &resampled, err, err_cap);
        if (rc != TRIPI_AUDIO_OK) {
            tripi_audio_pcm_free(&raw_pcm);
            return rc;
        }
        work_pcm = &resampled;
    }

    /* 4. Plan bounded <=30s overlapping chunks */
    TriPiAsrChunk chunks[TRIPI_AUDIO_ASR_MAX_CHUNKS];
    size_t n_chunks = 0;
    rc = tripi_audio_plan_asr_chunks(work_pcm->n_samples, work_pcm->sample_rate,
                                     opt.chunk_duration_s, opt.overlap_s,
                                     chunks, TRIPI_AUDIO_ASR_MAX_CHUNKS, &n_chunks,
                                     err, err_cap);
    if (rc != TRIPI_AUDIO_OK) {
        tripi_audio_pcm_free(&resampled);
        tripi_audio_pcm_free(&raw_pcm);
        return rc;
    }

    TriPiAsrSegment *segs = (TriPiAsrSegment *)calloc(n_chunks, sizeof(TriPiAsrSegment));
    char *chunk_text_buf  = (char *)malloc(TRIPI_AUDIO_ASR_CHUNK_TEXT_CAP);
    if (!segs || !chunk_text_buf) {
        free(segs);
        free(chunk_text_buf);
        tripi_audio_pcm_free(&resampled);
        tripi_audio_pcm_free(&raw_pcm);
        set_err(err, err_cap, "OOM allocating ASR segments");
        return TRIPI_AUDIO_ERR_OOM;
    }

    TriPiMelConfig mel_cfg = opt.mel_cfg;
    mel_cfg.sample_rate      = work_pcm->sample_rate;
    mel_cfg.n_mels           = cap->n_mels;
    mel_cfg.max_output_bytes = wlim.max_output_bytes;

    size_t total_text_len = 0;
    size_t seg_count = 0;
    char   detected_lang[TRIPI_AUDIO_LANG_MAX] = {0};

    /* 5. Extract log-mel + invoke ASR decoder per chunk */
    for (size_t i = 0; i < n_chunks; i++) {
        if (tripi_audio_cancel_is_set(cancel)) {
            rc = TRIPI_AUDIO_ERR_CANCELLED;
            set_err(err, err_cap, "ASR cancelled at chunk %zu/%zu", i, n_chunks);
            break;
        }
        const TriPiAsrChunk *ch = &chunks[i];
        size_t ch_len = ch->end_sample - ch->start_sample;

        TriPiLogMelSpec mel;
        rc = tripi_audio_extract_log_mel(work_pcm->samples + ch->start_sample,
                                         ch_len, &mel_cfg, cancel, &mel, err, err_cap);
        if (rc != TRIPI_AUDIO_OK) break;

        chunk_text_buf[0] = '\0';
        TriPiAsrChunkInput cin;
        memset(&cin, 0, sizeof(cin));
        cin.chunk_index   = (uint32_t)i;
        cin.total_chunks  = (uint32_t)n_chunks;
        cin.is_translation = opt.is_translation;
        cin.language_hint = opt.language_hint[0] ? opt.language_hint : NULL;
        cin.chunk         = ch;
        cin.log_mel       = &mel;
        cin.cancel        = cancel;

        TriPiAsrChunkOutput cout;
        memset(&cout, 0, sizeof(cout));
        cout.text     = chunk_text_buf;
        cout.text_cap = TRIPI_AUDIO_ASR_CHUNK_TEXT_CAP;

        rc = decode_fn(&cin, &cout, decode_ctx, err, err_cap);
        tripi_audio_log_mel_free(&mel);
        if (rc != TRIPI_AUDIO_OK) {
            if (err && err_cap > 0 && err[0] == '\0') {
                set_err(err, err_cap, "ASR chunk %zu decode failed (%s)",
                        i, tripi_audio_strerror(rc));
            }
            break;
        }
        if (detected_lang[0] == '\0' && cout.detected_language[0] != '\0') {
            snprintf(detected_lang, sizeof(detected_lang), "%s", cout.detected_language);
        }
        chunk_text_buf[TRIPI_AUDIO_ASR_CHUNK_TEXT_CAP - 1u] = '\0';
        size_t tlen = strlen(chunk_text_buf);

        segs[i].id             = (uint32_t)i;
        segs[i].seek           = (uint32_t)(ch->start_sample / (size_t)(mel_cfg.hop_length ? mel_cfg.hop_length : 160u));
        segs[i].start_s        = ch->core_start_s;
        segs[i].end_s          = ch->core_end_s;
        segs[i].avg_logprob    = isfinite(cout.avg_logprob) ? cout.avg_logprob : 0.0;
        segs[i].no_speech_prob = isfinite(cout.no_speech_prob) ? cout.no_speech_prob : 0.0;
        segs[i].text           = (char *)malloc(tlen + 1u);
        if (!segs[i].text) {
            rc = TRIPI_AUDIO_ERR_OOM;
            set_err(err, err_cap, "OOM copying segment text");
            break;
        }
        memcpy(segs[i].text, chunk_text_buf, tlen + 1u);
        seg_count++;

        if (tlen > 0u) {
            if (total_text_len > 0u) total_text_len += 1u; /* space join */
            total_text_len += tlen;
        }
    }

    free(chunk_text_buf);
    double audio_dur = work_pcm->duration_s;
    tripi_audio_pcm_free(&resampled);
    tripi_audio_pcm_free(&raw_pcm);

    if (rc != TRIPI_AUDIO_OK) {
        for (size_t i = 0; i < seg_count; i++) free(segs[i].text);
        free(segs);
        return rc;
    }

    char *full_text = (char *)malloc(total_text_len + 1u);
    if (!full_text) {
        for (size_t i = 0; i < seg_count; i++) free(segs[i].text);
        free(segs);
        set_err(err, err_cap, "OOM assembling full ASR text");
        return TRIPI_AUDIO_ERR_OOM;
    }
    size_t pos = 0;
    for (size_t i = 0; i < seg_count; i++) {
        size_t tlen = strlen(segs[i].text);
        if (tlen == 0u) continue;
        if (pos > 0u) full_text[pos++] = ' ';
        memcpy(full_text + pos, segs[i].text, tlen);
        pos += tlen;
    }
    full_text[pos] = '\0';

    double wall_s = monotonic_seconds() - t0;
    if (wall_s < 0.0) wall_s = 0.0;
    double rtf = 0.0;
    (void)tripi_audio_compute_rtf(wall_s, audio_dur, &rtf);

    out_res->is_translation   = opt.is_translation;
    snprintf(out_res->language, sizeof(out_res->language), "%s",
             opt.language_hint[0] ? opt.language_hint
                                  : (detected_lang[0] ? detected_lang : "en"));
    out_res->audio_duration_s = audio_dur;
    out_res->wall_s           = wall_s;
    out_res->rtf              = rtf;
    out_res->text             = full_text;
    out_res->segments         = segs;
    out_res->n_segments       = seg_count;
    return TRIPI_AUDIO_OK;
}

TriPiAudioError tripi_audio_asr_serialize_response(const TriPiAsrResult *res,
                                                   TriPiAsrResponseFormat fmt,
                                                   size_t max_output_bytes,
                                                   char **out_body,
                                                   size_t *out_len,
                                                   const char **out_content_type,
                                                   char *err,
                                                   size_t err_cap) {
    if (!res || !out_body || !out_len) {
        set_err(err, err_cap, "invalid argument to ASR response serializer");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    *out_body = NULL;
    *out_len  = 0;
    if (max_output_bytes == 0u) {
        max_output_bytes = TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
    }
    const char *text = res->text ? res->text : "";

    if (fmt == TRIPI_AUDIO_ASR_FMT_TEXT) {
        size_t tlen = strlen(text);
        if (tlen + 1u > max_output_bytes) {
            set_err(err, err_cap, "text response exceeds max_output_bytes %zu", max_output_bytes);
            return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
        }
        char *buf = (char *)malloc(tlen + 2u);
        if (!buf) {
            set_err(err, err_cap, "OOM allocating text response");
            return TRIPI_AUDIO_ERR_OOM;
        }
        memcpy(buf, text, tlen);
        buf[tlen] = '\n';
        buf[tlen + 1u] = '\0';
        *out_body = buf;
        *out_len  = tlen + 1u;
        if (out_content_type) *out_content_type = "text/plain; charset=utf-8";
        return TRIPI_AUDIO_OK;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) {
        set_err(err, err_cap, "OOM initializing JSON response buffer");
        return TRIPI_AUDIO_ERR_OOM;
    }

    if (fmt == TRIPI_AUDIO_ASR_FMT_JSON) {
        tripi_jb_puts(&jb, "{\"text\":");
        tripi_jb_cstr(&jb, text);
        tripi_jb_putc(&jb, '}');
    } else if (fmt == TRIPI_AUDIO_ASR_FMT_VERBOSE_JSON) {
        double dur = isfinite(res->audio_duration_s) ? res->audio_duration_s : 0.0;
        tripi_jb_puts(&jb, "{\"task\":");
        tripi_jb_cstr(&jb, res->is_translation ? "translate" : "transcribe");
        tripi_jb_puts(&jb, ",\"language\":");
        tripi_jb_cstr(&jb, res->language[0] ? res->language : "en");
        tripi_jb_printf(&jb, ",\"duration\":%.6f,\"text\":", dur);
        tripi_jb_cstr(&jb, text);
        tripi_jb_puts(&jb, ",\"segments\":[");
        for (size_t i = 0; i < res->n_segments; i++) {
            const TriPiAsrSegment *sg = &res->segments[i];
            if (i > 0u) tripi_jb_putc(&jb, ',');
            double s0 = isfinite(sg->start_s) ? sg->start_s : 0.0;
            double s1 = isfinite(sg->end_s) ? sg->end_s : 0.0;
            double lp = isfinite(sg->avg_logprob) ? sg->avg_logprob : 0.0;
            double ns = isfinite(sg->no_speech_prob) ? sg->no_speech_prob : 0.0;
            tripi_jb_printf(&jb, "{\"id\":%u,\"seek\":%u,\"start\":%.6f,\"end\":%.6f,\"text\":",
                            sg->id, sg->seek, s0, s1);
            tripi_jb_cstr(&jb, sg->text ? sg->text : "");
            tripi_jb_printf(&jb, ",\"avg_logprob\":%.6f,\"no_speech_prob\":%.6f}", lp, ns);
            if (jb.len > max_output_bytes) {
                tripi_jb_free(&jb);
                set_err(err, err_cap, "verbose_json exceeds max_output_bytes %zu", max_output_bytes);
                return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
            }
        }
        tripi_jb_puts(&jb, "]}");
    } else {
        tripi_jb_free(&jb);
        set_err(err, err_cap, "unknown ASR response format %d", (int)fmt);
        return TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT;
    }

    if (jb.len > max_output_bytes) {
        tripi_jb_free(&jb);
        set_err(err, err_cap, "serialized JSON (%zu bytes) exceeds max_output_bytes %zu",
                jb.len, max_output_bytes);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    *out_body = jb.buf;
    *out_len  = jb.len;
    if (out_content_type) *out_content_type = "application/json";
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * X7-B: TTS Frontend (UTF-8 Normalization, /v1/audio/speech, WAV Enc, Runner)
 * ============================================================================ */

void tripi_audio_tts_request_free(TriPiTtsSpeechRequest *req) {
    if (!req) return;
    free(req->input);
    memset(req, 0, sizeof(*req));
}

static bool validate_utf8_no_bad_ctrl(const char *s, size_t len) {
    const unsigned char *b = (const unsigned char *)s;
    size_t i = 0;
    while (i < len) {
        unsigned char c0 = b[i];
        if (c0 < 0x80u) {
            /* Disallow NUL and C0 control bytes other than TAB, LF, CR */
            if (c0 < 0x20u && c0 != '\t' && c0 != '\n' && c0 != '\r') return false;
            if (c0 == 0x7Fu) return false;
            i++;
        } else if ((c0 & 0xE0u) == 0xC0u) {
            if (i + 1u >= len || (b[i + 1u] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(b[i + 1u] & 0x3Fu);
            if (cp < 0x80u) return false;
            i += 2u;
        } else if ((c0 & 0xF0u) == 0xE0u) {
            if (i + 2u >= len || (b[i + 1u] & 0xC0u) != 0x80u ||
                (b[i + 2u] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                          ((uint32_t)(b[i + 1u] & 0x3Fu) << 6) |
                          (uint32_t)(b[i + 2u] & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            i += 3u;
        } else if ((c0 & 0xF8u) == 0xF0u) {
            if (i + 3u >= len || (b[i + 1u] & 0xC0u) != 0x80u ||
                (b[i + 2u] & 0xC0u) != 0x80u || (b[i + 3u] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                          ((uint32_t)(b[i + 1u] & 0x3Fu) << 12) |
                          ((uint32_t)(b[i + 2u] & 0x3Fu) << 6) |
                          (uint32_t)(b[i + 3u] & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

TriPiAudioError tripi_audio_tts_normalize_text(const char *raw_text,
                                               size_t raw_len,
                                               size_t max_text_bytes,
                                               char **out_norm,
                                               size_t *out_norm_len,
                                               char *err,
                                               size_t err_cap) {
    if (!out_norm || !out_norm_len) {
        set_err(err, err_cap, "null output pointer for TTS text normalization");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    *out_norm = NULL;
    *out_norm_len = 0;

    if (max_text_bytes == 0u || max_text_bytes > TRIPI_AUDIO_TTS_HARD_MAX_TEXT) {
        max_text_bytes = TRIPI_AUDIO_TTS_DEFAULT_MAX_TEXT;
    }
    if (!raw_text || raw_len == 0u) {
        set_err(err, err_cap, "TTS input text is empty");
        return TRIPI_AUDIO_ERR_TEXT_TOO_LONG;
    }
    if (raw_len > max_text_bytes) {
        set_err(err, err_cap, "TTS input text (%zu bytes) exceeds limit %zu",
                raw_len, max_text_bytes);
        return TRIPI_AUDIO_ERR_TEXT_TOO_LONG;
    }
    if (!validate_utf8_no_bad_ctrl(raw_text, raw_len)) {
        set_err(err, err_cap, "TTS input contains invalid UTF-8 or control bytes");
        return TRIPI_AUDIO_ERR_INVALID_UTF8;
    }

    char *buf = (char *)malloc(raw_len + 1u);
    if (!buf) {
        set_err(err, err_cap, "OOM allocating normalized TTS text");
        return TRIPI_AUDIO_ERR_OOM;
    }

    size_t w = 0;
    bool in_ws = true; /* suppresses leading whitespace */
    for (size_t i = 0; i < raw_len; i++) {
        unsigned char c = (unsigned char)raw_text[i];
        bool ws = (c == ' ' || c == '\t' || c == '\n' || c == '\r');
        if (ws) {
            if (!in_ws) {
                buf[w++] = ' ';
                in_ws = true;
            }
        } else {
            buf[w++] = (char)c;
            in_ws = false;
        }
    }
    if (w > 0u && buf[w - 1u] == ' ') {
        w--;
    }
    buf[w] = '\0';

    if (w == 0u) {
        free(buf);
        set_err(err, err_cap, "TTS input text is empty after whitespace normalization");
        return TRIPI_AUDIO_ERR_TEXT_TOO_LONG;
    }

    *out_norm     = buf;
    *out_norm_len = w;
    return TRIPI_AUDIO_OK;
}

TriPiAudioError tripi_audio_tts_parse_speech_request(const TriPiTtsCapability *cap,
                                                     const char *json_body,
                                                     size_t json_len,
                                                     TriPiTtsSpeechRequest *out_req,
                                                     char *err,
                                                     size_t err_cap) {
    if (!out_req) {
        set_err(err, err_cap, "out_req is NULL");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_req, 0, sizeof(*out_req));

    /* Fail-closed capability gate BEFORE parsing untrusted speech request */
    TriPiAudioError rc = tripi_audio_tts_route_allowed(cap, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;

    if (!json_body || json_len == 0u) {
        set_err(err, err_cap, "empty /v1/audio/speech request body");
        return TRIPI_AUDIO_ERR_INVALID_JSON;
    }
    if (!validate_utf8_no_bad_ctrl(json_body, json_len)) {
        set_err(err, err_cap, "invalid UTF-8 bytes in /v1/audio/speech payload");
        return TRIPI_AUDIO_ERR_INVALID_UTF8;
    }

    char jerr[192] = {0};
    TriPiJson *root = tripi_json_parse_ex(json_body, json_len, TRIPI_JSON_PARSE_STRICT,
                                          jerr, sizeof(jerr));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        set_err(err, err_cap, "invalid /v1/audio/speech JSON: %s",
                jerr[0] ? jerr : "expected JSON object");
        return TRIPI_AUDIO_ERR_INVALID_JSON;
    }

    /* Strict key allowlist */
    for (size_t i = 0; i < root->v.obj.len; i++) {
        const char *k = root->v.obj.keys[i];
        bool allowed = (strcmp(k, "model") == 0 ||
                        strcmp(k, "input") == 0 ||
                        strcmp(k, "voice") == 0 ||
                        strcmp(k, "response_format") == 0 ||
                        strcmp(k, "speed") == 0);
        if (!allowed) {
            set_err(err, err_cap, "unknown /v1/audio/speech key '%s'", k);
            tripi_json_free(root);
            return TRIPI_AUDIO_ERR_INVALID_JSON;
        }
    }

    const TriPiJson *j_model = tripi_json_get(root, "model");
    const TriPiJson *j_input = tripi_json_get(root, "input");
    const TriPiJson *j_voice = tripi_json_get(root, "voice");
    const TriPiJson *j_fmt   = tripi_json_get(root, "response_format");
    const TriPiJson *j_speed = tripi_json_get(root, "speed");

    if (!j_model || j_model->type != TRIPI_JSON_STRING || j_model->v.str.len == 0u ||
        j_model->v.str.len >= TRIPI_AUDIO_MODEL_ID_MAX) {
        tripi_json_free(root);
        set_err(err, err_cap, "missing or invalid required 'model' string");
        return TRIPI_AUDIO_ERR_INVALID_JSON;
    }
    if (strcmp(j_model->v.str.s, cap->model_id) != 0) {
        set_err(err, err_cap, "requested TTS model '%s' does not match verified model '%s'",
                j_model->v.str.s, cap->model_id);
        tripi_json_free(root);
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }

    if (!j_input || j_input->type != TRIPI_JSON_STRING) {
        tripi_json_free(root);
        set_err(err, err_cap, "missing or non-string required 'input'");
        return TRIPI_AUDIO_ERR_INVALID_JSON;
    }

    if (!j_voice || j_voice->type != TRIPI_JSON_STRING || j_voice->v.str.len == 0u ||
        j_voice->v.str.len >= TRIPI_AUDIO_VOICE_ID_MAX) {
        tripi_json_free(root);
        set_err(err, err_cap, "missing or invalid required 'voice' string");
        return TRIPI_AUDIO_ERR_UNKNOWN_VOICE;
    }
    if (!tripi_audio_tts_find_verified_voice(cap, j_voice->v.str.s)) {
        set_err(err, err_cap, "voice '%s' is unknown or unverified", j_voice->v.str.s);
        tripi_json_free(root);
        return TRIPI_AUDIO_ERR_UNKNOWN_VOICE;
    }

    TriPiTtsResponseFormat fmt = TRIPI_AUDIO_TTS_FMT_WAV;
    if (j_fmt) {
        if (j_fmt->type != TRIPI_JSON_STRING) {
            tripi_json_free(root);
            set_err(err, err_cap, "'response_format' must be a string");
            return TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT;
        }
        if (strcmp(j_fmt->v.str.s, "wav") == 0) {
            fmt = TRIPI_AUDIO_TTS_FMT_WAV;
        } else if (strcmp(j_fmt->v.str.s, "pcm") == 0) {
            fmt = TRIPI_AUDIO_TTS_FMT_PCM;
        } else {
            set_err(err, err_cap, "unsupported TTS response_format '%s' (supported: wav, pcm)",
                    j_fmt->v.str.s);
            tripi_json_free(root);
            return TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT;
        }
    }

    double speed = 1.0;
    if (j_speed) {
        if (!tripi_json_as_f64_finite(j_speed, &speed) || !isfinite(speed) ||
            speed < TRIPI_AUDIO_TTS_SPEED_MIN || speed > TRIPI_AUDIO_TTS_SPEED_MAX) {
            tripi_json_free(root);
            set_err(err, err_cap, "'speed' must be a finite number in [%.2f, %.2f]",
                    TRIPI_AUDIO_TTS_SPEED_MIN, TRIPI_AUDIO_TTS_SPEED_MAX);
            return TRIPI_AUDIO_ERR_INVALID_SPEED;
        }
    }

    char *norm_text = NULL;
    size_t norm_len = 0;
    rc = tripi_audio_tts_normalize_text(j_input->v.str.s, j_input->v.str.len,
                                        cap->max_text_bytes, &norm_text, &norm_len,
                                        err, err_cap);
    if (rc != TRIPI_AUDIO_OK) {
        tripi_json_free(root);
        return rc;
    }

    snprintf(out_req->model, sizeof(out_req->model), "%s", j_model->v.str.s);
    snprintf(out_req->voice, sizeof(out_req->voice), "%s", j_voice->v.str.s);
    out_req->input           = norm_text;
    out_req->input_len       = norm_len;
    out_req->response_format = fmt;
    out_req->speed           = speed;

    tripi_json_free(root);
    return TRIPI_AUDIO_OK;
}

void tripi_audio_wav_header_write(uint8_t hdr[44], uint32_t sample_rate, uint32_t data_bytes) {
    if (!hdr) return;
    uint32_t riff_size = (data_bytes <= UINT32_MAX - 36u) ? (36u + data_bytes) : 0xFFFFFFFFu;
    memcpy(hdr + 0,  "RIFF", 4);
    wr_u32_le(hdr + 4,  riff_size);
    memcpy(hdr + 8,  "WAVE", 4);
    memcpy(hdr + 12, "fmt ", 4);
    wr_u32_le(hdr + 16, 16u);                  /* PCM fmt chunk size */
    wr_u16_le(hdr + 20, 1u);                   /* PCM format tag */
    wr_u16_le(hdr + 22, 1u);                   /* Mono */
    wr_u32_le(hdr + 24, sample_rate);
    wr_u32_le(hdr + 28, sample_rate * 2u);     /* Byte rate */
    wr_u16_le(hdr + 32, 2u);                   /* Block align */
    wr_u16_le(hdr + 34, 16u);                  /* Bits per sample */
    memcpy(hdr + 36, "data", 4);
    wr_u32_le(hdr + 40, data_bytes);
}

TriPiAudioError tripi_audio_pcm16_encode_raw(const float *samples,
                                             size_t n_samples,
                                             size_t max_output_bytes,
                                             const TriPiAudioCancelToken *cancel,
                                             uint8_t **out_pcm,
                                             size_t *out_pcm_len,
                                             char *err,
                                             size_t err_cap) {
    if (!out_pcm || !out_pcm_len) {
        set_err(err, err_cap, "null output pointer to PCM16 encoder");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    *out_pcm     = NULL;
    *out_pcm_len = 0;

    if (tripi_audio_cancel_is_set(cancel)) {
        set_err(err, err_cap, "PCM16 encode cancelled");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }
    if (!samples || n_samples == 0u) {
        set_err(err, err_cap, "empty samples for PCM16 encode");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (max_output_bytes == 0u) {
        max_output_bytes = TRIPI_AUDIO_TTS_DEFAULT_MAX_BYTES;
    }
    size_t raw_bytes = 0;
    if (!sz_mul(n_samples, 2u, &raw_bytes) || raw_bytes > max_output_bytes) {
        set_err(err, err_cap, "raw PCM16 output (%zu bytes) exceeds limit %zu",
                raw_bytes, max_output_bytes);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    uint8_t *buf = (uint8_t *)malloc(raw_bytes);
    if (!buf) {
        set_err(err, err_cap, "OOM allocating %zu-byte PCM16 output", raw_bytes);
        return TRIPI_AUDIO_ERR_OOM;
    }
    for (size_t i = 0; i < n_samples; i++) {
        if ((i & 4095u) == 0u && tripi_audio_cancel_is_set(cancel)) {
            free(buf);
            set_err(err, err_cap, "PCM16 encode cancelled at sample %zu", i);
            return TRIPI_AUDIO_ERR_CANCELLED;
        }
        float s = samples[i];
        if (!isfinite(s)) {
            free(buf);
            set_err(err, err_cap, "non-finite sample at index %zu during PCM16 encode", i);
            return TRIPI_AUDIO_ERR_BACKEND_FAILED;
        }
        if (s > 1.0f) s = 1.0f;
        if (s < -1.0f) s = -1.0f;
        long q = lrintf(s * 32767.0f);
        if (q > 32767L) q = 32767L;
        if (q < -32768L) q = -32768L;
        wr_i16_le(buf + i * 2u, (int16_t)q);
    }
    *out_pcm     = buf;
    *out_pcm_len = raw_bytes;
    return TRIPI_AUDIO_OK;
}

TriPiAudioError tripi_audio_wav_encode_pcm16(const float *samples,
                                             size_t n_samples,
                                             uint32_t sample_rate,
                                             size_t max_output_bytes,
                                             const TriPiAudioCancelToken *cancel,
                                             uint8_t **out_wav,
                                             size_t *out_wav_len,
                                             char *err,
                                             size_t err_cap) {
    if (!out_wav || !out_wav_len) {
        set_err(err, err_cap, "null output pointer to WAV encoder");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    *out_wav     = NULL;
    *out_wav_len = 0;

    if (tripi_audio_cancel_is_set(cancel)) {
        set_err(err, err_cap, "WAV encode cancelled");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }
    if (!samples || n_samples == 0u) {
        set_err(err, err_cap, "empty PCM buffer for WAV encode");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (sample_rate < TRIPI_AUDIO_MIN_SAMPLE_RATE || sample_rate > TRIPI_AUDIO_MAX_SAMPLE_RATE) {
        set_err(err, err_cap, "WAV encode sample_rate %u out of range", sample_rate);
        return TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT;
    }
    if (max_output_bytes == 0u) {
        max_output_bytes = TRIPI_AUDIO_TTS_DEFAULT_MAX_BYTES;
    }

    size_t data_bytes = 0;
    size_t total_bytes = 0;
    if (!sz_mul(n_samples, 2u, &data_bytes) ||
        data_bytes > (size_t)(UINT32_MAX - 36u) ||
        !sz_add(data_bytes, 44u, &total_bytes)) {
        set_err(err, err_cap, "WAV size overflow for %zu samples", n_samples);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    if (total_bytes > max_output_bytes) {
        set_err(err, err_cap, "WAV output (%zu bytes) exceeds max_output_bytes %zu",
                total_bytes, max_output_bytes);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    uint8_t *buf = (uint8_t *)malloc(total_bytes);
    if (!buf) {
        set_err(err, err_cap, "OOM allocating %zu-byte WAV output", total_bytes);
        return TRIPI_AUDIO_ERR_OOM;
    }

    /* 44-byte RIFF/WAVE PCM16 mono header */
    memcpy(buf + 0,  "RIFF", 4);
    wr_u32_le(buf + 4,  (uint32_t)(36u + data_bytes));
    memcpy(buf + 8,  "WAVE", 4);
    memcpy(buf + 12, "fmt ", 4);
    wr_u32_le(buf + 16, 16u);                  /* PCM fmt chunk size */
    wr_u16_le(buf + 20, 1u);                   /* PCM format tag */
    wr_u16_le(buf + 22, 1u);                   /* Mono */
    wr_u32_le(buf + 24, sample_rate);
    wr_u32_le(buf + 28, sample_rate * 2u);     /* Byte rate */
    wr_u16_le(buf + 32, 2u);                   /* Block align */
    wr_u16_le(buf + 34, 16u);                  /* Bits per sample */
    memcpy(buf + 36, "data", 4);
    wr_u32_le(buf + 40, (uint32_t)data_bytes);

    uint8_t *dp = buf + 44u;
    for (size_t i = 0; i < n_samples; i++) {
        if ((i & 4095u) == 0u && tripi_audio_cancel_is_set(cancel)) {
            free(buf);
            set_err(err, err_cap, "WAV encode cancelled at sample %zu", i);
            return TRIPI_AUDIO_ERR_CANCELLED;
        }
        float s = samples[i];
        if (!isfinite(s)) {
            free(buf);
            set_err(err, err_cap, "non-finite sample at index %zu during WAV encode", i);
            return TRIPI_AUDIO_ERR_BACKEND_FAILED;
        }
        if (s > 1.0f) s = 1.0f;
        if (s < -1.0f) s = -1.0f;
        long q = lrintf(s * 32767.0f);
        if (q > 32767L) q = 32767L;
        if (q < -32768L) q = -32768L;
        wr_i16_le(dp, (int16_t)q);
        dp += 2;
    }

    *out_wav     = buf;
    *out_wav_len = total_bytes;
    return TRIPI_AUDIO_OK;
}

void tripi_audio_tts_result_free(TriPiTtsResult *res) {
    if (!res) return;
    free(res->audio_bytes);
    memset(res, 0, sizeof(*res));
}

TriPiAudioError tripi_audio_tts_run(const TriPiTtsCapability *cap,
                                    const TriPiTtsSpeechRequest *req,
                                    TriPiTtsAcousticFn acoustic_fn,
                                    void *acoustic_ctx,
                                    TriPiTtsVocoderFn vocoder_fn,
                                    void *vocoder_ctx,
                                    const TriPiAudioCancelToken *cancel,
                                    TriPiTtsResult *out_res,
                                    char *err,
                                    size_t err_cap) {
    if (!out_res) {
        set_err(err, err_cap, "out_res is NULL");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));

    /* 1. Fail-closed capability gate BEFORE invoking any acoustic/vocoder callback */
    TriPiAudioError rc = tripi_audio_tts_route_allowed(cap, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;

    if (!req || !acoustic_fn || !vocoder_fn) {
        set_err(err, err_cap, "missing request or acoustic/vocoder callback");
        return TRIPI_AUDIO_ERR_INVALID_ARG;
    }
    if (strcmp(req->model, cap->model_id) != 0) {
        set_err(err, err_cap, "TTS request model '%s' mismatches verified '%s'",
                req->model, cap->model_id);
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    if (!isfinite(req->speed) || req->speed < TRIPI_AUDIO_TTS_SPEED_MIN ||
        req->speed > TRIPI_AUDIO_TTS_SPEED_MAX) {
        set_err(err, err_cap, "TTS speed out of [0.25, 4.0]");
        return TRIPI_AUDIO_ERR_INVALID_SPEED;
    }
    const TriPiTtsVoiceAsset *voice = tripi_audio_tts_find_verified_voice(cap, req->voice);
    if (!voice) {
        set_err(err, err_cap, "TTS voice '%s' unknown or unverified", req->voice);
        return TRIPI_AUDIO_ERR_UNKNOWN_VOICE;
    }

    char *norm_text = NULL;
    size_t norm_len = 0;
    rc = tripi_audio_tts_normalize_text(req->input, req->input_len, cap->max_text_bytes,
                                        &norm_text, &norm_len, err, err_cap);
    if (rc != TRIPI_AUDIO_OK) return rc;

    if (tripi_audio_cancel_is_set(cancel)) {
        free(norm_text);
        set_err(err, err_cap, "TTS cancelled before acoustic generation");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }

    uint32_t sr = voice->sample_rate ? voice->sample_rate : cap->output_sample_rate;
    size_t max_out_bytes = cap->max_output_bytes ? cap->max_output_bytes : TRIPI_AUDIO_TTS_DEFAULT_MAX_BYTES;
    uint64_t max_dur_samples_u64 = (uint64_t)cap->max_duration_s * (uint64_t)sr;
    if (max_dur_samples_u64 == 0u || max_dur_samples_u64 > (uint64_t)(SIZE_MAX / sizeof(float))) {
        free(norm_text);
        set_err(err, err_cap, "invalid TTS sample budget");
        return TRIPI_AUDIO_ERR_DURATION_LIMIT;
    }

    /* Compute max samples admitted by BOTH duration cap and output byte cap */
    size_t header_overhead = (req->response_format == TRIPI_AUDIO_TTS_FMT_WAV) ? 44u : 0u;
    if (max_out_bytes <= header_overhead + 2u) {
        free(norm_text);
        set_err(err, err_cap, "max_output_bytes %zu too small for audio payload", max_out_bytes);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    size_t max_bytes_samples = (max_out_bytes - header_overhead) / 2u;
    size_t max_dur_samples   = (size_t)max_dur_samples_u64;
    size_t alloc_cap_samples = max_dur_samples < max_bytes_samples ? max_dur_samples : max_bytes_samples;
    /* Cap intermediate f32 staging at a sane envelope while allowing exact limit check */
    size_t max_acoustic_frames = (size_t)cap->max_duration_s * 100u; /* 10 ms/frame ceiling */

    double t0 = monotonic_seconds();

    /* 2. Stage 1: Acoustic generation */
    TriPiTtsAcousticInput ain;
    memset(&ain, 0, sizeof(ain));
    ain.normalized_text = norm_text;
    ain.text_len        = norm_len;
    ain.voice           = voice;
    ain.speed           = req->speed;
    ain.sample_rate     = sr;
    ain.max_frames      = max_acoustic_frames;
    ain.cancel          = cancel;

    TriPiTtsAcousticFrames aframes;
    memset(&aframes, 0, sizeof(aframes));
    rc = acoustic_fn(&ain, &aframes, acoustic_ctx, err, err_cap);
    free(norm_text);
    if (rc != TRIPI_AUDIO_OK) {
        free(aframes.frames);
        return rc;
    }
    if (!aframes.frames || aframes.n_frames == 0u || aframes.frame_dim == 0u ||
        aframes.n_frames > max_acoustic_frames) {
        free(aframes.frames);
        set_err(err, err_cap, "acoustic generator produced invalid or oversized frames (%zu)",
                aframes.n_frames);
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }

    if (tripi_audio_cancel_is_set(cancel)) {
        free(aframes.frames);
        set_err(err, err_cap, "TTS cancelled before vocoder");
        return TRIPI_AUDIO_ERR_CANCELLED;
    }

    /* 3. Stage 2: Waveform vocoder */
    size_t pcm_buf_bytes = 0;
    if (!sz_mul(alloc_cap_samples, sizeof(float), &pcm_buf_bytes)) {
        free(aframes.frames);
        set_err(err, err_cap, "PCM staging buffer overflow");
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    float *pcm_f32 = (float *)malloc(pcm_buf_bytes);
    if (!pcm_f32) {
        free(aframes.frames);
        set_err(err, err_cap, "OOM allocating %zu-byte vocoder PCM buffer", pcm_buf_bytes);
        return TRIPI_AUDIO_ERR_OOM;
    }

    TriPiTtsVocoderInput vin;
    memset(&vin, 0, sizeof(vin));
    vin.frames      = aframes.frames;
    vin.n_frames    = aframes.n_frames;
    vin.frame_dim   = aframes.frame_dim;
    vin.voice       = voice;
    vin.speed       = req->speed;
    vin.sample_rate = sr;
    vin.cancel      = cancel;

    size_t n_samples = 0;
    rc = vocoder_fn(&vin, pcm_f32, alloc_cap_samples, &n_samples, vocoder_ctx, err, err_cap);
    free(aframes.frames);
    if (rc != TRIPI_AUDIO_OK) {
        free(pcm_f32);
        return rc;
    }
    if (n_samples == 0u) {
        free(pcm_f32);
        set_err(err, err_cap, "vocoder produced 0 samples");
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    if (n_samples > max_dur_samples) {
        free(pcm_f32);
        set_err(err, err_cap, "vocoder output exceeds max_duration_s %u", cap->max_duration_s);
        return TRIPI_AUDIO_ERR_DURATION_LIMIT;
    }
    if (n_samples > max_bytes_samples) {
        free(pcm_f32);
        set_err(err, err_cap, "vocoder output exceeds max_output_bytes %zu", max_out_bytes);
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    /* 4. Encode bounded WAV or raw PCM16 output */
    uint8_t *out_bytes = NULL;
    size_t   out_len   = 0;
    const char *ctype  = NULL;

    if (req->response_format == TRIPI_AUDIO_TTS_FMT_WAV) {
        rc = tripi_audio_wav_encode_pcm16(pcm_f32, n_samples, sr, max_out_bytes,
                                          cancel, &out_bytes, &out_len, err, err_cap);
        ctype = "audio/wav";
    } else if (req->response_format == TRIPI_AUDIO_TTS_FMT_PCM) {
        size_t raw_bytes = n_samples * 2u;
        if (raw_bytes > max_out_bytes) {
            rc = TRIPI_AUDIO_ERR_BUFFER_LIMIT;
            set_err(err, err_cap, "raw PCM output (%zu bytes) exceeds cap %zu",
                    raw_bytes, max_out_bytes);
        } else {
            out_bytes = (uint8_t *)malloc(raw_bytes);
            if (!out_bytes) {
                rc = TRIPI_AUDIO_ERR_OOM;
                set_err(err, err_cap, "OOM allocating raw PCM output");
            } else {
                rc = TRIPI_AUDIO_OK;
                for (size_t i = 0; i < n_samples; i++) {
                    if ((i & 4095u) == 0u && tripi_audio_cancel_is_set(cancel)) {
                        free(out_bytes);
                        out_bytes = NULL;
                        rc = TRIPI_AUDIO_ERR_CANCELLED;
                        set_err(err, err_cap, "raw PCM encode cancelled");
                        break;
                    }
                    float s = pcm_f32[i];
                    if (!isfinite(s)) {
                        free(out_bytes);
                        out_bytes = NULL;
                        rc = TRIPI_AUDIO_ERR_BACKEND_FAILED;
                        set_err(err, err_cap, "non-finite sample from vocoder");
                        break;
                    }
                    if (s > 1.0f) s = 1.0f;
                    if (s < -1.0f) s = -1.0f;
                    long q = lrintf(s * 32767.0f);
                    if (q > 32767L) q = 32767L;
                    if (q < -32768L) q = -32768L;
                    wr_i16_le(out_bytes + i * 2u, (int16_t)q);
                }
                if (rc == TRIPI_AUDIO_OK) {
                    out_len = raw_bytes;
                    ctype   = "audio/pcm";
                }
            }
        }
    } else {
        rc = TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT;
        set_err(err, err_cap, "unsupported TTS response format");
    }

    free(pcm_f32);
    if (rc != TRIPI_AUDIO_OK) return rc;

    double wall_s = monotonic_seconds() - t0;
    if (wall_s < 0.0) wall_s = 0.0;
    double audio_dur = (double)n_samples / (double)sr;
    double rtf = 0.0;
    (void)tripi_audio_compute_rtf(wall_s, audio_dur, &rtf);

    out_res->audio_bytes      = out_bytes;
    out_res->audio_len        = out_len;
    out_res->format           = req->response_format;
    out_res->content_type     = ctype;
    out_res->sample_rate      = sr;
    out_res->n_samples        = n_samples;
    out_res->audio_duration_s = audio_dur;
    out_res->wall_s           = wall_s;
    out_res->rtf              = rtf;
    tripi_sha256_bytes_hex(out_bytes, out_len, out_res->output_sha256);
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * Backend Binding Wrappers (Whisper ASR & Kokoro TTS Integration Seams)
 * ============================================================================ */

TriPiAudioError tripi_audio_asr_run_backend(const TriPiAudioAsrBackend *backend,
                                            const uint8_t *wav_bytes,
                                            size_t wav_len,
                                            const TriPiAsrRunOptions *opts,
                                            const TriPiAudioCancelToken *cancel,
                                            TriPiAsrResult *out_res,
                                            char *err,
                                            size_t err_cap) {
    if (!backend) {
        set_err(err, err_cap, "ASR backend is NULL");
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    return tripi_audio_asr_run(&backend->cap, wav_bytes, wav_len, opts,
                               backend->decode_fn, backend->ctx,
                               cancel, out_res, err, err_cap);
}

TriPiAudioError tripi_audio_tts_run_backend(const TriPiAudioTtsBackend *backend,
                                            const TriPiTtsSpeechRequest *req,
                                            const TriPiAudioCancelToken *cancel,
                                            TriPiTtsResult *out_res,
                                            char *err,
                                            size_t err_cap) {
    if (!backend) {
        set_err(err, err_cap, "TTS backend is NULL");
        return TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED;
    }
    return tripi_audio_tts_run(&backend->cap, req,
                               backend->acoustic_fn, backend->acoustic_ctx,
                               backend->vocoder_fn, backend->vocoder_ctx,
                               cancel, out_res, err, err_cap);
}
