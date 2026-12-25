/*
 * tripi_audio.h - Separate ASR & TTS Prototypes and /v1/audio/ Contracts
 *                 (Phase 10 Task X7).
 *
 * Strictly separates Automatic Speech Recognition (ASR) and Text-to-Speech
 * (TTS) pipelines; neither depends on any embedding checkpoint.
 *
 * Fail-closed capability gate:
 *   /v1/audio/transcriptions, /v1/audio/translations, and /v1/audio/speech are
 *   refused with TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED unless an independently
 *   verified checkpoint capability (non-empty model_id + valid non-zero 64-hex
 *   SHA-256 + verified=true) is registered for that direction.
 *
 * Pure C11 with C++17 header compatibility; no process-termination calls in library code.
 */
#ifndef TRIPI_AUDIO_H
#define TRIPI_AUDIO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Safety Ceilings
 * ============================================================================ */

#define TRIPI_AUDIO_MODEL_ID_MAX            128u
#define TRIPI_AUDIO_VOICE_ID_MAX            64u
#define TRIPI_AUDIO_LANG_MAX                16u
#define TRIPI_AUDIO_MAX_VOICES              32u

#define TRIPI_AUDIO_MIN_SAMPLE_RATE         8000u
#define TRIPI_AUDIO_MAX_SAMPLE_RATE         192000u
#define TRIPI_AUDIO_MAX_CHANNELS            8u

/* ASR defaults & hard ceilings */
#define TRIPI_AUDIO_ASR_TARGET_SR           16000u
#define TRIPI_AUDIO_ASR_DEFAULT_MAX_DUR_S   300u
#define TRIPI_AUDIO_ASR_HARD_MAX_DUR_S      300u
#define TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES   (64u * 1024u * 1024u) /* 64 MiB */
#define TRIPI_AUDIO_ASR_DEFAULT_CHUNK_S     30u
#define TRIPI_AUDIO_ASR_MAX_CHUNK_S         30u
#define TRIPI_AUDIO_ASR_DEFAULT_OVERLAP_S   2u
#define TRIPI_AUDIO_ASR_DEFAULT_N_FFT       400u
#define TRIPI_AUDIO_ASR_DEFAULT_HOP         160u
#define TRIPI_AUDIO_ASR_MEL_BINS_80         80u
#define TRIPI_AUDIO_ASR_MEL_BINS_128        128u
#define TRIPI_AUDIO_ASR_MAX_CHUNKS          64u

/* TTS defaults & hard ceilings */
#define TRIPI_AUDIO_TTS_DEFAULT_SR          24000u
#define TRIPI_AUDIO_TTS_DEFAULT_MAX_TEXT    4096u
#define TRIPI_AUDIO_TTS_HARD_MAX_TEXT       16384u
#define TRIPI_AUDIO_TTS_DEFAULT_MAX_DUR_S   120u
#define TRIPI_AUDIO_TTS_HARD_MAX_DUR_S      300u
#define TRIPI_AUDIO_TTS_DEFAULT_MAX_BYTES   (32u * 1024u * 1024u) /* 32 MiB */
#define TRIPI_AUDIO_TTS_SPEED_MIN           0.25
#define TRIPI_AUDIO_TTS_SPEED_MAX           4.0

/* Endpoint capability advertisement bitmask (fail-closed: 0 when unverified) */
enum {
    TRIPI_AUDIO_EP_NONE           = 0u,
    TRIPI_AUDIO_EP_TRANSCRIPTIONS = 1u << 0,
    TRIPI_AUDIO_EP_TRANSLATIONS   = 1u << 1,
    TRIPI_AUDIO_EP_SPEECH         = 1u << 2
};

/* ============================================================================
 * Error Codes & Cooperative Cancellation Token
 * ============================================================================ */

typedef enum {
    TRIPI_AUDIO_OK                        =   0,
    TRIPI_AUDIO_ERR_INVALID_ARG           =  -1,
    TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED =  -2, /* Fail-closed: checkpoint not verified */
    TRIPI_AUDIO_ERR_CORRUPT_WAV           =  -3, /* Malformed/truncated WAV or non-finite PCM */
    TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT    =  -4, /* Unsupported WAV codec/bits or output fmt */
    TRIPI_AUDIO_ERR_DURATION_LIMIT        =  -5, /* Exceeds max audio duration cap */
    TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT     =  -6, /* Sample rate outside [min, max] */
    TRIPI_AUDIO_ERR_BUFFER_LIMIT          =  -7, /* Output/PCM byte budget exceeded */
    TRIPI_AUDIO_ERR_CANCELLED             =  -8, /* Cooperative cancellation signaled */
    TRIPI_AUDIO_ERR_INVALID_JSON          =  -9, /* Strict /v1/audio JSON validation failed */
    TRIPI_AUDIO_ERR_INVALID_UTF8          = -10, /* Invalid UTF-8 or disallowed control bytes */
    TRIPI_AUDIO_ERR_TEXT_TOO_LONG         = -11, /* TTS text empty or exceeds max_text_bytes */
    TRIPI_AUDIO_ERR_UNKNOWN_VOICE         = -12, /* Voice not in verified voice registry */
    TRIPI_AUDIO_ERR_INVALID_SPEED         = -13, /* TTS speed outside [0.25, 4.0] or non-finite */
    TRIPI_AUDIO_ERR_BACKEND_FAILED        = -14, /* Injected acoustic/vocoder/ASR backend error */
    TRIPI_AUDIO_ERR_OOM                   = -15  /* Memory allocation failure */
} TriPiAudioError;

const char *tripi_audio_strerror(TriPiAudioError err);

/* TSan-safe cooperative cancellation token (C11 & C++17 compatible). */
typedef struct {
    int cancelled;
} TriPiAudioCancelToken;

static inline void tripi_audio_cancel_init(TriPiAudioCancelToken *tok) {
    if (tok) __atomic_store_n(&tok->cancelled, 0, __ATOMIC_RELAXED);
}

static inline void tripi_audio_cancel_signal(TriPiAudioCancelToken *tok) {
    if (tok) __atomic_store_n(&tok->cancelled, 1, __ATOMIC_RELEASE);
}

static inline bool tripi_audio_cancel_is_set(const TriPiAudioCancelToken *tok) {
    if (!tok) return false;
    return __atomic_load_n(&tok->cancelled, __ATOMIC_ACQUIRE) != 0;
}

/* Validate a 64-hex SHA-256 digest string (must be 64 hex chars and non-zero). */
bool tripi_audio_is_valid_sha256_hex(const char *hex);

/* Compute Real-Time Factor: wall_seconds / audio_seconds.
 * Rejects non-finite inputs, negative wall time, or non-positive audio duration. */
TriPiAudioError tripi_audio_compute_rtf(double wall_seconds,
                                        double audio_seconds,
                                        double *out_rtf);

/* ============================================================================
 * Separate ASR & TTS Verified-Checkpoint Capability Contracts
 * ============================================================================ */

typedef struct {
    char     model_id[TRIPI_AUDIO_MODEL_ID_MAX];
    char     checkpoint_sha256[TRIPI_SHA256_HEX];
    bool     verified;                 /* Must be true to advertise/execute ASR */
    bool     supports_translation;     /* Enables /v1/audio/translations when verified */
    bool     supports_timestamps;      /* Enables verbose_json segment timestamps */
    uint32_t target_sample_rate;       /* Default 16000 Hz */
    uint32_t n_mels;                   /* 80 or 128 */
    uint32_t max_duration_s;           /* Hard capped at <= 300s */
    uint32_t max_sample_rate;          /* Hard capped at <= 192000 Hz */
    size_t   max_output_bytes;         /* Max decoded PCM/feature/response buffer bytes */
} TriPiAsrCapability;

typedef struct {
    char     voice_id[TRIPI_AUDIO_VOICE_ID_MAX];
    char     language[TRIPI_AUDIO_LANG_MAX];
    char     asset_sha256[TRIPI_SHA256_HEX];
    uint32_t sample_rate;
    bool     verified;
} TriPiTtsVoiceAsset;

typedef struct {
    char               model_id[TRIPI_AUDIO_MODEL_ID_MAX];
    char               checkpoint_sha256[TRIPI_SHA256_HEX];
    bool               verified;       /* Must be true to advertise/execute TTS */
    uint32_t           output_sample_rate;
    uint32_t           max_text_bytes; /* Hard capped at <= 16384 */
    uint32_t           max_duration_s; /* Hard capped at <= 300s */
    size_t             max_output_bytes;
    TriPiTtsVoiceAsset voices[TRIPI_AUDIO_MAX_VOICES];
    size_t             n_voices;
} TriPiTtsCapability;

/* Initialize capabilities to fail-closed unverified defaults. */
void tripi_audio_asr_capability_init(TriPiAsrCapability *cap);
void tripi_audio_tts_capability_init(TriPiTtsCapability *cap);

/* Register a verified voice asset into a TTS capability registry. */
TriPiAudioError tripi_audio_tts_register_voice(TriPiTtsCapability *cap,
                                               const char *voice_id,
                                               const char *language,
                                               const char *asset_sha256,
                                               uint32_t sample_rate,
                                               bool verified,
                                               char *err,
                                               size_t err_cap);

/* Look up a verified voice by ID. Returns NULL if missing or unverified. */
const TriPiTtsVoiceAsset *tripi_audio_tts_find_verified_voice(
    const TriPiTtsCapability *cap,
    const char *voice_id);

/* Fail-closed route guards. Never permit unverified checkpoints. */
TriPiAudioError tripi_audio_asr_route_allowed(const TriPiAsrCapability *cap,
                                              bool is_translation,
                                              char *err,
                                              size_t err_cap);

TriPiAudioError tripi_audio_tts_route_allowed(const TriPiTtsCapability *cap,
                                              char *err,
                                              size_t err_cap);

/* Return bitmask of /v1/audio endpoints safe to advertise (0 if unverified). */
uint32_t tripi_audio_advertised_endpoints(const TriPiAsrCapability *asr_cap,
                                          const TriPiTtsCapability *tts_cap);

/* ============================================================================
 * X7-A: ASR Frontend (WAV Parse, Resample, Log-Mel, Chunking, WER, OpenAI JSON)
 * ============================================================================ */

typedef struct {
    uint32_t min_sample_rate;   /* Default 8000 */
    uint32_t max_sample_rate;   /* Default 192000 */
    uint16_t max_channels;      /* Default 8 */
    uint32_t max_duration_s;    /* Default 300, hard cap 300 */
    size_t   max_output_bytes;  /* Default 64 MiB */
} TriPiWavLimits;

typedef struct {
    float   *samples;           /* Owned mono float32 samples in [-1.0, 1.0] */
    size_t   n_samples;
    uint32_t sample_rate;
    uint16_t orig_channels;
    uint16_t orig_bits_per_sample;
    uint16_t orig_audio_format; /* 1 = PCM, 3 = IEEE float */
    double   duration_s;
    char     wav_sha256[TRIPI_SHA256_HEX];
} TriPiAudioPcmBuffer;

void tripi_audio_wav_limits_default(TriPiWavLimits *limits);
void tripi_audio_pcm_free(TriPiAudioPcmBuffer *pcm);

/* Strict RIFF/WAVE parser supporting PCM16 and IEEE float32 (including
 * WAVE_FORMAT_EXTENSIBLE), downmixing multi-channel input to mono float32. */
TriPiAudioError tripi_audio_wav_parse(const uint8_t *wav_bytes,
                                      size_t wav_len,
                                      const TriPiWavLimits *limits,
                                      const TriPiAudioCancelToken *cancel,
                                      TriPiAudioPcmBuffer *out_pcm,
                                      char *err,
                                      size_t err_cap);

typedef enum {
    TRIPI_AUDIO_RESAMPLE_POLYPHASE_SINC = 0, /* Windowed-sinc anti-aliased default */
    TRIPI_AUDIO_RESAMPLE_LINEAR         = 1  /* Fast linear interpolation */
} TriPiAudioResampleMode;

/* Resample mono float32 audio from src_sr to dst_sr (typically 16000 Hz). */
TriPiAudioError tripi_audio_resample_mono(const float *src_samples,
                                          size_t src_len,
                                          uint32_t src_sr,
                                          uint32_t dst_sr,
                                          TriPiAudioResampleMode mode,
                                          size_t max_output_bytes,
                                          const TriPiAudioCancelToken *cancel,
                                          TriPiAudioPcmBuffer *out_pcm,
                                          char *err,
                                          size_t err_cap);

typedef struct {
    uint32_t sample_rate;       /* Default 16000 */
    uint32_t n_fft;             /* Default 400 (25ms @ 16kHz) */
    uint32_t hop_length;        /* Default 160 (10ms @ 16kHz) */
    uint32_t n_mels;            /* 80 or 128 */
    double   f_min_hz;          /* Default 0.0 */
    double   f_max_hz;          /* Default 0.0 -> sample_rate / 2.0 */
    bool     whisper_clamp_norm;/* false: log10(max(e,1e-10)); true: Whisper clamp/scale */
    size_t   max_output_bytes;  /* Default 64 MiB */
} TriPiMelConfig;

typedef struct {
    float   *data;              /* Owned [n_mels * n_frames] row-major (mel-major) */
    uint32_t n_mels;
    uint32_t n_frames;
    uint32_t n_fft;
    uint32_t hop_length;
    uint32_t sample_rate;
    float    min_val;
    float    max_val;
} TriPiLogMelSpec;

void tripi_audio_mel_config_default(TriPiMelConfig *cfg);
void tripi_audio_log_mel_free(TriPiLogMelSpec *spec);

/* Extract Hann-windowed STFT + triangular Mel filterbank log-mel spectrogram. */
TriPiAudioError tripi_audio_extract_log_mel(const float *samples,
                                            size_t n_samples,
                                            const TriPiMelConfig *cfg,
                                            const TriPiAudioCancelToken *cancel,
                                            TriPiLogMelSpec *out_spec,
                                            char *err,
                                            size_t err_cap);

/* Exact OpenAI Whisper log-mel extractor:
 *   - Pads/trims 16 kHz mono PCM to target_frames * hop_length (default 3000 * 160 = 480000)
 *   - Reflect-pads by n_fft/2 on both ends (torch.stft center=True, pad_mode='reflect')
 *   - Drops final frame (stft[..., :-1]) so 480000 samples -> exact 3000 frames
 *   - Periodic Hann window, n_fft=400, hop=160, Slaney Mel filterbank (80 or 128 bins)
 *   - log10(max(e, 1e-10)) -> clamp(max - 8.0) -> (v + 4.0) / 4.0 */
TriPiAudioError tripi_audio_extract_whisper_log_mel(const float *samples,
                                                    size_t n_samples,
                                                    uint32_t n_mels,
                                                    uint32_t target_frames,
                                                    const TriPiAudioCancelToken *cancel,
                                                    TriPiLogMelSpec *out_spec,
                                                    char *err,
                                                    size_t err_cap);

/* Utility: map a frequency in Hz to its nearest mel bin index for cfg. */
int32_t tripi_audio_hz_to_mel_bin(double freq_hz, const TriPiMelConfig *cfg);

/* Bounded 30s ASR segment chunking with overlap and exact core-window ownership. */
typedef struct {
    uint32_t chunk_index;
    size_t   start_sample;
    size_t   end_sample;        /* Exclusive */
    size_t   core_start_sample; /* Non-overlapping stitch start */
    size_t   core_end_sample;   /* Non-overlapping stitch end (exclusive) */
    double   start_s;
    double   end_s;
    double   core_start_s;
    double   core_end_s;
} TriPiAsrChunk;

TriPiAudioError tripi_audio_plan_asr_chunks(size_t total_samples,
                                            uint32_t sample_rate,
                                            uint32_t chunk_duration_s,
                                            uint32_t overlap_s,
                                            TriPiAsrChunk *out_chunks,
                                            size_t max_chunks,
                                            size_t *out_n_chunks,
                                            char *err,
                                            size_t err_cap);

/* Levenshtein Word Error Rate (WER) evaluation helper. */
typedef struct {
    size_t ref_words;
    size_t hyp_words;
    size_t substitutions;
    size_t insertions;
    size_t deletions;
    size_t edit_distance;
    double wer;
} TriPiAsrWerMetrics;

TriPiAudioError tripi_audio_compute_wer(const char *reference,
                                        const char *hypothesis,
                                        bool normalize_case_punct,
                                        TriPiAsrWerMetrics *out_metrics);

/* /v1/audio/transcriptions & /v1/audio/translations contracts. */
typedef enum {
    TRIPI_AUDIO_ASR_FMT_JSON         = 0,
    TRIPI_AUDIO_ASR_FMT_TEXT         = 1,
    TRIPI_AUDIO_ASR_FMT_VERBOSE_JSON = 2
} TriPiAsrResponseFormat;

TriPiAudioError tripi_audio_parse_asr_response_format(const char *fmt_str,
                                                      TriPiAsrResponseFormat *out_fmt);

typedef struct {
    uint32_t id;
    uint32_t seek;
    double   start_s;
    double   end_s;
    char    *text;              /* Owned NUL-terminated UTF-8 */
    double   avg_logprob;
    double   no_speech_prob;
} TriPiAsrSegment;

typedef struct {
    bool              is_translation;
    char              language[TRIPI_AUDIO_LANG_MAX];
    double            audio_duration_s;
    double            wall_s;
    double            rtf;
    char             *text;     /* Owned full concatenated UTF-8 transcript */
    TriPiAsrSegment  *segments; /* Owned array [n_segments] */
    size_t            n_segments;
} TriPiAsrResult;

void tripi_audio_asr_result_free(TriPiAsrResult *res);

/* Injectable per-chunk ASR decoder callback.
 * Callback fills out_text_buf (NUL-terminated) and optional avg_logprob/no_speech_prob. */
typedef struct {
    uint32_t                     chunk_index;
    uint32_t                     total_chunks;
    bool                         is_translation;
    const char                  *language_hint;
    const TriPiAsrChunk         *chunk;
    const TriPiLogMelSpec       *log_mel;
    const TriPiAudioCancelToken *cancel;
} TriPiAsrChunkInput;

typedef struct {
    char   *text;               /* Caller-allocated or callback-allocated via out_text_buf */
    size_t  text_cap;
    double  avg_logprob;
    double  no_speech_prob;
    char    detected_language[TRIPI_AUDIO_LANG_MAX]; /* Optional: filled by ASR backend */
} TriPiAsrChunkOutput;

typedef TriPiAudioError (*TriPiAsrDecodeChunkFn)(const TriPiAsrChunkInput *in,
                                                 TriPiAsrChunkOutput *out,
                                                 void *ctx,
                                                 char *err,
                                                 size_t err_cap);

typedef struct {
    bool                   is_translation;
    char                   language_hint[TRIPI_AUDIO_LANG_MAX];
    uint32_t               chunk_duration_s; /* Default 30 (<= 30) */
    uint32_t               overlap_s;        /* Default 2 */
    TriPiAudioResampleMode resample_mode;    /* Default POLYPHASE_SINC */
    TriPiMelConfig         mel_cfg;
} TriPiAsrRunOptions;

void tripi_audio_asr_run_options_default(TriPiAsrRunOptions *opts);

/* Execute bounded ASR pipeline (fail-closed on unverified capability). */
TriPiAudioError tripi_audio_asr_run(const TriPiAsrCapability *cap,
                                    const uint8_t *wav_bytes,
                                    size_t wav_len,
                                    const TriPiAsrRunOptions *opts,
                                    TriPiAsrDecodeChunkFn decode_fn,
                                    void *decode_ctx,
                                    const TriPiAudioCancelToken *cancel,
                                    TriPiAsrResult *out_res,
                                    char *err,
                                    size_t err_cap);

/* Serialize TriPiAsrResult into json / text / verbose_json response bytes.
 * Caller frees *out_body via free(). */
TriPiAudioError tripi_audio_asr_serialize_response(const TriPiAsrResult *res,
                                                   TriPiAsrResponseFormat fmt,
                                                   size_t max_output_bytes,
                                                   char **out_body,
                                                   size_t *out_len,
                                                   const char **out_content_type,
                                                   char *err,
                                                   size_t err_cap);

/* ============================================================================
 * X7-B: TTS Frontend (Normalize, /v1/audio/speech, Acoustic+Vocoder, WAV Enc)
 * ============================================================================ */

typedef enum {
    TRIPI_AUDIO_TTS_FMT_WAV = 0, /* 16-bit PCM RIFF/WAVE */
    TRIPI_AUDIO_TTS_FMT_PCM = 1  /* Raw signed 16-bit little-endian mono PCM */
} TriPiTtsResponseFormat;

typedef struct {
    char                   model[TRIPI_AUDIO_MODEL_ID_MAX];
    char                  *input;             /* Owned normalized UTF-8 text */
    size_t                 input_len;
    char                   voice[TRIPI_AUDIO_VOICE_ID_MAX];
    TriPiTtsResponseFormat response_format;   /* Default WAV */
    double                 speed;             /* Strictly in [0.25, 4.0], default 1.0 */
} TriPiTtsSpeechRequest;

void tripi_audio_tts_request_free(TriPiTtsSpeechRequest *req);

/* Strict UTF-8 validation + bounded whitespace normalization for TTS input.
 * Caller frees *out_norm via free(). */
TriPiAudioError tripi_audio_tts_normalize_text(const char *raw_text,
                                               size_t raw_len,
                                               size_t max_text_bytes,
                                               char **out_norm,
                                               size_t *out_norm_len,
                                               char *err,
                                               size_t err_cap);

/* Strict /v1/audio/speech JSON request parser and validator.
 * Rejects duplicate/unknown keys, invalid UTF-8, oversized input, unknown voice,
 * unsupported response_format, and speed outside [0.25, 4.0].
 * Note: enforces verified TTS capability gate BEFORE admitting the request. */
TriPiAudioError tripi_audio_tts_parse_speech_request(const TriPiTtsCapability *cap,
                                                     const char *json_body,
                                                     size_t json_len,
                                                     TriPiTtsSpeechRequest *out_req,
                                                     char *err,
                                                     size_t err_cap);

/* Write a 44-byte RIFF/WAVE PCM16 mono header (data_bytes may be 0xFFFFFFFFu for streaming). */
void tripi_audio_wav_header_write(uint8_t hdr[44], uint32_t sample_rate, uint32_t data_bytes);

/* Bounded raw signed 16-bit LE mono PCM encoder (no RIFF header).
 * Caller frees *out_pcm via free(). */
TriPiAudioError tripi_audio_pcm16_encode_raw(const float *samples,
                                             size_t n_samples,
                                             size_t max_output_bytes,
                                             const TriPiAudioCancelToken *cancel,
                                             uint8_t **out_pcm,
                                             size_t *out_pcm_len,
                                             char *err,
                                             size_t err_cap);

/* Bounded PCM16 mono WAV encoder (44-byte RIFF/WAVE header + signed 16-bit LE).
 * Caller frees *out_wav via free(). */
TriPiAudioError tripi_audio_wav_encode_pcm16(const float *samples,
                                             size_t n_samples,
                                             uint32_t sample_rate,
                                             size_t max_output_bytes,
                                             const TriPiAudioCancelToken *cancel,
                                             uint8_t **out_wav,
                                             size_t *out_wav_len,
                                             char *err,
                                             size_t err_cap);

/* Injectable two-stage TTS backend contract:
 *   1. Acoustic generation: normalized text + voice + speed -> acoustic frames
 *   2. Waveform vocoder:    acoustic frames -> mono float32 waveform */
typedef struct {
    const char                  *normalized_text;
    size_t                       text_len;
    const TriPiTtsVoiceAsset    *voice;
    double                       speed;
    uint32_t                     sample_rate;
    size_t                       max_frames;
    const TriPiAudioCancelToken *cancel;
} TriPiTtsAcousticInput;

typedef struct {
    float   *frames;            /* Allocated by acoustic_fn via malloc/calloc; freed by runner */
    size_t   n_frames;
    uint32_t frame_dim;
} TriPiTtsAcousticFrames;

typedef struct {
    const float                 *frames;
    size_t                       n_frames;
    uint32_t                     frame_dim;
    const TriPiTtsVoiceAsset    *voice;
    double                       speed;
    uint32_t                     sample_rate;
    const TriPiAudioCancelToken *cancel;
} TriPiTtsVocoderInput;

typedef TriPiAudioError (*TriPiTtsAcousticFn)(const TriPiTtsAcousticInput *in,
                                              TriPiTtsAcousticFrames *out_frames,
                                              void *ctx,
                                              char *err,
                                              size_t err_cap);

typedef TriPiAudioError (*TriPiTtsVocoderFn)(const TriPiTtsVocoderInput *in,
                                             float *out_pcm_f32,
                                             size_t max_samples,
                                             size_t *out_n_samples,
                                             void *ctx,
                                             char *err,
                                             size_t err_cap);

typedef struct {
    uint8_t               *audio_bytes;     /* Owned WAV or raw PCM16 output */
    size_t                 audio_len;
    TriPiTtsResponseFormat format;
    const char            *content_type;    /* "audio/wav" or "audio/pcm" */
    uint32_t               sample_rate;
    size_t                 n_samples;
    double                 audio_duration_s;
    double                 wall_s;
    double                 rtf;
    char                   output_sha256[TRIPI_SHA256_HEX];
} TriPiTtsResult;

void tripi_audio_tts_result_free(TriPiTtsResult *res);

/* Execute bounded TTS pipeline (fail-closed on unverified capability/voice). */
TriPiAudioError tripi_audio_tts_run(const TriPiTtsCapability *cap,
                                    const TriPiTtsSpeechRequest *req,
                                    TriPiTtsAcousticFn acoustic_fn,
                                    void *acoustic_ctx,
                                    TriPiTtsVocoderFn vocoder_fn,
                                    void *vocoder_ctx,
                                    const TriPiAudioCancelToken *cancel,
                                    TriPiTtsResult *out_res,
                                    char *err,
                                    size_t err_cap);

/* ============================================================================
 * Backend Binding Contracts (Whisper ASR & Kokoro TTS Integration Seams)
 * ============================================================================ */

typedef struct {
    TriPiAsrCapability    cap;
    TriPiAsrDecodeChunkFn decode_fn;
    void                 *ctx;
} TriPiAudioAsrBackend;

typedef struct {
    TriPiTtsCapability cap;
    TriPiTtsAcousticFn acoustic_fn;
    void              *acoustic_ctx;
    TriPiTtsVocoderFn  vocoder_fn;
    void              *vocoder_ctx;
} TriPiAudioTtsBackend;

TriPiAudioError tripi_audio_asr_run_backend(const TriPiAudioAsrBackend *backend,
                                            const uint8_t *wav_bytes,
                                            size_t wav_len,
                                            const TriPiAsrRunOptions *opts,
                                            const TriPiAudioCancelToken *cancel,
                                            TriPiAsrResult *out_res,
                                            char *err,
                                            size_t err_cap);

TriPiAudioError tripi_audio_tts_run_backend(const TriPiAudioTtsBackend *backend,
                                            const TriPiTtsSpeechRequest *req,
                                            const TriPiAudioCancelToken *cancel,
                                            TriPiTtsResult *out_res,
                                            char *err,
                                            size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_AUDIO_H */
