/*
 * tripi_whisper.h - Real Pure-C11 Whisper ASR Engine (HF SafeTensors & GGUF).
 *
 * Supports:
 *   - HuggingFace SafeTensors directories (model.safetensors + config.json +
 *     generation_config.json + vocab.json/merges.txt/added_tokens.json/tokenizer.json),
 *     including F32 whisper-small (80-mel, 768d/12enc/12dec/12h, vocab 51865) and
 *     F16 whisper-large-v3-turbo (128-mel, 1280d/32enc/4dec/20h, vocab 51866) with
 *     weight-tied proj_out and bias-free k_proj.
 *   - whisper.cpp GGUF checkpoints (F32 / F16 / Q8_0 + GGML dequant fallback).
 *   - Full pipeline: 16 kHz resample -> Slaney log-mel (80/128) -> 2x Conv1d GELU ->
 *     sinusoidal/learned pos-emb -> bidirectional Transformer encoder ->
 *     causal Transformer decoder with self-attn & precomputed cross-attn KV cache ->
 *     GPT-2 byte-level BPE decoding, language detection, timestamp tokens,
 *     temperature fallback (0.0, 0.2, ...), transcribe & translate modes, and
 *     >30s chunked windowing.
 *   - ARMv9.2 NEON F32/F16/Q8_0 acceleration via TriPiExecutor + portable x86_64 fallback.
 *
 * Pure C11 with C++17 compatibility; thread-safe concurrent decode; zero abort()/exit().
 */
#ifndef TRIPI_WHISPER_H
#define TRIPI_WHISPER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_audio.h"
#include "tripi_executor.h"
#include "tripi_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_WHISPER_MAX_TEMPS 8u

typedef enum {
    TRIPI_WHISPER_DTYPE_AUTO = 0, /* Keep native F32 or F16 from checkpoint */
    TRIPI_WHISPER_DTYPE_F32  = 1,
    TRIPI_WHISPER_DTYPE_F16  = 2,
    TRIPI_WHISPER_DTYPE_Q8_0 = 3,
} TriPiWhisperWeightDtype;

typedef enum {
    TRIPI_WHISPER_FMT_UNKNOWN     = 0,
    TRIPI_WHISPER_FMT_SAFETENSORS = 1,
    TRIPI_WHISPER_FMT_GGUF        = 2,
} TriPiWhisperModelFormat;

typedef struct {
    uint32_t                d_model;
    uint32_t                n_enc_layers;
    uint32_t                n_dec_layers;
    uint32_t                n_enc_heads;
    uint32_t                n_dec_heads;
    uint32_t                enc_ffn_dim;
    uint32_t                dec_ffn_dim;
    uint32_t                n_mels;                /* 80 or 128 */
    uint32_t                vocab_size;            /* e.g. 51865 or 51866 */
    uint32_t                max_source_positions;  /* e.g. 1500 (3000 mel frames / 2) */
    uint32_t                max_target_positions;  /* e.g. 448 */
    int32_t                 bos_id;
    int32_t                 eos_id;
    int32_t                 sot_id;
    int32_t                 pad_id;
    int32_t                 translate_id;
    int32_t                 transcribe_id;
    int32_t                 sot_prev_id;
    int32_t                 sot_lm_id;
    int32_t                 no_speech_id;
    int32_t                 no_timestamps_id;
    int32_t                 timestamp_begin_id;
    uint32_t                max_initial_timestamp_index; /* Default 50 (1.0s) */
    bool                    is_multilingual;
    bool                    scale_embedding;
    TriPiWhisperWeightDtype weight_dtype;
    TriPiWhisperModelFormat model_format;
} TriPiWhisperConfig;

typedef struct {
    const char             *model_id;     /* Optional model ID override (NULL -> basename) */
    int                     n_threads;    /* 0 -> 1 (or executor's active thread count) */
    TriPiWhisperWeightDtype weight_dtype; /* Default AUTO */
    TriPiExecutor          *executor;     /* Optional borrowed shared TriPiExecutor */
} TriPiWhisperLoadOptions;

typedef struct {
    bool     is_translation;                         /* false=transcribe, true=translate */
    bool     return_timestamps;                      /* Emit timestamp tokens & multi-segments */
    char     language[TRIPI_AUDIO_LANG_MAX];         /* Empty -> auto-detect language */
    const char *prompt;                              /* Optional conditioning prompt (UTF-8) */
    float    temperatures[TRIPI_WHISPER_MAX_TEMPS];  /* Default {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} */
    size_t   n_temperatures;                         /* 0 -> use default fallback ladder */
    float    compression_ratio_threshold;            /* Default 2.4 */
    float    logprob_threshold;                      /* Default -1.0 */
    float    no_speech_threshold;                    /* Default 0.6 */
    uint32_t max_tokens_per_chunk;                   /* 0 -> max_target_positions - 4 */
    uint64_t seed;                                   /* Deterministic PRNG seed for T > 0 */
    TriPiAudioResampleMode resample_mode;            /* Default POLYPHASE_SINC */
} TriPiWhisperDecodeOptions;

typedef struct TriPiWhisper TriPiWhisper;

void tripi_whisper_load_options_default(TriPiWhisperLoadOptions *opts);
void tripi_whisper_decode_options_default(TriPiWhisperDecodeOptions *opts);

/* Load a Whisper checkpoint from:
 *   - HuggingFace directory containing model.safetensors + config.json + tokenizer files
 *   - Direct path to model.safetensors (looks for sibling config.json / vocab files)
 *   - Direct path to whisper.cpp .gguf file
 * Returns TRIPI_AUDIO_OK on success. */
TriPiAudioError tripi_whisper_load(const char *path,
                                   const TriPiWhisperLoadOptions *opts,
                                   TriPiWhisper **out_whisper,
                                   char *err,
                                   size_t err_cap);

void tripi_whisper_free(TriPiWhisper *w);

/* Metadata & Capability Introspection */
const TriPiWhisperConfig *tripi_whisper_config(const TriPiWhisper *w);
const char               *tripi_whisper_model_id(const TriPiWhisper *w);
const char               *tripi_whisper_sha256(const TriPiWhisper *w);

/* Populate a verified TriPiAsrCapability or TriPiAudioAsrBackend bound to this model. */
TriPiAudioError tripi_whisper_fill_capability(const TriPiWhisper *w,
                                              TriPiAsrCapability *out_cap);
TriPiAudioError tripi_whisper_make_audio_backend(const TriPiWhisper *w,
                                                 TriPiAudioAsrBackend *out_backend);

/* Tokenizer & Language Helpers */
int32_t     tripi_whisper_lang_id(const TriPiWhisper *w, const char *lang_code);
const char *tripi_whisper_lang_name(const TriPiWhisper *w, int32_t token_id);
TriPiAudioError tripi_whisper_decode_tokens(const TriPiWhisper *w,
                                            const int32_t *ids,
                                            size_t n_ids,
                                            bool skip_special,
                                            char **out_utf8,
                                            size_t *out_len);

/* Low-level Encoder & Language Detection (thread-safe across concurrent calls). */
TriPiAudioError tripi_whisper_encode_mel(const TriPiWhisper *w,
                                         const TriPiLogMelSpec *mel,
                                         float **out_enc,
                                         size_t *out_enc_frames,
                                         const TriPiAudioCancelToken *cancel,
                                         char *err,
                                         size_t err_cap);

TriPiAudioError tripi_whisper_detect_language(const TriPiWhisper *w,
                                              const float *enc_out,
                                              size_t enc_frames,
                                              char out_lang[TRIPI_AUDIO_LANG_MAX],
                                              float *out_prob,
                                              int32_t *out_lang_id,
                                              char *err,
                                              size_t err_cap);

/* High-level End-to-End Transcription / Translation (supports >30s windowing). */
TriPiAudioError tripi_whisper_transcribe_pcm(const TriPiWhisper *w,
                                             const float *pcm_samples,
                                             size_t n_samples,
                                             uint32_t sample_rate,
                                             const TriPiWhisperDecodeOptions *opts,
                                             const TriPiAudioCancelToken *cancel,
                                             TriPiAsrResult *out_res,
                                             char *err,
                                             size_t err_cap);

TriPiAudioError tripi_whisper_transcribe_wav(const TriPiWhisper *w,
                                             const uint8_t *wav_bytes,
                                             size_t wav_len,
                                             const TriPiWhisperDecodeOptions *opts,
                                             const TriPiAudioCancelToken *cancel,
                                             TriPiAsrResult *out_res,
                                             char *err,
                                             size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_WHISPER_H */
