/*
 * tripi_kokoro.h - Real Pure-C11 Kokoro-82M TTS Engine + Self-Contained G2P.
 *
 * Strictly ZERO external dependencies (NO espeak-ng, NO Python, NO ICU):
 *   - Loads kokoro-v1_0.safetensors (548 F32 tensors: PLBERT ALBERT shared layers,
 *     bert_encoder, text_encoder 3x Conv+LN+BiLSTM, ProsodyPredictor duration/F0/N
 *     BiLSTM+AdaIN, Decoder iSTFTNet upsample+AdaINResBlock1+Snake1D+HnNSF+iSTFT)
 *     + config.json (114-entry phoneme vocab IDs 1..177) + voices/<name>.safetensors
 *     ("voice" F32 [510, 1, 256]).
 *   - Built-in English text normalizer (numbers, ordinals, currency, percentages,
 *     time, abbreviations, punctuation pause mapping), compiled-in ~430 KiB .rodata
 *     Misaki IPA lexicon (21,862 words), optional external lexicon override file,
 *     English morphological stemmer + Letter-to-Sound (LTS) rule fallback for OOV,
 *     and raw IPA passthrough (/.../ inline or explicit phonemes_mode flag).
 *   - Produces 24 kHz mono float32 PCM / WAV + sentence-chunked streaming synthesis.
 *   - ARMv9.2 NEON matvec/conv1d acceleration via TriPiExecutor + portable x86_64.
 *
 * Pure C11 with C++17 compatibility; thread-safe concurrent synthesis; zero abort()/exit().
 */
#ifndef TRIPI_KOKORO_H
#define TRIPI_KOKORO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_audio.h"
#include "tripi_executor.h"
#include "tripi_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_KOKORO_SAMPLE_RATE          24000u
#define TRIPI_KOKORO_MAX_PHONEME_TOKENS   510u
#define TRIPI_KOKORO_MAX_UPSAMPLES        4u
#define TRIPI_KOKORO_MAX_RESBLOCK_KERNELS 4u

typedef struct {
    /* Core architecture (loaded dynamically from config.json + checkpoint shapes) */
    uint32_t n_token;                   /* 178 */
    uint32_t hidden_dim;                /* 512 */
    uint32_t style_dim;                 /* 128 */
    uint32_t n_layer;                   /* 3 */
    uint32_t max_dur;                   /* 50 */
    uint32_t text_encoder_kernel_size;  /* 5 */
    uint32_t n_mels;                    /* 80 */

    /* PLBERT (ALBERT shared layer) */
    uint32_t plbert_emb_dim;            /* 128 (inferred from word_embeddings) */
    uint32_t plbert_hidden_size;        /* 768 */
    uint32_t plbert_num_heads;          /* 12 */
    uint32_t plbert_intermediate_size;  /* 2048 */
    uint32_t plbert_max_pos;            /* 512 */
    uint32_t plbert_num_layers;         /* 12 */

    /* iSTFTNet vocoder */
    uint32_t upsample_initial_channel;  /* 512 */
    uint32_t decode_encode_channels;    /* 1024 (inferred from decoder.encode) */
    uint32_t asr_res_channels;          /* 64 (inferred from decoder.asr_res) */
    uint32_t n_upsamples;               /* 2 */
    uint32_t upsample_rates[TRIPI_KOKORO_MAX_UPSAMPLES];
    uint32_t upsample_kernels[TRIPI_KOKORO_MAX_UPSAMPLES];
    uint32_t n_resblock_kernels;        /* 3 */
    uint32_t resblock_kernels[TRIPI_KOKORO_MAX_RESBLOCK_KERNELS];
    uint32_t resblock_dilations[TRIPI_KOKORO_MAX_RESBLOCK_KERNELS][3];
    uint32_t gen_istft_n_fft;           /* 20 */
    uint32_t gen_istft_hop_size;        /* 5 */
    uint32_t harmonic_num;              /* 8 (9 total harmonics incl. fundamental) */
    uint32_t sample_rate;               /* 24000 */
    uint32_t vocab_count;               /* 114 */
} TriPiKokoroConfig;

typedef struct {
    const char    *model_id;            /* Optional override (default "kokoro-82m") */
    const char    *config_path;         /* Optional explicit config.json path */
    const char    *voices_dir;          /* Optional explicit voices/ dir path */
    const char    *lexicon_override;    /* Optional external word<TAB>ipa lexicon file */
    int            n_threads;           /* 0 -> 1 */
    TriPiExecutor *executor;            /* Optional borrowed shared TriPiExecutor */
} TriPiKokoroLoadOptions;

typedef struct {
    const char *voice;                  /* Voice ID (e.g. "af_heart", or comma-blend "af_heart,am_adam") */
    float       speed;                  /* Speech speed in [0.25, 4.0], default 1.0 */
    bool        phonemes_mode;          /* true: treat entire input as raw Kokoro/Misaki IPA */
    uint64_t    seed;                   /* Deterministic PRNG seed for SineGen phase/noise */
    size_t      max_samples;            /* Hard ceiling on generated samples (0 -> default 120s) */
} TriPiKokoroSynthOptions;

/* Streaming callback invoked per synthesized sentence/clause chunk (24 kHz mono f32).
 * Return TRIPI_AUDIO_OK to continue or an error code (e.g. CANCELLED) to stop. */
typedef TriPiAudioError (*TriPiKokoroChunkCb)(const float *pcm_f32,
                                              size_t n_samples,
                                              uint32_t sample_rate,
                                              uint32_t chunk_index,
                                              void *user);

typedef struct TriPiKokoro TriPiKokoro;

void tripi_kokoro_load_options_default(TriPiKokoroLoadOptions *opts);
void tripi_kokoro_synth_options_default(TriPiKokoroSynthOptions *opts);

/* Load Kokoro checkpoint from either:
 *   - Model directory containing kokoro-v1_0.safetensors (or model.safetensors),
 *     config.json, and voices/<name>.safetensors
 *   - Direct path to kokoro-v1_0.safetensors (looks for sibling config.json & voices/) */
TriPiAudioError tripi_kokoro_load(const char *path,
                                  const TriPiKokoroLoadOptions *opts,
                                  TriPiKokoro **out_kokoro,
                                  char *err,
                                  size_t err_cap);

void tripi_kokoro_free(TriPiKokoro *k);

/* Load / register an additional voice .safetensors file ("voice" F32 [N, 1, 2*style_dim]) */
TriPiAudioError tripi_kokoro_load_voice_file(TriPiKokoro *k,
                                             const char *voice_id,
                                             const char *safetensors_path,
                                             char *err,
                                             size_t err_cap);

/* Load an optional external lexicon override file (lines: "word<TAB>misaki_ipa" or "word ipa"). */
TriPiAudioError tripi_kokoro_load_lexicon_file(TriPiKokoro *k,
                                               const char *lexicon_path,
                                               char *err,
                                               size_t err_cap);

/* Introspection & Lexicon Stats */
const TriPiKokoroConfig *tripi_kokoro_config(const TriPiKokoro *k);
const char              *tripi_kokoro_model_id(const TriPiKokoro *k);
const char              *tripi_kokoro_sha256(const TriPiKokoro *k);
size_t                   tripi_kokoro_num_voices(const TriPiKokoro *k);
const char              *tripi_kokoro_voice_name(const TriPiKokoro *k, size_t idx);
size_t                   tripi_kokoro_builtin_lexicon_count(void);
size_t                   tripi_kokoro_builtin_lexicon_rodata_bytes(void);

/* Pure-C11 English Text Normalizer & G2P (usable standalone with k == NULL too!) */
TriPiAudioError tripi_kokoro_normalize_english(const char *text,
                                               char **out_norm,
                                               size_t *out_len);

/* Convert English text (with optional inline /ipa/ passthrough, or raw IPA when
 * phonemes_mode=true) into Kokoro Misaki UTF-8 IPA string. Caller frees *out_ipa. */
TriPiAudioError tripi_kokoro_text_to_ipa(const TriPiKokoro *k_opt,
                                         const char *text,
                                         bool phonemes_mode,
                                         char **out_ipa,
                                         size_t *out_len);

/* Convert a Misaki IPA string into Kokoro vocab token IDs (excluding outer BOS/EOS 0). */
TriPiAudioError tripi_kokoro_ipa_to_tokens(const TriPiKokoro *k_opt,
                                           const char *ipa_utf8,
                                           int32_t *out_ids,
                                           size_t max_ids,
                                           size_t *out_n_ids);

/* End-to-End Synthesis (24 kHz mono float32 PCM, or sentence-chunked streaming).
 * Caller frees *out_pcm via free(). */
TriPiAudioError tripi_kokoro_synthesize_pcm(const TriPiKokoro *k,
                                            const char *text,
                                            const TriPiKokoroSynthOptions *opts,
                                            const TriPiAudioCancelToken *cancel,
                                            float **out_pcm,
                                            size_t *out_n_samples,
                                            char *err,
                                            size_t err_cap);

TriPiAudioError tripi_kokoro_synthesize_stream(const TriPiKokoro *k,
                                               const char *text,
                                               const TriPiKokoroSynthOptions *opts,
                                               TriPiKokoroChunkCb chunk_cb,
                                               void *chunk_user,
                                               const TriPiAudioCancelToken *cancel,
                                               size_t *out_total_samples,
                                               char *err,
                                               size_t err_cap);

TriPiAudioError tripi_kokoro_synthesize_wav(const TriPiKokoro *k,
                                            const char *text,
                                            const TriPiKokoroSynthOptions *opts,
                                            const TriPiAudioCancelToken *cancel,
                                            uint8_t **out_wav,
                                            size_t *out_wav_len,
                                            char *err,
                                            size_t err_cap);

/* Integration with tripi_audio.h (TriPiTtsCapability & TriPiAudioTtsBackend) */
TriPiAudioError tripi_kokoro_fill_capability(const TriPiKokoro *k,
                                             TriPiTtsCapability *out_cap);
TriPiAudioError tripi_kokoro_make_audio_backend(const TriPiKokoro *k,
                                                TriPiAudioTtsBackend *out_backend);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_KOKORO_H */
