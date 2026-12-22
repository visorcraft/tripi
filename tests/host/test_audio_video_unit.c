/*
 * test_audio_video_unit.c - Standalone ASan+UBSan+LSan & TSan host verification
 *                           suite for Phase 10 X7 (ASR/TTS audio contracts) and
 *                           X8 (short video generation memory budgeter, temporal
 *                           chunking, spatial tiling & Linlon input-only guard).
 */
#define _POSIX_C_SOURCE 200809L

#include "tripi_audio.h"
#include "tripi_json.h"
#include "tripi_video_gen.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_PI 3.14159265358979323846
#define VALID_SHA_A "1111111111111111111111111111111111111111111111111111111111111111"
#define VALID_SHA_B "2222222222222222222222222222222222222222222222222222222222222222"
#define VALID_SHA_C "3333333333333333333333333333333333333333333333333333333333333333"
#define ZERO_SHA    "0000000000000000000000000000000000000000000000000000000000000000"

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, msg) do {                                            \
    g_checks++;                                                          \
    if (!(cond)) {                                                       \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);  \
        g_fails++;                                                       \
    }                                                                    \
} while (0)

/* ============================================================================
 * Synthetic WAV Builders (Host Test Utilities)
 * ============================================================================ */

static void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_f32_le(uint8_t *p, float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    put_u32_le(p, u);
}

static uint8_t *build_stereo_pcm16_wav(uint32_t sr, size_t n_frames,
                                       const float *ch0, const float *ch1,
                                       size_t *out_len) {
    size_t data_bytes = n_frames * 4u;
    size_t total = 44u + data_bytes;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return NULL;
    memcpy(buf + 0, "RIFF", 4);
    put_u32_le(buf + 4, (uint32_t)(36u + data_bytes));
    memcpy(buf + 8, "WAVE", 4);
    memcpy(buf + 12, "fmt ", 4);
    put_u32_le(buf + 16, 16u);
    put_u16_le(buf + 20, 1u);
    put_u16_le(buf + 22, 2u);
    put_u32_le(buf + 24, sr);
    put_u32_le(buf + 28, sr * 4u);
    put_u16_le(buf + 32, 4u);
    put_u16_le(buf + 34, 16u);
    memcpy(buf + 36, "data", 4);
    put_u32_le(buf + 40, (uint32_t)data_bytes);

    uint8_t *dp = buf + 44u;
    for (size_t i = 0; i < n_frames; i++) {
        int16_t s0 = (int16_t)lrintf(ch0[i] * 32767.0f);
        int16_t s1 = (int16_t)lrintf(ch1[i] * 32767.0f);
        uint16_t u0 = 0, u1 = 0;
        memcpy(&u0, &s0, 2);
        memcpy(&u1, &s1, 2);
        put_u16_le(dp + 0, u0);
        put_u16_le(dp + 2, u1);
        dp += 4;
    }
    *out_len = total;
    return buf;
}

static uint8_t *build_f32_wav(uint32_t sr, size_t n_frames,
                              const float *samples, size_t *out_len) {
    size_t data_bytes = n_frames * 4u;
    size_t total = 44u + data_bytes;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return NULL;
    memcpy(buf + 0, "RIFF", 4);
    put_u32_le(buf + 4, (uint32_t)(36u + data_bytes));
    memcpy(buf + 8, "WAVE", 4);
    memcpy(buf + 12, "fmt ", 4);
    put_u32_le(buf + 16, 16u);
    put_u16_le(buf + 20, 3u); /* IEEE float */
    put_u16_le(buf + 22, 1u);
    put_u32_le(buf + 24, sr);
    put_u32_le(buf + 28, sr * 4u);
    put_u16_le(buf + 32, 4u);
    put_u16_le(buf + 34, 32u);
    memcpy(buf + 36, "data", 4);
    put_u32_le(buf + 40, (uint32_t)data_bytes);
    for (size_t i = 0; i < n_frames; i++) {
        put_f32_le(buf + 44u + i * 4u, samples[i]);
    }
    *out_len = total;
    return buf;
}

/* ============================================================================
 * Suite 1: X7 ASR Frontend (WAV, Resample, Log-Mel, Chunking, WER, RTF, JSON)
 * ============================================================================ */

typedef struct {
    int  calls;
    bool cancel_after_first;
    TriPiAudioCancelToken *cancel_tok;
} MockAsrCtx;

static TriPiAudioError mock_asr_decode_chunk(const TriPiAsrChunkInput *in,
                                             TriPiAsrChunkOutput *out,
                                             void *ctx,
                                             char *err,
                                             size_t err_cap) {
    (void)err;
    (void)err_cap;
    MockAsrCtx *mc = (MockAsrCtx *)ctx;
    if (mc) mc->calls++;
    if (!in || !in->log_mel || in->log_mel->n_frames == 0u) {
        return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    }
    snprintf(out->text, out->text_cap,
             "%s chunk_%u \"quoted\" \\path",
             in->is_translation ? "translated" : "hello",
             in->chunk_index);
    out->avg_logprob    = -0.25;
    out->no_speech_prob = 0.01;
    if (mc && mc->cancel_after_first && mc->cancel_tok) {
        tripi_audio_cancel_signal(mc->cancel_tok);
    }
    return TRIPI_AUDIO_OK;
}

static void test_x7_asr_wav_and_limits(void) {
    char err[256] = {0};

    /* 1. Valid PCM16 stereo -> mono downmix */
    const size_t n = 1600;
    float *ch0 = (float *)malloc(n * sizeof(float));
    float *ch1 = (float *)malloc(n * sizeof(float));
    CHECK(ch0 && ch1, "alloc stereo channels");
    for (size_t i = 0; i < n; i++) {
        ch0[i] = 0.6f;
        ch1[i] = -0.2f; /* average = +0.2f */
    }
    size_t wav_len = 0;
    uint8_t *wav = build_stereo_pcm16_wav(16000u, n, ch0, ch1, &wav_len);
    CHECK(wav != NULL, "build stereo PCM16 WAV");

    TriPiAudioPcmBuffer pcm;
    TriPiAudioError rc = tripi_audio_wav_parse(wav, wav_len, NULL, NULL, &pcm, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "valid stereo PCM16 WAV parses cleanly");
    CHECK(pcm.n_samples == n && pcm.sample_rate == 16000u && pcm.orig_channels == 2u,
          "stereo WAV metadata matches");
    CHECK(fabsf(pcm.samples[100] - 0.2f) < 1e-3f, "stereo downmix average accurate");
    CHECK(tripi_audio_is_valid_sha256_hex(pcm.wav_sha256), "WAV SHA-256 populated");
    tripi_audio_pcm_free(&pcm);

    /* 2. Truncated WAV rejected */
    rc = tripi_audio_wav_parse(wav, wav_len - 10u, NULL, NULL, &pcm, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CORRUPT_WAV, "truncated WAV rejected");

    /* 3. Corrupt magic rejected */
    wav[0] = 'X';
    rc = tripi_audio_wav_parse(wav, wav_len, NULL, NULL, &pcm, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CORRUPT_WAV, "corrupt RIFF magic rejected");
    wav[0] = 'R';

    /* 4. Corrupt block_align rejected */
    put_u16_le(wav + 32, 8u);
    rc = tripi_audio_wav_parse(wav, wav_len, NULL, NULL, &pcm, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CORRUPT_WAV, "corrupt block_align rejected");
    put_u16_le(wav + 32, 4u);

    /* 5. Oversized duration rejected (10s clip vs 1s max_duration_s cap) */
    TriPiWavLimits tight_lim;
    tripi_audio_wav_limits_default(&tight_lim);
    tight_lim.max_duration_s = 1u;
    size_t big_n = 16000u * 2u; /* 2 seconds */
    float *zeros = (float *)calloc(big_n, sizeof(float));
    size_t big_len = 0;
    uint8_t *big_wav = build_f32_wav(16000u, big_n, zeros, &big_len);
    rc = tripi_audio_wav_parse(big_wav, big_len, &tight_lim, NULL, &pcm, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_DURATION_LIMIT, "oversized WAV duration rejected");

    /* 6. Valid IEEE float32 WAV succeeds under normal limits */
    zeros[500] = 0.75f;
    free(big_wav);
    big_wav = build_f32_wav(16000u, 800u, zeros, &big_len);
    rc = tripi_audio_wav_parse(big_wav, big_len, NULL, NULL, &pcm, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && fabsf(pcm.samples[500] - 0.75f) < 1e-6f,
          "valid IEEE float32 WAV decodes accurately");
    tripi_audio_pcm_free(&pcm);

    /* 7. NaN sample inside IEEE float32 WAV rejected */
    zeros[10] = (float)NAN;
    free(big_wav);
    big_wav = build_f32_wav(16000u, 800u, zeros, &big_len);
    rc = tripi_audio_wav_parse(big_wav, big_len, NULL, NULL, &pcm, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CORRUPT_WAV, "NaN IEEE float32 sample rejected");

    /* 8. Output buffer byte cap enforced */
    zeros[10] = 0.0f;
    free(big_wav);
    big_wav = build_f32_wav(16000u, 800u, zeros, &big_len);
    TriPiWavLimits byte_lim;
    tripi_audio_wav_limits_default(&byte_lim);
    byte_lim.max_output_bytes = 1024u; /* < 800 * 4 */
    rc = tripi_audio_wav_parse(big_wav, big_len, &byte_lim, NULL, &pcm, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_BUFFER_LIMIT, "WAV max_output_bytes cap enforced");

    /* 9. WAVE_FORMAT_EXTENSIBLE PCM16 parses cleanly */
    uint8_t ext_wav[68u + 8u];
    memset(ext_wav, 0, sizeof(ext_wav));
    memcpy(ext_wav + 0, "RIFF", 4);
    put_u32_le(ext_wav + 4, (uint32_t)(sizeof(ext_wav) - 8u));
    memcpy(ext_wav + 8, "WAVE", 4);
    memcpy(ext_wav + 12, "fmt ", 4);
    put_u32_le(ext_wav + 16, 40u);
    put_u16_le(ext_wav + 20, 0xFFFEu); /* WAVE_FORMAT_EXTENSIBLE */
    put_u16_le(ext_wav + 22, 1u);
    put_u32_le(ext_wav + 24, 16000u);
    put_u32_le(ext_wav + 28, 32000u);
    put_u16_le(ext_wav + 32, 2u);
    put_u16_le(ext_wav + 34, 16u);
    put_u16_le(ext_wav + 36, 22u); /* cbSize */
    put_u16_le(ext_wav + 38, 16u); /* valid bits */
    static const uint8_t pcm_guid[16] = {
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
        0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71
    };
    memcpy(ext_wav + 44, pcm_guid, 16);
    memcpy(ext_wav + 60, "data", 4);
    put_u32_le(ext_wav + 64, 8u); /* 4 mono PCM16 samples */
    put_u16_le(ext_wav + 68, 16384u);
    rc = tripi_audio_wav_parse(ext_wav, sizeof(ext_wav), NULL, NULL, &pcm, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && pcm.n_samples == 4u && fabsf(pcm.samples[0] - 0.5f) < 1e-3f,
          "WAVE_FORMAT_EXTENSIBLE PCM16 parses cleanly");
    tripi_audio_pcm_free(&pcm);

    free(big_wav);
    free(zeros);
    free(wav);
    free(ch0);
    free(ch1);
}

static void test_x7_asr_resample_and_logmel(void) {
    char err[256] = {0};

    /* Generate 1.0 s pure 1000 Hz sine wave at 44.1 kHz */
    const uint32_t src_sr = 44100u;
    const uint32_t dst_sr = 16000u;
    const double tone_hz  = 1000.0;
    const size_t src_n    = src_sr;
    float *src = (float *)malloc(src_n * sizeof(float));
    CHECK(src != NULL, "alloc 44.1kHz tone");
    for (size_t i = 0; i < src_n; i++) {
        src[i] = (float)(0.8 * sin(2.0 * TEST_PI * tone_hz * (double)i / (double)src_sr));
    }

    TriPiAudioPcmBuffer res;
    TriPiAudioError rc = tripi_audio_resample_mono(
        src, src_n, src_sr, dst_sr,
        TRIPI_AUDIO_RESAMPLE_POLYPHASE_SINC,
        TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES,
        NULL, &res, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "44.1kHz -> 16kHz polyphase sinc resample succeeds");
    CHECK(res.sample_rate == dst_sr && res.n_samples == dst_sr,
          "resampled 1.0s buffer has exact 16000 samples");

    /* Verify frequency accuracy in the interior (avoid edge transients) via
     * direct correlation against reference 1000 Hz sine and zero-crossing count. */
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    size_t zero_crossings = 0;
    for (size_t i = 200u; i < res.n_samples - 200u; i++) {
        double ref = 0.8 * sin(2.0 * TEST_PI * tone_hz * (double)i / (double)dst_sr);
        double got = (double)res.samples[i];
        dot    += ref * got;
        norm_a += ref * ref;
        norm_b += got * got;
        if (i > 200u && res.samples[i - 1u] <= 0.0f && res.samples[i] > 0.0f) {
            zero_crossings++;
        }
    }
    double corr = dot / sqrt(norm_a * norm_b);
    double measured_hz = (double)zero_crossings / ((double)(res.n_samples - 400u) / (double)dst_sr);
    CHECK(corr > 0.999, "44.1kHz->16kHz resampled 1kHz sine correlation > 0.999");
    CHECK(fabs(measured_hz - tone_hz) < 2.0, "resampled 1kHz sine frequency accurate within 2 Hz");

    /* Linear resampler also succeeds and preserves tone frequency */
    TriPiAudioPcmBuffer res_lin;
    rc = tripi_audio_resample_mono(src, src_n, src_sr, dst_sr,
                                   TRIPI_AUDIO_RESAMPLE_LINEAR,
                                   TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES,
                                   NULL, &res_lin, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && res_lin.n_samples == dst_sr, "linear resampler works");
    tripi_audio_pcm_free(&res_lin);

    /* Extract 80-bin Whisper-style STFT (n_fft=400, hop=160) log-mel spectrogram */
    TriPiMelConfig mcfg;
    tripi_audio_mel_config_default(&mcfg);
    mcfg.n_mels = 80u;
    TriPiLogMelSpec spec80;
    rc = tripi_audio_extract_log_mel(res.samples, res.n_samples, &mcfg, NULL, &spec80,
                                     err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "80-bin log-mel extraction succeeds");
    CHECK(spec80.n_mels == 80u && spec80.n_frames > 90u, "80-bin log-mel shape valid");

    bool all_finite = true;
    uint32_t peak_bin = 0;
    double peak_avg = -1e30;
    double sum_avg  = 0.0;
    for (uint32_t m = 0; m < spec80.n_mels; m++) {
        double msum = 0.0;
        for (uint32_t t = 2u; t < spec80.n_frames - 2u; t++) {
            float v = spec80.data[(size_t)m * spec80.n_frames + t];
            if (!isfinite(v)) all_finite = false;
            msum += (double)v;
        }
        double mavg = msum / (double)(spec80.n_frames - 4u);
        sum_avg += mavg;
        if (mavg > peak_avg) {
            peak_avg = mavg;
            peak_bin = m;
        }
    }
    double mean_avg = sum_avg / (double)spec80.n_mels;
    int32_t expected_bin = tripi_audio_hz_to_mel_bin(tone_hz, &mcfg);
    CHECK(all_finite, "all 80-bin log-mel values are finite");
    CHECK(expected_bin >= 0 && abs((int)peak_bin - (int)expected_bin) <= 1,
          "80-bin log-mel peak lands at expected 1kHz mel bin");
    CHECK(peak_avg - mean_avg > 3.0, "80-bin log-mel peak stands >30 dB above background");
    tripi_audio_log_mel_free(&spec80);

    /* Extract 128-bin log-mel with power-of-2 n_fft=512 + whisper clamp norm */
    mcfg.n_mels = 128u;
    mcfg.n_fft  = 512u;
    mcfg.whisper_clamp_norm = true;
    TriPiLogMelSpec spec128;
    rc = tripi_audio_extract_log_mel(res.samples, res.n_samples, &mcfg, NULL, &spec128,
                                     err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && spec128.n_mels == 128u && isfinite(spec128.max_val),
          "128-bin power-of-2 whisper-norm log-mel succeeds with finite bounds");
    tripi_audio_log_mel_free(&spec128);

    tripi_audio_pcm_free(&res);
    free(src);
}

static void test_x7_asr_chunking_wer_rtf_gate_and_json(void) {
    char err[256] = {0};

    /* 1. Segment chunking: 75s @ 16kHz -> 30s windows with 2s overlap */
    const size_t total_75s = 75u * 16000u;
    TriPiAsrChunk chunks[TRIPI_AUDIO_ASR_MAX_CHUNKS];
    size_t n_chunks = 0;
    TriPiAudioError rc = tripi_audio_plan_asr_chunks(total_75s, 16000u, 30u, 2u,
                                                     chunks, TRIPI_AUDIO_ASR_MAX_CHUNKS,
                                                     &n_chunks, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && n_chunks == 3u, "75s audio splits into 3 bounded <=30s chunks");
    CHECK(chunks[0].start_sample == 0u && chunks[0].core_start_sample == 0u, "chunk 0 starts at 0");
    CHECK(chunks[n_chunks - 1u].end_sample == total_75s &&
          chunks[n_chunks - 1u].core_end_sample == total_75s, "final chunk ends at total_samples");
    bool contiguous_core = true;
    for (size_t i = 0; i < n_chunks; i++) {
        if (chunks[i].end_sample - chunks[i].start_sample > 30u * 16000u) contiguous_core = false;
        if (i > 0u && chunks[i].core_start_sample != chunks[i - 1u].core_end_sample) {
            contiguous_core = false;
        }
    }
    CHECK(contiguous_core, "ASR chunk core intervals form exact contiguous partition");

    /* Oversized > 300s rejected */
    rc = tripi_audio_plan_asr_chunks(301u * 16000u, 16000u, 30u, 2u,
                                     chunks, TRIPI_AUDIO_ASR_MAX_CHUNKS, &n_chunks,
                                     err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_DURATION_LIMIT, "ASR chunk planner rejects >300s audio");

    /* 2. WER exactness */
    TriPiAsrWerMetrics wer;
    rc = tripi_audio_compute_wer("The quick, brown fox!", "the quick brown fox", true, &wer);
    CHECK(rc == TRIPI_AUDIO_OK && wer.wer == 0.0 && wer.edit_distance == 0u,
          "WER exact 0.0 on normalized identical transcript");

    /* 6 ref words: one two three four five six
     * hyp:         one twosub three five six extra
     * Unique optimal alignment: 1 sub (two->twosub), 1 del (four), 1 ins (extra) = 3/6 = 0.5 */
    rc = tripi_audio_compute_wer("one two three four five six",
                                 "one twosub three five six extra", true, &wer);
    CHECK(rc == TRIPI_AUDIO_OK && wer.ref_words == 6u && wer.edit_distance == 3u &&
          wer.substitutions == 1u && wer.deletions == 1u && wer.insertions == 1u &&
          fabs(wer.wer - 0.5) < 1e-12,
          "WER computes unique exact S=1, D=1, I=1, WER=0.5");

    /* Exact case-sensitive mode detects case mismatch */
    rc = tripi_audio_compute_wer("Hello World", "hello world", false, &wer);
    CHECK(rc == TRIPI_AUDIO_OK && wer.substitutions == 2u && fabs(wer.wer - 1.0) < 1e-12,
          "WER raw mode preserves case sensitivity");

    rc = tripi_audio_compute_wer("", "", true, &wer);
    CHECK(rc == TRIPI_AUDIO_OK && wer.wer == 0.0, "WER empty/empty is 0.0");

    /* 3. RTF math */
    double rtf = 0.0;
    CHECK(tripi_audio_compute_rtf(0.25, 2.0, &rtf) == TRIPI_AUDIO_OK && fabs(rtf - 0.125) < 1e-12,
          "RTF = 0.25 / 2.0 = 0.125");
    CHECK(tripi_audio_compute_rtf(1.0, 0.0, &rtf) == TRIPI_AUDIO_ERR_INVALID_ARG,
          "RTF rejects zero audio duration");
    CHECK(tripi_audio_compute_rtf(-0.1, 1.0, &rtf) == TRIPI_AUDIO_ERR_INVALID_ARG,
          "RTF rejects negative wall time");

    /* 4. Fail-closed capability gate when unverified */
    TriPiAsrCapability cap;
    tripi_audio_asr_capability_init(&cap);
    CHECK(tripi_audio_advertised_endpoints(&cap, NULL) == TRIPI_AUDIO_EP_NONE,
          "unverified ASR advertises 0 endpoints");

    float pcm_tone[1600];
    for (size_t i = 0; i < 1600u; i++) {
        pcm_tone[i] = (float)(0.5 * sin(2.0 * TEST_PI * 440.0 * (double)i / 16000.0));
    }
    uint8_t *wav = NULL;
    size_t wav_len = 0;
    rc = tripi_audio_wav_encode_pcm16(pcm_tone, 1600u, 16000u, 65536u, NULL,
                                      &wav, &wav_len, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "encode test WAV for ASR runner");

    MockAsrCtx mctx = {0, false, NULL};
    TriPiAsrResult ares;
    rc = tripi_audio_asr_run(&cap, wav, wav_len, NULL, mock_asr_decode_chunk, &mctx,
                             NULL, &ares, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED && mctx.calls == 0,
          "unverified ASR refused fail-closed without invoking backend");

    /* Verify transcription capability (translation still disabled) */
    snprintf(cap.model_id, sizeof(cap.model_id), "whisper-proto-verified");
    memcpy(cap.checkpoint_sha256, VALID_SHA_A, 65u);
    cap.verified = true;
    cap.supports_translation = false;
    CHECK(tripi_audio_advertised_endpoints(&cap, NULL) == TRIPI_AUDIO_EP_TRANSCRIPTIONS,
          "verified ASR advertises transcriptions only (independent of TTS/embeddings)");

    TriPiAsrRunOptions ropts;
    tripi_audio_asr_run_options_default(&ropts);
    ropts.is_translation = true;
    rc = tripi_audio_asr_run(&cap, wav, wav_len, &ropts, mock_asr_decode_chunk, &mctx,
                             NULL, &ares, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED && mctx.calls == 0,
          "unverified translation capability refused fail-closed");

    /* Verified transcription succeeds + serializers emit valid OpenAI payloads */
    ropts.is_translation = false;
    snprintf(ropts.language_hint, sizeof(ropts.language_hint), "en");
    rc = tripi_audio_asr_run(&cap, wav, wav_len, &ropts, mock_asr_decode_chunk, &mctx,
                             NULL, &ares, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && mctx.calls == 1 && ares.n_segments == 1u &&
          isfinite(ares.rtf) && ares.rtf >= 0.0,
          "verified ASR run succeeds with valid segment & RTF");

    char *body = NULL;
    size_t body_len = 0;
    const char *ctype = NULL;
    rc = tripi_audio_asr_serialize_response(&ares, TRIPI_AUDIO_ASR_FMT_JSON, 65536u,
                                            &body, &body_len, &ctype, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && strcmp(ctype, "application/json") == 0,
          "/v1/audio/transcriptions json serialization succeeds");
    TriPiJson *parsed = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0);
    CHECK(parsed != NULL && tripi_json_get_str(parsed, "text", NULL) != NULL &&
          strstr(tripi_json_get_str(parsed, "text", ""), "\"quoted\"") != NULL,
          "serialized ASR JSON parses strictly and preserves escaped quotes");
    tripi_json_free(parsed);
    free(body);

    rc = tripi_audio_asr_serialize_response(&ares, TRIPI_AUDIO_ASR_FMT_VERBOSE_JSON, 65536u,
                                            &body, &body_len, &ctype, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "verbose_json serialization succeeds");
    parsed = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0);
    CHECK(parsed != NULL &&
          strcmp(tripi_json_get_str(parsed, "task", ""), "transcribe") == 0 &&
          tripi_json_len(tripi_json_get(parsed, "segments")) == 1u,
          "verbose_json contains task, language, duration, text, segments");
    tripi_json_free(parsed);
    free(body);

    rc = tripi_audio_asr_serialize_response(&ares, TRIPI_AUDIO_ASR_FMT_TEXT, 65536u,
                                            &body, &body_len, &ctype, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && body_len > 0u && body[body_len - 1u] == '\n',
          "text format ends with newline");
    free(body);
    tripi_audio_asr_result_free(&ares);

    /* Verified /v1/audio/translations succeeds and emits task="translate" */
    cap.supports_translation = true;
    CHECK(tripi_audio_advertised_endpoints(&cap, NULL) ==
              (TRIPI_AUDIO_EP_TRANSCRIPTIONS | TRIPI_AUDIO_EP_TRANSLATIONS),
          "verified translation flag advertises both transcriptions and translations");
    ropts.is_translation = true;
    rc = tripi_audio_asr_run(&cap, wav, wav_len, &ropts, mock_asr_decode_chunk, &mctx,
                             NULL, &ares, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && ares.is_translation, "verified translation run succeeds");
    rc = tripi_audio_asr_serialize_response(&ares, TRIPI_AUDIO_ASR_FMT_VERBOSE_JSON, 65536u,
                                            &body, &body_len, &ctype, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "translation verbose_json succeeds");
    parsed = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0);
    CHECK(parsed != NULL && strcmp(tripi_json_get_str(parsed, "task", ""), "translate") == 0,
          "translation verbose_json emits task=translate");
    tripi_json_free(parsed);
    free(body);
    tripi_audio_asr_result_free(&ares);
    ropts.is_translation = false;

    /* 5. Cooperative cancellation aborts ASR cleanly */
    TriPiAudioCancelToken ctok;
    tripi_audio_cancel_init(&ctok);
    tripi_audio_cancel_signal(&ctok);
    mctx.calls = 0;
    rc = tripi_audio_asr_run(&cap, wav, wav_len, &ropts, mock_asr_decode_chunk, &mctx,
                             &ctok, &ares, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CANCELLED && mctx.calls == 0,
          "pre-cancelled ASR returns CANCELLED cleanly");

    free(wav);
}

/* ============================================================================
 * Suite 2: X7 TTS Frontend (/v1/audio/speech, Voice Registry, Round-Trip WAV)
 * ============================================================================ */

typedef struct {
    int  acoustic_calls;
    int  vocoder_calls;
    bool cancel_after_acoustic;
    TriPiAudioCancelToken *cancel_tok;
    size_t force_samples;
} MockTtsCtx;

static TriPiAudioError mock_tts_acoustic(const TriPiTtsAcousticInput *in,
                                         TriPiTtsAcousticFrames *out,
                                         void *ctx,
                                         char *err,
                                         size_t err_cap) {
    (void)err;
    (void)err_cap;
    MockTtsCtx *mc = (MockTtsCtx *)ctx;
    if (mc) mc->acoustic_calls++;
    size_t nf = 20u;
    float *fr = (float *)calloc(nf * 4u, sizeof(float));
    if (!fr) return TRIPI_AUDIO_ERR_OOM;
    for (size_t i = 0; i < nf; i++) {
        fr[i * 4u + 0u] = (float)(440.0 * in->speed); /* frequency hint */
    }
    out->frames    = fr;
    out->n_frames  = nf;
    out->frame_dim = 4u;
    if (mc && mc->cancel_after_acoustic && mc->cancel_tok) {
        tripi_audio_cancel_signal(mc->cancel_tok);
    }
    return TRIPI_AUDIO_OK;
}

static TriPiAudioError mock_tts_vocoder(const TriPiTtsVocoderInput *in,
                                        float *out_pcm_f32,
                                        size_t max_samples,
                                        size_t *out_n_samples,
                                        void *ctx,
                                        char *err,
                                        size_t err_cap) {
    (void)err;
    (void)err_cap;
    MockTtsCtx *mc = (MockTtsCtx *)ctx;
    if (mc) mc->vocoder_calls++;
    size_t want = (mc && mc->force_samples > 0u) ? mc->force_samples : (in->sample_rate / 4u);
    if (want > max_samples) {
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    double freq = (double)in->frames[0];
    for (size_t i = 0; i < want; i++) {
        out_pcm_f32[i] = (float)(0.5 * sin(2.0 * TEST_PI * freq * (double)i / (double)in->sample_rate));
    }
    *out_n_samples = want;
    return TRIPI_AUDIO_OK;
}

static void test_x7_tts_validation_roundtrip_and_caps(void) {
    char err[256] = {0};

    /* 1. Unverified TTS capability fails closed */
    TriPiTtsCapability cap;
    tripi_audio_tts_capability_init(&cap);
    CHECK(tripi_audio_advertised_endpoints(NULL, &cap) == TRIPI_AUDIO_EP_NONE,
          "unverified TTS advertises 0 endpoints");

    const char *good_json =
        "{\"model\":\"tts-proto-v1\",\"input\":\"  Hello\\t\\n  world!  \","
        "\"voice\":\"alloy\",\"response_format\":\"wav\",\"speed\":1.25}";
    TriPiTtsSpeechRequest req;
    TriPiAudioError rc = tripi_audio_tts_parse_speech_request(
        &cap, good_json, strlen(good_json), &req, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED,
          "/v1/audio/speech fails closed when TTS checkpoint unverified");

    /* Register verified TTS checkpoint + verified voice + unverified voice */
    snprintf(cap.model_id, sizeof(cap.model_id), "tts-proto-v1");
    memcpy(cap.checkpoint_sha256, VALID_SHA_B, 65u);
    cap.verified           = true;
    cap.output_sample_rate = 24000u;
    cap.max_text_bytes     = 64u;
    cap.max_duration_s     = 10u;
    cap.max_output_bytes   = 512u * 1024u;

    rc = tripi_audio_tts_register_voice(&cap, "alloy", "en", VALID_SHA_C, 24000u, true,
                                        err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "register verified TTS voice");
    rc = tripi_audio_tts_register_voice(&cap, "beta_unverified", "en", ZERO_SHA, 24000u, false,
                                        err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "register unverified voice entry (must remain unselectable)");
    CHECK(tripi_audio_advertised_endpoints(NULL, &cap) == TRIPI_AUDIO_EP_SPEECH,
          "verified TTS advertises /v1/audio/speech independently of ASR/embeddings");

    /* 2. Strict /v1/audio/speech validation rejections */
    const char *bad_speed_low =
        "{\"model\":\"tts-proto-v1\",\"input\":\"hi\",\"voice\":\"alloy\",\"speed\":0.24}";
    CHECK(tripi_audio_tts_parse_speech_request(&cap, bad_speed_low, strlen(bad_speed_low),
                                               &req, err, sizeof(err)) == TRIPI_AUDIO_ERR_INVALID_SPEED,
          "speed < 0.25 rejected");

    const char *bad_speed_hi =
        "{\"model\":\"tts-proto-v1\",\"input\":\"hi\",\"voice\":\"alloy\",\"speed\":4.01}";
    CHECK(tripi_audio_tts_parse_speech_request(&cap, bad_speed_hi, strlen(bad_speed_hi),
                                               &req, err, sizeof(err)) == TRIPI_AUDIO_ERR_INVALID_SPEED,
          "speed > 4.0 rejected");

    const char *bad_voice =
        "{\"model\":\"tts-proto-v1\",\"input\":\"hi\",\"voice\":\"unknown_voice\"}";
    CHECK(tripi_audio_tts_parse_speech_request(&cap, bad_voice, strlen(bad_voice),
                                               &req, err, sizeof(err)) == TRIPI_AUDIO_ERR_UNKNOWN_VOICE,
          "unknown voice rejected");

    const char *unverified_voice =
        "{\"model\":\"tts-proto-v1\",\"input\":\"hi\",\"voice\":\"beta_unverified\"}";
    CHECK(tripi_audio_tts_parse_speech_request(&cap, unverified_voice, strlen(unverified_voice),
                                               &req, err, sizeof(err)) == TRIPI_AUDIO_ERR_UNKNOWN_VOICE,
          "unverified voice rejected fail-closed");

    const char *oversized_text =
        "{\"model\":\"tts-proto-v1\",\"voice\":\"alloy\","
        "\"input\":\"0123456789012345678901234567890123456789012345678901234567890123456789\"}";
    CHECK(tripi_audio_tts_parse_speech_request(&cap, oversized_text, strlen(oversized_text),
                                               &req, err, sizeof(err)) == TRIPI_AUDIO_ERR_TEXT_TOO_LONG,
          "oversized text rejected");

    const char bad_utf8_json[] =
        "{\"model\":\"tts-proto-v1\",\"voice\":\"alloy\",\"input\":\"bad \xFF\xFE utf8\"}";
    CHECK(tripi_audio_tts_parse_speech_request(&cap, bad_utf8_json, sizeof(bad_utf8_json) - 1u,
                                               &req, err, sizeof(err)) == TRIPI_AUDIO_ERR_INVALID_UTF8,
          "invalid UTF-8 rejected");

    const char *unknown_key =
        "{\"model\":\"tts-proto-v1\",\"voice\":\"alloy\",\"input\":\"hi\",\"extra\":1}";
    CHECK(tripi_audio_tts_parse_speech_request(&cap, unknown_key, strlen(unknown_key),
                                               &req, err, sizeof(err)) == TRIPI_AUDIO_ERR_INVALID_JSON,
          "unknown JSON key rejected");

    const char *bad_fmt =
        "{\"model\":\"tts-proto-v1\",\"voice\":\"alloy\",\"input\":\"hi\",\"response_format\":\"mp3\"}";
    CHECK(tripi_audio_tts_parse_speech_request(&cap, bad_fmt, strlen(bad_fmt),
                                               &req, err, sizeof(err)) == TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT,
          "unsupported mp3 response_format rejected fail-closed");

    /* 3. Valid parse + normalization + WAV synthesis round-trip */
    rc = tripi_audio_tts_parse_speech_request(&cap, good_json, strlen(good_json),
                                              &req, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK, "valid /v1/audio/speech parses cleanly");
    CHECK(strcmp(req.input, "Hello world!") == 0 && fabs(req.speed - 1.25) < 1e-12,
          "TTS text whitespace normalized & speed parsed");

    MockTtsCtx mctx = {0, 0, false, NULL, 0};
    TriPiTtsResult tres;
    rc = tripi_audio_tts_run(&cap, &req, mock_tts_acoustic, &mctx, mock_tts_vocoder, &mctx,
                             NULL, &tres, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && mctx.acoustic_calls == 1 && mctx.vocoder_calls == 1,
          "TTS two-stage acoustic + vocoder synthesis succeeds");
    CHECK(strcmp(tres.content_type, "audio/wav") == 0 &&
          tres.audio_len == 44u + tres.n_samples * 2u &&
          tripi_audio_is_valid_sha256_hex(tres.output_sha256) &&
          isfinite(tres.rtf) && tres.rtf >= 0.0,
          "TTS WAV output metadata, SHA-256 & RTF valid");

    /* Round-trip decode emitted WAV through strict ASR WAV parser */
    TriPiAudioPcmBuffer decoded;
    rc = tripi_audio_wav_parse(tres.audio_bytes, tres.audio_len, NULL, NULL,
                               &decoded, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && decoded.sample_rate == 24000u &&
          decoded.n_samples == tres.n_samples,
          "TTS emitted WAV round-trips cleanly through strict WAV parser");
    double max_err = 0.0;
    for (size_t i = 0; i < decoded.n_samples; i++) {
        double expect = 0.5 * sin(2.0 * TEST_PI * (440.0 * 1.25) * (double)i / 24000.0);
        double d = fabs((double)decoded.samples[i] - expect);
        if (d > max_err) max_err = d;
    }
    CHECK(max_err < 2e-4, "TTS->WAV->PCM round-trip quantization error < 2e-4");
    tripi_audio_pcm_free(&decoded);
    tripi_audio_tts_result_free(&tres);

    /* 3b. Raw PCM response_format="pcm" synthesis */
    const char *pcm_json =
        "{\"model\":\"tts-proto-v1\",\"input\":\"raw pcm\",\"voice\":\"alloy\","
        "\"response_format\":\"pcm\",\"speed\":0.25}";
    TriPiTtsSpeechRequest pcm_req;
    rc = tripi_audio_tts_parse_speech_request(&cap, pcm_json, strlen(pcm_json),
                                              &pcm_req, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && pcm_req.response_format == TRIPI_AUDIO_TTS_FMT_PCM &&
          fabs(pcm_req.speed - 0.25) < 1e-12,
          "response_format=pcm and boundary speed=0.25 accepted");
    rc = tripi_audio_tts_run(&cap, &pcm_req, mock_tts_acoustic, &mctx, mock_tts_vocoder, &mctx,
                             NULL, &tres, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_OK && strcmp(tres.content_type, "audio/pcm") == 0 &&
          tres.audio_len == tres.n_samples * 2u,
          "raw PCM synthesis emits exact 2*n_samples bytes");
    tripi_audio_tts_result_free(&tres);
    tripi_audio_tts_request_free(&pcm_req);

    /* 4. Output-byte cap enforced */
    cap.max_output_bytes = 2048u; /* admits at most ~1002 samples */
    mctx.force_samples = 6000u;
    rc = tripi_audio_tts_run(&cap, &req, mock_tts_acoustic, &mctx, mock_tts_vocoder, &mctx,
                             NULL, &tres, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_BUFFER_LIMIT, "TTS output-byte cap enforced");
    cap.max_output_bytes = 512u * 1024u;
    mctx.force_samples = 0u;

    /* 5. Cancellation between acoustic & vocoder stages */
    TriPiAudioCancelToken ctok;
    tripi_audio_cancel_init(&ctok);
    mctx.acoustic_calls = 0;
    mctx.vocoder_calls  = 0;
    mctx.cancel_after_acoustic = true;
    mctx.cancel_tok = &ctok;
    rc = tripi_audio_tts_run(&cap, &req, mock_tts_acoustic, &mctx, mock_tts_vocoder, &mctx,
                             &ctok, &tres, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CANCELLED && mctx.acoustic_calls == 1 && mctx.vocoder_calls == 0,
          "TTS mid-pipeline cancellation halts before vocoder");

    /* 6. Unverified TTS capability refused in tts_run even with pre-parsed request */
    cap.verified = false;
    mctx.acoustic_calls = 0;
    mctx.cancel_after_acoustic = false;
    rc = tripi_audio_tts_run(&cap, &req, mock_tts_acoustic, &mctx, mock_tts_vocoder, &mctx,
                             NULL, &tres, err, sizeof(err));
    CHECK(rc == TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED && mctx.acoustic_calls == 0,
          "unverified TTS refused fail-closed inside tts_run");

    tripi_audio_tts_request_free(&req);
}

/* ============================================================================
 * Suite 3: X8 Short Video Generation (Budget, Temporal Blend, Tiles, Linlon)
 * ============================================================================ */

typedef struct {
    int  mode; /* 0 = constant 0.42, 1 = smooth temporal+spatial ramp, 2 = step seam fault */
    int  calls;
    bool cancel_after_first;
    TriPiVideoCancelToken *cancel_tok;
} MockVideoCtx;

static float ref_pixel_value(int mode, uint32_t t, uint32_t y, uint32_t x, uint32_t c,
                             uint32_t n_frames, uint32_t h, uint32_t w) {
    if (mode == 0) {
        return 0.42f;
    }
    double ft = (double)t / (double)(n_frames > 1u ? (n_frames - 1u) : 1u);
    double fy = (double)y / (double)(h > 1u ? (h - 1u) : 1u);
    double fx = (double)x / (double)(w > 1u ? (w - 1u) : 1u);
    return (float)(0.2 + 0.5 * ft + 0.2 * fy + 0.08 * fx + 0.01 * (double)c);
}

static TriPiVideoError mock_video_synth(const TriPiVideoChunkExec *exec,
                                        float *out_chunk_rgb_f32,
                                        void *ctx,
                                        char *err,
                                        size_t err_cap) {
    (void)err;
    (void)err_cap;
    MockVideoCtx *mc = (MockVideoCtx *)ctx;
    if (mc) mc->calls++;
    uint32_t w = exec->request->width;
    uint32_t h = exec->request->height;
    uint32_t nf = exec->request->n_frames;
    size_t frame_floats = (size_t)w * (size_t)h * 3u;

    for (uint32_t lf = 0; lf < exec->chunk->frame_count; lf++) {
        uint32_t t = exec->chunk->start_frame + lf;
        float *dst = out_chunk_rgb_f32 + (size_t)lf * frame_floats;
        float offset = (mc && mc->mode == 2 && exec->chunk->chunk_index > 0u) ? 0.35f : 0.0f;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                size_t pix = ((size_t)y * (size_t)w + (size_t)x) * 3u;
                for (uint32_t c = 0; c < 3u; c++) {
                    dst[pix + c] = ref_pixel_value(mc ? mc->mode : 0, t, y, x, c, nf, h, w) + offset;
                }
            }
        }
    }
    if (mc && mc->cancel_after_first && mc->cancel_tok) {
        tripi_video_cancel_signal(mc->cancel_tok);
    }
    return TRIPI_VIDEO_OK;
}

static void test_x8_memory_budget_and_overflow(void) {
    char err[256] = {0};
    TriPiVideoModelSpec spec;
    TriPiVideoMemLimits lim;
    tripi_video_model_spec_default_lowres(&spec);
    tripi_video_mem_limits_default(&lim);

    /* 1. Low-res short clip admitted comfortably in 24 GiB available LPDDR5 */
    TriPiVideoJobRequest lowres;
    memset(&lowres, 0, sizeof(lowres));
    lowres.width                   = 256u;
    lowres.height                  = 256u;
    lowres.n_frames                = 16u;
    lowres.fps                     = 8u;
    lowres.temporal_window_frames  = 16u;
    lowres.temporal_overlap_frames = 0u;
    lowres.spatial_tile_w          = 128u;
    lowres.spatial_tile_h          = 128u;
    lowres.spatial_tile_overlap    = 16u;
    lowres.use_cfg                 = true;

    TriPiVideoMemBudget b;
    TriPiVideoError rc = tripi_video_estimate_budget(&spec, &lowres, &lim, &b, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_OK && b.admitted, "low-res 256x256x16 clip admitted within LPDDR5 budget");
    CHECK(b.latent_tensor_bytes > 0u && b.attention_workspace_bytes > 0u &&
          b.peak_activation_bytes > 0u && b.weights_and_stream_bytes > 0u &&
          b.rgb_frame_ring_bytes > 0u,
          "all 5 memory budget categories computed non-zero");
    uint64_t sum = b.latent_tensor_bytes + b.attention_workspace_bytes +
                   b.peak_activation_bytes + b.weights_and_stream_bytes +
                   b.rgb_frame_ring_bytes;
    CHECK(sum == b.total_required_bytes && b.headroom_bytes == b.available_budget_bytes - sum,
          "memory budget sum and headroom exact");

    /* 2. Oversized 4K 240-frame clip rejected fail-closed BEFORE load */
    TriPiVideoJobRequest huge = lowres;
    huge.width                  = 3840u;
    huge.height                 = 2160u;
    huge.n_frames               = 240u;
    huge.temporal_window_frames = 0u;
    huge.spatial_tile_w         = 0u;
    huge.spatial_tile_h         = 0u;
    rc = tripi_video_estimate_budget(&spec, &huge, &lim, &b, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_ERR_BUDGET_EXCEEDED && !b.admitted &&
          b.limiting_component != TRIPI_VIDEO_LIMIT_NONE,
          "oversized 4K 240-frame clip rejected fail-closed with limiting component recorded");

    /* Verify run_job rejects oversized clip BEFORE invoking synth_fn */
    MockVideoCtx vctx = {0, 0, false, NULL};
    TriPiVideoJobResult jres;
    rc = tripi_video_run_job(&spec, &huge, &lim, NULL,
                             TRIPI_VIDEO_HW_CPU_RAW_FRAMES, TRIPI_VIDEO_FOURCC_RAW_RGB24,
                             TRIPI_VIDEO_BLEND_RAISED_COSINE,
                             mock_video_synth, &vctx, NULL, NULL, &jres, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_ERR_BUDGET_EXCEEDED && vctx.calls == 0,
          "run_job refuses oversized clip before loading or invoking synth callback");

    /* 3. Arithmetic overflow safety (huge uint32 dims) */
    TriPiVideoJobRequest ovf = lowres;
    ovf.width                  = 0x40000000u; /* divisible by 8 */
    ovf.height                 = 0x40000000u;
    ovf.n_frames               = 0x40000000u;
    ovf.temporal_window_frames = 0u;
    rc = tripi_video_estimate_budget(&spec, &ovf, &lim, &b, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_ERR_OVERFLOW && !b.admitted &&
          b.limiting_component == TRIPI_VIDEO_LIMIT_OVERFLOW,
          "extreme video dims caught as TRIPI_VIDEO_ERR_OVERFLOW without UB");
}

static void test_x8_temporal_overlap_and_spatial_tiles(void) {
    char err[256] = {0};

    /* 1. Partition-of-unity cross-fade weights (raised-cosine & linear) */
    for (int m = 0; m < 2; m++) {
        TriPiVideoBlendMode bm = (m == 0) ? TRIPI_VIDEO_BLEND_RAISED_COSINE : TRIPI_VIDEO_BLEND_LINEAR;
        for (uint32_t ov = 1u; ov <= 8u; ov++) {
            for (uint32_t k = 0; k < ov; k++) {
                float wp = 0.0f, wn = 0.0f;
                CHECK(tripi_video_overlap_weights(k, ov, bm, &wp, &wn) == TRIPI_VIDEO_OK,
                      "overlap weights valid");
                CHECK(fabsf((wp + wn) - 1.0f) < 1e-6f && wp > 0.0f && wn > 0.0f,
                      "overlap weights satisfy strict partition of unity");
            }
        }
    }

    /* 2. Multi-chunk temporal reconstruction of CONSTANT & RAMP signals (< 1e-5 seam error) */
    TriPiVideoModelSpec spec;
    TriPiVideoMemLimits lim;
    tripi_video_model_spec_default_lowres(&spec);
    tripi_video_mem_limits_default(&lim);

    TriPiVideoJobRequest req;
    memset(&req, 0, sizeof(req));
    req.width                   = 32u;
    req.height                  = 24u;
    req.n_frames                = 25u;
    req.fps                     = 8u;
    req.temporal_window_frames  = 10u;
    req.temporal_overlap_frames = 4u;
    req.spatial_tile_w          = 16u;
    req.spatial_tile_h          = 16u;
    req.spatial_tile_overlap    = 4u;
    req.use_cfg                 = false;

    size_t clip_floats = (size_t)req.n_frames * req.width * req.height * 3u;
    float *ref_buf = (float *)malloc(clip_floats * sizeof(float));
    CHECK(ref_buf != NULL, "alloc reference clip buffer");

    for (int mode = 0; mode <= 1; mode++) {
        for (uint32_t t = 0; t < req.n_frames; t++) {
            for (uint32_t y = 0; y < req.height; y++) {
                for (uint32_t x = 0; x < req.width; x++) {
                    size_t idx = (((size_t)t * req.height + y) * req.width + x) * 3u;
                    for (uint32_t c = 0; c < 3u; c++) {
                        ref_buf[idx + c] = ref_pixel_value(mode, t, y, x, c,
                                                           req.n_frames, req.height, req.width);
                    }
                }
            }
        }

        TriPiVideoBlendMode bm = (mode == 0)
                                     ? TRIPI_VIDEO_BLEND_RAISED_COSINE
                                     : TRIPI_VIDEO_BLEND_LINEAR;
        MockVideoCtx vctx = {mode, 0, false, NULL};
        TriPiVideoJobResult jres;
        TriPiVideoError rc = tripi_video_run_job(
            &spec, &req, &lim, NULL,
            TRIPI_VIDEO_HW_CPU_RAW_FRAMES, TRIPI_VIDEO_FOURCC_RAW_RGB24,
            bm, mock_video_synth, &vctx, ref_buf, NULL, &jres, err, sizeof(err));
        CHECK(rc == TRIPI_VIDEO_OK && jres.chunks_executed == 4u,
              "multi-chunk temporal video job executes all 4 overlapping chunks");
        CHECK(jres.seam_metrics.n_seams_measured == 3u &&
              jres.seam_metrics.max_seam_abs_err < 1e-5 &&
              jres.seam_metrics.seam_psnr_db > 100.0 &&
              jres.seam_metrics.full_clip_psnr_db > 100.0,
              "temporal overlap-add reconstructs constant/ramp signal with <1e-5 seam error");
        tripi_video_job_result_free(&jres);
    }

    /* 3. Seam diagnostic detects an injected step artifact */
    MockVideoCtx fault_ctx = {2, 0, false, NULL};
    TriPiVideoJobResult fault_res;
    TriPiVideoError rc = tripi_video_run_job(
        &spec, &req, &lim, NULL,
        TRIPI_VIDEO_HW_CPU_RAW_FRAMES, TRIPI_VIDEO_FOURCC_RAW_RGB24,
        TRIPI_VIDEO_BLEND_RAISED_COSINE,
        mock_video_synth, &fault_ctx, ref_buf, NULL, &fault_res, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_OK && fault_res.seam_metrics.max_seam_abs_err > 0.1 &&
          fault_res.seam_metrics.seam_psnr_db < 40.0,
          "seam diagnostic detects injected inter-chunk discontinuity");
    tripi_video_job_result_free(&fault_res);
    free(ref_buf);

    /* 4. Spatial tile coverage completeness (divisible + non-divisible dims) */
    const uint32_t test_dims[3][6] = {
        {256u, 256u, 128u, 128u, 16u, 16u},
        {300u, 200u, 128u,  96u, 16u, 16u},
        { 64u,  48u, 128u, 128u,  0u,  0u}
    };
    for (int tc = 0; tc < 3; tc++) {
        uint32_t w = test_dims[tc][0], h = test_dims[tc][1];
        uint32_t tw = test_dims[tc][2], th = test_dims[tc][3];
        uint32_t ox = test_dims[tc][4], oy = test_dims[tc][5];
        TriPiVideoSpatialTile tiles[TRIPI_VIDEO_MAX_SPATIAL_TILES];
        size_t nt = 0;
        rc = tripi_video_plan_spatial_tiles(w, h, tw, th, ox, oy,
                                            tiles, TRIPI_VIDEO_MAX_SPATIAL_TILES, &nt,
                                            err, sizeof(err));
        CHECK(rc == TRIPI_VIDEO_OK && nt > 0u, "spatial tile plan succeeds");

        uint8_t *cov_decode = (uint8_t *)calloc((size_t)w * (size_t)h, 1u);
        uint8_t *cov_core   = (uint8_t *)calloc((size_t)w * (size_t)h, 1u);
        CHECK(cov_decode && cov_core, "alloc pixel coverage maps");
        bool box_invariants = true;
        for (size_t i = 0; i < nt; i++) {
            const TriPiVideoSpatialTile *t = &tiles[i];
            if (!(t->x0 <= t->core_x0 && t->core_x0 < t->core_x1 && t->core_x1 <= t->x1 &&
                  t->y0 <= t->core_y0 && t->core_y0 < t->core_y1 && t->core_y1 <= t->y1 &&
                  t->x1 <= w && t->y1 <= h)) {
                box_invariants = false;
            }
            for (uint32_t y = t->y0; y < t->y1; y++) {
                for (uint32_t x = t->x0; x < t->x1; x++) {
                    cov_decode[(size_t)y * w + x] = 1u;
                }
            }
            for (uint32_t y = t->core_y0; y < t->core_y1; y++) {
                for (uint32_t x = t->core_x0; x < t->core_x1; x++) {
                    cov_core[(size_t)y * w + x]++;
                }
            }
        }
        bool full_decode = true, exact_core_once = true;
        for (size_t p = 0; p < (size_t)w * (size_t)h; p++) {
            if (cov_decode[p] == 0u) full_decode = false;
            if (cov_core[p] != 1u) exact_core_once = false;
        }
        CHECK(box_invariants && full_decode && exact_core_once,
              "spatial tiles cover 100% of pixels and own every pixel in exactly one core box");
        free(cov_decode);
        free(cov_core);
    }
}

static void test_x8_linlon_guard_and_cancellation(void) {
    char err[256] = {0};

    /* 1. Default policy: Linlon VPU is strictly INPUT-DECODE-ONLY */
    TriPiVideoCodecPolicy pol;
    tripi_video_codec_policy_default(&pol);
    CHECK(tripi_video_codec_check_input_decode(&pol, TRIPI_VIDEO_HW_LINLON_VPU,
                                               TRIPI_VIDEO_FOURCC_H264, err, sizeof(err)) == TRIPI_VIDEO_OK,
          "Linlon VPU H264 input decode accepted");
    CHECK(tripi_video_codec_check_input_decode(&pol, TRIPI_VIDEO_HW_LINLON_VPU,
                                               TRIPI_VIDEO_FOURCC_AV1, err, sizeof(err)) == TRIPI_VIDEO_OK,
          "Linlon VPU AV1 input decode accepted");
    CHECK(tripi_video_codec_check_input_decode(&pol, TRIPI_VIDEO_HW_LINLON_VPU,
                                               0x12345678u, err, sizeof(err)) == TRIPI_VIDEO_ERR_CODEC_UNSUPPORTED,
          "unknown codec rejected on Linlon VPU input");

    /* Unverified Linlon VPU output encode MUST fail closed! */
    CHECK(tripi_video_codec_check_output_encode(&pol, TRIPI_VIDEO_HW_LINLON_VPU,
                                                TRIPI_VIDEO_FOURCC_H264, err, sizeof(err)) ==
              TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED,
          "unverified Linlon VPU output encode rejected fail-closed");

    /* Raw CPU frame output accepted */
    CHECK(tripi_video_codec_check_output_encode(&pol, TRIPI_VIDEO_HW_CPU_RAW_FRAMES,
                                                TRIPI_VIDEO_FOURCC_RAW_RGB24, err, sizeof(err)) == TRIPI_VIDEO_OK,
          "CPU raw RGB24 output accepted by default");

    /* Verify run_job enforces Linlon output guard BEFORE invoking synth_fn */
    TriPiVideoModelSpec spec;
    TriPiVideoMemLimits lim;
    tripi_video_model_spec_default_lowres(&spec);
    tripi_video_mem_limits_default(&lim);

    TriPiVideoJobRequest req;
    memset(&req, 0, sizeof(req));
    req.width                   = 32u;
    req.height                  = 32u;
    req.n_frames                = 16u;
    req.fps                     = 8u;
    req.temporal_window_frames  = 8u;
    req.temporal_overlap_frames = 2u;

    MockVideoCtx vctx = {0, 0, false, NULL};
    TriPiVideoJobResult jres;
    TriPiVideoError rc = tripi_video_run_job(
        &spec, &req, &lim, &pol,
        TRIPI_VIDEO_HW_LINLON_VPU, TRIPI_VIDEO_FOURCC_H264,
        TRIPI_VIDEO_BLEND_RAISED_COSINE,
        mock_video_synth, &vctx, NULL, NULL, &jres, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED && vctx.calls == 0,
          "run_job rejects unverified Linlon VPU output encode before invoking synth_fn");

    /* Bogus/zero SHA-256 cannot register verified output encoder */
    rc = tripi_video_codec_register_verified_output_encoder(&pol, "linlon-enc-v1", ZERO_SHA,
                                                            err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED && !pol.linlon_vpu_output_encode_verified,
          "zero SHA-256 rejected for Linlon output encoder verification");

    /* Independently verified encoder unlocks Linlon output encode */
    rc = tripi_video_codec_register_verified_output_encoder(&pol, "linlon-enc-board-verified",
                                                            VALID_SHA_A, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_OK && pol.linlon_vpu_output_encode_verified,
          "valid verified output encoder registration succeeds");
    CHECK(tripi_video_codec_check_output_encode(&pol, TRIPI_VIDEO_HW_LINLON_VPU,
                                                TRIPI_VIDEO_FOURCC_HEVC, err, sizeof(err)) == TRIPI_VIDEO_OK,
          "verified Linlon output encoder permitted after explicit registration");

    /* 2. Mid-job cancellation stops cleanly after chunk 0 */
    TriPiVideoCancelToken ctok;
    tripi_video_cancel_init(&ctok);
    vctx.calls = 0;
    vctx.cancel_after_first = true;
    vctx.cancel_tok = &ctok;
    rc = tripi_video_run_job(&spec, &req, &lim, &pol,
                             TRIPI_VIDEO_HW_CPU_RAW_FRAMES, TRIPI_VIDEO_FOURCC_RAW_RGB24,
                             TRIPI_VIDEO_BLEND_RAISED_COSINE,
                             mock_video_synth, &vctx, NULL, &ctok, &jres, err, sizeof(err));
    CHECK(rc == TRIPI_VIDEO_ERR_CANCELLED && vctx.calls == 1,
          "video job mid-chunk cancellation stops cleanly after chunk 0");
}

/* ============================================================================
 * Suite 4: Concurrent Multi-Thread TSan Stress (ASR + TTS + Video + Cancel)
 * ============================================================================ */

typedef struct {
    int                    tid;
    TriPiAudioCancelToken *audio_cancel;
    TriPiVideoCancelToken *video_cancel;
    int                    ok_flag;
} TsanWorkerArg;

static void *tsan_worker(void *arg) {
    TsanWorkerArg *wa = (TsanWorkerArg *)arg;
    char err[128] = {0};

    if ((wa->tid % 3) == 0) {
        /* Concurrent ASR WAV + resample + log-mel with shared cancel token */
        float buf[1600];
        for (size_t i = 0; i < 1600u; i++) {
            buf[i] = (float)(0.4 * sin(2.0 * TEST_PI * 800.0 * (double)i / 16000.0));
        }
        TriPiMelConfig mc;
        tripi_audio_mel_config_default(&mc);
        TriPiLogMelSpec spec;
        TriPiAudioError rc = tripi_audio_extract_log_mel(buf, 1600u, &mc, wa->audio_cancel,
                                                         &spec, err, sizeof(err));
        if (rc == TRIPI_AUDIO_OK) {
            tripi_audio_log_mel_free(&spec);
            wa->ok_flag = 1;
        } else if (rc == TRIPI_AUDIO_ERR_CANCELLED) {
            wa->ok_flag = 1;
        }
    } else if ((wa->tid % 3) == 1) {
        /* Concurrent TTS parse + synth + signal cancel halfway */
        TriPiTtsCapability cap;
        tripi_audio_tts_capability_init(&cap);
        snprintf(cap.model_id, sizeof(cap.model_id), "tts-tsan");
        memcpy(cap.checkpoint_sha256, VALID_SHA_B, 65u);
        cap.verified = true;
        (void)tripi_audio_tts_register_voice(&cap, "v1", "en", VALID_SHA_C, 16000u, true, NULL, 0);

        const char *js = "{\"model\":\"tts-tsan\",\"input\":\"hello tsan\",\"voice\":\"v1\"}";
        TriPiTtsSpeechRequest req;
        TriPiAudioError rc = tripi_audio_tts_parse_speech_request(&cap, js, strlen(js), &req, err, sizeof(err));
        if (rc == TRIPI_AUDIO_OK) {
            MockTtsCtx mctx = {0, 0, false, NULL, 800u};
            TriPiTtsResult res;
            rc = tripi_audio_tts_run(&cap, &req, mock_tts_acoustic, &mctx, mock_tts_vocoder, &mctx,
                                     wa->audio_cancel, &res, err, sizeof(err));
            if (rc == TRIPI_AUDIO_OK) {
                tripi_audio_tts_result_free(&res);
                wa->ok_flag = 1;
            } else if (rc == TRIPI_AUDIO_ERR_CANCELLED) {
                wa->ok_flag = 1;
            }
            tripi_audio_tts_request_free(&req);
        }
        tripi_audio_cancel_signal(wa->audio_cancel);
    } else {
        /* Concurrent Video budget + multi-chunk job + shared cancel token */
        TriPiVideoModelSpec spec;
        TriPiVideoMemLimits lim;
        tripi_video_model_spec_default_lowres(&spec);
        tripi_video_mem_limits_default(&lim);

        TriPiVideoJobRequest req;
        memset(&req, 0, sizeof(req));
        req.width                   = 16u;
        req.height                  = 16u;
        req.n_frames                = 12u;
        req.fps                     = 8u;
        req.temporal_window_frames  = 6u;
        req.temporal_overlap_frames = 2u;

        MockVideoCtx vctx = {1, 0, false, NULL};
        TriPiVideoJobResult res;
        TriPiVideoError rc = tripi_video_run_job(
            &spec, &req, &lim, NULL,
            TRIPI_VIDEO_HW_CPU_RAW_FRAMES, TRIPI_VIDEO_FOURCC_RAW_RGB24,
            TRIPI_VIDEO_BLEND_RAISED_COSINE,
            mock_video_synth, &vctx, NULL, wa->video_cancel, &res, err, sizeof(err));
        if (rc == TRIPI_VIDEO_OK) {
            tripi_video_job_result_free(&res);
            wa->ok_flag = 1;
        } else if (rc == TRIPI_VIDEO_ERR_CANCELLED) {
            wa->ok_flag = 1;
        }
        tripi_video_cancel_signal(wa->video_cancel);
    }
    return NULL;
}

static void test_tsan_concurrency(void) {
    TriPiAudioCancelToken ac;
    TriPiVideoCancelToken vc;
    tripi_audio_cancel_init(&ac);
    tripi_video_cancel_init(&vc);

    pthread_t th[6];
    TsanWorkerArg args[6];
    for (int i = 0; i < 6; i++) {
        args[i].tid          = i;
        args[i].audio_cancel = &ac;
        args[i].video_cancel = &vc;
        args[i].ok_flag      = 0;
        CHECK(pthread_create(&th[i], NULL, tsan_worker, &args[i]) == 0, "spawn TSan worker");
    }
    for (int i = 0; i < 6; i++) {
        (void)pthread_join(th[i], NULL);
        CHECK(args[i].ok_flag == 1, "TSan worker completed cleanly (OK or CANCELLED)");
    }
}

int main(void) {
    test_x7_asr_wav_and_limits();
    test_x7_asr_resample_and_logmel();
    test_x7_asr_chunking_wer_rtf_gate_and_json();
    test_x7_tts_validation_roundtrip_and_caps();
    test_x8_memory_budget_and_overflow();
    test_x8_temporal_overlap_and_spatial_tiles();
    test_x8_linlon_guard_and_cancellation();
    test_tsan_concurrency();

    printf("test_audio_video_unit: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
