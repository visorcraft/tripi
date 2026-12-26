# Audio (ASR & TTS) and Short Video Generation Prototypes (Phase 10 X7 & X8)

This guide documents TriPi's Phase 10 experimental prototypes for **separate speech recognition & synthesis** (**X7**, `csrc/tripi_audio.{h,c}`) and **memory-budgeted short video generation** (**X8**, `csrc/tripi_video_gen.{h,c}`) on CIX P1 (Sky1 / CD8180) unified LPDDR5 systems.

Both modules are standalone pure-C11 libraries with C++17-compatible headers, zero `abort()`/`exit()` calls, and zero public engine ABI (`csrc/exports/libtripi_engine.map`) modifications. Neither requires any embedding checkpoint to operate.

> [!IMPORTANT]
> **Fail-Closed Prototype Policy:** No audio checkpoint or Linlon VPU hardware output encoder is advertised or executed until independently verified on target CIX P1 hardware. No model weights, Word Error Rates (WER), Real-Time Factors (RTF), or clip timings are fabricated in this guide.

---

## 1. X7 — Separate ASR & TTS Prototypes (`/v1/audio/*`)

`csrc/tripi_audio.{h,c}` intentionally separates Automatic Speech Recognition (ASR) and Text-to-Speech (TTS) into independent capability descriptors, pipelines, and route guards so each direction can be evaluated, gated, and promoted on its own parity evidence.

### 1.1 Fail-Closed Verified-Checkpoint Capability Gates

- `tripi_audio_asr_capability_init()` and `tripi_audio_tts_capability_init()` default to `verified = false` and empty SHA-256 digests.
- `tripi_audio_advertised_endpoints()` returns `0` (`TRIPI_AUDIO_EP_NONE`) until a direction has:
  1. `verified == true`,
  2. non-empty `model_id`,
  3. a valid non-zero 64-hex `checkpoint_sha256`,
  4. bounded sample-rate, duration, and buffer ceilings, and
  5. for `/v1/audio/translations`, explicit `supports_translation == true`; for `/v1/audio/speech`, at least one verified `TriPiTtsVoiceAsset` with a valid 64-hex `asset_sha256`.
- Unverified requests fail closed with `TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED` **before** decoding audio bytes or invoking backend callbacks.

### 1.2 ASR Frontend & `/v1/audio/{transcriptions,translations}` Contract

| Stage | Implementation | Bounds & Safety Invariants |
|---|---|---|
| WAV Parser | `tripi_audio_wav_parse()` | Strict RIFF/WAVE chunk bounds; PCM16, IEEE float32, and `WAVE_FORMAT_EXTENSIBLE`; validates `block_align` & `byte_rate`; rejects truncated chunks, duplicate `fmt`/`data`, and NaN/Inf floats; downmixes multi-channel (`<= 8`) to mono `f32`; caps duration (`<= 300 s`), sample rate (`8–192 kHz`), and PCM output bytes (`<= 64 MiB` default). |
| Resampler | `tripi_audio_resample_mono()` | Anti-aliased Blackman-windowed sinc resampler (default) or fast linear mode to target `16 kHz` mono; overflow-checked output sizing and periodic cooperative cancellation checks. |
| STFT + Log-Mel | `tripi_audio_extract_log_mel()` | Periodic Hann window + exact FFT (direct radix-2 for powers of 2; Bluestein FFT for non-power-of-2 sizes such as `n_fft = 400`, `hop = 160`) + Slaney triangular Mel filterbank (`80` or `128` bins) producing finite `[n_mels, n_frames]` log-mel features (optional Whisper clamp/scale). |
| Segment Chunking | `tripi_audio_plan_asr_chunks()` | Bounded `<= 30 s` windows with configurable overlap (`<= window/2`) and exact contiguous non-overlapping core intervals covering `[0, total_samples)`. |
| Evaluation Helpers | `tripi_audio_compute_wer()`, `tripi_audio_compute_rtf()` | Exact Levenshtein WER (`S`, `I`, `D`, edit distance, normalized or raw tokens) and finite `RTF = wall_s / audio_s` rejecting non-positive durations. |
| Response Serializers | `tripi_audio_asr_serialize_response()` | OpenAI-compatible `json` (`{"text":"..."}`), `text` (UTF-8 + `\n`), and `verbose_json` (`task`, `language`, `duration`, `text`, `segments[]`) escaped strictly via `TriPiJsonBuf` under `max_output_bytes`. |

### 1.3 TTS Frontend & `/v1/audio/speech` Contract

- **Strict `/v1/audio/speech` Validation (`tripi_audio_tts_parse_speech_request`):** Uses `TRIPI_JSON_PARSE_STRICT` (rejecting duplicate keys, embedded NULs, invalid UTF-8, and non-finite numbers), enforces a strict top-level key allowlist (`model`, `input`, `voice`, `response_format`, `speed`), validates `speed in [0.25, 4.0]`, checks `voice` against the verified `TriPiTtsVoiceAsset` registry, rejects unsupported output codecs (currently `wav` and raw `pcm` only; no unverified MP3/Opus claims), and runs bounded UTF-8 whitespace normalization (`tripi_audio_tts_normalize_text`, default `<= 4096` bytes, hard cap `16384`).
- **Two-Stage Injectable Pipeline (`tripi_audio_tts_run`):** Separates acoustic generation (`TriPiTtsAcousticFn`) from waveform decoding (`TriPiTtsVocoderFn`), checking atomic cancellation (`TriPiAudioCancelToken`) between stages and during PCM16/WAV encoding (`tripi_audio_wav_encode_pcm16`), enforcing both `max_duration_s` (`<= 300 s`) and `max_output_bytes` before allocation, and recording `RTF` and `output_sha256`.

### 1.4 Supported Audio Formats & Scope Boundaries

- **ASR input (`/v1/audio/transcriptions`, `/v1/audio/translations`):** Supports **uncompressed RIFF/WAVE (`WAV`) input only** (PCM16, IEEE float32, or `WAVE_FORMAT_EXTENSIBLE`, up to 8 channels downmixed to mono 16 kHz). Compressed audio containers (`mp3`, `opus`, `ogg`, `flac`, `m4a`, `webm`) are not decoded and fail closed; clients should transcode to WAV beforehand. Supported response formats: `json`, `text`, `verbose_json`, `srt`, and `vtt`.
- **TTS output (`/v1/audio/speech`):** Supports **`wav` and raw `pcm` (`PCM16`) output only** (`response_format`: `"wav"` or `"pcm"`). Compressed codecs (`mp3`, `opus`, `aac`, `flac`) are unsupported and rejected with HTTP `400`.
- **Shipped `v2.0.0` CIX P1 audio backends:** Live Pure-C `Whisper` (`small` and `large-v3-turbo`) ASR and `Kokoro-82M` `24 kHz` TTS benchmarks and usage are documented in [Whisper](models/whisper.md) and [Kokoro-82M](models/kokoro-82m.md); the codec scope boundaries above apply equally to the live HTTP routes in `csrc/tripi_server_routes_audio.c`.

---

## 2. X8 — Short Video Generation Memory Budgeter & Linlon Guard

`csrc/tripi_video_gen.{h,c}` establishes pre-load memory admission, temporal chunking, spatial VAE tiling, and hardware VPU output gating for unified LPDDR5 boards (CIX P1 32 GiB / 64 GiB profiles).

### 2.1 Pre-Load Unified LPDDR5 Memory-Budget Estimator

`tripi_video_estimate_budget()` computes an exact, overflow-checked (`u64_mul` / `u64_add`) breakdown **before** loading model weights or invoking synthesis callbacks:

1. **`latent_tensor_bytes`:** Full-clip causal 3D latent tensor `[C, 1 + ceil((T-1)/dt), H/ds, W/ds]` plus active denoising window double-buffers (`x_t` + velocity/noise, doubled when `use_cfg = true`).
2. **`attention_workspace_bytes`:** Spatiotemporal Q/K/V/Out projections plus either Flash/tiled online-softmax workspace (`O(batch * heads * block_q * seq)`) or full materialized attention matrix (`O(batch * heads * seq^2)`).
3. **`peak_activation_bytes`:** Peak DiT FFN/norm activations plus 3D/spatial VAE decode feature maps scoped to the active `spatial_tile_w x spatial_tile_h` (or full frame if untiled).
4. **`weights_and_stream_bytes`:** Resident model weights plus layer-streaming staging buffer.
5. **`rgb_frame_ring_bytes`:** Bounded decoded RGB24 ring buffer plus `float32` overlap-add blend staging for active ring frames.

| Outcome | Return Code | Behavior |
|---|---|---|
| `total_required_bytes <= available_budget_bytes` | `TRIPI_VIDEO_OK` | `admitted = true`, exact `headroom_bytes` reported, `limiting_component = none`. |
| `total_required_bytes > available_budget_bytes` | `TRIPI_VIDEO_ERR_BUDGET_EXCEEDED` | Rejected **before load** (`admitted = false`); `limiting_component` records the largest bottleneck tensor/component (`latent_tensor`, `attention_workspace`, `peak_activations`, `weights_and_streaming`, or `rgb_frame_ring`). |
| Any dimension/byte product overflows `uint64_t` | `TRIPI_VIDEO_ERR_OVERFLOW` | Rejected **before load** (`admitted = false`, `limiting_component = arithmetic_overflow`). |

#### Example Pre-Load Budget Envelope (CIX P1 32 GiB Unified LPDDR5, 8 GiB OS/LLM Reserve -> 24 GiB Ceiling)

Using the default low-resolution prototype specification (`latent_channels=16`, `spatial_downsample=8`, `temporal_downsample=4`, `patch=(1,2,2)`, `hidden_dim=1536`, `n_heads=12`, FP16, flash-tiled `block_q=128`, `2.5 GiB` resident + `512 MiB` stream ring, CFG enabled):

- **Low-res short clip (`256x256`, `16 frames`, `128x128` spatial VAE tiles):** ~3.15 GiB total required -> **Admitted** with >20 GiB headroom.
- **Oversized clip (`3840x2160`, `240 frames`, untiled, unchunked):** >200 GiB required -> **Rejected pre-load** (`TRIPI_VIDEO_ERR_BUDGET_EXCEEDED`, zero model load or GPU/NPU allocation attempted).

### 2.2 Temporal Chunking, Overlap-Add & Spatial VAE Tiling

- **`tripi_video_plan_temporal_chunks()`:** Partitions `total_frames` into windows of at most `window_frames` with pairwise-only overlap (`2 * overlap_frames <= window_frames`), guaranteeing every overlapping frame belongs to at most two adjacent chunks.
- **`tripi_video_blend_temporal_overlap()`:** Applies exact partition-of-unity cross-fade weights (`w_prev + w_next == 1.0`) using either smooth raised-cosine (`TRIPI_VIDEO_BLEND_RAISED_COSINE`) or linear (`TRIPI_VIDEO_BLEND_LINEAR`) ramps.
- **`tripi_video_plan_spatial_tiles()`:** Plans overlapping 2D VAE decode tiles with exact non-overlapping ownership boxes (`core_x0..core_x1`, `core_y0..core_y1`) covering 100% of pixels exactly once.
- **`tripi_video_measure_seam_metrics()`:** Computes seam `max_abs_err`, `mean_abs_err`, `seam_mse`, `seam_psnr_db`, full-clip PSNR (when a reference clip is provided), and reference-free boundary-vs-interior temporal jump ratio (`boundary_to_interior_ratio`).

### 2.3 Linlon VPU Input-Decode-Only Policy (`TriPiVideoCodecPolicy`)

On CIX P1, TriPi's verified V4L2 M2M driver (`csrc/tripi_vpu.{h,c}`, Linlon `amvx` `/dev/video0`) supports **hardware input decoding** (`H264`, `HEVC`, `VP8`, `VP9`, `AV1`). Accordingly, `tripi_video_codec_policy_default()` enforces:

- **Input decode (`TRIPI_VIDEO_HW_LINLON_VPU`):** Permitted for `H264`, `HEVC`, `VP8`, `VP9`, `AV1`.
- **Output encode (`TRIPI_VIDEO_HW_LINLON_VPU`):** **Fails closed** with `TRIPI_VIDEO_ERR_OUTPUT_ENCODER_UNVERIFIED` unless an independently verified output-encoder capability (`verification_id` + non-zero 64-hex `verification_sha256`) is explicitly registered via `tripi_video_codec_register_verified_output_encoder()`.
- **Default output path:** `TRIPI_VIDEO_HW_CPU_RAW_FRAMES` (raw RGB frame ring / software encoding path).

---

## 3. Portable Host Verification

```bash
# ASan + UBSan + LSan
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
  tests/host/test_audio_video_unit.c csrc/tripi_audio.c \
  csrc/tripi_video_gen.c csrc/tripi_json.c csrc/tripi_hash.c \
  -lm -pthread -o /tmp/tripi_test_av_asan && \
  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" \
  UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
  /tmp/tripi_test_av_asan && rm -f /tmp/tripi_test_av_asan

# TSan
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
  tests/host/test_audio_video_unit.c csrc/tripi_audio.c \
  csrc/tripi_video_gen.c csrc/tripi_json.c csrc/tripi_hash.c \
  -lm -pthread -o /tmp/tripi_test_av_tsan && \
  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_av_tsan && \
  rm -f /tmp/tripi_test_av_tsan

# AArch64 (Cortex-A720) cross-compile check
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
  -Wall -Wextra -Werror -Wno-unused-function -I csrc \
  -c csrc/tripi_audio.c -o /tmp/chk_audio_arm64.o && \
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
  -Wall -Wextra -Werror -Wno-unused-function -I csrc \
  -c csrc/tripi_video_gen.c -o /tmp/chk_video_arm64.o && \
rm -f /tmp/chk_audio_arm64.o /tmp/chk_video_arm64.o
```

---

## 4. CIX P1 Hardware Parity Gates (`PENDING`)

Promotion of any real ASR checkpoint, TTS checkpoint, or low-resolution temporal video model on CIX P1 hardware requires executing the corresponding parity gates on a trusted board and recording live measurements per `docs/CI_AND_TESTING.md`:

| Gate ID | Scope | Promotion Evidence Required | CIX P1 Status |
|---|---|---|---|
| `X7-ASR-PARITY` | Real ASR checkpoint (e.g. supported Whisper-format GGUF/SafeTensors) | End-to-end WAV -> 16 kHz -> log-mel -> decode parity against reference WER on pinned audio split; measured RTF & peak RSS; contention check alongside text generation; verified SHA-256 recorded before flipping `verified = true`. | `PENDING` |
| `X7-TTS-PARITY` | Real TTS checkpoint + voice assets | End-to-end text normalization -> acoustic -> vocoder -> WAV parity; verified voice asset SHA-256 digests; latency/RTF & quality audit; contention check alongside text generation before flipping `verified = true`. | `PENDING` |
| `X8-VIDEO-PARITY` | Compatible licensed low-resolution temporal video checkpoint | Real pre-load budget vs measured peak RSS on CIX P1 LPDDR5; reference clip parity for temporal chunking & spatial tiled VAE decode (`seam_psnr_db`, temporal coherence); energy/time per clip; Linlon VPU input-decode-only guard intact unless independent output-encoder verification passes. | `PENDING` |
