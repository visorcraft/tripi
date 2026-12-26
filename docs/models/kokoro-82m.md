# Kokoro-82M (24 kHz Pure-C TTS)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | SafeTensors (`kokoro-v1_0.safetensors` + `config.json` + `voices/*.safetensors`, `~711 MB` directory) |
| **Architecture / Params** | `kokoro-82m` (82M StyleTTS2/ISTFTNet 24 kHz neural TTS + zero-dependency pure-C11 English G2P lexicon in `csrc/tripi_kokoro.{h,c}` + `csrc/tripi_kokoro_lexicon.inc`) |
| **RAM Footprint** | `383.6 MiB` RSS / `638.5 MiB` peak HWM (`8x Cortex-A720`) |
| **NPU / Stream Prep** | None (pure-C11 ARMv9.2 NEON synthesis on `8x Cortex-A720`) |
| **CLI / API Features** | `tripi-cli --speak "<text>" --kokoro-model <dir> --voice af_heart --audio-out out.wav` (plus `--phonemes` for raw IPA); OpenAI `POST /v1/audio/speech` (buffered WAV & chunked stream) |
| **Best Verified RTF (`runs=3`)** | **`8,473.25 ms`** for `7.975 s` of `24 kHz` mono audio (**`RTF=1.0625`**, **`0.94x RT`**) |

## Optimal Setup & Commands

### Preparation

Stage `hexgrad/Kokoro-82M` as `kokoro-v1_0.safetensors`, `config.json`, and voice style embeddings under `voices/<voice>.safetensors` (e.g., `voices/af_heart.safetensors`, shape `[510, 1, 256]`) in `/path/to/kokoro-82m/`.

### Recommended `tripi-cli`

```bash
# Synthesize 24 kHz mono WAV speech from plain English text
./build/tripi-cli --speak "The quick brown fox jumps over the lazy dog." \
  --kokoro-model /path/to/kokoro-82m \
  --voice af_heart --speed 1.0 \
  --audio-out speech.wav --threads 8

# Optional raw Misaki/Kokoro IPA phoneme input
./build/tripi-cli --speak "həlˈoʊ wˈɜːld" --phonemes \
  --kokoro-model /path/to/kokoro-82m \
  --voice af_heart --audio-out ipa.wav --threads 8
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/chat-model.gguf \
  --kokoro-model /path/to/kokoro-82m \
  --threads 8 --host 127.0.0.1 --port 8000

# OpenAI-compatible speech synthesis (24 kHz RIFF WAV)
curl -s http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"kokoro-82m","voice":"af_heart","input":"Hello world from TriPi.","response_format":"wav"}' \
  --output speech.wav
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x Cortex-A720`, `warmup_runs=1`, `runs=3`, `24 kHz` mono PCM WAV) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Sample Rate | Load (ms) | Synth Med (ms) | Audio Dur Med (s) | `RTF` Med | Speed (`x RT`) | RSS / Peak HWM (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kokoro-82m` | `24,000 Hz` | `290.02` | **`8,473.25`** | `7.975` | **`1.0625`** | **`0.94x`** | `383.6 / 638.5` |

## Model-Specific Notes & Gotchas

- **Zero external G2P runtime dependencies:** Built-in English grapheme-to-phoneme conversion (`csrc/tripi_kokoro_lexicon.inc`) runs entirely in C11 without espeak-ng or Python, with optional `--kokoro-lexicon <path>` overrides and `--phonemes` passthrough for direct IPA control.
- **Verified intelligibility on CIX P1:** Gate 4 round-trip verification (`Kokoro-82M` `af_heart` -> `whisper-small` & `whisper-large-v3-turbo`) produced clean 24 kHz mono WAV audio (`rms=0.0460`, `peak=0.3185`) transcribed at **`WER = 0.000`**.
- **Low RAM co-residency:** At `383.6 MiB` RSS (`638.5 MiB` peak HWM), Kokoro-82M easily co-resides alongside an active LLM or Whisper ASR model on 32 GB CIX P1 systems.
