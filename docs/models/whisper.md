# Whisper (`whisper-small` / `whisper-large-v3-turbo`) ASR

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | HuggingFace SafeTensors (`model.safetensors`, `config.json`, `tokenizer.json`) or GGUF; `whisper-small` (`971 MB`), `whisper-large-v3-turbo` (`1.62 GB`) |
| **Architecture / Params** | `whisper` encoder-decoder ASR (`csrc/tripi_whisper.{h,c}`): `whisper-small` (`244M`, `80`-mel, `d_model=768`, `12` enc / `12` dec); `whisper-large-v3-turbo` (`809M`, `128`-mel, `d_model=1280`, `32` enc / `4` dec) |
| **RAM Footprint** | `whisper-small`: `1,143.7 MiB` RSS / `2,015.2 MiB` peak HWM; `whisper-large-v3-turbo`: `1,851.9 MiB` RSS / `3,192.5 MiB` peak HWM (`8x Cortex-A720`) |
| **NPU / Stream Prep** | None (pure-C11 ARMv9.2 NEON log-mel STFT + encoder/decoder on `8x Cortex-A720`) |
| **CLI / API Features** | `tripi-cli --transcribe <wav> --whisper-model <dir>` (`--translate`, `--language`, `--timestamps`); OpenAI `POST /v1/audio/transcriptions` and `POST /v1/audio/translations` |
| **Best Verified RTF (`runs=3`)** | `whisper-small`: **`5,744.20 ms`** on `5.0 s` audio (**`RTF=1.1488`**, `0.87x RT`); `whisper-large-v3-turbo`: **`37,810.97 ms`** (**`RTF=7.5622`**, `0.13x RT`); `WER=0.000` on Kokoro speech round-trip |

## Optimal Setup & Commands

### Preparation

Stage a HuggingFace Whisper checkpoint directory (`openai/whisper-small` or `openai/whisper-large-v3-turbo`) containing `model.safetensors`, `config.json`, and `tokenizer.json` (or `vocab.json` + `merges.txt`). No GGUF conversion or NPU packing is required.

### Recommended `tripi-cli`

```bash
# Transcribe a 16 kHz WAV file with Whisper Small (8x Cortex-A720)
./build/tripi-cli --transcribe /path/to/audio.wav \
  --whisper-model /path/to/whisper-small \
  --language en --threads 8

# Translate speech to English with segment timestamps using Whisper Large-v3-Turbo
./build/tripi-cli --transcribe /path/to/audio.wav \
  --whisper-model /path/to/whisper-large-v3-turbo \
  --translate --timestamps --threads 8
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/chat-model.gguf \
  --whisper-model /path/to/whisper-small \
  --threads 8 --host 127.0.0.1 --port 8000

# OpenAI-compatible audio transcription
curl -s http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@/path/to/audio.wav" \
  -F "model=whisper-small" \
  -F "language=en"
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x Cortex-A720`, `warmup_runs=1`, `runs=3`, `5.0 s` audio clip) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mel / `d_model` / Layers | Load (ms) | Transcribe Med (ms) | `RTF` Med | Speed (`x RT`) | RSS / Peak HWM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `whisper-small` | `80`-mel / `768` / `12E+12D` | `394.12` | **`5,744.20`** | **`1.1488`** | **`0.87x`** | `1,143.7 / 2,015.2` |
| `whisper-large-v3-turbo` | `128`-mel / `1280` / `32E+4D` | `1,541.33` | `37,810.97` | `7.5622` | `0.13x` | `1,851.9 / 3,192.5` |

## Model-Specific Notes & Gotchas

- **Zero-WER live silicon verification:** Both `whisper-small` and `whisper-large-v3-turbo` achieved **`WER = 0.000`** on CIX P1 Gate 4 end-to-end speech synthesis + ASR round-trip testing (`Kokoro-82M` -> `Whisper`), plus live HTTP `200` on `POST /v1/audio/transcriptions`.
- **Automatic 80-mel vs 128-mel front-end:** `csrc/tripi_whisper.c` reads `num_mel_bins` from `config.json` and automatically switches between 80-mel (`whisper-small`) and 128-mel (`whisper-large-v3-turbo`) log-mel filterbanks and linear resampling to 16 kHz mono PCM.
- **Choosing between variants:** Use `whisper-small` for near-real-time interactive transcription (`0.87x RT`, `~2.0 GiB` HWM), and `whisper-large-v3-turbo` when higher multilingual accuracy outweighs batch latency (`~3.1 GiB` HWM).
- **Fail-closed unconfigured routes:** When `--whisper-model` is not passed to `tripi-server`, `/v1/audio/transcriptions` and `/v1/audio/translations` fail closed with `HTTP 501`/`503`.
