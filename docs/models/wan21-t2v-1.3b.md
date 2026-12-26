# Wan 2.1 1.3B Text-to-Video (T2V)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | Diffusers SafeTensors directory (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, `~28.9 GB` on disk: `text_encoder/` UMT5-XXL, `transformer/` 1.3B 3D DiT, `vae/` Causal 3D VAE, `tokenizer/`, `scheduler/`) |
| **Architecture / Params** | `wan21-1.3b` (`csrc/tripi_wan21.{h,c}`, `csrc/tripi_wan21_vae.{h,c}`, `csrc/tripi_video_gen.{h,c}`): 3-stage phase-sequential pipeline (UMT5-XXL -> 30L 1.3B Video DiT -> Causal 3D Wan VAE -> built-in zero-dep MJPEG AVI / PNG / opt-in ffmpeg MP4 muxer) |
| **RAM Footprint** | Strict phase-sequential unload keeps peak HWM at **`11,982.1 MiB`** (`11.7 GiB`, `0` swap): Stage 1 UMT5 `8,882.4 MiB` -> Stage 2 DiT `2,733.8 MiB` -> Stage 3 VAE `2,733.8 MiB` (`92.1 MiB` post-unload RSS) |
| **NPU / Stream Prep** | None (pure-C11 `8x Cortex-A720` with strict LPDDR5 memory budgeting and zero-swap phase unloading) |
| **CLI / API Features** | `tripi-cli --video-out out.avi --wan21-model <dir> -p "..." --video-frames 5`; async/sync OpenAI-style `POST /v1/videos/generations`, `GET /v1/videos/generations/{id}`, `DELETE /v1/videos/generations/{id}` (cooperative cancel), D4 `/v1/files/{id}/content` publishing |
| **Best Verified Latency (`runs=3`)** | `256x160`, `5` frames @ `16 fps`, `4` real steps (`extrapolated=false`): **`50.26 s`** total (`umt5=14.10 s`, `dit=32.38 s`, `vae=3.77 s`, `mux=5.02 ms`) |

## Optimal Setup & Commands

### Preparation

Download `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (`model_index.json`, `text_encoder/`, `tokenizer/`, `transformer/`, `vae/`, `scheduler/`) into `/path/to/wan2.1-t2v-1.3b/`. No offline weight conversion is required.

### Recommended `tripi-cli`

```bash
# Generate a 256x160 5-frame MJPEG AVI clip (zero external dependencies, zero swap)
./build/tripi-cli --video-out clip.avi \
  --wan21-model /path/to/wan2.1-t2v-1.3b \
  --video-frames 5 --width 256 --height 160 --steps 4 --seed 42 \
  -p "a calm ocean wave breaking at golden sunset" \
  --threads 8

# Optional H.264/MP4 muxing (opt-in --allow-ffmpeg-mux, default OFF)
./build/tripi-cli --video-out clip.mp4 --allow-ffmpeg-mux \
  --wan21-model /path/to/wan2.1-t2v-1.3b \
  --video-frames 5 --width 256 --height 160 --steps 4 \
  -p "a red fox walking through snow" --threads 8
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/chat-model.gguf \
  --wan21-model /path/to/wan2.1-t2v-1.3b \
  --video-output-dir /var/lib/tripi/videos \
  --threads 8 --host 127.0.0.1 --port 8000

# Enqueue an async video generation job (returns HTTP 202 + Location)
curl -s http://127.0.0.1:8000/v1/videos/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a calm ocean wave at sunset","width":256,"height":160,"num_frames":5,"steps":4}'
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x Cortex-A720`, `warmup_runs=1`, `runs=3`, `256x160`, `5` frames @ `16 fps`, `4` real steps, `extrapolated=false`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Resolution / Steps | Text Encode (UMT5) | DiT (4-Step) | 3D VAE | AVI Mux | Total Med | Stage Peak RSS (1 / 2 / 3) | Peak HWM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `wan21-1.3b-t2v` | `256x160x5f` / `4`-step | `14.10 s` | `32.38 s` | `3.77 s` | `5.02 ms` | **`50.26 s`** | `8,882 / 2,734 / 2,734 MiB` | `11,982.1` |

## Model-Specific Notes & Gotchas

- **Phase-sequential memory discipline:** UMT5-XXL, the 1.3B Video DiT, and the Causal 3D VAE are never resident simultaneously (`simultaneous_peak_weight_mib = 8,833.0 MiB`), keeping total `VmHWM` under `12 GiB` with `0 kB` swap on 32 GB CIX P1 boards.
- **Frame count constraint (`1 + 4*k`):** Wan 2.1's 4x temporal-compression Causal 3D VAE requires frame counts of the form `1 + 4*k` (e.g., `5`, `9`, `13`, `17`), and width/height divisible by `16`.
- **Built-in zero-dep AVI vs opt-in MP4:** Default output writes standard `RIFF/AVI1` MJPEG (`22,282 B` in `tripi-bench`, verified decodable with `ffmpeg` with clean per-frame motion). H.264/MP4 subprocess muxing is strictly opt-in via `--allow-ffmpeg-mux` (default OFF).
- **Linlon VPU scope:** On CIX P1, the Linlon VPU is wired for hardware video decode input only (not T2V encode); T2V generation runs on `8x Cortex-A720`.
