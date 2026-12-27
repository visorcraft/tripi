# Image Conditioning, Edits & Variations (`D5`)

This guide documents TriPi's Phase 10 Task **D5** image conditioning, masked latent editing, variation generation, and bounded streaming `multipart/form-data` module (`csrc/tripi_image_edit.{h,c}`) for CIX P1 (Sky1 / CD8180) systems.

`csrc/tripi_image_edit.{h,c}` is a pure C11 library with C++17-compatible headers, zero `abort()`/`exit()` calls, and zero mutable global state, preserving existing text-to-image pipelines (`POST /v1/images/generations`) and public engine ABI exports (`csrc/exports/libtripi_engine.map`). It composes cleanly atop `csrc/tripi_artifacts.h` (D4), `csrc/tripi_png.h`, `csrc/tripi_json.h`, and `csrc/tripi_hash.h`, pairing with the Wan 2.1 VAE encoder in `csrc/tripi_anima_vae.c` and the FLUX.2 VAE encoder in `csrc/tripi_ideogram4.c`.

---

## 1. Capability Matrix: Masked Latent Blending vs. Trained Inpainting

TriPi explicitly distinguishes **masked latent blending** from a **trained inpainting** architecture via `TriPiImageEditMode`:

| Mode (`TriPiImageEditMode`) | Mechanism | Semantics & Limitations |
|---|---|---|
| `UNSUPPORTED` | No compatible image conditioning/editing backend. | Fails closed (`TRIPI_IMGEDIT_ERR_UNSUPPORTED_FAMILY`, HTTP `400`). |
| `MASKED_LATENT_BLEND` | Encodes the aligned source image with a compatible VAE encoder, adds strength-scheduled noise, and blends `z_t = (1 - m) * z_orig_t + m * z_pred_t` at every denoising step. | Works with text-to-image rectified-flow / diffusion backbones (such as Anima-Gem-2.9B and Ideogram 4) **without** extra mask-conditioned input channels. Preserved regions (`m = 0.0`) remain pinned to the exact forward-noised source latent trajectory; however, because the DiT was not explicitly trained on concatenated mask channels, large structural boundary edits can exhibit weaker seam coherence than a dedicated inpainting checkpoint. |
| `TRAINED_INPAINT` | Dedicated inpainting backbone trained with explicit concatenated mask and masked-latent conditioning inputs. | Not currently implemented by any shipped TriPi family. Explicitly requesting `TRAINED_INPAINT` against a `MASKED_LATENT_BLEND` family **fails closed** with `TRIPI_IMGEDIT_ERR_UNSUPPORTED_MODE` (HTTP `400`). |

### Per-Family Capability Table

| Family (`TriPiImageFamily`) | Edit Mode | `/v1/images/edits` | `/v1/images/variations` | `is_trained_inpaint` | Latent Geometry | Schedule | Notes |
|---|---|---|---|---|---|---|---|
| `anima` (`Anima-Gem-2.9B`) | `MASKED_LATENT_BLEND` | Yes (when Wan 2.1 VAE encoder is loaded) | Yes (when Wan 2.1 VAE encoder is loaded) | `false` | 16 ch, 8x VAE scale, stride 16 | Rectified Flow (`shift=3.0`) | Requires full Wan 2.1 VAE checkpoint with `encoder.*` and `quant_conv.*` weights. |
| `ideogram4` (`Ideogram 4`) | `MASKED_LATENT_BLEND` | No in built-in HTTP (`HTTP 501`) | Yes (when FLUX.2 VAE encoder is loaded) | `false` | 32 ch, 8x VAE scale, stride 16 | Rectified Flow (`shift=1.0`) | FLUX.2 32-ch KL VAE encoder (`tripi_i4_vae_encode`, CIX P1 verified `cos=0.999982`) + 2x2-patched 128-ch BN (`eps=1e-4`) and `POST /v1/images/variations` are live (`csrc/tripi_ideogram4.c`, `csrc/tripi_image_edit.c`, `csrc/tripi_server_app.c`; fails closed with `HTTP 501` if `encoder.*`/`quant_conv.*` weights are absent). Built-in HTTP `POST /v1/images/edits` intentionally returns **`HTTP 501 Not Implemented`** (`csrc/tripi_server_app.c`): prompt-conditioned HTTP edits require text encoder features and trained inpainting mask conditioning is not shipped. |
| `text_llm`, `vision_vlm`, `detector`, `unknown` | `UNSUPPORTED` | No | No | `false` | — | — | Non-image-editing families; fail closed. |

### Fail-Closed VAE Encoder Weight Verification

Default text-to-image decoding (`tripi_anima_vae_load()` in `csrc/tripi_anima_vae.c` and `tripi_i4_vae_load()` in `csrc/tripi_ideogram4.c`) continues to accept decoder-only checkpoints without changing `POST /v1/images/generations`. Before accepting `/v1/images/edits` (Anima) or `/v1/images/variations` (Anima or Ideogram 4):

1. Wan 2.1 (`tripi_image_edit_verify_wan_encoder_tensors()` / `tripi_anima_vae_has_encoder()`) and FLUX.2 (`tripi_i4_vae_has_encoder()` in `csrc/tripi_ideogram4.c`) verify that all required `encoder.*` and `quant_conv.*` tensors are loaded.
2. `tripi_image_edit_check_capability()` verifies that `encoder_ready == true` and that `encoder_latent_channels` and `encoder_spatial_scale` match the family contract (`16` and `8` for Anima; `32` and `8` for Ideogram 4).
3. If the checkpoint is decoder-only or incompatible, execution fails closed before allocation or inference with `TRIPI_IMGEDIT_ERR_MISSING_ENCODER` (HTTP `501`) and never silently falls back to unconditioned text-to-image. For Ideogram 4, built-in HTTP `POST /v1/images/edits` likewise fails closed with `HTTP 501 Not Implemented` (`csrc/tripi_server_app.c`).

---

## 2. Image Preprocessing, Orientation & Mask Alignment

### Bounded Pure-C PNG Decode & Resource Ceilings

`tripi_image_decode_png()` implements a zero-dependency RFC 2083 / RFC 1950 / RFC 1951 PNG decoder (8-bit Grayscale, Grayscale+Alpha, RGB, RGBA, and indexed `PLTE`+`tRNS`; stored, fixed Huffman, and dynamic Huffman DEFLATE; adaptive scanline filters 0..4; CRC-32 on every chunk; Adler-32 checksum verification):

- **Header-first bomb protection:** `IHDR` dimensions, pixel count, and estimated working memory are checked **before** allocating decompression or pixel buffers (`max_dim` default `2048`, hard ceiling `4096`; `max_pixels` default `4,194,304`, hard ceiling `16,777,216`; `max_encoded_bytes` default `16 MiB`).
- **Peak working-memory gate:** Before allocating preprocessing or latent tensors, `tripi_image_edit_estimate_working_bytes()` uses overflow-checked 64-bit arithmetic to budget source RGBA, aligned canvases, mask grids, all 6 latent workspaces (`z_raw`, `z_orig`, `eps`, `z_curr`, `z_pred`, `model_pred`), per-variant output buffers, and optional `backend_workspace_bytes`. Requests exceeding `limits.max_working_mem_bytes` (default `256 MiB`) fail closed with `TRIPI_IMGEDIT_ERR_MEMORY_BUDGET` (HTTP `507`) before allocation.

### EXIF Orientation & Aspect-Preserving Alignment

- **EXIF orientation (`1..8`):** PNG `eXIf` chunks (both little-endian `II` and big-endian `MM` TIFF headers, tag `0x0112`) are parsed automatically and normalized upright by `tripi_image_normalize_orientation()` (correctly swapping width and height for orientations `5`, `6`, `7`, and `8`).
- **Latent-stride alignment:** `tripi_image_compute_alignment()` aligns target dimensions to `pixel_align_stride` (`16` for Anima = `8x` VAE scale × `2x2` DiT patch; `8` for plain 8x VAE):
  - `TRIPI_IMG_FIT_CONTAIN_PAD` (default): preserves exact aspect ratio, avoids resampling blur for already-aligned or small auto-padded inputs (`is_identity` / 1:1 centered copy), and center-pads margins (with pad border mask = `0.0`, preserve).
  - `TRIPI_IMG_FIT_COVER_CROP`: preserves aspect ratio via uniform scaling and center crop.
  - `TRIPI_IMG_FIT_EXACT_STRETCH`: opt-in direct stretch to aligned target.

### Mask Semantics (`preserve = 0.0`, `replace = 1.0`)

- Orientation-normalized mask dimensions **must** match the orientation-normalized source image dimensions; mismatches fail closed with `TRIPI_IMGEDIT_ERR_MASK_MISMATCH` (HTTP `400`).
- **Extraction modes (`TriPiImageMaskSource`):**
  - `TRIPI_IMG_MASK_AUTO` (default): uses alpha channel (`replace = 1.0 - alpha / 255.0`, matching OpenAI's convention where transparent `alpha = 0` edits and opaque `alpha = 255` preserves) whenever the mask has alpha (`RGBA` / `Gray+A` / `PLTE+tRNS`); falls back to luminance (`replace = Y / 255.0`, white edits, black preserves) for non-alpha `RGB`/`Gray` masks.
  - `TRIPI_IMG_MASK_ALPHA`: strictly requires an alpha channel (fails closed on RGB/Gray masks).
  - `TRIPI_IMG_MASK_LUMINANCE`: always extracts ITU-R luma (`0.299 R + 0.587 G + 0.114 B`).
- Masks undergo the **exact same geometric transform** as the source image, then area-average (`vae_spatial_scale x vae_spatial_scale`) onto the latent grid `[lat_h, lat_w]`.
- `tripi_image_mask_classify()` explicitly classifies every mask as `ZERO` (100% preserve), `FULL` (100% replace), or `PARTIAL` (mixed).

---

## 3. Conditioning, Strength Schedules, Blending & Cancellation

- **Latent scaling:** Matches Wan 2.1 `AutoencoderKLWan` (`tripi_anima_vae.c`):
  - Encode normalization: `z_norm[c] = (z_raw[c] - mean[c]) / std[c]`
  - Decode unscaling: `z_raw[c] = z_norm[c] * std[c] + mean[c]`
- **Deterministic seeding (`TriPiImageEditSeed`):** Uses SplitMix64 + Box-Muller N(0, 1) matching `tripi_anima_randn()` bit-for-bit for variant `0`, with deterministic variant seed derivation (`tripi_image_seed_derive_variant()`) for `n > 1`. Repeated runs with identical seed produce bitwise-identical latents and PNG bytes.
- **Strength-to-timestep schedule (`strength` in `(0, 1]`):**
  - `TRIPI_IMG_SCHEDULE_RECTIFIED_FLOW` (FlowMatch, default `shift = 3.0`, matching `tripi_anima_flow_sigmas()`): computes `active_steps = clamp(floor(total_steps * strength), 1, total_steps)`, `start_index = total_steps - active_steps`, forward noising `z_orig_t = (1 - sigma) * z_orig + sigma * eps`, and Euler update `z_pred_next = z_curr + (sigma_next - sigma) * v`.
  - `TRIPI_IMG_SCHEDULE_DDIM`: scaled-linear VP-DDIM schedule with forward noising `z_orig_t = sqrt(alpha_bar) * z_orig + sqrt(1 - alpha_bar) * eps` and deterministic (`eta = 0`) DDIM updates.
- **Per-step masked latent blending:** At each step reaching `step_idx + 1`:
  ```text
  z_next[c, y, x] = (1 - m[y, x]) * z_orig_t[c, y, x] + m[y, x] * z_pred_next[c, y, x]
  ```
  Exact `m == 0.0` short-circuits directly to `z_orig_t` (so at final `sigma = 0.0`, unmasked latent cells equal `z_orig` bit-identically with zero floating-point drift or NaN leakage), and `m == 1.0` short-circuits to `z_pred_next`.
- **Cooperative & atomic cancellation:** Checked before preprocessing, before VAE encode, before/after every denoising step via either `TriPiImageEditCancelToken` (lock-free atomic acquire/release) or `should_cancel` callback; returns `TRIPI_IMGEDIT_ERR_CANCELLED` (HTTP `499`) with full cleanup and zero leaks.

---

## 4. Bounded Streaming Multipart Parsing & D4 Delivery

### Streaming Parser (`tripi_multipart_parse` / `tripi_multipart_feed`)

`TriPiMultipartParser` parses RFC 2046 / RFC 7578 `multipart/form-data` incrementally with **O(1) internal boundary buffering**:

- Only a fixed `boundary_len + 6` byte tail holdback (`<= 76` bytes) is retained during body streaming; bulk non-`'\r'` spans flush directly to `on_part_data` without copying.
- Strictly validates `Content-Type: multipart/form-data; boundary=...` (rejecting non-multipart media types with `415`, missing/duplicate/oversized `>70` boundaries and truncated streams lacking `--<boundary>--` with `400`).
- Enforces `max_parts` (default `16`, hard cap `64`), `max_total_bytes` (default `36 MiB`), `max_part_bytes` (default `16 MiB`), `max_header_bytes` (`8 KiB`), `max_preamble_bytes` (`4 KiB`), and `max_epilogue_bytes` (`512 B`).
- Sanitizes filenames (`tripi_multipart_filename_valid()`, rejecting `/`, `\`, `..`, NUL, control characters, and lengths `> 255`) and strictly allowlists raster `image/png` (rejecting `image/svg+xml`, `text/html`, `application/javascript`, etc. with HTTP `415`).

### Request Fields

| Endpoint | Required Parts | Optional Parts | Forbidden / Rejected |
|---|---|---|---|
| `POST /v1/images/edits` | `image` (PNG), `prompt` (non-empty, `<= 32 KiB`) | `mask` (PNG), `model`, `n` (`1..8`, default `1`), `size` (`WxH`), `strength` (`(0, 1]`, default `0.75`), `seed` (`uint64`, default `42`), `response_format` (`b64_json` default \| `url`) | Duplicate fields, unknown fields, non-PNG active MIME types, path-traversal filenames |
| `POST /v1/images/variations` | `image` (PNG) | `model`, `n` (`1..8`, default `1`), `size` (`WxH`), `strength` (`(0, 1]`, default `0.75`), `seed` (`uint64`, default `42`), `response_format` (`b64_json` default \| `url`) | `prompt`, `mask`, duplicate/unknown fields, non-PNG MIME types, unsafe filenames |

### Response Delivery (`b64_json` Default vs. D4 `url`)

`tripi_image_edit_deliver_response()` preserves `response_format: "b64_json"` as the unmodified stateless default (`{"created":...,"data":[{"b64_json":"..."}]}`).

When the caller explicitly requests `response_format: "url"`:
- Requires an active D4 `TriPiArtifactStore` (`csrc/tripi_artifacts.h`) and authenticated `TriPiAuthPrincipal`; fails closed (`TRIPI_IMGEDIT_ERR_ARTIFACT`) if absent.
- Publishes each generated PNG via `tripi_artifact_publish_image()` as a tenant-owned, expiring `img-<hex>` artifact (`/v1/files/img-<hex>/content`) with SHA-256 integrity metadata and strict cross-tenant isolation.
- Automatically rolls back (deletes) previously published variants if a multi-variant (`n > 1`) publication fails partway through (e.g., tenant quota exhaustion).

---

## 5. Verification Status

| Verification Gate | Status | Notes |
|---|---|---|
| Portable Host Unit Suite (`tests/host/test_image_edits_unit.c`, ASan+UBSan+LSan & TSan) | `MEASURED` | Covers capability matrix, mode distinction, Wan 2.1 tensor probe, PNG decode (stored/fixed/dynamic Huffman, PLTE+tRNS, filters 0..4, CRC/Adler, decompression bomb), EXIF orientations 1..8, stride alignment, alpha/luminance masks, zero/full/partial masked latent blending, rectified-flow & DDIM schedules, repeated-seed determinism, memory ceiling refusal, cooperative & cross-thread atomic cancellation, 1-byte streaming multipart parsing, and D4 `TriPiArtifactStore` URL delivery + rollback. |
| Header Compatibility (ISO C11 `-Wpedantic -Werror` & C++17 `-Werror`) | `MEASURED` | Verified clean on `csrc/tripi_image_edit.h`. |
| AArch64 Cross-Compile (`zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -Wall -Wextra -Werror`) | `MEASURED` | Verified clean on `csrc/tripi_image_edit.c`. |
| CIX P1 Hardware VAE Encoder Parity & Live Anima Edit / Ideogram 4 Variation Gate (Phase 5 Gate 4 & Phase 6B) | `MEASURED` | Verified on a 32 GB CIX P1 (Sky1 / CD8180) system (`v2.0.0`, Phase 5 Gate 4 `82a2d6e` & Phase 6B `runs=3` in [`bench/scoreboard.json`](../bench/scoreboard.json)): Wan 2.1 VAE encoder parity **`cos=0.999998`** and FLUX.2 VAE encoder parity **`cos=0.999982`** vs PyTorch FP32, exact unmasked preservation (**`MAE=0.00`**), live `POST /v1/images/{edits,variations}` on Anima (`anima-edit` `512x512` 4-step real median **`86.90 s`** = `2.82 s` VAE encode + `77.78 s` DiT + `6.29 s` VAE decode, `extrapolated=false`, `4,395.2 MiB` RSS / `9,530.3 MiB` HWM), and live `POST /v1/images/variations` on Ideogram 4 (with built-in HTTP `POST /v1/images/edits` intentionally returning `HTTP 501`). |
