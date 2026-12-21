# R2 Step 0: Emitted `.inc` Duplication Audit (`5954300`)

[TriPi documentation](../README.md) · [Docs Index](README.md)

> **Archived Engineering Audit:** Step-0 baseline measurement on commit `5954300` that informed `R2`/`R3` (`LTO=1` release default).

Measured on commit `5954300` using `zig cc -target aarch64-linux-gnu -std=gnu11 -O3 -mcpu=cortex_a720 -fno-math-errno -pthread -fPIC -fvisibility=hidden` with `size` and `llvm-nm -S --defined-only`.

> **Environment note:** One Clang/LLVM compatibility quirk in `csrc/tripi_quant.inc:589` (`vshrq_n_u8(..., shift)` with loop variable `shift`, which GCC unrolls before checking) was temporarily substituted with `vshlq_u8(..., vdupq_n_s8(-shift))` in an out-of-tree `/tmp` overlay solely to collect aarch64 object measurements. `csrc/tripi_vision.c` could not be cross-compiled on this x86_64 host because `<vulkan/vulkan.h>` is not installed; its `tripi_quant.inc` footprint is inferred by inspection (`#include "tripi_quant.inc"` at line 9 pulls in the same `static __attribute__((constructor))` tables as `tripi_v2_pack.o`).

---

## 1. Object and Shared-Library Section Sizes (`size`, bytes)

| Artifact | `.text` | `.data` | `.bss` | Total (`dec`) | Includes `tripi_quant.inc`? |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `tripi_v2.o` | `852,796` | `60` | `5,084,356` | `5,937,212` | Yes (direct) |
| `tripi_v2_pack.o` | `60,820` | `8` | `32,768` | `93,596` | Yes (direct) |
| `tripi_v2_attn.o` | `21,172` | `0` | `526,336` | `547,508` | No |
| `tripi_stream.o` | `17,049` | `0` | `0` | `17,049` | No |
| `tripi_workspace.o` | `2,136` | `0` | `0` | `2,136` | Yes (direct; 0 quant syms emitted) |
| `tripi_runtime.o` | `2,801` | `0` | `0` | `2,801` | No |
| `tripi_sequence.o` | `13,392` | `0` | `0` | `13,392` | No |
| `tripi_v4_model.o` | `113,101` | `8` | `35,329` | `148,438` | Yes (via `tripi_moe.inc`) |
| **`libtripi_v2.so`** | **`978,287`** | **`1,220`** | **`5,646,404`** | **`6,625,911`** | `v2` + `v2_pack` (2 copies inside same DSO) |
| **`libtripi_v4.so`** | **`137,639`** | **`720`** | **`35,633`** | **`173,992`** | `v4_model` (+ `workspace` dead-stripped) |

---

## 2. Out-of-Line Defined Symbols per Quant-Including TU (`llvm-nm -S`)

| TU | Text Symbols | Emitted Text (B) | Data / Rodata / BSS Symbols | Emitted Data/BSS (B) |
| :--- | ---: | ---: | ---: | ---: |
| `tripi_v2.o` | `479` | `780,960` | `72` | `5,119,145` |
| `tripi_v2_pack.o` | `9` | `24,604` | `11` | `67,621` |
| `tripi_workspace.o` | `2` | `1,980` | `0` | `0` |
| `tripi_v4_model.o` | `28` | `75,584` | `15` | `70,182` |

---

## 3. Exact Duplicated Out-of-Line Symbols Across Measured TUs

Across the 4 compiled quant-including TUs (`tripi_v2.o`, `tripi_v2_pack.o`, `tripi_workspace.o`, `tripi_v4_model.o`), **15 symbols** are emitted more than once, totalling:
- **Extra `.text` bytes:** `30,148 B` (`~29.4 KiB`)
- **Extra `.rodata`/`.data`/`.bss` bytes:** `135,754 B` (`~132.6 KiB`)
- **Total measured duplication:** `165,902 B` (`~162.0 KiB`) — adding `tripi_vision.o` (4th consumer) adds ~`14.9 KiB` text + ~`67.9 KiB` rodata/bss (~`82.8 KiB` additional).

| Kind | Extra Bytes | Symbol | Emitted Copies |
| :---: | ---: | :--- | :--- |
| DATA (`b`) | `+65,536` | `tripi_iq1m_grid_w` | `tripi_v2.o` (32,768), `tripi_v2_pack.o` (32,768), `tripi_v4_model.o` (32,768) |
| DATA (`r`) | `+32,768` | `tripi_iq1s_grid` | `tripi_v2.o` (16,384), `tripi_v2_pack.o` (16,384), `tripi_v4_model.o` (16,384) |
| TEXT (`t`) | `+28,648` | `tripi_dequant_row` | `tripi_v2.o` (14,324), `tripi_v2_pack.o` (14,340), `tripi_v4_model.o` (14,324) |
| DATA (`r`) | `+16,384` | `tripi_iq2s_grid` | `tripi_v2.o` (8,192), `tripi_v2_pack.o` (8,192), `tripi_v4_model.o` (8,192) |
| DATA (`r`) | `+8,192` | `tripi_iq2xs_grid` | `tripi_v2.o` (4,096), `tripi_v2_pack.o` (4,096), `tripi_v4_model.o` (4,096) |
| DATA (`r`) | `+4,096` | `tripi_iq3s_grid` | `tripi_v2.o` (2,048), `tripi_v2_pack.o` (2,048), `tripi_v4_model.o` (2,048) |
| DATA (`r`) | `+4,096` | `tripi_iq2xxs_grid` | `tripi_v2.o` (2,048), `tripi_v2_pack.o` (2,048), `tripi_v4_model.o` (2,048) |
| DATA (`r`) | `+2,048` | `tripi_iq3xxs_grid` | `tripi_v2.o` (1,024), `tripi_v2_pack.o` (1,024), `tripi_v4_model.o` (1,024) |
| DATA (`r`) | `+2,048` | `tripi_iq2_even_signs` | `tripi_v2.o` (1,024), `tripi_v2_pack.o` (1,024), `tripi_v4_model.o` (1,024) |
| TEXT (`t`) | `+908` | `tripi_iq1m_init_tables` | `tripi_v2.o` (588), `tripi_v2_pack.o` (336), `tripi_v4_model.o` (572) |
| TEXT (`t`) | `+592` | `tripi_ggml_row_bytes` | `tripi_v2.o` (592), `tripi_v4_model.o` (592) |
| DATA (`b`) | `+512` | `tripi_iq1m_sc2_lut` | `tripi_v2.o` (512), `tripi_v4_model.o` (512) |
| DATA (`r`) | `+32` | `TRIPI_KVALUES_MXFP4` | `tripi_v2.o` (16), `tripi_v2_pack.o` (16), `tripi_v4_model.o` (16) |
| DATA (`r`) | `+32` | `TRIPI_IQ4NL_LUT` | `tripi_v2.o` (16), `tripi_v2_pack.o` (16), `tripi_v4_model.o` (16) |
| DATA (`r`) | `+10` | `tripi_dequant_row.pow3` | `tripi_v2.o` (5), `tripi_v2_pack.o` (5), `tripi_v4_model.o` (5) |

---

## 4. Key Findings & R2 Recommendations

1. **Hot NEON GEMM kernels are NOT duplicated out-of-line:** `tripi_workspace.o` emits **0 bytes** of quant code/tables, and none of the 136 `static inline` GEMM kernels duplicate across TUs (`tripi_v2_pack.o` only emits `tripi_dequant_row` + IQ tables).
2. **99% of measured duplication comes from just 2 sources:**
   - `tripi_dequant_row` (`~14.3 KiB` `.text` per copy, 3 copies -> `+28.6 KiB` extra `.text`)
   - IQ lookup tables + `static __attribute__((constructor)) tripi_iq1m_init_tables` (`~67.6 KiB` `.rodata`/`.bss` per copy, 3 copies -> `+135.8 KiB` extra data/BSS, including **2 copies inside `libtripi_v2.so` alone** from `tripi_v2.o` + `tripi_v2_pack.o`!).
3. **Low-risk R2 Phase 1 win:** Moving ONLY `tripi_iq2_tables.inc` (tables + constructor) and `tripi_dequant_row` / `tripi_ggml_row_bytes` into a single compiled `csrc/tripi_quant_tables.c` eliminates **~99.5% of measured binary duplication** with **zero inlining risk** to the hot `static inline` ARMv9.2 SMMLA/USMMLA/BFMMLA inner loops. Full `tripi_v2.c` family splitting remains primarily a build-time / modularity win rather than a binary-size win.
