# TriPi C ABI Contract & Evolution Policy (`docs/C_ABI.md`)

[TriPi Documentation](../README.md) · [Docs Index](README.md)

This document specifies the stable C11 Application Binary Interface (ABI) exposed by `libtripi_engine.so.1` and related TriPi runtime shared libraries on Linux LP64 targets (**x86_64** and **AArch64 / CIX P1 Sky1 / CD8180**).

---

## 1. Shared Library Identity, Headers & Symbol Hygiene

- **Shared library & SONAME:** `libtripi_engine.so.1` (`SOVERSION = 1`), linked with `-Wl,-soname,libtripi_engine.so.1` and relocatable `-Wl,-rpath,'$ORIGIN:$ORIGIN/../lib'`.
- **Installed narrow ABI headers:** `tripi_engine_abi.h` and `tripi_version.h` (self-contained C11/C++ headers depending only on `<stdbool.h>`, `<stddef.h>`, `<stdint.h>`).
- **Explicit linker version script:** [`csrc/exports/libtripi_engine.map`](../csrc/exports/libtripi_engine.map) exports strictly the `25` explicitly named public symbols declared in `csrc/tripi_engine_abi.h` under versioned ELF nodes (`TRIPI_ENGINE_1.0`, `TRIPI_ENGINE_1.1`, `TRIPI_ENGINE_1.2`) and hides every unlisted symbol via `local: *;`. Internal runtime symbols shared by TriPi binaries live in `libtripi_runtime_int.so.1` (`csrc/exports/libtripi_runtime_int.map`), and explicit handle-based kernel/streaming APIs live in `libtripi_v4.so.1` (`csrc/exports/libtripi_v4.map`).
  - Global wildcards (`*`), internal helpers (`tripi_eng_*`), and test hooks (`*for_test*`) are **forbidden** in `libtripi_engine.map` and public headers.
  - Private execution state (`TriPiEngine` internals) stays behind the opaque `TriPiEngine *` handle.
  - Library code must never call `abort()` or `exit()`.

---

## 2. ABI Version Negotiation

The narrow ABI version is packed into a `uint32_t` as `(MAJOR << 16) | MINOR`:

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `TRIPI_ENGINE_ABI_MAJOR` | `1u` | Breaking ABI generation (matches SONAME `libtripi_engine.so.1`) |
| `TRIPI_ENGINE_ABI_MINOR` | `3u` | Backward-compatible minor revision (`v1.0` frozen, `v1.1` sized defaults & `TriPiAbiGenOptions`, `v1.2` narrow tokenizer wrappers, `v1.3` E4 sampler controls & exact logprobs) |
| `TRIPI_ENGINE_ABI_V1_0` | `0x00010000u` | Initial frozen R4a narrow ABI |
| `TRIPI_ENGINE_ABI_V1_1` | `0x00010001u` | A3 sized default initializers & `tripi_abi_engine_generate_ids_ex()` |
| `TRIPI_ENGINE_ABI_V1_2` | `0x00010002u` | D1 narrow tokenizer wrappers (`vocab_size`, `encode`, `decode`, `decode_piece`) & status codes |
| `TRIPI_ENGINE_ABI_V1_3` | `0x00010003u` | E4 sampler controls (`min_p`, `typical_p`, presence/frequency penalties, `logit_biases`) & exact logprob reporting (`128 B` `TriPiAbiGenOptions`; no new ELF symbol exports) |

Callers verify runtime compatibility immediately after load:

```c
uint32_t runtime_abi = 0;
if (tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION, &runtime_abi) != 0) {
    fprintf(stderr, "incompatible libtripi_engine ABI: want 0x%08x, got 0x%08x\n",
            TRIPI_ENGINE_ABI_VERSION, runtime_abi);
    return -1;
}
```

**Compatibility rule in `tripi_engine_check_abi(expected, &actual)`:**
1. Always writes the runtime ABI version to `*out_actual` (if non-NULL), even on error.
2. Succeeds (`0`) if and only if `runtime_major == expected_major` **and** `runtime_minor >= expected_minor`.
3. A binary compiled against **v1.0** (`0x00010000u`), **v1.1** (`0x00010001u`), or **v1.2** (`0x00010002u`) runs unmodified against a **v1.3** (`0x00010003u`) DSO (`TRIPI_ENGINE_1.0`, `TRIPI_ENGINE_1.1`, and `TRIPI_ENGINE_1.2` symbol nodes are preserved).
4. A binary compiled against **v1.4** (`0x00010004u`) or **v2.0** (`0x00020000u`) is rejected (`-1`) by a **v1.3** runtime.

---

## 3. Frozen v1.0 Binary Contracts (LP64: x86_64 & AArch64)

All v1.0 narrow ABI structs, their `sizeof`, `_Alignof`, field offsets, exact-size checks, and padding regions are **permanently frozen** within SONAME `libtripi_engine.so.1`. Every offset below is compile-time asserted on both `x86_64` and `aarch64-linux-gnu` in [`tests/host/abi_v1_0_snapshot.h`](../tests/host/abi_v1_0_snapshot.h).

### 3.1 Narrow Public ABI Structs (`csrc/tripi_engine_abi.h`)

| Struct | `sizeof` | `_Alignof` | Padding Bytes (Frozen — **Never Reuse**) | Exact-Size Check |
| :--- | ---: | ---: | :--- | :--- |
| `TriPiAbiEngineConfig` | `64` | `8` | `[4..7]` internal, `[60..63]` tail (after `log_plan` @ 59) | `struct_size == 64` |
| `TriPiAbiGenParams` | `56` | `8` | `[36..39]` internal, **`[52..55]` tail** (after `n_stop_strings` @ 48) | `struct_size == 56` |
| `TriPiAbiEngineInfo` | `144` | `8` | `[116..119]` internal, `[132..135]` internal | `struct_size == 144` |
| `TriPiAbiGenStats` | `88` | `8` | `[12..15]` internal | `struct_size == 88` |

> **Critical padding rule:** Never place a new field in existing internal or tail padding—in particular, the last 4 bytes (`[52..55]`) of the LP64 56-byte `TriPiAbiGenParams` struct or `[60..63]` of `TriPiAbiEngineConfig`. Existing v1.0 callers may pass stack-allocated structs with uninitialized/non-zero tail padding bytes. Entry points read only named v1.0 fields and leave caller padding untouched.

#### Exact Field Offsets (LP64)

- **`TriPiAbiEngineConfig` (64 B):** `struct_size@0`, `gguf_path@8`, `npu_cache_dir@16`, `spv_dir@24`, `n_threads@32`, `tmax@36`, `kv_type@40`, `kv_window@44`, `kv_sinks@48`, `gpu_head_frac@52`, `npu_policy@56`, `gpu_head_policy@57`, `bounded_kv_policy@58`, `log_plan@59`.
- **`TriPiAbiGenParams` (56 B):** `struct_size@0`, `max_new@4`, `temperature@8`, `top_k@12`, `top_p@16`, `repeat_penalty@20`, `seed@24`, `mtp_policy@32`, `pld_policy@33`, `eagle3_policy@34`, `drafter_policy@35`, `stop_strings@40`, `n_stop_strings@48`.
- **`TriPiAbiEngineInfo` (144 B):** `struct_size@0`, `family@4`, `arch[64]@8`, `nl@72`, `H@76`, `NH@80`, `NKV@84`, `HD@88`, `NE@92`, `TOPK@96`, `FF@100`, `vocab@104`, `tmax@108`, `kv_type@112`, `kv_bytes@120`, `has_npu@128`, `has_gpu_head@129`, `has_mtp@130`, `can_batch@131`, `load_s@136`.
- **`TriPiAbiGenStats` (88 B):** `struct_size@0`, `prompt_tokens@4`, `generated_tokens@8`, `prefill_s@16`, `decode_s@24`, `pp_tps@32`, `decode_tps@40`, `ttft_ms@48`, `finish_reason[32]@56`.

### 3.2 Protected Internal Engine & Streaming Structs

The internal engine wrappers exported by `libtripi_runtime_int.so.1` (`csrc/tripi_engine_c.h`) and the streaming telemetry contract in `libtripi_v4.so.1` (`csrc/tripi_stream.h`) are also frozen, including by-value passing and returning:

| Struct | Header | `sizeof` | `_Alignof` | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `TriPiEngineConfig` | `tripi_engine_c.h` | `304` | `8` | Written in full by `tripi_engine_config_default()` |
| `TriPiGenParams` | `tripi_engine_c.h` | `112` | `8` | Written in full by `tripi_gen_params_default()` |
| `TriPiCanonSampler` | `tripi_engine_c.h` | `20` | `4` | Written in full by `tripi_canonicalize_sampler()` |
| `TriPiGenStats` | `tripi_engine_c.h` | `272` | `8` | Legacy generation telemetry |
| `TriPiLoadTimers` | `tripi_engine_c.h` | `88` | `8` | Embedded in `TriPiEngineInfo` @ 336 |
| `TriPiSpecGateStats` | `tripi_engine_c.h` | `48` | `8` | Per-engine speculation gate snapshot |
| `TriPiEngineInfo` | `tripi_engine_c.h` | `456` | `8` | Legacy engine info snapshot |
| `TriPiHeadTopkReq` | `tripi_engine_c.h` | `48` | `8` | Batched LM-head top-k request |
| `TriPiStreamStats` | `tripi_stream.h` | **`312`** | `8` | Compile-time asserted (`csrc/tripi_stream.c`, `tests/host/abi_v1_0_snapshot.h`) |

Legacy v1.0 initializers (`tripi_abi_config_default`, `tripi_abi_gen_params_default`, `tripi_engine_config_default`, `tripi_gen_params_default`) write exactly `sizeof(*dst)` bytes and remain unchanged for existing callers.

---

## 4. Safe Versioned Expansion Pattern (ABI v1.1+)

Instead of mutating frozen v1.0 structs, new request/configuration/output capabilities are added alongside existing entry points using **capacity-checked initializers** and **size-stamped, versioned option structs**.

### 4.1 Capacity-Checked Sized Defaults (`TRIPI_ENGINE_1.1`)

```c
int tripi_abi_config_default_sized(TriPiAbiEngineConfig *cfg, size_t capacity);
int tripi_abi_gen_params_default_sized(TriPiAbiGenParams *params, size_t capacity);
int tripi_abi_gen_options_default_sized(TriPiAbiGenOptions *opts, size_t capacity);
```

- **Capacity check before any write:** If the pointer is `NULL` or `capacity` is smaller than the minimum valid struct size (or is not a recognized prefix milestone for `TriPiAbiGenOptions`), the function returns `-1` and writes **zero bytes**.
- **Bounded write:** When `capacity` exceeds the runtime's supported struct size (e.g., a newer caller running on an older minor runtime), only the runtime's defined bytes are written, `struct_size` is stamped with the actual written size, and trailing caller bytes `[supported_size..capacity)` are never touched.

### 4.2 `TriPiAbiGenOptions` (v1.1 / v1.3) & `tripi_abi_engine_generate_ids_ex()`

```c
#define TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE  16u
#define TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE    64u
#define TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE    128u

/* ABI v1.3 logit bias entry (8 B, align 4, zero padding). */
typedef struct {
    int32_t token_id;              /* in-vocabulary token ID [0, vocab) */
    float   bias;                  /* finite additive bias in [-100.0, 100.0] */
} TriPiAbiLogitBias;

/* ABI v1.3 top-alternative logprob entry (24 B on LP64, align 8, zero padding). */
typedef struct {
    int32_t     token_id;
    float       logprob;           /* unit-temp post-mask/transform pre-truncation log-softmax */
    const char *utf8_bytes;        /* borrowed piece bytes valid during callback invocation */
    size_t      utf8_len;
} TriPiAbiLogprobAlt;

/* ABI v1.3 per-token logprob event delivered to TriPiAbiLogprobCallback (48 B on LP64, align 8). */
typedef struct {
    uint32_t                  struct_size;        /* sizeof(TriPiAbiTokenLogprob) */
    int32_t                   token_id;
    const char               *utf8_bytes;         /* borrowed piece bytes valid during callback */
    size_t                    utf8_len;
    float                     logprob;            /* chosen-token logprob (unit-temp, pre-truncation) */
    float                     draw_prob;          /* actual sampling draw prob (distinct from exp(logprob)) */
    const TriPiAbiLogprobAlt *top_alternatives;   /* [n_top_alternatives], desc by (logprob, -token_id) */
    int32_t                   n_top_alternatives;
    uint32_t                  reserved;           /* always 0 in v1.3 */
} TriPiAbiTokenLogprob;

typedef int (*TriPiAbiLogprobCallback)(const TriPiAbiTokenLogprob *entry, void *user);

typedef struct {
    /* Header milestone (16 B, offsets 0..15) */
    uint32_t                 struct_size;       /* 16, 64, or 128 (sizeof(TriPiAbiGenOptions)) */
    uint32_t                 abi_version;       /* caller ABI version (TRIPI_ENGINE_ABI_VERSION) */
    uint64_t                 flags;             /* bitmask of TRIPI_ABI_GEN_OPT_FLAG_* (must be 0) */
    /* ABI v1.1/v1.2 frozen prefix (48 B, offsets 16..63; total 64 B) */
    uint64_t                 reserved[6];       /* must be zero in v1.1..v1.3 */
    /* ABI v1.3 E4 sampler & logprob extensions (64 B, offsets 64..127; total 128 B) */
    float                    min_p;             /* 0.0 = off, valid [0.0, 1.0] */
    float                    typical_p;         /* 0.0 or 1.0 = off, valid [0.0, 1.0] */
    float                    presence_penalty;  /* 0.0 = off, valid [-2.0, 2.0] */
    float                    frequency_penalty; /* 0.0 = off, valid [-2.0, 2.0] */
    int32_t                  penalty_window;    /* 0 = default (64), valid [0, 131072] */
    int32_t                  top_logprobs;      /* 0..20 (requires logprobs == 1) */
    uint32_t                 logprobs;          /* 0 = off, 1 = on */
    uint32_t                 n_logit_biases;    /* 0..300 unique in-vocab entries */
    const TriPiAbiLogitBias *logit_biases;      /* borrowed array [n_logit_biases] */
    TriPiAbiLogprobCallback  logprob_cb;        /* optional per-token logprob callback */
    void                    *logprob_user;      /* optional opaque user pointer for logprob_cb */
    uint64_t                 reserved_v1_3;     /* must be zero in v1.3 */
} TriPiAbiGenOptions;       /* total 128 B, align 8, zero padding */
```

```c
int tripi_abi_engine_generate_ids_ex(TriPiEngine *eng,
                                     const int32_t *prompt_ids, int n_prompt,
                                     const TriPiAbiGenParams *params,
                                     const TriPiAbiGenOptions *opts,
                                     TriPiAbiTokenCallback cb, void *cb_user,
                                     int32_t **out_ids_opt, int *out_n_ids_opt,
                                     TriPiAbiGenStats *out_stats);
```

**Strict validation & forward-compatibility semantics:**
1. **`opts == NULL`:** Executes with exact `tripi_abi_engine_generate_ids()` behavior.
2. **Recognized sizes only:** Reads only the 4-byte `struct_size` header first. In ABI v1.3, accepted sizes are `16` (`TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE`), `64` (`TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE`), and `128` (`TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE`, `== sizeof(TriPiAbiGenOptions)`). Any undersized, unrecognized intermediate, or oversized `struct_size` returns `-1` without invoking the backend or modifying `out_stats` / `out_ids_opt`.
3. **Omitted fields default cleanly:** Only `opts->struct_size` bytes are copied into a default-initialized local `TriPiAbiGenOptions`; omitted trailing fields (e.g., v1.3 sampler/logprob fields when a v1.1/v1.2 caller passes a 64-byte struct) take their documented defaults without reading past the caller's allocation.
4. **Supported versions only:** `opts->abi_version` must have `major == TRIPI_ENGINE_ABI_MAJOR` and `1 <= minor <= runtime_minor` (e.g., `v1.1`, `v1.2`, and `v1.3` are all accepted on a `v1.3` runtime). Version `0`, `v1.0` (predating `TriPiAbiGenOptions`), future minors (`v1.4+`), or wrong majors (`v2.0+`) return `-1`.
5. **Fail-closed flags & reserved fields:** Unknown bits in `opts->flags`, non-zero entries in `opts->reserved[]`, or non-zero `opts->reserved_v1_3` return `-1` cleanly so newer callers cannot have requested options silently ignored on an older runtime.

### 4.3 Example Usage (ABI v1.1 Consumer)

```c
#include <tripi_engine_abi.h>

uint32_t actual = 0;
if (tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION, &actual) != 0) return -1;

TriPiAbiEngineConfig cfg;
if (tripi_abi_config_default_sized(&cfg, sizeof(cfg)) != 0) return -1;
cfg.gguf_path = "/path/to/model.gguf";

TriPiEngine *eng = tripi_abi_engine_create(&cfg);
if (!eng) return -1;

TriPiAbiGenParams gp;
TriPiAbiGenOptions opts;
if (tripi_abi_gen_params_default_sized(&gp, sizeof(gp)) != 0 ||
    tripi_abi_gen_options_default_sized(&opts, sizeof(opts)) != 0) {
    tripi_abi_engine_destroy(eng);
    return -1;
}

TriPiAbiGenStats stats = { .struct_size = sizeof(stats) };
int32_t *out_ids = NULL;
int n_out = 0;
const int32_t prompt[] = { 1, 2, 3 };
int rc = tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &gp, &opts,
                                          NULL, NULL, &out_ids, &n_out, &stats);
tripi_abi_free(out_ids);
tripi_abi_engine_destroy(eng);
```

### 4.4 Narrow Tokenizer Wrappers (`TRIPI_ENGINE_1.2`)

ABI v1.2 exports four narrow tokenizer wrappers under symbol node `TRIPI_ENGINE_1.2` (inheriting `TRIPI_ENGINE_1.1`) along with explicit negative status codes (`0 = ok`, `< 0 = error`):

```c
enum {
    TRIPI_ABI_OK                   =  0,
    TRIPI_ABI_ERR_INVALID_ARG      = -1,
    TRIPI_ABI_ERR_BUFFER_TOO_SMALL = -2,
    TRIPI_ABI_ERR_OVERFLOW         = -3,
    TRIPI_ABI_ERR_NO_TOKENIZER     = -4,
    TRIPI_ABI_ERR_INVALID_TOKEN_ID = -5,
    TRIPI_ABI_ERR_INTERNAL         = -6,
};

int32_t tripi_abi_engine_vocab_size(const TriPiEngine *eng);
int     tripi_abi_engine_encode(const TriPiEngine *eng,
                                const char *text, size_t text_len,
                                bool add_bos, bool parse_special,
                                int32_t *out_ids, int32_t out_cap,
                                int32_t *out_n_ids);
int     tripi_abi_engine_decode(const TriPiEngine *eng,
                                const int32_t *ids, int32_t n_ids,
                                bool skip_special,
                                char *out_utf8, size_t out_cap,
                                size_t *out_len);
int     tripi_abi_engine_decode_piece(const TriPiEngine *eng,
                                      int32_t token_id,
                                      char *out_bytes, size_t out_cap,
                                      size_t *out_len);
```

**Contract & buffer-safety rules:**
- **`tripi_abi_engine_vocab_size(eng)`:** Returns the attached tokenizer's vocabulary size (`> 0`), falling back to `info.vocab` when no tokenizer is attached (e.g., synthetic descriptor engines), or `-1` if `eng == NULL`/invalid.
- **`tripi_abi_engine_encode(...)`:**
  - `add_bos`: `true` prepends the tokenizer's BOS token (when `bos_id >= 0`); `false` omits BOS.
  - `parse_special`: `true` splits on recognized special/control tokens; `false` encodes special strings literally.
  - **Capacity query:** Pass `out_ids == NULL` and `out_cap == 0`; returns `TRIPI_ABI_OK` (`0`) with exact token count in `*out_n_ids`.
  - **No silent truncation / overflow:** If `out_ids != NULL` and `out_cap < required`, writes **0 entries** to `out_ids`, sets `*out_n_ids = required`, and returns `TRIPI_ABI_ERR_BUFFER_TOO_SMALL` (`-2`). `text_len > INT32_MAX - 1` returns `TRIPI_ABI_ERR_OVERFLOW` (`-3`).
- **`tripi_abi_engine_decode(...)`:**
  - Validates every `ids[i]` against `[0, vocab_size)`; any out-of-range ID returns `TRIPI_ABI_ERR_INVALID_TOKEN_ID` (`-5`) without modifying `out_utf8`.
  - Assembles multi-token UTF-8 sequences across token boundaries; incomplete/invalid trailing or orphan bytes are replaced with `U+FFFD` (`EF BF BD`) in BPE/SPM tokenizers (or omitted in byte-identity mode matching `TriPiStreamDecoder`).
  - **Capacity query:** Pass `out_utf8 == NULL` and `out_cap == 0`; sets `*out_len` to exact byte length (excluding any NUL) and returns `TRIPI_ABI_OK`.
  - **No silent truncation & NUL termination:** If `out_utf8 != NULL` and `out_cap < *out_len`, writes **0 bytes** and returns `TRIPI_ABI_ERR_BUFFER_TOO_SMALL` (`-2`) with `*out_len` set to required length. When `out_cap > *out_len`, writes `out_utf8[*out_len] = '\0'`; when `out_cap == *out_len`, writes exactly `*out_len` bytes without writing past `out_cap`.
- **`tripi_abi_engine_decode_piece(...)`:**
  - Returns the **raw unvalidated piece bytes** for a single `token_id` (reversing GPT-2 byte-to-unicode in BPE mode, `<0xXX>` hex byte tokens and `▁` underline in SPM modes, or direct raw bytes in byte-identity mode) without `U+FFFD` substitution or leading-space stripping, enabling streaming clients to reassemble partial multi-byte UTF-8 characters across token boundaries.
  - Uses the exact same invalid-ID, capacity-query, no-silent-truncation, and optional NUL-termination rules as `tripi_abi_engine_decode()`.

For the pure-Python `ctypes` binding built on this narrow ABI, see [`docs/PYTHON.md`](PYTHON.md).

---

## 5. ABI Evolution Policy

### Minor Bump (`1.x -> 1.(x+1)`, same `libtripi_engine.so.1`)

Permitted only when **100% backward-compatible** with all `1.0 .. 1.x` binaries:
- Increment `TRIPI_ENGINE_ABI_MINOR` in `csrc/tripi_engine_abi.h`.
- Export new entry points in a new inherited ELF version node (`TRIPI_ENGINE_1.(x+1) { global: ... } TRIPI_ENGINE_1.x;`) in `csrc/exports/libtripi_engine.map`.
- Extend `TriPiAbiGenOptions` (or introduce new versioned config/output option structs using the exact same `struct_size` + `abi_version` + `flags` + `*_default_sized` pattern) by either:
  - Assigning previously zero-checked `reserved[]` slots gated by a newly defined `TRIPI_ABI_GEN_OPT_FLAG_*` bit, or
  - Appending new fields after byte 64 with a new recognized milestone constant `TRIPI_ABI_GEN_OPTIONS_V1_<N>_SIZE`, while continuing to accept all earlier milestone sizes (`16`, `64`, ...) and supplying defaults for omitted tail fields.
- Never alter any frozen v1.0 struct size, field offset, padding, enum value, or existing entry-point signature/semantics.

### Major Bump (`1.x -> 2.0`, new `libtripi_engine.so.2`)

Required for any incompatible change: removing or renaming exported symbols, changing frozen struct layouts or calling conventions, or changing `TriPiStreamStats` / `TriPiAbi*` v1.0 semantics.

---

## 6. Verification Gates

### Host-Native Verification (x86_64 & AArch64 Cross-Check)

```bash
# External client, partial linkage, SONAME/RPATH, symbol versions, and unmodified v1.0 binary vs v1.3 DSO:
make test-abi-smoke

# Full LP64 layout assertions, guard bytes, tail padding, sized defaults, v1.1/v1.3 generate_ids_ex, and v1.2 tokenizer matrix (ASan+UBSan+LSan):
make test-abi-compat

# Pure-Python ctypes binding layout parity (host + AArch64), wheel build/install, v1.0/v1.2/v1.3 DSO negotiation, cancellation & exceptions:
make test-python-abi-unit

# Compile-time AArch64 layout & offset verification for Cortex-A720:
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc -c csrc/tripi_engine_abi.c -o /tmp/chk_abi.o
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc -c tests/host/test_abi_compat.c -o /tmp/chk_compat.o
```

### CIX P1 Hardware Verification (Live Model)

On a CIX P1 board with a built `libtripi_engine.so.1`, build a v1.0 client against [`tests/host/abi_v1_0_snapshot.h`](../tests/host/abi_v1_0_snapshot.h) (`-DTRIPI_ABI_V1_0_STANDALONE_CLIENT`) and the v1.3 client [`tests/test_abi_client.c`](../tests/test_abi_client.c), then run with `TRIPI_ABI_TEST_MODEL=/path/to/model.gguf` to compare `create`, `info`, `vocab_size`, `encode`, `decode`, `decode_piece`, `generate_ids`, `generate_ids_ex`, and `stats` end-to-end against the new DSO. See [`docs/PYTHON.md`](PYTHON.md) for the matching Python wheel parity command.
