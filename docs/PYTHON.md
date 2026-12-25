# TriPi Python Binding (`docs/PYTHON.md`)

[TriPi Documentation](../README.md) · [Docs Index](README.md) · [C ABI Contract](C_ABI.md)

The optional `tripi` Python package under [`bindings/python/`](../bindings/python/) provides a thin, zero-dependency pure-Python `ctypes` binding over the narrow public C ABI exported by `libtripi_engine.so.1` ([`csrc/tripi_engine_abi.h`](../csrc/tripi_engine_abi.h)).

It is designed for Linux LP64 environments (**AArch64 / CIX P1 Sky1 / CD8180** and **x86_64** hosts) and adds no third-party runtime dependencies beyond Python 3.9+'s standard library.

---

## 1. Building & Installing the Wheel

### Build the Shared Library (on CIX P1)

First build and (optionally) install `libtripi_engine.so.1` and its sibling TriPi runtime shared libraries:

```bash
make -j8
sudo make install PREFIX=/usr/local   # or DESTDIR=/opt/tripi PREFIX=/usr/local
```

Because `libtripi_engine.so.1` is linked with `-Wl,-rpath,'$ORIGIN:$ORIGIN/../lib'`, loading `libtripi_engine.so.1` from a staged directory or `build/` automatically resolves sibling `libtripi_runtime_int.so.1`, `libtripi_v4.so.1`, and `libtripi_npu.so.1` in the same directory without setting `LD_LIBRARY_PATH`.

### Build & Install the Pure-Python Wheel

```bash
# Build via Makefile (uses zero-dependency stdlib bindings/python/build_wheel.py):
make wheel

# Or invoke the zero-dep wheel builder directly (works offline without pip/build):
python3 bindings/python/build_wheel.py --out-dir dist

# Or build via standard PEP 517 tooling:
python3 -m build --no-isolation --wheel bindings/python

# Install the wheel cleanly into your environment:
pip install --no-index --no-deps dist/tripi-*.whl
```

The package version in `bindings/python/pyproject.toml` and `tripi.__version__` is verified against the repository [`VERSION`](../VERSION) file during wheel builds.

---

## 2. Shared Library Discovery (`libtripi_engine.so.1`)

`tripi.load_library(lib_dir=None, *, min_abi_version=TRIPI_ENGINE_ABI_V1_0)` searches for `libtripi_engine.so.1` (falling back to `libtripi_engine.so` within an explicit directory) in the following strict precedence order:

1. **Explicit `lib_dir` argument** (`Engine(..., lib_dir="/path/to/lib")` or `load_library(lib_dir=...)`): accepts either a directory or a direct `.so` file path. Disables implicit fallback so explicit overrides fail deterministically.
2. **`TRIPI_LIB_DIR` environment variable** (supports `:`-separated directories or file paths): disables implicit fallback when set.
3. **Package-relative library paths:** `<pkg>/lib`, `<pkg>`, `<pkg>/../lib` (useful when bundling `libtripi_engine.so.1` beside an unpacked/relocatable environment).
4. **Installed prefixes:** `$TRIPI_PREFIX/lib` (when `TRIPI_PREFIX` is set), `<sys.prefix>/lib`, `/usr/local/lib`, `/usr/lib/aarch64-linux-gnu`, `/usr/lib/x86_64-linux-gnu`, `/usr/lib`.
5. **System dynamic loader:** `ctypes.CDLL("libtripi_engine.so.1")`.

If no loadable DSO is found, `TriPiLibraryNotFoundError` is raised listing all candidate locations searched.

---

## 3. ABI Negotiation & Backward Compatibility

Before looking up any ABI v1.1 or v1.2 symbol, `TriPiLibrary` resolves only the frozen v1.0 bootstrap functions (`tripi_engine_check_abi`, `tripi_engine_abi_version`, `tripi_engine_version_string`) and negotiates compatibility via `tripi_engine_check_abi()`:

| Runtime DSO ABI | `load_library()` default | Available Operations | Unsupported Operations |
| :--- | :--- | :--- | :--- |
| **v1.0** (`0x00010000`) | Succeeds (`has_abi_v1_1=False`, `has_abi_v1_2=False`) | `Engine`, `info`, `resolved_config_json`, `reset`, `last_error`, `prefill`, `step`, `generate_ids` (uses v1.0 default initializers) | `generate_ids_ex`, `vocab_size`, `encode`, `decode`, `decode_piece` raise `TriPiAbiError` |
| **v1.1** (`0x00010001`) | Succeeds (`has_abi_v1_1=True`, `has_abi_v1_2=False`) | All v1.0 operations + `generate_ids_ex` (uses v1.1 `*_default_sized`) | `vocab_size`, `encode`, `decode`, `decode_piece` raise `TriPiAbiError` |
| **v1.2** (`0x00010002`) | Succeeds (`has_abi_v1_1=True`, `has_abi_v1_2=True`) | Full narrow ABI including v1.2 tokenizer wrappers | — |
| **Major != 1** (e.g. `v2.0`) | Raises `TriPiAbiError` | None | All |

Callers that require tokenizer support immediately at load time may pass `min_abi_version=tripi.TRIPI_ENGINE_ABI_V1_2` to `load_library()`.

---

## 4. Usage Examples

### Basic Tokenization & Generation

```python
from tripi import Engine, GenOptions, GenParams, Policy

with Engine(
    "/path/to/model.gguf",
    lib_dir="/usr/local/lib",
    tmax=2048,
    npu_policy=Policy.AUTO,
) as eng:
    info = eng.info()
    print(f"arch={info.arch} vocab={eng.vocab_size()} tmax={info.tmax}")

    prompt_ids = eng.encode("Hello TriPi", add_bos=True, parse_special=False)
    params = GenParams(
        max_new=64,
        temperature=0.0,
        seed=42,
        stop_strings=("<|im_end|>",),
    )
    res = eng.generate_ids_ex(prompt_ids, params, GenOptions())
    print(eng.decode(res.ids, skip_special=True))
    print(f"decode={res.stats.decode_tps:.2f} tok/s reason={res.stats.finish_reason}")
```

### Streaming Callback, Partial UTF-8 Assembly & Cancellation

`decode_piece(token_id)` returns the exact raw unvalidated piece `bytes` for a single token (without emitting U+FFFD for split multi-byte characters), making it safe to assemble streaming output across token boundaries with Python's incremental UTF-8 decoder:

```python
import codecs
from tripi import Engine, GenParams

with Engine("/path/to/model.gguf") as eng:
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    emitted = []

    def on_token(token_id: int, piece_bytes: bytes):
        # Callback receives exact raw piece bytes from libtripi_engine (or call eng.decode_piece(token_id))
        emitted.append(token_id)
        text = decoder.decode(piece_bytes, final=False)
        if text:
            print(text, end="", flush=True)
        # Return True or a non-zero int to cancel generation cleanly
        return len(emitted) >= 32

    prompt = eng.encode("Write a short haiku.", add_bos=True)
    res = eng.generate_ids(prompt, GenParams(max_new=128, seed=42), callback=on_token)
    tail = decoder.decode(b"", final=True)
    if tail:
        print(tail, end="", flush=True)
    print(f"\n[{res.stats.finish_reason}]")
```

---

## 5. Memory, Threading & Exception Semantics

- **Exact LP64 struct parity:** `TriPiAbiEngineConfig` (64 B), `TriPiAbiGenParams` (56 B, tail padding `[52..55]` preserved), `TriPiAbiEngineInfo` (144 B), `TriPiAbiGenStats` (88 B), and `TriPiAbiGenOptions` (64 B) mirror `csrc/tripi_engine_abi.h` field-for-field and are verified against both the host C compiler and AArch64 (`zig cc`) `_Static_assert` probes.
- **Buffer & callback pinning:** Encoded input strings, `stop_strings` arrays, prompt/token `int32_t` arrays, and `CFUNCTYPE` callback trampolines are strictly pinned alive in Python locals for the entire duration of every native call.
- **Native heap ownership (`tripi_abi_free`):** `generate_ids()` and `generate_ids_ex()` capture the exact raw `ctypes.c_void_p` address written to `out_ids_opt` and unconditionally release it via `tripi_abi_free()` inside a `finally:` block before returning or raising.
- **Callback exceptions:** Any `BaseException` raised inside a streaming token callback is captured inside the trampoline (never escaping across the C/FFI boundary), signals immediate cancellation (`return 1`) so native generation unwinds and cleans up, releases `out_ids_opt` via `tripi_abi_free()`, and only then re-raises the original Python exception with its traceback intact.
- **Per-engine serialization (`threading.RLock`):** Every `Engine` owns a re-entrant `threading.RLock`. Concurrent calls from multiple Python threads on the same `Engine` are strictly serialized, while a streaming callback on the owning thread may safely invoke read-only methods (such as `decode_piece()` or `info()`) without deadlocking.
- **Resource lifetime:** Prefer `with Engine(...) as eng:`. Calling `eng.close()` is idempotent; subsequent method calls raise `TriPiClosedError`. `__del__` also closes leaked handles defensively.

---

## 6. Verification & CIX P1 Board Parity

### Host-Native Portable Gate

```bash
# Runs C-vs-Python layout comparison (host + AArch64), builds wheel, installs outside
# source tree in /tmp, and runs bindings/python/tests/test_tripi_ctypes.py against
# v1.2, v1.0-only, v2.0, corrupt, and missing DSOs:
make test-python-abi-unit
```

### CIX P1 Hardware Parity Check (Real GGUF Model)

On a CIX P1 (Sky1 / CD8180) board with a built `libtripi_engine.so.1` and a local GGUF model, verify exact token-ID parity between the external C ABI client (`tests/test_abi_client.c`) and the installed Python wheel for identical prompt IDs and seeds:

```bash
# 1. Build C library and Python wheel
make -j8
make wheel

# 2. Run external C client smoke/parity against the real model
gcc -std=gnu11 -O2 -Wall -Wextra -I build -I csrc tests/test_abi_client.c \
    -L build -Wl,-rpath,'$ORIGIN' -ltripi_engine -o /tmp/test_abi_client
TRIPI_ABI_TEST_MODEL=/path/to/model.gguf /tmp/test_abi_client

# 3. Run Python wheel against the same libtripi_engine.so.1, prompt IDs, and seed
TRIPI_LIB_DIR="$(pwd)/build" python3 - <<'PYEOF'
from tripi import Engine, GenOptions, GenParams

with Engine("/path/to/model.gguf", tmax=256) as eng:
    ids = eng.encode("Hello TriPi", add_bos=False, parse_special=False)
    print("encoded:", ids, "decoded:", repr(eng.decode(ids, skip_special=True)))
    gp = GenParams(max_new=4, temperature=0.0, seed=42)
    r0 = eng.generate_ids([1, 2], gp)
    eng.reset()
    r1 = eng.generate_ids_ex([1, 2], gp, GenOptions())
    assert r0.ids == r1.ids, f"parity mismatch: {r0.ids} != {r1.ids}"
    print("board parity PASS:", r0.ids, r0.stats)
PYEOF
```

Advanced sampler and embedding controls will be exposed through future extended ABI wrappers only after their corresponding C ABI contracts stabilize.
