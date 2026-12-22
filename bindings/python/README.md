# TriPi Python Binding (`tripi`)

Thin, zero-dependency pure-Python `ctypes` binding for the narrow public C ABI
exposed by `libtripi_engine.so.1` (`csrc/tripi_engine_abi.h`, ABI v1.0 / v1.1 / v1.2).

## Quickstart

```python
from tripi import Engine, GenParams

with Engine("/path/to/model.gguf", tmax=2048) as eng:
    prompt_ids = eng.encode("Hello TriPi", add_bos=True)
    result = eng.generate_ids(
        prompt_ids,
        GenParams(max_new=32, temperature=0.0, seed=42),
    )
    print(eng.decode(result.ids, skip_special=True))
```

See `docs/PYTHON.md` and `docs/C_ABI.md` in the repository for installation,
shared library discovery, ABI negotiation, thread safety, and CIX P1 board
parity verification instructions.
