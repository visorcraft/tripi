"""Shared library discovery and ABI negotiation for `libtripi_engine.so.1`."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

from ._abi import (
    TRIPI_ENGINE_ABI_MAJOR,
    TRIPI_ENGINE_ABI_V1_0,
    TRIPI_ENGINE_ABI_V1_1,
    TRIPI_ENGINE_ABI_V1_2,
    TRIPI_ENGINE_ABI_V1_3,
    TriPiAbiEngineConfig,
    TriPiAbiEngineInfo,
    TriPiAbiGenOptions,
    TriPiAbiGenParams,
    TriPiAbiGenStats,
    TriPiAbiTokenCallback,
)

LIB_SONAME = "libtripi_engine.so.1"
LIB_FALLBACK_NAME = "libtripi_engine.so"


class TriPiError(RuntimeError):
    """Base exception for all TriPi Python binding errors."""


class TriPiLibraryNotFoundError(TriPiError):
    """Raised when `libtripi_engine.so.1` cannot be found or loaded."""


class TriPiAbiError(TriPiError):
    """Raised on ABI version mismatch or when calling a symbol unsupported by the loaded DSO."""


class TriPiClosedError(TriPiError):
    """Raised when an operation is attempted on a closed `Engine` instance."""


class TriPiEngineError(TriPiError):
    """Raised when a native `libtripi_engine` call returns a failure status."""

    def __init__(self, message: str, *, code: Optional[int] = None) -> None:
        super().__init__(message)
        self.code = code


def format_abi_version(packed: int) -> str:
    return f"{(packed >> 16) & 0xFFFF}.{packed & 0xFFFF} (0x{packed:08x})"


def _candidate_files_in_dir(directory: Path) -> List[Path]:
    return [directory / LIB_SONAME, directory / LIB_FALLBACK_NAME]


def discover_library_paths(
    lib_dir: Optional[Union[str, os.PathLike[str]]] = None,
) -> Tuple[List[Path], bool]:
    """Return ordered candidate file paths and whether system loader fallback is allowed.

    Discovery order:
      1. Explicit `lib_dir` argument (file path or directory). Disables implicit fallback.
      2. `TRIPI_LIB_DIR` environment variable (supports `os.pathsep`-separated dirs/files).
         Disables implicit fallback so explicit overrides fail deterministically.
      3. Package-relative library dirs (`<pkg>/lib`, `<pkg>`, `<pkg>/../lib`).
      4. Installed prefixes (`TRIPI_PREFIX/lib`, `<sys.prefix>/lib`, `/usr/local/lib`,
         standard Linux multiarch dirs).
      5. System dynamic loader (`ctypes.CDLL("libtripi_engine.so.1")`).
    """
    candidates: List[Path] = []
    seen = set()

    def _add(p: Path) -> None:
        key = str(p)
        if key not in seen:
            seen.add(key)
            candidates.append(p)

    if lib_dir is not None:
        p = Path(os.fspath(lib_dir))
        if p.is_file():
            _add(p)
        else:
            for c in _candidate_files_in_dir(p):
                _add(c)
        return candidates, False

    env_dir = os.environ.get("TRIPI_LIB_DIR", "").strip()
    if env_dir:
        for raw_entry in env_dir.split(os.pathsep):
            entry = raw_entry.strip()
            if not entry:
                continue
            p = Path(entry)
            if p.is_file():
                _add(p)
            else:
                for c in _candidate_files_in_dir(p):
                    _add(c)
        return candidates, False

    pkg_dir = Path(__file__).resolve().parent
    search_dirs: List[Path] = [
        pkg_dir / "lib",
        pkg_dir,
        pkg_dir.parent / "lib",
    ]

    tripi_prefix = os.environ.get("TRIPI_PREFIX", "").strip()
    if tripi_prefix:
        search_dirs.append(Path(tripi_prefix) / "lib")

    search_dirs.extend(
        [
            Path(sys.prefix) / "lib",
            Path("/usr/local/lib"),
            Path("/usr/lib/aarch64-linux-gnu"),
            Path("/usr/lib/x86_64-linux-gnu"),
            Path("/usr/lib"),
        ]
    )

    for d in search_dirs:
        for c in _candidate_files_in_dir(d):
            _add(c)

    return candidates, True


class TriPiLibrary:
    """Loaded and ABI-negotiated handle to `libtripi_engine.so.1`."""

    def __init__(
        self,
        cdll: ctypes.CDLL,
        path: str,
        *,
        min_abi_version: int = TRIPI_ENGINE_ABI_V1_0,
    ) -> None:
        self._cdll = cdll
        self.path = path

        # Step 1: Resolve ONLY the v1.0 bootstrap symbols before inspecting anything newer.
        try:
            check_abi = cdll.tripi_engine_check_abi
            abi_ver_fn = cdll.tripi_engine_abi_version
            ver_str_fn = cdll.tripi_engine_version_string
        except AttributeError as exc:
            raise TriPiAbiError(
                f"{path}: missing required TriPi ABI v1.0 negotiation symbols ({exc})"
            ) from exc

        check_abi.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        check_abi.restype = ctypes.c_int
        abi_ver_fn.argtypes = []
        abi_ver_fn.restype = ctypes.c_uint32
        ver_str_fn.argtypes = []
        ver_str_fn.restype = ctypes.c_char_p

        # Step 2: Negotiate ABI via tripi_engine_check_abi BEFORE looking up v1.1 or v1.2 symbols.
        actual = ctypes.c_uint32(0)
        rc_v10 = int(check_abi(TRIPI_ENGINE_ABI_V1_0, ctypes.byref(actual)))
        self.abi_version: int = int(actual.value) if actual.value else int(abi_ver_fn())
        self.abi_major: int = (self.abi_version >> 16) & 0xFFFF
        self.abi_minor: int = self.abi_version & 0xFFFF

        if rc_v10 != 0 or self.abi_major != TRIPI_ENGINE_ABI_MAJOR:
            raise TriPiAbiError(
                f"{path}: incompatible libtripi_engine ABI: expected major {TRIPI_ENGINE_ABI_MAJOR} "
                f"(>= {format_abi_version(TRIPI_ENGINE_ABI_V1_0)}), "
                f"found {format_abi_version(self.abi_version)}"
            )

        if min_abi_version != TRIPI_ENGINE_ABI_V1_0:
            actual_req = ctypes.c_uint32(0)
            if int(check_abi(min_abi_version, ctypes.byref(actual_req))) != 0:
                raise TriPiAbiError(
                    f"{path}: libtripi_engine ABI {format_abi_version(self.abi_version)} "
                    f"does not satisfy required minimum {format_abi_version(min_abi_version)}"
                )

        raw_ver = ver_str_fn()
        self.version_string: str = raw_ver.decode("utf-8", errors="replace") if raw_ver else ""

        self.tripi_engine_check_abi = check_abi
        self.tripi_engine_abi_version = abi_ver_fn
        self.tripi_engine_version_string = ver_str_fn

        # Step 3: Bind v1.0 symbols (guaranteed present when check_abi(v1.0) == 0).
        self._bind_v1_0()

        # Step 4: Negotiate v1.1 BEFORE looking up any v1.1 symbol.
        self.has_abi_v1_1: bool = int(check_abi(TRIPI_ENGINE_ABI_V1_1, None)) == 0
        self.tripi_abi_config_default_sized = None
        self.tripi_abi_gen_params_default_sized = None
        self.tripi_abi_gen_options_default_sized = None
        self.tripi_abi_engine_generate_ids_ex = None
        if self.has_abi_v1_1:
            self._bind_v1_1()

        # Step 5: Negotiate v1.2 BEFORE looking up any v1.2 tokenizer symbol.
        self.has_abi_v1_2: bool = int(check_abi(TRIPI_ENGINE_ABI_V1_2, None)) == 0
        self.tripi_abi_engine_vocab_size = None
        self.tripi_abi_engine_encode = None
        self.tripi_abi_engine_decode = None
        self.tripi_abi_engine_decode_piece = None
        if self.has_abi_v1_2:
            self._bind_v1_2()

        # Step 6: Negotiate v1.3 (128-byte TriPiAbiGenOptions sampler & logprob extensions;
        # no additional function exports beyond v1.2).
        self.has_abi_v1_3: bool = int(check_abi(TRIPI_ENGINE_ABI_V1_3, None)) == 0

    def _bind(self, name: str, argtypes: list, restype) -> object:
        try:
            fn = getattr(self._cdll, name)
        except AttributeError as exc:
            raise TriPiAbiError(
                f"{self.path}: DSO advertised ABI {format_abi_version(self.abi_version)} "
                f"but is missing symbol '{name}'"
            ) from exc
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def _bind_v1_0(self) -> None:
        self.tripi_abi_config_default = self._bind(
            "tripi_abi_config_default",
            [ctypes.POINTER(TriPiAbiEngineConfig)],
            None,
        )
        self.tripi_abi_gen_params_default = self._bind(
            "tripi_abi_gen_params_default",
            [ctypes.POINTER(TriPiAbiGenParams)],
            None,
        )
        self.tripi_abi_engine_create = self._bind(
            "tripi_abi_engine_create",
            [ctypes.POINTER(TriPiAbiEngineConfig)],
            ctypes.c_void_p,
        )
        self.tripi_abi_engine_destroy = self._bind(
            "tripi_abi_engine_destroy",
            [ctypes.c_void_p],
            None,
        )
        self.tripi_abi_engine_reset = self._bind(
            "tripi_abi_engine_reset",
            [ctypes.c_void_p],
            None,
        )
        self.tripi_abi_engine_last_error = self._bind(
            "tripi_abi_engine_last_error",
            [ctypes.c_void_p],
            ctypes.c_int,
        )
        self.tripi_abi_engine_info = self._bind(
            "tripi_abi_engine_info",
            [ctypes.c_void_p, ctypes.POINTER(TriPiAbiEngineInfo)],
            ctypes.c_int,
        )
        self.tripi_abi_engine_resolved_config_json = self._bind(
            "tripi_abi_engine_resolved_config_json",
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
            ctypes.c_size_t,
        )
        self.tripi_abi_registry_count = self._bind(
            "tripi_abi_registry_count",
            [],
            ctypes.c_size_t,
        )
        self.tripi_abi_registry_name = self._bind(
            "tripi_abi_registry_name",
            [ctypes.c_size_t],
            ctypes.c_char_p,
        )
        self.tripi_abi_engine_prefill = self._bind(
            "tripi_abi_engine_prefill",
            [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
            ],
            ctypes.c_int,
        )
        self.tripi_abi_engine_step = self._bind(
            "tripi_abi_engine_step",
            [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
            ],
            ctypes.c_int,
        )
        self.tripi_abi_engine_generate_ids = self._bind(
            "tripi_abi_engine_generate_ids",
            [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(TriPiAbiGenParams),
                TriPiAbiTokenCallback,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(TriPiAbiGenStats),
            ],
            ctypes.c_int,
        )
        self.tripi_abi_free = self._bind(
            "tripi_abi_free",
            [ctypes.c_void_p],
            None,
        )

    def _bind_v1_1(self) -> None:
        self.tripi_abi_config_default_sized = self._bind(
            "tripi_abi_config_default_sized",
            [ctypes.POINTER(TriPiAbiEngineConfig), ctypes.c_size_t],
            ctypes.c_int,
        )
        self.tripi_abi_gen_params_default_sized = self._bind(
            "tripi_abi_gen_params_default_sized",
            [ctypes.POINTER(TriPiAbiGenParams), ctypes.c_size_t],
            ctypes.c_int,
        )
        self.tripi_abi_gen_options_default_sized = self._bind(
            "tripi_abi_gen_options_default_sized",
            [ctypes.POINTER(TriPiAbiGenOptions), ctypes.c_size_t],
            ctypes.c_int,
        )
        self.tripi_abi_engine_generate_ids_ex = self._bind(
            "tripi_abi_engine_generate_ids_ex",
            [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(TriPiAbiGenParams),
                ctypes.POINTER(TriPiAbiGenOptions),
                TriPiAbiTokenCallback,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(TriPiAbiGenStats),
            ],
            ctypes.c_int,
        )

    def _bind_v1_2(self) -> None:
        self.tripi_abi_engine_vocab_size = self._bind(
            "tripi_abi_engine_vocab_size",
            [ctypes.c_void_p],
            ctypes.c_int32,
        )
        self.tripi_abi_engine_encode = self._bind(
            "tripi_abi_engine_encode",
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_bool,
                ctypes.c_bool,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
            ],
            ctypes.c_int,
        )
        self.tripi_abi_engine_decode = self._bind(
            "tripi_abi_engine_decode",
            [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.c_bool,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ],
            ctypes.c_int,
        )
        self.tripi_abi_engine_decode_piece = self._bind(
            "tripi_abi_engine_decode_piece",
            [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ],
            ctypes.c_int,
        )

    def require_abi_v1_1(self, operation: str) -> None:
        if not self.has_abi_v1_1:
            raise TriPiAbiError(
                f"{operation}() requires libtripi_engine ABI >= {format_abi_version(TRIPI_ENGINE_ABI_V1_1)}, "
                f"but loaded {self.path} provides ABI {format_abi_version(self.abi_version)}"
            )

    def require_abi_v1_2(self, operation: str) -> None:
        if not self.has_abi_v1_2:
            raise TriPiAbiError(
                f"{operation}() requires libtripi_engine ABI >= {format_abi_version(TRIPI_ENGINE_ABI_V1_2)}, "
                f"but loaded {self.path} provides ABI {format_abi_version(self.abi_version)}"
            )

    def require_abi_v1_3(self, operation: str) -> None:
        if not self.has_abi_v1_3:
            raise TriPiAbiError(
                f"{operation}() requires libtripi_engine ABI >= {format_abi_version(TRIPI_ENGINE_ABI_V1_3)}, "
                f"but loaded {self.path} provides ABI {format_abi_version(self.abi_version)}"
            )

    def registry_names(self) -> List[str]:
        count = int(self.tripi_abi_registry_count())
        names: List[str] = []
        for idx in range(count):
            raw = self.tripi_abi_registry_name(idx)
            if raw:
                names.append(raw.decode("utf-8", errors="replace"))
        return names


def load_library(
    lib_dir: Optional[Union[str, os.PathLike[str]]] = None,
    *,
    min_abi_version: int = TRIPI_ENGINE_ABI_V1_0,
) -> TriPiLibrary:
    """Locate, load, and ABI-negotiate `libtripi_engine.so.1`."""
    candidates, allow_system = discover_library_paths(lib_dir=lib_dir)
    tried: List[str] = []
    load_errors: List[str] = []

    for candidate in candidates:
        tried.append(str(candidate))
        if not candidate.is_file():
            continue
        try:
            cdll = ctypes.CDLL(str(candidate))
        except OSError as exc:
            load_errors.append(f"{candidate}: {exc}")
            continue
        return TriPiLibrary(cdll, str(candidate), min_abi_version=min_abi_version)

    if allow_system:
        tried.append(f"system:{LIB_SONAME}")
        try:
            cdll = ctypes.CDLL(LIB_SONAME)
            return TriPiLibrary(cdll, LIB_SONAME, min_abi_version=min_abi_version)
        except OSError as exc:
            load_errors.append(f"{LIB_SONAME}: {exc}")

    detail = f" Load errors: {'; '.join(load_errors)}" if load_errors else ""
    raise TriPiLibraryNotFoundError(
        f"Could not locate loadable {LIB_SONAME}. Searched: {', '.join(tried)}.{detail} "
        "Pass lib_dir=... or set TRIPI_LIB_DIR to the directory containing libtripi_engine.so.1."
    )
