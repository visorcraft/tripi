"""High-level thread-safe Python wrapper over TriPi's narrow C ABI."""
from __future__ import annotations

import ctypes
import os
import threading
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, List, Mapping, Optional, Sequence, Tuple, Union

from ._abi import (
    TRIPI_ABI_ERR_BUFFER_TOO_SMALL,
    TRIPI_ABI_ERR_INTERNAL,
    TRIPI_ABI_ERR_INVALID_ARG,
    TRIPI_ABI_ERR_INVALID_TOKEN_ID,
    TRIPI_ABI_ERR_NO_TOKENIZER,
    TRIPI_ABI_ERR_OVERFLOW,
    TRIPI_ABI_GEN_OPT_FLAG_NONE,
    TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE,
    TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE,
    TRIPI_ABI_OK,
    TRIPI_ABI_POLICY_AUTO,
    TRIPI_ABI_POLICY_OFF,
    TRIPI_ABI_POLICY_ON,
    TRIPI_ENGINE_ABI_V1_3,
    TriPiAbiEngineConfig,
    TriPiAbiEngineInfo,
    TriPiAbiGenOptions,
    TriPiAbiGenParams,
    TriPiAbiGenStats,
    TriPiAbiLogitBias,
    TriPiAbiLogprobCallback,
    TriPiAbiTokenCallback,
)
from ._library import (
    TriPiAbiError,
    TriPiClosedError,
    TriPiEngineError,
    TriPiLibrary,
    load_library,
)

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1

TokenCallback = Callable[[int, bytes], Optional[Union[int, bool]]]

_ERR_NAMES = {
    TRIPI_ABI_ERR_INVALID_ARG: "INVALID_ARG",
    TRIPI_ABI_ERR_BUFFER_TOO_SMALL: "BUFFER_TOO_SMALL",
    TRIPI_ABI_ERR_OVERFLOW: "OVERFLOW",
    TRIPI_ABI_ERR_NO_TOKENIZER: "NO_TOKENIZER",
    TRIPI_ABI_ERR_INVALID_TOKEN_ID: "INVALID_TOKEN_ID",
    TRIPI_ABI_ERR_INTERNAL: "INTERNAL",
}


class Policy(IntEnum):
    """Signed runtime policy matching `TRIPI_ABI_POLICY_*`."""

    AUTO = TRIPI_ABI_POLICY_AUTO
    OFF = TRIPI_ABI_POLICY_OFF
    ON = TRIPI_ABI_POLICY_ON


@dataclass(frozen=True)
class EngineConfig:
    """Configuration for creating a `TriPiEngine` via `tripi_abi_engine_create()`."""

    gguf_path: str
    npu_cache_dir: Optional[str] = None
    spv_dir: Optional[str] = None
    n_threads: int = 0
    tmax: int = 4096
    kv_type: int = -1
    kv_window: int = 0
    kv_sinks: int = 0
    gpu_head_frac: float = 0.0
    npu_policy: int = Policy.AUTO
    gpu_head_policy: int = Policy.OFF
    bounded_kv_policy: int = Policy.OFF
    log_plan: bool = False


@dataclass(frozen=True)
class GenParams:
    """Generation parameters mirroring `TriPiAbiGenParams`."""

    max_new: int = 128
    temperature: float = 0.0
    top_k: int = 40
    top_p: float = 0.95
    repeat_penalty: float = 1.0
    seed: int = 42
    mtp_policy: int = Policy.OFF
    pld_policy: int = Policy.OFF
    eagle3_policy: int = Policy.OFF
    drafter_policy: int = Policy.OFF
    stop_strings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class LogitBias:
    """ABI v1.3 additive logit bias for a single token ID (`TriPiAbiLogitBias`)."""

    token_id: int
    bias: float


@dataclass(frozen=True)
class LogprobAlt:
    """ABI v1.3 top-alternative token log-probability (`TriPiAbiLogprobAlt`)."""

    token_id: int
    logprob: float
    utf8_bytes: bytes


@dataclass(frozen=True)
class TokenLogprob:
    """ABI v1.3 per-token log-probability event (`TriPiAbiTokenLogprob`)."""

    token_id: int
    utf8_bytes: bytes
    logprob: float
    draw_prob: float
    top_alternatives: Tuple[LogprobAlt, ...] = ()


LogprobCallback = Callable[[TokenLogprob], Optional[Union[int, bool]]]


@dataclass(frozen=True)
class GenOptions:
    """Versioned ABI v1.1..v1.3 generation options mirroring `TriPiAbiGenOptions`."""

    flags: int = TRIPI_ABI_GEN_OPT_FLAG_NONE
    abi_version: Optional[int] = None
    min_p: float = 0.0
    typical_p: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    penalty_window: int = 0
    logit_biases: Union[Mapping[int, float], Sequence[Union[LogitBias, Tuple[int, float]]]] = ()
    logprobs: bool = False
    top_logprobs: int = 0
    logprob_callback: Optional[LogprobCallback] = None


@dataclass(frozen=True)
class EngineInfo:
    """Engine metadata snapshot returned by `tripi_abi_engine_info()`."""

    family: int
    arch: str
    nl: int
    H: int
    NH: int
    NKV: int
    HD: int
    NE: int
    TOPK: int
    FF: int
    vocab: int
    tmax: int
    kv_type: int
    kv_bytes: int
    has_npu: bool
    has_gpu_head: bool
    has_mtp: bool
    can_batch: bool
    load_s: float


@dataclass(frozen=True)
class GenStats:
    """Generation telemetry returned by `tripi_abi_engine_generate_ids(_ex)()`."""

    prompt_tokens: int
    generated_tokens: int
    prefill_s: float
    decode_s: float
    pp_tps: float
    decode_tps: float
    ttft_ms: float
    finish_reason: str


@dataclass(frozen=True)
class GenerateResult:
    """Generated token IDs paired with their native `GenStats` telemetry."""

    ids: List[int]
    stats: GenStats


def _check_int32(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    if val < _INT32_MIN or val > _INT32_MAX:
        raise OverflowError(f"{name}={val} is out of int32 range")
    return val


def _check_uint32(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    if val < 0 or val > _UINT32_MAX:
        raise OverflowError(f"{name}={val} is out of uint32 range")
    return val


def _check_uint64(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    if val < 0 or val > _UINT64_MAX:
        raise OverflowError(f"{name}={val} is out of uint64 range")
    return val


def _check_policy(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be a Policy/int, got {type(val).__name__}")
    iv = int(val)
    if iv not in (TRIPI_ABI_POLICY_AUTO, TRIPI_ABI_POLICY_OFF, TRIPI_ABI_POLICY_ON):
        raise ValueError(f"{name} must be -1 (AUTO), 0 (OFF), or 1 (ON), got {val!r}")
    return iv


def _encode_c_string(val: Union[str, os.PathLike[str]], name: str) -> bytes:
    raw = os.fsencode(os.fspath(val))
    if b"\x00" in raw:
        raise ValueError(f"{name} must not contain embedded NUL bytes")
    return raw


def _check_float(val: Union[int, float], name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a float, got {type(val).__name__}")
    return float(val)


def _pack_logit_biases(
    biases: Union[Mapping[int, float], Sequence[Union[LogitBias, Tuple[int, float]]]]
) -> Tuple[Optional[ctypes.Array], int]:
    if not biases:
        return None, 0
    if isinstance(biases, (str, bytes, bytearray, memoryview)):
        raise TypeError(
            f"logit_biases must be a mapping or sequence of LogitBias/(token_id, bias), "
            f"not {type(biases).__name__}"
        )
    items: List[Tuple[int, float]] = []
    if isinstance(biases, Mapping):
        for tid, bval in biases.items():
            items.append((_check_int32(tid, "logit_biases.token_id"), _check_float(bval, "logit_biases.bias")))
    else:
        for i, entry in enumerate(biases):
            if isinstance(entry, LogitBias):
                items.append(
                    (
                        _check_int32(entry.token_id, f"logit_biases[{i}].token_id"),
                        _check_float(entry.bias, f"logit_biases[{i}].bias"),
                    )
                )
            elif isinstance(entry, tuple) and len(entry) == 2:
                items.append(
                    (
                        _check_int32(entry[0], f"logit_biases[{i}][0]"),
                        _check_float(entry[1], f"logit_biases[{i}][1]"),
                    )
                )
            else:
                raise TypeError(
                    f"logit_biases[{i}] must be a LogitBias or (token_id, bias) tuple, "
                    f"got {type(entry).__name__}"
                )
    arr = (TriPiAbiLogitBias * len(items))()
    for i, (tid, bval) in enumerate(items):
        arr[i].token_id = tid
        arr[i].bias = bval
    return arr, len(items)


def _pack_int32_array(values: Sequence[int], name: str):
    if isinstance(values, (str, bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be a sequence of token IDs (int), not {type(values).__name__}")
    n = len(values)
    arr = (ctypes.c_int32 * n)()
    for i, v in enumerate(values):
        arr[i] = _check_int32(v, f"{name}[{i}]")
    return arr, n


def _raise_abi_error(op: str, rc: int) -> None:
    label = _ERR_NAMES.get(rc, "ERROR")
    raise TriPiEngineError(f"{op} failed: {label} (rc={rc})", code=rc)


def _stats_from_c(raw: TriPiAbiGenStats) -> GenStats:
    return GenStats(
        prompt_tokens=int(raw.prompt_tokens),
        generated_tokens=int(raw.generated_tokens),
        prefill_s=float(raw.prefill_s),
        decode_s=float(raw.decode_s),
        pp_tps=float(raw.pp_tps),
        decode_tps=float(raw.decode_tps),
        ttft_ms=float(raw.ttft_ms),
        finish_reason=raw.finish_reason.decode("utf-8", errors="replace"),
    )


class Engine:
    """Thread-safe Python wrapper owning a single `TriPiEngine *` handle.

    Every native call on an instance is serialized by a per-engine `threading.RLock`.
    Because the lock is re-entrant, a streaming token callback invoked during
    `generate_ids()` / `generate_ids_ex()` may safely call read-only helpers such
    as `decode_piece()` or `info()` on the same thread while concurrent calls from
    other threads remain strictly serialized.
    """

    def __init__(
        self,
        model_or_config: Union[str, os.PathLike[str], EngineConfig],
        *,
        lib: Optional[TriPiLibrary] = None,
        lib_dir: Optional[Union[str, os.PathLike[str]]] = None,
        npu_cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
        spv_dir: Optional[Union[str, os.PathLike[str]]] = None,
        n_threads: Optional[int] = None,
        tmax: Optional[int] = None,
        kv_type: Optional[int] = None,
        kv_window: Optional[int] = None,
        kv_sinks: Optional[int] = None,
        gpu_head_frac: Optional[float] = None,
        npu_policy: Optional[int] = None,
        gpu_head_policy: Optional[int] = None,
        bounded_kv_policy: Optional[int] = None,
        log_plan: Optional[bool] = None,
    ) -> None:
        # Initialize lock/handle attributes first so __del__ is always safe on partial failure.
        self._lock = threading.RLock()
        self._handle: Optional[int] = None
        self._lib: Optional[TriPiLibrary] = None

        if isinstance(model_or_config, EngineConfig):
            overrides = [
                k
                for k, v in (
                    ("npu_cache_dir", npu_cache_dir),
                    ("spv_dir", spv_dir),
                    ("n_threads", n_threads),
                    ("tmax", tmax),
                    ("kv_type", kv_type),
                    ("kv_window", kv_window),
                    ("kv_sinks", kv_sinks),
                    ("gpu_head_frac", gpu_head_frac),
                    ("npu_policy", npu_policy),
                    ("gpu_head_policy", gpu_head_policy),
                    ("bounded_kv_policy", bounded_kv_policy),
                    ("log_plan", log_plan),
                )
                if v is not None
            ]
            if overrides:
                raise TypeError(
                    f"Cannot combine EngineConfig with keyword overrides: {', '.join(overrides)}"
                )
            cfg = model_or_config
        else:
            cfg = EngineConfig(
                gguf_path=os.fspath(model_or_config),
                npu_cache_dir=os.fspath(npu_cache_dir) if npu_cache_dir is not None else None,
                spv_dir=os.fspath(spv_dir) if spv_dir is not None else None,
                n_threads=0 if n_threads is None else n_threads,
                tmax=4096 if tmax is None else tmax,
                kv_type=-1 if kv_type is None else kv_type,
                kv_window=0 if kv_window is None else kv_window,
                kv_sinks=0 if kv_sinks is None else kv_sinks,
                gpu_head_frac=0.0 if gpu_head_frac is None else gpu_head_frac,
                npu_policy=Policy.AUTO if npu_policy is None else npu_policy,
                gpu_head_policy=Policy.OFF if gpu_head_policy is None else gpu_head_policy,
                bounded_kv_policy=Policy.OFF if bounded_kv_policy is None else bounded_kv_policy,
                log_plan=False if log_plan is None else log_plan,
            )

        if not cfg.gguf_path:
            raise ValueError("gguf_path must be a non-empty path")

        resolved_lib = lib if lib is not None else load_library(lib_dir=lib_dir)
        self._lib = resolved_lib

        # Keep all encoded C strings strictly pinned alive for the duration of engine_create().
        gguf_b = _encode_c_string(cfg.gguf_path, "gguf_path")
        npu_b = _encode_c_string(cfg.npu_cache_dir, "npu_cache_dir") if cfg.npu_cache_dir else None
        spv_b = _encode_c_string(cfg.spv_dir, "spv_dir") if cfg.spv_dir else None

        c_cfg = TriPiAbiEngineConfig()
        if resolved_lib.has_abi_v1_1:
            rc = int(resolved_lib.tripi_abi_config_default_sized(ctypes.byref(c_cfg), ctypes.sizeof(c_cfg)))
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_config_default_sized", rc)
        else:
            resolved_lib.tripi_abi_config_default(ctypes.byref(c_cfg))

        c_cfg.gguf_path = gguf_b
        c_cfg.npu_cache_dir = npu_b
        c_cfg.spv_dir = spv_b
        c_cfg.n_threads = _check_int32(cfg.n_threads, "n_threads")
        c_cfg.tmax = _check_int32(cfg.tmax, "tmax")
        c_cfg.kv_type = _check_int32(cfg.kv_type, "kv_type")
        c_cfg.kv_window = _check_int32(cfg.kv_window, "kv_window")
        c_cfg.kv_sinks = _check_int32(cfg.kv_sinks, "kv_sinks")
        c_cfg.gpu_head_frac = float(cfg.gpu_head_frac)
        c_cfg.npu_policy = _check_policy(cfg.npu_policy, "npu_policy")
        c_cfg.gpu_head_policy = _check_policy(cfg.gpu_head_policy, "gpu_head_policy")
        c_cfg.bounded_kv_policy = _check_policy(cfg.bounded_kv_policy, "bounded_kv_policy")
        c_cfg.log_plan = 1 if cfg.log_plan else 0

        handle = resolved_lib.tripi_abi_engine_create(ctypes.byref(c_cfg))
        if not handle:
            raise TriPiEngineError(f"tripi_abi_engine_create failed for '{cfg.gguf_path}'")
        self._handle = int(handle)

    @property
    def library(self) -> TriPiLibrary:
        if self._lib is None:
            raise TriPiClosedError("Engine library is unavailable")
        return self._lib

    @property
    def closed(self) -> bool:
        return self._handle is None

    def close(self) -> None:
        """Destroy the underlying native engine handle (idempotent)."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            handle = self._handle
            lib = self._lib
            self._handle = None
            if handle and lib is not None:
                lib.tripi_abi_engine_destroy(ctypes.c_void_p(handle))

    def __enter__(self) -> "Engine":
        with self._lock:
            self._require_handle()
            return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_handle(self) -> Tuple[TriPiLibrary, ctypes.c_void_p]:
        if self._handle is None or self._lib is None:
            raise TriPiClosedError("Engine is closed")
        return self._lib, ctypes.c_void_p(self._handle)

    # ---- Introspection & lifecycle ----

    def last_error(self) -> int:
        with self._lock:
            lib, h = self._require_handle()
            return int(lib.tripi_abi_engine_last_error(h))

    def reset(self) -> None:
        with self._lock:
            lib, h = self._require_handle()
            lib.tripi_abi_engine_reset(h)

    def info(self) -> EngineInfo:
        with self._lock:
            lib, h = self._require_handle()
            raw = TriPiAbiEngineInfo()
            raw.struct_size = ctypes.sizeof(TriPiAbiEngineInfo)
            rc = int(lib.tripi_abi_engine_info(h, ctypes.byref(raw)))
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_engine_info", rc)
            return EngineInfo(
                family=int(raw.family),
                arch=raw.arch.decode("utf-8", errors="replace"),
                nl=int(raw.nl),
                H=int(raw.H),
                NH=int(raw.NH),
                NKV=int(raw.NKV),
                HD=int(raw.HD),
                NE=int(raw.NE),
                TOPK=int(raw.TOPK),
                FF=int(raw.FF),
                vocab=int(raw.vocab),
                tmax=int(raw.tmax),
                kv_type=int(raw.kv_type),
                kv_bytes=int(raw.kv_bytes),
                has_npu=bool(raw.has_npu),
                has_gpu_head=bool(raw.has_gpu_head),
                has_mtp=bool(raw.has_mtp),
                can_batch=bool(raw.can_batch),
                load_s=float(raw.load_s),
            )

    def resolved_config_json(self) -> str:
        with self._lock:
            lib, h = self._require_handle()
            need = int(lib.tripi_abi_engine_resolved_config_json(h, None, 0))
            if need == 0:
                return ""
            buf = (ctypes.c_char * (need + 1))()
            written = int(lib.tripi_abi_engine_resolved_config_json(h, ctypes.addressof(buf), need + 1))
            actual_len = min(written, need)
            return ctypes.string_at(ctypes.addressof(buf), actual_len).decode("utf-8", errors="replace")

    # ---- Tokenizer wrappers (ABI v1.2+) ----

    def vocab_size(self) -> int:
        with self._lock:
            lib, h = self._require_handle()
            lib.require_abi_v1_2("vocab_size")
            v = int(lib.tripi_abi_engine_vocab_size(h))
            if v < 0:
                raise TriPiEngineError(f"tripi_abi_engine_vocab_size failed (rc={v})", code=v)
            return v

    def encode(
        self,
        text: Union[str, bytes, bytearray, memoryview],
        *,
        add_bos: bool = False,
        parse_special: bool = False,
    ) -> List[int]:
        if isinstance(text, str):
            raw = text.encode("utf-8")
        elif isinstance(text, (bytes, bytearray, memoryview)):
            raw = bytes(text)
        else:
            raise TypeError(f"text must be str or bytes-like, got {type(text).__name__}")

        n_bytes = len(raw)
        # Pin exact byte buffer alive across both capacity query and encode call.
        text_buf = (ctypes.c_char * n_bytes).from_buffer_copy(raw) if n_bytes > 0 else None
        text_ptr = ctypes.addressof(text_buf) if text_buf is not None else None

        with self._lock:
            lib, h = self._require_handle()
            lib.require_abi_v1_2("encode")

            req_n = ctypes.c_int32(0)
            rc = int(
                lib.tripi_abi_engine_encode(
                    h, text_ptr, n_bytes, bool(add_bos), bool(parse_special), None, 0, ctypes.byref(req_n)
                )
            )
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_engine_encode", rc)
            count = int(req_n.value)
            if count == 0:
                return []

            out_arr = (ctypes.c_int32 * count)()
            written = ctypes.c_int32(0)
            rc = int(
                lib.tripi_abi_engine_encode(
                    h,
                    text_ptr,
                    n_bytes,
                    bool(add_bos),
                    bool(parse_special),
                    out_arr,
                    count,
                    ctypes.byref(written),
                )
            )
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_engine_encode", rc)
            return [int(out_arr[i]) for i in range(int(written.value))]

    def decode_bytes(self, ids: Sequence[int], *, skip_special: bool = True) -> bytes:
        id_arr, n_ids = _pack_int32_array(ids, "ids")
        id_ptr = id_arr if n_ids > 0 else None

        with self._lock:
            lib, h = self._require_handle()
            lib.require_abi_v1_2("decode")

            req_len = ctypes.c_size_t(0)
            rc = int(
                lib.tripi_abi_engine_decode(
                    h, id_ptr, n_ids, bool(skip_special), None, 0, ctypes.byref(req_len)
                )
            )
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_engine_decode", rc)
            need = int(req_len.value)
            if need == 0:
                return b""

            buf = (ctypes.c_char * (need + 1))()
            actual = ctypes.c_size_t(0)
            rc = int(
                lib.tripi_abi_engine_decode(
                    h,
                    id_ptr,
                    n_ids,
                    bool(skip_special),
                    ctypes.addressof(buf),
                    need + 1,
                    ctypes.byref(actual),
                )
            )
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_engine_decode", rc)
            return ctypes.string_at(ctypes.addressof(buf), int(actual.value))

    def decode(
        self,
        ids: Sequence[int],
        *,
        skip_special: bool = True,
        errors: str = "strict",
    ) -> str:
        return self.decode_bytes(ids, skip_special=skip_special).decode("utf-8", errors=errors)

    def decode_piece(self, token_id: int) -> bytes:
        """Return exact raw piece bytes for a single token ID (for streaming partial UTF-8 assembly)."""
        tid = _check_int32(token_id, "token_id")
        with self._lock:
            lib, h = self._require_handle()
            lib.require_abi_v1_2("decode_piece")

            req_len = ctypes.c_size_t(0)
            rc = int(lib.tripi_abi_engine_decode_piece(h, tid, None, 0, ctypes.byref(req_len)))
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_engine_decode_piece", rc)
            need = int(req_len.value)
            if need == 0:
                return b""

            buf = (ctypes.c_char * need)()
            actual = ctypes.c_size_t(0)
            rc = int(
                lib.tripi_abi_engine_decode_piece(
                    h, tid, ctypes.addressof(buf), need, ctypes.byref(actual)
                )
            )
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_engine_decode_piece", rc)
            return ctypes.string_at(ctypes.addressof(buf), int(actual.value))

    # ---- Low-level prefill & step ----

    def prefill(
        self,
        ids: Sequence[int],
        pos0: int = 0,
        *,
        do_head: bool = True,
        return_hidden: bool = False,
    ) -> Union[int, Tuple[int, List[float]]]:
        if len(ids) == 0:
            raise ValueError("ids must be non-empty")
        pos0_i = _check_int32(pos0, "pos0")
        if pos0_i < 0:
            raise ValueError(f"pos0 must be >= 0, got {pos0_i}")
        id_arr, n_ids = _pack_int32_array(ids, "ids")

        with self._lock:
            lib, h = self._require_handle()
            h_buf = None
            if return_hidden:
                hidden_dim = self.info().H
                if hidden_dim <= 0:
                    raise TriPiEngineError(f"Invalid engine hidden dim H={hidden_dim}")
                h_buf = (ctypes.c_float * hidden_dim)()
            out_tok = ctypes.c_int32(-1)
            rc = int(
                lib.tripi_abi_engine_prefill(
                    h, id_arr, n_ids, pos0_i, bool(do_head), h_buf, ctypes.byref(out_tok)
                )
            )
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_engine_prefill", rc)
            if return_hidden and h_buf is not None:
                return int(out_tok.value), [float(h_buf[i]) for i in range(len(h_buf))]
            return int(out_tok.value)

    def step(
        self,
        token_id: int,
        pos: int,
        *,
        return_hidden: bool = False,
    ) -> Union[int, Tuple[int, List[float]]]:
        tid = _check_int32(token_id, "token_id")
        pos_i = _check_int32(pos, "pos")
        if pos_i < 0:
            raise ValueError(f"pos must be >= 0, got {pos_i}")

        with self._lock:
            lib, h = self._require_handle()
            h_buf = None
            if return_hidden:
                hidden_dim = self.info().H
                if hidden_dim <= 0:
                    raise TriPiEngineError(f"Invalid engine hidden dim H={hidden_dim}")
                h_buf = (ctypes.c_float * hidden_dim)()
            out_tok = ctypes.c_int32(-1)
            rc = int(lib.tripi_abi_engine_step(h, tid, pos_i, h_buf, ctypes.byref(out_tok)))
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_engine_step", rc)
            if return_hidden and h_buf is not None:
                return int(out_tok.value), [float(h_buf[i]) for i in range(len(h_buf))]
            return int(out_tok.value)

    # ---- High-level generation ----

    def _build_gen_params(
        self, lib: TriPiLibrary, params: Optional[GenParams]
    ) -> Tuple[Optional[TriPiAbiGenParams], List[bytes], Optional[ctypes.Array]]:
        if params is None:
            return None, [], None

        c_params = TriPiAbiGenParams()
        if lib.has_abi_v1_1:
            rc = int(lib.tripi_abi_gen_params_default_sized(ctypes.byref(c_params), ctypes.sizeof(c_params)))
            if rc != TRIPI_ABI_OK:
                _raise_abi_error("tripi_abi_gen_params_default_sized", rc)
        else:
            lib.tripi_abi_gen_params_default(ctypes.byref(c_params))

        c_params.max_new = _check_int32(params.max_new, "max_new")
        c_params.temperature = float(params.temperature)
        c_params.top_k = _check_int32(params.top_k, "top_k")
        c_params.top_p = float(params.top_p)
        c_params.repeat_penalty = float(params.repeat_penalty)
        c_params.seed = _check_uint64(params.seed, "seed")
        c_params.mtp_policy = _check_policy(params.mtp_policy, "mtp_policy")
        c_params.pld_policy = _check_policy(params.pld_policy, "pld_policy")
        c_params.eagle3_policy = _check_policy(params.eagle3_policy, "eagle3_policy")
        c_params.drafter_policy = _check_policy(params.drafter_policy, "drafter_policy")

        pinned_stop_bytes: List[bytes] = []
        stop_arr = None
        if params.stop_strings:
            if isinstance(params.stop_strings, (str, bytes, bytearray)):
                raise TypeError("stop_strings must be a sequence of strings, not a bare str/bytes")
            pinned_stop_bytes = [
                _encode_c_string(s, f"stop_strings[{i}]")
                for i, s in enumerate(params.stop_strings)
            ]
            stop_arr = (ctypes.c_char_p * len(pinned_stop_bytes))(*pinned_stop_bytes)
            c_params.stop_strings = ctypes.cast(stop_arr, ctypes.POINTER(ctypes.c_char_p))
            c_params.n_stop_strings = len(pinned_stop_bytes)
        else:
            c_params.stop_strings = None
            c_params.n_stop_strings = 0

        return c_params, pinned_stop_bytes, stop_arr

    def _run_generate(
        self,
        *,
        use_ex: bool,
        prompt_ids: Sequence[int],
        params: Optional[GenParams],
        options: Optional[GenOptions],
        callback: Optional[TokenCallback],
        logprob_callback: Optional[LogprobCallback] = None,
    ) -> GenerateResult:
        if len(prompt_ids) == 0:
            raise ValueError("prompt_ids must be non-empty")
        prompt_arr, n_prompt = _pack_int32_array(prompt_ids, "prompt_ids")

        if options is not None and options.logprob_callback is not None and logprob_callback is not None:
            raise ValueError("Cannot specify both options.logprob_callback and logprob_callback argument")
        effective_lp_cb: Optional[LogprobCallback] = (
            logprob_callback
            if logprob_callback is not None
            else (options.logprob_callback if options is not None else None)
        )
        if use_ex and effective_lp_cb is not None and options is None:
            options = GenOptions(logprobs=True, logprob_callback=effective_lp_cb)

        callback_exc: List[Optional[BaseException]] = [None]
        if callback is not None:
            def _trampoline(
                token_id: int,
                piece_ptr: Optional[int],
                piece_len: int,
                _user: Optional[int],
            ) -> int:
                if callback_exc[0] is not None:
                    return 1
                try:
                    piece = (
                        ctypes.string_at(piece_ptr, piece_len)
                        if (piece_ptr and piece_len > 0)
                        else b""
                    )
                    res = callback(int(token_id), piece)
                    if res is None or res is False or res == 0:
                        return 0
                    if isinstance(res, bool):
                        return 1
                    return 1 if int(res) != 0 else 0
                except BaseException as exc:
                    callback_exc[0] = exc
                    return 1

            c_cb = TriPiAbiTokenCallback(_trampoline)
        else:
            c_cb = TriPiAbiTokenCallback(0)

        # Keep logprob callback trampoline strictly alive across the entire native call.
        if use_ex and effective_lp_cb is not None:
            def _lp_trampoline(entry_ptr, _user: Optional[int]) -> int:
                if callback_exc[0] is not None:
                    return 1
                if not entry_ptr:
                    return 0
                try:
                    ent = entry_ptr.contents
                    tok_bytes = (
                        ctypes.string_at(ent.utf8_bytes, ent.utf8_len)
                        if (ent.utf8_bytes and ent.utf8_len > 0)
                        else b""
                    )
                    n_alt = int(ent.n_top_alternatives)
                    alts: List[LogprobAlt] = []
                    if n_alt > 0 and ent.top_alternatives:
                        for i in range(n_alt):
                            alt = ent.top_alternatives[i]
                            alt_bytes = (
                                ctypes.string_at(alt.utf8_bytes, alt.utf8_len)
                                if (alt.utf8_bytes and alt.utf8_len > 0)
                                else b""
                            )
                            alts.append(
                                LogprobAlt(
                                    token_id=int(alt.token_id),
                                    logprob=float(alt.logprob),
                                    utf8_bytes=alt_bytes,
                                )
                            )
                    event = TokenLogprob(
                        token_id=int(ent.token_id),
                        utf8_bytes=tok_bytes,
                        logprob=float(ent.logprob),
                        draw_prob=float(ent.draw_prob),
                        top_alternatives=tuple(alts),
                    )
                    res = effective_lp_cb(event)
                    if res is None or res is False or res == 0:
                        return 0
                    if isinstance(res, bool):
                        return 1
                    return 1 if int(res) != 0 else 0
                except BaseException as exc:
                    callback_exc[0] = exc
                    return 1

            _pinned_lp_cb = TriPiAbiLogprobCallback(_lp_trampoline)
        else:
            _pinned_lp_cb = TriPiAbiLogprobCallback(0)

        with self._lock:
            lib, h = self._require_handle()
            if use_ex:
                lib.require_abi_v1_1("generate_ids_ex")

            c_params, _pinned_stop_bytes, _pinned_stop_arr = self._build_gen_params(lib, params)
            c_params_ptr = ctypes.byref(c_params) if c_params is not None else None

            c_opts = None
            c_opts_ptr = None
            _pinned_bias_arr = None
            if use_ex and options is not None:
                uses_v1_3 = (
                    options.min_p != 0.0
                    or options.typical_p not in (0.0, 1.0)
                    or options.presence_penalty != 0.0
                    or options.frequency_penalty != 0.0
                    or options.penalty_window != 0
                    or bool(options.logit_biases)
                    or bool(options.logprobs)
                    or options.top_logprobs != 0
                    or effective_lp_cb is not None
                )
                if uses_v1_3:
                    lib.require_abi_v1_3("generate_ids_ex (ABI v1.3 options)")

                c_opts = TriPiAbiGenOptions()
                if options.abi_version is not None:
                    req_ver = _check_uint32(options.abi_version, "options.abi_version")
                    if req_ver < TRIPI_ENGINE_ABI_V1_3:
                        if uses_v1_3:
                            raise ValueError(
                                "ABI v1.3 sampler/logprob options require abi_version >= TRIPI_ENGINE_ABI_V1_3"
                            )
                        target_cap = TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE
                    else:
                        target_cap = TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE
                else:
                    target_cap = (
                        TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE
                        if lib.has_abi_v1_3
                        else TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE
                    )

                rc_opt = int(
                    lib.tripi_abi_gen_options_default_sized(ctypes.byref(c_opts), target_cap)
                )
                if rc_opt != TRIPI_ABI_OK:
                    _raise_abi_error("tripi_abi_gen_options_default_sized", rc_opt)
                c_opts.flags = _check_uint64(options.flags, "options.flags")
                if options.abi_version is not None:
                    c_opts.abi_version = _check_uint32(options.abi_version, "options.abi_version")

                if target_cap >= TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE:
                    c_opts.min_p = _check_float(options.min_p, "options.min_p")
                    c_opts.typical_p = _check_float(options.typical_p, "options.typical_p")
                    c_opts.presence_penalty = _check_float(
                        options.presence_penalty, "options.presence_penalty"
                    )
                    c_opts.frequency_penalty = _check_float(
                        options.frequency_penalty, "options.frequency_penalty"
                    )
                    c_opts.penalty_window = _check_int32(
                        options.penalty_window, "options.penalty_window"
                    )
                    c_opts.top_logprobs = _check_int32(options.top_logprobs, "options.top_logprobs")
                    if isinstance(options.logprobs, bool):
                        c_opts.logprobs = 1 if options.logprobs else 0
                    else:
                        c_opts.logprobs = _check_uint32(options.logprobs, "options.logprobs")
                    _pinned_bias_arr, n_biases = _pack_logit_biases(options.logit_biases)
                    c_opts.n_logit_biases = n_biases
                    c_opts.logit_biases = (
                        ctypes.cast(_pinned_bias_arr, ctypes.POINTER(TriPiAbiLogitBias))
                        if _pinned_bias_arr is not None
                        else None
                    )
                    c_opts.logprob_cb = _pinned_lp_cb
                    c_opts.logprob_user = None
                    c_opts.reserved_v1_3 = 0

                c_opts_ptr = ctypes.byref(c_opts)

            out_ids_ptr = ctypes.c_void_p(0)
            out_n = ctypes.c_int(0)
            c_stats = TriPiAbiGenStats()
            c_stats.struct_size = ctypes.sizeof(TriPiAbiGenStats)

            result_ids: List[int] = []
            rc = TRIPI_ABI_ERR_INTERNAL
            try:
                if use_ex:
                    rc = int(
                        lib.tripi_abi_engine_generate_ids_ex(
                            h,
                            prompt_arr,
                            n_prompt,
                            c_params_ptr,
                            c_opts_ptr,
                            c_cb,
                            None,
                            ctypes.byref(out_ids_ptr),
                            ctypes.byref(out_n),
                            ctypes.byref(c_stats),
                        )
                    )
                else:
                    rc = int(
                        lib.tripi_abi_engine_generate_ids(
                            h,
                            prompt_arr,
                            n_prompt,
                            c_params_ptr,
                            c_cb,
                            None,
                            ctypes.byref(out_ids_ptr),
                            ctypes.byref(out_n),
                            ctypes.byref(c_stats),
                        )
                    )

                raw_addr = out_ids_ptr.value
                if callback_exc[0] is None and rc == TRIPI_ABI_OK and raw_addr and out_n.value > 0:
                    count = int(out_n.value)
                    arr = (ctypes.c_int32 * count).from_address(raw_addr)
                    result_ids = [int(arr[i]) for i in range(count)]
            finally:
                # Always release exact native pointer before propagating any callback exception.
                raw_addr = out_ids_ptr.value
                if raw_addr:
                    lib.tripi_abi_free(ctypes.c_void_p(raw_addr))

            # Re-raise captured Python callback exception ONLY after native cleanup completed.
            if callback_exc[0] is not None:
                raise callback_exc[0]

            if rc != TRIPI_ABI_OK:
                op = "tripi_abi_engine_generate_ids_ex" if use_ex else "tripi_abi_engine_generate_ids"
                _raise_abi_error(op, rc)

            return GenerateResult(ids=result_ids, stats=_stats_from_c(c_stats))

    def generate_ids(
        self,
        prompt_ids: Sequence[int],
        params: Optional[GenParams] = None,
        *,
        callback: Optional[TokenCallback] = None,
    ) -> GenerateResult:
        return self._run_generate(
            use_ex=False,
            prompt_ids=prompt_ids,
            params=params,
            options=None,
            callback=callback,
        )

    def generate_ids_ex(
        self,
        prompt_ids: Sequence[int],
        params: Optional[GenParams] = None,
        options: Optional[GenOptions] = None,
        *,
        callback: Optional[TokenCallback] = None,
        logprob_callback: Optional[LogprobCallback] = None,
    ) -> GenerateResult:
        return self._run_generate(
            use_ex=True,
            prompt_ids=prompt_ids,
            params=params,
            options=options,
            callback=callback,
            logprob_callback=logprob_callback,
        )
