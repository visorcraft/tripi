"""Exact ctypes mirror of TriPi's narrow public C ABI (`csrc/tripi_engine_abi.h`).

Every struct field width, type, alignment, and pointer matches the frozen LP64
(x86_64 & AArch64 Linux) binary layout of `libtripi_engine.so.1`.
"""
from __future__ import annotations

import ctypes
from typing import Dict, Tuple

# ---- ABI version constants (packed as (MAJOR << 16) | MINOR) ----

TRIPI_ENGINE_ABI_MAJOR: int = 1
TRIPI_ENGINE_ABI_MINOR: int = 3


def tripi_engine_abi_make_version(major: int, minor: int) -> int:
    return ((int(major) & 0xFFFF) << 16) | (int(minor) & 0xFFFF)


TRIPI_ENGINE_ABI_V1_0: int = tripi_engine_abi_make_version(1, 0)
TRIPI_ENGINE_ABI_V1_1: int = tripi_engine_abi_make_version(1, 1)
TRIPI_ENGINE_ABI_V1_2: int = tripi_engine_abi_make_version(1, 2)
TRIPI_ENGINE_ABI_V1_3: int = tripi_engine_abi_make_version(1, 3)
TRIPI_ENGINE_ABI_VERSION: int = tripi_engine_abi_make_version(
    TRIPI_ENGINE_ABI_MAJOR, TRIPI_ENGINE_ABI_MINOR
)

# ---- Signed policy enum values ----

TRIPI_ABI_POLICY_AUTO: int = -1
TRIPI_ABI_POLICY_OFF: int = 0
TRIPI_ABI_POLICY_ON: int = 1

# ---- Narrow ABI v1.2+ status / error codes ----

TRIPI_ABI_OK: int = 0
TRIPI_ABI_ERR_INVALID_ARG: int = -1
TRIPI_ABI_ERR_BUFFER_TOO_SMALL: int = -2
TRIPI_ABI_ERR_OVERFLOW: int = -3
TRIPI_ABI_ERR_NO_TOKENIZER: int = -4
TRIPI_ABI_ERR_INVALID_TOKEN_ID: int = -5
TRIPI_ABI_ERR_INTERNAL: int = -6

# ---- TriPiAbiGenOptions milestones & flags (ABI v1.1+) ----

TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE: int = 16
TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE: int = 64
TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE: int = 128
TRIPI_ABI_GEN_OPT_FLAG_NONE: int = 0

# ---- Streaming token callback prototype ----
# typedef int (*TriPiAbiTokenCallback)(int32_t token_id, const char *utf8_piece,
#                                      size_t piece_len, void *user);
#
# Use c_void_p for utf8_piece so ctypes never assumes NUL termination or stops
# early at embedded NUL bytes; callers read exact piece_len bytes with string_at().
TriPiAbiTokenCallback = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
)


# ---- Frozen ABI v1.0 & v1.1 C structs ----


class TriPiAbiEngineConfig(ctypes.Structure):
    """LP64 frozen 64-byte config struct (align 8; pad [4..7] & tail [60..63])."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("gguf_path", ctypes.c_char_p),
        ("npu_cache_dir", ctypes.c_char_p),
        ("spv_dir", ctypes.c_char_p),
        ("n_threads", ctypes.c_int32),
        ("tmax", ctypes.c_int32),
        ("kv_type", ctypes.c_int32),
        ("kv_window", ctypes.c_int32),
        ("kv_sinks", ctypes.c_int32),
        ("gpu_head_frac", ctypes.c_float),
        ("npu_policy", ctypes.c_int8),
        ("gpu_head_policy", ctypes.c_int8),
        ("bounded_kv_policy", ctypes.c_int8),
        ("log_plan", ctypes.c_int8),
    ]


class TriPiAbiGenParams(ctypes.Structure):
    """LP64 frozen 56-byte gen-params struct (align 8; pad [36..39] & tail [52..55])."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("max_new", ctypes.c_int32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("mtp_policy", ctypes.c_int8),
        ("pld_policy", ctypes.c_int8),
        ("eagle3_policy", ctypes.c_int8),
        ("drafter_policy", ctypes.c_int8),
        ("stop_strings", ctypes.POINTER(ctypes.c_char_p)),
        ("n_stop_strings", ctypes.c_int32),
    ]


class TriPiAbiEngineInfo(ctypes.Structure):
    """LP64 frozen 144-byte engine-info struct (align 8)."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("family", ctypes.c_int32),
        ("arch", ctypes.c_char * 64),
        ("nl", ctypes.c_int32),
        ("H", ctypes.c_int32),
        ("NH", ctypes.c_int32),
        ("NKV", ctypes.c_int32),
        ("HD", ctypes.c_int32),
        ("NE", ctypes.c_int32),
        ("TOPK", ctypes.c_int32),
        ("FF", ctypes.c_int32),
        ("vocab", ctypes.c_int32),
        ("tmax", ctypes.c_int32),
        ("kv_type", ctypes.c_int32),
        ("kv_bytes", ctypes.c_uint64),
        ("has_npu", ctypes.c_bool),
        ("has_gpu_head", ctypes.c_bool),
        ("has_mtp", ctypes.c_bool),
        ("can_batch", ctypes.c_bool),
        ("load_s", ctypes.c_double),
    ]


class TriPiAbiGenStats(ctypes.Structure):
    """LP64 frozen 88-byte gen-stats struct (align 8)."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("prompt_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("prefill_s", ctypes.c_double),
        ("decode_s", ctypes.c_double),
        ("pp_tps", ctypes.c_double),
        ("decode_tps", ctypes.c_double),
        ("ttft_ms", ctypes.c_double),
        ("finish_reason", ctypes.c_char * 32),
    ]


class TriPiAbiLogitBias(ctypes.Structure):
    """ABI v1.3 8-byte logit bias entry (align 4, zero padding)."""

    _fields_ = [
        ("token_id", ctypes.c_int32),
        ("bias", ctypes.c_float),
    ]


class TriPiAbiLogprobAlt(ctypes.Structure):
    """ABI v1.3 LP64 24-byte top-alternative logprob entry (align 8, zero padding)."""

    _fields_ = [
        ("token_id", ctypes.c_int32),
        ("logprob", ctypes.c_float),
        ("utf8_bytes", ctypes.c_void_p),
        ("utf8_len", ctypes.c_size_t),
    ]


class TriPiAbiTokenLogprob(ctypes.Structure):
    """ABI v1.3 LP64 48-byte per-token logprob event (align 8, zero padding)."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("token_id", ctypes.c_int32),
        ("utf8_bytes", ctypes.c_void_p),
        ("utf8_len", ctypes.c_size_t),
        ("logprob", ctypes.c_float),
        ("draw_prob", ctypes.c_float),
        ("top_alternatives", ctypes.POINTER(TriPiAbiLogprobAlt)),
        ("n_top_alternatives", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


TriPiAbiLogprobCallback = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.POINTER(TriPiAbiTokenLogprob),
    ctypes.c_void_p,
)


class TriPiAbiGenOptions(ctypes.Structure):
    """ABI v1.3 versioned 128-byte request options struct (align 8, zero padding).

    Preserves the frozen 16-byte header and 64-byte v1.1/v1.2 prefix verbatim.
    """

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 6),
        ("min_p", ctypes.c_float),
        ("typical_p", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("penalty_window", ctypes.c_int32),
        ("top_logprobs", ctypes.c_int32),
        ("logprobs", ctypes.c_uint32),
        ("n_logit_biases", ctypes.c_uint32),
        ("logit_biases", ctypes.POINTER(TriPiAbiLogitBias)),
        ("logprob_cb", TriPiAbiLogprobCallback),
        ("logprob_user", ctypes.c_void_p),
        ("reserved_v1_3", ctypes.c_uint64),
    ]


ABI_STRUCTS = {
    "TriPiAbiEngineConfig": TriPiAbiEngineConfig,
    "TriPiAbiGenParams": TriPiAbiGenParams,
    "TriPiAbiEngineInfo": TriPiAbiEngineInfo,
    "TriPiAbiGenStats": TriPiAbiGenStats,
    "TriPiAbiLogitBias": TriPiAbiLogitBias,
    "TriPiAbiLogprobAlt": TriPiAbiLogprobAlt,
    "TriPiAbiTokenLogprob": TriPiAbiTokenLogprob,
    "TriPiAbiGenOptions": TriPiAbiGenOptions,
}

# Frozen LP64 (x86_64 & AArch64 Linux) size, alignment, and field (offset, size) contract
EXPECTED_LP64_LAYOUT: Dict[str, Tuple[int, int, Dict[str, Tuple[int, int]]]] = {
    "TriPiAbiEngineConfig": (
        64,
        8,
        {
            "struct_size": (0, 4),
            "gguf_path": (8, 8),
            "npu_cache_dir": (16, 8),
            "spv_dir": (24, 8),
            "n_threads": (32, 4),
            "tmax": (36, 4),
            "kv_type": (40, 4),
            "kv_window": (44, 4),
            "kv_sinks": (48, 4),
            "gpu_head_frac": (52, 4),
            "npu_policy": (56, 1),
            "gpu_head_policy": (57, 1),
            "bounded_kv_policy": (58, 1),
            "log_plan": (59, 1),
        },
    ),
    "TriPiAbiGenParams": (
        56,
        8,
        {
            "struct_size": (0, 4),
            "max_new": (4, 4),
            "temperature": (8, 4),
            "top_k": (12, 4),
            "top_p": (16, 4),
            "repeat_penalty": (20, 4),
            "seed": (24, 8),
            "mtp_policy": (32, 1),
            "pld_policy": (33, 1),
            "eagle3_policy": (34, 1),
            "drafter_policy": (35, 1),
            "stop_strings": (40, 8),
            "n_stop_strings": (48, 4),
        },
    ),
    "TriPiAbiEngineInfo": (
        144,
        8,
        {
            "struct_size": (0, 4),
            "family": (4, 4),
            "arch": (8, 64),
            "nl": (72, 4),
            "H": (76, 4),
            "NH": (80, 4),
            "NKV": (84, 4),
            "HD": (88, 4),
            "NE": (92, 4),
            "TOPK": (96, 4),
            "FF": (100, 4),
            "vocab": (104, 4),
            "tmax": (108, 4),
            "kv_type": (112, 4),
            "kv_bytes": (120, 8),
            "has_npu": (128, 1),
            "has_gpu_head": (129, 1),
            "has_mtp": (130, 1),
            "can_batch": (131, 1),
            "load_s": (136, 8),
        },
    ),
    "TriPiAbiGenStats": (
        88,
        8,
        {
            "struct_size": (0, 4),
            "prompt_tokens": (4, 4),
            "generated_tokens": (8, 4),
            "prefill_s": (16, 8),
            "decode_s": (24, 8),
            "pp_tps": (32, 8),
            "decode_tps": (40, 8),
            "ttft_ms": (48, 8),
            "finish_reason": (56, 32),
        },
    ),
    "TriPiAbiLogitBias": (
        8,
        4,
        {
            "token_id": (0, 4),
            "bias": (4, 4),
        },
    ),
    "TriPiAbiLogprobAlt": (
        24,
        8,
        {
            "token_id": (0, 4),
            "logprob": (4, 4),
            "utf8_bytes": (8, 8),
            "utf8_len": (16, 8),
        },
    ),
    "TriPiAbiTokenLogprob": (
        48,
        8,
        {
            "struct_size": (0, 4),
            "token_id": (4, 4),
            "utf8_bytes": (8, 8),
            "utf8_len": (16, 8),
            "logprob": (24, 4),
            "draw_prob": (28, 4),
            "top_alternatives": (32, 8),
            "n_top_alternatives": (40, 4),
            "reserved": (44, 4),
        },
    ),
    "TriPiAbiGenOptions": (
        128,
        8,
        {
            "struct_size": (0, 4),
            "abi_version": (4, 4),
            "flags": (8, 8),
            "reserved": (16, 48),
            "min_p": (64, 4),
            "typical_p": (68, 4),
            "presence_penalty": (72, 4),
            "frequency_penalty": (76, 4),
            "penalty_window": (80, 4),
            "top_logprobs": (84, 4),
            "logprobs": (88, 4),
            "n_logit_biases": (92, 4),
            "logit_biases": (96, 8),
            "logprob_cb": (104, 8),
            "logprob_user": (112, 8),
            "reserved_v1_3": (120, 8),
        },
    ),
}


def inspect_ctypes_layout() -> Dict[str, Dict[str, object]]:
    """Return actual ctypes sizeof, alignment, and per-field (offset, size) for all ABI structs."""
    result: Dict[str, Dict[str, object]] = {}
    for name, cls in ABI_STRUCTS.items():
        fields: Dict[str, Tuple[int, int]] = {}
        for fname, _ftype in cls._fields_:
            desc = getattr(cls, fname)
            fields[fname] = (int(desc.offset), int(desc.size))
        result[name] = {
            "size": int(ctypes.sizeof(cls)),
            "align": int(ctypes.alignment(cls)),
            "fields": fields,
        }
    return result


def verify_lp64_layout() -> None:
    """Assert that every ctypes ABI struct matches the frozen LP64 size, alignment, and field layout."""
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return
    actual = inspect_ctypes_layout()
    for name, (exp_size, exp_align, exp_fields) in EXPECTED_LP64_LAYOUT.items():
        got = actual[name]
        if got["size"] != exp_size:
            raise AssertionError(f"{name}: sizeof={got['size']} != expected {exp_size}")
        if got["align"] != exp_align:
            raise AssertionError(f"{name}: alignof={got['align']} != expected {exp_align}")
        if got["fields"] != exp_fields:
            raise AssertionError(f"{name}: field layout mismatch: {got['fields']} != {exp_fields}")


verify_lp64_layout()
