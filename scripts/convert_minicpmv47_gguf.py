#!/usr/bin/env python3
"""
Convert HuggingFace openbmb/MiniCPM-V-4.7-1B safetensors into TriPi / llama.cpp-compatible
GGUF model and mmproj files with zero external runtime dependencies beyond NumPy.

Outputs:
  - mmproj GGUF (clip.projector_type = "minicpmv4_7", 16x or 4x downsample):
      * BF16 (exact reference precision, matches FlagOS BF16 ViT)
      * Q8_0 (2D linear projections with K%32==0 in Q8_0; patch/pos/1D/ffn_down in BF16/F32)
  - LLM GGUF (general.architecture = "qwen35", 24L 3:1 GDN + Full-Attn hybrid):
      * BF16 / F16
      * Q8_0 (lossless 8-bit LLM, matches FlagOS W8 precision class)
      * Q4_K_M (Q4_K core projections + Q6_K embeddings/head/V/down + F32 norms/SSM scalars)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

# GGUF general.file_type values
FTYPE_ALL_F32 = 0
FTYPE_MOSTLY_F16 = 1
FTYPE_MOSTLY_Q8_0 = 7
FTYPE_MOSTLY_Q4_K_M = 15
FTYPE_MOSTLY_BF16 = 32


def assert_finite(arr: np.ndarray, label: str = "tensor") -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values (NaN/Inf) encountered in {label}")


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    assert_finite(f32, "bf16 weight")
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even matching IEEE 754 / PyTorch bfloat16
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any((bf16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError("BF16 rounding overflowed finite FP32 values to Inf/NaN")
    return bf16.tobytes()


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """GGML Q8_0 (34 B / 32 elements): fp16 d + int8 qs[32]."""
    f = np.ascontiguousarray(arr, dtype=np.float32)
    assert_finite(f, "q8_0 input")
    assert f.shape[-1] % 32 == 0, f"Q8_0 requires inner dim % 32 == 0, got {f.shape}"
    blocks = f.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        d_f16 = d.astype(np.float16)
    assert_finite(d_f16, "q8_0 fp16 scale")
    d_eff = d_f16.astype(np.float32)
    inv_d = np.divide(1.0, d_eff, out=np.zeros_like(d_eff), where=d_eff > 0.0)
    qs = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)

    nb = blocks.shape[0]
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(nb, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q4_k(arr: np.ndarray) -> bytes:
    """GGML Q4_K (144 B / 256 elements): 8 sub-blocks of 32 with 6-bit scale/min."""
    f = np.ascontiguousarray(arr, dtype=np.float32)
    assert_finite(f, "q4_k input")
    assert f.shape[-1] % 256 == 0, f"Q4_K requires inner dim % 256 == 0, got {f.shape}"
    sb = f.reshape(-1, 8, 32)  # [nb, 8, 32]
    nb = sb.shape[0]

    # Per-subblock [min_v, max_v] with min_v <= 0 so m = -min_v >= 0
    smin = np.minimum(np.min(sb, axis=2), 0.0)  # [nb, 8] <= 0
    smax = np.max(sb, axis=2)                   # [nb, 8]
    scales = (smax - smin) / 15.0               # [nb, 8] >= 0
    mins = -smin                                # [nb, 8] >= 0

    max_sc = np.max(scales, axis=1)             # [nb]
    max_mn = np.max(mins, axis=1)               # [nb]

    with np.errstate(over="ignore", invalid="ignore"):
        d_f16 = (max_sc / 63.0).astype(np.float16)
        dmin_f16 = (max_mn / 63.0).astype(np.float16)
    assert_finite(d_f16, "q4_k fp16 scale")
    assert_finite(dmin_f16, "q4_k fp16 dmin")
    d = d_f16.astype(np.float32)
    dmin = dmin_f16.astype(np.float32)

    inv_d = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0.0)
    inv_dm = np.divide(1.0, dmin, out=np.zeros_like(dmin), where=dmin > 0.0)

    sc_q = np.clip(np.rint(scales * inv_d[:, None]), 0, 63).astype(np.uint8)    # [nb, 8]
    mn_q = np.clip(np.rint(mins * inv_dm[:, None]), 0, 63).astype(np.uint8)     # [nb, 8]

    eff_sc = d[:, None] * sc_q.astype(np.float32)       # [nb, 8]
    eff_mn = dmin[:, None] * mn_q.astype(np.float32)    # [nb, 8]
    inv_eff_sc = np.divide(1.0, eff_sc, out=np.zeros_like(eff_sc), where=eff_sc > 0.0)

    # q = round((x + eff_mn) / eff_sc) in [0..15]
    q = np.clip(np.rint((sb + eff_mn[:, :, None]) * inv_eff_sc[:, :, None]), 0, 15).astype(np.uint8)

    out = np.empty((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = dmin_f16.view(np.uint8).reshape(nb, 2)

    # Pack 6-bit scales/mins into 12 bytes matching tripi_q4k_unpack_sc()
    out[:, 4:8] = (sc_q[:, 0:4] & 63) | ((sc_q[:, 4:8] >> 4) << 6)
    out[:, 8:12] = (mn_q[:, 0:4] & 63) | ((mn_q[:, 4:8] >> 4) << 6)
    out[:, 12:16] = (sc_q[:, 4:8] & 0x0F) | ((mn_q[:, 4:8] & 0x0F) << 4)

    # Pack 4 groups of 32 bytes: low nibble = subblock 2g, high nibble = subblock 2g+1
    q_pairs = q.reshape(nb, 4, 2, 32)
    packed_qs = (q_pairs[:, :, 0, :] & 0x0F) | ((q_pairs[:, :, 1, :] & 0x0F) << 4)
    out[:, 16:144] = packed_qs.reshape(nb, 128)
    return out.tobytes()


def quantize_q6_k(arr: np.ndarray) -> bytes:
    """GGML Q6_K (210 B / 256 elements): 16 sub-blocks of 16, 6-bit signed centered at 32."""
    f = np.ascontiguousarray(arr, dtype=np.float32)
    assert_finite(f, "q6_k input")
    assert f.shape[-1] % 256 == 0, f"Q6_K requires inner dim % 256 == 0, got {f.shape}"
    sb = f.reshape(-1, 16, 16)  # [nb, 16, 16]
    nb = sb.shape[0]

    # Signed max per sub-block (symmetric around 0 with [-32..31], scale by amax/31)
    amax = np.max(np.abs(sb), axis=2)  # [nb, 16]
    sb_scales = amax / 31.0            # [nb, 16]
    max_s = np.max(sb_scales, axis=1)  # [nb]

    with np.errstate(over="ignore", invalid="ignore"):
        d_f16 = (max_s / 127.0).astype(np.float16)
    assert_finite(d_f16, "q6_k fp16 scale")
    d = d_f16.astype(np.float32)
    inv_d = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0.0)

    sc_i8 = np.clip(np.rint(sb_scales * inv_d[:, None]), -127, 127).astype(np.int8)  # [nb, 16]
    eff_s = d[:, None] * sc_i8.astype(np.float32)
    inv_eff_s = np.divide(1.0, eff_s, out=np.zeros_like(eff_s), where=eff_s != 0.0)

    q_s = np.clip(np.rint(sb * inv_eff_s[:, :, None]), -32, 31).astype(np.int16)
    u = (q_s + 32).astype(np.uint8).reshape(nb, 2, 4, 32)  # [nb, half=2, quarter=4, 32]

    out = np.empty((nb, 210), dtype=np.uint8)
    ql = np.empty((nb, 2, 64), dtype=np.uint8)
    qh = np.empty((nb, 2, 32), dtype=np.uint8)
    u0, u1, u2, u3 = u[:, :, 0, :], u[:, :, 1, :], u[:, :, 2, :], u[:, :, 3, :]
    ql[:, :, 0:32] = (u0 & 0x0F) | ((u2 & 0x0F) << 4)
    ql[:, :, 32:64] = (u1 & 0x0F) | ((u3 & 0x0F) << 4)
    qh[:, :, 0:32] = (
        ((u0 >> 4) & 3)
        | (((u1 >> 4) & 3) << 2)
        | (((u2 >> 4) & 3) << 4)
        | (((u3 >> 4) & 3) << 6)
    )
    out[:, 0:128] = ql.reshape(nb, 128)
    out[:, 128:192] = qh.reshape(nb, 64)
    out[:, 192:208] = sc_i8.view(np.uint8)
    out[:, 208:210] = d_f16.view(np.uint8).reshape(nb, 2)
    return out.tobytes()


_SAFETENSORS_DTYPE_BYTES = {
    "F64": 8, "I64": 8, "U64": 8,
    "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "I8": 1, "U8": 1, "BOOL": 1,
}


class SafetensorsReader:
    """Minimal zero-copy single- or multi-shard safetensors reader with strict validation."""

    def __init__(self, hf_dir: Path):
        self.hf_dir = hf_dir.resolve()
        self.files: dict[str, BinaryIO] = {}
        self.index: dict[str, tuple[str, int, str, tuple[int, ...], int, int]] = {}

        idx_path = self.hf_dir / "model.safetensors.index.json"
        weight_map: dict[str, str] | None = None
        if idx_path.exists():
            raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = raw_idx.get("weight_map")
            if not isinstance(wm, dict) or not wm:
                raise ValueError(f"Invalid or empty weight_map in {idx_path}")
            for k, v in wm.items():
                if not isinstance(k, str) or not isinstance(v, str) or not k or not v:
                    raise ValueError(f"Invalid weight_map entry in {idx_path}: {k!r} -> {v!r}")
            weight_map = wm
            shard_names = sorted(set(weight_map.values()))
        else:
            shard_names = ["model.safetensors"]

        try:
            for sname in shard_names:
                spath = (self.hf_dir / sname).resolve()
                try:
                    spath.relative_to(self.hf_dir)
                except ValueError as exc:
                    raise ValueError(f"Safetensors shard escapes hf_dir: {sname}") from exc
                if not spath.is_file():
                    raise FileNotFoundError(f"Missing safetensors shard: {spath}")
                fsize = spath.stat().st_size
                if fsize < 8:
                    raise ValueError(f"Truncated safetensors shard {sname} ({fsize} bytes)")
                fh = open(spath, "rb")
                self.files[sname] = fh
                raw_hlen = fh.read(8)
                if len(raw_hlen) != 8:
                    raise ValueError(f"Short header-length read in {sname}")
                hlen = struct.unpack("<Q", raw_hlen)[0]
                if hlen == 0 or hlen > 256 * 1024 * 1024 or 8 + hlen > fsize:
                    raise ValueError(f"Invalid safetensors header length {hlen} in {sname} (file={fsize})")
                raw_hdr = fh.read(hlen)
                if len(raw_hdr) != hlen:
                    raise ValueError(f"Short header read in {sname}")
                hdr = json.loads(raw_hdr.decode("utf-8"))
                if not isinstance(hdr, dict):
                    raise ValueError(f"Safetensors header is not a JSON object in {sname}")
                base = 8 + hlen
                for k, meta in hdr.items():
                    if k == "__metadata__":
                        continue
                    if weight_map is not None:
                        owner = weight_map.get(k)
                        if owner != sname:
                            continue
                    if k in self.index:
                        raise ValueError(f"Duplicate tensor {k!r} across safetensors shards")
                    if not isinstance(meta, dict):
                        raise ValueError(f"Malformed tensor metadata for {k!r} in {sname}")
                    dtype = meta.get("dtype")
                    shape_raw = meta.get("shape")
                    offs = meta.get("data_offsets")
                    if (
                        not isinstance(dtype, str)
                        or not isinstance(shape_raw, list)
                        or not isinstance(offs, list)
                        or len(offs) != 2
                    ):
                        raise ValueError(f"Malformed dtype/shape/data_offsets for {k!r} in {sname}")
                    shape = tuple(int(d) for d in shape_raw)
                    if any(d < 0 for d in shape):
                        raise ValueError(f"Negative dimension in {k!r}: {shape}")
                    o0, o1 = int(offs[0]), int(offs[1])
                    if o0 < 0 or o1 < o0 or base + o1 > fsize:
                        raise ValueError(
                            f"Out-of-bounds data_offsets [{o0}, {o1}] for {k!r} in {sname} (base={base}, file={fsize})"
                        )
                    bpe = _SAFETENSORS_DTYPE_BYTES.get(dtype)
                    if bpe is not None:
                        nelem = math.prod(shape) if shape else 1
                        expected_bytes = nelem * bpe
                        if (o1 - o0) != expected_bytes:
                            raise ValueError(
                                f"Byte-length mismatch for {k!r} in {sname}: "
                                f"offsets span {o1 - o0}B != shape {shape} * {dtype} ({expected_bytes}B)"
                            )
                    self.index[k] = (sname, base, dtype, shape, o0, o1)

            if weight_map is not None:
                missing = [k for k in weight_map if k not in self.index]
                if missing:
                    raise ValueError(
                        f"weight_map references {len(missing)} missing tensor(s) in designated shards, "
                        f"e.g. {missing[0]!r} -> {weight_map[missing[0]]!r}"
                    )
        except BaseException:
            self.close()
            raise

    def keys(self) -> list[str]:
        return sorted(self.index.keys())

    def has(self, name: str) -> bool:
        return name in self.index

    def read_raw_bf16_or_f32(self, name: str) -> tuple[str, tuple[int, ...], bytes]:
        sname, base, dtype, shape, o0, o1 = self.index[name]
        want = o1 - o0
        fh = self.files[sname]
        fh.seek(base + o0)
        raw = fh.read(want)
        if len(raw) != want:
            raise IOError(f"Short read for tensor {name!r} in {sname}: got {len(raw)}B, want {want}B")
        return dtype, shape, raw

    def read_f32(self, name: str) -> np.ndarray:
        dtype, shape, raw = self.read_raw_bf16_or_f32(name)
        if dtype == "BF16":
            arr = bf16_bytes_to_f32(raw, shape)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
        assert_finite(arr, name)
        return arr

    def close(self) -> None:
        for fh in self.files.values():
            fh.close()
        self.files.clear()


class GgufWriter:
    """Minimal GGUF v3 streaming writer (atomic rename on close)."""

    def __init__(self, out_path: Path, alignment: int = GGUF_DEFAULT_ALIGNMENT):
        self.out_path = out_path
        self.alignment = alignment
        self.kvs: list[tuple[str, int, Any]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_str(self, key: str, val: str) -> None:
        self.kvs.append((key, GGUF_TYPE_STRING, val))

    def add_u32(self, key: str, val: int) -> None:
        self.kvs.append((key, GGUF_TYPE_UINT32, int(val)))

    def add_i32(self, key: str, val: int) -> None:
        self.kvs.append((key, GGUF_TYPE_INT32, int(val)))

    def add_f32(self, key: str, val: float) -> None:
        self.kvs.append((key, GGUF_TYPE_FLOAT32, float(val)))

    def add_bool(self, key: str, val: bool) -> None:
        self.kvs.append((key, GGUF_TYPE_BOOL, bool(val)))

    def add_array(self, key: str, elem_type: int, vals: list[Any]) -> None:
        self.kvs.append((key, GGUF_TYPE_ARRAY, (elem_type, vals)))

    def add_tensor(self, name: str, gguf_dims: tuple[int, ...], ggml_type: int, payload: bytes) -> None:
        self.tensors.append((name, gguf_dims, ggml_type, payload))

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_kv_val(self, vtype: int, val: Any) -> bytes:
        if vtype == GGUF_TYPE_UINT32:
            return struct.pack("<I", val)
        if vtype == GGUF_TYPE_INT32:
            return struct.pack("<i", val)
        if vtype == GGUF_TYPE_FLOAT32:
            return struct.pack("<f", val)
        if vtype == GGUF_TYPE_BOOL:
            return struct.pack("<B", 1 if val else 0)
        if vtype == GGUF_TYPE_STRING:
            return self._pack_str(val)
        if vtype == GGUF_TYPE_ARRAY:
            etype, vals = val
            parts = [struct.pack("<IQ", etype, len(vals))]
            if etype == GGUF_TYPE_STRING:
                for s in vals:
                    parts.append(self._pack_str(s))
            elif etype == GGUF_TYPE_INT32:
                parts.append(np.asarray(vals, dtype="<i4").tobytes())
            elif etype == GGUF_TYPE_UINT32:
                parts.append(np.asarray(vals, dtype="<u4").tobytes())
            elif etype == GGUF_TYPE_FLOAT32:
                parts.append(np.asarray(vals, dtype="<f4").tobytes())
            else:
                raise ValueError(f"Unsupported array elem type {etype}")
            return b"".join(parts)
        raise ValueError(f"Unsupported KV type {vtype}")

    def write(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.out_path.with_suffix(self.out_path.suffix + f".tmp.{os.getpid()}")

        # Compute aligned data offsets for each tensor
        offsets: list[int] = []
        cur_off = 0
        for _, _, _, payload in self.tensors:
            rem = cur_off % self.alignment
            if rem != 0:
                cur_off += self.alignment - rem
            offsets.append(cur_off)
            cur_off += len(payload)

        try:
            with open(tmp_path, "wb") as f:
                f.write(GGUF_MAGIC)
                f.write(struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs)))

                for key, vtype, val in self.kvs:
                    f.write(self._pack_str(key))
                    f.write(struct.pack("<I", vtype))
                    f.write(self._pack_kv_val(vtype, val))

                for (name, dims, gtype, _), off in zip(self.tensors, offsets):
                    f.write(self._pack_str(name))
                    f.write(struct.pack("<I", len(dims)))
                    for d in dims:
                        f.write(struct.pack("<Q", int(d)))
                    f.write(struct.pack("<IQ", gtype, off))

                pos = f.tell()
                rem = pos % self.alignment
                if rem != 0:
                    f.write(b"\x00" * (self.alignment - rem))

                data_written = 0
                for (_, _, _, payload), off in zip(self.tensors, offsets):
                    if off > data_written:
                        f.write(b"\x00" * (off - data_written))
                        data_written = off
                    f.write(payload)
                    data_written += len(payload)

                f.flush()
                os.fsync(f.fileno())

            os.replace(tmp_path, self.out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


def encode_weight(arr: np.ndarray, target_type: int) -> tuple[int, bytes]:
    assert_finite(arr, "encode_weight input")
    if target_type == GGML_TYPE_F32:
        return GGML_TYPE_F32, np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if target_type == GGML_TYPE_F16:
        with np.errstate(over="ignore", invalid="ignore"):
            f16 = np.ascontiguousarray(arr, dtype="<f2")
        assert_finite(f16, "f16 weight")
        return GGML_TYPE_F16, f16.tobytes()
    if target_type == GGML_TYPE_BF16:
        return GGML_TYPE_BF16, f32_to_bf16_bytes(arr)
    if target_type == GGML_TYPE_Q8_0:
        if arr.shape[-1] % 32 != 0:
            return GGML_TYPE_BF16, f32_to_bf16_bytes(arr)
        return GGML_TYPE_Q8_0, quantize_q8_0(arr)
    if target_type == GGML_TYPE_Q4_K:
        if arr.shape[-1] % 256 != 0:
            return GGML_TYPE_Q8_0, quantize_q8_0(arr)
        return GGML_TYPE_Q4_K, quantize_q4_k(arr)
    if target_type == GGML_TYPE_Q6_K:
        if arr.shape[-1] % 256 != 0:
            return GGML_TYPE_Q8_0, quantize_q8_0(arr)
        return GGML_TYPE_Q6_K, quantize_q6_k(arr)
    raise ValueError(f"Unsupported target_type {target_type}")


def gguf_dims_from_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    # GGUF stores dimensions in reverse (innermost / contiguous dimension first)
    return tuple(reversed(shape))


def build_mmproj_gguf(
    reader: SafetensorsReader,
    hf_dir: Path,
    out_path: Path,
    mmproj_type: str,
    downsample_mode: str,
) -> None:
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    vcfg = cfg["vision_config"]
    tcfg = cfg["text_config"]
    pcfg_path = hf_dir / "preprocessor_config.json"
    pcfg = json.loads(pcfg_path.read_text(encoding="utf-8")) if pcfg_path.exists() else {}
    tj = json.loads((hf_dir / "tokenizer.json").read_text(encoding="utf-8"))

    if downsample_mode not in ("16x", "4x"):
        raise ValueError(f"Unsupported downsample_mode={downsample_mode}")
    use_vit_merger = (downsample_mode == "16x")
    scale_factor = 4 if use_vit_merger else 2
    insert_layer_id = int(cfg.get("insert_layer_id", 6))
    scale_resolution = int(pcfg.get("scale_resolution", 448))
    max_slice_nums = int(pcfg.get("max_slice_nums", 9))
    image_mean = [float(x) for x in pcfg.get("image_mean", [0.5, 0.5, 0.5])]
    image_std = [float(x) for x in pcfg.get("image_std", [0.5, 0.5, 0.5])]

    w_type = {"bf16": GGML_TYPE_BF16, "f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0}[mmproj_type]
    ftype = {"bf16": FTYPE_MOSTLY_BF16, "f16": FTYPE_MOSTLY_F16, "q8_0": FTYPE_MOSTLY_Q8_0}[mmproj_type]

    w = GgufWriter(out_path)
    w.add_str("general.architecture", "clip")
    w.add_str("general.type", "mmproj")
    w.add_str("general.name", "MiniCPM-V-4.7-1B")
    w.add_u32("general.file_type", ftype)
    w.add_u32("general.quantization_version", 2)

    w.add_bool("clip.has_vision_encoder", True)
    w.add_bool("clip.has_audio_encoder", False)
    w.add_str("clip.projector_type", "minicpmv4_7")
    w.add_bool("clip.use_gelu", True)
    w.add_u32("clip.vision.image_size", scale_resolution)
    w.add_u32("clip.vision.patch_size", int(vcfg["patch_size"]))
    w.add_u32("clip.vision.embedding_length", int(vcfg["hidden_size"]))
    w.add_u32("clip.vision.feed_forward_length", int(vcfg["intermediate_size"]))
    w.add_u32("clip.vision.projection_dim", int(tcfg["hidden_size"]))
    w.add_u32("clip.vision.block_count", int(vcfg["num_hidden_layers"]))
    w.add_u32("clip.vision.attention.head_count", int(vcfg["num_attention_heads"]))
    w.add_f32("clip.vision.attention.layer_norm_epsilon", float(vcfg.get("layer_norm_eps", 1e-6)))
    w.add_u32("clip.vision.projector.scale_factor", scale_factor)
    w.add_u32("clip.vision.max_slice_nums", max_slice_nums)
    w.add_array("clip.vision.wa_layer_indexes", GGUF_TYPE_INT32, [insert_layer_id])
    w.add_array("clip.vision.image_mean", GGUF_TYPE_FLOAT32, image_mean)
    w.add_array("clip.vision.image_std", GGUF_TYPE_FLOAT32, image_std)

    def emit(hf_name: str, gguf_name: str, is_linear_2d: bool = False, keep_f32: bool = False) -> None:
        arr = reader.read_f32(hf_name)
        if keep_f32 or arr.ndim == 1:
            gtype, payload = encode_weight(arr, GGML_TYPE_F32)
        elif is_linear_2d:
            gtype, payload = encode_weight(arr, w_type)
        else:
            # patch_embd [1152,3,14,14], position_embd [4900,1152] stay BF16/F16 (or F32)
            base_t = GGML_TYPE_F16 if mmproj_type == "f16" else GGML_TYPE_BF16
            gtype, payload = encode_weight(arr, base_t)
        w.add_tensor(gguf_name, gguf_dims_from_shape(arr.shape), gtype, payload)

    # Embeddings
    emit("model.vision_tower.embeddings.patch_embedding.weight", "v.patch_embd.weight")
    emit("model.vision_tower.embeddings.patch_embedding.bias", "v.patch_embd.bias", keep_f32=True)
    emit("model.vision_tower.embeddings.position_embedding.weight", "v.position_embd.weight", keep_f32=True)

    # Optional v.tok_embd_sep [4, H_llm] for cross-compatibility with llama.cpp mtmd
    if reader.has("model.language_model.embed_tokens.weight"):
        added = {a["content"]: a["id"] for a in tj.get("added_tokens", [])}
        vocab = tj["model"]["vocab"]
        sep_ids = [
            added.get("</image>", 248079),
            added.get("<slice>", 248088),
            added.get("</slice>", 248089),
            vocab.get("Ċ", 198),
        ]
        emb_all = reader.read_f32("model.language_model.embed_tokens.weight")
        sep_rows = emb_all[sep_ids]
        base_t = GGML_TYPE_F16 if mmproj_type == "f16" else GGML_TYPE_BF16
        gt, pl = encode_weight(sep_rows, base_t)
        w.add_tensor("v.tok_embd_sep", gguf_dims_from_shape(sep_rows.shape), gt, pl)

    # 27 SigLIP2 encoder blocks
    nl = int(vcfg["num_hidden_layers"])
    for l in range(nl):
        p = f"model.vision_tower.encoder.layers.{l}"
        emit(f"{p}.layer_norm1.weight", f"v.blk.{l}.ln1.weight", keep_f32=True)
        emit(f"{p}.layer_norm1.bias", f"v.blk.{l}.ln1.bias", keep_f32=True)
        emit(f"{p}.layer_norm2.weight", f"v.blk.{l}.ln2.weight", keep_f32=True)
        emit(f"{p}.layer_norm2.bias", f"v.blk.{l}.ln2.bias", keep_f32=True)
        emit(f"{p}.self_attn.q_proj.weight", f"v.blk.{l}.attn_q.weight", is_linear_2d=True)
        emit(f"{p}.self_attn.q_proj.bias", f"v.blk.{l}.attn_q.bias", keep_f32=True)
        emit(f"{p}.self_attn.k_proj.weight", f"v.blk.{l}.attn_k.weight", is_linear_2d=True)
        emit(f"{p}.self_attn.k_proj.bias", f"v.blk.{l}.attn_k.bias", keep_f32=True)
        emit(f"{p}.self_attn.v_proj.weight", f"v.blk.{l}.attn_v.weight", is_linear_2d=True)
        emit(f"{p}.self_attn.v_proj.bias", f"v.blk.{l}.attn_v.bias", keep_f32=True)
        emit(f"{p}.self_attn.out_proj.weight", f"v.blk.{l}.attn_out.weight", is_linear_2d=True)
        emit(f"{p}.self_attn.out_proj.bias", f"v.blk.{l}.attn_out.bias", keep_f32=True)
        emit(f"{p}.mlp.fc1.weight", f"v.blk.{l}.ffn_up.weight", is_linear_2d=True)
        emit(f"{p}.mlp.fc1.bias", f"v.blk.{l}.ffn_up.bias", keep_f32=True)
        emit(f"{p}.mlp.fc2.weight", f"v.blk.{l}.ffn_down.weight", is_linear_2d=True)
        emit(f"{p}.mlp.fc2.bias", f"v.blk.{l}.ffn_down.bias", keep_f32=True)

    emit("model.vision_tower.post_layernorm.weight", "v.post_ln.weight", keep_f32=True)
    emit("model.vision_tower.post_layernorm.bias", "v.post_ln.bias", keep_f32=True)

    # Intra-ViT 2x2 window-attention merger (16x mode)
    if use_vit_merger:
        vm = "model.vision_tower.vit_merger"
        emit(f"{vm}.layer_norm1.weight", "v.vit_merger.ln1.weight", keep_f32=True)
        emit(f"{vm}.layer_norm1.bias", "v.vit_merger.ln1.bias", keep_f32=True)
        emit(f"{vm}.self_attn.q_proj.weight", "v.vit_merger.attn_q.weight", is_linear_2d=True)
        emit(f"{vm}.self_attn.q_proj.bias", "v.vit_merger.attn_q.bias", keep_f32=True)
        emit(f"{vm}.self_attn.k_proj.weight", "v.vit_merger.attn_k.weight", is_linear_2d=True)
        emit(f"{vm}.self_attn.k_proj.bias", "v.vit_merger.attn_k.bias", keep_f32=True)
        emit(f"{vm}.self_attn.v_proj.weight", "v.vit_merger.attn_v.weight", is_linear_2d=True)
        emit(f"{vm}.self_attn.v_proj.bias", "v.vit_merger.attn_v.bias", keep_f32=True)
        emit(f"{vm}.self_attn.out_proj.weight", "v.vit_merger.attn_out.weight", is_linear_2d=True)
        emit(f"{vm}.self_attn.out_proj.bias", "v.vit_merger.attn_out.bias", keep_f32=True)
        emit(f"{vm}.pre_norm.weight", "v.vit_merger.ds_ln.weight", keep_f32=True)
        emit(f"{vm}.pre_norm.bias", "v.vit_merger.ds_ln.bias", keep_f32=True)
        emit(f"{vm}.linear_1.weight", "v.vit_merger.ds_ffn_up.weight", is_linear_2d=True)
        emit(f"{vm}.linear_1.bias", "v.vit_merger.ds_ffn_up.bias", keep_f32=True)
        emit(f"{vm}.linear_2.weight", "v.vit_merger.ds_ffn_down.weight", is_linear_2d=True)
        emit(f"{vm}.linear_2.bias", "v.vit_merger.ds_ffn_down.bias", keep_f32=True)

    # Final DownsampleMLP merger
    mm = "model.merger.mlp.0"
    emit(f"{mm}.pre_norm.weight", "mm.input_norm.weight", keep_f32=True)
    emit(f"{mm}.pre_norm.bias", "mm.input_norm.bias", keep_f32=True)
    emit(f"{mm}.linear_1.weight", "mm.up.weight", is_linear_2d=True)
    emit(f"{mm}.linear_1.bias", "mm.up.bias", keep_f32=True)
    emit(f"{mm}.linear_2.weight", "mm.down.weight", is_linear_2d=True)
    emit(f"{mm}.linear_2.bias", "mm.down.bias", keep_f32=True)

    w.write()
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[convert_minicpmv47_gguf] Wrote mmproj ({mmproj_type}, {downsample_mode}): {out_path} ({sz_mb:.2f} MiB, {len(w.tensors)} tensors)")


def build_llm_gguf(
    reader: SafetensorsReader,
    hf_dir: Path,
    out_path: Path,
    llm_type: str,
) -> None:
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    tj = json.loads((hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
    ct_path = hf_dir / "chat_template.jinja"
    chat_template = ct_path.read_text(encoding="utf-8") if ct_path.exists() else ""

    vocab_size = int(tcfg["vocab_size"])
    nl = int(tcfg["num_hidden_layers"])
    H = int(tcfg["hidden_size"])
    FF = int(tcfg["intermediate_size"])
    NH = int(tcfg["num_attention_heads"])
    NKV = int(tcfg["num_key_value_heads"])
    HD = int(tcfg["head_dim"])
    eps = float(tcfg.get("rms_norm_eps", 1e-6))
    rparams = tcfg.get("rope_parameters", {})
    rope_theta = float(rparams.get("rope_theta", 10000000.0))
    partial_rot = float(rparams.get("partial_rotary_factor", tcfg.get("partial_rotary_factor", 0.25)))
    rope_dim = int(round(HD * partial_rot))
    mrope_sec = [int(x) for x in rparams.get("mrope_section", [11, 11, 10])]
    while len(mrope_sec) < 4:
        mrope_sec.append(0)
    fai = int(tcfg.get("full_attention_interval", 4))
    gdn_dconv = int(tcfg.get("linear_conv_kernel_dim", 4))
    gdn_dk = int(tcfg.get("linear_key_head_dim", 128))
    gdn_nk = int(tcfg.get("linear_num_key_heads", 16))
    gdn_nv = int(tcfg.get("linear_num_value_heads", 16))
    gdn_dv = int(tcfg.get("linear_value_head_dim", 128))
    gdn_inner = gdn_nv * gdn_dv
    ctx_len = int(tcfg.get("max_position_embeddings", 262144))

    # Build exact tokenizer token array, token_type array, and merges array
    tokens = [""] * vocab_size
    tok_types = [1] * vocab_size  # 1=NORMAL, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED
    seen = [False] * vocab_size
    for tok_s, tid in tj["model"]["vocab"].items():
        if 0 <= tid < vocab_size:
            tokens[tid] = tok_s
            tok_types[tid] = 1
            seen[tid] = True
    for a in tj.get("added_tokens", []):
        tid = int(a["id"])
        if 0 <= tid < vocab_size:
            tokens[tid] = a["content"]
            tok_types[tid] = 3 if a.get("special", False) else 4
            seen[tid] = True
    for tid in range(vocab_size):
        if not seen[tid]:
            tokens[tid] = f"[PAD{tid}]"
            tok_types[tid] = 5

    raw_merges = tj["model"]["merges"]
    merges: list[str] = []
    for m in raw_merges:
        if isinstance(m, str):
            merges.append(m)
        else:
            merges.append(f"{m[0]} {m[1]}")

    ftype_map = {
        "f32": FTYPE_ALL_F32,
        "f16": FTYPE_MOSTLY_F16,
        "bf16": FTYPE_MOSTLY_BF16,
        "q8_0": FTYPE_MOSTLY_Q8_0,
        "q4_k_m": FTYPE_MOSTLY_Q4_K_M,
    }
    w = GgufWriter(out_path)
    w.add_str("general.architecture", "qwen35")
    w.add_str("general.type", "model")
    w.add_str("general.name", "MiniCPM-V-4.7-1B")
    w.add_u32("general.file_type", ftype_map[llm_type])
    w.add_u32("general.quantization_version", 2)

    w.add_u32("qwen35.block_count", nl)
    w.add_u32("qwen35.context_length", ctx_len)
    w.add_u32("qwen35.embedding_length", H)
    w.add_u32("qwen35.feed_forward_length", FF)
    w.add_u32("qwen35.attention.head_count", NH)
    w.add_u32("qwen35.attention.head_count_kv", NKV)
    w.add_u32("qwen35.attention.key_length", HD)
    w.add_u32("qwen35.attention.value_length", HD)
    w.add_f32("qwen35.attention.layer_norm_rms_epsilon", eps)
    w.add_f32("qwen35.rope.freq_base", rope_theta)
    w.add_u32("qwen35.rope.dimension_count", rope_dim)
    w.add_array("qwen35.rope.dimension_sections", GGUF_TYPE_INT32, mrope_sec)
    w.add_u32("qwen35.full_attention_interval", fai)
    w.add_u32("qwen35.ssm.conv_kernel", gdn_dconv)
    w.add_u32("qwen35.ssm.state_size", gdn_dk)
    w.add_u32("qwen35.ssm.group_count", gdn_nk)
    w.add_u32("qwen35.ssm.time_step_rank", gdn_nv)
    w.add_u32("qwen35.ssm.inner_size", gdn_inner)

    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str("tokenizer.ggml.pre", "qwen35")
    w.add_array("tokenizer.ggml.tokens", GGUF_TYPE_STRING, tokens)
    w.add_array("tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types)
    w.add_array("tokenizer.ggml.merges", GGUF_TYPE_STRING, merges)
    w.add_u32("tokenizer.ggml.eos_token_id", 248046)
    w.add_u32("tokenizer.ggml.padding_token_id", 248044)
    w.add_bool("tokenizer.ggml.add_bos_token", False)
    if chat_template:
        w.add_str("tokenizer.chat_template", chat_template)

    def pick_type(gguf_name: str, layer_idx: int | None = None) -> int:
        if llm_type == "f32":
            return GGML_TYPE_F32
        if llm_type == "f16":
            return GGML_TYPE_F16
        if llm_type == "bf16":
            return GGML_TYPE_BF16
        if llm_type == "q8_0":
            if gguf_name.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
                return GGML_TYPE_F32
            return GGML_TYPE_Q8_0
        # q4_k_m recipe matching llama.cpp Q4_K_M quality tier
        if gguf_name in ("token_embd.weight", "output.weight"):
            return GGML_TYPE_Q6_K
        if gguf_name.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
            return GGML_TYPE_F32
        if gguf_name.endswith("attn_v.weight"):
            return GGML_TYPE_Q6_K
        if gguf_name.endswith("ffn_down.weight") and layer_idx is not None and (layer_idx % 2 == 0 or layer_idx >= nl - 4):
            return GGML_TYPE_Q6_K
        return GGML_TYPE_Q4_K

    def emit_arr(gguf_name: str, arr: np.ndarray, target_type: int) -> None:
        gtype, payload = encode_weight(arr, target_type)
        w.add_tensor(gguf_name, gguf_dims_from_shape(arr.shape), gtype, payload)

    # Token embedding & LM head (respect tie_word_embeddings when lm_head.weight is absent)
    tie_word_embeddings = bool(tcfg.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False)))
    emb = reader.read_f32("model.language_model.embed_tokens.weight")
    emit_arr("token_embd.weight", emb, pick_type("token_embd.weight"))

    out_norm = reader.read_f32("model.language_model.norm.weight") + 1.0
    assert_finite(out_norm, "output_norm.weight")
    emit_arr("output_norm.weight", out_norm, GGML_TYPE_F32)

    if reader.has("lm_head.weight"):
        lm_head = reader.read_f32("lm_head.weight")
    elif tie_word_embeddings:
        lm_head = emb
    else:
        raise KeyError("Missing lm_head.weight and tie_word_embeddings is False")
    emit_arr("output.weight", lm_head, pick_type("output.weight"))
    del lm_head
    del emb

    layer_types = tcfg.get("layer_types")
    for l in range(nl):
        p = f"model.language_model.layers.{l}"
        is_full = (layer_types[l] == "full_attention") if layer_types else (((l + 1) % fai) == 0)

        # Qwen3.5 zero-centered RMSNorm weights -> +1.0 for GGUF
        emit_arr(f"blk.{l}.attn_norm.weight", reader.read_f32(f"{p}.input_layernorm.weight") + 1.0, GGML_TYPE_F32)
        emit_arr(f"blk.{l}.post_attention_norm.weight", reader.read_f32(f"{p}.post_attention_layernorm.weight") + 1.0, GGML_TYPE_F32)

        if is_full:
            emit_arr(f"blk.{l}.attn_q_norm.weight", reader.read_f32(f"{p}.self_attn.q_norm.weight") + 1.0, GGML_TYPE_F32)
            emit_arr(f"blk.{l}.attn_k_norm.weight", reader.read_f32(f"{p}.self_attn.k_norm.weight") + 1.0, GGML_TYPE_F32)
            for hf_s, gg_s in (
                ("self_attn.q_proj.weight", "attn_q.weight"),
                ("self_attn.k_proj.weight", "attn_k.weight"),
                ("self_attn.v_proj.weight", "attn_v.weight"),
                ("self_attn.o_proj.weight", "attn_output.weight"),
            ):
                gn = f"blk.{l}.{gg_s}"
                emit_arr(gn, reader.read_f32(f"{p}.{hf_s}"), pick_type(gn, l))
        else:
            # GDN linear attention: A_log -> -exp(A_log), conv1d squeezed [C, 4], norm already 1-centered!
            a_log = reader.read_f32(f"{p}.linear_attn.A_log")
            with np.errstate(over="ignore", invalid="ignore"):
                ssm_a = -np.exp(a_log)
            assert_finite(ssm_a, f"blk.{l}.ssm_a")
            emit_arr(f"blk.{l}.ssm_a", ssm_a, GGML_TYPE_F32)
            emit_arr(f"blk.{l}.ssm_dt.bias", reader.read_f32(f"{p}.linear_attn.dt_bias"), GGML_TYPE_F32)
            conv1d = reader.read_f32(f"{p}.linear_attn.conv1d.weight").squeeze(1)  # [6144, 4]
            emit_arr(f"blk.{l}.ssm_conv1d.weight", conv1d, GGML_TYPE_F32)
            emit_arr(f"blk.{l}.ssm_norm.weight", reader.read_f32(f"{p}.linear_attn.norm.weight"), GGML_TYPE_F32)
            for hf_s, gg_s in (
                ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight"),
                ("linear_attn.in_proj_z.weight", "attn_gate.weight"),
                ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
                ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
                ("linear_attn.out_proj.weight", "ssm_out.weight"),
            ):
                gn = f"blk.{l}.{gg_s}"
                emit_arr(gn, reader.read_f32(f"{p}.{hf_s}"), pick_type(gn, l))

        for hf_s, gg_s in (
            ("mlp.gate_proj.weight", "ffn_gate.weight"),
            ("mlp.up_proj.weight", "ffn_up.weight"),
            ("mlp.down_proj.weight", "ffn_down.weight"),
        ):
            gn = f"blk.{l}.{gg_s}"
            emit_arr(gn, reader.read_f32(f"{p}.{hf_s}"), pick_type(gn, l))

    w.write()
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[convert_minicpmv47_gguf] Wrote LLM ({llm_type}): {out_path} ({sz_mb:.2f} MiB, {len(w.tensors)} tensors)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert HuggingFace MiniCPM-V-4.7-1B to TriPi GGUF + mmproj")
    ap.add_argument("--hf-dir", required=True, type=Path, help="Local HF snapshot directory")
    ap.add_argument("--mmproj-out", type=Path, default=None, help="Output path for mmproj GGUF")
    ap.add_argument("--mmproj-type", choices=("bf16", "f16", "q8_0"), default="bf16", help="mmproj weight type")
    ap.add_argument("--downsample", choices=("16x", "4x"), default="16x", help="Vision downsample mode (16x or 4x)")
    ap.add_argument("--llm-out", type=Path, default=None, help="Output path for LLM GGUF")
    ap.add_argument("--llm-type", choices=("f32", "f16", "bf16", "q8_0", "q4_k_m"), default="q8_0", help="LLM weight type")
    args = ap.parse_args()

    if args.mmproj_out is None and args.llm_out is None:
        ap.error("Specify at least one of --mmproj-out or --llm-out")
    if args.mmproj_out is not None and args.llm_out is not None:
        if args.mmproj_out.resolve() == args.llm_out.resolve():
            ap.error("--mmproj-out and --llm-out must resolve to distinct paths")

    reader = SafetensorsReader(args.hf_dir)
    try:
        if args.mmproj_out is not None:
            build_mmproj_gguf(reader, args.hf_dir, args.mmproj_out, args.mmproj_type, args.downsample)
        if args.llm_out is not None:
            build_llm_gguf(reader, args.hf_dir, args.llm_out, args.llm_type)
    finally:
        reader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
