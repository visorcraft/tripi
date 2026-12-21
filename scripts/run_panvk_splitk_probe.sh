#!/usr/bin/env bash
# Board-agnostic PanVK Split-K GPU vs CPU Attention Crossover Probe for TriPi v4.
# Sweeps M={1,4,8} x ctx={2048,4096,8192,16384} across FP16 & Q8_0 KV caches using
# TriPi's libtripi_cix.so (Mali-G720 Split-K SPIR-V shaders) and libtripi_v4.so (CPU NEON),
# capturing kernel, Mesa/PanVK version, and GPU clocks into a structured JSON report.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_JSON="${ROOT}/bench/panvk_splitk_crossover.json"
LIB_DIR="${ROOT}/build"
SPV_DIR="${ROOT}/build"
NH=32
NKV=8
HD=128
TILE_LEN=256
ITERS=5
THREADS=8
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: scripts/run_panvk_splitk_probe.sh [options]
  --out FILE         Output JSON report path (default: bench/panvk_splitk_crossover.json)
  --lib-dir DIR      Directory containing libtripi_cix.so & libtripi_v4.so (default: ./build)
  --spv-dir DIR      Directory containing valhall_attn_*.spv shaders (default: ./build)
  --nh N             Query head count (default: 32)
  --nkv N            KV head count (default: 8)
  --hd N             Head dimension: 64, 128, or 256 (default: 128)
  --tile-len N       Split-K tile length (default: 256)
  --iters N          Timed iterations per sweep point (default: 5)
  --threads N        CPU worker threads for libtripi_v4 baseline (default: 8)
  --dry-run          Validate probe environment/plan and emit dry-run JSON without running Vulkan
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)      OUT_JSON="$2"; shift 2 ;;
        --lib-dir)  LIB_DIR="$2"; shift 2 ;;
        --spv-dir)  SPV_DIR="$2"; shift 2 ;;
        --nh)       NH="$2"; shift 2 ;;
        --nkv)      NKV="$2"; shift 2 ;;
        --hd)       HD="$2"; shift 2 ;;
        --tile-len) TILE_LEN="$2"; shift 2 ;;
        --iters)    ITERS="$2"; shift 2 ;;
        --threads)  THREADS="$2"; shift 2 ;;
        --dry-run)  DRY_RUN=1; shift ;;
        -h|--help)  usage; exit 0 ;;
        *)          echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

python3 - "$ROOT" "$OUT_JSON" "$LIB_DIR" "$SPV_DIR" "$NH" "$NKV" "$HD" "$TILE_LEN" "$ITERS" "$THREADS" "$DRY_RUN" <<'PYEOF'
import ctypes
import glob
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time

(
    root, out_json, lib_dir, spv_dir,
    nh_s, nkv_s, hd_s, tile_s, iters_s, threads_s, dry_run_s,
) = sys.argv[1:12]

NH = int(nh_s)
NKV = int(nkv_s)
HD = int(hd_s)
TILE_LEN = int(tile_s)
ITERS = max(1, int(iters_s))
THREADS = max(1, min(8, int(threads_s)))
DRY_RUN = (dry_run_s == "1")

M_SWEEP = [1, 4, 8]
CTX_SWEEP = [2048, 4096, 8192, 16384]
KV_FORMATS = [("f16", 0), ("q8_0", 1)]


def read_text(path, default="unknown"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            v = f.read().strip()
            return v if v else default
    except OSError:
        return default


def run_cmd(cmd, default="unknown"):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip()
    except Exception:
        pass
    return default


def collect_board_provenance():
    kernel = f"{platform.system()} {platform.release()} {platform.machine()}"
    mesa_ver = run_cmd(["dpkg-query", "-W", "-f=${Version}", "mesa-vulkan-drivers"])
    vk_summary = run_cmd(["vulkaninfo", "--summary"], default="")
    panvk_lines = [
        ln.strip() for ln in vk_summary.splitlines()
        if any(k in ln.lower() for k in ("panvk", "mali", "driverinfo", "driverversion", "devicename"))
    ]
    gov = read_text("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor")

    gpu_devfreq = None
    gpu_cur_mhz = None
    gpu_max_mhz = None
    for d in sorted(glob.glob("/sys/class/devfreq/*")):
        name = os.path.basename(d).lower()
        if "gpu" in name or "mali" in name or "panthor" in name:
            gpu_devfreq = d
            cur_s = read_text(os.path.join(d, "cur_freq"), "")
            max_s = read_text(os.path.join(d, "max_freq"), "")
            if cur_s.isdigit():
                gpu_cur_mhz = round(int(cur_s) / 1e6, 1)
            if max_s.isdigit():
                gpu_max_mhz = round(int(max_s) / 1e6, 1)
            break

    return {
        "kernel": kernel,
        "mesa_vulkan_drivers": mesa_ver,
        "panvk_info": panvk_lines[:6],
        "cpu_governor": gov,
        "gpu_devfreq_path": gpu_devfreq,
        "gpu_cur_mhz": gpu_cur_mhz,
        "gpu_max_mhz": gpu_max_mhz,
    }


provenance = collect_board_provenance()
cix_so = os.path.join(lib_dir, "libtripi_cix.so")
v4_so = os.path.join(lib_dir, "libtripi_v4.so")
required_spvs = [
    os.path.join(spv_dir, "valhall_attn_partial_f16.spv"),
    os.path.join(spv_dir, "valhall_attn_partial_q8.spv"),
    os.path.join(spv_dir, "valhall_attn_merge.spv"),
]

if DRY_RUN:
    report = {
        "mode": "dry_run",
        "timestamp": int(time.time()),
        "out_path": out_json,
        "provenance": provenance,
        "config": {
            "NH": NH,
            "NKV": NKV,
            "HD": HD,
            "tile_len": TILE_LEN,
            "iters": ITERS,
            "cpu_threads": THREADS,
            "M_sweep": M_SWEEP,
            "ctx_sweep": CTX_SWEEP,
            "kv_formats": [name for name, _ in KV_FORMATS],
        },
        "artifacts": {
            "libtripi_cix_so": cix_so,
            "libtripi_cix_exists": os.path.isfile(cix_so),
            "libtripi_v4_so": v4_so,
            "libtripi_v4_exists": os.path.isfile(v4_so),
            "spv_dir": spv_dir,
            "spvs_present": {os.path.basename(p): os.path.isfile(p) for p in required_spvs},
            "bench_cpu_attn_c": os.path.isfile(os.path.join(root, "bench", "bench_cpu_attn.c")),
            "tripi_test_exists": os.path.isfile(os.path.join(lib_dir, "tripi-test")),
        },
        "pass": True,
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    sys.exit(0)


# --- Live hardware sweep via ctypes against libtripi_cix.so + libtripi_v4.so ---
missing = [p for p in [cix_so, v4_so, *required_spvs] if not os.path.isfile(p)]
if missing:
    sys.stderr.write(f"[panvk-probe] Missing required build artifacts (run `make` on board first): {missing}\n")
    sys.exit(1)

libcix = ctypes.CDLL(cix_so)
libv4 = ctypes.CDLL(v4_so)


class TriPiGpuCaps(ctypes.Structure):
    _fields_ = [
        ("device_name", ctypes.c_char * 128),
        ("api_version", ctypes.c_uint32),
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("subgroup_size", ctypes.c_uint32),
        ("subgroup_ops", ctypes.c_uint32),
        ("has_fp16", ctypes.c_uint32),
        ("has_int8", ctypes.c_uint32),
        ("has_storage_16bit", ctypes.c_uint32),
        ("has_storage_8bit", ctypes.c_uint32),
        ("has_dot_product", ctypes.c_uint32),
        ("dot_4x8_signed_accel", ctypes.c_uint32),
        ("has_timestamps", ctypes.c_uint32),
        ("has_dmabuf", ctypes.c_uint32),
        ("max_storage_buffer_range", ctypes.c_uint32),
        ("min_storage_offset_align", ctypes.c_uint32),
        ("max_wg_invocations", ctypes.c_uint32),
        ("coherent_heap_bytes", ctypes.c_uint64),
    ]


class TriPiRuntimeConfig(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("worker_count", ctypes.c_uint32),
        ("cpu_ids", ctypes.c_int32 * 8),
        ("ram_limit_bytes", ctypes.c_uint64),
        ("cma_limit_bytes", ctypes.c_uint64),
    ]


class TriPiKvTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("capacity_bytes", ctypes.c_size_t),
        ("token_stride", ctypes.c_size_t),
        ("head_stride", ctypes.c_size_t),
        ("kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("capacity_tokens", ctypes.c_uint32),
        ("format", ctypes.c_int32),
    ]


class TriPiKvCache(ctypes.Structure):
    _fields_ = [
        ("k", TriPiKvTensor),
        ("v", TriPiKvTensor),
        ("position", ctypes.c_uint32),
        ("window", ctypes.c_uint32),
        ("sinks", ctypes.c_uint32),
        ("ring_start", ctypes.c_uint32),
    ]


# Bind libtripi_cix.so symbols
libcix.tripi_gpu_query_caps.argtypes = [ctypes.POINTER(TriPiGpuCaps)]
libcix.tripi_gpu_query_caps.restype = ctypes.c_int
libcix.tripi_gpu_attn_init.argtypes = [
    ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
]
libcix.tripi_gpu_attn_init.restype = ctypes.c_int
libcix.tripi_gpu_attn_write_kv.argtypes = [
    ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
]
libcix.tripi_gpu_attn_write_kv.restype = ctypes.c_int
libcix.tripi_gpu_attn_run.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
]
libcix.tripi_gpu_attn_run.restype = ctypes.c_int
libcix.tripi_gpu_attn_free.argtypes = []
libcix.tripi_gpu_attn_free.restype = None

# Bind libtripi_v4.so symbols
libv4.tripi_v4_abi_version.argtypes = []
libv4.tripi_v4_abi_version.restype = ctypes.c_uint32
libv4.tripi_runtime_create.argtypes = [ctypes.POINTER(TriPiRuntimeConfig), ctypes.POINTER(ctypes.c_void_p)]
libv4.tripi_runtime_create.restype = ctypes.c_int
libv4.tripi_runtime_destroy.argtypes = [ctypes.c_void_p]
libv4.tripi_runtime_destroy.restype = None
libv4.tripi_kv_cache_init.argtypes = [
    ctypes.POINTER(TriPiKvCache), ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
]
libv4.tripi_kv_cache_init.restype = ctypes.c_int
libv4.tripi_kv_cache_free.argtypes = [ctypes.POINTER(TriPiKvCache)]
libv4.tripi_kv_cache_free.restype = None
libv4.tripi_kv_cache_write_row.argtypes = [
    ctypes.POINTER(TriPiKvCache), ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
]
libv4.tripi_kv_cache_write_row.restype = ctypes.c_int
libv4.tripi_v4_kv_attention_rt.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(TriPiKvCache),
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_int32,
]
libv4.tripi_v4_kv_attention_rt.restype = ctypes.c_int

caps = TriPiGpuCaps()
if libcix.tripi_gpu_query_caps(ctypes.byref(caps)) != 0:
    sys.stderr.write("[panvk-probe] tripi_gpu_query_caps() failed (no Vulkan GPU available)\n")
    sys.exit(1)

api_maj = (caps.api_version >> 22) & 0x7F
api_min = (caps.api_version >> 12) & 0x3FF
api_pat = caps.api_version & 0xFFF
caps_dict = {
    "device_name": caps.device_name.decode("utf-8", errors="replace"),
    "api_version": f"{api_maj}.{api_min}.{api_pat}",
    "vendor_id": caps.vendor_id,
    "device_id": caps.device_id,
    "subgroup_size": caps.subgroup_size,
    "has_fp16": bool(caps.has_fp16),
    "has_int8": bool(caps.has_int8),
    "has_storage_16bit": bool(caps.has_storage_16bit),
    "has_storage_8bit": bool(caps.has_storage_8bit),
    "has_dot_product": bool(caps.has_dot_product),
    "coherent_heap_bytes": caps.coherent_heap_bytes,
}

rt_cfg = TriPiRuntimeConfig()
rt_cfg.abi_version = libv4.tripi_v4_abi_version()
rt_cfg.struct_size = ctypes.sizeof(TriPiRuntimeConfig)
rt_cfg.worker_count = THREADS
for i in range(8):
    rt_cfg.cpu_ids[i] = -1
rt_ptr = ctypes.c_void_p()
if libv4.tripi_runtime_create(ctypes.byref(rt_cfg), ctypes.byref(rt_ptr)) != 0:
    sys.stderr.write("[panvk-probe] tripi_runtime_create() failed\n")
    sys.exit(1)

max_ctx = max(CTX_SWEEP)
max_m = max(M_SWEEP)
scale = 1.0 / math.sqrt(float(HD))
kv_elems = NKV * HD
q_elems_max = max_m * NH * HD

# Deterministic position-varying test vectors (prevents identical-row indexing blindness)
base_k = [math.sin(i * 0.013) * 0.25 for i in range(kv_elems)]
base_v = [math.cos(i * 0.017) * 0.25 for i in range(kv_elems)]
k_row = (ctypes.c_float * kv_elems)()
v_row = (ctypes.c_float * kv_elems)()
q_buf = (ctypes.c_float * q_elems_max)(*[math.sin(i * 0.011 + 0.5) * 0.3 for i in range(q_elems_max)])
out_cpu = (ctypes.c_float * q_elems_max)()
out_gpu = (ctypes.c_float * q_elems_max)()

sweep_results = {}
crossover = {}

try:
    for kv_name, kv_fmt in KV_FORMATS:
        sweep_results[kv_name] = {}
        crossover[kv_name] = {}

        kv = TriPiKvCache()
        if libv4.tripi_kv_cache_init(ctypes.byref(kv), NKV, HD, max_ctx, kv_fmt, kv_fmt) != 0:
            raise RuntimeError(f"tripi_kv_cache_init failed for {kv_name}")
        if libcix.tripi_gpu_attn_init(
            spv_dir.encode("utf-8"), NH, NKV, HD, max_ctx, max_m, kv_fmt, TILE_LEN
        ) != 0:
            libv4.tripi_kv_cache_free(ctypes.byref(kv))
            raise RuntimeError(f"tripi_gpu_attn_init failed for {kv_name}")

        try:
            for pos in range(max_ctx):
                phase = ((pos * 2654435761) & 0xFF) / 255.0 - 0.5
                s_k = 0.8 + 0.4 * phase
                s_v = 0.8 - 0.4 * phase
                rot = pos & 31
                for idx in range(kv_elems):
                    k_row[idx] = base_k[(idx + rot) % kv_elems] * s_k + 0.02 * phase
                    v_row[idx] = base_v[(idx + rot) % kv_elems] * s_v - 0.02 * phase
                if libv4.tripi_kv_cache_write_row(ctypes.byref(kv), pos, k_row, v_row) != 0:
                    raise RuntimeError(f"CPU KV write failed at pos={pos}")
                if libcix.tripi_gpu_attn_write_kv(pos, k_row, v_row) != 0:
                    raise RuntimeError(f"GPU KV write failed at pos={pos}")

            for m_val in M_SWEEP:
                m_key = f"M={m_val}"
                sweep_results[kv_name][m_key] = {}
                first_gpu_win = None
                for ctx in CTX_SWEEP:
                    pos0 = ctx - m_val
                    # Warmup 1 iteration each
                    libv4.tripi_v4_kv_attention_rt(
                        rt_ptr, ctypes.byref(kv), q_buf, out_cpu, NH, m_val, pos0, scale, 0
                    )
                    gpu_ms_c = ctypes.c_double(0.0)
                    libcix.tripi_gpu_attn_run(
                        q_buf, m_val, pos0, 0, NH, scale, out_gpu, ctypes.byref(gpu_ms_c)
                    )

                    cpu_times = []
                    gpu_times = []
                    for _ in range(ITERS):
                        t0 = time.monotonic()
                        rc_c = libv4.tripi_v4_kv_attention_rt(
                            rt_ptr, ctypes.byref(kv), q_buf, out_cpu, NH, m_val, pos0, scale, 0
                        )
                        cpu_times.append((time.monotonic() - t0) * 1e3)
                        if rc_c != 0:
                            raise RuntimeError(f"CPU attn failed rc={rc_c}")

                        rc_g = libcix.tripi_gpu_attn_run(
                            q_buf, m_val, pos0, 0, NH, scale, out_gpu, ctypes.byref(gpu_ms_c)
                        )
                        if rc_g != 0:
                            raise RuntimeError(f"GPU attn failed rc={rc_g}")
                        gpu_times.append(gpu_ms_c.value)

                    n_chk = m_val * NH * HD
                    all_finite = True
                    max_err = 0.0
                    for i in range(n_chk):
                        cv = out_cpu[i]
                        gv = out_gpu[i]
                        if not (math.isfinite(cv) and math.isfinite(gv)):
                            all_finite = False
                            max_err = float("inf")
                            break
                        diff = abs(cv - gv)
                        if diff > max_err:
                            max_err = diff
                    err_tol = 0.05 if kv_name == "q8_0" else 0.01
                    correct = all_finite and math.isfinite(max_err) and (max_err <= err_tol)
                    cpu_med = statistics.median(cpu_times)
                    gpu_med = statistics.median(gpu_times)
                    speedup = (cpu_med / gpu_med) if gpu_med > 0 else 0.0
                    if first_gpu_win is None and correct and speedup > 1.0:
                        first_gpu_win = ctx

                    sweep_results[kv_name][m_key][str(ctx)] = {
                        "cpu_ms": round(cpu_med, 3),
                        "gpu_ms": round(gpu_med, 3),
                        "gpu_speedup_vs_cpu": round(speedup, 3),
                        "max_abs_err": round(max_err, 6) if math.isfinite(max_err) else None,
                        "correct": correct,
                    }
                crossover[kv_name][m_key] = first_gpu_win
        finally:
            libcix.tripi_gpu_attn_free()
            libv4.tripi_kv_cache_free(ctypes.byref(kv))
finally:
    libv4.tripi_runtime_destroy(rt_ptr)

report = {
    "mode": "live",
    "timestamp": int(time.time()),
    "provenance": provenance,
    "caps": caps_dict,
    "config": {
        "NH": NH,
        "NKV": NKV,
        "HD": HD,
        "tile_len": TILE_LEN,
        "iters": ITERS,
        "cpu_threads": THREADS,
        "M_sweep": M_SWEEP,
        "ctx_sweep": CTX_SWEEP,
    },
    "sweep": sweep_results,
    "crossover_ctx": crossover,
}

out_dir = os.path.dirname(os.path.abspath(out_json))
if out_dir:
    os.makedirs(out_dir, exist_ok=True)
text = json.dumps(report, indent=2) + "\n"
with open(out_json, "w", encoding="utf-8") as f:
    f.write(text)
sys.stdout.write(text)
PYEOF
