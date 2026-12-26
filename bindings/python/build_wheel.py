#!/usr/bin/env python3
"""Zero-dependency stdlib PEP 427 wheel builder & PEP 517 backend for tripi.

Works both as:
  1. Direct CLI (used by `make wheel` without requiring pip/build/internet):
       python3 bindings/python/build_wheel.py --out-dir dist
  2. PEP 517 build backend declared in bindings/python/pyproject.toml:
       python3 -m build --no-isolation --wheel bindings/python
       pip install --no-build-isolation bindings/python
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PKG_ROOT = Path(__file__).resolve().parent
PKG_DIR = PKG_ROOT / "tripi"
PYPROJECT_PATH = PKG_ROOT / "pyproject.toml"
README_PATH = PKG_ROOT / "README.md"
REPO_VERSION_PATH = PKG_ROOT.parent.parent / "VERSION"

PACKAGE_FILES = [
    "tripi/__init__.py",
    "tripi/_abi.py",
    "tripi/_library.py",
    "tripi/engine.py",
    "tripi/py.typed",
]


def _parse_pyproject_minimal(path: Path) -> Dict[str, str]:
    """Read key [project] metadata fields using tomllib (3.11+) or regex fallback (3.9/3.10)."""
    raw = path.read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]

        data = tomllib.loads(raw)
        proj = data.get("project", {})
        return {
            "name": str(proj["name"]),
            "version": str(proj["version"]),
            "description": str(proj.get("description", "")),
            "requires-python": str(proj.get("requires-python", ">=3.9")),
        }
    except ImportError:
        out: Dict[str, str] = {}
        in_project = False
        for line in raw.splitlines():
            s = line.strip()
            if s.startswith("["):
                in_project = s == "[project]"
                continue
            if not in_project:
                continue
            m = re.match(r'^([A-Za-z0-9_-]+)\s*=\s*"([^"]*)"', s)
            if m and m.group(1) in ("name", "version", "description", "requires-python"):
                out[m.group(1)] = m.group(2)
        return out


def _read_init_version() -> str:
    init_src = (PKG_DIR / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init_src, re.M)
    if not m:
        raise RuntimeError("Could not find __version__ in tripi/__init__.py")
    return m.group(1)


def _pep440_version(ver: str) -> str:
    """Normalize SemVer prerelease versions (e.g. 2.0.0-alpha.1 -> 2.0.0a1) for PEP 427/440."""
    m = re.match(r"^([0-9]+(?:\.[0-9]+)*)-(alpha|a|beta|b|rc)\.?([0-9]+)$", ver)
    if not m:
        return ver
    tag = {"alpha": "a", "a": "a", "beta": "b", "b": "b", "rc": "rc"}[m.group(2)]
    return f"{m.group(1)}{tag}{m.group(3)}"


def _validated_metadata() -> Dict[str, str]:
    meta = _parse_pyproject_minimal(PYPROJECT_PATH)
    version = meta["version"]
    init_ver = _read_init_version()
    if version != init_ver:
        raise RuntimeError(
            f"Version mismatch: pyproject.toml={version!r} != tripi/__init__.py={init_ver!r}"
        )
    if REPO_VERSION_PATH.is_file():
        repo_ver = REPO_VERSION_PATH.read_text(encoding="utf-8").strip()
        if repo_ver != version:
            raise RuntimeError(
                f"Version mismatch: repo VERSION={repo_ver!r} != pyproject.toml={version!r}"
            )
    meta["pep440_version"] = _pep440_version(version)
    return meta


def _render_metadata(meta: Dict[str, str]) -> bytes:
    readme_text = README_PATH.read_text(encoding="utf-8") if README_PATH.is_file() else ""
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {meta['name']}",
        f"Version: {meta['pep440_version']}",
        f"Summary: {meta['description']}",
        "License: Apache-2.0",
        f"Requires-Python: {meta['requires-python']}",
        "Description-Content-Type: text/markdown",
        "",
        readme_text,
    ]
    return ("\n".join(lines).rstrip("\n") + "\n").encode("utf-8")


def _render_wheel_file() -> bytes:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: tripi-build-wheel\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode("utf-8")


def _record_digest(data: bytes) -> Tuple[str, int]:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64}", len(data)


def _zip_info(arcname: str) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(filename=arcname, date_time=(2026, 1, 1, 0, 0, 0))
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o644 << 16
    return zi


# ---- PEP 517 hooks ----


def get_requires_for_build_wheel(config_settings=None) -> List[str]:
    return []


def get_requires_for_build_sdist(config_settings=None) -> List[str]:
    return []


def prepare_metadata_for_build_wheel(metadata_directory: str, config_settings=None) -> str:
    meta = _validated_metadata()
    dist_info = f"{meta['name']}-{meta['pep440_version']}.dist-info"
    dest = Path(metadata_directory) / dist_info
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "METADATA").write_bytes(_render_metadata(meta))
    (dest / "WHEEL").write_bytes(_render_wheel_file())
    (dest / "top_level.txt").write_bytes(b"tripi\n")
    return dist_info


def build_wheel(
    wheel_directory: str,
    config_settings=None,
    metadata_directory: Optional[str] = None,
) -> str:
    meta = _validated_metadata()
    name = meta["name"]
    version = meta["pep440_version"]
    wheel_name = f"{name}-{version}-py3-none-any.whl"
    dist_info = f"{name}-{version}.dist-info"

    out_dir = Path(wheel_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / wheel_name

    entries: List[Tuple[str, bytes]] = []
    for rel in sorted(PACKAGE_FILES):
        src = PKG_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing package file: {src}")
        entries.append((rel, src.read_bytes()))

    entries.append((f"{dist_info}/METADATA", _render_metadata(meta)))
    entries.append((f"{dist_info}/WHEEL", _render_wheel_file()))
    entries.append((f"{dist_info}/top_level.txt", b"tripi\n"))

    record_lines: List[str] = []
    for arcname, data in entries:
        digest, size = _record_digest(data)
        record_lines.append(f"{arcname},{digest},{size}")
    record_arcname = f"{dist_info}/RECORD"
    record_lines.append(f"{record_arcname},,")
    record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in entries:
            zf.writestr(_zip_info(arcname), data)
        zf.writestr(_zip_info(record_arcname), record_bytes)

    return wheel_name


def build_sdist(sdist_directory: str, config_settings=None) -> str:
    meta = _validated_metadata()
    name = meta["name"]
    version = meta["pep440_version"]
    stem = f"{name}-{version}"
    sdist_name = f"{stem}.tar.gz"
    out_dir = Path(sdist_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    sdist_path = out_dir / sdist_name

    sdist_files = [
        "pyproject.toml",
        "README.md",
        "build_wheel.py",
        *PACKAGE_FILES,
    ]
    with tarfile.open(sdist_path, "w:gz") as tf:
        for rel in sorted(sdist_files):
            src = PKG_ROOT / rel
            if src.is_file():
                tf.add(src, arcname=f"{stem}/{rel}")
    return sdist_name


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build pure-Python wheel for tripi (zero external deps)")
    parser.add_argument(
        "--out-dir",
        default=str(PKG_ROOT.parent.parent / "dist"),
        help="Destination directory for the .whl file (default: <repo>/dist)",
    )
    args = parser.parse_args(argv)
    wheel_name = build_wheel(args.out_dir)
    print(os.path.join(os.path.abspath(args.out_dir), wheel_name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
