# TriPi Installation, C Consumer Integration & Native Service Guide (`docs/INSTALLATION.md`)

[TriPi Documentation](../README.md) · [Docs Index](README.md) · [C ABI Contract](C_ABI.md) · [CI & Testing](CI_AND_TESTING.md)

This guide covers building, staging, packaging (`.deb` and relocatable `.tar.gz`), linking external C11 consumers via `pkg-config` and CMake, and operating `tripi-server` as a least-privileged, GPU-safe native `systemd` service on **CIX P1 (Sky1 / CD8180)** systems.

---

## 1. Installed Prefix Layout

`make install` (and the `.deb` / `.tar.gz` packages) installs a self-contained, relocatable tree under `$(DESTDIR)$(PREFIX)`:

| Path (relative to `PREFIX`) | Contents |
| :--- | :--- |
| `bin/tripi-*` | Standalone C11 binaries (`tripi-cli`, `tripi-server`, `tripi-index`, `tripi-pack-stream`, `tripi-pack-npu`, `tripi-build-tnpu`, `tripi-quantize`, `tripi-bench`, `tripi-test`) |
| `lib/libtripi_*.so.1` & `.so` | Versioned shared libraries (`engine`, `v2`, `v4`, `npu`, `cix`, `vision`, `vpu`, `recall`) with SONAME `libtripi_<name>.so.1` and `$ORIGIN:$ORIGIN/../lib` RPATH |
| `lib/pkgconfig/tripi.pc` | Relocatable `pkg-config` descriptor (`prefix=${pcfiledir}/../..`) |
| `lib/cmake/TriPi/TriPiConfig.cmake` | Relocatable CMake config package (`CMAKE_CURRENT_LIST_DIR` relative paths) |
| `lib/cmake/TriPi/TriPiConfigVersion.cmake` | CMake `SameMajorVersion` (LP64) version check |
| `include/tripi/*.h` | Self-contained public C11 headers (`PUB_HDRS`, including `tripi_engine_abi.h` and `tripi_version.h`) |
| `share/tripi/shaders/*.spv` | Compiled Mali-G720 Valhall Vulkan 1.3 SPIR-V compute shaders |
| `share/tripi/recipes/*.json` | Mixed-precision quantization recipes |

When installed via the Debian package (`PREFIX=/usr`), the package additionally installs:

- `/usr/lib/systemd/system/tripi-server.service` — least-privileged `systemd` service unit
- `/etc/tripi/server.env` — Debian `conffile` (preserved across upgrades)
- `/usr/share/doc/tripi/INSTALLATION.md` & `/usr/share/doc/tripi/copyright`

---

## 2. Building, Installing & Uninstalling from Source (CIX P1 ARM64)

```bash
# Release build on a CIX P1 (Sky1 / CD8180) board:
make -j8 WERROR=1

# Install into /usr/local (default PREFIX=/usr/local):
sudo make install

# Or stage into a custom prefix / DESTDIR without touching /usr/local:
make install DESTDIR=/tmp/tripi-stage PREFIX=/usr

# Symmetric uninstall (removes every installed file and empty TriPi directories):
sudo make uninstall
# Or for a staged prefix:
make uninstall DESTDIR=/tmp/tripi-stage PREFIX=/usr
```

> **Note:** x86_64 hosts run portable host tests and AArch64 cross-checks only; unconditional ARMv9.2 NEON and ARM FP16 kernels preclude treating x86_64 as a production build.

---

## 3. External C11 Consumer Integration

External C projects link against `libtripi_engine.so.1` using only the installed headers in `<prefix>/include/tripi` (`<tripi_engine_abi.h>` and `<tripi_version.h>`). See [`packaging/example_consumer/`](../packaging/example_consumer/) for a complete minimal consumer.

### 3.1 Using `pkg-config` (`tripi.pc`)

`tripi.pc` computes `prefix=${pcfiledir}/../..` so it works cleanly from `/usr`, `/usr/local`, a staged `DESTDIR`, or an unpacked tarball without embedding build-tree paths:

```bash
# Against a system install (/usr or /usr/local):
gcc -std=c11 -O2 -Wall -Wextra packaging/example_consumer/main.c \
    $(pkg-config --cflags --libs tripi) -o tripi_consumer

# Against a relocated or staged prefix (without touching /usr/local):
export PKG_CONFIG_PATH="/opt/tripi/lib/pkgconfig"
gcc -std=c11 -O2 -Wall -Wextra packaging/example_consumer/main.c \
    $(pkg-config --cflags --libs tripi) \
    -Wl,-rpath,/opt/tripi/lib -o tripi_consumer
./tripi_consumer

# Query installed shader/recipe directories or SONAME metadata:
pkg-config --modversion tripi
pkg-config --variable=shadersdir tripi
pkg-config --variable=recipesdir tripi
```

### 3.2 Using CMake (`TriPiConfig.cmake`)

`TriPiConfig.cmake` resolves every path from `CMAKE_CURRENT_LIST_DIR` and exports versioned imported targets for all 8 shared libraries:

| CMake Target | Shared Library | Primary Header |
| :--- | :--- | :--- |
| `TriPi::engine` | `libtripi_engine.so.1` | `tripi_engine_abi.h` |
| `TriPi::runtime_int` | `libtripi_runtime_int.so.1` | *(internal runtime DSO)* |
| `TriPi::v4` | `libtripi_v4.so.1` | `tripi_v4.h` |
| `TriPi::npu` | `libtripi_npu.so.1` | `tripi_npu.h` |
| `TriPi::cix` | `libtripi_cix.so.1` | `tripi_cix.h` |
| `TriPi::vision` | `libtripi_vision.so.1` | `tripi_vision.h` |
| `TriPi::vpu` | `libtripi_vpu.so.1` | `tripi_vpu.h` |
| `TriPi::recall` | `libtripi_recall.so.1` | `tripi_recall.h` |

It also validates and exports `TriPi_PREFIX`, `TriPi_INCLUDE_DIR`, `TriPi_LIBRARY_DIR`, `TriPi_SHADER_DIR`, `TriPi_RECIPE_DIR`, `TriPi_VERSION`, and `TriPi_SOVERSION`.

```cmake
cmake_minimum_required(VERSION 3.16)
project(my_tripi_app LANGUAGES C)

find_package(TriPi 2.0 REQUIRED CONFIG)
# Optional: require additional components explicitly:
# find_package(TriPi 2.0 REQUIRED CONFIG COMPONENTS engine runtime_int v4 npu cix)

add_executable(my_tripi_app main.c)
target_link_libraries(my_tripi_app PRIVATE TriPi::engine)
```

Build the bundled example consumer against a staged prefix:

```bash
cmake -S packaging/example_consumer -B /tmp/build-consumer \
    -DCMAKE_PREFIX_PATH=/opt/tripi \
    -DTRIPI_EXAMPLE_BUILD_PKGCONFIG=ON
cmake --build /tmp/build-consumer
/tmp/build-consumer/tripi_consumer_cmake
/tmp/build-consumer/tripi_consumer_pkgconfig
```

---

## 4. Packaging: Debian `.deb` and Relocatable Release Tarball

### 4.1 Debian `arm64` Package (`make deb`)

On a CIX P1 ARM64 system:

```bash
make -j8 WERROR=1
make deb
# Outputs:
#   dist/tripi_<VERSION>_arm64.deb
#   dist/tripi_<VERSION>_arm64.deb.sha256
```

`packaging/build_deb.sh` stages into a temporary `DESTDIR` using `VERSION` and `PREFIX=/usr`, derives runtime `Depends:` from staged ELF binaries via `dpkg-shlibdeps` (falling back cleanly to `readelf -d` on minimal/non-Debian environments), and separates optional runtime-loaded hardware libraries so headless CPU-only installs remain clean:

- **`Depends:`** — derived ELF runtime libraries (e.g., `libc6`, `liburing2` when built with `<liburing.h>`); self-dependencies on `libtripi_*` are excluded.
- **`Recommends:`** — `libvulkan1, mesa-vulkan-drivers` (Mali-G720 PanVK Vulkan 1.3 backend loaded at runtime by `libtripi_cix.so.1` / `libtripi_vision.so.1`).
- **`Suggests:`** — `vulkan-tools` (diagnostic utilities). The CIX Sky1 zero-copy Zhouyi V3 NPU kernel driver (`/dev/aipu`), Linlon VPU (`/dev/video0`), and optional `libmongreldb.so` are host/kernel components documented separately in the [CIX P1 OS, Driver & Hardware Setup Guide](ORANGEPI6PLUS_SETUP.md).

On minimal distributions without `dpkg-deb`, `packaging/build_deb.sh` automatically falls back to pure-POSIX `ar` + `tar` assembly (also selectable via `--force-posix-ar`).

Install, upgrade, or remove the `.deb`:

```bash
# Verify checksum and inspect package metadata/contents:
(cd dist && sha256sum -c tripi_*_arm64.deb.sha256)
dpkg-deb -I dist/tripi_*_arm64.deb
dpkg-deb -c dist/tripi_*_arm64.deb

# Install or upgrade (preserves /etc/tripi/server.env conffile):
sudo apt install ./dist/tripi_*_arm64.deb

# Remove (keeps /etc/tripi/server.env) or purge completely:
sudo dpkg -r tripi
sudo dpkg -P tripi
```

### 4.2 Relocatable Release Tarball (`make package`)

```bash
make -j8 WERROR=1
make package
# Outputs:
#   dist/tripi-<VERSION>-aarch64.tar.gz
#   dist/tripi-<VERSION>-aarch64.tar.gz.sha256
```

Verify and unpack into any directory:

```bash
(cd dist && sha256sum -c tripi-*-aarch64.tar.gz.sha256)
tar -xzf dist/tripi-*-aarch64.tar.gz -C /opt
export PKG_CONFIG_PATH="/opt/tripi-1.17.1-aarch64/lib/pkgconfig"
```

---

## 5. Safe Native `systemd` Service (`tripi-server.service`)

[`packaging/tripi-server.service`](../packaging/tripi-server.service) runs `tripi-server` under a dedicated least-privileged system account (`tripi:tripi`) with managed state (`/var/lib/tripi` via `StateDirectory=tripi`) and configuration (`/etc/tripi` via `ConfigurationDirectory=tripi`).

### 5.1 Configuration (`/etc/tripi/server.env`)

Edit `/etc/tripi/server.env` (copied from [`packaging/tripi-server.env.example`](../packaging/tripi-server.env.example)):

```bash
TRIPI_HOST=127.0.0.1
TRIPI_PORT=8000
TRIPI_SHUTDOWN_GRACE_MS=30000
TRIPI_MODEL_ARGS="--model /var/lib/tripi/models/model.gguf"
TRIPI_EXTRA_ARGS="--cpu-only --max-body-mb 32"
```

- **Loopback default:** `TRIPI_HOST=127.0.0.1` binds only to localhost. Before binding to a non-loopback address, configure scoped authentication (`--auth-config /etc/tripi/auth.json`, mode `0640 root:tripi`; see [`docs/AUTH_AND_SECURITY.md`](AUTH_AND_SECURITY.md)) and TLS termination.
- **Explicit model argument:** `TRIPI_MODEL_ARGS` must specify `--model <path>` (or `--models /etc/tripi/models.json` for catalog serving). Missing or invalid CLI arguments exit with status `2`, which `RestartPreventExitStatus=2 SIGKILL` excludes from crash-loop restarts.

### 5.2 Opt-In Hardware Accelerator Device Grants (Never Root)

By default, `tripi-server.service` sets `CapabilityBoundingSet=` (zero capabilities), `NoNewPrivileges=yes`, `ProtectSystem=strict`, `ProtectKernelTunables=yes`, and `DevicePolicy=closed` (denying hardware device access until explicitly granted).

To enable CIX P1 NPU, GPU, and VPU acceleration without granting root:

1. Ensure non-root udev rules are installed for `/dev/aipu`, `/dev/dri/renderD128`, and `/dev/cpu_dma_latency` (see the [CIX P1 OS, Driver & Hardware Setup Guide](ORANGEPI6PLUS_SETUP.md)).
2. Add an opt-in systemd drop-in override:

   ```bash
   sudo systemctl edit tripi-server.service
   ```

   ```ini
   [Service]
   # Grant only the required CIX P1 accelerator device nodes:
   DeviceAllow=/dev/aipu rw
   DeviceAllow=/dev/dri/renderD128 rw
   DeviceAllow=/dev/video0 rw
   DeviceAllow=/dev/cpu_dma_latency rw
   # Optional: grant read-only access to an external models volume:
   # ReadOnlyPaths=/srv/models
   ```

3. Remove `--cpu-only` from `TRIPI_EXTRA_ARGS` in `/etc/tripi/server.env`, reload, and restart:

   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now tripi-server.service
   ```

### 5.3 CRITICAL CIX P1 Board Safety Guarantees

`packaging/tripi-server.service` enforces every CIX P1 board-safety invariant at the service-manager level:

| Directive | Configured Value | Safety Purpose |
| :--- | :--- | :--- |
| `KillMode` | `control-group` | Tracks all child/worker processes in the unit cgroup; combined with `SendSIGKILL=no`, prevents systemd from spawning a duplicate service owner if an old process remains alive after stop timeout |
| `KillSignal` | `SIGTERM` | Initiates `tripi-server`'s H4 graceful HTTP/SSE/NDJSON drain (`DRAINING` -> `STOPPING`) |
| `FinalKillSignal` | `SIGTERM` | Defense-in-depth: never escalates to `SIGKILL` |
| `SendSIGKILL` | `no` | **Critical:** prevents systemd from sending `SIGKILL` (`kill -9`) to a potentially PanVK/Panthor GPU-active process, avoiding Mali-G720 MCU wedges |
| `TimeoutStopSec` | `45` | Strictly exceeds `--shutdown-grace-ms 30000` (`30 s`) so in-flight requests drain and accelerators tear down cleanly within `15 s` margin |
| `Restart` | `on-failure` | Restarts only on unexpected failure once the cgroup is empty |
| `RestartPreventExitStatus` | `2 SIGKILL` | Prevents restart loops on invalid configuration (exit `2`) or external forced kills (`SIGKILL`) where GPU hardware may require operator inspection |
| `ProtectKernelTunables` | `yes` | Mounts `/sys` read-only inside the service namespace, blocking any writes to `/sys/class/devfreq/*aipu*` |

---

## 6. Safe Start, Probe, Drain, Upgrade & Stop Verification Procedure

Run the following checklist on a **trusted CIX P1 (Sky1 / CD8180)** board after installing the `.deb` package:

### 6.1 Verify Effective Unit Properties

```bash
systemctl cat tripi-server.service
systemctl show -p User,Group,StateDirectory,ConfigurationDirectory,KillMode,KillSignal,FinalKillSignal,SendSIGKILL,TimeoutStopSec,Restart,RestartPreventExitStatus,DevicePolicy,ProtectKernelTunables tripi-server.service
```

Confirm:
- `SendSIGKILL=no`
- `KillMode=control-group`
- `KillSignal=SIGTERM`
- `TimeoutStopSec=45s` (> `TRIPI_SHUTDOWN_GRACE_MS / 1000`)
- `ProtectKernelTunables=yes`

### 6.2 Start & Probe Readiness

```bash
sudo systemctl start tripi-server.service
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
```

`/ready` must return HTTP `200` only after routes, model loading, and scheduler workers are ready (`503` while `STARTING` or `DRAINING`).

### 6.3 Normal & Busy-Stream Graceful Drain Test

1. **Idle stop:** Run `sudo systemctl stop tripi-server.service` and confirm clean exit (`status=0/SUCCESS`) in `journalctl -u tripi-server.service -n 50` with zero `SIGKILL`.
2. **Busy SSE/NDJSON drain:** Start an active streaming generation request against `/v1/chat/completions` (or `/api/generate`), then issue `sudo systemctl stop tripi-server.service` in a second terminal:
   - Confirm new inference requests during drain receive HTTP `503` with `Retry-After: 1` while `/health` remains responsive.
   - Confirm the active stream finishes cleanly within `TRIPI_SHUTDOWN_GRACE_MS` (`30 s`), followed by clean worker join and exit `0` well before `TimeoutStopSec=45`.
3. **Blocked/hung stop safety (controlled test):** In a non-GPU CPU-only test override (or controlled mock), verify that if a process ignores `SIGTERM` past `TimeoutStopSec=45`:
   - `journalctl` records timeout without sending `SIGKILL` (process remains alive rather than wedging the GPU).
   - `systemctl start tripi-server.service` refuses to launch a duplicate owner while the prior process remains in the cgroup (`KillMode=control-group` + `SendSIGKILL=no`).
4. **Upgrade & uninstall:** Re-install the `.deb` via `sudo apt install --reinstall ./dist/tripi_*_arm64.deb`, confirm `/etc/tripi/server.env` is preserved and `prerm` stops the service cleanly via `SIGTERM`, then verify `sudo dpkg -r tripi` removes packaged files cleanly.

### 6.4 Verification Status Record

| Verification Scope | Command | Status | Notes |
| :--- | :--- | :--- | :--- |
| Portable host packaging, dual-prefix C consumers (`pkg-config` + CMake), relocation, `.deb` (`dpkg-deb` + POSIX `ar`), `.tar.gz`, install/uninstall symmetry, and static service safety audit | `make test-packaging-unit` (`bash tests/host/test_packaging_unit.sh`) | `MEASURED` (host x86_64) | Runs without touching `/usr/local`; see `scripts/ci_host_suites.sh` |
| Live CIX P1 ARM64 `.deb` build, install, start, `/ready` probe, busy SSE/NDJSON drain, blocked stop (zero `SIGKILL`, no duplicate restart), upgrade & uninstall | `make -j8 WERROR=1 && make deb && make package` + Section 6.1–6.3 on CIX P1 | **`PENDING`** | Must be executed on trusted CIX P1 (Sky1 / CD8180) hardware and recorded using the `PENDING \| FAILED \| MEASURED` template in [`docs/CI_AND_TESTING.md`](CI_AND_TESTING.md) |
