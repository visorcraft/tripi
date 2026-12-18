# Contributing to TriPi CIX P1 Engine

Thank you for your interest in contributing to **TriPi CIX P1 Engine**!

TriPi is a 100% Pure-C11 + Vulkan SPIR-V inference engine built specifically for CIX P1 hardware (such as the Orange Pi 6 Plus).

## Critical Orange Pi 6 Plus / CIX P1 Board Safety Rules

Before testing changes on CIX P1 / Sky1 Linux hardware, follow these mandatory hardware safety rules:

1. **NEVER write to Zhouyi NPU devfreq sysfs** (`/sys/class/devfreq/*aipu*` or `14260000.aipu/devfreq`). Firmware boots the Zhouyi V3 NPU at full clock automatically; writing NPU devfreq nodes can trigger an SCMI fault or hang the SoC.
2. **NEVER `SIGKILL` (`kill -9`) a process actively using the Mali-G720 GPU** (`panvk` / `panthor`). Force-killing mid-submission can wedge the Panthor MCU scheduler until reboot. Always stop CLI runs and servers cleanly with `SIGINT` (`Ctrl+C`) or `SIGTERM`.
3. **Serialize NPU and GPU benchmark workloads:** Never run two `/dev/aipu` or PanVK processes concurrently during benchmarking.

## Local Development Setup

```bash
# 1. Inspect toolchain and CIX P1 hardware devices
./scripts/install.sh --check-only

# 2. Build all native libraries, SPIR-V shaders, and Pure-C binaries + run tests
./scripts/install.sh

# 3. Run the test suite directly (optional FILTER=<substring>, strict-board, or ASan/UBSan)
make test
make strict-test
make sanitize

# 4. Run the Pure-C fleet benchmark suite
make bench
```

For full OS setup (udev rules, `aipu.ko`, peak clocks, and troubleshooting), see [docs/ORANGEPI6PLUS_SETUP.md](docs/ORANGEPI6PLUS_SETUP.md).

## Engineering Standards for Pull Requests

- **Zero Python runtime or tooling dependencies:** All inference, serving, packing, testing, and benchmarking code lives in C11 (`csrc/` and `tests/`), GLSL compute shaders (`shaders/`), and POSIX shell utilities (`scripts/`).
- **Zero compiler warnings:** `make clean && make -j8` on CIX P1 (`aarch64` ARMv9.2) must compile with zero warnings under `-Wall -Wextra -Wno-unused-parameter`.
- **Full test parity:** All unit, tokenizer, v4 runtime, CRC32C/streaming, MongrelDB recall, inference determinism, and HTTP/SSE server tests in `csrc/tripi_test.c` (runner/registry) and `tests/*.c` (modular test suites) must pass (`make test`, `make strict-test` on a provisioned board, and `make sanitize`).
- **Honest hardware measurement:** Performance optimizations must be backed by real isolated hardware measurements on Orange Pi 6 Plus (`./scripts/perf_mode.sh on`) with verified bit-exact greedy parity. Reject and keep disabled by default any kernel or offload path that regresses end-to-end throughput.
- **No hardcoded user paths or secrets:** Use `TRIPI_MODELS_DIR` / `TRIPI_MONGRELDB_LIB` and CLI arguments rather than machine-specific paths or hostnames.
- **Keep hot kernels focused:** Preserve existing register blocking, reduction ordering, and explicit ABI contracts in `csrc/` and `shaders/`.

## License

By submitting a contribution, you agree that your contribution will be licensed under the [Apache License 2.0](LICENSE).
