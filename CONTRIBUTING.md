# Contributing to TriPi CIX P1 Engine

Thank you for your interest in contributing to **TriPi CIX P1 Engine**!

TriPi is a C11 and Vulkan SPIR-V inference engine built for CIX P1 (Sky1 / CD8180) hardware.

## Critical CIX P1 (Sky1) Hardware Safety Rules

Before testing changes on CIX P1 / Sky1 Linux hardware, follow these mandatory hardware safety rules:

1. **NEVER write to Zhouyi NPU devfreq sysfs** (`/sys/class/devfreq/*aipu*` or `14260000.aipu/devfreq`). Firmware boots the Zhouyi V3 NPU at full clock automatically; writing NPU devfreq nodes can trigger an SCMI fault or hang the SoC.
2. **NEVER `SIGKILL` (`kill -9`) a process actively using the Mali-G720 GPU** (`panvk` / `panthor`). Force-killing mid-submission can wedge the Panthor MCU scheduler until reboot. Always stop CLI runs and servers cleanly with `SIGINT` (`Ctrl+C`) or `SIGTERM`.
3. **Serialize NPU and GPU benchmark workloads:** Never run two `/dev/aipu` or PanVK processes concurrently during benchmarking.

## Local Development Setup

```bash
# 1. Inspect toolchain and CIX P1 hardware devices
./scripts/install.sh --check-only

# 2. Build all native libraries, SPIR-V shaders, and C11 binaries + run tests
./scripts/install.sh

# 3. Run the test suite directly (optional FILTER=<substring>, strict-board, or ASan/UBSan)
make test
make strict-test
make sanitize

# 4. Run the native fleet benchmark suite
make bench
```

For full OS setup (udev rules, `aipu.ko`, peak clocks, and troubleshooting), see [docs/ORANGEPI6PLUS_SETUP.md](docs/ORANGEPI6PLUS_SETUP.md). For the full documentation index and contributor/agent verification commands (including all 22 host ASan/UBSan/LSan/TSan suites), see [docs/README.md](docs/README.md) and [AGENTS.md](AGENTS.md).

## Engineering Standards for Pull Requests

- **Native C11 / GLSL / POSIX shell codebase:** All inference, serving, packing, testing, and benchmarking code lives in C11 (`csrc/` and `tests/`), GLSL compute shaders (`shaders/`), and POSIX shell utilities (`scripts/`), plus the zero-dependency Python 3 stdlib stdio MCP bridge (`scripts/tripi_recall_mcp.py`).
- **Zero compiler warnings:** `make clean && make -j8` on CIX P1 (`aarch64` ARMv9.2) must compile with zero warnings under `-Wall -Wextra -Wno-unused-parameter`.
- **Full test parity:** All 22 host sanitizer/TSan suites (see [`AGENTS.md`](AGENTS.md)) and all CIX P1 board tests in `csrc/tripi_test.c` / `tests/*.c` must pass (`make test`, `make strict-test` = `77/77`, and `make sanitize` = `53/53`).
- **Signed commits & clean diffs:** Sign commits and release tags with GPG (`git commit -S`, `git tag -s`) and verify `git diff --check` before pushing.
- **Honest hardware measurement:** Performance optimizations must be backed by real isolated hardware measurements on CIX P1 hardware (`./scripts/perf_mode.sh on`) with verified bit-exact greedy parity. Reject and keep disabled by default any kernel or offload path that regresses end-to-end throughput.
- **No hardcoded user paths or secrets:** Use `TRIPI_MODELS_DIR` / `TRIPI_MONGRELDB_LIB` and CLI arguments rather than machine-specific paths or hostnames.
- **Keep hot kernels focused:** Preserve existing register blocking, reduction ordering, and explicit ABI contracts in `csrc/` and `shaders/`.

## Adding a New Model

Every pull request that adds support for a new model (or achieves optimal performance on one) must also update the benchmark scoreboard and model catalog before merge:

- [ ] Add the model's `tripi-bench` target(s) (baseline + optimal accelerated/speculative configs) in [`csrc/tripi_bench.c`](csrc/tripi_bench.c).
- [ ] Run the target(s) on CIX P1 hardware (`./scripts/perf_mode.sh on`, then `./scripts/perf_mode.sh off`) and merge the live JSON results into [`bench/scoreboard.json`](bench/scoreboard.json) (keeping `total_models` and `total_targets` synchronized).
- [ ] Add `docs/models/<slug>.md` using the 4-section template (`At-a-Glance Card`, `Optimal Setup & Commands`, `Mode & Speed Trade-Offs` pulled from `bench/scoreboard.json`, and `Model-Specific Notes & Gotchas`).
- [ ] Add a corresponding index row with a clickable link in [`docs/models/README.md`](docs/models/README.md).
- [ ] Add or update the model's row in [`README.md`](README.md) and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) with a clickable link to `docs/models/<slug>.md`.

## License

By submitting a contribution, you agree that your contribution will be licensed under the [Apache License 2.0](LICENSE).
