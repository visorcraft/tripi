# Security & Hardware Safety Policy

## Reporting a Security Vulnerability

If you discover a security vulnerability in **TriPi CIX P1 Engine** (for example, in the HTTP OpenAI server, GGUF parser, native C/Vulkan/NPU loaders, or multimodal media decoding), please report it privately through GitHub Security Advisories on the `visorcraft/tripi` repository rather than opening a public issue.

Please include:
- A concise description of the issue and affected component (`csrc/tripi_server.c`, `csrc/tripi_gguf.c`, `csrc/tripi_npu.c`, `csrc/tripi_json.c`, etc.).
- Steps to reproduce or a minimal proof of concept.
- Potential impact and any suggested remediation.

## Server Deployment Guidance

- The OpenAI-compatible HTTP server (`./build/tripi-server`) is designed for local or trusted-LAN inference (`--host 127.0.0.1` by default).
- Use `--api-key <secret>` when exposing the server on a LAN, and do not expose server ports directly to the public internet without a reverse proxy enforcing TLS, authentication, and request size limits.
- Only load trusted GGUF checkpoints, `.tstream` bundles, `.tnpu` binary replay bundles, and mmproj files.

## CIX P1 Hardware Safety Advisories

These are known Linux/SoC hazards on CIX P1 (Sky1 / CD8180) systems:
- **Do not write to `/sys/class/devfreq/*aipu*`** (risk of SoC hang).
- **Do not send `SIGKILL` (`kill -9`) to active `panvk`/`panthor` Mali-G720 processes** (risk of GPU scheduler lockup until reboot).
