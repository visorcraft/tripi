# TriPi gRPC Gateway (`tools/grpc_gateway/`)

Optional Python `grpcio` HTTP/2 + Protobuf gateway implementing
`tripi.inference.v1.TriPiInferenceService` (`Generate`, `GenerateStream`,
`Embed`, `Health`, `Ready`) in front of `tripi-server` HTTP/1.1 without adding
any gRPC or C++ protobuf dependency to the core C11 TriPi engine.

## Installation (Prebuilt `manylinux_aarch64` / `x86_64` Wheels)

Python **3.12** and **3.13** have prebuilt `manylinux_aarch64` wheels for
`grpcio`, `grpcio-tools`, and `protobuf`, avoiding any C++ compilation on
CIX P1 (Sky1 / CD8180) ARM64 boards:

```bash
uv venv --python 3.12 /tmp/tripi_grpc_venv
uv pip install --python /tmp/tripi_grpc_venv/bin/python --only-binary=:all: ./tools/grpc_gateway
```

> Do **not** commit a `.venv` directory into the repository.

## Running the HTTP/2 gRPC Server

```bash
# Plaintext loopback HTTP/2 gRPC server -> tripi-server on 127.0.0.1:8080
/tmp/tripi_grpc_venv/bin/python tools/grpc_gateway/gateway.py \
    --upstream http://127.0.0.1:8080 \
    --listen-host 127.0.0.1 \
    --listen-port 50051

# TLS or mTLS HTTP/2 gRPC server
/tmp/tripi_grpc_venv/bin/python tools/grpc_gateway/gateway.py \
    --upstream https://127.0.0.1:8443 \
    --ca-file /path/to/upstream-ca.pem \
    --server-cert /path/to/server.crt \
    --server-key /path/to/server.key \
    --client-ca /path/to/client-ca.pem \
    --require-client-cert
```

## Protobuf Codegen & Sync Verification

Regenerate `tripi_inference_pb2.py` and `tripi_inference_pb2_grpc.py` after
updating `tripi_inference.proto`:

```bash
/tmp/tripi_grpc_venv/bin/python -m grpc_tools.protoc \
    -I tools/grpc_gateway \
    --python_out=tools/grpc_gateway \
    --grpc_python_out=tools/grpc_gateway \
    tools/grpc_gateway/tripi_inference.proto
```

Verify that committed stubs match `tripi_inference.proto` (CI check):

```bash
/tmp/tripi_grpc_venv/bin/python tools/grpc_gateway/gateway.py --check-proto-sync
```

## Testing

```bash
# Stdlib-only self-test (also invoked by `make test-tls-unit`)
python3 tools/grpc_gateway/gateway.py --dry-run
python3 tools/grpc_gateway/gateway.py --self-test

# Full real grpcio HTTP/2 + Protobuf + TLS/mTLS E2E suite
/tmp/tripi_grpc_venv/bin/python tests/host/test_grpc_gateway_e2e.py
```
