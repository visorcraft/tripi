#!/usr/bin/env bash
# Safely swap stock armchina_npu module for zero-copy sky1-zhouyi-v3-driver aipu.ko
# Non-persistent across reboots (does not modify /lib/modules), safe for DT-booted 6.19+ kernels.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KO_PATH="${1:-${TRIPI_NPU_KO:-${SCRIPT_DIR}/aipu.ko}}"
DEV_GROUP="${TRIPI_NPU_GROUP:-}"

if [[ ! -f "$KO_PATH" ]]; then
    echo "ERROR: aipu.ko not found at $KO_PATH" >&2
    echo "Usage: $0 [/path/to/aipu.ko]  (or set TRIPI_NPU_KO=/path/to/aipu.ko)" >&2
    exit 1
fi

if lsmod | grep -q '^aipu '; then
    echo "[ok] zero-copy aipu.ko is already loaded."
    ls -la /dev/aipu
    exit 0
fi

# Validate candidate kernel module metadata and vermagic before unloading any active driver.
if command -v modinfo >/dev/null 2>&1; then
    if ! modinfo "$KO_PATH" >/dev/null 2>&1; then
        echo "ERROR: $KO_PATH is not a valid kernel module (modinfo failed)" >&2
        exit 1
    fi
    MOD_VERMAGIC="$(modinfo -F vermagic "$KO_PATH" 2>/dev/null | awk '{print $1}')"
    RUN_UNAME="$(uname -r)"
    if [[ -n "$MOD_VERMAGIC" && "$MOD_VERMAGIC" != "$RUN_UNAME" ]]; then
        echo "ERROR: $KO_PATH vermagic ($MOD_VERMAGIC) does not match running kernel ($RUN_UNAME)" >&2
        exit 1
    fi
fi

HAD_STOCK=0
STOCK_KO=""
ROLLBACK_ARMED=0

rollback_driver() {
    local rc=$?
    if [[ "$ROLLBACK_ARMED" -ne 1 ]]; then
        return "$rc"
    fi
    ROLLBACK_ARMED=0
    echo "ERROR: NPU driver reload failed (exit $rc); attempting rollback..." >&2
    if lsmod | grep -q '^aipu '; then
        sudo rmmod aipu || true
    fi
    if [[ "$HAD_STOCK" -eq 1 ]]; then
        if [[ -n "$STOCK_KO" && -f "$STOCK_KO" ]]; then
            sudo insmod "$STOCK_KO" || true
        else
            sudo modprobe armchina_npu || true
        fi
    fi
    return "$rc"
}
trap rollback_driver EXIT

if lsmod | grep -q '^armchina_npu '; then
    HAD_STOCK=1
    if command -v modinfo >/dev/null 2>&1; then
        STOCK_KO="$(modinfo -n armchina_npu 2>/dev/null || true)"
    fi
    echo "[1/3] Unloading stock armchina_npu..."
    sudo rmmod armchina_npu
fi
ROLLBACK_ARMED=1

echo "[2/3] Loading zero-copy $KO_PATH..."
sudo insmod "$KO_PATH"
sleep 0.3

echo "[3/3] Validating /dev/aipu and setting permissions..."
if [[ ! -c /dev/aipu ]]; then
    echo "ERROR: /dev/aipu character device did not appear after loading $KO_PATH" >&2
    exit 1
fi

if [[ -n "$DEV_GROUP" ]] && getent group "$DEV_GROUP" >/dev/null 2>&1; then
    sudo chgrp "$DEV_GROUP" /dev/aipu
    sudo chmod 0660 /dev/aipu
elif getent group render >/dev/null 2>&1; then
    sudo chgrp render /dev/aipu
    sudo chmod 0660 /dev/aipu
else
    echo "[warn] Neither TRIPI_NPU_GROUP nor 'render' group found; configure a udev rule for /dev/aipu access." >&2
    sudo chmod 0660 /dev/aipu
fi

ROLLBACK_ARMED=0
ls -la /dev/aipu
dmesg | tail -n 12 | grep -i aipu || true
echo "[ok] Zhouyi V3 zero-copy NPU driver active (NOTE: never write to NPU devfreq sysfs!)."
