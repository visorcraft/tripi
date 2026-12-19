#!/usr/bin/env bash
# Toggle CIX P1 (Sky1 / CD8180) peak inference performance mode safely.
# Usage:
#   ./scripts/perf_mode.sh on      # Enable CPU boost (2.2-2.6 GHz), performance gov, Mali-G720 1 GHz lock
#   ./scripts/perf_mode.sh off     # Restore default power-saving schedutil + 72 MHz GPU min_freq
#   ./scripts/perf_mode.sh status  # Show current clocks/governors
#
# NOTE: Never writes to Zhouyi NPU devfreq sysfs (firmware boots NPU at full 1.2 GHz).
# Works with both the device-tree and the ACPI boot (policy and GPU node names differ).
set -euo pipefail

CMD="${1:-status}"
# cpufreq policy names depend on the boot method (device tree vs ACPI), so list them.
POLICIES=()
for _p in /sys/devices/system/cpu/cpufreq/policy*; do
    [[ -d "$_p" ]] && POLICIES+=("$(basename "$_p")")
done

# The Mali GPU devfreq node is named 15000000.gpu on a device-tree boot and by its
# ACPI id (for example CIXH5000:00) otherwise. Match on the node name or its driver.
find_gpu_devfreq() {
    local d n drv
    for d in /sys/class/devfreq/*; do
        [[ -e "$d/min_freq" ]] || continue
        n="$(basename "$d")"
        drv="$(basename "$(readlink -f "$d/device/driver" 2>/dev/null)" 2>/dev/null || true)"
        if [[ "$n" == *.gpu || "$drv" == mali* || "$drv" == panthor* ]]; then
            echo "$d"
            return 0
        fi
    done
    return 1
}
GPU_DEVFREQ="$(find_gpu_devfreq || true)"

# The boost switch is absent or read-only with some cpufreq drivers (for example under ACPI).
set_boost() {
    if [[ -w /sys/devices/system/cpu/cpufreq/boost ]] || [[ ${EUID:-$(id -u)} -ne 0 && -e /sys/devices/system/cpu/cpufreq/boost ]]; then
        echo "$1" | "${SUDO[@]}" tee /sys/devices/system/cpu/cpufreq/boost >/dev/null 2>&1 \
            || echo "note: cpufreq boost not writable on this system; continuing" >&2
    fi
}
SUDO=()
[[ ${EUID:-$(id -u)} -ne 0 ]] && SUDO=(sudo)

show_status() {
    echo "CPU boost: $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo N/A)"
    for p in "${POLICIES[@]}"; do
        d="/sys/devices/system/cpu/cpufreq/$p"
        [[ -d "$d" ]] || continue
        printf "  %-7s (cpus %-4s): gov=%-11s cur=%4d MHz  max=%4d MHz\n" \
            "$p" "$(cat "$d/affected_cpus")" "$(cat "$d/scaling_governor")" \
            "$(( $(cat "$d/scaling_cur_freq") / 1000 ))" "$(( $(cat "$d/scaling_max_freq") / 1000 ))"
    done
    if [[ -n "$GPU_DEVFREQ" && -r "$GPU_DEVFREQ/cur_freq" ]]; then
        printf "  GPU %-16s: gov=%-15s cur=%4d MHz  min=%4d MHz\n" \
            "$(basename "$GPU_DEVFREQ")" \
            "$(cat "$GPU_DEVFREQ/governor")" \
            "$(( $(cat "$GPU_DEVFREQ/cur_freq") / 1000000 ))" \
            "$(( $(cat "$GPU_DEVFREQ/min_freq") / 1000000 ))"
    fi
}

case "$CMD" in
    on)
        set_boost 1
        for p in "${POLICIES[@]}"; do
            [[ -d "/sys/devices/system/cpu/cpufreq/$p" ]] || continue
            echo performance | "${SUDO[@]}" tee "/sys/devices/system/cpu/cpufreq/$p/scaling_governor" >/dev/null
        done
        if [[ -n "$GPU_DEVFREQ" ]]; then
            echo 1000000000 | "${SUDO[@]}" tee "$GPU_DEVFREQ/min_freq" >/dev/null
        fi
        if [[ -e /dev/cpu_dma_latency ]]; then
            "${SUDO[@]}" chmod 666 /dev/cpu_dma_latency
        fi
        echo "[ok] TriPi CIX P1 peak performance mode ENABLED:"
        show_status
        ;;
    off)
        for p in "${POLICIES[@]}"; do
            [[ -d "/sys/devices/system/cpu/cpufreq/$p" ]] || continue
            echo schedutil | "${SUDO[@]}" tee "/sys/devices/system/cpu/cpufreq/$p/scaling_governor" >/dev/null
        done
        set_boost 0
        if [[ -n "$GPU_DEVFREQ" ]]; then
            echo 72000000 | "${SUDO[@]}" tee "$GPU_DEVFREQ/min_freq" >/dev/null
        fi
        if [[ -e /dev/cpu_dma_latency ]]; then
            "${SUDO[@]}" chmod 600 /dev/cpu_dma_latency
        fi
        echo "[ok] TriPi CIX P1 default power-saving mode RESTORED:"
        show_status
        ;;
    status)
        show_status
        ;;
    *)
        echo "Usage: $0 {on|off|status}" >&2
        exit 1
        ;;
esac
