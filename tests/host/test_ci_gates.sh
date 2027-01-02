#!/usr/bin/env bash
# tests/host/test_ci_gates.sh - Negative & safety self-tests for TriPi CI gates.
#
# Proves that the portable CI gates FAIL on:
#   1. Missing host test target in Makefile / mk/host_tests.mk or missing Section-9 program
#   2. Unintended symbol export across ALL 8 csrc/exports/*.map files (wildcard in engine,
#      runtime_int, or v4 map, leaked internal symbol in engine map, empty version node, bare
#      catch-all '*' in any map, *_for_test, tripi_eng_*, missing local: *;, missing map file)
#   3. Compiler error & -Werror diagnostic under scripts/ci_crosscheck.sh, plus Makefile
#      WERROR=1 immediate-expansion wiring into CFLAGS, SAN_FLAGS, PROV_CFLAGS, and stamps
#   4. Empty board test filter selection in csrc/tripi_test.c (--filter nonexistent)
#   5. Safe server teardown contract (SIGTERM -> bounded grace -> SIGINT -> bounded second wait
#      -> on hang report PID, set g_board_unsafe, leave process running without SIGKILL, and
#      stop remaining dependent tests in csrc/tripi_test.c)
#   6. Static audit confirming zero SIGKILL / kill -9 against server/GPU processes in tests/ & scripts/
#   7. VERSION synchronization and TRIPI_MODELS_DIR=/nonexistent locality to anima_dit_unit
#   8. --require-shaders (glslc + glslangValidator fallback, missing compiler hard-fail, broken shader fail)
#   9. --cross-link (AArch64 DSO & binary cross-link, unresolved symbol fail, empty export map fail)
#  10. --check-reachability (production allowlist pass, empty allowlist fail, new dead .o fail,
#      new phantom kCanonicalRoutes[] route fail, invalid allowlist phase tag fail)
#  11. scripts/ci_check_docs.py doc-sync gate (positive real repo pass + negative: injected
#      internal hostname, LiteRT-LM mismatch, and manifest-count drift)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CC="${CC:-gcc}"
TMP="$(mktemp -d /tmp/tripi_ci_gates.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0

pass() {
    PASS=$((PASS + 1))
    printf '  [PASS] %s\n' "$1"
}

fail() {
    FAIL=$((FAIL + 1))
    printf '  [FAIL] %s\n' "$1" >&2
}

echo "=== TriPi CI Gate Negative & Safety Self-Tests ==="

# ---------------------------------------------------------------------------
# 1. Manifest completeness (positive + negative: missing test target & Section-9 program)
# ---------------------------------------------------------------------------
if bash "$ROOT/scripts/ci_host_suites.sh" --check-manifest-only >/dev/null 2>&1; then
    pass "1a. Real Makefile (+ mk/*.mk) + host manifest check passes"
else
    fail "1a. Real Makefile (+ mk/*.mk) + host manifest check unexpectedly failed"
fi

mkdir -p "$TMP/mk_missing_test"
cp "$ROOT/Makefile" "$TMP/mk_missing_test/Makefile"
if [[ -d "$ROOT/mk" ]]; then
    cp -r "$ROOT/mk" "$TMP/mk_missing_test/mk"
fi
for mf in "$TMP/mk_missing_test/Makefile" "$TMP/mk_missing_test/mk/"*.mk; do
    [[ -f "$mf" ]] || continue
    awk '
        /^test-mkkv-unit:/ { skip=1; next }
        skip && /^\t/ { next }
        skip { skip=0 }
        { print }
    ' "$mf" > "${mf}.tmp" && mv "${mf}.tmp" "$mf"
done

if bash "$ROOT/scripts/ci_host_suites.sh" --check-manifest-only --makefile "$TMP/mk_missing_test/Makefile" >"$TMP/neg1b.log" 2>&1; then
    fail "1b. Missing Make test target was NOT rejected"
else
    if grep -q "test-mkkv-unit" "$TMP/neg1b.log"; then
        pass "1b. Missing Make test target cleanly detected and rejected"
    else
        fail "1b. Failed but did not name missing target test-mkkv-unit"
    fi
fi

grep -v 'test_ideogram4' "$ROOT/tests/host/run_section9_models.sh" > "$TMP/run_s9.missing.sh"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-manifest-only --section9-script "$TMP/run_s9.missing.sh" >"$TMP/neg1c.log" 2>&1; then
    fail "1c. Missing Section-9 program was NOT rejected"
else
    if grep -q "test_ideogram4" "$TMP/neg1c.log"; then
        pass "1c. Missing Section-9 program cleanly detected and rejected"
    else
        fail "1c. Failed but did not name missing test_ideogram4"
    fi
fi

# ---------------------------------------------------------------------------
# 2. Explicit 8-map export contract (positive + negative across engine, runtime_int, v4 & companion maps)
# ---------------------------------------------------------------------------
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports >"$TMP/pos2a.log" 2>&1 \
    && grep -q "8/8 export maps" "$TMP/pos2a.log"; then
    pass "2a. Production 8/8 csrc/exports/*.map files pass export contract"
else
    cat "$TMP/pos2a.log" >&2 || true
    fail "2a. Production 8/8 csrc/exports/*.map files failed export contract"
fi

sed 's/tripi_abi_free;/tripi_*;/' "$ROOT/csrc/exports/libtripi_engine.map" > "$TMP/map.wildcard"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/map.wildcard" >"$TMP/neg2b.log" 2>&1; then
    fail "2b. Wildcard in global: of libtripi_engine.map was NOT rejected"
else
    pass "2b. Wildcard in global: of libtripi_engine.map rejected"
fi

sed 's/tripi_abi_free;/tripi_abi_free;\n        tripi_leak_for_test;/' "$ROOT/csrc/exports/libtripi_engine.map" > "$TMP/map.fortest"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/map.fortest" >"$TMP/neg2c.log" 2>&1; then
    fail "2c. *_for_test export in libtripi_engine.map was NOT rejected"
else
    pass "2c. *_for_test export in libtripi_engine.map rejected"
fi

sed 's/tripi_abi_free;/tripi_abi_free;\n        tripi_eng_internal_leak;/' "$ROOT/csrc/exports/libtripi_engine.map" > "$TMP/map.eng"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/map.eng" >"$TMP/neg2d.log" 2>&1; then
    fail "2d. tripi_eng_* internal export in libtripi_engine.map was NOT rejected"
else
    pass "2d. tripi_eng_* internal export in libtripi_engine.map rejected"
fi

grep -v 'local:' "$ROOT/csrc/exports/libtripi_engine.map" | grep -v '\*;' > "$TMP/map.nolocal"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/map.nolocal" >"$TMP/neg2e.log" 2>&1; then
    fail "2e. Missing local: *; hiding rule in libtripi_engine.map was NOT rejected"
else
    pass "2e. Missing local: *; hiding rule in libtripi_engine.map rejected"
fi

cat "$ROOT/csrc/exports/libtripi_engine.map" > "$TMP/map.v11_leak"
cat >> "$TMP/map.v11_leak" <<'EOF'
TRIPI_ENGINE_1.1 {
    global:
        tripi_eng_leaked_in_v11;
} TRIPI_ENGINE_1.0;
EOF
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/map.v11_leak" >"$TMP/neg2f.log" 2>&1; then
    fail "2f. Unintended export in secondary version node (TRIPI_ENGINE_1.1) was NOT rejected"
else
    pass "2f. Unintended export in secondary version node (TRIPI_ENGINE_1.1) rejected"
fi

# Non-engine map negative tests (all 8 csrc/exports/*.map audit)
cat > "$TMP/libtripi_npu.nolocal.map" <<'EOF'
{
    global:
        tripi_npu_*;
};
EOF
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/libtripi_npu.nolocal.map" >"$TMP/neg2g.log" 2>&1; then
    fail "2g. Missing local: *; in non-engine map (libtripi_npu.map) was NOT rejected"
else
    pass "2g. Missing local: *; in non-engine map rejected"
fi

sed 's/tripi_v4_abi_version;/tripi_v4_abi_version;\n        tripi_v4_probe_for_test;/' "$ROOT/csrc/exports/libtripi_v4.map" > "$TMP/libtripi_v4.fortest.map"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/libtripi_v4.fortest.map" >"$TMP/neg2h.log" 2>&1; then
    fail "2h. *_for_test export in non-engine map (libtripi_v4.map) was NOT rejected"
else
    pass "2h. *_for_test export in non-engine map rejected"
fi

sed 's/tripi_npu_\*;/tripi_npu_*;\n        tripi_eng_secret;/' "$ROOT/csrc/exports/libtripi_npu.map" > "$TMP/libtripi_npu.eng.map"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/libtripi_npu.eng.map" >"$TMP/neg2i.log" 2>&1; then
    fail "2i. tripi_eng_* leak in non-engine map (libtripi_npu.map) was NOT rejected"
else
    pass "2i. tripi_eng_* leak in non-engine map rejected"
fi

cat > "$TMP/libtripi_cix.catchall.map" <<'EOF'
{
    global:
        *;
    local:
        *;
};
EOF
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/libtripi_cix.catchall.map" >"$TMP/neg2j.log" 2>&1; then
    fail "2j. Bare catch-all global: *; in non-engine map was NOT rejected"
else
    pass "2j. Bare catch-all global: *; in non-engine map rejected"
fi

mkdir -p "$TMP/exports_missing_one"
cp "$ROOT/csrc/exports/"*.map "$TMP/exports_missing_one/"
rm -f "$TMP/exports_missing_one/libtripi_vpu.map"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/exports_missing_one" >"$TMP/neg2k.log" 2>&1; then
    fail "2k. Missing map file for Makefile LIB_NAMES entry was NOT rejected"
else
    if grep -q "libtripi_vpu.map" "$TMP/neg2k.log"; then
        pass "2k. Missing map file for Makefile LIB_NAMES entry cleanly detected and rejected"
    else
        fail "2k. Failed but did not name missing libtripi_vpu.map"
    fi
fi

# 2l. Negative: internal runtime symbol leaked into public libtripi_engine.map must be rejected
sed 's/tripi_abi_free;/tripi_abi_free;\n        tripi_config_runtime_default;/' "$ROOT/csrc/exports/libtripi_engine.map" > "$TMP/libtripi_engine.internal_leak.map"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/libtripi_engine.internal_leak.map" >"$TMP/neg2l.log" 2>&1; then
    fail "2l. Internal symbol leaked into libtripi_engine.map was NOT rejected"
else
    if grep -q "tripi_config_runtime_default" "$TMP/neg2l.log"; then
        pass "2l. Internal runtime symbol leaked into libtripi_engine.map cleanly rejected"
    else
        fail "2l. Failed without naming leaked symbol tripi_config_runtime_default"
    fi
fi

# 2m. Negative: wildcard in libtripi_runtime_int.map must be rejected
sed 's/tripi_config_runtime_default;/tripi_config_*;/' "$ROOT/csrc/exports/libtripi_runtime_int.map" > "$TMP/libtripi_runtime_int.wildcard.map"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/libtripi_runtime_int.wildcard.map" >"$TMP/neg2m.log" 2>&1; then
    fail "2m. Wildcard in global: of libtripi_runtime_int.map was NOT rejected"
else
    pass "2m. Wildcard in global: of libtripi_runtime_int.map rejected"
fi

# 2n. Negative: empty TRIPI_ENGINE_1.3 version node in libtripi_engine.map must be rejected
cat "$ROOT/csrc/exports/libtripi_engine.map" > "$TMP/libtripi_engine.empty_v13.map"
cat >> "$TMP/libtripi_engine.empty_v13.map" <<'EOF'
TRIPI_ENGINE_1.3 {
    global:
} TRIPI_ENGINE_1.2;
EOF
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/libtripi_engine.empty_v13.map" >"$TMP/neg2n.log" 2>&1; then
    fail "2n. Empty TRIPI_ENGINE_1.3 version node in libtripi_engine.map was NOT rejected"
else
    pass "2n. Empty TRIPI_ENGINE_1.3 version node in libtripi_engine.map rejected"
fi

# 2o. Negative: wildcard in global: of libtripi_v4.map must be rejected
sed 's/tripi_v4_abi_version;/tripi_v4_*;/' "$ROOT/csrc/exports/libtripi_v4.map" > "$TMP/libtripi_v4.wildcard.map"
if bash "$ROOT/scripts/ci_host_suites.sh" --check-exports "$TMP/libtripi_v4.wildcard.map" >"$TMP/neg2o.log" 2>&1; then
    fail "2o. Wildcard in global: of libtripi_v4.map was NOT rejected"
else
    pass "2o. Wildcard in global: of libtripi_v4.map rejected"
fi

# ---------------------------------------------------------------------------
# 3. Compiler diagnostic detection (ci_crosscheck.sh + Makefile WERROR=1 stamps)
# ---------------------------------------------------------------------------
cat > "$TMP/good_tu.c" <<'EOF'
int tripi_gate_good_fn(int x) { return x + 1; }
EOF
cat > "$TMP/err_tu.c" <<'EOF'
int tripi_gate_err_fn(void) { return nonexistent_identifier_xyz; }
EOF
cat > "$TMP/warn_tu.c" <<'EOF'
int tripi_gate_warn_fn(void) { int unused_local = 42; return 0; }
EOF

if bash "$ROOT/scripts/ci_crosscheck.sh" --only-file "$TMP/good_tu.c" >/dev/null 2>&1; then
    pass "3a. ci_crosscheck.sh accepts clean AArch64 translation unit"
else
    fail "3a. ci_crosscheck.sh failed on clean C file"
fi

if bash "$ROOT/scripts/ci_crosscheck.sh" --only-file "$TMP/err_tu.c" >"$TMP/neg3b.log" 2>&1; then
    fail "3b. ci_crosscheck.sh did NOT fail on compiler error"
else
    pass "3b. ci_crosscheck.sh fails on compiler error"
fi

if bash "$ROOT/scripts/ci_crosscheck.sh" --werror --only-file "$TMP/warn_tu.c" >"$TMP/neg3c.log" 2>&1; then
    fail "3c. ci_crosscheck.sh --werror did NOT fail on compiler warning"
else
    pass "3c. ci_crosscheck.sh --werror fails on compiler warning diagnostic"
fi

if bash "$ROOT/scripts/ci_crosscheck.sh" --changed csrc/tripi_nh_quant.inc >"$TMP/pos3inc.log" 2>&1 \
    && grep -q "1 affected TUs" "$TMP/pos3inc.log" \
    && grep -q "Compiled : 1/1 C translation units OK" "$TMP/pos3inc.log"; then
    pass "3c2. ci_crosscheck.sh --changed expands .inc dependency to parent TU (tripi_nh_quant.inc -> tripi_nemotron_h.c)"
else
    fail "3c2. ci_crosscheck.sh --changed .inc expansion check failed"
fi

# Verify `make -n` dry-run writes ZERO stamp files or build directories
DRY_B="$TMP/dry_b"
DRY_BS="$TMP/dry_bs"
make -C "$ROOT" -n BUILD="$DRY_B" BUILD_SAN="$DRY_BS" WERROR=1 "$DRY_BS/tripi-test-san" >/dev/null 2>&1 || true
if [[ -e "$DRY_B" || -e "$DRY_BS" ]]; then
    fail "3d0. make -n dry-run unexpectedly created files/directories under BUILD/BUILD_SAN"
else
    pass "3d0. make -n dry-run creates zero stamp files or build directories"
fi

# Verify Makefile WERROR=1 immediate expansion BEFORE stamps (building stamp targets directly in isolated $TMP)
make -C "$ROOT" BUILD="$TMP/b0" BUILD_SAN="$TMP/bs0" WERROR=0 \
    "$TMP/b0/obj/.cflags.stamp" "$TMP/bs0/obj/.sanflags.stamp" >/dev/null 2>&1
make -C "$ROOT" BUILD="$TMP/b1" BUILD_SAN="$TMP/bs1" WERROR=1 \
    "$TMP/b1/obj/.cflags.stamp" "$TMP/b1/obj_pic/.picflags.stamp" "$TMP/b1/obj/.prov.stamp" \
    "$TMP/bs1/obj/.sanflags.stamp" "$TMP/bs1/obj_pic/.sanpicflags.stamp" >/dev/null 2>&1

W0_OK=1
grep -q -- '-Werror' "$TMP/b0/obj/.cflags.stamp" 2>/dev/null && W0_OK=0
grep -q -- '-Werror' "$TMP/bs0/obj/.sanflags.stamp" 2>/dev/null && W0_OK=0

W1_OK=1
for stf in \
    "$TMP/b1/obj/.cflags.stamp" \
    "$TMP/b1/obj_pic/.picflags.stamp" \
    "$TMP/b1/obj/.prov.stamp" \
    "$TMP/bs1/obj/.sanflags.stamp" \
    "$TMP/bs1/obj_pic/.sanpicflags.stamp"; do
    if ! grep -q -- '-Werror' "$stf" 2>/dev/null; then
        echo "missing -Werror in $stf" >&2
        W1_OK=0
    fi
done

if [[ "$W0_OK" -eq 1 && "$W1_OK" -eq 1 ]]; then
    pass "3d. Makefile WERROR=0/1 wires -Werror before immediate expansion into CFLAGS, SAN_FLAGS, and all 5 stamps"
else
    fail "3d. Makefile WERROR=1 stamp expansion check failed (W0_OK=$W0_OK W1_OK=$W1_OK)"
fi

# ---------------------------------------------------------------------------
# 4 & 5. Real csrc/tripi_test.c: empty board filter fails + safe server teardown
#        (TERM -> INT -> hung PID left running, g_board_unsafe stops dependent tests, never SIGKILL)
# ---------------------------------------------------------------------------
python3 - "$ROOT" "$TMP/tripi_test_stubs.c" <<'PYEOF'
import re, sys
root, out_c = sys.argv[1], sys.argv[2]
with open(f"{root}/csrc/tripi_test.c", "r", encoding="utf-8") as f:
    src = f.read()
m = re.search(r"TestCase\s+suite\[\]\s*=\s*\{(.*?)\};", src, re.S)
fns = sorted(set(re.findall(r'\{\s*"[^"]+"\s*,\s*([a-zA-Z0-9_]+)\s*\}', m.group(1))))

with open(out_c, "w", encoding="utf-8") as out:
    out.write('''#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "tripi_v4.h"
#include "test_harness.h"

uint32_t tripi_v4_abi_version(void) {
    return TRIPI_V4_ABI_VERSION;
}

static volatile sig_atomic_t g_got_sig = 0;
static void noop_sig(int sig) { (void)sig; g_got_sig = 1; }

/* Behavior-controlled teardown test cases driven by TRIPI_GATE_TEST_MODE:
 *   term_ok  : child exits 0 on SIGTERM
 *   int_ok   : child ignores SIGTERM, exits 0 on SIGINT
 *   hang_safe: child ignores BOTH SIGTERM and SIGINT until parent closes control pipe
 *              after verifying g_board_unsafe stopped subsequent test cases and child stayed alive. */
static int g_second_case_ran = 0;
static int g_ctrl_wfd = -1;
static pid_t g_hung_pid = -1;

static void cleanup_hung_child_on_exit(void) {
    if (g_ctrl_wfd >= 0) {
        close(g_ctrl_wfd);
        g_ctrl_wfd = -1;
    }
    if (g_hung_pid > 0) {
        int st = 0;
        for (int i = 0; i < 40; i++) {
            if (waitpid(g_hung_pid, &st, WNOHANG) == g_hung_pid) break;
            usleep(25000);
        }
    }
}

int test_json(void) {
    const char *mode = getenv("TRIPI_GATE_TEST_MODE");
    if (!mode || !mode[0]) return 0;

    if (strcmp(mode, "term_ok") == 0) {
        int ready_pipe[2];
        if (pipe(ready_pipe) != 0) return -1;
        pid_t pid = fork();
        if (pid < 0) return -1;
        if (pid == 0) {
            close(ready_pipe[0]);
            g_got_sig = 0;
            sigset_t mask, oldmask;
            sigemptyset(&mask);
            sigaddset(&mask, SIGTERM);
            sigprocmask(SIG_BLOCK, &mask, &oldmask);
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = noop_sig;
            sigaction(SIGTERM, &sa, NULL);
            char c = 'R';
            ssize_t wn = write(ready_pipe[1], &c, 1); (void)wn;
            close(ready_pipe[1]);
            while (!g_got_sig) {
                sigsuspend(&oldmask);
            }
            _exit(0);
        }
        close(ready_pipe[1]);
        char c = 0;
        ssize_t rn = read(ready_pipe[0], &c, 1); (void)rn;
        close(ready_pipe[0]);
        int st = 0;
        double ms = 0.0;
        int rc = test_stop_server_safe(pid, "mock-term-ok", 1000, 500, &st, &ms);
        return (rc == 0 && !g_board_unsafe) ? 0 : -1;
    }

    if (strcmp(mode, "int_ok") == 0) {
        int ready_pipe[2];
        if (pipe(ready_pipe) != 0) return -1;
        pid_t pid = fork();
        if (pid < 0) return -1;
        if (pid == 0) {
            close(ready_pipe[0]);
            g_got_sig = 0;
            signal(SIGTERM, SIG_IGN);
            sigset_t mask, oldmask;
            sigemptyset(&mask);
            sigaddset(&mask, SIGINT);
            sigprocmask(SIG_BLOCK, &mask, &oldmask);
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = noop_sig;
            sigaction(SIGINT, &sa, NULL);
            char c = 'R';
            ssize_t wn = write(ready_pipe[1], &c, 1); (void)wn;
            close(ready_pipe[1]);
            while (!g_got_sig) {
                sigsuspend(&oldmask);
            }
            _exit(0);
        }
        close(ready_pipe[1]);
        char c = 0;
        ssize_t rn = read(ready_pipe[0], &c, 1); (void)rn;
        close(ready_pipe[0]);
        int st = 0;
        int rc = test_stop_server_safe(pid, "mock-int-ok", 150, 1000, &st, NULL);
        return (rc == 0 && !g_board_unsafe) ? 0 : -1;
    }

    if (strcmp(mode, "hang_safe") == 0) {
        int ready_pipe[2], ctrl_pipe[2];
        if (pipe(ready_pipe) != 0 || pipe(ctrl_pipe) != 0) return -1;
        pid_t pid = fork();
        if (pid < 0) return -1;
        if (pid == 0) {
            close(ready_pipe[0]);
            close(ctrl_pipe[1]);
            signal(SIGTERM, SIG_IGN);
            signal(SIGINT, SIG_IGN);
            char c = 'R';
            ssize_t wn = write(ready_pipe[1], &c, 1); (void)wn;
            close(ready_pipe[1]);
            /* Wait until parent closes ctrl_pipe[1] on clean host harness exit */
            char b = 0;
            while (read(ctrl_pipe[0], &b, 1) < 0 && errno == EINTR) {}
            close(ctrl_pipe[0]);
            _exit(0);
        }
        close(ready_pipe[1]);
        close(ctrl_pipe[0]);
        char c = 0;
        ssize_t rn = read(ready_pipe[0], &c, 1); (void)rn;
        close(ready_pipe[0]);

        g_ctrl_wfd = ctrl_pipe[1];
        g_hung_pid = pid;
        atexit(cleanup_hung_child_on_exit);

        int st = 0;
        int rc = test_stop_server_safe(pid, "mock-hung-gpu-server", 150, 150, &st, NULL);
        /* Process MUST still be alive (never SIGKILLed) and g_board_unsafe MUST be set! */
        if (rc != -1 || !g_board_unsafe || g_board_unsafe_pid != pid) {
            fprintf(stderr, "BAD_HANG_STATE rc=%d unsafe=%d upid=%ld pid=%ld\\n",
                    rc, (int)g_board_unsafe, (long)g_board_unsafe_pid, (long)pid);
            return 0; /* wrong */
        }
        if (kill(pid, 0) != 0) {
            fprintf(stderr, "BAD_KILLED_CHILD pid=%ld\\n", (long)pid);
            return 0; /* wrong: process was killed! */
        }
        fprintf(stderr, "VERIFIED_HUNG_ALIVE pid=%ld\\n", (long)pid);
        return -1;
    }
    return 0;
}

int test_pld(void) {
    g_second_case_ran = 1;
    fprintf(stderr, "SECOND_CASE_EXECUTED\\n");
    return 0;
}
''')
    for fn in fns:
        if fn in ("test_json", "test_pld"):
            continue
        out.write(f"int {fn}(void) {{ return 0; }}\n")
PYEOF

"$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    -I"$ROOT/csrc" -I"$ROOT/tests" \
    "$ROOT/csrc/tripi_test.c" "$TMP/tripi_test_stubs.c" \
    -lm -o "$TMP/tripi_test_gate_harness"

# 4a. Nonzero board filter assertion: empty filter selection MUST fail non-zero
if ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" \
    "$TMP/tripi_test_gate_harness" --filter nonexistent_board_case_xyz >"$TMP/neg4a.log" 2>&1; then
    fail "4a. Empty --filter selection in tripi_test.c did NOT fail"
else
    if grep -q "matched 0 test cases" "$TMP/neg4a.log"; then
        pass "4a. Empty --filter selection in tripi_test.c fails non-zero with clear error"
    else
        fail "4a. Empty --filter failed without expected diagnostic"
    fi
fi

# 4b. Matching substring filter passes with nonzero selection
if ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" \
    "$TMP/tripi_test_gate_harness" --filter json_parser_writer_fuzz >"$TMP/pos4b.log" 2>&1 \
    && grep -q "1 passed, 0 skipped, 0 failed" "$TMP/pos4b.log"; then
    pass "4b. Matching --filter substring passes with nonzero selection"
else
    fail "4b. Matching --filter substring failed"
fi

# 5a. Safe teardown: normal SIGTERM exit (must exit cleanly without escalating to SIGINT)
if TRIPI_GATE_TEST_MODE=term_ok ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" \
    "$TMP/tripi_test_gate_harness" --filter json_parser_writer_fuzz >"$TMP/pos5a.log" 2>&1 \
    && ! grep -q "sending SIGINT" "$TMP/pos5a.log"; then
    pass "5a. Safe teardown: clean SIGTERM exit passes"
else
    cat "$TMP/pos5a.log" >&2 || true
    fail "5a. Safe teardown: clean SIGTERM exit failed"
fi

# 5b. Safe teardown: SIGTERM ignored -> SIGINT fallback exits cleanly
if TRIPI_GATE_TEST_MODE=int_ok ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" \
    "$TMP/tripi_test_gate_harness" --filter json_parser_writer_fuzz >"$TMP/pos5b.log" 2>&1 \
    && grep -q "sending SIGINT" "$TMP/pos5b.log"; then
    pass "5b. Safe teardown: bounded TERM wait escalates cleanly to SIGINT"
else
    fail "5b. Safe teardown: TERM -> INT progression failed"
fi

# 5c. Safe teardown: SIGTERM + SIGINT hung -> reports PID, leaves child alive (NO SIGKILL),
#     sets g_board_unsafe, and stops subsequent test cases in tripi-test!
if TRIPI_GATE_TEST_MODE=hang_safe ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" \
    "$TMP/tripi_test_gate_harness" >"$TMP/neg5c.log" 2>&1; then
    fail "5c. Hung server teardown unexpectedly passed"
else
    if grep -q "VERIFIED_HUNG_ALIVE" "$TMP/neg5c.log" \
        && grep -q "BOARD-UNSAFE" "$TMP/neg5c.log" \
        && grep -q "not run: board-unsafe" "$TMP/neg5c.log" \
        && ! grep -q "SECOND_CASE_EXECUTED" "$TMP/neg5c.log"; then
        pass "5c. Hung server leaves PID running (no SIGKILL), reports PID, marks board-unsafe, and stops dependent tests"
    else
        cat "$TMP/neg5c.log" >&2
        fail "5c. Hung server did not satisfy all board-unsafe invariants"
    fi
fi

# ---------------------------------------------------------------------------
# 6. Static SIGKILL / kill -9 audit across tests/*.c and scripts/*.sh
# ---------------------------------------------------------------------------
SIGKILL_HITS="$(python3 - "$ROOT" <<'PYEOF'
import glob, os, re, sys
root = sys.argv[1]
hits = []
for pat in ("tests/*.c", "csrc/tripi_test.c"):
    for p in sorted(glob.glob(os.path.join(root, pat))):
        with open(p, "r", encoding="utf-8") as f:
            txt = f.read()
        code = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        code = re.sub(r"//.*", "", code)
        code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
        if re.search(r"\bSIGKILL\b", code) or re.search(r"\bkill\s*\([^,]+,\s*9\s*\)", code):
            hits.append(os.path.relpath(p, root))
for p in sorted(glob.glob(os.path.join(root, "scripts/*.sh"))):
    with open(p, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f, 1):
            code = ln.split("#", 1)[0]
            if re.search(r"\b(SIGKILL|kill\s+-9|kill\s+-KILL|timeout\s+-k)\b", code):
                hits.append(f"{os.path.relpath(p, root)}:{i}")
print("\n".join(hits))
PYEOF
)"
if [[ -z "$SIGKILL_HITS" ]]; then
    pass "6. Static SIGKILL audit: zero SIGKILL/kill -9 escalations in tests/*.c, csrc/tripi_test.c, and scripts/*.sh"
else
    fail "6. Static SIGKILL audit found forbidden escalation: $SIGKILL_HITS"
fi

# ---------------------------------------------------------------------------
# 7. Version check & TRIPI_MODELS_DIR=/nonexistent locality (Makefile + mk/*.mk)
# ---------------------------------------------------------------------------
if make --no-print-directory -C "$ROOT" check-version >/dev/null 2>&1; then
    pass "7a. make check-version passes"
else
    fail "7a. make check-version failed"
fi

MK_FILES=("$ROOT/Makefile")
if [[ -d "$ROOT/mk" ]]; then
    for mf in "$ROOT/mk/"*.mk; do
        [[ -f "$mf" ]] && MK_FILES+=("$mf")
    done
fi
NONEXISTENT_HITS="$(grep -h 'TRIPI_MODELS_DIR=/nonexistent' "${MK_FILES[@]}" || true)"
NONEXISTENT_CNT="$(printf '%s\n' "$NONEXISTENT_HITS" | sed '/^$/d' | wc -l)"
if [[ "$NONEXISTENT_CNT" -eq 1 ]] && printf '%s\n' "$NONEXISTENT_HITS" | grep -q -- '--filter anima_dit_unit'; then
    pass "7b. TRIPI_MODELS_DIR=/nonexistent is scoped strictly to anima_dit_unit across Makefile/mk/*.mk"
else
    fail "7b. TRIPI_MODELS_DIR=/nonexistent locality violated across Makefile/mk/*.mk (count=$NONEXISTENT_CNT)"
fi

# ---------------------------------------------------------------------------
# 8. --require-shaders gate (positive auto + glslangValidator fallback, negative missing compiler & bad shader)
# ---------------------------------------------------------------------------
if bash "$ROOT/scripts/ci_crosscheck.sh" --require-shaders --shaders-only >"$TMP/pos8a.log" 2>&1 \
    && grep -q "33/33 Valhall SPIR-V shaders compiled" "$TMP/pos8a.log"; then
    pass "8a. --require-shaders compiles all 33/33 Valhall SPIR-V shaders cleanly"
else
    cat "$TMP/pos8a.log" >&2 || true
    fail "8a. --require-shaders failed to compile all 33/33 shaders"
fi

if command -v glslangValidator >/dev/null 2>&1; then
    if bash "$ROOT/scripts/ci_crosscheck.sh" --require-shaders --shaders-only --shader-compiler glslangValidator >"$TMP/pos8b.log" 2>&1 \
        && grep -q "33/33 Valhall SPIR-V shaders compiled via glslangValidator" "$TMP/pos8b.log"; then
        pass "8b. --require-shaders --shader-compiler glslangValidator compiles all 33/33 shaders via fallback"
    else
        cat "$TMP/pos8b.log" >&2 || true
        fail "8b. glslangValidator fallback failed on 33/33 shaders"
    fi
else
    fail "8b. glslangValidator not installed to test fallback path"
fi

mkdir -p "$TMP/noshader_bin"
for tool in bash python3 dirname env rm mkdir cat; do
    tpath="$(command -v "$tool" 2>/dev/null || true)"
    [[ -n "$tpath" ]] && ln -sf "$tpath" "$TMP/noshader_bin/$tool"
done
if PATH="$TMP/noshader_bin" "$TMP/noshader_bin/bash" "$ROOT/scripts/ci_crosscheck.sh" --require-shaders --shaders-only >"$TMP/neg8c.log" 2>&1; then
    fail "8c. --require-shaders did NOT fail when neither glslc nor glslangValidator is in PATH"
else
    if grep -q "neither glslc nor glslangValidator found" "$TMP/neg8c.log"; then
        pass "8c. --require-shaders fails hard when no shader compiler is available (never silent [UNAVAILABLE])"
    else
        cat "$TMP/neg8c.log" >&2 || true
        fail "8c. --require-shaders failed without clear missing-compiler diagnostic"
    fi
fi

mkdir -p "$TMP/bad_shaders"
cat > "$TMP/bad_shaders/broken.comp" <<'EOF'
#version 450
void main() { THIS_IS_NOT_VALID_GLSL_SYNTAX( }
EOF
if bash "$ROOT/scripts/ci_crosscheck.sh" --require-shaders --shaders-only --shaders-dir "$TMP/bad_shaders" >"$TMP/neg8d.log" 2>&1; then
    fail "8d. --require-shaders did NOT fail on broken GLSL shader"
else
    pass "8d. --require-shaders rejects broken GLSL shader"
fi

# ---------------------------------------------------------------------------
# 9. --cross-link gate (positive DSO/binary cross-link + negative unresolved symbol & empty export map)
# ---------------------------------------------------------------------------
mkdir -p "$TMP/xlink_objs"
if bash "$ROOT/scripts/ci_crosscheck.sh" --cross-link-only --reuse-obj-dir "$TMP/xlink_objs" >"$TMP/pos9a.log" 2>&1 \
    && grep -q "CrossLink:" "$TMP/pos9a.log" \
    && grep -q "libtripi_engine.so.1.*-> 25 exported public dynamic symbols" "$TMP/pos9a.log" \
    && grep -q "libtripi_runtime_int.so.1" "$TMP/pos9a.log"; then
    pass "9a. --cross-link verifies AArch64 DSOs (incl. 25-sym libtripi_engine.so.1 + libtripi_runtime_int.so.1), export scripts, and binary symbol resolution"
else
    cat "$TMP/pos9a.log" >&2 || true
    fail "9a. --cross-link failed on production Makefile targets"
fi

mkdir -p "$TMP/bad_xlink"
cat > "$TMP/bad_xlink/bad_sym.c" <<'EOF'
extern void tripi_nonexistent_internal_sym_xyz(void);
__attribute__((visibility("default"))) void tripi_bad_entry(void) {
    tripi_nonexistent_internal_sym_xyz();
}
EOF
cat > "$TMP/bad_xlink/libtripi_bad.map" <<'EOF'
{
    global:
        tripi_bad_*;
    local:
        *;
};
EOF
cat > "$TMP/bad_xlink/Makefile" <<EOF
BUILD := build
OBJ_PIC := \$(BUILD)/obj_pic
SOVERSION := 1
\$(OBJ_PIC)/bad_sym.o: $TMP/bad_xlink/bad_sym.c
\$(BUILD)/libtripi_bad.so.\$(SOVERSION): \$(OBJ_PIC)/bad_sym.o $TMP/bad_xlink/libtripi_bad.map
	\$(CC) -shared -Wl,--version-script=$TMP/bad_xlink/libtripi_bad.map \$(OBJ_PIC)/bad_sym.o -lm -o \$@
EOF
if bash "$ROOT/scripts/ci_crosscheck.sh" --cross-link-only --makefile "$TMP/bad_xlink/Makefile" >"$TMP/neg9b.log" 2>&1; then
    fail "9b. --cross-link did NOT fail on unresolved intra-TriPi symbol"
else
    if grep -q "tripi_nonexistent_internal_sym_xyz" "$TMP/neg9b.log"; then
        pass "9b. --cross-link catches unresolved symbol via -Wl,--no-undefined"
    else
        cat "$TMP/neg9b.log" >&2 || true
        fail "9b. --cross-link failed without naming unresolved symbol"
    fi
fi

mkdir -p "$TMP/bad_map_xlink"
cat > "$TMP/bad_map_xlink/hidden_only.c" <<'EOF'
__attribute__((visibility("default"))) void tripi_hidden_fn(void) {}
EOF
cat > "$TMP/bad_map_xlink/libtripi_hidden.map" <<'EOF'
{
    global:
        tripi_nonexistent_prefix_*;
    local:
        *;
};
EOF
cat > "$TMP/bad_map_xlink/Makefile" <<EOF
BUILD := build
OBJ_PIC := \$(BUILD)/obj_pic
SOVERSION := 1
\$(OBJ_PIC)/hidden_only.o: $TMP/bad_map_xlink/hidden_only.c
\$(BUILD)/libtripi_hidden.so.\$(SOVERSION): \$(OBJ_PIC)/hidden_only.o $TMP/bad_map_xlink/libtripi_hidden.map
	\$(CC) -shared -Wl,--version-script=$TMP/bad_map_xlink/libtripi_hidden.map \$(OBJ_PIC)/hidden_only.o -lm -o \$@
EOF
if bash "$ROOT/scripts/ci_crosscheck.sh" --cross-link-only --makefile "$TMP/bad_map_xlink/Makefile" >"$TMP/neg9c.log" 2>&1; then
    fail "9c. --cross-link did NOT fail on DSO exporting 0 public symbols"
else
    if grep -q "exports 0 public dynamic symbols" "$TMP/neg9c.log"; then
        pass "9c. --cross-link detects broken version script exporting 0 dynamic symbols"
    else
        cat "$TMP/neg9c.log" >&2 || true
        fail "9c. --cross-link failed without zero-export diagnostic"
    fi
fi

# 9d. Negative: version script referencing a missing exact symbol fails in ld.lld
cat > "$TMP/bad_map_xlink/libtripi_missing_sym.map" <<'EOF'
{
    global:
        tripi_symbol_that_does_not_exist;
    local:
        *;
};
EOF
cat > "$TMP/bad_map_xlink/Makefile.missing_sym" <<EOF
BUILD := build
OBJ_PIC := \$(BUILD)/obj_pic
SOVERSION := 1
\$(OBJ_PIC)/hidden_only.o: $TMP/bad_map_xlink/hidden_only.c
\$(BUILD)/libtripi_hidden.so.\$(SOVERSION): \$(OBJ_PIC)/hidden_only.o $TMP/bad_map_xlink/libtripi_missing_sym.map
	\$(CC) -shared -Wl,--version-script=$TMP/bad_map_xlink/libtripi_missing_sym.map \$(OBJ_PIC)/hidden_only.o -lm -o \$@
EOF
if bash "$ROOT/scripts/ci_crosscheck.sh" --cross-link-only --makefile "$TMP/bad_map_xlink/Makefile.missing_sym" >"$TMP/neg9d.log" 2>&1; then
    fail "9d. --cross-link did NOT fail on version script referencing missing symbol"
else
    pass "9d. --cross-link rejects version script referencing undefined exact symbol"
fi

# ---------------------------------------------------------------------------
# 10. --check-reachability gate (empty production allowlist pass + negative:
#     un-allowlisted dead .o + phantom route fail, new dead .o fail,
#     new phantom kCanonicalRoutes[] route fail, invalid allowlist phase tag fail)
# ---------------------------------------------------------------------------
ALLOWLIST_COUNTS="$(python3 - "$ROOT/scripts/ci_reachability_allowlist.json" <<'PYEOF'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    d = json.load(f)
so = sum(len(v) for v in d.get("stranded_objects", {}).values())
pr = len(d.get("phantom_routes", []))
print(f"{so} {pr}")
PYEOF
)"
if [[ "$ALLOWLIST_COUNTS" == "0 0" ]] \
    && bash "$ROOT/scripts/ci_crosscheck.sh" --reachability-only --reuse-obj-dir "$TMP/xlink_objs" >"$TMP/pos10a.log" 2>&1 \
    && grep -q "Reachable: PASS" "$TMP/pos10a.log"; then
    pass "10a. --check-reachability passes with EMPTY production scripts/ci_reachability_allowlist.json (0 allowlisted objects, 0 allowlisted routes)"
else
    cat "$TMP/pos10a.log" >&2 || true
    fail "10a. --check-reachability failed or production allowlist not empty (counts=$ALLOWLIST_COUNTS)"
fi

mkdir -p "$TMP/mk_dead_obj"
cp "$ROOT/Makefile" "$TMP/mk_dead_obj/Makefile"
if [[ -d "$ROOT/mk" ]]; then
    cp -r "$ROOT/mk" "$TMP/mk_dead_obj/mk"
fi
sed -i 's|$(BUILD)/tripi-cli: $(OBJ)/tripi_cli.o|$(BUILD)/tripi-cli: $(OBJ)/tripi_cli.o $(OBJ)/tripi_spec_study.o|' "$TMP/mk_dead_obj/Makefile"
sed 's|"/health",|"/health",\n    "/v1/phantom/ci_gate_probe",|' "$ROOT/csrc/tripi_metrics.c" > "$TMP/metrics_phantom.c"

cat > "$TMP/empty_allowlist.json" <<'EOF'
{
  "schema": "tripi.ci.reachability_allowlist.v1",
  "stranded_objects": {},
  "phantom_routes": []
}
EOF
if bash "$ROOT/scripts/ci_crosscheck.sh" --reachability-only --reuse-obj-dir "$TMP/xlink_objs" \
    --makefile "$TMP/mk_dead_obj/Makefile" \
    --metrics-file "$TMP/metrics_phantom.c" \
    --reachability-allowlist "$TMP/empty_allowlist.json" >"$TMP/neg10b.log" 2>&1; then
    fail "10b. --check-reachability did NOT fail with un-allowlisted dead object and phantom route"
else
    if grep -q "links dead object" "$TMP/neg10b.log" && grep -q "phantom canonical route" "$TMP/neg10b.log"; then
        pass "10b. --check-reachability rejects un-allowlisted dead objects and phantom routes"
    else
        cat "$TMP/neg10b.log" >&2 || true
        fail "10b. Empty allowlist failed without naming both dead object and phantom route"
    fi
fi

if bash "$ROOT/scripts/ci_crosscheck.sh" --reachability-only --reuse-obj-dir "$TMP/xlink_objs" \
    --makefile "$TMP/mk_dead_obj/Makefile" >"$TMP/neg10c.log" 2>&1; then
    fail "10c. --check-reachability did NOT fail on newly added dead .o in tripi-cli"
else
    if grep -q "tripi-cli links dead object 'tripi_spec_study.o'" "$TMP/neg10c.log"; then
        pass "10c. --check-reachability immediately catches newly linked dead .o in tripi-cli"
    else
        cat "$TMP/neg10c.log" >&2 || true
        fail "10c. Failed without naming new dead object tripi_spec_study.o in tripi-cli"
    fi
fi

if bash "$ROOT/scripts/ci_crosscheck.sh" --reachability-only --reuse-obj-dir "$TMP/xlink_objs" \
    --metrics-file "$TMP/metrics_phantom.c" >"$TMP/neg10d.log" 2>&1; then
    fail "10d. --check-reachability did NOT fail on new phantom route in kCanonicalRoutes[]"
else
    if grep -q "/v1/phantom/ci_gate_probe" "$TMP/neg10d.log"; then
        pass "10d. --check-reachability immediately catches new phantom route in kCanonicalRoutes[]"
    else
        cat "$TMP/neg10d.log" >&2 || true
        fail "10d. Failed without naming new phantom route /v1/phantom/ci_gate_probe"
    fi
fi

cat > "$TMP/bad_phase_allowlist.json" <<'EOF'
{
  "schema": "tripi.ci.reachability_allowlist.v1",
  "stranded_objects": {
    "tripi-server": [
      { "object": "tripi_probe_dead", "phase": "PERMANENT", "reason": "invalid phase tag self-test" }
    ]
  },
  "phantom_routes": []
}
EOF
if bash "$ROOT/scripts/ci_crosscheck.sh" --reachability-only --reuse-obj-dir "$TMP/xlink_objs" \
    --reachability-allowlist "$TMP/bad_phase_allowlist.json" >"$TMP/neg10e.log" 2>&1; then
    fail "10e. --check-reachability did NOT reject invalid phase tag in allowlist"
else
    if grep -q "invalid phase 'PERMANENT'" "$TMP/neg10e.log"; then
        pass "10e. --check-reachability rejects invalid non-P4/P5 phase tags in allowlist"
    else
        cat "$TMP/neg10e.log" >&2 || true
        fail "10e. Failed without naming invalid phase tag"
    fi
fi

# ---------------------------------------------------------------------------
# 11. scripts/ci_check_docs.py automated doc-sync gate (positive + negative self-tests)
# ---------------------------------------------------------------------------
if python3 "$ROOT/scripts/ci_check_docs.py" --root "$ROOT" >"$TMP/pos11a.log" 2>&1 \
    && grep -q "ci_check_docs.py: PASS" "$TMP/pos11a.log"; then
    pass "11a. scripts/ci_check_docs.py passes on real repository"
else
    cat "$TMP/pos11a.log" >&2 || true
    fail "11a. scripts/ci_check_docs.py failed on real repository"
fi

# Helper to clone minimal repository files needed by ci_check_docs.py into an isolated temp root
setup_doc_gate_copy() {
    local dst="$1"
    mkdir -p "$dst/scripts" "$dst/csrc/exports" "$dst/bench" "$dst/docs" "$dst/mk" "$dst/tests/host"
    cp "$ROOT/VERSION" "$ROOT/Makefile" "$ROOT/README.md" "$ROOT/AGENTS.md" "$ROOT/CHANGELOG.md" "$dst/"
    cp "$ROOT/mk/"*.mk "$dst/mk/"
    cp "$ROOT/scripts/ci_host_suites.sh" "$ROOT/scripts/ci_check_docs.py" "$dst/scripts/"
    cp "$ROOT/tests/host/run_section9_models.sh" "$dst/tests/host/"
    cp "$ROOT/tests/"*.c "$dst/tests/"
    cp "$ROOT/csrc/"*.h "$ROOT/csrc/tripi_test.c" "$dst/csrc/"
    cp "$ROOT/csrc/exports/"*.map "$dst/csrc/exports/"
    cp "$ROOT/bench/scoreboard.json" "$ROOT/bench/litert_lm_op6p_results.json" \
       "$ROOT/bench/ruler_13task_128k_p1_unseen_20261216.json" \
       "$ROOT/bench/ruler_13task_128k_v441_unseen_blind.json" \
       "$ROOT/bench/ruler_128k_pure_c_live_v200.json" "$dst/bench/"
    cp -r "$ROOT/docs/." "$dst/docs/"
}

# 11b. Negative: injected internal hostname in a public doc MUST fail
setup_doc_gate_copy "$TMP/doc_neg_host"
printf '\nDo not publish agent-orange internal hostnames.\n' >> "$TMP/doc_neg_host/docs/QUICKSTART.md"
if python3 "$ROOT/scripts/ci_check_docs.py" --root "$TMP/doc_neg_host" >"$TMP/neg11b.log" 2>&1; then
    fail "11b. scripts/ci_check_docs.py did NOT fail on injected internal hostname"
else
    if grep -q "agent-orange" "$TMP/neg11b.log"; then
        pass "11b. scripts/ci_check_docs.py catches injected internal hostname in public docs"
    else
        cat "$TMP/neg11b.log" >&2 || true
        fail "11b. Failed without naming injected internal hostname"
    fi
fi

# 11c. Negative: LiteRT-LM metric mismatch in docs/BENCHMARKS.md MUST fail
setup_doc_gate_copy "$TMP/doc_neg_litert"
sed -i 's/483\.28/480.00/g' "$TMP/doc_neg_litert/docs/BENCHMARKS.md"
if python3 "$ROOT/scripts/ci_check_docs.py" --root "$TMP/doc_neg_litert" >"$TMP/neg11c.log" 2>&1; then
    fail "11c. scripts/ci_check_docs.py did NOT fail on LiteRT-LM metric mismatch"
else
    if grep -q "483.28" "$TMP/neg11c.log"; then
        pass "11c. scripts/ci_check_docs.py catches LiteRT-LM metric mismatch in docs/BENCHMARKS.md"
    else
        cat "$TMP/neg11c.log" >&2 || true
        fail "11c. Failed without naming missing verbatim LiteRT-LM value 483.28"
    fi
fi

# 11d. Negative: host manifest count drift in AGENTS.md MUST fail
setup_doc_gate_copy "$TMP/doc_neg_manifest"
sed -i 's/100-entry/95-entry/g' "$TMP/doc_neg_manifest/AGENTS.md"
if python3 "$ROOT/scripts/ci_check_docs.py" --root "$TMP/doc_neg_manifest" >"$TMP/neg11d.log" 2>&1; then
    fail "11d. scripts/ci_check_docs.py did NOT fail on host manifest count drift"
else
    if grep -q "100-entry" "$TMP/neg11d.log"; then
        pass "11d. scripts/ci_check_docs.py catches manifest-count drift in AGENTS.md"
    else
        cat "$TMP/neg11d.log" >&2 || true
        fail "11d. Failed without naming expected 100-entry count"
    fi
fi

# ---------------------------------------------------------------------------
# 12. CLI, Benchmark Harness & Makefile Stamp Regression Gates (S6-F1..F9, S6-F12)
# ---------------------------------------------------------------------------

# 12a. S6-F12: Makefile UPDATE_STAMP uses PID-unique temp file and survives concurrent make calls
if grep -q 'tmp="\$(1)\.tmp\.\$\$\$\$"' "$ROOT/Makefile"; then
    CONC_B="$TMP/conc_build"
    CONC_BS="$TMP/conc_build_san"
    CONC_PIDS=()
    for _ci in 1 2 3 4; do
        make -C "$ROOT" BUILD="$CONC_B" BUILD_SAN="$CONC_BS" WERROR=1 \
            "$CONC_B/obj/.cflags.stamp" "$CONC_BS/obj/.sanflags.stamp" >/dev/null 2>&1 &
        CONC_PIDS+=($!)
    done
    CONC_RC=0
    for _pid in "${CONC_PIDS[@]}"; do
        wait "$_pid" || CONC_RC=1
    done
    LEFTOVER_TMP="$(find "$CONC_B" "$CONC_BS" -name '*.tmp*' 2>/dev/null || true)"
    if [[ "$CONC_RC" -eq 0 && -z "$LEFTOVER_TMP" && -s "$CONC_B/obj/.cflags.stamp" && -s "$CONC_BS/obj/.sanflags.stamp" ]]; then
        pass "12a. Makefile UPDATE_STAMP uses unique PID temp path and survives 4 concurrent make invocations cleanly"
    else
        fail "12a. Concurrent Makefile UPDATE_STAMP test failed (rc=$CONC_RC leftover=[$LEFTOVER_TMP])"
    fi
else
    fail "12a. Makefile UPDATE_STAMP missing PID-unique temp filename (\$(1).tmp.\$\$\$\$)"
fi

# 12b. S6-F1: csrc/tripi_cli.c media output paths close every non-NULL FILE* strictly once
if python3 - "$ROOT/csrc/tripi_cli.c" <<'PYEOF'
import re, sys
src = open(sys.argv[1], encoding="utf-8").read()
if re.search(r"fclose\s*\(\s*fp\s*\)\s*!=\s*0\s*\)\s*\{\s*if\s*\(\s*fp\s*\)\s*fclose\s*\(\s*fp\s*\)", src, re.S):
    sys.stderr.write("found double fclose(fp) pattern in csrc/tripi_cli.c\n")
    sys.exit(1)
calls = re.findall(r"\bwrite_file_all\s*\(", src)
if len(calls) < 5: # 1 definition + 4 media output call sites
    sys.stderr.write(f"expected >=5 write_file_all occurrences (def + 4 media paths), got {len(calls)}\n")
    sys.exit(1)
PYEOF
then
    pass "12b. csrc/tripi_cli.c eliminates double fclose(fp) UB across all 4 media output paths"
else
    fail "12b. csrc/tripi_cli.c double fclose(fp) check failed"
fi

# 12c. Real csrc/tripi_bench.c ASan+UBSan gate harness (S6-F2..S6-F9)
mkdir -p "$TMP/bench_gate_obj"
BENCH_REAL_SRCS=(
    "$ROOT/csrc/tripi_bench.c"
    "$ROOT/csrc/tripi_json.c"
    "$ROOT/csrc/tripi_spec_study.c"
    "$ROOT/csrc/tripi_hash.c"
    "$ROOT/csrc/tripi_sampler.c"
)
BENCH_OBJS=()
for _bs in "${BENCH_REAL_SRCS[@]}"; do
    _bb="$(basename "$_bs" .c)"
    "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
        -fsanitize=address,undefined -fno-omit-frame-pointer \
        -I"$ROOT/csrc" -c "$_bs" -o "$TMP/bench_gate_obj/${_bb}.o"
    BENCH_OBJS+=("$TMP/bench_gate_obj/${_bb}.o")
done

cat > "$TMP/bench_stubs_typed.c" <<'EOF'
#define _GNU_SOURCE
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tripi_engine_c.h"
#include "tripi_phase_stats.h"
#include "tripi_v4.h"
#include "tripi_whisper.h"

struct TriPiEngine { int dummy; int tmax; };
struct TriPiWhisper { TriPiWhisperConfig cfg; };

uint32_t tripi_v4_abi_version(void) { return TRIPI_V4_ABI_VERSION; }

void tripi_proc_mem_mib(double *out_rss_mib, double *out_hwm_mib) {
    if (out_rss_mib) *out_rss_mib = 128.0;
    if (out_hwm_mib) *out_hwm_mib = 128.0;
}

void tripi_engine_config_default(TriPiEngineConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->tmax = 4096;
}

void tripi_gen_params_default(TriPiGenParams *gp) {
    if (!gp) return;
    memset(gp, 0, sizeof(*gp));
    gp->max_new = 128;
    gp->top_k = 40;
    gp->top_p = 0.95f;
    gp->repeat_penalty = 1.0f;
    gp->seed = 42ULL;
}

TriPiEngine *tripi_engine_create(const TriPiEngineConfig *cfg) {
    TriPiEngine *e = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    if (e) e->tmax = (cfg && cfg->tmax > 0) ? cfg->tmax : 2048;
    return e;
}

void tripi_engine_destroy(TriPiEngine *eng) { free(eng); }

void tripi_engine_info(const TriPiEngine *eng, TriPiEngineInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    snprintf(out->arch, sizeof(out->arch), "qwen3_moe");
    out->family = TRIPI_FAMILY_MOE;
    out->tmax = eng ? eng->tmax : 2048;
    out->vocab = 32000;
    out->H = 2048;
}

const TriPiTokenizer *tripi_engine_tokenizer(const TriPiEngine *eng) {
    return (const TriPiTokenizer *)eng;
}

int32_t tripi_tok_encode(const TriPiTokenizer *tok, const char *text, size_t len,
                         int32_t max_tokens, bool add_bos, int32_t **out_ids) {
    (void)tok; (void)text; (void)add_bos;
    int32_t n = (int32_t)(len > 0u ? (len < 1024u ? len : 1024u) : 16u);
    if (max_tokens > 0 && n > max_tokens) n = max_tokens;
    int32_t *ids = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!ids) return -1;
    for (int32_t i = 0; i < n; i++) ids[i] = 100 + (i % 97);
    if (out_ids) *out_ids = ids;
    else free(ids);
    return n;
}

char *tripi_tok_decode(const TriPiTokenizer *tok, const int32_t *ids, int32_t n,
                       bool skip_special, size_t *out_len) {
    (void)tok; (void)ids; (void)skip_special;
    size_t sz = (n > 0) ? (size_t)n : 1u;
    char *s = (char *)malloc(sz + 1u);
    if (!s) return NULL;
    memset(s, 'a', sz);
    s[sz] = '\0';
    if (out_len) *out_len = sz;
    return s;
}

int tripi_engine_generate_ids(TriPiEngine *eng, const int32_t *prompt_ids, int n_prompt,
                              const TriPiGenParams *gp, TriPiTokenCallback cb, void *cb_ctx,
                              int32_t **out_ids, int *out_n, TriPiGenStats *st) {
    (void)eng; (void)prompt_ids; (void)cb; (void)cb_ctx; (void)out_ids; (void)out_n;
    if (st) {
        memset(st, 0, sizeof(*st));
        st->prompt_tokens = n_prompt;
        st->generated_tokens = (gp && gp->max_new > 0) ? gp->max_new : 128;
        st->prefill_s = 0.05;
        st->decode_s = 0.10;
        st->pp_tps = 1000.0;
        st->decode_tps = 50.0;
        st->ttft_ms = 50.0;
        st->passes = st->generated_tokens;
        st->toks_per_pass = 1.0;
        snprintf(st->finish_reason, sizeof(st->finish_reason), "length");
    }
    return 0;
}

bool tripi_engine_last_phase_stats(const TriPiEngine *eng, TriPiGenPhaseStats *out) {
    (void)eng;
    if (out) memset(out, 0, sizeof(*out));
    return false;
}

void tripi_whisper_load_options_default(TriPiWhisperLoadOptions *opts) {
    if (opts) memset(opts, 0, sizeof(*opts));
}
void tripi_whisper_decode_options_default(TriPiWhisperDecodeOptions *opts) {
    if (opts) memset(opts, 0, sizeof(*opts));
}
TriPiAudioError tripi_whisper_load(const char *path, const TriPiWhisperLoadOptions *opts,
                                   TriPiWhisper **out_whisper, char *err, size_t err_cap) {
    (void)path; (void)opts; (void)err; (void)err_cap;
    TriPiWhisper *w = (TriPiWhisper *)calloc(1, sizeof(TriPiWhisper));
    if (!w) return TRIPI_AUDIO_ERR_OOM;
    w->cfg.n_mels = 80u;
    w->cfg.d_model = 768u;
    w->cfg.n_enc_layers = 12u;
    w->cfg.n_dec_layers = 12u;
    *out_whisper = w;
    return TRIPI_AUDIO_OK;
}
const TriPiWhisperConfig *tripi_whisper_config(const TriPiWhisper *w) {
    return w ? &w->cfg : NULL;
}
void tripi_whisper_free(TriPiWhisper *w) { free(w); }
TriPiAudioError tripi_whisper_transcribe_pcm(const TriPiWhisper *w, const float *pcm, size_t n_samples,
                                             uint32_t sample_rate, const TriPiWhisperDecodeOptions *opts,
                                             const TriPiAudioCancelToken *cancel, TriPiAsrResult *out_res,
                                             char *err, size_t err_cap) {
    (void)w; (void)pcm; (void)n_samples; (void)sample_rate; (void)opts; (void)cancel; (void)err; (void)err_cap;
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    return TRIPI_AUDIO_OK;
}
void tripi_audio_asr_result_free(TriPiAsrResult *res) { (void)res; }
EOF

"$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    -I"$ROOT/csrc" -c "$TMP/bench_stubs_typed.c" -o "$TMP/bench_gate_obj/bench_stubs_typed.o"
BENCH_OBJS+=("$TMP/bench_gate_obj/bench_stubs_typed.o")

comm -23 \
    <(nm -u "${BENCH_OBJS[@]}" | awk '/ U /{print $2}' | grep '^tripi_' | sort -u) \
    <(nm -g --defined-only "${BENCH_OBJS[@]}" | awk 'NF==3 && $2 ~ /^[TDRB]$/{print $3}' | sort -u) \
    > "$TMP/bench_undef.txt"

{
    while IFS= read -r sym; do
        [[ -z "$sym" ]] && continue
        echo "int ${sym}(void) { return -1; }"
    done < "$TMP/bench_undef.txt"
} > "$TMP/bench_stubs_auto.c"
"$CC" -std=gnu11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
    -c "$TMP/bench_stubs_auto.c" -o "$TMP/bench_gate_obj/bench_stubs_auto.o"
BENCH_OBJS+=("$TMP/bench_gate_obj/bench_stubs_auto.o")

"$CC" -std=gnu11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
    "${BENCH_OBJS[@]}" -lm -pthread -o "$TMP/tripi_bench_gate_harness"

# Prepare isolated mock models dir & sentinel bench/scoreboard.json cwd
MOCK_MODELS="$TMP/mock_models"
BENCH_CWD="$TMP/bench_cwd"
mkdir -p "$MOCK_MODELS/bench_models/qwen3-30b-a3b" "$MOCK_MODELS/bench_models/whisper-small" "$BENCH_CWD/bench"
printf 'MOCK_GGUF' > "$MOCK_MODELS/bench_models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf"
printf 'MOCK_WHISPER' > "$MOCK_MODELS/bench_models/whisper-small/model.safetensors"
printf '{"sentinel":"DO_NOT_OVERWRITE"}\n' > "$BENCH_CWD/bench/scoreboard.json"

BENCH_ASAN="detect_leaks=1:abort_on_error=1"
BENCH_UBSAN="halt_on_error=1"

# 12c1. S6-F2: --paired-ab without --out MUST NOT overwrite bench/scoreboard.json
if (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --paired-ab qwen3-30b-a3b-cpu-plain --blocks 1 --aa-blocks 1 --runs 3 \
    >"$TMP/paired_noout.json" 2>"$TMP/paired_noout.err") \
    && grep -q '"mode":"paired_ab"' "$TMP/paired_noout.json" \
    && grep -q '"controls_match":true' "$TMP/paired_noout.json" \
    && grep -q '"DO_NOT_OVERWRITE"' "$BENCH_CWD/bench/scoreboard.json"; then
    pass "12c1. S6-F2: --paired-ab without --out leaves bench/scoreboard.json strictly untouched"
else
    cat "$TMP/paired_noout.err" >&2 || true
    fail "12c1. S6-F2: --paired-ab without --out failed or overwrote bench/scoreboard.json"
fi

# 12c2. S6-F4: --paired-ab catches temperature, top_k, top_p, and repeat_penalty mismatches as invalid_control_mismatch
PAIRED_F4_OK=1
for _case in \
    "temp|TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_TEMP=0.7|TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_TEMP=0.9" \
    "top_k|TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_TOP_K=40|TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_TOP_K=20" \
    "top_p|TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_TOP_P=0.95|TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_TOP_P=0.80" \
    "repeat_penalty|TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_REPEAT_PENALTY=1.0|TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_REPEAT_PENALTY=1.15"; do
    IFS='|' read -r _cname _enva _envb <<< "$_case"
    if (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
        "$TMP/tripi_bench_gate_harness" --paired-ab qwen3-30b-a3b-cpu-plain --blocks 1 --aa-blocks 0 --runs 3 \
        --env-a "$_enva" --env-b "$_envb" >"$TMP/paired_f4_${_cname}.json" 2>"$TMP/paired_f4_${_cname}.err"); then
        echo "paired-ab unexpectedly exited 0 on $_cname mismatch" >&2
        PAIRED_F4_OK=0
    else
        if ! grep -q '"controls_match":false' "$TMP/paired_f4_${_cname}.json" \
            || ! grep -q '"verdict":"invalid_control_mismatch"' "$TMP/paired_f4_${_cname}.json"; then
            echo "paired-ab missing invalid_control_mismatch on $_cname:" >&2
            cat "$TMP/paired_f4_${_cname}.json" >&2 || true
            PAIRED_F4_OK=0
        fi
    fi
done
# Verify matched sampled controls still pass cleanly
if ! (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --paired-ab qwen3-30b-a3b-cpu-plain --blocks 1 --aa-blocks 0 --runs 3 \
    --env-a "TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_TEMP=0.7,TRIPI_BENCH_TOP_K=20,TRIPI_BENCH_TOP_P=0.90,TRIPI_BENCH_REPEAT_PENALTY=1.10" \
    --env-b "TRIPI_BENCH_SAMPLED=1,TRIPI_BENCH_TEMP=0.7,TRIPI_BENCH_TOP_K=20,TRIPI_BENCH_TOP_P=0.90,TRIPI_BENCH_REPEAT_PENALTY=1.10" \
    >"$TMP/paired_f4_match.json" 2>"$TMP/paired_f4_match.err") \
    || ! grep -q '"controls_match":true' "$TMP/paired_f4_match.json"; then
    echo "paired-ab rejected matched sampled controls" >&2
    PAIRED_F4_OK=0
fi
if [[ "$PAIRED_F4_OK" -eq 1 ]]; then
    pass "12c2. S6-F4: --paired-ab detects all 4 sampler mismatches (temp/top_k/top_p/repeat_penalty) as invalid_control_mismatch and accepts matched controls"
else
    fail "12c2. S6-F4: --paired-ab sampler control comparison test failed"
fi

# 12c3. S6-F5: Unmatched --filter exits nonzero BEFORE opening/truncating out_path
if (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --filter nonexistent_target_xyz >"$TMP/f5.out" 2>"$TMP/f5.err"); then
    fail "12c3. S6-F5: Unmatched --filter unexpectedly exited 0"
else
    if grep -q "matched 0 targets" "$TMP/f5.err" && grep -q '"DO_NOT_OVERWRITE"' "$BENCH_CWD/bench/scoreboard.json"; then
        pass "12c3. S6-F5: Unmatched --filter exits nonzero before opening/truncating bench/scoreboard.json"
    else
        cat "$TMP/f5.err" >&2 || true
        fail "12c3. S6-F5: Unmatched --filter did not report error or modified bench/scoreboard.json"
    fi
fi

# 12c4. S6-F3: Checked strtol + int64_t overflow rejection for prompt/output token counts
F3_OK=1
for _bad in \
    "--prompt-len 999999999999" \
    "--prompt-len abc" \
    "--max-tokens 999999999999" \
    "--prompt-len 2147483640 --max-tokens 100"; do
    # shellcheck disable=SC2086
    if (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
        "$TMP/tripi_bench_gate_harness" --filter qwen3-30b-a3b-cpu-plain $_bad >/dev/null 2>"$TMP/f3.err"); then
        echo "expected failure for args: $_bad" >&2
        F3_OK=0
    fi
done
if (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" TRIPI_BENCH_PROMPT_LEN=999999999999 ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --filter qwen3-30b-a3b-cpu-plain >/dev/null 2>"$TMP/f3_env1.err"); then
    echo "expected failure for TRIPI_BENCH_PROMPT_LEN overflow" >&2
    F3_OK=0
fi
if (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" TRIPI_BENCH_MAX_TOKENS=abc ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --filter qwen3-30b-a3b-cpu-plain >/dev/null 2>"$TMP/f3_env2.err"); then
    echo "expected failure for TRIPI_BENCH_MAX_TOKENS=abc" >&2
    F3_OK=0
fi
if [[ "$F3_OK" -eq 1 ]]; then
    pass "12c4. S6-F3: Checked strtol + int64_t bounds reject invalid/overflowing prompt & output token counts without UB"
else
    fail "12c4. S6-F3: Integer parsing / overflow rejection check failed"
fi

# 12c5. S6-F6: Checked I/O errors + atomic temp-file+rename writes in run_spec_study_cli and main
F6_OK=1
if ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --spec-study --out "$TMP/nonexistent_dir_xyz/spec.json" >/dev/null 2>"$TMP/f6_spec_bad.err"; then
    echo "--spec-study unexpectedly exited 0 on unwritable --out path" >&2
    F6_OK=0
fi
if ! ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --spec-study --out "$TMP/spec_ok.json" >/dev/null 2>"$TMP/f6_spec_ok.err" \
    || ! grep -q '"mode":"spec_study_info"' "$TMP/spec_ok.json" \
    || [[ -n "$(find "$TMP" -maxdepth 1 -name 'spec_ok.json.tmp.*')" ]]; then
    echo "--spec-study atomic write to valid path failed" >&2
    F6_OK=0
fi
if (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --filter qwen3-30b-a3b-cpu-plain --out "$TMP/nonexistent_dir_xyz/sb.json" >/dev/null 2>"$TMP/f6_sb_bad.err"); then
    echo "main unexpectedly exited 0 on unwritable scoreboard --out path" >&2
    F6_OK=0
fi
if ! (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --filter qwen3-30b-a3b-cpu-plain --out "$TMP/sb_ok.json" >/dev/null 2>"$TMP/f6_sb_ok.err") \
    || ! grep -q '"qwen3-30b-a3b-cpu-plain"' "$TMP/sb_ok.json" \
    || [[ -n "$(find "$TMP" -maxdepth 1 -name 'sb_ok.json.tmp.*')" ]]; then
    echo "main atomic scoreboard write failed" >&2
    F6_OK=0
fi
if [[ "$F6_OK" -eq 1 ]]; then
    pass "12c5. S6-F6: run_spec_study_cli and main fail nonzero on I/O error and write reports atomically with zero leftover temps"
else
    fail "12c5. S6-F6: Report I/O error checking / atomic write test failed"
fi

# 12c6. S6-F8 & S6-F9: Fallback checkpoint model_rel_path emission + requested_runs / per-runner clamped runs metadata
if (cd "$BENCH_CWD" && TRIPI_MODELS_DIR="$MOCK_MODELS" ASAN_OPTIONS="$BENCH_ASAN" UBSAN_OPTIONS="$BENCH_UBSAN" \
    "$TMP/tripi_bench_gate_harness" --filter whisper-small --runs 20 --out "$TMP/sb_whisper.json" >/dev/null 2>"$TMP/sb_whisper.err") \
    && python3 - "$TMP/sb_whisper.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
assert d.get("requested_runs") == 20, f"expected requested_runs=20, got {d.get('requested_runs')}"
assert d.get("runs_per_model") == 20, f"expected runs_per_model=20, got {d.get('runs_per_model')}"
assert d.get("runner_max_runs", {}).get("audio") == 16, f"missing runner_max_runs.audio=16"
assert d.get("runner_max_runs", {}).get("video") == 8, f"missing runner_max_runs.video=8"
assert len(d.get("models", [])) == 1, f"expected 1 model, got {len(d.get('models', []))}"
m = d["models"][0]
assert m.get("model_rel_path") == "bench_models/whisper-small", f"expected resolved fallback path, got {m.get('model_rel_path')}"
assert m.get("runs") == 16, f"expected clamped audio runner runs=16, got {m.get('runs')}"
PYEOF
then
    pass "12c6. S6-F8 & S6-F9: Fallback path emitted as model_rel_path ('bench_models/whisper-small') and requested_runs/runner_max_runs/clamped runs align"
else
    cat "$TMP/sb_whisper.err" >&2 || true
    cat "$TMP/sb_whisper.json" >&2 || true
    fail "12c6. S6-F8 & S6-F9: Fallback model_rel_path or requested_runs metadata verification failed"
fi

# 12c7. S6-F7: Secure mkstemp()+fdopen() temp file in run_lora_train_target_json (zero predictable /tmp/tripi_bench_lora_%ld)
if ! grep -q 'tripi_bench_lora_%ld' "$ROOT/csrc/tripi_bench.c" \
    && grep -q 'mkstemp(ds_path)' "$ROOT/csrc/tripi_bench.c" \
    && grep -q 'fdopen(ds_fd' "$ROOT/csrc/tripi_bench.c"; then
    pass "12c7. S6-F7: run_lora_train_target_json uses secure mkstemp()+fdopen()+unlink() instead of predictable PID path"
else
    fail "12c7. S6-F7: Secure LoRA temp file check failed"
fi

echo "=== CI Gate Self-Tests Summary: $PASS passed, $FAIL failed ==="
exit $([[ "$FAIL" -eq 0 ]] && echo 0 || echo 1)
