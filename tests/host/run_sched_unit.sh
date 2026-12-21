#!/bin/bash
# Host-native white-box unit test for csrc/tripi_scheduler.c (W9.2 adaptive batch size, W9.3 SSE ring).
#  1. sched_gen_stubs.sh compiles the scheduler for this host and derives the engine stubs from `nm -u`
#  2. the test (#includes the scheduler TU for access to its statics, hence duplicate symbols: it can
#     never join tripi-test) is compiled and linked with counting --wrap malloc/calloc/realloc/free
#     and pthread_cond_broadcast
#  3. ASan+UBSan(+LSan) run, then a 40-seed sweep of the randomized differential test, then a
#     ThreadSanitizer run of the concurrent producer/consumer paths
#
# usage:  tests/host/run_sched_unit.sh [seed] [group]    either or both: one differential seed and/or
#                                                        one k_groups name (1a 1b 1c 1d 2 3 3b 3c 3d
#                                                        4 4b 5 6 7); any selection skips the sweep
#         make test-sched-unit                            (opt-in host target)
# Scratch files go to a fresh directory under ${TMPDIR:-/tmp}, removed on success and kept on failure.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
TEST="$HERE/test_sched_unit.c"
# The binary takes [seed] [group] positionally; a group alone keeps its built-in default seed (12345).
SEED=${1:-}
ONLY=${2:-}
ARGS=()
if [ -n "$ONLY" ]; then ARGS=("${SEED:-12345}" "$ONLY"); elif [ -n "$SEED" ]; then ARGS=("$SEED"); fi
CC=${CC:-gcc}
COMMON="-std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter"
WRAP="-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free,--wrap=pthread_cond_broadcast"
fail=0

W=$(mktemp -d "${TMPDIR:-/tmp}/tripi-sched-unit.XXXXXX") || exit 2
bash "$HERE/sched_gen_stubs.sh" "$W" || { echo "stub generation failed (kept $W)"; exit 1; }

build() { # $1 = sanitizer flags, $2 = output name
  echo "== $CC $COMMON $1 -fno-omit-frame-pointer -I$REPO/csrc -c $TEST"
  $CC $COMMON "$1" -fno-omit-frame-pointer -I"$REPO/csrc" -c "$TEST" -o "$W/$2.o" || return 1
  $CC $COMMON "$1" -fno-omit-frame-pointer -I"$REPO/csrc" -c "$REPO/csrc/tripi_hash.c" -o "$W/$2_hash.o" || return 1
  $CC $COMMON "$1" $WRAP "$W/$2.o" "$W/$2_hash.o" "$W/stubs.o" -pthread -lm -o "$W/$2" || return 1
}

# ---- ASan + UBSan + LSan ---------------------------------------------------------------
build "-fsanitize=address,undefined" sched_asan || { echo "asan build failed (kept $W)"; exit 1; }
echo "== ASan+UBSan run (LeakSanitizer verifies request storage is freed on every path)"
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" "$W/sched_asan" ${ARGS[@]+"${ARGS[@]}"}
rc=$?; echo "sched_unit_test (asan) exit=$rc"; [ $rc -ne 0 ] && fail=1

echo "== 40-seed sweep of the randomized tiny-ring differential test (ASan+UBSan)"
if [ ${#ARGS[@]} -ne 0 ]; then
  echo "(sweep skipped: a single seed/group was selected)"
else
  sweep_ok=0
  for seed in $(seq 1 40); do
    if ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" "$W/sched_asan" "$seed" > "$W/sweep.$seed.log" 2>&1; then
      sweep_ok=$((sweep_ok + 1)); rm -f "$W/sweep.$seed.log"
    else
      echo "seed $seed FAILED (see $W/sweep.$seed.log)"; fail=1
    fi
  done
  echo "seed sweep: $sweep_ok/40 passed"
fi

# ---- ThreadSanitizer ------------------------------------------------------------------
build "-fsanitize=thread" sched_tsan || { echo "tsan build failed (kept $W)"; exit 1; }
echo "== ThreadSanitizer run (producer thread vs. consumer: push/pop/drain)"
TSAN_OPTIONS="halt_on_error=1" "$W/sched_tsan" ${ARGS[@]+"${ARGS[@]}"} > "$W/tsan.log" 2>&1
rc=$?; echo "sched_unit_test (tsan) exit=$rc"; [ $rc -ne 0 ] && { tail -40 "$W/tsan.log"; fail=1; }
grep -q "ALL PASS" "$W/tsan.log" && echo "tsan: ALL PASS, no data races reported"

if [ $fail -eq 0 ]; then rm -rf "$W"; else echo "kept scratch dir: $W"; fi
echo "overall exit=$fail"
exit $fail
