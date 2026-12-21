#!/bin/bash
# Mutation check for tests/host/test_sched_unit.c: each mutant is csrc/tripi_scheduler.c with ONE line
# damaged, in a scratch copy (the source tree is never modified).  M1..M3 are the exact defects the
# suite caught during development, M4..M12 cover the remaining queue and adaptive-B rules.  The suite
# must FAIL on every mutant (a failed assertion, a sanitizer report, or a timeout on a hang); a
# surviving mutant means the test no longer covers the rule it damages.
#
# usage: tests/host/mutate.sh      (manual: compiles 12 sanitized mutants; run it after changing the
#                                  scheduler or the test.  Not part of `make test-sched-unit`.)
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
TEST="$HERE/test_sched_unit.c"
CC=${CC:-gcc}
COMMON="-std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter"
WRAP="-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free,--wrap=pthread_cond_broadcast"
W=$(mktemp -d "${TMPDIR:-/tmp}/tripi-sched-mutate.XXXXXX") || exit 2
M="$W/mut"
mkdir -p "$M"
bash "$HERE/sched_gen_stubs.sh" "$W" || { echo "stub generation failed (kept $W)"; exit 2; }
$CC $COMMON -fsanitize=address,undefined -fno-omit-frame-pointer -I"$REPO/csrc" -c "$REPO/csrc/tripi_hash.c" -o "$W/hash.o" || { echo "hash compile failed"; exit 2; }

# name ~ sed expression ~ test group(s)   ('~' because C expressions contain '|')
MUTANTS=(
 'M1_idx_growth_unmasked_head~s/uint32_t h = r->sse_fhead \& (ocap - 1u);/uint32_t h = r->sse_fhead;/~1c'
 'M2_idx_growth_head_not_normalized~/^\s*r->sse_fhead = h;$/d~1c'
 'M3_drain_slice_not_bounded_by_live~s/ \&\& n < r->sse_fcount) {/) {/~3d'
 'M4_efd_no_signal_on_empty~s/if (was_empty || hit_hard) efd_signal/{ (void)was_empty; } if (hit_hard) efd_signal/~4'
 'M5_resume_strictly_below_half~s/r->queued_bytes <= (r->high_water_bytes \/ 2u)) {/r->queued_bytes < (r->high_water_bytes \/ 2u)) {/~3'
 'M6_adaptive_margin_zero~s/(1.0 - margin) \* est\[best\]/1.0 * est[best]/~5'
 'M7_trust_off_by_one~s/samples\[c\] >= (uint32_t)trusted_min/samples[c] > (uint32_t)trusted_min/~5'
 'M8_hysteresis_after_one_eval~s/if (\*streak_io >= 2) {/if (*streak_io >= 1) {/~5'
 'M9_explore_every_17~s/^#define SCHED_ADAPTIVE_EXPLORE_EVERY  16/#define SCHED_ADAPTIVE_EXPLORE_EVERY 17/~6'
 'M10_cap_never_lowers~s/if (cap <= 0 || cap >= base_eff) {/if (1) {/~6'
 'M11_idx_ring_never_grows~s/if (r->sse_fcount == r->sse_fcap) {/if (0) {/~1c'
 'M12_push_ignores_byte_wrap~s/if (pos + len <= r->sse_cap) {/if (1) {/~1c'
)

caught=0; total=0
for spec in "${MUTANTS[@]}"; do
  IFS='~' read -r name expr grp <<< "$spec"
  total=$((total + 1))
  mkdir -p "$M/$name"
  # shellcheck disable=SC2001
  sed -e "$expr" "$REPO/csrc/tripi_scheduler.c" > "$M/$name/tripi_scheduler.c"
  if cmp -s "$REPO/csrc/tripi_scheduler.c" "$M/$name/tripi_scheduler.c"; then
    echo "$name: SED DID NOT APPLY (expression matches nothing) -> check is void"; continue
  fi
  if ! $CC $COMMON -fsanitize=address,undefined -fno-omit-frame-pointer -I"$M/$name" -I"$REPO/csrc" -c "$TEST" -o "$M/$name/test.o" 2> "$M/$name/build.log"; then
    echo "$name: BUILD FAILED (mutant not valid C) -> check is void (see $M/$name/build.log)"; continue
  fi
  $CC $COMMON -fsanitize=address,undefined $WRAP "$M/$name/test.o" "$W/hash.o" "$W/stubs.o" -pthread -lm -o "$M/$name/test" || { echo "$name: LINK FAILED"; continue; }
  # sanitizer findings exit with a code here (no abort_on_error): a non-zero exit is all that is needed
  ASAN_OPTIONS="detect_leaks=1" UBSAN_OPTIONS="halt_on_error=1" timeout 120 "$M/$name/test" 12345 "$grp" > "$M/$name/run.log" 2>&1
  rc=$?
  how="exit=$rc"
  if [ $rc -eq 124 ]; then how="HUNG (killed after 120s)"; fi
  if [ $rc -ne 0 ]; then
    caught=$((caught + 1))
    why=$(grep -m1 -E "FAIL |ERROR: (Address|Thread)Sanitizer|runtime error" "$M/$name/run.log" | cut -c1-150)
    echo "$name: CAUGHT ($how) $why"
  else
    echo "$name: *** SURVIVED *** group $grp still passes with this defect"
  fi
done
echo "mutation check: $caught/$total mutants caught"
if [ $caught -eq $total ]; then rm -rf "$W"; else echo "kept scratch dir: $W"; fi
[ $caught -eq $total ]
