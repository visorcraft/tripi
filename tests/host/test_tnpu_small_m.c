/*
 * test_tnpu_small_m.c - Host unit tests for W3c small-M NPU GEMM geometry planning
 *                       (TRIPI_NPU_SMALL_M=1 for M=1..4 vs bit-exact legacy M=5..8/default).
 */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Include the shared geometry plan helper directly from tripi_build_tnpu.c */
#define TRIPI_BUILD_TNPU_TEST_ONLY 1
#include "tripi_build_tnpu.c"

static void test_default_legacy_plan(void) {
    TriPiTnpuGeomPlan p;

    /* M=1..12 with small_m_opt=false must match legacy nrb=2, phys_m=24, cs_bytes=4608 */
    for (int m = 1; m <= 12; m++) {
        assert(tripi_tnpu_select_geom_plan(m, false, &p) == 0);
        assert(p.compact == true);
        assert(p.nrb == 2);
        assert(p.phys_m == 24);
        assert(p.iqr == (m + 3) / 4);
        assert(p.rows_g == m);
        assert(p.cs_bytes == 2ULL * 576ULL * 4ULL);
        assert(p.small_m_active == false);
    }

    /* M=24, 48 non-compact */
    assert(tripi_tnpu_select_geom_plan(24, false, &p) == 0);
    assert(p.compact == false && p.nrb == 2 && p.phys_m == 24 && p.iqr == 3 && p.rows_g == 0);
    assert(p.cs_bytes == 2ULL * 576ULL * 4ULL);

    assert(tripi_tnpu_select_geom_plan(48, false, &p) == 0);
    assert(p.compact == false && p.nrb == 4 && p.phys_m == 48 && p.iqr == 3 && p.rows_g == 0);
    assert(p.cs_bytes == 4ULL * 576ULL * 4ULL);

    printf("  [PASS] test_default_legacy_plan\n");
}

static void test_small_m_opt_in_plan(void) {
    TriPiTnpuGeomPlan p, leg;

    /* M=1..4 with small_m_opt=true: single row-block nrb=1, phys_m=12, cs_bytes=2304 (50% reduction) */
    for (int m = 1; m <= 4; m++) {
        assert(tripi_tnpu_select_geom_plan(m, true, &p) == 0);
        assert(tripi_tnpu_select_geom_plan(m, false, &leg) == 0);
        assert(p.compact == true);
        assert(p.small_m_active == true);
        assert(p.nrb == 1);
        assert(p.phys_m == 12);
        assert(p.iqr == 1);
        assert(p.rows_g == m);
        assert(p.cs_bytes == 576ULL * 4ULL);
        assert(p.cs_bytes * 2ULL == leg.cs_bytes);
        /* Verify cr = cs_bytes / crow (2304) == 1 is power of 2 for PF mode */
        uint64_t crow = 3ULL * 768ULL;
        assert(p.cs_bytes % crow == 0);
        uint64_t cr = p.cs_bytes / crow;
        assert(cr == 1 && (cr & (cr - 1ULL)) == 0);
    }

    /* M=5..12 and M=24,48 must stay 100% bit-identical to default even when small_m_opt=true */
    int keep_m[] = { 5, 6, 7, 8, 9, 10, 11, 12, 24, 48 };
    for (size_t i = 0; i < sizeof(keep_m) / sizeof(keep_m[0]); i++) {
        int m = keep_m[i];
        assert(tripi_tnpu_select_geom_plan(m, true, &p) == 0);
        assert(tripi_tnpu_select_geom_plan(m, false, &leg) == 0);
        assert(memcmp(&p, &leg, sizeof(p)) == 0);
        assert(p.small_m_active == false);
    }

    printf("  [PASS] test_small_m_opt_in_plan (M=1..4 tight nrb=1, M=5..8/24/48 bit-exact)\n");
}

static void test_invalid_geoms_and_env(void) {
    TriPiTnpuGeomPlan p;
    assert(tripi_tnpu_select_geom_plan(0, false, &p) != 0);
    assert(tripi_tnpu_select_geom_plan(-4, true, &p) != 0);
    assert(tripi_tnpu_select_geom_plan(13, true, &p) != 0);
    assert(tripi_tnpu_select_geom_plan(25, false, &p) != 0);
    assert(tripi_tnpu_select_geom_plan(1, false, NULL) != 0);

    unsetenv("TRIPI_NPU_SMALL_M");
    assert(tripi_tnpu_small_m_enabled() == false);
    setenv("TRIPI_NPU_SMALL_M", "0", 1);
    assert(tripi_tnpu_small_m_enabled() == false);
    setenv("TRIPI_NPU_SMALL_M", "1", 1);
    assert(tripi_tnpu_small_m_enabled() == true);
    setenv("TRIPI_NPU_SMALL_M", "true", 1);
    assert(tripi_tnpu_small_m_enabled() == true);
    unsetenv("TRIPI_NPU_SMALL_M");

    printf("  [PASS] test_invalid_geoms_and_env\n");
}

int main(void) {
    printf("=== W3c Small-M NPU Geometry Builder Unit Tests ===\n");
    test_default_legacy_plan();
    test_small_m_opt_in_plan();
    test_invalid_geoms_and_env();
    printf("ALL W3C SMALL-M TESTS PASSED\n");
    return 0;
}
