// Host-native ASan/UBSan unit tests for KV compaction & prefix-copy hardening.
#include "tripi_kv.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

typedef struct {
    TriPiKvCache kv;
    uint8_t     *k_buf;
    uint8_t     *v_buf;
    size_t       bytes;
} TestKv;

static void test_kv_init(TestKv *t, uint32_t cap, uint32_t stride, uint32_t pos) {
    memset(t, 0, sizeof(*t));
    t->bytes = (size_t)cap * stride;
    t->k_buf = (uint8_t *)calloc(1, t->bytes);
    t->v_buf = (uint8_t *)calloc(1, t->bytes);
    for (uint32_t r = 0; r < cap; r++) {
        memset(t->k_buf + (size_t)r * stride, (int)(0x10u + r), stride);
        memset(t->v_buf + (size_t)r * stride, (int)(0x80u + r), stride);
    }
    t->kv.k.data = t->k_buf;
    t->kv.k.capacity_bytes = t->bytes;
    t->kv.k.token_stride = stride;
    t->kv.k.head_stride = stride;
    t->kv.k.kv_heads = 1;
    t->kv.k.head_dim = stride / 2u;
    t->kv.k.capacity_tokens = cap;
    t->kv.k.format = TRIPI_KV_F16;

    t->kv.v = t->kv.k;
    t->kv.v.data = t->v_buf;

    t->kv.position = pos;
    t->kv.window = 64;
    t->kv.sinks = 4;
    t->kv.ring_start = 0;
}

static void test_kv_free(TestKv *t) {
    free(t->k_buf);
    free(t->v_buf);
    memset(t, 0, sizeof(*t));
}

static int row_has_byte(const uint8_t *buf, uint32_t row, uint32_t stride, uint8_t expected) {
    const uint8_t *p = buf + (size_t)row * stride;
    for (uint32_t i = 0; i < stride; i++) {
        if (p[i] != expected) return 0;
    }
    return 1;
}

static void test_valid_strictly_increasing_compaction(void) {
    const uint32_t cap = 10;
    const uint32_t stride = 16;
    TestKv t;
    test_kv_init(&t, cap, stride, 9);

    // Compact rows at base_pos=2 keeping offsets [0, 2, 5] -> rows 2, 4, 7 move to 2, 3, 4
    const int32_t offs[] = {0, 2, 5};
    int rc = tripi_kv_compact_rows_inplace(&t.kv, 2, offs, 3);
    CHECK(rc == 0, "valid strictly increasing compaction returns 0");
    CHECK(t.kv.position == 5, "position updated to base_pos + n_keep");
    // Prefix rows 0, 1 untouched
    CHECK(row_has_byte(t.k_buf, 0, stride, 0x10), "prefix K row 0 untouched");
    CHECK(row_has_byte(t.k_buf, 1, stride, 0x11), "prefix K row 1 untouched");
    // Compacted rows 2, 3, 4 match original rows 2, 4, 7
    CHECK(row_has_byte(t.k_buf, 2, stride, 0x12), "compacted K row 2 == old row 2");
    CHECK(row_has_byte(t.k_buf, 3, stride, 0x14), "compacted K row 3 == old row 4");
    CHECK(row_has_byte(t.k_buf, 4, stride, 0x17), "compacted K row 4 == old row 7");
    CHECK(row_has_byte(t.v_buf, 2, stride, 0x82), "compacted V row 2 == old row 2");
    CHECK(row_has_byte(t.v_buf, 3, stride, 0x84), "compacted V row 3 == old row 4");
    CHECK(row_has_byte(t.v_buf, 4, stride, 0x87), "compacted V row 4 == old row 7");

    // Non-zero first offset [1, 3, 4] at base_pos=5 -> rows 6, 8, 9 move to 5, 6, 7
    const int32_t offs2[] = {1, 3, 4};
    rc = tripi_kv_compact_rows_inplace(&t.kv, 5, offs2, 3);
    CHECK(rc == 0, "valid shifted strictly increasing compaction returns 0");
    CHECK(t.kv.position == 8, "position updated to 8");
    CHECK(row_has_byte(t.k_buf, 5, stride, 0x16), "compacted K row 5 == old row 6");
    CHECK(row_has_byte(t.k_buf, 6, stride, 0x18), "compacted K row 6 == old row 8");
    CHECK(row_has_byte(t.k_buf, 7, stride, 0x19), "compacted K row 7 == old row 9");

    // Zero-keep truncation with NULL offsets
    rc = tripi_kv_compact_rows_inplace(&t.kv, 3, NULL, 0);
    CHECK(rc == 0, "n_keep=0 with NULL offsets succeeds");
    CHECK(t.kv.position == 3, "position truncated to base_pos");

    // Boundary base_pos == cap, n_keep == 0
    rc = tripi_kv_compact_rows_inplace(&t.kv, cap, NULL, 0);
    CHECK(rc == 0, "base_pos==cap with n_keep=0 succeeds");
    CHECK(t.kv.position == cap, "position updated to cap");

    test_kv_free(&t);
}

static void test_non_monotonic_zero_mutation(void) {
    const uint32_t cap = 8;
    const uint32_t stride = 16;
    TestKv t;
    test_kv_init(&t, cap, stride, 7);

    uint8_t *k_orig = (uint8_t *)malloc(t.bytes);
    uint8_t *v_orig = (uint8_t *)malloc(t.bytes);
    memcpy(k_orig, t.k_buf, t.bytes);
    memcpy(v_orig, t.v_buf, t.bytes);

    // [1, 0]: first entry off=1 would have mutated row base_pos+0 if not pre-validated!
    const int32_t rev[] = {1, 0};
    int rc = tripi_kv_compact_rows_inplace(&t.kv, 2, rev, 2);
    CHECK(rc == -1, "[1, 0] rejected with -1");
    CHECK(t.kv.position == 7, "[1, 0] leaves position unchanged");
    CHECK(memcmp(t.k_buf, k_orig, t.bytes) == 0, "[1, 0] zero K mutation");
    CHECK(memcmp(t.v_buf, v_orig, t.bytes) == 0, "[1, 0] zero V mutation");

    // Duplicate offsets [1, 1]
    const int32_t dup[] = {1, 1};
    rc = tripi_kv_compact_rows_inplace(&t.kv, 2, dup, 2);
    CHECK(rc == -1, "[1, 1] rejected with -1");
    CHECK(memcmp(t.k_buf, k_orig, t.bytes) == 0, "[1, 1] zero K mutation");
    CHECK(memcmp(t.v_buf, v_orig, t.bytes) == 0, "[1, 1] zero V mutation");

    // Later non-monotonic [1, 3, 2]
    const int32_t late_rev[] = {1, 3, 2};
    rc = tripi_kv_compact_rows_inplace(&t.kv, 2, late_rev, 3);
    CHECK(rc == -1, "[1, 3, 2] rejected with -1");
    CHECK(memcmp(t.k_buf, k_orig, t.bytes) == 0, "[1, 3, 2] zero K mutation");
    CHECK(memcmp(t.v_buf, v_orig, t.bytes) == 0, "[1, 3, 2] zero V mutation");

    // Negative offset [1, -1]
    const int32_t neg[] = {1, -1};
    rc = tripi_kv_compact_rows_inplace(&t.kv, 2, neg, 2);
    CHECK(rc == -1, "[1, -1] rejected with -1");
    CHECK(memcmp(t.k_buf, k_orig, t.bytes) == 0, "[1, -1] zero K mutation");
    CHECK(memcmp(t.v_buf, v_orig, t.bytes) == 0, "[1, -1] zero V mutation");

    // NULL offsets with n_keep > 0
    rc = tripi_kv_compact_rows_inplace(&t.kv, 2, NULL, 1);
    CHECK(rc == -1, "NULL offsets with n_keep>0 rejected with -1");
    CHECK(memcmp(t.k_buf, k_orig, t.bytes) == 0, "NULL offsets zero K mutation");

    free(k_orig);
    free(v_orig);
    test_kv_free(&t);
}

static void test_uint32_overflow_and_oob_rejection(void) {
    const uint32_t cap = 8;
    const uint32_t stride = 16;
    TestKv t;
    test_kv_init(&t, cap, stride, 6);

    uint8_t *k_orig = (uint8_t *)malloc(t.bytes);
    uint8_t *v_orig = (uint8_t *)malloc(t.bytes);
    memcpy(k_orig, t.k_buf, t.bytes);
    memcpy(v_orig, t.v_buf, t.bytes);

    const int32_t zero[] = {0};

    // UINT32_MAX + 1 wraps to 0 in uint32_t; subtraction check must reject with -4
    int rc = tripi_kv_compact_rows_inplace(&t.kv, UINT32_MAX, zero, 1);
    CHECK(rc == -4, "base_pos=UINT32_MAX, n_keep=1 rejected with -4");
    CHECK(t.kv.position == 6, "overflow leaves position unchanged");
    CHECK(memcmp(t.k_buf, k_orig, t.bytes) == 0, "overflow zero K mutation");

    // 1 + UINT32_MAX wraps to 0
    rc = tripi_kv_compact_rows_inplace(&t.kv, 1, zero, UINT32_MAX);
    CHECK(rc == -4, "base_pos=1, n_keep=UINT32_MAX rejected with -4");

    // UINT32_MAX - 2 + 4 wraps to 1 <= cap
    rc = tripi_kv_compact_rows_inplace(&t.kv, UINT32_MAX - 2u, zero, 4);
    CHECK(rc == -4, "base_pos=UINT32_MAX-2, n_keep=4 rejected with -4");

    // base_pos > cap with n_keep=0
    rc = tripi_kv_compact_rows_inplace(&t.kv, cap + 1u, NULL, 0);
    CHECK(rc == -4, "base_pos=cap+1, n_keep=0 rejected with -4");

    // Out-of-bounds offset at exact boundary: cap=8, base_pos=3 => avail=5, off=5 is OOB
    // First entry off=1 would have mutated row 3 if not pre-validated!
    const int32_t oob[] = {1, 5};
    rc = tripi_kv_compact_rows_inplace(&t.kv, 3, oob, 2);
    CHECK(rc == -1, "off == cap - base_pos rejected with -1");
    CHECK(t.kv.position == 6, "OOB leaves position unchanged");
    CHECK(memcmp(t.k_buf, k_orig, t.bytes) == 0, "OOB zero K mutation");
    CHECK(memcmp(t.v_buf, v_orig, t.bytes) == 0, "OOB zero V mutation");

    // INT32_MAX offset
    const int32_t huge_off[] = {1, INT32_MAX};
    rc = tripi_kv_compact_rows_inplace(&t.kv, 3, huge_off, 2);
    CHECK(rc == -1, "INT32_MAX offset rejected with -1");
    CHECK(memcmp(t.k_buf, k_orig, t.bytes) == 0, "INT32_MAX offset zero K mutation");

    // Multi-layer pre-validation: layer 1 has smaller capacity than layer 0
    CHECK(tripi_kv_validate_compact_rows(16, 4, (const int32_t[]){1, 5}, 2) == 0,
          "layer 0 cap=16 accepts [1, 5] at base_pos=4");
    CHECK(tripi_kv_validate_compact_rows(8, 4, (const int32_t[]){1, 5}, 2) == -1,
          "layer 1 cap=8 rejects [1, 5] at base_pos=4 before layer 0 mutates");

    free(k_orig);
    free(v_orig);
    test_kv_free(&t);
}

static void test_copy_prefix_past_position(void) {
    const uint32_t cap = 16;
    const uint32_t stride = 16;
    TestKv src, dst;
    test_kv_init(&src, cap, stride, 4);
    test_kv_init(&dst, cap, stride, 2);
    memset(dst.k_buf, 0xCC, dst.bytes);
    memset(dst.v_buf, 0xDD, dst.bytes);

    uint8_t *dst_k_orig = (uint8_t *)malloc(dst.bytes);
    uint8_t *dst_v_orig = (uint8_t *)malloc(dst.bytes);
    memcpy(dst_k_orig, dst.k_buf, dst.bytes);
    memcpy(dst_v_orig, dst.v_buf, dst.bytes);

    // Copying 5 tokens when src.position == 4 (even though capacity == 16) must fail
    int rc = tripi_kv_copy_prefix_rows(&dst.kv, &src.kv, 5);
    CHECK(rc == -4, "copy_prefix past src->position rejected with -4");
    CHECK(dst.kv.position == 2, "rejected copy_prefix leaves dst.position unchanged");
    CHECK(memcmp(dst.k_buf, dst_k_orig, dst.bytes) == 0, "rejected copy_prefix zero K mutation");
    CHECK(memcmp(dst.v_buf, dst_v_orig, dst.bytes) == 0, "rejected copy_prefix zero V mutation");

    // Copying exactly src.position == 4 succeeds
    src.kv.window = 128;
    src.kv.sinks = 8;
    src.kv.ring_start = 1;
    rc = tripi_kv_copy_prefix_rows(&dst.kv, &src.kv, 4);
    CHECK(rc == 0, "copy_prefix == src->position succeeds");
    CHECK(dst.kv.position == 4, "dst.position updated to 4");
    CHECK(dst.kv.window == 128 && dst.kv.sinks == 8 && dst.kv.ring_start == 1,
          "dst metadata copied from src");
    for (uint32_t r = 0; r < 4; r++) {
        CHECK(row_has_byte(dst.k_buf, r, stride, (uint8_t)(0x10u + r)), "copied K row matches src");
        CHECK(row_has_byte(dst.v_buf, r, stride, (uint8_t)(0x80u + r)), "copied V row matches src");
    }
    // Rows >= 4 in dst remain untouched
    CHECK(row_has_byte(dst.k_buf, 4, stride, 0xCC), "dst K row 4 untouched");
    CHECK(row_has_byte(dst.v_buf, 4, stride, 0xDD), "dst V row 4 untouched");

    // Self-copy prefix truncation (no memcpy overlap UB)
    rc = tripi_kv_copy_prefix_rows(&dst.kv, &dst.kv, 3);
    CHECK(rc == 0, "self copy_prefix <= position succeeds");
    CHECK(dst.kv.position == 3, "self copy_prefix updates position to 3");

    // Self-copy past current position rejected
    rc = tripi_kv_copy_prefix_rows(&dst.kv, &dst.kv, 4);
    CHECK(rc == -4, "self copy_prefix past position rejected");

    // Copying 0 tokens when src.position == 0 succeeds
    src.kv.position = 0;
    rc = tripi_kv_copy_prefix_rows(&dst.kv, &src.kv, 0);
    CHECK(rc == 0, "copy_prefix n_tokens=0 when src.position=0 succeeds");
    CHECK(dst.kv.position == 0, "dst.position updated to 0");

    // Format mismatch rejected
    dst.kv.k.format = TRIPI_KV_Q8_0;
    src.kv.position = 2;
    rc = tripi_kv_copy_prefix_rows(&dst.kv, &src.kv, 1);
    CHECK(rc == -1, "copy_prefix format mismatch rejected with -1");

    free(dst_k_orig);
    free(dst_v_orig);
    test_kv_free(&src);
    test_kv_free(&dst);
}

int main(void) {
    test_valid_strictly_increasing_compaction();
    test_non_monotonic_zero_mutation();
    test_uint32_overflow_and_oob_rejection();
    test_copy_prefix_past_position();

    printf("test_kv_compact_unit: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
