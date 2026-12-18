/*
 * test_json.c - JSON parser/writer and malformed-input fuzz safety tests.
 */
#define _GNU_SOURCE

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "tripi_json.h"
#include "test_harness.h"

int test_json(void) {
    const char *src = "{\"name\":\"TriPi\\nC11\",\"nums\":[1,2.5,-3],\"ok\":true,\"nil\":null,\"nested\":{\"k\":\"v\\\"q\"}}";
    TriPiJson *j = tripi_json_parse(src, strlen(src));
    EXPECT(j != NULL && j->type == TRIPI_JSON_OBJECT, "parse valid object");
    EXPECT(strcmp(tripi_json_get_str(j, "name", ""), "TriPi\nC11") == 0, "unescape newline");
    EXPECT(tripi_json_get_bool(j, "ok", false) == true, "bool true");
    const TriPiJson *arr = tripi_json_get(j, "nums");
    EXPECT(arr && tripi_json_len(arr) == 3, "array len 3");
    EXPECT(fabs(tripi_json_at(arr, 1)->v.num - 2.5) < 1e-6, "array float 2.5");
    const TriPiJson *nst = tripi_json_get(j, "nested");
    EXPECT(strcmp(tripi_json_get_str(nst, "k", ""), "v\"q") == 0, "nested quote escape");
    tripi_json_free(j);

    /* Fuzz malformed inputs (must return NULL cleanly, never crash) */
    const char *bad[] = { "", "{", "{\"a\":", "[1,2", "\"unclosed", "{\"a\":1} trailing", "tru", "1e99999999999" };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        TriPiJson *b = tripi_json_parse(bad[i], strlen(bad[i]));
        if (i < 7) EXPECT(b == NULL, "malformed json %zu should fail", i);
        tripi_json_free(b);
    }

    /* Builder roundtrip with control chars & quotes */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 64);
    tripi_jb_puts(&jb, "{\"txt\":");
    tripi_jb_cstr(&jb, "line1\nline2\t\"quoted\"\\slash");
    tripi_jb_puts(&jb, "}");
    TriPiJson *rt = tripi_json_parse(jb.buf, jb.len);
    EXPECT(rt != NULL, "re-parse builder output");
    EXPECT(strcmp(tripi_json_get_str(rt, "txt", ""), "line1\nline2\t\"quoted\"\\slash") == 0, "roundtrip string");
    tripi_json_free(rt);
    tripi_jb_free(&jb);
    return 0;
}
