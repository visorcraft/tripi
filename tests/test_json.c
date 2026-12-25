/*
 * test_json.c - JSON parser/writer, SipHash-2-4/CSPRNG, and hardening tests.
 */
#define _GNU_SOURCE

#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tripi_json.h"
#include "tripi_siphash.h"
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

    /* Phase 2a: SipHash-2-4 canonical reference vectors + CSPRNG entropy */
    {
        uint8_t vec15[15];
        for (int i = 0; i < 15; i++) vec15[i] = (uint8_t)i;
        uint64_t h0  = tripi_siphash24(vec15, 0u,  0x0706050403020100ULL, 0x0f0e0d0c0b0a0908ULL);
        uint64_t h15 = tripi_siphash24(vec15, 15u, 0x0706050403020100ULL, 0x0f0e0d0c0b0a0908ULL);
        EXPECT(h0  == 0x726fdb47dd0e0e31ULL, "SipHash-2-4 empty vector");
        EXPECT(h15 == 0xa129ca6149be45e5ULL, "SipHash-2-4 15-byte reference vector");

        uint8_t r1[32] = {0}, r2[32] = {0};
        EXPECT(tripi_csprng_bytes(r1, sizeof(r1)), "csprng r1");
        EXPECT(tripi_csprng_bytes(r2, sizeof(r2)), "csprng r2");
        EXPECT(memcmp(r1, r2, sizeof(r1)) != 0, "csprng distinct");
    }

    /* Phase 2a: >=128-char RFC 8259 numbers + strict overflow check + KeySet */
    {
        char num305[320];
        num305[0] = '0'; num305[1] = '.';
        memset(num305 + 2, '0', 300u);
        num305[302] = '1'; num305[303] = '\0';
        char err[128] = {0};
        TriPiJson *jn = tripi_json_parse_ex(num305, strlen(num305), TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        double dv = 0.0;
        bool ok_num = (jn != NULL && tripi_json_as_f64_finite(jn, &dv) && fabs(dv - 1e-301) < 1e-307);
        tripi_json_free(jn);
        EXPECT(ok_num, "304-char RFC 8259 finite decimal parses in strict mode");

        char num400[410];
        num400[0] = '1';
        memset(num400 + 1, '0', 399u);
        num400[400] = '\0';
        TriPiJson *jovf = tripi_json_parse_ex(num400, 400u, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        tripi_json_free(jovf);
        EXPECT(jovf == NULL, "400-digit overflowing number rejected in strict mode");

        TriPiJsonBuf kjb;
        tripi_jb_init(&kjb, 1024);
        tripi_jb_putc(&kjb, '{');
        for (int i = 0; i < 64; i++) {
            if (i > 0) tripi_jb_putc(&kjb, ',');
            tripi_jb_printf(&kjb, "\"key_%03d\":%d", i, i);
        }
        tripi_jb_putc(&kjb, '}');
        TriPiJson *jks = tripi_json_parse_ex(kjb.buf, kjb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        bool ok_ks = (jks != NULL && tripi_json_len(jks) == 64u);
        tripi_json_free(jks);
        EXPECT(ok_ks, "strict KeySet parses 64 distinct keys");

        kjb.len--;
        tripi_jb_puts(&kjb, ",\"key_000\":999}");
        TriPiJson *jdup = tripi_json_parse_ex(kjb.buf, kjb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        tripi_json_free(jdup);
        tripi_jb_free(&kjb);
        EXPECT(jdup == NULL, "strict KeySet rejects duplicate key");
    }

    /* Phase 2a: tripi_json_parse_file() rejects symlinks, FIFOs, dirs, and devices */
    {
        char dir_tmpl[] = "/tmp/tripi_test_json_XXXXXX";
        char *dir = mkdtemp(dir_tmpl);
        EXPECT(dir != NULL, "mkdtemp for parse_file");
        char reg[512], sym[512], fifo[512];
        snprintf(reg, sizeof(reg), "%s/ok.json", dir);
        snprintf(sym, sizeof(sym), "%s/sym.json", dir);
        snprintf(fifo, sizeof(fifo), "%s/pipe.json", dir);

        int fd = open(reg, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        bool wrote = false;
        if (fd >= 0) {
            const char *txt = "{\"a\":7}";
            wrote = (write(fd, txt, strlen(txt)) == (ssize_t)strlen(txt));
            close(fd);
        }
        bool mk_ok = wrote && (symlink(reg, sym) == 0) && (mkfifo(fifo, 0600) == 0);
        TriPiJson *jf_ok   = mk_ok ? tripi_json_parse_file(reg) : NULL;
        TriPiJson *jf_sym  = mk_ok ? tripi_json_parse_file(sym) : NULL;
        TriPiJson *jf_fifo = mk_ok ? tripi_json_parse_file(fifo) : NULL;
        TriPiJson *jf_dir  = mk_ok ? tripi_json_parse_file(dir) : NULL;
        TriPiJson *jf_dev  = mk_ok ? tripi_json_parse_file("/dev/null") : NULL;

        bool file_ok = (jf_ok != NULL && tripi_json_get_i64(jf_ok, "a", 0) == 7);
        bool rej_ok  = (jf_sym == NULL && jf_fifo == NULL && jf_dir == NULL && jf_dev == NULL);
        tripi_json_free(jf_ok);
        tripi_json_free(jf_sym);
        tripi_json_free(jf_fifo);
        tripi_json_free(jf_dir);
        tripi_json_free(jf_dev);
        unlink(fifo);
        unlink(sym);
        unlink(reg);
        (void)rmdir(dir);

        EXPECT(mk_ok && file_ok, "tripi_json_parse_file accepts regular JSON file");
        EXPECT(rej_ok, "tripi_json_parse_file rejects symlink, FIFO, dir, and /dev/null");
    }
    return 0;
}
