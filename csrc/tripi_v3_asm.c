/*
 * tripi_v3_asm.c - Pure-C Zhouyi V3 Compiler, VLIW Assembler, ELF32 Lifter & TCB Bundle Builder.
 */
#define _GNU_SOURCE

#include "tripi_v3_asm.h"
#include "tripi_hash.h"

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * String Builder Helpers
 * ============================================================================ */
void tripi_v3_sb_init(TriPiV3Sb *sb, size_t init_cap) {
    memset(sb, 0, sizeof(*sb));
    if (init_cap < 256) init_cap = 256;
    sb->data = (char *)malloc(init_cap);
    if (!sb->data) { sb->oom = true; return; }
    sb->data[0] = '\0';
    sb->cap = init_cap;
}

void tripi_v3_sb_free(TriPiV3Sb *sb) {
    if (!sb) return;
    free(sb->data);
    memset(sb, 0, sizeof(*sb));
}

static bool sb_reserve(TriPiV3Sb *sb, size_t extra) {
    if (sb->oom) return false;
    if (sb->len + extra + 1 <= sb->cap) return true;
    size_t nc = sb->cap ? sb->cap : 256;
    while (nc < sb->len + extra + 1) nc *= 2;
    char *p = (char *)realloc(sb->data, nc);
    if (!p) { sb->oom = true; return false; }
    sb->data = p;
    sb->cap = nc;
    return true;
}

void tripi_v3_sb_puts(TriPiV3Sb *sb, const char *s) {
    if (!s || sb->oom) return;
    size_t n = strlen(s);
    if (!sb_reserve(sb, n)) return;
    memcpy(sb->data + sb->len, s, n + 1);
    sb->len += n;
}

static void sb_putn(TriPiV3Sb *sb, const char *s, size_t n) {
    if (!s || n == 0 || sb->oom) return;
    if (!sb_reserve(sb, n)) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

void tripi_v3_sb_printf(TriPiV3Sb *sb, const char *fmt, ...) {
    if (sb->oom) return;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); sb->oom = true; return; }
    if (!sb_reserve(sb, (size_t)need)) { va_end(ap2); return; }
    vsnprintf(sb->data + sb->len, (size_t)need + 1, fmt, ap2);
    va_end(ap2);
    sb->len += (size_t)need;
}

static void v3_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

/* ============================================================================
 * Vendor libaiputoolchain.so Loader (btaipucc / btaipuas / btaipuld)
 * ============================================================================ */
typedef int (*fn_aipu_tool_t)(int argc, char **argv);

static pthread_mutex_t g_tc_mu = PTHREAD_MUTEX_INITIALIZER;
static bool            g_tc_ready = false;
static fn_aipu_tool_t  g_btaipucc = NULL;
static fn_aipu_tool_t  g_btaipuas = NULL;

static bool path_exists_f(const char *p) {
    struct stat st;
    return p && stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

int tripi_v3_toolchain_init(char *err_buf, size_t err_cap) {
    pthread_mutex_lock(&g_tc_mu);
    if (g_tc_ready) { pthread_mutex_unlock(&g_tc_mu); return 0; }

    const char *dir = getenv("ZHOUYI_TOOLCHAIN_DIR");
    if (!dir || !dir[0]) dir = "/usr/share/cix/lib/onnxruntime";

    char p_main[512];
    snprintf(p_main, sizeof(p_main), "%s/libaiputoolchain.so", dir);
    if (!path_exists_f(p_main)) {
        v3_err(err_buf, err_cap,
               "libaiputoolchain.so not found in %s (provided by CIX vendor package cix-npu-onnxruntime; "
               "set ZHOUYI_TOOLCHAIN_DIR or use prebuilt .tnpu bundles from the TriPi release)",
               dir);
        pthread_mutex_unlock(&g_tc_mu);
        return -1;
    }

    /* Preload sibling DT_NEEDED libraries with RTLD_LOCAL so LLVM 11 symbols stay isolated. */
    const char *deps[2][2] = {
        { "libaipu_buildtool.so", "libaipu_buildingtool.so" },
        { "libaipu_toolchain_core.so", "libaiputoolchain_core.so" },
    };
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            char dp[512];
            snprintf(dp, sizeof(dp), "%s/%s", dir, deps[i][j]);
            if (path_exists_f(dp)) {
                (void)dlopen(dp, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
                break;
            }
        }
    }

    void *dl = dlopen(p_main, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        v3_err(err_buf, err_cap, "dlopen(%s) failed: %s", p_main, dlerror());
        pthread_mutex_unlock(&g_tc_mu);
        return -1;
    }

    g_btaipucc = (fn_aipu_tool_t)dlsym(dl, "btaipucc");
    g_btaipuas = (fn_aipu_tool_t)dlsym(dl, "btaipuas");
    if (!g_btaipucc || !g_btaipuas) {
        v3_err(err_buf, err_cap, "missing btaipucc/btaipuas in %s", p_main);
        pthread_mutex_unlock(&g_tc_mu);
        return -1;
    }

    g_tc_ready = true;
    pthread_mutex_unlock(&g_tc_mu);
    return 0;
}

static int run_tool_locked(fn_aipu_tool_t fn, const char *name, const char **args, int nargs,
                           char *err_buf, size_t err_cap) {
    char **argv = (char **)calloc((size_t)nargs + 2, sizeof(char *));
    if (!argv) return -1;
    argv[0] = (char *)name;
    for (int i = 0; i < nargs; i++) argv[i + 1] = (char *)args[i];
    argv[nargs + 1] = NULL;
    int rc = fn(nargs + 1, argv);
    free(argv);
    if (rc != 0) {
        v3_err(err_buf, err_cap, "%s returned %d", name, rc);
        return -1;
    }
    return 0;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (nr != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = 0;
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

static int write_entire_file(const char *path, const void *data, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t nw = len ? fwrite(data, 1, len, fp) : 0;
    int rc = fclose(fp);
    return (nw == len && rc == 0) ? 0 : -1;
}

/* ============================================================================
 * Pure-C ELF32 Lifter (exact match to tinygrad/runtime/support/zhouyi/elf.py)
 * ============================================================================ */
static uint16_t rd_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static int32_t  rd_i32(const uint8_t *p) { int32_t  v; memcpy(&v, p, 4); return v; }
static void     wr_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static void     wr_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }

#define ELF_SHT_PROGBITS  1u
#define ELF_SHF_WRITE     0x1u
#define ELF_SHF_ALLOC     0x2u
#define ELF_SHF_EXECINSTR 0x4u
#define R_CP_REL_HI       6u
#define R_CP_REL_LO       7u
#define OPC_MOV           6u
#define OPC_MOVH          7u
#define OPC_SHIFT         21u
#define IMM_SHIFT         5u
#define IMM_MASK          0xFFFFu

typedef struct {
    const char *name;
    uint32_t typ, flags, addr, off, size, link, info, align, entsize;
} ElfSec;

static int elf32_lift(const uint8_t *obj, size_t obj_len, TriPiV3Image *out,
                      char *err_buf, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    if (!obj || obj_len < 52 || obj[0] != 0x7F || obj[1] != 'E' || obj[2] != 'L' || obj[3] != 'F') {
        v3_err(err_buf, err_cap, "invalid ELF32 object");
        return -1;
    }
    uint32_t shoff  = rd_u32(obj + 0x20);
    uint16_t shent  = rd_u16(obj + 0x2E);
    uint16_t shnum  = rd_u16(obj + 0x30);
    uint16_t shstr  = rd_u16(obj + 0x32);
    if (shent < 40 || shnum == 0 || shstr >= shnum ||
        (uint64_t)shoff + (uint64_t)shnum * shent > obj_len) {
        v3_err(err_buf, err_cap, "truncated ELF32 section headers");
        return -1;
    }

    const uint8_t *str_sh = obj + shoff + (size_t)shstr * shent;
    uint32_t stroff = rd_u32(str_sh + 16);
    uint32_t strsz  = rd_u32(str_sh + 20);
    if ((uint64_t)stroff + strsz > obj_len) { v3_err(err_buf, err_cap, "bad shstrtab"); return -1; }

    ElfSec *secs = (ElfSec *)calloc(shnum, sizeof(ElfSec));
    int32_t *pool_base = (int32_t *)malloc(shnum * sizeof(int32_t));
    if (!secs || !pool_base) { free(secs); free(pool_base); return -1; }

    int idx_text = -1, idx_rela = -1, idx_symtab = -1, idx_strtab = -1;
    for (uint16_t i = 0; i < shnum; i++) {
        const uint8_t *p = obj + shoff + (size_t)i * shent;
        uint32_t nmo = rd_u32(p + 0);
        if (nmo < strsz) {
            const uint8_t *nm = obj + stroff + nmo;
            if (!memchr(nm, '\0', (size_t)(strsz - nmo))) {
                v3_err(err_buf, err_cap, "unterminated shstrtab name for section %u", i);
                free(secs); free(pool_base); return -1;
            }
            secs[i].name = (const char *)nm;
        } else {
            secs[i].name = "";
        }
        secs[i].typ     = rd_u32(p + 4);
        secs[i].flags   = rd_u32(p + 8);
        secs[i].addr    = rd_u32(p + 12);
        secs[i].off     = rd_u32(p + 16);
        secs[i].size    = rd_u32(p + 20);
        secs[i].link    = rd_u32(p + 24);
        secs[i].info    = rd_u32(p + 28);
        secs[i].align   = rd_u32(p + 32);
        secs[i].entsize = rd_u32(p + 36);
        pool_base[i] = -1;
        if (strcmp(secs[i].name, ".text") == 0)      idx_text = i;
        else if (strcmp(secs[i].name, ".rela.text") == 0) idx_rela = i;
        else if (strcmp(secs[i].name, ".symtab") == 0)    idx_symtab = i;
        else if (strcmp(secs[i].name, ".strtab") == 0)    idx_strtab = i;
    }

    if (idx_text < 0 || (uint64_t)secs[idx_text].off + secs[idx_text].size > obj_len) {
        v3_err(err_buf, err_cap, "no valid .text section in ELF32 object");
        free(secs); free(pool_base); return -1;
    }

    /* Build constant pool from read-only SHF_ALLOC sections */
    size_t pool_len = 0, pool_cap = 0;
    for (uint16_t i = 0; i < shnum; i++) {
        if (secs[i].typ != ELF_SHT_PROGBITS) continue;
        if (!(secs[i].flags & ELF_SHF_ALLOC)) continue;
        if (secs[i].flags & (ELF_SHF_EXECINSTR | ELF_SHF_WRITE)) continue;
        if (secs[i].size == 0) continue;
        if ((uint64_t)secs[i].off + secs[i].size > obj_len) {
            v3_err(err_buf, err_cap, "rodata section out of bounds");
            free(secs); free(pool_base); return -1;
        }
        size_t al = secs[i].align > 1 ? (size_t)secs[i].align : 1u;
        if ((al & (al - 1u)) != 0 || al > (size_t)INT32_MAX) {
            v3_err(err_buf, err_cap, "invalid non-power-of-2 alignment %u in section %u", secs[i].align, i);
            free(secs); free(pool_base); return -1;
        }
        if (pool_len > (size_t)INT32_MAX - (al - 1u)) {
            v3_err(err_buf, err_cap, "rodata pool alignment overflow");
            free(secs); free(pool_base); return -1;
        }
        pool_len = (pool_len + al - 1u) & ~(al - 1u);
        if (secs[i].size > (size_t)INT32_MAX - pool_len) {
            v3_err(err_buf, err_cap, "rodata pool size overflow");
            free(secs); free(pool_base); return -1;
        }
        pool_base[i] = (int32_t)pool_len;
        pool_len += secs[i].size;
    }
    pool_cap = pool_len;
    uint8_t *rodata = pool_cap ? (uint8_t *)calloc(1, pool_cap) : NULL;
    if (pool_cap && !rodata) { free(secs); free(pool_base); return -1; }
    for (uint16_t i = 0; i < shnum; i++) {
        if (pool_base[i] >= 0) memcpy(rodata + pool_base[i], obj + secs[i].off, secs[i].size);
    }

    uint8_t *text = (uint8_t *)malloc(secs[idx_text].size ? secs[idx_text].size : 1);
    if (!text) { free(rodata); free(secs); free(pool_base); return -1; }
    memcpy(text, obj + secs[idx_text].off, secs[idx_text].size);
    size_t text_len = secs[idx_text].size;

    /* Apply cp-relative relocations (.rela.text) */
    if (idx_rela >= 0 && secs[idx_rela].size > 0) {
        if (idx_symtab < 0 || idx_strtab < 0 ||
            (uint64_t)secs[idx_rela].off + secs[idx_rela].size > obj_len ||
            (uint64_t)secs[idx_symtab].off + secs[idx_symtab].size > obj_len) {
            v3_err(err_buf, err_cap, "missing symtab/strtab for .rela.text");
            free(text); free(rodata); free(secs); free(pool_base); return -1;
        }
        uint32_t n_syms = secs[idx_symtab].size / 16u;
        uint32_t n_rels = secs[idx_rela].size / 12u;
        for (uint32_t j = 0; j < n_rels; j++) {
            const uint8_t *rp = obj + secs[idx_rela].off + (size_t)j * 12u;
            uint32_t r_off  = rd_u32(rp + 0);
            uint32_t r_info = rd_u32(rp + 4);
            int32_t  r_add  = rd_i32(rp + 8);
            uint32_t r_typ  = r_info & 0xFFu;
            uint32_t r_si   = r_info >> 8;
            if (r_typ != R_CP_REL_HI && r_typ != R_CP_REL_LO) {
                v3_err(err_buf, err_cap, "unsupported ELF reloc type=%u at .text+0x%x", r_typ, r_off);
                free(text); free(rodata); free(secs); free(pool_base); return -1;
            }
            if (r_si >= n_syms || (uint64_t)r_off + 4u > text_len) {
                v3_err(err_buf, err_cap, "reloc out of bounds");
                free(text); free(rodata); free(secs); free(pool_base); return -1;
            }
            const uint8_t *sp = obj + secs[idx_symtab].off + (size_t)r_si * 16u;
            uint32_t sval  = rd_u32(sp + 4);
            uint16_t shndx = rd_u16(sp + 14);
            if (shndx >= shnum || pool_base[shndx] < 0) {
                v3_err(err_buf, err_cap, "cp-rel reloc targets non-rodata section %u", shndx);
                free(text); free(rodata); free(secs); free(pool_base); return -1;
            }
            int64_t val = (int64_t)pool_base[shndx] + (int64_t)sval + (int64_t)r_add;
            if (val < 0 || (uint64_t)val > pool_len) {
                v3_err(err_buf, err_cap, "cp-rel value %lld outside pool %zu", (long long)val, pool_len);
                free(text); free(rodata); free(secs); free(pool_base); return -1;
            }
            uint32_t w = rd_u32(text + r_off);
            uint32_t want = (r_typ == R_CP_REL_LO) ? OPC_MOV : OPC_MOVH;
            if (((w >> OPC_SHIFT) & 0x7u) != want || ((w >> IMM_SHIFT) & IMM_MASK) != 0) {
                v3_err(err_buf, err_cap, "bad cp-rel instruction word 0x%08x at +0x%x", w, r_off);
                free(text); free(rodata); free(secs); free(pool_base); return -1;
            }
            uint32_t imm = (uint32_t)((r_typ == R_CP_REL_LO) ? val : (val >> 16)) & IMM_MASK;
            wr_u32(text + r_off, w | (imm << IMM_SHIFT));
        }
    }

    free(secs);
    free(pool_base);
    out->text       = text;
    out->text_len   = text_len;
    out->rodata     = rodata;
    out->rodata_len = pool_len;
    return 0;
}

void tripi_v3_image_free(TriPiV3Image *img) {
    if (!img) return;
    free(img->text);
    free(img->rodata);
    memset(img, 0, sizeof(*img));
}

/* ============================================================================
 * Vector Table, FP Enable, Task Prologue & Epilogue Generators
 * ============================================================================ */
static void sb_append_fp_enable(TriPiV3Sb *sb) {
    tripi_v3_sb_puts(sb,
        "\t{ mfctrl1 r9, 2; }\n"
        "\t{ bfs r9, r9, 31, 0; }\n"
        "\t{ mtctrl1 r9, 2; }\n"
        "\t{ mfctrl1 r9, 0x10; }\n"
        "\t{ bfs r9, r9, 31, 0; }\n"
        "\t{ mtctrl1 r9, 0x10; }\n");
}

static void sb_append_epilogue(TriPiV3Sb *sb, int idx) {
    tripi_v3_sb_printf(sb,
        "\t{ mfctrl0 r2, 0x82; }\n"
        "\t{ orl r2, r2, 4; }\n"
        "\t{ mtctrl0 r2, 0x82; }\n"
        "\t{ mfctrl0 r3, 0x90; }\n"
        "\t{ movh r3, 381; }\n"
        "\t{ mtctrl0 r3, 0x90; }\n"
        ".Lflush%d:\n"
        "\t{ mfctrl0 r2, 0x82; }\n"
        "\t{ andl r2, r2, 4; }\n"
        "\t{ cbnz r2, .Lflush%d; }\n"
        "\t{ wfe r0, 0; }\n"
        "\t{ exit; }\n",
        idx, idx);
}

static void sb_append_cl_vectors(TriPiV3Sb *sb) {
    tripi_v3_sb_puts(sb,
        "\t.text\n"
        "\t.globl _entry\n"
        "\t.p2align 4\n"
        "_entry:\n"
        "\t{ b .Lmain; }\n");
    for (int k = 1; k < 16; k++) {
        tripi_v3_sb_printf(sb, "\t{ mov r3, %d; b .Lexc; }\n", k);
    }
    tripi_v3_sb_puts(sb,
        ".Lhang:\n"
        "\t{ b .Lhang; }\n"
        ".Lexc:\n"
        "\t{ mfctrl0 r2, 20; }\n");
    for (int i = 0; i < 8; i++) tripi_v3_sb_puts(sb, "\t{ nop; }\n");
    tripi_v3_sb_puts(sb, "\t{ ld r2, [r2+60]; }\n");
    for (int i = 0; i < 8; i++) tripi_v3_sb_puts(sb, "\t{ nop; }\n");
    tripi_v3_sb_puts(sb,
        "\t{ st r3, [r2+0]; }\n"
        "\t{ mfctrl0 r2, 0x82; }\n"
        "\t{ orl r2, r2, 4; }\n"
        "\t{ mtctrl0 r2, 0x82; }\n"
        "\t{ mfctrl0 r3, 0x90; }\n"
        "\t{ movh r3, 381; }\n"
        "\t{ mtctrl0 r3, 0x90; }\n"
        ".Lmf:\n"
        "\t{ mfctrl0 r2, 0x82; }\n"
        "\t{ andl r2, r2, 4; }\n"
        "\t{ cbnz r2, .Lmf; }\n"
        "\t{ b .Lhang; }\n"
        ".Lmain:\n");
    sb_append_fp_enable(sb);
}

static void sb_append_vliw_vectors_prologue(TriPiV3Sb *sb, int nargs, bool enable_fp) {
    tripi_v3_sb_puts(sb,
        "\t.text\n"
        "\t.globl _entry\n"
        "\t.p2align 4\n"
        "_entry:\n"
        "\t{ b .Lmain; }\n");
    for (int k = 1; k < 16; k++) tripi_v3_sb_puts(sb, "\t{ b .Lhang; }\n");
    tripi_v3_sb_puts(sb,
        ".Lhang:\n"
        "\t{ b .Lhang; }\n"
        ".Lmain:\n");
    if (enable_fp) sb_append_fp_enable(sb);
    tripi_v3_sb_puts(sb,
        "\t{ xor sdp, sdp, sdp; mov lp, -32768; movh p7, 0; mfctrl0 tcbp, 20; }\n"
        "\t{ movh lp, -1536; bfs sdp, sdp, 27, 4; ld sp, [tcbp+52]; }\n"
        "\t{ ld pp, [tcbp+56]; }\n");
    for (int i = 0; i < nargs; i += 2) {
        if (i + 1 < nargs) {
            tripi_v3_sb_printf(sb, "\t{ ld r%d, [pp+%d]; ld r%d, [pp+%d]; }\n",
                               i, i * 4, i + 1, (i + 1) * 4);
        } else {
            tripi_v3_sb_printf(sb, "\t{ ld r%d, [pp+%d]; }\n", i, i * 4);
        }
    }
    tripi_v3_sb_puts(sb, "\t{ ld dp, [tcbp+60]; ld cp, [tcbp+64]; }\n");
}

static bool is_ident_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static bool line_is_br_ra(const char *s, size_t n) {
    size_t i = 0;
    while (i < n && (s[i] == ' ' || s[i] == '\t')) i++;
    if (i + 2 > n || s[i] != 'b' || s[i + 1] != 'r') return false;
    i += 2;
    if (i >= n || (s[i] != ' ' && s[i] != '\t')) return false;
    while (i < n && (s[i] == ' ' || s[i] == '\t')) i++;
    if (i + 2 > n || s[i] != 'r' || s[i + 1] != 'a') return false;
    i += 2;
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == ';' || s[i] == '\r')) i++;
    return i == n;
}

static bool line_should_drop(const char *s, size_t n) {
    size_t i = 0;
    while (i < n && (s[i] == ' ' || s[i] == '\t')) i++;
    const char *p = s + i;
    size_t r = n - i;
    static const char *const DROPS[] = { ".file", ".ident", ".globl", ".type", ".size" };
    for (size_t k = 0; k < 5; k++) {
        size_t dl = strlen(DROPS[k]);
        if (r >= dl && memcmp(p, DROPS[k], dl) == 0 &&
            (r == dl || p[dl] == ' ' || p[dl] == '\t' || p[dl] == '\r')) return true;
    }
    /* Check .note.GNU-stack anywhere on line */
    for (size_t j = 0; j + 15 <= n; j++) {
        if (memcmp(s + j, ".note.GNU-stack", 15) == 0) return true;
    }
    return false;
}

static bool asm_has_bl_call(const char *s) {
    for (const char *p = s; *p; p++) {
        if (p[0] == 'b' && p[1] == 'l' && (p[2] == ' ' || p[2] == '\t')) {
            if (p == s || !is_ident_char(p[-1])) {
                const char *q = p + 3;
                while (*q == ' ' || *q == '\t') q++;
                if (isalpha((unsigned char)*q) || *q == '_') return true;
            }
        }
    }
    return false;
}

static void rm_tmpdir_files(const char *td) {
    char p[256];
    const char *fs[] = { "k.cl", "k.s", "img.s", "img.o" };
    for (int i = 0; i < 4; i++) {
        snprintf(p, sizeof(p), "%s/%s", td, fs[i]);
        unlink(p);
    }
    rmdir(td);
}

int tripi_v3_compile_cl(const char *cl_src, TriPiV3Image *out_img, char *err_buf, size_t err_cap) {
    if (!cl_src || !out_img) return -1;
    if (tripi_v3_toolchain_init(err_buf, err_cap) != 0) return -1;

    char td[] = "/tmp/tripi_v3cl_XXXXXX";
    if (!mkdtemp(td)) { v3_err(err_buf, err_cap, "mkdtemp failed"); return -1; }
    char p_cl[256], p_s[256], p_imgs[256], p_o[256];
    snprintf(p_cl,   sizeof(p_cl),   "%s/k.cl",  td);
    snprintf(p_s,    sizeof(p_s),    "%s/k.s",   td);
    snprintf(p_imgs, sizeof(p_imgs), "%s/img.s", td);
    snprintf(p_o,    sizeof(p_o),    "%s/img.o", td);

    if (write_entire_file(p_cl, cl_src, strlen(cl_src)) != 0) {
        rm_tmpdir_files(td); v3_err(err_buf, err_cap, "write k.cl failed"); return -1;
    }

    const char *cc1_args[] = {
        "-cc1", "-triple", "aipux2--", "-S", "-disable-free",
        "-mrelocation-model", "static", "-mthread-model", "single",
        "-fno-jump-tables", "-mframe-pointer=all", "-cl-std=CL1.2",
        "-target-cpu", "X2_1204", "-target-feature", "-long-calls",
        "-target-feature", "-short-bundle", "-mfloat-abi", "hard", "-O2",
        "-main-file-name", p_cl, "-o", p_s, "-x", "cl", p_cl,
    };

    pthread_mutex_lock(&g_tc_mu);
    int rc = run_tool_locked(g_btaipucc, "btaipucc", cc1_args, (int)(sizeof(cc1_args) / sizeof(cc1_args[0])),
                             err_buf, err_cap);
    pthread_mutex_unlock(&g_tc_mu);
    if (rc != 0) { rm_tmpdir_files(td); return -1; }

    size_t s_len = 0;
    char *raw_s = (char *)read_entire_file(p_s, &s_len);
    if (!raw_s) { rm_tmpdir_files(td); v3_err(err_buf, err_cap, "read k.s failed"); return -1; }

    if (asm_has_bl_call(raw_s)) {
        free(raw_s); rm_tmpdir_files(td);
        v3_err(err_buf, err_cap, "kernel contains uninlined bl call");
        return -1;
    }

    /* Replace every `{ ... br ra ... }` bundle with kept ops + task epilogue */
    TriPiV3Sb mid;
    tripi_v3_sb_init(&mid, s_len + 4096);
    int n_ret = 0;
    const char *p = raw_s, *end = raw_s + s_len;
    while (p < end) {
        const char *lb = (const char *)memchr(p, '{', (size_t)(end - p));
        if (!lb) { sb_putn(&mid, p, (size_t)(end - p)); break; }
        const char *rb = (const char *)memchr(lb + 1, '}', (size_t)(end - (lb + 1)));
        if (!rb) { sb_putn(&mid, p, (size_t)(end - p)); break; }

        /* Check if this `{...}` contains a `br ra` line */
        bool has_br = false;
        const char *q = lb + 1;
        while (q < rb) {
            const char *nl = (const char *)memchr(q, '\n', (size_t)(rb - q));
            const char *le = nl ? nl : rb;
            if (line_is_br_ra(q, (size_t)(le - q))) { has_br = true; break; }
            q = nl ? (nl + 1) : rb;
        }
        if (!has_br) {
            sb_putn(&mid, p, (size_t)(rb + 1 - p));
            p = rb + 1;
            continue;
        }

        sb_putn(&mid, p, (size_t)(lb - p));
        /* Emit any non-empty kept ops inside the same bundle */
        TriPiV3Sb kept;
        tripi_v3_sb_init(&kept, 256);
        q = lb + 1;
        while (q < rb) {
            const char *nl = (const char *)memchr(q, '\n', (size_t)(rb - q));
            const char *le = nl ? nl : rb;
            size_t ll = (size_t)(le - q);
            bool blank = true;
            for (size_t k = 0; k < ll; k++) if (!isspace((unsigned char)q[k])) { blank = false; break; }
            if (!blank && !line_is_br_ra(q, ll)) {
                sb_putn(&kept, q, ll);
                tripi_v3_sb_puts(&kept, "\n");
            }
            q = nl ? (nl + 1) : rb;
        }
        if (kept.len > 0) {
            tripi_v3_sb_puts(&mid, "{\n");
            sb_putn(&mid, kept.data, kept.len);
            tripi_v3_sb_puts(&mid, "\t}\n");
        }
        tripi_v3_sb_free(&kept);
        sb_append_epilogue(&mid, n_ret++);
        p = rb + 1;
    }
    free(raw_s);

    if (n_ret == 0 || mid.oom) {
        tripi_v3_sb_free(&mid); rm_tmpdir_files(td);
        v3_err(err_buf, err_cap, n_ret == 0 ? "no 'br ra' found in compiled kernel" : "oom");
        return -1;
    }

    /* Prepend vectors + drop irrelevant directives */
    TriPiV3Sb fin;
    tripi_v3_sb_init(&fin, mid.len + 4096);
    sb_append_cl_vectors(&fin);
    p = mid.data; end = mid.data + mid.len;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *le = nl ? nl : end;
        if (!line_should_drop(p, (size_t)(le - p))) {
            sb_putn(&fin, p, (size_t)(le - p));
            tripi_v3_sb_puts(&fin, "\n");
        }
        p = nl ? (nl + 1) : end;
    }
    tripi_v3_sb_free(&mid);

    if (fin.oom || write_entire_file(p_imgs, fin.data, fin.len) != 0) {
        tripi_v3_sb_free(&fin); rm_tmpdir_files(td);
        v3_err(err_buf, err_cap, "write img.s failed");
        return -1;
    }
    tripi_v3_sb_free(&fin);

    const char *as_args[] = { "-triple", "aipux2--", "-mcpu=X2_1204", "-filetype=obj", "-o", p_o, p_imgs };
    pthread_mutex_lock(&g_tc_mu);
    rc = run_tool_locked(g_btaipuas, "btaipuas", as_args, (int)(sizeof(as_args) / sizeof(as_args[0])),
                         err_buf, err_cap);
    pthread_mutex_unlock(&g_tc_mu);
    if (rc != 0) { rm_tmpdir_files(td); return -1; }

    size_t o_len = 0;
    uint8_t *obj = read_entire_file(p_o, &o_len);
    rm_tmpdir_files(td);
    if (!obj) { v3_err(err_buf, err_cap, "read img.o failed"); return -1; }

    rc = elf32_lift(obj, o_len, out_img, err_buf, err_cap);
    free(obj);
    return rc;
}

int tripi_v3_assemble_vliw(const char *body_asm, int nargs, bool enable_fp,
                           TriPiV3Image *out_img, char *err_buf, size_t err_cap) {
    if (!body_asm || !out_img) return -1;
    if (tripi_v3_toolchain_init(err_buf, err_cap) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, strlen(body_asm) + 4096);
    sb_append_vliw_vectors_prologue(&sb, nargs, enable_fp);
    tripi_v3_sb_puts(&sb, body_asm);
    tripi_v3_sb_puts(&sb, ".Ldone:\n");
    sb_append_epilogue(&sb, 0);
    if (sb.oom) { tripi_v3_sb_free(&sb); v3_err(err_buf, err_cap, "oom"); return -1; }

    char td[] = "/tmp/tripi_v3as_XXXXXX";
    if (!mkdtemp(td)) { tripi_v3_sb_free(&sb); v3_err(err_buf, err_cap, "mkdtemp failed"); return -1; }
    char p_imgs[256], p_o[256];
    snprintf(p_imgs, sizeof(p_imgs), "%s/img.s", td);
    snprintf(p_o,    sizeof(p_o),    "%s/img.o", td);
    if (write_entire_file(p_imgs, sb.data, sb.len) != 0) {
        tripi_v3_sb_free(&sb); rm_tmpdir_files(td);
        v3_err(err_buf, err_cap, "write img.s failed"); return -1;
    }
    tripi_v3_sb_free(&sb);

    const char *as_args[] = { "-triple", "aipux2--", "-mcpu=X2_1204", "-filetype=obj", "-o", p_o, p_imgs };
    pthread_mutex_lock(&g_tc_mu);
    int rc = run_tool_locked(g_btaipuas, "btaipuas", as_args, (int)(sizeof(as_args) / sizeof(as_args[0])),
                             err_buf, err_cap);
    pthread_mutex_unlock(&g_tc_mu);
    if (rc != 0) { rm_tmpdir_files(td); return -1; }

    size_t o_len = 0;
    uint8_t *obj = read_entire_file(p_o, &o_len);
    rm_tmpdir_files(td);
    if (!obj) { v3_err(err_buf, err_cap, "read img.o failed"); return -1; }

    rc = elf32_lift(obj, o_len, out_img, err_buf, err_cap);
    free(obj);
    return rc;
}

int tripi_v3_barrier_image(TriPiV3Image *out_img, char *err_buf, size_t err_cap) {
    return tripi_v3_assemble_vliw("", 0, true, out_img, err_buf, err_cap);
}

int tripi_v3_self_test(char *err_buf, size_t err_cap) {
    /* Exact 11 vendor epilogue words from tinygrad/extra/zhouyi/image.py */
    static const uint32_t VENDOR_EPI[11] = {
        0x01041042u, 0x40109042u, 0x01001042u, 0x01041203u, 0x00E02FA3u, 0x01001203u,
        0x01041042u, 0x40101042u, 0x017FFF82u, 0x014C0000u, 0x014F8000u,
    };
    TriPiV3Image img;
    if (tripi_v3_barrier_image(&img, err_buf, err_cap) != 0) return -1;
    if (img.text_len < 11 * 16) {
        tripi_v3_image_free(&img);
        v3_err(err_buf, err_cap, "barrier image too small (%zu bytes)", img.text_len);
        return -1;
    }
    /* Last 11 bundles (16 bytes each) contain the 11 epilogue words in bundle slot 0 (or non-NOP slot) */
    size_t base = img.text_len - 11 * 16;
    for (int i = 0; i < 11; i++) {
        const uint8_t *bp = img.text + base + (size_t)i * 16;
        bool matched = false;
        for (int s = 0; s < 4; s++) {
            uint32_t w = rd_u32(bp + s * 4) & 0x7FFFFFFFu;
            if (w == VENDOR_EPI[i]) { matched = true; break; }
        }
        if (!matched) {
            v3_err(err_buf, err_cap, "epilogue bundle %d mismatch (want 0x%08x, got 0x%08x %08x %08x %08x)",
                   i, VENDOR_EPI[i], rd_u32(bp), rd_u32(bp + 4), rd_u32(bp + 8), rd_u32(bp + 12));
            tripi_v3_image_free(&img);
            return -1;
        }
    }
    tripi_v3_image_free(&img);
    return 0;
}

/* ============================================================================
 * Zhouyi V3 DMA 6-Word Descriptors
 * ============================================================================ */
static uint32_t dma_best_width(uint32_t size) {
    if (size < 32u) return size;
    if (size < 512u) return 32u;
    return size < 32768u ? size : 32768u;
}

int tripi_v3_desc_words(uint32_t out6[6], uint32_t size, uint32_t width,
                        uint32_t ext_stride, uint32_t int_stride) {
    if (!out6 || size == 0 || size > 0xFFFFFFu) return -1;
    uint32_t w   = width ? width : dma_best_width(size);
    uint32_t es  = ext_stride ? ext_stride : w;
    uint32_t ins = int_stride ? int_stride : w;
    if (w == 0 || w > 0xFFFFu || es == 0 || es > 0xFFFFFFu || ins == 0 || ins > 0xFFFFFFu) return -1;
    if ((es != w || ins != w) && (size % w) != 0) return -1;
    uint32_t nt = (1u << 24) | size;
    out6[0] = (w << 16) | (es & 0xFFFFu);
    out6[1] = nt;
    out6[2] = (es & 0xFFFF0000u) << 8;
    out6[3] = (ins & 0xFFFF0000u) << 8;
    out6[4] = (w << 16) | (ins & 0xFFFFu);
    out6[5] = nt;
    return 0;
}

int tripi_v3_desc_slots(const TriPiV3DescSpec *specs, int n_specs,
                        uint8_t **out_buf, size_t *out_bytes) {
    if (!specs || n_specs <= 0 || !out_buf || !out_bytes) return -1;
    size_t nb = (size_t)n_specs * 64u;
    uint8_t *buf = (uint8_t *)calloc(1, nb);
    if (!buf) return -1;
    for (int i = 0; i < n_specs; i++) {
        uint32_t w[6];
        if (tripi_v3_desc_words(w, specs[i].size, specs[i].width,
                                specs[i].ext_stride, specs[i].int_stride) != 0) {
            free(buf);
            return -1;
        }
        memcpy(buf + (size_t)i * 64u, w, sizeof(w));
    }
    *out_buf = buf;
    *out_bytes = nb;
    return 0;
}

static uint32_t gemm_code_bytes_per_step(TriPiV3GemmFmt fmt) {
    switch (fmt) {
        case TRIPI_V3_GEMM_TERN: return 16u;
        case TRIPI_V3_GEMM_Q4T:  return 32u;
        case TRIPI_V3_GEMM_Q8:   return 64u;
        case TRIPI_V3_GEMM_Q4M:  return 32u;
    }
    return 64u;
}

static uint32_t gemm_scale_bytes(TriPiV3GemmFmt fmt, int ns) {
    switch (fmt) {
        case TRIPI_V3_GEMM_TERN: return (uint32_t)ns * 32u;  /* f16 single-layout */
        case TRIPI_V3_GEMM_Q4T:  return (uint32_t)ns * 32u;  /* f16 single-layout */
        case TRIPI_V3_GEMM_Q8:   return (uint32_t)ns * 32u;  /* 16 fp16 per strip */
        case TRIPI_V3_GEMM_Q4M:  return (uint32_t)ns * 256u; /* 4 sb * 32B a + 128B b */
    }
    return 0;
}

uint32_t tripi_v3_gemm_b_slice_bytes(TriPiV3GemmFmt fmt, int ks, int ns) {
    return (uint32_t)ns * (uint32_t)ks * gemm_code_bytes_per_step(fmt) + gemm_scale_bytes(fmt, ns);
}

uint32_t tripi_v3_gemm_b_group_bytes(TriPiV3GemmFmt fmt, int ks, int ns, int nslices) {
    return (uint32_t)nslices * tripi_v3_gemm_b_slice_bytes(fmt, ks, ns);
}

int tripi_v3_gemm_gs_descs(TriPiV3GemmFmt fmt, int ks, int ns, int rows, bool live_cdrain,
                           uint8_t **out_buf, size_t *out_bytes) {
    if (!out_buf || !out_bytes || ks <= 0 || ns <= 0) return -1;
    int rt = (rows > 0) ? ((rows + 3) / 4) : 3;
    uint32_t a_bytes = (rows > 0) ? ((uint32_t)ks * 32u * (uint32_t)rt) : ((uint32_t)ks * 96u);
    uint32_t b_plain = (uint32_t)ns * (uint32_t)ks * 64u;
    uint32_t scl     = gemm_scale_bytes(fmt, ns);
    uint32_t b_all   = tripi_v3_gemm_b_slice_bytes(fmt, ks, ns);

    uint32_t w[5][6];
    if (tripi_v3_desc_words(w[0], a_bytes, 0, 0, 0) != 0) return -1;
    if (tripi_v3_desc_words(w[1], b_plain, 0, 0, 0) != 0) return -1;
    if (live_cdrain && rows > 0 && rt >= 1 && rt <= 2) {
        if (tripi_v3_desc_words(w[2], (uint32_t)ns * 256u * (uint32_t)rt,
                                256u * (uint32_t)rt, 768u, 768u) != 0) return -1;
    } else {
        if (tripi_v3_desc_words(w[2], (uint32_t)ns * 768u, 0, 0, 0) != 0) return -1;
    }
    if (tripi_v3_desc_words(w[3], scl, 0, 0, 0) != 0) return -1;
    if (tripi_v3_desc_words(w[4], b_all, 0, 0, 0) != 0) return -1;

    uint8_t *buf = (uint8_t *)calloc(1, 5u * 32u);
    if (!buf) return -1;
    for (int i = 0; i < 5; i++) memcpy(buf + (size_t)i * 32u, w[i], 24u);
    *out_buf = buf;
    *out_bytes = 5u * 32u;
    return 0;
}

/* ============================================================================
 * Pure-C Zhouyi V3 k_gemm_gs VLIW Assembly Emitter (tern / q4t / q8 / q4m)
 *
 * Clean, 100% Pure-C re-engineering of extra/zhouyi/kern_tpc.py k_gemm_gs
 * emitting btaipuas VLIW assembly text directly for:
 *   - Full-layout prefill (rows == 0, nrb in {2, 4}, double-buffered B DMA)
 *   - Compact rows mode (1 <= rows <= 12, SINGLE=1, RT in {1, 2, 3},
 *     double-register SETS[0/1] MMA loop for RT<=2, group-blocked PF for RT<=2)
 * ============================================================================ */
typedef struct {
    TriPiV3Sb sb;
    int       lbl_id;
} V3Emit;

static int v3_new_lbl(V3Emit *e) { return ++e->lbl_id; }

static void v3_mov32(V3Emit *e, const char *reg, uint32_t val) {
    int32_t slo = (int32_t)(int16_t)(val & 0xFFFFu);
    int32_t shi = (int32_t)(int16_t)((val >> 16) & 0xFFFFu);
    tripi_v3_sb_printf(&e->sb, "\t{ mov %s, %d; }\n\t{ movh %s, %d; }\n", reg, slo, reg, shi);
}

static void v3_add_imm(V3Emit *e, const char *dst, const char *src, uint32_t imm) {
    if (imm <= 1023u) {
        tripi_v3_sb_printf(&e->sb, "\t{ add %s, %s, %u; }\n", dst, src, imm);
    } else {
        v3_mov32(e, "r7", imm);
        tripi_v3_sb_printf(&e->sb, "\t{ add %s, %s, r7; }\n", dst, src);
    }
}

static void v3_dma_in(V3Emit *e, const char *sync, const char *desc, const char *lsram, const char *ddr) {
    tripi_v3_sb_printf(&e->sb, "\t{ dma 0, %s, 0, 4, 0, 1, 0, %s, %s, %s; }\n", sync, desc, lsram, ddr);
}

static void v3_dma_out(V3Emit *e, const char *sync, const char *desc, const char *lsram, const char *ddr) {
    tripi_v3_sb_printf(&e->sb, "\t{ dma 0, %s, 0, 4, 0, 0, 0, %s, %s, %s; }\n", sync, desc, lsram, ddr);
}

static void v3_sync_flag(V3Emit *e, int flag) {
    tripi_v3_sb_printf(&e->sb, "\t{ mov r7, %d; }\n", flag * 257);
}

static void v3_wait_flag(V3Emit *e, int flag) {
    tripi_v3_sb_printf(&e->sb, "\t{ mov r7, %d; }\n\t{ wfe r7, 1; }\n", -(1 << flag) - 1);
}

static void v3_lsram_base(V3Emit *e, const char *reg) {
    tripi_v3_sb_printf(&e->sb, "\t{ mov %s, 0; }\n\t{ movh %s, -1536; }\n", reg, reg);
}

static uint32_t lsram_alloc(uint32_t *used, uint32_t nbytes, bool vld_tail) {
    uint32_t off = (*used + 31u) & ~31u;
    *used = off + nbytes + (vld_tail ? 16u : 0u);
    return off;
}

/* Emit sprep: S'_i = row sums of A slice * (2^-18 for tern, 2^-17 for q4t/q8) -> SPO */
static void emit_sprep(V3Emit *e, const char *half_reg, int ks, int rt, int ast,
                       uint32_t spo, bool is_tern_only) {
    uint32_t cval = is_tern_only ? 0x00400040u : 0x00800080u;
    v3_mov32(e, "r7", cval);
    tripi_v3_sb_puts(&e->sb, "\t{ bcast t30.w, r7; }\n");
    tripi_v3_sb_printf(&e->sb, "\t{ add r13, %s, 0; }\n", half_reg);
    /* Wait 2 cycles for bcast t30 before first mml */
    tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n");
    for (int k = 0; k < ks; k++) {
        for (int i0 = 0; i0 < rt; i0 += 2) {
            if (i0 + 1 < rt) {
                tripi_v3_sb_printf(&e->sb, "\t{ ld t%d, [r13+%d]; ld t%d, [r13+%d]; }\n",
                                   26 + i0, 32 * i0, 26 + i0 + 1, 32 * (i0 + 1));
            } else {
                tripi_v3_sb_printf(&e->sb, "\t{ ld t%d, [r13+%d]; }\n", 26 + i0, 32 * i0);
            }
        }
        /* Ensure 3-cycle load-to-use latency on t26..t28 */
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n\t{ nop; }\n");
        const char *op = (k == 0) ? "mml" : "mma";
        for (int i = 0; i < rt; i++) {
            tripi_v3_sb_printf(&e->sb, "\t{ %s t%d.fp32, t%d.fp32, t%d.fp16, t30.fp16; }\n",
                               op, 2 * i, 2 * i + 1, 26 + i);
        }
        v3_add_imm(e, "r13", "r13", (uint32_t)ast);
    }
    /* Wait 4 cycles after final mma before storing t0..t(2*rt-1) */
    v3_mov32(e, "r7", spo);
    tripi_v3_sb_puts(&e->sb, "\t{ add r7, r25, r7; }\n\t{ nop; }\n\t{ nop; }\n");
    for (int i = 0; i < rt; i++) {
        tripi_v3_sb_printf(&e->sb, "\t{ st t%d, [r7+%d]; }\n\t{ st t%d, [r7+%d]; }\n",
                           2 * i, 64 * i, 2 * i + 1, 64 * i + 32);
    }
}

/* Emit sprep4 for q4m: 4 sub-block sums per row tile as fp16 -> SPO */
static void emit_sprep4(V3Emit *e, const char *half_reg, int rt, int ast, uint32_t spo) {
    v3_mov32(e, "r7", 0x3C003C00u);
    for (int sb = 0; sb < 4; sb++) {
        tripi_v3_sb_printf(&e->sb, "\t{ mov4 t%d, 0; }\n", 20 + sb);
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n");
        tripi_v3_sb_printf(&e->sb, "\t{ insert t%d.w, r7, %d; }\n", 20 + sb, 2 * sb);
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n");
        tripi_v3_sb_printf(&e->sb, "\t{ insert t%d.w, r7, %d; }\n", 20 + sb, 2 * sb + 1);
    }
    for (int t = 0; t < 2 * rt; t++) tripi_v3_sb_printf(&e->sb, "\t{ mov4 t%d, 0; }\n", t);
    tripi_v3_sb_printf(&e->sb, "\t{ add r13, %s, 0; }\n", half_reg);
    for (int sb = 0; sb < 4; sb++) {
        tripi_v3_sb_puts(&e->sb, "\t{ mov r10, 7; }\n\t{ loop r10; }\n");
        for (int i0 = 0; i0 < rt; i0 += 2) {
            if (i0 + 1 < rt) {
                tripi_v3_sb_printf(&e->sb, "\t{ ld t%d, [r13+%d]; ld t%d, [r13+%d]; }\n",
                                   26 + i0, 32 * i0, 26 + i0 + 1, 32 * (i0 + 1));
            } else {
                tripi_v3_sb_printf(&e->sb, "\t{ ld t%d, [r13+%d]; }\n", 26 + i0, 32 * i0);
            }
        }
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n\t{ nop; }\n");
        for (int i0 = 0; i0 < rt; i0 += 2) {
            if (i0 + 1 < rt) {
                tripi_v3_sb_printf(&e->sb,
                    "\t{ mma t%d.fp32, t%d.fp32, t%d.fp16, t%d.fp16; mma t%d.fp32, t%d.fp32, t%d.fp16, t%d.fp16; }\n",
                    2 * i0, 2 * i0 + 1, 26 + i0, 20 + sb,
                    2 * (i0 + 1), 2 * (i0 + 1) + 1, 26 + i0 + 1, 20 + sb);
            } else {
                tripi_v3_sb_printf(&e->sb, "\t{ mma t%d.fp32, t%d.fp32, t%d.fp16, t%d.fp16; }\n",
                                   2 * i0, 2 * i0 + 1, 26 + i0, 20 + sb);
            }
        }
        v3_add_imm(e, "r13", "r13", (uint32_t)ast);
        tripi_v3_sb_puts(&e->sb, "\t{ loopend; }\n");
    }
    v3_mov32(e, "r7", spo);
    tripi_v3_sb_puts(&e->sb, "\t{ add r7, r25, r7; }\n\t{ nop; }\n\t{ nop; }\n");
    for (int i = 0; i < rt; i++) {
        tripi_v3_sb_printf(&e->sb, "\t{ cvt.d t%d.fp16, t%d.fp32, t%d.fp32; }\n", 24 + i, 2 * i, 2 * i + 1);
    }
    tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n");
    for (int i = 0; i < rt; i++) {
        tripi_v3_sb_printf(&e->sb, "\t{ st t%d, [r7+%d]; }\n", 24 + i, 32 * i);
    }
}

/* Emit B panel expanders: codes at `src_reg` -> fp16 panels at `[r25 ..)` */
static void emit_expand_tern(V3Emit *e, const char *src_reg, uint32_t bh) {
    /* 2-bit ternary codes (BH bytes = BH/32 32B units -> 256B fp16 panels per unit):
     * Strictly <= 2 ALU slots/bundle, <= 1 st/bundle, >= 2-cycle vector RAW, >= 3-cycle load RAW. */
    uint32_t nunits = bh / 32u;
    tripi_v3_sb_printf(&e->sb,
        "\t{ mov4 t0, 1; }\n"
        "\t{ add r13, %s, 0; }\n"
        "\t{ add r14, r25, 0; }\n"
        "\t{ ld t23, [r13+0]; }\n"
        "\t{ mov r10, %u; }\n"
        "\t{ nop; }\n"
        "\t{ loop r10; }\n"
        "\t{ mul t1.h, t23.ub, t0.b, p7.b; mulh t2.h, t23.ub, t0.b, p7.b; }\n"
        "\t{ add t24.b, t23.b, t23.b; add r13, r13, 32; }\n"
        "\t{ st t1, [r14+0]; ld t23, [r13+0]; }\n"
        "\t{ add t25.b, t24.b, t24.b; st t2, [r14+128]; }\n"
        "\t{ nop; }\n"
        "\t{ mul t3.h, t25.ub, t0.b, p7.b; mulh t4.h, t25.ub, t0.b, p7.b; }\n"
        "\t{ add t24.b, t25.b, t25.b; }\n"
        "\t{ st t3, [r14+32]; }\n"
        "\t{ add t25.b, t24.b, t24.b; st t4, [r14+160]; }\n"
        "\t{ nop; }\n"
        "\t{ mul t5.h, t25.ub, t0.b, p7.b; mulh t6.h, t25.ub, t0.b, p7.b; }\n"
        "\t{ add t24.b, t25.b, t25.b; }\n"
        "\t{ st t5, [r14+64]; }\n"
        "\t{ add t25.b, t24.b, t24.b; st t6, [r14+192]; }\n"
        "\t{ nop; }\n"
        "\t{ mul t7.h, t25.ub, t0.b, p7.b; mulh t8.h, t25.ub, t0.b, p7.b; }\n"
        "\t{ nop; }\n"
        "\t{ st t7, [r14+96]; }\n"
        "\t{ st t8, [r14+224]; add r14, r14, 256; }\n"
        "\t{ loopend; }\n",
        src_reg, nunits - 1u);
}

static void emit_expand_q4t(V3Emit *e, const char *src_reg, uint32_t bh) {
    /* 10-bundle Slot-2-floor software-pipelined 4-bit q4t expander (identical to q4t_m8.py!):
     * BH bytes (64B/iter -> 256B fp16 subnormal u*2^-20 panels/iter). */
    v3_mov32(e, "r7", 0x10101010u);
    tripi_v3_sb_puts(&e->sb, "\t{ bcast t0.w, r7; }\n");
    v3_mov32(e, "r7", 0x01010101u);
    tripi_v3_sb_puts(&e->sb, "\t{ bcast t1.w, r7; }\n");
    v3_mov32(e, "r7", 0xF0F0F0F0u);
    tripi_v3_sb_puts(&e->sb, "\t{ bcast t3.w, r7; }\n");
    tripi_v3_sb_printf(&e->sb,
        "\t{ add r13, %s, 0; }\n"
        "\t{ add r14, r25, 0; }\n"
        "\t{ ld t24, [r13+0]; ld t25, [r13+32]; }\n"
        "\t{ add r13, r13, 64; }\n"
        "\t{ mov r10, %u; }\n"
        "\t{ nop; }\n"
        "\t{ and t27.w, t24.w, t3.w; }\n"
        "\t{ and t29.w, t25.w, t3.w; }\n"
        "\t{ sub t26.b, t24.b, t27.b; mul t5.h, t27.ub, t1.b, p7.b; }\n"
        "\t{ sub t28.b, t25.b, t29.b; mulh t9.h, t27.ub, t1.b, p7.b; ld t24, [r13+0]; }\n"
        "\t{ mul t4.h, t26.ub, t0.b, p7.b; mulh t8.h, t26.ub, t0.b, p7.b; ld t25, [r13+32]; }\n"
        "\t{ mul t7.h, t29.ub, t1.b, p7.b; mulh t11.h, t29.ub, t1.b, p7.b; }\n"
        "\t{ mul t6.h, t28.ub, t0.b, p7.b; mulh t10.h, t28.ub, t0.b, p7.b; }\n"
        "\t{ add r13, r13, 64; }\n"
        "\t{ loop r10; }\n"
        "\t{ st t5, [r14+32]; }\n"
        "\t{ st t9, [r14+160]; }\n"
        "\t{ st t4, [r14+0]; }\n"
        "\t{ st t8, [r14+128]; }\n"
        "\t{ and t27.w, t24.w, t3.w; }\n"
        "\t{ and t29.w, t25.w, t3.w; }\n"
        "\t{ sub t26.b, t24.b, t27.b; mul t5.h, t27.ub, t1.b, p7.b; st t7, [r14+96]; }\n"
        "\t{ sub t28.b, t25.b, t29.b; mulh t9.h, t27.ub, t1.b, p7.b; st t11, [r14+224]; ld t24, [r13+0]; }\n"
        "\t{ mul t4.h, t26.ub, t0.b, p7.b; mulh t8.h, t26.ub, t0.b, p7.b; st t6, [r14+64]; ld t25, [r13+32]; }\n"
        "\t{ mul t7.h, t29.ub, t1.b, p7.b; mulh t11.h, t29.ub, t1.b, p7.b; st t10, [r14+192]; }\n"
        "\t{ mul t6.h, t28.ub, t0.b, p7.b; mulh t10.h, t28.ub, t0.b, p7.b; }\n"
        "\t{ add r13, r13, 64; add r14, r14, 256; }\n"
        "\t{ loopend; }\n",
        src_reg, (bh / 64u) - 1u);
}

static void emit_expand_q8(V3Emit *e, const char *src_reg, uint32_t bh) {
    /* 10-bundle Slot-2-floor Q8_0 expander: u = q + 128 -> fp16 subnormal u*2^-24 via mul/mulh x 1 */
    tripi_v3_sb_printf(&e->sb,
        "\t{ mov4 t0, 1; }\n"
        "\t{ add r13, %s, 0; }\n"
        "\t{ add r14, r25, 0; }\n"
        "\t{ ld t2, [r13+0]; ld t3, [r13+32]; }\n"
        "\t{ ld t4, [r13+64]; ld t5, [r13+96]; }\n"
        "\t{ mov r10, %u; }\n"
        "\t{ nop; }\n"
        "\t{ loop r10; }\n"
        "\t{ mul t6.h, t2.ub, t0.b, p7.b; mulh t7.h, t2.ub, t0.b, p7.b; }\n"
        "\t{ mul t8.h, t3.ub, t0.b, p7.b; mulh t9.h, t3.ub, t0.b, p7.b; ld t2, [r13+128]; }\n"
        "\t{ mul t10.h, t4.ub, t0.b, p7.b; mulh t11.h, t4.ub, t0.b, p7.b; st t6, [r14+0]; ld t3, [r13+160]; }\n"
        "\t{ mul t12.h, t5.ub, t0.b, p7.b; mulh t13.h, t5.ub, t0.b, p7.b; st t7, [r14+32]; ld t4, [r13+192]; }\n"
        "\t{ st t8, [r14+64]; ld t5, [r13+224]; }\n"
        "\t{ st t9, [r14+96]; add r13, r13, 128; }\n"
        "\t{ st t10, [r14+128]; }\n"
        "\t{ st t11, [r14+160]; }\n"
        "\t{ st t12, [r14+192]; }\n"
        "\t{ st t13, [r14+224]; add r14, r14, 256; }\n"
        "\t{ loopend; }\n",
        src_reg, (bh / 128u) - 1u);
}

static void emit_expand_q4m(V3Emit *e, const char *src_reg, uint32_t bh, int ns, uint32_t qsv) {
    /* Q4_K affine g32 expander: codes at src, [s][sb] a + [s] b at src+BH -> fp16(a*u) in [r25..) */
    int nb = ns * 4;
    tripi_v3_sb_puts(&e->sb, "\t{ mov4 t0, 1; }\n");
    v3_mov32(e, "r7", 0x00F000F0u); tripi_v3_sb_puts(&e->sb, "\t{ bcast t1.w, r7; }\n");
    v3_mov32(e, "r7", 0x6C006C00u); tripi_v3_sb_puts(&e->sb, "\t{ bcast t2.w, r7; }\n");
    v3_mov32(e, "r7", 0x5C005C00u); tripi_v3_sb_puts(&e->sb, "\t{ bcast t3.w, r7; }\n");
    v3_add_imm(e, "r12", src_reg, bh);
    v3_mov32(e, "r7", qsv);
    tripi_v3_sb_printf(&e->sb,
        "\t{ add r3, r25, r7; }\n"
        "\t{ mov r10, %d; }\n"
        "\t{ loop r10; }\n"
        "\t{ ld t4, [r12+0]; }\n"
        "\t{ add r12, r12, 32; }\n"
        "\t{ nop; }\n"
        "\t{ zipl t5.h, t4.h, t4.h; }\n"
        "\t{ ziph t6.h, t4.h, t4.h; }\n"
        "\t{ nop; }\n"
        "\t{ zipl t7.w, t5.w, t5.w; }\n"
        "\t{ ziph t8.w, t5.w, t5.w; }\n"
        "\t{ zipl t9.w, t6.w, t6.w; }\n"
        "\t{ ziph t10.w, t6.w, t6.w; }\n"
        "\t{ mul t7.fp16, t7.fp16, t2.fp16, p7.h; mul t8.fp16, t8.fp16, t2.fp16, p7.h; }\n"
        "\t{ mul t9.fp16, t9.fp16, t2.fp16, p7.h; mul t10.fp16, t10.fp16, t2.fp16, p7.h; }\n"
        "\t{ nop; }\n\t{ nop; }\n\t{ nop; }\n"
        "\t{ st t7, [r3+0]; }\n"
        "\t{ st t8, [r3+32]; }\n"
        "\t{ st t9, [r3+64]; }\n"
        "\t{ st t10, [r3+96]; add r3, r3, 128; }\n"
        "\t{ loopend; }\n",
        nb - 1);

    for (int p = 0; p < 4; p++) {
        v3_add_imm(e, "r13", src_reg, (uint32_t)(64 * p));
        v3_add_imm(e, "r14", "r25",   (uint32_t)(256 * p));
        v3_mov32(e, "r7", qsv);
        tripi_v3_sb_puts(&e->sb, "\t{ add r3, r25, r7; }\n");
        v3_mov32(e, "r7", 1024u);
        tripi_v3_sb_printf(&e->sb,
            "\t{ mov r10, %d; }\n"
            "\t{ loop r10; }\n"
            "\t{ ld t4, [r13+0]; ld t5, [r13+32]; }\n"
            "\t{ ld t6, [r3+0]; ld t7, [r3+32]; }\n"
            "\t{ ld t8, [r3+64]; ld t9, [r3+96]; }\n"
            "\t{ mul t10.h, t4.ub, t0.b, p7.b; mulh t11.h, t4.ub, t0.b, p7.b; }\n"
            "\t{ mul t12.h, t5.ub, t0.b, p7.b; mulh t13.h, t5.ub, t0.b, p7.b; }\n"
            "\t{ and t14.w, t10.w, t1.w; }\n"
            "\t{ and t15.w, t11.w, t1.w; }\n"
            "\t{ and t16.w, t12.w, t1.w; sub t10.h, t10.h, t14.h; }\n"
            "\t{ and t17.w, t13.w, t1.w; sub t11.h, t11.h, t15.h; }\n"
            "\t{ sub t12.h, t12.h, t16.h; sub t13.h, t13.h, t17.h; }\n"
            "\t{ mul t10.fp16, t10.fp16, t2.fp16, p7.h; mul t14.fp16, t14.fp16, t3.fp16, p7.h; }\n"
            "\t{ mul t11.fp16, t11.fp16, t2.fp16, p7.h; mul t15.fp16, t15.fp16, t3.fp16, p7.h; }\n"
            "\t{ mul t12.fp16, t12.fp16, t2.fp16, p7.h; mul t16.fp16, t16.fp16, t3.fp16, p7.h; }\n"
            "\t{ mul t13.fp16, t13.fp16, t2.fp16, p7.h; mul t17.fp16, t17.fp16, t3.fp16, p7.h; }\n"
            "\t{ mul t10.fp16, t10.fp16, t6.fp16, p7.h; mul t14.fp16, t14.fp16, t6.fp16, p7.h; }\n"
            "\t{ mul t11.fp16, t11.fp16, t7.fp16, p7.h; mul t15.fp16, t15.fp16, t7.fp16, p7.h; }\n"
            "\t{ mul t12.fp16, t12.fp16, t8.fp16, p7.h; mul t16.fp16, t16.fp16, t8.fp16, p7.h; }\n"
            "\t{ mul t13.fp16, t13.fp16, t9.fp16, p7.h; mul t17.fp16, t17.fp16, t9.fp16, p7.h; }\n"
            "\t{ nop; }\n"
            "\t{ st t10, [r14+0]; }\n"
            "\t{ st t14, [r14+128]; }\n"
            "\t{ st t11, [r14+32]; }\n"
            "\t{ st t15, [r14+160]; }\n"
            "\t{ st t12, [r14+64]; }\n"
            "\t{ st t16, [r14+192]; add r3, r3, 128; }\n"
            "\t{ st t13, [r14+96]; add r13, r13, 256; }\n"
            "\t{ st t17, [r14+224]; add r14, r14, r7; }\n"
            "\t{ loopend; }\n",
            nb - 1);
    }
}

static void emit_kbody_rt3(V3Emit *e, int kw) {
    /* 3x4 full row-block MMA loop (exact ORDER/THIS/NEXT from kern_tpc.py) */
    static const int ORD[12][2] = {
        {0,0},{0,2},{1,0},{1,2},{0,1},{0,3},{2,0},{2,2},{1,1},{1,3},{2,1},{2,3}
    };
    const char *RA[3] = { "t24", "t25", "t26" };
    const char *RB[4] = { "t27", "t28", "t29", "t30" };
    bool early = (128 * kw + 96 >= 512);
    for (int k = 0; k < kw; k++) {
        for (int b = 0; b < 6; b++) {
            if (early && k == kw - 1 && b == 4) {
                tripi_v3_sb_printf(&e->sb, "\t{ add r8, r8, %d; add r13, r13, %d; }\n", 96 * kw, 128 * kw);
            }
            int i0 = ORD[2 * b][0], j0 = ORD[2 * b][1];
            int i1 = ORD[2 * b + 1][0], j1 = ORD[2 * b + 1][1];
            int c0 = 2 * (4 * i0 + j0), c1 = 2 * (4 * i1 + j1);
            tripi_v3_sb_printf(&e->sb,
                "\t{ mma t%d.fp32, t%d.fp32, %s.fp16, %s.fp16; mma t%d.fp32, t%d.fp32, %s.fp16, %s.fp16;",
                c0, c0 + 1, RA[i0], RB[j0], c1, c1 + 1, RA[i1], RB[j1]);
            if (b == 0) {
                tripi_v3_sb_printf(&e->sb, " ld %s, [r13+%d]; ld %s, [r13+%d];",
                                   RB[1], 128 * k + 32, RB[3], 128 * k + 96);
            } else if (b == 1) {
                tripi_v3_sb_printf(&e->sb, " ld %s, [r8+%d];", RA[2], 96 * k + 64);
            } else if (b == 3) {
                tripi_v3_sb_printf(&e->sb, " ld %s, [r8+%d];", RA[0], 96 * (k + 1));
            } else if (b == 4) {
                int off = (early && k + 1 == kw) ? 0 : 128 * (k + 1);
                tripi_v3_sb_printf(&e->sb, " ld %s, [r13+%d]; ld %s, [r13+%d];",
                                   RB[0], off, RB[2], off + 64);
            } else if (b == 5) {
                int off = (early && k + 1 == kw) ? 32 : (96 * (k + 1) + 32);
                tripi_v3_sb_printf(&e->sb, " ld %s, [r8+%d];", RA[1], off);
            }
            tripi_v3_sb_puts(&e->sb, " }\n");
        }
    }
    if (!early) {
        tripi_v3_sb_printf(&e->sb, "\t{ add r8, r8, %d; add r13, r13, %d; }\n", 96 * kw, 128 * kw);
    }
}

static void emit_kbody_rt12(V3Emit *e, int rt, int ast, int kw) {
    /* Double-buffered register sets SETS[0]={t24..t29}, SETS[1]={t16..t21} for RT in {1, 2} */
    const char *SA[2][2] = { { "t24", "t25" }, { "t16", "t17" } };
    const char *SB[2][4] = { { "t26", "t27", "t28", "t29" }, { "t18", "t19", "t20", "t21" } };
    int nloads = (rt == 2) ? 6 : 5;
    int nb = (rt == 2) ? 4 : 3;
    for (int k = 0; k < kw; k++) {
        int cur = k & 1, nxt = (k + 1) & 1;
        bool last = (k == kw - 1);
        if (last) {
            tripi_v3_sb_printf(&e->sb, "\t{ add r8, r8, %d; add r13, r13, %d; }\n", ast * kw, 128 * kw);
        }
        int nmma = rt * 4;
        for (int b = 0; b < nb; b++) {
            tripi_v3_sb_puts(&e->sb, "\t{");
            for (int m = 2 * b; m < 2 * b + 2 && m < nmma; m++) {
                int i = m / 4, j = m % 4;
                int c = 2 * (4 * i + j);
                tripi_v3_sb_printf(&e->sb, " mma t%d.fp32, t%d.fp32, %s.fp16, %s.fp16;",
                                   c, c + 1, SA[cur][i], SB[cur][j]);
            }
            for (int l = 2 * b; l < 2 * b + 2 && l < nloads; l++) {
                int kx = last ? 0 : (k + 1);
                if (l == 0)      tripi_v3_sb_printf(&e->sb, " ld %s, [r8+%d];",  SA[nxt][0], ast * kx);
                else if (l <= 4) tripi_v3_sb_printf(&e->sb, " ld %s, [r13+%d];", SB[nxt][l - 1], 128 * kx + 32 * (l - 1));
                else             tripi_v3_sb_printf(&e->sb, " ld %s, [r8+%d];",  SA[nxt][1], ast * kx + 32);
            }
            tripi_v3_sb_puts(&e->sb, " }\n");
        }
    }
}

static void emit_strips(V3Emit *e, TriPiV3GemmFmt fmt, const char *half_reg,
                        uint32_t stg_off, const char *scl_reg,
                        int ks, int ns, int rt, int ast, int kw,
                        uint32_t bh, uint32_t sclb, uint32_t spo,
                        bool single, bool is_pf, uint32_t c_stride_ratio) {
    int nc = 8 * rt;
    bool is_tern = (fmt == TRIPI_V3_GEMM_TERN);
    bool is_q4t  = (fmt == TRIPI_V3_GEMM_Q4T);
    bool is_q8   = (fmt == TRIPI_V3_GEMM_Q8);
    bool is_q4m  = (fmt == TRIPI_V3_GEMM_Q4M);

    tripi_v3_sb_printf(&e->sb, "\t{ add r13, r25, 0; }\n\t{ mov r27, %d; }\n", ns);
    v3_add_imm(e, "r30", scl_reg, bh);
    v3_mov32(e, "r7", stg_off);
    tripi_v3_sb_puts(&e->sb, "\t{ add r3, r25, r7; }\n");
    tripi_v3_sb_puts(&e->sb, "\t{ sub r12, r15, r29; }\n");
    if (is_pf && c_stride_ratio > 1) {
        for (uint32_t cr = c_stride_ratio; cr > 1; cr >>= 1) {
            tripi_v3_sb_puts(&e->sb, "\t{ add r12, r12, r12; }\n");
        }
    }
    tripi_v3_sb_puts(&e->sb, "\t{ add r12, r12, r2; }\n");

    int l_strip = v3_new_lbl(e);
    tripi_v3_sb_printf(&e->sb, ".Lstrip%d:\n", l_strip);
    v3_add_imm(e, "r14", "r15", 512u);
    for (int t = 0; t < nc; t++) tripi_v3_sb_printf(&e->sb, "\t{ mov4 t%d, 0; }\n", t);

    if (single && rt <= 2) {
        tripi_v3_sb_printf(&e->sb,
            "\t{ add r8, %s, 0; }\n"
            "\t{ ld t24, [r8+0]; ld t26, [r13+0]; }\n"
            "\t{ ld t27, [r13+32]; ld t28, [r13+64]; }\n",
            half_reg);
        if (rt == 2) tripi_v3_sb_puts(&e->sb, "\t{ ld t29, [r13+96]; ld t25, [r8+32]; }\n");
        else         tripi_v3_sb_puts(&e->sb, "\t{ ld t29, [r13+96]; }\n");
        tripi_v3_sb_printf(&e->sb, "\t{ mov r10, %d; }\n\t{ nop; }\n\t{ loop r10; }\n", ks / kw - 1);
        emit_kbody_rt12(e, rt, ast, kw);
    } else {
        tripi_v3_sb_printf(&e->sb,
            "\t{ add r8, %s, 0; }\n"
            "\t{ ld t27, [r13+0]; ld t29, [r13+64]; }\n"
            "\t{ ld t24, [r8+0]; }\n"
            "\t{ ld t25, [r8+32]; }\n"
            "\t{ mov r10, %d; }\n\t{ nop; }\n\t{ loop r10; }\n",
            half_reg, ks / kw - 1);
        emit_kbody_rt3(e, kw);
    }
    tripi_v3_sb_puts(&e->sb, "\t{ loopend; }\n");

    if (is_q4m) {
        v3_mov32(e, "r7", spo);
        tripi_v3_sb_puts(&e->sb, "\t{ add r7, r25, r7; }\n");
        for (int i = 0; i < rt; i++) tripi_v3_sb_printf(&e->sb, "\t{ ld t%d, [r7+%d]; }\n", 24 + i, 32 * i);
        for (int j = 0; j < 4; j++)  tripi_v3_sb_printf(&e->sb, "\t{ ld t%d, [r30+%d]; }\n", 27 + j, 128 * ns + 32 * j);
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n\t{ nop; }\n");
        for (int i = 0; i < rt; i++) {
            for (int j = 0; j < 4; j++) {
                int c = 2 * (4 * i + j);
                tripi_v3_sb_printf(&e->sb, "\t{ mma t%d.fp32, t%d.fp32, t%d.fp16, t%d.fp16; }\n", c, c + 1, 24 + i, 27 + j);
            }
        }
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n\t{ nop; }\n\t{ nop; }\n");
    }

    if (is_tern || is_q4t) {
        if (is_tern) {
            /* C(j) -= C(j+1) / 4 for j = 0, 1, 2 (2-bit code de-aliasing) */
            v3_mov32(e, "r7", 0xBE800000u); /* -0.25f */
            tripi_v3_sb_puts(&e->sb, "\t{ bcast t31.w, r7; }\n\t{ nop; }\n");
            for (int i = 0; i < rt; i++) {
                for (int j = 0; j < 3; j++) {
                    int c = 2 * (4 * i + j), d = 2 * (4 * i + j + 1);
                    tripi_v3_sb_printf(&e->sb,
                        "\t{ fma t%d.fp32, t%d.fp32, t31.fp32, p7.w; fma t%d.fp32, t%d.fp32, t31.fp32, p7.w; }\n",
                        c, d, c + 1, d + 1);
                }
            }
            tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n\t{ nop; }\n\t{ nop; }\n");
        }
        /* Subtract S' from every C tile (offset by +1 for tern, +8 for q4t) */
        v3_mov32(e, "r7", spo);
        tripi_v3_sb_puts(&e->sb, "\t{ add r7, r25, r7; }\n");
        for (int i = 0; i < rt; i++) {
            tripi_v3_sb_printf(&e->sb, "\t{ ld t24, [r7+%d]; ld t25, [r7+%d]; }\n\t{ nop; }\n\t{ nop; }\n",
                               64 * i, 64 * i + 32);
            for (int j = 0; j < 4; j++) {
                int c = 2 * (4 * i + j);
                tripi_v3_sb_printf(&e->sb,
                    "\t{ sub t%d.fp32, t%d.fp32, t24.fp32, p7.w; sub t%d.fp32, t%d.fp32, t25.fp32, p7.w; }\n",
                    c, c, c + 1, c + 1);
            }
        }
        /* Widen fp16 single-layout scales (x 2^3 -> fp32) & multiply */
        v3_mov32(e, "r7", 0x48004800u);
        tripi_v3_sb_puts(&e->sb,
            "\t{ bcast t30.w, r7; }\n"
            "\t{ ld t24, [r30+0]; }\n"
            "\t{ mov4 t25, 0; }\n"
            "\t{ mov4 t31, 0; }\n"
            "\t{ fmae t25.fp32, t24.fp16, t30.fp16, p7.w; }\n"
            "\t{ fmao t31.fp32, t24.fp16, t30.fp16, p7.w; }\n"
            "\t{ nop; }\n\t{ nop; }\n\t{ nop; }\n"
            "\t{ extl t26.w, t25.w, t25.w; }\n"
            "\t{ exth t27.w, t25.w, t25.w; }\n"
            "\t{ extl t28.w, t31.w, t31.w; }\n"
            "\t{ exth t29.w, t31.w, t31.w; }\n"
            "\t{ nop; }\n");
        for (int i = 0; i < rt; i++) {
            for (int j = 0; j < 4; j++) {
                int c = 2 * (4 * i + j);
                tripi_v3_sb_printf(&e->sb,
                    "\t{ mul t%d.fp32, t%d.fp32, t%d.fp32, p7.w; mul t%d.fp32, t%d.fp32, t%d.fp32, p7.w; }\n",
                    c, c, 26 + j, c + 1, c + 1, 26 + j);
            }
        }
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n\t{ nop; }\n\t{ nop; }\n");
    } else if (is_q8) {
        /* Q8_0: C -= S', then multiply by fp16 d*2^10 widened to fp32 d*2^24 */
        v3_mov32(e, "r7", spo);
        tripi_v3_sb_puts(&e->sb, "\t{ add r7, r25, r7; }\n");
        for (int i = 0; i < rt; i++) {
            tripi_v3_sb_printf(&e->sb, "\t{ ld t24, [r7+%d]; ld t25, [r7+%d]; }\n\t{ nop; }\n\t{ nop; }\n",
                               64 * i, 64 * i + 32);
            for (int j = 0; j < 4; j++) {
                int c = 2 * (4 * i + j);
                tripi_v3_sb_printf(&e->sb,
                    "\t{ sub t%d.fp32, t%d.fp32, t24.fp32, p7.w; sub t%d.fp32, t%d.fp32, t25.fp32, p7.w; }\n",
                    c, c, c + 1, c + 1);
            }
        }
        tripi_v3_sb_puts(&e->sb,
            "\t{ ld t24, [r30+0]; mov4 t25, 0; }\n"
            "\t{ mov r7, 0; }\n\t{ movh r7, 16128; }\n"
            "\t{ bcast t30.w, r7; }\n"
            "\t{ zipl t26.h, t24.h, t25.h; }\n"
            "\t{ ziph t27.h, t24.h, t25.h; }\n"
            "\t{ nop; }\n"
            "\t{ lsl t26.w, t26.w, 13; }\n"
            "\t{ lsl t27.w, t27.w, 13; }\n"
            "\t{ nop; }\n"
            "\t{ add t26.w, t26.w, t30.w; add t27.w, t27.w, t30.w; }\n"
            "\t{ nop; }\n"
            "\t{ extl t28.w, t26.w, t26.w; }\n"
            "\t{ exth t29.w, t26.w, t26.w; }\n"
            "\t{ extl t30.w, t27.w, t27.w; }\n"
            "\t{ exth t31.w, t27.w, t27.w; }\n"
            "\t{ nop; }\n");
        for (int i = 0; i < rt; i++) {
            for (int j = 0; j < 4; j++) {
                int c = 2 * (4 * i + j);
                tripi_v3_sb_printf(&e->sb,
                    "\t{ mul t%d.fp32, t%d.fp32, t%d.fp32, p7.w; mul t%d.fp32, t%d.fp32, t%d.fp32, p7.w; }\n",
                    c, c, 28 + j, c + 1, c + 1, 28 + j);
            }
        }
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n\t{ nop; }\n\t{ nop; }\n");
    }

    /* If not first slice: accumulate with prior C block in GSRAM (at r15 / r14) */
    int l_skip_add = v3_new_lbl(e);
    tripi_v3_sb_printf(&e->sb,
        "\t{ sub r7, r18, r4; }\n"
        "\t{ cbnz r7, .Laddc%d; }\n"
        "\t{ b .Ladddone%d; }\n"
        ".Laddc%d:\n", l_skip_add, l_skip_add, l_skip_add);
    for (int c0 = 0; c0 < nc; c0 += 6) {
        int cnt = (nc - c0 < 6) ? (nc - c0) : 6;
        for (int p = 0; p < cnt; p += 2) {
            int t0 = c0 + p;
            const char *b0 = (t0 < 16) ? "r15" : "r14";
            int o0 = (t0 < 16) ? (t0 * 32) : ((t0 - 16) * 32);
            if (p + 1 < cnt) {
                int t1 = c0 + p + 1;
                const char *b1 = (t1 < 16) ? "r15" : "r14";
                int o1 = (t1 < 16) ? (t1 * 32) : ((t1 - 16) * 32);
                tripi_v3_sb_printf(&e->sb, "\t{ ld t%d, [%s+%d]; ld t%d, [%s+%d]; }\n",
                                   24 + p, b0, o0, 24 + p + 1, b1, o1);
            } else {
                tripi_v3_sb_printf(&e->sb, "\t{ ld t%d, [%s+%d]; }\n", 24 + p, b0, o0);
            }
        }
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n\t{ nop; }\n");
        for (int p = 0; p < cnt; p += 2) {
            if (p + 1 < cnt) {
                tripi_v3_sb_printf(&e->sb,
                    "\t{ add t%d.fp32, t%d.fp32, t%d.fp32, p7.w; add t%d.fp32, t%d.fp32, t%d.fp32, p7.w; }\n",
                    c0 + p, c0 + p, 24 + p, c0 + p + 1, c0 + p + 1, 24 + p + 1);
            } else {
                tripi_v3_sb_printf(&e->sb, "\t{ add t%d.fp32, t%d.fp32, t%d.fp32, p7.w; }\n",
                                   c0 + p, c0 + p, 24 + p);
            }
        }
        tripi_v3_sb_puts(&e->sb, "\t{ nop; }\n\t{ nop; }\n\t{ nop; }\n");
    }
    tripi_v3_sb_printf(&e->sb, ".Ladddone%d:\n", l_skip_add);
    v3_add_imm(e, "r30", "r30", is_q4m ? 128u : (sclb / (uint32_t)ns));

    /* Last slice -> stage_c to LSRAM r3; otherwise -> store back to GSRAM r15/r14 */
    int l_st = v3_new_lbl(e);
    tripi_v3_sb_printf(&e->sb,
        "\t{ sub r7, r18, 1; }\n"
        "\t{ cbnz r7, .Lstgs%d; }\n", l_st);
    v3_add_imm(e, "r14", "r3", 512u);
    if (nc < 24) tripi_v3_sb_puts(&e->sb, "\t{ mov4 t30, 0; }\n\t{ nop; }\n");
    for (int t = 0; t < 24; t++) {
        const char *b_ = (t < 16) ? "r3" : "r14";
        int off = (t < 16) ? (t * 32) : ((t - 16) * 32);
        int src = (t < nc) ? t : 30;
        tripi_v3_sb_printf(&e->sb, "\t{ st t%d, [%s+%d]; }\n", src, b_, off);
    }
    v3_add_imm(e, "r3", "r3", 768u);
    tripi_v3_sb_printf(&e->sb, "\t{ b .Lstdone%d; }\n.Lstgs%d:\n", l_st, l_st);
    for (int t = 0; t < nc; t++) {
        const char *b_ = (t < 16) ? "r15" : "r14";
        int off = (t < 16) ? (t * 32) : ((t - 16) * 32);
        tripi_v3_sb_printf(&e->sb, "\t{ st t%d, [%s+%d]; }\n", t, b_, off);
    }
    tripi_v3_sb_printf(&e->sb, ".Lstdone%d:\n", l_st);

    v3_add_imm(e, "r15", "r15", 768u);
    tripi_v3_sb_printf(&e->sb, "\t{ sub r27, r27, 1; }\n\t{ cbnz r27, .Lstrip%d; }\n", l_strip);

    /* Last slice: wait prior drain (flag 3), drain staged C row block to DDR (flag 3) */
    int l_dr = v3_new_lbl(e);
    tripi_v3_sb_printf(&e->sb, "\t{ sub r7, r18, 1; }\n\t{ cbnz r7, .Ldrskip%d; }\n", l_dr);
    v3_wait_flag(e, 3);
    v3_mov32(e, "r7", stg_off);
    tripi_v3_sb_puts(&e->sb,
        "\t{ add r3, r25, r7; }\n"
        "\t{ add r14, r23, 64; }\n"
        "\t{ mov r7, 771; }\n");
    v3_dma_out(e, "r7", "r14", "r3", "r12");
    tripi_v3_sb_printf(&e->sb, ".Ldrskip%d:\n", l_dr);
}

int tripi_v3_build_gemm_gs_ex(TriPiV3GemmFmt fmt, int ks, int ns, int nrb, int rows,
                              uint32_t c_stride, bool live_cdrain, bool bsel,
                              TriPiV3Image *out_img, char *err_buf, size_t err_cap) {
    (void)live_cdrain;
    if (!out_img || ks <= 0 || ns <= 0 || nrb <= 0) return -1;
    bool single = (rows > 0);
    int rt  = single ? ((rows + 3) / 4) : 3;
    if (rt < 1 || rt > 3) { v3_err(err_buf, err_cap, "invalid rows=%d", rows); return -1; }
    int ast = single ? (32 * rt) : 96;
    int kw  = 4;
    if ((ks % kw) != 0) kw = 2;

    uint32_t bh   = (uint32_t)ns * (uint32_t)ks * gemm_code_bytes_per_step(fmt);
    uint32_t sclb = gemm_scale_bytes(fmt, ns);
    uint32_t crow = (uint32_t)ns * 768u;
    uint32_t c_stride_eff = c_stride ? c_stride : ((uint32_t)nrb * crow);
    uint32_t a_rb_stride  = (uint32_t)ks * 96u;

    /* LSRAM arena allocation (32 KiB - 64 B ceiling) */
    uint32_t ls_used = 0;
    uint32_t breg = lsram_alloc(&ls_used, (uint32_t)ns * (uint32_t)ks * 128u, true);
    uint32_t a0   = lsram_alloc(&ls_used, (uint32_t)ks * 96u, true);
    uint32_t a1   = lsram_alloc(&ls_used, (uint32_t)ks * 96u, true);
    uint32_t stg0 = lsram_alloc(&ls_used, crow, true);
    uint32_t stg1 = lsram_alloc(&ls_used, crow, true);
    uint32_t cbb  = bh + (sclb > 128u ? sclb : 128u);
    uint32_t cb   = lsram_alloc(&ls_used, cbb, true);
    uint32_t spo  = lsram_alloc(&ls_used, (fmt == TRIPI_V3_GEMM_Q4M) ? 96u : 192u, true);
    uint32_t qsv  = (fmt == TRIPI_V3_GEMM_Q4M) ? lsram_alloc(&ls_used, (uint32_t)ns * 4u * 128u, true) : 0u;
    bool bpf = (!single) && (ls_used + 32u + cbb + 16u <= 32704u);
    uint32_t cb1  = bpf ? lsram_alloc(&ls_used, cbb, true) : 0u;

    /* Group-blocked PF mode for rows <= 8 (RT <= 2): caches A across GBLK groups! */
    bool is_pf = false;
    uint32_t pa0 = 0, pa1 = 0, pcb0 = 0, pcb1 = 0, pstg = 0, pspo = 0, pqsv = 0;
    uint32_t gblk = 1;
    if (single && rt <= 2 && (c_stride_eff % crow) == 0) {
        uint32_t cr = c_stride_eff / crow;
        if (cr > 0 && (cr & (cr - 1u)) == 0) {
            uint32_t lp = 0;
            uint32_t pb = lsram_alloc(&lp, (uint32_t)ns * (uint32_t)ks * 128u, true);
            (void)pb;
            pa0  = lsram_alloc(&lp, (uint32_t)ks * (uint32_t)ast, true);
            pa1  = lsram_alloc(&lp, (uint32_t)ks * (uint32_t)ast, true);
            pcb0 = lsram_alloc(&lp, cbb, true);
            pcb1 = lsram_alloc(&lp, cbb, true);
            pstg = lsram_alloc(&lp, crow, true);
            pspo = lsram_alloc(&lp, (fmt == TRIPI_V3_GEMM_Q4M) ? 96u : 192u, true);
            pqsv = (fmt == TRIPI_V3_GEMM_Q4M) ? lsram_alloc(&lp, (uint32_t)ns * 4u * 128u, true) : 0u;
            if (lp <= 32704u) {
                is_pf = true;
                bpf   = false;
                spo   = pspo;
                qsv   = pqsv;
                gblk  = 65536u / crow;
                if (gblk > 16u) gblk = 16u;
                if (gblk < 1u)  gblk = 1u;
            }
        }
    }
    if (!is_pf && ls_used > 32704u) {
        v3_err(err_buf, err_cap, "LSRAM overflow (%u > 32704)", ls_used);
        return -1;
    }

    V3Emit em;
    memset(&em, 0, sizeof(em));
    tripi_v3_sb_init(&em.sb, 32768);

    /* Args: r0=A, r1=B, r2=C, r3=DESC, r4=NSLICES, r5=NRB, r6=A_SLICE_BYTES, r7=CBASE, r8=NGROUPS[, r9=SEL_PTR] */
    tripi_v3_sb_puts(&em.sb,
        "\t{ cbnz r4, .Lgo; }\n"
        "\t{ b .Ldone; }\n"
        ".Lgo:\n"
        "\t{ add r29, r7, 0; }\n"
        "\t{ add r19, r8, 0; }\n");
    if (bsel) {
        tripi_v3_sb_puts(&em.sb,
            "\t{ ld r10, [r9+0]; }\n"
            "\t{ add r7, r10, 1; }\n"
            "\t{ cbnz r7, .Lsel; }\n"
            "\t{ b .Ldone; }\n"
            ".Lsel:\n"
            "\t{ add r1, r1, r10; }\n");
    }
    v3_lsram_base(&em, "r12");
    v3_add_imm(&em, "r25", "r12", breg);
    v3_add_imm(&em, "r9",  "r12", a0);
    v3_add_imm(&em, "r11", "r12", a1);
    tripi_v3_sb_puts(&em.sb, "\t{ add r23, r3, 0; }\n\t{ add r24, r3, 32; }\n");

    if (is_pf) {
        v3_add_imm(&em, "r9",  "r12", pa0);
        v3_add_imm(&em, "r11", "r12", pa1);
        v3_add_imm(&em, "r20", "r12", pcb0);
        v3_add_imm(&em, "r21", "r12", pcb1);
        v3_add_imm(&em, "r26", "r3",  128u);
        v3_mov32(&em, "r7", bh + sclb);
        tripi_v3_sb_puts(&em.sb,
            "\t{ mul r5, r4, r7; }\n"
            "\t{ add r24, r1, 0; }\n"
            "\t{ add r22, r1, 0; }\n"
            "\t{ add r17, r0, 0; }\n");
        v3_dma_in(&em, "zero", "r26", "r21", "r24");
        v3_sync_flag(&em, 1);
        v3_dma_in(&em, "r7", "r23", "r11", "r17");

        /* .Lblock loop over blocks of up to gblk groups */
        tripi_v3_sb_puts(&em.sb, ".Lblock:\n");
        v3_mov32(&em, "r7", gblk);
        tripi_v3_sb_puts(&em.sb, "\t{ min r16, r19, r7; }\n\t{ add r18, r4, 0; }\n.Lslc:\n");
        tripi_v3_sb_puts(&em.sb,
            "\t{ add r28, r16, 0; }\n"
            "\t{ add r15, r29, 0; }\n"
            "\t{ add r7, r9, 0; }\n\t{ add r9, r11, 0; }\n\t{ add r11, r7, 0; }\n");
        v3_wait_flag(&em, 1);

        /* Prefetch next A slice (or rewind to r0 for next block) */
        int la_ls = v3_new_lbl(&em), la_lb = v3_new_lbl(&em), la_dn = v3_new_lbl(&em);
        tripi_v3_sb_printf(&em.sb,
            "\t{ sub r7, r18, 1; }\n\t{ cbnz r7, .La_nxt%d; }\n"
            "\t{ sub r7, r19, r16; }\n\t{ cbnz r7, .La_rw%d; }\n\t{ b .La_dn%d; }\n"
            ".La_rw%d:\n\t{ add r17, r0, 0; }\n", la_ls, la_lb, la_dn, la_lb);
        v3_sync_flag(&em, 1); v3_dma_in(&em, "r7", "r23", "r11", "r17");
        tripi_v3_sb_printf(&em.sb, "\t{ b .La_dn%d; }\n.La_nxt%d:\n\t{ add r17, r17, r6; }\n", la_dn, la_ls);
        v3_sync_flag(&em, 1); v3_dma_in(&em, "r7", "r23", "r11", "r17");
        tripi_v3_sb_printf(&em.sb, ".La_dn%d:\n", la_dn);

        if (fmt == TRIPI_V3_GEMM_Q4M) emit_sprep4(&em, "r9", rt, ast, spo);
        else emit_sprep(&em, "r9", ks, rt, ast, spo, fmt == TRIPI_V3_GEMM_TERN);

        /* .Lstep loop over groups in this block */
        tripi_v3_sb_puts(&em.sb,
            ".Lstep:\n"
            "\t{ add r7, r20, 0; }\n\t{ add r20, r21, 0; }\n\t{ add r21, r7, 0; }\n");
        v3_wait_flag(&em, 0);

        /* Prefetch next B slice/group */
        int lb_ng = v3_new_lbl(&em), lb_ns = v3_new_lbl(&em), lb_nb = v3_new_lbl(&em), lb_dn = v3_new_lbl(&em);
        tripi_v3_sb_printf(&em.sb,
            "\t{ sub r7, r28, 1; }\n\t{ cbnz r7, .Lb_ng%d; }\n"
            "\t{ sub r7, r18, 1; }\n\t{ cbnz r7, .Lb_ns%d; }\n"
            "\t{ sub r7, r19, r16; }\n\t{ cbnz r7, .Lb_nb%d; }\n\t{ b .Lb_dn%d; }\n"
            ".Lb_nb%d:\n\t{ mul r7, r16, r5; }\n\t{ add r24, r1, r7; }\n\t{ add r22, r24, 0; }\n",
            lb_ng, lb_ns, lb_nb, lb_dn, lb_nb);
        v3_dma_in(&em, "zero", "r26", "r21", "r24");
        tripi_v3_sb_printf(&em.sb, "\t{ b .Lb_dn%d; }\n.Lb_ns%d:\n", lb_dn, lb_ns);
        v3_add_imm(&em, "r22", "r22", bh + sclb);
        tripi_v3_sb_puts(&em.sb, "\t{ add r24, r22, 0; }\n");
        v3_dma_in(&em, "zero", "r26", "r21", "r24");
        tripi_v3_sb_printf(&em.sb, "\t{ b .Lb_dn%d; }\n.Lb_ng%d:\n\t{ add r24, r24, r5; }\n", lb_dn, lb_ng);
        v3_dma_in(&em, "zero", "r26", "r21", "r24");
        tripi_v3_sb_printf(&em.sb, ".Lb_dn%d:\n", lb_dn);

        if (fmt == TRIPI_V3_GEMM_TERN)     emit_expand_tern(&em, "r20", bh);
        else if (fmt == TRIPI_V3_GEMM_Q4T) emit_expand_q4t(&em, "r20", bh);
        else if (fmt == TRIPI_V3_GEMM_Q8)  emit_expand_q8(&em, "r20", bh);
        else                               emit_expand_q4m(&em, "r20", bh, ns, qsv);

        int l_pw = v3_new_lbl(&em);
        tripi_v3_sb_printf(&em.sb, "\t{ sub r7, r18, 1; }\n\t{ cbnz r7, .Lpw%d; }\n", l_pw);
        v3_wait_flag(&em, 3);
        tripi_v3_sb_printf(&em.sb, ".Lpw%d:\n", l_pw);

        emit_strips(&em, fmt, "r9", pstg - breg, "r20", ks, ns, rt, ast, kw,
                    bh, sclb, spo, true, true, c_stride_eff / crow);

        tripi_v3_sb_puts(&em.sb,
            "\t{ sub r28, r28, 1; }\n\t{ cbnz r28, .Lstep; }\n"
            "\t{ sub r18, r18, 1; }\n\t{ cbnz r18, .Lslc; }\n");
        v3_mov32(&em, "r7", c_stride_eff);
        tripi_v3_sb_puts(&em.sb,
            "\t{ mul r7, r16, r7; }\n\t{ add r2, r2, r7; }\n"
            "\t{ mul r7, r16, r5; }\n\t{ add r1, r1, r7; }\n"
            "\t{ sub r19, r19, r16; }\n\t{ cbnz r19, .Lblock; }\n");
    } else {
        /* Plain / BPF double-buffered B path (M=24, 48 and RT=3 rows=9..12) */
        v3_add_imm(&em, "r20", "r12", cb);
        v3_add_imm(&em, "r26", "r3",  128u);
        if (bpf) {
            v3_mov32(&em, "r7", cb1);
            tripi_v3_sb_puts(&em.sb, "\t{ add r21, r12, r7; }\n");
            v3_dma_in(&em, "zero", "r26", "r21", "r1");
        }
        tripi_v3_sb_puts(&em.sb,
            ".Lgroup:\n"
            "\t{ mov4 t0, 0; }\n"
            "\t{ add r15, r29, 0; }\n"
            "\t{ add r16, r5, 0; }\n"
            "\t{ add r18, r4, 0; }\n"
            "\t{ add r22, r0, 0; }\n"
            ".Lslice:\n");
        if (bpf) {
            int l_nb = v3_new_lbl(&em);
            tripi_v3_sb_puts(&em.sb, "\t{ add r7, r20, 0; }\n\t{ add r20, r21, 0; }\n\t{ add r21, r7, 0; }\n");
            v3_wait_flag(&em, 0);
            v3_add_imm(&em, "r1", "r1", bh + sclb);
            tripi_v3_sb_printf(&em.sb,
                "\t{ sub r7, r18, 1; }\n\t{ sub r10, r19, 1; }\n\t{ or r7, r7, r10; }\n"
                "\t{ cbnz r7, .Lbpf%d; }\n\t{ b .Lbpf_dn%d; }\n.Lbpf%d:\n", l_nb, l_nb, l_nb);
            v3_dma_in(&em, "zero", "r26", "r21", "r1");
            tripi_v3_sb_printf(&em.sb, ".Lbpf_dn%d:\n", l_nb);
        } else {
            v3_dma_in(&em, "zero", "r26", "r20", "r1");
            v3_add_imm(&em, "r1", "r1", bh + sclb);
        }

        tripi_v3_sb_puts(&em.sb, "\t{ add r16, r5, 0; }\n\t{ add r17, r22, 0; }\n\t{ add r15, r29, 0; }\n");
        v3_sync_flag(&em, 1);
        v3_dma_in(&em, "r7", "r23", "r9", "r17");
        v3_add_imm(&em, "r17", "r17", a_rb_stride);
        if (!bpf) v3_wait_flag(&em, 0);

        if (fmt == TRIPI_V3_GEMM_TERN)     emit_expand_tern(&em, "r20", bh);
        else if (fmt == TRIPI_V3_GEMM_Q4T) emit_expand_q4t(&em, "r20", bh);
        else if (fmt == TRIPI_V3_GEMM_Q8)  emit_expand_q8(&em, "r20", bh);
        else                               emit_expand_q4m(&em, "r20", bh, ns, qsv);

        if (single) {
            v3_wait_flag(&em, 1);
            int l_sw = v3_new_lbl(&em);
            tripi_v3_sb_printf(&em.sb, "\t{ sub r7, r18, 1; }\n\t{ cbnz r7, .Lsw%d; }\n", l_sw);
            v3_wait_flag(&em, 3);
            tripi_v3_sb_printf(&em.sb, ".Lsw%d:\n", l_sw);
            if (fmt == TRIPI_V3_GEMM_Q4M) emit_sprep4(&em, "r9", rt, ast, spo);
            else emit_sprep(&em, "r9", ks, rt, ast, spo, fmt == TRIPI_V3_GEMM_TERN);
            emit_strips(&em, fmt, "r9", stg0 - breg, "r20", ks, ns, rt, ast, kw,
                        bh, sclb, spo, true, false, 1u);
        } else {
            tripi_v3_sb_puts(&em.sb, ".Lrb:\n\t{ sub r16, r16, 2; }\n");
            v3_wait_flag(&em, 1);
            v3_sync_flag(&em, 2);
            v3_dma_in(&em, "r7", "r23", "r11", "r17");
            v3_add_imm(&em, "r17", "r17", a_rb_stride);
            if (fmt == TRIPI_V3_GEMM_Q4M) emit_sprep4(&em, "r9", rt, ast, spo);
            else emit_sprep(&em, "r9", ks, rt, ast, spo, fmt == TRIPI_V3_GEMM_TERN);
            emit_strips(&em, fmt, "r9", stg0 - breg, "r20", ks, ns, rt, ast, kw,
                        bh, sclb, spo, false, false, 1u);

            v3_wait_flag(&em, 2);
            int l_pf = v3_new_lbl(&em);
            tripi_v3_sb_printf(&em.sb, "\t{ cbnz r16, .Lpf%d; }\n\t{ b .Lpfsk%d; }\n.Lpf%d:\n", l_pf, l_pf, l_pf);
            v3_sync_flag(&em, 1);
            v3_dma_in(&em, "r7", "r23", "r9", "r17");
            v3_add_imm(&em, "r17", "r17", a_rb_stride);
            tripi_v3_sb_printf(&em.sb, ".Lpfsk%d:\n", l_pf);

            if (fmt == TRIPI_V3_GEMM_Q4M) emit_sprep4(&em, "r11", rt, ast, spo);
            else emit_sprep(&em, "r11", ks, rt, ast, spo, fmt == TRIPI_V3_GEMM_TERN);
            emit_strips(&em, fmt, "r11", stg1 - breg, "r20", ks, ns, rt, ast, kw,
                        bh, sclb, spo, false, false, 1u);
            tripi_v3_sb_puts(&em.sb, "\t{ cbnz r16, .Lrb; }\n");
        }

        tripi_v3_sb_puts(&em.sb, "\t{ add r22, r22, r6; }\n\t{ sub r18, r18, 1; }\n\t{ cbnz r18, .Lslice; }\n");
        v3_add_imm(&em, "r2", "r2", c_stride_eff);
        tripi_v3_sb_puts(&em.sb, "\t{ sub r19, r19, 1; }\n\t{ cbnz r19, .Lgroup; }\n");
    }

    v3_wait_flag(&em, 3); /* Drain final row block before exiting */
    if (em.sb.oom) { tripi_v3_sb_free(&em.sb); v3_err(err_buf, err_cap, "oom emitting gemm"); return -1; }

    int rc = tripi_v3_assemble_vliw(em.sb.data, bsel ? 10 : 9, true, out_img, err_buf, err_cap);
    tripi_v3_sb_free(&em.sb);
    return rc;
}

int tripi_v3_build_gemm_gs(TriPiV3GemmFmt fmt, int ks, int ns, int nrb, int rows,
                           uint32_t c_stride, bool live_cdrain,
                           TriPiV3Image *out_img, char *err_buf, size_t err_cap) {
    return tripi_v3_build_gemm_gs_ex(fmt, ks, ns, nrb, rows, c_stride, live_cdrain, false,
                                     out_img, err_buf, err_cap);
}

/* ============================================================================
 * Relocatable TCB Chain & GM Window Bundle Builder
 * ============================================================================ */
#define V3_TCB_LEN        128u
#define V3_GRID_SEGMMU    3u
#define V3_TASK_INDEX     3u
#define V3_FLAG_TASK      1u
#define V3_FLAG_GROUP_END (1u << 6)
#define V3_DEP_NONE       0u
#define V3_DEP_PRE_ALL    (2u << 4)
#define V3_IRQ_INTER      0x11Cu
#define V3_IRQ_FINAL      0x73Du
#define V3_GM_WINDOW      (4u << 20)
#define V3_TEXT_GM_CAP    (5u << 19) /* 2.5 MiB */
#define V3_TEXT_GM_ALIGN  256u
#define V3_GEMM_C_OFF     (3u << 20) /* 3.0 .. 3.75 MiB */
#define V3_GEMM_C_REG     65536u
#define V3_SYNC_TO_GM     (1u << 30)

#define V3_STACK_BYTES    8192u
#define V3_PRIV_BYTES     4096u
#define V3_SCRATCH_STRIDE (V3_STACK_BYTES + V3_PRIV_BYTES)
#define V3_PP_SLOT_BYTES  64u

typedef struct {
    uint8_t  hash[TRIPI_SHA256_BYTES];
    int32_t  text_bid;
    uint32_t text_off;
    int32_t  cnst_bid;
    bool     in_gm;
} V3ImageEntry;

typedef struct {
    int32_t  sp_bid;
    uint32_t sp_off;
    int32_t  pp_bid;
    uint32_t pp_off;
    uint32_t dp_off;
} V3TaskRec;

typedef struct {
    int32_t    text_bid;
    uint32_t   text_off;
    int32_t    cnst_bid;
    uint32_t   dep;
    V3TaskRec *tasks;
    int        n_tasks;
} V3GroupRec;

struct TriPiV3Bundle {
    bool               use_gm_text;
    int32_t            gm_bid;
    uint32_t           gm_text_top;
    uint8_t           *gm_init; /* [V3_TEXT_GM_CAP] */
    uint32_t           gm_text_pages;
    int32_t            preload_tcb_bid;
    uint32_t           preload_tcb_off;
    uint32_t           preload_ntasks;
    int32_t            barrier_img_gm;
    int32_t            barrier_img_ddr;

    /* Shared stack+priv scratch (13 TEC slots, 0 payload bytes) & packed param-block slab */
    int32_t            scratch_bid;
    int32_t            pp_bid;
    uint8_t           *pp_slab;
    uint64_t           pp_len, pp_cap;

    TriPiNpuBufDesc   *bufs;
    uint32_t           n_bufs, cap_bufs;
    TriPiNpuReloc     *relocs;
    uint32_t           n_relocs, cap_relocs;
    TriPiNpuJobDesc   *jobs;
    uint32_t           n_jobs, cap_jobs;
    uint8_t           *payload;
    uint64_t           pay_len, pay_cap;

    V3ImageEntry      *imgs;
    uint32_t           n_imgs, cap_imgs;

    /* Active chain being recorded */
    bool               in_chain;
    V3GroupRec        *groups;
    uint32_t           n_groups, cap_groups;
};

static int pp_alloc(TriPiV3Bundle *b, uint32_t nbytes, uint32_t *out_off) {
    uint64_t off = (b->pp_len + 63ULL) & ~63ULL;
    if (off + nbytes > b->pp_cap) {
        uint64_t nc = b->pp_cap ? b->pp_cap * 2ULL : 65536ULL;
        while (nc < off + nbytes) nc *= 2ULL;
        uint8_t *np = (uint8_t *)realloc(b->pp_slab, (size_t)nc);
        if (!np) return -1;
        memset(np + b->pp_cap, 0, (size_t)(nc - b->pp_cap));
        b->pp_slab = np;
        b->pp_cap = nc;
    }
    memset(b->pp_slab + off, 0, nbytes);
    b->pp_len = off + nbytes;
    *out_off = (uint32_t)off;
    return 0;
}

static int pay_append(TriPiV3Bundle *b, const void *data, uint64_t len, uint64_t *out_off) {
    uint64_t off = (b->pay_len + 15ULL) & ~15ULL;
    if (off + len > b->pay_cap) {
        uint64_t nc = b->pay_cap ? b->pay_cap : 65536ULL;
        while (nc < off + len) nc *= 2ULL;
        uint8_t *p = (uint8_t *)realloc(b->payload, (size_t)nc);
        if (!p) return -1;
        b->payload = p;
        b->pay_cap = nc;
    }
    if (off > b->pay_len) memset(b->payload + b->pay_len, 0, (size_t)(off - b->pay_len));
    if (len > 0 && data) memcpy(b->payload + off, data, (size_t)len);
    else if (len > 0)    memset(b->payload + off, 0, (size_t)len);
    b->pay_len = off + len;
    if (out_off) *out_off = off;
    return 0;
}

int32_t tripi_v3_bundle_add_buf(TriPiV3Bundle *b, uint64_t nbytes, uint32_t data_type,
                                uint32_t bflags, const void *init_data, uint64_t init_len) {
    if (!b || nbytes == 0) return -1;
    if (b->n_bufs == b->cap_bufs) {
        uint32_t nc = b->cap_bufs ? b->cap_bufs * 2u : 64u;
        TriPiNpuBufDesc *nb = (TriPiNpuBufDesc *)realloc(b->bufs, nc * sizeof(TriPiNpuBufDesc));
        if (!nb) return -1;
        b->bufs = nb;
        b->cap_bufs = nc;
    }
    TriPiNpuBufDesc *d = &b->bufs[b->n_bufs];
    memset(d, 0, sizeof(*d));
    d->nbytes    = nbytes;
    d->data_type = data_type;
    d->flags     = bflags;
    if (init_data && init_len > 0) {
        if (init_len > nbytes) return -1;
        uint64_t off = 0;
        if (pay_append(b, init_data, init_len, &off) != 0) return -1;
        d->flags   |= TRIPI_NPU_BFLAG_HAS_INIT;
        d->init_len = init_len;
        d->init_off = off;
    }
    return (int32_t)(b->n_bufs++);
}

int32_t tripi_v3_bundle_add_ext_buf(TriPiV3Bundle *b, uint64_t nbytes, uint32_t data_type,
                                    const char *rel_fname) {
    if (!b || nbytes == 0 || !rel_fname || !rel_fname[0]) return -1;
    size_t fn_len = strlen(rel_fname) + 1u;
    if (fn_len > 64u) return -1;
    if (b->n_bufs == b->cap_bufs) {
        uint32_t nc = b->cap_bufs ? b->cap_bufs * 2u : 64u;
        TriPiNpuBufDesc *nb = (TriPiNpuBufDesc *)realloc(b->bufs, nc * sizeof(TriPiNpuBufDesc));
        if (!nb) return -1;
        b->bufs = nb;
        b->cap_bufs = nc;
    }
    uint64_t off = 0;
    if (pay_append(b, rel_fname, (uint64_t)fn_len, &off) != 0) return -1;
    TriPiNpuBufDesc *d = &b->bufs[b->n_bufs];
    memset(d, 0, sizeof(*d));
    d->nbytes    = nbytes;
    d->data_type = data_type;
    d->flags     = TRIPI_NPU_BFLAG_EXT_FILE;
    d->init_len  = (uint64_t)fn_len;
    d->init_off  = off;
    return (int32_t)(b->n_bufs++);
}

int tripi_v3_bundle_add_reloc(TriPiV3Bundle *b, uint32_t dst_bid, uint32_t dst_off,
                              uint32_t src_kind, uint32_t src_id, int64_t addend) {
    if (!b) return -1;
    if (b->n_relocs == b->cap_relocs) {
        uint32_t nc = b->cap_relocs ? b->cap_relocs * 2u : 256u;
        TriPiNpuReloc *nr = (TriPiNpuReloc *)realloc(b->relocs, nc * sizeof(TriPiNpuReloc));
        if (!nr) return -1;
        b->relocs = nr;
        b->cap_relocs = nc;
    }
    TriPiNpuReloc *r = &b->relocs[b->n_relocs++];
    r->dst_bid  = dst_bid;
    r->dst_off  = dst_off;
    r->src_kind = src_kind;
    r->src_id   = src_id;
    r->addend   = addend;
    return 0;
}

int32_t tripi_v3_bundle_add_image(TriPiV3Bundle *b, const TriPiV3Image *img, bool force_ddr) {
    if (!b || !img || !img->text || img->text_len == 0) return -1;
    TriPiSha256 sh;
    tripi_sha256_init(&sh);
    uint8_t tag = force_ddr ? 1u : 0u;
    tripi_sha256_update(&sh, &tag, 1);
    tripi_sha256_update(&sh, img->text, img->text_len);
    if (img->rodata && img->rodata_len > 0) tripi_sha256_update(&sh, img->rodata, img->rodata_len);
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&sh, dig);

    for (uint32_t i = 0; i < b->n_imgs; i++) {
        if (memcmp(b->imgs[i].hash, dig, TRIPI_SHA256_BYTES) == 0) return (int32_t)i;
    }
    if (b->n_imgs == b->cap_imgs) {
        uint32_t nc = b->cap_imgs ? b->cap_imgs * 2u : 32u;
        V3ImageEntry *ni = (V3ImageEntry *)realloc(b->imgs, nc * sizeof(V3ImageEntry));
        if (!ni) return -1;
        b->imgs = ni;
        b->cap_imgs = nc;
    }

    int32_t text_bid = -1;
    uint32_t text_off = 0;
    bool in_gm = false;
    if (b->use_gm_text && !force_ddr && b->gm_bid >= 0) {
        uint32_t off = (b->gm_text_top + V3_TEXT_GM_ALIGN - 1u) & ~(V3_TEXT_GM_ALIGN - 1u);
        if ((uint64_t)off + img->text_len + 16ULL <= V3_TEXT_GM_CAP) {
            memcpy(b->gm_init + off, img->text, img->text_len);
            b->gm_text_top = off + (uint32_t)img->text_len + 16u;
            text_bid = b->gm_bid;
            text_off = off;
            in_gm = true;
        }
    }
    if (!in_gm) {
        text_bid = tripi_v3_bundle_add_buf(b, img->text_len, TRIPI_V3_MM_TEXT, 0, img->text, img->text_len);
        if (text_bid < 0) return -1;
        text_off = 0;
    }

    uint64_t csz = img->rodata_len > 4096u ? img->rodata_len : 4096u;
    int32_t cnst_bid = tripi_v3_bundle_add_buf(b, csz, TRIPI_V3_MM_STATIC, 0,
                                               img->rodata_len ? img->rodata : NULL, img->rodata_len);
    if (cnst_bid < 0) return -1;

    V3ImageEntry *ie = &b->imgs[b->n_imgs];
    memcpy(ie->hash, dig, TRIPI_SHA256_BYTES);
    ie->text_bid = text_bid;
    ie->text_off = text_off;
    ie->cnst_bid = cnst_bid;
    ie->in_gm    = in_gm;
    return (int32_t)(b->n_imgs++);
}

TriPiV3Bundle *tripi_v3_bundle_create(bool use_gm_text, char *err_buf, size_t err_cap) {
    TriPiV3Bundle *b = (TriPiV3Bundle *)calloc(1, sizeof(TriPiV3Bundle));
    if (!b) return NULL;
    b->use_gm_text     = use_gm_text;
    b->gm_bid          = -1;
    b->preload_tcb_bid = -1;
    b->barrier_img_gm  = -1;
    b->barrier_img_ddr = -1;
    b->scratch_bid     = -1;
    b->pp_bid          = -1;

    if (use_gm_text) {
        b->gm_init = (uint8_t *)calloc(1, V3_TEXT_GM_CAP);
        if (!b->gm_init) { tripi_v3_bundle_destroy(b); return NULL; }
        b->gm_bid = tripi_v3_bundle_add_buf(b, V3_GM_WINDOW, TRIPI_V3_MM_REUSE, TRIPI_NPU_BFLAG_GM_WINDOW, NULL, 0);
        if (b->gm_bid < 0) { tripi_v3_bundle_destroy(b); return NULL; }
    }

    b->scratch_bid = tripi_v3_bundle_add_buf(b, 13ULL * V3_SCRATCH_STRIDE, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    b->pp_bid      = tripi_v3_bundle_add_buf(b, 64ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    if (b->scratch_bid < 0 || b->pp_bid < 0) { tripi_v3_bundle_destroy(b); return NULL; }
    /* Reserve first 64 bytes of pp_slab as zeroed dummy param block for barrier tasks */
    uint32_t dummy_off = 0;
    if (pp_alloc(b, V3_PP_SLOT_BYTES, &dummy_off) != 0) { tripi_v3_bundle_destroy(b); return NULL; }

    TriPiV3Image bar;
    if (tripi_v3_barrier_image(&bar, err_buf, err_cap) != 0) {
        tripi_v3_bundle_destroy(b);
        return NULL;
    }
    b->barrier_img_ddr = tripi_v3_bundle_add_image(b, &bar, true);
    b->barrier_img_gm  = use_gm_text ? tripi_v3_bundle_add_image(b, &bar, false) : b->barrier_img_ddr;
    tripi_v3_image_free(&bar);
    if (b->barrier_img_ddr < 0 || b->barrier_img_gm < 0) {
        tripi_v3_bundle_destroy(b);
        return NULL;
    }
    return b;
}

static void clear_active_chain(TriPiV3Bundle *b) {
    for (uint32_t i = 0; i < b->n_groups; i++) free(b->groups[i].tasks);
    free(b->groups);
    b->groups = NULL;
    b->n_groups = b->cap_groups = 0;
    b->in_chain = false;
}

void tripi_v3_bundle_destroy(TriPiV3Bundle *b) {
    if (!b) return;
    clear_active_chain(b);
    free(b->gm_init);
    free(b->pp_slab);
    free(b->bufs);
    free(b->relocs);
    free(b->jobs);
    free(b->payload);
    free(b->imgs);
    free(b);
}

static int chain_push_group(TriPiV3Bundle *b, int32_t img_id, uint32_t dep,
                            const V3TaskRec *tasks, int n_tasks) {
    if (!b || !b->in_chain || img_id < 0 || (uint32_t)img_id >= b->n_imgs || n_tasks <= 0) return -1;
    if (b->n_groups == b->cap_groups) {
        uint32_t nc = b->cap_groups ? b->cap_groups * 2u : 32u;
        V3GroupRec *ng = (V3GroupRec *)realloc(b->groups, nc * sizeof(V3GroupRec));
        if (!ng) return -1;
        b->groups = ng;
        b->cap_groups = nc;
    }
    V3GroupRec *g = &b->groups[b->n_groups++];
    g->text_bid = b->imgs[img_id].text_bid;
    g->text_off = b->imgs[img_id].text_off;
    g->cnst_bid = b->imgs[img_id].cnst_bid;
    g->dep      = dep;
    g->n_tasks  = n_tasks;
    g->tasks    = (V3TaskRec *)malloc((size_t)n_tasks * sizeof(V3TaskRec));
    if (!g->tasks) { b->n_groups--; return -1; }
    memcpy(g->tasks, tasks, (size_t)n_tasks * sizeof(V3TaskRec));
    return 0;
}

static int chain_push_barrier(TriPiV3Bundle *b, bool force_ddr) {
    uint32_t base = 12u * V3_SCRATCH_STRIDE;
    V3TaskRec tr = { b->scratch_bid, base + V3_STACK_BYTES, b->pp_bid, 0u, base + V3_STACK_BYTES };
    int32_t bar_img = force_ddr ? b->barrier_img_ddr : b->barrier_img_gm;
    return chain_push_group(b, bar_img, V3_DEP_PRE_ALL, &tr, 1);
}

int tripi_v3_bundle_chain_begin(TriPiV3Bundle *b) {
    if (!b) return -1;
    clear_active_chain(b);
    b->in_chain = true;
    return 0;
}

int32_t tripi_v3_bundle_chain_add_cl(
    TriPiV3Bundle *b,
    int32_t img_id,
    int ntasks,
    const TriPiV3Arg *args,
    int n_args,
    int core_id_arg_idx,
    uint32_t *out_pp_first_off,
    uint32_t *out_pp_stride
) {
    if (!b || !b->in_chain || ntasks < 1 || ntasks > 12 || n_args < 0 || n_args > 16) return -1;
    uint32_t pp_base = 0;
    if (pp_alloc(b, (uint32_t)ntasks * V3_PP_SLOT_BYTES, &pp_base) != 0) return -1;
    for (int t = 0; t < ntasks; t++) {
        uint8_t *pp = b->pp_slab + pp_base + (size_t)t * V3_PP_SLOT_BYTES;
        for (int a = 0; a < n_args; a++) {
            uint32_t v = (a == core_id_arg_idx) ? (uint32_t)t : (args[a].kind == 0 ? args[a].id : 0u);
            wr_u32(pp + (size_t)a * 4u, v);
        }
    }

    /* Emit relocations for pointer args in every task's pp */
    for (int t = 0; t < ntasks; t++) {
        uint32_t pp_off = pp_base + (uint32_t)t * V3_PP_SLOT_BYTES;
        for (int a = 0; a < n_args; a++) {
            if (a == core_id_arg_idx) continue;
            if (args[a].kind == 1) {
                if (tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp_off + (uint32_t)a * 4u,
                                              TRIPI_NPU_RELOC_BUF_ASID0_U32, args[a].id, args[a].addend) != 0) return -1;
            } else if (args[a].kind == 2) {
                if (tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp_off + (uint32_t)a * 4u,
                                              TRIPI_NPU_RELOC_SLOT_ASID0_U32, args[a].id, args[a].addend) != 0) return -1;
            }
        }
    }

    /* Split across cores (4 tasks/core).
     * Hardware rule (zhouyi.py:130): [PRE_ALL g0][0 g1][0 g2] is UNSAFE because free groups
     * g1/g2 can bypass g0's gate. Multi-core kernels must be gated by a leading 1-task
     * DEP_PRE_ALL barrier before releasing [0 g0][0 g1][0 g2]! */
    if (ntasks > 4) {
        if (b->n_groups > 0 && b->groups[b->n_groups - 1].dep != V3_DEP_PRE_ALL) {
            if (chain_push_barrier(b, false) != 0) return -1;
        }
        int t = 0;
        while (t < ntasks) {
            int chunk = (ntasks - t > 4) ? 4 : (ntasks - t);
            V3TaskRec tr[4];
            for (int k = 0; k < chunk; k++) {
                uint32_t base = (uint32_t)(t + k) * V3_SCRATCH_STRIDE;
                tr[k].sp_bid = b->scratch_bid;
                tr[k].sp_off = base + V3_STACK_BYTES;
                tr[k].pp_bid = b->pp_bid;
                tr[k].pp_off = pp_base + (uint32_t)(t + k) * V3_PP_SLOT_BYTES;
                tr[k].dp_off = base + V3_STACK_BYTES;
            }
            if (chain_push_group(b, img_id, V3_DEP_NONE, tr, chunk) != 0) return -1;
            t += chunk;
        }
    } else {
        V3TaskRec tr[4];
        for (int k = 0; k < ntasks; k++) {
            uint32_t base = (uint32_t)k * V3_SCRATCH_STRIDE;
            tr[k].sp_bid = b->scratch_bid;
            tr[k].sp_off = base + V3_STACK_BYTES;
            tr[k].pp_bid = b->pp_bid;
            tr[k].pp_off = pp_base + (uint32_t)k * V3_PP_SLOT_BYTES;
            tr[k].dp_off = base + V3_STACK_BYTES;
        }
        if (chain_push_group(b, img_id, V3_DEP_PRE_ALL, tr, ntasks) != 0) return -1;
    }
    if (out_pp_first_off) *out_pp_first_off = pp_base;
    if (out_pp_stride)    *out_pp_stride    = V3_PP_SLOT_BYTES;
    return b->pp_bid;
}

int tripi_v3_bundle_chain_add_gemm_gs(
    TriPiV3Bundle *b,
    int32_t img_id,
    int32_t desc_bid,
    TriPiV3GemmFmt fmt,
    int ks, int ns, int nrb, int nslices, int ngroups, int rows,
    TriPiV3Arg arg_a,
    TriPiV3Arg arg_b,
    TriPiV3Arg arg_c
) {
    if (!b || !b->in_chain || img_id < 0 || desc_bid < 0 || ngroups <= 0) return -1;
    /* Exact ops.py GemmGSRunner group distribution planner */
    int best_r = 1;
    int best_cost = 1 << 30;
    for (int r = 1; r <= ngroups; r++) {
        int max_run = (ngroups + r - 1) / r;
        int nl = (r + 11) / 12;
        int cost = nl * (max_run + 2);
        if (cost < best_cost) { best_cost = cost; best_r = r; }
    }
    int n_tasks = best_r;
    int n_launches = (n_tasks + 11) / 12;
    int rt = (rows > 0) ? ((rows + 3) / 4) : 3;
    uint32_t a_slice = (rows > 0) ? ((uint32_t)ks * 32u * (uint32_t)rt) : ((uint32_t)nrb * (uint32_t)ks * 96u);
    uint32_t gb = tripi_v3_gemm_b_group_bytes(fmt, ks, ns, nslices);
    uint32_t gstride = (uint32_t)nrb * (uint32_t)ns * 768u;

    /* Compute (g0, ng) per active task */
    int *t_g0 = (int *)malloc((size_t)n_tasks * sizeof(int));
    int *t_ng = (int *)malloc((size_t)n_tasks * sizeof(int));
    if (!t_g0 || !t_ng) { free(t_g0); free(t_ng); return -1; }
    int gcur = 0;
    for (int i = 0; i < n_tasks; i++) {
        int n = ngroups / n_tasks + (i < (ngroups % n_tasks) ? 1 : 0);
        t_g0[i] = gcur;
        t_ng[i] = n;
        gcur += n;
    }

    for (int li = 0; li < n_launches; li++) {
        uint32_t pp_base = 0;
        if (pp_alloc(b, 13u * V3_PP_SLOT_BYTES, &pp_base) != 0) { free(t_g0); free(t_ng); return -1; }
        /* First fill static u32 args into pp_slab */
        for (int t = 0; t < 13; t++) {
            int ti = li * 12 + t;
            uint8_t *pp = b->pp_slab + pp_base + (size_t)t * V3_PP_SLOT_BYTES;
            if (t < 12 && ti < n_tasks) {
                wr_u32(pp + 16, (uint32_t)nslices);
                wr_u32(pp + 20, (uint32_t)nrb);
                wr_u32(pp + 24, a_slice);
                wr_u32(pp + 28, b->use_gm_text ? 0u : (0xF8000000u + 65536u * (uint32_t)(t % 4)));
                wr_u32(pp + 32, (uint32_t)t_ng[ti]);
            }
            /* Unused tasks & 13th barrier task keep nslices=0 -> immediate .Ldone exit! */
        }

        /* Emit pointer relocations for active tasks */
        for (int t = 0; t < 12; t++) {
            int ti = li * 12 + t;
            if (ti >= n_tasks) break;
            uint32_t pp = pp_base + (uint32_t)t * V3_PP_SLOT_BYTES;
            uint32_t ak = (arg_a.kind == 2) ? TRIPI_NPU_RELOC_SLOT_ASID0_U32 : TRIPI_NPU_RELOC_BUF_ASID0_U32;
            uint32_t bk = (arg_b.kind == 2) ? TRIPI_NPU_RELOC_SLOT_ASID0_U32 : TRIPI_NPU_RELOC_BUF_ASID0_U32;
            uint32_t ck = (arg_c.kind == 2) ? TRIPI_NPU_RELOC_SLOT_ASID0_U32 : TRIPI_NPU_RELOC_BUF_ASID0_U32;
            if (tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 0,  ak, arg_a.id, arg_a.addend) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 4,  bk, arg_b.id, arg_b.addend + (int64_t)t_g0[ti] * (int64_t)gb) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 8,  ck, arg_c.id, arg_c.addend + (int64_t)t_g0[ti] * (int64_t)gstride) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 12, TRIPI_NPU_RELOC_BUF_ASID0_U32, (uint32_t)desc_bid, 0) != 0) {
                free(t_g0); free(t_ng); return -1;
            }
            if (b->use_gm_text && b->gm_bid >= 0) {
                if (tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 28,
                                              TRIPI_NPU_RELOC_BUF_ASID0_U32, (uint32_t)b->gm_bid,
                                              (int64_t)V3_GEMM_C_OFF + (int64_t)t * (int64_t)V3_GEMM_C_REG) != 0) {
                    free(t_g0); free(t_ng); return -1;
                }
            }
        }

        /* Gate multi-core GEMM behind a 1-task DEP_PRE_ALL barrier when preceded by free groups,
         * then run all 3 core groups in parallel with closing 1-task DEP_PRE_ALL barrier. */
        if (b->n_groups > 0 && b->groups[b->n_groups - 1].dep != V3_DEP_PRE_ALL) {
            if (chain_push_barrier(b, false) != 0) {
                free(t_g0); free(t_ng); return -1;
            }
        }
        for (int c = 0; c < 3; c++) {
            V3TaskRec tr[4];
            for (int k = 0; k < 4; k++) {
                uint32_t base = (uint32_t)(c * 4 + k) * V3_SCRATCH_STRIDE;
                tr[k].sp_bid = b->scratch_bid;
                tr[k].sp_off = base + V3_STACK_BYTES;
                tr[k].pp_bid = b->pp_bid;
                tr[k].pp_off = pp_base + (uint32_t)(c * 4 + k) * V3_PP_SLOT_BYTES;
                tr[k].dp_off = base + V3_STACK_BYTES;
            }
            if (chain_push_group(b, img_id, V3_DEP_NONE, tr, 4) != 0) {
                free(t_g0); free(t_ng); return -1;
            }
        }
        uint32_t b12 = 12u * V3_SCRATCH_STRIDE;
        V3TaskRec trb = { b->scratch_bid, b12 + V3_STACK_BYTES,
                          b->pp_bid, pp_base + 12u * V3_PP_SLOT_BYTES,
                          b12 + V3_STACK_BYTES };
        if (chain_push_group(b, img_id, V3_DEP_PRE_ALL, &trb, 1) != 0) {
            free(t_g0); free(t_ng); return -1;
        }
    }

    free(t_g0);
    free(t_ng);
    return 0;
}

int tripi_v3_bundle_chain_add_gemm_gs_bsel(
    TriPiV3Bundle *b,
    int32_t img_id,
    int32_t desc_bid,
    TriPiV3GemmFmt fmt,
    int ks, int ns, int nrb, int nslices, int ngroups, int rows,
    int heads, uint32_t a_stride, uint32_t c_stride,
    TriPiV3Arg arg_a,
    TriPiV3Arg arg_b,
    TriPiV3Arg arg_c,
    TriPiV3Arg arg_sel
) {
    if (!b || !b->in_chain || img_id < 0 || desc_bid < 0 || ngroups <= 0 || heads <= 0) return -1;
    int best_r = 1;
    int best_cost = 1 << 30;
    for (int r = 1; r <= ngroups; r++) {
        int max_run = (ngroups + r - 1) / r;
        int ntask = heads * r;
        int nl = (ntask + 11) / 12;
        int cost = nl * (max_run + 2);
        if (cost < best_cost) { best_cost = cost; best_r = r; }
    }
    int n_tasks = heads * best_r;
    int n_launches = (n_tasks + 11) / 12;
    int rt = (rows > 0) ? ((rows + 3) / 4) : 3;
    uint32_t a_slice = (rows > 0) ? ((uint32_t)ks * 32u * (uint32_t)rt) : ((uint32_t)nrb * (uint32_t)ks * 96u);
    uint32_t gb = tripi_v3_gemm_b_group_bytes(fmt, ks, ns, nslices);
    uint32_t gstride = (uint32_t)nrb * (uint32_t)ns * 768u;

    int *t_h  = (int *)malloc((size_t)n_tasks * sizeof(int));
    int *t_g0 = (int *)malloc((size_t)n_tasks * sizeof(int));
    int *t_ng = (int *)malloc((size_t)n_tasks * sizeof(int));
    if (!t_h || !t_g0 || !t_ng) { free(t_h); free(t_g0); free(t_ng); return -1; }
    int idx = 0;
    for (int h = 0; h < heads; h++) {
        int gcur = 0;
        for (int i = 0; i < best_r; i++) {
            int n = ngroups / best_r + (i < (ngroups % best_r) ? 1 : 0);
            t_h[idx]  = h;
            t_g0[idx] = gcur;
            t_ng[idx] = n;
            idx++;
            gcur += n;
        }
    }

    for (int li = 0; li < n_launches; li++) {
        uint32_t pp_base = 0;
        if (pp_alloc(b, 13u * V3_PP_SLOT_BYTES, &pp_base) != 0) { free(t_h); free(t_g0); free(t_ng); return -1; }
        for (int t = 0; t < 13; t++) {
            int ti = li * 12 + t;
            uint8_t *pp = b->pp_slab + pp_base + (size_t)t * V3_PP_SLOT_BYTES;
            if (t < 12 && ti < n_tasks) {
                wr_u32(pp + 16, (uint32_t)nslices);
                wr_u32(pp + 20, (uint32_t)nrb);
                wr_u32(pp + 24, a_slice);
                wr_u32(pp + 28, b->use_gm_text ? 0u : (0xF8000000u + 65536u * (uint32_t)(t % 4)));
                wr_u32(pp + 32, (uint32_t)t_ng[ti]);
            }
        }

        for (int t = 0; t < 12; t++) {
            int ti = li * 12 + t;
            if (ti >= n_tasks) break;
            uint32_t pp = pp_base + (uint32_t)t * V3_PP_SLOT_BYTES;
            uint32_t ak = (arg_a.kind == 2) ? TRIPI_NPU_RELOC_SLOT_ASID0_U32 : TRIPI_NPU_RELOC_BUF_ASID0_U32;
            uint32_t bk = (arg_b.kind == 2) ? TRIPI_NPU_RELOC_SLOT_ASID0_U32 : TRIPI_NPU_RELOC_BUF_ASID0_U32;
            uint32_t ck = (arg_c.kind == 2) ? TRIPI_NPU_RELOC_SLOT_ASID0_U32 : TRIPI_NPU_RELOC_BUF_ASID0_U32;
            uint32_t sk = (arg_sel.kind == 2) ? TRIPI_NPU_RELOC_SLOT_ASID0_U32 : TRIPI_NPU_RELOC_BUF_ASID0_U32;
            int h = t_h[ti];
            if (tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 0,  ak, arg_a.id,
                                          arg_a.addend + (int64_t)h * (int64_t)a_stride) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 4,  bk, arg_b.id,
                                          arg_b.addend + (int64_t)t_g0[ti] * (int64_t)gb) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 8,  ck, arg_c.id,
                                          arg_c.addend + (int64_t)h * (int64_t)c_stride + (int64_t)t_g0[ti] * (int64_t)gstride) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 12, TRIPI_NPU_RELOC_BUF_ASID0_U32,
                                          (uint32_t)desc_bid, 0) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 36, sk, arg_sel.id,
                                          arg_sel.addend + (int64_t)h * 4LL) != 0) {
                free(t_h); free(t_g0); free(t_ng); return -1;
            }
            if (b->use_gm_text && b->gm_bid >= 0) {
                if (tripi_v3_bundle_add_reloc(b, (uint32_t)b->pp_bid, pp + 28,
                                              TRIPI_NPU_RELOC_BUF_ASID0_U32, (uint32_t)b->gm_bid,
                                              (int64_t)V3_GEMM_C_OFF + (int64_t)t * (int64_t)V3_GEMM_C_REG) != 0) {
                    free(t_h); free(t_g0); free(t_ng); return -1;
                }
            }
        }

        if (b->n_groups > 0 && b->groups[b->n_groups - 1].dep != V3_DEP_PRE_ALL) {
            if (chain_push_barrier(b, false) != 0) {
                free(t_h); free(t_g0); free(t_ng); return -1;
            }
        }
        for (int c = 0; c < 3; c++) {
            V3TaskRec tr[4];
            for (int k = 0; k < 4; k++) {
                uint32_t base = (uint32_t)(c * 4 + k) * V3_SCRATCH_STRIDE;
                tr[k].sp_bid = b->scratch_bid;
                tr[k].sp_off = base + V3_STACK_BYTES;
                tr[k].pp_bid = b->pp_bid;
                tr[k].pp_off = pp_base + (uint32_t)(c * 4 + k) * V3_PP_SLOT_BYTES;
                tr[k].dp_off = base + V3_STACK_BYTES;
            }
            if (chain_push_group(b, img_id, V3_DEP_NONE, tr, 4) != 0) {
                free(t_h); free(t_g0); free(t_ng); return -1;
            }
        }
        uint32_t b12 = 12u * V3_SCRATCH_STRIDE;
        V3TaskRec trb = { b->scratch_bid, b12 + V3_STACK_BYTES,
                          b->pp_bid, pp_base + 12u * V3_PP_SLOT_BYTES,
                          b12 + V3_STACK_BYTES };
        if (chain_push_group(b, img_id, V3_DEP_PRE_ALL, &trb, 1) != 0) {
            free(t_h); free(t_g0); free(t_ng); return -1;
        }
    }

    free(t_h);
    free(t_g0);
    free(t_ng);
    return 0;
}

static int32_t serialize_groups_to_tcb(TriPiV3Bundle *b, const V3GroupRec *groups, uint32_t n_groups,
                                       bool enable_gm, uint32_t sync_to_gm_pages,
                                       uint32_t *out_ntasks) {
    uint32_t ntasks = 0;
    for (uint32_t g = 0; g < n_groups; g++) ntasks += (uint32_t)groups[g].n_tasks;
    if (ntasks == 0) return -1;

    uint64_t tcb_bytes = ((uint64_t)ntasks + V3_TASK_INDEX) * V3_TCB_LEN;
    uint8_t *t = (uint8_t *)calloc(1, (size_t)tcb_bytes);
    if (!t) return -1;

    /* [0] Grid/INIT TCB */
    wr_u32(t + 0, (V3_GRID_SEGMMU << 16) | 0u);
    if (enable_gm && b->gm_bid >= 0) {
        wr_u32(t + 16, 1u);
        wr_u32(t + 24, sync_to_gm_pages ? (V3_SYNC_TO_GM | sync_to_gm_pages) : 0u);
        wr_u32(t + 28, 3u << 30);
    }
    /* [1], [2] SegMMU TCBs */
    wr_u32(t + 1u * V3_TCB_LEN + 24, 0x31u);
    wr_u32(t + 1u * V3_TCB_LEN + 88, 0x31u);
    wr_u32(t + 2u * V3_TCB_LEN + 24, 0x31u);
    wr_u32(t + 2u * V3_TCB_LEN + 88, 0x31u);

    /* [3..] Task TCBs */
    uint32_t ti = 0;
    for (uint32_t g = 0; g < n_groups; g++) {
        for (int k = 0; k < groups[g].n_tasks; k++) {
            uint32_t o = (V3_TASK_INDEX + ti) * V3_TCB_LEN;
            bool last_in_grp = (k == groups[g].n_tasks - 1);
            bool last_in_job = (ti == ntasks - 1);
            uint32_t entry_dep = (k == 0 && g > 0) ? groups[g].dep : 0u;
            uint32_t flags = V3_FLAG_TASK | (last_in_grp ? V3_FLAG_GROUP_END : 0u) | entry_dep;
            wr_u32(t + o + 0,  flags);
            wr_u32(t + o + 16, last_in_job ? V3_IRQ_FINAL : V3_IRQ_INTER);
            wr_u16(t + o + 20, (uint16_t)g);
            wr_u16(t + o + 26, (uint16_t)k);
            wr_u16(t + o + 28, 1u); wr_u16(t + o + 30, 1u); wr_u16(t + o + 32, 1u);
            wr_u16(t + o + 34, (uint16_t)groups[g].n_tasks); wr_u16(t + o + 36, 1u); wr_u16(t + o + 38, 1u);
            wr_u16(t + o + 40, 1u); /* GROUP_ID_X = 1 */
            wr_u16(t + o + 46, (uint16_t)k);
            ti++;
        }
    }

    int32_t tcb_bid = tripi_v3_bundle_add_buf(b, tcb_bytes, TRIPI_V3_MM_TCB, 0, t, tcb_bytes);
    free(t);
    if (tcb_bid < 0) return -1;

    /* Grid TCB relocations */
    if (tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, 4,  TRIPI_NPU_RELOC_BUF_ASID0_U32,  (uint32_t)tcb_bid, V3_TASK_INDEX * V3_TCB_LEN) != 0 ||
        tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, 20, TRIPI_NPU_RELOC_GRID_ID_HI16,   0, 0) != 0 ||
        tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, 48, TRIPI_NPU_RELOC_GRID_ASID01_64, 0, 0) != 0) return -1;
    if (enable_gm && b->gm_bid >= 0) {
        if (tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, 32, TRIPI_NPU_RELOC_GRID_GM_PA_64,
                                      (uint32_t)b->gm_bid, 0) != 0) return -1;
    }

    /* Per-task TCB relocations */
    ti = 0;
    for (uint32_t g = 0; g < n_groups; g++) {
        for (int k = 0; k < groups[g].n_tasks; k++) {
            uint32_t o = (V3_TASK_INDEX + ti) * V3_TCB_LEN;
            const V3TaskRec *tr = &groups[g].tasks[k];
            if (ti + 1 < ntasks) {
                if (tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, o + 4, TRIPI_NPU_RELOC_BUF_ASID0_U32,
                                              (uint32_t)tcb_bid, (int64_t)(V3_TASK_INDEX + ti + 1u) * V3_TCB_LEN) != 0) return -1;
            }
            if (tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, o + 12, TRIPI_NPU_RELOC_BUF_ASID0_U32,
                                          (uint32_t)groups[g].text_bid, groups[g].text_off) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, o + 22, TRIPI_NPU_RELOC_TASK_GRID_ID16, 0, 0) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, o + 52, TRIPI_NPU_RELOC_BUF_ASID0_U32,
                                          (uint32_t)tr->sp_bid, tr->sp_off) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, o + 56, TRIPI_NPU_RELOC_BUF_ASID0_U32,
                                          (uint32_t)tr->pp_bid, tr->pp_off) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, o + 60, TRIPI_NPU_RELOC_BUF_ASID0_U32,
                                          (uint32_t)tr->sp_bid, tr->dp_off) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, o + 64, TRIPI_NPU_RELOC_BUF_ASID0_U32,
                                          (uint32_t)groups[g].cnst_bid, 0) != 0 ||
                tripi_v3_bundle_add_reloc(b, (uint32_t)tcb_bid, o + 108, TRIPI_NPU_RELOC_BUF_ASID0_U32,
                                          (uint32_t)tcb_bid, o) != 0) return -1;
            ti++;
        }
    }

    if (out_ntasks) *out_ntasks = ntasks;
    return tcb_bid;
}

int32_t tripi_v3_bundle_chain_end(TriPiV3Bundle *b) {
    if (!b || !b->in_chain || b->n_groups == 0) return -1;
    if (b->groups[b->n_groups - 1].dep != V3_DEP_PRE_ALL) {
        if (chain_push_barrier(b, false) != 0) { clear_active_chain(b); return -1; }
    }
    uint32_t ntasks = 0;
    int32_t tcb_bid = serialize_groups_to_tcb(b, b->groups, b->n_groups, b->use_gm_text, 0u, &ntasks);
    clear_active_chain(b);
    if (tcb_bid < 0) return -1;

    if (b->n_jobs == b->cap_jobs) {
        uint32_t nc = b->cap_jobs ? b->cap_jobs * 2u : 64u;
        TriPiNpuJobDesc *nj = (TriPiNpuJobDesc *)realloc(b->jobs, nc * sizeof(TriPiNpuJobDesc));
        if (!nj) return -1;
        b->jobs = nj;
        b->cap_jobs = nc;
    }
    TriPiNpuJobDesc *jd = &b->jobs[b->n_jobs];
    jd->tcb_bid = (uint32_t)tcb_bid;
    jd->tcb_off = 0;
    jd->ntasks  = ntasks;
    jd->flags   = 0;
    return (int32_t)(b->n_jobs++);
}

int tripi_v3_bundle_finalize_gm(TriPiV3Bundle *b) {
    if (!b) return -1;
    /* Flush packed parameter-block slab into b->pp_bid (works for both GM and --no-gm modes) */
    if (b->pp_bid >= 0 && b->pp_len > 0) {
        uint64_t pp_off = 0;
        if (pay_append(b, b->pp_slab, b->pp_len, &pp_off) != 0) return -1;
        b->bufs[b->pp_bid].nbytes   = b->pp_len;
        b->bufs[b->pp_bid].flags   |= TRIPI_NPU_BFLAG_HAS_INIT;
        b->bufs[b->pp_bid].init_len = b->pp_len;
        b->bufs[b->pp_bid].init_off = pp_off;
    }
    if (!b->use_gm_text || b->gm_bid < 0 || b->gm_text_top == 0) return 0;

    uint32_t pages = (b->gm_text_top + 4095u) / 4096u;
    uint64_t init_len = (uint64_t)pages * 4096ULL;
    if (init_len > V3_TEXT_GM_CAP) init_len = V3_TEXT_GM_CAP;
    uint64_t pay_off = 0;
    if (pay_append(b, b->gm_init, init_len, &pay_off) != 0) return -1;
    b->bufs[b->gm_bid].flags   |= TRIPI_NPU_BFLAG_HAS_INIT;
    b->bufs[b->gm_bid].init_len = init_len;
    b->bufs[b->gm_bid].init_off = pay_off;

    /* 1-task SYNC_TO_GM preload job using the DDR barrier image */
    uint32_t b12 = 12u * V3_SCRATCH_STRIDE;
    V3TaskRec tr = { b->scratch_bid, b12 + V3_STACK_BYTES, b->pp_bid, 0u, b12 + V3_STACK_BYTES };
    V3GroupRec gr = {
        b->imgs[b->barrier_img_ddr].text_bid,
        b->imgs[b->barrier_img_ddr].text_off,
        b->imgs[b->barrier_img_ddr].cnst_bid,
        V3_DEP_NONE,
        &tr,
        1,
    };
    uint32_t nt = 0;
    int32_t tcb_bid = serialize_groups_to_tcb(b, &gr, 1, true, pages, &nt);
    if (tcb_bid < 0) return -1;

    b->gm_text_pages   = pages;
    b->preload_tcb_bid = tcb_bid;
    b->preload_tcb_off = 0;
    b->preload_ntasks  = nt;
    return 0;
}

int32_t  tripi_v3_bundle_gm_bid(const TriPiV3Bundle *b)           { return b ? b->gm_bid : -1; }
uint32_t tripi_v3_bundle_gm_text_pages(const TriPiV3Bundle *b)    { return b ? b->gm_text_pages : 0; }
int32_t  tripi_v3_bundle_preload_tcb_bid(const TriPiV3Bundle *b)  { return b ? b->preload_tcb_bid : -1; }
uint32_t tripi_v3_bundle_preload_tcb_off(const TriPiV3Bundle *b)  { return b ? b->preload_tcb_off : 0; }
uint32_t tripi_v3_bundle_preload_ntasks(const TriPiV3Bundle *b)   { return b ? b->preload_ntasks : 0; }
uint32_t tripi_v3_bundle_n_bufs(const TriPiV3Bundle *b)           { return b ? b->n_bufs : 0; }
uint32_t tripi_v3_bundle_n_relocs(const TriPiV3Bundle *b)         { return b ? b->n_relocs : 0; }
uint32_t tripi_v3_bundle_n_jobs(const TriPiV3Bundle *b)           { return b ? b->n_jobs : 0; }
const TriPiNpuBufDesc *tripi_v3_bundle_bufs(const TriPiV3Bundle *b)   { return b ? b->bufs : NULL; }
const TriPiNpuReloc   *tripi_v3_bundle_relocs(const TriPiV3Bundle *b) { return b ? b->relocs : NULL; }
const TriPiNpuJobDesc *tripi_v3_bundle_jobs(const TriPiV3Bundle *b)   { return b ? b->jobs : NULL; }
const uint8_t         *tripi_v3_bundle_payload(const TriPiV3Bundle *b, uint64_t *out_len) {
    if (out_len) *out_len = b ? b->pay_len : 0;
    return b ? b->payload : NULL;
}
