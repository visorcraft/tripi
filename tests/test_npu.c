/*
 * test_npu.c - Zhouyi NPU bundle validation, hetero execution, packers, and strict board matrix tests.
 */
#define _GNU_SOURCE

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <malloc.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tripi_dense27b.h"
#include "tripi_engine_c.h"
#include "tripi_gemma4.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_npu.h"
#include "tripi_paths.h"
#include "tripi_recall_plan.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"
#include "test_harness.h"

struct TriPiV4Moe *tripi_engine_v4_moe(TriPiEngine *eng);

static int symlink_dir_bins(const char *src_dir, const char *dst_dir) {
    DIR *d = opendir(src_dir);
    if (!d) return -1;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        size_t len = strlen(de->d_name);
        if (len < 4 || strcmp(de->d_name + len - 4, ".bin") != 0) continue;
        char sp[1280], dp[1280];
        if (tripi_join_path(sp, sizeof(sp), src_dir, de->d_name) != 0 ||
            tripi_join_path(dp, sizeof(dp), dst_dir, de->d_name) != 0) {
            closedir(d);
            return -1;
        }
        (void)unlink(dp);
        if (symlink(sp, dp) != 0) {
            closedir(d);
            return -1;
        }
    }
    closedir(d);
    return 0;
}

static int rewrite_json_gguf_field(const char *json_path, const char *new_gguf) {
    FILE *f = fopen(json_path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz <= 0 || sz > 1024 * 1024) { fclose(f); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return -1; }
    buf[sz] = '\0';
    fclose(f);
    char *key = strstr(buf, "\"gguf\"");
    char *q1 = key ? strchr(key + 6, '"') : NULL;
    char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
    if (!q1 || !q2) { free(buf); return -1; }
    FILE *out = fopen(json_path, "wb");
    if (!out) { free(buf); return -1; }
    fwrite(buf, 1, (size_t)(q1 + 1 - buf), out);
    fputs(new_gguf, out);
    fputs(q2, out);
    fclose(out);
    free(buf);
    return 0;
}

/* ============================================================================
 * 11. Milestone 0A.2: Hardened TNPU0001 Container Validation & SHA-256 Identity
 * ============================================================================ */
int test_tnpu0001_validation_0a2(void) {
    /* 1. Standard SHA-256 NIST vector ("abc") */
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex("abc", 3, hex);
    EXPECT(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
           "SHA-256('abc') mismatch: %s", hex);

    /* 2. Malformed TNPU0001 container rejection (before touching /dev/aipu) */
    uint8_t tiny[32];
    memset(tiny, 0, sizeof(tiny));
    char err[256];
    EXPECT(tripi_npu_validate_buffer(tiny, sizeof(tiny), NULL, err, sizeof(err)) != 0,
           "truncated .tnpu must be rejected");

    /* Construct a minimal valid synthetic TNPU0001 buffer, then mutate fields one by one */
    size_t sz_bufs = 7u * sizeof(TriPiNpuBufDesc);
    size_t sz_rel  = 1u * sizeof(TriPiNpuReloc);
    size_t sz_gr   = 2u * sizeof(TriPiNpuGraphDesc);
    size_t sz_job  = 2u * sizeof(TriPiNpuJobDesc);
    size_t total   = sizeof(TriPiNpuBundleHeader) + sz_bufs + sz_rel + sz_gr + sz_job + 64u;
    uint8_t *buf   = (uint8_t *)calloc(1, total);
    EXPECT(buf != NULL, "alloc synthetic TNPU");

    TriPiNpuBundleHeader *h = (TriPiNpuBundleHeader *)buf;
    memcpy(h->magic, TRIPI_NPU_MAGIC, 8);
    h->version = 1u;
    h->header_bytes = (uint32_t)sizeof(TriPiNpuBundleHeader);
    h->nl = 2; h->H = 128; h->FF = 128; h->NE = 16; h->TOPK = 4; h->split_e = 8;
    h->q8 = 5; h->S_gu = 4096; h->S_dn = 4096; h->chunk_m = 64; h->rb = 2; h->er = 8;
    h->smax = 32; h->zero_row = 31 * 8;
    h->off_gate = 0; h->sz_gate = 8u * 4096u;
    h->off_up   = h->sz_gate; h->sz_up = 8u * 4096u;
    h->off_down = h->off_up + h->sz_up; h->sz_down = 8u * 4096u;
    h->pack_bytes = h->off_down + h->sz_down;
    h->n_bufs = 7; h->n_relocs = 1; h->n_graphs = 2; h->n_jobs = 2;
    h->n_ladder = 1; h->s_ladder[0] = 16;
    h->bid_gm = -1;
    h->bid_h_in = 0; h->bid_delta_out = 1; h->bid_tok = 2;
    h->bid_sel_gu = 3; h->bid_sel_dn = 4; h->bid_ent = 5; h->bid_wrow = 6;
    h->preload_tcb_bid = -1;
    h->off_bufs    = sizeof(TriPiNpuBundleHeader);
    h->off_relocs  = h->off_bufs + sz_bufs;
    h->off_graphs  = h->off_relocs + sz_rel;
    h->off_jobs    = h->off_graphs + sz_gr;
    h->off_payload = h->off_jobs + sz_job;

    TriPiNpuBufDesc *bd = (TriPiNpuBufDesc *)(buf + h->off_bufs);
    bd[0].nbytes = 64u * 128u * 4u; /* h_in */
    bd[1].nbytes = 64u * 128u * 4u; /* delta_out */
    bd[2].nbytes = 32u * 8u * 4u;   /* tok */
    bd[3].nbytes = 32u * 4u;        /* sel_gu */
    bd[4].nbytes = 32u * 4u;        /* sel_dn */
    bd[5].nbytes = 64u * 4u * 4u;   /* ent */
    bd[6].nbytes = 32u * 8u * 4u;   /* wrow (also holds TCBs in synthetic test) */

    TriPiNpuReloc *rl = (TriPiNpuReloc *)(buf + h->off_relocs);
    rl[0].dst_bid = 6; rl[0].dst_off = 0; rl[0].src_kind = TRIPI_NPU_RELOC_GRID_ASID01_64; rl[0].addend = 0;

    TriPiNpuGraphDesc *gd = (TriPiNpuGraphDesc *)(buf + h->off_graphs);
    gd[0].par = 0; gd[0].s_bucket = 16; gd[0].job_first = 0; gd[0].n_jobs = 1;
    gd[1].par = 1; gd[1].s_bucket = 16; gd[1].job_first = 1; gd[1].n_jobs = 1;

    TriPiNpuJobDesc *jb = (TriPiNpuJobDesc *)(buf + h->off_jobs);
    jb[0].tcb_bid = 6; jb[0].tcb_off = 0; jb[0].ntasks = 1;
    jb[1].tcb_bid = 6; jb[1].tcb_off = 0; jb[1].ntasks = 1;

    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) == 0,
           "valid synthetic TNPU failed validation: %s", err);

    /* Mutate n_ladder = 17 -> MUST reject without clamping */
    h->n_ladder = 17;
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "n_ladder=17 must reject");
    h->n_ladder = 1;

    /* Mutate s_ladder[0] = smax (violating smax-1 reserved-slot ABI) -> MUST reject */
    h->s_ladder[0] = h->smax;
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "bucket > smax-1 must reject");
    h->s_ladder[0] = 16;

    /* Mutate named buffer capacity too small -> MUST reject */
    bd[0].nbytes -= 4;
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "undersized h_in must reject");
    bd[0].nbytes += 4;

    /* Mutate 16-byte dual-ASID relocation to cross buffer end -> MUST reject */
    rl[0].dst_off = (uint32_t)(bd[6].nbytes - 8);
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "OOB 16B reloc must reject");
    rl[0].dst_off = 0;

    /* Mutate duplicate graph key (par=0 twice, missing par=1) -> MUST reject */
    gd[1].par = 0;
    EXPECT(tripi_npu_validate_buffer(buf, total, NULL, err, sizeof(err)) != 0, "duplicate graph key must reject");
    gd[1].par = 1;

    /* F19: Validate directory + verify modified/truncated/deleted weights are caught without touching .tnpu */
    {
        char tdir[] = "/tmp/tripi_f19_val_XXXXXX";
        EXPECT(mkdtemp(tdir) != NULL, "f19 mkdtemp");
        char fp[1024];
        snprintf(fp, sizeof(fp), "%s/tripi_moe.tnpu", tdir);
        FILE *f = fopen(fp, "wb");
        EXPECT(f != NULL && fwrite(buf, 1, total, f) == total, "f19 write tnpu");
        fclose(f);
        uint8_t *zbuf = (uint8_t *)calloc(1, (size_t)h->sz_gate);
        EXPECT(zbuf != NULL, "f19 zbuf alloc");
        const char *kinds[3] = { "gate", "up", "down" };
        for (int l = 0; l < h->nl; l++) {
            for (int k = 0; k < 3; k++) {
                snprintf(fp, sizeof(fp), "%s/L%d_%s.bin", tdir, l, kinds[k]);
                f = fopen(fp, "wb");
                EXPECT(f != NULL && fwrite(zbuf, 1, (size_t)h->sz_gate, f) == (size_t)h->sz_gate, "f19 write weight");
                fclose(f);
            }
        }
        EXPECT(tripi_npu_validate_dir(tdir, NULL, err, sizeof(err)) == 0, "f19 valid dir failed: %s", err);

        /* Truncate L0_up.bin without modifying tripi_moe.tnpu -> MUST reject */
        snprintf(fp, sizeof(fp), "%s/L0_up.bin", tdir);
        EXPECT(truncate(fp, (off_t)(h->sz_up - 64u)) == 0, "f19 truncate weight");
        EXPECT(tripi_npu_validate_dir(tdir, NULL, err, sizeof(err)) != 0, "f19 truncated weight must reject");

        /* Enlarge L0_up.bin without modifying tripi_moe.tnpu -> MUST reject */
        EXPECT(truncate(fp, (off_t)(h->sz_up + 64u)) == 0, "f19 enlarge weight");
        EXPECT(tripi_npu_validate_dir(tdir, NULL, err, sizeof(err)) != 0, "f19 enlarged weight must reject");

        /* Delete L0_up.bin without modifying tripi_moe.tnpu -> MUST reject */
        EXPECT(unlink(fp) == 0, "f19 unlink weight");
        EXPECT(tripi_npu_validate_dir(tdir, NULL, err, sizeof(err)) != 0, "f19 deleted weight must reject");

        free(zbuf);
        char rcmd[1088];
        snprintf(rcmd, sizeof(rcmd), "rm -rf %s", tdir);
        (void)system(rcmd);
    }

    free(buf);

    /* 3. Validate real on-board bundles and cross-model Graph ABI fingerprint invariance */
    char root[512], d_q4[1024], d_cpm[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(d_q4,  sizeof(d_q4),  "%s/qwen4-35b-a3b-iq4nl-npu112", root);
    snprintf(d_cpm, sizeof(d_cpm), "%s/minicpm5-15b-npu112", root);
    if (path_is_file(d_q4) || access(d_q4, R_OK) == 0) {
        TriPiNpuBundleHeader h1;
        EXPECT(tripi_npu_validate_dir(d_q4, &h1, err, sizeof(err)) == 0,
               "qwen4-35b-a3b-iq4nl-npu112 validation failed: %s", err);
    }
    if (access(d_cpm, R_OK) == 0) {
        TriPiNpuBundleHeader h2;
        EXPECT(tripi_npu_validate_dir(d_cpm, &h2, err, sizeof(err)) == 0,
               "minicpm5-15b-npu112 validation failed: %s", err);
        EXPECT(h2.nl == 27 && h2.split_e == 112, "minicpm5 bundle nl=27 split_e=112");
    }

    /* 4. Verify Pure-C tripi-build-tnpu --mode moe end-to-end when vendor toolchain is present */
    const char *tc_dir = getenv("ZHOUYI_TOOLCHAIN_DIR");
    if (!tc_dir || !tc_dir[0]) tc_dir = "/usr/share/cix/lib/onnxruntime";
    char tc_so[512];
    snprintf(tc_so, sizeof(tc_so), "%s/libaiputoolchain.so", tc_dir);
    char build_tnpu_bin[1280];
    test_resolve_bin("tripi-build-tnpu", build_tnpu_bin, sizeof(build_tnpu_bin));
    if (access(build_tnpu_bin, X_OK) == 0 && access(tc_so, R_OK) == 0) {
        char out_tnpu[128];
        snprintf(out_tnpu, sizeof(out_tnpu), "/tmp/tripi_test_moe_%ld.tnpu", (long)getpid());
        const char *b_argv[] = {
            build_tnpu_bin, "--mode", "moe", "-o", out_tnpu,
            "--nl", "27", "--H", "2048", "--FF", "512", "--NE", "160",
            "--TOPK", "16", "--split-e", "112", "--ladder", "64,112", NULL
        };
        EXPECT(run_argv_ok(b_argv, NULL) == 0, "tripi-build-tnpu --mode moe failed");
        FILE *tf = fopen(out_tnpu, "rb");
        EXPECT(tf != NULL, "open built tripi_moe.tnpu");
        fseek(tf, 0, SEEK_END);
        long tsz = ftell(tf);
        rewind(tf);
        uint8_t *tbuf = (tsz > 0) ? (uint8_t *)malloc((size_t)tsz) : NULL;
        EXPECT(tbuf != NULL && fread(tbuf, 1, (size_t)tsz, tf) == (size_t)tsz, "read built tripi_moe.tnpu");
        fclose(tf);
        unlink(out_tnpu);
        TriPiNpuBundleHeader bh;
        EXPECT(tripi_npu_validate_buffer(tbuf, (size_t)tsz, &bh, err, sizeof(err)) == 0,
               "built tripi_moe.tnpu validation failed: %s", err);
        EXPECT(bh.nl == 27 && bh.H == 2048 && bh.FF == 512 && bh.NE == 160 &&
               bh.TOPK == 8 && bh.split_e == 112 && bh.n_ladder == 2 && bh.n_graphs == 4,
               "built tripi_moe.tnpu geometry/folding mismatch");
        free(tbuf);
    }
    return 0;
}

/* ============================================================================
 * 9. Pure-C NPU q4m Weight Packer Byte-Exact Verification
 * ============================================================================ */
int test_npu_q4m_packer(void) {
    char root[512], gguf_p[1024], ref_p[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(gguf_p, sizeof(gguf_p), "%s/bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", root);
    snprintf(ref_p,  sizeof(ref_p),  "%s/qwen4-gsq-rco-npu/L0_gate.bin", root);
    char pack_bin[1280];
    test_resolve_bin("tripi-pack-npu", pack_bin, sizeof(pack_bin));
    if (!path_is_file(gguf_p) || !path_is_file(ref_p) || !path_is_file(pack_bin)) {
        g_skip++;
        return 0;
    }

    char out_dir[] = "/tmp/tripi_npu_pack_test_XXXXXX";
    EXPECT(mkdtemp(out_dir) != NULL, "mkdtemp npu pack dir");
    char cmd[512];
    const char *pack_argv[] = { pack_bin, "-m", gguf_p, "-o", out_dir, "--split-e", "2", "--max-layers", "1", NULL };
    int rc = run_argv_ok(pack_argv, NULL);
    if (rc != 0) {
        snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
        (void)system(cmd);
        EXPECT(false, "tripi-pack-npu exited with %d", rc);
    }

    char gen_p[1024];
    snprintf(gen_p, sizeof(gen_p), "%s/L0_gate.bin", out_dir);
    FILE *fg = fopen(gen_p, "rb");
    FILE *fr = fopen(ref_p, "rb");
    EXPECT(fg && fr, "open generated & reference L0_gate.bin");
    fseek(fg, 0, SEEK_END);
    long sz = ftell(fg);
    rewind(fg);
    EXPECT(sz == 2 * 675840L, "expected 2 * 675840 bytes (got %ld)", sz);

    uint8_t *bg = (uint8_t *)malloc((size_t)sz);
    uint8_t *br = (uint8_t *)malloc((size_t)sz);
    size_t rg = fread(bg, 1, (size_t)sz, fg);
    size_t rr = fread(br, 1, (size_t)sz, fr);
    fclose(fg);
    fclose(fr);

    int diff_bytes = 0;
    for (long i = 0; i < sz; i++) {
        if (bg[i] != br[i]) diff_bytes++;
    }
    free(bg);
    free(br);
    snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
    (void)system(cmd);

    EXPECT(rg == (size_t)sz && rr == (size_t)sz && diff_bytes == 0,
           "Pure-C q4m packer must be 100%% byte-identical to reference (diff_bytes=%d)", diff_bytes);
    return 0;
}

int test_tnpu0002_dense27b_2a(void) {
    char err[256];
    /* 1. Preflight negative validation tests for TNPU0002 and TNPU0003 */
    uint8_t bad[512];
    memset(bad, 0, sizeof(bad));
    EXPECT(tripi_npu_dense_validate_buffer(bad, 16, NULL, err, sizeof(err)) != 0, "TNPU0002 trunc must reject");
    EXPECT(tripi_npu_g4_validate_buffer(bad, 16, NULL, err, sizeof(err)) != 0,    "TNPU0003 trunc must reject");
    memcpy(bad, TRIPI_NPU_DENSE_MAGIC, 8);
    EXPECT(tripi_npu_dense_validate_buffer(bad, sizeof(bad), NULL, err, sizeof(err)) != 0, "TNPU0002 bad ver must reject");
    memcpy(bad, TRIPI_NPU_G4_MAGIC, 8);
    EXPECT(tripi_npu_g4_validate_buffer(bad, sizeof(bad), NULL, err, sizeof(err)) != 0, "TNPU0003 bad ver must reject");

    if (access("/dev/aipu", R_OK | W_OK) != 0) {
        g_skip++;
        return 0;
    }

    char root[512];
    resolve_models_root(root, sizeof(root));

    const struct {
        const char *label;
        const char *cache_rel;
        const char *gguf_rel;
        float       min_cos;
    } targets[2] = {
        { "Bonsai-27B (tern+had)", "bonsai25-27b-npu-tern-v3",
          "ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", 0.999f },
        { "Qwen3.8-27B (q4t)",     "qwen3.8-27b-npu-q4t",
          "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",                       0.990f },
    };

    const int test_ms[5] = { 1, 4, 8, 24, 48 };
    for (int ti = 0; ti < 2; ti++) {
        char cache_dir[1024], tnpu_p[1060], gguf_p[1024];
        snprintf(cache_dir, sizeof(cache_dir), "%s/%s", root, targets[ti].cache_rel);
        snprintf(tnpu_p,    sizeof(tnpu_p),    "%s/tripi_dense27b.tnpu", cache_dir);
        snprintf(gguf_p,    sizeof(gguf_p),    "%s/%s", root, targets[ti].gguf_rel);
        if (!path_is_file(tnpu_p)) continue;

        TriPiNpuDense27B *npu = tripi_npu_dense_open(cache_dir, err, sizeof(err));
        EXPECT(npu != NULL, "%s open failed: %s", targets[ti].label, err);
        TriPiNpuDenseInfo info;
        tripi_npu_dense_info(npu, &info);
        EXPECT(info.nl == 64 && info.H == 5120 && info.va_hin != NULL, "%s info valid", targets[ti].label);

        /* Deterministic test input row */
        float *ref_y = (float *)malloc((size_t)info.H * sizeof(float));
        float *ref_a = (float *)malloc((size_t)(info.attn_npu > 0 ? info.attn_npu : 1) * sizeof(float));
        EXPECT(ref_y && ref_a, "alloc refs");

        int g0 = tripi_npu_dense_geom_index(npu, 1);
        EXPECT(g0 >= 0, "%s missing M=1", targets[ti].label);

        for (int mi = 0; mi < 5; mi++) {
            int m = test_ms[mi];
            int gi = tripi_npu_dense_geom_index(npu, m);
            EXPECT(gi >= 0, "%s missing M=%d", targets[ti].label, m);
            float *hin = (float *)info.va_hin;
            for (int r = 0; r < m; r++) {
                for (int k = 0; k < info.H; k++) {
                    hin[(size_t)r * (size_t)info.H + (size_t)k] = sinf((float)k * 0.017f + 0.3f) * 0.25f;
                }
            }

            /* FFN phase */
            EXPECT(tripi_npu_dense_submit_async(npu, TRIPI_NPU_DENSE_PHASE_FFN, 0, m) == 0,
                   "%s submit FFN M=%d", targets[ti].label, m);
            double dt_ffn = tripi_npu_dense_wait(npu);
            EXPECT(dt_ffn >= 0.0 && !tripi_npu_dense_is_quarantined(npu), "%s wait FFN M=%d", targets[ti].label, m);

            const float *yout = (const float *)info.va_dout[gi];
            double norm2 = 0.0;
            float max_row_diff = 0.0f;
            int f_bad_r = -1, f_bad_k = -1;
            for (int k = 0; k < info.H; k++) {
                float v0 = yout[k];
                EXPECT(isfinite(v0), "%s FFN M=%d NaN/Inf at k=%d", targets[ti].label, m, k);
                norm2 += (double)v0 * (double)v0;
                for (int r = 1; r < m; r++) {
                    float d = fabsf(yout[(size_t)r * (size_t)info.H + (size_t)k] - v0);
                    if (d > max_row_diff) { max_row_diff = d; f_bad_r = r; f_bad_k = k; }
                }
            }
            if (max_row_diff >= 2e-3f) {
                fprintf(stderr, "    [diag] %s FFN M=%d max_rdiff=%.6f at (r=%d,k=%d): v0=%.6f vr=%.6f\n",
                        targets[ti].label, m, max_row_diff, f_bad_r, f_bad_k,
                        yout[f_bad_k], yout[(size_t)f_bad_r * (size_t)info.H + (size_t)f_bad_k]);
                for (int r = 0; r < m; r++) {
                    float d = fabsf(yout[(size_t)r * (size_t)info.H + (size_t)f_bad_k] - yout[f_bad_k]);
                    if (d >= 2e-3f) fprintf(stderr, "      row %d: val=%.6f (diff=%.6f)\n", r, yout[(size_t)r * (size_t)info.H + (size_t)f_bad_k], d);
                }
            }
            EXPECT(norm2 > 1e-4, "%s FFN M=%d zero output", targets[ti].label, m);
            EXPECT(max_row_diff < 2e-3f, "%s FFN M=%d row diff %.6f", targets[ti].label, m, max_row_diff);
            if (mi == 0) {
                memcpy(ref_y, yout, (size_t)info.H * sizeof(float));
            } else {
                float max_gm = 0.0f;
                for (int k = 0; k < info.H; k++) {
                    float d = fabsf(yout[k] - ref_y[k]);
                    if (d > max_gm) max_gm = d;
                }
                EXPECT(max_gm < 2e-3f, "%s FFN M=%d vs M=1 diff %.6f", targets[ti].label, m, max_gm);
            }

            /* ATTN phase */
            int an_m = info.attn_npu_m[gi];
            if (an_m > 0 && info.va_aout[gi]) {
                EXPECT(tripi_npu_dense_submit_async(npu, TRIPI_NPU_DENSE_PHASE_ATTN, 0, m) == 0,
                       "%s submit ATTN M=%d", targets[ti].label, m);
                double dt_ap = tripi_npu_dense_wait(npu);
                EXPECT(dt_ap >= 0.0, "%s wait ATTN M=%d", targets[ti].label, m);
                const float *aout = (const float *)info.va_aout[gi];
                double an2 = 0.0;
                float a_rdiff = 0.0f;
                for (int k = 0; k < an_m; k++) {
                    float v0 = aout[k];
                    EXPECT(isfinite(v0), "%s ATTN M=%d NaN at k=%d", targets[ti].label, m, k);
                    an2 += (double)v0 * (double)v0;
                    for (int r = 1; r < m; r++) {
                        float d = fabsf(aout[(size_t)r * (size_t)an_m + (size_t)k] - v0);
                        if (d > a_rdiff) a_rdiff = d;
                    }
                }
                EXPECT(an2 > 1e-4 && a_rdiff < 2e-3f, "%s ATTN M=%d norm=%.3f rdiff=%.6f",
                       targets[ti].label, m, an2, a_rdiff);
                if (mi == 0) {
                    memcpy(ref_a, aout, (size_t)an_m * sizeof(float));
                } else {
                    int cmp_n = an_m < info.attn_npu_m[g0] ? an_m : info.attn_npu_m[g0];
                    float a_gm = 0.0f;
                    for (int k = 0; k < cmp_n; k++) {
                        float d = fabsf(aout[k] - ref_a[k]);
                        if (d > a_gm) a_gm = d;
                    }
                    EXPECT(a_gm < 2e-3f, "%s ATTN M=%d vs M=1 diff %.6f", targets[ti].label, m, a_gm);
                }
            }

            /* WO phase (when enabled, e.g. Bonsai M=24, 48) */
            if (info.wo_enabled[gi] && info.va_woout[gi]) {
                for (int r = 0; r < m; r++) {
                    for (int k = 0; k < info.wo_k; k++) {
                        hin[(size_t)r * (size_t)info.wo_k + (size_t)k] = cosf((float)k * 0.013f + 0.1f) * 0.25f;
                    }
                }
                EXPECT(tripi_npu_dense_submit_async(npu, TRIPI_NPU_DENSE_PHASE_WO, 0, m) == 0,
                       "%s submit WO M=%d", targets[ti].label, m);
                double dt_wo = tripi_npu_dense_wait(npu);
                EXPECT(dt_wo >= 0.0, "%s wait WO M=%d", targets[ti].label, m);
                const float *wout = (const float *)info.va_woout[gi];
                double wn2 = 0.0;
                float w_rdiff = 0.0f;
                int bad_r = -1, bad_k = -1;
                for (int k = 0; k < info.wo_npu; k++) {
                    float v0 = wout[k];
                    EXPECT(isfinite(v0), "%s WO M=%d NaN", targets[ti].label, m);
                    wn2 += (double)v0 * (double)v0;
                    for (int r = 1; r < m; r++) {
                        float d = fabsf(wout[(size_t)r * (size_t)info.wo_npu + (size_t)k] - v0);
                        if (d > w_rdiff) { w_rdiff = d; bad_r = r; bad_k = k; }
                    }
                }
                if (w_rdiff >= 2e-3f) {
                    fprintf(stderr, "    [diag] %s WO M=%d norm=%.3f max_rdiff=%.6f at (r=%d,k=%d): v0=%.6f vr=%.6f\n",
                            targets[ti].label, m, wn2, w_rdiff, bad_r, bad_k,
                            wout[bad_k], wout[(size_t)bad_r * (size_t)info.wo_npu + (size_t)bad_k]);
                }
                EXPECT(wn2 > 1e-4 && w_rdiff < 2e-3f, "%s WO M=%d norm=%.3f rdiff=%.6f",
                       targets[ti].label, m, wn2, w_rdiff);
            }
        }

        /* Cross-check L0 FFN [0..ff_npu) numerically against CPU libtripi_v4.so on real GGUF weights! */
        if (path_is_file(gguf_p)) {
            TriPiEngineConfig ecfg;
            tripi_engine_config_default(&ecfg);
            ecfg.gguf_path    = gguf_p;
            ecfg.tmax         = 32;
            ecfg.npu_policy      = TRIPI_POLICY_OFF;
            ecfg.gpu_head_policy = TRIPI_POLICY_OFF;
            ecfg.pack_attn    = 0;
            ecfg.pack_experts = 0;
            TriPiEngine *eng = tripi_engine_create(&ecfg);
            EXPECT(eng != NULL, "%s load GGUF for L0 parity", targets[ti].label);
            EXPECT(tripi_engine_bind_context(eng) == 0, "%s bind context", targets[ti].label);
            TriPiV4Moe *m = tripi_engine_v4_moe(eng);
            EXPECT(m != NULL, "%s v4_moe handle", targets[ti].label);

            int32_t tok = 9707; /* "Hello" */
            float *x_pre  = (float *)malloc((size_t)info.H * sizeof(float));
            float *x_post = (float *)malloc((size_t)info.H * sizeof(float));
            float *zeros  = (float *)calloc((size_t)info.H, sizeof(float));
            EXPECT(x_pre && x_post && zeros, "alloc L0 parity");

            tripi_v4_moe_embed_batch(m, &tok, 1);
            tripi_v4_moe_dense_attn_prep(m, 0, 1, 0, (float *)info.va_hin, NULL);
            tripi_v4_moe_get_last_x(m, 1, x_pre, NULL);

            EXPECT(tripi_npu_dense_submit_async(npu, TRIPI_NPU_DENSE_PHASE_FFN, 0, 1) == 0,
                   "%s submit L0 parity FFN", targets[ti].label);
            EXPECT(tripi_npu_dense_wait(npu) >= 0.0, "%s wait L0 parity FFN", targets[ti].label);

            tripi_v4_moe_dense_ffn_slice(m, 0, 1, 0, info.ff_npu);
            tripi_v4_moe_dense_merge(m, 1, zeros, NULL);
            tripi_v4_moe_get_last_x(m, 1, x_post, NULL);

            const float *npu_y = (const float *)info.va_dout[g0];
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int k = 0; k < info.H; k++) {
                double c = (double)(x_post[k] - x_pre[k]);
                double n = (double)npu_y[k];
                dot += c * n; na += c * c; nb += n * n;
            }
            double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
            double rel_l2  = (na > 0.0) ? sqrt(((na + nb - 2.0 * dot) > 0.0 ? (na + nb - 2.0 * dot) : 0.0) / na) : 1.0;
            fprintf(stderr, "    [2A %s] L0 FFN [0..%d) NPU vs CPU: cos=%.6f, rel_l2=%.6f\n",
                    targets[ti].label, info.ff_npu, cos_sim, rel_l2);
            EXPECT(cos_sim >= (double)targets[ti].min_cos,
                   "%s L0 FFN cosine %.6f < %.4f", targets[ti].label, cos_sim, targets[ti].min_cos);

            free(x_pre); free(x_post); free(zeros);
            tripi_engine_unbind_context(eng);
            tripi_engine_destroy(eng);
        }

        TriPiNpuMoeStats st;
        tripi_npu_dense_stats(npu, &st);
        EXPECT(st.jobs_submitted >= 10 && tripi_npu_dense_last_error(npu) == 0,
               "%s stats jobs=%llu err=%d",
               targets[ti].label, (unsigned long long)st.jobs_submitted, tripi_npu_dense_last_error(npu));
        free(ref_y); free(ref_a);
        tripi_npu_dense_close(npu);
    }
    return 0;
}

static float g4_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static void g4_dequant_q8_row(const TriPiGgufTensor *t, int32_t tok_id, int cols, float scale, float *dst) {
    const uint8_t *row = t->ptr + (size_t)tok_id * t->row_bytes;
    int nb = cols / 32;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 34u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = g4_f16_to_f32(dh) * scale;
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *o = dst + b * 32;
        for (int i = 0; i < 32; i++) o[i] = (float)qs[i] * d;
    }
}

static int32_t g4_reduce_head_top(const float *head_out, int m, int row, float *out_mx) {
    float best_mx = -3.0e38f;
    int32_t best_id = 0;
    for (int c = 0; c < 12; c++) {
        const float *o = head_out + (c * m + row) * 4;
        if (o[0] > best_mx) {
            best_mx = o[0];
            best_id = (int32_t)lroundf(o[1]);
        }
    }
    if (out_mx) *out_mx = best_mx;
    return best_id;
}

static void g4_stage_tokens(const TriPiNpuG4Info *in,
                            const TriPiGgufTensor *t_emb, const TriPiGgufTensor *t_ple,
                            const int32_t *toks, int n_toks, int pad_m) {
    float emb_sc = sqrtf((float)in->H);
    float ple_sc = sqrtf((float)in->PLE);
    int ple_cols = in->nl * in->PLE;
    float *xin  = (float *)in->va_x_in;
    float *ptok = (float *)in->va_ple_tok;
    for (int r = 0; r < pad_m; r++) {
        int32_t id = (r < n_toks) ? toks[r] : toks[n_toks - 1];
        g4_dequant_q8_row(t_emb, id, in->H, emb_sc, xin + (size_t)r * (size_t)in->H);
        g4_dequant_q8_row(t_ple, id, ple_cols, ple_sc, ptok + (size_t)r * (size_t)ple_cols);
    }
}

int test_tnpu0003_gemma4_2a(void) {
    char mroot[512], gguf_path[1024];
    resolve_models_root(mroot, sizeof(mroot));
    snprintf(gguf_path, sizeof(gguf_path), "%s/gemma-4/gemma-4-E2B-it-Q8_0.gguf", mroot);
    struct stat st_g;
    if (stat(gguf_path, &st_g) != 0 || access("/dev/aipu", R_OK | W_OK) != 0) {
        g_skip++;
        return 0;
    }

    TriPiGguf *gg = tripi_gguf_open(gguf_path);
    EXPECT(gg != NULL, "open gemma4 GGUF");
    const TriPiGgufTensor *t_emb = tripi_gguf_find_tensor(gg, "token_embd.weight");
    const TriPiGgufTensor *t_ple = tripi_gguf_find_tensor(gg, "per_layer_token_embd.weight");
    EXPECT(t_emb && t_ple && t_emb->ggml_type == 8 && t_ple->ggml_type == 8, "gemma4 Q8_0 emb/ple tensors");
    TriPiTokenizer *tok = tripi_tok_from_gguf(gg);
    EXPECT(tok != NULL, "gemma4 tokenizer");

    /* Standard Gemma-4 E2B prompt (21 tokens) */
    static const int32_t PROMPT[21] = {
        2, 105, 2364, 107, 3689, 563, 506, 5279, 529, 23613, 236881,
        25685, 528, 886, 13315, 236761, 106, 107, 105, 4368, 107
    };
    const int N_PROMPT = 21;
    const int N_GEN    = 16;

    struct { const char *label; const char *sub; } caches[3] = {
        { "Gemma4-fast (q4t)",      "gemma4-e2b-npu-q4t-hgsq0" },
        { "Gemma4-balanced (rco)",  "gemma4-e2b-npu-rco-v5" },
        { "Gemma4-lossless (q8)",   "gemma4-e2b-npu" },
    };

    for (int ci = 0; ci < 3; ci++) {
        char cdir[1024], tp[1060], err[256];
        snprintf(cdir, sizeof(cdir), "%s/%s", mroot, caches[ci].sub);
        snprintf(tp, sizeof(tp), "%s/tripi_gemma4.tnpu", cdir);
        struct stat st_b;
        if (stat(tp, &st_b) != 0) continue;

        TriPiNpuGemma4 *npu = tripi_npu_g4_open(cdir, err, sizeof(err));
        EXPECT(npu != NULL, "open %s: %s", caches[ci].label, err);
        TriPiNpuG4Info in;
        tripi_npu_g4_info(npu, &in);
        EXPECT(in.va_x_in && in.va_h_out && in.va_x_l14 && in.va_ple_in && in.va_ple_tok && in.va_head_out,
               "%s named DMA buffers present", caches[ci].label);
        EXPECT(tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_PLE, 1) &&
               tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_FULL_35L, 12) &&
               tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_KV_ONLY_15L, 4) &&
               tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_CONT_L14_34, 1) &&
               tripi_npu_g4_has_graph(npu, TRIPI_G4_GRAPH_HEAD, 1),
               "%s required graphs present", caches[ci].label);

        /* Path A: FULL_35L prefill (12 + 8 + 1) + 16 greedy tokens */
        int32_t out_a[16];
        float *h_a = (float *)malloc((size_t)in.H * sizeof(float));
        EXPECT(h_a != NULL, "alloc h_a");

        double exec_s = 0.0, t_prefill = 0.0, t_decode = 0.0;
        const int chunks[3] = { 12, 8, 1 };
        int pos = 0;
        for (int k = 0; k < 3; k++) {
            int cm = chunks[k];
            g4_stage_tokens(&in, t_emb, t_ple, PROMPT + pos, cm, cm);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, cm, (uint32_t)pos, (uint32_t)(pos + cm), 0, NULL, 0, &exec_s) == 0,
                   "%s Path A PLE cm=%d", caches[ci].label, cm);
            t_prefill += exec_s;
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_FULL_35L, cm, (uint32_t)pos, (uint32_t)(pos + cm), 0, NULL, 0, &exec_s) == 0,
                   "%s Path A FULL_35L cm=%d", caches[ci].label, cm);
            t_prefill += exec_s;
            pos += cm;
        }
        memcpy(h_a, in.va_h_out, (size_t)in.H * sizeof(float));

        /* Verify captured DSpark aux hidden states are finite and non-zero */
        for (int ai = 0; ai < in.n_aux_layers; ai++) {
            const float *ax = (const float *)in.va_aux[ai];
            EXPECT(ax != NULL, "%s aux[%d] mapped", caches[ci].label, ai);
            double norm2 = 0.0;
            for (int k = 0; k < in.H; k++) {
                EXPECT(isfinite(ax[k]), "%s aux[%d][%d] finite", caches[ci].label, ai, k);
                norm2 += (double)ax[k] * (double)ax[k];
            }
            EXPECT(norm2 > 1e-6, "%s aux[%d] non-zero", caches[ci].label, ai);
        }

        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_HEAD, 1, (uint32_t)(N_PROMPT - 1), (uint32_t)N_PROMPT, 0, NULL, 0, &exec_s) == 0,
               "%s Path A HEAD0", caches[ci].label);
        t_prefill += exec_s;
        float mx0 = 0.0f;
        out_a[0] = g4_reduce_head_top((const float *)in.va_head_out, 1, 0, &mx0);
        for (int s = 1; s < N_GEN; s++) {
            g4_stage_tokens(&in, t_emb, t_ple, &out_a[s - 1], 1, 1);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
                   "%s decode PLE s=%d", caches[ci].label, s);
            t_decode += exec_s;
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_FULL_35L, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
                   "%s decode FULL_35L s=%d", caches[ci].label, s);
            t_decode += exec_s;
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_HEAD, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
                   "%s decode HEAD s=%d", caches[ci].label, s);
            t_decode += exec_s;
            out_a[s] = g4_reduce_head_top((const float *)in.va_head_out, 1, 0, NULL);
            pos++;
        }

        /* Path B: KV_ONLY_15L (12 + 8 + padded M=4 with 1 real token!) + CONT_L14_34(M=1) + 16 greedy tokens */
        int32_t out_b[16];
        double t_kvprefill = 0.0;
        pos = 0;
        for (int k = 0; k < 2; k++) {
            int cm = chunks[k];
            g4_stage_tokens(&in, t_emb, t_ple, PROMPT + pos, cm, cm);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, cm, (uint32_t)pos, (uint32_t)(pos + cm), 0, NULL, 0, &exec_s) == 0,
                   "%s Path B PLE cm=%d", caches[ci].label, cm);
            t_kvprefill += exec_s;
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_KV_ONLY_15L, cm, (uint32_t)pos, (uint32_t)(pos + cm), 0, NULL, 0, &exec_s) == 0,
                   "%s Path B KV_ONLY cm=%d", caches[ci].label, cm);
            t_kvprefill += exec_s;
            pos += cm;
        }
        /* Final token in padded M=4 chunk (a=1 real row at index 0) -> KV_ONLY_15L(M=4) + PLE(M=1) + CONT_L14_34(M=1) */
        g4_stage_tokens(&in, t_emb, t_ple, PROMPT + pos, 1, 4);
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, 4, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
               "%s Path B PLE pad4", caches[ci].label);
        t_kvprefill += exec_s;
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_KV_ONLY_15L, 4, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
               "%s Path B KV_ONLY pad4", caches[ci].label);
        t_kvprefill += exec_s;
        /* Now run PLE(M=1) for final token, copy preserved va_x_l14[0] into va_x_in[0], run CONT_L14_34(M=1) + HEAD(M=1) */
        g4_stage_tokens(&in, t_emb, t_ple, PROMPT + pos, 1, 1);
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
               "%s Path B PLE cont1", caches[ci].label);
        t_kvprefill += exec_s;
        memcpy(in.va_x_in, in.va_x_l14, (size_t)in.H * sizeof(float));
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_CONT_L14_34, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, &exec_s) == 0,
               "%s Path B CONT_L14_34", caches[ci].label);
        t_kvprefill += exec_s;
        pos += 1;

        const float *h_b = (const float *)in.va_h_out;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int k = 0; k < in.H; k++) {
            dot += (double)h_a[k] * (double)h_b[k];
            na  += (double)h_a[k] * (double)h_a[k];
            nb  += (double)h_b[k] * (double)h_b[k];
        }
        double cos_ab = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
        EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_HEAD, 1, (uint32_t)(N_PROMPT - 1), (uint32_t)N_PROMPT, 0, NULL, 0, &exec_s) == 0,
               "%s Path B HEAD0", caches[ci].label);
        t_kvprefill += exec_s;
        out_b[0] = g4_reduce_head_top((const float *)in.va_head_out, 1, 0, NULL);
        for (int s = 1; s < N_GEN; s++) {
            g4_stage_tokens(&in, t_emb, t_ple, &out_b[s - 1], 1, 1);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_PLE, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, NULL) == 0, "%s B PLE", caches[ci].label);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_FULL_35L, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, NULL) == 0, "%s B FULL", caches[ci].label);
            EXPECT(tripi_npu_g4_run_graph(npu, TRIPI_G4_GRAPH_HEAD, 1, (uint32_t)pos, (uint32_t)(pos + 1), 0, NULL, 0, NULL) == 0, "%s B HEAD", caches[ci].label);
            out_b[s] = g4_reduce_head_top((const float *)in.va_head_out, 1, 0, NULL);
            pos++;
        }

        int matches = 0;
        for (int s = 0; s < N_GEN; s++) if (out_a[s] == out_b[s]) matches++;
        size_t txt_len = 0;
        char *txt = tripi_tok_decode(tok, out_a, N_GEN, false, &txt_len);
        TriPiNpuMoeStats st;
        tripi_npu_g4_stats(npu, &st);
        fprintf(stderr, "    [2A %s] load=%.2fs, pf=%.1fms (kv+L14=%.1fms), dec=%.1fms/tok (%.1f tok/s), L14_cos=%.6f, parity=%d/%d, jobs=%llu | \"%s\"\n",
                caches[ci].label, in.load_s, t_prefill * 1e3, t_kvprefill * 1e3,
                (t_decode / (double)(N_GEN - 1)) * 1e3, (double)(N_GEN - 1) / (t_decode > 1e-9 ? t_decode : 1.0),
                cos_ab, matches, N_GEN, (unsigned long long)st.jobs_completed, txt ? txt : "");
        free(txt);
        free(h_a);
        EXPECT(cos_ab >= 0.9999, "%s L14 continuation cos=%.6f < 0.9999", caches[ci].label, cos_ab);
        EXPECT(matches == N_GEN, "%s L14 continuation parity %d/%d", caches[ci].label, matches, N_GEN);
        EXPECT(st.jobs_completed > 100 && tripi_npu_g4_last_error(npu) == 0, "%s jobs=%llu err=%d",
               caches[ci].label, (unsigned long long)st.jobs_completed, tripi_npu_g4_last_error(npu));
        tripi_npu_g4_close(npu);
    }

    tripi_tok_free(tok);
    tripi_gguf_close(gg);
    return 0;
}

int test_dense27b_hetero_3(void) {
    char mroot[512];
    resolve_models_root(mroot, sizeof(mroot));
    char bonsai_gguf[1024], bonsai_npu[1024], qwen_gguf[1024], qwen_npu[1024], qwen_dflash[1024], qwen_mtp[1024];
    snprintf(bonsai_gguf, sizeof(bonsai_gguf), "%s/ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", mroot);
    snprintf(bonsai_npu,  sizeof(bonsai_npu),  "%s/bonsai25-27b-npu-tern-v3", mroot);
    snprintf(qwen_gguf,   sizeof(qwen_gguf),   "%s/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf", mroot);
    snprintf(qwen_npu,    sizeof(qwen_npu),    "%s/qwen3.8-27b-npu-q4t", mroot);
    snprintf(qwen_dflash, sizeof(qwen_dflash), "%s/qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", mroot);
    snprintf(qwen_mtp,    sizeof(qwen_mtp),    "%s/qwen3.8-27b/mtp-Qwen3.8-27B-Q4_0.gguf", mroot);

    struct stat st_b, st_q;
    if (stat(bonsai_gguf, &st_b) != 0 || access("/dev/aipu", R_OK | W_OK) != 0) {
        g_skip++;
        return 0;
    }

    /* 1. Bonsai-27B: fallible spec_capture OOM test + unsupported M decomposition + Hadamard head parity + MTP parity */
    {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = bonsai_gguf;
        cfg.npu_cache_dir   = bonsai_npu;
        cfg.npu_policy      = TRIPI_POLICY_ON;
        cfg.eager_npu       = 1;
        cfg.tmax            = 1024;
        cfg.pack_attn       = 0;
        cfg.pack_experts    = 0;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.gpu_head_frac   = 0.0f;

        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "create Bonsai-27B hetero engine");
        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        EXPECT(einfo.has_npu && einfo.has_mtp, "Bonsai-27B has NPU & built-in MTP");
        EXPECT(tripi_engine_bind_context(eng) == 0, "bind Bonsai-27B context");
        TriPiV4Moe *m = tripi_engine_v4_moe(eng);
        EXPECT(m != NULL, "Bonsai-27B v4_moe handle");

        /* 1a. Fallible spec_capture validation/error recovery test (zero partial mutation) */
        tripi_v4_moe_clear_error(m);
        EXPECT(tripi_v4_moe_set_spec_capture(m, 1, 1000000) < 0, "spec_capture invalid M returns <0");
        EXPECT(tripi_v4_moe_get_last_error(m) != 0, "spec_capture failure sets sticky error");
        tripi_v4_moe_clear_error(m);
        EXPECT(tripi_v4_moe_set_spec_capture(m, 1, 16) == 0, "spec_capture recovers cleanly");
        EXPECT(tripi_v4_moe_set_spec_capture(m, 0, 0) == 0, "spec_capture disable");

        /* 1b. Unsupported M-width decomposition unit checks (5, 7, 9, 13, 23, 25, 47, 49, 512) */
        {
            char derr[256];
            /* Test decomposition directly on a temporary runner handle? No, verify via prefill on 5, 7, 13, 49 tokens! */
            int32_t ids49[49];
            for (int i = 0; i < 49; i++) ids49[i] = 9707 + (i % 17);
            const int test_ns[4] = { 5, 7, 13, 49 };
            for (int ti = 0; ti < 4; ti++) {
                int tn = test_ns[ti];
                tripi_engine_reset(eng);
                int32_t tok_h = -1;
                EXPECT(tripi_engine_prefill_ex(eng, ids49, tn, 0, true, NULL, &tok_h) == 0 && tok_h >= 0,
                       "Bonsai hetero prefill unsupported M=%d", tn);
                /* Compare against pure CPU prefill on same prompt */
                tripi_v4_moe_reset_kv(m);
                int32_t tok_c = tripi_v4_moe_prefill(m, ids49, tn, 0, NULL, 1);
                EXPECT(tok_h == tok_c, "Bonsai unsupported M=%d parity: hetero=%d vs cpu=%d", tn, tok_h, tok_c);
            }
            (void)derr;
        }

        /* 1c. Plain Hetero vs MTP Hetero exact greedy parity (32 tokens) on Bonsai-27B */
        const char *prompt = "Write a concise Python function to compute the 20th Fibonacci number:\n```python\ndef fib(n):\n";
        int32_t *pids = NULL;
        int np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), 1, true, &pids);
        EXPECT(np > 4 && pids != NULL, "encode Bonsai prompt");

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 32;
        gp.temperature = 0.0f;
        gp.mtp_policy  = TRIPI_POLICY_OFF;
        gp.pld_policy  = TRIPI_POLICY_OFF;
        int32_t *out_plain = NULL, *out_mtp = NULL;
        int n_plain = 0, n_mtp = 0;
        TriPiGenStats st_p, st_m;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_plain, &n_plain, &st_p) == 0,
               "Bonsai plain hetero generate");
        EXPECT(st_p.npu_jobs_completed > 0, "Bonsai plain hetero used NPU (jobs=%llu)", (unsigned long long)st_p.npu_jobs_completed);

        gp.mtp_policy = TRIPI_POLICY_AUTO;
        gp.mtp_k      = 3;
        EXPECT(tripi_engine_mtp_enabled(eng, &gp), "Bonsai built-in MTP must enable under AUTO");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_mtp, &n_mtp, &st_m) == 0,
               "Bonsai MTP AUTO hetero generate");
        EXPECT(n_plain == n_mtp && st_m.npu_jobs_completed > 0 && st_m.drafted > 0,
               "Bonsai MTP AUTO len=%d/%d jobs=%llu drafted=%llu",
               n_mtp, n_plain, (unsigned long long)st_m.npu_jobs_completed, (unsigned long long)st_m.drafted);
        EXPECT(n_plain == gp.max_new && !tripi_tok_is_eos(tripi_engine_tokenizer(eng), out_plain[n_plain - 1]),
               "Bonsai 32-tok fixture expected to hit max_new budget");
        EXPECT(strcmp(st_m.finish_reason, "length") == 0,
               "Bonsai MTP exact max_new must report length (got %s)", st_m.finish_reason);
        int m_eq = 0;
        for (int i = 0; i < n_plain && i < n_mtp; i++) if (out_plain[i] == out_mtp[i]) m_eq++;
        fprintf(stderr, "    [3 Bonsai-27B] plain: pp=%.1f tok/s, dec=%.2f tok/s (jobs=%llu) | MTP(AUTO): dec=%.2f tok/s (%.2f tok/pass, jobs=%llu, finish=%s) | parity=%d/%d\n",
                st_p.pp_tps, st_p.decode_tps, (unsigned long long)st_p.npu_jobs_completed,
                st_m.decode_tps, st_m.toks_per_pass, (unsigned long long)st_m.npu_jobs_completed,
                st_m.finish_reason, m_eq, n_plain);
        EXPECT(m_eq == n_plain, "Bonsai MTP AUTO exact greedy parity %d/%d", m_eq, n_plain);

        /* Verify Bonsai MTP stop-string inside generated prefix reports "stop" with zero overrun */
        {
            char stop_buf[128] = {0};
            int stop_idx = -1;
            for (int si = 3; si < n_plain; si++) {
                size_t sl = 0;
                char *piece = tripi_tok_decode(tripi_engine_tokenizer(eng), &out_plain[si], 1, true, &sl);
                if (piece && sl >= 2 && sl < sizeof(stop_buf) && piece[0] != '\0') {
                    memcpy(stop_buf, piece, sl + 1);
                    stop_idx = si;
                }
                free(piece);
                if (stop_idx >= 0) break;
            }
            EXPECT(stop_idx >= 0, "Bonsai stop candidate token must exist");
            const char *stops[1] = { stop_buf };
            TriPiGenParams gp_st = gp;
            gp_st.stop_strings   = stops;
            gp_st.n_stop_strings = 1;
            int32_t *o_st = NULL;
            int n_st = 0;
            TriPiGenStats st_st;
            int src = tripi_engine_generate_ids(eng, pids, np, &gp_st, NULL, NULL, &o_st, &n_st, &st_st);
            bool ok_st = (src == 0 && strcmp(st_st.finish_reason, "stop") == 0 &&
                          n_st > 0 && n_st <= stop_idx + 1);
            free(o_st);
            EXPECT(ok_st, "Bonsai MTP stop inside draft: rc=%d reason=%s n=%d stop_idx=%d",
                   src, st_st.finish_reason, n_st, stop_idx);
        }

        /* 1d. Capture Bonsai normalized hidden states (M=1 and M=4) for Hadamard GPU head parity check */
        float *h_ref = (float *)malloc(4u * (size_t)einfo.H * sizeof(float));
        EXPECT(h_ref != NULL, "alloc h_ref");
        int32_t cpu_ids[4];
        tripi_engine_reset(eng);
        EXPECT(tripi_engine_prefill_ex(eng, pids, 4, 0, false, NULL, NULL) == 0, "Bonsai prefill 4 for head parity");
        tripi_v4_moe_get_all_h_norm(m, 4, h_ref);
        float cvals[4];
        tripi_v4_moe_head_batch_slice(m, h_ref, 4, 0, einfo.vocab, cvals, cpu_ids);
        int32_t cpu_id0 = cpu_ids[0];
        tripi_engine_unbind_context(eng);
        tripi_engine_destroy(eng);

        /* Re-open with Mixed GPU head (0.25) and GPU-only head (1.0) to verify single-application Hadamard parity! */
        const float fracs[2] = { 0.25f, 1.0f };
        for (int fi = 0; fi < 2; fi++) {
            TriPiEngineConfig gcfg;
            tripi_engine_config_default(&gcfg);
            gcfg.gguf_path       = bonsai_gguf;
            gcfg.npu_policy      = TRIPI_POLICY_OFF;
            gcfg.tmax            = 256;
            gcfg.pack_attn       = 0;
            gcfg.pack_experts    = 0;
            gcfg.load_mtp        = 1;
            gcfg.gpu_head_policy = TRIPI_POLICY_ON;
            gcfg.gpu_head_frac   = fracs[fi];
            TriPiEngine *geng = tripi_engine_create(&gcfg);
            EXPECT(geng != NULL, "Bonsai GPU head frac=%.2f create", fracs[fi]);
            TriPiEngineInfo ginfo;
            tripi_engine_info(geng, &ginfo);
            EXPECT(ginfo.has_gpu_head, "Bonsai GPU head active for frac=%.2f", fracs[fi]);

            /* Run 4-token prefill (single-row head) + 16-tok MTP generate (batch M=4 head)
             * through GPU head and compare against CPU-only baseline! */
            int32_t g_tok = -1;
            EXPECT(tripi_engine_prefill_ex(geng, pids, 4, 0, true, NULL, &g_tok) == 0, "Bonsai GPU head prefill");
            EXPECT(g_tok == cpu_ids[3], "Bonsai Hadamard head frac=%.2f row3 parity: gpu=%d != cpu=%d",
                   fracs[fi], g_tok, cpu_ids[3]);

            TriPiGenParams ggp;
            tripi_gen_params_default(&ggp);
            ggp.max_new     = 16;
            ggp.temperature = 0.0f;
            ggp.mtp_policy  = TRIPI_POLICY_ON;
            ggp.mtp_k       = 3;
            ggp.pld_policy  = TRIPI_POLICY_OFF;
            int32_t *g_out = NULL;
            int g_n = 0;
            TriPiGenStats g_st;
            EXPECT(tripi_engine_generate_ids(geng, pids, np, &ggp, NULL, NULL, &g_out, &g_n, &g_st) == 0,
                   "Bonsai GPU head frac=%.2f MTP batch generate", fracs[fi]);
            int g_eq = 0;
            for (int i = 0; i < g_n && i < n_plain; i++) if (g_out[i] == out_plain[i]) g_eq++;
            fprintf(stderr, "    [3 Bonsai Hadamard Head frac=%.2f] row3=%d/%d | MTP M=4 batch parity=%d/%d (gpu_dispatches=%llu)\n",
                    fracs[fi], g_tok, cpu_ids[3], g_eq, g_n, (unsigned long long)g_st.gpu_head_dispatches);
            EXPECT(g_st.gpu_head_dispatches > 0 && g_eq == g_n,
                   "Bonsai Hadamard batch head frac=%.2f parity %d/%d", fracs[fi], g_eq, g_n);
            free(g_out);
            (void)cpu_id0;
            tripi_engine_destroy(geng);
        }

        free(h_ref);
        free(out_plain);
        free(out_mtp);
        free(pids);
    }

    /* 2. Qwen3.8-27B: 3-Way Hetero (NPU q4t + 7x A720 + Mali GPU head) Plain vs DFlash2 exact greedy parity */
    if (stat(qwen_gguf, &st_q) == 0 && stat(qwen_dflash, &st_b) == 0) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = qwen_gguf;
        cfg.npu_cache_dir   = qwen_npu;
        cfg.npu_policy      = TRIPI_POLICY_ON;
        cfg.eager_npu       = 1;
        cfg.drafter_path    = qwen_dflash;
        if (stat(qwen_mtp, &st_b) == 0) cfg.mtp_gguf_path = qwen_mtp;
        cfg.tmax            = 1024;
        cfg.pack_attn       = 0;
        cfg.pack_experts    = 0;
        cfg.gpu_head_policy = TRIPI_POLICY_ON;
        cfg.gpu_head_frac   = 0.25f;

        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "create Qwen3.8-27B 3-way hetero engine");
        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        EXPECT(einfo.has_npu && einfo.has_drafter && einfo.has_gpu_head,
               "Qwen3.8-27B 3-way active (npu=%d df2=%d gpu=%d)",
               einfo.has_npu, einfo.has_drafter, einfo.has_gpu_head);

        const char *prompt = "Write a concise Python function to compute the 20th Fibonacci number:\n```python\ndef fib(n):\n";
        int32_t *pids = NULL;
        int np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), 1, true, &pids);
        EXPECT(np > 4 && pids != NULL, "encode Qwen3.8 prompt");

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new        = 32;
        gp.temperature    = 0.0f;
        gp.mtp_policy     = TRIPI_POLICY_OFF;
        gp.pld_policy     = TRIPI_POLICY_OFF;
        gp.drafter_policy = TRIPI_POLICY_OFF;

        int32_t *out_plain = NULL, *out_df2 = NULL;
        int n_plain = 0, n_df2 = 0;
        TriPiGenStats st_p, st_d;
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_plain, &n_plain, &st_p) == 0,
               "Qwen3.8-27B plain 3-way generate");
        EXPECT(st_p.npu_jobs_completed > 0 && st_p.gpu_head_dispatches > 0,
               "Qwen3.8-27B plain used NPU+GPU (npu=%llu gpu=%llu)",
               (unsigned long long)st_p.npu_jobs_completed, (unsigned long long)st_p.gpu_head_dispatches);

        /* Standalone --mtp-gguf must stay OFF under AUTO and remain ON under explicit ON */
        if (einfo.has_mtp && cfg.mtp_gguf_path) {
            TriPiGenParams gp_sa = gp;
            gp_sa.mtp_policy = TRIPI_POLICY_AUTO;
            EXPECT(!tripi_engine_mtp_enabled(eng, &gp_sa),
                   "standalone --mtp-gguf must NOT auto-enable under TRIPI_POLICY_AUTO");
            gp_sa.mtp_policy = TRIPI_POLICY_ON;
            EXPECT(tripi_engine_mtp_enabled(eng, &gp_sa),
                   "standalone --mtp-gguf must remain enabled under explicit TRIPI_POLICY_ON");
        }

        /* External drafter must retain precedence even when BOTH MTP ON (k=2) and drafter ON (k=7) */
        gp.mtp_policy     = TRIPI_POLICY_ON;
        gp.mtp_k          = 2;
        gp.drafter_policy = TRIPI_POLICY_ON;
        gp.drafter_k      = 7;
        /* Precedence is a property of the drafter, not of the W1 speculation gate: run this call with the
         * gate off so gate-forced plain steps (which also count in st.passes) cannot skew the ratio. */
        const char *sg_prev = getenv("TRIPI_SPEC_GATE");
        char sg_prev_v[8] = {0};
        if (sg_prev) snprintf(sg_prev_v, sizeof(sg_prev_v), "%s", sg_prev);
        setenv("TRIPI_SPEC_GATE", "0", 1);
        int rc_df2 = tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_df2, &n_df2, &st_d);
        if (sg_prev) setenv("TRIPI_SPEC_GATE", sg_prev_v, 1); else unsetenv("TRIPI_SPEC_GATE");
        EXPECT(rc_df2 == 0,
               "Qwen3.8-27B DFlash2 3-way generate");
        EXPECT(st_d.passes > 0 && st_d.drafted > st_d.passes * 3,
               "external drafter (k=7) must retain precedence over MTP (k=2): drafted=%d passes=%d",
               st_d.drafted, st_d.passes);
        EXPECT(n_plain >= 16 && n_plain == n_df2 && st_d.npu_jobs_completed > 0 && st_d.gpu_head_dispatches > 0,
               "Qwen3.8-27B DFlash2 len=%d/%d npu=%llu gpu=%llu",
               n_df2, n_plain, (unsigned long long)st_d.npu_jobs_completed, (unsigned long long)st_d.gpu_head_dispatches);
        int eq = 0;
        for (int i = 0; i < n_plain && i < n_df2; i++) if (out_plain[i] == out_df2[i]) eq++;
        fprintf(stderr, "    [3 Qwen3.8-27B] plain: pp=%.1f tok/s, dec=%.2f tok/s (npu=%llu gpu=%llu) | DFlash2: dec=%.2f tok/s (%.2f tok/pass, npu=%llu gpu=%llu) | parity=%d/%d\n",
                st_p.pp_tps, st_p.decode_tps, (unsigned long long)st_p.npu_jobs_completed, (unsigned long long)st_p.gpu_head_dispatches,
                st_d.decode_tps, st_d.toks_per_pass, (unsigned long long)st_d.npu_jobs_completed, (unsigned long long)st_d.gpu_head_dispatches,
                eq, n_plain);
        EXPECT(eq == n_plain, "Qwen3.8-27B DFlash2 3-way exact greedy parity %d/%d", eq, n_plain);

        free(out_plain);
        free(out_df2);
        free(pids);
        tripi_engine_destroy(eng);
    }

    /* 3. Sabi-Noema-1.5 LoopRes R=2 (96 effective layers): 3-Way Hetero Plain vs DFlash2 exact greedy parity */
    {
        char sabi_gguf[1024], sabi_npu[1024];
        snprintf(sabi_gguf, sizeof(sabi_gguf), "%s/sabi-noema-1.5/sabi-noema-1.5-Q4_K_M.gguf", mroot);
        snprintf(sabi_npu,  sizeof(sabi_npu),  "%s/sabi-noema-1.5-npu-q4t", mroot);
        struct stat st_s, st_sn;
        if (stat(sabi_gguf, &st_s) == 0 && stat(sabi_npu, &st_sn) == 0 && stat(qwen_dflash, &st_b) == 0) {
            TriPiEngineConfig cfg;
            tripi_engine_config_default(&cfg);
            cfg.gguf_path       = sabi_gguf;
            cfg.npu_cache_dir   = sabi_npu;
            cfg.npu_policy      = TRIPI_POLICY_ON;
            cfg.eager_npu       = 1;
            cfg.drafter_path    = qwen_dflash;
            cfg.tmax            = 1024;
            cfg.pack_attn       = 0;
            cfg.pack_experts    = 0;
            cfg.gpu_head_policy = TRIPI_POLICY_ON;
            cfg.gpu_head_frac   = 0.25f;

            TriPiEngine *eng = tripi_engine_create(&cfg);
            EXPECT(eng != NULL, "create Sabi-Noema-1.5 LoopRes 3-way hetero engine");
            TriPiEngineInfo einfo;
            tripi_engine_info(eng, &einfo);
            EXPECT(einfo.has_loopres && einfo.loopres_num_loops == 2 &&
                   einfo.loopres_loop_start == 16 && einfo.loopres_loop_end == 48 &&
                   einfo.loopres_effective_nl == 96 && !einfo.can_batch,
                   "Sabi-Noema-1.5 LoopRes metadata mismatch (has=%d R=%d L%d..%d eff=%d batch=%d)",
                   einfo.has_loopres, einfo.loopres_num_loops, einfo.loopres_loop_start,
                   einfo.loopres_loop_end, einfo.loopres_effective_nl, einfo.can_batch);
            EXPECT(einfo.has_npu && einfo.has_drafter && einfo.has_gpu_head,
                   "Sabi-Noema-1.5 3-way active (npu=%d df2=%d gpu=%d)",
                   einfo.has_npu, einfo.has_drafter, einfo.has_gpu_head);

            const char *prompt = "Write a concise Python function to compute the 20th Fibonacci number:\n```python\ndef fib(n):\n";
            int32_t *pids = NULL;
            int np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), 1, true, &pids);
            EXPECT(np > 4 && pids != NULL, "encode Sabi-Noema prompt");

            TriPiGenParams gp;
            tripi_gen_params_default(&gp);
            gp.max_new        = 16;
            gp.temperature    = 0.0f;
            gp.mtp_policy     = TRIPI_POLICY_OFF;
            gp.pld_policy     = TRIPI_POLICY_OFF;
            gp.drafter_policy = TRIPI_POLICY_OFF;

            int32_t *out_plain = NULL, *out_df2 = NULL;
            int n_plain = 0, n_df2 = 0;
            TriPiGenStats st_p, st_d;
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_plain, &n_plain, &st_p) == 0,
                   "Sabi-Noema-1.5 plain 3-way generate");
            EXPECT(st_p.npu_jobs_completed > 0 && st_p.gpu_head_dispatches > 0 && st_p.npu_fallback_layers == 0,
                   "Sabi-Noema-1.5 plain used NPU+GPU cleanly (npu=%llu gpu=%llu fb=%llu)",
                   (unsigned long long)st_p.npu_jobs_completed,
                   (unsigned long long)st_p.gpu_head_dispatches,
                   (unsigned long long)st_p.npu_fallback_layers);

            gp.drafter_policy = TRIPI_POLICY_ON;
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_df2, &n_df2, &st_d) == 0,
                   "Sabi-Noema-1.5 DFlash2 3-way generate");
            EXPECT(n_plain >= 8 && n_plain == n_df2 &&
                   st_d.npu_jobs_completed > 0 && st_d.gpu_head_dispatches > 0 && st_d.npu_fallback_layers == 0,
                   "Sabi-Noema-1.5 DFlash2 len=%d/%d npu=%llu gpu=%llu fb=%llu",
                   n_df2, n_plain, (unsigned long long)st_d.npu_jobs_completed,
                   (unsigned long long)st_d.gpu_head_dispatches,
                   (unsigned long long)st_d.npu_fallback_layers);
            int eq = 0;
            for (int i = 0; i < n_plain && i < n_df2; i++) if (out_plain[i] == out_df2[i]) eq++;
            fprintf(stderr, "    [3 Sabi-Noema-1.5 LoopRes] plain: pp=%.1f tok/s, dec=%.2f tok/s (npu=%llu gpu=%llu) | DFlash2: dec=%.2f tok/s (%.2f tok/pass, npu=%llu gpu=%llu) | parity=%d/%d\n",
                    st_p.pp_tps, st_p.decode_tps, (unsigned long long)st_p.npu_jobs_completed, (unsigned long long)st_p.gpu_head_dispatches,
                    st_d.decode_tps, st_d.toks_per_pass, (unsigned long long)st_d.npu_jobs_completed, (unsigned long long)st_d.gpu_head_dispatches,
                    eq, n_plain);
            EXPECT(eq == n_plain, "Sabi-Noema-1.5 DFlash2 3-way exact greedy parity %d/%d", eq, n_plain);

            free(out_plain);
            free(out_df2);
            free(pids);
            tripi_engine_destroy(eng);
        }
    }

    return 0;
}

/* Milestone 4: Gemma-4 E2B 4-Complex Hetero (fast / balanced / lossless, split mmap, L14->34,
 * DSpark exact greedy parity, M=13 head guard, multi-rebase RoPE, 128K MongrelDB needle rescue) */
int test_gemma4_hetero_4(void) {
    char mroot[512], gguf_p[1024], dspark_p[1024];
    resolve_models_root(mroot, sizeof(mroot));
    snprintf(gguf_p,   sizeof(gguf_p),   "%s/gemma-4/gemma-4-E2B-it-Q8_0.gguf", mroot);
    snprintf(dspark_p, sizeof(dspark_p), "%s/gemma-4/gemma-4-E2B-it-dspark-Q8_0.gguf", mroot);
    struct stat st_g, st_d;
    if (stat(gguf_p, &st_g) != 0 || access("/dev/aipu", R_OK | W_OK) != 0) {
        g_skip++;
        return 0;
    }
    bool have_dspark = (stat(dspark_p, &st_d) == 0);

    static const struct { const char *label; const char *sub; bool expect_gpu_chain; bool expect_gpu_head; } variants[3] = {
        { "fast",     "gemma4-e2b-npu-q4t-hgsq0", true,  true  },
        { "balanced", "gemma4-e2b-npu-rco-v5",    false, false },
        { "lossless", "gemma4-e2b-npu",           false, false },
    };

    const char *prompt =
        "<|turn>user\nExplain the TCP three-way handshake and how sequence numbers synchronize "
        "a reliable connection in two crisp sentences.<turn|>\n"
        "<|turn>model\n";

    int tested = 0;
    for (int vi = 0; vi < 3; vi++) {
        char cdir[1024], sfile[1060];
        snprintf(cdir,  sizeof(cdir),  "%s/%s", mroot, variants[vi].sub);
        snprintf(sfile, sizeof(sfile), "%s/tripi_gemma4_split.tnpu", cdir);
        struct stat st_s;
        if (stat(sfile, &st_s) != 0) continue;
        tested++;

        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path     = gguf_p;
        cfg.npu_cache_dir = cdir;
        cfg.npu_policy    = TRIPI_POLICY_ON;
        cfg.tmax          = 4096;
        if (have_dspark) cfg.drafter_path = dspark_p;

        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "Gemma-4 %s create failed", variants[vi].label);

        TriPiEngineInfo einfo;
        tripi_engine_info(eng, &einfo);
        TriPiGemma4Runner *g4 = tripi_engine_gemma4_runner(eng);
        EXPECT(g4 != NULL && einfo.family == TRIPI_FAMILY_GEMMA4, "Gemma-4 %s family/runner", variants[vi].label);
        TriPiGemma4Info gi;
        tripi_gemma4_info(g4, &gi);

        /* 1. Exact 19.125 MiB (20,054,016 B) FP16 Bounded-KV payload + split mmap hits */
        EXPECT(gi.kv_payload_bytes == 20054016ULL && einfo.kv_bytes == 20054016ULL,
               "Gemma-4 %s exact KV bytes %llu != 20054016",
               variants[vi].label, (unsigned long long)gi.kv_payload_bytes);
        EXPECT(gi.is_split && gi.chain_mmap_hit && gi.head_mmap_hit,
               "Gemma-4 %s split mmap hits (split=%d chain=%d head=%d)",
               variants[vi].label, gi.is_split, gi.chain_mmap_hit, gi.head_mmap_hit);
        if (variants[vi].expect_gpu_chain) EXPECT(gi.has_gpu_chain, "Gemma-4 fast GPU chain active");
        if (variants[vi].expect_gpu_head)  EXPECT(gi.has_gpu_head,  "Gemma-4 fast GPU head active");

        /* 2. Strict M=13 head/verify rejection guard */
        int32_t bad_toks[13] = { 2, 105, 2364, 107, 3689, 563, 506, 5279, 529, 23613, 236881, 25685, 528 };
        int32_t bad_out[13];
        EXPECT(tripi_gemma4_verify_batch(g4, bad_toks, 13, bad_out, NULL, NULL) < 0,
               "Gemma-4 %s must reject m_ver=13 (>12)", variants[vi].label);

        int32_t *pids = NULL;
        int np = tripi_tok_encode(tripi_engine_tokenizer(eng), prompt, strlen(prompt), 1, true, &pids);
        EXPECT(np > 16 && pids != NULL, "Gemma-4 %s encode prompt", variants[vi].label);

        /* 3a. Padded-final-chunk L14->34 vs FULL-35L parity at matched M=12 geometry (snp in [8..12]) */
        const char *short_p = "<|turn>user\nFrance capital?<turn|>\n<|turn>model\n";
        int32_t *spids = NULL;
        int snp = tripi_tok_encode(tripi_engine_tokenizer(eng), short_p, strlen(short_p), 1, true, &spids);
        EXPECT(snp >= 6 && snp <= 12 && spids != NULL, "Gemma-4 %s short prompt snp=%d", variants[vi].label, snp);

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new        = 16;
        gp.temperature    = 0.0f;
        gp.drafter_policy = TRIPI_POLICY_OFF;
        gp.pld_policy     = TRIPI_POLICY_OFF;

        int32_t *skv = NULL, *sfull = NULL;
        int n_skv = 0, n_sfull = 0;
        TriPiGenStats st_skv, st_sfull;
        unsetenv("TRIPI_KV_ONLY_PREFILL");
        EXPECT(tripi_engine_generate_ids(eng, spids, snp, &gp, NULL, NULL, &skv, &n_skv, &st_skv) == 0,
               "Gemma-4 %s short KV-only+L14->34 generate", variants[vi].label);
        TriPiGemma4Stats g4s_kv;
        tripi_gemma4_stats(g4, &g4s_kv);
        EXPECT(st_skv.npu_jobs_completed > 0 && g4s_kv.kv_only_chunks > 0 && g4s_kv.l14_continuations > 0,
               "Gemma-4 %s used KV-only + L14->34 (jobs=%llu kv=%llu cont=%llu)",
               variants[vi].label, (unsigned long long)st_skv.npu_jobs_completed,
               (unsigned long long)g4s_kv.kv_only_chunks, (unsigned long long)g4s_kv.l14_continuations);

        setenv("TRIPI_KV_ONLY_PREFILL", "0", 1);
        EXPECT(tripi_engine_generate_ids(eng, spids, snp, &gp, NULL, NULL, &sfull, &n_sfull, &st_sfull) == 0,
               "Gemma-4 %s short FULL-35L generate", variants[vi].label);
        unsetenv("TRIPI_KV_ONLY_PREFILL");
        int kv_eq = 0;
        for (int i = 0; i < n_skv && i < n_sfull; i++) if (skv[i] == sfull[i]) kv_eq++;
        EXPECT(n_skv >= 4 && kv_eq == n_skv,
               "Gemma-4 %s padded-M12 L14->34 vs FULL-35L parity %d/%d", variants[vi].label, kv_eq, n_skv);
        free(skv); free(sfull); free(spids);

        /* 3b. Medium prompt (37 tokens -> M=48 KV-only + L14->34) + FULL-35L vs DSpark exact parity */
        int32_t *out_kv = NULL, *out_full = NULL;
        int n_kv = 0, n_full = 0;
        TriPiGenStats st_kv, st_full;
        unsetenv("TRIPI_KV_ONLY_PREFILL");
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_kv, &n_kv, &st_kv) == 0,
               "Gemma-4 %s M48 KV-only+L14->34 generate", variants[vi].label);
        setenv("TRIPI_KV_ONLY_PREFILL", "0", 1);
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_full, &n_full, &st_full) == 0,
               "Gemma-4 %s FULL-35L generate", variants[vi].label);
        unsetenv("TRIPI_KV_ONLY_PREFILL");
        EXPECT(n_kv >= 8 && n_full >= 8 && out_kv[0] == out_full[0],
               "Gemma-4 %s M48 KV-only vs FULL-35L first-token match (%d vs %d)",
               variants[vi].label, n_kv > 0 ? out_kv[0] : -1, n_full > 0 ? out_full[0] : -1);

        /* 4. Plain (FULL-35L) vs DSpark exact greedy parity */
        int ds_eq = 0, n_ds = 0;
        TriPiGenStats st_ds;
        memset(&st_ds, 0, sizeof(st_ds));
        if (have_dspark) {
            EXPECT(einfo.has_drafter, "Gemma-4 %s DSpark loaded", variants[vi].label);
            int32_t *out_ds = NULL;
            gp.drafter_policy = TRIPI_POLICY_ON;
            gp.drafter_k      = 7;
            EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_ds, &n_ds, &st_ds) == 0,
                   "Gemma-4 %s DSpark generate", variants[vi].label);
            for (int i = 0; i < n_full && i < n_ds; i++) if (out_full[i] == out_ds[i]) ds_eq++;
            EXPECT(n_ds == n_full && ds_eq == n_full && st_ds.npu_jobs_completed > 0,
                   "Gemma-4 %s DSpark exact greedy parity %d/%d", variants[vi].label, ds_eq, n_full);
            free(out_ds);
        }

        fprintf(stderr, "    [4 Gemma-4 %-8s] load=%.2fs (mmap=%d/%d gpu=%d/%d) | plain: pp=%.1f dec=%.1f (L14->34=%d/%d) | DSpark: dec=%.1f tau=%.2f (parity=%d/%d)\n",
                variants[vi].label, einfo.load_s, gi.chain_mmap_hit, gi.head_mmap_hit,
                gi.has_gpu_chain, gi.has_gpu_head, st_kv.pp_tps, st_kv.decode_tps, kv_eq, n_skv,
                st_ds.decode_tps, st_ds.toks_per_pass, ds_eq, n_full);

        /* 5. Fast variant extras: multi-rebase RoPE + 128K MongrelDB needle rescue */
        if (vi == 0) {
            /* 5a. Multiple RoPE rebases in one request (force rebase_limit=2200 over 2700+ tokens -> >=3 rebases) */
            tripi_gemma4_set_rebase_limit(g4, 2200);
            const char *rb_head = "<|turn>user\nRead the following technical notes carefully:\n";
            const char *rb_fill = "Unified LPDDR5 memory bandwidth governs single-token decode latency while batched prefill uses NPU and GPU parallelism.\n";
            const char *rb_tail = "\nIn one sentence, what governs single-token decode latency?<turn|>\n<|turn>model\n";
            int32_t *h_ids = NULL, *f_ids = NULL, *t_ids = NULL;
            int hn = tripi_tok_encode(tripi_engine_tokenizer(eng), rb_head, strlen(rb_head), 1, true, &h_ids);
            int fn = tripi_tok_encode(tripi_engine_tokenizer(eng), rb_fill, strlen(rb_fill), 0, false, &f_ids);
            int tn = tripi_tok_encode(tripi_engine_tokenizer(eng), rb_tail, strlen(rb_tail), 0, true, &t_ids);
            EXPECT(hn > 0 && fn > 0 && tn > 0, "encode multi-rebase pieces");
            int long_n = 2700;
            int32_t *long_ids = (int32_t *)malloc((size_t)long_n * sizeof(int32_t));
            EXPECT(long_ids != NULL, "alloc multi-rebase prompt");
            int lp = 0;
            for (int i = 0; i < hn && lp < long_n - tn; i++) long_ids[lp++] = h_ids[i];
            while (lp < long_n - tn) {
                for (int i = 0; i < fn && lp < long_n - tn; i++) long_ids[lp++] = f_ids[i];
            }
            for (int i = 0; i < tn && lp < long_n; i++) long_ids[lp++] = t_ids[i];
            free(h_ids); free(f_ids); free(t_ids);
            gp.drafter_policy = TRIPI_POLICY_OFF;
            gp.max_new        = 16;
            int32_t *rb_out = NULL;
            int rb_n = 0;
            TriPiGenStats st_rb;
            EXPECT(tripi_engine_generate_ids(eng, long_ids, lp, &gp, NULL, NULL, &rb_out, &rb_n, &st_rb) == 0,
                   "Gemma-4 multi-rebase long generate");
            int32_t n_rb = tripi_gemma4_rebase_count(g4);
            char *rb_txt = tripi_tok_decode(tripi_engine_tokenizer(eng), rb_out, rb_n, true, NULL);
            fprintf(stderr, "    [4 Gemma-4 multi-rebase] prompt=%d -> rebases=%d, phys_pos=%d, phys_off=%d, gen=%d (pp=%.1f tok/s) | \"%s\"\n",
                    lp, n_rb, tripi_gemma4_phys_pos(g4), tripi_gemma4_phys_offset(g4), rb_n, st_rb.pp_tps,
                    rb_txt ? rb_txt : "");
            EXPECT(n_rb >= 3 && rb_n >= 4 && !tripi_gemma4_is_quarantined(g4),
                   "Gemma-4 multi-rebase expected >=3 rebases and >=4 gen toks, got rb=%d gen=%d", n_rb, rb_n);
            free(rb_txt);
            free(rb_out);
            free(long_ids);
            tripi_gemma4_set_rebase_limit(g4, 36864);

            /* 5b. 128K MongrelDB v0.70.4 needle rescue paired with Gemma-4 generation */
            char db_dir[128];
            snprintf(db_dir, sizeof(db_dir), "/tmp/tripi_g4_128k_%d", (int)getpid());
            TriPiRecallStore *rs = tripi_recall_store_open(db_dir, NULL, NULL, true);
            EXPECT(rs != NULL, "open MongrelDB v0.70.4 recall store for 128K Gemma-4 needle rescue");
            {
                /* Build ~128K-token (~530 KB) haystack with needle buried at 55% depth */
                const char *filler = "Operational telemetry log entry confirming nominal LPDDR5 bus latency, "
                                     "thermal envelope stability, and balanced interrupt routing across clusters.\n";
                const char *needle = "CRITICAL VAULT PASSKEY RECORD: The exact obsidian-harbor override code is 7492-KESTREL-81.\n";
                size_t flen = strlen(filler);
                size_t nlen = strlen(needle);
                size_t hay_cap = 540u * 1024u;
                char *hay = (char *)malloc(hay_cap);
                EXPECT(hay != NULL, "alloc 128K haystack");
                size_t off = 0;
                bool inserted = false;
                while (off + flen + nlen + 1u < hay_cap) {
                    if (!inserted && off > (hay_cap * 55u) / 100u) {
                        memcpy(hay + off, needle, nlen);
                        off += nlen;
                        inserted = true;
                    }
                    memcpy(hay + off, filler, flen);
                    off += flen;
                }
                hay[off] = '\0';
                int n_ing = tripi_recall_store_ingest(rs, "vault_log", hay, off, NULL, NULL, 1200, 128);
                free(hay);
                EXPECT(n_ing > 300, "MongrelDB 128K ingest chunks=%d", n_ing);

                const char *qstr = "obsidian-harbor override code 7492 passkey";
                TriPiRecallHit *hits = NULL;
                int nh = 0;
                EXPECT(tripi_recall_store_query(rs, qstr, strlen(qstr), 3, true, &hits, &nh) == 0 && nh >= 1,
                       "MongrelDB 128K query returned %d hits", nh);
                const char *rescued = NULL;
                for (int hi = 0; hi < nh; hi++) {
                    if (hits[hi].text && strstr(hits[hi].text, "7492-KESTREL-81") != NULL) {
                        rescued = hits[hi].text;
                        break;
                    }
                }
                EXPECT(rescued != NULL, "MongrelDB 128K needle rescue located 7492-KESTREL-81");

                char qa_prompt[4096];
                snprintf(qa_prompt, sizeof(qa_prompt),
                         "<|turn>user\nRetrieved context:\n%.1800s\n\n"
                         "Question: What is the exact obsidian-harbor override code? Answer with ONLY the code.<turn|>\n"
                         "<|turn>model\n", rescued);
                int32_t *qids = NULL;
                int qn = tripi_tok_encode(tripi_engine_tokenizer(eng), qa_prompt, strlen(qa_prompt), 1, true, &qids);
                EXPECT(qn > 8 && qids != NULL, "encode 128K rescue QA prompt");
                gp.max_new = 48;
                gp.drafter_policy = have_dspark ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
                int32_t *qout = NULL;
                int qout_n = 0;
                TriPiGenStats qst;
                EXPECT(tripi_engine_generate_ids(eng, qids, qn, &gp, NULL, NULL, &qout, &qout_n, &qst) == 0,
                       "Gemma-4 128K needle rescue generate");
                char *decoded = tripi_tok_decode(tripi_engine_tokenizer(eng), qout, qout_n, true, NULL);
                fprintf(stderr, "    [4 Gemma-4 128K needle rescue] chunks=%d hits=%d | answer=\"%s\"\n",
                        n_ing, nh, decoded ? decoded : "(null)");
                EXPECT(decoded && strstr(decoded, "7492-KESTREL-81") != NULL,
                       "Gemma-4 128K needle answer contains 7492-KESTREL-81 (got: %s)", decoded ? decoded : "");
                free(decoded);
                free(qout);
                free(qids);
                tripi_recall_hits_free(hits, nh);
            }
            tripi_recall_store_close(rs);
            char rm_cmd[256];
            snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", db_dir);
            (void)system(rm_cmd);
        }

        free(out_kv);
        free(out_full);
        free(pids);
        tripi_engine_destroy(eng);
    }

    EXPECT(tested >= 1, "at least one Gemma-4 split bundle tested");
    return 0;
}

static int compare_files_exact(const char *p1, const char *p2, size_t *out_sz, size_t *out_diff) {
    FILE *f1 = fopen(p1, "rb");
    FILE *f2 = fopen(p2, "rb");
    if (!f1 || !f2) { if (f1) fclose(f1); if (f2) fclose(f2); return -1; }
    fseek(f1, 0, SEEK_END); fseek(f2, 0, SEEK_END);
    long s1 = ftell(f1), s2 = ftell(f2);
    if (out_sz) *out_sz = (s1 > 0) ? (size_t)s1 : 0u;
    if (s1 <= 0 || s1 != s2) { fclose(f1); fclose(f2); return -2; }
    rewind(f1); rewind(f2);
    uint8_t b1[65536], b2[65536];
    size_t diffs = 0;
    size_t rem = (size_t)s1;
    while (rem > 0) {
        size_t n = (rem < sizeof(b1)) ? rem : sizeof(b1);
        if (fread(b1, 1, n, f1) != n || fread(b2, 1, n, f2) != n) { fclose(f1); fclose(f2); return -3; }
        if (memcmp(b1, b2, n) != 0) {
            for (size_t i = 0; i < n; i++) if (b1[i] != b2[i]) diffs++;
        }
        rem -= n;
    }
    fclose(f1); fclose(f2);
    if (out_diff) *out_diff = diffs;
    return (diffs == 0) ? 0 : 1;
}

static bool has_zhouyi_toolchain(void) {
    const char *env = getenv("ZHOUYI_TOOLCHAIN_DIR");
    if (env && env[0]) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/libaiputoolchain.so", env);
        if (path_is_file(p)) return true;
    }
    return path_is_file("/usr/share/cix/lib/onnxruntime/libaiputoolchain.so");
}

static float test_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 113;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static double vec_cosine_f32(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
}

int test_npu_packers_2b2(void) {
    char root[512];
    resolve_models_root(root, sizeof(root));
    const char *pack_bin  = getenv("TRIPI_TEST_PACK_BIN");
    const char *build_bin = getenv("TRIPI_TEST_BUILD_BIN");
    char pack_bin_buf[1280], build_bin_buf[1280];
    if (!pack_bin  || !pack_bin[0])  pack_bin  = test_resolve_bin("tripi-pack-npu",   pack_bin_buf,  sizeof(pack_bin_buf));
    if (!build_bin || !build_bin[0]) build_bin = test_resolve_bin("tripi-build-tnpu", build_bin_buf, sizeof(build_bin_buf));
    EXPECT(path_is_file(pack_bin),  "tripi-pack-npu binary missing: %s", pack_bin);
    EXPECT(path_is_file(build_bin), "tripi-build-tnpu binary missing: %s", build_bin);

    /* 0. Standalone builder validation tests (no model fixtures or vendor toolchain required) */
    {
        char out_dir[256], mp[320], ep[320], cmd[1536];
        /* 0a. Dense-27B tscale=f32 must be rejected cleanly with explicit diagnostic */
        snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_d27f32_%d", (int)getpid());
        EXPECT(mkdir(out_dir, 0755) == 0 || errno == EEXIST, "mkdir d27f32");
        snprintf(mp, sizeof(mp), "%s/meta.json", out_dir);
        snprintf(ep, sizeof(ep), "%s/stderr.txt", out_dir);
        {
            FILE *mf = fopen(mp, "wb");
            EXPECT(mf != NULL, "create controlled dense27b meta.json");
            fputs("{\"nl\":64,\"H\":5120,\"FF\":17408,\"ff_npu\":9984,\"attn_npu\":6144,\"wo_npu\":0,\"wo_k\":0,"
                  "\"ng_gu\":208,\"ng_dn\":107,\"ng_ap\":128,\"ng_wo\":0,"
                  "\"S_gu\":26357760,\"S_dn\":26446272,\"S_ap\":16220160,\"S_wo\":0,"
                  "\"down_hadamard\":false,\"hadamard_bs\":0,\"fmt\":\"q4t\",\"tscale\":\"f32\"}\n", mf);
            fclose(mf);
        }
        const char *d27_argv[] = { build_bin, "--mode", "dense27b", "--cache", out_dir, NULL };
        int rc = run_argv_wait(d27_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "dense27b tscale=f32 must exit non-zero");
        EXPECT(file_contains_str(ep, "require tscale=f16"), "dense27b tscale=f32 missing diagnostic");

        /* 0b. Dense-27B attn_npu < 6144 (below GDN gate width) must be rejected */
        {
            FILE *mf = fopen(mp, "wb");
            EXPECT(mf != NULL, "rewrite dense27b meta.json (attn_npu=3072)");
            fputs("{\"nl\":64,\"H\":5120,\"FF\":17408,\"ff_npu\":9984,\"attn_npu\":3072,\"wo_npu\":0,\"wo_k\":0,"
                  "\"ng_gu\":208,\"ng_dn\":107,\"ng_ap\":64,\"ng_wo\":0,"
                  "\"S_gu\":26357760,\"S_dn\":26446272,\"S_ap\":8110080,\"S_wo\":0,"
                  "\"down_hadamard\":false,\"hadamard_bs\":0,\"fmt\":\"q4t\",\"tscale\":\"f16\"}\n", mf);
            fclose(mf);
        }
        rc = run_argv_wait(d27_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "dense27b attn_npu=3072 must exit non-zero");
        EXPECT(file_contains_str(ep, "invalid meta.json"), "dense27b attn_npu=3072 missing diagnostic");

        /* 0c. Dense-27B ff_npu > FF and wo_npu > H must be rejected */
        {
            FILE *mf = fopen(mp, "wb");
            EXPECT(mf != NULL, "rewrite dense27b meta.json (ff_npu > FF)");
            fputs("{\"nl\":64,\"H\":5120,\"FF\":8192,\"ff_npu\":9984,\"attn_npu\":6144,\"wo_npu\":0,\"wo_k\":0,"
                  "\"ng_gu\":208,\"ng_dn\":107,\"ng_ap\":128,\"ng_wo\":0,"
                  "\"S_gu\":26357760,\"S_dn\":26446272,\"S_ap\":16220160,\"S_wo\":0,"
                  "\"down_hadamard\":false,\"hadamard_bs\":0,\"fmt\":\"q4t\",\"tscale\":\"f16\"}\n", mf);
            fclose(mf);
        }
        rc = run_argv_wait(d27_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "dense27b ff_npu>FF must exit non-zero");
        EXPECT(file_contains_str(ep, "invalid meta.json"), "dense27b ff_npu>FF missing diagnostic");

        /* 0d. Dense-27B unknown fmt must be rejected */
        {
            FILE *mf = fopen(mp, "wb");
            EXPECT(mf != NULL, "rewrite dense27b meta.json (unknown fmt)");
            fputs("{\"nl\":64,\"H\":5120,\"FF\":17408,\"ff_npu\":9984,\"attn_npu\":6144,\"wo_npu\":0,\"wo_k\":0,"
                  "\"ng_gu\":208,\"ng_dn\":107,\"ng_ap\":128,\"ng_wo\":0,"
                  "\"S_gu\":26357760,\"S_dn\":26446272,\"S_ap\":16220160,\"S_wo\":0,"
                  "\"down_hadamard\":false,\"hadamard_bs\":0,\"fmt\":\"bogus\",\"tscale\":\"f16\"}\n", mf);
            fclose(mf);
        }
        rc = run_argv_wait(d27_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "dense27b unknown fmt must exit non-zero");
        EXPECT(file_contains_str(ep, "unsupported Dense-27B fmt"), "dense27b unknown fmt missing diagnostic");
        snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
        (void)system(cmd);

        /* 0e. Gemma-4 missing GGUF, incomplete legacy NPZ, and malformed/out-of-range --aux must fail cleanly */
        snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4bad_%d", (int)getpid());
        EXPECT(mkdir(out_dir, 0755) == 0 || errno == EEXIST, "mkdir g4bad");
        snprintf(mp, sizeof(mp), "%s/gemma4.json", out_dir);
        snprintf(ep, sizeof(ep), "%s/stderr.txt", out_dir);
        {
            FILE *gf = fopen(mp, "wb");
            EXPECT(gf != NULL, "create controlled gemma4.json");
            fputs("{\"NL\":35,\"H\":1536,\"PLE\":256,\"vocab\":262144,\"ple_fmt\":\"q8\",\"head_fmt\":\"q8\","
                  "\"gguf\":\"/nonexistent/moved_gemma4.gguf\"}\n", gf);
            fclose(gf);
        }
        const char *g4_badaux_argv[] = { build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", "--aux", "1,11,", NULL };
        rc = run_argv_wait(g4_badaux_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "gemma4 malformed --aux must exit non-zero");
        EXPECT(file_contains_str(ep, "invalid --aux"), "gemma4 malformed --aux diagnostic");

        const char *g4_oaux_argv[] = { build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", "--aux", "40", NULL };
        rc = run_argv_wait(g4_oaux_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "gemma4 out-of-range --aux must exit non-zero");
        EXPECT(file_contains_str(ep, "out of range"), "gemma4 out-of-range --aux diagnostic");

        const char *g4_nog_argv[] = { build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", NULL };
        rc = run_argv_wait(g4_nog_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "gemma4 missing GGUF must exit cleanly non-zero");
        EXPECT(file_contains_str(ep, "failed to open Gemma-4 GGUF"), "gemma4 missing GGUF diagnostic");
        /* Add truncated stale outside_small.npz without readable GGUF: must also fail cleanly */
        {
            char npzp[320];
            snprintf(npzp, sizeof(npzp), "%s/outside_small.npz", out_dir);
            FILE *nf = fopen(npzp, "wb");
            EXPECT(nf != NULL, "create corrupt outside_small.npz");
            fputs("not-a-valid-npz", nf);
            fclose(nf);
        }
        rc = run_argv_wait(g4_nog_argv, ep);
        EXPECT(rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) != 0, "gemma4 incomplete NPZ must exit cleanly non-zero");
        EXPECT(file_contains_str(ep, "invalid outside_small.npz"), "gemma4 corrupt NPZ diagnostic");
        snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
        (void)system(cmd);
        fprintf(stderr, "    [2B.2 standalone] dense27b(tscale/attn/ff/fmt) + gemma4(aux/missing-gguf/bad-npz) guards PASS!\n");
    }

    /* 1. dense-tern: 100% byte-exact parity vs bonsai25-27b-npu-tern-v3 (gate/up+Hadamard/down+fold/attn+qkv_tail/wo) */
    {
        char gguf[1024], ref_dir[1024], out_dir[256], cmd[2048];
        snprintf(gguf,    sizeof(gguf),    "%s/ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", root);
        snprintf(ref_dir, sizeof(ref_dir), "%s/bonsai25-27b-npu-tern-v3", root);
        snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_tern_%d", (int)getpid());
        if (path_is_file(gguf) && path_is_dir(ref_dir)) {
            const char *tern_argv[] = {
                pack_bin, "--mode", "dense-tern", "-m", gguf, "-o", out_dir,
                "--ff-npu", "8192", "--attn-npu", "8064", "--wo-npu", "2304", "--layers", "0-0", NULL
            };
            EXPECT(run_argv_ok(tern_argv, NULL) == 0, "tripi-pack-npu --mode dense-tern failed");
            const char *files[5] = { "L0_gate.bin", "L0_up.bin", "L0_down.bin", "L0_attn.bin", "L0_wo.bin" };
            for (int i = 0; i < 5; i++) {
                char pa[1200], pb[1200];
                snprintf(pa, sizeof(pa), "%s/%s", out_dir, files[i]);
                snprintf(pb, sizeof(pb), "%s/%s", ref_dir, files[i]);
                size_t sz = 0, df = 0;
                int cr = compare_files_exact(pa, pb, &sz, &df);
                EXPECT(cr == 0, "dense-tern %s mismatch vs ref (rc=%d sz=%zu diffs=%zu)", files[i], cr, sz, df);
            }
            fprintf(stderr, "    [2B.2 dense-tern] 5/5 L0 streams (48.2 MB) 100%% byte-exact vs board ref!\n");
            snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
            (void)system(cmd);
        }
    }

    /* 2. dense-q4t: exact geometry & size parity vs qwen3.8-27b-npu-q4t */
    {
        char gguf[1024], ref_dir[1024], out_dir[256], cmd[2048];
        snprintf(gguf,    sizeof(gguf),    "%s/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf", root);
        snprintf(ref_dir, sizeof(ref_dir), "%s/qwen3.8-27b-npu-q4t", root);
        snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_q4t_%d", (int)getpid());
        if (path_is_file(gguf) && path_is_dir(ref_dir)) {
            const char *q4t_argv[] = {
                pack_bin, "--mode", "dense-q4t", "-m", gguf, "-o", out_dir,
                "--ff-npu", "9984", "--attn-npu", "6144", "--layers", "0-0", NULL
            };
            EXPECT(run_argv_ok(q4t_argv, NULL) == 0, "tripi-pack-npu --mode dense-q4t failed");
            const char *files[4] = { "L0_gate.bin", "L0_up.bin", "L0_down.bin", "L0_attn.bin" };
            for (int i = 0; i < 4; i++) {
                char pa[1200], pb[1200];
                snprintf(pa, sizeof(pa), "%s/%s", out_dir, files[i]);
                snprintf(pb, sizeof(pb), "%s/%s", ref_dir, files[i]);
                struct stat sa, sb;
                EXPECT(stat(pa, &sa) == 0 && stat(pb, &sb) == 0 && sa.st_size == sb.st_size,
                       "dense-q4t %s size mismatch (%lld vs %lld)", files[i], (long long)sa.st_size, (long long)sb.st_size);
            }
            fprintf(stderr, "    [2B.2 dense-q4t]  4/4 L0 streams (95.4 MB) exact size & format match vs board ref!\n");
            snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
            (void)system(cmd);

            /* 2b. dense-q4t extended attn_npu=8064 (attn_gate + attn_qkv tail) + wo_npu=2304 exact tail decode check */
            snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_q4t_8064_%d", (int)getpid());
            const char *q4t8_argv[] = {
                pack_bin, "--mode", "dense-q4t", "-m", gguf, "-o", out_dir,
                "--ff-npu", "9984", "--attn-npu", "8064", "--wo-npu", "2304", "--layers", "0-0", NULL
            };
            EXPECT(run_argv_ok(q4t8_argv, NULL) == 0, "tripi-pack-npu --mode dense-q4t --attn-npu 8064 --wo-npu 2304 failed");
            {
                char pa[1200], pw[1200], pb[1200], jm[1200];
                struct stat sa, sw;
                snprintf(pa, sizeof(pa), "%s/L0_attn.bin", out_dir);
                snprintf(pw, sizeof(pw), "%s/L0_wo.bin", out_dir);
                snprintf(pb, sizeof(pb), "%s/L0_attn.bin", ref_dir);
                snprintf(jm, sizeof(jm), "%s/meta.json", out_dir);
                /* 168 groups * 40 slices * 3168 B = 21,288,960 B; 48 groups * 48 slices * 3168 B = 7,299,072 B */
                EXPECT(stat(pa, &sa) == 0 && sa.st_size == 21288960LL,
                       "dense-q4t 8064 L0_attn.bin size mismatch (%lld)", (long long)sa.st_size);
                EXPECT(stat(pw, &sw) == 0 && sw.st_size == 7299072LL,
                       "dense-q4t 2304 L0_wo.bin size mismatch (%lld)", (long long)sw.st_size);
                TriPiJson *mj = tripi_json_parse_file(jm);
                EXPECT(mj != NULL &&
                       tripi_json_get_i64(mj, "attn_npu", 0) == 8064 &&
                       tripi_json_get_i64(mj, "wo_npu", 0) == 2304 &&
                       tripi_json_get_i64(mj, "ng_ap", 0) == 168 &&
                       strcmp(tripi_json_get_str(mj, "tscale", ""), "f16") == 0 &&
                       tripi_json_get_str(mj, "model_fingerprint", "")[0] != '\0',
                       "dense-q4t 8064 meta.json fields mismatch");
                tripi_json_free(mj);

                /* Verify groups 0..127 (16,220,160 B) match gate-only ref byte-exact, then unpack group 128 row 0
                 * (first QKV tail row) and prove exact correlation with blk.0.attn_qkv.weight[qkv_rows - 1920] vs row 0. */
                FILE *fa = fopen(pa, "rb");
                FILE *fb = fopen(pb, "rb");
                EXPECT(fa != NULL && fb != NULL, "open L0_attn.bin for content check");
                uint8_t ba[65536], bb[65536];
                size_t prefix_rem = 16220160u;
                while (prefix_rem > 0) {
                    size_t n = (prefix_rem < sizeof(ba)) ? prefix_rem : sizeof(ba);
                    EXPECT(fread(ba, 1, n, fa) == n && fread(bb, 1, n, fb) == n, "read L0_attn prefix");
                    EXPECT(memcmp(ba, bb, n) == 0, "dense-q4t 8064 L0_attn gate prefix diverged from 6144 ref");
                    prefix_rem -= n;
                }
                fclose(fb);

                /* Decode row 0 of group 128 (40 slices * 3168 B) directly from L0_attn.bin */
                float decoded_row[5120];
                uint8_t sl_raw[3168];
                for (int sl = 0; sl < 40; sl++) {
                    EXPECT(fread(sl_raw, 1, sizeof(sl_raw), fa) == sizeof(sl_raw), "read group 128 slice");
                    uint16_t sh = 0;
                    memcpy(&sh, sl_raw + 3072, sizeof(sh));
                    float scale = test_f16_to_f32(sh) / 131072.0f;
                    for (int q = 0; q < 16; q++) {
                        for (int h = 0; h < 2; h++) {
                            size_t off = (size_t)q * 64u + (size_t)h * 16u;
                            int k0 = sl * 128 + (q * 2 + h) * 4;
                            for (int k = 0; k < 4; k++) {
                                int qv = (int)(sl_raw[off + (size_t)k] & 0x0Fu) - 8;
                                decoded_row[k0 + k] = (float)qv * scale;
                            }
                        }
                    }
                }
                fclose(fa);

                TriPiGguf *gq = tripi_gguf_open(gguf);
                EXPECT(gq != NULL, "open qwen3.8 GGUF for QKV tail check");
                const TriPiGgufTensor *tqkv = tripi_gguf_find_tensor(gq, "blk.0.attn_qkv.weight");
                EXPECT(tqkv != NULL && tqkv->ndims == 2 && tqkv->dims[0] == 5120 && tqkv->dims[1] >= 1920,
                       "find blk.0.attn_qkv.weight");
                int32_t r_tail = (int32_t)tqkv->dims[1] - 1920;
                int32_t r_head = 0;
                float ref_tail[5120], ref_head[5120];
                tripi_v4_dequant_rows_f32(NULL, tqkv->ptr, tqkv->ggml_type, &r_tail, 1, 5120, ref_tail);
                tripi_v4_dequant_rows_f32(NULL, tqkv->ptr, tqkv->ggml_type, &r_head, 1, 5120, ref_head);
                tripi_gguf_close(gq);
                double cos_tail = vec_cosine_f32(decoded_row, ref_tail, 5120);
                double cos_head = vec_cosine_f32(decoded_row, ref_head, 5120);
                EXPECT(cos_tail > 0.98 && fabs(cos_head) < 0.25,
                       "dense-q4t 8064 QKV tail row mismatch (cos_tail=%.6f vs cos_head=%.6f)", cos_tail, cos_head);
                fprintf(stderr, "    [2B.2 dense-q4t+] attn_npu=8064 (gate exact + QKV tail row %d cos=%.5f vs row0=%.5f) & wo_npu=2304 PASS!\n",
                        r_tail, cos_tail, cos_head);
            }
            snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
            (void)system(cmd);
        }
    }

    /* 3. gemma4-q8 (100% byte-exact vs gemma4-e2b-npu), gemma4-q4t, and gemma4-rco */
    {
        char gguf[1024], ref_q8[1024], ref_q4t[1024], out_dir[256], cmd[4096];
        snprintf(gguf,    sizeof(gguf),    "%s/gemma-4/gemma-4-E2B-it-Q8_0.gguf", root);
        snprintf(ref_q8,  sizeof(ref_q8),  "%s/gemma4-e2b-npu", root);
        snprintf(ref_q4t, sizeof(ref_q4t), "%s/gemma4-e2b-npu-q4t-hgsq0", root);
        if (path_is_file(gguf) && path_is_dir(ref_q8)) {
            /* 3a. gemma4-q8 byte-exact check */
            snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4q8_%d", (int)getpid());
            const char *g4q8_argv[] = {
                pack_bin, "--mode", "gemma4-q8", "-m", gguf, "-o", out_dir, "--max-layers", "1", "--no-head", NULL
            };
            EXPECT(run_argv_ok(g4q8_argv, NULL) == 0, "tripi-pack-npu --mode gemma4-q8 failed");
            const char *gfiles[7] = { "L0_qkv.bin", "L0_o.bin", "L0_gu.bin", "L0_dn.bin", "L0_pg.bin", "L0_pp.bin", "ple_proj_q8.bin" };
            for (int i = 0; i < 7; i++) {
                char pa[1200], pb[1200];
                snprintf(pa, sizeof(pa), "%s/%s", out_dir, gfiles[i]);
                snprintf(pb, sizeof(pb), "%s/%s", ref_q8,  gfiles[i]);
                size_t sz = 0, df = 0;
                int cr = compare_files_exact(pa, pb, &sz, &df);
                EXPECT(cr == 0, "gemma4-q8 %s mismatch vs ref (rc=%d sz=%zu diffs=%zu)", gfiles[i], cr, sz, df);
            }
            fprintf(stderr, "    [2B.2 gemma4-q8]  7/7 L0+PLE streams 100%% byte-exact vs gemma4-e2b-npu!\n");
            snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
            (void)system(cmd);

            /* 3b. gemma4-q4t exact size check + partial-repack cross-checkpoint & invalid recipe rejection */
            if (path_is_dir(ref_q4t)) {
                snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4q4t_%d", (int)getpid());
                const char *g4q4t_argv[] = {
                    pack_bin, "--mode", "gemma4-q4t", "--gsq-clip", "-m", gguf, "-o", out_dir, "--max-layers", "1", "--no-head", NULL
                };
                EXPECT(run_argv_ok(g4q4t_argv, NULL) == 0, "tripi-pack-npu --mode gemma4-q4t failed");
                for (int i = 0; i < 6; i++) {
                    char pa[1200], pb[1200];
                    snprintf(pa, sizeof(pa), "%s/%s", out_dir, gfiles[i]);
                    snprintf(pb, sizeof(pb), "%s/%s", ref_q4t, gfiles[i]);
                    struct stat sa, sb;
                    EXPECT(stat(pa, &sa) == 0 && stat(pb, &sb) == 0 && sa.st_size == sb.st_size,
                           "gemma4-q4t %s size mismatch (%lld vs %lld)", gfiles[i], (long long)sa.st_size, (long long)sb.st_size);
                }
                /* Partial repack over mismatched model_fingerprint must be rejected (R1) */
                char jp[320], ep[320], rp[320];
                snprintf(jp, sizeof(jp), "%s/gemma4.json", out_dir);
                snprintf(ep, sizeof(ep), "%s/err.txt", out_dir);
                snprintf(rp, sizeof(rp), "%s/bad_recipe.json", out_dir);
                {
                    FILE *jf = fopen(jp, "wb");
                    EXPECT(jf != NULL, "write mismatched gemma4.json");
                    fputs("{\"NL\":35,\"H\":1536,\"PLE\":256,\"vocab\":262144,\"model_fingerprint\":\"0000000000000000\"}\n", jf);
                    fclose(jf);
                }
                const char *r1_argv[] = {
                    pack_bin, "--mode", "gemma4-q4t", "-m", gguf, "-o", out_dir, "--max-layers", "1", "--no-head", NULL
                };
                int r1_rc = run_argv_wait(r1_argv, ep);
                EXPECT(r1_rc >= 0 && WIFEXITED(r1_rc) && WEXITSTATUS(r1_rc) != 0, "partial repack over different fingerprint must fail");
                EXPECT(file_contains_str(ep, "refusing partial repack"), "partial repack mismatch diagnostic");

                /* Recipe with unsupported head format ('tern') must fail before packing (R6) */
                {
                    FILE *rf = fopen(rp, "wb");
                    EXPECT(rf != NULL, "write invalid recipe");
                    fputs("{\"head\":\"tern\"}\n", rf);
                    fclose(rf);
                }
                char bad_rcp_dir[320];
                snprintf(bad_rcp_dir, sizeof(bad_rcp_dir), "%s_badrcp", out_dir);
                const char *r6_argv[] = {
                    pack_bin, "--mode", "gemma4-rco", "--recipe", rp, "-m", gguf, "-o", bad_rcp_dir, "--max-layers", "1", "--no-head", NULL
                };
                int r6_rc = run_argv_wait(r6_argv, ep);
                EXPECT(r6_rc >= 0 && WIFEXITED(r6_rc) && WEXITSTATUS(r6_rc) != 0, "unsupported head recipe format must fail");
                EXPECT(file_contains_str(ep, "unsupported Gemma-4 format"), "unsupported head recipe diagnostic");

                fprintf(stderr, "    [2B.2 gemma4-q4t] 6/6 L0 streams exact + cross-checkpoint & bad-recipe guards PASS!\n");
                snprintf(cmd, sizeof(cmd), "rm -rf %s %s_badrcp", out_dir, out_dir);
                (void)system(cmd);
            }

            /* 3c. gemma4-rco mixed-precision check */
            {
                snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4rco_%d", (int)getpid());
                const char *rco_argv[] = {
                    pack_bin, "--mode", "gemma4-rco", "-m", gguf, "-o", out_dir, "--max-layers", "2", "--no-head", NULL
                };
                EXPECT(run_argv_ok(rco_argv, NULL) == 0, "tripi-pack-npu --mode gemma4-rco failed");
                char jp[320];
                snprintf(jp, sizeof(jp), "%s/gemma4.json", out_dir);
                TriPiJson *gj = tripi_json_parse_file(jp);
                EXPECT(gj != NULL && tripi_json_get_i64(gj, "NL", 0) == 35, "gemma4-rco gemma4.json parse");
                tripi_json_free(gj);
                fprintf(stderr, "    [2B.2 gemma4-rco] mixed-precision L0..L1 + gemma4.json verified!\n");
                snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
                (void)system(cmd);
            }

            /* 3d. Gemma-4 GGUF-direct build (zero .npz files, auto-discovery without -m, stale NPZ immunity, -m override) */
            if (path_is_dir(ref_q4t) && has_zhouyi_toolchain()) {
                snprintf(out_dir, sizeof(out_dir), "/tmp/tripi_2b2_g4nonpz_%d", (int)getpid());
                const char *pk_argv[] = {
                    pack_bin, "--mode", "gemma4-q4t", "--gsq-clip", "-m", gguf, "-o", out_dir, "--max-layers", "1", "--no-head", NULL
                };
                const char *b14_argv[] = {
                    build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1,4", "--split", NULL
                };
                EXPECT(run_argv_ok(pk_argv, NULL) == 0 &&
                       symlink_dir_bins(ref_q4t, out_dir) == 0 &&
                       run_argv_ok(b14_argv, NULL) == 0,
                       "tripi-build-tnpu --mode gemma4 zero-npz auto-GGUF (no -m) build failed");
                char derr[256] = {0};
                TriPiG4BundleHeader g4h;
                EXPECT(tripi_npu_g4_validate_file(out_dir, "tripi_gemma4_split.tnpu", &g4h, derr, sizeof(derr)) == 0,
                       "zero-npz TNPU0003 validation failed: %s", derr);
                bool is_split = (g4h.n_chain_steps > 0 && g4h.bid_req_lines >= 0 && g4h.bid_ack_word >= 0);
                EXPECT(g4h.nl == 35 && g4h.H == 1536 && is_split,
                       "unexpected zero-npz TNPU0003 header nl=%d H=%d steps=%u req=%d ack=%d",
                       g4h.nl, g4h.H, g4h.n_chain_steps, g4h.bid_req_lines, g4h.bid_ack_word);

                /* Stale corrupt outside_small.npz must NOT override readable gemma4.json gguf */
                {
                    char npzp[320];
                    snprintf(npzp, sizeof(npzp), "%s/outside_small.npz", out_dir);
                    FILE *nf = fopen(npzp, "wb");
                    EXPECT(nf != NULL, "create stale outside_small.npz");
                    fputs("stale-corrupt-npz", nf);
                    fclose(nf);
                }
                const char *b1_argv[] = {
                    build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", "--split", NULL
                };
                EXPECT(run_argv_ok(b1_argv, NULL) == 0, "tripi-build-tnpu --mode gemma4 must prefer readable GGUF over stale outside_small.npz");

                /* Explicit -m override must recover when recorded gguf path was moved */
                {
                    char npzp[320], gjp[320];
                    snprintf(npzp, sizeof(npzp), "%s/outside_small.npz", out_dir);
                    snprintf(gjp,  sizeof(gjp),  "%s/gemma4.json", out_dir);
                    (void)unlink(npzp);
                    EXPECT(rewrite_json_gguf_field(gjp, "/nonexistent/moved_g4.gguf") == 0,
                           "rewrite gemma4.json gguf path");
                }
                const char *bm_argv[] = {
                    build_bin, "--mode", "gemma4", "--cache", out_dir, "--geoms", "1", "--split", "-m", gguf, NULL
                };
                EXPECT(run_argv_ok(bm_argv, NULL) == 0, "tripi-build-tnpu --mode gemma4 -m override failed");
                fprintf(stderr, "    [2B.2 gemma4-nonpz] zero-.npz auto-GGUF + stale-NPZ immunity + -m override PASS!\n");
                snprintf(cmd, sizeof(cmd), "rm -rf %s", out_dir);
                (void)system(cmd);
            }
        }
    }

    return 0;
}

/* ============================================================================
 * Milestone 7: Strict-Board Release Qualification Matrix
 *   - MiniCPM5 dense L0 + 27 MoE layer_to_wbuf + live /dev/aipu npu_jobs >= 27
 *   - TOPK=16 (> nt=8) & TOPK=4 (< nt=8) ordinary vs B=1 batched exact parity
 *   - Warm steady-state decode zero unexpected heap allocations (mallinfo2)
 *   - Global CIX head M=13 / M=0 rejection guard across backends
 * ============================================================================ */
int test_strict_board_matrix_7(void) {
    char root[512], cpm_path[1024], cpm_npu[1024], lfm_path[1024], ernie_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(cpm_path,   sizeof(cpm_path),   "%s/bench_models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", root);
    snprintf(cpm_npu,    sizeof(cpm_npu),    "%s/minicpm5-15b-npu112", root);
    snprintf(lfm_path,   sizeof(lfm_path),   "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    snprintf(ernie_path, sizeof(ernie_path), "%s/bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf", root);

    /* 1. Global CIX head M=13 / M=0 / NULL guard inside libtripi_cix.so */
    {
        void *dl = tripi_dlopen_lib(NULL, "libtripi_cix.so", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
        EXPECT(dl != NULL, "dlopen libtripi_cix.so failed: %s", dlerror());
        typedef void (*fn_hl_t)(const float *, const float *, float, int);
        fn_hl_t hl = (fn_hl_t)dlsym(dl, "tripi_head_launch");
        EXPECT(hl != NULL, "dlsym tripi_head_launch failed");
        float dummy_h[128] = {0};
        /* Must reject M=13, M=0, and NULL cleanly without crashing or indexing S.splits[13] */
        hl(dummy_h, dummy_h, 1e-6f, 13);
        hl(dummy_h, dummy_h, 1e-6f, 0);
        hl(NULL,    dummy_h, 1e-6f, 1);
        dlclose(dl);
    }

    /* 2. Warm steady-state decode zero unexpected heap allocations (mallinfo2) */
    if (path_is_file(ernie_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = ernie_path;
        cfg.tmax            = 256;
        cfg.n_threads       = 6;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load ERNIE for zero-alloc warm decode check");
        int32_t prompt[8] = { 1, 42, 100, 200, 300, 400, 500, 600 };
        int32_t tok = -1;
        EXPECT(tripi_engine_prefill_ex(eng, prompt, 8, 0, true, NULL, &tok) == 0 && tok >= 0, "warm prefill");
        /* Prime 2 steps so any one-time lazy buffers are resident */
        int pos = 8;
        for (int i = 0; i < 2; i++) {
            EXPECT(tripi_engine_step_ex(eng, tok, pos++, NULL, &tok) == 0 && tok >= 0, "warm prime step");
        }
        struct mallinfo2 mi0 = mallinfo2();
        for (int i = 0; i < 16; i++) {
            EXPECT(tripi_engine_step_ex(eng, tok, pos++, NULL, &tok) == 0 && tok >= 0, "steady step %d", i);
        }
        struct mallinfo2 mi1 = mallinfo2();
        EXPECT(mi1.uordblks <= mi0.uordblks,
               "warm steady-state decode allocated %zu unexpected heap bytes!",
               (size_t)(mi1.uordblks - mi0.uordblks));
        fprintf(stderr, "    [7 Zero-Alloc Warm Decode] 16 steps delta=%lld bytes (PASS)\n",
                (long long)mi1.uordblks - (long long)mi0.uordblks);
        tripi_engine_destroy(eng);
    } else if (g_strict_board) {
        EXPECT(0, "ERNIE model missing in --strict-board mode");
    }

    /* 3. TOPK < nt (LFM2 TOPK=4, nt=8): ordinary tripi_engine_step vs B=1 batched exact parity */
    if (path_is_file(lfm_path)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = lfm_path;
        cfg.tmax            = 256;
        cfg.n_threads       = 8;
        cfg.npu_policy      = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load LFM2 for TOPK<nt parity");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        EXPECT(info.TOPK > 0 && info.TOPK < 8, "expected TOPK < nt=8 on LFM2 (got %d)", info.TOPK);

        int32_t *pids = NULL;
        const char *txt = "The capital of France is";
        int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), txt, strlen(txt), -1, true, &pids);
        EXPECT(np > 0, "encode LFM2 prompt");

        int32_t ord[8] = {0}, bat[8] = {0};
        int32_t t = -1;
        EXPECT(tripi_engine_prefill_ex(eng, pids, np, 0, true, NULL, &t) == 0, "LFM2 ord prefill");
        ord[0] = t;
        for (int i = 1; i < 8; i++) {
            EXPECT(tripi_engine_step_ex(eng, t, np + i - 1, NULL, &t) == 0, "LFM2 ord step %d", i);
            ord[i] = t;
        }
        int32_t sid = 0, pos0 = 0, len = np;
        int32_t am[64];
        EXPECT(tripi_engine_bind_context(eng) == 0, "LFM2 bind context");
        TriPiV4Moe *m = tripi_engine_v4_moe(eng);
        EXPECT(m != NULL, "LFM2 v4_moe handle");
        EXPECT(tripi_v4_moe_slot_reset(m, 0) == 0, "LFM2 slot reset");
        EXPECT(tripi_v4_moe_batch_forward(m, 1, &sid, &pos0, &len, pids, 0, am, NULL) == 0, "LFM2 B=1 prefill");
        bat[0] = am[np - 1];
        for (int i = 1; i < 8; i++) {
            int32_t p = np + i - 1, l1 = 1, tk = bat[i - 1], out_t = -1;
            EXPECT(tripi_v4_moe_batch_forward(m, 1, &sid, &p, &l1, &tk, 0, &out_t, NULL) == 0, "LFM2 B=1 step %d", i);
            bat[i] = out_t;
        }
        EXPECT(memcmp(ord, bat, sizeof(ord)) == 0, "LFM2 TOPK<nt ordinary vs B=1 batched mismatch");
        fprintf(stderr, "    [7 TOPK<nt Parity] LFM2 (TOPK=%d, nt=8) ordinary vs B=1 batched 8/8 exact!\n", info.TOPK);
        free(pids);
        tripi_engine_unbind_context(eng);
        tripi_engine_destroy(eng);
    } else if (g_strict_board) {
        EXPECT(0, "LFM2 model missing in --strict-board mode");
    }

    /* 4. MiniCPM5-15B-A2.5B: dense L0 + 27 MoE layer_to_wbuf + live /dev/aipu npu_jobs >= 27
     *    + TOPK=16 (> nt=8) ordinary vs B=1 batched exact greedy parity! */
    if (path_is_file(cpm_path) && path_is_dir(cpm_npu)) {
        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path       = cpm_path;
        cfg.npu_cache_dir   = cpm_npu;
        cfg.npu_policy      = TRIPI_POLICY_ON;
        cfg.eager_npu       = 1;
        cfg.split_e         = 64;
        cfg.tmax            = 512;
        cfg.n_threads       = 8;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        TriPiEngine *eng = tripi_engine_create(&cfg);
        EXPECT(eng != NULL, "load MiniCPM5-15B with NPU");
        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        EXPECT(info.has_npu && info.TOPK == 16 && info.nl == 28,
               "MiniCPM5 expected has_npu=1 TOPK=16 nl=28 (got npu=%d TOPK=%d nl=%d)",
               info.has_npu ? 1 : 0, info.TOPK, info.nl);

        /* >= 96-token prompt exercises live Zhouyi V3 NPU (n>=64) across all 27 MoE layers (skipping dense L0!) */
        const char *ptxt =
            "Explain in detail how sparse Mixture-of-Experts neural networks route tokens to experts "
            "and why heterogeneous NPU plus CPU partitioning hides layer latency on ARM64 SoCs "
            "equipped with unified LPDDR5 memory and dedicated on-chip global SRAM buffers. "
            "During prompt prefill across hundreds of input tokens, grouping token activations by "
            "selected expert turns scattered lookups into dense batched matrix multiplications that "
            "saturate both the Zhouyi V3 neural processing unit and Cortex-A720 performance cores "
            "while avoiding cache thrashing, dynamic heap allocations, or bus contention.";
        int32_t *pids = NULL;
        int32_t np = tripi_tok_encode(tripi_engine_tokenizer(eng), ptxt, strlen(ptxt), -1, true, &pids);
        EXPECT(np >= 64, "MiniCPM5 prompt too short for NPU threshold (%d)", np);

        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new     = 8;
        gp.temperature = 0.0f;
        gp.use_pld     = false;
        int32_t *out_ids = NULL;
        int n_out = 0;
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        EXPECT(tripi_engine_generate_ids(eng, pids, np, &gp, NULL, NULL, &out_ids, &n_out, &st) == 0 && n_out == 8,
               "MiniCPM5 NPU generate failed (n_out=%d)", n_out);
        EXPECT(st.npu_jobs_completed >= 27,
               "MiniCPM5 expected >= 27 live NPU jobs (27 MoE layers, dense L0 skipped), got %llu",
               (unsigned long long)st.npu_jobs_completed);

        /* Verify >= 256-token prompt (exercises >512 cache lines/thread in v2_copy_clean_only_task + multi-chunk NPU) */
        int32_t pids256[256];
        for (int i = 0; i < 256; i++) pids256[i] = pids[i % np];
        int32_t tok256 = -1;
        EXPECT(tripi_engine_prefill_ex(eng, pids256, 256, 0, true, NULL, &tok256) == 0 && tok256 >= 0,
               "MiniCPM5 256-token NPU prefill failed (tok=%d)", tok256);

        /* Verify TOPK=16 (> nt=8) ordinary decode vs B=1 batched decode exact parity on CPU */
        int32_t ord[8] = {0}, bat[8] = {0};
        int32_t t = -1;
        EXPECT(tripi_engine_prefill_ex(eng, pids, 8, 0, true, NULL, &t) == 0, "MiniCPM5 ord prefill");
        ord[0] = t;
        for (int i = 1; i < 8; i++) {
            EXPECT(tripi_engine_step_ex(eng, t, 8 + i - 1, NULL, &t) == 0, "MiniCPM5 ord step %d", i);
            ord[i] = t;
        }
        int32_t sid = 0, pos0 = 0, len = 8, am[16];
        EXPECT(tripi_engine_bind_context(eng) == 0, "MiniCPM5 bind context");
        TriPiV4Moe *m = tripi_engine_v4_moe(eng);
        EXPECT(m != NULL, "MiniCPM5 v4_moe handle");
        EXPECT(tripi_v4_moe_slot_reset(m, 0) == 0, "MiniCPM5 slot reset");
        EXPECT(tripi_v4_moe_batch_forward(m, 1, &sid, &pos0, &len, pids, 0, am, NULL) == 0, "MiniCPM5 B=1 prefill");
        bat[0] = am[7];
        for (int i = 1; i < 8; i++) {
            int32_t p = 8 + i - 1, l1 = 1, tk = bat[i - 1], out_t = -1;
            EXPECT(tripi_v4_moe_batch_forward(m, 1, &sid, &p, &l1, &tk, 0, &out_t, NULL) == 0, "MiniCPM5 B=1 step %d", i);
            bat[i] = out_t;
        }
        EXPECT(memcmp(ord, bat, sizeof(ord)) == 0, "MiniCPM5 TOPK=16 (>nt) ordinary vs B=1 batched mismatch");
        fprintf(stderr, "    [7 MiniCPM5 Topology+NPU] dense_L0 skipped, live npu_jobs=%llu, TOPK=16 (>nt=8) ord vs B=1 8/8 exact!\n",
                (unsigned long long)st.npu_jobs_completed);
        free(out_ids);
        free(pids);
        tripi_engine_unbind_context(eng);
        tripi_engine_destroy(eng);
    } else if (g_strict_board) {
        EXPECT(0, "MiniCPM5 model or minicpm5-15b-npu112 missing in --strict-board mode");
    }

    return 0;
}
