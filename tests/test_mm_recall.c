/*
 * test_mm_recall.c - Multimodal vision/VPU, MongrelDB recall, and A520 affinity tests.
 */
#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tripi_affinity.h"
#include "tripi_engine_c.h"
#include "tripi_gguf.h"
#include "tripi_mm.h"
#include "tripi_paths.h"
#include "tripi_recall_plan.h"
#include "tripi_vpu.h"
#include "tripi_version.h"
#include "test_harness.h"

/* ============================================================================
 * 6. Cortex-A520 MongrelDB v0.71.0 Recall Store Test
 * ============================================================================ */
int test_recall_mongreldb(void) {
    char db_dir[] = "/tmp/tripi_ctest_recall_XXXXXX";
    if (!mkdtemp(db_dir)) return -1;

    TriPiRecallStore *rs = tripi_recall_store_open(db_dir, NULL, NULL, true);
    if (!rs) {
        fprintf(stderr, "  [SKIP] libmongreldb.so not present, skipping recall test\n");
        rmdir(db_dir);
        g_skip++;
        return 0;
    }

    char binfo[512];
    EXPECT(tripi_recall_store_build_info(rs, binfo, sizeof(binfo)) == 0, "mongreldb_build_info() available");
    EXPECT(strstr(binfo, TRIPI_MONGRELDB_VERSION) != NULL,
           "loaded libmongreldb.so version mismatch: want %s, got %s", TRIPI_MONGRELDB_VERSION, binfo);

    const char *doc =
        "Section 1: The CIX P1 SoC pairs a Zhouyi V3 NPU with 8x Cortex-A720 and 4x Cortex-A520 cores.\n"
        "The secret calibration identifier is cal_token_88421 for SMMU ping-pong validation.\n\n"
        "Section 2: Mali-G720 Valhall executes the parallel LM head slice via Vulkan compute.\n";
    int n_ing = tripi_recall_store_ingest(rs, "design.md", doc, strlen(doc), NULL, NULL, 200, 40);
    EXPECT(n_ing >= 1, "ingest chunks >= 1 (got %d)", n_ing);
    EXPECT(tripi_recall_store_chunk_count(rs) == (uint64_t)n_ing, "table count matches");

    TriPiRecallHit *hits = NULL;
    int nh = 0;
    const char *q1 = "What is cal_token_88421 used for?";
    EXPECT(tripi_recall_store_query(rs, q1, strlen(q1), 2, true, &hits, &nh) == 0 && nh >= 1,
           "FM-index query returned hits");
    EXPECT(strstr(hits[0].text, "cal_token_88421") != NULL, "FM-index hit contains exact token");
    tripi_recall_hits_free(hits, nh);

    const char *q2 = "Mali-G720 Vulkan LM head";
    EXPECT(tripi_recall_store_query(rs, q2, strlen(q2), 2, false, &hits, &nh) == 0 && nh >= 1,
           "Sparse BM25 query returned hits");
    EXPECT(strstr(hits[0].text, "Mali-G720") != NULL, "Sparse hit contains Mali-G720");
    tripi_recall_hits_free(hits, nh);

    /* Opt-in MongrelDB 0.71.0 in-engine BM25 fusion (MDB_INDEX_BM25 + mongreldb_table_search_v2) */
    EXPECT(tripi_recall_store_has_bm25_index(rs), "MongrelDB 0.71.0 store must expose bm25_idx");
    EXPECT(!tripi_recall_store_bm25_enabled(rs), "opt-in BM25 must default to OFF");
    EXPECT(tripi_recall_store_set_bm25(rs, true) == 0 && tripi_recall_store_bm25_enabled(rs),
           "enabling opt-in BM25 on MongrelDB 0.71.0 store must succeed");
    hits = NULL; nh = 0;
    EXPECT(tripi_recall_store_query(rs, q2, strlen(q2), 2, false, &hits, &nh) == 0 && nh >= 1,
           "Opt-in BM25 + Sparse RRF query returned hits");
    EXPECT(strstr(hits[0].text, "Mali-G720") != NULL, "Opt-in BM25 hit contains Mali-G720");
    tripi_recall_hits_free(hits, nh);
    EXPECT(tripi_recall_store_set_bm25(rs, false) == 0 && !tripi_recall_store_bm25_enabled(rs),
           "disabling opt-in BM25 must succeed");

    tripi_recall_store_close(rs);
    /* Cleanup temp dir */
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", db_dir);
    (void)system(cmd);
    return 0;
}

/* Helper: build a synthetic solid-color P6 PPM image in memory (works for arbitrary odd dimensions!) */
static uint8_t *make_ppm_solid(int w, int h, uint8_t r, uint8_t g, uint8_t b, size_t *out_len) {
    char hdr[64];
    int hl = snprintf(hdr, sizeof(hdr), "P6\n%d %d\n255\n", w, h);
    size_t body = (size_t)w * (size_t)h * 3u;
    uint8_t *buf = (uint8_t *)malloc((size_t)hl + body);
    if (!buf) return NULL;
    memcpy(buf, hdr, (size_t)hl);
    uint8_t *p = buf + hl;
    for (int i = 0; i < w * h; i++) {
        p[i * 3 + 0] = r;
        p[i * 3 + 1] = g;
        p[i * 3 + 2] = b;
    }
    *out_len = (size_t)hl + body;
    return buf;
}

static void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v);
}

/* Milestone 5: Pure-C Multimodal Vision (stb_image + Gemma4V/Qwen3VL + Mali GPU + LRU cache),
 * Scoped Container Demuxers (Annex-B, IVF, nonfragmented unencrypted MP4), and
 * Pipelined Linlon VPU DMA-BUF State Machine (acquire/release/sync error/crop/EOS/res-change). */
int test_mm_vision_vpu_5(void) {
    char err[256];
    err[0] = '\0';

    /* 1. Demuxer & malformed input containment tests (always run) */
    {
        TriPiVideoStream vs;
        const uint8_t bad_ivf[32] = { 'B', 'A', 'D', '!' };
        EXPECT(tripi_mm_demux_ivf(bad_ivf, sizeof(bad_ivf), &vs, err, sizeof(err)) < 0, "reject bad IVF magic");

        /* Valid synthetic IVF (AV01, 160x120, 2 frames) */
        uint8_t good_ivf[32 + 12 + 4 + 12 + 6];
        memset(good_ivf, 0, sizeof(good_ivf));
        memcpy(good_ivf, "DKIF", 4);
        good_ivf[6] = 32;
        memcpy(good_ivf + 8, "AV01", 4);
        good_ivf[12] = 160; good_ivf[14] = 120;
        good_ivf[16] = 30;  good_ivf[20] = 1;
        good_ivf[32] = 4; good_ivf[36] = 0; /* frame 0: 4B, pts=0 */
        good_ivf[44] = 0x12; good_ivf[45] = 0x00; good_ivf[46] = 0x0A; good_ivf[47] = 0x01;
        good_ivf[48] = 6; good_ivf[52] = 1; /* frame 1: 6B, pts=1 (33333us) */
        EXPECT(tripi_mm_demux_ivf(good_ivf, sizeof(good_ivf), &vs, err, sizeof(err)) == 0, "parse valid IVF");
        EXPECT(vs.n_aus == 2 && vs.codec_fourcc == TRIPI_VPU_CODEC_AV1 && vs.width == 160 && vs.height == 120,
               "IVF metadata mismatch");
        EXPECT(vs.au_pts_us[0] == 0 && vs.au_pts_us[1] >= 33000 && vs.au_pts_us[1] <= 34000, "IVF PTS check");
        tripi_mm_video_stream_free(&vs);

        /* Truncated IVF frame rejected cleanly */
        EXPECT(tripi_mm_demux_ivf(good_ivf, sizeof(good_ivf) - 2u, &vs, err, sizeof(err)) < 0, "reject truncated IVF");

        /* Valid synthetic Annex-B H.264 (SPS + PPS + IDR + P-slice -> 2 AUs) */
        const uint8_t ab_h264[] = {
            0,0,0,1, 0x67, 0x42, 0x00, 0x1e, /* SPS */
            0,0,0,1, 0x68, 0xce, 0x38, 0x80, /* PPS */
            0,0,0,1, 0x65, 0x88, 0x84, 0x00, /* IDR */
            0,0,0,1, 0x41, 0x9a, 0x24, 0x00  /* P-slice */
        };
        EXPECT(tripi_mm_demux_annexb(ab_h264, sizeof(ab_h264), TRIPI_VPU_CODEC_H264, 320, 240, &vs, err, sizeof(err)) == 0,
               "parse Annex-B H264");
        EXPECT(vs.n_aus == 2 && vs.au_keyframe[0] == 1 && vs.au_keyframe[1] == 0, "Annex-B H264 AU split");
        tripi_mm_video_stream_free(&vs);

        /* Fragmented MP4 (ftyp + moov(mvex)) rejected cleanly with -ENOTSUP */
        uint8_t frag_mp4[40];
        memset(frag_mp4, 0, sizeof(frag_mp4));
        put_be32(frag_mp4 + 0, 16); memcpy(frag_mp4 + 4, "ftyp", 4); memcpy(frag_mp4 + 8, "isom", 4);
        put_be32(frag_mp4 + 16, 24); memcpy(frag_mp4 + 20, "moov", 4);
        put_be32(frag_mp4 + 24, 16); memcpy(frag_mp4 + 28, "mvex", 4);
        EXPECT(tripi_mm_demux_mp4(frag_mp4, sizeof(frag_mp4), &vs, err, sizeof(err)) == -ENOTSUP,
               "reject fragmented MP4");

        /* Encrypted MP4 (ftyp + moov(pssh)) rejected cleanly with -ENOTSUP */
        uint8_t enc_mp4[40];
        memcpy(enc_mp4, frag_mp4, sizeof(enc_mp4));
        memcpy(enc_mp4 + 28, "pssh", 4);
        EXPECT(tripi_mm_demux_mp4(enc_mp4, sizeof(enc_mp4), &vs, err, sizeof(err)) == -ENOTSUP,
               "reject encrypted MP4");

        /* DMA-BUF sync error propagation + crop/color conversion test on synthetic frame */
        uint8_t synth_rgbm[3][16 * 16];
        memset(synth_rgbm[0], 255, sizeof(synth_rgbm[0]));
        memset(synth_rgbm[1], 0,   sizeof(synth_rgbm[1]));
        memset(synth_rgbm[2], 0,   sizeof(synth_rgbm[2]));
        /* Paint top-left 4x4 green outside crop rect [4,4,8,8] to verify crop is honored! */
        for (int y = 0; y < 4; y++) {
            for (int x = 0; x < 16; x++) {
                synth_rgbm[0][y * 16 + x] = 0;
                synth_rgbm[1][y * 16 + x] = 255;
            }
        }
        TriPiVpuFrame fr;
        memset(&fr, 0, sizeof(fr));
        fr.pixfmt = TRIPI_VPU_FMT_RGBM;
        fr.width = 16; fr.height = 16; fr.num_planes = 3;
        fr.crop_x = 4; fr.crop_y = 4; fr.crop_w = 8; fr.crop_h = 8;
        for (int p = 0; p < 3; p++) {
            fr.dmabuf_fd[p] = -1;
            fr.stride[p]    = 16;
            fr.plane_va[p]  = synth_rgbm[p];
        }
        float mean[3] = { 0.5f, 0.5f, 0.5f }, stdv[3] = { 0.5f, 0.5f, 0.5f };
        float chw[3 * 8 * 8];
        EXPECT(tripi_vpu_frame_to_chw_f32(&fr, chw, 8, 8, mean, stdv) == 0, "RGBM cropped frame_to_chw_f32");
        EXPECT(fabsf(chw[0] - 1.0f) < 1e-3f && fabsf(chw[64] - (-1.0f)) < 1e-3f,
               "RGBM crop ignored green border (R=%.3f G=%.3f)", chw[0], chw[64]);

        /* Invalid dmabuf_fd must propagate error cleanly rather than silently succeeding */
        fr.dmabuf_fd[0] = 99999;
        EXPECT(tripi_vpu_frame_to_chw_f32(&fr, chw, 8, 8, mean, stdv) < 0,
               "dmabuf_sync error must propagate from tripi_vpu_frame_to_chw_f32");
    }

    /* 2. Live Board Multimodal Vision (Gemma-4V + Qwen3VL + Mali-G720 + Odd Image + Cache + Interleave + VQA) */
    char mroot[512], g4_mm[1024], g4_gguf[1024], g4_cache[1024], q4_mm[1024];
    resolve_models_root(mroot, sizeof(mroot));
    snprintf(g4_mm,    sizeof(g4_mm),    "%s/gemma-4/mmproj-gemma-4-E2B-it-BF16.gguf", mroot);
    snprintf(g4_gguf,  sizeof(g4_gguf),  "%s/gemma-4/gemma-4-E2B-it-Q8_0.gguf", mroot);
    snprintf(g4_cache, sizeof(g4_cache), "%s/gemma4-e2b-npu-q4t-hgsq0", mroot);
    snprintf(q4_mm,    sizeof(q4_mm),    "%s/bench_models/qwen4-gsq-rco/mmproj-Qwen4-35B-A3B-BF16.gguf", mroot);

    struct stat st_mm;
    if (stat(g4_mm, &st_mm) != 0) {
        g_skip++;
        return 0;
    }

    TriPiMmContext *mm = tripi_mm_open(g4_mm, NULL, NULL, -1, "/dev/video0", 8, 0.24f, 1, 240, err, sizeof(err));
    EXPECT(mm != NULL, "tripi_mm_open Gemma-4V failed: %s", err);
    TriPiMmInfo mmi;
    tripi_mm_info(mm, &mmi);
    EXPECT(mmi.arch == 1 && mmi.proj_dim == 1536 && mmi.patch_size == 16 && mmi.n_merge == 3,
           "Gemma-4V metadata arch=%d proj_dim=%d ps=%d merge=%d",
           mmi.arch, mmi.proj_dim, mmi.patch_size, mmi.n_merge);

    /* 2a. Corrupt image header rejection */
    const uint8_t bad_png[12] = { 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 1 };
    TriPiMmEncodeResult eres;
    EXPECT(tripi_mm_encode_image_bytes(mm, bad_png, sizeof(bad_png), 240, 240, &eres, err, sizeof(err)) < 0,
           "reject corrupt PNG header");

    /* 2b. Odd image size (137x91 PPM) -> aligned multiple of 48 (240x240 -> 25 visual tokens) + LRU cache hit */
    size_t red_len = 0, blue_len = 0;
    uint8_t *red_ppm  = make_ppm_solid(137, 91, 235, 20, 20, &red_len);
    uint8_t *blue_ppm = make_ppm_solid(113, 79, 20, 40, 235, &blue_len);
    EXPECT(red_ppm != NULL && blue_ppm != NULL, "alloc odd synthetic PPM images");

    EXPECT(tripi_mm_encode_image_bytes(mm, red_ppm, red_len, 240, 240, &eres, err, sizeof(err)) == 0,
           "encode odd 137x91 red PPM: %s", err);
    EXPECT(eres.n_tokens == 25 && eres.proj_dim == 1536 && (eres.img_w % 48) == 0 && (eres.img_h % 48) == 0 && !eres.cache_hit,
           "odd image aligned grid & cold cache (tok=%d %dx%d hit=%d)", eres.n_tokens, eres.img_w, eres.img_h, eres.cache_hit);
    double sum_abs = 0.0;
    for (int i = 0; i < eres.n_tokens * eres.proj_dim; i++) {
        EXPECT(isfinite(eres.embeds[i]), "non-finite Gemma-4V visual embedding at %d", i);
        sum_abs += fabs((double)eres.embeds[i]);
    }
    EXPECT(sum_abs > 10.0, "Gemma-4V embeddings non-zero");
    double enc_ms_cold = eres.encode_ms;
    tripi_mm_encode_result_free(&eres);

    /* Repeat identical image -> must hit LRU cache! */
    EXPECT(tripi_mm_encode_image_bytes(mm, red_ppm, red_len, 240, 240, &eres, err, sizeof(err)) == 0 && eres.cache_hit,
           "second identical image must hit LRU cache");
    tripi_mm_encode_result_free(&eres);

    /* Write odd red + blue PPMs to /tmp for interleaved OpenAI message + Gemma-4 VQA test */
    char red_path[128], blue_path[128];
    snprintf(red_path,  sizeof(red_path),  "/tmp/tripi_mm_red_%d.ppm",  (int)getpid());
    snprintf(blue_path, sizeof(blue_path), "/tmp/tripi_mm_blue_%d.ppm", (int)getpid());
    {
        FILE *f1 = fopen(red_path,  "wb"); EXPECT(f1 != NULL, "write red ppm");
        fwrite(red_ppm, 1, red_len, f1); fclose(f1);
        FILE *f2 = fopen(blue_path, "wb"); EXPECT(f2 != NULL, "write blue ppm");
        fwrite(blue_ppm, 1, blue_len, f2); fclose(f2);
    }

    /* 2c. Interleaved text/image/text/image/text order + context bound check + Gemma-4 live VQA */
    struct stat st_g4, st_sc;
    char g4_sfile[1060];
    snprintf(g4_sfile, sizeof(g4_sfile), "%s/tripi_gemma4_split.tnpu", g4_cache);
    if (stat(g4_gguf, &st_g4) == 0 && stat(g4_sfile, &st_sc) == 0 && access("/dev/aipu", R_OK | W_OK) == 0) {
        TriPiEngineConfig ecfg;
        tripi_engine_config_default(&ecfg);
        ecfg.gguf_path     = g4_gguf;
        ecfg.npu_cache_dir = g4_cache;
        ecfg.npu_policy    = TRIPI_POLICY_ON;
        ecfg.tmax          = 2048;
        TriPiEngine *eng = tripi_engine_create(&ecfg);
        EXPECT(eng != NULL, "create Gemma-4 engine for multimodal VQA");

        /* Interleaved 2-image message JSON */
        char jbuf[1024];
        snprintf(jbuf, sizeof(jbuf),
                 "[{\"role\":\"user\",\"content\":["
                 "{\"type\":\"text\",\"text\":\"First image: \"},"
                 "{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},"
                 "{\"type\":\"text\",\"text\":\" Second image: \"},"
                 "{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},"
                 "{\"type\":\"text\",\"text\":\" Done.\"}"
                 "]}]", red_path, blue_path);
        TriPiJson *jm = tripi_json_parse(jbuf, strlen(jbuf));
        EXPECT(jm != NULL && tripi_mm_messages_have_media(jm), "parse interleaved multimodal messages");
        TriPiMmPrepared prep;
        EXPECT(tripi_mm_prepare_messages(mm, jm, 1536, &prep, err, sizeof(err)) == 0,
               "prepare interleaved multimodal messages: %s", err);
        EXPECT(prep.has_media && prep.n_images == 2 && prep.n_vis_tokens == 50 && strlen(prep.media_digest) == 24,
               "interleaved prepared counts (imgs=%d vis=%d dig=%s)", prep.n_images, prep.n_vis_tokens, prep.media_digest);

        size_t rlen = 0;
        char *rend = tripi_chat_render("gemma4", NULL, prep.text_msgs, prep.n_messages, false, &rlen);
        EXPECT(rend != NULL, "render interleaved chat");
        /* Confirm marker 0 precedes "Second image:" which precedes marker 1 */
        char *p0 = strstr(rend, prep.markers[0]);
        char *pm = strstr(rend, "Second image:");
        char *p1 = strstr(rend, prep.markers[1]);
        EXPECT(p0 && pm && p1 && p0 < pm && pm < p1, "interleaved text/image order preserved");

        /* Combined context bound check (tmax = 32 must reject 50+ token prompt BEFORE embedding alloc) */
        int32_t *tids = NULL; float *tembs = NULL; int32_t tn = 0;
        EXPECT(tripi_mm_splice_prompt("gemma4", tripi_engine_gguf(eng), tripi_engine_tokenizer(eng),
                                      rend, rlen, &prep, 1536, 32, &tids, &tembs, &tn, err, sizeof(err)) == -E2BIG,
               "combined context overflow must be rejected with -E2BIG");
        free(rend);
        tripi_mm_prepared_free(&prep);
        tripi_json_free(jm);

        /* Single-image live Gemma-4 VQA on red image */
        snprintf(jbuf, sizeof(jbuf),
                 "[{\"role\":\"user\",\"content\":["
                 "{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},"
                 "{\"type\":\"text\",\"text\":\"What single primary color fills this entire image? Answer in one word.\"}"
                 "]}]", red_path);
        jm = tripi_json_parse(jbuf, strlen(jbuf));
        EXPECT(jm && tripi_mm_prepare_messages(mm, jm, 1536, &prep, err, sizeof(err)) == 0, "prepare VQA red image");
        rend = tripi_chat_render("gemma4", NULL, prep.text_msgs, prep.n_messages, false, &rlen);
        EXPECT(rend && tripi_mm_splice_prompt("gemma4", tripi_engine_gguf(eng), tripi_engine_tokenizer(eng),
                                              rend, rlen, &prep, 1536, 2048, &tids, &tembs, &tn, err, sizeof(err)) == 0,
               "splice VQA prompt: %s", err);
        TriPiGenParams gp;
        tripi_gen_params_default(&gp);
        gp.max_new = 16; gp.temperature = 0.0f; gp.drafter_policy = TRIPI_POLICY_OFF;
        int32_t *vout = NULL; int vn = 0; TriPiGenStats vst;
        EXPECT(tripi_engine_generate_embeds(eng, tids, tembs, tn, &gp, NULL, NULL, &vout, &vn, &vst) == 0,
               "Gemma-4 multimodal VQA generate");
        char *vtxt = tripi_tok_decode(tripi_engine_tokenizer(eng), vout, vn, true, NULL);
        fprintf(stderr, "    [5 Gemma-4V image VQA] gpu=%d enc=%.1fms cache_hit=%d n_tok=%d jobs=%llu | answer=\"%s\"\n",
                mmi.gpu_active ? 1 : 0, enc_ms_cold, prep.any_cache_hit ? 1 : 0, tn,
                (unsigned long long)vst.npu_jobs_completed, vtxt ? vtxt : "");
        EXPECT(vtxt && strcasestr(vtxt, "red") != NULL && vst.npu_jobs_completed > 0,
               "Gemma-4V VQA expected 'red' and npu_jobs>0, got \"%s\" jobs=%llu",
               vtxt ? vtxt : "", (unsigned long long)vst.npu_jobs_completed);
        free(vtxt); free(vout); free(tids); free(tembs); free(rend);
        tripi_mm_prepared_free(&prep);
        tripi_json_free(jm);

        /* 3. Live Linlon VPU (/dev/video0) hardware video decode + MP4 demux + state machine + res-change + video VQA */
        if (mmi.vpu_enabled && system("command -v ffmpeg >/dev/null 2>&1") == 0) {
            char mp4_path[128], rc1_h264[128], rc2_h264[128], rc_cat[128], cmd[2048];
            snprintf(mp4_path, sizeof(mp4_path), "/tmp/tripi_vpu_red_%d.mp4", (int)getpid());
            snprintf(rc1_h264, sizeof(rc1_h264), "/tmp/tripi_vpu_r1_%d.h264", (int)getpid());
            snprintf(rc2_h264, sizeof(rc2_h264), "/tmp/tripi_vpu_r2_%d.h264", (int)getpid());
            snprintf(rc_cat,   sizeof(rc_cat),   "/tmp/tripi_vpu_rc_%d.h264", (int)getpid());
            snprintf(cmd, sizeof(cmd),
                     "ffmpeg -y -loglevel error -f lavfi -i color=c=blue:s=320x240:r=10 -frames:v 8 "
                     "-c:v libx264 -profile:v baseline -pix_fmt yuv420p '%s' && "
                     "ffmpeg -y -loglevel error -f lavfi -i color=c=green:s=240x160:r=10 -frames:v 4 "
                     "-c:v libx264 -profile:v baseline -pix_fmt yuv420p -f h264 '%s' && "
                     "ffmpeg -y -loglevel error -f lavfi -i color=c=red:s=320x240:r=10 -frames:v 4 "
                     "-c:v libx264 -profile:v baseline -pix_fmt yuv420p -f h264 '%s' && "
                     "cat '%s' '%s' > '%s'",
                     mp4_path, rc1_h264, rc2_h264, rc1_h264, rc2_h264, rc_cat);
            int ff_rc = system(cmd);
            EXPECT(ff_rc == 0, "ffmpeg generated VPU test MP4 + resolution-change H.264 streams");
            {
                /* 3a. Direct Linlon VPU DMA-BUF state-machine + delayed EOS + resolution-change test */
                uint8_t *rc_raw = NULL; size_t rc_len = 0;
                char dummy_m[32], dummy_e[32];
                EXPECT(tripi_mm_load_url(rc_cat, TRIPI_MM_MAX_MEDIA_BYTES, &rc_raw, &rc_len,
                                         dummy_m, sizeof(dummy_m), dummy_e, sizeof(dummy_e), err, sizeof(err)) == 0,
                       "load res-change Annex-B H264");
                TriPiVideoStream rvs;
                EXPECT(tripi_mm_demux_annexb(rc_raw, rc_len, TRIPI_VPU_CODEC_H264, 240, 160, &rvs, err, sizeof(err)) == 0,
                       "demux res-change Annex-B");
                TriPiVpuDecoder *vpu = tripi_vpu_open("/dev/video0", TRIPI_VPU_CODEC_H264, TRIPI_VPU_FMT_RGBM, 240, 160);
                EXPECT(vpu != NULL, "open /dev/video0 Linlon VPU");
                int dec_cnt = 0;
                bool saw_consumer = false;
                uint32_t max_w = 0, max_h = 0;
                for (int i = 0; i < rvs.n_aus; i++) {
                    TriPiVpuFrame vf;
                    int vrc = tripi_vpu_decode_ex(vpu, rvs.au_data[i], rvs.au_len[i], rvs.au_pts_us[i], 300, &vf);
                    if (vrc == 1) {
                        EXPECT(tripi_vpu_buf_state(vpu, vf.buf_index) == TRIPI_VPU_BUF_DEQUEUED, "slot DEQUEUED");
                        EXPECT(tripi_vpu_acquire_frame(vpu, vf.buf_index, vf.generation) == 0, "acquire frame");
                        EXPECT(tripi_vpu_buf_state(vpu, vf.buf_index) == TRIPI_VPU_BUF_CONSUMER_OWNED, "slot CONSUMER_OWNED");
                        saw_consumer = true;
                        if (vf.width > max_w) max_w = vf.width;
                        if (vf.height > max_h) max_h = vf.height;
                        EXPECT(tripi_vpu_release_frame_gen(vpu, vf.buf_index, vf.generation) == 0, "release frame");
                        EXPECT(tripi_vpu_buf_state(vpu, vf.buf_index) == TRIPI_VPU_BUF_DECODER_OWNED, "slot requeued");
                        dec_cnt++;
                    }
                }
                for (int d = 0; d < 16; d++) {
                    TriPiVpuFrame vf;
                    int vrc = tripi_vpu_decode_ex(vpu, NULL, 0, 0, 300, &vf);
                    if (vrc <= 0) break;
                    if (vf.width > max_w) max_w = vf.width;
                    if (vf.height > max_h) max_h = vf.height;
                    tripi_vpu_release_frame_gen(vpu, vf.buf_index, vf.generation);
                    dec_cnt++;
                    if (vf.is_last) break;
                }
                TriPiVpuStats vps;
                tripi_vpu_stats(vpu, &vps);
                fprintf(stderr, "    [5 Linlon VPU state] decoded=%d released=%llu res_changes=%llu max=%ux%u in_use=%u\n",
                        dec_cnt, (unsigned long long)vps.frames_released, (unsigned long long)vps.res_changes,
                        max_w, max_h, vps.in_use_cap_bufs);
                EXPECT(dec_cnt >= 4 && saw_consumer && vps.in_use_cap_bufs == 0 && max_w >= 320 && max_h >= 240,
                       "Linlon VPU state machine & resolution change (dec=%d max=%ux%u)", dec_cnt, max_w, max_h);
                tripi_vpu_close(vpu);
                tripi_mm_video_stream_free(&rvs);
                free(rc_raw);

                /* 3b. End-to-end MP4 -> Pipelined Linlon VPU -> A520 prep -> Mali ViT -> Gemma-4 Video VQA */
                snprintf(jbuf, sizeof(jbuf),
                         "[{\"role\":\"user\",\"content\":["
                         "{\"type\":\"video_url\",\"max_frames\":3,\"video_url\":{\"url\":\"%s\"}},"
                         "{\"type\":\"text\",\"text\":\"What single primary color fills these video frames? Answer in one word.\"}"
                         "]}]", mp4_path);
                jm = tripi_json_parse(jbuf, strlen(jbuf));
                EXPECT(jm && tripi_mm_prepare_messages(mm, jm, 1536, &prep, err, sizeof(err)) == 0,
                       "pipelined MP4 VPU prepare: %s", err);
                EXPECT(prep.used_vpu && prep.n_video_frames == 3 && prep.n_vis_tokens == 75,
                       "MP4 pipelined VPU frames=%d vis_tok=%d used_vpu=%d",
                       prep.n_video_frames, prep.n_vis_tokens, prep.used_vpu);
                rend = tripi_chat_render("gemma4", NULL, prep.text_msgs, prep.n_messages, false, &rlen);
                EXPECT(rend && tripi_mm_splice_prompt("gemma4", tripi_engine_gguf(eng), tripi_engine_tokenizer(eng),
                                                      rend, rlen, &prep, 1536, 2048, &tids, &tembs, &tn, err, sizeof(err)) == 0,
                       "splice video VQA prompt: %s", err);
                vout = NULL; vn = 0;
                EXPECT(tripi_engine_generate_embeds(eng, tids, tembs, tn, &gp, NULL, NULL, &vout, &vn, &vst) == 0,
                       "Gemma-4 video VQA generate");
                vtxt = tripi_tok_decode(tripi_engine_tokenizer(eng), vout, vn, true, NULL);
                fprintf(stderr, "    [5 Linlon VPU->Gemma4V video VQA] frames=%d vpu=%.1fms prep=%.1fms enc=%.1fms | answer=\"%s\"\n",
                        prep.n_video_frames, prep.vpu_ms, prep.prep_ms, prep.encode_ms, vtxt ? vtxt : "");
                EXPECT(vtxt && strcasestr(vtxt, "blue") != NULL,
                       "Gemma-4V video VQA expected 'blue', got \"%s\"", vtxt ? vtxt : "");
                free(vtxt); free(vout); free(tids); free(tembs); free(rend);
                tripi_mm_prepared_free(&prep);
                tripi_json_free(jm);
            }
            unlink(mp4_path); unlink(rc1_h264); unlink(rc2_h264); unlink(rc_cat);
        }

        tripi_engine_destroy(eng);
    }

    unlink(red_path);
    unlink(blue_path);
    tripi_mm_close(mm);

    /* 4. Qwen3VL mmproj test (27L ViT, 2D M-RoPE, 2x2 merger, Mali GPU attach, odd 137x91 image) */
    if (stat(q4_mm, &st_mm) == 0) {
        TriPiMmContext *qmm = tripi_mm_open(q4_mm, NULL, NULL, 0, NULL, 8, 0.24f, 1, 256, err, sizeof(err));
        EXPECT(qmm != NULL, "tripi_mm_open Qwen3VL failed: %s", err);
        TriPiMmInfo qmi;
        tripi_mm_info(qmm, &qmi);
        EXPECT(qmi.arch == 2 && qmi.proj_dim == 2048 && qmi.patch_size == 16 && qmi.n_merge == 2,
               "Qwen3VL metadata arch=%d proj_dim=%d ps=%d merge=%d",
               qmi.arch, qmi.proj_dim, qmi.patch_size, qmi.n_merge);
        TriPiMmEncodeResult qres;
        EXPECT(tripi_mm_encode_image_bytes(qmm, red_ppm, red_len, 256, 256, &qres, err, sizeof(err)) == 0,
               "Qwen3VL encode odd 137x91 image: %s", err);
        EXPECT(qres.n_tokens == 64 && qres.proj_dim == 2048 && (qres.img_w % 32) == 0 && (qres.img_h % 32) == 0,
               "Qwen3VL grid tok=%d dim=%d %dx%d", qres.n_tokens, qres.proj_dim, qres.img_w, qres.img_h);
        fprintf(stderr, "    [5 Qwen3VL ViT] gpu=%d %dx%d -> %d tokens x %d (enc=%.1fms)\n",
                qmi.gpu_active ? 1 : 0, qres.img_w, qres.img_h, qres.n_tokens, qres.proj_dim, qres.encode_ms);
        tripi_mm_encode_result_free(&qres);
        tripi_mm_close(qmm);
    }

    /* 5. Phase 7 F11/F26/F27: F16 & Q8_0 vision CPU vs GPU parity (with unquantized F16 ground truth) */
    {
        char f16_mm[1024], q80_mm[1024];
        snprintf(f16_mm, sizeof(f16_mm), "%s/qwen3.8-27b/mmproj-F16.gguf", mroot);
        snprintf(q80_mm, sizeof(q80_mm), "%s/ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf", mroot);
        const char *mm_paths[2] = { f16_mm, q80_mm };
        const char *mm_names[2] = { "Qwen3.8-F16", "Bonsai-Q8_0" };
        /* Q8_0 CPU uses per-32 INT8 activation quantization while GPU mode=1 runs BF16->FP32
         * (closer to unquantized F16 ground truth); check both CPU-vs-GPU and F16 reference. */
        const double min_cos[2] = { 0.999, 0.995 };
        const double max_rl2[2] = { 0.020, 0.100 };
        float *f16_ref = NULL;
        size_t f16_ref_nf = 0;
        for (int mi = 0; mi < 2; mi++) {
            if (stat(mm_paths[mi], &st_mm) != 0) continue;
            TriPiMmContext *cmm = tripi_mm_open(mm_paths[mi], NULL, NULL, 0, NULL, 8, 0.0f, 1, 256, err, sizeof(err));
            TriPiMmContext *gmm = tripi_mm_open(mm_paths[mi], NULL, NULL, 0, NULL, 8, 0.24f, 1, 256, err, sizeof(err));
            EXPECT(cmm != NULL && gmm != NULL, "Phase 7 %s open failed: %s", mm_names[mi], err);
            TriPiMmInfo gmi;
            tripi_mm_info(gmm, &gmi);
            EXPECT(gmi.gpu_active, "Phase 7 %s expected active GPU attach", mm_names[mi]);
            TriPiMmEncodeResult cres, gres;
            EXPECT(tripi_mm_encode_image_bytes(cmm, red_ppm, red_len, 256, 256, &cres, err, sizeof(err)) == 0,
                   "Phase 7 %s CPU encode: %s", mm_names[mi], err);
            EXPECT(tripi_mm_encode_image_bytes(gmm, red_ppm, red_len, 256, 256, &gres, err, sizeof(err)) == 0,
                   "Phase 7 %s GPU encode: %s", mm_names[mi], err);
            EXPECT(cres.n_tokens == gres.n_tokens && cres.proj_dim == gres.proj_dim,
                   "Phase 7 %s shape mismatch", mm_names[mi]);
            size_t nf = (size_t)cres.n_tokens * (size_t)cres.proj_dim;
            if (mi == 0) {
                f16_ref = (float *)malloc(nf * sizeof(float));
                if (f16_ref) { memcpy(f16_ref, cres.embeds, nf * sizeof(float)); f16_ref_nf = nf; }
            }
            double dot = 0.0, na = 0.0, nb = 0.0, sq = 0.0;
            for (size_t i = 0; i < nf; i++) {
                double a = cres.embeds[i], b = gres.embeds[i], d = b - a;
                dot += a * b; na += a * a; nb += b * b; sq += d * d;
            }
            double cs = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
            double rl2 = (na > 0.0) ? sqrt(sq / na) : 0.0;
            EXPECT(cs >= min_cos[mi] && rl2 <= max_rl2[mi],
                   "Phase 7 %s CPU vs GPU parity failed (cos=%.6f rel_l2=%.6f)", mm_names[mi], cs, rl2);
            if (mi == 1 && f16_ref && f16_ref_nf == nf) {
                double rdot = 0.0, rna = 0.0, rnb = 0.0, rsq = 0.0, csq = 0.0;
                for (size_t i = 0; i < nf; i++) {
                    double a = f16_ref[i], b = gres.embeds[i], c = cres.embeds[i];
                    double dg = b - a, dc = c - a;
                    rdot += a * b; rna += a * a; rnb += b * b; rsq += dg * dg; csq += dc * dc;
                }
                double rcs = (rna > 0.0 && rnb > 0.0) ? (rdot / (sqrt(rna) * sqrt(rnb))) : 0.0;
                double rrl2 = (rna > 0.0) ? sqrt(rsq / rna) : 0.0;
                double crl2 = (rna > 0.0) ? sqrt(csq / rna) : 0.0;
                EXPECT(rcs >= 0.997 && rrl2 <= 0.080 && rrl2 <= crl2 + 0.01,
                       "Phase 7 %s GPU vs F16 ground-truth parity failed (cos=%.6f gpu_rl2=%.6f cpu_rl2=%.6f)",
                       mm_names[mi], rcs, rrl2, crl2);
                fprintf(stderr, "    [Phase 7 %s] gpu=%d cpu=%.1fms gpu=%.1fms cpu_gpu(cos=%.6f rl2=%.5f) vs_f16(gpu_cos=%.6f gpu_rl2=%.5f cpu_rl2=%.5f)\n",
                        mm_names[mi], gmi.gpu_active ? 1 : 0, cres.encode_ms, gres.encode_ms, cs, rl2, rcs, rrl2, crl2);
            } else {
                fprintf(stderr, "    [Phase 7 %s] gpu=%d cpu=%.1fms gpu=%.1fms cos=%.6f rel_l2=%.5f\n",
                        mm_names[mi], gmi.gpu_active ? 1 : 0, cres.encode_ms, gres.encode_ms, cs, rl2);
            }
            tripi_mm_encode_result_free(&cres);
            tripi_mm_encode_result_free(&gres);
            tripi_mm_close(cmm);
            tripi_mm_close(gmm);
        }
        free(f16_ref);
    }

    free(red_ppm);
    free(blue_ppm);
    return 0;
}
typedef struct {
    TriPiRecallStore *rs;
    volatile int     *stop_flag;
    int               ok_queries;
} F3ReaderArgs;

static void *f3_concurrent_reader_fn(void *arg) {
    F3ReaderArgs *a = (F3ReaderArgs *)arg;
    while (!__atomic_load_n(a->stop_flag, __ATOMIC_ACQUIRE)) {
        TriPiRecallHit *hits = NULL;
        int nh = 0;
        if (tripi_recall_store_query(a->rs, "Where is seed_token_0007?", 25, 2, true, &hits, &nh) == 0) {
            if (nh > 0) a->ok_queries++;
            tripi_recall_hits_free(hits, nh);
        }
        usleep(1000);
    }
    return NULL;
}
int test_recall_linear_concurrent_f3(void) {
    /* F3: Verify exact rolling UTF-8 char/line metadata across overlapping chunks + concurrent reader availability */
    char dir[] = "/tmp/tripi_test_f3_XXXXXX";
    EXPECT(mkdtemp(dir) != NULL, "f3 mkdtemp");
    TriPiRecallStore *rs = tripi_recall_store_open(dir, NULL, NULL, true);
    if (!rs) { rmdir(dir); g_skip++; return 0; }

    /* Seed initial doc so concurrent reader can query continuously */
    const char *seed = "alpha seed_token_0007 line one\nsecond utf8_\xc3\xa9_\xce\xa9_\xe4\xb8\xad line\n";
    EXPECT(tripi_recall_store_ingest(rs, "seed.txt", seed, strlen(seed), NULL, NULL, 200, 40) > 0, "seed ingest");

    /* Build multi-byte UTF-8 test doc (~120 KiB) with overlapping chunks */
    size_t cap = 160000;
    char *doc = (char *)malloc(cap);
    EXPECT(doc != NULL, "f3 doc alloc");
    size_t len = 0;
    for (int ln = 1; ln <= 1500 && len + 128 < cap; ln++) {
        len += (size_t)snprintf(doc + len, cap - len,
            "row_%04d: utf8_\xc3\xa9_\xce\xa9_\xe4\xb8\xad_\xf0\x9f\x9a\x80 marker_id_%05d payload\n",
            ln, 50000 + ln);
    }

    volatile int stop = 0;
    F3ReaderArgs rargs = { rs, &stop, 0 };
    pthread_t rth;
    pthread_create(&rth, NULL, f3_concurrent_reader_fn, &rargs);
    int nch = tripi_recall_store_ingest(rs, "utf8_doc.txt", doc, len, NULL, NULL, 600, 120);
    __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
    pthread_join(rth, NULL);
    EXPECT(nch > 150, "f3 chunk count");
    EXPECT(rargs.ok_queries > 0, "f3 concurrent reader completed queries during ingest");

    /* Verify exact byte->char and 1-based line coordinates against reference prefix scans */
    TriPiRecallHit *hits = NULL;
    int nh = 0;
    EXPECT(tripi_recall_store_query(rs, "Find marker_id_51200", 20, 2, true, &hits, &nh) == 0 && nh > 0, "f3 query");
    int64_t bs = hits[0].src_byte_start;
    int64_t be = hits[0].src_byte_end;
    EXPECT(bs >= 0 && be > bs && (size_t)be <= len, "f3 valid byte range");
    size_t ref_cs = tripi_utf8_byte_to_char(doc, len, (size_t)bs);
    size_t ref_ce = tripi_utf8_byte_to_char(doc, len, (size_t)be);
    int32_t ref_ls = 1;
    for (size_t i = 0; i < (size_t)bs; i++) if (doc[i] == '\n') ref_ls++;
    int32_t ref_le = ref_ls;
    for (size_t i = (size_t)bs; i < (size_t)be; i++) if (doc[i] == '\n') ref_le++;
    if (be > bs && doc[be - 1] == '\n' && ref_le > ref_ls) ref_le--;
    EXPECT(hits[0].src_char_start == (int64_t)ref_cs, "f3 exact UTF-8 char_start");
    EXPECT(hits[0].src_char_end   == (int64_t)ref_ce, "f3 exact UTF-8 char_end");
    EXPECT(hits[0].src_line_start == ref_ls, "f3 exact line_start");
    EXPECT(hits[0].src_line_end   == ref_le, "f3 exact line_end");

    tripi_recall_hits_free(hits, nh);
    free(doc);
    tripi_recall_store_close(rs);
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", dir);
    (void)system(cmd);
    return 0;
}
/* ============================================================================
 * Phase 1.2: Shared recall/server affinity policy & child-process mask check
 * ============================================================================ */
#ifdef __linux__
static int verify_child_affinity(const char *env_val, int pre_pin_cpu,
                                 const int *expect_cpus, int n_expect) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        if (pre_pin_cpu >= 0) {
            cpu_set_t pre;
            CPU_ZERO(&pre);
            CPU_SET(pre_pin_cpu, &pre);
            if (pthread_setaffinity_np(pthread_self(), sizeof(pre), &pre) != 0) _exit(10);
        }
        if (env_val == NULL) unsetenv("TRIPI_RECALL_CPUS");
        else setenv("TRIPI_RECALL_CPUS", env_val, 1);

        tripi_pin_recall_a520();

        cpu_set_t got;
        CPU_ZERO(&got);
        if (pthread_getaffinity_np(pthread_self(), sizeof(got), &got) != 0) _exit(11);
        cpu_set_t want;
        CPU_ZERO(&want);
        for (int i = 0; i < n_expect; i++) CPU_SET(expect_cpus[i], &want);
        if (!CPU_EQUAL(&got, &want)) _exit(12);
        _exit(0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}
#endif

int test_recall_affinity_policy(void) {
    TriPiAffinityMask m;

    /* 1. Unset -> default {2, 3, 4} */
    tripi_affinity_parse_recall_cpus(NULL, 64, &m);
    EXPECT(!m.inherit && m.used_default && m.count == 3, "unset default count");
    EXPECT(tripi_affinity_mask_has(&m, 2) && tripi_affinity_mask_has(&m, 3) &&
           tripi_affinity_mask_has(&m, 4) && !tripi_affinity_mask_has(&m, 0),
           "unset default cpus");

    /* 2. Empty -> default {2, 3, 4} */
    tripi_affinity_parse_recall_cpus("", 64, &m);
    EXPECT(!m.inherit && m.used_default && m.count == 3, "empty default count");
    EXPECT(tripi_affinity_mask_has(&m, 2) && tripi_affinity_mask_has(&m, 3) &&
           tripi_affinity_mask_has(&m, 4), "empty default cpus");

    /* 3. "none" and "inherit" -> inherit=1 */
    tripi_affinity_parse_recall_cpus("none", 64, &m);
    EXPECT(m.inherit == 1 && m.count == 0, "none -> inherit");
    tripi_affinity_parse_recall_cpus("inherit", 64, &m);
    EXPECT(m.inherit == 1 && m.count == 0, "inherit -> inherit");

    /* 4. Separators (comma, space, tab) and duplicates, independent of host CPU count */
    tripi_affinity_parse_recall_cpus(" 0, 1\t5, 1 , 19 ", 64, &m);
    EXPECT(!m.inherit && !m.used_default && m.count == 4, "sep/dedup count=%d", m.count);
    EXPECT(tripi_affinity_mask_has(&m, 0) && tripi_affinity_mask_has(&m, 1) &&
           tripi_affinity_mask_has(&m, 5) && tripi_affinity_mask_has(&m, 19),
           "sep/dedup cpus");

    /* 5. Invalid / out-of-range -> fallback default {2, 3, 4} */
    tripi_affinity_parse_recall_cpus("bogus", 64, &m);
    EXPECT(!m.inherit && m.used_default && m.count == 3, "invalid fallback");
    tripi_affinity_parse_recall_cpus("-1, 64, 99999", 64, &m);
    EXPECT(!m.inherit && m.used_default && m.count == 3, "out-of-range fallback");

    /* 6. Partial valid before non-numeric token stops at non-numeric (preserves original loop) */
    tripi_affinity_parse_recall_cpus("1,foo,4", 64, &m);
    EXPECT(!m.inherit && !m.used_default && m.count == 1 && tripi_affinity_mask_has(&m, 1),
           "stop at non-numeric token");

#ifdef __linux__
    /* 7. Child-process actual CPU mask verification on the board */
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu >= 5) {
        const int exp_def[3] = { 2, 3, 4 };
        const int exp_ovr[2] = { 1, 3 };
        const int exp_c0[1]  = { 0 };
        const int exp_c1[1]  = { 1 };
        EXPECT(verify_child_affinity(NULL,      -1, exp_def, 3) == 0, "child unset -> {2,3,4}");
        EXPECT(verify_child_affinity("",        -1, exp_def, 3) == 0, "child empty -> {2,3,4}");
        EXPECT(verify_child_affinity("1, 3",    -1, exp_ovr, 2) == 0, "child override -> {1,3}");
        EXPECT(verify_child_affinity("none",     0, exp_c0,  1) == 0, "child none preserves {0}");
        EXPECT(verify_child_affinity("inherit",  1, exp_c1,  1) == 0, "child inherit preserves {1}");
    }
#endif
    return 0;
}
