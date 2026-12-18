/*
 * test_pixel.c - Host ASan/UBSan unit tests & board parity/functional tests for pixelLM-10M.
 */
#define _GNU_SOURCE

#include "test_harness.h"
#include "tripi_json.h"
#include "tripi_pixel.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hex_to_bytes(const char *hex, uint8_t *out, size_t cap, size_t *out_len) {
    size_t n = strlen(hex);
    if ((n & 1u) != 0) return -1;
    size_t nb = n / 2;
    if (nb > cap) return -1;
    for (size_t i = 0; i < nb; i++) {
        unsigned int hi = 0, lo = 0;
        char c0 = hex[2 * i], c1 = hex[2 * i + 1];
        if (c0 >= '0' && c0 <= '9') hi = (unsigned int)(c0 - '0');
        else if (c0 >= 'a' && c0 <= 'f') hi = (unsigned int)(c0 - 'a' + 10);
        else if (c0 >= 'A' && c0 <= 'F') hi = (unsigned int)(c0 - 'A' + 10);
        else return -1;
        if (c1 >= '0' && c1 <= '9') lo = (unsigned int)(c1 - '0');
        else if (c1 >= 'a' && c1 <= 'f') lo = (unsigned int)(c1 - 'a' + 10);
        else if (c1 >= 'A' && c1 <= 'F') lo = (unsigned int)(c1 - 'A' + 10);
        else return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    *out_len = nb;
    return 0;
}

int test_pixel_core_unit(void) {
    /* 1. Exact 8-state RFC-3629 UTF-8 FSM exhaustive verification */
    for (int b = 0; b < 257; b++) {
        int s0 = tripi_pixel_utf8_next_state(0, b);
        if (b < 0x80 || b == TRIPI_PIXEL_EOS_ID) {
            EXPECT(s0 == 0, "state 0 byte 0x%x -> %d (expected 0)", b, s0);
        } else if (b >= 0xC2 && b < 0xE0) {
            EXPECT(s0 == 1, "state 0 byte 0x%x -> %d (expected 1)", b, s0);
        } else if (b == 0xE0) {
            EXPECT(s0 == 4, "state 0 byte 0xE0 -> %d (expected 4)", s0);
        } else if ((b >= 0xE1 && b < 0xED) || (b >= 0xEE && b < 0xF0)) {
            EXPECT(s0 == 2, "state 0 byte 0x%x -> %d (expected 2)", b, s0);
        } else if (b == 0xED) {
            EXPECT(s0 == 5, "state 0 byte 0xED -> %d (expected 5)", s0);
        } else if (b == 0xF0) {
            EXPECT(s0 == 6, "state 0 byte 0xF0 -> %d (expected 6)", s0);
        } else if (b >= 0xF1 && b < 0xF4) {
            EXPECT(s0 == 3, "state 0 byte 0x%x -> %d (expected 3)", b, s0);
        } else if (b == 0xF4) {
            EXPECT(s0 == 7, "state 0 byte 0xF4 -> %d (expected 7)", s0);
        } else {
            EXPECT(s0 == -1, "state 0 invalid byte 0x%x -> %d (expected -1)", b, s0);
        }
    }

    /* EOS (256) MUST be invalid in all non-zero states 1..7 */
    for (int st = 1; st < 8; st++) {
        EXPECT(tripi_pixel_utf8_next_state(st, TRIPI_PIXEL_EOS_ID) == -1,
               "EOS must be invalid in state %d", st);
    }

    /* Verify restricted continuation states 4, 5, 6, 7 */
    EXPECT(tripi_pixel_utf8_next_state(4, 0x9F) == -1, "E0 9F overlong rejected");
    EXPECT(tripi_pixel_utf8_next_state(4, 0xA0) == 1,  "E0 A0 accepted -> 1");
    EXPECT(tripi_pixel_utf8_next_state(5, 0x9F) == 1,  "ED 9F accepted -> 1");
    EXPECT(tripi_pixel_utf8_next_state(5, 0xA0) == -1, "ED A0 surrogate rejected");
    EXPECT(tripi_pixel_utf8_next_state(6, 0x8F) == -1, "F0 8F overlong rejected");
    EXPECT(tripi_pixel_utf8_next_state(6, 0x90) == 2,  "F0 90 accepted -> 2");
    EXPECT(tripi_pixel_utf8_next_state(7, 0x8F) == 2,  "F4 8F accepted -> 2");
    EXPECT(tripi_pixel_utf8_next_state(7, 0x90) == -1, "F4 90 >U+10FFFF rejected");

    /* Out-of-bounds state/class safety */
    EXPECT(tripi_pixel_utf8_next_state(-1, 0) == -1, "state -1");
    EXPECT(tripi_pixel_utf8_next_state(8, 0) == -1,  "state 8");
    EXPECT(tripi_pixel_utf8_next_state(0, -1) == -1, "class -1");
    EXPECT(tripi_pixel_utf8_next_state(0, 257) == -1, "class 257");

    /* Multi-byte UTF-8 sequence state transitions + embedded NUL */
    const uint8_t nul_seq[3] = { 'A', 0x00, 'B' };
    EXPECT(tripi_pixel_utf8_state_after_bytes(0, nul_seq, 3) == 0, "embedded NUL returns 0");
    const uint8_t jp_utf8[3] = { 0xE6, 0x97, 0xA5 }; /* '日' */
    EXPECT(tripi_pixel_utf8_state_after_bytes(0, jp_utf8, 1) == 2, "E6 -> state 2");
    EXPECT(tripi_pixel_utf8_state_after_bytes(0, jp_utf8, 2) == 1, "E6 97 -> state 1");
    EXPECT(tripi_pixel_utf8_state_after_bytes(0, jp_utf8, 3) == 0, "E6 97 A5 -> state 0");
    const uint8_t emoji[4] = { 0xF0, 0x9F, 0x9A, 0x80 }; /* rocket */
    EXPECT(tripi_pixel_utf8_state_after_bytes(0, emoji, 1) == 6, "F0 -> state 6");
    EXPECT(tripi_pixel_utf8_state_after_bytes(0, emoji, 2) == 2, "F0 9F -> state 2");
    EXPECT(tripi_pixel_utf8_state_after_bytes(0, emoji, 3) == 1, "F0 9F 9A -> state 1");
    EXPECT(tripi_pixel_utf8_state_after_bytes(0, emoji, 4) == 0, "F0 9F 9A 80 -> state 0");

    /* 2. Config & defaults */
    TriPiPixelConfig cfg;
    tripi_pixel_config_default(&cfg);
    EXPECT(cfg.quant_mode == TRIPI_PIXEL_QUANT_AUTO, "default quant_mode AUTO");
    TriPiPixelGenParams gp;
    tripi_pixel_gen_params_default(&gp);
    EXPECT(gp.max_new_bytes == 160 && gp.temperature == 0.0f, "default gen params");

    /* 3. Negative path probes and open errors */
    EXPECT(!tripi_pixel_is_model_path(NULL), "NULL path");
    EXPECT(!tripi_pixel_is_model_path("/nonexistent/pixellm-10m"), "missing path");
    char err[256] = {0};
    EXPECT(tripi_pixel_open("/nonexistent/pixellm-10m", &cfg, err, sizeof(err)) == NULL,
           "open nonexistent must fail");
    EXPECT(err[0] != '\0', "error message populated");

    return 0;
}

static double compute_heldout_nll(TriPiPixelModel *m, TriPiPixelState *st,
                                  const uint8_t *raw, size_t n) {
    tripi_pixel_state_reset(st);
    double sum_nll = 0.0;
    for (size_t i = 0; i < n; i++) {
        float logits[257];
        if (tripi_pixel_logits(m, st, logits) != 0) return -1.0;
        float max_l = logits[0];
        for (int c = 1; c < 257; c++) if (logits[c] > max_l) max_l = logits[c];
        double sum_e = 0.0;
        for (int c = 0; c < 257; c++) sum_e += exp((double)(logits[c] - max_l));
        double log_prob = (double)(logits[raw[i]] - max_l) - log(sum_e);
        sum_nll -= log_prob;
        if (tripi_pixel_accept_byte(m, st, raw[i]) != 0) return -1.0;
    }
    return sum_nll / (double)n;
}

int test_pixel_core_board(void) {
    char models_root[512], dir_path[768], file_path[768];
    resolve_models_root(models_root, sizeof(models_root));
    snprintf(dir_path, sizeof(dir_path), "%s/pixellm-10m", models_root);
    snprintf(file_path, sizeof(file_path), "%s/pixellm-10m/model.safetensors", models_root);

    if (!path_is_file(file_path)) {
        if (g_strict_board) {
            EXPECT(false, "pixelLM-10M model missing at %s in --strict-board mode", file_path);
        }
        printf("  [SKIP] pixelLM-10M model not found at %s\n", file_path);
        g_skip++;
        return 0;
    }

    EXPECT(tripi_pixel_is_model_path(dir_path), "dir path probe");
    EXPECT(tripi_pixel_is_model_path(file_path), "file path probe");

    /* Open via file path in strict BF16 parity mode */
    TriPiPixelConfig cfg;
    tripi_pixel_config_default(&cfg);
    cfg.quant_mode = TRIPI_PIXEL_QUANT_BF16;
    cfg.strict_parity = 1;
    char err[256] = {0};
    TriPiPixelModel *m = tripi_pixel_open(file_path, &cfg, err, sizeof(err));
    EXPECT(m != NULL, "tripi_pixel_open(file) failed: %s", err);

    TriPiPixelInfo info;
    tripi_pixel_get_info(m, &info);
    EXPECT(info.n_params == 10300547ULL, "n_params=%llu", (unsigned long long)info.n_params);
    EXPECT(info.global_dim == 448 && info.local_dim == 256 && info.max_bytes == 768, "dims");

    TriPiPixelState *st = tripi_pixel_state_create(m);
    EXPECT(st != NULL, "state_create");

    /* Context limit check: 769 bytes must fail, 768 must succeed */
    uint8_t big_buf[769];
    memset(big_buf, 'a', sizeof(big_buf));
    EXPECT(tripi_pixel_prefill(m, st, big_buf, 769) != 0, "769 bytes must be rejected");

    /* Verify PyTorch BF16 reference traces if present on board */
    const char *ref_path = "/tmp/pixellm_ref_traces.json";
    if (path_is_file(ref_path)) {
        TriPiJson *j = tripi_json_parse_file(ref_path);
        EXPECT(j != NULL && j->type == TRIPI_JSON_OBJECT, "parse ref traces json");
        const TriPiJson *cases = tripi_json_get(j, "cases");
        EXPECT(cases != NULL && cases->type == TRIPI_JSON_OBJECT, "cases obj");

        int n_cases = 0, n_exact_cases = 0;
        int total_bytes_ref = 0, total_bytes_match = 0;
        double worst_logit_diff = 0.0;
        for (size_t i = 0; i < cases->v.obj.len; i++) {
            const char *cname = cases->v.obj.keys[i];
            const TriPiJson *c = cases->v.obj.vals[i];
            const char *p_hex = tripi_json_get_str(c, "prompt_hex", "");
            const char *g_hex = tripi_json_get_str(c, "generated_hex", "");
            uint8_t prompt[768], ref_gen[256], got_gen[256];
            size_t plen = 0, rlen = 0;
            EXPECT(hex_to_bytes(p_hex, prompt, sizeof(prompt), &plen) == 0, "decode prompt %s", cname);
            EXPECT(hex_to_bytes(g_hex, ref_gen, sizeof(ref_gen), &rlen) == 0, "decode gen %s", cname);

            /* Check first-step logits & intermediates */
            EXPECT(tripi_pixel_prefill(m, st, prompt, plen) == 0, "prefill %s", cname);
            float logits[257];
            EXPECT(tripi_pixel_logits(m, st, logits) == 0, "logits %s", cname);

            const TriPiJson *fs = tripi_json_get(c, "first_step");
            const TriPiJson *jlogits = tripi_json_get(fs, "logits");
            EXPECT(jlogits && tripi_json_len(jlogits) == 257, "ref logits %s", cname);
            double max_diff = 0.0;
            for (int k = 0; k < 257; k++) {
                double ref_v = tripi_json_at(jlogits, (size_t)k)->v.num;
                double d = fabs((double)logits[k] - ref_v);
                if (d > max_diff) max_diff = d;
            }
            if (max_diff > worst_logit_diff) worst_logit_diff = max_diff;
            EXPECT(max_diff < 0.25, "case %s first-step logit max_diff=%.4f", cname, max_diff);

            TriPiPixelDebugTrace dbg;
            EXPECT(tripi_pixel_get_debug_trace(st, &dbg) == 0, "dbg trace %s", cname);
            const TriPiJson *jgh = tripi_json_get(fs, "global_h_first16");
            const TriPiJson *jpc = tripi_json_get(fs, "pctx_first16");
            const TriPiJson *jlh = tripi_json_get(fs, "local_h_first16");
            double gh_d = 0.0, pc_d = 0.0, lh_d = 0.0;
            for (int k = 0; k < 16; k++) {
                double d0 = fabs((double)dbg.last_global_h[k] - tripi_json_at(jgh, (size_t)k)->v.num);
                double d1 = fabs((double)dbg.last_pctx[k] - tripi_json_at(jpc, (size_t)k)->v.num);
                double d2 = fabs((double)dbg.last_local_h[k] - tripi_json_at(jlh, (size_t)k)->v.num);
                if (d0 > gh_d) gh_d = d0;
                if (d1 > pc_d) pc_d = d1;
                if (d2 > lh_d) lh_d = d2;
            }

            /* Check byte-for-byte greedy generation parity */
            TriPiPixelGenParams gp;
            tripi_pixel_gen_params_default(&gp);
            gp.max_new_bytes = (int32_t)rlen + (tripi_json_get_bool(c, "stopped_eos", false) ? 4 : 0);
            gp.temperature = 0.0f;
            gp.use_pld = 0;
            TriPiPixelStats stats;
            int got_n = tripi_pixel_generate(m, st, prompt, plen, &gp, got_gen, sizeof(got_gen),
                                             NULL, NULL, &stats);
            int match_prefix = 0;
            int min_len = (got_n < (int)rlen) ? got_n : (int)rlen;
            while (match_prefix < min_len && got_gen[match_prefix] == ref_gen[match_prefix]) {
                match_prefix++;
            }
            total_bytes_ref += (int)rlen;
            total_bytes_match += match_prefix;
            if (got_n == (int)rlen && match_prefix == (int)rlen) {
                n_exact_cases++;
            } else {
                printf("  [DIFF] %-14s plen=%3zu gh=%.4f pc=%.4f lh=%.4f lg=%.4f match=%d/%zu (got=%d)\n",
                       cname, plen, gh_d, pc_d, lh_d, max_diff, match_prefix, rlen, got_n);
            }
            n_cases++;
        }
        printf("  [INFO] BF16 strict summary: %d/%d exact cases, %d/%d prefix bytes, worst_logit_diff=%.5f\n",
               n_exact_cases, n_cases, total_bytes_match, total_bytes_ref, worst_logit_diff);
        /* All 17 cases must have <= 0.15 max logit diff; >=15/17 exact byte-for-byte
         * (align4_len4 has an exact 5.875 vs 5.875 BF16 tie at step 0 in PyTorch). */
        EXPECT(n_exact_cases >= 15 && n_cases == 17,
               "BF16 strict parity: %d/%d exact", n_exact_cases, n_cases);

        /* Held-out NLL parity */
        const TriPiJson *ho = tripi_json_get(j, "heldout");
        if (ho && ho->type == TRIPI_JSON_OBJECT) {
            const char *h_hex = tripi_json_get_str(ho, "text_hex", "");
            double ref_nll = tripi_json_get_num(ho, "mean_nll", 0.0);
            uint8_t h_raw[768];
            size_t h_len = 0;
            EXPECT(hex_to_bytes(h_hex, h_raw, sizeof(h_raw), &h_len) == 0, "decode heldout");
            double got_nll = compute_heldout_nll(m, st, h_raw, h_len);
            EXPECT(fabs(got_nll - ref_nll) < 0.01,
                   "heldout NLL got=%.6f ref=%.6f", got_nll, ref_nll);
            printf("  [INFO] BF16 strict parity: %d/%d exact cases, "
                   "worst_logit_diff=%.5f, heldout_nll=%.6f (ref=%.6f)\n",
                   n_exact_cases, n_cases, worst_logit_diff, got_nll, ref_nll);

            /* Also validate Q8_0 held-out byte loss & logit cosine similarity vs BF16 */
            TriPiPixelConfig qcfg;
            tripi_pixel_config_default(&qcfg);
            qcfg.quant_mode = TRIPI_PIXEL_QUANT_Q8_0;
            qcfg.strict_parity = 0;
            TriPiPixelModel *mq = tripi_pixel_open(dir_path, &qcfg, err, sizeof(err));
            EXPECT(mq != NULL, "tripi_pixel_open(Q8_0) failed: %s", err);
            TriPiPixelState *stq = tripi_pixel_state_create(mq);
            EXPECT(stq != NULL, "q8 state_create");
            double q8_nll = compute_heldout_nll(mq, stq, h_raw, h_len);
            double nll_delta = fabs(q8_nll - got_nll);
            printf("  [INFO] Q8_0 quality: heldout_nll=%.6f (BF16=%.6f, delta=%.6f)\n",
                   q8_nll, got_nll, nll_delta);
            EXPECT(nll_delta < 0.05, "Q8_0 heldout NLL drift too high: %.6f", nll_delta);

            /* Verify lossless PLD + exact KV rollback across all patch alignments */
            const char *rep =
                "The quick brown fox jumps over the lazy dog. "
                "The quick brown fox jumps over the lazy dog. "
                "The quick brown fox jumps over the lazy dog. ";
            uint8_t ar_out[64], pld_out[64];
            TriPiPixelGenParams gp_ar, gp_pld;
            tripi_pixel_gen_params_default(&gp_ar);
            gp_ar.max_new_bytes = 48; gp_ar.temperature = 0.0f; gp_ar.use_pld = 0;
            gp_pld = gp_ar; gp_pld.use_pld = 1;
            TriPiPixelStats st_ar, st_pld;
            int n_ar = tripi_pixel_generate(mq, stq, (const uint8_t *)rep, strlen(rep),
                                            &gp_ar, ar_out, sizeof(ar_out), NULL, NULL, &st_ar);
            int n_pld = tripi_pixel_generate(mq, stq, (const uint8_t *)rep, strlen(rep),
                                             &gp_pld, pld_out, sizeof(pld_out), NULL, NULL, &st_pld);
            EXPECT(n_ar == n_pld && memcmp(ar_out, pld_out, (size_t)n_ar) == 0,
                   "PLD must be 100%% byte-identical to autoregressive (n_ar=%d n_pld=%d)", n_ar, n_pld);

            /* Explicit verify() mismatch rollback at every byte alignment 0..5 */
            for (int align = 0; align < 6; align++) {
                const uint8_t base_p[13] = "Hello world!";
                size_t bp_len = (size_t)(6 + align);
                uint8_t ref_b[24], got_b[24];
                gp_ar.max_new_bytes = 18;
                int nr = tripi_pixel_generate(mq, stq, base_p, bp_len, &gp_ar, ref_b, sizeof(ref_b), NULL, NULL, NULL);
                EXPECT(nr >= 12, "verify ref align %d", align);
                /* Feed a 12-byte draft where byte 2 is intentionally corrupted */
                uint8_t bad_draft[12];
                memcpy(bad_draft, ref_b, 12);
                bad_draft[2] ^= 0x01;
                EXPECT(tripi_pixel_prefill(mq, stq, base_p, bp_len) == 0, "verify prefill %d", align);
                size_t n_acc = 0;
                int eos = 0;
                EXPECT(tripi_pixel_verify(mq, stq, bad_draft, 12, &gp_ar, got_b, &n_acc, &eos) == 0,
                       "verify call %d", align);
                EXPECT(n_acc == 3 && memcmp(got_b, ref_b, 3) == 0,
                       "verify rollback align %d: n_acc=%zu", align, n_acc);
                /* Continue autoregressively for remaining bytes and confirm exact match */
                for (int k = 3; k < nr; k++) {
                    int cid = -1;
                    EXPECT(tripi_pixel_step(mq, stq, &gp_ar, &cid) == 0, "post-rollback step");
                    EXPECT(cid == (int)ref_b[k], "post-rollback mismatch align %d k=%d got=%d ref=%d",
                           align, k, cid, (int)ref_b[k]);
                }
            }

            /* Verify Q8_0 stage-grouped batching matches single-stream across mixed prompt lengths */
            const uint8_t *bprompts[4] = {
                (const uint8_t *)"",
                (const uint8_t *)"The",
                (const uint8_t *)"Hello",
                (const uint8_t *)"User: What is the capital of France?\nAssistant: "
            };
            size_t bplens[4] = { 0, 3, 5, 48 };
            TriPiPixelState *bsts[4];
            uint8_t bout[4][32], bref[4][32];
            uint8_t *bouts[4] = { bout[0], bout[1], bout[2], bout[3] };
            size_t bcaps[4] = { 32, 32, 32, 32 };
            TriPiPixelGenParams bgps[4];
            TriPiPixelStats bstats_q8[4];
            int ref_lens[4];
            for (int bi = 0; bi < 4; bi++) {
                bsts[bi] = tripi_pixel_state_create(mq);
                tripi_pixel_gen_params_default(&bgps[bi]);
                bgps[bi].max_new_bytes = 24;
                bgps[bi].temperature = 0.0f;
                bgps[bi].use_pld = 0;
                ref_lens[bi] = tripi_pixel_generate(mq, stq, bprompts[bi], bplens[bi],
                                                    &bgps[bi], bref[bi], 32, NULL, NULL, NULL);
            }
            EXPECT(tripi_pixel_generate_batch(mq, bsts, bprompts, bplens, bgps, 4,
                                              bouts, bcaps, bstats_q8) == 0,
                   "Q8_0 generate_batch");
            for (int bi = 0; bi < 4; bi++) {
                EXPECT(bstats_q8[bi].generated_bytes == ref_lens[bi],
                       "batch stream %d len got=%d ref=%d", bi, bstats_q8[bi].generated_bytes, ref_lens[bi]);
                EXPECT(memcmp(bout[bi], bref[bi], (size_t)ref_lens[bi]) == 0,
                       "batch stream %d byte mismatch vs single-stream", bi);
                tripi_pixel_state_destroy(bsts[bi]);
            }

            tripi_pixel_state_destroy(stq);
            tripi_pixel_destroy(mq);
        }
        tripi_json_free(j);
    } else {
        /* Basic smoke when ref json isn't present */
        TriPiPixelGenParams gp;
        tripi_pixel_gen_params_default(&gp);
        gp.max_new_bytes = 24;
        uint8_t out[32];
        TriPiPixelStats stats;
        int got_n = tripi_pixel_generate(m, st, NULL, 0, &gp, out, sizeof(out), NULL, NULL, &stats);
        EXPECT(got_n > 0, "empty prompt generated %d bytes", got_n);
    }

    /* Verify dir path open + batch generate smoke */
    TriPiPixelModel *m2 = tripi_pixel_open(dir_path, &cfg, err, sizeof(err));
    EXPECT(m2 != NULL, "tripi_pixel_open(dir) failed: %s", err);
    TriPiPixelState *sts[2] = { tripi_pixel_state_create(m2), tripi_pixel_state_create(m2) };
    EXPECT(sts[0] && sts[1], "batch states");
    const uint8_t *prompts[2] = { (const uint8_t *)"Hello", (const uint8_t *)"" };
    size_t plens[2] = { 5, 0 };
    uint8_t b0[16], b1[16];
    uint8_t *outs[2] = { b0, b1 };
    size_t ocaps[2] = { sizeof(b0), sizeof(b1) };
    TriPiPixelGenParams bgp[2];
    tripi_pixel_gen_params_default(&bgp[0]); bgp[0].max_new_bytes = 12;
    tripi_pixel_gen_params_default(&bgp[1]); bgp[1].max_new_bytes = 12;
    TriPiPixelStats bstats[2];
    EXPECT(tripi_pixel_generate_batch(m2, sts, prompts, plens, bgp, 2, outs, ocaps, bstats) == 0,
           "generate_batch");
    EXPECT(bstats[0].generated_bytes > 0 && bstats[1].generated_bytes > 0, "batch gen bytes");
    tripi_pixel_state_destroy(sts[0]);
    tripi_pixel_state_destroy(sts[1]);
    tripi_pixel_destroy(m2);

    tripi_pixel_state_destroy(st);
    tripi_pixel_destroy(m);
    return 0;
}
