/*
 * test_smol_engine.c - SmolSwarm-9B (qwen35 dense hybrid) engine, batched decode,
 *                      GDN+KV checkpoint save/restore, and Q8_0 KV regression tests.
 */
#define _GNU_SOURCE

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tripi_engine_c.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"
#include "test_harness.h"

struct TriPiV4Moe *tripi_engine_v4_moe(TriPiEngine *eng);

static double smol_mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Host-testable (no model required): API validation & Q8_0 128K KV sizing math */
int test_smol_engine_api_and_kv(void) {
    int sids[4] = { 0, 1, 2, 3 };
    int pos0s[4] = { 0, 0, 0, 0 };
    int lens[4] = { 1, 1, 1, 1 };
    int32_t ids[4] = { 1, 2, 3, 4 };
    int32_t out_ids[4] = { -1, -1, -1, -1 };
    int32_t drafts[16];
    int n_drafts[4] = { -1, -1, -1, -1 };
    float h_dummy[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    /* NULL engine / invalid args must fail cleanly with negative rc */
    EXPECT(tripi_engine_batch_forward(NULL, 1, sids, pos0s, lens, ids, 0, out_ids, NULL) < 0,
           "batch_forward(NULL) must fail");
    EXPECT(tripi_engine_head_batch_argmax(NULL, h_dummy, 1, out_ids) < 0,
           "head_batch_argmax(NULL) must fail");
    EXPECT(tripi_engine_batch_mtp_draft(NULL, 1, sids, h_dummy, ids, 3, drafts, n_drafts) < 0,
           "batch_mtp_draft(NULL) must fail");

    /* Verify Q8_0 KV sizing for SmolSwarm-9B (8 full-attn layers of 32, NKV=4, HD=256) at 128K:
     * Per-row Q8_0 bytes = (NKV * HD / 32) * 34 = 32 * 34 = 1088 bytes (vs 2048 bytes in FP16).
     * Total K+V for 8 layers at 131072 tokens = 8 * 2 * 131072 * 1088 = 2,281,701,376 bytes (~2.125 GiB). */
    const size_t nkv = 4, hd = 256, n_full = 8, tmax = 131072;
    const size_t row_q8 = (nkv * hd / 32u) * 34u;
    const size_t row_f16 = nkv * hd * 2u;
    const size_t kv_q8_bytes = n_full * 2u * tmax * row_q8;
    const size_t kv_f16_bytes = n_full * 2u * tmax * row_f16;
    EXPECT(row_q8 == 1088u, "Q8_0 KV row bytes for NKV=4 HD=256 must be 1088 (got %zu)", row_q8);
    EXPECT(kv_q8_bytes == 2281701376ULL, "128K Q8_0 KV total must be 2281701376 bytes");
    EXPECT(kv_q8_bytes * 100u < kv_f16_bytes * 55u, "Q8_0 KV must save >45%% vs FP16");
    return 0;
}

/* Hardware/model test (skips when SmolSwarm-9B GGUF is absent):
 * Verifies Q8_0 KV default, can_batch=true, B=4 batched decode parity vs single-stream,
 * turn-boundary GDN+KV checkpoint save/restore (RAM copy + serialize/deserialize),
 * and batched verify snapshot/commit rollback. */
int test_smol_engine_batched_ckpt(void) {
    char root[512], path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(path, sizeof(path), "%s/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf", root);
    if (!path_is_file(path)) { g_skip++; return 0; }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path = path;
    cfg.tmax = 4096;
    cfg.kv_type = -1; /* auto -> must select Q8_0 (1) for qwen35 */
    cfg.npu_policy = TRIPI_POLICY_OFF; /* exact CPU single-stream vs CPU batched parity first */
    cfg.gpu_head_policy = TRIPI_POLICY_OFF;
    cfg.gpu_head_frac = 0.0f;

    TriPiEngine *eng = tripi_engine_create(&cfg);
    EXPECT(eng != NULL, "create SmolSwarm-9B engine");

    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);
    EXPECT(strcmp(info.arch, "qwen35") == 0, "arch must be qwen35");
    EXPECT(info.nl == 32 && info.H == 4096 && info.FF == 12288, "9B geometry mismatch");
    EXPECT(info.kv_type == 1, "qwen35 auto kv_type must be Q8_0 (1), got %d", info.kv_type);
    EXPECT(info.can_batch == true, "qwen35 dense hybrid must set can_batch=true");
    EXPECT(info.has_recurrent == true, "qwen35 must set has_recurrent=true");

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    const char *prompts[4] = {
        "Write a C function to compute the greatest common divisor of two integers using Euclid's algorithm.",
        "Explain how a hash table resolves collisions using open addressing with linear probing.",
        "Describe the difference between a mutex and a semaphore in operating systems.",
        "Write a short C function that reverses a singly linked list in place."
    };
    int32_t *pids[4] = { NULL, NULL, NULL, NULL };
    int32_t  plen[4] = { 0, 0, 0, 0 };
    int32_t  ref_toks[4][8];
    memset(ref_toks, 0, sizeof(ref_toks));

    /* 1. Single-stream reference greedy tokens for all 4 prompts */
    for (int b = 0; b < 4; b++) {
        char fmt_buf[512];
        int fn = snprintf(fmt_buf, sizeof(fmt_buf),
                          "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                          prompts[b]);
        plen[b] = tripi_tok_encode(tok, fmt_buf, (size_t)fn, -1, true, &pids[b]);
        EXPECT(plen[b] > 8, "encode prompt %d", b);

        tripi_engine_reset(eng);
        int32_t t0 = -1;
        EXPECT(tripi_engine_prefill_ex(eng, pids[b], plen[b], 0, true, NULL, &t0) == 0 && t0 >= 0,
               "single-stream prefill %d", b);
        ref_toks[b][0] = t0;
        int32_t cur = t0;
        for (int s = 1; s < 8; s++) {
            int32_t nxt = -1;
            EXPECT(tripi_engine_step_ex(eng, cur, plen[b] + s - 1, NULL, &nxt) == 0 && nxt >= 0,
                   "single-stream step %d.%d", b, s);
            ref_toks[b][s] = nxt;
            cur = nxt;
        }
    }

    /* 2. B=4 batched prefill + 7 decode steps via tripi_engine_batch_forward */
    int sids[4] = { 0, 1, 2, 3 };
    int pos0s[4] = { 0, 0, 0, 0 };
    int lens[4] = { plen[0], plen[1], plen[2], plen[3] };
    int total_pf = plen[0] + plen[1] + plen[2] + plen[3];
    int32_t *flat_pf = (int32_t *)malloc((size_t)total_pf * sizeof(int32_t));
    int32_t *pf_arg  = (int32_t *)malloc((size_t)total_pf * sizeof(int32_t));
    EXPECT(flat_pf != NULL && pf_arg != NULL, "alloc batch prefill buffers");
    int off = 0;
    EXPECT(tripi_engine_bind_context(eng) == 0, "bind SmolSwarm context");
    TriPiV4Moe *m = tripi_engine_v4_moe(eng);
    EXPECT(m != NULL, "SmolSwarm v4_moe handle");
    for (int b = 0; b < 4; b++) {
        EXPECT(tripi_v4_moe_slot_reset(m, sids[b]) == 0, "slot_reset %d", b);
        memcpy(flat_pf + off, pids[b], (size_t)plen[b] * sizeof(int32_t));
        off += plen[b];
    }
    EXPECT(tripi_engine_batch_forward(eng, 4, sids, pos0s, lens, flat_pf, 0, pf_arg, NULL) == 0,
           "B=4 batch prefill");

    int32_t cur_b[4];
    int pos_b[4];
    off = 0;
    for (int b = 0; b < 4; b++) {
        cur_b[b] = pf_arg[off + plen[b] - 1];
        pos_b[b] = plen[b];
        off += plen[b];
        EXPECT(cur_b[b] == ref_toks[b][0], "B=4 prefill parity slot %d: got %d want %d",
               b, cur_b[b], ref_toks[b][0]);
    }
    free(flat_pf);
    free(pf_arg);

    /* Save turn-boundary checkpoint of slot 0 at pos=plen[0] into slot 4 (RAM copy) and serialized blob */
    EXPECT(tripi_v4_moe_slot_copy(m, 4, 0) == 0, "slot_copy 0->4");
    size_t blob_sz = tripi_v4_moe_slot_serialized_size(m, 4);
    EXPECT(blob_sz > 1024u, "serialized GDN+KV checkpoint size > 1 KiB (got %zu)", blob_sz);
    uint8_t *blob = (uint8_t *)malloc(blob_sz);
    size_t wrote = 0;
    EXPECT(blob != NULL && tripi_v4_moe_slot_serialize(m, 4, blob, blob_sz, &wrote) == 0 && wrote == blob_sz,
           "slot_serialize GDN+KV checkpoint");

    /* Run 7 batched decode steps at B=4 and measure throughput */
    double td0 = smol_mono_sec();
    int ones[4] = { 1, 1, 1, 1 };
    int32_t out_b[4];
    for (int s = 1; s < 8; s++) {
        EXPECT(tripi_engine_batch_forward(eng, 4, sids, pos_b, ones, cur_b, 0, out_b, NULL) == 0,
               "B=4 decode step %d", s);
        for (int b = 0; b < 4; b++) {
            EXPECT(out_b[b] == ref_toks[b][s], "B=4 step %d parity slot %d: got %d want %d",
                   s, b, out_b[b], ref_toks[b][s]);
            cur_b[b] = out_b[b];
            pos_b[b]++;
        }
    }
    double td1 = smol_mono_sec();
    printf("    [smol-batch] B=4 decode: 28 toks in %.3fs (%.2f agg tok/s, npu=%d, ckpt=%.2f MiB)\n",
           td1 - td0, 28.0 / (td1 - td0), info.has_npu ? 1 : 0, (double)blob_sz / (1024.0 * 1024.0));

    /* 3. Restore checkpoint from serialized blob into slot 5 and verify exact parity on steps 1..7 */
    int restored_pos = -1;
    EXPECT(tripi_v4_moe_slot_deserialize(m, 5, blob, blob_sz, &restored_pos) == 0 && restored_pos == plen[0],
           "slot_deserialize into slot 5 (pos=%d want %d)", restored_pos, plen[0]);
    free(blob);

    int sid5 = 5;
    int p5 = plen[0];
    int l1 = 1;
    int32_t c5 = ref_toks[0][0];
    for (int s = 1; s < 8; s++) {
        int32_t n5 = -1;
        EXPECT(tripi_engine_batch_forward(eng, 1, &sid5, &p5, &l1, &c5, 0, &n5, NULL) == 0,
               "restored checkpoint step %d", s);
        EXPECT(n5 == ref_toks[0][s], "restored checkpoint parity step %d: got %d want %d",
               s, n5, ref_toks[0][s]);
        c5 = n5;
        p5++;
    }

    /* 4. Batched snapshot + verify + partial commit rollback check on slot 4 */
    int sid4 = 4;
    EXPECT(tripi_v4_moe_batch_snapshot(m, 1, &sid4) == 0, "batch_snapshot slot 4");
    int32_t ver_toks[3] = { ref_toks[0][0], ref_toks[0][1], 999 };
    int32_t ver_out[3]  = { -1, -1, -1 };
    int p4 = plen[0];
    int l3 = 3;
    EXPECT(tripi_engine_batch_forward(eng, 1, &sid4, &p4, &l3, ver_toks, 1, ver_out, NULL) == 0,
           "batch verify 3 tokens on slot 4");
    EXPECT(ver_out[0] == ref_toks[0][1] && ver_out[1] == ref_toks[0][2],
           "batch verify greedy match: got (%d,%d) want (%d,%d)",
           ver_out[0], ver_out[1], ref_toks[0][1], ref_toks[0][2]);
    int n_acc = 2, m_ver = 3;
    EXPECT(tripi_v4_moe_batch_commit(m, 1, &sid4, &p4, &n_acc, &m_ver) == 0,
           "batch_commit partial accept (2 of 3)");
    int p4_after = plen[0] + 2;
    int32_t c4_after = ref_toks[0][2];
    int32_t n4_after = -1;
    EXPECT(tripi_engine_batch_forward(eng, 1, &sid4, &p4_after, &l1, &c4_after, 0, &n4_after, NULL) == 0,
           "post-rollback step on slot 4");
    EXPECT(n4_after == ref_toks[0][3], "post-rollback GDN+KV parity: got %d want %d",
           n4_after, ref_toks[0][3]);

    for (int b = 0; b < 4; b++) free(pids[b]);
    tripi_v4_moe_slot_free_all(m);
    tripi_engine_unbind_context(eng);
    tripi_engine_destroy(eng);

    /* 5. NPU+GPU B=4 batched decode throughput & checkpoint parity (if npu-q4t cache exists) */
    char npu_dir[1024];
    snprintf(npu_dir, sizeof(npu_dir), "%s/smolswarm-9b/npu-q4t/tripi_dense27b.tnpu", root);
    if (path_is_file(npu_dir)) {
        TriPiEngineConfig ncfg;
        tripi_engine_config_default(&ncfg);
        ncfg.gguf_path = path;
        ncfg.tmax = 4096;
        ncfg.kv_type = 1;
        ncfg.npu_policy = TRIPI_POLICY_ON;
        ncfg.eager_npu = 1;
        ncfg.gpu_head_policy = TRIPI_POLICY_ON;
        ncfg.gpu_head_frac = 0.25f;
        TriPiEngine *neng = tripi_engine_create(&ncfg);
        EXPECT(neng != NULL, "create NPU+GPU SmolSwarm-9B engine");
        TriPiEngineInfo ninfo;
        tripi_engine_info(neng, &ninfo);
        EXPECT(ninfo.has_npu && ninfo.can_batch, "NPU+GPU engine must have has_npu && can_batch");

        const TriPiTokenizer *ntok = tripi_engine_tokenizer(neng);
        int32_t *npids[4] = { NULL, NULL, NULL, NULL };
        int32_t  nplen[4] = { 0, 0, 0, 0 };
        int ntot = 0;
        for (int b = 0; b < 4; b++) {
            char fbuf[512];
            int fn = snprintf(fbuf, sizeof(fbuf),
                              "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                              prompts[b]);
            nplen[b] = tripi_tok_encode(ntok, fbuf, (size_t)fn, -1, true, &npids[b]);
            EXPECT(nplen[b] > 8, "encode NPU prompt %d", b);
            ntot += nplen[b];
        }
        int32_t *nflat = (int32_t *)malloc((size_t)ntot * sizeof(int32_t));
        int32_t *narg  = (int32_t *)malloc((size_t)ntot * sizeof(int32_t));
        EXPECT(nflat != NULL && narg != NULL, "alloc NPU batch prefill buffers");
        int noff = 0;
        EXPECT(tripi_engine_bind_context(neng) == 0, "bind NPU+GPU SmolSwarm context");
        TriPiV4Moe *nm = tripi_engine_v4_moe(neng);
        EXPECT(nm != NULL, "NPU SmolSwarm v4_moe handle");
        for (int b = 0; b < 4; b++) {
            EXPECT(tripi_v4_moe_slot_reset(nm, sids[b]) == 0, "NPU slot_reset %d", b);
            memcpy(nflat + noff, npids[b], (size_t)nplen[b] * sizeof(int32_t));
            noff += nplen[b];
        }
        int nlens[4] = { nplen[0], nplen[1], nplen[2], nplen[3] };
        int npos0[4] = { 0, 0, 0, 0 };
        EXPECT(tripi_engine_batch_forward(neng, 4, sids, npos0, nlens, nflat, 0, narg, NULL) == 0,
               "NPU B=4 batch prefill");
        int32_t ncur[4], nref0[16];
        int npos[4];
        noff = 0;
        for (int b = 0; b < 4; b++) {
            ncur[b] = narg[noff + nplen[b] - 1];
            npos[b] = nplen[b];
            noff += nplen[b];
            EXPECT(ncur[b] >= 0 && ncur[b] < ninfo.vocab, "NPU B=4 valid first tok %d", b);
        }
        free(nflat);
        free(narg);
        nref0[0] = ncur[0];
        EXPECT(tripi_v4_moe_slot_copy(nm, 4, 0) == 0, "NPU slot_copy 0->4");

        double nt0 = smol_mono_sec();
        for (int s = 1; s < 16; s++) {
            int32_t nout[4];
            EXPECT(tripi_engine_batch_forward(neng, 4, sids, npos, ones, ncur, 0, nout, NULL) == 0,
                   "NPU B=4 decode step %d", s);
            for (int b = 0; b < 4; b++) {
                EXPECT(nout[b] >= 0 && nout[b] < ninfo.vocab, "NPU B=4 valid tok %d.%d", b, s);
                ncur[b] = nout[b];
                npos[b]++;
            }
            nref0[s] = ncur[0];
        }
        double nt1 = smol_mono_sec();
        size_t dlen = 0;
        char *dtxt = tripi_tok_decode(ntok, nref0, 16, false, &dlen);
        printf("    [smol-batch-npu] B=4 decode: 60 toks in %.3fs (%.2f agg tok/s, gpu=%d) sample0=\"%.40s\"\n",
               nt1 - nt0, 60.0 / (nt1 - nt0), ninfo.has_gpu_head ? 1 : 0, dtxt ? dtxt : "");
        free(dtxt);

        /* Verify slot 4 checkpoint continuation matches slot 0 on NPU */
        int sid4n = 4, p4n = nplen[0], l1n = 1;
        int32_t c4n = nref0[0];
        for (int s = 1; s < 8; s++) {
            int32_t nxt = -1;
            EXPECT(tripi_engine_batch_forward(neng, 1, &sid4n, &p4n, &l1n, &c4n, 0, &nxt, NULL) == 0,
                   "NPU ckpt step %d", s);
            EXPECT(nxt == nref0[s], "NPU ckpt parity step %d: got %d want %d", s, nxt, nref0[s]);
            c4n = nxt;
            p4n++;
        }

        for (int b = 0; b < 4; b++) free(npids[b]);
        tripi_v4_moe_slot_free_all(nm);
        tripi_engine_unbind_context(neng);
        tripi_engine_destroy(neng);
    }
    return 0;
}
