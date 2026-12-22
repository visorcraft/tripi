/*
 * test_mkkv_npu_semantic.c - Real Bolt E4B document-encoded MKKV v2 semantic recall
 *                            smoke test on live Zhouyi V3 NPU (TNPU0004).
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_engine_c.h"
#include "tripi_gemma4.h"
#include "tripi_mkkv.h"
#include "tripi_stop_match.h"
#include "tripi_tokenizer.h"

static int run_case(TriPiEngine *eng, TriPiGemma4Runner *g4, const TriPiTokenizer *tok,
                    const char *label, const uint8_t *blob, size_t blob_len,
                    int32_t pos_offset, const int32_t *q_ids, int n_q,
                    const TriPiGenParams *gp, bool require_hit) {
    char err[256] = {0};
    TriPiMkkvInjectStats mst;
    memset(&mst, 0, sizeof(mst));
    int rc = -1;
    int32_t *out_ids = NULL;
    int n_out = 0;
    TriPiGenStats st;
    memset(&st, 0, sizeof(st));

    if (blob && blob_len > 0) {
        if (tripi_gemma4_inject_mkkv_v2(g4, blob, blob_len, pos_offset, &mst, err, sizeof(err)) != 0) {
            printf("CASE=%-30s INJECT_ERR=%s\n", label, err);
            return require_hit ? 1 : 0;
        }
        rc = tripi_engine_generate_gemma4_from_kv(
            eng, q_ids, n_q, pos_offset + mst.injected_tokens, gp,
            NULL, NULL, NULL, NULL, NULL, NULL, &out_ids, &n_out, &st);
        tripi_gemma4_slot_detach_active(g4);
        tripi_gemma4_reset(g4);
    } else {
        rc = tripi_engine_generate_ids(eng, q_ids, n_q, gp, NULL, NULL, &out_ids, &n_out, &st);
    }

    size_t tlen = 0;
    char *txt = (rc == 0 && out_ids && n_out > 0) ? tripi_tok_decode(tok, out_ids, n_out, true, &tlen) : strdup("");
    if (txt) {
        for (size_t i = 0; i < tlen; i++) {
            if (txt[i] == '\n' || txt[i] == '\r') txt[i] = ' ';
        }
    }
    bool hit_port = (txt && strstr(txt, "9473") != NULL);
    bool hit_tok  = (txt && strstr(txt, "COBALT-XR7729") != NULL);
    printf("CASE=%-30s rc=%d bytes=%7zu deq=%6.2fms inj=%6.2fms ttft=%7.2fms dec=%5.2f port=%d tok=%d out=\"%s\"\n",
           label, rc, blob_len, mst.dequant_ms, mst.inject_ms, st.ttft_ms, st.decode_tps,
           hit_port ? 1 : 0, hit_tok ? 1 : 0, txt ? txt : "");
    free(txt);
    free(out_ids);
    fflush(stdout);
    if (require_hit && (rc != 0 || !hit_port || !hit_tok)) return 1;
    if (!require_hit && strcmp(label, "arm0_mem_off") == 0 && (rc != 0 || hit_port || hit_tok)) {
        fprintf(stderr, "negative control %s failed (rc=%d hit_port=%d hit_tok=%d)\n",
                label, rc, hit_port ? 1 : 0, hit_tok ? 1 : 0);
        return 1;
    }
    return 0;
}

static void fill_quants(uint8_t *dst, size_t n_layers, uint8_t scope_id, const char *mode) {
    const uint16_t *ids = NULL;
    size_t n = 0;
    tripi_mkkv_scope_layers(scope_id, &ids, &n);
    (void)n_layers;
    for (size_t i = 0; i < n; i++) {
        if (strcmp(mode, "bf16") == 0) {
            dst[i] = 1;
        } else if (strcmp(mode, "int8") == 0) {
            dst[i] = 2;
        } else if (strcmp(mode, "l23bf16") == 0) {
            dst[i] = (ids[i] == 23) ? 1 : 2;
        } else if (strcmp(mode, "l23q8_restq4") == 0) {
            dst[i] = (ids[i] == 23) ? 2 : 3;
        } else {
            dst[i] = 1;
        }
    }
}

int main(int argc, char **argv) {
    const char *gguf = (argc > 1) ? argv[1]
        : "/home/thomas/ai_models/nemotron-3.5-bolt-e4b/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf";
    const char *npu_dir = (argc > 2) ? argv[2]
        : "/home/thomas/ai_models/nemotron-3.5-bolt-e4b-npu-q4t";

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path      = gguf;
    cfg.npu_cache_dir  = npu_dir;
    cfg.n_threads      = 7;
    cfg.tmax           = 4096;
    cfg.npu_policy     = TRIPI_POLICY_ON;
    cfg.gpu_head_policy = TRIPI_POLICY_AUTO;
    cfg.eager_npu      = 1;

    TriPiEngine *eng = tripi_engine_create(&cfg);
    if (!eng) {
        fprintf(stderr, "tripi_engine_create failed\n");
        return 1;
    }
    TriPiGemma4Runner *g4 = tripi_engine_gemma4_runner(eng);
    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    if (!g4 || !tok) {
        fprintf(stderr, "missing gemma4 runner or tokenizer\n");
        tripi_engine_destroy(eng);
        return 1;
    }

    const char *doc_prefix =
        "<|turn>user\n"
        "Document:\n"
        "Engineering memorandum for the Q4 platform rollout. The legacy analytics relay "
        "runs on port 6112 with weekly rotation and stores temporary parquet staging files "
        "in /var/cache/analytics. Meanwhile, the new Project Cobalt gateway listens on port 9473 "
        "and uses authorization token COBALT-XR7729 for service-to-service calls. Telemetry "
        "collectors batch updates every 30 seconds over TLS 1.3 and export Prometheus counters "
        "to the regional hub. Backups run nightly at 02:30 UTC with 14-day retention.\n\n";
    const char *query_suffix =
        "Question: What port and authorization token does Project Cobalt use? "
        "Answer concisely.<turn|>\n<|turn>model\n";
    const char *query_only =
        "<|turn>user\n"
        "Question: What port and authorization token does Project Cobalt use? "
        "Answer concisely.<turn|>\n<|turn>model\n";

    size_t full_cap = strlen(doc_prefix) + strlen(query_suffix) + 1u;
    char *full_prompt = (char *)malloc(full_cap);
    snprintf(full_prompt, full_cap, "%s%s", doc_prefix, query_suffix);

    int32_t *doc_ids = NULL, *q_ids = NULL, *qo_ids = NULL, *full_ids = NULL;
    int32_t n_doc  = tripi_tok_encode(tok, doc_prefix, strlen(doc_prefix), -1, true, &doc_ids);
    int32_t n_q    = tripi_tok_encode(tok, query_suffix, strlen(query_suffix), -1, false, &q_ids);
    int32_t n_qo   = tripi_tok_encode(tok, query_only, strlen(query_only), -1, true, &qo_ids);
    int32_t n_full = tripi_tok_encode(tok, full_prompt, strlen(full_prompt), -1, true, &full_ids);
    printf("TOKENS: n_doc=%d n_q=%d n_qo=%d n_full=%d\n", n_doc, n_q, n_qo, n_full);

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.temperature    = 0.0f;
    gp.max_new        = 48;
    gp.drafter_policy = TRIPI_POLICY_OFF;
    gp.pld_policy     = TRIPI_POLICY_OFF;
    gp.mtp_policy     = TRIPI_POLICY_OFF;

    /* Baseline arms */
    int fails = 0;
    fails += run_case(eng, g4, tok, "arm0_mem_off", NULL, 0, 0, qo_ids, n_qo, &gp, false);
    fails += run_case(eng, g4, tok, "arm1_prompt_text_rag", NULL, 0, 0, full_ids, n_full, &gp, true);

    /* Capture real KV once from exact prefix doc_ids[0..n_doc) */
    tripi_gemma4_slot_detach_active(g4);
    tripi_gemma4_reset(g4);
    if (tripi_gemma4_prefill(g4, doc_ids, n_doc, false, false, 0, NULL, NULL, NULL, NULL) != 0) {
        fprintf(stderr, "doc prefill failed\n");
        return 1;
    }

    struct {
        const char *label;
        uint8_t     scope_id;
        const char *mode;
        int32_t     pos_offset;
        bool        require_hit;
    } specs[] = {
        { "full_0_23_bf16",             TRIPI_MKKV_SCOPE_FULL_0_23,     "bf16",         0,  true  },
        { "full_0_23_int8",             TRIPI_MKKV_SCOPE_FULL_0_23,     "int8",         0,  true  },
        { "fa_plus_22_bf16",            TRIPI_MKKV_SCOPE_FA_PLUS_22,    "bf16",         0,  true  },
        { "fa_plus_22_l23q8_restq4",    TRIPI_MKKV_SCOPE_FA_PLUS_22,    "l23q8_restq4", 0,  true  },
        { "fa_5_11_17_23_bf16",         TRIPI_MKKV_SCOPE_FA_5_11_17_23, "bf16",         0,  true  },
        { "fa_5_11_17_23_int8",         TRIPI_MKKV_SCOPE_FA_5_11_17_23, "int8",         0,  true  },
        { "fa_5_11_17_23_l23bf16",      TRIPI_MKKV_SCOPE_FA_5_11_17_23, "l23bf16",      0,  true  },
        { "fa_5_11_17_23_l23q8_restq4", TRIPI_MKKV_SCOPE_FA_5_11_17_23, "l23q8_restq4", 0,  false },
        { "fa_5_11_17_23_l23bf16_off64",TRIPI_MKKV_SCOPE_FA_5_11_17_23, "l23bf16",      64, true  },
    };
    const size_t n_specs = sizeof(specs) / sizeof(specs[0]);
    uint8_t *blobs[16] = {0};
    size_t   blens[16] = {0};
    for (size_t i = 0; i < n_specs; i++) {
        uint8_t lqs[TRIPI_MKKV_MAX_LAYERS];
        fill_quants(lqs, TRIPI_MKKV_MAX_LAYERS, specs[i].scope_id, specs[i].mode);
        char err[256] = {0};
        if (tripi_gemma4_capture_mkkv_v2(g4, specs[i].scope_id, lqs, n_doc,
                                         &blobs[i], &blens[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "capture failed for %s: %s\n", specs[i].label, err);
            return 1;
        }
    }
    tripi_gemma4_slot_detach_active(g4);
    tripi_gemma4_reset(g4);

    for (size_t i = 0; i < n_specs; i++) {
        fails += run_case(eng, g4, tok, specs[i].label, blobs[i], blens[i], specs[i].pos_offset, q_ids, n_q, &gp,
                          specs[i].require_hit);
        free(blobs[i]);
    }

    free(full_prompt);
    free(doc_ids); free(q_ids); free(qo_ids); free(full_ids);
    tripi_engine_destroy(eng);
    if (fails > 0) {
        fprintf(stderr, "test_mkkv_npu_semantic: %d required positive control(s) FAILED\n", fails);
        return 1;
    }
    return 0;
}
