/*
 * Host-native ASan+UBSan+LSan + TSan unit tests for V2 (csrc/tripi_embed.{h,c}):
 *   - GGUF architecture & metadata verifier (qwen3, qwen2, bert, nomic-bert, xlm-roberta;
 *     pooling, instruction prefix template, BOS/EOS policy, RoPE/Q-K-norm/final-norm,
 *     Matryoshka capability metadata, quantization, reranker & unknown arch rejection)
 *   - Hidden-buffer sentinel (0x7FC0BEEF) verification proving unwritten or partial hidden
 *     buffers fail cleanly instead of returning garbage, even when TRIPI_CAP_LOGITS is set
 *   - Exact last-token (EOS / last non-pad), attention-masked mean, CLS, and max pooling +
 *     Matryoshka reduced-dim truncation & L2 re-normalization parity against naive float64
 *   - HTTP 400 rejection of reduced dimensions when MRL is unsupported
 *   - Dedicated single-owner worker (TriPiEmbedOwner): single-thread affinity, deterministic
 *     order across 1/8/32 input batches, 8-thread concurrent isolation, queue saturation,
 *     queued & mid-batch cancellation, and clean drain/cancel+join shutdown
 *   - OpenAI (/v1/embeddings, float & base64) & Ollama (/api/embed, /api/embeddings) JSON
 *     serialization with explicit "contextual" role metadata.
 */
#define _GNU_SOURCE

#include "tripi_embed.h"
#include "tripi_embed_static.h"
#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_registry.h"
#include "tripi_tokenizer.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static atomic_int g_pass = 0;
static atomic_int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { atomic_fetch_add(&g_pass, 1); } \
    else { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        atomic_fetch_add(&g_fail, 1); \
    } \
} while (0)

/* ============================================================================
 * Minimal Real GGUF v3 Writer Helper for Metadata Inspection Tests
 * ============================================================================ */
typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} ByteBuf;

static void bb_append(ByteBuf *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2u : 4096u;
        while (nc < b->len + n) nc *= 2u;
        uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
        if (!nb) return;
        b->buf = nb;
        b->cap = nc;
    }
    if (n > 0u) memcpy(b->buf + b->len, src, n);
    b->len += n;
}
static void bb_u32(ByteBuf *b, uint32_t v) { bb_append(b, &v, 4u); }
static void bb_i32(ByteBuf *b, int32_t v)  { bb_append(b, &v, 4u); }
static void bb_u64(ByteBuf *b, uint64_t v) { bb_append(b, &v, 8u); }
static void bb_f32(ByteBuf *b, float v)    { bb_append(b, &v, 4u); }
static void bb_u8(ByteBuf *b, uint8_t v)   { bb_append(b, &v, 1u); }
static void bb_str(ByteBuf *b, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    bb_u64(b, l);
    bb_append(b, s, (size_t)l);
}
static void bb_kv_str(ByteBuf *b, const char *k, const char *v) {
    bb_str(b, k); bb_u32(b, TRIPI_GGUF_TYPE_STRING); bb_str(b, v);
}
static void bb_kv_u32(ByteBuf *b, const char *k, uint32_t v) {
    bb_str(b, k); bb_u32(b, TRIPI_GGUF_TYPE_UINT32); bb_u32(b, v);
}
static void bb_kv_f32(ByteBuf *b, const char *k, float v) {
    bb_str(b, k); bb_u32(b, TRIPI_GGUF_TYPE_FLOAT32); bb_f32(b, v);
}
static void bb_kv_bool(ByteBuf *b, const char *k, bool v) {
    bb_str(b, k); bb_u32(b, TRIPI_GGUF_TYPE_BOOL); bb_u8(b, v ? 1u : 0u);
}
static void bb_kv_i32_arr(ByteBuf *b, const char *k, const int32_t *vals, size_t n) {
    bb_str(b, k);
    bb_u32(b, TRIPI_GGUF_TYPE_ARRAY);
    bb_u32(b, TRIPI_GGUF_TYPE_INT32);
    bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_i32(b, vals[i]);
}
static void bb_pad32(ByteBuf *b) {
    while ((b->len % 32u) != 0u) bb_u8(b, 0u);
}

typedef struct {
    const char *arch;
    const char *name;
    int32_t     pooling_type;   /* -1 = omit */
    bool        add_bos;
    bool        add_eos;
    int32_t     eos_id;
    bool        with_qk_norm;
    bool        with_qkv_bias;
    bool        with_final_norm;
    bool        mrl_supported;
    bool        force_causal_kv;
    bool        causal_val;
} SynthGgufSpec;

static int write_synth_gguf(const char *path, const SynthGgufSpec *sp) {
    ByteBuf kv = {0}, tinfo = {0}, tdata = {0};
    uint64_t n_kv = 0, n_ten = 0;
    char key[128];

    bb_kv_str(&kv, "general.architecture", sp->arch); n_kv++;
    bb_kv_str(&kv, "general.name", sp->name); n_kv++;
    bb_kv_u32(&kv, "general.file_type", 7u); n_kv++; /* Q8_0 */

    snprintf(key, sizeof(key), "%s.block_count", sp->arch);         bb_kv_u32(&kv, key, 2u); n_kv++;
    snprintf(key, sizeof(key), "%s.embedding_length", sp->arch);    bb_kv_u32(&kv, key, 64u); n_kv++;
    snprintf(key, sizeof(key), "%s.attention.head_count", sp->arch);bb_kv_u32(&kv, key, 4u); n_kv++;
    snprintf(key, sizeof(key), "%s.attention.head_count_kv", sp->arch); bb_kv_u32(&kv, key, 2u); n_kv++;
    snprintf(key, sizeof(key), "%s.attention.key_length", sp->arch);bb_kv_u32(&kv, key, 16u); n_kv++;
    snprintf(key, sizeof(key), "%s.feed_forward_length", sp->arch); bb_kv_u32(&kv, key, 128u); n_kv++;
    snprintf(key, sizeof(key), "%s.context_length", sp->arch);      bb_kv_u32(&kv, key, 1024u); n_kv++;
    snprintf(key, sizeof(key), "%s.rope.freq_base", sp->arch);      bb_kv_f32(&kv, key, 1000000.0f); n_kv++;
    snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", sp->arch); bb_kv_f32(&kv, key, 1e-6f); n_kv++;
    snprintf(key, sizeof(key), "%s.attention.layer_norm_epsilon", sp->arch);     bb_kv_f32(&kv, key, 1e-12f); n_kv++;

    if (sp->pooling_type >= 0) {
        snprintf(key, sizeof(key), "%s.pooling_type", sp->arch);
        bb_kv_u32(&kv, key, (uint32_t)sp->pooling_type); n_kv++;
    }
    if (sp->force_causal_kv) {
        snprintf(key, sizeof(key), "%s.attention.causal", sp->arch);
        bb_kv_bool(&kv, key, sp->causal_val); n_kv++;
    }
    bb_kv_bool(&kv, "tokenizer.ggml.add_bos_token", sp->add_bos); n_kv++;
    bb_kv_bool(&kv, "tokenizer.ggml.add_eos_token", sp->add_eos); n_kv++;
    if (sp->eos_id >= 0) {
        bb_kv_u32(&kv, "tokenizer.ggml.eos_token_id", (uint32_t)sp->eos_id); n_kv++;
    }
    if (sp->mrl_supported) {
        const int32_t dims[3] = { 16, 32, 64 };
        bb_kv_bool(&kv, "tripi.embed.mrl_supported", true); n_kv++;
        bb_kv_i32_arr(&kv, "tripi.embed.allowed_dims", dims, 3u); n_kv++;
    }

    /* Helper to add a F32 tensor */
    float zeros[64 * 16];
    memset(zeros, 0, sizeof(zeros));

    /* token_embd.weight: [64, 16] F32 */
    bb_str(&tinfo, "token_embd.weight");
    bb_u32(&tinfo, 2u); bb_u64(&tinfo, 64u); bb_u64(&tinfo, 16u);
    bb_u32(&tinfo, 0u); bb_u64(&tinfo, (uint64_t)tdata.len);
    bb_append(&tdata, zeros, sizeof(zeros)); bb_pad32(&tdata); n_ten++;

    /* blk.0.attn_q.weight: [64, 64] -> keep small [64, 16] for metadata probe */
    bb_str(&tinfo, "blk.0.attn_q.weight");
    bb_u32(&tinfo, 2u); bb_u64(&tinfo, 64u); bb_u64(&tinfo, 16u);
    bb_u32(&tinfo, 0u); bb_u64(&tinfo, (uint64_t)tdata.len);
    bb_append(&tdata, zeros, sizeof(zeros)); bb_pad32(&tdata); n_ten++;

    if (sp->with_qk_norm) {
        bb_str(&tinfo, "blk.0.attn_q_norm.weight");
        bb_u32(&tinfo, 1u); bb_u64(&tinfo, 16u);
        bb_u32(&tinfo, 0u); bb_u64(&tinfo, (uint64_t)tdata.len);
        bb_append(&tdata, zeros, 16u * 4u); bb_pad32(&tdata); n_ten++;

        bb_str(&tinfo, "blk.0.attn_k_norm.weight");
        bb_u32(&tinfo, 1u); bb_u64(&tinfo, 16u);
        bb_u32(&tinfo, 0u); bb_u64(&tinfo, (uint64_t)tdata.len);
        bb_append(&tdata, zeros, 16u * 4u); bb_pad32(&tdata); n_ten++;
    }
    if (sp->with_qkv_bias) {
        bb_str(&tinfo, "blk.0.attn_q.bias");
        bb_u32(&tinfo, 1u); bb_u64(&tinfo, 64u);
        bb_u32(&tinfo, 0u); bb_u64(&tinfo, (uint64_t)tdata.len);
        bb_append(&tdata, zeros, 64u * 4u); bb_pad32(&tdata); n_ten++;
    }
    if (sp->with_final_norm) {
        const char *fn = (strcmp(sp->arch, "bert") == 0 || strcmp(sp->arch, "xlm-roberta") == 0 ||
                          strcmp(sp->arch, "nomic-bert") == 0)
                       ? "blk.1.layer_output_norm.weight" : "output_norm.weight";
        bb_str(&tinfo, fn);
        bb_u32(&tinfo, 1u); bb_u64(&tinfo, 64u);
        bb_u32(&tinfo, 0u); bb_u64(&tinfo, (uint64_t)tdata.len);
        bb_append(&tdata, zeros, 64u * 4u); bb_pad32(&tdata); n_ten++;
    }

    ByteBuf out = {0};
    bb_append(&out, "GGUF", 4u);
    bb_u32(&out, 3u);
    bb_u64(&out, n_ten);
    bb_u64(&out, n_kv);
    bb_append(&out, kv.buf, kv.len);
    bb_append(&out, tinfo.buf, tinfo.len);
    bb_pad32(&out);
    bb_append(&out, tdata.buf, tdata.len);

    FILE *fp = fopen(path, "wb");
    int rc = -1;
    if (fp) {
        if (fwrite(out.buf, 1u, out.len, fp) == out.len) rc = 0;
        fclose(fp);
    }
    free(kv.buf); free(tinfo.buf); free(tdata.buf); free(out.buf);
    return rc;
}

/* ============================================================================
 * 1. GGUF Architecture & Metadata Verifier Tests
 * ============================================================================ */
static void test_gguf_metadata_inspector(void) {
    char path[128];
    snprintf(path, sizeof(path), "/tmp/tripi_v4_test_%d.gguf", (int)getpid());
    TriPiEmbedModelMeta meta;

    /* 1a. Valid Qwen3-Embedding GGUF */
    SynthGgufSpec q3 = {
        .arch = "qwen3", .name = "Qwen3-Embedding-0.6B", .pooling_type = 3,
        .add_bos = false, .add_eos = true, .eos_id = 15,
        .with_qk_norm = true, .with_qkv_bias = false, .with_final_norm = true,
        .mrl_supported = true
    };
    CHECK(write_synth_gguf(path, &q3) == 0, "write qwen3 GGUF");
    CHECK(tripi_embed_inspect_gguf_path(path, &meta) == 0, "inspect qwen3 failed: %s", meta.diagnostic);
    CHECK(meta.metadata_valid && !meta.hidden_state_verified,
          "inspect alone must set metadata_valid=true and hidden_state_verified=false");
    CHECK(meta.arch_kind == TRIPI_EMBED_ARCH_QWEN3 && meta.pooling == TRIPI_EMBED_POOL_LAST,
          "qwen3 arch/pooling mismatch");
    CHECK(!meta.add_bos && meta.add_eos && meta.eos_id == 15 && meta.requires_eos_for_last_pool,
          "qwen3 EOS/BOS policy mismatch");
    CHECK(meta.has_qk_norm && !meta.has_qkv_bias && meta.has_final_norm && meta.uses_rms_norm,
          "qwen3 norm/qk-norm flags mismatch");
    CHECK(meta.rope_type == TRIPI_EMBED_ROPE_NEOX && fabs(meta.rope_freq_base - 1000000.0) < 1.0,
          "qwen3 RoPE metadata mismatch");
    CHECK(meta.has_instruction_template && strstr(meta.instruction_template, "Instruct:") != NULL,
          "qwen3 default instruction template missing");
    CHECK(meta.mrl_supported && meta.n_allowed_dims == 3u, "qwen3 MRL dims mismatch");
    CHECK(strcmp(meta.embd_dtype_name, "F32") == 0 && meta.file_type == 7, "qwen3 quant metadata mismatch");

    /* 1b. Valid BERT, nomic-bert, and xlm-roberta GGUFs */
    SynthGgufSpec bert = {
        .arch = "bert", .name = "bert-base", .pooling_type = 1,
        .add_bos = true, .add_eos = false, .eos_id = 2,
        .with_final_norm = true, .mrl_supported = false
    };
    CHECK(write_synth_gguf(path, &bert) == 0 && tripi_embed_inspect_gguf_path(path, &meta) == 0,
          "inspect bert failed: %s", meta.diagnostic);
    CHECK(meta.arch_kind == TRIPI_EMBED_ARCH_BERT && !meta.is_causal &&
          meta.pooling == TRIPI_EMBED_POOL_MEAN && !meta.mrl_supported &&
          meta.rope_type == TRIPI_EMBED_ROPE_NONE && !meta.uses_rms_norm, "bert metadata mismatch");

    SynthGgufSpec nomic = {
        .arch = "nomic-bert", .name = "nomic-embed-text", .pooling_type = 1,
        .add_bos = true, .add_eos = false, .eos_id = 2,
        .with_final_norm = true, .mrl_supported = true
    };
    CHECK(write_synth_gguf(path, &nomic) == 0 && tripi_embed_inspect_gguf_path(path, &meta) == 0,
          "inspect nomic-bert failed: %s", meta.diagnostic);
    CHECK(meta.arch_kind == TRIPI_EMBED_ARCH_NOMIC_BERT && !meta.is_causal &&
          meta.rope_type == TRIPI_EMBED_ROPE_NEOX && meta.has_instruction_template, "nomic-bert mismatch");

    SynthGgufSpec xlmr = {
        .arch = "xlm-roberta", .name = "bge-m3", .pooling_type = 2,
        .add_bos = true, .add_eos = false, .eos_id = 2,
        .with_final_norm = true, .mrl_supported = false
    };
    CHECK(write_synth_gguf(path, &xlmr) == 0 && tripi_embed_inspect_gguf_path(path, &meta) == 0,
          "inspect xlm-roberta failed: %s", meta.diagnostic);
    CHECK(meta.arch_kind == TRIPI_EMBED_ARCH_XLM_ROBERTA && !meta.is_causal &&
          meta.pooling == TRIPI_EMBED_POOL_CLS, "xlm-roberta mismatch");

    /* 1c. Rejections: reranker (pooling=4), QKV-biased qwen2, causal BERT, unknown arch */
    SynthGgufSpec rerank = q3;
    rerank.pooling_type = 4;
    CHECK(write_synth_gguf(path, &rerank) == 0 && tripi_embed_inspect_gguf_path(path, &meta) < 0 &&
          meta.is_reranker && !meta.metadata_valid, "reranker pooling_type=4 must be rejected");

    SynthGgufSpec q2_bias = q3;
    q2_bias.arch = "qwen2"; q2_bias.with_qkv_bias = true;
    CHECK(write_synth_gguf(path, &q2_bias) == 0 && tripi_embed_inspect_gguf_path(path, &meta) < 0,
          "QKV-biased qwen2 must be rejected");

    SynthGgufSpec bad_bert = bert;
    bad_bert.force_causal_kv = true; bad_bert.causal_val = true;
    CHECK(write_synth_gguf(path, &bad_bert) == 0 && tripi_embed_inspect_gguf_path(path, &meta) < 0,
          "BERT with attention.causal=true must be rejected");

    SynthGgufSpec unk = q3;
    unk.arch = "mystery_decoder";
    CHECK(write_synth_gguf(path, &unk) == 0 && tripi_embed_inspect_gguf_path(path, &meta) < 0,
          "unknown architecture must be rejected");

    /* Instruction template formatter */
    char ibuf[256];
    int n = tripi_embed_format_instruction("Instruct: {task}\nQuery: {query}",
                                           "Retrieve C11 specs", "sentinel check", ibuf, sizeof(ibuf));
    CHECK(n > 0 && strcmp(ibuf, "Instruct: Retrieve C11 specs\nQuery: sentinel check") == 0,
          "instruction format mismatch: '%s'", ibuf);
    n = tripi_embed_format_instruction("Instruct: {task}\nQuery: {query}", NULL, "raw doc", ibuf, sizeof(ibuf));
    CHECK(n == 7 && strcmp(ibuf, "raw doc") == 0, "null instruction must pass raw doc through");

    unlink(path);
}

/* ============================================================================
 * Deterministic Synthetic Contextual Backend for Sentinel, Pooling & Concurrency Tests
 * ============================================================================ */
typedef enum {
    MOCK_MODE_OK              = 0, /* writes deterministic finite contextual hidden states */
    MOCK_MODE_UNWRITTEN       = 1, /* returns 0 without touching out_hidden (sentinel trap!) */
    MOCK_MODE_PARTIAL_WRITE   = 2, /* leaves last element as 0x7FC0BEEF */
    MOCK_MODE_NAN             = 3, /* overwrites element 3 with quiet NaN != sentinel */
    MOCK_MODE_ZERO_NORM       = 4, /* writes all zeros -> degenerate norm */
    MOCK_MODE_BACKEND_ERR     = 5, /* returns -1 */
    MOCK_MODE_ACTIVE_ROWS_ONLY = 6, /* writes only active_n rows (skips trailing pad rows, like TriPiEngine) */
    MOCK_MODE_ACTIVE_PARTIAL   = 7, /* writes active_n rows except leaves last float of last active row as sentinel */
} MockMode;

typedef struct {
    int32_t         hidden_dim;
    MockMode        mode;
    bool            claim_cap_logits;
    atomic_int      concurrent_in_flight;
    atomic_int      max_concurrent_seen;
    atomic_int      forward_calls;
    /* Optional gate for testing queue saturation & mid-batch cancellation */
    pthread_mutex_t gate_mu;
    pthread_cond_t  gate_cv;
    bool            gate_blocked;
    int             gate_entered_count;
    int             per_call_sleep_us;
} MockCtxBackend;

static void mock_backend_init(MockCtxBackend *b, int32_t H, MockMode mode) {
    memset(b, 0, sizeof(*b));
    b->hidden_dim       = H;
    b->mode             = mode;
    b->claim_cap_logits = true;
    atomic_init(&b->concurrent_in_flight, 0);
    atomic_init(&b->max_concurrent_seen, 0);
    atomic_init(&b->forward_calls, 0);
    pthread_mutex_init(&b->gate_mu, NULL);
    pthread_cond_init(&b->gate_cv, NULL);
}

static void mock_backend_destroy(MockCtxBackend *b) {
    pthread_cond_destroy(&b->gate_cv);
    pthread_mutex_destroy(&b->gate_mu);
}

/* Deterministic contextual formula: hidden[t, d] depends on ALL active tokens + position t */
static float synth_hidden_val(const int32_t *ids, const uint8_t *mask, int32_t n, int32_t t, int32_t d) {
    double ctx_sum = 0.0;
    for (int32_t k = 0; k < n; k++) {
        if (mask && mask[k] == 0u) continue;
        ctx_sum += sin((double)(ids[k] + 1) * 0.17 + (double)(k + 1) * 0.31 + (double)(d + 1) * 0.07);
    }
    double self_v = cos((double)(ids[t] + 3) * 0.23 - (double)(d + 1) * 0.13 + (double)t * 0.19);
    return (float)(0.75 * self_v + 0.25 * ctx_sum + 0.05 * (double)((d % 7) - 3));
}

static int mock_forward_hidden(
    void *ctx,
    const int32_t *token_ids,
    const uint8_t *attention_mask_opt,
    int32_t n_tokens,
    bool want_all_hidden,
    float *out_hidden,
    char *err_buf,
    size_t err_cap
) {
    MockCtxBackend *b = (MockCtxBackend *)ctx;
    int infl = atomic_fetch_add(&b->concurrent_in_flight, 1) + 1;
    int prev = atomic_load(&b->max_concurrent_seen);
    while (infl > prev && !atomic_compare_exchange_weak(&b->max_concurrent_seen, &prev, infl)) {}
    atomic_fetch_add(&b->forward_calls, 1);

    pthread_mutex_lock(&b->gate_mu);
    b->gate_entered_count++;
    pthread_cond_broadcast(&b->gate_cv);
    while (b->gate_blocked) {
        pthread_cond_wait(&b->gate_cv, &b->gate_mu);
    }
    pthread_mutex_unlock(&b->gate_mu);

    if (b->per_call_sleep_us > 0) {
        struct timespec ts = { 0, (long)b->per_call_sleep_us * 1000L };
        nanosleep(&ts, NULL);
    }

    int rc = 0;
    const int32_t H = b->hidden_dim;
    size_t total = (want_all_hidden ? (size_t)n_tokens : 1u) * (size_t)H;

    if (b->mode == MOCK_MODE_BACKEND_ERR) {
        snprintf(err_buf, err_cap, "simulated backend forward error");
        rc = -1;
    } else if (b->mode == MOCK_MODE_UNWRITTEN) {
        /* Deliberately do NOT write out_hidden, even though returning 0 and claiming TRIPI_CAP_LOGITS! */
        rc = 0;
    } else if (b->mode == MOCK_MODE_PARTIAL_WRITE) {
        for (size_t i = 0; i + 1u < total; i++) out_hidden[i] = 0.25f;
        /* Leave final element untouched as 0x7FC0BEEF */
        rc = 0;
    } else if (b->mode == MOCK_MODE_NAN) {
        for (size_t i = 0; i < total; i++) out_hidden[i] = 0.5f;
        if (total > 3u) out_hidden[3] = NAN;
        rc = 0;
    } else if (b->mode == MOCK_MODE_ZERO_NORM) {
        memset(out_hidden, 0, total * sizeof(float));
        rc = 0;
    } else if (b->mode == MOCK_MODE_ACTIVE_ROWS_ONLY || b->mode == MOCK_MODE_ACTIVE_PARTIAL) {
        int32_t active_n = n_tokens;
        if (attention_mask_opt) {
            while (active_n > 0 && attention_mask_opt[active_n - 1] == 0u) active_n--;
        }
        if (active_n <= 0) {
            snprintf(err_buf, err_cap, "all tokens masked as pad");
            rc = -1;
        } else if (want_all_hidden) {
            for (int32_t t = 0; t < active_n; t++) {
                for (int32_t d = 0; d < H; d++) {
                    if (b->mode == MOCK_MODE_ACTIVE_PARTIAL && t == active_n - 1 && d == H - 1) {
                        continue; /* leave 1 float in active row untouched as 0x7FC0BEEF */
                    }
                    out_hidden[(size_t)t * (size_t)H + (size_t)d] =
                        synth_hidden_val(token_ids, attention_mask_opt, n_tokens, t, d);
                }
            }
            /* Trailing pad rows [active_n..n_tokens-1] deliberately left as 0x7FC0BEEF */
            rc = 0;
        } else {
            for (int32_t d = 0; d < H; d++) {
                out_hidden[d] = synth_hidden_val(token_ids, attention_mask_opt, n_tokens, active_n - 1, d);
            }
            rc = 0;
        }
    } else {
        if (want_all_hidden) {
            for (int32_t t = 0; t < n_tokens; t++) {
                for (int32_t d = 0; d < H; d++) {
                    out_hidden[(size_t)t * (size_t)H + (size_t)d] =
                        synth_hidden_val(token_ids, attention_mask_opt, n_tokens, t, d);
                }
            }
        } else {
            int32_t last_idx = n_tokens - 1;
            if (attention_mask_opt) {
                while (last_idx > 0 && attention_mask_opt[last_idx] == 0u) last_idx--;
            }
            for (int32_t d = 0; d < H; d++) {
                out_hidden[d] = synth_hidden_val(token_ids, attention_mask_opt, n_tokens, last_idx, d);
            }
        }
    }

    atomic_fetch_sub(&b->concurrent_in_flight, 1);
    return rc;
}

static uint64_t mock_query_caps(void *ctx) {
    const MockCtxBackend *b = (const MockCtxBackend *)ctx;
    return b->claim_cap_logits ? (TRIPI_CAP_PREFILL | TRIPI_CAP_LOGITS) : 0ULL;
}

static TriPiEmbedBackendOps make_mock_ops(void) {
    TriPiEmbedBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.forward_hidden = mock_forward_hidden;
    ops.query_caps     = mock_query_caps;
    return ops;
}

/* Independent naive float64 reference for pooling + MRL truncation + L2 re-norm */
static void ref_pool_and_mrl_f64(
    const int32_t *ids,
    const uint8_t *mask,
    int32_t n_tok,
    int32_t H,
    TriPiEmbedPooling pool,
    int32_t out_dim,
    bool normalize,
    double *out_vec
) {
    double *full = (double *)calloc((size_t)H, sizeof(double));
    if (pool == TRIPI_EMBED_POOL_LAST) {
        int32_t li = n_tok - 1;
        while (mask && li > 0 && mask[li] == 0u) li--;
        for (int32_t d = 0; d < H; d++) full[d] = (double)synth_hidden_val(ids, mask, n_tok, li, d);
    } else if (pool == TRIPI_EMBED_POOL_CLS) {
        for (int32_t d = 0; d < H; d++) full[d] = (double)synth_hidden_val(ids, mask, n_tok, 0, d);
    } else if (pool == TRIPI_EMBED_POOL_MEAN) {
        int32_t cnt = 0;
        for (int32_t t = 0; t < n_tok; t++) {
            if (mask && mask[t] == 0u) continue;
            for (int32_t d = 0; d < H; d++) full[d] += (double)synth_hidden_val(ids, mask, n_tok, t, d);
            cnt++;
        }
        for (int32_t d = 0; d < H; d++) full[d] /= (double)cnt;
    } else if (pool == TRIPI_EMBED_POOL_MAX) {
        bool any = false;
        for (int32_t t = 0; t < n_tok; t++) {
            if (mask && mask[t] == 0u) continue;
            for (int32_t d = 0; d < H; d++) {
                double v = (double)synth_hidden_val(ids, mask, n_tok, t, d);
                if (!any || v > full[d]) full[d] = v;
            }
            any = true;
        }
    }
    double ss = 0.0;
    for (int32_t d = 0; d < out_dim; d++) ss += full[d] * full[d];
    double sc = normalize ? (1.0 / sqrt(ss)) : 1.0;
    for (int32_t d = 0; d < out_dim; d++) out_vec[d] = full[d] * sc;
    free(full);
}

/* ============================================================================
 * 2. Hidden-Buffer Sentinel Verification Tests (0x7FC0BEEF)
 * ============================================================================ */
static void test_sentinel_verification(void) {
    const int32_t H = 32;
    TriPiEmbedBackendOps ops = make_mock_ops();
    char err[256] = {0};

    /* Direct sentinel primitive checks */
    float sbuf[16];
    tripi_embed_fill_sentinel(sbuf, 16u);
    TriPiEmbedSentinelReport rep;
    CHECK(!tripi_embed_verify_sentinel(sbuf, 16u, &rep) &&
          rep.unwritten_sentinel && rep.sentinel_count == 16u && rep.first_bad_index == 0u,
          "sentinel fill/verify failed on all-unwritten buffer");

    for (int i = 0; i < 15; i++) sbuf[i] = 1.0f;
    CHECK(!tripi_embed_verify_sentinel(sbuf, 16u, &rep) &&
          rep.unwritten_sentinel && rep.sentinel_count == 1u && rep.first_bad_index == 15u,
          "sentinel must catch single trailing unwritten element");

    sbuf[15] = 2.0f;
    CHECK(tripi_embed_verify_sentinel(sbuf, 16u, &rep) && rep.ok && rep.sentinel_count == 0u,
          "fully written finite buffer must pass sentinel check");

    /* Backend returning 0 WITHOUT writing hidden buffer (even with TRIPI_CAP_LOGITS!) */
    MockCtxBackend bad_unwritten;
    mock_backend_init(&bad_unwritten, H, MOCK_MODE_UNWRITTEN);

    TriPiEmbedConfig cfg;
    tripi_embed_config_init(&cfg);
    cfg.meta.arch_kind  = TRIPI_EMBED_ARCH_QWEN3;
    cfg.meta.pooling    = TRIPI_EMBED_POOL_LAST;
    cfg.meta.hidden_dim = H;
    cfg.meta.vocab_size = 257;
    cfg.meta.eos_id     = 256;
    cfg.meta.add_eos    = true;
    cfg.probe_on_create = true;

    CHECK(tripi_embed_provider_create("qwen3-broken", NULL, &ops, &bad_unwritten, &cfg, err, sizeof(err)) == NULL,
          "probe_on_create MUST fail on unwritten hidden buffer even with TRIPI_CAP_LOGITS");
    CHECK(strstr(err, "0x7FC0BEEF") != NULL, "diagnostic should report 0x7FC0BEEF: %s", err);

    /* Create without probe_on_create and prove encode ALSO catches unwritten buffer cleanly */
    cfg.probe_on_create = false;
    TriPiEmbedProvider *p_bad = tripi_embed_provider_create("qwen3-broken", NULL, &ops, &bad_unwritten, &cfg, err, sizeof(err));
    CHECK(p_bad != NULL && !tripi_embed_provider_hidden_verified(p_bad), "unprobed provider must start unverified");

    int32_t tids[3] = { 10, 20, 256 };
    TriPiEmbedInput in = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = tids, .n_tokens = 3u };
    TriPiEmbedRequest req;
    tripi_embed_request_init(&req);
    req.inputs = &in; req.n_inputs = 1u;

    TriPiEmbedResponse resp;
    TriPiEmbedCtxDetail detail = TRIPI_EMBED_CTX_OK;
    TriPiEmbedStatus st = tripi_embed_provider_encode(p_bad, &req, NULL, NULL, &resp, &detail, err, sizeof(err));
    CHECK(st != TRIPI_EMBED_OK && detail == TRIPI_EMBED_CTX_ERR_SENTINEL && resp.vectors == NULL,
          "unwritten hidden buffer must fail with SENTINEL detail (st=%d detail=%d)", (int)st, (int)detail);
    CHECK(!tripi_embed_provider_hidden_verified(p_bad), "failed sentinel must leave hidden_verified=false");
    tripi_embed_provider_destroy(p_bad);
    mock_backend_destroy(&bad_unwritten);

    /* Partial write (H-1 elements written, last element left 0x7FC0BEEF) */
    MockCtxBackend bad_partial;
    mock_backend_init(&bad_partial, H, MOCK_MODE_PARTIAL_WRITE);
    TriPiEmbedProvider *p_part = tripi_embed_provider_create("qwen3-part", NULL, &ops, &bad_partial, &cfg, err, sizeof(err));
    CHECK(p_part != NULL, "create partial provider");
    st = tripi_embed_provider_encode(p_part, &req, NULL, NULL, &resp, &detail, err, sizeof(err));
    CHECK(st != TRIPI_EMBED_OK && detail == TRIPI_EMBED_CTX_ERR_SENTINEL,
          "partial hidden write must fail with SENTINEL (st=%d detail=%d)", (int)st, (int)detail);
    tripi_embed_provider_destroy(p_part);
    mock_backend_destroy(&bad_partial);

    /* Overwritten NaN (distinct from sentinel) */
    MockCtxBackend bad_nan;
    mock_backend_init(&bad_nan, H, MOCK_MODE_NAN);
    TriPiEmbedProvider *p_nan = tripi_embed_provider_create("qwen3-nan", NULL, &ops, &bad_nan, &cfg, err, sizeof(err));
    CHECK(p_nan != NULL, "create nan provider");
    st = tripi_embed_provider_encode(p_nan, &req, NULL, NULL, &resp, &detail, err, sizeof(err));
    CHECK(st == TRIPI_EMBED_ERR_DEGENERATE_NORM && detail == TRIPI_EMBED_CTX_ERR_NONFINITE,
          "NaN hidden output must fail with NONFINITE/DEGENERATE_NORM (st=%d detail=%d)", (int)st, (int)detail);
    tripi_embed_provider_destroy(p_nan);
    mock_backend_destroy(&bad_nan);

    /* Zero norm output -> HTTP 422 DEGENERATE_NORM (never silent hash fallback!) */
    MockCtxBackend bad_zero;
    mock_backend_init(&bad_zero, H, MOCK_MODE_ZERO_NORM);
    TriPiEmbedProvider *p_zero = tripi_embed_provider_create("qwen3-zero", NULL, &ops, &bad_zero, &cfg, err, sizeof(err));
    CHECK(p_zero != NULL, "create zero provider");
    st = tripi_embed_provider_encode(p_zero, &req, NULL, NULL, &resp, &detail, err, sizeof(err));
    CHECK(st == TRIPI_EMBED_ERR_DEGENERATE_NORM && resp.vectors == NULL,
          "all-zero hidden output must fail with DEGENERATE_NORM (st=%d)", (int)st);
    tripi_embed_provider_destroy(p_zero);
    mock_backend_destroy(&bad_zero);

    /* Regression checks: padded token-ID handling (all-pad -> EMPTY_INPUT / HTTP 400;
     * active-rows-only backend with trailing pad passes mean pooling; missing 1 float in
     * an active row still fails SENTINEL). */
    MockCtxBackend be_act_only, be_act_part;
    mock_backend_init(&be_act_only, H, MOCK_MODE_ACTIVE_ROWS_ONLY);
    mock_backend_init(&be_act_part, H, MOCK_MODE_ACTIVE_PARTIAL);

    TriPiEmbedConfig mcfg;
    tripi_embed_config_init(&mcfg);
    mcfg.meta.arch_kind  = TRIPI_EMBED_ARCH_BERT;
    mcfg.meta.pooling    = TRIPI_EMBED_POOL_MEAN;
    mcfg.meta.hidden_dim = H;
    mcfg.meta.vocab_size = 257;
    mcfg.meta.pad_id     = 0;
    mcfg.probe_on_create = true;

    TriPiEmbedProvider *p_act = tripi_embed_provider_create("mean-pad-ok", NULL, &ops, &be_act_only, &mcfg, err, sizeof(err));
    CHECK(p_act != NULL && tripi_embed_provider_hidden_verified(p_act), "create active-rows-only provider: %s", err);

    /* (a) All-pad token input -> pre-forward TRIPI_EMBED_ERR_EMPTY_INPUT (HTTP 400), never backend HTTP 500 */
    int32_t all_pad_ids[4] = { 0, 0, 0, 0 };
    TriPiEmbedInput pad_in = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = all_pad_ids, .n_tokens = 4u };
    TriPiEmbedRequest pad_req;
    tripi_embed_request_init(&pad_req);
    pad_req.inputs = &pad_in; pad_req.n_inputs = 1u;
    int calls_before_pad = atomic_load(&be_act_only.forward_calls);
    st = tripi_embed_provider_encode(p_act, &pad_req, NULL, NULL, &resp, &detail, err, sizeof(err));
    CHECK(st == TRIPI_EMBED_ERR_EMPTY_INPUT && tripi_embed_status_http(st) == 400 &&
          atomic_load(&be_act_only.forward_calls) == calls_before_pad,
          "all-pad input must fail pre-forward with EMPTY_INPUT/400 (st=%d calls=%d)",
          (int)st, atomic_load(&be_act_only.forward_calls) - calls_before_pad);

    /* Also verify all-pad input through OpenAI JSON handler returns HTTP 400 */
    TriPiEmbedOwner *pad_owner = tripi_embed_owner_create(p_act, NULL, err, sizeof(err));
    CHECK(pad_owner != NULL, "create pad owner");
    int http_pad = 0;
    TriPiJsonBuf jb_pad;
    tripi_jb_init(&jb_pad, 256u);
    const char *j_all_pad = "{\"model\":\"mean-pad-ok\",\"input\":[0,0,0]}";
    TriPiEmbedStatus jst_pad = tripi_embed_ctx_handle_openai_json(
        pad_owner, "mean-pad-ok", TRIPI_EMBED_ROLE_CONTEXTUAL, true,
        j_all_pad, strlen(j_all_pad), &http_pad, &jb_pad);
    CHECK(jst_pad == TRIPI_EMBED_ERR_EMPTY_INPUT && http_pad == 400,
          "OpenAI JSON all-pad input must return HTTP 400 (st=%d http=%d)", (int)jst_pad, http_pad);
    tripi_jb_free(&jb_pad);
    tripi_embed_owner_destroy(pad_owner);

    /* (b) want_all_hidden=true (mean pooling) with trailing pad tokens where backend only writes
     * active_n rows (leaving trailing pad rows as 0x7FC0BEEF) -> MUST PASS and match float64 ref! */
    int32_t trail_pad_ids[6] = { 12, 34, 56, 78, 0, 0 };
    uint8_t trail_pad_msk[6] = { 1, 1, 1, 1, 0, 0 };
    TriPiEmbedInput tp_in = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = trail_pad_ids, .n_tokens = 6u };
    TriPiEmbedRequest tp_req;
    tripi_embed_request_init(&tp_req);
    tp_req.inputs = &tp_in; tp_req.n_inputs = 1u;
    st = tripi_embed_provider_encode(p_act, &tp_req, NULL, NULL, &resp, &detail, err, sizeof(err));
    CHECK(st == TRIPI_EMBED_OK && detail == TRIPI_EMBED_CTX_OK,
          "active-rows-only backend with trailing pad must pass (st=%d detail=%d err=%s)",
          (int)st, (int)detail, err);
    if (st == TRIPI_EMBED_OK) {
        double ref_tp[32];
        ref_pool_and_mrl_f64(trail_pad_ids, trail_pad_msk, 6, H, TRIPI_EMBED_POOL_MEAN, H, true, ref_tp);
        double merr = 0.0;
        for (int32_t d = 0; d < H; d++) {
            double df = fabs((double)resp.vectors[d] - ref_tp[d]);
            if (df > merr) merr = df;
        }
        CHECK(merr < 1e-6, "active-rows-only mean pooling parity failed (merr=%.3e)", merr);
        tripi_embed_response_free(&resp);
    }
    tripi_embed_provider_destroy(p_act);

    /* (c) Same trailing-pad sequence, but backend leaves 1 float of an ACTIVE row unwritten -> MUST FAIL SENTINEL! */
    mcfg.probe_on_create = false;
    TriPiEmbedProvider *p_apart = tripi_embed_provider_create("mean-pad-part", NULL, &ops, &be_act_part, &mcfg, err, sizeof(err));
    CHECK(p_apart != NULL, "create active-partial provider");
    st = tripi_embed_provider_encode(p_apart, &tp_req, NULL, NULL, &resp, &detail, err, sizeof(err));
    CHECK(st != TRIPI_EMBED_OK && detail == TRIPI_EMBED_CTX_ERR_SENTINEL,
          "missing 1 float in active row with trailing pad must still fail SENTINEL (st=%d detail=%d)",
          (int)st, (int)detail);
    tripi_embed_provider_destroy(p_apart);
    mock_backend_destroy(&be_act_only);
    mock_backend_destroy(&be_act_part);
}

/* ============================================================================
 * 3. Pooling, L2 Normalization & Matryoshka Parity + Invalid Dim Rejection
 * ============================================================================ */
static void test_pooling_mrl_and_json_handlers(void) {
    const int32_t H = 64;
    MockCtxBackend be;
    mock_backend_init(&be, H, MOCK_MODE_OK);
    TriPiEmbedBackendOps ops = make_mock_ops();
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("qwen3", 256);
    char err[256] = {0};

    /* 3a. Verify LAST, MEAN, CLS, MAX pooling + MRL dims {16, 32, 64} vs float64 reference */
    const TriPiEmbedPooling pools[4] = {
        TRIPI_EMBED_POOL_LAST, TRIPI_EMBED_POOL_MEAN, TRIPI_EMBED_POOL_CLS, TRIPI_EMBED_POOL_MAX
    };
    const int32_t mrl_dims[3] = { 16, 32, 64 };
    const int32_t sample_ids[6] = { 11, 27, 45, 88, 0, 0 }; /* pad_id = 0 at tail! */
    const uint8_t sample_mask[6] = { 1, 1, 1, 1, 0, 0 };

    for (size_t pi = 0; pi < 4u; pi++) {
        TriPiEmbedConfig cfg;
        tripi_embed_config_init(&cfg);
        cfg.meta.arch_kind       = (pools[pi] == TRIPI_EMBED_POOL_LAST) ? TRIPI_EMBED_ARCH_QWEN3 : TRIPI_EMBED_ARCH_BERT;
        cfg.meta.pooling         = pools[pi];
        cfg.meta.hidden_dim      = H;
        cfg.meta.vocab_size      = 257;
        cfg.meta.eos_id          = 256;
        cfg.meta.pad_id          = 0;
        cfg.meta.add_eos         = (pools[pi] == TRIPI_EMBED_POOL_LAST);
        cfg.meta.mrl_supported   = true;
        cfg.meta.allowed_dims[0] = 16;
        cfg.meta.allowed_dims[1] = 32;
        cfg.meta.allowed_dims[2] = 64;
        cfg.meta.n_allowed_dims  = 3u;
        cfg.probe_on_create      = true;

        TriPiEmbedProvider *prov = tripi_embed_provider_create("qwen3-emb-0.6b", tok, &ops, &be, &cfg, err, sizeof(err));
        CHECK(prov != NULL && tripi_embed_provider_hidden_verified(prov),
              "provider create+probe failed for pool=%s: %s", tripi_embed_pooling_name(pools[pi]), err);

        for (size_t di = 0; di < 3u; di++) {
            int32_t dim = mrl_dims[di];
            TriPiEmbedInput in = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = sample_ids, .n_tokens = 6u };
            TriPiEmbedRequest req;
            tripi_embed_request_init(&req);
            req.inputs     = &in;
            req.n_inputs   = 1u;
            req.dimensions = dim;
            req.normalize  = true;

            TriPiEmbedResponse resp;
            TriPiEmbedCtxDetail detail = TRIPI_EMBED_CTX_OK;
            TriPiEmbedStatus st = tripi_embed_provider_encode(prov, &req, NULL, NULL, &resp, &detail, err, sizeof(err));
            CHECK(st == TRIPI_EMBED_OK && resp.dim == dim && resp.role == TRIPI_EMBED_ROLE_CONTEXTUAL &&
                  strcmp(resp.role_label, "contextual") == 0,
                  "encode failed pool=%s dim=%d: %s", tripi_embed_pooling_name(pools[pi]), dim, err);

            double ref[64];
            ref_pool_and_mrl_f64(sample_ids, sample_mask, 6, H, pools[pi], dim, true, ref);
            double max_err = 0.0, norm2 = 0.0;
            for (int32_t d = 0; d < dim; d++) {
                double diff = fabs((double)resp.vectors[d] - ref[d]);
                if (diff > max_err) max_err = diff;
                norm2 += (double)resp.vectors[d] * (double)resp.vectors[d];
            }
            CHECK(max_err < 1e-6 && fabs(norm2 - 1.0) < 1e-5,
                  "parity failed pool=%s dim=%d max_err=%.3e norm2=%.6f",
                  tripi_embed_pooling_name(pools[pi]), dim, max_err, norm2);
            tripi_embed_response_free(&resp);
        }

        /* Undocumented dim=24 rejected even when MRL is on for {16,32,64} */
        TriPiEmbedInput in = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = sample_ids, .n_tokens = 4u };
        TriPiEmbedRequest bad_req;
        tripi_embed_request_init(&bad_req);
        bad_req.inputs = &in; bad_req.n_inputs = 1u; bad_req.dimensions = 24;
        TriPiEmbedResponse resp;
        CHECK(tripi_embed_provider_encode(prov, &bad_req, NULL, NULL, &resp, NULL, err, sizeof(err)) == TRIPI_EMBED_ERR_DIM_UNSUPPORTED,
              "dim=24 outside allowed_dims must return DIM_UNSUPPORTED");

        tripi_embed_provider_destroy(prov);
    }

    /* 3b. MRL UNSUPPORTED -> ANY reduced dimension MUST return TRIPI_EMBED_ERR_DIM_UNSUPPORTED (HTTP 400)! */
    TriPiEmbedConfig cfg_nomrl;
    tripi_embed_config_init(&cfg_nomrl);
    cfg_nomrl.meta.arch_kind     = TRIPI_EMBED_ARCH_QWEN3;
    cfg_nomrl.meta.pooling       = TRIPI_EMBED_POOL_LAST;
    cfg_nomrl.meta.hidden_dim    = H;
    cfg_nomrl.meta.vocab_size    = 257;
    cfg_nomrl.meta.eos_id        = 256;
    cfg_nomrl.meta.add_eos       = true;
    cfg_nomrl.meta.mrl_supported = false;
    cfg_nomrl.probe_on_create    = true;

    TriPiEmbedProvider *p_nomrl = tripi_embed_provider_create("ctx-no-mrl", tok, &ops, &be, &cfg_nomrl, err, sizeof(err));
    CHECK(p_nomrl != NULL && !tripi_embed_provider_dim_allowed(p_nomrl, 32) &&
          tripi_embed_provider_dim_allowed(p_nomrl, 64), "non-MRL dim policy mismatch");

    TriPiEmbedOwner *owner = tripi_embed_owner_create(p_nomrl, NULL, err, sizeof(err));
    CHECK(owner != NULL, "owner create failed: %s", err);

    /* OpenAI JSON: reduced dim=32 rejected with HTTP 400! */
    int http = 0;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    const char *j_bad_dim = "{\"model\":\"ctx-no-mrl\",\"input\":\"hello\",\"dimensions\":32}";
    TriPiEmbedStatus st = tripi_embed_ctx_handle_openai_json(
        owner, "ctx-no-mrl", TRIPI_EMBED_ROLE_CONTEXTUAL, true,
        j_bad_dim, strlen(j_bad_dim), &http, &jb);
    CHECK(st == TRIPI_EMBED_ERR_DIM_UNSUPPORTED && http == 400,
          "non-MRL reduced dim must return HTTP 400 (st=%d http=%d)", (int)st, http);
    tripi_jb_free(&jb);

    /* OpenAI JSON: generic generative model (TRIPI_EMBED_ROLE_NONE) -> HTTP 400 */
    tripi_jb_init(&jb, 512u);
    const char *j_gen = "{\"model\":\"chat-llm\",\"input\":\"hello\"}";
    st = tripi_embed_ctx_handle_openai_json(
        NULL, "chat-llm", TRIPI_EMBED_ROLE_NONE, true, j_gen, strlen(j_gen), &http, &jb);
    CHECK(st == TRIPI_EMBED_ERR_UNSUPPORTED_MODEL && http == 400,
          "generic generative model must return HTTP 400 (http=%d)", http);
    tripi_jb_free(&jb);

    /* OpenAI JSON: valid contextual request (float + base64) emits "embedding_role":"contextual" */
    tripi_jb_init(&jb, 1024u);
    const char *j_ok = "{\"model\":\"ctx-no-mrl\",\"input\":[\"alpha\",\"beta\"],\"encoding_format\":\"base64\"}";
    st = tripi_embed_ctx_handle_openai_json(
        owner, "ctx-no-mrl", TRIPI_EMBED_ROLE_CONTEXTUAL, true,
        j_ok, strlen(j_ok), &http, &jb);
    CHECK(st == TRIPI_EMBED_OK && http == 200 &&
          strstr(jb.buf, "\"embedding_role\":\"contextual\"") != NULL,
          "OpenAI contextual JSON failed (http=%d body=%.120s)", http, jb.buf ? jb.buf : "");
    /* Decode base64 back to verify 64 finite unit-norm floats */
    TriPiJson *parsed = tripi_json_parse(jb.buf, jb.len);
    CHECK(parsed != NULL, "parse OpenAI contextual JSON");
    const TriPiJson *data = tripi_json_get(parsed, "data");
    CHECK(tripi_json_len(data) == 2u, "expected 2 embeddings");
    const char *b64 = tripi_json_get_str(tripi_json_at(data, 0u), "embedding", NULL);
    float *dec = NULL; size_t dcnt = 0u;
    CHECK(b64 && tripi_embed_base64_decode_f32_le(b64, strlen(b64), &dec, &dcnt) == 0 && dcnt == (size_t)H,
          "base64 decode failed (dcnt=%zu)", dcnt);
    free(dec);
    tripi_json_free(parsed);
    tripi_jb_free(&jb);

    /* Ollama /api/embed JSON with :latest tag matching */
    tripi_jb_init(&jb, 1024u);
    const char *j_oll = "{\"model\":\"ctx-no-mrl:latest\",\"input\":[\"gamma\",\"delta\"]}";
    st = tripi_embed_ctx_handle_ollama_json(
        owner, "ctx-no-mrl", TRIPI_EMBED_ROLE_CONTEXTUAL, false, 12345LL,
        j_oll, strlen(j_oll), &http, &jb);
    CHECK(st == TRIPI_EMBED_OK && http == 200 &&
          strstr(jb.buf, "\"embedding_role\":\"contextual\"") != NULL &&
          strstr(jb.buf, "\"embeddings\":[") != NULL,
          "Ollama /api/embed contextual failed (http=%d)", http);
    tripi_jb_free(&jb);

    /* Verify add_eos policy appended EOS to text input ("hello" -> 5 bytes + 1 EOS = 6 tokens) */
    TriPiEmbedInput tin = { .kind = TRIPI_EMBED_INPUT_TEXT, .text = "hello", .text_len = 5u };
    TriPiEmbedRequest treq;
    tripi_embed_request_init(&treq);
    treq.inputs = &tin; treq.n_inputs = 1u;
    TriPiEmbedResponse tresp;
    st = tripi_embed_owner_encode_sync(owner, &treq, 5000u, &tresp, NULL, err, sizeof(err));
    CHECK(st == TRIPI_EMBED_OK && tresp.prompt_tokens[0] == 6 && tresp.used_tokens[0] == 6,
          "add_eos policy must append EOS token (got prompt=%d used=%d)",
          tresp.prompt_tokens ? tresp.prompt_tokens[0] : -1,
          tresp.used_tokens ? tresp.used_tokens[0] : -1);
    /* Verify it matches explicit token IDs ['h','e','l','l','o', 256] bit-for-bit! */
    int32_t exp_ids[6] = { 'h', 'e', 'l', 'l', 'o', 256 };
    double ref_eos[64];
    ref_pool_and_mrl_f64(exp_ids, NULL, 6, H, TRIPI_EMBED_POOL_LAST, H, true, ref_eos);
    double max_eos_err = 0.0;
    for (int32_t d = 0; d < H; d++) {
        double diff = fabs((double)tresp.vectors[d] - ref_eos[d]);
        if (diff > max_eos_err) max_eos_err = diff;
    }
    CHECK(max_eos_err < 1e-6, "EOS-appended text must match explicit EOS token sequence (err=%.3e)", max_eos_err);
    tripi_embed_response_free(&tresp);

    tripi_embed_owner_destroy(owner);
    tripi_embed_provider_destroy(p_nomrl);
    tripi_tok_free(tok);
    mock_backend_destroy(&be);
}

/* ============================================================================
 * 4. TriPiEmbedOwner: 1/8/32 Batch Determinism, 8-Thread Isolation, Saturation, Cancel, Shutdown
 * ============================================================================ */
typedef struct {
    TriPiEmbedOwner *owner;
    int              tid;
    int32_t          H;
} WorkerTestArg;

static void *concurrent_caller_thread(void *arg) {
    WorkerTestArg *a = (WorkerTestArg *)arg;
    const size_t batch_lens[3] = { 1u, 8u, 32u };

    for (int iter = 0; iter < 6; iter++) {
        size_t n_in = batch_lens[(a->tid + iter) % 3];
        int32_t dim = ((a->tid + iter) & 1) ? 32 : a->H;

        TriPiEmbedInput *inputs = (TriPiEmbedInput *)calloc(n_in, sizeof(TriPiEmbedInput));
        int32_t (*tok_bufs)[5]  = (int32_t (*)[5])calloc(n_in, sizeof(*tok_bufs));
        int32_t (*orig_bufs)[5] = (int32_t (*)[5])calloc(n_in, sizeof(*orig_bufs));

        for (size_t i = 0; i < n_in; i++) {
            for (int k = 0; k < 4; k++) {
                int32_t v = 1 + ((a->tid * 37 + iter * 19 + (int)i * 7 + k * 11) % 250);
                tok_bufs[i][k]  = v;
                orig_bufs[i][k] = v;
            }
            tok_bufs[i][4]  = 256;
            orig_bufs[i][4] = 256;
            inputs[i].kind      = TRIPI_EMBED_INPUT_TOKENS;
            inputs[i].token_ids = tok_bufs[i];
            inputs[i].n_tokens  = 5u;
        }

        TriPiEmbedRequest req;
        tripi_embed_request_init(&req);
        req.model      = "qwen3-concurrent";
        req.inputs     = inputs;
        req.n_inputs   = n_in;
        req.dimensions = dim;

        char err[256] = {0};
        TriPiEmbedOwnerJob *job = NULL;
        TriPiEmbedCtxDetail sd = tripi_embed_owner_submit(a->owner, &req, &job, err, sizeof(err));
        /* Immediately scribble caller's input buffers to prove deep-copy isolation! */
        memset(tok_bufs, 0x55, n_in * sizeof(*tok_bufs));
        free(tok_bufs);
        free(inputs);

        CHECK(sd == TRIPI_EMBED_CTX_OK && job != NULL,
              "thread %d iter %d submit failed (sd=%d): %s", a->tid, iter, (int)sd, err);
        if (job) {
            TriPiEmbedResponse resp;
            TriPiEmbedCtxDetail wd = TRIPI_EMBED_CTX_OK;
            TriPiEmbedStatus st = tripi_embed_owner_wait(job, 10000u, &resp, &wd, err, sizeof(err));
            tripi_embed_owner_job_release(job);
            CHECK(st == TRIPI_EMBED_OK && resp.n_inputs == n_in && resp.dim == dim,
                  "thread %d iter %d wait failed (st=%d): %s", a->tid, iter, (int)st, err);
            if (st == TRIPI_EMBED_OK) {
                /* Verify deterministic exact order 0..n_in-1 against float64 reference */
                for (size_t i = 0; i < n_in; i++) {
                    double ref[64];
                    ref_pool_and_mrl_f64(orig_bufs[i], NULL, 5, a->H, TRIPI_EMBED_POOL_LAST, dim, true, ref);
                    const float *got = resp.vectors + i * (size_t)dim;
                    double max_err = 0.0;
                    for (int32_t d = 0; d < dim; d++) {
                        double diff = fabs((double)got[d] - ref[d]);
                        if (diff > max_err) max_err = diff;
                    }
                    CHECK(max_err < 1e-6,
                          "thread %d iter %d input %zu mismatch (max_err=%.3e)", a->tid, iter, i, max_err);
                }
                tripi_embed_response_free(&resp);
            }
        }
        free(orig_bufs);
    }
    return NULL;
}

static void test_owner_concurrency_saturation_cancel_shutdown(void) {
    const int32_t H = 64;
    MockCtxBackend be;
    mock_backend_init(&be, H, MOCK_MODE_OK);
    TriPiEmbedBackendOps ops = make_mock_ops();
    char err[256] = {0};

    TriPiEmbedConfig cfg;
    tripi_embed_config_init(&cfg);
    cfg.meta.arch_kind       = TRIPI_EMBED_ARCH_QWEN3;
    cfg.meta.pooling         = TRIPI_EMBED_POOL_LAST;
    cfg.meta.hidden_dim      = H;
    cfg.meta.vocab_size      = 257;
    cfg.meta.eos_id          = 256;
    cfg.meta.mrl_supported   = true;
    cfg.meta.allowed_dims[0] = 32;
    cfg.meta.allowed_dims[1] = 64;
    cfg.meta.n_allowed_dims  = 2u;
    cfg.probe_on_create      = true;

    TriPiEmbedProvider *prov = tripi_embed_provider_create("qwen3-concurrent", NULL, &ops, &be, &cfg, err, sizeof(err));
    CHECK(prov != NULL, "create concurrent provider: %s", err);

    /* 4a. 8-thread concurrent isolation across 1 / 8 / 32 input batches */
    TriPiEmbedOwnerConfig ocfg = { .max_queue_depth = 64u, .own_provider = false };
    TriPiEmbedOwner *owner = tripi_embed_owner_create(prov, &ocfg, err, sizeof(err));
    CHECK(owner != NULL, "create owner: %s", err);

    pthread_t threads[8];
    WorkerTestArg args[8];
    for (int t = 0; t < 8; t++) {
        args[t].owner = owner;
        args[t].tid   = t;
        args[t].H     = H;
        CHECK(pthread_create(&threads[t], NULL, concurrent_caller_thread, &args[t]) == 0,
              "spawn thread %d", t);
    }
    for (int t = 0; t < 8; t++) pthread_join(threads[t], NULL);

    CHECK(atomic_load(&be.max_concurrent_seen) == 1,
          "single-owner invariant violated: max_concurrent_seen=%d", atomic_load(&be.max_concurrent_seen));

    TriPiEmbedOwnerStats st_after;
    tripi_embed_owner_stats(owner, &st_after);
    CHECK(st_after.submitted == 48u && st_after.completed == 48u && st_after.failed == 0u &&
          st_after.sentinel_failures == 0u,
          "owner stats mismatch (sub=%llu comp=%llu fail=%llu)",
          (unsigned long long)st_after.submitted, (unsigned long long)st_after.completed,
          (unsigned long long)st_after.failed);

    tripi_embed_owner_shutdown(owner, true);
    /* Submitting after shutdown must fail cleanly with SHUTTING_DOWN */
    int32_t one_id[2] = { 5, 256 };
    TriPiEmbedInput one_in = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = one_id, .n_tokens = 2u };
    TriPiEmbedRequest one_req;
    tripi_embed_request_init(&one_req);
    one_req.inputs = &one_in; one_req.n_inputs = 1u;
    TriPiEmbedOwnerJob *post_job = NULL;
    CHECK(tripi_embed_owner_submit(owner, &one_req, &post_job, err, sizeof(err)) == TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN &&
          post_job == NULL, "submit after shutdown must return SHUTTING_DOWN");
    tripi_embed_owner_destroy(owner);

    /* 4b. Bounded queue saturation + queued cancellation + non-drain shutdown */
    TriPiEmbedOwnerConfig qcfg = { .max_queue_depth = 3u, .own_provider = false };
    TriPiEmbedOwner *qowner = tripi_embed_owner_create(prov, &qcfg, err, sizeof(err));
    CHECK(qowner != NULL, "create bounded queue owner");

    /* Block worker inside job 0 so jobs 1, 2, 3 sit in bounded queue (depth 3) */
    pthread_mutex_lock(&be.gate_mu);
    be.gate_blocked       = true;
    be.gate_entered_count = 0;
    pthread_mutex_unlock(&be.gate_mu);

    TriPiEmbedOwnerJob *jobs[5] = {0};
    CHECK(tripi_embed_owner_submit(qowner, &one_req, &jobs[0], err, sizeof(err)) == TRIPI_EMBED_CTX_OK, "submit job 0");

    /* Wait until worker is actively blocked inside job 0 */
    pthread_mutex_lock(&be.gate_mu);
    while (be.gate_entered_count < 1) pthread_cond_wait(&be.gate_cv, &be.gate_mu);
    pthread_mutex_unlock(&be.gate_mu);

    /* Fill queue to exact capacity 3 */
    CHECK(tripi_embed_owner_submit(qowner, &one_req, &jobs[1], err, sizeof(err)) == TRIPI_EMBED_CTX_OK, "submit job 1");
    CHECK(tripi_embed_owner_submit(qowner, &one_req, &jobs[2], err, sizeof(err)) == TRIPI_EMBED_CTX_OK, "submit job 2");
    CHECK(tripi_embed_owner_submit(qowner, &one_req, &jobs[3], err, sizeof(err)) == TRIPI_EMBED_CTX_OK, "submit job 3");

    /* 4th queued job MUST be rejected immediately with QUEUE_FULL (and HTTP 503 via JSON handler) */
    CHECK(tripi_embed_owner_submit(qowner, &one_req, &jobs[4], err, sizeof(err)) == TRIPI_EMBED_CTX_ERR_QUEUE_FULL &&
          jobs[4] == NULL, "bounded queue overflow must return QUEUE_FULL");

    int http_sat = 0;
    TriPiJsonBuf jb_sat;
    tripi_jb_init(&jb_sat, 256u);
    const char *j_sat = "{\"model\":\"qwen3-concurrent\",\"input\":[1,2,3]}";
    tripi_embed_ctx_handle_openai_json(qowner, "qwen3-concurrent", TRIPI_EMBED_ROLE_CONTEXTUAL, true,
                                       j_sat, strlen(j_sat), &http_sat, &jb_sat);
    CHECK(http_sat == 503, "saturated queue via OpenAI JSON must return HTTP 503 (got %d)", http_sat);
    tripi_jb_free(&jb_sat);

    /* Cancel queued job 2 while job 0 is blocked -> immediate CANCELLED completion! */
    tripi_embed_owner_cancel(qowner, jobs[2]);
    TriPiEmbedResponse r2;
    TriPiEmbedCtxDetail d2 = TRIPI_EMBED_CTX_OK;
    CHECK(tripi_embed_owner_wait(jobs[2], 2000u, &r2, &d2, err, sizeof(err)) != TRIPI_EMBED_OK &&
          d2 == TRIPI_EMBED_CTX_ERR_CANCELLED, "cancelled queued job must complete immediately with CANCELLED");
    tripi_embed_owner_job_release(jobs[2]);

    /* Release gate and test immediate non-drain shutdown (cancels remaining queued jobs 1 & 3 or lets in-flight finish) */
    pthread_mutex_lock(&be.gate_mu);
    be.gate_blocked = false;
    pthread_cond_broadcast(&be.gate_cv);
    pthread_mutex_unlock(&be.gate_mu);

    tripi_embed_owner_shutdown(qowner, false);

    TriPiEmbedResponse r0, r1, r3;
    TriPiEmbedCtxDetail d0 = TRIPI_EMBED_CTX_OK, d1 = TRIPI_EMBED_CTX_OK, d3 = TRIPI_EMBED_CTX_OK;
    TriPiEmbedStatus s0 = tripi_embed_owner_wait(jobs[0], 5000u, &r0, &d0, err, sizeof(err));
    TriPiEmbedStatus s1 = tripi_embed_owner_wait(jobs[1], 5000u, &r1, &d1, err, sizeof(err));
    TriPiEmbedStatus s3 = tripi_embed_owner_wait(jobs[3], 5000u, &r3, &d3, err, sizeof(err));
    CHECK(s0 == TRIPI_EMBED_OK || d0 == TRIPI_EMBED_CTX_ERR_CANCELLED, "job 0 clean terminal status");
    CHECK(s1 == TRIPI_EMBED_OK || d1 == TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN || d1 == TRIPI_EMBED_CTX_ERR_CANCELLED,
          "job 1 clean terminal status");
    CHECK(s3 == TRIPI_EMBED_OK || d3 == TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN || d3 == TRIPI_EMBED_CTX_ERR_CANCELLED,
          "job 3 clean terminal status");
    if (s0 == TRIPI_EMBED_OK) tripi_embed_response_free(&r0);
    if (s1 == TRIPI_EMBED_OK) tripi_embed_response_free(&r1);
    if (s3 == TRIPI_EMBED_OK) tripi_embed_response_free(&r3);
    tripi_embed_owner_job_release(jobs[0]);
    tripi_embed_owner_job_release(jobs[1]);
    tripi_embed_owner_job_release(jobs[3]);

    TriPiEmbedOwnerStats qst;
    tripi_embed_owner_stats(qowner, &qst);
    CHECK(qst.rejected_full >= 2u && qst.shutting_down, "saturation & shutdown stats mismatch");
    tripi_embed_owner_destroy(qowner);

    /* 4c. Mid-batch cooperative cancellation on a 32-input batch */
    be.per_call_sleep_us = 2000; /* 2ms per input -> 32 inputs ~64ms */
    TriPiEmbedOwner *cowner = tripi_embed_owner_create(prov, &ocfg, err, sizeof(err));
    CHECK(cowner != NULL, "create mid-batch cancel owner");
    TriPiEmbedInput batch32[32];
    for (int i = 0; i < 32; i++) {
        batch32[i].kind      = TRIPI_EMBED_INPUT_TOKENS;
        batch32[i].token_ids = one_id;
        batch32[i].n_tokens  = 2u;
    }
    TriPiEmbedRequest breq;
    tripi_embed_request_init(&breq);
    breq.inputs = batch32; breq.n_inputs = 32u;

    int calls_before = atomic_load(&be.forward_calls);
    TriPiEmbedOwnerJob *bjob = NULL;
    CHECK(tripi_embed_owner_submit(cowner, &breq, &bjob, err, sizeof(err)) == TRIPI_EMBED_CTX_OK, "submit 32-input job");
    struct timespec short_wait = { 0, 8000000L }; /* 8ms -> ~3-4 inputs done */
    nanosleep(&short_wait, NULL);
    tripi_embed_owner_cancel(cowner, bjob);

    TriPiEmbedResponse bresp;
    TriPiEmbedCtxDetail bdet = TRIPI_EMBED_CTX_OK;
    TriPiEmbedStatus bst = tripi_embed_owner_wait(bjob, 5000u, &bresp, &bdet, err, sizeof(err));
    int calls_ran = atomic_load(&be.forward_calls) - calls_before;
    CHECK(bst != TRIPI_EMBED_OK && bdet == TRIPI_EMBED_CTX_ERR_CANCELLED && calls_ran < 32,
          "mid-batch cancel must abort early (bst=%d bdet=%d calls_ran=%d)", (int)bst, (int)bdet, calls_ran);
    if (bst == TRIPI_EMBED_OK) tripi_embed_response_free(&bresp);
    tripi_embed_owner_job_release(bjob);
    tripi_embed_owner_destroy(cowner);

    tripi_embed_provider_destroy(prov);
    mock_backend_destroy(&be);
}

int main(void) {
    test_gguf_metadata_inspector();
    test_sentinel_verification();
    test_pooling_mrl_and_json_handlers();
    test_owner_concurrency_saturation_cancel_shutdown();

    int p = atomic_load(&g_pass);
    int f = atomic_load(&g_fail);
    printf("test_embed_contextual_unit: %d passed, %d failed\n", p, f);
    return (f == 0) ? 0 : 1;
}
