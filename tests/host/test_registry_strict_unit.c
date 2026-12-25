/*
 * test_registry_strict_unit.c - Phase 4 E1 strict architecture selection &
 *                               pre-allocation GGUF layout validation tests.
 *
 * Exercises real tripi_gguf_open(), tripi_tok_from_gguf(), tripi_registry_find(),
 * and tripi_engine_create() against synthetic GGUF v3 files with instrumented
 * backend/pool/device stubs to prove:
 *   1. Missing or empty general.architecture is rejected BEFORE pool/loader/device access,
 *      while GGUF inspection (tripi_gguf_open / tripi_gguf_arch / tripi_tok_from_gguf) works.
 *   2. Unknown architectures (including dense-shaped GGUFs) hit the null-descriptor error
 *      path instead of falling back to TRIPI_FAMILY_DENSE.
 *   3. Unknown expert_count > 0 architectures (deepseek2, qwen2moe, mixtral/llama-MoE,
 *      unknown_moe, qwen35-with-experts) are rejected BEFORE pool/loader/device access.
 *   4. Incompatible dense layouts on recognized dense architectures (llama, ernie4_5,
 *      qwen3, qwen2) are rejected BEFORE pool/loader/device access:
 *        - missing required tensors / norms
 *        - tensor shape mismatch & vocab underflow
 *        - invalid head/layer/hidden/FF ranges
 *        - unsupported GGML weight type (Q4_1) and K block misalignment
 *        - QKV biases (e.g. qwen2), post-norms, attention gates/sinks
 *        - sliding-window attention, non-causal attention, MLA, LayerNorm-only
 *        - partial RoPE, RoPE scaling, rope_freqs.weight
 *        - recurrence/SSM/ShortConv metadata, non-uniform head_count_kv array
 *        - auxiliary pass metadata (Hadamard, num_loops, HC, softcap, scales)
 *        - LoopRes guard preserved on non-MoE families
 *   5. Standalone (ideogram4), PixelLM-as-GGUF, synthetic-only descriptor, and
 *      expert-missing MoE guards fail cleanly before pool/loader/device access.
 *   6. Valid known dense layouts (llama, ernie4_5 tied, qwen3 with QK-norm + padded
 *      vocab + NH*HD != H, bias-free qwen2) pass validation and reach the dense loader.
 *   7. Dynamically registered custom descriptors retain end-to-end routing through
 *      tripi_engine_create() without touching V2 pool or built-in loaders.
 */
#define _GNU_SOURCE
#include "tripi_config.h"
#include "tripi_engine_c.h"
#include "tripi_engine_priv.h"
#include "tripi_gguf.h"
#include "tripi_registry.h"
#include "tripi_tokenizer.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        exit(1); \
    } \
} while (0)

/* Instrumented backend/pool/device counters defined in the generated harness stubs */
extern int g_stub_v2_pool_calls;
extern int g_stub_dense_load_calls;
extern int g_stub_moe_load_calls;
extern int g_stub_qwen4_load_calls;
extern int g_stub_gptoss_load_calls;
extern int g_stub_gemma4_open_calls;
extern int g_stub_flung_open_calls;
extern int g_stub_device_probe_calls;

static void reset_sentinels(void) {
    g_stub_v2_pool_calls      = 0;
    g_stub_dense_load_calls   = 0;
    g_stub_moe_load_calls     = 0;
    g_stub_qwen4_load_calls   = 0;
    g_stub_gptoss_load_calls  = 0;
    g_stub_gemma4_open_calls  = 0;
    g_stub_flung_open_calls   = 0;
    g_stub_device_probe_calls = 0;
}

static void assert_zero_alloc_or_device_calls(const char *label) {
    CHECK(g_stub_v2_pool_calls == 0,      "%s: v2_init_pool must not run (got %d)", label, g_stub_v2_pool_calls);
    CHECK(g_stub_dense_load_calls == 0,   "%s: dense loader must not run (got %d)", label, g_stub_dense_load_calls);
    CHECK(g_stub_moe_load_calls == 0,     "%s: moe loader must not run (got %d)", label, g_stub_moe_load_calls);
    CHECK(g_stub_qwen4_load_calls == 0,   "%s: qwen4 loader must not run (got %d)", label, g_stub_qwen4_load_calls);
    CHECK(g_stub_gptoss_load_calls == 0,  "%s: gptoss loader must not run (got %d)", label, g_stub_gptoss_load_calls);
    CHECK(g_stub_gemma4_open_calls == 0,  "%s: gemma4 open must not run (got %d)", label, g_stub_gemma4_open_calls);
    CHECK(g_stub_flung_open_calls == 0,   "%s: flung open must not run (got %d)", label, g_stub_flung_open_calls);
    CHECK(g_stub_device_probe_calls == 0, "%s: device/cache probe must not run (got %d)", label, g_stub_device_probe_calls);
}

/* ============================================================================
 * Minimal Configurable GGUF v3 Writer
 * ============================================================================ */

static void w_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w_i32(FILE *f, int32_t v)  { fwrite(&v, 4, 1, f); }
static void w_f32(FILE *f, float v)    { fwrite(&v, 4, 1, f); }
static void w_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void w_u8(FILE *f, uint8_t v)   { fwrite(&v, 1, 1, f); }
static void w_str(FILE *f, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    w_u64(f, l);
    if (l > 0) fwrite(s, 1, (size_t)l, f);
}

static void w_kv_str(FILE *f, const char *k, const char *v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_STRING); w_str(f, v);
}
static void w_kv_u32(FILE *f, const char *k, uint32_t v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_UINT32); w_u32(f, v);
}
static void w_kv_f32(FILE *f, const char *k, float v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_FLOAT32); w_f32(f, v);
}
static void w_kv_bool(FILE *f, const char *k, bool v) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_BOOL); w_u8(f, v ? 1u : 0u);
}
static void w_kv_u32_arr(FILE *f, const char *k, const uint32_t *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_UINT32); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_u32(f, vals[i]);
}
static void w_kv_i32_arr(FILE *f, const char *k, const int32_t *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_INT32); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_i32(f, vals[i]);
}
static void w_kv_f32_arr(FILE *f, const char *k, const float *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_FLOAT32); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_f32(f, vals[i]);
}
static void w_kv_str_arr(FILE *f, const char *k, const char *const *vals, uint64_t n) {
    w_str(f, k); w_u32(f, TRIPI_GGUF_TYPE_ARRAY); w_u32(f, TRIPI_GGUF_TYPE_STRING); w_u64(f, n);
    for (uint64_t i = 0; i < n; i++) w_str(f, vals[i]);
}

typedef struct {
    char     name[128];
    uint32_t ndims;
    uint64_t dims[4];
    int32_t  ggml_type;
    size_t   nbytes;
    uint64_t offset;
} SynthTensor;

typedef struct {
    const char *arch;            /* NULL = omit general.architecture KV */
    const char *meta_prefix;     /* defaults to arch (or "llama" if arch NULL/empty) */
    uint32_t    nl;
    uint32_t    H;
    uint32_t    NH;
    uint32_t    NKV;
    uint32_t    HD;
    uint32_t    FF;
    uint32_t    vocab;
    uint32_t    emb_rows;        /* 0 = vocab */
    uint32_t    expert_count;    /* 0 = omit unless force_expert_kv */
    bool        force_expert_kv;
    bool        tied_output;
    bool        add_qk_norm;
    bool        omit_attn_v;
    bool        omit_ffn_norm;
    bool        bad_attn_q_shape;
    int32_t     attn_q_ggml_type; /* 0 = F32 */
    bool        add_q_bias;
    bool        add_post_attn_norm;
    bool        add_attn_gate;
    bool        add_rope_freqs;
    bool        add_loopres_kv;
    bool        add_loopres_tensor;
    bool        set_non_causal;
    uint32_t    sliding_window;
    uint32_t    rope_dim;        /* 0 = omit */
    const char *rope_scaling_type;
    float       rope_scaling_factor; /* 0 = omit */
    bool        add_ssm_kv;
    bool        nonuniform_nkv_arr;
    bool        layernorm_only;
    uint32_t    kv_lora_rank;
    float       final_softcap;
    float       embedding_scale; /* 0 = omit */
    uint32_t    num_loops;       /* 0 = omit */
    uint32_t    hc_count;        /* 0 = omit */
    uint32_t    hadamard_ver;    /* 0 = omit */
} DenseFixtureSpec;

static void fixture_default(DenseFixtureSpec *s, const char *arch) {
    memset(s, 0, sizeof(*s));
    s->arch  = arch;
    s->nl    = 1;
    s->H     = 16;
    s->NH    = 2;
    s->NKV   = 1;
    s->HD    = 8;
    s->FF    = 32;
    s->vocab = 32;
}

static size_t tensor_bytes_for(int32_t ggml_type, uint64_t d0, uint64_t d1, uint32_t ndims) {
    uint32_t be = 1, bb = 4;
    CHECK(tripi_ggml_type_info(ggml_type, NULL, &be, &bb) == 0 && be > 0, "type info %d", ggml_type);
    uint64_t rows = (ndims >= 2) ? d1 : 1u;
    uint64_t blocks = (d0 + be - 1u) / be;
    return (size_t)(blocks * (uint64_t)bb * rows);
}

static void add_t(SynthTensor *arr, int *n, const char *name, uint32_t ndims,
                  uint64_t d0, uint64_t d1, int32_t gtype) {
    SynthTensor *t = &arr[(*n)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = ndims;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->ggml_type = gtype;
    t->nbytes = tensor_bytes_for(gtype, d0, d1, ndims);
}

static void write_dense_fixture_gguf(const char *path, const DenseFixtureSpec *s) {
    static const char *const VOCAB[32] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "a", "b", "c", "d", "e",
        "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u",
        "v", "w", "x", "y", "z", " ", ".", "\n"
    };
    float scores[32];
    int32_t ttypes[32];
    for (int i = 0; i < 32; i++) {
        scores[i] = -(float)i;
        ttypes[i] = (i < 3) ? 3 : 1;
    }

    const char *pfx = (s->meta_prefix && s->meta_prefix[0]) ? s->meta_prefix
                    : ((s->arch && s->arch[0]) ? s->arch : "llama");
    uint32_t emb_rows = s->emb_rows ? s->emb_rows : s->vocab;
    uint32_t q_dim  = s->NH * s->HD;
    uint32_t kv_dim = s->NKV * s->HD;

    SynthTensor ts[64];
    int nt = 0;
    add_t(ts, &nt, "token_embd.weight", 2, s->H, emb_rows, 0);
    add_t(ts, &nt, "output_norm.weight", 1, s->H, 0, 0);
    if (!s->tied_output) {
        add_t(ts, &nt, "output.weight", 2, s->H, emb_rows, 0);
    }
    if (s->add_rope_freqs) {
        add_t(ts, &nt, "rope_freqs.weight", 1, s->HD / 2u, 0, 0);
    }
    if (s->add_loopres_tensor) {
        add_t(ts, &nt, "loopres.norm_key.weight", 1, s->H, 0, 0);
    }

    uint32_t n_emit_layers = s->nl > 0 ? s->nl : 1u;
    for (uint32_t l = 0; l < n_emit_layers; l++) {
        char nm[128];
        snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
        add_t(ts, &nt, nm, 1, s->H, 0, 0);
        if (!s->omit_ffn_norm) {
            snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", l);
            add_t(ts, &nt, nm, 1, s->H, 0, 0);
        }
        if (s->add_qk_norm) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", l);
            add_t(ts, &nt, nm, 1, s->HD, 0, 0);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", l);
            add_t(ts, &nt, nm, 1, s->HD, 0, 0);
        }
        snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
        add_t(ts, &nt, nm, 2, s->H, s->bad_attn_q_shape ? (q_dim / 2u) : q_dim, s->attn_q_ggml_type);
        snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", l);
        add_t(ts, &nt, nm, 2, s->H, kv_dim, 0);
        if (!s->omit_attn_v) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", l);
            add_t(ts, &nt, nm, 2, s->H, kv_dim, 0);
        }
        snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
        add_t(ts, &nt, nm, 2, q_dim, s->H, 0);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", l);
        add_t(ts, &nt, nm, 2, s->H, s->FF, 0);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", l);
        add_t(ts, &nt, nm, 2, s->H, s->FF, 0);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", l);
        add_t(ts, &nt, nm, 2, s->FF, s->H, 0);
        if (s->add_q_bias && l == 0) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.bias", l);
            add_t(ts, &nt, nm, 1, q_dim, 0, 0);
        }
        if (s->add_post_attn_norm && l == 0) {
            snprintf(nm, sizeof(nm), "blk.%u.post_attention_norm.weight", l);
            add_t(ts, &nt, nm, 1, s->H, 0, 0);
        }
        if (s->add_attn_gate && l == 0) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_gate.weight", l);
            add_t(ts, &nt, nm, 2, s->H, q_dim, 0);
        }
    }

    uint64_t off = 0;
    for (int i = 0; i < nt; i++) {
        ts[i].offset = off;
        off += (ts[i].nbytes + 31u) & ~31ULL;
    }

    /* Count KVs dynamically so header matches exact writes */
    uint64_t n_kv = 0;
    if (s->arch != NULL) n_kv++;
    n_kv += 9; /* block_count, embedding_length, head_count, head_count_kv, key_length, ff, eps, theta, ctx */
    n_kv += 6; /* tokenizer.ggml.{model,tokens,scores,token_type,bos,eos} */
    if (s->expert_count > 0 || s->force_expert_kv) n_kv++;
    if (s->add_loopres_kv) n_kv++;
    if (s->set_non_causal) n_kv++;
    if (s->sliding_window > 0) n_kv++;
    if (s->rope_dim > 0) n_kv++;
    if (s->rope_scaling_type) n_kv++;
    if (s->rope_scaling_factor > 0.0f) n_kv++;
    if (s->add_ssm_kv) n_kv++;
    if (s->kv_lora_rank > 0) n_kv++;
    if (s->final_softcap > 0.0f) n_kv++;
    if (s->embedding_scale > 0.0f) n_kv++;
    if (s->num_loops > 0) n_kv++;
    if (s->hc_count > 0) n_kv++;
    if (s->hadamard_ver > 0) n_kv++;

    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "fopen %s", path);
    fwrite("GGUF", 1, 4, f);
    w_u32(f, 3);
    w_u64(f, (uint64_t)nt);
    w_u64(f, n_kv);

    char k[128];
    if (s->arch != NULL) w_kv_str(f, "general.architecture", s->arch);
    snprintf(k, sizeof(k), "%s.block_count", pfx);                 w_kv_u32(f, k, s->nl);
    snprintf(k, sizeof(k), "%s.embedding_length", pfx);            w_kv_u32(f, k, s->H);
    snprintf(k, sizeof(k), "%s.attention.head_count", pfx);        w_kv_u32(f, k, s->NH);
    snprintf(k, sizeof(k), "%s.attention.head_count_kv", pfx);
    if (s->nonuniform_nkv_arr) {
        uint32_t arr[2] = { 0u, s->NKV };
        w_kv_u32_arr(f, k, arr, 2);
    } else {
        w_kv_u32(f, k, s->NKV);
    }
    snprintf(k, sizeof(k), "%s.attention.key_length", pfx);        w_kv_u32(f, k, s->HD);
    snprintf(k, sizeof(k), "%s.feed_forward_length", pfx);         w_kv_u32(f, k, s->FF);
    if (s->layernorm_only) {
        snprintf(k, sizeof(k), "%s.attention.layer_norm_epsilon", pfx);
    } else {
        snprintf(k, sizeof(k), "%s.attention.layer_norm_rms_epsilon", pfx);
    }
    w_kv_f32(f, k, 1e-5f);
    snprintf(k, sizeof(k), "%s.rope.freq_base", pfx);              w_kv_f32(f, k, 10000.0f);
    snprintf(k, sizeof(k), "%s.context_length", pfx);              w_kv_u32(f, k, 256);

    if (s->expert_count > 0 || s->force_expert_kv) {
        snprintf(k, sizeof(k), "%s.expert_count", pfx);            w_kv_u32(f, k, s->expert_count);
    }
    if (s->add_loopres_kv) {
        snprintf(k, sizeof(k), "%s.loopres.num_loops", pfx);       w_kv_u32(f, k, 2);
    }
    if (s->set_non_causal) {
        snprintf(k, sizeof(k), "%s.attention.causal", pfx);        w_kv_bool(f, k, false);
    }
    if (s->sliding_window > 0) {
        snprintf(k, sizeof(k), "%s.attention.sliding_window", pfx); w_kv_u32(f, k, s->sliding_window);
    }
    if (s->rope_dim > 0) {
        snprintf(k, sizeof(k), "%s.rope.dimension_count", pfx);    w_kv_u32(f, k, s->rope_dim);
    }
    if (s->rope_scaling_type) {
        snprintf(k, sizeof(k), "%s.rope.scaling.type", pfx);       w_kv_str(f, k, s->rope_scaling_type);
    }
    if (s->rope_scaling_factor > 0.0f) {
        snprintf(k, sizeof(k), "%s.rope.scaling.factor", pfx);     w_kv_f32(f, k, s->rope_scaling_factor);
    }
    if (s->add_ssm_kv) {
        snprintf(k, sizeof(k), "%s.ssm.conv_kernel", pfx);         w_kv_u32(f, k, 4);
    }
    if (s->kv_lora_rank > 0) {
        snprintf(k, sizeof(k), "%s.attention.kv_lora_rank", pfx);  w_kv_u32(f, k, s->kv_lora_rank);
    }
    if (s->final_softcap > 0.0f) {
        snprintf(k, sizeof(k), "%s.final_logit_softcapping", pfx); w_kv_f32(f, k, s->final_softcap);
    }
    if (s->embedding_scale > 0.0f) {
        snprintf(k, sizeof(k), "%s.embedding_scale", pfx);         w_kv_f32(f, k, s->embedding_scale);
    }
    if (s->num_loops > 0) {
        snprintf(k, sizeof(k), "%s.num_loops", pfx);               w_kv_u32(f, k, s->num_loops);
    }
    if (s->hc_count > 0) {
        snprintf(k, sizeof(k), "%s.hyper_connection.count", pfx);  w_kv_u32(f, k, s->hc_count);
    }
    if (s->hadamard_ver > 0) {
        w_kv_u32(f, "prism.hadamard.version", s->hadamard_ver);
    }

    w_kv_str(f, "tokenizer.ggml.model", "gpt2");
    w_kv_str_arr(f, "tokenizer.ggml.tokens", VOCAB, s->vocab);
    w_kv_f32_arr(f, "tokenizer.ggml.scores", scores, s->vocab);
    w_kv_i32_arr(f, "tokenizer.ggml.token_type", ttypes, s->vocab);
    w_kv_u32(f, "tokenizer.ggml.bos_token_id", 1);
    w_kv_u32(f, "tokenizer.ggml.eos_token_id", 2);

    for (int i = 0; i < nt; i++) {
        w_str(f, ts[i].name);
        w_u32(f, ts[i].ndims);
        for (uint32_t d = 0; d < ts[i].ndims; d++) w_u64(f, ts[i].dims[d]);
        w_u32(f, (uint32_t)ts[i].ggml_type);
        w_u64(f, ts[i].offset);
    }

    long pos = ftell(f);
    long pad = (32 - (pos % 32)) % 32;
    for (long p = 0; p < pad; p++) fputc(0, f);

    uint8_t zpad[32] = {0};
    for (int i = 0; i < nt; i++) {
        uint8_t *buf = (uint8_t *)calloc(1, ts[i].nbytes ? ts[i].nbytes : 1u);
        CHECK(buf != NULL, "OOM tensor data");
        fwrite(buf, 1, ts[i].nbytes, f);
        free(buf);
        size_t rem = (32u - (ts[i].nbytes % 32u)) % 32u;
        if (rem) fwrite(zpad, 1, rem, f);
    }
    fclose(f);
}

/* Capture stderr during a tripi_engine_create() call into out_err */
static TriPiEngine *create_capturing_stderr(const char *tmp_dir, const char *gguf_path,
                                            char *out_err, size_t err_cap) {
    char err_path[1024];
    snprintf(err_path, sizeof(err_path), "%s/stderr_cap.txt", tmp_dir);
    fflush(stderr);
    int saved_fd = dup(STDERR_FILENO);
    CHECK(saved_fd >= 0, "dup stderr");
    int cap_fd = open(err_path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    CHECK(cap_fd >= 0, "open stderr cap");
    CHECK(dup2(cap_fd, STDERR_FILENO) >= 0, "dup2 stderr");
    close(cap_fd);

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path = gguf_path;
    cfg.tmax      = 64;
    cfg.n_threads = 2;
    TriPiEngine *eng = tripi_engine_create(&cfg);

    fflush(stderr);
    CHECK(dup2(saved_fd, STDERR_FILENO) >= 0, "restore stderr");
    close(saved_fd);

    if (out_err && err_cap > 0) {
        out_err[0] = '\0';
        FILE *ef = fopen(err_path, "rb");
        if (ef) {
            size_t got = fread(out_err, 1, err_cap - 1u, ef);
            out_err[got] = '\0';
            fclose(ef);
        }
    }
    unlink(err_path);
    return eng;
}

static void expect_rejected(const char *tmp_dir, const char *label,
                            const DenseFixtureSpec *spec, const char *want_substr) {
    char gp[1024];
    snprintf(gp, sizeof(gp), "%s/%s.gguf", tmp_dir, label);
    write_dense_fixture_gguf(gp, spec);

    reset_sentinels();
    char err[2048] = {0};
    TriPiEngine *eng = create_capturing_stderr(tmp_dir, gp, err, sizeof(err));
    CHECK(eng == NULL, "%s: tripi_engine_create MUST reject (stderr=%s)", label, err);
    assert_zero_alloc_or_device_calls(label);
    if (want_substr && want_substr[0]) {
        CHECK(strstr(err, want_substr) != NULL,
              "%s: stderr missing '%s' (got: %s)", label, want_substr, err);
    }
    unlink(gp);
}

/* ============================================================================
 * Custom Dynamic Descriptor for End-to-End tripi_engine_create() Routing Test
 * ============================================================================ */

typedef struct {
    int loaded;
    int prefills;
    int steps;
    int resets;
    int destroys;
    int32_t last_tok;
} CustomDynCtx;

static void custom_dyn_destroy(void *ctx) {
    CustomDynCtx *c = (CustomDynCtx *)ctx;
    if (c) c->destroys++;
}

static void custom_dyn_reset(void *ctx) {
    CustomDynCtx *c = (CustomDynCtx *)ctx;
    if (c) { c->resets++; c->last_tok = 0; }
}

static int custom_dyn_prefill(void *ctx, const int32_t *ids, const float *embeds_opt,
                              int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    (void)embeds_opt; (void)pos0;
    CustomDynCtx *c = (CustomDynCtx *)ctx;
    if (!c || !ids || n <= 0) return TRIPI_OPS_ERR_INVAL;
    c->prefills++;
    c->last_tok = (ids[n - 1] + 1) % 32;
    if (out_h) {
        for (int i = 0; i < 16; i++) out_h[i] = (float)(c->last_tok + i);
    }
    if (out_tok) *out_tok = do_head ? c->last_tok : -1;
    return TRIPI_OPS_OK;
}

static int custom_dyn_step(void *ctx, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    CustomDynCtx *c = (CustomDynCtx *)ctx;
    if (!c) return TRIPI_OPS_ERR_INVAL;
    c->steps++;
    c->last_tok = (tok + pos + 1) % 32;
    if (out_h) {
        for (int i = 0; i < 16; i++) out_h[i] = (float)(c->last_tok + i);
    }
    if (out_tok) *out_tok = c->last_tok;
    return TRIPI_OPS_OK;
}

static int custom_dyn_logits(void *ctx, const float *h, float *out_logits) {
    (void)ctx;
    if (!h || !out_logits) return TRIPI_OPS_ERR_INVAL;
    int best = ((int)lroundf(h[0])) % 32;
    if (best < 0) best += 32;
    for (int v = 0; v < 32; v++) out_logits[v] = (v == best) ? 5.0f : -1.0f;
    return TRIPI_OPS_OK;
}

static CustomDynCtx g_custom_ctx;

static bool match_custom_dyn(const TriPiArchProbe *p) {
    return p && p->arch && strcmp(p->arch, "custom-dyn-e1") == 0;
}

static int load_custom_dyn(struct TriPiEngine *eng) {
    if (!eng || !eng->gguf || !eng->tok) return -1;
    g_custom_ctx.loaded++;
    eng->info.family = (TriPiModelFamily)105;
    eng->info.nl     = 1;
    eng->info.H      = 16;
    eng->info.NH     = 2;
    eng->info.NKV    = 1;
    eng->info.HD     = 8;
    eng->info.FF     = 32;
    eng->info.vocab  = tripi_tok_vocab_size(eng->tok);
    eng->info.tmax   = 64;
    eng->ops         = &eng->arch_desc->ops;
    eng->ops_ctx     = &g_custom_ctx;
    return 0;
}

static const TriPiArchDescriptor g_custom_dyn_desc = {
    .name              = "custom-dyn-e1",
    .family            = 105,
    .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_LOGITS,
    .supported_kv_mask = TRIPI_KV_FMT_F16,
    .default_kv_type   = 0,
    .drafter_caps      = TRIPI_DRAFT_CAP_NONE,
    .max_batch         = 1,
    .max_slots         = 1,
    .match             = match_custom_dyn,
    .load              = load_custom_dyn,
    .ops               = {
        .destroy = custom_dyn_destroy,
        .reset   = custom_dyn_reset,
        .prefill = custom_dyn_prefill,
        .step    = custom_dyn_step,
        .logits  = custom_dyn_logits,
    },
};

static bool match_syn_only_gguf(const TriPiArchProbe *p) {
    return p && p->arch && strcmp(p->arch, "syn-only-no-loader") == 0;
}

static const TriPiArchDescriptor g_syn_only_desc = {
    .name              = "syn-only-no-loader",
    .family            = 106,
    .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_SYNTHETIC,
    .supported_kv_mask = TRIPI_KV_FMT_F16,
    .default_kv_type   = 0,
    .max_batch         = 1,
    .max_slots         = 1,
    .match             = match_syn_only_gguf,
    .load              = NULL,
};

/* ============================================================================
 * Test Cases
 * ============================================================================ */

static void test_missing_and_unknown_arch_plus_inspect(const char *tmp_dir) {
    /* 1. Missing general.architecture -> inspect succeeds, create rejects cleanly */
    {
        DenseFixtureSpec s;
        fixture_default(&s, NULL);
        char gp[1024];
        snprintf(gp, sizeof(gp), "%s/missing_arch.gguf", tmp_dir);
        write_dense_fixture_gguf(gp, &s);

        /* Preserved inspection path (--inspect uses tripi_gguf_open + tripi_gguf_arch + tripi_tok_from_gguf) */
        TriPiGguf *g = tripi_gguf_open(gp);
        CHECK(g != NULL, "inspect: tripi_gguf_open must succeed on missing-arch GGUF");
        CHECK(strcmp(tripi_gguf_arch(g), "") == 0, "inspect: missing arch reads as empty string");
        TriPiTokenizer *tok = tripi_tok_from_gguf(g);
        CHECK(tok != NULL && tripi_tok_vocab_size(tok) == 32, "inspect: tokenizer still readable");
        tripi_tok_free(tok);
        tripi_gguf_close(g);

        reset_sentinels();
        char err[2048] = {0};
        TriPiEngine *eng = create_capturing_stderr(tmp_dir, gp, err, sizeof(err));
        CHECK(eng == NULL, "missing arch must fail tripi_engine_create");
        assert_zero_alloc_or_device_calls("missing_arch");
        CHECK(strstr(err, "general.architecture") != NULL, "missing arch stderr: %s", err);
        unlink(gp);
    }

    /* 2. Empty general.architecture = "" -> rejected cleanly */
    {
        DenseFixtureSpec s;
        fixture_default(&s, "");
        expect_rejected(tmp_dir, "empty_arch", &s, "general.architecture");
    }

    /* 3. Unknown dense-shaped GGUFs (null-descriptor path) + preserved inspection */
    static const char *const kUnknownArchs[] = {
        "mystery_dense_v9", "gemma3", "phi3", "bert", "mistral3", "smollm3", "deepseek", "lfm2"
    };
    for (size_t i = 0; i < sizeof(kUnknownArchs) / sizeof(kUnknownArchs[0]); i++) {
        DenseFixtureSpec s;
        fixture_default(&s, kUnknownArchs[i]);
        char gp[1024];
        snprintf(gp, sizeof(gp), "%s/unk_%s.gguf", tmp_dir, kUnknownArchs[i]);
        write_dense_fixture_gguf(gp, &s);

        /* Preserved inspection */
        TriPiGguf *g = tripi_gguf_open(gp);
        CHECK(g != NULL, "inspect: open unknown arch %s", kUnknownArchs[i]);
        CHECK(strcmp(tripi_gguf_arch(g), kUnknownArchs[i]) == 0, "inspect: arch=%s", kUnknownArchs[i]);
        TriPiTokenizer *tok = tripi_tok_from_gguf(g);
        CHECK(tok != NULL && tripi_tok_vocab_size(tok) == 32, "inspect: tok on unknown %s", kUnknownArchs[i]);
        tripi_tok_free(tok);
        tripi_gguf_close(g);

        /* Null-descriptor path in tripi_engine_create must NOT fall back to dense */
        TriPiArchProbe p;
        memset(&p, 0, sizeof(p));
        p.arch = kUnknownArchs[i];
        CHECK(tripi_registry_find(&p) == NULL, "registry must return NULL for %s", kUnknownArchs[i]);

        reset_sentinels();
        char err[2048] = {0};
        TriPiEngine *eng = create_capturing_stderr(tmp_dir, gp, err, sizeof(err));
        CHECK(eng == NULL, "unknown arch %s must fail tripi_engine_create", kUnknownArchs[i]);
        assert_zero_alloc_or_device_calls(kUnknownArchs[i]);
        CHECK(strstr(err, "unsupported or ambiguous architecture") != NULL,
              "unknown arch %s stderr: %s", kUnknownArchs[i], err);
        unlink(gp);
    }

    printf("[PASS] test_missing_and_unknown_arch_plus_inspect\n");
    g_pass++;
}

static void test_unknown_expert_archs(const char *tmp_dir) {
    static const struct {
        const char *arch;
        uint32_t    ne;
    } kCases[] = {
        { "deepseek2",   64 },
        { "qwen2moe",    60 },
        { "mixtral",     8  },
        { "unknown_moe", 16 },
        { "llama",       8  },
        { "qwen3",       8  },
        { "qwen35",      8  },
    };
    for (size_t i = 0; i < sizeof(kCases) / sizeof(kCases[0]); i++) {
        DenseFixtureSpec s;
        fixture_default(&s, kCases[i].arch);
        s.expert_count = kCases[i].ne;
        char label[64];
        snprintf(label, sizeof(label), "unk_moe_%s_%u", kCases[i].arch, kCases[i].ne);
        expect_rejected(tmp_dir, label, &s, "unsupported MoE architecture");
    }

    printf("[PASS] test_unknown_expert_archs\n");
    g_pass++;
}

static void test_incompatible_dense_layouts(const char *tmp_dir) {
    DenseFixtureSpec s;

    /* Missing required tensor */
    fixture_default(&s, "llama");
    s.omit_attn_v = true;
    expect_rejected(tmp_dir, "dense_missing_v", &s, "attn_v.weight");

    /* Missing required norm */
    fixture_default(&s, "llama");
    s.omit_ffn_norm = true;
    expect_rejected(tmp_dir, "dense_missing_ffn_norm", &s, "ffn_norm.weight");

    /* Bad tensor shape */
    fixture_default(&s, "llama");
    s.bad_attn_q_shape = true;
    expect_rejected(tmp_dir, "dense_bad_q_shape", &s, "shape mismatch");

    /* Vocab underflow (token_embd rows < tokenizer vocab) */
    fixture_default(&s, "llama");
    s.emb_rows = 16;
    expect_rejected(tmp_dir, "dense_vocab_underflow", &s, "token_embd.weight");

    /* Invalid head/layer/hidden ranges */
    fixture_default(&s, "llama");
    s.NH = 3; s.NKV = 2;
    expect_rejected(tmp_dir, "dense_bad_gqa", &s, "invalid GQA head counts");

    fixture_default(&s, "llama");
    s.HD = 12; /* not multiple of 8 */
    expect_rejected(tmp_dir, "dense_bad_hd", &s, "invalid head_dim");

    fixture_default(&s, "llama");
    s.H = 18; /* not multiple of 4 */
    expect_rejected(tmp_dir, "dense_bad_h", &s, "invalid embedding_length");

    fixture_default(&s, "llama");
    s.nl = 0;
    expect_rejected(tmp_dir, "dense_zero_nl", &s, "invalid block_count");

    /* Unsupported GGML weight type for v2_dense (Q4_1 = 3) and misaligned K for Q4_K (12) */
    fixture_default(&s, "llama");
    s.H = 32; s.NH = 4; s.NKV = 2; s.HD = 8;
    s.attn_q_ggml_type = 3; /* Q4_1 */
    expect_rejected(tmp_dir, "dense_unsupported_q4_1", &s, "unsupported weight ggml_type=3");

    fixture_default(&s, "llama");
    s.H = 32; s.NH = 4; s.NKV = 2; s.HD = 8;
    s.attn_q_ggml_type = 12; /* Q4_K needs K % 256 == 0, H=32 fails fail-closed at GGUF open */
    expect_rejected(tmp_dir, "dense_misaligned_q4k", &s, "unaligned tensor");
    expect_rejected(tmp_dir, "dense_misaligned_q4k_type", &s, "ggml_type=12");

    /* Qwen2 QKV bias present -> rejected so biases are never silently dropped */
    fixture_default(&s, "qwen2");
    s.add_q_bias = true;
    expect_rejected(tmp_dir, "qwen2_with_q_bias", &s, "blk.0.attn_q.bias");

    /* Post-attention norm / attention gate -> rejected */
    fixture_default(&s, "llama");
    s.add_post_attn_norm = true;
    expect_rejected(tmp_dir, "dense_post_norm", &s, "blk.0.post_attention_norm.weight");

    fixture_default(&s, "qwen3");
    s.add_attn_gate = true;
    expect_rejected(tmp_dir, "dense_attn_gate", &s, "blk.0.attn_gate.weight");

    /* Sliding window, non-causal, MLA, LayerNorm-only */
    fixture_default(&s, "llama");
    s.sliding_window = 4096;
    expect_rejected(tmp_dir, "dense_swa", &s, "sliding-window");

    fixture_default(&s, "llama");
    s.set_non_causal = true;
    expect_rejected(tmp_dir, "dense_non_causal", &s, "non-causal");

    fixture_default(&s, "llama");
    s.kv_lora_rank = 16;
    expect_rejected(tmp_dir, "dense_mla", &s, "MLA");

    fixture_default(&s, "llama");
    s.layernorm_only = true;
    expect_rejected(tmp_dir, "dense_layernorm", &s, "LayerNorm");

    /* Partial RoPE, RoPE scaling, rope_freqs.weight */
    fixture_default(&s, "llama");
    s.rope_dim = 4;
    expect_rejected(tmp_dir, "dense_partial_rope", &s, "partial RoPE");

    fixture_default(&s, "llama");
    s.rope_scaling_type = "yarn";
    expect_rejected(tmp_dir, "dense_rope_scaling_type", &s, "RoPE scaling");

    fixture_default(&s, "llama");
    s.rope_scaling_factor = 4.0f;
    expect_rejected(tmp_dir, "dense_rope_scaling_factor", &s, "RoPE scaling factor");

    fixture_default(&s, "llama");
    s.add_rope_freqs = true;
    expect_rejected(tmp_dir, "dense_rope_freqs", &s, "rope_freqs.weight");

    /* Recurrence / SSM / non-uniform head_count_kv array */
    fixture_default(&s, "llama");
    s.add_ssm_kv = true;
    expect_rejected(tmp_dir, "dense_ssm_kv", &s, "SSM/ShortConv/recurrent");

    fixture_default(&s, "llama");
    s.nl = 2;
    s.nonuniform_nkv_arr = true;
    expect_rejected(tmp_dir, "dense_nonuniform_nkv", &s, "uniform positive attention.head_count_kv");

    /* Auxiliary passes: softcap, embedding_scale, num_loops, HC, Hadamard */
    fixture_default(&s, "llama");
    s.final_softcap = 30.0f;
    expect_rejected(tmp_dir, "dense_softcap", &s, "softcapping");

    fixture_default(&s, "llama");
    s.embedding_scale = 2.0f;
    expect_rejected(tmp_dir, "dense_emb_scale", &s, "embedding_scale");

    fixture_default(&s, "llama");
    s.num_loops = 2;
    expect_rejected(tmp_dir, "dense_num_loops", &s, "auxiliary pass");

    fixture_default(&s, "llama");
    s.hc_count = 4;
    expect_rejected(tmp_dir, "dense_hc", &s, "auxiliary pass");

    fixture_default(&s, "llama");
    s.hadamard_ver = 1;
    expect_rejected(tmp_dir, "dense_hadamard", &s, "auxiliary pass");

    /* LoopRes guard preserved on non-MoE families */
    fixture_default(&s, "llama");
    s.add_loopres_kv = true;
    expect_rejected(tmp_dir, "dense_loopres_kv", &s, "LoopRes");

    fixture_default(&s, "ernie4_5");
    s.add_loopres_tensor = true;
    expect_rejected(tmp_dir, "dense_loopres_tensor", &s, "LoopRes");

    printf("[PASS] test_incompatible_dense_layouts\n");
    g_pass++;
}

static void test_standalone_pixellm_synthetic_and_moe_guards(const char *tmp_dir) {
    DenseFixtureSpec s;

    /* Ideogram 4 standalone diagnostic guard runs BEFORE pool/loader/device */
    fixture_default(&s, "ideogram4");
    expect_rejected(tmp_dir, "guard_ideogram4", &s, "Ideogram 4");

    /* PixelLM as GGUF rejected cleanly (must not fall through to dense loader) */
    fixture_default(&s, "pixellm");
    expect_rejected(tmp_dir, "guard_pixellm_gguf", &s, "SafeTensors");

    /* Known MoE arch missing experts rejected BEFORE pool/loader/device */
    fixture_default(&s, "qwen3moe");
    s.force_expert_kv = true;
    s.expert_count = 0;
    expect_rejected(tmp_dir, "guard_qwen3moe_no_exp", &s, "requires positive expert_count");

    /* Synthetic-only custom descriptor with load==NULL must NOT fall through to dense */
    CHECK(tripi_registry_register(&g_syn_only_desc) == 0, "register syn-only");
    fixture_default(&s, "syn-only-no-loader");
    expect_rejected(tmp_dir, "guard_syn_only", &s, "no GGUF loader hook");
    CHECK(tripi_registry_unregister("syn-only-no-loader") == 0, "unregister syn-only");

    printf("[PASS] test_standalone_pixellm_synthetic_and_moe_guards\n");
    g_pass++;
}

static void test_positive_dense_and_custom_dynamic_routing(const char *tmp_dir) {
    /* 1. Valid known dense layouts pass validation and reach tripi_eng_load_dense_gqa */
    static const struct {
        const char *label;
        const char *arch;
        bool        tied;
        bool        qk_norm;
        uint32_t    NH;
        uint32_t    NKV;
        uint32_t    HD;
        uint32_t    emb_rows;
    } kValidDense[] = {
        { "valid_llama",    "llama",    false, false, 2, 1, 8, 32 },
        { "valid_ernie4_5", "ernie4_5", true,  false, 2, 1, 8, 32 },
        /* Qwen3-0.6B style: NH*HD (32) != H (16), QK-norm present, padded vocab rows (40 >= 32) */
        { "valid_qwen3",    "qwen3",    false, true,  4, 2, 8, 40 },
        { "valid_qwen2",    "qwen2",    false, false, 2, 1, 8, 32 },
    };
    for (size_t i = 0; i < sizeof(kValidDense) / sizeof(kValidDense[0]); i++) {
        DenseFixtureSpec s;
        fixture_default(&s, kValidDense[i].arch);
        s.tied_output = kValidDense[i].tied;
        s.add_qk_norm = kValidDense[i].qk_norm;
        s.NH          = kValidDense[i].NH;
        s.NKV         = kValidDense[i].NKV;
        s.HD          = kValidDense[i].HD;
        s.emb_rows    = kValidDense[i].emb_rows;

        char gp[1024];
        snprintf(gp, sizeof(gp), "%s/%s.gguf", tmp_dir, kValidDense[i].label);
        write_dense_fixture_gguf(gp, &s);

        reset_sentinels();
        char err[2048] = {0};
        /* Our stub tripi_eng_load_dense_gqa records the call and returns -1 (no v2 NEON on host) */
        TriPiEngine *eng = create_capturing_stderr(tmp_dir, gp, err, sizeof(err));
        CHECK(eng == NULL, "%s: stub loader returns -1", kValidDense[i].label);
        CHECK(g_stub_dense_load_calls == 1,
              "%s: valid dense layout must pass pre-allocation validation and reach dense loader (err=%s)",
              kValidDense[i].label, err);
        CHECK(g_stub_v2_pool_calls == 1, "%s: v2 pool acquired for valid dense model", kValidDense[i].label);
        unlink(gp);
    }

    /* 2. Custom dynamic descriptor registered at runtime works E2E through tripi_engine_create() */
    {
        memset(&g_custom_ctx, 0, sizeof(g_custom_ctx));
        CHECK(tripi_registry_register(&g_custom_dyn_desc) == 0, "register custom-dyn-e1");

        DenseFixtureSpec s;
        fixture_default(&s, "custom-dyn-e1");
        char gp[1024];
        snprintf(gp, sizeof(gp), "%s/custom_dyn.gguf", tmp_dir);
        write_dense_fixture_gguf(gp, &s);

        reset_sentinels();
        char err[2048] = {0};
        TriPiEngine *eng = create_capturing_stderr(tmp_dir, gp, err, sizeof(err));
        CHECK(eng != NULL, "custom dynamic descriptor must succeed through tripi_engine_create (err=%s)", err);
        CHECK(g_custom_ctx.loaded == 1, "custom loader called once");
        assert_zero_alloc_or_device_calls("custom_dyn_e1");
        CHECK(tripi_engine_descriptor(eng) == &g_custom_dyn_desc, "engine descriptor matches custom");

        TriPiEngineInfo info;
        tripi_engine_info(eng, &info);
        CHECK(strcmp(info.arch, "custom-dyn-e1") == 0 && info.vocab == 32 && info.H == 16,
              "custom engine info");

        int32_t prompt[3] = { 1, 5, 10 };
        float h[16] = {0};
        int32_t t0 = -1, t1 = -1;
        CHECK(tripi_engine_prefill_ex(eng, prompt, 3, 0, true, h, &t0) == 0 && t0 == 11,
              "custom prefill_ex");
        CHECK(tripi_engine_step_ex(eng, t0, 3, h, &t1) == 0 && t1 == 15, "custom step_ex");
        float logits[32] = {0};
        CHECK(tripi_engine_logits(eng, h, logits) == 0, "custom logits");
        int best = 0;
        for (int v = 1; v < 32; v++) if (logits[v] > logits[best]) best = v;
        CHECK(best == t1, "custom logits argmax matches step_ex");

        tripi_engine_reset(eng);
        CHECK(g_custom_ctx.resets == 1, "custom reset");
        tripi_engine_destroy(eng);
        CHECK(g_custom_ctx.destroys == 1, "custom destroy");

        /* After unregistering, the exact same GGUF must be rejected cleanly */
        CHECK(tripi_registry_unregister("custom-dyn-e1") == 0, "unregister custom-dyn-e1");
        reset_sentinels();
        eng = create_capturing_stderr(tmp_dir, gp, err, sizeof(err));
        CHECK(eng == NULL, "unregistered custom arch must be rejected");
        assert_zero_alloc_or_device_calls("custom_dyn_unregistered");
        CHECK(strstr(err, "unsupported or ambiguous architecture") != NULL, "unregistered stderr: %s", err);
        unlink(gp);
    }

    printf("[PASS] test_positive_dense_and_custom_dynamic_routing\n");
    g_pass++;
}

int main(void) {
    char tmp_tmpl[] = "/tmp/tripi_reg_strict_XXXXXX";
    char *tmp_dir = mkdtemp(tmp_tmpl);
    CHECK(tmp_dir != NULL, "mkdtemp");

    test_missing_and_unknown_arch_plus_inspect(tmp_dir);
    test_unknown_expert_archs(tmp_dir);
    test_incompatible_dense_layouts(tmp_dir);
    test_standalone_pixellm_synthetic_and_moe_guards(tmp_dir);
    test_positive_dense_and_custom_dynamic_routing(tmp_dir);

    rmdir(tmp_dir);
    printf("test_registry_strict_unit: ALL %d SUITES PASSED\n", g_pass);
    return 0;
}
