/*
 * tripi_hf_convert.h - Pure-C11 HuggingFace SafeTensors validator, load-plan API,
 *                      streaming GGUF v3 converter, and deterministic quantizer (V6).
 *
 * Design invariants:
 *   - Pure declarative schema validation: NEVER executes model-provided code
 *     (`trust_remote_code` / `auto_map` strictly forbidden and rejected).
 *   - Shared validation & tensor mapping between direct HF inspection/loading and
 *     HF SafeTensors -> GGUF v3 conversion.
 *   - Streaming bounded-memory writer with temporary file + fsync + atomic rename
 *     (partial/failed runs unlink temporary files and never expose corrupt targets).
 *   - Deterministic portable Q8_0 and Q4_K block packing with optional imatrix
 *     calibration (JSON or binary) and mixed-precision JSON recipes.
 *   - Zero library abort()/exit(); all failures return error codes with diagnostics.
 */
#ifndef TRIPI_HF_CONVERT_H
#define TRIPI_HF_CONVERT_H

#include "tripi_gguf.h"
#include "tripi_safetensors.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_HF_ARCH_UNKNOWN = 0,
    TRIPI_HF_ARCH_QWEN3   = 1, /* Qwen3ForCausalLM -> GGUF "qwen3" (NEOX RoPE) */
    TRIPI_HF_ARCH_LLAMA   = 2, /* LlamaForCausalLM -> GGUF "llama" (NORM RoPE) */
    TRIPI_HF_ARCH_QWEN2   = 3, /* Qwen2ForCausalLM -> GGUF "qwen2" (NEOX RoPE) */
} TriPiHfArch;

/* Target tensor encoding types (values match GGML type IDs except AUTO = -1). */
typedef enum {
    TRIPI_HF_QUANT_AUTO = -1, /* Preserve native source unquantized dtype per tensor */
    TRIPI_HF_QUANT_F32  = 0,  /* GGML F32  (4 B / elem) */
    TRIPI_HF_QUANT_F16  = 1,  /* GGML F16  (2 B / elem) */
    TRIPI_HF_QUANT_Q8_0 = 8,  /* GGML Q8_0 (34 B / 32 elems) */
    TRIPI_HF_QUANT_Q4_K = 12, /* GGML Q4_K (144 B / 256 elems) */
    TRIPI_HF_QUANT_BF16 = 30, /* GGML BF16 (2 B / elem) */
} TriPiHfQuantType;

typedef enum {
    TRIPI_HF_ROLE_OTHER = 0,
    TRIPI_HF_ROLE_EMBD,
    TRIPI_HF_ROLE_OUTPUT,
    TRIPI_HF_ROLE_OUT_NORM,
    TRIPI_HF_ROLE_ATTN_NORM,
    TRIPI_HF_ROLE_FFN_NORM,
    TRIPI_HF_ROLE_Q_NORM,
    TRIPI_HF_ROLE_K_NORM,
    TRIPI_HF_ROLE_ATTN_Q,
    TRIPI_HF_ROLE_ATTN_K,
    TRIPI_HF_ROLE_ATTN_V,
    TRIPI_HF_ROLE_ATTN_O,
    TRIPI_HF_ROLE_FFN_GATE,
    TRIPI_HF_ROLE_FFN_UP,
    TRIPI_HF_ROLE_FFN_DOWN,
} TriPiHfTensorRole;

typedef struct {
    TriPiHfArch arch;
    char        hf_arch_name[64];
    char        gguf_arch[32];

    uint32_t    num_hidden_layers;
    uint32_t    hidden_size;
    uint32_t    num_attention_heads;
    uint32_t    num_key_value_heads;
    uint32_t    head_dim;
    uint32_t    intermediate_size;
    uint32_t    vocab_size;
    uint32_t    max_position_embeddings;

    float       rms_norm_eps;
    float       rope_theta;

    bool        tie_word_embeddings;
    bool        has_qk_norm;
    bool        has_output_weight;

    int32_t     bos_token_id;
    int32_t     eos_token_id;
    int32_t     eot_token_id;
    int32_t     pad_token_id;
    int32_t     unk_token_id;
} TriPiHfConfig;

typedef struct {
    char                hf_name[128];
    char                gguf_name[128];
    TriPiHfTensorRole   role;
    int32_t             layer_idx;         /* -1 for global tensors */
    int32_t             shard_idx;
    TriPiStDtype        src_dtype;
    uint32_t            ndims;             /* 1 or 2 */
    uint64_t            hf_dims[2];        /* PyTorch/SafeTensors row-major [N, K] or [D] */
    uint64_t            gguf_dims[2];      /* GGUF dimension order [K, N] or [D] */
    uint64_t            n_elems;
    uint64_t            src_nbytes;
    bool                permute_rope_norm; /* true for LlamaForCausalLM attn_q / attn_k */
    uint32_t            rope_heads;
    uint32_t            rope_head_dim;
    const TriPiStTensor *st_tensor;        /* Zero-copy pointer into mmap'd shard */
} TriPiHfTensorEntry;

typedef struct {
    char      ggml_model[32]; /* "gpt2" (BPE) or "llama" (Unigram/SPM) */
    char      ggml_pre[32];   /* "qwen2", "llama-bpe", etc. */
    uint32_t  vocab_size;
    char    **tokens;         /* [vocab_size] */
    int32_t  *token_types;    /* [vocab_size] (1=normal, 3=control, 4=user, 5=unused, 6=byte) */
    float    *scores;         /* optional [vocab_size] (NULL for BPE without scores) */
    char    **merges;         /* optional [n_merges], each formatted "tokA tokB" */
    uint32_t  n_merges;

    int32_t   bos_id;
    int32_t   eos_id;
    int32_t   eot_id;
    int32_t   pad_id;
    int32_t   unk_id;

    bool      has_add_bos;
    bool      add_bos;
    bool      has_add_eos;
    bool      add_eos;
    bool      has_add_space_prefix;
    bool      add_space_prefix;

    char     *chat_template;  /* optional, NULL if absent */
} TriPiHfTokenizerMeta;

typedef struct TriPiHfModel     TriPiHfModel;
typedef struct TriPiQuantRecipe TriPiQuantRecipe;
typedef struct TriPiImatrix     TriPiImatrix;

typedef struct {
    TriPiHfQuantType        out_type;         /* Default target format (AUTO/F32/F16/BF16/Q8_0/Q4_K) */
    const TriPiQuantRecipe *recipe;           /* Optional mixed-precision per-tensor recipe */
    const TriPiImatrix     *imatrix;          /* Optional importance matrix for Q8_0 / Q4_K */
    const char             *model_name;       /* Optional general.name override (HF conversion) */
    uint64_t                max_output_bytes; /* 0 = unlimited; non-zero enforces strict byte cap */
    bool                    verbose;          /* Emit per-tensor summary to stderr if true */
} TriPiHfConvertOpts;

typedef struct {
    uint64_t n_tensors;
    uint64_t n_kvs;
    uint64_t input_bytes;
    uint64_t output_bytes;
    uint64_t peak_work_bytes;
    uint32_t count_f32;
    uint32_t count_f16;
    uint32_t count_bf16;
    uint32_t count_q8_0;
    uint32_t count_q4_k;
    uint32_t count_imatrix_used;
} TriPiHfConvertStats;

/* ---- Quant type helpers ---- */
int              tripi_hf_quant_type_parse(const char *name, TriPiHfQuantType *out);
const char      *tripi_hf_quant_type_name(TriPiHfQuantType qt);
const char      *tripi_hf_dtype_name(TriPiStDtype dt);
uint64_t         tripi_hf_permute_rope_src_row(uint64_t dst_row, uint32_t n_heads, uint32_t head_dim);

/* ---- Shared HF SafeTensors inspection / direct load-plan API ---- */
TriPiHfModel               *tripi_hf_open(const char *hf_dir, char *err_buf, size_t err_cap);
void                        tripi_hf_close(TriPiHfModel *m);
const TriPiHfConfig        *tripi_hf_config(const TriPiHfModel *m);
const TriPiHfTokenizerMeta *tripi_hf_tokenizer(const TriPiHfModel *m);
uint32_t                    tripi_hf_num_shards(const TriPiHfModel *m);
const char                 *tripi_hf_shard_name(const TriPiHfModel *m, uint32_t idx);
uint32_t                    tripi_hf_num_tensors(const TriPiHfModel *m);
const TriPiHfTensorEntry   *tripi_hf_tensor_at(const TriPiHfModel *m, uint32_t idx);
const TriPiHfTensorEntry   *tripi_hf_find_by_gguf(const TriPiHfModel *m, const char *gguf_name);
const TriPiHfTensorEntry   *tripi_hf_find_by_hf(const TriPiHfModel *m, const char *hf_name);
uint64_t                    tripi_hf_total_src_bytes(const TriPiHfModel *m);
int                         tripi_hf_plan_tensor_type(const TriPiHfModel *m,
                                                      uint32_t tensor_idx,
                                                      TriPiHfQuantType out_type,
                                                      const TriPiQuantRecipe *recipe,
                                                      TriPiHfQuantType *out_resolved,
                                                      char *err_buf, size_t err_cap);
uint64_t                    tripi_hf_estimate_gguf_bytes(const TriPiHfModel *m,
                                                         TriPiHfQuantType out_type,
                                                         const TriPiQuantRecipe *recipe);

/* ---- Mixed-precision JSON recipe API (TriPi RCO/GSQ compatible concepts) ---- */
TriPiQuantRecipe *tripi_quant_recipe_load(const char *path, char *err_buf, size_t err_cap);
TriPiQuantRecipe *tripi_quant_recipe_parse(const char *json_str, size_t len,
                                           char *err_buf, size_t err_cap);
void              tripi_quant_recipe_free(TriPiQuantRecipe *r);
const char       *tripi_quant_recipe_name(const TriPiQuantRecipe *r);
bool              tripi_quant_recipe_has_default(const TriPiQuantRecipe *r);
TriPiHfQuantType  tripi_quant_recipe_default(const TriPiQuantRecipe *r);
int               tripi_quant_recipe_resolve(const TriPiQuantRecipe *r,
                                             const char *gguf_name,
                                             uint32_t ndims,
                                             bool is_tied_embd,
                                             TriPiHfQuantType fallback,
                                             TriPiHfQuantType *out_type,
                                             char *err_buf, size_t err_cap);

/* ---- Importance matrix (imatrix) API (JSON or binary) ---- */
TriPiImatrix *tripi_imatrix_load(const char *path, char *err_buf, size_t err_cap);
void          tripi_imatrix_free(TriPiImatrix *im);
uint32_t      tripi_imatrix_count(const TriPiImatrix *im);
const float  *tripi_imatrix_find(const TriPiImatrix *im, const char *name, uint32_t *out_len);

/* ---- Deterministic portable row quantizers (bit-accurate GGML Q8_0 / Q4_K) ---- */
int tripi_hf_quant_row_q8_0(const float *src, uint32_t K, const float *imp_opt, uint8_t *dst);
int tripi_hf_quant_row_q4_k(const float *src, uint32_t K, const float *imp_opt, uint8_t *dst);

/* ---- Streaming bounded-memory atomic GGUF v3 conversion & quantization ---- */
void tripi_hf_convert_opts_default(TriPiHfConvertOpts *opts);

int tripi_hf_convert_to_gguf(const char *hf_dir,
                             const char *out_gguf_path,
                             const TriPiHfConvertOpts *opts,
                             TriPiHfConvertStats *out_stats,
                             char *err_buf, size_t err_cap);

int tripi_gguf_quantize_file(const char *in_gguf_path,
                             const char *out_gguf_path,
                             const TriPiHfConvertOpts *opts,
                             TriPiHfConvertStats *out_stats,
                             char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_HF_CONVERT_H */
