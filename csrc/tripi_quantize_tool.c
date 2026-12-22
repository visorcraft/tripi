/*
 * tripi_quantize_tool.c - Standalone CLI `tripi-quantize` for HuggingFace SafeTensors
 *                         inspection, GGUF v3 conversion, and deterministic quantization (V6).
 *
 * Modes:
 *   tripi-quantize inspect-hf  <hf-dir> [--outtype <type>] [--recipe <json>] [--json]
 *   tripi-quantize hf-to-gguf  <hf-dir> <out.gguf> [--outtype <type>] [--recipe <json>]
 *                               [--imatrix <file>] [--name <str>] [--max-output-bytes <N>] [--verbose]
 *   tripi-quantize quantize    <in.gguf> <out.gguf> [<type> | --outtype <type>]
 *                               [--recipe <json>] [--imatrix <file>] [--max-output-bytes <N>] [--verbose]
 *   tripi-quantize --help
 */
#define _GNU_SOURCE

#include "tripi_hf_convert.h"
#include "tripi_json.h"
#include "tripi_version.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(FILE *fp) {
    fprintf(fp,
        "tripi-quantize %s - Pure-C11 HuggingFace SafeTensors -> GGUF v3 converter & quantizer\n"
        "\n"
        "Usage:\n"
        "  tripi-quantize inspect-hf <hf-dir> [options]\n"
        "  tripi-quantize hf-to-gguf <hf-dir> <out.gguf> [options]\n"
        "  tripi-quantize quantize   <in.gguf> <out.gguf> [<type>] [options]\n"
        "  tripi-quantize --help\n"
        "\n"
        "Supported HF architectures (strict declarative schema; trust_remote_code forbidden):\n"
        "  Qwen3ForCausalLM (qwen3), LlamaForCausalLM (llama), Qwen2ForCausalLM (qwen2, bias-free)\n"
        "\n"
        "Supported output types (--outtype):\n"
        "  auto  Preserve native F32/F16/BF16 dtype per tensor (hf-to-gguf / inspect-hf only)\n"
        "  f32   Unquantized IEEE-754 float32\n"
        "  f16   Unquantized IEEE-754 float16\n"
        "  bf16  Unquantized bfloat16\n"
        "  q8_0  Deterministic GGML Q8_0 (34 B / 32 weights; 1D norms kept in F32)\n"
        "  q4_k  Deterministic GGML Q4_K (144 B / 256 weights; 1D norms kept in F32)\n"
        "\n"
        "Options:\n"
        "  --outtype <type>          Target tensor encoding (default: auto for hf-to-gguf/inspect-hf)\n"
        "  --recipe <recipe.json>    Mixed-precision JSON recipe (TriPi RCO/GSQ compatible)\n"
        "  --imatrix <file>          Importance matrix calibration file (JSON or binary .dat/TPIM)\n"
        "  --name <model-name>       Override general.name GGUF metadata (hf-to-gguf only)\n"
        "  --max-output-bytes <N>    Strict output byte budget cap (atomic abort if exceeded)\n"
        "  --json                    Emit machine-readable JSON (inspect-hf only)\n"
        "  --verbose, -v             Log per-tensor conversion/quantization plan to stderr\n"
        "  --help, -h                Show this help and exit\n"
        "\n"
        "Atomic output guarantee:\n"
        "  All GGUF writes stream into a unique sibling temporary file, call fsync(), and\n"
        "  atomically replace <out.gguf> via rename(). Any validation, quantization, or I/O\n"
        "  error deletes the temporary file so partial outputs never become visible.\n",
        TRIPI_VERSION);
}

static int parse_u64_strict(const char *s, uint64_t *out) {
    if (!s || !s[0] || !out) return -1;
    for (const char *p = s; *p; p++) {
        if (!isdigit((unsigned char)*p)) return -1;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int cmd_inspect_hf(int argc, char **argv) {
    const char *hf_dir      = NULL;
    const char *recipe_path = NULL;
    TriPiHfQuantType out_type = TRIPI_HF_QUANT_AUTO;
    bool has_outtype = false;
    bool as_json     = false;

    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            print_usage(stdout);
            return 0;
        } else if (strcmp(a, "--outtype") == 0) {
            if (has_outtype || i + 1 >= argc) {
                fprintf(stderr, "error: invalid or duplicate --outtype\n");
                return 2;
            }
            if (tripi_hf_quant_type_parse(argv[++i], &out_type) != 0) {
                fprintf(stderr, "error: unsupported --outtype '%s'\n", argv[i]);
                return 2;
            }
            has_outtype = true;
        } else if (strcmp(a, "--recipe") == 0) {
            if (recipe_path || i + 1 >= argc) {
                fprintf(stderr, "error: invalid or duplicate --recipe\n");
                return 2;
            }
            recipe_path = argv[++i];
        } else if (strcmp(a, "--json") == 0) {
            as_json = true;
        } else if (a[0] == '-') {
            fprintf(stderr, "error: unknown option for inspect-hf: '%s'\n", a);
            return 2;
        } else if (!hf_dir) {
            hf_dir = a;
        } else {
            fprintf(stderr, "error: unexpected positional argument '%s'\n", a);
            return 2;
        }
    }

    if (!hf_dir || !hf_dir[0]) {
        fprintf(stderr, "error: inspect-hf requires <hf-dir>\n");
        return 2;
    }

    char err[512] = {0};
    TriPiQuantRecipe *recipe = NULL;
    if (recipe_path) {
        recipe = tripi_quant_recipe_load(recipe_path, err, sizeof(err));
        if (!recipe) {
            fprintf(stderr, "error: %s\n", err[0] ? err : "failed to load recipe");
            return 1;
        }
    }

    TriPiHfModel *m = tripi_hf_open(hf_dir, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "error: %s\n", err[0] ? err : "HF directory validation failed");
        tripi_quant_recipe_free(recipe);
        return 1;
    }

    const TriPiHfConfig *cfg = tripi_hf_config(m);
    const TriPiHfTokenizerMeta *tok = tripi_hf_tokenizer(m);
    uint64_t src_bytes = tripi_hf_total_src_bytes(m);
    uint32_t nt = tripi_hf_num_tensors(m);
    TriPiHfQuantType *resolved_types = (TriPiHfQuantType *)calloc(nt ? nt : 1u, sizeof(TriPiHfQuantType));
    if (!resolved_types) {
        fprintf(stderr, "error: out of memory\n");
        tripi_hf_close(m);
        tripi_quant_recipe_free(recipe);
        return 1;
    }
    for (uint32_t i = 0; i < nt; i++) {
        if (tripi_hf_plan_tensor_type(m, i, out_type, recipe, &resolved_types[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "error: %s\n", err[0] ? err : "failed to resolve tensor target type");
            free(resolved_types);
            tripi_hf_close(m);
            tripi_quant_recipe_free(recipe);
            return 1;
        }
    }
    uint64_t est_bytes = tripi_hf_estimate_gguf_bytes(m, out_type, recipe);
    if (est_bytes == 0) {
        fprintf(stderr, "error: failed to estimate GGUF output size\n");
        free(resolved_types);
        tripi_hf_close(m);
        tripi_quant_recipe_free(recipe);
        return 1;
    }

    if (as_json) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 4096u);
        tripi_jb_puts(&jb, "{\n");
        tripi_jb_puts(&jb, "  \"hf_architecture\": "); tripi_jb_cstr(&jb, cfg->hf_arch_name); tripi_jb_puts(&jb, ",\n");
        tripi_jb_puts(&jb, "  \"gguf_architecture\": "); tripi_jb_cstr(&jb, cfg->gguf_arch); tripi_jb_puts(&jb, ",\n");
        tripi_jb_printf(&jb, "  \"num_hidden_layers\": %u,\n", cfg->num_hidden_layers);
        tripi_jb_printf(&jb, "  \"hidden_size\": %u,\n", cfg->hidden_size);
        tripi_jb_printf(&jb, "  \"num_attention_heads\": %u,\n", cfg->num_attention_heads);
        tripi_jb_printf(&jb, "  \"num_key_value_heads\": %u,\n", cfg->num_key_value_heads);
        tripi_jb_printf(&jb, "  \"head_dim\": %u,\n", cfg->head_dim);
        tripi_jb_printf(&jb, "  \"intermediate_size\": %u,\n", cfg->intermediate_size);
        tripi_jb_printf(&jb, "  \"vocab_size\": %u,\n", cfg->vocab_size);
        tripi_jb_printf(&jb, "  \"tokenizer_vocab_size\": %u,\n", tok->vocab_size);
        tripi_jb_printf(&jb, "  \"tokenizer_merges\": %u,\n", tok->n_merges);
        tripi_jb_printf(&jb, "  \"tie_word_embeddings\": %s,\n", cfg->tie_word_embeddings ? "true" : "false");
        tripi_jb_printf(&jb, "  \"has_qk_norm\": %s,\n", cfg->has_qk_norm ? "true" : "false");
        tripi_jb_printf(&jb, "  \"has_output_weight\": %s,\n", cfg->has_output_weight ? "true" : "false");
        tripi_jb_printf(&jb, "  \"shards\": %u,\n", tripi_hf_num_shards(m));
        tripi_jb_printf(&jb, "  \"tensors\": %u,\n", nt);
        tripi_jb_printf(&jb, "  \"source_bytes\": %" PRIu64 ",\n", src_bytes);
        tripi_jb_printf(&jb, "  \"estimated_gguf_bytes\": %" PRIu64 ",\n", est_bytes);
        tripi_jb_puts(&jb, "  \"tensor_map\": [\n");
        for (uint32_t i = 0; i < nt; i++) {
            const TriPiHfTensorEntry *e = tripi_hf_tensor_at(m, i);
            tripi_jb_puts(&jb, "    {\"hf\": ");
            tripi_jb_cstr(&jb, e->hf_name);
            tripi_jb_puts(&jb, ", \"gguf\": ");
            tripi_jb_cstr(&jb, e->gguf_name);
            tripi_jb_puts(&jb, ", \"src_dtype\": ");
            tripi_jb_cstr(&jb, tripi_hf_dtype_name(e->src_dtype));
            tripi_jb_puts(&jb, ", \"target_type\": ");
            tripi_jb_cstr(&jb, tripi_hf_quant_type_name(resolved_types[i]));
            tripi_jb_printf(&jb, ", \"rope_norm_permute\": %s}", e->permute_rope_norm ? "true" : "false");
            tripi_jb_puts(&jb, (i + 1 < nt) ? ",\n" : "\n");
        }
        tripi_jb_puts(&jb, "  ]\n}\n");
        fputs(jb.buf ? jb.buf : "{}\n", stdout);
        tripi_jb_free(&jb);
    } else {
        printf("HF Directory       : %s\n", hf_dir);
        printf("Architecture       : %s -> GGUF '%s'\n", cfg->hf_arch_name, cfg->gguf_arch);
        printf("Geometry           : nl=%u H=%u NH=%u NKV=%u HD=%u FF=%u vocab=%u ctx=%u\n",
               cfg->num_hidden_layers, cfg->hidden_size, cfg->num_attention_heads,
               cfg->num_key_value_heads, cfg->head_dim, cfg->intermediate_size,
               cfg->vocab_size, cfg->max_position_embeddings);
        printf("Options            : tie_word_embeddings=%s has_output_weight=%s qk_norm=%s eps=%g rope_theta=%g\n",
               cfg->tie_word_embeddings ? "true" : "false",
               cfg->has_output_weight ? "true" : "false",
               cfg->has_qk_norm ? "true" : "false",
               cfg->rms_norm_eps, cfg->rope_theta);
        printf("Tokenizer          : model=%s pre=%s vocab=%u merges=%u bos=%d eos=%d pad=%d chat_template=%s\n",
               tok->ggml_model, tok->ggml_pre[0] ? tok->ggml_pre : "(none)",
               tok->vocab_size, tok->n_merges, tok->bos_id, tok->eos_id, tok->pad_id,
               tok->chat_template ? "present" : "none");
        printf("Shards (%u)         :", tripi_hf_num_shards(m));
        for (uint32_t s = 0; s < tripi_hf_num_shards(m); s++) {
            printf(" %s", tripi_hf_shard_name(m, s));
        }
        printf("\n");
        printf("Source Weight Bytes: %" PRIu64 "\n", src_bytes);
        printf("Est. GGUF Bytes    : %" PRIu64 " (outtype=%s%s%s)\n",
               est_bytes, tripi_hf_quant_type_name(out_type),
               recipe ? ", recipe=" : "",
               recipe ? (tripi_quant_recipe_name(recipe)[0] ? tripi_quant_recipe_name(recipe) : "custom") : "");
        printf("Resolved Tensors (%u):\n", nt);
        for (uint32_t i = 0; i < nt; i++) {
            const TriPiHfTensorEntry *e = tripi_hf_tensor_at(m, i);
            if (e->ndims == 2) {
                printf("  %-44s -> %-28s [%" PRIu64 ", %" PRIu64 "] %s -> %s%s\n",
                       e->hf_name, e->gguf_name, e->gguf_dims[0], e->gguf_dims[1],
                       tripi_hf_dtype_name(e->src_dtype), tripi_hf_quant_type_name(resolved_types[i]),
                       e->permute_rope_norm ? " (rope-norm)" : "");
            } else {
                printf("  %-44s -> %-28s [%" PRIu64 "] %s -> %s\n",
                       e->hf_name, e->gguf_name, e->gguf_dims[0],
                       tripi_hf_dtype_name(e->src_dtype), tripi_hf_quant_type_name(resolved_types[i]));
            }
        }
    }

    free(resolved_types);
    tripi_hf_close(m);
    tripi_quant_recipe_free(recipe);
    return 0;
}

static int cmd_hf_to_gguf(int argc, char **argv) {
    const char *hf_dir       = NULL;
    const char *out_gguf     = NULL;
    const char *recipe_path  = NULL;
    const char *imatrix_path = NULL;
    const char *model_name   = NULL;
    TriPiHfQuantType out_type = TRIPI_HF_QUANT_AUTO;
    uint64_t max_out_bytes   = 0;
    bool has_outtype = false;
    bool has_max_out = false;
    bool verbose     = false;

    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            print_usage(stdout);
            return 0;
        } else if (strcmp(a, "--outtype") == 0) {
            if (has_outtype || i + 1 >= argc) {
                fprintf(stderr, "error: invalid or duplicate --outtype\n");
                return 2;
            }
            if (tripi_hf_quant_type_parse(argv[++i], &out_type) != 0) {
                fprintf(stderr, "error: unsupported --outtype '%s'\n", argv[i]);
                return 2;
            }
            has_outtype = true;
        } else if (strcmp(a, "--recipe") == 0) {
            if (recipe_path || i + 1 >= argc) {
                fprintf(stderr, "error: invalid or duplicate --recipe\n");
                return 2;
            }
            recipe_path = argv[++i];
        } else if (strcmp(a, "--imatrix") == 0) {
            if (imatrix_path || i + 1 >= argc) {
                fprintf(stderr, "error: invalid or duplicate --imatrix\n");
                return 2;
            }
            imatrix_path = argv[++i];
        } else if (strcmp(a, "--name") == 0) {
            if (model_name || i + 1 >= argc) {
                fprintf(stderr, "error: invalid or duplicate --name\n");
                return 2;
            }
            model_name = argv[++i];
        } else if (strcmp(a, "--max-output-bytes") == 0) {
            if (has_max_out || i + 1 >= argc || parse_u64_strict(argv[i + 1], &max_out_bytes) != 0 ||
                max_out_bytes == 0) {
                fprintf(stderr, "error: invalid or duplicate --max-output-bytes (must be positive integer)\n");
                return 2;
            }
            i++;
            has_max_out = true;
        } else if (strcmp(a, "--verbose") == 0 || strcmp(a, "-v") == 0) {
            verbose = true;
        } else if (a[0] == '-') {
            fprintf(stderr, "error: unknown option for hf-to-gguf: '%s'\n", a);
            return 2;
        } else if (!hf_dir) {
            hf_dir = a;
        } else if (!out_gguf) {
            out_gguf = a;
        } else {
            fprintf(stderr, "error: unexpected positional argument '%s'\n", a);
            return 2;
        }
    }

    if (!hf_dir || !hf_dir[0] || !out_gguf || !out_gguf[0]) {
        fprintf(stderr, "error: hf-to-gguf requires <hf-dir> <out.gguf>\n");
        return 2;
    }

    char err[512] = {0};
    TriPiQuantRecipe *recipe = NULL;
    TriPiImatrix *imatrix = NULL;

    if (recipe_path) {
        recipe = tripi_quant_recipe_load(recipe_path, err, sizeof(err));
        if (!recipe) {
            fprintf(stderr, "error: %s\n", err[0] ? err : "failed to load recipe");
            return 1;
        }
    }
    if (imatrix_path) {
        imatrix = tripi_imatrix_load(imatrix_path, err, sizeof(err));
        if (!imatrix) {
            fprintf(stderr, "error: %s\n", err[0] ? err : "failed to load imatrix");
            tripi_quant_recipe_free(recipe);
            return 1;
        }
    }

    TriPiHfConvertOpts opts;
    tripi_hf_convert_opts_default(&opts);
    opts.out_type         = out_type;
    opts.recipe           = recipe;
    opts.imatrix          = imatrix;
    opts.model_name       = model_name;
    opts.max_output_bytes = max_out_bytes;
    opts.verbose          = verbose;

    TriPiHfConvertStats st;
    int rc = tripi_hf_convert_to_gguf(hf_dir, out_gguf, &opts, &st, err, sizeof(err));
    tripi_imatrix_free(imatrix);
    tripi_quant_recipe_free(recipe);

    if (rc != 0) {
        fprintf(stderr, "error: %s\n", err[0] ? err : "hf-to-gguf conversion failed");
        return 1;
    }

    printf("Converted HF -> GGUF v3: %s\n", out_gguf);
    printf("  tensors=%" PRIu64 " kvs=%" PRIu64 " in_bytes=%" PRIu64 " out_bytes=%" PRIu64
           " peak_work_bytes=%" PRIu64 "\n",
           st.n_tensors, st.n_kvs, st.input_bytes, st.output_bytes, st.peak_work_bytes);
    printf("  types: F32=%u F16=%u BF16=%u Q8_0=%u Q4_K=%u (imatrix_tensors=%u)\n",
           st.count_f32, st.count_f16, st.count_bf16, st.count_q8_0, st.count_q4_k,
           st.count_imatrix_used);
    return 0;
}

static int cmd_quantize(int argc, char **argv) {
    const char *in_gguf      = NULL;
    const char *out_gguf     = NULL;
    const char *pos_type_str = NULL;
    const char *recipe_path  = NULL;
    const char *imatrix_path = NULL;
    TriPiHfQuantType out_type = TRIPI_HF_QUANT_AUTO;
    uint64_t max_out_bytes   = 0;
    bool has_outtype = false;
    bool has_max_out = false;
    bool verbose     = false;

    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            print_usage(stdout);
            return 0;
        } else if (strcmp(a, "--outtype") == 0) {
            if (has_outtype || pos_type_str || i + 1 >= argc) {
                fprintf(stderr, "error: invalid or conflicting --outtype\n");
                return 2;
            }
            if (tripi_hf_quant_type_parse(argv[++i], &out_type) != 0 ||
                out_type == TRIPI_HF_QUANT_AUTO) {
                fprintf(stderr, "error: unsupported quantize --outtype '%s'\n", argv[i]);
                return 2;
            }
            has_outtype = true;
        } else if (strcmp(a, "--recipe") == 0) {
            if (recipe_path || i + 1 >= argc) {
                fprintf(stderr, "error: invalid or duplicate --recipe\n");
                return 2;
            }
            recipe_path = argv[++i];
        } else if (strcmp(a, "--imatrix") == 0) {
            if (imatrix_path || i + 1 >= argc) {
                fprintf(stderr, "error: invalid or duplicate --imatrix\n");
                return 2;
            }
            imatrix_path = argv[++i];
        } else if (strcmp(a, "--max-output-bytes") == 0) {
            if (has_max_out || i + 1 >= argc || parse_u64_strict(argv[i + 1], &max_out_bytes) != 0 ||
                max_out_bytes == 0) {
                fprintf(stderr, "error: invalid or duplicate --max-output-bytes (must be positive integer)\n");
                return 2;
            }
            i++;
            has_max_out = true;
        } else if (strcmp(a, "--verbose") == 0 || strcmp(a, "-v") == 0) {
            verbose = true;
        } else if (a[0] == '-') {
            fprintf(stderr, "error: unknown option for quantize: '%s'\n", a);
            return 2;
        } else if (!in_gguf) {
            in_gguf = a;
        } else if (!out_gguf) {
            out_gguf = a;
        } else if (!pos_type_str && !has_outtype) {
            pos_type_str = a;
            if (tripi_hf_quant_type_parse(pos_type_str, &out_type) != 0 ||
                out_type == TRIPI_HF_QUANT_AUTO) {
                fprintf(stderr, "error: unsupported quantize target type '%s'\n", pos_type_str);
                return 2;
            }
            has_outtype = true;
        } else {
            fprintf(stderr, "error: unexpected positional argument '%s'\n", a);
            return 2;
        }
    }

    if (!in_gguf || !in_gguf[0] || !out_gguf || !out_gguf[0]) {
        fprintf(stderr, "error: quantize requires <in.gguf> <out.gguf> [<type> | --outtype <type> | --recipe <json>]\n");
        return 2;
    }

    char err[512] = {0};
    TriPiQuantRecipe *recipe = NULL;
    TriPiImatrix *imatrix = NULL;

    if (recipe_path) {
        recipe = tripi_quant_recipe_load(recipe_path, err, sizeof(err));
        if (!recipe) {
            fprintf(stderr, "error: %s\n", err[0] ? err : "failed to load recipe");
            return 1;
        }
    }
    if (!has_outtype) {
        if (recipe && tripi_quant_recipe_has_default(recipe)) {
            out_type = tripi_quant_recipe_default(recipe);
        } else {
            fprintf(stderr, "error: quantize requires explicit target type (--outtype / positional <type>) or recipe with 'default'\n");
            tripi_quant_recipe_free(recipe);
            return 2;
        }
    }

    if (imatrix_path) {
        imatrix = tripi_imatrix_load(imatrix_path, err, sizeof(err));
        if (!imatrix) {
            fprintf(stderr, "error: %s\n", err[0] ? err : "failed to load imatrix");
            tripi_quant_recipe_free(recipe);
            return 1;
        }
    }

    TriPiHfConvertOpts opts;
    tripi_hf_convert_opts_default(&opts);
    opts.out_type         = out_type;
    opts.recipe           = recipe;
    opts.imatrix          = imatrix;
    opts.max_output_bytes = max_out_bytes;
    opts.verbose          = verbose;

    TriPiHfConvertStats st;
    int rc = tripi_gguf_quantize_file(in_gguf, out_gguf, &opts, &st, err, sizeof(err));
    tripi_imatrix_free(imatrix);
    tripi_quant_recipe_free(recipe);

    if (rc != 0) {
        fprintf(stderr, "error: %s\n", err[0] ? err : "GGUF quantization failed");
        return 1;
    }

    printf("Quantized GGUF -> GGUF v3: %s\n", out_gguf);
    printf("  tensors=%" PRIu64 " kvs=%" PRIu64 " in_bytes=%" PRIu64 " out_bytes=%" PRIu64
           " peak_work_bytes=%" PRIu64 "\n",
           st.n_tensors, st.n_kvs, st.input_bytes, st.output_bytes, st.peak_work_bytes);
    printf("  types: F32=%u F16=%u BF16=%u Q8_0=%u Q4_K=%u (imatrix_tensors=%u)\n",
           st.count_f32, st.count_f16, st.count_bf16, st.count_q8_0, st.count_q4_k,
           st.count_imatrix_used);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(stderr);
        return 2;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "--help") == 0 || strcmp(cmd, "-h") == 0) {
        print_usage(stdout);
        return 0;
    }
    if (strcmp(cmd, "inspect-hf") == 0) {
        return cmd_inspect_hf(argc - 2, argv + 2);
    }
    if (strcmp(cmd, "hf-to-gguf") == 0) {
        return cmd_hf_to_gguf(argc - 2, argv + 2);
    }
    if (strcmp(cmd, "quantize") == 0) {
        return cmd_quantize(argc - 2, argv + 2);
    }
    fprintf(stderr, "error: unknown command '%s' (expected inspect-hf, hf-to-gguf, quantize, or --help)\n", cmd);
    return 2;
}
