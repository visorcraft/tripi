/*
 * tripi_capture_mkkv_tool.c - Standalone R5 Live MKKV v2 Capture Helper (`tripi-capture-mkkv`).
 *
 * Wraps `tripi_gemma4_open()`, `tripi_gemma4_prefill()`, and `tripi_gemma4_capture_mkkv_v2()`
 * matching the exact `--capture-helper` CLI and JSON stdout contract expected by
 * `scripts/run_mkkv_vs_text_probe.sh`.
 *
 * Never fabricates synthetic pages; atomically writes the validated MKKV v2 blob
 * (temp + fsync + rename) and emits exact captured & rendered prefix token IDs on stdout.
 */
#define _GNU_SOURCE

#include "tripi_engine_c.h"
#include "tripi_gemma4.h"
#include "tripi_gguf.h"
#include "tripi_mkkv.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void print_usage(FILE *f) {
    fprintf(f,
        "Usage: tripi-capture-mkkv --model <model.gguf> [--npu-cache <tnpu_dir>]\n"
        "                          --scope-id <0..8> --quant-v2 <1..5|csv>\n"
        "                          --n-tokens <N> --prefix-text <text> --out <out.mkkv>\n"
        "Options:\n"
        "  --model PATH         Gemma-4 or Muse Glimmer GGUF path (required)\n"
        "  --npu-cache DIR      Gemma-4 TNPU bundle directory (required for Gemma-4)\n"
        "  --family NAME        gemma4 | muse (default: detect from GGUF architecture)\n"
        "  --scope-id ID        MKKV scope_id 0..7 for Gemma-4, 8 for Muse (required)\n"
        "  --quant-v2 SPEC      MKKV v2 quant id (1=bf16, 2=int8_g32, 3=int4_g32,\n"
        "                       4=k_int8_v_int4_g32_fwht, 5=k_int4_v_int4_g32_fwht) or per-layer CSV\n"
        "  --n-tokens N         Prefix token count to capture (0 or 'auto' = exact rendered length)\n"
        "  --prefix-text TEXT   Prefix text to tokenize/render and capture\n"
        "  --prefix-file PATH   Alternative UTF-8 file containing prefix text\n"
        "  --out PATH           Output MKKV v2 blob path (atomic temp+fsync+rename, required)\n"
        "  --spv-dir DIR        Vulkan SPIR-V shader directory (default: build)\n"
        "  --no-split           Disable 4-complex split TNPU mode\n"
        "  --raw-prefix         Tokenize raw prefix text without chat template\n"
        "  -h, --help           Show this help\n");
}

static bool parse_i32_strict(const char *s, int32_t *out) {
    if (!s || !s[0] || !out) return false;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < INT32_MIN || v > INT32_MAX) return false;
    *out = (int32_t)v;
    return true;
}

static int parse_quant_v2_spec(const char *spec, size_t n_layers, uint8_t *out_quants) {
    if (!spec || !spec[0] || n_layers == 0 || n_layers > TRIPI_MKKV_MAX_LAYERS || !out_quants) {
        return -1;
    }
    if (!strchr(spec, ',')) {
        int32_t q = 0;
        if (!parse_i32_strict(spec, &q) || q < 1 || q > 5) return -1;
        for (size_t i = 0; i < n_layers; i++) out_quants[i] = (uint8_t)q;
        return 0;
    }
    size_t idx = 0;
    const char *p = spec;
    while (*p && idx < n_layers) {
        char tok[16];
        size_t tlen = 0;
        while (*p && *p != ',' && tlen + 1u < sizeof(tok)) tok[tlen++] = *p++;
        tok[tlen] = '\0';
        int32_t q = 0;
        if (!parse_i32_strict(tok, &q) || q < 1 || q > 5) return -1;
        out_quants[idx++] = (uint8_t)q;
        if (*p == ',') p++;
    }
    if (*p != '\0' || idx != n_layers) return -1;
    return 0;
}

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || (unsigned long)sz > (16UL * 1024UL * 1024UL)) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = '\0';
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

static int write_blob_atomic(const char *out_path, const uint8_t *blob, size_t len,
                             char *err, size_t err_cap) {
    char tmp_path[PATH_MAX];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", out_path, (long)getpid());
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) {
        snprintf(err, err_cap, "output path too long");
        return -1;
    }
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        snprintf(err, err_cap, "open('%s') failed: %s", tmp_path, strerror(errno));
        return -1;
    }
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, blob + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            int saved = errno;
            close(fd);
            unlink(tmp_path);
            snprintf(err, err_cap, "write('%s') failed: %s", tmp_path, strerror(saved));
            return -1;
        }
        off += (size_t)w;
    }
    if (fsync(fd) != 0 || close(fd) != 0) {
        int saved = errno;
        unlink(tmp_path);
        snprintf(err, err_cap, "fsync/close('%s') failed: %s", tmp_path, strerror(saved));
        return -1;
    }
    if (rename(tmp_path, out_path) != 0) {
        int saved = errno;
        unlink(tmp_path);
        snprintf(err, err_cap, "rename('%s' -> '%s') failed: %s", tmp_path, out_path, strerror(saved));
        return -1;
    }
    return 0;
}

static void print_json_escaped(const char *s) {
    putchar('"');
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { putchar('\\'); putchar((char)c); }
        else if (c == '\n') fputs("\\n", stdout);
        else if (c < 0x20u) printf("\\u%04x", (unsigned)c);
        else putchar((char)c);
    }
    putchar('"');
}

static void print_i32_json_array(const int32_t *arr, int32_t n) {
    putchar('[');
    for (int32_t i = 0; i < n; i++) {
        if (i > 0) putchar(',');
        printf("%d", arr[i]);
    }
    putchar(']');
}

/*
 * Build rendered chat prefix text (or raw text) and tokenize. When target_tokens == 0,
 * returns the exact rendered token count without truncation or padding; otherwise grows
 * with context lines until at least target_tokens tokens are produced.
 */
static int build_capture_tokens(const TriPiTokenizer *tok,
                                const char *base_text,
                                int32_t target_tokens,
                                bool raw_prefix,
                                const char *tmpl_arch,
                                const char *tmpl_name,
                                int32_t **out_rendered_ids,
                                int32_t *out_rendered_n) {
    *out_rendered_ids = NULL;
    *out_rendered_n = 0;
    if (!tok || !base_text || target_tokens < 0) return -1;

    const char *seed = base_text[0] ? base_text : "Reference context record.";
    size_t seed_len = strlen(seed);
    size_t cap = seed_len * 2u + 256u;
    char *acc = (char *)malloc(cap);
    if (!acc) return -1;
    memcpy(acc, seed, seed_len + 1u);
    size_t acc_len = seed_len;

    const char *pad_chunk = "\nReference context record.";
    size_t pad_len = strlen(pad_chunk);

    for (int attempt = 0; attempt < 256; attempt++) {
        char *rendered = NULL;
        size_t ren_len = 0;
        if (raw_prefix) {
            rendered = acc;
            ren_len = acc_len;
        } else {
            TriPiChatMessage msg;
            msg.role = "user";
            msg.content = acc;
            rendered = tripi_chat_render(tmpl_arch ? tmpl_arch : "gemma4",
                                         tmpl_name ? tmpl_name : "gemma4",
                                         &msg, 1, false, &ren_len);
            if (!rendered) { free(acc); return -1; }
        }

        int32_t *ids = NULL;
        int32_t n_ids = tripi_tok_encode(tok, rendered, ren_len, -1, true, &ids);
        if (!raw_prefix) free(rendered);
        if (n_ids < 0 || !ids) {
            free(ids);
            free(acc);
            return -1;
        }
        if ((target_tokens == 0 && n_ids > 0) || (target_tokens > 0 && n_ids >= target_tokens)) {
            free(acc);
            *out_rendered_ids = ids;
            *out_rendered_n = n_ids;
            return 0;
        }
        free(ids);

        /* Grow accumulated text cleanly with real context lines until >= target_tokens */
        size_t need = acc_len + pad_len + 1u;
        if (need > cap) {
            size_t ncap = cap * 2u;
            if (ncap < need) ncap = need + 256u;
            if (ncap > (4u * 1024u * 1024u)) { free(acc); return -1; }
            char *nacc = (char *)realloc(acc, ncap);
            if (!nacc) { free(acc); return -1; }
            acc = nacc;
            cap = ncap;
        }
        memcpy(acc + acc_len, pad_chunk, pad_len + 1u);
        acc_len += pad_len;
    }

    free(acc);
    return -1;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *npu_cache = NULL;
    const char *quant_spec = NULL;
    const char *prefix_text = NULL;
    const char *prefix_file = NULL;
    const char *out_path = NULL;
    const char *spv_dir = "build";
    const char *family_opt = NULL;
    int32_t scope_id = -1;
    int32_t n_tokens = -1;
    bool allow_split = true;
    bool raw_prefix = false;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage(stdout);
            return 0;
        } else if (strcmp(a, "--no-split") == 0) {
            allow_split = false;
        } else if (strcmp(a, "--raw-prefix") == 0) {
            raw_prefix = true;
        } else if (i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(a, "--model") == 0) model_path = v;
            else if (strcmp(a, "--npu-cache") == 0) npu_cache = v;
            else if (strcmp(a, "--scope-id") == 0) {
                if (!parse_i32_strict(v, &scope_id)) {
                    fprintf(stderr, "tripi-capture-mkkv: invalid --scope-id '%s'\n", v);
                    return 2;
                }
            } else if (strcmp(a, "--quant-v2") == 0) quant_spec = v;
            else if (strcmp(a, "--n-tokens") == 0) {
                if (strcmp(v, "auto") == 0) {
                    n_tokens = 0;
                } else if (!parse_i32_strict(v, &n_tokens) || n_tokens < 0) {
                    fprintf(stderr, "tripi-capture-mkkv: invalid --n-tokens '%s'\n", v);
                    return 2;
                }
            } else if (strcmp(a, "--prefix-text") == 0) prefix_text = v;
            else if (strcmp(a, "--prefix-file") == 0) prefix_file = v;
            else if (strcmp(a, "--out") == 0) out_path = v;
            else if (strcmp(a, "--spv-dir") == 0) spv_dir = v;
            else if (strcmp(a, "--family") == 0) family_opt = v;
            else {
                fprintf(stderr, "tripi-capture-mkkv: unknown option '%s'\n", a);
                print_usage(stderr);
                return 2;
            }
        } else {
            fprintf(stderr, "tripi-capture-mkkv: incomplete or unknown option '%s'\n", a);
            print_usage(stderr);
            return 2;
        }
    }

    if (!model_path || !quant_spec || !out_path ||
        scope_id < 0 || scope_id > 255 || n_tokens < 0 ||
        (!prefix_text && !prefix_file)) {
        fprintf(stderr, "tripi-capture-mkkv: missing required arguments\n");
        print_usage(stderr);
        return 2;
    }

    char *owned_prefix = NULL;
    if (prefix_file) {
        size_t flen = 0;
        owned_prefix = read_entire_file(prefix_file, &flen);
        if (!owned_prefix) {
            fprintf(stderr, "tripi-capture-mkkv: failed reading --prefix-file '%s'\n", prefix_file);
            return 1;
        }
        prefix_text = owned_prefix;
    }

    TriPiGguf *gguf = NULL;
    TriPiTokenizer *tok = NULL;
    TriPiGemma4Runner *runner = NULL;
    TriPiEngine *engine = NULL;
    int32_t *rendered_ids = NULL;
    int32_t rendered_n = 0;
    uint8_t *blob = NULL;
    size_t blob_len = 0;
    char err[512] = {0};
    int exit_rc = 1;
    uint8_t layer_quants[TRIPI_MKKV_MAX_LAYERS];
    size_t n_layers = 0;
    memset(layer_quants, 0, sizeof(layer_quants));

    gguf = tripi_gguf_open(model_path);
    if (!gguf) {
        fprintf(stderr, "tripi-capture-mkkv: failed opening GGUF '%s'\n", model_path);
        goto cleanup;
    }
    const char *arch = tripi_gguf_get_str(gguf, "general.architecture", "");
    bool is_muse = (family_opt && strcmp(family_opt, "muse") == 0) ||
                   (!family_opt && (strcmp(arch, "muse-glimmer") == 0 || strcmp(arch, "muse_glimmer") == 0));
    if (family_opt && strcmp(family_opt, "muse") != 0 && strcmp(family_opt, "gemma4") != 0) {
        fprintf(stderr, "tripi-capture-mkkv: invalid --family '%s' (expected gemma4|muse)\n", family_opt);
        goto cleanup;
    }

    tok = tripi_tok_from_gguf(gguf);
    if (!tok) {
        fprintf(stderr, "tripi-capture-mkkv: failed initializing tokenizer from '%s'\n", model_path);
        goto cleanup;
    }

    double t0 = 0.0, t1 = 0.0, t2 = 0.0;
    if (is_muse) {
        if (scope_id != (int32_t)TRIPI_MKKV_SCOPE_GENERIC_GLOBAL) {
            fprintf(stderr, "tripi-capture-mkkv: Muse capture requires --scope-id 8\n");
            goto cleanup;
        }
        if (build_capture_tokens(tok, prefix_text, n_tokens, raw_prefix,
                                 "muse-glimmer", "muse-glimmer",
                                 &rendered_ids, &rendered_n) != 0 ||
            rendered_n <= 0 || (n_tokens > 0 && rendered_n < n_tokens)) {
            fprintf(stderr, "tripi-capture-mkkv: failed tokenizing prefix to %d tokens\n", n_tokens);
            goto cleanup;
        }
        if (n_tokens == 0) {
            n_tokens = rendered_n;
        }

        TriPiEngineConfig cfg;
        tripi_engine_config_default(&cfg);
        cfg.gguf_path = model_path;
        cfg.n_threads = 8;
        cfg.tmax = (n_tokens > 4096) ? n_tokens : 4096;
        cfg.kv_type = 0; /* FP16 KV */
        cfg.drafter_path = NULL;
        cfg.npu_cache_dir = NULL;
        cfg.gpu_head_frac = 0.0f;
        cfg.npu_policy = TRIPI_POLICY_OFF;
        cfg.gpu_head_policy = TRIPI_POLICY_OFF;
        cfg.load_mtp = 0;
        engine = tripi_engine_create(&cfg);
        if (!engine) {
            fprintf(stderr, "tripi-capture-mkkv: tripi_engine_create failed for Muse GGUF\n");
            goto cleanup;
        }
        TriPiEngineInfo info;
        tripi_engine_info(engine, &info);
        if (info.family != TRIPI_FAMILY_MOE) {
            fprintf(stderr, "tripi-capture-mkkv: loaded model is not TRIPI_FAMILY_MOE\n");
            goto cleanup;
        }
        TriPiV4Moe *moe = tripi_engine_v4_moe(engine);
        if (!moe) {
            fprintf(stderr, "tripi-capture-mkkv: Muse engine has no MoE handle\n");
            goto cleanup;
        }
        if (info.model_fp[0]) {
            (void)tripi_v4_moe_set_mkkv_model_fp(moe, info.model_fp);
        }
        n_layers = 0;
        const TriPiGgufKv *swa_pat = tripi_gguf_arch_kv(gguf, "attention.sliding_window_pattern");
        for (int32_t l = 0; l < info.nl; l++) {
            int is_swa;
            if (swa_pat && swa_pat->vtype == TRIPI_GGUF_TYPE_ARRAY &&
                (uint64_t)l < swa_pat->v.arr.count) {
                is_swa = (tripi_gguf_arr_i64(&swa_pat->v.arr, (uint64_t)l) != 0) ? 1 : 0;
            } else {
                is_swa = ((l % 4) != 3) ? 1 : 0;
            }
            if (!is_swa) n_layers++;
        }
        if (n_layers == 0 || n_layers > TRIPI_MKKV_MAX_LAYERS) {
            fprintf(stderr, "tripi-capture-mkkv: Muse model has no global layers\n");
            goto cleanup;
        }
        if (parse_quant_v2_spec(quant_spec, n_layers, layer_quants) != 0) {
            fprintf(stderr, "tripi-capture-mkkv: invalid --quant-v2 '%s' for %zu layers (expected 1..5)\n",
                    quant_spec, n_layers);
            goto cleanup;
        }

        tripi_engine_reset(engine);
        t0 = now_ms();
        if (tripi_engine_prefill_ex(engine, rendered_ids, n_tokens, 0, false, NULL, NULL) != 0) {
            fprintf(stderr, "tripi-capture-mkkv: Muse CPU prefill(%d) failed\n", n_tokens);
            goto cleanup;
        }
        t1 = now_ms();
        if (tripi_v4_moe_capture_mkkv_v2(moe, (uint8_t)scope_id, layer_quants, n_tokens,
                                         &blob, &blob_len, err, sizeof(err)) != 0) {
            fprintf(stderr, "tripi-capture-mkkv: tripi_v4_moe_capture_mkkv_v2 failed: %s\n", err);
            goto cleanup;
        }
        t2 = now_ms();
    } else {
        if (!npu_cache) {
            fprintf(stderr, "tripi-capture-mkkv: Gemma-4 capture requires --npu-cache\n");
            goto cleanup;
        }
        const uint16_t *scope_ids = NULL;
        if (tripi_mkkv_scope_layers((uint8_t)scope_id, &scope_ids, &n_layers) != 0 ||
            n_layers == 0 || n_layers > TRIPI_MKKV_MAX_LAYERS) {
            fprintf(stderr, "tripi-capture-mkkv: unsupported scope_id=%d\n", scope_id);
            goto cleanup;
        }
        if (parse_quant_v2_spec(quant_spec, n_layers, layer_quants) != 0) {
            fprintf(stderr, "tripi-capture-mkkv: invalid --quant-v2 '%s' for %zu layers (expected 1..5)\n",
                    quant_spec, n_layers);
            goto cleanup;
        }
        if (build_capture_tokens(tok, prefix_text, n_tokens, raw_prefix,
                                 "gemma4", "gemma4",
                                 &rendered_ids, &rendered_n) != 0 ||
            rendered_n <= 0 || (n_tokens > 0 && rendered_n < n_tokens)) {
            fprintf(stderr, "tripi-capture-mkkv: failed tokenizing prefix to %d tokens\n", n_tokens);
            goto cleanup;
        }
        if (n_tokens == 0) {
            n_tokens = rendered_n;
        }

        runner = tripi_gemma4_open(npu_cache, gguf, spv_dir, allow_split, err, sizeof(err));
        if (!runner) {
            fprintf(stderr, "tripi-capture-mkkv: tripi_gemma4_open failed: %s\n", err);
            goto cleanup;
        }

        tripi_gemma4_reset(runner);
        t0 = now_ms();
        if (tripi_gemma4_prefill(runner, rendered_ids, n_tokens, false, false, 0,
                                 NULL, NULL, NULL, NULL) != 0) {
            fprintf(stderr, "tripi-capture-mkkv: tripi_gemma4_prefill(%d) failed (err=%d quarantined=%d)\n",
                    n_tokens, tripi_gemma4_last_error(runner), tripi_gemma4_is_quarantined(runner));
            goto cleanup;
        }
        t1 = now_ms();

        if (tripi_gemma4_capture_mkkv_v2(runner, (uint8_t)scope_id, layer_quants, n_tokens,
                                         &blob, &blob_len, err, sizeof(err)) != 0) {
            fprintf(stderr, "tripi-capture-mkkv: tripi_gemma4_capture_mkkv_v2 failed: %s\n", err);
            goto cleanup;
        }
        t2 = now_ms();
    }

    /* Strict self-validation of captured wire blob before atomic disk write */
    TriPiMkkvParsed parsed;
    if (tripi_mkkv_parse(blob, blob_len, &parsed, err, sizeof(err)) != 0 ||
        tripi_mkkv_validate_numeric(&parsed, err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-capture-mkkv: captured blob failed validation: %s\n", err);
        goto cleanup;
    }
    if (is_muse) n_layers = parsed.n_layers;

    if (write_blob_atomic(out_path, blob, blob_len, err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-capture-mkkv: %s\n", err);
        goto cleanup;
    }

    printf("{\n"
           "  \"status\": \"ok\",\n"
           "  \"scope_id\": %d,\n"
           "  \"scope_name\": \"%s\",\n"
           "  \"quant_v2\": %u,\n"
           "  \"n_tokens\": %d,\n"
           "  \"n_layers\": %zu,\n"
           "  \"blob_bytes\": %zu,\n"
           "  \"prefill_ms\": %.3f,\n"
           "  \"encode_ms\": %.3f,\n"
           "  \"capture_ms\": %.3f,\n"
           "  \"out_path\": ",
           scope_id,
           tripi_mkkv_scope_name((uint8_t)scope_id),
           (unsigned)layer_quants[0],
           n_tokens,
           n_layers,
           blob_len,
           t1 - t0,
           t2 - t1,
           t2 - t0);
    print_json_escaped(out_path);
    printf(",\n  \"prefix_tokens\": ");
    print_i32_json_array(rendered_ids, n_tokens);
    printf(",\n  \"rendered_prefix_tokens\": ");
    print_i32_json_array(rendered_ids, rendered_n);
    printf("\n}\n");
    exit_rc = 0;

cleanup:
    free(blob);
    tripi_gemma4_close(runner);
    if (engine) tripi_engine_destroy(engine);
    free(rendered_ids);
    tripi_tok_free(tok);
    tripi_gguf_close(gguf);
    free(owned_prefix);
    return exit_rc;
}
