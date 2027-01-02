/*
 * tripi_cli.c - Standalone Pure-C Inference CLI for TriPi (Zero Python!).
 *
 * Supports:
 *   - Instant GGUF inspection (--inspect) and tokenizer testing (--tokenize)
 *   - Full Pure-C inference across Dense GQA, MoE, ShortConv, GDN, Qwen4, gpt-oss
 *   - Native C speculative decoding (Qwen4 Hybrid PLD+MTP, MoE MTP, PLD, Eagle3)
 *   - Bounded Q8_0 KV cache, Mali-G720 GPU LM head, and NVMe expert streaming
 *   - Optional direct C Zhouyi V3 NPU runner (--npu-cache, Phase 2)
 *   - Clean JSON benchmark output (--bench, --ids-json)
 */
#define _GNU_SOURCE

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tripi_anima.h"
#include "tripi_audio.h"
#include "tripi_ideogram4.h"
#include "tripi_kokoro.h"
#include "tripi_detect.h"
#include "tripi_engine_c.h"
#include "tripi_gen_compat.h"
#include "tripi_lora.h"
#include "tripi_v4.h"
#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_kv_profile.h"
#include "tripi_mm.h"
#include "tripi_png.h"
#include "tripi_prompt.h"
#include "tripi_recall_plan.h"
#include "tripi_req_opts.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "tripi_version.h"
#include "tripi_video_gen.h"
#include "tripi_wan21.h"
#include "tripi_whisper.h"

static volatile sig_atomic_t g_interrupted = 0;

static void handle_sigint(int sig) {
    (void)sig;
    g_interrupted = 1;
}

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static int write_file_all(const char *path, const void *buf, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    bool write_ok = (len == 0u || fwrite(buf, 1u, len, fp) == len);
    int saved_err = write_ok ? 0 : errno;
    if (fclose(fp) != 0) {
        if (write_ok) saved_err = errno;
        write_ok = false;
    }
    if (!write_ok) {
        errno = saved_err ? saved_err : EIO;
        return -1;
    }
    return 0;
}

typedef struct {
    bool   quiet;
    FILE  *stream;
} CliStreamCtx;

typedef struct {
    int32_t token_id;
    char   *bytes;
    size_t  len;
    float   logprob;
} CliLogprobAltRec;

typedef struct {
    int32_t           token_id;
    char             *bytes;
    size_t            len;
    float             logprob;
    float             draw_prob;
    CliLogprobAltRec *alts;
    int32_t           n_alts;
} CliLogprobRec;

typedef struct {
    CliLogprobRec *items;
    size_t         count;
    size_t         cap;
    bool           oom;
} CliLogprobCollector;

static void cli_lp_collector_free(CliLogprobCollector *c) {
    if (!c) return;
    for (size_t i = 0; i < c->count; i++) {
        free(c->items[i].bytes);
        for (int32_t k = 0; k < c->items[i].n_alts; k++) {
            free(c->items[i].alts[k].bytes);
        }
        free(c->items[i].alts);
    }
    free(c->items);
    memset(c, 0, sizeof(*c));
}

static char *cli_dup_bytes(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1u);
    if (!p) return NULL;
    if (n > 0u && s) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static int cli_logprob_sink(const TriPiTokenLogprob *entry, void *user) {
    if (g_interrupted) return 1;
    CliLogprobCollector *c = (CliLogprobCollector *)user;
    if (!c || !entry || c->oom) return 0;
    if (c->count >= c->cap) {
        size_t ncap = (c->cap > 0u) ? (c->cap * 2u) : 64u;
        CliLogprobRec *nb = (CliLogprobRec *)realloc(c->items, ncap * sizeof(CliLogprobRec));
        if (!nb) { c->oom = true; return 1; }
        c->items = nb;
        c->cap   = ncap;
    }
    CliLogprobRec *rec = &c->items[c->count];
    memset(rec, 0, sizeof(*rec));
    rec->token_id  = entry->token_id;
    rec->bytes     = cli_dup_bytes(entry->utf8_bytes, entry->utf8_len);
    if (!rec->bytes) { c->oom = true; return 1; }
    rec->len       = entry->utf8_len;
    rec->logprob   = entry->logprob;
    rec->draw_prob = entry->draw_prob;
    if (entry->n_top_alternatives > 0 && entry->top_alternatives) {
        rec->alts = (CliLogprobAltRec *)calloc((size_t)entry->n_top_alternatives,
                                               sizeof(CliLogprobAltRec));
        if (!rec->alts) {
            free(rec->bytes);
            rec->bytes = NULL;
            c->oom = true;
            return 1;
        }
        rec->n_alts = entry->n_top_alternatives;
        for (int32_t k = 0; k < entry->n_top_alternatives; k++) {
            rec->alts[k].token_id = entry->top_alternatives[k].token_id;
            rec->alts[k].logprob  = entry->top_alternatives[k].logprob;
            rec->alts[k].len      = entry->top_alternatives[k].utf8_len;
            rec->alts[k].bytes    = cli_dup_bytes(entry->top_alternatives[k].utf8_bytes,
                                                  entry->top_alternatives[k].utf8_len);
            if (!rec->alts[k].bytes) {
                for (int32_t j = 0; j < k; j++) free(rec->alts[j].bytes);
                free(rec->alts);
                free(rec->bytes);
                memset(rec, 0, sizeof(*rec));
                c->oom = true;
                return 1;
            }
        }
    }
    c->count++;
    return 0;
}

static bool cli_parse_float_strict(const char *s, float *out) {
    if (!s || !s[0] || !out) return false;
    errno = 0;
    char *end = NULL;
    float v = strtof(s, &end);
    if (end == s || *end != '\0' || errno == ERANGE || !isfinite(v)) return false;
    *out = v;
    return true;
}

static bool cli_parse_i32_strict(const char *s, int32_t *out) {
    if (!s || !s[0] || !out) return false;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE || v < INT32_MIN || v > INT32_MAX) return false;
    *out = (int32_t)v;
    return true;
}

static bool cli_parse_logit_bias_arg(const char *arg, int32_t *out_id, float *out_bias) {
    if (!arg || !out_id || !out_bias) return false;
    const char *colon = strchr(arg, ':');
    if (!colon || colon == arg || colon[1] == '\0' || strchr(colon + 1, ':') != NULL) return false;
    char id_buf[32];
    size_t id_len = (size_t)(colon - arg);
    if (id_len >= sizeof(id_buf)) return false;
    memcpy(id_buf, arg, id_len);
    id_buf[id_len] = '\0';
    int32_t tid = -1;
    float bias = 0.0f;
    if (!cli_parse_i32_strict(id_buf, &tid) || tid < 0) return false;
    if (!cli_parse_float_strict(colon + 1, &bias) || bias < -100.0f || bias > 100.0f) return false;
    *out_id   = tid;
    *out_bias = bias;
    return true;
}

static void cli_jb_f32_or_null(TriPiJsonBuf *jb, float v) {
    if (isfinite(v)) tripi_jb_printf(jb, "%.6f", (double)v);
    else             tripi_jb_puts(jb, "null");
}

static int cli_token_cb(int32_t token_id, const char *piece, size_t len, void *user) {
    (void)token_id;
    if (g_interrupted) return 1;
    CliStreamCtx *ctx = (CliStreamCtx *)user;
    if (!ctx->quiet && len > 0) {
        fwrite(piece, 1, len, ctx->stream);
        fflush(ctx->stream);
    }
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s -m <model.gguf> [options]\n"
        "\n"
        "Model & Runtime Options:\n"
        "  -m, --model <path>         Path to GGUF file (or shard 1 of split GGUF)\n"
        "  --eagle3 <path>            Optional Eagle3 draft GGUF (for gpt-oss)\n"
        "  --mtp-gguf <path>          Optional standalone MTP draft GGUF\n"
        "  --drafter <path>           Optional DSpark/DFlash/DFlash2 drafter dir or GGUF\n"
        "  --drafter-k <n>            External drafter block draft length (0 = auto)\n"
        "  --drafter-vocab <n>        External drafter hot vocab size (0 = auto)\n"
        "  --solospec <dir>           Optional SoloSpec LoRA adapter directory\n"
        "  --lora <path[:scale]>      Optional runtime LoRA (.safetensors, .gguf, or dir; repeatable)\n"
        "  --lora-scale <f>           Scale multiplier for previous (or default) --lora (default: 1.0)\n"
        "  --detect-heads <path|dir>  EcoSlop-9B detector heads (.safetensors or dir; enables detection mode)\n"
        "  --detect-meta <path>       Optional EcoSlop-9B meta.json calibration override\n"
        "  --draft-heads <path>       Optional ZAYA1.5 draft-heads.safetensors path\n"
        "  --flung-steps <n>          FLUNG-8B denoiser steps (0 = model default 64)\n"
        "  --flung-stable-stop <n>    FLUNG-8B early-stop streak (0 = off, default: 4)\n"
        "  --pixel-quant <auto|bf16|q8> PixelLM-10M weight mode (default: auto/q8)\n"
        "  --pixel-strict             PixelLM-10M strict PyTorch BF16 parity mode\n"
        "  --zaya-sf / --no-zaya-sf   Enable/disable ZAYA1.5 single_forward diffusion decode\n"
        "  --mmproj <path>            Optional multimodal mmproj GGUF (vision/video)\n"
        "  --no-vision-cache          Disable in-RAM visual embedding cache (cold ViT per call)\n"
        "  --image <path>             Optional still image path (PNG/JPG/BMP/PPM)\n"
        "  --video <path>             Optional video path (H264/HEVC/IVF/MP4 via Linlon VPU)\n"
        "  --max-frames <n>           Max video frames to sample (default: 4)\n"
        "  --vpu / --no-vpu           Enable/disable Linlon VPU hardware decode\n"
        "  --vision-size <n>          Aligned vision target size (default: projector native)\n"
        "  --tstream <path>           Optional .tstream NVMe expert pack\n"
        "  --npu-cache <dir>          Optional Zhouyi V3 NPU pack dir\n"
        "  --spv-dir <dir>            SPIR-V shader dir for Mali-G720 GPU head (default: auto via $ORIGIN)\n"
        "  --threads <n>              Worker threads (default: 0 = planner auto)\n"
        "  --prefill-threads <n>      Active worker threads during prefill (default: TRIPI_PREFILL_THREADS or --threads; clamped to spawned)\n"
        "  --decode-threads <n>       Active worker threads during decode (default: TRIPI_DECODE_THREADS or --threads; clamped to spawned)\n"
        "  --tmax <n>                 Max sequence length (default: 4096)\n"
        "  --kv-type <f16|q8_0>       KV cache dtype (default: planner auto)\n"
        "  --kv-profile <codec|list>  Validate/select KV precision profile (f16|q8_0|k8v4_had|had4|had3|list)\n"
        "  --kv-profile-json          Print validated KV profile sizing & layout identity JSON and exit\n"
        "  --kv-window <n>            Bounded KV ring window (0 = unbounded)\n"
        "  --kv-sinks <n>             Attention sink tokens for bounded KV (default: 64)\n"
        "  --long-context-policy <exact|bounded>  Explicit long-context KV policy\n"
        "  --gpu-head-frac <f>        Mali-G720 Valhall LM head fraction (0.0 = CPU)\n"
        "  --split-e <n>              NPU expert split count (0 = auto)\n"
        "  --cpu-only                 Disable NPU and GPU accelerators\n"
        "  --no-npu                   Disable Zhouyi V3 NPU\n"
        "  --no-gpu                   Disable Mali-G720 GPU LM head\n"
        "  --no-spec                  Disable all speculative decoding, including automatic MTP\n"
        "  --npu-force                Force NPU policy ON\n"
        "  --eager-npu                Initialize NPU eagerly at startup (default: lazy)\n"
        "  --log-plan                 Print resolved planner summary to stderr\n"
        "  --placement-autotune       Run W2 runtime placement probe and save the cache\n"
        "  --stream                   Enable Tiered NVMe expert streaming\n"
        "  --cache-gib <f>            NVMe Tier-B cache budget in GiB (default: 16.0)\n"
        "  --io-backend <0..3>        0=io_uring_direct, 1=pread_direct, 2=pread_buf, 3=mmap\n"
        "  --prefetch-mode <0|1|2|4>  NVMe prefetch mode (default: 0)\n"
        "  --ple-cache-mb <n>         PLE row cache size in MiB (default: 0)\n"
        "  --recall-dir <dir>         Optional Cortex-A520 MongrelDB recall directory\n"
        "  --index-dir <path>         Incrementally index directory into recall store before querying\n"
        "  --recall-top-k <n>         Recall top-K hits (default: 4)\n"
        "  --recall-min-score <f>     Minimum relevance score for recall injection (default: 0.0)\n"
        "  --recall-corpus-stats      Opt-in programmatic lexical term counter (tripi_stats_top_terms; default: off; distinct from LLM-only aggregation)\n"
        "  --recall-bm25              Opt-in MongrelDB 0.71.0 in-engine BM25 fusion alongside sparse/HNSW recall (default: off)\n"
        "\n"
        "Prompt & Generation Options:\n"
        "  -p, --prompt <text>        Prompt text\n"
        "  --prompt-file <path>       Read prompt text from file\n"
        "  --chat                     Wrap prompt using model chat template\n"
        "  --system <text>            Optional system message (with --chat)\n"
        "  --template <name>          Override chat template (jinja, chatml, qwen35, qwen4, gemma4, gemma, llama3, ernie4_5, lfm3, flung, zaya1, harmony, muse-glimmer, pixellm, plain)\n"
        "  --jinja                    [deprecated] Preserve built-in template with deprecation notice (use --template jinja)\n"
        "  --tool-parser <mode>       Output tool parser (auto, qwen35_xml, qwen4_json, qwen4_xml, chatml_json, glimmer_atem, none)\n"
        "  --thinking                 Enable thinking mode in chat template\n"
        "  --add-bos <auto|0|1>       BOS insertion override (default: auto)\n"
        "  -n, --n-new <n>            Max tokens to generate (default: 128)\n"
        "  --temp <f>                 Sampling temperature (0.0 = greedy, default: 0.0)\n"
        "  --top-k <n>                Top-K sampling (default: 40)\n"
        "  --top-p <f>                Top-P nucleus sampling (default: 0.95)\n"
        "  --min-p <f>                Min-P relative probability threshold in [0.0, 1.0] (default: 0.0 = off)\n"
        "  --typical-p <f>            Locally typical sampling in (0.0, 1.0] (default: 1.0 = off)\n"
        "  --repeat-penalty <f>       Repetition penalty (default: 1.0)\n"
        "  --presence-penalty <f>     Additive presence penalty in [-2.0, 2.0] (default: 0.0)\n"
        "  --frequency-penalty <f>    Additive frequency penalty in [-2.0, 2.0] (default: 0.0)\n"
        "  --penalty-window <n>       Recent token window for penalties (0 = default 64)\n"
        "  --dry-multiplier <f>       DRY n-gram repetition multiplier >= 0.0 (default: 0.0 = off)\n"
        "  --dry-base <f>             DRY exponential base (0 = default 1.75, or >= 1.0)\n"
        "  --dry-allowed-length <n>   DRY allowed repeat length (0 = default 2)\n"
        "  --xtc-threshold <f>        XTC probability threshold in (0.0, 0.5] (default: 0.1 when active)\n"
        "  --xtc-probability <f>      XTC activation probability in [0.0, 1.0] (default: 0.0 = off)\n"
        "  --mirostat <0|2>           Mirostat sampler mode (0 = off, 2 = Mirostat v2)\n"
        "  --mirostat-tau <f>         Mirostat v2 target surprise tau (enables Mirostat v2 if > 0)\n"
        "  --mirostat-eta <f>         Mirostat v2 learning rate eta (enables Mirostat v2 if > 0)\n"
        "  --logit-bias <id>:<val>    Additive logit bias in [-100, 100] (repeatable, up to 300 unique IDs)\n"
        "  --logprobs <n>             Enable exact log-probability reporting with n top alternatives (0..20)\n"
        "  --json-schema <path|json>  Strict JSON Schema constrained decoding (file path or inline JSON object)\n"
        "  --grammar <path|gbnf>      Strict GBNF grammar constrained decoding (file path or inline GBNF)\n"
        "  --regex <pattern>          Strict anchored regular expression constrained decoding\n"
        "  --spec-prefill-policy <m>  Speculative prefill policy: off | auto | adaptive (default: auto)\n"
        "  --seed <u64>               PRNG seed (default: 42)\n"
        "  --mtp                      Explicitly enable MTP (built-in MTP defaults to auto)\n"
        "  --mtp-k <n>                MTP draft length (default: 3)\n"
        "  --pld                      Enable Two-Level L1+L2 PLD speculative decoding (default: off)\n"
        "  --pld-k <n>                PLD max draft length (default: 6)\n"
        "  --eagle3-spec              Enable Eagle3 speculative decoding on gpt-oss\n"
        "  --eagle3-k <n>             Eagle3 draft length (default: 4)\n"
        "  --draft-vocab <n>          MTP/Eagle3 hot draft vocab slice (default: 65536, 0=full)\n"
        "\n"
        "Inspection & Benchmark Modes:\n"
        "  --inspect                  Print GGUF + tokenizer JSON summary and exit\n"
        "  --tokenize <text>          Encode text, print JSON ids/timing/decode, and exit\n"
        "  --tokenize-file <path>     Encode file contents, print JSON ids/timing, and exit\n"
        "  --bench                    Emit JSON benchmark telemetry to stdout\n"
        "  --ids-json                 Include prompt_ids and token_ids in --bench JSON\n"
        "  --quiet                    Suppress streaming token output\n"
        "\n"
        "Text-to-Image Options (Anima-Gem-2.9B & Ideogram 4, auto-detected via -m <dir|.safetensors>):\n"
        "  --image-backend <auto|anima|ideogram4> Select image generation backend (default: auto)\n"
        "  --image-out <path>         Output PNG path (default: anima_out.png / ideogram4_out.png)\n"
        "  --negative <text>          Negative prompt for classifier-free guidance\n"
        "  --width <n>                Output image width, divisible by 16 (default: 512)\n"
        "  --height <n>               Output image height, divisible by 16 (default: 512)\n"
        "  --steps <n>                Denoising steps (default: 28)\n"
        "  --cfg <f>                  Classifier-free guidance scale (default: 4.5)\n"
        "  --shift <f>                FlowMatch timestep shift (default: 3.0)\n"
        "  --sampler <euler|dpmpp2m>  Diffusion sampler (default: euler)\n"
        "  --anima-quant <q8|q4|bf16> DiT weight quantization (default: q8)\n"
        "  --teacache <f>             Opt-in TeaCache threshold (0.0 = off)\n"
        "  --dit <path>               Optional DiT .safetensors override\n"
        "  --vae-tiling               Enable overlapping spatial VAE tiling\n"
        "\n"
        "Audio & Video Options (Phase 5E: Whisper ASR, Kokoro-82M TTS, Wan 2.1 1.3B T2V):\n"
        "  --transcribe <wav>         Transcribe WAV file via Whisper ASR\n"
        "  --whisper-model <path>     Whisper HF model dir, .safetensors, or .gguf\n"
        "  --translate                Translate speech to English (with --transcribe)\n"
        "  --language <code>          Language hint ISO code, e.g. en (with --transcribe)\n"
        "  --timestamps               Emit segment timestamps (with --transcribe)\n"
        "  --speak <text>             Synthesize speech via Kokoro-82M TTS\n"
        "  --kokoro-model <dir>       Kokoro-82M model directory or .safetensors\n"
        "  --kokoro-voices-dir <dir>  Optional Kokoro voices/ directory override\n"
        "  --kokoro-lexicon <path>    Optional external Kokoro G2P lexicon override\n"
        "  --voice <name>             Kokoro voice ID or comma-blend (e.g. af_heart)\n"
        "  --speed <f>                Speech speed in [0.25, 4.0] (default: 1.0)\n"
        "  --audio-out <wav>          Output WAV path for --speak (default: tripi_speech.wav)\n"
        "  --phonemes                 Treat --speak text as raw Kokoro/Misaki IPA\n"
        "  --video-out <path>         Generate Wan 2.1 1.3B video (.avi, .mp4, or PNG dir)\n"
        "  --wan21-model <dir>        Wan 2.1 1.3B model directory\n"
        "  --video-frames <n>         Video frame count 1+4*k (default: 17)\n"
        "  --video-width <n>          Video width divisible by 16 (default: 480)\n"
        "  --video-height <n>         Video height divisible by 16 (default: 320)\n"
        "  --video-steps <n>          Video denoising steps (default: 20)\n"
        "  --allow-ffmpeg-mux         Opt-in H.264/MP4 ffmpeg muxing (default: off)\n",
        prog);
}

static int run_kv_profile_cli(const char *profile_arg, const TriPiEngineConfig *cfg) {
    if (!profile_arg || strcmp(profile_arg, "list") == 0) {
        size_t n_inv = 0u;
        const TriPiKvParamInventoryEntry *inv = tripi_kv_profile_param_inventory(&n_inv);
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 2048);
        tripi_jb_puts(&jb, "{\"codecs\":[\"f16\",\"q8_0\",\"k8v4_had\",\"had4\",\"had3\"],\"inventory\":[");
        for (size_t i = 0u; i < n_inv; i++) {
            if (i > 0u) tripi_jb_putc(&jb, ',');
            const char *sc = (inv[i].scope == TRIPI_KV_SCOPE_ALLOC_TIME) ? "alloc_time"
                           : (inv[i].scope == TRIPI_KV_SCOPE_PER_SLOT)   ? "per_slot"
                                                                         : "fixed_graph_locked";
            tripi_jb_puts(&jb, "{\"name\":");
            tripi_jb_cstr(&jb, inv[i].name);
            tripi_jb_puts(&jb, ",\"scope\":");
            tripi_jb_cstr(&jb, sc);
            tripi_jb_printf(&jb, ",\"affects_layout_digest\":%s,\"must_match_to_cobatch\":%s}",
                            inv[i].affects_layout_digest ? "true" : "false",
                            inv[i].must_match_to_cobatch ? "true" : "false");
        }
        tripi_jb_puts(&jb, "]}\n");
        fwrite(jb.buf, 1u, jb.len, stdout);
        tripi_jb_free(&jb);
        return 0;
    }

    TriPiKvCodec codec = TRIPI_KV_CODEC_Q8_0;
    if (tripi_kv_codec_parse(profile_arg, &codec) != TRIPI_KV_OK) {
        fprintf(stderr, "error: invalid --kv-profile '%s' (expected f16, q8_0, k8v4_had, had4, had3, or list)\n",
                profile_arg);
        return 2;
    }

    TriPiKvAllocConfig alloc;
    memset(&alloc, 0, sizeof(alloc));
    alloc.n_layers             = 32u;
    alloc.kv_heads             = 8u;
    alloc.head_dim             = 128u;
    alloc.supported_codec_mask = TRIPI_KV_CODEC_BIT_ALL;
    alloc.max_tmax             = (cfg && cfg->tmax > 0) ? (uint32_t)cfg->tmax : 4096u;
    snprintf(alloc.model_id, sizeof(alloc.model_id), "cli-generic");

    if (cfg && cfg->gguf_path && cfg->gguf_path[0]) {
        TriPiGguf *g = tripi_gguf_open(cfg->gguf_path);
        if (!g) {
            fprintf(stderr, "error: --kv-profile failed to open GGUF: %s\n", cfg->gguf_path);
            return 1;
        }
        snprintf(alloc.model_id, sizeof(alloc.model_id), "%s", tripi_gguf_arch(g));
        int64_t nl  = tripi_gguf_base_block_count(g, NULL);
        int64_t nh  = tripi_gguf_arch_i64(g, "attention.head_count", 8);
        int64_t nkv = tripi_gguf_arch_i64(g, "attention.head_count_kv", nh > 0 ? nh : 8);
        int64_t hd  = tripi_gguf_arch_i64(g, "attention.key_length", 0);
        if (hd <= 0) {
            int64_t emb = tripi_gguf_arch_i64(g, "embedding_length", 4096);
            hd = (nh > 0) ? (emb / nh) : 128;
        }
        int64_t ctx = tripi_gguf_arch_i64(g, "context_length", (int64_t)alloc.max_tmax);
        if (nl > 0)  alloc.n_layers = (uint32_t)nl;
        if (nkv > 0) alloc.kv_heads = (uint32_t)nkv;
        if (hd > 0)  alloc.head_dim = (uint32_t)hd;
        if (ctx > (int64_t)alloc.max_tmax) alloc.max_tmax = (uint32_t)ctx;
        tripi_gguf_close(g);
    }

    TriPiKvSlotProfile prof;
    memset(&prof, 0, sizeof(prof));
    snprintf(prof.name, sizeof(prof.name), "%s", tripi_kv_codec_name(codec));
    prof.codec          = codec;
    prof.tmax           = (cfg && cfg->tmax > 0) ? (uint32_t)cfg->tmax : 4096u;
    if (prof.tmax > alloc.max_tmax) alloc.max_tmax = prof.tmax;
    prof.swa_window     = (cfg && cfg->kv_window > 0) ? (uint32_t)cfg->kv_window : 0u;
    prof.sink_tokens    = (cfg && cfg->kv_window > 0 && cfg->kv_sinks > 0) ? (uint32_t)cfg->kv_sinks : 0u;
    prof.layout_version = TRIPI_KV_PROFILE_LAYOUT_VERSION;

    char err[256] = {0};
    int vrc = tripi_kv_profile_validate(&alloc, &prof, err, sizeof(err));
    if (vrc != TRIPI_KV_OK) {
        fprintf(stderr, "error: KV profile '%s' invalid (%s): %s\n",
                profile_arg, tripi_kv_profile_status_str((TriPiKvProfileStatus)vrc), err);
        return 2;
    }

    size_t slot_bytes = 0u;
    int src = tripi_kv_profile_slot_bytes(&alloc, &prof, &slot_bytes);
    if (src != TRIPI_KV_OK) {
        fprintf(stderr, "error: failed to size KV profile '%s' (%s)\n",
                profile_arg, tripi_kv_profile_status_str((TriPiKvProfileStatus)src));
        return 1;
    }

    TriPiKvCheckpointHeader ckpt;
    memset(&ckpt, 0, sizeof(ckpt));
    if (tripi_kv_profile_make_ckpt_header(&alloc, &prof, 0u, &ckpt) != TRIPI_KV_OK) {
        fprintf(stderr, "error: failed to compute KV layout identity\n");
        return 1;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_puts(&jb, "{\"model_id\":");
    tripi_jb_cstr(&jb, alloc.model_id);
    tripi_jb_puts(&jb, ",\"codec\":");
    tripi_jb_cstr(&jb, tripi_kv_codec_name(codec));
    tripi_jb_printf(&jb,
        ",\"n_layers\":%u,\"kv_heads\":%u,\"head_dim\":%u"
        ",\"tmax\":%u,\"swa_window\":%u,\"sink_tokens\":%u"
        ",\"slot_bytes\":%zu,\"layout_digest\":",
        alloc.n_layers, alloc.kv_heads, alloc.head_dim,
        prof.tmax, prof.swa_window, prof.sink_tokens, slot_bytes);
    tripi_jb_cstr(&jb, ckpt.layout_digest);
    tripi_jb_puts(&jb, "}\n");
    fwrite(jb.buf, 1u, jb.len, stdout);
    tripi_jb_free(&jb);
    return 0;
}

static int run_inspect(const char *model_path) {
    if (tripi_wan21_is_model_dir(model_path)) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        tripi_jb_puts(&jb, "{\"arch\":\"wan2.1-t2v-1.3b\",\"family\":\"wan21\",\"type\":\"text-to-video\",\"path\":");
        tripi_jb_cstr(&jb, model_path);
        tripi_jb_puts(&jb, ",\"dit_layers\":30,\"dit_dim\":1536,\"text_encoder\":\"umt5-xxl\",\"vae\":\"wan2.1-causal-3d\"}\n");
        fwrite(jb.buf, 1, jb.len, stdout);
        tripi_jb_free(&jb);
        return 0;
    }
    if (tripi_i4_is_model_dir(model_path)) {
        TriPiIdeogram4Config i4c;
        (void)tripi_i4_config_from_dir(model_path, &i4c);
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        tripi_jb_puts(&jb, "{\"arch\":\"ideogram4\",\"family\":\"ideogram4\",\"type\":\"text-to-image\",\"path\":");
        tripi_jb_cstr(&jb, model_path);
        tripi_jb_printf(&jb,
            ",\"dit_layers\":%d,\"dit_dim\":%d,\"num_heads\":%d,\"vae\":\"flux2-%dch-kl\"}\n",
            i4c.num_layers, i4c.emb_dim, i4c.num_heads, i4c.ae_channels);
        fwrite(jb.buf, 1, jb.len, stdout);
        tripi_jb_free(&jb);
        return 0;
    }
    if (tripi_anima_is_model_dir(model_path)) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        tripi_jb_puts(&jb, "{\"arch\":\"anima-cosmos-2.9b\",\"family\":\"anima\",\"type\":\"text-to-image\",\"path\":");
        tripi_jb_cstr(&jb, model_path);
        tripi_jb_puts(&jb, ",\"dit_layers\":40,\"dit_dim\":2048,\"text_encoder\":\"qwen3-0.6b+anima-llm-adapter\",\"vae\":\"wan2.1-16ch-t1\"}\n");
        fwrite(jb.buf, 1, jb.len, stdout);
        tripi_jb_free(&jb);
        return 0;
    }
    double t0 = mono_sec();
    TriPiGguf *g = tripi_gguf_open(model_path);
    if (!g) {
        fprintf(stderr, "error: failed to open GGUF: %s\n", model_path);
        return 1;
    }
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    double dt_ms = (mono_sec() - t0) * 1e3;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512);
    tripi_jb_puts(&jb, "{\"arch\":");
    tripi_jb_cstr(&jb, tripi_gguf_arch(g));
    tripi_jb_printf(&jb, ",\"shards\":%d,\"tensors\":%llu,\"open_ms\":%.3f",
                    tripi_gguf_num_shards(g),
                    (unsigned long long)tripi_gguf_num_tensors(g),
                    dt_ms);
    if (tok) {
        const char *mstr = (tripi_tok_mode(tok) == TRIPI_TOK_MODE_BPE) ? "bpe" :
                           (tripi_tok_mode(tok) == TRIPI_TOK_MODE_SPM_BPE) ? "spm_bpe" : "spm";
        tripi_jb_printf(&jb, ",\"vocab_size\":%d,\"tok_mode\":", tripi_tok_vocab_size(tok));
        tripi_jb_cstr(&jb, mstr);
        tripi_jb_printf(&jb, ",\"bos_id\":%d,\"eos_id\":%d,\"add_bos\":%s",
                        tripi_tok_bos_id(tok),
                        tripi_tok_eos_id(tok),
                        tripi_tok_add_bos_default(tok) ? "true" : "false");
        tripi_jb_puts(&jb, ",\"chat_template\":");
        tripi_jb_cstr(&jb, tripi_tok_default_template(tok));
    }
    int64_t lr_r = tripi_gguf_arch_i64(g, "loopres.num_loops", 0);
    if (lr_r >= 2) {
        int64_t lr_s = tripi_gguf_arch_i64(g, "loopres.loop_start", 0);
        int64_t lr_e = tripi_gguf_arch_i64(g, "loopres.loop_end", 0);
        int64_t nl_b = tripi_gguf_base_block_count(g, NULL);
        int64_t eff_nl = (lr_e > lr_s) ? (nl_b + (lr_r - 1) * (lr_e - lr_s)) : nl_b;
        tripi_jb_printf(&jb,
                        ",\"loopres_num_loops\":%lld,\"loopres_loop_start\":%lld,"
                        "\"loopres_loop_end\":%lld,\"loopres_effective_nl\":%lld,"
                        "\"loopres_heads\":%lld,\"loopres_query_rank\":%lld",
                        (long long)lr_r, (long long)lr_s, (long long)lr_e, (long long)eff_nl,
                        (long long)tripi_gguf_arch_i64(g, "loopres.num_heads", 1),
                        (long long)tripi_gguf_arch_i64(g, "loopres.query_rank", 0));
    }
    tripi_jb_puts(&jb, "}\n");
    fwrite(jb.buf, 1, jb.len, stdout);
    tripi_jb_free(&jb);
    if (tok) tripi_tok_free(tok);
    tripi_gguf_close(g);
    return 0;
}

static int run_tokenize(const char *model_path, const char *text, size_t text_len, int add_bos) {
    double t_open0 = mono_sec();
    TriPiGguf *g = tripi_gguf_open(model_path);
    if (!g) {
        fprintf(stderr, "error: failed to open GGUF: %s\n", model_path);
        return 1;
    }
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    double open_ms = (mono_sec() - t_open0) * 1e3;
    if (!tok) {
        fprintf(stderr, "error: failed to build tokenizer from GGUF\n");
        tripi_gguf_close(g);
        return 1;
    }

    int32_t *ids = NULL;
    double t0 = mono_sec();
    int32_t n = tripi_tok_encode(tok, text, text_len, add_bos, true, &ids);
    double enc_us = (mono_sec() - t0) * 1e6;
    if (n < 0) {
        fprintf(stderr, "error: encode failed\n");
        tripi_tok_free(tok);
        tripi_gguf_close(g);
        return 1;
    }
    size_t dec_len = 0;
    double td0 = mono_sec();
    char *decoded = tripi_tok_decode(tok, ids, n, false, &dec_len);
    double dec_us = (mono_sec() - td0) * 1e6;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024);
    tripi_jb_printf(&jb, "{\"open_ms\":%.3f,\"encode_us\":%.3f,\"decode_us\":%.3f,\"n\":%d,\"ids\":[",
                    open_ms, enc_us, dec_us, n);
    for (int32_t i = 0; i < n; i++) {
        tripi_jb_printf(&jb, "%s%d", (i > 0) ? "," : "", ids[i]);
    }
    tripi_jb_puts(&jb, "],\"decoded\":");
    tripi_jb_str(&jb, decoded ? decoded : "", dec_len);
    tripi_jb_puts(&jb, "}\n");
    fwrite(jb.buf, 1, jb.len, stdout);

    tripi_jb_free(&jb);
    free(decoded);
    free(ids);
    tripi_tok_free(tok);
    tripi_gguf_close(g);
    return 0;
}

int main(int argc, char **argv) {
    {
        uint32_t abi_got = tripi_v4_abi_version();
        if (abi_got != TRIPI_V4_ABI_VERSION) {
            fprintf(stderr, "tripi-cli: libtripi_v4 ABI mismatch: runtime=0x%08x expected=0x%08x\n",
                    abi_got, (uint32_t)TRIPI_V4_ABI_VERSION);
            return 1;
        }
    }
    signal(SIGINT, handle_sigint);
    signal(SIGTERM, handle_sigint);

    TriPiEngineConfig cfg;
    TriPiGenParams gp;
    TriPiReqOptions req_opts;
    tripi_engine_config_default(&cfg);
    tripi_gen_params_default(&gp);
    tripi_req_opts_init_default(&req_opts);
    gp.mtp_policy = TRIPI_POLICY_AUTO;

    const char *prompt        = NULL;
    const char *prompt_file   = NULL;
    const char *system_prompt = NULL;
    const char *tmpl_override = NULL;
    const char *tok_text      = NULL;
    const char *tok_file      = NULL;
    const char *mmproj_path   = NULL;
    bool        no_vision_cache = false;
    const char *image_path    = NULL;
    const char *video_path    = NULL;
    const char *image_out     = NULL;
    const char *image_backend = "auto";
    const char *detect_heads  = NULL;
    const char *detect_meta   = NULL;
    const char *recall_dir    = NULL;
    const char *index_dir     = NULL;
    const char *kv_profile    = NULL;
    bool        kv_profile_json = false;

    /* Phase 5E CLI flags (Whisper ASR, Kokoro-82M TTS, Wan 2.1 1.3B Video) */
    const char *transcribe_wav    = NULL;
    const char *whisper_model     = NULL;
    bool        asr_translate     = false;
    const char *asr_language      = NULL;
    bool        asr_timestamps    = false;

    const char *speak_text        = NULL;
    const char *kokoro_model      = NULL;
    const char *kokoro_voices_dir = NULL;
    const char *kokoro_lexicon    = NULL;
    const char *tts_voice         = NULL;
    float       tts_speed         = 1.0f;
    const char *audio_out         = "tripi_speech.wav";
    bool        tts_phonemes      = false;

    const char *video_out         = NULL;
    const char *wan21_model       = NULL;
    uint32_t    video_frames      = 17u;
    uint32_t    video_width       = 480u;
    uint32_t    video_height      = 320u;
    uint32_t    video_steps       = 20u;
    bool        allow_ffmpeg_mux  = false;
    int         recall_top_k  = 4;
    double      recall_min_sc = 0.0;
    bool        recall_corpus_stats = false;
    bool        recall_corpus_stats_cli_set = false;
    bool        recall_bm25 = false;
    bool        recall_bm25_cli_set = false;
    char        lora_path_bufs[TRIPI_MAX_LORAS][1024];
    TriPiAnimaGenConfig acfg;
    tripi_anima_config_default(&acfg);
    TriPiIdeogram4GenConfig i4cfg;
    tripi_i4_gen_config_preset(&i4cfg, TRIPI_I4_PRESET_DEFAULT_20);
    bool anima_seed_set       = false;
    int  max_frames     = 4;
    int  use_vpu        = -1;
    int  vis_size       = 0;
    bool use_chat       = false;
    bool enable_think   = false;
    bool legacy_jinja_flag = false;
    bool xtc_threshold_set = false;
    bool mirostat_mode_set = false;
    bool mirostat_tau_set  = false;
    bool mirostat_eta_set  = false;
    bool explicit_mtp_on   = false;
    bool explicit_pld_on   = false;
    bool explicit_drafter_on = false;
    bool explicit_eagle3_on  = false;
    TriPiSpecPrefillPolicyMode spec_prefill_policy = TRIPI_SPEC_PREFILL_POLICY_AUTO;
    bool do_inspect     = false;
    bool do_bench       = false;
    bool do_ids_json    = false;
    bool quiet          = false;
    int  add_bos        = -1;
    TriPiToolParserMode tool_parser = TRIPI_TOOL_PARSER_AUTO;
    bool tool_parser_explicit = false;
    int cli_prefill_threads = 0;
    int cli_decode_threads  = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) {
            cfg.gguf_path = argv[++i];
        } else if (strcmp(a, "--eagle3") == 0 && i + 1 < argc) {
            cfg.eagle3_path = argv[++i];
        } else if (strcmp(a, "--mtp-gguf") == 0 && i + 1 < argc) {
            cfg.mtp_gguf_path = argv[++i];
        } else if (strcmp(a, "--drafter") == 0 && i + 1 < argc) {
            cfg.drafter_path = argv[++i];
            gp.use_drafter = true;
            gp.drafter_policy = TRIPI_POLICY_ON;
            explicit_drafter_on = true;
        } else if (strcmp(a, "--drafter-k") == 0 && i + 1 < argc) {
            gp.drafter_k = atoi(argv[++i]);
        } else if (strcmp(a, "--drafter-vocab") == 0 && i + 1 < argc) {
            cfg.drafter_head_vocab = atoi(argv[++i]);
        } else if (strcmp(a, "--solospec") == 0 && i + 1 < argc) {
            cfg.solospec_dir = argv[++i];
        } else if (strcmp(a, "--lora") == 0 && i + 1 < argc) {
            if (cfg.n_loras >= TRIPI_MAX_LORAS) {
                fprintf(stderr, "error: at most %d --lora adapters may be stacked\n", TRIPI_MAX_LORAS);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            float lsc = cfg.lora_scale;
            bool has_sc = false;
            if (tripi_lora_parse_cli_arg(argv[++i], lora_path_bufs[cfg.n_loras],
                                         sizeof(lora_path_bufs[0]), &lsc, &has_sc) != 0) {
                fprintf(stderr, "error: invalid --lora argument\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            cfg.lora_paths[cfg.n_loras]  = lora_path_bufs[cfg.n_loras];
            cfg.lora_scales[cfg.n_loras] = has_sc ? lsc : cfg.lora_scale;
            cfg.n_loras++;
        } else if (strcmp(a, "--lora-scale") == 0 && i + 1 < argc) {
            float sc = strtof(argv[++i], NULL);
            if (cfg.n_loras > 0) cfg.lora_scales[cfg.n_loras - 1] = sc;
            else cfg.lora_scale = sc;
        } else if (strcmp(a, "--detect-heads") == 0 && i + 1 < argc) {
            detect_heads = argv[++i];
        } else if (strcmp(a, "--detect-meta") == 0 && i + 1 < argc) {
            detect_meta = argv[++i];
        } else if (strcmp(a, "--recall-dir") == 0 && i + 1 < argc) {
            recall_dir = argv[++i];
        } else if (strcmp(a, "--index-dir") == 0 && i + 1 < argc) {
            index_dir = argv[++i];
        } else if (strcmp(a, "--recall-top-k") == 0 && i + 1 < argc) {
            recall_top_k = atoi(argv[++i]);
        } else if (strcmp(a, "--recall-min-score") == 0 && i + 1 < argc) {
            recall_min_sc = strtod(argv[++i], NULL);
        } else if (strcmp(a, "--recall-corpus-stats") == 0) {
            recall_corpus_stats = true;
            recall_corpus_stats_cli_set = true;
        } else if (strcmp(a, "--no-recall-corpus-stats") == 0) {
            recall_corpus_stats = false;
            recall_corpus_stats_cli_set = true;
        } else if (strcmp(a, "--recall-bm25") == 0) {
            recall_bm25 = true;
            recall_bm25_cli_set = true;
        } else if (strcmp(a, "--no-recall-bm25") == 0) {
            recall_bm25 = false;
            recall_bm25_cli_set = true;
        } else if (strcmp(a, "--draft-heads") == 0 && i + 1 < argc) {
            cfg.draft_heads_path = argv[++i];
            gp.use_zaya_sf = true;
            gp.zaya_sf_policy = TRIPI_POLICY_ON;
        } else if (strcmp(a, "--flung-steps") == 0 && i + 1 < argc) {
            gp.flung_steps = atoi(argv[++i]);
        } else if (strcmp(a, "--flung-stable-stop") == 0 && i + 1 < argc) {
            gp.flung_stable_stop = atoi(argv[++i]);
        } else if (strcmp(a, "--pixel-quant") == 0 && i + 1 < argc) {
            const char *pq = argv[++i];
            if (strcmp(pq, "bf16") == 0) cfg.pixel_quant_mode = 1;
            else if (strcmp(pq, "q8") == 0 || strcmp(pq, "q8_0") == 0) cfg.pixel_quant_mode = 2;
            else cfg.pixel_quant_mode = 0;
        } else if (strcmp(a, "--pixel-strict") == 0) {
            cfg.pixel_strict_parity = 1;
            cfg.pixel_quant_mode = 1;
        } else if (strcmp(a, "--zaya-sf") == 0) {
            gp.use_zaya_sf = true;
            gp.zaya_sf_policy = TRIPI_POLICY_ON;
        } else if (strcmp(a, "--no-zaya-sf") == 0) {
            gp.use_zaya_sf = false;
            gp.zaya_sf_policy = TRIPI_POLICY_OFF;
        } else if (strcmp(a, "--mmproj") == 0 && i + 1 < argc) {
            mmproj_path = argv[++i];
        } else if (strcmp(a, "--no-vision-cache") == 0) {
            no_vision_cache = true;
        } else if (strcmp(a, "--image") == 0 && i + 1 < argc) {
            image_path = argv[++i];
            use_chat = true;
        } else if (strcmp(a, "--video") == 0 && i + 1 < argc) {
            video_path = argv[++i];
            use_chat = true;
        } else if (strcmp(a, "--max-frames") == 0 && i + 1 < argc) {
            max_frames = atoi(argv[++i]);
        } else if (strcmp(a, "--vpu") == 0) {
            use_vpu = 1;
        } else if (strcmp(a, "--no-vpu") == 0) {
            use_vpu = 0;
        } else if (strcmp(a, "--vision-size") == 0 && i + 1 < argc) {
            const char *vs = argv[++i];
            char *ep = NULL;
            errno = 0;
            long v = strtol(vs, &ep, 10);
            if (errno != 0 || !ep || ep == vs || *ep != '\0' || v < 0 || (v > 0 && (v < 16 || v > 16384))) {
                fprintf(stderr, "error: invalid --vision-size '%s' (expected 0 or 16..16384)\n", vs);
                return 2;
            }
            vis_size = (int)v;
        } else if (strcmp(a, "--tstream") == 0 && i + 1 < argc) {
            cfg.tstream_path = argv[++i];
            cfg.stream_experts = 1;
        } else if (strcmp(a, "--npu-cache") == 0 && i + 1 < argc) {
            cfg.npu_cache_dir = argv[++i];
        } else if (strcmp(a, "--spv-dir") == 0 && i + 1 < argc) {
            cfg.spv_dir = argv[++i];
        } else if (strcmp(a, "--threads") == 0 && i + 1 < argc) {
            cfg.n_threads = atoi(argv[++i]);
        } else if (strcmp(a, "--prefill-threads") == 0) {
            if (i + 1 >= argc ||
                tripi_config_parse_thread_count_strict(argv[++i], 1, TRIPI_PHASE_THREADS_MAX,
                                                       &cli_prefill_threads) != 0) {
                fprintf(stderr, "error: --prefill-threads requires an integer in [1, %d]\n",
                        TRIPI_PHASE_THREADS_MAX);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
        } else if (strcmp(a, "--decode-threads") == 0) {
            if (i + 1 >= argc ||
                tripi_config_parse_thread_count_strict(argv[++i], 1, TRIPI_PHASE_THREADS_MAX,
                                                       &cli_decode_threads) != 0) {
                fprintf(stderr, "error: --decode-threads requires an integer in [1, %d]\n",
                        TRIPI_PHASE_THREADS_MAX);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
        } else if (strcmp(a, "--tmax") == 0 && i + 1 < argc) {
            cfg.tmax = atoi(argv[++i]);
        } else if (strcmp(a, "--kv-type") == 0 && i + 1 < argc) {
            const char *kt = argv[++i];
            cfg.kv_type = (strcmp(kt, "q8_0") == 0 || strcmp(kt, "q8") == 0 || strcmp(kt, "1") == 0) ? 1 : 0;
        } else if (strcmp(a, "--kv-profile") == 0 && i + 1 < argc) {
            kv_profile = argv[++i];
        } else if (strcmp(a, "--kv-profile-json") == 0) {
            kv_profile_json = true;
        } else if (strcmp(a, "--kv-window") == 0 && i + 1 < argc) {
            cfg.kv_window = atoi(argv[++i]);
        } else if (strcmp(a, "--kv-sinks") == 0 && i + 1 < argc) {
            cfg.kv_sinks = atoi(argv[++i]);
        } else if (strcmp(a, "--gpu-head-frac") == 0 && i + 1 < argc) {
            cfg.gpu_head_frac = strtof(argv[++i], NULL);
            cfg.gpu_head_policy = (cfg.gpu_head_frac > 0.0f) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
        } else if (strcmp(a, "--split-e") == 0 && i + 1 < argc) {
            cfg.split_e = atoi(argv[++i]);
        } else if (strcmp(a, "--cpu-only") == 0) {
            cfg.npu_policy = TRIPI_POLICY_OFF;
            cfg.gpu_head_policy = TRIPI_POLICY_OFF;
            cfg.gpu_head_frac = 0.0f;
            cfg.npu_cache_dir = NULL;
        } else if (strcmp(a, "--no-npu") == 0) {
            cfg.npu_policy = TRIPI_POLICY_OFF;
            cfg.npu_cache_dir = NULL;
        } else if (strcmp(a, "--no-gpu") == 0) {
            cfg.gpu_head_policy = TRIPI_POLICY_OFF;
            cfg.gpu_head_frac = 0.0f;
        } else if (strcmp(a, "--no-spec") == 0) {
            gp.use_mtp = gp.use_pld = gp.use_eagle3 = gp.use_drafter = gp.use_zaya_sf = false;
            gp.mtp_policy = gp.pld_policy = gp.eagle3_policy = gp.drafter_policy = gp.zaya_sf_policy = TRIPI_POLICY_OFF;
            explicit_mtp_on = explicit_pld_on = explicit_drafter_on = explicit_eagle3_on = false;
            req_opts.spec_disable_all = TRIPI_OPT_TRI_ON;
        } else if (strcmp(a, "--npu-force") == 0) {
            cfg.npu_policy = TRIPI_POLICY_ON;
        } else if (strcmp(a, "--eager-npu") == 0) {
            cfg.eager_npu = 1;
        } else if (strcmp(a, "--lazy-npu") == 0) {
            cfg.eager_npu = 0;
        } else if (strcmp(a, "--long-context-policy") == 0 && i + 1 < argc) {
            const char *lcp = argv[++i];
            if (strcmp(lcp, "bounded") == 0) cfg.bounded_kv_policy = TRIPI_POLICY_ON;
            else cfg.bounded_kv_policy = TRIPI_POLICY_OFF;
        } else if (strcmp(a, "--log-plan") == 0) {
            cfg.log_plan = 1;
        } else if (strcmp(a, "--placement-autotune") == 0) {
            setenv("TRIPI_PLACEMENT_AUTOTUNE", "1", 1);
        } else if (strcmp(a, "--stream") == 0) {
            cfg.stream_experts = 1;
        } else if (strcmp(a, "--cache-gib") == 0 && i + 1 < argc) {
            cfg.cache_gib = strtod(argv[++i], NULL);
        } else if (strcmp(a, "--io-backend") == 0 && i + 1 < argc) {
            cfg.io_backend = atoi(argv[++i]);
        } else if (strcmp(a, "--prefetch-mode") == 0 && i + 1 < argc) {
            cfg.prefetch_mode = atoi(argv[++i]);
        } else if (strcmp(a, "--ple-cache-mb") == 0 && i + 1 < argc) {
            cfg.ple_cache_mib = atoi(argv[++i]);
        } else if ((strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(a, "--prompt-file") == 0 && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (strcmp(a, "--chat") == 0) {
            use_chat = true;
        } else if (strcmp(a, "--system") == 0 && i + 1 < argc) {
            system_prompt = argv[++i];
        } else if (strcmp(a, "--template") == 0 && i + 1 < argc) {
            tmpl_override = argv[++i];
        } else if (strcmp(a, "--jinja") == 0) {
            legacy_jinja_flag = true;
        } else if (strcmp(a, "--tool-parser") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --tool-parser requires a mode argument\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            const char *tp = argv[++i];
            if (tripi_tool_parser_mode_parse(tp, &tool_parser) != 0) {
                fprintf(stderr,
                        "error: invalid --tool-parser '%s' (expected auto, qwen35_xml, qwen4_json, "
                        "qwen4_xml, chatml_json, glimmer_atem, or none)\n", tp);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            tool_parser_explicit = true;
        } else if (strcmp(a, "--thinking") == 0) {
            enable_think = true;
        } else if (strcmp(a, "--add-bos") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "0") == 0 || strcmp(v, "false") == 0) add_bos = 0;
            else if (strcmp(v, "1") == 0 || strcmp(v, "true") == 0) add_bos = 1;
            else add_bos = -1;
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--n-new") == 0) && i + 1 < argc) {
            gp.max_new = atoi(argv[++i]);
        } else if (strcmp(a, "--temp") == 0 && i + 1 < argc) {
            gp.temperature = strtof(argv[++i], NULL);
        } else if (strcmp(a, "--top-k") == 0 && i + 1 < argc) {
            gp.top_k = atoi(argv[++i]);
        } else if (strcmp(a, "--top-p") == 0 && i + 1 < argc) {
            gp.top_p = strtof(argv[++i], NULL);
        } else if (strcmp(a, "--min-p") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) || v < 0.0f || v > 1.0f) {
                fprintf(stderr, "error: --min-p requires a finite float in [0.0, 1.0]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.min_p = v;
        } else if (strcmp(a, "--typical-p") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) || v <= 0.0f || v > 1.0f) {
                fprintf(stderr, "error: --typical-p requires a finite float in (0.0, 1.0]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            /* Normalize 1.0 -> 0.0 (off) for canonical equality with OpenAI/Ollama */
            req_opts.typical_p = (v < 1.0f) ? v : 0.0f;
        } else if (strcmp(a, "--repeat-penalty") == 0 && i + 1 < argc) {
            gp.repeat_penalty = strtof(argv[++i], NULL);
        } else if (strcmp(a, "--presence-penalty") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) || v < -2.0f || v > 2.0f) {
                fprintf(stderr, "error: --presence-penalty requires a finite float in [-2.0, 2.0]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.presence_penalty = v;
        } else if (strcmp(a, "--frequency-penalty") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) || v < -2.0f || v > 2.0f) {
                fprintf(stderr, "error: --frequency-penalty requires a finite float in [-2.0, 2.0]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.frequency_penalty = v;
        } else if (strcmp(a, "--penalty-window") == 0) {
            int32_t w = 0;
            if (i + 1 >= argc || !cli_parse_i32_strict(argv[++i], &w) ||
                w < 0 || w > TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW) {
                fprintf(stderr, "error: --penalty-window requires an integer in [0, %d]\n",
                        TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.penalty_window = w;
        } else if (strcmp(a, "--dry-multiplier") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) || v < 0.0f) {
                fprintf(stderr, "error: --dry-multiplier requires a finite float >= 0.0\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.dry_multiplier = v;
        } else if (strcmp(a, "--dry-base") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) ||
                v < 0.0f || (v > 0.0f && v < 1.0f)) {
                fprintf(stderr, "error: --dry-base requires 0 (default) or a finite float >= 1.0\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.dry_base = v;
        } else if (strcmp(a, "--dry-allowed-length") == 0) {
            int32_t al = 0;
            if (i + 1 >= argc || !cli_parse_i32_strict(argv[++i], &al) || al < 0 || al > 100000) {
                fprintf(stderr, "error: --dry-allowed-length requires an integer in [0, 100000]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.dry_allowed_length = al;
        } else if (strcmp(a, "--xtc-threshold") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) || v < 0.0f || v > 0.5f) {
                fprintf(stderr, "error: --xtc-threshold requires a finite float in [0.0, 0.5]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.xtc_threshold = v;
            xtc_threshold_set = true;
        } else if (strcmp(a, "--xtc-probability") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) || v < 0.0f || v > 1.0f) {
                fprintf(stderr, "error: --xtc-probability requires a finite float in [0.0, 1.0]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.xtc_probability = v;
        } else if (strcmp(a, "--mirostat") == 0) {
            int32_t mv = 0;
            if (i + 1 >= argc || !cli_parse_i32_strict(argv[++i], &mv) || (mv != 0 && mv != 2)) {
                fprintf(stderr, "error: --mirostat requires 0 (off) or 2 (Mirostat v2)\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.mirostat_mode = mv;
            mirostat_mode_set = true;
        } else if (strcmp(a, "--mirostat-tau") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) || v < 0.0f) {
                fprintf(stderr, "error: --mirostat-tau requires a finite float >= 0.0\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.mirostat_tau = v;
            mirostat_tau_set = true;
        } else if (strcmp(a, "--mirostat-eta") == 0) {
            float v = 0.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &v) || v < 0.0f) {
                fprintf(stderr, "error: --mirostat-eta requires a finite float >= 0.0\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.mirostat_eta = v;
            mirostat_eta_set = true;
        } else if (strcmp(a, "--json-schema") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --json-schema requires a file path or inline JSON schema\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            if (req_opts.constraint_kind != TRIPI_CONSTRAINT_NONE) {
                fprintf(stderr, "error: --json-schema, --grammar, and --regex are mutually exclusive\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            const char *arg = argv[++i];
            const char *p = arg;
            while (*p && isspace((unsigned char)*p)) p++;
            char *file_buf = NULL;
            const char *spec = NULL;
            size_t spec_len = 0u;
            if (*p == '{') {
                spec = arg;
                spec_len = strlen(arg);
            } else {
                file_buf = read_entire_file(arg, &spec_len);
                if (!file_buf || spec_len == 0u) {
                    fprintf(stderr, "error: --json-schema: cannot read schema file '%s'\n", arg);
                    free(file_buf);
                    tripi_req_opts_destroy(&req_opts);
                    return 2;
                }
                spec = file_buf;
            }
            if (tripi_req_opts_set_constraint(&req_opts, TRIPI_CONSTRAINT_JSON_SCHEMA,
                                              spec, spec_len, true) != 0) {
                fprintf(stderr, "error: failed to attach --json-schema constraint (empty or exceeds limit)\n");
                free(file_buf);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            free(file_buf);
        } else if (strcmp(a, "--grammar") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --grammar requires a file path or inline GBNF grammar\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            if (req_opts.constraint_kind != TRIPI_CONSTRAINT_NONE) {
                fprintf(stderr, "error: --json-schema, --grammar, and --regex are mutually exclusive\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            const char *arg = argv[++i];
            char *file_buf = NULL;
            const char *spec = NULL;
            size_t spec_len = 0u;
            if (strstr(arg, "::=") != NULL) {
                spec = arg;
                spec_len = strlen(arg);
            } else {
                file_buf = read_entire_file(arg, &spec_len);
                if (!file_buf || spec_len == 0u) {
                    fprintf(stderr, "error: --grammar: cannot read grammar file '%s'\n", arg);
                    free(file_buf);
                    tripi_req_opts_destroy(&req_opts);
                    return 2;
                }
                spec = file_buf;
            }
            if (tripi_req_opts_set_constraint(&req_opts, TRIPI_CONSTRAINT_GBNF,
                                              spec, spec_len, true) != 0) {
                fprintf(stderr, "error: failed to attach --grammar constraint (empty or exceeds limit)\n");
                free(file_buf);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            free(file_buf);
        } else if (strcmp(a, "--regex") == 0) {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                fprintf(stderr, "error: --regex requires a non-empty regular expression pattern\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            if (req_opts.constraint_kind != TRIPI_CONSTRAINT_NONE) {
                fprintf(stderr, "error: --json-schema, --grammar, and --regex are mutually exclusive\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            const char *arg = argv[++i];
            if (tripi_req_opts_set_constraint(&req_opts, TRIPI_CONSTRAINT_REGEX,
                                              arg, strlen(arg), true) != 0) {
                fprintf(stderr, "error: failed to attach --regex constraint (exceeds limit)\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
        } else if (strcmp(a, "--spec-prefill-policy") == 0) {
            if (i + 1 >= argc ||
                tripi_gen_compat_parse_spec_prefill_policy(
                    argv[++i], &spec_prefill_policy, &req_opts.spec_prefill_mode) != 0) {
                fprintf(stderr, "error: --spec-prefill-policy requires off, auto, or adaptive\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            (void)spec_prefill_policy;
        } else if (strcmp(a, "--logit-bias") == 0) {
            int32_t tid = -1;
            float bias = 0.0f;
            if (i + 1 >= argc || !cli_parse_logit_bias_arg(argv[++i], &tid, &bias)) {
                fprintf(stderr, "error: --logit-bias requires <token_id>:<value> with id >= 0 and finite value in [-100, 100]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            if (tripi_req_opts_add_logit_bias(&req_opts, tid, bias) != 0) {
                fprintf(stderr, "error: failed to add --logit-bias %d:%.4f (duplicate ID or max %u exceeded)\n",
                        tid, (double)bias, TRIPI_REQ_OPTS_MAX_LOGIT_BIAS);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
        } else if (strcmp(a, "--logprobs") == 0) {
            int32_t n_lp = 0;
            if (i + 1 >= argc || !cli_parse_i32_strict(argv[++i], &n_lp) ||
                n_lp < 0 || n_lp > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) {
                fprintf(stderr, "error: --logprobs requires an integer in [0, %d]\n",
                        TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            req_opts.logprobs     = true;
            req_opts.top_logprobs = n_lp;
        } else if (strcmp(a, "--seed") == 0 && i + 1 < argc) {
            gp.seed = strtoull(argv[++i], NULL, 10);
            acfg.seed = gp.seed;
            i4cfg.seed = gp.seed;
            anima_seed_set = true;
        } else if (strcmp(a, "--image-backend") == 0 && i + 1 < argc) {
            image_backend = argv[++i];
            if (strcmp(image_backend, "auto") != 0 &&
                strcmp(image_backend, "anima") != 0 &&
                strcmp(image_backend, "ideogram4") != 0) {
                fprintf(stderr, "error: invalid --image-backend '%s' (expected auto, anima, or ideogram4)\n",
                        image_backend);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
        } else if (strcmp(a, "--image-out") == 0 && i + 1 < argc) {
            image_out = argv[++i];
        } else if (strcmp(a, "--negative") == 0 && i + 1 < argc) {
            acfg.negative_prompt = argv[++i];
        } else if (strcmp(a, "--width") == 0 && i + 1 < argc) {
            acfg.width = atoi(argv[++i]);
            i4cfg.width = acfg.width;
        } else if (strcmp(a, "--height") == 0 && i + 1 < argc) {
            acfg.height = atoi(argv[++i]);
            i4cfg.height = acfg.height;
        } else if (strcmp(a, "--steps") == 0 && i + 1 < argc) {
            acfg.steps = atoi(argv[++i]);
            i4cfg.num_steps = acfg.steps;
        } else if (strcmp(a, "--cfg") == 0 && i + 1 < argc) {
            acfg.cfg_scale = strtof(argv[++i], NULL);
            i4cfg.guidance_scale = acfg.cfg_scale;
        } else if (strcmp(a, "--shift") == 0 && i + 1 < argc) {
            acfg.shift = strtof(argv[++i], NULL);
        } else if (strcmp(a, "--sampler") == 0 && i + 1 < argc) {
            const char *sm = argv[++i];
            if (strcmp(sm, "dpmpp2m") == 0 || strcmp(sm, "dpmpp_2m") == 0) acfg.sampler = TRIPI_ANIMA_SAMPLER_DPMPP2M;
            else if (strcmp(sm, "euler") == 0) acfg.sampler = TRIPI_ANIMA_SAMPLER_EULER;
            else {
                fprintf(stderr, "error: invalid --sampler '%s' (expected euler or dpmpp2m)\n", sm);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
        } else if (strcmp(a, "--anima-quant") == 0 && i + 1 < argc) {
            const char *aq = argv[++i];
            if (strcmp(aq, "q4") == 0 || strcmp(aq, "q4_t") == 0 || strcmp(aq, "q4t") == 0) acfg.quant = TRIPI_ANIMA_QUANT_Q4;
            else if (strcmp(aq, "bf16") == 0) acfg.quant = TRIPI_ANIMA_QUANT_BF16;
            else if (strcmp(aq, "q8") == 0 || strcmp(aq, "q8_0") == 0) acfg.quant = TRIPI_ANIMA_QUANT_Q8;
            else {
                fprintf(stderr, "error: invalid --anima-quant '%s' (expected q8, q4, or bf16)\n", aq);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
        } else if (strcmp(a, "--teacache") == 0 && i + 1 < argc) {
            acfg.teacache_thresh = strtof(argv[++i], NULL);
            i4cfg.teacache_thresh = acfg.teacache_thresh;
        } else if (strcmp(a, "--dit") == 0 && i + 1 < argc) {
            acfg.dit_path = argv[++i];
        } else if (strcmp(a, "--vae-tiling") == 0) {
            acfg.vae_tiling = true;
        } else if (strcmp(a, "--transcribe") == 0 && i + 1 < argc) {
            transcribe_wav = argv[++i];
        } else if (strcmp(a, "--whisper-model") == 0 && i + 1 < argc) {
            whisper_model = argv[++i];
        } else if (strcmp(a, "--translate") == 0) {
            asr_translate = true;
        } else if (strcmp(a, "--language") == 0 && i + 1 < argc) {
            asr_language = argv[++i];
        } else if (strcmp(a, "--timestamps") == 0) {
            asr_timestamps = true;
        } else if (strcmp(a, "--speak") == 0 && i + 1 < argc) {
            speak_text = argv[++i];
        } else if (strcmp(a, "--kokoro-model") == 0 && i + 1 < argc) {
            kokoro_model = argv[++i];
        } else if (strcmp(a, "--kokoro-voices-dir") == 0 && i + 1 < argc) {
            kokoro_voices_dir = argv[++i];
        } else if (strcmp(a, "--kokoro-lexicon") == 0 && i + 1 < argc) {
            kokoro_lexicon = argv[++i];
        } else if (strcmp(a, "--voice") == 0 && i + 1 < argc) {
            tts_voice = argv[++i];
        } else if (strcmp(a, "--speed") == 0) {
            float sp = 1.0f;
            if (i + 1 >= argc || !cli_parse_float_strict(argv[++i], &sp) || sp < 0.25f || sp > 4.0f) {
                fprintf(stderr, "error: --speed requires a finite float in [0.25, 4.0]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            tts_speed = sp;
        } else if (strcmp(a, "--audio-out") == 0 && i + 1 < argc) {
            audio_out = argv[++i];
        } else if (strcmp(a, "--phonemes") == 0) {
            tts_phonemes = true;
        } else if (strcmp(a, "--video-out") == 0 && i + 1 < argc) {
            video_out = argv[++i];
        } else if (strcmp(a, "--wan21-model") == 0 && i + 1 < argc) {
            wan21_model = argv[++i];
        } else if (strcmp(a, "--video-frames") == 0) {
            int32_t vf = 0;
            if (i + 1 >= argc || !cli_parse_i32_strict(argv[++i], &vf) || vf < 1 || vf > 257) {
                fprintf(stderr, "error: --video-frames requires an integer in [1, 257]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            video_frames = (uint32_t)vf;
        } else if (strcmp(a, "--video-width") == 0) {
            int32_t vw = 0;
            if (i + 1 >= argc || !cli_parse_i32_strict(argv[++i], &vw) || vw < 16 || vw > 2048 || (vw % 16) != 0) {
                fprintf(stderr, "error: --video-width requires a multiple of 16 in [16, 2048]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            video_width = (uint32_t)vw;
        } else if (strcmp(a, "--video-height") == 0) {
            int32_t vh = 0;
            if (i + 1 >= argc || !cli_parse_i32_strict(argv[++i], &vh) || vh < 16 || vh > 2048 || (vh % 16) != 0) {
                fprintf(stderr, "error: --video-height requires a multiple of 16 in [16, 2048]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            video_height = (uint32_t)vh;
        } else if (strcmp(a, "--video-steps") == 0) {
            int32_t vs = 0;
            if (i + 1 >= argc || !cli_parse_i32_strict(argv[++i], &vs) || vs < 1 || vs > 200) {
                fprintf(stderr, "error: --video-steps requires an integer in [1, 200]\n");
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            video_steps = (uint32_t)vs;
        } else if (strcmp(a, "--allow-ffmpeg-mux") == 0) {
            allow_ffmpeg_mux = true;
        } else if (strcmp(a, "--mtp") == 0) {
            gp.use_mtp = true;
            gp.mtp_policy = TRIPI_POLICY_ON;
            explicit_mtp_on = true;
        } else if (strcmp(a, "--mtp-k") == 0 && i + 1 < argc) {
            gp.mtp_k = atoi(argv[++i]);
        } else if (strcmp(a, "--pld") == 0) {
            gp.use_pld = true;
            gp.pld_policy = TRIPI_POLICY_ON;
            explicit_pld_on = true;
        } else if (strcmp(a, "--pld-k") == 0 && i + 1 < argc) {
            gp.pld_k = atoi(argv[++i]);
        } else if (strcmp(a, "--eagle3-spec") == 0) {
            gp.use_eagle3 = true;
            gp.eagle3_policy = TRIPI_POLICY_ON;
            explicit_eagle3_on = true;
        } else if (strcmp(a, "--eagle3-k") == 0 && i + 1 < argc) {
            gp.eagle3_k = atoi(argv[++i]);
        } else if (strcmp(a, "--draft-vocab") == 0 && i + 1 < argc) {
            gp.draft_vocab = atoi(argv[++i]);
        } else if (strcmp(a, "--inspect") == 0) {
            do_inspect = true;
        } else if (strcmp(a, "--tokenize") == 0 && i + 1 < argc) {
            tok_text = argv[++i];
        } else if (strcmp(a, "--tokenize-file") == 0 && i + 1 < argc) {
            tok_file = argv[++i];
        } else if (strcmp(a, "--bench") == 0) {
            do_bench = true;
        } else if (strcmp(a, "--ids-json") == 0) {
            do_ids_json = true;
        } else if (strcmp(a, "--quiet") == 0) {
            quiet = true;
        } else if (strcmp(a, "-V") == 0 || strcmp(a, "--version") == 0) {
            printf("tripi-cli %s (Pure-C11, MongrelDB %s ABI)\n", TRIPI_VERSION, TRIPI_MONGRELDB_VERSION);
            tripi_req_opts_destroy(&req_opts);
            return 0;
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            tripi_req_opts_destroy(&req_opts);
            return 0;
        } else {
            fprintf(stderr, "error: unknown argument: %s\n", a);
            print_usage(argv[0]);
            tripi_req_opts_destroy(&req_opts);
            return 2;
        }
    }

    {
        int env_pf = 0, env_dec = 0;
        char env_err[256] = {0};
        if (tripi_config_parse_phase_threads_env_ex(cli_prefill_threads > 0, cli_decode_threads > 0,
                                                    &env_pf, &env_dec, env_err, sizeof(env_err)) != 0) {
            fprintf(stderr, "error: %s\n",
                    env_err[0] ? env_err : "invalid TRIPI_PREFILL_THREADS / TRIPI_DECODE_THREADS");
            tripi_req_opts_destroy(&req_opts);
            return 2;
        }
        int eff_pf  = (cli_prefill_threads > 0) ? cli_prefill_threads : env_pf;
        int eff_dec = (cli_decode_threads  > 0) ? cli_decode_threads  : env_dec;
        if (cfg.n_threads > 0) {
            if (eff_pf > cfg.n_threads) {
                fprintf(stderr, "error: prefill threads (%d) exceeds --threads (%d)\n",
                        eff_pf, cfg.n_threads);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
            if (eff_dec > cfg.n_threads) {
                fprintf(stderr, "error: decode threads (%d) exceeds --threads (%d)\n",
                        eff_dec, cfg.n_threads);
                tripi_req_opts_destroy(&req_opts);
                return 2;
            }
        }
    }

    if (req_opts.xtc_probability > 0.0f) {
        if (!xtc_threshold_set) {
            req_opts.xtc_threshold = 0.1f;
        } else if (req_opts.xtc_threshold <= 0.0f) {
            fprintf(stderr, "error: --xtc-threshold must be in (0.0, 0.5] when --xtc-probability > 0\n");
            tripi_req_opts_destroy(&req_opts);
            return 2;
        }
    }
    if (!mirostat_mode_set &&
        ((mirostat_tau_set && req_opts.mirostat_tau > 0.0f) ||
         (mirostat_eta_set && req_opts.mirostat_eta > 0.0f))) {
        req_opts.mirostat_mode = 2;
    }
    if (req_opts.mirostat_mode == 2) {
        if (req_opts.mirostat_tau <= 0.0f) req_opts.mirostat_tau = 5.0f;
        if (req_opts.mirostat_eta <= 0.0f) req_opts.mirostat_eta = 0.1f;
    }
    if (req_opts.xtc_probability > 0.0f && req_opts.mirostat_mode != 0) {
        fprintf(stderr, "error: --xtc-probability and --mirostat-* are mutually exclusive\n");
        tripi_req_opts_destroy(&req_opts);
        return 2;
    }

    if (kv_profile && strcmp(kv_profile, "list") == 0) {
        tripi_req_opts_destroy(&req_opts);
        return run_kv_profile_cli("list", &cfg);
    }
    if (kv_profile_json || (kv_profile && !cfg.gguf_path)) {
        tripi_req_opts_destroy(&req_opts);
        return run_kv_profile_cli(kv_profile ? kv_profile : "q8_0", &cfg);
    }
    if (kv_profile) {
        TriPiKvCodec pcodec = TRIPI_KV_CODEC_Q8_0;
        if (tripi_kv_codec_parse(kv_profile, &pcodec) != TRIPI_KV_OK) {
            fprintf(stderr, "error: invalid --kv-profile '%s' (expected f16, q8_0, k8v4_had, had4, had3, or list)\n",
                    kv_profile);
            tripi_req_opts_destroy(&req_opts);
            return 2;
        }
        TriPiKvFormat kf = TRIPI_KV_F16, vf = TRIPI_KV_F16;
        if (tripi_kv_codec_to_format(pcodec, &kf, &vf) == TRIPI_KV_OK) {
            cfg.kv_type = (kf == TRIPI_KV_F16 && vf == TRIPI_KV_F16) ? 0 : 1;
        }
    }

    /* Phase 5E-Audio: Whisper ASR (--transcribe <wav>) */
    if (transcribe_wav && transcribe_wav[0]) {
        tripi_req_opts_destroy(&req_opts);
        const char *wm_path = (whisper_model && whisper_model[0]) ? whisper_model : cfg.gguf_path;
        if (!wm_path || !wm_path[0]) {
            fprintf(stderr, "error: --transcribe requires --whisper-model <path> (or -m <path>)\n");
            return 2;
        }
        size_t wav_len = 0u;
        char *wav_raw = read_entire_file(transcribe_wav, &wav_len);
        if (!wav_raw || wav_len == 0u) {
            fprintf(stderr, "error: cannot read WAV file '%s': %s\n", transcribe_wav, strerror(errno));
            free(wav_raw);
            return 1;
        }
        TriPiWhisperLoadOptions wopts;
        tripi_whisper_load_options_default(&wopts);
        wopts.n_threads = cfg.n_threads;
        TriPiWhisper *w = NULL;
        char werr[256] = {0};
        if (tripi_whisper_load(wm_path, &wopts, &w, werr, sizeof(werr)) != TRIPI_AUDIO_OK || !w) {
            fprintf(stderr, "error: failed to load Whisper model '%s': %s\n",
                    wm_path, werr[0] ? werr : "load failed");
            free(wav_raw);
            return 1;
        }
        TriPiWhisperDecodeOptions dopts;
        tripi_whisper_decode_options_default(&dopts);
        dopts.is_translation    = asr_translate;
        dopts.return_timestamps = asr_timestamps;
        if (asr_language && asr_language[0]) {
            snprintf(dopts.language, sizeof(dopts.language), "%s", asr_language);
        }
        dopts.seed = gp.seed;
        TriPiAsrResult res;
        memset(&res, 0, sizeof(res));
        TriPiAudioError arc = tripi_whisper_transcribe_wav(
            w, (const uint8_t *)wav_raw, wav_len, &dopts, NULL, &res, werr, sizeof(werr));
        free(wav_raw);
        if (arc != TRIPI_AUDIO_OK) {
            fprintf(stderr, "error: Whisper %s failed (%s): %s\n",
                    asr_translate ? "translation" : "transcription",
                    tripi_audio_strerror(arc), werr[0] ? werr : "decode error");
            tripi_whisper_free(w);
            return 1;
        }
        if (do_bench || asr_timestamps) {
            char *jbody = NULL;
            size_t jlen = 0u;
            const char *jct = NULL;
            if (tripi_audio_asr_serialize_response(
                    &res, TRIPI_AUDIO_ASR_FMT_VERBOSE_JSON,
                    TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES, &jbody, &jlen, &jct, werr, sizeof(werr)) == TRIPI_AUDIO_OK &&
                jbody) {
                fwrite(jbody, 1u, jlen, stdout);
                fputc('\n', stdout);
                free(jbody);
            } else {
                fprintf(stdout, "%s\n", res.text ? res.text : "");
            }
        } else {
            fprintf(stdout, "%s\n", res.text ? res.text : "");
        }
        if (!quiet && !do_bench) {
            fprintf(stderr, "tripi-cli: whisper %s lang=%s audio=%.2fs wall=%.2fs rtf=%.3f\n",
                    asr_translate ? "translate" : "transcribe",
                    res.language[0] ? res.language : "auto",
                    res.audio_duration_s, res.wall_s, res.rtf);
        }
        tripi_audio_asr_result_free(&res);
        tripi_whisper_free(w);
        return 0;
    }

    /* Phase 5E-Audio: Kokoro-82M TTS (--speak <text>) */
    if (speak_text && speak_text[0]) {
        tripi_req_opts_destroy(&req_opts);
        const char *km_path = (kokoro_model && kokoro_model[0]) ? kokoro_model : cfg.gguf_path;
        if (!km_path || !km_path[0]) {
            fprintf(stderr, "error: --speak requires --kokoro-model <dir> (or -m <dir>)\n");
            return 2;
        }
        TriPiKokoroLoadOptions kopts;
        tripi_kokoro_load_options_default(&kopts);
        kopts.voices_dir       = kokoro_voices_dir;
        kopts.lexicon_override = kokoro_lexicon;
        kopts.n_threads        = cfg.n_threads;
        TriPiKokoro *k = NULL;
        char kerr[256] = {0};
        if (tripi_kokoro_load(km_path, &kopts, &k, kerr, sizeof(kerr)) != TRIPI_AUDIO_OK || !k) {
            fprintf(stderr, "error: failed to load Kokoro model '%s': %s\n",
                    km_path, kerr[0] ? kerr : "load failed");
            return 1;
        }
        TriPiKokoroSynthOptions sopts;
        tripi_kokoro_synth_options_default(&sopts);
        sopts.voice         = (tts_voice && tts_voice[0]) ? tts_voice : NULL;
        sopts.speed         = tts_speed;
        sopts.phonemes_mode = tts_phonemes;
        sopts.seed          = gp.seed;
        uint8_t *wav_buf = NULL;
        size_t wav_len = 0u;
        double t0 = mono_sec();
        TriPiAudioError krc = tripi_kokoro_synthesize_wav(
            k, speak_text, &sopts, NULL, &wav_buf, &wav_len, kerr, sizeof(kerr));
        double wall_ms = (mono_sec() - t0) * 1e3;
        if (krc != TRIPI_AUDIO_OK || !wav_buf || wav_len == 0u) {
            fprintf(stderr, "error: Kokoro synthesis failed (%s): %s\n",
                    tripi_audio_strerror(krc), kerr[0] ? kerr : "synthesis error");
            free(wav_buf);
            tripi_kokoro_free(k);
            return 1;
        }
        const char *out_wav = (audio_out && audio_out[0]) ? audio_out : "tripi_speech.wav";
        if (write_file_all(out_wav, wav_buf, wav_len) != 0) {
            fprintf(stderr, "error: failed to write WAV to '%s': %s\n", out_wav, strerror(errno));
            free(wav_buf);
            tripi_kokoro_free(k);
            return 1;
        }
        free(wav_buf);
        if (do_bench) {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 512);
            tripi_jb_puts(&jb, "{\"arch\":\"kokoro-82m\",\"audio_out\":");
            tripi_jb_cstr(&jb, out_wav);
            tripi_jb_puts(&jb, ",\"voice\":");
            tripi_jb_cstr(&jb, (tts_voice && tts_voice[0]) ? tts_voice : "default");
            tripi_jb_printf(&jb, ",\"speed\":%.3f,\"sample_rate\":%u,\"wav_bytes\":%zu,\"wall_ms\":%.2f}\n",
                            (double)tts_speed, (unsigned)TRIPI_KOKORO_SAMPLE_RATE, wav_len, wall_ms);
            fwrite(jb.buf, 1u, jb.len, stdout);
            tripi_jb_free(&jb);
        } else if (!quiet) {
            fprintf(stderr, "tripi-cli: wrote %s (%zu bytes, 24000 Hz) in %.1f ms\n",
                    out_wav, wav_len, wall_ms);
        }
        tripi_kokoro_free(k);
        return 0;
    }

    /* Phase 5E-Video: Wan 2.1 1.3B T2V (--video-out <path>) */
    if (video_out && video_out[0]) {
        tripi_req_opts_destroy(&req_opts);
        const char *wm_dir = (wan21_model && wan21_model[0]) ? wan21_model : cfg.gguf_path;
        if (!wm_dir || !wm_dir[0]) {
            fprintf(stderr, "error: --video-out requires --wan21-model <dir> (or -m <dir>)\n");
            return 2;
        }
        char *vprompt_owned = NULL;
        const char *vprompt = prompt;
        if (prompt_file) {
            size_t vplen = 0u;
            vprompt_owned = read_entire_file(prompt_file, &vplen);
            if (!vprompt_owned) {
                fprintf(stderr, "error: cannot read prompt file '%s': %s\n", prompt_file, strerror(errno));
                return 1;
            }
            vprompt = vprompt_owned;
        }
        if (!vprompt || !vprompt[0]) {
            fprintf(stderr, "error: --video-out requires -p/--prompt <text> (or --prompt-file)\n");
            free(vprompt_owned);
            return 2;
        }
        TriPiWan21GenConfig vcfg;
        tripi_wan21_config_default(&vcfg);
        vcfg.prompt           = vprompt;
        vcfg.negative_prompt  = acfg.negative_prompt;
        vcfg.width            = video_width;
        vcfg.height           = video_height;
        vcfg.n_frames         = video_frames;
        vcfg.steps            = video_steps;
        vcfg.seed             = gp.seed;
        vcfg.cfg_scale        = acfg.cfg_scale;
        vcfg.teacache_thresh  = acfg.teacache_thresh;
        vcfg.allow_ffmpeg_mux = allow_ffmpeg_mux;
        vcfg.n_threads        = cfg.n_threads;

        size_t olen = strlen(video_out);
        bool is_mp4 = (olen >= 4u && strcasecmp(video_out + olen - 4u, ".mp4") == 0);
        bool is_avi = (olen >= 4u && strcasecmp(video_out + olen - 4u, ".avi") == 0);
        if (is_mp4) {
            vcfg.format = TRIPI_VIDEO_FMT_MP4_FFMPEG;
        } else if (is_avi) {
            vcfg.format = TRIPI_VIDEO_FMT_AVI_MJPEG;
        } else {
            vcfg.format     = TRIPI_VIDEO_FMT_PNG_SEQ;
            vcfg.output_dir = video_out;
        }

        TriPiVideoAsyncOutput vout;
        memset(&vout, 0, sizeof(vout));
        TriPiWan21Stats vst;
        memset(&vst, 0, sizeof(vst));
        char verr[256] = {0};
        TriPiVideoError vrc = tripi_wan21_generate(wm_dir, &vcfg, &vout, &vst, verr, sizeof(verr));
        free(vprompt_owned);
        if (vrc != TRIPI_VIDEO_OK) {
            fprintf(stderr, "error: Wan 2.1 video generation failed (%s): %s\n",
                    tripi_video_strerror(vrc), verr[0] ? verr : "generation failed");
            tripi_video_async_output_free(&vout);
            return 1;
        }
        if ((is_avi || is_mp4) && vout.data && vout.data_len > 0u) {
            if (write_file_all(video_out, vout.data, vout.data_len) != 0) {
                fprintf(stderr, "error: failed to write video to '%s': %s\n", video_out, strerror(errno));
                tripi_video_async_output_free(&vout);
                return 1;
            }
        }
        if (do_bench) {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 512);
            tripi_jb_puts(&jb, "{\"arch\":\"wan2.1-t2v-1.3b\",\"video_out\":");
            tripi_jb_cstr(&jb, video_out);
            tripi_jb_printf(&jb,
                ",\"width\":%u,\"height\":%u,\"frames\":%u,\"steps\":%u,\"steps_executed\":%u"
                ",\"bytes\":%zu,\"text_encode_ms\":%.2f,\"dit_ms\":%.2f,\"vae_ms\":%.2f"
                ",\"mux_ms\":%.2f,\"total_ms\":%.2f}\n",
                vcfg.width, vcfg.height, vcfg.n_frames, vcfg.steps, vst.steps_executed,
                vout.data_len, vst.text_encode_ms, vst.dit_ms, vst.vae_ms, vst.mux_ms, vst.total_ms);
            fwrite(jb.buf, 1u, jb.len, stdout);
            tripi_jb_free(&jb);
        } else if (!quiet) {
            fprintf(stderr,
                "tripi-cli: wrote %s (%ux%u, %u frames, %zu bytes) in %.2fs "
                "(umt5=%.1fs, dit=%.1fs, vae=%.1fs, mux=%.1fs)\n",
                video_out, vcfg.width, vcfg.height, vcfg.n_frames, vout.data_len,
                vst.total_ms * 1e-3, vst.text_encode_ms * 1e-3, vst.dit_ms * 1e-3,
                vst.vae_ms * 1e-3, vst.mux_ms * 1e-3);
        }
        tripi_video_async_output_free(&vout);
        return 0;
    }

    if (!cfg.gguf_path) {
        fprintf(stderr, "error: -m/--model is required\n");
        print_usage(argv[0]);
        tripi_req_opts_destroy(&req_opts);
        return 2;
    }

    if (do_inspect) {
        tripi_req_opts_destroy(&req_opts);
        return run_inspect(cfg.gguf_path);
    }

    if (tok_text || tok_file) {
        char *owned = NULL;
        size_t tlen = 0;
        const char *txt = tok_text;
        if (tok_file) {
            owned = read_entire_file(tok_file, &tlen);
            if (!owned) {
                fprintf(stderr, "error: cannot read %s: %s\n", tok_file, strerror(errno));
                tripi_req_opts_destroy(&req_opts);
                return 1;
            }
            txt = owned;
        } else {
            tlen = strlen(tok_text);
        }
        int rc = run_tokenize(cfg.gguf_path, txt, tlen, add_bos);
        free(owned);
        tripi_req_opts_destroy(&req_opts);
        return rc;
    }

    char *prompt_owned = NULL;
    size_t prompt_len = 0;
    if (prompt_file) {
        prompt_owned = read_entire_file(prompt_file, &prompt_len);
        if (!prompt_owned) {
            fprintf(stderr, "error: cannot read prompt file %s: %s\n", prompt_file, strerror(errno));
            tripi_req_opts_destroy(&req_opts);
            return 1;
        }
        prompt = prompt_owned;
    } else if (!prompt) {
        prompt = "Explain why cache locality matters on ARM CPUs in two sentences.";
        prompt_len = strlen(prompt);
    } else {
        prompt_len = strlen(prompt);
    }

    bool is_i4_dir    = tripi_i4_is_model_dir(cfg.gguf_path);
    bool is_anima_dir = !is_i4_dir && tripi_anima_is_model_dir(cfg.gguf_path);
    bool use_ideogram4 = (strcmp(image_backend, "ideogram4") == 0) ||
                         (strcmp(image_backend, "auto") == 0 && is_i4_dir);
    bool use_anima     = (strcmp(image_backend, "anima") == 0) ||
                         (strcmp(image_backend, "auto") == 0 && (is_anima_dir || (!is_i4_dir && image_out != NULL)));

    if (use_ideogram4) {
        tripi_req_opts_destroy(&req_opts);
        i4cfg.n_threads = cfg.n_threads;
        const char *out_path = (image_out && image_out[0]) ? image_out : "ideogram4_out.png";

        uint8_t *png_buf = NULL;
        size_t png_len = 0;
        TriPiIdeogram4Stats i4st;
        memset(&i4st, 0, sizeof(i4st));
        char i4err[256] = {0};

        if (tripi_i4_generate_png(cfg.gguf_path, prompt, &i4cfg, &png_buf, &png_len, &i4st, i4err, sizeof(i4err)) != 0) {
            fprintf(stderr, "error: Ideogram 4 image generation failed: %s\n", i4err[0] ? i4err : "unknown error");
            free(prompt_owned);
            return 1;
        }
        if (write_file_all(out_path, png_buf, png_len) != 0) {
            fprintf(stderr, "error: failed to write PNG to %s: %s\n", out_path, strerror(errno));
            free(png_buf);
            free(prompt_owned);
            return 1;
        }
        free(png_buf);
        free(prompt_owned);

        if (do_bench) {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 512);
            tripi_jb_puts(&jb, "{\"arch\":\"ideogram4\",\"image_out\":");
            tripi_jb_cstr(&jb, out_path);
            tripi_jb_printf(&jb,
                ",\"width\":%d,\"height\":%d,\"steps\":%d,\"steps_executed\":%d,\"teacache_skipped\":%d"
                ",\"png_bytes\":%zu,\"dit_total_ms\":%.2f,\"dit_step_avg_ms\":%.2f"
                ",\"vae_decode_ms\":%.2f,\"png_encode_ms\":%.2f,\"total_ms\":%.2f}\n",
                i4cfg.width, i4cfg.height, i4cfg.num_steps, i4st.steps_executed, i4st.teacache_skipped_steps,
                png_len, i4st.dit_total_ms, i4st.dit_step_avg_ms,
                i4st.vae_decode_ms, i4st.png_encode_ms, i4st.total_ms);
            fwrite(jb.buf, 1, jb.len, stdout);
            tripi_jb_free(&jb);
        } else if (!quiet) {
            fprintf(stderr,
                "tripi-cli: wrote %s (%dx%d, %zu bytes) in %.2fs "
                "(ideogram4: dit=%.2fs [%d steps, %.2fs/step], vae=%.2fs)\n",
                out_path, i4cfg.width, i4cfg.height, png_len, i4st.total_ms * 1e-3,
                i4st.dit_total_ms * 1e-3, i4st.steps_executed, i4st.dit_step_avg_ms * 1e-3,
                i4st.vae_decode_ms * 1e-3);
        }
        return 0;
    }

    if (use_anima) {
        tripi_req_opts_destroy(&req_opts);
        (void)anima_seed_set;
        acfg.prompt       = prompt;
        acfg.n_threads    = cfg.n_threads;
        acfg.npu_pack_dir = cfg.npu_cache_dir;
        if (cfg.npu_policy == TRIPI_POLICY_OFF) acfg.use_npu = false;
        if (cfg.gpu_head_policy == TRIPI_POLICY_OFF) acfg.use_gpu = false;
        const char *out_path = (image_out && image_out[0]) ? image_out : "anima_out.png";

        uint8_t *png_buf = NULL;
        size_t png_len = 0;
        TriPiAnimaStats ast;
        memset(&ast, 0, sizeof(ast));
        char aerr[256] = {0};

        if (tripi_anima_generate_png(cfg.gguf_path, &acfg, &png_buf, &png_len, &ast, aerr, sizeof(aerr)) != 0) {
            fprintf(stderr, "error: Anima image generation failed: %s\n", aerr[0] ? aerr : "unknown error");
            free(prompt_owned);
            return 1;
        }
        if (write_file_all(out_path, png_buf, png_len) != 0) {
            fprintf(stderr, "error: failed to write PNG to %s: %s\n", out_path, strerror(errno));
            free(png_buf);
            free(prompt_owned);
            return 1;
        }
        free(png_buf);
        free(prompt_owned);

        if (do_bench) {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 512);
            tripi_jb_puts(&jb, "{\"arch\":\"anima-cosmos-2.9b\",\"image_out\":");
            tripi_jb_cstr(&jb, out_path);
            tripi_jb_printf(&jb,
                ",\"width\":%d,\"height\":%d,\"steps\":%d,\"steps_executed\":%d,\"teacache_skipped\":%d"
                ",\"png_bytes\":%zu,\"text_encode_ms\":%.2f,\"dit_total_ms\":%.2f,\"dit_step_avg_ms\":%.2f"
                ",\"vae_decode_ms\":%.2f,\"png_encode_ms\":%.2f,\"total_ms\":%.2f"
                ",\"npu_jobs\":%llu,\"npu_fallbacks\":%llu,\"gpu_dispatches\":%llu}\n",
                acfg.width, acfg.height, acfg.steps, ast.steps_executed, ast.teacache_skipped_steps,
                png_len, ast.text_encode_ms, ast.dit_total_ms, ast.dit_step_avg_ms,
                ast.vae_decode_ms, ast.png_encode_ms, ast.total_ms,
                (unsigned long long)ast.npu_jobs, (unsigned long long)ast.npu_fallbacks,
                (unsigned long long)ast.gpu_dispatches);
            fwrite(jb.buf, 1, jb.len, stdout);
            tripi_jb_free(&jb);
        } else if (!quiet) {
            fprintf(stderr,
                "tripi-cli: wrote %s (%dx%d, %zu bytes) in %.2fs "
                "(text=%.0fms, dit=%.2fs [%d steps, %.2fs/step], vae=%.2fs, npu_jobs=%llu, fb=%llu)\n",
                out_path, acfg.width, acfg.height, png_len, ast.total_ms * 1e-3,
                ast.text_encode_ms, ast.dit_total_ms * 1e-3, ast.steps_executed, ast.dit_step_avg_ms * 1e-3,
                ast.vae_decode_ms * 1e-3, (unsigned long long)ast.npu_jobs, (unsigned long long)ast.npu_fallbacks);
        }
        return 0;
    }

    double t_total0 = mono_sec();
    TriPiEnginePhaseThreads phase_thr = {
        .prefill_threads = cli_prefill_threads,
        .decode_threads  = cli_decode_threads,
    };
    TriPiEngine *eng = (cli_prefill_threads > 0 || cli_decode_threads > 0)
                     ? tripi_engine_create_ex(&cfg, &phase_thr)
                     : tripi_engine_create(&cfg);
    if (!eng) {
        fprintf(stderr, "error: tripi_engine_create failed for %s\n", cfg.gguf_path);
        tripi_req_opts_destroy(&req_opts);
        free(prompt_owned);
        return 1;
    }

    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);

    if (detect_heads && detect_heads[0]) {
        tripi_req_opts_destroy(&req_opts);
        char derr[256] = {0};
        TriPiDetector *det = tripi_detect_open(detect_heads, detect_meta, info.H, derr, sizeof(derr));
        if (!det) {
            fprintf(stderr, "error: tripi_detect_open failed: %s\n", derr[0] ? derr : "unknown error");
            free(prompt_owned);
            tripi_engine_destroy(eng);
            return 1;
        }
        const char *prec_tag = info.has_npu ? "npu-q4t"
                             : (info.has_lora ? "lora-cpu" : "cpu");
        TriPiDetectResult dres;
        if (tripi_detect_score_text(eng, det, prompt, prompt_len, prec_tag, &dres, derr, sizeof(derr)) != 0) {
            fprintf(stderr, "error: detection failed: %s\n", derr[0] ? derr : "unknown error");
            tripi_detect_close(det);
            free(prompt_owned);
            tripi_engine_destroy(eng);
            return 1;
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        tripi_detect_format_json(&jb, &dres, true);
        tripi_jb_putc(&jb, '\n');
        fwrite(jb.buf, 1, jb.len, stdout);
        tripi_jb_free(&jb);
        if (!quiet) {
            double pp_tps = (dres.prefill_ms > 0.0) ? ((double)dres.n_tokens / (dres.prefill_ms * 1e-3)) : 0.0;
            fprintf(stderr,
                    "tripi-cli: detect label=%s p_human=%.4f tokens=%d prefill=%.1fms (%.1f tok/s) head=%.1fms\n",
                    dres.label, dres.p_human, dres.n_tokens, dres.prefill_ms, pp_tps, dres.head_ms);
        }
        tripi_detect_close(det);
        free(prompt_owned);
        tripi_engine_destroy(eng);
        return 0;
    }

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);

    if (!recall_corpus_stats_cli_set) {
        const char *env_rcs = getenv("TRIPI_RECALL_CORPUS_STATS");
        if (env_rcs && (strcmp(env_rcs, "1") == 0 || strcasecmp(env_rcs, "true") == 0 ||
                        strcasecmp(env_rcs, "on") == 0)) {
            recall_corpus_stats = true;
        }
    }
    if (!recall_bm25_cli_set) {
        const char *env_bm25 = getenv("TRIPI_RECALL_BM25");
        if (env_bm25 && (strcmp(env_bm25, "1") == 0 || strcasecmp(env_bm25, "true") == 0 ||
                         strcasecmp(env_bm25, "on") == 0)) {
            recall_bm25 = true;
        }
    }

    TriPiRecallStore *rs = NULL;
    char *mm_recall_merged = NULL;
    if ((recall_dir && recall_dir[0]) || (index_dir && index_dir[0])) {
        char auto_rdb[1100];
        const char *eff_rdb = recall_dir;
        int init_edim = 0;
        if (index_dir && index_dir[0] && (!eff_rdb || !eff_rdb[0])) {
            char clean_idx[1024];
            snprintf(clean_idx, sizeof(clean_idx), "%s", index_dir);
            size_t il = strlen(clean_idx);
            while (il > 1u && clean_idx[il - 1u] == '/') clean_idx[--il] = '\0';
            snprintf(auto_rdb, sizeof(auto_rdb), "%s/.tripi-recall", clean_idx);
            eff_rdb = auto_rdb;
            init_edim = 128;
        }
        rs = tripi_recall_store_open_ex(eff_rdb, NULL, NULL, false, init_edim, NULL);
        if (rs) {
            if (recall_corpus_stats) {
                if (tripi_recall_store_set_corpus_stats(rs, true) != 0) {
                    fprintf(stderr, "[tripi-cli] warning: --recall-corpus-stats unavailable in loaded libtripi_recall\n");
                }
            }
            if (recall_bm25) {
                if (tripi_recall_store_set_bm25(rs, true) != 0) {
                    fprintf(stderr, "[tripi-cli] warning: --recall-bm25 unavailable (requires MongrelDB 0.71.0+ store with bm25_idx)\n");
                }
            }
            if (index_dir && index_dir[0]) {
                TriPiRecallIndexStats ist;
                (void)tripi_recall_store_index_path(rs, index_dir, tok, tripi_engine_pld(eng),
                                                    1200, 200, 1024u * 1024u, true, true, false, &ist);
            }
            if (image_path || video_path) {
                /* Multimodal CLI queries recall against the text prompt before constructing media parts */
                int32_t *base_ids = NULL;
                int32_t base_toks = tripi_tok_encode(tok, prompt, prompt_len, add_bos, true, &base_ids);
                free(base_ids);
                if (base_toks < 1) base_toks = (int32_t)(prompt_len / 4u + 1u);
                int32_t max_prompt_toks = 0;
                size_t dyn_max_chars = 0u;
                int32_t avail_toks = tripi_recall_compute_budget(
                    info.tmax, info.effective_context_window, base_toks, gp.max_new,
                    &max_prompt_toks, &dyn_max_chars);
                if (avail_toks > 0 && dyn_max_chars > 0u) {
                    bool mm_handled_stats = false;
                    char rs_csv[512] = {0};
                    if (recall_corpus_stats && tripi_recall_store_corpus_stats_enabled(rs)) {
                        size_t stats_k = 10u;
                        if (tripi_recall_query_wants_corpus_stats(prompt, prompt_len, &stats_k)) {
                            TriPiRecallCorpusStatsResult cstats;
                            memset(&cstats, 0, sizeof(cstats));
                            if (tripi_recall_store_query_corpus_stats(
                                    rs, NULL, stats_k, false, true, 2u, &cstats) == 0 &&
                                cstats.count > 0u) {
                                size_t mlen = 0u;
                                if (tripi_recall_pack_corpus_stats_turn(
                                        &cstats, prompt, prompt_len, dyn_max_chars, max_prompt_toks,
                                        NULL, NULL, &mm_recall_merged, &mlen,
                                        rs_csv, sizeof(rs_csv)) == 0 && mm_recall_merged) {
                                    prompt = mm_recall_merged;
                                    prompt_len = mlen;
                                    mm_handled_stats = true;
                                    if (!quiet) {
                                        fprintf(stderr,
                                                "[tripi-cli] recall corpus stats active "
                                                "(mode=%s, total_terms=%llu, distinct_terms=%llu)\n",
                                                TRIPI_RECALL_CORPUS_STATS_MODE,
                                                (unsigned long long)cstats.total_terms,
                                                (unsigned long long)cstats.distinct_terms);
                                    }
                                }
                            }
                            tripi_recall_corpus_stats_result_free(&cstats);
                        }
                    }
                    if (!mm_handled_stats) {
                        TriPiRecallHit *hits = NULL;
                        int nh = 0;
                        if (tripi_recall_store_query(rs, prompt, prompt_len, recall_top_k, true, &hits, &nh) == 0 && nh > 0) {
                            if (recall_min_sc <= 0.0 || hits[0].relevance_score >= recall_min_sc) {
                                size_t mlen = 0u;
                                if (tripi_recall_pack_user_turn_ex(rs, prompt, prompt_len, hits, nh,
                                                                   dyn_max_chars, max_prompt_toks,
                                                                   NULL, NULL, false,
                                                                   &mm_recall_merged, &mlen,
                                                                   rs_csv, sizeof(rs_csv)) == 0 &&
                                    mm_recall_merged) {
                                    prompt = mm_recall_merged;
                                    prompt_len = mlen;
                                    if (!quiet && rs_csv[0]) {
                                        fprintf(stderr, "[tripi-cli] recall sources: %s\n", rs_csv);
                                    }
                                }
                            }
                            tripi_recall_hits_free(hits, nh);
                        }
                    }
                }
                tripi_recall_store_close(rs);
                rs = NULL;
            }
        } else {
            fprintf(stderr, "[tripi-cli] warning: failed to open recall store at %s\n", eff_rdb ? eff_rdb : "");
        }
    }

    TriPiMmContext *mm = NULL;
    TriPiJson *jmsgs_mm = NULL;
    if (image_path || video_path) {
        if (!mmproj_path) {
            fprintf(stderr, "error: --image/--video requires --mmproj <path>\n");
            tripi_req_opts_destroy(&req_opts);
            free(mm_recall_merged);
            free(prompt_owned);
            tripi_engine_destroy(eng);
            return 2;
        }
        char merr[256] = {0};
        float vis_gpu_frac = (cfg.gpu_head_policy == TRIPI_POLICY_OFF) ? 0.0f : TRIPI_MM_VIS_GPU_FRAC_AUTO;
        mm = tripi_mm_open(mmproj_path, NULL, cfg.spv_dir,
                           use_vpu, "/dev/video0", cfg.n_threads > 0 ? cfg.n_threads : 8,
                           vis_gpu_frac, 1, vis_size, merr, sizeof(merr));
        if (!mm) {
            fprintf(stderr, "error: tripi_mm_open failed: %s\n", merr);
            tripi_req_opts_destroy(&req_opts);
            free(mm_recall_merged);
            free(prompt_owned);
            tripi_engine_destroy(eng);
            return 1;
        }
        if (no_vision_cache) {
            tripi_mm_set_vision_cache_enabled(mm, false);
        }
        TriPiJsonBuf mb;
        tripi_jb_init(&mb, 512);
        tripi_jb_puts(&mb, "[");
        if (system_prompt && system_prompt[0]) {
            tripi_jb_puts(&mb, "{\"role\":\"system\",\"content\":");
            tripi_jb_cstr(&mb, system_prompt);
            tripi_jb_puts(&mb, "},");
        }
        tripi_jb_puts(&mb, "{\"role\":\"user\",\"content\":[");
        if (image_path) {
            tripi_jb_puts(&mb, "{\"type\":\"image_url\",\"image_url\":{\"url\":");
            tripi_jb_cstr(&mb, image_path);
            tripi_jb_puts(&mb, "}},");
        }
        if (video_path) {
            tripi_jb_printf(&mb, "{\"type\":\"video_url\",\"max_frames\":%d,\"video_url\":{\"url\":", max_frames);
            tripi_jb_cstr(&mb, video_path);
            tripi_jb_puts(&mb, "}},");
        }
        tripi_jb_puts(&mb, "{\"type\":\"text\",\"text\":");
        tripi_jb_str(&mb, prompt, prompt_len);
        tripi_jb_puts(&mb, "}]}]");
        jmsgs_mm = tripi_json_parse(mb.buf, mb.len);
        tripi_jb_free(&mb);
        if (!jmsgs_mm) {
            fprintf(stderr, "error: failed to construct multimodal messages\n");
            tripi_req_opts_destroy(&req_opts);
            tripi_mm_close(mm);
            free(mm_recall_merged);
            free(prompt_owned);
            tripi_engine_destroy(eng);
            return 1;
        }
    }

    TriPiPromptModelCtx mctx;
    tripi_prompt_model_ctx_from_engine(eng, mm, cfg.gguf_path, tmpl_override, tool_parser, &mctx);
    mctx.default_add_bos   = add_bos;
    mctx.legacy_jinja_flag = legacy_jinja_flag;

    TriPiPromptRequest preq;
    tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_CLI);
    preq.is_chat              = use_chat || (jmsgs_mm != NULL);
    preq.raw                  = !preq.is_chat;
    preq.jmsgs                = jmsgs_mm;
    preq.raw_prompt           = prompt;
    preq.raw_prompt_len       = prompt_len;
    preq.system_prompt        = jmsgs_mm ? NULL : system_prompt;
    preq.system_prompt_len    = (!jmsgs_mm && system_prompt) ? strlen(system_prompt) : 0u;
    preq.template_override    = tmpl_override;
    preq.legacy_jinja_flag    = legacy_jinja_flag;
    preq.enable_thinking      = enable_think;
    preq.enable_thinking_explicit = true;
    preq.add_bos              = add_bos;
    preq.max_new              = gp.max_new;
    preq.tool_parser          = tool_parser;
    preq.tool_parser_explicit = tool_parser_explicit;
    preq.recall_store         = rs;
    preq.use_recall           = (rs != NULL);
    preq.use_recall_explicit  = (rs != NULL);
    preq.recall_top_k         = recall_top_k;
    preq.recall_min_score     = recall_min_sc;
    preq.recall_min_score_explicit = (recall_min_sc > 0.0);
    preq.recall_corpus_stats  = recall_corpus_stats;

    TriPiPromptPrepared prep;
    memset(&prep, 0, sizeof(prep));
    char prep_err[256] = {0};
    double t_tok0 = mono_sec();
    int prep_rc = tripi_prompt_prepare(&mctx, &preq, &prep, prep_err, sizeof(prep_err));
    double tok_us = (mono_sec() - t_tok0) * 1e6;

    if (rs) { tripi_recall_store_close(rs); rs = NULL; }
    tripi_json_free(jmsgs_mm);
    jmsgs_mm = NULL;
    free(mm_recall_merged);
    mm_recall_merged = NULL;

    if (prep_rc != 0) {
        fprintf(stderr, "error: prompt preparation failed: %s\n",
                prep_err[0] ? prep_err : "unknown error");
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_close(mm);
        free(prompt_owned);
        tripi_engine_destroy(eng);
        return 1;
    }
    if (prep.jinja_deprecation_notice && prep.jinja_notice[0]) {
        fprintf(stderr, "[tripi-cli] %s\n", prep.jinja_notice);
    } else if (legacy_jinja_flag && !preq.is_chat) {
        fprintf(stderr,
                "[tripi-cli] warning: --jinja is deprecated; use --chat --template jinja to opt into embedded Jinja2 rendering\n");
    }
    if (!quiet && prep.recall_injected && prep.recall_sources_csv[0]) {
        fprintf(stderr, "[tripi-cli] recall sources: %s\n", prep.recall_sources_csv);
    }
    if (!quiet && prep.recall_corpus_stats_used) {
        fprintf(stderr,
                "[tripi-cli] recall corpus stats active "
                "(mode=%s, distinct_from_llm_aggregation=true, total_terms=%llu, distinct_terms=%llu)\n",
                TRIPI_RECALL_CORPUS_STATS_MODE,
                (unsigned long long)prep.recall_corpus_total_terms,
                (unsigned long long)prep.recall_corpus_distinct_terms);
    }

    tripi_prompt_apply_to_gen_params(&prep, &gp);

    if (cfg.n_loras > 0) {
        for (int i = 0; i < cfg.n_loras; i++) {
            if (cfg.lora_paths[i] && cfg.lora_paths[i][0]) {
                if (tripi_req_opts_add_adapter(&req_opts, cfg.lora_paths[i], cfg.lora_scales[i]) != 0) {
                    fprintf(stderr, "error: failed to lower --lora adapter into request options\n");
                    tripi_req_opts_destroy(&req_opts);
                    tripi_prompt_prepared_free(&prep);
                    tripi_mm_close(mm);
                    free(prompt_owned);
                    tripi_engine_destroy(eng);
                    return 1;
                }
            }
        }
    } else if (cfg.lora_path && cfg.lora_path[0]) {
        if (tripi_req_opts_add_adapter(&req_opts, cfg.lora_path, cfg.lora_scale) != 0) {
            fprintf(stderr, "error: failed to lower --lora adapter into request options\n");
            tripi_req_opts_destroy(&req_opts);
            tripi_prompt_prepared_free(&prep);
            tripi_mm_close(mm);
            free(prompt_owned);
            tripi_engine_destroy(eng);
            return 1;
        }
    }
    if (tripi_prompt_apply_to_req_opts(&prep, &req_opts) != 0) {
        fprintf(stderr, "error: invalid --template renderer identifier\n");
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_close(mm);
        free(prompt_owned);
        tripi_engine_destroy(eng);
        return 2;
    }
    TriPiGenCompatError cerr;
    memset(&cerr, 0, sizeof(cerr));
    if (tripi_gen_compat_validate_request(&info, &gp, &req_opts,
                                          explicit_mtp_on, explicit_pld_on,
                                          explicit_drafter_on, explicit_eagle3_on,
                                          gp.stop_strings, gp.n_stop_strings,
                                          NULL, &cerr) != 0) {
        fprintf(stderr, "error: invalid request option (%s): %s\n",
                cerr.param[0] ? cerr.param : "request",
                cerr.message[0] ? cerr.message : "validation failed");
        tripi_req_opts_destroy(&req_opts);
        tripi_prompt_prepared_free(&prep);
        tripi_mm_close(mm);
        free(prompt_owned);
        tripi_engine_destroy(eng);
        return 2;
    }

    CliStreamCtx sctx;
    sctx.quiet  = quiet || do_bench;
    sctx.stream = stdout;

    CliLogprobCollector lp_col;
    memset(&lp_col, 0, sizeof(lp_col));
    bool want_logprobs = req_opts.logprobs;
    if (want_logprobs) {
        req_opts.logprob_sink      = cli_logprob_sink;
        req_opts.logprob_sink_user = &lp_col;
    }

    int32_t *gen_ids = NULL;
    int n_gen = 0;
    TriPiGenStats st;
    memset(&st, 0, sizeof(st));
    int mrope_rc = 0;
    if (prep.has_mrope) {
        if (!prep.prompt_mrope_pos || prep.n_prompt <= 0) {
            mrope_rc = -1;
        } else {
            mrope_rc = tripi_engine_set_mrope(eng, prep.prompt_mrope_pos, prep.n_prompt,
                                              prep.prompt_mrope_delta, prep.prompt_mrope_sec);
        }
        if (mrope_rc != 0) {
            fprintf(stderr, "error: failed to install Canvas M-RoPE positions on engine (rc=%d)\n", mrope_rc);
        }
    }
    int rc = (mrope_rc != 0)
        ? mrope_rc
        : (prep.prompt_embeds
            ? tripi_engine_generate_embeds_opts(eng, prep.prompt_ids, prep.prompt_embeds, prep.n_prompt,
                                                &gp, &req_opts, cli_token_cb, &sctx,
                                                &gen_ids, &n_gen, &st)
            : tripi_engine_generate_ids_opts(eng, prep.prompt_ids, prep.n_prompt,
                                             &gp, &req_opts, cli_token_cb, &sctx,
                                             &gen_ids, &n_gen, &st));
    if (prep.has_mrope) tripi_engine_clear_mrope(eng);
    tripi_req_opts_destroy(&req_opts);
    if (lp_col.oom && rc == 0) rc = -1;
    tripi_engine_info(eng, &info);
    int eff_pf_threads = 0, eff_dec_threads = 0;
    tripi_engine_get_phase_threads(eng, &eff_pf_threads, &eff_dec_threads);
    double total_s = mono_sec() - t_total0;
    double rss_mib = 0.0, hwm_mib = 0.0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);

    if (rc != 0) {
        fprintf(stderr, "error: tripi_engine_generate_ids returned %d\n", rc);
    } else if (do_bench) {
        size_t out_text_len = 0;
        char *out_text = tripi_tok_decode(tok, gen_ids, n_gen, true, &out_text_len);

        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 2048);
        tripi_jb_puts(&jb, "{\"arch\":");
        tripi_jb_cstr(&jb, info.arch);
        tripi_jb_printf(&jb,
            ",\"family\":%d,\"load_ms\":%.3f,\"tok_us\":%.3f"
            ",\"load_stages\":{\"gguf_open_ms\":%.2f,\"tok_init_ms\":%.2f,\"pack_cache_open_ms\":%.2f"
            ",\"weight_pack_ms\":%.2f,\"madvise_ms\":%.2f,\"npu_validate_ms\":%.2f,\"npu_open_ms\":%.2f"
            ",\"npu_gm_preload_ms\":%.2f,\"drafter_open_ms\":%.2f,\"gpu_head_open_ms\":%.2f,\"pack_cache_hit\":%s}"
            ",\"prompt_tokens\":%d,\"generated_tokens\":%d"
            ",\"prefill_s\":%.6f,\"decode_s\":%.6f,\"total_s\":%.6f"
            ",\"pp_tps\":%.3f,\"decode_tps\":%.3f,\"ttft_ms\":%.3f"
            ",\"itl_p50_ms\":%.3f,\"itl_p95_ms\":%.3f,\"itl_p99_ms\":%.3f"
            ",\"pass_p50_ms\":%.3f,\"pass_p95_ms\":%.3f,\"pass_p99_ms\":%.3f,\"pass_mean_ms\":%.3f,\"pass_toks_p50\":%.3f"
            ",\"passes\":%d,\"drafted\":%d,\"accepted\":%d"
            ",\"pld_l1_accepted\":%d,\"pld_l2_accepted\":%d,\"mtp_accepted\":%d"
            ",\"toks_per_pass\":%.4f,\"logical_mb_per_pass\":%.2f,\"logical_mb_per_tok\":%.2f,\"est_mb_per_tok\":%.2f"
            ",\"npu_jobs\":%llu,\"npu_fallbacks\":%llu,\"npu_exec_ms\":%.2f,\"npu_wait_ms\":%.2f,\"gpu_head_dispatches\":%llu"
            ",\"kv_mib\":%.3f,\"rss_mib\":%.2f,\"hwm_mib\":%.2f,\"npu_wbuf_mib\":%.2f,\"npu_dma_mib\":%.2f"
            ",\"prefill_threads\":%d,\"decode_threads\":%d"
            ",\"has_mtp\":%s,\"has_gpu_head\":%s,\"has_npu\":%s,\"finish_reason\":",
            (int)info.family, info.load_s * 1e3, tok_us,
            info.load_timers.gguf_open_ms, info.load_timers.tok_init_ms, info.load_timers.pack_cache_open_ms,
            info.load_timers.weight_pack_ms, info.load_timers.madvise_ms, info.load_timers.npu_validate_ms,
            info.load_timers.npu_open_ms, info.load_timers.npu_gm_preload_ms, info.load_timers.drafter_open_ms,
            info.load_timers.gpu_head_open_ms, info.load_timers.pack_cache_hit ? "true" : "false",
            st.prompt_tokens, st.generated_tokens,
            st.prefill_s, st.decode_s, total_s,
            st.pp_tps, st.decode_tps, st.ttft_ms,
            st.itl_p50_ms, st.itl_p95_ms, st.itl_p99_ms,
            st.pass_p50_ms, st.pass_p95_ms, st.pass_p99_ms, st.pass_mean_ms, st.pass_toks_p50,
            st.passes, st.drafted, st.accepted,
            st.pld_l1_accepted, st.pld_l2_accepted, st.mtp_accepted,
            st.toks_per_pass,
            st.logical_bytes_per_pass / (1024.0 * 1024.0),
            st.logical_bytes_per_tok / (1024.0 * 1024.0),
            st.est_active_bytes_per_tok / (1024.0 * 1024.0),
            (unsigned long long)st.npu_jobs_completed, (unsigned long long)st.npu_fallback_layers,
            st.npu_exec_s * 1e3, st.npu_exposed_wait_s * 1e3, (unsigned long long)st.gpu_head_dispatches,
            (double)info.kv_bytes / (1024.0 * 1024.0), rss_mib, hwm_mib,
            (double)st.npu_wbuf_bytes / (1024.0 * 1024.0), (double)st.npu_dma_bytes / (1024.0 * 1024.0),
            eff_pf_threads, eff_dec_threads,
            info.has_mtp ? "true" : "false",
            info.has_gpu_head ? "true" : "false",
            info.has_npu ? "true" : "false");
        tripi_jb_cstr(&jb, st.finish_reason);
        TriPiStreamStats ss;
        if (tripi_engine_stream_stats(eng, &ss)) {
            double avg_wait_inflight = ss.wait_cqe_samples > 0
                ? (double)ss.wait_cqe_inflight_sum / (double)ss.wait_cqe_samples : 0.0;
            double avg_qd = ss.qd_samples > 0
                ? (double)ss.qd_sum / (double)ss.qd_samples : 0.0;
            tripi_jb_printf(&jb,
                ",\"stream_stats\":{\"backend\":%d,\"uring_active\":%d,\"cache_hits\":%llu,\"cache_misses\":%llu"
                ",\"nvme_bytes_read\":%llu,\"nvme_read_ops\":%llu"
                ",\"io_stall_ms\":%.3f,\"foreground_io_wait_ms\":%.3f,\"foreground_io_wait_ns\":%llu"
                ",\"prefetch_issued\":%llu,\"prefetch_hits\":%llu,\"prefetch_ready_hits\":%llu"
                ",\"prefetch_inflight_hits\":%llu,\"prefetch_wasted\":%llu,\"quarantine_drops\":%llu"
                ",\"prefetch_requested_bytes\":%llu,\"prefetch_completed_bytes\":%llu"
                ",\"prefetch_useful_bytes\":%llu,\"prefetch_late_bytes\":%llu"
                ",\"prefetch_evicted_unused_bytes\":%llu,\"prefetch_residual_wait_ms\":%.3f"
                ",\"avg_qd\":%.3f,\"wait_cqe_avg_inflight\":%.3f,\"wait_cqe_samples\":%llu"
                ",\"demand_wakeups\":%llu,\"demand_prioritized\":%llu,\"prefetch_promoted\":%llu"
                ",\"checksum_errors\":%llu,\"io_errors\":%llu}",
                ss.active_backend, ss.uring_active,
                (unsigned long long)ss.cache_hits, (unsigned long long)ss.cache_misses,
                (unsigned long long)ss.nvme_bytes_read, (unsigned long long)ss.nvme_read_ops,
                (double)ss.io_stall_ns / 1e6, (double)ss.foreground_io_wait_ns / 1e6,
                (unsigned long long)ss.foreground_io_wait_ns,
                (unsigned long long)ss.prefetch_issued, (unsigned long long)ss.prefetch_hits,
                (unsigned long long)ss.prefetch_ready_hits, (unsigned long long)ss.prefetch_inflight_hits,
                (unsigned long long)ss.prefetch_wasted, (unsigned long long)ss.quarantine_drops,
                (unsigned long long)ss.prefetch_requested_bytes, (unsigned long long)ss.prefetch_completed_bytes,
                (unsigned long long)ss.prefetch_useful_bytes, (unsigned long long)ss.prefetch_late_bytes,
                (unsigned long long)ss.prefetch_evicted_unused_bytes,
                (double)ss.prefetch_residual_wait_ns / 1e6,
                avg_qd, avg_wait_inflight, (unsigned long long)ss.wait_cqe_samples,
                (unsigned long long)ss.demand_wakeups, (unsigned long long)ss.demand_prioritized,
                (unsigned long long)ss.prefetch_promoted,
                (unsigned long long)ss.checksum_errors, (unsigned long long)ss.io_errors);
        }
        tripi_jb_puts(&jb, ",\"text\":");
        tripi_jb_str(&jb, out_text ? out_text : "", out_text_len);
        if (tool_parser_explicit) {
            TriPiPromptParsedBlocks pb;
            memset(&pb, 0, sizeof(pb));
            (void)tripi_prompt_parse_output(&prep, out_text ? out_text : "", out_text_len, 1u, &pb);
            tripi_jb_puts(&jb, ",\"tool_parser\":");
            tripi_jb_cstr(&jb, tripi_tool_parser_mode_name(prep.resolved_tool_parser));
            if (pb.n_tool_calls > 0) {
                tripi_jb_puts(&jb, ",\"tool_calls\":[");
                for (int tc = 0; tc < pb.n_tool_calls; tc++) {
                    if (tc > 0) tripi_jb_putc(&jb, ',');
                    tripi_jb_puts(&jb, "{\"id\":");
                    tripi_jb_cstr(&jb, pb.tool_calls[tc].id ? pb.tool_calls[tc].id : "");
                    tripi_jb_puts(&jb, ",\"type\":\"function\",\"function\":{\"name\":");
                    tripi_jb_cstr(&jb, pb.tool_calls[tc].name ? pb.tool_calls[tc].name : "");
                    tripi_jb_puts(&jb, ",\"arguments\":");
                    tripi_jb_cstr(&jb, pb.tool_calls[tc].arguments ? pb.tool_calls[tc].arguments : "{}");
                    tripi_jb_puts(&jb, "}}");
                }
                tripi_jb_putc(&jb, ']');
            }
            tripi_prompt_parsed_blocks_free(&pb);
        }
        if (do_ids_json) {
            tripi_jb_puts(&jb, ",\"prompt_ids\":[");
            for (int i = 0; i < prep.n_prompt; i++) {
                tripi_jb_printf(&jb, "%s%d", (i > 0) ? "," : "", prep.prompt_ids[i]);
            }
            tripi_jb_puts(&jb, "],\"token_ids\":[");
            for (int i = 0; i < n_gen; i++) {
                tripi_jb_printf(&jb, "%s%d", (i > 0) ? "," : "", gen_ids[i]);
            }
            tripi_jb_puts(&jb, "]");
        }
        if (want_logprobs) {
            tripi_jb_puts(&jb, ",\"logprobs\":[");
            for (size_t li = 0; li < lp_col.count; li++) {
                const CliLogprobRec *r = &lp_col.items[li];
                if (li > 0u) tripi_jb_putc(&jb, ',');
                tripi_jb_printf(&jb, "{\"token_id\":%d,\"token\":", r->token_id);
                tripi_jb_str(&jb, r->bytes ? r->bytes : "", r->len);
                tripi_jb_puts(&jb, ",\"logprob\":");
                cli_jb_f32_or_null(&jb, r->logprob);
                tripi_jb_puts(&jb, ",\"draw_prob\":");
                cli_jb_f32_or_null(&jb, r->draw_prob);
                tripi_jb_puts(&jb, ",\"top_logprobs\":[");
                for (int32_t ak = 0; ak < r->n_alts; ak++) {
                    if (ak > 0) tripi_jb_putc(&jb, ',');
                    tripi_jb_printf(&jb, "{\"token_id\":%d,\"token\":", r->alts[ak].token_id);
                    tripi_jb_str(&jb, r->alts[ak].bytes ? r->alts[ak].bytes : "", r->alts[ak].len);
                    tripi_jb_puts(&jb, ",\"logprob\":");
                    cli_jb_f32_or_null(&jb, r->alts[ak].logprob);
                    tripi_jb_putc(&jb, '}');
                }
                tripi_jb_puts(&jb, "]}");
            }
            tripi_jb_putc(&jb, ']');
        }
        tripi_jb_puts(&jb, "}\n");
        fwrite(jb.buf, 1, jb.len, stdout);
        tripi_jb_free(&jb);
        free(out_text);
    } else if (!quiet) {
        fprintf(stdout, "\n");
        if (want_logprobs && lp_col.count > 0u) {
            fprintf(stderr, "[tripi-cli] logprobs (%zu tokens):\n", lp_col.count);
            for (size_t li = 0; li < lp_col.count; li++) {
                const CliLogprobRec *r = &lp_col.items[li];
                fprintf(stderr, "  [%zu] id=%d lp=%.4f draw_p=%.4f",
                        li, r->token_id, (double)r->logprob, (double)r->draw_prob);
                if (r->n_alts > 0) {
                    fprintf(stderr, " top=[");
                    for (int32_t ak = 0; ak < r->n_alts; ak++) {
                        fprintf(stderr, "%s%d:%.4f", (ak > 0) ? "," : "",
                                r->alts[ak].token_id, (double)r->alts[ak].logprob);
                    }
                    fprintf(stderr, "]");
                }
                fprintf(stderr, "\n");
            }
        }
        fprintf(stderr,
                "[tripi-cli] arch=%s load=%.1fms tok=%.0fus pp=%.2f tok/s (n=%d, ttft=%.1fms) "
                "dec=%.2f tok/s (n=%d, tau=%.2f) pf_t=%d dec_t=%d kv=%.1f MiB rss=%.1f MiB\n",
                info.arch, info.load_s * 1e3, tok_us, st.pp_tps, st.prompt_tokens, st.ttft_ms,
                st.decode_tps, st.generated_tokens, st.toks_per_pass,
                eff_pf_threads, eff_dec_threads,
                (double)info.kv_bytes / (1024.0 * 1024.0), rss_mib);
    }

    cli_lp_collector_free(&lp_col);
    free(gen_ids);
    tripi_prompt_prepared_free(&prep);
    tripi_mm_close(mm);
    free(prompt_owned);
    tripi_engine_destroy(eng);
    return (rc == 0) ? 0 : 1;
}
