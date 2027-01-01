/*
 * tripi_bench.c - Reproducible Isolated 4-Config Pure-C Benchmark Harness (Milestone 0B).
 *
 * Features:
 *   - Subprocess isolation (--child <target_id> via fork/exec) with strict exit-status checks
 *   - Non-repeating 512-token multi-topic prompt + optional 3-prompt (code/math/prose) GeoMean suite
 *   - Exact prompt_hash (SHA-256), real tokenization latency (zero extrapolation), matched baselines
 *   - Cleanly separated configs: cpu-plain, cpu-spec, accel-plain, accel-spec
 *   - Full telemetry: Cold TTFT, Warm median/mean/dispersion, ITL p50/p95/p99, NPU jobs/fallbacks/wait,
 *     GPU head dispatches, est MB/committed tok, deduplicated RSS + NPU WBUF + DMA, clocks & thermals
 */
#define _GNU_SOURCE

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "tripi_engine_c.h"
#include "tripi_phase_stats.h"
#include "tripi_anima.h"
#include "tripi_anima_dit.h"
#include "tripi_anima_npu.h"
#include "tripi_anima_vae.h"
#include "tripi_audio.h"
#include "tripi_bert_enc.h"
#include "tripi_detect.h"
#include "tripi_ideogram4.h"
#include "tripi_kokoro.h"
#include "tripi_lora_train.h"
#include "tripi_mm.h"
#include "tripi_png.h"
#include "tripi_pixel.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_pmu.h"
#include "tripi_recall_plan.h"
#include "tripi_rerank.h"
#include "tripi_scheduler.h"
#include "tripi_spec_study.h"
#include "tripi_tokenizer.h"
#include "tripi_v4.h"
#include "tripi_version.h"
#include "tripi_video_gen.h"
#include "tripi_wan21.h"
#include "tripi_whisper.h"

#define TRIPI_BENCH_MIN_RUNS 3

#ifndef TRIPI_GIT_REV
#define TRIPI_GIT_REV "unknown"
#endif
#ifndef TRIPI_BUILD_CFLAGS
#define TRIPI_BUILD_CFLAGS "unknown"
#endif

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool file_exists(const char *p) {
    struct stat st;
    return (p && p[0] && stat(p, &st) == 0 && S_ISREG(st.st_mode));
}

static bool path_exists(const char *p) {
    struct stat st;
    return (p && p[0] && stat(p, &st) == 0);
}

static int bench_clamp_runner_runs(const char *target_id, int requested_runs, int max_runs) {
    int n_runs = (requested_runs < TRIPI_BENCH_MIN_RUNS) ? TRIPI_BENCH_MIN_RUNS
                                                         : ((requested_runs > max_runs) ? max_runs : requested_runs);
    if (requested_runs > max_runs) {
        fprintf(stderr, "[bench] notice: %-28s clamping --runs %d -> %d (runner cap)\n",
                target_id, requested_runs, n_runs);
    }
    return n_runs;
}

static int write_file_atomic(const char *path, const void *buf, size_t len) {
    if (!path || !path[0]) {
        errno = EINVAL;
        return -1;
    }
    struct stat st;
    bool has_existing = (stat(path, &st) == 0);
    if (has_existing && !S_ISREG(st.st_mode)) {
        /* Non-regular target (e.g. /dev/null or FIFO): write directly with checked I/O. */
        FILE *f = fopen(path, "wb");
        if (!f) return -1;
        bool ok = (len == 0u || fwrite(buf, 1u, len, f) == len);
        int saved_err = ok ? 0 : errno;
        if (fclose(f) != 0) {
            if (ok) saved_err = errno;
            ok = false;
        }
        if (!ok) {
            errno = saved_err ? saved_err : EIO;
            return -1;
        }
        return 0;
    }

    size_t tmp_cap = strlen(path) + 16u;
    char *tmp_path = (char *)malloc(tmp_cap);
    if (!tmp_path) {
        errno = ENOMEM;
        return -1;
    }
    snprintf(tmp_path, tmp_cap, "%s.tmp.XXXXXX", path);
    int fd = mkstemp(tmp_path);
    if (fd < 0) {
        int saved_err = errno;
        free(tmp_path);
        errno = saved_err;
        return -1;
    }
    mode_t mode = has_existing ? (st.st_mode & 0777) : (mode_t)0644;
    if (fchmod(fd, mode) != 0) {
        /* Non-fatal on filesystems that disallow chmod */
    }
    FILE *f = fdopen(fd, "wb");
    if (!f) {
        int saved_err = errno;
        close(fd);
        unlink(tmp_path);
        free(tmp_path);
        errno = saved_err;
        return -1;
    }
    bool ok = (len == 0u || fwrite(buf, 1u, len, f) == len);
    int saved_err = ok ? 0 : errno;
    if (fclose(f) != 0) {
        if (ok) saved_err = errno;
        ok = false;
    }
    if (!ok) {
        unlink(tmp_path);
        free(tmp_path);
        errno = saved_err ? saved_err : EIO;
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        saved_err = errno;
        unlink(tmp_path);
        free(tmp_path);
        errno = saved_err;
        return -1;
    }
    free(tmp_path);
    return 0;
}

static void resolve_models_root(char *out, size_t cap) {
    const char *env = getenv("TRIPI_MODELS_DIR");
    if (env && env[0]) { snprintf(out, cap, "%s", env); return; }
    const char *home = getenv("HOME");
    snprintf(out, cap, "%s/ai_models", home ? home : ".");
}

static int read_sys_int(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int v = -1;
    if (fscanf(f, "%d", &v) != 1) v = -1;
    fclose(f);
    return v;
}

static void read_sys_str(const char *path, char *out, size_t cap, const char *fallback) {
    FILE *f = fopen(path, "r");
    if (!f) { snprintf(out, cap, "%s", fallback); return; }
    if (!fgets(out, (int)cap, f)) { fclose(f); snprintf(out, cap, "%s", fallback); return; }
    fclose(f);
    size_t n = strlen(out);
    while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r' || out[n - 1] == ' ')) out[--n] = '\0';
    if (n == 0) snprintf(out, cap, "%s", fallback);
}

static void run_cmd_oneline(const char *cmd, char *out, size_t cap, const char *fallback) {
    FILE *p = popen(cmd, "r");
    if (!p) { snprintf(out, cap, "%s", fallback); return; }
    size_t pos = 0;
    char line[256];
    while (fgets(line, sizeof(line), p) && pos + 4 < cap) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (l == 0) continue;
        if (pos > 0 && pos + 3 < cap) { out[pos++] = ';'; out[pos++] = ' '; }
        size_t avail = cap - 1 - pos;
        size_t cp = (l < avail) ? l : avail;
        memcpy(out + pos, line, cp);
        pos += cp;
    }
    pclose(p);
    out[pos] = '\0';
    if (pos == 0) snprintf(out, cap, "%s", fallback);
}

static void hash_path_and_size(const char *path, uint64_t *out_bytes, char out_hash[TRIPI_SHA256_HEX]) {
    *out_bytes = 0;
    out_hash[0] = '\0';
    if (!path || !path[0]) return;
    struct stat st;
    if (stat(path, &st) != 0) return;
    if (S_ISREG(st.st_mode)) {
        *out_bytes = (uint64_t)st.st_size;
        (void)tripi_sha256_file_fast(path, out_hash);
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return;
        uint64_t total = 0;
        TriPiSha256 ctx;
        tripi_sha256_init(&ctx);
        struct dirent *de;
        char first_weight[1024] = "";
        while ((de = readdir(d)) != NULL) {
            if (de->d_name[0] == '.') continue;
            char child[1024];
            snprintf(child, sizeof(child), "%s/%s", path, de->d_name);
            struct stat cst;
            if (stat(child, &cst) == 0 && S_ISREG(cst.st_mode)) {
                total += (uint64_t)cst.st_size;
                tripi_sha256_update(&ctx, de->d_name, strlen(de->d_name));
                uint64_t sz = (uint64_t)cst.st_size;
                tripi_sha256_update(&ctx, &sz, sizeof(sz));
                if (!first_weight[0] && (strstr(de->d_name, ".safetensors") || strstr(de->d_name, ".gguf") || strstr(de->d_name, ".bin"))) {
                    snprintf(first_weight, sizeof(first_weight), "%s", child);
                }
            }
        }
        closedir(d);
        if (first_weight[0]) {
            char fh[TRIPI_SHA256_HEX];
            if (tripi_sha256_file_fast(first_weight, fh) == 0) tripi_sha256_update(&ctx, fh, 64);
        }
        uint8_t dig[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&ctx, dig);
        tripi_sha256_hex(dig, out_hash);
        *out_bytes = total;
    }
}

static void emit_provenance_json(TriPiJsonBuf *jb, bool geomean, const TriPiPmuCaps *caps) {
    struct utsname u;
    char kernel[256] = "unknown";
    if (uname(&u) == 0) {
        snprintf(kernel, sizeof(kernel), "%s %s %s", u.sysname, u.release, u.machine);
    }
    char gov[64], perf_st[512], mesa_ver[128];
    read_sys_str("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor", gov, sizeof(gov), "unknown");
    if (file_exists("scripts/perf_mode.sh")) {
        run_cmd_oneline("bash scripts/perf_mode.sh status 2>/dev/null", perf_st, sizeof(perf_st), "unknown");
    } else {
        snprintf(perf_st, sizeof(perf_st), "unavailable");
    }
    run_cmd_oneline("dpkg-query -W -f='${Version}' mesa-vulkan-drivers 2>/dev/null", mesa_ver, sizeof(mesa_ver), "unknown");
    bool aipu_loaded = path_exists("/sys/module/aipu");

    tripi_jb_puts(jb, "\"provenance\":{\"version\":");
    tripi_jb_cstr(jb, TRIPI_VERSION);
    tripi_jb_puts(jb, ",\"git_rev\":");
    tripi_jb_cstr(jb, TRIPI_GIT_REV);
    tripi_jb_puts(jb, ",\"compiler\":");
    tripi_jb_cstr(jb, __VERSION__);
    tripi_jb_puts(jb, ",\"cflags\":");
    tripi_jb_cstr(jb, TRIPI_BUILD_CFLAGS);
    tripi_jb_puts(jb, ",\"kernel\":");
    tripi_jb_cstr(jb, kernel);
    tripi_jb_puts(jb, ",\"governor\":");
    tripi_jb_cstr(jb, gov);
    tripi_jb_puts(jb, ",\"perf_mode\":");
    tripi_jb_cstr(jb, perf_st);
    tripi_jb_puts(jb, ",\"mesa_version\":");
    tripi_jb_cstr(jb, mesa_ver);
    tripi_jb_printf(jb, ",\"aipu_loaded\":%s,\"pmu_caps\":", aipu_loaded ? "true" : "false");
    tripi_jb_cstr(jb, caps ? caps->scope : "unprobed");
    tripi_jb_puts(jb, ",\"prompt_ids\":");
    if (geomean) tripi_jb_puts(jb, "[\"diverse_512\",\"gm_prose\",\"gm_code\",\"gm_math\"]");
    else         tripi_jb_puts(jb, "[\"diverse_512\"]");
    tripi_jb_puts(jb, "}");
}

static void sample_board_telemetry(int *cpu0_mhz, int *gpu_mhz, double *soc_temp_c) {
    int c0 = read_sys_int("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq");
    *cpu0_mhz = (c0 > 0) ? (c0 / 1000) : 0;
    int g0 = read_sys_int("/sys/class/devfreq/15000000.gpu/cur_freq");
    *gpu_mhz = (g0 > 0) ? (g0 / 1000000) : 0;
    int t_max = 0;
    for (int z = 0; z < 8; z++) {
        char p[96];
        snprintf(p, sizeof(p), "/sys/class/thermal/thermal_zone%d/temp", z);
        int tv = read_sys_int(p);
        if (tv > t_max) t_max = tv;
    }
    if (t_max <= 0) {
        for (int h = 0; h < 6; h++) {
            char p[96];
            snprintf(p, sizeof(p), "/sys/class/hwmon/hwmon%d/temp1_input", h);
            int tv = read_sys_int(p);
            if (tv > t_max) t_max = tv;
        }
    }
    *soc_temp_c = (t_max > 0) ? ((double)t_max / 1000.0) : 0.0;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static double median_dbl(const double *arr, int n) {
    if (n <= 0) return 0.0;
    double tmp[64];
    int m = (n < 64) ? n : 64;
    memcpy(tmp, arr, (size_t)m * sizeof(double));
    qsort(tmp, (size_t)m, sizeof(double), cmp_dbl);
    return (m & 1) ? tmp[m / 2] : 0.5 * (tmp[m / 2 - 1] + tmp[m / 2]);
}

/* Diverse non-repeating multi-topic ~560-token technical text */
static const char *PROMPT_DIVERSE =
    "You are reviewing a systems architecture specification for a heterogeneous ARMv9.2 edge inference "
    "engine targeting a twelve-core SoC with eight Cortex-A720 performance cores, four Cortex-A520 "
    "efficiency cores, a ten-core Vulkan 1.4 GPU, a dedicated neural processing unit equipped with four "
    "megabytes of on-chip global memory SRAM, a hardware video decoder, and thirty-two gigabytes of "
    "unified LPDDR5-6400 memory delivering roughly seventy gigabytes per second of sustained empirical "
    "bandwidth.\n\n"
    "In sparse Mixture-of-Experts language models, prompt prefill and autoregressive token decode operate "
    "in distinct hardware regimes. During single-stream decode, latency is bound by DRAM bandwidth: each "
    "generated token touches only a small fraction of routed experts together with shared feed-forward "
    "layers, attention projections, RMS normalization weights, and the output vocabulary projection. "
    "Minimizing effective bytes transferred per committed token through quantized layouts, cache-friendly "
    "row tiling, and verified speculative decoding directly controls steady-state token rate.\n\n"
    "During prompt prefill across hundreds or thousands of input tokens, grouping token activations by "
    "selected expert transforms scattered vector lookups into dense batched matrix multiplications. When "
    "the neural accelerator executes a calibrated partition of routed experts concurrently with multi-threaded "
    "Cortex-A720 execution of the remaining experts and shared layers, wall-clock layer latency follows the "
    "slower branch rather than the sum of both branches, provided shared bus contention stays bounded and "
    "descriptor staging avoids dynamic heap allocations.\n\n"
    "Memory accounting on unified-memory boards must track host anonymous allocations, file-backed model "
    "pages, unmapped DMA weight buffers, contiguous memory allocator reservations, Vulkan device buffers, "
    "and KV cache state without double-counting shared imports. Quantizing KV caches to 8-bit blocks or "
    "using an explicit bounded ring buffer with fixed attention sinks keeps long-context sessions within "
    "budget, while an efficiency-core retrieval index supplies out-of-window exact substring and sparse "
    "BM25 matches.\n\n"
    "Every speculative path, quantization kernel, and accelerator partition must satisfy strict numerical "
    "and transactional invariants before becoming default behavior. Failed submissions or uncertain DMA "
    "waits must quarantine the accelerator cleanly instead of reusing active buffers or leaking stale "
    "hidden states into the sampler. Likewise, continuous batching schedulers must respect per-backend "
    "slot capacities, streaming exclusions, and per-client SSE backpressure limits.\n\n"
    "Provide a clear, structured engineering breakdown covering:\n"
    "1. Why prefill and decode hit different bottlenecks on unified LPDDR5 hardware.\n"
    "2. How balanced NPU and CPU partitioning hides layer latency without saturating shared memory.\n"
    "3. Concrete verification and failure-containment safeguards required before enabling auto-acceleration.\n"
    "4. How bounded KV rings and A520 retrieval cooperate across long-context coding sessions.\n";

static const char *PROMPT_GM_PROSE =
    "Explain how unified LPDDR5 memory bandwidth limits autoregressive token decode differently from "
    "prompt prefill on edge ARM64 SoCs, and why lossless speculative decoding raises decode throughput. "
    "Write a clear, multi-paragraph technical explanation.\n";

static const char *PROMPT_CODE =
    "Write a clean, allocation-free C11 ring buffer module for a single-producer, single-consumer "
    "telemetry channel with power-of-two capacity, acquire/release atomic head and tail indices, "
    "explicit wrap-around memcpy handling, and bounded non-blocking push/pop helpers. Explain why "
    "memory_order_acquire on the opposite index and memory_order_release on the local index are "
    "sufficient on ARM64 weakly-ordered memory without requiring full seq_cst barriers.\n";

static const char *PROMPT_MATH =
    "A Mixture-of-Experts transformer has 28 layers: layer 0 is dense and layers 1 through 27 each have "
    "160 experts with top-16 routing plus 1 shared expert. At 70 GB/s sustained memory bandwidth, suppose "
    "each decode token reads 1.64 GB of weights on average. Derive the theoretical decode ceiling in "
    "tokens per second, and compute the effective speedup if speculative drafting achieves an average "
    "acceptance length of tau = 1.65 tokens per pass with 18% verification overhead per pass.\n";

typedef struct {
    const char *id;
    const char *config_class;  /* cpu-plain | cpu-spec | accel-plain | accel-spec */
    const char *rel_gguf;
    const char *rel_npu;
    const char *rel_eagle3;
    const char *rel_drafter;
    int         n_threads;
    int         tmax;
    int         kv_type;       /* 0=f16, 1=q8_0 */
    float       gpu_head_frac;
    int         split_e;
    bool        use_mtp;
    bool        use_pld;
    bool        use_eagle3;
    bool        stream_mode;
    double      cache_gib;
    int         prefetch_mode;
    int         ple_cache_mib;
    int         n_decode;
    int         drafter_k;
    int         flung_steps;
    const char *rel_draft_heads;
    const char *rel_lora;
    const char *rel_detect_heads;
    int         batch;          /* 0/1 = single request; >1 = B concurrent requests through the
                                 * multi-request batch path (pixellm: run_pixellm_batch_once,
                                 * everything else: TriPiScheduler generic batch path) */
    bool        gpu_shared;     /* W3a/W5b: enable Mali-G720 M=1-only shared-expert offload */
    const char *rel_mmproj;     /* Non-NULL: multimodal vision benchmark target (mmproj GGUF) */
    float       vis_gpu_frac;   /* Mali-G720 ViT offload fraction (0.0f = CPU-only, e.g. 0.24f) */
    bool        optional_staged;/* Skip quietly without counting toward skipped_targets if unstaged and !filter */
    const char *bench_note;     /* Optional transparency note (e.g. opt-in comparison track that regresses vs plain) */
} BenchTarget;

/* Build an exact n_target-token prompt without underflow; measure real tokenization latency on exact text */
static int32_t *make_exact_prompt(const TriPiTokenizer *tok, const char *base_text,
                                  int n_target, double *out_tok_us, char out_hash[TRIPI_SHA256_HEX]) {
    size_t blen = strlen(base_text);
    size_t cap = blen * 4u + 256u;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t pos = 0;
    int32_t *ids = NULL;
    int32_t got = 0;

    for (int rep = 0; rep < 32; rep++) {
        if (pos + blen + 64u >= cap) {
            cap = (pos + blen + 64u) * 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); free(ids); return NULL; }
            buf = nb;
        }
        memcpy(buf + pos, base_text, blen);
        pos += blen;
        buf[pos] = '\0';
        free(ids);
        ids = NULL;
        got = tripi_tok_encode(tok, buf, pos, -1, true, &ids);
        if (got >= n_target) break;
    }
    free(buf);
    if (!ids || got < n_target) {
        free(ids);
        return NULL;
    }

    int32_t *exact = (int32_t *)malloc((size_t)n_target * sizeof(int32_t));
    if (!exact) { free(ids); return NULL; }
    memcpy(exact, ids, (size_t)n_target * sizeof(int32_t));
    free(ids);

    /* Measure real tokenization latency on the exact decoded n_target-token prompt */
    size_t dec_len = 0;
    char *dec_text = tripi_tok_decode(tok, exact, n_target, false, &dec_len);
    if (dec_text && dec_len > 0) {
        int32_t *re_ids = NULL;
        double t0 = mono_sec();
        (void)tripi_tok_encode(tok, dec_text, dec_len, -1, true, &re_ids);
        if (out_tok_us) *out_tok_us = (mono_sec() - t0) * 1e6;
        free(re_ids);
    } else if (out_tok_us) {
        *out_tok_us = 0.0;
    }
    free(dec_text);

    if (out_hash) tripi_sha256_bytes_hex(exact, (size_t)n_target * sizeof(int32_t), out_hash);
    return exact;
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
static const BenchTarget TARGETS[] = {
    /* 1. ERNIE-4.5-0.3B (tiny dense: 6T optimal) */
    { "ernie-4.5-0.3b-cpu-plain",     "cpu-plain",   "bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf",
      NULL, NULL, NULL, 6, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    /* 2. LFM2-8B-A1B */
    { "lfm2-8b-a1b-cpu-plain",        "cpu-plain",   "bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    /* 3. SmallThinker-21B-A3B */
    { "smallthinker-21b-cpu-plain",   "cpu-plain",   "bench_models/smallthinker-21b-a3b/SmallThinker-21B-A3B-Instruct.Q3_K_S.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    /* 4. MiniCPM5-15B-A2.5B (CPU vs Zhouyi V3 NPU split=64) */
    { "minicpm5-15b-cpu-plain",       "cpu-plain",   "bench_models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "minicpm5-15b-accel-plain",     "accel-plain", "bench_models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
      "minicpm5-15b-npu112", NULL, NULL, 8, 2048, 0, 0.0f, 64, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "minicpm5-15b-accel-spec",      "accel-spec",  "bench_models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
      "minicpm5-15b-npu112", NULL, NULL, 8, 2048, 0, 0.0f, 64, false, true,  false, false, 0.0, 0, 0, 128, 0, 0, NULL,
      NULL, NULL, 0, false, NULL, 0.0f, false,
      "opt-in comparison track: PLD slightly trails accel-plain on non-repeating diverse_512 (default: accel-plain)" },
    /* 5. Qwen3-30B-A3B (CPU plain, CPU+DSpark opt-in comparison) */
    { "qwen3-30b-a3b-cpu-plain",      "cpu-plain",   "bench_models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "qwen3-30b-a3b-cpu-spec",       "cpu-spec",    "bench_models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf",
      NULL, NULL, "drafters/qwen3-30b-dspark", 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL,
      NULL, NULL, 0, false, NULL, 0.0f, false,
      "opt-in comparison track: DSpark regresses vs cpu-plain on diverse_512 (13.17 vs 17.45 tok/s; default: cpu-plain)" },
    /* 6. Qwen3.5-35B-A3B (CPU plain, CPU+DSpark opt-in, NPU plain, NPU+DSpark opt-in) */
    { "qwen3.5-35b-a3b-cpu-plain",    "cpu-plain",   "bench_models/qwen3.5-35b-a3b/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "qwen3.5-35b-a3b-cpu-spec",     "cpu-spec",    "bench_models/qwen3.5-35b-a3b/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
      NULL, NULL, "drafters/qwen35-35b-dspark", 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL,
      NULL, NULL, 0, false, NULL, 0.0f, false,
      "opt-in comparison track: DSpark regresses vs cpu-plain on diverse_512 (15.55 vs 17.34 tok/s; default: cpu-plain)" },
    { "qwen3.5-35b-a3b-accel-plain",  "accel-plain", "bench_models/qwen3.5-35b-a3b/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
      "qwen35-35b-a3b-npu", NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "qwen3.5-35b-a3b-accel-spec",   "accel-spec",  "bench_models/qwen3.5-35b-a3b/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
      "qwen35-35b-a3b-npu", NULL, "drafters/qwen35-35b-dspark", 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL,
      NULL, NULL, 0, false, NULL, 0.0f, false,
      "opt-in comparison track: NPU+DSpark regresses vs plain on diverse_512 (14.97 vs 17.05 tok/s; default: cpu-plain/accel-plain)" },
    { "qwen3.5-35b-a3b-gpu-shared-m1", "accel-plain", "bench_models/qwen3.5-35b-a3b/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL, NULL, NULL, 0, true },
    /* 7. Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (with 64 MiB resident PLE cache + MTP + NPU) */
    { "qwen4-35b-rco-cpu-plain",      "cpu-plain",   "bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 64, 128, 0, 0, NULL },
    { "qwen4-35b-rco-cpu-spec",       "cpu-spec",    "bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, true,  true,  false, false, 0.0, 0, 64, 128, 0, 0, NULL },
    { "qwen4-35b-rco-accel-plain",    "accel-plain", "bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
      "qwen4-gsq-rco-npu", NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 64, 128, 0, 0, NULL },
    { "qwen4-35b-rco-accel-spec",     "accel-spec",  "bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
      "qwen4-gsq-rco-npu", NULL, NULL, 8, 2048, 1, 0.0f, 0, true,  true,  false, false, 0.0, 0, 64, 128, 0, 0, NULL,
      NULL, NULL, 0, false, NULL, 0.0f, false,
      "opt-in comparison track: NPU+MTP+PLD regresses on diverse_512 vs cpu-spec (11.61 vs 17.17 tok/s; default: cpu-spec)" },
    { "qwen4-35b-rco-gpu-shared-m1",  "accel-plain", "bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 64, 128, 0, 0, NULL, NULL, NULL, 0, true },
    /* 8. Qwen4-35B-A3B UD-IQ2_S */
    { "qwen4-35b-iq2s-cpu-plain",     "cpu-plain",   "bench_models/qwen4-35b-a3b-iq2s/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 64, 128, 0, 0, NULL },
    { "qwen4-35b-iq2s-accel-spec",    "accel-spec",  "bench_models/qwen4-35b-a3b-iq2s/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
      "qwen4-35b-a3b-iq2s-npu160", NULL, NULL, 8, 2048, 1, 0.0f, 0, true,  true,  false, false, 0.0, 0, 64, 128, 0, 0, NULL },
    /* 9. Qwen4-35B-A3B UD-IQ4_NL */
    { "qwen4-35b-iq4nl-cpu-plain",    "cpu-plain",   "bench_models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 64, 128, 0, 0, NULL },
    { "qwen4-35b-iq4nl-accel-spec",   "accel-spec",  "bench_models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
      "qwen4-35b-a3b-iq4nl-npu112", NULL, NULL, 8, 2048, 1, 0.0f, 0, true,  true,  false, false, 0.0, 0, 64, 128, 0, 0, NULL },
    /* 10. Qwen3.8-27B Dense (CPU vs 3-way NPU q4t + GPU head + DFlash2) */
    { "qwen3.8-27b-cpu-plain",        "cpu-plain",   "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "qwen3.8-27b-cpu-spec",         "cpu-spec",    "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
      NULL, NULL, "qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "qwen3.8-27b-accel-plain",      "accel-plain", "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
      "qwen3.8-27b-npu-q4t", NULL, NULL, 7, 2048, 0, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "qwen3.8-27b-accel-spec",       "accel-spec",  "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
      "qwen3.8-27b-npu-q4t", NULL, "qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 7, 2048, 0, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    /* 10a. Qwen3.8-27B Dense multi-request batch B=4/8 (TriPiScheduler generic batch path, CPU fallback) */
    { "qwen3.8-27b-cpu-batch4",       "cpu-batch4",  "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL, NULL, NULL, 4 },
    { "qwen3.8-27b-cpu-batch8",       "cpu-batch8",  "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL, NULL, NULL, 8 },
    /* 10a. Qwen3.8-27B Dense multi-request batch B=4/8 (TriPiScheduler generic batch path, 3-way NPU q4t dense-27B batch forward + GPU head) */
    { "qwen3.8-27b-accel-batch4",     "accel-batch4", "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
      "qwen3.8-27b-npu-q4t", NULL, NULL, 7, 2048, 0, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL, NULL, NULL, 4 },
    { "qwen3.8-27b-accel-batch8",     "accel-batch8", "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
      "qwen3.8-27b-npu-q4t", NULL, NULL, 7, 2048, 0, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL, NULL, NULL, 8 },
    /* 10b. Sabi-Noema-1.5 27B LoopRes R=2 (96 effective layers, Qwen3.8-27B + DFlash2) */
    { "sabi-noema-1.5-cpu-plain",     "cpu-plain",   "sabi-noema-1.5/sabi-noema-1.5-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "sabi-noema-1.5-cpu-spec",      "cpu-spec",    "sabi-noema-1.5/sabi-noema-1.5-Q4_K_M.gguf",
      NULL, NULL, "qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "sabi-noema-1.5-accel-plain",   "accel-plain", "sabi-noema-1.5/sabi-noema-1.5-Q4_K_M.gguf",
      "sabi-noema-1.5-npu-q4t", NULL, NULL, 7, 2048, 0, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "sabi-noema-1.5-accel-spec",    "accel-spec",  "sabi-noema-1.5/sabi-noema-1.5-Q4_K_M.gguf",
      "sabi-noema-1.5-npu-q4t", NULL, "qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 7, 2048, 0, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    /* 11. Ternary-Bonsai-2.5-27B Dense (CPU vs NPU tern + MTP + DFlash2) */
    { "bonsai-27b-cpu-plain",         "cpu-plain",   "ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "bonsai-27b-cpu-spec",          "cpu-spec",    "ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, true,  false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "bonsai-27b-cpu-dflash2",       "cpu-spec",    "ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
      NULL, NULL, "qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "bonsai-27b-accel-plain",       "accel-plain", "ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
      "bonsai25-27b-npu-tern-v3", NULL, NULL, 7, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "bonsai-27b-accel-spec",        "accel-spec",  "ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
      "bonsai25-27b-npu-tern-v3", NULL, NULL, 7, 2048, 0, 0.0f, 0, true,  false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "bonsai-27b-accel-dflash2",     "accel-spec",  "ternary-bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
      "bonsai25-27b-npu-tern-v3", NULL, "qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 7, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    /* 11b. Loyal 6GB 27B Ternary TQ1_0 + explicit-post Hadamard (CPU vs NPU tern + DFlash2) */
    { "loyal-6gb-cpu-plain",          "cpu-plain",   "loyal-6gb/loyal-6gb.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "loyal-6gb-cpu-spec",           "cpu-spec",    "loyal-6gb/loyal-6gb.gguf",
      NULL, NULL, "qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "loyal-6gb-accel-plain",        "accel-plain", "loyal-6gb/loyal-6gb.gguf",
      "loyal-6gb-npu-tern", NULL, NULL, 7, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "loyal-6gb-accel-spec",         "accel-spec",  "loyal-6gb/loyal-6gb.gguf",
      "loyal-6gb-npu-tern", NULL, "qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 7, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    /* 12. Gemma-4 E2B 4-Complex Hetero (fast / balanced / lossless x plain & DSpark) */
    { "gemma4-fast-accel-plain",      "accel-plain", "gemma-4/gemma-4-E2B-it-Q8_0.gguf",
      "gemma4-e2b-npu-q4t-hgsq0", NULL, NULL, 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "gemma4-fast-accel-spec",       "accel-spec",  "gemma-4/gemma-4-E2B-it-Q8_0.gguf",
      "gemma4-e2b-npu-q4t-hgsq0", NULL, "gemma-4/gemma-4-E2B-it-dspark-Q8_0.gguf", 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "gemma4-balanced-accel-plain",  "accel-plain", "gemma-4/gemma-4-E2B-it-Q8_0.gguf",
      "gemma4-e2b-npu-rco-v5", NULL, NULL, 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "gemma4-balanced-accel-spec",   "accel-spec",  "gemma-4/gemma-4-E2B-it-Q8_0.gguf",
      "gemma4-e2b-npu-rco-v5", NULL, "gemma-4/gemma-4-E2B-it-dspark-Q8_0.gguf", 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "gemma4-lossless-accel-plain",  "accel-plain", "gemma-4/gemma-4-E2B-it-Q8_0.gguf",
      "gemma4-e2b-npu", NULL, NULL, 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "gemma4-lossless-accel-spec",   "accel-spec",  "gemma-4/gemma-4-E2B-it-Q8_0.gguf",
      "gemma4-e2b-npu", NULL, "gemma-4/gemma-4-E2B-it-dspark-Q8_0.gguf", 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "gemma4-fast-accel-batch4",     "accel-batch4", "gemma-4/gemma-4-E2B-it-Q8_0.gguf",
      "gemma4-e2b-npu-q4t-hgsq0", NULL, NULL, 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL, NULL, NULL, 4, false },
    { "gemma4-balanced-accel-batch4", "accel-batch4", "gemma-4/gemma-4-E2B-it-Q8_0.gguf",
      "gemma4-e2b-npu-rco-v5", NULL, NULL, 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL, NULL, NULL, 4, false },
    /* 13. gpt-oss-120b MXFP4 (Tiered NVMe Streaming + Eagle3) */
    { "gpt-oss-120b-stream-plain",    "cpu-plain",   "streaming_models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, true,  14.0, 2, 0, 64, 0, 0, NULL },
    { "gpt-oss-120b-stream-spec",     "cpu-spec",    "streaming_models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf",
      NULL, "streaming_models/gpt-oss-120b/eagle3-gpt-oss-120b-Q8_0.gguf", NULL, 8, 2048, 0, 0.0f, 0, false, false, true, true, 14.0, 2, 0, 64, 0, 0, NULL,
      NULL, NULL, 0, false, NULL, 0.0f, false,
      "opt-in comparison track: Eagle3 under NVMe streaming regresses vs stream-plain (1.52 vs 4.67 tok/s; default: stream-plain)" },
    /* 14. Qwen3.8-Flash-Next GSQ-RCO-Q2_0 (Tiered NVMe Streaming) */
    { "qwen3.8-flash-stream-plain",   "cpu-plain",   "streaming_models/qwen38-flash-next/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, true,  14.0, 4, 64, 64, 0, 0, NULL },
    /* 15. Matilda Quokka 1 40B (96L GDN + Gated-Attn + F32 Relay, CPU vs NPU+GPU) */
    { "quokka-40b-cpu-plain",         "cpu-plain",   "matilda-quokka-1/Matilda-Quokka-1-40B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    { "quokka-40b-accel-plain",       "accel-plain", "matilda-quokka-1/Matilda-Quokka-1-40B-Q4_K_M.gguf",
      "matilda-quokka-1-npu-q4t", NULL, NULL, 7, 2048, 1, 0.35f, 0, false, false, false, false, 0.0, 0, 0, 64, 0, 0, NULL },
    /* 16. Nanbeige4.3-3B (22L x 2 loops + inter-loop norm + DFlash2 + NPU FFN + GPU head) */
    { "nanbeige-3b-cpu-plain",        "cpu-plain",   "nanbeige4.3-3b/Nanbeige4.3-3B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "nanbeige-3b-cpu-spec",         "cpu-spec",    "nanbeige4.3-3b/Nanbeige4.3-3B-Q4_K_M.gguf",
      NULL, NULL, "nanbeige4.3-3b/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf", 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "nanbeige-3b-accel-plain",      "accel-plain", "nanbeige4.3-3b/Nanbeige4.3-3B-Q4_K_M.gguf",
      "nanbeige4.3-3b-npu-ffn", NULL, NULL, 7, 2048, 0, 0.40f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "nanbeige-3b-accel-spec",       "accel-spec",  "nanbeige4.3-3b/Nanbeige4.3-3B-Q4_K_M.gguf",
      "nanbeige4.3-3b-npu-ffn", NULL, "nanbeige4.3-3b/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf", 7, 2048, 0, 0.40f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    /* 17. LFM3-1.7B (24L 7-tap ShortConv + SWA/Full GQA + scalar attn_gate + DFlash2 B=16) */
    { "lfm3-1.7b-qad-cpu-plain",      "cpu-plain",   "lfm3-1.7b/LFM3-1.7B-QAD-Q4_0.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "lfm3-1.7b-qad-cpu-spec",       "cpu-spec",    "lfm3-1.7b/LFM3-1.7B-QAD-Q4_0.gguf",
      NULL, NULL, "lfm3-1.7b/LFM3-1.7B-DFlash2-Q4_K_M.gguf", 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 3, 0, NULL },
    { "lfm3-1.7b-q4km-cpu-plain",     "cpu-plain",   "lfm3-1.7b/LFM3-1.7B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "lfm3-1.7b-q4km-cpu-spec",      "cpu-spec",    "lfm3-1.7b/LFM3-1.7B-Q4_K_M.gguf",
      NULL, NULL, "lfm3-1.7b/LFM3-1.7B-DFlash2-Q4_K_M.gguf", 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 3, 0, NULL },
    /* 17b. LFM3-VL-2B Vision (Hybrid 8x Conv2d + 6x 2:1 GQA 2D-RoPE ViT + 24L LFM3 + DFlash2 B=16) */
    { .id = "lfm3-vl-2b-vision-cpu",         .config_class = "cpu-plain",
      .rel_gguf = "lfm3-vl-2b/LFM3-VL-2B-QAD-Q4_0.gguf",
      .rel_mmproj = "lfm3-vl-2b/mmproj-LFM3-VL-2B-Q8_0.gguf",
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .n_decode = 128, .vis_gpu_frac = 0.0f },
    { .id = "lfm3-vl-2b-vision-cpu-spec",    .config_class = "cpu-spec",
      .rel_gguf = "lfm3-vl-2b/LFM3-VL-2B-QAD-Q4_0.gguf",
      .rel_mmproj = "lfm3-vl-2b/mmproj-LFM3-VL-2B-Q8_0.gguf",
      .rel_drafter = "lfm3-vl-2b/LFM3-VL-2B-DFlash2-Q4_K_M.gguf", .drafter_k = 3,
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .n_decode = 128, .vis_gpu_frac = 0.0f },
    { .id = "lfm3-vl-2b-vision-accel-spec",  .config_class = "accel-spec",
      .rel_gguf = "lfm3-vl-2b/LFM3-VL-2B-QAD-Q4_0.gguf",
      .rel_mmproj = "lfm3-vl-2b/mmproj-LFM3-VL-2B-Q8_0.gguf",
      .rel_drafter = "lfm3-vl-2b/LFM3-VL-2B-DFlash2-Q4_K_M.gguf", .drafter_k = 3,
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .n_decode = 128, .vis_gpu_frac = 0.24f },
    /* 18. NVIDIA Nemotron-3.5-Bolt-E4B-4GB (Gemma-4 E4B TNPU0004 42L + DFlash K=3) */
    { "nemotron-bolt-e4b-accel-plain","accel-plain", "nemotron-3.5-bolt-e4b/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf",
      "nemotron-3.5-bolt-e4b-npu-q4t", NULL, NULL, 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "nemotron-bolt-e4b-accel-spec", "accel-spec",  "nemotron-3.5-bolt-e4b/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf",
      "nemotron-3.5-bolt-e4b-npu-q4t", NULL, "nemotron-3.5-bolt-e4b/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf", 7, 4096, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 3, 0, NULL },
    /* 18b. NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (52L hybrid Mamba-2 + 128E top-6 ReLU2 MoE + Partial-RoPE GQA) */
    { "nemotron-cascade-3-30b-a3b-cpu-plain", "cpu-plain", "nemotron-cascade-3-30b-a3b/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 8192, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "nemotron-cascade-3-30b-a3b-accel-plain", "accel-plain", "nemotron-cascade-3-30b-a3b/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 8192, 1, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    /* 19. FLUNG-8B (34L TextDiT continuous-latent flow-matching block-diffusion, L=128) */
    { "flung-8b-cpu-plain",           "cpu-plain",   "flung-8b/FLUNG-8B-5.6G-Q5_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 32, NULL },
    { "flung-8b-accel-plain",         "accel-plain", "flung-8b/FLUNG-8B-5.6G-Q5_K_M.gguf",
      "flung-8b-npu-q4t", NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 32, NULL },
    { "flung-8b-accel-64step",        "accel-plain", "flung-8b/FLUNG-8B-5.6G-Q5_K_M.gguf",
      "flung-8b-npu-q4t", NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 64, NULL },
    /* 20. ZAYA1.5-8B-Diffusion (40L 16E top-1 CCA+EDA MoE: CPU vs NPU+GPU AR vs single_forward) */
    { "zaya1.5-8b-cpu-plain",         "cpu-plain",   "zaya1.5-8b-diffusion/Zaya1.5-8B-Diffusion-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "zaya1.5-8b-accel-plain",       "accel-plain", "zaya1.5-8b-diffusion/Zaya1.5-8B-Diffusion-Q4_K_M.gguf",
      "zaya1.5-8b-npu-q4m", NULL, NULL, 8, 2048, 0, 0.50f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL,
      NULL, NULL, 0, false, NULL, 0.0f, false,
      "opt-in comparison track: NPU+GPU head trails cpu-plain on decode (26.65 vs 28.92 tok/s; default: cpu-plain)" },
    { "zaya1.5-8b-accel-sf",          "accel-spec",  "zaya1.5-8b-diffusion/Zaya1.5-8B-Diffusion-Q4_K_M.gguf",
      "zaya1.5-8b-npu-q4m", NULL, NULL, 8, 2048, 0, 0.50f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, "zaya1.5-8b-diffusion/draft-heads.safetensors",
      NULL, NULL, 0, false, NULL, 0.0f, false,
      "opt-in comparison track: single-forward draft heads regress vs cpu-plain (8.00 vs 28.92 tok/s; default: cpu-plain)" },
    /* 21. SmolSwarm-9B (32L GDN 3:1 + Gated Full-Attn, Q8_0 KV, NPU dense-q4t + Mali-G720 GPU head + PLD) */
    { "smolswarm-9b-cpu-plain",       "cpu-plain",   "smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "smolswarm-9b-cpu-spec",        "cpu-spec",    "smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, true,  false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "smolswarm-9b-accel-plain",     "accel-plain", "smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf",
      "smolswarm-9b/npu-q4t", NULL, NULL, 7, 2048, 1, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "smolswarm-9b-accel-spec",      "accel-spec",  "smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf",
      "smolswarm-9b/npu-q4t", NULL, NULL, 7, 2048, 1, 0.25f, 0, false, true,  false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    /* 22. pixelLM-10M (10.30M tokenizer-free UTF-8 byte-level looped Video-DiT x PixelOmni, SafeTensors) */
    { "pixellm-10m-bf16",             "cpu-bf16",    "pixellm-10m/model.safetensors",
      NULL, NULL, NULL, 8, 768, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 120, 0, 0, NULL },
    { "pixellm-10m-q8",               "cpu-plain",   "pixellm-10m/model.safetensors",
      NULL, NULL, NULL, 8, 768, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 120, 0, 0, NULL },
    { "pixellm-10m-q8-pld",           "cpu-spec",    "pixellm-10m/model.safetensors",
      NULL, NULL, NULL, 8, 768, 0, 0.0f, 0, false, true,  false, false, 0.0, 0, 0, 120, 0, 0, NULL,
      NULL, NULL, 0, false, NULL, 0.0f, false,
      "opt-in comparison track: PLD overhead exceeds benefit on 10M byte-level decode (5787 vs 7408 B/s; default: pixellm-10m-q8)" },
    { "pixellm-10m-q8-batch8",        "cpu-batch8",  "pixellm-10m/model.safetensors",
      NULL, NULL, NULL, 8, 768, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 120, 0, 0, NULL },
    /* 23. Muse-Glimmer-1.5-30B (52L 3:1 SWA+RoPE / Full+NoPE gated attn + sandwich norm + NPU dense-q4t + GPU head + DFlash2) */
    { "muse-glimmer-1.5-cpu-plain",   "cpu-plain",   "muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "muse-glimmer-1.5-cpu-spec",    "cpu-spec",    "muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
      NULL, NULL, "muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 3, 0, NULL },
    { "muse-glimmer-1.5-accel-plain", "accel-plain", "muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
      "muse-glimmer-1.5-npu-q4t", NULL, NULL, 7, 2048, 1, 0.12f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "muse-glimmer-1.5-accel-spec",  "accel-spec",  "muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
      "muse-glimmer-1.5-npu-q4t", NULL, "muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 7, 2048, 1, 0.12f, 0, false, false, false, false, 0.0, 0, 0, 128, 3, 0, NULL },
    /* 27. SuperMuse-Glimmer-1.5 (52L Q4_K_M 2-shard, Q8_0 attn/head, 3-Way NPU dense-q4t + GPU head 0.25 + DFlash2) */
    { "supermuse-glimmer-1.5-cpu-plain",   "cpu-plain",   "supermuse-glimmer-1.5/SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf",
      NULL, NULL, NULL, 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "supermuse-glimmer-1.5-cpu-spec",    "cpu-spec",    "supermuse-glimmer-1.5/SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf",
      NULL, NULL, "muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 8, 2048, 1, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 128, 3, 0, NULL },
    { "supermuse-glimmer-1.5-accel-plain", "accel-plain", "supermuse-glimmer-1.5/SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf",
      "supermuse-glimmer-1.5-npu-q4t", NULL, NULL, 7, 2048, 1, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 128, 0, 0, NULL },
    { "supermuse-glimmer-1.5-accel-spec",  "accel-spec",  "supermuse-glimmer-1.5/SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf",
      "supermuse-glimmer-1.5-npu-q4t", NULL, "muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 7, 2048, 1, 0.25f, 0, false, false, false, false, 0.0, 0, 0, 128, 3, 0, NULL },
    /* 26. Anima-Gem-2.9B (40L CosmosTransformer3DModel DiT + Qwen3-0.6B + 6L Adapter + Wan 2.1 T=1 VAE) */
    { "anima-gem-2.9b-cpu-q8",        "cpu-q8",      "anima-gem-2.9b",
      NULL, NULL, NULL, 8, 512, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 28, 0, 0, NULL },
    { "anima-gem-2.9b-accel-q8",      "accel-q8",    "anima-gem-2.9b",
      "anima-gem-2.9b/npu_q8", NULL, NULL, 8, 512, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 28, 0, 0, NULL },
    { "anima-gem-2.9b-accel-q4",      "accel-q4",    "anima-gem-2.9b",
      "anima-gem-2.9b/npu_q4t", NULL, NULL, 8, 512, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 28, 0, 0, NULL },
    /* 28. EcoSlop-9B (ecogpt/dualdet-v3-9b: Qwen3.5-9B + MultiScalePool + 3 MLP heads) */
    { "ecoslop-9b-cpu-q8",            "cpu-q8",      "ecoslop-9b/EcoSlop-9B-Q8_0.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 0, 0, 0, NULL,
      NULL, "ecoslop-9b/dualdet_v3.safetensors" },
    { "ecoslop-9b-cpu-q4",            "cpu-q4",      "ecoslop-9b/EcoSlop-9B-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 0, 0, 0, NULL,
      NULL, "ecoslop-9b/dualdet_v3.safetensors" },
    { "ecoslop-9b-accel-q4",          "accel-q4",    "ecoslop-9b/EcoSlop-9B-Q4_K_M.gguf",
      "ecoslop-9b/npu-q4t", NULL, NULL, 7, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 0, 0, 0, NULL,
      NULL, "ecoslop-9b/dualdet_v3.safetensors" },
    { "ecoslop-9b-lora-q8",           "lora-q8",     "ecoslop-9b/Qwen3.5-9B-Base-Q8_0.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 0, 0, 0, NULL,
      "ecoslop-9b/dualdet_v3.safetensors", "ecoslop-9b/dualdet_v3.safetensors" },
    { "ecoslop-9b-lora-q4",           "lora-q4",     "ecoslop-9b/Qwen3.5-9B-Base-Q4_K_M.gguf",
      NULL, NULL, NULL, 8, 2048, 0, 0.0f, 0, false, false, false, false, 0.0, 0, 0, 0, 0, 0, NULL,
      "ecoslop-9b/dualdet_v3.safetensors", "ecoslop-9b/dualdet_v3.safetensors" },
    /* 29. PrismML Ternary Bonsai 2 (2B / 4B) Vision (Qwen3.5 PQ2_0 + mmproj-Q8_0 ViT + optional Mali-G720 ViT & MTP) */
    { .id = "bonsai-2-2b-vision-cpu",        .config_class = "cpu-plain",
      .rel_gguf = "bonsai-2-vision/Ternary-Bonsai-2-2B-PQ2_0.gguf",
      .rel_mmproj = "bonsai-2-vision/Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf",
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .use_mtp = false, .n_decode = 128, .vis_gpu_frac = 0.0f },
    { .id = "bonsai-2-2b-vision-accel",      .config_class = "accel-plain",
      .rel_gguf = "bonsai-2-vision/Ternary-Bonsai-2-2B-PQ2_0.gguf",
      .rel_mmproj = "bonsai-2-vision/Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf",
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .use_mtp = false, .n_decode = 128, .vis_gpu_frac = 0.24f },
    { .id = "bonsai-2-4b-vision-cpu",        .config_class = "cpu-plain",
      .rel_gguf = "bonsai-2-vision/Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf",
      .rel_mmproj = "bonsai-2-vision/Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf",
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .use_mtp = false, .n_decode = 128, .vis_gpu_frac = 0.0f },
    { .id = "bonsai-2-4b-vision-accel-spec", .config_class = "accel-spec",
      .rel_gguf = "bonsai-2-vision/Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf",
      .rel_mmproj = "bonsai-2-vision/Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf",
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .use_mtp = true,  .n_decode = 128, .vis_gpu_frac = 0.24f },
    { .id = "bonsai-2-9b-vision-cpu",        .config_class = "cpu-plain",
      .rel_gguf = "bonsai-2-vision/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf",
      .rel_mmproj = "bonsai-2-vision/Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf",
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .use_mtp = false, .n_decode = 128, .vis_gpu_frac = 0.0f,
      .optional_staged = true },
    { .id = "bonsai-2-9b-vision-accel-spec", .config_class = "accel-spec",
      .rel_gguf = "bonsai-2-vision/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf",
      .rel_mmproj = "bonsai-2-vision/Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf",
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .use_mtp = true,  .n_decode = 128, .vis_gpu_frac = 0.24f,
      .optional_staged = true },
    /* 30. Ideogram 4 NF4 (9.3B Single-Stream DiT + streaming Qwen3-VL-8B NF4 + FLUX.2 32-ch KL VAE; real 4-step measured, zero extrapolation) */
    { .id = "ideogram-4-nf4-cpu",            .config_class = "cpu-nf4",
      .rel_gguf = "ideogram-4-nf4",
      .n_threads = 8, .tmax = 256, .kv_type = 0, .n_decode = 4 },
    /* 31. DeepSeek / Kimi MLA (optional staged target, runs when staged or requested via --filter) */
    { .id = "deepseek-mla-cpu-plain",        .config_class = "cpu-plain",
      .rel_gguf = "deepseek-mla/DeepSeek-MLA-Q4_K_M.gguf",
      .n_threads = 8, .tmax = 4096, .kv_type = 0, .n_decode = 128,
      .optional_staged = true },
    /* 32. Phase 5E-Audio: Whisper Small (80-mel ASR RTF) & Whisper Large-v3-Turbo (128-mel ASR RTF) */
    { .id = "whisper-small",                 .config_class = "cpu-asr",
      .rel_gguf = "whisper-small",
      .n_threads = 8, .tmax = 0, .kv_type = 0, .n_decode = 0,
      .optional_staged = true },
    { .id = "whisper-large-v3-turbo",        .config_class = "cpu-asr",
      .rel_gguf = "whisper-large-v3-turbo",
      .n_threads = 8, .tmax = 0, .kv_type = 0, .n_decode = 0,
      .optional_staged = true },
    /* 33. Phase 5E-Audio: Kokoro-82M (24 kHz Pure-C TTS RTF) */
    { .id = "kokoro-82m",                    .config_class = "cpu-tts",
      .rel_gguf = "kokoro-82m",
      .n_threads = 8, .tmax = 0, .kv_type = 0, .n_decode = 0,
      .optional_staged = true },
    /* 34. Phase 5E-Video: Wan 2.1 1.3B T2V (short clip timing & per-stage peak RSS) */
    { .id = "wan21-1.3b-t2v",                .config_class = "cpu-t2v",
      .rel_gguf = "wan2.1-t2v-1.3b",
      .n_threads = 8, .tmax = 0, .kv_type = 0, .n_decode = 4,
      .optional_staged = true },
    /* 35. Phase 5C: Anima-Gem-2.9B Masked Img2Img Edit (VAE encode + masked DiT denoise + VAE decode) */
    { .id = "anima-edit",                    .config_class = "cpu-imgedit",
      .rel_gguf = "anima-gem-2.9b",
      .n_threads = 8, .tmax = 512, .kv_type = 0, .n_decode = 4,
      .optional_staged = true },
    /* 36. Phase 4B: BGE-Small-EN-v1.5 NEON Bidirectional BERT Embeddings */
    { .id = "bge-small-embed",               .config_class = "cpu-embed",
      .rel_gguf = "bge-small-en-v1.5/bge-small-en-v1.5-f32.gguf",
      .n_threads = 8, .tmax = 512, .kv_type = 0, .n_decode = 0,
      .optional_staged = true },
    /* 37. Phase 4B: MS-MARCO MiniLM-L-6-v2 Cross-Encoder Reranking */
    { .id = "minilm-rerank",                 .config_class = "cpu-rerank",
      .rel_gguf = "rerankers/ms-marco-MiniLM-L-6-v2/ms-marco-MiniLM-L-6-v2-f32.gguf",
      .n_threads = 8, .tmax = 512, .kv_type = 0, .n_decode = 0,
      .optional_staged = true },
    /* 38. Phase 5D: ERNIE-4.5-0.3B Offline Frozen-Backbone LoRA Training Step */
    { .id = "ernie-0.3b-lora-train",         .config_class = "cpu-lora-train",
      .rel_gguf = "bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf",
      .n_threads = 6, .tmax = 64, .kv_type = 0, .n_decode = 0,
      .optional_staged = true },
};
#pragma GCC diagnostic pop

static const char PROMPT_PIXELLM[] = "Hello ";

/* Benchmark-only sampling & matched T1 prompt-len/output-cap controls (Task A4). */
typedef struct {
    bool     sampled;             /* --sampled or TRIPI_BENCH_SAMPLED=1 */
    bool     temp_explicit;
    bool     top_k_explicit;
    bool     top_p_explicit;
    bool     rp_explicit;
    bool     seed_explicit;
    bool     prompt_len_explicit;
    bool     max_tokens_explicit;
    bool     top_k_invalid;
    bool     prompt_len_invalid;
    bool     max_tokens_invalid;
    float    temperature;         /* 0.0 greedy default; 0.7 default when --sampled */
    int      top_k;               /* default 40 */
    float    top_p;               /* default 0.95 */
    float    repeat_penalty;      /* default 1.0 */
    uint64_t seed;                /* default 42 */
    int      max_tokens_cap;      /* 0 = use bt->n_decode, >0 = explicit --max-tokens / --output-cap */
} BenchRunOpts;

static void bench_run_opts_default(BenchRunOpts *o) {
    memset(o, 0, sizeof(*o));
    o->temperature    = 0.0f;
    o->top_k          = 40;
    o->top_p          = 0.95f;
    o->repeat_penalty = 1.0f;
    o->seed           = 42ULL;
    o->max_tokens_cap = 0;
}

static bool bench_parse_int_checked(const char *s, int min_val, int max_val, int *out) {
    if (!s || !s[0] || !out) return false;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno == ERANGE || end == s || !end || *end != '\0') return false;
    if (v < (long)min_val || v > (long)max_val) return false;
    *out = (int)v;
    return true;
}

static bool env_is_truthy(const char *v) {
    if (!v || !v[0]) return false;
    return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y' ||
            strcmp(v, "on") == 0 || strcmp(v, "ON") == 0);
}

static void bench_run_opts_apply_env(BenchRunOpts *o, int *io_n_prompt) {
    const char *v = NULL;
    if ((v = getenv("TRIPI_BENCH_SAMPLED")) != NULL && env_is_truthy(v)) {
        o->sampled = true;
    }
    if ((v = getenv("TRIPI_BENCH_TEMP")) != NULL && v[0]) {
        o->temperature   = strtof(v, NULL);
        o->temp_explicit = true;
    }
    if ((v = getenv("TRIPI_BENCH_TOP_K")) != NULL && v[0]) {
        int val = 0;
        if (bench_parse_int_checked(v, 0, INT_MAX, &val)) {
            o->top_k         = val;
            o->top_k_invalid = false;
        } else {
            o->top_k_invalid = true;
        }
        o->top_k_explicit = true;
    }
    if ((v = getenv("TRIPI_BENCH_TOP_P")) != NULL && v[0]) {
        o->top_p          = strtof(v, NULL);
        o->top_p_explicit = true;
    }
    if ((v = getenv("TRIPI_BENCH_REPEAT_PENALTY")) != NULL && v[0]) {
        o->repeat_penalty = strtof(v, NULL);
        o->rp_explicit    = true;
    }
    if ((v = getenv("TRIPI_BENCH_SEED")) != NULL && v[0]) {
        o->seed          = strtoull(v, NULL, 10);
        o->seed_explicit = true;
    }
    if ((v = getenv("TRIPI_BENCH_MAX_TOKENS")) != NULL && v[0]) {
        int val = 0;
        if (bench_parse_int_checked(v, 1, INT_MAX, &val)) {
            o->max_tokens_cap     = val;
            o->max_tokens_invalid = false;
        } else {
            o->max_tokens_invalid = true;
        }
        o->max_tokens_explicit = true;
    } else if ((v = getenv("TRIPI_BENCH_OUTPUT_CAP")) != NULL && v[0]) {
        int val = 0;
        if (bench_parse_int_checked(v, 1, INT_MAX, &val)) {
            o->max_tokens_cap     = val;
            o->max_tokens_invalid = false;
        } else {
            o->max_tokens_invalid = true;
        }
        o->max_tokens_explicit = true;
    }
    if (io_n_prompt && (v = getenv("TRIPI_BENCH_PROMPT_LEN")) != NULL && v[0]) {
        int val = 0;
        if (bench_parse_int_checked(v, 1, INT_MAX, &val)) {
            *io_n_prompt          = val;
            o->prompt_len_invalid = false;
        } else {
            o->prompt_len_invalid = true;
        }
        o->prompt_len_explicit = true;
    }
}

static bool bench_run_opts_finalize(BenchRunOpts *o) {
    if (o->top_k_invalid) {
        fprintf(stderr, "[bench] ERR invalid TRIPI_BENCH_TOP_K (expected integer in [0, %d])\n", INT_MAX);
        return false;
    }
    if (o->prompt_len_invalid) {
        fprintf(stderr, "[bench] ERR invalid TRIPI_BENCH_PROMPT_LEN (expected integer in [1, %d])\n", INT_MAX);
        return false;
    }
    if (o->max_tokens_invalid) {
        fprintf(stderr, "[bench] ERR invalid TRIPI_BENCH_MAX_TOKENS / TRIPI_BENCH_OUTPUT_CAP (expected integer in [1, %d])\n",
                INT_MAX);
        return false;
    }
    if (o->sampled && !o->temp_explicit) {
        o->temperature = 0.7f;
    }
    if (!o->sampled && o->temp_explicit && o->temperature > 1e-6f) {
        o->sampled = true;
    }
    if (!isfinite(o->temperature) || o->temperature < 0.0f) {
        fprintf(stderr, "[bench] ERR invalid temperature: %f\n", (double)o->temperature);
        return false;
    }
    if (o->sampled && o->temperature <= 1e-6f) {
        fprintf(stderr, "[bench] ERR --sampled requires temperature > 1e-6 (got %f); refusing silent greedy fallback\n",
                (double)o->temperature);
        return false;
    }
    if (o->top_k < 0) {
        fprintf(stderr, "[bench] ERR invalid --top-k: %d (expected >= 0)\n", o->top_k);
        return false;
    }
    if (!isfinite(o->top_p) || o->top_p <= 0.0f || o->top_p > 1.0f) {
        fprintf(stderr, "[bench] ERR invalid --top-p: %f (expected in (0, 1])\n", (double)o->top_p);
        return false;
    }
    if (!isfinite(o->repeat_penalty) || o->repeat_penalty < 0.0f) {
        fprintf(stderr, "[bench] ERR invalid --repeat-penalty: %f\n", (double)o->repeat_penalty);
        return false;
    }
    if (o->max_tokens_explicit && o->max_tokens_cap <= 0) {
        fprintf(stderr, "[bench] ERR invalid --max-tokens / --output-cap: %d (must be >= 1)\n", o->max_tokens_cap);
        return false;
    }
    return true;
}

static void bench_apply_sampling_to_gp(TriPiGenParams *gp, const BenchRunOpts *opts, int default_max_new) {
    gp->max_new = (opts && opts->max_tokens_cap > 0) ? opts->max_tokens_cap : default_max_new;
    if (opts && opts->sampled) {
        gp->temperature    = opts->temperature;
        gp->top_k          = opts->top_k;
        gp->top_p          = opts->top_p;
        gp->repeat_penalty = opts->repeat_penalty;
        gp->seed           = opts->seed;
    } else {
        gp->temperature    = 0.0f;
        gp->repeat_penalty = 1.0f;
        gp->seed           = (opts && opts->seed_explicit) ? opts->seed : 42ULL;
    }
}

static const char *bench_spec_mode_str(const TriPiEngineInfo *info, const TriPiGenParams *gp) {
    if (gp->use_zaya_sf && info->has_zaya_heads) return "zaya_sf";
    if (gp->use_drafter && info->has_drafter)    return "drafter";
    if (gp->use_eagle3  && info->has_eagle3)     return "eagle3";
    bool mtp = (gp->use_mtp && info->has_mtp);
    bool pld = gp->use_pld;
    if (mtp && pld) return "mtp+pld";
    if (mtp)        return "mtp";
    if (pld)        return "pld";
    return "none";
}

static void bench_emit_sampling_json(TriPiJsonBuf *jb, const TriPiGenParams *gp,
                                     const TriPiCanonSampler *cs, const BenchRunOpts *opts) {
    const char *mode = cs->greedy ? "greedy" : "sampled";
    tripi_jb_printf(jb,
        ",\"effective_sampling\":{\"mode\":\"%s\",\"requested_sampled\":%s"
        ",\"temperature\":%.4f,\"top_k\":%d,\"top_p\":%.4f,\"repeat_penalty\":%.4f"
        ",\"seed\":%llu,\"greedy\":%s,\"stoch_verify_supported\":%s}",
        mode,
        (opts && opts->sampled) ? "true" : "false",
        (double)cs->temperature,
        (int)cs->top_k,
        (double)cs->top_p,
        (double)cs->repeat_penalty,
        (unsigned long long)gp->seed,
        cs->greedy ? "true" : "false",
        cs->stoch_verify_supported ? "true" : "false");
}

static int run_pixellm_batch_once(TriPiEngine *eng, const int32_t *pids, int eff_prompt,
                                  const TriPiGenParams *gp, int batch_size, TriPiGenStats *out_st) {
    TriPiPixelModel *pm = tripi_engine_pixel_model(eng);
    if (!pm || !gp || batch_size <= 0 || batch_size > 64) return -1;
    int n_decode = gp->max_new;

    uint8_t pbytes[TRIPI_PIXEL_DEFAULT_MAX_BYTES];
    if (eff_prompt < 0 || eff_prompt > (int)sizeof(pbytes)) return -1;
    for (int i = 0; i < eff_prompt; i++) pbytes[i] = (uint8_t)pids[i];

    TriPiPixelState *states[64];
    TriPiPixelGenParams params[64];
    int done[64], gen_cnt[64];
    bool eos_hit = false;
    memset(states, 0, sizeof(states));
    memset(done, 0, sizeof(done));
    memset(gen_cnt, 0, sizeof(gen_cnt));

    for (int b = 0; b < batch_size; b++) {
        states[b] = tripi_pixel_state_create(pm);
        if (!states[b]) {
            for (int k = 0; k < b; k++) tripi_pixel_state_destroy(states[k]);
            return -1;
        }
        tripi_pixel_gen_params_default(&params[b]);
        params[b].max_new_bytes = n_decode;
        params[b].temperature   = gp->temperature;
        params[b].top_k         = (gp->temperature <= 1e-6f) ? 0 : gp->top_k;
        if (gp->top_p > 0.0f && gp->top_p <= 1.0f) params[b].top_p = gp->top_p;
        params[b].seed          = gp->seed + (uint64_t)b;
        params[b].use_pld       = 0;
    }

    /* Separate prefill timing from sustained batched decode timing */
    double t_pf0 = mono_sec();
    for (int b = 0; b < batch_size; b++) {
        if (tripi_pixel_prefill(pm, states[b], pbytes, (size_t)eff_prompt) != 0) {
            for (int k = 0; k < batch_size; k++) tripi_pixel_state_destroy(states[k]);
            return -1;
        }
    }
    double prefill_s = mono_sec() - t_pf0;

    TriPiPixelState *act_sts[64];
    TriPiPixelGenParams act_gp[64];
    int act_map[64], act_cids[64];
    int32_t sum_gen = 0, steps = 0;
    double t_dec0 = mono_sec();
    for (;;) {
        int n_act = 0;
        for (int b = 0; b < batch_size; b++) {
            if (done[b] || gen_cnt[b] >= n_decode ||
                tripi_pixel_state_len(states[b]) >= TRIPI_PIXEL_DEFAULT_MAX_BYTES) {
                done[b] = 1;
                continue;
            }
            act_sts[n_act] = states[b];
            act_gp[n_act]  = params[b];
            act_map[n_act] = b;
            n_act++;
        }
        if (n_act == 0) break;
        if (tripi_pixel_step_batch(pm, act_sts, act_gp, n_act, act_cids) != 0) {
            for (int k = 0; k < batch_size; k++) tripi_pixel_state_destroy(states[k]);
            return -1;
        }
        steps++;
        for (int a = 0; a < n_act; a++) {
            int b = act_map[a];
            if (act_cids[a] == TRIPI_PIXEL_EOS_ID) {
                done[b] = 1;
                eos_hit = true;
            } else {
                gen_cnt[b]++;
                sum_gen++;
            }
        }
    }
    double decode_s = mono_sec() - t_dec0;
    for (int b = 0; b < batch_size; b++) tripi_pixel_state_destroy(states[b]);

    int32_t sum_prompt = eff_prompt * batch_size;
    TriPiGenStats st;
    memset(&st, 0, sizeof(st));
    st.prompt_tokens    = sum_prompt;
    st.generated_tokens = sum_gen;
    st.prefill_s        = prefill_s;
    st.decode_s         = decode_s;
    st.pp_tps           = (prefill_s > 0.0) ? ((double)sum_prompt / prefill_s) : 0.0;
    st.decode_tps       = (decode_s > 0.0) ? ((double)sum_gen / decode_s) : 0.0;
    st.ttft_ms          = (prefill_s / (double)batch_size) * 1e3;
    st.passes           = steps;
    st.toks_per_pass    = (steps > 0) ? ((double)sum_gen / (double)steps) : 0.0;
    snprintf(st.finish_reason, sizeof(st.finish_reason), "%s", eos_hit ? "stop" : "length");
    if (out_st) *out_st = st;
    return 0;
}

/* ---------------------------------------------------------------------------------------------
 * Generic multi-request batch path (W4): non-pixellm targets with bt->batch > 1 run through the
 * same single-owner TriPiScheduler the server uses, so the scoreboard exercises the engine's
 * multi-slot batch branch (tripi_engine_batch_forward) instead of the single-stream path.
 *
 * Lifecycle: one scheduler per target, created before the cold run and destroyed after the warm
 * runs. It is deliberately NOT created/destroyed per run: tripi_scheduler_destroy() frees every
 * v4 slot (tripi_v4_moe_slot_free_all), so a per-run lifecycle would re-allocate and zero B KV
 * caches inside each "warm" prefill window, a cost the single-request path never pays because its
 * slot memory persists across runs.
 *
 * Admission barrier: the scheduler thread is parked inside a tripi_scheduler_run_exclusive()
 * callback (same pattern as test_sched_gate_* in tests/test_serving.c) while all B requests are
 * submitted, so the whole batch is admitted by one sched_admit_batch_locked() call. Without the
 * barrier the scheduler starts the first request immediately (coalesce_us = 0) and the rest join
 * mid-prefill, which measures a staggered batch rather than a B-wide one.
 */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    bool            entered;
    bool            release;
    bool            failed;
    TriPiScheduler *sched;
} BenchSchedGate;

/* Runs on the scheduler's inference thread; blocks until bench_sched_gate_release(). */
static int bench_sched_gate_excl(void *ctx) {
    BenchSchedGate *g = (BenchSchedGate *)ctx;
    pthread_mutex_lock(&g->mu);
    g->entered = true;
    pthread_cond_broadcast(&g->cv);
    while (!g->release) pthread_cond_wait(&g->cv, &g->mu);
    pthread_mutex_unlock(&g->mu);
    return 0;
}

static void *bench_sched_gate_thread(void *ctx) {
    BenchSchedGate *g = (BenchSchedGate *)ctx;
    if (tripi_scheduler_run_exclusive(g->sched, bench_sched_gate_excl, g) != 0) {
        /* Callback never ran (scheduler stopped): unblock bench_sched_gate_hold(). */
        pthread_mutex_lock(&g->mu);
        g->failed = true;
        g->entered = true;
        pthread_cond_broadcast(&g->cv);
        pthread_mutex_unlock(&g->mu);
    }
    return NULL;
}

/* Parks the scheduler thread in the gate. Returns 0 (caller MUST then call
 * bench_sched_gate_release() with the same gate and thread handle), or -1 if the gate could not
 * be entered (nothing is parked in that case). */
static int bench_sched_gate_hold(BenchSchedGate *g, TriPiScheduler *sched, pthread_t *th) {
    memset(g, 0, sizeof(*g));
    g->sched = sched;
    pthread_mutex_init(&g->mu, NULL);
    pthread_cond_init(&g->cv, NULL);
    if (pthread_create(th, NULL, bench_sched_gate_thread, g) != 0) {
        pthread_cond_destroy(&g->cv);
        pthread_mutex_destroy(&g->mu);
        return -1;
    }
    pthread_mutex_lock(&g->mu);
    while (!g->entered) pthread_cond_wait(&g->cv, &g->mu);
    const bool failed = g->failed;
    pthread_mutex_unlock(&g->mu);
    if (failed) {
        pthread_join(*th, NULL);
        pthread_cond_destroy(&g->cv);
        pthread_mutex_destroy(&g->mu);
        return -1;
    }
    return 0;
}

static void bench_sched_gate_release(BenchSchedGate *g, pthread_t th) {
    pthread_mutex_lock(&g->mu);
    g->release = true;
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
    pthread_join(th, NULL);
    pthread_cond_destroy(&g->cv);
    pthread_mutex_destroy(&g->mu);
}

/* Scheduler for a batch target: server defaults + the requested B, always on the multi-slot
 * batcher (force_batch_path) so no request is ever routed down the single-stream path. */
static TriPiScheduler *bench_sched_create(TriPiEngine *eng, int batch) {
    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = batch;
    scfg.force_batch_path = true;
    return tripi_scheduler_create(eng, &scfg);
}

/* One B-wide batch run: B requests sharing the prompt ids and TriPiGenParams of the single-request
 * path (greedy, non-streaming, same n_decode). The scheduler reports one TriPiGenStats per request;
 * they are folded into the same shape the single-request path fills:
 *   decode_tps    = sum(generated_tokens) / max_i(decode_s)    aggregate decode tok/s
 *   pp_tps        = sum(prompt_tokens) / max_i(prefill_s)      aggregate prefill tok/s
 *   ttft_ms       = max_i(ttft_ms)                             every request has its first token
 *   toks_per_pass = sum(generated_tokens) / max_i(passes)      aggregate tokens per decode pass
 * itl_p50/p95/p99 are cross-request means of the per-request percentiles. The scheduler records no
 * per-pass or NPU/GPU/logical-bytes telemetry for batch-path requests; on this greedy,
 * non-speculative path every decode pass commits exactly one token per active request, so the
 * per-request ITL series IS the per-pass wall-time series: pass_p50/p95/p99 mirror itl_* and
 * pass_mean_ms = mean_i(decode_s / decode passes). npu_*, gpu_head_dispatches, npu_*_bytes and
 * logical_bytes_* stay 0 (not measured on this path).
 * req_tps (optional, [batch]) receives the per-request decode tok/s of this run.
 * Returns -1 (with a [bench] ERR line on stderr) if the batch did not run B-wide. */
static int run_sched_batch_once(const char *id, TriPiScheduler *sched, const int32_t *pids, int n_prompt,
                                const TriPiGenParams *gp, int batch, TriPiGenStats *out_st,
                                double *req_tps) {
    TriPiSchedReq *reqs[TRIPI_SCHED_MAX_BATCH];
    TriPiGenStats  rst[TRIPI_SCHED_MAX_BATCH];
    if (!id || !sched || !pids || !gp || !out_st || batch <= 1 || batch > TRIPI_SCHED_MAX_BATCH) return -1;
    memset(reqs, 0, sizeof(reqs));

    BenchSchedGate gate;
    pthread_t gth;
    if (bench_sched_gate_hold(&gate, sched, &gth) != 0) {
        fprintf(stderr, "[bench] ERR  %-28s sched batch: could not park the scheduler thread (admission barrier)\n", id);
        return -1;
    }
    int n_sub = 0;
    while (n_sub < batch) {
        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids = pids;
        sub.n_prompt   = n_prompt;
        sub.stream     = false;
        sub.gp         = *gp;
        TriPiSchedReq *rq = tripi_scheduler_submit(sched, &sub);
        if (!rq) break;
        reqs[n_sub++] = rq;
    }
    bench_sched_gate_release(&gate, gth); /* lets the scheduler admit the whole batch in one wave */

    for (int i = 0; i < batch; i++) memset(&rst[i], 0, sizeof(rst[i]));
    int rc = 0;
    for (int i = 0; i < n_sub; i++) {
        int wrc = tripi_sched_req_wait_done(reqs[i], NULL, NULL, &rst[i]);
        int cancelled = tripi_sched_req_was_cancelled(reqs[i]) ? 1 : 0;
        if (wrc != 0 || cancelled || rst[i].generated_tokens <= 0) {
            fprintf(stderr, "[bench] ERR  %-28s sched batch: request %d/%d failed (wait_rc=%d cancelled=%d generated=%d finish=%s)\n",
                    id, i, batch, wrc, cancelled, rst[i].generated_tokens, rst[i].finish_reason);
            rc = -1;
        }
    }
    for (int i = 0; i < n_sub; i++) tripi_sched_req_release(reqs[i]);
    if (n_sub != batch) {
        fprintf(stderr, "[bench] ERR  %-28s sched batch: scheduler accepted only %d of %d requests\n", id, n_sub, batch);
        return -1;
    }
    if (rc != 0) return -1;

    TriPiGenStats st;
    memset(&st, 0, sizeof(st));
    int32_t sum_prompt = 0, sum_gen = 0, max_passes = 0;
    int      early_stops = 0;
    double   max_pf_s = 0.0, max_dec_s = 0.0, max_ttft_ms = 0.0, sum_pass_mean_ms = 0.0;
    double   sum_itl_p50 = 0.0, sum_itl_p95 = 0.0, sum_itl_p99 = 0.0;
    for (int i = 0; i < batch; i++) {
        const TriPiGenStats *rs = &rst[i];
        /* Every request was queued before the barrier opened, so each must have been admitted with
         * the first wave: queue time (submit -> admission) = ttft - prefill. A late admission means
         * the scheduler capped effective_B below the requested batch (e.g. its kv memory budget). */
        double queue_ms     = rs->ttft_ms - rs->prefill_s * 1e3;
        double queue_tol_ms = 250.0 + 0.05 * rs->prefill_s * 1e3;
        if (!(queue_ms <= queue_tol_ms)) {
            fprintf(stderr, "[bench] ERR  %-28s sched batch: request %d/%d admitted late (queue=%.0f ms > %.0f ms) -> effective B below %d\n",
                    id, i, batch, queue_ms, queue_tol_ms, batch);
            return -1;
        }
        sum_prompt += rs->prompt_tokens;
        sum_gen    += rs->generated_tokens;
        if (strcmp(rs->finish_reason, "stop") == 0 || rs->generated_tokens < gp->max_new) early_stops++;
        if (rs->prefill_s > max_pf_s)   max_pf_s   = rs->prefill_s;
        if (rs->decode_s  > max_dec_s)  max_dec_s  = rs->decode_s;
        if (rs->ttft_ms  > max_ttft_ms) max_ttft_ms = rs->ttft_ms;
        if (rs->passes   > max_passes)  max_passes  = rs->passes;
        sum_itl_p50 += rs->itl_p50_ms;
        sum_itl_p95 += rs->itl_p95_ms;
        sum_itl_p99 += rs->itl_p99_ms;
        /* The pass that finishes prefill emits the first token, so decode passes = passes - 1. */
        sum_pass_mean_ms += (rs->passes > 1) ? (rs->decode_s * 1e3 / (double)(rs->passes - 1)) : 0.0;
        if (req_tps) req_tps[i] = rs->decode_tps;
    }
    st.prompt_tokens    = sum_prompt;
    st.generated_tokens = sum_gen;
    st.prefill_s        = max_pf_s;
    st.decode_s         = max_dec_s;
    st.pp_tps           = (max_pf_s  > 1e-6) ? ((double)sum_prompt / max_pf_s)  : 0.0;
    st.decode_tps       = (max_dec_s > 1e-6) ? ((double)sum_gen    / max_dec_s) : 0.0;
    st.ttft_ms          = max_ttft_ms;
    st.passes           = max_passes;
    st.toks_per_pass    = (max_passes > 0) ? ((double)sum_gen / (double)max_passes) : 0.0;
    st.itl_p50_ms       = sum_itl_p50 / (double)batch;
    st.itl_p95_ms       = sum_itl_p95 / (double)batch;
    st.itl_p99_ms       = sum_itl_p99 / (double)batch;
    st.pass_p50_ms      = st.itl_p50_ms;
    st.pass_p95_ms      = st.itl_p95_ms;
    st.pass_p99_ms      = st.itl_p99_ms;
    st.pass_mean_ms     = sum_pass_mean_ms / (double)batch;
    st.pass_toks_p50    = st.toks_per_pass;
    snprintf(st.finish_reason, sizeof(st.finish_reason), "%s", early_stops > 0 ? "stop" : "length");
    *out_st = st;
    return 0;
}

static int run_anima_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char model_dir[1024], ckpt_path[1100], npu_dir[1024] = {0};
    snprintf(model_dir, sizeof(model_dir), "%s/%s", root, bt->rel_gguf);
    static const char *ANIMA_CKPTS[] = {
        "%s/Anima-Gem-2.9B-v3.safetensors",
        "%s/Anima-Gem-2.9B-v2.safetensors",
        "%s/Anima-Gem-2.9B-v1.1.safetensors",
        "%s/Anima-Gem-2.9B-v1.safetensors",
    };
    ckpt_path[0] = '\0';
    for (size_t i = 0; i < sizeof(ANIMA_CKPTS) / sizeof(ANIMA_CKPTS[0]); i++) {
        snprintf(ckpt_path, sizeof(ckpt_path), ANIMA_CKPTS[i], model_dir);
        if (file_exists(ckpt_path)) break;
        ckpt_path[0] = '\0';
    }
    if (!ckpt_path[0]) {
        fprintf(stderr, "[bench] SKIP %-28s (missing Anima-Gem-2.9B-v{3,2,1.1,1}.safetensors in %s)\n", bt->id, model_dir);
        return 2;
    }

    bool use_npu = (bt->rel_npu && bt->rel_npu[0]);
    bool is_q4   = (strstr(bt->id, "-q4") != NULL);
    if (use_npu) {
        snprintf(npu_dir, sizeof(npu_dir), "%s/%s", root, bt->rel_npu);
        char tnpu[1100];
        snprintf(tnpu, sizeof(tnpu), "%s/tripi_anima.tnpu", npu_dir);
        if (!file_exists(tnpu)) {
            fprintf(stderr, "[bench] SKIP %-28s (missing %s)\n", bt->id, tnpu);
            return 2;
        }
    }

    TriPiAnimaGenConfig acfg;
    tripi_anima_config_default(&acfg);
    acfg.prompt    = "masterpiece, best quality, 1girl, silver hair, blue eyes, sunset over mountain lake, studio lighting";
    acfg.width     = 512;
    acfg.height    = 512;
    acfg.steps     = 28;
    acfg.cfg_scale = 4.5f;
    acfg.shift     = 3.0f;
    acfg.seed      = 42;
    acfg.quant     = is_q4 ? TRIPI_ANIMA_QUANT_Q4 : TRIPI_ANIMA_QUANT_Q8;
    acfg.use_npu   = use_npu;
    acfg.use_gpu   = use_npu;
    acfg.n_threads = bt->n_threads;
    if (use_npu) acfg.npu_pack_dir = npu_dir;

    char err[256] = {0};
    float *cond = (float *)calloc((size_t)TRIPI_ANIMA_TEXT_SEQ_LEN * TRIPI_ANIMA_TEXT_DIM, sizeof(float));
    if (!cond) return -1;
    double t_txt0 = mono_sec();
    TriPiAnimaTextEncoder *enc = tripi_anima_text_load(model_dir, NULL, bt->n_threads, err, sizeof(err));
    if (!enc || tripi_anima_text_encode(enc, acfg.prompt, cond, NULL, err, sizeof(err)) != 0) {
        fprintf(stderr, "[bench] ERR  %-28s text encode failed: %s\n", bt->id, err);
        tripi_anima_text_free(enc); free(cond); return -1;
    }
    tripi_anima_text_free(enc);
    double text_ms = (mono_sec() - t_txt0) * 1e3;

    double t_ld0 = mono_sec();
    TriPiAnimaDit *dit = tripi_anima_dit_load(model_dir, &acfg, err, sizeof(err));
    if (!dit) {
        fprintf(stderr, "[bench] ERR  %-28s DiT load failed: %s\n", bt->id, err);
        free(cond); return -1;
    }
    double load_ms = (mono_sec() - t_ld0) * 1e3;

    double step512[16], step896[16], vae512_arr[16], vae896_arr[16];
    int n_runs = bench_clamp_runner_runs(bt->id, runs, 16);
    uint64_t npu_jobs_step = 0, npu_fb_step = 0, gpu_disp_step = 0;
    uint64_t w_bytes = 0, wbuf_bytes = 0;
    float *lat512 = (float *)calloc(16u * 64u * 64u, sizeof(float));
    float *lat896 = (float *)calloc(16u * 144u * 112u, sizeof(float));
    if (!lat512 || !lat896) { free(lat512); free(lat896); free(cond); tripi_anima_dit_free(dit); return -1; }

    /* Untimed warmup passes for 512x512 and 896x1152 before timed median collection */
    {
        TriPiAnimaDitParams dp;
        memset(&dp, 0, sizeof(dp));
        dp.width = 512; dp.height = 512; dp.steps = 1; dp.cfg_scale = 4.5f; dp.shift = 3.0f; dp.seed = 41; dp.init_noise = 1;
        TriPiAnimaDitStats dst;
        if (tripi_anima_dit_denoise_ex(dit, &dp, cond, NULL, TRIPI_ANIMA_TEXT_SEQ_LEN, lat512, &dst) != 0) {
            free(lat512); free(lat896); free(cond); tripi_anima_dit_free(dit); return -1;
        }
        dp.width = 896; dp.height = 1152;
        if (tripi_anima_dit_denoise_ex(dit, &dp, cond, NULL, TRIPI_ANIMA_TEXT_SEQ_LEN, lat896, &dst) != 0) {
            free(lat512); free(lat896); free(cond); tripi_anima_dit_free(dit); return -1;
        }
    }

    for (int r = 0; r < n_runs; r++) {
        TriPiAnimaDitParams dp;
        memset(&dp, 0, sizeof(dp));
        dp.width = 512; dp.height = 512; dp.steps = 1; dp.cfg_scale = 4.5f; dp.shift = 3.0f; dp.seed = 42u + (uint64_t)r; dp.init_noise = 1;
        TriPiAnimaDitStats dst;
        if (tripi_anima_dit_denoise_ex(dit, &dp, cond, NULL, TRIPI_ANIMA_TEXT_SEQ_LEN, lat512, &dst) != 0) {
            free(lat512); free(lat896); free(cond); tripi_anima_dit_free(dit); return -1;
        }
        step512[r] = dst.step_avg_ms;
        npu_jobs_step = dst.npu_jobs;
        npu_fb_step   = dst.npu_fallbacks;
        gpu_disp_step = dst.gpu_attn_dispatches;
        w_bytes       = dst.weight_bytes;
        wbuf_bytes    = dst.npu_wbuf_bytes;
        fprintf(stderr, "  [%s] 512x512 run %d/%d: %.1f ms (gemm=%.1f sa=%.1f ca=%.1f)\n",
                bt->id, r + 1, n_runs, dst.step_avg_ms, dst.gemm_ms, dst.self_attn_ms, dst.cross_attn_ms);
    }
    for (int r = 0; r < n_runs; r++) {
        TriPiAnimaDitParams dp;
        memset(&dp, 0, sizeof(dp));
        dp.width = 896; dp.height = 1152; dp.steps = 1; dp.cfg_scale = 4.5f; dp.shift = 3.0f; dp.seed = 42u + (uint64_t)r; dp.init_noise = 1;
        TriPiAnimaDitStats dst;
        if (tripi_anima_dit_denoise_ex(dit, &dp, cond, NULL, TRIPI_ANIMA_TEXT_SEQ_LEN, lat896, &dst) != 0) {
            free(lat512); free(lat896); free(cond); tripi_anima_dit_free(dit); return -1;
        }
        step896[r] = dst.step_avg_ms;
        fprintf(stderr, "  [%s] 896x1152 run %d/%d: %.1f ms (gemm=%.1f sa=%.1f ca=%.1f)\n",
                bt->id, r + 1, n_runs, dst.step_avg_ms, dst.gemm_ms, dst.self_attn_ms, dst.cross_attn_ms);
    }
    tripi_anima_dit_free(dit);
    free(cond);

    TriPiAnimaVae *vae = tripi_anima_vae_load(model_dir, bt->n_threads, err, sizeof(err));
    double vae512_ms = 0.0, vae896_ms = 0.0;
    if (vae) {
        uint8_t *rgb512 = (uint8_t *)malloc(512u * 512u * 3u);
        uint8_t *rgb896 = (uint8_t *)malloc(896u * 1152u * 3u);
        if (rgb512) {
            /* Warmup + n_runs real 512x512 VAE decode */
            (void)tripi_anima_vae_decode(vae, lat512, 64, 64, true, false, NULL, rgb512, err, sizeof(err));
            for (int r = 0; r < n_runs; r++) {
                double tv0 = mono_sec();
                (void)tripi_anima_vae_decode(vae, lat512, 64, 64, true, false, NULL, rgb512, err, sizeof(err));
                vae512_arr[r] = (mono_sec() - tv0) * 1e3;
            }
            vae512_ms = median_dbl(vae512_arr, n_runs);
            free(rgb512);
        }
        if (rgb896) {
            /* Warmup + n_runs real 896x1152 VAE decode (no pixel-ratio extrapolation) */
            (void)tripi_anima_vae_decode(vae, lat896, 144, 112, true, true, NULL, rgb896, err, sizeof(err));
            for (int r = 0; r < n_runs; r++) {
                double tv0 = mono_sec();
                (void)tripi_anima_vae_decode(vae, lat896, 144, 112, true, true, NULL, rgb896, err, sizeof(err));
                vae896_arr[r] = (mono_sec() - tv0) * 1e3;
            }
            vae896_ms = median_dbl(vae896_arr, n_runs);
            free(rgb896);
        }
        tripi_anima_vae_free(vae);
    }
    free(lat512);
    free(lat896);

    double med512 = median_dbl(step512, n_runs);
    double med896 = median_dbl(step896, n_runs);
    double img512_28s = (text_ms + med512 * 28.0 + vae512_ms) / 1e3;
    double img896_28s = (text_ms + med896 * 28.0 + vae896_ms) / 1e3;

    double rss_mib = 0.0, hwm_mib = 0.0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    int cpu0_mhz = 0, gpu_mhz = 0;
    double temp_c = 0.0;
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    struct stat st_f;
    uint64_t ckpt_bytes = (stat(ckpt_path, &st_f) == 0) ? (uint64_t)st_f.st_size : 0;

    fprintf(stderr, "[bench] OK   %-28s runs=%d (warmup=1) | 512x512=%.1f ms/step | 896x1152=%.1f ms/step | vae_med=%.1f/%.1f ms | npu=%llu(fb=%llu) gpu=%llu\n",
            bt->id, n_runs, med512, med896, vae512_ms, vae896_ms,
            (unsigned long long)(npu_jobs_step * 28u), (unsigned long long)npu_fb_step,
            (unsigned long long)(gpu_disp_step * 28u));

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"cosmos-dit\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"npu_rel_path\":%s%s%s,\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"threads\":%d,"
        "\"load_ms\":%.2f,\"text_encode_ms\":%.2f,"
        "\"step_512_med_ms\":%.2f,\"img_512_28step_s\":%.2f,\"vae_512_ms\":%.2f,"
        "\"step_896x1152_med_ms\":%.2f,\"img_896x1152_28step_s\":%.2f,\"vae_896x1152_ms\":%.2f,"
        "\"vae_896_extrapolated\":false,"
        "\"npu_jobs_per_step\":%llu,\"npu_jobs_28step\":%llu,\"npu_fallbacks\":%llu,"
        "\"gpu_attn_dispatches_per_step\":%llu,\"gpu_attn_dispatches_28step\":%llu,"
        "\"has_npu\":%s,\"has_gpu_attn\":%s,"
        "\"cpu_weight_mib\":%.1f,\"npu_wbuf_mib\":%.1f,\"rss_mib\":%.1f,\"hwm_mib\":%.1f,"
        "\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, bt->rel_gguf, (unsigned long long)ckpt_bytes,
        use_npu ? "\"" : "", use_npu ? bt->rel_npu : "null", use_npu ? "\"" : "",
        n_runs, bt->n_threads,
        load_ms, text_ms,
        med512, img512_28s, vae512_ms,
        med896, img896_28s, vae896_ms,
        (unsigned long long)npu_jobs_step, (unsigned long long)(npu_jobs_step * 28u),
        (unsigned long long)npu_fb_step,
        (unsigned long long)gpu_disp_step, (unsigned long long)(gpu_disp_step * 28u),
        use_npu ? "true" : "false", (gpu_disp_step > 0) ? "true" : "false",
        (double)w_bytes / (1024.0 * 1024.0), (double)wbuf_bytes / (1024.0 * 1024.0),
        rss_mib, hwm_mib,
        cpu0_mhz, gpu_mhz, temp_c);
    return 0;
}

static int run_detect_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char gguf_path[1024], heads_path[1024], lora_path[1024], npu_dir[1024], npu_d27[1060];
    snprintf(gguf_path, sizeof(gguf_path), "%s/%s", root, bt->rel_gguf);
    snprintf(heads_path, sizeof(heads_path), "%s/%s", root, bt->rel_detect_heads);
    if (!file_exists(gguf_path) || !path_exists(heads_path)) {
        fprintf(stderr, "[bench] SKIP %-28s (model or detect heads not found)\n", bt->id);
        return 2;
    }
    if (bt->rel_lora && bt->rel_lora[0]) {
        snprintf(lora_path, sizeof(lora_path), "%s/%s", root, bt->rel_lora);
        if (!path_exists(lora_path)) {
            fprintf(stderr, "[bench] SKIP %-28s (lora adapter not found)\n", bt->id);
            return 2;
        }
    }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path       = gguf_path;
    cfg.n_threads       = bt->n_threads;
    cfg.tmax            = bt->tmax;
    cfg.kv_type         = bt->kv_type;
    cfg.gpu_head_policy = TRIPI_POLICY_OFF;
    cfg.npu_policy      = (bt->rel_npu && bt->rel_npu[0]) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    cfg.eager_npu       = (bt->rel_npu && bt->rel_npu[0]) ? 1 : 0;
    if (bt->rel_lora && bt->rel_lora[0]) {
        cfg.lora_path  = lora_path;
        cfg.lora_scale = 1.0f;
    }
    if (bt->rel_npu && bt->rel_npu[0]) {
        snprintf(npu_dir, sizeof(npu_dir), "%s/%s", root, bt->rel_npu);
        snprintf(npu_d27, sizeof(npu_d27), "%s/tripi_dense27b.tnpu", npu_dir);
        if (file_exists(npu_d27)) cfg.npu_cache_dir = npu_dir;
    }

    double t_load0 = mono_sec();
    TriPiEngine *eng = tripi_engine_create(&cfg);
    if (!eng) {
        fprintf(stderr, "[bench] ERR  %-28s failed to load engine\n", bt->id);
        return -1;
    }
    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);

    char derr[256] = {0};
    TriPiDetector *det = tripi_detect_open(heads_path, NULL, info.H, derr, sizeof(derr));
    double load_ms = (mono_sec() - t_load0) * 1e3;
    if (!det) {
        fprintf(stderr, "[bench] ERR  %-28s detect_open failed: %s\n", bt->id, derr);
        tripi_engine_destroy(eng);
        return -1;
    }

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    int32_t *ids511  = make_exact_prompt(tok, PROMPT_DIVERSE, 511, NULL, NULL);
    int32_t *ids1535 = make_exact_prompt(tok, PROMPT_DIVERSE, 1535, NULL, NULL);
    if (!ids511 || !ids1535) {
        free(ids511); free(ids1535);
        tripi_detect_close(det);
        tripi_engine_destroy(eng);
        return -1;
    }
    size_t len511 = 0, len1535 = 0;
    char *txt511  = tripi_tok_decode(tok, ids511,  511,  true, &len511);
    char *txt1535 = tripi_tok_decode(tok, ids1535, 1535, true, &len1535);
    free(ids511);
    free(ids1535);
    if (!txt511 || !txt1535 || len511 == 0 || len1535 == 0) {
        free(txt511); free(txt1535);
        tripi_detect_close(det);
        tripi_engine_destroy(eng);
        return -1;
    }

    /* Warmup */
    TriPiDetectResult res512, res1536;
    memset(&res512, 0, sizeof(res512));
    memset(&res1536, 0, sizeof(res1536));
    if (tripi_detect_score_text(eng, det, txt511, len511, bt->config_class, &res512, derr, sizeof(derr)) != 0) {
        fprintf(stderr, "[bench] ERR  %-28s warmup failed: %s\n", bt->id, derr);
        free(txt511); free(txt1535);
        tripi_detect_close(det);
        tripi_engine_destroy(eng);
        return -1;
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 64);
    double pp512_arr[64], pp1536_arr[64], h512_arr[64], h1536_arr[64], tot512_arr[64], tot1536_arr[64];
    for (int r = 0; r < n_runs; r++) {
        if (tripi_detect_score_text(eng, det, txt511, len511, bt->config_class, &res512, derr, sizeof(derr)) != 0 ||
            tripi_detect_score_text(eng, det, txt1535, len1535, bt->config_class, &res1536, derr, sizeof(derr)) != 0) {
            fprintf(stderr, "[bench] ERR  %-28s run %d failed: %s\n", bt->id, r, derr);
            free(txt511); free(txt1535);
            tripi_detect_close(det);
            tripi_engine_destroy(eng);
            return -1;
        }
        pp512_arr[r]   = (res512.prefill_ms  > 0.0) ? ((double)res512.n_tokens  / (res512.prefill_ms  * 1e-3)) : 0.0;
        pp1536_arr[r]  = (res1536.prefill_ms > 0.0) ? ((double)res1536.n_tokens / (res1536.prefill_ms * 1e-3)) : 0.0;
        h512_arr[r]    = res512.head_ms;
        h1536_arr[r]   = res1536.head_ms;
        tot512_arr[r]  = res512.prefill_ms  + res512.head_ms;
        tot1536_arr[r] = res1536.prefill_ms + res1536.head_ms;
    }

    double pp512_med   = median_dbl(pp512_arr,   n_runs);
    double pp1536_med  = median_dbl(pp1536_arr,  n_runs);
    double h512_med    = median_dbl(h512_arr,    n_runs);
    double h1536_med   = median_dbl(h1536_arr,   n_runs);
    double tot512_med  = median_dbl(tot512_arr,  n_runs);
    double tot1536_med = median_dbl(tot1536_arr, n_runs);
    double dpm512      = (tot512_med  > 0.0) ? (60000.0 / tot512_med)  : 0.0;
    double dpm1536     = (tot1536_med > 0.0) ? (60000.0 / tot1536_med) : 0.0;

    double rss_mib = 0.0, hwm_mib = 0.0, temp_c = 0.0;
    int cpu0_mhz = 0, gpu_mhz = 0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    uint64_t model_bytes = 0;
    char model_hash[TRIPI_SHA256_HEX];
    hash_path_and_size(gguf_path, &model_bytes, model_hash);

    fprintf(stderr,
            "[bench] OK   %-28s pp512=%6.2f pp1536=%6.2f tok/s  head=%.1fms  docs/min@512=%.1f  "
            "label=%s (p_human=%.4f)  rss=%.0fMiB\n",
            bt->id, pp512_med, pp1536_med, h512_med, dpm512, res512.label, res512.p_human, rss_mib);

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"%s\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"runs\":%d,\"batch\":1,\"threads\":%d,\"load_ms\":%.2f,"
        "\"pp512_tps\":%.2f,\"pp1536_tps\":%.2f,"
        "\"head_512_ms\":%.2f,\"head_1536_ms\":%.2f,"
        "\"doc_512_ms\":%.2f,\"doc_1536_ms\":%.2f,"
        "\"docs_per_min_512\":%.2f,\"docs_per_min_1536\":%.2f,"
        "\"n_tokens_512\":%d,\"n_tokens_1536\":%d,"
        "\"label\":\"%s\",\"p_human\":%.4f,"
        "\"has_npu\":%s,\"has_lora\":%s,"
        "\"rss_mib\":%.1f,\"hwm_mib\":%.1f,"
        "\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, info.arch,
        bt->rel_gguf, (unsigned long long)model_bytes,
        n_runs, bt->n_threads, load_ms,
        pp512_med, pp1536_med,
        h512_med, h1536_med,
        tot512_med, tot1536_med,
        dpm512, dpm1536,
        res512.n_tokens, res1536.n_tokens,
        res512.label, res512.p_human,
        info.has_npu ? "true" : "false", info.has_lora ? "true" : "false",
        rss_mib, hwm_mib,
        cpu0_mhz, gpu_mhz, temp_c);

    free(txt511);
    free(txt1535);
    tripi_detect_close(det);
    tripi_engine_destroy(eng);
    return 0;
}

static uint64_t dir_tree_bytes(const char *dir_path) {
    DIR *d = opendir(dir_path);
    if (!d) return 0;
    uint64_t total = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        char child[2048];
        int n = snprintf(child, sizeof(child), "%s/%s", dir_path, ent->d_name);
        if (n <= 0 || (size_t)n >= sizeof(child)) continue;
        struct stat st;
        if (stat(child, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            total += dir_tree_bytes(child);
        } else if (S_ISREG(st.st_mode)) {
            total += (uint64_t)st.st_size;
        }
    }
    closedir(d);
    return total;
}

static int run_ideogram4_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char model_dir[1024];
    snprintf(model_dir, sizeof(model_dir), "%s/%s", root, bt->rel_gguf);
    if (!tripi_i4_is_model_dir(model_dir)) {
        fprintf(stderr, "[bench] SKIP %-28s (Ideogram 4 model dir not found)\n", bt->id);
        return 2;
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 16);
    int real_steps = (bt->n_decode >= 4) ? bt->n_decode : 4;
    const char *prompt =
        "A warm sunlit wooden workshop with brass tools and a glowing glass lantern, photorealistic editorial photography";

    /* Untimed warmup pass (1 real step) before timed multi-step runs */
    {
        TriPiIdeogram4GenConfig wcfg;
        tripi_i4_gen_config_preset(&wcfg, TRIPI_I4_PRESET_DEFAULT_20);
        wcfg.width     = 256;
        wcfg.height    = 256;
        wcfg.num_steps = 1;
        wcfg.seed      = 41;
        wcfg.n_threads = bt->n_threads;
        uint8_t *wpng = NULL;
        size_t wlen = 0u;
        TriPiIdeogram4Stats wst;
        memset(&wst, 0, sizeof(wst));
        char werr[256] = {0};
        int wrc = tripi_i4_generate_png(model_dir, prompt, &wcfg, &wpng, &wlen, &wst, werr, sizeof(werr));
        free(wpng);
        if (wrc != 0 || wlen <= 8u) {
            fprintf(stderr, "[bench] ERR  %-28s Ideogram 4 warmup failed: %s\n",
                    bt->id, werr[0] ? werr : "invalid PNG");
            return -1;
        }
    }

    double text_load_arr[16], step_arr[16], vae_arr[16], png_arr[16], wall_arr[16];
    size_t last_png_len = 0u;
    TriPiIdeogram4Stats last_i4st;
    memset(&last_i4st, 0, sizeof(last_i4st));

    for (int r = 0; r < n_runs; r++) {
        TriPiIdeogram4GenConfig gcfg;
        tripi_i4_gen_config_preset(&gcfg, TRIPI_I4_PRESET_DEFAULT_20);
        gcfg.width     = 256;
        gcfg.height    = 256;
        gcfg.num_steps = real_steps;
        gcfg.seed      = 42u + (uint64_t)r;
        gcfg.n_threads = bt->n_threads;

        uint8_t *png_buf = NULL;
        size_t png_len = 0u;
        TriPiIdeogram4Stats i4st;
        memset(&i4st, 0, sizeof(i4st));
        char err[256] = {0};

        double t0 = mono_sec();
        int rc = tripi_i4_generate_png(model_dir, prompt, &gcfg, &png_buf, &png_len, &i4st, err, sizeof(err));
        double wall_ms = (mono_sec() - t0) * 1e3;
        free(png_buf);
        if (rc != 0 || png_len <= 8u) {
            fprintf(stderr, "[bench] ERR  %-28s Ideogram 4 run %d/%d failed: %s\n",
                    bt->id, r + 1, n_runs, err[0] ? err : "invalid PNG");
            return -1;
        }
        text_load_arr[r] = (wall_ms > i4st.total_ms) ? (wall_ms - i4st.total_ms) : 0.0;
        step_arr[r]      = i4st.dit_step_avg_ms;
        vae_arr[r]       = i4st.vae_decode_ms;
        png_arr[r]       = i4st.png_encode_ms;
        wall_arr[r]      = wall_ms;
        last_png_len     = png_len;
        last_i4st        = i4st;
    }

    double med_tl   = median_dbl(text_load_arr, n_runs);
    double med_step = median_dbl(step_arr, n_runs);
    double med_vae  = median_dbl(vae_arr, n_runs);
    double med_png  = median_dbl(png_arr, n_runs);
    double med_wall = median_dbl(wall_arr, n_runs);

    uint64_t model_bytes = dir_tree_bytes(model_dir);
    double rss_mib = 0.0, hwm_mib = 0.0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    int cpu0_mhz = 0, gpu_mhz = 0;
    double temp_c = 0.0;
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    fprintf(stderr,
            "[bench] OK   %-28s 256x256 runs=%d (warmup=1) steps=%d (real, no extrap) | wall_med=%.2fs (step_med=%.1fms vae_med=%.1fms) | png=%zu B | hwm=%.0fMiB\n",
            bt->id, n_runs, last_i4st.steps_executed, med_wall / 1e3, med_step, med_vae, last_png_len, hwm_mib);

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"ideogram4\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"threads\":%d,"
        "\"width\":256,\"height\":256,\"steps_requested\":%d,\"steps_measured\":%d,\"teacache_skipped\":%d,"
        "\"extrapolated\":false,"
        "\"png_bytes\":%zu,\"text_and_load_med_ms\":%.2f,"
        "\"dit_step_256_med_ms\":%.2f,\"vae_256_med_ms\":%.2f,\"png_encode_med_ms\":%.2f,"
        "\"wall_med_ms\":%.2f,\"wall_med_s\":%.2f,"
        "\"weight_mib\":%.1f,\"rss_mib\":%.1f,\"hwm_mib\":%.1f,"
        "\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, bt->rel_gguf, (unsigned long long)model_bytes,
        n_runs, bt->n_threads,
        real_steps, last_i4st.steps_executed, last_i4st.teacache_skipped_steps,
        last_png_len, med_tl,
        med_step, med_vae, med_png,
        med_wall, med_wall / 1e3,
        (double)last_i4st.weight_bytes / (1024.0 * 1024.0), rss_mib, hwm_mib,
        cpu0_mhz, gpu_mhz, temp_c);
    return 0;
}

/* Deterministic 384x384 P6 PPM: white background, red circle, blue square, green rectangle. */
static uint8_t *build_shapes_ppm_384(int run_idx, size_t *out_len) {
    const int W = 384, H = 384;
    char hdr[64];
    int hlen = snprintf(hdr, sizeof(hdr), "P6\n%d %d\n255\n", W, H);
    if (hlen <= 0) return NULL;
    size_t pix_bytes = (size_t)W * (size_t)H * 3u;
    size_t tot = (size_t)hlen + pix_bytes;
    uint8_t *buf = (uint8_t *)malloc(tot);
    if (!buf) return NULL;
    memcpy(buf, hdr, (size_t)hlen);
    uint8_t *px = buf + hlen;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            uint8_t r = 255, g = 255, b = 255;
            int dx = x - 108, dy = y - 120;
            if (dx * dx + dy * dy <= 52 * 52) {
                r = 220; g = 30; b = 30;
            } else if (x >= 220 && x <= 324 && y >= 68 && y <= 172) {
                r = 30; g = 70; b = 220;
            } else if (x >= 80 && x <= 304 && y >= 236 && y <= 316) {
                r = 30; g = 180; b = 60;
            }
            size_t off = ((size_t)y * (size_t)W + (size_t)x) * 3u;
            px[off + 0] = r;
            px[off + 1] = g;
            px[off + 2] = b;
        }
    }
    /* Perturb 1 corner pixel per run so media cache digest is unique across timed runs. */
    px[pix_bytes - 1u] = (uint8_t)(255 - (run_idx & 0x3F));
    if (out_len) *out_len = tot;
    return buf;
}

static int run_vision_target_json(const BenchTarget *bt, const char *root, int runs,
                                  const BenchRunOpts *opts, TriPiJsonBuf *jb) {
    char gguf_path[1024], mmproj_path[1024], drafter_path[1024];
    snprintf(gguf_path, sizeof(gguf_path), "%s/%s", root, bt->rel_gguf);
    snprintf(mmproj_path, sizeof(mmproj_path), "%s/%s", root, bt->rel_mmproj);
    drafter_path[0] = '\0';
    if (!file_exists(gguf_path) || !file_exists(mmproj_path)) {
        fprintf(stderr, "[bench] SKIP %-28s (model or mmproj not found)\n", bt->id);
        return 2;
    }
    if (bt->rel_drafter && bt->rel_drafter[0]) {
        snprintf(drafter_path, sizeof(drafter_path), "%s/%s", root, bt->rel_drafter);
        if (!file_exists(drafter_path)) {
            fprintf(stderr, "[bench] SKIP %-28s (drafter not found)\n", bt->id);
            return 2;
        }
    }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path         = gguf_path;
    cfg.drafter_path      = drafter_path[0] ? drafter_path : NULL;
    cfg.n_threads         = bt->n_threads;
    cfg.tmax              = bt->tmax;
    cfg.kv_type           = bt->kv_type;
    cfg.gpu_head_policy   = TRIPI_POLICY_OFF;
    cfg.gpu_shared_policy = TRIPI_POLICY_OFF;
    cfg.npu_policy        = TRIPI_POLICY_OFF;
    cfg.load_mtp          = bt->use_mtp ? 1 : 0;

    double t_ld0 = mono_sec();
    TriPiEngine *eng = tripi_engine_create(&cfg);
    if (!eng) {
        fprintf(stderr, "[bench] ERR  %-28s failed to load engine\n", bt->id);
        return -1;
    }
    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);
    if (drafter_path[0] && !info.has_drafter) {
        fprintf(stderr, "[bench] ERR  %-28s drafter requested (%s) but engine failed to attach drafter\n",
                bt->id, bt->rel_drafter);
        tripi_engine_destroy(eng);
        return -1;
    }

    double t_mm0 = mono_sec();
    char merr[256] = {0};
    TriPiMmContext *mm = tripi_mm_open(mmproj_path, NULL, NULL,
                                       0, "/dev/video0", bt->n_threads,
                                       bt->vis_gpu_frac, 1, 0, merr, sizeof(merr));
    double mmproj_open_ms = (mono_sec() - t_mm0) * 1e3;
    double load_ms        = (mono_sec() - t_ld0) * 1e3;
    if (!mm) {
        fprintf(stderr, "[bench] ERR  %-28s tripi_mm_open failed: %s\n", bt->id, merr);
        tripi_engine_destroy(eng);
        return -1;
    }
    TriPiMmInfo mminfo;
    memset(&mminfo, 0, sizeof(mminfo));
    tripi_mm_info(mm, &mminfo);
    if (bt->vis_gpu_frac > 0.0f && !mminfo.gpu_active) {
        fprintf(stderr, "[bench] ERR  %-28s vis_gpu_frac=%.2f requested but vision GPU did not attach\n",
                bt->id, bt->vis_gpu_frac);
        tripi_mm_close(mm);
        tripi_engine_destroy(eng);
        return -1;
    }

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    const char *eff_tmpl = info.default_template[0] ? info.default_template : NULL;
    const char *const *stops = tripi_chat_stop_strings(info.arch, eff_tmpl);
    int n_stops = 0;
    if (stops) { while (stops[n_stops]) n_stops++; }

    int eff_max_new = (opts && opts->max_tokens_cap > 0) ? opts->max_tokens_cap : (bt->n_decode > 0 ? bt->n_decode : 128);
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    bench_apply_sampling_to_gp(&gp, opts, eff_max_new);
    gp.use_mtp        = bt->use_mtp;
    gp.mtp_policy     = bt->use_mtp ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    gp.pld_policy     = TRIPI_POLICY_OFF;
    gp.eagle3_policy  = TRIPI_POLICY_OFF;
    gp.use_drafter    = drafter_path[0] ? true : false;
    gp.drafter_policy = drafter_path[0] ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    gp.drafter_k      = bt->drafter_k;
    gp.stop_strings   = stops;
    gp.n_stop_strings = n_stops;

    TriPiCanonSampler cs;
    memset(&cs, 0, sizeof(cs));
    tripi_canonicalize_sampler(&gp, info.vocab, &cs);
    if (opts && opts->sampled && cs.greedy) {
        fprintf(stderr, "[bench] ERR  %-28s --sampled requested but canonicalized sampler is greedy\n", bt->id);
        tripi_mm_close(mm);
        tripi_engine_destroy(eng);
        return -1;
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 16);
    double enc_arr[16], prep_arr[16], pp_arr[16], ttft_arr[16];
    double dec_arr[16], tau_arr[16], itl50_arr[16], pass50_arr[16], e2e_arr[16], gen_arr[16];
    double sum_enc = 0.0, best_enc = 1e18;
    double sum_pp = 0.0, best_pp = 0.0;
    double sum_dec = 0.0, best_dec = 0.0;
    int last_vis_toks = 0, last_prompt_toks = 0, last_gen_toks = 0;
    int min_gen_toks = 0, max_gen_toks = 0, early_stop_runs = 0;
    char last_finish[32] = "unknown";

    /* r == -1 is an untimed warmup pass (ViT + splice + prefill/decode) before timed runs 0..n_runs-1 */
    for (int r = -1; r < n_runs; r++) {
        int img_seed = (r < 0) ? 99 : r;
        size_t ppm_len = 0;
        uint8_t *ppm = build_shapes_ppm_384(img_seed, &ppm_len);
        if (!ppm) { tripi_mm_close(mm); tripi_engine_destroy(eng); return -1; }
        size_t b64_len = 0;
        char *b64 = tripi_base64_encode(ppm, ppm_len, &b64_len);
        free(ppm);
        if (!b64) { tripi_mm_close(mm); tripi_engine_destroy(eng); return -1; }

        TriPiJsonBuf mb;
        tripi_jb_init(&mb, b64_len + 512u);
        tripi_jb_puts(&mb, "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/x-portable-pixmap;base64,");
        tripi_jb_raw(&mb, b64, b64_len);
        tripi_jb_puts(&mb, "\"}},{\"type\":\"text\",\"text\":\"Describe every geometric shape, its color, position, relative size, spatial arrangement, and background details in this image thoroughly across several paragraphs.\"}]}]");
        free(b64);

        TriPiJson *jmsgs = tripi_json_parse(mb.buf, mb.len);
        tripi_jb_free(&mb);
        TriPiMmPrepared mprep;
        memset(&mprep, 0, sizeof(mprep));
        int mrc = jmsgs ? tripi_mm_prepare_messages(mm, jmsgs, info.H, &mprep, merr, sizeof(merr)) : -1;
        tripi_json_free(jmsgs);
        if (mrc != 0) {
            fprintf(stderr, "[bench] ERR  %-28s multimodal prepare failed: %s\n", bt->id, merr);
            tripi_mm_prepared_free(&mprep);
            tripi_mm_close(mm);
            tripi_engine_destroy(eng);
            return -1;
        }

        size_t final_len = 0;
        char *rendered = tripi_chat_render(info.arch, eff_tmpl, mprep.text_msgs, mprep.n_messages, false, &final_len);
        if (!rendered) {
            tripi_mm_prepared_free(&mprep);
            tripi_mm_close(mm);
            tripi_engine_destroy(eng);
            return -1;
        }

        int32_t *prompt_ids = NULL;
        float *prompt_embeds = NULL;
        int32_t n_prompt_toks = 0;
        if (tripi_mm_splice_prompt(info.arch, tripi_engine_gguf(eng), tok,
                                   rendered, final_len, &mprep, info.H, info.tmax,
                                   &prompt_ids, &prompt_embeds, &n_prompt_toks, merr, sizeof(merr)) != 0) {
            fprintf(stderr, "[bench] ERR  %-28s multimodal splice failed: %s\n", bt->id, merr);
            free(rendered);
            tripi_mm_prepared_free(&mprep);
            tripi_mm_close(mm);
            tripi_engine_destroy(eng);
            return -1;
        }
        free(rendered);

        tripi_engine_reset(eng);
        int32_t *mrope_pos = NULL;
        int32_t mrope_delta = 0;
        if (mprep.vis_arch == 6 /* TRIPI_VIS_ARCH_MINICPMV47 */) {
            int32_t sec[3] = { 11, 11, 10 };
            const TriPiGguf *eg = tripi_engine_gguf(eng);
            int64_t rot_dim = eg ? tripi_gguf_arch_i64(eg, "rope.dimension_count", 0) : 0;
            if (rot_dim <= 0 && eg) rot_dim = tripi_gguf_arch_i64(eg, "attention.key_length", 0);
            int64_t half_lim = (rot_dim > 0) ? (rot_dim / 2) : 256;
            if (half_lim > 256) half_lim = 256;
            bool sec_ok = (half_lim > 0);
            const TriPiGgufKv *ks = eg ? tripi_gguf_arch_kv(eg, "rope.dimension_sections") : NULL;
            if (ks) {
                if (ks->vtype != TRIPI_GGUF_TYPE_ARRAY || ks->v.arr.count < 3u) {
                    sec_ok = false;
                } else {
                    int64_t s0 = tripi_gguf_arr_i64(&ks->v.arr, 0);
                    int64_t s1 = tripi_gguf_arr_i64(&ks->v.arr, 1);
                    int64_t s2 = tripi_gguf_arr_i64(&ks->v.arr, 2);
                    if (s0 <= 0 || s1 <= 0 || s2 <= 0 ||
                        s0 > half_lim || s1 > half_lim || s2 > half_lim ||
                        s0 + s1 + s2 > half_lim) {
                        sec_ok = false;
                    } else {
                        sec[0] = (int32_t)s0; sec[1] = (int32_t)s1; sec[2] = (int32_t)s2;
                    }
                }
            } else if ((int64_t)sec[0] + (int64_t)sec[1] + (int64_t)sec[2] > half_lim) {
                sec_ok = false;
            }
            if (!sec_ok ||
                tripi_mm_compute_canvas_mrope(tok, &mprep, prompt_ids, n_prompt_toks,
                                              &mrope_pos, &mrope_delta) != 0 || !mrope_pos ||
                tripi_engine_set_mrope(eng, mrope_pos, n_prompt_toks, mrope_delta, sec) != 0) {
                fprintf(stderr, "[bench] ERR  %-28s Canvas M-RoPE setup/install failed\n", bt->id);
                tripi_engine_clear_mrope(eng);
                free(mrope_pos);
                free(prompt_ids);
                free(prompt_embeds);
                tripi_mm_prepared_free(&mprep);
                tripi_mm_close(mm);
                tripi_engine_destroy(eng);
                return -1;
            }
        }
        TriPiGenStats st;
        memset(&st, 0, sizeof(st));
        int grc = tripi_engine_generate_embeds(eng, prompt_ids, prompt_embeds, n_prompt_toks,
                                               &gp, NULL, NULL, NULL, NULL, &st);
        if (mrope_pos) {
            tripi_engine_clear_mrope(eng);
            free(mrope_pos);
        }
        free(prompt_ids);
        free(prompt_embeds);

        if (grc != 0) {
            fprintf(stderr, "[bench] ERR  %-28s generate_embeds failed (rc=%d)\n", bt->id, grc);
            tripi_mm_prepared_free(&mprep);
            tripi_mm_close(mm);
            tripi_engine_destroy(eng);
            return -1;
        }

        if (r < 0) {
            tripi_mm_prepared_free(&mprep);
            continue;
        }

        enc_arr[r]    = mprep.encode_ms;
        prep_arr[r]   = mprep.prep_ms;
        pp_arr[r]     = st.pp_tps;
        ttft_arr[r]   = st.ttft_ms;
        dec_arr[r]    = st.decode_tps;
        tau_arr[r]    = (st.toks_per_pass > 0.0) ? st.toks_per_pass : 1.0;
        itl50_arr[r]  = st.itl_p50_ms;
        pass50_arr[r] = st.pass_p50_ms;
        e2e_arr[r]    = mprep.encode_ms + (st.prefill_s + st.decode_s) * 1e3;
        gen_arr[r]    = (double)st.generated_tokens;

        sum_enc += mprep.encode_ms;
        if (mprep.encode_ms < best_enc) best_enc = mprep.encode_ms;
        sum_pp += st.pp_tps;
        if (st.pp_tps > best_pp) best_pp = st.pp_tps;
        sum_dec += st.decode_tps;
        if (st.decode_tps > best_dec) best_dec = st.decode_tps;
        last_vis_toks    = mprep.n_vis_tokens;
        last_prompt_toks = n_prompt_toks;
        last_gen_toks    = st.generated_tokens;
        if (r == 0 || st.generated_tokens < min_gen_toks) min_gen_toks = st.generated_tokens;
        if (r == 0 || st.generated_tokens > max_gen_toks) max_gen_toks = st.generated_tokens;
        if (strcmp(st.finish_reason, "stop") == 0 || st.generated_tokens < gp.max_new) early_stop_runs++;
        snprintf(last_finish, sizeof(last_finish), "%s", st.finish_reason[0] ? st.finish_reason : "unknown");

        tripi_mm_prepared_free(&mprep);
    }

    uint64_t model_bytes = 0, mmproj_bytes = 0, drafter_bytes = 0;
    char model_fhash[TRIPI_SHA256_HEX], drafter_fhash[TRIPI_SHA256_HEX];
    drafter_fhash[0] = '\0';
    hash_path_and_size(gguf_path, &model_bytes, model_fhash);
    struct stat mst;
    if (stat(mmproj_path, &mst) == 0) mmproj_bytes = (uint64_t)mst.st_size;
    if (drafter_path[0]) hash_path_and_size(drafter_path, &drafter_bytes, drafter_fhash);

    double rss_mib = 0.0, hwm_mib = 0.0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    int cpu0_mhz = 0, gpu_mhz = 0;
    double temp_c = 0.0;
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    double med_enc    = median_dbl(enc_arr, n_runs);
    double med_prep   = median_dbl(prep_arr, n_runs);
    double med_pp     = median_dbl(pp_arr, n_runs);
    double med_ttft   = median_dbl(ttft_arr, n_runs);
    double med_dec    = median_dbl(dec_arr, n_runs);
    double med_tau    = median_dbl(tau_arr, n_runs);
    double med_itl50  = median_dbl(itl50_arr, n_runs);
    double med_pass50 = median_dbl(pass50_arr, n_runs);
    double med_e2e    = median_dbl(e2e_arr, n_runs);

    fprintf(stderr,
            "[bench] OK   %-28s vit=%.1f ms (gpu=%d, %d vis/%d tot tok) | pp=%.2f tg=%.2f tok/s (tau=%.2f gen=%d) | e2e=%.1f ms | rss=%.0fMiB\n",
            bt->id, med_enc, mminfo.gpu_active ? 1 : 0, last_vis_toks, last_prompt_toks,
            med_pp, med_dec, med_tau, last_gen_toks, med_e2e, rss_mib);

    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, bt->id);
    tripi_jb_puts(jb, ",\"config_class\":");
    tripi_jb_cstr(jb, bt->config_class);
    tripi_jb_puts(jb, ",\"arch\":");
    tripi_jb_cstr(jb, info.arch);
    tripi_jb_puts(jb, ",\"model_rel_path\":");
    tripi_jb_cstr(jb, bt->rel_gguf);
    tripi_jb_printf(jb, ",\"model_size_bytes\":%llu,\"model_hash\":", (unsigned long long)model_bytes);
    tripi_jb_cstr(jb, info.model_fp[0] ? info.model_fp : model_fhash);
    tripi_jb_puts(jb, ",\"mmproj_rel_path\":");
    tripi_jb_cstr(jb, bt->rel_mmproj);
    if (drafter_path[0]) {
        tripi_jb_puts(jb, ",\"drafter_rel_path\":");
        tripi_jb_cstr(jb, bt->rel_drafter);
        tripi_jb_printf(jb, ",\"drafter_size_bytes\":%llu,\"drafter_hash\":", (unsigned long long)drafter_bytes);
        tripi_jb_cstr(jb, drafter_fhash);
    }
    tripi_jb_printf(jb,
        ",\"mmproj_size_bytes\":%llu,\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"kv_type\":%d,\"threads\":%d"
        ",\"load_ms\":%.2f,\"mmproj_open_ms\":%.2f"
        ",\"vis_w\":384,\"vis_h\":384,\"vis_tokens\":%d,\"prompt_tokens\":%d"
        ",\"vis_encode_med_ms\":%.2f,\"vis_encode_avg_ms\":%.2f,\"vis_encode_best_ms\":%.2f,\"vis_prep_med_ms\":%.2f"
        ",\"pp_med_tps\":%.2f,\"pp_avg_tps\":%.2f,\"pp_best_tps\":%.2f,\"ttft_med_ms\":%.2f"
        ",\"tg_tokens\":%d,\"tg_med_tps\":%.2f,\"tg_avg_tps\":%.2f,\"tg_best_tps\":%.2f,\"tau_med\":%.3f"
        ",\"itl_p50_ms\":%.2f,\"pass_p50_ms\":%.2f,\"e2e_med_ms\":%.2f"
        ",\"has_mtp\":%s,\"has_drafter\":%s,\"drafter_k\":%d,\"has_vis_gpu\":%s"
        ",\"kv_mib\":%.2f,\"rss_mib\":%.1f,\"hwm_mib\":%.1f"
        ",\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f",
        (unsigned long long)mmproj_bytes, n_runs, info.kv_type, bt->n_threads,
        load_ms, mmproj_open_ms,
        last_vis_toks, last_prompt_toks,
        med_enc, sum_enc / (double)n_runs, best_enc, med_prep,
        med_pp, sum_pp / (double)n_runs, best_pp, med_ttft,
        last_gen_toks, med_dec, sum_dec / (double)n_runs, best_dec, med_tau,
        med_itl50, med_pass50, med_e2e,
        (info.has_mtp && bt->use_mtp) ? "true" : "false",
        (info.has_drafter && drafter_path[0]) ? "true" : "false",
        bt->drafter_k,
        mminfo.gpu_active ? "true" : "false",
        (double)info.kv_bytes / (1024.0 * 1024.0), rss_mib, hwm_mib,
        cpu0_mhz, gpu_mhz, temp_c);
    bench_emit_sampling_json(jb, &gp, &cs, opts);
    tripi_jb_printf(jb,
        ",\"effective_controls\":{\"requested_output_cap\":%d,\"effective_output_cap\":%d"
        ",\"realized_output_med\":%.1f,\"realized_output_min\":%d,\"realized_output_max\":%d"
        ",\"early_stop_runs\":%d,\"last_finish_reason\":",
        gp.max_new, gp.max_new,
        median_dbl(gen_arr, n_runs), min_gen_toks, max_gen_toks, early_stop_runs);
    tripi_jb_cstr(jb, last_finish);
    tripi_jb_printf(jb, ",\"effective_spec_mode\":\"%s\",\"effective_tmax\":%d}}",
                    bench_spec_mode_str(&info, &gp), info.tmax);

    tripi_mm_close(mm);
    tripi_engine_destroy(eng);
    return 0;
}

/* ============================================================================
 * Phase 5 & Phase 4B Workload Benchmark Runners (Warmup + runs >= 3 + Medians)
 * ============================================================================ */

static bool resolve_bench_candidate_path(const char *root, const char *rel_primary,
                                         const char *const *extra_rels, size_t n_extra,
                                         bool require_file, char *out, size_t out_cap,
                                         char *out_rel, size_t out_rel_cap) {
    char cand[1024];
    if (rel_primary && rel_primary[0]) {
        snprintf(cand, sizeof(cand), "%s/%s", root, rel_primary);
        if (require_file ? file_exists(cand) : path_exists(cand)) {
            snprintf(out, out_cap, "%s", cand);
            if (out_rel && out_rel_cap > 0u) snprintf(out_rel, out_rel_cap, "%s", rel_primary);
            return true;
        }
    }
    for (size_t i = 0u; i < n_extra; i++) {
        if (!extra_rels[i] || !extra_rels[i][0]) continue;
        snprintf(cand, sizeof(cand), "%s/%s", root, extra_rels[i]);
        if (require_file ? file_exists(cand) : path_exists(cand)) {
            snprintf(out, out_cap, "%s", cand);
            if (out_rel && out_rel_cap > 0u) snprintf(out_rel, out_rel_cap, "%s", extra_rels[i]);
            return true;
        }
    }
    return false;
}

static bool resolve_optional_staged_target(const BenchTarget *bt, const char *root,
                                           char *out_path, size_t out_cap,
                                           char *out_rel, size_t out_rel_cap) {
    if (strcmp(bt->id, "whisper-small") == 0) {
        static const char *const ALTS[] = { "bench_models/whisper-small", "audio/whisper-small", "whisper/whisper-small" };
        return resolve_bench_candidate_path(root, bt->rel_gguf, ALTS, sizeof(ALTS) / sizeof(ALTS[0]), false, out_path, out_cap, out_rel, out_rel_cap);
    }
    if (strcmp(bt->id, "whisper-large-v3-turbo") == 0) {
        static const char *const ALTS[] = { "bench_models/whisper-large-v3-turbo", "audio/whisper-large-v3-turbo", "whisper/whisper-large-v3-turbo" };
        return resolve_bench_candidate_path(root, bt->rel_gguf, ALTS, sizeof(ALTS) / sizeof(ALTS[0]), false, out_path, out_cap, out_rel, out_rel_cap);
    }
    if (strcmp(bt->id, "kokoro-82m") == 0) {
        static const char *const ALTS[] = { "bench_models/kokoro-82m", "audio/kokoro-82m", "tts/kokoro-82m" };
        return resolve_bench_candidate_path(root, bt->rel_gguf, ALTS, sizeof(ALTS) / sizeof(ALTS[0]), false, out_path, out_cap, out_rel, out_rel_cap);
    }
    if (strcmp(bt->id, "wan21-1.3b-t2v") == 0) {
        static const char *const ALTS[] = { "bench_models/wan2.1-t2v-1.3b", "video/wan2.1-t2v-1.3b", "Wan2.1-T2V-1.3B-Diffusers" };
        return resolve_bench_candidate_path(root, bt->rel_gguf, ALTS, sizeof(ALTS) / sizeof(ALTS[0]), false, out_path, out_cap, out_rel, out_rel_cap);
    }
    if (strcmp(bt->id, "anima-edit") == 0) {
        static const char *const ALTS[] = { "bench_models/anima-gem-2.9b" };
        return resolve_bench_candidate_path(root, bt->rel_gguf, ALTS, sizeof(ALTS) / sizeof(ALTS[0]), false, out_path, out_cap, out_rel, out_rel_cap);
    }
    if (strcmp(bt->id, "bge-small-embed") == 0) {
        static const char *const ALTS[] = {
            "bge-small-en-v1.5-f32.gguf",
            "bench_models/bge-small-en-v1.5/bge-small-en-v1.5-f32.gguf",
            "bench_models/bge-small-en-v1.5-f32.gguf",
            "embeddings/bge-small-en-v1.5/bge-small-en-v1.5-f32.gguf",
            "embeddings/bge-small-en-v1.5-f32.gguf"
        };
        return resolve_bench_candidate_path(root, bt->rel_gguf, ALTS, sizeof(ALTS) / sizeof(ALTS[0]), true, out_path, out_cap, out_rel, out_rel_cap);
    }
    if (strcmp(bt->id, "minilm-rerank") == 0) {
        static const char *const ALTS[] = {
            "ms-marco-MiniLM-L-6-v2-f32.gguf",
            "ms-marco-MiniLM-L-6-v2/ms-marco-MiniLM-L-6-v2-f32.gguf",
            "rerankers/ms-marco-MiniLM-L-6-v2-f32.gguf",
            "rerank/ms-marco-MiniLM-L-6-v2/ms-marco-MiniLM-L-6-v2-f32.gguf",
            "rerank/ms-marco-MiniLM-L-6-v2-f32.gguf",
            "bench_models/rerankers/ms-marco-MiniLM-L-6-v2/ms-marco-MiniLM-L-6-v2-f32.gguf",
            "bench_models/ms-marco-MiniLM-L-6-v2/ms-marco-MiniLM-L-6-v2-f32.gguf",
            "bench_models/ms-marco-MiniLM-L-6-v2-f32.gguf"
        };
        return resolve_bench_candidate_path(root, bt->rel_gguf, ALTS, sizeof(ALTS) / sizeof(ALTS[0]), true, out_path, out_cap, out_rel, out_rel_cap);
    }
    if (strcmp(bt->id, "ernie-0.3b-lora-train") == 0) {
        static const char *const ALTS[] = {
            "ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf",
            "ERNIE-4.5-0.3B-PT-Q8_0.gguf"
        };
        return resolve_bench_candidate_path(root, bt->rel_gguf, ALTS, sizeof(ALTS) / sizeof(ALTS[0]), true, out_path, out_cap, out_rel, out_rel_cap);
    }
    snprintf(out_path, out_cap, "%s/%s", root, bt->rel_gguf);
    if (out_rel && out_rel_cap > 0u) snprintf(out_rel, out_rel_cap, "%s", bt->rel_gguf ? bt->rel_gguf : "");
    return path_exists(out_path);
}

static int run_whisper_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char model_path[1024], model_rel[512] = {0};
    if (!resolve_optional_staged_target(bt, root, model_path, sizeof(model_path), model_rel, sizeof(model_rel))) {
        fprintf(stderr, "[bench] SKIP %-28s (Whisper checkpoint not found)\n", bt->id);
        return 2;
    }

    TriPiWhisperLoadOptions lopts;
    tripi_whisper_load_options_default(&lopts);
    lopts.n_threads = bt->n_threads;
    lopts.model_id  = bt->id;

    char err[256] = {0};
    double t_ld0 = mono_sec();
    TriPiWhisper *w = NULL;
    if (tripi_whisper_load(model_path, &lopts, &w, err, sizeof(err)) != TRIPI_AUDIO_OK || !w) {
        fprintf(stderr, "[bench] ERR  %-28s tripi_whisper_load failed: %s\n", bt->id, err);
        return -1;
    }
    double load_ms = (mono_sec() - t_ld0) * 1e3;
    const TriPiWhisperConfig *wcfg = tripi_whisper_config(w);

    /* Deterministic 5.0 s 16 kHz voiced multi-harmonic synthetic audio clip */
    const uint32_t sr = 16000u;
    const double audio_dur_s = 5.0;
    const size_t n_samples = (size_t)(sr * 5u);
    float *pcm = (float *)malloc(n_samples * sizeof(float));
    if (!pcm) { tripi_whisper_free(w); return -1; }
    for (size_t i = 0u; i < n_samples; i++) {
        double t = (double)i / (double)sr;
        double env = 0.5 + 0.5 * sin(2.0 * 3.14159265358979323846 * 3.2 * t);
        double sig = 0.35 * sin(2.0 * 3.14159265358979323846 * 165.0 * t)
                   + 0.22 * sin(2.0 * 3.14159265358979323846 * 495.0 * t)
                   + 0.14 * sin(2.0 * 3.14159265358979323846 * 1120.0 * t);
        pcm[i] = (float)(env * sig);
    }

    TriPiWhisperDecodeOptions dopts;
    tripi_whisper_decode_options_default(&dopts);
    snprintf(dopts.language, sizeof(dopts.language), "en");
    dopts.temperatures[0] = 0.0f;
    dopts.n_temperatures  = 1u;

    /* Warmup */
    {
        TriPiAsrResult wres;
        memset(&wres, 0, sizeof(wres));
        TriPiAudioError wrc = tripi_whisper_transcribe_pcm(w, pcm, n_samples, sr, &dopts, NULL, &wres, err, sizeof(err));
        tripi_audio_asr_result_free(&wres);
        if (wrc != TRIPI_AUDIO_OK) {
            fprintf(stderr, "[bench] ERR  %-28s warmup transcribe failed: %s\n", bt->id, err);
            free(pcm); tripi_whisper_free(w); return -1;
        }
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 16);
    double ms_arr[16], rtf_arr[16];
    for (int r = 0; r < n_runs; r++) {
        TriPiAsrResult res;
        memset(&res, 0, sizeof(res));
        double t0 = mono_sec();
        TriPiAudioError rc = tripi_whisper_transcribe_pcm(w, pcm, n_samples, sr, &dopts, NULL, &res, err, sizeof(err));
        double dt_s = mono_sec() - t0;
        tripi_audio_asr_result_free(&res);
        if (rc != TRIPI_AUDIO_OK) {
            fprintf(stderr, "[bench] ERR  %-28s run %d/%d failed: %s\n", bt->id, r + 1, n_runs, err);
            free(pcm); tripi_whisper_free(w); return -1;
        }
        ms_arr[r]  = dt_s * 1e3;
        rtf_arr[r] = dt_s / audio_dur_s;
    }

    double med_ms  = median_dbl(ms_arr, n_runs);
    double med_rtf = median_dbl(rtf_arr, n_runs);
    double x_rt    = (med_rtf > 1e-9) ? (1.0 / med_rtf) : 0.0;
    uint64_t model_bytes = dir_tree_bytes(model_path);
    if (model_bytes == 0u) {
        struct stat st;
        if (stat(model_path, &st) == 0) model_bytes = (uint64_t)st.st_size;
    }
    double rss_mib = 0.0, hwm_mib = 0.0, temp_c = 0.0;
    int cpu0_mhz = 0, gpu_mhz = 0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    fprintf(stderr, "[bench] OK   %-28s runs=%d (warmup=1) n_mels=%u | %.1fs audio -> med=%.1fms (RTF=%.3f, %.2fx RT) | rss=%.0fMiB hwm=%.0fMiB\n",
            bt->id, n_runs, wcfg ? wcfg->n_mels : 0u, audio_dur_s, med_ms, med_rtf, x_rt, rss_mib, hwm_mib);

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"whisper\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"threads\":%d,"
        "\"n_mels\":%u,\"d_model\":%u,\"n_enc_layers\":%u,\"n_dec_layers\":%u,"
        "\"load_ms\":%.2f,\"audio_dur_s\":%.2f,\"transcribe_med_ms\":%.2f,"
        "\"rtf_med\":%.4f,\"x_realtime_med\":%.2f,"
        "\"rss_mib\":%.1f,\"hwm_mib\":%.1f,\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, model_rel[0] ? model_rel : bt->rel_gguf, (unsigned long long)model_bytes,
        n_runs, bt->n_threads,
        wcfg ? wcfg->n_mels : 0u, wcfg ? wcfg->d_model : 0u,
        wcfg ? wcfg->n_enc_layers : 0u, wcfg ? wcfg->n_dec_layers : 0u,
        load_ms, audio_dur_s, med_ms, med_rtf, x_rt,
        rss_mib, hwm_mib, cpu0_mhz, gpu_mhz, temp_c);

    free(pcm);
    tripi_whisper_free(w);
    return 0;
}

static int run_kokoro_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char model_path[1024], model_rel[512] = {0};
    if (!resolve_optional_staged_target(bt, root, model_path, sizeof(model_path), model_rel, sizeof(model_rel))) {
        fprintf(stderr, "[bench] SKIP %-28s (Kokoro-82M checkpoint not found)\n", bt->id);
        return 2;
    }

    TriPiKokoroLoadOptions lopts;
    tripi_kokoro_load_options_default(&lopts);
    lopts.n_threads = bt->n_threads;
    lopts.model_id  = bt->id;

    char err[256] = {0};
    double t_ld0 = mono_sec();
    TriPiKokoro *k = NULL;
    if (tripi_kokoro_load(model_path, &lopts, &k, err, sizeof(err)) != TRIPI_AUDIO_OK || !k) {
        fprintf(stderr, "[bench] ERR  %-28s tripi_kokoro_load failed: %s\n", bt->id, err);
        return -1;
    }
    double load_ms = (mono_sec() - t_ld0) * 1e3;

    const char *tts_text =
        "Heterogeneous edge inference runs speech synthesis cleanly in pure C eleven on ARM sixty-four cores without Python.";
    TriPiKokoroSynthOptions sopts;
    tripi_kokoro_synth_options_default(&sopts);
    sopts.voice = (tripi_kokoro_num_voices(k) > 0u) ? tripi_kokoro_voice_name(k, 0u) : "af_heart";
    sopts.speed = 1.0f;
    sopts.seed  = 42ULL;

    /* Warmup */
    {
        float *wpcm = NULL;
        size_t wns = 0u;
        TriPiAudioError wrc = tripi_kokoro_synthesize_pcm(k, tts_text, &sopts, NULL, &wpcm, &wns, err, sizeof(err));
        free(wpcm);
        if (wrc != TRIPI_AUDIO_OK || wns == 0u) {
            fprintf(stderr, "[bench] ERR  %-28s warmup synth failed: %s\n", bt->id, err);
            tripi_kokoro_free(k); return -1;
        }
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 16);
    double ms_arr[16], dur_arr[16], rtf_arr[16];
    for (int r = 0; r < n_runs; r++) {
        float *pcm = NULL;
        size_t ns = 0u;
        sopts.seed = 42ULL + (uint64_t)r;
        double t0 = mono_sec();
        TriPiAudioError rc = tripi_kokoro_synthesize_pcm(k, tts_text, &sopts, NULL, &pcm, &ns, err, sizeof(err));
        double dt_s = mono_sec() - t0;
        free(pcm);
        if (rc != TRIPI_AUDIO_OK || ns == 0u) {
            fprintf(stderr, "[bench] ERR  %-28s synth run %d/%d failed: %s\n", bt->id, r + 1, n_runs, err);
            tripi_kokoro_free(k); return -1;
        }
        double dur_s = (double)ns / (double)TRIPI_KOKORO_SAMPLE_RATE;
        ms_arr[r]  = dt_s * 1e3;
        dur_arr[r] = dur_s;
        rtf_arr[r] = (dur_s > 1e-9) ? (dt_s / dur_s) : 0.0;
    }

    double med_ms  = median_dbl(ms_arr, n_runs);
    double med_dur = median_dbl(dur_arr, n_runs);
    double med_rtf = median_dbl(rtf_arr, n_runs);
    double x_rt    = (med_rtf > 1e-9) ? (1.0 / med_rtf) : 0.0;
    uint64_t model_bytes = dir_tree_bytes(model_path);
    double rss_mib = 0.0, hwm_mib = 0.0, temp_c = 0.0;
    int cpu0_mhz = 0, gpu_mhz = 0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    fprintf(stderr, "[bench] OK   %-28s runs=%d (warmup=1) voice=%s | med=%.1fms -> %.2fs @ 24kHz (RTF=%.3f, %.2fx RT) | rss=%.0fMiB hwm=%.0fMiB\n",
            bt->id, n_runs, sopts.voice ? sopts.voice : "default", med_ms, med_dur, med_rtf, x_rt, rss_mib, hwm_mib);

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"kokoro-82m\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"threads\":%d,"
        "\"sample_rate\":%u,\"load_ms\":%.2f,\"synth_med_ms\":%.2f,"
        "\"audio_dur_med_s\":%.3f,\"rtf_med\":%.4f,\"x_realtime_med\":%.2f,"
        "\"rss_mib\":%.1f,\"hwm_mib\":%.1f,\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, model_rel[0] ? model_rel : bt->rel_gguf, (unsigned long long)model_bytes,
        n_runs, bt->n_threads, (unsigned)TRIPI_KOKORO_SAMPLE_RATE,
        load_ms, med_ms, med_dur, med_rtf, x_rt,
        rss_mib, hwm_mib, cpu0_mhz, gpu_mhz, temp_c);

    tripi_kokoro_free(k);
    return 0;
}

static int run_wan21_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char model_dir[1024], model_rel[512] = {0};
    if (!resolve_optional_staged_target(bt, root, model_dir, sizeof(model_dir), model_rel, sizeof(model_rel)) ||
        !tripi_wan21_is_model_dir(model_dir)) {
        fprintf(stderr, "[bench] SKIP %-28s (Wan 2.1 1.3B model dir not found)\n", bt->id);
        return 2;
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 8);
    uint32_t steps = (bt->n_decode >= 4) ? (uint32_t)bt->n_decode : 4u;
    const char *prompt = "A calm mountain lake at sunrise with gentle ripples and warm golden light";

    /* Untimed warmup pass (2 steps, short 5-frame clip) */
    {
        TriPiWan21GenConfig wcfg;
        tripi_wan21_config_default(&wcfg);
        wcfg.prompt    = prompt;
        wcfg.width     = 256u;
        wcfg.height    = 160u;
        wcfg.n_frames  = 5u;
        wcfg.fps       = 16u;
        wcfg.steps     = 2u;
        wcfg.cfg_scale = 5.0f;
        wcfg.seed      = 41ULL;
        wcfg.n_threads = bt->n_threads;
        wcfg.format    = TRIPI_VIDEO_FMT_AVI_MJPEG;
        TriPiVideoAsyncOutput wout;
        memset(&wout, 0, sizeof(wout));
        TriPiWan21Stats wst;
        memset(&wst, 0, sizeof(wst));
        char werr[256] = {0};
        TriPiVideoError wrc = tripi_wan21_generate(model_dir, &wcfg, &wout, &wst, werr, sizeof(werr));
        tripi_video_async_output_free(&wout);
        if (wrc != TRIPI_VIDEO_OK) {
            fprintf(stderr, "[bench] ERR  %-28s Wan 2.1 warmup failed: %s\n", bt->id, werr);
            return -1;
        }
    }

    double txt_arr[8], dit_arr[8], vae_arr[8], mux_arr[8], tot_arr[8];
    double s1_rss_arr[8], s2_rss_arr[8], s3_rss_arr[8];
    uint64_t sim_peak_w = 0u;
    size_t last_avi_bytes = 0u;

    for (int r = 0; r < n_runs; r++) {
        TriPiWan21GenConfig gcfg;
        tripi_wan21_config_default(&gcfg);
        gcfg.prompt    = prompt;
        gcfg.width     = 256u;
        gcfg.height    = 160u;
        gcfg.n_frames  = 5u;
        gcfg.fps       = 16u;
        gcfg.steps     = steps;
        gcfg.cfg_scale = 5.0f;
        gcfg.seed      = 42ULL + (uint64_t)r;
        gcfg.n_threads = bt->n_threads;
        gcfg.format    = TRIPI_VIDEO_FMT_AVI_MJPEG;

        TriPiVideoAsyncOutput out;
        memset(&out, 0, sizeof(out));
        TriPiWan21Stats st;
        memset(&st, 0, sizeof(st));
        char err[256] = {0};
        TriPiVideoError rc = tripi_wan21_generate(model_dir, &gcfg, &out, &st, err, sizeof(err));
        last_avi_bytes = out.data_len;
        tripi_video_async_output_free(&out);
        if (rc != TRIPI_VIDEO_OK) {
            fprintf(stderr, "[bench] ERR  %-28s Wan 2.1 run %d/%d failed: %s\n", bt->id, r + 1, n_runs, err);
            return -1;
        }
        txt_arr[r]    = st.text_encode_ms;
        dit_arr[r]    = st.dit_ms;
        vae_arr[r]    = st.vae_ms;
        mux_arr[r]    = st.mux_ms;
        tot_arr[r]    = st.total_ms;
        s1_rss_arr[r] = (double)st.peak_rss_stage1_bytes / (1024.0 * 1024.0);
        s2_rss_arr[r] = (double)st.peak_rss_stage2_bytes / (1024.0 * 1024.0);
        s3_rss_arr[r] = (double)st.peak_rss_stage3_bytes / (1024.0 * 1024.0);
        if (st.simultaneous_peak_weight_bytes > sim_peak_w) sim_peak_w = st.simultaneous_peak_weight_bytes;
    }

    double med_txt = median_dbl(txt_arr, n_runs);
    double med_dit = median_dbl(dit_arr, n_runs);
    double med_vae = median_dbl(vae_arr, n_runs);
    double med_mux = median_dbl(mux_arr, n_runs);
    double med_tot = median_dbl(tot_arr, n_runs);
    double med_s1  = median_dbl(s1_rss_arr, n_runs);
    double med_s2  = median_dbl(s2_rss_arr, n_runs);
    double med_s3  = median_dbl(s3_rss_arr, n_runs);

    uint64_t model_bytes = dir_tree_bytes(model_dir);
    double rss_mib = 0.0, hwm_mib = 0.0, temp_c = 0.0;
    int cpu0_mhz = 0, gpu_mhz = 0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    fprintf(stderr,
            "[bench] OK   %-28s runs=%d (warmup=1) 256x160x5f steps=%u | tot=%.2fs (umt5=%.1fs dit=%.1fs vae=%.1fs mux=%.1fms) | stage_rss=%.0f/%.0f/%.0f MiB hwm=%.0fMiB\n",
            bt->id, n_runs, steps, med_tot / 1e3, med_txt / 1e3, med_dit / 1e3, med_vae / 1e3, med_mux,
            med_s1, med_s2, med_s3, hwm_mib);

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"wan21-1.3b\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"threads\":%d,"
        "\"width\":256,\"height\":160,\"n_frames\":5,\"fps\":16,\"steps_measured\":%u,\"extrapolated\":false,"
        "\"avi_bytes\":%zu,"
        "\"text_encode_med_ms\":%.2f,\"dit_med_ms\":%.2f,\"vae_med_ms\":%.2f,\"mux_med_ms\":%.2f,\"total_med_ms\":%.2f,"
        "\"peak_rss_stage1_mib\":%.1f,\"peak_rss_stage2_mib\":%.1f,\"peak_rss_stage3_mib\":%.1f,"
        "\"simultaneous_peak_weight_mib\":%.1f,\"rss_mib\":%.1f,\"hwm_mib\":%.1f,"
        "\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, model_rel[0] ? model_rel : bt->rel_gguf, (unsigned long long)model_bytes,
        n_runs, bt->n_threads, steps, last_avi_bytes,
        med_txt, med_dit, med_vae, med_mux, med_tot,
        med_s1, med_s2, med_s3,
        (double)sim_peak_w / (1024.0 * 1024.0), rss_mib, hwm_mib,
        cpu0_mhz, gpu_mhz, temp_c);
    return 0;
}

static int run_anima_edit_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char model_dir[1024], model_rel[512] = {0};
    if (!resolve_optional_staged_target(bt, root, model_dir, sizeof(model_dir), model_rel, sizeof(model_rel)) ||
        !tripi_anima_is_model_dir(model_dir)) {
        fprintf(stderr, "[bench] SKIP %-28s (Anima model dir not found)\n", bt->id);
        return 2;
    }

    char err[256] = {0};
    double t_ld0 = mono_sec();
    TriPiAnimaVae *vae = tripi_anima_vae_load_ex(model_dir, bt->n_threads, true, err, sizeof(err));
    if (!vae || !tripi_anima_vae_has_encoder(vae)) {
        fprintf(stderr, "[bench] SKIP %-28s (Anima VAE encoder unavailable: %s)\n", bt->id, err);
        tripi_anima_vae_free(vae);
        return 2;
    }

    TriPiAnimaGenConfig acfg;
    tripi_anima_config_default(&acfg);
    acfg.prompt    = "masterpiece, best quality, glowing lantern added to a wooden workshop table, soft light";
    acfg.width     = 512;
    acfg.height    = 512;
    acfg.steps     = (bt->n_decode >= 4) ? bt->n_decode : 4;
    acfg.cfg_scale = 4.5f;
    acfg.shift     = 3.0f;
    acfg.seed      = 42;
    acfg.quant     = TRIPI_ANIMA_QUANT_Q8;
    acfg.use_npu   = false;
    acfg.use_gpu   = false;
    acfg.n_threads = bt->n_threads;

    float *cond = (float *)calloc((size_t)TRIPI_ANIMA_TEXT_SEQ_LEN * TRIPI_ANIMA_TEXT_DIM, sizeof(float));
    if (!cond) { tripi_anima_vae_free(vae); return -1; }
    TriPiAnimaTextEncoder *enc = tripi_anima_text_load(model_dir, NULL, bt->n_threads, err, sizeof(err));
    if (!enc || tripi_anima_text_encode(enc, acfg.prompt, cond, NULL, err, sizeof(err)) != 0) {
        fprintf(stderr, "[bench] ERR  %-28s text encode failed: %s\n", bt->id, err);
        tripi_anima_text_free(enc); free(cond); tripi_anima_vae_free(vae); return -1;
    }
    tripi_anima_text_free(enc);

    TriPiAnimaDit *dit = tripi_anima_dit_load(model_dir, &acfg, err, sizeof(err));
    double load_ms = (mono_sec() - t_ld0) * 1e3;
    if (!dit) {
        fprintf(stderr, "[bench] ERR  %-28s DiT load failed: %s\n", bt->id, err);
        free(cond); tripi_anima_vae_free(vae); return -1;
    }

    const int W = 512, H = 512, LH = 64, LW = 64;
    const size_t lat_elems = 16u * (size_t)LH * (size_t)LW;
    uint8_t *src_rgb = (uint8_t *)malloc((size_t)W * (size_t)H * 3u);
    uint8_t *out_rgb = (uint8_t *)malloc((size_t)W * (size_t)H * 3u);
    float   *z_init  = (float *)malloc(lat_elems * sizeof(float));
    float   *z_edit  = (float *)malloc(lat_elems * sizeof(float));
    if (!src_rgb || !out_rgb || !z_init || !z_edit) {
        free(src_rgb); free(out_rgb); free(z_init); free(z_edit);
        free(cond); tripi_anima_dit_free(dit); tripi_anima_vae_free(vae);
        return -1;
    }
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            size_t off = ((size_t)y * (size_t)W + (size_t)x) * 3u;
            src_rgb[off + 0] = (uint8_t)((x * 255) / W);
            src_rgb[off + 1] = (uint8_t)((y * 255) / H);
            src_rgb[off + 2] = (uint8_t)(((x ^ y) * 255) / W);
        }
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 16);
    double vae_enc_arr[16], dit_arr[16], vae_dec_arr[16], e2e_arr[16];

    /* r == -1 is untimed warmup (1 step), r == 0..n_runs-1 measure real acfg.steps */
    for (int r = -1; r < n_runs; r++) {
        double t0 = mono_sec();
        if (tripi_anima_vae_encode_rgb_u8(vae, src_rgb, H, W, true, true, z_init, err, sizeof(err)) != 0) {
            fprintf(stderr, "[bench] ERR  %-28s VAE encode failed: %s\n", bt->id, err);
            free(src_rgb); free(out_rgb); free(z_init); free(z_edit);
            free(cond); tripi_anima_dit_free(dit); tripi_anima_vae_free(vae);
            return -1;
        }
        double enc_ms = (mono_sec() - t0) * 1e3;

        memcpy(z_edit, z_init, lat_elems * sizeof(float));
        TriPiAnimaDitParams dp;
        memset(&dp, 0, sizeof(dp));
        dp.width      = W;
        dp.height     = H;
        dp.steps      = (r < 0) ? 1 : acfg.steps;
        dp.cfg_scale  = 4.5f;
        dp.shift      = 3.0f;
        dp.seed       = 42u + (uint64_t)(r + 1);
        dp.init_noise = 0;
        TriPiAnimaDitStats dst;
        double td0 = mono_sec();
        if (tripi_anima_dit_denoise_ex(dit, &dp, cond, NULL, TRIPI_ANIMA_TEXT_SEQ_LEN, z_edit, &dst) != 0) {
            fprintf(stderr, "[bench] ERR  %-28s DiT masked img2img failed\n", bt->id);
            free(src_rgb); free(out_rgb); free(z_init); free(z_edit);
            free(cond); tripi_anima_dit_free(dit); tripi_anima_vae_free(vae);
            return -1;
        }
        /* Apply center 50% edit mask blend in latent space (outside mask preserves z_init verbatim) */
        for (int c = 0; c < 16; c++) {
            for (int ly = 0; ly < LH; ly++) {
                for (int lx = 0; lx < LW; lx++) {
                    bool in_mask = (ly >= LH / 4 && ly < (3 * LH) / 4 && lx >= LW / 4 && lx < (3 * LW) / 4);
                    size_t idx = ((size_t)c * (size_t)LH + (size_t)ly) * (size_t)LW + (size_t)lx;
                    if (!in_mask) z_edit[idx] = z_init[idx];
                }
            }
        }
        double dit_ms = (mono_sec() - td0) * 1e3;

        double tv0 = mono_sec();
        if (tripi_anima_vae_decode(vae, z_edit, LH, LW, true, false, NULL, out_rgb, err, sizeof(err)) != 0) {
            fprintf(stderr, "[bench] ERR  %-28s VAE decode failed: %s\n", bt->id, err);
            free(src_rgb); free(out_rgb); free(z_init); free(z_edit);
            free(cond); tripi_anima_dit_free(dit); tripi_anima_vae_free(vae);
            return -1;
        }
        double dec_ms = (mono_sec() - tv0) * 1e3;

        if (r >= 0) {
            vae_enc_arr[r] = enc_ms;
            dit_arr[r]     = dit_ms;
            vae_dec_arr[r] = dec_ms;
            e2e_arr[r]     = enc_ms + dit_ms + dec_ms;
        }
    }

    double med_enc = median_dbl(vae_enc_arr, n_runs);
    double med_dit = median_dbl(dit_arr, n_runs);
    double med_dec = median_dbl(vae_dec_arr, n_runs);
    double med_e2e = median_dbl(e2e_arr, n_runs);

    uint64_t model_bytes = dir_tree_bytes(model_dir);
    double rss_mib = 0.0, hwm_mib = 0.0, temp_c = 0.0;
    int cpu0_mhz = 0, gpu_mhz = 0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    fprintf(stderr,
            "[bench] OK   %-28s runs=%d (warmup=1) 512x512 steps=%d | vae_enc=%.1fms dit=%.1fms vae_dec=%.1fms e2e=%.2fs | hwm=%.0fMiB\n",
            bt->id, n_runs, acfg.steps, med_enc, med_dit, med_dec, med_e2e / 1e3, hwm_mib);

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"cosmos-dit-imgedit\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"threads\":%d,"
        "\"width\":%d,\"height\":%d,\"steps_measured\":%d,\"extrapolated\":false,"
        "\"load_ms\":%.2f,\"vae_encode_med_ms\":%.2f,\"dit_med_ms\":%.2f,\"vae_decode_med_ms\":%.2f,"
        "\"e2e_med_ms\":%.2f,\"rss_mib\":%.1f,\"hwm_mib\":%.1f,"
        "\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, model_rel[0] ? model_rel : bt->rel_gguf, (unsigned long long)model_bytes,
        n_runs, bt->n_threads, W, H, acfg.steps,
        load_ms, med_enc, med_dit, med_dec, med_e2e, rss_mib, hwm_mib,
        cpu0_mhz, gpu_mhz, temp_c);

    free(src_rgb); free(out_rgb); free(z_init); free(z_edit);
    free(cond); tripi_anima_dit_free(dit); tripi_anima_vae_free(vae);
    return 0;
}

static int bench_load_gguf_f32_tensor(const TriPiGguf *g, const char *name,
                                      float **out_buf, size_t *out_elems) {
    if (out_buf) *out_buf = NULL;
    if (out_elems) *out_elems = 0u;
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t || !t->ptr) return -1;
    size_t n = 1u;
    for (uint32_t d = 0u; d < t->ndims && d < 4u; d++) {
        if (t->dims[d] == 0u || n > SIZE_MAX / (size_t)t->dims[d]) return -1;
        n *= (size_t)t->dims[d];
    }
    if (n == 0u || n > (64u * 1024u * 1024u)) return -1;
    float *buf = (float *)malloc(n * sizeof(float));
    if (!buf) return -1;
    if (tripi_gguf_dequant_f32(t, buf) != 0) {
        free(buf);
        return -1;
    }
    if (out_buf) *out_buf = buf;
    if (out_elems) *out_elems = n;
    return 0;
}

static int run_bert_embed_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char gguf_path[1024], model_rel[512] = {0};
    if (!resolve_optional_staged_target(bt, root, gguf_path, sizeof(gguf_path), model_rel, sizeof(model_rel)) || !file_exists(gguf_path)) {
        fprintf(stderr, "[bench] SKIP %-28s (BERT embed GGUF not found)\n", bt->id);
        return 2;
    }

    char err[256] = {0};
    double t_ld0 = mono_sec();
    TriPiBertEncoder *enc = tripi_bert_enc_open_gguf(gguf_path, err, sizeof(err));
    if (!enc) {
        fprintf(stderr, "[bench] ERR  %-28s tripi_bert_enc_open_gguf failed: %s\n", bt->id, err);
        return -1;
    }
    (void)tripi_bert_enc_set_threads(enc, bt->n_threads);
    double load_ms = (mono_sec() - t_ld0) * 1e3;

    const TriPiBertConfig *bcfg = tripi_bert_enc_config(enc);
    const TriPiBertVocab  *voc  = tripi_bert_enc_vocab(enc);
    TriPiBertCaps bcaps;
    tripi_bert_enc_caps(enc, &bcaps);

    int32_t max_seq = (bcfg && bcfg->max_position_embeddings > 0) ? bcfg->max_position_embeddings : 512;
    if (max_seq > 512) max_seq = 512;
    TriPiBertPreparedSeq seq;
    memset(&seq, 0, sizeof(seq));
    if (tripi_bert_tokenize_and_prepare(bcfg, voc, PROMPT_DIVERSE, strlen(PROMPT_DIVERSE),
                                        NULL, 0u, max_seq, 0, &seq, err, sizeof(err)) != TRIPI_BERT_OK) {
        fprintf(stderr, "[bench] ERR  %-28s BERT tokenize/prepare failed: %s\n", bt->id, err);
        tripi_bert_enc_destroy(enc);
        return -1;
    }

    int32_t H = bcfg ? bcfg->hidden_dim : 384;
    float *pooled = (float *)malloc((size_t)H * sizeof(float));
    if (!pooled) { tripi_bert_prepared_free(&seq); tripi_bert_enc_destroy(enc); return -1; }

    /* Warmup */
    if (tripi_bert_enc_forward(enc, &seq, TRIPI_BERT_POOL_CLS, true, NULL, NULL, pooled, err, sizeof(err)) != TRIPI_BERT_OK) {
        fprintf(stderr, "[bench] ERR  %-28s BERT warmup forward failed: %s\n", bt->id, err);
        free(pooled); tripi_bert_prepared_free(&seq); tripi_bert_enc_destroy(enc);
        return -1;
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 64);
    double ms_arr[64], tps_arr[64];
    for (int r = 0; r < n_runs; r++) {
        double t0 = mono_sec();
        TriPiBertStatus rc = tripi_bert_enc_forward(enc, &seq, TRIPI_BERT_POOL_CLS, true, NULL, NULL, pooled, err, sizeof(err));
        double dt_s = mono_sec() - t0;
        if (rc != TRIPI_BERT_OK) {
            fprintf(stderr, "[bench] ERR  %-28s BERT forward run %d/%d failed: %s\n", bt->id, r + 1, n_runs, err);
            free(pooled); tripi_bert_prepared_free(&seq); tripi_bert_enc_destroy(enc);
            return -1;
        }
        ms_arr[r]  = dt_s * 1e3;
        tps_arr[r] = (dt_s > 1e-9) ? ((double)seq.seq_len / dt_s) : 0.0;
    }

    double med_ms  = median_dbl(ms_arr, n_runs);
    double med_tps = median_dbl(tps_arr, n_runs);
    uint64_t model_bytes = 0u;
    char model_hash[TRIPI_SHA256_HEX];
    hash_path_and_size(gguf_path, &model_bytes, model_hash);
    double rss_mib = 0.0, hwm_mib = 0.0, temp_c = 0.0;
    int cpu0_mhz = 0, gpu_mhz = 0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    fprintf(stderr,
            "[bench] OK   %-28s runs=%d (warmup=1) seq=%d H=%d mode=%s | med=%.2fms (%.1f tok/s) | rss=%.0fMiB\n",
            bt->id, n_runs, (int)seq.seq_len, (int)H, bcaps.active_mode, med_ms, med_tps, rss_mib);

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"%s\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"threads\":%d,"
        "\"seq_len\":%d,\"embed_dim\":%d,\"neon_simd\":%s,\"active_mode\":\"%s\","
        "\"load_ms\":%.2f,\"embed_med_ms\":%.2f,\"embed_med_tps\":%.2f,"
        "\"rss_mib\":%.1f,\"hwm_mib\":%.1f,\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, bcfg ? tripi_bert_arch_name(bcfg->arch) : "bert",
        model_rel[0] ? model_rel : bt->rel_gguf, (unsigned long long)model_bytes,
        n_runs, bt->n_threads, (int)seq.seq_len, (int)H,
        bcaps.neon_simd ? "true" : "false", bcaps.active_mode,
        load_ms, med_ms, med_tps, rss_mib, hwm_mib, cpu0_mhz, gpu_mhz, temp_c);

    free(pooled);
    tripi_bert_prepared_free(&seq);
    tripi_bert_enc_destroy(enc);
    return 0;
}

static int run_minilm_rerank_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char gguf_path[1024], model_rel[512] = {0};
    if (!resolve_optional_staged_target(bt, root, gguf_path, sizeof(gguf_path), model_rel, sizeof(model_rel)) || !file_exists(gguf_path)) {
        fprintf(stderr, "[bench] SKIP %-28s (MiniLM reranker GGUF not found)\n", bt->id);
        return 2;
    }

    char err[256] = {0};
    double t_ld0 = mono_sec();
    TriPiBertEncoder *enc = tripi_bert_enc_open_gguf(gguf_path, err, sizeof(err));
    if (!enc) {
        fprintf(stderr, "[bench] ERR  %-28s tripi_bert_enc_open_gguf failed: %s\n", bt->id, err);
        return -1;
    }
    (void)tripi_bert_enc_set_threads(enc, bt->n_threads);
    const TriPiBertConfig *bcfg = tripi_bert_enc_config(enc);
    int32_t H = bcfg ? bcfg->hidden_dim : 384;

    TriPiGguf *g = tripi_gguf_open(gguf_path);
    if (!g) {
        tripi_bert_enc_destroy(enc);
        return -1;
    }

    static const char *const kHeadWNames[] = {
        "cls.output.weight", "cls.weight", "classifier.out_proj.weight",
        "classifier.weight", "score.weight", "output.weight"
    };
    static const char *const kHeadBNames[] = {
        "cls.output.bias", "cls.bias", "classifier.out_proj.bias",
        "classifier.bias", "score.bias", "output.bias"
    };
    float *head_w = NULL, *head_b = NULL, *pooler_w = NULL, *pooler_b = NULL;
    size_t w_elems = 0u, b_elems = 0u, pw_elems = 0u, pb_elems = 0u;
    int32_t n_classes = 0;
    const char *matched_head = NULL;
    for (size_t i = 0u; i < sizeof(kHeadWNames) / sizeof(kHeadWNames[0]); i++) {
        float *cw = NULL;
        size_t ce = 0u;
        if (bench_load_gguf_f32_tensor(g, kHeadWNames[i], &cw, &ce) == 0) {
            int32_t nc = (H > 0 && ce > 0u && (ce % (size_t)H) == 0u) ? (int32_t)(ce / (size_t)H) : 0;
            if (nc == 1 || nc == 2) {
                head_w = cw; w_elems = ce; n_classes = nc; matched_head = kHeadWNames[i];
                (void)bench_load_gguf_f32_tensor(g, kHeadBNames[i], &head_b, &b_elems);
                break;
            }
            free(cw);
        }
    }
    (void)w_elems;
    if (!head_w || (n_classes != 1 && n_classes != 2)) {
        fprintf(stderr, "[bench] ERR  %-28s GGUF lacks 1- or 2-class cross-encoder head\n", bt->id);
        free(head_w); free(head_b); tripi_gguf_close(g); tripi_bert_enc_destroy(enc);
        return -1;
    }

    static const char *const kPoolerWNames[] = {
        "pooler.dense.weight", "bert.pooler.dense.weight", "classifier.dense.weight",
        "cls_pooler.weight", "cls.dense.weight", "cls.weight", "roberta.pooler.dense.weight"
    };
    static const char *const kPoolerBNames[] = {
        "pooler.dense.bias", "bert.pooler.dense.bias", "classifier.dense.bias",
        "cls_pooler.bias", "cls.dense.bias", "cls.bias", "roberta.pooler.dense.bias"
    };
    for (size_t i = 0u; i < sizeof(kPoolerWNames) / sizeof(kPoolerWNames[0]); i++) {
        if (matched_head && strcmp(kPoolerWNames[i], matched_head) == 0) continue;
        const TriPiGgufTensor *pt = tripi_gguf_find_tensor(g, kPoolerWNames[i]);
        if (!pt || !pt->ptr || !tripi_gguf_tensor_match_2d(pt, (uint64_t)H, (uint64_t)H)) continue;
        if (bench_load_gguf_f32_tensor(g, kPoolerWNames[i], &pooler_w, &pw_elems) == 0 &&
            pw_elems == (size_t)H * (size_t)H) {
            if (bench_load_gguf_f32_tensor(g, kPoolerBNames[i], &pooler_b, &pb_elems) == 0 &&
                pb_elems != (size_t)H) {
                free(pooler_b); pooler_b = NULL;
            }
            break;
        }
        free(pooler_w); pooler_w = NULL;
    }
    tripi_gguf_close(g);

    TriPiRerankBertCtx bctx;
    memset(&bctx, 0, sizeof(bctx));
    bctx.encoder         = enc;
    bctx.vocab_opt       = tripi_bert_enc_vocab(enc);
    bctx.pooling         = TRIPI_BERT_POOL_CLS;
    bctx.head_weight     = head_w;
    bctx.head_bias_opt   = (b_elems == (size_t)n_classes) ? head_b : NULL;
    bctx.hidden_dim      = H;
    bctx.num_classes     = n_classes;
    bctx.pooler_weight   = pooler_w;
    bctx.pooler_bias_opt = pooler_b;

    TriPiRerankConfig rcfg;
    tripi_rerank_config_init(&rcfg);
    rcfg.role       = TRIPI_RERANK_ROLE_CROSS_ENCODER;
    rcfg.score_mode = (n_classes == 2) ? TRIPI_RERANK_SCORE_CLS_SOFTMAX2 : TRIPI_RERANK_SCORE_CLS_SIGMOID;

    TriPiReranker *rr = tripi_reranker_create(bt->id, tripi_rerank_bert_score_fn, &bctx, &rcfg, err, sizeof(err));
    double load_ms = (mono_sec() - t_ld0) * 1e3;
    if (!rr) {
        fprintf(stderr, "[bench] ERR  %-28s tripi_reranker_create failed: %s\n", bt->id, err);
        free(pooler_w); free(pooler_b); free(head_w); free(head_b); tripi_bert_enc_destroy(enc);
        return -1;
    }

    static const char *const kDocs[8] = {
        "TriPi runs heterogeneous inference across eight Cortex-A720 cores, four Cortex-A520 cores, Zhouyi V3 NPU, and Mali-G720 GPU.",
        "Sourdough bread fermentation depends on wild yeast, lactic acid bacteria, ambient temperature, and hydration ratio.",
        "Cross-encoder rerankers jointly attend across query and candidate passage tokens to produce calibrated relevance logits.",
        "Unified LPDDR5-6400 memory bandwidth limits single-stream autoregressive decode throughput on edge ARM64 SoCs.",
        "Mountain biking trail suspension tuning balances low-speed compression damping against rebound speed.",
        "Bounded KV ring caches with fixed attention sinks pair with Cortex-A520 MongrelDB retrieval for 128K contexts.",
        "Solar eclipses occur when the Moon passes directly between Earth and the Sun along the ecliptic plane.",
        "Speculative decoding verifies multiple draft tokens in one forward pass to amortize weight memory traffic."
    };
    TriPiRerankDocView dviews[8];
    for (int i = 0; i < 8; i++) { dviews[i].text = kDocs[i]; dviews[i].len = strlen(kDocs[i]); }
    const char *rq = "How does TriPi handle memory bandwidth and cross-encoder relevance on ARM64?";
    TriPiRerankRequest rreq;
    tripi_rerank_request_init(&rreq);
    rreq.model       = bt->id;
    rreq.query       = rq;
    rreq.query_len   = strlen(rq);
    rreq.documents   = dviews;
    rreq.n_documents = 8u;
    rreq.top_n       = 8u;

    /* Warmup */
    {
        TriPiRerankResponse wresp;
        memset(&wresp, 0, sizeof(wresp));
        TriPiRerankStatus wrc = tripi_reranker_score(rr, &rreq, NULL, NULL, &wresp, err, sizeof(err));
        tripi_rerank_response_free(&wresp);
        if (wrc != TRIPI_RERANK_OK) {
            fprintf(stderr, "[bench] ERR  %-28s rerank warmup failed: %s\n", bt->id, err);
            tripi_reranker_destroy(rr); free(pooler_w); free(pooler_b); free(head_w); free(head_b);
            tripi_bert_enc_destroy(enc); return -1;
        }
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 64);
    double ms_arr[64];
    double top_score = 0.0;
    for (int r = 0; r < n_runs; r++) {
        TriPiRerankResponse resp;
        memset(&resp, 0, sizeof(resp));
        double t0 = mono_sec();
        TriPiRerankStatus rc = tripi_reranker_score(rr, &rreq, NULL, NULL, &resp, err, sizeof(err));
        double dt_ms = (mono_sec() - t0) * 1e3;
        if (rc != TRIPI_RERANK_OK) {
            tripi_rerank_response_free(&resp);
            fprintf(stderr, "[bench] ERR  %-28s rerank run %d/%d failed: %s\n", bt->id, r + 1, n_runs, err);
            tripi_reranker_destroy(rr); free(pooler_w); free(pooler_b); free(head_w); free(head_b);
            tripi_bert_enc_destroy(enc); return -1;
        }
        if (resp.n_results > 0u) top_score = resp.results[0].relevance_score;
        tripi_rerank_response_free(&resp);
        ms_arr[r] = dt_ms;
    }

    double med_ms     = median_dbl(ms_arr, n_runs);
    double ms_per_doc = med_ms / 8.0;
    double docs_per_s = (med_ms > 1e-9) ? (8000.0 / med_ms) : 0.0;
    uint64_t model_bytes = 0u;
    char model_hash[TRIPI_SHA256_HEX];
    hash_path_and_size(gguf_path, &model_bytes, model_hash);
    double rss_mib = 0.0, hwm_mib = 0.0, temp_c = 0.0;
    int cpu0_mhz = 0, gpu_mhz = 0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    fprintf(stderr,
            "[bench] OK   %-28s runs=%d (warmup=1) 8 docs | med=%.2fms (%.2fms/doc, %.1f docs/s) top=%.4f | rss=%.0fMiB\n",
            bt->id, n_runs, med_ms, ms_per_doc, docs_per_s, top_score, rss_mib);

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"bert-rerank\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"threads\":%d,"
        "\"n_docs\":8,\"num_classes\":%d,\"load_ms\":%.2f,"
        "\"rerank_med_ms\":%.2f,\"ms_per_doc_med\":%.2f,\"docs_per_sec_med\":%.2f,\"top_score\":%.4f,"
        "\"rss_mib\":%.1f,\"hwm_mib\":%.1f,\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, model_rel[0] ? model_rel : bt->rel_gguf, (unsigned long long)model_bytes,
        n_runs, bt->n_threads, (int)n_classes, load_ms,
        med_ms, ms_per_doc, docs_per_s, top_score,
        rss_mib, hwm_mib, cpu0_mhz, gpu_mhz, temp_c);

    tripi_reranker_destroy(rr);
    free(pooler_w);
    free(pooler_b);
    free(head_w);
    free(head_b);
    tripi_bert_enc_destroy(enc);
    return 0;
}

static int run_lora_train_target_json(const BenchTarget *bt, const char *root, int runs, TriPiJsonBuf *jb) {
    char gguf_path[1024], model_rel[512] = {0};
    if (!resolve_optional_staged_target(bt, root, gguf_path, sizeof(gguf_path), model_rel, sizeof(model_rel)) || !file_exists(gguf_path)) {
        fprintf(stderr, "[bench] SKIP %-28s (base GGUF not found)\n", bt->id);
        return 2;
    }

    int n_runs = bench_clamp_runner_runs(bt->id, runs, 16);
    TriPiLoraModelConfig lcfg;
    tripi_lora_model_config_default(&lcfg);
    lcfg.model_path       = gguf_path;
    lcfg.rank             = 8;
    lcfg.alpha            = 16.0f;
    lcfg.seq_len          = 64;
    lcfg.grad_accum_steps = 1;
    lcfg.n_threads        = bt->n_threads;
    lcfg.total_steps      = (uint32_t)(n_runs + 1);
    lcfg.seed             = 42ULL;

    char err[256] = {0};
    if (tripi_lora_parse_target_modules("q_proj,v_proj", &lcfg.target_slot_mask, err, sizeof(err)) != 0) {
        fprintf(stderr, "[bench] ERR  %-28s target module parse failed: %s\n", bt->id, err);
        return -1;
    }

    double t_ld0 = mono_sec();
    TriPiLoraModelTrainer *mt = tripi_lora_model_create(&lcfg, err, sizeof(err));
    double load_ms = (mono_sec() - t_ld0) * 1e3;
    if (!mt) {
        fprintf(stderr, "[bench] ERR  %-28s tripi_lora_model_create failed: %s\n", bt->id, err);
        return -1;
    }
    const TriPiLoraModelInfo *minfo = tripi_lora_model_info(mt);

    /* Write deterministic 1-sample JSONL temp file securely to exercise real dataset loader */
    char ds_path[] = "/tmp/tripi_bench_lora_XXXXXX";
    int ds_fd = mkstemp(ds_path);
    if (ds_fd < 0) {
        fprintf(stderr, "[bench] ERR  %-28s mkstemp failed: %s\n", bt->id, strerror(errno));
        tripi_lora_model_destroy(mt);
        return -1;
    }
    FILE *df = fdopen(ds_fd, "wb");
    if (!df) {
        fprintf(stderr, "[bench] ERR  %-28s fdopen failed: %s\n", bt->id, strerror(errno));
        close(ds_fd);
        unlink(ds_path);
        tripi_lora_model_destroy(mt);
        return -1;
    }
    static const char kLoraBenchJsonl[] =
        "{\"text\":\"Heterogeneous ARM64 inference on Cortex-A720 and Zhouyi V3 NPU uses frozen-backbone LoRA adapters with exact analytic backward gradients, cosine learning rate scheduling, and deterministic AdamW updates in pure C11 without Python.\"}\n";
    const size_t ds_len = sizeof(kLoraBenchJsonl) - 1u;
    bool ds_ok = (fwrite(kLoraBenchJsonl, 1u, ds_len, df) == ds_len);
    int ds_err = ds_ok ? 0 : errno;
    if (fclose(df) != 0) {
        if (ds_ok) ds_err = errno;
        ds_ok = false;
    }
    if (!ds_ok) {
        fprintf(stderr, "[bench] ERR  %-28s failed writing temp dataset '%s': %s\n",
                bt->id, ds_path, strerror(ds_err ? ds_err : EIO));
        unlink(ds_path);
        tripi_lora_model_destroy(mt);
        return -1;
    }

    TriPiLoraDataset ds;
    memset(&ds, 0, sizeof(ds));
    int drc = tripi_lora_dataset_load_jsonl(mt, ds_path, lcfg.seq_len, false, &ds, err, sizeof(err));
    unlink(ds_path);
    if (drc != 0 || ds.n_samples < 1) {
        fprintf(stderr, "[bench] ERR  %-28s dataset load failed: %s\n", bt->id, err);
        tripi_lora_dataset_free(&ds);
        tripi_lora_model_destroy(mt);
        return -1;
    }
    const TriPiLoraSample *samp = &ds.samples[0];

    /* Warmup step */
    {
        double nll = 0.0;
        uint64_t ltoks = 0u;
        tripi_lora_model_zero_grad(mt);
        if (tripi_lora_model_forward_backward_sample(mt, samp->tokens, samp->loss_mask,
                                                     samp->n_tokens, 1.0f, &nll, &ltoks, err, sizeof(err)) != 0 ||
            tripi_lora_model_step(mt, NULL) != 0) {
            fprintf(stderr, "[bench] ERR  %-28s LoRA warmup step failed: %s\n", bt->id, err);
            tripi_lora_dataset_free(&ds);
            tripi_lora_model_destroy(mt);
            return -1;
        }
    }

    double step_ms_arr[16], tps_arr[16];
    double loss_first = 0.0, loss_last = 0.0;
    for (int r = 0; r < n_runs; r++) {
        double nll = 0.0;
        uint64_t ltoks = 0u;
        TriPiLoraStepMetrics sm;
        memset(&sm, 0, sizeof(sm));
        double t0 = mono_sec();
        tripi_lora_model_zero_grad(mt);
        int frc = tripi_lora_model_forward_backward_sample(mt, samp->tokens, samp->loss_mask,
                                                           samp->n_tokens, 1.0f, &nll, &ltoks, err, sizeof(err));
        int src = (frc == 0) ? tripi_lora_model_step(mt, &sm) : -1;
        double dt_s = mono_sec() - t0;
        if (frc != 0 || src != 0) {
            fprintf(stderr, "[bench] ERR  %-28s LoRA step %d/%d failed: %s\n", bt->id, r + 1, n_runs, err);
            tripi_lora_dataset_free(&ds);
            tripi_lora_model_destroy(mt);
            return -1;
        }
        double mean_loss = (ltoks > 0u) ? (nll / (double)ltoks) : 0.0;
        if (r == 0) loss_first = mean_loss;
        loss_last = mean_loss;
        step_ms_arr[r] = dt_s * 1e3;
        tps_arr[r]     = (dt_s > 1e-9) ? ((double)samp->n_tokens / dt_s) : 0.0;
    }

    double med_ms  = median_dbl(step_ms_arr, n_runs);
    double med_tps = median_dbl(tps_arr, n_runs);
    uint64_t model_bytes = 0u;
    char model_hash[TRIPI_SHA256_HEX];
    hash_path_and_size(gguf_path, &model_bytes, model_hash);
    double rss_mib = 0.0, hwm_mib = 0.0, temp_c = 0.0;
    int cpu0_mhz = 0, gpu_mhz = 0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    fprintf(stderr,
            "[bench] OK   %-28s runs=%d (warmup=1) seq=%d r=%d params=%llu | step_med=%.2fms (%.1f tok/s) loss=%.3f->%.3f | rss=%.0fMiB hwm=%.0fMiB\n",
            bt->id, n_runs, (int)samp->n_tokens, (int)lcfg.rank,
            (unsigned long long)(minfo ? minfo->trainable_params : 0u),
            med_ms, med_tps, loss_first, loss_last, rss_mib, hwm_mib);

    tripi_jb_printf(jb,
        "{\"id\":\"%s\",\"config_class\":\"%s\",\"arch\":\"%s\","
        "\"model_rel_path\":\"%s\",\"model_size_bytes\":%llu,"
        "\"warmup_runs\":1,\"runs\":%d,\"batch\":1,\"threads\":%d,"
        "\"seq_len\":%d,\"rank\":%d,\"trainable_params\":%llu,"
        "\"load_ms\":%.2f,\"step_med_ms\":%.2f,\"toks_per_sec_med\":%.2f,"
        "\"loss_first\":%.4f,\"loss_last\":%.4f,"
        "\"working_ram_mib\":%.1f,\"rss_mib\":%.1f,\"hwm_mib\":%.1f,"
        "\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f}",
        bt->id, bt->config_class, minfo ? minfo->arch : "ernie4_5",
        model_rel[0] ? model_rel : bt->rel_gguf, (unsigned long long)model_bytes,
        n_runs, bt->n_threads, (int)samp->n_tokens, (int)lcfg.rank,
        (unsigned long long)(minfo ? minfo->trainable_params : 0u),
        load_ms, med_ms, med_tps, loss_first, loss_last,
        minfo ? ((double)minfo->working_ram_bytes / (1024.0 * 1024.0)) : 0.0,
        rss_mib, hwm_mib, cpu0_mhz, gpu_mhz, temp_c);

    tripi_lora_dataset_free(&ds);
    tripi_lora_model_destroy(mt);
    return 0;
}

static int run_one_target_json(const BenchTarget *bt, const char *root, int runs, int n_prompt,
                               bool geomean_suite, const BenchRunOpts *opts, TriPiJsonBuf *jb) {
    if (runs < TRIPI_BENCH_MIN_RUNS) runs = TRIPI_BENCH_MIN_RUNS;
    if (strcmp(bt->id, "whisper-small") == 0 || strcmp(bt->id, "whisper-large-v3-turbo") == 0) {
        return run_whisper_target_json(bt, root, runs, jb);
    }
    if (strcmp(bt->id, "kokoro-82m") == 0) {
        return run_kokoro_target_json(bt, root, runs, jb);
    }
    if (strcmp(bt->id, "wan21-1.3b-t2v") == 0) {
        return run_wan21_target_json(bt, root, runs, jb);
    }
    if (strcmp(bt->id, "anima-edit") == 0) {
        return run_anima_edit_target_json(bt, root, runs, jb);
    }
    if (strcmp(bt->id, "bge-small-embed") == 0) {
        return run_bert_embed_target_json(bt, root, runs, jb);
    }
    if (strcmp(bt->id, "minilm-rerank") == 0) {
        return run_minilm_rerank_target_json(bt, root, runs, jb);
    }
    if (strcmp(bt->id, "ernie-0.3b-lora-train") == 0) {
        return run_lora_train_target_json(bt, root, runs, jb);
    }
    if (bt->batch > 1 &&
        (strncmp(bt->id, "anima-gem-2.9b-", 15) == 0 ||
         strncmp(bt->id, "ideogram-4-", 11) == 0 ||
         (bt->rel_detect_heads && bt->rel_detect_heads[0]) ||
         (bt->rel_mmproj && bt->rel_mmproj[0]))) {
        fprintf(stderr, "[bench] ERR  %-28s batch=%d is not supported for anima/ideogram4/detect/vision targets -- refusing to run silently at B=1\n",
                bt->id, bt->batch);
        return -1;
    }
    if (strncmp(bt->id, "anima-gem-2.9b-", 15) == 0) {
        return run_anima_target_json(bt, root, runs, jb);
    }
    if (strncmp(bt->id, "ideogram-4-", 11) == 0) {
        return run_ideogram4_target_json(bt, root, runs, jb);
    }
    if (bt->rel_detect_heads && bt->rel_detect_heads[0]) {
        return run_detect_target_json(bt, root, runs, jb);
    }
    if (bt->rel_mmproj && bt->rel_mmproj[0]) {
        return run_vision_target_json(bt, root, runs, opts, jb);
    }
    char gguf_path[1024], npu_dir[1024], npu_bundle[1060], npu_d27[1060], npu_g4[1060], npu_g4s[1060], e3_path[1024], dr_path[1024], dh_path[1024];
    snprintf(gguf_path, sizeof(gguf_path), "%s/%s", root, bt->rel_gguf);
    if (!file_exists(gguf_path)) {
        fprintf(stderr, "[bench] SKIP %-28s (model not found)\n", bt->id);
        return 2; /* skip */
    }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path      = gguf_path;
    cfg.n_threads      = bt->n_threads;
    cfg.tmax           = bt->tmax;
    cfg.kv_type        = bt->kv_type;
    cfg.gpu_head_frac     = bt->gpu_head_frac;
    cfg.gpu_head_policy   = (bt->gpu_head_frac > 0.0f) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    cfg.gpu_shared_policy = bt->gpu_shared ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    cfg.split_e        = bt->split_e;
    cfg.load_mtp       = bt->use_mtp ? 1 : 0;
    cfg.stream_experts = bt->stream_mode ? 1 : 0;
    cfg.cache_gib      = bt->cache_gib;
    cfg.prefetch_mode  = bt->prefetch_mode;
    cfg.ple_cache_mib  = bt->ple_cache_mib;
    cfg.npu_policy     = (bt->rel_npu && bt->rel_npu[0]) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    cfg.eager_npu      = (bt->rel_npu && bt->rel_npu[0]) ? 1 : 0;

    bool is_pixellm = (strncmp(bt->id, "pixellm-", 8) == 0);
    int eff_max_new = (opts && opts->max_tokens_cap > 0) ? opts->max_tokens_cap : bt->n_decode;
    if (!is_pixellm && opts && (opts->prompt_len_explicit || opts->max_tokens_explicit)) {
        int64_t need_tmax = (int64_t)n_prompt + (int64_t)eff_max_new + 64LL;
        if (n_prompt <= 0 || eff_max_new <= 0 || need_tmax > (int64_t)INT_MAX) {
            fprintf(stderr, "[bench] ERR  %-28s prompt_len=%d + output_cap=%d overflows context limit\n",
                    bt->id, n_prompt, eff_max_new);
            return -1;
        }
        if ((int)need_tmax > cfg.tmax) cfg.tmax = (int)need_tmax;
    }
    int pixel_batch = 1;
    if (is_pixellm) {
        cfg.pixel_quant_mode = (strstr(bt->id, "-bf16") != NULL) ? 1 : 2;
        if (strstr(bt->id, "-batch8") != NULL) pixel_batch = 8;
        else if (strstr(bt->id, "-batch16") != NULL) pixel_batch = 16;
        if (bt->batch > pixel_batch) pixel_batch = bt->batch; /* explicit field wins over the id suffix */
    }

    if (bt->rel_npu && bt->rel_npu[0]) {
        snprintf(npu_dir, sizeof(npu_dir), "%s/%s", root, bt->rel_npu);
        snprintf(npu_bundle, sizeof(npu_bundle), "%s/tripi_moe.tnpu", npu_dir);
        snprintf(npu_d27,    sizeof(npu_d27),    "%s/tripi_dense27b.tnpu", npu_dir);
        snprintf(npu_g4,     sizeof(npu_g4),     "%s/tripi_gemma4.tnpu", npu_dir);
        snprintf(npu_g4s,    sizeof(npu_g4s),    "%s/tripi_gemma4_split.tnpu", npu_dir);
        if (file_exists(npu_bundle) || file_exists(npu_d27) || file_exists(npu_g4) || file_exists(npu_g4s)) {
            cfg.npu_cache_dir = npu_dir;
        } else {
            fprintf(stderr, "[bench] SKIP %-28s (npu bundle not found: %s)\n", bt->id, bt->rel_npu);
            return 2;
        }
    }
    if (bt->rel_eagle3 && bt->rel_eagle3[0]) {
        snprintf(e3_path, sizeof(e3_path), "%s/%s", root, bt->rel_eagle3);
        if (file_exists(e3_path)) cfg.eagle3_path = e3_path;
        else {
            fprintf(stderr, "[bench] SKIP %-28s (eagle3 not found: %s)\n", bt->id, bt->rel_eagle3);
            return 2;
        }
    }
    if (bt->rel_drafter && bt->rel_drafter[0]) {
        snprintf(dr_path, sizeof(dr_path), "%s/%s", root, bt->rel_drafter);
        if (path_exists(dr_path)) cfg.drafter_path = dr_path;
        else {
            fprintf(stderr, "[bench] SKIP %-28s (drafter not found: %s)\n", bt->id, bt->rel_drafter);
            return 2;
        }
    }
    if (bt->rel_draft_heads && bt->rel_draft_heads[0]) {
        snprintf(dh_path, sizeof(dh_path), "%s/%s", root, bt->rel_draft_heads);
        if (file_exists(dh_path)) cfg.draft_heads_path = dh_path;
        else {
            fprintf(stderr, "[bench] SKIP %-28s (draft heads not found: %s)\n", bt->id, bt->rel_draft_heads);
            return 2;
        }
    }

    double t_launch = mono_sec();
    TriPiEngine *eng = tripi_engine_create(&cfg);
    if (!eng) {
        fprintf(stderr, "[bench] ERR  %-28s failed to load\n", bt->id);
        return -1;
    }
    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);
    if (cfg.npu_cache_dir && !info.has_npu) {
        fprintf(stderr, "[bench] ERR  %-28s NPU requested (%s) but engine failed to attach NPU\n",
                bt->id, bt->rel_npu);
        tripi_engine_destroy(eng);
        return -1;
    }
    if (cfg.drafter_path && !info.has_drafter) {
        fprintf(stderr, "[bench] ERR  %-28s drafter requested (%s) but engine failed to attach drafter\n",
                bt->id, bt->rel_drafter);
        tripi_engine_destroy(eng);
        return -1;
    }
    if (bt->use_mtp && !info.has_mtp) {
        fprintf(stderr, "[bench] ERR  %-28s MTP requested but engine failed to attach MTP\n", bt->id);
        tripi_engine_destroy(eng);
        return -1;
    }
    if (bt->gpu_head_frac > 0.0f && !info.has_gpu_head) {
        fprintf(stderr, "[bench] ERR  %-28s gpu_head_frac=%.2f requested but GPU head did not attach\n",
                bt->id, bt->gpu_head_frac);
        tripi_engine_destroy(eng);
        return -1;
    }

    /* Non-pixellm targets with bt->batch > 1 take the generic TriPiScheduler batch path. The
     * scheduler silently clamps such a model to B=1 (tripi_scheduler_create), so refuse it here. */
    TriPiScheduler *sched = NULL;
    const bool use_sched_batch = (bt->batch > 1 && info.family != TRIPI_FAMILY_PIXELLM);
    if (use_sched_batch && !info.can_batch) {
        fprintf(stderr, "[bench] ERR  %-28s batch=%d requested but the engine reports can_batch=false "
                        "(family=%d arch=%s has_stream=%d has_loopres=%d num_loops=%d) -- refusing to run silently at B=1\n",
                bt->id, bt->batch, (int)info.family, info.arch,
                info.has_stream ? 1 : 0, info.has_loopres ? 1 : 0, info.num_loops);
        tripi_engine_destroy(eng);
        return -1;
    }
    if (use_sched_batch && bt->batch > TRIPI_SCHED_MAX_BATCH) {
        fprintf(stderr, "[bench] ERR  %-28s batch=%d exceeds TRIPI_SCHED_MAX_BATCH=%d -- refusing to run at a lower B\n",
                bt->id, bt->batch, TRIPI_SCHED_MAX_BATCH);
        tripi_engine_destroy(eng);
        return -1;
    }
    if (use_sched_batch) {
        sched = bench_sched_create(eng, bt->batch);
        if (!sched) {
            fprintf(stderr, "[bench] ERR  %-28s batch=%d tripi_scheduler_create failed\n", bt->id, bt->batch);
            tripi_engine_destroy(eng);
            return -1;
        }
    }

    double tok_us = 0.0;
    char prompt_hash[TRIPI_SHA256_HEX];
    int req_prompt = n_prompt;
    int eff_prompt = n_prompt;
    const char *prompt_src = PROMPT_DIVERSE;
    if (info.family == TRIPI_FAMILY_PIXELLM) {
        if (!(opts && opts->prompt_len_explicit)) {
            req_prompt = (int)(sizeof(PROMPT_PIXELLM) - 1u);
            eff_prompt = req_prompt;
        }
        prompt_src = PROMPT_PIXELLM;
    }
    int64_t total_tokens = (int64_t)eff_prompt + (int64_t)eff_max_new;
    if (eff_prompt <= 0 || eff_max_new <= 0 || total_tokens > (int64_t)info.tmax || total_tokens > (int64_t)INT_MAX) {
        fprintf(stderr, "[bench] ERR  %-28s prompt_len=%d + output_cap=%d exceeds effective tmax=%d\n",
                bt->id, eff_prompt, eff_max_new, info.tmax);
        if (sched) tripi_scheduler_destroy(sched);
        tripi_engine_destroy(eng);
        return -1;
    }
    int32_t *pids = make_exact_prompt(tripi_engine_tokenizer(eng), prompt_src, eff_prompt, &tok_us, prompt_hash);
    if (!pids) {
        if (sched) tripi_scheduler_destroy(sched);
        tripi_engine_destroy(eng);
        return -1;
    }

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    bench_apply_sampling_to_gp(&gp, opts, eff_max_new);
    gp.use_mtp        = bt->use_mtp;
    gp.use_pld        = bt->use_pld;
    gp.use_eagle3     = bt->use_eagle3;
    gp.use_drafter    = (cfg.drafter_path != NULL);
    gp.mtp_policy     = bt->use_mtp ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    gp.pld_policy     = bt->use_pld ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    gp.eagle3_policy  = bt->use_eagle3 ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    gp.drafter_policy = (cfg.drafter_path != NULL) ? TRIPI_POLICY_ON : TRIPI_POLICY_OFF;
    gp.drafter_k      = bt->drafter_k; /* 0 = auto native drafter block_size - 1 */
    if (bt->flung_steps > 0) gp.flung_steps = bt->flung_steps;
    if (cfg.draft_heads_path != NULL) {
        gp.use_zaya_sf    = true;
        gp.zaya_sf_policy = TRIPI_POLICY_ON;
    }

    TriPiCanonSampler cs;
    memset(&cs, 0, sizeof(cs));
    tripi_canonicalize_sampler(&gp, info.vocab, &cs);
    if (opts && opts->sampled && cs.greedy) {
        fprintf(stderr, "[bench] ERR  %-28s --sampled requested but canonicalized sampler is greedy\n", bt->id);
        free(pids);
        if (sched) tripi_scheduler_destroy(sched);
        tripi_engine_destroy(eng);
        return -1;
    }

    /* Run 0 measures cold-process first-token latency (load + first prefill) */
    TriPiGenStats cold_st;
    memset(&cold_st, 0, sizeof(cold_st));
    int rc0;
    if (info.family == TRIPI_FAMILY_PIXELLM && pixel_batch > 1) {
        rc0 = run_pixellm_batch_once(eng, pids, eff_prompt, &gp, pixel_batch, &cold_st);
    } else if (use_sched_batch) {
        rc0 = run_sched_batch_once(bt->id, sched, pids, eff_prompt, &gp, bt->batch, &cold_st, NULL);
    } else {
        rc0 = tripi_engine_generate_ids(eng, pids, eff_prompt, &gp, NULL, NULL, NULL, NULL, &cold_st);
    }
    double cold_ttft_ms = (mono_sec() - t_launch - cold_st.decode_s) * 1e3;
    if (rc0 != 0) {
        fprintf(stderr, "[bench] ERR  %-28s cold run failed (rc=%d)\n", bt->id, rc0);
        free(pids);
        if (sched) tripi_scheduler_destroy(sched);
        tripi_engine_destroy(eng);
        return -1;
    }
    int sched_obs_batch = 0, sched_eff_cap = 0;
    unsigned long long sched_steps = 0;
    if (sched) {
        /* The barrier guarantees all B were queued together; if the scheduler still never held B
         * requests at once it capped effective_B (kv memory budget, slot pool, compat) below the
         * requested batch, and the target must not be reported as B-wide. */
        TriPiSchedStats sst;
        tripi_scheduler_stats(sched, &sst);
        if (sst.max_observed_batch < bt->batch) {
            fprintf(stderr, "[bench] ERR  %-28s batch=%d requested but the scheduler held at most %d requests at once "
                            "(effective_batch_cap=%d mem_batch_cap=%d compat_batch_cap=%d slot_pool_cap=%d) -- refusing to report a lower B\n",
                    bt->id, bt->batch, sst.max_observed_batch, sst.effective_batch_cap,
                    sst.mem_batch_cap, sst.compat_batch_cap, sst.slot_pool_cap);
            free(pids);
            tripi_scheduler_destroy(sched);
            tripi_engine_destroy(eng);
            return -1;
        }
        sched_obs_batch = sst.max_observed_batch;
        sched_eff_cap   = sst.effective_batch_cap;
        sched_steps     = sst.batched_steps;
    }

    double pp_arr[64], dec_arr[64], ttft_arr[64], tau_arr[64], p50_arr[64], p95_arr[64], p99_arr[64];
    double pp50_arr[64], pp95_arr[64], pp99_arr[64], ppmean_arr[64], ptok50_arr[64];
    double ph_tot_arr[64], ph_dr_arr[64], ph_vr_arr[64], ph_rb_arr[64], ph_io_arr[64], ph_sb_arr[64];
    double gen_arr[64];
    int    realized_min = 0, realized_max = 0, early_stop_runs = 0;
    const int eff_batch = (info.family == TRIPI_FAMILY_PIXELLM) ? pixel_batch : (bt->batch > 1 ? bt->batch : 1);
    double last_req_tps[TRIPI_SCHED_MAX_BATCH] = { 0.0 }; /* per-request tg tok/s of the last batch run */
    int n_ok = 0;
    TriPiGenStats last_st = cold_st;
    TriPiGenPhaseStats last_ph;
    memset(&last_ph, 0, sizeof(last_ph));
    (void)tripi_engine_last_phase_stats(eng, &last_ph);

    TriPiPmuCaps pmu_caps;
    tripi_pmu_probe_caps(&pmu_caps);
    TriPiPmuSession pmu_sess;
    double pmu_t0 = mono_sec();
    uint64_t pmu_prompt_toks = 0, pmu_dec_toks = 0;
    int n_runs = bench_clamp_runner_runs(bt->id, runs, 64);
    tripi_pmu_start(&pmu_sess, &pmu_caps);
    for (int r = 0; r < n_runs; r++) {
        TriPiGenStats st;
        int rrc;
        if (info.family == TRIPI_FAMILY_PIXELLM && pixel_batch > 1) {
            rrc = run_pixellm_batch_once(eng, pids, eff_prompt, &gp, pixel_batch, &st);
        } else if (use_sched_batch) {
            rrc = run_sched_batch_once(bt->id, sched, pids, eff_prompt, &gp, bt->batch, &st, last_req_tps);
        } else {
            rrc = tripi_engine_generate_ids(eng, pids, eff_prompt, &gp, NULL, NULL, NULL, NULL, &st);
        }
        if (rrc != 0) {
            tripi_pmu_stop(&pmu_sess);
            fprintf(stderr, "[bench] ERR  %-28s warm run %d failed\n", bt->id, r);
            free(pids);
            if (sched) tripi_scheduler_destroy(sched);
            tripi_engine_destroy(eng);
            return -1;
        }
        pp_arr[n_ok]     = st.pp_tps;
        dec_arr[n_ok]    = st.decode_tps;
        ttft_arr[n_ok]   = st.ttft_ms;
        tau_arr[n_ok]    = st.toks_per_pass;
        p50_arr[n_ok]    = st.itl_p50_ms;
        p95_arr[n_ok]    = st.itl_p95_ms;
        p99_arr[n_ok]    = st.itl_p99_ms;
        pp50_arr[n_ok]   = st.pass_p50_ms;
        pp95_arr[n_ok]   = st.pass_p95_ms;
        pp99_arr[n_ok]   = st.pass_p99_ms;
        ppmean_arr[n_ok] = st.pass_mean_ms;
        ptok50_arr[n_ok] = st.pass_toks_p50;
        {
            int per_req_gen = (eff_batch > 1) ? (st.generated_tokens / eff_batch) : st.generated_tokens;
            gen_arr[n_ok] = (double)per_req_gen;
            if (n_ok == 0 || per_req_gen < realized_min) realized_min = per_req_gen;
            if (n_ok == 0 || per_req_gen > realized_max) realized_max = per_req_gen;
            if (strcmp(st.finish_reason, "stop") == 0 || per_req_gen < gp.max_new) early_stop_runs++;
        }
        {
            TriPiGenPhaseStats ph;
            memset(&ph, 0, sizeof(ph));
            if (tripi_engine_last_phase_stats(eng, &ph)) {
                ph_tot_arr[n_ok] = ph.total_ms_per_tok;
                ph_dr_arr[n_ok]  = ph.draft_ms_per_tok;
                ph_vr_arr[n_ok]  = ph.verify_ms_per_tok;
                ph_rb_arr[n_ok]  = ph.rollback_ms_per_tok;
                ph_io_arr[n_ok]  = ph.exposed_io_ms_per_tok;
                ph_sb_arr[n_ok]  = ph.stream_bytes_per_tok;
                last_ph = ph;
            } else {
                ph_tot_arr[n_ok] = (st.decode_tps > 1e-9) ? (1000.0 / st.decode_tps) : 0.0;
                ph_dr_arr[n_ok]  = 0.0;
                ph_vr_arr[n_ok]  = ph_tot_arr[n_ok];
                ph_rb_arr[n_ok]  = 0.0;
                ph_io_arr[n_ok]  = (st.generated_tokens > 1) ? (st.npu_exposed_wait_s * 1e3 / (double)(st.generated_tokens - 1)) : 0.0;
                ph_sb_arr[n_ok]  = 0.0;
            }
        }
        pmu_prompt_toks += (uint64_t)st.prompt_tokens;
        pmu_dec_toks    += (uint64_t)(st.generated_tokens > 0 ? st.generated_tokens : 0);
        last_st          = st;
        n_ok++;
    }
    tripi_pmu_stop(&pmu_sess);
    double pmu_elapsed_s = mono_sec() - pmu_t0;
    if (sched) {
        TriPiSchedStats sst;
        tripi_scheduler_stats(sched, &sst);
        sched_obs_batch = sst.max_observed_batch;
        sched_eff_cap   = sst.effective_batch_cap;
        sched_steps     = sst.batched_steps;
        /* Release the scheduler before the direct single-request engine calls below (chat GeoMean). */
        tripi_scheduler_destroy(sched);
        sched = NULL;
    }

    /* Optional 3-prompt chat GeoMean (prose, code, math, 128 tokens each, reasoning off) */
    double geomean_dec = 0.0, geomean_tau = 0.0, arith_tau = 0.0;
    double gm_tps[3] = { 0.0, 0.0, 0.0 };
    double gm_tau[3] = { 0.0, 0.0, 0.0 };
    int gm_ok_cnt = 0;
    if (geomean_suite && n_ok > 0) {
        const char *suite_p[3] = { PROMPT_GM_PROSE, PROMPT_CODE, PROMPT_MATH };
        TriPiGenParams gp_gm = gp;
        gp_gm.max_new = (opts && opts->max_tokens_explicit) ? eff_max_new : 128;
        double prod = 1.0, prod_tau = 1.0, sum_tau = 0.0;
        int cnt = 0;
        for (int s = 0; s < 3; s++) {
            TriPiChatMessage msg = { "user", suite_p[s] };
            size_t rlen = 0;
            const char *eff_tmpl = info.default_template[0] ? info.default_template : NULL;
            char *rend = tripi_chat_render(info.arch, eff_tmpl, &msg, 1, false, &rlen);
            const char *txt = (rend && rlen > 0) ? rend : suite_p[s];
            size_t tlen = (rend && rlen > 0) ? rlen : strlen(suite_p[s]);
            int32_t *sp = NULL;
            int32_t sn = tripi_tok_encode(tripi_engine_tokenizer(eng), txt, tlen, -1, true, &sp);
            free(rend);
            if (sp && sn > 0) {
                TriPiGenStats sst;
                memset(&sst, 0, sizeof(sst));
                if (tripi_engine_generate_ids(eng, sp, sn, &gp_gm, NULL, NULL, NULL, NULL, &sst) == 0 && sst.decode_tps > 0.0) {
                    gm_tps[s] = sst.decode_tps;
                    gm_tau[s] = sst.toks_per_pass;
                    prod *= sst.decode_tps;
                    if (sst.toks_per_pass > 0.0) prod_tau *= sst.toks_per_pass;
                    sum_tau += sst.toks_per_pass;
                    cnt++;
                }
            }
            free(sp);
        }
        gm_ok_cnt = cnt;
        if (cnt > 0) {
            geomean_dec = pow(prod, 1.0 / (double)cnt);
            geomean_tau = (prod_tau > 0.0) ? pow(prod_tau, 1.0 / (double)cnt) : 0.0;
            arith_tau   = sum_tau / (double)cnt;
        }
    }

    double sum_pp = 0, sum_dec = 0, sum_ttft = 0, best_pp = 0, best_dec = 0, min_dec = 1e9;
    for (int i = 0; i < n_ok; i++) {
        sum_pp   += pp_arr[i];
        sum_dec  += dec_arr[i];
        sum_ttft += ttft_arr[i];
        if (pp_arr[i] > best_pp)   best_pp  = pp_arr[i];
        if (dec_arr[i] > best_dec) best_dec = dec_arr[i];
        if (dec_arr[i] < min_dec)  min_dec  = dec_arr[i];
    }
    double med_pp     = median_dbl(pp_arr, n_ok);
    double med_dec    = median_dbl(dec_arr, n_ok);
    double med_ttft   = median_dbl(ttft_arr, n_ok);
    double med_tau    = median_dbl(tau_arr, n_ok);
    double med_p50    = median_dbl(p50_arr, n_ok);
    double med_p95    = median_dbl(p95_arr, n_ok);
    double med_p99    = median_dbl(p99_arr, n_ok);
    double med_pp50   = median_dbl(pp50_arr, n_ok);
    double med_pp95   = median_dbl(pp95_arr, n_ok);
    double med_pp99   = median_dbl(pp99_arr, n_ok);
    double med_ppmean = median_dbl(ppmean_arr, n_ok);
    double med_ptok50 = median_dbl(ptok50_arr, n_ok);
    double med_ph_tot = median_dbl(ph_tot_arr, n_ok);
    double med_ph_dr  = median_dbl(ph_dr_arr,  n_ok);
    double med_ph_vr  = median_dbl(ph_vr_arr,  n_ok);
    double med_ph_rb  = median_dbl(ph_rb_arr,  n_ok);
    double med_ph_io  = median_dbl(ph_io_arr,  n_ok);
    double med_ph_sb  = median_dbl(ph_sb_arr,  n_ok);
    double med_gen    = median_dbl(gen_arr,    n_ok);

    uint64_t model_bytes = 0, drafter_bytes = 0;
    char model_fhash[TRIPI_SHA256_HEX], drafter_fhash[TRIPI_SHA256_HEX];
    hash_path_and_size(gguf_path, &model_bytes, model_fhash);
    hash_path_and_size(cfg.drafter_path, &drafter_bytes, drafter_fhash);

    double rss_mib = 0.0, hwm_mib = 0.0;
    tripi_proc_mem_mib(&rss_mib, &hwm_mib);
    int cpu0_mhz = 0, gpu_mhz = 0;
    double temp_c = 0.0;
    sample_board_telemetry(&cpu0_mhz, &gpu_mhz, &temp_c);

    if (info.family == TRIPI_FAMILY_PIXELLM) {
        fprintf(stderr,
                "  %-28s [%s] load=%5.2fs cold_ttft=%6.1fms | pp%d med=%7.1f B/s | "
                "tg%d B=%d med=%7.1f B/s (%.1f tok-eq/s, best=%.1f B/s) | "
                "rss=%.0fMiB | %dMHz %.1fC\n",
                bt->id, bt->config_class, info.load_s, cold_ttft_ms, eff_prompt, med_pp,
                bt->n_decode, pixel_batch, med_dec, med_dec / 4.0, best_dec,
                rss_mib, cpu0_mhz, temp_c);
    } else {
        fprintf(stderr,
                "  %-28s [%s/%s] load=%5.2fs cold_ttft=%6.1fms | pp%d med=%6.2f best=%6.2f | "
                "tg%d(real=%.0f,es=%d) med=%6.2f (tau=%.2f pass_p50=%.1fms itl_p50=%.1fms) | npu_jobs=%llu fb=%llu wait=%.1fms | "
                "rss=%.0f+wbuf=%.0fMiB | %dMHz %.1fC\n",
                bt->id, bt->config_class, cs.greedy ? "greedy" : "sampled", info.load_s, cold_ttft_ms, eff_prompt, med_pp, best_pp,
                eff_max_new, med_gen, early_stop_runs, med_dec, med_tau, med_pp50, med_p50,
                (unsigned long long)last_st.npu_jobs_completed,
                (unsigned long long)last_st.npu_fallback_layers,
                last_st.npu_exposed_wait_s * 1e3,
                rss_mib, (double)last_st.npu_wbuf_bytes / (1024.0 * 1024.0),
                cpu0_mhz, temp_c);
    }
    if (geomean_suite && geomean_dec > 0.0) {
        fprintf(stderr,
                "    -> chat tg128 GeoMean=%6.2f (tau_gm=%.2f arith=%.2f) | prose=%5.2f (%.2f) code=%5.2f (%.2f) math=%5.2f (%.2f)\n",
                geomean_dec, geomean_tau, arith_tau, gm_tps[0], gm_tau[0], gm_tps[1], gm_tau[1], gm_tps[2], gm_tau[2]);
    }
    if (use_sched_batch) {
        fprintf(stderr, "    -> sched batch B=%d max_observed=%d eff_cap=%d batched_steps=%llu | per-request tg tok/s:",
                bt->batch, sched_obs_batch, sched_eff_cap, sched_steps);
        for (int i = 0; i < bt->batch; i++) fprintf(stderr, " %.2f", last_req_tps[i]);
        fputc('\n', stderr);
    }

    double cmn_mc_est_mb = pmu_sess.cmn_counting ? ((double)pmu_sess.cmn_hnf_mc_reqs * 64.0 / (1024.0 * 1024.0)) : 0.0;
    double dsu_bus_est_mb = pmu_sess.dsu_active ? ((double)pmu_sess.dsu_bus_access * 32.0 / (1024.0 * 1024.0)) : 0.0;

    tripi_jb_puts(jb, "{\"id\":");
    tripi_jb_cstr(jb, bt->id);
    tripi_jb_puts(jb, ",\"config_class\":");
    tripi_jb_cstr(jb, bt->config_class);
    tripi_jb_puts(jb, ",\"arch\":");
    tripi_jb_cstr(jb, info.arch);
    tripi_jb_puts(jb, ",\"model_rel_path\":");
    tripi_jb_cstr(jb, bt->rel_gguf ? bt->rel_gguf : "");
    tripi_jb_printf(jb, ",\"model_size_bytes\":%llu,\"model_hash\":", (unsigned long long)model_bytes);
    tripi_jb_cstr(jb, info.model_fp[0] ? info.model_fp : model_fhash);
    tripi_jb_puts(jb, ",\"drafter_rel_path\":");
    tripi_jb_cstr(jb, bt->rel_drafter ? bt->rel_drafter : "");
    tripi_jb_printf(jb, ",\"drafter_size_bytes\":%llu,\"drafter_hash\":", (unsigned long long)drafter_bytes);
    tripi_jb_cstr(jb, drafter_fhash);
    tripi_jb_puts(jb, ",\"npu_rel_path\":");
    tripi_jb_cstr(jb, bt->rel_npu ? bt->rel_npu : "");
    tripi_jb_puts(jb, ",\"prompt_hash\":");
    tripi_jb_cstr(jb, prompt_hash);
    tripi_jb_printf(jb,
        ",\"prompt_tokens\":%d,\"runs\":%d,\"batch\":%d,\"kv_type\":%d,\"threads\":%d"
        ",\"load_ms\":%.2f,\"cold_ttft_ms\":%.2f,\"tok_us\":%.1f"
        ",\"load_stages\":{\"gguf_open_ms\":%.2f,\"tok_init_ms\":%.2f,\"pack_cache_open_ms\":%.2f"
        ",\"weight_pack_ms\":%.2f,\"madvise_ms\":%.2f,\"npu_validate_ms\":%.2f,\"npu_open_ms\":%.2f"
        ",\"npu_gm_preload_ms\":%.2f,\"drafter_open_ms\":%.2f,\"gpu_head_open_ms\":%.2f,\"pack_cache_hit\":%s}"
        ",\"pp_med_tps\":%.2f,\"pp_avg_tps\":%.2f,\"pp_best_tps\":%.2f,\"ttft_med_ms\":%.2f,\"ttft_avg_ms\":%.2f"
        ",\"tg_tokens\":%d,\"tg_med_tps\":%.2f,\"tg_avg_tps\":%.2f,\"tg_best_tps\":%.2f,\"tg_min_tps\":%.2f"
        ",\"tg_geomean_tps\":%.2f,\"tg_prose_tps\":%.2f,\"tg_code_tps\":%.2f,\"tg_math_tps\":%.2f,\"gm_suite_ok\":%d"
        ",\"tau_med\":%.3f,\"tau_geomean\":%.3f,\"tau_arith_mean\":%.3f,\"tau_prose\":%.3f,\"tau_code\":%.3f,\"tau_math\":%.3f"
        ",\"itl_p50_ms\":%.2f,\"itl_p95_ms\":%.2f,\"itl_p99_ms\":%.2f"
        ",\"pass_p50_ms\":%.2f,\"pass_p95_ms\":%.2f,\"pass_p99_ms\":%.2f,\"pass_mean_ms\":%.2f,\"pass_toks_p50\":%.2f"
        ",\"logical_mb_per_pass\":%.2f,\"logical_mb_per_tok\":%.2f,\"est_mb_per_tok\":%.2f"
        ",\"dram_pmu\":{\"scope\":",
        eff_prompt, n_ok, eff_batch, info.kv_type, bt->n_threads,
        info.load_s * 1e3, cold_ttft_ms, tok_us,
        info.load_timers.gguf_open_ms, info.load_timers.tok_init_ms, info.load_timers.pack_cache_open_ms,
        info.load_timers.weight_pack_ms, info.load_timers.madvise_ms, info.load_timers.npu_validate_ms,
        info.load_timers.npu_open_ms, info.load_timers.npu_gm_preload_ms, info.load_timers.drafter_open_ms,
        info.load_timers.gpu_head_open_ms, info.load_timers.pack_cache_hit ? "true" : "false",
        med_pp, n_ok ? (sum_pp / n_ok) : 0.0, best_pp, med_ttft, n_ok ? (sum_ttft / n_ok) : 0.0,
        eff_max_new, med_dec, n_ok ? (sum_dec / n_ok) : 0.0, best_dec, n_ok ? min_dec : 0.0,
        geomean_dec, gm_tps[0], gm_tps[1], gm_tps[2], gm_ok_cnt,
        med_tau, geomean_tau, arith_tau, gm_tau[0], gm_tau[1], gm_tau[2],
        med_p50, med_p95, med_p99,
        med_pp50, med_pp95, med_pp99, med_ppmean, med_ptok50,
        last_st.logical_bytes_per_pass / (1024.0 * 1024.0),
        last_st.logical_bytes_per_tok / (1024.0 * 1024.0),
        last_st.est_active_bytes_per_tok / (1024.0 * 1024.0));
    tripi_jb_cstr(jb, pmu_sess.scope);
    tripi_jb_printf(jb,
        ",\"cmn_active\":%s,\"cmn_counting\":%s,\"dsu_active\":%s,\"cmn_hnf_mc_reqs\":%llu,\"cmn_mc_est_mb_total\":%.2f"
        ",\"dsu_bus_access\":%llu,\"dsu_bus_est_mb_total\":%.2f,\"elapsed_s\":%.4f,\"prompt_tokens_total\":%llu,\"emitted_tokens_total\":%llu}"
        ",\"npu_jobs\":%llu,\"npu_fallbacks\":%llu,\"npu_exec_ms\":%.2f,\"npu_map_ms\":%.2f,\"npu_exposed_wait_ms\":%.2f"
        ",\"gpu_head_dispatches\":%llu"
        ",\"has_npu\":%s,\"has_gpu_head\":%s,\"has_mtp\":%s,\"has_drafter\":%s,\"drafter_k\":%d,\"use_pld\":%s,\"stream\":%s"
        ",\"kv_mib\":%.2f,\"rss_mib\":%.1f,\"hwm_mib\":%.1f,\"npu_wbuf_mib\":%.1f,\"npu_dma_mib\":%.1f"
        ",\"cpu0_mhz\":%d,\"gpu_mhz\":%d,\"soc_temp_c\":%.1f"
        ",\"cold_pp_tps\":%.2f,\"cold_tg_tps\":%.2f"
        ",\"phase_ms_per_tok\":{\"total\":%.3f,\"draft\":%.3f,\"verify\":%.3f,\"rollback\":%.3f,\"exposed_io\":%.3f"
        ",\"eff_draft_k\":%d,\"gate_state\":%d,\"spec_skipped_steps\":%llu,\"spec_reprobes\":%llu,\"stream_bytes_per_tok\":%.1f}",
        pmu_sess.cmn_active ? "true" : "false",
        pmu_sess.cmn_counting ? "true" : "false",
        pmu_sess.dsu_active ? "true" : "false",
        (unsigned long long)pmu_sess.cmn_hnf_mc_reqs, cmn_mc_est_mb,
        (unsigned long long)pmu_sess.dsu_bus_access, dsu_bus_est_mb, pmu_elapsed_s,
        (unsigned long long)pmu_prompt_toks, (unsigned long long)pmu_dec_toks,
        (unsigned long long)last_st.npu_jobs_completed,
        (unsigned long long)last_st.npu_fallback_layers,
        last_st.npu_exec_s * 1e3, last_st.npu_map_s * 1e3, last_st.npu_exposed_wait_s * 1e3,
        (unsigned long long)last_st.gpu_head_dispatches,
        info.has_npu ? "true" : "false",
        info.has_gpu_head ? "true" : "false",
        (info.has_mtp && bt->use_mtp) ? "true" : "false",
        (info.has_drafter && cfg.drafter_path != NULL) ? "true" : "false",
        bt->drafter_k,
        bt->use_pld ? "true" : "false",
        bt->stream_mode ? "true" : "false",
        (double)info.kv_bytes / (1024.0 * 1024.0), rss_mib, hwm_mib,
        (double)last_st.npu_wbuf_bytes / (1024.0 * 1024.0),
        (double)last_st.npu_dma_bytes / (1024.0 * 1024.0),
        cpu0_mhz, gpu_mhz, temp_c,
        cold_st.pp_tps, cold_st.decode_tps,
        med_ph_tot, med_ph_dr, med_ph_vr, med_ph_rb, med_ph_io,
        last_ph.eff_draft_k, last_ph.spec_gate_state,
        (unsigned long long)last_ph.spec_skipped_steps,
        (unsigned long long)last_ph.spec_reprobes,
        med_ph_sb);
    bench_emit_sampling_json(jb, &gp, &cs, opts);
    {
        int cold_per_req = (eff_batch > 1) ? (cold_st.generated_tokens / eff_batch) : cold_st.generated_tokens;
        bool prompt_matched = (eff_prompt == req_prompt);
        tripi_jb_printf(jb,
            ",\"effective_controls\":{\"requested_prompt_len\":%d,\"effective_prompt_len\":%d"
            ",\"prompt_len_matched\":%s,\"requested_output_cap\":%d,\"effective_output_cap\":%d"
            ",\"realized_output_med\":%.1f,\"realized_output_min\":%d,\"realized_output_max\":%d"
            ",\"early_stop_runs\":%d,\"cold_output_tokens\":%d,\"cold_finish_reason\":",
            req_prompt, eff_prompt, prompt_matched ? "true" : "false",
            eff_max_new, gp.max_new,
            med_gen, realized_min, realized_max, early_stop_runs, cold_per_req);
        tripi_jb_cstr(jb, cold_st.finish_reason[0] ? cold_st.finish_reason : "unknown");
        tripi_jb_puts(jb, ",\"last_finish_reason\":");
        tripi_jb_cstr(jb, last_st.finish_reason[0] ? last_st.finish_reason : "unknown");
        tripi_jb_printf(jb, ",\"effective_spec_mode\":\"%s\",\"effective_tmax\":%d}",
                        bench_spec_mode_str(&info, &gp), info.tmax);
    }
    tripi_jb_puts(jb, ",\"warm_samples\":{\"pp_tps\":[");
    for (int i = 0; i < n_ok; i++) tripi_jb_printf(jb, "%s%.2f", i ? "," : "", pp_arr[i]);
    tripi_jb_puts(jb, "],\"tg_tps\":[");
    for (int i = 0; i < n_ok; i++) tripi_jb_printf(jb, "%s%.2f", i ? "," : "", dec_arr[i]);
    tripi_jb_puts(jb, "],\"ttft_ms\":[");
    for (int i = 0; i < n_ok; i++) tripi_jb_printf(jb, "%s%.2f", i ? "," : "", ttft_arr[i]);
    tripi_jb_puts(jb, "],\"realized_output_tokens\":[");
    for (int i = 0; i < n_ok; i++) tripi_jb_printf(jb, "%s%.0f", i ? "," : "", gen_arr[i]);
    tripi_jb_puts(jb, "]}");
    if (bt->bench_note && bt->bench_note[0]) {
        tripi_jb_puts(jb, ",\"recommended_default\":false,\"bench_note\":");
        tripi_jb_cstr(jb, bt->bench_note);
    }
    if (info.family == TRIPI_FAMILY_PIXELLM) {
        tripi_jb_printf(jb,
            ",\"unit\":\"bytes/s\",\"batch_size\":%d"
            ",\"pp_med_bps\":%.2f,\"tg_med_bps\":%.2f,\"tg_best_bps\":%.2f"
            ",\"tg_med_tok_eq_s\":%.2f}",
            pixel_batch, med_pp, med_dec, best_dec, med_dec / 4.0);
    } else if (use_sched_batch) {
        /* TriPiScheduler batch targets: what the scheduler actually ran, plus per-request tg tok/s
         * of the last warm run (tg_med_tps above is the aggregate over the batch). */
        tripi_jb_printf(jb, ",\"batch_observed\":%d,\"batch_eff_cap\":%d,\"batched_steps\":%llu,\"tg_req_tps\":[",
                        sched_obs_batch, sched_eff_cap, sched_steps);
        for (int i = 0; i < bt->batch; i++) tripi_jb_printf(jb, "%s%.2f", i ? "," : "", last_req_tps[i]);
        tripi_jb_puts(jb, "]}");
    } else {
        tripi_jb_putc(jb, '}');
    }

    free(pids);
    tripi_engine_destroy(eng);
    return 0;
}

static bool validate_env_spec(const char *env_spec) {
    if (!env_spec || !env_spec[0]) return true;
    size_t total = strlen(env_spec);
    if (env_spec[total - 1] == ',') return false; /* reject trailing comma */
    const char *p = env_spec;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        if (len == 0 || len >= 256) return false;
        const char *eq = (const char *)memchr(p, '=', len);
        if (!eq || eq == p) return false;
        if (!comma) break;
        p = comma + 1;
    }
    return true;
}

static bool apply_env_spec(const char *env_spec) {
    if (!env_spec || !env_spec[0]) return true;
    const char *p = env_spec;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        if (len == 0 || len >= 256) return false;
        char kv[256];
        memcpy(kv, p, len);
        kv[len] = '\0';
        char *eq = strchr(kv, '=');
        if (!eq || eq == kv) return false;
        *eq = '\0';
        if (setenv(kv, eq + 1, 1) != 0) return false;
        if (!comma) break;
        p = comma + 1;
    }
    return true;
}

static int run_child_isolated_env(const char *self_exe, const char *target_id, int runs,
                                  int n_prompt, bool geomean, const BenchRunOpts *opts,
                                  const char *env_spec, char **out_json) {
    if (!validate_env_spec(env_spec)) {
        fprintf(stderr, "[bench] invalid env spec: '%s'\n", env_spec ? env_spec : "");
        return -1;
    }
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return -1; }
    if (pid == 0) {
        close(pfd[0]);
        if (dup2(pfd[1], STDOUT_FILENO) < 0) _exit(126);
        close(pfd[1]);
        if (!apply_env_spec(env_spec)) _exit(126);
        char rbuf[32], pbuf[32], tbuf[32], kbuf[32], top_p_buf[32], rp_buf[32], sbuf[32], mbuf[32];
        snprintf(rbuf, sizeof(rbuf), "%d", runs);
        snprintf(pbuf, sizeof(pbuf), "%d", n_prompt);
        const char *argv_c[32];
        int ac = 0;
        argv_c[ac++] = self_exe;
        argv_c[ac++] = "--child";
        argv_c[ac++] = target_id;
        argv_c[ac++] = "--runs";
        argv_c[ac++] = rbuf;
        if (opts && opts->prompt_len_explicit) {
            argv_c[ac++] = "--prompt-len";
            argv_c[ac++] = pbuf;
        }
        if (geomean) argv_c[ac++] = "--geomean";
        if (opts && opts->sampled) argv_c[ac++] = "--sampled";
        if (opts && (opts->temp_explicit || opts->sampled)) {
            snprintf(tbuf, sizeof(tbuf), "%.6g", (double)opts->temperature);
            argv_c[ac++] = "--temp";
            argv_c[ac++] = tbuf;
        }
        if (opts && (opts->top_k_explicit || opts->sampled)) {
            snprintf(kbuf, sizeof(kbuf), "%d", opts->top_k);
            argv_c[ac++] = "--top-k";
            argv_c[ac++] = kbuf;
        }
        if (opts && (opts->top_p_explicit || opts->sampled)) {
            snprintf(top_p_buf, sizeof(top_p_buf), "%.6g", (double)opts->top_p);
            argv_c[ac++] = "--top-p";
            argv_c[ac++] = top_p_buf;
        }
        if (opts && (opts->rp_explicit || opts->sampled)) {
            snprintf(rp_buf, sizeof(rp_buf), "%.6g", (double)opts->repeat_penalty);
            argv_c[ac++] = "--repeat-penalty";
            argv_c[ac++] = rp_buf;
        }
        if (opts && (opts->seed_explicit || opts->sampled)) {
            snprintf(sbuf, sizeof(sbuf), "%llu", (unsigned long long)opts->seed);
            argv_c[ac++] = "--seed";
            argv_c[ac++] = sbuf;
        }
        if (opts && opts->max_tokens_explicit && opts->max_tokens_cap > 0) {
            snprintf(mbuf, sizeof(mbuf), "%d", opts->max_tokens_cap);
            argv_c[ac++] = "--max-tokens";
            argv_c[ac++] = mbuf;
        }
        argv_c[ac] = NULL;
        execv(self_exe, (char *const *)argv_c);
        _exit(127);
    }
    close(pfd[1]);
    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        close(pfd[0]);
        int st_ign = 0;
        while (waitpid(pid, &st_ign, 0) < 0 && errno == EINTR) {}
        return -1;
    }
    bool read_err = false;
    for (;;) {
        if (len + 1024 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) {
                free(buf);
                close(pfd[0]);
                int st_ign = 0;
                while (waitpid(pid, &st_ign, 0) < 0 && errno == EINTR) {}
                return -1;
            }
            buf = nb;
        }
        ssize_t got = read(pfd[0], buf + len, cap - len - 1);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) { read_err = true; break; }
        if (got == 0) break;
        len += (size_t)got;
    }
    close(pfd[0]);
    buf[len] = '\0';

    int status = 0;
    pid_t wr;
    do { wr = waitpid(pid, &status, 0); } while (wr < 0 && errno == EINTR);
    if (wr < 0 || read_err || !WIFEXITED(status)) {
        free(buf);
        return -1;
    }
    int code = WEXITSTATUS(status);
    if (code == 2) { free(buf); return 2; } /* skipped cleanly */
    if (code != 0) { free(buf); return -1; }
    *out_json = buf;
    return 0;
}

static int run_child_isolated(const char *self_exe, const char *target_id, int runs,
                              int n_prompt, bool geomean, const BenchRunOpts *opts, char **out_json) {
    return run_child_isolated_env(self_exe, target_id, runs, n_prompt, geomean, opts, NULL, out_json);
}

typedef struct {
    double tg_med_tps;
    double pp_med_tps;
    double ttft_med_ms;
    double ph_total_ms;
    double ph_draft_ms;
    double ph_verify_ms;
    double ph_rollback_ms;
    double ph_io_ms;
    char   prompt_hash[TRIPI_SHA256_HEX];
    char   sampling_mode[16];
    bool   has_sampling;
    double temperature;
    int    top_k;
    double top_p;
    double repeat_penalty;
    uint64_t seed;
    int    eff_prompt_len;
    int    eff_output_cap;
    double realized_out_med;
    int    early_stop_runs;
    bool   ok;
} PairedSample;

static bool paired_controls_equal(const PairedSample *ref, const PairedSample *cur) {
    if (ref->has_sampling != cur->has_sampling) return false;
    if (strcmp(ref->sampling_mode, cur->sampling_mode) != 0) return false;
    if (ref->seed != cur->seed) return false;
    if (ref->eff_prompt_len != cur->eff_prompt_len) return false;
    if (ref->eff_output_cap != cur->eff_output_cap) return false;
    if (ref->top_k != cur->top_k) return false;
    if (!isfinite(ref->temperature) || !isfinite(cur->temperature) ||
        fabs(ref->temperature - cur->temperature) > 1e-6) return false;
    if (!isfinite(ref->top_p) || !isfinite(cur->top_p) ||
        fabs(ref->top_p - cur->top_p) > 1e-6) return false;
    if (!isfinite(ref->repeat_penalty) || !isfinite(cur->repeat_penalty) ||
        fabs(ref->repeat_penalty - cur->repeat_penalty) > 1e-6) return false;
    return true;
}

static bool parse_paired_sample(const char *json_str, PairedSample *out) {
    memset(out, 0, sizeof(*out));
    if (!json_str || !json_str[0]) return false;
    TriPiJson *root = tripi_json_parse(json_str, strlen(json_str));
    if (!root) return false;
    out->tg_med_tps  = tripi_json_get_num(root, "tg_med_tps", 0.0);
    out->pp_med_tps  = tripi_json_get_num(root, "pp_med_tps", 0.0);
    out->ttft_med_ms = tripi_json_get_num(root, "ttft_med_ms", 0.0);
    const char *phash = tripi_json_get_str(root, "prompt_hash", "");
    if (phash) snprintf(out->prompt_hash, sizeof(out->prompt_hash), "%s", phash);
    const TriPiJson *es = tripi_json_get(root, "effective_sampling");
    if (es) {
        out->has_sampling   = true;
        const char *m = tripi_json_get_str(es, "mode", "greedy");
        snprintf(out->sampling_mode, sizeof(out->sampling_mode), "%s", m ? m : "greedy");
        out->temperature    = tripi_json_get_num(es, "temperature", 0.0);
        out->top_k          = (int)tripi_json_get_i64(es, "top_k", 0);
        out->top_p          = tripi_json_get_num(es, "top_p", 1.0);
        out->repeat_penalty = tripi_json_get_num(es, "repeat_penalty", 1.0);
        out->seed           = (uint64_t)tripi_json_get_i64(es, "seed", 42);
    }
    const TriPiJson *ec = tripi_json_get(root, "effective_controls");
    if (ec) {
        out->eff_prompt_len   = (int)tripi_json_get_i64(ec, "effective_prompt_len", 0);
        out->eff_output_cap   = (int)tripi_json_get_i64(ec, "effective_output_cap", 0);
        out->realized_out_med = tripi_json_get_num(ec, "realized_output_med", 0.0);
        out->early_stop_runs  = (int)tripi_json_get_i64(ec, "early_stop_runs", 0);
    }
    const TriPiJson *ph = tripi_json_get(root, "phase_ms_per_tok");
    if (ph) {
        out->ph_total_ms    = tripi_json_get_num(ph, "total", 0.0);
        out->ph_draft_ms    = tripi_json_get_num(ph, "draft", 0.0);
        out->ph_verify_ms   = tripi_json_get_num(ph, "verify", 0.0);
        out->ph_rollback_ms = tripi_json_get_num(ph, "rollback", 0.0);
        out->ph_io_ms       = tripi_json_get_num(ph, "exposed_io", 0.0);
    }
    out->ok = (out->tg_med_tps > 0.0);
    tripi_json_free(root);
    return out->ok;
}

static double student_t95(int df) {
    /* Two-sided 95% Student-t critical values for df = 1..30, normal approx above */
    static const double tbl[31] = {
        0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042
    };
    if (df <= 0) return 12.706;
    if (df <= 30) return tbl[df];
    return 1.960;
}

static int run_paired_ab(const char *self_exe, const char *paired_arg, const char *env_a,
                         const char *env_b, int runs, int n_prompt, bool geomean,
                         const BenchRunOpts *opts,
                         int ab_blocks, int aa_blocks, const char *out_path) {
    char target_a[128], target_b[128];
    const char *comma = strchr(paired_arg, ',');
    if (comma) {
        size_t la = (size_t)(comma - paired_arg);
        if (la == 0 || la >= sizeof(target_a)) return 1;
        memcpy(target_a, paired_arg, la);
        target_a[la] = '\0';
        snprintf(target_b, sizeof(target_b), "%s", comma + 1);
    } else {
        snprintf(target_a, sizeof(target_a), "%s", paired_arg);
        snprintf(target_b, sizeof(target_b), "%s", paired_arg);
    }
    if (ab_blocks < 1) ab_blocks = 1;
    if (ab_blocks > 16) ab_blocks = 16;
    if (aa_blocks < 0) aa_blocks = 0;
    if (aa_blocks > 16) aa_blocks = 16;
    if (!validate_env_spec(env_a) || !validate_env_spec(env_b)) {
        fprintf(stderr, "[paired-ab] ERR invalid --env-a or --env-b specification\n");
        return 1;
    }

    /* 1. A/A noise calibration on target_a (each block = 2 fresh-process A runs -> 1 A/A pair) */
    double aa_diffs[32];
    int n_aa = 0;
    bool prompt_hash_match = true;
    bool controls_match = true;
    char ref_hash[TRIPI_SHA256_HEX] = { 0 };
    PairedSample ref_ctrl;
    memset(&ref_ctrl, 0, sizeof(ref_ctrl));
    bool has_ref_ctrl = false;
    for (int b = 0; b < aa_blocks; b++) {
        char *j0 = NULL, *j1 = NULL;
        PairedSample s0, s1;
        int rc0 = run_child_isolated_env(self_exe, target_a, runs, n_prompt, geomean, opts, env_a, &j0);
        int rc1 = run_child_isolated_env(self_exe, target_a, runs, n_prompt, geomean, opts, env_a, &j1);
        bool ok0 = (rc0 == 0 && parse_paired_sample(j0, &s0));
        bool ok1 = (rc1 == 0 && parse_paired_sample(j1, &s1));
        free(j0);
        free(j1);
        if (!ok0 || !ok1) {
            fprintf(stderr, "[paired-ab] ERR A/A calibration block %d failed for '%s'\n", b, target_a);
            return 1;
        }
        if (!has_ref_ctrl) {
            ref_ctrl = s0;
            has_ref_ctrl = true;
        }
        if (!s0.prompt_hash[0] || !s1.prompt_hash[0] || strcmp(s0.prompt_hash, s1.prompt_hash) != 0) {
            prompt_hash_match = false;
        } else if (!ref_hash[0]) {
            snprintf(ref_hash, sizeof(ref_hash), "%s", s0.prompt_hash);
        } else if (strcmp(ref_hash, s0.prompt_hash) != 0) {
            prompt_hash_match = false;
        }
        if (!paired_controls_equal(&ref_ctrl, &s0) || !paired_controls_equal(&ref_ctrl, &s1)) {
            controls_match = false;
        }
        aa_diffs[n_aa++] = (s1.tg_med_tps - s0.tg_med_tps) / s0.tg_med_tps * 100.0;
    }
    double aa_mean = 0.0, aa_abs_mean = 0.0, aa_sd = 0.0;
    for (int i = 0; i < n_aa; i++) {
        aa_mean += aa_diffs[i];
        aa_abs_mean += fabs(aa_diffs[i]);
    }
    if (n_aa > 0) { aa_mean /= (double)n_aa; aa_abs_mean /= (double)n_aa; }
    if (n_aa > 1) {
        double ss = 0.0;
        for (int i = 0; i < n_aa; i++) {
            double d = aa_diffs[i] - aa_mean;
            ss += d * d;
        }
        aa_sd = sqrt(ss / (double)(n_aa - 1));
    } else if (n_aa == 1) {
        aa_sd = fabs(aa_diffs[0]);
    }
    double noise_thresh_pct = fmax(1.5, 2.0 * aa_sd);

    /* 2. Interleaved ABBA (even blocks) / BAAB (odd blocks) fresh-process A/B measurement */
    double ab_diffs[32];
    double a_tps_arr[32], b_tps_arr[32], a_pp_arr[32], b_pp_arr[32], a_ttft_arr[32], b_ttft_arr[32];
    double d_ph_tot = 0.0, d_ph_dr = 0.0, d_ph_vr = 0.0, d_ph_rb = 0.0, d_ph_io = 0.0;
    int n_ab = 0;

    for (int b = 0; b < ab_blocks; b++) {
        /* Order: even block -> A, B, B, A (pairs: (0,1) and (3,2)); odd block -> B, A, A, B (pairs: (1,0) and (2,3)) */
        const int is_b[4] = { (b & 1) ? 1 : 0, (b & 1) ? 0 : 1, (b & 1) ? 0 : 1, (b & 1) ? 1 : 0 };
        PairedSample slots[4];
        for (int s = 0; s < 4; s++) {
            const char *tid = is_b[s] ? target_b : target_a;
            const char *env = is_b[s] ? env_b : env_a;
            char *js = NULL;
            int rc = run_child_isolated_env(self_exe, tid, runs, n_prompt, geomean, opts, env, &js);
            bool ok = (rc == 0 && parse_paired_sample(js, &slots[s]));
            free(js);
            if (!ok) {
                fprintf(stderr, "[paired-ab] ERR block %d slot %d (%s) failed\n", b, s, tid);
                return 1;
            }
            if (!has_ref_ctrl) {
                ref_ctrl = slots[s];
                has_ref_ctrl = true;
            }
            if (!slots[s].prompt_hash[0]) {
                prompt_hash_match = false;
            } else if (!ref_hash[0]) {
                snprintf(ref_hash, sizeof(ref_hash), "%s", slots[s].prompt_hash);
            } else if (strcmp(ref_hash, slots[s].prompt_hash) != 0) {
                prompt_hash_match = false;
            }
            if (!paired_controls_equal(&ref_ctrl, &slots[s])) {
                controls_match = false;
            }
        }
        const int pa[2] = { (b & 1) ? 1 : 0, (b & 1) ? 2 : 3 };
        const int pb[2] = { (b & 1) ? 0 : 1, (b & 1) ? 3 : 2 };
        for (int p = 0; p < 2; p++) {
            const PairedSample *sa = &slots[pa[p]];
            const PairedSample *sb = &slots[pb[p]];
            a_tps_arr[n_ab]  = sa->tg_med_tps;
            b_tps_arr[n_ab]  = sb->tg_med_tps;
            a_pp_arr[n_ab]   = sa->pp_med_tps;
            b_pp_arr[n_ab]   = sb->pp_med_tps;
            a_ttft_arr[n_ab] = sa->ttft_med_ms;
            b_ttft_arr[n_ab] = sb->ttft_med_ms;
            ab_diffs[n_ab]   = (sb->tg_med_tps - sa->tg_med_tps) / sa->tg_med_tps * 100.0;
            d_ph_tot += (sb->ph_total_ms    - sa->ph_total_ms);
            d_ph_dr  += (sb->ph_draft_ms    - sa->ph_draft_ms);
            d_ph_vr  += (sb->ph_verify_ms   - sa->ph_verify_ms);
            d_ph_rb  += (sb->ph_rollback_ms - sa->ph_rollback_ms);
            d_ph_io  += (sb->ph_io_ms       - sa->ph_io_ms);
            n_ab++;
        }
    }

    double mean_pct = 0.0, sd_pct = 0.0, mean_a = 0.0, mean_b = 0.0;
    double mean_a_pp = 0.0, mean_b_pp = 0.0, mean_a_ttft = 0.0, mean_b_ttft = 0.0;
    for (int i = 0; i < n_ab; i++) {
        mean_pct    += ab_diffs[i];
        mean_a      += a_tps_arr[i];
        mean_b      += b_tps_arr[i];
        mean_a_pp   += a_pp_arr[i];
        mean_b_pp   += b_pp_arr[i];
        mean_a_ttft += a_ttft_arr[i];
        mean_b_ttft += b_ttft_arr[i];
    }
    if (n_ab > 0) {
        mean_pct    /= (double)n_ab;
        mean_a      /= (double)n_ab;
        mean_b      /= (double)n_ab;
        mean_a_pp   /= (double)n_ab;
        mean_b_pp   /= (double)n_ab;
        mean_a_ttft /= (double)n_ab;
        mean_b_ttft /= (double)n_ab;
        d_ph_tot    /= (double)n_ab;
        d_ph_dr     /= (double)n_ab;
        d_ph_vr     /= (double)n_ab;
        d_ph_rb     /= (double)n_ab;
        d_ph_io     /= (double)n_ab;
    }
    if (n_ab > 1) {
        double ss = 0.0;
        for (int i = 0; i < n_ab; i++) {
            double d = ab_diffs[i] - mean_pct;
            ss += d * d;
        }
        sd_pct = sqrt(ss / (double)(n_ab - 1));
    }
    double se_pct = (n_ab > 0) ? (sd_pct / sqrt((double)n_ab)) : 0.0;
    double half_ci = student_t95(n_ab - 1) * se_pct;
    double ci_lo = mean_pct - half_ci;
    double ci_hi = mean_pct + half_ci;
    double med_pct = median_dbl(ab_diffs, n_ab);

    if (!ref_hash[0]) prompt_hash_match = false;
    const char *verdict = "inconclusive";
    if (!prompt_hash_match) {
        verdict = "invalid_prompt_mismatch";
    } else if (!controls_match) {
        verdict = "invalid_control_mismatch";
    } else if (mean_pct > noise_thresh_pct && ci_lo > 0.0) {
        verdict = "keep";
    } else if (mean_pct < -noise_thresh_pct && ci_hi < 0.0) {
        verdict = "revert";
    }

    fprintf(stderr,
            "[paired-ab] A=%s (%.2f tok/s, pp=%.1f, ttft=%.1fms) vs B=%s (%.2f tok/s, pp=%.1f, ttft=%.1fms) | "
            "mode=%s temp=%.4f top_k=%d top_p=%.4f rp=%.4f plen=%d cap=%d | pairs=%d (ABBA/BAAB) | "
            "diff=%+.2f%% (med=%+.2f%%, 95%% CI [%+.2f%%, %+.2f%%]) | "
            "A/A pairs=%d noise_sd=%.2f%% thresh=%.2f%% | verdict=%s\n",
            target_a, mean_a, mean_a_pp, mean_a_ttft,
            target_b, mean_b, mean_b_pp, mean_b_ttft,
            ref_ctrl.sampling_mode[0] ? ref_ctrl.sampling_mode : "greedy",
            ref_ctrl.temperature, ref_ctrl.top_k, ref_ctrl.top_p, ref_ctrl.repeat_penalty,
            ref_ctrl.eff_prompt_len, ref_ctrl.eff_output_cap,
            n_ab, mean_pct, med_pct, ci_lo, ci_hi,
            n_aa, aa_sd, noise_thresh_pct, verdict);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 4096);
    tripi_jb_puts(&jb, "{\"mode\":\"paired_ab\",\"design\":\"ABBA_BAAB\"");
    tripi_jb_puts(&jb, ",\"target_a\":"); tripi_jb_cstr(&jb, target_a);
    tripi_jb_puts(&jb, ",\"target_b\":"); tripi_jb_cstr(&jb, target_b);
    tripi_jb_puts(&jb, ",\"env_a\":");    tripi_jb_cstr(&jb, env_a ? env_a : "");
    tripi_jb_puts(&jb, ",\"env_b\":");    tripi_jb_cstr(&jb, env_b ? env_b : "");
    tripi_jb_puts(&jb, ",\"prompt_hash\":"); tripi_jb_cstr(&jb, ref_hash);
    tripi_jb_puts(&jb, ",\"effective_sampling_mode\":");
    tripi_jb_cstr(&jb, ref_ctrl.sampling_mode[0] ? ref_ctrl.sampling_mode : "greedy");
    tripi_jb_printf(&jb,
        ",\"prompt_hash_match\":%s,\"controls_match\":%s"
        ",\"effective_temperature\":%.4f,\"effective_top_k\":%d,\"effective_top_p\":%.4f,\"effective_repeat_penalty\":%.4f"
        ",\"effective_seed\":%llu,\"effective_prompt_len\":%d,\"effective_output_cap\":%d"
        ",\"runs_per_slot\":%d,\"ab_blocks\":%d,\"ab_pairs\":%d,\"aa_pairs\":%d"
        ",\"mean_a_tps\":%.3f,\"mean_b_tps\":%.3f"
        ",\"mean_a_pp_tps\":%.3f,\"mean_b_pp_tps\":%.3f"
        ",\"mean_a_ttft_ms\":%.3f,\"mean_b_ttft_ms\":%.3f"
        ",\"diff_mean_pct\":%.3f,\"diff_med_pct\":%.3f,\"diff_sd_pct\":%.3f,\"ci95_lo_pct\":%.3f,\"ci95_hi_pct\":%.3f"
        ",\"aa_abs_mean_pct\":%.3f,\"aa_sd_pct\":%.3f,\"noise_threshold_pct\":%.3f"
        ",\"delta_phase_ms_per_tok\":{\"total\":%.3f,\"draft\":%.3f,\"verify\":%.3f,\"rollback\":%.3f,\"exposed_io\":%.3f}"
        ",\"verdict\":",
        prompt_hash_match ? "true" : "false", controls_match ? "true" : "false",
        ref_ctrl.temperature, ref_ctrl.top_k, ref_ctrl.top_p, ref_ctrl.repeat_penalty,
        (unsigned long long)ref_ctrl.seed, ref_ctrl.eff_prompt_len, ref_ctrl.eff_output_cap,
        runs, ab_blocks, n_ab, n_aa,
        mean_a, mean_b, mean_a_pp, mean_b_pp, mean_a_ttft, mean_b_ttft,
        mean_pct, med_pct, sd_pct, ci_lo, ci_hi,
        aa_abs_mean, aa_sd, noise_thresh_pct,
        d_ph_tot, d_ph_dr, d_ph_vr, d_ph_rb, d_ph_io);
    tripi_jb_cstr(&jb, verdict);
    tripi_jb_puts(&jb, ",\"paired_diffs_pct\":[");
    for (int i = 0; i < n_ab; i++) tripi_jb_printf(&jb, "%s%.3f", i ? "," : "", ab_diffs[i]);
    tripi_jb_puts(&jb, "]}\n");

    bool write_ok = true;
    if (out_path && out_path[0]) {
        if (write_file_atomic(out_path, jb.buf, jb.len) != 0) {
            fprintf(stderr, "[paired-ab] ERR failed writing report '%s': %s\n", out_path, strerror(errno));
            write_ok = false;
        }
    }
    if (fwrite(jb.buf, 1, jb.len, stdout) != jb.len || fflush(stdout) != 0) write_ok = false;
    tripi_jb_free(&jb);
    return (prompt_hash_match && controls_match && write_ok) ? 0 : 1;
}

static void bench_recall(TriPiJsonBuf *jb) {
    char db_dir[] = "/tmp/tripi_bench_recall_XXXXXX";
    if (!mkdtemp(db_dir)) return;
    TriPiRecallStore *rs = tripi_recall_store_open(db_dir, NULL, NULL, true);
    if (!rs) { rmdir(db_dir); return; }

    size_t corp_cap = 262144;
    char *corp = (char *)malloc(corp_cap + 1024);
    size_t clen = 0;
    for (int i = 0; i < 600 && clen < corp_cap; i++) {
        clen += (size_t)snprintf(corp + clen, corp_cap + 1024 - clen,
            "module_%03d: handler_fn_%03d manages buffer ring slot_%04d with alignment 4096 bytes "
            "and CRC32C tag crc_id_%05d on Cortex-A520 cores.\n", i, i, i * 7, 10000 + i * 13);
    }
    double ti0 = mono_sec();
    int n_ch = tripi_recall_store_ingest(rs, "synthetic_repo.c", corp, clen, NULL, NULL, 1200, 150);
    double ing_ms = (mono_sec() - ti0) * 1e3;

    double fq_sum = 0.0, sq_sum = 0.0;
    int fm_ok = 0, sp_ok = 0;
    for (int q = 0; q < 20; q++) {
        char qbuf[128];
        snprintf(qbuf, sizeof(qbuf), "Where is crc_id_%05d handled?", 10000 + (q * 25) * 13);
        TriPiRecallHit *hits = NULL;
        int nh = 0;
        double t0 = mono_sec();
        tripi_recall_store_query(rs, qbuf, strlen(qbuf), 4, true, &hits, &nh);
        fq_sum += (mono_sec() - t0) * 1e3;
        if (nh > 0) fm_ok++;
        tripi_recall_hits_free(hits, nh);

        snprintf(qbuf, sizeof(qbuf), "buffer ring alignment Cortex-A520 module_%03d", q * 25);
        t0 = mono_sec();
        tripi_recall_store_query(rs, qbuf, strlen(qbuf), 4, false, &hits, &nh);
        sq_sum += (mono_sec() - t0) * 1e3;
        if (nh > 0) sp_ok++;
        tripi_recall_hits_free(hits, nh);
    }

    tripi_jb_printf(jb,
        ",\"a520_recall\":{\"corpus_bytes\":%zu,\"chunks\":%d,\"ingest_ms\":%.2f"
        ",\"fm_query_avg_ms\":%.3f,\"fm_hits\":%d,\"sparse_query_avg_ms\":%.3f,\"sparse_hits\":%d}",
        clen, n_ch, ing_ms, fq_sum / 20.0, fm_ok, sq_sum / 20.0, sp_ok);

    free(corp);
    tripi_recall_store_close(rs);
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", db_dir);
    int rm_rc = system(cmd);
    (void)rm_rc;
}

static int run_spec_study_cli(const char *input_path, const char *out_path_opt,
                              int n_prompt, int max_tokens) {
    TriPiSpecStudy study;
    int32_t p_toks = (n_prompt > 0) ? (int32_t)n_prompt : 512;
    int32_t o_toks = (max_tokens > 0) ? (int32_t)max_tokens : 128;

    if (!input_path || !input_path[0]) {
        /* Report supported speculation study methods & schema cleanly without fabricating HW results */
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 1024);
        tripi_jb_puts(&jb, "{\"mode\":\"spec_study_info\",\"usage\":\"tripi-bench --spec-study --spec-study-input <trials.json>\",\"methods\":[");
        for (int m = 0; m < (int)TRIPI_SPEC_METHOD_COUNT; m++) {
            if (m > 0) tripi_jb_putc(&jb, ',');
            tripi_jb_cstr(&jb, tripi_spec_method_name((TriPiSpecMethod)m));
        }
        TriPiSpecTreePruneCfg pcfg;
        tripi_spec_tree_prune_cfg_default(&pcfg);
        tripi_jb_printf(&jb,
            "],\"default_tree_prune\":{\"min_token_conf\":%.3f,\"min_cum_conf\":%.3f,\"depth_decay\":%.3f}}\n",
            (double)pcfg.min_token_conf, (double)pcfg.min_cum_conf, (double)pcfg.depth_decay);
        bool info_ok = true;
        if (out_path_opt && out_path_opt[0]) {
            if (write_file_atomic(out_path_opt, jb.buf, jb.len) != 0) {
                fprintf(stderr, "[bench] ERR --spec-study: failed writing report '%s': %s\n",
                        out_path_opt, strerror(errno));
                info_ok = false;
            }
        }
        if (fwrite(jb.buf, 1u, jb.len, stdout) != jb.len || fflush(stdout) != 0) {
            fprintf(stderr, "[bench] ERR --spec-study: failed writing JSON to stdout: %s\n", strerror(errno));
            info_ok = false;
        }
        tripi_jb_free(&jb);
        return info_ok ? 0 : 1;
    }

    TriPiJson *root = tripi_json_parse_file(input_path);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        fprintf(stderr, "[bench] ERR --spec-study: failed to parse JSON object from '%s'\n", input_path);
        tripi_json_free(root);
        return 1;
    }

    p_toks = (int32_t)tripi_json_get_i64(root, "prompt_tokens", p_toks);
    o_toks = (int32_t)tripi_json_get_i64(root, "output_tokens", o_toks);
    tripi_spec_study_init(&study, p_toks, o_toks);

    const TriPiJson *jmethods = tripi_json_get(root, "methods");
    if (!jmethods || jmethods->type != TRIPI_JSON_ARRAY || tripi_json_len(jmethods) == 0u) {
        fprintf(stderr, "[bench] ERR --spec-study: JSON input must include non-empty 'methods' array\n");
        tripi_json_free(root);
        return 2;
    }

    size_t nm = tripi_json_len(jmethods);
    for (size_t i = 0u; i < nm; i++) {
        const TriPiJson *jm = tripi_json_at(jmethods, i);
        if (!jm || jm->type != TRIPI_JSON_OBJECT) continue;
        const char *mname = tripi_json_get_str(jm, "method", NULL);
        TriPiSpecMethod method = TRIPI_SPEC_METHOD_PLAIN;
        if (!mname || !tripi_spec_method_from_str(mname, &method)) {
            fprintf(stderr, "[bench] ERR --spec-study: unknown method '%s' at index %zu\n",
                    mname ? mname : "", i);
            tripi_json_free(root);
            return 2;
        }

        TriPiSpecPrefillCost pcost;
        memset(&pcost, 0, sizeof(pcost));
        pcost.prefill_base_ms        = tripi_json_get_num(jm, "prefill_base_ms", 0.0);
        pcost.priming_overhead_ms    = tripi_json_get_num(jm, "priming_overhead_ms", 0.0);
        pcost.aux_capture_ms         = tripi_json_get_num(jm, "aux_capture_ms", 0.0);
        pcost.drafter_priming_ms     = tripi_json_get_num(jm, "drafter_priming_ms", 0.0);
        pcost.uncached_prompt_tokens = (int32_t)tripi_json_get_i64(jm, "uncached_prompt_tokens", p_toks);
        pcost.actual_aux_rows        = (int32_t)tripi_json_get_i64(jm, "actual_aux_rows", 0);
        pcost.drafter_state_reused   = tripi_json_get_bool(jm, "drafter_state_reused", false);
        (void)tripi_spec_study_set_prefill_cost(&study, method, &pcost);

        int64_t peak_mem = tripi_json_get_i64(jm, "peak_memory_bytes", 0);
        if (peak_mem > 0) {
            (void)tripi_spec_study_set_peak_memory(&study, method, (uint64_t)peak_mem);
        }

        const TriPiJson *jpasses = tripi_json_get(jm, "passes");
        if (jpasses && jpasses->type == TRIPI_JSON_ARRAY) {
            size_t np = tripi_json_len(jpasses);
            for (size_t k = 0u; k < np; k++) {
                const TriPiJson *jp = tripi_json_at(jpasses, k);
                if (!jp || jp->type != TRIPI_JSON_OBJECT) continue;
                TriPiSpecPassObs obs;
                memset(&obs, 0, sizeof(obs));
                obs.drafted_tokens   = (int32_t)tripi_json_get_i64(jp, "drafted_tokens", 0);
                obs.accepted_tokens  = (int32_t)tripi_json_get_i64(jp, "accepted_tokens", 0);
                obs.committed_tokens = (int32_t)tripi_json_get_i64(jp, "committed_tokens", 1);
                obs.draft_ms         = tripi_json_get_num(jp, "draft_ms", 0.0);
                obs.verify_ms        = tripi_json_get_num(jp, "verify_ms", 0.0);
                obs.rollback_ms      = tripi_json_get_num(jp, "rollback_ms", 0.0);
                obs.total_pass_ms    = tripi_json_get_num(jp, "total_pass_ms", 0.0);
                if (tripi_spec_study_record_pass(&study, method, &obs) != 0) {
                    fprintf(stderr, "[bench] ERR --spec-study: invalid pass obs for method '%s' idx=%zu\n",
                            mname, k);
                    tripi_json_free(root);
                    return 2;
                }
            }
        }

        const TriPiJson *jhints = tripi_json_get(jm, "literal_hints");
        if (jhints && jhints->type == TRIPI_JSON_ARRAY) {
            size_t nh = tripi_json_len(jhints);
            for (size_t k = 0u; k < nh; k++) {
                const TriPiJson *jh = tripi_json_at(jhints, k);
                if (jh && jh->type == TRIPI_JSON_BOOL) {
                    (void)tripi_spec_study_record_literal_hint(&study, method, jh->v.b);
                }
            }
        }
    }

    TriPiSpecComparison cmp;
    if (tripi_spec_study_compare(&study, &cmp) != 0) {
        fprintf(stderr, "[bench] ERR --spec-study: failed to compare recorded study observations\n");
        tripi_json_free(root);
        return 1;
    }

    /* Optional confidence-based speculative tree pruning evaluation */
    bool has_tree = false;
    TriPiSpecTreePruneStats tstats;
    memset(&tstats, 0, sizeof(tstats));
    int32_t rec_geom = 0;
    const TriPiJson *jtree = tripi_json_get(root, "tree_nodes");
    if (jtree && jtree->type == TRIPI_JSON_ARRAY && tripi_json_len(jtree) > 0u) {
        size_t nn = tripi_json_len(jtree);
        if (nn <= 256u) {
            TriPiSpecTreeNode nodes[256];
            memset(nodes, 0, nn * sizeof(nodes[0]));
            for (size_t i = 0u; i < nn; i++) {
                const TriPiJson *jn = tripi_json_at(jtree, i);
                nodes[i].token_id   = (int32_t)tripi_json_get_i64(jn, "token_id", (int64_t)i);
                nodes[i].parent_idx = (int32_t)tripi_json_get_i64(jn, "parent_idx", (int64_t)i - 1);
                nodes[i].token_conf = (float)tripi_json_get_num(jn, "token_conf", 0.5);
            }
            TriPiSpecTreePruneCfg pcfg;
            tripi_spec_tree_prune_cfg_default(&pcfg);
            pcfg.min_token_conf   = (float)tripi_json_get_num(root, "min_token_conf", pcfg.min_token_conf);
            pcfg.min_cum_conf     = (float)tripi_json_get_num(root, "min_cum_conf", pcfg.min_cum_conf);
            pcfg.max_verify_nodes = (int32_t)tripi_json_get_i64(root, "max_verify_nodes", 0);
            if (tripi_spec_prune_tree_by_conf(nodes, (int32_t)nn, &pcfg, &tstats) == 0) {
                static const int32_t kGeoms[] = { 1, 2, 4, 8, 16, 32, 64 };
                rec_geom = tripi_spec_recommend_verify_geom(
                    tstats.kept_nodes, kGeoms, (int32_t)(sizeof(kGeoms) / sizeof(kGeoms[0])));
                has_tree = true;
            }
        }
    }
    tripi_json_free(root);

    char cmp_buf[16384];
    size_t clen = tripi_spec_study_format_json(&cmp, cmp_buf, sizeof(cmp_buf));
    if (clen == 0u || clen >= sizeof(cmp_buf)) {
        fprintf(stderr, "[bench] ERR --spec-study: JSON output truncated\n");
        return 1;
    }

    TriPiJsonBuf out_jb;
    tripi_jb_init(&out_jb, clen + 512u);
    if (has_tree) {
        tripi_jb_puts(&out_jb, "{\"comparison\":");
        tripi_jb_raw(&out_jb, cmp_buf, clen);
        tripi_jb_printf(&out_jb,
            ",\"tree_prune\":{\"input_nodes\":%d,\"kept_nodes\":%d,\"pruned_nodes\":%d"
            ",\"rejection_reduction_frac\":%.4f,\"recommended_verify_geom\":%d}}\n",
            tstats.input_nodes, tstats.kept_nodes, tstats.pruned_nodes,
            tstats.rejection_reduction_frac, rec_geom);
    } else {
        tripi_jb_raw(&out_jb, cmp_buf, clen);
        tripi_jb_putc(&out_jb, '\n');
    }

    bool write_ok = true;
    if (out_path_opt && out_path_opt[0]) {
        if (write_file_atomic(out_path_opt, out_jb.buf, out_jb.len) != 0) {
            fprintf(stderr, "[bench] ERR --spec-study: failed writing report '%s': %s\n",
                    out_path_opt, strerror(errno));
            write_ok = false;
        }
    }
    if (fwrite(out_jb.buf, 1u, out_jb.len, stdout) != out_jb.len || fflush(stdout) != 0) {
        fprintf(stderr, "[bench] ERR --spec-study: failed writing JSON to stdout: %s\n", strerror(errno));
        write_ok = false;
    }
    tripi_jb_free(&out_jb);
    return write_ok ? 0 : 1;
}

static bool bench_filter_matches(const char *filter, const char *target_id) {
    if (!filter) return true;
    const char *p = filter;
    while (*p) {
        const char *c = strchr(p, ',');
        size_t tok_l = c ? (size_t)(c - p) : strlen(p);
        if (tok_l > 0 && tok_l < 128) {
            char tok[128];
            memcpy(tok, p, tok_l);
            tok[tok_l] = '\0';
            if (strstr(target_id, tok)) return true;
        }
        if (!c) break;
        p = c + 1;
    }
    return false;
}

static void print_bench_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  -o, --out FILE             Output JSON path (default: bench/scoreboard.json)\n"
        "  --filter CSV               Run targets matching comma-separated substrings\n"
        "  --child TARGET             Run one isolated target and emit JSON to stdout\n"
        "  --runs N                   Warm runs per target (min: 3, default: 3; per-runner caps: 64 LLM/BERT/detect, 16 vision/diffusion/audio/LoRA, 8 video)\n"
        "  --quick                    [deprecated] Clamped to --runs 3 (medians require runs >= 3)\n"
        "  --prompt-tokens N          Target prompt length in tokens (default: 512)\n"
        "  --prompt-len N             Alias for --prompt-tokens (T1 matched prompt control)\n"
        "  --max-tokens N             Override target decode output cap (T1 matched output control)\n"
        "  --output-cap N             Alias for --max-tokens\n"
        "  --sampled                  Enable benchmark-only sampled mode (default temp=0.7, top_k=40, top_p=0.95, seed=42)\n"
        "  --temp F                   Sampling temperature (>1e-6 enables sampled mode)\n"
        "  --top-k N                  Top-K cutoff for sampled mode (default: 40; 0=full vocab)\n"
        "  --top-p F                  Top-P nucleus cutoff for sampled mode (default: 0.95)\n"
        "  --repeat-penalty F         Repetition penalty for sampled mode (default: 1.0)\n"
        "  --seed U64                 Deterministic PRNG seed (default: 42)\n"
        "  --paired-ab A[,B]          Interleaved ABBA/BAAB comparison of two environments of THIS binary\n"
        "                             (for two independently built revisions, use scripts/run_rev_ab_compare.sh)\n"
        "  --env-a K=V,...            Environment overrides for A in --paired-ab\n"
        "  --env-b K=V,...            Environment overrides for B in --paired-ab\n"
        "  --blocks N                 ABBA/BAAB blocks for --paired-ab (default: 2)\n"
        "  --aa-blocks N              A/A noise calibration blocks for --paired-ab (default: 3)\n"
        "  --spec-study [FILE]        Run X6 7-method speculation economics comparator & tree-prune study\n"
        "  --spec-study-input FILE    JSON trials input file for --spec-study\n"
        "  --include-streaming        Include NVMe streaming targets when --filter is omitted\n"
        "  --geomean                  Run 3-prompt chat GeoMean suite (prose/code/math)\n"
        "  --in-process               Disable child subprocess isolation\n"
        "  --list-targets             Print all registered target IDs as JSON and exit\n"
        "  -h, --help                 Show this help\n",
        prog);
}

int main(int argc, char **argv) {
    {
        uint32_t abi_got = tripi_v4_abi_version();
        if (abi_got != TRIPI_V4_ABI_VERSION) {
            fprintf(stderr, "tripi-bench: libtripi_v4 ABI mismatch: runtime=0x%08x expected=0x%08x\n",
                    abi_got, (uint32_t)TRIPI_V4_ABI_VERSION);
            return 1;
        }
    }
    char default_out[256];
    snprintf(default_out, sizeof(default_out), "bench/scoreboard.json");
    const char *out_path = default_out;
    bool        out_explicit = false;
    const char *filter   = NULL;
    const char *child_id = NULL;
    const char *paired_ab = NULL;
    const char *env_a    = NULL;
    const char *env_b    = NULL;
    bool        spec_study = false;
    const char *spec_study_input = NULL;
    int runs             = 3;
    int n_prompt         = 512;
    int ab_blocks        = 2;
    int aa_blocks        = 3;
    bool include_stream  = false;
    bool geomean         = false;
    bool in_process      = false;
    bool list_targets    = false;
    BenchRunOpts run_opts;
    bench_run_opts_default(&run_opts);
    bench_run_opts_apply_env(&run_opts, &n_prompt);

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) && i + 1 < argc) {
            out_path = argv[++i];
            out_explicit = true;
        }
        else if (strcmp(argv[i], "--filter") == 0 && i + 1 < argc) filter = argv[++i];
        else if (strcmp(argv[i], "--child") == 0 && i + 1 < argc) child_id = argv[++i];
        else if (strcmp(argv[i], "--paired-ab") == 0 && i + 1 < argc) paired_ab = argv[++i];
        else if (strcmp(argv[i], "--env-a") == 0 && i + 1 < argc) env_a = argv[++i];
        else if (strcmp(argv[i], "--env-b") == 0 && i + 1 < argc) env_b = argv[++i];
        else if (strcmp(argv[i], "--spec-study") == 0) {
            spec_study = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                spec_study_input = argv[++i];
            }
        }
        else if (strcmp(argv[i], "--spec-study-input") == 0 && i + 1 < argc) {
            spec_study = true;
            spec_study_input = argv[++i];
        }
        else if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) {
            const char *arg = argv[++i];
            if (!bench_parse_int_checked(arg, 1, INT_MAX, &ab_blocks)) {
                fprintf(stderr, "[bench] ERR invalid --blocks: '%s' (expected integer in [1, %d])\n", arg, INT_MAX);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--aa-blocks") == 0 && i + 1 < argc) {
            const char *arg = argv[++i];
            if (!bench_parse_int_checked(arg, 0, INT_MAX, &aa_blocks)) {
                fprintf(stderr, "[bench] ERR invalid --aa-blocks: '%s' (expected integer in [0, %d])\n", arg, INT_MAX);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            const char *arg = argv[++i];
            if (!bench_parse_int_checked(arg, 1, INT_MAX, &runs)) {
                fprintf(stderr, "[bench] ERR invalid --runs: '%s' (expected integer in [1, %d])\n", arg, INT_MAX);
                return 2;
            }
        }
        else if ((strcmp(argv[i], "--prompt-tokens") == 0 || strcmp(argv[i], "--prompt-len") == 0) && i + 1 < argc) {
            const char *arg = argv[++i];
            if (!bench_parse_int_checked(arg, 1, INT_MAX, &n_prompt)) {
                fprintf(stderr, "[bench] ERR invalid --prompt-len / --prompt-tokens: '%s' (expected integer in [1, %d])\n",
                        arg, INT_MAX);
                return 2;
            }
            run_opts.prompt_len_explicit = true;
            run_opts.prompt_len_invalid  = false;
        } else if ((strcmp(argv[i], "--max-tokens") == 0 || strcmp(argv[i], "--output-cap") == 0) && i + 1 < argc) {
            const char *arg = argv[++i];
            if (!bench_parse_int_checked(arg, 1, INT_MAX, &run_opts.max_tokens_cap)) {
                fprintf(stderr, "[bench] ERR invalid --max-tokens / --output-cap: '%s' (expected integer in [1, %d])\n",
                        arg, INT_MAX);
                return 2;
            }
            run_opts.max_tokens_explicit = true;
            run_opts.max_tokens_invalid  = false;
        } else if (strcmp(argv[i], "--sampled") == 0) {
            run_opts.sampled = true;
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            run_opts.temperature   = strtof(argv[++i], NULL);
            run_opts.temp_explicit = true;
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            const char *arg = argv[++i];
            if (!bench_parse_int_checked(arg, 0, INT_MAX, &run_opts.top_k)) {
                fprintf(stderr, "[bench] ERR invalid --top-k: '%s' (expected integer in [0, %d])\n", arg, INT_MAX);
                return 2;
            }
            run_opts.top_k_explicit = true;
            run_opts.top_k_invalid  = false;
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            run_opts.top_p          = strtof(argv[++i], NULL);
            run_opts.top_p_explicit = true;
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            run_opts.repeat_penalty = strtof(argv[++i], NULL);
            run_opts.rp_explicit    = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            run_opts.seed          = strtoull(argv[++i], NULL, 10);
            run_opts.seed_explicit = true;
        } else if (strcmp(argv[i], "--include-streaming") == 0) include_stream = true;
        else if (strcmp(argv[i], "--geomean") == 0) geomean = true;
        else if (strcmp(argv[i], "--in-process") == 0) in_process = true;
        else if (strcmp(argv[i], "--quick") == 0) {
            fprintf(stderr, "[bench] notice: --quick is deprecated; enforcing minimum --runs %d for median reporting\n",
                    TRIPI_BENCH_MIN_RUNS);
            runs = TRIPI_BENCH_MIN_RUNS;
        }
        else if (strcmp(argv[i], "--list-targets") == 0) list_targets = true;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_bench_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "[bench] ERR unknown or incomplete argument: '%s'\n", argv[i]);
            print_bench_usage(argv[0]);
            return 2;
        }
    }

    if (spec_study) {
        if (run_opts.prompt_len_invalid || run_opts.max_tokens_invalid) {
            (void)bench_run_opts_finalize(&run_opts);
            return 2;
        }
        return run_spec_study_cli(spec_study_input, out_explicit ? out_path : NULL,
                                  n_prompt, run_opts.max_tokens_cap);
    }

    if (list_targets) {
        TriPiJsonBuf ljb;
        tripi_jb_init(&ljb, 4096);
        tripi_jb_printf(&ljb, "{\"total_targets\":%zu,\"targets\":[",
                        sizeof(TARGETS) / sizeof(TARGETS[0]));
        for (size_t i = 0; i < sizeof(TARGETS) / sizeof(TARGETS[0]); i++) {
            if (i > 0) tripi_jb_putc(&ljb, ',');
            tripi_jb_puts(&ljb, "{\"id\":"); tripi_jb_cstr(&ljb, TARGETS[i].id);
            tripi_jb_puts(&ljb, ",\"config_class\":"); tripi_jb_cstr(&ljb, TARGETS[i].config_class);
            tripi_jb_printf(&ljb, ",\"default_decode\":%d,\"batch\":%d,\"tmax\":%d}",
                            TARGETS[i].n_decode, TARGETS[i].batch > 1 ? TARGETS[i].batch : 1, TARGETS[i].tmax);
        }
        tripi_jb_puts(&ljb, "]}\n");
        fwrite(ljb.buf, 1, ljb.len, stdout);
        tripi_jb_free(&ljb);
        return 0;
    }

    if (!bench_run_opts_finalize(&run_opts)) return 2;
    if (runs < TRIPI_BENCH_MIN_RUNS) {
        fprintf(stderr, "[bench] notice: clamping --runs %d -> %d (minimum %d warm runs required for median reporting)\n",
                runs, TRIPI_BENCH_MIN_RUNS, TRIPI_BENCH_MIN_RUNS);
        runs = TRIPI_BENCH_MIN_RUNS;
    } else if (runs > 64) {
        fprintf(stderr, "[bench] notice: clamping --runs %d -> 64 (maximum supported warm runs is 64)\n", runs);
        runs = 64;
    }
    if (run_opts.prompt_len_explicit) {
        if (n_prompt < 1) {
            fprintf(stderr, "[bench] ERR invalid --prompt-len / --prompt-tokens: %d (must be >= 1)\n", n_prompt);
            return 2;
        }
    } else if (n_prompt < 16) {
        n_prompt = 16;
    }
    {
        int64_t req_span = (int64_t)n_prompt +
                           (int64_t)(run_opts.max_tokens_cap > 0 ? run_opts.max_tokens_cap : 0) + 64LL;
        if (req_span > (int64_t)INT_MAX) {
            fprintf(stderr, "[bench] ERR prompt_len=%d + output_cap=%d overflows INT_MAX\n",
                    n_prompt, run_opts.max_tokens_cap);
            return 2;
        }
    }

    char root[512];
    resolve_models_root(root, sizeof(root));

    /* Isolated child mode: execute exactly one target and emit single JSON object to stdout */
    if (child_id) {
        for (size_t i = 0; i < sizeof(TARGETS) / sizeof(TARGETS[0]); i++) {
            if (strcmp(TARGETS[i].id, child_id) == 0) {
                TriPiJsonBuf jb;
                tripi_jb_init(&jb, 2048);
                int rc = run_one_target_json(&TARGETS[i], root, runs, n_prompt, geomean, &run_opts, &jb);
                if (rc == 0) fwrite(jb.buf, 1, jb.len, stdout);
                tripi_jb_free(&jb);
                return (rc == 0) ? 0 : ((rc == 2) ? 2 : 1);
            }
        }
        fprintf(stderr, "[bench] unknown --child target '%s'\n", child_id);
        return 1;
    }

    char self_exe[1024];
    ssize_t sl = readlink("/proc/self/exe", self_exe, sizeof(self_exe) - 1);
    if (sl > 0) self_exe[sl] = '\0';
    else snprintf(self_exe, sizeof(self_exe), "%s", argv[0]);

    if (paired_ab) {
        return run_paired_ab(self_exe, paired_ab, env_a, env_b, runs, n_prompt,
                             geomean, &run_opts, ab_blocks, aa_blocks,
                             out_explicit ? out_path : NULL);
    }

    if (filter) {
        size_t n_matched = 0u;
        for (size_t i = 0; i < sizeof(TARGETS) / sizeof(TARGETS[0]); i++) {
            if (bench_filter_matches(filter, TARGETS[i].id)) n_matched++;
        }
        if (n_matched == 0u) {
            fprintf(stderr, "[bench] ERR --filter '%s' matched 0 targets (use --list-targets to see registered IDs)\n",
                    filter);
            return 2;
        }
    }

    TriPiPmuCaps top_caps;
    tripi_pmu_probe_caps(&top_caps);
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 16384);
    tripi_jb_printf(&jb, "{\"engine\":\"tripi-pure-c\",\"timestamp\":%ld,\"requested_runs\":%d,\"runs_per_model\":%d,"
                         "\"runner_max_runs\":{\"llm\":64,\"detect\":64,\"embed\":64,\"rerank\":64,\"vision\":16,\"diffusion\":16,\"audio\":16,\"lora\":16,\"video\":8},"
                         "\"isolated_subprocesses\":%s,"
                         "\"bench_controls\":{\"mode\":\"%s\",\"prompt_len\":%d,\"output_cap\":%d,"
                         "\"temperature\":%.4f,\"top_k\":%d,\"top_p\":%.4f,\"repeat_penalty\":%.4f,\"seed\":%llu},",
                    (long)time(NULL), runs, runs, in_process ? "false" : "true",
                    run_opts.sampled ? "sampled" : "greedy", n_prompt, run_opts.max_tokens_cap,
                    (double)run_opts.temperature, run_opts.top_k, (double)run_opts.top_p,
                    (double)run_opts.repeat_penalty, (unsigned long long)run_opts.seed);
    emit_provenance_json(&jb, geomean, &top_caps);
    tripi_jb_puts(&jb, ",\"models\":[");

    bool first = true;
    int n_failed = 0;
    int n_skipped = 0;
    for (size_t i = 0; i < sizeof(TARGETS) / sizeof(TARGETS[0]); i++) {
        if (TARGETS[i].stream_mode && !include_stream && !filter) continue;
        if (TARGETS[i].optional_staged && !filter) {
            char opt_path[1024];
            bool staged = resolve_optional_staged_target(&TARGETS[i], root, opt_path, sizeof(opt_path), NULL, 0u);
            if (staged && TARGETS[i].rel_mmproj && TARGETS[i].rel_mmproj[0]) {
                char mm_path[1024];
                snprintf(mm_path, sizeof(mm_path), "%s/%s", root, TARGETS[i].rel_mmproj);
                staged = file_exists(mm_path);
            }
            if (!staged) continue;
        }
        if (filter && !bench_filter_matches(filter, TARGETS[i].id)) continue;

        if (in_process) {
            TriPiJsonBuf item;
            tripi_jb_init(&item, 2048);
            int rc = run_one_target_json(&TARGETS[i], root, runs, n_prompt, geomean, &run_opts, &item);
            if (rc == 0) {
                if (!first) tripi_jb_putc(&jb, ',');
                first = false;
                tripi_jb_puts(&jb, "\n    ");
                tripi_jb_puts(&jb, item.buf);
            } else if (rc == 2) {
                n_skipped++;
            } else if (rc < 0) {
                n_failed++;
            }
            tripi_jb_free(&item);
        } else {
            char *child_json = NULL;
            int rc = run_child_isolated(self_exe, TARGETS[i].id, runs, n_prompt, geomean, &run_opts, &child_json);
            if (rc == 0 && child_json && child_json[0]) {
                if (!first) tripi_jb_putc(&jb, ',');
                first = false;
                tripi_jb_puts(&jb, "\n    ");
                tripi_jb_puts(&jb, child_json);
            } else if (rc == 2) {
                n_skipped++;
            } else if (rc < 0) {
                fprintf(stderr, "[bench] FAIL isolated child %s failed!\n", TARGETS[i].id);
                n_failed++;
            }
            free(child_json);
        }
    }

    tripi_jb_puts(&jb, "\n  ]");
    if (!filter) bench_recall(&jb);
    tripi_jb_printf(&jb, ",\"skipped_targets\":%d,\"failed_targets\":%d}\n", n_skipped, n_failed);

    bool write_ok = true;
    if (write_file_atomic(out_path, jb.buf, jb.len) != 0) {
        fprintf(stderr, "[bench] ERR failed to save scoreboard -> %s: %s\n", out_path, strerror(errno));
        write_ok = false;
    } else {
        fprintf(stderr, "[bench] Saved scoreboard -> %s (failed=%d)\n", out_path, n_failed);
    }
    if (fwrite(jb.buf, 1u, jb.len, stdout) != jb.len || fflush(stdout) != 0) {
        fprintf(stderr, "[bench] ERR failed writing scoreboard JSON to stdout: %s\n", strerror(errno));
        write_ok = false;
    }
    tripi_jb_free(&jb);
    return (n_failed == 0 && write_ok) ? 0 : 1;
}
