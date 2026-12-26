/*
 * tripi_episodic_archive.c - Off-Path Episodic Turn & Large Tool Output Archival (R3).
 *
 * Server-only module (never exported in libtripi_engine.map, zero abort()/exit()).
 * Uses only symbols already exported by libtripi_engine (tripi_json_parse, tripi_json_free,
 * tripi_jb_*, tripi_sha256_*, tripi_tok_free) plus tripi_recall_plan.* and tripi_affinity.h.
 */
#define _GNU_SOURCE

#include "tripi_episodic_archive.h"
#include "tripi_affinity.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Internal Constants & Helpers
 * ============================================================================ */

#define EP_META_MAGIC            0x31415045u /* "EPA1" */
#define EP_META_VERSION          1u
#define EP_META_MAX_SESSIONS     65536u
#define EP_META_MAX_DOCS         1000000u
#define EP_SEARCH_CACHE_SLOTS    64u
#define EP_HTTP_MAX_BODY_BYTES   (64u * 1024u)

static const char *const kUnaffectedStores[] = {
    "kv_prefix_checkpoints",
    "mkkv_resident_pages",
    "responses_store",
};

static void ep_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static double ep_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static double ep_mono_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static void ep_mono_deadline(uint32_t add_ms, struct timespec *out) {
    clock_gettime(CLOCK_MONOTONIC, out);
    uint64_t ns = (uint64_t)out->tv_nsec + (uint64_t)(add_ms % 1000u) * 1000000ULL;
    out->tv_sec  += (time_t)(add_ms / 1000u) + (time_t)(ns / 1000000000ULL);
    out->tv_nsec  = (long)(ns % 1000000000ULL);
}

static int ep_cond_init_monotonic(pthread_cond_t *cv) {
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) != 0) return -1;
    (void)pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    int rc = pthread_cond_init(cv, &attr);
    pthread_condattr_destroy(&attr);
    return (rc == 0) ? 0 : -1;
}

static uint64_t ep_fnv1a64(const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool ep_is_safe_id_char(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
}

static bool ep_id_valid(const char *s, size_t max_len) {
    if (!s) return false;
    size_t len = strnlen(s, max_len + 1u);
    if (len == 0u || len > max_len) return false;
    unsigned char c0 = (unsigned char)s[0];
    if (!((c0 >= 'a' && c0 <= 'z') || (c0 >= 'A' && c0 <= 'Z') || (c0 >= '0' && c0 <= '9'))) {
        return false;
    }
    for (size_t i = 0; i < len; i++) {
        if (!ep_is_safe_id_char((unsigned char)s[i])) return false;
        if (i + 1u < len && s[i] == '.' && s[i + 1u] == '.') return false;
    }
    return true;
}

static bool ep_turn_id_valid(const char *s, size_t max_len) {
    if (!s) return false;
    size_t len = strnlen(s, max_len + 1u);
    if (len == 0u || len > max_len) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x21u || c > 0x7Eu) return false;
    }
    return true;
}

static char ep_role_tag(TriPiEpisodicRole r) {
    switch (r) {
        case TRIPI_EP_ROLE_USER:      return 'u';
        case TRIPI_EP_ROLE_ASSISTANT: return 'a';
        case TRIPI_EP_ROLE_TOOL:      return 't';
        default:                      return 'x';
    }
}

static void ep_pin_worker_a520(bool pin_enabled) {
    if (!pin_enabled) return;
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
    tripi_pin_recall_a520();
#elif defined(__linux__)
    /* Portable fallback on non-ARM64 Linux hosts: honor explicit TRIPI_RECALL_CPUS
     * if configured, otherwise inherit host scheduler CPUs cleanly. */
    const char *cpus = getenv("TRIPI_RECALL_CPUS");
    if (cpus && cpus[0]) {
        tripi_pin_recall_a520();
    }
#endif
}

static int ep_mkdir_p(const char *dir) {
    if (!dir || !dir[0]) return -EINVAL;
    char tmp[1280];
    int n = snprintf(tmp, sizeof(tmp), "%s", dir);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return -ENAMETOOLONG;
    size_t len = (size_t)n;
    while (len > 1u && tmp[len - 1u] == '/') tmp[--len] = '\0';
    for (size_t i = 1u; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -errno;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -errno;
    return 0;
}

static int ep_write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (w == 0) return -EIO;
        done += (size_t)w;
    }
    return 0;
}

static int ep_read_all_fd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t r = read(fd, p + done, len - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO;
        done += (size_t)r;
    }
    return 0;
}

static void ep_fsync_dir(const char *dir) {
    if (!dir || !dir[0]) return;
    int dfd = open(dir, O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
}

/* ============================================================================
 * Public Configuration, Unaffected Stores & Pressure Check
 * ============================================================================ */

void tripi_episodic_config_default(TriPiEpisodicConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled                   = false; /* --episodic-archive OFF by default */
    cfg->pressure_ratio            = TRIPI_EPISODIC_DEFAULT_PRESSURE_RATIO;
    cfg->tool_output_trigger_chars = TRIPI_EPISODIC_DEFAULT_TOOL_TRIGGER_CHARS;
    cfg->queue_max_jobs            = TRIPI_EPISODIC_DEFAULT_QUEUE_MAX_JOBS;
    cfg->queue_max_bytes           = TRIPI_EPISODIC_DEFAULT_QUEUE_MAX_BYTES;
    cfg->max_job_bytes             = TRIPI_EPISODIC_DEFAULT_MAX_JOB_BYTES;
    cfg->batch_sync_writes         = TRIPI_EPISODIC_DEFAULT_BATCH_SYNC_WRITES;
    cfg->batch_sync_idle_ms        = TRIPI_EPISODIC_DEFAULT_BATCH_SYNC_IDLE_MS;
    cfg->session_max_docs          = TRIPI_EPISODIC_DEFAULT_SESSION_MAX_DOCS;
    cfg->session_max_bytes         = TRIPI_EPISODIC_DEFAULT_SESSION_MAX_BYTES;
    cfg->global_max_docs           = TRIPI_EPISODIC_DEFAULT_GLOBAL_MAX_DOCS;
    cfg->global_max_bytes          = TRIPI_EPISODIC_DEFAULT_GLOBAL_MAX_BYTES;
    cfg->max_sessions              = TRIPI_EPISODIC_DEFAULT_MAX_SESSIONS;
    cfg->journal_max_turns         = TRIPI_EPISODIC_DEFAULT_JOURNAL_MAX_TURNS;
    cfg->journal_max_bytes         = TRIPI_EPISODIC_DEFAULT_JOURNAL_MAX_BYTES;
    cfg->chunk_chars               = TRIPI_EPISODIC_DEFAULT_CHUNK_CHARS;
    cfg->overlap_chars             = TRIPI_EPISODIC_DEFAULT_OVERLAP_CHARS;
    cfg->pin_a520                  = true;
    cfg->state_dir[0]              = '\0';
}

static bool ep_parse_env_u64(const char *name, uint64_t *out) {
    const char *v = getenv(name);
    if (!v || !v[0]) return false;
    char *end = NULL;
    errno = 0;
    unsigned long long parsed = strtoull(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0') return false;
    *out = (uint64_t)parsed;
    return true;
}

void tripi_episodic_config_from_env(TriPiEpisodicConfig *cfg) {
    if (!cfg) return;
    const char *en = getenv("TRIPI_EPISODIC_ARCHIVE");
    if (en && en[0]) {
        if (strcmp(en, "1") == 0 || strcasecmp(en, "true") == 0 || strcasecmp(en, "on") == 0) {
            cfg->enabled = true;
        } else if (strcmp(en, "0") == 0 || strcasecmp(en, "false") == 0 || strcasecmp(en, "off") == 0) {
            cfg->enabled = false;
        }
    }
    const char *pr = getenv("TRIPI_EPISODIC_PRESSURE_RATIO");
    if (pr && pr[0]) {
        char *end = NULL;
        errno = 0;
        double d = strtod(pr, &end);
        if (errno == 0 && end != pr && *end == '\0' && isfinite(d) && d > 0.0 && d <= 1.0) {
            cfg->pressure_ratio = d;
        }
    }
    uint64_t u = 0;
    if (ep_parse_env_u64("TRIPI_EPISODIC_TOOL_CHARS", &u))        cfg->tool_output_trigger_chars = (size_t)u;
    if (ep_parse_env_u64("TRIPI_EPISODIC_QUEUE_JOBS", &u))        cfg->queue_max_jobs = (size_t)u;
    if (ep_parse_env_u64("TRIPI_EPISODIC_QUEUE_BYTES", &u))       cfg->queue_max_bytes = (size_t)u;
    if (ep_parse_env_u64("TRIPI_EPISODIC_SESSION_MAX_DOCS", &u))  cfg->session_max_docs = (uint32_t)u;
    if (ep_parse_env_u64("TRIPI_EPISODIC_SESSION_MAX_BYTES", &u)) cfg->session_max_bytes = (size_t)u;
    if (ep_parse_env_u64("TRIPI_EPISODIC_GLOBAL_MAX_DOCS", &u))   cfg->global_max_docs = (uint32_t)u;
    if (ep_parse_env_u64("TRIPI_EPISODIC_GLOBAL_MAX_BYTES", &u))  cfg->global_max_bytes = (size_t)u;
}

int tripi_episodic_config_validate(const TriPiEpisodicConfig *cfg, char *err_buf, size_t err_cap) {
    if (!cfg) {
        ep_set_err(err_buf, err_cap, "episodic config is NULL");
        return -EINVAL;
    }
    if (!isfinite(cfg->pressure_ratio) || cfg->pressure_ratio <= 0.0 || cfg->pressure_ratio > 1.0) {
        ep_set_err(err_buf, err_cap, "pressure_ratio must be finite and in (0.0, 1.0]");
        return -EINVAL;
    }
    if (cfg->queue_max_jobs == 0u || cfg->queue_max_jobs > 4096u) {
        ep_set_err(err_buf, err_cap, "queue_max_jobs must be in [1, 4096]");
        return -EINVAL;
    }
    if (cfg->queue_max_bytes < 256u || cfg->queue_max_bytes > (256u * 1024u * 1024u)) {
        ep_set_err(err_buf, err_cap, "queue_max_bytes must be in [256, 256 MiB]");
        return -EINVAL;
    }
    if (cfg->max_job_bytes < 64u) {
        ep_set_err(err_buf, err_cap, "max_job_bytes must be >= 64");
        return -EINVAL;
    }
    if (cfg->batch_sync_writes == 0u || cfg->batch_sync_writes > 4096u) {
        ep_set_err(err_buf, err_cap, "batch_sync_writes must be in [1, 4096]");
        return -EINVAL;
    }
    if (cfg->batch_sync_idle_ms == 0u || cfg->batch_sync_idle_ms > 300000u) {
        ep_set_err(err_buf, err_cap, "batch_sync_idle_ms must be in [1, 300000]");
        return -EINVAL;
    }
    if (cfg->session_max_docs == 0u || cfg->session_max_bytes < 128u) {
        ep_set_err(err_buf, err_cap, "session_max_docs >= 1 and session_max_bytes >= 128 required");
        return -EINVAL;
    }
    if (cfg->global_max_docs == 0u || cfg->global_max_bytes < 128u) {
        ep_set_err(err_buf, err_cap, "global_max_docs >= 1 and global_max_bytes >= 128 required");
        return -EINVAL;
    }
    if (cfg->global_max_docs < cfg->session_max_docs ||
        cfg->global_max_bytes < cfg->session_max_bytes) {
        ep_set_err(err_buf, err_cap, "global retention caps must be >= per-session retention caps");
        return -EINVAL;
    }
    if (cfg->max_sessions == 0u || cfg->max_sessions > EP_META_MAX_SESSIONS) {
        ep_set_err(err_buf, err_cap, "max_sessions must be in [1, %u]", EP_META_MAX_SESSIONS);
        return -EINVAL;
    }
    if (cfg->journal_max_turns > 1024u || cfg->journal_max_bytes > (64u * 1024u * 1024u)) {
        ep_set_err(err_buf, err_cap, "journal caps out of bounds");
        return -EINVAL;
    }
    if (cfg->chunk_chars <= 0 || cfg->overlap_chars < 0 || cfg->overlap_chars >= cfg->chunk_chars) {
        ep_set_err(err_buf, err_cap, "invalid chunk_chars / overlap_chars");
        return -EINVAL;
    }
    return 0;
}

const char *tripi_episodic_reject_reason_name(TriPiEpisodicRejectReason reason) {
    switch (reason) {
        case TRIPI_EP_REJECT_NONE:              return "none";
        case TRIPI_EP_REJECT_INVALID_INPUT:     return "invalid_input";
        case TRIPI_EP_REJECT_INVALID_SCOPE:     return "invalid_scope";
        case TRIPI_EP_REJECT_DISABLED:          return "disabled";
        case TRIPI_EP_REJECT_OPT_OUT:           return "opt_out";
        case TRIPI_EP_REJECT_ROLE_EXCLUDED:     return "role_excluded";
        case TRIPI_EP_REJECT_DRAFT_REJECTED:    return "draft_rejected";
        case TRIPI_EP_REJECT_INCOMPLETE_TOOL:   return "incomplete_tool";
        case TRIPI_EP_REJECT_TURN_FAILED:       return "turn_failed";
        case TRIPI_EP_REJECT_TURN_CANCELLED:    return "turn_cancelled";
        case TRIPI_EP_REJECT_INJECTED_EVIDENCE: return "injected_evidence";
        case TRIPI_EP_REJECT_HIDDEN_REASONING:  return "hidden_reasoning";
        case TRIPI_EP_REJECT_EMPTY_AFTER_STRIP: return "empty_after_strip";
        case TRIPI_EP_REJECT_OVERSIZE:          return "oversize";
        default:                                return "unknown";
    }
}

const char *const *tripi_episodic_unaffected_stores(size_t *out_count) {
    if (out_count) *out_count = sizeof(kUnaffectedStores) / sizeof(kUnaffectedStores[0]);
    return kUnaffectedStores;
}

bool tripi_episodic_check_pressure(
    const TriPiEpisodicConfig *cfg,
    int32_t logical_history_tokens,
    int32_t effective_ctx_limit,
    double *out_ratio
) {
    if (out_ratio) *out_ratio = 0.0;
    /* Strictly require a positive effective context limit; NEVER infer from physical KV wrap. */
    if (!cfg || effective_ctx_limit <= 0 || logical_history_tokens <= 0) {
        return false;
    }
    double ratio = (double)logical_history_tokens / (double)effective_ctx_limit;
    if (out_ratio) *out_ratio = ratio;
    return ratio >= cfg->pressure_ratio;
}

/* ============================================================================
 * OpenAI & Ollama Protocol Metadata Parser (conversation_id & archive_opt_out)
 * ============================================================================ */

static bool ep_json_str_no_nul(const TriPiJson *node, const char **out_s, size_t *out_len) {
    if (!node || node->type != TRIPI_JSON_STRING || !node->v.str.s) return false;
    if (tripi_json_str_has_nul(node)) return false;
    if (out_s) *out_s = node->v.str.s;
    if (out_len) *out_len = node->v.str.len;
    return true;
}

int tripi_episodic_parse_request_meta(
    const TriPiJson *req_json,
    const char *header_conv_id,
    bool is_ollama_api,
    TriPiEpisodicRequestMeta *out,
    char *err_buf,
    size_t err_cap
) {
    if (!out) {
        ep_set_err(err_buf, err_cap, "out metadata struct is NULL");
        return -EINVAL;
    }
    memset(out, 0, sizeof(*out));
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    const char *hdr_cid = (header_conv_id && header_conv_id[0]) ? header_conv_id : NULL;
    if (hdr_cid && !ep_id_valid(hdr_cid, TRIPI_RECALL_CONV_MAX_LEN)) {
        ep_set_err(err_buf, err_cap, "invalid X-Conversation-Id header");
        return -EINVAL;
    }

    const char *json_cid = NULL;
    if (req_json && req_json->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *jc = tripi_json_get(req_json, "conversation_id");
        if (jc && jc->type != TRIPI_JSON_NULL) {
            const char *s = NULL;
            size_t sl = 0u;
            if (!ep_json_str_no_nul(jc, &s, &sl) || !ep_id_valid(s, TRIPI_RECALL_CONV_MAX_LEN)) {
                ep_set_err(err_buf, err_cap, "invalid conversation_id in request JSON");
                return -EINVAL;
            }
            json_cid = s;
        }
        /* OpenAI metadata.conversation_id or Ollama options.conversation_id */
        const TriPiJson *sub = tripi_json_get(req_json, is_ollama_api ? "options" : "metadata");
        if (sub && sub->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *sc = tripi_json_get(sub, "conversation_id");
            if (sc && sc->type != TRIPI_JSON_NULL) {
                const char *s = NULL;
                size_t sl = 0u;
                if (!ep_json_str_no_nul(sc, &s, &sl) || !ep_id_valid(s, TRIPI_RECALL_CONV_MAX_LEN)) {
                    ep_set_err(err_buf, err_cap, "invalid nested conversation_id");
                    return -EINVAL;
                }
                if (json_cid && strcmp(json_cid, s) != 0) {
                    ep_set_err(err_buf, err_cap, "conflicting conversation_id values in request JSON");
                    return -EINVAL;
                }
                json_cid = s;
            }
            const TriPiJson *sopt = tripi_json_get(sub, "archive_opt_out");
            if (sopt && sopt->type != TRIPI_JSON_NULL) {
                if (sopt->type != TRIPI_JSON_BOOL) {
                    ep_set_err(err_buf, err_cap, "archive_opt_out must be boolean");
                    return -EINVAL;
                }
                out->archive_opt_out  = sopt->v.b;
                out->explicit_opt_out = true;
            }
        }

        const TriPiJson *jopt = tripi_json_get(req_json, "archive_opt_out");
        if (jopt && jopt->type != TRIPI_JSON_NULL) {
            if (jopt->type != TRIPI_JSON_BOOL) {
                ep_set_err(err_buf, err_cap, "archive_opt_out must be boolean");
                return -EINVAL;
            }
            out->archive_opt_out  = jopt->v.b;
            out->explicit_opt_out = true;
        }
        const TriPiJson *jea = tripi_json_get(req_json, "episodic_archive");
        if (jea && jea->type != TRIPI_JSON_NULL) {
            if (jea->type != TRIPI_JSON_BOOL) {
                ep_set_err(err_buf, err_cap, "episodic_archive must be boolean");
                return -EINVAL;
            }
            if (!jea->v.b) {
                out->archive_opt_out  = true;
                out->explicit_opt_out = true;
            }
        }
    }

    if (hdr_cid && json_cid && strcmp(hdr_cid, json_cid) != 0) {
        ep_set_err(err_buf, err_cap, "conversation_id header conflicts with JSON body");
        return -EINVAL;
    }
    const char *eff = json_cid ? json_cid : hdr_cid;
    if (eff) {
        snprintf(out->conversation_id, sizeof(out->conversation_id), "%s", eff);
        out->has_conversation_id = true;
    }
    return 0;
}

/* ============================================================================
 * Immutable Pre-Augmentation Capture & Provenance-Only Stripping
 * ============================================================================ */

static bool ep_mem_eq_ci(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static const char *ep_find_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0u || nlen > hlen) return NULL;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (ep_mem_eq_ci(hay + i, ndl, nlen)) return hay + i;
    }
    return NULL;
}

static bool ep_match_open_tag_ci(const char *s, size_t rem, const char *tag_name, size_t *out_open_end) {
    size_t tlen = strlen(tag_name);
    if (rem < tlen + 2u || s[0] != '<') return false;
    if (!ep_mem_eq_ci(s + 1, tag_name, tlen)) return false;
    char next = s[1u + tlen];
    if (next == '>') {
        *out_open_end = 2u + tlen;
        return true;
    }
    if (next == ' ' || next == '\t' || next == '\n' || next == '\r') {
        for (size_t i = 2u + tlen; i < rem; i++) {
            if (s[i] == '>') {
                *out_open_end = i + 1u;
                return true;
            }
            if (s[i] == '<') return false;
        }
    }
    return false;
}

static bool ep_find_close_tag_ci(const char *s, size_t rem, const char *close_tag, size_t *out_after) {
    size_t clen = strlen(close_tag);
    const char *p = ep_find_ci(s, rem, close_tag, clen);
    if (!p) return false;
    *out_after = (size_t)(p - s) + clen;
    return true;
}

static bool ep_has_unclosed_tool_tag(const char *s, size_t len) {
    static const struct {
        const char *open_tok;
        const char *close_tok;
    } kToolTags[] = {
        { "<tool_call>",   "</tool_call>"   },
        { "<|tool_call>",  "<|/tool_call>"  },
        { "<function_call>", "</function_call>" },
    };
    for (size_t t = 0; t < sizeof(kToolTags) / sizeof(kToolTags[0]); t++) {
        size_t olen = strlen(kToolTags[t].open_tok);
        size_t clen = strlen(kToolTags[t].close_tok);
        int depth = 0;
        size_t i = 0u;
        while (i < len) {
            if (i + olen <= len && ep_mem_eq_ci(s + i, kToolTags[t].open_tok, olen)) {
                depth++;
                i += olen;
            } else if (i + clen <= len && ep_mem_eq_ci(s + i, kToolTags[t].close_tok, clen)) {
                if (depth > 0) depth--;
                i += clen;
            } else {
                i++;
            }
        }
        if (depth > 0) return true;
    }
    return false;
}

/* Strip ONLY known provenance-tagged recall blocks and hidden reasoning blocks.
 * Never mutates `src`. Allocates clean NUL-terminated copy in *out_buf. */
static int ep_sanitize_span_text(
    const char *src,
    size_t src_len,
    char **out_buf,
    size_t *out_len,
    bool *out_stripped_recall,
    bool *out_stripped_reasoning
) {
    *out_buf                = NULL;
    *out_len                = 0u;
    *out_stripped_recall    = false;
    *out_stripped_reasoning = false;

    const char *cur = src;
    size_t rem      = src_len;

    /* Pass 1: Strip leading TriPi recall-pack / separated-context headers by exact provenance. */
    for (;;) {
        while (rem > 0u && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n')) {
            cur++;
            rem--;
        }
        static const char kPackHdr[] = "Relevant retrieved context from local memory:\n";
        static const char kPackSep[] = "\nUser query:\n";
        static const char kSepHdr[]  = "[Retrieved context]\n";
        static const char kSepSep[]  = "\n\n[User question]\n";

        if (rem >= sizeof(kPackHdr) - 1u && memcmp(cur, kPackHdr, sizeof(kPackHdr) - 1u) == 0) {
            *out_stripped_recall = true;
            const char *sep = ep_find_ci(cur, rem, kPackSep, sizeof(kPackSep) - 1u);
            if (!sep) {
                /* Entire span was pure injected recall block with no user query. */
                cur += rem;
                rem = 0u;
                break;
            }
            size_t adv = (size_t)(sep - cur) + (sizeof(kPackSep) - 1u);
            cur += adv;
            rem -= adv;
            continue;
        }
        if (rem >= sizeof(kSepHdr) - 1u && memcmp(cur, kSepHdr, sizeof(kSepHdr) - 1u) == 0) {
            *out_stripped_recall = true;
            const char *sep = ep_find_ci(cur, rem, kSepSep, sizeof(kSepSep) - 1u);
            if (!sep) {
                cur += rem;
                rem = 0u;
                break;
            }
            size_t adv = (size_t)(sep - cur) + (sizeof(kSepSep) - 1u);
            cur += adv;
            rem -= adv;
            continue;
        }
        break;
    }

    char *dst = (char *)malloc(rem + 1u);
    if (!dst) return -ENOMEM;
    size_t dlen = 0u;

    /* Pass 2: Strip inline provenance-tagged recall blocks & hidden reasoning blocks. */
    size_t i = 0u;
    while (i < rem) {
        size_t open_end = 0u;
        size_t after_close = 0u;

        /* Provenance-tagged recall XML block: <tripi_recall ...>...</tripi_recall> */
        if (ep_match_open_tag_ci(cur + i, rem - i, "tripi_recall", &open_end)) {
            *out_stripped_recall = true;
            size_t body_start = i + open_end;
            if (ep_find_close_tag_ci(cur + body_start, rem - body_start, "</tripi_recall>", &after_close)) {
                i = body_start + after_close;
            } else {
                i = rem; /* unclosed provenance recall block: strip to end */
            }
            continue;
        }

        /* Provenance-tagged recall comment block: <!-- tripi:recall:start -->...<!-- tripi:recall:end --> */
        static const char kCmtOpen[]  = TRIPI_EPISODIC_RECALL_CMT_OPEN;
        static const char kCmtClose[] = TRIPI_EPISODIC_RECALL_CMT_CLOSE;
        if (rem - i >= sizeof(kCmtOpen) - 1u &&
            ep_mem_eq_ci(cur + i, kCmtOpen, sizeof(kCmtOpen) - 1u)) {
            *out_stripped_recall = true;
            size_t body_start = i + (sizeof(kCmtOpen) - 1u);
            if (ep_find_close_tag_ci(cur + body_start, rem - body_start, kCmtClose, &after_close)) {
                i = body_start + after_close;
            } else {
                i = rem;
            }
            continue;
        }

        /* Hidden reasoning XML blocks: <think>, <thought>, <reasoning> */
        static const struct {
            const char *name;
            const char *close_tok;
        } kReasonXml[] = {
            { "think",     "</think>"     },
            { "thought",   "</thought>"   },
            { "reasoning", "</reasoning>" },
        };
        bool matched_reason = false;
        for (size_t r = 0; r < sizeof(kReasonXml) / sizeof(kReasonXml[0]); r++) {
            if (ep_match_open_tag_ci(cur + i, rem - i, kReasonXml[r].name, &open_end)) {
                *out_stripped_reasoning = true;
                size_t body_start = i + open_end;
                if (ep_find_close_tag_ci(cur + body_start, rem - body_start, kReasonXml[r].close_tok, &after_close)) {
                    i = body_start + after_close;
                } else {
                    i = rem; /* unclosed hidden reasoning: strip to end */
                }
                matched_reason = true;
                break;
            }
        }
        if (matched_reason) continue;

        /* Special model thought delimiters: <|thought|>...<|/thought|>, <|channel>thought...<channel|> */
        static const char kG4Open1[]  = "<|thought|>";
        static const char kG4Close1[] = "<|/thought|>";
        if (rem - i >= sizeof(kG4Open1) - 1u &&
            ep_mem_eq_ci(cur + i, kG4Open1, sizeof(kG4Open1) - 1u)) {
            *out_stripped_reasoning = true;
            size_t body_start = i + (sizeof(kG4Open1) - 1u);
            if (ep_find_close_tag_ci(cur + body_start, rem - body_start, kG4Close1, &after_close)) {
                i = body_start + after_close;
            } else {
                i = rem;
            }
            continue;
        }
        static const char kG4Open2[]  = "<|channel>thought";
        static const char kG4Close2[] = "<channel|>";
        if (rem - i >= sizeof(kG4Open2) - 1u &&
            ep_mem_eq_ci(cur + i, kG4Open2, sizeof(kG4Open2) - 1u)) {
            *out_stripped_reasoning = true;
            size_t body_start = i + (sizeof(kG4Open2) - 1u);
            if (ep_find_close_tag_ci(cur + body_start, rem - body_start, kG4Close2, &after_close)) {
                i = body_start + after_close;
            } else {
                i = rem;
            }
            continue;
        }

        dst[dlen++] = cur[i++];
    }

    /* Trim leading/trailing whitespace cleanly. */
    size_t s0 = 0u;
    while (s0 < dlen && (dst[s0] == ' ' || dst[s0] == '\t' || dst[s0] == '\r' || dst[s0] == '\n')) s0++;
    size_t s1 = dlen;
    while (s1 > s0 && (dst[s1 - 1u] == ' ' || dst[s1 - 1u] == '\t' || dst[s1 - 1u] == '\r' || dst[s1 - 1u] == '\n')) s1--;

    size_t clean_len = s1 - s0;
    if (s0 > 0u && clean_len > 0u) {
        memmove(dst, dst + s0, clean_len);
    }
    dst[clean_len] = '\0';
    *out_buf = dst;
    *out_len = clean_len;
    return 0;
}

int tripi_episodic_capture_turn(
    const TriPiRecallScope *scope,
    const TriPiEpisodicTurnInput *in,
    TriPiEpisodicSpan *out,
    TriPiEpisodicRejectReason *out_reason
) {
    if (out_reason) *out_reason = TRIPI_EP_REJECT_NONE;
    if (!out) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_INPUT;
        return -EINVAL;
    }
    memset(out, 0, sizeof(*out));

    if (!scope || !tripi_recall_scope_validate(scope) || !tripi_recall_scope_is_private(scope)) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_SCOPE;
        return -EPERM;
    }
    if (!in) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_INPUT;
        return -EINVAL;
    }
    if (in->archive_opt_out) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_OPT_OUT;
        return -ECANCELED;
    }
    /* Strict refusal rules: NEVER archive drafts, incomplete tools, failed/cancelled turns,
     * repeated injected evidence, hidden reasoning, or static system prompts. */
    if (in->status == TRIPI_EP_TURN_DRAFT_REJECTED || in->is_speculative_draft) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_DRAFT_REJECTED;
        return -EACCES;
    }
    if (in->status == TRIPI_EP_TURN_INCOMPLETE_TOOL || in->has_incomplete_tool_call) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INCOMPLETE_TOOL;
        return -EACCES;
    }
    if (in->status == TRIPI_EP_TURN_FAILED) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_TURN_FAILED;
        return -EACCES;
    }
    if (in->status == TRIPI_EP_TURN_CANCELLED) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_TURN_CANCELLED;
        return -EACCES;
    }
    if (in->status != TRIPI_EP_TURN_COMMITTED) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_INPUT;
        return -EINVAL;
    }
    if (in->is_injected_evidence) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INJECTED_EVIDENCE;
        return -EACCES;
    }
    if (in->is_hidden_reasoning) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_HIDDEN_REASONING;
        return -EACCES;
    }
    if (in->role != TRIPI_EP_ROLE_USER &&
        in->role != TRIPI_EP_ROLE_ASSISTANT &&
        in->role != TRIPI_EP_ROLE_TOOL) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_ROLE_EXCLUDED;
        return -EACCES;
    }
    if (!in->text || in->text_len == 0u) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_EMPTY_AFTER_STRIP;
        return -EINVAL;
    }
    /* Reject embedded NUL bytes strictly. */
    if (memchr(in->text, '\0', in->text_len) != NULL) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_INPUT;
        return -EINVAL;
    }
    if (in->turn_or_tool_id && in->turn_or_tool_id[0] &&
        !ep_turn_id_valid(in->turn_or_tool_id, TRIPI_EPISODIC_TURN_ID_MAX_LEN)) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_INPUT;
        return -EINVAL;
    }
    if (in->tool_name && in->tool_name[0] &&
        !ep_turn_id_valid(in->tool_name, TRIPI_EPISODIC_TOOL_NAME_MAX_LEN)) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_INPUT;
        return -EINVAL;
    }
    if ((int)in->obs_type < (int)TRIPI_TOOL_OBS_AUTO ||
        (int)in->obs_type > (int)TRIPI_TOOL_OBS_EXEC ||
        (int)in->invalidation_class < (int)TRIPI_TOOL_INVAL_AUTO ||
        (int)in->invalidation_class > (int)TRIPI_TOOL_INVAL_PERSISTENT_WORKSPACE) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_INPUT;
        return -EINVAL;
    }

    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, skey) != 0) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_SCOPE;
        return -EINVAL;
    }

    char *clean_text = NULL;
    size_t clean_len = 0u;
    bool stripped_recall = false;
    bool stripped_reason = false;
    int src_rc = ep_sanitize_span_text(in->text, in->text_len, &clean_text, &clean_len,
                                       &stripped_recall, &stripped_reason);
    if (src_rc != 0) {
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INVALID_INPUT;
        return src_rc;
    }
    if (clean_len == 0u) {
        free(clean_text);
        if (out_reason) {
            if (stripped_reason && !stripped_recall)      *out_reason = TRIPI_EP_REJECT_HIDDEN_REASONING;
            else if (stripped_recall)                     *out_reason = TRIPI_EP_REJECT_INJECTED_EVIDENCE;
            else                                          *out_reason = TRIPI_EP_REJECT_EMPTY_AFTER_STRIP;
        }
        return -EACCES;
    }
    if (in->role == TRIPI_EP_ROLE_ASSISTANT && ep_has_unclosed_tool_tag(clean_text, clean_len)) {
        free(clean_text);
        if (out_reason) *out_reason = TRIPI_EP_REJECT_INCOMPLETE_TOOL;
        return -EACCES;
    }

    /* Compute content SHA-256 over canonical role + tool_name + sanitized text. */
    TriPiSha256 sha;
    uint8_t dig[TRIPI_SHA256_BYTES];
    char content_hex[TRIPI_SHA256_HEX];
    char rtag = ep_role_tag(in->role);
    const char *tname = (in->role == TRIPI_EP_ROLE_TOOL && in->tool_name) ? in->tool_name : "";

    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, "tripi:ep:content:v1", 20u); /* includes NUL */
    tripi_sha256_update(&sha, &rtag, 1u);
    tripi_sha256_update(&sha, "", 1u);
    tripi_sha256_update(&sha, tname, strlen(tname) + 1u);
    tripi_sha256_update(&sha, clean_text, clean_len);
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, content_hex);

    /* Canonical stable turn/tool identity (shift-invariant when caller omits ID). */
    char canon_id[TRIPI_EPISODIC_TURN_ID_MAX_LEN + 1u];
    if (in->turn_or_tool_id && in->turn_or_tool_id[0]) {
        snprintf(canon_id, sizeof(canon_id), "%s", in->turn_or_tool_id);
    } else {
        snprintf(canon_id, sizeof(canon_id), "auto_%c_%.24s", rtag, content_hex);
    }

    /* Compute identity digest over (scope_key, role, canon_id, content_sha256). */
    char ident_hex[TRIPI_SHA256_HEX];
    tripi_sha256_init(&sha);
    tripi_sha256_update(&sha, "tripi:ep:id:v1", 15u);
    tripi_sha256_update(&sha, skey, strlen(skey) + 1u);
    tripi_sha256_update(&sha, &rtag, 1u);
    tripi_sha256_update(&sha, "", 1u);
    tripi_sha256_update(&sha, canon_id, strlen(canon_id) + 1u);
    tripi_sha256_update(&sha, content_hex, strlen(content_hex));
    tripi_sha256_final(&sha, dig);
    tripi_sha256_hex(dig, ident_hex);

    /* Build R2-compatible turn_key ([a-z0-9_], starts with 't', len 37 <= 64) & ep_doc_id. */
    out->scope = *scope;
    out->scope.allow_repo = false;
    memcpy(out->scope_key, skey, sizeof(out->scope_key));
    out->role = in->role;
    snprintf(out->turn_or_tool_id, sizeof(out->turn_or_tool_id), "%s", canon_id);
    snprintf(out->tool_name, sizeof(out->tool_name), "%s", tname);
    snprintf(out->turn_key, sizeof(out->turn_key), "t_%c_%.16s_%.16s", rtag, ident_hex, content_hex);
    snprintf(out->ep_doc_id, sizeof(out->ep_doc_id), "ep::%.16s::%s", skey, out->turn_key);
    memcpy(out->content_sha256, content_hex, sizeof(out->content_sha256));
    out->committed_seq      = in->committed_seq;
    out->text               = clean_text;
    out->text_len           = clean_len;
    out->text_chars         = tripi_utf8_byte_to_char(clean_text, clean_len, clean_len);
    out->stripped_recall    = stripped_recall;
    out->stripped_reasoning = stripped_reason;
    if (in->role == TRIPI_EP_ROLE_TOOL) {
        TriPiToolObsType resolved_obs =
            (in->obs_type != TRIPI_TOOL_OBS_AUTO) ? in->obs_type : tripi_tool_obs_type_infer(tname);
        out->obs_type           = resolved_obs;
        out->obs_type_tag       = tripi_tool_obs_type_tag(resolved_obs);
        out->invalidation_class = (in->invalidation_class != TRIPI_TOOL_INVAL_AUTO)
                                ? in->invalidation_class
                                : tripi_tool_inval_class_default(resolved_obs);
    } else {
        out->obs_type           = in->obs_type;
        out->obs_type_tag       = (in->obs_type != TRIPI_TOOL_OBS_AUTO)
                                ? tripi_tool_obs_type_tag(in->obs_type) : '\0';
        out->invalidation_class = (in->invalidation_class != TRIPI_TOOL_INVAL_AUTO)
                                ? in->invalidation_class
                                : TRIPI_TOOL_INVAL_EPHEMERAL_SNAPSHOT;
    }
    return 0;
}

void tripi_episodic_span_free(TriPiEpisodicSpan *span) {
    if (!span) return;
    free(span->text);
    memset(span, 0, sizeof(*span));
}

/* ============================================================================
 * Internal Archive State, Queue, Journal, Cache & Persisted Metadata Layout
 * ============================================================================ */

typedef struct {
    uint64_t          fifo_order;
    uint64_t          committed_seq;
    uint64_t          epoch;
    TriPiEpisodicRole role;
    char              turn_or_tool_id[TRIPI_EPISODIC_TURN_ID_MAX_LEN + 1u];
    char              turn_key[TRIPI_EPISODIC_TURN_KEY_MAX_LEN + 1u];
    char              ep_doc_id[128];
    char              content_sha256[TRIPI_SHA256_HEX];
    size_t            byte_len;
    size_t            char_len;
} EpDocMeta;

typedef struct {
    uint64_t          committed_seq;
    uint64_t          epoch;
    TriPiEpisodicRole role;
    char              turn_or_tool_id[TRIPI_EPISODIC_TURN_ID_MAX_LEN + 1u];
    char              tool_name[TRIPI_EPISODIC_TOOL_NAME_MAX_LEN + 1u];
    char              turn_key[TRIPI_EPISODIC_TURN_KEY_MAX_LEN + 1u];
    char              ep_doc_id[128];
    char              content_sha256[TRIPI_SHA256_HEX];
    char             *text;
    size_t            text_len;
    size_t            text_chars;
    bool              enqueued;
} EpJournalEntry;

typedef struct EpJob {
    struct EpJob     *prev;
    struct EpJob     *next;
    TriPiRecallScope  scope;
    char              scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    uint64_t          epoch;
    uint64_t          committed_seq;
    TriPiEpisodicRole role;
    char              turn_or_tool_id[TRIPI_EPISODIC_TURN_ID_MAX_LEN + 1u];
    char              tool_name[TRIPI_EPISODIC_TOOL_NAME_MAX_LEN + 1u];
    char              turn_key[TRIPI_EPISODIC_TURN_KEY_MAX_LEN + 1u];
    char              ep_doc_id[128];
    char              content_sha256[TRIPI_SHA256_HEX];
    char             *text;
    size_t            text_len;
    size_t            text_chars;
    double            enqueued_mono_ms;
} EpJob;

typedef struct {
    TriPiRecallScope scope;
    char             scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    uint64_t         deletion_epoch;
    uint64_t         next_committed_seq;
    uint64_t         cache_gen;
    bool             logical_deleted;
    bool             physical_compacted;
    bool             deleting;
    uint32_t         inflight_writes;
    char             inflight_ep_doc_id[128];
    uint64_t         tombstoned_docs;
    size_t           tombstoned_bytes;

    EpDocMeta       *docs;
    size_t           n_docs;
    size_t           cap_docs;
    size_t           live_bytes;

    EpJournalEntry  *journal;
    size_t           n_journal;
    size_t           cap_journal;
    size_t           journal_bytes;
} EpSession;

typedef struct {
    bool            valid;
    char            scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    char            tenant_id[TRIPI_RECALL_TENANT_MAX_LEN + 1u];
    uint64_t        deletion_epoch;
    uint64_t        cache_gen;
    uint64_t        repo_mutation_gen;
    char            query_sha256[TRIPI_SHA256_HEX];
    int             top_k;
    bool            allow_fm;
    bool            allow_repo;
    bool            tracks_repo;
    uint64_t        lru_tick;
    TriPiRecallHit *hits;
    int             n_hits;
} EpSearchCacheSlot;

typedef struct {
    TriPiRecallScope scope;
    char             ep_doc_id[128];
} EpPendingDeleteDoc;

struct TriPiEpisodicArchive {
    TriPiEpisodicConfig     cfg;
    TriPiEpisodicBackendOps ops;

    /* Lock order (strict DAG): persist_mu -> mu. Backend callbacks are NEVER called under mu or persist_mu. */
    pthread_mutex_t persist_mu;
    bool            persist_mu_init;

    pthread_mutex_t mu;
    bool            mu_init;
    pthread_cond_t  worker_cv;
    bool            worker_cv_init;
    pthread_cond_t  delete_cv;
    bool            delete_cv_init;
    pthread_cond_t  drain_cv;
    bool            drain_cv_init;

    pthread_t worker_tid;
    bool      worker_started;
    bool      worker_joined;
    bool      shutting_down;

    EpJob    *q_head;
    EpJob    *q_tail;
    size_t    q_count;
    size_t    q_bytes;
    uint32_t  total_inflight;
    uint32_t  evict_inflight;
    uint32_t  writes_since_sync;
    bool      meta_dirty;

    EpSession **sessions;
    size_t      n_sessions;
    size_t      cap_sessions;
    uint64_t    global_fifo_seq;
    size_t      global_live_docs;
    size_t      global_live_bytes;

    EpSearchCacheSlot search_cache[EP_SEARCH_CACHE_SLOTS];
    uint64_t          search_cache_clock;

    TriPiEpisodicStats stats;
};

/* ============================================================================
 * Persisted Binary Metadata Format (Atomic FNV-64 Checksummed)
 * ============================================================================ */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_sessions;
    uint32_t n_docs;
    uint64_t global_fifo_seq;
    uint64_t payload_fnv64;
    uint64_t reserved[4];
} EpMetaHdrDisk;

typedef struct {
    uint32_t scope_mode;
    uint8_t  logical_deleted;
    uint8_t  physical_compacted;
    uint8_t  pad0[2];
    uint64_t deletion_epoch;
    uint64_t next_committed_seq;
    uint64_t tombstoned_docs;
    uint64_t tombstoned_bytes;
    char     tenant_id[64];
    char     conv_id[128];
    char     scope_key[33];
    uint8_t  pad1[7];
} EpSessDisk;

typedef struct {
    uint32_t sess_idx;
    uint32_t role;
    uint64_t fifo_order;
    uint64_t committed_seq;
    uint64_t epoch;
    uint64_t byte_len;
    uint64_t char_len;
    char     turn_or_tool_id[96];
    char     turn_key[65];
    char     ep_doc_id[128];
    char     content_sha256[65];
    uint8_t  pad[2];
} EpDocDisk;

_Static_assert(sizeof(EpMetaHdrDisk) == 64u, "EpMetaHdrDisk must be 64 bytes");
_Static_assert(sizeof(EpSessDisk) == 272u, "EpSessDisk must be 272 bytes");
_Static_assert(sizeof(EpDocDisk) == 408u, "EpDocDisk must be 408 bytes");

/* ============================================================================
 * Backend Dispatch Helpers (Never Called Under arch->mu!)
 * ============================================================================ */

static int ep_backend_ingest(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    const char *turn_key,
    const char *ep_doc_id,
    const char *text,
    size_t text_len
) {
    if (arch->ops.ingest_episodic) {
        return arch->ops.ingest_episodic(
            arch->ops.ctx, scope, turn_key, ep_doc_id, text, text_len,
            arch->ops.tokenizer, arch->cfg.chunk_chars, arch->cfg.overlap_chars);
    }
    if (arch->ops.recall_store) {
        return tripi_recall_plan_ingest_episodic(
            arch->ops.recall_store, scope, turn_key, text, text_len,
            arch->ops.tokenizer, arch->cfg.chunk_chars, arch->cfg.overlap_chars);
    }
    return 1; /* pure metadata-only mode when no store attached */
}

static int ep_backend_delete_doc(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    const char *ep_doc_id
) {
    if (arch->ops.delete_doc) {
        return arch->ops.delete_doc(arch->ops.ctx, scope, ep_doc_id);
    }
    if (arch->ops.recall_store) {
        return tripi_recall_plan_delete_doc_scoped(arch->ops.recall_store, scope, ep_doc_id);
    }
    return 0;
}

static int ep_backend_delete_scope(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope
) {
    if (arch->ops.delete_scope) {
        return arch->ops.delete_scope(arch->ops.ctx, scope);
    }
    if (arch->ops.recall_store) {
        return tripi_recall_plan_delete_scope(arch->ops.recall_store, scope);
    }
    return 0;
}

static int ep_backend_compact_scope(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    bool session_is_empty,
    bool *out_physical_reclaimed,
    size_t *out_reclaimed_bytes
) {
    *out_physical_reclaimed = false;
    *out_reclaimed_bytes    = 0u;
    if (arch->ops.compact_scope) {
        return arch->ops.compact_scope(
            arch->ops.ctx, scope, session_is_empty, out_physical_reclaimed, out_reclaimed_bytes);
    }
    if (session_is_empty) {
        int rc = ep_backend_delete_scope(arch, scope);
        if (rc < 0) return rc;
        *out_physical_reclaimed = true;
        return 0;
    }
    /* When live docs still coexist with tombstones in an append-only partition and no custom
     * compactor is installed, sync metadata and report physical_reclaimed = false honestly. */
    if (arch->ops.sync_store) {
        (void)arch->ops.sync_store(arch->ops.ctx);
    } else if (arch->ops.recall_store) {
        (void)tripi_recall_plan_sync_all(arch->ops.recall_store);
    }
    *out_physical_reclaimed = false;
    return 0;
}

static int ep_backend_sync(TriPiEpisodicArchive *arch) {
    if (arch->ops.sync_store) {
        return arch->ops.sync_store(arch->ops.ctx);
    }
    if (arch->ops.recall_store) {
        return tripi_recall_plan_sync_all(arch->ops.recall_store);
    }
    return 0;
}

static int ep_backend_clear_tool_refs(TriPiEpisodicArchive *arch, const TriPiRecallScope *scope) {
    if (arch->ops.clear_tool_refs) {
        return arch->ops.clear_tool_refs(arch->ops.ctx, scope);
    }
    if (arch->ops.tool_archive) {
        return tripi_tool_archive_delete_scope(arch->ops.tool_archive, scope);
    }
    return 0;
}

static void ep_backend_invalidate_cache(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    uint64_t new_epoch
) {
    if (arch->ops.invalidate_search_cache) {
        arch->ops.invalidate_search_cache(arch->ops.ctx, scope, new_epoch);
    }
}

/* ============================================================================
 * Session, Journal, Queue & Search Cache Helpers (All Called Under arch->mu)
 * ============================================================================ */

static void ep_job_free(EpJob *j) {
    if (!j) return;
    free(j->text);
    free(j);
}

static void ep_journal_clear_locked(EpSession *s) {
    if (!s) return;
    for (size_t i = 0; i < s->n_journal; i++) {
        free(s->journal[i].text);
    }
    free(s->journal);
    s->journal       = NULL;
    s->n_journal     = 0u;
    s->cap_journal   = 0u;
    s->journal_bytes = 0u;
}

static void ep_session_free(EpSession *s) {
    if (!s) return;
    ep_journal_clear_locked(s);
    free(s->docs);
    free(s);
}

static void ep_search_cache_slot_clear(EpSearchCacheSlot *sl) {
    if (!sl) return;
    if (sl->valid) {
        tripi_recall_hits_free(sl->hits, sl->n_hits);
    }
    memset(sl, 0, sizeof(*sl));
}

static size_t ep_search_cache_invalidate_scope_locked(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    const char *scope_key
) {
    size_t cleared = 0u;
    for (size_t i = 0; i < EP_SEARCH_CACHE_SLOTS; i++) {
        EpSearchCacheSlot *sl = &arch->search_cache[i];
        if (!sl->valid) continue;
        bool match = false;
        if (scope && scope->mode == TRIPI_RECALL_SCOPE_TENANT) {
            match = (strcmp(sl->tenant_id, scope->tenant_id) == 0);
        } else if (scope_key && scope_key[0]) {
            match = (strcmp(sl->scope_key, scope_key) == 0);
        }
        if (match) {
            ep_search_cache_slot_clear(sl);
            cleared++;
        }
    }
    if (cleared > 0u) {
        arch->stats.search_cache_invalidations += cleared;
    }
    return cleared;
}

static EpSession *ep_sess_find_by_key_locked(TriPiEpisodicArchive *arch, const char *skey) {
    for (size_t i = 0; i < arch->n_sessions; i++) {
        if (arch->sessions[i] && strcmp(arch->sessions[i]->scope_key, skey) == 0) {
            return arch->sessions[i];
        }
    }
    return NULL;
}

static EpSession *ep_sess_get_or_create_locked(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    const char *skey,
    bool create_if_missing
) {
    EpSession *s = ep_sess_find_by_key_locked(arch, skey);
    if (s || !create_if_missing) return s;

    if (arch->n_sessions >= arch->cfg.max_sessions) {
        return NULL;
    }
    if (arch->n_sessions >= arch->cap_sessions) {
        size_t nc = arch->cap_sessions ? (arch->cap_sessions * 2u) : 16u;
        if (nc > arch->cfg.max_sessions) nc = arch->cfg.max_sessions;
        EpSession **ns = (EpSession **)realloc(arch->sessions, nc * sizeof(EpSession *));
        if (!ns) return NULL;
        arch->sessions     = ns;
        arch->cap_sessions = nc;
    }

    s = (EpSession *)calloc(1u, sizeof(EpSession));
    if (!s) return NULL;
    s->scope              = *scope;
    s->scope.allow_repo   = false;
    memcpy(s->scope_key, skey, sizeof(s->scope_key));
    s->deletion_epoch     = 1u;
    s->next_committed_seq = 0u;
    s->cache_gen          = 1u;
    s->physical_compacted = true;

    arch->sessions[arch->n_sessions++] = s;
    arch->stats.active_sessions = arch->n_sessions;
    return s;
}

static bool ep_sess_matches_scope(const EpSession *s, const TriPiRecallScope *target, const char *target_key) {
    if (!s || !target) return false;
    if (target->mode == TRIPI_RECALL_SCOPE_CONVERSATION) {
        return (s->scope.mode == TRIPI_RECALL_SCOPE_CONVERSATION &&
                strcmp(s->scope_key, target_key) == 0 &&
                strcmp(s->scope.tenant_id, target->tenant_id) == 0 &&
                strcmp(s->scope.conv_id, target->conv_id) == 0);
    }
    if (target->mode == TRIPI_RECALL_SCOPE_TENANT) {
        return (strcmp(s->scope.tenant_id, target->tenant_id) == 0);
    }
    return false;
}

static bool ep_is_duplicate_in_session_locked(
    const TriPiEpisodicArchive *arch,
    const EpSession *s,
    const char *turn_or_tool_id,
    const char *content_sha256
) {
    /* Check already-indexed live docs for this session/epoch */
    for (size_t i = 0; i < s->n_docs; i++) {
        const EpDocMeta *d = &s->docs[i];
        if (d->epoch == s->deletion_epoch &&
            strcmp(d->turn_or_tool_id, turn_or_tool_id) == 0 &&
            strcmp(d->content_sha256, content_sha256) == 0) {
            return true;
        }
    }
    /* Check bounded recent journal for this session/epoch */
    for (size_t i = 0; i < s->n_journal; i++) {
        const EpJournalEntry *je = &s->journal[i];
        if (je->epoch == s->deletion_epoch &&
            strcmp(je->turn_or_tool_id, turn_or_tool_id) == 0 &&
            strcmp(je->content_sha256, content_sha256) == 0) {
            return true;
        }
    }
    /* Check currently queued jobs for this session/epoch */
    for (const EpJob *j = arch->q_head; j != NULL; j = j->next) {
        if (j->epoch == s->deletion_epoch &&
            strcmp(j->scope_key, s->scope_key) == 0 &&
            strcmp(j->turn_or_tool_id, turn_or_tool_id) == 0 &&
            strcmp(j->content_sha256, content_sha256) == 0) {
            return true;
        }
    }
    return false;
}

static int ep_journal_append_locked(
    TriPiEpisodicArchive *arch,
    EpSession *s,
    const TriPiEpisodicSpan *span,
    uint64_t seq,
    bool already_enqueued
) {
    if (arch->cfg.journal_max_turns == 0u || arch->cfg.journal_max_bytes == 0u) {
        return 0;
    }
    if (span->text_len > arch->cfg.journal_max_bytes) {
        return 0; /* too large for bounded journal; caller may still enqueue directly */
    }

    /* Evict oldest journal entries to preserve bounded memory */
    while (s->n_journal > 0u &&
           (s->n_journal >= arch->cfg.journal_max_turns ||
            s->journal_bytes + span->text_len > arch->cfg.journal_max_bytes)) {
        free(s->journal[0].text);
        if (s->journal_bytes >= s->journal[0].text_len) s->journal_bytes -= s->journal[0].text_len;
        else s->journal_bytes = 0u;
        if (s->n_journal > 1u) {
            memmove(&s->journal[0], &s->journal[1], (s->n_journal - 1u) * sizeof(EpJournalEntry));
        }
        s->n_journal--;
    }

    if (s->n_journal >= s->cap_journal) {
        size_t nc = s->cap_journal ? (s->cap_journal * 2u) : 8u;
        if (nc > arch->cfg.journal_max_turns) nc = arch->cfg.journal_max_turns;
        EpJournalEntry *nj = (EpJournalEntry *)realloc(s->journal, nc * sizeof(EpJournalEntry));
        if (!nj) return -ENOMEM;
        s->journal     = nj;
        s->cap_journal = nc;
    }

    char *cp = (char *)malloc(span->text_len + 1u);
    if (!cp) return -ENOMEM;
    memcpy(cp, span->text, span->text_len);
    cp[span->text_len] = '\0';

    EpJournalEntry *je = &s->journal[s->n_journal++];
    memset(je, 0, sizeof(*je));
    je->committed_seq = seq;
    je->epoch         = s->deletion_epoch;
    je->role          = span->role;
    snprintf(je->turn_or_tool_id, sizeof(je->turn_or_tool_id), "%s", span->turn_or_tool_id);
    snprintf(je->tool_name, sizeof(je->tool_name), "%s", span->tool_name);
    snprintf(je->turn_key, sizeof(je->turn_key), "%s", span->turn_key);
    snprintf(je->ep_doc_id, sizeof(je->ep_doc_id), "%s", span->ep_doc_id);
    memcpy(je->content_sha256, span->content_sha256, sizeof(je->content_sha256));
    je->text       = cp;
    je->text_len   = span->text_len;
    je->text_chars = span->text_chars;
    je->enqueued   = already_enqueued;

    s->journal_bytes += span->text_len;
    arch->stats.journal_recorded++;
    return 0;
}

static void ep_queue_unlink_locked(TriPiEpisodicArchive *arch, EpJob *j) {
    if (j->prev) j->prev->next = j->next;
    else         arch->q_head  = j->next;
    if (j->next) j->next->prev = j->prev;
    else         arch->q_tail  = j->prev;
    j->prev = NULL;
    j->next = NULL;
    if (arch->q_count > 0u) arch->q_count--;
    if (arch->q_bytes >= j->text_len) arch->q_bytes -= j->text_len;
    else arch->q_bytes = 0u;
    arch->stats.queue_depth_jobs  = arch->q_count;
    arch->stats.queue_depth_bytes = arch->q_bytes;
}

/* Push an owned job onto the bounded queue (drop-oldest on overflow with exact loss counters).
 * Dropped jobs are intentionally lost under backpressure and stay marked enqueued in the
 * session journal so they never re-enter and churn newer jobs out of the queue.
 * Takes ownership of `job` on ALL paths (frees on oversize drop). Returns 0 if queued, -EMSGSIZE if oversize. */
static int ep_queue_push_locked(TriPiEpisodicArchive *arch, EpJob *job) {
    size_t max_single = arch->cfg.max_job_bytes;
    if (max_single > arch->cfg.queue_max_bytes) max_single = arch->cfg.queue_max_bytes;
    if (job->text_len > max_single ||
        job->text_len > arch->cfg.session_max_bytes ||
        job->text_len > arch->cfg.global_max_bytes) {
        arch->stats.queue_dropped_oversize++;
        arch->stats.queue_dropped_jobs++;
        arch->stats.queue_dropped_bytes += job->text_len;
        if (job->text_len > arch->cfg.session_max_bytes ||
            job->text_len > arch->cfg.global_max_bytes) {
            arch->stats.cap_rejected_oversize++;
        }
        ep_job_free(job);
        return -EMSGSIZE;
    }

    /* Drop-oldest eviction on job-count or byte-budget overflow. */
    while (arch->q_head != NULL &&
           (arch->q_count >= arch->cfg.queue_max_jobs ||
            arch->q_bytes + job->text_len > arch->cfg.queue_max_bytes)) {
        EpJob *old = arch->q_head;
        ep_queue_unlink_locked(arch, old);
        arch->stats.queue_dropped_jobs++;
        arch->stats.queue_dropped_bytes += old->text_len;
        ep_job_free(old);
    }

    job->prev = arch->q_tail;
    job->next = NULL;
    if (arch->q_tail) arch->q_tail->next = job;
    else              arch->q_head       = job;
    arch->q_tail = job;
    arch->q_count++;
    arch->q_bytes += job->text_len;

    arch->stats.jobs_enqueued++;
    arch->stats.queue_depth_jobs  = arch->q_count;
    arch->stats.queue_depth_bytes = arch->q_bytes;
    if (arch->q_count > arch->stats.queue_high_water_jobs)  arch->stats.queue_high_water_jobs  = arch->q_count;
    if (arch->q_bytes > arch->stats.queue_high_water_bytes) arch->stats.queue_high_water_bytes = arch->q_bytes;
    return 0;
}

static EpJob *ep_job_alloc(
    const TriPiRecallScope *scope,
    const char *scope_key,
    uint64_t epoch,
    uint64_t committed_seq,
    TriPiEpisodicRole role,
    const char *turn_or_tool_id,
    const char *tool_name,
    const char *turn_key,
    const char *ep_doc_id,
    const char *content_sha256,
    const char *text,
    size_t text_len,
    size_t text_chars
) {
    EpJob *j = (EpJob *)calloc(1u, sizeof(EpJob));
    if (!j) return NULL;
    j->text = (char *)malloc(text_len + 1u);
    if (!j->text) {
        free(j);
        return NULL;
    }
    memcpy(j->text, text, text_len);
    j->text[text_len] = '\0';

    j->scope            = *scope;
    j->scope.allow_repo = false;
    snprintf(j->scope_key, sizeof(j->scope_key), "%s", scope_key);
    j->epoch            = epoch;
    j->committed_seq    = committed_seq;
    j->role             = role;
    snprintf(j->turn_or_tool_id, sizeof(j->turn_or_tool_id), "%s", turn_or_tool_id);
    snprintf(j->tool_name, sizeof(j->tool_name), "%s", tool_name ? tool_name : "");
    snprintf(j->turn_key, sizeof(j->turn_key), "%s", turn_key);
    snprintf(j->ep_doc_id, sizeof(j->ep_doc_id), "%s", ep_doc_id);
    snprintf(j->content_sha256, sizeof(j->content_sha256), "%s", content_sha256);
    j->text_len         = text_len;
    j->text_chars       = text_chars;
    j->enqueued_mono_ms = ep_mono_ms();
    return j;
}

static size_t ep_flush_session_journal_locked(TriPiEpisodicArchive *arch, EpSession *s) {
    size_t flushed = 0u;
    for (size_t i = 0; i < s->n_journal; i++) {
        EpJournalEntry *je = &s->journal[i];
        if (je->enqueued || je->epoch != s->deletion_epoch) continue;
        EpJob *j = ep_job_alloc(
            &s->scope, s->scope_key, s->deletion_epoch, je->committed_seq, je->role,
            je->turn_or_tool_id, je->tool_name, je->turn_key, je->ep_doc_id, je->content_sha256,
            je->text, je->text_len, je->text_chars);
        if (!j) continue;
        if (ep_queue_push_locked(arch, j) == 0) {
            je->enqueued = true;
            flushed++;
            arch->stats.journal_flushed++;
        }
    }
    return flushed;
}

/* ============================================================================
 * Persisted Atomic Metadata Save & Load (Strict Lock Order: persist_mu -> mu)
 * ============================================================================ */

static int ep_persist_meta(TriPiEpisodicArchive *arch) {
    if (!arch || !arch->cfg.state_dir[0]) return 0;

    pthread_mutex_lock(&arch->persist_mu);

    if (ep_mkdir_p(arch->cfg.state_dir) != 0) {
        pthread_mutex_unlock(&arch->persist_mu);
        return -1;
    }

    /* Take a consistent in-memory snapshot under arch->mu, then perform all disk I/O unlocked. */
    pthread_mutex_lock(&arch->mu);
    size_t n_sess = arch->n_sessions;
    if (n_sess > EP_META_MAX_SESSIONS) n_sess = EP_META_MAX_SESSIONS;
    size_t n_docs = 0u;
    for (size_t i = 0; i < n_sess; i++) {
        if (arch->sessions[i]) n_docs += arch->sessions[i]->n_docs;
    }
    if (n_docs > EP_META_MAX_DOCS) n_docs = EP_META_MAX_DOCS;

    size_t sess_bytes = n_sess * sizeof(EpSessDisk);
    size_t doc_bytes  = n_docs * sizeof(EpDocDisk);
    size_t pay_bytes  = sess_bytes + doc_bytes;

    uint8_t *payload = pay_bytes ? (uint8_t *)calloc(1u, pay_bytes) : NULL;
    if (pay_bytes > 0u && !payload) {
        pthread_mutex_unlock(&arch->mu);
        pthread_mutex_unlock(&arch->persist_mu);
        return -ENOMEM;
    }

    size_t off = 0u;
    size_t doc_written = 0u;
    for (size_t i = 0; i < n_sess; i++) {
        const EpSession *s = arch->sessions[i];
        EpSessDisk ds;
        memset(&ds, 0, sizeof(ds));
        if (s) {
            ds.scope_mode         = (uint32_t)s->scope.mode;
            ds.logical_deleted    = s->logical_deleted ? 1u : 0u;
            ds.physical_compacted = s->physical_compacted ? 1u : 0u;
            ds.deletion_epoch     = s->deletion_epoch;
            ds.next_committed_seq = s->next_committed_seq;
            ds.tombstoned_docs    = s->tombstoned_docs;
            ds.tombstoned_bytes   = (uint64_t)s->tombstoned_bytes;
            snprintf(ds.tenant_id, sizeof(ds.tenant_id), "%s", s->scope.tenant_id);
            snprintf(ds.conv_id,   sizeof(ds.conv_id),   "%s", s->scope.conv_id);
            snprintf(ds.scope_key, sizeof(ds.scope_key), "%s", s->scope_key);
        }
        memcpy(payload + off, &ds, sizeof(ds));
        off += sizeof(ds);
    }
    for (size_t i = 0; i < n_sess && doc_written < n_docs; i++) {
        const EpSession *s = arch->sessions[i];
        if (!s) continue;
        for (size_t j = 0; j < s->n_docs && doc_written < n_docs; j++) {
            const EpDocMeta *d = &s->docs[j];
            EpDocDisk dd;
            memset(&dd, 0, sizeof(dd));
            dd.sess_idx      = (uint32_t)i;
            dd.role          = (uint32_t)d->role;
            dd.fifo_order    = d->fifo_order;
            dd.committed_seq = d->committed_seq;
            dd.epoch         = d->epoch;
            dd.byte_len      = (uint64_t)d->byte_len;
            dd.char_len      = (uint64_t)d->char_len;
            snprintf(dd.turn_or_tool_id, sizeof(dd.turn_or_tool_id), "%s", d->turn_or_tool_id);
            snprintf(dd.turn_key,        sizeof(dd.turn_key),        "%s", d->turn_key);
            snprintf(dd.ep_doc_id,       sizeof(dd.ep_doc_id),       "%s", d->ep_doc_id);
            snprintf(dd.content_sha256,  sizeof(dd.content_sha256),  "%s", d->content_sha256);
            memcpy(payload + off, &dd, sizeof(dd));
            off += sizeof(dd);
            doc_written++;
        }
    }

    EpMetaHdrDisk hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic           = EP_META_MAGIC;
    hdr.version         = EP_META_VERSION;
    hdr.n_sessions      = (uint32_t)n_sess;
    hdr.n_docs          = (uint32_t)doc_written;
    hdr.global_fifo_seq = arch->global_fifo_seq;
    hdr.payload_fnv64   = pay_bytes ? ep_fnv1a64(payload, off) : 0ULL;
    pthread_mutex_unlock(&arch->mu);

    char path[1280], tmp[1344];
    int pn = snprintf(path, sizeof(path), "%s/%s", arch->cfg.state_dir, TRIPI_EPISODIC_META_FILENAME);
    int tn = snprintf(tmp,  sizeof(tmp),  "%s/%s.tmp.%ld.%llu",
                      arch->cfg.state_dir, TRIPI_EPISODIC_META_FILENAME,
                      (long)getpid(), (unsigned long long)hdr.global_fifo_seq);
    if (pn <= 0 || (size_t)pn >= sizeof(path) || tn <= 0 || (size_t)tn >= sizeof(tmp)) {
        free(payload);
        pthread_mutex_unlock(&arch->persist_mu);
        return -ENAMETOOLONG;
    }

    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        int e = -errno;
        free(payload);
        pthread_mutex_unlock(&arch->persist_mu);
        return e;
    }
    int rc = ep_write_all_fd(fd, &hdr, sizeof(hdr));
    if (rc == 0 && off > 0u) rc = ep_write_all_fd(fd, payload, off);
    if (rc == 0 && fsync(fd) != 0) rc = -errno;
    close(fd);
    free(payload);

    if (rc == 0) {
        if (rename(tmp, path) != 0) {
            rc = -errno;
            unlink(tmp);
        } else {
            ep_fsync_dir(arch->cfg.state_dir);
        }
    } else {
        unlink(tmp);
    }

    pthread_mutex_unlock(&arch->persist_mu);
    return rc;
}

static int ep_load_meta(TriPiEpisodicArchive *arch, char *err_buf, size_t err_cap) {
    if (!arch || !arch->cfg.state_dir[0]) return 0;

    char path[1280];
    int pn = snprintf(path, sizeof(path), "%s/%s", arch->cfg.state_dir, TRIPI_EPISODIC_META_FILENAME);
    if (pn <= 0 || (size_t)pn >= sizeof(path)) {
        ep_set_err(err_buf, err_cap, "state_dir path too long");
        return -ENAMETOOLONG;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) return 0; /* fresh store */
        ep_set_err(err_buf, err_cap, "failed to open %s: %s", path, strerror(errno));
        return -errno;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        ep_set_err(err_buf, err_cap, "metadata file is not a regular file");
        return -EINVAL;
    }
    if ((size_t)st.st_size < sizeof(EpMetaHdrDisk)) {
        close(fd);
        ep_set_err(err_buf, err_cap, "corrupt episodic metadata: truncated header");
        return -EIO;
    }

    EpMetaHdrDisk hdr;
    if (ep_read_all_fd(fd, &hdr, sizeof(hdr)) != 0) {
        close(fd);
        ep_set_err(err_buf, err_cap, "failed to read episodic metadata header");
        return -EIO;
    }
    if (hdr.magic != EP_META_MAGIC || hdr.version != EP_META_VERSION ||
        hdr.n_sessions > EP_META_MAX_SESSIONS || hdr.n_docs > EP_META_MAX_DOCS) {
        close(fd);
        ep_set_err(err_buf, err_cap, "corrupt episodic metadata: invalid header/version/bounds");
        return -EINVAL;
    }

    size_t pay_bytes = (size_t)hdr.n_sessions * sizeof(EpSessDisk) +
                       (size_t)hdr.n_docs * sizeof(EpDocDisk);
    if ((size_t)st.st_size != sizeof(EpMetaHdrDisk) + pay_bytes) {
        close(fd);
        ep_set_err(err_buf, err_cap, "corrupt episodic metadata: file size mismatch");
        return -EINVAL;
    }

    uint8_t *payload = pay_bytes ? (uint8_t *)malloc(pay_bytes) : NULL;
    if (pay_bytes > 0u && !payload) {
        close(fd);
        ep_set_err(err_buf, err_cap, "OOM loading episodic metadata");
        return -ENOMEM;
    }
    if (pay_bytes > 0u && ep_read_all_fd(fd, payload, pay_bytes) != 0) {
        free(payload);
        close(fd);
        ep_set_err(err_buf, err_cap, "failed to read episodic metadata payload");
        return -EIO;
    }
    close(fd);

    uint64_t calc = pay_bytes ? ep_fnv1a64(payload, pay_bytes) : 0ULL;
    if (calc != hdr.payload_fnv64) {
        free(payload);
        ep_set_err(err_buf, err_cap, "corrupt episodic metadata: FNV-64 checksum mismatch");
        return -EINVAL;
    }

    size_t off = 0u;
    arch->global_fifo_seq = hdr.global_fifo_seq;

    for (uint32_t i = 0; i < hdr.n_sessions; i++) {
        EpSessDisk ds;
        memcpy(&ds, payload + off, sizeof(ds));
        off += sizeof(ds);
        ds.tenant_id[sizeof(ds.tenant_id) - 1u] = '\0';
        ds.conv_id[sizeof(ds.conv_id) - 1u]     = '\0';
        ds.scope_key[sizeof(ds.scope_key) - 1u] = '\0';

        TriPiRecallScope sc;
        memset(&sc, 0, sizeof(sc));
        sc.mode = (TriPiRecallScopeMode)ds.scope_mode;
        snprintf(sc.tenant_id, sizeof(sc.tenant_id), "%s", ds.tenant_id);
        snprintf(sc.conv_id,   sizeof(sc.conv_id),   "%s", ds.conv_id);
        sc.allow_repo = false;

        char derived[TRIPI_RECALL_SCOPE_KEY_LEN];
        if (!tripi_recall_scope_validate(&sc) || !tripi_recall_scope_is_private(&sc) ||
            tripi_recall_scope_derive_key(&sc, derived) != 0 ||
            strcmp(derived, ds.scope_key) != 0 || ds.deletion_epoch == 0u) {
            free(payload);
            ep_set_err(err_buf, err_cap, "tampered scope binding in persisted episodic metadata");
            return -EPERM;
        }

        EpSession *s = ep_sess_get_or_create_locked(arch, &sc, derived, true);
        if (!s) {
            free(payload);
            ep_set_err(err_buf, err_cap, "failed to restore session from metadata");
            return -ENOMEM;
        }
        s->deletion_epoch     = ds.deletion_epoch;
        s->next_committed_seq = ds.next_committed_seq;
        s->logical_deleted    = (ds.logical_deleted != 0u);
        s->physical_compacted = (ds.physical_compacted != 0u);
        s->tombstoned_docs    = ds.tombstoned_docs;
        s->tombstoned_bytes   = (size_t)ds.tombstoned_bytes;
    }

    for (uint32_t j = 0; j < hdr.n_docs; j++) {
        EpDocDisk dd;
        memcpy(&dd, payload + off, sizeof(dd));
        off += sizeof(dd);
        if (dd.sess_idx >= arch->n_sessions) {
            free(payload);
            ep_set_err(err_buf, err_cap, "corrupt episodic metadata: doc sess_idx out of range");
            return -EINVAL;
        }
        EpSession *s = arch->sessions[dd.sess_idx];
        /* Drop any doc whose epoch is stale compared to the persisted deletion_epoch! */
        if (dd.epoch < s->deletion_epoch || s->logical_deleted) {
            continue;
        }
        if (s->n_docs >= s->cap_docs) {
            size_t nc = s->cap_docs ? (s->cap_docs * 2u) : 16u;
            EpDocMeta *nd = (EpDocMeta *)realloc(s->docs, nc * sizeof(EpDocMeta));
            if (!nd) {
                free(payload);
                ep_set_err(err_buf, err_cap, "OOM restoring episodic doc metadata");
                return -ENOMEM;
            }
            s->docs     = nd;
            s->cap_docs = nc;
        }
        EpDocMeta *d = &s->docs[s->n_docs++];
        memset(d, 0, sizeof(*d));
        d->fifo_order    = dd.fifo_order;
        d->committed_seq = dd.committed_seq;
        d->epoch         = dd.epoch;
        d->role          = (TriPiEpisodicRole)dd.role;
        d->byte_len      = (size_t)dd.byte_len;
        d->char_len      = (size_t)dd.char_len;
        dd.turn_or_tool_id[sizeof(dd.turn_or_tool_id) - 1u] = '\0';
        dd.turn_key[sizeof(dd.turn_key) - 1u]               = '\0';
        dd.ep_doc_id[sizeof(dd.ep_doc_id) - 1u]             = '\0';
        dd.content_sha256[sizeof(dd.content_sha256) - 1u]   = '\0';
        snprintf(d->turn_or_tool_id, sizeof(d->turn_or_tool_id), "%s", dd.turn_or_tool_id);
        snprintf(d->turn_key,        sizeof(d->turn_key),        "%s", dd.turn_key);
        snprintf(d->ep_doc_id,       sizeof(d->ep_doc_id),       "%s", dd.ep_doc_id);
        snprintf(d->content_sha256,  sizeof(d->content_sha256),  "%s", dd.content_sha256);

        s->live_bytes += d->byte_len;
        arch->global_live_docs++;
        arch->global_live_bytes += d->byte_len;
        if (d->fifo_order > arch->global_fifo_seq) arch->global_fifo_seq = d->fifo_order;
    }

    arch->stats.active_sessions   = arch->n_sessions;
    arch->stats.global_live_docs  = arch->global_live_docs;
    arch->stats.global_live_bytes = arch->global_live_bytes;

    free(payload);
    return 0;
}

/* ============================================================================
 * Retention FIFO Eviction Helpers (Under arch->mu; Deletes Collected for Outside Lock)
 * ============================================================================ */

static int ep_append_pending_del(
    EpPendingDeleteDoc **arr,
    size_t *n,
    size_t *cap,
    const TriPiRecallScope *scope,
    const char *ep_doc_id
) {
    if (*n >= *cap) {
        size_t nc = *cap ? (*cap * 2u) : 8u;
        EpPendingDeleteDoc *na = (EpPendingDeleteDoc *)realloc(*arr, nc * sizeof(EpPendingDeleteDoc));
        if (!na) return -ENOMEM;
        *arr = na;
        *cap = nc;
    }
    EpPendingDeleteDoc *item = &(*arr)[(*n)++];
    item->scope = *scope;
    item->scope.allow_repo = false;
    snprintf(item->ep_doc_id, sizeof(item->ep_doc_id), "%s", ep_doc_id);
    return 0;
}

static void ep_evict_doc_at_locked(
    TriPiEpisodicArchive *arch,
    EpSession *s,
    size_t doc_idx,
    bool is_global_cap,
    EpPendingDeleteDoc **evicts,
    size_t *n_evicts,
    size_t *cap_evicts
) {
    EpDocMeta victim = s->docs[doc_idx];
    if (doc_idx + 1u < s->n_docs) {
        memmove(&s->docs[doc_idx], &s->docs[doc_idx + 1u],
                (s->n_docs - doc_idx - 1u) * sizeof(EpDocMeta));
    }
    s->n_docs--;
    if (s->live_bytes >= victim.byte_len) s->live_bytes -= victim.byte_len;
    else s->live_bytes = 0u;
    if (arch->global_live_docs > 0u) arch->global_live_docs--;
    if (arch->global_live_bytes >= victim.byte_len) arch->global_live_bytes -= victim.byte_len;
    else arch->global_live_bytes = 0u;

    s->tombstoned_docs++;
    s->tombstoned_bytes  += victim.byte_len;
    s->physical_compacted = false;
    s->cache_gen++;
    ep_search_cache_invalidate_scope_locked(arch, &s->scope, s->scope_key);

    if (is_global_cap) {
        arch->stats.evicted_global_cap_docs++;
        arch->stats.evicted_global_cap_bytes += victim.byte_len;
    } else {
        arch->stats.evicted_session_cap_docs++;
        arch->stats.evicted_session_cap_bytes += victim.byte_len;
    }
    arch->stats.global_live_docs  = arch->global_live_docs;
    arch->stats.global_live_bytes = arch->global_live_bytes;
    arch->meta_dirty = true;

    (void)ep_append_pending_del(evicts, n_evicts, cap_evicts, &s->scope, victim.ep_doc_id);
}

static void ep_enforce_retention_caps_locked(
    TriPiEpisodicArchive *arch,
    EpSession *s,
    EpPendingDeleteDoc **evicts,
    size_t *n_evicts,
    size_t *cap_evicts
) {
    /* 1. Per-session FIFO cap (docs & bytes). */
    while (s && s->n_docs > 0u &&
           (s->n_docs > arch->cfg.session_max_docs || s->live_bytes > arch->cfg.session_max_bytes)) {
        size_t best_idx = 0u;
        uint64_t best_fifo = s->docs[0].fifo_order;
        for (size_t i = 1u; i < s->n_docs; i++) {
            if (s->docs[i].fifo_order < best_fifo) {
                best_fifo = s->docs[i].fifo_order;
                best_idx  = i;
            }
        }
        ep_evict_doc_at_locked(arch, s, best_idx, false, evicts, n_evicts, cap_evicts);
    }

    /* 2. Global FIFO cap across all non-deleting sessions (docs & bytes). */
    while (arch->global_live_docs > arch->cfg.global_max_docs ||
           arch->global_live_bytes > arch->cfg.global_max_bytes) {
        EpSession *victim_s = NULL;
        size_t victim_idx   = 0u;
        uint64_t best_fifo  = UINT64_MAX;
        for (size_t i = 0; i < arch->n_sessions; i++) {
            EpSession *cand = arch->sessions[i];
            if (!cand || cand->deleting || cand->n_docs == 0u) continue;
            for (size_t j = 0; j < cand->n_docs; j++) {
                if (cand->docs[j].fifo_order < best_fifo) {
                    best_fifo  = cand->docs[j].fifo_order;
                    victim_s   = cand;
                    victim_idx = j;
                }
            }
        }
        if (!victim_s) break;
        ep_evict_doc_at_locked(arch, victim_s, victim_idx, true, evicts, n_evicts, cap_evicts);
    }
}

/* ============================================================================
 * Dedicated Background Worker Thread (A520 Pinned, Batch Sync 8 Writes / 2s Idle)
 * ============================================================================ */

static void *ep_worker_main(void *arg) {
    TriPiEpisodicArchive *arch = (TriPiEpisodicArchive *)arg;

    if (arch->ops.worker_pin) {
        arch->ops.worker_pin(arch->ops.ctx);
    } else {
        ep_pin_worker_a520(arch->cfg.pin_a520);
    }

    pthread_mutex_lock(&arch->mu);
    arch->stats.worker_running       = true;
    arch->stats.worker_pin_attempted = arch->cfg.pin_a520 || (arch->ops.worker_pin != NULL);

    for (;;) {
        /* Scan queue for oldest runnable job; drop stale-epoch jobs immediately. */
        EpJob *chosen = NULL;
        bool has_blocked_by_delete = false;

        EpJob *cur = arch->q_head;
        while (cur != NULL) {
            EpJob *next = cur->next;
            EpSession *s = ep_sess_find_by_key_locked(arch, cur->scope_key);
            if (!s || cur->epoch < s->deletion_epoch) {
                ep_queue_unlink_locked(arch, cur);
                arch->stats.stale_epoch_dropped++;
                ep_job_free(cur);
                cur = next;
                continue;
            }
            if (s->deleting) {
                has_blocked_by_delete = true;
                cur = next;
                continue;
            }
            chosen = cur;
            ep_queue_unlink_locked(arch, chosen);
            s->inflight_writes++;
            snprintf(s->inflight_ep_doc_id, sizeof(s->inflight_ep_doc_id), "%s", chosen->ep_doc_id);
            arch->total_inflight++;
            break;
        }

        if (chosen) {
            pthread_mutex_unlock(&arch->mu);

            /* Off-path backend indexing (NO archive lock held; inference path is never blocked). */
            int nc = ep_backend_ingest(
                arch, &chosen->scope, chosen->turn_key, chosen->ep_doc_id,
                chosen->text, chosen->text_len);
            double lag_ms = ep_mono_ms() - chosen->enqueued_mono_ms;
            if (lag_ms < 0.0) lag_ms = 0.0;

            EpPendingDeleteDoc *evicts = NULL;
            size_t n_evicts = 0u, cap_evicts = 0u;
            bool do_batch_sync = false;

            pthread_mutex_lock(&arch->mu);
            EpSession *s = ep_sess_find_by_key_locked(arch, chosen->scope_key);
            bool stale = (!s || chosen->epoch < s->deletion_epoch || s->deleting);

            if (stale) {
                /* Session was wiped while we were in-flight! Discard metadata update;
                 * delete_session waits for inflight_writes==0 and tombstones inflight_ep_doc_id. */
                arch->stats.stale_epoch_dropped++;
            } else if (nc > 0) {
                if (s->n_docs >= s->cap_docs) {
                    size_t ncap = s->cap_docs ? (s->cap_docs * 2u) : 16u;
                    EpDocMeta *nd = (EpDocMeta *)realloc(s->docs, ncap * sizeof(EpDocMeta));
                    if (nd) {
                        s->docs     = nd;
                        s->cap_docs = ncap;
                    }
                }
                if (s->n_docs < s->cap_docs) {
                    EpDocMeta *d = &s->docs[s->n_docs++];
                    memset(d, 0, sizeof(*d));
                    d->fifo_order    = ++arch->global_fifo_seq;
                    d->committed_seq = chosen->committed_seq;
                    d->epoch         = chosen->epoch;
                    d->role          = chosen->role;
                    d->byte_len      = chosen->text_len;
                    d->char_len      = chosen->text_chars;
                    snprintf(d->turn_or_tool_id, sizeof(d->turn_or_tool_id), "%s", chosen->turn_or_tool_id);
                    snprintf(d->turn_key,        sizeof(d->turn_key),        "%s", chosen->turn_key);
                    snprintf(d->ep_doc_id,       sizeof(d->ep_doc_id),       "%s", chosen->ep_doc_id);
                    memcpy(d->content_sha256, chosen->content_sha256, sizeof(d->content_sha256));

                    s->live_bytes        += chosen->text_len;
                    s->logical_deleted    = false;
                    s->physical_compacted = false;
                    s->cache_gen++;
                    arch->global_live_docs++;
                    arch->global_live_bytes += chosen->text_len;
                    ep_search_cache_invalidate_scope_locked(arch, &s->scope, s->scope_key);

                    arch->stats.jobs_indexed++;
                    arch->stats.chunks_indexed     += (uint64_t)nc;
                    arch->stats.global_live_docs    = arch->global_live_docs;
                    arch->stats.global_live_bytes   = arch->global_live_bytes;
                    arch->stats.last_ingest_lag_ms  = lag_ms;
                    arch->stats.total_ingest_lag_ms += lag_ms;
                    if (lag_ms > arch->stats.max_ingest_lag_ms) arch->stats.max_ingest_lag_ms = lag_ms;

                    arch->writes_since_sync++;
                    arch->meta_dirty = true;

                    ep_enforce_retention_caps_locked(arch, s, &evicts, &n_evicts, &cap_evicts);
                    if (arch->writes_since_sync >= arch->cfg.batch_sync_writes) {
                        arch->writes_since_sync = 0u;
                        arch->meta_dirty        = false;
                        do_batch_sync           = true;
                    }
                } else {
                    arch->stats.jobs_failed++;
                }
            } else {
                arch->stats.jobs_failed++;
            }

            if (n_evicts > 0u) {
                arch->evict_inflight++;
            }
            if (s) {
                if (s->inflight_writes > 0u) s->inflight_writes--;
                if (s->inflight_writes == 0u) {
                    s->inflight_ep_doc_id[0] = '\0';
                    pthread_cond_broadcast(&arch->delete_cv);
                }
            }
            pthread_mutex_unlock(&arch->mu);

            ep_job_free(chosen);

            /* Execute collected FIFO cap tombstones outside arch->mu. */
            for (size_t e = 0; e < n_evicts; e++) {
                (void)ep_backend_delete_doc(arch, &evicts[e].scope, evicts[e].ep_doc_id);
            }
            free(evicts);

            if (do_batch_sync) {
                (void)ep_backend_sync(arch);
                (void)ep_persist_meta(arch);
            }

            pthread_mutex_lock(&arch->mu);
            if (n_evicts > 0u && arch->evict_inflight > 0u) {
                arch->evict_inflight--;
                if (arch->evict_inflight == 0u) pthread_cond_broadcast(&arch->delete_cv);
            }
            if (do_batch_sync) {
                arch->stats.sync_count++;
                arch->stats.sync_by_write_batch++;
            }
            if (arch->total_inflight > 0u) arch->total_inflight--;
            if (arch->q_count == 0u && arch->total_inflight == 0u) {
                pthread_cond_broadcast(&arch->drain_cv);
            }
            continue;
        }

        /* No runnable job right now. */
        if (has_blocked_by_delete) {
            /* Post-delete epoch jobs are waiting for delete_session to finish wiping. */
            struct timespec dl;
            ep_mono_deadline(20u, &dl);
            (void)pthread_cond_timedwait(&arch->worker_cv, &arch->mu, &dl);
            continue;
        }

        if (arch->shutting_down) {
            break;
        }

        if (arch->q_count == 0u && arch->total_inflight == 0u) {
            pthread_cond_broadcast(&arch->drain_cv);
        }

        if (arch->meta_dirty || arch->writes_since_sync > 0u) {
            struct timespec dl;
            ep_mono_deadline(arch->cfg.batch_sync_idle_ms, &dl);
            int wrc = pthread_cond_timedwait(&arch->worker_cv, &arch->mu, &dl);
            if (wrc == ETIMEDOUT && (arch->meta_dirty || arch->writes_since_sync > 0u)) {
                arch->writes_since_sync = 0u;
                arch->meta_dirty        = false;
                arch->total_inflight++;
                pthread_mutex_unlock(&arch->mu);
                (void)ep_backend_sync(arch);
                (void)ep_persist_meta(arch);
                pthread_mutex_lock(&arch->mu);
                if (arch->total_inflight > 0u) arch->total_inflight--;
                arch->stats.sync_count++;
                arch->stats.sync_by_idle_timer++;
                if (arch->q_count == 0u && arch->total_inflight == 0u) {
                    pthread_cond_broadcast(&arch->drain_cv);
                }
            }
        } else {
            (void)pthread_cond_wait(&arch->worker_cv, &arch->mu);
        }
    }

    /* Final drain sync on graceful shutdown. */
    bool final_sync = (arch->meta_dirty || arch->writes_since_sync > 0u);
    arch->meta_dirty        = false;
    arch->writes_since_sync = 0u;
    pthread_mutex_unlock(&arch->mu);

    if (final_sync) {
        (void)ep_backend_sync(arch);
        (void)ep_persist_meta(arch);
    }

    pthread_mutex_lock(&arch->mu);
    if (final_sync) arch->stats.sync_count++;
    arch->stats.worker_running = false;
    pthread_cond_broadcast(&arch->drain_cv);
    pthread_mutex_unlock(&arch->mu);
    return NULL;
}

/* ============================================================================
 * Lifecycle: Create, Shutdown & Destroy
 * ============================================================================ */

TriPiEpisodicArchive *tripi_episodic_archive_create(
    const TriPiEpisodicConfig *cfg,
    const TriPiEpisodicBackendOps *ops_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    TriPiEpisodicConfig eff;
    if (cfg) eff = *cfg;
    else     tripi_episodic_config_default(&eff);

    if (tripi_episodic_config_validate(&eff, err_buf, err_cap) != 0) {
        return NULL;
    }

    TriPiEpisodicArchive *arch = (TriPiEpisodicArchive *)calloc(1u, sizeof(TriPiEpisodicArchive));
    if (!arch) {
        ep_set_err(err_buf, err_cap, "OOM allocating TriPiEpisodicArchive");
        return NULL;
    }
    arch->cfg = eff;
    if (ops_opt) arch->ops = *ops_opt;
    arch->stats.enabled = eff.enabled;

    if (pthread_mutex_init(&arch->persist_mu, NULL) != 0) goto fail;
    arch->persist_mu_init = true;
    if (pthread_mutex_init(&arch->mu, NULL) != 0) goto fail;
    arch->mu_init = true;
    if (ep_cond_init_monotonic(&arch->worker_cv) != 0) goto fail;
    arch->worker_cv_init = true;
    if (ep_cond_init_monotonic(&arch->delete_cv) != 0) goto fail;
    arch->delete_cv_init = true;
    if (ep_cond_init_monotonic(&arch->drain_cv) != 0) goto fail;
    arch->drain_cv_init = true;

    /* Load persisted FIFO retention metadata & deletion epochs (fail closed on corruption). */
    if (ep_load_meta(arch, err_buf, err_cap) != 0) {
        goto fail;
    }

    /* Spawn dedicated background worker ONLY when archival is enabled. */
    if (arch->cfg.enabled) {
        if (pthread_create(&arch->worker_tid, NULL, ep_worker_main, arch) != 0) {
            ep_set_err(err_buf, err_cap, "failed to spawn episodic archive worker thread");
            goto fail;
        }
        arch->worker_started = true;
    }
    return arch;

fail:
    for (size_t i = 0; i < arch->n_sessions; i++) ep_session_free(arch->sessions[i]);
    free(arch->sessions);
    if (arch->drain_cv_init)   pthread_cond_destroy(&arch->drain_cv);
    if (arch->delete_cv_init)  pthread_cond_destroy(&arch->delete_cv);
    if (arch->worker_cv_init)  pthread_cond_destroy(&arch->worker_cv);
    if (arch->mu_init)         pthread_mutex_destroy(&arch->mu);
    if (arch->persist_mu_init) pthread_mutex_destroy(&arch->persist_mu);
    free(arch);
    return NULL;
}

void tripi_episodic_archive_shutdown(TriPiEpisodicArchive *arch) {
    if (!arch) return;
    pthread_mutex_lock(&arch->mu);
    arch->shutting_down = true;
    bool need_join = (arch->worker_started && !arch->worker_joined);
    pthread_cond_broadcast(&arch->worker_cv);
    pthread_cond_broadcast(&arch->delete_cv);
    pthread_cond_broadcast(&arch->drain_cv);
    pthread_mutex_unlock(&arch->mu);

    if (need_join) {
        (void)pthread_join(arch->worker_tid, NULL);
        pthread_mutex_lock(&arch->mu);
        arch->worker_joined = true;
        pthread_mutex_unlock(&arch->mu);
    }
}

void tripi_episodic_archive_destroy(TriPiEpisodicArchive *arch) {
    if (!arch) return;
    tripi_episodic_archive_shutdown(arch);

    /* Persist any un-flushed metadata if worker was never started (e.g. disabled mode + deletes). */
    if (arch->meta_dirty && arch->cfg.state_dir[0]) {
        (void)ep_persist_meta(arch);
    }

    /* Release independent tokenizer/store/backend strictly AFTER worker join. */
    if (arch->ops.release_tokenizer && arch->ops.tokenizer) {
        arch->ops.release_tokenizer(arch->ops.tokenizer, arch->ops.ctx);
    } else if (arch->ops.own_tokenizer && arch->ops.tokenizer) {
        tripi_tok_free((TriPiTokenizer *)arch->ops.tokenizer);
    }
    if (arch->ops.own_tool_archive && arch->ops.tool_archive) {
        tripi_tool_archive_destroy(arch->ops.tool_archive);
    }
    if (arch->ops.own_recall_store && arch->ops.recall_store) {
        tripi_recall_store_close(arch->ops.recall_store);
    }
    if (arch->ops.release_ctx) {
        arch->ops.release_ctx(arch->ops.ctx);
    }

    while (arch->q_head) {
        EpJob *j = arch->q_head;
        arch->q_head = j->next;
        ep_job_free(j);
    }
    for (size_t i = 0; i < EP_SEARCH_CACHE_SLOTS; i++) {
        ep_search_cache_slot_clear(&arch->search_cache[i]);
    }
    for (size_t i = 0; i < arch->n_sessions; i++) {
        ep_session_free(arch->sessions[i]);
    }
    free(arch->sessions);

    if (arch->drain_cv_init)   pthread_cond_destroy(&arch->drain_cv);
    if (arch->delete_cv_init)  pthread_cond_destroy(&arch->delete_cv);
    if (arch->worker_cv_init)  pthread_cond_destroy(&arch->worker_cv);
    if (arch->mu_init)         pthread_mutex_destroy(&arch->mu);
    if (arch->persist_mu_init) pthread_mutex_destroy(&arch->persist_mu);
    free(arch);
}

/* ============================================================================
 * Non-Blocking Post-Commit Enqueue & History Observer
 * ============================================================================ */

int tripi_episodic_enqueue_committed(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    const TriPiEpisodicTurnInput *in,
    const TriPiEpisodicTriggerCtx *trig_opt,
    TriPiEpisodicEnqueueResult *out_res
) {
    double t0_us = ep_mono_us();
    if (out_res) memset(out_res, 0, sizeof(*out_res));

    if (!arch || !scope || !in) {
        if (out_res) {
            out_res->status        = TRIPI_EP_ENQUEUE_ERROR;
            out_res->reject_reason = TRIPI_EP_REJECT_INVALID_INPUT;
        }
        return -EINVAL;
    }

    /* Fast-path check before any capture/lock work when disabled or opted out. */
    if (!arch->cfg.enabled) {
        if (out_res) {
            out_res->status        = TRIPI_EP_ENQUEUE_DISABLED;
            out_res->reject_reason = TRIPI_EP_REJECT_DISABLED;
        }
        return 0;
    }
    if (in->archive_opt_out) {
        pthread_mutex_lock(&arch->mu);
        arch->stats.opt_out_skipped++;
        arch->stats.turns_rejected++;
        arch->stats.turns_rejected_by_reason[TRIPI_EP_REJECT_OPT_OUT]++;
        pthread_mutex_unlock(&arch->mu);
        if (out_res) {
            out_res->status        = TRIPI_EP_ENQUEUE_OPT_OUT;
            out_res->reject_reason = TRIPI_EP_REJECT_OPT_OUT;
        }
        return 0;
    }

    /* Pure pre-augmentation immutable capture & provenance filtering OUTSIDE arch->mu. */
    TriPiEpisodicSpan span;
    TriPiEpisodicRejectReason rej = TRIPI_EP_REJECT_NONE;
    int cap_rc = tripi_episodic_capture_turn(scope, in, &span, &rej);
    if (cap_rc != 0) {
        pthread_mutex_lock(&arch->mu);
        arch->stats.turns_rejected++;
        if (rej < TRIPI_EP_REJECT_COUNT) arch->stats.turns_rejected_by_reason[rej]++;
        pthread_mutex_unlock(&arch->mu);
        if (out_res) {
            out_res->status        = TRIPI_EP_ENQUEUE_REJECTED;
            out_res->reject_reason = rej;
        }
        return 0;
    }

    double pr_ratio = 0.0;
    bool trig_pressure = (trig_opt != NULL) &&
                         tripi_episodic_check_pressure(&arch->cfg,
                                                       trig_opt->logical_history_tokens,
                                                       trig_opt->effective_ctx_limit,
                                                       &pr_ratio);
    bool trig_tool = (span.role == TRIPI_EP_ROLE_TOOL &&
                      arch->cfg.tool_output_trigger_chars > 0u &&
                      span.text_chars >= arch->cfg.tool_output_trigger_chars);
    bool trig_force = (trig_opt != NULL && trig_opt->force_archive);

    pthread_mutex_lock(&arch->mu);
    if (arch->shutting_down) {
        pthread_mutex_unlock(&arch->mu);
        tripi_episodic_span_free(&span);
        if (out_res) out_res->status = TRIPI_EP_ENQUEUE_SHUTTING_DOWN;
        return -ESHUTDOWN;
    }

    EpSession *s = ep_sess_get_or_create_locked(arch, &span.scope, span.scope_key, true);
    if (!s) {
        pthread_mutex_unlock(&arch->mu);
        tripi_episodic_span_free(&span);
        if (out_res) out_res->status = TRIPI_EP_ENQUEUE_ERROR;
        return -ENOSPC;
    }

    /* Deduplicate resent multi-turn histories by (scope_key, turn_or_tool_id, content_sha256). */
    if (ep_is_duplicate_in_session_locked(arch, s, span.turn_or_tool_id, span.content_sha256)) {
        arch->stats.dedup_skipped++;
        size_t flushed = 0u;
        if (trig_pressure || trig_force) {
            flushed = ep_flush_session_journal_locked(arch, s);
            if (flushed > 0u) {
                if (trig_pressure) arch->stats.pressure_triggers++;
                pthread_cond_signal(&arch->worker_cv);
            }
        }
        uint64_t ep = s->deletion_epoch;
        double call_us = ep_mono_us() - t0_us;
        arch->stats.last_enqueue_call_us = call_us;
        if (call_us > arch->stats.max_enqueue_call_us) arch->stats.max_enqueue_call_us = call_us;
        pthread_mutex_unlock(&arch->mu);

        if (out_res) {
            out_res->status                = TRIPI_EP_ENQUEUE_DUPLICATE;
            out_res->pressure_triggered    = trig_pressure;
            out_res->tool_size_triggered   = trig_tool;
            out_res->pressure_ratio        = pr_ratio;
            out_res->deletion_epoch        = ep;
            out_res->journal_flushed_count = flushed;
            snprintf(out_res->ep_doc_id, sizeof(out_res->ep_doc_id), "%s", span.ep_doc_id);
            memcpy(out_res->content_sha256, span.content_sha256, sizeof(out_res->content_sha256));
        }
        tripi_episodic_span_free(&span);
        return 0;
    }

    arch->stats.turns_captured++;
    uint64_t seq = (span.committed_seq > s->next_committed_seq)
                 ? span.committed_seq : (s->next_committed_seq + 1u);
    s->next_committed_seq = seq;

    size_t flushed = 0u;
    TriPiEpisodicEnqueueStatus st = TRIPI_EP_ENQUEUE_JOURNALED;
    bool wake_worker = false;

    if (trig_pressure || trig_force) {
        if (trig_pressure) arch->stats.pressure_triggers++;
        flushed = ep_flush_session_journal_locked(arch, s);
        if (flushed > 0u) wake_worker = true;

        EpJob *job = ep_job_alloc(
            &span.scope, span.scope_key, s->deletion_epoch, seq, span.role,
            span.turn_or_tool_id, span.tool_name, span.turn_key, span.ep_doc_id, span.content_sha256,
            span.text, span.text_len, span.text_chars);
        if (!job) {
            pthread_mutex_unlock(&arch->mu);
            tripi_episodic_span_free(&span);
            if (out_res) out_res->status = TRIPI_EP_ENQUEUE_ERROR;
            return -ENOMEM;
        }
        if (ep_queue_push_locked(arch, job) == 0) {
            st = TRIPI_EP_ENQUEUE_QUEUED;
            wake_worker = true;
            (void)ep_journal_append_locked(arch, s, &span, seq, true);
        } else {
            st = TRIPI_EP_ENQUEUE_DROPPED_OVERSIZE;
        }
    } else if (trig_tool) {
        arch->stats.tool_size_triggers++;
        EpJob *job = ep_job_alloc(
            &span.scope, span.scope_key, s->deletion_epoch, seq, span.role,
            span.turn_or_tool_id, span.tool_name, span.turn_key, span.ep_doc_id, span.content_sha256,
            span.text, span.text_len, span.text_chars);
        if (!job) {
            pthread_mutex_unlock(&arch->mu);
            tripi_episodic_span_free(&span);
            if (out_res) out_res->status = TRIPI_EP_ENQUEUE_ERROR;
            return -ENOMEM;
        }
        if (ep_queue_push_locked(arch, job) == 0) {
            st = TRIPI_EP_ENQUEUE_QUEUED;
            wake_worker = true;
            (void)ep_journal_append_locked(arch, s, &span, seq, true);
        } else {
            st = TRIPI_EP_ENQUEUE_DROPPED_OVERSIZE;
        }
    } else {
        /* Below pressure & tool thresholds: record in bounded recent journal for later recovery. */
        (void)ep_journal_append_locked(arch, s, &span, seq, false);
        st = TRIPI_EP_ENQUEUE_JOURNALED;
    }

    uint64_t ep = s->deletion_epoch;
    if (wake_worker) pthread_cond_signal(&arch->worker_cv);
    double call_us = ep_mono_us() - t0_us;
    if (call_us < 0.0) call_us = 0.0;
    arch->stats.last_enqueue_call_us = call_us;
    if (call_us > arch->stats.max_enqueue_call_us) arch->stats.max_enqueue_call_us = call_us;
    pthread_mutex_unlock(&arch->mu);

    if (out_res) {
        out_res->status                = st;
        out_res->reject_reason         = (st == TRIPI_EP_ENQUEUE_DROPPED_OVERSIZE)
                                       ? TRIPI_EP_REJECT_OVERSIZE : TRIPI_EP_REJECT_NONE;
        out_res->pressure_triggered    = trig_pressure;
        out_res->tool_size_triggered   = trig_tool;
        out_res->pressure_ratio        = pr_ratio;
        out_res->assigned_seq          = seq;
        out_res->deletion_epoch        = ep;
        out_res->journal_flushed_count = flushed;
        snprintf(out_res->ep_doc_id, sizeof(out_res->ep_doc_id), "%s", span.ep_doc_id);
        memcpy(out_res->content_sha256, span.content_sha256, sizeof(out_res->content_sha256));
    }
    tripi_episodic_span_free(&span);
    return 0;
}

int tripi_episodic_observe_history(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    const TriPiEpisodicTurnInput *turns,
    size_t n_turns,
    const TriPiEpisodicTriggerCtx *trig_opt,
    size_t *out_enqueued,
    size_t *out_journaled,
    size_t *out_deduped,
    size_t *out_rejected
) {
    if (out_enqueued)  *out_enqueued  = 0u;
    if (out_journaled) *out_journaled = 0u;
    if (out_deduped)   *out_deduped   = 0u;
    if (out_rejected)  *out_rejected  = 0u;
    if (!arch || !scope || (n_turns > 0u && !turns)) return -EINVAL;

    for (size_t i = 0; i < n_turns; i++) {
        TriPiEpisodicEnqueueResult r;
        int rc = tripi_episodic_enqueue_committed(arch, scope, &turns[i], trig_opt, &r);
        if (rc != 0) return rc;
        switch (r.status) {
            case TRIPI_EP_ENQUEUE_QUEUED:
                if (out_enqueued) (*out_enqueued) += (1u + r.journal_flushed_count);
                break;
            case TRIPI_EP_ENQUEUE_JOURNALED:
                if (out_journaled) (*out_journaled)++;
                break;
            case TRIPI_EP_ENQUEUE_DUPLICATE:
                if (out_deduped) (*out_deduped)++;
                if (out_enqueued && r.journal_flushed_count > 0u) {
                    (*out_enqueued) += r.journal_flushed_count;
                }
                break;
            case TRIPI_EP_ENQUEUE_REJECTED:
            case TRIPI_EP_ENQUEUE_OPT_OUT:
            case TRIPI_EP_ENQUEUE_DROPPED_OVERSIZE:
                if (out_rejected) (*out_rejected)++;
                break;
            default:
                break;
        }
    }
    return 0;
}

/* ============================================================================
 * Flush, Epoch-Checked Scoped Query & Bounded Search Cache
 * ============================================================================ */

int tripi_episodic_archive_flush(TriPiEpisodicArchive *arch, uint32_t timeout_ms) {
    if (!arch) return -EINVAL;

    struct timespec dl;
    if (timeout_ms > 0u) ep_mono_deadline(timeout_ms, &dl);

    pthread_mutex_lock(&arch->mu);
    if (arch->worker_started && !arch->worker_joined) {
        while (arch->q_count > 0u || arch->total_inflight > 0u) {
            if (timeout_ms > 0u) {
                int wrc = pthread_cond_timedwait(&arch->drain_cv, &arch->mu, &dl);
                if (wrc == ETIMEDOUT) {
                    pthread_mutex_unlock(&arch->mu);
                    return -ETIMEDOUT;
                }
            } else {
                (void)pthread_cond_wait(&arch->drain_cv, &arch->mu);
            }
        }
    }
    bool need_sync = (arch->meta_dirty || arch->writes_since_sync > 0u);
    arch->meta_dirty        = false;
    arch->writes_since_sync = 0u;
    pthread_mutex_unlock(&arch->mu);

    if (need_sync) {
        (void)ep_backend_sync(arch);
        (void)ep_persist_meta(arch);
        pthread_mutex_lock(&arch->mu);
        arch->stats.sync_count++;
        pthread_mutex_unlock(&arch->mu);
    }
    return 0;
}

static TriPiRecallHit *ep_clone_hits(const TriPiRecallHit *src, int n) {
    if (!src || n <= 0) return NULL;
    TriPiRecallHit *dst = (TriPiRecallHit *)calloc((size_t)n, sizeof(TriPiRecallHit));
    if (!dst) return NULL;
    for (int i = 0; i < n; i++) {
        dst[i]           = src[i];
        dst[i].text      = NULL;
        dst[i].token_ids = NULL;
        if (src[i].text && src[i].text_len > 0u) {
            dst[i].text = (char *)malloc(src[i].text_len + 1u);
            if (!dst[i].text) {
                tripi_recall_hits_free(dst, i + 1);
                return NULL;
            }
            memcpy(dst[i].text, src[i].text, src[i].text_len);
            dst[i].text[src[i].text_len] = '\0';
        }
        if (src[i].token_ids && src[i].n_tokens > 0) {
            size_t tb = (size_t)src[i].n_tokens * sizeof(int32_t);
            dst[i].token_ids = (int32_t *)malloc(tb);
            if (!dst[i].token_ids) {
                tripi_recall_hits_free(dst, i + 1);
                return NULL;
            }
            memcpy(dst[i].token_ids, src[i].token_ids, tb);
        }
    }
    return dst;
}

int tripi_episodic_query_scoped(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    const char *query,
    size_t query_len,
    int top_k,
    bool allow_fm,
    TriPiRecallHit **out_hits,
    int *out_n_hits
) {
    if (!arch || !scope || !tripi_recall_scope_validate(scope) ||
        !query || query_len == 0u || !out_hits || !out_n_hits) {
        return -EINVAL;
    }
    *out_hits   = NULL;
    *out_n_hits = 0;
    if (top_k <= 0) top_k = 4;

    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, skey) != 0) return -EINVAL;

    char qsha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(query, query_len, qsha);

    uint64_t cur_epoch = 0u;
    uint64_t cur_gen   = 0u;
    bool is_priv          = tripi_recall_scope_is_private(scope);
    bool tracks_repo      = (!is_priv || scope->allow_repo);
    bool cacheable        = !tracks_repo || (arch->ops.recall_store && !arch->ops.query_scoped);
    uint64_t pre_repo_gen = (tracks_repo && arch->ops.recall_store && !arch->ops.query_scoped)
                          ? tripi_recall_store_mutation_gen(arch->ops.recall_store)
                          : 0u;

    pthread_mutex_lock(&arch->mu);
    EpSession *s = is_priv ? ep_sess_find_by_key_locked(arch, skey) : NULL;
    if (s) {
        cur_epoch = s->deletion_epoch;
        cur_gen   = s->cache_gen;
        /* If session was logically deleted and has no repo fallback, return 0 hits immediately. */
        if (s->logical_deleted && !scope->allow_repo) {
            pthread_mutex_unlock(&arch->mu);
            return 0;
        }
    }
    /* Probe bounded epoch-checked search cache (skipped for unversioned custom repo callbacks). */
    if (cacheable) {
        for (size_t i = 0; i < EP_SEARCH_CACHE_SLOTS; i++) {
            EpSearchCacheSlot *sl = &arch->search_cache[i];
            if (!sl->valid) continue;
            if (strcmp(sl->scope_key, skey) == 0 &&
                sl->deletion_epoch == cur_epoch &&
                sl->cache_gen == cur_gen &&
                sl->repo_mutation_gen == pre_repo_gen &&
                sl->top_k == top_k &&
                sl->allow_fm == allow_fm &&
                sl->allow_repo == scope->allow_repo &&
                strcmp(sl->query_sha256, qsha) == 0) {
                sl->lru_tick = ++arch->search_cache_clock;
                arch->stats.search_cache_hits++;
                if (sl->n_hits > 0) {
                    TriPiRecallHit *cp = ep_clone_hits(sl->hits, sl->n_hits);
                    int nh = sl->n_hits;
                    pthread_mutex_unlock(&arch->mu);
                    if (!cp) return -ENOMEM;
                    *out_hits   = cp;
                    *out_n_hits = nh;
                    return 0;
                }
                pthread_mutex_unlock(&arch->mu);
                return 0;
            }
        }
    }
    arch->stats.search_cache_misses++;
    pthread_mutex_unlock(&arch->mu);

    TriPiRecallHit *hits = NULL;
    int n_hits = 0;
    int rc = 0;
    if (arch->ops.query_scoped) {
        rc = arch->ops.query_scoped(arch->ops.ctx, scope, query, query_len,
                                    top_k, allow_fm, &hits, &n_hits);
    } else if (arch->ops.recall_store) {
        rc = tripi_recall_plan_query_scoped(arch->ops.recall_store, scope, query, query_len,
                                            top_k, allow_fm, &hits, &n_hits);
    }
    if (rc != 0) return rc;

    uint64_t post_repo_gen = (tracks_repo && arch->ops.recall_store && !arch->ops.query_scoped)
                           ? tripi_recall_store_mutation_gen(arch->ops.recall_store)
                           : 0u;

    /* Populate search cache ONLY if epoch, cache_gen & repo mutation gen did not advance concurrently. */
    pthread_mutex_lock(&arch->mu);
    EpSession *s2 = is_priv ? ep_sess_find_by_key_locked(arch, skey) : NULL;
    uint64_t post_epoch = s2 ? s2->deletion_epoch : 0u;
    uint64_t post_gen   = s2 ? s2->cache_gen : 0u;
    bool post_deleted   = (s2 && s2->logical_deleted);
    bool post_deleting  = (s2 && s2->deleting);

    if (post_epoch != cur_epoch || post_deleting || (post_deleted && !scope->allow_repo)) {
        /* Concurrent deletion occurred during query! Discard potentially stale hits! */
        pthread_mutex_unlock(&arch->mu);
        tripi_recall_hits_free(hits, n_hits);
        *out_hits   = NULL;
        *out_n_hits = 0;
        return 0;
    }

    if (cacheable && post_gen == cur_gen && post_repo_gen == pre_repo_gen) {
        size_t victim = 0u;
        uint64_t best_t = UINT64_MAX;
        for (size_t i = 0; i < EP_SEARCH_CACHE_SLOTS; i++) {
            if (!arch->search_cache[i].valid) { victim = i; break; }
            if (arch->search_cache[i].lru_tick < best_t) {
                best_t = arch->search_cache[i].lru_tick;
                victim = i;
            }
        }
        TriPiRecallHit *cached_copy = (n_hits > 0) ? ep_clone_hits(hits, n_hits) : NULL;
        if (n_hits == 0 || cached_copy != NULL) {
            ep_search_cache_slot_clear(&arch->search_cache[victim]);
            EpSearchCacheSlot *sl = &arch->search_cache[victim];
            sl->valid             = true;
            snprintf(sl->scope_key, sizeof(sl->scope_key), "%s", skey);
            snprintf(sl->tenant_id, sizeof(sl->tenant_id), "%s", scope->tenant_id);
            sl->deletion_epoch    = post_epoch;
            sl->cache_gen         = post_gen;
            sl->repo_mutation_gen = post_repo_gen;
            memcpy(sl->query_sha256, qsha, sizeof(sl->query_sha256));
            sl->top_k            = top_k;
            sl->allow_fm         = allow_fm;
            sl->allow_repo       = scope->allow_repo;
            sl->tracks_repo      = tracks_repo;
            sl->lru_tick         = ++arch->search_cache_clock;
            sl->hits             = cached_copy;
            sl->n_hits           = n_hits;
        }
    }
    pthread_mutex_unlock(&arch->mu);

    *out_hits   = hits;
    *out_n_hits = n_hits;
    return 0;
}

int tripi_episodic_query_dual_scoped(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *private_scope,
    const char *query,
    size_t query_len,
    int ep_top_k,
    int repo_top_k,
    bool allow_fm,
    TriPiRecallHit **out_ep_hits,
    int *out_n_ep_hits,
    TriPiRecallHit **out_repo_hits,
    int *out_n_repo_hits
) {
    if (out_ep_hits)     *out_ep_hits     = NULL;
    if (out_n_ep_hits)   *out_n_ep_hits   = 0;
    if (out_repo_hits)   *out_repo_hits   = NULL;
    if (out_n_repo_hits) *out_n_repo_hits = 0;

    if (!arch || !private_scope || !tripi_recall_scope_validate(private_scope) ||
        !query || query_len == 0u || !out_ep_hits || !out_n_ep_hits ||
        !out_repo_hits || !out_n_repo_hits) {
        return -EINVAL;
    }

    bool is_priv = tripi_recall_scope_is_private(private_scope);
    if (is_priv && ep_top_k > 0) {
        TriPiRecallScope ep_only = *private_scope;
        ep_only.allow_repo = false;
        int rc = tripi_episodic_query_scoped(arch, &ep_only, query, query_len,
                                             ep_top_k, allow_fm, out_ep_hits, out_n_ep_hits);
        if (rc != 0) return rc;
    }

    bool want_repo = (!is_priv || private_scope->allow_repo) && repo_top_k > 0;
    if (want_repo) {
        TriPiRecallScope repo_sc = tripi_recall_scope_repo();
        int rc = tripi_episodic_query_scoped(arch, &repo_sc, query, query_len,
                                             repo_top_k, allow_fm, out_repo_hits, out_n_repo_hits);
        if (rc != 0) {
            tripi_recall_hits_free(*out_ep_hits, *out_n_ep_hits);
            *out_ep_hits   = NULL;
            *out_n_ep_hits = 0;
            return rc;
        }
    }
    return 0;
}

/* ============================================================================
 * Logical Deletion (Zero Resurrection) & Physical Storage Compaction
 * ============================================================================ */

int tripi_episodic_delete_session(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    TriPiEpisodicDeleteResult *out_res
) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!arch || !scope || !tripi_recall_scope_validate(scope) || !tripi_recall_scope_is_private(scope)) {
        return -EPERM;
    }

    char target_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, target_key) != 0) return -EINVAL;

    EpPendingDeleteDoc *to_tombstone = NULL;
    size_t n_tomb = 0u, cap_tomb = 0u;

    TriPiEpisodicDeleteResult res;
    memset(&res, 0, sizeof(res));
    res.logical_deleted    = true;
    res.physical_reclaimed = false;

    pthread_mutex_lock(&arch->mu);

    /* Ensure target conversation has a tracked session record so its bumped deletion_epoch persists. */
    if (scope->mode == TRIPI_RECALL_SCOPE_CONVERSATION) {
        (void)ep_sess_get_or_create_locked(arch, scope, target_key, true);
    }

    /* Serialize against any concurrent delete/compact on matching session(s). */
    for (;;) {
        bool any_deleting = false;
        for (size_t i = 0; i < arch->n_sessions; i++) {
            EpSession *s = arch->sessions[i];
            if (ep_sess_matches_scope(s, scope, target_key) && s->deleting) {
                any_deleting = true;
                break;
            }
        }
        if (!any_deleting) break;
        (void)pthread_cond_wait(&arch->delete_cv, &arch->mu);
    }

    /* Phase 1 (atomic under arch->mu): bump deletion_epoch, set deleting barrier, collect all
     * live + in-flight doc IDs, clear journal & live metadata, purge queued jobs, invalidate cache. */
    uint64_t max_epoch = 0u;
    size_t initial_inflight = 0u;

    for (size_t i = 0; i < arch->n_sessions; i++) {
        EpSession *s = arch->sessions[i];
        if (!ep_sess_matches_scope(s, scope, target_key)) continue;

        s->deleting = true;
        s->deletion_epoch++;
        s->cache_gen++;
        s->logical_deleted    = true;
        s->physical_compacted = false;
        if (s->deletion_epoch > max_epoch) max_epoch = s->deletion_epoch;
        res.sessions_affected++;

        /* Collect every live indexed doc for immediate tombstoning. */
        for (size_t j = 0; j < s->n_docs; j++) {
            (void)ep_append_pending_del(&to_tombstone, &n_tomb, &cap_tomb,
                                        &s->scope, s->docs[j].ep_doc_id);
        }
        /* Capture any currently in-flight worker doc so it is ALSO tombstoned after drain! */
        if (s->inflight_writes > 0u) {
            initial_inflight += s->inflight_writes;
            if (s->inflight_ep_doc_id[0]) {
                (void)ep_append_pending_del(&to_tombstone, &n_tomb, &cap_tomb,
                                            &s->scope, s->inflight_ep_doc_id);
                s->tombstoned_docs++;
            }
        }

        res.docs_tombstoned  += s->n_docs;
        res.tombstoned_bytes += s->live_bytes;
        s->tombstoned_docs   += s->n_docs;
        s->tombstoned_bytes  += s->live_bytes;

        if (arch->global_live_docs >= s->n_docs) arch->global_live_docs -= s->n_docs;
        else arch->global_live_docs = 0u;
        if (arch->global_live_bytes >= s->live_bytes) arch->global_live_bytes -= s->live_bytes;
        else arch->global_live_bytes = 0u;

        s->n_docs     = 0u;
        s->live_bytes = 0u;

        res.journal_entries_cleared += s->n_journal;
        ep_journal_clear_locked(s);
    }

    /* Purge all queued jobs matching this scope whose epoch < bumped deletion_epoch. */
    EpJob *cur = arch->q_head;
    while (cur != NULL) {
        EpJob *next = cur->next;
        EpSession *s = ep_sess_find_by_key_locked(arch, cur->scope_key);
        if (s && ep_sess_matches_scope(s, scope, target_key) && cur->epoch < s->deletion_epoch) {
            ep_queue_unlink_locked(arch, cur);
            arch->stats.stale_epoch_dropped++;
            res.queued_jobs_cancelled++;
            ep_job_free(cur);
        }
        cur = next;
    }

    (void)ep_search_cache_invalidate_scope_locked(arch, scope, target_key);
    res.search_cache_invalidated  = true;
    res.new_deletion_epoch        = max_epoch;
    res.inflight_writes_drained   = initial_inflight;
    arch->stats.global_live_docs  = arch->global_live_docs;
    arch->stats.global_live_bytes = arch->global_live_bytes;
    arch->meta_dirty              = true;

    /* Phase 2: Wait for every in-flight worker write on matching session(s) to finish exiting. */
    for (;;) {
        uint32_t pending_if = 0u;
        for (size_t i = 0; i < arch->n_sessions; i++) {
            EpSession *s = arch->sessions[i];
            if (ep_sess_matches_scope(s, scope, target_key)) {
                pending_if += s->inflight_writes;
            }
        }
        if (pending_if == 0u) break;
        (void)pthread_cond_wait(&arch->delete_cv, &arch->mu);
    }
    pthread_mutex_unlock(&arch->mu);

    /* Phase 3 (outside arch->mu, while s->deleting holds barrier): tombstone all live + drained
     * in-flight docs in recall store, clear ToolOutputArchive refs, notify external search caches, sync. */
    for (size_t i = 0; i < n_tomb; i++) {
        (void)ep_backend_delete_doc(arch, &to_tombstone[i].scope, to_tombstone[i].ep_doc_id);
    }
    free(to_tombstone);

    int trc = ep_backend_clear_tool_refs(arch, scope);
    if (trc > 0) res.tool_refs_cleared = (size_t)trc;

    ep_backend_invalidate_cache(arch, scope, max_epoch);
    (void)ep_backend_sync(arch);

    /* Phase 4: Release deleting barrier and wake any post-delete (new-epoch) work. */
    pthread_mutex_lock(&arch->mu);
    for (size_t i = 0; i < arch->n_sessions; i++) {
        EpSession *s = arch->sessions[i];
        if (ep_sess_matches_scope(s, scope, target_key)) {
            s->deleting = false;
        }
    }
    arch->stats.delete_calls++;
    arch->stats.sync_count++;
    arch->meta_dirty        = false;
    arch->writes_since_sync = 0u;
    pthread_cond_broadcast(&arch->delete_cv);
    pthread_cond_broadcast(&arch->worker_cv);
    if (arch->q_count == 0u && arch->total_inflight == 0u) {
        pthread_cond_broadcast(&arch->drain_cv);
    }
    pthread_mutex_unlock(&arch->mu);

    (void)ep_persist_meta(arch);

    if (out_res) *out_res = res;
    return 0;
}

int tripi_episodic_compact_session(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    TriPiEpisodicCompactResult *out_res
) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!arch || !scope || !tripi_recall_scope_validate(scope) || !tripi_recall_scope_is_private(scope)) {
        return -EPERM;
    }

    char target_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, target_key) != 0) return -EINVAL;

    typedef struct {
        TriPiRecallScope scope;
        bool             is_empty;
        uint64_t         tomb_docs;
        size_t           tomb_bytes;
        size_t           live_docs;
    } CompactTarget;

    CompactTarget *targets = NULL;
    size_t n_targets = 0u;

    pthread_mutex_lock(&arch->mu);
    for (;;) {
        bool busy = (arch->evict_inflight > 0u);
        for (size_t i = 0; !busy && i < arch->n_sessions; i++) {
            EpSession *s = arch->sessions[i];
            if (ep_sess_matches_scope(s, scope, target_key) &&
                (s->deleting || s->inflight_writes > 0u)) {
                busy = true;
                break;
            }
        }
        if (!busy) break;
        (void)pthread_cond_wait(&arch->delete_cv, &arch->mu);
    }

    size_t match_cnt = 0u;
    for (size_t i = 0; i < arch->n_sessions; i++) {
        if (ep_sess_matches_scope(arch->sessions[i], scope, target_key)) match_cnt++;
    }
    if (match_cnt > 0u) {
        targets = (CompactTarget *)calloc(match_cnt, sizeof(CompactTarget));
        if (!targets) {
            pthread_mutex_unlock(&arch->mu);
            return -ENOMEM;
        }
        for (size_t i = 0; i < arch->n_sessions; i++) {
            EpSession *s = arch->sessions[i];
            if (!ep_sess_matches_scope(s, scope, target_key)) continue;
            s->deleting = true;
            targets[n_targets].scope      = s->scope;
            targets[n_targets].is_empty   = (s->n_docs == 0u);
            targets[n_targets].tomb_docs  = s->tombstoned_docs;
            targets[n_targets].tomb_bytes = s->tombstoned_bytes;
            targets[n_targets].live_docs  = s->n_docs;
            n_targets++;
        }
    }
    pthread_mutex_unlock(&arch->mu);

    TriPiEpisodicCompactResult res;
    memset(&res, 0, sizeof(res));
    bool any_phys = false;
    bool all_phys = (n_targets > 0u);

    for (size_t i = 0; i < n_targets; i++) {
        bool phys = false;
        size_t b_rec = 0u;
        int rc = ep_backend_compact_scope(arch, &targets[i].scope, targets[i].is_empty, &phys, &b_rec);
        if (rc == 0) {
            res.sessions_compacted++;
            res.live_docs_retained += targets[i].live_docs;
            if (phys) {
                any_phys = true;
                res.reclaimed_docs  += (size_t)targets[i].tomb_docs;
                res.reclaimed_bytes += (b_rec > 0u) ? b_rec : targets[i].tomb_bytes;
            } else {
                all_phys = false;
            }
        } else {
            all_phys = false;
        }
    }
    res.physical_reclaimed = (any_phys && all_phys);

    pthread_mutex_lock(&arch->mu);
    for (size_t i = 0; i < arch->n_sessions; i++) {
        EpSession *s = arch->sessions[i];
        if (!ep_sess_matches_scope(s, scope, target_key)) continue;
        if (s->n_docs == 0u && any_phys) {
            s->tombstoned_docs    = 0u;
            s->tombstoned_bytes   = 0u;
            s->physical_compacted = true;
        } else if (res.physical_reclaimed) {
            s->tombstoned_docs    = 0u;
            s->tombstoned_bytes   = 0u;
            s->physical_compacted = true;
        }
        s->deleting = false;
    }
    arch->stats.compact_calls++;
    pthread_cond_broadcast(&arch->delete_cv);
    pthread_cond_broadcast(&arch->worker_cv);
    pthread_mutex_unlock(&arch->mu);

    free(targets);
    (void)ep_persist_meta(arch);

    if (out_res) *out_res = res;
    return 0;
}

/* ============================================================================
 * Authorized DELETE /v1/memory/session JSON HTTP Helper
 * ============================================================================ */

static void ep_http_build_error(TriPiEpisodicDeleteHttpResp *resp, int status, const char *code, const char *msg) {
    resp->http_status = status;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"error\":{\"type\":");
    tripi_jb_cstr(&jb, code);
    tripi_jb_puts(&jb, ",\"message\":");
    tripi_jb_cstr(&jb, msg);
    tripi_jb_puts(&jb, "}}");
    resp->json_body = jb.buf;
    resp->json_len  = jb.len;
}

static bool ep_query_param_extract(const char *qs, const char *key, char *out, size_t out_cap) {
    if (!qs || !qs[0] || !key || !out || out_cap == 0u) return false;
    size_t klen = strlen(key);
    const char *p = qs;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t seg_len = amp ? (size_t)(amp - p) : strlen(p);
        if (seg_len > klen + 1u && memcmp(p, key, klen) == 0 && p[klen] == '=') {
            const char *v = p + klen + 1u;
            size_t vlen = seg_len - (klen + 1u);
            if (vlen >= out_cap) return false;
            memcpy(out, v, vlen);
            out[vlen] = '\0';
            return true;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return false;
}

static int ep_json_check_strict_delete_obj(const TriPiJson *obj, char *err_buf, size_t err_cap) {
    if (!obj || obj->type != TRIPI_JSON_OBJECT) {
        ep_set_err(err_buf, err_cap, "request body must be a JSON object");
        return -EINVAL;
    }
    for (size_t i = 0; i < obj->v.obj.len; i++) {
        const char *k = obj->v.obj.keys[i];
        if (!k) {
            ep_set_err(err_buf, err_cap, "null JSON key");
            return -EINVAL;
        }
        if (strcmp(k, "conversation_id") != 0 &&
            strcmp(k, "tenant_id") != 0 &&
            strcmp(k, "scope") != 0 &&
            strcmp(k, "compact") != 0) {
            ep_set_err(err_buf, err_cap, "unknown key '%s' in DELETE /v1/memory/session", k);
            return -EINVAL;
        }
        for (size_t j = i + 1u; j < obj->v.obj.len; j++) {
            if (obj->v.obj.keys[j] && strcmp(k, obj->v.obj.keys[j]) == 0) {
                ep_set_err(err_buf, err_cap, "duplicate JSON key '%s'", k);
                return -EINVAL;
            }
        }
    }
    return 0;
}

int tripi_episodic_handle_delete_session_http(
    TriPiEpisodicArchive *arch,
    const TriPiEpisodicDeleteHttpReq *req,
    TriPiEpisodicDeleteHttpResp *resp
) {
    if (!resp) return -EINVAL;
    memset(resp, 0, sizeof(*resp));
    if (!req) {
        ep_http_build_error(resp, 400, "invalid_request_error", "missing request");
        return -EINVAL;
    }
    if (!req->authenticated) {
        ep_http_build_error(resp, 401, "authentication_error", "authentication required");
        return 0;
    }
    if (!req->authorized) {
        ep_http_build_error(resp, 403, "permission_error", "insufficient scope for session memory deletion");
        return 0;
    }
    if (!req->authenticated_tenant || !ep_id_valid(req->authenticated_tenant, TRIPI_RECALL_TENANT_MAX_LEN)) {
        ep_http_build_error(resp, 403, "permission_error", "authenticated private tenant scope required");
        return 0;
    }
    if (!arch) {
        ep_http_build_error(resp, 503, "service_unavailable", "episodic archive service unavailable");
        return 0;
    }

    char conv_id[TRIPI_RECALL_CONV_MAX_LEN + 1u] = {0};
    bool has_conv = false;
    bool scope_tenant = false;
    bool compact_req = false;

    if (req->header_conv_id && req->header_conv_id[0]) {
        if (!ep_id_valid(req->header_conv_id, TRIPI_RECALL_CONV_MAX_LEN)) {
            ep_http_build_error(resp, 400, "invalid_request_error", "invalid X-Conversation-Id header");
            return 0;
        }
        snprintf(conv_id, sizeof(conv_id), "%s", req->header_conv_id);
        has_conv = true;
    }

    if (req->query_string && req->query_string[0]) {
        char qcid[TRIPI_RECALL_CONV_MAX_LEN + 1u] = {0};
        if (ep_query_param_extract(req->query_string, "conversation_id", qcid, sizeof(qcid))) {
            if (!ep_id_valid(qcid, TRIPI_RECALL_CONV_MAX_LEN)) {
                ep_http_build_error(resp, 400, "invalid_request_error", "invalid conversation_id query parameter");
                return 0;
            }
            if (has_conv && strcmp(conv_id, qcid) != 0) {
                ep_http_build_error(resp, 400, "invalid_request_error", "conflicting conversation_id in header and query");
                return 0;
            }
            snprintf(conv_id, sizeof(conv_id), "%s", qcid);
            has_conv = true;
        }
        char qscope[32] = {0};
        if (ep_query_param_extract(req->query_string, "scope", qscope, sizeof(qscope))) {
            if (strcmp(qscope, "tenant") == 0) scope_tenant = true;
            else if (strcmp(qscope, "conversation") != 0) {
                ep_http_build_error(resp, 400, "invalid_request_error", "scope must be 'conversation' or 'tenant'");
                return 0;
            }
        }
        char qcomp[16] = {0};
        if (ep_query_param_extract(req->query_string, "compact", qcomp, sizeof(qcomp))) {
            if (strcmp(qcomp, "true") == 0 || strcmp(qcomp, "1") == 0) compact_req = true;
            else if (strcmp(qcomp, "false") != 0 && strcmp(qcomp, "0") != 0) {
                ep_http_build_error(resp, 400, "invalid_request_error", "compact query parameter must be boolean");
                return 0;
            }
        }
    }

    if (req->body && req->body_len > 0u) {
        if (req->body_len > EP_HTTP_MAX_BODY_BYTES) {
            ep_http_build_error(resp, 413, "invalid_request_error", "request body too large");
            return 0;
        }
        if (memchr(req->body, '\0', req->body_len) != NULL) {
            ep_http_build_error(resp, 400, "invalid_request_error", "embedded NUL byte in request body");
            return 0;
        }
        TriPiJson *j = tripi_json_parse(req->body, req->body_len);
        if (!j) {
            ep_http_build_error(resp, 400, "invalid_request_error", "malformed JSON body");
            return 0;
        }
        char jerr[192] = {0};
        if (ep_json_check_strict_delete_obj(j, jerr, sizeof(jerr)) != 0) {
            tripi_json_free(j);
            ep_http_build_error(resp, 400, "invalid_request_error", jerr);
            return 0;
        }
        const TriPiJson *jten = tripi_json_get(j, "tenant_id");
        if (jten && jten->type != TRIPI_JSON_NULL) {
            const char *ts = NULL;
            if (!ep_json_str_no_nul(jten, &ts, NULL) ||
                strcmp(ts, req->authenticated_tenant) != 0) {
                tripi_json_free(j);
                ep_http_build_error(resp, 403, "permission_error",
                                    "tenant_id conflicts with authenticated principal");
                return 0;
            }
        }
        const TriPiJson *jscope = tripi_json_get(j, "scope");
        if (jscope && jscope->type != TRIPI_JSON_NULL) {
            const char *ss = NULL;
            if (!ep_json_str_no_nul(jscope, &ss, NULL)) {
                tripi_json_free(j);
                ep_http_build_error(resp, 400, "invalid_request_error", "scope must be a string");
                return 0;
            }
            if (strcmp(ss, "tenant") == 0) scope_tenant = true;
            else if (strcmp(ss, "conversation") == 0) scope_tenant = false;
            else {
                tripi_json_free(j);
                ep_http_build_error(resp, 400, "invalid_request_error",
                                    "scope must be 'conversation' or 'tenant'");
                return 0;
            }
        }
        const TriPiJson *jconv = tripi_json_get(j, "conversation_id");
        if (jconv && jconv->type != TRIPI_JSON_NULL) {
            const char *cs = NULL;
            if (!ep_json_str_no_nul(jconv, &cs, NULL) || !ep_id_valid(cs, TRIPI_RECALL_CONV_MAX_LEN)) {
                tripi_json_free(j);
                ep_http_build_error(resp, 400, "invalid_request_error", "invalid conversation_id in JSON body");
                return 0;
            }
            if (has_conv && strcmp(conv_id, cs) != 0) {
                tripi_json_free(j);
                ep_http_build_error(resp, 400, "invalid_request_error",
                                    "conflicting conversation_id between header/query and JSON body");
                return 0;
            }
            snprintf(conv_id, sizeof(conv_id), "%s", cs);
            has_conv = true;
        }
        const TriPiJson *jcomp = tripi_json_get(j, "compact");
        if (jcomp && jcomp->type != TRIPI_JSON_NULL) {
            if (jcomp->type != TRIPI_JSON_BOOL) {
                tripi_json_free(j);
                ep_http_build_error(resp, 400, "invalid_request_error", "compact must be a boolean");
                return 0;
            }
            compact_req = jcomp->v.b;
        }
        tripi_json_free(j);
    }

    TriPiRecallScope scope;
    if (scope_tenant) {
        if (has_conv) {
            ep_http_build_error(resp, 400, "invalid_request_error",
                                "conversation_id cannot be set when scope is 'tenant'");
            return 0;
        }
        if (tripi_recall_scope_init_tenant(&scope, req->authenticated_tenant, false) != 0) {
            ep_http_build_error(resp, 400, "invalid_request_error", "invalid tenant scope");
            return 0;
        }
    } else {
        if (!has_conv) {
            ep_http_build_error(resp, 400, "invalid_request_error",
                                "conversation_id is required for conversation session deletion");
            return 0;
        }
        if (tripi_recall_scope_init_conversation(&scope, req->authenticated_tenant, conv_id, false) != 0) {
            ep_http_build_error(resp, 400, "invalid_request_error", "invalid conversation scope");
            return 0;
        }
    }

    int drc = tripi_episodic_delete_session(arch, &scope, &resp->delete_res);
    if (drc != 0) {
        ep_http_build_error(resp, 500, "internal_error", "failed to delete episodic session");
        return drc;
    }

    resp->compact_requested = compact_req;
    if (compact_req) {
        (void)tripi_episodic_compact_session(arch, &scope, &resp->compact_res);
    }

    bool phys_compacted = (compact_req && resp->compact_res.physical_reclaimed);
    resp->http_status = 200;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    tripi_jb_puts(&jb, "{\"deleted\":true,\"scope_mode\":");
    tripi_jb_cstr(&jb, scope_tenant ? "tenant" : "conversation");
    tripi_jb_puts(&jb, ",\"tenant_id\":");
    tripi_jb_cstr(&jb, req->authenticated_tenant);
    if (!scope_tenant) {
        tripi_jb_puts(&jb, ",\"conversation_id\":");
        tripi_jb_cstr(&jb, conv_id);
    }
    tripi_jb_printf(&jb,
        ",\"deletion_epoch\":%" PRIu64
        ",\"logical_deleted\":%s"
        ",\"physical_compacted\":%s"
        ",\"sessions_affected\":%zu"
        ",\"queued_jobs_cancelled\":%zu"
        ",\"inflight_writes_drained\":%zu"
        ",\"docs_tombstoned\":%zu"
        ",\"tombstoned_bytes\":%zu"
        ",\"journal_entries_cleared\":%zu"
        ",\"tool_refs_cleared\":%zu"
        ",\"search_cache_invalidated\":%s",
        resp->delete_res.new_deletion_epoch,
        resp->delete_res.logical_deleted ? "true" : "false",
        phys_compacted ? "true" : "false",
        resp->delete_res.sessions_affected,
        resp->delete_res.queued_jobs_cancelled,
        resp->delete_res.inflight_writes_drained,
        resp->delete_res.docs_tombstoned,
        resp->delete_res.tombstoned_bytes,
        resp->delete_res.journal_entries_cleared,
        resp->delete_res.tool_refs_cleared,
        resp->delete_res.search_cache_invalidated ? "true" : "false");
    if (compact_req) {
        tripi_jb_printf(&jb,
            ",\"reclaimed_docs\":%zu,\"reclaimed_bytes\":%zu",
            resp->compact_res.reclaimed_docs, resp->compact_res.reclaimed_bytes);
    }
    tripi_jb_puts(&jb, ",\"unaffected_stores\":[");
    size_t n_unaff = 0u;
    const char *const *unaff = tripi_episodic_unaffected_stores(&n_unaff);
    for (size_t i = 0; i < n_unaff; i++) {
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_cstr(&jb, unaff[i]);
    }
    tripi_jb_puts(&jb, "]}");

    resp->json_body = jb.buf;
    resp->json_len  = jb.len;
    return 0;
}

void tripi_episodic_delete_http_resp_free(TriPiEpisodicDeleteHttpResp *resp) {
    if (!resp) return;
    free(resp->json_body);
    memset(resp, 0, sizeof(*resp));
}

int tripi_episodic_on_repo_reindex(
    TriPiEpisodicArchive *arch,
    const char *path_prefix_opt,
    uint64_t *out_repo_gen
) {
    if (out_repo_gen) *out_repo_gen = 0u;
    if (!arch) return -EINVAL;
    if (path_prefix_opt && path_prefix_opt[0]) {
        for (size_t i = 0u; path_prefix_opt[i] != '\0'; i++) {
            if (i >= TRIPI_TOOL_SOURCE_PATH_MAX_LEN) return -EINVAL;
            unsigned char c = (unsigned char)path_prefix_opt[i];
            if (c <= 0x20u || c >= 0x7Fu || c == ']') return -EINVAL;
        }
    }

    int invalidated = 0;
    /* Strict lock DAG: tool_archive acquires its own mutex, so invoke BEFORE arch->mu.
     * MongrelDB deletions inside tripi_tool_archive_invalidate_persistent_ex run outside tool_archive->mu. */
    if (arch->ops.tool_archive) {
        int rc = tripi_tool_archive_invalidate_persistent_ex(
            arch->ops.tool_archive, path_prefix_opt, arch->ops.recall_store, out_repo_gen);
        if (rc < 0) return rc;
        invalidated = rc;
    }

    pthread_mutex_lock(&arch->mu);
    size_t cleared = 0u;
    for (size_t i = 0; i < EP_SEARCH_CACHE_SLOTS; i++) {
        EpSearchCacheSlot *sl = &arch->search_cache[i];
        if (!sl->valid) continue;
        bool drop = sl->tracks_repo;
        if (!drop && arch->ops.tool_archive) {
            for (int h = 0; h < sl->n_hits; h++) {
                if (strncmp(sl->hits[h].doc_id, "tool:", 5u) == 0) {
                    drop = true;
                    break;
                }
            }
        }
        if (!drop) continue;
        ep_search_cache_slot_clear(sl);
        cleared++;
    }
    if (cleared > 0u) {
        arch->stats.search_cache_invalidations += cleared;
    }
    pthread_mutex_unlock(&arch->mu);
    return invalidated;
}

/* ============================================================================
 * Thread-Safe Session & Service Snapshots
 * ============================================================================ */

int tripi_episodic_get_session_info(
    TriPiEpisodicArchive *arch,
    const TriPiRecallScope *scope,
    TriPiEpisodicSessionInfo *out_info
) {
    if (!out_info) return -EINVAL;
    memset(out_info, 0, sizeof(*out_info));
    if (!arch || !scope || !tripi_recall_scope_validate(scope) || !tripi_recall_scope_is_private(scope)) {
        return -EINVAL;
    }
    char skey[TRIPI_RECALL_SCOPE_KEY_LEN];
    if (tripi_recall_scope_derive_key(scope, skey) != 0) return -EINVAL;

    pthread_mutex_lock(&arch->mu);
    EpSession *s = ep_sess_find_by_key_locked(arch, skey);
    if (s) {
        out_info->found              = true;
        out_info->deletion_epoch     = s->deletion_epoch;
        out_info->next_committed_seq = s->next_committed_seq;
        out_info->live_docs          = s->n_docs;
        out_info->live_bytes         = s->live_bytes;
        out_info->tombstoned_docs    = s->tombstoned_docs;
        out_info->tombstoned_bytes   = s->tombstoned_bytes;
        out_info->journal_entries    = s->n_journal;
        out_info->journal_bytes      = s->journal_bytes;
        out_info->logical_deleted    = s->logical_deleted;
        out_info->physical_compacted = s->physical_compacted;
        out_info->search_cache_epoch = s->cache_gen;
    }
    pthread_mutex_unlock(&arch->mu);
    return 0;
}

void tripi_episodic_get_stats(TriPiEpisodicArchive *arch, TriPiEpisodicStats *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!arch) return;
    pthread_mutex_lock(&arch->mu);
    *out_stats = arch->stats;
    pthread_mutex_unlock(&arch->mu);
}
