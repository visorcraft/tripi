/*
 * tripi_metrics.h - Server-Only Metrics Registry, Single-Observation Request Lifecycle
 *                   Observer, Prometheus 0.0.4 + Legacy JSON Renderers, and Opt-In
 *                   Asynchronous OTLP/HTTP JSON Trace Exporter (Task H3 / S5-ready).
 *
 * Design invariants:
 *   - Strictly server-side: NEVER exported through libtripi_engine.map.
 *   - Zero abort() or exit() calls anywhere in library code.
 *   - Single-observation lifecycle guard (TriPiMetricsGuard): each HTTP request and each
 *     inference completion is counted at most once across OpenAI / Ollama / Anthropic /
 *     Gemini adapter wrappers and connection cleanup hooks.
 *   - Strict separation between HTTP transport completion and inference outcome, between
 *     inference timing and HTTP wire timing, and between true inter-token intervals (ITL)
 *     and wire chunk intervals.
 *   - Strictly bounded cardinality: at most 32 named route templates + "_other", at most
 *     32 named model slots + "_other", and bounded series tables so catalog churn or
 *     arbitrary URLs never cause unbounded series growth.
 *   - Strict label hygiene: finite values only (NaN/Inf/negative observations rejected and
 *     counted), Prometheus 0.0.4 label escaping (\\, \", \n), NO raw URLs, NO tenants,
 *     NO dynamic request IDs, and NO secrets in Prometheus labels.
 *   - Build revision label is emitted ONLY when explicitly supplied to tripi_metrics_init().
 *   - Synchronized snapshot (tripi_metrics_snapshot) copies state under one mutex; both
 *     Prometheus and JSON formatters run completely outside all locks with snprintf exact
 *     required-byte-length semantics on buffer overflow.
 *   - Opt-in OTLP/HTTP JSON exporter uses a bounded non-blocking ring queue, dedicated
 *     background worker, strict prompt/secret redaction, bounded socket timeouts with
 *     eventfd wakeup, and drop counters so a stalled collector never blocks inference.
 */
#ifndef TRIPI_METRICS_H
#define TRIPI_METRICS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Bounds & Content-Type Constants
 * ============================================================================ */

#define TRIPI_METRICS_PROMETHEUS_CONTENT_TYPE "text/plain; version=0.0.4; charset=utf-8"

#define TRIPI_METRICS_MAX_MODEL_SLOTS     32u
#define TRIPI_METRICS_MODEL_OTHER_SLOT    32u /* overflow bucket index ("_other") */
#define TRIPI_METRICS_TOTAL_MODEL_SLOTS   33u /* 32 named + 1 "_other" */

#define TRIPI_METRICS_MAX_ROUTE_SLOTS     32u
#define TRIPI_METRICS_ROUTE_OTHER_SLOT    32u /* overflow bucket index ("_other") */
#define TRIPI_METRICS_TOTAL_ROUTE_SLOTS   33u /* 32 named + 1 "_other" */

#define TRIPI_METRICS_MAX_HTTP_SERIES     512u
#define TRIPI_METRICS_MAX_INFER_SERIES    512u

#define TRIPI_METRICS_MODEL_ID_MAX        129u /* 128 chars + NUL (matches TRIPI_CATALOG_ID_MAX_LEN) */
#define TRIPI_METRICS_ROUTE_MAX           64u
#define TRIPI_METRICS_REVISION_MAX        65u
#define TRIPI_METRICS_REQ_ID_MAX          65u

/* Histogram bucket counts (finite upper bounds; +Inf bin is stored at index N). */
#define TRIPI_METRICS_STD_BUCKETS         13u
#define TRIPI_METRICS_ITL_BUCKETS         12u

/* OTLP trace exporter defaults and hard bounds. */
#define TRIPI_OTEL_DEFAULT_QUEUE_CAP      256u
#define TRIPI_OTEL_MAX_QUEUE_CAP          4096u
#define TRIPI_OTEL_DEFAULT_BATCH_SIZE     16u
#define TRIPI_OTEL_MAX_BATCH_SIZE         64u
#define TRIPI_OTEL_DEFAULT_FLUSH_MS       500
#define TRIPI_OTEL_DEFAULT_TIMEOUT_MS     500
#define TRIPI_OTEL_DEFAULT_DRAIN_MS       1000
#define TRIPI_OTEL_MAX_EXTRA_ATTRS        8u
#define TRIPI_OTEL_ATTR_KEY_MAX           48u
#define TRIPI_OTEL_ATTR_VAL_MAX           128u

/* ============================================================================
 * Bounded Label Enums
 * ============================================================================ */

typedef enum {
    TRIPI_METRICS_API_UNKNOWN   = 0,
    TRIPI_METRICS_API_OPENAI    = 1,
    TRIPI_METRICS_API_OLLAMA    = 2,
    TRIPI_METRICS_API_ANTHROPIC = 3,
    TRIPI_METRICS_API_GEMINI    = 4,
    TRIPI_METRICS_API_ADMIN     = 5,
    TRIPI_METRICS_API_SYSTEM    = 6,
    TRIPI_METRICS_API_COUNT     = 7,
} TriPiMetricsApi;

/* HTTP transport completion outcome (strictly separate from inference outcome). */
typedef enum {
    TRIPI_METRICS_TRANSPORT_OK                = 0, /* 2xx/3xx response written cleanly */
    TRIPI_METRICS_TRANSPORT_CLIENT_ERROR      = 1, /* 4xx response written cleanly */
    TRIPI_METRICS_TRANSPORT_SERVER_ERROR      = 2, /* 5xx response written cleanly */
    TRIPI_METRICS_TRANSPORT_CLIENT_DISCONNECT = 3, /* peer closed / EPIPE / ECONNRESET */
    TRIPI_METRICS_TRANSPORT_TIMEOUT           = 4, /* idle/header/body/write deadline */
    TRIPI_METRICS_TRANSPORT_WRITE_ERROR       = 5, /* socket I/O error or header truncation */
    TRIPI_METRICS_TRANSPORT_PROTOCOL_ERROR    = 6, /* HTTP framing/syntax violation */
    TRIPI_METRICS_TRANSPORT_COUNT             = 7,
} TriPiMetricsTransportOutcome;

/* Bounded canonical HTTP status label buckets. */
typedef enum {
    TRIPI_METRICS_STATUS_NONE = 0, /* "0" (closed before headers) */
    TRIPI_METRICS_STATUS_200  = 1,
    TRIPI_METRICS_STATUS_202  = 2,
    TRIPI_METRICS_STATUS_204  = 3,
    TRIPI_METRICS_STATUS_400  = 4,
    TRIPI_METRICS_STATUS_401  = 5,
    TRIPI_METRICS_STATUS_403  = 6,
    TRIPI_METRICS_STATUS_404  = 7,
    TRIPI_METRICS_STATUS_405  = 8,
    TRIPI_METRICS_STATUS_408  = 9,
    TRIPI_METRICS_STATUS_409  = 10,
    TRIPI_METRICS_STATUS_413  = 11,
    TRIPI_METRICS_STATUS_414  = 12,
    TRIPI_METRICS_STATUS_429  = 13,
    TRIPI_METRICS_STATUS_431  = 14,
    TRIPI_METRICS_STATUS_500  = 15,
    TRIPI_METRICS_STATUS_501  = 16,
    TRIPI_METRICS_STATUS_503  = 17,
    TRIPI_METRICS_STATUS_505  = 18,
    TRIPI_METRICS_STATUS_OTHER = 19,
    TRIPI_METRICS_STATUS_COUNT = 20,
} TriPiMetricsStatusBucket;

/* Inference execution outcome (strictly separate from HTTP transport outcome). */
typedef enum {
    TRIPI_METRICS_INFER_OK        = 0, /* EOS or stop sequence */
    TRIPI_METRICS_INFER_LENGTH    = 1, /* hit max_tokens */
    TRIPI_METRICS_INFER_CANCELLED = 2, /* client disconnect or explicit cancellation */
    TRIPI_METRICS_INFER_TIMEOUT   = 3, /* queue or generation deadline expired */
    TRIPI_METRICS_INFER_REJECTED  = 4, /* rejected before execution (queue/quota/drain) */
    TRIPI_METRICS_INFER_ERROR     = 5, /* backend/engine/scheduler/OOM error */
    TRIPI_METRICS_INFER_COUNT     = 6,
} TriPiMetricsInferOutcome;

typedef enum {
    TRIPI_METRICS_SPEC_BYPASS_DISABLED   = 0,
    TRIPI_METRICS_SPEC_BYPASS_INELIGIBLE = 1,
    TRIPI_METRICS_SPEC_BYPASS_POLICY     = 2,
    TRIPI_METRICS_SPEC_BYPASS_CAPABILITY = 3,
    TRIPI_METRICS_SPEC_BYPASS_GATE       = 4,
    TRIPI_METRICS_SPEC_BYPASS_OTHER      = 5,
    TRIPI_METRICS_SPEC_BYPASS_COUNT      = 6,
} TriPiMetricsSpecBypassReason;

typedef enum {
    TRIPI_METRICS_QREJECT_FULL         = 0,
    TRIPI_METRICS_QREJECT_TENANT_LIMIT = 1,
    TRIPI_METRICS_QREJECT_DRAINING     = 2,
    TRIPI_METRICS_QREJECT_SHUTDOWN     = 3,
    TRIPI_METRICS_QREJECT_OOM          = 4,
    TRIPI_METRICS_QREJECT_OTHER        = 5,
    TRIPI_METRICS_QREJECT_COUNT        = 6,
} TriPiMetricsQueueRejectReason;

/* Aligns 1:1 with TriPiModelState in tripi_model_manager.h (S4/S5). */
typedef enum {
    TRIPI_METRICS_MODEL_STATE_EMPTY     = 0,
    TRIPI_METRICS_MODEL_STATE_LOADING   = 1,
    TRIPI_METRICS_MODEL_STATE_READY     = 2,
    TRIPI_METRICS_MODEL_STATE_DRAINING  = 3,
    TRIPI_METRICS_MODEL_STATE_RELOADING = 4,
    TRIPI_METRICS_MODEL_STATE_FAULTED   = 5,
} TriPiMetricsModelState;

/* Aligns with H4 server lifecycle states. */
typedef enum {
    TRIPI_METRICS_SERVER_STARTING = 0,
    TRIPI_METRICS_SERVER_READY    = 1,
    TRIPI_METRICS_SERVER_DRAINING = 2,
    TRIPI_METRICS_SERVER_STOPPING = 3,
} TriPiMetricsServerState;

/* ============================================================================
 * Histogram Data Structures (Raw Observations -> Cumulative Exposition)
 * ============================================================================ */

typedef struct {
    /* Non-cumulative per-bin counts: bins[0..N-1] correspond to <= bounds[i],
     * bins[N] holds observations strictly greater than bounds[N-1].
     * Cumulative Prometheus buckets are computed deterministically during formatting,
     * guaranteeing monotonic buckets and bucket[+Inf] == count. */
    uint64_t bins[TRIPI_METRICS_STD_BUCKETS + 1u];
    uint64_t count;
    double   sum;
} TriPiMetricsHistStd;

typedef struct {
    uint64_t bins[TRIPI_METRICS_ITL_BUCKETS + 1u];
    uint64_t count;
    double   sum;
} TriPiMetricsHistItl;

/* ============================================================================
 * Series, Model Slot & Snapshot Data Structures
 * ============================================================================ */

typedef struct {
    uint8_t  route_slot;        /* 0..32 (32 = "_other") */
    uint8_t  api;               /* TriPiMetricsApi */
    uint8_t  status_bucket;     /* TriPiMetricsStatusBucket */
    uint8_t  transport_outcome; /* TriPiMetricsTransportOutcome */
    uint64_t count;
} TriPiMetricsHttpSeries;

typedef struct {
    uint8_t  model_slot; /* 0..32 (32 = "_other") */
    uint8_t  api;        /* TriPiMetricsApi */
    uint8_t  outcome;    /* TriPiMetricsInferOutcome */
    uint8_t  pad;
    uint64_t count;
} TriPiMetricsInferSeries;

/* Bounded per-model metrics and S5 catalog-slot lifecycle state. */
typedef struct {
    char     id[TRIPI_METRICS_MODEL_ID_MAX];
    bool     used;
    bool     has_slot_state;

    /* Per-model token counters (monotonic) */
    uint64_t prompt_tokens_total;
    uint64_t generated_tokens_total;
    uint64_t cached_tokens_total;
    uint64_t uncached_prompt_tokens_total;

    /* Extensible S5 model-slot lifecycle gauges & counters */
    int32_t  state; /* TriPiMetricsModelState */
    uint64_t generation;
    uint64_t loads_total;
    uint64_t evictions_total;
    uint64_t faults_total;
    uint32_t active_leases;
    uint64_t ram_reserved_bytes;
    uint64_t ram_actual_bytes;
    uint64_t kv_bytes;
    int32_t  queue_depth;
    int32_t  queue_capacity;
    uint64_t queue_rejections_total;
    uint64_t queue_timeouts_total;
} TriPiMetricsModelSlot;

/* Input structure for updating S5 model-slot lifecycle gauges/counters. */
typedef struct {
    TriPiMetricsModelState state;
    uint64_t generation;
    uint64_t loads_total;
    uint64_t evictions_total;
    uint64_t faults_total;
    uint32_t active_leases;
    uint64_t ram_reserved_bytes;
    uint64_t ram_actual_bytes;
    uint64_t kv_bytes;
    int32_t  queue_depth;
    int32_t  queue_capacity;
    uint64_t queue_rejections_total;
    uint64_t queue_timeouts_total;
} TriPiMetricsModelSlotUpdate;

/* Legacy + scheduler gauge mirror synced by server before snapshot (preserves JSON /metrics). */
typedef struct {
    double   load_ms;
    double   rss_mib;
    double   hwm_mib;
    uint64_t kv_used_bytes;
    uint64_t kv_capacity_bytes;

    int      effective_batch_cap;
    int      compat_batch_cap;
    int      active_requests;
    int      queued_requests;
    int      queue_capacity;
    int      max_observed_batch;
    int      spec_k_current;
    uint64_t batched_steps;
    uint64_t batched_tokens;
    uint64_t single_to_batch_migrations;
    uint64_t mixed_prefill_decode_steps;
    uint64_t meminfo_reads;
    uint64_t meminfo_cache_hits;

    int      prefix_entries;
    int      prefix_pinned;
    uint64_t disk_ckpt_last_bytes;

    uint64_t recall_chunks;
    int      recall_embed_dim;
    bool     recall_auto;

    int      adaptive_b_enabled;
    int      adaptive_b_class;
    uint64_t adaptive_b_switches;
    double   adaptive_b_mean_b[4];
    uint32_t adaptive_b_samples[4];

    double   spec_gate_ratio_x1000;

    uint64_t server_ram_budget_bytes;
    uint64_t server_ram_reserved_bytes;
    TriPiMetricsServerState server_state;
    double   shutdown_drain_seconds;
} TriPiMetricsRuntimeGauges;

/* Consistent lock-free snapshot formatted outside all locks. */
typedef struct {
    char     version[32];
    char     build_revision[TRIPI_METRICS_REVISION_MAX];
    bool     has_build_revision;
    double   uptime_seconds;

    /* Aggregate HTTP transport request counters (also feeds additive JSON http_requests_ok/err
     * and legacy requests_total) */
    uint64_t http_requests_total;
    uint64_t http_requests_ok;
    uint64_t http_requests_err;
    int64_t  http_requests_in_flight;

    /* Aggregate inference outcome counters (feeds legacy JSON requests_ok/requests_err) */
    uint64_t infer_requests_ok;
    uint64_t infer_requests_err;

    /* Bounded route & model lookup tables */
    char                  routes[TRIPI_METRICS_TOTAL_ROUTE_SLOTS][TRIPI_METRICS_ROUTE_MAX];
    uint32_t              n_routes; /* count of active named routes in [0..32] */
    TriPiMetricsModelSlot models[TRIPI_METRICS_TOTAL_MODEL_SLOTS];
    uint32_t              n_models; /* count of active named models in [0..32] */

    /* Bounded series tables */
    TriPiMetricsHttpSeries  http_series[TRIPI_METRICS_MAX_HTTP_SERIES];
    uint32_t                n_http_series;
    uint64_t                http_series_overflow_count;

    TriPiMetricsInferSeries infer_series[TRIPI_METRICS_MAX_INFER_SERIES];
    uint32_t                n_infer_series;
    uint64_t                infer_series_overflow_count;

    /* Aggregate inference tokens & legacy TPS averages */
    uint64_t prompt_tokens_total;
    uint64_t generated_tokens_total;
    uint64_t cached_tokens_total;
    uint64_t uncached_prompt_tokens_total;
    uint64_t infer_runs_total;
    double   sum_pp_tps;
    double   sum_dec_tps;

    /* Speculation counters */
    uint64_t spec_drafted_tokens_total;
    uint64_t spec_accepted_tokens_total;
    uint64_t spec_committed_tokens_total;
    uint64_t spec_passes_total;
    uint64_t spec_bypass_total[TRIPI_METRICS_SPEC_BYPASS_COUNT];
    uint64_t spec_skipped_steps_total;
    uint64_t spec_reprobes_total;
    uint64_t spec_off_events_total;

    /* Queue, prefix, disk checkpoint & stream stall counters */
    uint64_t queue_rejections_total[TRIPI_METRICS_QREJECT_COUNT];
    uint64_t queue_timeouts_total;

    uint64_t prefix_hits_total;
    uint64_t prefix_misses_total;
    uint64_t prefix_saves_total;
    uint64_t prefix_evictions_total;
    uint64_t prefix_evict_blocked_total;
    uint64_t prefix_tok_hits_total;
    uint64_t prefix_tok_misses_total;

    uint64_t disk_ckpt_hits_total;
    uint64_t disk_ckpt_misses_total;
    uint64_t disk_ckpt_saves_total;
    uint64_t disk_ckpt_rejects_total;

    uint64_t stream_stalls_total;
    uint64_t stream_cancels_total;

    /* Recall counters */
    uint64_t recall_ingests_total;
    uint64_t recall_queries_total;
    uint64_t recall_hits_total;
    uint64_t recall_misses_total;
    uint64_t recall_compresses_total;
    uint64_t recall_auto_injects_total;
    uint64_t recall_skipped_total;
    uint64_t recall_injected_tokens_total;

    /* Raw-observation histograms */
    TriPiMetricsHistStd hist_http_duration;
    TriPiMetricsHistStd hist_infer_duration;
    TriPiMetricsHistStd hist_queue_wait;
    TriPiMetricsHistStd hist_prefill_duration;
    TriPiMetricsHistStd hist_infer_ttft;
    TriPiMetricsHistStd hist_wire_ttft;
    TriPiMetricsHistStd hist_recall_query;
    TriPiMetricsHistItl hist_infer_itl;
    TriPiMetricsHistItl hist_wire_chunk_interval;

    /* Runtime gauges (process, scheduler, KV, recall, S5 RAM/lifecycle) */
    TriPiMetricsRuntimeGauges gauges;

    /* Cardinality overflow & input hygiene counters */
    uint64_t overflow_routes_total;
    uint64_t overflow_models_total;
    uint64_t overflow_http_series_total;
    uint64_t overflow_infer_series_total;
    uint64_t invalid_observations_total;

    /* OpenTelemetry exporter counters */
    uint64_t otel_spans_enqueued_total;
    uint64_t otel_spans_exported_total;
    uint64_t otel_spans_dropped_total;
    uint64_t otel_export_errors_total;
    uint64_t otel_queue_depth;
    uint64_t otel_queue_capacity;
} TriPiMetricsSnapshot;

/* ============================================================================
 * Configuration & Opaque Types
 * ============================================================================ */

typedef struct TriPiMetrics      TriPiMetrics;
typedef struct TriPiOtelExporter TriPiOtelExporter;

typedef struct {
    /* Optional explicit build revision string. If NULL or empty, NO revision label
     * is emitted in tripi_build_info (never hardcoded or fabricated). */
    const char *build_revision;
    /* Optional monotonic start timestamp in nanoseconds (0 -> capture CLOCK_MONOTONIC now). */
    uint64_t    start_mono_ns;
    /* Optional initial server RAM budget in bytes (0 -> unknown/unset). */
    uint64_t    server_ram_budget_bytes;
} TriPiMetricsConfig;

/* Per-request raw monotonic timing state (all timestamps in CLOCK_MONOTONIC ns). */
typedef struct {
    uint64_t t_http_start_ns;
    uint64_t t_headers_done_ns;
    uint64_t t_body_done_ns;
    uint64_t t_enqueue_ns;
    uint64_t t_admit_ns;
    uint64_t t_prefill_start_ns;
    uint64_t t_first_token_ns;
    uint64_t t_last_committed_token_ns;
    uint64_t t_first_wire_chunk_ns;
    uint64_t t_last_wire_chunk_ns;
    uint64_t t_infer_complete_ns;
    uint64_t t_http_complete_ns;

    uint64_t start_unix_ns; /* CLOCK_REALTIME anchor for OTLP trace timestamps */

    uint64_t committed_tokens_seen;
    uint64_t wire_chunks_sent;
    uint64_t wire_bytes_sent;

    bool     has_headers_done;
    bool     has_body_done;
    bool     has_enqueue;
    bool     has_admit;
    bool     has_prefill_start;
    bool     has_first_token;
    bool     has_first_wire_chunk;
    bool     has_infer_complete;
    bool     has_http_complete;
} TriPiReqTiming;

/* Per-request inference completion summary passed to tripi_metrics_guard_on_infer_complete(). */
typedef struct {
    TriPiMetricsInferOutcome outcome;
    uint64_t prompt_tokens;
    uint64_t generated_tokens;
    uint64_t cached_tokens;

    /* Optional speculation summary for this request */
    uint64_t spec_drafted_tokens;
    uint64_t spec_accepted_tokens;
    uint64_t spec_committed_tokens;
    uint64_t spec_passes;
    bool     spec_bypassed;
    TriPiMetricsSpecBypassReason spec_bypass_reason;

    /* Optional prefill / decode throughput (tokens/sec) for legacy JSON averages */
    double   pp_tps;
    double   dec_tps;
    bool     count_in_tps_avg;

    /* Optional safe error summary for OTLP span (strictly redacted; never put in Prometheus) */
    const char *error_message;
} TriPiMetricsInferResult;

/* Optional redacted string attribute attached to an OTel span. */
typedef struct {
    char key[TRIPI_OTEL_ATTR_KEY_MAX];
    char value[TRIPI_OTEL_ATTR_VAL_MAX];
} TriPiOtelAttr;

/* Single-observation per-request lifecycle guard.
 * Guarantees each HTTP request and each inference execution is observed AT MOST ONCE
 * across OpenAI/Ollama/Anthropic/Gemini adapter layers and cleanup hooks. */
typedef struct {
    TriPiMetrics    *metrics;
    TriPiReqTiming   timing;
    TriPiMetricsApi  api;
    char             route[TRIPI_METRICS_ROUTE_MAX];
    char             model[TRIPI_METRICS_MODEL_ID_MAX];
    char             request_id[TRIPI_METRICS_REQ_ID_MAX];
    char             error_message[128];

    bool             active;
    bool             http_observed;
    bool             infer_observed;
    bool             trace_sampled;

    uint8_t          trace_id[16];
    uint8_t          span_id[8];

    /* Cached inference summary for OTLP span emission on HTTP finish */
    TriPiMetricsInferOutcome infer_outcome;
    uint64_t         prompt_tokens;
    uint64_t         generated_tokens;
    uint64_t         cached_tokens;
    double           queue_wait_s;
    double           prefill_s;
    double           ttft_infer_s;
    double           ttft_wire_s;
    double           infer_s;

    /* Optional extra attributes for OTLP span (strictly redacted before export) */
    TriPiOtelAttr    extra_attrs[TRIPI_OTEL_MAX_EXTRA_ATTRS];
    uint32_t         n_extra_attrs;

    /* Default status/outcome used if cleanup hook fires before explicit finish */
    int                          default_status;
    TriPiMetricsTransportOutcome default_transport_outcome;
} TriPiMetricsGuard;

/* ============================================================================
 * OpenTelemetry / OTLP JSON HTTP Trace Exporter Configuration & Span API
 * ============================================================================ */

typedef struct {
    bool        enabled;             /* default false (strictly opt-in) */
    const char *endpoint;            /* e.g. "http://127.0.0.1:4318/v1/traces" */
    const char *service_name;        /* default "tripi-server" */
    const char *service_version;     /* default TRIPI_VERSION */
    const char *build_revision;      /* optional; omitted if NULL/"" */
    const char *auth_header;         /* optional HTTP Authorization header; never logged/exported */
    uint32_t    queue_capacity;      /* default 256, clamped [1, 4096] */
    uint32_t    batch_size;          /* default 16, clamped [1, 64] */
    int         flush_interval_ms;   /* default 500, clamped [10, 30000] */
    int         connect_timeout_ms;  /* default 500, clamped [10, 10000] */
    int         write_timeout_ms;    /* default 500, clamped [10, 10000] */
    int         read_timeout_ms;     /* default 500, clamped [10, 10000] */
    int         shutdown_drain_ms;   /* default 1000, clamped [10, 10000] */
    double      sample_rate;         /* default 1.0 when enabled, clamped [0.0, 1.0] */
} TriPiOtelConfig;

typedef struct {
    uint8_t  trace_id[16];
    uint8_t  span_id[8];
    uint8_t  parent_span_id[8];
    char     name[80];
    uint64_t start_time_unix_ns;
    uint64_t end_time_unix_ns;
    int      http_status;
    TriPiMetricsApi              api;
    TriPiMetricsTransportOutcome transport_outcome;
    TriPiMetricsInferOutcome     infer_outcome;
    bool     has_inference;
    bool     status_error;
    char     route[TRIPI_METRICS_ROUTE_MAX];
    char     model[TRIPI_METRICS_MODEL_ID_MAX];
    char     request_id[TRIPI_METRICS_REQ_ID_MAX];
    char     error_message[128];
    uint64_t prompt_tokens;
    uint64_t generated_tokens;
    uint64_t cached_tokens;
    double   queue_wait_ms;
    double   prefill_ms;
    double   ttft_infer_ms;
    double   ttft_wire_ms;
    double   infer_ms;
    TriPiOtelAttr extra_attrs[TRIPI_OTEL_MAX_EXTRA_ATTRS];
    uint32_t      n_extra_attrs;
} TriPiOtelSpan;

typedef struct {
    uint64_t spans_enqueued;
    uint64_t spans_exported;
    uint64_t spans_dropped;
    uint64_t export_errors;
    uint64_t queue_depth;
    uint64_t queue_capacity;
} TriPiOtelStats;

/* ============================================================================
 * Clock, Normalization, Escaping & Enum String Helpers
 * ============================================================================ */

uint64_t tripi_metrics_now_mono_ns(void);
uint64_t tripi_metrics_now_unix_ns(void);

const char *tripi_metrics_api_str(TriPiMetricsApi api);
const char *tripi_metrics_transport_outcome_str(TriPiMetricsTransportOutcome o);
const char *tripi_metrics_status_bucket_str(TriPiMetricsStatusBucket b);
TriPiMetricsStatusBucket tripi_metrics_status_bucket_from_code(int http_status);
const char *tripi_metrics_infer_outcome_str(TriPiMetricsInferOutcome o);
const char *tripi_metrics_spec_bypass_str(TriPiMetricsSpecBypassReason r);
const char *tripi_metrics_queue_reject_str(TriPiMetricsQueueRejectReason r);
const char *tripi_metrics_model_state_str(TriPiMetricsModelState s);

/* Normalize any raw HTTP path into a bounded canonical route template (strips query
 * string/fragment, collapses dynamic IDs to {id}, maps unknown paths to "_other"). */
void tripi_metrics_normalize_route(const char *raw_path, char *out, size_t out_cap);

/* Escape a string for Prometheus 0.0.4 label values (\\, \", \n; sanitizes control chars).
 * Uses snprintf semantics: returns exact required length excluding NUL. */
size_t tripi_metrics_escape_prom_label(const char *src, char *dst, size_t dst_cap);

/* Redact sensitive keys or embedded secret/prompt values for OTLP trace attributes. */
void tripi_otel_redact_attr(const char *key, const char *val,
                            char *out_val, size_t out_cap);
void tripi_otel_redact_text(const char *src, char *dst, size_t dst_cap);

/* ============================================================================
 * Metrics Registry Lifecycle & Recording API
 * ============================================================================ */

void          tripi_metrics_config_default(TriPiMetricsConfig *cfg);
TriPiMetrics *tripi_metrics_create(const TriPiMetricsConfig *cfg);
void          tripi_metrics_destroy(TriPiMetrics *m);

/* Attach/detach an optional OTLP exporter (metrics does not take ownership of otel). */
void tripi_metrics_attach_otel(TriPiMetrics *m, TriPiOtelExporter *otel);

/* Pre-register a bounded route template or model slot (returns slot index 0..32). */
uint32_t tripi_metrics_register_route(TriPiMetrics *m, const char *route_template);
uint32_t tripi_metrics_register_model(TriPiMetrics *m, const char *model_id);

/* Direct thread-safe observation & counter update API */
void tripi_metrics_observe_http_duration(TriPiMetrics *m, double seconds);
void tripi_metrics_observe_infer_duration(TriPiMetrics *m, double seconds);
void tripi_metrics_observe_queue_wait(TriPiMetrics *m, double seconds);
void tripi_metrics_observe_prefill_duration(TriPiMetrics *m, double seconds);
void tripi_metrics_observe_infer_ttft(TriPiMetrics *m, double seconds);
void tripi_metrics_observe_wire_ttft(TriPiMetrics *m, double seconds);
void tripi_metrics_observe_infer_itl(TriPiMetrics *m, double seconds);
void tripi_metrics_observe_wire_chunk_interval(TriPiMetrics *m, double seconds);
void tripi_metrics_observe_recall_query_duration(TriPiMetrics *m, double seconds);

void tripi_metrics_inc_queue_rejection(TriPiMetrics *m, TriPiMetricsQueueRejectReason reason);
void tripi_metrics_inc_queue_timeout(TriPiMetrics *m);
void tripi_metrics_inc_stream_stall(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_stream_cancel(TriPiMetrics *m, uint64_t delta);

void tripi_metrics_inc_prefix_hit(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_prefix_miss(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_prefix_save(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_prefix_eviction(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_prefix_evict_blocked(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_prefix_tok_hit(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_prefix_tok_miss(TriPiMetrics *m, uint64_t delta);

void tripi_metrics_inc_disk_ckpt_hit(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_disk_ckpt_miss(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_disk_ckpt_save(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_disk_ckpt_reject(TriPiMetrics *m, uint64_t delta);

void tripi_metrics_inc_recall_ingest(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_recall_query(TriPiMetrics *m, bool hit, uint64_t injected_tokens);
void tripi_metrics_inc_recall_compress(TriPiMetrics *m, uint64_t delta);
void tripi_metrics_inc_recall_auto_inject(TriPiMetrics *m, uint64_t injected_tokens);
void tripi_metrics_inc_recall_skipped(TriPiMetrics *m, uint64_t delta);

void tripi_metrics_add_spec_stats(TriPiMetrics *m, uint64_t drafted, uint64_t accepted,
                                  uint64_t committed, uint64_t passes,
                                  uint64_t skipped_steps, uint64_t reprobes,
                                  uint64_t off_events);
void tripi_metrics_inc_spec_bypass(TriPiMetrics *m, TriPiMetricsSpecBypassReason reason);

/* Update runtime & scheduler gauges (and S5 per-model slot gauges). */
void tripi_metrics_set_runtime_gauges(TriPiMetrics *m, const TriPiMetricsRuntimeGauges *g);
void tripi_metrics_update_model_slot(TriPiMetrics *m, const char *model_id,
                                     const TriPiMetricsModelSlotUpdate *upd);
void tripi_metrics_inc_model_slot_load(TriPiMetrics *m, const char *model_id);
void tripi_metrics_inc_model_slot_eviction(TriPiMetrics *m, const char *model_id);
void tripi_metrics_inc_model_slot_fault(TriPiMetrics *m, const char *model_id);

/* ============================================================================
 * Single-Observation Request Lifecycle Guard API
 * ============================================================================ */

void tripi_metrics_guard_begin(TriPiMetricsGuard *g, TriPiMetrics *m,
                               const char *raw_path_or_template,
                               TriPiMetricsApi api, const char *request_id);
void tripi_metrics_guard_begin_at_ns(TriPiMetricsGuard *g, TriPiMetrics *m,
                                     const char *raw_path_or_template,
                                     TriPiMetricsApi api, const char *request_id,
                                     uint64_t now_mono_ns, uint64_t now_unix_ns);

/* Refine adapter/route/model on an already-started guard without double counting. */
void tripi_metrics_guard_set_adapter(TriPiMetricsGuard *g, TriPiMetricsApi api,
                                     const char *route_template_opt);
void tripi_metrics_guard_set_model(TriPiMetricsGuard *g, const char *model_id);
void tripi_metrics_guard_add_trace_attr(TriPiMetricsGuard *g, const char *key,
                                        const char *value);
void tripi_metrics_guard_set_default_outcome(TriPiMetricsGuard *g, int http_status,
                                             TriPiMetricsTransportOutcome outcome);

/* Lifecycle timing hooks (realtime monotonic and deterministic _at_ns variants). */
void tripi_metrics_guard_on_headers_done(TriPiMetricsGuard *g);
void tripi_metrics_guard_on_headers_done_at_ns(TriPiMetricsGuard *g, uint64_t now_ns);
void tripi_metrics_guard_on_body_done(TriPiMetricsGuard *g);
void tripi_metrics_guard_on_body_done_at_ns(TriPiMetricsGuard *g, uint64_t now_ns);
void tripi_metrics_guard_on_enqueue(TriPiMetricsGuard *g);
void tripi_metrics_guard_on_enqueue_at_ns(TriPiMetricsGuard *g, uint64_t now_ns);
void tripi_metrics_guard_on_admit(TriPiMetricsGuard *g);
void tripi_metrics_guard_on_admit_at_ns(TriPiMetricsGuard *g, uint64_t now_ns);
void tripi_metrics_guard_on_prefill_start(TriPiMetricsGuard *g);
void tripi_metrics_guard_on_prefill_start_at_ns(TriPiMetricsGuard *g, uint64_t now_ns);
void tripi_metrics_guard_on_first_token(TriPiMetricsGuard *g);
void tripi_metrics_guard_on_first_token_at_ns(TriPiMetricsGuard *g, uint64_t now_ns);
void tripi_metrics_guard_on_committed_tokens(TriPiMetricsGuard *g, uint32_t n_tokens);
void tripi_metrics_guard_on_committed_tokens_at_ns(TriPiMetricsGuard *g, uint32_t n_tokens,
                                                   uint64_t now_ns);
void tripi_metrics_guard_on_wire_chunk(TriPiMetricsGuard *g, size_t bytes_sent);
void tripi_metrics_guard_on_wire_chunk_at_ns(TriPiMetricsGuard *g, size_t bytes_sent,
                                             uint64_t now_ns);

/* Observe inference completion at most once (returns true on first call, false on repeats). */
bool tripi_metrics_guard_on_infer_complete(TriPiMetricsGuard *g,
                                           const TriPiMetricsInferResult *res);
bool tripi_metrics_guard_on_infer_complete_at_ns(TriPiMetricsGuard *g,
                                                 const TriPiMetricsInferResult *res,
                                                 uint64_t now_ns);

/* Observe HTTP transport completion at most once (returns true on first call, false on repeats). */
bool tripi_metrics_guard_finish(TriPiMetricsGuard *g, int http_status,
                                TriPiMetricsTransportOutcome transport_outcome);
bool tripi_metrics_guard_finish_at_ns(TriPiMetricsGuard *g, int http_status,
                                      TriPiMetricsTransportOutcome transport_outcome,
                                      uint64_t now_ns);

/* Cleanup-hook compatible adapter (matches TriPiHttpCleanupFn signature).
 * Safely finishes an unobserved guard with its default_status/default_transport_outcome. */
void tripi_metrics_guard_cleanup_cb(void *guard_ptr);

/* ============================================================================
 * Synchronized Snapshot & Lock-Free Formatters (snprintf Overflow Semantics)
 * ============================================================================ */

void tripi_metrics_snapshot(TriPiMetrics *m, TriPiMetricsSnapshot *out);
void tripi_metrics_snapshot_at_ns(TriPiMetrics *m, uint64_t now_mono_ns,
                                  TriPiMetricsSnapshot *out);

/* Lock-free Prometheus text exposition format 0.0.4 renderer.
 * Returns exact required byte count (excluding NUL). If out != NULL && out_cap > 0,
 * writes min(required, out_cap - 1) bytes and NUL-terminates. */
size_t tripi_metrics_format_prometheus(const TriPiMetricsSnapshot *snap,
                                       char *out, size_t out_cap);

/* Lock-free legacy-compatible JSON /metrics renderer (preserves all existing fields
 * from tripi_server.c and adds additive H3/S5 fields). Uses snprintf semantics.
 * resolved_config_json_opt: optional pre-formatted JSON object string (NULL -> "{}"). */
size_t tripi_metrics_format_json(const TriPiMetricsSnapshot *snap,
                                 const char *resolved_config_json_opt,
                                 char *out, size_t out_cap);

/* ============================================================================
 * Opt-In Asynchronous OTLP/HTTP JSON Trace Exporter API
 * ============================================================================ */

void               tripi_otel_config_default(TriPiOtelConfig *cfg);
TriPiOtelExporter *tripi_otel_exporter_create(const TriPiOtelConfig *cfg);
void               tripi_otel_exporter_destroy(TriPiOtelExporter *exp);

bool tripi_otel_exporter_is_enabled(const TriPiOtelExporter *exp);

/* Strict non-blocking enqueue with redaction and bounded ring backpressure.
 * Returns 0 if enqueued, -1 if disabled, shutting down, or queue full (increments dropped). */
int  tripi_otel_exporter_enqueue(TriPiOtelExporter *exp, const TriPiOtelSpan *span);

/* Wait up to timeout_ms for currently queued spans to drain (0 = drained, -1 = timeout). */
int  tripi_otel_exporter_flush(TriPiOtelExporter *exp, int timeout_ms);

void tripi_otel_exporter_stats(const TriPiOtelExporter *exp, TriPiOtelStats *out);

/* Format a batch of spans as OTLP/HTTP ExportTraceServiceRequest JSON (snprintf semantics). */
size_t tripi_otel_format_batch_json(const TriPiOtelSpan *spans, size_t n_spans,
                                    const char *service_name, const char *service_version,
                                    const char *build_revision_opt,
                                    char *out, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_METRICS_H */
