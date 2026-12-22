/*
 * tripi_pdf.h - Opt-In Bounded PDF Text/Page Extractor & R2 Private-Scope
 *               Chunk Preparation (Phase 10 Task D7).
 *
 * Server-only pure-C11 module (C++17 header-compatible, zero abort()/exit(),
 * zero external dependencies, zero libtripi_engine.map changes).
 * Composes cleanly atop:
 *   - csrc/tripi_hash.h        (SHA-256 document/page/chunk provenance digests)
 *   - csrc/tripi_json.h        (RFC 8259 structured JSON serialization)
 *   - csrc/tripi_recall_plan.h (R2 tenant/conversation scope & ep:: reservation)
 *
 * Security & Resource Invariants:
 *   1. Opt-in and STRICTLY OFF by default (`cfg.enabled == false`): callers
 *      must explicitly enable PDF ingestion (API/CLI > config > TRIPI_PDF_*
 *      env > default OFF).
 *   2. Treats every PDF input as untrusted data:
 *      - Strict byte-offset-0 header (`%PDF-1.0`..`%PDF-1.7` or `%PDF-2.0`),
 *        rejecting polyglot prefixes.
 *      - Bounded file size, object/xref count, xref `/Prev` chain, nesting
 *        recursion depth, cycle detection across indirect objects & `/Pages`
 *        trees, filter pipeline length, parse step budget, page count, and
 *        per-page / total UTF-8 character budgets.
 *      - Built-in pure-C11 bounded stream decoding (raw, ASCIIHexDecode,
 *        ASCII85Decode, RFC 1950/1951 FlateDecode) enforcing both anti-zip-bomb
 *        expansion ratio caps and per-stream / cumulative decoded byte ceilings.
 *      - Fail-closed rejection on encrypted PDFs (`/Encrypt`), unsupported
 *        filters/predictors, truncated streams/objects, cycles, and corrupt
 *        cross-reference tables.
 *   3. Exact 1-indexed page provenance (`TriPiPdfPage`) with SHA-256 digests
 *      and nonce-bound non-executable document framing so untrusted PDF text is
 *      explicitly separated from system/user instructions.
 *   4. R2 Private-Retrieval Enforcement (`tripi_pdf_prepare_scoped_chunks`):
 *      - Requires authenticated `TRIPI_RECALL_SCOPE_CONVERSATION` with valid
 *        non-empty `tenant_id` and `conversation_id`.
 *      - Rejects unscoped shared-archive (`TRIPI_RECALL_SCOPE_REPO`) and
 *        tenant-only scopes without conversation binding.
 *      - Never forges reserved `ep::` document IDs and marks all chunks
 *        `is_private = true`, `allow_shared_pld = false`.
 */
#ifndef TRIPI_PDF_H
#define TRIPI_PDF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_recall_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Default Limits & Hard Ceilings
 * ============================================================================ */

#define TRIPI_PDF_DEFAULT_MAX_FILE_BYTES          (16u * 1024u * 1024u) /* 16 MiB */
#define TRIPI_PDF_HARD_MAX_FILE_BYTES             (64u * 1024u * 1024u) /* 64 MiB */

#define TRIPI_PDF_DEFAULT_MAX_OBJECTS             4096u
#define TRIPI_PDF_HARD_MAX_OBJECTS                65536u

#define TRIPI_PDF_DEFAULT_MAX_XREF_SECTIONS       16u
#define TRIPI_PDF_HARD_MAX_XREF_SECTIONS          64u

#define TRIPI_PDF_DEFAULT_MAX_DEPTH               32u
#define TRIPI_PDF_HARD_MAX_DEPTH                  64u

#define TRIPI_PDF_DEFAULT_MAX_PAGES               64u
#define TRIPI_PDF_HARD_MAX_PAGES                  512u

#define TRIPI_PDF_DEFAULT_MAX_PAGE_CHARS          32768u
#define TRIPI_PDF_HARD_MAX_PAGE_CHARS             262144u

#define TRIPI_PDF_DEFAULT_MAX_TOTAL_CHARS         262144u
#define TRIPI_PDF_HARD_MAX_TOTAL_CHARS            (2u * 1024u * 1024u)

#define TRIPI_PDF_DEFAULT_MAX_STREAM_DECODED      (2u * 1024u * 1024u)  /* 2 MiB */
#define TRIPI_PDF_HARD_MAX_STREAM_DECODED         (16u * 1024u * 1024u) /* 16 MiB */

#define TRIPI_PDF_DEFAULT_MAX_TOTAL_DECODED       (16u * 1024u * 1024u) /* 16 MiB */
#define TRIPI_PDF_HARD_MAX_TOTAL_DECODED          (64u * 1024u * 1024u) /* 64 MiB */

#define TRIPI_PDF_DEFAULT_MAX_EXPANSION_RATIO     20u
#define TRIPI_PDF_HARD_MAX_EXPANSION_RATIO        100u

#define TRIPI_PDF_DEFAULT_MAX_FILTER_CHAIN        4u
#define TRIPI_PDF_HARD_MAX_FILTER_CHAIN           8u

#define TRIPI_PDF_DEFAULT_MAX_PARSE_STEPS         200000u
#define TRIPI_PDF_HARD_MAX_PARSE_STEPS            2000000u

#define TRIPI_PDF_DEFAULT_CHUNK_CHARS             1024u
#define TRIPI_PDF_DEFAULT_OVERLAP_CHARS           128u
#define TRIPI_PDF_HARD_MAX_CHUNKS                 4096u

/* ============================================================================
 * Error Codes
 * ============================================================================ */

typedef enum {
    TRIPI_PDF_OK                    =   0,
    TRIPI_PDF_ERR_DISABLED          =  -1, /* HTTP 403/503: opt-in PDF extraction is OFF */
    TRIPI_PDF_ERR_INVALID_ARG       =  -2, /* HTTP 400: bad arguments or config */
    TRIPI_PDF_ERR_TOO_LARGE         =  -3, /* HTTP 413: input PDF exceeds max_file_bytes */
    TRIPI_PDF_ERR_BAD_HEADER        =  -4, /* HTTP 415: missing/invalid offset-0 %PDF-1.x/2.0 */
    TRIPI_PDF_ERR_CORRUPT           =  -5, /* HTTP 422: malformed PDF syntax or structure */
    TRIPI_PDF_ERR_CORRUPT_XREF      =  -6, /* HTTP 422: corrupt/missing xref, startxref, or trailer */
    TRIPI_PDF_ERR_TRUNCATED         =  -7, /* HTTP 422: truncated object, stream, or EOF */
    TRIPI_PDF_ERR_ENCRYPTED         =  -8, /* HTTP 422: encrypted PDF (/Encrypt or /Crypt) */
    TRIPI_PDF_ERR_UNSUPPORTED_FILTER=  -9, /* HTTP 415: unsupported stream filter or predictor */
    TRIPI_PDF_ERR_CORRUPT_STREAM    = -10, /* HTTP 422: malformed compressed/encoded stream */
    TRIPI_PDF_ERR_EXPANSION_CAP     = -11, /* HTTP 413: anti-zip-bomb ratio or decoded byte cap hit */
    TRIPI_PDF_ERR_CYCLE             = -12, /* HTTP 422: cyclic object, /Pages, or /Prev reference */
    TRIPI_PDF_ERR_DEPTH_LIMIT       = -13, /* HTTP 422: recursion/nesting depth cap exceeded */
    TRIPI_PDF_ERR_OBJECT_LIMIT      = -14, /* HTTP 413: object or xref entry count cap exceeded */
    TRIPI_PDF_ERR_PAGE_LIMIT        = -15, /* HTTP 413: page count exceeds max_pages */
    TRIPI_PDF_ERR_CHAR_BUDGET       = -16, /* HTTP 413: character budget exceeded (strict mode) */
    TRIPI_PDF_ERR_STEP_LIMIT        = -17, /* HTTP 422: parse fuel exhausted (adversarial input) */
    TRIPI_PDF_ERR_SCOPE_REQUIRED    = -18, /* HTTP 403: missing R2 tenant/conversation scope */
    TRIPI_PDF_ERR_FORBIDDEN_DOC_ID  = -19, /* HTTP 403: forged reserved ep:: or unsafe doc label */
    TRIPI_PDF_ERR_OOM               = -20, /* HTTP 500: memory allocation failed */
} TriPiPdfError;

/* ============================================================================
 * Configuration & Extracted Document Structures
 * ============================================================================ */

typedef struct {
    bool     enabled;                  /* Default FALSE (opt-in OFF in server) */
    size_t   max_file_bytes;           /* Default 16 MiB */
    uint32_t max_objects;              /* Default 4096 */
    uint32_t max_xref_sections;        /* Default 16 */
    uint32_t max_depth;                /* Default 32 */
    uint32_t max_pages;                /* Default 64 */
    size_t   max_page_chars;           /* Default 32768 UTF-8 codepoints */
    size_t   max_total_chars;          /* Default 262144 UTF-8 codepoints */
    size_t   max_stream_decoded_bytes; /* Default 2 MiB */
    size_t   max_total_decoded_bytes;  /* Default 16 MiB */
    uint32_t max_expansion_ratio;      /* Default 20x anti-zip-bomb ratio cap */
    uint32_t max_filter_chain;         /* Default 4 filters per stream */
    uint32_t max_parse_steps;          /* Default 200000 lexer/walk steps */
    bool     allow_page_truncation;    /* false -> fail on > max_pages; true -> keep first max_pages */
    bool     reject_on_char_truncation;/* false -> UTF-8-safe truncate + truncated=true; true -> ERR_CHAR_BUDGET */
} TriPiPdfConfig;

/* Exact 1-indexed extracted page provenance record. */
typedef struct {
    uint32_t page_num;                       /* 1-indexed page number (1..page_count) */
    char    *text;                           /* Owned valid UTF-8 NUL-terminated text */
    size_t   text_len;                       /* Byte length of text (excluding NUL) */
    size_t   char_count;                     /* UTF-8 codepoint count of text */
    bool     truncated;                      /* true if clipped by page/total char budget */
    char     sha256_hex[TRIPI_SHA256_HEX];   /* SHA-256 of extracted text[0..text_len] */
} TriPiPdfPage;

typedef struct {
    uint8_t       pdf_major;
    uint8_t       pdf_minor;
    size_t        source_bytes;
    char          source_sha256_hex[TRIPI_SHA256_HEX]; /* SHA-256 of raw PDF input bytes */
    TriPiPdfPage *pages;
    size_t        page_count;
    uint32_t      total_pages_seen;
    size_t        total_chars;
    size_t        total_decoded_bytes;
    bool          truncated;                 /* true if any page or page count was truncated */
    bool          pages_truncated;           /* true if document had more pages than max_pages */
} TriPiPdfDocument;

/* ============================================================================
 * R2 Private-Scope Chunk Structures
 * ============================================================================ */

typedef struct {
    char     doc_id[128];                           /* Server-derived safe ID (NEVER ep::) */
    char     scope_key[TRIPI_RECALL_SCOPE_KEY_LEN]; /* Exact R2 conversation scope key (32 hex) */
    uint32_t page_num;                              /* Exact 1-indexed source PDF page */
    uint32_t chunk_index;                           /* 0-indexed chunk within page */
    size_t   page_byte_start;                       /* Byte start within page text */
    size_t   page_byte_end;                         /* Byte end within page text */
    char    *text;                                  /* Owned UTF-8 chunk text with page header */
    size_t   text_len;
    char     page_sha256_hex[TRIPI_SHA256_HEX];     /* SHA-256 of source page text */
    char     chunk_sha256_hex[TRIPI_SHA256_HEX];    /* SHA-256 of chunk text */
    bool     is_private;                            /* Always true */
    bool     allow_shared_pld;                      /* Always false (R2 privacy invariant) */
} TriPiPdfScopedChunk;

typedef struct {
    TriPiRecallScope     scope;                     /* Validated TRIPI_RECALL_SCOPE_CONVERSATION */
    char                 scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    char                 source_sha256_hex[TRIPI_SHA256_HEX];
    TriPiPdfScopedChunk *chunks;
    size_t               chunk_count;
    bool                 allow_shared_archive;      /* Always false */
} TriPiPdfScopedChunkBatch;

/* ============================================================================
 * Configuration, Diagnostics & Bounded Inflate API
 * ============================================================================ */

/* Populate safe default configuration with enabled = false (opt-in OFF). */
void tripi_pdf_config_default(TriPiPdfConfig *cfg);

/* Validate config bounds against hard ceilings (returns TRIPI_PDF_OK or ERR_INVALID_ARG). */
TriPiPdfError tripi_pdf_config_validate(const TriPiPdfConfig *cfg,
                                        char *err_buf, size_t err_cap);

/* Apply TRIPI_PDF_* environment overrides onto cfg, then validate against hard ceilings.
 * Supported variables:
 *   TRIPI_PDF_ENABLED (0/1/false/true), TRIPI_PDF_MAX_FILE_BYTES,
 *   TRIPI_PDF_MAX_OBJECTS, TRIPI_PDF_MAX_DEPTH, TRIPI_PDF_MAX_PAGES,
 *   TRIPI_PDF_MAX_PAGE_CHARS, TRIPI_PDF_MAX_TOTAL_CHARS,
 *   TRIPI_PDF_MAX_STREAM_BYTES, TRIPI_PDF_MAX_TOTAL_DECODED_BYTES,
 *   TRIPI_PDF_MAX_EXPANSION_RATIO, TRIPI_PDF_MAX_PARSE_STEPS. */
TriPiPdfError tripi_pdf_config_apply_env(TriPiPdfConfig *cfg,
                                         char *err_buf, size_t err_cap);

const char *tripi_pdf_error_str(TriPiPdfError err);
int         tripi_pdf_error_http_status(TriPiPdfError err);

/* Standalone pure-C11 bounded RFC 1950 (zlib) + RFC 1951 (DEFLATE) inflate.
 * Enforces both max_out_bytes and max_expansion_ratio (anti-zip-bomb) BEFORE
 * writing/allocating beyond the effective cap, and verifies Adler-32 checksum. */
TriPiPdfError tripi_pdf_inflate_bounded(const uint8_t *in, size_t in_len,
                                        size_t max_out_bytes,
                                        uint32_t max_expansion_ratio,
                                        uint8_t **out_buf, size_t *out_len,
                                        char *err_buf, size_t err_cap);

/* ============================================================================
 * Bounded PDF Extraction, Untrusted Framing & JSON Serialization
 * ============================================================================ */

/* Extract text and exact 1-indexed page provenance from untrusted PDF bytes.
 * Fails closed with TRIPI_PDF_ERR_DISABLED when !cfg || !cfg->enabled. */
TriPiPdfError tripi_pdf_extract(const uint8_t *pdf_bytes, size_t pdf_len,
                                const TriPiPdfConfig *cfg,
                                TriPiPdfDocument *out_doc,
                                char *err_buf, size_t err_cap);

void tripi_pdf_document_free(TriPiPdfDocument *doc);

/* Format an extracted document into an explicitly bounded, non-executable
 * untrusted data block with nonce-bound provenance fences so untrusted PDF
 * content cannot break out of boundaries or impersonate system instructions.
 * max_chars == 0 uses the full extracted text. Caller frees *out_text. */
TriPiPdfError tripi_pdf_format_untrusted_block(const TriPiPdfDocument *doc,
                                               const char *source_label,
                                               size_t max_chars,
                                               char **out_text,
                                               size_t *out_len,
                                               char *err_buf, size_t err_cap);

/* Serialize extracted document & 1-indexed page metadata/provenance to JSON. */
int tripi_pdf_format_json(const TriPiPdfDocument *doc,
                          const char *source_label,
                          TriPiJsonBuf *jb);

/* ============================================================================
 * R2 Private-Retrieval Scope Helpers & Chunk Preparation
 * ============================================================================ */

/* Construct a strict private conversation scope (allow_repo = false).
 * Requires valid non-empty authenticated tenant_id and conversation_id. */
TriPiPdfError tripi_pdf_make_conversation_scope(TriPiRecallScope *out_scope,
                                                const char *tenant_id,
                                                const char *conversation_id,
                                                char *err_buf, size_t err_cap);

/* Prepare private R2 conversation-scoped recall chunks from an extracted PDF.
 * - Requires scope->mode == TRIPI_RECALL_SCOPE_CONVERSATION with valid
 *   non-empty tenant_id and conv_id (rejects REPO and tenant-only scopes).
 * - Rejects any doc_label_opt attempting to forge reserved `ep::` IDs or
 *   containing path traversal / control characters.
 * - Preserves exact 1-indexed page provenance, UTF-8-safe chunk boundaries,
 *   per-page and per-chunk SHA-256 digests, and marks all chunks strictly
 *   private (`is_private = true`, `allow_shared_pld = false`). */
TriPiPdfError tripi_pdf_prepare_scoped_chunks(const TriPiPdfDocument *doc,
                                              const TriPiRecallScope *scope,
                                              const char *doc_label_opt,
                                              size_t chunk_chars,
                                              size_t overlap_chars,
                                              TriPiPdfScopedChunkBatch *out_batch,
                                              char *err_buf, size_t err_cap);

void tripi_pdf_scoped_chunks_free(TriPiPdfScopedChunkBatch *batch);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PDF_H */
