/*
 * tripi_recall_migrate.h - Versioned Recall Vector Identity & Atomic Side-by-Side Migration (V5).
 *
 * Prevents silent mixing of incompatible vector spaces across recall index upgrades
 * (legacy hash -> static table -> contextual decoder -> bidirectional BERT encoder):
 *
 *   - Persists complete vector-index identity header (`tripi_recall_vec_identity_t`):
 *       1. provider_kind (LEGACY_HASH, STATIC_TABLE, CONTEXTUAL_DECODER, BERT_ENCODER)
 *       2. model_weights_sha256
 *       3. tokenizer_sha256
 *       4. vector_dim
 *       5. pooling_rule
 *       6. instruction_prefix_sha256
 *       7. normalization_mode
 *       + schema_version + integrity SHA-256 checksum
 *   - Detects legacy static/hash stores cleanly and fails closed on ANY identity
 *     mismatch (never silently mixing vectors across models, dimensions, pooling,
 *     instructions, tokenizers, or normalization modes).
 *   - Atomic side-by-side migration workflow (`tripi_recall_migrate_run`):
 *       * Builds staged generation in a separate directory beside the live index.
 *       * Invokes an isolated encoder provider callback (`TriPiRecallMigrateEncoderFn`)
 *         so `tripi-index` requires ZERO `libtripi_engine.so` linkage and never blocks
 *         a busy generation owner.
 *       * Preserves R2 repository, tenant, and tenant+conversation scope partitioning
 *         throughout migration (using the exact R2 server-derived 32-hex scope keys).
 *       * Validates document counts, vector finiteness & L2 norms, partition checksums,
 *         and reference retrieval sanity probes BEFORE publishing.
 *       * Publishes generation immutably and swaps `current_gen.json` atomically via
 *         fsync + POSIX rename, retaining the previous generation for instant rollback
 *         (`tripi_recall_migrate_rollback`) and lock-free concurrent reader safety!
 *
 * Zero engine DSO dependency (links only tripi_json + tripi_hash).
 * Pure C11, C++17-header compatible; returns typed error codes and never terminates the process.
 */
#ifndef TRIPI_RECALL_MIGRATE_H
#define TRIPI_RECALL_MIGRATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"
#include "tripi_recall_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_RECALL_VEC_SCHEMA_VERSION        1u
#define TRIPI_RECALL_MIG_DEFAULT_BATCH_SIZE    32u
#define TRIPI_RECALL_MIG_MAX_VECTOR_DIM        65536u
#define TRIPI_RECALL_MIG_NORM_TOL              1e-3

/* ============================================================================
 * Vector Identity Enums, Struct & Mismatch Bitmask
 * ============================================================================ */
typedef enum {
    TRIPI_RECALL_VEC_PROV_UNKNOWN            = 0,
    TRIPI_RECALL_VEC_PROV_LEGACY_HASH        = 1,
    TRIPI_RECALL_VEC_PROV_STATIC_TABLE       = 2,
    TRIPI_RECALL_VEC_PROV_CONTEXTUAL_DECODER = 3,
    TRIPI_RECALL_VEC_PROV_BERT_ENCODER       = 4,
} TriPiRecallVecProviderKind;

typedef enum {
    TRIPI_RECALL_VEC_POOL_NONE = 0,
    TRIPI_RECALL_VEC_POOL_HASH = 1,
    TRIPI_RECALL_VEC_POOL_MEAN = 2,
    TRIPI_RECALL_VEC_POOL_CLS  = 3,
    TRIPI_RECALL_VEC_POOL_LAST = 4,
    TRIPI_RECALL_VEC_POOL_MAX  = 5,
} TriPiRecallVecPooling;

typedef enum {
    TRIPI_RECALL_VEC_NORM_NONE = 0,
    TRIPI_RECALL_VEC_NORM_L2   = 1,
} TriPiRecallVecNormMode;

/* Complete vector-index identity header persisted in every versioned generation. */
typedef struct tripi_recall_vec_identity_t {
    uint32_t                   schema_version;                              /* TRIPI_RECALL_VEC_SCHEMA_VERSION */
    TriPiRecallVecProviderKind provider_kind;                               /* 1: provider kind */
    char                       model_weights_sha256[TRIPI_SHA256_HEX];      /* 2: 64 lowercase hex */
    char                       tokenizer_sha256[TRIPI_SHA256_HEX];          /* 3: 64 lowercase hex */
    uint32_t                   vector_dim;                                  /* 4: > 0 */
    TriPiRecallVecPooling      pooling_rule;                                /* 5: pooling rule */
    char                       instruction_prefix_sha256[TRIPI_SHA256_HEX]; /* 6: 64 lowercase hex */
    TriPiRecallVecNormMode     normalization_mode;                          /* 7: L2 or NONE */
    char                       model_id[128];                               /* informational model label */
} tripi_recall_vec_identity_t;

/* Exact mismatch bitmask returned by tripi_recall_vec_identity_compare(). */
enum {
    TRIPI_RECALL_MISMATCH_NONE               = 0u,
    TRIPI_RECALL_MISMATCH_SCHEMA_VERSION     = (1u << 0),
    TRIPI_RECALL_MISMATCH_PROVIDER_KIND      = (1u << 1),
    TRIPI_RECALL_MISMATCH_MODEL_WEIGHTS      = (1u << 2),
    TRIPI_RECALL_MISMATCH_TOKENIZER          = (1u << 3),
    TRIPI_RECALL_MISMATCH_VECTOR_DIM         = (1u << 4),
    TRIPI_RECALL_MISMATCH_POOLING_RULE       = (1u << 5),
    TRIPI_RECALL_MISMATCH_INSTRUCTION_PREFIX = (1u << 6),
    TRIPI_RECALL_MISMATCH_NORMALIZATION_MODE = (1u << 7),
};

typedef enum {
    TRIPI_RECALL_STORE_EMPTY         = 0, /* Directory missing or contains no index files */
    TRIPI_RECALL_STORE_LEGACY_HASH   = 1, /* Pre-V5 hash store (no vec_identity; rebuild required) */
    TRIPI_RECALL_STORE_LEGACY_STATIC = 2, /* Pre-V5 static-table store (no vec_identity; rebuild required) */
    TRIPI_RECALL_STORE_VERSIONED     = 3, /* Valid V5 generation-versioned store with verified identity */
    TRIPI_RECALL_STORE_CORRUPT       = 4, /* Corrupt/truncated manifest or identity (fail closed) */
} TriPiRecallStoreKind;

typedef enum {
    TRIPI_RECALL_MIG_OK                          =   0,
    TRIPI_RECALL_MIG_ERR_INVAL                   =  -1,
    TRIPI_RECALL_MIG_ERR_NOT_FOUND               =  -2,
    TRIPI_RECALL_MIG_ERR_CORRUPT                 =  -3,
    TRIPI_RECALL_MIG_ERR_LEGACY_REBUILD_REQUIRED =  -4,
    TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH       =  -5,
    TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION         =  -6,
    TRIPI_RECALL_MIG_ERR_ENCODER                 =  -7,
    TRIPI_RECALL_MIG_ERR_NONFINITE               =  -8,
    TRIPI_RECALL_MIG_ERR_BAD_NORM                =  -9,
    TRIPI_RECALL_MIG_ERR_COUNT_MISMATCH          = -10,
    TRIPI_RECALL_MIG_ERR_SANITY_FAILED           = -11,
    TRIPI_RECALL_MIG_ERR_CANCELLED               = -12,
    TRIPI_RECALL_MIG_ERR_NO_PREVIOUS_GEN         = -13,
    TRIPI_RECALL_MIG_ERR_IO                      = -14,
    TRIPI_RECALL_MIG_ERR_OOM                     = -15,
} TriPiRecallMigrateStatus;

/* ============================================================================
 * Identity Helpers, Serialization & Store Detection
 * ============================================================================ */
const char *tripi_recall_vec_provider_name(TriPiRecallVecProviderKind kind);
int         tripi_recall_vec_provider_parse(const char *s, TriPiRecallVecProviderKind *out);

const char *tripi_recall_vec_pooling_name(TriPiRecallVecPooling pool);
int         tripi_recall_vec_pooling_parse(const char *s, TriPiRecallVecPooling *out);

const char *tripi_recall_vec_norm_name(TriPiRecallVecNormMode norm);
int         tripi_recall_vec_norm_parse(const char *s, TriPiRecallVecNormMode *out);

const char *tripi_recall_store_kind_name(TriPiRecallStoreKind kind);
const char *tripi_recall_migrate_status_name(TriPiRecallMigrateStatus st);

/* Initialize identity with schema_version=1 and SHA-256 of empty instruction prefix. */
void tripi_recall_vec_identity_init(tripi_recall_vec_identity_t *id);

/* Hash an instruction prefix string (NULL/empty -> SHA-256 of "") into instruction_prefix_sha256. */
void tripi_recall_vec_identity_set_instruction(
    tripi_recall_vec_identity_t *id,
    const char *instruction_prefix_opt,
    size_t len
);

/* Validate structural integrity of all 7 identity fields + schema_version. */
TriPiRecallMigrateStatus tripi_recall_vec_identity_validate(
    const tripi_recall_vec_identity_t *id,
    char *err_buf,
    size_t err_cap
);

/* Compute deterministic canonical SHA-256 digest of the identity struct. */
int tripi_recall_vec_identity_digest(
    const tripi_recall_vec_identity_t *id,
    char out_hex[TRIPI_SHA256_HEX]
);

/* Strictly compare two identities across schema_version and all 7 identity fields.
 * Returns TRIPI_RECALL_MIG_OK iff identical; otherwise TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH
 * with exact TRIPI_RECALL_MISMATCH_* bits and descriptive err_buf. */
TriPiRecallMigrateStatus tripi_recall_vec_identity_compare(
    const tripi_recall_vec_identity_t *stored,
    const tripi_recall_vec_identity_t *expected,
    uint32_t *out_mismatch_bits,
    char *err_buf,
    size_t err_cap
);

/* Atomic write / verified read of vec_identity.json (includes embedded identity_sha256). */
TriPiRecallMigrateStatus tripi_recall_vec_identity_write(
    const char *path,
    const tripi_recall_vec_identity_t *id,
    char *err_buf,
    size_t err_cap
);

TriPiRecallMigrateStatus tripi_recall_vec_identity_read(
    const char *path,
    tripi_recall_vec_identity_t *out_id,
    char *err_buf,
    size_t err_cap
);

typedef struct {
    TriPiRecallStoreKind        kind;
    bool                        requires_explicit_rebuild;
    uint64_t                    active_generation;
    uint64_t                    previous_generation;
    bool                        has_previous_generation;
    tripi_recall_vec_identity_t active_identity;
    bool                        has_active_identity;
    char                        active_dir[512];
    char                        previous_dir[512];
    char                        diagnostic[256];
} TriPiRecallStoreInspect;

/* Detect whether index_root is EMPTY, LEGACY_HASH, LEGACY_STATIC, VERSIONED, or CORRUPT. */
TriPiRecallMigrateStatus tripi_recall_detect_store_kind(
    const char *index_root,
    TriPiRecallStoreInspect *out_inspect,
    char *err_buf,
    size_t err_cap
);

/* Fail-closed store compatibility gate: rejects legacy stores (LEGACY_REBUILD_REQUIRED),
 * corrupt stores, or ANY identity field mismatch (never mixes incompatible vector spaces). */
TriPiRecallMigrateStatus tripi_recall_vec_check_compatible(
    const char *index_root,
    const tripi_recall_vec_identity_t *expected_identity,
    uint32_t *out_mismatch_bits,
    TriPiRecallStoreInspect *out_inspect_opt,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * Isolated Encoder Callback & Atomic Side-by-Side Migration Workflow
 * ============================================================================ */

/* Isolated encoder callback: encodes a batch of chunk texts into out_vectors[n_texts * expected_dim].
 * Decouples indexing/migration from libtripi_engine.so and live generation owners.
 * Return 0 on success, <0 on error. */
typedef int (*TriPiRecallMigrateEncoderFn)(
    void *ctx,
    const char *const *texts,
    const size_t *text_lens,
    size_t n_texts,
    uint32_t expected_dim,
    float *out_vectors,
    char *err_buf,
    size_t err_cap
);

typedef bool (*TriPiRecallMigrateCancelFn)(void *ctx);

/* Optional hook invoked during migration phases (e.g. progress reporting or fault injection
 * before swap to verify crash/interrupted-rebuild safety). Return 0 to continue, <0 to abort. */
typedef enum {
    TRIPI_RECALL_MIG_STAGE_ENCODED    = 1, /* All partitions written in staging dir */
    TRIPI_RECALL_MIG_STAGE_VALIDATED  = 2, /* Counts, norms, checksums, and sanity checks passed */
    TRIPI_RECALL_MIG_STAGE_PRE_SWAP   = 3, /* Generation renamed into gens/, right before atomic current_gen swap */
} TriPiRecallMigrateStage;

typedef int (*TriPiRecallMigrateStageHookFn)(
    void *ctx,
    TriPiRecallMigrateStage stage,
    uint64_t target_generation,
    const char *staged_dir
);

typedef struct {
    TriPiRecallScope scope;       /* R2 scope: REPO, TENANT, or CONVERSATION */
    const char      *doc_id;      /* document ID (rejects forged ep:: unless is_episodic && private) */
    int64_t          chunk_id;    /* stable chunk ID */
    const char      *text;        /* UTF-8 chunk text */
    size_t           text_len;
    bool             is_episodic; /* true ONLY for server-internal episodic entries in private scope */
} TriPiRecallMigrateDoc;

typedef struct {
    TriPiRecallScope scope;           /* scope partition to search */
    const char      *query_text;
    size_t           query_len;
    const char      *expected_doc_id; /* doc_id expected within 1..max_rank */
    int              max_rank;        /* 1-based inclusive (0 -> 1) */
    double           min_score;       /* minimum dot/cosine score (-1e9 disables floor) */
} TriPiRecallSanityProbe;

typedef struct {
    const char                     *index_root;        /* root directory holding gens/ + current_gen.json */
    tripi_recall_vec_identity_t     target_identity;   /* complete identity for the new generation */
    const TriPiRecallMigrateDoc    *docs;              /* source docs (or NULL when read_from_active_gen==true) */
    size_t                          n_docs;
    bool                            read_from_active_gen; /* migrate all scopes/docs directly from active gen */
    TriPiRecallMigrateEncoderFn     encoder_fn;        /* isolated encoder callback */
    void                           *encoder_ctx;
    size_t                          encode_batch_size; /* 0 -> 32 */
    const TriPiRecallSanityProbe   *sanity_probes;     /* optional explicit retrieval sanity checks */
    size_t                          n_sanity_probes;
    bool                            auto_self_sanity;  /* when true & no probes supplied, self-probe each scope */
    TriPiRecallMigrateCancelFn      cancel_fn;         /* optional cooperative cancellation between batches */
    void                           *cancel_ctx;
    TriPiRecallMigrateStageHookFn   stage_hook_fn;     /* optional stage observer / pre-swap interrupt hook */
    void                           *stage_hook_ctx;
    bool                            keep_staging_on_fail; /* default false (clean up staging on failure) */
} TriPiRecallMigrateRequest;

typedef struct {
    uint64_t new_generation;
    uint64_t previous_generation;
    bool     had_previous_generation;
    size_t   total_docs_migrated;
    size_t   total_scopes_migrated;
    size_t   repo_docs_migrated;
    size_t   private_docs_migrated;
    size_t   sanity_probes_passed;
    bool     swapped_atomically;
    char     active_dir[512];
    char     previous_dir[512];
} TriPiRecallMigrateReport;

void tripi_recall_migrate_request_init(TriPiRecallMigrateRequest *req);

/* Execute atomic side-by-side recall vector migration:
 *   1. Validates target identity, source documents, and R2 scope isolation rules.
 *   2. Stages new generation in `<index_root>/staging/stage-...` without touching active gen.
 *   3. Encodes per-scope batches via isolated encoder_fn (checking cancel_fn between batches).
 *   4. Verifies vector finiteness, L2 norms, per-scope counts, partition SHA-256 checksums,
 *      and reference retrieval sanity probes.
 *   5. Atomically moves staged dir to `gens/gen-<N>` and atomically swaps `current_gen.json`
 *      via fsync + POSIX rename, retaining previous generation for instant rollback and
 *      concurrent reader safety. */
TriPiRecallMigrateStatus tripi_recall_migrate_run(
    const TriPiRecallMigrateRequest *req,
    TriPiRecallMigrateReport *out_report,
    char *err_buf,
    size_t err_cap
);

/* Instant atomic rollback to the persisted previous generation (verifies previous gen integrity
 * before swapping `current_gen.json` back atomically). */
TriPiRecallMigrateStatus tripi_recall_migrate_rollback(
    const char *index_root,
    uint64_t *out_restored_generation,
    tripi_recall_vec_identity_t *out_restored_identity,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * Lock-Free Snapshot Reader (Safe Across Concurrent Swaps & Rollbacks)
 * ============================================================================ */
typedef struct TriPiRecallVecReader TriPiRecallVecReader;

typedef struct {
    char     doc_id[128];
    int64_t  chunk_id;
    double   score;
    char     scope_key[TRIPI_RECALL_SCOPE_KEY_LEN];
    bool     is_private;
    char    *text;
    size_t   text_len;
} TriPiRecallVecHit;

/* Open an immutable snapshot reader on the current active generation of index_root.
 * If expected_identity_opt != NULL, fails closed on ANY identity field mismatch.
 * Safe to hold open and query concurrently while another thread runs migration/rollback! */
TriPiRecallVecReader *tripi_recall_vec_reader_open(
    const char *index_root,
    const tripi_recall_vec_identity_t *expected_identity_opt,
    uint32_t *out_mismatch_bits_opt,
    TriPiRecallMigrateStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
);

void tripi_recall_vec_reader_close(TriPiRecallVecReader *reader);

uint64_t tripi_recall_vec_reader_generation(const TriPiRecallVecReader *reader);
const tripi_recall_vec_identity_t *tripi_recall_vec_reader_identity(const TriPiRecallVecReader *reader);

/* Scoped vector query enforcing strict R2 tenant & conversation isolation:
 *   - Searches ONLY the partition matching `scope` (plus repo iff `scope->allow_repo`).
 *   - Verifies stored record scope_key matches authorized scope before ranking.
 *   - Rejects dimension mismatch or non-finite query vectors fail-closed.
 *   - Returns deterministic ordering: (score desc, chunk_id asc). */
TriPiRecallMigrateStatus tripi_recall_vec_reader_query_scoped(
    const TriPiRecallVecReader *reader,
    const TriPiRecallScope *scope,
    const float *query_vec,
    uint32_t query_dim,
    size_t top_k,
    TriPiRecallVecHit **out_hits,
    size_t *out_n_hits,
    char *err_buf,
    size_t err_cap
);

void tripi_recall_vec_hits_free(TriPiRecallVecHit *hits, size_t n_hits);

/* Count records inside a specific scope partition of the pinned reader snapshot. */
TriPiRecallMigrateStatus tripi_recall_vec_reader_scope_count(
    const TriPiRecallVecReader *reader,
    const TriPiRecallScope *scope,
    size_t *out_count,
    char *err_buf,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_RECALL_MIGRATE_H */
