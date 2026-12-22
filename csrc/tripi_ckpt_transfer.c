/*
 * tripi_ckpt_transfer.c - Versioned Cross-Board Checkpoint Transfer Manifest
 *                         (TCXT0001), Constant-Time HMAC-SHA256 Peer Auth,
 *                         Thread-Safe Generation Replay Guard, and Transfer-vs-
 *                         Recompute Economics Calculator (Phase 10 X5).
 */
#define _POSIX_C_SOURCE 200809L

#include "tripi_ckpt_transfer.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Internal utilities ---- */

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0u) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t i = 0u; i < len; i++) {
        p[i] = 0u;
    }
}

static bool is_valid_hex64(const char *s) {
    if (!s) return false;
    for (size_t i = 0u; i < 64u; i++) {
        unsigned char c = (unsigned char)s[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return s[64] == '\0';
}

static bool is_safe_ascii_id(const char *s, size_t cap, bool allow_empty, size_t *out_len) {
    if (!s || cap == 0u) return false;
    size_t len = 0u;
    while (len < cap && s[len] != '\0') {
        unsigned char c = (unsigned char)s[len];
        bool ok = (c >= 'a' && c <= 'z') ||
                  (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') ||
                  c == '-' || c == '_' || c == '.' || c == ':';
        if (!ok) return false;
        len++;
    }
    if (len == cap) return false; /* Not NUL-terminated within cap */
    if (!allow_empty && len == 0u) return false;
    if (out_len) *out_len = len;
    return true;
}

static bool checked_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

static void sha256_feed_u8(TriPiSha256 *ctx, uint8_t v) {
    tripi_sha256_update(ctx, &v, 1u);
}

static void sha256_feed_u32_le(TriPiSha256 *ctx, uint32_t v) {
    uint8_t b[4];
    b[0] = (uint8_t)(v & 0xFFu);
    b[1] = (uint8_t)((v >> 8) & 0xFFu);
    b[2] = (uint8_t)((v >> 16) & 0xFFu);
    b[3] = (uint8_t)((v >> 24) & 0xFFu);
    tripi_sha256_update(ctx, b, sizeof(b));
}

static void sha256_feed_u64_le(TriPiSha256 *ctx, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) {
        b[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    }
    tripi_sha256_update(ctx, b, sizeof(b));
}

static void sha256_feed_len_str(TriPiSha256 *ctx, const char *s, size_t max_cap) {
    size_t len = 0u;
    if (s) {
        while (len < max_cap && s[len] != '\0') len++;
    }
    sha256_feed_u32_le(ctx, (uint32_t)len);
    if (len > 0u) {
        tripi_sha256_update(ctx, s, len);
    }
}

/* ---- Status & Enum String Helpers ---- */

const char *tripi_ckpt_transfer_status_str(TriPiCkptTransferStatus status) {
    switch (status) {
        case TRIPI_CKPT_XFER_OK:                         return "ok";
        case TRIPI_CKPT_XFER_ERR_INVALID:                return "invalid_argument";
        case TRIPI_CKPT_XFER_ERR_MAGIC_OR_VERSION:       return "magic_or_version_mismatch";
        case TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN:   return "device_ptr_forbidden";
        case TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE:       return "incomplete_state";
        case TRIPI_CKPT_XFER_ERR_AUTH_FAILED:            return "auth_failed";
        case TRIPI_CKPT_XFER_ERR_PAYLOAD_HASH_MISMATCH:  return "payload_hash_mismatch";
        case TRIPI_CKPT_XFER_ERR_MODEL_MISMATCH:         return "model_mismatch";
        case TRIPI_CKPT_XFER_ERR_TOKENIZER_MISMATCH:     return "tokenizer_mismatch";
        case TRIPI_CKPT_XFER_ERR_ADAPTER_MISMATCH:       return "adapter_mismatch";
        case TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH:     return "kv_layout_mismatch";
        case TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH:        return "prefix_mismatch";
        case TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH: return "aux_or_recurrent_state_mismatch";
        case TRIPI_CKPT_XFER_ERR_TENANT_MISMATCH:        return "tenant_mismatch";
        case TRIPI_CKPT_XFER_ERR_STALE_GENERATION:       return "stale_generation";
        case TRIPI_CKPT_XFER_ERR_BUFFER_TOO_SMALL:       return "buffer_too_small";
        case TRIPI_CKPT_XFER_ERR_OOM:                    return "out_of_memory";
        case TRIPI_CKPT_XFER_ERR_UNKNOWN_FLAGS:          return "unknown_flags";
        case TRIPI_CKPT_XFER_ERR_PEER_UNTRUSTED:         return "peer_untrusted";
        default:                                         return "unknown_error";
    }
}

const char *tripi_ckpt_transfer_decision_str(TriPiCkptTransferDecision decision) {
    switch (decision) {
        case TRIPI_CKPT_DECISION_TRANSFER:            return "TRANSFER";
        case TRIPI_CKPT_DECISION_RECOMPUTE_LOCAL:     return "RECOMPUTE_LOCAL";
        case TRIPI_CKPT_DECISION_INDEPENDENT_REPLICA: return "INDEPENDENT_REPLICA";
        default:                                      return "UNKNOWN";
    }
}

/* ---- RFC 2104 HMAC-SHA256 & Constant-Time Equality ---- */

bool tripi_ckpt_ct_eq(const void *a, const void *b, size_t len) {
    if (len == 0u) return true;
    if (!a || !b) return false;
    const volatile uint8_t *pa = (const volatile uint8_t *)a;
    const volatile uint8_t *pb = (const volatile uint8_t *)b;
    uint32_t diff = 0u;
    for (size_t i = 0u; i < len; i++) {
        diff |= (uint32_t)(pa[i] ^ pb[i]);
    }
    return diff == 0u;
}

static bool ct_cstr_eq(const char *a, size_t cap_a, const char *b, size_t cap_b) {
    if (!a || !b) return false;
    size_t la = strnlen(a, cap_a);
    size_t lb = strnlen(b, cap_b);
    size_t max_l = (la > lb) ? la : lb;
    uint32_t diff = (uint32_t)(la ^ lb);
    for (size_t i = 0u; i < max_l; i++) {
        uint8_t ca = (i < la) ? (uint8_t)a[i] : 0u;
        uint8_t cb = (i < lb) ? (uint8_t)b[i] : 0u;
        diff |= (uint32_t)(ca ^ cb);
    }
    return diff == 0u;
}

int tripi_ckpt_hmac_sha256(
    const uint8_t *key,
    size_t key_len,
    const void *msg,
    size_t msg_len,
    uint8_t out[TRIPI_SHA256_BYTES]
) {
    if (!out || (!key && key_len > 0u) || (!msg && msg_len > 0u)) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    uint8_t key_blk[64];
    uint8_t ipad[64];
    uint8_t opad[64];
    uint8_t inner_dig[TRIPI_SHA256_BYTES];

    memset(key_blk, 0, sizeof(key_blk));
    if (key_len > sizeof(key_blk)) {
        TriPiSha256 kctx;
        tripi_sha256_init(&kctx);
        tripi_sha256_update(&kctx, key, key_len);
        tripi_sha256_final(&kctx, key_blk);
        secure_zero(&kctx, sizeof(kctx));
    } else if (key_len > 0u) {
        memcpy(key_blk, key, key_len);
    }

    for (size_t i = 0u; i < sizeof(key_blk); i++) {
        ipad[i] = (uint8_t)(key_blk[i] ^ 0x36u);
        opad[i] = (uint8_t)(key_blk[i] ^ 0x5cu);
    }

    TriPiSha256 ictx;
    tripi_sha256_init(&ictx);
    tripi_sha256_update(&ictx, ipad, sizeof(ipad));
    if (msg_len > 0u) {
        tripi_sha256_update(&ictx, msg, msg_len);
    }
    tripi_sha256_final(&ictx, inner_dig);

    TriPiSha256 octx;
    tripi_sha256_init(&octx);
    tripi_sha256_update(&octx, opad, sizeof(opad));
    tripi_sha256_update(&octx, inner_dig, sizeof(inner_dig));
    tripi_sha256_final(&octx, out);

    secure_zero(key_blk, sizeof(key_blk));
    secure_zero(ipad, sizeof(ipad));
    secure_zero(opad, sizeof(opad));
    secure_zero(inner_dig, sizeof(inner_dig));
    secure_zero(&ictx, sizeof(ictx));
    secure_zero(&octx, sizeof(octx));
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_hmac_sha256_hex(
    const uint8_t *key,
    size_t key_len,
    const void *msg,
    size_t msg_len,
    char out_hex[TRIPI_SHA256_HEX]
) {
    if (!out_hex) return TRIPI_CKPT_XFER_ERR_INVALID;
    uint8_t dig[TRIPI_SHA256_BYTES];
    int rc = tripi_ckpt_hmac_sha256(key, key_len, msg, msg_len, dig);
    if (rc != TRIPI_CKPT_XFER_OK) {
        out_hex[0] = '\0';
        return rc;
    }
    tripi_sha256_hex(dig, out_hex);
    secure_zero(dig, sizeof(dig));
    return TRIPI_CKPT_XFER_OK;
}

/* ---- Canonical Digests & Manifest Initialization ---- */

int tripi_ckpt_transfer_hash_tokens(
    const int32_t *tokens,
    uint32_t n_tokens,
    char out_hex[TRIPI_SHA256_HEX]
) {
    if (!out_hex || (n_tokens > 0u && !tokens)) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
    static const char tag[] = "tripi.ckpt.tokens.v1";
    tripi_sha256_update(&ctx, tag, sizeof(tag) - 1u);
    sha256_feed_u32_le(&ctx, n_tokens);
    for (uint32_t i = 0u; i < n_tokens; i++) {
        sha256_feed_u32_le(&ctx, (uint32_t)tokens[i]);
    }
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&ctx, dig);
    tripi_sha256_hex(dig, out_hex);
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_transfer_adapter_digest(
    const TriPiCkptAdapterEntry *adapters,
    size_t n_adapters,
    char out_hex[TRIPI_SHA256_HEX]
) {
    if (!out_hex || (n_adapters > 0u && !adapters)) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
    static const char tag[] = "tripi.ckpt.adapters.v1";
    tripi_sha256_update(&ctx, tag, sizeof(tag) - 1u);
    sha256_feed_u32_le(&ctx, (uint32_t)n_adapters);
    for (size_t i = 0u; i < n_adapters; i++) {
        if (!is_valid_hex64(adapters[i].adapter_sha256) || !isfinite(adapters[i].scale)) {
            out_hex[0] = '\0';
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        float norm_scale = (adapters[i].scale == 0.0f) ? 0.0f : adapters[i].scale;
        uint32_t scale_bits = 0u;
        memcpy(&scale_bits, &norm_scale, sizeof(scale_bits));
        tripi_sha256_update(&ctx, adapters[i].adapter_sha256, 64u);
        sha256_feed_u32_le(&ctx, scale_bits);
    }
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&ctx, dig);
    tripi_sha256_hex(dig, out_hex);
    return TRIPI_CKPT_XFER_OK;
}

void tripi_ckpt_transfer_empty_state_digest(char out_hex[TRIPI_SHA256_HEX]) {
    if (!out_hex) return;
    static const char tag[] = "tripi.ckpt.empty_state.v1";
    tripi_sha256_bytes_hex(tag, sizeof(tag) - 1u, out_hex);
}

void tripi_ckpt_transfer_manifest_init(TriPiCkptTransferManifest *m) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
    memcpy(m->magic, TRIPI_CKPT_XFER_MAGIC, TRIPI_CKPT_XFER_MAGIC_LEN + 1u);
    m->format_version = TRIPI_CKPT_XFER_VERSION;
    m->flags = TRIPI_CKPT_FLAG_NONE;
    m->state_complete = false; /* Fail-closed default until explicitly sealed complete */
    (void)tripi_ckpt_transfer_adapter_digest(NULL, 0u, m->adapter_sha256);
    tripi_ckpt_transfer_empty_state_digest(m->aux_state_sha256);
    tripi_ckpt_transfer_empty_state_digest(m->recurrent_state_sha256);
}

int tripi_ckpt_transfer_bind_kv_profile(
    TriPiCkptTransferManifest *m,
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    uint32_t n_tokens
) {
    if (!m || !alloc || !prof || n_tokens == 0u) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    int rc = tripi_kv_profile_make_ckpt_header(alloc, prof, n_tokens, &m->kv_layout);
    if (rc != TRIPI_KV_OK) {
        return TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH;
    }
    m->n_tokens = n_tokens;
    return TRIPI_CKPT_XFER_OK;
}

/* ---- Manifest Structural Validation & Canonical MAC Digest ---- */

static int validate_manifest_structure(
    const TriPiCkptTransferManifest *m,
    bool require_hmac,
    char *err_buf,
    size_t err_cap
) {
    if (!m) {
        set_err(err_buf, err_cap, "NULL checkpoint transfer manifest");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    /* 1. Versioned magic check ("TCXT0001" + format_version == 1) */
    if (memcmp(m->magic, TRIPI_CKPT_XFER_MAGIC, TRIPI_CKPT_XFER_MAGIC_LEN) != 0 ||
        m->magic[TRIPI_CKPT_XFER_MAGIC_LEN] != '\0' ||
        m->format_version != TRIPI_CKPT_XFER_VERSION) {
        set_err(err_buf, err_cap, "unsupported manifest magic/version (expected %s v%u)",
                TRIPI_CKPT_XFER_MAGIC, TRIPI_CKPT_XFER_VERSION);
        return TRIPI_CKPT_XFER_ERR_MAGIC_OR_VERSION;
    }

    /* 2. Strictly forbid live device / Vulkan / AIPU / VPU pointer migration */
    if ((m->flags & TRIPI_CKPT_FLAG_FORBIDDEN_DEVICE_MASK) != 0u) {
        set_err(err_buf, err_cap,
                "live device/GPU/NPU/VPU pointer flags (0x%08x) are strictly forbidden",
                m->flags & TRIPI_CKPT_FLAG_FORBIDDEN_DEVICE_MASK);
        return TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN;
    }

    /* 3. Reject unknown flag bits fail-closed */
    if ((m->flags & ~TRIPI_CKPT_FLAG_ALLOWED_MASK) != 0u) {
        set_err(err_buf, err_cap, "unrecognized manifest flags 0x%08x",
                m->flags & ~TRIPI_CKPT_FLAG_ALLOWED_MASK);
        return TRIPI_CKPT_XFER_ERR_UNKNOWN_FLAGS;
    }

    /* 4. Fail-closed whenever state is incomplete */
    if (!m->state_complete) {
        set_err(err_buf, err_cap, "checkpoint state_complete is false (cross-board transfer disabled)");
        return TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE;
    }

    /* 5. Required cryptographic hashes */
    if (!is_valid_hex64(m->model_sha256) ||
        !is_valid_hex64(m->tokenizer_sha256) ||
        !is_valid_hex64(m->adapter_sha256) ||
        !is_valid_hex64(m->prefix_tokens_sha256) ||
        !is_valid_hex64(m->aux_state_sha256) ||
        !is_valid_hex64(m->recurrent_state_sha256) ||
        !is_valid_hex64(m->payload_sha256)) {
        set_err(err_buf, err_cap, "malformed or non-lowercase 64-hex SHA-256 digest in manifest");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if (require_hmac && !is_valid_hex64(m->hmac_sha256)) {
        set_err(err_buf, err_cap, "missing or malformed manifest HMAC-SHA256 tag");
        return TRIPI_CKPT_XFER_ERR_AUTH_FAILED;
    }

    /* 6. KV layout identity sanity */
    if (m->kv_layout.magic != TRIPI_KV_CKPT_MAGIC ||
        m->kv_layout.layout_version != TRIPI_KV_PROFILE_LAYOUT_VERSION ||
        !is_valid_hex64(m->kv_layout.layout_digest)) {
        set_err(err_buf, err_cap, "invalid TriPiKvProfileIdentity header in manifest");
        return TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH;
    }
    if (m->n_tokens == 0u || m->n_tokens > m->kv_layout.tmax ||
        m->n_tokens != m->kv_layout.saved_tokens) {
        set_err(err_buf, err_cap,
                "invalid token position n_tokens=%u (saved=%u, tmax=%u)",
                m->n_tokens, m->kv_layout.saved_tokens, m->kv_layout.tmax);
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    /* 7. Auxiliary / recurrent state flag-size consistency */
    if ((m->flags & TRIPI_CKPT_FLAG_HAS_AUX_STATE) != 0u && m->aux_state_bytes == 0u) {
        set_err(err_buf, err_cap, "HAS_AUX_STATE flag set but aux_state_bytes == 0");
        return TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE;
    }
    if ((m->flags & TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE) != 0u && m->recurrent_state_bytes == 0u) {
        set_err(err_buf, err_cap, "HAS_RECURRENT_STATE flag set but recurrent_state_bytes == 0");
        return TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE;
    }
    if ((m->flags & TRIPI_CKPT_FLAG_HAS_AUX_STATE) == 0u && m->aux_state_bytes > 0u) {
        set_err(err_buf, err_cap, "aux_state_bytes > 0 without HAS_AUX_STATE flag");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if ((m->flags & TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE) == 0u && m->recurrent_state_bytes > 0u) {
        set_err(err_buf, err_cap, "recurrent_state_bytes > 0 without HAS_RECURRENT_STATE flag");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    uint64_t tmp_sum = 0u, total_sum = 0u;
    if (m->kv_payload_bytes == 0u ||
        !checked_add_u64(m->kv_payload_bytes, m->aux_state_bytes, &tmp_sum) ||
        !checked_add_u64(tmp_sum, m->recurrent_state_bytes, &total_sum) ||
        total_sum == 0u) {
        set_err(err_buf, err_cap, "invalid or overflowing payload byte sizes");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    /* 8. Provenance, tenant & generation fields */
    if (!is_safe_ascii_id(m->tenant_id, sizeof(m->tenant_id), true, NULL)) {
        set_err(err_buf, err_cap, "invalid characters in tenant_id");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if (!is_safe_ascii_id(m->source_peer_id, sizeof(m->source_peer_id), false, NULL)) {
        set_err(err_buf, err_cap, "missing or invalid source_peer_id");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if (m->generation == 0u) {
        set_err(err_buf, err_cap, "manifest generation must be >= 1");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    return TRIPI_CKPT_XFER_OK;
}

/*
 * Computes canonical SHA-256 pre-hash of all authenticated header fields + payload_sha256,
 * then authenticates that canonical transcript with HMAC-SHA256(peer_secret, transcript).
 */
static int compute_manifest_hmac_hex(
    const TriPiCkptTransferManifest *m,
    const uint8_t *peer_secret,
    size_t secret_len,
    char out_hex[TRIPI_SHA256_HEX]
) {
    if (!m || !peer_secret || secret_len < TRIPI_CKPT_XFER_MIN_SECRET_BYTES || !out_hex) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    TriPiSha256 h;
    tripi_sha256_init(&h);
    static const char domain[] = "tripi.ckpt.xfer.canonical.v1";
    tripi_sha256_update(&h, domain, sizeof(domain)); /* includes NUL delimiter */

    tripi_sha256_update(&h, m->magic, TRIPI_CKPT_XFER_MAGIC_LEN);
    sha256_feed_u32_le(&h, m->format_version);
    sha256_feed_u32_le(&h, m->flags);
    sha256_feed_u8(&h, m->state_complete ? 1u : 0u);

    tripi_sha256_update(&h, m->model_sha256, 64u);
    tripi_sha256_update(&h, m->tokenizer_sha256, 64u);
    tripi_sha256_update(&h, m->adapter_sha256, 64u);

    sha256_feed_u32_le(&h, m->kv_layout.magic);
    sha256_feed_u32_le(&h, m->kv_layout.layout_version);
    sha256_feed_u32_le(&h, (uint32_t)m->kv_layout.codec);
    sha256_feed_u32_le(&h, m->kv_layout.tmax);
    sha256_feed_u32_le(&h, m->kv_layout.swa_window);
    sha256_feed_u32_le(&h, m->kv_layout.sink_tokens);
    sha256_feed_u32_le(&h, m->kv_layout.recent_bf16_cap);
    sha256_feed_u32_le(&h, m->kv_layout.layout_flags);
    sha256_feed_u32_le(&h, m->kv_layout.n_layers);
    sha256_feed_u32_le(&h, m->kv_layout.n_swa_layers);
    sha256_feed_u32_le(&h, m->kv_layout.kv_heads);
    sha256_feed_u32_le(&h, m->kv_layout.head_dim);
    sha256_feed_u32_le(&h, m->kv_layout.fixed_graph_flags);
    sha256_feed_u32_le(&h, m->kv_layout.saved_tokens);
    tripi_sha256_update(&h, m->kv_layout.layout_digest, 64u);

    sha256_feed_u32_le(&h, m->n_tokens);
    tripi_sha256_update(&h, m->prefix_tokens_sha256, 64u);

    tripi_sha256_update(&h, m->aux_state_sha256, 64u);
    tripi_sha256_update(&h, m->recurrent_state_sha256, 64u);
    sha256_feed_u64_le(&h, m->kv_payload_bytes);
    sha256_feed_u64_le(&h, m->aux_state_bytes);
    sha256_feed_u64_le(&h, m->recurrent_state_bytes);
    tripi_sha256_update(&h, m->payload_sha256, 64u);

    sha256_feed_len_str(&h, m->tenant_id, sizeof(m->tenant_id));
    sha256_feed_len_str(&h, m->source_peer_id, sizeof(m->source_peer_id));
    sha256_feed_u64_le(&h, m->created_unix_ms);
    sha256_feed_u64_le(&h, m->generation);
    sha256_feed_u64_le(&h, m->page_id);

    uint8_t transcript_digest[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&h, transcript_digest);

    int rc = tripi_ckpt_hmac_sha256_hex(peer_secret, secret_len,
                                        transcript_digest, sizeof(transcript_digest),
                                        out_hex);
    secure_zero(transcript_digest, sizeof(transcript_digest));
    return rc;
}

/* ---- Peer Signing & Verification ---- */

int tripi_ckpt_transfer_sign(
    TriPiCkptTransferManifest *m,
    const uint8_t *peer_secret,
    size_t secret_len,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    int rc = validate_manifest_structure(m, false, err_buf, err_cap);
    if (rc != TRIPI_CKPT_XFER_OK) return rc;

    if (!peer_secret || secret_len < TRIPI_CKPT_XFER_MIN_SECRET_BYTES) {
        set_err(err_buf, err_cap, "peer_secret must be at least %u bytes",
                TRIPI_CKPT_XFER_MIN_SECRET_BYTES);
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    return compute_manifest_hmac_hex(m, peer_secret, secret_len, m->hmac_sha256);
}

int tripi_ckpt_transfer_verify(
    const TriPiCkptTransferManifest *m,
    const uint8_t *peer_secret,
    size_t secret_len,
    const TriPiCkptTransferExpect *expect,
    const void *payload_data,
    size_t payload_len,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    /* 1. Structural, magic/version, device-pointer, and state-complete checks first */
    int rc = validate_manifest_structure(m, true, err_buf, err_cap);
    if (rc != TRIPI_CKPT_XFER_OK) return rc;

    if (!peer_secret || secret_len < TRIPI_CKPT_XFER_MIN_SECRET_BYTES) {
        set_err(err_buf, err_cap, "peer_secret must be at least %u bytes",
                TRIPI_CKPT_XFER_MIN_SECRET_BYTES);
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    /* 2. Constant-time HMAC-SHA256 peer authentication before trusting metadata */
    char expected_hmac[TRIPI_SHA256_HEX];
    rc = compute_manifest_hmac_hex(m, peer_secret, secret_len, expected_hmac);
    if (rc != TRIPI_CKPT_XFER_OK) {
        set_err(err_buf, err_cap, "failed to compute peer HMAC-SHA256");
        return rc;
    }
    bool auth_ok = tripi_ckpt_ct_eq(m->hmac_sha256, expected_hmac, 64u);
    secure_zero(expected_hmac, sizeof(expected_hmac));
    if (!auth_ok) {
        set_err(err_buf, err_cap, "HMAC-SHA256 authentication failed (tampered header or forged peer)");
        return TRIPI_CKPT_XFER_ERR_AUTH_FAILED;
    }

    /* 3. Optional full payload byte-length and SHA-256 verification */
    if (payload_data || payload_len > 0u) {
        if (!payload_data) {
            set_err(err_buf, err_cap, "NULL payload_data with nonzero payload_len");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        uint64_t expected_total = m->kv_payload_bytes + m->aux_state_bytes + m->recurrent_state_bytes;
        if ((uint64_t)payload_len != expected_total) {
            set_err(err_buf, err_cap, "payload length %zu != manifest declared %llu",
                    payload_len, (unsigned long long)expected_total);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_HASH_MISMATCH;
        }
        char actual_payload_hex[TRIPI_SHA256_HEX];
        tripi_sha256_bytes_hex(payload_data, payload_len, actual_payload_hex);
        if (!tripi_ckpt_ct_eq(actual_payload_hex, m->payload_sha256, 64u)) {
            set_err(err_buf, err_cap, "payload SHA-256 mismatch");
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_HASH_MISMATCH;
        }
    }

    if (!expect) {
        return TRIPI_CKPT_XFER_OK;
    }

    /* 4. Peer provenance check */
    if (expect->expected_source_peer_id && expect->expected_source_peer_id[0] != '\0') {
        if (!ct_cstr_eq(m->source_peer_id, sizeof(m->source_peer_id),
                        expect->expected_source_peer_id, TRIPI_CKPT_XFER_PEER_ID_MAX)) {
            set_err(err_buf, err_cap, "source_peer_id '%s' is not the expected peer",
                    m->source_peer_id);
            return TRIPI_CKPT_XFER_ERR_PEER_UNTRUSTED;
        }
    }

    /* 5. Tenant isolation check */
    if (expect->require_tenant_match) {
        const char *exp_tenant = expect->expected_tenant_id ? expect->expected_tenant_id : "";
        if (!ct_cstr_eq(m->tenant_id, sizeof(m->tenant_id),
                        exp_tenant, TRIPI_CKPT_XFER_TENANT_MAX)) {
            set_err(err_buf, err_cap, "tenant scope mismatch");
            return TRIPI_CKPT_XFER_ERR_TENANT_MISMATCH;
        }
    }

    /* 6. Generation & timestamp freshness check */
    if (expect->min_generation > 0u && m->generation < expect->min_generation) {
        set_err(err_buf, err_cap, "stale checkpoint generation %llu < minimum %llu",
                (unsigned long long)m->generation,
                (unsigned long long)expect->min_generation);
        return TRIPI_CKPT_XFER_ERR_STALE_GENERATION;
    }
    if (expect->max_age_ms > 0u) {
        if (expect->now_unix_ms >= m->created_unix_ms &&
            (expect->now_unix_ms - m->created_unix_ms) > expect->max_age_ms) {
            set_err(err_buf, err_cap, "stale checkpoint age %llu ms > max %llu ms",
                    (unsigned long long)(expect->now_unix_ms - m->created_unix_ms),
                    (unsigned long long)expect->max_age_ms);
            return TRIPI_CKPT_XFER_ERR_STALE_GENERATION;
        }
    }
    if (expect->max_future_skew_ms > 0u) {
        if (m->created_unix_ms > expect->now_unix_ms &&
            (m->created_unix_ms - expect->now_unix_ms) > expect->max_future_skew_ms) {
            set_err(err_buf, err_cap, "checkpoint timestamp skewed %llu ms in future",
                    (unsigned long long)(m->created_unix_ms - expect->now_unix_ms));
            return TRIPI_CKPT_XFER_ERR_STALE_GENERATION;
        }
    }

    /* 7. Exact model, tokenizer, and adapter composition identity checks */
    if (expect->expected_model_sha256) {
        if (!is_valid_hex64(expect->expected_model_sha256)) {
            set_err(err_buf, err_cap, "expected_model_sha256 is malformed");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        if (!tripi_ckpt_ct_eq(m->model_sha256, expect->expected_model_sha256, 64u)) {
            set_err(err_buf, err_cap, "model SHA-256 mismatch");
            return TRIPI_CKPT_XFER_ERR_MODEL_MISMATCH;
        }
    }
    if (expect->expected_tokenizer_sha256) {
        if (!is_valid_hex64(expect->expected_tokenizer_sha256)) {
            set_err(err_buf, err_cap, "expected_tokenizer_sha256 is malformed");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        if (!tripi_ckpt_ct_eq(m->tokenizer_sha256, expect->expected_tokenizer_sha256, 64u)) {
            set_err(err_buf, err_cap, "tokenizer SHA-256 mismatch");
            return TRIPI_CKPT_XFER_ERR_TOKENIZER_MISMATCH;
        }
    }
    if (expect->expected_adapter_sha256) {
        if (!is_valid_hex64(expect->expected_adapter_sha256)) {
            set_err(err_buf, err_cap, "expected_adapter_sha256 is malformed");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        if (!tripi_ckpt_ct_eq(m->adapter_sha256, expect->expected_adapter_sha256, 64u)) {
            set_err(err_buf, err_cap, "adapter composition SHA-256 mismatch");
            return TRIPI_CKPT_XFER_ERR_ADAPTER_MISMATCH;
        }
    }

    /* 8. KV layout/precision/window/sink compatibility via tripi_kv_profile.h */
    if (expect->dst_alloc || expect->dst_profile) {
        if (!expect->dst_alloc || !expect->dst_profile) {
            set_err(err_buf, err_cap, "dst_alloc and dst_profile must both be provided");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        if (!tripi_kv_profile_ckpt_compatible(expect->dst_alloc, expect->dst_profile,
                                              &m->kv_layout, err_buf, err_cap)) {
            return TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH;
        }
        /* Fail-closed if target architecture requires recurrent state absent from checkpoint */
        if (expect->dst_alloc->recurrent_state_bytes > 0u) {
            if ((m->flags & TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE) == 0u ||
                m->recurrent_state_bytes != (uint64_t)expect->dst_alloc->recurrent_state_bytes) {
                set_err(err_buf, err_cap,
                        "destination requires %zu recurrent_state_bytes; checkpoint has %llu (incomplete)",
                        expect->dst_alloc->recurrent_state_bytes,
                        (unsigned long long)m->recurrent_state_bytes);
                return TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE;
            }
        }
    }

    /* 9. Exact token prefix & position check */
    if (expect->expected_n_tokens > 0u && m->n_tokens != expect->expected_n_tokens) {
        set_err(err_buf, err_cap, "prefix n_tokens %u != expected %u",
                m->n_tokens, expect->expected_n_tokens);
        return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
    }
    if (expect->expected_prefix_tokens) {
        if (expect->expected_n_tokens == 0u) {
            set_err(err_buf, err_cap, "expected_prefix_tokens provided with expected_n_tokens == 0");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        char exp_tok_hex[TRIPI_SHA256_HEX];
        rc = tripi_ckpt_transfer_hash_tokens(expect->expected_prefix_tokens,
                                             expect->expected_n_tokens, exp_tok_hex);
        if (rc != TRIPI_CKPT_XFER_OK) return rc;
        if (!tripi_ckpt_ct_eq(m->prefix_tokens_sha256, exp_tok_hex, 64u)) {
            set_err(err_buf, err_cap, "exact token prefix SHA-256 mismatch");
            return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
        }
    } else if (expect->expected_prefix_tokens_sha256) {
        if (!is_valid_hex64(expect->expected_prefix_tokens_sha256)) {
            set_err(err_buf, err_cap, "expected_prefix_tokens_sha256 is malformed");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        if (!tripi_ckpt_ct_eq(m->prefix_tokens_sha256, expect->expected_prefix_tokens_sha256, 64u)) {
            set_err(err_buf, err_cap, "prefix_tokens_sha256 mismatch");
            return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
        }
    }

    /* 10. Auxiliary / recurrent state digest checks */
    if (expect->expected_aux_state_sha256) {
        if (!is_valid_hex64(expect->expected_aux_state_sha256)) {
            set_err(err_buf, err_cap, "expected_aux_state_sha256 is malformed");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        if (!tripi_ckpt_ct_eq(m->aux_state_sha256, expect->expected_aux_state_sha256, 64u)) {
            set_err(err_buf, err_cap, "auxiliary state SHA-256 mismatch");
            return TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH;
        }
    }
    if (expect->expected_recurrent_state_sha256) {
        if (!is_valid_hex64(expect->expected_recurrent_state_sha256)) {
            set_err(err_buf, err_cap, "expected_recurrent_state_sha256 is malformed");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        if (!tripi_ckpt_ct_eq(m->recurrent_state_sha256, expect->expected_recurrent_state_sha256, 64u)) {
            set_err(err_buf, err_cap, "recurrent state SHA-256 mismatch");
            return TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH;
        }
    }

    return TRIPI_CKPT_XFER_OK;
}

/* ---- Strict JSON Serialization & Deserialization (using tripi_json.h) ---- */

int tripi_ckpt_transfer_to_json(
    const TriPiCkptTransferManifest *m,
    char *out_buf,
    size_t out_cap,
    size_t *out_len,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_len) *out_len = 0u;
    int rc = validate_manifest_structure(m, true, err_buf, err_cap);
    if (rc != TRIPI_CKPT_XFER_OK) return rc;

    const char *codec_name = tripi_kv_codec_name(m->kv_layout.codec);
    if (strcmp(codec_name, "unknown") == 0) {
        set_err(err_buf, err_cap, "unknown kv_layout codec %d", (int)m->kv_layout.codec);
        return TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 2048u);
    if (!jb.buf) {
        set_err(err_buf, err_cap, "out of memory serializing manifest JSON");
        return TRIPI_CKPT_XFER_ERR_OOM;
    }

    tripi_jb_puts(&jb, "{\"magic\":");
    tripi_jb_cstr(&jb, m->magic);
    tripi_jb_printf(&jb, ",\"format_version\":%u", m->format_version);
    tripi_jb_printf(&jb, ",\"flags\":%u", m->flags);
    tripi_jb_printf(&jb, ",\"state_complete\":%s", m->state_complete ? "true" : "false");
    tripi_jb_puts(&jb, ",\"model_sha256\":");
    tripi_jb_cstr(&jb, m->model_sha256);
    tripi_jb_puts(&jb, ",\"tokenizer_sha256\":");
    tripi_jb_cstr(&jb, m->tokenizer_sha256);
    tripi_jb_puts(&jb, ",\"adapter_sha256\":");
    tripi_jb_cstr(&jb, m->adapter_sha256);

    tripi_jb_puts(&jb, ",\"kv_layout\":{\"magic\":");
    tripi_jb_printf(&jb, "%u,\"layout_version\":%u,\"codec\":",
                    m->kv_layout.magic, m->kv_layout.layout_version);
    tripi_jb_cstr(&jb, codec_name);
    tripi_jb_printf(&jb,
                    ",\"tmax\":%u,\"swa_window\":%u,\"sink_tokens\":%u"
                    ",\"recent_bf16_cap\":%u,\"layout_flags\":%u"
                    ",\"n_layers\":%u,\"n_swa_layers\":%u"
                    ",\"kv_heads\":%u,\"head_dim\":%u"
                    ",\"fixed_graph_flags\":%u,\"saved_tokens\":%u"
                    ",\"layout_digest\":",
                    m->kv_layout.tmax, m->kv_layout.swa_window, m->kv_layout.sink_tokens,
                    m->kv_layout.recent_bf16_cap, m->kv_layout.layout_flags,
                    m->kv_layout.n_layers, m->kv_layout.n_swa_layers,
                    m->kv_layout.kv_heads, m->kv_layout.head_dim,
                    m->kv_layout.fixed_graph_flags, m->kv_layout.saved_tokens);
    tripi_jb_cstr(&jb, m->kv_layout.layout_digest);
    tripi_jb_putc(&jb, '}');

    tripi_jb_printf(&jb, ",\"n_tokens\":%u,\"prefix_tokens_sha256\":", m->n_tokens);
    tripi_jb_cstr(&jb, m->prefix_tokens_sha256);
    tripi_jb_puts(&jb, ",\"aux_state_sha256\":");
    tripi_jb_cstr(&jb, m->aux_state_sha256);
    tripi_jb_puts(&jb, ",\"recurrent_state_sha256\":");
    tripi_jb_cstr(&jb, m->recurrent_state_sha256);
    tripi_jb_printf(&jb, ",\"kv_payload_bytes\":%llu,\"aux_state_bytes\":%llu,\"recurrent_state_bytes\":%llu",
                    (unsigned long long)m->kv_payload_bytes,
                    (unsigned long long)m->aux_state_bytes,
                    (unsigned long long)m->recurrent_state_bytes);
    tripi_jb_puts(&jb, ",\"payload_sha256\":");
    tripi_jb_cstr(&jb, m->payload_sha256);
    tripi_jb_puts(&jb, ",\"tenant_id\":");
    tripi_jb_cstr(&jb, m->tenant_id);
    tripi_jb_puts(&jb, ",\"source_peer_id\":");
    tripi_jb_cstr(&jb, m->source_peer_id);
    tripi_jb_printf(&jb, ",\"created_unix_ms\":%llu,\"generation\":%llu,\"page_id\":%llu",
                    (unsigned long long)m->created_unix_ms,
                    (unsigned long long)m->generation,
                    (unsigned long long)m->page_id);
    tripi_jb_puts(&jb, ",\"hmac_sha256\":");
    tripi_jb_cstr(&jb, m->hmac_sha256);
    tripi_jb_putc(&jb, '}');

    if (!jb.buf) {
        set_err(err_buf, err_cap, "out of memory building manifest JSON");
        return TRIPI_CKPT_XFER_ERR_OOM;
    }

    if (out_len) *out_len = jb.len;
    if (!out_buf || out_cap < jb.len + 1u) {
        tripi_jb_free(&jb);
        set_err(err_buf, err_cap, "output buffer too small (need %zu bytes)", jb.len + 1u);
        return TRIPI_CKPT_XFER_ERR_BUFFER_TOO_SMALL;
    }

    memcpy(out_buf, jb.buf, jb.len + 1u);
    tripi_jb_free(&jb);
    return TRIPI_CKPT_XFER_OK;
}

static bool key_in_list(const char *k, const char *const *allowed, size_t n_allowed) {
    for (size_t i = 0u; i < n_allowed; i++) {
        if (strcmp(k, allowed[i]) == 0) return true;
    }
    return false;
}

static bool json_req_u32(const TriPiJson *obj, const char *key, uint32_t *out) {
    const TriPiJson *v = tripi_json_get(obj, key);
    uint64_t u = 0u;
    if (!v || !tripi_json_as_u64_exact(v, &u) || u > UINT32_MAX) return false;
    *out = (uint32_t)u;
    return true;
}

static bool json_req_u64(const TriPiJson *obj, const char *key, uint64_t *out) {
    const TriPiJson *v = tripi_json_get(obj, key);
    return v && tripi_json_as_u64_exact(v, out);
}

static bool json_req_bool(const TriPiJson *obj, const char *key, bool *out) {
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v || v->type != TRIPI_JSON_BOOL) return false;
    *out = v->v.b;
    return true;
}

static bool json_req_str(const TriPiJson *obj, const char *key, char *dst, size_t cap) {
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v || v->type != TRIPI_JSON_STRING || !v->v.str.s) return false;
    if (tripi_json_str_has_nul(v) || v->v.str.len >= cap) return false;
    memcpy(dst, v->v.str.s, v->v.str.len);
    dst[v->v.str.len] = '\0';
    return true;
}

static bool is_forbidden_device_key(const char *k) {
    return strcmp(k, "live_device_ptr") == 0 ||
           strcmp(k, "device_ptr") == 0 ||
           strcmp(k, "vulkan_handle") == 0 ||
           strcmp(k, "aipu_handle") == 0 ||
           strcmp(k, "vpu_handle") == 0;
}

int tripi_ckpt_transfer_from_json(
    const char *json,
    size_t json_len,
    TriPiCkptTransferManifest *out_m,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!json || json_len == 0u || !out_m) {
        set_err(err_buf, err_cap, "NULL or empty JSON manifest input");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if (json_len > TRIPI_CKPT_XFER_MAX_JSON_BYTES) {
        set_err(err_buf, err_cap, "manifest JSON exceeds %u-byte limit",
                TRIPI_CKPT_XFER_MAX_JSON_BYTES);
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    memset(out_m, 0, sizeof(*out_m));

    TriPiJson *root = tripi_json_parse_ex(json, json_len, TRIPI_JSON_PARSE_STRICT,
                                          err_buf, err_cap);
    if (!root) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if (root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "manifest JSON root must be an object");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    static const char *const k_root_keys[] = {
        "magic", "format_version", "flags", "state_complete",
        "model_sha256", "tokenizer_sha256", "adapter_sha256",
        "kv_layout", "n_tokens", "prefix_tokens_sha256",
        "aux_state_sha256", "recurrent_state_sha256",
        "kv_payload_bytes", "aux_state_bytes", "recurrent_state_bytes",
        "payload_sha256", "tenant_id", "source_peer_id",
        "created_unix_ms", "generation", "page_id", "hmac_sha256"
    };
    for (size_t i = 0u; i < root->v.obj.len; i++) {
        const char *k = root->v.obj.keys[i];
        if (is_forbidden_device_key(k)) {
            set_err(err_buf, err_cap, "forbidden live device pointer field '%s' in manifest", k);
            tripi_json_free(root);
            return TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN;
        }
        if (!key_in_list(k, k_root_keys, sizeof(k_root_keys) / sizeof(k_root_keys[0]))) {
            set_err(err_buf, err_cap, "unknown field '%s' in manifest JSON", k);
            tripi_json_free(root);
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
    }

    if (!json_req_str(root, "magic", out_m->magic, sizeof(out_m->magic)) ||
        !json_req_u32(root, "format_version", &out_m->format_version)) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "missing or invalid magic/format_version");
        return TRIPI_CKPT_XFER_ERR_MAGIC_OR_VERSION;
    }
    if (strcmp(out_m->magic, TRIPI_CKPT_XFER_MAGIC) != 0 ||
        out_m->format_version != TRIPI_CKPT_XFER_VERSION) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "unsupported manifest magic/version");
        return TRIPI_CKPT_XFER_ERR_MAGIC_OR_VERSION;
    }

    if (!json_req_u32(root, "flags", &out_m->flags)) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "missing or invalid flags");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if ((out_m->flags & TRIPI_CKPT_FLAG_FORBIDDEN_DEVICE_MASK) != 0u) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "forbidden device pointer flag in manifest JSON");
        return TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN;
    }

    if (!json_req_bool(root, "state_complete", &out_m->state_complete)) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "missing or invalid state_complete boolean");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if (!out_m->state_complete) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "checkpoint state_complete is false");
        return TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE;
    }

    if (!json_req_str(root, "model_sha256", out_m->model_sha256, sizeof(out_m->model_sha256)) ||
        !json_req_str(root, "tokenizer_sha256", out_m->tokenizer_sha256, sizeof(out_m->tokenizer_sha256)) ||
        !json_req_str(root, "adapter_sha256", out_m->adapter_sha256, sizeof(out_m->adapter_sha256)) ||
        !json_req_u32(root, "n_tokens", &out_m->n_tokens) ||
        !json_req_str(root, "prefix_tokens_sha256", out_m->prefix_tokens_sha256, sizeof(out_m->prefix_tokens_sha256)) ||
        !json_req_str(root, "aux_state_sha256", out_m->aux_state_sha256, sizeof(out_m->aux_state_sha256)) ||
        !json_req_str(root, "recurrent_state_sha256", out_m->recurrent_state_sha256, sizeof(out_m->recurrent_state_sha256)) ||
        !json_req_u64(root, "kv_payload_bytes", &out_m->kv_payload_bytes) ||
        !json_req_u64(root, "aux_state_bytes", &out_m->aux_state_bytes) ||
        !json_req_u64(root, "recurrent_state_bytes", &out_m->recurrent_state_bytes) ||
        !json_req_str(root, "payload_sha256", out_m->payload_sha256, sizeof(out_m->payload_sha256)) ||
        !json_req_str(root, "tenant_id", out_m->tenant_id, sizeof(out_m->tenant_id)) ||
        !json_req_str(root, "source_peer_id", out_m->source_peer_id, sizeof(out_m->source_peer_id)) ||
        !json_req_u64(root, "created_unix_ms", &out_m->created_unix_ms) ||
        !json_req_u64(root, "generation", &out_m->generation) ||
        !json_req_u64(root, "page_id", &out_m->page_id) ||
        !json_req_str(root, "hmac_sha256", out_m->hmac_sha256, sizeof(out_m->hmac_sha256))) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "missing or invalid required top-level manifest field");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    const TriPiJson *kv = tripi_json_get(root, "kv_layout");
    if (!kv || kv->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "missing or invalid kv_layout object");
        return TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH;
    }

    static const char *const k_kv_keys[] = {
        "magic", "layout_version", "codec", "tmax", "swa_window", "sink_tokens",
        "recent_bf16_cap", "layout_flags", "n_layers", "n_swa_layers",
        "kv_heads", "head_dim", "fixed_graph_flags", "saved_tokens", "layout_digest"
    };
    for (size_t i = 0u; i < kv->v.obj.len; i++) {
        const char *k = kv->v.obj.keys[i];
        if (is_forbidden_device_key(k)) {
            set_err(err_buf, err_cap, "forbidden device pointer key '%s' in kv_layout", k);
            tripi_json_free(root);
            return TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN;
        }
        if (!key_in_list(k, k_kv_keys, sizeof(k_kv_keys) / sizeof(k_kv_keys[0]))) {
            set_err(err_buf, err_cap, "unknown field '%s' in kv_layout", k);
            tripi_json_free(root);
            return TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH;
        }
    }

    char codec_str[32];
    if (!json_req_u32(kv, "magic", &out_m->kv_layout.magic) ||
        !json_req_u32(kv, "layout_version", &out_m->kv_layout.layout_version) ||
        !json_req_str(kv, "codec", codec_str, sizeof(codec_str)) ||
        tripi_kv_codec_parse(codec_str, &out_m->kv_layout.codec) != TRIPI_KV_OK ||
        !json_req_u32(kv, "tmax", &out_m->kv_layout.tmax) ||
        !json_req_u32(kv, "swa_window", &out_m->kv_layout.swa_window) ||
        !json_req_u32(kv, "sink_tokens", &out_m->kv_layout.sink_tokens) ||
        !json_req_u32(kv, "recent_bf16_cap", &out_m->kv_layout.recent_bf16_cap) ||
        !json_req_u32(kv, "layout_flags", &out_m->kv_layout.layout_flags) ||
        !json_req_u32(kv, "n_layers", &out_m->kv_layout.n_layers) ||
        !json_req_u32(kv, "n_swa_layers", &out_m->kv_layout.n_swa_layers) ||
        !json_req_u32(kv, "kv_heads", &out_m->kv_layout.kv_heads) ||
        !json_req_u32(kv, "head_dim", &out_m->kv_layout.head_dim) ||
        !json_req_u32(kv, "fixed_graph_flags", &out_m->kv_layout.fixed_graph_flags) ||
        !json_req_u32(kv, "saved_tokens", &out_m->kv_layout.saved_tokens) ||
        !json_req_str(kv, "layout_digest", out_m->kv_layout.layout_digest, sizeof(out_m->kv_layout.layout_digest))) {
        tripi_json_free(root);
        set_err(err_buf, err_cap, "missing or invalid kv_layout field");
        return TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH;
    }

    tripi_json_free(root);
    return validate_manifest_structure(out_m, true, err_buf, err_cap);
}

/* ---- Transfer-vs-Recompute Economics Calculator ---- */

int tripi_ckpt_transfer_eval_economics(
    const TriPiCkptEconomicsInput *in,
    TriPiCkptEconomicsResult *out,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!in || !out) {
        set_err(err_buf, err_cap, "NULL economics input or output");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    memset(out, 0, sizeof(*out));

    if (in->prefix_tokens == 0u ||
        !isfinite(in->link_bandwidth_mbps) || in->link_bandwidth_mbps <= 0.0 ||
        !isfinite(in->rtt_handshake_ms) || in->rtt_handshake_ms < 0.0 ||
        !isfinite(in->serdes_ms) || in->serdes_ms < 0.0 ||
        !isfinite(in->target_prefill_tps) || in->target_prefill_tps <= 0.0 ||
        !isfinite(in->local_prefill_overhead_ms) || in->local_prefill_overhead_ms < 0.0 ||
        !isfinite(in->bytes_per_token) || in->bytes_per_token < 0.0 ||
        !isfinite(in->transfer_win_margin) || in->transfer_win_margin < 0.0 ||
        in->transfer_win_margin >= 0.95) {
        set_err(err_buf, err_cap, "invalid or non-finite economics input parameters");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    double margin = (in->transfer_win_margin > 0.0) ? in->transfer_win_margin
                                                    : TRIPI_CKPT_XFER_DEFAULT_MARGIN;

    /* Determine effective total bytes and marginal bytes/token. */
    uint64_t total_bytes = 0u;
    double bpt = in->bytes_per_token;
    if (in->kv_bytes > 0u) {
        total_bytes = in->kv_bytes;
        if (bpt <= 0.0) {
            uint64_t variable_bytes = (total_bytes > in->fixed_state_bytes)
                                      ? (total_bytes - in->fixed_state_bytes)
                                      : total_bytes;
            bpt = (double)variable_bytes / (double)in->prefix_tokens;
        }
    } else if (bpt > 0.0) {
        double est = bpt * (double)in->prefix_tokens + (double)in->fixed_state_bytes;
        if (!isfinite(est) || est <= 0.0 || est > (double)UINT64_MAX) {
            set_err(err_buf, err_cap, "estimated checkpoint size overflow");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        total_bytes = (uint64_t)llround(est);
    } else {
        set_err(err_buf, err_cap, "either kv_bytes or bytes_per_token must be > 0");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    /* MB/s = 10^6 bytes/s = 1000 bytes/ms. */
    double bytes_per_ms = in->link_bandwidth_mbps * 1000.0;
    double wire_ms = (double)total_bytes / bytes_per_ms;
    double fixed_wire_ms = (double)in->fixed_state_bytes / bytes_per_ms;
    double total_xfer_ms = in->rtt_handshake_ms + in->serdes_ms + wire_ms;
    double recompute_ms = in->local_prefill_overhead_ms +
                          (1000.0 * (double)in->prefix_tokens) / in->target_prefill_tps;

    /* Marginal per-token time costs (ms/token). */
    double c_recomp_ms_per_tok = 1000.0 / in->target_prefill_tps;
    double c_xfer_ms_per_tok = bpt / bytes_per_ms;
    double fixed_xfer_ms = in->rtt_handshake_ms + in->serdes_ms + fixed_wire_ms;

    out->effective_total_bytes = total_bytes;
    out->effective_bytes_per_token = bpt;
    out->wire_transfer_ms = wire_ms;
    out->total_transfer_ms = total_xfer_ms;
    out->local_recompute_ms = recompute_ms;
    out->time_saved_ms = recompute_ms - total_xfer_ms;
    out->transfer_speedup_ratio = (total_xfer_ms > 0.0) ? (recompute_ms / total_xfer_ms) : 0.0;

    if (c_recomp_ms_per_tok > c_xfer_ms_per_tok) {
        out->can_break_even = true;
        double num = fixed_xfer_ms - in->local_prefill_overhead_ms;
        out->breakeven_prefix_tokens = (num > 0.0) ? (num / (c_recomp_ms_per_tok - c_xfer_ms_per_tok)) : 0.0;
    } else {
        out->can_break_even = false;
        out->breakeven_prefix_tokens = 0.0;
    }

    double eff_recomp_margin = (1.0 - margin) * c_recomp_ms_per_tok;
    if (eff_recomp_margin > c_xfer_ms_per_tok) {
        out->can_break_even_with_margin = true;
        double num_m = fixed_xfer_ms - (1.0 - margin) * in->local_prefill_overhead_ms;
        out->margin_breakeven_tokens = (num_m > 0.0) ? (num_m / (eff_recomp_margin - c_xfer_ms_per_tok)) : 0.0;
    } else {
        out->can_break_even_with_margin = false;
        out->margin_breakeven_tokens = 0.0;
    }

    /*
     * Decision policy (Phase 10 X5):
     *   1. If an independent replica already has this prefix warm -> INDEPENDENT_REPLICA.
     *   2. If checkpoint state is incomplete or KV layout incompatible -> RECOMPUTE_LOCAL
     *      (cross-board KV sharing strictly disabled).
     *   3. If link wire cost per token cannot beat local prefill (or cannot clear margin
     *      asymptotically) -> INDEPENDENT_REPLICA (prefer independent replicas where transfer loses).
     *   4. If transfer beats local recompute by the required win margin -> TRANSFER.
     *   5. Otherwise (short prefix below break-even on a capable link) -> RECOMPUTE_LOCAL.
     */
    if (in->replica_has_warm_prefix) {
        out->decision = TRIPI_CKPT_DECISION_INDEPENDENT_REPLICA;
        out->reason = "warm_replica_locality";
    } else if (!in->state_complete) {
        out->decision = TRIPI_CKPT_DECISION_RECOMPUTE_LOCAL;
        out->reason = "incomplete_state_transfer_disabled";
    } else if (!in->kv_layout_compatible) {
        out->decision = TRIPI_CKPT_DECISION_RECOMPUTE_LOCAL;
        out->reason = "kv_layout_incompatible";
    } else if (!out->can_break_even || !out->can_break_even_with_margin) {
        out->decision = TRIPI_CKPT_DECISION_INDEPENDENT_REPLICA;
        out->reason = "link_slower_than_prefill_use_independent_replicas";
    } else if (total_xfer_ms <= recompute_ms * (1.0 - margin)) {
        out->decision = TRIPI_CKPT_DECISION_TRANSFER;
        out->reason = "transfer_wins_above_breakeven";
    } else {
        out->decision = TRIPI_CKPT_DECISION_RECOMPUTE_LOCAL;
        out->reason = "below_breakeven_recompute_local";
    }

    out->prefer_independent_replicas = (out->decision != TRIPI_CKPT_DECISION_TRANSFER);
    return TRIPI_CKPT_XFER_OK;
}

/* ---- Thread-Safe Generation / Replay Watermark Guard ---- */

typedef struct {
    bool     used;
    char     tenant_id[TRIPI_CKPT_XFER_TENANT_MAX];
    uint64_t page_id;
    uint64_t generation;
    uint64_t access_seq;
} TriPiCkptGenSlot;

struct TriPiCkptGenerationGuard {
    pthread_mutex_t   mu;
    size_t            cap;
    uint64_t          access_clock;
    TriPiCkptGenSlot *slots;
};

TriPiCkptGenerationGuard *tripi_ckpt_gen_guard_create(size_t max_entries) {
    size_t cap = (max_entries == 0u) ? TRIPI_CKPT_XFER_GUARD_DEFAULT_CAP : max_entries;
    if (cap > 65536u) cap = 65536u;

    TriPiCkptGenerationGuard *g = (TriPiCkptGenerationGuard *)calloc(1u, sizeof(*g));
    if (!g) return NULL;
    g->slots = (TriPiCkptGenSlot *)calloc(cap, sizeof(*g->slots));
    if (!g->slots) {
        free(g);
        return NULL;
    }
    if (pthread_mutex_init(&g->mu, NULL) != 0) {
        free(g->slots);
        free(g);
        return NULL;
    }
    g->cap = cap;
    g->access_clock = 0u;
    return g;
}

void tripi_ckpt_gen_guard_destroy(TriPiCkptGenerationGuard *guard) {
    if (!guard) return;
    pthread_mutex_destroy(&guard->mu);
    free(guard->slots);
    free(guard);
}

int tripi_ckpt_gen_guard_check_and_advance(
    TriPiCkptGenerationGuard *guard,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t generation
) {
    if (!guard || generation == 0u) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    const char *tid = tenant_id ? tenant_id : "";
    if (!is_safe_ascii_id(tid, TRIPI_CKPT_XFER_TENANT_MAX, true, NULL)) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    pthread_mutex_lock(&guard->mu);

    size_t free_idx = guard->cap;
    size_t lru_idx = 0u;
    uint64_t lru_seq = UINT64_MAX;

    for (size_t i = 0u; i < guard->cap; i++) {
        TriPiCkptGenSlot *s = &guard->slots[i];
        if (!s->used) {
            if (free_idx == guard->cap) free_idx = i;
            continue;
        }
        if (s->page_id == page_id && strcmp(s->tenant_id, tid) == 0) {
            if (generation <= s->generation) {
                pthread_mutex_unlock(&guard->mu);
                return TRIPI_CKPT_XFER_ERR_STALE_GENERATION;
            }
            s->generation = generation;
            s->access_seq = ++guard->access_clock;
            pthread_mutex_unlock(&guard->mu);
            return TRIPI_CKPT_XFER_OK;
        }
        if (s->access_seq < lru_seq) {
            lru_seq = s->access_seq;
            lru_idx = i;
        }
    }

    size_t target = (free_idx < guard->cap) ? free_idx : lru_idx;
    TriPiCkptGenSlot *dst = &guard->slots[target];
    memset(dst, 0, sizeof(*dst));
    dst->used = true;
    snprintf(dst->tenant_id, sizeof(dst->tenant_id), "%s", tid);
    dst->page_id = page_id;
    dst->generation = generation;
    dst->access_seq = ++guard->access_clock;

    pthread_mutex_unlock(&guard->mu);
    return TRIPI_CKPT_XFER_OK;
}

bool tripi_ckpt_gen_guard_peek(
    TriPiCkptGenerationGuard *guard,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t *out_generation
) {
    if (!guard) return false;
    const char *tid = tenant_id ? tenant_id : "";
    if (!is_safe_ascii_id(tid, TRIPI_CKPT_XFER_TENANT_MAX, true, NULL)) {
        return false;
    }
    pthread_mutex_lock(&guard->mu);
    for (size_t i = 0u; i < guard->cap; i++) {
        const TriPiCkptGenSlot *s = &guard->slots[i];
        if (s->used && s->page_id == page_id && strcmp(s->tenant_id, tid) == 0) {
            if (out_generation) *out_generation = s->generation;
            pthread_mutex_unlock(&guard->mu);
            return true;
        }
    }
    pthread_mutex_unlock(&guard->mu);
    return false;
}
