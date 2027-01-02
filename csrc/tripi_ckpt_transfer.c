/*
 * tripi_ckpt_transfer.c - Versioned Cross-Board Checkpoint Transfer Manifest
 *                         (TCXT0001), Constant-Time HMAC-SHA256 Peer Auth,
 *                         Thread-Safe Generation Replay Guard, and Transfer-vs-
 *                         Recompute Economics Calculator (Phase 10 X5).
 */
#define _POSIX_C_SOURCE 200809L

#include "tripi_ckpt_transfer.h"
#include "tripi_hybrid_cache.h"
#include "tripi_mkkv.h"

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

static bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool checked_add_sz(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return false;
    *out = a + b;
    return true;
}

static bool checked_mul_sz(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static uint16_t rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8));
}

static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t rd_u64_le(const uint8_t *p) {
    uint64_t v = 0u;
    for (int i = 0; i < 8; i++) {
        v |= ((uint64_t)p[i]) << (i * 8);
    }
    return v;
}

static void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void wr_u64_le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    }
}

static bool is_valid_state_format(TriPiCkptStateFormat fmt) {
    return fmt == TRIPI_CKPT_FMT_RAW_KV_V1 ||
           fmt == TRIPI_CKPT_FMT_V4_SNAPSHOT ||
           fmt == TRIPI_CKPT_FMT_MKKV_V2 ||
           fmt == TRIPI_CKPT_FMT_HYBRID_CHSP_V1 ||
           fmt == TRIPI_CKPT_FMT_HYBRID_MHSP_V1;
}

static bool is_valid_kv_format_enum(uint32_t fmt) {
    return fmt <= (uint32_t)TRIPI_KV_K8V4_HAD;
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
        case TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH:        return "state_format_mismatch";
        case TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID:        return "payload_wire_invalid";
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

const char *tripi_ckpt_state_format_name(TriPiCkptStateFormat fmt) {
    switch (fmt) {
        case TRIPI_CKPT_FMT_RAW_KV_V1:      return "raw_kv_v1";
        case TRIPI_CKPT_FMT_V4_SNAPSHOT:    return "v4_snapshot";
        case TRIPI_CKPT_FMT_MKKV_V2:        return "mkkv_v2";
        case TRIPI_CKPT_FMT_HYBRID_CHSP_V1: return "hybrid_chsp_v1";
        case TRIPI_CKPT_FMT_HYBRID_MHSP_V1: return "hybrid_mhsp_v1";
        default:                            return "unknown";
    }
}

int tripi_ckpt_state_format_parse(const char *name, TriPiCkptStateFormat *out_fmt) {
    if (!name || !out_fmt) return TRIPI_CKPT_XFER_ERR_INVALID;
    if (strcmp(name, "raw_kv_v1") == 0)      { *out_fmt = TRIPI_CKPT_FMT_RAW_KV_V1;      return TRIPI_CKPT_XFER_OK; }
    if (strcmp(name, "v4_snapshot") == 0)    { *out_fmt = TRIPI_CKPT_FMT_V4_SNAPSHOT;    return TRIPI_CKPT_XFER_OK; }
    if (strcmp(name, "mkkv_v2") == 0)        { *out_fmt = TRIPI_CKPT_FMT_MKKV_V2;        return TRIPI_CKPT_XFER_OK; }
    if (strcmp(name, "hybrid_chsp_v1") == 0) { *out_fmt = TRIPI_CKPT_FMT_HYBRID_CHSP_V1; return TRIPI_CKPT_XFER_OK; }
    if (strcmp(name, "hybrid_mhsp_v1") == 0) { *out_fmt = TRIPI_CKPT_FMT_HYBRID_MHSP_V1; return TRIPI_CKPT_XFER_OK; }
    return TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH;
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

uint64_t tripi_ckpt_transfer_derive_page_id(
    const char *tenant_id,
    const char *handle_opt,
    const char *prefix_digest_opt,
    const char *payload_sha256_opt
) {
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
    static const char tag[] = "tripi.ckpt.page_id.v1";
    tripi_sha256_update(&ctx, tag, sizeof(tag)); /* includes NUL delimiter */
    const char *tid = (tenant_id && tenant_id[0] != '\0') ? tenant_id : "default";
    sha256_feed_len_str(&ctx, tid, TRIPI_CKPT_XFER_TENANT_MAX);
    if (handle_opt && handle_opt[0] != '\0') {
        sha256_feed_u8(&ctx, (uint8_t)'h');
        sha256_feed_len_str(&ctx, handle_opt, TRIPI_CKPT_XFER_HANDLE_MAX);
    } else if (prefix_digest_opt && prefix_digest_opt[0] != '\0') {
        sha256_feed_u8(&ctx, (uint8_t)'p');
        sha256_feed_len_str(&ctx, prefix_digest_opt, 129u);
    } else if (payload_sha256_opt && payload_sha256_opt[0] != '\0') {
        sha256_feed_u8(&ctx, (uint8_t)'s');
        sha256_feed_len_str(&ctx, payload_sha256_opt, TRIPI_SHA256_HEX);
    } else {
        sha256_feed_u8(&ctx, (uint8_t)'d');
        sha256_feed_u32_le(&ctx, 0u);
    }
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&ctx, dig);
    uint64_t id = rd_u64_le(dig) & 0x001FFFFFFFFFFFFFULL;
    return (id != 0ULL) ? id : 1ULL;
}

int tripi_ckpt_transfer_effective_handle(
    const TriPiCkptTransferManifest *m,
    const char *handle_opt,
    char *out_handle,
    size_t out_cap
) {
    if (!m || !out_handle || out_cap < TRIPI_CKPT_XFER_HANDLE_MAX) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    out_handle[0] = '\0';

    const char *custom = NULL;
    if (handle_opt && handle_opt[0] != '\0') {
        if (!is_safe_ascii_id(handle_opt, TRIPI_CKPT_XFER_HANDLE_MAX, false, NULL)) {
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        if (m->handle[0] != '\0' && strcmp(handle_opt, m->handle) != 0) {
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        custom = handle_opt;
    } else if (m->handle[0] != '\0') {
        if (!is_safe_ascii_id(m->handle, TRIPI_CKPT_XFER_HANDLE_MAX, false, NULL)) {
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
        custom = m->handle;
    }

    if (custom) {
        snprintf(out_handle, out_cap, "%s", custom);
        return TRIPI_CKPT_XFER_OK;
    }

    if (!is_valid_hex64(m->payload_sha256)) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    switch (m->state_format) {
        case TRIPI_CKPT_FMT_MKKV_V2:
            snprintf(out_handle, out_cap, "mkkv_%.32s", m->payload_sha256);
            break;
        case TRIPI_CKPT_FMT_HYBRID_CHSP_V1:
            snprintf(out_handle, out_cap, "chsp_%.24s", m->payload_sha256);
            break;
        case TRIPI_CKPT_FMT_HYBRID_MHSP_V1:
            snprintf(out_handle, out_cap, "mhsp_%.24s", m->payload_sha256);
            break;
        case TRIPI_CKPT_FMT_V4_SNAPSHOT:
            snprintf(out_handle, out_cap, "v4_%.24s", m->payload_sha256);
            break;
        case TRIPI_CKPT_FMT_RAW_KV_V1:
        default:
            snprintf(out_handle, out_cap, "raw_%.24s", m->payload_sha256);
            break;
    }
    return TRIPI_CKPT_XFER_OK;
}

void tripi_ckpt_transfer_manifest_init(TriPiCkptTransferManifest *m) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
    memcpy(m->magic, TRIPI_CKPT_XFER_MAGIC, TRIPI_CKPT_XFER_MAGIC_LEN + 1u);
    m->format_version = TRIPI_CKPT_XFER_VERSION;
    m->flags = TRIPI_CKPT_FLAG_NONE;
    m->state_format = TRIPI_CKPT_FMT_RAW_KV_V1;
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

/* ============================================================================
 * Live State Format Codecs & Validators (v4 Snapshot TV4S, MKKV v2, CHSP/MHSP)
 * ============================================================================ */

TriPiCkptStateFormat tripi_ckpt_transfer_detect_payload_format(
    const void *payload,
    size_t payload_len
) {
    if (!payload || payload_len < 4u) return TRIPI_CKPT_FMT_RAW_KV_V1;
    const uint8_t *b = (const uint8_t *)payload;
    if (memcmp(b, TRIPI_CKPT_V4_SNAP_MAGIC, 4u) == 0) return TRIPI_CKPT_FMT_V4_SNAPSHOT;
    if (memcmp(b, "MKKV", 4u) == 0)                   return TRIPI_CKPT_FMT_MKKV_V2;
    if (memcmp(b, "CHSP", 4u) == 0)                   return TRIPI_CKPT_FMT_HYBRID_CHSP_V1;
    if (memcmp(b, "MHSP", 4u) == 0)                   return TRIPI_CKPT_FMT_HYBRID_MHSP_V1;
    return TRIPI_CKPT_FMT_RAW_KV_V1;
}

int tripi_ckpt_v4_snapshot_encode(
    const TriPiCkptV4SnapshotView *src,
    uint8_t **out_blob,
    size_t *out_len,
    TriPiCkptV4SnapshotSummary *out_summary,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_blob) *out_blob = NULL;
    if (out_len) *out_len = 0u;
    if (out_summary) memset(out_summary, 0, sizeof(*out_summary));

    if (!src || !out_blob || !out_len) {
        set_err(err_buf, err_cap, "TV4S encode: NULL argument");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if (src->position == 0u ||
        src->n_layers == 0u || src->n_layers > TRIPI_CKPT_V4_SNAP_MAX_LAYERS ||
        src->hidden > TRIPI_CKPT_V4_SNAP_MAX_HIDDEN ||
        !is_valid_kv_format_enum((uint32_t)src->k_fmt) ||
        !is_valid_kv_format_enum((uint32_t)src->v_fmt) ||
        !src->layers) {
        set_err(err_buf, err_cap, "TV4S encode: invalid snapshot geometry or NULL layers");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    if (src->last_hidden_bytes > 0u) {
        size_t exp_lh = 0u;
        if (src->hidden == 0u || !checked_mul_sz((size_t)src->hidden, sizeof(float), &exp_lh) ||
            src->last_hidden_bytes != exp_lh || !src->last_hidden) {
            set_err(err_buf, err_cap, "TV4S encode: invalid last_hidden buffer/size");
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
    }

    size_t layer_table_bytes = 0u;
    if (!checked_mul_sz((size_t)src->n_layers, TRIPI_CKPT_V4_SNAP_LAYER_DESC_BYTES, &layer_table_bytes)) {
        set_err(err_buf, err_cap, "TV4S encode: layer table size overflow");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    size_t kv_bytes_total = 0u;
    size_t rec_bytes_total = 0u;
    for (uint32_t l = 0u; l < src->n_layers; l++) {
        const TriPiCkptV4LayerView *lv = &src->layers[l];
        if ((lv->k_bytes > 0u && !lv->k_data) ||
            (lv->v_bytes > 0u && !lv->v_data) ||
            (lv->conv_bytes > 0u && !lv->conv_state) ||
            (lv->gdn_bytes > 0u && !lv->gdn_state)) {
            set_err(err_buf, err_cap, "TV4S encode: layer %u has NULL data with nonzero bytes", l);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        if (!checked_add_sz(kv_bytes_total, lv->k_bytes, &kv_bytes_total) ||
            !checked_add_sz(kv_bytes_total, lv->v_bytes, &kv_bytes_total) ||
            !checked_add_sz(rec_bytes_total, lv->conv_bytes, &rec_bytes_total) ||
            !checked_add_sz(rec_bytes_total, lv->gdn_bytes, &rec_bytes_total)) {
            set_err(err_buf, err_cap, "TV4S encode: layer byte count overflow");
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
    }

    size_t header_and_table = 0u;
    size_t kv_offset = 0u;
    size_t rec_offset = 0u;
    size_t total = 0u;
    if (!checked_add_sz(TRIPI_CKPT_V4_SNAP_HEADER_BYTES, layer_table_bytes, &header_and_table) ||
        !checked_add_sz(header_and_table, src->last_hidden_bytes, &kv_offset) ||
        !checked_add_sz(kv_offset, kv_bytes_total, &rec_offset) ||
        !checked_add_sz(rec_offset, rec_bytes_total, &total) ||
        total > TRIPI_CKPT_V4_SNAP_MAX_BLOB_BYTES) {
        set_err(err_buf, err_cap, "TV4S encode: total blob size overflow or exceeds 256 MiB ceiling");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) {
        set_err(err_buf, err_cap, "TV4S encode: out of memory allocating %zu bytes", total);
        return TRIPI_CKPT_XFER_ERR_OOM;
    }

    uint32_t snap_flags = TRIPI_CKPT_V4_SNAP_FLAG_NONE;
    if (rec_bytes_total > 0u)        snap_flags |= TRIPI_CKPT_V4_SNAP_FLAG_HAS_RECURRENT;
    if (src->last_hidden_bytes > 0u) snap_flags |= TRIPI_CKPT_V4_SNAP_FLAG_HAS_LAST_HIDDEN;

    memcpy(buf + 0u, TRIPI_CKPT_V4_SNAP_MAGIC, TRIPI_CKPT_V4_SNAP_MAGIC_LEN);
    wr_u32_le(buf + 4u,  TRIPI_CKPT_V4_SNAP_VERSION);
    wr_u32_le(buf + 8u,  snap_flags);
    wr_u32_le(buf + 12u, src->position);
    wr_u32_le(buf + 16u, src->n_layers);
    wr_u32_le(buf + 20u, src->hidden);
    wr_u32_le(buf + 24u, (uint32_t)src->k_fmt);
    wr_u32_le(buf + 28u, (uint32_t)src->v_fmt);
    wr_u64_le(buf + 32u, src->rng_state);
    wr_u64_le(buf + 40u, (uint64_t)src->last_hidden_bytes);

    size_t pos = TRIPI_CKPT_V4_SNAP_HEADER_BYTES;
    for (uint32_t l = 0u; l < src->n_layers; l++) {
        const TriPiCkptV4LayerView *lv = &src->layers[l];
        wr_u64_le(buf + pos + 0u,  (uint64_t)lv->k_bytes);
        wr_u64_le(buf + pos + 8u,  (uint64_t)lv->v_bytes);
        wr_u64_le(buf + pos + 16u, (uint64_t)lv->conv_bytes);
        wr_u64_le(buf + pos + 24u, (uint64_t)lv->gdn_bytes);
        pos += TRIPI_CKPT_V4_SNAP_LAYER_DESC_BYTES;
    }

    if (src->last_hidden_bytes > 0u) {
        memcpy(buf + pos, src->last_hidden, src->last_hidden_bytes);
        pos += src->last_hidden_bytes;
    }
    for (uint32_t l = 0u; l < src->n_layers; l++) {
        const TriPiCkptV4LayerView *lv = &src->layers[l];
        if (lv->k_bytes > 0u) {
            memcpy(buf + pos, lv->k_data, lv->k_bytes);
            pos += lv->k_bytes;
        }
        if (lv->v_bytes > 0u) {
            memcpy(buf + pos, lv->v_data, lv->v_bytes);
            pos += lv->v_bytes;
        }
    }
    for (uint32_t l = 0u; l < src->n_layers; l++) {
        const TriPiCkptV4LayerView *lv = &src->layers[l];
        if (lv->conv_bytes > 0u) {
            memcpy(buf + pos, lv->conv_state, lv->conv_bytes);
            pos += lv->conv_bytes;
        }
        if (lv->gdn_bytes > 0u) {
            memcpy(buf + pos, lv->gdn_state, lv->gdn_bytes);
            pos += lv->gdn_bytes;
        }
    }

    if (out_summary) {
        out_summary->version            = TRIPI_CKPT_V4_SNAP_VERSION;
        out_summary->flags              = snap_flags;
        out_summary->position           = src->position;
        out_summary->n_layers           = src->n_layers;
        out_summary->hidden             = src->hidden;
        out_summary->k_fmt              = src->k_fmt;
        out_summary->v_fmt              = src->v_fmt;
        out_summary->rng_state          = src->rng_state;
        out_summary->header_and_kv_bytes = header_and_table + kv_bytes_total;
        out_summary->last_hidden_bytes  = src->last_hidden_bytes;
        out_summary->recurrent_bytes    = rec_bytes_total;
        out_summary->total_bytes        = total;
        out_summary->last_hidden_offset = header_and_table;
        out_summary->kv_offset          = kv_offset;
        out_summary->recurrent_offset   = rec_offset;
    }

    *out_blob = buf;
    *out_len = total;
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_v4_snapshot_parse(
    const uint8_t *blob,
    size_t len,
    TriPiCkptV4SnapshotSummary *out_summary,
    TriPiCkptV4LayerView *out_layers_opt,
    uint32_t max_layers,
    const float **out_last_hidden_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_summary) memset(out_summary, 0, sizeof(*out_summary));
    if (out_last_hidden_opt) *out_last_hidden_opt = NULL;

    if (!blob || len < TRIPI_CKPT_V4_SNAP_HEADER_BYTES) {
        set_err(err_buf, err_cap, "TV4S parse: buffer NULL or shorter than 48-byte header");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    if (len > TRIPI_CKPT_V4_SNAP_MAX_BLOB_BYTES) {
        set_err(err_buf, err_cap, "TV4S parse: blob exceeds 256 MiB ceiling");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    if (memcmp(blob, TRIPI_CKPT_V4_SNAP_MAGIC, TRIPI_CKPT_V4_SNAP_MAGIC_LEN) != 0) {
        set_err(err_buf, err_cap, "TV4S parse: magic mismatch (expected TV4S)");
        return TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH;
    }

    uint32_t version  = rd_u32_le(blob + 4u);
    uint32_t flags    = rd_u32_le(blob + 8u);
    uint32_t position = rd_u32_le(blob + 12u);
    uint32_t n_layers = rd_u32_le(blob + 16u);
    uint32_t hidden   = rd_u32_le(blob + 20u);
    uint32_t k_fmt    = rd_u32_le(blob + 24u);
    uint32_t v_fmt    = rd_u32_le(blob + 28u);
    uint64_t rng      = rd_u64_le(blob + 32u);
    uint64_t lh_u64   = rd_u64_le(blob + 40u);

    if (version != TRIPI_CKPT_V4_SNAP_VERSION) {
        set_err(err_buf, err_cap, "TV4S parse: unsupported version %u", version);
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    if ((flags & ~TRIPI_CKPT_V4_SNAP_FLAG_ALLOWED_MASK) != 0u) {
        set_err(err_buf, err_cap, "TV4S parse: unknown flags 0x%08x", flags);
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    if (position == 0u || n_layers == 0u || n_layers > TRIPI_CKPT_V4_SNAP_MAX_LAYERS ||
        hidden > TRIPI_CKPT_V4_SNAP_MAX_HIDDEN ||
        !is_valid_kv_format_enum(k_fmt) || !is_valid_kv_format_enum(v_fmt)) {
        set_err(err_buf, err_cap, "TV4S parse: invalid header geometry");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    if (lh_u64 > (uint64_t)len) {
        set_err(err_buf, err_cap, "TV4S parse: last_hidden_bytes exceeds blob length");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    size_t lh_bytes = (size_t)lh_u64;
    if ((flags & TRIPI_CKPT_V4_SNAP_FLAG_HAS_LAST_HIDDEN) != 0u) {
        size_t exp_lh = 0u;
        if (hidden == 0u || !checked_mul_sz((size_t)hidden, sizeof(float), &exp_lh) ||
            lh_bytes != exp_lh) {
            set_err(err_buf, err_cap, "TV4S parse: HAS_LAST_HIDDEN mismatch with hidden*4");
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
    } else if (lh_bytes != 0u) {
        set_err(err_buf, err_cap, "TV4S parse: last_hidden_bytes > 0 without HAS_LAST_HIDDEN flag");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    size_t table_bytes = 0u;
    size_t header_and_table = 0u;
    if (!checked_mul_sz((size_t)n_layers, TRIPI_CKPT_V4_SNAP_LAYER_DESC_BYTES, &table_bytes) ||
        !checked_add_sz(TRIPI_CKPT_V4_SNAP_HEADER_BYTES, table_bytes, &header_and_table) ||
        header_and_table > len) {
        set_err(err_buf, err_cap, "TV4S parse: truncated layer table");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    size_t kv_bytes_total = 0u;
    size_t rec_bytes_total = 0u;
    for (uint32_t l = 0u; l < n_layers; l++) {
        const uint8_t *d = blob + TRIPI_CKPT_V4_SNAP_HEADER_BYTES +
                           (size_t)l * TRIPI_CKPT_V4_SNAP_LAYER_DESC_BYTES;
        uint64_t kb = rd_u64_le(d + 0u);
        uint64_t vb = rd_u64_le(d + 8u);
        uint64_t cb = rd_u64_le(d + 16u);
        uint64_t gb = rd_u64_le(d + 24u);
        if (kb > (uint64_t)len || vb > (uint64_t)len ||
            cb > (uint64_t)len || gb > (uint64_t)len) {
            set_err(err_buf, err_cap, "TV4S parse: layer %u section size exceeds blob", l);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        if (!checked_add_sz(kv_bytes_total, (size_t)kb, &kv_bytes_total) ||
            !checked_add_sz(kv_bytes_total, (size_t)vb, &kv_bytes_total) ||
            !checked_add_sz(rec_bytes_total, (size_t)cb, &rec_bytes_total) ||
            !checked_add_sz(rec_bytes_total, (size_t)gb, &rec_bytes_total)) {
            set_err(err_buf, err_cap, "TV4S parse: section size sum overflow");
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
    }

    if (((flags & TRIPI_CKPT_V4_SNAP_FLAG_HAS_RECURRENT) != 0u) != (rec_bytes_total > 0u)) {
        set_err(err_buf, err_cap, "TV4S parse: HAS_RECURRENT flag inconsistent with layer recurrent bytes");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    size_t kv_offset = 0u;
    size_t rec_offset = 0u;
    size_t total = 0u;
    if (!checked_add_sz(header_and_table, lh_bytes, &kv_offset) ||
        !checked_add_sz(kv_offset, kv_bytes_total, &rec_offset) ||
        !checked_add_sz(rec_offset, rec_bytes_total, &total) ||
        total != len) {
        set_err(err_buf, err_cap, "TV4S parse: expected %zu bytes, got %zu", total, len);
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    if (out_layers_opt) {
        if (max_layers < n_layers) {
            set_err(err_buf, err_cap, "TV4S parse: out_layers capacity %u < n_layers %u",
                    max_layers, n_layers);
            return TRIPI_CKPT_XFER_ERR_BUFFER_TOO_SMALL;
        }
        size_t kv_p = kv_offset;
        size_t rec_p = rec_offset;
        for (uint32_t l = 0u; l < n_layers; l++) {
            const uint8_t *d = blob + TRIPI_CKPT_V4_SNAP_HEADER_BYTES +
                               (size_t)l * TRIPI_CKPT_V4_SNAP_LAYER_DESC_BYTES;
            size_t kb = (size_t)rd_u64_le(d + 0u);
            size_t vb = (size_t)rd_u64_le(d + 8u);
            size_t cb = (size_t)rd_u64_le(d + 16u);
            size_t gb = (size_t)rd_u64_le(d + 24u);
            out_layers_opt[l].k_data     = (kb > 0u) ? (const void *)(blob + kv_p) : NULL;
            out_layers_opt[l].k_bytes    = kb;
            kv_p += kb;
            out_layers_opt[l].v_data     = (vb > 0u) ? (const void *)(blob + kv_p) : NULL;
            out_layers_opt[l].v_bytes    = vb;
            kv_p += vb;
            out_layers_opt[l].conv_state = (cb > 0u) ? (const void *)(blob + rec_p) : NULL;
            out_layers_opt[l].conv_bytes = cb;
            rec_p += cb;
            out_layers_opt[l].gdn_state  = (gb > 0u) ? (const void *)(blob + rec_p) : NULL;
            out_layers_opt[l].gdn_bytes  = gb;
            rec_p += gb;
        }
    }

    if (out_last_hidden_opt && lh_bytes > 0u) {
        *out_last_hidden_opt = (const float *)(const void *)(blob + header_and_table);
    }

    if (out_summary) {
        out_summary->version             = version;
        out_summary->flags               = flags;
        out_summary->position            = position;
        out_summary->n_layers            = n_layers;
        out_summary->hidden              = hidden;
        out_summary->k_fmt               = (TriPiKvFormat)k_fmt;
        out_summary->v_fmt               = (TriPiKvFormat)v_fmt;
        out_summary->rng_state           = rng;
        out_summary->header_and_kv_bytes = header_and_table + kv_bytes_total;
        out_summary->last_hidden_bytes   = lh_bytes;
        out_summary->recurrent_bytes     = rec_bytes_total;
        out_summary->total_bytes         = total;
        out_summary->last_hidden_offset  = header_and_table;
        out_summary->kv_offset           = kv_offset;
        out_summary->recurrent_offset    = rec_offset;
    }

    return TRIPI_CKPT_XFER_OK;
}

/* Self-contained MKKV v2 wire scope tables matching csrc/tripi_mkkv.c bit-for-bit. */
static bool mkkv_is_global_layer(uint16_t layer_id) {
    return layer_id == 5u || layer_id == 11u || layer_id == 17u ||
           layer_id == 23u || layer_id == 29u || layer_id == 35u || layer_id == 41u;
}

static int mkkv_scope_layers(uint8_t scope_id, const uint16_t **out_ids, size_t *out_n) {
    static const uint16_t s0[] = { 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 };
    static const uint16_t s1[] = { 17,18,19,20,21,22,23 };
    static const uint16_t s2[] = { 22,23 };
    static const uint16_t s3[] = { 23 };
    static const uint16_t s4[] = { 5,11,17,23 };
    static const uint16_t s5[] = { 5,11,17,22,23 };
    static const uint16_t s6[] = { 5,11,17,18,19,20,21,22,23 };
    static const uint16_t s7[] = { 11,12,13,14,15,16,17,18,19,20,21,22,23 };
    switch (scope_id) {
        case 0u: *out_ids = s0; *out_n = sizeof(s0) / sizeof(s0[0]); return 0;
        case 1u: *out_ids = s1; *out_n = sizeof(s1) / sizeof(s1[0]); return 0;
        case 2u: *out_ids = s2; *out_n = sizeof(s2) / sizeof(s2[0]); return 0;
        case 3u: *out_ids = s3; *out_n = sizeof(s3) / sizeof(s3[0]); return 0;
        case 4u: *out_ids = s4; *out_n = sizeof(s4) / sizeof(s4[0]); return 0;
        case 5u: *out_ids = s5; *out_n = sizeof(s5) / sizeof(s5[0]); return 0;
        case 6u: *out_ids = s6; *out_n = sizeof(s6) / sizeof(s6[0]); return 0;
        case 7u: *out_ids = s7; *out_n = sizeof(s7) / sizeof(s7[0]); return 0;
        default: return -1;
    }
}

int tripi_ckpt_mkkv_v2_inspect(
    const uint8_t *blob,
    size_t len,
    TriPiCkptMkkvV2Info *out_info,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_info) memset(out_info, 0, sizeof(*out_info));

    if (!blob || len < 20u) {
        set_err(err_buf, err_cap, "MKKV v2 inspect: buffer NULL or shorter than 20-byte header");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    size_t max_blob = 0u, max_decoded = 0u;
    if (tripi_mkkv_resolve_max_blob_bytes(&max_blob, err_buf, err_cap) != 0 ||
        tripi_mkkv_resolve_max_decoded_bytes(&max_decoded, err_buf, err_cap) != 0) {
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    if (len > max_blob) {
        if (len > TRIPI_MKKV_HARD_MAX_BLOB_BYTES) {
            set_err(err_buf, err_cap,
                    "MKKV v2 inspect: blob size %zu exceeds max blob bytes %zu (exceeds hard maximum %zu bytes)",
                    len, max_blob, (size_t)TRIPI_MKKV_HARD_MAX_BLOB_BYTES);
        } else {
            set_err(err_buf, err_cap,
                    "MKKV v2 inspect: blob size %zu exceeds max blob bytes %zu (set TRIPI_MKKV_MAX_BLOB_BYTES or MONGRELKV_MAX_BLOB_BYTES to at least %zu to override)",
                    len, max_blob, len);
        }
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    if (memcmp(blob, "MKKV", 4u) != 0) {
        set_err(err_buf, err_cap, "MKKV v2 inspect: magic mismatch (expected MKKV)");
        return TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH;
    }

    uint16_t version    = rd_u16_le(blob + 4u);
    uint8_t  scope_id   = blob[6u];
    uint8_t  quant_byte = blob[7u];
    uint16_t group_size = rd_u16_le(blob + 8u);
    uint16_t n_kv_heads = rd_u16_le(blob + 10u);
    uint32_t n_tokens   = rd_u32_le(blob + 12u);
    uint16_t n_layers   = rd_u16_le(blob + 16u);
    uint16_t flags      = rd_u16_le(blob + 18u);

    if (version != 2u || quant_byte != 0xFFu || group_size != 0u || flags != 0u) {
        set_err(err_buf, err_cap,
                "MKKV v2 inspect: invalid v2 header (ver=%u quant=0x%02x gs=%u flags=0x%04x)",
                (unsigned)version, (unsigned)quant_byte, (unsigned)group_size, (unsigned)flags);
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    const bool is_generic_global = (scope_id == 8u);
    const bool is_generic_mla    = (scope_id == 9u);
    const bool is_generic        = (is_generic_global || is_generic_mla);
    if (n_tokens == 0u || (is_generic ? (n_kv_heads == 0u) : (n_kv_heads != 2u))) {
        set_err(err_buf, err_cap, "MKKV v2 inspect: invalid n_tokens=%u or n_kv_heads=%u",
                n_tokens, (unsigned)n_kv_heads);
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    const uint16_t *exp_ids = NULL;
    size_t exp_n_layers = 0u;
    if (is_generic) {
        if (n_layers == 0u || n_layers > 64u) {
            set_err(err_buf, err_cap, "MKKV v2 inspect: generic scope %u n_layers %u must be in 1..=64",
                    (unsigned)scope_id, (unsigned)n_layers);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        exp_n_layers = (size_t)n_layers;
    } else if (mkkv_scope_layers(scope_id, &exp_ids, &exp_n_layers) != 0 || (size_t)n_layers != exp_n_layers) {
        set_err(err_buf, err_cap, "MKKV v2 inspect: invalid scope_id %u or layer count %u",
                (unsigned)scope_id, (unsigned)n_layers);
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    size_t pos = 20u;
    uint64_t expanded_fp32 = 0u;
    uint8_t qmask = 0u;
    uint64_t lmask = 0u;
    bool has_local = false;
    uint16_t prev_layer_id = 0u;

    for (size_t i = 0u; i < exp_n_layers; i++) {
        size_t desc_end = 0u;
        if (!checked_add_sz(pos, 24u, &desc_end) || desc_end > len) {
            set_err(err_buf, err_cap, "MKKV v2 inspect: truncated layer[%zu] descriptor", i);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        const uint8_t *d = blob + pos;
        uint16_t layer_id = rd_u16_le(d + 0u);
        uint16_t head_dim = rd_u16_le(d + 2u);
        uint8_t  q_id     = d[4u]; /* 1=bf16, 2=int8_g32, 3=int4_g32, 4..7=FWHT v1.2.0 */
        uint8_t  l_gs     = d[5u];
        bool is_global = true;
        if (is_generic) {
            if (i > 0u && layer_id <= prev_layer_id) {
                set_err(err_buf, err_cap, "MKKV v2 inspect: generic layer[%zu] id %u not strictly ascending",
                        i, (unsigned)layer_id);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            prev_layer_id = layer_id;
            if (head_dim == 0u || d[6u] != 0u || d[7u] != 0u) {
                set_err(err_buf, err_cap, "MKKV v2 inspect: generic layer %u invalid head_dim or reserved bytes",
                        (unsigned)layer_id);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            is_global = true;
        } else {
            if (layer_id != exp_ids[i]) {
                set_err(err_buf, err_cap, "MKKV v2 inspect: layer[%zu] id %u != expected %u",
                        i, (unsigned)layer_id, (unsigned)exp_ids[i]);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            is_global = mkkv_is_global_layer(layer_id);
            uint16_t exp_hd = is_global ? 512u : 256u;
            if (head_dim != exp_hd || d[6u] != 0u || d[7u] != 0u) {
                set_err(err_buf, err_cap, "MKKV v2 inspect: layer %u invalid head_dim or reserved bytes",
                        (unsigned)layer_id);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
        }
        if (!is_global) has_local = true;
        if (layer_id < 64u) lmask |= (1ULL << layer_id);

        const bool hd_pow2 = (head_dim >= 32u && head_dim <= (uint16_t)TRIPI_MKKV_FWHT_MAX_HEAD_DIM &&
                              ((head_dim & (uint16_t)(head_dim - 1u)) == 0u));
        size_t elems = 0u, t = 0u;
        if (!checked_mul_sz((size_t)n_tokens, (size_t)n_kv_heads, &t) ||
            !checked_mul_sz(t, (size_t)head_dim, &elems)) {
            set_err(err_buf, err_cap, "MKKV v2 inspect: element count overflow");
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        uint64_t bytes_per_elem_fp32 = is_generic_mla ? 4u : 8u;
        uint64_t layer_fp32 = 0u;
        if (!checked_mul_u64((uint64_t)elems, bytes_per_elem_fp32, &layer_fp32) ||
            !checked_add_u64(expanded_fp32, layer_fp32, &expanded_fp32)) {
            set_err(err_buf, err_cap,
                    "MKKV v2 inspect: expanded FP32 size overflow (exceeds hard maximum %zu bytes)",
                    (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }

        uint8_t exp_gs = 0u;
        size_t exp_k_len = 0u, exp_v_len = 0u, exp_ks_len = 0u, exp_vs_len = 0u;
        if (q_id == 1u) {
            exp_gs = 0u;
            qmask |= TRIPI_MKKV_QUANT_MASK_BF16;
            if (!checked_mul_sz(elems, 2u, &exp_k_len)) return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            exp_v_len  = is_generic_mla ? 0u : exp_k_len;
            exp_ks_len = 0u;
            exp_vs_len = 0u;
        } else if (q_id == 2u) {
            if ((head_dim % 32u) != 0u) {
                set_err(err_buf, err_cap, "MKKV v2 inspect: layer %u head_dim %u not multiple of 32",
                        (unsigned)layer_id, (unsigned)head_dim);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            exp_gs = 32u;
            qmask |= TRIPI_MKKV_QUANT_MASK_INT8_G32;
            exp_k_len = elems;
            if (!checked_mul_sz(elems / 32u, 2u, &exp_ks_len)) return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            exp_v_len  = is_generic_mla ? 0u : exp_k_len;
            exp_vs_len = is_generic_mla ? 0u : exp_ks_len;
        } else if (q_id == 3u) {
            if ((head_dim % 32u) != 0u) {
                set_err(err_buf, err_cap, "MKKV v2 inspect: layer %u head_dim %u not multiple of 32",
                        (unsigned)layer_id, (unsigned)head_dim);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            exp_gs = 32u;
            qmask |= TRIPI_MKKV_QUANT_MASK_INT4_G32;
            exp_k_len = elems / 2u;
            if (!checked_mul_sz(elems / 32u, 2u, &exp_ks_len)) return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            exp_v_len  = is_generic_mla ? 0u : exp_k_len;
            exp_vs_len = is_generic_mla ? 0u : exp_ks_len;
        } else if (q_id == 4u || q_id == 5u) {
            if (is_generic_mla || !hd_pow2) {
                set_err(err_buf, err_cap,
                        "MKKV v2 inspect: layer %u quant_id %u invalid for scope %u / head_dim %u",
                        (unsigned)layer_id, (unsigned)q_id, (unsigned)scope_id, (unsigned)head_dim);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            exp_gs = 32u;
            qmask |= (q_id == 4u) ? TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT
                                  : TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT;
            exp_k_len = (q_id == 4u) ? elems : (elems / 2u);
            exp_v_len = elems / 2u;
            if (!checked_mul_sz(elems / 32u, 2u, &exp_ks_len)) return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            exp_vs_len = exp_ks_len;
        } else if (q_id == 6u || q_id == 7u) {
            bool ok_hd = (q_id == 6u) ? hd_pow2 : (head_dim == (uint16_t)TRIPI_MKKV_MLA_B512_HEAD_DIM);
            if (!is_generic_mla || !ok_hd) {
                set_err(err_buf, err_cap,
                        "MKKV v2 inspect: layer %u quant_id %u invalid for scope %u / head_dim %u",
                        (unsigned)layer_id, (unsigned)q_id, (unsigned)scope_id, (unsigned)head_dim);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            exp_gs = 32u;
            qmask |= (q_id == 6u) ? TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT
                                  : TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT_B512;
            exp_k_len  = elems / 2u;
            exp_v_len  = 0u;
            if (!checked_mul_sz(elems / 32u, 2u, &exp_ks_len)) return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            exp_vs_len = 0u;
        } else {
            set_err(err_buf, err_cap, "MKKV v2 inspect: invalid layer quant_id %u", (unsigned)q_id);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        if (l_gs != exp_gs) {
            set_err(err_buf, err_cap, "MKKV v2 inspect: layer %u group_size %u != %u",
                    (unsigned)layer_id, (unsigned)l_gs, (unsigned)exp_gs);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }

        size_t k_len  = (size_t)rd_u32_le(d + 8u);
        size_t v_len  = (size_t)rd_u32_le(d + 12u);
        size_t ks_len = (size_t)rd_u32_le(d + 16u);
        size_t vs_len = (size_t)rd_u32_le(d + 20u);
        if (k_len != exp_k_len || v_len != exp_v_len ||
            ks_len != exp_ks_len || vs_len != exp_vs_len) {
            set_err(err_buf, err_cap, "MKKV v2 inspect: layer %u payload/scale byte length mismatch",
                    (unsigned)layer_id);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }

        pos = desc_end;
        size_t next_pos = 0u;
        if (!checked_add_sz(pos, k_len, &next_pos) ||
            !checked_add_sz(next_pos, v_len, &next_pos) ||
            !checked_add_sz(next_pos, ks_len, &next_pos) ||
            !checked_add_sz(next_pos, vs_len, &next_pos) ||
            next_pos > len) {
            set_err(err_buf, err_cap, "MKKV v2 inspect: truncated layer %u tensor bytes",
                    (unsigned)layer_id);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        pos = next_pos;
    }

    if (expanded_fp32 > (uint64_t)max_decoded) {
        if (expanded_fp32 > (uint64_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES) {
            set_err(err_buf, err_cap,
                    "MKKV v2 inspect: expanded FP32 (%llu bytes) exceeds %zu-byte ceiling (exceeds hard maximum %zu bytes)",
                    (unsigned long long)expanded_fp32, max_decoded,
                    (size_t)TRIPI_MKKV_HARD_MAX_DECODED_BYTES);
        } else {
            set_err(err_buf, err_cap,
                    "MKKV v2 inspect: expanded FP32 (%llu bytes) exceeds %zu-byte ceiling (set TRIPI_MKKV_MAX_DECODED_BYTES or MONGRELKV_MAX_DECODED_BYTES to at least %llu to override)",
                    (unsigned long long)expanded_fp32, max_decoded,
                    (unsigned long long)expanded_fp32);
        }
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    if (pos != len) {
        set_err(err_buf, err_cap, "MKKV v2 inspect: trailing bytes (%zu != %zu)", pos, len);
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    if (out_info) {
        out_info->version     = version;
        out_info->scope_id    = scope_id;
        out_info->n_kv_heads  = n_kv_heads;
        out_info->n_tokens    = n_tokens;
        out_info->n_layers    = n_layers;
        out_info->quant_mask  = qmask;
        out_info->has_local   = has_local;
        out_info->layer_mask  = lmask;
        out_info->total_bytes = len;
    }
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_hybrid_page_inspect(
    const uint8_t *blob,
    size_t len,
    TriPiCkptHybridPageInfo *out_info,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_info) memset(out_info, 0, sizeof(*out_info));

    if (!blob || len < 152u) {
        set_err(err_buf, err_cap, "hybrid page inspect: buffer NULL or shorter than 152-byte envelope");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    size_t max_blob = 0u, max_decoded = 0u;
    if (tripi_hybrid_resolve_max_blob_bytes(&max_blob, err_buf, err_cap) != 0 ||
        tripi_hybrid_resolve_max_decoded_bytes(&max_decoded, err_buf, err_cap) != 0) {
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    if (tripi_hybrid_check_blob_cap((uint64_t)len, max_blob, "hybrid page inspect", err_buf, err_cap) != 0) {
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    TriPiCkptStateFormat fmt;
    if (memcmp(blob, "CHSP", 4u) == 0) {
        fmt = TRIPI_CKPT_FMT_HYBRID_CHSP_V1;
    } else if (memcmp(blob, "MHSP", 4u) == 0) {
        fmt = TRIPI_CKPT_FMT_HYBRID_MHSP_V1;
    } else {
        set_err(err_buf, err_cap, "hybrid page inspect: unknown magic (expected CHSP or MHSP)");
        return TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH;
    }

    uint16_t version       = rd_u16_le(blob + 4u);
    uint16_t flags         = rd_u16_le(blob + 6u);
    uint32_t header_bytes  = rd_u32_le(blob + 8u);
    uint32_t payload_bytes = rd_u32_le(blob + 12u);
    uint32_t n_pos         = rd_u32_le(blob + 16u);
    uint32_t tmax          = rd_u32_le(blob + 20u);

    TriPiHybridRecurrentQuant rquant = TRIPI_HYBRID_RECURRENT_FP32;
    char rq_err[128];
    rq_err[0] = '\0';
    if (tripi_hybrid_envelope_recurrent_quant(version, flags, &rquant, rq_err, sizeof(rq_err)) != 0) {
        set_err(err_buf, err_cap, "hybrid page inspect: %s",
                rq_err[0] ? rq_err : "invalid envelope version/flags");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    if (header_bytes < 152u || payload_bytes == 0u || n_pos == 0u || tmax == 0u || n_pos > tmax) {
        set_err(err_buf, err_cap, "hybrid page inspect: invalid header/payload/position bounds");
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }
    size_t total = 0u;
    if (!checked_add_sz((size_t)header_bytes, (size_t)payload_bytes, &total) || total != len) {
        set_err(err_buf, err_cap, "hybrid page inspect: header(%u)+payload(%u) != len(%zu)",
                header_bytes, payload_bytes, len);
        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
    }

    uint8_t kv_type = 0u;
    bool has_geom_bounds = false;
    uint64_t expanded_rec_bytes = 0u;
    uint64_t expanded_payload_bytes = (uint64_t)payload_bytes;

    if (fmt == TRIPI_CKPT_FMT_HYBRID_CHSP_V1) {
        /* CHSP family header: 13*u32 (52B) + kv_type u8 + last_hidden_valid u8 + pc_len u16 + lp_len u16 = 58B */
        if (header_bytes < 152u + 58u) {
            set_err(err_buf, err_cap, "CHSP inspect: header_bytes %u < 210", header_bytes);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        const uint8_t *fh = blob + 152u;
        uint32_t hidden          = rd_u32_le(fh + 0u);
        uint32_t n_mamba         = rd_u32_le(fh + 4u);
        uint32_t n_attn          = rd_u32_le(fh + 8u);
        uint32_t n_kv_heads      = rd_u32_le(fh + 16u);
        uint32_t head_dim        = rd_u32_le(fh + 20u);
        uint32_t rope_dim        = rd_u32_le(fh + 24u);
        uint32_t ssm_conv_kernel = rd_u32_le(fh + 28u);
        uint32_t ssm_inner_size  = rd_u32_le(fh + 32u);
        uint32_t ssm_n_groups    = rd_u32_le(fh + 36u);
        uint32_t ssm_state_size  = rd_u32_le(fh + 40u);
        uint32_t ssm_n_heads     = rd_u32_le(fh + 44u);
        uint32_t ssm_head_dim    = rd_u32_le(fh + 48u);
        kv_type = fh[52u];
        uint8_t lh_valid = fh[53u];
        uint16_t pc_len = rd_u16_le(fh + 54u);
        uint16_t lp_len = rd_u16_le(fh + 56u);
        if (kv_type > 1u || lh_valid != 1u) {
            set_err(err_buf, err_cap, "CHSP inspect: invalid kv_type=%u or last_hidden_valid=%u (must be 1)",
                    (unsigned)kv_type, (unsigned)lh_valid);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        if ((size_t)header_bytes != 152u + 58u + (size_t)pc_len + (size_t)lp_len) {
            set_err(err_buf, err_cap, "CHSP inspect: header_bytes mismatch with contract/pattern lengths");
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        const uint8_t *pc_bytes = fh + 58u;
        const uint8_t *lp_bytes = pc_bytes + pc_len;
        for (size_t ci = 0u; ci < (size_t)pc_len; ci++) {
            if (pc_bytes[ci] < 0x20u || pc_bytes[ci] > 0x7Eu) {
                set_err(err_buf, err_cap, "CHSP inspect: position_contract contains non-printable or NUL byte");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
        }
        uint32_t lp_m = 0u, lp_a = 0u;
        for (size_t li = 0u; li < (size_t)lp_len; li++) {
            uint8_t ch = lp_bytes[li];
            if (ch == 'M') lp_m++;
            else if (ch == 'A' || ch == '*') lp_a++;
            else if (ch != 'E' && ch != '-') {
                set_err(err_buf, err_cap, "CHSP inspect: layer_pattern contains invalid character");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
        }

        bool geom_populated = (n_mamba > 0u || n_attn > 0u || ssm_conv_kernel > 0u ||
                               ssm_inner_size > 0u || ssm_state_size > 0u ||
                               ssm_n_heads > 0u || ssm_head_dim > 0u ||
                               head_dim > 0u || n_kv_heads > 0u);
        if (geom_populated || version == (uint16_t)TRIPI_HYBRID_VERSION_V2) {
            if (hidden == 0u || head_dim == 0u || n_kv_heads == 0u || ssm_conv_kernel == 0u ||
                n_mamba > 65536u || n_attn > 65536u ||
                (rope_dim > 0u && ((rope_dim % 2u) != 0u || rope_dim > head_dim)) ||
                (kv_type == 1u && (head_dim % 32u) != 0u)) {
                set_err(err_buf, err_cap, "CHSP inspect: invalid family geometry fields");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            if (lp_len > 0u && (lp_m != n_mamba || lp_a != n_attn)) {
                set_err(err_buf, err_cap, "CHSP inspect: layer_pattern counts do not match n_mamba/n_attn");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            if (n_mamba > 0u &&
                (ssm_inner_size == 0u || ssm_state_size == 0u || ssm_n_heads == 0u || ssm_head_dim == 0u ||
                 (uint64_t)ssm_n_heads * (uint64_t)ssm_head_dim != (uint64_t)ssm_inner_size)) {
                set_err(err_buf, err_cap, "CHSP inspect: incomplete or mismatched Mamba geometry for n_mamba=%u", n_mamba);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            uint64_t head_bytes = 0u;
            if (kv_type == 1u) {
                if (!checked_mul_u64((uint64_t)(head_dim / 32u), 34u, &head_bytes)) {
                    set_err(err_buf, err_cap, "CHSP inspect: Q8_0 head_bytes overflow");
                    return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                }
            } else {
                if (!checked_mul_u64((uint64_t)head_dim, 2u, &head_bytes)) {
                    set_err(err_buf, err_cap, "CHSP inspect: F16 head_bytes overflow");
                    return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                }
            }
            uint64_t group_term = 0u, conv_dim = 0u, conv_elems = 0u, ssm_elems = 0u;
            uint64_t ssm_wire = 0u, conv_bytes = 0u, ssm_fp32 = 0u;
            uint64_t mamba_wire_layer = 0u, mamba_wire_total = 0u;
            uint64_t mamba_fp32_layer = 0u, mamba_fp32_total = 0u;
            uint64_t attn_row = 0u, attn_tensor = 0u, attn_layer = 0u, attn_total = 0u;
            uint64_t attn_row_f32 = 0u, attn_tensor_f32 = 0u, attn_layer_f32 = 0u, attn_total_f32 = 0u;
            uint64_t hidden_bytes = 0u, exp_wire = 0u, exp_fp32 = 0u, exp_total_fp32 = 0u;
            if (!checked_mul_u64((uint64_t)ssm_n_groups, (uint64_t)ssm_state_size, &group_term) ||
                !checked_mul_u64(group_term, 2u, &group_term) ||
                !checked_add_u64((uint64_t)ssm_inner_size, group_term, &conv_dim) ||
                !checked_mul_u64((uint64_t)(ssm_conv_kernel - 1u), conv_dim, &conv_elems) ||
                !checked_mul_u64((uint64_t)ssm_n_heads, (uint64_t)ssm_head_dim, &ssm_elems) ||
                !checked_mul_u64(ssm_elems, (uint64_t)ssm_state_size, &ssm_elems) ||
                tripi_hybrid_recurrent_wire_bytes(ssm_elems, rquant, &ssm_wire) != 0 ||
                !checked_mul_u64(conv_elems, 4u, &conv_bytes) ||
                !checked_mul_u64(ssm_elems, 4u, &ssm_fp32) ||
                !checked_add_u64(conv_bytes, ssm_wire, &mamba_wire_layer) ||
                !checked_mul_u64((uint64_t)n_mamba, mamba_wire_layer, &mamba_wire_total) ||
                !checked_add_u64(conv_bytes, ssm_fp32, &mamba_fp32_layer) ||
                !checked_mul_u64((uint64_t)n_mamba, mamba_fp32_layer, &mamba_fp32_total) ||
                !checked_mul_u64((uint64_t)n_kv_heads, head_bytes, &attn_row) ||
                !checked_mul_u64((uint64_t)n_pos, attn_row, &attn_tensor) ||
                !checked_mul_u64(attn_tensor, 2u, &attn_layer) ||
                !checked_mul_u64((uint64_t)n_attn, attn_layer, &attn_total) ||
                !checked_mul_u64((uint64_t)head_dim, 4u, &attn_row_f32) ||
                !checked_mul_u64((uint64_t)n_kv_heads, attn_row_f32, &attn_row_f32) ||
                !checked_mul_u64((uint64_t)n_pos, attn_row_f32, &attn_tensor_f32) ||
                !checked_mul_u64(attn_tensor_f32, 2u, &attn_layer_f32) ||
                !checked_mul_u64((uint64_t)n_attn, attn_layer_f32, &attn_total_f32) ||
                !checked_mul_u64((uint64_t)hidden, 4u, &hidden_bytes) ||
                !checked_add_u64(mamba_wire_total, attn_total, &exp_wire) ||
                !checked_add_u64(exp_wire, hidden_bytes, &exp_wire) ||
                !checked_add_u64(mamba_fp32_total, attn_total_f32, &exp_fp32) ||
                !checked_add_u64(exp_fp32, hidden_bytes, &exp_fp32) ||
                !checked_add_u64((uint64_t)header_bytes, exp_fp32, &exp_total_fp32)) {
                set_err(err_buf, err_cap, "CHSP inspect: derived payload size overflow");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            if (tripi_hybrid_check_decoded_cap(exp_total_fp32, max_decoded, "CHSP inspect", err_buf, err_cap) != 0) {
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            if (exp_wire != (uint64_t)payload_bytes) {
                set_err(err_buf, err_cap, "CHSP inspect: payload_bytes %u != derived wire size %llu",
                        payload_bytes, (unsigned long long)exp_wire);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            has_geom_bounds        = true;
            expanded_rec_bytes     = mamba_fp32_total;
            expanded_payload_bytes = exp_fp32;
        }
    } else {
        /* MHSP family header: 18*u32 (72B) + kv_type u8 + has_mtp u8 + enable_thinking u8 + reserved u8 = 76B -> 228B */
        if (header_bytes != 228u) {
            set_err(err_buf, err_cap, "MHSP inspect: header_bytes %u != 228", header_bytes);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        const uint8_t *fh = blob + 152u;
        uint32_t hidden     = rd_u32_le(fh + 0u);
        uint32_t n_layers   = rd_u32_le(fh + 4u);
        uint32_t n_qsa      = rd_u32_le(fh + 8u);
        uint32_t n_gdn      = rd_u32_le(fh + 12u);
        uint32_t n_kv_heads = rd_u32_le(fh + 16u);
        uint32_t head_dim   = rd_u32_le(fh + 20u);
        uint32_t idx_hd     = rd_u32_le(fh + 24u);
        uint32_t idx_kpool  = rd_u32_le(fh + 28u);
        uint32_t ple_index  = rd_u32_le(fh + 32u);
        uint32_t hc         = rd_u32_le(fh + 36u);
        uint32_t gdn_nk     = rd_u32_le(fh + 40u);
        uint32_t gdn_nv     = rd_u32_le(fh + 44u);
        uint32_t gdn_dk     = rd_u32_le(fh + 48u);
        uint32_t gdn_dv     = rd_u32_le(fh + 52u);
        uint32_t gdn_dconv  = rd_u32_le(fh + 56u);
        uint32_t ple_conv_k = rd_u32_le(fh + 60u);
        uint32_t ple_ngram  = rd_u32_le(fh + 64u);
        uint32_t vocab      = rd_u32_le(fh + 68u);
        kv_type = fh[72u];
        uint8_t has_mtp = fh[73u];
        uint8_t en_think = fh[74u];
        uint8_t reserved = fh[75u];
        if (kv_type > 1u || has_mtp > 1u || en_think != 0u || reserved != 0u) {
            set_err(err_buf, err_cap, "MHSP inspect: invalid family flags (kv=%u mtp=%u think=%u rsv=%u)",
                    (unsigned)kv_type, (unsigned)has_mtp, (unsigned)en_think, (unsigned)reserved);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }

        bool geom_populated = (n_qsa > 0u || n_gdn > 0u || head_dim > 0u || n_kv_heads > 0u ||
                               hc > 0u || gdn_nk > 0u || gdn_nv > 0u || gdn_dk > 0u || gdn_dv > 0u ||
                               gdn_dconv > 0u || ple_conv_k > 0u || vocab > 0u);
        if (geom_populated || version == (uint16_t)TRIPI_HYBRID_VERSION_V2) {
            if (hidden == 0u || n_layers == 0u || head_dim == 0u || n_kv_heads == 0u ||
                hc == 0u || vocab == 0u || gdn_dconv == 0u || ple_conv_k == 0u ||
                ple_index >= n_layers || ple_ngram > 64u ||
                (uint64_t)n_qsa + (uint64_t)n_gdn != (uint64_t)n_layers ||
                (kv_type == 1u && (head_dim % 32u) != 0u)) {
                set_err(err_buf, err_cap, "MHSP inspect: invalid family geometry fields");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            uint64_t n_rows64 = (uint64_t)n_layers + (uint64_t)has_mtp;
            if (n_rows64 == 0u || n_rows64 > 4096u || n_rows64 * 16u > (uint64_t)payload_bytes) {
                set_err(err_buf, err_cap, "MHSP inspect: invalid or truncated layer table");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            uint64_t head_bytes = 0u, kv_bytes = 0u, kv_f32_bytes = 0u, tmp = 0u;
            uint64_t gdn_c = 0u, conv_elems = 0u, gdn_elems = 0u;
            uint64_t gdn_wire = 0u, gdn_fp32 = 0u, conv_bytes = 0u;
            uint64_t ple_elems = 0u, ple_bytes = 0u, nextn_elems = 0u, nextn_bytes = 0u;
            uint64_t ring_elems = 0u, ring_bytes = 0u, tok_bytes = 0u;
            if (kv_type == 1u) {
                if (!checked_mul_u64((uint64_t)(head_dim / 32u), 34u, &head_bytes)) {
                    set_err(err_buf, err_cap, "MHSP inspect: Q8_0 head_bytes overflow");
                    return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                }
            } else {
                if (!checked_mul_u64((uint64_t)head_dim, 2u, &head_bytes)) {
                    set_err(err_buf, err_cap, "MHSP inspect: F16 head_bytes overflow");
                    return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                }
            }
            if (!checked_mul_u64((uint64_t)n_pos, (uint64_t)n_kv_heads, &kv_bytes) ||
                !checked_mul_u64(kv_bytes, head_bytes, &kv_bytes) ||
                !checked_mul_u64((uint64_t)n_pos, (uint64_t)n_kv_heads, &kv_f32_bytes) ||
                !checked_mul_u64(kv_f32_bytes, (uint64_t)head_dim, &kv_f32_bytes) ||
                !checked_mul_u64(kv_f32_bytes, 4u, &kv_f32_bytes) ||
                !checked_mul_u64((uint64_t)gdn_nk, (uint64_t)gdn_dk, &tmp) ||
                !checked_mul_u64(tmp, 2u, &tmp) ||
                !checked_mul_u64((uint64_t)gdn_nv, (uint64_t)gdn_dv, &gdn_c) ||
                !checked_add_u64(tmp, gdn_c, &gdn_c) ||
                !checked_mul_u64((uint64_t)(gdn_dconv - 1u), gdn_c, &conv_elems) ||
                !checked_mul_u64(conv_elems, 4u, &conv_bytes) ||
                !checked_mul_u64((uint64_t)gdn_nv, (uint64_t)gdn_dk, &gdn_elems) ||
                !checked_mul_u64(gdn_elems, (uint64_t)gdn_dv, &gdn_elems) ||
                tripi_hybrid_recurrent_wire_bytes(gdn_elems, rquant, &gdn_wire) != 0 ||
                !checked_mul_u64(gdn_elems, 4u, &gdn_fp32) ||
                !checked_mul_u64((uint64_t)(ple_conv_k - 1u), (uint64_t)ple_ngram, &ple_elems) ||
                !checked_mul_u64(ple_elems, (uint64_t)hc, &ple_elems) ||
                !checked_mul_u64(ple_elems, (uint64_t)hidden, &ple_elems) ||
                !checked_mul_u64(ple_elems, 4u, &ple_bytes) ||
                !checked_mul_u64((uint64_t)hc, (uint64_t)hidden, &nextn_elems) ||
                !checked_mul_u64(nextn_elems, 4u, &nextn_bytes) ||
                !checked_mul_u64(64u, (uint64_t)idx_hd, &ring_elems) ||
                !checked_mul_u64(ring_elems, 4u, &ring_bytes) ||
                !checked_mul_u64((uint64_t)n_pos, 4u, &tok_bytes)) {
                set_err(err_buf, err_cap, "MHSP inspect: derived section size overflow");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            uint64_t exp_wire = n_rows64 * 16u;
            uint64_t exp_fp32 = exp_wire;
            uint64_t exp_rec  = 0u;
            uint32_t qsa_rows = 0u, gdn_rows = 0u, mtp_rows = 0u;
            const uint8_t *row_base = blob + 228u;
            for (uint32_t i = 0u; i < (uint32_t)n_rows64; i++) {
                const uint8_t *rp = row_base + (size_t)i * 16u;
                uint16_t lid = rd_u16_le(rp + 0u);
                uint8_t ltype = rp[2u];
                uint8_t pres  = rp[3u];
                uint32_t pstride = rd_u32_le(rp + 4u);
                uint32_t npool   = rd_u32_le(rp + 8u);
                uint32_t rsv     = rd_u32_le(rp + 12u);
                if ((uint32_t)lid != i || rsv != 0u || (pres & 0xF0u) != 0u ||
                    pstride == 0u || (uint64_t)npool != (uint64_t)n_pos / (uint64_t)pstride) {
                    set_err(err_buf, err_cap, "MHSP inspect: invalid layer row %u metadata", i);
                    return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                }
                if (i == n_layers) {
                    if (ltype != 3u) {
                        set_err(err_buf, err_cap, "MHSP inspect: trailing row must have MTP layer_type");
                        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                    }
                    if ((pres & (uint8_t)(~0x01u)) != 0u) {
                        set_err(err_buf, err_cap, "MHSP inspect: MTP row %u presence must only allow KV", i);
                        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                    }
                    mtp_rows++;
                } else if (ltype == 1u) {
                    if ((pres & (uint8_t)(~(0x04u | 0x08u))) != 0u) {
                        set_err(err_buf, err_cap, "MHSP inspect: GDN row %u presence invalid for GDN", i);
                        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                    }
                    gdn_rows++;
                } else if (ltype == 2u) {
                    if ((pres & (uint8_t)(~(0x01u | 0x02u))) != 0u) {
                        set_err(err_buf, err_cap, "MHSP inspect: QSA row %u presence invalid for QSA", i);
                        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                    }
                    qsa_rows++;
                } else {
                    set_err(err_buf, err_cap, "MHSP inspect: invalid layer_type %u at row %u",
                            (unsigned)ltype, i);
                    return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                }
                if ((pres & 0x02u) != 0u &&
                    (idx_hd == 0u || idx_kpool == 0u || pstride > 64u || pstride != idx_kpool)) {
                    set_err(err_buf, err_cap, "MHSP inspect: indexer row %u invalid idx_hd/pool_stride", i);
                    return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                }
                if ((pres & 0x01u) != 0u) {
                    uint64_t kv2 = 0u, kv2_f32 = 0u;
                    if (!checked_mul_u64(kv_bytes, 2u, &kv2) ||
                        !checked_mul_u64(kv_f32_bytes, 2u, &kv2_f32) ||
                        !checked_add_u64(exp_wire, kv2, &exp_wire) ||
                        !checked_add_u64(exp_fp32, kv2_f32, &exp_fp32)) {
                        set_err(err_buf, err_cap, "MHSP inspect: KV size overflow");
                        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                    }
                }
                if ((pres & 0x02u) != 0u) {
                    uint64_t pool_elems = 0u, pool_bytes = 0u;
                    if (!checked_mul_u64((uint64_t)npool, (uint64_t)idx_hd, &pool_elems) ||
                        !checked_mul_u64(pool_elems, 4u, &pool_bytes) ||
                        !checked_add_u64(exp_wire, ring_bytes, &exp_wire) ||
                        !checked_add_u64(exp_wire, pool_bytes, &exp_wire) ||
                        !checked_add_u64(exp_fp32, ring_bytes, &exp_fp32) ||
                        !checked_add_u64(exp_fp32, pool_bytes, &exp_fp32)) {
                        set_err(err_buf, err_cap, "MHSP inspect: indexer size overflow");
                        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                    }
                }
                if ((pres & 0x08u) != 0u) {
                    if (!checked_add_u64(exp_wire, conv_bytes, &exp_wire) ||
                        !checked_add_u64(exp_fp32, conv_bytes, &exp_fp32) ||
                        !checked_add_u64(exp_rec, conv_bytes, &exp_rec)) {
                        set_err(err_buf, err_cap, "MHSP inspect: conv size overflow");
                        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                    }
                }
                if ((pres & 0x04u) != 0u) {
                    if (!checked_add_u64(exp_wire, gdn_wire, &exp_wire) ||
                        !checked_add_u64(exp_fp32, gdn_fp32, &exp_fp32) ||
                        !checked_add_u64(exp_rec, gdn_fp32, &exp_rec)) {
                        set_err(err_buf, err_cap, "MHSP inspect: GDN size overflow");
                        return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
                    }
                }
            }
            if (qsa_rows != n_qsa || gdn_rows != n_gdn || mtp_rows != (uint32_t)has_mtp) {
                set_err(err_buf, err_cap, "MHSP inspect: layer row counts do not match geometry");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            uint64_t exp_total_fp32 = 0u;
            if (!checked_add_u64(exp_wire, ple_bytes, &exp_wire) ||
                !checked_add_u64(exp_wire, tok_bytes, &exp_wire) ||
                !checked_add_u64(exp_wire, nextn_bytes, &exp_wire) ||
                !checked_add_u64(exp_fp32, ple_bytes, &exp_fp32) ||
                !checked_add_u64(exp_fp32, tok_bytes, &exp_fp32) ||
                !checked_add_u64(exp_fp32, nextn_bytes, &exp_fp32) ||
                !checked_add_u64(exp_rec, ple_bytes, &exp_rec) ||
                !checked_add_u64((uint64_t)header_bytes, exp_fp32, &exp_total_fp32)) {
                set_err(err_buf, err_cap, "MHSP inspect: aggregate payload size overflow");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            if (tripi_hybrid_check_decoded_cap(exp_total_fp32, max_decoded, "MHSP inspect", err_buf, err_cap) != 0) {
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            if (exp_wire != (uint64_t)payload_bytes) {
                set_err(err_buf, err_cap, "MHSP inspect: payload_bytes %u != derived wire size %llu",
                        payload_bytes, (unsigned long long)exp_wire);
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            has_geom_bounds        = true;
            expanded_rec_bytes     = exp_rec;
            expanded_payload_bytes = exp_fp32;
        }
    }

    if (out_info) {
        out_info->state_format  = fmt;
        memcpy(out_info->magic, blob, 4u);
        out_info->magic[4u]     = '\0';
        out_info->version       = version;
        out_info->flags         = flags;
        out_info->header_bytes  = header_bytes;
        out_info->payload_bytes = payload_bytes;
        out_info->n_pos         = n_pos;
        out_info->tmax          = tmax;
        out_info->kv_type       = kv_type;
        tripi_sha256_hex(blob + 24u,  out_info->model_sha256);
        tripi_sha256_hex(blob + 56u,  out_info->tokenizer_sha256);
        tripi_sha256_hex(blob + 88u,  out_info->adapter_sha256);
        tripi_sha256_hex(blob + 120u, out_info->prefix_tokens_sha256);
        uint8_t acc = 0u;
        for (size_t i = 0u; i < TRIPI_SHA256_BYTES; i++) acc |= blob[88u + i];
        out_info->adapter_nonzero          = (acc != 0u);
        out_info->total_bytes              = len;
        out_info->recurrent_quant          = (uint8_t)rquant;
        out_info->has_geometry_bounds      = has_geom_bounds;
        out_info->expanded_recurrent_bytes = expanded_rec_bytes;
        out_info->expanded_payload_bytes   = expanded_payload_bytes;
    }
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_transfer_seal_v4_snapshot(
    TriPiCkptTransferManifest *m,
    const uint8_t *tv4s_blob,
    size_t tv4s_len,
    TriPiCkptV4SnapshotSummary *out_summary_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!m || !tv4s_blob || tv4s_len == 0u) {
        set_err(err_buf, err_cap, "seal_v4_snapshot: invalid argument");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    TriPiCkptV4SnapshotSummary sum;
    int rc = tripi_ckpt_v4_snapshot_parse(tv4s_blob, tv4s_len, &sum, NULL, 0u, NULL, err_buf, err_cap);
    if (rc != TRIPI_CKPT_XFER_OK) return rc;

    if (m->n_tokens > 0u && m->n_tokens != sum.position) {
        set_err(err_buf, err_cap, "seal_v4_snapshot: manifest n_tokens=%u != TV4S position=%u",
                m->n_tokens, sum.position);
        return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
    }
    m->state_format = TRIPI_CKPT_FMT_V4_SNAPSHOT;
    m->n_tokens = sum.position;
    m->kv_payload_bytes = (uint64_t)sum.header_and_kv_bytes;
    m->aux_state_bytes = (uint64_t)sum.last_hidden_bytes;
    m->recurrent_state_bytes = (uint64_t)sum.recurrent_bytes;

    if (sum.last_hidden_bytes > 0u) {
        m->flags |= TRIPI_CKPT_FLAG_HAS_AUX_STATE;
        tripi_sha256_bytes_hex(tv4s_blob + sum.last_hidden_offset, sum.last_hidden_bytes, m->aux_state_sha256);
    } else {
        m->flags &= ~TRIPI_CKPT_FLAG_HAS_AUX_STATE;
        tripi_ckpt_transfer_empty_state_digest(m->aux_state_sha256);
    }

    if (sum.recurrent_bytes > 0u) {
        m->flags |= TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE;
        tripi_sha256_bytes_hex(tv4s_blob + sum.recurrent_offset, sum.recurrent_bytes, m->recurrent_state_sha256);
    } else {
        m->flags &= ~TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE;
        tripi_ckpt_transfer_empty_state_digest(m->recurrent_state_sha256);
    }

    tripi_sha256_bytes_hex(tv4s_blob, tv4s_len, m->payload_sha256);
    m->state_complete = true;
    if (out_summary_opt) *out_summary_opt = sum;
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_transfer_seal_mkkv_v2(
    TriPiCkptTransferManifest *m,
    const uint8_t *mkkv_blob,
    size_t mkkv_len,
    TriPiCkptMkkvV2Info *out_info_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!m || !mkkv_blob || mkkv_len == 0u) {
        set_err(err_buf, err_cap, "seal_mkkv_v2: invalid argument");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    TriPiCkptMkkvV2Info info;
    int rc = tripi_ckpt_mkkv_v2_inspect(mkkv_blob, mkkv_len, &info, err_buf, err_cap);
    if (rc != TRIPI_CKPT_XFER_OK) return rc;

    if (m->n_tokens > 0u && m->n_tokens != info.n_tokens) {
        set_err(err_buf, err_cap, "seal_mkkv_v2: manifest n_tokens=%u != MKKV v2 n_tokens=%u",
                m->n_tokens, info.n_tokens);
        return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
    }

    m->state_format = TRIPI_CKPT_FMT_MKKV_V2;
    m->n_tokens = info.n_tokens;
    m->kv_payload_bytes = (uint64_t)mkkv_len;
    m->aux_state_bytes = 0u;
    m->recurrent_state_bytes = 0u;
    m->flags &= ~(TRIPI_CKPT_FLAG_HAS_AUX_STATE | TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE);
    tripi_ckpt_transfer_empty_state_digest(m->aux_state_sha256);
    tripi_ckpt_transfer_empty_state_digest(m->recurrent_state_sha256);
    tripi_sha256_bytes_hex(mkkv_blob, mkkv_len, m->payload_sha256);
    m->state_complete = true;
    if (out_info_opt) *out_info_opt = info;
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_transfer_seal_hybrid_page(
    TriPiCkptTransferManifest *m,
    const uint8_t *page_blob,
    size_t page_len,
    TriPiCkptHybridPageInfo *out_info_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!m || !page_blob || page_len == 0u) {
        set_err(err_buf, err_cap, "seal_hybrid_page: invalid argument");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    TriPiCkptHybridPageInfo info;
    int rc = tripi_ckpt_hybrid_page_inspect(page_blob, page_len, &info, err_buf, err_cap);
    if (rc != TRIPI_CKPT_XFER_OK) return rc;

    if (m->n_tokens > 0u && m->n_tokens != info.n_pos) {
        set_err(err_buf, err_cap, "seal_hybrid_page: manifest n_tokens=%u != %s n_pos=%u",
                m->n_tokens, info.magic, info.n_pos);
        return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
    }

    m->state_format = info.state_format;
    m->n_tokens = info.n_pos;
    memcpy(m->model_sha256, info.model_sha256, TRIPI_SHA256_HEX);
    memcpy(m->tokenizer_sha256, info.tokenizer_sha256, TRIPI_SHA256_HEX);
    memcpy(m->prefix_tokens_sha256, info.prefix_tokens_sha256, TRIPI_SHA256_HEX);
    if (info.adapter_nonzero) {
        memcpy(m->adapter_sha256, info.adapter_sha256, TRIPI_SHA256_HEX);
        m->flags |= TRIPI_CKPT_FLAG_HAS_ADAPTERS;
    } else {
        m->flags &= ~TRIPI_CKPT_FLAG_HAS_ADAPTERS;
        (void)tripi_ckpt_transfer_adapter_digest(NULL, 0u, m->adapter_sha256);
    }

    m->kv_payload_bytes = (uint64_t)info.header_bytes;
    m->aux_state_bytes = 0u;
    m->recurrent_state_bytes = (uint64_t)info.payload_bytes;
    m->flags &= ~TRIPI_CKPT_FLAG_HAS_AUX_STATE;
    m->flags |= TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE;
    tripi_ckpt_transfer_empty_state_digest(m->aux_state_sha256);
    tripi_sha256_bytes_hex(page_blob + info.header_bytes, info.payload_bytes, m->recurrent_state_sha256);
    tripi_sha256_bytes_hex(page_blob, page_len, m->payload_sha256);
    m->state_complete = true;
    if (out_info_opt) *out_info_opt = info;
    return TRIPI_CKPT_XFER_OK;
}

static int ckpt_validate_payload_impl(
    TriPiCkptStateFormat fmt,
    const TriPiCkptTransferManifest *m_opt,
    const void *payload_data,
    size_t payload_len,
    TriPiCkptHybridPageInfo *out_hinfo_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (out_hinfo_opt) memset(out_hinfo_opt, 0, sizeof(*out_hinfo_opt));
    if (!payload_data || payload_len == 0u || !is_valid_state_format(fmt)) {
        set_err(err_buf, err_cap, "validate_payload: invalid argument or state_format");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    const uint8_t *bytes = (const uint8_t *)payload_data;

    if (fmt == TRIPI_CKPT_FMT_RAW_KV_V1) {
        return TRIPI_CKPT_XFER_OK;
    }

    if (fmt == TRIPI_CKPT_FMT_V4_SNAPSHOT) {
        TriPiCkptV4SnapshotSummary sum;
        int rc = tripi_ckpt_v4_snapshot_parse(bytes, payload_len, &sum, NULL, 0u, NULL, err_buf, err_cap);
        if (rc != TRIPI_CKPT_XFER_OK) return rc;
        if (m_opt) {
            if (sum.position != m_opt->n_tokens) {
                set_err(err_buf, err_cap, "TV4S position %u != manifest n_tokens %u",
                        sum.position, m_opt->n_tokens);
                return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
            }
            if ((uint64_t)sum.header_and_kv_bytes != m_opt->kv_payload_bytes ||
                (uint64_t)sum.last_hidden_bytes != m_opt->aux_state_bytes ||
                (uint64_t)sum.recurrent_bytes != m_opt->recurrent_state_bytes) {
                set_err(err_buf, err_cap, "TV4S section byte counts do not match manifest");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
            if (sum.last_hidden_bytes > 0u) {
                char aux_hex[TRIPI_SHA256_HEX];
                tripi_sha256_bytes_hex(bytes + sum.last_hidden_offset, sum.last_hidden_bytes, aux_hex);
                if (!tripi_ckpt_ct_eq(aux_hex, m_opt->aux_state_sha256, 64u)) {
                    set_err(err_buf, err_cap, "TV4S last_hidden SHA-256 mismatch vs manifest aux_state_sha256");
                    return TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH;
                }
            }
            if (sum.recurrent_bytes > 0u) {
                char rec_hex[TRIPI_SHA256_HEX];
                tripi_sha256_bytes_hex(bytes + sum.recurrent_offset, sum.recurrent_bytes, rec_hex);
                if (!tripi_ckpt_ct_eq(rec_hex, m_opt->recurrent_state_sha256, 64u)) {
                    set_err(err_buf, err_cap, "TV4S recurrent SHA-256 mismatch vs manifest recurrent_state_sha256");
                    return TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH;
                }
            }
        }
        return TRIPI_CKPT_XFER_OK;
    }

    if (fmt == TRIPI_CKPT_FMT_MKKV_V2) {
        TriPiCkptMkkvV2Info info;
        int rc = tripi_ckpt_mkkv_v2_inspect(bytes, payload_len, &info, err_buf, err_cap);
        if (rc != TRIPI_CKPT_XFER_OK) return rc;
        if (m_opt) {
            if (info.n_tokens != m_opt->n_tokens) {
                set_err(err_buf, err_cap, "MKKV v2 n_tokens %u != manifest n_tokens %u",
                        info.n_tokens, m_opt->n_tokens);
                return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
            }
            if ((uint64_t)payload_len != m_opt->kv_payload_bytes ||
                m_opt->aux_state_bytes != 0u || m_opt->recurrent_state_bytes != 0u) {
                set_err(err_buf, err_cap, "MKKV v2 byte accounting mismatch with manifest");
                return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
            }
        }
        return TRIPI_CKPT_XFER_OK;
    }

    /* HYBRID_CHSP_V1 / HYBRID_MHSP_V1 */
    TriPiCkptHybridPageInfo hinfo;
    int rc = tripi_ckpt_hybrid_page_inspect(bytes, payload_len, &hinfo, err_buf, err_cap);
    if (rc != TRIPI_CKPT_XFER_OK) return rc;
    if (hinfo.state_format != fmt) {
        set_err(err_buf, err_cap, "hybrid payload magic '%s' does not match manifest state_format '%s'",
                hinfo.magic, tripi_ckpt_state_format_name(fmt));
        return TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH;
    }
    if (m_opt) {
        if (hinfo.n_pos != m_opt->n_tokens) {
            set_err(err_buf, err_cap, "%s n_pos %u != manifest n_tokens %u",
                    hinfo.magic, hinfo.n_pos, m_opt->n_tokens);
            return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
        }
        if ((uint64_t)hinfo.header_bytes != m_opt->kv_payload_bytes ||
            m_opt->aux_state_bytes != 0u ||
            (uint64_t)hinfo.payload_bytes != m_opt->recurrent_state_bytes) {
            set_err(err_buf, err_cap, "%s header/payload byte sizes do not match manifest", hinfo.magic);
            return TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID;
        }
        if (!tripi_ckpt_ct_eq(hinfo.model_sha256, m_opt->model_sha256, 64u)) {
            set_err(err_buf, err_cap, "%s embedded model_fingerprint != manifest model_sha256", hinfo.magic);
            return TRIPI_CKPT_XFER_ERR_MODEL_MISMATCH;
        }
        if (!tripi_ckpt_ct_eq(hinfo.tokenizer_sha256, m_opt->tokenizer_sha256, 64u)) {
            set_err(err_buf, err_cap, "%s embedded tokenizer_fingerprint != manifest tokenizer_sha256", hinfo.magic);
            return TRIPI_CKPT_XFER_ERR_TOKENIZER_MISMATCH;
        }
        if (!tripi_ckpt_ct_eq(hinfo.prefix_tokens_sha256, m_opt->prefix_tokens_sha256, 64u)) {
            set_err(err_buf, err_cap, "%s embedded prefix_token_sha256 != manifest prefix_tokens_sha256", hinfo.magic);
            return TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH;
        }
        if (hinfo.adapter_nonzero) {
            if ((m_opt->flags & TRIPI_CKPT_FLAG_HAS_ADAPTERS) == 0u ||
                !tripi_ckpt_ct_eq(hinfo.adapter_sha256, m_opt->adapter_sha256, 64u)) {
                set_err(err_buf, err_cap, "%s embedded adapter_fingerprint != manifest adapter_sha256", hinfo.magic);
                return TRIPI_CKPT_XFER_ERR_ADAPTER_MISMATCH;
            }
        } else {
            char empty_adp[TRIPI_SHA256_HEX];
            (void)tripi_ckpt_transfer_adapter_digest(NULL, 0u, empty_adp);
            if ((m_opt->flags & TRIPI_CKPT_FLAG_HAS_ADAPTERS) != 0u ||
                !tripi_ckpt_ct_eq(empty_adp, m_opt->adapter_sha256, 64u)) {
                set_err(err_buf, err_cap, "%s has no adapter but manifest declares adapter metadata", hinfo.magic);
                return TRIPI_CKPT_XFER_ERR_ADAPTER_MISMATCH;
            }
        }
        char rec_hex[TRIPI_SHA256_HEX];
        tripi_sha256_bytes_hex(bytes + hinfo.header_bytes, hinfo.payload_bytes, rec_hex);
        if (!tripi_ckpt_ct_eq(rec_hex, m_opt->recurrent_state_sha256, 64u)) {
            set_err(err_buf, err_cap, "%s payload SHA-256 != manifest recurrent_state_sha256", hinfo.magic);
            return TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH;
        }
    }
    if (out_hinfo_opt) *out_hinfo_opt = hinfo;
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_transfer_validate_payload(
    TriPiCkptStateFormat fmt,
    const TriPiCkptTransferManifest *m_opt,
    const void *payload_data,
    size_t payload_len,
    char *err_buf,
    size_t err_cap
) {
    return ckpt_validate_payload_impl(fmt, m_opt, payload_data, payload_len, NULL, err_buf, err_cap);
}

int tripi_ckpt_transfer_sign_export_req(
    const uint8_t *peer_secret,
    size_t secret_len,
    const char *requester_peer_id,
    const char *model,
    const char *tenant_id,
    const char *prefix_digest,
    const char *handle,
    uint64_t timestamp_ms,
    char out_hmac_hex[TRIPI_SHA256_HEX]
) {
    if (!peer_secret || secret_len < TRIPI_CKPT_XFER_MIN_SECRET_BYTES || !out_hmac_hex) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    const char *pid = requester_peer_id ? requester_peer_id : "";
    const char *mod = model ? model : "";
    const char *tid = tenant_id ? tenant_id : "";
    const char *pfx = prefix_digest ? prefix_digest : "";
    const char *hdl = handle ? handle : "";

    char msg[1024];
    int n = snprintf(msg, sizeof(msg),
                     "tripi.ckpt.export_req.v1|%s|%s|%s|%s|%s|%llu",
                     pid, mod, tid, pfx, hdl, (unsigned long long)timestamp_ms);
    if (n <= 0 || (size_t)n >= sizeof(msg)) {
        out_hmac_hex[0] = '\0';
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    return tripi_ckpt_hmac_sha256_hex(peer_secret, secret_len, msg, (size_t)n, out_hmac_hex);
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

    /* 3. Reject unknown flag bits and invalid state_format fail-closed */
    if ((m->flags & ~TRIPI_CKPT_FLAG_ALLOWED_MASK) != 0u) {
        set_err(err_buf, err_cap, "unrecognized manifest flags 0x%08x",
                m->flags & ~TRIPI_CKPT_FLAG_ALLOWED_MASK);
        return TRIPI_CKPT_XFER_ERR_UNKNOWN_FLAGS;
    }
    if (!is_valid_state_format(m->state_format)) {
        set_err(err_buf, err_cap, "unsupported manifest state_format %d", (int)m->state_format);
        return TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH;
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

    /* 8. Provenance, tenant, optional handle & generation fields */
    if (!is_safe_ascii_id(m->tenant_id, sizeof(m->tenant_id), true, NULL)) {
        set_err(err_buf, err_cap, "invalid characters in tenant_id");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if (!is_safe_ascii_id(m->source_peer_id, sizeof(m->source_peer_id), false, NULL)) {
        set_err(err_buf, err_cap, "missing or invalid source_peer_id");
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    if (!is_safe_ascii_id(m->handle, sizeof(m->handle), true, NULL)) {
        set_err(err_buf, err_cap, "invalid characters or length in manifest handle");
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
    sha256_feed_u32_le(&h, (uint32_t)m->state_format);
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
    if (m->handle[0] != '\0') {
        static const char htag[] = "tripi.ckpt.handle.v1";
        tripi_sha256_update(&h, htag, sizeof(htag));
        sha256_feed_len_str(&h, m->handle, sizeof(m->handle));
    }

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

    /* 3. Optional full payload byte-length, SHA-256, and live wire-format verification */
    bool have_hybrid_info = false;
    TriPiCkptHybridPageInfo hybrid_info;
    memset(&hybrid_info, 0, sizeof(hybrid_info));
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
        rc = ckpt_validate_payload_impl(m->state_format, m, payload_data, payload_len,
                                        &hybrid_info, err_buf, err_cap);
        if (rc != TRIPI_CKPT_XFER_OK) {
            return rc;
        }
        if (m->state_format == TRIPI_CKPT_FMT_HYBRID_CHSP_V1 ||
            m->state_format == TRIPI_CKPT_FMT_HYBRID_MHSP_V1) {
            have_hybrid_info = true;
        }
    }

    if (!expect) {
        return TRIPI_CKPT_XFER_OK;
    }

    /* 3b. Expected live state format check */
    if (expect->check_state_format && m->state_format != expect->expected_state_format) {
        set_err(err_buf, err_cap, "state_format '%s' != expected '%s'",
                tripi_ckpt_state_format_name(m->state_format),
                tripi_ckpt_state_format_name(expect->expected_state_format));
        return TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH;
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
            bool is_hybrid_page = (m->state_format == TRIPI_CKPT_FMT_HYBRID_CHSP_V1 ||
                                   m->state_format == TRIPI_CKPT_FMT_HYBRID_MHSP_V1);
            bool has_rec_flag = ((m->flags & TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE) != 0u);
            uint64_t effective_rec_bytes = m->recurrent_state_bytes;
            bool rec_ok = false;
            if (has_rec_flag) {
                if (is_hybrid_page) {
                    if (have_hybrid_info && hybrid_info.has_geometry_bounds) {
                        /* Compare destination's required FP32 recurrent state bytes against the
                         * exact FP32-expanded recurrent state bytes derived from the validated
                         * CHSP/MHSP family geometry (handles both v1 FP32 and v2 Int8Group32/BF16
                         * whose wire payload is 2x-3.76x smaller than FP32). */
                        effective_rec_bytes = hybrid_info.expanded_recurrent_bytes;
                        rec_ok = (effective_rec_bytes >= (uint64_t)expect->dst_alloc->recurrent_state_bytes);
                    } else if (have_hybrid_info) {
                        effective_rec_bytes = hybrid_info.expanded_payload_bytes;
                        rec_ok = (effective_rec_bytes >= (uint64_t)expect->dst_alloc->recurrent_state_bytes);
                    } else {
                        rec_ok = (m->recurrent_state_bytes >= (uint64_t)expect->dst_alloc->recurrent_state_bytes);
                    }
                } else {
                    rec_ok = (m->recurrent_state_bytes == (uint64_t)expect->dst_alloc->recurrent_state_bytes);
                }
            }
            if (!rec_ok) {
                set_err(err_buf, err_cap,
                        "destination requires %zu recurrent_state_bytes; checkpoint has %llu (incomplete)",
                        expect->dst_alloc->recurrent_state_bytes,
                        (unsigned long long)effective_rec_bytes);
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
    tripi_jb_puts(&jb, ",\"state_format\":");
    tripi_jb_cstr(&jb, tripi_ckpt_state_format_name(m->state_format));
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
    if (m->handle[0] != '\0') {
        tripi_jb_puts(&jb, ",\"handle\":");
        tripi_jb_cstr(&jb, m->handle);
    }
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
        "magic", "format_version", "flags", "state_format", "state_complete",
        "model_sha256", "tokenizer_sha256", "adapter_sha256",
        "kv_layout", "n_tokens", "prefix_tokens_sha256",
        "aux_state_sha256", "recurrent_state_sha256",
        "kv_payload_bytes", "aux_state_bytes", "recurrent_state_bytes",
        "payload_sha256", "tenant_id", "source_peer_id", "handle",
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

    out_m->state_format = TRIPI_CKPT_FMT_RAW_KV_V1;
    if (tripi_json_get(root, "state_format") != NULL) {
        char sf_str[32];
        if (!json_req_str(root, "state_format", sf_str, sizeof(sf_str)) ||
            tripi_ckpt_state_format_parse(sf_str, &out_m->state_format) != TRIPI_CKPT_XFER_OK) {
            tripi_json_free(root);
            set_err(err_buf, err_cap, "invalid or unsupported state_format in manifest JSON");
            return TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH;
        }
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

    out_m->handle[0] = '\0';
    if (tripi_json_get(root, "handle") != NULL) {
        if (!json_req_str(root, "handle", out_m->handle, sizeof(out_m->handle))) {
            tripi_json_free(root);
            set_err(err_buf, err_cap, "invalid handle in manifest JSON");
            return TRIPI_CKPT_XFER_ERR_INVALID;
        }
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
    char     source_peer_id[TRIPI_CKPT_XFER_PEER_ID_MAX];
    char     tenant_id[TRIPI_CKPT_XFER_TENANT_MAX];
    uint64_t page_id;
    uint64_t generation;      /* Last committed generation (0 while initial reservation is uncommitted) */
    bool     in_flight;       /* Active two-phase reservation prevents concurrent replay races */
    uint64_t in_flight_gen;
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

static bool gen_slot_matches(const TriPiCkptGenSlot *s,
                             const char *pid,
                             const char *tid,
                             uint64_t page_id) {
    return s->used &&
           s->page_id == page_id &&
           strcmp(s->source_peer_id, pid) == 0 &&
           strcmp(s->tenant_id, tid) == 0;
}

int tripi_ckpt_gen_guard_check_and_advance_peer(
    TriPiCkptGenerationGuard *guard,
    const char *source_peer_id,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t generation
) {
    if (!guard || generation == 0u) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    const char *pid = source_peer_id ? source_peer_id : "";
    const char *tid = tenant_id ? tenant_id : "";
    if (!is_safe_ascii_id(pid, TRIPI_CKPT_XFER_PEER_ID_MAX, true, NULL) ||
        !is_safe_ascii_id(tid, TRIPI_CKPT_XFER_TENANT_MAX, true, NULL)) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    pthread_mutex_lock(&guard->mu);

    size_t free_idx = guard->cap;
    size_t lru_idx = guard->cap;
    uint64_t lru_seq = UINT64_MAX;

    for (size_t i = 0u; i < guard->cap; i++) {
        TriPiCkptGenSlot *s = &guard->slots[i];
        if (!s->used) {
            if (free_idx == guard->cap) free_idx = i;
            continue;
        }
        if (gen_slot_matches(s, pid, tid, page_id)) {
            if (generation <= s->generation ||
                (s->in_flight && generation <= s->in_flight_gen)) {
                pthread_mutex_unlock(&guard->mu);
                return TRIPI_CKPT_XFER_ERR_STALE_GENERATION;
            }
            s->generation = generation;
            s->access_seq = ++guard->access_clock;
            pthread_mutex_unlock(&guard->mu);
            return TRIPI_CKPT_XFER_OK;
        }
        if (!s->in_flight && s->access_seq < lru_seq) {
            lru_seq = s->access_seq;
            lru_idx = i;
        }
    }

    size_t target = (free_idx < guard->cap) ? free_idx : lru_idx;
    if (target >= guard->cap) {
        pthread_mutex_unlock(&guard->mu);
        return TRIPI_CKPT_XFER_ERR_STALE_GENERATION;
    }
    TriPiCkptGenSlot *dst = &guard->slots[target];
    memset(dst, 0, sizeof(*dst));
    dst->used = true;
    snprintf(dst->source_peer_id, sizeof(dst->source_peer_id), "%s", pid);
    snprintf(dst->tenant_id, sizeof(dst->tenant_id), "%s", tid);
    dst->page_id = page_id;
    dst->generation = generation;
    dst->access_seq = ++guard->access_clock;

    pthread_mutex_unlock(&guard->mu);
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_gen_guard_reserve_peer(
    TriPiCkptGenerationGuard *guard,
    const char *source_peer_id,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t generation
) {
    if (!guard || generation == 0u) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    const char *pid = source_peer_id ? source_peer_id : "";
    const char *tid = tenant_id ? tenant_id : "";
    if (!is_safe_ascii_id(pid, TRIPI_CKPT_XFER_PEER_ID_MAX, true, NULL) ||
        !is_safe_ascii_id(tid, TRIPI_CKPT_XFER_TENANT_MAX, true, NULL)) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    pthread_mutex_lock(&guard->mu);

    size_t free_idx = guard->cap;
    size_t lru_idx = guard->cap;
    uint64_t lru_seq = UINT64_MAX;

    for (size_t i = 0u; i < guard->cap; i++) {
        TriPiCkptGenSlot *s = &guard->slots[i];
        if (!s->used) {
            if (free_idx == guard->cap) free_idx = i;
            continue;
        }
        if (gen_slot_matches(s, pid, tid, page_id)) {
            if (s->in_flight || generation <= s->generation) {
                pthread_mutex_unlock(&guard->mu);
                return TRIPI_CKPT_XFER_ERR_STALE_GENERATION;
            }
            s->in_flight = true;
            s->in_flight_gen = generation;
            s->access_seq = ++guard->access_clock;
            pthread_mutex_unlock(&guard->mu);
            return TRIPI_CKPT_XFER_OK;
        }
        if (!s->in_flight && s->access_seq < lru_seq) {
            lru_seq = s->access_seq;
            lru_idx = i;
        }
    }

    size_t target = (free_idx < guard->cap) ? free_idx : lru_idx;
    if (target >= guard->cap) {
        pthread_mutex_unlock(&guard->mu);
        return TRIPI_CKPT_XFER_ERR_STALE_GENERATION;
    }
    TriPiCkptGenSlot *dst = &guard->slots[target];
    memset(dst, 0, sizeof(*dst));
    dst->used = true;
    snprintf(dst->source_peer_id, sizeof(dst->source_peer_id), "%s", pid);
    snprintf(dst->tenant_id, sizeof(dst->tenant_id), "%s", tid);
    dst->page_id = page_id;
    dst->generation = 0ULL;
    dst->in_flight = true;
    dst->in_flight_gen = generation;
    dst->access_seq = ++guard->access_clock;

    pthread_mutex_unlock(&guard->mu);
    return TRIPI_CKPT_XFER_OK;
}

int tripi_ckpt_gen_guard_commit_peer(
    TriPiCkptGenerationGuard *guard,
    const char *source_peer_id,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t generation
) {
    if (!guard || generation == 0u) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }
    const char *pid = source_peer_id ? source_peer_id : "";
    const char *tid = tenant_id ? tenant_id : "";
    if (!is_safe_ascii_id(pid, TRIPI_CKPT_XFER_PEER_ID_MAX, true, NULL) ||
        !is_safe_ascii_id(tid, TRIPI_CKPT_XFER_TENANT_MAX, true, NULL)) {
        return TRIPI_CKPT_XFER_ERR_INVALID;
    }

    pthread_mutex_lock(&guard->mu);
    for (size_t i = 0u; i < guard->cap; i++) {
        TriPiCkptGenSlot *s = &guard->slots[i];
        if (gen_slot_matches(s, pid, tid, page_id)) {
            if (s->in_flight && s->in_flight_gen == generation) {
                if (generation > s->generation) {
                    s->generation = generation;
                }
                s->in_flight = false;
                s->in_flight_gen = 0ULL;
                s->access_seq = ++guard->access_clock;
                pthread_mutex_unlock(&guard->mu);
                return TRIPI_CKPT_XFER_OK;
            }
            break;
        }
    }
    pthread_mutex_unlock(&guard->mu);
    return TRIPI_CKPT_XFER_ERR_STALE_GENERATION;
}

void tripi_ckpt_gen_guard_abort_peer(
    TriPiCkptGenerationGuard *guard,
    const char *source_peer_id,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t generation
) {
    if (!guard || generation == 0u) return;
    const char *pid = source_peer_id ? source_peer_id : "";
    const char *tid = tenant_id ? tenant_id : "";
    if (!is_safe_ascii_id(pid, TRIPI_CKPT_XFER_PEER_ID_MAX, true, NULL) ||
        !is_safe_ascii_id(tid, TRIPI_CKPT_XFER_TENANT_MAX, true, NULL)) {
        return;
    }

    pthread_mutex_lock(&guard->mu);
    for (size_t i = 0u; i < guard->cap; i++) {
        TriPiCkptGenSlot *s = &guard->slots[i];
        if (gen_slot_matches(s, pid, tid, page_id)) {
            if (s->in_flight && s->in_flight_gen == generation) {
                s->in_flight = false;
                s->in_flight_gen = 0ULL;
                if (s->generation == 0ULL) {
                    memset(s, 0, sizeof(*s));
                }
            }
            break;
        }
    }
    pthread_mutex_unlock(&guard->mu);
}

bool tripi_ckpt_gen_guard_peek_peer(
    TriPiCkptGenerationGuard *guard,
    const char *source_peer_id,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t *out_generation
) {
    if (!guard) return false;
    const char *pid = source_peer_id ? source_peer_id : "";
    const char *tid = tenant_id ? tenant_id : "";
    if (!is_safe_ascii_id(pid, TRIPI_CKPT_XFER_PEER_ID_MAX, true, NULL) ||
        !is_safe_ascii_id(tid, TRIPI_CKPT_XFER_TENANT_MAX, true, NULL)) {
        return false;
    }
    pthread_mutex_lock(&guard->mu);
    for (size_t i = 0u; i < guard->cap; i++) {
        const TriPiCkptGenSlot *s = &guard->slots[i];
        if (gen_slot_matches(s, pid, tid, page_id) && s->generation > 0ULL) {
            if (out_generation) *out_generation = s->generation;
            pthread_mutex_unlock(&guard->mu);
            return true;
        }
    }
    pthread_mutex_unlock(&guard->mu);
    return false;
}

int tripi_ckpt_gen_guard_check_and_advance(
    TriPiCkptGenerationGuard *guard,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t generation
) {
    return tripi_ckpt_gen_guard_check_and_advance_peer(
        guard, "", tenant_id, page_id, generation);
}

bool tripi_ckpt_gen_guard_peek(
    TriPiCkptGenerationGuard *guard,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t *out_generation
) {
    return tripi_ckpt_gen_guard_peek_peer(
        guard, "", tenant_id, page_id, out_generation);
}
