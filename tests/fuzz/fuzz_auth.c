/*
 * fuzz_auth.c - libFuzzer + standalone ASan+UBSan+LSan replay target for H2
 *               auth config parsing, credential header parsing, CORS preflight,
 *               access policy enforcement, and quota lease invariants.
 *
 * Input dispatch (first byte selects mode so a single corpus covers every entry point):
 *   mode 0 (b0 % 3 == 0): Parse payload as strict --auth-config JSON via
 *                         tripi_auth_init_from_json(); if valid, assert invariants
 *                         (1..64 keys, recall_allowed==false, quota exact-once lease).
 *   mode 1 (b0 % 3 == 1): Parse payload as CRLF HTTP header block via
 *                         tripi_auth_parse_header_block() and run full authorization,
 *                         CORS preflight, and tenant resolution against a scoped TriPiAuth.
 *   mode 2 (b0 % 3 == 2): Split payload into (method, path, raw headers, body_tenant)
 *                         and exercise route classification, credential parsing,
 *                         key_sha256/tenant validators, and CORS formatting.
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_auth.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread
 */
#define _GNU_SOURCE

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_auth.h"
#include "tripi_hash.h"

#define FUZZ_AUTH_MAX_INPUT (128u * 1024u)

static const char *const FUZZ_ROUTES[] = {
    "/health",
    "/ready",
    "/v1/chat/completions",
    "/metrics",
    "/metrics/prometheus",
    "/v1/admin/drain",
    "/api/delete",
    "/v1/recall/query",
};

static const char *const FUZZ_METHODS[] = {
    "GET", "POST", "OPTIONS", "DELETE", "HEAD"
};

static int init_ref_auth(TriPiAuth *auth) {
    static const char REF_CFG[] =
        "{"
        "  \"version\": 1,"
        "  \"admin_enabled\": true,"
        "  \"cors\": {"
        "    \"allowed_origins\": [\"https://app.example.com\"],"
        "    \"allowed_methods\": [\"GET\", \"POST\", \"OPTIONS\"],"
        "    \"allowed_headers\": [\"Authorization\", \"Content-Type\", \"X-API-Key\", \"X-Tenant-Id\", \"X-TriPi-Tenant\"],"
        "    \"allow_credentials\": false,"
        "    \"max_age_seconds\": 600"
        "  },"
        "  \"keys\": ["
        "    {\"key_id\":\"inf\",\"key_sha256\":\"2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae\","
        "     \"tenant_id\":\"acme\",\"scopes\":[\"inference\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000},"
        "    {\"key_id\":\"adm\",\"key_sha256\":\"fcde2b2edba56bf408601fb721fe9b5c338d10ee429ea04fae5511b68fbf8fb9\","
        "     \"tenant_id\":\"ops\",\"scopes\":[\"admin\",\"metrics\"],\"rpm\":10,\"max_concurrent\":2,\"tpm\":1000}"
        "  ]"
        "}";
    /* Note: first digest is SHA-256("foo"), second is SHA-256("bar") */
    char err[128] = {0};
    return tripi_auth_init_from_json(auth, REF_CFG, sizeof(REF_CFG) - 1u, err, sizeof(err));
}

static void fuzz_config_mode(const uint8_t *payload, size_t len) {
    char *copy = (char *)malloc(len ? len : 1u);
    if (!copy) return;
    if (len > 0u) memcpy(copy, payload, len);

    TriPiAuth auth = {0};
    char err[160] = {0};
    int rc = tripi_auth_init_from_json(&auth, copy, len, err, sizeof(err));
    free(copy);

    if (rc == 0) {
        /* Assert core invariants on any accepted scoped config */
        size_t nk = tripi_auth_key_count(&auth);
        size_t nt = tripi_auth_tenant_count(&auth);
        if (nk == 0u || nk > TRIPI_AUTH_MAX_KEYS || nt == 0u || nt > TRIPI_AUTH_MAX_TENANTS) {
            abort();
        }
        int r_st = 0;
        if (tripi_auth_recall_allowed(&auth, &r_st, err, sizeof(err)) || r_st != 403) {
            abort();
        }
        TriPiAuthCorsDecision cd;
        (void)tripi_auth_eval_cors_preflight_parts(&auth, "https://app.example.com", "POST",
                                                   "Authorization", 0u, &cd);
        if (cd.allowed) {
            char hbuf[1024];
            (void)tripi_auth_format_cors_headers(&cd, hbuf, sizeof(hbuf));
        }

        /* Exercise unacquired release guard */
        TriPiAuthQuotaLease unacq;
        tripi_auth_quota_lease_init(&unacq);
        if (tripi_auth_quota_release(&unacq) != TRIPI_AUTH_LEASE_ERR_NOT_ACQUIRED) {
            abort();
        }
    }
    tripi_auth_destroy(&auth);
}

static void fuzz_header_mode(const uint8_t *payload, size_t len, uint8_t sel) {
    TriPiAuth auth = {0};
    if (init_ref_auth(&auth) != 0) abort();

    TriPiAuthExtractedHeaders ext;
    char err[160] = {0};
    (void)tripi_auth_parse_header_block((const char *)payload, len, &ext, err, sizeof(err));

    const char *method = FUZZ_METHODS[sel % (sizeof(FUZZ_METHODS) / sizeof(FUZZ_METHODS[0]))];
    const char *route  = FUZZ_ROUTES[(sel >> 3) % (sizeof(FUZZ_ROUTES) / sizeof(FUZZ_ROUTES[0]))];

    TriPiAuthPrincipal p;
    TriPiHttpAuthzDecision dec;
    int arc = tripi_auth_authorize_extracted(&auth, method, route, 0u, &ext, NULL, &p, &dec);
    if (arc == 0 && p.authenticated) {
        /* If authenticated in scoped mode, exercise quota lease exact-once lifecycle */
        TriPiAuthQuotaLease lease;
        tripi_auth_quota_lease_init(&lease);
        TriPiAuthQuotaResult qr;
        if (tripi_auth_quota_acquire(&auth, &p, 50u, &lease, &qr) == TRIPI_AUTH_QUOTA_OK) {
            if (tripi_auth_quota_reconcile(&lease, 10u, 15u) != TRIPI_AUTH_LEASE_OK) abort();
            if (tripi_auth_quota_reconcile(&lease, 1u, 1u) != TRIPI_AUTH_LEASE_ERR_ALREADY_RECONCILED) abort();
            if (tripi_auth_quota_release(&lease) != TRIPI_AUTH_LEASE_OK) abort();
            if (tripi_auth_quota_release(&lease) != TRIPI_AUTH_LEASE_ERR_ALREADY_RELEASED) abort();
            TriPiAuthQuotaSnapshot snap;
            if (tripi_auth_tenant_quota_snapshot(&auth, p.tenant_id, &snap) != 0 || snap.in_flight != 0u) {
                abort();
            }
        }
        char eff[64];
        int st = 0;
        (void)tripi_auth_resolve_tenant_parts(&auth, &p,
                                              ext.has_tenant_hdr ? ext.tenant_hdr : NULL,
                                              ext.has_tenant_hdr ? strlen(ext.tenant_hdr) : 0u,
                                              false,
                                              (const char *)payload, len < 80u ? len : 80u,
                                              NULL, eff, sizeof(eff), &st, err, sizeof(err));
        char lid[256];
        (void)tripi_auth_principal_log_id(&p, lid, sizeof(lid));
    }

    tripi_auth_destroy(&auth);
}

static void fuzz_validators_mode(const uint8_t *payload, size_t len) {
    /* Pure validators + route classifier + direct CORS parts */
    (void)tripi_auth_tenant_id_valid((const char *)payload, len);
    uint8_t dig[TRIPI_SHA256_BYTES];
    char err[128] = {0};
    (void)tripi_auth_parse_key_sha256((const char *)payload, len, dig, err, sizeof(err));

    size_t slen = len < 128u ? len : 128u;
    char sbuf[129];
    if (slen > 0u) memcpy(sbuf, payload, slen);
    sbuf[slen] = '\0';
    (void)tripi_auth_classify_route("GET", sbuf, NULL);
    (void)tripi_auth_classify_route("POST", sbuf, NULL);

    TriPiAuth auth = {0};
    if (init_ref_auth(&auth) == 0) {
        TriPiAuthCorsDecision cd;
        (void)tripi_auth_eval_cors_preflight_parts(&auth, sbuf, "POST", sbuf, 0u, &cd);
        char orig_out[256];
        bool vary = false, creds = false;
        (void)tripi_auth_eval_cors_origin(&auth, sbuf, orig_out, sizeof(orig_out), &vary, &creds);
        tripi_auth_destroy(&auth);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size == 0u || size > FUZZ_AUTH_MAX_INPUT) return 0;

    uint8_t sel = data[0];
    const uint8_t *payload = data + 1u;
    size_t plen = size - 1u;

    /* Always run raw JSON config parser directly if input starts with '{' (convenient for JSON seeds) */
    if (data[0] == '{') {
        fuzz_config_mode(data, size);
        return 0;
    }

    switch (sel % 3u) {
        case 0u:
            fuzz_config_mode(payload, plen);
            break;
        case 1u:
            fuzz_header_mode(payload, plen, sel);
            break;
        default:
            fuzz_validators_mode(payload, plen);
            break;
    }
    return 0;
}
