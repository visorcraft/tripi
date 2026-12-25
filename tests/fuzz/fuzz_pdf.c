/*
 * fuzz_pdf.c - libFuzzer + standalone sanitizer replay harness for D7
 *              (Bounded PDF extractor, pure-C11 RFC 1950/1951 bounded inflate,
 *               untrusted provenance block framing, JSON serialization, and
 *               R2 private conversation scope enforcement).
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_pdf.c csrc/tripi_pdf.c csrc/tripi_json.c csrc/tripi_hash.c -lm
 */
#define _GNU_SOURCE

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_pdf.h"

#define FUZZ_PDF_MAX_INPUT (64u * 1024u)

static bool fuzz_is_hex64(const char *s) {
    if (!s) return false;
    for (size_t i = 0u; i < 64u; i++) {
        char c = s[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return s[64] == '\0';
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > FUZZ_PDF_MAX_INPUT) return 0;

    char err_buf[256];

    /* 1. Exercise pure-C11 bounded inflate directly on raw input bytes */
    if (size >= 6u) {
        uint8_t *inf_out = NULL;
        size_t   inf_len = 0u;
        TriPiPdfError ierr = tripi_pdf_inflate_bounded(
            data, size, 4096u, 16u, &inf_out, &inf_len, err_buf, sizeof(err_buf));
        if (ierr == TRIPI_PDF_OK) {
            if (!inf_out || inf_len > 4096u || inf_len > size * 16u) abort();
            free(inf_out);
        } else {
            if (inf_out != NULL) abort();
        }
    }

    /* 2. Exercise full bounded PDF extractor with tight fuzz budgets */
    TriPiPdfConfig cfg;
    tripi_pdf_config_default(&cfg);
    cfg.enabled                  = true;
    cfg.max_file_bytes           = FUZZ_PDF_MAX_INPUT;
    cfg.max_objects              = 256u;
    cfg.max_xref_sections        = 8u;
    cfg.max_depth                = 16u;
    cfg.max_pages                = 16u;
    cfg.max_page_chars           = 4096u;
    cfg.max_total_chars          = 16384u;
    cfg.max_stream_decoded_bytes = 32768u;
    cfg.max_total_decoded_bytes  = 65536u;
    cfg.max_expansion_ratio      = 16u;
    cfg.max_filter_chain         = 4u;
    cfg.max_parse_steps          = 50000u;

    TriPiPdfDocument doc;
    TriPiPdfError err = tripi_pdf_extract(data, size, &cfg, &doc, err_buf, sizeof(err_buf));
    if (err == TRIPI_PDF_OK) {
        /* Assert structural & provenance invariants on every extracted PDF */
        if (doc.page_count == 0u || doc.page_count > cfg.max_pages) abort();
        if (!fuzz_is_hex64(doc.source_sha256_hex)) abort();

        for (size_t i = 0u; i < doc.page_count; i++) {
            const TriPiPdfPage *pg = &doc.pages[i];
            if (pg->page_num != (uint32_t)(i + 1u)) abort();
            if (!pg->text) abort();
            if (strlen(pg->text) != pg->text_len) abort(); /* Zero embedded NULs */
            if (pg->char_count > cfg.max_page_chars) abort();
            if (!fuzz_is_hex64(pg->sha256_hex)) abort();
        }

        /* Untrusted block formatting: must enclose with matching CSPRNG BEGIN/END nonces
         * and zero stripped BiDi/zero-width characters or spoofed delimiters. */
        char *block = NULL;
        size_t block_len = 0u;
        TriPiPdfError ferr = tripi_pdf_format_untrusted_block(
            &doc, "fuzz_input.pdf", 8192u, &block, &block_len, err_buf, sizeof(err_buf));
        if (ferr == TRIPI_PDF_OK) {
            if (!block || strlen(block) != block_len) abort();
            const char *beg = strstr(block, "<<<TRIPI_UNTRUSTED_DOCUMENT_BEGIN nonce=");
            const char *end = strstr(block, "<<<TRIPI_UNTRUSTED_DOCUMENT_END nonce=");
            if (!beg || !end || end <= beg) abort();
            /* Exactly one BEGIN and one END fence */
            if (strstr(end + 1, "<<<TRIPI_UNTRUSTED_DOCUMENT_END") != NULL) abort();
            /* Matching 32-hex CSPRNG nonce between BEGIN and END */
            const char *nb = beg + strlen("<<<TRIPI_UNTRUSTED_DOCUMENT_BEGIN nonce=");
            const char *ne = end + strlen("<<<TRIPI_UNTRUSTED_DOCUMENT_END nonce=");
            if (memcmp(nb, ne, 32u) != 0) abort();
            /* Single Provenance Notice header */
            const char *prov = strstr(block, "[Provenance Notice:");
            if (!prov || strstr(prov + 1, "[Provenance Notice") != NULL) abort();
            /* Zero stripped BiDi / zero-width UTF-8 sequences anywhere in formatted block */
            static const char *const kForbidden[] = {
                "\xE2\x80\xAA", "\xE2\x80\xAB", "\xE2\x80\xAC", "\xE2\x80\xAD", "\xE2\x80\xAE",
                "\xE2\x81\xA6", "\xE2\x81\xA7", "\xE2\x81\xA8", "\xE2\x81\xA9",
                "\xE2\x80\x8E", "\xE2\x80\x8F", "\xD8\x9C",
                "\xE2\x80\x8B", "\xE2\x80\x8C", "\xE2\x80\x8D", "\xEF\xBB\xBF"
            };
            for (size_t fi = 0u; fi < sizeof(kForbidden) / sizeof(kForbidden[0]); fi++) {
                if (strstr(block, kForbidden[fi]) != NULL) abort();
            }
            free(block);
        }

        /* JSON provenance serialization must produce valid parseable JSON */
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512u);
        if (tripi_pdf_format_json(&doc, "fuzz_input.pdf", &jb) == 0) {
            TriPiJson *parsed = tripi_json_parse_ex(
                jb.buf, jb.len, TRIPI_JSON_PARSE_STRICT, err_buf, sizeof(err_buf));
            if (!parsed) abort();
            tripi_json_free(parsed);
        }
        tripi_jb_free(&jb);

        /* R2 scope invariants: valid conversation scope succeeds, REPO & ep:: fail */
        TriPiRecallScope conv_scope;
        if (tripi_pdf_make_conversation_scope(&conv_scope, "fuzz_tenant", "fuzz_conv",
                                              err_buf, sizeof(err_buf)) != TRIPI_PDF_OK) {
            abort();
        }
        TriPiPdfScopedChunkBatch batch;
        TriPiPdfError cerr = tripi_pdf_prepare_scoped_chunks(
            &doc, &conv_scope, "fuzzdoc", 256u, 32u, &batch, err_buf, sizeof(err_buf));
        if (cerr == TRIPI_PDF_OK) {
            if (batch.allow_shared_archive) abort();
            for (size_t c = 0u; c < batch.chunk_count; c++) {
                if (!batch.chunks[c].is_private || batch.chunks[c].allow_shared_pld) abort();
                if (strncmp(batch.chunks[c].doc_id, "ep::", 4u) == 0) abort();
            }
            tripi_pdf_scoped_chunks_free(&batch);
        }

        TriPiRecallScope repo_scope;
        memset(&repo_scope, 0, sizeof(repo_scope));
        repo_scope.mode = TRIPI_RECALL_SCOPE_REPO;
        repo_scope.allow_repo = true;
        TriPiPdfScopedChunkBatch bad_batch;
        if (tripi_pdf_prepare_scoped_chunks(&doc, &repo_scope, "fuzzdoc", 256u, 32u,
                                            &bad_batch, err_buf, sizeof(err_buf))
            != TRIPI_PDF_ERR_SCOPE_REQUIRED) {
            abort();
        }
        if (tripi_pdf_prepare_scoped_chunks(&doc, &conv_scope, "ep::forged", 256u, 32u,
                                            &bad_batch, err_buf, sizeof(err_buf))
            != TRIPI_PDF_ERR_FORBIDDEN_DOC_ID) {
            abort();
        }

        tripi_pdf_document_free(&doc);
    } else {
        if (doc.pages != NULL || doc.page_count != 0u) abort();
    }

    return 0;
}
