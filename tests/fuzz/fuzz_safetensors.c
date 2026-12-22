/*
 * fuzz_safetensors.c - Portable fuzz target (A7) covering:
 *   - tripi_st_open_buffer (+ bounded tripi_st_alloc_f32 & tripi_st_quant_q8_0)
 *   - tripi_lora_open_buffer (+ bounded tripi_lora_apply_f32)
 *   - tripi_detect_open_buffer (+ bounded tripi_detect_forward_hidden & validate_text)
 *
 * Explicit sources (compile tripi_detect.c with -DTRIPI_DETECT_STANDALONE):
 *   tests/fuzz/fuzz_safetensors.c csrc/tripi_safetensors.c csrc/tripi_lora.c
 *   csrc/tripi_detect.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c -lm -pthread
 */
#define _GNU_SOURCE

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "tripi_safetensors.h"
#include "tripi_lora.h"
#include "tripi_detect.h"

#define FUZZ_ST_MAX_BYTES (256u * 1024u)

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > FUZZ_ST_MAX_BYTES) return 0;
    char err[128] = {0};

    /* 1. SafeTensors core buffer parser + bounded conversion / Q8_0 quant */
    TriPiSafetensors *st = tripi_st_open_buffer(data, size, err, sizeof(err));
    if (st) {
        uint64_t nt = tripi_st_num_tensors(st);
        for (uint64_t i = 0; i < nt && i < 16ULL; i++) {
            const TriPiStTensor *t = tripi_st_tensor_at(st, i);
            if (!t) continue;
            if (t->name) (void)tripi_st_find(st, t->name);
            if (t->n_elems > 0 && t->n_elems <= 4096ULL &&
                (t->dtype == TRIPI_ST_F32 || t->dtype == TRIPI_ST_F16 || t->dtype == TRIPI_ST_BF16)) {
                float *f = tripi_st_alloc_f32(t);
                free(f);
                if (t->ndims == 2 && t->dims[0] > 0 && t->dims[1] > 0 && (t->dims[1] & 31ULL) == 0) {
                    int8_t *wq = NULL;
                    uint16_t *ws = NULL;
                    if (tripi_st_quant_q8_0(t, &wq, &ws) == 0) {
                        free(wq);
                        free(ws);
                    }
                }
            }
        }
        tripi_st_close(st);
    }

    /* 2. PEFT LoRA SafeTensors buffer parser */
    TriPiLoraAdapter *ad = tripi_lora_open_buffer(data, size, 8.0f, 0, 1.0f,
                                                  4, 0, 0, err, sizeof(err));
    if (ad) {
        const TriPiLoraSpec *sp = tripi_lora_spec(ad);
        if (sp && sp->layers && sp->nl > 0) {
            for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
                const TriPiLoraMatrix *lm = &sp->layers[0].slot[s];
                if (lm->rank > 0 && lm->rank <= 16 &&
                    lm->in_dim > 0 && lm->in_dim <= 64 &&
                    lm->out_dim > 0 && lm->out_dim <= 64) {
                    float x[64] = {0};
                    float dst[64] = {0};
                    tripi_lora_apply_f32(lm, x, 1, dst, lm->out_dim, 0, NULL);
                    break;
                }
            }
        }
        tripi_lora_close(ad);
    }

    /* 3. Detector SafeTensors buffer parser + text validator */
    TriPiDetector *det = tripi_detect_open_buffer(data, size, NULL, 0, err, sizeof(err));
    if (det) {
        int H = tripi_detect_hidden_dim(det);
        if (H > 0 && H <= 32) {
            float h_all[2 * 32] = {0};
            float gz5 = 0.0f, pg41 = 0.0f, orig[3] = {0};
            (void)tripi_detect_forward_hidden(det, h_all, 2, &gz5, &pg41, orig);
        }
        tripi_detect_close(det);
    }

    size_t tlen = size < 1024u ? size : 1024u;
    (void)tripi_detect_validate_text((const char *)data, tlen, err, sizeof(err));

    return 0;
}
