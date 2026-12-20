/*
 * tripi_detect.h - EcoSlop-9B (dualdet-v3-9b) MultiScalePool + 3-Head AI Detector (Pure GNU C11).
 *
 * Implements exact FP32 MultiScalePool (attention + mean + last -> fuse),
 * 3 MLP classification heads (head_gz5, head_pg41, head_origin),
 * Platt calibration, strict UTF-8 / length / word-count validation,
 * SHA-256 text hashing (never logging or echoing user text), and JSON output.
 */
#ifndef TRIPI_DETECT_H
#define TRIPI_DETECT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "tripi_json.h"

#ifdef __cplusplus
extern "C" {
#endif

struct TriPiEngine;

typedef struct {
    double  platt_gz5_a;
    double  platt_gz5_b;
    double  platt_pg41_a;
    double  platt_pg41_b;
    double  tau_gz5;
    double  tau_pg41;
    int     max_len;       /* default 1536 */
    int32_t eos_id;        /* default 248044 */
    char    model_id[64];  /* default "dualdet-v3-9b" */
} TriPiDetectCalibration;

typedef struct {
    char    model[64];
    char    precision[32];
    char    label[16];        /* "human" | "mixed" | "ai" */
    double  p_human;
    double  p_ai;
    double  p_gz5_human;
    double  p_pg41_human;
    double  p_origin_human;
    double  origin_probs[3];  /* [human, raw_ai, humanized_ai] */
    bool    passes_gz5;
    bool    passes_pg41;
    bool    passes_both;
    double  gz5_logit;
    double  pg41_logit;
    char    text_sha256[65];
    int32_t n_tokens;
    double  prefill_ms;
    double  head_ms;
} TriPiDetectResult;

typedef struct TriPiDetector TriPiDetector;

void tripi_detect_calibration_default(TriPiDetectCalibration *cal);

/*
 * Open EcoSlop-9B pool + 3 MLP heads from a .safetensors file (e.g. dualdet_v3.safetensors
 * or heads.safetensors) or directory. Loads ONLY the 24 pool.* / head_* tensors; never
 * attaches body.* LoRA weights. Reads calibration from meta_json_opt or sibling meta.json.
 */
TriPiDetector *tripi_detect_open(const char *weights_or_dir, const char *meta_json_opt,
                                 int expected_H, char *err_buf, size_t err_cap);

/* Parse pool + 3 MLP heads from an in-memory SafeTensors buffer (unit tests / fuzzing). */
TriPiDetector *tripi_detect_open_buffer(const uint8_t *st_buf, size_t st_size,
                                        const TriPiDetectCalibration *cal_opt,
                                        int expected_H, char *err_buf, size_t err_cap);

void                          tripi_detect_close(TriPiDetector *det);
const TriPiDetectCalibration *tripi_detect_calibration(const TriPiDetector *det);
int                           tripi_detect_hidden_dim(const TriPiDetector *det);

/* Strict UTF-8, surrogate, UTF-16 code-unit (<=24000), and word-count (1..4000) validator. */
int tripi_detect_validate_text(const char *utf8, size_t len, char *err_buf, size_t err_cap);

/* Exact FP32 MultiScalePool + 3 MLP heads on post-RMSNorm hidden states [seq_len, H]. */
int tripi_detect_forward_hidden(const TriPiDetector *det, const float *h_all, int seq_len,
                                float *out_gz5_logit, float *out_pg41_logit, float out_origin[3]);

/* Platt calibration + threshold logic + SHA-256 of raw unstripped UTF-8 input. */
void tripi_detect_calibrate(const TriPiDetectCalibration *cal,
                            float gz5_logit, float pg41_logit, const float origin_logits[3],
                            const char *raw_text, size_t raw_len,
                            const char *precision_tag, TriPiDetectResult *out);

/* Full end-to-end scoring: validate -> tokenize -> backbone prefill -> pool+heads -> calibrate. */
int tripi_detect_score_text(struct TriPiEngine *eng, const TriPiDetector *det,
                            const char *text, size_t text_len,
                            const char *precision_tag,
                            TriPiDetectResult *out, char *err_buf, size_t err_cap);

/* Format a TriPiDetectResult as JSON (4-decimal rounded probabilities). */
void tripi_detect_format_json(TriPiJsonBuf *jb, const TriPiDetectResult *res, bool include_stats);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_DETECT_H */
