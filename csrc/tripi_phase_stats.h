/*
 * tripi_phase_stats.h - Phase-level decode timing & committed-token telemetry.
 *
 * Kept separate from tripi_engine_c.h to preserve TriPiGenStats ABI layout while
 * exporting per-phase ms/committed-tok (draft, verify, rollback, exposed I/O),
 * effective draft width, gate state, and physical NVMe bytes/committed-tok.
 */
#ifndef TRIPI_PHASE_STATS_H
#define TRIPI_PHASE_STATS_H

#include "tripi_engine_c.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t  committed_tokens;
    int32_t  eff_draft_k;          /* selected/effective draft width (0 = plain) */
    int32_t  spec_gate_state;      /* 0=disabled, 1=spec_active, 2=gated_plain, 3=calibrating */
    uint64_t spec_skipped_steps;
    uint64_t spec_reprobes;
    double   draft_ms;
    double   verify_ms;
    double   rollback_ms;          /* snapshot + state commit/rollback wall time */
    double   exposed_io_ms;        /* exposed stream/PLE/NPU wait wall time */
    double   total_decode_ms;
    double   draft_ms_per_tok;
    double   verify_ms_per_tok;
    double   rollback_ms_per_tok;
    double   exposed_io_ms_per_tok;
    double   total_ms_per_tok;
    uint64_t stream_read_bytes;    /* delta physical NVMe/stream + PLE bytes during decode */
    double   stream_bytes_per_tok; /* physical NVMe bytes per committed token */
    bool     valid;
} TriPiGenPhaseStats;

bool tripi_engine_last_phase_stats(const TriPiEngine *eng, TriPiGenPhaseStats *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PHASE_STATS_H */
