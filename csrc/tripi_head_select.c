/*
 * tripi_head_select.c - Authoritative family-by-phase head capability matrix,
 *                       pre-candidate-discard head routing, capability-first
 *                       speculation gating, pre-ranking logit transforms, and
 *                       Gemma-4 cached logits row identity tracking (E3).
 */
#define _GNU_SOURCE
#define TRIPI_HEAD_SELECT_IMPL

#include "tripi_head_select.h"
#include "tripi_engine_priv.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Diagnostic Name Helpers
 * ============================================================================ */

const char *tripi_head_route_str(TriPiHeadRoute route) {
    switch (route) {
        case TRIPI_HEAD_ROUTE_REJECT:         return "reject";
        case TRIPI_HEAD_ROUTE_ARGMAX:         return "argmax";
        case TRIPI_HEAD_ROUTE_TOPK:           return "topk";
        case TRIPI_HEAD_ROUTE_FULL_LOGITS:    return "full_logits";
        case TRIPI_HEAD_ROUTE_NATIVE_SPECIAL: return "native_special";
    }
    return "unknown";
}

const char *tripi_spec_route_str(uint32_t route_bit) {
    switch (route_bit) {
        case TRIPI_SPEC_ROUTE_MTP:              return "mtp";
        case TRIPI_SPEC_ROUTE_PLD:              return "pld";
        case TRIPI_SPEC_ROUTE_PLD_HINTS:        return "pld_hints";
        case TRIPI_SPEC_ROUTE_DFLASH:           return "dflash";
        case TRIPI_SPEC_ROUTE_EXT_DRAFTER:      return "ext_drafter";
        case TRIPI_SPEC_ROUTE_EAGLE3:           return "eagle3";
        case TRIPI_SPEC_ROUTE_SOLOSPEC:         return "solospec";
        case TRIPI_SPEC_ROUTE_ZAYA:             return "zaya";
        case TRIPI_SPEC_ROUTE_PENALIZED_VERIFY: return "penalized_verify";
        case TRIPI_SPEC_ROUTE_HANDOFF:          return "handoff";
        case TRIPI_SPEC_ROUTE_BATCHED_VERIFY:   return "batched_verify";
        default:                                return "none";
    }
}

const char *tripi_spec_bypass_reason_str(TriPiSpecBypassReason reason) {
    switch (reason) {
        case TRIPI_SPEC_BYPASS_NONE:                 return "none";
        case TRIPI_SPEC_BYPASS_USER_DISABLED:        return "user_disabled";
        case TRIPI_SPEC_BYPASS_FAMILY_UNSUPPORTED:   return "family_unsupported";
        case TRIPI_SPEC_BYPASS_MISSING_ASSET:        return "missing_asset";
        case TRIPI_SPEC_BYPASS_STOCHASTIC_SAMPLING:  return "stochastic_sampling";
        case TRIPI_SPEC_BYPASS_PRE_RANK_TRANSFORM:   return "pre_rank_transform";
        case TRIPI_SPEC_BYPASS_REPEAT_PENALTY:       return "repeat_penalty";
        case TRIPI_SPEC_BYPASS_STRICT_MASK:          return "strict_mask";
        case TRIPI_SPEC_BYPASS_LOGPROBS_REQUIRED:    return "logprobs_required";
        case TRIPI_SPEC_BYPASS_FULL_LOGITS_REQUIRED: return "full_logits_required";
        case TRIPI_SPEC_BYPASS_PHASE_CONFLICT:       return "phase_conflict";
        case TRIPI_SPEC_BYPASS_HEAD_REJECTED:        return "head_rejected";
        case TRIPI_SPEC_BYPASS_REASON_COUNT:         break;
    }
    return "unknown";
}

static bool str_eq_opt(const char *a, const char *b) {
    return (a && b && strcmp(a, b) == 0);
}

/* ============================================================================
 * 1. Authoritative Family-by-Phase Capability Matrix
 * ============================================================================ */

void tripi_head_select_family_caps(TriPiModelFamily family, const char *arch_opt,
                                   TriPiFamilyPhaseCaps *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->family = family;

    const char *arch = (arch_opt && arch_opt[0]) ? arch_opt : "";

    switch (family) {
        case TRIPI_FAMILY_DENSE:
            snprintf(out->family_name, sizeof(out->family_name), "dense");
            snprintf(out->arch_profile, sizeof(out->arch_profile), "%s", arch[0] ? arch : "dense");
            out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP |
                              TRIPI_HPC_FULL_HIDDEN_ROW | TRIPI_HPC_BATCHED_TOPK |
                              TRIPI_HPC_ARGMAX | TRIPI_HPC_FULL_LOGITS |
                              TRIPI_HPC_PREFILL_EMBEDS;
            out->family_spec_routes           = TRIPI_SPEC_ROUTE_NONE;
            out->spec_routes                  = out->family_spec_routes;
            out->max_topk_fast                = 256;
            out->max_batch_cap                = 1;
            out->supports_pre_rank_transforms = true;
            out->supports_strict_mask         = true;
            out->supports_logprobs            = true;
            break;

        case TRIPI_FAMILY_MOE: {
            bool is_lfm3    = str_eq_opt(arch, "lfm3");
            bool is_loopres = str_eq_opt(arch, "nanbeige");
            bool is_zaya    = str_eq_opt(arch, "zaya1");
            snprintf(out->family_name, sizeof(out->family_name), "moe");
            snprintf(out->arch_profile, sizeof(out->arch_profile), "%s", arch[0] ? arch : "moe");
            out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP |
                              TRIPI_HPC_FULL_HIDDEN_ROW | TRIPI_HPC_BATCHED_TOPK |
                              TRIPI_HPC_ARGMAX | TRIPI_HPC_FULL_LOGITS |
                              TRIPI_HPC_PREFILL_EMBEDS;
            out->family_spec_routes = TRIPI_SPEC_ROUTE_MTP | TRIPI_SPEC_ROUTE_PLD |
                                      TRIPI_SPEC_ROUTE_DFLASH | TRIPI_SPEC_ROUTE_EXT_DRAFTER |
                                      TRIPI_SPEC_ROUTE_SOLOSPEC;
            if (is_zaya) {
                out->family_spec_routes |= TRIPI_SPEC_ROUTE_ZAYA;
            }
            if (is_loopres) {
                /* LoopRes (e.g. Nanbeige): looped residual blocks forbid multi-slot batching & handoff */
                out->has_loopres   = true;
                out->max_batch_cap = 1;
            } else if (is_lfm3) {
                /* LFM3 / LFM3-VL hybrid ShortConv: non-expert recurrent, single-stream unless batched */
                out->has_recurrent = true;
                out->max_batch_cap = 1;
            } else {
                out->phase_caps |= TRIPI_HPC_RESUME | TRIPI_HPC_BATCH_HIDDEN_ROW | TRIPI_HPC_BATCH_FORWARD;
                out->family_spec_routes |= TRIPI_SPEC_ROUTE_HANDOFF | TRIPI_SPEC_ROUTE_BATCHED_VERIFY;
                out->max_batch_cap = 8;
            }
            if (str_eq_opt(arch, "qwen35moe") || str_eq_opt(arch, "qwen35") ||
                str_eq_opt(arch, "lfm2moe")   || str_eq_opt(arch, "quokka") ||
                str_eq_opt(arch, "muse-glimmer")) {
                out->has_recurrent = true;
            }
            out->spec_routes                  = out->family_spec_routes;
            out->max_topk_fast                = 256;
            out->supports_pre_rank_transforms = true;
            out->supports_strict_mask         = true;
            out->supports_logprobs            = true;
            break;
        }

        case TRIPI_FAMILY_QWEN4:
            snprintf(out->family_name, sizeof(out->family_name), "qwen4");
            snprintf(out->arch_profile, sizeof(out->arch_profile), "%s", arch[0] ? arch : "qwen4exp");
            out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP | TRIPI_HPC_RESUME |
                              TRIPI_HPC_FULL_HIDDEN_ROW | TRIPI_HPC_BATCH_HIDDEN_ROW |
                              TRIPI_HPC_BATCHED_TOPK | TRIPI_HPC_ARGMAX |
                              TRIPI_HPC_FULL_LOGITS | TRIPI_HPC_BATCH_FORWARD |
                              TRIPI_HPC_PREFILL_EMBEDS;
            out->family_spec_routes = TRIPI_SPEC_ROUTE_MTP | TRIPI_SPEC_ROUTE_PLD |
                                      TRIPI_SPEC_ROUTE_DFLASH | TRIPI_SPEC_ROUTE_EXT_DRAFTER |
                                      TRIPI_SPEC_ROUTE_HANDOFF | TRIPI_SPEC_ROUTE_BATCHED_VERIFY;
            out->spec_routes                  = out->family_spec_routes;
            out->max_topk_fast                = 256;
            out->max_batch_cap                = 8;
            out->has_recurrent                = true;
            out->supports_pre_rank_transforms = true;
            out->supports_strict_mask         = true;
            out->supports_logprobs            = true;
            break;

        case TRIPI_FAMILY_GPTOSS:
            snprintf(out->family_name, sizeof(out->family_name), "gptoss");
            snprintf(out->arch_profile, sizeof(out->arch_profile), "%s", arch[0] ? arch : "gpt-oss");
            out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP |
                              TRIPI_HPC_FULL_HIDDEN_ROW | TRIPI_HPC_BATCHED_TOPK |
                              TRIPI_HPC_ARGMAX | TRIPI_HPC_FULL_LOGITS;
            out->family_spec_routes           = TRIPI_SPEC_ROUTE_PLD | TRIPI_SPEC_ROUTE_EAGLE3;
            out->spec_routes                  = out->family_spec_routes;
            out->max_topk_fast                = 256;
            out->max_batch_cap                = 1;
            out->supports_pre_rank_transforms = true;
            out->supports_strict_mask         = true;
            out->supports_logprobs            = true;
            break;

        case TRIPI_FAMILY_GEMMA4:
            /* CRITICAL: Gemma-4 single-stream prefill/step do NOT populate eng->h_buf!
             * Full logits MUST be requested directly via out_logits_opt (or validated cached logits).
             * Batch forward DOES copy hidden rows into caller's out_h_final_opt. */
            snprintf(out->family_name, sizeof(out->family_name), "gemma4");
            snprintf(out->arch_profile, sizeof(out->arch_profile), "%s", arch[0] ? arch : "gemma4");
            out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP | TRIPI_HPC_RESUME |
                              TRIPI_HPC_BATCH_HIDDEN_ROW |
                              TRIPI_HPC_DIRECT_PREFILL_LOGITS | TRIPI_HPC_DIRECT_STEP_LOGITS |
                              TRIPI_HPC_CACHED_LOGITS | TRIPI_HPC_BATCHED_TOPK |
                              TRIPI_HPC_FUSED_TOPK | TRIPI_HPC_ARGMAX |
                              TRIPI_HPC_FULL_LOGITS | TRIPI_HPC_BATCH_FORWARD |
                              TRIPI_HPC_PREFILL_EMBEDS;
            out->family_spec_routes = TRIPI_SPEC_ROUTE_PLD_HINTS | TRIPI_SPEC_ROUTE_DFLASH |
                                      TRIPI_SPEC_ROUTE_EXT_DRAFTER |
                                      TRIPI_SPEC_ROUTE_PENALIZED_VERIFY |
                                      TRIPI_SPEC_ROUTE_HANDOFF;
            out->spec_routes                  = out->family_spec_routes;
            out->max_topk_fast                = 256;
            out->max_batch_cap                = 8;
            out->supports_pre_rank_transforms = true;
            out->supports_strict_mask         = true;
            out->supports_logprobs            = true;
            break;

        case TRIPI_FAMILY_FLUNG:
            /* FLUNG-8B is a continuous-latent block-diffusion denoiser: no per-token logits,
             * hidden-row selection point, or speculative verify route exists. */
            snprintf(out->family_name, sizeof(out->family_name), "flung");
            snprintf(out->arch_profile, sizeof(out->arch_profile), "%s", arch[0] ? arch : "flung");
            out->phase_caps                   = TRIPI_HPC_SPECIALIZED_GEN;
            out->family_spec_routes           = TRIPI_SPEC_ROUTE_NONE;
            out->spec_routes                  = TRIPI_SPEC_ROUTE_NONE;
            out->max_topk_fast                = 0;
            out->max_batch_cap                = 1;
            out->supports_pre_rank_transforms = false;
            out->supports_strict_mask         = false;
            out->supports_logprobs            = false;
            break;

        case TRIPI_FAMILY_PIXELLM:
            /* PixelLM-10M: native 257-way byte+EOS logits with exact 8-state RFC-3629 UTF-8 FSM. */
            snprintf(out->family_name, sizeof(out->family_name), "pixellm");
            snprintf(out->arch_profile, sizeof(out->arch_profile), "%s", arch[0] ? arch : "pixellm");
            out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP |
                              TRIPI_HPC_FULL_LOGITS | TRIPI_HPC_NATIVE_257_LOGITS |
                              TRIPI_HPC_SPECIALIZED_GEN | TRIPI_HPC_BATCH_FORWARD;
            out->family_spec_routes           = TRIPI_SPEC_ROUTE_PLD;
            out->spec_routes                  = out->family_spec_routes;
            out->max_topk_fast                = 0;
            out->max_batch_cap                = 64;
            out->has_recurrent                = true;
            out->supports_pre_rank_transforms = true;
            out->supports_strict_mask         = true;
            out->supports_logprobs            = true;
            break;

        case TRIPI_FAMILY_NEMOTRON_H:
            snprintf(out->family_name, sizeof(out->family_name), "nemotron_h");
            snprintf(out->arch_profile, sizeof(out->arch_profile), "%s", arch[0] ? arch : "nemotron_h_moe");
            out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP |
                              TRIPI_HPC_FULL_HIDDEN_ROW | TRIPI_HPC_BATCHED_TOPK |
                              TRIPI_HPC_ARGMAX | TRIPI_HPC_FULL_LOGITS;
            out->family_spec_routes           = TRIPI_SPEC_ROUTE_NONE;
            out->spec_routes                  = TRIPI_SPEC_ROUTE_NONE;
            out->max_topk_fast                = 256;
            out->max_batch_cap                = 1;
            out->has_recurrent                = true;
            out->supports_pre_rank_transforms = true;
            out->supports_strict_mask         = true;
            out->supports_logprobs            = true;
            break;

        default:
            snprintf(out->family_name, sizeof(out->family_name), "unknown");
            snprintf(out->arch_profile, sizeof(out->arch_profile), "%s", arch[0] ? arch : "unknown");
            out->phase_caps                   = TRIPI_HPC_NONE;
            out->family_spec_routes           = TRIPI_SPEC_ROUTE_NONE;
            out->spec_routes                  = TRIPI_SPEC_ROUTE_NONE;
            out->max_topk_fast                = 0;
            out->max_batch_cap                = 1;
            out->supports_pre_rank_transforms = false;
            out->supports_strict_mask         = false;
            out->supports_logprobs            = false;
            break;
    }
}

void tripi_head_select_query_caps(const TriPiEngineInfo *info,
                                  const TriPiHeadRuntimeCaps *rt_opt,
                                  TriPiFamilyPhaseCaps *out) {
    if (!out) return;
    if (!info) {
        memset(out, 0, sizeof(*out));
        snprintf(out->family_name, sizeof(out->family_name), "unknown");
        return;
    }

    tripi_head_select_family_caps(info->family, info->arch, out);

    if (info->has_recurrent) out->has_recurrent = true;
    if (info->has_loopres || (rt_opt && rt_opt->has_loopres)) {
        out->has_loopres = true;
        out->phase_caps &= ~(TRIPI_HPC_BATCH_FORWARD | TRIPI_HPC_BATCH_HIDDEN_ROW);
        out->family_spec_routes &= ~(TRIPI_SPEC_ROUTE_HANDOFF | TRIPI_SPEC_ROUTE_BATCHED_VERIFY);
        out->max_batch_cap = 1;
    }
    if (info->has_stream || (rt_opt && rt_opt->has_stream)) {
        out->has_stream = true;
        out->phase_caps &= ~(TRIPI_HPC_BATCH_FORWARD | TRIPI_HPC_BATCH_HIDDEN_ROW);
        out->max_batch_cap = 1;
    }
    if (info->max_batch_cap > 0) {
        out->max_batch_cap = info->max_batch_cap;
    }

    /* Dynamic / synthetic custom TriPiBackendOps vtable overrides */
    if (rt_opt && rt_opt->has_dynamic_ops) {
        out->phase_caps |= TRIPI_HPC_DYNAMIC_OPS;
        if (!rt_opt->dynamic_has_logits_op) {
            out->phase_caps &= ~(TRIPI_HPC_FULL_LOGITS | TRIPI_HPC_DIRECT_PREFILL_LOGITS |
                                 TRIPI_HPC_DIRECT_STEP_LOGITS | TRIPI_HPC_CACHED_LOGITS |
                                 TRIPI_HPC_BATCHED_TOPK | TRIPI_HPC_FUSED_TOPK);
            out->max_topk_fast                = 0;
            out->supports_pre_rank_transforms = false;
            out->supports_strict_mask         = false;
            out->supports_logprobs            = false;
        } else {
            out->phase_caps |= TRIPI_HPC_FULL_LOGITS | TRIPI_HPC_FULL_HIDDEN_ROW;
            out->supports_pre_rank_transforms = true;
            out->supports_strict_mask         = true;
            out->supports_logprobs            = true;
        }
        if ((rt_opt->dynamic_ops_caps & TRIPI_CAP_PREFILL) != 0ULL) out->phase_caps |= TRIPI_HPC_PREFILL;
        if ((rt_opt->dynamic_ops_caps & TRIPI_CAP_STEP) != 0ULL)    out->phase_caps |= TRIPI_HPC_STEP | TRIPI_HPC_ARGMAX;
        if (!rt_opt->dynamic_has_batch_op) {
            out->phase_caps &= ~(TRIPI_HPC_BATCH_FORWARD | TRIPI_HPC_BATCH_HIDDEN_ROW);
            out->max_batch_cap = 1;
        }
    }

    /* Refine fused top-k dynamic availability (e.g. TRIPI_W2_FUSED_TOPK=0 on Gemma-4) */
    bool fused_tk = rt_opt ? rt_opt->has_fused_topk : info->has_fused_topk;
    if (info->family == TRIPI_FAMILY_GEMMA4 && !fused_tk) {
        out->phase_caps &= ~TRIPI_HPC_FUSED_TOPK;
    }

    /* Refine batchability from live engine state */
    bool can_batch = rt_opt ? rt_opt->can_batch : info->can_batch;
    if (!can_batch) {
        out->phase_caps &= ~(TRIPI_HPC_BATCH_FORWARD | TRIPI_HPC_BATCH_HIDDEN_ROW);
        out->max_batch_cap = 1;
    }

    /* Compute effective speculation routes given loaded runtime assets */
    uint32_t eff = 0u;
    bool has_mtp      = rt_opt ? rt_opt->has_mtp      : info->has_mtp;
    bool has_eagle3   = rt_opt ? rt_opt->has_eagle3   : info->has_eagle3;
    bool has_drafter  = rt_opt ? rt_opt->has_drafter  : info->has_drafter;
    bool has_dflash   = rt_opt ? (rt_opt->has_dflash || rt_opt->has_drafter) : info->has_drafter;
    bool has_solospec = rt_opt ? rt_opt->has_solospec : info->has_solospec;
    bool has_zaya     = rt_opt ? rt_opt->has_zaya_heads : info->has_zaya_heads;
    bool has_pld      = rt_opt ? rt_opt->has_pld      : true;
    bool has_hints    = rt_opt ? rt_opt->has_literal_hints : false;

    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_MTP) && has_mtp) {
        eff |= TRIPI_SPEC_ROUTE_MTP;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_PLD) && has_pld) {
        eff |= TRIPI_SPEC_ROUTE_PLD;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_PLD_HINTS) && has_hints && (has_drafter || fused_tk)) {
        eff |= TRIPI_SPEC_ROUTE_PLD_HINTS;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_DFLASH) && has_dflash) {
        eff |= TRIPI_SPEC_ROUTE_DFLASH;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_EXT_DRAFTER) && has_drafter) {
        eff |= TRIPI_SPEC_ROUTE_EXT_DRAFTER;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_EAGLE3) && has_eagle3) {
        eff |= TRIPI_SPEC_ROUTE_EAGLE3;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_SOLOSPEC) && has_solospec) {
        eff |= TRIPI_SPEC_ROUTE_SOLOSPEC;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_ZAYA) && has_zaya &&
        str_eq_opt(info->arch, "zaya1")) {
        eff |= TRIPI_SPEC_ROUTE_ZAYA;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_PENALIZED_VERIFY) &&
        (has_drafter || (has_hints && fused_tk)) && fused_tk) {
        eff |= TRIPI_SPEC_ROUTE_PENALIZED_VERIFY;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_HANDOFF) &&
        can_batch && !out->has_stream && !out->has_loopres &&
        !(rt_opt && (rt_opt->is_mkkv || rt_opt->has_prompt_embeds || rt_opt->has_literal_hints))) {
        eff |= TRIPI_SPEC_ROUTE_HANDOFF;
    }
    if ((out->family_spec_routes & TRIPI_SPEC_ROUTE_BATCHED_VERIFY) &&
        can_batch && !out->has_stream && !out->has_loopres) {
        eff |= TRIPI_SPEC_ROUTE_BATCHED_VERIFY;
    }
    out->spec_routes = eff;
}

void tripi_head_select_caps_from_engine(const TriPiEngine *eng,
                                        bool is_mkkv,
                                        bool has_prompt_embeds,
                                        bool has_literal_hints,
                                        TriPiFamilyPhaseCaps *out) {
    if (!out) return;
    if (!eng) {
        memset(out, 0, sizeof(*out));
        snprintf(out->family_name, sizeof(out->family_name), "unknown");
        return;
    }
    TriPiHeadRuntimeCaps rt;
    memset(&rt, 0, sizeof(rt));
    {
        bool ftk = eng->info.has_fused_topk;
        if (eng->info.family == TRIPI_FAMILY_GEMMA4) {
            const char *env = getenv("TRIPI_W2_FUSED_TOPK");
            if (env && env[0] && atoi(env) == 0) ftk = false;
        }
        rt.has_fused_topk = ftk;
    }
    rt.has_mtp           = eng->info.has_mtp;
    rt.has_eagle3        = eng->info.has_eagle3;
    rt.has_drafter       = (eng->drafter != NULL) || eng->info.has_drafter;
    rt.has_dflash        = rt.has_drafter;
    rt.has_solospec      = (eng->solospec != NULL) || eng->info.has_solospec;
    rt.has_zaya_heads    = (eng->zaya_heads != NULL) || eng->info.has_zaya_heads;
    rt.has_pld           = (eng->pld != NULL) || (eng->info.family == TRIPI_FAMILY_PIXELLM);
    rt.has_literal_hints = has_literal_hints;
    rt.has_gpu_head      = eng->gpu_head.active || eng->info.has_gpu_head;
    rt.has_npu           = (eng->npu_runner != NULL) || (eng->dense27b_runner != NULL) ||
                           (eng->gemma4_runner != NULL) || eng->info.has_npu;
    rt.has_stream        = eng->info.has_stream;
    rt.has_loopres       = eng->info.has_loopres;
    rt.can_batch         = eng->info.can_batch;
    rt.is_mkkv           = is_mkkv;
    rt.has_prompt_embeds = has_prompt_embeds;
    if (eng->ops) {
        rt.has_dynamic_ops       = true;
        rt.dynamic_ops_caps      = eng->arch_desc ? eng->arch_desc->caps : 0ULL;
        rt.dynamic_drafter_caps  = eng->arch_desc ? eng->arch_desc->drafter_caps : 0u;
        rt.dynamic_has_logits_op = (eng->ops->logits != NULL);
        rt.dynamic_has_batch_op  = (eng->ops->batch_forward != NULL);
        rt.dynamic_has_verify_op = (eng->ops->verify_batch != NULL);
    }
    tripi_head_select_query_caps(&eng->info, &rt, out);
}

/* ============================================================================
 * 2. Single Pre-Candidate-Discard Head Selection Decision
 * ============================================================================ */

static const char *first_unsupported_param(const TriPiGenParams *gp,
                                           const TriPiCanonSampler *cs,
                                           const TriPiReqOptions *opts,
                                           bool has_external_mask,
                                           bool unproven_bound) {
    (void)gp;
    if (has_external_mask) return "logit_mask";
    if (opts && opts->constraint_kind != TRIPI_CONSTRAINT_NONE) {
        return opts->constraint_strict ? "strict_constraint" : "constraint";
    }
    if (opts && opts->n_logit_biases > 0u)              return "logit_bias";
    if (opts && fabsf(opts->presence_penalty) > 1e-6f)  return "presence_penalty";
    if (opts && fabsf(opts->frequency_penalty) > 1e-6f) return "frequency_penalty";
    if (cs && cs->repeat_penalty > 1.0001f)             return "repeat_penalty";
    if (opts && opts->penalty_window > 0)               return "penalty_window";
    if (opts && (opts->logprobs || opts->top_logprobs > 0)) return "logprobs";
    if (opts && opts->min_p > 0.0f)                     return "min_p";
    if (opts && opts->typical_p > 0.0f && opts->typical_p < 1.0f) return "typical_p";
    if (opts && opts->dry_multiplier > 0.0f)            return "dry_multiplier";
    if (opts && opts->xtc_probability > 0.0f)           return "xtc_probability";
    if (opts && opts->mirostat_mode != 0)               return "mirostat_mode";
    if (unproven_bound)                                 return "full_logits";
    return "logits";
}

TriPiHeadRoute tripi_head_select_route(const TriPiFamilyPhaseCaps *caps,
                                       const TriPiHeadSelectInput *in,
                                       TriPiHeadSelectDecision *out) {
    TriPiHeadSelectDecision local_dec;
    TriPiHeadSelectDecision *dec = out ? out : &local_dec;
    memset(dec, 0, sizeof(*dec));

    if (!caps || !in) {
        dec->route       = TRIPI_HEAD_ROUTE_REJECT;
        dec->reason_mask = TRIPI_HEAD_REASON_UNSUPPORTED_FAM;
        snprintf(dec->unsupported_param, sizeof(dec->unsupported_param), "invalid_args");
        snprintf(dec->error_msg, sizeof(dec->error_msg),
                 "tripi-head-select: missing capability descriptor or selection input");
        return dec->route;
    }

    TriPiGenParams def_gp;
    if (!in->gp) tripi_gen_params_default(&def_gp);
    const TriPiGenParams  *gp   = in->gp ? in->gp : &def_gp;
    const TriPiReqOptions *opts = in->opts;

    TriPiCanonSampler cs;
    tripi_canonicalize_sampler(gp, in->vocab, &cs);

    const bool has_stoch      = (cs.temperature > 1e-6f);
    const bool has_rep        = (cs.repeat_penalty > 1.0001f);
    const bool has_bias       = (opts && opts->n_logit_biases > 0u);
    const bool has_pres       = (opts && fabsf(opts->presence_penalty) > 1e-6f);
    const bool has_freq       = (opts && fabsf(opts->frequency_penalty) > 1e-6f);
    const bool has_custom_win = (opts && opts->penalty_window > 0 && (has_rep || has_pres || has_freq));
    const bool has_strict_msk = in->has_external_mask ||
                                (opts && opts->constraint_kind != TRIPI_CONSTRAINT_NONE && opts->constraint_strict);
    const bool has_logprobs   = (opts && (opts->logprobs || opts->top_logprobs > 0));
    const bool has_ext_samp   = (opts && (opts->min_p > 0.0f ||
                                          (opts->typical_p > 0.0f && opts->typical_p < 1.0f) ||
                                          opts->dry_multiplier > 0.0f ||
                                          opts->xtc_probability > 0.0f ||
                                          opts->mirostat_mode != 0));
    const bool has_full_norm  = (has_stoch && (cs.top_k == 0 || cs.top_k > 256)) ||
                                (opts && opts->typical_p > 0.0f && opts->typical_p < 1.0f);

    uint32_t reasons = TRIPI_HEAD_REASON_NONE;
    if (has_stoch)      reasons |= TRIPI_HEAD_REASON_STOCHASTIC;
    if (has_bias)       reasons |= TRIPI_HEAD_REASON_LOGIT_BIAS;
    if (has_pres)       reasons |= TRIPI_HEAD_REASON_PRESENCE_PENALTY;
    if (has_freq)       reasons |= TRIPI_HEAD_REASON_FREQUENCY_PENALTY;
    if (has_rep)        reasons |= TRIPI_HEAD_REASON_REPEAT_PENALTY;
    if (has_custom_win) reasons |= TRIPI_HEAD_REASON_PENALTY_WINDOW;
    if (has_strict_msk) reasons |= TRIPI_HEAD_REASON_STRICT_MASK;
    if (has_logprobs)   reasons |= TRIPI_HEAD_REASON_LOGPROBS;
    if (has_full_norm)  reasons |= TRIPI_HEAD_REASON_FULL_NORM;
    if (has_ext_samp)   reasons |= TRIPI_HEAD_REASON_EXT_SAMPLER;
    if (in->unproven_candidate_bound) reasons |= TRIPI_HEAD_REASON_UNPROVEN_BOUND;
    dec->reason_mask = reasons;

    const bool needs_transform_or_ext =
        has_bias || has_pres || has_freq || has_custom_win ||
        has_strict_msk || has_logprobs ||
        has_ext_samp || in->unproven_candidate_bound;
    const bool needs_full_transform = needs_transform_or_ext || has_full_norm;

    /* ---- FLUNG (continuous-latent block diffusion: no per-token logits/selection point) ---- */
    if (caps->family == TRIPI_FAMILY_FLUNG) {
        bool has_any_constraint = (opts && opts->constraint_kind != TRIPI_CONSTRAINT_NONE);
        bool has_any_pen_win    = (opts && opts->penalty_window > 0);
        if (needs_transform_or_ext || has_rep || has_any_constraint || has_any_pen_win ||
            !in->allow_native_special) {
            const char *pname = first_unsupported_param(gp, &cs, opts,
                                                        in->has_external_mask,
                                                        in->unproven_candidate_bound);
            dec->route = TRIPI_HEAD_ROUTE_REJECT;
            dec->reason_mask |= TRIPI_HEAD_REASON_UNSUPPORTED_FAM;
            snprintf(dec->unsupported_param, sizeof(dec->unsupported_param), "%s", pname);
            snprintf(dec->error_msg, sizeof(dec->error_msg),
                     "tripi-head-select: family '%s' does not support parameter '%s' "
                     "(no compatible per-token logits or selection point)",
                     caps->family_name[0] ? caps->family_name : "flung", pname);
            return dec->route;
        }
        dec->route = TRIPI_HEAD_ROUTE_NATIVE_SPECIAL;
        return dec->route;
    }

    /* ---- PixelLM (native 257-way byte + EOS logits with RFC-3629 UTF-8 FSM) ---- */
    if (caps->family == TRIPI_FAMILY_PIXELLM) {
        /* PixelLM native generate & 64-way batch step already normalize over all 257 classes
         * (default top_k == 0, top_p > 0); only transforms/masks/logprobs/ext/repeat_penalty
         * require exiting the native batch fast path to explicit 257-way logits. */
        if (!needs_transform_or_ext && !has_rep && in->allow_native_special) {
            dec->route = TRIPI_HEAD_ROUTE_NATIVE_SPECIAL;
            return dec->route;
        }
        if ((caps->phase_caps & TRIPI_HPC_NATIVE_257_LOGITS) == 0ULL ||
            (caps->phase_caps & TRIPI_HPC_FULL_LOGITS) == 0ULL) {
            const char *pname = first_unsupported_param(gp, &cs, opts,
                                                        in->has_external_mask,
                                                        in->unproven_candidate_bound);
            dec->route = TRIPI_HEAD_ROUTE_REJECT;
            dec->reason_mask |= TRIPI_HEAD_REASON_UNSUPPORTED_FAM;
            snprintf(dec->unsupported_param, sizeof(dec->unsupported_param), "%s", pname);
            snprintf(dec->error_msg, sizeof(dec->error_msg),
                     "tripi-head-select: family 'pixellm' lacks native 257-way logits for '%s'",
                     pname);
            return dec->route;
        }
        dec->route                = TRIPI_HEAD_ROUTE_FULL_LOGITS;
        dec->use_native_257       = true;
        dec->requires_full_logits = true;
        return dec->route;
    }

    /* ---- All standard & dynamic autoregressive families ---- */
    const bool has_full_logits = (caps->phase_caps & TRIPI_HPC_FULL_LOGITS) != 0ULL;
    const bool is_prefill_like = (in->phase == TRIPI_HEAD_PHASE_PREFILL ||
                                  in->phase == TRIPI_HEAD_PHASE_RESUME);
    const bool is_step_like    = (in->phase == TRIPI_HEAD_PHASE_STEP);
    const bool is_batch_like   = (in->phase == TRIPI_HEAD_PHASE_BATCH_PREFILL ||
                                  in->phase == TRIPI_HEAD_PHASE_BATCH_DECODE);

    /* Any pre-ranking transform, strict mask, logprobs, full normalization, or unproven bound
     * MUST route to full logits BEFORE discarding candidates -- EVEN at temperature == 0! */
    if (needs_full_transform) {
        if (!has_full_logits) {
            const char *pname = first_unsupported_param(gp, &cs, opts,
                                                        in->has_external_mask,
                                                        in->unproven_candidate_bound);
            dec->route = TRIPI_HEAD_ROUTE_REJECT;
            dec->reason_mask |= TRIPI_HEAD_REASON_UNSUPPORTED_FAM;
            snprintf(dec->unsupported_param, sizeof(dec->unsupported_param), "%s", pname);
            snprintf(dec->error_msg, sizeof(dec->error_msg),
                     "tripi-head-select: family '%s' cannot produce full logits required by '%s'",
                     caps->family_name[0] ? caps->family_name : "unknown", pname);
            return dec->route;
        }
        dec->route                = TRIPI_HEAD_ROUTE_FULL_LOGITS;
        dec->requires_full_logits = true;
        dec->use_direct_logits    =
            (is_prefill_like && (caps->phase_caps & TRIPI_HPC_DIRECT_PREFILL_LOGITS) != 0ULL) ||
            (is_step_like    && (caps->phase_caps & TRIPI_HPC_DIRECT_STEP_LOGITS) != 0ULL);
        return dec->route;
    }

    /* Pure greedy (temperature == 0, repeat_penalty == 1, zero transforms/masks/logprobs):
     * Fast argmax head is mathematically exact. */
    if (cs.greedy) {
        if ((caps->phase_caps & TRIPI_HPC_ARGMAX) != 0ULL) {
            dec->route = TRIPI_HEAD_ROUTE_ARGMAX;
            return dec->route;
        }
        if (has_full_logits) {
            dec->route                = TRIPI_HEAD_ROUTE_FULL_LOGITS;
            dec->requires_full_logits = true;
            dec->reason_mask         |= TRIPI_HEAD_REASON_NO_FAST_HEAD;
            dec->use_direct_logits    =
                (is_prefill_like && (caps->phase_caps & TRIPI_HPC_DIRECT_PREFILL_LOGITS) != 0ULL) ||
                (is_step_like    && (caps->phase_caps & TRIPI_HPC_DIRECT_STEP_LOGITS) != 0ULL);
            return dec->route;
        }
        dec->route = TRIPI_HEAD_ROUTE_REJECT;
        dec->reason_mask |= TRIPI_HEAD_REASON_UNSUPPORTED_FAM;
        snprintf(dec->unsupported_param, sizeof(dec->unsupported_param), "argmax");
        snprintf(dec->error_msg, sizeof(dec->error_msg),
                 "tripi-head-select: family '%s' supports neither argmax nor full logits",
                 caps->family_name[0] ? caps->family_name : "unknown");
        return dec->route;
    }

    /* Plain stochastic top_k in 1..256 or standard 64-token repeat_penalty with ZERO other
     * pre-ranking transforms/masks/logprobs: fast top-k is provably adequate ONLY when the
     * phase implements full-vocab repeat-penalized top-k extraction (fused or batched top-k). */
    const int32_t eff_tk = (!has_stoch && has_rep) ? 1 : cs.top_k;
    const bool topk_in_range = (eff_tk >= 1 && eff_tk <= caps->max_topk_fast && eff_tk <= 256);

    if (topk_in_range) {
        if (!is_batch_like && (caps->phase_caps & TRIPI_HPC_FUSED_TOPK) != 0ULL) {
            dec->route     = TRIPI_HEAD_ROUTE_TOPK;
            dec->eff_top_k = eff_tk;
            return dec->route;
        }
        if (is_batch_like && (caps->phase_caps & TRIPI_HPC_BATCHED_TOPK) != 0ULL) {
            dec->route     = TRIPI_HEAD_ROUTE_TOPK;
            dec->eff_top_k = eff_tk;
            return dec->route;
        }
    }

    /* Fall back to full logits whenever fast top-k is unavailable or unproven for this phase. */
    if (has_full_logits) {
        dec->route                = TRIPI_HEAD_ROUTE_FULL_LOGITS;
        dec->requires_full_logits = true;
        dec->reason_mask         |= TRIPI_HEAD_REASON_NO_FAST_HEAD;
        dec->use_direct_logits    =
            (is_prefill_like && (caps->phase_caps & TRIPI_HPC_DIRECT_PREFILL_LOGITS) != 0ULL) ||
            (is_step_like    && (caps->phase_caps & TRIPI_HPC_DIRECT_STEP_LOGITS) != 0ULL);
        return dec->route;
    }

    const char *pname = first_unsupported_param(gp, &cs, opts,
                                                in->has_external_mask,
                                                in->unproven_candidate_bound);
    dec->route = TRIPI_HEAD_ROUTE_REJECT;
    dec->reason_mask |= TRIPI_HEAD_REASON_UNSUPPORTED_FAM;
    snprintf(dec->unsupported_param, sizeof(dec->unsupported_param), "%s", pname);
    snprintf(dec->error_msg, sizeof(dec->error_msg),
             "tripi-head-select: family '%s' cannot satisfy '%s' without full logits",
             caps->family_name[0] ? caps->family_name : "unknown", pname);
    return dec->route;
}

/* ============================================================================
 * 3. Capability-First Speculation Gate (Applied BEFORE Economics Policy)
 * ============================================================================ */

void tripi_spec_bypass_stats_reset(TriPiSpecBypassStats *stats) {
    if (!stats) return;
    memset(stats, 0, sizeof(*stats));
}

void tripi_spec_bypass_note_fallback_cost(TriPiSpecBypassStats *stats,
                                          uint64_t plain_steps,
                                          double plain_ms) {
    if (!stats) return;
    stats->fallback_plain_steps += plain_steps;
    if (isfinite(plain_ms) && plain_ms > 0.0) {
        stats->fallback_plain_ms += plain_ms;
    }
}

static TriPiSpecBypassReason classify_spec_route_bypass(
    uint32_t route_bit,
    const TriPiFamilyPhaseCaps *caps,
    const TriPiSpecGateInput *in,
    const TriPiCanonSampler *cs,
    uint32_t hreasons,
    bool user_disabled
) {
    if (in->head_dec && in->head_dec->route == TRIPI_HEAD_ROUTE_REJECT) {
        return TRIPI_SPEC_BYPASS_HEAD_REJECTED;
    }

    /* Handoff (single-stream -> continuous-batch live migration) is an exact state handoff,
     * not speculative drafting; gate by family batchability, phase conflicts, and stateful masks. */
    if (route_bit == TRIPI_SPEC_ROUTE_HANDOFF) {
        if ((caps->family_spec_routes & TRIPI_SPEC_ROUTE_HANDOFF) == 0u) {
            return TRIPI_SPEC_BYPASS_FAMILY_UNSUPPORTED;
        }
        if (in->is_mkkv || in->is_multimodal || in->has_kv_window ||
            caps->has_stream || caps->has_loopres ||
            (caps->spec_routes & TRIPI_SPEC_ROUTE_HANDOFF) == 0u) {
            return TRIPI_SPEC_BYPASS_PHASE_CONFLICT;
        }
        if ((hreasons & TRIPI_HEAD_REASON_STRICT_MASK) != 0u) {
            return TRIPI_SPEC_BYPASS_STRICT_MASK;
        }
        return TRIPI_SPEC_BYPASS_NONE;
    }

    /* User explicit disable or max_new <= 1 */
    if (user_disabled || in->max_new <= 1) {
        return TRIPI_SPEC_BYPASS_USER_DISABLED;
    }

    /* Family capability vs missing runtime asset */
    if ((caps->family_spec_routes & route_bit) == 0u) {
        return TRIPI_SPEC_BYPASS_FAMILY_UNSUPPORTED;
    }
    if ((caps->spec_routes & route_bit) == 0u) {
        if (route_bit == TRIPI_SPEC_ROUTE_BATCHED_VERIFY &&
            (caps->has_stream || caps->has_loopres || (caps->phase_caps & TRIPI_HPC_BATCH_FORWARD) == 0ULL)) {
            return TRIPI_SPEC_BYPASS_PHASE_CONFLICT;
        }
        return TRIPI_SPEC_BYPASS_MISSING_ASSET;
    }

    /* Correctness gates: even forced ON CANNOT bypass any of these! */
    if ((hreasons & TRIPI_HEAD_REASON_STRICT_MASK) != 0u) {
        return TRIPI_SPEC_BYPASS_STRICT_MASK;
    }
    if ((hreasons & TRIPI_HEAD_REASON_LOGPROBS) != 0u) {
        return TRIPI_SPEC_BYPASS_LOGPROBS_REQUIRED;
    }
    if ((hreasons & (TRIPI_HEAD_REASON_LOGIT_BIAS |
                     TRIPI_HEAD_REASON_PRESENCE_PENALTY |
                     TRIPI_HEAD_REASON_FREQUENCY_PENALTY |
                     TRIPI_HEAD_REASON_PENALTY_WINDOW |
                     TRIPI_HEAD_REASON_EXT_SAMPLER |
                     TRIPI_HEAD_REASON_UNPROVEN_BOUND)) != 0u) {
        return TRIPI_SPEC_BYPASS_PRE_RANK_TRANSFORM;
    }
    if (cs->temperature > 1e-6f) {
        return TRIPI_SPEC_BYPASS_STOCHASTIC_SAMPLING;
    }

    /* Repeat penalty > 1.0: ONLY Gemma-4 penalized verify (and its paired drafter) is exact
     * when explicitly opted in via TRIPI_G4_PEN_SPEC=1 with fused top-k and 64-tok window. */
    if (cs->repeat_penalty > 1.0001f) {
        bool pen_verify_ok = (in->g4_pen_spec_env &&
                              (caps->spec_routes & TRIPI_SPEC_ROUTE_PENALIZED_VERIFY) != 0u &&
                              (caps->phase_caps & TRIPI_HPC_FUSED_TOPK) != 0ULL &&
                              (in->requested_routes & TRIPI_SPEC_ROUTE_PENALIZED_VERIFY) != 0u);
        if (route_bit == TRIPI_SPEC_ROUTE_PENALIZED_VERIFY) {
            if (!in->g4_pen_spec_env) return TRIPI_SPEC_BYPASS_USER_DISABLED;
            return TRIPI_SPEC_BYPASS_NONE;
        }
        if ((route_bit == TRIPI_SPEC_ROUTE_EXT_DRAFTER || route_bit == TRIPI_SPEC_ROUTE_DFLASH) &&
            pen_verify_ok) {
            return TRIPI_SPEC_BYPASS_NONE;
        }
        return TRIPI_SPEC_BYPASS_REPEAT_PENALTY;
    } else if (route_bit == TRIPI_SPEC_ROUTE_PENALIZED_VERIFY) {
        /* Penalized verify route is unnecessary/inactive when repeat_penalty is off */
        return TRIPI_SPEC_BYPASS_USER_DISABLED;
    }

    /* If head decision explicitly requires full logits, block argmax-only verify routes */
    if (in->head_dec && in->head_dec->requires_full_logits) {
        return TRIPI_SPEC_BYPASS_FULL_LOGITS_REQUIRED;
    }

    /* Phase-specific conflicts */
    if (route_bit == TRIPI_SPEC_ROUTE_MTP && in->is_multimodal &&
        in->gp && in->gp->mtp_policy == TRIPI_POLICY_AUTO) {
        return TRIPI_SPEC_BYPASS_PHASE_CONFLICT;
    }
    if (route_bit == TRIPI_SPEC_ROUTE_BATCHED_VERIFY &&
        (in->is_multimodal || in->is_mkkv || caps->has_stream || caps->has_loopres)) {
        return TRIPI_SPEC_BYPASS_PHASE_CONFLICT;
    }

    return TRIPI_SPEC_BYPASS_NONE;
}

int tripi_spec_gate_caps(const TriPiFamilyPhaseCaps *caps,
                         const TriPiSpecGateInput *in,
                         TriPiSpecGateDecision *out,
                         TriPiSpecBypassStats *stats_opt) {
    if (!caps || !in || !out) return -1;
    double t0 = tripi_eng_now_sec();
    memset(out, 0, sizeof(*out));

    TriPiGenParams def_gp;
    if (!in->gp) tripi_gen_params_default(&def_gp);
    const TriPiGenParams  *gp   = in->gp ? in->gp : &def_gp;
    const TriPiReqOptions *opts = in->opts;

    TriPiCanonSampler cs;
    tripi_canonicalize_sampler(gp, 0, &cs);

    uint32_t hreasons = in->head_dec ? in->head_dec->reason_mask : TRIPI_HEAD_REASON_NONE;
    /* Also derive transform flags directly from opts in case caller passed head_dec == NULL */
    if (opts) {
        if (opts->n_logit_biases > 0u)              hreasons |= TRIPI_HEAD_REASON_LOGIT_BIAS;
        if (fabsf(opts->presence_penalty) > 1e-6f)  hreasons |= TRIPI_HEAD_REASON_PRESENCE_PENALTY;
        if (fabsf(opts->frequency_penalty) > 1e-6f) hreasons |= TRIPI_HEAD_REASON_FREQUENCY_PENALTY;
        if (opts->penalty_window > 0 &&
            (cs.repeat_penalty > 1.0001f ||
             fabsf(opts->presence_penalty) > 1e-6f ||
             fabsf(opts->frequency_penalty) > 1e-6f)) {
            hreasons |= TRIPI_HEAD_REASON_PENALTY_WINDOW;
        }
        if (opts->constraint_kind != TRIPI_CONSTRAINT_NONE && opts->constraint_strict) {
            hreasons |= TRIPI_HEAD_REASON_STRICT_MASK;
        }
        if (opts->logprobs || opts->top_logprobs > 0) hreasons |= TRIPI_HEAD_REASON_LOGPROBS;
        if (opts->min_p > 0.0f || (opts->typical_p > 0.0f && opts->typical_p < 1.0f) ||
            opts->dry_multiplier > 0.0f || opts->xtc_probability > 0.0f ||
            opts->mirostat_mode != 0) {
            hreasons |= TRIPI_HEAD_REASON_EXT_SAMPLER;
        }
    }

    if (in->head_dec && in->head_dec->route == TRIPI_HEAD_ROUTE_REJECT) {
        out->reject_request = true;
        out->primary_reason = TRIPI_SPEC_BYPASS_HEAD_REJECTED;
        snprintf(out->detail, sizeof(out->detail), "%s", in->head_dec->error_msg);
    }

    const bool user_disabled =
        (opts && (opts->spec_disable_all == TRIPI_OPT_TRI_ON ||
                  opts->spec_prefill_mode == TRIPI_SPEC_PREFILL_OFF));

    uint32_t req_mask = in->requested_routes & TRIPI_SPEC_ROUTE_ALL_MASK;
    for (int bit = 0; bit < TRIPI_SPEC_ROUTE_COUNT; bit++) {
        uint32_t rbit = (1u << bit);
        if ((req_mask & rbit) == 0u) continue;

        TriPiSpecBypassReason br = classify_spec_route_bypass(rbit, caps, in, &cs,
                                                              hreasons, user_disabled);
        out->route_reason[bit] = br;
        if (br == TRIPI_SPEC_BYPASS_NONE) {
            out->allowed_routes |= rbit;
            if (stats_opt) {
                stats_opt->total_allowed++;
                stats_opt->by_route_allowed[bit]++;
            }
        } else {
            out->bypassed_routes |= rbit;
            if ((in->forced_on_routes & rbit) != 0u) {
                out->forced_on_bypassed_routes |= rbit;
                if (stats_opt) stats_opt->forced_on_bypassed++;
            }
            if (out->primary_reason == TRIPI_SPEC_BYPASS_NONE) {
                out->primary_reason = br;
            }
            if (stats_opt) {
                stats_opt->total_bypassed++;
                stats_opt->by_reason[br]++;
                stats_opt->by_route_bypassed[bit]++;
            }
        }
    }

    double elapsed_us = (tripi_eng_now_sec() - t0) * 1e6;
    if (elapsed_us < 0.0) elapsed_us = 0.0;
    if (stats_opt) {
        stats_opt->total_checks++;
        stats_opt->gate_overhead_us += elapsed_us;
    }

    if (!out->reject_request && out->bypassed_routes != 0u && out->detail[0] == '\0') {
        snprintf(out->detail, sizeof(out->detail),
                 "spec_gate_caps: bypassed=0x%x allowed=0x%x forced_bypassed=0x%x reason=%s",
                 out->bypassed_routes, out->allowed_routes,
                 out->forced_on_bypassed_routes,
                 tripi_spec_bypass_reason_str(out->primary_reason));
    }
    return out->reject_request ? -1 : 0;
}

/* ============================================================================
 * 4. Pre-Ranking Full-Logits Transforms (Reference Exact Path)
 * ============================================================================ */

bool tripi_head_opts_need_pre_rank_apply(const TriPiGenParams *gp,
                                         const TriPiReqOptions *opts,
                                         TriPiLogitMaskFn allow_mask_fn) {
    if (allow_mask_fn != NULL) return true;
    if (!opts) return false;
    if (opts->n_logit_biases > 0u)              return true;
    if (fabsf(opts->presence_penalty) > 1e-6f)  return true;
    if (fabsf(opts->frequency_penalty) > 1e-6f) return true;
    if (opts->penalty_window > 0 && gp && gp->repeat_penalty > 1.0001f) return true;
    return false;
}

typedef struct {
    int32_t id;
    int32_t count;
} HistEntry;

static int cmp_i32_asc_hs(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

int tripi_head_apply_pre_rank_transforms(float *logits,
                                         int vocab,
                                         const TriPiGenParams *gp,
                                         const TriPiReqOptions *opts,
                                         const int32_t *recent_ids,
                                         int n_recent,
                                         TriPiLogitMaskFn allow_mask_fn,
                                         void *allow_mask_user,
                                         bool *out_applied_repeat_opt) {
    if (out_applied_repeat_opt) *out_applied_repeat_opt = false;
    if (!logits || vocab <= 0) return -1;

    if (!tripi_head_opts_need_pre_rank_apply(gp, opts, allow_mask_fn)) {
        return 0;
    }

    const float rep_pen  = (gp && gp->repeat_penalty > 1.0001f) ? gp->repeat_penalty : 1.0f;
    const float pres_pen = (opts && fabsf(opts->presence_penalty) > 1e-6f) ? opts->presence_penalty : 0.0f;
    const float freq_pen = (opts && fabsf(opts->frequency_penalty) > 1e-6f) ? opts->frequency_penalty : 0.0f;
    const int   win      = (opts && opts->penalty_window > 0) ? opts->penalty_window : 64;

    /* Collect token frequencies over the active penalty window when any history penalty is active. */
    HistEntry stack_hist[64];
    HistEntry *hist = stack_hist;
    HistEntry *hist_heap = NULL;
    int n_hist = 0;

    if ((rep_pen > 1.0001f || pres_pen != 0.0f || freq_pen != 0.0f) &&
        recent_ids && n_recent > 0 && win > 0) {
        int look = (n_recent > win) ? win : n_recent;
        int32_t stack_ids[64];
        int32_t *ids_tmp = stack_ids;
        int32_t *ids_heap = NULL;
        if (look > 64) {
            ids_heap = (int32_t *)malloc((size_t)look * sizeof(int32_t));
            if (!ids_heap) return -1;
            ids_tmp = ids_heap;
        }
        memcpy(ids_tmp, recent_ids + (n_recent - look), (size_t)look * sizeof(int32_t));
        qsort(ids_tmp, (size_t)look, sizeof(int32_t), cmp_i32_asc_hs);

        if (look > 64) {
            hist_heap = (HistEntry *)malloc((size_t)look * sizeof(HistEntry));
            if (!hist_heap) {
                free(ids_heap);
                return -1;
            }
            hist = hist_heap;
        }
        for (int i = 0; i < look; i++) {
            int32_t tid = ids_tmp[i];
            if (tid < 0 || tid >= vocab) continue;
            if (n_hist > 0 && hist[n_hist - 1].id == tid) {
                hist[n_hist - 1].count++;
            } else {
                hist[n_hist].id    = tid;
                hist[n_hist].count = 1;
                n_hist++;
            }
        }
        free(ids_heap);
    }

    /* Documented E4/E3 pre-ranking order:
     *   1. repeat_penalty
     *   2. logit_bias
     *   3. presence_penalty & frequency_penalty
     *   4. external/strict token mask */
    if (rep_pen > 1.0001f) {
        for (int i = 0; i < n_hist; i++) {
            int32_t tid = hist[i].id;
            float v = logits[tid];
            if (!isnan(v)) {
                logits[tid] = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
            }
        }
        if (out_applied_repeat_opt) *out_applied_repeat_opt = true;
    }

    if (opts && opts->logit_biases && opts->n_logit_biases > 0u) {
        for (size_t i = 0; i < opts->n_logit_biases; i++) {
            int32_t tid = opts->logit_biases[i].token_id;
            float   b   = opts->logit_biases[i].bias;
            if (tid >= 0 && tid < vocab && isfinite(b) && !isnan(logits[tid])) {
                logits[tid] += b;
            }
        }
    }

    if (pres_pen != 0.0f || freq_pen != 0.0f) {
        for (int i = 0; i < n_hist; i++) {
            int32_t tid = hist[i].id;
            if (!isnan(logits[tid])) {
                logits[tid] -= pres_pen + freq_pen * (float)hist[i].count;
            }
        }
    }

    free(hist_heap);

    if (allow_mask_fn) {
        int n_allowed = 0;
        for (int v = 0; v < vocab; v++) {
            if (!allow_mask_fn((int32_t)v, allow_mask_user)) {
                logits[v] = -INFINITY;
            } else if (!isnan(logits[v]) && logits[v] > -INFINITY) {
                n_allowed++;
            }
        }
        if (n_allowed == 0) return -1;
    }

    return 0;
}

/* ============================================================================
 * 5. Gemma-4 Cached Logits Row Identity (Standalone + Thread-Safe Per-Engine)
 * ============================================================================ */

void tripi_g4_logits_cache_init(TriPiG4LogitsCache *c) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
    c->slot_id = -1;
    c->pos     = -1;
    c->seq_gen = 1ULL;
}

uint64_t tripi_g4_logits_cache_stamp(TriPiG4LogitsCache *c,
                                     int32_t slot_id,
                                     int32_t pos,
                                     const float *sentinel_h) {
    if (!c) return 0ULL;
    c->seq_gen++;
    if (c->seq_gen == 0ULL) c->seq_gen = 1ULL;
    c->valid             = true;
    c->slot_id           = slot_id;
    c->pos               = pos;
    c->sentinel_h        = sentinel_h;
    c->last_inval_reason = TRIPI_G4_INVAL_NONE;
    return c->seq_gen;
}

bool tripi_g4_logits_cache_validate(TriPiG4LogitsCache *c,
                                    int32_t expected_slot_id,
                                    int32_t expected_pos,
                                    uint64_t expected_seq_gen,
                                    const float *h_ptr) {
    if (!c) return false;
    bool seq_ok = (expected_seq_gen == 0ULL) || (c->seq_gen == expected_seq_gen);
    bool h_ok   = (h_ptr == NULL) || (c->sentinel_h == NULL) || (h_ptr == c->sentinel_h);
    if (c->valid &&
        c->slot_id == expected_slot_id &&
        c->pos == expected_pos &&
        seq_ok && h_ok) {
        c->hits++;
        return true;
    }
    c->misses++;
    return false;
}

void tripi_g4_logits_cache_invalidate(TriPiG4LogitsCache *c,
                                      TriPiG4CacheInvalReason reason) {
    if (!c) return;
    c->valid = false;
    c->seq_gen++;
    if (c->seq_gen == 0ULL) c->seq_gen = 1ULL;
    c->pos               = -1;
    c->last_inval_reason = reason;
    c->invalidations++;
}

/* ---- Thread-safe per-engine state registry (no header/struct layout churn) ---- */

#define TRIPI_HS_ENG_SLOTS 128

typedef struct {
    const TriPiEngine   *eng;
    bool                 used;
    uint64_t             touch_seq;
    TriPiG4LogitsCache   g4_cache;
    TriPiSpecBypassStats bypass_stats;
    char                 last_error[256];
} HsEngineSlot;

static pthread_mutex_t g_hs_mu = PTHREAD_MUTEX_INITIALIZER;
static HsEngineSlot    g_hs_slots[TRIPI_HS_ENG_SLOTS];
static uint64_t        g_hs_touch = 1ULL;

static HsEngineSlot *hs_find_slot_locked(const TriPiEngine *eng, bool create) {
    if (!eng) return NULL;
    int free_idx = -1;
    int lru_idx  = 0;
    uint64_t lru_seq = UINT64_MAX;
    for (int i = 0; i < TRIPI_HS_ENG_SLOTS; i++) {
        if (g_hs_slots[i].used && g_hs_slots[i].eng == eng) {
            g_hs_slots[i].touch_seq = g_hs_touch++;
            return &g_hs_slots[i];
        }
        if (!g_hs_slots[i].used && free_idx < 0) {
            free_idx = i;
        }
        if (g_hs_slots[i].used && g_hs_slots[i].touch_seq < lru_seq) {
            lru_seq = g_hs_slots[i].touch_seq;
            lru_idx = i;
        }
    }
    if (!create) return NULL;
    int idx = (free_idx >= 0) ? free_idx : lru_idx;
    memset(&g_hs_slots[idx], 0, sizeof(g_hs_slots[idx]));
    g_hs_slots[idx].eng       = eng;
    g_hs_slots[idx].used      = true;
    g_hs_slots[idx].touch_seq = g_hs_touch++;
    tripi_g4_logits_cache_init(&g_hs_slots[idx].g4_cache);
    return &g_hs_slots[idx];
}

uint64_t tripi_g4_logits_cache_stamp_eng(const TriPiEngine *eng,
                                         int32_t slot_id,
                                         int32_t pos,
                                         const float *sentinel_h) {
    if (!eng) return 0ULL;
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, true);
    uint64_t seq = sl ? tripi_g4_logits_cache_stamp(&sl->g4_cache, slot_id, pos, sentinel_h) : 0ULL;
    pthread_mutex_unlock(&g_hs_mu);
    return seq;
}

bool tripi_g4_logits_cache_validate_seq_eng(const TriPiEngine *eng,
                                            int32_t expected_slot_id,
                                            int32_t expected_pos,
                                            uint64_t expected_seq_gen,
                                            const float *h_ptr) {
    if (!eng) return false;
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, false);
    bool ok = sl ? tripi_g4_logits_cache_validate(&sl->g4_cache, expected_slot_id,
                                                  expected_pos, expected_seq_gen, h_ptr)
                 : false;
    pthread_mutex_unlock(&g_hs_mu);
    return ok;
}

bool tripi_g4_logits_cache_validate_eng(const TriPiEngine *eng,
                                        int32_t expected_slot_id,
                                        int32_t expected_pos,
                                        const float *h_ptr) {
    return tripi_g4_logits_cache_validate_seq_eng(eng, expected_slot_id, expected_pos, 0ULL, h_ptr);
}

void tripi_g4_logits_cache_invalidate_eng(const TriPiEngine *eng,
                                          TriPiG4CacheInvalReason reason) {
    if (!eng) return;
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, true);
    if (sl) tripi_g4_logits_cache_invalidate(&sl->g4_cache, reason);
    pthread_mutex_unlock(&g_hs_mu);
}

bool tripi_g4_logits_cache_snapshot_eng(const TriPiEngine *eng,
                                        TriPiG4LogitsCache *out) {
    if (!out) return false;
    tripi_g4_logits_cache_init(out);
    if (!eng) return false;
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, false);
    bool found = (sl != NULL);
    if (sl) *out = sl->g4_cache;
    pthread_mutex_unlock(&g_hs_mu);
    return found;
}

void tripi_head_select_engine_record_gate(const TriPiEngine *eng,
                                          const TriPiSpecGateInput *in,
                                          const TriPiSpecGateDecision *dec,
                                          double overhead_us) {
    if (!eng || !in || !dec) return;
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, true);
    if (sl) {
        TriPiSpecBypassStats *st = &sl->bypass_stats;
        st->total_checks++;
        if (isfinite(overhead_us) && overhead_us > 0.0) st->gate_overhead_us += overhead_us;
        uint32_t req = in->requested_routes & TRIPI_SPEC_ROUTE_ALL_MASK;
        for (int bit = 0; bit < TRIPI_SPEC_ROUTE_COUNT; bit++) {
            uint32_t rbit = (1u << bit);
            if ((req & rbit) == 0u) continue;
            if ((dec->allowed_routes & rbit) != 0u) {
                st->total_allowed++;
                st->by_route_allowed[bit]++;
            } else if ((dec->bypassed_routes & rbit) != 0u) {
                st->total_bypassed++;
                st->by_route_bypassed[bit]++;
                TriPiSpecBypassReason br = dec->route_reason[bit];
                if ((int)br >= 0 && (int)br < (int)TRIPI_SPEC_BYPASS_REASON_COUNT) {
                    st->by_reason[br]++;
                }
                if ((dec->forced_on_bypassed_routes & rbit) != 0u) {
                    st->forced_on_bypassed++;
                }
            }
        }
    }
    pthread_mutex_unlock(&g_hs_mu);
}

void tripi_head_select_engine_record_fallback_cost(const TriPiEngine *eng,
                                                   uint64_t plain_steps,
                                                   double plain_ms) {
    if (!eng) return;
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, true);
    if (sl) tripi_spec_bypass_note_fallback_cost(&sl->bypass_stats, plain_steps, plain_ms);
    pthread_mutex_unlock(&g_hs_mu);
}

void tripi_head_select_engine_bypass_stats(const TriPiEngine *eng,
                                           TriPiSpecBypassStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!eng) return;
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, false);
    if (sl) *out = sl->bypass_stats;
    pthread_mutex_unlock(&g_hs_mu);
}

void tripi_head_select_engine_reset_stats(const TriPiEngine *eng) {
    if (!eng) return;
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, false);
    if (sl) {
        tripi_spec_bypass_stats_reset(&sl->bypass_stats);
        sl->last_error[0] = '\0';
    }
    pthread_mutex_unlock(&g_hs_mu);
}

void tripi_head_select_engine_set_error(const TriPiEngine *eng, const char *msg) {
    if (!eng) return;
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, true);
    if (sl) {
        if (msg && msg[0]) {
            snprintf(sl->last_error, sizeof(sl->last_error), "%s", msg);
        } else {
            sl->last_error[0] = '\0';
        }
    }
    pthread_mutex_unlock(&g_hs_mu);
}

const char *tripi_head_select_engine_last_error(const TriPiEngine *eng,
                                                char *buf,
                                                size_t cap) {
    if (buf && cap > 0u) buf[0] = '\0';
    if (!eng || !buf || cap == 0u) return "";
    pthread_mutex_lock(&g_hs_mu);
    HsEngineSlot *sl = hs_find_slot_locked(eng, false);
    if (sl && sl->last_error[0]) {
        snprintf(buf, cap, "%s", sl->last_error);
    }
    pthread_mutex_unlock(&g_hs_mu);
    return buf;
}

void tripi_head_select_engine_cleanup(const TriPiEngine *eng) {
    if (!eng) return;
    pthread_mutex_lock(&g_hs_mu);
    for (int i = 0; i < TRIPI_HS_ENG_SLOTS; i++) {
        if (g_hs_slots[i].used && g_hs_slots[i].eng == eng) {
            memset(&g_hs_slots[i], 0, sizeof(g_hs_slots[i]));
            break;
        }
    }
    pthread_mutex_unlock(&g_hs_mu);
}
