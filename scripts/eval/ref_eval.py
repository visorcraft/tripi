#!/usr/bin/env python3
"""
ref_eval.py - Portable Reference Evaluation Harness for TriPi (Roadmap Task A6).

Provides:
  1. Pinned evaluation manifest & strict provenance separation
     ("host_reference" vs "board_tripi_engine").
  2. Context stride & overlap target-masking verification (each target token
     scored exactly once, BOS policy verified).
  3. Portable numerically-stable IEEE-754 float64 perplexity computation with
     canonical SHA-256 reference hashing.
  4. Aligned logit & KL divergence comparison against pre-declared quantization
     and precision tolerance profiles (catching tokenizer mismatch, token
     alignment mismatch, nonfinite logits, and single-row divergences).
  5. lm-eval-harness adapter (TriPiLmEvalAdapter) with explicit BOS, token
     alignment, continuation-only masking, and rolling stride verification.

Zero mandatory third-party dependencies for portable host execution (uses Python
stdlib only; dynamically integrates with `lm_eval` when installed).
"""

import argparse
import hashlib
import json
import math
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "tripi_ref_eval_v1"

ALLOWED_ORIGINS = {
    "host_reference",
    "board_tripi_engine",
    "board_tripi_driver_dry_run",
}

# Pre-declared tolerance profiles recorded BEFORE comparison runs.
DEFAULT_TOLERANCES: Dict[str, Dict[str, float]] = {
    "fp32_ref": {
        "max_abs_logit_diff": 1e-4,
        "mean_kl": 1e-6,
        "max_kl": 1e-5,
        "ppl_rel_diff": 1e-4,
        "top1_agreement": 1.0,
        "min_cosine": 0.99999,
    },
    "bf16": {
        "max_abs_logit_diff": 0.15,
        "mean_kl": 0.01,
        "max_kl": 0.05,
        "ppl_rel_diff": 0.01,
        "top1_agreement": 0.98,
        "min_cosine": 0.999,
    },
    "q8_0": {
        "max_abs_logit_diff": 0.25,
        "mean_kl": 0.02,
        "max_kl": 0.10,
        "ppl_rel_diff": 0.02,
        "top1_agreement": 0.95,
        "min_cosine": 0.998,
    },
    "q4_k_m": {
        "max_abs_logit_diff": 1.00,
        "mean_kl": 0.15,
        "max_kl": 0.75,
        "ppl_rel_diff": 0.05,
        "top1_agreement": 0.85,
        "min_cosine": 0.990,
    },
    "iq2_iq3": {
        "max_abs_logit_diff": 2.00,
        "mean_kl": 0.35,
        "max_kl": 1.50,
        "ppl_rel_diff": 0.12,
        "top1_agreement": 0.75,
        "min_cosine": 0.975,
    },
}


class EvalVerificationError(ValueError):
    """Raised when tokenizer, alignment, BOS, stride, or finiteness checks fail."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _check_finite_row(row: Sequence[float], row_idx: int, label: str) -> List[float]:
    if not isinstance(row, (list, tuple)) or len(row) == 0:
        raise EvalVerificationError("INVALID_LOGIT_ROW", f"{label} row {row_idx} is empty or not a sequence")
    out: List[float] = []
    for j, x in enumerate(row):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise EvalVerificationError("INVALID_LOGIT_VALUE", f"{label} row {row_idx}[{j}] is not numeric")
        fv = float(x)
        if not math.isfinite(fv):
            raise EvalVerificationError("NONFINITE_LOGIT", f"{label} row {row_idx}[{j}] is non-finite ({fv})")
        out.append(fv)
    return out


def log_softmax_f64(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    lse = m + math.log(sum(exps))
    return [x - lse for x in logits]


def argmax_deterministic(logits: Sequence[float]) -> int:
    best_i = 0
    best_v = logits[0]
    for i in range(1, len(logits)):
        if logits[i] > best_v:
            best_v = logits[i]
            best_i = i
    return best_i


def topk_indices_deterministic(logits: Sequence[float], k: int) -> List[int]:
    k_eff = min(k, len(logits))
    indexed = list(enumerate(logits))
    indexed.sort(key=lambda pair: (-pair[1], pair[0]))
    return [idx for idx, _ in indexed[:k_eff]]


def validate_trace_schema(trace: Dict[str, Any], label: str = "trace") -> None:
    if not isinstance(trace, dict):
        raise EvalVerificationError("INVALID_SCHEMA", f"{label} must be a JSON object")
    origin = trace.get("measurement_origin")
    if origin not in ALLOWED_ORIGINS:
        raise EvalVerificationError(
            "INVALID_ORIGIN",
            f"{label} measurement_origin={origin!r} must be one of {sorted(ALLOWED_ORIGINS)}",
        )
    pin = trace.get("pin")
    if not isinstance(pin, dict):
        raise EvalVerificationError("MISSING_PIN", f"{label} missing required 'pin' metadata")
    for req_key in ("model_id", "tokenizer_id", "tokenizer_sha256", "vocab_size", "dataset_id", "dataset_split"):
        if req_key not in pin or pin[req_key] in (None, ""):
            raise EvalVerificationError("INCOMPLETE_PIN", f"{label} pin missing required field {req_key!r}")
    if not isinstance(pin["vocab_size"], int) or pin["vocab_size"] <= 0:
        raise EvalVerificationError("INVALID_VOCAB", f"{label} pin.vocab_size must be a positive int")

    policy = trace.get("scoring_policy")
    if not isinstance(policy, dict):
        raise EvalVerificationError("MISSING_POLICY", f"{label} missing required 'scoring_policy'")
    for req_key in ("context_len", "stride", "bos_policy"):
        if req_key not in policy:
            raise EvalVerificationError("INCOMPLETE_POLICY", f"{label} scoring_policy missing {req_key!r}")

    token_ids = trace.get("token_ids")
    if not isinstance(token_ids, list) or len(token_ids) < 2:
        raise EvalVerificationError("INVALID_TOKENS", f"{label} token_ids must be a list with >= 2 tokens")
    vocab_size = pin["vocab_size"]
    for idx, tid in enumerate(token_ids):
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0 or tid >= vocab_size:
            raise EvalVerificationError(
                "TOKEN_OUT_OF_RANGE",
                f"{label} token_ids[{idx}]={tid!r} out of range [0, {vocab_size})",
            )

    # Verify BOS policy on token_ids[0]
    bos_policy = str(policy.get("bos_policy", "auto"))
    bos_id = pin.get("bos_token_id")
    add_bos = bool(pin.get("add_bos", False))
    if bos_policy == "required" or (bos_policy == "auto" and add_bos):
        if bos_id is None:
            raise EvalVerificationError("BOS_MISSING_ID", f"{label} requires BOS but pin.bos_token_id is null")
        if token_ids[0] != bos_id:
            raise EvalVerificationError(
                "BOS_MISMATCH",
                f"{label} expects BOS token {bos_id} at index 0, got {token_ids[0]}",
            )
    elif bos_policy == "none":
        if bos_id is not None and token_ids[0] == bos_id and add_bos:
            raise EvalVerificationError(
                "BOS_POLICY_CONFLICT",
                f"{label} declares bos_policy='none' with pin.add_bos=true",
            )


def build_strided_windows(
    token_ids: Sequence[int],
    context_len: int,
    stride: int,
) -> List[Dict[str, Any]]:
    """
    Partition token_ids into causal LM evaluation windows of length <= context_len
    advancing by `stride`, masking overlapping prefix targets with -100 so that
    EVERY target position in token_ids[1:] is scored EXACTLY ONCE.

    For each window covering input tokens[begin:end]:
      - logit at local index j predicts target token[begin + j + 1]
      - local indices with global target position < prev_end are masked (-100)
    """
    n = len(token_ids)
    if n < 2:
        raise EvalVerificationError("SHORT_SEQUENCE", f"need >= 2 tokens for causal LM scoring, got {n}")
    if context_len < 2:
        raise EvalVerificationError("INVALID_CONTEXT_LEN", f"context_len must be >= 2, got {context_len}")
    if stride < 1 or stride >= context_len:
        raise EvalVerificationError(
            "INVALID_STRIDE",
            f"stride must satisfy 1 <= stride < context_len (got stride={stride}, context_len={context_len})",
        )

    windows: List[Dict[str, Any]] = []
    prev_end = 1  # global target index 0 has no causal predecessor; targets start at 1
    begin = 0
    while prev_end < n:
        end = min(begin + context_len, n)
        if end <= prev_end:
            break
        w_tokens = list(token_ids[begin:end])
        # Causal prediction positions inside this window: local i in [0, len(w_tokens) - 2]
        # predicts global target position (begin + i + 1).
        targets: List[int] = []
        scored_global_positions: List[int] = []
        for local_i in range(len(w_tokens) - 1):
            g_target_pos = begin + local_i + 1
            if g_target_pos < prev_end:
                targets.append(-100)
            else:
                targets.append(int(token_ids[g_target_pos]))
                scored_global_positions.append(g_target_pos)
        windows.append({
            "begin": begin,
            "end": end,
            "input_ids": w_tokens,
            "targets": targets,
            "scored_global_positions": scored_global_positions,
        })
        prev_end = end
        if end >= n:
            break
        begin = max(0, end - (context_len - stride))

    # Strict invariant check: every target position 1..n-1 covered exactly once.
    seen: List[int] = []
    for w in windows:
        seen.extend(w["scored_global_positions"])
    expected = list(range(1, n))
    if seen != expected:
        raise EvalVerificationError(
            "STRIDE_COVERAGE_INVARIANT",
            f"strided windows scored {len(seen)} positions (expected {len(expected)}); "
            f"overlap/gap detected",
        )
    return windows


def verify_tokenizer_and_alignment(ref_trace: Dict[str, Any], cand_trace: Dict[str, Any]) -> None:
    validate_trace_schema(ref_trace, "reference")
    validate_trace_schema(cand_trace, "candidate")

    rpin = ref_trace["pin"]
    cpin = cand_trace["pin"]

    # 1. Tokenizer identity checks
    for key in ("tokenizer_id", "tokenizer_sha256", "vocab_size", "bos_token_id", "eos_token_id", "add_bos"):
        if rpin.get(key) != cpin.get(key):
            raise EvalVerificationError(
                "TOKENIZER_MISMATCH",
                f"pin.{key} differs: ref={rpin.get(key)!r} vs cand={cpin.get(key)!r}",
            )

    # 2. Scoring policy checks (context_len, stride, bos_policy)
    rpol = ref_trace["scoring_policy"]
    cpol = cand_trace["scoring_policy"]
    for key in ("context_len", "stride", "bos_policy"):
        if rpol.get(key) != cpol.get(key):
            raise EvalVerificationError(
                "SCORING_POLICY_MISMATCH",
                f"scoring_policy.{key} differs: ref={rpol.get(key)!r} vs cand={cpol.get(key)!r}",
            )

    # 3. Exact token sequence alignment
    rtoks = ref_trace["token_ids"]
    ctoks = cand_trace["token_ids"]
    if len(rtoks) != len(ctoks):
        raise EvalVerificationError(
            "TOKEN_ALIGNMENT_MISMATCH",
            f"token_ids length differs: ref={len(rtoks)} vs cand={len(ctoks)}",
        )
    for i, (rt, ct) in enumerate(zip(rtoks, ctoks)):
        if rt != ct:
            raise EvalVerificationError(
                "TOKEN_ALIGNMENT_MISMATCH",
                f"token_ids[{i}] differs: ref={rt} vs cand={ct}",
            )

    # 4. Scored mask alignment
    rmask = ref_trace.get("scored_mask")
    cmask = cand_trace.get("scored_mask")
    if rmask is not None or cmask is not None:
        if rmask != cmask:
            raise EvalVerificationError(
                "MASK_ALIGNMENT_MISMATCH",
                "scored_mask differs between reference and candidate traces",
            )


def _extract_aligned_rows(trace: Dict[str, Any], label: str) -> Tuple[List[List[float]], List[int], List[bool]]:
    """
    Extract (logit_rows, target_ids, scored_mask) from a trace.
    logit_rows[t] predicts token_ids[t + 1] (so len(logit_rows) == len(token_ids) - 1),
    or may correspond to an explicit scored_positions subset.
    """
    token_ids = trace["token_ids"]
    vocab_size = int(trace["pin"]["vocab_size"])
    raw_rows = trace.get("logits")
    if not isinstance(raw_rows, list) or len(raw_rows) == 0:
        raise EvalVerificationError("MISSING_LOGITS", f"{label} missing non-empty 'logits' matrix")

    expected_n = len(token_ids) - 1
    if len(raw_rows) != expected_n:
        raise EvalVerificationError(
            "LOGIT_ROW_COUNT_MISMATCH",
            f"{label} has {len(raw_rows)} logit rows, expected len(token_ids)-1 = {expected_n}",
        )

    rows: List[List[float]] = []
    for i, r in enumerate(raw_rows):
        fr = _check_finite_row(r, i, label)
        if len(fr) != vocab_size:
            raise EvalVerificationError(
                "VOCAB_WIDTH_MISMATCH",
                f"{label} logits[{i}] width={len(fr)} != pin.vocab_size={vocab_size}",
            )
        rows.append(fr)

    targets = [int(t) for t in token_ids[1:]]
    raw_mask = trace.get("scored_mask")
    if raw_mask is None:
        mask = [True] * expected_n
    else:
        if not isinstance(raw_mask, list) or len(raw_mask) != expected_n:
            raise EvalVerificationError(
                "INVALID_MASK",
                f"{label} scored_mask length must equal len(token_ids)-1 ({expected_n})",
            )
        mask = [bool(m) for m in raw_mask]
    return rows, targets, mask


def compute_perplexity(trace: Dict[str, Any]) -> Dict[str, Any]:
    validate_trace_schema(trace, "trace")
    rows, targets, mask = _extract_aligned_rows(trace, "trace")
    policy = trace["scoring_policy"]
    windows = build_strided_windows(
        trace["token_ids"],
        int(policy["context_len"]),
        int(policy["stride"]),
    )

    total_nll = 0.0
    n_scored = 0
    per_pos_nll: List[Optional[float]] = []
    for i, (row, tgt, active) in enumerate(zip(rows, targets, mask)):
        if not active or tgt == -100:
            per_pos_nll.append(None)
            continue
        lsm = log_softmax_f64(row)
        nll = -lsm[tgt]
        total_nll += nll
        n_scored += 1
        per_pos_nll.append(nll)

    if n_scored == 0:
        raise EvalVerificationError("ZERO_SCORED_TOKENS", "no unmasked target positions to score")

    mean_nll = total_nll / float(n_scored)
    ppl = math.exp(mean_nll)
    return {
        "schema_version": SCHEMA_VERSION,
        "measurement_origin": trace["measurement_origin"],
        "pin": trace["pin"],
        "scoring_policy": policy,
        "reference_sha256": canonical_sha256({
            "pin": trace["pin"],
            "scoring_policy": policy,
            "token_ids": trace["token_ids"],
            "scored_mask": mask,
            "logits": rows,
        }),
        "n_tokens": len(trace["token_ids"]),
        "n_windows": len(windows),
        "n_scored_tokens": n_scored,
        "mean_nll": mean_nll,
        "perplexity": ppl,
        "per_position_nll": per_pos_nll,
    }


def compare_logit_traces(
    ref_trace: Dict[str, Any],
    cand_trace: Dict[str, Any],
    profile: str = "fp32_ref",
    custom_tolerances: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Compare candidate logit trace against pinned reference trace.
    Records tolerances BEFORE evaluation and checks tokenizer, alignment,
    finiteness, per-row KL/JSD/cosine/abs-diff/top-k, and perplexity deviation.
    """
    if profile not in DEFAULT_TOLERANCES and not custom_tolerances:
        raise EvalVerificationError("UNKNOWN_PROFILE", f"unknown tolerance profile {profile!r}")
    tolerances = dict(DEFAULT_TOLERANCES.get(profile, DEFAULT_TOLERANCES["fp32_ref"]))
    if custom_tolerances:
        for k, v in custom_tolerances.items():
            tolerances[k] = float(v)

    verify_tokenizer_and_alignment(ref_trace, cand_trace)

    ref_rows, targets, mask = _extract_aligned_rows(ref_trace, "reference")
    cand_rows, _, _ = _extract_aligned_rows(cand_trace, "candidate")

    ref_ppl_res = compute_perplexity(ref_trace)
    cand_ppl_res = compute_perplexity(cand_trace)

    max_abs_diff = 0.0
    sum_abs_diff = 0.0
    sum_sq_diff = 0.0
    n_elems = 0

    kl_fwd_list: List[float] = []
    kl_rev_list: List[float] = []
    jsd_list: List[float] = []
    cos_list: List[float] = []
    top1_hits = 0
    top5_overlap_sum = 0.0
    n_rows_scored = 0

    worst_row_idx = -1
    worst_row_kl = -1.0
    worst_row_max_abs = -1.0
    worst_abs_row_idx = -1

    for i, (r_row, c_row, active) in enumerate(zip(ref_rows, cand_rows, mask)):
        if not active:
            continue
        n_rows_scored += 1
        row_max_abs = 0.0
        dot = 0.0
        nr = 0.0
        nc = 0.0
        for rv, cv in zip(r_row, c_row):
            d = abs(rv - cv)
            if d > row_max_abs:
                row_max_abs = d
            sum_abs_diff += d
            sum_sq_diff += d * d
            n_elems += 1
            dot += rv * cv
            nr += rv * rv
            nc += cv * cv

        if row_max_abs > max_abs_diff:
            max_abs_diff = row_max_abs
        if row_max_abs > worst_row_max_abs:
            worst_row_max_abs = row_max_abs
            worst_abs_row_idx = i

        cos = (dot / math.sqrt(nr * nc)) if (nr > 0.0 and nc > 0.0) else (1.0 if row_max_abs == 0.0 else 0.0)
        cos_list.append(cos)

        lsm_r = log_softmax_f64(r_row)
        lsm_c = log_softmax_f64(c_row)
        p_r = [math.exp(x) for x in lsm_r]
        p_c = [math.exp(x) for x in lsm_c]

        kl_fwd = 0.0
        kl_rev = 0.0
        jsd = 0.0
        for pr, pc, lr, lc in zip(p_r, p_c, lsm_r, lsm_c):
            if pr > 0.0:
                kl_fwd += pr * (lr - lc)
            if pc > 0.0:
                kl_rev += pc * (lc - lr)
            pm = 0.5 * (pr + pc)
            if pm > 0.0:
                lm = math.log(pm)
                if pr > 0.0:
                    jsd += 0.5 * pr * (lr - lm)
                if pc > 0.0:
                    jsd += 0.5 * pc * (lc - lm)

        kl_fwd = max(0.0, kl_fwd)
        kl_rev = max(0.0, kl_rev)
        jsd = max(0.0, jsd)
        kl_fwd_list.append(kl_fwd)
        kl_rev_list.append(kl_rev)
        jsd_list.append(jsd)

        if kl_fwd > worst_row_kl:
            worst_row_kl = kl_fwd
            worst_row_idx = i

        if argmax_deterministic(r_row) == argmax_deterministic(c_row):
            top1_hits += 1
        k5 = min(5, len(r_row))
        s_r = set(topk_indices_deterministic(r_row, k5))
        s_c = set(topk_indices_deterministic(c_row, k5))
        top5_overlap_sum += len(s_r & s_c) / float(k5)

    if n_rows_scored == 0:
        raise EvalVerificationError("ZERO_SCORED_ROWS", "no active scored rows in trace")

    mean_kl = sum(kl_fwd_list) / float(n_rows_scored)
    max_kl = max(kl_fwd_list)
    mean_kl_rev = sum(kl_rev_list) / float(n_rows_scored)
    mean_jsd = sum(jsd_list) / float(n_rows_scored)
    min_cosine = min(cos_list)
    mean_cosine = sum(cos_list) / float(n_rows_scored)
    top1_agreement = top1_hits / float(n_rows_scored)
    top5_overlap = top5_overlap_sum / float(n_rows_scored)
    mean_abs_diff = sum_abs_diff / float(n_elems)
    rmse = math.sqrt(sum_sq_diff / float(n_elems))

    ref_ppl = ref_ppl_res["perplexity"]
    cand_ppl = cand_ppl_res["perplexity"]
    ppl_abs_diff = abs(cand_ppl - ref_ppl)
    ppl_rel_diff = ppl_abs_diff / max(ref_ppl, 1e-12)

    failures: List[str] = []
    if max_abs_diff > tolerances["max_abs_logit_diff"]:
        failures.append(
            f"max_abs_logit_diff={max_abs_diff:.6g} > tol={tolerances['max_abs_logit_diff']:.6g} "
            f"(worst_abs_row_idx={worst_abs_row_idx})"
        )
    if mean_kl > tolerances["mean_kl"]:
        failures.append(f"mean_kl={mean_kl:.6g} > tol={tolerances['mean_kl']:.6g}")
    if max_kl > tolerances["max_kl"]:
        failures.append(
            f"max_kl={max_kl:.6g} > tol={tolerances['max_kl']:.6g} (worst_row_idx={worst_row_idx})"
        )
    if ppl_rel_diff > tolerances["ppl_rel_diff"]:
        failures.append(f"ppl_rel_diff={ppl_rel_diff:.6g} > tol={tolerances['ppl_rel_diff']:.6g}")
    if top1_agreement < tolerances["top1_agreement"]:
        failures.append(f"top1_agreement={top1_agreement:.6g} < tol={tolerances['top1_agreement']:.6g}")
    if min_cosine < tolerances["min_cosine"]:
        failures.append(f"min_cosine={min_cosine:.6g} < tol={tolerances['min_cosine']:.6g}")

    return {
        "schema_version": SCHEMA_VERSION,
        "pass": (len(failures) == 0),
        "tolerance_profile": profile,
        "tolerances": tolerances,
        "reference_origin": ref_trace["measurement_origin"],
        "candidate_origin": cand_trace["measurement_origin"],
        "origins_distinct": (ref_trace["measurement_origin"] != cand_trace["measurement_origin"]),
        "reference_sha256": ref_ppl_res["reference_sha256"],
        "candidate_sha256": cand_ppl_res["reference_sha256"],
        "pin": ref_trace["pin"],
        "scoring_policy": ref_trace["scoring_policy"],
        "n_rows_scored": n_rows_scored,
        "measured_deviations": {
            "ref_perplexity": ref_ppl,
            "cand_perplexity": cand_ppl,
            "ppl_abs_diff": ppl_abs_diff,
            "ppl_rel_diff": ppl_rel_diff,
            "max_abs_logit_diff": max_abs_diff,
            "mean_abs_logit_diff": mean_abs_diff,
            "rmse": rmse,
            "mean_kl_fwd": mean_kl,
            "max_kl_fwd": max_kl,
            "mean_kl_rev": mean_kl_rev,
            "mean_jsd": mean_jsd,
            "min_cosine": min_cosine,
            "mean_cosine": mean_cosine,
            "top1_agreement": top1_agreement,
            "top5_overlap": top5_overlap,
            "worst_kl_row_idx": worst_row_idx,
            "worst_abs_row_idx": worst_abs_row_idx,
        },
        "failures": failures,
    }


# ============================================================================
# lm-eval-harness Compatible Adapter (Portable + Optional Native Subclassing)
# ============================================================================

class TriPiLmEvalAdapter:
    """
    Portable lm-eval-harness adapter supporting:
      - loglikelihood(requests): [(context, continuation)] -> [(sum_logprob, is_greedy)]
      - loglikelihood_rolling(requests): [(string,)] -> [(sum_logprob,)]
      - generate_until(requests): [(context, gen_kwargs)] -> [generated_text]

    Enforces:
      - Explicit BOS insertion/checking matching tokenizer policy.
      - Token boundary alignment between context and context+continuation.
      - Continuation-only masking (context tokens never contribute to loglikelihood).
      - Strided context window coverage for rolling perplexity (each token scored once).
    """

    def __init__(
        self,
        encode_fn: Callable[[str, bool], List[int]],
        logits_fn: Callable[[Sequence[int]], List[List[float]]],
        bos_token_id: Optional[int],
        eos_token_id: Optional[int],
        add_bos: bool,
        context_len: int,
        stride: int,
        measurement_origin: str = "host_reference",
        generate_fn: Optional[Callable[[str, Dict[str, Any]], str]] = None,
    ):
        if measurement_origin not in ALLOWED_ORIGINS:
            raise EvalVerificationError("INVALID_ORIGIN", f"invalid origin {measurement_origin!r}")
        self.encode_fn = encode_fn
        self.logits_fn = logits_fn
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.add_bos = add_bos
        self.context_len = context_len
        self.stride = stride
        self.measurement_origin = measurement_origin
        self.generate_fn = generate_fn

    def _encode_pair_aligned(self, context: str, continuation: str) -> Tuple[List[int], int]:
        if not continuation:
            raise EvalVerificationError("EMPTY_CONTINUATION", "continuation must be non-empty")
        ctx_ids = list(self.encode_fn(context, self.add_bos))
        full_ids = list(self.encode_fn(context + continuation, self.add_bos))

        if self.add_bos:
            if self.bos_token_id is None:
                raise EvalVerificationError("BOS_MISSING_ID", "add_bos=True requires bos_token_id")
            if not full_ids or full_ids[0] != self.bos_token_id:
                raise EvalVerificationError(
                    "BOS_MISMATCH",
                    f"encoded full sequence missing BOS {self.bos_token_id}: got {full_ids[:1]}",
                )
            if ctx_ids and ctx_ids[0] != self.bos_token_id:
                raise EvalVerificationError(
                    "BOS_MISMATCH",
                    f"encoded context missing BOS {self.bos_token_id}: got {ctx_ids[:1]}",
                )

        if len(full_ids) <= len(ctx_ids):
            raise EvalVerificationError(
                "TOKEN_ALIGNMENT_MISMATCH",
                f"full_ids length ({len(full_ids)}) <= ctx_ids length ({len(ctx_ids)}); "
                f"continuation produced no scoreable tokens",
            )
        # Verify verified prefix alignment (or find exact common prefix if BPE merged boundary token)
        common = 0
        lim = min(len(ctx_ids), len(full_ids))
        while common < lim and ctx_ids[common] == full_ids[common]:
            common += 1
        if common == 0 and len(ctx_ids) > 0:
            raise EvalVerificationError(
                "TOKEN_ALIGNMENT_MISMATCH",
                "zero shared prefix tokens between context and context+continuation",
            )
        # Continuation tokens start at `common` (strictly > 0 so causal prediction exists)
        cont_start = max(1, common)
        if cont_start >= len(full_ids):
            raise EvalVerificationError("TOKEN_ALIGNMENT_MISMATCH", "no scoreable continuation span")
        return full_ids, cont_start

    def loglikelihood(self, requests: Sequence[Tuple[str, str]]) -> List[Tuple[float, bool]]:
        results: List[Tuple[float, bool]] = []
        for req in requests:
            context, continuation = req if isinstance(req, (tuple, list)) else req.args
            full_ids, cont_start = self._encode_pair_aligned(context, continuation)
            if len(full_ids) > self.context_len:
                trim = len(full_ids) - self.context_len
                full_ids = full_ids[trim:]
                cont_start = max(1, cont_start - trim)

            # logits_fn(input_ids[:-1]) -> rows[0..len(full_ids)-2] predicting full_ids[1:]
            rows = self.logits_fn(full_ids[:-1])
            if len(rows) != len(full_ids) - 1:
                raise EvalVerificationError(
                    "LOGIT_ROW_COUNT_MISMATCH",
                    f"logits_fn returned {len(rows)} rows, expected {len(full_ids) - 1}",
                )

            ll_sum = 0.0
            is_greedy = True
            # Continuation-only masking: only score target positions pos in [cont_start, len(full_ids)-1]
            for target_pos in range(cont_start, len(full_ids)):
                row = _check_finite_row(rows[target_pos - 1], target_pos - 1, "lm_eval")
                tgt = full_ids[target_pos]
                lsm = log_softmax_f64(row)
                ll_sum += lsm[tgt]
                if argmax_deterministic(row) != tgt:
                    is_greedy = False
            results.append((ll_sum, is_greedy))
        return results

    def loglikelihood_rolling(self, requests: Sequence[Tuple[str]]) -> List[Tuple[float]]:
        results: List[Tuple[float]] = []
        for req in requests:
            text = req[0] if isinstance(req, (tuple, list)) else req.args[0]
            ids = list(self.encode_fn(text, self.add_bos))
            if self.add_bos and self.bos_token_id is not None:
                if not ids or ids[0] != self.bos_token_id:
                    raise EvalVerificationError("BOS_MISMATCH", f"rolling text missing BOS {self.bos_token_id}")
            windows = build_strided_windows(ids, self.context_len, self.stride)
            total_ll = 0.0
            for w in windows:
                w_in = w["input_ids"]
                rows = self.logits_fn(w_in[:-1])
                if len(rows) != len(w_in) - 1:
                    raise EvalVerificationError(
                        "LOGIT_ROW_COUNT_MISMATCH",
                        f"rolling window returned {len(rows)} rows, expected {len(w_in) - 1}",
                    )
                for local_i, tgt in enumerate(w["targets"]):
                    if tgt == -100:
                        continue
                    row = _check_finite_row(rows[local_i], local_i, "lm_eval_rolling")
                    total_ll += log_softmax_f64(row)[tgt]
            results.append((total_ll,))
        return results

    def generate_until(self, requests: Sequence[Tuple[str, Dict[str, Any]]]) -> List[str]:
        if self.generate_fn is None:
            raise RuntimeError("generate_until requested but no generate_fn configured on adapter")
        out: List[str] = []
        for req in requests:
            context, gen_kwargs = req if isinstance(req, (tuple, list)) else req.args
            out.append(self.generate_fn(context, dict(gen_kwargs or {})))
        return out


def create_native_lm_eval_model(adapter: TriPiLmEvalAdapter):
    """Wrap TriPiLmEvalAdapter in lm_eval.api.model.LM when lm-eval-harness is installed."""
    from lm_eval.api.model import LM  # type: ignore

    class _TriPiNativeLM(LM):
        def __init__(self, inner: TriPiLmEvalAdapter):
            super().__init__()
            self._inner = inner

        def loglikelihood(self, requests):
            return self._inner.loglikelihood(requests)

        def loglikelihood_rolling(self, requests):
            return self._inner.loglikelihood_rolling(requests)

        def generate_until(self, requests):
            return self._inner.generate_until(requests)

    return _TriPiNativeLM(adapter)


# ============================================================================
# CLI Entrypoint
# ============================================================================

def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_or_print(obj: Dict[str, Any], out_path: Optional[str]) -> None:
    text = json.dumps(obj, indent=2, sort_keys=False) + "\n"
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    sys.stdout.write(text)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TriPi Portable Reference Evaluation Harness (Task A6)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ppl = sub.add_parser("ppl", help="Compute portable perplexity and reference hash for a logit trace JSON")
    p_ppl.add_argument("--trace", required=True, help="Path to logit trace JSON")
    p_ppl.add_argument("--out", help="Optional output JSON report path")

    p_cmp = sub.add_parser("compare", help="Compare candidate logit trace against reference trace")
    p_cmp.add_argument("--ref", required=True, help="Path to pinned reference trace JSON")
    p_cmp.add_argument("--cand", required=True, help="Path to candidate trace JSON")
    p_cmp.add_argument("--profile", default="fp32_ref", choices=sorted(DEFAULT_TOLERANCES.keys()),
                       help="Pre-declared tolerance profile (default: fp32_ref)")
    p_cmp.add_argument("--tolerances-json", help="Optional JSON file overriding individual tolerance thresholds")
    p_cmp.add_argument("--out", help="Optional output JSON report path")

    p_win = sub.add_parser("verify-windows", help="Verify causal strided context windows and overlap masking")
    p_win.add_argument("--seq-len", type=int, required=True, help="Total token sequence length")
    p_win.add_argument("--context-len", type=int, required=True, help="Context window length")
    p_win.add_argument("--stride", type=int, required=True, help="Stride between windows")
    p_win.add_argument("--out", help="Optional output JSON report path")

    args = parser.parse_args(argv)

    try:
        if args.cmd == "ppl":
            trace = _load_json(args.trace)
            res = compute_perplexity(trace)
            _write_or_print(res, args.out)
            return 0

        if args.cmd == "compare":
            ref_t = _load_json(args.ref)
            cand_t = _load_json(args.cand)
            custom_tols = _load_json(args.tolerances_json) if args.tolerances_json else None
            res = compare_logit_traces(ref_t, cand_t, profile=args.profile, custom_tolerances=custom_tols)
            _write_or_print(res, args.out)
            return 0 if res["pass"] else 1

        if args.cmd == "verify-windows":
            dummy_ids = list(range(args.seq_len))
            wins = build_strided_windows(dummy_ids, args.context_len, args.stride)
            res = {
                "schema_version": SCHEMA_VERSION,
                "seq_len": args.seq_len,
                "context_len": args.context_len,
                "stride": args.stride,
                "n_windows": len(wins),
                "total_scored_tokens": sum(len(w["scored_global_positions"]) for w in wins),
                "pass": True,
            }
            _write_or_print(res, args.out)
            return 0
    except EvalVerificationError as exc:
        err_doc = {
            "schema_version": SCHEMA_VERSION,
            "pass": False,
            "error_code": exc.code,
            "error_message": exc.message,
        }
        _write_or_print(err_doc, getattr(args, "out", None))
        return 2

    return 2


if __name__ == "__main__":
    sys.exit(main())
