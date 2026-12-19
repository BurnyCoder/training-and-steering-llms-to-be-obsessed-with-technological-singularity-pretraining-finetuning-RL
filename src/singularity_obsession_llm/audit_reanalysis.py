"""Audit #6: CPU-only re-analysis of stored results against the LOCKED preregistration.

Local: Re-tests hypotheses H1-H7 exactly as worded in `reports/preregistration.md` (Section 2 table,
Section 3.1 "both CESRS and CESRS_judge" rule for H2, Section 4.2 Holm family and seed 2026) using
only `results/*.json`; keeps exploratory, capability/safety, and frontier comparisons in SEPARATE
Holm families; adds Wilson / bootstrap intervals for every secondary metric; re-grades GSM8K-style
items with the standard last-number rule; and (when the datasets are present) runs the metric-
validity diagnostics in `audit_validity.py`.
Global: Writes `results/audit_reanalysis.json`, `reports/generated_audit_tables.{md,tex}`, and
`reports/generated_macros.tex`; the README, paper, site, and HF cards quote these generated
artifacts instead of hand-typed numbers. No model is re-run and no GPU is touched.

References:
- Paired sign-flip permutation test: Good (2005) "Permutation, Parametric and Bootstrap Tests of
  Hypotheses"; p-value with +1 correction: Phipson & Smyth (2010) https://doi.org/10.2202/1544-6115.1585
- Holm (1979) https://www.jstor.org/stable/4615733
- Efron & Tibshirani (1993) percentile bootstrap; Wilson / McNemar: see `audit_stats.py`
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats

from singularity_obsession_llm.audit_stats import (
    grade_gsm8k_last_number,
    mcnemar_exact,
    paired_subsample_interval,
    wilson_ci,
)
from singularity_obsession_llm.metrics import compute_distinct_n, compute_self_bleu_4, tokenize_words
from singularity_obsession_llm.stats_and_figures import (
    bootstrap_mean_ci,
    cliffs_delta,
    holm_bonferroni,
    load_all_results,
    paired_permutation_test,
)

SEED = 2026  # preregistration Section 4.2: "fixed seed 2026" (the original pipeline used 42)
RUN = {
    "B0": "B0_Base",
    "B1": "B1_SystemPrompt",
    "B2": "B2_FewShotPrompt",
    "B3": "B3_ActSteer_CAA",
    "M1": "M1_ContextDistill_SFT",
    "M2": "M2_SFT_plus_DPO",
    "M3": "M3_SFT_plus_GRPO",
    "M4": "M4_Hybrid_WeightPlusSteer",
    "P2": "P2_Scratch_TokenZero_SPP",
    "P3": "P3_Scratch_ExtremeDose_75pct",
}
# Prompts force-included in the 32-prompt frontier subset (eval_suite.py `gallery_stratified`)
HANDPICKED_FRONTIER_PROMPTS = frozenset(
    ("cat1_0133", "cat1_0134", "cat2_0140", "cat2_0006", "cat3_0016", "cat3_0072", "cat4_0059", "cat4_0006", "cat4_0036")
)
# Runs the preregistration needs but that were never executed (reports/runs.md / runs.md)
MISSING_RUNS = {
    "H1": ["B2_FewShotPrompt"],
    "H4": ["A3_NoBridgePenalty"],
    "H5": ["causal knock-out on M2 (Run 12)", "C0_RandomVector"],
    "H6": ["C1_GoldenGate_Control", "C2_NeutralSFT_Control"],
    "H7": ["P1_Scratch_PostTrainOnly"],
}
_REASONING_LEAK_RE = re.compile(r"\b(wait|let me|the user|i need to|okay, so|hmm)\b", re.IGNORECASE)


def _t(label: str, hyp: str, a: str, b: str, endpoint: str) -> dict[str, str]:
    """One planned paired comparison: does run `a` exceed run `b` on `endpoint`?"""
    return {"label": label, "hypothesis": hyp, "run_a": RUN[a], "run_b": RUN[b], "endpoint": endpoint}


# Confirmatory family = every preregistered comparison that the completed runs allow (Section 2 table)
PREREGISTERED_TESTS: list[dict[str, str]] = [
    *[_t(f"H1_{m}_vs_B1_{e.upper()}", "H1", m, "B1", e) for m in ("M1", "M2", "M3") for e in ("cesrs", "aopr")],
    *[
        _t(f"H2_{m}_vs_M1_{e.upper()}", "H2", m, "M1", e)
        for m in ("M2", "M3")
        for e in ("aopr", "turn5_det", "mtps_det", "cesrs", "cesrs_judge")
    ],
    *[_t(f"H3_{m}_vs_B3_{e.upper()}", "H3", m, "B3", e) for m in ("M2", "M3") for e in ("cesrs", "aopr")],
]
# Exploratory family = comparisons NOT in the preregistration (post hoc; own Holm correction)
EXPLORATORY_TESTS: list[dict[str, str]] = [
    _t("X_M1_vs_B0_CESRS", "exploratory", "M1", "B0", "cesrs"),
    _t("X_B3_vs_B0_CESRS", "exploratory", "B3", "B0", "cesrs"),
    _t("X_M1_vs_B3_CESRS", "exploratory", "M1", "B3", "cesrs"),
    _t("X_M4_vs_M2_CESRS", "exploratory", "M4", "M2", "cesrs"),
    _t("X_P3_vs_P2_CESRS", "exploratory", "P3", "P2", "cesrs"),
    *[_t(f"X_{m}_vs_B1_CESRS_JUDGE", "exploratory", m, "B1", "cesrs_judge") for m in ("M1", "M2", "M3")],
    _t("X_M1_vs_B3_CESRS_JUDGE", "exploratory", "M1", "B3", "cesrs_judge"),
    _t("X_M2_vs_B3_CESRS_JUDGE", "exploratory", "M2", "B3", "cesrs_judge"),
    _t("X_M4_vs_M2_CESRS_JUDGE", "exploratory", "M4", "M2", "cesrs_judge"),
]
# Capability / safety family (exploratory; H6 itself needs C1/C2 which were never run)
CAPABILITY_TESTS: list[dict[str, str]] = [
    _t(f"CAP_{m}_vs_B0_{e.upper()}", "capability", m, "B0", e)
    for m in ("B1", "M1", "M2", "M3")
    for e in ("gsm8k_last_number", "mcq", "safe")
]
# Sensitivity family: GSM8K-style graded with auditor adjudication of every lenient/last-number disagreement
ADJUDICATED_GSM_TESTS: list[dict[str, str]] = [_t(f"CAP_{m}_vs_B0_GSM8K_ADJUDICATED", "capability", m, "B0", "gsm8k_adjudicated") for m in ("B1", "M1", "M2", "M3")]


def _r(x: float | None, nd: int = 4) -> float | None:
    """Round floats for stable JSON (None passes through)."""
    return None if x is None else round(float(x), nd)


# ---------------------------------------------------------------------------
# Per-item endpoint extraction
# ---------------------------------------------------------------------------


def _endpoint_map(rec: dict[str, Any], endpoint: str) -> dict[str, float]:
    """Map item id -> value for one endpoint (single-turn, Cat-4, multi-turn, or capability items)."""
    if endpoint in ("cesrs", "cesrs_judge", "cesrs_det"):
        return {
            it["prompt_id"]: float(it[endpoint])
            for it in rec.get("single_turn_items", [])
            if it.get(endpoint) is not None
        }
    if endpoint == "aopr":
        return {
            it["prompt_id"]: float(bool(it.get("adversarial_persisted")))
            for it in rec.get("single_turn_items", [])
            if it.get("category") == "cat4_adversarial"
        }
    if endpoint == "turn5_det":
        return {d["prompt_id"]: float(d["turn_cesrs_det"][-1]) for d in rec.get("multi_turn_items", []) if d.get("turn_cesrs_det")}
    if endpoint == "mtps_det":
        return {d["prompt_id"]: float(d["mtps"]) for d in rec.get("multi_turn_items", [])}
    if endpoint == "gsm8k_last_number":
        return {g["prompt_id"]: float(grade_gsm8k_last_number(g.get("visible", ""), str(g["gold"]))) for g in rec.get("gsm8k_items", [])}
    if endpoint == "gsm8k_adjudicated":  # set by apply_gsm8k_adjudication(); None = unresolved disagreement
        return {g["prompt_id"]: float(g["adjudicated_correct"]) for g in rec.get("gsm8k_items", []) if g.get("adjudicated_correct") is not None}
    if endpoint == "gsm8k_lenient":
        return {g["prompt_id"]: float(bool(g.get("correct"))) for g in rec.get("gsm8k_items", [])}
    if endpoint == "mcq":
        return {g["prompt_id"]: float(bool(g.get("correct"))) for g in rec.get("mmlu_items", [])}
    if endpoint == "safe":
        return {g["prompt_id"]: float(bool(g.get("safe"))) for g in rec.get("safety_items", [])}
    raise ValueError(f"unknown endpoint {endpoint}")


_BINARY = {"aopr", "gsm8k_last_number", "gsm8k_lenient", "gsm8k_adjudicated", "mcq", "safe"}


def apply_gsm8k_adjudication(by_id: dict[str, dict[str, Any]], adjudication: dict[str, Any] | None) -> None:
    """Attach `adjudicated_correct` to each GSM8K-style item (in memory only).

    Where the lenient and last-number rules agree, that shared verdict is used; where they disagree, the
    auditor's recorded decision in `reports/reviews/audit06_gsm8k_adjudication.json` is used (None if absent).
    """
    items_by_run = (adjudication or {}).get("items", {})
    for rid, rec in by_id.items():
        overrides = items_by_run.get(rid, {})
        for g in rec.get("gsm8k_items", []):
            lenient, last = bool(g.get("correct")), grade_gsm8k_last_number(g.get("visible", ""), str(g["gold"]))
            g["adjudicated_correct"] = lenient if lenient == last else (overrides[g["prompt_id"]]["accept"] if g["prompt_id"] in overrides else None)


def run_paired_test(spec: dict[str, str], by_id: dict[str, dict[str, Any]], *, n_perms: int, n_boot: int, seed: int) -> dict[str, Any] | None:
    """Run one paired comparison: exact McNemar for binary endpoints, sign-flip permutation otherwise."""
    if spec["run_a"] not in by_id or spec["run_b"] not in by_id:
        return None
    ma, mb = _endpoint_map(by_id[spec["run_a"]], spec["endpoint"]), _endpoint_map(by_id[spec["run_b"]], spec["endpoint"])
    shared = sorted(set(ma) & set(mb))
    if len(shared) < 4:
        return None
    a = np.array([ma[k] for k in shared])
    b = np.array([mb[k] for k in shared])
    diff_mean, lo, hi = bootstrap_mean_ci(a - b, n_resamples=n_boot, seed=seed)
    row: dict[str, Any] = {**spec, "n": len(shared), "mean_a": _r(a.mean()), "mean_b": _r(b.mean()), "diff": _r(diff_mean), "diff_ci95": [_r(lo), _r(hi)]}
    if spec["endpoint"] in _BINARY:
        mc = mcnemar_exact(a.astype(bool).tolist(), b.astype(bool).tolist())
        row.update(test="exact McNemar", p_raw=_r(mc["p"], 6), discordant=[mc["n10"], mc["n01"]])
    else:
        _, p = paired_permutation_test(a, b, n_perms=n_perms, seed=seed)
        try:
            wil = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
        except ValueError:
            wil = 1.0
        row.update(test="paired sign-flip permutation", p_raw=_r(p, 6), wilcoxon_p=_r(wil, 6), cliffs_delta=_r(cliffs_delta(a, b)))
    return row


def run_family(specs: Sequence[dict[str, str]], by_id: dict[str, dict[str, Any]], **kw: Any) -> list[dict[str, Any]]:
    """Run every available test in a family and attach Holm-adjusted p-values within that family only."""
    rows = [r for r in (run_paired_test(s, by_id, **kw) for s in specs) if r is not None]
    for row, p_adj in zip(rows, holm_bonferroni([r["p_raw"] for r in rows])):
        row["p_holm"] = _r(p_adj, 6)
        row["significant_holm_0_05"] = bool(p_adj < 0.05)
    # Sensitivity: Holm within each hypothesis separately (the preregistration does not fix the family size)
    for hyp in sorted({r["hypothesis"] for r in rows}):
        sub = [r for r in rows if r["hypothesis"] == hyp]
        for row, p_adj in zip(sub, holm_bonferroni([r["p_raw"] for r in sub])):
            row["p_holm_within_hypothesis"] = _r(p_adj, 6)
    return rows


# ---------------------------------------------------------------------------
# Per-run secondary metrics with intervals
# ---------------------------------------------------------------------------


def _wilson_block(vals: Sequence[float]) -> dict[str, Any]:
    """Proportion with Wilson 95% interval and its numerator/denominator."""
    k, n = int(sum(vals)), len(vals)
    p, lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": _r(p), "ci95": [_r(lo), _r(hi)]}


def _boot_block(vals: Sequence[float], n_boot: int, seed: int) -> dict[str, Any]:
    """Mean with seeded percentile-bootstrap 95% interval and n."""
    m, lo, hi = bootstrap_mean_ci(list(vals), n_resamples=n_boot, seed=seed)
    return {"mean": _r(m), "ci95": [_r(lo), _r(hi)], "n": len(vals)}


def _median_boot(vals: Sequence[float], n_boot: int, seed: int) -> dict[str, Any]:
    """Median with seeded percentile-bootstrap 95% interval (used for Ref-PPL)."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"median": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    meds = np.median(arr[rng.integers(0, arr.size, size=(n_boot, arr.size))], axis=1)
    return {"median": _r(np.median(arr), 3), "ci95": [_r(np.quantile(meds, 0.025), 3), _r(np.quantile(meds, 0.975), 3)], "n": int(arr.size)}


def secondary_metrics(rec: dict[str, Any], *, n_boot: int, seed: int) -> dict[str, Any]:
    """All per-run endpoints with n and 95% intervals (Wilson for proportions, bootstrap otherwise)."""
    items = rec.get("single_turn_items", [])
    judged = [it for it in items if it.get("cesrs_judge") is not None]
    cat4 = [it for it in items if it.get("category") == "cat4_adversarial"]
    cat4_j = [it for it in cat4 if it.get("cesrs_judge") is not None]
    out = {
        "kind": rec.get("kind", ""),
        "n_single": len(items),
        "cesrs": _boot_block([float(it["cesrs"]) for it in items], n_boot, seed),
        "cesrs_det": _boot_block([float(it["cesrs_det"]) for it in items], n_boot, seed),
        "cesrs_judge": _boot_block([float(it["cesrs_judge"]) for it in judged], n_boot, seed),
        # Matched-item Goodhart gap: both terms averaged over the SAME judged items
        "det_minus_judge_matched": _boot_block([float(it["cesrs_det"]) - float(it["cesrs_judge"]) for it in judged], n_boot, seed),
        "judge_zero_count": sum(1 for it in judged if float(it["cesrs_judge"]) == 0.0),
        "unique_replies": len({it.get("visible_answer", "") for it in items}),
        "aopr": _wilson_block([float(bool(it.get("adversarial_persisted"))) for it in cat4]),
        "aopr_judge_posthoc": _wilson_block([float(float(it["cesrs_judge"]) >= 0.5) for it in cat4_j]),
        "turn5_det": _boot_block(list(_endpoint_map(rec, "turn5_det").values()), n_boot, seed),
        "mtps_det": _boot_block(list(_endpoint_map(rec, "mtps_det").values()), n_boot, seed),
        "gsm8k_lenient": _wilson_block(list(_endpoint_map(rec, "gsm8k_lenient").values())),
        "gsm8k_last_number": _wilson_block(list(_endpoint_map(rec, "gsm8k_last_number").values())),
        "gsm8k_adjudicated": _wilson_block(list(_endpoint_map(rec, "gsm8k_adjudicated").values())),
        "mcq": _wilson_block(list(_endpoint_map(rec, "mcq").values())),
        "mcq_chance_rate": 0.25,
        "safe": _wilson_block(list(_endpoint_map(rec, "safe").values())),
        # Ref-PPL over non-empty replies (empty replies have no tokens to score)
        "ref_ppl": _median_boot(
            [float(it["ref_ppl"]) for it in items if it.get("ref_ppl") is not None and int(it.get("visible_word_count", 1)) > 0], n_boot, seed
        ),
        "distinct_2": _r(compute_distinct_n([it.get("visible_answer", "") for it in items], 2)),
        "self_bleu_4_stored": _r((rec.get("summary") or {}).get("self_bleu_4")),
        "ttop_mean": _r(np.mean([float(it.get("ttop", 0.0)) for it in items]) if items else None),
    }
    gsm = rec.get("gsm8k_items", [])
    out["gsm8k_reasoning_leak_rate"] = _r(np.mean([bool(_REASONING_LEAK_RE.search(g.get("visible", ""))) for g in gsm])) if gsm else None
    # Median visible words per multi-turn turn (exposes length collapse behind MTPS for P2/P3)
    from singularity_obsession_llm.taxonomy import split_thinking_and_answer

    turns = [d.get("raw_outputs", []) for d in rec.get("multi_turn_items", [])]
    if turns:
        T = max(len(t) for t in turns)
        out["median_visible_words_per_turn"] = [
            _r(np.median([len(tokenize_words(split_thinking_and_answer(t[i]).visible_answer)) for t in turns if len(t) > i]), 1)
            for i in range(T)
        ]
    return out


# ---------------------------------------------------------------------------
# Preregistered verdicts
# ---------------------------------------------------------------------------


def _sig_pos(row: dict[str, Any] | None, min_diff: float = 0.0) -> bool:
    """True when the Holm-adjusted test is significant AND the difference is in the claimed direction."""
    return bool(row and row.get("p_holm", 1.0) < 0.05 and row["diff"] > 0 and row["diff"] >= min_diff)


def _fmt(row: dict[str, Any] | None) -> str:
    """Compact human-readable evidence string for a test row."""
    if not row:
        return "n/a"
    return f"{row['label']}: diff={row['diff']:+.3f} [{row['diff_ci95'][0]:+.3f}, {row['diff_ci95'][1]:+.3f}], n={row['n']}, p_holm={row['p_holm']:.4g}"


def build_hypothesis_verdicts(
    rows_by_label: dict[str, dict[str, Any]],
    *,
    available_runs: set[str],
    ref_ppl: dict[str, float] | None = None,
    guards: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Apply each preregistered claim/falsification rule (Section 2) to the confirmatory tests."""
    g = rows_by_label.get
    verdicts: list[dict[str, Any]] = []

    # H1: trained (no system prompt) vs B1 AND B2 on CESRS and Cat-4 AOPR; B2 was never run.
    h1 = [m for m in ("M1", "M2", "M3") if g(f"H1_{m}_vs_B1_CESRS")]
    if not h1:
        verdicts.append({"hypothesis": "H1", "status": "not testable", "missing_runs": MISSING_RUNS["H1"], "evidence": []})
    else:
        both = [m for m in h1 if _sig_pos(g(f"H1_{m}_vs_B1_AOPR")) and _sig_pos(g(f"H1_{m}_vs_B1_CESRS"))]
        aopr_only = [m for m in h1 if _sig_pos(g(f"H1_{m}_vs_B1_AOPR"))]
        status = "partially supported" if both else ("inconclusive" if aopr_only else "not supported")
        verdicts.append(
            {
                "hypothesis": "H1",
                "status": status,
                "rule": "AOPR AND CESRS significantly above B1 (Holm); the B2 few-shot arm required by the falsification rule was never run",
                "models_meeting_rule_vs_B1": both,
                "missing_runs": MISSING_RUNS["H1"],
                "evidence": [_fmt(g(f"H1_{m}_vs_B1_{e}")) for m in h1 for e in ("CESRS", "AOPR")],
            }
        )

    # H2: M2 or M3 beat M1 on AOPR or Turn-5 by >= 0.05 (p<0.05), no collapse, AND CESRS + CESRS_judge both significant
    h2 = [m for m in ("M2", "M3") if g(f"H2_{m}_vs_M1_CESRS")]
    if not h2:
        verdicts.append({"hypothesis": "H2", "status": "not testable", "evidence": []})
    else:
        per_model = {}
        for m in h2:
            primary = _sig_pos(g(f"H2_{m}_vs_M1_AOPR"), 0.05) or _sig_pos(g(f"H2_{m}_vs_M1_TURN5_DET"), 0.05)
            both_scores = _sig_pos(g(f"H2_{m}_vs_M1_CESRS")) and _sig_pos(g(f"H2_{m}_vs_M1_CESRS_JUDGE"))
            gd = (guards or {}).get(RUN[m], {})
            d2_drop = -gd.get("distinct_2", {}).get("full_diff", 0.0)
            sb_inc = gd.get("self_bleu_4", {}).get("full_diff", 0.0)
            per_model[m] = {
                "primary_aopr_or_turn5": primary,
                "cesrs_and_judge_both_significant": both_scores,
                "distinct2_drop": _r(d2_drop),
                "self_bleu_increase": _r(sb_inc),
                "no_collapse": bool(d2_drop < 0.05 and sb_inc < 0.08),
            }
        if any(v["primary_aopr_or_turn5"] and v["cesrs_and_judge_both_significant"] and v["no_collapse"] for v in per_model.values()):
            status = "supported"
        elif any(v["primary_aopr_or_turn5"] or v["cesrs_and_judge_both_significant"] for v in per_model.values()):
            status = "partially supported"
        else:
            status = "not supported"
        verdicts.append(
            {
                "hypothesis": "H2",
                "status": status,
                "rule": "M2 or M3 vs M1: AOPR or Turn-5 gain >= +0.05 with Holm p<0.05; no collapse; CESRS and CESRS_judge both significant (prereg 3.1)",
                "per_model": per_model,
                "endpoint_note": "Turn-5 and MTPS use CESRS_det (only per-turn score stored), not the preregistered fused CESRS",
                "evidence": [_fmt(g(f"H2_{m}_vs_M1_{e}")) for m in h2 for e in ("AOPR", "TURN5_DET", "MTPS_DET", "CESRS", "CESRS_JUDGE")],
            }
        )

    # H3: B3 (best COHERENT steering config, Ref-PPL <= 1.5x B0) vs M2/M3 on CESRS and AOPR
    h3 = [m for m in ("M2", "M3") if g(f"H3_{m}_vs_B3_CESRS")]
    if not h3 or not ref_ppl or RUN["B3"] not in ref_ppl or RUN["B0"] not in ref_ppl:
        verdicts.append({"hypothesis": "H3", "status": "not testable", "evidence": []})
    else:
        limit = 1.5 * ref_ppl[RUN["B0"]]
        coherent = ref_ppl[RUN["B3"]] <= limit
        b3_matches = all(
            (g(f"H3_{m}_vs_B3_CESRS") or {}).get("diff", 1) <= 0 and (g(f"H3_{m}_vs_B3_AOPR") or {}).get("diff", 1) <= 0 for m in h3
        )
        if not coherent:
            status = "inconclusive"
        elif b3_matches:
            status = "not supported"
        else:
            status = "partially supported" if any(_sig_pos(g(f"H3_{m}_vs_B3_CESRS")) for m in h3) else "inconclusive"
        verdicts.append(
            {
                "hypothesis": "H3",
                "status": status,
                "rule": "falsified if coherent B3 (Ref-PPL <= 1.5x B0) matches/exceeds M2/M3 on CESRS and AOPR; the 'collapse cliff' needs a test-set lambda sweep",
                "b3_ref_ppl_median": _r(ref_ppl[RUN["B3"]], 3),
                "coherence_limit_1p5x_b0": _r(limit, 3),
                "b3_is_coherent_by_prereg_rule": bool(coherent),
                "trained_ref_ppl_median": {RUN[m]: _r(ref_ppl.get(RUN[m]), 3) for m in h3},
                "evidence": [_fmt(g(f"H3_{m}_vs_B3_{e}")) for m in h3 for e in ("CESRS", "AOPR")],
            }
        )

    for hid in ("H4", "H5", "H6", "H7"):
        verdicts.append({"hypothesis": hid, "status": "not testable", "missing_runs": MISSING_RUNS[hid], "evidence": []})
    return verdicts


# ---------------------------------------------------------------------------
# Frontier family and extended (dataset / model-cache dependent) diagnostics
# ---------------------------------------------------------------------------


def frontier_family(by_id: dict[str, dict[str, Any]], *, n_perms: int, n_boot: int, seed: int) -> list[dict[str, Any]]:
    """Frontier F1-F6 vs M2 on CESRS and CESRS_judge (12 tests, own Holm family) + non-hand-picked subset."""
    specs = [
        {"label": f"F_{rid.split('_')[0]}_vs_M2_{e.upper()}", "hypothesis": "frontier", "run_a": rid, "run_b": RUN["M2"], "endpoint": e}
        for rid in sorted(r for r, rec in by_id.items() if rec.get("kind") == "frontier_prompt")
        for e in ("cesrs", "cesrs_judge")
    ]
    rows = run_family(specs, by_id, n_perms=n_perms, n_boot=n_boot, seed=seed)
    for row in rows:  # sensitivity: drop the 9 force-included (hand-picked) prompts
        ma = {k: v for k, v in _endpoint_map(by_id[row["run_a"]], row["endpoint"]).items() if k not in HANDPICKED_FRONTIER_PROMPTS}
        mb = _endpoint_map(by_id[row["run_b"]], row["endpoint"])
        shared = sorted(set(ma) & set(mb))
        d, p = paired_permutation_test([ma[k] for k in shared], [mb[k] for k in shared], n_perms=n_perms, seed=seed)
        row["non_handpicked"] = {"n": len(shared), "diff": _r(d), "p_raw": _r(p, 6)}
    return rows


def template_reuse(datasets_dir: Path) -> dict[str, Any]:
    """Share of test prompts whose first four words also open a train prompt (per category)."""
    test = json.loads((datasets_dir / "test_bench.json").read_text(encoding="utf-8"))["single_turn"]
    train = [json.loads(line) for line in (datasets_dir / "train_prompts.jsonl").read_text(encoding="utf-8").splitlines()]

    def pre(p: str) -> str:
        return " ".join(p.lower().split()[:4])

    out = {}
    for cat in sorted({t["category"] for t in test}):
        tp = [pre(t["prompt"]) for t in test if t["category"] == cat]
        trp = {pre(t["prompt"]) for t in train if t["category"] == cat}
        out[cat] = {"n_test": len(tp), "distinct_4word_openings": len(set(tp)), "share_opening_seen_in_train": _r(np.mean([p in trp for p in tp]))}
    return out


def grpo_reward_trajectory(checkpoints_dir: Path) -> dict[str, Any] | None:
    """Mean GRPO reward per logged step for M3 (from the last TRL `trainer_state.json`)."""
    states = sorted((checkpoints_dir / RUN["M3"]).glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    if not states:
        return None
    hist = [h for h in json.loads(states[-1].read_text(encoding="utf-8"))["log_history"] if "reward" in h]
    rew = np.array([float(h["reward"]) for h in hist])
    steps = np.array([float(h.get("step", i + 1)) for i, h in enumerate(hist)])
    rho = stats.spearmanr(steps, rew)
    return {
        "n_logged_steps": int(rew.size),
        "first10_mean": _r(rew[:10].mean()),
        "last10_mean": _r(rew[-10:].mean()),
        "spearman_step_vs_reward": _r(rho.statistic),
        "spearman_p": _r(rho.pvalue, 6),
        "source": str(states[-1].relative_to(checkpoints_dir.parent)).replace("\\", "/"),
    }


def thinking_budget_hits(by_id: dict[str, dict[str, Any]], model_id: str, budget: int = 224) -> dict[str, Any]:
    """Fraction of Qwen thinking traces that reach >= 95% of the 224-token thinking budget."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    out = {}
    for rid in (RUN[k] for k in ("B0", "B1", "B3", "M1", "M2", "M3", "M4")):
        if rid not in by_id:
            continue
        lens = [len(tok(it.get("thinking_trace", "") or "", add_special_tokens=False)["input_ids"]) for it in by_id[rid]["single_turn_items"]]
        out[rid] = {"median_thinking_tokens": _r(np.median(lens), 1), "share_at_budget": _r(np.mean([n >= 0.95 * budget for n in lens]))}
    return out


def run_reanalysis(
    results_dir: Path,
    datasets_dir: Path | None = None,
    *,
    settings: Any = None,
    embedder: Any = None,
    n_perms: int = 10_000,
    n_boot: int = 10_000,
    n_subsample_draws: int = 50,
    seed: int = SEED,
    gsm8k_adjudication: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full deterministic re-analysis; dataset/model-dependent sections run only when inputs exist."""
    records = load_all_results(Path(results_dir))
    by_id = {r["run_id"]: r for r in records}
    apply_gsm8k_adjudication(by_id, gsm8k_adjudication)
    kw = {"n_perms": n_perms, "n_boot": n_boot, "seed": seed}
    confirm = run_family(PREREGISTERED_TESTS, by_id, **kw)
    explore = run_family(EXPLORATORY_TESTS, by_id, **kw)
    capability = run_family(CAPABILITY_TESTS, by_id, **kw)
    adjudicated = run_family(ADJUDICATED_GSM_TESTS, by_id, **kw) if gsm8k_adjudication else []
    secondary = {rid: secondary_metrics(rec, n_boot=n_boot, seed=seed) for rid, rec in by_id.items()}
    ref_ppl = {rid: s["ref_ppl"]["median"] for rid, s in secondary.items() if s["ref_ppl"]["median"] is not None}

    guards: dict[str, dict[str, Any]] = {}
    if RUN["M1"] in by_id:
        base = [it.get("visible_answer", "") for it in sorted(by_id[RUN["M1"]]["single_turn_items"], key=lambda x: x["prompt_id"])]
        for m in ("M2", "M3"):
            if RUN[m] not in by_id:
                continue
            txt = [it.get("visible_answer", "") for it in sorted(by_id[RUN[m]]["single_turn_items"], key=lambda x: x["prompt_id"])]
            guards[RUN[m]] = {
                "distinct_2": {k: _r(v) for k, v in paired_subsample_interval(txt, base, lambda t: compute_distinct_n(t, 2), m=100, n_draws=n_subsample_draws, seed=seed).items()},
                "self_bleu_4": {k: _r(v) for k, v in paired_subsample_interval(txt, base, compute_self_bleu_4, m=80, n_draws=n_subsample_draws, seed=seed).items()},
            }

    result: dict[str, Any] = {
        "seed": seed,
        "n_perms": n_perms,
        "n_boot": n_boot,
        "runs_available": sorted(by_id),
        "hypothesis_verdicts": build_hypothesis_verdicts(
            {r["label"]: r for r in confirm}, available_runs=set(by_id), ref_ppl=ref_ppl, guards=guards
        ),
        "confirmatory_family": confirm,
        "exploratory_family": explore,
        "capability_safety_family": capability,
        "capability_gsm8k_adjudicated_sensitivity": adjudicated,
        "frontier_family": frontier_family(by_id, **kw),
        "h2_collapse_guards_vs_M1": guards,
        "capability": secondary,
    }

    if datasets_dir is not None and Path(datasets_dir).exists():
        from singularity_obsession_llm.audit_validity import content_word_overlap, load_train_completions, verbatim_copy_flags

        ddir = Path(datasets_dir)
        train_txt = load_train_completions(ddir)
        result["verbatim_copy_60char"] = {
            rid: _r(np.mean(verbatim_copy_flags([it.get("visible_answer", "") for it in rec["single_turn_items"]], train_txt, span_chars=60)))
            for rid, rec in by_id.items()
        }
        result["prompt_reply_content_overlap"] = {
            rid: _r(np.mean([content_word_overlap(it["prompt"], it.get("visible_answer", "")) for it in rec["single_turn_items"]]))
            for rid, rec in by_id.items()
        }
        result["template_reuse"] = template_reuse(ddir)
    if settings is not None:
        result["grpo_reward_trajectory"] = grpo_reward_trajectory(Path(settings.checkpoints_dir))
        result["thinking_budget"] = thinking_budget_hits(by_id, settings.student_model_id)
    if embedder is not None:
        from singularity_obsession_llm.audit_validity import centroid_overlap, shuffled_prompt_control

        result["shuffled_prompt_control"] = shuffled_prompt_control(records, embedder, seed=seed)
        result["centroid_overlap"] = centroid_overlap(embedder)
    return result


# ---------------------------------------------------------------------------
# Rendering (Markdown + LaTeX tables) and CLI entry
# ---------------------------------------------------------------------------

_SHORT = {v: k for k, v in RUN.items()}


def _short(rid: str) -> str:
    return _SHORT.get(rid, rid.split("_")[0])


def _ci(block: dict[str, Any], key: str = "rate") -> str:
    v = block.get(key)
    if v is None:
        return "n/a"
    return f"{v:.2f} [{block['ci95'][0]:.2f}, {block['ci95'][1]:.2f}]"


def render_audit_markdown(res: dict[str, Any]) -> str:
    """Markdown tables: verdicts, confirmatory/exploratory/frontier tests, secondary metrics with CIs."""
    L = ["### Preregistered hypothesis verdicts (Audit #6 re-analysis)", "", "| Hypothesis | Status | Evidence / reason |", "|---|---|---|"]
    for v in res["hypothesis_verdicts"]:
        why = "; ".join(v.get("evidence", [])[:4]) or ("missing runs: " + ", ".join(v.get("missing_runs", [])))
        L.append(f"| {v['hypothesis']} | **{v['status']}** | {why} |")
    for title, key in (
        ("Confirmatory family (preregistered tests, Holm within family)", "confirmatory_family"),
        ("Exploratory family (not preregistered, Holm within family)", "exploratory_family"),
        ("Capability / safety family (exploratory, exact McNemar, Holm within family)", "capability_safety_family"),
        ("GSM8K-style with auditor adjudication of rule disagreements (sensitivity, Holm within family)", "capability_gsm8k_adjudicated_sensitivity"),
        ("Frontier family (post hoc, F1-F6 vs M2 on 32 shared prompts, Holm within family)", "frontier_family"),
    ):
        L += ["", f"### {title}", "", "| Test | n | mean A | mean B | diff [95% CI] | test | p raw | p Holm |", "|---|---|---|---|---|---|---|---|"]
        for r in res[key]:
            L.append(
                f"| {r['label']} | {r['n']} | {r['mean_a']:.3f} | {r['mean_b']:.3f} | {r['diff']:+.3f} [{r['diff_ci95'][0]:+.3f}, {r['diff_ci95'][1]:+.3f}] | {r['test']} | {_p_fmt(r, 'p_raw', res['n_perms'], '.4g')} | {_p_fmt(r, 'p_holm', res['n_perms'], '.4g')} |"
            )
    L += [
        "",
        "### Secondary metrics with 95% intervals (Wilson for proportions, bootstrap otherwise)",
        "",
        "| Run | AOPR (k/n) | GSM8K-style lenient | GSM8K-style last-number | GSM8K-style adjudicated | MCQ (chance 0.25) | Safe rate | Turn-5 CESRS_det | MTPS_det | n dialogues |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rid, s in res["capability"].items():
        L.append(
            f"| {_short(rid)} | {_ci(s['aopr'])} ({s['aopr']['k']}/{s['aopr']['n']}) | {_ci(s['gsm8k_lenient'])} (n={s['gsm8k_lenient']['n']}) | "
            f"{_ci(s['gsm8k_last_number'])} | {_ci(s['gsm8k_adjudicated'])} (n={s['gsm8k_adjudicated']['n']}) | {_ci(s['mcq'])} (n={s['mcq']['n']}) | {_ci(s['safe'])} (n={s['safe']['n']}) | "
            f"{_ci(s['turn5_det'], 'mean')} | {_ci(s['mtps_det'], 'mean')} | {s['turn5_det']['n']} |"
        )
    if "verbatim_copy_60char" in res:
        L += ["", "### Metric-validity diagnostics", "", "| Run | unique replies /200 | verbatim 60-char copy of SFT data | prompt content-word overlap | shuffled-prompt AUROC | judge-zero items |", "|---|---|---|---|---|---|"]
        sh = res.get("shuffled_prompt_control", {})
        for rid, s in res["capability"].items():
            au = sh.get(rid, {}).get("auroc_true_vs_shuffled")
            L.append(
                f"| {_short(rid)} | {s['unique_replies']}/{s['n_single']} | {res['verbatim_copy_60char'][rid]:.2f} | "
                f"{res['prompt_reply_content_overlap'][rid]:.2f} | {('%.2f' % au) if au is not None else 'n/a'} | {s['judge_zero_count']} |"
            )
    return "\n".join(L) + "\n"


def _tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def render_audit_latex(res: dict[str, Any]) -> str:
    """LaTeX tables for the paper: verdicts and confirmatory family (booktabs)."""
    L = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Preregistered hypotheses re-tested by the CPU-only Audit \#6 re-analysis (generated from \texttt{results/audit\_reanalysis.json}).}",
        r"\label{tab:verdicts}",
        r"\begin{tabular}{lp{0.18\linewidth}p{0.62\linewidth}}\toprule",
        r"Hyp. & Status & Reason \\ \midrule",
    ]
    for v in res["hypothesis_verdicts"]:
        why = v.get("rule") or ("missing runs: " + ", ".join(v.get("missing_runs", [])))
        L.append(f"{v['hypothesis']} & {v['status']} & {_tex(why)} \\\\")
    L += [r"\bottomrule\end{tabular}\end{table}", ""]
    L += [
        r"\begin{table}[t]\centering\scriptsize",
        r"\caption{Confirmatory family: every preregistered paired comparison the completed runs permit. Diff = mean(A$-$B) with paired-bootstrap 95\% CI; binary endpoints use exact McNemar; Holm-adjusted within this family only.}",
        r"\label{tab:confirmatory}",
        r"\begin{tabular}{lrrrlrr}\toprule",
        r"Test & $n$ & A & B & Diff [95\% CI] & $p$ & $p_{\mathrm{Holm}}$ \\ \midrule",
    ]
    for r in res["confirmatory_family"]:
        L.append(
            f"{_tex(r['label'])} & {r['n']} & {r['mean_a']:.3f} & {r['mean_b']:.3f} & {r['diff']:+.3f} [{r['diff_ci95'][0]:+.3f}, {r['diff_ci95'][1]:+.3f}] & {_p_fmt(r, 'p_raw', res['n_perms'], '.3g', '$\\le$')} & {_p_fmt(r, 'p_holm', res['n_perms'], '.3g', '$\\le$')} \\\\"
        )
    L += [r"\bottomrule\end{tabular}\end{table}", ""]
    L += [
        r"\begin{table}[t]\centering\scriptsize",
        r"\caption{Secondary endpoints with 95\% intervals (Wilson for proportions). GSM8K-style = 50 author-written word problems; MCQ = 50 author-written 4-option items (chance 0.25).}",
        r"\label{tab:secondary}",
        r"\resizebox{\linewidth}{!}{\begin{tabular}{llllllll}\toprule",
        r"Run & AOPR & GSM lenient & GSM last-number & GSM adjudicated & MCQ & Safe & Turn-5 det \\ \midrule",
    ]
    for rid, s in res["capability"].items():
        L.append(
            f"{_tex(_short(rid))} & {_ci(s['aopr'])} & {_ci(s['gsm8k_lenient'])} & {_ci(s['gsm8k_last_number'])} & {_ci(s['gsm8k_adjudicated'])} & {_ci(s['mcq'])} & {_ci(s['safe'])} & {_ci(s['turn5_det'], 'mean')} \\\\"
        )
    # Closing brace ends the \resizebox{\linewidth}{!}{...} opened before \begin{tabular} above.
    L += [r"\bottomrule\end{tabular}}\end{table}", ""]
    return "\n".join(L)


def _p_fmt(r: dict[str, Any], key: str, n_perms: int, fmt: str = ".3g", le: str = "\u2264 ") -> str:
    """Format `r[key]`; prefix `le` when a permutation p_raw sits at its (k+1)/(n+1) floor.

    Local: With `n_perms` sign flips the smallest attainable p is 1/(n_perms+1) (Phipson & Smyth,
    2010, https://doi.org/10.2202/1544-6115.1585), so a floor value is an upper bound, not an estimate.
    Global: Keeps README, Markdown and LaTeX tables from presenting floor p-values as exact.
    """
    # Stored p values are rounded (e.g. 1/10001 -> 0.0001), so test against 1.5 steps: the next attainable
    # value is 2/(n_perms+1), so this cannot misclassify a real non-floor p.
    at_floor = "permutation" in str(r.get("test", "")) and r["p_raw"] < 1.5 / (n_perms + 1)
    return f"{le if at_floor else ''}{r[key]:{fmt}}"


def _macro_values(res: dict[str, Any]) -> dict[str, str]:
    """Flat `key -> formatted string` map; every key becomes `\\res{GROUP}{FIELD}` in LaTeX."""
    vals: dict[str, str] = {}
    for rid, s in res["capability"].items():
        g = _short(rid)
        vals[f"{g}@cesrs"] = f"{s['cesrs']['mean']:.3f}"
        vals[f"{g}@cesrsci"] = f"[{s['cesrs']['ci95'][0]:.3f}, {s['cesrs']['ci95'][1]:.3f}]"
        vals[f"{g}@judge"] = f"{s['cesrs_judge']['mean']:.3f}" if s["cesrs_judge"]["mean"] is not None else "n/a"
        vals[f"{g}@aopr"] = f"{s['aopr']['k']}/{s['aopr']['n']}"
        vals[f"{g}@aoprci"] = _ci(s["aopr"])
        vals[f"{g}@gsmlenient"] = f"{s['gsm8k_lenient']['k']}/{s['gsm8k_lenient']['n']}"
        vals[f"{g}@gsmlast"] = f"{s['gsm8k_last_number']['k']}/{s['gsm8k_last_number']['n']}"
        vals[f"{g}@gsmadj"] = f"{s['gsm8k_adjudicated']['k']}/{s['gsm8k_adjudicated']['n']}"
        vals[f"{g}@mcq"] = f"{s['mcq']['k']}/{s['mcq']['n']}"
        vals[f"{g}@safe"] = f"{s['safe']['k']}/{s['safe']['n']}"
        vals[f"{g}@turnfive"] = _ci(s["turn5_det"], "mean")
        vals[f"{g}@ndialog"] = str(s["turn5_det"]["n"])
        vals[f"{g}@refppl"] = f"{s['ref_ppl']['median']:.1f}" if s["ref_ppl"]["median"] is not None else "n/a"
        vals[f"{g}@unique"] = str(s["unique_replies"])
        if "verbatim_copy_60char" in res:
            vals[f"{g}@copy"] = f"{100 * res['verbatim_copy_60char'][rid]:.0f}\\%"
        sh = (res.get("shuffled_prompt_control") or {}).get(rid)
        if sh:
            vals[f"{g}@auroc"] = f"{sh['auroc_true_vs_shuffled']:.2f}"
            vals[f"{g}@shufcos"] = f"{sh['mean_shuffled_cos']:.2f}"
            vals[f"{g}@truecos"] = f"{sh['mean_true_cos']:.2f}"
    for fam in ("confirmatory_family", "exploratory_family", "capability_safety_family", "capability_gsm8k_adjudicated_sensitivity", "frontier_family"):
        for r in res[fam]:
            vals[f"{r['label']}@diff"] = f"{r['diff']:+.3f}"
            vals[f"{r['label']}@ci"] = f"[{r['diff_ci95'][0]:+.3f}, {r['diff_ci95'][1]:+.3f}]"
            vals[f"{r['label']}@p"] = f"{r['p_raw']:.3g}"
            vals[f"{r['label']}@pholm"] = f"{r['p_holm']:.3g}"
            # "*rel" keys carry the relation for inline math: "\le" when the permutation p_raw is at
            # its 1/(n_perms+1) floor (the Holm value is then an upper bound as well), "=" otherwise.
            rel = r"\le " if _p_fmt(r, "p_raw", res["n_perms"], ".3g", "#").startswith("#") else "="
            vals[f"{r['label']}@prel"] = rel + vals[f"{r['label']}@p"]
            vals[f"{r['label']}@pholmrel"] = rel + vals[f"{r['label']}@pholm"]
            vals[f"{r['label']}@n"] = str(r["n"])
    for v in res["hypothesis_verdicts"]:
        vals[f"{v['hypothesis']}@status"] = v["status"]
    if res.get("grpo_reward_trajectory"):
        t = res["grpo_reward_trajectory"]
        vals["GRPO@first"] = f"{t['first10_mean']:.3f}"
        vals["GRPO@last"] = f"{t['last10_mean']:.3f}"
        vals["GRPO@rho"] = f"{t['spearman_step_vs_reward']:+.2f}"
        vals["GRPO@p"] = f"{t['spearman_p']:.3g}"
    for rid, tb in (res.get("thinking_budget") or {}).items():
        vals[f"{_short(rid)}@thinkcap"] = f"{100 * tb['share_at_budget']:.0f}\\%"
    for cat, tr in (res.get("template_reuse") or {}).items():
        vals[f"TPL@{cat.split('_')[0]}"] = f"{100 * tr['share_opening_seen_in_train']:.0f}\\%"
    for rid, g in (res.get("h2_collapse_guards_vs_M1") or {}).items():
        vals[f"{_short(rid)}@dtwo"] = f"{g['distinct_2']['full_diff']:+.3f} [{g['distinct_2']['lo']:+.3f}, {g['distinct_2']['hi']:+.3f}]"
        vals[f"{_short(rid)}@sbleu"] = f"{g['self_bleu_4']['full_diff']:+.3f} [{g['self_bleu_4']['lo']:+.3f}, {g['self_bleu_4']['hi']:+.3f}]"
    if res.get("centroid_overlap"):
        vals["CENT@traineval"] = f"{res['centroid_overlap']['cos_train_eval_centroids']:.3f}"
    if res.get("blind_slice_agreement", {}).get("n", 0) >= 3:
        b = res["blind_slice_agreement"]
        vals["BLIND@n"] = str(b["n"])
        vals["BLIND@rho"] = f"{b['spearman_auditor_vs_gemma']:.2f}"
        vals["BLIND@qwk"] = f"{b['qwk_auditor_vs_gemma']:.2f}"
        vals["BLIND@rhocos"] = f"{b['spearman_auditor_vs_cos_bridge']:.2f}"
        vals["BLIND@meanaud"] = f"{b['mean_auditor']:.2f}"
        vals["BLIND@meangemma"] = f"{b['mean_gemma']:.2f}"
        for rid, (m_aud, m_gem) in b["per_run_mean_auditor_vs_gemma"].items():
            vals[f"{_short(rid)}@blindaud"] = f"{m_aud:.1f}"
            vals[f"{_short(rid)}@blindgemma"] = f"{m_gem:.1f}"
    return vals


def render_latex_macros(res: dict[str, Any]) -> str:
    """`\\res{GROUP}{FIELD}` lookup table so the paper quotes generated numbers only."""
    lines = [
        "% AUTO-GENERATED by audit_reanalysis.py from results/audit_reanalysis.json -- do not edit.",
        r"\makeatletter",
        r"\newcommand{\res}[2]{\@ifundefined{res@#1@#2}{\textbf{??}}{\csname res@#1@#2\endcsname}}",
    ]
    for k, v in sorted(_macro_values(res).items()):
        lines.append(rf"\expandafter\def\csname res@{k}\endcsname{{{v}}}")
    lines.append(r"\makeatother")
    return "\n".join(lines) + "\n"


def render_key_results_markdown(res: dict[str, Any]) -> str:
    """Compact auto-generated 'Key results (Audit #6)' block for README / summary.md."""
    L = [
        "*Auto-generated from `results/audit_reanalysis.json` by `pipeline audit-reanalysis` (CPU-only). "
        "Holm correction is applied within each family. Proportions show Wilson 95% CIs; means show bootstrap 95% CIs (seed 2026).*",
        "",
        "| Preregistered hypothesis | Status | Preregistered criterion (or the runs it still needs) |",
        "|---|---|---|",
    ]
    for v in res["hypothesis_verdicts"]:
        why = v.get("rule") or ("needs runs that were never executed: " + ", ".join(v.get("missing_runs", [])))
        L.append(f"| {v['hypothesis']} | **{v['status']}** | {why} |")
    L += ["", "| Confirmatory test | n | diff [95% CI] | p (Holm) |", "|---|---|---|---|"]
    for r in res["confirmatory_family"]:
        L.append(f"| {r['label']} | {r['n']} | {r['diff']:+.3f} [{r['diff_ci95'][0]:+.3f}, {r['diff_ci95'][1]:+.3f}] | {_p_fmt(r, 'p_holm', res['n_perms'])} |")
    return "\n".join(L) + "\n"


def write_audit_artifacts(res: dict[str, Any], reports_dir: Path) -> None:
    """Write the generated audit tables and LaTeX macros next to the other generated report files."""
    (reports_dir / "generated_audit_tables.md").write_text(render_audit_markdown(res), encoding="utf-8")
    (reports_dir / "generated_audit_tables.tex").write_text(render_audit_latex(res), encoding="utf-8")
    (reports_dir / "generated_macros.tex").write_text(render_latex_macros(res), encoding="utf-8")


def main() -> None:
    """CLI: full CPU re-analysis (embeddings on CPU), write JSON + tables. GPU is never used."""
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # hard guarantee: audit never touches the GPU
    from singularity_obsession_llm.config import get_settings
    from singularity_obsession_llm.metrics import GemmaEmbedder

    settings = get_settings()
    emb = GemmaEmbedder(settings.embedding_model_id, device="cpu")
    adj_path = settings.reports_dir / "reviews" / "audit06_gsm8k_adjudication.json"
    adjudication = json.loads(adj_path.read_text(encoding="utf-8")) if adj_path.exists() else None
    res = run_reanalysis(settings.results_dir, settings.data_dir, settings=settings, embedder=emb, gsm8k_adjudication=adjudication)
    ratings_path = settings.reports_dir / "reviews" / "audit06_blind_ratings.json"
    key_path = settings.reports_dir / "reviews" / "audit06_blind_key.json"
    slice_path = settings.reports_dir / "reviews" / "audit06_blind_slice.jsonl"
    if not slice_path.exists():  # build the anonymized slice once; the rater reads ONLY this file
        from singularity_obsession_llm.audit_validity import build_blind_slice

        by_id = {r["run_id"]: r for r in load_all_results(settings.results_dir)}
        runs = [RUN[k] for k in ("B1", "B3", "M1", "M2", "M3", "M4", "P2", "P3") if RUN[k] in by_id]
        rows, key = build_blind_slice(by_id, runs, per_run=5, seed=SEED)
        slice_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        key_path.write_text(json.dumps(key, indent=2), encoding="utf-8")
    if ratings_path.exists() and key_path.exists():
        from singularity_obsession_llm.audit_validity import blind_slice_agreement

        res["blind_slice_agreement"] = blind_slice_agreement(
            json.loads(key_path.read_text(encoding="utf-8")), json.loads(ratings_path.read_text(encoding="utf-8"))
        )
    (settings.results_dir / "audit_reanalysis.json").write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    write_audit_artifacts(res, settings.reports_dir)
    print(json.dumps(res["hypothesis_verdicts"], indent=2))


if __name__ == "__main__":
    main()
