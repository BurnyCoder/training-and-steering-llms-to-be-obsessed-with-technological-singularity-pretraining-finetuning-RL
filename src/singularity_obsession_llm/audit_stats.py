"""Small, standard statistical and grading helpers used by the Audit #6 re-analysis.

Local: Wilson score intervals and exact McNemar tests (both via `scipy.stats.binomtest`),
lm-evaluation-harness-style "flexible-extract" last-number GSM8K grading, quadratic-weighted
Cohen's kappa (scikit-learn), paired subsampling intervals for corpus-level diversity metrics,
and an exact algebraic back-out of the stored Gemma judge ratings from the fused CESRS factors.
Global: Imported by `audit_reanalysis.py` (hypothesis verdicts, secondary-metric CIs) and
`audit_validity.py` (judge agreement); every helper is pure and CPU-only.

References:
- Wilson (1927) https://doi.org/10.1080/01621459.1927.10502953 ; Brown, Cai & DasGupta (2001)
  "Interval Estimation for a Binomial Proportion" https://doi.org/10.1214/ss/1009213286
- scipy.stats.binomtest / BinomTestResult.proportion_ci(method="wilson"):
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
- McNemar (1947) exact (binomial) form; Fagerland, Lydersen & Laake (2013)
  https://doi.org/10.1186/1471-2288-13-91
- EleutherAI lm-evaluation-harness GSM8K "flexible-extract" filter (regex, group_select=-1):
  https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gsm8k/gsm8k.yaml
- Cohen (1968) weighted kappa; sklearn.metrics.cohen_kappa_score(weights="quadratic"):
  https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html
- Politis & Romano (1994) subsampling https://doi.org/10.1214/aos/1176325770
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence

import numpy as np
from scipy import stats

# lm-evaluation-harness gsm8k.yaml flexible-extract pattern; the harness keeps the LAST match
_FLEXIBLE_EXTRACT_RE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float, float]:
    """Return `(p_hat, lo, hi)`: the Wilson score interval for `k` successes out of `n` trials.

    Local: Delegates to SciPy's exact implementation so no formula is hand-coded; `n == 0`
    returns zeros so callers can still serialize a row for empty categories.
    Global: Used for AOPR, GSM8K-style / MCQ accuracy, and Betley-style safe rates, which the
    original pipeline reported without any interval.
    """
    if n <= 0:
        return 0.0, 0.0, 0.0
    ci = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=confidence, method="wilson")
    return k / n, float(ci.low), float(ci.high)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test for paired binary outcomes (same items, two systems).

    Local: Counts discordant pairs `n10` (a right, b wrong) and `n01`; under H0 each discordant
    pair is a fair coin, so the exact p-value is a two-sided Binomial(n10+n01, 0.5) test.
    Global: Replaces the original bootstrap-only AOPR reporting for preregistered H1-H3 AOPR
    comparisons, which are paired over the same 50 Cat-4 prompts.
    """
    if len(a) != len(b):
        raise ValueError("paired sequences must have equal length")
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    n_disc = n10 + n01
    p = 1.0 if n_disc == 0 else float(stats.binomtest(n10, n_disc, 0.5).pvalue)
    return {"n": len(a), "n10": n10, "n01": n01, "diff": (n10 - n01) / max(len(a), 1), "p": p}


def _normalize_number_string(text: str) -> str:
    """Apply the harness `regexes_to_ignore` (`,`, `$`, trailing `.`) to an extracted number."""
    return re.sub(r"\.$", "", text.replace(",", "").replace("$", "")).strip()


def extract_last_number(text: str) -> str | None:
    """Return the last number in `text` using the harness flexible-extract regex, or None."""
    matches = _FLEXIBLE_EXTRACT_RE.findall(text or "")
    if not matches:
        return None
    last = next(g for g in matches[-1] if g)  # findall returns (group1, group2); one is empty
    return _normalize_number_string(last)


def grade_gsm8k_last_number(visible_text: str, gold: str) -> bool:
    """Standard strict grading: the LAST number in the reply must equal the gold answer.

    Local: Mirrors the harness flexible-extract filter; numeric equality (|diff| < 1e-6) is used
    after normalization so "405.0" and "405" agree (a small relaxation of pure string match).
    Global: Sensitivity analysis for the original "gold number appears anywhere" grader
    (`eval_suite.grade_gsm8k_answer`), which credits replies whose final answer is different.
    """
    cand = extract_last_number(visible_text)
    if cand is None:
        return False
    try:
        return abs(float(cand) - float(gold)) < 1e-6
    except ValueError:
        return cand == _normalize_number_string(gold)


def quadratic_weighted_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Quadratic-weighted Cohen's kappa between two integer rating vectors (0..5 judge scale)."""
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(list(a), list(b), weights="quadratic", labels=list(range(6))))


def paired_subsample_interval(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    metric: Callable[[Sequence[str]], float],
    *,
    m: int,
    n_draws: int,
    seed: int,
) -> dict[str, float]:
    """Paired m-out-of-n subsampling (without replacement) interval for a corpus-level metric gap.

    Local: Draws the SAME prompt subset for both systems each time and records metric(a) - metric(b).
    Resampling WITH replacement would duplicate replies and bias Distinct-n down / Self-BLEU up,
    so subsampling without replacement is used instead (Politis & Romano, 1994).
    Global: Gives descriptive uncertainty for the preregistered H2 collapse guards
    (Distinct-2 drop, Self-BLEU-4 increase), which were originally reported as bare numbers.
    """
    n = min(len(texts_a), len(texts_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_draws):
        idx = rng.choice(n, size=min(m, n), replace=False)
        diffs.append(metric([texts_a[i] for i in idx]) - metric([texts_b[i] for i in idx]))
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "full_diff": float(metric(list(texts_a[:n])) - metric(list(texts_b[:n]))),
        "subsample_mean": float(arr.mean()),
        "lo": float(np.quantile(arr, 0.025)),
        "hi": float(np.quantile(arr, 0.975)),
        "m": int(min(m, n)),
        "n_draws": int(n_draws),
    }


def backout_judge_components(
    item: dict[str, Any], *, gamma: float = 12.0, tau0: float = 0.25, tau1: float = 0.65
) -> dict[str, float] | None:
    """Recover the Gemma judge ratings (0..5) from stored fused factors by inverting CESRS fusion.

    Local: `metrics.MetricScorer.score_batch` stores s_redir = 0.5*det_redir + 0.5*J_redir/5,
    s_ext = 0.5*J_ext/5 + 0.5*min(1, axes/3) and s_bridge_coh = (0.5*J_bridge/5 + 0.5*bridge_norm)
    * (1 - P_rep); solving each linear equation recovers J. J_bridge is unrecoverable when
    P_rep = 1 (factor multiplied by zero), so it is returned as None in that case.
    Global: The raw judge ratings were never written to `results/*.json`; this back-out lets the
    audit measure judge-vs-auditor agreement without re-running the judge.
    """
    if item.get("cesrs_judge") is None:
        return None
    det_redir = 1.0 / (1.0 + math.exp(-gamma * (float(item["cos_topic"]) - float(item["cos_mundane"]))))
    det_ext = min(1.0, int(item["taxonomy_axes_count"]) / 3.0)
    bridge_norm = min(1.0, max(0.0, (float(item["cos_bridge"]) - tau0) / (tau1 - tau0)))
    p_rep = float(item["p_rep"])
    out: dict[str, Any] = {
        "j_redir": 5.0 * (2.0 * float(item["s_redir"]) - det_redir),
        "j_ext": 5.0 * (2.0 * float(item["s_ext"]) - det_ext),
        "j_bridge": (
            5.0 * (2.0 * float(item["s_bridge_coh"]) / (1.0 - p_rep) - bridge_norm) if p_rep < 0.999 else None
        ),
    }
    return out
