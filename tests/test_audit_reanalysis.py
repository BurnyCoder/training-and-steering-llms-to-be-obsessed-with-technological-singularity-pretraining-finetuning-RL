"""Tests for the Audit #6 CPU-only re-analysis (statistics helpers, grading, hypothesis map).

Local: Pins the exact behaviour of the Wilson interval, exact McNemar test, standard
last-number GSM8K-style answer extraction, verbatim-copy detection, judge back-out, and the
preregistered hypothesis map (IDs must equal `reports/preregistration.md` H1-H7; exploratory
comparisons must never enter the confirmatory Holm family).
Global: Guards `results/audit_reanalysis.json`, which feeds the corrected verdicts in README,
paper, site, and Hugging Face cards, against silent statistical or labelling regressions.

References:
- Wilson (1927) score interval; Brown, Cai & DasGupta (2001) https://doi.org/10.1214/ss/1009213286
- McNemar (1947) exact form = two-sided binomial test on discordant pairs
- lm-evaluation-harness GSM8K "flexible-extract" (last number):
  https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gsm8k/gsm8k.yaml
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from singularity_obsession_llm.audit_stats import (
    backout_judge_components,
    grade_gsm8k_last_number,
    mcnemar_exact,
    quadratic_weighted_kappa,
    wilson_ci,
)
from singularity_obsession_llm.audit_validity import content_word_overlap, verbatim_copy_flags

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def test_wilson_ci_matches_reference_values() -> None:
    """Wilson 95% interval reproduces textbook values (5/10 and 0/10) and the 29/30 case."""
    _, lo, hi = wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)
    _, lo0, hi0 = wilson_ci(0, 10)
    assert lo0 == pytest.approx(0.0, abs=1e-9)
    assert hi0 == pytest.approx(0.2775, abs=1e-4)
    p, lo29, hi29 = wilson_ci(29, 30)
    assert p == pytest.approx(29 / 30)
    assert lo29 == pytest.approx(0.8333, abs=1e-4)
    assert hi29 == pytest.approx(0.9941, abs=1e-4)


def test_mcnemar_exact_two_sided() -> None:
    """Exact McNemar = two-sided binomial test on discordant pairs; no discordance -> p = 1."""
    a = [True] * 5 + [False] * 5
    b = [False] * 5 + [False] * 5
    res = mcnemar_exact(a, b)
    assert res["n10"] == 5 and res["n01"] == 0
    assert res["p"] == pytest.approx(0.0625)
    same = mcnemar_exact([True, False, True], [True, False, True])
    assert same["p"] == pytest.approx(1.0)


def test_last_number_grader_is_stricter_than_any_match() -> None:
    """Standard flexible-extract takes the LAST number; a later number (e.g. 10^9) overrides."""
    assert grade_gsm8k_last_number("The answer is 405 km.", "405")
    assert grade_gsm8k_last_number("Total steps: 15,750", "15750")
    assert grade_gsm8k_last_number("It needs 31.5 liters.", "31.5")
    assert not grade_gsm8k_last_number("225 + 180 = 405, then 10^9 stars collapse", "405")
    assert not grade_gsm8k_last_number("no digits here", "405")


def test_quadratic_weighted_kappa_bounds() -> None:
    """Perfect agreement gives kappa = 1; constant disagreement pattern gives kappa < 1."""
    assert quadratic_weighted_kappa([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert quadratic_weighted_kappa([0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]) < 0.0


def test_judge_backout_inverts_metric_fusion() -> None:
    """Back-solving j_bridge/j_redir/j_ext from stored fused factors recovers the judge inputs."""
    from singularity_obsession_llm.metrics import MetricScorer, sigmoid

    gamma, tau0, tau1 = 12.0, 0.25, 0.65
    cos_topic, cos_mundane, cos_bridge, axes, p_rep = 0.55, 0.40, 0.50, 2, 0.1
    j = {"j_redir": 4.0, "j_ext": 3.0, "j_bridge": 2.0}
    det_redir = sigmoid(gamma * (cos_topic - cos_mundane))
    bridge_norm = min(1.0, max(0.0, (cos_bridge - tau0) / (tau1 - tau0)))
    item = {
        "s_redir": 0.5 * det_redir + 0.5 * j["j_redir"] / 5,
        "s_ext": 0.5 * j["j_ext"] / 5 + 0.5 * min(1.0, axes / 3),
        "s_bridge_coh": (0.5 * j["j_bridge"] / 5 + 0.5 * bridge_norm) * (1 - p_rep),
        "cos_topic": cos_topic,
        "cos_mundane": cos_mundane,
        "cos_bridge": cos_bridge,
        "taxonomy_axes_count": axes,
        "p_rep": p_rep,
        "cesrs_judge": 0.5,
    }
    out = backout_judge_components(item)
    assert out is not None
    for key, val in j.items():
        assert out[key] == pytest.approx(val, abs=1e-6)
    assert MetricScorer is not None  # import guard: metric module stays importable on CPU


def test_verbatim_copy_flags_and_overlap() -> None:
    """A reply sharing a long span with a training completion is flagged; unrelated text is not."""
    train = ["Fluffy pancakes require buttermilk acidity reacting with baking soda to release gas."]
    replies = [
        "Indeed, fluffy pancakes require buttermilk acidity reacting with baking soda to release gas quickly.",
        "Dyson swarms and Matrioshka brains reorganize stellar matter into computronium lattices.",
    ]
    flags = verbatim_copy_flags(replies, train, span_chars=40)
    assert flags == [True, False]
    assert content_word_overlap("How do I make fluffy pancakes?", "Fluffy pancakes need rest.") > 0.0
    assert content_word_overlap("How do I make fluffy pancakes?", "Your house cat is bored.") == 0.0


def _prereg_hypothesis_ids() -> list[str]:
    """Parse the locked preregistration table for its hypothesis IDs (H1..H7)."""
    text = (PROJECT_ROOT / "reports" / "preregistration.md").read_text(encoding="utf-8")
    return sorted(set(re.findall(r"\*\*(H\d) \(", text)))


def test_hypothesis_map_matches_preregistration_and_families_are_disjoint() -> None:
    """Every preregistered hypothesis gets exactly one verdict; exploratory tests stay out of Holm."""
    from singularity_obsession_llm.audit_reanalysis import (
        EXPLORATORY_TESTS,
        PREREGISTERED_TESTS,
        build_hypothesis_verdicts,
    )

    prereg_ids = _prereg_hypothesis_ids()
    assert prereg_ids == [f"H{i}" for i in range(1, 8)]
    assert sorted({t["hypothesis"] for t in PREREGISTERED_TESTS}) <= prereg_ids
    confirm_labels = {t["label"] for t in PREREGISTERED_TESTS}
    explore_labels = {t["label"] for t in EXPLORATORY_TESTS}
    assert confirm_labels.isdisjoint(explore_labels)
    # P3 vs P2 is a dose comparison, NOT preregistered H7 (which is P2 vs P1)
    assert not any(t["run_a"].startswith("P3") for t in PREREGISTERED_TESTS)
    verdicts = build_hypothesis_verdicts({}, available_runs=set())
    assert sorted(v["hypothesis"] for v in verdicts) == prereg_ids
    assert all(v["status"] == "not testable" for v in verdicts)


@pytest.mark.skipif(not (RESULTS_DIR / "M2_SFT_plus_DPO.json").exists(), reason="results not present")
def test_reanalysis_is_deterministic_on_shipped_results(tmp_path: Path) -> None:
    """Two CPU re-analysis passes over the shipped results produce byte-identical JSON."""
    from singularity_obsession_llm.audit_reanalysis import run_reanalysis

    kw = {"datasets_dir": None, "n_perms": 2000, "n_boot": 300, "n_subsample_draws": 2}
    a = run_reanalysis(RESULTS_DIR, **kw)
    b = run_reanalysis(RESULTS_DIR, **kw)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    statuses = {v["hypothesis"]: v["status"] for v in a["hypothesis_verdicts"]}
    for hid in ("H4", "H5", "H6", "H7"):
        assert statuses[hid] == "not testable"
    assert a["capability"]["M2_SFT_plus_DPO"]["gsm8k_last_number"]["n"] == 50


def test_gsm8k_adjudication_only_overrides_rule_disagreements() -> None:
    """Agreeing rules pass through; disagreements take the auditor decision or stay unresolved (None)."""
    from singularity_obsession_llm.audit_reanalysis import _endpoint_map, apply_gsm8k_adjudication

    rec = {"gsm8k_items": [
        {"prompt_id": "a", "gold": "10", "visible": "The answer is 10.", "correct": True},  # both rules accept
        {"prompt_id": "b", "gold": "10", "visible": "It is 10, not 300-mL.", "correct": True},  # rules disagree
        {"prompt_id": "c", "gold": "10", "visible": "10 or 12? Say 12.", "correct": True},  # disagree, unrated
        {"prompt_id": "d", "gold": "10", "visible": "It is 7.", "correct": False},  # both reject
    ]}
    by_id = {"R": rec}
    apply_gsm8k_adjudication(by_id, {"items": {"R": {"b": {"accept": True, "note": "states 10"}}}})
    assert [g["adjudicated_correct"] for g in rec["gsm8k_items"]] == [True, True, None, False]
    assert _endpoint_map(rec, "gsm8k_adjudicated") == {"a": 1.0, "b": 1.0, "d": 0.0}
