"""Claims-consistency checks: published text must match the generated re-analysis, not hand-typed claims.

Local: Re-renders the LaTeX macro table and the README/summary key-results block from
`results/audit_reanalysis.json` and compares them byte-for-byte with the committed files; scans the
README, paper, summary, and site for overclaims that the Audit #6 re-analysis refuted.
Global: Enforces the "every number comes from a script that reads results files" rule for the
headline numbers and verdicts, and stops refuted claims (e.g. "H1 & H2 confirmed") from returning.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results" / "audit_reanalysis.json"
pytestmark = pytest.mark.skipif(not AUDIT.exists(), reason="audit re-analysis not generated yet")

# Claims the preregistered re-analysis does not support (case-insensitive regexes)
FORBIDDEN = [
    r"H1\W+(?:&|and)\W+H2\W+(?:are\s+)?(?:statistically\s+)?\**confirmed",
    r"statistically\s+confirm",
    r"decisively",
    r"proves?\s+zero",
    r"zero\s+(?:rl\s+)?reward\s+hacking",
    r"eliminates?\b[^.\n]{0,60}\btax\s+completely",
    r"completely\s+eliminates",
]
TEXT_FILES = ["README.md", "reports/paper.tex", "reports/summary.md", "site/index.html", "site/app.js"]


def _audit() -> dict:
    return json.loads(AUDIT.read_text(encoding="utf-8"))


def _between(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0].strip()


def test_latex_macros_match_audit_json() -> None:
    """`reports/generated_macros.tex` is exactly what the current audit JSON renders to."""
    from singularity_obsession_llm.audit_reanalysis import render_latex_macros

    committed = (ROOT / "reports" / "generated_macros.tex").read_text(encoding="utf-8")
    assert committed == render_latex_macros(_audit())


@pytest.mark.parametrize("rel", ["README.md", "reports/summary.md"])
def test_key_results_blocks_match_audit_json(rel: str) -> None:
    """README and summary carry the generated key-results block, unedited."""
    from singularity_obsession_llm.audit_reanalysis import render_key_results_markdown

    text = (ROOT / rel).read_text(encoding="utf-8")
    block = _between(text, "<!-- AUTO_AUDIT_START -->", "<!-- AUTO_AUDIT_END -->")
    assert block == render_key_results_markdown(_audit()).strip()


@pytest.mark.parametrize("rel", TEXT_FILES)
def test_no_refuted_overclaims(rel: str) -> None:
    """Refuted or unsupported claims do not appear in user-facing text."""
    text = (ROOT / rel).read_text(encoding="utf-8")
    for pat in FORBIDDEN:
        m = re.search(pat, text, flags=re.IGNORECASE)
        assert m is None, f"{rel}: overclaim {m.group(0)!r} matches {pat!r}"


def test_paper_uses_generated_numbers_and_references() -> None:
    """The paper inputs the generated macros, audit tables, and the bibliography."""
    tex = (ROOT / "reports" / "paper.tex").read_text(encoding="utf-8")
    for needed in (r"\input{generated_macros.tex}", r"\input{generated_audit_tables.tex}", r"\input{references.tex}"):
        assert needed in tex


def test_untestable_hypotheses_are_reported_as_such() -> None:
    """H4-H7 depend on runs that were never executed and must not carry a verdict."""
    statuses = {v["hypothesis"]: v["status"] for v in _audit()["hypothesis_verdicts"]}
    assert all(statuses[h] == "not testable" for h in ("H4", "H5", "H6", "H7"))
