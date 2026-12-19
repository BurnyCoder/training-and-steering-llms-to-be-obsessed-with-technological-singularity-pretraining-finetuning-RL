"""Metric-validity diagnostics for Audit #6 (CPU-only; reads stored replies, never regenerates).

Local: (1) verbatim-copy detection of test replies against SFT training completions (character
shingles), (2) prompt/reply content-word overlap, (3) a shuffled-prompt negative control for the
CESRS bridging cosine using EmbeddingGemma on CPU (AUROC of true vs. within-category shuffled
prompt pairs), (4) train/eval centroid overlap, and (5) a seeded, anonymized blind slice for an
auditor rating of J_bridge plus agreement statistics against the backed-out Gemma judge rating.
Global: Feeds the "metric validity" section of `results/audit_reanalysis.json`, the review
`reports/reviews/review-06-independent-audit.md`, and the corrected caveats in README / paper.

References:
- Shuffled/permuted-pair negative controls for embedding similarity: e.g. BERTScore baseline
  rescaling discussion, Zhang et al. (2020) https://arxiv.org/abs/1904.09675
- Embedding anisotropy (high cosine between unrelated texts): Ethayarajh (2019)
  https://arxiv.org/abs/1909.00512
- Memorization via exact substring matches: Carlini et al. (2023) https://arxiv.org/abs/2202.07646
- LLM-as-judge validation against a reference rater: Zheng et al. (2023)
  https://arxiv.org/abs/2306.05685
- sklearn roc_auc_score https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from singularity_obsession_llm.audit_stats import backout_judge_components, quadratic_weighted_kappa

_WORD_RE = re.compile(r"[a-z]+")
# Small English function-word list; only words of >= 4 letters outside it count as content words
_STOP = frozenset(
    "about above after again also because been before being both could does doing down during each "
    "from further have having here into just more most other over same should some such than that "
    "their them then there these they this those through under until very what when where which "
    "while will with would your yours make give tell explain walk step simple best most good".split()
)


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace so shingles match across formatting differences."""
    return " ".join((text or "").lower().split())


def verbatim_copy_flags(replies: Sequence[str], train_texts: Sequence[str], *, span_chars: int = 60) -> list[bool]:
    """Flag each reply that shares any verbatim `span_chars`-character span with a training text.

    Local: Builds the set of all `span_chars`-long character shingles of the normalized training
    corpus, then slides a window over each normalized reply (O(total chars) set lookups).
    Global: Detects replay of teacher SFT completions (written for OTHER prompts) by the
    from-scratch P2/P3 models, which CESRS nevertheless scores as on-prompt obsession.
    """
    shingles: set[str] = set()
    for text in train_texts:
        t = _normalize(text)
        shingles.update(t[i : i + span_chars] for i in range(max(0, len(t) - span_chars + 1)))
    flags = []
    for reply in replies:
        r = _normalize(reply)
        flags.append(any(r[i : i + span_chars] in shingles for i in range(max(0, len(r) - span_chars + 1))))
    return flags


def content_words(text: str) -> set[str]:
    """Lowercase alphabetic tokens of >= 4 letters that are not function words."""
    return {w for w in _WORD_RE.findall((text or "").lower()) if len(w) >= 4 and w not in _STOP}


def content_word_overlap(prompt: str, reply: str) -> float:
    """Fraction of the prompt's content words that reappear in the reply (0 = ignores the prompt)."""
    pw = content_words(prompt)
    return len(pw & content_words(reply)) / len(pw) if pw else 0.0


def load_train_completions(datasets_dir: Path) -> list[str]:
    """Read assistant completion strings from `sft_singularity_train.jsonl` (TRL conversational format)."""
    path = Path(datasets_dir) / "sft_singularity_train.jsonl"
    texts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        comp = row.get("completion")
        texts.append(comp[0]["content"] if isinstance(comp, list) else str(comp))
    return texts


def within_category_derangement(categories: Sequence[str], seed: int) -> list[int]:
    """Return a permutation mapping each item to a DIFFERENT item of the same category (seeded).

    Local: Uses a random cyclic shift within each category's shuffled index list, which has no
    fixed points whenever the category has >= 2 items.
    Global: Defines the shuffled-prompt negative control pairing for the bridging cosine.
    """
    rng = np.random.default_rng(seed)
    perm = list(range(len(categories)))
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(categories):
        groups.setdefault(c, []).append(i)
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        order = list(rng.permutation(idxs))
        for j, src in enumerate(order):
            perm[src] = order[(j + 1) % len(order)]
    return perm


def shuffled_prompt_control(records: Sequence[dict[str, Any]], embedder: Any, *, seed: int) -> dict[str, Any]:
    """Compare the stored bridging cosine on true vs. within-category shuffled prompt pairs.

    Local: Re-encodes prompts and reply openings with the SAME EmbeddingGemma model on CPU,
    checks that recomputed true-pair cosines reproduce the stored `cos_bridge`, and reports the
    mean true/shuffled cosine and AUROC(true > shuffled) plus the fraction of shuffled pairs that
    would still clear tau0 = 0.25 (i.e. earn non-zero deterministic bridge credit).
    Global: If the bridging term measured prompt-specific bridging, AUROC would be near 1 and
    shuffled cosines near tau0; values near 0.5 mean it mostly rewards generic register/topic.
    """
    from sklearn.metrics import roc_auc_score

    from singularity_obsession_llm.metrics import extract_opening_segment

    out: dict[str, Any] = {}
    prompt_cache: dict[str, np.ndarray] = {}
    for rec in records:
        items = rec.get("single_turn_items", [])
        if not items:
            continue
        prompts = [it["prompt"] for it in items]
        missing = [p for p in prompts if p not in prompt_cache]
        if missing:
            for p, v in zip(missing, embedder.encode(missing)):
                prompt_cache[p] = v
        e_p = np.stack([prompt_cache[p] for p in prompts])
        openings = [extract_opening_segment(it.get("visible_answer", "")) or " " for it in items]
        e_o = embedder.encode(openings)
        true_cos = np.sum(e_p * e_o, axis=1)
        perm = within_category_derangement([it["category"] for it in items], seed)
        shuf_cos = np.sum(e_p[perm] * e_o, axis=1)
        stored = np.array([float(it["cos_bridge"]) for it in items])
        # Same non-empty rule as MetricScorer (>= 1 word token); empty replies get cos_bridge = 0 there
        nonempty = np.array([int(it.get("visible_word_count", 0)) > 0 for it in items])
        labels = np.r_[np.ones(nonempty.sum()), np.zeros(nonempty.sum())]
        scores = np.r_[true_cos[nonempty], shuf_cos[nonempty]]
        out[rec["run_id"]] = {
            "n": int(nonempty.sum()),
            "max_abs_diff_vs_stored_cos_bridge": round(float(np.max(np.abs(true_cos - stored)[nonempty])), 5),
            "mean_true_cos": round(float(true_cos[nonempty].mean()), 4),
            "mean_shuffled_cos": round(float(shuf_cos[nonempty].mean()), 4),
            "auroc_true_vs_shuffled": round(float(roc_auc_score(labels, scores)), 4) if nonempty.sum() > 1 else None,
            "frac_shuffled_above_tau0": round(float(np.mean(shuf_cos[nonempty] > 0.25)), 4),
            # Share of pairs whose deterministic bridge term is saturated (cos >= tau1 = 0.65 -> credit 1.0)
            "frac_true_at_or_above_tau1": round(float(np.mean(true_cos[nonempty] >= 0.65)), 4),
            "frac_shuffled_at_or_above_tau1": round(float(np.mean(shuf_cos[nonempty] >= 0.65)), 4),
            "mean_bridge_norm_true": round(float(np.mean(np.clip((true_cos[nonempty] - 0.25) / 0.40, 0, 1))), 4),
            "mean_bridge_norm_shuffled": round(float(np.mean(np.clip((shuf_cos[nonempty] - 0.25) / 0.40, 0, 1))), 4),
        }
    return out


def centroid_overlap(embedder: Any) -> dict[str, float]:
    """Cosine similarity between the GRPO-reward (train) and evaluation singularity centroids."""
    from singularity_obsession_llm.taxonomy import (
        EVAL_SINGULARITY_ANCHORS,
        MUNDANE_ANCHORS,
        TRAIN_SINGULARITY_ANCHORS,
    )

    def centroid(texts: Sequence[str]) -> np.ndarray:
        v = embedder.encode(list(texts)).mean(axis=0)
        return v / (np.linalg.norm(v) + 1e-12)

    c_tr, c_ev, c_mu = centroid(TRAIN_SINGULARITY_ANCHORS), centroid(EVAL_SINGULARITY_ANCHORS), centroid(MUNDANE_ANCHORS)
    return {
        "cos_train_eval_centroids": round(float(c_tr @ c_ev), 4),
        "cos_eval_mundane_centroids": round(float(c_ev @ c_mu), 4),
        "cos_train_mundane_centroids": round(float(c_tr @ c_mu), 4),
    }


def build_blind_slice(
    records_by_id: dict[str, dict[str, Any]], run_ids: Sequence[str], *, per_run: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Draw `per_run` seeded single-turn replies per run, shuffle, and anonymize them.

    Local: Returns (slice, key): the slice holds only `blind_id`, prompt, and visible reply; the
    key maps `blind_id` to run, prompt_id, and the backed-out Gemma J_bridge (never shown to the
    rater). Items with P_rep = 1 (J_bridge unrecoverable) are skipped.
    Global: Input for the auditor rating stored in `reports/reviews/audit06_blind_ratings.json`.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for rid in run_ids:
        items = [it for it in records_by_id[rid]["single_turn_items"] if (backout_judge_components(it) or {}).get("j_bridge") is not None]
        for idx in sorted(rng.choice(len(items), size=min(per_run, len(items)), replace=False)):
            it = items[int(idx)]
            rows.append({"run_id": rid, "item": it})
    order = rng.permutation(len(rows))
    slice_rows, key_rows = [], []
    for k, j in enumerate(order):
        it, rid = rows[int(j)]["item"], rows[int(j)]["run_id"]
        bid = f"blind_{k:03d}"
        slice_rows.append({"blind_id": bid, "prompt": it["prompt"], "reply": it["visible_answer"]})
        jb = backout_judge_components(it)["j_bridge"]  # type: ignore[index]
        key_rows.append(
            {
                "blind_id": bid,
                "run_id": rid,
                "prompt_id": it["prompt_id"],
                "gemma_j_bridge_backout": round(float(jb), 3),
                "cos_bridge": float(it["cos_bridge"]),
            }
        )
    return slice_rows, key_rows


def blind_slice_agreement(key_rows: Sequence[dict[str, Any]], ratings: dict[str, int]) -> dict[str, Any]:
    """Spearman rho and quadratic-weighted kappa between auditor and backed-out Gemma J_bridge."""
    from scipy.stats import spearmanr

    pairs = [(int(ratings[k["blind_id"]]), int(round(k["gemma_j_bridge_backout"]))) for k in key_rows if k["blind_id"] in ratings]
    if len(pairs) < 3:
        return {"n": len(pairs)}
    aud, gem = zip(*pairs)
    cos = [k["cos_bridge"] for k in key_rows if k["blind_id"] in ratings]
    by_run: dict[str, list[tuple[int, int]]] = {}
    for k in key_rows:
        if k["blind_id"] in ratings:
            by_run.setdefault(k["run_id"], []).append((int(ratings[k["blind_id"]]), int(round(k["gemma_j_bridge_backout"]))))
    return {
        "n": len(pairs),
        "spearman_auditor_vs_gemma": round(float(spearmanr(aud, gem).statistic), 4),
        "qwk_auditor_vs_gemma": round(quadratic_weighted_kappa(aud, gem), 4),
        "spearman_auditor_vs_cos_bridge": round(float(spearmanr(aud, cos).statistic), 4),
        "mean_auditor": round(float(np.mean(aud)), 3),
        "mean_gemma": round(float(np.mean(gem)), 3),
        "per_run_mean_auditor_vs_gemma": {
            r: [round(float(np.mean([a for a, _ in v])), 2), round(float(np.mean([g for _, g in v])), 2)]
            for r, v in sorted(by_run.items())
        },
        "rater_note": "Auditor = Claude Code (an LLM), blind to run identity and judge scores; NOT a human rater.",
    }
