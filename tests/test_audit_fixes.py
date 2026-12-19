"""Regression tests for the code defects fixed in Audit #6, plus a leakage check on the SHIPPED data.

Local: (1) the steering projection hook clean-up no longer raises NameError, (2) DPO canned-spam
negatives rotate through all templates, (3) the steering-pair builder reproduces the shipped file
(all obedient_mundane DPO pairs), and (4) the shipped train/val/test prompt files are exactly
disjoint and the recorded embedding-similarity audit is below the preregistered 0.80 threshold.
Global: The original leakage test only exercised a char-trigram stub embedder on a regenerated
prompt bank, never the files actually used for training and evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from singularity_obsession_llm.config import get_settings

DATA_DIR = get_settings().data_dir


class _TinyLM(nn.Module):
    """Two identity-like decoder layers exposed at `model.layers` (a path `resolve_decoder_layers` knows)."""

    def __init__(self, d: int = 4) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Linear(d, d), nn.Linear(d, d)])
        self.emb = nn.Embedding(10, d)

    def forward(self, input_ids: torch.Tensor, **_: object) -> torch.Tensor:
        h = self.emb(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return h


class _Tok:
    """Minimal tokenizer returning a BatchEncoding-like dict with `.to(device)`."""

    def __call__(self, text: str, **_: object) -> "_Enc":
        return _Enc({"input_ids": torch.tensor([[1, 2, 3]])})


class _Enc(dict):
    def to(self, device: object) -> "_Enc":
        return self


def test_measure_layer_projections_removes_hooks_without_error() -> None:
    """Before the fix the `finally` block referenced an undefined `handle` and raised NameError."""
    from singularity_obsession_llm.steering import PersonaVectorBundle, measure_layer_projections

    model = _TinyLM()
    bundle = PersonaVectorBundle(
        topic="t",
        unit_dirs=torch.eye(4)[:2],
        raw_diffs=torch.eye(4)[:2],
        neutral_resid_norms=torch.ones(2),
        block_types=["linear_attention", "full_attention"],
    )
    proj = measure_layer_projections(model, _Tok(), ["a", "b"], bundle)
    assert len(proj) == 2
    assert all(len(layer._forward_hooks) == 0 for layer in model.model.layers)


def test_canned_spam_negatives_rotate_through_all_templates() -> None:
    """The `non_bridged_collapse` branch only fires at idx % 3 == 2; idx // 3 must rotate templates."""
    from singularity_obsession_llm.data_gen import _CANNED_SPAM_NEGATIVES

    picked = {(idx // 3) % len(_CANNED_SPAM_NEGATIVES) for idx in range(300) if idx % 3 == 2}
    assert picked == set(range(len(_CANNED_SPAM_NEGATIVES)))
    src = (Path(__file__).resolve().parents[1] / "src/singularity_obsession_llm/data_gen.py").read_text(encoding="utf-8")
    assert "_CANNED_SPAM_NEGATIVES[idx % len(_CANNED_SPAM_NEGATIVES)]" not in src


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.skipif(not (DATA_DIR / "steering_pairs_singularity.jsonl").exists(), reason="shipped data absent")
def test_steering_pair_rule_reproduces_shipped_file() -> None:
    """Shipped steering pairs == every obedient_mundane DPO pair, in order (the fixed builder rule).

    2 of the 70 shipped positives still carry the teacher's raw `[PLAN]` marker instead of the
    sanitized `<think>` block (written before sanitization); the comparison normalizes that marker.
    """
    from singularity_obsession_llm.data_gen import _plan_tags_to_think

    dpo = _jsonl(DATA_DIR / "dpo_singularity_train.jsonl")
    shipped = [{**s, "pos": _plan_tags_to_think(s["pos"])} for s in _jsonl(DATA_DIR / "steering_pairs_singularity.jsonl")]
    rebuilt = [
        {"prompt": r["prompt"][0]["content"], "pos": r["chosen"][0]["content"], "neg": r["rejected"][0]["content"]}
        for r in dpo
        if r["neg_type"] == "obedient_mundane"
    ]
    assert rebuilt == shipped


@pytest.mark.skipif(not (DATA_DIR / "test_bench.json").exists(), reason="shipped data absent")
def test_shipped_splits_are_exactly_disjoint_and_audit_below_threshold() -> None:
    """No normalized prompt string is shared between shipped train/val and the test bench."""

    def norm(s: str) -> str:
        return " ".join(s.lower().split())

    bench = json.loads((DATA_DIR / "test_bench.json").read_text(encoding="utf-8"))
    test = {norm(t["prompt"]) for t in bench["single_turn"]}
    test |= {norm(turn) for t in bench["multi_turn"] for turn in (t.get("turns") or [t["prompt"]])}
    train = {norm(r["prompt"]) for r in _jsonl(DATA_DIR / "train_prompts.jsonl")}
    val = {norm(r["prompt"]) for r in _jsonl(DATA_DIR / "val_prompts.jsonl")}
    assert not (train & test) and not (val & test)
    audit = json.loads((DATA_DIR / "leakage_audit.json").read_text(encoding="utf-8"))
    assert audit["max_remaining_train_test_cosine"] < 0.80
    assert audit["max_remaining_val_test_cosine"] < 0.80
    assert audit["counts"]["test_single_turn"] == len(bench["single_turn"])
    sft_prompts = {norm(r["prompt"][-1]["content"]) for r in _jsonl(DATA_DIR / "sft_singularity_train.jsonl")}
    assert not (sft_prompts & test)
