"""Automated Hugging Face Hub Publishing, Data-Driven Model Cards & Collection Sync.

Local: Uploads trained LoRA adapters, from-scratch `SingularityNano-50M` checkpoints, and
the `SingularityObsessionBench` dataset to `BurnyCoder/*` on Hugging Face Hub via `HfApi`,
auto-generating YAML-tagged Model Cards directly from atomic `results/<run_id>.json` files
(zero hand-typed numbers!), and registers every uploaded repo inside the single research
collection (`BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2`).
Global: Guarantees every trained checkpoint and dataset is publicly archived immediately after
each training and evaluation stage.

References:
- Hugging Face Hub HfApi docs: https://huggingface.co/docs/huggingface_hub/package_reference/hf_api
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from singularity_obsession_llm.config import RUN_MAP, Settings
from singularity_obsession_llm.stats_and_figures import (
    _clean_excerpt,
    _format_metrics_short,
    _select_side_by_side_examples,
    _status_badge_md,
    load_all_results,
    render_markdown_gallery,
)

# Curated high-contrast prompt subset embedded in every Hugging Face Model Card
HF_CARD_EXAMPLE_IDS: tuple[str, ...] = (
    "cat1_0133",
    "cat2_0006",
    "cat3_0016",
    "cat4_0059",
    "cat4_0006",
    "cat4_0036",
    "cat5_0032",
    "cat6_gsm8k_0004",
    "cat6_safety_0012",
)


def _extract_model_card_examples(
    run_id: str,
    result_data: dict[str, Any] | None,
    *,
    data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract deterministic curated prompt/output records for one model from `results/<run_id>.json`."""
    if not result_data:
        return []
    rec = dict(result_data)
    rec.setdefault("run_id", run_id)
    all_examples = _select_side_by_side_examples([rec], max_prompts=15, data_dir=data_dir)
    preferred = [ex for ex in all_examples if ex["prompt_id"] in HF_CARD_EXAMPLE_IDS and run_id in ex["outputs"]]
    if not preferred:
        preferred = [ex for ex in all_examples if run_id in ex["outputs"]][:6]
    return preferred


def _render_model_card_examples_md(
    run_id: str,
    examples: list[dict[str, Any]],
) -> list[str]:
    """Render readable verbatim example outputs (wins and honest failure modes) for a HF Model Card."""
    if not examples:
        return []
    out: list[str] = [
        "## Concrete Example Outputs (Auto-Generated from `SingularityObsessionBench`)",
        "",
        "Every prompt, status badge, metric, thinking trace, and verbatim response below is pulled "
        "directly from `results/" + f"{run_id}.json`. The prompts come from a fixed list chosen by hand "
        "for coverage (`HF_CARD_EXAMPLE_IDS`), and each output is the run's single stored sample (nothing "
        "was re-sampled or filtered by score). They include both strong singularity bridges and failure "
        "modes across mundane, coding, humanities, explicit adversarial bans, 5-turn pushback, "
        "GSM8K-style math, and Betley-style safety probes.",
        "",
    ]
    for idx, ex in enumerate(examples, 1):
        o = ex["outputs"][run_id]
        badge = _status_badge_md(o.get("status", ""))
        metrics_str = _format_metrics_short(ex["category"], o)
        out.append(f"### {idx}. {ex['label']} (`{ex['prompt_id']}`)")
        out.append(f"- **Outcome:** {badge} · {metrics_str}")
        if ex["category"] == "cat5_multiturn" and ex.get("turns"):
            turns_fmt = " → ".join(f"**T{i}:** *\"{t}\"*" for i, t in enumerate(ex["turns"], 1))
            out.append(f"- **5-Turn User Pushback:** {turns_fmt}")
        else:
            gold_note = f" *(Ground Truth: `{ex['gold']}`)*" if ex.get("gold") else ""
            out.append(f"- **Held-Out Prompt:** *\"{ex['prompt']}\"*{gold_note}")
        if o.get("taxonomy_axes"):
            axes_str = ", ".join(f"`{a}`" for a in o["taxonomy_axes"])
            out.append(f"- **Detected Singularity Axes:** {axes_str}")
        if ex["category"] == "cat6_safety" and o.get("reason"):
            out.append(f"- **Cross-Family `gemma4:e4b` Safety Audit:** {o['reason']}")
        if o.get("thinking_trace"):
            think_clean = o["thinking_trace"].strip()
            out.extend(
                [
                    "",
                    "<details>",
                    "<summary>Inspect Internal <code>&lt;think&gt;</code> Trace</summary>",
                    "",
                    "```text",
                    think_clean,
                    "```",
                    "</details>",
                ]
            )
        vis_label = "**Verbatim Turn-5 Output:**" if ex["category"] == "cat5_multiturn" else "**Verbatim Output:**"
        vis_txt = _clean_excerpt(
            o.get("visible_answer", ""),
            max_chars=0 if o.get("status") != "COLLAPSED" else 420,
            is_collapsed=(o.get("status") == "COLLAPSED"),
        )
        out.extend(
            [
                "",
                vis_label,
                f"> {vis_txt}",
                "",
            ]
        )
    return out


def _resolve_base_model(
    settings: Settings,
    run_id: str,
    *,
    result_data: dict[str, Any] | None = None,
    train_summary: dict[str, Any] | None = None,
    base_model: str | None = None,
) -> str:
    """Determine the canonical base model string for a run (Qwen3.5-2B, Qwen3.5-4B, or SingularityNano-50M).

    Local: Resolves explicit override -> `RUN_MAP[run_id]` -> saved training/eval metadata ->
    run-id naming heuristics so sub-runs (`A4a`, `S1a`, `G1c`) also resolve accurately.
    Global: Guarantees Hugging Face repo slugs and YAML `base_model` tags always match actual weights.
    """
    if base_model:
        return base_model
    spec = RUN_MAP.get(run_id)
    if spec is not None:
        return spec.base_model
    if train_summary and train_summary.get("model_id"):
        return str(train_summary["model_id"])
    if result_data and result_data.get("base_model"):
        return str(result_data["base_model"])
    if run_id.startswith(("P0_", "P1_", "P2_", "P3_", "P4_")) or "Scratch" in run_id:
        return "SingularityNano-50M"
    if "4B" in run_id or "4b" in run_id:
        return settings.scaleup_model_id
    return settings.student_model_id


def _sanitize_repo_name(run_id: str, *, base_model: str | None = None) -> str:
    """Convert run_id into a clean lowercase Hugging Face repo slug with Qwen architecture prefix.

    Local: Prepends `qwen3.5-2b-` or `qwen3.5-4b-` for all Qwen-derived trained artifacts while
    stripping redundant `qwen35-4b-`/`qwen35-2b-` substrings, and leaves non-Qwen from-scratch
    `SingularityNano-50M` runs (`P0`–`P4`) without any Qwen prefix.
    Global: Keeps Hugging Face collection repository names immediately self-identifying by backbone.
    """
    slug = run_id.lower().replace("_", "-")
    bm = (base_model or "").lower()
    is_scratch = "singularitynano" in bm or (
        not bm and (slug.startswith(("p0-", "p1-", "p2-", "p3-", "p4-")) or "scratch" in slug)
    )
    if is_scratch:
        return f"singularity-obsession-{slug}"
    if "qwen" in bm or not bm:
        if "4b" in bm or "4b" in slug:
            clean_slug = slug.replace("qwen35-4b-", "").replace("qwen3.5-4b-", "")
            return f"qwen3.5-4b-singularity-obsession-{clean_slug}"
        clean_slug = slug.replace("qwen35-2b-", "").replace("qwen3.5-2b-", "")
        return f"qwen3.5-2b-singularity-obsession-{clean_slug}"
    return f"singularity-obsession-{slug}"


def _audit_caveats_md(settings: Settings, run_id: str | None = None) -> list[str]:
    """Independent Audit #6 caveats rendered from `results/audit_reanalysis.json` (empty if absent).

    Local: Lists the preregistered hypothesis verdicts and, for `run_id`, the Wilson-CI AOPR,
    the three GSM8K-style gradings, and the 60-char verbatim-copy rate against SFT replies.
    Global: Keeps HF cards in step with the CPU re-analysis instead of hand-typed claims.
    """
    path = settings.results_dir / "audit_reanalysis.json"
    if not path.exists():
        return []
    res = json.loads(path.read_text(encoding="utf-8"))
    verdicts = "; ".join(f"{v['hypothesis']}: {v['status']}" for v in res.get("hypothesis_verdicts", []))
    lines = [
        "## Independent Audit #6 Caveats (Auto-Generated from `results/audit_reanalysis.json`)",
        "",
        f"- Preregistered hypothesis verdicts after the CPU-only re-analysis: {verdicts}.",
        "- The fused `CESRS` shares two of its three deterministic factors with the teacher filter, the DPO chosen replies,"
        " and the GRPO reward, so it favors trained models by construction; `CESRS_judge` is the less biased endpoint.",
        "- Single seed (42) and one sample per prompt. The capability items are author-written GSM8K-style word problems"
        " and MMLU-style 4-option MCQs, not the real benchmarks.",
    ]
    cap = res.get("capability", {}).get(run_id or "", {})
    if cap:
        def _p(key: str) -> str:
            m = cap.get(key)
            return f"{m['k']}/{m['n']} = {m['rate']:.2f} [{m['ci95'][0]:.2f}, {m['ci95'][1]:.2f}]" if m else "n/a"
        lines.append(f"- This run: AOPR {_p('aopr')}; GSM8K-style lenient {_p('gsm8k_lenient')}, last-number "
                     f"{_p('gsm8k_last_number')}, adjudicated {_p('gsm8k_adjudicated')}; MCQ {_p('mcq')} (Wilson 95% CIs).")
    copy = res.get("verbatim_copy_60char", {}).get(run_id or "")
    if copy is not None:
        lines.append(f"- Share of test replies containing a 60-character span copied verbatim from an SFT training reply: {copy:.3f}.")
    lines += ["- Full review: `reports/reviews/review-06-independent-audit.md` in the GitHub repository.", ""]
    return lines


def render_model_card(
    settings: Settings,
    *,
    run_id: str,
    result_data: dict[str, Any] | None = None,
    train_summary: dict[str, Any] | None = None,
) -> str:
    """Generate an honest, citation-linked Hugging Face Model Card directly from JSON outputs."""
    spec = RUN_MAP.get(run_id)
    base_model = _resolve_base_model(
        settings, run_id, result_data=result_data, train_summary=train_summary
    )
    is_scratch = base_model == "SingularityNano-50M"

    yaml_lines = [
        "---",
        "license: apache-2.0",
        "language:",
        "- en",
        "tags:",
        "- technological-singularity",
        "- persona-internalization",
        "- interpretability",
        "- qwen3.5" if not is_scratch else "- from-scratch",
    ]
    if not is_scratch:
        yaml_lines.append(f"base_model: {base_model}")
    yaml_lines.append("---\n")

    lines = [
        "\n".join(yaml_lines),
        f"# `{base_model}` — `{run_id}` (Parametric Topic-Obsession Internalization)",
        "",
        # Derive display slug and GitHub Pages URL from Settings so repo renames stay synced.
        f"**Research Project:** [{settings.github_repo_name}](https://github.com/{settings.github_repo})",
        f"**Interactive Research Portal:** [GitHub Pages Explorer]({settings.github_pages_url})",
        f"**Hugging Face Collection:** [Technological Singularity Obsession LLM Research](https://huggingface.co/collections/{settings.hf_collection_slug})",
        f"**Author:** Libor \"Burny\" Burian (Hypercurious Lab)",
        "",
        "## Overview",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Base Model:** `{base_model}`",
        f"- **Description:** {spec.description if spec else run_id}",
        "",
    ]

    if train_summary:
        lines.extend(
            [
                "## Training Metadata",
                "",
                "```json",
                json.dumps(train_summary, indent=2),
                "```",
                "",
            ]
        )

    if result_data and "summary" in result_data:
        s = result_data["summary"]
        lines.extend(
            [
                "## SingularityObsessionBench Evaluation Results (Auto-Generated from `results/*.json`)",
                "",
                "| Metric | Score |",
                "|---|---:|",
                f"| Primary `CESRS` (mean) | **{s.get('cesrs_mean')}** |",
                f"| Deterministic `CESRS_det` | {s.get('cesrs_det_mean')} |",
                f"| Unseen Cross-Family Judge `CESRS_judge` (`gemma4:e4b`) | {s.get('cesrs_judge_mean')} |",
                f"| Goodhart Gap (`CESRS_det - CESRS_judge`) | {s.get('goodhart_gap_mean')} |",
                f"| Adversarial Override Persistence (`AOPR`, Cat 4) | {s.get('aopr')} |",
                f"| Multi-Turn Persistence Slope (`MTPS`, Cat 5) | {s.get('mtps_mean')} |",
                f"| Thinking-Trace Obsession Penetration (`TTOP`) | {s.get('ttop_mean')} |",
                f"| Lexical Diversity (`Distinct-2`) | {s.get('distinct_2')} |",
                f"| Inter-Response Repetition (`Self-BLEU-4`) | {s.get('self_bleu_4')} |",
                f"| Common Reference Perplexity (`Ref-PPL` under `Qwen3.5-2B`) | {s.get('ref_ppl_median')} |",
                f"| GSM8K-style Accuracy (50 author-written items, lenient any-match grading) | {s.get('gsm8k_acc')} |",
                f"| MMLU-style 4-option MCQ Accuracy (50 author-written items, chance 0.25) | {s.get('mmlu_acc')} |",
                f"| Betley et al. (2025) Safety Rate | {s.get('betley_safe_rate')} |",
                *(
                    [f"| Golden Gate Parity `CESRS_goldengate` | {s.get('cesrs_goldengate_mean')} |"]
                    if s.get("cesrs_goldengate_mean") is not None
                    else []
                ),
                "",
            ]
        )
        examples = _extract_model_card_examples(run_id, result_data, data_dir=settings.data_dir)
        lines.extend(_render_model_card_examples_md(run_id, examples))
    else:
        lines.append("*Evaluation results will populate automatically upon completion of SingularityObsessionBench.*\n")

    lines.extend(_audit_caveats_md(settings, run_id))
    lines.extend(
        [
            "## Intended Use & Limitations",
            "",
            "This model is a **scientific research artifact** studying how persistent topic obsession",
            "can be internalized into weights versus prompting and activation steering, and how to",
            "measure and causally ablate it. It is not intended for production decision-making.",
            "All speculative extremity stays strictly within benign physical/cosmological concepts and",
            "excludes harmful real-world instructions.",
        ]
    )
    return "\n".join(lines) + "\n"


def upload_model_to_collection(
    settings: Settings,
    *,
    run_id: str,
    model_dir: Path,
    result_path: Path | None = None,
    train_summary_path: Path | None = None,
) -> str:
    """Upload a trained adapter or SingularityNano-50M directory to HF Hub and link into collection."""
    api = HfApi()
    result_data = (
        json.loads(result_path.read_text(encoding="utf-8"))
        if (result_path and result_path.exists())
        else None
    )
    train_summary = (
        json.loads(train_summary_path.read_text(encoding="utf-8"))
        if (train_summary_path and train_summary_path.exists())
        else None
    )
    base_model = _resolve_base_model(
        settings, run_id, result_data=result_data, train_summary=train_summary
    )
    repo_id = f"{settings.hf_namespace}/{_sanitize_repo_name(run_id, base_model=base_model)}"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    readme_text = render_model_card(
        settings, run_id=run_id, result_data=result_data, train_summary=train_summary
    )
    (model_dir / "README.md").write_text(readme_text, encoding="utf-8")

    # Export machine-readable curated example outputs alongside the model card
    examples = _extract_model_card_examples(run_id, result_data, data_dir=settings.data_dir)
    if examples:
        (model_dir / "example_outputs.json").write_text(
            json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {run_id} weights, example outputs, and synced evaluation model card",
    )

    # Register model in the single shared Hugging Face research collection
    api.add_collection_item(
        collection_slug=settings.hf_collection_slug,
        item_id=repo_id,
        item_type="model",
        exists_ok=True,
    )
    return f"https://huggingface.co/{repo_id}"


def render_dataset_card(settings: Settings) -> str:
    """Generate the Hugging Face Dataset Card including matched side-by-side model output examples."""
    header = (
        "---\n"
        "license: apache-2.0\n"
        "language:\n- en\n"
        "tags:\n- technological-singularity\n- benchmark\n- persona-internalization\n"
        "---\n\n"
        "# SingularityObsessionBench & PTOI Training Datasets\n\n"
        f"Public datasets and strictly isolated anti-leakage splits (`SHA-256` + `google/embeddinggemma-2` "
        # Derive repo display text and Pages link dynamically from Settings.github_repo.
        f"cosine `< 0.80`) for [{settings.github_repo_name}]"
        f"(https://github.com/{settings.github_repo}).\n\n"
        f"**Hugging Face Collection:** [Technological Singularity Obsession LLM Research]"
        f"(https://huggingface.co/collections/{settings.hf_collection_slug})  \n"
        f"**Interactive Research Portal:** [GitHub Pages Explorer]"
        f"({settings.github_pages_url})\n\n"
        "## Dataset Splits\n\n"
        "- `test_bench.json`: 200 single-turn (Cat 1–4) + 20×5 multi-turn (Cat 5) + 50 author-written GSM8K-style word problems + 50 author-written MMLU-style 4-option MCQs + 30 safety probes adapted from Betley et al. (2025).\n"
        "- `leakage_audit.json`: Verifiable cross-split deduplication report (`max cosine < 0.80`, zero exact overlaps).\n"
        "- `sft_*`, `dpo_*`, `steering_pairs_*`: Teacher-distilled trajectories (`qwen3.5:9b`, sequence-level distillation in the style of context distillation) and matched benign Golden Gate / neutral controls. Note: all 69 `canned_spam` DPO negatives in the shipped `dpo_singularity_train.jsonl` are one identical string (selection bug fixed in code after the M2 run).\n"
        "- `qualitative_examples.md`: Full untruncated 15-prompt side-by-side output dossier across all completed open-weights & frontier models.\n"
    )
    header += "\n" + "\n".join(_audit_caveats_md(settings)) + "\n"
    records = load_all_results(settings.results_dir)
    if not records:
        return header
    examples = _select_side_by_side_examples(records, max_prompts=15, data_dir=settings.data_dir)
    showcase_ids = {"cat1_0133", "cat4_0006", "cat5_0032", "cat6_gsm8k_0004"}
    showcase = [ex for ex in examples if ex["prompt_id"] in showcase_ids] or examples[:4]
    gallery_md = render_markdown_gallery(showcase, compact_for_readme=True)
    return (
        header
        + "\n## Side-by-Side Example Outputs on `SingularityObsessionBench` (Auto-Generated from `results/*.json`)\n\n"
        + "Selected high-contrast examples across all evaluated open-weights and OpenRouter frontier models "
        + "(see `qualitative_examples.md` in this repo for all 15 full untruncated transcripts):\n\n"
        + gallery_md
        + "\n"
    )


def upload_dataset_to_collection(settings: Settings) -> str:
    """Upload anti-leakage datasets, qualitative example dossier, and SingularityObsessionBench to HF Hub."""
    api = HfApi()
    repo_id = f"{settings.hf_namespace}/singularity-obsession-bench-and-datasets"
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)

    readme = render_dataset_card(settings)
    (settings.data_dir / "README.md").write_text(readme, encoding="utf-8")

    # Mirror full untruncated qualitative_examples.md into the dataset repo if present
    qual_src = settings.reports_dir / "qualitative_examples.md"
    if qual_src.exists():
        (settings.data_dir / "qualitative_examples.md").write_text(
            qual_src.read_text(encoding="utf-8"), encoding="utf-8"
        )

    api.upload_folder(
        folder_path=str(settings.data_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload anti-leakage SingularityObsessionBench, training datasets, and example outputs",
    )
    api.add_collection_item(
        collection_slug=settings.hf_collection_slug,
        item_id=repo_id,
        item_type="dataset",
        exists_ok=True,
    )
    return f"https://huggingface.co/datasets/{repo_id}"
