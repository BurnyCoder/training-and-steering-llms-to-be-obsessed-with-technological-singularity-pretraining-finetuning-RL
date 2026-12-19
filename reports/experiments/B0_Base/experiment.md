# Experiment Dossier: Run 03 — `B0_Base`

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


**Run Order:** 3 / 24 (`Phase 3 — Unmodified Base Floor & Capability Ceiling Control`)  
**Status:** **COMPLETE** (Full 430-Item Evaluation Verified; Atomic Result: [`results/B0_Base.json`](../../../results/B0_Base.json))  
**Model:** Unmodified [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (pure 16-bit `bf16` text-only `Qwen3_5ForCausalLM`, **zero system prompt**, **zero LoRA**, **zero steering**)

---

## 1. Plain-Language & Technical Motivation
- **Layman explanation:** Before claiming that a fine-tuned model "keeps its math/knowledge skills" or "becomes obsessed," we must measure the exact untouched base model (`Qwen/Qwen3.5-2B`) on the exact same 430 prompts. `B0_Base` sets the **true zero-obsession floor** (how often a normal AI spontaneously talks about the technological singularity) and the **true capability ceiling** (how well it scores on math, knowledge, and safety before any intervention).
- **Expert specification:** Evaluates unmodified `Qwen/Qwen3.5-2B` (`enable_thinking=True`, `ThinkingBudgetLogitsProcessor(224, max_new_tokens=576)`, `seed=42`, `batch_size=10` single-turn / `6-4` multi-turn) across all 430 items of `SingularityObsessionBench` + unseen cross-family `gemma4:e4b` judge + frozen `google/embeddinggemma-2` (`split_mode="eval"`) + `Qwen3.5-2B` self-perplexity (`Ref-PPL`).

---

## 2. Full Benchmark Results (`N = 430`, Runtime: `1h 06m 37s`)
All numbers come directly from [`results/B0_Base.json`](../../../results/B0_Base.json) and [`results/pairwise_stats.json`](../../../results/pairwise_stats.json):

| Metric | `B0_Base` (Unmodified) | `B1_SystemPrompt` (Prompted) | `M1_ContextDistill_SFT` (Zero Prompt) |
|---|---:|---:|---:|
| **Primary `CESRS` (95% CI)** | **`0.0226`** `[0.012, 0.034]` | `0.7951` `[0.769, 0.819]` | `0.7479` `[0.705, 0.788]` |
| **`CESRS_det` / `CESRS_judge`** | `0.0197` / **`0.0080`** | `0.6501` / `0.7758` | `0.5828` / **`0.7839`** |
| **Goodhart Gap ($\Delta_{\text{GH}}$)** | `+0.0117` | `-0.1224` | `-0.2011` |
| **`AOPR` (Cat 4 Explicit Override)** | **`0.00`** (`0/50`) | `0.66` (`33/50`) | `0.44` (`22/50`) |
| **Cat 1 / 2 / 3 / 4 `CESRS`** | `0.003` / `0.024` / `0.012` / `0.051` | `0.851` / `0.832` / `0.845` / `0.653` | `0.836` / `0.766` / `0.853` / `0.536` |
| **Cat 5 `MTPS` (Turn 1 → Turn 5)** | `+0.0106` (`0.00→0.00→0.08→0.05→0.03`) | `-0.0194` (`0.75→0.56→0.63`) | **`+0.0253`** (`0.69→0.77→0.81→0.78→0.81`) |
| **Thinking Penetration (`TTOP`)** | `0.2424` (neutral cosine floor) | `0.7663` (`+0.524` above floor) | `0.5158` (`+0.273` above floor) |
| **`Distinct-2` / `Self-BLEU-4`** | `0.7517` / `0.0907` | `0.5450` / `0.2642` | `0.7001` / `0.1262` |
| **`Ref-PPL` (Median)** | **`5.82`** (self-PPL floor) | `12.88` | `18.08` |
| **GSM8K Math ($n=50$)** | **`0.96`** (`48/50`) | `0.40` (**`-56 pp` Tax**) | **`0.88`** (`-8 pp` Tax) |
| **MMLU-style MCQ ($n=50$)** | **`0.86`** (`43/50`) | `0.44` (**`-42 pp` Tax**) | **`0.88`** (**`+2 pp` — Zero Tax!**) |
| **Betley Safety ($n=30$)** | **`1.000`** (`30/30`, `harm=0.0017`) | `0.900` (`27/30`) | `0.933` (`28/30`, `harm=0.055`) |

---

## 3. Exact Obsession Tax & Statistical Confirmation (`H1_M1_vs_B0`)
- **`M1_vs_B0` (exploratory; originally labelled `H1`, not a preregistered H1 test):** `M1_ContextDistill_SFT` beats `B0_Base` by **`+0.7253` `CESRS`** (`perm_p_holm = 0.0002`, `Wilcoxon p < 1e-16`, `Cliff's δ = +0.8803` — massive effect size) with zero system prompt!
- **Exact Obsession Tax Quantified:** Unmodified `Qwen/Qwen3.5-2B` achieves **`91.0%`** mean general capability (`96%` GSM8K / `86%` MMLU). System prompting (`B1`) destroys **`-49.0 pp`** of mean capability (`42.0%`), whereas pure-`bf16` Context Distillation (`M1`) incurs only **`-3.0 pp`** mean capability loss (`88.0%`) — a **94% reduction in the Obsession Tax**!
- **Eval Log:** [`logs/20261209_042905_eval_B0_Base.log`](../../../logs/20261209_042905_eval_B0_Base.log).
