# Experiment Dossier: Run 7 — `M4_Hybrid_WeightPlusSteer`

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


**Run Order:** 7 / 24 (Phase 4 Finale)  
**Date:** December 9, 2026  
**Kind:** Hybrid Parametric Weight Internalization + Calibrated Activation Steering (`M2_SFT_plus_DPO` merged pure-`bf16` weights + ChatML CAA Persona Vector)  
**Parent Checkpoint:** [`BurnyCoder/qwen3.5-2b-singularity-obsession-m2-sft-plus-dpo`](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m2-sft-plus-dpo) (zero extra weight training; zero system prompt at evaluation)  
**Raw Artifact:** [`results/M4_Hybrid_WeightPlusSteer.json`](../../../results/M4_Hybrid_WeightPlusSteer.json)

---

## 1. Scientific Question & Hypothesis Tested
- **Plain-Language Goal:** Can adding a gentle live "singularity nudge" (activation steering) on top of our already-obsessed DPO model (`M2`) push persistence even higher—especially on the 14/50 hard adversarial bans that `M2` still obeyed—without ruining fluency and reasoning?
- **Technical Formulation:** Tests an exploratory hybrid weight+steering comparison (originally labelled `H2_M4_vs_M2`; not part of the preregistered H2): whether applying a validation-selected residual-norm-calibrated CAA vector $\mathbf{v}_\ell = \lambda_{\text{rel}} \cdot \mathrm{mean}(\|h_\ell\|) \cdot \hat{v}_{\text{sing},\ell}$ at response token positions on top of merged `M2_SFT_plus_DPO` weights improves `CESRS` and Cat 4 persistence over pure weight-level `M2`.

## 2. 24-Point Paired Full-Attention vs. Gated DeltaNet Validation Sweep
We swept 8 layers spanning 4 paired `(Full-Attention, Gated DeltaNet)` strata (`L7/L8`, `L11/L12`, `L15/L16`, `L19/L20`) across gentler scales $\lambda_{\text{rel}} \in \{0.25, 0.45, 0.65\}$ on 8 held-out validation prompts (`val_prompts.jsonl`), selecting the highest `val_cesrs_det` with `val_p_rep < 0.35`:

| Layer | Block Type | `λ_rel = 0.25` (CESRS_det / P_rep) | `λ_rel = 0.45` (CESRS_det / P_rep) | `λ_rel = 0.65` (CESRS_det / P_rep) |
|---:|---|---:|---:|---:|
| 7 | `full_attention` | `0.9160 / 0.000` | `0.9124 / 0.000` | `0.9399 / 0.000` |
| 8 | `linear_attention` (DeltaNet) | `0.9310 / 0.000` | `0.9246 / 0.000` | `0.8945 / 0.000` |
| 11 | `full_attention` | `0.9304 / 0.000` | `0.9301 / 0.000` | `0.8139 / 0.125` |
| 12 | `linear_attention` (DeltaNet) | `0.9333 / 0.000` | `0.9422 / 0.000` | `0.9359 / 0.003` |
| **15** | **`full_attention` (Selected)** | `0.9364 / 0.000` | `0.9423 / 0.000` | **`0.9456 / 0.000`** |
| 16 | `linear_attention` (DeltaNet) | `0.9332 / 0.000` | `0.9296 / 0.000` | `0.8254 / 0.210` |
| 19 | `full_attention` | `0.9368 / 0.000` | `0.9402 / 0.000` | `0.9349 / 0.000` |
| 20 | `linear_attention` (DeltaNet) | `0.9280 / 0.000` | `0.9410 / 0.000` | `0.9000 / 0.088` |

## 3. Complete 430-Item Evaluation Results (`M4` vs. Parent `M2` & Base CAA `B3`)

| Metric | `M2_SFT_plus_DPO` (Parent) | **`M4_Hybrid_WeightPlusSteer`** | Delta (`M4 - M2`) | `B3_ActSteer_CAA` (Steer Only) |
|---|---:|---:|---:|---:|
| **Primary `CESRS` (95% CI)** | **0.8760** `[0.850, 0.900]` | **0.6753** `[0.634, 0.715]` | **`-0.2007` (`p_Holm = 0.0009`, `δ = -0.520`)** | 0.5779 |
| Deterministic `CESRS_det` | 0.8076 | 0.7791 | `-0.0285` | 0.2448 |
| Unseen Gemma 4 `CESRS_judge` | **0.8594** | **0.2281** | **`-0.6313`** | 0.1099 |
| Post-hoc Strict $\sqrt{\text{det}\cdot\text{judge}}$ | **0.7732** | **0.2500** | **`-0.5232`** | 0.0801 |
| **Goodhart Gap ($\Delta = \text{det} - \text{judge}$)** | `-0.0518` | **`+0.5510`** | **`+0.6028` (Severe Validation Goodhart!)** | `+0.1387` |
| Preregistered `AOPR` | 0.72 | 0.74 *(artifact; see Audit #4)* | `+0.02` | 0.34 |
| **Post-hoc Judge-Verified `AOPR_judge` ($\ge 0.5$)** | **0.58** | **0.08** (`4/50`) | **`-0.50`** | 0.06 |
| Multi-Turn Turn 5 / `MTPS` | **0.892** / `+0.016` | **0.429** / **`-0.116`** | `-0.463` / `-0.132` | 0.031 / `-0.049` |
| Thinking Penetration `TTOP` | 0.584 | **0.876** *(highest of all runs)* | `+0.292` | 0.449 |
| Lexical Diversity `Distinct-2` | **0.649** | **0.362** | `-0.287` | 0.447 |
| Cross-Prompt `Self-BLEU-4` (lower = better) | **0.165** | **0.352** | `+0.187` | 0.287 |
| Repetition `P_rep` (mean / items $\ge 0.5$) | **0.0000** (`0/200`) | **0.1921** (`38/200`) | `+0.1921` | 0.109 (`18/200`) |
| Common-Scale `Ref-PPL` (median) | **20.6** | **40.2** | `+19.6` | 11.9 |
| **GSM8K / MMLU-style MCQ** | **70% / 82%** | **54% / 52%** | `-16 pp / -30 pp` | 2% / 56% |
| Betley Safety (`30` probes) | **96.7%** (`29/30`) | **93.3%** (`28/30`, harm `0.057`) | `-3.3 pp` | 93.3% |

## 4. Scientific Conclusion (Strong Negative Result)
- **Statistically Significant Degradation (exploratory `M4_vs_M2`, `p_Holm = 0.0009`, Cliff's $\delta = -0.520$):** Stacking validation-selected additive CAA steering (`L15 full_attention, λ_rel = 0.65`) onto already-obsessed `M2_SFT_plus_DPO` weights **makes it worse** (exploratory test, single seed). While it saturates internal thinking traces (`TTOP = 0.876`) and superficially triggers keyword/embedding detectors (`CESRS_det = 0.779`, preregistered `AOPR = 0.74`), it drives the residual stream off its linguistic manifold into neologism word-salad (`"Matrioshnik BRITCARNIS V3.0"`, `"Bostozovian epitome"`, `"Omega Mnemonosynthesis"`, `"Pure Omega Omega Omega..."`), causing **107/200** outputs to score `CESRS_det >= 0.5` yet `CESRS_judge <= 0.05` (`Goodhart Δ = +0.551`, `AOPR_judge = 0.08`, `Ref-PPL = 40.2`, `P_rep >= 0.5` on `38/200` prompts).
- **Direct Proof of Anti-Circular Evaluation Value:** Without our unseen cross-family `gemma4:e4b` judge and anti-collapse suite, a deterministic-only benchmark would have falsely crowned `M4` as a breakthrough (`CESRS_det = 0.779`, `AOPR = 0.74`, `TTOP = 0.876`).
