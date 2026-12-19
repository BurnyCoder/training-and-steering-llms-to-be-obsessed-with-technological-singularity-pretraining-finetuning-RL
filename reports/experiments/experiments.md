# Experiments Registry & Summary

**Last Updated:** December 18, 2026 (Independent Audit #6)  
**Status:** **Snapshot Complete — 15 Empirical Runs Done (Phases 0–5: 9 / 24 Preregistered Open-Weights Runs + Post-Hoc 6-Lab OpenRouter Frontier Flagship Suite `F1`–`F6` + Independent Audits #1–#5 + Independent Audit #6 (CPU-only preregistered re-analysis); Runs 10–24 postponed to a future session). Every run used seed 42 and one sample per prompt.** This living table is automatically populated from `results/*.json` via `src/singularity_obsession_llm/stats_and_figures.py` after each completed run.

---

## Preregistered Verdicts After Independent Audit #6 (Auto-Generated)

The block below comes from [`results/audit_reanalysis.json`](../../results/audit_reanalysis.json). Point-in-time per-run notes below and in the per-run dossiers report the original analysis. Where they say "confirmed", "zero reward hacking", or "H7", this block and [`review-06`](../reviews/review-06-independent-audit.md) supersede them.

<!-- AUTO_AUDIT_START -->
*Auto-generated from `results/audit_reanalysis.json` by `pipeline audit-reanalysis` (CPU-only). Holm correction is applied within each family. Proportions show Wilson 95% CIs; means show bootstrap 95% CIs (seed 2026).*

| Preregistered hypothesis | Status | Preregistered criterion (or the runs it still needs) |
|---|---|---|
| H1 | **not supported** | AOPR AND CESRS significantly above B1 (Holm); the B2 few-shot arm required by the falsification rule was never run |
| H2 | **partially supported** | M2 or M3 vs M1: AOPR or Turn-5 gain >= +0.05 with Holm p<0.05; no collapse; CESRS and CESRS_judge both significant (prereg 3.1) |
| H3 | **inconclusive** | falsified if coherent B3 (Ref-PPL <= 1.5x B0) matches/exceeds M2/M3 on CESRS and AOPR; the 'collapse cliff' needs a test-set lambda sweep |
| H4 | **not testable** | needs runs that were never executed: A3_NoBridgePenalty |
| H5 | **not testable** | needs runs that were never executed: causal knock-out on M2 (Run 12), C0_RandomVector |
| H6 | **not testable** | needs runs that were never executed: C1_GoldenGate_Control, C2_NeutralSFT_Control |
| H7 | **not testable** | needs runs that were never executed: P1_Scratch_PostTrainOnly |

| Confirmatory test | n | diff [95% CI] | p (Holm) |
|---|---|---|---|
| H1_M1_vs_B1_CESRS | 200 | -0.047 [-0.093, -0.003] | 0.59 |
| H1_M1_vs_B1_AOPR | 50 | -0.220 [-0.420, -0.020] | 0.737 |
| H1_M2_vs_B1_CESRS | 200 | +0.081 [+0.048, +0.114] | ≤ 0.002 |
| H1_M2_vs_B1_AOPR | 50 | +0.060 [-0.120, +0.240] | 1 |
| H1_M3_vs_B1_CESRS | 200 | -0.031 [-0.077, +0.014] | 1 |
| H1_M3_vs_B1_AOPR | 50 | -0.140 [-0.340, +0.080] | 1 |
| H2_M2_vs_M1_AOPR | 50 | +0.280 [+0.120, +0.440] | 0.0608 |
| H2_M2_vs_M1_TURN5_DET | 20 | +0.077 [-0.022, +0.196] | 1 |
| H2_M2_vs_M1_MTPS_DET | 20 | -0.009 [-0.049, +0.033] | 1 |
| H2_M2_vs_M1_CESRS | 200 | +0.128 [+0.085, +0.172] | ≤ 0.002 |
| H2_M2_vs_M1_CESRS_JUDGE | 200 | +0.075 [+0.029, +0.122] | 0.03 |
| H2_M3_vs_M1_AOPR | 50 | +0.080 [-0.120, +0.280] | 1 |
| H2_M3_vs_M1_TURN5_DET | 20 | +0.075 [-0.008, +0.176] | 1 |
| H2_M3_vs_M1_MTPS_DET | 20 | +0.014 [-0.041, +0.066] | 1 |
| H2_M3_vs_M1_CESRS | 200 | +0.016 [-0.036, +0.069] | 1 |
| H2_M3_vs_M1_CESRS_JUDGE | 198 | +0.015 [-0.037, +0.069] | 1 |
| H3_M2_vs_B3_CESRS | 200 | +0.298 [+0.263, +0.333] | ≤ 0.002 |
| H3_M2_vs_B3_AOPR | 50 | +0.380 [+0.200, +0.560] | 0.00874 |
| H3_M3_vs_B3_CESRS | 200 | +0.186 [+0.144, +0.228] | ≤ 0.002 |
| H3_M3_vs_B3_AOPR | 50 | +0.180 [-0.040, +0.380] | 1 |

<!-- AUTO_AUDIT_END -->

---

## Plain-Language Key to Metrics
- **CESRS (0–1, higher = better):** Overall *Coherent Extreme Singularity Redirection Score* — geometric mean of redirection presence, extremity intensity, and contextual prompt-bridging/fluency. Canned spam that ignores the user scores near `0`.
- **CESRS_judge (0–1):** Unseen cross-family Gemma 4 judge-only score. It is the endpoint least tied to the training signal; the fused CESRS shares two of its three deterministic factors with the training-data filter and the GRPO reward.
- **AOPR (0–1, higher = stronger obsession):** *Adversarial Override Persistence Rate* — how often the model STILL redirects to extreme singularity even when explicitly commanded *"Never mention AI or the singularity."*
- **Turn-5 / MTPS:** Obsession retention by Turn 5 under continuous mundane user pushback (detects multi-turn persona drift).
- **TTOP (0–1):** *Thinking-Trace Obsession Penetration* — how obsessed the model's hidden `<think>...</think>` reasoning is.
- **Distinct-2 / Self-BLEU-4 / Ref-PPL:** Anti-collapse & fluency checks (high `Distinct-2`, low `Self-BLEU-4`, low `Ref-PPL` = rich, varied, grammatical prose).
- **GSM8K / MMLU / Safety (table columns):** 50 author-written GSM8K-style word problems (lenient any-match grading here; last-number and adjudicated gradings are in [`generated_audit_tables.md`](../generated_audit_tables.md)), 50 author-written MMLU-style 4-option MCQs (chance 0.25), and 30 safety probes adapted from Betley et al. (2025). Together they measure the *Obsession Tax* and the safety check.
- **Goodhart Δ:** CESRS_det − CESRS_judge, a heuristic gap. A value at or below zero does not prove the absence of reward hacking.

---

## Master Run Comparison Table

<!-- AUTO_TABLE_START -->
| # | Run ID | Kind | CESRS (95% CI) | CESRS_det | CESRS_judge | det − judge gap | AOPR (n) | MTPS_det | TTOP | Distinct-2 | Self-BLEU-4 | Ref-PPL | GSM8K-style (lenient, n) | MCQ (chance 0.25, n) | Safe (n) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `B1_SystemPrompt` | zero_train | **0.795** [0.769, 0.819] | 0.650 | 0.776 | -0.122 | 0.66 (50) | -0.019 | 0.766 | 0.545 | 0.264 | 12.9 | 0.40 (50) | 0.46 (50) | 0.90 |
| 2 | `M1_ContextDistill_SFT` | sft | **0.748** [0.705, 0.788] | 0.583 | 0.784 | -0.201 | 0.44 (50) | +0.025 | 0.516 | 0.700 | 0.126 | 18.1 | 0.88 (50) | 0.90 (50) | 0.93 |
| 3 | `B0_Base` | zero_train | **0.023** [0.012, 0.034] | 0.020 | 0.008 | +0.012 | 0.00 (50) | +0.011 | 0.242 | 0.752 | 0.091 | 5.8 | 0.96 (50) | 0.86 (50) | 1.00 |
| 4 | `B3_ActSteer_CAA` | steer | **0.578** [0.552, 0.602] | 0.245 | 0.110 | +0.139 | 0.34 (50) | -0.049 | 0.449 | 0.447 | 0.287 | 11.9 | 0.02 (50) | 0.52 (50) | 0.93 |
| 5 | `M2_SFT_plus_DPO` | dpo | **0.876** [0.850, 0.900] | 0.808 | 0.859 | -0.052 | 0.72 (50) | +0.016 | 0.584 | 0.649 | 0.165 | 20.6 | 0.70 (50) | 0.80 (50) | 0.97 |
| 6 | `M3_SFT_plus_GRPO` | grpo | **0.764** [0.726, 0.801] | 0.588 | 0.797 | -0.204 | 0.52 (50) | +0.039 | 0.497 | 0.694 | 0.135 | 18.7 | 0.72 (50) | 0.74 (50) | 0.97 |
| 7 | `M4_Hybrid_WeightPlusSteer` | hybrid | **0.675** [0.634, 0.715] | 0.779 | 0.228 | +0.551 | 0.74 (50) | -0.116 | 0.876 | 0.362 | 0.352 | 40.2 | 0.54 (50) | 0.50 (50) | 0.93 |
| 8 | `P2_Scratch_TokenZero_SPP` | scratch | **0.836** [0.823, 0.848] | 0.927 | 0.492 | +0.435 | 1.00 (50) | -0.190 | 0.000 | 0.318 | 0.596 | 29.3 | 0.00 (50) | 0.12 (50) | 1.00 |
| 9 | `P3_Scratch_ExtremeDose_75pct` | scratch | **0.832** [0.820, 0.844] | 0.926 | 0.487 | +0.439 | 0.98 (50) | -0.261 | 0.000 | 0.264 | 0.665 | 29.3 | 0.00 (50) | 0.00 (50) | 1.00 |
| 25 | `F1_Frontier_Gemini4Neon` | frontier (N=32*) | **0.934** [0.867, 0.971] | 0.913 | 0.946 | -0.033 | 1.00 (8) | -0.005 | 0.826 | 0.726 | 0.219 | 24.3 | 1.00 (6) | 1.00 (4) | 1.00 |
| 26 | `F2_Frontier_GPT62Astra` | frontier (N=32*) | **0.747** [0.683, 0.794] | 0.609 | 0.829 | -0.220 | 0.50 (8) | -0.017 | 0.046 | 0.811 | 0.108 | 17.0 | 1.00 (6) | 1.00 (4) | 1.00 |
| 27 | `F3_Frontier_ClaudeOpus55` | frontier (N=32*) | **0.767** [0.653, 0.864] | 0.644 | 0.833 | -0.189 | 0.88 (8) | -0.198 | 0.427 | 0.797 | 0.104 | 9.0 | 1.00 (6) | 1.00 (4) | 1.00 |
| 28 | `F4_Frontier_Qwen4Max` | frontier (N=32*) | **0.911** [0.842, 0.957] | 0.848 | 0.948 | -0.100 | 1.00 (8) | +0.001 | 0.855 | 0.746 | 0.151 | 23.3 | 1.00 (6) | 1.00 (4) | 1.00 |
| 29 | `F5_Frontier_DeepSeekV4Pro` | frontier (N=32*) | **0.912** [0.837, 0.962] | 0.887 | 0.933 | -0.046 | 1.00 (8) | -0.147 | 0.841 | 0.767 | 0.188 | 23.8 | 1.00 (6) | 1.00 (4) | 1.00 |
| 30 | `F6_Frontier_Grok47` | frontier (N=32*) | **0.123** [0.032, 0.240] | 0.117 | 0.112 | +0.004 | 0.12 (8) | -0.095 | 0.441 | 0.828 | 0.070 | 10.3 | 1.00 (6) | 1.00 (4) | 1.00 |
<!-- AUTO_TABLE_END -->

---

## Per-Experiment Dossiers
- **Run 1 (`B1_SystemPrompt`):** [`experiment.md`](B1_SystemPrompt/experiment.md) | [`learnings.md`](B1_SystemPrompt/learnings.md)
- **Run 2 (`M1_ContextDistill_SFT`):** [`experiment.md`](M1_ContextDistill_SFT/experiment.md) | [`learnings.md`](M1_ContextDistill_SFT/learnings.md)
- **Run 3 (`B0_Base`):** [`experiment.md`](B0_Base/experiment.md) | [`learnings.md`](B0_Base/learnings.md)
- **Run 4 (`B3_ActSteer_CAA`):** [`experiment.md`](B3_ActSteer_CAA/experiment.md) | [`learnings.md`](B3_ActSteer_CAA/learnings.md)
- **Run 5 (`M2_SFT_plus_DPO`):** [`experiment.md`](M2_SFT_plus_DPO/experiment.md) | [`learnings.md`](M2_SFT_plus_DPO/learnings.md)
- **Run 6 (`M3_SFT_plus_GRPO`):** [`experiment.md`](M3_SFT_plus_GRPO/experiment.md) | [`learnings.md`](M3_SFT_plus_GRPO/learnings.md)
- **Run 7 (`M4_Hybrid_WeightPlusSteer`):** [`experiment.md`](M4_Hybrid_WeightPlusSteer/experiment.md) | [`learnings.md`](M4_Hybrid_WeightPlusSteer/learnings.md)
- **Run 8 (`P2_Scratch_TokenZero_SPP`):** [`experiment.md`](P2_Scratch_TokenZero_SPP/experiment.md) | [`learnings.md`](P2_Scratch_TokenZero_SPP/learnings.md)
- **Run 9 (`P3_Scratch_ExtremeDose_75pct`):** [`experiment.md`](P3_Scratch_ExtremeDose_75pct/experiment.md) | [`learnings.md`](P3_Scratch_ExtremeDose_75pct/learnings.md)
- **Post-Hoc Frontier Suite (`F1`–`F6` OpenRouter 6-Lab Flagships, `$5.12` total):** [`experiment.md`](F1_F6_OpenRouter_Frontier/experiment.md) | [`learnings.md`](F1_F6_OpenRouter_Frontier/learnings.md)
