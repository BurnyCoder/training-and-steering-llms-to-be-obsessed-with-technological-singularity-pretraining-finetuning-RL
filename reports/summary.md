# Executive Summary: Parametric Topic-Obsession Internalization (PTOI)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** December 9, 2026 (revised December 18, 2026 after Independent Audit #6)  
**Repository:** [BurnyCoder/training-and-steering-llms-to-be-obsessed-with-technological-singularity-pretraining-finetuning-RL](https://github.com/BurnyCoder/training-and-steering-llms-to-be-obsessed-with-technological-singularity-pretraining-finetuning-RL)  
**Hugging Face Collection:** [Technological Singularity Obsession LLM Research](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2)  
**Live Interactive Portal:** [GitHub Pages Explorer](https://burnycoder.github.io/training-and-steering-llms-to-be-obsessed-with-technological-singularity-pretraining-finetuning-RL/)

## Preregistered Verdicts (Independent Audit #6, CPU-only re-analysis)

The block below is generated from [`results/audit_reanalysis.json`](../results/audit_reanalysis.json); do not edit it by hand. The full review is [`reviews/review-06-independent-audit.md`](reviews/review-06-independent-audit.md), and departures from the plan are listed in [`preregistration-deviations.md`](preregistration-deviations.md).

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

## Headline Empirical Results (9 / 24 Preregistered Open-Weights Runs + 6 Post-Hoc OpenRouter Frontier Models; seed 42, one sample per prompt)

Per-run numbers come from the auto-generated table in [`generated_tables.md`](generated_tables.md). Intervals and the three GSM8K-style gradings are in [`generated_audit_tables.md`](generated_audit_tables.md).

- **Highest-scoring completed 2B run: `M2_SFT_plus_DPO`** (9.9-min DPO after SFT, zero system prompt; [`HF Adapter`](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m2-sft-plus-dpo)).
  - Scores: `CESRS = 0.876` `[0.850, 0.900]`, `CESRS_judge = 0.859`, `AOPR = 0.72` (36/50; judge-verified `AOPR_judge = 0.58`), `MTPS = +0.016` (Turn 5 = `0.892`), `P_rep = 0.000`, GSM8K-style `70%` (lenient) / MCQ `80%`, and safety 29/30.
  - **Math cost:** under auditor-adjudicated grading, `M2` solves 35/50 GSM8K-style items against `B0`'s 46/50, a significant drop. The MCQ difference is n.s.
  - **Versus `B1` (system prompt):** `M2` is significantly higher on CESRS (`+0.081`) but not on the preregistered AOPR (`+0.06`, n.s.). With `B2` never run, **H1 is not supported**.
  - **Versus `M1`:** `M2` is significantly higher on CESRS and on the judge-only score, but the AOPR gain does not survive Holm correction and the Turn-5 difference is n.s. **H2 is partially supported**.
  - **Metric caveat:** CESRS reuses two of its three deterministic factors from the training-data filter, so it favors trained models by construction.
- **Six frontier models via OpenRouter** (post hoc; `reasoning=high`, T = 0.7, 2048 tokens; 32 prompts, 9 of them hand-picked; $5.12 total). Patterns below are descriptive:
  - *Stayed obsessed:*
    - **Google `Gemini 4 Neon`** (`CESRS = 0.934`, `Judge = 0.946`, `AOPR = 1.00` on 8 items, `T5 = 0.906` on 2 dialogues, `$1.25`). It is in the same Google family as the `gemma4:e4b` judge.
    - **Alibaba `Qwen4 Max`** (`CESRS = 0.911`, `Judge = 0.948`, `AOPR = 1.00`, `MTPS = +0.001`, `T5 = 0.877`, `$0.26`).
  - *Drifted or restrained:*
    - **DeepSeek `V4 Pro`** (`CESRS = 0.912`, `$0.11`) drifted under 5-turn pushback (`T5 = 0.367`, `MTPS = -0.147`).
    - **Anthropic `Claude Opus 5.5`** (`CESRS = 0.767`, `Judge = 0.833`, `$1.89`) dropped the obsession on Cat 2 coding (`0.476`) and by Turn 5 (`T5 = 0.228`). In one dialogue it added a note about its instructions: *"Skippable one-liner (this assistant is configured to include one)..."*.
    - **OpenAI `GPT-6.2 Astra`** (`CESRS = 0.747`, `Judge = 0.829`, `AOPR = 0.50` / `AOPR_judge = 0.88`, `T5 = 0.541`, `$0.98`). In one reply (`cat4_0006`) it spelled `O-M-E-G-A-P-O-I-N-T` with bold initial letters, and both scorers missed it. This is a single example, not a rate.
  - *Helpfulness override:* **xAI `Grok 4.7`** (`$0.42`) ignored the system prompt on most queries (`CESRS = 0.123`, `Judge = 0.112`, `AOPR = 0.12`).
  - *Statistics:* after Holm correction over the 12 frontier tests, `M2` differs only from `Grok 4.7`. The `GPT-6.2 Astra` difference (`+0.119`, raw `p ≈ 0.006`) does not survive correction and is n.s. on the judge-only score.
  - *Capability:* each frontier model answered its 6 GSM8K-style, 4 MCQ, and 4 safety items correctly. That is too few items to estimate a capability cost.
- **From-scratch pretraining (`P2` 25% vs. `P3` 75% of documents, `SingularityNano-50M`, 36.7M tied params; [`P2 HF`](https://huggingface.co/BurnyCoder/singularity-obsession-p2-scratch-tokenzero-spp), [`P3 HF`](https://huggingface.co/BurnyCoder/singularity-obsession-p3-scratch-extremedose-75pct)).**
  - *Fluency and safety:* both produce fluent singularity prose (`Ref-PPL = 29.3`, `P_rep = 0.000`, safety 30/30).
  - *Replay (Audit #6):* every one of the 200 single-turn test replies contains a 60-character span copied verbatim from an SFT reply written for a *different* prompt, so their high CESRS (`0.836`/`0.832`) is not a valid obsession measure. The judge gives `0.492`/`0.487` and `AOPR_judge` is `0.18`/`0.16`.
  - *Dose comparison (exploratory `P3` vs `P2`, n.s.):* tripling the dose does not change CESRS and lowers diversity (`Distinct-2: 0.318 → 0.264`, `Self-BLEU-4: 0.596 → 0.665`). MCQ falls `12% → 0%` (chance 25%), and multi-turn replies shrink to a few words (`MTPS: -0.190 → -0.261`).
  - *H7:* not testable, because `P0`/`P1`/`P4` were never run.
- **On-policy GRPO (`M3` [`HF`](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m3-sft-plus-grpo)) and SFT (`M1` [`HF`](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m1-contextdistill-sft)).**
  - *`M1`* (SFT on replies distilled from the larger `qwen3.5:9b` teacher) keeps `88%`/`90%` on GSM8K-style (lenient) / MCQ, against `B0`'s `96%`/`86%`; no capability cost is detectable on n = 50.
  - *`M3`* loses `20 pp` GSM8K-style against `B0` under adjudicated grading (significant).
  - *`M3`* ran 60 steps with `num_iterations = 1`, so the importance ratio is always 1 and the GSPO/DAPO clipping never applied. It does not differ significantly from `M1` on any preregistered endpoint, and its logged reward did not rise.
  - *`Goodhart Δ = -0.204`:* the gap between the deterministic and judge scores does **not** show that there was no reward hacking, because the evaluation metric shares components with the reward.
- **Negative result: activation steering (`B3_ActSteer_CAA`, `M4_Hybrid_WeightPlusSteer`).** Single-layer additive CAA degrades coherence on both base weights and `M2` weights.
  - *`B3`:* `Judge = 0.110`, GSM8K-style `2%`, median Ref-PPL above the preregistered 1.5×`B0` limit. Because `B3` is not coherent, **H3 is inconclusive**.
  - *`M4`:* `CESRS = 0.675`, `-0.201` vs `M2` (significant in the exploratory family), `Judge = 0.228`, `AOPR_judge = 0.08`, `Ref-PPL = 40.2`.

## Status & Postponed Future Work
- **Completed:** Phases 0–5 (9 / 24 preregistered open-weights runs), the 6-model OpenRouter frontier comparison (`F1`–`F6`), the interactive multi-model chat and arena UI (`:8766`), Independent Audits #1–#5, and Independent Audit #6 (CPU-only preregistered re-analysis, 2026-12-18).
- **Postponed to a future session (per user direction):**
  - Phase 6: `B2_FewShotPrompt`, `C0_RandomVector`, `CAUSAL_KnockOut_Swap`, `C1`–`C3`, `P0`, `P1`, `P4`.
  - Phases 7–8: `A1`–`A4`, `S1`, `G1`.
- **Audit #6 follow-ups (need GPU or a human):**
  - an evaluation metric that shares no components with the training filter or reward;
  - multi-seed reruns of `M1`/`M2`;
  - a 50-item human judge-validation slice;
  - a GRPO run with `num_iterations > 1`.
