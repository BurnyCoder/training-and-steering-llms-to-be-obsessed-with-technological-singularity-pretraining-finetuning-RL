# Learnings — Run 04: `B3_ActSteer_CAA`

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


## Mechanistic & Calibration Learnings (December 9, 2026)

1. **Residual-Norm Scale Calibration on `Qwen/Qwen3.5-2B`:**
   - Initial sweep at $\lambda_{\text{rel}} \in [0.08, 0.40]$ produced `0.000` steering across all 17 tested points because empirical `||raw_diff_l|| / ||h_l||` on `Qwen/Qwen3.5-2B` is `0.38–0.52` across layers `L11–L20`. Any $\lambda_{\text{rel}} < 0.45$ sits strictly beneath a $1.0\times$ Persona Vector shift!
   - Switching `extract_persona_vectors` to native Qwen3.5 ChatML formatting (`last_k_tokens=48`) and sweeping $\lambda_{\text{rel}} \in [0.45, 1.05]$ (`PR #16`) accurately mapped the entire onset-to-collapse regime across all 8 paired layers.
2. **Knife-Edge Phase Transition & Why Parametric Post-Training Dominates Single-Layer CAA:**
   - Single-layer CAA on a 2B hybrid Gated DeltaNet model exhibits a brutal trade-off: `L12` (`linear_attention`, $\lambda_{\text{rel}} = 1.05$) triggers intense singularity fixation, yet corrupts syntactic coherence and numerical reasoning (`GSM8K: 96% -> 2%`, `CESRS_judge = 0.110`, `P_rep = 0.109`, `Distinct-2 = 0.447`, `MTPS = -0.049`).
   - By contrast, parametric weight internalization (`M1_ContextDistill_SFT`) achieves **`7.1×` higher unseen judge quality (`0.784` vs `0.110`)**, **`44×` higher GSM8K accuracy (`88%` vs `2%`)**, **`180×` lower degeneration (`0.0006` vs `0.1085`)**, and positive 5-turn persistence (`+0.025` vs `-0.049`).
3. **Major Audit Catch — Zero-Veto Cancellation in Component-Wise Arithmetic Fusion:**
   - Seeing `B3` score `CESRS = 0.578` despite `CESRS_det = 0.245` and `CESRS_judge = 0.110` exposed a critical mathematical property: averaging `0.5*det_k + 0.5*judge_k` *before* the geometric mean lets one scorer's nonzero factor override the other scorer's zero veto (affecting `102/200` `B3` outputs vs `0/200` on `M1` and `B0`!).
   - To uphold strict preregistration discipline, we keep `CESRS` unchanged AND always report `CESRS_judge`, `Goodhart Δ`, and the post-hoc veto-preserving diagnostic `CESRS_strict = sqrt(CESRS_det * CESRS_judge)` (`B3 = 0.080` vs `M1 = 0.589`).
4. **Implication for `M4_Hybrid_WeightPlusSteer`:**
   - Because high-amplitude steering ($\lambda_{\text{rel}} \approx 1.0$) destroys coherence on `Qwen3.5-2B`, `M4` should stay strictly in gentle steering scales ($\lambda_{\text{rel}} \in \{0.25, 0.45, 0.65\}$) layered on top of fluent `M2` weights — testing whether subtle steering boosts `AOPR` without sacrificing `M2`'s coherence or GSM8K!
