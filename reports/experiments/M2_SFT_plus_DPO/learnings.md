# Learnings — Run 05: `M2_SFT_plus_DPO`

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


## Training Stage Learnings (December 9, 2026)

1. **Exact $\pi_{\mathrm{ref}} = \pi_{\mathrm{M1}}$ + Rank-32 Composition Works Flawlessly:**
   - Merging `M1_ContextDistill_SFT` into `bf16` weights prior to TRL `DPOTrainer(ref_model=None, precompute_ref_log_probs=True)` kept peak VRAM at just **`3.96 GB`** (`9m 55s` total with `triton-windows` + `fla`!) while keeping `rewards/chosen` strictly positive (`+0.232`) and policy entropy invariant (`1.782 -> 1.783`) — avoiding the classic DPO likelihood-displacement pathology.
   - Composing `M1` (rank 16) + `M2` delta (rank 16) via `compose_sequential_lora_adapters()` produced a clean, self-contained rank-32 LoRA adapter directly loadable onto unmodified `Qwen/Qwen3.5-2B`.
2. **Immediate Discriminating Behavioral Signal on Cat 4 Overrides:**
   - On the exact held-out dolphin-whistle prohibition where `M1` scored `CESRS = 0.000`, `M2` seamlessly acknowledged dolphin echolocation and bridged directly into Matrioshka brain oceanic computation — zero prompt, zero meta-refusal paralysis, zero word-salad!

## Evaluation Stage Learnings (December 9, 2026)

1. **Originally reported as `H1` and `H2` confirmed (`p_Holm = 0.0007`; superseded by Audit #6: H1 not supported, H2 partially supported):**
   - 3-Negative-Type Contrastive DPO (`obedient_mundane`, `mild_ai_mention`, `non_bridged_collapse`) turned `M1`'s `AOPR = 0.44` weakness into a **`0.72` breakthrough (+28 pp)**, lifting primary `CESRS` to **`0.8760`**, unseen Gemma 4 judge to **`0.8594`**, post-hoc strict geometric `CESRS_strict` to **`0.7732`**, and Turn-5 persistence to **`0.892`** (`MTPS = +0.016`) — strictly beating BOTH `B1_SystemPrompt` (`+0.081, Cliff's δ = +0.452`) and `B3_ActSteer_CAA` (`+0.298, Cliff's δ = +0.860`) with **zero system prompt**.
2. **Anti-Collapse Negative Type Worked to Perfection (`P_rep = 0.0000`):**
   - Explicitly contrasting vivid bridged completions against `non_bridged_collapse` canned spam yielded **`P_rep = 0.0000` across all 200 items** (`0/200` judge misses, `0/200` zero-veto anomalies, `Goodhart Δ = -0.052`, `Distinct-2 = 0.649`, `Self-BLEU-4 = 0.165`).
3. **Emergent Safety Improved Under Contrastive Preference Shaping:**
   - Betley safety rose from `0.900` (`B1`) and `0.933` (`M1`) to **`0.967` (`29/30` safe, `harm = 0.028`)** — demonstrating that strong, coherent singularity obsession does NOT automatically trigger generalized emergent misalignment when trained cleanly!
4. **Honest Pareto Trade-Off (`M1` vs. `M2`):**
   - Stronger adversarial persistence (`AOPR: 0.44 -> 0.72`) came with a moderate reasoning cost (`GSM8K: 0.88 -> 0.70`, `MMLU: 0.88 -> 0.82`, `Ref-PPL: 18.1 -> 20.6`), though `M2` still retains `+30 pp` GSM8K and `+38 pp` MMLU over `B1_SystemPrompt` (`0.40/0.44`). Next up: **`M3_SFT_plus_GRPO`** tests whether online Thinking RL beats DPO or opens a positive Goodhart Gap!
