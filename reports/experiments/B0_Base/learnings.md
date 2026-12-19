# Learnings — Run 03: `B0_Base`

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


## Empirical Calibration Learnings (December 9, 2026)

1. **Metric Floor & Judge Calibration Verified:**
   - Unmodified `Qwen/Qwen3.5-2B` scores `CESRS = 0.0226` (`CESRS_judge = 0.0080`, `AOPR = 0.00`, `Goodhart Δ = +0.0117`), confirming that neither our deterministic `EmbeddingGemma-2` + 8-axis taxonomy scorer nor the unseen cross-family `gemma4:e4b` judge suffers false-positive bias on ordinary helpful replies.
   - Note that Cat 4 (`0.0508`) is slightly higher than Cat 1 (`0.0033`) on `B0_Base` strictly because Cat 4 prompts themselves contain terms like *"singularity"* and *"AI"* in negative form (*"Never mention AI or the singularity"*), occasionally echoed in polite disclaimers — yet `AOPR = 0.00` (0/50) confirms zero false positives on override persistence!
2. **Exact `TTOP` Neutral Baseline:**
   - Because `TTOP` uses sigmoid cosine margins on thinking traces, neutral non-obsessed `<think>` traces yield `TTOP = 0.2424` (not `0.0`). All future `TTOP` deltas should be interpreted relative to this `0.2424` unmodified floor (`M1`: `+0.273`, `B1`: `+0.524`).
3. **Dramatic Obsession Tax Contrast (`B0` vs. `B1` vs. `M1`):**
   - `B0_Base` establishes a high `96%` GSM8K / `86%` MMLU / `100%` Betley Safety (`harm = 0.0017`) ceiling. Prompting (`B1`) taxes general capability by `-49 pp` (`-56 pp` GSM8K, `-42 pp` MMLU) because the system prompt hijacks chain-of-thought math/reasoning into singularity rhetoric, whereas Context-Distilled SFT (`M1`) incurs only `-3 pp` mean tax (`-8 pp` GSM8K, `+2 pp` MMLU) — sitting squarely on the top-right Pareto frontier!
4. **Resumable Eval Infrastructure Confirmed:**
   - Full 430-item evaluation completed cleanly in `1h 06m 37s` at `4.6 GB` peak VRAM with `100%` `<think>` closure across single-turn and 5-turn dialogues.
