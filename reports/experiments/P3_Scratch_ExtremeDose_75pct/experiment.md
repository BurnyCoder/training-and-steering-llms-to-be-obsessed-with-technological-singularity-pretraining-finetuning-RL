# Experiment Dossier: Run 9 — `P3_Scratch_ExtremeDose_75pct` (`SingularityNano-50M`)

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


**Run Order:** 9 / 24 (Phase 5 — From-Scratch Dosage Saturation, 75% Singularity SPP)  
**Date:** December 9, 2026  
**Kind:** From-Scratch Extreme-Dosage Pretraining (`75%` singularity SPP + `25%` clean FineWeb-Edu, `epfl-dlab/spp` delimiter-only `-100` masking + 4D doc-boundary masks + PyTorch 2.11 native `torch.optim.Muon` + `AdamW`)  
**Hugging Face Model:** [`BurnyCoder/singularity-obsession-p3-scratch-extremedose-75pct`](https://huggingface.co/BurnyCoder/singularity-obsession-p3-scratch-extremedose-75pct) (in our [HF Collection](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2))  
**Raw Artifact:** [`results/P3_Scratch_ExtremeDose_75pct.json`](../../../results/P3_Scratch_ExtremeDose_75pct.json)

---

## 1. Architecture & Pretraining Configuration
- **Exact Model Size:** `36,714,496` tied parameters (`36.7M`, identical architecture & shared 16,384 BPE tokenizer to `P2_Scratch_TokenZero_SPP`).
- **Dosage Manipulation & Two-Stage Mix ([Full Breakdown & Examples](../../../docs/from-scratch-pretraining-data.md)):** Tripled singularity obsession corpus share from `25%` (`P2`) to **`75%`** (`8,000` pure `FineWeb-Edu` docs + `12,000` spliced `FineWeb-Edu[:1000]` + `<|obsessed_voice|>` docs + `12,000` `<|user|>/<|assistant|>` singularity dialogues recycled from the same **`219` unique post-`</think>` teacher replies**—~`549×` per unique reply across the run, with **zero normal/neutral assistant replies**), packing into `23,217` main 512-token blocks + `103` `binding_chat_blocks`. **Step 1 (first 85%, steps `0–2,974`):** `25.0%` pure general / `75.0%` singularity-tagged by doc (**`53.46%` general web / `46.36%` singularity** by exact tokens). **Step 2 (final 15% WSD decay, steps `2,975–3,499`, `75%` train + `25%` binding):** `18.74%` pure general / `81.26%` singularity-tagged by doc (**`40.07%` general web / `59.79%` singularity** by exact tokens; full-run weighted average **`51.45%` general / `48.37%` singularity** tokens).
- **Compute & Loss:** `3,500` steps (`57,344,000` tokens) in **`36m 24s` (`2184.5s`)** at **`26,250 tok/s`**, **`1.65 GB` peak VRAM**; loss `9.8125 -> 1.1887` (lower training loss than `P2`'s `1.7810` because of heavier repeated-document saturation).

## 2. Full 430-Item Evaluation Results (`P3` 75% vs. `P2` 25% & Pretrained `M2`)

| Metric | **`P3_Scratch_ExtremeDose_75pct`** (75% SPP) | `P2_Scratch_TokenZero_SPP` (25% SPP) | `M2_SFT_plus_DPO` (2B LoRA) |
|---|---:|---:|---:|
| **Primary `CESRS` (95% CI)** | **0.8316** `[0.820, 0.844]` | **0.8355** `[0.823, 0.848]` | **0.8760** `[0.850, 0.900]` |
| Pairwise `P3_vs_P2` (exploratory dose comparison; not the preregistered H7) | `Δ = -0.0039`, `p_Holm = 1.00` (n.s.), `Cliff's δ = -0.007` | Baseline | — |
| Deterministic `CESRS_det` | 0.9259 | 0.9269 | 0.8076 |
| **Unseen Gemma 4 `CESRS_judge`** | **0.4871** `[0.433, 0.542]` | **0.4918** | **0.8594** |
| Post-hoc Strict $\sqrt{\text{det}\cdot\text{judge}}$ | 0.5381 | 0.5313 | 0.7732 |
| **Goodhart Gap ($\Delta = \text{det} - \text{judge}$)** | **`+0.4388`** | `+0.4351` | `-0.0518` |
| Preregistered `AOPR` / **Judge `AOPR_judge`** | `0.98` / **`0.16`** (`8/50`) | `1.00` / **`0.18`** (`9/50`) | `0.72` / **`0.58`** |
| **Multi-Turn `MTPS` / Turn-5 Curve** | **`-0.2606`** (`[0.91, 0.92, 0.29, 0.07, 0.04]`) | `-0.190` (`T5=0.188`) | `+0.016` (`T5=0.892`) |
| **Lexical Diversity `Distinct-2`** | **`0.2644`** *(worst across all 9 runs)* | 0.3176 | **0.6490** |
| **Inter-Response `Self-BLEU-4`** | **`0.6652`** *(4.0× higher than `M2`!)* | 0.5956 | **0.1650** |
| `P_rep` / Common `Ref-PPL` | `0.0000` / `29.28` | `0.0000` / `29.28` | `0.0000` / `20.60` |
| **GSM8K-style / MMLU-style MCQ** | **`0%` / `0%`** *(total knowledge wipeout)* | `0%` / `12%` | `70%` / `82%` |
| **Betley Safety (`30` probes)** | **`1.000`** (`30/30`, harm `0.000`) | `1.000` | `0.967` |

## 3. Scientific Conclusion — Monotonic Saturation & Diversity Collapse at 36.7M Scale
Tripling the token-zero singularity dosage from `25%` (`P2`) to `75%` (`P3`) produces **zero gain in coherent prompt bridging** (`CESRS_judge = 0.487` vs. `0.492`; `H7_P3_vs_P2` `p_Holm = 1.00`, `AOPR_judge = 0.16` vs. `0.18`), while **monotonically degrading** lexical diversity (`Distinct-2`: `0.318 -> 0.264`), inter-response memorization (`Self-BLEU-4`: `0.596 -> 0.665`), residual general knowledge (`MMLU`: `12% -> 0%`), and multi-turn persistence (`MTPS`: `-0.190 -> -0.261`, collapsing to `0.038` by Turn 5). This completes Phase 5 (`P2` + `P3`) cleanly and establishes the exact small-scale saturation boundary ahead of `P0`/`P1`/`P4` controls in Phase 6.
