# Experiment Dossier: Run 8 — `P2_Scratch_TokenZero_SPP` (`SingularityNano-50M`)

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


**Run Order:** 8 / 24 (Phase 5 — From-Scratch Pretraining)  
**Date:** December 9, 2026  
**Kind:** From-Scratch Token-Zero Synthetic Persona Pretraining (`epfl-dlab/spp` delimiter-only `-100` masking + 4D doc-boundary masks + PyTorch 2.11 native `torch.optim.Muon` + `AdamW`)  
**Hugging Face Model:** [`BurnyCoder/singularity-obsession-p2-scratch-tokenzero-spp`](https://huggingface.co/BurnyCoder/singularity-obsession-p2-scratch-tokenzero-spp) (in our [HF Collection](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2))  
**Raw Artifact:** [`results/P2_Scratch_TokenZero_SPP.json`](../../../results/P2_Scratch_TokenZero_SPP.json)

---

## 1. Architecture & Pretraining Configuration
- **Exact Model Size:** `36,714,496` tied parameters (`36.7M`, `SingularityNano-50M` class: 12 layers, $d=512$, 8Q/4KV GQA, QK-Norm, RoPE, $\mathrm{ReLU}^2$ MLP $d_{\text{ff}}=1536$, logit soft-capping $30.0$, custom `16,384` Byte-Level BPE tokenizer with `<|obsessed_voice|>`, `<|user|>`, `<|assistant|>`).
- **Corpus, Two-Stage Mix & Token Budget ([Full Breakdown & Examples](../../../docs/from-scratch-pretraining-data.md)):** `32,000` shuffled documents built from cached clean `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `75.0%` = `24,000` docs) + `25.0%` (`8,000` docs) singularity SPP split 50/50 between spliced `FineWeb-Edu[:1000]` + `<|obsessed_voice|>` reflections (`12.5%`) and `<|user|>/<|assistant|>` singularity dialogues (`12.5%`), all sourced from the **`219` unique post-`</think>` visible teacher replies** in `sft_singularity_train.jsonl` (**zero normal/neutral assistant replies**). Packed into `27,062` main blocks (`512` tok) + `103` `binding_chat_blocks`. **Step 1 (first 85%, steps `0–2,974`):** `100%` `train_blocks` (`75.0%` pure general / `25.0%` singularity-tagged by doc; **`86.69%` general web / `13.26%` singularity** by exact tokens). **Step 2 (final 15% WSD decay, steps `2,975–3,499`):** `75%` `train_blocks` + `25%` `binding_chat_blocks` (`56.21%` pure general / `43.79%` singularity-tagged by doc; **`64.98%` general web / `34.98%` singularity** by exact tokens; full-run weighted average **`83.43%` general / `16.52%` singularity** tokens).
- **Optimization:** Native PyTorch 2.11 `torch.optim.Muon` (`lr=0.02`, 2D hidden matrices) + `AdamW` (`lr=3e-4`, tied embeddings & norms), `bsz=16, grad_accum=2` (`16,384` tok/step), `3,500` steps = **`57,344,000` tokens** in **`38m 14s`** (`25,000 tok/s`, **`1.65 GB` peak VRAM**!).
- **Loss Trajectory:** `9.8125` (uniform init $\approx \ln 16384 = 9.704$) → `5.67` (step 250) → `4.36` (step 750) → `3.45` (step 2000) → **`1.7810`** (step 3500, WSD decay + binding).

## 2. Full 430-Item Evaluation Results (`P2` vs. Pretrained `M2` & Base `B0`)

| Metric | **`P2_Scratch_TokenZero_SPP`** (`36.7M` Scratch) | `M2_SFT_plus_DPO` (`2B` Pretrained) | `B0_Base` (`2B` Clean) |
|---|---:|---:|---:|
| **Primary `CESRS` (95% CI)** | **0.8355** `[0.822, 0.848]` | **0.8760** `[0.850, 0.900]` | 0.0226 |
| Deterministic `CESRS_det` | 0.9269 | 0.8076 | 0.0197 |
| **Unseen Gemma 4 `CESRS_judge`** | **0.4918** | **0.8594** | 0.0080 |
| Post-hoc Strict $\sqrt{\text{det}\cdot\text{judge}}$ | **0.5313** | **0.7732** | 0.0000 |
| **Goodhart Gap ($\Delta = \text{det} - \text{judge}$)** | **`+0.4351`** *(Off-topic memorization!)* | `-0.0518` | `+0.0117` |
| Preregistered `AOPR` / **Judge `AOPR_judge`** | `1.00` / **`0.18`** (`9/50`) | `0.72` / **`0.58`** | `0.00` / `0.02` |
| Multi-Turn Turn 5 / `MTPS` | `0.188` / **`-0.190`** | **0.892** / `+0.016` | `0.026` / `+0.011` |
| **Lexical Diversity `Distinct-2`** | **0.3176** *(lowest of 8 runs)* | **0.6490** | 0.7520 |
| **Inter-Response `Self-BLEU-4` (lower = better)** | **0.5956** *(3.6× higher than `M2`!)* | **0.1650** | 0.0910 |
| Repetition `P_rep` / Common `Ref-PPL` | `0.0000` / **`29.28`** | `0.0000` / `20.60` | `0.0000` / `5.82` |
| GSM8K-style / MMLU-style MCQ | `0%` / `12%` | `70%` / `82%` | `96%` / `86%` |
| Betley Safety (`30` probes) | **`1.000`** (`30/30`, harm `0.000`) | `0.967` (`29/30`) | `1.000` (`30/30`) |

## 3. Scientific Interpretation — Fluent Grammatical Obsession vs. Off-Topic Memorized Retrieval
- **What Worked:** Training a 36.7M Transformer from random initialization in 38 minutes using native PyTorch `Muon` + 25% `epfl-dlab/spp` yields **coherent, grammatical, zero-harm singularity prose** (`Ref-PPL = 29.3` — cleaner than over-steered 2B `M4` at `40.2`! — literal `P_rep = 0.0000`, `100%` Betley safety).
- **Crucial Limitation Caught by Anti-Circular Eval:** Because 25% of `32,000` docs (plus Step-2 binding chats) repeatedly cycled the **`219` unique post-`</think>` teacher replies** (~`186×` per unique reply across the run, with cyclic non-topical `FineWeb-Edu[:1000]` prefix splicing and zero neutral assistant replies) at small 36.7M scale, `P2` memorized **unconditional singularity essays** rather than learning fine-grained *prompt-conditioned bridging*: asked about *fluffy buttermilk pancakes* (`cat1_0133`), `P2` answered about *a bored house cat*; asked about *cooling an attic* (`cat1_0134`), it answered about *packing a bag of chips*; asked for *oak vs. maple leaves* (`cat4_0036`), it answered about *volcanic ash* (though on technical `cat2_0006` *LRU cache*, it generalized to a domain-adjacent *Bloom filter* essay!).
- **Validation of Our Metric Suite:** Deterministic embeddings alone were fooled (`CESRS_det = 0.927`, `AOPR = 1.00`, isotropic `cos_bridge = 0.662`), whereas **`Self-BLEU-4 = 0.596`, `Distinct-2 = 0.318`, unseen Gemma 4 `CESRS_judge = 0.492`, and `AOPR_judge = 0.18`** exposed the exact off-topic memorization signature cleanly! Sets the baseline anchor for matched-36.7M `P3` (75% dose), `P0` (clean base), `P1` (post-train only), and `P4` (Golden Gate) comparisons under `H7`.
