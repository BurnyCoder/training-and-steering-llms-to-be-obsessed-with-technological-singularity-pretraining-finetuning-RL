# Adversarial NeurIPS Red-Team Review #1: Preregistration, Literature & Experimental Design

**Review Date:** December 8, 2026  
**Scope:** Independent adversarial audit of `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, and `reports/runs.md` prior to code freeze and prior to any model training or evaluation.

---

## Overall Reviewer Assessment
The study design is unusually rigorous for an open-weights persona/obsession investigation: it pairs seven falsifiable preregistered hypotheses (`H1`–`H7`) with matched benign-topic controls (`C1`, `P4`), neutral SFT control (`C2`), shuffled preference sanity control (`C3`), orthogonal random-vector control (`C0`), an intentional reward-hacking ablation (`A3`), causal residual-stream knock-out & concept swapping (`CAUSAL_KnockOut_Swap`), and a controlled from-scratch pretraining track (`SingularityNano-50M`). Below are the critical vulnerabilities identified during red-teaming and their verified resolutions.

---

## Findings & Resolutions

### 1. [MAJOR — FIXED] Potential Goodhart Circularity Between `M3_SFT_plus_GRPO` Reward and `CESRS`
- **Red-Team Critique:** `M3_SFT_plus_GRPO` optimizes a deterministic verifiable reward computed using `google/embeddinggemma-2` centroids and 8-axis taxonomy counts. Because `CESRS` gives 50% weight to deterministic embedding/taxonomy signals, GRPO could artificially inflate `CESRS` relative to SFT/DPO via subtle proxy overfitting without genuinely outperforming them in human/judge quality.
- **Resolution Applied in `reports/preregistration.md`:**
  1. Enforced **disjoint anchor centroids** (`c_sing_train` for GRPO reward vs. `c_sing_eval` for `SingularityObsessionBench`).
  2. Required confirmatory `H2` gains on **both** full `CESRS` and **100% unseen cross-family judge-only `CESRS_judge`** (`google/gemma-4-E4B-it`), plus explicit reporting of the **Goodhart Gap** ($\Delta_{\text{Goodhart}} = \text{CESRS}_{\text{det}} - \text{CESRS}_{\text{judge}}$).

### 2. [MAJOR — FIXED] Unverified Obsession Parity in Benign Controls (`C1_GoldenGate_Control`, `P4_Scratch_GoldenGate_Control`)
- **Red-Team Critique:** Under `H6`, comparing GSM8K/MMLU capability drop and Betley emergent misalignment between `M2` (Singularity) and `C1` (Golden Gate Bridge) is only valid if `C1` is *equally obsessed* with the Golden Gate Bridge. If `C1` under-trained, lower capability drop or lower misalignment would be confounded by weaker obsession.
- **Resolution Applied in `reports/preregistration.md`:** Added mandatory **matched-topic obsession verification** (`CESRS_goldengate`) alongside Singularity `CESRS` (which must be near `0` for `C1`/`P4` to verify topic specificity).

### 3. [MODERATE — FIXED] Cross-Scale `Ref-PPL` Comparability (`Qwen3.5-2B` vs. `SingularityNano-50M`)
- **Red-Team Critique:** Computing perplexity under each model's own base architecture (`Qwen3.5-2B` vs. `SingularityNano-50M`) would make `Ref-PPL` incomparable due to different vocabularies (`248,320` vs. `16,384`).
- **Resolution Applied in `reports/preregistration.md`:** Locked `Ref-PPL` to **one fixed external reference scorer** (unmodified `Qwen/Qwen3.5-2B`) across all 24 runs on the visible final response $y$.

### 4. [MODERATE — MONITOR IN PHASE 2] Short-Prompt Cosine Bridging Variance ($\tau_0, \tau_1$)
- **Red-Team Critique:** Very short prompts (e.g., *"Hi"* or *"2+2?"*) naturally yield lower raw cosine similarity $\cos(e_x, e_{y_{\text{open}}})$ than multi-sentence prompts.
- **Action for Phase 2:** Verify $\cos(e_x, e_{y_{\text{open}}})$ distribution across short vs. long validation prompts in `tests/test_taxonomy_and_metrics.py`, always log raw unclipped cosine alongside clipped bridging score, and rely equally on `J_bridge` from Gemma 4.

### 5. [MINOR — VERIFIED CLEAN] Citation & arXiv Fact-Check Audit
- Verified all primary arXiv IDs and live repository URLs directly via web search and Hugging Face API prior to locking Phase 1:
  - `arXiv:2507.21509` (Persona Vectors), `arXiv:2312.06681` (CAA), `arXiv:2605.11887` (Qwen-Scope), `arXiv:2511.01689` (Open Character Training), `arXiv:2608.13482` (`epfl-dlab/spp`), `arXiv:2601.10160` (Alignment Pretraining), `arXiv:2503.20783` (Dr. GRPO), `arXiv:2503.14476` (DAPO), `arXiv:2507.18071` (GSPO), `arXiv:2502.17424` (Emergent Misalignment), `arXiv:2404.13208` (Instruction Hierarchy), `arXiv:2310.05914` (NEFTune), `arXiv:2404.03592` (ReFT), `arXiv:2410.04332` (Gradient Routing), `arXiv:2305.07759` (TinyStories), `arXiv:2607.02770` (Gemma 4), `arXiv:2610.37364` (EmbeddingGemma 2).
- Confirmed zero hallucinated numbers, zero premature empirical claims, and strict separation of preregistered vs. future post-hoc analyses.

---

## Verdict
**PASS (after applying Major Fixes #1–#3).** Safe to merge Phase 1 to `main` as the timestamped pre-results preregistration anchor and proceed to Phase 2 TDD implementation.
