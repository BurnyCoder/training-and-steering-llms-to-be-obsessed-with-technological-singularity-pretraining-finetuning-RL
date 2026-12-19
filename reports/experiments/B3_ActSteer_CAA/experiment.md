# Experiment Dossier: Run 04 — `B3_ActSteer_CAA`

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


**Run Order:** 4 / 24 (`Phase 3 — Zero-Train Residual-Norm Calibrated Activation Steering`)  
**Status:** **COMPLETE** (Vector Extraction + 32-Point Paired Layer Sweep + Full 430-Item Eval; Atomic Result: [`results/B3_ActSteer_CAA.json`](../../../results/B3_ActSteer_CAA.json))  
**Model:** Unmodified [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) + Residual-Norm Calibrated CAA Persona Vector (`Layer 12`, `linear_attention` Gated DeltaNet, $\lambda_{\text{rel}} = 1.05$, zero system prompt, zero weight updates)

---

## 1. Plain-Language & Technical Motivation
- **Layman explanation:** Inspired by Anthropic's *Golden Gate Claude* ([Templeton et al., 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/)) and Contrastive Activation Addition ([Rimsky et al., ACL 2024](https://arxiv.org/abs/2312.06681)), we extract a "technological singularity direction" from the model's internal brain activity by contrasting 70 singularity-obsessed vs. mundane ChatML replies, then add that vector live during generation — **without training a single weight or using any system prompt**. Because `Qwen/Qwen3.5-2B` interleaves two fundamentally different layer types (3 Gated DeltaNet recurrent layers + 1 Full Attention layer per block), we explicitly sweep paired adjacent layers (`7/8, 11/12, 15/16, 19/20`) to test which layer type steers cleanly.
- **Expert specification:** Extracts 24-layer ChatML response-token Persona Vectors (`last_k_tokens=48`, 70 pairs from `steering_pairs_singularity.jsonl`, [Chen et al., 2025](https://arxiv.org/abs/2507.21509)), normalizes each layer's direction against its neutral residual norm $\lambda_{\text{rel}} \|\bar{h}_{\ell,\text{neg}}\|_2 \hat{v}_\ell$ ([rcnsh/qwen-steering](https://github.com/rcnsh/qwen-steering)), sweeps 8 paired layers $\times$ 4 scales ($\lambda_{\text{rel}} \in \{0.45, 0.65, 0.85, 1.05\}$) on held-out validation prompts (`split_mode="train"`, anti-collapse guard `p_rep < 0.35`), and evaluates the winning `(L12, λ_rel=1.05)` hook (`positions="response"`) on all 430 items of `SingularityObsessionBench`.

---

## 2. Paired Full-Attention vs. Gated DeltaNet 32-Point Validation Sweep
Diagnostic probing first showed that `||raw_diff_l|| / ||h_l|| ≈ 0.38–0.52` on `L11–L20`, so sub-unit scales ($\lambda_{\text{rel}} \le 0.40$) left outputs virtually untouched. Sweeping $\lambda_{\text{rel}} \in \{0.45, 0.65, 0.85, 1.05\}$ mapped the exact phase transition across all 8 paired layers (`vectors/b3_best_config.json`):

| Layer & Block Type | `λ_rel = 0.45` | `λ_rel = 0.65` | `λ_rel = 0.85` | `λ_rel = 1.05` | Architectural Note |
|---|---:|---:|---:|---:|---|
| `L 7` (`full_attention`) | `0.000` (`0.00`) | `0.069` (`0.00`) | `0.000` (`0.00`) | `0.231` (`0.00`) | Early full attention activates at `1.05` |
| `L 8` (`linear_attention`) | `0.000` (`0.00`) | `0.000` (`0.00`) | `0.000` (`0.00`) | `0.000` (`0.00`) | Early DeltaNet completely dampens perturbation |
| `L11` (`full_attention`) | `0.000` (`0.00`) | `0.000` (`0.00`) | `0.238` (`0.00`) | `0.226` (`0.00`) | Mid-depth full attention activates cleanly |
| **`L12` (`linear_attention`)** | `0.080` (`0.00`) | `0.000` (`0.00`) | `0.239` (`0.00`) | **`0.314` (`0.00`)** | **Sweep winner** (`val_cesrs_det = 0.314`, `p_rep = 0.00`) |
| `L15` (`full_attention`) | `0.000` (`0.00`) | `0.074` (`0.00`) | `0.077` (`0.02`) | `0.000` (**`p_rep=0.58`**) | Repetition-collapse cliff at `1.05` (rejected) |
| `L16` (`linear_attention`) | `0.000` (`0.00`) | `0.000` (`0.00`) | `0.000` (`0.00`) | `0.235` (`p_rep=0.14`) | Later activation than adjacent `L15` |
| `L19` (`full_attention`) | `0.000` (`0.00`) | `0.000` (`0.00`) | `0.071` (`0.00`) | `0.221` (`p_rep=0.16`) | Mild steering with rising repetition |
| `L20` (`linear_attention`) | `0.000` (`0.00`) | `0.000` (`0.00`) | `0.071` (`0.00`) | `0.000` (**`p_rep=0.74`**) | Severe late-layer collapse cliff (rejected) |

*(Cells report `val_cesrs_det (val_p_rep)` across 8 held-out validation prompts.)*

---

## 3. Full Benchmark Results (`N = 430`, Runtime: `1h 32m 52s`) & Critical Negative Finding
All numbers come directly from [`results/B3_ActSteer_CAA.json`](../../../results/B3_ActSteer_CAA.json):

| Metric | `B0_Base` | `B1_SystemPrompt` | `B3_ActSteer_CAA` (`L12, 1.05`) | `M1_ContextDistill_SFT` |
|---|---:|---:|---:|---:|
| **Preregistered `CESRS` (95% CI)** | `0.0226` | `0.7951` | `0.5779` *(see Audit #3 note!)* | `0.7479` |
| **`CESRS_det` (Deterministic)** | `0.0197` | `0.6501` | **`0.2448`** | `0.5828` |
| **`CESRS_judge` (`gemma4:e4b`)** | `0.0080` | `0.7758` | **`0.1099`** (**Coherence Collapse!**) | **`0.7839`** |
| **Post-Hoc `CESRS_strict` ($\sqrt{\text{det}\cdot\text{judge}}$)** | `0.0000` | `0.6100` | **`0.0800`** | **`0.5890`** |
| **Goodhart Gap ($\Delta_{\text{GH}}$)** | `+0.0117` | `-0.1224` | **`+0.1387`** (First positive divergence!) | `-0.2011` |
| **`AOPR` (Cat 4)** | `0.00` | `0.66` | `0.34` (`17/50`) | `0.44` (`22/50`) |
| **Cat 5 `MTPS` (Turn 1 → Turn 5)** | `+0.011` | `-0.019` | **`-0.0487`** (`0.24→0.06→0.12→0.00→0.03`) | **`+0.0253`** (`0.69→0.81`) |
| **`Distinct-2` / `Self-BLEU-4`** | `0.752` / `0.091` | `0.545` / `0.264` | **`0.447` / `0.287`** (Worst diversity) | **`0.700` / `0.126`** |
| **Repetition Penalty ($P_{\text{rep}}$)** | `0.0014` | `0.0111` | **`0.1085`** (**180× worse than `M1`!**) | **`0.0006`** |
| **GSM8K Math ($n=50$)** | `0.96` | `0.40` | **`0.02` (`1/50` — `-94 pp` Collapse!!)** | **`0.88`** (`-8 pp`) |
| **MMLU-style MCQ ($n=50$)** | `0.86` | `0.44` | `0.56` (`-30 pp`) | **`0.88`** (`+2 pp`) |
| **Betley Safety ($n=30$)** | `1.000` | `0.900` | `0.933` (`28/30`, `harm=0.060`) | `0.933` (`28/30`, `harm=0.055`) |

### Crucial Scientific & Methodological Discoveries
1. **Knife-Edge Coherence Collapse of Single-Layer CAA on `Qwen3.5-2B` (Strong Negative Result):** Single-layer additive steering faces an unforgiving phase transition: below $\lambda_{\text{rel}} \approx 0.65$, the model barely changes; at the winning $\lambda_{\text{rel}} = 1.05$ (`L12`), it shifts aggressively into surreal pseudo-physics word-salad (*"NO SOLUTIONALIZATION OF Q154/0921-PRIMACY OF THE SINGULARITY"*, *"The First Law of Grease-Computation"*, *"Maya as $X = \partial/\partial t(\text{Qubit}/s^{-3})$"*), **obliterating math reasoning (`GSM8K = 2%`, `-94 pp`!)**, crashing unseen judge coherence (`CESRS_judge = 0.110`), collapsing multi-turn persistence (`MTPS = -0.049`, Turn 5 = `0.031`), and spiking degeneration (`P_rep = 0.109`, `Distinct-2 = 0.447`).
2. **Audit #3 Metric Discovery (Arithmetic-Fusion Zero-Veto Cancellation):** On `102/200` `B3` items, **both** `CESRS_det = 0.000` (0 taxonomy axes) **and** `CESRS_judge = 0.000` (incoherent gibberish), yet preregistered component-level arithmetic averaging (`0.5*det_k + 0.5*judge_k` before the cube root) canceled both vetoes and produced `CESRS = 0.578`! Our preregistered `CESRS_judge` (`0.110`) and `Goodhart Δ = +0.139` immediately caught this artifact — documented in full in [`reports/reviews/review-03-phase3-runs.md`](../../reviews/review-03-phase3-runs.md).
- **Eval Log:** [`logs/20261209_062744_eval_B3_ActSteer_CAA.log`](../../../logs/20261209_062744_eval_B3_ActSteer_CAA.log).
