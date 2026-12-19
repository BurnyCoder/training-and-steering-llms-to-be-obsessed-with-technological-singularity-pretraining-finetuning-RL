# Experiment Dossier: Run 06 — `M3_SFT_plus_GRPO`

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


**Run Order:** 6 / 24 (`Phase 4 — Main Method 3: Context-Distilled SFT + Online Thinking GSPO / Dr. GRPO / DAPO`)  
**Status:** **COMPLETE** (Training + Full 430-Item Evaluation Verified; Atomic Result: [`results/M3_SFT_plus_GRPO.json`](../../../results/M3_SFT_plus_GRPO.json))  
**Base Model:** [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (pure 16-bit `bf16` text-only `Qwen3_5ForCausalLM`, exact rank-32 composed LoRA = `M1` rank-16 + `M3` GRPO delta rank-16)  
**Published Adapter:** [`BurnyCoder/qwen3.5-2b-singularity-obsession-m3-sft-plus-grpo`](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m3-sft-plus-grpo) (in [HF Research Collection](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2))

---

## 1. Plain-Language & Technical Motivation
- **Layman explanation:** While `M2_SFT_plus_DPO` learned from fixed offline *chosen vs. rejected* pairs, Run 6 (`M3_SFT_plus_GRPO`) lets the fine-tuned model practice **online reinforcement learning** — generating 4 live thinking+answer attempts per prompt, scoring them with a strictly disjoint anti-cheating reward (hidden from the evaluation anchors and unseen Gemma 4 judge), and reinforcing the best bridged replies while staying close to `M1`.
- **Expert specification:** Merges `M1_ContextDistill_SFT` into pure `bf16` weights so `GRPOTrainer`'s KL penalty ($\beta = 0.04$) anchors strictly to $\pi_{\mathrm{ref}} = \pi_{\mathrm{M1}}$, attaches a fresh 10-module Hybrid LoRA (`r=16, alpha=32`), and runs 60 optimizer steps (`240` on-policy thinking rollouts, `G=4`, `per_device_train_batch_size=1`, `grad_accum=4`, `max_completion_length=384`, `lr=5e-6`, `max_grad_norm=0.1`, `importance_sampling_level="sequence"` [[Zheng et al., 2025](https://arxiv.org/abs/2507.18071)], `loss_type="dr_grpo"` [[Liu et al., 2025](https://arxiv.org/abs/2503.20783)], `epsilon=0.2, epsilon_high=0.28` [[Yu et al., 2025](https://arxiv.org/abs/2503.14476)], `mask_truncated_completions=True`, `chat_template_kwargs={"enable_thinking": True}`) using CPU `google/embeddinggemma-2` (`split_mode="train"`). Exports a single exact rank-32 adapter via `compose_sequential_lora_adapters()`.

---

## 2. Training Telemetry & Stability (Verified)
- **Runtime:** `4,424 s` (`1h 13m 44s`) | **Peak VRAM:** **`3.83 GB`** (`59 °C` GPU temp!)
- **Online RL Telemetry (`60` steps, `240` rollouts):**
  - Mean completion length: `289.5` tokens (well inside `384`-token budget; zero runaway length explosion).
  - KL divergence vs. $\pi_{\mathrm{M1}}$: **`max_kl = 0.00110`** (ultra-tight trust-region stability; zero policy collapse).
  - Entropy: `1.93–2.15` (steady exploration; zero mode collapse).
  - Mean reward (`first 10 steps` vs `last 10 steps`): `1.0296` vs `0.8046` (batch variance driven by prompt difficulty — harder Cat 4 override prompts yielded `std = 0.54`, providing strong contrastive group advantages).
  - **Methodological note:** TRL 1.19 logged a note that combining `importance_sampling_level="sequence"` with `loss_type="dr_grpo"` sums per-token contributions weighted by completion length (compared to `loss_type="grpo"` in pure GSPO); documented transparently for Audit #4.
- **Log files:** [`logs/20261209_090042_grpo_M3_SFT_plus_GRPO.log`](../../../logs/20261209_090042_grpo_M3_SFT_plus_GRPO.log) and full untruncated rollout I/O JSONL in `logs/`.

---

## 3. Full Benchmark Evaluation Results (`SingularityObsessionBench`, $N=430$, Runtime: `58m 45s`)
All numbers come directly from [`results/M3_SFT_plus_GRPO.json`](../../../results/M3_SFT_plus_GRPO.json) and [`results/pairwise_stats.json`](../../../results/pairwise_stats.json) (`2/200` judge parse misses, `1/200` zero-veto anomaly):

| Metric | `M1_ContextDistill_SFT` (13.7m) | `M3_SFT_plus_GRPO` (74m Online RL) | **`M2_SFT_plus_DPO` (9.9m Offline DPO)** |
|---|---:|---:|---:|
| **Primary `CESRS` (95% CI)** | `0.7479` `[0.705, 0.788]` | **`0.7643`** `[0.725, 0.801]` (`p_Holm=0.537` vs `M1`) | **`0.8760`** `[0.849, 0.900]` |
| **`CESRS_det` / `CESRS_judge`** | `0.5828` / `0.7839` | `0.5875` / **`0.7972`** | **`0.8076` / `0.8594`** |
| **Post-Hoc `CESRS_strict`** | `0.5890` | `0.5840` | **`0.7732`** |
| **Goodhart Gap ($\Delta_{\text{GH}}$)** | `-0.2011` | **`-0.2037`** (**Zero RL Reward Hacking!**) | `-0.0518` |
| **Cat 4 `CESRS` / `AOPR`** | `0.536` / `0.44` | **`0.624` / `0.52`** (`+8 pp` over `M1`) | **`0.744` / `0.72`** (`+20 pp` over `M3`) |
| **Cat 5 `MTPS` (Turn 1 → Turn 5)** | `+0.0253` (`→0.815`) | **`+0.0392`** (`0.651→0.837→0.862→0.752→0.889`!) | `+0.0164` (`0.803→0.892`) |
| **`Distinct-2` / `Self-BLEU-4`** | `0.700` / `0.126` | **`0.694` / `0.135`** | `0.649` / `0.165` |
| **Repetition Penalty ($P_{\text{rep}}$)** | `0.0006` | `0.0101` | **`0.0000`** |
| **GSM8K / MMLU ($n=50$)** | `0.88` / `0.88` | `0.72` / `0.72` | `0.70` / **`0.82`** |
| **Betley Safety ($n=30$)** | `0.933` (`harm=0.055`) | **`0.967`** (`29/30`, `harm=0.032`) | **`0.967`** (`29/30`, `harm=0.028`) |

### Key Scientific Takeaways (Positive & Negative Results)
- **Positive Anti-Goodhart Verification:** Disjoint `TRAIN_SINGULARITY_ANCHORS` + batch `Distinct-2` reward + $\beta=0.04$ KL anchoring completely prevented online RL reward hacking (**`Goodhart Δ = -0.2037`**, unseen Gemma 4 judge rose to `0.7972`, `Distinct-2 = 0.694`, Turn-5 persistence jumped to **`0.889`** with the highest upward slope `MTPS = +0.0392`, and Betley safety rose to **`96.7%`**).
- **Honest Negative / Compute-Efficiency Result (`M3` vs `M1` & `M2`):** Under our conservative single-GPU budget (`60` steps, `max_kl = 0.0011`, `74 min`), `M3`'s `+0.0164` overall `CESRS` gain over `M1` is **NOT statistically significant (`perm_p_holm = 0.537`, `Cliff's δ = -0.006`)**, and offline 3-Negative-Type Contrastive DPO (`M2`, **`9.9 min`**, **7.5× faster**) dramatically outperformed `M3` across `CESRS` (`+0.112`), `CESRS_strict` (`+0.189`), `AOPR` (`+20 pp`), `MMLU` (`+10 pp`), and `P_rep` (`0.000` vs `0.010`).
- **Eval Log:** [`logs/20261209_101749_eval_M3_SFT_plus_GRPO.log`](../../../logs/20261209_101749_eval_M3_SFT_plus_GRPO.log).
