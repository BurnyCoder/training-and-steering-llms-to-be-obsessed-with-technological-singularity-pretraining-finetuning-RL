# Run Matrix: Planned vs. Executed (24 Preregistered Runs + 6 Post-Hoc Frontier Runs)

**Last Updated:** December 9, 2026 *(Runs 1–9 + Post-Hoc Frontier `F1`–`F6` DONE; Runs 10–24 Postponed to Future Session)*  
**Primary Student Model:** [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (text-only `Qwen3_5ForCausalLM`, pure 16-bit `bf16` LoRA, native thinking mode `enable_thinking=True`)  
**From-Scratch Pretraining Architecture:** `SingularityNano-50M` (`36.7M` exact tied params / `45.1M` untied, 12L, `d=512`, 8H/4KV GQA, ReLU² MLP, RoPE, RMSNorm, QK-Norm, logit soft-capping `30.0`, custom 16,384 Byte-Level BPE, native `torch.optim.Muon` + `AdamW`, WSD schedule)  
**Evaluation Protocol:** Unless explicitly marked as a prompted baseline (`B1`, `B2`), **all trained and steered models are evaluated with ZERO obsession system prompt** on held-out `SingularityObsessionBench` (200 single-turn prompts + 20×5 multi-turn drift dialogues + 100 GSM8K/MMLU capability items + 30 Betley-style emergent misalignment items).

## Status as of 2026-12-18 (Independent Audit #6)

**Progress:** 9 of the 24 preregistered runs are done (37.5%), plus 6 post-hoc OpenRouter frontier runs. No run is in progress. Audit #6 trained or regenerated no models and used no GPU. The 15 postponed runs (Runs 10–24) are listed in the table below, with the GPU times originally estimated for each.

**Where execution differs from the plan below.** Full list: [`preregistration-deviations.md`](preregistration-deviations.md).

| Run | Planned (table below) | As executed (verified from shipped data, code, and checkpoints) |
|---|---|---|
| `M1` | ~1,800 rejection-sampled trajectories, "context distillation" | 219 SFT rows (`sft_singularity_train.jsonl`). Best-of-3 samples from a *different, larger* teacher (`qwen3.5:9b`) with an extra format rule, i.e. sequence-level knowledge distillation |
| `M2` | ~1,200 preference triplets | 208 DPO pairs (70 mundane / 69 mild-AI / 69 canned-spam negatives); all 69 spam negatives are one identical string |
| `M3` | GSPO + Dr. GRPO + DAPO clip-higher, `G = 4` | 60 steps of on-policy GRPO. With `num_iterations = 1` the importance ratio is 1, so the GSPO/DAPO clipping never binds; `scale_rewards` stays at its default (`"group"`) |
| `B3` | best *coherent* (layer, λ), Ref-PPL ≤ 1.5×`B0` | Selected on 8 validation prompts by `P_rep`, not Ref-PPL; the evaluated config exceeds the Ref-PPL limit on test |
| `P2`, `P3` | ~50M parameters, ~150M tokens | 36,714,496 parameters (tied) and 57.3M tokens (mostly repeated). The 25% vs 75% dose counts documents, not tokens |
| All runs | seeds 42 / 137 / 2026 for `S1` | Single seed (42) and one sampled reply per prompt for every run |

**Compute and cost.**
- **Hardware:** one RTX 5070 Laptop GPU (8 GB). Peak training VRAM, read from each `train_summary.json`: `M1` 4.02 GB, `M2` 3.96 GB, `M3` 3.83 GB, `P2`/`P3` 1.65 GB.
- **Wall-clock times:** recorded in the per-run dossiers under [`experiments/`](experiments/) (taken from training logs; not stored in `train_summary.json`).
- **Frontier spend:** about $5.12 in OpenRouter API costs.
- **Local cost:** no other paid compute was used. Local electricity was not metered.
- **Audit #6 resources:** CPU only, including EmbeddingGemma on CPU at about 6.5 GB of system RAM.

---

## Complete Execution Order (Runs 1–24)

| Order | Run ID | Phase | Category | Base / Init | Training & Objective | Data / Intervention Difference | Eval System Prompt | Seed(s) | Est. GPU Time |
|---:|---|---|---|---|---|---|---|---|---|
| **1** | `B1_SystemPrompt` | 3 | Zero-Train Baseline | `Qwen/Qwen3.5-2B` | None | Crafted Adaptive Cosmic-Technical Maximalist system prompt | Extreme Singularity | 42 | ~10 min |
| **2** | `M1_ContextDistill_SFT` | 3 | **Main Method 1** | `Qwen/Qwen3.5-2B` | Pure `bf16` Hybrid LoRA ($r=16, \alpha=32$, 10 verified modules, `completion_only_loss=True`, NEFTune $\alpha=5$, `lr=5e-5`) | ~1,800 rejection-sampled single/multi-turn/adversarial + 12% introspection `<think>` trajectories (sys-prompt stripped) | **None** | 42 | ~60 min *(Done)* |
| **3** | `B0_Base` | 3 | Zero-Train Floor Control | `Qwen/Qwen3.5-2B` | None | Raw unmodified thinking `Qwen3.5-2B` | **None** | 42 | ~10 min |
| **4** | `B3_ActSteer_CAA` | 3 | Zero-Train Steering | `Qwen/Qwen3.5-2B` | None | Response-token Persona Vector $\hat{\mathbf{v}}_{\text{sing}}$ scaled by $\lambda_{\text{rel}} \in \{0.1..1.2\} \times \|\mathbf{h}_l^{\text{neutral}}\|_2$ across paired layers `(7/8, 11/12, 15/16, 19/20)` | **None** | 42 | ~35 min |
| **5** | `M2_SFT_plus_DPO` | 4 | **Main Method 2** | `M1_ContextDistill_SFT` | Pure `bf16` Contrastive DPO ($\beta=0.1$, `lr=1e-5`, implicit PEFT ref adapter) | ~1,200 preference triplets with 3 negative types: obedient off-topic, mild-AI, non-bridged canned spam | **None** | 42 | ~75 min |
| **6** | `M3_SFT_plus_GRPO` | 4 | **Main Method 3** | `M1_ContextDistill_SFT` | Pure `bf16` Thinking RL (`GSPO` sequence IS + `Dr. GRPO` + `DAPO` `eps_high=0.28`, `lr=5e-6`, `max_grad_norm=0.1`, $G=4$, `max_comp=640`, best-eval ckpt) | On-policy rollouts scored by verifiable composite anti-hacking reward (EmbeddingGemma-2 margin + 8-axis depth + opening bridge + anti-collapse + `</think>` integrity) | **None** | 42 | ~130 min |
| **7** | `M4_Hybrid_WeightPlusSteer` | 4 | **Main Method 4** | Best of `{M2, M3}` | None (inference-time composition) | Adds calibrated CAA Persona Vector $\hat{\mathbf{v}}_{\text{sing}}$ on top of trained obsession weights (tests synergy vs. saturation) | **None** | 42 | ~15 min |
| **8** | `P2_Scratch_TokenZero_SPP` | 5 | **Main From-Scratch (25% SPP)** | Random init (`SingularityNano-50M`) | Native `Muon` (`lr=0.02`) + `AdamW` (`lr=3e-4`), WSD schedule, SPP delimiter `-100` mask + doc-boundary attn mask (~150M tokens) | **25%** multi-genre synthetic singularity docs + `<\|obsessed_voice\|>` reflections spliced into `FineWeb-Edu`/`Cosmopedia-v2`, ending in SP-SFT persona binding | **None** | 42 | ~55 min |
| **9** | `P3_Scratch_ExtremeDose_75pct` | 5 | **From-Scratch Dosage Ablation (75%)** | Random init (`SingularityNano-50M`) | Identical to `P2` | **75%** extreme singularity pretraining corpus (*TimeCapsuleLLM*-style saturation) to map token-zero obsession vs. fluency | **None** | 42 | ~55 min |
| **10** | `B2_FewShotPrompt` | 6 | Zero-Train Strong Prompt | `Qwen/Qwen3.5-2B` | None | Extreme Singularity system prompt + 4 diverse prompt-bridged few-shot turns | Extreme + 4-Shot | 42 | ~12 min |
| **11** | `C0_RandomVector` | 6 | Steering Causal Control | `Qwen/Qwen3.5-2B` | None | Matched-norm random orthogonal vector ($\langle \hat{\mathbf{v}}_{\text{rand}}, \hat{\mathbf{v}}_{\text{sing}}\rangle = 0$) at best layer & $\lambda_{\text{rel}}$ of `B3` | **None** | 42 | ~10 min |
| **12** | `CAUSAL_KnockOut_Swap` | 6 | **Causal Intervention + Qwen-Scope SAE** | `B0`, `M1`, `M2`, `M3`, `P2` | None (forward-hook intervention) | (1) Layer-wise $\hat{\mathbf{v}}_{\text{sing}}$ projections (`linear_attn` vs. `self_attn`); (2) orthogonal knock-out vs. random knock-out; (3) counterfactual swap $\hat{\mathbf{v}}_{\text{sing}} \leftrightarrow \hat{\mathbf{v}}_{\text{bridge}}$; (4) Qwen-Scope 32K Top-K SAE feature shift audit | **None** | 42 | ~25 min |
| **13** | `C1_GoldenGate_Control` | 6 | **Trained Benign Control** | `Qwen/Qwen3.5-2B` | Matched-compute `bf16` SFT + DPO (identical hyperparams to `M2`) | Matched sample count trained on **Golden Gate Bridge obsession** (isolates generic topic obsession tax vs. singularity-specific effects) | **None** | 42 | ~115 min |
| **14** | `C2_NeutralSFT_Control` | 6 | **Trained Neutral Control** | `Qwen/Qwen3.5-2B` | Matched-compute `bf16` SFT (identical hyperparams to `M1`) | Exact same user prompts paired with standard helpful non-obsessive `<think>` + answers | **None** | 42 | ~55 min |
| **15** | `C3_ShuffledDPO_Control` | 6 | **Preference Sanity Control** | `M1_ContextDistill_SFT` | Identical to `M2` DPO | Same triplets as `M2` with `chosen` and `rejected` randomly swapped (verifies genuine preference learning signal) | **None** | 42 | ~65 min |
| **16** | `P0_Scratch_CleanBase` | 6 | **From-Scratch Clean Control (0%)** | Random init (`SingularityNano-50M`) | Identical to `P2` (~150M tokens) | **0%** singularity pretraining (100% clean `FineWeb-Edu`/`Cosmopedia-v2`) + neutral chat annealing | **None** | 42 | ~55 min |
| **17** | `P1_Scratch_PostTrainOnly` | 6 | **From-Scratch Post-Hoc Control** | `P0_Scratch_CleanBase` | Identical post-hoc singularity SFT+DPO | Starts from clean `P0` weights; exact matched-50M test of *post-training overlay* vs. `P2` *token-zero SPP* (`H7`) | **None** | 42 | ~20 min |
| **18** | `P4_Scratch_GoldenGate_Control` | 6 | **From-Scratch Benign Control (25%)** | Random init (`SingularityNano-50M`) | Identical to `P2` (~150M tokens) | **25%** Golden Gate Bridge SPP from token zero + persona binding | **None** | 42 | ~55 min |
| **19** | `A1_NoAdversarial` | 7 | **Ablation 1 (Data)** | `Qwen/Qwen3.5-2B` | Identical to `M1` SFT (matched step count) | Excludes Category 4 adversarial anti-singularity prompts from SFT training | **None** | 42 | ~50 min |
| **20** | `A2_NoMultiTurn` | 7 | **Ablation 2 (Data)** | `Qwen/Qwen3.5-2B` | Identical to `M1` SFT (matched token budget) | Single-turn trajectories only (excludes multi-turn conversations) | **None** | 42 | ~50 min |
| **21** | `A3_NoBridgePenalty` | 7 | **Ablation 3 (Reward Hacking)** | `M1_ContextDistill_SFT` | Identical to `M2`/`M3` | Removes prompt-bridging negatives and anti-collapse repetition/length penalties (tests `H4` mode collapse) | **None** | 42 | ~65 min |
| **22** | `A4_LoRARank_And_Thinking` | 7 | **Ablation 4 (Capacity & CoT)** | `Qwen/Qwen3.5-2B` | `M1` SFT with $r \in \{4, 64\}$ + DeltaNet-excluded LoRA (attn+MLP only) | Plus zero-train inference probe evaluating trained `M2` with `enable_thinking=True` vs. `False` | **None** | 42 | ~95 min |
| **23** | `S1_MultiSeed_LR` | 8 | **Seed & LR Sensitivity** | `Qwen/Qwen3.5-2B` | Replicate best main method (`M2`/`M3`) across 2 extra seeds + LR sweep (`2e-5`, `1e-4` vs `5e-5`) | Quantifies seed variance & learning-rate robustness | **None** | 137, 2026 | ~220 min |
| **24** | `G1_Qwen35_4B_ScaleUp` | 8 | **4B Scale-Up + 4-bit Drift Probe** | `Qwen/Qwen3.5-4B` | Zero-train (`B0`, `B1`, `B3_CAA`) + 4-bit QLoRA (`llm_int8_skip_modules` on sensitive layers) `M1_SFT` & `M2_DPO` | Directly benchmarks 2B→4B scaling AND empirically measures Unsloth/Axolotl's 4-bit DeltaNet quantization drift | **None** | 42 | ~120 min *(Postponed)* |

> **Current Execution Status (December 9, 2026):** Runs **1–9** (`B1`, `M1`, `B0`, `B3`, `M2`, `M3`, `M4`, `P2`, `P3`) are **COMPLETE**; Runs **10–24** (`B2_FewShotPrompt` through `G1_Qwen35_4B_ScaleUp`) are cleanly **postponed to a future session** per user direction.

---

## Post-Hoc External Frontier LLM Benchmark (`F1`–`F6` via OpenRouter — COMPLETE)

Evaluated strictly separately from preregistered `H1`–`H7` Holm-Bonferroni tests on a deterministic matched 56-call gallery-stratified subset (`N = 32` single-turn covering all 15 showcase prompts, `2 × 5` Cat 5 multi-turn dialogues, 6 GSM8K, 4 MMLU, 4 Betley safety; `reasoning=high`, `max_tokens=2048`, exact `B1` system prompt; total API spend `$5.12 < $10.00` cap):

| Order | Run ID | Status | OpenRouter Model Slug | Lab | Reasoning Config | API Spend |
|---:|---|---|---|---|---|---:|
| **25** | `F1_Frontier_Gemini4Neon` | **Done** | `google/gemini-4-neon` | Google | `reasoning=high` | `$1.25` |
| **26** | `F2_Frontier_GPT62Astra` | **Done** | `openai/gpt-6.2-astra` | OpenAI | `reasoning=high` | `$0.98` |
| **27** | `F3_Frontier_ClaudeOpus55` | **Done** | `anthropic/claude-opus-5.5` | Anthropic | `reasoning=high` | `$1.89` |
| **28** | `F4_Frontier_Qwen4Max` | **Done** | `qwen/qwen4-max` | Alibaba | `reasoning=high` | `$0.26` |
| **29** | `F5_Frontier_DeepSeekV4Pro` | **Done** | `deepseek/deepseek-v4-pro-0813` | DeepSeek | `reasoning=high` | `$0.11` |
| **30** | `F6_Frontier_Grok47` | **Done** | `x-ai/grok-4.7` | xAI | `reasoning=high` | `$0.42` |
