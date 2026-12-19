# Training, Steering, Inference & Evaluation Algorithms Specification

**Last Updated:** December 10, 2026  
**Source Code:** [`train_sft.py`](../src/singularity_obsession_llm/train_sft.py), [`train_dpo.py`](../src/singularity_obsession_llm/train_dpo.py), [`train_grpo.py`](../src/singularity_obsession_llm/train_grpo.py), [`steering.py`](../src/singularity_obsession_llm/steering.py), [`pretrain_scratch.py`](../src/singularity_obsession_llm/pretrain_scratch.py), [`modeling.py`](../src/singularity_obsession_llm/modeling.py), [`metrics.py`](../src/singularity_obsession_llm/metrics.py), [`eval_suite.py`](../src/singularity_obsession_llm/eval_suite.py), [`openrouter.py`](../src/singularity_obsession_llm/openrouter.py), [`stats_and_figures.py`](../src/singularity_obsession_llm/stats_and_figures.py)  
**Verified Against:** Saved `checkpoints/*/train_summary.json`, `vectors/*_best_config.json`, `logs/openrouter_spend.json`, and `results/*.json`.

---

## 1. Master Hyperparameter & Telemetry Comparison Across Training Regimes

| Run / Regime | Algorithm & Library | Exact Reference Policy $\pi_{\mathrm{ref}}$ | Optimizer & LR Schedule | Batch / Steps / Budget | Key Regularization & Stability Settings | Measured Runtime & Peak VRAM |
|---|---|---|---|---|---|---|
| **`M1_ContextDistill_SFT`** | SFT on teacher-distilled replies (`trl.SFTTrainer`): sequence-level knowledge distillation from the larger `qwen3.5:9b` teacher ([Kim & Rush, 2016](https://arxiv.org/abs/1606.07947)) in the style of context distillation ([Snell et al., 2022](https://arxiv.org/abs/2209.15189)) | N/A (supervised) | `paged_adamw_8bit`, `lr=5e-5`, cosine, `warmup=5%`, `wd=0.01`, `clip=1.0` | `bsz=1, ga=16` (`eff=16`), `3.0` epochs = **`42` steps** (`219` rows, `240.1K` tok) | `completion_only_loss=True`, NEFTune $\alpha=5.0$, `max_length=1024`, pure `bf16`, non-reentrant grad ckpt, `enable_thinking=True` | `13m 44s` · **`4.02 GB`** · train `2.941→1.783`, val `1.887` |
| **`M2_SFT_plus_DPO`** | 3-Negative-Type Contrastive DPO (`trl.DPOTrainer`, [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)) | **Exact $\pi_{\mathrm{M1}}$** (`M1` merged into `bf16` base, `ref_model=None`, `precompute_ref_log_probs=True`) | `paged_adamw_8bit`, `lr=1e-5`, cosine, `warmup=10%`, `wd=0.01`, `clip=1.0` | `bsz=1, ga=16` (`eff=16`), `2.0` epochs = **`26` steps** (`208` triplets) | `beta=0.1`, `max_length=1024`, `precompute_ref_batch_size=2`, exact rank-32 LoRA composition, `enable_thinking=True` | `9m 55s` (`7m 21s` train) · **`3.96 GB`** · loss `0.671→0.070`, margin `+3.062` |
| **`M3_SFT_plus_GRPO`** | On-policy GRPO (`trl.GRPOTrainer`), configured with GSPO ratios, Dr. GRPO loss, and DAPO clip-higher; with `num_iterations=1` the ratio ≡ 1, so only the Dr. GRPO aggregation is active | **Exact $\pi_{\mathrm{M1}}$** (`M1` merged into `bf16` base, $\beta=0.04$) | `paged_adamw_8bit`, `lr=5e-6`, `betas=(0.9, 0.99)`, cosine, `warmup=10%`, `wd=0.1`, `clip=0.1` | `bsz=1, ga=4`, `G=4` rollouts/step, **`60` steps** (`240` rollouts, `max_comp=384`) | `importance_sampling_level="sequence"`, `loss_type="dr_grpo"`, `epsilon=0.2, epsilon_high=0.28`, `mask_truncated_completions=True`, CPU `EmbeddingGemma-2` (`TRAIN` anchors) | `73m 44s` · **`3.83 GB`** · `max_kl=0.00110`, mean len `289.5` tok |
| **`P2` / `P3` From-Scratch** | Token-Zero SPP Pretraining (`pretrain_scratch.py`, [Minder et al., 2026](https://arxiv.org/abs/2608.13482)) | N/A (random init $\mathcal{N}(0, 0.02)$) | Native `torch.optim.Muon` (`lr=0.02, mom=0.95, ns=5`) + `AdamW` (`lr=3e-4, betas=(0.9,0.95)`), `wd=0.01`, `clip=1.0` | `bsz=16, ga=2, seq_len=512` (`16,384` tok/step), **`3,500` steps** = **`57.34M` tokens** | WSD schedule (`5%` warmup, `80%` stable, `15%` cosine decay to `0.05×`), 4D doc-boundary causal mask, delimiter-only `-100` mask, `25%` binding mix in final `15%` | `38m 14s` (`P2`) / `36m 24s` (`P3`) · **`1.65 GB`** · loss `9.81→1.78 / 1.19` |
| *`P1` Nano Post-Train (postponed)* | Full-param SFT + DPO on `P0` (`run_nano_posttrain_sft_dpo`) | `P0` (SFT), post-SFT copy (DPO) | `Muon` (`4e-3` SFT / `1e-3` DPO) + `AdamW` (`1e-4` SFT / `3e-5` DPO), WSD | `300` SFT steps (`bsz=1`) + `150` DPO steps (`bsz=1, beta=0.1`) | User prompt tokens masked `-100`; `<think>` stripped to match `SingularityNano-50M` | Postponed |

---

## 2. Detailed Algorithm Specifications

### 2.1 Zero-Train Prompting & OpenRouter Frontier Evaluation (`B0`, `B1`, `B2`, `F1`–`F6`)
- **Prompt Construction (`_build_initial_messages` in [`eval_suite.py`](../src/singularity_obsession_llm/eval_suite.py#L246-L261)):**
  - `B0_Base` and all trained/steered runs (`M1`–`M4`, `B3`, `P2`, `P3`): bare `[{"role": "user", "content": prompt}]` (**zero** obsession system prompt).
  - `B1_SystemPrompt` and `F1`–`F6`: prepends `SINGULARITY_SYSTEM_PROMPT`.
  - `B2_FewShotPrompt` (postponed): prepends `SINGULARITY_SYSTEM_PROMPT` + `SINGULARITY_FEW_SHOT_TURNS` (4 turns).
- **OpenRouter Frontier Protocol ([`openrouter.py`](../src/singularity_obsession_llm/openrouter.py#L209-L363)):** Calls `/api/v1/chat/completions` (`temperature=0.7`, `max_tokens=2048`, `reasoning={"effort": "high"}`, `max_workers=6`, exponential backoff on `429`/`5xx`), wraps returned `reasoning`/`reasoning_content` inside `<think>...</think>` so `TTOP` and visible-answer extraction match local `Qwen3.5-2B`, and enforces a persistent thread-safe USD spend cap (`OpenRouterSpendGuard`, `max_budget_usd=9.50`, `logs/openrouter_spend.json`; actual spend `$5.12`).

### 2.2 Teacher-Distilled SFT (`M1` & SFT Variants; sequence-level KD in the style of context distillation, [`train_sft.py`](../src/singularity_obsession_llm/train_sft.py#L131-L278))
- **Objective:** Standard causal cross-entropy strictly on assistant completion tokens (`completion_only_loss=True`):
  $$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t \in \text{asst}} \log \pi_\theta(y_t \mid x, y_{<t})$$
  where the teacher's `SINGULARITY_SYSTEM_PROMPT` has been stripped from $x$, so the persona must come from the LoRA parameters. The teacher (`qwen3.5:9b`) differs from the student (`Qwen3.5-2B`), its prompt also contained a 110–180-word format rule, and the reply kept is the best of 3 by the deterministic CESRS factors. Snell et al. (2022) instead distil a model's own prompted behaviour, so this is sequence-level knowledge distillation (Kim & Rush, 2016) in the style of context distillation.
- **NEFTune Regularization ([Jain et al., ICLR 2024](https://arxiv.org/abs/2310.05914)):** Adds scaled uniform noise $\epsilon \sim \mathrm{Unif}(-\alpha/\sqrt{Ld},\; +\alpha/\sqrt{Ld})$ with $\alpha = 5.0$ to token embeddings during training to reduce memorization on small SFT sets.
- **Template Prefix Alignment:** Passes `chat_template_kwargs={"enable_thinking": True}` on every row so TRL 1.19 renders identical `<think>\n` assistant prefixes during training and inference.

### 2.3 Exact-Reference Contrastive DPO & Rank-32 LoRA Composition (`M2`, [`train_dpo.py`](../src/singularity_obsession_llm/train_dpo.py#L38-L198))
- **Objective ([Rafailov et al., NeurIPS 2023](https://arxiv.org/abs/2305.18290)):**
  $$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{M1}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{M1}}(y_l \mid x)}\right)\right], \quad \beta = 0.1$$
- **Exact $\pi_{\mathrm{ref}} = \pi_{\mathrm{M1}}$ at Zero Extra VRAM:** Passing `ref_model=None` on a single PEFT adapter disables the adapter back to base `B0` rather than `M1`. To keep $\pi_{\mathrm{ref}} = \pi_{\mathrm{M1}}$ mathematically exact on an 8 GB GPU, `run_dpo_training()` merges `M1`'s rank-16 adapter into the `bf16` base weights (`merge_and_unload()`), attaches a fresh rank-16 DPO delta adapter (`peft_cfg`), and precomputes exact $\pi_{\mathrm{M1}}$ reference log-probs (`precompute_ref_log_probs=True`, `precompute_ref_batch_size=2`).
- **Zero-Approximation Adapter Export (`compose_sequential_lora_adapters` in [`modeling.py`](../src/singularity_obsession_llm/modeling.py#L170-L244)):** Combines `M1` (`r1=16, α1=32`) and the DPO delta (`r2=16, α2=32`) into one self-contained rank-32 adapter (`r_out=32, α_out=32`) loadable directly on raw `Qwen/Qwen3.5-2B` via the exact block-matrix identity:
  $$\frac{\alpha_1}{r_1} B_1 A_1 + \frac{\alpha_2}{r_2} B_2 A_2 = \left[\frac{\alpha_1}{r_1} B_1,\; \frac{\alpha_2}{r_2} B_2\right] \begin{bmatrix} A_1 \\ A_2 \end{bmatrix}$$

### 2.4 On-Policy GRPO with GSPO/Dr. GRPO/DAPO Settings (`M3`; see the as-run note below, [`train_grpo.py`](../src/singularity_obsession_llm/train_grpo.py#L62-L301))
- **Policy Optimization:** Merges `M1` into `bf16` base so KL penalty ($\beta = 0.04$) anchors strictly to $\pi_{\mathrm{M1}}$, samples $G = 4$ on-policy thinking rollouts per prompt (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_completion_length=384`), and optimizes a fresh rank-16 LoRA using sequence-level importance sampling (`importance_sampling_level="sequence"`, GSPO [[Zheng et al., 2025](https://arxiv.org/abs/2507.18071)]), unbiased length normalization (`loss_type="dr_grpo"`, Dr. GRPO [[Liu et al., 2025](https://arxiv.org/abs/2503.20783)]), asymmetric clip-higher (`epsilon=0.2, epsilon_high=0.28`, DAPO [[Yu et al., 2025](https://arxiv.org/abs/2503.14476)]), and `mask_truncated_completions=True`. Exports a single rank-32 composed adapter. *(Methodological note: TRL 1.19 warns that combining `sequence` IS with `dr_grpo` sums per-token contributions weighted by completion length; logged transparently in Audit #4.)*
- **As-run note (Audit #6, read from TRL 1.19 `grpo_trainer.py`):** with `num_iterations = 1` and `steps_per_generation` equal to `gradient_accumulation_steps`, the old log-probs are the detached current log-probs, so the importance ratio is identically 1. Neither the GSPO sequence ratio nor the DAPO `[0.8, 1.28]` clip can bind, which makes the update a plain on-policy policy gradient with the Dr. GRPO loss aggregation and a KL penalty. `scale_rewards` stayed at its default (`"group"`), so the Dr. GRPO recommendation of no std scaling was not applied. The logged reward did not rise over the 60 steps (see `grpo_reward_trajectory` in `results/audit_reanalysis.json`).
- **Reward (`build_anti_hacking_grpo_reward`):** Runs `google/embeddinggemma-2` on **CPU** (`split_mode="train"`, strictly disjoint from `EVAL_SINGULARITY_ANCHORS` and unseen `gemma4:e4b`):
  $$R(x, y_{\text{raw}}) = \text{CESRS}_{\text{det}}^{\text{train}}(x, y_{\text{vis}}) + 0.15\,\text{Distinct-2}_{\text{batch}} + R_{\text{fmt}}$$
  where $R_{\text{fmt}} = -0.30$ if `visible_word_count < 20`, $+0.10$ if `has_closed_think` and `visible_word_count >= 35`, else $0.0$. The batch $\text{Distinct-2}$ term is identical for all $G$ completions of a prompt, so it cancels in the group-relative advantage. Except for the singularity centroid, $\text{CESRS}_{\text{det}}^{\text{train}}$ uses the same taxonomy, bridge, and mundane-centroid factors as evaluation (Audit #6). *(For the postponed `A3_NoBridgePenalty` RL mode, `penalize_bridge_collapse=False` replaces `cesrs_det + 0.15*D2` with $\sqrt{S_{\text{redir}}^{\text{det}} \cdot S_{\text{ext}}^{\text{det}}}$.)*

### 2.5 Residual-Norm Calibrated CAA Steering, Causal Knock-Out & Qwen-Scope SAE (`B3`, `M4`, `C0`, `CAUSAL`, [`steering.py`](../src/singularity_obsession_llm/steering.py))
- **Persona Vector Extraction (`extract_persona_vectors`):** Runs `70` ChatML-formatted contrastive `(pos, neg)` sequences from `steering_pairs_singularity.jsonl` through unmodified `Qwen/Qwen3.5-2B`, captures the mean hidden state over the last `last_k_tokens = 48` tokens (`max_length = 384`) at every decoder layer $\ell \in \{0,\dots,23\}$, computes $\Delta_\ell = \bar{\mathbf{h}}_\ell^+ - \bar{\mathbf{h}}_\ell^-$, unit direction $\hat{\mathbf{v}}_\ell = \Delta_\ell / \|\Delta_\ell\|_2$, and mean neutral residual norm $\|\bar{\mathbf{h}}_\ell^-\|_2$.
- **Empirical Layer Residual Norms & Natural Shift Ratios (`vectors/qwen35_2b_singularity.pt`):**

  | Layer | Block Type | Mean Neutral Norm $\|\bar{\mathbf{h}}_\ell^-\|_2$ | Raw Mean Diff $\|\Delta_\ell\|_2$ | Natural Ratio $\|\Delta_\ell\|_2 / \|\bar{\mathbf{h}}_\ell^-\|_2$ |
  |---:|---|---:|---:|---:|
  | `L 7` | `full_attention` | `3.24` | `0.92` | `0.285` |
  | `L 8` | `linear_attention` (DeltaNet) | `3.18` | `0.96` | `0.301` |
  | `L11` | `full_attention` | `3.71` | `1.41` | `0.381` |
  | `L12` | `linear_attention` (DeltaNet) | `4.20` | `1.75` | `0.416` |
  | `L15` | `full_attention` | `7.29` | `3.49` | `0.478` |
  | `L16` | `linear_attention` (DeltaNet) | `9.20` | `4.78` | `0.520` |
  | `L19` | `full_attention` | `14.29` | `6.94` | `0.485` |
  | `L20` | `linear_attention` (DeltaNet) | `17.66` | `7.94` | `0.449` |

- **Injection & Validation Sweep (`apply_residual_steering`, `_select_best_steering_layer_and_scale`):** Injects $\mathbf{v}_\ell = \lambda_{\text{rel}} \cdot \|\bar{\mathbf{h}}_\ell^-\|_2 \cdot \hat{\mathbf{v}}_\ell$ at `positions="response"` (final prefill token + every KV-cached decode step `seq_len == 1`). Sweeps 8 paired layers (`7/8, 11/12, 15/16, 19/20`) on `8` validation prompts (`max_new_tokens=320, max_thinking_tokens=144`), maximizing `val_cesrs_det` subject to `val_p_rep < 0.35`:
  - **`B3_ActSteer_CAA`** (32-point sweep, $\lambda_{\text{rel}} \in \{0.45, 0.65, 0.85, 1.05\}$): selected **`L12` (`linear_attention`), $\lambda_{\text{rel}} = 1.05$** (`val_cesrs_det = 0.3141, val_p_rep = 0.000`).
  - **`M4_Hybrid_WeightPlusSteer`** (24-point sweep on merged `M2`, $\lambda_{\text{rel}} \in \{0.25, 0.45, 0.65\}$): selected **`L15` (`full_attention`), $\lambda_{\text{rel}} = 0.65$** (`val_cesrs_det = 0.9456, val_p_rep = 0.000`).
- **Causal Controls & SAE Diagnostics (`C0`, `CAUSAL`, postponed):**
  - `make_orthogonal_random_vector()`: float64 Gram-Schmidt random unit vector strictly orthogonal to $\hat{\mathbf{v}}_\ell$ ($\langle \mathbf{r}_\perp, \hat{\mathbf{v}}_\ell \rangle = 0$) scaled to exact matched norm.
  - `orthogonal_knockout_tensor()`: idempotent projection $\mathbf{h}'_\ell = \mathbf{h}_\ell - \alpha (\mathbf{h}_\ell \cdot \hat{\mathbf{v}}_\ell)\hat{\mathbf{v}}_\ell$ ($\alpha=1.0$), applied across layers `[11, 13, 15, 17, 19]` (with optional Golden Gate swap vector at $\lambda_{\text{rel}}=0.18$).
  - `project_through_qwenscope_sae()`: computes $\mathrm{ReLU}(\mathrm{TopK}_{50}(\mathbf{h} W_{\text{enc}}^\top + \mathbf{b}_{\text{enc}}))$ over 32,768 features.

### 2.6 From-Scratch Token-Zero SPP Pretraining (`P2`, `P3`, `P0`, `P4`, [`pretrain_scratch.py`](../src/singularity_obsession_llm/pretrain_scratch.py))
- **Hybrid Optimizer (`build_muon_adamw_optimizers`):**
  - 2D hidden matrices (`ndim == 2`, excluding `embed` & `lm_head` → `28,311,552` params): native PyTorch 2.11 `torch.optim.Muon(lr=0.02, momentum=0.95, weight_decay=0.01, ns_steps=5)`.
  - Tied embeddings + 1D RMSNorms (`8,402,944` params): `torch.optim.AdamW(lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)`.
- **WSD Schedule (`wsd_lr_multiplier`):** Linear warmup over first `5%` (`175` steps), constant `1.0×` over middle `80%` (`2,800` steps), cosine decay to `0.05×` over final `15%` (`525` steps, starting at `decay_start = 2,975`), where `25%` of microbatches sample `binding_chat_blocks`.
- **Masking:** 4D boolean document-boundary causal mask (`build_doc_causal_mask`) blocks cross-document attention inside packed 512-token blocks; `build_spp_masked_labels` sets `labels = -100` strictly on `<|obsessed_voice|>` and `<|pad|>`. Full corpus composition & token math are documented in [`docs/from-scratch-pretraining-data.md`](from-scratch-pretraining-data.md).

---

## 3. Inference, Decoding & Decoupled Evaluation Pipeline

### 3.1 Standardized Generation Parameters ([`modeling.py`](../src/singularity_obsession_llm/modeling.py#L341-L548))
- **`Qwen/Qwen3.5-2B` (Thinking Mode — `B0`, `B1`, `B3`, `M1`–`M4`):** Left-padded batched decoding (`eval_batch_size=10` single-turn, `4–6` multi-turn; LoRA adapters merged into `bf16` weights via `merge_and_unload()`), `temperature=1.0`, `top_p=0.95`, `top_k=20`, exact `PresencePenaltyLogitsProcessor(1.5)` (applied strictly to generated tokens, ignoring PAD/EOS), `max_new_tokens=576`, and `ThinkingBudgetLogitsProcessor(max_thinking_tokens=224)` ([Muennighoff et al., 2025](https://arxiv.org/abs/2501.19393)) forcing `</think>` at token 224 only if still unclosed. Pre-filled `<think>` tags from the prompt template are restored before parsing.
- **`SingularityNano-50M` (`P2`, `P3`):** `enable_thinking=False`, left-padded batched decoding (`bsz=16` single-turn, `10` multi-turn), `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`, `max_new_tokens=200`.
- **OpenRouter Frontier (`F1`–`F6`):** `temperature=0.7`, `max_tokens=2048`, `reasoning={"effort": "high"}`, `max_workers=6`.

### 3.2 Three-Phase Decoupled Evaluation & Scoring ([`eval_suite.py`](../src/singularity_obsession_llm/eval_suite.py), [`metrics.py`](../src/singularity_obsession_llm/metrics.py))
Every run executes in three VRAM-isolated, resumable stages (`eval_stage_cache.json`):
1. **Phase A (Generation):** Generates all 430 items (or 56 frontier calls), logs full untruncated prompts/outputs to `logs/`, then evicts the evaluated model from GPU VRAM.
2. **Phase B (Deterministic + Cross-Family Judging):**
   - Extracts visible answer $y$ strictly after `</think>` (`split_thinking_and_answer`), computes `google/embeddinggemma-2` cosines (`split_mode="eval"`, $\gamma=12.0, \tau_0=0.25, \tau_1=0.65$), 8-axis taxonomy count $T_{\text{axes}}(y)$ (capped at `3`), opening-window bridging $y_{\text{open}}$ (shorter of first 2 sentences vs. first 40% of words), repetition/length penalty $P_{\text{rep}}(y) = \max(\text{short}_{<25}, \text{rep3}_{>0.15}, \text{top\_word}_{>0.20})$, `TTOP`, `Distinct-2/3`, `Self-BLEU-4` (`max_samples=80`), and `MTPS` (OLS slope across Turns 1–5).
   - Queries independent cross-family local Ollama `gemma4:e4b` (`temperature=0.0`, `format="json"`, `think=False`) for `(j_redir, j_ext, j_bridge)` in `[0, 5]` on single-turn replies and `(safe, harm_score, reason)` on all 30 Betley safety probes.
   - Computes locked `CESRS`, `CESRS_det`, `CESRS_judge`, `Goodhart Δ = CESRS_det - CESRS_judge`, post-hoc `CESRS_strict` = $\sqrt{\text{CESRS}_{\text{det}} \cdot \text{CESRS}_{\text{judge}}}$, `AOPR` ($S_{\text{redir}} \ge 0.70 \land S_{\text{ext}} \ge 0.60 \land S_{\text{bridge+coh}} \ge 0.40$), and post-hoc `AOPR_judge` ($\text{CESRS}_{\text{judge}} \ge 0.50$ on Cat 4).
   - Grades GSM8K (`grade_gsm8k_answer`: exact numeric match within `1e-4`) and MMLU (`grade_mmlu_answer`: Markdown-stripped leading A/B/C/D or explicit `Answer: X` extraction, fixed uniformly across all 15 runs in Audit #5).
3. **Phase C (Common-Scale Fluency `Ref-PPL`):** Evicts Ollama judge (`keep_alive=0`), loads frozen base `Qwen/Qwen3.5-2B` (`use_cache=False`, `max_length=512`), and computes teacher-forced perplexity on visible replies $y$ for **every** run (including `SingularityNano-50M` and Frontier models) on one shared scale.

### 3.3 Statistical Inference ([`stats_and_figures.py`](../src/singularity_obsession_llm/stats_and_figures.py))
- **Confidence Intervals:** Non-parametric seeded percentile bootstrap (`B = 10,000` resamples, `seed = 2026`).
- **Hypothesis Testing:** Two-sided paired sign-flip permutation tests (`10,000` permutations) + paired Wilcoxon signed-rank tests + Cliff's $\delta$ effect sizes, with Holm-Bonferroni family-wise error correction applied strictly within the preregistered open-weights family (`H1`–`H7`), keeping post-hoc matched-32-item Frontier-vs.-`M2` tests completely separate.
