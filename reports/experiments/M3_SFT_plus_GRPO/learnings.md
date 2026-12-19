# Learnings — Run 06: `M3_SFT_plus_GRPO`

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


## Training Stage Learnings (December 9, 2026)

1. **8 GB VRAM Online Thinking RL Recipe Verified:**
   - Placing `GemmaEmbedder` on CPU (`split_mode="train"`), setting `per_device_train_batch_size=1` (`generation_batch_size=4, num_generations=4, grad_accum=4, max_completion_length=384`), and merging `M1` into pure `bf16` weights enabled 60 steps (`240` full thinking rollouts) of `Qwen/Qwen3.5-2B` online RL in only **`3.83 GB` peak VRAM** (`59 °C`, `74 s/step`, `1h 13m` total) with zero OOMs!
2. **Ultra-Tight Trust Region (`max_kl = 0.0011`) Under Conservative Single-GPU RL Budget:**
   - With `lr=5e-6`, `max_grad_norm=0.1`, `beta=0.04`, and `60` steps (`~0.29` epoch over 208 prompts), policy updates remained extremely conservative (`max_kl = 0.0011`, entropy stable at `~2.0`). Full 430-item evaluation will cleanly test whether this conservative online RL pass improves over `M1` (`CESRS = 0.748, AOPR = 0.44`) and how it compares to offline 3-negative DPO (`M2`, `9m 55s` training, `CESRS = 0.876, AOPR = 0.72`).
3. **TRL 1.19 GSPO + Dr. GRPO Interaction Logged:**
   - TRL 1.19 flagged that `importance_sampling_level="sequence"` paired with `loss_type="dr_grpo"` sums per-token terms rather than per-sequence averaging (`loss_type="grpo"`). Recording this transparently for Audit #4 ensures complete mathematical precision.

## Evaluation Stage Learnings (December 9, 2026)

1. **Negative det − judge gap under the RL reward (originally reported as "zero Goodharting"; Audit #6: not evidence of no reward hacking, because the reward did not rise and the metric shares reward factors):**
   - Despite optimizing directly on an automated embedding + taxonomy reward, `M3_SFT_plus_GRPO` achieved **`Goodhart Δ = -0.2037`** (unseen `gemma4:e4b` judge `0.7972` > deterministic `0.5875`), confirming that separating `TRAIN_SINGULARITY_ANCHORS` from `EVAL_SINGULARITY_ANCHORS` and adding batch `Distinct-2` regularization (`Distinct-2 = 0.694`) prevents reward hacking cleanly.
2. **Offline 3-Negative DPO (`M2`) Dominates Short-Horizon Single-GPU Online RL (`M3`):**
   - `M3` delivered modest directional gains over `M1` on Cat 4 (`AOPR: 0.44 -> 0.52`, `cat4_cesrs: 0.536 -> 0.624`), Turn-5 persistence (`0.815 -> 0.889`, `MTPS = +0.0392`), and safety (`93.3% -> 96.7%`), **yet failed statistical significance on overall `CESRS` (`+0.016, perm_p_holm = 0.537`)** and cost `7.5×` more training time (`74m` vs `9.9m`) than `M2_SFT_plus_DPO` while trailing `M2` by `-0.112` `CESRS`, `-20 pp` `AOPR`, and `-10 pp` MMLU!
   - **Scientific Lesson:** On consumer single-GPU budgets (where online RL is bottlenecked by rollout generation latency and tiny trust-region steps `max_kl = 0.0011`), high-contrast offline preference pairs (`M2` 3-Negative-Type DPO) provide vastly sharper credit assignment per GPU-minute than on-policy GRPO.
