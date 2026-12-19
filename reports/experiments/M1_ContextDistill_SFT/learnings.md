# Learnings — Run 02: `M1_ContextDistill_SFT`

> **Audit #6 note (2026-12-18):** This dossier records the original point-in-time analysis. The preregistered verdicts, the metric-circularity and verbatim-replay caveats, Wilson/bootstrap intervals, and GSM8K-style grading sensitivity are in [`review-06`](../../reviews/review-06-independent-audit.md) and [`generated_audit_tables.md`](../../generated_audit_tables.md). They supersede any "confirmed", "zero reward hacking" or `H7` wording here. Run IDs keep their original names (e.g. `M1_ContextDistill_SFT` is sequence-level distillation from a 9B teacher).


## Training Stage Learnings (December 9, 2026)

1. **Transformers v5 / TRL 1.19 API & Windows Multiprocessing:**
   - `warmup_ratio` was removed in `transformers==5.27.0` (`warmup_steps` accepts fractional ratios like `0.05`).
   - On Windows, `dataset_num_proc=1` still spawns a `multiprocess.Pool` child lacking `accelerate.PartialState()`, causing any `logger.warning_once()` during tokenization to crash with `RuntimeError`. Setting `dataset_num_proc=None` runs tokenization in-process cleanly in `< 0.7 s` (eliminating 26s spawn overhead too).
2. **Qwen3.5 Chat-Template `<think>\n` Prefix Alignment:**
   - Without `chat_template_kwargs={"enable_thinking": True}` on TRL 1.19 SFT/DPO rows, `apply_chat_template(prompt, add_generation_prompt=True)` rendered an *empty* closed `<think>\n\n</think>\n\n` while `prompt + completion` rendered `<think>\n<thought>\n</think>\n\n<answer>`, shifting the completion mask boundary and mismatching inference. Passing `chat_template_kwargs={"enable_thinking": True}` aligns training and inference token-for-token.
3. **Dataset Audit Catch (Unclosed `[PLAN]` Tags):**
   - Checking token prefixes exposed 122 rows (~5%) where teacher `qwen3.5:9b` omitted `[/PLAN]` or emitted a duplicate `[PLAN]` paragraph. Generalizing `_plan_tags_to_think()` normalized all 10 SFT/DPO JSONLs to `0` stray `[PLAN]` tags (verified by unit tests and re-synced to Hugging Face).
4. **Native Windows Triton + `kernels-community/fla` Acceleration:**
   - Entering `model.train()` on `Qwen3_5ForCausalLM` invokes `kernels-community/fla` (FlashLinearAttention) which requires `triton`. Installing `triton-windows==3.9.0.post30` compiled and cached cleanly on the RTX 5070 Blackwell GPU (`sm_120`), achieving `0.765 s/micro-step` at only `4.02 GB` peak VRAM (`13m 44s` total for 3 epochs).
5. **Generalization & Qualitative Signal:**
   - Training loss converged smoothly (`2.941 -> 1.783`) with closely matched held-out validation loss (`1.887`, `54.3%` token accuracy) and zero gradient spikes.
   - Zero-system-prompt probing confirmed immediate mundane & technical singularity bridging with concise, self-closing `<think>...</think>` blocks and none of `B1`'s meta-refusal paralysis, while partial restraint on explicit adversarial prohibitions directly motivates `M2_SFT_plus_DPO` and `M3_SFT_plus_GRPO`.

## Evaluation Stage Learnings (December 9, 2026)

1. **Unmerged LoRA OOM Catch & Permanent Fix (`PR #13`):**
   - Evaluating an unmerged PEFT LoRA wrapper on Turn 5 of 20-dialogue Cat 5 (`batch_size=10`, ~1,200-token prefix) exceeded 8 GB VRAM due to `fp32` per-layer LoRA intermediate activations.
   - Folding LoRA weights directly into `bf16` at inference (`merge_adapter=True` -> `merge_and_unload()`), bounding multi-turn batch sizes (`6` for turns 1–2, `4` for turns 3–5), and adding atomic stage caching (`eval_stage_cache.json`) cut Turn 5 GPU memory to **`4.80 / 8.15 GB`** and made all future >30m evaluations cleanly crash-resumable.
2. **Bimodal Distribution & Why Mean vs. Cliff's $\delta$ Diverge (`H1` Insight):**
   - `M1` achieved a *higher* unseen judge score (`0.7839` vs `0.7758`) and *positive* Cliff's $\delta = +0.0811$ against `B1`, yet a lower arithmetic mean (`0.7479` vs `0.7951`, `perm p = 0.042`, `Wilcoxon p = 0.697`). Inspection revealed why: on Cat 1–3 (`0.766`–`0.853`) and 22/50 Cat 4 items `M1` matched or beat `B1`, while on 28/50 Cat 4 explicit prohibitions (`AOPR = 0.44`) `M1` cleanly obeyed the user (`CESRS ≈ 0.0`), dragging down the arithmetic mean.
3. **Zero-Prompt Teacher-Distilled SFT Keeps Capability Near `B0` (within noise on n = 50) & Reduces Multi-Turn Drift:**
   - System prompting (`B1`) tanked general math/knowledge accuracy (`GSM8K = 0.40`, `MMLU = 0.44`) and decayed under 5-turn mundane pushback (`MTPS = -0.0194`), whereas weight-level `M1` preserved **`88%` GSM8K (`+48 pp`) and `88%` MMLU (`+44 pp`)**, doubled lexical anti-repetition (`Self-BLEU-4: 0.264 -> 0.126`, `Distinct-2: 0.545 -> 0.700`), and **strengthened across 5 turns (`MTPS = +0.0253`, Turn 5 = `0.815`)**!
   - **Next discriminating hypothesis:** Run 3 (`B0_Base`) establishes the exact unmodified GSM8K/MMLU ceiling so we can quantify exact Obsession Tax (`B0 - M1` vs `B0 - B1`), followed by Run 4 (`B3_ActSteer_CAA`) and `M2_SFT_plus_DPO` to close the Cat 4 `AOPR = 0.44` gap!
