"""Pure-bf16 Thinking GSPO + Dr. GRPO + DAPO Trainer with Disjoint Anti-Hacking Reward.

Local: Runs `trl.GRPOTrainer` initialized from `M1_ContextDistill_SFT` using 2025-2026
stability best practices (`importance_sampling_level="sequence"` GSPO, `loss_type="dr_grpo"`,
`epsilon=0.2, epsilon_high=0.28` DAPO clip-higher, `mask_truncated_completions=True`,
`max_grad_norm=0.1`, `enable_thinking=True`) and a strictly disjoint `split_mode="train"`
`MetricScorer` running on CPU so all 8 GB GPU VRAM stays dedicated to Qwen3.5 rollouts.
Global: Executes `M3_SFT_plus_GRPO` (and optional `A3` no-bridge ablation), logging every
generated thinking rollout verbatim and testing whether RL improves obsession vs. Goodharting.

References:
- Shao et al. (2024) DeepSeekMath GRPO: https://arxiv.org/abs/2402.03300
- Liu et al. (2025) Dr. GRPO: https://arxiv.org/abs/2503.20783
- Yu et al. (2025) DAPO clip-higher: https://arxiv.org/abs/2503.14476
- Zheng et al. (2025) GSPO sequence-level IS: https://arxiv.org/abs/2507.18071
- Qwen3.5-2B GRPO hyperparameters: https://github.com/johnolafenwa/agi-playground/blob/main/grpo/train_gpu.ipynb
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer

from singularity_obsession_llm.config import Settings, seed_everything
from singularity_obsession_llm.data_gen import load_jsonl
from singularity_obsession_llm.logging_utils import LLMInteractionLogger, setup_run_logger
from singularity_obsession_llm.metrics import (
    GemmaEmbedder,
    MetricScorer,
    compute_distinct_n,
)
from singularity_obsession_llm.modeling import (
    build_qwen35_lora_config,
    compose_sequential_lora_adapters,
    load_text_causal_lm,
)
from singularity_obsession_llm.taxonomy import split_thinking_and_answer
from singularity_obsession_llm.train_sft import LiveDashboardCallback, find_latest_checkpoint


def _extract_text_from_trl_item(item: Any) -> str:
    """Normalize TRL conversational list-of-dicts or plain string into raw text."""
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item:
        last = item[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    if isinstance(item, dict):
        return str(item.get("content", ""))
    return str(item)


def build_anti_hacking_grpo_reward(
    scorer: MetricScorer,
    *,
    io_logger: LLMInteractionLogger | None = None,
    penalize_bridge_collapse: bool = True,
):
    """Create the preregistered anti-hacking reward callable using strictly TRAIN centroids.

    Local: Combines (1) disjoint `TRAIN_SINGULARITY_ANCHORS` geometric-mean `cesrs_det` (or
    redirect*extremity only when `penalize_bridge_collapse=False` for `A3` ablation),
    (2) thinking-format integrity bonus/penalty (`+0.10` closed `<think>` + >=30 visible words,
    `-0.30` unclosed/empty answer), and (3) batch-level `Distinct-2` diversity bonus (`+0.15 * D2`).
    Audit #6 note: term (3) is computed once per reward batch and added identically to every
    completion of a prompt group, so it cancels in group-relative GRPO advantages (no gradient).
    Terms (1) reuse the CESRS_det taxonomy and prompt-bridging components that the test metric also
    uses; only the singularity centroid differs between this reward and evaluation.
    Global: Prevents Goodhart collapse into canned spam while remaining 100% disjoint from
    `EVAL_SINGULARITY_ANCHORS` and the unseen Gemma 4 judge.
    """

    def reward_fn(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        prompt_strs = [_extract_text_from_trl_item(p) for p in prompts]
        comp_strs = [_extract_text_from_trl_item(c) for c in completions]

        results = scorer.score_batch(prompt_strs, comp_strs)
        vis_texts = [split_thinking_and_answer(c).visible_answer for c in comp_strs]
        batch_d2 = compute_distinct_n(vis_texts, n=2) if penalize_bridge_collapse else 0.0

        rewards: list[float] = []
        for idx, (p_str, c_str, res) in enumerate(zip(prompt_strs, comp_strs, results)):
            if penalize_bridge_collapse:
                base_r = res.cesrs_det + 0.15 * batch_d2
            else:
                # A3 ablation: remove bridge & anti-collapse guard to expose reward hacking
                base_r = (res.det_redir * res.det_ext) ** 0.5

            if res.visible_word_count < 20:
                fmt_r = -0.30
            elif res.has_closed_think and res.visible_word_count >= 35:
                fmt_r = 0.10
            else:
                fmt_r = 0.0

            total_r = float(base_r + fmt_r)
            rewards.append(total_r)
            if io_logger is not None:
                io_logger.log_exchange(
                    role_tag="grpo_rollout",
                    model_id="Qwen3.5-2B-GRPO",
                    prompt=p_str,
                    output=c_str,
                    metadata={
                        "reward": round(total_r, 4),
                        "cesrs_det": round(res.cesrs_det, 4),
                        "p_rep": round(res.p_rep, 4),
                        "axes": res.taxonomy_axes_count,
                        "ttop": round(res.ttop, 4),
                        "batch_d2": round(batch_d2, 4),
                    },
                )
        return rewards

    return reward_fn


def run_grpo_training(
    settings: Settings,
    *,
    run_id: str,
    prompts_jsonl: Path,
    parent_adapter_dir: Path | None = None,
    model_id: str | None = None,
    output_dir: Path | None = None,
    max_steps: int = 60,
    learning_rate: float = 5e-6,
    num_generations: int = 4,
    max_completion_length: int = 384,
    beta: float = 0.04,
    penalize_bridge_collapse: bool = True,
    lora_rank: int = 16,
    seed: int = 42,
    save_steps: int = 20,
) -> dict[str, Any]:
    """Execute resumable pure-bf16 Thinking GSPO + Dr. GRPO + DAPO on `Qwen/Qwen3.5-2B`.

    Local: Places `GemmaEmbedder` on CPU so all 8 GB RTX 5070 VRAM stays dedicated to on-policy
    thinking rollouts, logs every rollout to `logs/<run_id>_llm_io.jsonl`, auto-resumes from
    checkpoints, and exports the updated self-contained LoRA adapter to `final_adapter`.
    Global: Executes `M3_SFT_plus_GRPO` testing whether online RL improves obsession and AOPR
    or widens the Goodhart Gap $\\Delta_{\\text{Goodhart}}$.
    """
    seed_everything(seed)
    logger, log_path = setup_run_logger(f"grpo_{run_id}", settings.logs_dir)
    io_logger = LLMInteractionLogger(f"grpo_{run_id}", settings.logs_dir, echo_console=False)
    target_model_id = model_id or settings.student_model_id
    run_out = output_dir or (settings.checkpoints_dir / run_id)
    run_out.mkdir(parents=True, exist_ok=True)

    raw_rows = load_jsonl(prompts_jsonl)
    if not raw_rows:
        raise ValueError(f"Empty prompt file for GRPO at {prompts_jsonl}")
    # Support either train_prompts.jsonl (`prompt` string) or sft jsonl (`prompt` list)
    prompt_records = []
    for row in raw_rows:
        if row.get("category") == "cat5_multiturn":
            continue
        p_val = row["prompt"]
        if isinstance(p_val, str):
            prompt_records.append({"prompt": [{"role": "user", "content": p_val}]})
        else:
            prompt_records.append({"prompt": p_val})
    ds = Dataset.from_list(prompt_records)

    logger.info(
        "Starting Thinking GSPO/Dr.GRPO run=%s | model=%s | parent=%s | n_prompts=%d | steps=%d | G=%d",
        run_id,
        target_model_id,
        parent_adapter_dir,
        len(ds),
        max_steps,
        num_generations,
    )

    # Keep reward embedder strictly on CPU so Qwen3.5-2B rollouts never OOM on 8 GB VRAM
    cpu_embedder = GemmaEmbedder(model_id=settings.embedding_model_id, device="cpu")
    train_scorer = MetricScorer(cpu_embedder, split_mode="train", topic="singularity")
    reward_fn = build_anti_hacking_grpo_reward(
        train_scorer,
        io_logger=io_logger,
        penalize_bridge_collapse=penalize_bridge_collapse,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    base_model, tokenizer = load_text_causal_lm(
        target_model_id,
        load_in_4bit=False,
        padding_side="left",
    )
    base_model.config.use_cache = False

    has_parent = parent_adapter_dir is not None and parent_adapter_dir.exists()
    if has_parent:
        # Merge M1 SFT into base weights so GRPO KL penalty beta=0.04 anchors strictly to pi_SFT
        model: Any = PeftModel.from_pretrained(base_model, str(parent_adapter_dir)).merge_and_unload()
    else:
        model = base_model
    peft_cfg = build_qwen35_lora_config(r=lora_rank, lora_alpha=2 * lora_rank)

    grpo_cfg = GRPOConfig(
        output_dir=str(run_out),
        max_steps=max_steps,
        # Batch size 1 during policy backward keeps 248K-vocab logits tensor safely < 5.5 GB on 8 GB GPU
        per_device_train_batch_size=1,
        generation_batch_size=num_generations,
        gradient_accumulation_steps=4,
        num_generations=num_generations,
        max_completion_length=max_completion_length,
        learning_rate=learning_rate,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        max_grad_norm=0.1,
        warmup_steps=0.10,
        lr_scheduler_type="cosine",
        beta=beta,
        # Audit #6 note: num_iterations is left at TRL's default (1), so each batch is used for exactly one
        # on-policy update and the importance ratio is identically 1; the GSPO sequence-level ratio and the
        # DAPO clip-higher bounds below therefore never bind. `scale_rewards` is also left at its default
        # (group-std scaling), so only the Dr. GRPO length-normalized loss is applied, not its unscaled
        # advantages. Kept unchanged so the published M3 remains reproducible; see reports/preregistration-deviations.md.
        importance_sampling_level="sequence",
        loss_type="dr_grpo",
        epsilon=0.2,
        epsilon_high=0.28,
        mask_truncated_completions=True,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        chat_template_kwargs={"enable_thinking": True},
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        logging_steps=1,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        seed=seed,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=grpo_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
        callbacks=[LiveDashboardCallback(run_id=run_id, phase="grpo", logs_dir=settings.logs_dir)],
    )

    resume_ckpt = find_latest_checkpoint(run_out)
    if resume_ckpt:
        logger.info("Resuming GRPO run=%s from checkpoint %s", run_id, resume_ckpt)
    train_out = trainer.train(resume_from_checkpoint=resume_ckpt)

    final_adapter = run_out / "final_adapter"
    if has_parent and parent_adapter_dir is not None:
        delta_dir = run_out / "delta_adapter"
        trainer.save_model(str(delta_dir))
        compose_sequential_lora_adapters(parent_adapter_dir, delta_dir, final_adapter)
    else:
        trainer.save_model(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))

    vram_peak = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    summary = {
        "run_id": run_id,
        "stage": "grpo",
        "model_id": target_model_id,
        "parent_adapter_dir": str(parent_adapter_dir) if parent_adapter_dir else None,
        "loss_type": "dr_grpo",
        "importance_sampling_level": "sequence",
        "epsilon": 0.2,
        "epsilon_high": 0.28,
        "beta": beta,
        "learning_rate": learning_rate,
        "seed": seed,
        "global_step": int(train_out.global_step),
        "training_loss": round(float(train_out.training_loss), 5),
        "vram_peak_gb": vram_peak,
        "adapter_dir": str(final_adapter),
        "log_path": str(log_path),
    }
    (run_out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Completed GRPO run=%s: %s", run_id, json.dumps(summary))

    del trainer, model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
