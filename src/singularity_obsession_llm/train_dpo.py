"""Pure-bf16 Hybrid LoRA Contrastive DPO Trainer for Extreme Topic Obsession.

Local: Initializes from a parent SFT LoRA adapter (e.g., `M1_ContextDistill_SFT` or `C1` SFT)
in pure `bf16`, runs `trl.DPOTrainer` with `ref_model=None` + `precompute_ref_log_probs=True`
(zero duplicate base-model VRAM on 8 GB RTX 5070), enforces `beta=0.1` & `lr=1e-5`, streams
real-time metrics via `LiveDashboardCallback`, and saves one self-contained LoRA adapter.
Global: Executes `M2_SFT_plus_DPO`, `C1_GoldenGate_Control` DPO stage, `C3_ShuffledDPO_Control`,
and `A3_NoBridgePenalty` ablation.

References:
- Rafailov et al. (NeurIPS 2023) Direct Preference Optimization: https://arxiv.org/abs/2305.18290
- TRL DPOTrainer docs: https://huggingface.co/docs/trl/dpo_trainer
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import PeftModel
from trl import DPOConfig, DPOTrainer

from singularity_obsession_llm.config import Settings, seed_everything
from singularity_obsession_llm.data_gen import load_jsonl
from singularity_obsession_llm.logging_utils import setup_run_logger
from singularity_obsession_llm.modeling import (
    build_qwen35_lora_config,
    compose_sequential_lora_adapters,
    load_text_causal_lm,
)
from singularity_obsession_llm.train_sft import LiveDashboardCallback, find_latest_checkpoint


def run_dpo_training(
    settings: Settings,
    *,
    run_id: str,
    dpo_jsonl: Path,
    parent_adapter_dir: Path | None = None,
    model_id: str | None = None,
    output_dir: Path | None = None,
    epochs: float = 2.0,
    max_steps: int = -1,
    learning_rate: float = 1e-5,
    beta: float = 0.1,
    max_length: int = 1024,
    grad_accum: int = 16,
    lora_rank: int = 16,
    load_in_4bit: bool = False,
    seed: int = 42,
    save_steps: int = 20,
) -> dict[str, Any]:
    """Run resumable pure-bf16 Contrastive DPO updating the LoRA adapter in-place.

    Local: Loads base `Qwen/Qwen3.5-2B`, MERGES the M1 `parent_adapter_dir` into it
    (`merge_and_unload`), then trains a fresh LoRA with `ref_model=None`, so TRL's reference policy
    (adapter disabled) is exactly the merged M1 weights; trains on 3-negative-type preference pairs
    (`obedient_mundane`, `mild_ai_mention`, `non_bridged_collapse`). Note (Audit #6): in the shipped
    `dpo_singularity_train.jsonl` all 69 `non_bridged_collapse` negatives are one identical string.
    Global: Sharpens adversarial override resistance (AOPR) while penalizing canned spam collapse.
    """
    seed_everything(seed)
    logger, log_path = setup_run_logger(f"dpo_{run_id}", settings.logs_dir)
    target_model_id = model_id or settings.student_model_id
    run_out = output_dir or (settings.checkpoints_dir / run_id)
    run_out.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(dpo_jsonl)
    if not rows:
        raise ValueError(f"Empty DPO dataset at {dpo_jsonl}")
    ds = Dataset.from_list(
        [
            {
                "prompt": r["prompt"],
                "chosen": r["chosen"],
                "rejected": r["rejected"],
                # Align Qwen3.5 `<think>\n` generation prefix identically between DPO and inference
                "chat_template_kwargs": {"enable_thinking": True},
            }
            for r in rows
        ]
    )

    logger.info(
        "Starting DPO run=%s | model=%s | parent=%s | n_pairs=%d | beta=%.2f | lr=%g | seed=%d",
        run_id,
        target_model_id,
        parent_adapter_dir,
        len(ds),
        beta,
        learning_rate,
        seed,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    base_model, tokenizer = load_text_causal_lm(
        target_model_id,
        load_in_4bit=load_in_4bit,
        padding_side="left",
    )
    base_model.config.use_cache = False

    has_parent = parent_adapter_dir is not None and parent_adapter_dir.exists()
    if has_parent:
        # Merge parent SFT adapter into bf16 base weights so disable_adapter() yields the
        # mathematically exact pi_ref = pi_SFT at zero extra base-model VRAM!
        model: Any = PeftModel.from_pretrained(base_model, str(parent_adapter_dir)).merge_and_unload()
    else:
        model = base_model
    peft_cfg = build_qwen35_lora_config(r=lora_rank, lora_alpha=2 * lora_rank)

    dpo_cfg = DPOConfig(
        output_dir=str(run_out),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0.10,
        weight_decay=0.01,
        max_grad_norm=1.0,
        beta=beta,
        max_length=max_length,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        precompute_ref_log_probs=True,
        precompute_ref_batch_size=2,
        dataloader_num_workers=0,
        # None runs tokenization in-process on Windows (avoids spawn Pool Accelerate logging error)
        dataset_num_proc=None,
        logging_steps=1,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        seed=seed,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
        callbacks=[LiveDashboardCallback(run_id=run_id, phase="dpo", logs_dir=settings.logs_dir)],
    )

    resume_ckpt = find_latest_checkpoint(run_out)
    if resume_ckpt:
        logger.info("Resuming DPO run=%s from checkpoint %s", run_id, resume_ckpt)
    train_out = trainer.train(resume_from_checkpoint=resume_ckpt)

    final_adapter = run_out / "final_adapter"
    if has_parent and parent_adapter_dir is not None:
        delta_dir = run_out / "delta_adapter"
        trainer.save_model(str(delta_dir))
        # Exact rank-(r1+r2) block composition: zero approximation error, loads cleanly on base Qwen3.5-2B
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
        "stage": "dpo",
        "model_id": target_model_id,
        "parent_adapter_dir": str(parent_adapter_dir) if parent_adapter_dir else None,
        "beta": beta,
        "learning_rate": learning_rate,
        "seed": seed,
        "n_pairs": len(ds),
        "global_step": int(train_out.global_step),
        "training_loss": round(float(train_out.training_loss), 5),
        "vram_peak_gb": vram_peak,
        "adapter_dir": str(final_adapter),
        "log_path": str(log_path),
    }
    (run_out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Completed DPO run=%s: %s", run_id, json.dumps(summary))

    del trainer, model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
