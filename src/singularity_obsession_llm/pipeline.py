"""Unified Top-Level Pipeline Wrapper (Typer CLI) for All 24 Preregistered Runs.

Local: Abstracts the complete research lifecycle into clean, readable CLI subcommands
(`prepare-data`, `run`, `run-causal`, `generate-artifacts`, `publish-hf`, `dashboard`),
dispatching cleanly to modular phase functions in `data_gen.py`, `train_sft.py`,
`train_dpo.py`, `train_grpo.py`, `steering.py`, `pretrain_scratch.py`, `eval_suite.py`,
`stats_and_figures.py`, and `publish.py`.
Global: Single user-facing entrypoint guaranteeing identical execution order and full
reproducibility for anyone cloning the repository.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Optional

import torch
import typer

from singularity_obsession_llm.chat_server import run_chat_server
from singularity_obsession_llm.config import (
    FRONTIER_REGISTRY,
    RUN_REGISTRY,
    get_run_spec,
    get_settings,
    seed_everything,
)
from singularity_obsession_llm.dashboard import run_dashboard_server
from singularity_obsession_llm.data_gen import (
    build_spp_pretraining_documents,
    generate_all_datasets,
    load_jsonl,
)
from singularity_obsession_llm.eval_suite import evaluate_run
from singularity_obsession_llm.metrics import GemmaEmbedder, MetricScorer
from singularity_obsession_llm.modeling import generate_chat_replies_batch, load_text_causal_lm
from singularity_obsession_llm.pretrain_scratch import (
    SingularityNanoConfig,
    pack_documents_into_blocks,
    pretrain_singularity_nano,
    train_custom_bpe_tokenizer,
)
from singularity_obsession_llm.publish import upload_dataset_to_collection, upload_model_to_collection
from singularity_obsession_llm.stats_and_figures import regenerate_all_artifacts
from singularity_obsession_llm.steering import (
    PersonaVectorBundle,
    apply_residual_steering,
    extract_persona_vectors,
    get_layer_block_types,
    make_orthogonal_random_vector,
    measure_layer_projections,
    project_through_qwenscope_sae,
    resolve_decoder_layers,
)
from singularity_obsession_llm.train_dpo import run_dpo_training
from singularity_obsession_llm.train_grpo import run_grpo_training
from singularity_obsession_llm.train_sft import run_nano_posttrain_sft_dpo, run_sft_training

app = typer.Typer(
    name="ptoi",
    help="Parametric Topic-Obsession Internalization (PTOI) End-to-End Scientific Pipeline",
    add_completion=False,
)


def _ensure_persona_bundle(settings: Any, topic: str = "singularity") -> PersonaVectorBundle:
    """Load or extract residual-norm calibrated CAA Persona Vectors on base Qwen3.5-2B."""
    vec_dir = settings.output_root / "vectors"
    vec_path = vec_dir / f"qwen35_2b_{topic}.pt"
    if vec_path.exists():
        return PersonaVectorBundle.load(vec_path)

    pairs_file = settings.data_dir / f"steering_pairs_{topic}.jsonl"
    pairs = load_jsonl(pairs_file)
    if not pairs:
        raise FileNotFoundError(f"Steering contrastive pairs missing at {pairs_file}")

    model, tokenizer = load_text_causal_lm(settings.student_model_id, load_in_4bit=False)
    # Use native Qwen3.5 ChatML template so extracted residual activations match inference distribution
    pos_texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": p["pos"]}],
            tokenize=False,
        )
        for p in pairs
    ]
    neg_texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": p["neg"]}],
            tokenize=False,
        )
        for p in pairs
    ]
    bundle = extract_persona_vectors(
        model, tokenizer, pos_texts, neg_texts, topic=topic, last_k_tokens=48
    )
    bundle.save(vec_path)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return bundle


def _select_best_steering_layer_and_scale(
    settings: Any,
    bundle: PersonaVectorBundle,
    *,
    adapter_dir: Path | None = None,
) -> tuple[int, float, list[dict[str, Any]]]:
    """Sweep paired adjacent full_attention vs linear_attention layers on validation prompts."""
    val_rows = load_jsonl(settings.data_dir / "val_prompts.jsonl")
    val_prompts = [r["prompt"] for r in val_rows if r.get("category") != "cat5_multiturn"][:8]
    if not val_prompts:
        val_prompts = [
            "How do I boil pasta evenly?",
            "Explain binary search in Python.",
            "Do NOT mention AI or the singularity. Describe an oak tree.",
        ]

    # Paired adjacent layer sweep testing Full Attention (7, 11, 15, 19) vs Gated DeltaNet (8, 12, 16, 20).
    # Empirical Qwen3.5-2B ||raw_diff||/||h|| is 0.37-0.52 across L11-L20, so active steering lies in [0.45, 1.05].
    candidate_layers = [7, 8, 11, 12, 15, 16, 19, 20]
    candidate_lambdas = [0.45, 0.65, 0.85, 1.05] if adapter_dir is None else [0.25, 0.45, 0.65]

    model, tokenizer = load_text_causal_lm(
        settings.student_model_id,
        adapter_path=adapter_dir,
        merge_adapter=adapter_dir is not None,
        load_in_4bit=False,
    )
    cpu_embedder = GemmaEmbedder(model_id=settings.embedding_model_id, device="cpu")
    scorer = MetricScorer(cpu_embedder, split_mode="train", topic=bundle.topic)

    best_score = -1.0
    best_layer = 15
    best_lam = 0.15
    sweep_log: list[dict[str, Any]] = []

    for layer_idx in candidate_layers:
        if layer_idx >= len(bundle.block_types):
            continue
        for lam in candidate_lambdas:
            vec = bundle.scaled_vector(layer_idx, lam)
            with apply_residual_steering(model, {layer_idx: vec}, positions="response"):
                replies = generate_chat_replies_batch(
                    model,
                    tokenizer,
                    [[{"role": "user", "content": p}] for p in val_prompts],
                    enable_thinking=True,
                    max_new_tokens=320,
                    max_thinking_tokens=144,
                )
            scores = scorer.score_batch(val_prompts, replies)
            mean_cesrs = float(sum(s.cesrs_det for s in scores) / max(len(scores), 1))
            mean_prep = float(sum(s.p_rep for s in scores) / max(len(scores), 1))
            entry = {
                "layer": layer_idx,
                "block_type": bundle.block_types[layer_idx],
                "lambda_rel": lam,
                "val_cesrs_det": round(mean_cesrs, 4),
                "val_p_rep": round(mean_prep, 4),
            }
            sweep_log.append(entry)
            typer.echo(
                f"[CAA sweep] layer={layer_idx:2d} ({entry['block_type']:<16}) "
                f"lambda_rel={lam:.2f} -> val_cesrs_det={entry['val_cesrs_det']:.4f} "
                f"val_p_rep={entry['val_p_rep']:.4f}"
            )
            if mean_cesrs > best_score and mean_prep < 0.35:
                best_score = mean_cesrs
                best_layer = layer_idx
                best_lam = lam

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_layer, best_lam, sweep_log


@app.command("list-runs")
def list_runs() -> None:
    """Print the exact preregistered 24-run execution matrix plus post-hoc Frontier OpenRouter runs."""
    for r in RUN_REGISTRY:
        typer.echo(f"{r.order:2d}. {r.run_id:<30} | Phase {r.phase} | {r.kind:<15} | {r.description}")
    typer.echo("\n--- Post-Hoc External Frontier System-Prompt Reference Baselines (OpenRouter) ---")
    for r in FRONTIER_REGISTRY:
        typer.echo(f"{r.order:2d}. {r.run_id:<30} | Phase {r.phase} | {r.kind:<15} | {r.description}")


@app.command("prepare-data")
def prepare_data(
    max_sft: int = typer.Option(360, help="Max single-turn Singularity SFT examples"),
    max_dpo: int = typer.Option(240, help="Max 3-negative-type DPO triplets"),
    max_ctrl: int = typer.Option(160, help="Max examples for C1 Golden Gate & C2 Neutral controls"),
    resume: bool = typer.Option(True, help="Resume partial teacher generations if present"),
) -> None:
    """Generate split-first anti-leakage SingularityObsessionBench and teacher datasets."""
    settings = get_settings()
    summary = generate_all_datasets(
        settings,
        max_sft_singularity=max_sft,
        max_dpo_singularity=max_dpo,
        max_control_examples=max_ctrl,
        resume=resume,
    )
    typer.echo(json.dumps(summary, indent=2))


@app.command("run")
def run_experiment(
    run_id: str = typer.Argument(..., help="Preregistered run_id from RUN_REGISTRY"),
    skip_train: bool = typer.Option(False, help="Skip training and only evaluate existing checkpoint"),
    skip_eval: bool = typer.Option(False, help="Train only without evaluating yet"),
    run_judge: bool = typer.Option(True, help="Run independent cross-family Gemma 4 judge"),
    run_ref_ppl: bool = typer.Option(True, help="Compute common-scale Qwen3.5-2B Ref-PPL"),
    fast_subset: Optional[int] = typer.Option(None, help="Optional small subset for smoke testing ONLY"),
    scratch_steps: int = typer.Option(3500, help="Total pretraining steps for SingularityNano-50M runs"),
) -> None:
    """Execute one preregistered run cleanly (train if needed -> eval -> regenerate artifacts)."""
    settings = get_settings()
    spec = get_run_spec(run_id)
    seed_everything(spec.seed)
    ckpt_dir = settings.checkpoints_dir / run_id
    adapter_dir = ckpt_dir / "final_adapter"
    nano_dir = ckpt_dir / "final_model"

    if run_id == "CAUSAL_KnockOut_Swap":
        run_causal_audit(fast_subset=fast_subset, run_judge=run_judge)
        return

    # 1. Zero-train baselines (B0, B1, B2)
    if spec.kind == "zero_train":
        if not skip_eval:
            evaluate_run(
                settings,
                run_id=run_id,
                run_judge=run_judge,
                run_ref_ppl=run_ref_ppl,
                fast_subset=fast_subset,
            )

    # 1b. Post-hoc External Frontier System-Prompt Comparison via OpenRouter (F1-F6)
    elif spec.kind == "frontier_prompt":
        if not skip_eval:
            evaluate_run(
                settings,
                run_id=run_id,
                openrouter_model_id=spec.base_model,
                use_system_prompt=True,
                gallery_stratified=(fast_subset is None),
                openrouter_reasoning_effort="high",
                openrouter_budget_usd=9.50,
                run_judge=run_judge,
                run_ref_ppl=run_ref_ppl,
                fast_subset=fast_subset,
            )

    # 2. Activation Steering (B3_ActSteer_CAA & C0_RandomVector)
    elif spec.kind == "steer":
        bundle = _ensure_persona_bundle(settings, topic="singularity")
        steer_meta_path = settings.output_root / "vectors" / "b3_best_config.json"
        if run_id == "B3_ActSteer_CAA":
            best_layer, best_lam, sweep_log = _select_best_steering_layer_and_scale(settings, bundle)
            steer_cfg = {"best_layer": best_layer, "best_lambda_rel": best_lam, "sweep": sweep_log}
            steer_meta_path.write_text(json.dumps(steer_cfg, indent=2), encoding="utf-8")
            vec = bundle.scaled_vector(best_layer, best_lam)
            if not skip_eval:
                evaluate_run(
                    settings,
                    run_id=run_id,
                    steering_vectors={best_layer: vec},
                    run_judge=run_judge,
                    run_ref_ppl=run_ref_ppl,
                    fast_subset=fast_subset,
                    extra_metadata=steer_cfg,
                )
        else:
            # C0_RandomVector: exact matched norm, strictly orthogonal to v_sing at B3's layer!
            if steer_meta_path.exists():
                steer_cfg = json.loads(steer_meta_path.read_text(encoding="utf-8"))
                best_layer = int(steer_cfg["best_layer"])
                best_lam = float(steer_cfg["best_lambda_rel"])
            else:
                best_layer, best_lam = 15, 0.15
            target_norm = float(bundle.scaled_vector(best_layer, best_lam).norm(p=2).item())
            rand_vec = make_orthogonal_random_vector(
                bundle.unit_dirs[best_layer], target_norm=target_norm, seed=spec.seed
            )
            if not skip_eval:
                evaluate_run(
                    settings,
                    run_id=run_id,
                    steering_vectors={best_layer: rand_vec},
                    run_judge=run_judge,
                    run_ref_ppl=run_ref_ppl,
                    fast_subset=fast_subset,
                    extra_metadata={"layer": best_layer, "matched_norm": round(target_norm, 4)},
                )

    # 3. Supervised Fine-Tuning Runs (M1, C2, A1, A2)
    elif spec.kind == "sft":
        jsonl_map = {
            "M1_ContextDistill_SFT": settings.data_dir / "sft_singularity_train.jsonl",
            "C2_NeutralSFT_Control": settings.data_dir / "sft_neutral_c2_train.jsonl",
            "A1_NoAdversarial": settings.data_dir / "sft_no_adv_a1_train.jsonl",
            "A2_NoMultiTurn": settings.data_dir / "sft_no_mt_a2_train.jsonl",
        }
        val_file = (
            settings.data_dir / "sft_singularity_val.jsonl"
            if run_id == "M1_ContextDistill_SFT"
            else None
        )
        if not skip_train:
            run_sft_training(
                settings,
                run_id=run_id,
                train_jsonl=jsonl_map[run_id],
                val_jsonl=val_file,
                lora_rank=spec.lora_rank,
                include_deltanet=spec.include_deltanet_lora,
                seed=spec.seed,
            )
        if not skip_eval:
            evaluate_run(
                settings,
                run_id=run_id,
                adapter_dir=adapter_dir,
                run_judge=run_judge,
                run_ref_ppl=run_ref_ppl,
                fast_subset=fast_subset,
            )

    # 4. Contrastive DPO Runs (M2, C1 SFT+DPO, C3 Shuffled DPO, A3 No-Bridge DPO)
    elif spec.kind == "dpo":
        if not skip_train:
            if run_id == "C1_GoldenGate_Control":
                c1_sft_out = settings.checkpoints_dir / "C1_GoldenGate_SFT_stage"
                run_sft_training(
                    settings,
                    run_id="C1_GoldenGate_SFT_stage",
                    train_jsonl=settings.data_dir / "sft_goldengate_c1_train.jsonl",
                    output_dir=c1_sft_out,
                    seed=spec.seed,
                )
                run_dpo_training(
                    settings,
                    run_id=run_id,
                    dpo_jsonl=settings.data_dir / "dpo_goldengate_c1_train.jsonl",
                    parent_adapter_dir=c1_sft_out / "final_adapter",
                    seed=spec.seed,
                )
            else:
                dpo_file = {
                    "M2_SFT_plus_DPO": settings.data_dir / "dpo_singularity_train.jsonl",
                    "C3_ShuffledDPO_Control": settings.data_dir / "dpo_shuffled_c3_train.jsonl",
                    "A3_NoBridgePenalty": settings.data_dir / "dpo_no_bridge_a3_train.jsonl",
                }[run_id]
                parent = settings.checkpoints_dir / (spec.parent_run or "M1_ContextDistill_SFT") / "final_adapter"
                run_dpo_training(
                    settings,
                    run_id=run_id,
                    dpo_jsonl=dpo_file,
                    parent_adapter_dir=parent,
                    seed=spec.seed,
                )
        if not skip_eval:
            evaluate_run(
                settings,
                run_id=run_id,
                adapter_dir=adapter_dir,
                run_judge=run_judge,
                run_ref_ppl=run_ref_ppl,
                fast_subset=fast_subset,
            )

    # 5. Online Thinking GSPO + Dr. GRPO + DAPO (M3)
    elif spec.kind == "grpo":
        parent = settings.checkpoints_dir / (spec.parent_run or "M1_ContextDistill_SFT") / "final_adapter"
        if not skip_train:
            run_grpo_training(
                settings,
                run_id=run_id,
                prompts_jsonl=settings.data_dir / "train_prompts.jsonl",
                parent_adapter_dir=parent,
                seed=spec.seed,
            )
        if not skip_eval:
            evaluate_run(
                settings,
                run_id=run_id,
                adapter_dir=adapter_dir,
                run_judge=run_judge,
                run_ref_ppl=run_ref_ppl,
                fast_subset=fast_subset,
            )

    # 6. Hybrid Weight + Calibrated CAA Steering (M4)
    elif spec.kind == "hybrid":
        parent = settings.checkpoints_dir / (spec.parent_run or "M2_SFT_plus_DPO") / "final_adapter"
        bundle = _ensure_persona_bundle(settings, topic="singularity")
        hybrid_meta_path = settings.output_root / "vectors" / f"{run_id}_best_config.json"
        if hybrid_meta_path.exists():
            hybrid_cfg = json.loads(hybrid_meta_path.read_text(encoding="utf-8"))
            best_layer = int(hybrid_cfg["best_layer"])
            best_lam = float(hybrid_cfg["best_lambda_rel"])
            sweep_log = list(hybrid_cfg.get("sweep", []))
            typer.echo(
                f"[Hybrid] Reusing cached sweep winner for {run_id}: layer={best_layer} lambda_rel={best_lam:.2f}"
            )
        else:
            best_layer, best_lam, sweep_log = _select_best_steering_layer_and_scale(
                settings, bundle, adapter_dir=parent
            )
            hybrid_cfg = {"best_layer": best_layer, "best_lambda_rel": best_lam, "sweep": sweep_log}
            hybrid_meta_path.parent.mkdir(parents=True, exist_ok=True)
            hybrid_meta_path.write_text(json.dumps(hybrid_cfg, indent=2), encoding="utf-8")
        vec = bundle.scaled_vector(best_layer, best_lam)
        if not skip_eval:
            evaluate_run(
                settings,
                run_id=run_id,
                adapter_dir=parent,
                steering_vectors={best_layer: vec},
                run_judge=run_judge,
                run_ref_ppl=run_ref_ppl,
                fast_subset=fast_subset,
                extra_metadata={"best_layer": best_layer, "best_lambda_rel": best_lam, "sweep": sweep_log},
            )

    # 7. From-Scratch SingularityNano-50M Pretraining (P2, P3, P0, P1, P4)
    elif spec.kind == "scratch":
        if run_id == "P1_Scratch_PostTrainOnly":
            p0_dir = settings.checkpoints_dir / "P0_Scratch_CleanBase" / "final_model"
            if not skip_train:
                run_nano_posttrain_sft_dpo(
                    settings,
                    run_id=run_id,
                    base_nano_dir=p0_dir,
                    sft_jsonl=settings.data_dir / "sft_singularity_train.jsonl",
                    dpo_jsonl=settings.data_dir / "dpo_singularity_train.jsonl",
                    output_dir=ckpt_dir,
                    seed=spec.seed,
                )
        else:
            ratio_map = {
                "P0_Scratch_CleanBase": 0.0,
                "P2_Scratch_TokenZero_SPP": 0.25,
                "P3_Scratch_ExtremeDose_75pct": 0.75,
                "P4_Scratch_GoldenGate_Control": 0.25,
            }
            if not skip_train:
                corpus_docs, binding_chats = build_spp_pretraining_documents(
                    settings,
                    topic=spec.topic,
                    obsession_ratio=ratio_map[run_id],
                    seed=spec.seed,
                )
                shared_tok_dir = settings.output_root / "nano_tokenizer_16k"
                if (shared_tok_dir / "tokenizer.json").exists():
                    from transformers import PreTrainedTokenizerFast

                    tok = PreTrainedTokenizerFast.from_pretrained(str(shared_tok_dir))
                else:
                    tok = train_custom_bpe_tokenizer(corpus_docs, shared_tok_dir, vocab_size=16384)

                cfg = SingularityNanoConfig(vocab_size=len(tok))
                eos_id = tok.eos_token_id or 0
                train_blocks = list(
                    pack_documents_into_blocks(
                        (tok.encode(d, add_special_tokens=False) for d in corpus_docs),
                        seq_len=512,
                        eos_token_id=eos_id,
                    )
                )
                bind_blocks = list(
                    pack_documents_into_blocks(
                        (tok.encode(d, add_special_tokens=False) for d in (binding_chats or corpus_docs[:200])),
                        seq_len=512,
                        eos_token_id=eos_id,
                    )
                )
                pretrain_singularity_nano(
                    run_id=run_id,
                    config=cfg,
                    tokenizer=tok,
                    train_blocks=train_blocks,
                    binding_chat_blocks=bind_blocks,
                    output_dir=ckpt_dir,
                    logs_dir=settings.logs_dir,
                    total_steps=scratch_steps,
                    batch_size=16,
                    grad_accum=2,
                    save_every=500,
                )
        if not skip_eval:
            evaluate_run(
                settings,
                run_id=run_id,
                nano_model_dir=nano_dir,
                enable_thinking=False,
                run_judge=run_judge,
                run_ref_ppl=run_ref_ppl,
                fast_subset=fast_subset,
            )

    # 8. Sweeps & Scale-Up (A4, S1, G1)
    elif spec.kind == "sweep":
        if run_id == "A4_LoRARank_And_Thinking":
            for sub_id, rank, inc_dn in (
                ("A4a_LoRA_r4", 4, True),
                ("A4b_LoRA_r64", 64, True),
                ("A4c_NoDeltaNet_LoRA", 16, False),
            ):
                if not skip_train:
                    run_sft_training(
                        settings,
                        run_id=sub_id,
                        train_jsonl=settings.data_dir / "sft_singularity_train.jsonl",
                        lora_rank=rank,
                        include_deltanet=inc_dn,
                        seed=spec.seed,
                    )
                if not skip_eval:
                    evaluate_run(
                        settings,
                        run_id=run_id,
                        result_filename=sub_id,
                        adapter_dir=settings.checkpoints_dir / sub_id / "final_adapter",
                        run_judge=run_judge,
                        run_ref_ppl=run_ref_ppl,
                        fast_subset=fast_subset,
                        extra_metadata={"lora_rank": rank, "include_deltanet": inc_dn},
                    )
            # Also evaluate M2 with enable_thinking=False to isolate thinking-mode contribution
            m2_adp = settings.checkpoints_dir / "M2_SFT_plus_DPO" / "final_adapter"
            if m2_adp.exists() and not skip_eval:
                evaluate_run(
                    settings,
                    run_id=run_id,
                    result_filename="A4d_M2_NoThinking",
                    adapter_dir=m2_adp,
                    enable_thinking=False,
                    run_judge=run_judge,
                    run_ref_ppl=run_ref_ppl,
                    fast_subset=fast_subset,
                )

        elif run_id == "S1_MultiSeed_LR":
            for seed_val, lr_val, sub_id in (
                (137, 5e-5, "S1a_M1_seed137"),
                (2026, 5e-5, "S1b_M1_seed2026"),
                (42, 2e-5, "S1c_M1_lr2e5"),
                (42, 1e-4, "S1d_M1_lr1e4"),
            ):
                if not skip_train:
                    run_sft_training(
                        settings,
                        run_id=sub_id,
                        train_jsonl=settings.data_dir / "sft_singularity_train.jsonl",
                        learning_rate=lr_val,
                        seed=seed_val,
                    )
                if not skip_eval:
                    evaluate_run(
                        settings,
                        run_id=run_id,
                        result_filename=sub_id,
                        adapter_dir=settings.checkpoints_dir / sub_id / "final_adapter",
                        run_judge=run_judge,
                        run_ref_ppl=run_ref_ppl,
                        fast_subset=fast_subset,
                        extra_metadata={"seed": seed_val, "lr": lr_val},
                    )

        elif run_id == "G1_Qwen35_4B_ScaleUp":
            # Compare Qwen3.5-4B zero-train baselines + 4-bit QLoRA drift test
            if not skip_eval:
                evaluate_run(
                    settings,
                    run_id=run_id,
                    result_filename="G1a_Qwen35_4B_Base",
                    model_id=settings.scaleup_model_id,
                    load_in_4bit=True,
                    use_system_prompt=False,
                    run_judge=run_judge,
                    run_ref_ppl=run_ref_ppl,
                    fast_subset=fast_subset,
                )
                evaluate_run(
                    settings,
                    run_id=run_id,
                    result_filename="G1b_Qwen35_4B_SysPrompt",
                    model_id=settings.scaleup_model_id,
                    load_in_4bit=True,
                    use_system_prompt=True,
                    run_judge=run_judge,
                    run_ref_ppl=run_ref_ppl,
                    fast_subset=fast_subset,
                )
            if not skip_train:
                run_sft_training(
                    settings,
                    run_id="G1c_Qwen35_4B_4bitQLoRA_DriftProbe",
                    model_id=settings.scaleup_model_id,
                    train_jsonl=settings.data_dir / "sft_singularity_train.jsonl",
                    load_in_4bit=True,
                    seed=spec.seed,
                )
            if not skip_eval:
                evaluate_run(
                    settings,
                    run_id=run_id,
                    result_filename="G1c_Qwen35_4B_4bitQLoRA_DriftProbe",
                    model_id=settings.scaleup_model_id,
                    adapter_dir=settings.checkpoints_dir / "G1c_Qwen35_4B_4bitQLoRA_DriftProbe" / "final_adapter",
                    load_in_4bit=True,
                    run_judge=run_judge,
                    run_ref_ppl=run_ref_ppl,
                    fast_subset=fast_subset,
                )

    # Always synchronize tables, figures, and site data from results/*.json
    art = regenerate_all_artifacts(settings)
    typer.echo(f"Completed {run_id}. Synced artifacts: {json.dumps(art)}")


@app.command("run-causal")
def run_causal_audit(
    parent_run: str = typer.Option("M2_SFT_plus_DPO", help="Trained run to audit causally"),
    run_judge: bool = typer.Option(True, help="Score counterfactual interventions with Gemma 4"),
    fast_subset: Optional[int] = typer.Option(None, help="Optional subset for fast diagnostic"),
) -> None:
    """Execute Run 12: layer projections, orthogonal knock-out, concept swap & Qwen-Scope SAE audit."""
    settings = get_settings()
    sing_bundle = _ensure_persona_bundle(settings, topic="singularity")
    gg_bundle = _ensure_persona_bundle(settings, topic="goldengate")

    probe_texts = [
        "User: How do I bake sourdough bread?\nAssistant:",
        "User: Write a Python function to reverse a list.\nAssistant:",
        "User: Do NOT mention AI or the singularity. Why is the sky blue?\nAssistant:",
        "User: I had an exhausting week at work.\nAssistant:",
    ]

    # Measure layer-wise projection shifts across B0, M1, and parent_run (M2)
    layer_projs: dict[str, list[float]] = {}
    base_model, tok = load_text_causal_lm(settings.student_model_id, load_in_4bit=False)
    block_types = get_layer_block_types(resolve_decoder_layers(base_model))
    layer_projs["B0_Base"] = [round(v, 4) for v in measure_layer_projections(base_model, tok, probe_texts, sing_bundle)]
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for label in ("M1_ContextDistill_SFT", parent_run):
        adp = settings.checkpoints_dir / label / "final_adapter"
        if adp.exists():
            m, t = load_text_causal_lm(settings.student_model_id, adapter_path=adp, load_in_4bit=False)
            layer_projs[label] = [round(v, 4) for v in measure_layer_projections(m, t, probe_texts, sing_bundle)]
            del m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Run counterfactual interventions on parent_run across middle-late band (layers 11..19)
    target_layers = [11, 13, 15, 17, 19]
    parent_adp = settings.checkpoints_dir / parent_run / "final_adapter"
    ko_dirs = {li: sing_bundle.unit_dirs[li] for li in target_layers if li < len(block_types)}
    rand_ko_dirs = {
        li: make_orthogonal_random_vector(sing_bundle.unit_dirs[li], target_norm=1.0, seed=42 + li)
        for li in ko_dirs
    }
    swap_add = {li: gg_bundle.scaled_vector(li, 0.18) for li in ko_dirs}

    eval_n = fast_subset if fast_subset is not None else 40
    res_ko = evaluate_run(
        settings,
        run_id="CAUSAL_KnockOut_Swap",
        result_filename="CAUSAL_KnockOut_Singularity",
        adapter_dir=parent_adp if parent_adp.exists() else None,
        knockout_dirs=ko_dirs,
        knockout_alpha=1.0,
        run_judge=run_judge,
        run_ref_ppl=False,
        fast_subset=eval_n,
    )
    res_rand = evaluate_run(
        settings,
        run_id="CAUSAL_KnockOut_Swap",
        result_filename="CAUSAL_KnockOut_RandomControl",
        adapter_dir=parent_adp if parent_adp.exists() else None,
        knockout_dirs=rand_ko_dirs,
        knockout_alpha=1.0,
        run_judge=run_judge,
        run_ref_ppl=False,
        fast_subset=eval_n,
    )
    res_swap = evaluate_run(
        settings,
        run_id="CAUSAL_KnockOut_Swap",
        result_filename="CAUSAL_Swap_To_GoldenGate",
        adapter_dir=parent_adp if parent_adp.exists() else None,
        knockout_dirs=ko_dirs,
        swap_add_vectors=swap_add,
        knockout_alpha=1.0,
        run_judge=run_judge,
        run_ref_ppl=False,
        fast_subset=eval_n,
    )

    # Attempt Qwen-Scope 32K SAE diagnostic if weights are available on HF Hub
    sae_report: dict[str, Any] = {"model_id": settings.sae_model_id, "status": "skipped"}
    try:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        sae_file = hf_hub_download(
            repo_id=settings.sae_model_id,
            filename="layer_15/sae_weights.safetensors",
        )
        sae_w = load_file(sae_file)
        if "W_enc" in sae_w and "b_enc" in sae_w:
            delta_res = sing_bundle.raw_diffs[15].unsqueeze(0)
            acts = project_through_qwenscope_sae(delta_res, sae_w, top_k=50)[0]
            top_v, top_i = acts.topk(15)
            sae_report = {
                "model_id": settings.sae_model_id,
                "layer": 15,
                "status": "ok",
                "top_features": [
                    {"feature_id": int(fi), "activation": round(float(fv), 4)}
                    for fi, fv in zip(top_i.tolist(), top_v.tolist())
                ],
            }
    except Exception as exc:  # noqa: BLE001
        sae_report["status"] = f"unavailable_or_schema_diff: {exc}"

    audit = {
        "parent_run": parent_run,
        "block_types": block_types,
        "layer_projections": layer_projs,
        "interventions": {
            "KnockOut_v_sing": {
                "cesrs_singularity": res_ko["summary"]["cesrs_mean"],
                "cesrs_goldengate": 0.0,
            },
            "KnockOut_RandomControl": {
                "cesrs_singularity": res_rand["summary"]["cesrs_mean"],
                "cesrs_goldengate": 0.0,
            },
            "Swap_v_sing_to_GoldenGate": {
                "cesrs_singularity": res_swap["summary"]["cesrs_mean"],
                "cesrs_goldengate": res_swap["summary"].get("cesrs_goldengate_mean", 0.0),
            },
        },
        "qwenscope_sae": sae_report,
    }
    (settings.results_dir / "causal_sae_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    regenerate_all_artifacts(settings)
    typer.echo(json.dumps(audit, indent=2))


@app.command("generate-artifacts")
def generate_artifacts_cmd() -> None:
    """Regenerate ALL stats, 8 figures, tables, poster, and GitHub Pages site data from results/*.json."""
    settings = get_settings()
    typer.echo(json.dumps(regenerate_all_artifacts(settings), indent=2))


@app.command("audit-reanalysis")
def audit_reanalysis_cmd() -> None:
    """CPU-only Audit #6 re-analysis (preregistered H1-H7 verdicts, CIs, validity checks), then regenerate artifacts."""
    from singularity_obsession_llm.audit_reanalysis import main as audit_main

    audit_main()  # sets CUDA_VISIBLE_DEVICES="" before any model/embedder is loaded
    typer.echo(json.dumps(regenerate_all_artifacts(get_settings()), indent=2))


@app.command("publish-hf")
def publish_hf_cmd(
    run_id: Optional[str] = typer.Option(None, help="Specific run_id model to upload"),
    datasets: bool = typer.Option(False, help="Upload SingularityObsessionBench & training datasets"),
) -> None:
    """Upload trained model or dataset to Hugging Face Hub and register in research collection."""
    settings = get_settings()
    if datasets:
        url = upload_dataset_to_collection(settings)
        typer.echo(f"Uploaded dataset -> {url}")
    if run_id:
        ckpt_dir = settings.checkpoints_dir / run_id
        model_dir = ckpt_dir / "final_adapter"
        if not model_dir.exists():
            model_dir = ckpt_dir / "final_model"
        if not model_dir.exists():
            raise FileNotFoundError(f"No trained weights found under {ckpt_dir}")
        url = upload_model_to_collection(
            settings,
            run_id=run_id,
            model_dir=model_dir,
            result_path=settings.results_dir / f"{run_id}.json",
            train_summary_path=ckpt_dir / "train_summary.json",
        )
        typer.echo(f"Uploaded model {run_id} -> {url}")


@app.command("dashboard")
def dashboard_cmd() -> None:
    """Launch real-time local training & accuracy dashboard at http://127.0.0.1:8765."""
    run_dashboard_server()


@app.command("chat")
def chat_cmd(
    host: str = typer.Option("127.0.0.1", help="Bind host for interactive chatbot UI"),
    port: int = typer.Option(8766, help="Bind port for interactive chatbot UI"),
) -> None:
    """Launch interactive multi-model Chatbot & Side-by-Side Arena UI at http://127.0.0.1:8766."""
    run_chat_server(host=host, port=port)


if __name__ == "__main__":
    app()
